"""4. Aşama: saha keypoint algılama ve güvenilir homografi bulma."""

from functools import lru_cache
import numpy as np

FIELD_LENGTH = 12000
FIELD_WIDTH = 7000


def pitch_vertices():
    # Notebook'taki SoccerPitchConfiguration.vertices sırası.
    center = FIELD_WIDTH / 2
    box_edges = (center - 2050, center - 916, center + 916, center + 2050)
    left = [(0, y) for y in (0, *box_edges, FIELD_WIDTH)]
    left += [(550, y) for y in box_edges[1:3]] + [(1100, center)]
    left += [(2015, y) for y in box_edges]
    middle = [(6000, y) for y in (0, center - 915, center + 915, FIELD_WIDTH)]
    right = (
        [(FIELD_LENGTH - 2015, y) for y in box_edges]
        + [(FIELD_LENGTH - 1100, center)]
        + [(FIELD_LENGTH - 550, y) for y in box_edges[1:3]]
        + [(FIELD_LENGTH, y) for y in (0, *box_edges, FIELD_WIDTH)]
    )
    return np.asarray(left + middle + right + [(5085, center), (6915, center)],
                      dtype=np.float32) / np.asarray((FIELD_LENGTH, FIELD_WIDTH), dtype=np.float32)


VERTICES = pitch_vertices()


@lru_cache(maxsize=1)
def load_pitch_model(weights):
    from ultralytics import YOLO
    model = YOLO(weights)
    shape = getattr(model.model, "kpt_shape", None)
    if model.task != "pose" or shape is None or tuple(shape) != (32, 3):
        raise ValueError("Saha modeli 32 adet güven skorlu keypoint üretmeli.")
    return model


def homography(cv2, keypoints, confidence, width, height):
    keypoints = np.asarray(keypoints, dtype=np.float32) / np.asarray((width, height), dtype=np.float32)
    if keypoints.shape != VERTICES.shape or np.shape(confidence) != (len(VERTICES),):
        return None
    visible = (
        (confidence >= .5) & np.isfinite(keypoints).all(axis=1)
        & (keypoints > 0).all(axis=1) & (keypoints <= 1).all(axis=1)
    )
    if np.count_nonzero(visible) < 4:
        return None
    video, pitch = keypoints[visible], VERTICES[visible]
    if min(cv2.contourArea(cv2.convexHull(points)) for points in (video, pitch)) < .002:
        return None
    matrix, mask = cv2.findHomography(video, pitch, cv2.RANSAC, .012)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < max(4, int(np.ceil(.55 * len(video)))):
        return None
    if min(cv2.contourArea(cv2.convexHull(points[inliers])) for points in (video, pitch)) < .002:
        return None
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    restored = cv2.perspectiveTransform(pitch[inliers].reshape(-1, 1, 2), inverse).reshape(-1, 2)
    if np.max(np.linalg.norm(restored - video[inliers], axis=1)) > .035:
        return None
    # Görünen saha bölgesinde projektif ufuk/pol oluşursa konumlar patlar.
    denominators = np.c_[video[inliers], np.ones(inliers.sum())] @ matrix[2]
    if not (np.all(denominators > 0) or np.all(denominators < 0)):
        return None
    return matrix


GRID = np.asarray([(x, y) for x in np.linspace(.1, .9, 5) for y in np.linspace(.35, .95, 4)],
                  dtype=np.float32)
PITCH_METERS = np.asarray((120.0, 70.0), dtype=np.float32)


def deviation(cv2, first, second):
    """İki homografinin aynı görüntü noktalarını sahada ne kadar farklı yere koyduğu (medyan metre)."""
    a = cv2.perspectiveTransform(GRID.reshape(-1, 1, 2), np.asarray(first, dtype=np.float64)).reshape(-1, 2)
    b = cv2.perspectiveTransform(GRID.reshape(-1, 1, 2), np.asarray(second, dtype=np.float64)).reshape(-1, 2)
    usable = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    usable &= ((a > -.2) & (a < 1.2)).all(axis=1) | ((b > -.2) & (b < 1.2)).all(axis=1)
    if usable.sum() < 4:
        return np.inf
    return float(np.median(np.linalg.norm((a[usable] - b[usable]) * PITCH_METERS, axis=1)))


class FieldCalibration:
    """Kısa tespit boşluklarında eski matrisi değil, hareket eden saha noktalarını izle.

    Zamansal tutarlılık: yeni tespit, son kabul edilen kalibrasyondan kamera hareketiyle
    açıklanamayacak kadar farklıysa (ör. sahanın sol/sağ yarısının karışması → ayna çözüm)
    reddedilir; yerine optik akış tahmini kullanılır. Fark ~0.5 sn sürerse yeni durum kabul edilir.
    """

    def __init__(self, cv2, fps):
        self.cv2 = cv2
        self.fps = fps
        self.max_gap = max(1, round(fps * .3))
        self.gap = 0
        self.gray = self.xy = self.confidence = None
        self.status = "missing"
        self.accepted = None  # son kabul edilen matris
        self.age = 0  # kabulden bu yana geçen kare
        self.rejected = 0
        self.max_rejects = max(2, round(fps * .5))
        self.step_limit = 1.5 + 30.0 / fps  # metre/kare: hızlı kamera pan'ı bile bunu aşmaz

    def consistent(self, matrix):
        if self.accepted is None or self.age > self.fps:
            return True
        return deviation(self.cv2, matrix, self.accepted) <= self.step_limit * max(1, self.age)

    def invalidate(self):
        """Dışarıdan (ör. oyuncu konumlarıyla) çürütülen son kalibrasyonu unut.

        Optik akış bu matrisin noktalarından devam etmez ve sonraki tespit, çürük matrise
        göre "tutarsız" diye reddedilmez.
        """
        self.accepted = None
        self.xy = self.confidence = None
        self.status = "missing"

    def update(self, model, frame, options):
        cv2 = self.cv2
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        field_options = {**options, "imgsz": max(960, options.get("imgsz", 960)), "conf": .15}
        result = model.predict(frame, **field_options)[0].keypoints
        candidates = []
        raw_xy = raw_confidence = None
        if result is not None and len(result) and result.conf is not None:
            for xy, confidence in zip(result.xy.cpu().numpy(), result.conf.cpu().numpy()):
                if raw_confidence is None or confidence.sum() > raw_confidence.sum():
                    raw_xy, raw_confidence = xy, confidence
                matrix = homography(cv2, xy, confidence, width, height)
                if matrix is not None:
                    projected = cv2.perspectiveTransform(
                        (xy / (width, height)).astype(np.float32).reshape(-1, 1, 2), matrix
                    ).reshape(-1, 2)
                    support = (confidence >= .5) & (np.linalg.norm(projected - VERTICES, axis=1) < .02)
                    candidates.append((float(confidence[support].sum()), xy, confidence, matrix))
        flow_xy = flow_conf = None
        cut = self.gray is not None and np.mean(cv2.absdiff(
            cv2.resize(self.gray, (64, 36)), cv2.resize(gray, (64, 36)))) > 45
        if self.gray is not None and self.xy is not None and not cut:
            ids = np.flatnonzero(self.confidence >= .5)
            if len(ids) >= 4:
                previous = self.xy[ids].astype(np.float32).reshape(-1, 1, 2)
                following, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.gray, gray, previous, None, winSize=(25, 25), maxLevel=3)
                if following is not None:
                    back, back_status, _ = cv2.calcOpticalFlowPyrLK(
                        gray, self.gray, following, None, winSize=(25, 25), maxLevel=3)
                    if back is not None:
                        valid = status.ravel().astype(bool) & back_status.ravel().astype(bool)
                        valid &= np.linalg.norm((back - previous).reshape(-1, 2), axis=1) < 1.5
                        valid &= np.linalg.norm((following - previous).reshape(-1, 2), axis=1) < width * .12
                        flow_xy = self.xy.copy()
                        flow_xy[ids] = following.reshape(-1, 2)
                        flow_conf = np.zeros(32, dtype=np.float32)
                        flow_conf[ids[valid]] = self.confidence[ids[valid]]
        if cut:
            self.accepted = None
        if candidates:
            agreeing = [item for item in candidates if self.consistent(item[3])]
            if agreeing:
                candidates = agreeing
                self.rejected = 0
            else:
                self.rejected += 1
                if self.rejected >= self.max_rejects:  # kalıcı değişim: yeni durumu kabul et
                    self.rejected = 0
                else:
                    candidates = []
        matrix = None
        if candidates:
            _, xy, confidence, matrix = max(candidates, key=lambda item: item[0])
            if flow_xy is not None:
                stable = (confidence >= .5) & (flow_conf >= .5)
                stable &= np.linalg.norm((xy - flow_xy) / (width, height), axis=1) < .015
                smoothed = xy.copy()
                smoothed[stable] = xy[stable] * .7 + flow_xy[stable] * .3
                refined = homography(cv2, smoothed, confidence, width, height)
                if refined is not None:
                    xy, matrix = smoothed, refined
            self.gap = 0
            self.status = "detected"
        else:
            self.gap += 1
            xy, confidence = flow_xy, flow_conf
            if xy is not None and self.gap <= self.max_gap:
                matrix = homography(cv2, xy, confidence, width, height)
            self.status = "flow" if matrix is not None else "missing"
        if matrix is not None:
            self.accepted, self.age = matrix, 0
        else:
            self.age += 1
        self.gray = gray
        self.xy = xy if matrix is not None else None
        self.confidence = confidence if matrix is not None else None
        return (matrix, xy, confidence) if matrix is not None else (None, raw_xy, raw_confidence)


def draw_pitch_lines(cv2, image, matrix, color=(80, 230, 255)):
    """Kalibrasyonun saha çizgilerini görüntüye çiz (kalibrasyon doğru mu, gözle görülsün)."""
    from .line_calibration import L, W, SEGMENTS
    height, width = image.shape[:2]
    try:
        inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    except np.linalg.LinAlgError:
        return
    anchor = np.asarray(matrix, dtype=np.float64) @ np.array([.5, .75, 1.])  # görüntünün alt-ortası
    sign = np.sign((inverse @ (anchor / anchor[2]))[2]) or 1.0  # kameranın önü
    for segment in SEGMENTS:
        q = np.c_[segment / (L, W), np.ones(len(segment))] @ inverse.T
        front = q[:, 2] * sign > 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = q[:, :2] / q[:, 2:3] * (width, height)
        visible = front & np.isfinite(pixels).all(axis=1) & (np.abs(pixels) < 4 * max(width, height)).all(axis=1)
        for part in np.split(np.arange(len(pixels)), np.flatnonzero(np.diff(visible.astype(int)) != 0) + 1):
            if len(part) > 1 and visible[part[0]]:
                cv2.polylines(image, [pixels[part].astype(np.int32)], False, color, 2, cv2.LINE_AA)


def annotate_field(cv2, frame, matrix, status):
    """Saha çizgileri videosu: kalibrasyonun saha çizgileri (sarı = beyaz çizgilerle doğrulandı)."""
    output = frame.copy()
    verified = status in ("ptz", "lines")
    filled = status == "filled"
    if matrix is not None:
        # Sarı: çizgilerle doğrulandı; turuncu: iki yanındaki doğrulanmış karelerden dolduruldu;
        # kırmızımsı: tahmini, doğrulanmadı.
        draw_pitch_lines(cv2, output, matrix,
                         (80, 230, 255) if verified else (60, 170, 255) if filled else (90, 90, 230))
    if matrix is None:
        label = "FIELD: NO RELIABLE CALIBRATION"
    elif verified:
        label = "FIELD: OK (white lines)"
    elif filled:
        label = "FIELD: FILLED (between verified frames)"
    else:
        label = "FIELD: ESTIMATE - NOT VERIFIED BY LINES"
    cv2.rectangle(output, (10, 10), (min(frame.shape[1] - 1, 440), 43), (25, 33, 42), -1)
    cv2.putText(output, label, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (244, 225, 120) if verified else (60, 170, 255) if filled else (156, 107, 251), 1, cv2.LINE_AA)
    return output
