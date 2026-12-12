"""5. Aşama: video koordinatlarını 2D sahaya yansıtma ve zaman çizelgesi.

Konumlar video bitince, iz bazında (offline) temizlenir:
  1. saha dışına taşan (homografi hatası) ve izin kendi akışından >4 m sapan noktalar atılır,
  2. kalibrasyonun olmadığı ≤1 sn'lik boşluklar iki uçtan doğrusal doldurulur,
  3. konum Gauss ile yumuşatılır (titreme gider, gerçek hareket kalır).
Uzun boşluk doldurulmaz (uydurma konum yok).
"""

import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .field_mask import PITCH_METERS
from .visualization import save_tactical_images

OUTLIER_M = 4.0  # izin medyan akışından bu kadar sapan nokta atılır
EDGE_M = 3.0  # saha dışına bu kadar taşan konum kenara çekilir, fazlası atılır
MAX_GAP_SECONDS = 1.0
MAX_SPEED = 12.0  # m/sn: üstü insan için imkânsız → kalibrasyon titremesi
REANCHOR_SECONDS = .5  # hız sınırı bu kadar süre ihlal edilirse yeni konum kabul edilir
SMOOTH_SECONDS = .2  # Gauss sigma (çizgilerle doğrulanmış kalibrasyon)
WEAK_SMOOTH_SECONDS = .6  # yalnız modelin kalibrasyonu (çizgiyle doğrulanmamış, titrek) varsa
VERIFIED = ("ptz", "lines", "filled")  # line_calibration durumları (+ iki uçtan doldurulan)
BALL_GAP_SECONDS = .5


def _segments(frames, max_gap):
    """Kare indekslerini, aralarında max_gap'ten büyük boşluk olmayan parçalara böl."""
    cuts = np.flatnonzero(np.diff(frames) > max_gap) + 1
    return np.split(np.arange(len(frames)), cuts)


def _speed_gate(frames, meters, valid, fps):
    """Son kabul edilen noktadan MAX_SPEED'den hızlı gidilmesini gerektiren noktaları at.
    İhlal REANCHOR_SECONDS sürerse gerçek bir yer değişimi sayılır ve yeni konum kabul edilir."""
    keep = valid.copy()
    last = None
    rejected_since = None
    for i in np.flatnonzero(valid):
        if last is None:
            last = i
            continue
        dt = (frames[i] - frames[last]) / fps
        if np.linalg.norm(meters[i] - meters[last]) <= MAX_SPEED * dt + 1.0:
            last, rejected_since = i, None
            continue
        if rejected_since is None:
            rejected_since = frames[i]
        if (frames[i] - rejected_since) / fps >= REANCHOR_SECONDS:
            last, rejected_since = i, None
        else:
            keep[i] = False
    return keep


def clean_track(frames, xy, fps, verified=None):
    """Bir izin (kare, normalize konum) dizisi → temizlenmiş konumlar (geçersizler NaN).
    verified: kare başına kalibrasyon çizgilerle doğrulandı mı (değilse daha güçlü yumuşatma)."""
    frames = np.asarray(frames)
    verified = np.ones(len(frames), bool) if verified is None else np.asarray(verified, bool)
    meters = np.asarray(xy, dtype=float).reshape(-1, 2) * PITCH_METERS
    valid = np.isfinite(meters).all(axis=1)
    valid &= (meters >= -EDGE_M - 5).all(axis=1) & (meters <= PITCH_METERS + EDGE_M + 5).all(axis=1)
    out = np.full_like(meters, np.nan)
    max_gap = max(1, round(MAX_GAP_SECONDS * fps))
    window = max(3, round(.6 * fps)) | 1
    sigma = max(.5, SMOOTH_SECONDS * fps)
    weak_sigma = max(.5, WEAK_SMOOTH_SECONDS * fps)
    for part in _segments(frames, max_gap):
        f, m, ok = frames[part], meters[part], valid[part]
        if ok.sum() < 2:
            out[part[ok]] = m[ok]
            continue
        filled = np.column_stack([np.interp(f, f[ok], m[ok, axis]) for axis in range(2)])
        median = median_filter(filled, size=(window, 1), mode="nearest")
        ok &= np.linalg.norm(m - median, axis=1) <= OUTLIER_M
        ok &= _speed_gate(f, m, ok, fps)
        if ok.sum() < 2:
            continue
        filled = np.column_stack([np.interp(f, f[ok], m[ok, axis]) for axis in range(2)])
        smooth = gaussian_filter1d(filled, sigma, axis=0, mode="nearest")
        weak = ~verified[part]
        if weak.any():
            smooth[weak] = gaussian_filter1d(filled, weak_sigma, axis=0, mode="nearest")[weak]
        # Yalnızca iki yanında gerçek ölçüm olan ve boşluğu ≤ max_gap olan kareler doldurulur.
        known = f[ok]
        after = np.searchsorted(known, f)
        before = np.clip(after - 1, 0, len(known) - 1)
        after = np.clip(after, 0, len(known) - 1)
        exact = known[after] == f
        bridged = (known[before] <= f) & (known[after] >= f) & (known[after] - known[before] <= max_gap)
        keep = exact | bridged
        out[part[keep]] = smooth[keep]
    inside = (out >= -EDGE_M).all(axis=1) & (out <= PITCH_METERS + EDGE_M).all(axis=1)
    out[~inside] = np.nan
    return np.clip(out, 0, PITCH_METERS) / PITCH_METERS


def pitch_positions(records, ball_boxes, fps, size):
    """Video boyunca 2B konumlar: ([{tid: (x, y)} kare başına], [top (x, y) veya None])."""
    width, height = size
    tracks = defaultdict(lambda: ([], [], []))
    for index, record in enumerate(records):
        pitch = record.get("pitch")
        status = record.get("calibration")
        ok = status is None or status in VERIFIED
        for k, (tid, cls) in enumerate(zip(record["tid"], record["cls"])):
            if cls not in (1, 2):
                continue
            frames, xy, verified = tracks[int(tid)]
            frames.append(index)
            xy.append(pitch[k] if pitch is not None else (np.nan, np.nan))
            verified.append(ok)
    players = [dict() for _ in records]
    for tid, (frames, xy, verified) in tracks.items():
        for frame, point in zip(frames, clean_track(frames, xy, fps, verified)):
            if np.isfinite(point).all():
                players[frame][tid] = (float(point[0]), float(point[1]))

    ball = np.full((len(records), 2), np.nan)
    for index, (record, box) in enumerate(zip(records, ball_boxes)):
        if box is not None and record.get("matrix") is not None:
            ball[index] = _ball_point(record["matrix"], box, width, height)
    has_box = np.asarray([box is not None for box in ball_boxes])
    known = np.flatnonzero(np.isfinite(ball).all(axis=1))
    if len(known) >= 2:
        gap = max(1, round(BALL_GAP_SECONDS * fps))
        for start, end in zip(known, known[1:]):
            if 1 < end - start <= gap and has_box[start:end + 1].all():
                t = (np.arange(start + 1, end) - start) / (end - start)
                ball[start + 1:end] = ball[start] + t[:, None] * (ball[end] - ball[start])
    margin = EDGE_M / PITCH_METERS
    balls = [(float(np.clip(x, 0, 1)), float(np.clip(y, 0, 1))) if np.isfinite(x) and -margin[0] <= x <= 1 + margin[0]
             and -margin[1] <= y <= 1 + margin[1] else None for x, y in ball]
    return players, balls


def _ball_point(matrix, box, width, height):
    x1, _, x2, y2 = box
    point = np.array([(x1 + x2) / 2 / width, y2 / height, 1.0])
    q = np.asarray(matrix, dtype=float) @ point
    return q[:2] / q[2] if abs(q[2]) > 1e-12 else (np.nan, np.nan)


def view_polygon(cv2, matrix, margin=.02):
    """Kameranın bu karede gördüğü saha bölgesi (normalize saha koordinatında çokgen) veya None.
    Saha dikdörtgeni (küçük payla) görüntüye yansıtılır, görüntü çerçevesiyle kesişir, sahaya geri taşınır."""
    if matrix is None:
        return None
    M = np.asarray(matrix, dtype=np.float64)
    try:
        inverse = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return None
    corners = np.array([[-margin, -margin, 1], [1 + margin, -margin, 1],
                        [1 + margin, 1 + margin, 1], [-margin, 1 + margin, 1]])
    q = corners @ inverse.T
    if not (np.isfinite(q).all() and ((q[:, 2] > 1e-9).all() or (q[:, 2] < -1e-9).all())):
        return None  # saha köşelerinden biri kameranın arkasında: çokgen tanımsız
    image_quad = (q[:, :2] / q[:, 2:3]).astype(np.float32)
    frame = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    if cv2.contourArea(image_quad, oriented=True) < 0:
        image_quad = image_quad[::-1].copy()
    area, polygon = cv2.intersectConvexConvex(image_quad, frame)
    if area <= 1e-6 or polygon is None or len(polygon) < 3:
        return None
    points = polygon.reshape(-1, 2).astype(np.float64)
    r = np.c_[points, np.ones(len(points))] @ M.T
    if not np.isfinite(r).all() or (np.abs(r[:, 2]) < 1e-12).any():
        return None
    pitch = np.clip(r[:, :2] / r[:, 2:3], -margin, 1 + margin)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in pitch]


class PitchTimeline:
    def __init__(self, cv2, path, fps):
        self.cv2 = cv2
        self.path = path
        self.fps = fps
        self.stream = None
        self.frames = 0
        self.calibrated_frames = 0
        self.density = np.zeros((436, 718), dtype=np.float32)
        self.team_density = {team: np.zeros_like(self.density) for team in (0, 1)}
        self.views = []  # kare başına [doğrulandı mı, çokgen] veya None (kameranın gördüğü saha bölgesi)

    def __enter__(self):
        self.stream = self.path.open("w", encoding="utf-8")
        self.stream.write('{"fps":' + json.dumps(self.fps) + ',"frames":[')
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if not error:
                self.stream.write('],"views":' + json.dumps(self.views, separators=(",", ":")) + "}")
        finally:
            self.stream.close()
        if error or not self.calibrated_frames:
            self.path.unlink(missing_ok=True)
        else:
            save_tactical_images(self.cv2, self.path.parent, self.density, self.team_density)

    def add(self, tracked, positions, ball, view=None):
        """positions: {tid: (x, y)} bu karenin temizlenmiş konumları; ball: (x, y) veya None;
        view: (doğrulandı mı, çokgen) kameranın gördüğü saha bölgesi veya None."""
        self.views.append([view[0] if view[0] == "filled" else bool(view[0]), view[1]]
                          if view is not None and view[1] else None)
        row = []
        teams = tracked.data.get("team_id")
        for index, (tid, cls) in enumerate(zip(tracked.tracker_id, tracked.class_id)):
            point = positions.get(int(tid)) if cls in (1, 2) else None
            if point is None:
                continue
            team = int(teams[index]) if teams is not None else -1
            row.append([round(point[0], 4), round(point[1], 4), int(tid), "player", team])
        if ball is not None:
            row.append([round(ball[0], 4), round(ball[1], 4), None, "ball", -1])
        if row:
            self.calibrated_frames += 1
            for x, y, _, role, team in row:
                if role == "player":
                    cell = min(435, max(0, int(y * 436))), min(717, max(0, int(x * 718)))
                    self.density[cell] += 1 / self.fps
                    if team in self.team_density:
                        self.team_density[team][cell] += 1 / self.fps
        if self.frames:
            self.stream.write(",")
        self.stream.write(json.dumps(row if row else None, separators=(",", ":")))
        self.frames += 1
