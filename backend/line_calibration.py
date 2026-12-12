"""4b. Aşama: saha kalibrasyonunu görüntüdeki beyaz çizgilere oturtma.

Keypoint modeli (pitch.pt) noktaları sık sık kaydırıyor/uyduruyor; bu modül modelin
homografisini yalnızca başlangıç ipucu olarak kullanır, kararı beyaz çizgi uyumu verir.

Yayın kamerası sabit bir konumdan (C) döner ve zoom yapar. C bir kez bulunduktan sonra her
karede yalnızca 4 parametre (pan, tilt, zoom, roll) çizgilere oturtulur → kararlı ve hızlı.
C bilinmiyorsa veya kamera değiştiyse serbest homografi (8 parametre) çizgilere oturtulur.
Hiçbiri yeterince iyi oturmazsa modelin matrisi olduğu gibi kullanılır (eski davranış).

Uyum ölçüsü (iki yönlü, kesik mesafe):
  ileri — projekte saha çizgisi noktaları görüntüde beyaz çizgiye ne kadar uzak (piksel),
  geri  — görüntüdeki çizgi pikselleri sahaya geri projekte edilince saha çizgisine ne kadar uzak.
Tek yönlü ölçü yozlaşmış çözümlere (her şeyi görüntü dışına itme vb.) kanar.

Saha koordinatı: gerçek ölçü 105 × 68 m, y=0 uzak taç çizgisi. Dışarıya verilen matris
FieldCalibration ile aynı biçimde: normalize görüntü (x/w, y/h) → normalize saha (x/L, y/W).
"""

import numpy as np
from scipy.optimize import least_squares, minimize

L, W = 105.0, 68.0
WW, WH = 640, 360  # çalışma çözünürlüğü
TOL = 3.0  # px: "çizginin üstünde" sayılma toleransı (640 px genişlikte)
GOOD_FWD, GOOD_REV = .5, .35  # iyi kare: ileri ve geri uyum oranları
OFF_PITCH_M = 1.5  # geri uyumda bundan fazla saha dışına düşen çizgi pikseli sayılmaz (file, pano, tribün)
MIN_ON_PITCH = .5
# Takip histerezisi: önceki kare doğrulanmışsa sabit konumlu kamera (PTZ) devamı için daha düşük eşik.
# Geri uyum reklam panosu/tribün çizgileri yüzünden düşebiliyor; PTZ kısıtı yanlış çözümü zaten zorlaştırır.
TRACK_FWD, TRACK_REV = .45, .25
FALLBACK_FWD = .45  # doğrulanamasa da çizgilere bu kadar oturan aday modelin matrisinden iyidir
GAP_SECONDS = 2.0  # iki uçtan doldurulan en uzun boşluk (leave-out ölçümüyle seçildi)
HOLD_SECONDS = .5  # atlanan (kısılan) karelerde son iyi matris bu kadar süre kullanılır
MIN_LINE_PIXELS = 150
MAX_LINE_SAMPLES = 450  # geri uyum için örneklenen çizgi pikseli (hız)

# ------------------------------------------------------------------ saha çizgileri


def _segment(a, b, step=1.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    count = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return a + (b - a) * np.linspace(0, 1, count)[:, None]


def pitch_segments():
    c = W / 2
    segments = [_segment((0, 0), (L, 0)), _segment((0, W), (L, W)), _segment((0, 0), (0, W)),
                _segment((L, 0), (L, W)), _segment((L / 2, 0), (L / 2, W))]
    for x0, side in ((0., 1.), (L, -1.)):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            x1 = x0 + side * depth
            segments += [_segment((x0, c - half), (x1, c - half)), _segment((x0, c + half), (x1, c + half)),
                         _segment((x1, c - half), (x1, c + half))]
        t = np.linspace(0, 2 * np.pi, 96)
        arc = np.c_[x0 + side * 11 + 9.15 * np.cos(t), c + 9.15 * np.sin(t)]
        segments.append(arc[side * (arc[:, 0] - (x0 + side * 16.5)) > 0])  # ceza yayı
    t = np.linspace(0, 2 * np.pi, 96)
    segments.append(np.c_[L / 2 + 9.15 * np.cos(t), c + 9.15 * np.sin(t)])
    return segments


SEGMENTS = pitch_segments()
POINTS = np.concatenate(SEGMENTS)
POINTS_H = np.c_[POINTS, np.ones(len(POINTS))]

_RES, _PAD = .1, 30.0  # saha mesafe alanı: 10 cm hücre, saha çevresinde 30 m pay
_pitch_field = None


def pitch_distance_field(cv2):
    """Saha düzleminde her noktanın en yakın saha çizgisine uzaklığı (metre). Bir kez hesaplanır."""
    global _pitch_field
    if _pitch_field is None:
        shape = (int((W + 2 * _PAD) / _RES), int((L + 2 * _PAD) / _RES))
        canvas = np.full(shape, 255, np.uint8)
        for segment in SEGMENTS:
            pixels = np.round((segment + _PAD) / _RES).astype(np.int32)
            cv2.polylines(canvas, [pixels], False, 0, 1)
        _pitch_field = (cv2.distanceTransform(canvas, cv2.DIST_L2, 5) * _RES).astype(np.float32)
    return _pitch_field


# ------------------------------------------------------------------ görüntü


DETECT_W, DETECT_H = 1280, 720  # ince (1-2 px) çizgiler 640'ta kaybolur: algılama 2× çözünürlükte


def line_features(cv2, frame):
    """Beyaz çizgi maskesi, mesafe alanı ve örneklenmiş çizgi pikselleri (çalışma çözünürlüğünde)."""
    small = cv2.resize(frame, (WW, WH), interpolation=cv2.INTER_AREA)
    hsv_small = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    raw_grass = cv2.inRange(hsv_small, (32, 40, 35), (90, 255, 255))
    close = lambda mask, k: cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    # Saha bölgesi küçük kapanışla seçilir: büyük kapanış ince panoyu aşıp çim renkli tribünü sahaya bağlıyordu.
    grass = close(_pitch_region(cv2, close(raw_grass, 5)), 15) & close(raw_grass, 15)
    # Taç/kale çizgisi çimin tam kenarında olabilir: kabul bölgesi çimden yalnız 1 px taşar.
    # (Eskiden 3 px: karşı taraftaki reklam panosu yazıları çizgi sayılıp taç çizgisini panoya çekiyordu.)
    near_grass = cv2.dilate(grass, np.ones((3, 3), np.uint8))
    big = cv2.resize(frame, (DETECT_W, DETECT_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    hsv_big = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
    saturation = hsv_big[..., 1]
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    # İnce çizgi çimin rengini alır: doygunluk sabit eşikle değil, çevredeki çime göre düşük olmalı.
    around = cv2.blur(saturation, (31, 31)).astype(np.float32)
    sided = _grass_both_sides(cv2, hsv_big)

    def to_work_mask(mask):
        small_mask = cv2.resize((mask & sided).astype(np.uint8) * 255, (WW, WH), interpolation=cv2.INTER_AREA)
        return (small_mask > 60) & (near_grass > 0)

    line = _long_structures(cv2, to_work_mask((top > 18) & (saturation < 120) & (saturation < .7 * around)))
    # Uzaktaki soluk çizgiler (karşı taç çizgisi) çimden az ayrışır: gevşek eşikle bulunanlar yalnız
    # çok uzun ve ince yapı oluşturuyorsa eklenir (yoksa kalibrasyon yalnız yakın çizgilere dayanıp kayıyordu).
    weak = to_work_mask((top > WEAK_TOPHAT) & (saturation < 120) & (saturation < WEAK_SATURATION * around)) & ~line
    line |= _long_structures(cv2, weak, strict=True)
    distance = cv2.distanceTransform((~line).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(line)
    if len(xs) > MAX_LINE_SAMPLES:
        pick = np.random.default_rng(0).choice(len(xs), MAX_LINE_SAMPLES, replace=False)
        xs, ys = xs[pick], ys[pick]
    return {"grass": grass > 0, "dt": distance, "count": int(line.sum()),
            "lp": np.c_[xs, ys].astype(np.float64),
            "gray": cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (64, 36))}


MIN_REGION_SHARE = .25  # çim bölgesi: en büyük parçanın bu oranından küçük çim parçaları saha değil
WEAK_TOPHAT, WEAK_SATURATION = 10, .9  # soluk çizgi eşikleri (normal: 18, .7)


SIDE_PX = 6  # algılama çözünürlüğünde (1280): boya çizgisinin iki yanında bu mesafede çim olmalı
GRASS_SATURATION = .7  # "iki yan" testinde çim: karenin çim doygunluğu medyanının en az bu oranı


def _grass_both_sides(cv2, hsv):
    """Boya çizgisinin uzak (üst) yanı ya da iki yanı (sol+sağ) çimdir. Karşı taraftaki reklam panosunun
    alt kenarı ve yazıları yalnız ALTTA (kameraya doğru) çim görür; taç/kale çizgisini panoya çekiyorlardı.
    Yakın taç çizgisinin dışı çim olmayabilir (ısınma alanı, pist): onun üstü çim olduğundan kalır.
    Yeşil panolar çimden daha az doygun olduğundan çim, karenin kendi çim doygunluğuna göre tanımlanır."""
    grass = cv2.inRange(hsv, (32, 40, 35), (90, 255, 255)) > 0
    if grass.any():
        grass &= hsv[..., 1] >= GRASS_SATURATION * np.median(hsv[..., 1][grass])
    grass = grass.astype(np.uint8)
    n = SIDE_PX + 1
    near = lambda shape, anchor: cv2.dilate(grass, np.ones(shape, np.uint8), anchor=anchor) > 0
    up = near((n, 1), (0, n - 1))  # üstteki n px içinde çim
    left, right = near((1, n), (n - 1, 0)), near((1, n), (0, 0))
    return up | (left & right)  # (up & down) da 'up' içinde


def _pitch_region(cv2, grass):
    """Çim maskesinden yalnız saha: en büyük bağlı parça (ve ona yakın büyüklüktekiler).
    Karanlık/yeşilimsi tribün bölgeleri çim rengine düşebiliyor; oradaki parlak noktalar çizgi sanılmasın."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((grass > 0).astype(np.uint8), connectivity=8)
    if count <= 2:
        return grass
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = np.r_[False, area >= MIN_REGION_SHARE * area.max()]
    return np.where(keep[labels], 255, 0).astype(np.uint8)


MIN_EXTENT = 24  # px (640 genişlikte): bundan kısa parçalar çizgi değil (krampon, çorap, yazı, kesik çizgi)


def _long_structures(cv2, line, strict=False):
    """Yalnızca uzun bağlantılı yapıları tut: oyuncular, reklam yazıları, teknik alan kesik çizgileri
    gerçek saha çizgilerinden kısa ve kompakttır. strict: gevşek eşikli (soluk) pikseller için
    iki kat uzunluk ve çok daha ince/seyrek yapı istenir."""
    joined = cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    w, h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    extent = np.hypot(w, h)
    # Dolu bir leke (oyuncu) değil: ya uzun-ince (yatay/dikey çizgi) ya da kutusunu seyrek dolduran
    # (eğik çizgi, yay, birbirine bağlı çizgi ağı).
    elongated = np.maximum(w, h) >= (8 if strict else 4) * np.minimum(w, h)
    sparse = stats[:, cv2.CC_STAT_AREA] <= (.1 if strict else .3) * w * h
    if strict:
        extent = extent / 2
    # Kalın değil: 5×5 aşındırmadan sağ çıkan piksel oranı küçük (reklam panosu şeridi kalındır).
    core = cv2.erode(joined, np.ones((5, 5), np.uint8)) > 0
    thick = np.bincount(labels[core], minlength=count) > .2 * stats[:, cv2.CC_STAT_AREA]
    keep = (extent >= MIN_EXTENT) & (elongated | sparse) & ~thick
    keep[0] = False
    return keep[labels] & line


def _sample(cv2, image, u, v):
    """Bilineer örnekleme (türevlenebilir maliyet için)."""
    return cv2.remap(image, u.astype(np.float32).reshape(-1, 1), v.astype(np.float32).reshape(-1, 1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def orient(H):
    """Homografinin işaretini, görüntünün alt-ortası kameranın önünde (z>0) olacak şekilde düzelt."""
    point = np.linalg.solve(H, np.array([WW / 2, WH * .75, 1.]))
    return -H if point[2] < 0 else H


def _project(H, points_h):
    q = points_h @ H.T
    z = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, 0] / z, q[:, 1] / z, z


def distances(cv2, H, features, cap):
    """(ileri mesafeler, görünür maske, geri mesafeler) piksel; hesaplanamazsa None."""
    u, v, z = _project(H, POINTS_H)
    visible = (z > 1e-9) & (u >= 0) & (u <= WW - 1) & (v >= 0) & (v <= WH - 1)
    if visible.sum() < 30:
        return None
    u, v = u[visible], v[visible]
    forward = np.minimum(_sample(cv2, features["dt"], u, v), cap)
    forward[~features["grass"][v.astype(int), u.astype(int)]] = cap * .5  # çizgi çim dışında
    lp = features["lp"]
    if not len(lp):
        return forward, visible, np.zeros(0), np.zeros(0, bool)
    inverse = np.linalg.inv(H)
    x, y, w = _project(inverse, np.c_[lp, np.ones(len(lp))])
    field = pitch_distance_field(cv2)
    outside = (~np.isfinite(x) | ~np.isfinite(y) | (w <= 0)
               | (x < -_PAD) | (x > L + _PAD) | (y < -_PAD) | (y > W + _PAD))
    x, y = np.where(outside, 0, x), np.where(outside, 0, y)
    meters = _sample(cv2, field, (x + _PAD) / _RES, (y + _PAD) / _RES)
    # metre → piksel: o noktadaki yerel ölçek (yarım metre adımın görüntüdeki boyu)
    u0, v0, _ = _project(H, np.c_[x, y, np.ones(len(x))])
    u1, v1, _ = _project(H, np.c_[x + .5, y, np.ones(len(x))])
    u2, v2, _ = _project(H, np.c_[x, y + .5, np.ones(len(x))])
    scale = np.hypot(u1 - u0, v1 - v0) + np.hypot(u2 - u0, v2 - v0)
    reverse = np.minimum(np.nan_to_num(meters * scale, nan=cap, posinf=cap), cap)
    reverse[outside] = cap
    off = outside | (x < -OFF_PITCH_M) | (x > L + OFF_PITCH_M) | (y < -OFF_PITCH_M) | (y > W + OFF_PITCH_M)
    return forward, visible, reverse, off


def residuals(cv2, H, features, cap):
    """Sabit uzunluklu artık vektörü; kareler toplamı = ileri ve geri ortalama karelerin toplamı."""
    size = len(POINTS) + len(features["lp"])
    try:
        d = distances(cv2, H, features, cap)
    except (np.linalg.LinAlgError, cv2.error, ValueError):
        d = None
    if d is None:
        return np.full(size, cap / np.sqrt(size / 2))
    forward, visible, reverse, _ = d
    r = np.zeros(size)
    r[:len(POINTS)][visible] = forward / np.sqrt(len(forward))
    if len(reverse):
        r[len(POINTS):] = reverse / np.sqrt(len(reverse))
    return r


def quality(cv2, H, features):
    """(ileri, geri) uyum oranı: TOL piksel içinde kalan nokta oranları."""
    try:
        d = distances(cv2, H, features, 1e3)
    except (np.linalg.LinAlgError, cv2.error, ValueError):
        d = None
    if d is None:
        return 0., 0.
    forward, _, reverse, off = d
    if not len(reverse):
        return float((forward <= TOL).mean()), 0.
    # Geri uyum yalnız sahaya düşen çizgi piksellerinde: file, reklam panosu, tribün saha çizgisi değildir.
    # Payda en az tüm piksellerin yarısı: her şeyi saha dışına atan yanlış çözüm ödüllenmesin.
    near = int(((reverse <= TOL) & ~off).sum())
    return float((forward <= TOL).mean()), near / max(int((~off).sum()), len(reverse) * MIN_ON_PITCH, 1)


def is_good(q):
    return q[0] >= GOOD_FWD and q[1] >= GOOD_REV


# ------------------------------------------------------------------ kamera modeli


def rotation(pan, tilt, roll):
    # Dünya: x sağa, y yakın taç çizgisine doğru, z YERE doğru (sağ el) → kamera yüksekliği -C[2].
    forward = np.array([np.sin(pan) * np.cos(tilt), -np.cos(pan) * np.cos(tilt), np.sin(tilt)])
    right = np.array([np.cos(pan), np.sin(pan), 0.])
    down = np.cross(forward, right)
    return np.stack([np.cos(roll) * right + np.sin(roll) * down,
                     -np.sin(roll) * right + np.cos(roll) * down, forward])


def ptz_homography(C, p):
    """p = [pan°, tilt°, 100·ln f, roll°] → saha metre → çalışma pikseli homografisi."""
    pan, tilt, roll = np.radians(p[0]), np.radians(p[1]), np.radians(p[3])
    f = np.exp(p[2] / 100)
    R = rotation(pan, tilt, roll)
    K = np.array([[f, 0, WW / 2], [0, f, WH / 2], [0, 0, 1]])
    return K @ np.c_[R[:, 0], R[:, 1], -R @ C]


PTZ_LOW = np.array([-100, -2, 100 * np.log(150), -10.])
PTZ_HIGH = np.array([100, 80, 100 * np.log(20000), 10.])


def decompose(H):
    """Düzlem homografisi → kamera konumu C (metre). Başarısızsa None."""
    T = np.array([[1, 0, -WW / 2], [0, 1, -WH / 2], [0, 0, 1.]])
    Hp = T @ H
    h1, h2 = Hp[:, 0], Hp[:, 1]
    candidates = []
    if abs(h1[2] * h2[2]) > 1e-12:
        candidates.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2]))
    if abs(h1[2] ** 2 - h2[2] ** 2) > 1e-12:
        candidates.append(-(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / (h1[2] ** 2 - h2[2] ** 2))
    candidates = [c for c in candidates if c > 0]
    if not candidates:
        return None
    f = float(np.sqrt(np.median(candidates)))
    A = np.diag([1 / f, 1 / f, 1.]) @ Hp
    scale = 2 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    r1, r2, t = scale * A[:, 0], scale * A[:, 1], scale * A[:, 2]
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    return -R.T @ t


GRID = np.array([(x, y) for x in np.linspace(40, 600, 8) for y in np.linspace(60, 340, 5)], float)


def _to_plane(H, pixels):
    try:
        x, y, w = _project(np.linalg.inv(H), np.c_[pixels, np.ones(len(pixels))])
    except np.linalg.LinAlgError:
        return None
    return np.c_[x, y]


def ptz_from_h(H, C, with_error=False):
    """C sabitken homografiyi en iyi üreten pan/tilt/zoom/roll (piksel ızgarası üzerinden)."""
    fail = (None, np.inf) if with_error else None
    centre = _to_plane(H, np.array([(WW / 2, WH / 2), (WW / 2 + 100, WH / 2)]))
    if centre is None or not np.isfinite(centre).all():
        return fail
    r0, r1 = np.r_[centre[0], 0] - C, np.r_[centre[1], 0] - C
    forward = r0 / np.linalg.norm(r0)
    pan, tilt = np.arctan2(forward[0], -forward[1]), np.arcsin(np.clip(forward[2], -1, 1))
    angle = np.arccos(np.clip(np.dot(forward, r1 / np.linalg.norm(r1)), -1, 1))
    if not (0 < tilt < 1.4) or angle <= 1e-4:
        return fail
    plane = _to_plane(H, GRID)
    usable = np.isfinite(plane).all(1) & (np.abs(plane) < 300).all(1)
    if usable.sum() < 6:
        return fail
    plane_h, grid = np.c_[plane[usable], np.ones(usable.sum())], GRID[usable]

    def fun(p):
        u, v, _ = _project(ptz_homography(C, p), plane_h)
        return np.nan_to_num(np.r_[u - grid[:, 0], v - grid[:, 1]], nan=1e3, posinf=1e3, neginf=-1e3)

    p0 = np.array([np.degrees(pan), np.degrees(tilt), 100 * np.log(np.clip(100 / np.tan(angle), 160, 19000)), 0.])
    p0 = np.clip(p0, PTZ_LOW + 1e-6, PTZ_HIGH - 1e-6)
    try:
        solution = least_squares(fun, p0, bounds=(PTZ_LOW, PTZ_HIGH), loss="soft_l1", f_scale=5, max_nfev=60)
    except ValueError:
        return fail
    if with_error:
        return solution.x, float(np.sqrt(np.median(solution.fun ** 2)))
    return solution.x


def refine_camera(C0, homographies):
    """Kamera konumunu, iyi oturmuş homografileri PTZ ile en iyi yeniden üretecek şekilde ayarla."""
    def objective(c):
        if not (-30 < c[0] < L + 30 and W < c[1] < W + 200 and -100 < c[2] < -5):
            return 1e3
        return float(np.mean([min(ptz_from_h(H, c, True)[1], 50) for H in homographies]))
    solution = minimize(objective, np.asarray(C0, float), method="Nelder-Mead",
                        options={"xatol": .3, "fatol": .05, "maxfev": 80})
    return solution.x, float(solution.fun)


# ------------------------------------------------------------------ oturtma

CONTROL = np.float32([(.15, .35), (.85, .35), (.85, .95), (.15, .95)]) * np.float32((WW, WH))


def _fit(cv2, make, x0, features, bounds=(-np.inf, np.inf), caps=(30., 10.), nfev=40):
    """Kabadan inceye: önce geniş (30 px) sonra dar (10 px) kesik mesafeyle en küçük kareler."""
    x = np.asarray(x0, float)
    for cap in caps:
        def fun(z, cap=cap):
            try:
                return residuals(cv2, make(z), features, cap)
            except (np.linalg.LinAlgError, cv2.error, ValueError):
                return np.full(len(POINTS) + len(features["lp"]), cap)
        try:
            x = least_squares(fun, x, bounds=bounds, max_nfev=nfev, diff_step=1e-3, x_scale="jac").x
        except ValueError:
            return None
    return x


def fit_ptz(cv2, C, p0, features, quick=False):
    """quick: önceki kareden devam (küçük hareket) → yalnız ince aşama, az yineleme."""
    p0 = np.clip(np.asarray(p0, float), PTZ_LOW + 1e-6, PTZ_HIGH - 1e-6)
    p = _fit(cv2, lambda z: ptz_homography(C, z), p0, features, (PTZ_LOW, PTZ_HIGH),
             *(((10.,), 12) if quick else ()))
    return None if p is None else (p, ptz_homography(C, p))


def fit_free(cv2, H0, features):
    """Serbest homografi: 4 kontrol pikselinin saha konumu (metre) oynatılır."""
    plane = _to_plane(H0, CONTROL.astype(float))
    if plane is None or not np.isfinite(plane).all() or (np.abs(plane) > 500).any():
        return None

    def make(q):
        return orient(cv2.getPerspectiveTransform(q.reshape(4, 2).astype(np.float32), CONTROL))

    q = _fit(cv2, make, plane.ravel(), features)
    return None if q is None else make(q)


# ------------------------------------------------------------------ dönüşümler


def to_work(matrix):
    """FieldCalibration matrisi (norm. görüntü → norm. config saha) → saha metre → çalışma pikseli.
    Model config ölçüsünde (120×70) çalışır; gerçek ölçüye orantıyla yaklaştırılır (yalnız ipucu)."""
    image_to_meters = np.diag([L, W, 1.]) @ np.asarray(matrix, float) @ np.diag([1 / WW, 1 / WH, 1.])
    return orient(np.linalg.inv(image_to_meters))


def to_matrix(H):
    """saha metre → çalışma pikseli homografisi → normalize görüntü → normalize saha matrisi."""
    M = np.diag([1 / L, 1 / W, 1.]) @ np.linalg.inv(H) @ np.diag([WW, WH, 1.])
    return M / M[2, 2]


# ------------------------------------------------------------------ zamansal izleyici


def cost(cv2, H, features, cap=30.):
    """Kaba arama için tek sayı: iki yönlü kesik mesafenin ortalama karesi."""
    return float(np.sum(residuals(cv2, H, features, cap) ** 2))


def _variant(H, dx, dy, scale):
    """Kayık/yanlış ölçekli ipucu varyantı: saha, görüntü merkezinin altındaki nokta çevresinde
    `scale` kadar büyütülüp (dx, dy) metre kaydırılır."""
    centre = _to_plane(H, np.array([(WW / 2, WH * .6)]))
    if centre is None or not np.isfinite(centre).all():
        return None
    cx, cy = centre[0]
    # saha → saha: p' = c + (p - c) / scale - d ;  görüntü = H · p'
    A = np.array([[1 / scale, 0, cx - cx / scale - dx], [0, 1 / scale, cy - cy / scale - dy], [0, 0, 1.]])
    return H @ A


PTZ_SEARCH = [(dp, dt, dz) for dp in (-9, -6, -3, 0, 3, 6, 9) for dt in (-2, 0, 2) for dz in (-25, 0, 25)]
HINT_SEARCH = [(dx, dy, k) for dx in (-10, -5, 0, 5, 10) for dy in (-4, 0, 4) for k in (.8, .9, 1, 1.12, 1.25)]


class LineCalibration:
    """Kare kare çizgi tabanlı kalibrasyon.

    update() her karede: önce önceki (ya da ≤3 sn önceki son iyi) kamera açısından PTZ ile
    devam eder; olmazsa modelin ipucundan PTZ, olmazsa açı çevresinde kaba arama, en son
    serbest homografi dener. Kamera konumu ilk iyi serbest oturmalardan tahmin edilir;
    sabit konum uzun süre tutmazsa yeniden tahmin edilir.
    """

    def __init__(self, cv2, fps):
        self.cv2 = cv2
        self.fps = fps
        self.memory = max(1, round(3 * fps))  # son iyi çözüm bu kadar kare ipucu olarak kalır
        self.C = None
        self.samples = []  # (kare, homografi): kamera konumu adayları
        self.anchor = None  # (kare, PTZ parametreleri): son iyi PTZ
        self.anchor_h = None  # (kare, homografi): son iyi homografi
        self.fallback_h = None  # (kare, homografi): son iyi ya da yedek homografi (kısılan kareler için)
        self.gray = None
        self.index = 0
        self.failures = 0  # C sabitken PTZ tutmayıp serbest oturmanın tuttuğu ardışık kare
        self.lost = 0  # art arda iyi oturmayan kare sayısı
        self.search_every = max(1, round(fps / 4))  # kayıpken pahalı arama saniyede ~4 kez
        self.status = "missing"
        self.last_quality = (0., 0.)
        self.counts = {"ptz": 0, "lines": 0, "model": 0, "missing": 0}
        self.log = []  # kare başına (durum, kamera konumu, PTZ, homografi): video sonunda boşluk doldurma için
        self.cuts = set()  # sahne kesmesi olan kareler (0 tabanlı)

    def invalidate(self):
        self.anchor = self.anchor_h = self.fallback_h = None

    def reject(self):
        """Son karenin sonucu dışarıda (ör. makullük testi) reddedildi: doğrulanmış sayılmasın."""
        self.invalidate()
        if self.log:
            self.log[-1] = ("missing", None, None, None)

    def gap_matrices(self, max_seconds=GAP_SECONDS):
        """Doğrulanmamış kısa boşlukları iki uçtaki doğrulanmış kamera açısından doldur.

        Yayın kamerası sabit yerde durup döner/yakınlaşır: boşluğun iki ucundaki pan/tilt/zoom/roll
        biliniyorsa aradaki kareler doğrusal ara değerle bulunur. Kesme içeren, uzun ya da ucu açık
        boşluk doldurulmaz (uydurma yok). Dönüş: {kare (0 tabanlı): matris}.
        """
        anchors = []
        for i, (status, C, p, H) in enumerate(self.log):
            if status not in ("ptz", "lines") or C is None:
                continue
            if p is None:  # serbest oturtma: sabit kamera konumuna göre açıya çevir
                p = ptz_from_h(H, C)
                if p is None:
                    continue
            anchors.append((i, np.asarray(C, float), np.asarray(p, float)))
        limit = max(1, round(max_seconds * self.fps))
        filled = {}
        for (a, Ca, pa), (b, Cb, pb) in zip(anchors, anchors[1:]):
            gap = range(a + 1, b)
            if not len(gap) or len(gap) > limit or not np.allclose(Ca, Cb, atol=.5):
                continue
            if any(self.log[i][0] in ("ptz", "lines") for i in gap) or any(i in self.cuts for i in range(a + 1, b + 1)):
                continue
            for i in gap:
                t = (i - a) / (b - a)
                H = ptz_homography(Ca, pa + t * (pb - pa))
                if np.isfinite(H).all():
                    filled[i] = to_matrix(H)
        return filled

    def _recent(self, item, seconds=None):
        limit = self.memory if seconds is None else seconds * self.fps
        return None if item is None or self.index - item[0] > limit else item[1]

    def _cut(self, features):
        cut = self.gray is not None and np.mean(self.cv2.absdiff(self.gray, features["gray"])) > 45
        self.gray = features["gray"]
        if cut:
            self.cuts.add(self.index - 1)
        return cut

    def _estimate_camera(self):
        centres = []
        for _, H in self.samples:
            C = decompose(H)
            if C is not None and -30 < C[0] < L + 30 and W < C[1] < W + 200 and 5 < -C[2] < 90:
                centres.append(C)
        if len(centres) < 4:
            return
        C0 = np.median(np.array(centres), axis=0)
        C, error = refine_camera(C0, [H for _, H in self.samples[-6:]])
        if error < 8:
            self.C, self.failures = C, 0

    def update(self, frame, model_matrix, strong_hint=None):
        """Dönüş: (matris veya None, durum). Durum: ptz | lines | model | missing.

        strong_hint: isteğe bağlı fonksiyon (kare → saha metre→çalışma pikseli homografisi veya None),
        ör. SoccerNet'te eğitilmiş NBJW modeli. Pahalı olduğundan yalnız gerektiğinde çağrılır:
        önceki kareden devam tutmazsa ya da saniyede bir doğrulama için."""
        cv2 = self.cv2
        self.index += 1
        # Kayıpken her karede arama pahalı: ilk 2 sn saniyede ~4, sonra saniyede 1 deneme.
        every = self.search_every if self.lost <= 2 * self.fps else max(1, round(self.fps))
        if self.lost and self.lost % every:
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            self._cut({"gray": cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)})
            return self._finish(None, self._held(model_matrix))
        features = line_features(cv2, frame)
        if self._cut(features):
            self.invalidate()
        model_h = None
        if model_matrix is not None:
            try:
                model_h = to_work(model_matrix)
            except np.linalg.LinAlgError:
                model_h = None
        if features["count"] < MIN_LINE_PIXELS:
            return self._finish(None, model_matrix)

        best = None  # (uyum, homografi, ptz parametreleri)

        def consider(H, p=None):
            nonlocal best
            if H is None or not np.isfinite(H).all():
                return
            q = quality(cv2, H, features)
            if best is None or q[0] + q[1] > best[0][0] + best[0][1]:
                best = (q, H, p)

        good = lambda: best is not None and self._accept(best)
        anchor = self._recent(self.anchor)
        if self.C is not None:
            if anchor is not None:
                fit = fit_ptz(cv2, self.C, anchor, features, quick=self.lost == 0)
                if fit is not None:
                    consider(fit[1], fit[0])
                if not good() and self.lost == 0:  # hızlı devam tutmadı: tam oturtma
                    fit = fit_ptz(cv2, self.C, anchor, features)
                    if fit is not None:
                        consider(fit[1], fit[0])
        periodic = self.index % max(1, round(self.fps)) == 0
        strong = None
        if strong_hint is not None and (not good() or periodic):
            try:
                strong = strong_hint(frame)
            except Exception:  # ipucu modeli hata verirse eski davranış sürer
                strong = None
            if strong is not None:
                strong = orient(strong)
        hints = [H for H in (strong, model_h) if H is not None]
        if self.C is not None:
            hint = None
            # İpucu: devam başarısızsa ya da saniyede bir (yanlış yerel çözümde takılmamak için).
            for H in hints:
                if good() and not periodic:
                    break
                p0 = ptz_from_h(H, self.C)
                if p0 is not None:
                    hint = p0 if hint is None else hint
                    fit = fit_ptz(cv2, self.C, p0, features)
                    if fit is not None:
                        consider(fit[1], fit[0])
            if not good():  # kaba arama: son iyi açı (ya da ipucu) çevresinde ızgara
                base = anchor if anchor is not None else hint
                if base is not None:
                    starts = sorted((cost(cv2, ptz_homography(self.C, p), features), tuple(p)) for p in
                                    (np.clip(base + (dp, dt, dz, 0), PTZ_LOW + 1e-6, PTZ_HIGH - 1e-6)
                                     for dp, dt, dz in PTZ_SEARCH))
                    for _, p in starts[:2]:
                        fit = fit_ptz(cv2, self.C, p, features)
                        if fit is not None:
                            consider(fit[1], fit[0])
        if good():
            if best[2] is not None:
                self.failures = 0
            return self._finish(best, model_matrix)

        ptz_best, best = best, None
        starts = [H for H in (strong, self._recent(self.anchor_h), model_h) if H is not None]
        for H in starts:
            consider(fit_free(cv2, H, features))
            if good():
                break
        if not good() and model_h is not None:  # ipucu kayık/yanlış ölçekliyse: varyantlar
            variants = [_variant(model_h, dx, dy, k) for dx, dy, k in HINT_SEARCH if dx or dy or k != 1]
            ranked = sorted(((cost(cv2, H, features), i) for i, H in enumerate(variants) if H is not None))
            for _, i in ranked[:3]:
                consider(fit_free(cv2, variants[i], features))
                if good():
                    break
        if good():
            if self.C is None:
                if not self.samples or self.index - self.samples[-1][0] >= 3:
                    self.samples.append((self.index, best[1]))
                    self.samples = self.samples[-12:]
                    self._estimate_camera()
            else:
                self.failures += 1
                if self.failures > 2 * self.fps:  # kamera konumu tutmuyor: yeniden tahmin et
                    self.C, self.samples, self.failures = None, [], 0
        elif ptz_best is not None and (best is None or sum(ptz_best[0]) >= sum(best[0])):
            best = ptz_best
        return self._finish(best, model_matrix)

    def _accept(self, best):
        q, _, p = best
        if is_good(q):
            return True
        return p is not None and self.lost == 0 and q[0] >= TRACK_FWD and q[1] >= TRACK_REV

    def _held(self, model_matrix):
        """Kısılan karede: son iyi/yedek matris yakınsa onu, değilse modelinkini döndür."""
        recent = self._recent(self.fallback_h, HOLD_SECONDS)
        return to_matrix(recent) if recent is not None else model_matrix

    def _finish(self, best, model_matrix):
        if best is not None and self._accept(best):
            q, H, p = best
            if p is not None:
                self.anchor = (self.index, p)
            self.anchor_h = (self.index, H)
            self.last_quality = q
            self.status = "ptz" if p is not None else "lines"
            self.lost = 0
            self.counts[self.status] += 1
            self.fallback_h = (self.index, H)
            self.log.append((self.status, None if self.C is None else self.C.copy(), p, H))
            return to_matrix(H), self.status
        self.last_quality = best[0] if best is not None else (0., 0.)
        if best is not None and best[0][0] >= FALLBACK_FWD and np.isfinite(best[1]).all():
            # Doğrulanmadı ama çizgilere modelin ipucundan iyi oturuyor: onu kullan (durum yine "model").
            self.fallback_h = (self.index, best[1])
            model_matrix = to_matrix(best[1])
        self.status = "model" if model_matrix is not None else "missing"
        self.lost += 1
        self.counts[self.status] += 1
        self.log.append((self.status, None, None, None))
        return model_matrix, self.status
