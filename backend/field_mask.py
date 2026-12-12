"""Saha dışı tespitleri eleme (tribün, yedek kulübesi, kenar görevlileri).

Homografi varsa ayak noktası sahaya projekte edilir ve saha sınırı + pay dışındakiler atılır.
Homografi yoksa yedek yöntem: ayak çevresindeki piksellerin çim (yeşil) olup olmadığı.
Homografi varken de saha dışı görünen ama ayağı çimde olan kişi korunur (homografi hatası).
Homografinin kendisi de çimdeki kişilerle sınanır (plausible_matrix).

2026-12-06: kalibrasyon beyaz çizgilerle doğrulanmış karede (~0.5 m doğruluk) çim istisnası
yoktur: saha + VERIFIED_MARGIN_M dışındaki her şey atılır (kale filesi, pano önündeki görevli,
kenardaki yedekler de çimde durduğu için eski kural onları tutuyordu). İz bazında daha sıkı
karar (çizgi hakemi, 4. hakem) postprocess.off_pitch_tracks'ta.
"""

import numpy as np

PITCH_METERS = np.asarray((105.0, 68.0), dtype=np.float32)  # gerçek saha ölçüsü (line_calibration.py)
PEOPLE_MARGIN_M = 2.0  # taç çizgisinde koşan oyuncu kesilmesin
# plausible_matrix: çimdeki kişilerin çoğu bu payın dışındaysa homografi çürük sayılır.
LOOSE_MARGIN_M = 25.0
BALL_MARGIN_M = 3.0  # taç/korner anında top çizgi dışında olabilir
VERIFIED_MARGIN_M = 2.5  # doğrulanmış karede: taç atan oyuncu ~1-2 m dışarıda olabilir, file 2-3 m
GRASS_MIN_RATIO = .3


def feet(xyxy):
    xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    return np.column_stack(((xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]))


def to_pitch(cv2, matrix, points, width, height):
    """Görüntü pikseli → normalize saha (0..1). projection.py ile aynı dönüşüm."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if not len(points):
        return np.zeros((0, 2), dtype=np.float32)
    pixels = points / np.asarray((width, height), dtype=np.float32)
    return cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


def inside_pitch(xy, margin_m):
    margin = margin_m / PITCH_METERS
    xy = np.asarray(xy).reshape(-1, 2)
    return np.isfinite(xy).all(axis=1) & (xy >= -margin).all(axis=1) & (xy <= 1 + margin).all(axis=1)


def edge_meters(xy):
    """Normalize saha konumunun saha sınır çizgisine işaretli uzaklığı (m): dışarıda +, içeride −."""
    meters = np.asarray(xy, dtype=np.float64).reshape(-1, 2) * PITCH_METERS
    dx = np.maximum(-meters[:, 0], meters[:, 0] - PITCH_METERS[0])
    dy = np.maximum(-meters[:, 1], meters[:, 1] - PITCH_METERS[1])
    outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    return np.where((dx > 0) | (dy > 0), outside, np.maximum(dx, dy))


def grass_mask(cv2, frame, scale=4):
    """Küçültülmüş çim maskesi (HSV yeşil). Dönüş: (maske, ölçek)."""
    small = cv2.resize(frame, (frame.shape[1] // scale, frame.shape[0] // scale), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (32, 40, 35), (90, 255, 255))
    return mask > 0, scale


def on_grass(xyxy, mask, scale, min_ratio=GRASS_MIN_RATIO):
    """Ayak altındaki şerit çoğunlukla çim mi? Tribün/panolar çim değildir."""
    xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    height, width = mask.shape
    keep = np.zeros(len(xyxy), dtype=bool)
    for index, (x1, y1, x2, y2) in enumerate(xyxy / scale):
        h = max(1.0, y2 - y1)
        a, b = int(max(0, x1 - .2 * (x2 - x1))), int(min(width, x2 + .2 * (x2 - x1) + 1))
        c, d = int(max(0, y2 - .05 * h)), int(min(height, y2 + .15 * h + 1))
        patch = mask[c:d, a:b]
        keep[index] = patch.size > 0 and patch.mean() >= min_ratio
    return keep


def plausible_matrix(cv2, frame, xyxy, matrix, grass=None, min_people=3, min_share=.5):
    """Homografi makul mü? Çimde duran kişilerin çoğu sahanın çok dışına düşüyorsa hayır.

    2026-11-27 bulgusu: Mac12'de kabul edilen bazı kalibrasyonlar oyuncuları yüzlerce metre
    uzağa koyuyordu → saha filtresi karedeki tüm oyuncuları siliyordu. Tribün çim değildir,
    o yüzden çimdeki kişiler sahanın içinde (geniş payla) olmalı.
    """
    xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    if matrix is None or not len(xyxy):
        return True
    mask, scale = grass if grass is not None else grass_mask(cv2, frame)
    grounded = on_grass(xyxy, mask, scale)
    if grounded.sum() < min_people:
        return True
    height, width = frame.shape[:2]
    xy = to_pitch(cv2, matrix, feet(xyxy[grounded]), width, height)
    return float(inside_pitch(xy, LOOSE_MARGIN_M).mean()) >= min_share


def keep_on_pitch(cv2, frame, xyxy, matrix, margin_m=PEOPLE_MARGIN_M, grass=None, verified=False):
    """Sahada kalan kutular için bool maske. grass: önceden hesaplanmış grass_mask sonucu.
    verified: homografi beyaz çizgilerle doğrulandı → yalnız saha + VERIFIED_MARGIN_M (çim istisnası yok)."""
    xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    if not len(xyxy):
        return np.zeros(0, dtype=bool)
    height, width = frame.shape[:2]
    if matrix is not None and verified:
        return inside_pitch(to_pitch(cv2, matrix, feet(xyxy), width, height), VERIFIED_MARGIN_M)
    mask, scale = grass if grass is not None else grass_mask(cv2, frame)
    if matrix is None:
        return on_grass(xyxy, mask, scale)
    xy = to_pitch(cv2, matrix, feet(xyxy), width, height)
    strict = inside_pitch(xy, margin_m)
    # 2026-11-27: homografi Mac12'de oyuncuları 30-45 m dışarı koyabiliyordu (pay ne olursa
    # olsun gerçek oyuncu siliniyordu). Ayağı çimde olan kişi her zaman kalır; homografi
    # yalnızca çim OLMAYAN yerde (tribün, pist, gölge) karar verir.
    rest = ~strict
    if rest.any():
        strict[rest] = on_grass(xyxy[rest], mask, scale)
    return strict
