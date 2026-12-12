"""Top seçimi (offline): her karede "en güvenli kutu" yerine fiziksel olarak tutarlı yörünge.

1. Saha dışı (homografi varsa) ve çok düşük güvenli adaylar atılır.
2. Oyuncu ayak bölgesindeki zayıf adaylar (beyaz krampon) cezalandırılır.
3. Adaylar kareler arası hıza göre parçacıklara (tracklet) bağlanır.
4. Puanı yüksek parçacıklar önce yerleşir; fiziksel olmayan sıçramalar atılır.
5. Kısa boşluklar (≤ 0.5 sn) doğrusal olarak doldurulur.
0. (Önce) Penaltı noktası / orta nokta işareti: saha kalibrasyonuna göre bu noktaların ~1 m
   yakınında duran adaylar beyaz boya işaretidir, top değil → atılır. İstisna: adayların hemen
   ardından top o noktadan uzaklaşıyorsa (penaltı vuruşu) bunlar gerçek toptur, kalır.
6. (Sonra, isteğe bağlı) Yakın çekim (zoom_centers → analysis.py → apply_zoom): topun seçilmediği
   ama ≤1 sn yakında bilindiği karelerde bölge büyütülerek top aranır; seçilen top zayıf ve ayakta
   ise büyütülerek doğrulanır (krampon atılır). Sonra seçim tekrarlanır.

Hız sınırları piksel cinsindendir: karedeki medyan oyuncu boyu ≈ 1.8 m ölçeği verir.
"""

from bisect import bisect_left

import numpy as np

MIN_CONF = .15
BALL_SPEED = 40.0  # m/sn
BODY_METERS = 1.8
CAMERA_FACTOR = 1.5  # kamera pan'ı görünür hızı artırır
TRACKLET_GAP_SECONDS = .3
FILL_GAP_SECONDS = .5
FEET_PENALTY = .4
STRONG_CONF = .5
PITCH_METERS = np.asarray((105.0, 68.0))
SPOTS_M = np.asarray(((11.0, 34.0), (94.0, 34.0), (52.5, 34.0)))  # penaltı noktaları + orta nokta
SPOT_RADIUS_M = 1.2  # kalibrasyon hatası payıyla (doğrulanmış kare ~0.5 m)
KICK_DISTANCE_M = 4.0  # işaretten hemen sonra bu yakında hareketli top varsa penaltı vuruşudur
ZOOM_SIZE = (640, 360)  # yakın çekim penceresi (px); model bunu kendi çözünürlüğüne büyütür
ZOOM_ANCHOR_SECONDS = 1.0  # yalnız bu kadar yakında seçilmiş top varsa aranır
VERIFY_CONF = .15  # yakın çekimde bu güvene ulaşamayan zayıf ayak adayı kuşkuludur
VERIFY_SECONDS = .5  # kuşkulu aday, bu kadar yakında yakın çekimle doğrulanmış top varsa korunur
PROTECT_SPEED = 8.0  # m/sn; o doğrulamanın adaydan en çok ne kadar uzakta olabileceği (+1 m)


def in_feet_zone(box, people):
    if not len(people):
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x1, y1, x2, y2 = np.asarray(people, dtype=float).T
    h, w = y2 - y1, x2 - x1
    return bool(((cx >= x1 - .15 * w) & (cx <= x2 + .15 * w)
                 & (cy >= y2 - .25 * h) & (cy <= y2 + .05 * h)).any())


def frame_scale(people, fallback):
    """Piksel / metre; kişi yoksa son bilinen değer."""
    if not len(people):
        return fallback
    heights = np.asarray(people)[:, 3] - np.asarray(people)[:, 1]
    return float(np.median(heights)) / BODY_METERS


def spot_marks(frames, fps):
    """Kare başına bool maske: penaltı/orta nokta işareti olduğu için atılan top adayları.

    frames[i]["pitch"]: adayların normalize saha konumu (m,2) veya None (kalibrasyon yok →
    işaret kararı verilmez). İşarete yakın adayların kesintisiz dizisi (koşu), bitişinden kısa
    süre sonra aynı noktanın yakınında işaret dışında bir aday çıkmıyorsa (top vurulmadı) atılır."""
    gap = max(1, round(TRACKLET_GAP_SECONDS * fps))
    marks = [np.zeros(len(frame["balls"]), dtype=bool) for frame in frames]
    near = {}  # nokta no → [(kare, aday no)]
    moving = {}  # nokta no → [kare] işaret dışında ama KICK_DISTANCE içinde aday
    for index, frame in enumerate(frames):
        pitch = frame.get("pitch")
        if pitch is None or not len(frame["balls"]):
            continue
        meters = np.asarray(pitch, dtype=float).reshape(-1, 2) * PITCH_METERS
        distances = np.linalg.norm(meters[:, None, :] - SPOTS_M[None], axis=2)  # (m, 3)
        for candidate, row in enumerate(distances):
            if not np.isfinite(row).all():
                continue
            spot = int(np.argmin(row))
            if row[spot] <= SPOT_RADIUS_M:
                near.setdefault(spot, []).append((index, candidate))
            elif row[spot] <= KICK_DISTANCE_M:
                moving.setdefault(spot, []).append(index)
    for spot, items in near.items():
        runs, current = [], [items[0]]
        for item in items[1:]:
            if item[0] - current[-1][0] <= gap:
                current.append(item)
            else:
                runs.append(current)
                current = [item]
        runs.append(current)
        kicked_frames = np.asarray(moving.get(spot, []))
        for run in runs:
            end = run[-1][0]
            kicked = len(kicked_frames) and ((kicked_frames > end) & (kicked_frames <= end + gap)).any()
            if not kicked:
                for index, candidate in run:
                    marks[index][candidate] = True
    return marks


def select_ball(frames, fps):
    """frames: [{"balls": (m,4), "conf": (m,), "keep": (m,) bool, "people": (n,4),
    "pitch": isteğe bağlı (m,2) normalize saha konumu}]
    Dönüş: kare başına top kutusu (4,) veya None."""
    count = len(frames)
    marks = spot_marks(frames, fps)
    scale = 20.0
    candidates = []  # (kare, merkez, kutu, puan)
    scales = np.zeros(count)
    for index, frame in enumerate(frames):
        scale = frame_scale(frame["people"], scale)
        scales[index] = scale
        for box, conf, keep, mark in zip(frame["balls"], frame["conf"], frame["keep"], marks[index]):
            if not keep or mark or conf < MIN_CONF:
                continue
            score = float(conf)
            if conf < STRONG_CONF and in_feet_zone(box, frame["people"]):
                score *= FEET_PENALTY
            center = np.asarray(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            candidates.append((index, center, np.asarray(box, dtype=float), score))

    def max_step(index, frames_apart):
        return BALL_SPEED * scales[index] / fps * CAMERA_FACTOR * frames_apart + 2 * scales[index] * .3

    # 3. parçacıklar
    gap = max(1, round(TRACKLET_GAP_SECONDS * fps))
    tracklets = []  # her biri [(kare, merkez, kutu, puan)]
    active = []
    by_frame = {}
    for item in candidates:
        by_frame.setdefault(item[0], []).append(item)
    for index in range(count):
        active = [t for t in active if index - t[-1][0] <= gap]
        used = set()
        for item in sorted(by_frame.get(index, []), key=lambda c: -c[3]):
            best, best_distance = None, None
            for position, tracklet in enumerate(active):
                if position in used:
                    continue
                last = tracklet[-1]
                distance = float(np.linalg.norm(item[1] - last[1]))
                if distance <= max_step(index, index - last[0]) and (best is None or distance < best_distance):
                    best, best_distance = position, distance
            if best is None:
                tracklets.append([item])
                active.append(tracklets[-1])
                used.add(len(active) - 1)
            else:
                active[best].append(item)
                used.add(best)

    # 4. yerleştirme: uzun/güvenli parçacıklar önce; tek karelik zayıf adaylar elenir
    def strength(tracklet):
        return sum(item[3] for item in tracklet)

    chosen = [None] * count
    owner = [None] * count
    for number, tracklet in sorted(enumerate(tracklets), key=lambda pair: -strength(pair[1])):
        if len(tracklet) < 2 and tracklet[0][3] < STRONG_CONF:
            continue
        for item in tracklet:
            if chosen[item[0]] is None:
                chosen[item[0]] = item
                owner[item[0]] = number

    # fiziksel olmayan sıçramaları zayıf taraftan sil (değişiklik kalmayana kadar)
    changed = True
    while changed:
        changed = False
        previous = None
        for index in range(count):
            if chosen[index] is None:
                continue
            if previous is not None and index - previous <= gap * 2:
                distance = float(np.linalg.norm(chosen[index][1] - chosen[previous][1]))
                if distance > max_step(index, index - previous):
                    weak = index if strength(tracklets[owner[index]]) < strength(tracklets[owner[previous]]) else previous
                    chosen[weak] = owner[weak] = None
                    changed = True
                    break
            previous = index

    # 5. kısa boşluk doldurma
    fill = max(1, round(FILL_GAP_SECONDS * fps))
    result = [None if item is None else item[2] for item in chosen]
    known = [index for index in range(count) if chosen[index] is not None]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= fill and np.linalg.norm(chosen[b][1] - chosen[a][1]) <= max_step(b, b - a):
            for index in range(a + 1, b):
                t = (index - a) / (b - a)
                result[index] = chosen[a][2] * (1 - t) + chosen[b][2] * t
    return result


def window_at(center, size):
    """center çevresinde ZOOM_SIZE pencere (x0, y0, x1, y1), karenin içinde; kare zaten bu kadar
    küçükse None (büyütme kazancı yok)."""
    width, height = size
    win_w, win_h = ZOOM_SIZE
    if width <= win_w or height <= win_h:
        return None
    x0 = int(round(min(max(0.0, center[0] - win_w / 2), width - win_w)))
    y0 = int(round(min(max(0.0, center[1] - win_h / 2), height - win_h)))
    return (x0, y0, x0 + win_w, y0 + win_h)


def weak_feet(frame):
    """Karedeki zayıf (< STRONG_CONF) ve bir kişinin ayak bölgesindeki adaylar (krampon şüphesi)."""
    return np.asarray([conf < STRONG_CONF and in_feet_zone(box, frame["people"])
                       for box, conf in zip(frame["balls"], frame["conf"])], dtype=bool)


def zoom_centers(chosen, frames, fps):
    """Yakın çekim yapılacak kareler: {kare: (cx, cy)}.

    (a) Top seçilmemiş ama ≤1 sn yakında biliniyor: uzak/küçük top tam karede birkaç piksele düşüp
        kaçıyor; aynı model ~2× büyütülmüş pencerede çoğunu buluyor (4 klipte kaçan karelerin
        ~%90'ı, örneklerin hepsi gözle gerçek top). Merkez, iki uçtaki bilinen topun arası.
    (b) Seçilen top zayıf ve bir oyuncunun ayağında: krampon olabilir. Yakın çekimde model krampona
        ~0 güven veriyor, gerçek topa .4–.7 (Mac11 turuncu/beyaz kramponlar) → apply_zoom doğrular."""
    reach = max(1, round(ZOOM_ANCHOR_SECONDS * fps))
    known = [index for index, box in enumerate(chosen) if box is not None]
    middle = {index: np.asarray(((chosen[index][0] + chosen[index][2]) / 2,
                                 (chosen[index][1] + chosen[index][3]) / 2)) for index in known}
    centers = {}
    for index, box in enumerate(chosen):
        if box is not None:
            frame = frames[index]
            same = [k for k, candidate in enumerate(frame["balls"]) if np.abs(np.asarray(candidate) - box).sum() < 1e-3]
            if same and weak_feet(frame)[same[0]]:
                centers[index] = tuple(middle[index])
            continue
        k = bisect_left(known, index)
        before = known[k - 1] if k and index - known[k - 1] <= reach else None
        after = known[k] if k < len(known) and known[k] - index <= reach else None
        if before is None and after is None:
            continue
        if before is not None and after is not None:
            t = (index - before) / (after - before)
            centers[index] = tuple(middle[before] * (1 - t) + middle[after] * t)
        else:
            centers[index] = tuple(middle[before if before is not None else after])
    return centers


def apply_zoom(frames, found, fps, chosen=None):
    """found: {kare: (pencere, kutular, güven, saha içi, saha konumu veya None)}: yakın çekim
    algılamaları (tam kare koordinatında; hiç bulunmayan kare de boş dizilerle gelir).

    Pencere içindeki zayıf ayak adayı (weak_feet), yakın çekimde yanında ≥ VERIFY_CONF top yoksa
    kuşkuludur. Tek kare yetmez: sürülen gerçek top da bazı karelerde yakından bulunamıyor (Mac5:
    350'de .39, 352'de hiç), krampon ise dizi boyunca doğrulanmıyor. Kuşkulu aday ancak ±VERIFY_SECONDS
    içinde yakınında (1 m + PROTECT_SPEED × aradaki süre) yakın çekimin doğruladığı top yoksa
    krampon sayılıp atılır (keep=False). Var olan bir adayın üstüne düşmeyen yakın çekim
    algılamaları yeni aday olarak eklenir; chosen (ilk seçim) verilirse top seçilmiş karede yalnız
    seçilen aday atıldıysa (doğrulama yeni rakip aday üretip yörüngeyi zıplatmasın). Dönüş: atılan aday sayısı."""
    reach = max(1, round(VERIFY_SECONDS * fps))
    confirmed = {}  # kare -> yakın çekimde ≥ VERIFY_CONF bulunan topların merkezleri
    doubtful = []  # (kare, aday no, merkez, px/m, yakındaki yakın çekim algılamaları)
    picked = {}  # top seçilmiş kare -> seçilen adayın no'su
    for index, (window, boxes, conf, keep, pitch) in found.items():
        frame = frames[index]
        if chosen is not None and chosen[index] is not None:
            same = np.flatnonzero(np.abs(np.asarray(frame["balls"], float).reshape(-1, 4)
                                         - np.asarray(chosen[index], float)).sum(axis=1) < 1e-3)
            picked[index] = int(same[0]) if len(same) else -1
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        conf = np.asarray(conf, dtype=float)
        found_centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        confirmed[index] = found_centers[conf >= VERIFY_CONF]
        weak = weak_feet(frame)
        for k, box in enumerate(np.asarray(frame["balls"], dtype=float).reshape(-1, 4)):
            center = (box[:2] + box[2:]) / 2
            if not (weak[k] and frame["keep"][k] and window[0] <= center[0] < window[2]
                    and window[1] <= center[1] < window[3]):
                continue
            near = np.linalg.norm(found_centers - center, axis=1) <= max(6.0, box[2] - box[0])
            if not (near & (conf >= VERIFY_CONF)).any():
                doubtful.append((index, k, center, frame_scale(frame["people"], 1.0), near))
    rejected = 0
    dropped = {}  # kare -> atılan adayın üstüne düşen yakın çekim algılamaları (yeniden eklenmez)
    for index, k, center, scale, near in doubtful:
        backed = any(len(confirmed.get(other, ())) and
                     (np.linalg.norm(confirmed[other] - center, axis=1)
                      <= scale * (1.0 + PROTECT_SPEED * abs(other - index) / fps)).any()
                     for other in range(index - reach, index + reach + 1))
        if not backed:
            keep = np.asarray(frames[index]["keep"], dtype=bool).copy()
            keep[k] = False
            frames[index]["keep"] = keep
            dropped[index] = dropped.get(index, np.zeros(len(near), dtype=bool)) | near
            rejected += 1
    extra = {}
    for index, (window, boxes, conf, keep, pitch) in found.items():
        if index in picked and not (picked[index] >= 0 and not frames[index]["keep"][picked[index]]):
            continue  # top seçilmiş ve doğrulanmış: yeni rakip aday yok
        new = ~dropped.get(index, np.zeros(len(conf), dtype=bool))
        if new.any():
            extra[index] = (np.asarray(boxes).reshape(-1, 4)[new], np.asarray(conf)[new],
                            np.asarray(keep, dtype=bool)[new], None if pitch is None else np.asarray(pitch).reshape(-1, 2)[new])
    add_candidates(frames, extra)
    return rejected


def add_candidates(frames, found):
    """found: {kare: (kutular (m,4), güven (m,), saha içi (m,) bool, saha konumu (m,2) veya None)}.
    Adaylar karenin listesinin SONUNA eklenir (önceki adayların sırası, dolayısıyla kayıttaki
    top dizileriyle eşleşmesi korunur)."""
    for index, (boxes, conf, keep, pitch) in found.items():
        frame = frames[index]
        old = len(frame["balls"])
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        old_pitch = frame.get("pitch")
        if old_pitch is not None or pitch is not None:
            nan = lambda n: np.full((n, 2), np.nan)
            frame["pitch"] = np.concatenate([nan(old) if old_pitch is None else np.asarray(old_pitch, float).reshape(-1, 2),
                                             nan(len(boxes)) if pitch is None else np.asarray(pitch, float).reshape(-1, 2)])
        frame["balls"] = np.concatenate([np.asarray(frame["balls"], dtype=np.float32).reshape(-1, 4), boxes])
        frame["conf"] = np.concatenate([np.asarray(frame["conf"], dtype=float), np.asarray(conf, dtype=float)])
        frame["keep"] = np.concatenate([np.asarray(frame["keep"], dtype=bool), np.asarray(keep, dtype=bool)])
