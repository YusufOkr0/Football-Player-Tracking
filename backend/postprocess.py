"""1. geçişten sonra tüm video verisiyle yapılan düzeltmeler (offline).

- Sınıf oylaması: bir izin sınıfı tek karedeki tahmin değil, ömrü boyunca güven
  ağırlıklı çoğunluk (hakem↔oyuncu titremesini keser).
- İz birleştirme (stitching): biten bir iz ile kısa süre sonra yakında başlayan
  aynı sınıf/takımdaki iz tek kişi sayılır. Devir: yeni iz eskisi bitmeden (≤1.5 sn)
  aynı kişide başlamışsa da bağlanır; çakışan karelerde zincirin tek kutusu kalır.
- Kaleci takımı: kalecinin her karede hangi takımın oyuncularına daha yakın olduğu oylanır.
- Forma numaraları ve takım değişiminde iz bölme: identity.py.

Kare kaydı (record) alanları: xyxy (n,4), conf (n,), cls (n,), tid (n,),
pitch (n,2) veya None (ayak noktasının normalize saha konumu).
"""

from collections import Counter, defaultdict

import numpy as np

PITCH_METERS = np.asarray((105.0, 68.0))
MAX_GAP_SECONDS = 5.0
RUN_SPEED = 8.0  # m/sn; birleştirmede izin verilen ortalama hız
BODY_METERS = 1.8  # piksel ölçeği için kişi boyu
MIN_TRACK_SECONDS = .4  # daha kısa izler gürültü sayılır ve atılır (birleştirmeye de katılmaz)
MAX_OVERLAP_SECONDS = 1.5  # devir: yeni iz eskisi bitmeden en çok bu kadar önce başlamış olabilir
HANDOFF_METERS = 1.5  # devirde ortak karelerin hepsinde iki kutunun ayakları en çok bu kadar uzak


def min_track_frames(fps):
    return max(3, round(MIN_TRACK_SECONDS * fps))


def class_vote(records):
    """{tid: sınıf}: izin tüm karelerindeki güven ağırlıklı çoğunluk."""
    scores = defaultdict(Counter)
    for record in records:
        for tid, cls, conf in zip(record["tid"], record["cls"], record["conf"]):
            scores[int(tid)][int(cls)] += float(conf)
    return {tid: counter.most_common(1)[0][0] for tid, counter in scores.items()}


def class_shares(records):
    """{tid: {sınıf: güven ağırlıklı pay}}."""
    scores = defaultdict(Counter)
    for record in records:
        for tid, cls, conf in zip(record["tid"], record["cls"], record["conf"]):
            scores[int(tid)][int(cls)] += float(conf)
    return {tid: {cls: score / max(sum(counter.values()), 1e-9) for cls, score in counter.items()}
            for tid, counter in scores.items()}


# ---- forma benzerliğiyle hakem ↔ oyuncu düzeltmesi -----------------------------------
MIN_ROLE_CROPS = 4  # rol kararı için izde en az bu kadar kırpıntı
MIN_SHORT_ROLE_CROPS = 2  # daha kısa izde oyuncu → hakem ancak kırpıntıların HEPSİ hakem formasıysa
REFEREE_PROTOTYPE_SHARE = .7  # modelin en az bu payla "hakem" dediği izler hakem forması örneğidir
SIMILAR_KITS = .97  # hakem forması bir takımınkine bu kadar benziyorsa (kosinüs) görünüşe güvenilmez
TO_REFEREE_SHARE = .6  # "oyuncu" izinin kırpıntılarının bu kadarı hakem formasına en yakınsa hakem
TO_PLAYER_SHARE = .2  # "hakem" izinin kırpıntılarının en çok bu kadarı hakem formasına yakınsa oyuncu
KEEP_REFEREE_SHARE = .8  # model bu kadar emin "hakem" diyorsa görünüş tek başına oyuncu yapamaz
REFEREE_MATCH_PERCENTILE = 5  # hakem oyu için kırpıntı, hakem örneklerinin %5'i kadar hakem merkezine benzemeli
KEEPER_AREA_SHARE = .5  # karelerinin bu kadarı ceza sahasında olan iz hakeme çevrilmez (kaleci kuralına kalır)


def appearance_roles(track_class, labels, features, shares, box_share=None, unlike_referee=None):
    """Model hakemleri oyuncu, bazen oyuncuları hakem sanıyor (az örnekli sınıf, %42 karışma).
    Forma görünüşüyle düzelt: iki takımın ve hakemlerin SigLIP forma merkezleri çıkarılır
    (hakem merkezi = modelin emin olduğu hakem izleri); her kırpıntı en yakın merkeze oy verir.
    - "oyuncu" izi kırpıntılarının çoğu hakem formasına yakın VE hakem örnekleri kadar benzerse → hakem
      (yalnız "en yakın merkez" yetmez: kaleci, çimdeki beyaz leke de takımlara uzak olduğu için hakeme
      biraz daha yakın çıkıyordu); ceza sahasındaki iz (box_share ≥ .5) hakem yapılmaz → kaleci kuralı,
    - "hakem" izi kırpıntılarının çok azı hakem formasına en yakınsa (ve model çok emin değilse) → oyuncu.
      Model çok eminse sınıf kalır ama iz unlike_referee kümesine (verilmişse) eklenir: Mac7'de kenardaki
      sarı yelekli görevli ve koyu giysili kişi modelce %100 "hakem"di, kırpıntılarının hepsi bir takım
      formasına yakındı (taç çizgisindeyse saha dışı sayılır, bkz. off_pitch_tracks).
    Hakem forması bir takımınkine çok benziyorsa hiçbir şey değişmez (görünüş ayırt edemez).
    Takım merkezleri, karar verilen izin KENDİ kırpıntıları çıkarılarak kullanılır (birini dışarıda
    bırak): takım kümelemesi hakemi bir takıma koymuşsa (Mac9: açık mavi hakem beyaz takımda, 155
    kırpıntı) hakem o takımın merkezini kendine çeker ve kendini takıma benzer gösterirdi. Hakem
    merkezinde bu yapılmaz: hakem örneklerinin çoğu orta hakemdedir, onu çıkarınca merkez birkaç
    kenar izinden oluşur ve gerçek hakem "hakeme benzemez" çıkardı.
    box_share: {tid: ceza sahasındaki kare payı} (kalibre izler). Dönüş: yeni {tid: sınıf}."""
    result = dict(track_class)
    team_sum, team_count, own_part, referee_rows = {0: 0., 1: 0}, {0: 0, 1: 0}, {}, []
    for tid, own in labels.items():
        own_features = features.get(tid)
        if own_features is None or not len(own_features):
            continue
        cls = track_class.get(tid)
        if cls == 2:
            for team in (0, 1):
                rows = own_features[np.asarray(own) == team]
                if len(rows):
                    team_sum[team] = team_sum[team] + rows.sum(0)
                    team_count[team] += len(rows)
                    own_part[tid, team] = (rows.sum(0), len(rows))
        elif (cls == 3 and len(own_features) >= MIN_ROLE_CROPS
              and shares.get(tid, {}).get(3, 0) >= REFEREE_PROTOTYPE_SHARE):
            referee_rows.append(own_features)
    if not referee_rows or min(team_count.values()) < MIN_ROLE_CROPS:
        return result
    unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
    centres = np.stack([unit(team_sum[0]), unit(team_sum[1]), unit(np.concatenate(referee_rows).mean(0))])
    if max(float(centres[2] @ centres[0]), float(centres[2] @ centres[1])) >= SIMILAR_KITS:
        return result
    floor = float(np.percentile(np.concatenate(referee_rows) @ centres[2], REFEREE_MATCH_PERCENTILE))

    def centres_without(tid):
        own = centres.copy()
        for team in (0, 1):
            part_sum, part_count = own_part.get((tid, team), (0., 0))
            if part_count and team_count[team] - part_count >= MIN_ROLE_CROPS:
                own[team] = unit(team_sum[team] - part_sum)
        return own

    box_share = box_share or {}
    for tid, own_features in features.items():
        cls = track_class.get(tid)
        if cls not in (2, 3) or len(own_features) < MIN_SHORT_ROLE_CROPS:
            continue
        long_track = len(own_features) >= MIN_ROLE_CROPS
        similarity = own_features @ centres_without(tid).T
        nearest_referee = similarity.argmax(axis=1) == 2
        referee_like = float(np.mean(nearest_referee & (similarity[:, 2] >= floor)))
        if (cls == 2 and referee_like >= (TO_REFEREE_SHARE if long_track else 1.0)
                and box_share.get(tid, 0) < KEEPER_AREA_SHARE):
            result[tid] = 3  # kısa hakem parçası "oyuncu" kalırsa bir oyuncunun izine bağlanıyordu
        elif cls == 3 and float(np.mean(nearest_referee)) <= (TO_PLAYER_SHARE if long_track else 0.):
            if long_track and shares.get(tid, {}).get(3, 0) < KEEP_REFEREE_SHARE:
                result[tid] = 2
            elif unlike_referee is not None:
                unlike_referee.add(tid)
    return result


def track_summaries(records):
    """{tid: başlangıç/bitiş özeti + "points": {kare: (ayak, saha konumu veya None, boy)}}."""
    info = {}
    for frame, record in enumerate(records):
        for index, tid in enumerate(record["tid"]):
            tid = int(tid)
            box = record["xyxy"][index]
            foot = np.asarray(((box[0] + box[2]) / 2, box[3]))
            pitch = None if record.get("pitch") is None else record["pitch"][index]
            entry = info.setdefault(tid, {"start": frame, "start_foot": foot, "start_pitch": pitch,
                                          "start_h": box[3] - box[1], "frames": 0, "points": {}})
            entry.update(end=frame, end_foot=foot, end_pitch=pitch, end_h=box[3] - box[1])
            entry["frames"] += 1
            entry["points"][frame] = (foot, pitch, box[3] - box[1])
    return info


def point_distance(p, q):
    """Aynı karedeki iki kişinin ayak mesafesi (m); kalibrasyon yoksa kişi boyundan."""
    if p[1] is not None and q[1] is not None and np.isfinite(p[1]).all() and np.isfinite(q[1]).all():
        return float(np.linalg.norm((np.asarray(p[1]) - q[1]) * PITCH_METERS))
    return float(np.linalg.norm(p[0] - q[0])) / max(1.0, (p[2] + q[2]) / 2) * BODY_METERS


def handoff_cost(a, b, fps):
    """b, a bitmeden başladıysa (takipçi aynı kişiye ikinci iz açıp eskisini bırakmış ya da kimlik
    adımı iki kuyruğu farklı karelerden bölmüş): ortak karelerin hepsinde aynı yerdeyse maliyet."""
    overlap = (a["end"] - b["start"] + 1) / fps
    if b["start"] <= a["start"] or b["end"] <= a["end"] or overlap > MAX_OVERLAP_SECONDS:
        return None
    common = [f for f in range(b["start"], a["end"] + 1) if f in a["points"] and f in b["points"]]
    if not common:
        return None
    distances = [point_distance(a["points"][f], b["points"][f]) for f in common]
    if max(distances) > HANDOFF_METERS:
        return None
    return float(np.mean(distances)) / HANDOFF_METERS + .1 * overlap


def link_cost(a, b, fps):
    """a bitip b başlıyorsa birleştirme maliyeti (düşük iyi); uygun değilse None."""
    gap = (b["start"] - a["end"]) / fps
    if gap <= 0:
        return handoff_cost(a, b, fps)
    if gap > MAX_GAP_SECONDS:
        return None
    if a["end_pitch"] is not None and b["start_pitch"] is not None:
        distance = float(np.linalg.norm((np.asarray(b["start_pitch"]) - a["end_pitch"]) * PITCH_METERS))
        limit = 2.0 + RUN_SPEED * gap
    else:
        height = max(1.0, (a["end_h"] + b["start_h"]) / 2)
        distance = float(np.linalg.norm(b["start_foot"] - a["end_foot"])) / height * BODY_METERS
        limit = 2.0 + RUN_SPEED * gap * 1.5  # piksel ölçeği belirsiz + kamera hareketi
    if distance > limit:
        return None
    return distance / limit + .1 * gap


def stitch(records, fps, track_class, track_team):
    """{eski_tid: yeni_tid}. Uyumsuz sınıf veya bilinen farklı takım birleşmez. min_track_frames'ten
    kısa kırıntı izler bağlanmaz (kendi zincirleri kalır, numara verilirken atılır): aynı kişiye tek
    karelik ikinci kutu, asıl devamın bağlantısını kapıp onu uzaktaki bir ize iterdi (Mac9 #31)."""
    info = track_summaries(records)
    pairs = []
    ids = sorted(tid for tid, entry in info.items() if entry["frames"] >= min_track_frames(fps))
    for a in ids:
        for b in ids:
            if a == b or track_class.get(a) != track_class.get(b):
                continue
            ta, tb = track_team.get(a, -1), track_team.get(b, -1)
            if ta in (0, 1) and tb in (0, 1) and ta != tb:
                continue
            cost = link_cost(info[a], info[b], fps)
            if cost is not None:
                pairs.append((cost, a, b))
    successor, predecessor = {}, {}

    def chain_teams(tid):
        """tid'in bulunduğu zincirdeki bilinen takımlar."""
        head = tid
        while head in predecessor:
            head = predecessor[head]
        teams = set()
        while head is not None:
            if track_team.get(head, -1) in (0, 1):
                teams.add(track_team[head])
            head = successor.get(head)
        return teams

    for cost, a, b in sorted(pairs):
        if a in successor or b in predecessor:
            continue
        if len(chain_teams(a) | chain_teams(b)) > 1:  # a-(bilinmeyen)-b üzerinden takım çakışması
            continue
        successor[a], predecessor[b] = b, a
    mapping = {tid: tid for tid in info}
    for tid in ids:
        if tid in predecessor:
            continue
        chain, current = [], tid
        while current is not None:
            chain.append(current)
            current = successor.get(current)
        for member in chain:
            mapping[member] = tid
    return mapping


def goalkeeper_teams(records, track_class, track_team):
    """Kaleci izine, karelerde en yakın takım merkezine göre oylanmış takım."""
    votes = defaultdict(Counter)
    for record in records:
        if not len(record["tid"]):
            continue
        use_pitch = record.get("pitch") is not None
        if use_pitch:
            points = np.asarray(record["pitch"]) * PITCH_METERS
        else:
            points = np.column_stack(((record["xyxy"][:, 0] + record["xyxy"][:, 2]) / 2, record["xyxy"][:, 3]))
        tids = [int(t) for t in record["tid"]]
        classes = np.asarray([track_class.get(t) for t in tids])
        teams = np.asarray([track_team.get(t, -1) for t in tids])
        groups = [points[(classes == 2) & (teams == team)] for team in (0, 1)]
        if not all(len(group) for group in groups):
            continue
        centroids = np.asarray([group.mean(axis=0) for group in groups])
        for index in np.flatnonzero(classes == 1):
            votes[tids[index]][int(np.argmin(np.linalg.norm(centroids - points[index], axis=1)))] += 1
    result = {}
    for tid, counter in votes.items():
        team, count = counter.most_common(1)[0]
        result[tid] = team if count / sum(counter.values()) >= .6 else -1
    return result


# ---- rol düzeltmeleri (hakem / çizgi hakemi / kaleci) ------------------------------
PENALTY_X = 16.5 / 105.0  # ceza sahası derinliği (normalize)
PENALTY_HALF_Y = 20.16 / 68.0 + .03  # ceza sahası yarı genişliği + pay
NON_TEAM_SHARE = .6  # kırpıntıların bu oranı hiçbir takıma oturmuyorsa takım oyuncusu değil
MIN_NON_TEAM_CROPS = 3


def track_positions(records):
    """{tid: (kare sayısı, [normalize saha konumları])}."""
    frames, positions = Counter(), defaultdict(list)
    for record in records:
        pitch = record.get("pitch")
        for index, tid in enumerate(record["tid"]):
            tid = int(tid)
            frames[tid] += 1
            if pitch is not None and np.isfinite(pitch[index]).all():
                positions[tid].append(pitch[index])
    return {tid: (frames[tid], np.asarray(positions[tid]).reshape(-1, 2)) for tid in frames}


def in_penalty_area(xy):
    xy = np.asarray(xy).reshape(-1, 2)
    return ((xy[:, 0] < PENALTY_X) | (xy[:, 0] > 1 - PENALTY_X)) & (np.abs(xy[:, 1] - .5) < PENALTY_HALF_Y)


def penalty_area_shares(records):
    """{tid: ceza sahasındaki kare payı}; yalnız karelerinin en az yarısı kalibre izler."""
    result = {}
    for tid, (frames, xy) in track_positions(records).items():
        if len(xy) >= max(3, .5 * frames):
            result[tid] = float(in_penalty_area(xy).mean())
    return result


def reassign_roles(records, track_class, non_team_share, crop_counts):
    """Model "oyuncu" dese de forması iki takımın hiçbirine oturmayan iz (kırpıntıların
    ≥%60'ı 'diğer' küme veya aykırı) takım oyuncusu değildir: ceza sahasında duruyorsa
    kaleci, değilse hakem/çizgi hakemi sayılır. (Model hakemlerin %42'sini oyuncu sanıyor.)

    Konuma dayalı çizgi hakemi kuralı denendi ama kalibrasyon saha kenarında çok gürültülü
    (20 sn'de 90+ m x oynaması); görünüş sinyali çok daha güvenilir çıktı.
    Dönüş: yeni {tid: sınıf} (girdi değişmez)."""
    result = dict(track_class)
    positions = track_positions(records)
    for tid, cls in track_class.items():
        if cls != 2 or crop_counts.get(tid, 0) < MIN_NON_TEAM_CROPS:
            continue
        if non_team_share.get(tid, 0) < NON_TEAM_SHARE:
            continue
        frames, xy = positions.get(tid, (0, np.zeros((0, 2))))
        calibrated = len(xy) >= max(3, .5 * frames)
        result[tid] = 1 if calibrated and in_penalty_area(xy).mean() >= .5 else 3
    return result


# ---- saha dışındaki izler (beyaz çizginin dışı) --------------------------------------
OFF_PITCH_OTHER_M = .5  # takım forması olmayan iz (görevli, çizgi hakemi, file) medyanı bu kadar dışarıdaysa atılır
OFF_PITCH_TEAM_M = 2.0  # takım oyuncusu taç/korner için çizginin biraz dışında durabilir
EDGE_M = 1.0  # çizginin bu kadar içine kadar "çizgi üzerinde" sayılır
SMALL_RATIO = .65  # kutu boyu, aynı ayak yüksekliğindeki kişilerin bu oranından kısaysa ayakta oyuncu değil
MIN_RELIABLE_FRAMES = 3


def height_ratios(xyxy, min_people=6):
    """Kare içinde her kutunun boyu / aynı ayak yüksekliğinde beklenen kişi boyu.
    Beklenen boy, kişilerin (ayak y, boy) noktalarına Theil–Sen doğrusu (perspektif ~doğrusal).
    Az kişi varsa NaN."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    ratios = np.full(len(xyxy), np.nan)
    if len(xyxy) < min_people:
        return ratios
    y, h = xyxy[:, 3], xyxy[:, 3] - xyxy[:, 1]
    i, j = np.triu_indices(len(y), 1)
    dy = y[j] - y[i]
    usable = np.abs(dy) > 5
    if usable.sum() < 5:
        return ratios
    slope = np.median((h[j] - h[i])[usable] / dy[usable])
    expected = np.median(h - slope * y) + slope * y
    return np.where(expected > 1, h / np.maximum(expected, 1), np.nan)


def off_pitch_tracks(records, track_class, track_team, unlike_referee=()):
    """Saha dışında sayılan izler (kalibrasyonu güvenilir karelerin medyanıyla):
    - ayak noktası saha çizgisinin dışında: takım oyuncusuna (forması iki takımdan birine oturan)
      geniş pay, diğerlerine (çizgi hakemi, 4. hakem, kale filesi, kenardaki görevli) dar pay;
    - çizgi üzerinde/dışında duran ve boyu yanındaki oyuncuların ~yarısı olan iz (2026-12-06,
      kullanıcı videosu: uzak taç çizgisindeki küçük sabit bir nesne 60 sn boyunca "oyuncu"
      çıkıyor ve takım 0'a sayılıyordu; oturan top toplayıcı da böyle görünür);
    - çizgi üzerinde/dışında duran "hakem" izi, forması hakem formasına benzemiyorsa (unlike_referee,
      bkz. appearance_roles): kenardaki görevli/top toplayıcı. Uzak taç çizgisi kalibrasyonda birkaç
      m oynadığı için dar pay onları tutamıyordu (Mac7: medyan çizginin 0.5 m içi).
    Güvenilir karesi az olan ize karar verilmez."""
    from .field_mask import edge_meters
    from .projection import VERIFIED
    edges, ratios = defaultdict(list), defaultdict(list)
    for record in records:
        tids = [int(t) for t in record["tid"]]
        for tid, ratio in zip(tids, height_ratios(record["xyxy"])):
            if np.isfinite(ratio):
                ratios[tid].append(ratio)
        if record.get("pitch") is None or record.get("calibration") not in VERIFIED:
            continue
        for tid, distance in zip(tids, edge_meters(record["pitch"])):
            if np.isfinite(distance):
                edges[tid].append(distance)
    result = set()
    for tid, values in edges.items():
        if len(values) < MIN_RELIABLE_FRAMES:
            continue
        edge = float(np.median(values))
        team_player = track_class.get(tid) in (1, 2) and track_team.get(tid, -1) in (0, 1)
        if edge > (OFF_PITCH_TEAM_M if team_player else OFF_PITCH_OTHER_M):
            result.add(tid)
        elif edge > -EDGE_M and len(ratios[tid]) >= MIN_RELIABLE_FRAMES and np.median(ratios[tid]) < SMALL_RATIO:
            result.add(tid)
        elif edge > -EDGE_M and tid in unlike_referee and track_class.get(tid) == 3:
            result.add(tid)
    return result


def keep_rows(record, keep):
    for key in ("xyxy", "conf", "cls", "tid"):
        record[key] = record[key][keep]
    if record.get("pitch") is not None:
        record["pitch"] = record["pitch"][keep]


def drop_tracks(records, tids):
    for record in records:
        keep = np.asarray([int(t) not in tids for t in record["tid"]], dtype=bool)
        if not keep.all():
            keep_rows(record, keep)


def drop_chain_duplicates(records, mapping):
    """Devirle bağlanan izler çakışan karelerde aynı zincire iki kutu bırakır: güveni yüksek olan
    kalır (aynı numara bir karede iki kişide görünmesin). Dönüş: atılan kutu sayısı."""
    dropped = 0
    for record in records:
        roots = [mapping.get(int(tid), int(tid)) for tid in record["tid"]]
        if len(set(roots)) == len(roots):
            continue
        best = {}
        for index, root in enumerate(roots):
            if root not in best or record["conf"][index] > record["conf"][best[root]]:
                best[root] = index
        keep = np.zeros(len(roots), dtype=bool)
        keep[list(best.values())] = True
        dropped += int((~keep).sum())
        keep_rows(record, keep)
    return dropped


def refine(records, crops, fps, classifier, progress=lambda message: None, crop_frames=None, ball_zoom=None):
    """Ara adımın tamamı (analysis.py ve deneyler aynı kodu kullanır).

    records yerinde güncellenir (ID'ler forma numarası, sınıflar oylanmış). crop_frames
    ({tid: kırpıntı kareleri}) verilirse takım etiketi kalıcı değişen izler bölünür. ball_zoom
    verilirse ({kare: merkez} → {kare: (pencere, kutular, güven, saha içi, saha konumu)}, bkz.
    ball.zoom_centers / apply_zoom) top kaçan karelerde yakından aranır, ayaktaki zayıf top
    yakından doğrulanır ve top yeniden seçilir. Dönüş:
    {"team": {numara: 0/1/-1}, "ball": [kutu veya None], "ids": numara sayısı,
     "ball_marks": [kare başına işaret maskesi; kayıttaki top dizileriyle aynı uzunlukta],
     "ball_zoom_frames": yakın çekimle top bulunan kare, "ball_cleat_rejects": krampon diye atılan
     aday, "swaps": takas edilen iz çifti (takım + kaleci↔oyuncu),
     "splits": bölünen iz, "off_pitch": saha dışı diye atılan iz sayısı}
    """
    from .ball import apply_zoom, select_ball, spot_marks, zoom_centers
    from .identity import assign_numbers, split_on_team_change, swap_crossed_roles
    from .teams import crop_labels, track_votes

    progress("Sınıf oylaması ve takım ayrımı…")
    track_class = class_vote(records)
    players = [tid for tid, cls in track_class.items() if cls == 2]
    keepers = [tid for tid, cls in track_class.items() if cls == 1]
    referees = [tid for tid, cls in track_class.items() if cls == 3]
    features, unlike_referee = {}, set()
    all_labels = crop_labels(classifier, crops, players, keepers + referees, features_out=features)
    # Hakem ↔ oyuncu: model sınıfı forma görünüşüyle düzeltilir (bölmeden önceki izlerle).
    overrides = {tid: cls for tid, cls in appearance_roles(track_class, all_labels, features, class_shares(records),
                                                          penalty_area_shares(records), unlike_referee).items()
                 if cls != track_class.get(tid)}
    labels = {tid: own for tid, own in all_labels.items() if track_class.get(tid) != 3}
    swaps, splits = [], []
    if crop_frames is not None:
        labels, part_frames, swaps, splits = split_on_team_change(records, labels, crop_frames)
        labels, _, role_swaps = swap_crossed_roles(records, labels, part_frames, fps)
        swaps += role_swaps
        if swaps or splits:
            track_class = class_vote(records)
    touched = {tid for a, b, _ in swaps for tid in (a, b)} | {tid for a, _, b in splits for tid in (a, b)}
    track_class.update({tid: cls for tid, cls in overrides.items() if tid not in touched})
    labels.update({tid: own for tid, own in all_labels.items() if tid not in labels and tid not in touched})
    track_team, non_team = track_votes(labels)
    track_class = reassign_roles(records, track_class, non_team,
                                 {tid: len(own) for tid, own in labels.items()})
    track_team = {tid: team for tid, team in track_team.items() if track_class.get(tid) == 2}
    track_team.update(goalkeeper_teams(records, track_class, track_team))
    off_pitch = off_pitch_tracks(records, track_class, track_team, unlike_referee - touched)
    drop_tracks(records, off_pitch)

    progress("Kopan izler birleştiriliyor, forma numaraları veriliyor…")
    mapping = stitch(records, fps, track_class, track_team)
    handoff_duplicates = drop_chain_duplicates(records, mapping)
    numbers = assign_numbers(records, mapping, track_class, track_team, fps, min_track_frames(fps))

    progress("Top yörüngesi seçiliyor…")
    ball_frames = [{"balls": r["balls"], "conf": r["ball_conf"], "keep": r["ball_keep"],
                    "people": r["xyxy"], "pitch": r.get("ball_pitch")} for r in records]
    ball = select_ball(ball_frames, fps)
    zoomed = cleats = 0
    if ball_zoom is not None:
        progress("Top yörüngesi: kaçan ve kuşkulu kareler yakından taranıyor…")
        found = ball_zoom(zoom_centers(ball, ball_frames, fps))
        if found:
            missed = [box is None for box in ball]
            cleats = apply_zoom(ball_frames, found, fps, ball)
            ball = select_ball(ball_frames, fps)
            zoomed = sum(1 for was, box in zip(missed, ball) if was and box is not None)
    marks = [mark[:len(r["balls"])] for mark, r in zip(spot_marks(ball_frames, fps), records)]
    return {"team": numbers["team"], "ball": ball, "ids": numbers["ids"], "ball_marks": marks,
            "ball_zoom_frames": zoomed, "ball_cleat_rejects": cleats, "swaps": len(swaps), "splits": len(splits), "off_pitch": len(off_pitch),
            "duplicate_frames": numbers["dropped_duplicates"] + handoff_duplicates}
