"""Oyuncu kimliği: takıma kilitli forma numaraları (video bittikten sonra, offline).

Takipçi (BoT-SORT) oyuncular üst üste binince ID'leri yer değiştirebiliyor ya da kaybedip
yeni ID açıyor. Burada kimlik, tüm video bilindiği için sonradan kurulur:

1. **Takas / bölme** (`split_on_team_change`): bir izin gövde kırpıntılarının takım etiketi kalıcı
   olarak değişiyorsa (ör. 0,0,0 … 1,1,1), iki farklı takımdan oyuncu çakışırken takipçi ID'leri
   değiştirmiştir. Aynı çakışmada takımı ters yönde değişen ikinci iz varsa iki izin kuyrukları,
   takas edilince hareketin en sürekli olduğu karede yer değiştirir; eşi yoksa iz çakışma
   anından (başka bir kişiyle en çok örtüştüğü kare) bölünür. Kaleci ↔ oyuncu takası aynı
   mantıkla modelin kare kare sınıfından bulunur (`swap_crossed_roles`).
2. **Kopan izlerin birleşmesi** (`postprocess.stitch`): ≤5 sn içinde yakında yeniden başlayan
   aynı sınıf/takımdaki parça, kaybolan oyuncunun devamıdır ("birkaç kare önceki numara korunur").
3. **Numara havuzları** (`assign_numbers`): takım 0 → 1 (kaleci) ve 2–11, takım 1 → 12 (kaleci)
   ve 13–22, hakemler 23–29, takımı bilinmeyen ya da havuzu taşan → 30+.
   - Bir takım diğer takımın numarasını alamaz.
   - Aynı anda iki kişide aynı numara olamaz (numara, sahibi bitmeden boşa çıkmaz).
   - Yeni başlayan oyuncu önce hiç kullanılmamış numarayı alır; takımın 11 numarası da
     kullanılmışsa, boşta olanlardan son görüldüğü yer en yakın olanınkini alır (kameradan
     çıkıp geri gelen oyuncu).
   Aynı karede başlayan oyuncular macar algoritmasıyla birlikte atanır.

Sınır: aynı takımdan iki oyuncunun ID değişimi formadan anlaşılamaz (formalar aynı); onu
yalnızca takipçinin kendisi ve 2. adım düzeltebilir.
"""

from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np

SWITCH_COST = 2.5  # takım değişimi için en az 3 ardışık zıt kırpıntı etiketi gerekir
SWAP_NEAR = 1.0  # takas için iki iz değişim aralığında en az bu kadar (kişi boyu) yaklaşmalı
MAX_SWAP_ROUNDS = 3
ROLE_SWITCH_SECONDS = .4  # kaleci↔oyuncu: model sınıfı (net) en az bu kadar süre değişmeli
ROLE_SWAP_SLACK_SECONDS = 1.0  # iki izin sınıf değişim anları en çok bu kadar ayrık olabilir
GOALKEEPER_NUMBER = {0: 1, 1: 12}
OUTFIELD_NUMBERS = {0: tuple(range(2, 12)), 1: tuple(range(13, 23))}
REFEREE_NUMBERS = tuple(range(23, 30))
EXTRA_START = 30  # takımı bilinmeyen veya havuzu taşan
PITCH_METERS = np.asarray((105.0, 68.0))
RUN_SPEED = 8.0  # m/sn (postprocess.RUN_SPEED ile aynı)
FRESH_COST = 2.0
FORCED_COST = 5.0
OVERFLOW_COST = 100.0
FORBIDDEN = 1e9
DUPLICATE_OVERLAP = .5  # kutunun bu oranı başka bir kutunun içindeyse örtüşüyor sayılır
DUPLICATE_SHARE = .8  # bekleme süresinin bu oranında örtüşen parça çift tespittir


# ---- 1. takım etiketi değişen izi bölme ----------------------------------------------
def team_states(labels, switch_cost=SWITCH_COST):
    """Kırpıntı etiketlerine (0/1; diğerleri tarafsız) en az değişimle uyan 0/1 dizisi (Viterbi)."""
    count = len(labels)
    if not count:
        return []
    back = np.zeros((count, 2), dtype=int)
    cost = np.zeros(2)
    for index, label in enumerate(labels):
        emit = np.asarray([0.0 if label not in (0, 1) or label == state else 1.0 for state in (0, 1)])
        if index:
            stay, switch = cost, cost[::-1] + switch_cost
            back[index] = np.where(stay <= switch, (0, 1), (1, 0))
            cost = np.minimum(stay, switch)
        cost = cost + emit
    state = int(np.argmin(cost))
    states = [state]
    for index in range(count - 1, 0, -1):
        state = int(back[index, state])
        states.append(state)
    return states[::-1]


def change_windows(labels, frames, switch_cost=SWITCH_COST):
    """Takımın kalıcı değiştiği yerler:
    [(son eski etiketin karesi, ilk yeni etiketin karesi, eski takım, yeni takım)]."""
    states = team_states(labels, switch_cost)
    valid = [i for i, label in enumerate(labels) if label in (0, 1) and label == states[i]]
    windows = []
    for a, b in zip(valid, valid[1:]):
        if states[a] != states[b]:
            windows.append((int(frames[a]), int(frames[b]), states[a], states[b]))
    return windows


def overlap_ratio(box, others):
    if not len(others):
        return 0.0
    ix = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    return float((ix * iy).max()) / area


def crossing_frame(records, tid, first, last):
    """(first, last] arasında izin başka bir kişiyle en çok örtüştüğü kare; örtüşme yoksa orta kare."""
    best, best_overlap = None, 0.0
    for frame in range(first + 1, last + 1):
        record = records[frame]
        where = np.flatnonzero(record["tid"] == tid)
        if not len(where):
            continue
        others = np.delete(record["xyxy"], where[0], axis=0)
        overlap = overlap_ratio(record["xyxy"][where[0]], others)
        if overlap > best_overlap:
            best, best_overlap = frame, overlap
    return best if best is not None else (first + last + 1) // 2


def track_boxes(records):
    boxes = defaultdict(dict)
    for index, record in enumerate(records):
        for box, tid in zip(record["xyxy"], record["tid"]):
            boxes[int(tid)][index] = box
    return boxes


def body_gap(a, b):
    """İki kutu merkezi arası, kişi boyu cinsinden."""
    height = max(1.0, float((a[3] - a[1]) + (b[3] - b[1])) / 2)
    return float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)) / height


def swap_frame(boxes_a, boxes_b, first, last):
    """[first, last] içinde iki izin kuyrukları takas edilince sürekliliğin en iyi olduğu kare
    (takipçinin ID'leri değiştirdiği an). İki iz bu aralıkta birbirine yaklaşmıyorsa None."""
    common = [f for f in range(first, last + 1) if f in boxes_a and f in boxes_b]
    if len(common) < 2 or min(body_gap(boxes_a[f], boxes_b[f]) for f in common) > SWAP_NEAR:
        return None
    best, best_cost = None, np.inf
    for before, after in zip(common, common[1:]):
        cost = body_gap(boxes_a[before], boxes_b[after]) + body_gap(boxes_b[before], boxes_a[after])
        if cost < best_cost:
            best, best_cost = after, cost
    return best


def exchange_tails(records, labels, crop_frames, a, b, frame):
    """frame'den itibaren a ve b izlerinin kareleri ve kırpıntıları (listeler) yer değiştirir."""
    for record in records[frame:]:
        tids = record["tid"]
        is_a, is_b = tids == a, tids == b
        tids[is_a], tids[is_b] = b, a
    heads = {}
    for tid in (a, b):
        own, frames = labels.get(tid, []), crop_frames.get(tid, [])
        cut = bisect_right(frames, frame - 1)
        heads[tid] = (own[:cut], frames[:cut], own[cut:], frames[cut:])
    for tid, other in ((a, b), (b, a)):
        labels[tid] = heads[tid][0] + heads[other][2]
        crop_frames[tid] = heads[tid][1] + heads[other][3]
        if not labels[tid]:  # kırpıntısız iz (ör. kalabalıkta kaleci)
            del labels[tid], crop_frames[tid]


def swap_crossed_tracks(records, labels, crop_frames):
    """İki izin takımı aynı çakışmada ters yönde değiştiyse (0→1 ve 1→0) takipçi iki farklı
    takımdan oyuncunun ID'lerini değiştirmiştir: kuyruklar takas edilir. Dönüş: [(a, b, kare)]."""
    swaps = []
    for _ in range(MAX_SWAP_ROUNDS):
        windows = {tid: change_windows(own, crop_frames[tid]) for tid, own in labels.items()}
        boxes = track_boxes(records)
        candidates = []
        for a, wins_a in windows.items():
            for b, wins_b in windows.items():
                if b <= a:
                    continue
                for a0, a1, from_a, to_a in wins_a:
                    for b0, b1, from_b, to_b in wins_b:
                        if (from_a, to_a) != (to_b, from_b) or max(a0, b0) >= min(a1, b1):
                            continue
                        frame = swap_frame(boxes[a], boxes[b], max(a0, b0), min(a1, b1))
                        if frame is not None:
                            candidates.append((frame, a, b))
        busy, applied = set(), []
        for frame, a, b in sorted(candidates):
            if a not in busy and b not in busy:
                busy |= {a, b}
                applied.append((frame, a, b))
        if not applied:
            break
        for frame, a, b in applied:
            exchange_tails(records, labels, crop_frames, a, b, frame)
            swaps.append((a, b, frame))
    return swaps


def swap_crossed_roles(records, labels, crop_frames, fps):
    """Kaleci ↔ oyuncu kesişmesi: bir izin model sınıfı (kare kare) kaleciden oyuncuya, ötekinin
    oyuncudan kaleciye kalıcı olarak değişmiş ve iki iz o sırada yan yanaysa takipçi ID'leri
    değiştirmiştir → kuyruklar takas edilir. Kaleci formasının takım etiketi olmadığından takım
    takası bunu göremiyordu (Mac9: kaleci izi beyaz oyuncuya, oyuncu izi kaleciye geçti). Yalnız
    eşli değişim düzeltilir; tek başına sınıf değişimi (model titremesi olabilir) sınıf oyuna kalır.

    labels: {tid: kırpıntı etiketleri}, crop_frames: {tid: kare no}. Dönüş: (yeni labels (dizi),
    yeni crop_frames (liste), [(a, b, takas karesi)]). records yerinde güncellenir."""
    labels = {tid: [int(x) for x in own] for tid, own in labels.items()}
    crop_frames = {tid: [int(f) for f in crop_frames.get(tid, ())] for tid in labels}
    switch_cost = max(2.0, ROLE_SWITCH_SECONDS * fps)
    slack = max(1, round(ROLE_SWAP_SLACK_SECONDS * fps))
    roles, frames = defaultdict(list), defaultdict(list)
    for index, record in enumerate(records):
        for tid, cls in zip(record["tid"], record["cls"]):
            roles[int(tid)].append({1: 0, 2: 1}.get(int(cls), -1))  # 0 kaleci, 1 oyuncu
            frames[int(tid)].append(index)
    windows = {tid: change_windows(own, frames[tid], switch_cost) for tid, own in roles.items()}
    windows = {tid: found for tid, found in windows.items() if found}
    boxes = track_boxes(records)
    candidates = []
    for a, wins_a in windows.items():
        for b, wins_b in windows.items():
            if b <= a:
                continue
            for a0, a1, from_a, to_a in wins_a:
                for b0, b1, from_b, to_b in wins_b:
                    if (from_a, to_a) != (to_b, from_b) or max(a0, b0) - min(a1, b1) > slack:
                        continue
                    frame = swap_frame(boxes[a], boxes[b], min(a0, b0) - slack, max(a1, b1) + slack)
                    if frame is not None:
                        candidates.append((frame, a, b))
    swaps, busy = [], set()
    for frame, a, b in sorted(candidates):
        if a not in busy and b not in busy:
            busy |= {a, b}
            exchange_tails(records, labels, crop_frames, a, b, frame)
            swaps.append((a, b, frame))
    return {tid: np.asarray(own, dtype=int) for tid, own in labels.items()}, crop_frames, swaps


def split_on_team_change(records, labels, crop_frames):
    """Takım etiketi kalıcı değişen izleri düzeltir (records yerinde güncellenir):
    önce ters yönde değişen iz çiftlerinin kuyrukları takas edilir (swap_crossed_tracks), eşi
    olmayan değişimde iz çakışma anından bölünür (yeni parça stitch ile devamını bulur).

    labels: {tid: kırpıntı etiketleri}, crop_frames: {tid: kırpıntı kare no}.
    Dönüş: (yeni {tid: etiketler}, {tid: kırpıntı kareleri}, [(a, b, takas karesi)],
            [(eski tid, bölme karesi, yeni tid)])."""
    labels = {tid: [int(x) for x in own] for tid, own in labels.items()
              if len(crop_frames.get(tid, ())) == len(own)}
    crop_frames = {tid: [int(f) for f in crop_frames[tid]] for tid in labels}
    swaps = swap_crossed_tracks(records, labels, crop_frames)
    next_tid = 1 + max([int(t) for record in records for t in record["tid"]] + [0])
    plans = {}  # tid → ([bölme kareleri], [parça tid'leri])
    splits = []
    for tid, own in labels.items():
        cuts = [crossing_frame(records, tid, a, b) for a, b, _, _ in change_windows(own, crop_frames[tid])]
        if not cuts:
            continue
        ids = [tid]
        for cut in cuts:
            ids.append(next_tid)
            splits.append((tid, cut, next_tid))
            next_tid += 1
        plans[tid] = (cuts, ids)
    for index, record in enumerate(records):
        tids = record["tid"]
        for position, tid in enumerate(tids):
            plan = plans.get(int(tid))
            if plan is not None:
                tids[position] = plan[1][bisect_right(plan[0], index)]
    new_labels, new_frames = defaultdict(list), defaultdict(list)
    for tid, own in labels.items():
        cuts, ids = plans.get(tid, ([], [tid]))
        for label, frame in zip(own, crop_frames[tid]):
            part = ids[bisect_right(cuts, frame)]
            new_labels[part].append(label)
            new_frames[part].append(frame)
    return ({tid: np.asarray(values, dtype=int) for tid, values in new_labels.items()},
            dict(new_frames), swaps, splits)


# ---- 3. forma numarası havuzları -------------------------------------------------------
def pool_numbers(cls, team):
    """Bu sınıf/takımın kullanabileceği numaralar; None → 30+ (sınırsız, hep yeni numara)."""
    if cls == 3:
        return REFEREE_NUMBERS
    if team in (0, 1) and cls == 1:
        return (GOALKEEPER_NUMBER[team],)
    if team in (0, 1) and cls == 2:
        return OUTFIELD_NUMBERS[team]
    return None


def number_team(number, chain_team):
    for team in (0, 1):
        if number == GOALKEEPER_NUMBER[team] or number in OUTFIELD_NUMBERS[team]:
            return team
    return -1 if number in REFEREE_NUMBERS else chain_team


def chain_roles(mapping, records, track_class, track_team):
    """{kök: (sınıf, takım)}: zincirdeki izlerin kare ağırlıklı sınıfı ve takım oyu."""
    from .teams import vote
    frames = defaultdict(Counter)
    for record in records:
        for tid in record["tid"]:
            frames[mapping.get(int(tid))][int(tid)] += 1
    roles = {}
    for root, counts in frames.items():
        classes = Counter()
        for tid, count in counts.items():
            classes[track_class.get(tid, 2)] += count
        roles[root] = (classes.most_common(1)[0][0], vote([track_team.get(tid, -1) for tid in counts]))
    return roles


class Presence:
    """Bir zincirin kare kare varlığı: (kare, kutu, saha konumu)."""

    def __init__(self):
        self.frames, self.boxes, self.pitch = [], [], []

    def piece(self, first):
        """first karesinden sonuna kadar olan parçanın özeti (reunion_cost için)."""
        a = bisect_right(self.frames, first - 1)
        return {"start": self.frames[a], "end": self.frames[-1], "frames": len(self.frames) - a,
                "start_pitch": self.pitch[a], "end_pitch": self.pitch[-1]}


def chain_presence(records, mapping):
    presence = defaultdict(Presence)
    for index, record in enumerate(records):
        pitch = record.get("pitch")
        for k, tid in enumerate(record["tid"]):
            item = presence[mapping.get(int(tid))]
            item.frames.append(index)
            item.boxes.append(record["xyxy"][k])
            item.pitch.append(None if pitch is None else pitch[k])
    return presence


def duplicate_share(records, presence, first, last):
    """[first, last) arasında zincirin kutusunun başka bir kutuyla büyük ölçüde örtüştüğü karelerin oranı
    (aynı kişiye ikinci kutu: çift tespit)."""
    a, b = bisect_right(presence.frames, first - 1), bisect_right(presence.frames, last - 1)
    if a >= b:
        return 0.0
    hits = 0
    for frame, box in zip(presence.frames[a:b], presence.boxes[a:b]):
        others = records[frame]["xyxy"]
        same = np.all(np.isclose(others, box), axis=1)
        hits += overlap_ratio(box, others[~same]) > DUPLICATE_OVERLAP
    return hits / (b - a)


def reunion_cost(previous, chain, fps):
    """Boşta kalan numaranın son sahibi ile yeni başlayan oyuncu ne kadar uyumlu (düşük iyi)."""
    gap = max(1, chain["start"] - previous["end"]) / fps
    a, b = previous["end_pitch"], chain["start_pitch"]
    if a is None or b is None or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 1.0 + .001 * gap
    distance = float(np.linalg.norm((np.asarray(b) - a) * PITCH_METERS))
    return distance / (2.0 + RUN_SPEED * gap)


def assign_numbers(records, mapping, track_class, track_team, fps, min_frames):
    """Zincirlere havuz numarası verir, records'u numaralara çevirir, çok kısa zincirleri atar.

    Havuzu dolu olan (ör. kaleciye ikinci kutu, yanlış takıma düşen kişi) zincir, havuzda ilk
    numara boşaldığında o numaraya geçer; o ana kadarki kısmı çift tespitse ya da ≤ min_frames
    kareyse atılır, değilse 30+ alır.
    Dönüş: {"ids": kullanılan numara sayısı, "team": {numara: takım}, "class": {numara: sınıf},
            "dropped_duplicates": atılan çift tespit kare sayısı}."""
    import heapq
    from scipy.optimize import linear_sum_assignment

    roles = chain_roles(mapping, records, track_class, track_team)
    presence = {root: item for root, item in chain_presence(records, mapping).items()
                if len(item.frames) >= min_frames}
    owner = {}  # numara → son sahibinin parçası
    plan = defaultdict(list)  # kök → [(şu kareden itibaren, numara veya None=at)]
    teams, classes = {}, {}
    extra = [EXTRA_START]
    dropped = 0

    def new_extra():
        extra[0] += 1
        return extra[0] - 1

    def give(root, first, number):
        plan[root].append((first, number))
        if number is not None:
            cls, team = roles[root]
            teams[number] = number_team(number, team)
            classes[number] = cls

    heap = [(item.frames[0], root) for root, item in presence.items()]
    heapq.heapify(heap)
    while heap:
        start = heap[0][0]
        group = []
        while heap and heap[0][0] == start:
            group.append(heapq.heappop(heap)[1])
        group.sort()
        pieces = [presence[root].piece(start) for root in group]
        columns, costs = [], {}
        for row, root in enumerate(group):
            numbers = pool_numbers(*roles[root])
            for rank, number in enumerate(numbers or ()):
                previous = owner.get(number)
                if previous is None:  # erken satır ve küçük numara önce (eşitlikte belirleyici)
                    cost = FRESH_COST + .001 * rank + 1e-5 * row
                elif previous["end"] < start:  # boşta; FORCED > FRESH → ancak yeni numara kalmayınca
                    cost = FORCED_COST + reunion_cost(previous, pieces[row], fps)
                else:
                    continue
                if number not in columns:
                    columns.append(number)
                costs[row, columns.index(number)] = cost
        matrix = np.full((len(group), len(columns) + len(group)), FORBIDDEN)
        for (row, column), cost in costs.items():
            matrix[row, column] = cost
        matrix[np.arange(len(group)), len(columns) + np.arange(len(group))] = OVERFLOW_COST
        chosen = dict(zip(*linear_sum_assignment(matrix)))
        fresh = defaultdict(list)  # aynı havuzdan yeni numaralar satır sırasıyla dağıtılır
        for row, column in chosen.items():
            if column < len(columns) and columns[column] not in owner:
                fresh[pool_numbers(*roles[group[row]])].append(row)
        for rows in fresh.values():
            for row, column in zip(sorted(rows), sorted(chosen[r] for r in rows)):
                chosen[row] = column
        waiting = []
        for row in sorted(chosen):
            if chosen[row] < len(columns):
                number = columns[chosen[row]]
                owner[number] = pieces[row]
                give(group[row], start, number)
            else:
                waiting.append(row)
        for row in waiting:  # havuz dolu: ilk boşalan numarayı bekle
            root, piece = group[row], pieces[row]
            numbers = pool_numbers(*roles[root]) or ()
            free_at = [owner[n]["end"] + 1 for n in numbers if n in owner and owner[n]["end"] < piece["end"]]
            if not free_at:
                give(root, start, new_extra())
                continue
            wait = min(free_at)
            waiting = bisect_right(presence[root].frames, wait - 1) - bisect_right(presence[root].frames, start - 1)
            # Kısa bekleme (≤ min_frames): o kareler çizilmez; birkaç karelik geçici 30+ numara yanıp sönmesin.
            if waiting <= min_frames or duplicate_share(records, presence[root], start, wait) >= DUPLICATE_SHARE:
                dropped += waiting
                give(root, start, None)
            else:
                give(root, start, new_extra())
            frames = presence[root].frames
            heapq.heappush(heap, (frames[bisect_right(frames, wait - 1)], root))
    for index, record in enumerate(records):
        numbers = []
        for tid in record["tid"]:
            steps = plan.get(mapping.get(int(tid)))
            numbers.append(None if not steps else steps[bisect_right([f for f, _ in steps], index) - 1][1])
        keep = np.asarray([n is not None for n in numbers], dtype=bool)
        for key in ("xyxy", "conf", "cls", "tid"):
            record[key] = record[key][keep]
        if record.get("pitch") is not None:
            record["pitch"] = record["pitch"][keep]
        record["tid"] = np.asarray([n for n in numbers if n is not None], dtype=int)
        record["cls"] = np.asarray([classes[int(n)] for n in record["tid"]], dtype=int)
    return {"ids": len(teams), "team": teams, "class": classes, "dropped_duplicates": dropped}
