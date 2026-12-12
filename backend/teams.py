"""3. Aşama: SigLIP → UMAP → KMeans ile iki takıma ayırma (iz bazlı oylama).

Nesne sınıfları değiştirilmez. Takım: 0 / 1 = iki takım, -1 = bilinmiyor.
Takım numaraları gerçek takım adı değildir.

Eski sürümden farklar (Faz 1.6):
- Kırpıntı tüm kutu değil, **gövde/forma** bölgesi (çim, şort, komşu oyuncu azalır).
- Örnekler sadece ilk 30 sn'den değil, **her izden video boyunca** toplanır; başka bir
  kişiyle çakışan kutulardan örnek alınmaz.
- Bir izin takımı tek kırpıntıyla kilitlenmez; tüm örneklerin **çoğunluk oyu** alınır.
- Küme merkezine uzak/iki kümeye eşit uzaklıktaki örnekler **-1** sayılır
  (hakem, taraftar, bulanık kare zorla takıma girmez).
- **Kademeli kümeleme:** dengesiz küçük küme (hakem/kaleci/yanlış sınıf) ayrılır,
  kalanlarla yeniden kümelenir. Benzer renkli iki takım böylece ayrılabilir.
"""

from collections import Counter, defaultdict
from importlib.util import find_spec

import numpy as np

# İz boyunca saniyede ~2 kırpıntı: takım değişimi (iki farklı takımdan oyuncunun ID'lerinin
# yer değiştirmesi) izin ortasında da görülebilsin (identity.py). Üst sınır ~20 dk.
CROPS_PER_TRACK = 2400
MIN_CROP_SIDE = 6
FIT_SAMPLES = 600
MIN_TEAM_SHARE = .25  # iki kümeden küçüğü bundan azsa takım değil "diğer" sayılır
MAX_STAGES = 3
OTHER = -2  # kademeli kümelemede ayrılan "diğer" kümeye düşen örnek (hakem/kaleci forması)
VOTE_SHARE = .65
AMBIGUOUS_RATIO = .85  # yakın/uzak merkez mesafe oranı bunun üstündeyse kararsız


class TeamError(Exception):
    pass


def ensure_team_dependencies():
    missing = [name for name in ("transformers", "umap", "sklearn")
               if find_spec(name) is None]
    if missing:
        raise TeamError(
            "Takım ayrımı paketleri eksik: " + ", ".join(missing)
            + ". Proje klasöründe .venv\\Scripts\\python.exe -m pip install "
            "-r requirements.txt komutunu çalıştır ve sunucuyu yeniden başlat."
        )


def crop_player(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = np.asarray(box, dtype=int)
    x1, x2 = np.clip((x1, x2), 0, width)
    y1, y2 = np.clip((y1, y2), 0, height)
    crop = frame[y1:y2, x1:x2]
    return crop.copy() if crop.size else None


def torso_box(box):
    """Forma bölgesi: kutunun üst %15–%55'i, yatayda orta %60."""
    x1, y1, x2, y2 = np.asarray(box, dtype=float)
    w, h = x2 - x1, y2 - y1
    return np.asarray((x1 + .2 * w, y1 + .15 * h, x2 - .2 * w, y1 + .55 * h))


def torso_crop(frame, box):
    crop = crop_player(frame, torso_box(box))
    if crop is None or min(crop.shape[:2]) < MIN_CROP_SIDE:
        return None
    return crop


def isolated(xyxy, index, limit=.1):
    """Kutunun başka bir kişiyle örtüşen alanı kendi alanının %limit'inden az mı?"""
    box = xyxy[index]
    others = np.delete(xyxy, index, axis=0)
    if not len(others):
        return True
    ix = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    return float((ix * iy).max()) / area < limit


class CropCollector:
    """1. geçişte her izden aralıklı, temiz gövde kırpıntıları toplar."""

    def __init__(self, fps, per_track=CROPS_PER_TRACK, min_conf=.5):
        self.every = max(1, round(fps / 2))  # saniyede ~2 örnek
        self.per_track = per_track
        self.min_conf = min_conf
        self.crops = defaultdict(list)  # track_id -> [crop]
        self.frames = defaultdict(list)  # track_id -> [kare no] (crops ile aynı sıra)
        self.last = {}

    def offer(self, frame, frame_index, tracked):
        if tracked.tracker_id is None or not len(tracked):
            return
        for index, (track_id, cls, conf) in enumerate(
                zip(tracked.tracker_id, tracked.class_id, tracked.confidence)):
            track_id = int(track_id)
            if cls not in (1, 2, 3) or conf < self.min_conf or len(self.crops[track_id]) >= self.per_track:
                continue
            if frame_index - self.last.get(track_id, -10 ** 9) < self.every:
                continue
            if not isolated(tracked.xyxy, index):
                continue
            crop = torso_crop(frame, tracked.xyxy[index])
            if crop is not None:
                self.crops[track_id].append(crop)
                self.frames[track_id].append(frame_index)
                self.last[track_id] = frame_index


class TeamClassifier:
    """SigLIP ile görsel öznitelikler, UMAP ve iki küme; aykırı örnek reddi."""

    def __init__(self, device="cpu", batch_size=32):
        ensure_team_dependencies()
        try:
            import torch
            import umap
            import sklearn.cluster  # noqa: F401
            from transformers import AutoImageProcessor, SiglipVisionModel
        except ImportError as exc:
            raise TeamError(
                "Takım ayrımı paketleri yüklenemedi. requirements.txt kurulumunu kontrol et."
            ) from exc
        self.torch = torch
        self.device = f"cuda:{device}" if str(device).isdigit() else device
        self.batch_size = batch_size
        try:
            self.model = SiglipVisionModel.from_pretrained(
                "google/siglip-base-patch16-224"
            ).to(self.device).eval()
            # Sadece görüntü işliyoruz: AutoProcessor gereksiz metin tokenizer'ını
            # da yükleyip SentencePiece/Protobuf sürüm hatasına yol açabiliyor.
            self.processor = AutoImageProcessor.from_pretrained(
                "google/siglip-base-patch16-224", use_fast=False
            )
        except OSError as exc:
            raise TeamError("SigLIP yüklenemedi. İlk kullanımda internet bağlantısı gerekir.") from exc
        self.umap = umap
        self.stages = []  # [(reducer, kmeans, "diğer" küme no veya None)]
        self.team_of_cluster = None
        self.max_distance = np.inf

    def embed(self, crops):
        # OpenCV BGR → RGB.
        output = []
        with self.torch.inference_mode():
            for start in range(0, len(crops), self.batch_size):
                batch = [crop[:, :, ::-1].copy() for crop in crops[start:start + self.batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                output.append(hidden.mean(dim=1).cpu().numpy())
        return np.concatenate(output) if output else np.zeros((0, 768), dtype=np.float32)

    def _stage(self, features):
        """Tek kademe: UMAP(3B) + KMeans(2). Dönüş: (reducer, kmeans, etiketler, indirgenmiş)."""
        import inspect
        from sklearn.cluster import KMeans
        options = {}
        if "compatibility_layout" in inspect.signature(self.umap.UMAP).parameters:
            # umap 0.6+: varsayılan ileride değişecek → eşikler 0.5.x düzeniyle ayarlandı, onu sabitle.
            options["compatibility_layout"] = True
        reducer = self.umap.UMAP(
            n_components=3, n_neighbors=min(15, len(features) - 1),
            random_state=0, transform_seed=0, n_jobs=1, **options,
        )
        reduced = reducer.fit_transform(features)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=0)
        return reducer, kmeans, kmeans.fit_predict(reduced), reduced

    def fit_features(self, features):
        """Kademeli kümeleme. İki küme takım için fazla dengesizse (küçük olan < %25),
        küçük küme 'diğer' (hakem/kaleci/yanlış sınıf) sayılır ve kalan örneklerle
        UMAP + KMeans yeniden kurulur. Böylece sarı formalı bir hakem, açık mavi ve
        koyu mavi iki takımı tek kümeye itemez."""
        self.stages = []
        remaining = np.asarray(features)
        for _ in range(MAX_STAGES):
            if len(remaining) < 10:
                break
            reducer, kmeans, labels, reduced = self._stage(remaining)
            sizes = np.bincount(labels, minlength=2)
            small = int(np.argmin(sizes))
            if sizes[small] >= MIN_TEAM_SHARE * len(labels):
                nearest = np.linalg.norm(reduced - kmeans.cluster_centers_[labels], axis=1)
                median = np.median(nearest)
                mad = np.median(np.abs(nearest - median)) + 1e-6
                self.stages.append((reducer, kmeans, None))
                self.max_distance = median + 4 * 1.4826 * mad
                # Takım numarası: kalabalık küme 0 (deterministik)
                self.team_of_cluster = np.asarray([0, 1]) if sizes[0] >= sizes[1] else np.asarray([1, 0])
                return
            self.stages.append((reducer, kmeans, small))
            remaining = remaining[labels != small]
        self.stages = []
        raise TeamError("Oyuncu örnekleri iki farklı takıma ayrılamadı.")

    def predict_features(self, features):
        """Etiketler: 0/1 takım; 'diğer' kümesine düşen → OTHER (-2);
        merkezden çok uzak veya iki merkeze neredeyse eşit uzaklıktaki → -1."""
        features = np.asarray(features)
        labels = np.full(len(features), -1, dtype=int)
        if not len(features):
            return labels
        active = np.arange(len(features))
        for reducer, kmeans, small in self.stages:
            if not len(active):
                break
            reduced = reducer.transform(features[active])
            distances = np.linalg.norm(reduced[:, None, :] - kmeans.cluster_centers_[None], axis=2)
            cluster = distances.argmin(axis=1)
            if small is not None:
                labels[active[cluster == small]] = OTHER
                active = active[cluster != small]
                continue
            near, far = distances.min(axis=1), distances.max(axis=1)
            team = self.team_of_cluster[cluster]
            team[(near > self.max_distance) | (near / np.maximum(far, 1e-6) > AMBIGUOUS_RATIO)] = -1
            labels[active] = team
        return labels

    def close(self):
        self.model = None


def vote(labels, share=VOTE_SHARE):
    """-1 olmayan etiketlerin çoğunluğu yeterince baskınsa o takım, değilse -1."""
    valid = [int(label) for label in labels if label in (0, 1)]
    if not valid:
        return -1
    team, count = Counter(valid).most_common(1)[0]
    return team if count / len(valid) >= share else -1


def track_votes(labels):
    """{tid: kırpıntı etiketleri} → ({tid: takım oyu}, {tid: takıma oturmayan oran})."""
    teams = {tid: vote(own) for tid, own in labels.items()}
    other = {tid: float(np.mean(np.asarray(own) < 0)) for tid, own in labels.items()}
    return teams, other


def crop_labels(classifier, crops_by_track, player_tracks, extra_tracks=(), rng_seed=0, features_out=None):
    """Model yalnızca player_tracks ile kurulur; extra_tracks (ör. kaleci, hakem) sadece tahmin edilir.

    Dönüş: {track_id: kırpıntı başına etiket dizisi} (0/1 takım, -1 aykırı, OTHER 'diğer').
    features_out (dict) verilirse {track_id: birim uzunluklu SigLIP öznitelikleri} ile doldurulur."""
    tracks = [t for t in player_tracks if crops_by_track.get(t)]
    extra = [t for t in extra_tracks if crops_by_track.get(t) and t not in set(tracks)]
    flat, owners = [], []
    for track_id in tracks:
        for crop in crops_by_track[track_id]:
            flat.append(crop)
            owners.append(track_id)
    if len(flat) < 10:
        raise TeamError("Takım ayrımı için en az 10 oyuncu kırpıntısı gerekli.")
    features = classifier.embed(flat)
    owners = np.asarray(owners)
    rng = np.random.default_rng(rng_seed)
    fit_index = np.arange(len(flat))
    if len(fit_index) > FIT_SAMPLES:
        fit_index = np.sort(rng.choice(fit_index, FIT_SAMPLES, replace=False))
    classifier.fit_features(features[fit_index])
    labels = classifier.predict_features(features)
    if extra:
        extra_flat = [crop for t in extra for crop in crops_by_track[t]]
        extra_features = classifier.embed(extra_flat)
        owners = np.concatenate([owners, [t for t in extra for _ in crops_by_track[t]]])
        labels = np.concatenate([labels, classifier.predict_features(extra_features)])
        features = np.concatenate([features, extra_features])
    if features_out is not None:
        unit = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)
        features_out.update({track_id: unit[owners == track_id] for track_id in tracks + extra})
    return {track_id: labels[owners == track_id] for track_id in tracks + extra}
