"""Colab not defterini üretir (colab/soccernet_player_v2.ipynb).

Not defteri mevcut YOLOv8x modelinden (player_v1.pt = models/player.pt) devam eder:
SoccerNet GSR 2025 + Roboflow v20 ile ince ayar → player_v2.pt. Her GPU'da çalışır
(T4 / L4 / A100); oturum koparsa "Tümünü çalıştır" kaldığı yerden sürdürür.
Yerel deneme: tools/test_colab_notebook.py (dönüştürücüyü sahte veriyle sınar).
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "soccernet_player_v2.ipynb"
CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip()})


def code(text):
    text = text.strip()
    ast.parse("\n".join(l for l in text.splitlines() if not l.lstrip().startswith(("!", "%"))))
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text})


md(r"""
# Taç Çizgisi — oyuncu modeli v2 (YOLOv8x'ten devam · SoccerNet GSR + Roboflow)

Mevcut modelimiz (`player_v1.pt`, YOLOv8x, 1280 px) **kaldığı yerden ince ayarla** eğitilir. Mimari aynı
kaldığı için yeni model uygulamaya doğrudan takılır.

### Bir kez yapılacak hazırlık
1. Google Drive'da **`TacCizgisi`** klasörü aç, içine projedeki **`colab/baslangic_paketi.zip`** dosyasını yükle
   (~150 MB: `player_v1.pt` + Roboflow v20). Drive'da **~5 GB boş yer** olsun (veri önbelleği + ağırlıklar).
2. Colab: **Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU** (A100 > L4 > T4; hangisi varsa).
3. **Çalışma zamanı → Tümünü çalıştır.** Drive izni istenince onayla.

### Ne yapar?
- GPU belleğine göre profil seçer (veri miktarı, epoch, batch otomatik).
- İlk çalıştırmada SoccerNet `SN-GSR-2025` verisini (train+valid+test zip, ~30 GB) Colab diskine indirir,
  her klipten seyrek kare seçip YOLO biçimine çevirir (`ball / goalkeeper / player / referee`;
  rolü `other` olan görevli/top toplayıcı **etiketlenmez** → model onları oyuncu saymamayı öğrenir) ve
  sonucu **Drive'a `soccernet_yolo.zip`** olarak kaydeder (~2 GB). Sonraki oturumlar 30 GB'ı yeniden indirmez.
- Roboflow görüntüleri 576×576'ya sündürülmüş (oyuncular olduğundan ince) → 1280×720'ye geri açılır.
- v1'den ince ayar → **v2**; her epoch sonunda ağırlıklar Drive'a (`TacCizgisi/runs/player_v2`) yazılır.
- Sonunda v1 ↔ v2'yi sınıf bazında karşılaştırır.

### Kaba süre tahmini (ölçülmedi; Ultralytics ilk epoch'ta gerçek süreyi gösterir)
| GPU | SoccerNet karesi | Epoch | Toplam |
|---|---|---|---|
| A100 (≥35 GB) | ~8 600 (her 10. kare) | 40 | ~3–5 saat |
| L4 (~22 GB) | ~4 300 (her 20. kare) | 30 | ~4–6 saat |
| T4 (~15 GB, ücretsiz) | ~2 900 (her 30. kare) | 20 | ~5–8 saat, birkaç oturuma bölünür |

**Oturum koparsa:** aynı not defterinde yine **Tümünü çalıştır** — veri Drive'dan gelir, eğitim `last.pt`'den
devam eder (farklı GPU'da da olur; batch yeniden hesaplanır).

### Bitince
Drive'dan **`TacCizgisi/player_v2.pt`** ve **`TacCizgisi/karsilastirma_v1_player_v2.json`** dosyalarını indir,
projede `training/colab_sonuc/` klasörüne koy. Asıl karar yerelde Mac videolarındaki benchmark ile verilir
(Mac videoları eğitime girmez, yalnızca test):
`$env:PLAYER_MODEL="training/colab_sonuc/player_v2.pt"; .\.venv\Scripts\python.exe tools/benchmark.py --label v2 --mode balanced`

Lisans notu: SoccerNet GSR Hugging Face kartında GPL-3.0; araştırma amaçlı paylaşılıyor, ticari kullanım öncesi kontrol et.
""")

code(r"""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install "ultralytics==8.4.215" "huggingface_hub>=0.24"
""")

md("## 1 · Ayarlar")
code(r"""
import os
from pathlib import Path

# Başlangıç ağırlığı: mevcut YOLOv8x modelimizden devam (önerilen).
# Mimari denemesi için 'yolo11x.pt' ya da 'yolo26x.pt' yazılabilir (COCO'dan başlar, daha çok epoch ister,
# uygulamada ayrıca benchmark gerekir).
BASE = 'player_v1.pt'
RUN_NAME = 'player_v2' if BASE == 'player_v1.pt' else f'player_v2_{Path(BASE).stem}'

DRIVE = Path('/content/drive/MyDrive/TacCizgisi')
RUNS = DRIVE / 'runs'
CACHE_ZIP = DRIVE / 'soccernet_yolo.zip'   # dönüştürülmüş SoccerNet (sonraki oturumlar için)
WORK = Path('/content/work')               # hızlı yerel disk
RAW = WORK / 'soccernet_raw'               # indirilen zip'ler (dönüştürmeden sonra silinir)
DATA = WORK / 'data'                       # YOLO verisi

SN_SPLITS = {'train': 'train', 'valid': 'train', 'test': 'sn_val'}  # SoccerNet split -> bizim kullanım
TRAIN_STRIDE = 10   # train/valid kliplerinden her 10. kare (25 fps -> 2.5 kare/sn); GPU profili seyreltir
VAL_STRIDE = 50     # test kliplerinden her 50. kare (2 sn) -> doğrulama
TARGET_W = 1280     # kareler 1920 -> 1280 genişliğe küçültülür (eğitim zaten 1280; disk/CPU tasarrufu)
MIN_BOX_PX = 2      # bundan küçük kutular atılır (orijinal piksel)

IMGSZ = 1280        # v1 1280 ile eğitildi; uygulama 960-1280 kullanıyor
PATIENCE = 10
BATCH = 0.70        # AutoBatch: GPU belleğinin %70'i. Bellek hatası (CUDA OOM) olursa tamsayı yaz, ör. 2 ya da 4
WORKERS = min(8, os.cpu_count() or 2)
SAVE_TO_DRIVE = True  # dönüştürülmüş veriyi Drive'a kaydet (~2 GB)
NAMES = ['ball', 'goalkeeper', 'player', 'referee']   # uygulamadaki sınıf sırası, değiştirme
""")

code(r"""
from google.colab import drive
drive.mount('/content/drive')
assert (DRIVE / 'baslangic_paketi.zip').is_file(), "Önce TacCizgisi/baslangic_paketi.zip dosyasını Drive'a yükle"
RUNS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

import zipfile, cv2
if not (DATA / 'player_v1.pt').is_file():
    with zipfile.ZipFile(DRIVE / 'baslangic_paketi.zip') as z:
        z.extractall(DATA)

# Roboflow v20 576x576'ya sündürülmüş (16:9 kare yatayda sıkışmış). Etiketler normalize olduğundan
# görüntüyü 1280x720'ye geri açmak yeterli; oyuncular gerçek en-boy oranına döner.
fixed = 0
for p in (DATA / 'roboflow_v20').glob('*/images/*.jpg'):
    im = cv2.imread(str(p))
    if im is not None and im.shape[0] == im.shape[1]:
        cv2.imwrite(str(p), cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])
        fixed += 1
for split in ('train', 'valid', 'test'):
    print('roboflow', split, len(list((DATA / 'roboflow_v20' / split / 'images').glob('*.jpg'))), 'görüntü')
print('en-boy oranı düzeltilen:', fixed)
""")

md("## 2 · GPU profili")
code(r"""
import torch
assert torch.cuda.is_available(), 'GPU yok: Çalışma zamanı -> Çalışma zamanı türünü değiştir -> GPU'
mem = torch.cuda.get_device_properties(0).total_memory / 2**30
if mem >= 35:
    PROFILE = {'ad': 'büyük (A100/H100)', 'secim': 1, 'epochs': 40}
elif mem >= 20:
    PROFILE = {'ad': 'orta (L4/A10)', 'secim': 2, 'epochs': 30}
else:
    PROFILE = {'ad': 'küçük (T4/V100)', 'secim': 3, 'epochs': 20}
print(f"{torch.cuda.get_device_name(0)} · {mem:.0f} GB -> profil {PROFILE['ad']}: "
      f"SoccerNet her {TRAIN_STRIDE * PROFILE['secim']}. kare, {PROFILE['epochs']} epoch, "
      f"batch {'AutoBatch' if BATCH < 1 else BATCH}, {WORKERS} işçi")
print('Not: devam eden bir eğitimde epoch sayısı ilk başlatmadaki gibi kalır.')
""")

md("## 3 · SoccerNet verisi (önbellek varsa Drive'dan, yoksa indir + dönüştür)")
code(r"""
import json, shutil, zipfile

READY = (DATA / 'soccernet_ok.json').is_file()
if not READY and CACHE_ZIP.is_file():
    print('Drive önbelleği bulundu, açılıyor:', CACHE_ZIP)
    local = WORK / CACHE_ZIP.name
    shutil.copy(CACHE_ZIP, local)
    with zipfile.ZipFile(local) as z:
        z.extractall(DATA)
    local.unlink()
    READY = (DATA / 'soccernet_ok.json').is_file()

if READY:
    print('SoccerNet verisi hazır:', json.loads((DATA / 'soccernet_ok.json').read_text(encoding='utf-8')).get('ozet'))
else:
    from huggingface_hub import snapshot_download
    try:
        from google.colab import userdata
        token = userdata.get('HF_TOKEN')   # veri seti erişim isterse: Colab "Secrets" içine HF_TOKEN ekle
    except Exception:
        token = None
    need = [f'*{s}.zip' for s in SN_SPLITS if not list(RAW.rglob(f'{s}.zip'))]
    if need:
        print('İndiriliyor (~30 GB):', need)
        try:
            snapshot_download(repo_id='SoccerNet/SN-GSR-2025', repo_type='dataset', local_dir=str(RAW),
                              allow_patterns=need, token=token, max_workers=8)
        except Exception as exc:
            raise RuntimeError(
                'SoccerNet indirilemedi. Hugging Face\'te SoccerNet/SN-GSR-2025 sayfasında erişim koşulu varsa kabul et, '
                'huggingface.co/settings/tokens adresinden "read" token al ve Colab solundaki anahtar simgesi '
                '(Secrets) içine HF_TOKEN adıyla ekle; sonra bu hücreyi yeniden çalıştır.') from exc
    SN_ZIPS = {s: next(RAW.rglob(f'{s}.zip')) for s in SN_SPLITS}
    for s, p in SN_ZIPS.items():
        print(p.name, round(p.stat().st_size / 2**30, 2), 'GB')
""")

code(r"""
# Etiket biçimini ekrana yaz (yalnız ilk dönüştürmede). TrackLab yükleyicisine göre beklenen:
# images[].{image_id, file_name, width, height, is_labeled}, annotations[].{image_id, supercategory,
# bbox_image{x_center, y_center, w, h}, attributes{role, team, jersey}}; rol: player/goalkeeper/referee/ball/other.
import collections

def label_members(zf):
    return sorted(n for n in zf.namelist() if n.endswith('Labels-GameState.json'))

if not READY:
    with zipfile.ZipFile(SN_ZIPS['train']) as zf:
        labels = label_members(zf)
        print('train.zip içinde', len(labels), 'etiket dosyası; örnek:', labels[:2])
        assert labels, 'Etiket dosyası bulunamadı — bu split etiketsiz olabilir.'
        sample = json.loads(zf.read(labels[0]))
    print('Üst anahtarlar:', list(sample))
    print('info:', {k: sample.get('info', {}).get(k) for k in ('id', 'im_dir', 'frame_rate', 'seq_length')})
    print('Örnek image:', json.dumps(sample['images'][0], ensure_ascii=False)[:400])
    anns = sample.get('annotations', [])
    print('Örnek annotation:', json.dumps(next((a for a in anns if 'bbox_image' in a), anns[:1]), ensure_ascii=False)[:500])
    roles = collections.Counter(((a.get('attributes') or {}).get('role'), a.get('supercategory')) for a in anns)
    print('(rol, üst kategori) sayıları:', roles.most_common())
""")

md("### YOLO biçimine çevirme")
code(r"""
import collections, json, zipfile
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np

OURS = {'ball': 0, 'goalkeeper': 1, 'player': 2, 'referee': 3}

def our_class(ann, cat_name):
    # Rol varsa yalnızca rol ('other' -> etiket yok); rol yoksa kategori adı (ör. ball). pitch/camera -> None
    if ann.get('supercategory', 'object') != 'object':
        return None
    role = str((ann.get('attributes') or {}).get('role') or '').strip().lower()
    if role:
        return OURS.get(role)
    return OURS.get(str(cat_name.get(ann.get('category_id')) or '').strip().lower())

def box_xyxy(b, W, H):
    if not isinstance(b, dict):
        return None
    w, h = float(b.get('w', 0)), float(b.get('h', 0))
    if 'x_center' in b and 'y_center' in b:
        x, y = float(b['x_center']) - w / 2, float(b['y_center']) - h / 2
    elif 'x' in b and 'y' in b:
        x, y = float(b['x']), float(b['y'])
    else:
        return None
    x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return None
    return x1, y1, x2, y2

def ignore_polygons(img):
    xs, ys = img.get('ignore_regions_x') or [], img.get('ignore_regions_y') or []
    polys = []
    for px, py in zip(xs, ys):
        try:
            pts = np.asarray(list(zip(px, py)), dtype=np.int32)
        except (TypeError, ValueError):
            continue
        if len(pts) >= 3:
            polys.append(pts)
    return polys

def write_image(raw, polys, out):
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return False
    if polys:  # etiketlenmemiş bölgeler: gri boya (model yanlış "arka plan" öğrenmesin)
        cv2.fillPoly(frame, polys, (114, 114, 114))
    if frame.shape[1] > TARGET_W:
        s = TARGET_W / frame.shape[1]
        frame = cv2.resize(frame, (TARGET_W, round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return bool(cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]))

def convert_split(zip_path, target, stride, prefix, workers=WORKERS):
    # Klip başına etiketli karelerden her `stride`. kare; etiket normalize (görüntü küçültmesinden bağımsız).
    (target / 'images').mkdir(parents=True, exist_ok=True)
    (target / 'labels').mkdir(parents=True, exist_ok=True)
    counts, skipped = collections.Counter(), collections.Counter()
    images = clips = 0
    with zipfile.ZipFile(zip_path) as zf, ThreadPoolExecutor(max(1, workers)) as pool:
        names = set(zf.namelist())
        for member in label_members(zf):
            data = json.loads(zf.read(member))
            clip_dir = member.rsplit('/', 1)[0] if '/' in member else ''
            clip = (clip_dir.rsplit('/', 1)[-1] or Path(zip_path).stem).replace('_', '-')
            img_dir = (data.get('info') or {}).get('im_dir', 'img1')
            cat_name = {c.get('id'): c.get('name') for c in data.get('categories', [])}
            by_image = collections.defaultdict(list)
            for ann in data.get('annotations', []):
                by_image[str(ann.get('image_id'))].append(ann)
            frames = sorted((im for im in data.get('images', []) if im.get('is_labeled', True)),
                            key=lambda im: str(im.get('file_name', '')))
            jobs = []
            for img in frames[::stride]:
                if img.get('has_labeled_person') is False:
                    continue
                src = '/'.join(p for p in (clip_dir, img_dir, str(img.get('file_name', ''))) if p)
                if src not in names:
                    skipped['goruntu_yok'] += 1
                    continue
                raw = zf.read(src)
                W, H = img.get('width'), img.get('height')
                if not W or not H:   # boyut yazılmamışsa görüntüden oku
                    probe = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                    if probe is None:
                        skipped['bozuk_goruntu'] += 1
                        continue
                    H, W = probe.shape[:2]
                lines = []
                for ann in by_image.get(str(img.get('image_id')), []):
                    cls = our_class(ann, cat_name)
                    box = box_xyxy(ann.get('bbox_image'), W, H) if cls is not None else None
                    if box is None:
                        if ann.get('supercategory', 'object') == 'object':
                            skipped[str((ann.get('attributes') or {}).get('role'))] += 1
                        continue
                    x1, y1, x2, y2 = box
                    lines.append(f'{cls} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}')
                    counts[NAMES[cls]] += 1
                stem = f"{prefix}_{clip}_{Path(str(img['file_name'])).stem}"
                out = target / 'images' / f'{stem}.jpg'
                label = target / 'labels' / f'{stem}.txt'
                label.write_text('\n'.join(lines) + ('\n' if lines else ''))
                jobs.append((pool.submit(write_image, raw, ignore_polygons(img), out), out, label))
            for job, out, label in jobs:
                if job.result():
                    images += 1
                else:
                    skipped['bozuk_goruntu'] += 1
                    out.unlink(missing_ok=True)
                    label.unlink(missing_ok=True)
            clips += 1
            if clips % 10 == 0:
                print(f'  {prefix}: {clips} klip, {images} görüntü')
    return {'klip': clips, 'goruntu': images, 'kutu': dict(counts), 'atlanan': dict(skipped)}
""")

code(r"""
if not READY:
    summary = {}
    for split, use in SN_SPLITS.items():
        stride = VAL_STRIDE if use == 'sn_val' else TRAIN_STRIDE
        summary[split] = convert_split(SN_ZIPS[split], DATA / f'soccernet_{use}', stride, f'sn{split}')
        print(split, '->', use, json.dumps(summary[split], ensure_ascii=False))
    BALL_IN_SN = sum(v['kutu'].get('ball', 0) for k, v in summary.items() if SN_SPLITS[k] == 'train') > 0
""")

code(r"""
# Top etiketi yoksa: SoccerNet karelerindeki etiketsiz toplar modeli topu "arka plan" saymaya iter.
# Önlem: v1 ile yüksek güvenli (>=0.5) sahte top etiketi (kare başına en fazla 1). Etiket varsa bu adım atlanır.
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

if not READY:
    pseudo = 0
    if not BALL_IN_SN:
        print('UYARI: SoccerNet eğitim verisinde top etiketi yok -> v1 ile sahte top etiketi ekleniyor (conf>=0.5).')
        v1 = YOLO(str(DATA / 'player_v1.pt'))
        fp16 = {'quantize': 16} if 'quantize' in DEFAULT_CFG_DICT else {'half': True}
        imgs = sorted((DATA / 'soccernet_train' / 'images').glob('*.jpg'))
        for i in range(0, len(imgs), 16):
            for r in v1.predict([str(p) for p in imgs[i:i + 16]], imgsz=IMGSZ, conf=0.5, classes=[0], max_det=1,
                                verbose=False, **fp16):
                if len(r.boxes):
                    x, y, w, h = r.boxes.xywhn[0].tolist()
                    with (DATA / 'soccernet_train' / 'labels' / f'{Path(r.path).stem}.txt').open('a') as f:
                        f.write(f'0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n')
                    pseudo += 1
        print('sahte top etiketi:', pseudo, '/', len(imgs))
    ozet = {k: {'goruntu': v['goruntu'], 'kutu': v['kutu']} for k, v in summary.items()}
    (DATA / 'soccernet_ok.json').write_text(json.dumps(
        {'ozet': ozet, 'ayrinti': summary, 'top_etiketi': 'soccernet' if BALL_IN_SN else f'sahte_v1 ({pseudo})',
         'train_stride': TRAIN_STRIDE, 'val_stride': VAL_STRIDE, 'genislik': TARGET_W}, ensure_ascii=False, indent=1), encoding='utf-8')
    READY = True
    if SAVE_TO_DRIVE:
        local = WORK / CACHE_ZIP.name
        with zipfile.ZipFile(local, 'w', zipfile.ZIP_STORED) as z:   # JPEG zaten sıkışık
            z.write(DATA / 'soccernet_ok.json', 'soccernet_ok.json')
            for d in ('soccernet_train', 'soccernet_sn_val'):
                for p in sorted((DATA / d).rglob('*')):
                    if p.is_file() and p.suffix != '.cache':
                        z.write(p, p.relative_to(DATA).as_posix())
        shutil.copy(local, CACHE_ZIP)
        local.unlink()
        print("Drive'a kaydedildi:", CACHE_ZIP, round(CACHE_ZIP.stat().st_size / 2**30, 2), 'GB')
    shutil.rmtree(RAW, ignore_errors=True)   # 30 GB ham veri artık gereksiz
print(json.dumps(json.loads((DATA / 'soccernet_ok.json').read_text(encoding='utf-8'))['ozet'], ensure_ascii=False, indent=1))
""")

md("## 4 · Eğitim")
code(r"""
import collections

def every_kth(folder, k):
    # Her klipten (ad: önek_klip_kare) sıralı karelerin her k.'sı -> klip çeşitliliği korunur.
    groups = collections.defaultdict(list)
    for p in sorted((folder / 'images').glob('*.jpg')):
        groups[p.stem.rsplit('_', 1)[0]].append(p)
    return [p for g in groups.values() for p in g[::k]]

train_imgs = (sorted((DATA / 'roboflow_v20' / 'train' / 'images').glob('*.jpg'))
              + every_kth(DATA / 'soccernet_train', PROFILE['secim']))
TRAIN_LIST = DATA / 'train_list.txt'
TRAIN_LIST.write_text('\n'.join(str(p) for p in train_imgs) + '\n')

DATA_YAML = DATA / 'egitim.yaml'
DATA_YAML.write_text(f'''path: {DATA}
train: {TRAIN_LIST}
val:
  - roboflow_v20/valid/images
  - soccernet_sn_val/images
nc: 4
names: {NAMES}
''')
for name, val in {'rf': 'roboflow_v20/valid/images', 'rf_test': 'roboflow_v20/test/images',
                  'sn': 'soccernet_sn_val/images'}.items():
    (DATA / f'eval_{name}.yaml').write_text(f'path: {DATA}\ntrain: {val}\nval: {val}\nnc: 4\nnames: {NAMES}\n')
print('eğitim görüntüsü:', len(train_imgs), '| doğrulama:',
      len(list((DATA / 'roboflow_v20' / 'valid' / 'images').glob('*.jpg')))
      + len(list((DATA / 'soccernet_sn_val' / 'images').glob('*.jpg'))))
""")

code(r"""
from ultralytics import YOLO

last = RUNS / RUN_NAME / 'weights' / 'last.pt'
common = dict(data=str(DATA_YAML), batch=BATCH, workers=WORKERS, device=0)
if last.is_file():
    previous = YOLO(str(last))
    # Ultralytics 8.4: bitmiş (optimizer'ı silinmiş) last.pt ile resume=True hata vermez, varsayılan
    # veriyle (coco8) YENİ eğitim başlatır. O yüzden yarım kalmış mı diye kendimiz bakıyoruz.
    if previous.ckpt.get('epoch', -1) >= 0 and previous.ckpt.get('optimizer') is not None:
        print(f"Yarım kalan eğitim bulundu (epoch {previous.ckpt['epoch'] + 1} bitti), devam ediliyor:", last)
        previous.train(resume=True, **common)
    else:
        print('Eğitim zaten tamamlanmış (erken durma dahil) -> karşılaştırmaya geçiliyor:', last.parent)
else:
    base = DATA / 'player_v1.pt' if BASE == 'player_v1.pt' else BASE
    epochs = PROFILE['epochs']
    YOLO(str(base)).train(
        imgsz=IMGSZ, epochs=epochs, patience=PATIENCE,
        project=str(RUNS), name=RUN_NAME, exist_ok=True, seed=0, amp=True, cache=False,
        optimizer='AdamW', lr0=0.001, cos_lr=True, warmup_epochs=2, close_mosaic=max(2, epochs // 5),
        hsv_h=0.03, hsv_s=0.6, hsv_v=0.4, fliplr=0.5, mosaic=1.0, scale=0.5,
        degrees=0, shear=0, perspective=0, flipud=0, mixup=0.0, plots=True, **common,
    )
""")

md(r"""
## 5 · v1 ↔ v2 karşılaştırma
`soccernet_test` aynı zamanda en iyi epoch'u seçen doğrulama seti → v2 için biraz iyimser. Asıl karar yerelde
Mac videolarındaki benchmark'ta.
""")
code(r"""
import json, shutil
from ultralytics import YOLO

best = RUNS / RUN_NAME / 'weights' / 'best.pt'
assert best.is_file(), 'best.pt yok — eğitim hücresi bitmeden karşılaştırma yapılamaz'

def evaluate(weights, yaml_path):
    m = YOLO(str(weights)).val(data=str(yaml_path), imgsz=IMGSZ, batch=8, conf=0.001, iou=0.6,
                               workers=WORKERS, plots=False, verbose=False)
    out = {'genel': {'mAP50': round(float(m.box.map50), 4), 'mAP50_95': round(float(m.box.map), 4)}, 'sinif': {}}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, a50, a = m.box.class_result(i)
        out['sinif'][NAMES[int(c)]] = {'precision': round(float(p), 4), 'recall': round(float(r), 4),
                                       'mAP50': round(float(a50), 4), 'mAP50_95': round(float(a), 4)}
    return out

sets = {'roboflow_valid': DATA / 'eval_rf.yaml', 'roboflow_test': DATA / 'eval_rf_test.yaml',
        'soccernet_test': DATA / 'eval_sn.yaml'}
report = {v: {s: evaluate(w, y) for s, y in sets.items()}
          for v, w in (('v1', DATA / 'player_v1.pt'), ('v2', best))}
report['bilgi'] = {'run': RUN_NAME, 'base': BASE, 'profil': PROFILE, 'imgsz': IMGSZ,
                   'veri': json.loads((DATA / 'soccernet_ok.json').read_text(encoding='utf-8'))}
for s in sets:
    print()
    print(f'== {s}:  mAP50 (v1 -> v2) | recall (v1 -> v2)')
    g1, g2 = report['v1'][s]['genel']['mAP50'], report['v2'][s]['genel']['mAP50']
    print(f'GENEL      {g1:.3f} -> {g2:.3f}')
    for n in NAMES:
        a, b = report['v1'][s]['sinif'].get(n, {}), report['v2'][s]['sinif'].get(n, {})
        print(f"{n:10s} {a.get('mAP50', 0):.3f} -> {b.get('mAP50', 0):.3f} | "
              f"{a.get('recall', 0):.3f} -> {b.get('recall', 0):.3f}")
(DRIVE / f'karsilastirma_v1_{RUN_NAME}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
shutil.copy(best, DRIVE / f'{RUN_NAME}.pt')
print(f"\nDrive'a yazıldı: TacCizgisi/{RUN_NAME}.pt, TacCizgisi/karsilastirma_v1_{RUN_NAME}.json")
""")

nb = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}

if __name__ == "__main__":
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", OUT, len(CELLS), "hücre")
