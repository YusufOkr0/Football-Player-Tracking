"""Faz 2: oyuncu/top/kaleci/hakem modelini birleşik veriyle yeniden eğitir ve kıyaslar.

Adımlar:
  1) hazirla   : Roboflow v20 verisini archive'den datasets/roboflow_v20'ye KOPYALAR
                 (archive'e hiçbir şey yazılmaz) ve datasets/birlesik.yaml üretir.
                 Eğitim = Roboflow train (+ --extra ile verilen ek etiketli klasörler).
                 Doğrulama = Roboflow valid (insan etiketli).
  2) egit      : models/player.pt'den ince ayar (varsayılan) veya sıfırdan yolov8x.
  3) karsilastir ESKI.pt YENI.pt : aynı doğrulama setinde sınıf bazında mAP/recall.

Yeni ağırlık ancak `karsilastir` VE tools/benchmark.py (PLAYER_MODEL=... ile) eskisini
geçerse models/player.pt yapılır — bu kopyalamayı kullanıcı onayıyla elle yap.

Örnek:
  .venv/Scripts/python.exe training/train_player.py hazirla
  .venv/Scripts/python.exe training/train_player.py egit --epochs 60 --batch 2 --name faz2
  .venv/Scripts/python.exe training/train_player.py karsilastir models/player.pt training/runs/faz2/weights/best.pt
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
ROBOFLOW_SRC = ROOT / "archive" / "dataset"
ROBOFLOW = DATASETS / "roboflow_v20"
MERGED_YAML = DATASETS / "birlesik.yaml"
RUNS = ROOT / "training" / "runs"
NAMES = ["ball", "goalkeeper", "player", "referee"]


def copy_roboflow():
    if ROBOFLOW.is_dir():
        return
    for split in ("train", "valid", "test"):
        for kind in ("images", "labels"):
            source = ROBOFLOW_SRC / split / kind
            if source.is_dir():
                # labels.cache eski projenin yollarını içeriyor; kopyalanmaz, yeniden oluşur
                shutil.copytree(source, ROBOFLOW / split / kind, ignore=shutil.ignore_patterns("*.cache"))


def merged_yaml(extra=()):
    train = [(ROBOFLOW / "train" / "images").as_posix()]
    train += [Path(p).resolve().as_posix() for p in extra]
    lines = ["# training/train_player.py hazirla tarafından üretildi", "train:"]
    lines += [f"  - {path}" for path in train]
    lines += [f"val: {(ROBOFLOW / 'valid' / 'images').as_posix()}",
              f"test: {(ROBOFLOW / 'test' / 'images').as_posix()}",
              "nc: 4", f"names: {NAMES}"]
    return "\n".join(lines) + "\n", train


def count_labels(image_dirs):
    counts = {name: 0 for name in NAMES}
    images = empty = 0
    for folder in image_dirs:
        labels = Path(folder).parent / "labels"
        for image in Path(folder).glob("*.jpg"):
            images += 1
            path = labels / f"{image.stem}.txt"
            rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []
            if not rows:
                empty += 1
            for row in rows:
                counts[NAMES[int(row.split()[0])]] += 1
    return {"goruntu": images, "bos_etiket": empty, "kutu": counts}


def prepare(args):
    copy_roboflow()
    text, train = merged_yaml(args.extra or ())
    MERGED_YAML.write_text(text, encoding="utf-8")
    print(text)
    print("Eğitim verisi:", json.dumps(count_labels(train), ensure_ascii=False))
    print("Doğrulama   :", json.dumps(count_labels([ROBOFLOW / "valid" / "images"]), ensure_ascii=False))


def train(args):
    from ultralytics import YOLO
    if not MERGED_YAML.is_file():
        raise SystemExit("Önce: training/train_player.py hazirla")
    model = YOLO(str(Path(args.model).resolve()))
    model.train(
        data=str(MERGED_YAML), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        patience=args.patience, project=str(RUNS), name=args.name, exist_ok=False,
        workers=args.workers, device=args.device, amp=True, seed=0, deterministic=False,
        close_mosaic=10, cos_lr=True,
        hsv_h=.03,  # forma rengi çeşitliliği
        hsv_s=.6, hsv_v=.4, degrees=0, shear=0, perspective=0, flipud=0, fliplr=.5,
        mosaic=1.0, mixup=0.0, scale=.5,
        optimizer="AdamW", lr0=args.lr0,  # "auto" lr0'ı yok sayar
    )


def evaluate(weights, split, imgsz, device):
    from ultralytics import YOLO
    model = YOLO(str(Path(weights).resolve()))
    metrics = model.val(data=str(MERGED_YAML), split=split, imgsz=imgsz, batch=1, device=device,
                        conf=.001, iou=.6, plots=False, verbose=False, project=str(RUNS / "_val"), name="v",
                        exist_ok=True)
    box = metrics.box
    per_class = {}
    for i, cls in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[NAMES[int(cls)]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                     "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    return {"genel": {"mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4)},
            "sinif": per_class}


def compare(args):
    if not MERGED_YAML.is_file():
        raise SystemExit("Önce: training/train_player.py hazirla")
    report = {}
    for weights in (args.old, args.new):
        report[weights] = {split: evaluate(weights, split, args.imgsz, args.device) for split in ("val", "test")}
    for split in ("val", "test"):
        print(f"\n== {split}  (eski → yeni)")
        old, new = report[args.old][split], report[args.new][split]
        print(f"{'':12s}{'mAP50':>16s}{'mAP50-95':>18s}{'recall':>18s}")
        rows = [("GENEL", old["genel"], new["genel"])]
        rows += [(name, old["sinif"].get(name, {}), new["sinif"].get(name, {})) for name in NAMES]
        for name, a, b in rows:
            cells = [f"{a.get(k, float('nan')):.3f} → {b.get(k, float('nan')):.3f}" for k in ("mAP50", "mAP50_95")]
            cells.append(f"{a.get('recall', float('nan')):.3f} → {b.get('recall', float('nan')):.3f}" if "recall" in a else "")
            print(f"{name:12s}" + "".join(f"{c:>18s}" for c in cells))
    out = RUNS / "karsilastirma.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor: {out}")


def main():
    parser = argparse.ArgumentParser(description="Faz 2 oyuncu modeli eğitimi")
    sub = parser.add_subparsers(dest="komut", required=True)
    p = sub.add_parser("hazirla")
    p.add_argument("--extra", nargs="*", help="ek eğitim görüntü klasörleri (…/images)")
    p.set_defaults(run=prepare)
    p = sub.add_parser("egit")
    p.add_argument("--model", default=str(ROOT / "models" / "player.pt"), help="başlangıç ağırlığı")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=2, help="RTX 3070 8 GB + YOLOv8x + 1280 için 2")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr0", type=float, default=.001, help="AdamW; ince ayar için düşük başlangıç")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="0")
    p.add_argument("--name", default="faz2")
    p.set_defaults(run=train)
    p = sub.add_parser("karsilastir")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--device", default="0")
    p.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
