"""Colab eğitim not defteri (training/colab_notebook_uret.py) için yerel testler.

Gerçek SoccerNet verisi indirilmeden, TrackLab yükleyicisindeki Labels-GameState.json biçiminde
sahte bir zip üretilir ve not defterindeki dönüştürücü hücreleri aynen çalıştırılır.
"""
import ast
import collections
import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "training" / "colab_notebook_uret.py"


def load_generator():
    spec = importlib.util.spec_from_file_location("colab_notebook_uret", GEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # __main__ değil → dosya yazmaz
    return module


def code_cells(gen):
    return [c["source"] for c in gen.CELLS if c["cell_type"] == "code"]


def cell_with(gen, text):
    found = [c for c in code_cells(gen) if text in c]
    assert len(found) == 1, text
    return found[0]


def function_source(cell, name):
    tree = ast.parse(cell)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(cell, node)


def jpeg(w=1920, h=1080, value=200):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


def fake_clip(clip, frames=30, ignore=False, sizes=True):
    """TrackLab soccernet_game_state.py'nin okuduğu alanlarla tek klip."""
    images, anns = [], []
    for k in range(1, frames + 1):
        image_id = f"{clip[-3:]}{k:06d}"
        img = {"image_id": image_id, "file_name": f"{k:06d}.jpg", "is_labeled": True,
               "has_labeled_person": True}
        if sizes:
            img.update(width=1920, height=1080)
        if ignore and k == 1:
            img.update(ignore_regions_x=[[0, 100, 100, 0]], ignore_regions_y=[[0, 0, 100, 100]])
        images.append(img)

        def box(role, xc, yc, w, h, **extra):
            anns.append({"id": f"{image_id}{len(anns)}", "image_id": image_id, "track_id": len(anns),
                         "supercategory": "object", "category_id": 1,
                         "attributes": {"role": role, "jersey": "7", "team": "left"},
                         "bbox_image": {"x": xc - w / 2, "y": yc - h / 2, "x_center": xc, "y_center": yc,
                                        "w": w, "h": h}, **extra})

        box("player", 960, 540, 40, 100)
        box("goalkeeper", 200, 500, 40, 100)
        box("referee", 1500, 600, 40, 100)
        box("ball", 1000, 700, 12, 12)
        box("other", 1800, 300, 40, 100)        # görevli → etiket yok
        box("player", 1900, 540, 80, 100)       # sağ kenardan taşan → kırpılır
        box("player", 500, 500, 1, 1)           # çok küçük → atılır
        anns.append({"id": f"{image_id}p", "image_id": image_id, "supercategory": "pitch",
                     "category_id": 5, "lines": {}})
        anns.append({"id": f"{image_id}c", "image_id": image_id, "supercategory": "camera",
                     "category_id": 6, "parameters": {}})
    return {"info": {"id": clip[-3:], "name": clip, "im_dir": "img1", "frame_rate": 25, "seq_length": frames},
            "images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "player", "supercategory": "object"}]}


def write_zip(path, clips):
    with zipfile.ZipFile(path, "w") as z:
        for clip, data in clips.items():
            z.writestr(f"{clip}/Labels-GameState.json", json.dumps(data))
            for img in data["images"]:
                z.writestr(f"{clip}/img1/{img['file_name']}", jpeg())


class ColabNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = load_generator()

    def converter_namespace(self):
        ns = {"Path": Path, "json": json, "zipfile": zipfile, "collections": collections,
              "MIN_BOX_PX": 2, "TARGET_W": 1280, "WORKERS": 2,
              "NAMES": ["ball", "goalkeeper", "player", "referee"], "READY": True}
        exec(cell_with(self.gen, "def label_members"), ns)
        exec(cell_with(self.gen, "def convert_split"), ns)
        return ns

    def test_notebook_is_valid_and_regenerated(self):
        nb = self.gen.nb
        self.assertEqual(nb["nbformat"], 4)
        sources = code_cells(self.gen)
        self.assertTrue(any("resume=True" in s for s in sources))
        self.assertTrue(any("CACHE_ZIP" in s for s in sources))
        self.assertIn("NAMES = ['ball', 'goalkeeper', 'player', 'referee']", cell_with(self.gen, "CACHE_ZIP = DRIVE"))
        on_disk = json.loads((ROOT / "colab" / "soccernet_player_v2.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, json.loads(json.dumps(nb)),
                         "colab/soccernet_player_v2.ipynb eski: training/colab_notebook_uret.py'yi çalıştır")

    def test_resume_overrides_are_allowed_by_ultralytics(self):
        cell = cell_with(self.gen, "resume=True")
        self.assertIn("common = dict(data=str(DATA_YAML), batch=BATCH, workers=WORKERS, device=0)", cell)
        self.assertIn("previous.ckpt.get('optimizer') is not None", cell)  # bitmiş last.pt coco8 eğitimi başlatmasın
        trainer = Path(sys.prefix) / "Lib" / "site-packages" / "ultralytics" / "engine" / "trainer.py"
        if not trainer.is_file():
            self.skipTest("ultralytics kaynağı bulunamadı")
        text = trainer.read_text(encoding="utf-8")
        allowed = text[text.index("allowed = {"):text.index("}", text.index("allowed = {"))]
        for key in ("batch", "workers", "device"):
            self.assertIn(f'"{key}"', allowed)

    def test_convert_split_writes_yolo_labels(self):
        ns = self.converter_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "train.zip"
            write_zip(src, {"SNGS-001": fake_clip("SNGS-001", ignore=True),
                            "SNGS-002": fake_clip("SNGS-002", sizes=False)})
            out = tmp / "soccernet_train"
            result = ns["convert_split"](src, out, 10, "sntrain", workers=2)

            self.assertEqual(result["klip"], 2)
            self.assertEqual(result["goruntu"], 6)                      # 30 kare / 10 × 2 klip
            self.assertEqual(result["kutu"], {"player": 12, "goalkeeper": 6, "referee": 6, "ball": 6})
            self.assertEqual(result["atlanan"], {"other": 6, "player": 6})  # görevli + çok küçük kutu

            images = sorted((out / "images").glob("*.jpg"))
            self.assertEqual([p.stem for p in images][:3],
                             ["sntrain_SNGS-001_000001", "sntrain_SNGS-001_000011", "sntrain_SNGS-001_000021"])
            first = cv2.imread(str(images[0]))
            self.assertEqual(first.shape[:2], (720, 1280))              # 1920 → 1280 genişlik
            self.assertLess(abs(int(first[20, 20, 0]) - 114), 6)        # yok sayılan bölge gri
            self.assertGreater(int(cv2.imread(str(images[1]))[20, 20, 0]), 180)

            rows = [l.split() for l in (out / "labels" / "sntrain_SNGS-002_000001.txt").read_text().splitlines()]
            by_class = collections.defaultdict(list)
            for c, *v in rows:
                by_class[int(c)].append([float(x) for x in v])
            np.testing.assert_allclose(by_class[0][0], [1000 / 1920, 700 / 1080, 12 / 1920, 12 / 1080], atol=1e-6)
            edge = max(by_class[2], key=lambda v: v[0])                 # taşan kutu: 1860..1920
            np.testing.assert_allclose(edge, [1890 / 1920, .5, 60 / 1920, 100 / 1080], atol=1e-6)
            self.assertEqual(sorted(by_class), [0, 1, 2, 3])

    def test_every_kth_keeps_every_clip(self):
        ns = {"collections": collections}
        exec(function_source(cell_with(self.gen, "def every_kth"), "every_kth"), ns)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "images").mkdir()
            for clip in ("SNGS-001", "SNGS-002"):
                for k in range(1, 8):
                    (folder / "images" / f"sntrain_{clip}_{k:06d}.jpg").write_bytes(b"")
            picked = [p.stem for p in ns["every_kth"](folder, 3)]
            self.assertEqual(picked, [f"sntrain_SNGS-00{c}_{k:06d}" for c in (1, 2) for k in (1, 4, 7)])


if __name__ == "__main__":
    unittest.main()
