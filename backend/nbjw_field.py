"""SoccerNet'te eğitilmiş saha kalibrasyon modeli (NBJW, "No Bells Just Whistles", CVPRW 2024).

Kaynak: third_party/nbjw (GPL-2.0). İki HRNet: 57 saha noktası + çizgi kesişimleri (960×540 girdi).
Burada yalnız İPUCU olarak kullanılır: bulunan noktalardan saha metresi → çalışma pikseli
(line_calibration.WW×WH) homografisi çıkarılır; line_calibration bunu beyaz çizgilere oturtur
ve ancak çizgiler doğrularsa kabul eder. Ağırlıklar yoksa estimator() None döner (eski davranış).
"""

import importlib.util
from functools import lru_cache

import numpy as np

from .config import ROOT
from . import line_calibration as LC

NBJW = ROOT / "third_party" / "nbjw"
KP_THRESHOLD = .1486  # NBJW'nin kendi çıkarım eşikleri
LINE_THRESHOLD = .3880
GOAL_TOP = {12, 15, 16, 19}  # kale üst direği noktaları (yerde değil) → homografiye girmez
MIN_POINTS = 4


def available():
    return all((NBJW / path).is_file() for path in (
        "weights/SV_kp", "weights/SV_lines", "config/hrnetv2_w48.yaml", "config/hrnetv2_w48_l.yaml"))


def _module(relative):
    """third_party modülünü sys.path'e dokunmadan, çakışmayan bir adla yükle."""
    name = "nbjw_" + relative.replace("/", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, NBJW / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NBJWEstimator:
    def __init__(self, device):
        import torch
        import yaml
        self.torch = torch
        self.device = device
        self.half = str(device).startswith("cuda")  # GPU'da fp16: ~%25 hızlı, ısı haritası farkı ~1e-4
        heatmap = _module("utils/utils_heatmap.py")
        calib = _module("utils/utils_calib.py")
        self.heatmap = heatmap

        def load(config, weights, builder):
            with open(NBJW / "config" / config, encoding="utf-8") as stream:
                model = builder(yaml.safe_load(stream))
            model.load_state_dict(torch.load(NBJW / "weights" / weights, map_location=device))
            model = model.to(device).eval()
            return model.half() if self.half else model

        self.kp_model = load("hrnetv2_w48.yaml", "SV_kp", _module("model/cls_hrnet.py").get_cls_net)
        self.line_model = load("hrnetv2_w48_l.yaml", "SV_lines", _module("model/cls_hrnet_l.py").get_cls_net)
        world = {i + 1: p for i, p in enumerate(calib.keypoint_world_coords_2D)}
        world.update({i + 58: p for i, p in enumerate(calib.keypoint_aux_world_coords_2D)})
        # NBJW dünyası saha merkezli; bizim saha metresi sol-üst köşeden (105×68).
        self.world = {k: (float(p[0]) + LC.L / 2, float(p[1]) + LC.W / 2) for k, p in world.items()}

    def keypoints(self, cv2, frame):
        """Kare → {nokta no: (x, y) normalize görüntü koordinatı}."""
        torch = self.torch
        rgb = cv2.cvtColor(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.device)
        if self.half:
            x = x.half()
        with torch.no_grad():
            heat_kp, heat_lines = self.kp_model(x).float(), self.line_model(x).float()
        h = self.heatmap
        kp = h.coords_to_dict(h.get_keypoints_from_heatmap_batch_maxpool(heat_kp[:, :-1]), threshold=KP_THRESHOLD)
        lines = h.coords_to_dict(h.get_keypoints_from_heatmap_batch_maxpool_l(heat_lines[:, :-1]),
                                 threshold=LINE_THRESHOLD)
        points = h.complete_keypoints(kp, lines, w=960, h=540, normalize=True)[0]
        return {int(k): (float(v["x"]), float(v["y"])) for k, v in points.items()}

    def homography(self, cv2, frame):
        """Kare → saha metresi → çalışma pikseli homografisi (LC sözleşmesi) veya None."""
        image, world = [], []
        for k, (x, y) in self.keypoints(cv2, frame).items():
            if k in GOAL_TOP or k not in self.world:
                continue
            image.append((x * LC.WW, y * LC.WH))
            world.append(self.world[k])
        if len(image) < MIN_POINTS:
            return None
        H, _ = cv2.findHomography(np.float32(world), np.float32(image), cv2.RANSAC, 5.)
        if H is None or not np.isfinite(H).all():
            return None
        return LC.orient(H)


@lru_cache(maxsize=2)
def estimator(device):
    """Yüklü model (süreç başına bir kez) veya ağırlık/bağımlılık yoksa None."""
    if not available():
        return None
    try:
        return NBJWEstimator("cpu" if device == "cpu" else ("cuda:0" if str(device).isdigit() else device))
    except Exception:
        return None
