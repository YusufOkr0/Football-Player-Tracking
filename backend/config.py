"""Tüm yollar ve üç açık hız/kalite seçeneği burada."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"


def configured_path(name, default):
    return (ROOT / Path(os.getenv(name, default)).expanduser()).resolve()


OUTPUTS = configured_path("ANALYSIS_OUTPUTS", "outputs/analyses")

# Hızlı mod kare sayısını ve çıkarım çözünürlüğünü azaltır; doğruluk değişebilir.
# Saha ve video aynı kare hızında tutulur, eski homografi tekrar kullanılmaz.
PROFILES = {
    "fast": {"label": "Hızlı", "fps": 15, "imgsz": 960, "width": 1280},  # 2026-11-27: 10 fps/640 px ID ve topu bozuyordu
    "balanced": {"label": "Dengeli", "fps": 20, "imgsz": 960, "width": 1600},
    "quality": {"label": "Kaliteli", "fps": None, "imgsz": 1280, "width": None},
}


def model_path():
    return configured_path("PLAYER_MODEL", "models/player.pt")


def field_model_path():
    return configured_path("FIELD_MODEL", "models/pitch.pt")


# Saha kalibrasyonunun ipucu modeli. İkisinde de ipucu beyaz çizgilerle doğrulanır (line_calibration).
FIELD_MODELS = {"nbjw": "NBJW", "pitch": "pitch.pt"}


def field_model_choice():
    """SAHA_MODELI: nbjw (varsayılan, SoccerNet'te eğitilmiş) | pitch (kendi eğitilen models/pitch.pt,
    yolu FIELD_MODEL ile değişir). Tanınmayan değer olduğu gibi döner; ensure_ready hata verir."""
    return os.getenv("SAHA_MODELI", "nbjw").strip().lower() or "nbjw"


def runtime_device():
    import torch
    requested = os.getenv("MODEL_DEVICE", "auto").strip().lower()
    if requested in {"", "auto"}:
        return "0" if torch.cuda.is_available() else "cpu"
    return requested
