"""1. Aşama: oyuncu/top/kaleci/hakem algılama (notebook hücreleri 1–5)."""

from functools import lru_cache


@lru_cache(maxsize=1)
def load_player_model(weights):
    from ultralytics import YOLO
    model = YOLO(weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    if model.task != "detect" or [name.lower() for name in names] != [
        "ball", "goalkeeper", "player", "referee",
    ]:
        raise ValueError("Oyuncu modeli ball/goalkeeper/player/referee sınıflarını üretmeli.")
    return model


def precision_options(device):
    """GPU'da fp16 çıkarım ayarı. Yeni Ultralytics (8.4.2xx) `half` yerine `quantize=16` bekliyor;
    `half` her predict çağrısında (her karede) uyarı basıyordu ve ileride kaldırılacak."""
    if device == "cpu":
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def predict_players(model, frame, options):
    import supervision as sv
    return sv.Detections.from_ultralytics(model.predict(frame, **options)[0])


def split_detections(detections):
    """Top takip edilmez; diğer sınıflar NMS sonrasında ID aşamasına gider."""
    balls = detections[detections.class_id == 0]
    others = detections[detections.class_id != 0].with_nms(threshold=0.5, class_agnostic=True)
    return balls, others
