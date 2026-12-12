"""2. Aşama: kişilere kareler arası ID.

Ultralytics BoT-SORT (ReID kapalı) + GMC: yayın kamerasının pan/zoom hareketini
optik akışla telafi eder; Kalman tahmini kamera hareketini oyuncu hareketi sanmaz.
Düşük güvenli tespitler (0.1-0.45) ikinci eşleşme turunda var olan izleri sürdürür,
ama yeni iz başlatamaz.
"""

from types import SimpleNamespace

import numpy as np

TRACK_HIGH = .45  # ilk eşleşme turu
TRACK_LOW = .1  # ikinci tur (ByteTrack'in asıl avantajı)
NEW_TRACK = .6  # yeni ID açmak için gereken güven
LOST_SECONDS = 3.0  # kaybolan iz bu süre boyunca geri bulunabilir


class _Boxes:
    """Ultralytics tracker'ın beklediği numpy tabanlı minimal Boxes arayüzü."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    @property
    def xywh(self):
        xy = (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2
        return np.column_stack((xy, self.xyxy[:, 2:] - self.xyxy[:, :2]))

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return _Boxes(self.xyxy[index], self.conf[index], self.cls[index])


def tracker_args(fps, gmc=True):
    return SimpleNamespace(
        tracker_type="botsort", track_high_thresh=TRACK_HIGH, track_low_thresh=TRACK_LOW,
        new_track_thresh=NEW_TRACK, track_buffer=max(1, round(LOST_SECONDS * fps)),
        match_thresh=.8, fuse_score=True, gmc_method="sparseOptFlow" if gmc else None,
        proximity_thresh=.5, appearance_thresh=.8, with_reid=False, model="auto",
    )


class PlayerTracker:
    def __init__(self, fps, gmc=True):
        from ultralytics.trackers.bot_sort import BOTSORT
        # Her video için yeni takipçi; önceki videonun ID'leri taşınmaz.
        self.tracker = BOTSORT(tracker_args(fps, gmc))

    def update(self, detections, frame=None):
        """sv.Detections → yalnızca aktif izler, tracker_id dolu. Kutular tespitin kendisidir."""
        boxes = _Boxes(detections.xyxy, detections.confidence, detections.class_id)
        output = self.tracker.update(boxes, frame)
        if not len(output):
            result = detections[np.zeros(len(detections), dtype=bool)]
            result.tracker_id = np.zeros(0, dtype=int)
            return result
        indices = output[:, 7].astype(int)
        result = detections[indices]
        result.tracker_id = output[:, 4].astype(int)
        return result
