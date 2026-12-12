import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import supervision as sv

from backend.detection import split_detections
from backend.projection import PitchTimeline, clean_track, pitch_positions, view_polygon
from backend.teams import TeamClassifier, crop_player
from backend.tracking import PlayerTracker
from backend.field_detection import FieldCalibration, VERTICES


def example_detections():
    return sv.Detections(
        xyxy=np.asarray([[10, 10, 30, 50], [70, 10, 90, 50],
                         [1, 10, 9, 50], [45, 10, 55, 50]], dtype=np.float32),
        confidence=np.ones(4, dtype=np.float32) * .95,
        class_id=np.asarray([2, 2, 1, 3]),
        tracker_id=np.asarray([10, 11, 12, 13]),
    )


class StageTests(unittest.TestCase):
    def test_optical_flow_expires_instead_of_freezing_old_matrix(self):
        xy = (VERTICES * (800, 500) * .8 + (50, 40)).astype(np.float32)
        class Keypoints:
            def __len__(self):
                return 1
        keypoints = Keypoints()
        keypoints.xy, keypoints.conf = Mock(), Mock()
        keypoints.xy.cpu.return_value.numpy.return_value = xy[None]
        keypoints.conf.cpu.return_value.numpy.return_value = np.ones((1, 32), dtype=np.float32)
        model = Mock()
        model.predict.side_effect = [[Mock(keypoints=keypoints)]] + [[Mock(keypoints=None)]] * 4
        calibration = FieldCalibration(cv2, 10)
        frame = np.zeros((500, 800, 3), dtype=np.uint8)
        for point in xy:
            cv2.circle(frame, tuple(point.astype(int)), 4, (255, 255, 255), -1)
        self.assertIsNotNone(calibration.update(model, frame, {})[0])
        for _ in range(3):
            self.assertIsNotNone(calibration.update(model, frame, {})[0])
            self.assertEqual(calibration.status, "flow")
        self.assertIsNone(calibration.update(model, frame, {})[0])
        self.assertIsNone(calibration.xy)

    def test_calibration_uses_valid_candidate_not_first_pose(self):
        xy = VERTICES * (800, 500) * .8 + (50, 40)
        # Basit tensor benzeri nesne; Ultralytics yüklemeye gerek yok.
        class Keypoints:
            def __len__(self):
                return 2
        keypoints = Keypoints()
        keypoints.xy = Mock()
        keypoints.xy.cpu.return_value.numpy.return_value = np.asarray([np.zeros_like(xy), xy])
        keypoints.conf = Mock()
        keypoints.conf.cpu.return_value.numpy.return_value = np.ones((2, 32), dtype=np.float32)
        model = Mock()
        model.predict.return_value = [Mock(keypoints=keypoints)]
        calibration = FieldCalibration(cv2, 10)
        matrix, points, confidence = calibration.update(
            model, np.zeros((500, 800, 3), dtype=np.uint8), {"imgsz": 640})
        self.assertIsNotNone(matrix)
        np.testing.assert_array_equal(points, xy)
        self.assertEqual(calibration.status, "detected")
        self.assertEqual(model.predict.call_args.kwargs["imgsz"], 960)

    def test_team_heatmaps_accumulate_separately(self):
        import json
        tracked = example_detections()
        tracked.data["team_id"] = np.asarray([0, 1, 0, -1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pitch_positions.json"
            positions = {10: (.2, .3), 11: (.7, .3), 12: (.05, .5)}
            with PitchTimeline(cv2, path, 10) as timeline:
                timeline.add(tracked, positions, None)
                self.assertAlmostEqual(float(timeline.density.sum()), .3, places=5)
                self.assertAlmostEqual(float(timeline.team_density[0].sum()), .2, places=5)
                self.assertAlmostEqual(float(timeline.team_density[1].sum()), .1, places=5)
            self.assertTrue((Path(folder) / "heatmap_team_0.png").is_file())
            self.assertTrue((Path(folder) / "heatmap_team_1.png").is_file())
            self.assertEqual(len(json.loads(path.read_text())["frames"]), 1)

    def test_clean_track_drops_outlier_and_bridges_short_gap(self):
        fps = 10
        frames = list(range(40))
        xy = np.c_[np.linspace(.2, .4, 40), np.full(40, .5)]
        xy[10] = (.9, .9)  # tek karelik homografi sıçraması (~60 m)
        xy[20:24] = np.nan  # 0.4 sn kalibrasyon boşluğu
        xy[30:] = np.nan  # iz sonunda kalibrasyon yok → uydurulmaz
        out = clean_track(frames, xy, fps)
        self.assertLess(abs(out[10, 0] - np.linspace(.2, .4, 40)[10]), .01)
        self.assertTrue(np.isfinite(out[20:24]).all())
        self.assertTrue(np.isnan(out[30:]).all())

    def test_clean_track_drops_short_calibration_burst(self):
        xy = np.c_[np.full(40, .5), np.full(40, .5)]
        xy[20:23, 0] += 8 / 105  # 3 kare 8 m kayma (≈80 m/sn): kalibrasyon titremesi
        out = clean_track(list(range(40)), xy, 10)
        self.assertLess(np.abs(out[20:23, 0] - .5).max() * 105, 1.0)

    def test_clean_track_does_not_invent_long_gaps(self):
        xy = np.c_[np.linspace(.2, .4, 60), np.full(60, .5)]
        xy[10:40] = np.nan  # 3 sn boşluk
        out = clean_track(list(range(60)), xy, 10)
        self.assertTrue(np.isnan(out[10:40]).all())
        self.assertTrue(np.isfinite(out[:10]).all())

    def test_team_classifier_only_loads_image_processor(self):
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        with patch("transformers.SiglipVisionModel.from_pretrained", return_value=model), \
                patch("transformers.AutoImageProcessor.from_pretrained") as image_processor, \
                patch("transformers.AutoProcessor.from_pretrained",
                      side_effect=AssertionError("Metin tokenizer'ı yüklenmemeli")):
            classifier = TeamClassifier(device="cpu")
            image_processor.assert_called_once_with(
                "google/siglip-base-patch16-224", use_fast=False
            )
            classifier.close()

    def test_detection_separates_ball_without_remapping_classes(self):
        detections = sv.Detections(
            xyxy=np.asarray([[1, 1, 3, 3], [10, 10, 30, 50]], dtype=np.float32),
            confidence=np.asarray([.9, .9], dtype=np.float32),
            class_id=np.asarray([0, 2]),
        )
        balls, players = split_detections(detections)
        self.assertEqual(balls.class_id.tolist(), [0])
        self.assertEqual(players.class_id.tolist(), [2])

    def test_tracking_retains_ids_between_frames(self):
        tracker = PlayerTracker(25)
        first = tracker.update(example_detections())
        second = tracker.update(example_detections())
        self.assertTrue(len(first))
        np.testing.assert_array_equal(first.tracker_id, second.tracker_id)

    def test_invalid_crop_is_ignored(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertIsNone(crop_player(frame, [-20, -20, -1, -1]))
        self.assertIsNone(crop_player(frame, [120, 120, 130, 130]))

    def test_projection_preserves_teams_and_omits_referee(self):
        tracked = example_detections()
        tracked.data["team_id"] = np.asarray([0, 1, 0, -1])
        record = {"tid": tracked.tracker_id, "cls": tracked.class_id, "matrix": np.eye(3),
                  "pitch": np.asarray([(.2, .5), (.8, .5), (.01, .5), (.5, .5)])}
        players, balls = pitch_positions([record] * 3, [None] * 3, 10, (100, 100))
        self.assertEqual(sorted(players[1]), [10, 11, 12])  # hakem (13) 2B'ye girmez
        self.assertEqual(balls, [None] * 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "positions.json"
            with PitchTimeline(cv2, path, 10) as timeline:
                timeline.add(tracked, players[1], None)
            points = json.loads(path.read_text())["frames"][0]
        self.assertEqual([point[4] for point in points], [0, 1, 0])
        self.assertTrue(all(0 <= point[0] <= 1 and 0 <= point[1] <= 1 for point in points))

    def test_uncalibrated_frame_is_not_projected(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "positions.json"
            with PitchTimeline(cv2, path, 10) as timeline:
                timeline.add(example_detections(), {}, None)
                timeline.add(example_detections(), {10: (.5, .5)}, (.4, .4))
            frames = json.loads(path.read_text())["frames"]
            self.assertIsNone(frames[0])
            self.assertEqual(len(frames[1]), 2)

    def test_camera_view_polygon_is_written_per_frame(self):
        import json
        # Görüntünün sol yarısı sahanın sol yarısını görüyor: x_saha = 0.5 * x_görüntü.
        matrix = np.diag([.5, 1., 1.])
        polygon = view_polygon(cv2, matrix)
        self.assertIsNotNone(polygon)
        xs = [x for x, _ in polygon]
        self.assertAlmostEqual(min(xs), 0, places=3)
        self.assertAlmostEqual(max(xs), .5, places=3)
        self.assertIsNone(view_polygon(cv2, None))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "positions.json"
            with PitchTimeline(cv2, path, 10) as timeline:
                timeline.add(example_detections(), {10: (.2, .5)}, None, (True, polygon))
                timeline.add(example_detections(), {10: (.2, .5)}, None, (False, None))
            views = json.loads(path.read_text())["views"]
        self.assertEqual(views[0][0], True)
        self.assertEqual(len(views[0][1]), len(polygon))
        self.assertIsNone(views[1])


if __name__ == "__main__":
    unittest.main()
