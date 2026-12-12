"""tools/benchmark.py metriklerinin sentetik veriyle testleri (model gerekmez)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import Recorder, ball_on_feet, outside_pitch  # noqa: E402

FRAME = np.zeros((100, 200, 3), dtype=np.uint8)
IDENTITY = np.eye(3)
EMPTY = sv.Detections.empty()


def people(boxes, classes, ids, teams):
    detections = sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        confidence=np.full(len(boxes), .9, dtype=np.float32),
        class_id=np.asarray(classes),
        tracker_id=np.asarray(ids),
    )
    detections.data["team_id"] = np.asarray(teams)
    return detections


def ball(box):
    return sv.Detections(xyxy=np.asarray([box], dtype=np.float32),
                         confidence=np.asarray([.8], dtype=np.float32), class_id=np.asarray([0]))


def feed(recorder, tracked, balls=EMPTY, matrix=IDENTITY):
    recorder(frame=FRAME, detections=tracked, balls=balls, tracked=tracked, matrix=matrix)


class BenchmarkMetricTests(unittest.TestCase):
    def test_stable_two_team_tracks(self):
        recorder = Recorder()
        for _ in range(30):
            feed(recorder, people([[10, 10, 20, 40], [100, 10, 110, 40]], [2, 2], [1, 2], [0, 1]))
        result = recorder.summary(10)
        self.assertEqual(result["takip"]["benzersiz_id"], 2)
        self.assertEqual(result["takip"]["parcalanma_indeksi"], 1.0)
        self.assertEqual(result["sinif_kararliligi"]["sinif_titreme_orani"], 0.0)
        self.assertEqual(result["takim"]["denge_min_bolu_max"], 1.0)
        self.assertEqual(result["takim"]["takim_degisim_orani"], 0.0)
        self.assertEqual(result["tespit"]["saha_disi_kisi_orani"], 0.0)
        self.assertEqual(result["kalibre_orani"], 1.0)

    def test_class_flicker_and_mixed_tracks(self):
        recorder = Recorder()
        for index in range(20):
            feed(recorder, people([[10, 10, 20, 40]], [2 if index % 2 else 3], [5], [0]))
        result = recorder.summary(10)
        self.assertGreater(result["sinif_kararliligi"]["sinif_titreme_orani"], .9)
        self.assertEqual(result["sinif_kararliligi"]["karisik_sinifli_iz_orani"], 1.0)
        self.assertIn("sinif_titremesi", result["ornek_kareler"])

    def test_off_pitch_people_counted_with_homography(self):
        stretch = np.diag([2.0, 1.0, 1.0])  # görüntünün sağ yarısı sahanın dışına düşer
        recorder = Recorder()
        feed(recorder, people([[10, 10, 20, 40], [150, 10, 160, 40]], [2, 2], [1, 2], [0, 1]), matrix=stretch)
        result = recorder.summary(10)
        self.assertEqual(result["tespit"]["saha_disi_kisi_orani"], .5)
        self.assertEqual(result["tespit"]["kare_basina_saha_disi_oyuncu"], 1.0)
        self.assertEqual(result["tespit"]["saha_disi_sinif_toplam"], {"player": 1})
        self.assertEqual(result["ornek_kareler"]["saha_disi_kisi"], [0])

    def test_no_matrix_skips_pitch_metrics(self):
        recorder = Recorder()
        feed(recorder, people([[10, 10, 20, 40]], [2], [1], [0]), matrix=None)
        result = recorder.summary(10)
        self.assertIsNone(result["tespit"]["saha_disi_kisi_orani"])
        self.assertEqual(result["kalibre_orani"], 0.0)

    def test_new_ids_after_warmup_increase_churn(self):
        recorder = Recorder()
        for index in range(60):  # 6 sn, her 10 karede yeni ID (parçalanan iz)
            feed(recorder, people([[10, 10, 20, 40]], [2], [index // 10], [0]))
        result = recorder.summary(10)
        self.assertEqual(result["takip"]["benzersiz_id"], 6)
        self.assertEqual(result["takip"]["dakika_basina_yeni_id"], 40.0)  # 4 geç başlayan / 0.1 dk
        self.assertEqual(result["takip"]["parcalanma_indeksi"], 6.0)

    def test_ball_on_feet_and_jump(self):
        self.assertTrue(ball_on_feet([14, 36, 16, 38], [[10, 10, 20, 40]]))
        self.assertFalse(ball_on_feet([60, 60, 62, 62], [[10, 10, 20, 40]]))
        recorder = Recorder()
        player = people([[10, 10, 20, 40]], [2], [1], [0])
        feed(recorder, player, ball([14, 36, 16, 38]))
        feed(recorder, player, ball([180, 50, 182, 52]))  # bir karede saha boyunca sıçrama
        result = recorder.summary(10)
        self.assertEqual(result["top"]["gorunme_orani"], 1.0)
        self.assertEqual(result["top"]["ayak_bolgesinde_orani"], .5)
        self.assertEqual(result["top"]["fiziksel_olmayan_sicrama_orani"], 1.0)
        self.assertEqual(result["ornek_kareler"]["top_sicramasi"], [1])

    def test_outside_pitch_margin(self):
        result = outside_pitch([[.5, .5], [-.01, .5], [1.05, .5]])
        self.assertEqual(result.tolist(), [False, False, True])


if __name__ == "__main__":
    unittest.main()
