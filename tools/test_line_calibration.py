"""Çizgi tabanlı kalibrasyon (backend/line_calibration.py) için sentetik testler."""

import unittest

import cv2
import numpy as np

from backend import line_calibration as LC

FRAME_W, FRAME_H = 1280, 720
TRUE_C = np.array([52.5, LC.W + 40.0, -22.0])
TRUE_P = np.array([0.0, 16.0, 100 * np.log(520.0), 0.0])


def render(C=TRUE_C, p=TRUE_P):
    """Bilinen kameradan çim + beyaz çizgili sentetik kare."""
    H = np.diag([FRAME_W / LC.WW, FRAME_H / LC.WH, 1.]) @ LC.ptz_homography(C, p)
    frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    frame[:] = (40, 120, 50)
    frame[:FRAME_H // 6] = (70, 70, 70)  # tribün
    for segment in LC.SEGMENTS:
        u, v, z = LC._project(H, np.c_[segment, np.ones(len(segment))])
        ok = (z > 0) & (np.abs(u) < 5 * FRAME_W) & (np.abs(v) < 5 * FRAME_H)
        for part in np.split(np.arange(len(u)), np.flatnonzero(np.diff(ok.astype(int))) + 1):
            if len(part) > 1 and ok[part[0]]:
                cv2.polylines(frame, [np.c_[u[part], v[part]].astype(np.int32)], False, (235, 235, 235), 3)
    return frame, LC.to_matrix(LC.ptz_homography(C, p))


def pitch_error_m(matrix, truth):
    grid = np.array([(x, y) for x in np.linspace(.15, .85, 5) for y in np.linspace(.45, .95, 4)], np.float32)
    a = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), np.asarray(matrix, float)).reshape(-1, 2)
    b = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), np.asarray(truth, float)).reshape(-1, 2)
    return float(np.median(np.linalg.norm((a - b) * (LC.L, LC.W), axis=1)))


def shifted(matrix, dx_m, dy_m):
    """Modelin kayık ipucunu taklit et: sahayı metre cinsinden kaydır."""
    shift = np.array([[1, 0, dx_m / LC.L], [0, 1, dy_m / LC.W], [0, 0, 1.]])
    return shift @ matrix


class LineCalibrationTests(unittest.TestCase):
    def test_matrix_conversions_round_trip(self):
        H = LC.ptz_homography(TRUE_C, TRUE_P)
        M = LC.to_matrix(H)
        back = np.linalg.inv(np.diag([LC.L, LC.W, 1.]) @ M @ np.diag([1 / LC.WW, 1 / LC.WH, 1.]))
        np.testing.assert_allclose(back / back[2, 2], H / H[2, 2], rtol=1e-6, atol=1e-6)

    def test_decompose_recovers_camera_position(self):
        C = LC.decompose(LC.ptz_homography(TRUE_C, TRUE_P))
        np.testing.assert_allclose(C, TRUE_C, atol=.05)

    def test_quality_separates_true_and_shifted_calibration(self):
        frame, truth = render()
        features = LC.line_features(cv2, frame)
        work = lambda M: np.linalg.inv(np.diag([LC.L, LC.W, 1.]) @ M @ np.diag([1 / LC.WW, 1 / LC.WH, 1.]))
        good = LC.quality(cv2, LC.orient(work(truth)), features)
        bad = LC.quality(cv2, LC.orient(work(shifted(truth, 4, 2))), features)
        self.assertTrue(LC.is_good(good), good)
        self.assertFalse(LC.is_good(bad), bad)

    def test_shifted_model_hint_is_pulled_onto_lines(self):
        frame, truth = render()
        hint = shifted(truth, 3.0, 1.5)
        self.assertGreater(pitch_error_m(hint, truth), 2.5)
        calibration = LC.LineCalibration(cv2, 10)
        matrix, status = calibration.update(frame, hint)
        self.assertIn(status, ("lines", "ptz"))
        self.assertLess(pitch_error_m(matrix, truth), .6)

    def test_camera_position_is_learned_and_ptz_tracks_pan(self):
        calibration = LC.LineCalibration(cv2, 10)
        frame, truth = render()
        for step in range(16):  # sabit sahne: kamera konumu örnekleri toplanır
            p = TRUE_P + (step * .4, 0, 0, 0)  # yavaş pan
            frame, truth = render(p=p)
            matrix, status = calibration.update(frame, shifted(truth, 2.0, 0))
        self.assertIsNotNone(calibration.C)
        self.assertLess(np.linalg.norm(calibration.C - TRUE_C), 3.0)
        self.assertEqual(status, "ptz")
        self.assertLess(pitch_error_m(matrix, truth), .5)

    def test_no_lines_falls_back_to_model_matrix(self):
        frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        frame[:] = (40, 120, 50)
        hint = np.eye(3)
        matrix, status = LC.LineCalibration(cv2, 10).update(frame, hint)
        self.assertEqual(status, "model")
        self.assertIs(matrix, hint)

    def test_off_pitch_clutter_does_not_hide_true_calibration(self):
        """Saha dışındaki beyaz yapılar (reklam panosu, file) geri uyumu düşürmemeli; kayık çözüm yine reddedilir."""
        frame, truth = render()
        H = np.diag([FRAME_W / LC.WW, FRAME_H / LC.WH, 1.]) @ LC.ptz_homography(TRUE_C, TRUE_P)
        for y_m in (-9.0, -14.0, LC.W + 5.0):  # taç çizgilerinin arkasında uzun çizgiler (görüntüde ayrık)
            u, v, z = LC._project(H, np.array([[x, y_m, 1.] for x in np.linspace(-5, LC.L + 5, 60)]))
            ok = z > 0
            cv2.polylines(frame, [np.c_[u[ok], v[ok]].astype(np.int32)], False, (235, 235, 235), 3)
        features = LC.line_features(cv2, frame)
        work = LC.to_work(truth)
        self.assertTrue(LC.is_good(LC.quality(cv2, work, features)))
        self.assertFalse(LC.is_good(LC.quality(cv2, LC.to_work(shifted(truth, 4, 2)), features)))

    def test_gap_is_filled_from_both_verified_ends(self):
        """Doğrulanmamış kısa boşluk iki uçtaki PTZ açısından doldurulur; kesme/uzun boşluk doldurulmaz."""
        calibration = LC.LineCalibration(cv2, 10)
        start, end = TRUE_P, TRUE_P + (4.0, .5, 3.0, 0)
        log = [("ptz", TRUE_C, start, LC.ptz_homography(TRUE_C, start))]
        log += [("model", None, None, None)] * 9
        log += [("ptz", TRUE_C, end, LC.ptz_homography(TRUE_C, end))]
        calibration.log = list(log)
        filled = calibration.gap_matrices()
        self.assertEqual(sorted(filled), list(range(1, 10)))
        middle = LC.to_matrix(LC.ptz_homography(TRUE_C, (start + end) / 2))
        self.assertLess(pitch_error_m(filled[5], middle), 1e-3)
        calibration.cuts = {6}  # sahne kesmesi: iki uç farklı çekim olabilir
        self.assertEqual(calibration.gap_matrices(), {})
        calibration.cuts = set()
        self.assertEqual(calibration.gap_matrices(max_seconds=.5), {})  # 0.9 sn > 0.5 sn

    def test_strong_hint_rescues_wrong_model_hint(self):
        """Model ipucu çok yanlışken (ör. 30 m kayık) güçlü ipucu (NBJW) doğru sonuca götürür."""
        frame, truth = render()
        work = LC.to_work(truth)
        calls = []
        calibration = LC.LineCalibration(cv2, 10)
        matrix, status = calibration.update(frame, shifted(truth, 30.0, 0),
                                            lambda image: calls.append(1) or work)
        self.assertTrue(calls)
        self.assertIn(status, ("lines", "ptz"))
        self.assertLess(pitch_error_m(matrix, truth), .6)

    def test_failing_strong_hint_is_ignored(self):
        frame, truth = render()

        def broken(image):
            raise RuntimeError("model yok")

        matrix, status = LC.LineCalibration(cv2, 10).update(frame, shifted(truth, 3.0, 1.5), broken)
        self.assertIn(status, ("lines", "ptz"))
        self.assertLess(pitch_error_m(matrix, truth), .6)

    def test_advertising_board_is_not_a_line(self):
        """Karşı taç çizgisinin hemen arkasındaki reklam panosu (kenarı + yazıları) çizgi sayılmamalı;
        yoksa taç çizgisi panoya oturuyordu. Pano yeşil (çim renginde) olsa da."""
        H = np.diag([FRAME_W / LC.WW, FRAME_H / LC.WH, 1.]) @ LC.ptz_homography(TRUE_C, TRUE_P)
        for board_color in ((235, 235, 235), (100, 170, 105)):  # beyaz pano; yeşil pano (doygunluk çimin ~%62si)
            frame, truth = render()
            u, v, z = LC._project(H, np.array([[x, 0., 1.] for x in np.linspace(0, LC.L, 200)]))
            ok = (z > 0) & (u >= 0) & (u < FRAME_W)
            u, v = u[ok], v[ok]
            # pano: çizginin 5 px üstünden 18 px yukarı, dolu bant
            band = np.r_[np.c_[u, v - 23], np.c_[u, v - 5][::-1]].astype(np.int32)
            cv2.fillPoly(frame, [band], board_color)
            for x in range(int(u.min()) + 10, int(u.max()) - 10, 14):  # pano yazısı: ince beyaz harf çizgileri
                y = int(np.interp(x, u, v))
                cv2.line(frame, (x, y - 20), (x + 6, y - 9), (250, 250, 250), 2)
                cv2.line(frame, (x, y - 9), (x + 8, y - 9), (250, 250, 250), 2)
            features = LC.line_features(cv2, frame)
            line = features["dt"] < .5
            board = np.zeros(line.shape, bool)
            for x, y in zip((u * LC.WW / FRAME_W).astype(int), (v * LC.WH / FRAME_H).astype(int)):
                board[max(0, y - 11):max(0, y - 3), max(0, x - 1):x + 2] = True
            self.assertLess(int((line & board).sum()), 10, board_color)
            matrix, status = LC.LineCalibration(cv2, 10).update(frame, shifted(truth, 0, -1.5))
            self.assertIn(status, ("lines", "ptz"))
            self.assertLess(pitch_error_m(matrix, truth), .6, board_color)

    def test_near_touchline_next_to_dull_surround_is_kept(self):
        """Yakın taç çizgisinin dışı çim olmayabilir (Mac11: gri-yeşil ısınma alanı). Pano testi
        bu çizgiyi silmemeli; yoksa kalibrasyon yalnız uzak çizgilere kalıp doğrulanamıyordu."""
        frame, truth = render()
        H = np.diag([FRAME_W / LC.WW, FRAME_H / LC.WH, 1.]) @ LC.ptz_homography(TRUE_C, TRUE_P)
        xs = np.linspace(-30, LC.L + 30, 120)
        u, v, z = LC._project(H, np.r_[[[x, LC.W + .15, 1.] for x in xs], [[x, LC.W + 12, 1.] for x in xs[::-1]]])
        dull = frame.copy()
        cv2.fillPoly(dull, [np.c_[u, v].astype(np.int32)], (95, 115, 100))  # düşük doygunluklu yeşilimsi
        near = np.zeros((LC.WH, LC.WW), bool)
        nu, nv, _ = LC._project(LC.ptz_homography(TRUE_C, TRUE_P), np.array([[x, LC.W, 1.] for x in np.linspace(0, LC.L, 300)]))
        keep = (nu >= 0) & (nu < LC.WW) & (nv >= 0) & (nv < LC.WH)
        near[nv[keep].astype(int), nu[keep].astype(int)] = True
        near = cv2.dilate(near.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        found = lambda image: int(((LC.line_features(cv2, image)["dt"] < .5) & near).sum())
        self.assertGreater(found(frame), 50)
        self.assertGreater(found(dull), .5 * found(frame))  # çizginin dış kenarı çim bölgesinin dışında kalır
        matrix, status = LC.LineCalibration(cv2, 10).update(dull, shifted(truth, 3.0, 1.5))
        self.assertIn(status, ("lines", "ptz"))
        self.assertLess(pitch_error_m(matrix, truth), .6)

    def test_nbjw_estimator_without_weights_returns_none(self):
        from unittest import mock
        from backend import nbjw_field
        nbjw_field.estimator.cache_clear()
        try:
            with mock.patch.object(nbjw_field, "NBJW", nbjw_field.NBJW / "yok"):
                self.assertFalse(nbjw_field.available())
                self.assertIsNone(nbjw_field.estimator("cpu"))
        finally:
            nbjw_field.estimator.cache_clear()


if __name__ == "__main__":
    unittest.main()
