import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import config
from backend.field_detection import VERTICES, homography
from backend.analysis import AnalizHatasi
from backend.analysis import transcode
from backend.analysis import annotate
from backend.visualization import save_tactical_images

web = importlib.import_module("backend.server")


class ConfigurationTests(unittest.TestCase):
    def test_existing_models(self):
        self.assertTrue(config.model_path().is_file())
        self.assertTrue(config.field_model_path().is_file())

    def test_override_is_not_silently_replaced(self):
        with patch.dict(os.environ, {"PLAYER_MODEL": "missing/custom.pt"}):
            self.assertEqual(config.model_path(), config.ROOT / "missing/custom.pt")

    def test_field_model_choice(self):
        """Saha ipucu modeli varsayılan NBJW; SAHA_MODELI=pitch eski pitch.pt'yi seçer, tanınmayan
        değer ya da eksik pitch.pt sessizce NBJW'ye dönmez, analiz başlamadan hata verir."""
        from backend.analysis import ensure_ready
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SAHA_MODELI", None)
            self.assertEqual(config.field_model_choice(), "nbjw")
        with patch.dict(os.environ, {"SAHA_MODELI": " Pitch "}):
            self.assertEqual(config.field_model_choice(), "pitch")
        with patch.dict(os.environ, {"SAHA_MODELI": "eski"}), \
                self.assertRaisesRegex(AnalizHatasi, "SAHA_MODELI"):
            ensure_ready()
        with patch.dict(os.environ, {"SAHA_MODELI": "pitch", "FIELD_MODEL": "missing/pitch.pt"}), \
                self.assertRaisesRegex(AnalizHatasi, "Saha modeli bulunamadı"):
            ensure_ready()

    def test_pitch_vertices(self):
        self.assertEqual(VERTICES.shape, (32, 2))
        self.assertTrue(np.isfinite(VERTICES).all())

    def test_speed_profiles_are_explicit(self):
        self.assertEqual(config.PROFILES["fast"]["fps"], 15)
        self.assertLess(config.PROFILES["fast"]["imgsz"], config.PROFILES["quality"]["imgsz"])
        self.assertIsNone(config.PROFILES["quality"]["fps"])
        self.assertIsNone(config.PROFILES["quality"]["width"])

    def test_fast_video_conversion(self):
        with patch("backend.analysis.ffmpeg_path", return_value="ffmpeg"), \
                patch("backend.analysis.subprocess.run") as run:
            transcode(Path("in.mp4"), Path("out.mp4"), fps=10, max_width=1280)
        command = run.call_args.args[0]
        filters = command[command.index("-vf") + 1]
        self.assertIn("min(iw,1280)", filters)
        self.assertIn("fps=10.", filters)
        self.assertIn("veryfast", command)

    def test_homography(self):
        matrix = homography(cv2, VERTICES * (800, 500) * .8 + (50, 40),
                            np.ones(32), 800, 500)
        self.assertIsNotNone(matrix)
        self.assertIsNone(homography(cv2, VERTICES, np.zeros(32), 800, 500))

    def test_heatmap(self):
        with tempfile.TemporaryDirectory() as directory:
            density = np.zeros((436, 718), dtype=np.float32)
            density[200, 300] = 10
            save_tactical_images(cv2, Path(directory), density)
            image = cv2.imread(str(Path(directory) / "heatmap.png"))
            self.assertEqual(image.shape, (512, 800, 3))

    def test_detection_style_includes_box_class_and_confidence(self):
        import supervision as sv
        detections = sv.Detections(
            xyxy=np.asarray([[20, 35, 50, 85]], dtype=np.float32),
            confidence=np.asarray([.91]), class_id=np.asarray([2]))
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            result = annotate(cv2, image, detections, style="detection")
        self.assertEqual(put_text.call_args.args[1], "player 0.91")
        self.assertTrue(result[60, 20].any())
        self.assertFalse(image.any())  # Kaynak kare değiştirilmez.


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(web.app)
        self.directory = tempfile.TemporaryDirectory()
        self.outputs = patch.object(web, "OUTPUTS", Path(self.directory.name))
        self.outputs.start()

    def tearDown(self):
        self.outputs.stop()
        self.directory.cleanup()

    def test_index(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Maç Analizi", response.text)
        self.assertNotIn('id="enableTeams"', response.text)
        self.assertEqual(response.headers.get("cache-control"), "no-cache")

    def test_health(self):
        self.assertTrue(self.client.get("/api/saglik").json()["ready"])

    def test_health_reports_selected_field_model(self):
        with patch.dict(os.environ, {"SAHA_MODELI": "pitch"}):
            data = self.client.get("/api/saglik").json()
        self.assertTrue(data["ready"])
        self.assertEqual(data["field_model_name"], "pitch.pt")
        self.assertEqual(Path(data["field_model"]), config.field_model_path())
        self.assertTrue(data["field_model_exists"])

    def test_invalid_upload(self):
        response = self.client.post("/api/analiz", files={"video": ("bad.txt", b"text")})
        self.assertEqual(response.status_code, 400)

    def test_invalid_mode(self):
        response = self.client.post("/api/analiz", data={"mode": "unknown"},
                                    files={"video": ("sample.mp4", b"video")})
        self.assertEqual(response.status_code, 400)

    def test_empty_upload_releases_worker(self):
        with patch.object(web, "ensure_ready"):
            response = self.client.post("/api/analiz", files={"video": ("empty.mp4", b"")})
        self.assertEqual(response.status_code, 400)
        self.assertTrue(web.worker_slot.acquire(blocking=False))
        web.worker_slot.release()

    def test_missing_job(self):
        self.assertEqual(self.client.get(f"/api/analiz/{uuid4()}").status_code, 404)
        self.assertEqual(self.client.get("/api/analiz/not-a-uuid").status_code, 422)

    def test_missing_model(self):
        with patch.object(web, "ensure_ready", side_effect=AnalizHatasi("Model bulunamadı.")):
            response = self.client.post("/api/analiz", files={"video": ("sample.mp4", b"video")})
        self.assertEqual(response.status_code, 503)

    def test_missing_team_dependencies_fail_before_upload(self):
        from backend.teams import TeamError
        with patch.object(web, "ensure_ready", side_effect=TeamError("Takım paketleri eksik.")):
            response = self.client.post("/api/analiz", files={"video": ("sample.mp4", b"video")})
        self.assertEqual(response.status_code, 503)
        self.assertIn("Takım paketleri", response.json()["detail"])

    def test_client_cannot_disable_team_assignment(self):
        with patch.object(web, "ensure_ready"), patch.object(web.executor, "submit") as submit:
            response = self.client.post(
                "/api/analiz", data={"teams": "false"},
                files={"video": ("sample.mp4", b"video")},
            )
        try:
            self.assertEqual(response.status_code, 202)
            # İşçiye takım seçeneği gitmez: run_job, id, source, folder, name, mode.
            self.assertEqual(len(submit.call_args.args), 6)
            self.assertEqual(submit.call_args.args[-1], "fast")
        finally:
            web.worker_slot.release()
            web.jobs.pop(response.json().get("id"), None)

    def test_busy_worker(self):
        web.worker_slot.acquire()
        try:
            with patch.object(web, "ensure_ready"):
                response = self.client.post("/api/analiz", files={"video": ("sample.mp4", b"video")})
            self.assertEqual(response.status_code, 409)
        finally:
            web.worker_slot.release()

    def test_persisted_job_and_file_allowlist(self):
        job_id = str(uuid4())
        folder = Path(self.directory.name) / job_id
        folder.mkdir()
        job = {"state": "done", "files": {"tracking": {"name": "tracked.mp4"}}}
        (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
        (folder / "tracked.mp4").write_bytes(b"video")
        self.assertEqual(self.client.get(f"/api/analiz/{job_id}").json(), job)
        self.assertEqual(self.client.get(f"/api/analiz/{job_id}/dosya/tracking").content, b"video")
        self.assertEqual(self.client.get(f"/api/analiz/{job_id}/dosya/unknown").status_code, 404)
        web.jobs.pop(job_id, None)

    def test_archive_lists_finished_jobs_with_cover(self):
        root = Path(self.directory.name)
        done, failed = str(uuid4()), str(uuid4())
        for job_id, state in ((done, "done"), (failed, "error")):
            (root / job_id).mkdir()
            job = {"state": state, "stats": {"video_name": "Mac.mp4", "mode": "fast", "verified_frames": 3},
                   "files": {"tracking": {"name": "tracked.mp4"}, "heatmap": {"name": "heatmap.png"}}}
            (root / job_id / "job.json").write_text(json.dumps(job), encoding="utf-8")
        (root / "notlar").mkdir()  # UUID olmayan klasör yok sayılır
        writer = cv2.VideoWriter(str(root / done / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 36))
        for value in range(5):
            writer.write(np.full((36, 64, 3), value * 40, dtype=np.uint8))
        writer.release()
        try:
            items = self.client.get("/api/analizler").json()
            self.assertEqual([item["id"] for item in items], [done])
            self.assertEqual(items[0]["name"], "Mac.mp4")
            self.assertEqual(items[0]["verified_frames"], 3)
            self.assertEqual(items[0]["files"], ["heatmap", "tracking"])
            response = self.client.get(items[0]["cover"])
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.content.startswith(b"\xff\xd8"))
            self.assertTrue((root / done / web.COVER).is_file())  # sonraki isteklerde yeniden üretilmez
            self.assertEqual(self.client.get(f"/api/analiz/{failed}/kapak").status_code, 404)
        finally:
            web.jobs.pop(done, None)
            web.jobs.pop(failed, None)


if __name__ == "__main__":
    unittest.main()
