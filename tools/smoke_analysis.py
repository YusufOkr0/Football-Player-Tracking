"""Bir saniyelik gerçek API/YOLO/ByteTrack/SigLIP/saha kontrolü."""

import importlib
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from fastapi.testclient import TestClient
from backend.config import ROOT

web = importlib.import_module("backend.server")


def main():
    mode = sys.argv[2] if len(sys.argv) > 2 else "fast"
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        clip = folder / "sample.mp4"
        candidates = list((ROOT / "outputs").glob("**/original.mp4"))
        candidates += list((ROOT / "archive").glob("*.mp4"))
        candidates += list((ROOT / "outputs").glob("**/tracked.mp4"))
        source_path = Path(sys.argv[1]) if len(sys.argv) > 1 else next(iter(candidates), None)
        if source_path is None:
            raise RuntimeError("Test videosu ver: python tools/smoke_analysis.py video.mp4")
        source = cv2.VideoCapture(str(source_path))
        writer = None
        try:
            for _ in range(25):
                ok, frame = source.read()
                if not ok:
                    raise RuntimeError("Örnek video okunamadı.")
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Test videosu yazılamadı.")
                writer.write(frame)
        finally:
            source.release()
            if writer is not None:
                writer.release()
        with patch.object(web, "OUTPUTS", folder / "analyses"), TestClient(web.app) as client:
            print("Hazırlık:", client.get("/api/saglik").json(), flush=True)
            with clip.open("rb") as video:
                response = client.post("/api/analiz", data={"mode": mode},
                                       files={"video": ("sample.mp4", video, "video/mp4")})
            response.raise_for_status()
            job_id = response.json()["id"]
            deadline = time.monotonic() + 600
            while True:
                state = client.get(f"/api/analiz/{job_id}").json()
                if state["state"] in ("done", "error"):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(state)
                time.sleep(.5)
            if state["state"] != "done":
                raise RuntimeError(state)
            assert state["stats"]["processed_frames"] > 0, state
            assert state["stats"]["mode"] == mode, state
            assert state["stats"]["teams_enabled"] is True, state
            assert state["stats"]["team_detections"]["0"] > 0, state
            assert state["stats"]["team_detections"]["1"] > 0, state
            assert "keypoints" in state["files"], state
            if state["stats"]["calibrated_frames"]:
                assert {"heatmap", "heatmap_team_0", "heatmap_team_1"} <= state["files"].keys(), state
            for key in state["files"]:
                result = client.get(state["files"][key]["url"])
                assert result.status_code == 200 and result.content, key
            if "positions" in state["files"]:
                positions = client.get(state["files"]["positions"]["url"]).json()
                assert len(positions["frames"]) == state["stats"]["processed_frames"]
                assert positions["fps"] == state["stats"]["fps"]
            print("SONUÇ:", state, flush=True)
            web.jobs.pop(job_id, None)


if __name__ == "__main__":
    main()
