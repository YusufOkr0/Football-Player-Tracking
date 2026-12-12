import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .analysis import AnalizHatasi, analyze, ensure_ready, ffmpeg_path
from .config import FIELD_MODELS, OUTPUTS, FRONTEND, field_model_choice, field_model_path, model_path, PROFILES, runtime_device
from . import nbjw_field
from .teams import TeamError

LIMIT = 512 * 1024 * 1024
SUFFIXES = {".mp4", ".webm", ".mov"}
ARTIFACTS = {
    "original": "original.mp4",
    "detection": "annotated.mp4",
    "tracking": "tracked.mp4",
    "keypoints": "keypoints.mp4",
    "heatmap": "heatmap.png",
    "heatmap_team_0": "heatmap_team_0.png",
    "heatmap_team_1": "heatmap_team_1.png",
    "pitch": "pitch_map.png",
    "positions": "pitch_positions.json",
    "statistics": "video_statistics.json",
}
# Arşiv listesinde gösterilen istatistikler (tam kayıt /api/analiz/{id} ile alınır).
SUMMARY_STATS = ("mode", "duration_seconds", "processed_frames", "calibrated_frames",
                 "verified_frames", "filled_frames", "player_ids", "field_model")
COVER = "kapak.jpg"
app = FastAPI(title="Taç Çizgisi", docs_url=None, redoc_url=None)
executor = ThreadPoolExecutor(max_workers=1)
worker_slot = Lock()
state_lock = Lock()
jobs = {}
log = logging.getLogger(__name__)


def update(job_id, **changes):
    with state_lock:
        jobs[job_id].update(changes)
        if changes.get("state") in {"done", "error"}:
            (OUTPUTS / job_id / "job.json").write_text(
                json.dumps(jobs[job_id], ensure_ascii=False, indent=2), encoding="utf-8"
            )


def run_job(job_id, source, folder, name, mode):
    try:
        stats = analyze(source, folder, name, lambda message: update(
            job_id, state="running", message=message
        ), mode=mode)
        (folder / "video_statistics.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        files = {
            key: {"url": f"/api/analiz/{job_id}/dosya/{key}", "name": filename}
            for key, filename in ARTIFACTS.items()
            if (folder / filename).is_file()
        }
        update(job_id, state="done", message="Analiz tamamlandı.", stats=stats, files=files)
    except (AnalizHatasi, TeamError) as exc:
        update(job_id, state="error", message=str(exc))
    except Exception:
        log.exception("Analiz başarısız oldu: %s", job_id)
        update(job_id, state="error", message="Analiz tamamlanamadı. Python terminalindeki hata kaydına bak.")
    finally:
        try:
            source.unlink(missing_ok=True)
        finally:
            worker_slot.release()


@app.get("/")
def index():
    # Tarayıcı eski arayüzü önbellekten göstermesin: her açılışta sürüm kontrolü.
    return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/saglik")
def health():
    ready, message = True, ""
    pitch = field_model_choice() == "pitch"
    try:
        ensure_ready()
    except (AnalizHatasi, TeamError) as exc:
        ready, message = False, str(exc)
    return {
        "ready": ready,
        "message": message,
        "player_model": str(model_path()),
        "player_model_exists": model_path().is_file(),
        # Saha ipucu modeli (SAHA_MODELI): varsayılan NBJW (SoccerNet), "pitch" ise kendi eğitilen pitch.pt.
        "field_model": str(field_model_path()) if pitch else str(nbjw_field.NBJW / "weights"),
        "field_model_exists": field_model_path().is_file() if pitch else nbjw_field.available(),
        "field_model_name": FIELD_MODELS.get(field_model_choice(), field_model_choice()),
        "ffmpeg": ffmpeg_path(),
        "device": runtime_device(),
    }


@app.post("/api/analiz", status_code=202)
def start_analysis(video: UploadFile = File(...), mode: str = Form("fast")):
    if mode not in PROFILES:
        raise HTTPException(400, "Geçersiz analiz modu.")
    name = (video.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES:
        raise HTTPException(400, "MP4, WebM veya MOV biçiminde bir video seç.")
    if video.size is not None and video.size > LIMIT:
        raise HTTPException(413, "Video en fazla 512 MB olabilir.")
    try:
        ensure_ready()
    except (AnalizHatasi, TeamError) as exc:
        raise HTTPException(503, str(exc)) from exc
    if not worker_slot.acquire(blocking=False):
        raise HTTPException(409, "Başka bir video analiz ediliyor. Tamamlanınca tekrar dene.")

    job_id = str(uuid4())
    folder = OUTPUTS / job_id
    source = folder / ("upload" + suffix)
    scheduled = False
    try:
        folder.mkdir(parents=True)
        size = 0
        with source.open("wb") as output:
            while chunk := video.file.read(1024 * 1024):
                size += len(chunk)
                if size > LIMIT:
                    raise HTTPException(413, "Video en fazla 512 MB olabilir.")
                output.write(chunk)
        if not size:
            raise HTTPException(400, "Video dosyası boş.")
        with state_lock:
            jobs[job_id] = {"state": "queued", "message": "Video alındı. Analiz hazırlanıyor."}
        executor.submit(run_job, job_id, source, folder, name, mode)
        scheduled = True
        return {"id": job_id}
    finally:
        if not scheduled:
            worker_slot.release()
            with state_lock:
                jobs.pop(job_id, None)
            if folder.exists():
                source.unlink(missing_ok=True)
                folder.rmdir()


@app.get("/api/analiz/{job_id}")
def status(job_id: UUID):
    with state_lock:
        job = jobs.get(str(job_id))
        if job is None:
            saved = OUTPUTS / str(job_id) / "job.json"
            if saved.is_file():
                try:
                    job = json.loads(saved.read_text(encoding="utf-8"))
                    jobs[str(job_id)] = job
                except (OSError, ValueError):
                    log.warning("Analiz kaydı okunamadı: %s", job_id)
        if job is None:
            raise HTTPException(404, "Analiz bulunamadı. Videoyu yeniden yükle.")
        return dict(job)


@app.get("/api/analiz/{job_id}/dosya/{key}")
def artifact(job_id: UUID, key: str):
    job = status(job_id)
    if job["state"] != "done" or key not in job["files"]:
        raise HTTPException(404, "Çıktı dosyası bulunamadı.")
    filename = ARTIFACTS[key]
    return FileResponse(OUTPUTS / str(job_id) / filename, filename=filename,
                        content_disposition_type="inline")


@app.get("/api/analizler")
def archive():
    """Tamamlanmış analizler, en yenisi önce (arayüzdeki arşiv listesi)."""
    items = []
    folders = OUTPUTS.iterdir() if OUTPUTS.is_dir() else []
    for folder in folders:
        try:
            job_id = str(UUID(folder.name))
        except ValueError:
            continue
        saved = folder / "job.json"
        if not saved.is_file():
            continue  # sürüyor ya da yarım kalmış
        try:
            job = status(UUID(job_id))
            finished = saved.stat().st_mtime
        except (HTTPException, OSError):
            continue
        if job.get("state") != "done":
            continue
        stats = job.get("stats") or {}
        files = job.get("files") or {}
        items.append({
            "id": job_id,
            "name": stats.get("video_name") or "",
            "finished": datetime.fromtimestamp(finished).isoformat(timespec="seconds"),
            **{key: stats.get(key) for key in SUMMARY_STATS},
            "files": sorted(files),
            "cover": f"/api/analiz/{job_id}/kapak" if {"tracking", "original"} & set(files) else None,
        })
    items.sort(key=lambda item: item["finished"], reverse=True)
    return items


def make_cover(video, target):
    """Videonun ~%30'undaki kareden küçük JPEG kapak; ilk istekte üretilip klasörde saklanır."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if count > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(count * .3))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        return False
    height, width = frame.shape[:2]
    frame = cv2.resize(frame, (320, max(1, round(height * 320 / width))), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return False
    partial = target.with_name(f"{target.stem}.{uuid4().hex}.tmp")
    partial.write_bytes(data.tobytes())
    os.replace(partial, target)
    return True


@app.get("/api/analiz/{job_id}/kapak")
def cover(job_id: UUID):
    job = status(job_id)
    folder = OUTPUTS / str(job_id)
    target = folder / COVER
    if job["state"] != "done":
        raise HTTPException(404, "Kapak bulunamadı.")
    if not target.is_file():
        sources = [folder / ARTIFACTS[key] for key in ("tracking", "original") if key in job.get("files", {})]
        if not any(source.is_file() and make_cover(source, target) for source in sources):
            raise HTTPException(404, "Kapak bulunamadı.")
    return FileResponse(target, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
