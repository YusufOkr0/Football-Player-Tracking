from contextlib import ExitStack
from time import perf_counter
import math
import os
import shutil
import subprocess

import numpy as np

from .projection import PitchTimeline, pitch_positions, view_polygon
from .config import FIELD_MODELS, field_model_choice, field_model_path, model_path, PROFILES, runtime_device
from .detection import load_player_model, precision_options, predict_players, split_detections
from .tracking import PlayerTracker
from .teams import CropCollector, TeamClassifier, ensure_team_dependencies
from .field_detection import FieldCalibration, annotate_field, load_pitch_model
from .line_calibration import LineCalibration
from . import nbjw_field
from .field_mask import BALL_MARGIN_M, feet, grass_mask, inside_pitch, keep_on_pitch, plausible_matrix, to_pitch
from .postprocess import refine
from .ball import window_at

DETECT_CONF = .1  # düşük: BoT-SORT ikinci eşleşme turu için
SHOW_CONF = .3  # "Tespit" videosunda gösterilen en düşük güven

COLORS = {0: (0, 215, 255), 1: (255, 191, 0), 2: (147, 20, 255), 3: (0, 215, 255)}


class AnalizHatasi(Exception):
    pass


def ffmpeg_path():
    configured = os.getenv("FFMPEG")
    if configured:
        return shutil.which(configured)
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def ensure_ready():
    if not model_path().is_file():
        raise AnalizHatasi(f"Oyuncu modeli bulunamadı: {model_path()}. PLAYER_MODEL değişkenini ayarla.")
    if not ffmpeg_path():
        raise AnalizHatasi("FFmpeg bulunamadı. FFmpeg'i PATH'e ekle veya FFMPEG değişkenini ayarla.")
    choice = field_model_choice()
    if choice not in FIELD_MODELS:
        raise AnalizHatasi(f"SAHA_MODELI '{choice}' tanınmadı; 'nbjw' ya da 'pitch' olmalı.")
    if choice == "pitch" and not field_model_path().is_file():
        raise AnalizHatasi(f"Saha modeli bulunamadı: {field_model_path()}. FIELD_MODEL değişkenini ayarla.")
    ensure_team_dependencies()


def transcode(source, target, preserve_audio=False, fps=None, max_width=None):
    audio = ["-map", "0:a:0?", "-c:a", "aac"] if preserve_audio else ["-an"]
    filters = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    if fps is not None:
        filters += f",fps={min(fps, 120):.6f}"
    if max_width is not None:
        filters = f"scale=w='min(iw,{max_width})':h=-2," + filters
    command = [
        ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-map", "0:v:0", *audio, "-vf", filters,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(target),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        raise AnalizHatasi("Video H.264 biçimine dönüştürülemedi. Video dosyasını ve FFmpeg kurulumunu kontrol et.") from exc


def label(cv2, image, text, anchor, color, scale):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(0, min(image.shape[1] - width - 8, anchor[0]))
    y = max(height + 8, min(image.shape[0] - baseline - 4, anchor[1]))
    cv2.rectangle(image, (x, y - height - 6), (x + width + 8, y + baseline + 3), color, -1)
    cv2.putText(image, text, (x + 4, y - 2), font, scale, (18, 23, 29), 1, cv2.LINE_AA)


def annotate(cv2, frame, detections, style="tracking"):
    output = frame.copy()
    scale = max(.35, frame.shape[1] / 1920 * .55)
    for index, (xyxy, class_id) in enumerate(zip(detections.xyxy, detections.class_id)):
        x1, y1, x2, y2 = map(int, xyxy)
        cls = int(class_id)
        color = COLORS.get(cls, (235, 230, 230))
        if style == "detection":
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            name = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}.get(cls, "object")
            confidence = float(detections.confidence[index]) if detections.confidence is not None else None
            text = f"{name} {confidence:.2f}" if confidence is not None else name
            label(cv2, output, text, (x1, y1 - 5), color, scale)
            continue
        team_ids = detections.data.get("team_id")
        if cls in (1, 2) and team_ids is not None:
            color = {0: (244, 225, 120), 1: (156, 107, 251)}.get(int(team_ids[index]), (180, 180, 180))
        center = (x1 + x2) // 2
        if cls == 0:
            triangle = [(center, y1 - 2), (center - 8, y1 - 13), (center + 8, y1 - 13)]
            for start, end in zip(triangle, triangle[1:] + triangle[:1]):
                cv2.line(output, start, end, color, 2, cv2.LINE_AA)
            continue
        cv2.ellipse(output, (center, y2), (max(5, (x2-x1)//2), 7),
                    0, 0, 360, color, 2, cv2.LINE_AA)
        if detections.tracker_id is not None:
            label(cv2, output, f"#{int(detections.tracker_id[index])}",
                  (center - 12, y2 + 16), color, scale)
    return output


def hide_ball_marks(records, marks):
    """Penaltı/orta nokta işareti olduğu anlaşılan top adaylarını gösterilen tespitlerden çıkar.
    record["shown"] = (kişiler + gösterilen toplar); toplar sonda ve ball_conf/ball_keep sırasıyla."""
    for record, mark in zip(records, marks):
        if not mark.any():
            continue
        xyxy, conf, cls = record["shown"]
        shown_balls = np.flatnonzero((record["ball_conf"] >= SHOW_CONF) & record["ball_keep"])
        if not len(shown_balls):
            continue
        people = len(conf) - len(shown_balls)
        keep = np.ones(len(conf), dtype=bool)
        keep[people:] = ~mark[shown_balls]
        record["shown"] = (xyxy[keep], conf[keep], cls[keep])


def _subset(detections, mask):
    return detections[np.asarray(mask, dtype=bool)]


def zoom_ball_candidates(cv2, video, records, model, options, windows, size):
    """Yakın çekim (ball.zoom_centers): pencere kırpılıp yalnız top sınıfıyla yeniden algılanır.
    Video sırayla okunur (yalnız istenen kareler çözülür). Saha dışı (+3 m) bayrağı 1. geçişteki
    gibi o karenin kalibrasyonuyla verilir. Hiçbir şey bulunmayan kare de boş dizilerle döner
    (doğrulama için "yakın çekimde top yok" bilgisi). Dönüş: {kare: (pencere, kutular, güven,
    saha içi, saha konumu)}."""
    found = {}
    capture = cv2.VideoCapture(str(video))
    try:
        index = -1
        for target in sorted(windows):
            ok = True
            while ok and index < target:
                ok = capture.grab()
                index += 1
            if not ok:
                break
            ok, frame = capture.retrieve()
            if not ok:
                break
            x0, y0, x1, y1 = window = windows[target]
            boxes = model.predict(frame[y0:y1, x0:x1], **options)[0].boxes
            if boxes is None or not len(boxes):
                found[target] = (window, np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, bool), None)
                continue
            xyxy = boxes.xyxy.cpu().numpy().reshape(-1, 4) + np.asarray((x0, y0, x0, y0), dtype=np.float32)
            conf = boxes.conf.cpu().numpy()
            matrix = records[target]["matrix"]
            if matrix is not None:
                pitch = to_pitch(cv2, matrix, feet(xyxy), *size)
                keep = inside_pitch(pitch, BALL_MARGIN_M)
            else:
                pitch, keep = None, np.ones(len(xyxy), dtype=bool)
            found[target] = (window, xyxy.astype(np.float32), conf.astype(np.float32), keep, pitch)
    finally:
        capture.release()
    return found


def analyze(source, folder, original_name, progress, mode="fast", observer=None):
    """Analiz orkestrasyonu (iki geçiş).

    1. geçiş: algılama → saha kalibrasyonu → saha filtresi → takip; kare kayıtları ve
       takım kırpıntıları toplanır.
    Ara adım: sınıf oylaması, takım ayrımı, iz birleştirme, kaleci takımı, top yörüngesi.
    2. geçiş: videolar, 2B zaman çizelgesi ve ısı haritaları kesinleşmiş veriyle çizilir.

    observer: isteğe bağlı; 2. geçişte her karede observer(frame=..., detections=...,
    balls=..., tracked=..., matrix=...) çağrılır. Sadece ölçüm içindir (tools/benchmark.py).
    """
    import cv2
    import supervision as sv
    started = perf_counter()
    profile = PROFILES[mode]
    device = runtime_device()
    ensure_ready()
    probe = cv2.VideoCapture(str(source))
    try:
        source_fps = probe.get(cv2.CAP_PROP_FPS)
        if not probe.isOpened() or not math.isfinite(source_fps) or source_fps <= 0:
            raise AnalizHatasi("Video veya kare hızı okunamadı.")
    finally:
        probe.release()
    progress("Video analiz için hazırlanıyor…")
    original = folder / "original.mp4"
    fps_limit = min(source_fps, profile["fps"]) if profile["fps"] else source_fps
    transcode(source, original, preserve_audio=True, fps=fps_limit, max_width=profile["width"])

    # ---- 1. geçiş ---------------------------------------------------------------
    capture = cv2.VideoCapture(str(original))
    records = []
    try:
        if not capture.isOpened():
            raise AnalizHatasi("Video okunamadı. Farklı bir MP4 dosyası dene.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise AnalizHatasi("Video kareleri veya kare hızı okunamadı.")
        height, width = frame.shape[:2]
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        expected = int(frame_count) if math.isfinite(frame_count) and frame_count > 0 else 0
        progress("Oyuncu modeli yükleniyor…")
        model = load_player_model(str(model_path()))
        tracker = PlayerTracker(fps)
        collector = CropCollector(fps)
        options = {"imgsz": profile["imgsz"], "conf": DETECT_CONF, "iou": 0.5,
                   "verbose": False, "device": device, **precision_options(device)}
        # Saha: ipucu modeli → beyaz çizgilerle doğrulama → PTZ kamera takibi. İpucu varsayılan olarak
        # NBJW (SoccerNet); SAHA_MODELI=pitch ile kendi eğitilen pitch.pt (3.10'da varsayılandan çıktı:
        # noktalarının çoğu gerçek çizgide değildi; karşılaştırma için seçilebilir).
        lines = strong_hint = pitch_model = pitch_calibration = None
        field_choice = field_model_choice()
        if field_choice == "pitch":
            progress("Saha kalibrasyon modeli (pitch.pt) yükleniyor…")
            pitch_model = load_pitch_model(str(field_model_path()))
            pitch_calibration = FieldCalibration(cv2, fps)
            lines = LineCalibration(cv2, fps)
        else:
            progress("Saha kalibrasyon modeli (SoccerNet) yükleniyor…")
            nbjw = nbjw_field.estimator(device)
            if nbjw is not None:
                lines = LineCalibration(cv2, fps)
                strong_hint = lambda image: nbjw.homography(cv2, image)
        progress(f"{profile['label']} · {'CPU' if device == 'cpu' else 'GPU'} · {fps:.1f} kare/sn · {profile['imgsz']} px")
        while ok:
            index = len(records)
            detections = predict_players(model, frame, options)  # 1: algılama
            balls, people = split_detections(detections)
            matrix = None
            status = "missing"
            if lines is not None:  # 4: saha (takipten önce; filtre için gerekli)
                model_matrix = None
                if pitch_calibration is not None:
                    model_matrix = pitch_calibration.update(pitch_model, frame, options)[0]
                matrix, status = lines.update(frame, model_matrix, strong_hint)
            grass = grass_mask(cv2, frame)
            if matrix is not None and not plausible_matrix(
                    cv2, frame, people.xyxy[people.confidence >= SHOW_CONF], matrix, grass):
                lines.reject()  # çürük homografi: çim maskesine düş, 2B'ye yazma
                if pitch_calibration is not None:
                    pitch_calibration.invalidate()  # optik akış çürük noktalardan devam etmesin
                matrix, status = None, "missing"
            people = _subset(people, keep_on_pitch(cv2, frame, people.xyxy, matrix, grass=grass,
                                                   verified=status in ("ptz", "lines")))
            tracked = tracker.update(people, frame)  # 2: ID atama (kamera hareketi telafili)
            collector.offer(frame, index, tracked)  # 3: takım örnekleri
            ball_pitch = None
            if matrix is not None and len(balls):
                ball_pitch = to_pitch(cv2, matrix, feet(balls.xyxy), width, height)
                ball_keep = inside_pitch(ball_pitch, BALL_MARGIN_M)
            else:
                ball_keep = np.ones(len(balls), dtype=bool)
            shown = people[people.confidence >= SHOW_CONF]
            shown_balls = balls[(balls.confidence >= SHOW_CONF) & ball_keep]
            records.append({
                "xyxy": tracked.xyxy.astype(np.float32).reshape(-1, 4),
                "conf": tracked.confidence.astype(np.float32),
                "cls": tracked.class_id.astype(int), "tid": tracked.tracker_id.astype(int),
                "pitch": None if matrix is None else to_pitch(cv2, matrix, feet(tracked.xyxy), width, height),
                "matrix": matrix,
                "balls": balls.xyxy.astype(np.float32).reshape(-1, 4),
                "ball_conf": balls.confidence.astype(np.float32), "ball_keep": ball_keep,
                "ball_pitch": ball_pitch,
                "shown": (np.concatenate([shown.xyxy.reshape(-1, 4), shown_balls.xyxy.reshape(-1, 4)]).astype(np.float32),
                          np.concatenate([shown.confidence, shown_balls.confidence]).astype(np.float32),
                          np.concatenate([shown.class_id, shown_balls.class_id]).astype(int)),
                "calibration": status,  # ptz | lines | model | missing (sonra filled)
            })
            if len(records) % 10 == 0:
                suffix = f" / {expected}" if expected >= len(records) else ""
                percentage = f" · %{min(100, round(len(records) / expected * 100))}" if expected else ""
                progress(f"1/2 Analiz: {len(records)}{suffix} kare{percentage} · {perf_counter() - started:.0f} sn")
            ok, frame = capture.read()
    finally:
        capture.release()

    # ---- ara adım 0: doğrulanmamış kısa boşlukları iki uçtaki kamera açısından doldur ----
    if lines is not None:
        for index, matrix in lines.gap_matrices().items():
            record = records[index]
            record["matrix"] = matrix
            record["pitch"] = to_pitch(cv2, matrix, feet(record["xyxy"]), width, height)
            record["ball_pitch"] = to_pitch(cv2, matrix, feet(record["balls"]), width, height)
            record["calibration"] = "filled"

    if os.getenv("ANALYSIS_DUMP"):  # geliştirme: ara adımları GPU'suz denemek için
        import pickle
        with open(folder / "records.pkl", "wb") as stream:
            pickle.dump({"records": records, "crops": dict(collector.crops), "crop_frames": dict(collector.frames),
                         "fps": fps, "size": (width, height)}, stream)

    # ---- ara adım: video boyunca bilgiyle düzeltmeler (postprocess.refine) --------
    classifier = TeamClassifier(device=device)
    ball_options = {**options, "classes": [0]}

    def ball_zoom(centers):  # top kaçan / kuşkulu karelerde yakın çekim (ball.zoom_centers)
        windows = {index: window for index, center in centers.items()
                   if (window := window_at(center, (width, height))) is not None}
        return zoom_ball_candidates(cv2, original, records, model, ball_options, windows, (width, height)) if windows else {}

    try:
        refined = refine(records, collector.crops, fps, classifier, progress, collector.frames, ball_zoom)
    finally:
        classifier.close()
    final_team, ball_boxes = refined["team"], refined["ball"]
    hide_ball_marks(records, refined["ball_marks"])  # "Tespit" videosunda da işaret top görünmesin
    # 2B konumlar iz bazında temizlenir/yumuşatılır (tüm video bilindiği için offline).
    player_xy, ball_xy = pitch_positions(records, ball_boxes, fps, (width, height))

    # ---- 2. geçiş: çizim ----------------------------------------------------------
    capture = cv2.VideoCapture(str(original))
    writers = []
    timeline = None
    tactical_message = "2B saha için third_party/nbjw/weights (SV_kp, SV_lines) gerekli."
    raw_detection = folder / "_detections.mp4"
    raw_tracking = folder / "_tracking.mp4"
    raw_keypoints = folder / "_keypoints.mp4"
    raw_paths = [raw_detection, raw_tracking]
    team_counts = {"0": 0, "1": 0, "unknown": 0}
    total_detections = frames = 0
    try:
        with ExitStack() as resources:
            if lines is not None:
                timeline = resources.enter_context(PitchTimeline(cv2, folder / "pitch_positions.json", fps))
                tactical_message = "Bu videoda saha çizgileri güvenilir biçimde eşleştirilemedi."
                raw_paths.append(raw_keypoints)
            for path in raw_paths:
                writers.append(cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)))
            if not all(writer.isOpened() for writer in writers):
                raise AnalizHatasi("Video çıktısı yazılamadı.")
            for index, record in enumerate(records):
                ok, frame = capture.read()
                if not ok:
                    break
                tracked = sv.Detections(xyxy=record["xyxy"], confidence=record["conf"],
                                        class_id=record["cls"], tracker_id=record["tid"])
                tracked.data["team_id"] = np.asarray(
                    [final_team.get(int(t), -1) if c in (1, 2) else -1
                     for t, c in zip(record["tid"], record["cls"])], dtype=int)
                box = ball_boxes[index]
                balls = (sv.Detections(xyxy=np.asarray([box], dtype=np.float32),
                                       confidence=np.ones(1, dtype=np.float32), class_id=np.zeros(1, dtype=int))
                         if box is not None else sv.Detections.empty())
                xyxy, conf, cls = record["shown"]
                detections = sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)
                for cls_, team in zip(tracked.class_id, tracked.data["team_id"]):
                    if cls_ in (1, 2):
                        team_counts[str(int(team)) if team in (0, 1) else "unknown"] += 1
                writers[0].write(annotate(cv2, frame, detections, style="detection"))
                writers[1].write(annotate(cv2, annotate(cv2, frame, tracked), balls))
                if timeline is not None:
                    status = record["calibration"]
                    writers[2].write(annotate_field(cv2, frame, record["matrix"], status))
                    # Görüş alanı: True = çizgiyle doğrulandı, "filled" = iki uçtan dolduruldu, False = tahmini.
                    view = (True if status in ("ptz", "lines") else "filled" if status == "filled" else False,
                            view_polygon(cv2, record["matrix"]))
                    timeline.add(tracked, player_xy[index], ball_xy[index], view)  # 5: 2D
                if observer is not None:
                    observer(frame=frame, detections=detections, balls=balls,
                             tracked=tracked, matrix=record["matrix"])
                frames += 1
                total_detections += len(detections)
                if frames % 20 == 0:
                    progress(f"2/2 Çizim: {frames} / {len(records)} kare · {perf_counter() - started:.0f} sn")
    finally:
        capture.release()
        for writer in writers:
            writer.release()

    progress("Videolar tarayıcı için hazırlanıyor…")
    transcode(raw_detection, folder / "annotated.mp4")
    transcode(raw_tracking, folder / "tracked.mp4")
    if timeline is not None:
        transcode(raw_keypoints, folder / "keypoints.mp4")
    for path in raw_paths:
        path.unlink()
    return {
        "video_name": original_name,
        "duration_seconds": frames / fps,
        "width": width,
        "height": height,
        "processed_frames": frames,
        "total_detections": total_detections,
        "tactical_message": tactical_message if timeline is None or not timeline.calibrated_frames else "",
        "calibrated_frames": timeline.calibrated_frames if timeline else 0,
        # Kalibrasyonu beyaz saha çizgileriyle doğrulanan kareler (geri kalanı model tahmini).
        "verified_frames": sum(1 for record in records if record["calibration"] in ("ptz", "lines")),
        # İki yanındaki doğrulanmış karelerden (≤2 sn boşluk) kamera açısı ara değerlenen kareler.
        "filled_frames": sum(1 for record in records if record["calibration"] == "filled"),
        "field_model": field_choice,  # saha ipucu modeli: nbjw | pitch
        "mode": mode,
        "device": device,
        "fps": fps,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "teams_enabled": True,
        "team_detections": team_counts,
        "player_ids": refined["ids"],
        "id_swaps_fixed": refined["swaps"],
        "team_switch_splits": refined["splits"],
        "off_pitch_tracks": refined["off_pitch"],
        "ball_spot_frames": sum(1 for mark in refined["ball_marks"] if mark.any()),
        "ball_zoom_frames": refined["ball_zoom_frames"],  # top yalnız yakın çekimle bulunan kare
        "ball_cleat_rejects": refined["ball_cleat_rejects"],  # yakın çekimde doğrulanmayan ayak adayı
    }
