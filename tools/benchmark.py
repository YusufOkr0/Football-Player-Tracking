"""Faz 0 ölçüm aracı: sabit kliplerde analiz akışını çalıştırıp kararlılık metrikleri üretir.

Kullanım (proje kökünden):
    .venv\\Scripts\\python.exe tools/benchmark.py --label baseline
    .venv\\Scripts\\python.exe tools/benchmark.py --mode quality --only mac7_beyaz_sari
    .venv\\Scripts\\python.exe tools/benchmark.py --compare outputs/benchmarks/A/report.json outputs/benchmarks/B/report.json

Rapor: outputs/benchmarks/<zaman>_<etiket>_<mod>/report.json
Her klibin klasöründe tracked.mp4 / annotated.mp4 gözle kontrol için kalır.

Etiketli veri olmadan "doğruluk" ölçülemez; buradaki metrikler sorunların
VEKİL göstergeleridir (ör. saha dışı tespit oranı, ID parçalanması, sınıf titremesi).
Aynı kliplerde önce/sonra karşılaştırma için tasarlandı.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import ROOT  # noqa: E402

PITCH_METERS = np.asarray((105.0, 68.0))  # projection.py ile aynı ölçek
PITCH_MARGIN = 0.02  # normalize saha koordinatında tolerans (~2 m)
BALL_MAX_SPEED = 40.0  # m/sn; üstü fiziksel olarak sıçrama sayılır
MATRIX_JUMP_M = 5.0  # ardışık karede kalibrasyon farkı bundan büyükse zıplama
CLASS_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
PEOPLE = (1, 2, 3)
EXAMPLES = 10  # sorun başına raporlanan örnek kare sayısı


def project(matrix, points, width, height):
    """Görüntü pikselleri → normalize saha koordinatı (projection.py ile aynı dönüşüm)."""
    import cv2
    pixels = np.asarray(points, dtype=np.float32).reshape(-1, 2) / np.asarray((width, height), dtype=np.float32)
    return cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


def outside_pitch(xy, margin=PITCH_MARGIN):
    xy = np.asarray(xy).reshape(-1, 2)
    return ((xy < -margin) | (xy > 1 + margin)).any(axis=1)


def ball_on_feet(ball_box, people_boxes):
    """Top adayı bir kişinin ayak bölgesinde mi (kutunun alt %25'i, yatayda biraz geniş)?
    Krampon = top karışmasının vekil göstergesi. Gerçek top da ayakta olabilir; oran olarak yorumla."""
    if not len(people_boxes):
        return False
    cx, cy = (ball_box[0] + ball_box[2]) / 2, (ball_box[1] + ball_box[3]) / 2
    x1, y1, x2, y2 = np.asarray(people_boxes, dtype=float).T
    h, w = y2 - y1, x2 - x1
    inside = (cx >= x1 - .15 * w) & (cx <= x2 + .15 * w) & (cy >= y2 - .25 * h) & (cy <= y2 + .05 * h)
    return bool(inside.any())


def _ratio(part, whole):
    return round(float(part) / whole, 4) if whole else None


class Recorder:
    """analyze(observer=...) ile her kareyi alır, sonunda metrikleri hesaplar."""

    def __init__(self):
        self.index = 0
        self.size = None
        self.frames_people = []        # kare başına kişi sayısı
        self.class_counts = Counter()  # takip edilen kişi sınıfları
        self.raw_counts = Counter()    # modelin ham çıktısı (top dahil)
        self.tracks = defaultdict(list)  # id -> [(kare, sınıf, takım)]
        self.calibrated = 0
        self.people_projected = self.people_outside = 0
        self.outside_classes = Counter()  # saha dışındaki kişilerin sınıfı
        self.ball_frames = self.multi_ball_frames = self.ball_feet = 0
        self.ball_projected = self.ball_outside = 0
        self.ball_steps = []  # (kare, metre/kare) ardışık kalibre karelerde
        self.ball_pixel_steps = []  # (kare, metre/kare) piksel ölçeğiyle (oyuncu boyu ≈ 1.8 m)
        self.last_ball_pixel = None  # (kare, merkez, piksel/metre)
        self.matrix_steps = []  # ardışık kalibrasyonlar arası sapma (metre)
        self.last_matrix = None  # (kare, matris)
        self.last_ball = None  # (kare, saha_xy)
        self.examples = defaultdict(list)  # sorun -> [(skor, kare)]

    def _example(self, kind, score):
        self.examples[kind].append((float(score), self.index))

    def __call__(self, frame, detections, balls, tracked, matrix):
        height, width = frame.shape[:2]
        self.size = (width, height)
        for cls in np.asarray(detections.class_id):
            self.raw_counts[CLASS_NAMES.get(int(cls), str(cls))] += 1

        people_mask = np.isin(tracked.class_id, PEOPLE) if len(tracked) else np.zeros(0, bool)
        people = tracked[people_mask] if len(tracked) else tracked
        self.frames_people.append(len(people))
        teams = people.data.get("team_id") if len(people) else None
        for i in range(len(people)):
            cls = int(people.class_id[i])
            self.class_counts[CLASS_NAMES[cls]] += 1
            if people.tracker_id is not None:
                team = int(teams[i]) if teams is not None else -1
                self.tracks[int(people.tracker_id[i])].append((self.index, cls, team))

        if matrix is not None:
            self.calibrated += 1
            if self.last_matrix is not None and self.last_matrix[0] == self.index - 1:
                from backend.field_detection import deviation
                import cv2
                self.matrix_steps.append((self.index, deviation(cv2, self.last_matrix[1], matrix)))
            self.last_matrix = (self.index, matrix)
            if len(people):
                feet = np.column_stack(((people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]))
                out = outside_pitch(project(matrix, feet, width, height))
                self.people_projected += len(out)
                self.people_outside += int(out.sum())
                for cls in people.class_id[out]:
                    self.outside_classes[CLASS_NAMES[int(cls)]] += 1
                if out.any():
                    self._example("saha_disi_kisi", out.sum())

        if len(balls):
            self.ball_frames += 1
            if len(balls) > 1:
                self.multi_ball_frames += 1
                self._example("birden_fazla_top", len(balls))
            best = balls.xyxy[int(np.argmax(balls.confidence))] if balls.confidence is not None else balls.xyxy[0]
            if len(people):
                heights = people.xyxy[:, 3] - people.xyxy[:, 1]
                scale = float(np.median(heights)) / 1.8
                center = np.asarray(((best[0] + best[2]) / 2, (best[1] + best[3]) / 2))
                if self.last_ball_pixel is not None and self.last_ball_pixel[0] == self.index - 1:
                    self.ball_pixel_steps.append(
                        (self.index, float(np.linalg.norm(center - self.last_ball_pixel[1])) / scale))
                self.last_ball_pixel = (self.index, center)
            if ball_on_feet(best, people.xyxy if len(people) else []):
                self.ball_feet += 1
                self._example("top_ayakta", 1)
            if matrix is not None:
                center = ((best[0] + best[2]) / 2, best[3])
                xy = project(matrix, [center], width, height)[0]
                self.ball_projected += 1
                if outside_pitch(xy)[0]:
                    self.ball_outside += 1
                    self._example("saha_disi_top", 1)
                if self.last_ball is not None and self.last_ball[0] == self.index - 1:
                    step = float(np.linalg.norm((xy - self.last_ball[1]) * PITCH_METERS))
                    self.ball_steps.append((self.index, step))
                self.last_ball = (self.index, xy)
        self.index += 1

    # ---- sonuç -------------------------------------------------------------
    def summary(self, fps):
        frames = self.index
        minutes = frames / fps / 60 if fps else 0
        warmup = int(round(2 * fps))
        lengths, flips, transitions, mixed, team_flips, team_trans = [], 0, 0, 0, 0, 0
        late_starts = 0
        for track_id, rows in self.tracks.items():
            lengths.append(len(rows))
            if rows[0][0] >= warmup:
                late_starts += 1
            classes = [r[1] for r in rows]
            teams = [r[2] for r in rows]
            for a, b in zip(classes, classes[1:]):
                transitions += 1
                flips += a != b
            for a, b in zip(teams, teams[1:]):
                if a in (0, 1) and b in (0, 1):
                    team_trans += 1
                    team_flips += a != b
            if len(rows) >= fps:
                counts = Counter(classes)
                if len(counts) > 1 and 1 - counts.most_common(1)[0][1] / len(rows) > .1:
                    mixed += 1
        long_tracks = sum(1 for n in lengths if n >= fps)
        mean_people = float(np.mean(self.frames_people)) if self.frames_people else 0.0

        player_teams = Counter()
        for rows in self.tracks.values():
            for _, cls, team in rows:
                if cls == 2:
                    player_teams[team] += 1
        t0, t1, unknown = player_teams[0], player_teams[1], player_teams[-1]
        jump_limit = BALL_MAX_SPEED / fps if fps else np.inf
        jumps = [(i, s) for i, s in self.ball_steps if s > jump_limit]
        pixel_jumps = [(i, s) for i, s in self.ball_pixel_steps if s > jump_limit]
        matrix_jumps = [(i, s) for i, s in self.matrix_steps if s > MATRIX_JUMP_M]

        return {
            "kareler": frames,
            "fps": fps,
            "kalibre_orani": _ratio(self.calibrated, frames),
            # Ardışık iki kalibrasyon aynı görüntü noktasını >5 m farklı yere koyuyorsa zıplama.
            "kalibrasyon_sicrama_orani": _ratio(len(matrix_jumps), len(self.matrix_steps)),
            "tespit": {
                "kare_basina_kisi": round(mean_people, 2),
                "kare_basina_sinif": {k: round(v / frames, 2) for k, v in sorted(self.class_counts.items())} if frames else {},
                "ham_model_sinif_toplam": dict(sorted(self.raw_counts.items())),
                "saha_disi_kisi_orani": _ratio(self.people_outside, self.people_projected),
                "kare_basina_saha_disi_kisi": round(self.people_outside / max(1, self.calibrated), 2),
                # Çizgi hakemleri (referee) doğal olarak saha dışında; asıl sorun 'player'/'goalkeeper'.
                "kare_basina_saha_disi_oyuncu": round(
                    (self.outside_classes["player"] + self.outside_classes["goalkeeper"])
                    / max(1, self.calibrated), 2),
                "saha_disi_sinif_toplam": dict(sorted(self.outside_classes.items())),
            },
            "takip": {
                "benzersiz_id": len(self.tracks),
                "dakika_basina_yeni_id": round(late_starts / minutes, 1) if minutes else None,
                "parcalanma_indeksi": round(len(self.tracks) / mean_people, 2) if mean_people else None,
                "ortalama_iz_suresi_sn": round(float(np.mean(lengths)) / fps, 2) if lengths else None,
                "medyan_iz_suresi_sn": round(float(np.median(lengths)) / fps, 2) if lengths else None,
                "kisa_iz_orani_1sn_alti": _ratio(len(lengths) - long_tracks, len(lengths)),
            },
            "sinif_kararliligi": {
                "sinif_titreme_orani": _ratio(flips, transitions),
                "karisik_sinifli_iz_orani": _ratio(mixed, long_tracks),
            },
            "takim": {
                "denge_min_bolu_max": _ratio(min(t0, t1), max(t0, t1)),
                "takim0": t0, "takim1": t1,
                "bilinmeyen_orani": _ratio(unknown, t0 + t1 + unknown),
                "takim_degisim_orani": _ratio(team_flips, team_trans),
            },
            "top": {
                "gorunme_orani": _ratio(self.ball_frames, frames),
                "coklu_aday_orani": _ratio(self.multi_ball_frames, self.ball_frames),
                "ayak_bolgesinde_orani": _ratio(self.ball_feet, self.ball_frames),
                "saha_disi_orani": _ratio(self.ball_outside, self.ball_projected),
                # Saha koordinatında: kalibrasyon titremesini de içerir (baseline ile kıyas için).
                "fiziksel_olmayan_sicrama_orani": _ratio(len(jumps), len(self.ball_steps)),
                # Piksel ölçeğinde (oyuncu boyu): kalibrasyondan bağımsız, topun kendi tutarlılığı.
                "piksel_sicrama_orani": _ratio(len(pixel_jumps), len(self.ball_pixel_steps)),
            },
            "ornek_kareler": self._top_examples(jumps, matrix_jumps),
        }

    def _top_examples(self, jumps, matrix_jumps=()):
        result = {}
        if matrix_jumps:
            result["kalibrasyon_sicramasi"] = sorted(i for i, _ in sorted(matrix_jumps, key=lambda x: -x[1])[:EXAMPLES])
        for kind, items in self.examples.items():
            result[kind] = sorted({i for _, i in sorted(items, reverse=True)[:EXAMPLES]})
        if jumps:
            result["top_sicramasi"] = sorted(i for i, _ in sorted(jumps, key=lambda x: -x[1])[:EXAMPLES])
        flips = []
        for rows in self.tracks.values():
            for a, b in zip(rows, rows[1:]):
                if a[1] != b[1]:
                    flips.append(b[0])
        if flips:
            result["sinif_titremesi"] = sorted(set(flips))[:EXAMPLES]
        return result


# ---- 2B saha haritası -----------------------------------------------------------

def pitch_metrics(path):
    """pitch_positions.json → 2B harita göstergeleri (eski analiz klasörlerinde de çalışır).

    bos_kare_orani ↓: 2B'de hiç nokta olmayan kare. kare_basina_oyuncu ↑: 2B'deki oyuncu.
    hizli_adim_orani ↓: aynı ID'nin ardışık iki karede >10 m/sn (insan için imkânsız) gitmesi.
    """
    path = Path(path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    fps, frames = data["fps"], data["frames"]
    empty = players = steps = fast = 0
    previous = {}
    for row in frames:
        current = {}
        for x, y, tid, role, _ in (row or []):
            if role == "player" and tid is not None:
                current[tid] = np.asarray((x, y))
        if not current:
            empty += 1
        players += len(current)
        for tid, xy in current.items():
            if tid in previous:
                steps += 1
                fast += np.linalg.norm((xy - previous[tid]) * PITCH_METERS) * fps > 10
        previous = current
    return {"bos_kare_orani": _ratio(empty, len(frames)),
            "kare_basina_oyuncu": round(players / max(1, len(frames)), 2),
            "hizli_adim_orani": _ratio(fast, steps)}


# ---- çalıştırma --------------------------------------------------------------

def cut_clip(video, start, duration, target):
    from backend.analysis import ffmpeg_path
    command = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
               "-ss", str(start), "-i", str(video), "-t", str(duration),
               "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               str(target)]
    subprocess.run(command, check=True, capture_output=True)


def run_clip(clip, mode, folder):
    from backend.analysis import analyze
    video = (ROOT / clip["video"]).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    folder.mkdir(parents=True, exist_ok=True)
    recorder = Recorder()
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "clip.mp4"
        cut_clip(video, clip.get("start", 0), clip.get("duration", 20), source)
        started = time.perf_counter()
        stats = analyze(source, folder, clip["name"], lambda m: print("   ", m, flush=True),
                        mode=mode, observer=recorder)
        elapsed = time.perf_counter() - started
    result = recorder.summary(stats["fps"])
    result["sure_sn"] = round(elapsed, 1)
    result["video_saniyesi_basina_sn"] = round(elapsed / max(1e-6, stats["duration_seconds"]), 2)
    result["cihaz"] = stats["device"]
    result["saha2b"] = pitch_metrics(folder / "pitch_positions.json")
    result["kimlik"] = {key: stats.get(key) for key in (
        "player_ids", "id_swaps_fixed", "team_switch_splits", "off_pitch_tracks", "ball_spot_frames",
        "ball_zoom_frames", "ball_cleat_rejects")}
    return result


HEADLINE = [
    # (bölüm, anahtar, iyi yön: -1 düşük iyi, +1 yüksek iyi, 0 yorum gerekir)
    ("tespit", "kare_basina_saha_disi_kisi", -1),
    ("tespit", "kare_basina_saha_disi_oyuncu", -1),
    ("tespit", "kare_basina_sinif.referee", 0),
    ("tespit", "saha_disi_kisi_orani", -1),
    ("takip", "parcalanma_indeksi", -1),
    ("takip", "dakika_basina_yeni_id", -1),
    ("takip", "ortalama_iz_suresi_sn", +1),
    ("sinif_kararliligi", "sinif_titreme_orani", -1),
    ("sinif_kararliligi", "karisik_sinifli_iz_orani", -1),
    ("takim", "denge_min_bolu_max", +1),
    ("takim", "takim_degisim_orani", -1),
    ("top", "gorunme_orani", +1),
    ("top", "ayak_bolgesinde_orani", -1),
    ("top", "saha_disi_orani", -1),
    ("top", "fiziksel_olmayan_sicrama_orani", -1),
    ("top", "piksel_sicrama_orani", -1),
    (None, "kalibrasyon_sicrama_orani", -1),
    (None, "kalibre_orani", +1),
    ("saha2b", "bos_kare_orani", -1),
    ("saha2b", "kare_basina_oyuncu", +1),
    ("saha2b", "hizli_adim_orani", -1),
    (None, "video_saniyesi_basina_sn", -1),
]


def lookup(clip, section, key):
    """'bolum' + 'a.b' biçimindeki iç içe anahtarı oku; yoksa None."""
    value = clip.get(section) if section else clip
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def average(clips):
    out = {}
    for section, key, _ in HEADLINE:
        values = [lookup(c, section, key) for c in clips.values()]
        values = [v for v in values if v is not None]
        out[f"{section}.{key}" if section else key] = round(float(np.mean(values)), 4) if values else None
    return out


def print_table(report):
    names = list(report["klipler"])
    print("\n" + "metrik".ljust(46) + "".join(n[:14].rjust(15) for n in names) + "ORTALAMA".rjust(12))
    for section, key, _ in HEADLINE:
        label = f"{section}.{key}" if section else key
        row = [lookup(report["klipler"][n], section, key) for n in names]
        cells = "".join(("-" if v is None else f"{v}").rjust(15) for v in row)
        print(label.ljust(46) + cells + f"{report['ortalama'][label]}".rjust(12))


def compare(old_path, new_path):
    old = json.loads(Path(old_path).read_text(encoding="utf-8"))
    new = json.loads(Path(new_path).read_text(encoding="utf-8"))
    print(f"ESKİ: {old.get('etiket')} ({old.get('mod')})  →  YENİ: {new.get('etiket')} ({new.get('mod')})\n")
    print("metrik".ljust(46) + "eski".rjust(10) + "yeni".rjust(10) + "  sonuç")
    for section, key, direction in HEADLINE:
        label = f"{section}.{key}" if section else key
        a, b = old["ortalama"].get(label), new["ortalama"].get(label)
        if a is None or b is None:
            verdict = ""
        elif abs(b - a) <= max(1e-9, abs(a) * .02):
            verdict = "= aynı"
        elif direction == 0:
            verdict = "~ değişti (yorumla)"
        else:
            verdict = "✓ iyileşti" if (b - a) * direction > 0 else "✗ kötüleşti"
        print(label.ljust(46) + str(a).rjust(10) + str(b).rjust(10) + "  " + verdict)


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Windows konsolu (cp1254) "→", "✓" yazamıyor
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Faz 0 kararlılık ölçümü")
    parser.add_argument("--clips", default=str(ROOT / "tools" / "benchmark_clips.json"))
    parser.add_argument("--mode", default="balanced", choices=("fast", "balanced", "quality"))
    parser.add_argument("--label", default="olcum")
    parser.add_argument("--only", nargs="*", help="sadece bu klip adları")
    parser.add_argument("--compare", nargs=2, metavar=("ESKI", "YENI"))
    parser.add_argument("--pitch2d", nargs="+", metavar="KLASOR",
                        help="eski analiz klasörlerinin 2B göstergelerini yazdır (yeniden çalıştırmadan)")
    args = parser.parse_args()
    if args.pitch2d:
        for folder in args.pitch2d:
            print(Path(folder).name, pitch_metrics(Path(folder) / "pitch_positions.json"))
        return
    if args.compare:
        compare(*args.compare)
        return

    clips = json.loads(Path(args.clips).read_text(encoding="utf-8"))["clips"]
    if args.only:
        clips = [c for c in clips if c["name"] in args.only]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "outputs" / "benchmarks" / f"{stamp}_{args.label}_{args.mode}"
    report = {"etiket": args.label, "mod": args.mode, "tarih": stamp, "klipler": {}}
    for clip in clips:
        print(f"== {clip['name']} ({clip['video']} {clip.get('start', 0)}+{clip.get('duration', 20)} sn)", flush=True)
        report["klipler"][clip["name"]] = run_clip(clip, args.mode, out_dir / clip["name"])
    report["ortalama"] = average(report["klipler"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(report)
    print(f"\nRapor: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
