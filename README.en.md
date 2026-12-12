<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/en/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/en/banner-light.png">
  <img src="docs/images/en/banner-dark.png" alt="Taç Çizgisi: players in match footage mapped from the camera view onto a top-down pitch">
</picture>

<div align="center">

[Türkçe](README.md) &nbsp;·&nbsp; **English**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](#quick-start)
[![YOLOv8x](https://img.shields.io/badge/YOLOv8x-fine--tuned%20on%20SoccerNet-0B23A9?style=for-the-badge)](#player-model)
[![FastAPI](https://img.shields.io/badge/FastAPI-local%20app-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#quick-start)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#requirements)

**A local web app that turns broadcast football footage into tactical data.**<br>
It finds players, goalkeepers, referees and the ball, gives everyone a persistent number, separates the two teams<br>
and places them all on a 105×68 metre top-down pitch. Your videos never leave your computer.

[Features](#features) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Results](#how-well-does-it-work) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [FAQ](#faq)

</div>

<br>

> *Taç Çizgisi* is Turkish for "touchline". The app interface is in Turkish.

## From broadcast to tracking

Raw footage becomes detections first, then players with team colours and numbers.

<p align="center">
<img src="docs/images/en/broadcast-to-tracking.gif" width="860" alt="The same match frame in sequence: broadcast image, detections with class and confidence, tracking with team colours and numbers">
</p>

## Features

| Feature | What you get |
| --- | --- |
| **Tracking** | Broken tracks are joined so players keep their number: Team 1 → 1–11, Team 2 → 12–22, referees → 23–29 |
| **Team separation** | Automatic, based on how the shirts look; no labels or colour picking needed |
| **2D tactical pitch** | Players, the ball and the camera's field of view, in sync with the video |
| **Heatmaps** | Overall, per team or for a single player |
| **Player trail** | Animates the path of the selected number and measures the distance covered |
| **Calibration strip** | Shows which frames were verified against the pitch lines and which are estimates |

The video takes centre stage with the tactical pitch right beside it. Past analyses reopen from the archive with one click.

<p align="center">
<img src="docs/images/arayuz.png" width="900" alt="Taç Çizgisi interface: tracking video on the left, heatmap on the right, analysis mode selector on top">
</p>

<p align="center">
<img src="docs/images/en/tactical-pitch.gif" width="900" alt="Left: 2D positions of moving players with the camera's field of view. Right: the movement trail of number 10 being drawn">
</p>

<p align="center"><sub>The interface screenshot shows the app's built-in demo; the heatmap and the tactical pitch animation use sample data.</sub></p>

## How it works

Models predict frame by frame, and they make mistakes. That is why Taç Çizgisi reads the video **twice**: the first pass only
collects raw data, decisions about teams, identities and the ball are made after seeing the whole video, and the second pass draws the final result.

<p align="center">
<img src="docs/images/en/pipeline.png" width="900" alt="Pipeline. Pass 1: detection, pitch calibration, pitch filter, tracking and shirt crops. Refine: team split, role fixes, identity, ball path and 2D cleanup. Pass 2: videos, 2D positions and heatmaps">
</p>

Detailed architecture diagram (in Turkish): [docs/Mimari_Akis.excalidraw](docs/Mimari_Akis.excalidraw), opens with [excalidraw.com](https://excalidraw.com).

**How does the camera image line up with the pitch?** The NBJW model provides a first hint. The white lines in the image are then
extracted and the pitch model is fitted to them. A broadcast camera pans and zooms from a fixed spot, so later frames only need pan,
tilt, zoom and roll. Frames that cannot be verified against the lines are clearly marked in the interface.

**How are the teams separated?** SigLIP turns shirt crops into feature vectors, and UMAP with KMeans splits them into two clusters.
The decision is a vote over all of a player's crops, not a single frame. Players with no clear majority stay "unknown".

**Why isn't the ball confused with boots?** Instead of picking the most confident box in each frame, the app looks for a physically
possible path. Penalty spots and boots are rejected, and frames where the ball was missed are checked again with a zoomed-in crop.

<details>
<summary><b>Which file does what?</b></summary>
<br>

| File | Role |
| --- | --- |
| [`backend/analysis.py`](backend/analysis.py) | Runs the two passes, reads and writes videos |
| [`backend/detection.py`](backend/detection.py) | Player, goalkeeper, referee and ball detection with YOLOv8x |
| [`backend/nbjw_field.py`](backend/nbjw_field.py) | NBJW pitch model, initial homography hint |
| [`backend/line_calibration.py`](backend/line_calibration.py) | White line mask, line fitting, PTZ camera tracking |
| [`backend/field_mask.py`](backend/field_mask.py) | Drops the stands and everyone off the pitch |
| [`backend/tracking.py`](backend/tracking.py) | BoT-SORT with camera motion compensation |
| [`backend/teams.py`](backend/teams.py) | SigLIP → UMAP → KMeans team separation |
| [`backend/postprocess.py`](backend/postprocess.py) | Role fixes, track joining, the whole refine step |
| [`backend/identity.py`](backend/identity.py) | Fixes ID swaps, assigns numbers |
| [`backend/ball.py`](backend/ball.py) | Ball path and zoomed-in verification |
| [`backend/projection.py`](backend/projection.py) | 2D position cleanup, JSON and heatmaps |
| [`backend/server.py`](backend/server.py) | API, job queue and archive |
| [`frontend/index.html`](frontend/index.html) | The entire interface (single page, plain JavaScript) |

</details>

## How well does it work?

The same four match clips (20 seconds each: stands in view, similar shirt colours, white/yellow shirts, steep angle) were measured again
after every major change. Average of the four clips in balanced mode:

| Measure | Start | Now |
| --- | :-: | :-: |
| Off-pitch "players" per frame (stands, sidelines) | 2.49 | **0.01** |
| Identities per person (ideal: 1) | 2.65 | **1.09** |
| New identities per minute | 103 | **5** |
| Tracks that change class | 6.4% | **0%** |
| Frames where the ball is found | 70% | **99.7%** |
| Physically impossible ball jumps | 44% | **9%** |

> [!NOTE]
> These clips were not labelled by hand. The values are not absolute accuracy; they are indicators for before/after comparison on the
> same footage. Raw reports: [start](outputs/benchmarks/20261126_150756_baseline_balanced/report.json),
> [now](outputs/benchmarks/20261210_112235_kenar_balanced/report.json).

The improvement costs time: on an RTX 3070, one second of video takes 4.3 seconds to process on average, up from 2.7.

### Player model

YOLOv8x was first trained on the Roboflow football dataset, then fine-tuned on SoccerNet GSR matches.
mAP50 on hand-labelled Roboflow images, measured at 16:9:

| Split | v1 | v2 (fine-tuned) |
| --- | :-: | :-: |
| Validation | 0.808 | **0.863** |
| Test | 0.841 | **0.863** |

The match videos used to try out the app were never part of the training data. Training notebook:
[`colab/soccernet_player_v2.ipynb`](colab/soccernet_player_v2.ipynb).

## Quick start

> [!IMPORTANT]
> Model weights are too large for this repository. If you only want to see the interface, open `frontend/index.html` in your browser;
> the built-in demo works without any setup or models.

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/YusufOkr0/Football-Player-Tracking.git
   cd Football-Player-Tracking
   ```
2. **Add the model files:** see the [table](#files-not-in-the-repository) below.
3. **Start:** `baslat.bat` creates the virtual environment, installs the packages and starts the server.
   ```powershell
   .\baslat.bat
   ```
4. **Open** http://127.0.0.1:8000 and choose a video or drag it onto the page (MP4, WebM or MOV, up to 512 MB).

The first analysis downloads the SigLIP model, so it needs an internet connection and takes longer.

### Files not in the repository

| File | Purpose | Without it |
| --- | --- | --- |
| `models/player.pt` | Player, goalkeeper, referee and ball detection (v2) | Analysis does not start |
| `third_party/nbjw/weights/SV_kp` and `SV_lines` | Pitch calibration; download from the [NBJW release page](https://github.com/mguti97/No-Bells-Just-Whistles/releases/tag/v1.0.0) | No 2D pitch or heatmaps |
| `models/pitch.pt` | Older pitch model, optional | The default pipeline is unaffected |

`models/player.pt` has not been published; ask the project team for it. Old experiments (`archive/`), test videos and analysis
outputs are not included either.

### Requirements

Windows, Python 3.13 and preferably an NVIDIA GPU with CUDA (developed on an RTX 3070 8 GB). The GPU is picked automatically;
without one, analysis runs much more slowly on the CPU. If the badge in the top corner says "CPU", install PyTorch with CUDA:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Analysis modes

| Mode | Frame rate | Model input | Video width |
| --- | --- | --- | --- |
| **Fast** (*Hızlı*, default) | up to 15 fps | 960 px | up to 1280 px |
| **Balanced** (*Dengeli*) | up to 20 fps | 960 px | up to 1600 px |
| **Quality** (*Kaliteli*) | same as source | 1280 px | same as source |

<details>
<summary><b>Settings (environment variables)</b></summary>
<br>

| Variable | Default | What it does |
| --- | --- | --- |
| `MODEL_DEVICE` | `auto` | `cpu` forces the CPU |
| `PORT` | `8000` | Server port |
| `PLAYER_MODEL` | `models/player.pt` | Path to the player model |
| `SAHA_MODELI` | `nbjw` | `pitch` uses the older `pitch.pt` pitch model |
| `FIELD_MODEL` | `models/pitch.pt` | File used when `SAHA_MODELI=pitch` |
| `ANALYSIS_OUTPUTS` | `outputs/analyses` | Folder for analysis outputs |
| `FFMPEG` | automatic | Path to a different FFmpeg |

Example, valid only for the current terminal:

```powershell
$env:SAHA_MODELI = "pitch"; .\.venv\Scripts\python.exe app.py
```

</details>

<details>
<summary><b>Analysis outputs</b></summary>
<br>

Each analysis is saved to `outputs/analyses/<id>/`:

| File | Contents |
| --- | --- |
| `original.mp4` | Video converted to the frame rate and size of the selected mode |
| `annotated.mp4` | Detections with class and confidence |
| `tracked.mp4` | Team colours and numbers |
| `keypoints.mp4` | Pitch lines projected onto the footage, with calibration status |
| `pitch_positions.json` | Positions per frame: `[x, y, track_id, type, team_id]`, unknown team is `-1` |
| `heatmap.png`, `heatmap_team_0.png`, `heatmap_team_1.png` | Heatmaps |
| `video_statistics.json` | Duration, detection, calibration and identity statistics |

</details>

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools/requirements-dev.txt
```

| Command | What it does |
| --- | --- |
| `.\.venv\Scripts\python.exe -m unittest discover -s tools -p "test_*.py" -v` | Python tests (98 tests) |
| `node tools/test_frontend.cjs` | Interface test, no models needed |
| `.\.venv\Scripts\python.exe tools/smoke_analysis.py video.mp4 quality` | Short end-to-end run with the real models |
| `.\.venv\Scripts\python.exe tools/benchmark.py --label trial --mode balanced` | Measures the four fixed clips (requires the test videos) |
| `.\.venv\Scripts\python.exe tools/benchmark.py --compare old.json new.json` | Compares two benchmark reports |

<details>
<summary><b>Folder structure</b></summary>
<br>

```
├── app.py, baslat.bat      # entry point and one-click setup
├── backend/                # analysis pipeline and FastAPI server
├── frontend/index.html     # interface
├── third_party/nbjw/       # NBJW pitch model code (GPL-2.0)
├── training/, colab/       # player model training
├── datasets/               # Roboflow football dataset (v20)
├── tools/                  # tests, benchmark, end-to-end run
├── outputs/benchmarks/     # benchmark reports
└── docs/                   # README images and architecture diagram
```

</details>

## FAQ

<details>
<summary><b>Does it work on live matches?</b></summary>
<br>
No. Teams, identities and the ball path are decided after the whole video has been seen, and processing takes longer than the video itself.
</details>

<details>
<summary><b>Are the numbers real shirt numbers?</b></summary>
<br>
No, they are tracking numbers. The app does not read digits on shirts, and teams are simply called "Team 1" and "Team 2".
</details>

<details>
<summary><b>Can a player's number still change?</b></summary>
<br>
Yes. Swaps between players of different teams are corrected, but if two teammates overlap and switch places, their identical shirts can hide it.
A player who stays out of frame for a long time may also get a new number.
</details>

<details>
<summary><b>Is the distance a player's total for the match?</b></summary>
<br>
No. Only moments when the camera sees the player are counted; gaps are not estimated.
</details>

<details>
<summary><b>Is my video uploaded anywhere?</b></summary>
<br>
No. The server runs only on your own computer (<code>127.0.0.1</code>), and videos and outputs stay on your disk. Internet access is needed only for packages, fonts and the SigLIP model on first use.
</details>

## Contributors

<table>
  <tr>
    <td align="center"><a href="https://github.com/serhattrgt"><img src="https://github.com/serhattrgt.png?size=120" width="90" alt="Serhat Turgut"><br><b>Serhat Turgut</b></a><br><sub>@serhattrgt</sub></td>
    <td align="center"><a href="https://github.com/YusufOkr0"><img src="https://github.com/YusufOkr0.png?size=120" width="90" alt="Yusuf Okur"><br><b>Yusuf Okur</b></a><br><sub>@YusufOkr0</sub></td>
  </tr>
</table>

## Credits

- Pitch model: [No Bells Just Whistles](https://github.com/mguti97/No-Bells-Just-Whistles) (Gutiérrez-Pérez and Agudo, CVPR 2024). The code in `third_party/nbjw` is licensed under [GPL-2.0](third_party/nbjw/LICENSE).
- Training data: Roboflow "football-players-detection" v20 and [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate).
- Detection and tracking: [Ultralytics](https://github.com/ultralytics/ultralytics). Utilities: [supervision](https://github.com/roboflow/supervision).

## License

This project's own code is licensed under [MIT](LICENSE). The following parts are not covered by it and keep their own terms:

- `third_party/nbjw`: [GPL-2.0](third_party/nbjw/LICENSE).
- Ultralytics (downloaded during setup): AGPL-3.0 or a commercial license. If you distribute the app as a whole or offer it as a service, you need to meet those terms as well.
- Images in `datasets/` and the match footage in the READMEs and demo: rights remain with their owners.
