# motorcycle-helmet-detection

A computer vision project for detecting motorcycles, helmets, and suspected no-helmet cases in traffic footage. It preserves the **YOLO11** + **ByteTrack** architecture while adding lightweight corner-style overlays, rider-to-vehicle-to-plate association with ambiguity guarding, optional Automatic Number Plate Recognition (ANPR), automatic CUDA/MPS/CPU hardware selection, and a local human-review violation report workflow.

> **Prototype & Responsible-Use Notice:** This repository is a research and engineering prototype for human-in-the-loop review only. It does **not** issue citations, contact vehicle owners, query registration-owner databases, or submit records to government enforcement systems.

## What's New

- **Lightweight Detection Overlays (`src/tracking/overlay.py`)**:
  - 1-pixel minimal corner-style bounding boxes instead of thick full-frame rectangles.
  - Configurable overlay opacity (`0.55` default) using tight ROI-clustered alpha blending to avoid unnecessary full-frame copies.
  - High-clarity palette: light red for `NoHelmet`, light green for `Helmet`, and neutral light tones for `BikeWithRider`, `Motorcycle`, `Rider`, and `LicensePlate`.
  - No solid label background rectangles; compact tracking IDs and confidence scores with collision-aware label placement to reduce overlaps.
- **Rider, Motorcycle & Plate Association (`src/tracking/association.py`)**:
  - Associates motorcycles (`BikeWithRider` / `Motorcycle`), optional separate `Rider` detections, `Helmet` / `NoHelmet` predictions, and detected plates.
  - Detects overlapping motorcycles, missing tracking IDs, and conflicting head predictions, marking uncertain matches as `AMBIGUOUS` rather than generating false violations.
- **Optional ANPR Pipeline (`src/anpr/`)**:
  - Uses a **separate** configurable YOLO license-plate detection model (`--plate-model`), OpenCV plate cropping/preprocessing, EasyOCR text extraction, alphanumeric normalization, and multi-frame verification (`>= 3` consecutive matching sampled observations per tracked motorcycle).
  - Suppresses duplicate review events for the same ByteTrack vehicle ID.
- **Local Human-Review CSV Report (`src/reporting/violation_report.py`)**:
  - Exports suspected cases to CSV with default status `PENDING_HUMAN_REVIEW` and saves the corresponding verification frame image locally.
- **Cross-Platform Hardware Selection (`src/utils/device.py`)**:
  - Automatically selects `CUDA -> Apple MPS -> CPU` across training, evaluation, image prediction, and video tracking.

## Tech Stack

- Python 3.11+ / 3.12
- Ultralytics YOLO11 + ByteTrack
- PyTorch (NVIDIA CUDA, Apple MPS, or CPU)
- OpenCV
- EasyOCR
- pytest

## Project Structure

```text
motorcycle-helmet-detection/
├── docs/
│   └── images/
│       └── overlay_before_after.png
├── scripts/
│   └── benchmark_synthetic.py
├── src/
│   ├── anpr/
│   │   ├── ocr.py
│   │   ├── pipeline.py
│   │   └── preprocess.py
│   ├── detection/
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   └── train.py
│   ├── reporting/
│   │   └── violation_report.py
│   ├── tracking/
│   │   ├── association.py
│   │   ├── overlay.py
│   │   └── track_video.py
│   └── utils/
│       └── device.py
├── tests/
│   ├── test_anpr.py
│   ├── test_association.py
│   ├── test_device.py
│   ├── test_overlay.py
│   └── test_pipeline_and_report.py
├── requirements.txt
└── README.md
```

Generated artifacts such as trained weights, input videos, output videos, and CSV reports live under `outputs/` and `videos/input/` (excluded from Git via `.gitignore`).

## Setup & Installation

### 1. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install PyTorch for your hardware

- **NVIDIA CUDA GPU (e.g., Windows 11 + RTX 50-series / CUDA 12.8+):**

  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```

- **Apple Silicon (MPS) or CPU:** install standard PyTorch via `pip install torch torchvision` or `requirements.txt`.

### 3. Install project dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Required Model Weights

This repository does **not** bundle trained helmet or license-plate weights.

1. **Helmet detection weights (`--model`)**:
   - Trained YOLO11 model with classes `{0: BikeWithRider, 1: NoHelmet, 2: Helmet}` (default path: `outputs/helmet_detection-6/weights/best.pt`), produced via `src/detection/train.py` on the [EdgeVision Motorcycle Helmet dataset](https://data.mendeley.com/datasets/j82bnw7gsr/1).
2. **License-plate detection weights (`--plate-model`, optional for `--anpr`)**:
   - The helmet detection model cannot detect license plates. When enabling `--anpr`, you must supply a separately trained and appropriately licensed YOLO license-plate detection `.pt` file (for example, `models/license_plate_detector.pt`).

## Usage & Example Commands

### Video tracking with lightweight overlays (ANPR off)

```bash
python src/tracking/track_video.py \
  --model outputs/helmet_detection-6/weights/best.pt \
  --video videos/input/traffic.mp4 \
  --output outputs/tracking/custom_tracking.mp4 \
  --opacity 0.55 \
  --device auto
```

### Video tracking with optional ANPR & CSV review report

```bash
python src/tracking/track_video.py \
  --model outputs/helmet_detection-6/weights/best.pt \
  --video videos/input/traffic.mp4 \
  --output outputs/tracking/custom_tracking.mp4 \
  --opacity 0.55 \
  --device auto \
  --anpr \
  --plate-model models/license_plate_detector.pt \
  --plate-conf 0.25 \
  --ocr-conf 0.45 \
  --min-confirmations 3 \
  --sample-interval 1 \
  --report-csv outputs/reports/suspected_violations.csv
```

### ANPR configuration flags

| Flag | Default | Description |
|---|---|---|
| `--opacity` | `0.55` | Overlay opacity in `[0.0, 1.0]` |
| `--device` | `auto` | Compute device priority (`auto`: CUDA -> MPS -> CPU) |
| `--anpr` | `False` | Enable optional license-plate detection, OCR, and CSV reporting |
| `--plate-model` | `None` | Path to separately trained YOLO plate-detection `.pt` weights |
| `--plate-conf` | `0.25` | Minimum confidence for plate detector boxes |
| `--ocr-conf` | `0.45` | Minimum length-weighted EasyOCR confidence |
| `--min-confirmations` | `3` | Consecutive matching sampled OCR observations required to confirm a plate |
| `--sample-interval` | `1` | Run plate detection/OCR every `N` frames when `NoHelmet` is present |
| `--report-csv` | `outputs/reports/suspected_violations.csv` | Output CSV report path |
| `--evidence-dir` | `<report-dir>/evidence_frames` | Directory where verification frame JPEGs are stored |

### Training, evaluation, and image prediction

```bash
python src/detection/train.py --device auto
python src/detection/evaluate.py --device auto
python src/detection/predict.py --device auto
```

## Before-and-After Overlay Comparison (Synthetic Scene)

![Before and after overlay comparison on a synthetic traffic scene](docs/images/overlay_before_after.png)

*Left (Before):* 2px full bounding boxes with opaque solid label fills that overlap adjacent labels and obscure the rider/motorcycle.
*Right (After):* 1px corner-style bounding boxes at `55%` opacity with neutral motorcycle boxes, light red `NoHelmet`, light green `Helmet`, collision-avoided text labels, and no solid label backgrounds.

## Sample Suspected Violation Report (Fictional Data)

All entries are created strictly with `review_status = PENDING_HUMAN_REVIEW` and link to a saved local video frame for independent human verification. The registrations below are **fictional**:

```csv
event_id,vehicle_tracking_id,candidate_vehicle_registration,suspected_violation_type,video_timestamp,frame_number,ocr_confidence,review_status,evidence_frame_path
EVT-0001,14,XX00AA0001,SUSPECTED_NO_HELMET,00:00:04.200,126,0.9125,PENDING_HUMAN_REVIEW,outputs/reports/evidence_frames/EVT-0001_track_14_frame_126.jpg
EVT-0002,29,YY99ZZ9999,SUSPECTED_NO_HELMET,00:00:11.833,355,0.8640,PENDING_HUMAN_REVIEW,outputs/reports/evidence_frames/EVT-0002_track_29_frame_355.jpg
```

## Testing & Validation

Run the automated test suite:

```bash
pytest -v
```

Run the reproducible synthetic benchmark script:

```bash
python scripts/benchmark_synthetic.py
```

### Observed Validation Results (Synthetic & Host Hardware)

Tested on **Windows 11**, **Intel Core Ultra 7**, **NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)**, Python `3.12.16`, PyTorch `2.11.0+cu128`:

| Check | Result | Notes |
|---|---|---|
| Automated test suite (`pytest -v`) | **20 / 20 passed** | Covers 1px corner overlays, `0.55` opacity, plate normalization, rider/plate association, overlapping ambiguity, unreadable plate rejection, 3-observation verification, duplicate suppression, missing models, invalid video inputs, CSV reports, and CUDA/MPS/CPU device resolution. |
| Overlay visibility (synthetic 1280x720 scene) | **3.871% -> 2.044%** altered pixels inside `BikeWithRider` boxes | Reduced box/label pixel occlusion by ~47% relative to legacy 2px boxes + solid label fills. |
| Overlay rendering speed (synthetic 1280x720, 100 frames) | **618.4 FPS** (legacy) vs **299.4 FPS** (55% alpha + shadow) | Alpha ROI blending adds ~1.7 ms/frame overhead, which remains far faster than model inference. |
| YOLO11n + ByteTrack throughput (`yolo11n.pt`, 30 synthetic frames) | **35.33 FPS (CUDA)** vs **11.15 FPS (CPU)** | Measured with real Ultralytics `yolo11n.pt` + ByteTrack on RTX 5050 vs CPU. |
| Ambiguous overlap false positives (10 overlapping frames) | **10 naive -> 0 guarded (0.0%)** | Overlapping motorcycles flagged `AMBIGUOUS` instead of emitting false violations. |
| Duplicate review events (15 frames, same `track_id`) | **14 naive duplicates -> 0 duplicates** | Only 1 event emitted after 3 consecutive confirmations. |
| Real EasyOCR on 3 clean synthetic plates + 1 tiny crop | **1/3 exact match** (`MH12CD5678` at `0.9535` conf); `0`/`O` homoglyph swap on `KA01AB1234`->`KAO1AB1234` (`0.6727`) and `TN09EF9012`->`TNO9EF9012` (`0.9906`); **1/1 invalid tiny crop rejected** | Highlights why human review and domain-specific plate post-processing/models matter. |

### Tests Not Performed (Unavailable Assets)

The following evaluations could **not** be executed in this workspace because the trained weights and raw traffic footage are not committed to the upstream repository:

- End-to-end real-world helmet detection accuracy (`mAP`, precision, recall) using the maintainer's `outputs/helmet_detection-6/weights/best.pt` on EdgeVision or live traffic footage.
- End-to-end real-world license-plate detection & OCR accuracy using trained license-plate YOLO `.pt` weights on real motorcycle traffic video.
- Apple MPS runtime execution (tested via unit-test mocking only, as the local workstation runs Windows 11 + NVIDIA CUDA).

## Hardware Requirements

- **Recommended:** NVIDIA CUDA GPU (tested on RTX 5050 8 GB VRAM with CUDA 12.8 PyTorch) or Apple Silicon (MPS).
- **Fallback:** Multi-core x86_64/ARM64 CPU (functional at lower FPS).

## Known Limitations

- **General-purpose OCR homoglyphs:** EasyOCR without region-specific plate grammar can confuse visually similar characters (`0`/`O`, `1`/`I`, `2`/`Z`, `8`/`B`). All OCR outputs are treated strictly as *candidate* registrations for human verification.
- **Separate plate weights required:** ANPR accuracy depends directly on the quality and license compatibility of the user-supplied `--plate-model` weights.
- **Motion blur, extreme angles, occlusion, and low light:** Severe motion blur, steep camera angles, small distant plates, or crowded intersections can reduce association confidence or trigger `AMBIGUOUS` classification.
- **Multi-rider motorcycles:** When two riders share one `BikeWithRider` box and one lacks a helmet, any confirmed `NoHelmet` triggers a single vehicle-level review event for human inspection.

## Privacy and Responsible-Use Considerations

- Process only video footage for which you hold explicit legal authorization and consent.
- Apply data minimization and local retention limits for stored evidence frames and CSV reports; do **not** commit footage, private plates, credentials, or datasets to version control.
- **Human-in-the-loop mandate:** This software only queues `PENDING_HUMAN_REVIEW` candidates. It must never be connected to automated ticketing, owner lookup databases, or government enforcement APIs without authorized legal review and audited validation.

## License

The upstream repository (`ahmadmustafeen/motorcycle-helmet-detection`) currently contains no `LICENSE` file. Contributions are provided for maintainer review pending explicit repository licensing terms. Separately, review the license terms of Ultralytics YOLO11, EasyOCR, the EdgeVision dataset, and any third-party license-plate weights before deployment.
