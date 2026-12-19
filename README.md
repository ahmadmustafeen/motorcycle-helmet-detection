# motorcycle-helmet-detection

A computer vision project for detecting motorcycles, helmets, and suspected no-helmet cases in traffic footage. It uses **YOLO11** for object detection and **ByteTrack** for multi-object tracking.

## Overview

The project processes traffic images and videos to detect three classes:

- `BikeWithRider`
- `NoHelmet`
- `Helmet`

For video, ByteTrack assigns tracking IDs to detections and follows them across consecutive frames. OpenCV is used to draw custom bounding boxes and labels and to save the annotated video.

This is a learning and portfolio prototype, not a production traffic-enforcement system.

## Features

- Train a custom YOLO11 model on the EdgeVision motorcycle helmet dataset.
- Evaluate the trained model on a held-out test split.
- Run predictions on test images.
- Detect objects in traffic video.
- Track detections across video frames with ByteTrack.
- Render custom labels, confidence scores, and tracking IDs.
- Save annotated video output.

## Tech stack

- Python
- Ultralytics YOLO11
- PyTorch / Apple Metal Performance Shaders (MPS)
- OpenCV
- ByteTrack

## Project structure

```text
motorcycle-helmet-detection/
├── datasets/
│   └── edgevision/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       ├── labels/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── data.yaml
├── models/
├── videos/
│   └── input/
├── outputs/
├── src/
│   ├── detection/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   └── tracking/
│       └── track_video.py
├── requirements.txt
└── README.md
```

Generated files such as trained weights, prediction images, and processed videos are stored under `outputs/` and should generally not be committed to Git.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

The model was trained using the EdgeVision Motorcycle Helmet dataset.

Dataset source: https://data.mendeley.com/datasets/j82bnw7gsr/1

Download and arrange the dataset using the directory structure shown above. The `data.yaml` file should point to your local dataset directory and define the class names in the same order as the label IDs:

```yaml
path: /absolute/path/to/datasets/edgevision

train: images/train
val: images/val
test: images/test

names:
  0: BikeWithRider
  1: NoHelmet
  2: Helmet
```

Update `path` to match your machine. Do not commit the dataset unless its license and redistribution terms permit it. Check the dataset's current license and attribution requirements before sharing it.

## Training

The training script uses the YOLO11 nano model and Apple MPS when available:

```bash
python src/detection/train.py
```

The training script downloads the `yolo11n.pt` starting checkpoint if it is not already available. The best trained checkpoint is saved under the configured `outputs/` training run directory.

## Evaluation

Run evaluation on the test split:

```bash
python src/detection/evaluate.py
```

The reported metrics depend on the dataset split and training run. They should not be interpreted as real-world enforcement accuracy.

## Image prediction

Run inference on the test images:

```bash
python src/detection/predict.py
```

Annotated predictions are saved under `outputs/`.

## Video detection and tracking

1. Place a traffic video in `videos/input/`.
2. Update the video filename in `src/tracking/track_video.py` if it differs from `traffic.mp4`.
3. Run:

```bash
python src/tracking/track_video.py
```

The annotated video is saved to:

```text
outputs/tracking/custom_tracking.mp4
```

The tracking script uses `device="mps"`. On a machine without Apple Silicon/MPS support, change this to `device="cpu"` or configure a supported CUDA device.

## Current evaluation snapshot

In one test run, the model achieved:

| Metric | Result |
|---|---:|
| Precision | 0.904 |
| Recall | 0.901 |
| mAP@0.50 | 0.947 |
| mAP@0.50:0.95 | 0.694 |

These are results on this project's held-out dataset split, not a guarantee of performance on arbitrary traffic-camera footage. Results may vary with training settings, data quality, camera angle, lighting, and traffic conditions.

## Limitations and next steps

- ByteTrack tracks detected bounding boxes; it does not determine which helmet belongs to which rider.
- A `NoHelmet` detection is a model prediction, not definitive proof of a violation.
- Multiple riders, occlusion, small objects, unusual camera angles, and low-light footage may reduce accuracy.
- Rider-to-helmet association, event-level violation logic, and human review are not yet implemented as a reliable enforcement workflow.

Possible next steps include improving rider-to-helmet association, testing on diverse real-world traffic footage, adding event-level review, and building a dashboard for reviewing flagged clips.

## Responsible use

Use footage only when you have the right to process it. Consider privacy, local laws, retention limits, and human review. This prototype should support experimentation and analysis, not make automated legal or enforcement decisions.

## License

Add a license for your own code before publishing the repository. The dataset and pretrained model may have separate license terms; review those terms independently.
