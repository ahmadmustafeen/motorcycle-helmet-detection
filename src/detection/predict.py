"""Run YOLO11 helmet detection predictions on test images."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.device import describe_device, resolve_device

MODEL_PATH = PROJECT_ROOT / "outputs" / "helmet_detection-6" / "weights" / "best.pt"
TEST_IMAGES = PROJECT_ROOT / "datasets" / "edgevision" / "images" / "test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 image predictions.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained .pt weights.")
    parser.add_argument("--source", type=Path, default=TEST_IMAGES, help="Image file or folder path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', 'mps', or 'cpu').",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Output project directory.",
    )
    parser.add_argument("--name", type=str, default="test_predictions", help="Run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model weights not found: {args.model}")
    if not args.source.exists():
        raise FileNotFoundError(f"Prediction source not found: {args.source}")

    device = resolve_device(args.device)
    print(f"Using compute device: {describe_device(device)}")

    model = YOLO(str(args.model))
    model.predict(
        source=str(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        save=True,
        project=str(args.project.resolve()),
        name=args.name,
    )
    print("Predictions saved!")


if __name__ == "__main__":
    main()
