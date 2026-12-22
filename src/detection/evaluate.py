"""Evaluate trained YOLO11 helmet detection model on the test split."""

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
DATA_YAML = PROJECT_ROOT / "datasets" / "edgevision" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11 helmet detection model.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained .pt weights.")
    parser.add_argument("--data", type=Path, default=DATA_YAML, help="Path to dataset data.yaml.")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', 'mps', or 'cpu').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model weights not found: {args.model}")
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    device = resolve_device(args.device)
    print(f"Using compute device: {describe_device(device)}")

    model = YOLO(str(args.model))
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        plots=True,
    )
    print("Test evaluation completed!")
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()
