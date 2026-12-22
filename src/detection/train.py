"""Train YOLO11n motorcycle helmet detector with automatic hardware selection."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.device import describe_device, resolve_device

DATA_YAML = PROJECT_ROOT / "datasets" / "edgevision" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 helmet detection model.")
    parser.add_argument("--data", type=Path, default=DATA_YAML, help="Path to dataset data.yaml.")
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="Initial YOLO11 weights.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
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
    parser.add_argument("--name", type=str, default="helmet_detection", help="Run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    device = resolve_device(args.device)
    print(f"Using compute device: {describe_device(device)}")

    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(args.project.resolve()),
        name=args.name,
        patience=10,
        plots=True,
    )
    print("Training completed!")


if __name__ == "__main__":
    main()
