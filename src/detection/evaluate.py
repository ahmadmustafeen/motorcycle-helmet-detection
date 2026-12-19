from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "helmet_detection-6"
    / "weights"
    / "best.pt"
)

DATA_YAML = (
    PROJECT_ROOT
    / "datasets"
    / "edgevision"
    / "data.yaml"
)

model = YOLO(str(MODEL_PATH))

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=8,
    device="mps",
    plots=True
)

print("Test evaluation completed!")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)