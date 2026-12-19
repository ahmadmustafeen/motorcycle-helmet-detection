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

TEST_IMAGES = (
    PROJECT_ROOT
    / "datasets"
    / "edgevision"
    / "images"
    / "test"
)

model = YOLO(str(MODEL_PATH))

model.predict(
    source=str(TEST_IMAGES),
    imgsz=640,
    conf=0.25,
    device="mps",
    save=True,
    project=str(PROJECT_ROOT / "outputs"),
    name="test_predictions"
)

print("Predictions saved!")