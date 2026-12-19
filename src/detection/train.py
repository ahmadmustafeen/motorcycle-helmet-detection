from pathlib import Path
from ultralytics import YOLO

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset configuration
DATA_YAML = PROJECT_ROOT / "datasets" / "edgevision" / "data.yaml"

# Start with a small pretrained model
model = YOLO("yolo11n.pt")

# Train
results = model.train(
    data=str(DATA_YAML),
    epochs=50,
    imgsz=640,
    batch=8,
    device="mps",  # Use Apple M1 GPU
    project=str(PROJECT_ROOT / "outputs"),
    name="helmet_detection",
    patience=10,
    plots=True
)

print("Training completed!")