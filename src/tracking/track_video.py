
from pathlib import Path
import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "helmet_detection-6"
    / "weights" / "best.pt"
)

VIDEO_PATH = PROJECT_ROOT / "videos" / "input" / "traffic.mp4"

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "tracking" / "custom_tracking.mp4"
)

model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(VIDEO_PATH))

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# BGR colors
COLORS = {
    "BikeWithRider": (255, 160, 40),
    "NoHelmet": (50, 70, 230),
    "Helmet": (50, 200, 100),
}

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=640,
        conf=0.25,
        device="mps",
        verbose=False
    )

    result = results[0]
    boxes = result.boxes

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].cpu().tolist()
            )

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            track_id = (
                int(box.id[0])
                if box.id is not None
                else None
            )

            color = COLORS.get(class_name, (255, 255, 255))

            # Bounding box
            cv2.rectangle(
                frame, (x1, y1), (x2, y2), color, 2
            )

            # Custom label
            if track_id is not None:
                label = (
                    f"{class_name}  #{track_id}  "
                    f"{confidence:.0%}"
                )
            else:
                label = f"{class_name}  {confidence:.0%}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 2

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    label, font, font_scale, thickness
                )
            )

            label_y = max(y1, text_height + 10)

            # Filled label background
            cv2.rectangle(
                frame,
                (x1, label_y - text_height - 10),
                (x1 + text_width + 10, label_y + baseline - 5),
                color,
                -1
            )

            # Label text
            cv2.putText(
                frame,
                label,
                (x1 + 5, label_y - 5),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

    writer.write(frame)

cap.release()
writer.release()

print(f"Custom tracking video saved: {OUTPUT_PATH}")
