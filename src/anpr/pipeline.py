"""Optional ANPR pipeline combining a YOLO plate detector, OpenCV, and EasyOCR."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from ultralytics import YOLO

from src.anpr.ocr import ConfirmationResult, EasyOCRPlateReader, OCRReading, PlateConfirmationTracker
from src.anpr.preprocess import crop_plate, preprocess_plate_crop
from src.tracking.association import PlateDetection
from src.utils.device import is_cuda_device


class ANPRPipeline:
    """Coordinates license-plate detection, preprocessing, OCR, and confirmation."""

    def __init__(
        self,
        plate_model_path: Optional[Path | str] = None,
        *,
        device: str = "cpu",
        plate_conf: float = 0.25,
        ocr_conf: float = 0.45,
        min_confirmations: int = 3,
        plate_model: Optional[Any] = None,
        ocr_reader: Optional[EasyOCRPlateReader] = None,
    ) -> None:
        if plate_model is None:
            if plate_model_path is None:
                raise FileNotFoundError(
                    "ANPR enabled without a plate-detection model path. "
                    "Provide --plate-model pointing to trained license-plate YOLO weights."
                )
            resolved_path = Path(plate_model_path)
            if not resolved_path.exists():
                raise FileNotFoundError(
                    f"License plate detection model weights not found: {resolved_path}"
                )
            self._plate_model = YOLO(str(resolved_path))
        else:
            self._plate_model = plate_model

        self.device = device
        self.plate_conf = float(plate_conf)
        self.ocr_reader = ocr_reader or EasyOCRPlateReader(
            gpu=is_cuda_device(device),
            min_confidence=ocr_conf,
        )
        self.confirmation_tracker = PlateConfirmationTracker(
            min_confirmations=min_confirmations
        )

    def detect_plates(self, frame: np.ndarray, imgsz: int = 640) -> list[PlateDetection]:
        """Run the dedicated plate-detection YOLO model on ``frame``."""
        results = self._plate_model.predict(
            frame,
            imgsz=imgsz,
            conf=self.plate_conf,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None:
            return []

        detections: list[PlateDetection] = []
        names = getattr(self._plate_model, "names", {})
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
            cls_id = int(box.cls[0])
            cls_name = names.get(cls_id, "LicensePlate") if isinstance(names, dict) else "LicensePlate"
            detections.append(
                PlateDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(box.conf[0]),
                    class_name=str(cls_name),
                )
            )
        return detections

    def recognize_plate_crop(
        self,
        frame: np.ndarray,
        plate_bbox: Tuple[int, int, int, int],
    ) -> Optional[OCRReading]:
        """Crop, preprocess, and OCR a detected license plate region."""
        crop = crop_plate(frame, plate_bbox)
        processed = preprocess_plate_crop(crop)
        if processed is None:
            return None
        return self.ocr_reader.read_plate(processed)

    def observe_vehicle_plate(
        self,
        track_id: int,
        frame: np.ndarray,
        plate_detection: Optional[PlateDetection],
        *,
        is_ambiguous: bool = False,
    ) -> ConfirmationResult:
        """Read and update multi-frame confirmation state for a tracked motorcycle."""
        if is_ambiguous or plate_detection is None:
            return self.confirmation_tracker.record_observation(
                track_id,
                None,
                0.0,
                is_ambiguous=is_ambiguous,
            )

        if self.confirmation_tracker.has_emitted_event(track_id):
            return self.confirmation_tracker.record_observation(track_id, None, 0.0)

        reading = self.recognize_plate_crop(frame, plate_detection.bbox)
        if reading is None:
            return self.confirmation_tracker.record_observation(track_id, None, 0.0)

        return self.confirmation_tracker.record_observation(
            track_id,
            reading.normalized_text,
            reading.confidence,
            is_ambiguous=False,
        )
