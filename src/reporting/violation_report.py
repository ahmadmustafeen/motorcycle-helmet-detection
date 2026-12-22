"""Local CSV suspected violation review report generator.

This module prepares local records for authorized human review only.
It does not issue citations, contact vehicle owners, query external
registration databases, or submit data to enforcement systems.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DEFAULT_REVIEW_STATUS = "PENDING_HUMAN_REVIEW"
DEFAULT_VIOLATION_TYPE = "SUSPECTED_NO_HELMET"

REPORT_COLUMNS = (
    "event_id",
    "vehicle_tracking_id",
    "candidate_vehicle_registration",
    "suspected_violation_type",
    "video_timestamp",
    "frame_number",
    "ocr_confidence",
    "review_status",
    "evidence_frame_path",
)


def format_video_timestamp(frame_number: int, fps: float) -> str:
    """Convert frame index and FPS into ``HH:MM:SS.mmm`` timestamp."""
    if fps <= 0.0 or frame_number <= 0:
        return "00:00:00.000"
    total_ms = int(round((frame_number / fps) * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    seconds, millis = divmod(rem_ms, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


@dataclass(frozen=True)
class ViolationEvent:
    """Single suspected traffic violation queued for human review."""

    event_id: str
    vehicle_tracking_id: int
    candidate_vehicle_registration: str
    suspected_violation_type: str
    video_timestamp: str
    frame_number: int
    ocr_confidence: float
    review_status: str = DEFAULT_REVIEW_STATUS
    evidence_frame_path: str = ""


class ViolationReportWriter:
    """Writes suspected violation events to a local CSV and stores evidence frames."""

    def __init__(
        self,
        csv_path: Path | str,
        evidence_dir: Optional[Path | str] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.evidence_dir = (
            Path(evidence_dir)
            if evidence_dir is not None
            else self.csv_path.parent / "evidence_frames"
        )
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        self.events: list[ViolationEvent] = []
        self._recorded_track_ids: set[int] = set()
        self._counter = 0

        # Initialize CSV with header immediately so empty runs still yield a valid schema
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
            writer.writeheader()

    def record_event(
        self,
        *,
        vehicle_tracking_id: int,
        candidate_vehicle_registration: str,
        frame_number: int,
        fps: float,
        ocr_confidence: float,
        frame_image: np.ndarray,
        suspected_violation_type: str = DEFAULT_VIOLATION_TYPE,
        review_status: str = DEFAULT_REVIEW_STATUS,
    ) -> Optional[ViolationEvent]:
        """Persist a new suspected violation event and its verification frame.

        Returns ``None`` if an event for ``vehicle_tracking_id`` was already recorded.
        """
        if vehicle_tracking_id in self._recorded_track_ids:
            return None

        self._counter += 1
        event_id = f"EVT-{self._counter:04d}"
        timestamp = format_video_timestamp(frame_number, fps)

        frame_filename = (
            f"{event_id}_track_{vehicle_tracking_id}_frame_{frame_number}.jpg"
        )
        evidence_path = self.evidence_dir / frame_filename
        if frame_image is not None and frame_image.size > 0:
            saved = cv2.imwrite(str(evidence_path), frame_image)
            if not saved:
                raise IOError(f"Failed to write evidence frame to {evidence_path}")
            stored_path = str(evidence_path)
        else:
            stored_path = ""

        event = ViolationEvent(
            event_id=event_id,
            vehicle_tracking_id=int(vehicle_tracking_id),
            candidate_vehicle_registration=candidate_vehicle_registration,
            suspected_violation_type=suspected_violation_type,
            video_timestamp=timestamp,
            frame_number=int(frame_number),
            ocr_confidence=round(float(ocr_confidence), 4),
            review_status=review_status,
            evidence_frame_path=stored_path,
        )

        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
            writer.writerow(asdict(event))

        self._recorded_track_ids.add(int(vehicle_tracking_id))
        self.events.append(event)
        return event
