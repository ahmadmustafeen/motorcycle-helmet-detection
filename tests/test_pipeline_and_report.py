"""End-to-end pipeline, error handling, and CSV violation report tests."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from src.anpr.ocr import EasyOCRPlateReader
from src.anpr.pipeline import ANPRPipeline
from src.reporting.violation_report import (
    DEFAULT_REVIEW_STATUS,
    REPORT_COLUMNS,
    ViolationReportWriter,
)
from src.tracking.track_video import VideoProcessingConfig, process_video


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return list(self._data)

    def __float__(self):
        return float(self._data)

    def __int__(self):
        return int(self._data)


class _FakeBox:
    def __init__(self, xyxy, cls_id, conf, track_id=None):
        self.xyxy = [_FakeTensor(xyxy)]
        self.cls = [_FakeTensor(cls_id)]
        self.conf = [_FakeTensor(conf)]
        self.id = [_FakeTensor(track_id)] if track_id is not None else None


class _FakeHelmetModel:
    names = {0: "BikeWithRider", 1: "NoHelmet", 2: "Helmet"}

    def __init__(self, per_frame_boxes):
        self._per_frame = per_frame_boxes
        self._idx = 0

    def track(self, frame, **kwargs):
        boxes = self._per_frame[min(self._idx, len(self._per_frame) - 1)]
        self._idx += 1
        return [SimpleNamespace(boxes=boxes)]


class _FakePlateModel:
    names = {0: "LicensePlate"}

    def __init__(self, plate_bbox):
        self._plate_bbox = plate_bbox

    def predict(self, frame, **kwargs):
        if self._plate_bbox is None:
            return [SimpleNamespace(boxes=[])]
        return [SimpleNamespace(boxes=[_FakeBox(self._plate_bbox, 0, 0.93)])]


class _ConstantOCR:
    def __init__(self, text="KA01AB1234", conf=0.91):
        self._text = text
        self._conf = conf

    def readtext(self, image, detail=1, allowlist=None):
        return [([[2, 2], [100, 2], [100, 30], [2, 30]], self._text, self._conf)]


def _write_synthetic_video(path: Path, num_frames: int = 5, width: int = 320, height: int = 240) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    for idx in range(num_frames):
        frame = np.full((height, width, 3), 60 + idx * 5, dtype=np.uint8)
        cv2.rectangle(frame, (115, 190), (195, 220), (240, 240, 240), -1)
        cv2.putText(
            frame,
            "KA01AB1234",
            (118, 212),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (10, 10, 10),
            1,
        )
        writer.write(frame)
    writer.release()


def test_missing_model_files_raise_clear_errors(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    _write_synthetic_video(video_path, num_frames=2)

    cfg = VideoProcessingConfig(
        model_path=tmp_path / "missing_helmet.pt",
        video_path=video_path,
        output_path=tmp_path / "out.mp4",
        device="cpu",
    )
    with pytest.raises(FileNotFoundError, match="Helmet detection model weights"):
        process_video(cfg)

    with pytest.raises(FileNotFoundError, match="License plate detection model"):
        ANPRPipeline(plate_model_path=tmp_path / "missing_plate.pt", device="cpu")

    with pytest.raises(FileNotFoundError, match="without a plate-detection model path"):
        ANPRPipeline(plate_model_path=None, device="cpu")


def test_invalid_video_inputs_raise_clear_errors(tmp_path: Path) -> None:
    dummy_model = _FakeHelmetModel([[]])

    # Non-existent video
    with pytest.raises(FileNotFoundError, match="Input video file not found"):
        process_video(
            VideoProcessingConfig(
                video_path=tmp_path / "does_not_exist.mp4",
                output_path=tmp_path / "out.mp4",
                device="cpu",
            ),
            helmet_model=dummy_model,
        )

    # Corrupt non-video file
    bad_video = tmp_path / "corrupt.mp4"
    bad_video.write_bytes(b"not a valid mp4 stream")
    with pytest.raises(ValueError, match="Unable to open|Invalid video|no readable frames"):
        process_video(
            VideoProcessingConfig(
                video_path=bad_video,
                output_path=tmp_path / "out.mp4",
                device="cpu",
            ),
            helmet_model=dummy_model,
        )


def test_csv_report_generation_and_evidence_frame(tmp_path: Path) -> None:
    csv_path = tmp_path / "reports" / "suspected_violations.csv"
    writer = ViolationReportWriter(csv_path)
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)

    ev = writer.record_event(
        vehicle_tracking_id=42,
        candidate_vehicle_registration="KA01AB1234",
        frame_number=15,
        fps=30.0,
        ocr_confidence=0.91234,
        frame_image=frame,
    )
    assert ev is not None
    assert ev.review_status == DEFAULT_REVIEW_STATUS == "PENDING_HUMAN_REVIEW"
    assert ev.video_timestamp == "00:00:00.500"
    assert Path(ev.evidence_frame_path).exists()

    # Duplicate track ID must not create a second event
    dup = writer.record_event(
        vehicle_tracking_id=42,
        candidate_vehicle_registration="KA01AB1234",
        frame_number=20,
        fps=30.0,
        ocr_confidence=0.95,
        frame_image=frame,
    )
    assert dup is None

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 1
    assert tuple(rows[0].keys()) == REPORT_COLUMNS
    assert rows[0]["vehicle_tracking_id"] == "42"
    assert rows[0]["candidate_vehicle_registration"] == "KA01AB1234"
    assert rows[0]["review_status"] == "PENDING_HUMAN_REVIEW"
    assert Path(rows[0]["evidence_frame_path"]).exists()


def test_end_to_end_synthetic_video_deduplicates_events(tmp_path: Path) -> None:
    video_path = tmp_path / "traffic.mp4"
    out_video = tmp_path / "out.mp4"
    report_csv = tmp_path / "report.csv"
    _write_synthetic_video(video_path, num_frames=6)

    # Single tracked motorcycle with NoHelmet across all 6 frames
    frame_boxes = [
        _FakeBox([80, 30, 230, 230], 0, 0.94, track_id=7),
        _FakeBox([130, 35, 180, 85], 1, 0.89, track_id=8),
    ]
    helmet_model = _FakeHelmetModel([frame_boxes] * 6)
    anpr = ANPRPipeline(
        plate_model=_FakePlateModel((115, 190, 195, 220)),
        ocr_reader=EasyOCRPlateReader(min_confidence=0.45, reader=_ConstantOCR("KA01AB1234", 0.91)),
        min_confirmations=3,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    summary = process_video(
        VideoProcessingConfig(
            video_path=video_path,
            output_path=out_video,
            device="auto",
            enable_anpr=True,
            report_csv_path=report_csv,
        ),
        helmet_model=helmet_model,
        anpr_pipeline=anpr,
    )

    assert summary.frames_processed == 6
    assert out_video.exists() and out_video.stat().st_size > 0
    assert report_csv.exists()
    # Confirmed on frame index 2 (3rd consecutive observation), deduplicated for frames 3-5
    assert summary.events_recorded == 1

    with report_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["frame_number"] == "2"
    assert rows[0]["candidate_vehicle_registration"] == "KA01AB1234"
    assert rows[0]["review_status"] == "PENDING_HUMAN_REVIEW"
    assert Path(rows[0]["evidence_frame_path"]).exists()
