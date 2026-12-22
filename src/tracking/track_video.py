"""Video detection, ByteTrack tracking, lightweight overlays, and optional ANPR."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Optional

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anpr.pipeline import ANPRPipeline
from src.reporting.violation_report import ViolationReportWriter
from src.tracking.association import (
    MOTORCYCLE_CLASSES,
    RIDER_CLASSES,
    Detection,
    associate_frame_detections,
)
from src.tracking.overlay import OverlayItem, OverlayRenderer
from src.utils.device import describe_device, resolve_device

MODEL_PATH = PROJECT_ROOT / "outputs" / "helmet_detection-6" / "weights" / "best.pt"
VIDEO_PATH = PROJECT_ROOT / "videos" / "input" / "traffic.mp4"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "tracking" / "custom_tracking.mp4"
DEFAULT_REPORT_CSV = PROJECT_ROOT / "outputs" / "reports" / "suspected_violations.csv"


@dataclass
class VideoProcessingConfig:
    """Configuration for helmet tracking, overlay rendering, and optional ANPR."""

    model_path: Path = MODEL_PATH
    video_path: Path = VIDEO_PATH
    output_path: Path = OUTPUT_PATH
    device: str = "auto"
    tracker: str = "bytetrack.yaml"
    imgsz: int = 640
    conf: float = 0.25
    overlay_opacity: float = 0.55
    box_thickness: int = 1
    enable_anpr: bool = False
    plate_model_path: Optional[Path] = None
    plate_conf: float = 0.25
    ocr_conf: float = 0.45
    min_confirmations: int = 3
    sample_interval: int = 1
    report_csv_path: Path = DEFAULT_REPORT_CSV
    evidence_dir: Optional[Path] = None
    show: bool = False


@dataclass(frozen=True)
class VideoProcessingSummary:
    """Summary metrics returned after processing a video."""

    frames_processed: int
    output_video_path: Path
    report_csv_path: Optional[Path]
    events_recorded: int
    device_used: str


def _extract_detections(result: Any, names: Any) -> list[Detection]:
    """Convert Ultralytics Boxes output into normalized ``Detection`` objects."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    detections: list[Detection] = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
        class_id = int(box.cls[0])
        if isinstance(names, dict):
            class_name = str(names.get(class_id, str(class_id)))
        elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            class_name = str(names[class_id])
        else:
            class_name = str(class_id)
        confidence = float(box.conf[0])
        track_id = int(box.id[0]) if box.id is not None else None
        detections.append(
            Detection(
                bbox=(x1, y1, x2, y2),
                class_name=class_name,
                confidence=confidence,
                track_id=track_id,
            )
        )
    return detections


def process_video(
    config: VideoProcessingConfig,
    *,
    helmet_model: Optional[Any] = None,
    anpr_pipeline: Optional[ANPRPipeline] = None,
) -> VideoProcessingSummary:
    """Run YOLO11 + ByteTrack helmet detection, lightweight overlays, and optional ANPR."""
    model_path = Path(config.model_path)
    video_path = Path(config.video_path)
    output_path = Path(config.output_path)

    if helmet_model is None and not model_path.exists():
        raise FileNotFoundError(f"Helmet detection model weights not found: {model_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"Input video file not found: {video_path}")
    if config.sample_interval < 1:
        raise ValueError(f"sample_interval must be >= 1, got {config.sample_interval}")

    device = resolve_device(config.device)

    if config.enable_anpr and anpr_pipeline is None:
        anpr_pipeline = ANPRPipeline(
            plate_model_path=config.plate_model_path,
            device=device,
            plate_conf=config.plate_conf,
            ocr_conf=config.ocr_conf,
            min_confirmations=config.min_confirmations,
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(
            f"Invalid video dimensions ({width}x{height}) for input: {video_path}"
        )

    if helmet_model is None:
        helmet_model = YOLO(str(model_path))

    renderer = OverlayRenderer(
        opacity=config.overlay_opacity,
        box_thickness=config.box_thickness,
    )

    report_writer: Optional[ViolationReportWriter] = None
    if config.enable_anpr and anpr_pipeline is not None:
        report_writer = ViolationReportWriter(
            csv_path=config.report_csv_path,
            evidence_dir=config.evidence_dir,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        writer.release()
        raise IOError(f"Failed to initialize video writer at: {output_path}")

    frames_processed = 0
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            results = helmet_model.track(
                frame,
                persist=True,
                tracker=config.tracker,
                imgsz=config.imgsz,
                conf=config.conf,
                device=device,
                verbose=False,
            )

            detections = _extract_detections(
                results[0],
                getattr(helmet_model, "names", {}),
            )

            should_sample_anpr = (
                config.enable_anpr
                and anpr_pipeline is not None
                and (frames_processed % config.sample_interval == 0)
            )
            plate_detections = (
                anpr_pipeline.detect_plates(frame, imgsz=config.imgsz)
                if should_sample_anpr and any(d.class_name == "NoHelmet" for d in detections)
                else []
            )

            assoc_result = associate_frame_detections(
                detections,
                plate_detections=plate_detections,
                min_helmet_conf=config.conf,
            )

            ambiguous_nh_boxes = {d.bbox for d in assoc_result.ambiguous_no_helmets}
            ambiguous_plate_boxes = {p.bbox for p in assoc_result.ambiguous_plates}
            confirmed_tags_by_bike_box: dict[tuple[int, int, int, int], str] = {}

            # Run plate OCR confirmation only on reliably associated suspected NoHelmet vehicles
            if should_sample_anpr and anpr_pipeline is not None and report_writer is not None:
                for assoc in assoc_result.associations:
                    track_id = assoc.motorcycle.track_id
                    if track_id is None:
                        continue
                    existing_plate = anpr_pipeline.confirmation_tracker.get_confirmed_plate(track_id)
                    if existing_plate:
                        confirmed_tags_by_bike_box[assoc.motorcycle.bbox] = existing_plate
                        continue

                    if not assoc.is_suspected_no_helmet:
                        continue

                    conf_res = anpr_pipeline.observe_vehicle_plate(
                        track_id,
                        frame,
                        assoc.plate_detection,
                        is_ambiguous=assoc.is_plate_ambiguous,
                    )
                    if conf_res.confirmed and conf_res.plate_text:
                        confirmed_tags_by_bike_box[assoc.motorcycle.bbox] = conf_res.plate_text

            overlay_items: list[OverlayItem] = []
            for assoc in assoc_result.associations:
                bike = assoc.motorcycle
                bike_tag = confirmed_tags_by_bike_box.get(bike.bbox)
                overlay_items.append(
                    OverlayItem(
                        bbox=bike.bbox,
                        class_name=bike.class_name,
                        confidence=bike.confidence,
                        track_id=bike.track_id,
                        tag=bike_tag,
                        is_ambiguous=assoc.is_helmet_ambiguous or assoc.is_plate_ambiguous,
                    )
                )
                if assoc.rider is not None:
                    overlay_items.append(
                        OverlayItem(
                            bbox=assoc.rider.bbox,
                            class_name=assoc.rider.class_name,
                            confidence=assoc.rider.confidence,
                            track_id=assoc.rider.track_id,
                        )
                    )

            for det in detections:
                if det.class_name in MOTORCYCLE_CLASSES or det.class_name in RIDER_CLASSES:
                    continue
                is_ambig = det.bbox in ambiguous_nh_boxes
                overlay_items.append(
                    OverlayItem(
                        bbox=det.bbox,
                        class_name=det.class_name,
                        confidence=det.confidence,
                        track_id=det.track_id,
                        is_ambiguous=is_ambig,
                    )
                )

            for plate in plate_detections:
                overlay_items.append(
                    OverlayItem(
                        bbox=plate.bbox,
                        class_name=plate.class_name,
                        confidence=plate.confidence,
                        is_ambiguous=plate.bbox in ambiguous_plate_boxes,
                    )
                )

            renderer.render(frame, overlay_items)

            # Save evidence frame AFTER lightweight overlay rendering so reviewers see tracking ID + boxes clearly
            if should_sample_anpr and anpr_pipeline is not None and report_writer is not None:
                for assoc in assoc_result.associations:
                    track_id = assoc.motorcycle.track_id
                    if track_id is None or not assoc.is_suspected_no_helmet:
                        continue
                    confirmed_plate = anpr_pipeline.confirmation_tracker.get_confirmed_plate(track_id)
                    confirmed_conf = anpr_pipeline.confirmation_tracker.get_confirmed_confidence(track_id)
                    if confirmed_plate and confirmed_conf is not None:
                        report_writer.record_event(
                            vehicle_tracking_id=track_id,
                            candidate_vehicle_registration=confirmed_plate,
                            frame_number=frames_processed,
                            fps=fps,
                            ocr_confidence=confirmed_conf,
                            frame_image=frame,
                        )

            writer.write(frame)
            frames_processed += 1

            if config.show:
                cv2.imshow("Motorcycle Helmet Detection & Tracking", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        writer.release()
        if config.show:
            cv2.destroyAllWindows()

    if frames_processed == 0:
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        raise ValueError(f"Video contains no readable frames: {video_path}")

    return VideoProcessingSummary(
        frames_processed=frames_processed,
        output_video_path=output_path,
        report_csv_path=report_writer.csv_path if report_writer is not None else None,
        events_recorded=len(report_writer.events) if report_writer is not None else 0,
        device_used=device,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track motorcycles/helmets with lightweight overlays and optional ANPR."
    )
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Helmet detection YOLO .pt path.")
    parser.add_argument("--video", type=Path, default=VIDEO_PATH, help="Input traffic video path.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Annotated output video path.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', 'mps', or 'cpu').",
    )
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Ultralytics tracker config.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Helmet detection confidence threshold.")
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.55,
        help="Overlay opacity in [0.0, 1.0] (default: 0.55).",
    )
    parser.add_argument(
        "--anpr",
        action="store_true",
        help="Enable optional license plate detection, OCR, and violation CSV reporting.",
    )
    parser.add_argument(
        "--plate-model",
        type=Path,
        default=None,
        help="Path to separately trained YOLO license-plate weights (required when --anpr is set).",
    )
    parser.add_argument("--plate-conf", type=float, default=0.25, help="Plate detector confidence threshold.")
    parser.add_argument("--ocr-conf", type=float, default=0.45, help="Minimum EasyOCR confidence.")
    parser.add_argument(
        "--min-confirmations",
        type=int,
        default=3,
        help="Minimum consecutive matching OCR observations required to confirm a plate.",
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=1,
        help="Run plate detection/OCR every N frames when NoHelmet is detected.",
    )
    parser.add_argument(
        "--report-csv",
        type=Path,
        default=DEFAULT_REPORT_CSV,
        help="Output CSV path for human-reviewed suspected violation reports.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Directory to save verification frame JPEGs (defaults next to --report-csv).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated video frames in a live preview window while processing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = VideoProcessingConfig(
        model_path=args.model,
        video_path=args.video,
        output_path=args.output,
        device=args.device,
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        overlay_opacity=args.opacity,
        enable_anpr=args.anpr,
        plate_model_path=args.plate_model,
        plate_conf=args.plate_conf,
        ocr_conf=args.ocr_conf,
        min_confirmations=args.min_confirmations,
        sample_interval=args.sample_interval,
        report_csv_path=args.report_csv,
        evidence_dir=args.evidence_dir,
        show=args.show,
    )
    summary = process_video(config)
    print(f"Device used: {describe_device(summary.device_used)}")
    print(f"Frames processed: {summary.frames_processed}")
    print(f"Custom tracking video saved: {summary.output_video_path}")
    if summary.report_csv_path is not None:
        print(
            f"Violation review report ({summary.events_recorded} events): "
            f"{summary.report_csv_path}"
        )


if __name__ == "__main__":
    main()
