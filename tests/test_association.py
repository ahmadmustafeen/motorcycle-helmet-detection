"""Tests for rider, helmet, motorcycle, and plate association logic."""

from __future__ import annotations

from src.tracking.association import (
    Detection,
    PlateDetection,
    associate_frame_detections,
)


def test_rider_helmet_and_plate_association_single_motorcycle() -> None:
    detections = [
        Detection(bbox=(100, 100, 240, 320), class_name="BikeWithRider", confidence=0.95, track_id=1),
        Detection(bbox=(145, 105, 195, 155), class_name="NoHelmet", confidence=0.90, track_id=2),
        # Unrelated distant detection that should not attach to bike #1
        Detection(bbox=(480, 50, 530, 100), class_name="NoHelmet", confidence=0.85, track_id=9),
    ]
    plates = [
        PlateDetection(bbox=(145, 255, 200, 285), confidence=0.91),
        PlateDetection(bbox=(500, 300, 560, 330), confidence=0.88),
    ]

    res = associate_frame_detections(detections, plates)
    assert len(res.associations) == 1
    assoc = res.associations[0]
    assert assoc.helmet_status == "NO_HELMET"
    assert assoc.is_suspected_no_helmet is True
    assert assoc.plate_detection is not None
    assert assoc.plate_detection.bbox == (145, 255, 200, 285)
    assert len(res.unassigned_no_helmets) == 1
    assert len(res.unassigned_plates) == 1


def test_overlapping_motorcycles_mark_detection_ambiguous() -> None:
    # Two closely overlapping motorcycles sharing the head and plate region
    detections = [
        Detection(bbox=(100, 100, 240, 320), class_name="BikeWithRider", confidence=0.92, track_id=11),
        Detection(bbox=(115, 102, 255, 322), class_name="BikeWithRider", confidence=0.91, track_id=12),
        Detection(bbox=(155, 110, 200, 155), class_name="NoHelmet", confidence=0.89, track_id=13),
    ]
    plates = [
        PlateDetection(bbox=(155, 255, 210, 285), confidence=0.90),
    ]

    res = associate_frame_detections(detections, plates)
    assert len(res.associations) == 2
    for assoc in res.associations:
        assert assoc.is_helmet_ambiguous is True
        assert assoc.helmet_status == "AMBIGUOUS"
        assert assoc.is_suspected_no_helmet is False
        assert assoc.is_plate_ambiguous is True
        assert assoc.plate_detection is None

    assert len(res.ambiguous_no_helmets) == 1
    assert len(res.ambiguous_plates) == 1


def test_conflicting_helmet_and_nohelmet_same_head_is_ambiguous() -> None:
    detections = [
        Detection(bbox=(100, 100, 240, 320), class_name="BikeWithRider", confidence=0.94, track_id=5),
        Detection(bbox=(145, 110, 195, 160), class_name="NoHelmet", confidence=0.62, track_id=6),
        Detection(bbox=(147, 112, 197, 162), class_name="Helmet", confidence=0.64, track_id=7),
    ]

    res = associate_frame_detections(detections)
    assert len(res.associations) == 1
    assoc = res.associations[0]
    assert assoc.helmet_status == "AMBIGUOUS"
    assert assoc.is_helmet_ambiguous is True
    assert assoc.is_suspected_no_helmet is False
    assert "conflicting_helmet_nohelmet_overlap" in assoc.ambiguity_reasons


def test_missing_track_id_does_not_confirm_suspected_violation() -> None:
    detections = [
        Detection(bbox=(100, 100, 240, 320), class_name="BikeWithRider", confidence=0.94, track_id=None),
        Detection(bbox=(145, 105, 195, 155), class_name="NoHelmet", confidence=0.90, track_id=None),
    ]
    res = associate_frame_detections(detections)
    assoc = res.associations[0]
    assert assoc.helmet_status == "AMBIGUOUS"
    assert assoc.is_suspected_no_helmet is False
    assert "missing_vehicle_track_id" in assoc.ambiguity_reasons
