"""Geometric and semantic association between motorcycles, riders, helmets, and plates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

BBox = Tuple[int, int, int, int]

MOTORCYCLE_CLASSES = frozenset({"BikeWithRider", "Motorcycle", "motorcycle"})
RIDER_CLASSES = frozenset({"Rider"})
HELMET_CLASSES = frozenset({"Helmet"})
NO_HELMET_CLASSES = frozenset({"NoHelmet"})


@dataclass(frozen=True)
class Detection:
    """Generic tracked or untracked object detection."""

    bbox: BBox
    class_name: str
    confidence: float
    track_id: Optional[int] = None


@dataclass(frozen=True)
class PlateDetection:
    """Detected license plate bounding box."""

    bbox: BBox
    confidence: float
    class_name: str = "LicensePlate"


@dataclass
class MotorcycleAssociation:
    """Resolved association state for a single tracked/detected motorcycle."""

    motorcycle: Detection
    rider: Optional[Detection] = None
    helmet_detections: list[Detection] = field(default_factory=list)
    no_helmet_detections: list[Detection] = field(default_factory=list)
    plate_detection: Optional[PlateDetection] = None
    helmet_status: str = "UNKNOWN"
    is_helmet_ambiguous: bool = False
    is_plate_ambiguous: bool = False
    ambiguity_reasons: list[str] = field(default_factory=list)

    @property
    def is_suspected_no_helmet(self) -> bool:
        """True only when NoHelmet is reliably associated without ambiguity."""
        return (
            self.helmet_status == "NO_HELMET"
            and not self.is_helmet_ambiguous
            and self.motorcycle.track_id is not None
        )


@dataclass
class AssociationResult:
    """Complete association outcome for a single video frame."""

    associations: list[MotorcycleAssociation] = field(default_factory=list)
    unassigned_helmets: list[Detection] = field(default_factory=list)
    unassigned_no_helmets: list[Detection] = field(default_factory=list)
    unassigned_plates: list[PlateDetection] = field(default_factory=list)
    ambiguous_no_helmets: list[Detection] = field(default_factory=list)
    ambiguous_plates: list[PlateDetection] = field(default_factory=list)


def box_area(bbox: BBox) -> float:
    """Return area of ``(x1, y1, x2, y2)`` in pixels squared."""
    return float(max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1]))


def intersection_area(a: BBox, b: BBox) -> float:
    """Return intersection area of two boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def compute_iou(a: BBox, b: BBox) -> float:
    """Return Intersection-over-Union in [0.0, 1.0]."""
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _head_search_zone(bike_bbox: BBox, rider_bbox: Optional[BBox] = None) -> BBox:
    """Return the expected upper-region bounding box for rider helmet/head."""
    bx1, by1, bx2, by2 = bike_bbox
    if rider_bbox is not None:
        rx1, ry1, rx2, ry2 = rider_bbox
        bx1 = min(bx1, rx1)
        by1 = min(by1, ry1)
        bx2 = max(bx2, rx2)
        by2 = max(by2, ry2)
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    return (
        int(bx1 - 0.10 * bw),
        int(by1 - 0.15 * bh),
        int(bx2 + 0.10 * bw),
        int(by1 + 0.68 * bh),
    )


def _plate_search_zone(bike_bbox: BBox) -> BBox:
    """Return the expected lower-region bounding box for a motorcycle plate."""
    bx1, by1, bx2, by2 = bike_bbox
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    return (
        int(bx1 - 0.08 * bw),
        int(by1 + 0.35 * bh),
        int(bx2 + 0.08 * bw),
        int(by2 + 0.12 * bh),
    )


def _score_head_to_bike(
    head_bbox: BBox,
    bike_bbox: BBox,
    rider_bbox: Optional[BBox] = None,
) -> float:
    """Score how strongly a Helmet/NoHelmet box belongs to a motorcycle."""
    h_area = box_area(head_bbox)
    if h_area <= 0.0:
        return 0.0

    zone = _head_search_zone(bike_bbox, rider_bbox)
    containment = intersection_area(head_bbox, zone) / h_area
    if containment <= 0.0:
        return 0.0

    bx1, _, bx2, _ = bike_bbox
    bw = max(1.0, float(bx2 - bx1))
    bike_cx = 0.5 * (bx1 + bx2)
    head_cx = 0.5 * (head_bbox[0] + head_bbox[2])
    norm_dx = min(1.0, abs(head_cx - bike_cx) / bw)
    return containment * (1.0 - 0.35 * norm_dx)


def _score_plate_to_bike(plate_bbox: BBox, bike_bbox: BBox) -> float:
    """Score how strongly a detected plate belongs to a motorcycle."""
    p_area = box_area(plate_bbox)
    if p_area <= 0.0:
        return 0.0

    zone = _plate_search_zone(bike_bbox)
    containment = intersection_area(plate_bbox, zone) / p_area
    if containment <= 0.0:
        return 0.0

    bx1, by1, bx2, by2 = bike_bbox
    bw = max(1.0, float(bx2 - bx1))
    bh = max(1.0, float(by2 - by1))
    anchor_x = 0.5 * (bx1 + bx2)
    anchor_y = by1 + 0.78 * bh
    plate_cx = 0.5 * (plate_bbox[0] + plate_bbox[2])
    plate_cy = 0.5 * (plate_bbox[1] + plate_bbox[3])

    norm_dist = min(
        1.0,
        (((plate_cx - anchor_x) / bw) ** 2 + ((plate_cy - anchor_y) / bh) ** 2) ** 0.5,
    )
    return containment * (1.0 - 0.30 * norm_dist)


def associate_frame_detections(
    detections: Sequence[Detection],
    plate_detections: Sequence[PlateDetection] = (),
    *,
    min_head_score: float = 0.35,
    min_plate_score: float = 0.40,
    min_helmet_conf: float = 0.25,
    ambiguity_ratio: float = 0.65,
    conflicting_head_iou: float = 0.40,
) -> AssociationResult:
    """Associate motorcycles, riders, helmet status, and license plates in one frame.

    When overlapping motorcycles, occlusions, missing tracking IDs, or conflicting
    predictions prevent reliable attribution, the affected association is marked
    ambiguous rather than emitting a false suspected violation.
    """
    motorcycles = [d for d in detections if d.class_name in MOTORCYCLE_CLASSES]
    riders = [d for d in detections if d.class_name in RIDER_CLASSES]
    helmets = [d for d in detections if d.class_name in HELMET_CLASSES]
    no_helmets = [d for d in detections if d.class_name in NO_HELMET_CLASSES]

    associations = [MotorcycleAssociation(motorcycle=m) for m in motorcycles]
    result = AssociationResult(associations=associations)

    if not associations:
        result.unassigned_helmets.extend(helmets)
        result.unassigned_no_helmets.extend(no_helmets)
        result.unassigned_plates.extend(plate_detections)
        return result

    # 1. Optional separate Rider -> Motorcycle association
    for rider in riders:
        scored: list[tuple[float, int]] = []
        r_area = max(1.0, box_area(rider.bbox))
        for idx, assoc in enumerate(associations):
            containment = intersection_area(rider.bbox, assoc.motorcycle.bbox) / r_area
            iou = compute_iou(rider.bbox, assoc.motorcycle.bbox)
            score = 0.65 * containment + 0.35 * iou
            if score >= 0.20:
                scored.append((score, idx))
        if not scored:
            continue
        scored.sort(reverse=True)
        best_score, best_idx = scored[0]
        if len(scored) >= 2 and scored[1][0] >= ambiguity_ratio * best_score:
            associations[best_idx].ambiguity_reasons.append("ambiguous_rider_overlap")
            associations[scored[1][1]].ambiguity_reasons.append("ambiguous_rider_overlap")
            continue
        if associations[best_idx].rider is None:
            associations[best_idx].rider = rider

    # 2. Helmet / NoHelmet -> Motorcycle association
    for is_no_helmet, head_list in ((False, helmets), (True, no_helmets)):
        for head in head_list:
            if head.confidence < min_helmet_conf:
                if is_no_helmet:
                    result.unassigned_no_helmets.append(head)
                else:
                    result.unassigned_helmets.append(head)
                continue

            scored = []
            for idx, assoc in enumerate(associations):
                rider_bbox = assoc.rider.bbox if assoc.rider is not None else None
                score = _score_head_to_bike(head.bbox, assoc.motorcycle.bbox, rider_bbox)
                if score >= min_head_score:
                    scored.append((score, idx))

            if not scored:
                if is_no_helmet:
                    result.unassigned_no_helmets.append(head)
                else:
                    result.unassigned_helmets.append(head)
                continue

            scored.sort(reverse=True)
            best_score, best_idx = scored[0]

            if len(scored) >= 2 and scored[1][0] >= ambiguity_ratio * best_score:
                second_idx = scored[1][1]
                if is_no_helmet:
                    result.ambiguous_no_helmets.append(head)
                    for comp_idx in (best_idx, second_idx):
                        associations[comp_idx].is_helmet_ambiguous = True
                        if "competing_overlapping_motorcycles" not in associations[comp_idx].ambiguity_reasons:
                            associations[comp_idx].ambiguity_reasons.append(
                                "competing_overlapping_motorcycles"
                            )
                else:
                    result.unassigned_helmets.append(head)
                continue

            if is_no_helmet:
                associations[best_idx].no_helmet_detections.append(head)
            else:
                associations[best_idx].helmet_detections.append(head)

    # 3. Resolve per-motorcycle helmet status & check conflicting head predictions
    for assoc in associations:
        if assoc.motorcycle.track_id is None and assoc.no_helmet_detections:
            assoc.is_helmet_ambiguous = True
            assoc.ambiguity_reasons.append("missing_vehicle_track_id")

        if assoc.helmet_detections and assoc.no_helmet_detections:
            for nh in assoc.no_helmet_detections:
                if any(
                    compute_iou(nh.bbox, h.bbox) >= conflicting_head_iou
                    for h in assoc.helmet_detections
                ):
                    assoc.is_helmet_ambiguous = True
                    assoc.ambiguity_reasons.append("conflicting_helmet_nohelmet_overlap")
                    break

        if assoc.is_helmet_ambiguous:
            assoc.helmet_status = "AMBIGUOUS"
        elif assoc.no_helmet_detections:
            assoc.helmet_status = "NO_HELMET"
        elif assoc.helmet_detections:
            assoc.helmet_status = "HELMET"
        else:
            assoc.helmet_status = "UNKNOWN"

    # 4. License plate -> Motorcycle association
    plate_candidates: dict[int, list[tuple[float, PlateDetection]]] = {
        idx: [] for idx in range(len(associations))
    }

    for plate in plate_detections:
        scored = []
        for idx, assoc in enumerate(associations):
            score = _score_plate_to_bike(plate.bbox, assoc.motorcycle.bbox)
            if score >= min_plate_score:
                scored.append((score, idx))

        if not scored:
            result.unassigned_plates.append(plate)
            continue

        scored.sort(reverse=True)
        best_score, best_idx = scored[0]

        if len(scored) >= 2 and scored[1][0] >= ambiguity_ratio * best_score:
            second_idx = scored[1][1]
            result.ambiguous_plates.append(plate)
            for comp_idx in (best_idx, second_idx):
                associations[comp_idx].is_plate_ambiguous = True
                if "ambiguous_plate_overlap" not in associations[comp_idx].ambiguity_reasons:
                    associations[comp_idx].ambiguity_reasons.append("ambiguous_plate_overlap")
            continue

        plate_candidates[best_idx].append((best_score, plate))

    for idx, candidates in plate_candidates.items():
        if not candidates or associations[idx].is_plate_ambiguous:
            continue
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_plate = candidates[0]
        if len(candidates) >= 2 and candidates[1][0] >= 0.75 * best_score:
            associations[idx].is_plate_ambiguous = True
            associations[idx].ambiguity_reasons.append("competing_plates_for_motorcycle")
            result.ambiguous_plates.extend(p for _, p in candidates)
            continue
        associations[idx].plate_detection = best_plate

    return result
