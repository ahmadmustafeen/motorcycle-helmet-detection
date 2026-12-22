"""Lightweight, non-intrusive detection overlay rendering using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

# BGR palette prioritizing rider & motorcycle visibility:
# - Light red for suspected missing helmet
# - Light green for detected helmet
# - Neutral muted tones for motorcycles, riders, and plates
DEFAULT_CLASS_COLORS: dict[str, Tuple[int, int, int]] = {
    "BikeWithRider": (230, 230, 230),
    "Motorcycle": (230, 230, 230),
    "motorcycle": (230, 230, 230),
    "Rider": (210, 215, 220),
    "NoHelmet": (110, 110, 255),
    "Helmet": (120, 245, 120),
    "LicensePlate": (205, 220, 230),
    "Ambiguous": (130, 215, 245),
}

DEFAULT_FALLBACK_COLOR: Tuple[int, int, int] = (220, 220, 220)
SHADOW_COLOR: Tuple[int, int, int] = (20, 20, 20)


@dataclass(frozen=True)
class OverlayItem:
    """Single detection item to render on a video frame."""

    bbox: Tuple[int, int, int, int]
    class_name: str
    confidence: float
    track_id: Optional[int] = None
    tag: Optional[str] = None
    is_ambiguous: bool = False


def format_detection_label(item: OverlayItem) -> str:
    """Build a compact label string with class name, tracking ID, and confidence."""
    parts = [item.class_name]
    if item.track_id is not None:
        parts.append(f"#{item.track_id}")
    parts.append(f"{item.confidence:.0%}")
    if item.tag:
        parts.append(f"[{item.tag}]")
    elif item.is_ambiguous:
        parts.append("[AMBIG]")
    return " ".join(parts)


def get_class_color(class_name: str, is_ambiguous: bool = False) -> Tuple[int, int, int]:
    """Return the BGR color for a detection class."""
    if is_ambiguous and class_name == "NoHelmet":
        return DEFAULT_CLASS_COLORS["Ambiguous"]
    return DEFAULT_CLASS_COLORS.get(class_name, DEFAULT_FALLBACK_COLOR)


def draw_corner_box(
    canvas: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    corner_ratio: float = 0.22,
    min_corner: int = 6,
    max_corner: int = 18,
) -> None:
    """Draw minimal 1px L-shaped corner brackets around ``bbox`` in-place."""
    h, w = canvas.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(0, min(w - 1, int(x2)))
    y2 = max(0, min(h - 1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return

    box_w = x2 - x1
    box_h = y2 - y1
    corner_len = int(min(box_w, box_h) * corner_ratio)
    corner_len = max(min_corner, min(max_corner, corner_len))
    corner_len_x = min(corner_len, max(1, box_w // 2))
    corner_len_y = min(corner_len, max(1, box_h // 2))

    # Top-left
    cv2.line(canvas, (x1, y1), (x1 + corner_len_x, y1), color, thickness, cv2.LINE_8)
    cv2.line(canvas, (x1, y1), (x1, y1 + corner_len_y), color, thickness, cv2.LINE_8)
    # Top-right
    cv2.line(canvas, (x2, y1), (x2 - corner_len_x, y1), color, thickness, cv2.LINE_8)
    cv2.line(canvas, (x2, y1), (x2, y1 + corner_len_y), color, thickness, cv2.LINE_8)
    # Bottom-left
    cv2.line(canvas, (x1, y2), (x1 + corner_len_x, y2), color, thickness, cv2.LINE_8)
    cv2.line(canvas, (x1, y2), (x1, y2 - corner_len_y), color, thickness, cv2.LINE_8)
    # Bottom-right
    cv2.line(canvas, (x2, y2), (x2 - corner_len_x, y2), color, thickness, cv2.LINE_8)
    cv2.line(canvas, (x2, y2), (x2, y2 - corner_len_y), color, thickness, cv2.LINE_8)


def _rects_overlap(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
    pad: int = 2,
) -> bool:
    """Return True if two axis-aligned rectangles intersect (with optional padding)."""
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _merge_overlapping_rects(
    rects: Sequence[Tuple[int, int, int, int]],
) -> list[Tuple[int, int, int, int]]:
    """Merge overlapping dirty rectangles into disjoint ROI clusters."""
    merged: list[Tuple[int, int, int, int]] = []
    for rect in rects:
        cur = rect
        changed = True
        while changed:
            changed = False
            next_merged: list[Tuple[int, int, int, int]] = []
            for existing in merged:
                if _rects_overlap(cur, existing, pad=0):
                    cur = (
                        min(cur[0], existing[0]),
                        min(cur[1], existing[1]),
                        max(cur[2], existing[2]),
                        max(cur[3], existing[3]),
                    )
                    changed = True
                else:
                    next_merged.append(existing)
            merged = next_merged
        merged.append(cur)
    return merged


class LabelPlacer:
    """Tracks placed text boxes on a frame to reduce overlapping labels."""

    def __init__(self, frame_width: int, frame_height: int) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.occupied: list[Tuple[int, int, int, int]] = []

    def place(
        self,
        bbox: Tuple[int, int, int, int],
        text_width: int,
        text_height: int,
        baseline: int,
    ) -> Tuple[int, int, Tuple[int, int, int, int]]:
        """Choose non-overlapping ``(org_x, org_y)`` and return its occupied rect."""
        x1, y1, x2, y2 = bbox
        margin = 3
        step = text_height + baseline + 4

        # Prefer placing labels outside boxes first so the rider/vehicle stays clear
        candidates = [
            (x1, y1 - 4),
            (x2 + 5, y1 + text_height),
            (x1, y1 - 4 - step),
            (x1, y2 + text_height + 5),
            (x2 - text_width, y1 - 4),
            (x2 - text_width, y2 + text_height + 5),
            (x1, y2 + text_height + 5 + step),
            (x1 + 3, y1 + text_height + 4),
        ]

        chosen_rect: Optional[Tuple[int, int, int, int]] = None
        chosen_org: Optional[Tuple[int, int]] = None

        for cand_x, cand_y in candidates:
            clamped_x = max(margin, min(self.frame_width - text_width - margin, int(cand_x)))
            clamped_y = max(
                text_height + margin,
                min(self.frame_height - baseline - margin, int(cand_y)),
            )
            rect = (
                clamped_x - 1,
                clamped_y - text_height - 1,
                clamped_x + text_width + 2,
                clamped_y + baseline + 2,
            )
            if not any(_rects_overlap(rect, prev) for prev in self.occupied):
                chosen_rect = rect
                chosen_org = (clamped_x, clamped_y)
                break

        if chosen_rect is None or chosen_org is None:
            clamped_x = max(margin, min(self.frame_width - text_width - margin, int(x1)))
            clamped_y = max(
                text_height + margin,
                min(self.frame_height - baseline - margin, int(y1 - 4)),
            )
            for offset in range(1, 6):
                test_y = max(
                    text_height + margin,
                    min(self.frame_height - baseline - margin, clamped_y + offset * step),
                )
                rect = (
                    clamped_x - 1,
                    test_y - text_height - 1,
                    clamped_x + text_width + 2,
                    test_y + baseline + 2,
                )
                if not any(_rects_overlap(rect, prev) for prev in self.occupied):
                    chosen_rect = rect
                    chosen_org = (clamped_x, test_y)
                    break
            if chosen_rect is None or chosen_org is None:
                chosen_org = (clamped_x, clamped_y)
                chosen_rect = (
                    clamped_x - 1,
                    clamped_y - text_height - 1,
                    clamped_x + text_width + 2,
                    clamped_y + baseline + 2,
                )

        self.occupied.append(chosen_rect)
        return chosen_org[0], chosen_org[1], chosen_rect


class OverlayRenderer:
    """Renders minimal, semi-transparent corner overlays without solid label fills."""

    def __init__(
        self,
        opacity: float = 0.55,
        box_thickness: int = 1,
        font_scale: float = 0.40,
        font_thickness: int = 1,
    ) -> None:
        if not 0.0 <= opacity <= 1.0:
            raise ValueError(f"opacity must be between 0.0 and 1.0, got {opacity}")
        if box_thickness < 1:
            raise ValueError(f"box_thickness must be >= 1, got {box_thickness}")
        self.opacity = float(opacity)
        self.box_thickness = int(box_thickness)
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = float(font_scale)
        self.font_thickness = int(font_thickness)

    def render(self, frame: np.ndarray, items: Sequence[OverlayItem]) -> np.ndarray:
        """Render ``items`` onto ``frame`` in-place and return ``frame``.

        Avoids unnecessary full-frame copies:
        - Returns immediately with zero copies when ``items`` is empty or ``opacity == 0``.
        - Draws directly in-place with zero copies when ``opacity == 1.0``.
        - Otherwise merges overlapping item bounding regions into disjoint dirty ROIs
          and copies/blends only those tight ROIs rather than the full frame.
        """
        if not items or self.opacity <= 0.0:
            return frame

        frame_h, frame_w = frame.shape[:2]
        placer = LabelPlacer(frame_w, frame_h)

        draw_ops: list[
            Tuple[OverlayItem, Tuple[int, int, int], str, Tuple[int, int], Tuple[int, int, int, int]]
        ] = []

        for item in items:
            x1, y1, x2, y2 = item.bbox
            cx1 = max(0, min(frame_w - 1, int(x1)))
            cy1 = max(0, min(frame_h - 1, int(y1)))
            cx2 = max(0, min(frame_w - 1, int(x2)))
            cy2 = max(0, min(frame_h - 1, int(y2)))
            if cx2 <= cx1 or cy2 <= cy1:
                continue

            color = get_class_color(item.class_name, is_ambiguous=item.is_ambiguous)
            label = format_detection_label(item)
            (tw, th), baseline = cv2.getTextSize(
                label, self.font, self.font_scale, self.font_thickness
            )
            org_x, org_y, lrect = placer.place((cx1, cy1, cx2, cy2), tw, th, baseline)

            dirty_rect = (
                max(0, min(cx1 - self.box_thickness, lrect[0])),
                max(0, min(cy1 - self.box_thickness, lrect[1])),
                min(frame_w, max(cx2 + self.box_thickness + 1, lrect[2] + 2)),
                min(frame_h, max(cy2 + self.box_thickness + 1, lrect[3] + 2)),
            )

            draw_ops.append((
                OverlayItem(
                    bbox=(cx1, cy1, cx2, cy2),
                    class_name=item.class_name,
                    confidence=item.confidence,
                    track_id=item.track_id,
                    tag=item.tag,
                    is_ambiguous=item.is_ambiguous,
                ),
                color,
                label,
                (org_x, org_y),
                dirty_rect,
            ))

        if not draw_ops:
            return frame

        if self.opacity >= 1.0:
            self._draw_ops(frame, draw_ops, offset_x=0, offset_y=0)
            return frame

        roi_clusters = _merge_overlapping_rects([op[4] for op in draw_ops])
        for ux1, uy1, ux2, uy2 in roi_clusters:
            roi = frame[uy1:uy2, ux1:ux2]
            if roi.size == 0:
                continue
            cluster_ops = [
                op for op in draw_ops if _rects_overlap(op[4], (ux1, uy1, ux2, uy2), pad=0)
            ]
            overlay_roi = roi.copy()
            self._draw_ops(overlay_roi, cluster_ops, offset_x=ux1, offset_y=uy1)
            cv2.addWeighted(overlay_roi, self.opacity, roi, 1.0 - self.opacity, 0.0, dst=roi)

        return frame

    def _draw_ops(
        self,
        canvas: np.ndarray,
        draw_ops: Iterable[
            Tuple[OverlayItem, Tuple[int, int, int], str, Tuple[int, int], Tuple[int, int, int, int]]
        ],
        offset_x: int,
        offset_y: int,
    ) -> None:
        for item, color, label, (org_x, org_y), _ in draw_ops:
            bx1, by1, bx2, by2 = item.bbox
            shifted_box = (bx1 - offset_x, by1 - offset_y, bx2 - offset_x, by2 - offset_y)
            draw_corner_box(
                canvas,
                shifted_box,
                color=color,
                thickness=self.box_thickness,
            )
            tx = org_x - offset_x
            ty = org_y - offset_y
            # 1px shadow stroke only (no solid background rectangle) for readability
            cv2.putText(
                canvas,
                label,
                (tx + 1, ty + 1),
                self.font,
                self.font_scale,
                SHADOW_COLOR,
                self.font_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                label,
                (tx, ty),
                self.font,
                self.font_scale,
                color,
                self.font_thickness,
                cv2.LINE_AA,
            )
