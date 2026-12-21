"""Tests for lightweight corner bounding boxes and configurable overlay opacity."""

from __future__ import annotations

import numpy as np
import pytest

from src.tracking.overlay import (
    DEFAULT_CLASS_COLORS,
    LabelPlacer,
    OverlayItem,
    OverlayRenderer,
)


def test_thin_corner_box_rendering_leaves_center_edges_untouched() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    item = OverlayItem(
        bbox=(40, 50, 200, 190),
        class_name="NoHelmet",
        confidence=0.92,
        track_id=7,
    )
    renderer = OverlayRenderer(opacity=1.0, box_thickness=1)
    renderer.render(frame, [item])

    # Top-left corner pixel is drawn in light red (NoHelmet)
    assert tuple(frame[50, 40]) == DEFAULT_CLASS_COLORS["NoHelmet"]
    # Midpoint of top edge should remain unpainted (corner-style, not full rectangle)
    assert tuple(frame[50, 120]) == (0, 0, 0)
    # One pixel inside the top-left corner line should remain unpainted (1px thickness)
    assert tuple(frame[51, 41]) == (0, 0, 0)
    # Interior of the rider/bike stays completely clear
    assert np.all(frame[80:160, 80:160] == 0)


def test_configurable_overlay_opacity_default_and_extremes() -> None:
    base = np.full((200, 200, 3), 100, dtype=np.uint8)
    item = OverlayItem(bbox=(30, 40, 150, 160), class_name="Helmet", confidence=0.88, track_id=3)

    default_renderer = OverlayRenderer()
    assert default_renderer.opacity == pytest.approx(0.55)

    # Opacity 0.0 -> zero changes
    f0 = base.copy()
    OverlayRenderer(opacity=0.0).render(f0, [item])
    assert np.array_equal(f0, base)

    # Opacity 0.55 -> blended corner pixel between 100 and light green (145, 235, 145)
    f55 = base.copy()
    default_renderer.render(f55, [item])
    expected_bgr = np.round(0.55 * np.array(DEFAULT_CLASS_COLORS["Helmet"]) + 0.45 * 100).astype(
        np.uint8
    )
    assert np.allclose(f55[40, 30], expected_bgr, atol=1)

    # Pixels well outside the dirty union ROI remain untouched
    assert np.all(f55[0:10, 0:10] == 100)

    with pytest.raises(ValueError):
        OverlayRenderer(opacity=1.5)
    with pytest.raises(ValueError):
        OverlayRenderer(opacity=-0.1)


def test_neutral_colors_and_label_overlap_reduction() -> None:
    bike_bgr = DEFAULT_CLASS_COLORS["BikeWithRider"]
    assert max(bike_bgr) - min(bike_bgr) <= 20
    assert DEFAULT_CLASS_COLORS["NoHelmet"][2] > DEFAULT_CLASS_COLORS["NoHelmet"][0]
    assert DEFAULT_CLASS_COLORS["Helmet"][1] > DEFAULT_CLASS_COLORS["Helmet"][2]

    placer = LabelPlacer(frame_width=640, frame_height=480)
    _, _, rect1 = placer.place((100, 100, 200, 220), text_width=90, text_height=12, baseline=4)
    _, _, rect2 = placer.place((102, 102, 202, 222), text_width=90, text_height=12, baseline=4)

    # Collision resolver must separate colocated labels so they do not overlap
    inter_x = min(rect1[2], rect2[2]) - max(rect1[0], rect2[0])
    inter_y = min(rect1[3], rect2[3]) - max(rect1[1], rect2[1])
    assert inter_x <= 0 or inter_y <= 0
