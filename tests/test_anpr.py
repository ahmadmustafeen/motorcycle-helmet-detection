"""Tests for plate preprocessing, OCR normalization, verification, and deduplication."""

from __future__ import annotations

import numpy as np

from src.anpr.ocr import (
    EasyOCRPlateReader,
    PlateConfirmationTracker,
    is_valid_plate_text,
    normalize_plate_text,
)
from src.anpr.preprocess import crop_plate, preprocess_plate_crop


class _StubEasyOCR:
    def __init__(self, responses):
        self._responses = responses

    def readtext(self, image, detail=1, allowlist=None):
        return self._responses


def test_plate_text_normalization_and_validation() -> None:
    assert normalize_plate_text(" ka-01 ab 1234 ") == "KA01AB1234"
    assert normalize_plate_text("mh.12*cd!5678") == "MH12CD5678"
    assert normalize_plate_text("  ---  ") == ""

    assert is_valid_plate_text("KA01AB1234") is True
    assert is_valid_plate_text("A12") is False  # too short
    assert is_valid_plate_text("ABCDEF") is False  # no digits
    assert is_valid_plate_text("123456") is False  # no letters
    assert is_valid_plate_text("AAAA1111" * 2) is False  # too long


def test_invalid_or_unreadable_number_plates_rejected() -> None:
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    # Tiny/degenerate plate crop must return None
    tiny = crop_plate(frame, (10, 10, 20, 15))
    assert preprocess_plate_crop(tiny) is None
    assert preprocess_plate_crop(None) is None

    # Low OCR confidence must be rejected
    valid_crop = np.full((30, 100, 3), 200, dtype=np.uint8)
    processed = preprocess_plate_crop(valid_crop)
    assert processed is not None

    low_conf_reader = EasyOCRPlateReader(
        min_confidence=0.50,
        reader=_StubEasyOCR([([[0, 0], [80, 0], [80, 20], [0, 20]], "KA01AB1234", 0.25)]),
    )
    assert low_conf_reader.read_plate(processed) is None

    # Noise/garbage text must be rejected even with high confidence
    garbage_reader = EasyOCRPlateReader(
        min_confidence=0.45,
        reader=_StubEasyOCR([([[0, 0], [80, 0], [80, 20], [0, 20]], "!!!", 0.99)]),
    )
    assert garbage_reader.read_plate(processed) is None


def test_multiline_plate_ocr_combines_rows_in_order() -> None:
    processed = np.full((72, 140), 220, dtype=np.uint8)
    stub = _StubEasyOCR(
        [
            ([[5, 38], [130, 38], [130, 65], [5, 65]], "AB1234", 0.90),
            ([[10, 5], [120, 5], [120, 30], [10, 30]], "KA-01", 0.85),
        ]
    )
    reader = EasyOCRPlateReader(min_confidence=0.45, reader=stub)
    reading = reader.read_plate(processed)
    assert reading is not None
    assert reading.normalized_text == "KA01AB1234"
    assert reading.confidence > 0.85


def test_repeated_ocr_verification_and_duplicate_event_prevention() -> None:
    tracker = PlateConfirmationTracker(min_confirmations=3)

    # 1st and 2nd observations do not confirm yet
    r1 = tracker.record_observation(10, "KA01AB1234", 0.88)
    r2 = tracker.record_observation(10, "KA01AB1234", 0.90)
    assert not r1.confirmed and r1.consecutive_count == 1
    assert not r2.confirmed and r2.consecutive_count == 2

    # An ambiguous or unreadable frame resets the consecutive streak
    r_ambig = tracker.record_observation(10, "KA01AB1234", 0.91, is_ambiguous=True)
    assert not r_ambig.confirmed and r_ambig.consecutive_count == 0

    # Three consecutive valid matching observations confirm the plate
    assert not tracker.record_observation(10, "KA01AB1234", 0.86).confirmed
    assert not tracker.record_observation(10, "KA01AB1234", 0.90).confirmed
    r3 = tracker.record_observation(10, "KA01AB1234", 0.94)
    assert r3.confirmed is True
    assert r3.duplicate_suppressed is False
    assert r3.plate_text == "KA01AB1234"
    assert abs(r3.confidence - 0.90) < 1e-6

    # Further observations for track_id=10 must be suppressed (no duplicate review events)
    r4 = tracker.record_observation(10, "KA01AB1234", 0.95)
    assert r4.confirmed is False
    assert r4.duplicate_suppressed is True
