"""EasyOCR license plate recognition, normalization, and multi-frame confirmation."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Optional, Sequence

import numpy as np

PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]")


def normalize_plate_text(raw_text: str) -> str:
    """Normalize raw OCR output to uppercase alphanumeric characters only."""
    if not raw_text:
        return ""
    return _NON_ALNUM_RE.sub("", raw_text.upper())


def is_valid_plate_text(
    plate_text: str,
    *,
    min_length: int = 4,
    max_length: int = 12,
    require_alnum_mix: bool = True,
) -> bool:
    """Validate normalized plate text to reject noise and unreadable fragments."""
    if not plate_text:
        return False
    if not (min_length <= len(plate_text) <= max_length):
        return False
    if not plate_text.isalnum():
        return False
    if len(set(plate_text)) <= 1:
        return False
    if require_alnum_mix:
        has_alpha = any(ch.isalpha() for ch in plate_text)
        has_digit = any(ch.isdigit() for ch in plate_text)
        if not (has_alpha and has_digit):
            return False
    return True


@dataclass(frozen=True)
class OCRReading:
    """Single validated OCR prediction for a plate crop."""

    raw_text: str
    normalized_text: str
    confidence: float


def _sort_ocr_chunks(results: Sequence[tuple[Any, str, float]]) -> list[tuple[Any, str, float]]:
    """Sort multi-line OCR text boxes top-to-bottom, then left-to-right."""
    def sort_key(entry: tuple[Any, str, float]) -> tuple[int, float]:
        box = entry[0]
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        y_center = sum(ys) / max(1, len(ys))
        x_min = min(xs) if xs else 0.0
        box_h = max(1.0, (max(ys) - min(ys)) if ys else 1.0)
        row_bucket = int(round(y_center / max(10.0, box_h * 0.75)))
        return row_bucket, float(x_min)

    return sorted(results, key=sort_key)


class EasyOCRPlateReader:
    """Lazy-loading EasyOCR wrapper for reading normalized plate strings."""

    def __init__(
        self,
        *,
        languages: Sequence[str] = ("en",),
        gpu: bool = False,
        min_confidence: float = 0.45,
        min_plate_length: int = 4,
        max_plate_length: int = 12,
        require_alnum_mix: bool = True,
        reader: Optional[Any] = None,
    ) -> None:
        self.languages = list(languages)
        self.gpu = bool(gpu)
        self.min_confidence = float(min_confidence)
        self.min_plate_length = int(min_plate_length)
        self.max_plate_length = int(max_plate_length)
        self.require_alnum_mix = bool(require_alnum_mix)
        self._reader = reader

    def _get_reader(self) -> Any:
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(self.languages, gpu=self.gpu, verbose=False)
        return self._reader

    def read_plate(self, plate_image: Optional[np.ndarray]) -> Optional[OCRReading]:
        """Extract and validate a registration string from a preprocessed plate image."""
        if plate_image is None or plate_image.size == 0:
            return None

        reader = self._get_reader()
        raw_results = reader.readtext(
            plate_image,
            detail=1,
            allowlist=PLATE_ALLOWLIST,
        )
        if not raw_results:
            return None

        ordered = _sort_ocr_chunks(raw_results)
        raw_chunks: list[str] = []
        weighted_conf_sum = 0.0
        total_chars = 0

        for _, text, conf in ordered:
            cleaned_chunk = normalize_plate_text(str(text))
            if not cleaned_chunk:
                continue
            raw_chunks.append(str(text))
            char_len = len(cleaned_chunk)
            weighted_conf_sum += float(conf) * char_len
            total_chars += char_len

        if total_chars == 0:
            return None

        normalized = normalize_plate_text("".join(raw_chunks))
        avg_conf = weighted_conf_sum / total_chars

        if avg_conf < self.min_confidence:
            return None
        if not is_valid_plate_text(
            normalized,
            min_length=self.min_plate_length,
            max_length=self.max_plate_length,
            require_alnum_mix=self.require_alnum_mix,
        ):
            return None

        return OCRReading(
            raw_text=" ".join(raw_chunks),
            normalized_text=normalized,
            confidence=avg_conf,
        )


@dataclass
class _TrackPlateState:
    current_candidate: Optional[str] = None
    consecutive_count: int = 0
    confidences: list[float] = field(default_factory=list)
    confirmed_plate: Optional[str] = None
    event_emitted: bool = False


@dataclass(frozen=True)
class ConfirmationResult:
    """Outcome of recording one sampled OCR observation for a tracked vehicle."""

    confirmed: bool
    duplicate_suppressed: bool
    plate_text: Optional[str]
    confidence: float
    consecutive_count: int


class PlateConfirmationTracker:
    """Confirms a vehicle plate across consecutive sampled observations and prevents duplicates."""

    def __init__(self, min_confirmations: int = 3) -> None:
        if min_confirmations < 1:
            raise ValueError(f"min_confirmations must be >= 1, got {min_confirmations}")
        self.min_confirmations = int(min_confirmations)
        self._states: dict[int, _TrackPlateState] = {}

    def get_confirmed_plate(self, track_id: int) -> Optional[str]:
        """Return the confirmed plate text for ``track_id`` if already confirmed."""
        state = self._states.get(track_id)
        return state.confirmed_plate if state is not None else None

    def get_confirmed_confidence(self, track_id: int) -> Optional[float]:
        """Return the mean OCR confidence for a confirmed ``track_id``."""
        state = self._states.get(track_id)
        if state is None or state.confirmed_plate is None or not state.confidences:
            return None
        return sum(state.confidences) / len(state.confidences)

    def has_emitted_event(self, track_id: int) -> bool:
        """Return True if a review event has already been generated for ``track_id``."""
        state = self._states.get(track_id)
        return bool(state is not None and state.event_emitted)

    def record_observation(
        self,
        track_id: int,
        plate_text: Optional[str],
        ocr_confidence: float = 0.0,
        *,
        is_ambiguous: bool = False,
    ) -> ConfirmationResult:
        """Record a sampled OCR observation for ``track_id``.

        Requires ``min_confirmations`` consecutive matching valid observations.
        Ambiguous, unreadable (``None``/empty), or mismatching observations reset
        the consecutive confirmation streak. Once confirmed, subsequent observations
        for the same ``track_id`` are suppressed as duplicates.
        """
        state = self._states.setdefault(track_id, _TrackPlateState())

        if state.event_emitted:
            return ConfirmationResult(
                confirmed=False,
                duplicate_suppressed=True,
                plate_text=state.confirmed_plate,
                confidence=0.0,
                consecutive_count=state.consecutive_count,
            )

        normalized = normalize_plate_text(plate_text) if plate_text else ""
        if is_ambiguous or not normalized:
            state.current_candidate = None
            state.consecutive_count = 0
            state.confidences.clear()
            return ConfirmationResult(
                confirmed=False,
                duplicate_suppressed=False,
                plate_text=None,
                confidence=0.0,
                consecutive_count=0,
            )

        if normalized == state.current_candidate:
            state.consecutive_count += 1
            state.confidences.append(float(ocr_confidence))
        else:
            state.current_candidate = normalized
            state.consecutive_count = 1
            state.confidences = [float(ocr_confidence)]

        if state.consecutive_count >= self.min_confirmations:
            state.confirmed_plate = normalized
            state.event_emitted = True
            mean_conf = sum(state.confidences) / len(state.confidences)
            return ConfirmationResult(
                confirmed=True,
                duplicate_suppressed=False,
                plate_text=normalized,
                confidence=mean_conf,
                consecutive_count=state.consecutive_count,
            )

        return ConfirmationResult(
            confirmed=False,
            duplicate_suppressed=False,
            plate_text=normalized,
            confidence=float(ocr_confidence),
            consecutive_count=state.consecutive_count,
        )
