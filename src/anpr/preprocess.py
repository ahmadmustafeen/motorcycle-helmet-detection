"""OpenCV image cropping and preprocessing for license plate crops."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def crop_plate(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pad_ratio: float = 0.05,
) -> Optional[np.ndarray]:
    """Safely crop a license plate region from ``frame`` with small padding."""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    if bw <= 0 or bh <= 0:
        return None

    pad_x = int(bw * pad_ratio)
    pad_y = int(bh * pad_ratio)
    cx1 = max(0, int(x1) - pad_x)
    cy1 = max(0, int(y1) - pad_y)
    cx2 = min(w, int(x2) + pad_x)
    cy2 = min(h, int(y2) + pad_y)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2]


def preprocess_plate_crop(
    crop: Optional[np.ndarray],
    *,
    min_width: int = 24,
    min_height: int = 10,
    target_height: int = 72,
) -> Optional[np.ndarray]:
    """Preprocess a cropped license plate image to improve OCR legibility.

    Returns ``None`` when the crop is empty or below minimum readable dimensions.
    """
    if crop is None or crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    if cw < min_width or ch < min_height:
        return None

    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop

    if ch < target_height:
        scale = target_height / float(ch)
        new_w = max(1, int(round(cw * scale)))
        gray = cv2.resize(gray, (new_w, target_height), interpolation=cv2.INTER_CUBIC)

    # Apply adaptive contrast enhancement only on low-contrast / dim crops
    if float(np.std(gray)) < 35.0:
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(denoised)

    # Replicate border padding keeps edge plate characters cleanly inside OCR receptive fields
    padded = cv2.copyMakeBorder(gray, 8, 8, 10, 10, cv2.BORDER_REPLICATE)
    return padded
