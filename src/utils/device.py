"""Automatic hardware device selection for CUDA, Apple MPS, and CPU."""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def is_cuda_available() -> bool:
    """Return True if a CUDA-capable GPU is available to PyTorch."""
    return bool(torch.cuda.is_available())


def is_mps_available() -> bool:
    """Return True if Apple Metal Performance Shaders (MPS) is available."""
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    return bool(mps_backend.is_available())


def resolve_device(preferred: Optional[str] = None) -> str:
    """Select the compute device using priority: CUDA -> Apple MPS -> CPU.

    Args:
        preferred: Optional explicit device override (e.g. ``"cuda"``,
            ``"cuda:0"``, ``"mps"``, ``"cpu"``, or ``"auto"``). When ``None``
            or ``"auto"``, selects the best available accelerator.

    Returns:
        Normalized PyTorch/Ultralytics device string.

    Raises:
        ValueError: If an unsupported device string is requested, or an
            explicitly requested accelerator is unavailable.
    """
    if preferred is not None:
        normalized = preferred.strip().lower()
        if normalized and normalized != "auto":
            if normalized == "cpu":
                return "cpu"
            if normalized == "mps":
                if not is_mps_available():
                    raise ValueError(
                        "Requested device 'mps', but Apple MPS is not available on this host."
                    )
                return "mps"
            if normalized == "cuda" or normalized.startswith("cuda:") or normalized.isdigit():
                if not is_cuda_available():
                    raise ValueError(
                        f"Requested device '{preferred}', but CUDA is not available on this host."
                    )
                return "cuda" if normalized == "cuda" else normalized
            raise ValueError(f"Unsupported device specification: '{preferred}'.")

    if is_cuda_available():
        return "cuda"
    if is_mps_available():
        return "mps"
    return "cpu"


def is_cuda_device(device: str) -> bool:
    """Return True if the resolved device string targets a CUDA GPU."""
    normalized = device.strip().lower()
    return normalized == "cuda" or normalized.startswith("cuda:") or normalized.isdigit()


def describe_device(device: str) -> str:
    """Return a human-readable description of the active compute device."""
    if is_cuda_device(device) and is_cuda_available():
        idx = 0
        if ":" in device:
            try:
                idx = int(device.split(":", 1)[1])
            except ValueError:
                idx = 0
        elif device.isdigit():
            idx = int(device)
        name = torch.cuda.get_device_name(idx)
        return f"{device} ({name})"
    if device == "mps":
        return "mps (Apple Metal Performance Shaders)"
    return "cpu"
