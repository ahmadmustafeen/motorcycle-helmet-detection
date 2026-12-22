"""Tests for hardware device auto-selection (CUDA -> MPS -> CPU)."""

from __future__ import annotations

import pytest
import torch

from src.utils.device import describe_device, is_cuda_device, resolve_device


def test_resolve_device_priority_cuda_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.utils.device.is_cuda_available", lambda: True)
    monkeypatch.setattr("src.utils.device.is_mps_available", lambda: True)
    assert resolve_device() == "cuda"
    assert resolve_device("auto") == "cuda"


def test_resolve_device_priority_mps_second(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.utils.device.is_cuda_available", lambda: False)
    monkeypatch.setattr("src.utils.device.is_mps_available", lambda: True)
    assert resolve_device() == "mps"


def test_resolve_device_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.utils.device.is_cuda_available", lambda: False)
    monkeypatch.setattr("src.utils.device.is_mps_available", lambda: False)
    assert resolve_device() == "cpu"


def test_resolve_device_explicit_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.utils.device.is_cuda_available", lambda: False)
    monkeypatch.setattr("src.utils.device.is_mps_available", lambda: False)

    assert resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="CUDA is not available"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="Apple MPS is not available"):
        resolve_device("mps")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")


def test_real_host_device_compatibility() -> None:
    """Verify resolve_device works with real PyTorch on this host (GPU/CPU)."""
    resolved = resolve_device("auto")
    assert resolved in {"cuda", "mps", "cpu"}
    if torch.cuda.is_available():
        assert resolved == "cuda"
        assert is_cuda_device(resolved)
        tensor = torch.zeros((2, 2), device="cuda")
        assert tensor.device.type == "cuda"
    cpu_tensor = torch.zeros((2, 2), device="cpu")
    assert cpu_tensor.device.type == "cpu"
    assert isinstance(describe_device(resolved), str)
