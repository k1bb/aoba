"""Pytest path configuration ensuring `src/aoba` is importable without prior `pip install -e .`."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
import torch

if sys.platform == "darwin" and os.environ.get("AOBA_ALLOW_MPS_TESTS") != "1":
    _orig_mps_avail = torch.backends.mps.is_available
    _orig_mps_built = torch.backends.mps.is_built

    def _mps_disabled() -> bool:
        return False

    def _mps_built_disabled() -> bool:
        return False

    _mps_disabled.__wrapped__ = getattr(_orig_mps_avail, "__wrapped__", _orig_mps_avail)  # type: ignore[attr-defined]
    _mps_built_disabled.__wrapped__ = getattr(_orig_mps_built, "__wrapped__", _orig_mps_built)  # type: ignore[attr-defined]
    torch.backends.mps.is_available = _mps_disabled  # type: ignore[method-assign]
    torch.backends.mps.is_built = _mps_built_disabled  # type: ignore[method-assign]

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


@pytest.fixture
def device() -> str:
    """Return the active test compute device (`cpu`, or `cuda`/`mps` when available)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@pytest.fixture
def dev(device: str) -> torch.device:
    """Return `torch.device` for tests parameterized by `dev`."""
    return torch.device(device)
