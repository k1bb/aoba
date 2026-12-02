"""Pytest path configuration ensuring `src/aoba` is importable without prior `pip install -e .`."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
import torch

if sys.platform == "darwin" and os.environ.get("AOBA_ALLOW_MPS_TESTS") != "1":
    torch.backends.mps.is_available = lambda: False  # type: ignore[method-assign]
    torch.backends.mps.is_built = lambda: False  # type: ignore[method-assign]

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
