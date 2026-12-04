#!/usr/bin/env python3
"""Backward-compatibility shim delegating to `scripts/run_aoba.py`."""

from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import run_aoba as _run_aoba

for _k, _v in _run_aoba.__dict__.items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

if __name__ == "__main__":
    _run_aoba.main()
