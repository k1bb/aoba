"""PEP 517 build backend wrapper around ``setuptools.build_meta``.

Cloudflare Pages' Build System v3 automatically executes ``pip install .`` whenever a root
``pyproject.toml`` is present—even when ``SKIP_DEPENDENCY_INSTALL=true`` is configured in the
Pages project settings. For the static AOBA ESM textbook site (``CF_PAGES=1``), installing the
full GPU Earth System Model runtime (PyTorch + CUDA 13 + SciPy + NetCDF4 + Matplotlib, ~2.7 GB)
wastes ~4–5 minutes of build time on packages never imported by ``scripts/build_textbook_site.py``.

Behavior:
  - Normal environments (local Mac, Linux, Earth Simulator ES4, CI, wheel builds):
    100% transparent passthrough to ``setuptools.build_meta`` with all ``[project].dependencies``.
  - Cloudflare Pages build container (``CF_PAGES=1`` / ``WORKERS_CI=1`` / ``SKIP_DEPENDENCY_INSTALL``):
    Replaces ``Requires-Dist:`` in generated dist-info / wheel ``METADATA`` with only the
    lightweight pure-Python Markdown parser (``markdown-it-py`` + ``mdurl``, ~110 KB total),
    allowing ``pip install .`` to complete in ~2 seconds.
"""
from __future__ import annotations

import os
from pathlib import Path
import zipfile

from setuptools import build_meta as _orig
from setuptools.build_meta import *  # noqa: F401,F403

_TEXTBOOK_ONLY_REQUIRES = (
    "Requires-Dist: mdurl>=0.1,<1.0",
    "Requires-Dist: markdown-it-py>=3.0,<4.0",
)


def _is_cloudflare_pages_textbook_build() -> bool:
    if os.environ.get("AOBA_FULL_DEPS") == "1":
        return False
    return (
        os.environ.get("CF_PAGES") == "1"
        or os.environ.get("WORKERS_CI") == "1"
        or os.environ.get("SKIP_DEPENDENCY_INSTALL", "").strip().lower() in ("1", "true")
        or os.environ.get("AOBA_TEXTBOOK_BUILD_ONLY") == "1"
    )


def _rewrite_metadata_text(raw_metadata: str) -> str:
    lines = raw_metadata.splitlines()
    kept: list[str] = []
    inserted = False
    for ln in lines:
        if ln.startswith("Requires-Dist:"):
            if not inserted:
                kept.extend(_TEXTBOOK_ONLY_REQUIRES)
                inserted = True
            continue
        kept.append(ln)
    if not inserted:
        try:
            sep_idx = kept.index("")
            kept[sep_idx:sep_idx] = list(_TEXTBOOK_ONLY_REQUIRES)
        except ValueError:
            kept.extend(_TEXTBOOK_ONLY_REQUIRES)
    return "\n".join(kept) + "\n"


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: dict | None = None,
) -> str:
    dist_info_name = _orig.prepare_metadata_for_build_wheel(metadata_directory, config_settings)
    if _is_cloudflare_pages_textbook_build():
        meta_path = Path(metadata_directory) / dist_info_name / "METADATA"
        if meta_path.is_file():
            meta_path.write_text(
                _rewrite_metadata_text(meta_path.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
    return dist_info_name


def build_wheel(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    whl_name = _orig.build_wheel(wheel_directory, config_settings, metadata_directory)
    if _is_cloudflare_pages_textbook_build():
        whl_path = Path(wheel_directory) / whl_name
        if whl_path.is_file():
            tmp_whl = whl_path.with_suffix(".whl.tmp")
            with zipfile.ZipFile(whl_path, "r") as zin, zipfile.ZipFile(
                tmp_whl, "w", compression=zipfile.ZIP_DEFLATED
            ) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename.endswith(".dist-info/METADATA"):
                        data = _rewrite_metadata_text(data.decode("utf-8")).encode("utf-8")
                    zout.writestr(item, data)
            tmp_whl.replace(whl_path)
    return whl_name
