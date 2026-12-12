"""Tests for AOBA version metadata and Zarr/TOML output provenance."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib

import numpy as np
import xarray as xr

import aoba
from aoba._version import __version__, get_aoba_provenance
from aoba.coupled_model import AOBAConfig, init_aoba_model
from aoba.io_zarr import (
    append_zarr,
    build_output_provenance_attrs,
    export_aoba_snapshot_xarray,
    load_zarr,
    save_zarr,
    write_run_provenance_toml,
)
from aoba.params import load_aoba_toml


def test_version_matches_pyproject() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert data["project"]["version"] == "1.1.4"
    assert aoba.__version__ == "1.1.4"
    assert __version__ == "1.1.4"


def test_git_provenance_and_non_git_fallback(tmp_path: Path) -> None:
    prov = get_aoba_provenance(refresh=True)
    assert prov["aoba_version"] == "1.1.4"
    assert isinstance(prov["git_commit"], str)
    assert re.fullmatch(r"[0-9a-f]{40}", prov["git_commit"]) is not None
    assert isinstance(prov["git_commit_short"], str) and len(prov["git_commit_short"]) >= 7
    assert isinstance(prov["git_branch"], str) and len(prov["git_branch"]) > 0
    assert isinstance(prov["git_dirty"], bool)

    # Non-git directory outside any repository (test via /tmp or isolated subdir with GIT_CEILING_DIRECTORIES)
    fallback = get_aoba_provenance(Path("/nonexistent_aoba_repo_for_fallback_test"), refresh=True)
    assert fallback["aoba_version"] == "1.1.4"
    assert fallback["git_commit"] == "unknown"
    assert fallback["git_commit_short"] == "unknown"
    assert fallback["git_branch"] == "unknown"
    assert fallback["git_dirty"] is False


def test_save_and_append_zarr_embed_provenance_attrs(tmp_path: Path) -> None:
    store = tmp_path / "hist.zarr"
    ds0 = xr.Dataset(
        {"t_sfc": (("time", "n_cell"), np.full((1, 4), 288.0, dtype=np.float32))},
        coords={"time": ("time", np.array([0.0], dtype=np.float64))},
    )
    save_zarr(ds0, store, overwrite=True)

    ds1 = xr.Dataset(
        {"t_sfc": (("time", "n_cell"), np.full((1, 4), 289.0, dtype=np.float32))},
        coords={"time": ("time", np.array([1.0], dtype=np.float64))},
    )
    append_zarr(ds1, store)

    opened = load_zarr(store)
    assert opened.attrs["aoba_version"] == "1.1.4"
    assert isinstance(opened.attrs["git_commit"], str) and len(opened.attrs["git_commit"]) >= 7
    assert "git_branch" in opened.attrs
    assert "git_dirty" in opened.attrs
    assert "created_utc" in opened.attrs


def test_snapshot_zarr_and_resolved_toml_provenance(tmp_path: Path) -> None:
    cfg = AOBAConfig(
        glevel=2,
        nz=16,
        ocean_mode="ekman_sw",
        ocean_glevel=0,
        enable_superparam=True,
        crm_nx=2,
        crm_ny=1,
        crm_sfc_tiles=0,
        use_earth2014=False,
        co2_ppmv=315.0,
    )
    model = init_aoba_model(cfg, device="cpu")
    ds = export_aoba_snapshot_xarray(model)
    zpath = tmp_path / "snap.zarr"
    save_zarr(ds, zpath, overwrite=True)

    opened = load_zarr(zpath)
    assert opened.attrs["aoba_version"] == "1.1.4"
    assert re.fullmatch(r"[0-9a-f]{40}", str(opened.attrs["git_commit"])) is not None
    parsed_cfg = json.loads(opened.attrs["config_json"])
    assert parsed_cfg["grid"]["glevel"] == 2
    assert parsed_cfg["forcing"]["co2_ppmv"] == 315.0
    assert "hardware_key" in opened.attrs

    toml_path = write_run_provenance_toml(tmp_path, cfg, device="cpu")
    raw_text = toml_path.read_text(encoding="utf-8")
    assert "# aoba_version = 1.1.4" in raw_text
    assert "# git_commit = " in raw_text
    loaded = load_aoba_toml(toml_path)
    assert loaded["grid"]["glevel"] == 2
    assert loaded["forcing"]["co2_ppmv"] == 315.0
    assert build_output_provenance_attrs(cfg, device="cpu")["aoba_version"] == "1.1.4"
