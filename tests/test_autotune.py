"""Verification suite for AOBA's hardware autotuner, O(1) dispatch overrides, and AsyncZarrWriter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]
import torch
import xarray as xr

from aoba.autotune import (
    AUTOTUNE_SCHEMA_VERSION,
    _bench_candidates,
    clear_autotune_cache,
    format_autotune_summary,
    get_autotune_path,
    get_hardware_key,
    get_tuned_block_size,
    get_tuned_flag,
    load_autotune_config,
    override_autotune_config,
    run_autotune,
    save_autotune_config,
)
from aoba.io_zarr import AsyncZarrWriter, load_zarr
from aoba.runtime import (
    HardwareProfile,
    apply_runtime_tuning,
    clear_ogcm_transient_workspaces,
    compute_optimal_chunks,
    maybe_cuda_compile,
    maybe_reclaim_device_cache,
    resolve_runtime_chunks,
)


if pytest is not None:

    @pytest.fixture(autouse=True)
    def _isolated_autotune_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        """Isolate `AOBA_CACHE_DIR` and reset the in-memory O(1) cache for every test."""
        monkeypatch.setenv("AOBA_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("AOBA_DISABLE_AUTOTUNE", raising=False)
        clear_autotune_cache()
        yield
        clear_autotune_cache()


def test_hardware_key_and_json_roundtrip() -> None:
    key = get_hardware_key("cpu")
    assert key.startswith("cpu_")
    p = get_autotune_path("cpu")
    assert p.name == f"{key}.json"
    assert p.parent.name == "autotune"

    cfg = {
        "schema_version": AUTOTUNE_SCHEMA_VERSION,
        "hardware_key": key,
        "block_sizes": {"rad_ckd_col": 64, "crm_mynn_col": 256, "bad_val": 999},
        "flags": {"ossp_amp_dtype": "bf16", "chunk_mem_frac": 0.60, "enable_torch_compile": False},
        "probes": {},
    }
    saved = save_autotune_config(cfg, "cpu")
    assert saved == p and saved.is_file()

    clear_autotune_cache()
    loaded = load_autotune_config("cpu")
    assert loaded is not None
    assert loaded["block_sizes"] == {"rad_ckd_col": 64, "crm_mynn_col": 256}
    assert get_tuned_block_size("rad_ckd_col", 128, "cpu") == 64
    assert get_tuned_block_size("crm_mynn_col", 128, "cpu") == 256
    assert get_tuned_block_size("unset_kernel", 128, "cpu") == 128
    assert get_tuned_flag("ossp_amp_dtype", "fp32", "cpu") == "bf16"

    # Runtime integration: compute_optimal_chunks reflects tuned chunk_mem_frac
    hw = HardwareProfile("TestChip", "cpu", 0, 8, 8, 16.0, 4.0)
    chunks_tuned = compute_optimal_chunks(glevel=5, nz=64, crm_nx=16, crm_ny=1, hw=hw)
    with override_autotune_config({"schema_version": 1, "hardware_key": key, "block_sizes": {}, "flags": {"chunk_mem_frac": 0.30}}):
        chunks_tight = compute_optimal_chunks(glevel=5, nz=64, crm_nx=16, crm_ny=1, hw=hw)
    assert chunks_tuned["crm_col_chunk"] >= chunks_tight["crm_col_chunk"]

    def _dummy_fn(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    # enable_torch_compile=False respected even if called safely
    assert maybe_cuda_compile(_dummy_fn, device="cpu") is _dummy_fn


def test_compute_optimal_chunks_scales_with_device_capacity() -> None:
    """Verify resident-aware chunk sizing adapts strictly monotonically across Apple MPS and NVIDIA CUDA tiers."""
    mps_specs = [
        HardwareProfile("Apple M2", "mps", 10, 4, 8, 16.0, 12.0),
        HardwareProfile("Apple M1 Max", "mps", 32, 8, 10, 32.0, 25.0),
        HardwareProfile("Apple M4 Pro", "mps", 16, 8, 12, 48.0, 37.4),
        HardwareProfile("Apple M2 Ultra", "mps", 76, 16, 24, 128.0, 96.0),
    ]
    mps_res = [
        compute_optimal_chunks(6, 64, 32, 1, hw=hw, ocean_glevel=7, ocean_nz=64, ocean_mode="ogcm_3d")
        for hw in mps_specs
    ]
    # Tight 25 GB M1 Max stays bounded safely while 48 GB M4 Pro and 128 GB Ultra scale up strictly
    assert 1024 <= mps_res[1]["crm_col_chunk"] <= 4096
    assert 8192 <= mps_res[1]["rad_col_chunk"] <= 32768
    assert mps_res[0]["crm_col_chunk"] <= mps_res[1]["crm_col_chunk"] < mps_res[2]["crm_col_chunk"] < mps_res[3]["crm_col_chunk"]
    assert mps_res[0]["rad_col_chunk"] < mps_res[1]["rad_col_chunk"] < mps_res[2]["rad_col_chunk"] < mps_res[3]["rad_col_chunk"]

    cuda_specs = [
        HardwareProfile("NVIDIA RTX 4090", "cuda", 128, 8, 16, 64.0, 24.0),
        HardwareProfile("NVIDIA A100-SXM4-40GB", "cuda", 108, 16, 32, 256.0, 40.0),
        HardwareProfile("NVIDIA H100-80GB", "cuda", 132, 16, 32, 512.0, 80.0),
    ]
    cuda_res = [
        compute_optimal_chunks(6, 64, 32, 1, hw=hw, ocean_glevel=7, ocean_nz=64, ocean_mode="ogcm_3d")
        for hw in cuda_specs
    ]
    assert cuda_res[0]["crm_col_chunk"] <= cuda_res[1]["crm_col_chunk"] <= cuda_res[2]["crm_col_chunk"]
    assert cuda_res[0]["rad_col_chunk"] <= cuda_res[1]["rad_col_chunk"] <= cuda_res[2]["rad_col_chunk"]

    # Transient workspace clearing respects scope ('momentum' vs 'all') and never fails on CPU
    from aoba.kernels_ac_grid import _OGCM_BC_WS_CACHE
    from aoba.kernels_physics import _OGCM_FCT_WS_CACHE
    from aoba.ocean_ogcm import _OGCM_MOM_WS_CACHE

    k_bc = ("cpu", 0, "test_sentinel")
    k_mom = ("cpu", 0, False, 1, 1, 1, 1, torch.float32)
    k_fct = ("cpu", 0, 1, 1, 1, torch.float32)
    _OGCM_BC_WS_CACHE[k_bc] = {"sentinel": torch.empty(1)}
    _OGCM_MOM_WS_CACHE[k_mom] = {"sentinel": torch.empty(1)}
    _OGCM_FCT_WS_CACHE[k_fct] = {"sentinel": torch.empty(1)}
    try:
        n_mom = clear_ogcm_transient_workspaces("cpu", scope="momentum")
        assert n_mom >= 2
        assert k_bc not in _OGCM_BC_WS_CACHE and k_mom not in _OGCM_MOM_WS_CACHE
        assert k_fct in _OGCM_FCT_WS_CACHE
        n_all = clear_ogcm_transient_workspaces("cpu", scope="all")
        assert n_all >= 1 and k_fct not in _OGCM_FCT_WS_CACHE
        assert maybe_reclaim_device_cache("cpu") is False
    finally:
        _OGCM_BC_WS_CACHE.pop(k_bc, None)
        _OGCM_MOM_WS_CACHE.pop(k_mom, None)
        _OGCM_FCT_WS_CACHE.pop(k_fct, None)


def test_disable_autotune_env_and_corrupt_json_fallbacks(monkeypatch: Any = None) -> None:
    key = get_hardware_key("cpu")
    cfg = {
        "schema_version": AUTOTUNE_SCHEMA_VERSION,
        "hardware_key": key,
        "block_sizes": {"rad_ckd_col": 64},
        "flags": {"ossp_amp_dtype": "fp16"},
    }
    p = save_autotune_config(cfg, "cpu")

    # 1. AOBA_DISABLE_AUTOTUNE=1 bypasses valid JSON
    prev_disable = os.environ.get("AOBA_DISABLE_AUTOTUNE")
    try:
        if monkeypatch is not None:
            monkeypatch.setenv("AOBA_DISABLE_AUTOTUNE", "1")
        else:
            os.environ["AOBA_DISABLE_AUTOTUNE"] = "1"
        clear_autotune_cache()
        assert load_autotune_config("cpu") is None
        assert get_tuned_block_size("rad_ckd_col", 128, "cpu") == 128
        assert get_tuned_flag("ossp_amp_dtype", "fp32", "cpu") == "fp32"
    finally:
        if monkeypatch is not None:
            monkeypatch.delenv("AOBA_DISABLE_AUTOTUNE", raising=False)
        elif prev_disable is None:
            os.environ.pop("AOBA_DISABLE_AUTOTUNE", None)
        else:
            os.environ["AOBA_DISABLE_AUTOTUNE"] = prev_disable

    # 2. Corrupt JSON fails safely
    clear_autotune_cache()
    p.write_text("{corrupt json !!!", encoding="utf-8")
    assert load_autotune_config("cpu", reload=True) is None
    assert get_tuned_block_size("rad_ckd_col", 128, "cpu") == 128

    # 3. Wrong schema version or wrong hardware key ignored safely
    for bad in (
        {"schema_version": 999, "hardware_key": key, "block_sizes": {"rad_ckd_col": 64}, "flags": {}},
        {"schema_version": AUTOTUNE_SCHEMA_VERSION, "hardware_key": "other_chip", "block_sizes": {"rad_ckd_col": 64}, "flags": {}},
        ["not_a_dict"],
    ):
        clear_autotune_cache()
        p.write_text(json.dumps(bad), encoding="utf-8")
        assert load_autotune_config("cpu", reload=True) is None


def test_parity_verification_excludes_bad_and_nan_candidates() -> None:
    x = torch.linspace(1.0, 2.0, 1024)
    ref_fn = lambda: (x * 2.0,)
    cands = [
        ("fast_nan", lambda: (torch.full_like(x, float("nan")),), {"id": "nan"}),
        ("fast_wrong", lambda: (x * 3.5,), {"id": "wrong"}),
        ("valid_exact", lambda: (x * 2.0 + 1.0e-6,), {"id": "ok"}),
    ]
    chosen, info = _bench_candidates("unit_parity", cands, ref_fn, dev=torch.device("cpu"), atol=1.0e-4, rtol=1.0e-4)
    assert chosen == "valid_exact"
    assert info["meta"]["id"] == "ok"
    statuses = {c["candidate"]: c["status"] for c in info["candidates"]}
    assert statuses["fast_nan"] == "rejected"
    assert statuses["fast_wrong"] == "rejected"
    assert statuses["valid_exact"] == "ok"


def test_async_zarr_writer_roundtrip_and_error_propagation(tmp_path: Path) -> None:
    store = tmp_path / "async_out.zarr"
    ds0 = xr.Dataset(
        {"temp": (("time", "n_cell"), np.full((1, 4), 290.0, dtype=np.float32))},
        coords={"time": [0], "n_cell": [0, 1, 2, 3]},
    )
    ds1 = xr.Dataset(
        {"temp": (("time", "n_cell"), np.full((1, 4), 291.5, dtype=np.float32))},
        coords={"time": [1], "n_cell": [0, 1, 2, 3]},
    )
    with AsyncZarrWriter(max_pending=2) as writer:
        writer.submit_save(ds0, store, overwrite=True)
        writer.submit_append(ds1, store, append_dim="time")
        writer.flush()

    ds_read = load_zarr(store)
    assert ds_read.sizes["time"] == 2
    np.testing.assert_allclose(ds_read["temp"].values[1], 291.5)
    ds_read.close()

    # Background errors must propagate cleanly on flush/close
    bad_writer = AsyncZarrWriter()
    bad_writer.submit_save(ds0, tmp_path / "already_missing_dir" / ("\0invalid"), overwrite=True)
    try:
        bad_writer.flush()
    except Exception:
        pass
    else:
        raise AssertionError("Expected AsyncZarrWriter.flush() to raise on invalid path")
    bad_writer.close()


def test_run_autotune_end_to_end_and_setup_cli() -> None:
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = run_autotune(device=dev, force=True, verbose=True)
    assert cfg["schema_version"] == AUTOTUNE_SCHEMA_VERSION
    assert get_autotune_path(dev).is_file()
    if dev in ("mps", "cuda"):
        err_keys = [k for k in cfg["probes"] if k.endswith("_error")]
        assert not err_keys, f"GPU probes hit errors: { {k: cfg['probes'][k] for k in err_keys} }"
        assert cfg["probes"]["rad_ckd_col"]["best_ms"] is not None
        assert cfg["probes"]["rad_ckd_hd_col"]["best_ms"] is not None
        assert cfg["probes"]["crm_microphysics_2m_col"]["best_ms"] is not None
        assert cfg["probes"]["microphysics_6class_col"]["best_ms"] is not None
        assert cfg["probes"]["crm_mynn_col"]["best_ms"] is not None
        assert cfg["probes"]["crm_2d_rk3_nz64"]["best_ms"] is not None
        assert cfg["probes"]["crm_2d_fct_11"]["best_ms"] is not None
        assert cfg["probes"]["scvt_fct_advect"]["best_ms"] is not None
        assert cfg["probes"]["scvt_fast_cell_hevi"]["best_ms"] is not None
        assert cfg["probes"]["ocean_wave_swell_step"]["best_ms"] is not None
        assert cfg["probes"]["seaice_itd_advect_tend"]["best_ms"] is not None
        assert cfg["probes"]["kahan_add_elem"]["best_ms"] is not None
    summary = format_autotune_summary(cfg)
    assert "AOBA Autotune Summary" in summary

    # Cached fast path (force=False) returns immediately and populates apply_runtime_tuning
    cfg2 = run_autotune(device=dev, force=False, verbose=False)
    assert cfg2["hardware_key"] == cfg["hardware_key"]
    apply_runtime_tuning(dev)
    assert load_autotune_config(dev) is not None

    # Verify setup_aoba.py CLI advertises --autotune and --force-autotune
    setup_path = Path(__file__).resolve().parents[1] / "setup_aoba.py"
    out = subprocess.check_output([sys.executable, str(setup_path), "--help"], text=True)
    assert "--autotune" in out
    assert "--force-autotune" in out


def test_ossp_never_selects_fp16_on_mps_or_legacy_cache() -> None:
    """Verify `_get_ossp_amp_dtype` and `_probe_ossp_backend` never select unsafe IEEE fp16."""
    from aoba.autotune import _probe_ossp_backend
    from aoba.crm_self_distill import _get_ossp_amp_dtype

    with override_autotune_config({"schema_version": AUTOTUNE_SCHEMA_VERSION, "block_sizes": {}, "flags": {"ossp_amp_dtype": "fp16"}}):
        assert _get_ossp_amp_dtype(torch.device("cpu"), for_training=False) is None
        assert _get_ossp_amp_dtype(torch.device("mps"), for_training=False) is None
        assert _get_ossp_amp_dtype(torch.device("mps"), for_training=True) is None

    flags_cpu, _ = _probe_ossp_backend(torch.device("cpu"), hw_device_mem_gb=16.0)
    assert flags_cpu["ossp_amp_dtype"] == "fp32"
    if torch.backends.mps.is_available():
        flags_mps, _ = _probe_ossp_backend(torch.device("mps"), hw_device_mem_gb=25.0)
        assert flags_mps["ossp_amp_dtype"] in ("bf16", "fp32")
    elif torch.cuda.is_available():
        flags_cuda, _ = _probe_ossp_backend(torch.device("cuda"), hw_device_mem_gb=40.0)
        assert flags_cuda["ossp_amp_dtype"] in ("bf16", "fp32")


def test_resolve_runtime_chunks_autofills_and_clamps_cross_hardware() -> None:
    """Verify `crm_col_chunk=0` auto-scales across NVIDIA CUDA & Apple MPS while respecting tight caps."""
    from aoba.coupled_model import AOBAConfig, init_aoba_model

    assert AOBAConfig().crm_col_chunk == 0

    mps_m1 = HardwareProfile("Apple M1 Max", "mps", 32, 8, 10, 32.0, 25.0)
    mps_m4 = HardwareProfile("Apple M4 Pro", "mps", 16, 8, 12, 48.0, 37.4)
    cuda_a100 = HardwareProfile("NVIDIA A100-SXM4-40GB", "cuda", 108, 16, 32, 256.0, 39.5)
    cuda_h100 = HardwareProfile("NVIDIA H100-80GB", "cuda", 132, 16, 32, 512.0, 80.0)

    for hw, lo_crm in ((mps_m1, 1024), (mps_m4, 8192), (cuda_a100, 16384), (cuda_h100, 40960)):
        cfg = AOBAConfig(glevel=6, nz=64, crm_nx=32, crm_ny=1, ocean_glevel=7, ocean_nz=64, ocean_mode="ogcm_3d")
        opt = resolve_runtime_chunks(cfg, hw=hw)
        assert cfg.crm_col_chunk == opt["crm_col_chunk"] >= lo_crm
        assert cfg.rad_col_chunk > 0

    # Explicit huge cap must still clamp downward on tight Apple Silicon MPS (25 GB M1 Max)
    cfg_clamp = AOBAConfig(
        glevel=6, nz=64, crm_nx=32, crm_ny=1, crm_sfc_tiles=8, ocean_glevel=7, ocean_nz=64, ocean_mode="ogcm_3d",
        crm_col_chunk=49152, rad_col_chunk=65536,
    )
    opt_m1 = resolve_runtime_chunks(cfg_clamp, hw=mps_m1)
    assert cfg_clamp.crm_col_chunk == opt_m1["crm_col_chunk"] <= 4096
    assert cfg_clamp.rad_col_chunk == opt_m1["rad_col_chunk"] <= 32768

    cfg_clamp_3d = AOBAConfig(
        glevel=6, nz=64, crm_nx=40, crm_ny=40, crm_sfc_tiles=4, ocean_glevel=7, ocean_nz=64, ocean_mode="ogcm_3d",
        crm_col_chunk=49152, rad_col_chunk=65536,
    )
    opt_3d = resolve_runtime_chunks(cfg_clamp_3d, hw=mps_m1)
    assert cfg_clamp_3d.crm_col_chunk == opt_3d["crm_col_chunk"] <= 16384
    assert opt_3d["crm_col_chunk"] < 49152

    # Direct Python API `init_aoba_model` must also resolve `crm_col_chunk=0` automatically
    cfg_init = AOBAConfig(
        glevel=1, nz=8, crm_nx=2, crm_ny=1, ocean_glevel=0, ocean_nz=8, crm_sfc_tiles=0, use_earth2014=False,
    )
    model = init_aoba_model(cfg_init, device="cpu")
    assert model.cfg.crm_col_chunk > 0


def run_all_tests() -> None:
    """Execute all autotune & async Zarr verification tests in isolated temp caches."""
    tests = [
        ("test_hardware_key_and_json_roundtrip", lambda _tmp: test_hardware_key_and_json_roundtrip()),
        (
            "test_disable_autotune_env_and_corrupt_json_fallbacks",
            lambda _tmp: test_disable_autotune_env_and_corrupt_json_fallbacks(),
        ),
        (
            "test_parity_verification_excludes_bad_and_nan_candidates",
            lambda _tmp: test_parity_verification_excludes_bad_and_nan_candidates(),
        ),
        (
            "test_async_zarr_writer_roundtrip_and_error_propagation",
            lambda tmp: test_async_zarr_writer_roundtrip_and_error_propagation(tmp),
        ),
        (
            "test_compute_optimal_chunks_scales_with_device_capacity",
            lambda _tmp: test_compute_optimal_chunks_scales_with_device_capacity(),
        ),
        ("test_run_autotune_end_to_end_and_setup_cli", lambda _tmp: test_run_autotune_end_to_end_and_setup_cli()),
        ("test_ossp_never_selects_fp16_on_mps_or_legacy_cache", lambda _tmp: test_ossp_never_selects_fp16_on_mps_or_legacy_cache()),
        ("test_resolve_runtime_chunks_autofills_and_clamps_cross_hardware", lambda _tmp: test_resolve_runtime_chunks_autofills_and_clamps_cross_hardware()),
    ]
    prev_cache = os.environ.get("AOBA_CACHE_DIR")
    prev_disable = os.environ.get("AOBA_DISABLE_AUTOTUNE")
    try:
        for name, fn in tests:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                cache_dir = tmp_path / "cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                os.environ["AOBA_CACHE_DIR"] = str(cache_dir)
                os.environ.pop("AOBA_DISABLE_AUTOTUNE", None)
                clear_autotune_cache()
                try:
                    fn(tmp_path)
                    print(f"  [PASS] {name}", flush=True)
                finally:
                    clear_autotune_cache()
    finally:
        if prev_cache is None:
            os.environ.pop("AOBA_CACHE_DIR", None)
        else:
            os.environ["AOBA_CACHE_DIR"] = prev_cache
        if prev_disable is None:
            os.environ.pop("AOBA_DISABLE_AUTOTUNE", None)
        else:
            os.environ["AOBA_DISABLE_AUTOTUNE"] = prev_disable
        clear_autotune_cache()
    print("ALL AUTOTUNE & ASYNC ZARR TESTS PASSED!", flush=True)


if __name__ == "__main__":
    run_all_tests()
