#!/usr/bin/env python3
"""Tests for graceful immediate stop-with-restart, enhanced AGCM Zarr/offset, standalone OGCM mode, and Studio JS syntax."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import zarr

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from aoba import (  # noqa: E402
    AOBAConfig,
    default_config_dict,
    default_toml_path,
    export_aoba_snapshot_xarray,
    init_aoba_model,
    save_aoba_toml,
    step_aoba_model,
)
from aoba.ocean_prescribed import init_prescribed_ocean_state, step_prescribed_ocean  # noqa: E402


def test_studio_html_script_syntax_with_node() -> None:
    """Verify inline <script> inside AOBA Studio HTML parses with zero JavaScript syntax errors."""
    if not shutil.which("node"):
        return
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    from aoba_config_gui import create_gui_server

    server = create_gui_server(default_toml_path(), host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()

    scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html)
    assert len(scripts) >= 1
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8") as js_f:
        js_f.write("\n".join(scripts))
        js_f.flush()
        proc = subprocess.run(["node", "--check", js_f.name], capture_output=True, text=True)
    assert proc.returncode == 0, f"Studio inline JS syntax error: {proc.stderr}"


def test_graceful_stop_now_writes_mid_step_restart_and_resumes() -> None:
    """Verify STOP_NOW (and GUI immediate-stop flow) exits cleanly, writes restart_mid.pt, and resumes."""
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_dir = tmp / "run_stop_test"
        out_dir.mkdir()
        cfg = default_config_dict()
        cfg["grid"].update({
            "glevel": 1, "nz": 8, "z_top": 24000.0, "z_sponge_base": 18000.0,
            "crm_nx": 2, "crm_ny": 1, "dt_host": 1800.0, "n_crm_dyn_substeps": 4,
        })
        cfg["forcing"].update({
            "use_earth2014": False,
            "rad_scheme": "four_band",
            "microphysics_scheme": "one_moment",
            "enable_crm_self_distill": False,
            "enable_rad_self_distill": False,
            "ocean_mode": "ekman_sw",
            "ocean_glevel": 0,
            "enable_ocean_bgc": False,
            "enable_river_routing": False,
            "enable_land_carbon": False,
            "enable_land_nitrogen": False,
            "enable_lightning": False,
            "enable_red_sprites": False,
            "enable_seaice_evp_itd": False,
            "enable_maml_subgrid_topo": False,
            "enable_maml_wetlands_lakes": False,
            "enable_dynamic_lakes": False,
            "enable_wave_coupling": False,
            "enable_water_isotopes": False,
            "enable_natural_aerosols": False,
            "enable_dust": False,
            "o3_mode": "latitude_seasonal",
        })
        cfg["output"].update({
            "out_dir": str(out_dir),
            "years": 1,
            "days_per_year": 4.0,
            "restart_monthly": True,
            "cmip7_output_enabled": False,
            "snapshots_enabled": False,
        })
        toml_p = tmp / "stop_cfg.toml"
        save_aoba_toml(cfg, toml_p)

        # Pre-seed STOP_NOW so step 1 cleanly triggers immediate graceful stop & saves restart_mid.pt
        (out_dir / "STOP_NOW").touch()
        env = os.environ.copy()
        env["PYTHONPATH"] = _SRC_DIR
        p1 = subprocess.run(
            [py, "-u", str(_REPO_ROOT / "scripts" / "run_aoba.py"), "--config", str(toml_p), "--device", "cpu"],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert p1.returncode == 0, f"STOP_NOW run failed:\n{p1.stdout}\n{p1.stderr}"
        assert "Graceful immediate stop" in p1.stdout
        mid_pt = out_dir / "year_0001" / "restart_mid.pt"
        assert mid_pt.exists(), "restart_mid.pt was not written on STOP_NOW"
        ck = torch.load(mid_pt, map_location="cpu", weights_only=False)
        assert int(ck["resume_step_in_yr"]) >= 1
        assert not (out_dir / "STOP_NOW").exists()

        # Resume without --no-resume and complete the 4-day year seamlessly
        p2 = subprocess.run(
            [py, "-u", str(_REPO_ROOT / "scripts" / "run_aoba.py"), "--config", str(toml_p), "--device", "cpu"],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert p2.returncode == 0, f"Resume after STOP_NOW failed:\n{p2.stdout}\n{p2.stderr}"
        assert "Resuming mid-year from" in p2.stdout
        assert (out_dir / "year_0001" / "_COMPLETE").exists()
        assert (out_dir / "year_0001" / "restart.pt").exists()
        assert not mid_pt.exists()


def test_agcm_prescribed_ocean_from_aoba_zarr_and_sst_offset() -> None:
    """Verify AGCM mode loads AOBA monthly.zarr ocean SST/SIC, wraps 12-month cycle, and applies +4K offset."""
    cfg = AOBAConfig(
        glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0,
        ocean_mode="prescribed_sst", ocean_glevel=0, use_earth2014=False,
        rad_scheme="four_band", microphysics_scheme="one_moment",
        enable_crm_self_distill=False, enable_rad_self_distill=False,
        enable_ocean_bgc=False, enable_seaice_evp_itd=False, o3_mode="latitude_seasonal",
    )
    model = init_aoba_model(cfg, device="cpu")
    lat_deg = np.rad2deg(model.mesh.lat_cell.numpy()).astype(np.float32)
    lon_deg = np.rad2deg(model.mesh.lon_cell.numpy()).astype(np.float32)
    nc = model.mesh.n_cells
    n_t = 12
    # Warm open tropics (~300 K) and freezing polar cell (< 271.5 K)
    sst_base = np.broadcast_to((270.0 + 30.0 * np.cos(np.deg2rad(lat_deg)) ** 2)[None, :], (n_t, nc)).copy()
    sic_pct = np.where(sst_base <= 271.5, 90.0, 0.0).astype(np.float32)
    t_days = (np.arange(n_t, dtype=np.float64) + 0.5) * (365.2425 / 12.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "coupled_ref"
        z_path = run_dir / "year_0001" / "monthly.zarr"
        z_path.parent.mkdir(parents=True)
        ds = xr.Dataset(
            data_vars={
                "t_ocean_ml": (("time", "n_cell"), sst_base),
                "siconc": (("time", "n_cell"), sic_pct),
                "surf_type": (("n_cell",), model.mesh.surf_type.numpy()),
            },
            coords={"time": t_days, "lat_cell": ("n_cell", lat_deg), "lon_cell": ("n_cell", lon_deg)},
        )
        ds.to_zarr(z_path, mode="w", consolidated=False)

        po = init_prescribed_ocean_state(model.mesh, amip_sst_path=str(run_dir), device=torch.device("cpu"))
        assert "AOBA_Zarr" in po.source_desc and po.is_climatology

        step_prescribed_ocean(po, model.sfc, decimal_year=2000.99, sst_offset_k=0.0)
        t_eq_base = float(model.sfc.t_ocean_ml[model.mesh.lat_cell.abs() < 0.25].mean().item())
        step_prescribed_ocean(po, model.sfc, decimal_year=2001.00, sst_offset_k=4.0)
        t_eq_plus4 = float(model.sfc.t_ocean_ml[model.mesh.lat_cell.abs() < 0.25].mean().item())
        assert 3.5 <= (t_eq_plus4 - t_eq_base) <= 4.1


def test_standalone_ogcm_only_mode_step_and_sss_restoring() -> None:
    """Verify standalone ocean_mode='ogcm_only' steps 3D OGCM + EVP sea-ice + BGC with SSS restoring."""
    devs = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    for dev in devs:
        cfg = AOBAConfig(
            glevel=2,
            nz=8,
            crm_nx=2,
            crm_ny=1,
            crm_sfc_tiles=0,
            ocean_mode="ogcm_only",
            ocean_glevel=2,
            ocean_nz=8,
            ocean_grid_mode="bc",
            ocean_stride=1,
            ocean_bgc_stride=1,
            ogcm_sss_restore_days=30.0,
            enable_seaice_evp_itd=True,
            enable_ocean_bgc=True,
            enable_wave_coupling=True,
            use_earth2014=False,
            dt_host=900.0,
        )
        model = init_aoba_model(cfg, device=dev)
        assert model.ogcm is not None and model.prescribed_atmos is not None
        assert model.crm_distill is None and model.rad_distill is None

        s0 = model.ogcm.sal[0].clone()
        for _ in range(3):
            diag = step_aoba_model(model)
            assert np.isfinite(diag.global_mean_t_sfc_k)
        assert torch.isfinite(model.ogcm.temp).all()
        assert torch.isfinite(model.ogcm.sal).all()
        assert torch.isfinite(model.ogcm.eta).all()
        assert float((model.ogcm.sal[0] - s0).abs().max().item()) > 0.0
        ds = export_aoba_snapshot_xarray(model, include_2d=True, include_3d=True, include_subgrid_2d=False)
        assert "ocn_temp" in ds and "t_ocean_ml" in ds
