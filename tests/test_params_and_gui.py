#!/usr/bin/env python3
"""Unit and integration tests for unified TOML registry, OutputConfig, and GUI server."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import xarray as xr

from aoba import (
    AOBAConfig,
    OutputConfig,
    build_configs_from_dict,
    constants as C,
    default_config_dict,
    default_toml_path,
    export_aoba_snapshot_xarray,
    init_aoba_model,
    load_aoba_toml,
    reset_default_parameters,
    save_aoba_toml,
)
from aoba import icesheet as _ice
from aoba import microphysics as _mp
from aoba import turbulence as _turb

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from aoba_config_gui import create_gui_server  # noqa: E402


def test_toml_roundtrip_and_module_sync() -> None:
    toml_p = default_toml_path()
    assert toml_p.exists(), f"Missing default TOML: {toml_p}"

    defaults = default_config_dict()
    loaded = load_aoba_toml(toml_p)
    assert len(defaults) == 25
    assert sum(len(v) for v in defaults.values()) == 570
    assert set(loaded.keys()) == set(defaults.keys())
    for sec in defaults:
        assert set(loaded[sec].keys()) == set(defaults[sec].keys()), f"Key mismatch in [{sec}]"

    try:
        custom = default_config_dict()
        custom["constants"]["cp_d"] = 1010.0
        custom["turbulence"]["tke_min"] = 2.5e-4
        custom["microphysics"]["qc_autoconv_thresh"] = 2.0e-3
        custom["microphysics"]["cloud_droplet_conc_cm3"] = 80.0
        custom["forcing"]["cloud_sw_inhomog"] = 0.78
        custom["icesheet_physics"]["rho_ice"] = 900.0
        custom["forcing"]["omega"] = C.OMEGA_EARTH * 0.5

        cfg, out_cfg = build_configs_from_dict(custom, apply_modules=True)
        assert isinstance(cfg, AOBAConfig)
        assert isinstance(out_cfg, OutputConfig)
        assert abs(cfg.omega - C.OMEGA_EARTH * 0.5) < 1e-12
        assert abs(cfg.cloud_sw_inhomog - 0.78) < 1e-12
        assert abs(C.CP_D - 1010.0) < 1e-9
        assert abs(C.CV_D - (1010.0 - C.R_D)) < 1e-9
        assert abs(_turb.TKE_MIN - 2.5e-4) < 1e-12
        assert abs(_turb._MYNN_METAL_CONSTS[17] - 2.5e-4) < 1e-12
        assert abs(_mp.QC_AUTOCONV_THRESH - 2.0e-3) < 1e-12
        assert abs(_mp._MP_METAL_CONSTS[16] - 2.0e-3) < 1e-12
        assert abs(_mp.CLOUD_DROPLET_CONC_CM3 - 80.0) < 1e-9
        assert abs(_mp._MP_METAL_CONSTS[51] - 80.0) < 1e-9
        assert abs(_ice.RHO_ICE - 900.0) < 1e-9
        assert abs(_ice.ISOSTASY_RATIO - 900.0 / _ice.RHO_MANTLE) < 1e-9
    finally:
        reset_default_parameters()

    assert abs(C.CP_D - 1004.64) < 1e-6
    assert abs(_turb.TKE_MIN - 1.0e-4) < 1e-12
    assert abs(_ice.RHO_ICE - 917.0) < 1e-9


def test_snapshot_variable_filtering() -> None:
    cfg = AOBAConfig(glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8, use_earth2014=False)
    model = init_aoba_model(cfg, device="cpu")

    ds_no3d = export_aoba_snapshot_xarray(model, include_2d=True, include_3d=False, include_subgrid_2d=True)
    assert "t_canopy" in ds_no3d and "lai_sub" in ds_no3d
    assert "temp" not in ds_no3d and "nz" not in ds_no3d.coords

    ds_only2d = export_aoba_snapshot_xarray(model, include_2d=True, include_3d=False, include_subgrid_2d=False)
    assert "t_canopy" in ds_only2d
    assert "temp" not in ds_only2d and "lai_sub" not in ds_only2d


def test_gui_server_endpoints() -> None:
    server = create_gui_server(default_toml_path(), host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "gridCanvas" in html and "globeT2" in html and "globeOLR" in html and "globeLAI" in html
        assert "rng-ocean-glevel" in html and "globeT2Stream" in html and "globePrecipStream" in html
        assert "hima-sun-offset" not in html
        assert "renderIdleGlobe" in html
        assert "lang-btn" in html and "toggleLang" in html and "tab-docs" in html and "renderMarkdownWithMath" in html
        assert "/assets/aoba_icon.png" in html and "aoba-header-icon" in html
        icon_bytes = urllib.request.urlopen(f"{base}/assets/aoba_icon.png").read()
        assert icon_bytes[:4] == b"\x89PNG"
        svg_txt = urllib.request.urlopen(f"{base}/assets/aoba_icon.svg").read().decode("utf-8")
        assert "<svg" in svg_txt and "othello-tile" in svg_txt
        icon_json = json.loads(urllib.request.urlopen(f"{base}/assets/aoba_icon.json").read().decode("utf-8"))
        assert icon_json["ok"] and 80 <= len(icon_json["cells"]) <= 95
        assert sum(c[2] for c in icon_json["cells"]) == 11

        for doc_k in ("formulation_ja", "formulation_en", "architecture_ja", "architecture_en", "readme_ja", "readme_en"):
            doc_resp = json.loads(urllib.request.urlopen(f"{base}/api/docs?name={doc_k}").read().decode("utf-8"))
            assert doc_resp["ok"] and len(doc_resp["markdown"]) > 200

        for g_lvl, exp_cells, exp_edges in ((0, 12, 30), (3, 642, 1920), (5, 10242, 30720)):
            m_resp = json.loads(urllib.request.urlopen(f"{base}/api/scvt_mesh?glevel={g_lvl}").read().decode("utf-8"))
            assert m_resp["ok"] and m_resp["n_cells"] == exp_cells and m_resp["n_edges"] == exp_edges
            assert len(m_resp["verts_on_cell_b64"]) > 0 and len(m_resp["surf_type_b64"]) > 0

        state = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
        assert state["param_count"] == 570
        assert "grid" in state["config"]
        assert state["config"]["grid"]["atmos_grid_mode"] == "ac"
        assert state["config"]["forcing"]["ocean_grid_mode"] == "bc"
        assert "sel-quick-atmos-grid" in html and "sel-quick-ocean-grid" in html
        assert 'id="rng-glevel" min="0" max="15"' in html and 'id="inp-grid-glevel" min="0" max="15"' in html
        assert 'id="inp-quick-ocean-stride"' in html and 'id="inp-quick-ocean-bgc-stride"' in html
        assert 'id="sel-quick-sp-mode"' in html and 'applyGCRMPreset' in html
        assert 'applyResolutionPreset' in html and 'ag6_og7_ossp' in html and 'ag5_og5_ossp' in html
        assert 'ag4_og7_spinup' in html and 'edu_light' in html
        assert 'setBgcEnabled' in html and 'applyScenarioPreset' in html and 'esm_ssp245' in html
        assert 'data-emis-driven="1"' in html
        import re as _re
        for btn_tag in _re.findall(r"<button\b[^>]*>", html):
            assert "linear-gradient" not in btn_tag, f"Flashy gradient button found: {btn_tag}"
        assert 'id="sel-quick-crm-sfc-share"' in html and 'id="sel-quick-crm-sfc-count"' in html
        assert 'id="global-template-bar"' not in html and 'id="full-preset-select"' not in html
        assert 'id="tab1-mode-seg"' in html and 'id="tab2-mode-seg"' not in html
        assert 'id="exec-boundary-detail"' in html and 'id="bgc-toggle-box"' in html
        assert html.count('data-bgc-state="on"') == 1 and html.count('data-bgc-state="off"') == 1
        assert "本番" not in html and "AG6 OG7 OSSP (標準)" in html
        assert 'value="ogcm_only"' in html and "applyStandaloneOGCMPreset" in html

        co2_cat = json.loads(urllib.request.urlopen(f"{base}/api/co2_catalog").read().decode("utf-8"))
        assert len(co2_cat["scenarios"]) >= 20

        o3_st = json.loads(urllib.request.urlopen(f"{base}/api/ozone_status").read().decode("utf-8"))
        assert "rcemip" in o3_st["modes"] and "latitude_seasonal" in o3_st["modes"]

        disc = json.loads(urllib.request.urlopen(f"{base}/api/runs/discover").read().decode("utf-8"))
        assert disc["ok"]

        # Modify glevel & omega via /api/toml and save to temp file via /api/save
        mod_cfg = state["config"]
        mod_cfg["grid"]["glevel"] = 4
        mod_cfg["forcing"]["omega"] = C.OMEGA_EARTH * 0.5
        req_toml = urllib.request.Request(
            f"{base}/api/toml",
            data=json.dumps({"config": mod_cfg}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        toml_resp = json.loads(urllib.request.urlopen(req_toml).read().decode("utf-8"))
        assert toml_resp["ok"] and toml_resp["modified_count"] == 2
        assert "glevel = 4" in toml_resp["toml_text"]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_toml = tmp / "custom_half_rot.toml"
            req_save = urllib.request.Request(
                f"{base}/api/save",
                data=json.dumps({"config": mod_cfg, "save_path": str(out_toml)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            save_resp = json.loads(urllib.request.urlopen(req_save).read().decode("utf-8"))
            assert save_resp["ok"] and out_toml.exists()
            reloaded = load_aoba_toml(out_toml)
            assert reloaded["grid"]["glevel"] == 4
            assert abs(reloaded["forcing"]["omega"] - C.OMEGA_EARTH * 0.5) < 1e-12

            # Launch micro CPU run via /api/run/start, wait for completion, and query /api/monitor/snapshot
            run_out = tmp / "gui_run_out"
            run_cfg = default_config_dict()
            run_cfg["grid"]["glevel"] = 0
            run_cfg["grid"]["nz"] = 8
            run_cfg["grid"]["z_top"] = 16000.0
            run_cfg["grid"]["z_sponge_base"] = 12000.0
            run_cfg["grid"]["crm_nx"] = 2
            run_cfg["grid"]["crm_ny"] = 1
            run_cfg["grid"]["dt_host"] = 600.0
            run_cfg["grid"]["n_crm_dyn_substeps"] = 2
            run_cfg["grid"]["rad_stride"] = 1
            run_cfg["forcing"]["use_earth2014"] = False
            run_cfg["forcing"]["ocean_glevel"] = 0
            run_cfg["forcing"]["ocean_nz"] = 8
            run_cfg["forcing"]["crm_sfc_tiles"] = 0
            run_cfg["forcing"]["rad_scheme"] = "four_band"
            run_cfg["forcing"]["enable_crm_self_distill"] = False
            run_cfg["forcing"]["enable_rad_self_distill"] = False
            run_cfg["output"]["out_dir"] = str(run_out)
            run_cfg["output"]["years"] = 1
            run_cfg["output"]["days_per_year"] = 0.08333333333333333

            req_start = urllib.request.Request(
                f"{base}/api/run/start",
                data=json.dumps({"config": run_cfg, "device": "cpu", "no_resume": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            start_resp = json.loads(urllib.request.urlopen(req_start).read().decode("utf-8"))
            assert start_resp["ok"] and start_resp["pid"] > 0

            import time
            deadline = time.time() + 40.0
            while time.time() < deadline:
                st = json.loads(urllib.request.urlopen(f"{base}/api/runs/discover").read().decode("utf-8"))
                if not st["managed_run"]["running"]:
                    break
                time.sleep(0.4)
            assert not st["managed_run"]["running"] and st["managed_run"]["returncode"] == 0

            mon = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/monitor/snapshot?out_dir={run_out}&source=live"
                ).read().decode("utf-8")
            )
            assert mon["ok"] and mon["raster"] is not None
            assert mon["raster"]["width"] == 720 and mon["raster"]["height"] == 360
            assert len(mon["raster"]["t2_b64"]) > 1000
            assert len(mon["raster"]["ir_b64"]) > 1000
            assert len(mon["raster"]["precip_b64"]) > 1000
            assert len(mon["raster"]["sst_b64"]) > 1000
            assert len(mon["raster"]["ocn_spd_b64"]) > 1000
            assert len(mon["raster"]["lai_b64"]) > 1000
            assert len(mon["raster"]["hcan_b64"]) > 1000
            assert len(mon["raster"]["soilw_b64"]) > 1000
            assert mon["meta"]["source"] == "live_preview.npz"
            assert "Completed Year 0001" in mon["log_tail"]
            mon_unch = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/monitor/snapshot?out_dir={run_out}&source=live&if_mtime={mon['meta']['mtime']}"
                ).read().decode("utf-8")
            )
            assert mon_unch["unchanged"] is True
            assert mon_unch["managed_run"]["running"] is False
            assert "Completed Year 0001" in mon_unch["log_tail"]
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=2.0)


def test_runner_cli_with_custom_toml_cpu() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_dir = tmp / "run_out"
        cfg = default_config_dict()
        cfg["grid"]["glevel"] = 0
        cfg["grid"]["nz"] = 8
        cfg["grid"]["z_top"] = 16000.0
        cfg["grid"]["z_sponge_base"] = 12000.0
        cfg["grid"]["crm_nx"] = 2
        cfg["grid"]["crm_ny"] = 1
        cfg["grid"]["crm_dx"] = 8000.0
        cfg["grid"]["dt_host"] = 900.0
        cfg["grid"]["n_crm_dyn_substeps"] = 2
        cfg["grid"]["rad_stride"] = 1
        cfg["forcing"]["use_earth2014"] = False
        cfg["forcing"]["ocean_glevel"] = 0
        cfg["forcing"]["ocean_nz"] = 8
        cfg["forcing"]["crm_sfc_tiles"] = 0
        cfg["forcing"]["rad_scheme"] = "four_band"
        cfg["forcing"]["enable_crm_self_distill"] = False
        cfg["forcing"]["enable_rad_self_distill"] = False
        cfg["icesheet"]["enable_dynamic_icesheet"] = True
        cfg["output"]["out_dir"] = str(out_dir)
        cfg["output"]["years"] = 1
        cfg["output"]["days_per_year"] = 0.25  # 24 host steps (6 hours)
        cfg["output"]["zarr_dir_partition"] = "single"
        cfg["output"]["monthly_mean_periods_per_year"] = 2
        cfg["output"]["monthly_mean_sample_hours"] = 3.0
        cfg["output"]["monthly_mean_include_3d"] = False
        cfg["output"]["monthly_mean_include_subgrid_2d"] = True
        cfg["output"]["snapshots_periods_per_year"] = 2
        cfg["output"]["snapshots_include_subgrid_2d"] = False
        cfg["output"]["highfreq_enabled"] = True
        cfg["output"]["highfreq_interval_hours"] = 1.0
        cfg["output"]["highfreq_include_upper_air"] = True
        cfg["output"]["highfreq_upper_air_km"] = "5,15,25"

        cfg_path = tmp / "test_cfg.toml"
        save_aoba_toml(cfg, cfg_path)

        proc = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "run_aoba.py"),
                "--config",
                str(cfg_path),
                "--device",
                "cpu",
                "--no-resume",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Completed Year 0001 / 0001" in proc.stdout

        assert (out_dir / "mesh.zarr").exists()
        assert (out_dir / "monthly.zarr").exists()
        assert (out_dir / "snapshots.zarr").exists()
        assert (out_dir / "year_0001" / "_COMPLETE").exists()
        assert (out_dir / "year_0001" / "restart.pt").exists()

        ds_m = xr.open_zarr(out_dir / "monthly.zarr", consolidated=False)
        assert ds_m.sizes["time"] == 2
        assert "t_canopy" in ds_m and "lai_sub" in ds_m and "h_ice" in ds_m
        assert "temp" not in ds_m

        ds_s = xr.open_zarr(out_dir / "snapshots.zarr", consolidated=False)
        assert ds_s.sizes["time"] == 2
        assert "temp" in ds_s and "h_ice" in ds_s
        assert "lai_sub" not in ds_s

        assert (out_dir / "highfreq.zarr").exists()
        assert (out_dir / "zonal_waves.zarr").exists()
        ds_hf = xr.open_zarr(out_dir / "highfreq.zarr", consolidated=False)
        assert ds_hf.sizes["time"] == 6
        for k in ("precip_mm_day", "olr", "t2_k", "temp_hf", "u_hf", "v_hf", "w_hf"):
            assert k in ds_hf, f"Missing {k} in highfreq.zarr"
        ds_zw = xr.open_zarr(out_dir / "zonal_waves.zarr", consolidated=False)
        assert ds_zw.sizes["time"] == 6 and ds_zw.sizes["n_lat"] == 36
        for k in ("u_zm", "temp_zm", "uw_eddy_zm", "vw_eddy_zm", "vt_eddy_zm", "w_rms_zm", "du_ngwd_zm", "du_ogwd_zm"):
            assert k in ds_zw, f"Missing {k} in zonal_waves.zarr"
        assert "tau_ngwd_col" in ds_m and "tau_ogwd_col" in ds_m


def test_co2_forcing_modes_and_calendar() -> None:
    from aoba.calendar import AobaCalendar
    from aoba.co2_forcing import resolve_co2_series

    # 1. Constant mode
    s_const = resolve_co2_series(co2_mode="constant", co2_ppmv=315.0)
    assert not s_const.is_time_varying
    assert abs(s_const.evaluate(2025.0) - 315.0) < 1e-9

    # 2. Bundled/cached scenarios: CMIP5, CMIP6, NOAA Obs, and 800ka Paleo
    s_ssp = resolve_co2_series(co2_mode="scenario", co2_scenario="cmip6_ssp585")
    assert s_ssp.is_time_varying
    assert abs(s_ssp.evaluate(1850.0) - 284.317) < 0.05
    assert s_ssp.evaluate(2100.0) > 1100.0

    s_rcp = resolve_co2_series(co2_mode="scenario", co2_scenario="cmip5_rcp45")
    assert abs(s_rcp.evaluate(2050.0) - 486.5) < 1.0

    s_obs = resolve_co2_series(co2_mode="scenario", co2_scenario="obs_historical_noaa")
    assert s_obs.evaluate(2025.0) > 420.0

    s_paleo = resolve_co2_series(co2_mode="scenario", co2_scenario="paleo_antarctica_800ka")
    assert 170.0 < s_paleo.evaluate(-19050.0) < 220.0

    # 3. Negative BCE calendar parsing + decimal year + coupled model integration
    cal = AobaCalendar(start_date="-19050-03-20", calendar_type="noleap")
    assert cal.start_year == -19050 and abs(cal.decimal_year_at(0.0) - (-19050.0 + 78.0 / 365.0)) < 1e-3

    cfg = AOBAConfig(
        glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8, use_earth2014=False,
        co2_mode="scenario", co2_scenario="cmip6_ssp585", start_date="2050-01-01",
    )
    model = init_aoba_model(cfg, device="cpu")
    assert abs(model.current_co2_ppmv() - s_ssp.evaluate(2050.0)) < 0.1

    from aoba.prognostic_co2 import load_co2_emissions_csv
    for b_key, exp_range in (("esm_hist", (5.0, 12.0)), ("esm_ssp245", (2.0, 13.0)), ("esm_ssp585", (30.0, 38.0))):
        ser_b = load_co2_emissions_csv(f"bundled:{b_key}")
        yr_probe = 2000.0 if b_key == "esm_hist" else 2085.0
        assert exp_range[0] <= ser_b.evaluate(yr_probe) <= exp_range[1]

    # 4. Custom CSV mode
    with tempfile.TemporaryDirectory() as tmpdir:
        cpath = Path(tmpdir) / "custom_co2.csv"
        cpath.write_text("year,co2_ppmv\n2000,370.0\n2010,390.0\n", encoding="utf-8")
        s_csv = resolve_co2_series(co2_mode="csv", co2_csv_path=str(cpath))
        assert abs(s_csv.evaluate(2005.0) - 380.0) < 1e-9


def test_ozone_forcing_modes_and_high_top() -> None:
    import numpy as np
    import torch
    from aoba.ozone_forcing import resolve_ozone_provider
    from aoba.radiation import compute_four_band_radiation

    # 1. latitude_seasonal mode: poleward column increase + high-top stratosphere decay (down to 0.01 hPa)
    p_hpa = torch.tensor([1000.0, 500.0, 200.0, 50.0, 10.0, 1.0, 0.05, 0.01], dtype=torch.float32)
    pres_pa = (p_hpa * 100.0).unsqueeze(1).expand(-1, 3)  # [8, 3]
    lat_rad = torch.deg2rad(torch.tensor([0.0, 55.0, -55.0], dtype=torch.float32))

    prov_ls = resolve_ozone_provider("latitude_seasonal")
    vmr_apr = prov_ls.compute_vmr(pres_pa, lat_rad=lat_rad, doy=90.0)
    assert vmr_apr.shape == (8, 3)
    assert torch.isfinite(vmr_apr).all() and (vmr_apr >= 0.0).all()
    # High-top mesosphere (0.01 hPa) should decay well below the ~10 hPa peak
    assert vmr_apr[7, 0] < 0.2 * vmr_apr[4, 0]
    # NH spring (DOY 90) higher at 55N than 55S
    assert vmr_apr[3, 1] > vmr_apr[3, 2]

    # 2. External climatology mode with high-top extrapolation above table top (0.3 hPa -> 0.01 hPa)
    with tempfile.TemporaryDirectory() as tmpdir:
        o3_npz = Path(tmpdir) / "test_o3.npz"
        p_tbl = np.array([0.3, 1.0, 10.0, 50.0, 200.0, 1000.0], dtype=np.float32)
        lat_tbl = np.array([-90.0, 0.0, 90.0], dtype=np.float32)
        vmr_tbl = np.zeros((12, len(p_tbl), len(lat_tbl)), dtype=np.float32)
        vmr_tbl[:, 0, :] = 1.5e-6
        vmr_tbl[:, 1, :] = 6.0e-6
        vmr_tbl[:, 2, :] = 9.0e-6
        vmr_tbl[:, 3, :] = 2.0e-6
        vmr_tbl[:, 4, :] = 2.0e-7
        vmr_tbl[:, 5, :] = 3.0e-8
        np.savez(o3_npz, lat_deg=lat_tbl, p_hpa=p_tbl, vmr=vmr_tbl)

        prov_ext = resolve_ozone_provider("climatology", str(o3_npz))
        vmr_ext = prov_ext.compute_vmr(pres_pa, lat_rad=lat_rad, doy=15.0)
        assert vmr_ext.shape == (8, 3) and torch.isfinite(vmr_ext).all()
        assert vmr_ext[7, 0] < vmr_ext[5, 0]  # Decays smoothly above 0.3 hPa table top

    # 3. 9.6 um LW coupling reduces TOA OLR slightly
    nz = 8
    p_w = torch.linspace(100000.0, 100.0, nz + 1)
    p_c = 0.5 * (p_w[:-1] + p_w[1:])
    t_c = torch.linspace(290.0, 220.0, nz)
    t_w = torch.linspace(295.0, 220.0, nz + 1)
    dz = torch.full((nz,), 2000.0)
    rho = p_c / (287.04 * t_c)
    z0 = torch.zeros((nz, 1))
    rad_off = compute_four_band_radiation(
        p_c[:, None], p_w[:, None], t_c[:, None], t_w[:, None], dz[:, None], rho[:, None],
        z0 + 1e-3, z0, z0, torch.tensor([295.0]), torch.tensor([0.1]), torch.tensor([0.2]),
        torch.tensor([0.5]), torch.tensor([1361.0]), o3_lw_coupling=False,
    )
    rad_on = compute_four_band_radiation(
        p_c[:, None], p_w[:, None], t_c[:, None], t_w[:, None], dz[:, None], rho[:, None],
        z0 + 1e-3, z0, z0, torch.tensor([295.0]), torch.tensor([0.1]), torch.tensor([0.2]),
        torch.tensor([0.5]), torch.tensor([1361.0]), o3_lw_coupling=True,
    )
    assert rad_on.toa_olr.item() < rad_off.toa_olr.item()


def test_nonorographic_gwd_and_stratosphere_high_top() -> None:
    import torch
    from aoba.coupled_model import step_aoba_model
    from aoba.gravity_wave import compute_frontogenesis_2d, compute_nonorographic_gwd
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.thermodynamics import diagnose_pressure_temperature

    # 1. Frontogenesis operator: zero for uniform field, positive in confluent thermal gradient
    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=4, use_earth2014=False, device="cpu")
    th_const = torch.full((mesh.n_cells,), 300.0)
    u_zero = torch.zeros((mesh.n_cells,))
    ff_zero = compute_frontogenesis_2d(mesh, th_const, u_zero, u_zero)
    assert float(ff_zero.abs().max().item()) < 1e-18

    # Synthetic midlatitude baroclinic frontal zone with meridional confluence
    th_grad = 300.0 - 20.0 * torch.tanh(10.0 * (mesh.lat_cell - 0.785))
    v_conf = -20.0 * torch.tanh(10.0 * (mesh.lat_cell - 0.785))
    ff_front = compute_frontogenesis_2d(mesh, th_grad, u_zero, v_conf)
    assert float(ff_front.max().item()) > 1.25e-15

    # 2. High-top stratospheric coupled integration (48 km, nz=44, map-free NGWD + 2D O3 + 9.6 um LW)
    cfg = AOBAConfig(
        glevel=1,
        nz=44,
        z_top=48000.0,
        z_sponge_base=36000.0,
        crm_nx=2,
        crm_ny=1,
        crm_sfc_tiles=0,
        ocean_glevel=0,
        ocean_nz=8,
        use_earth2014=False,
        rad_scheme="ckd",
        microphysics_scheme="two_moment",
        enable_crm_self_distill=False,
        enable_rad_self_distill=False,
        enable_nonoro_gwd=True,
        o3_mode="latitude_seasonal",
        o3_lw_coupling=True,
        dt_host=600.0,
        n_crm_dyn_substeps=15,
        rad_stride=1,
    )
    model = init_aoba_model(cfg, device="cpu")
    p0, _, t0 = diagnose_pressure_temperature(model.atmos.rho_d, model.atmos.theta_m, model.atmos.q_v)
    # Initial stratopause near 46 km should be ~0.5-1.5 hPa and ~255-275 K
    assert 50.0 < float(p0[-1].mean().item()) < 200.0
    assert 245.0 < float(t0[-1].mean().item()) < 280.0

    # Inject realistic convective heating and shear wind to verify Beres + Lindzen saturation in stratosphere
    q_conv = torch.zeros_like(model.atmos.rho_d)
    trop_mask = (model.atmos.z_c > 2000.0) & (model.atmos.z_c < 12000.0)
    q_conv = torch.where(trop_mask, torch.full_like(q_conv, 3.0e-4), q_conv)
    u_shear = 45.0 * torch.tanh((model.atmos.z_c - 15000.0) / 10000.0)
    du_gwd, dv_gwd = compute_nonorographic_gwd(
        mesh=model.mesh,
        rho_d=model.atmos.rho_d,
        pres_c=p0,
        u_cell=u_shear,
        v_cell=torch.zeros_like(u_shear),
        theta_m=model.atmos.theta_m,
        z_rel_c=model.atmos.z_c - model.atmos.z_w[0:1],
        dz_c=model.atmos.dz_c,
        q_conv_c=q_conv,
        dt=600.0,
    )
    assert torch.isfinite(du_gwd).all() and torch.isfinite(dv_gwd).all()
    # Stratospheric breaking above 20 km should decelerate the strong positive westerly jet
    strat_idx = model.vgrid.zeta_c > 20000.0
    assert float(du_gwd[strat_idx].abs().max().item()) > 1.0e-6

    # Run 6 coupled steps across the full 48 km stratosphere domain
    for _ in range(6):
        diag = step_aoba_model(model)
        assert 150.0 < diag.global_mean_t_sfc_k < 340.0
    p1, _, t1 = diagnose_pressure_temperature(model.atmos.rho_d, model.atmos.theta_m, model.atmos.q_v)
    assert torch.isfinite(t1).all() and float(t1[-1].min().item()) > 180.0 and float(t1[-1].max().item()) < 310.0

    # 3. Seamless vertical-remap restart: low-top (nz=16, 24 km) -> high-top (nz=44, 48 km)
    from run_aoba import _load_restart_into_model, _save_restart_atomic
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_low = AOBAConfig(
            glevel=1, nz=16, z_top=24000.0, z_sponge_base=17500.0,
            crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8,
            rad_scheme="ckd", microphysics_scheme="two_moment",
            enable_crm_self_distill=False, enable_rad_self_distill=False,
            use_earth2014=False, dt_host=600.0, n_crm_dyn_substeps=10,
        )
        m_low = init_aoba_model(cfg_low, device="cpu")
        step_aoba_model(m_low)
        ckpt_p = Path(tmpdir) / "low_top_restart.pt"
        _save_restart_atomic(m_low, ckpt_p)

        m_high = init_aoba_model(cfg, device="cpu")
        ck = _load_restart_into_model(m_high, ckpt_p, torch.device("cpu"))
        assert ck.get("_vertical_remapped", False) is True
        assert m_high.atmos.rho_d.shape[0] == 44 and m_high.crm.rho_d.shape[0] == 44
        for _ in range(2):
            d_hi = step_aoba_model(m_high)
            assert 150.0 < d_hi.global_mean_t_sfc_k < 340.0
        _, _, t_hi = diagnose_pressure_temperature(m_high.atmos.rho_d, m_high.atmos.theta_m, m_high.atmos.q_v)
        assert torch.isfinite(t_hi).all() and float(t_hi[-1].min().item()) > 180.0 and float(t_hi[-1].max().item()) < 310.0


def test_textbook_docs_param_coverage_and_studio_math() -> None:
    """Enforce 100% bilingual PARAM_DOCS coverage, synced EN/JA equation numbers, SVG assets & Studio LaTeX rendering."""
    import re
    import shutil
    import xml.etree.ElementTree as ET
    from aoba.param_docs import PARAM_DOCS

    defaults = default_config_dict()
    all_keys = {k for sec in defaults.values() for k in sec}
    assert set(PARAM_DOCS.keys()) == all_keys, f"PARAM_DOCS mismatch: missing={all_keys - set(PARAM_DOCS)}"
    for k in all_keys:
        assert PARAM_DOCS[k].get("ja", "").strip(), f"Empty JA doc for {k}"
        assert PARAM_DOCS[k].get("en", "").strip(), f"Empty EN doc for {k}"

    # Verify synchronized equation tags across EN and JA textbook manuals
    en_md = (_REPO_ROOT / "docs" / "formulation.md").read_text(encoding="utf-8")
    ja_md = (_REPO_ROOT / "docs" / "formulation_ja.md").read_text(encoding="utf-8")
    en_tags = re.findall(r"\\tag\{(\d+\.\d+)\}", en_md)
    ja_tags = re.findall(r"\\tag\{(\d+\.\d+)\}", ja_md)
    assert len(en_tags) >= 90 and en_tags == ja_tags, "EN/JA equation tag numbering mismatch"

    # Verify all 7 conceptual SVG diagrams exist and are valid XML
    svg_files = sorted((_REPO_ROOT / "docs" / "assets").glob("fig_0*.svg"))
    assert len(svg_files) == 7
    for sp in svg_files:
        ET.parse(sp)

    # Verify Studio HTTP server exposes param_docs, all enum dropdowns, and /docs/assets/*.svg
    server = create_gui_server(default_toml_path(), host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        st = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
        assert set(st["param_docs"].keys()) == all_keys
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        for opt in ("ckd_hd", "rrtmgp", "six_class_2m", "explicit_bulk", "prognostic", "temperature", "trappist1e", "snowball_earth", "ogcm_only", "cmip7_background", "constant_1850", "historical_1850", "emergent_niche", "heuristic", "local_gemma", "blosc_zstd", "blosc_lz4", "bitshuffle", "noshuffle"):
            assert f'value="{opt}"' in html, f"Missing Studio dropdown option: {opt}"
        svg_resp = urllib.request.urlopen(f"{base}/docs/assets/{svg_files[0].name}").read().decode("utf-8")
        assert "<svg" in svg_resp
    finally:
        server.shutdown()
        server.server_close()

    # If Node.js is available, render full EN/JA docs through Studio's JS engine and assert 0 unrendered LaTeX
    if shutil.which("node"):
        gui_src = (_REPO_ROOT / "scripts" / "aoba_config_gui.py").read_text(encoding="utf-8")
        m = re.search(
            r"/\* --- OFFLINE MARKDOWN \+ RECURSIVE-DESCENT LATEX DOCUMENTATION VIEWER --- \*/(.*?)async function loadDoc",
            gui_src,
            re.S,
        )
        assert m is not None
        js = m.group(1) + r"""
const fs = require("fs");
for (const p of ["docs/formulation.md", "docs/formulation_ja.md"]) {
  const r = renderMarkdownWithMath(fs.readFileSync(p, "utf8"));
  const stripped = r.html.replace(/<pre><code>[\s\S]*?<\/code><\/pre>/g, "").replace(/<code>[\s\S]*?<\/code>/g, "");
  const stray = stripped.match(/\\[A-Za-z]+/g);
  if (stray) { console.error("Stray LaTeX:", p, stray.slice(0, 5)); process.exit(1); }
}
"""
        proc = subprocess.run(["node", "-e", js], cwd=str(_REPO_ROOT), capture_output=True, text=True)
        assert proc.returncode == 0, f"Studio JS LaTeX render failed: {proc.stderr}"


def test_cmip7_picontrol_boundary_conditions_and_calendar_rebase() -> None:
    """Verify CMIP7 piControl 1850 boundary modes (anthro_aerosols, volcanic SAOD, LULCC, calendar bounds & rebase)."""
    import numpy as np
    import torch
    import xarray as xr
    import zarr

    from aoba.anthro_aerosols import (
        SO2_TO_SO4_MASS_FACTOR,
        TG_YR_TO_KG_S,
        eval_anthro_aerosol_fluxes,
        eval_anthro_ndep_flux,
        init_anthro_aerosol_inventory,
    )
    from aoba.calendar import AobaCalendar
    from aoba.io_zarr import save_zarr
    from aoba.lulcc_forcing import eval_lulcc_fields, init_lulcc_inventory
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.volcanic_solar import (
        CMIP7_BG_SAOD_550,
        ensure_cmip7_background_volcanic_state,
        init_volcanic_solar_state,
        step_volcanic_aerosols,
    )
    from run_aoba import _compute_calendar_bounds, _rebase_calendar_start_date_on_resume

    mesh = build_scvt_mesh(2, use_earth2014=False, device=torch.device("cpu"))
    area = mesh.area_cell.double()

    # 1. Anthropogenic aerosols "constant_1850"
    inv_ant = init_anthro_aerosol_inventory(mesh, scenario="constant_1850", device=torch.device("cpu"))
    for yr in (1850.0, 1868.5, 2025.0):
        s4, bc, oc = eval_anthro_aerosol_fluxes(inv_ant, yr, torch.device("cpu"))
        nd = eval_anthro_ndep_flux(inv_ant, yr, torch.device("cpu"))
        so2_tg = float((s4.double() * area).sum().item()) / (TG_YR_TO_KG_S * SO2_TO_SO4_MASS_FACTOR)
        bc_tg = float((bc.double() * area).sum().item()) / TG_YR_TO_KG_S
        oc_tg = float((oc.double() * area).sum().item()) / TG_YR_TO_KG_S
        assert abs(so2_tg - 2.20) < 0.05, f"Unexpected 1850 SO2={so2_tg}"
        assert abs(bc_tg - 1.02) < 0.03, f"Unexpected 1850 BC={bc_tg}"
        assert abs(oc_tg - 4.22) < 0.10, f"Unexpected 1850 OC={oc_tg}"
        assert float((nd.double() * area).sum().item()) > 0.0

    # 2. Volcanic steady background SAOD_550 = 0.0135
    vs = init_volcanic_solar_state(mesh.n_cells, torch.device("cpu"))
    ensure_cmip7_background_volcanic_state(vs)
    assert abs(vs.aod_volc_mean - CMIP7_BG_SAOD_550) < 1.0e-7
    for step_i in range(6):
        step_volcanic_aerosols(
            vs, mesh, sim_time_days=step_i * 5.0, dt=432000.0, volcanic_mode="cmip7_background"
        )
        assert abs(vs.aod_volc_mean - CMIP7_BG_SAOD_550) < 1.0e-5, f"Background SAOD drifted to {vs.aod_volc_mean}"

    # 3. LULCC "constant_1850"
    from aoba.surface import SURF_LAND
    mesh_land = build_scvt_mesh(2, use_earth2014=False, device=torch.device("cpu"))
    mesh_land.surf_type.fill_(SURF_LAND)
    inv_lu = init_lulcc_inventory(mesh_land, scenario="constant_1850", device=torch.device("cpu"))
    fc, fp, fi, _ = eval_lulcc_fields(inv_lu, 1868.5, torch.device("cpu"))
    crop_mkm2 = float((fc.double() * area).sum().item()) * 1.0e-12
    past_mkm2 = float((fp.double() * area).sum().item()) * 1.0e-12
    assert 5.4 < crop_mkm2 < 6.0 and 10.8 < past_mkm2 < 11.8

    # 4. Exact calendar-month bounds + seasonal-phase-preserving start_date rebase + Zarr time shift
    cal_pi = AobaCalendar(start_date="1850-01-01", calendar_type="gregorian")
    cal_old = AobaCalendar(start_date="2000-03-20", calendar_type="gregorian")
    bounds_1850 = _compute_calendar_bounds(cal_pi, 1850, 43800, 12, 720.0, 365.0)
    assert bounds_1850 == [d * 120 for d in (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)]

    t_2018_jul1 = float(cal_old.days_until("2018-07-01")) * 86400.0
    m_cfg = AOBAConfig(glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8, use_earth2014=False, start_date="1850-01-01", dt_host=720.0)
    model = init_aoba_model(m_cfg, device="cpu")
    model.sim_time_sec = t_2018_jul1

    with tempfile.TemporaryDirectory() as tmpdir:
        out_root = Path(tmpdir)
        y19_dir = out_root / "year_0019"
        ds_dummy = xr.Dataset(
            {"x": ("time", np.array([6603.4, 6633.9, 6664.3], dtype=np.float32))},
            coords={"time": ("time", np.array([6603.4, 6633.9, 6664.3], dtype=np.float64), {"units": "days since 2000-03-20 00:00:00", "calendar": "gregorian"})},
        )
        save_zarr(ds_dummy, y19_dir / "monthly.zarr", overwrite=True)

        old_cfg = AOBAConfig(glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8, use_earth2014=False, start_date="2000-03-20", dt_host=720.0)
        delta_s, step_rb, m_idx_rb, clr_p = _rebase_calendar_start_date_on_resume(
            model,
            ckpt_obj={"cfg": old_cfg},
            start_year=19,
            out_root=out_root,
            resumed_existing=True,
            resume_step_in_yr=12360,
            resume_m_idx=3,
        )
        assert model.calendar.date_at(model.sim_time_sec).iso_datetime == "1868-07-01 00:00:00"
        assert step_rb == 182 * 120 and m_idx_rb == 6 and clr_p is True
        t_seas_old, t_diur_old = cal_old.orbital_times_sec(t_2018_jul1, C.DAYS_PER_YEAR * C.SECONDS_PER_DAY)
        t_seas_new, t_diur_new = model.calendar.orbital_times_sec(model.sim_time_sec, C.DAYS_PER_YEAR * C.SECONDS_PER_DAY)
        assert abs(t_seas_new - t_seas_old) < C.SECONDS_PER_DAY and abs(t_diur_new - t_diur_old) < 1.0e-3
        grp = zarr.open_group(y19_dir / "monthly.zarr", mode="r")
        assert grp["time"].attrs["units"] == "days since 1850-01-01 00:00:00"
        assert abs(float(grp["time"][-1]) - (6664.3 + delta_s / 86400.0)) < 1.0e-5


def test_preset_physical_constants_invariants() -> None:
    """Ensure no preset TOML accidentally corrupts fundamental thermodynamic constants."""
    presets_dir = _REPO_ROOT / "config" / "presets"
    defaults = default_config_dict()["constants"]
    for p in sorted(presets_dir.glob("*.toml")):
        cfg = load_aoba_toml(p)
        consts = cfg.get("constants", {})
        for key in ("l_f0", "l_v0", "cp_d", "r_d", "r_v", "g"):
            if key in consts and "earth" in p.name:
                assert abs(float(consts[key]) - float(defaults[key])) < 1.0e-3 * abs(float(defaults[key])), (
                    f"Preset {p.name} has corrupted constant {key}={consts[key]} (default {defaults[key]})"
                )


def test_cmip7_monthly_accumulator_tsl_stride_and_psl_shuell() -> None:
    """Verify two-sample CMIP7 accumulation works cleanly without 0-stride aliasing errors on `tsl`."""
    import torch
    from aoba.cmip7_diag import CMIP7MonthlyAccumulator

    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    for dev in devs:
        m_cfg = AOBAConfig(
            glevel=1,
            nz=8,
            crm_nx=2,
            crm_ny=1,
            crm_sfc_tiles=0,
            ocean_glevel=0,
            ocean_nz=8,
            use_earth2014=False,
            dt_host=720.0,
        )
        model = init_aoba_model(m_cfg, device=dev)
        acc = CMIP7MonthlyAccumulator(acc_device=torch.device("cpu"))
        acc.sample(model)
        acc.sample(model)
        assert acc.sample_count == 2
        assert "tsl" in acc.counts and "tsl" in acc.sums
        assert tuple(acc.counts["tsl"].shape) == (5, model.mesh.n_cells)
        assert acc.counts["tsl"].is_contiguous()
        assert torch.isfinite(acc.sums["tsl"]).all()


def test_gui_initial_language_options_and_tab_labels() -> None:
    """Verify `--lang {auto,en,ja}`, `/api/state` `default_lang`, browser locale detection, and Tab 4/5 labels."""
    import re
    import shutil
    from aoba_config_gui import _normalize_default_lang

    assert _normalize_default_lang(None) == "auto"
    assert _normalize_default_lang("auto") == "auto"
    assert _normalize_default_lang("en-GB") == "en"
    assert _normalize_default_lang("ja-JP") == "ja"

    for req_lang in ("auto", "en", "ja"):
        srv = create_gui_server(default_toml_path(), host="127.0.0.1", port=0, default_lang=req_lang)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            st = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
            assert st["default_lang"] == req_lang
            if req_lang == "auto":
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                assert "4. 全パラメタ" in html and "4. 全物理パラメタ" not in html
                assert "5. 監視＆7地球プレビュー 🌍" in html and "5. Monitor & 7 Globes 🌍" in html
                assert "5. Run, Monitor" not in html
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    help_proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "aoba_config_gui.py"), "--help"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--lang {auto,en,ja}" in help_proc.stdout

    if shutil.which("node"):
        gui_src = (_REPO_ROOT / "scripts" / "aoba_config_gui.py").read_text(encoding="utf-8")
        m = re.search(r"(function normalizeExplicitLang[\s\S]*?function resolveInitialLang\([\s\S]*?\n\})", gui_src)
        assert m is not None
        js_test = m.group(1) + """
const setNav = (nav) => Object.defineProperty(globalThis, "navigator", { value: nav, configurable: true, writable: true });
global.window = { location: { search: "" } };
setNav({ languages: ["en-GB", "en"], language: "en-GB" });
if (resolveInitialLang("auto") !== "en") process.exit(1);
setNav({ languages: ["fr-FR"], language: "fr-FR" });
if (resolveInitialLang("auto") !== "en") process.exit(2);
setNav({ languages: ["ja-JP", "en-US"], language: "ja-JP" });
if (resolveInitialLang("auto") !== "ja") process.exit(3);
if (resolveInitialLang("en") !== "en") process.exit(4);
global.window = { location: { search: "?lang=ja" } };
if (resolveInitialLang("en") !== "ja") process.exit(5);
global.window = { location: { search: "?lang=en" } };
if (resolveInitialLang("ja") !== "en") process.exit(6);
"""
        proc = subprocess.run(["node", "-e", js_test], cwd=str(_REPO_ROOT), capture_output=True, text=True)
        assert proc.returncode == 0, f"JS resolveInitialLang test failed (rc={proc.returncode}): {proc.stderr}"


if __name__ == "__main__":
    test_toml_roundtrip_and_module_sync()
    test_preset_physical_constants_invariants()
    test_cmip7_monthly_accumulator_tsl_stride_and_psl_shuell()
    test_snapshot_variable_filtering()
    test_gui_server_endpoints()
    test_gui_initial_language_options_and_tab_labels()
    test_textbook_docs_param_coverage_and_studio_math()
    test_cmip7_picontrol_boundary_conditions_and_calendar_rebase()
    test_co2_forcing_modes_and_calendar()
    test_ozone_forcing_modes_and_high_top()
    test_nonorographic_gwd_and_stratosphere_high_top()
    test_runner_cli_with_custom_toml_cpu()
    print("ALL PARAMS, OUTPUT & GUI TESTS PASSED.")


def test_zarr_v3_compression_bitround_and_time_chunking() -> None:
    """Verify explicit Zarr v3 Blosc/Zstd codec, lossless coords/ints under BitRound, and batched time chunking."""
    import numpy as np
    from aoba.io_zarr import configure_zarr_compression, get_zarr_compression_settings, save_zarr

    orig = get_zarr_compression_settings()
    assert orig["keepbits"] == 16
    try:
        rng = np.random.default_rng(7)
        t_len, nz, nc = 24, 8, 256
        lat = np.linspace(-80.0, 80.0, nc, dtype=np.float32)
        z = np.linspace(0.0, 1.0, nz, dtype=np.float32)[:, None]
        temp = (280.0 - 30.0 * np.sin(np.deg2rad(lat))[None, :] ** 2 - 40.0 * z + 0.8 * rng.standard_normal((1, nz, nc))).astype(np.float32)
        temp = temp + (0.2 * rng.standard_normal((t_len, nz, nc))).astype(np.float32)
        nid = np.broadcast_to((lat > 0).astype(np.int32)[None, :], (t_len, nc)).copy()
        area_cell = (1.0e11 + 1.234567e8 * rng.random(nc)).astype(np.float32)
        ds = xr.Dataset(
            {
                "temp": (("time", "nz", "n_cell"), temp),
                "nation_id": (("time", "n_cell"), nid),
                "area_cell": (("n_cell",), area_cell),
            },
            coords={"time": np.arange(t_len, dtype=np.float64), "lat_cell": ("n_cell", lat)},
        )

        with tempfile.TemporaryDirectory() as td:
            # 1) Explicit lossless Blosc(zstd, L3, bitshuffle) with time_chunk_max=24
            configure_zarr_compression(compressor="blosc_zstd", clevel=3, shuffle="bitshuffle", keepbits=0, time_chunk_max=24)
            p_lossless = Path(td) / "lossless.zarr"
            save_zarr(ds, p_lossless)
            meta = json.loads((p_lossless / "temp" / "zarr.json").read_text(encoding="utf-8"))
            assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [24, nz, nc]
            assert any(c.get("name") == "blosc" and c["configuration"]["cname"] == "zstd" for c in meta["codecs"])
            ds_ll = xr.open_zarr(p_lossless, consolidated=False).load()
            assert np.array_equal(ds_ll["temp"].values, ds["temp"].values)
            assert np.array_equal(ds_ll["nation_id"].values, ds["nation_id"].values)
            assert np.array_equal(ds_ll["area_cell"].values, ds["area_cell"].values)
            sz_ll = sum(f.stat().st_size for f in p_lossless.rglob("*") if f.is_file())

            # 2) Lossy float BitRound(keepbits=16) shrinks time-dependent float history while keeping static/coords/ints exact
            p_br = Path(td) / "bitround16.zarr"
            save_zarr(ds, p_br, keepbits=16)
            ds_br = xr.open_zarr(p_br, consolidated=False).load()
            sz_br = sum(f.stat().st_size for f in p_br.rglob("*") if f.is_file())
            rel_err = float(np.max(np.abs(ds_br["temp"].values - ds["temp"].values)) / np.max(np.abs(ds["temp"].values)))
            assert sz_br < 0.70 * sz_ll, f"Expected >30% BitRound savings: {sz_br} vs {sz_ll}"
            assert rel_err < 1.0e-5, f"BitRound(16) error too large: {rel_err}"
            assert np.array_equal(ds_br["nation_id"].values, ds["nation_id"].values)
            assert np.array_equal(ds_br["area_cell"].values, ds["area_cell"].values)
            assert np.array_equal(ds_br["lat_cell"].values, ds["lat_cell"].values)
    finally:
        configure_zarr_compression(**orig)
