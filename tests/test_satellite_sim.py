"""Unit tests and AG6 throughput benchmark for GPU-native AOBA-COSP2 satellite simulators."""

from __future__ import annotations

import time
import numpy as np
import pytest
import torch

from aoba import build_configs_from_dict, init_aoba_model
from aoba.cmip7_diag import CMIP7MonthlyAccumulator
from aoba.params import compose_mode_and_experiment
from aoba.satellite_sim import run_aoba_cosp2


def _make_standard_profile(nz: int = 32, nc: int = 4, device: str = "cpu"):
    dev = torch.device(device)
    z_c = torch.linspace(250.0, 15750.0, nz, device=dev).unsqueeze(1).expand(nz, nc).contiguous()
    dz_c = torch.full((nz, nc), 500.0, device=dev)
    pres_c = 101325.0 * torch.exp(-z_c / 8000.0)
    temp_c = torch.clamp(290.0 - 0.0065 * z_c, min=200.0)
    rho_d = pres_c / (287.04 * temp_c)
    t_skin = torch.full((nc,), 290.0, device=dev)
    return pres_c, temp_c, z_c, rho_d, dz_c, t_skin


def test_cosp2_clear_attenuation_phase_cirrus_and_radar() -> None:
    nz, nc = 32, 5
    pres_c, temp_c, z_c, rho_d, dz_c, t_skin = _make_standard_profile(nz=nz, nc=nc)
    q_c = torch.zeros((nz, nc))
    q_i = torch.zeros((nz, nc))
    q_r = torch.zeros((nz, nc))
    q_s = torch.zeros((nz, nc))
    q_g = torch.zeros((nz, nc))

    # Col 0: Clear sky (zero clouds, zero radar)
    # Col 1: Thick opaque high ice cloud (12 km, tau_i ~ 8.1) overlaying low liquid cloud (1.5 km) -> lidar MUST mask low cloud!
    q_i[23:25, 1] = 8.0e-4   # strong high ice cloud (tau_eff >> 3 even across inhomogeneous subcolumns)
    q_c[2:4, 1] = 2.0e-4     # underlying low liquid cloud
    # Col 2: Supercooled liquid MBL deck (~1.5 km, T~265 K)
    temp_c[2:4, 2] = 265.0
    q_c[2:4, 2] = 1.5e-4
    # Col 3: Thin-to-moderate high cirrus (12.5 km, tau_i ~ 1.45 < 3.0 -> CALIPSO thin, high ISCCP CTP)
    q_i[24:26, 3] = 1.5e-4
    # Col 4: Deep precipitating rain/graupel column (strong CloudSat 94 GHz reflectivity)
    q_c[6:10, 4] = 2.0e-4
    q_r[0:8, 4] = 8.0e-4
    q_g[10:14, 4] = 4.0e-4

    out, vmask = run_aoba_cosp2(
        pres_c, temp_c, z_c, rho_d, dz_c, t_skin, q_c, q_i,
        q_r=q_r, q_s=q_s, q_g=q_g, n_sub=8, col_chunk=8,
    )

    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite output in {k}"

    # Col 0: Clear sky
    assert float(out["cltcalipso"][0]) == 0.0
    assert float(out["cltmodis"][0]) == 0.0
    assert float(out["cltcloudsat"][0]) == 0.0
    assert float(vmask["zopaque"][0]) == 0.0

    # Col 1: Thick high cloud attenuates lidar -> masks low cloud!
    assert float(out["clhcalipso"][1]) > 99.0
    assert float(out["cllcalipso"][1]) < 5.0
    assert float(out["cltcalipso_opaque"][1]) > 99.0
    assert float(vmask["zopaque"][1]) == 1.0
    assert float(out["zopaque"][1]) > 9000.0

    # Col 2: Supercooled liquid deck
    assert float(out["cllcalipso_liq"][2]) > 99.0
    assert float(out["cllcalipso_ice"][2]) < 1.0
    lwp_true = float((rho_d[:, 2] * q_c[:, 2] * dz_c[:, 2]).sum().item())
    assert float(out["lwp_modis"][2]) == pytest.approx(lwp_true, rel=1.0e-3)
    assert float(out["clmodis"][6, :, 2].sum()) > 99.0  # lowest pressure bin (>800 hPa)

    # Col 3: Thin-to-moderate high cirrus (12.5 km, tau_i ~ 1.45 < 3.0):
    # CALIPSO & MODIS place it at high altitude, while ISCCP exhibits the classic thin-cirrus mid-level bias.
    assert float(out["clhcalipso_ice"][3]) > 99.0
    assert float(out["cltcalipso_thin"][3]) > 99.0
    assert float(out["cltcalipso_opaque"][3]) == 0.0
    assert float(out["clmodis"][:2, :, 3].sum()) > 99.0  # MODIS CTP < 310 hPa
    assert float(out["clisccp"][:, :, 3].sum()) > 99.0    # ISCCP detects 100% cloud
    assert float(out["clisccp"][2:, :, 3].sum()) > 50.0   # ISCCP IR bleed places thin cirrus lower than MODIS/CALIPSO

    # Col 4: CloudSat detects rain/graupel column cleanly
    assert float(out["cltcloudsat"][4]) > 99.0
    assert float(out["cfadDbze94"].sum()) > 0.0


def test_cosp2_polar_night_and_dry_stratosphere_safety() -> None:
    pres_c, temp_c, z_c, rho_d, dz_c, t_skin = _make_standard_profile(nz=24, nc=4)
    pres_c[-4:] = 10.0  # ultra-low stratospheric pressure
    temp_c[:] = 185.0   # polar night cold atmosphere
    q_c = torch.zeros_like(pres_c)
    q_i = torch.zeros_like(pres_c)
    out, _ = run_aoba_cosp2(pres_c, temp_c, z_c, rho_d, dz_c, torch.full((4,), 210.0), q_c, q_i, n_sub=4)
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"Non-finite in polar night/dry strat: {k}"


def test_cmip7_monthly_accumulator_with_cosp2() -> None:
    raw = compose_mode_and_experiment("aoba_edu", "picontrol_1850")
    raw["grid"]["glevel"] = 1
    raw["grid"]["nz"] = 16
    raw["forcing"]["ocean_mode"] = "prescribed_sst"
    raw["forcing"]["enable_superparam"] = False
    raw["forcing"]["enable_crm_self_distill"] = False
    raw["forcing"]["enable_rad_self_distill"] = False
    raw["forcing"]["enable_ocean_bgc"] = False
    raw["forcing"]["rad_scheme"] = "four_band"
    cfg, _ = build_configs_from_dict(raw, apply_modules=False)
    model = init_aoba_model(cfg, device=torch.device("cpu"))

    rho_snap = model.atmos.rho_d.clone()
    acc = CMIP7MonthlyAccumulator(include_plev19=True, include_ocean_3d=False, include_cosp=True)
    acc.sample(model)
    ds = acc.to_xarray(model)
    assert torch.equal(model.atmos.rho_d, rho_snap)  # 0-ULP state invariance

    for v in ("cltcalipso", "cllcalipso_liq", "cllcalipso_ice", "cltcalipso_opaque", "clisccp", "clmodis", "lwp_modis", "cfadDbze94"):
        assert v in ds.data_vars, f"Missing {v} in CMIP7 dataset"
    assert ds["clisccp"].dims == ("time", "plev7", "tau7", "n_cell")
    assert ds["clmodis"].dims == ("time", "plev7", "tau7", "n_cell")
    assert ds["cfadDbze94"].dims == ("time", "alt15", "dbze15")


def test_cosp2_ag6_speed_benchmark() -> None:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    nz, nc = 64, 40962
    pres_c, temp_c, z_c, rho_d, dz_c, t_skin = _make_standard_profile(nz=nz, nc=nc, device=dev)
    q_c = torch.full((nz, nc), 1.0e-5, device=dev)
    q_i = torch.full((nz, nc), 5.0e-6, device=dev)
    f_cld = torch.full((nz, nc), 0.25, device=dev)

    # Warmup
    _ = run_aoba_cosp2(pres_c, temp_c, z_c, rho_d, dz_c, t_skin, q_c, q_i, f_cld=f_cld, n_sub=20, col_chunk=8192)
    if dev == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    out, _ = run_aoba_cosp2(pres_c, temp_c, z_c, rho_d, dz_c, t_skin, q_c, q_i, f_cld=f_cld, n_sub=20, col_chunk=8192)
    if dev == "mps":
        torch.mps.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"AOBA-COSP2 AG6 (40962x64x20) on {dev}: {dt_ms:.1f} ms")
    assert torch.isfinite(out["cltcalipso"]).all()
    if dev == "mps":
        assert dt_ms < 2000.0
