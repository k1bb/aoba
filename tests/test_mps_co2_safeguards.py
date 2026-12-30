"""Regression tests for MPS slab-aliasing safeguards, physical carbon/CO2 bounds, and stale-config guards."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from aoba.coupled_model import AOBAConfig, resolve_effective_crm_distill_stride
from aoba.crm_self_distill import CRM_DISTILL_CLOSURE_VERSION
from aoba.kernels import get_active_gpu_backend
from aoba.land_carbon import init_land_carbon_state, step_land_carbon_and_fire
from aoba.ocean_bgc import apply_atmospheric_bgc_deposition, init_ocean_bgc_state
from aoba.params import apply_module_parameters, default_config_dict
from aoba.prognostic_co2 import init_prognostic_co2_state, step_prognostic_co2
from aoba.surface import SURF_LAND


def _load_gui_module():
    gui_path = Path(__file__).resolve().parents[1] / "scripts" / "aoba_config_gui.py"
    spec = importlib.util.spec_from_file_location("aoba_config_gui_test", gui_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_land_carbon_self_heals_corrupted_csoil_cpu_and_gpu() -> None:
    """Slab-aliased 2.82e14 and NaN c_soil values must sanitize identically on CPU and MPS/CUDA."""
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    elif torch.cuda.is_available():
        devs.append(torch.device("cuda"))

    results = {}
    for dev in devs:
        M = 8
        surf_type = torch.full((M,), SURF_LAND, device=dev, dtype=torch.int64)
        lai = torch.full((M,), 3.0, device=dev, dtype=torch.float32)
        h_can = torch.full((M,), 12.0, device=dev, dtype=torch.float32)
        lc = init_land_carbon_state(surf_type, lai, h_can, device=dev, dtype=torch.float32)
        lc.c_soil[0, 0] = 2.8207e14
        lc.c_soil[1, 1] = float("nan")
        lc.c_soil[2, 2] = float("inf")
        lc.c_soil_comp[0, 0] = 1.0e9
        lc.c_leaf[3] = 2.82e14
        lc.c_wood[4] = float("nan")
        lc.n_soil[0, 0] = 5.0e10

        t_soil = torch.full((5, M), 298.15, device=dev, dtype=torch.float32)
        w_liq = torch.full((5, M), 0.30, device=dev, dtype=torch.float32)
        w_ice = torch.zeros((5, M), device=dev, dtype=torch.float32)
        f_snow = torch.zeros((M,), device=dev, dtype=torch.float32)
        t_sfc = torch.full((M,), 298.15, device=dev, dtype=torch.float32)
        vpd = torch.full((M,), 800.0, device=dev, dtype=torch.float32)
        u10 = torch.full((M,), 3.0, device=dev, dtype=torch.float32)
        precip = torch.full((M,), 2.0e-5, device=dev, dtype=torch.float32)
        gpp = torch.full((M,), 8.0, device=dev, dtype=torch.float32)
        gpp[5] = float("nan")
        gpp[6] = 1.0e9
        r_leaf = torch.full((M,), 1.0, device=dev, dtype=torch.float32)

        step_land_carbon_and_fire(
            lc=lc,
            surf_type=surf_type,
            gpp_umol=gpp,
            resp_leaf_umol=r_leaf,
            lai=lai,
            h_canopy=h_can,
            t_soil=t_soil,
            w_liq_soil=w_liq,
            w_ice_soil=w_ice,
            f_snow=f_snow,
            t_sfc_k=t_sfc,
            vpd_pa=vpd,
            u10_ms=u10,
            precip_kgm2s=precip,
            dt=720.0,
            enable_nitrogen=True,
        )
        assert torch.isfinite(lc.c_soil).all()
        assert torch.isfinite(lc.c_leaf).all()
        assert torch.isfinite(lc.c_wood).all()
        assert torch.isfinite(lc.rh_kgc_m2s).all()
        assert torch.isfinite(lc.nbp_kgc_m2s).all()
        assert float(lc.c_soil.max().item()) <= 500.0
        assert float(lc.c_leaf.max().item()) <= 150.0
        assert float(lc.c_wood.max().item()) <= 250.0
        assert float(lc.rh_kgc_m2s.max().item()) < 1.0e-4
        assert float(lc.c_soil_comp.abs().max().item()) <= 1.0
        results[dev.type] = (lc.c_soil.detach().cpu(), lc.rh_kgc_m2s.detach().cpu(), lc.nbp_kgc_m2s.detach().cpu())

    if len(results) == 2:
        g_key = next(k for k in results if k != "cpu")
        assert torch.allclose(results["cpu"][0], results[g_key][0], rtol=1.0e-4, atol=1.0e-4)
        assert torch.allclose(results["cpu"][1], results[g_key][1], rtol=1.0e-4, atol=1.0e-7)
        assert torch.allclose(results["cpu"][2], results[g_key][2], rtol=1.0e-4, atol=1.0e-7)


def test_prognostic_co2_bounds_outliers_and_preserves_normal_conservation() -> None:
    """Outlier/NaN fluxes must be clamped to <= 2 ppmv/step while normal fluxes stay exact."""
    nc = 16
    area = torch.full((nc,), 5.1e14 / nc, dtype=torch.float64)
    st = init_prognostic_co2_state(284.3, nz=4, n_cells=nc, enable_3d=True, dtype=torch.float32)

    # Normal step: +10 PgC/yr anthropogenic emission, zero sinks -> exact delta = 10 * dt_yr / 2.124
    dt = 720.0
    step_prognostic_co2(st, area, dt, anthro_pgc_yr=10.0)
    expected_d = (10.0 * (dt / (365.0 * 86400.0))) / 2.124
    assert abs((st.co2_ppmv_glob - 284.3) - expected_d) < 1.0e-7

    # Corrupted fluxes: 8.16e11 kgC/m2/s + NaN + Inf
    bad_nbp = torch.zeros(nc, dtype=torch.float32)
    bad_nbp[0] = -8.16e11
    bad_nbp[1] = float("nan")
    bad_fg = torch.zeros(nc, dtype=torch.float32)
    bad_fg[2] = float("inf")
    bad_riv = torch.zeros(nc, dtype=torch.float32)
    bad_riv[3] = 2.23e7
    rho_d = torch.ones((4, nc), dtype=torch.float32)
    dz_c = torch.full((4, nc), 100.0, dtype=torch.float32)
    c_before = st.co2_ppmv_glob
    step_prognostic_co2(
        st,
        area,
        dt,
        land_nbp_kgc_m2s=bad_nbp,
        ocean_fgco2_molc_m2s=bad_fg,
        river_outgas_kgc_m2s=bad_riv,
        rho_d=rho_d,
        dz_c=dz_c,
    )
    assert torch.isfinite(st.co2_ppmv_glob_t).all()
    assert abs(st.co2_ppmv_glob - c_before) <= 2.0 + 1.0e-5
    assert st.co2_vmr is not None and torch.isfinite(st.co2_vmr).all()


def test_ocean_bgc_burial_no_zero_times_nan_poison() -> None:
    """CaCO3 burial mask uses torch.where so dry/non-bottom cells cannot turn into NaN."""
    nzo, nc = 4, 8
    wet = torch.ones((nzo, nc), dtype=torch.bool)
    wet[:, 0] = False
    wet[3, 1] = False
    h_c = torch.full((nzo, nc), 100.0, dtype=torch.float32)
    z_c = torch.tensor([50.0, 150.0, 250.0, 350.0], dtype=torch.float32)
    area = torch.full((nc,), 1.0e12, dtype=torch.float32)

    class _DummyOGCM:
        pass

    ogcm = _DummyOGCM()
    ogcm.wet_c = wet
    ogcm.h_c = h_c
    ogcm.z_c = z_c
    bgc = init_ocean_bgc_state(wet, h_c, z_c, area)
    alk_w = torch.full((nc,), 1.0e-9, dtype=torch.float32)
    alk_w[2] = float("nan")
    apply_atmospheric_bgc_deposition(
        bgc, ogcm, None, None, alk_w, dt=720.0, balance_caco3_burial=True, area_cell=area,
    )
    assert torch.isfinite(bgc.dic).all()
    assert torch.isfinite(bgc.alk).all()


def test_crm_distill_stride_cap_and_closure_version_non_downgrade() -> None:
    """Verify stride caps at >=4 teacher slots at glevel=6 and old closure_version=24 never downgrades."""
    cfg = AOBAConfig(glevel=6, enable_superparam=True, enable_crm_self_distill=True, crm_distill_stride=20000)
    assert resolve_effective_crm_distill_stride(cfg, 40962) == 10241
    cfg.crm_distill_stride = 10241
    assert resolve_effective_crm_distill_stride(cfg, 40962) == 10241
    cfg.crm_distill_stride = 5121
    assert resolve_effective_crm_distill_stride(cfg, 40962) == 5121
    cfg.crm_distill_stride = 1280
    assert resolve_effective_crm_distill_stride(cfg, 40962) == 1280

    # Non-downgrade via apply_module_parameters
    native_ver = int(CRM_DISTILL_CLOSURE_VERSION)
    stale = default_config_dict()
    stale["ossp"]["crm_distill_closure_version"] = 24
    apply_module_parameters(stale)
    from aoba import crm_self_distill as _ossp
    assert int(_ossp.CRM_DISTILL_CLOSURE_VERSION) == native_ver

    # Non-downgrade via GUI sanitize_config_dict
    gui_mod = _load_gui_module()
    sanitized = gui_mod.sanitize_config_dict({"ossp": {"crm_distill_closure_version": 24}})
    assert int(sanitized["ossp"]["crm_distill_closure_version"]) == native_ver


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_3d_crm_fused_tg_mps_small_ncol() -> None:
    """Verify 3D CRM fused threadgroup kernel executes cleanly on MPS for n_col=4 (< 64)."""
    from aoba.kernels import run_crm_rk3_hevi_metal
    from aoba import constants as C

    dev = torch.device("mps")
    nz, n_col, ny, nx = 16, 4, 24, 24
    sh = (nz, n_col, ny, nx)
    rho0 = torch.ones(sh, device=dev, dtype=torch.float32)
    thm0 = torch.full(sh, 300.0, device=dev, dtype=torch.float32)
    u0 = torch.zeros(sh, device=dev, dtype=torch.float32)
    v0 = torch.zeros(sh, device=dev, dtype=torch.float32)
    w0 = torch.zeros((nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32)
    q_load = torch.ones(sh, device=dev, dtype=torch.float32)
    z0 = torch.zeros(sh, device=dev, dtype=torch.float32)
    zw0 = torch.zeros((nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32)
    dz_c = torch.full((nz, 1), 500.0, device=dev, dtype=torch.float32)
    dz_w = torch.full((nz - 1, 1), 500.0, device=dev, dtype=torch.float32)
    sp_c = torch.zeros((nz,), device=dev, dtype=torch.float32)
    sp_w = torch.zeros((nz - 1,), device=dev, dtype=torch.float32)
    assert get_active_gpu_backend(dev) == "mps"
    out = run_crm_rk3_hevi_metal(
        dt_dyn=45.0, beta_hevi=0.6, dt_ac_max=2.0,
        p_ref=float(C.P_REF), r_d=float(C.R_D), gamma_d=float(C.GAMMA_D), gravity=float(C.GRAVITY),
        dx=1250.0, dy=1250.0,
        rho0=rho0, Thm0=thm0, u0=u0, v0=v0, w0=w0, q_load=q_load,
        du_sgs=z0, dv_sgs=z0, dw_sgs=zw0, dThm_sgs=z0,
        dz_c=dz_c, dz_w_int=dz_w, sponge_c=sp_c, sponge_w=sp_w,
        f_cor=None,
    )
    assert all(torch.isfinite(t).all() for t in out)


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() or torch.cuda.is_available()),
    reason="MPS or CUDA required",
)
def test_crm_dz_pointer_reuse_no_stale_cache() -> None:
    """Verify per-cohort temporary dz_c (dz_cols > 1) never hits stale inv_dz_c/cs_lam2 caches on pointer reuse."""
    from aoba import constants as C
    from aoba.kernels import (
        _CRM_WS_CACHE,
        dispatch_crm_sgs_metal,
        resolve_device_index,
        run_crm_rk3_hevi_metal,
    )
    from aoba.kernels_extra import _SGS_WS_CACHE, _scotti_cs_lam2

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda")
    dev_idx = resolve_device_index(dev)

    # 1. 2D fused RK3-HEVI (`ny=1, nx=4, dz_cols=4`): ocean vs compressed high-mountain dz_c
    nz, n_col, ny, nx = 24, 4, 1, 4
    sh = (nz, n_col, ny, nx)
    rho0 = torch.ones(sh, device=dev, dtype=torch.float32)
    thm0 = torch.full(sh, 300.0, device=dev, dtype=torch.float32)
    u0 = torch.zeros(sh, device=dev, dtype=torch.float32)
    v0 = torch.zeros(sh, device=dev, dtype=torch.float32)
    w0 = torch.zeros((nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32)
    q_load = torch.ones(sh, device=dev, dtype=torch.float32)
    z0 = torch.zeros(sh, device=dev, dtype=torch.float32)
    zw0 = torch.zeros((nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32)
    sp_c = torch.zeros((nz,), device=dev, dtype=torch.float32)
    sp_w = torch.zeros((nz - 1,), device=dev, dtype=torch.float32)

    dz_c1 = torch.full((nz, n_col), 500.0, device=dev, dtype=torch.float32)
    dz_w1 = torch.full((nz - 1, n_col), 500.0, device=dev, dtype=torch.float32)
    run_crm_rk3_hevi_metal(
        dt_dyn=56.25, beta_hevi=0.6, dt_ac_max=3.0,
        p_ref=float(C.P_REF), r_d=float(C.R_D), gamma_d=float(C.GAMMA_D), gravity=float(C.GRAVITY),
        dx=2000.0, dy=2000.0,
        rho0=rho0, Thm0=thm0, u0=u0, v0=v0, w0=w0, q_load=q_load,
        du_sgs=z0, dv_sgs=z0, dw_sgs=zw0, dThm_sgs=z0,
        dz_c=dz_c1, dz_w_int=dz_w1, sponge_c=sp_c, sponge_w=sp_w,
        f_cor=None,
    )
    del dz_c1, dz_w1

    # Allocate second cohort slice (0.75x high-mountain thickness); MPS/CUDA allocator typically reuses data_ptr().
    dz_c2 = torch.full((nz, n_col), 375.0, device=dev, dtype=torch.float32)
    dz_w2 = torch.full((nz - 1, n_col), 375.0, device=dev, dtype=torch.float32)
    run_crm_rk3_hevi_metal(
        dt_dyn=56.25, beta_hevi=0.6, dt_ac_max=3.0,
        p_ref=float(C.P_REF), r_d=float(C.R_D), gamma_d=float(C.GAMMA_D), gravity=float(C.GRAVITY),
        dx=2000.0, dy=2000.0,
        rho0=rho0, Thm0=thm0, u0=u0, v0=v0, w0=w0, q_load=q_load,
        du_sgs=z0, dv_sgs=z0, dw_sgs=zw0, dThm_sgs=z0,
        dz_c=dz_c2, dz_w_int=dz_w2, sponge_c=sp_c, sponge_w=sp_w,
        f_cor=None,
    )
    ws_rk3 = _CRM_WS_CACHE[(dev.type, dev_idx, nz, n_col, ny, nx, n_col)]
    if "inv_dz_c" in ws_rk3:
        exp_inv_c = 1.0 / dz_c2
        rel_c = float(((ws_rk3["inv_dz_c"] - exp_inv_c).abs() / exp_inv_c).max().item())
        assert rel_c < 1.0e-6, f"Stale inv_dz_c detected: rel_err={rel_c}"
        exp_inv_w = 1.0 / dz_w2
        rel_w = float(((ws_rk3["inv_dz_w"] - exp_inv_w).abs() / exp_inv_w).max().item())
        assert rel_w < 1.0e-6, f"Stale inv_dz_w detected: rel_err={rel_w}"

    # 2. 3D SGS (`ny=4, nx=4, dz_cols=4`): ocean vs compressed high-mountain dz_c
    nz_s, nc_s, ny_s, nx_s = 16, 4, 4, 4
    sh_s = (nz_s, nc_s, ny_s, nx_s)
    r_s = torch.ones(sh_s, device=dev, dtype=torch.float32)
    u_s = torch.zeros(sh_s, device=dev, dtype=torch.float32)
    v_s = torch.zeros(sh_s, device=dev, dtype=torch.float32)
    w_s = torch.zeros((nz_s + 1, nc_s, ny_s, nx_s), device=dev, dtype=torch.float32)
    th_s = torch.full(sh_s, 300.0, device=dev, dtype=torch.float32)

    dz_s1 = torch.full((nz_s, nc_s), 500.0, device=dev, dtype=torch.float32)
    dzw_s1 = torch.full((nz_s - 1, nc_s), 500.0, device=dev, dtype=torch.float32)
    dispatch_crm_sgs_metal(r_s, u_s, v_s, w_s, th_s, 1250.0, 1250.0, dz_s1, dzw_s1, float(C.GRAVITY))
    del dz_s1, dzw_s1

    dz_s2 = torch.full((nz_s, nc_s), 375.0, device=dev, dtype=torch.float32)
    dzw_s2 = torch.full((nz_s - 1, nc_s), 375.0, device=dev, dtype=torch.float32)
    dispatch_crm_sgs_metal(r_s, u_s, v_s, w_s, th_s, 1250.0, 1250.0, dz_s2, dzw_s2, float(C.GRAVITY))
    ws_sgs = _SGS_WS_CACHE[(dev.type, dev_idx, nz_s, nc_s, ny_s, nx_s, nc_s)]
    exp_cs = _scotti_cs_lam2(dz_s2, 1250.0, 1250.0, 0.18)
    rel_cs = float(((ws_sgs["cs_lam2"] - exp_cs).abs() / torch.clamp(exp_cs.abs(), min=1.0e-12)).max().item())
    assert rel_cs < 1.0e-6, f"Stale cs_lam2 detected: rel_err={rel_cs}"


def test_host_rk3_cfl_margin_and_hysteresis_deadband() -> None:
    """Verify host RK3 CFL margin (1.10 / 1.15), refresh cadence (8), FCT margin, and 10% / 6-sample hysteresis."""
    import math
    from pathlib import Path

    src = Path("src/aoba/coupled_model.py").read_text(encoding="utf-8")
    assert "_cad_u = 8\n" in src
    assert "u_cfl_eff = min(u_cfl_cap, max(85.0, 1.15 * float(_u_samp[1])))" in src
    assert "dt_adv_host = min(900.0, 1.10 * dc_min / u_cfl_eff)" in src
    assert "dt_adv_host = min(900.0, 1.10 * dc_min / u_cfl_ref)" in src
    assert "1.10 * float(dc_min) / _u_ref_full" in src
    assert "1.10 * dc_min / _u_cfl_hys" in src
    assert "1.32 * dc_min" not in src
    assert "1.20 * dc_min" not in src
    assert "if _low_cnt >= 6:" in src
    assert "if low_cnt >= 6:" in src
    scvt_src = Path("src/aoba/scvt_dynamics.py").read_text(encoding="utf-8")
    assert "(1.15 * cfl_out) / 0.85" in scvt_src

    dc_min, dt, u_cap = 95300.0, 720.0, 320.0

    def _step(cache: dict, u_max: float) -> int:
        u_eff = min(u_cap, max(85.0, 1.15 * u_max))
        nh = max(1, int(math.ceil(dt / max(min(900.0, 1.10 * dc_min / u_eff), 1.0))))
        prev = int(cache.get("_cg_hw_nhdyn", 1))
        if nh >= prev:
            cache["_cg_hw_nhdyn"] = nh
            cache["_cg_hw_nhdyn_low_cnt"] = 0
            return nh
        u_hys = min(u_cap, max(85.0, 1.10 * u_eff))
        nh_hys = max(1, int(math.ceil(dt / max(min(900.0, 1.10 * dc_min / u_hys), 1.0))))
        cnt = int(cache.get("_cg_hw_nhdyn_low_cnt", 0))
        cnt = cnt + 1 if nh_hys < prev else 0
        if cnt >= 6:
            cache["_cg_hw_nhdyn"] = nh
            cache["_cg_hw_nhdyn_low_cnt"] = 0
            return nh
        cache["_cg_hw_nhdyn_low_cnt"] = cnt
        return prev

    # Spike raises n_hdyn to 2 immediately; 120 m/s stays inside [115.1, 126.6] deadband and holds n_hdyn=2
    cache: dict = {}
    assert _step(cache, 135.0) == 2
    for _ in range(10):
        assert _step(cache, 120.0) == 2
        assert cache["_cg_hw_nhdyn_low_cnt"] == 0
    # Below 115.1 m/s requires 6 consecutive refreshes to step down from 2 -> 1
    for i in range(1, 6):
        assert _step(cache, 105.0) == 2
        assert cache["_cg_hw_nhdyn_low_cnt"] == i
    assert _step(cache, 105.0) == 1
    assert cache["_cg_hw_nhdyn_low_cnt"] == 0
