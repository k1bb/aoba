"""Regression tests for all v12 audit fixes (Phases A–F)."""

from __future__ import annotations

import math

import pytest
import torch

from aoba import aerosols as _aerosols
from aoba import constants as C
from aoba import surface as _sfc
from aoba.aerosols import (
    BC_ANTHRO_PHIL_INIT,
    init_natural_aerosol_state,
    step_natural_aerosols_column,
)
from aoba.coupled_model import (
    AOBAConfig,
    init_aoba_model,
    resolve_effective_crm_grid,
    step_aoba_model,
)
from aoba.crm_self_distill import (
    init_crm_self_distill_state,
    init_rad_self_distill_state,
)
from aoba.gravity_wave import _deposit_sp_lid_gw_flux, compute_nonorographic_gwd
from aoba.io_zarr import _build_zarr_encoding
from aoba.microphysics_6class import step_microphysics_six_class_2m
from aoba.ocean_bgc import solve_surface_carbonate_mocsy
from aoba.ocean_coupler import (
    atm_to_ocn_conservative_flux,
    build_ocean_atmos_coupler,
)
from aoba.orography import compute_orographic_drag_lott_miller
from aoba.ozone_chemistry import CH4_H2O_YIELD, step_stratospheric_ch4_oxidation
from aoba.params import default_config_dict
from aoba.planetary_presets import apply_planet_constants, sync_annual_time_constants
from aoba.radiation import compute_four_band_radiation
from aoba.radiation_ckd import compute_ckd_radiation
from aoba.runtime import global_sum, resolve_device_index
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import (
    SURF_LAND,
    _ocean_seaice_post_core,
    compute_root_zone_weights_and_water,
    compute_surface_albedos,
    init_surface_state,
    step_multilayer_soil_hydrology,
)
from aoba.thermodynamics import diagnose_pressure_temperature


def test_phase_a_sp_lid_gw_sign_saturation_and_mask() -> None:
    nz, nc = 12, 3
    z_w = torch.linspace(0.0, 48000.0, nz + 1).unsqueeze(1).expand(nz + 1, nc)
    z_rel_c = 0.5 * (z_w[:-1] + z_w[1:])
    dz_c = z_w[1:] - z_w[:-1]
    rho_d = torch.exp(-z_rel_c / 7000.0)
    theta_v = 300.0 * torch.exp(z_rel_c / 28000.0)
    u_cell = torch.full((nz, nc), 5.0)
    v_cell = torch.zeros_like(u_cell)
    tau_x = torch.tensor([0.05, 0.0, -0.04])
    tau_y = torch.zeros(nc)
    k_h = 2.0 * math.pi / 200000.0

    du, dv = _deposit_sp_lid_gw_flux(
        rho_d=rho_d, theta_v=theta_v, u_cell=u_cell, v_cell=v_cell,
        z_rel_c=z_rel_c, dz_c=dz_c, sp_gw_tau_x=tau_x, sp_gw_tau_y=tau_y,
        k_lid=6, k_h=k_h,
    )
    # Positive upward pseudomomentum flux (+rho u'w') deposited above lid accelerates mean flow positively
    assert float(du[6:, 0].sum()) > 0.0
    assert float(du[6:, 2].sum()) < 0.0
    assert torch.allclose(du[:6], torch.zeros_like(du[:6]))
    assert torch.allclose(dv, torch.zeros_like(dv))

    # Non-masked cells in compute_nonorographic_gwd must ignore sp_gw_tau_x when sp_gw_mask == 0
    mesh = build_scvt_mesh(0)
    nc_m = mesh.n_cells
    pres_c = 1.0e5 * torch.exp(-z_rel_c[:, :1] / 7000.0).expand(nz, nc_m)
    du_zero, _ = compute_nonorographic_gwd(
        mesh=mesh,
        rho_d=rho_d[:, :1].expand(nz, nc_m),
        pres_c=pres_c,
        u_cell=u_cell[:, :1].expand(nz, nc_m),
        v_cell=v_cell[:, :1].expand(nz, nc_m),
        theta_m=theta_v[:, :1].expand(nz, nc_m),
        z_rel_c=z_rel_c[:, :1].expand(nz, nc_m),
        dz_c=dz_c[:, :1].expand(nz, nc_m),
        q_conv_c=torch.zeros((nz, nc_m)),
        dt=600.0,
        sp_gw_tau_x=torch.zeros(nc_m),
        sp_gw_tau_y=torch.zeros(nc_m),
        k_sp_lid=6,
        sp_gw_mask=torch.ones(nc_m),
    )
    du_masked_out, _ = compute_nonorographic_gwd(
        mesh=mesh,
        rho_d=rho_d[:, :1].expand(nz, nc_m),
        pres_c=pres_c,
        u_cell=u_cell[:, :1].expand(nz, nc_m),
        v_cell=v_cell[:, :1].expand(nz, nc_m),
        theta_m=theta_v[:, :1].expand(nz, nc_m),
        z_rel_c=z_rel_c[:, :1].expand(nz, nc_m),
        dz_c=dz_c[:, :1].expand(nz, nc_m),
        q_conv_c=torch.zeros((nz, nc_m)),
        dt=600.0,
        sp_gw_tau_x=torch.full((nc_m,), 0.05),
        sp_gw_tau_y=torch.zeros(nc_m),
        k_sp_lid=6,
        sp_gw_mask=torch.zeros(nc_m),
    )
    assert torch.allclose(du_masked_out, du_zero)


def test_phase_b_1d_safety_and_six_class_w_eff() -> None:
    # 1. 1D inputs on ocean_bgc carbonate solver and radiation solvers should never raise indexing errors
    dic = torch.full((4,), 2050.0)
    alk = torch.full((4,), 2300.0)
    t_ocn = torch.full((4,), 290.0)
    sal = torch.full((4,), 35.0)
    wet = torch.ones((4,))
    pco2, ph, co2_star = solve_surface_carbonate_mocsy(dic, alk, t_ocn, sal, wet)
    assert pco2.shape == (4,) and torch.isfinite(pco2).all() and torch.isfinite(ph).all()

    nz = 6
    pres_w = torch.linspace(100000.0, 5000.0, nz + 1)
    pres_c = 0.5 * (pres_w[:-1] + pres_w[1:])
    temp_w = torch.linspace(290.0, 220.0, nz + 1)
    temp_c = 0.5 * (temp_w[:-1] + temp_w[1:])
    dz_c = torch.full((nz,), 2500.0)
    rho_d = pres_c / (C.R_D * temp_c)
    qv = torch.full((nz,), 5.0e-3)
    qc = torch.zeros((nz,))
    qi = torch.zeros((nz,))
    out_4b = compute_four_band_radiation(
        pres_c, pres_w, temp_c, temp_w, dz_c, rho_d, qv, qc, qi,
        t_sfc=torch.tensor(290.0), albedo_vis=torch.tensor(0.2), albedo_nir=torch.tensor(0.2),
        mu0=torch.tensor(0.5), s_toa=torch.tensor(1361.0),
    )
    out_ckd = compute_ckd_radiation(
        pres_c, pres_w, temp_c, temp_w, dz_c, rho_d, qv, qc, qi,
        t_sfc=torch.tensor(290.0), albedo_vis=torch.tensor(0.2), albedo_nir=torch.tensor(0.2),
        mu0=torch.tensor(0.5), s_toa=torch.tensor(1361.0),
    )
    assert torch.isfinite(out_4b.q_rad_net).all()
    assert torch.isfinite(out_ckd.q_rad_net).all()

    # 2. w_eff must modulate cloud-droplet activation in step_microphysics_six_class_2m
    nc = 2
    rho = torch.full((nz, nc, 1, 1), 1.0)
    th_m = torch.full((nz, nc, 1, 1), 290.0)
    q_v = torch.full((nz, nc, 1, 1), 0.015)
    q_c = torch.full_like(rho, 1.0e-3)
    q_i = torch.zeros_like(rho)
    z_zeros = torch.zeros_like(rho)
    nc_num = torch.zeros_like(rho)
    ni_num = torch.zeros_like(rho)
    dz = torch.full((nz, nc), 500.0)
    ccn = torch.full((nz, nc, 1, 1), 2.0e8)
    w_weak = torch.full((nz, nc, 1, 1), 0.08)
    w_strong = torch.full((nz, nc, 1, 1), 4.0)
    res_weak = step_microphysics_six_class_2m(
        rho, th_m, q_v, q_c, q_i, z_zeros, z_zeros, z_zeros,
        nc_num, ni_num, z_zeros, z_zeros, z_zeros, dz, dt=60.0,
        ccn_aero_sub=ccn, w_eff=w_weak, dx_m=4000.0,
    )
    res_strong = step_microphysics_six_class_2m(
        rho, th_m, q_v, q_c, q_i, z_zeros, z_zeros, z_zeros,
        nc_num, ni_num, z_zeros, z_zeros, z_zeros, dz, dt=60.0,
        ccn_aero_sub=ccn, w_eff=w_strong, dx_m=4000.0,
    )
    # Index 7 is n_c_new
    assert float(res_strong[7].mean()) > float(res_weak[7].mean())


def test_phase_c_physics_and_conservation() -> None:
    # 1. Surface cold-start aquifer, deep bedrock, skin/leaf temperature initialization
    surf_type = torch.full((2,), SURF_LAND, dtype=torch.int32)
    sfc = init_surface_state(surf_type=surf_type, t_init=285.0)
    assert torch.all(sfc.w_aquifer_mm >= 0.0)
    assert torch.all(sfc.t_soil_deep == sfc.t_soil[-1])
    assert torch.allclose(sfc.t_gnd_skin, sfc.t_soil[0])

    # 2. Permafrost baseflow impedance (frozen f_ice[-1] = 0 blocks drainage vs unfrozen = 1)
    w_liq_warm = torch.full((5, 1), 0.35)
    w_ice_warm = torch.zeros((5, 1))
    w_liq_cold = torch.tensor([[0.05], [0.05], [0.05], [0.05], [0.02]])
    w_ice_cold = torch.tensor([[0.30], [0.30], [0.30], [0.30], [0.33]])
    aq0 = torch.tensor([1000.0])
    _, _, sub_warm, _ = step_multilayer_soil_hydrology(
        w_liq_warm, w_ice_warm,
        torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1),
        torch.zeros(1), torch.full((1,), 100.0), torch.tensor([False]),
        dt=3600.0, w_aquifer_mm=aq0, return_aquifer=True,
    )
    _, _, sub_cold, _ = step_multilayer_soil_hydrology(
        w_liq_cold, w_ice_cold,
        torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1),
        torch.zeros(1), torch.full((1,), 100.0), torch.tensor([False]),
        dt=3600.0, w_aquifer_mm=aq0, return_aquifer=True,
    )
    assert float(sub_warm[0]) > 5.0 * float(sub_cold[0])

    # 3. Peat organic carbon alters root-zone PAW and boosts saturated storage capacity
    w_liq_sat_min = torch.full((5, 1), 0.43)
    w_liq_sat_peat = torch.full((5, 1), 0.80)
    s_cap_deep = torch.tensor([1500.0])
    w_min, _, _ = compute_root_zone_weights_and_water(w_liq_sat_min, s_cap_deep, f_org_soil=None)
    w_peat, _, _ = compute_root_zone_weights_and_water(
        w_liq_sat_peat, s_cap_deep, f_org_soil=torch.full((5, 1), 0.8)
    )
    assert float(w_peat[0]) > 1.5 * float(w_min[0])

    # 4. Canopy snow increases land surface albedo
    mu0 = torch.full((2,), 0.6)
    sfc.bio.lai.fill_(3.0)
    sfc.w_snow_canopy.zero_()
    alb_dry = compute_surface_albedos(sfc, mu0)
    sfc.w_snow_canopy.fill_(5.0)
    alb_sn = compute_surface_albedos(sfc, mu0)
    assert float(alb_sn[0][0]) > float(alb_dry[0][0])

    # 5. Melt pond drains in warm season (f_pond_new < f_pond with 6-day tau_drain when no melt occurs)
    ocn_res = _ocean_seaice_post_core(
        t_ocean_ml=torch.full((1,), 272.0), t_ocean_ml_comp=torch.zeros(1),
        h_ocean_ml=torch.full((1,), 50.0), m_seaice=torch.full((1,), 500.0),
        t_seaice=torch.full((1,), 272.65), swe_seaice=torch.zeros(1),
        f_ice=torch.ones(1), qsat_ow=torch.full((1,), 0.0035), qsat_si=torch.full((1,), 0.0035),
        ga_h_o=torch.full((1,), 0.01), ga_q_o=torch.full((1,), 0.01),
        rho_sfc=torch.full((1,), 1.25), cp_air=torch.full((1,), C.CP_D),
        t_air_sfc=torch.full((1,), 272.65), qv_1=torch.full((1,), 0.0035),
        sw_abs=torch.zeros(1), sw1_dir_down=torch.zeros(1),
        sw1_dif_down=torch.zeros(1), sw2_dir_down=torch.zeros(1),
        sw2_dif_down=torch.zeros(1), lw_down=torch.full((1,), 295.0),
        precip_snow=torch.zeros(1), mu0=torch.zeros(1), dt=86400.0,
        f_pond=torch.tensor([0.11]), return_f_pond=True,
    )
    assert 0.07 < float(ocn_res[-1][0]) < 0.11

    # 6. CH4 -> H2O yield 1.6 and isothermal T preservation
    assert math.isclose(CH4_H2O_YIELD, 1.6, rel_tol=1e-6)
    nz_s = 4
    p_s = torch.tensor([[500.0], [2000.0], [5000.0], [80000.0]])
    t_orig = torch.tensor([[240.0], [220.0], [210.0], [285.0]])
    qv_orig = torch.full((nz_s, 1), 2.5e-6)
    rho_s = p_s / (C.R_D * t_orig * (1.0 + C.RV_OVER_RD * qv_orig))
    exn = torch.pow(p_s / C.P_REF, C.KAPPA_D)
    thm_orig = (t_orig / exn) * (1.0 + C.RV_OVER_RD * qv_orig)
    atmos_s = type("A", (), {"rho_d": rho_s.clone(), "theta_m": thm_orig.clone(), "q_v": qv_orig.clone(), "q_n": qv_orig.clone()})()
    step_stratospheric_ch4_oxidation(atmos_s, None, dt=30.0 * C.SECONDS_PER_DAY, ch4_ppmv=1.8, mu0=torch.ones(1))
    assert float(atmos_s.q_v[0, 0]) > float(qv_orig[0, 0])
    _, _, t_post = diagnose_pressure_temperature(atmos_s.rho_d, atmos_s.theta_m, atmos_s.q_v)
    assert torch.allclose(t_post, t_orig, atol=1.0e-3)

    # 7. BC_ANTHRO_PHIL_INIT == 0.15 and fresh BC emission dilutes hydrophilic fraction
    assert math.isclose(BC_ANTHRO_PHIL_INIT, 0.15, rel_tol=1e-6)
    st_aero = init_natural_aerosol_state(nz_s, 1, torch.device("cpu"), torch.float32)
    st_aero.q_bc.fill_(1.0e-9)
    st_aero.f_bc_phil.fill_(0.9)
    step_natural_aerosols_column(
        aero=st_aero,
        rho_d=rho_s, dz_c=torch.full_like(p_s, 1000.0),
        surf_type=torch.tensor([SURF_LAND]), sst_k=torch.tensor([285.0]),
        u10_ms=torch.tensor([3.0]), f_seaice=torch.zeros(1), precip_rate=torch.zeros(1),
        dt=1800.0, anthro_bc_kg_m2s=torch.tensor([1.0e-7]), enable_natural_sources=False,
    )
    assert float(st_aero.f_bc_phil[0, 0]) < 0.9

    # 8. Ocean coupler non_negative=True preserves parent sum and non-negativity across steep gradients
    atm_m = build_scvt_mesh(0)
    ocn_m = build_scvt_mesh(2)
    coupler = build_ocean_atmos_coupler(atm_m, ocn_m)
    f_atm = torch.zeros(atm_m.n_cells)
    f_atm[coupler.atm_ocn_mask] = 0.01
    wet_parents = torch.nonzero(coupler.atm_ocn_mask, as_tuple=False).reshape(-1)
    assert wet_parents.numel() > 0
    f_atm[int(wet_parents[0])] = 100.0
    out_nn = atm_to_ocn_conservative_flux(coupler, f_atm, non_negative=True)
    assert float(out_nn.min()) >= 0.0
    src_tot = float((f_atm * coupler.atm_area * coupler.atm_ocn_mask.to(f_atm.dtype)).sum())
    dst_tot = float((out_nn * coupler.ocn_wet_area).sum())
    assert math.isclose(src_tot, dst_tot, rel_tol=1e-4)


def test_phase_d_e_f_gcrm_multigpu_and_config() -> None:
    # Phase D: non-SP collapses effective CRM grid to (1, 1) and runs cleanly
    cfg_gcrm = AOBAConfig(
        glevel=0, nz=8, z_top=16000.0, z_sponge_base=12000.0,
        enable_superparam=False, crm_nx=8, crm_ny=4, use_earth2014=False,
        rad_scheme="four_band", microphysics_scheme="six_class_2m",
    )
    assert resolve_effective_crm_grid(cfg_gcrm) == (1, 1)
    model = init_aoba_model(cfg_gcrm, device="cpu")
    assert model.crm.rho_d.shape[2:] == (1, 1)
    step_aoba_model(model)

    # Gray-zone OGWD attenuation and enable_oro_gwd default
    defaults = default_config_dict()
    assert defaults["forcing"]["enable_oro_gwd"] is True
    assert defaults["output"]["days_per_year"] == 0.0

    nz, nc = 8, 2
    rho = torch.ones((nz, nc))
    u = torch.full((nz, nc), 18.0)
    v = torch.zeros_like(u)
    z_rel = torch.linspace(200.0, 14000.0, nz).unsqueeze(1).expand(nz, nc)
    thm = 285.0 + 0.006 * z_rel
    dz = torch.full((nz, nc), 2000.0)
    sigma = torch.full((nc,), 400.0)
    slope = torch.full((nc,), 0.02)
    aniso = torch.full((nc,), 0.5)
    angle = torch.zeros(nc)
    du_coarse, _ = compute_orographic_drag_lott_miller(
        rho, u, v, thm, z_rel, dz, sigma, slope, aniso, angle, dt=600.0, dx_m=200000.0,
    )
    du_fine, _ = compute_orographic_drag_lott_miller(
        rho, u, v, thm, z_rel, dz, sigma, slope, aniso, angle, dt=600.0, dx_m=5000.0,
    )
    assert float(du_coarse.abs().max()) > 5.0 * float(du_fine.abs().max())

    # Zarr auto-chunking respects max_chunk_bytes
    import xarray as xr

    ds_big = xr.Dataset({"big": (("x", "y"), torch.zeros((200, 200)).numpy())})
    enc = _build_zarr_encoding(ds_big, max_chunk_bytes=16 * 1024)
    chunks = enc["big"]["chunks"]
    assert chunks[0] * chunks[1] * 4 <= 16 * 1024

    # Phase E: resolve_device_index, global_sum, global_cell_ids cohort determinism
    assert resolve_device_index(torch.device("cpu")) == 0
    t_sum = torch.tensor([1.5, 2.5])
    assert math.isclose(float(global_sum(t_sum.sum())), 4.0, rel_tol=1e-6)
    gids = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    crm_st = init_crm_self_distill_state(4, 8, torch.device("cpu"), global_cell_ids=gids)
    rad_st = init_rad_self_distill_state(4, 8, torch.device("cpu"), global_cell_ids=gids)
    exp_cohorts = ((gids * 2654435761) % 13).to(torch.int64)
    assert torch.equal(crm_st.cohort_id, exp_cohorts)
    assert torch.equal(rad_st.cohort_id, exp_cohorts)

    # Phase F: apply_planet_constants triggers sync_annual_time_constants & sync_rebound_constants
    orig_sec_day = C.SECONDS_PER_DAY
    try:
        C.SECONDS_PER_DAY = 88775.0
        sync_annual_time_constants()
        assert math.isclose(_aerosols.BC_AGE_TAU_S, 1.5 * 88775.0, rel_tol=1e-6)
        assert math.isclose(_sfc.TAU_BASEFLOW_S, 90.0 * 88775.0, rel_tol=1e-6)
        apply_planet_constants("mars_like")
        assert math.isclose(C.GRAVITY, 3.711, rel_tol=1e-6)
    finally:
        C.SECONDS_PER_DAY = orig_sec_day
        apply_planet_constants("earth")
        sync_annual_time_constants()


def test_deep_root_aquifer_capillary_recharge_conservation_and_parity() -> None:
    """Verify exact soil+aquifer mass conservation, permafrost blocking, and CPU-GPU parity."""
    from aoba.surface import (
        RHO_WATER,
        SOIL_LAYER_DEPTHS,
        step_multilayer_soil_hydrology,
    )

    dz = torch.tensor(SOIL_LAYER_DEPTHS, dtype=torch.float32).unsqueeze(1)
    # Col 0: dry deep soil + full root + rich aquifer -> active capillary recharge
    # Col 1: frozen layer 4 -> f_ice[-1] ~ 0 blocks recharge
    # Col 2: empty aquifer -> zero recharge
    w_liq = torch.tensor([
        [0.10, 0.05, 0.10],
        [0.12, 0.05, 0.12],
        [0.14, 0.05, 0.14],
        [0.15, 0.05, 0.15],
        [0.14, 0.02, 0.14],
    ], dtype=torch.float32)
    w_ice = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.40, 0.0],
    ], dtype=torch.float32)
    aq0 = torch.tensor([600.0, 600.0, 0.0], dtype=torch.float32)
    s_root = torch.full((3,), 600.0)
    z0 = torch.zeros(3)
    is_ice = torch.zeros(3, dtype=torch.bool)
    dt = 86400.0

    wl_cpu, sfc_cpu, sub_cpu, aq_cpu = step_multilayer_soil_hydrology(
        w_liq, w_ice, z0, z0, z0, z0, z0, s_root, is_ice,
        dt=dt, w_aquifer_mm=aq0, return_aquifer=True,
    )
    # Exact column water conservation (Δsoil + Δaq + runoff * dt == 0 when P=E=0)
    m_before = (w_liq * dz * RHO_WATER).sum(dim=0) + aq0
    m_after = (wl_cpu * dz * RHO_WATER).sum(dim=0) + aq_cpu + (sfc_cpu + sub_cpu) * dt
    assert torch.allclose(m_before, m_after, atol=1.0e-3, rtol=1.0e-5)

    # Col 0 gains bottom-layer soil moisture from aquifer; Col 1 (frozen) & Col 2 (empty aq) stay dry at layer 4
    assert float(wl_cpu[4, 0]) > float(w_liq[4, 0]) + 1.0e-3
    assert float(aq_cpu[0]) < float(aq0[0]) - 2.0
    assert float(wl_cpu[4, 1]) <= float(w_liq[4, 1]) + 1.0e-4
    assert float(wl_cpu[4, 2]) <= float(w_liq[4, 2]) + 1.0e-4

    import os
    if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
        dev = torch.device("mps")
        wl_g, sfc_g, sub_g, aq_g = step_multilayer_soil_hydrology(
            w_liq.to(dev), w_ice.to(dev), z0.to(dev), z0.to(dev), z0.to(dev), z0.to(dev), z0.to(dev),
            s_root.to(dev), is_ice.to(dev), dt=dt, w_aquifer_mm=aq0.to(dev), return_aquifer=True,
        )
        assert float((wl_g.cpu() - wl_cpu).abs().max().item()) < 1.0e-5
        assert float((aq_g.cpu() - aq_cpu).abs().max().item()) < 1.0e-2
        assert float((sub_g.cpu() - sub_cpu).abs().max().item()) < 1.0e-6

    # Deep-rooted forest macropore infiltration under heavy convective rain (~50 mm/h) with dry subsoil
    rain_heavy = torch.full((3,), 50.0 / 3600.0, dtype=torch.float32)  # kg m^-2 s^-1
    w_liq_dry_sub = torch.tensor([
        [0.24, 0.24, 0.24],
        [0.20, 0.20, 0.20],
        [0.20, 0.20, 0.20],
        [0.20, 0.20, 0.20],
        [0.20, 0.20, 0.20],
    ], dtype=torch.float32)
    w_ice_z = torch.zeros_like(w_liq_dry_sub)
    aq_low = torch.full((3,), 40.0, dtype=torch.float32)
    s_root_var = torch.tensor([450.0, 40.0, 450.0], dtype=torch.float32)
    wl_r, sfc_r, sub_r, aq_r = step_multilayer_soil_hydrology(
        w_liq_dry_sub, w_ice_z, rain_heavy, z0, z0, z0, z0,
        s_root_var, is_ice, dt=720.0, w_aquifer_mm=aq_low, return_aquifer=True,
    )
    infil_frac = 1.0 - float(sfc_r[0].item()) / float(rain_heavy[0].item())
    assert infil_frac > 0.85, f"Expected >85% deep-root convective infiltration, got {infil_frac:.3f}"
    m_r0 = (w_liq_dry_sub * dz * RHO_WATER).sum(dim=0) + aq_low + rain_heavy * 720.0
    m_r1 = (wl_r * dz * RHO_WATER).sum(dim=0) + aq_r + (sfc_r + sub_r) * 720.0
    assert torch.allclose(m_r0, m_r1, atol=1.0e-3, rtol=1.0e-5)
    if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
        dev = torch.device("mps")
        wl_rg, sfc_rg, sub_rg, aq_rg = step_multilayer_soil_hydrology(
            w_liq_dry_sub.to(dev), w_ice_z.to(dev), rain_heavy.to(dev), z0.to(dev), z0.to(dev), z0.to(dev), z0.to(dev),
            s_root_var.to(dev), is_ice.to(dev), dt=720.0, w_aquifer_mm=aq_low.to(dev), return_aquifer=True,
        )
        assert float((wl_rg.cpu() - wl_r).abs().max().item()) < 1.0e-5
        assert float((sfc_rg.cpu() - sfc_r).abs().max().item()) < 1.0e-6
        assert float((aq_rg.cpu() - aq_r).abs().max().item()) < 1.0e-2


def test_ogcm_stride_no_double_sync_oscillation() -> None:
    """Verify ocean_stride > 1 with ogcm_3d never double-invokes _sync_sfc_sub_from_ocean()."""
    from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
    from aoba.ocean_coupler import ocn_to_atm_mean

    cfg = AOBAConfig(
        glevel=3, ocean_glevel=4, nz=18, z_top=36000.0, dt_host=720.0,
        ocean_mode="ogcm_3d", ocean_grid_mode="bc", ocean_stride=4,
        enable_superparam=True, crm_nx=4, crm_ny=1, crm_sfc_tiles=4,
    )
    m = init_aoba_model(cfg, device="cpu")
    is_o = m.sfc.surf_type == 0
    ocn_wet = m.ocn_sfc.surf_type == 0
    for s in range(12):
        step_aoba_model(m)
        if (s + 1) % 4 == 0:
            t_mean = ocn_to_atm_mean(m.ocn_coupler, m.ocn_sfc.t_ocean_ml)[is_o]
            err = float((m.sfc.t_ocean_ml[is_o] - t_mean).abs().max().item())
            assert err < 1.0e-4, f"Double-sync SST divergence at step {s+1}: max_err={err}"
            assert float(m.sfc.t_ocean_ml[is_o].max().item()) <= float(m.ocn_sfc.t_ocean_ml[ocn_wet].max().item()) + 1.0e-2
            sub_mean = m.sfc_sub.t_ocean_ml.view(m.mesh.n_cells, -1).mean(dim=-1)[is_o]
            assert float((m.sfc.t_ocean_ml[is_o] - sub_mean).abs().max().item()) < 1.0e-3


def test_surface_part_cache_not_serialized_and_device_checked() -> None:
    """Verify _part_cache is omitted/cleared during checkpoint save/restore and validates device."""
    import importlib.util
    from pathlib import Path
    from aoba.surface import _get_surface_partition_cache, init_surface_state

    spec = importlib.util.spec_from_file_location(
        "run_aoba_mod",
        str(Path(__file__).resolve().parents[1] / "scripts" / "run_aoba.py"),
    )
    assert spec is not None and spec.loader is not None
    run_aoba_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_aoba_mod)

    n_tot = 2048
    st = torch.zeros(n_tot, dtype=torch.long)
    st[:500] = 1
    sfc = init_surface_state(st)
    res0 = _get_surface_partition_cache(sfc)
    assert res0 is not None and hasattr(sfc, "_part_cache")

    ser = run_aoba_mod._serialize_surface(sfc)
    assert "_part_cache" not in ser
    assert all(not k.startswith("_") for k in ser.keys())
    assert all(not bk.startswith("_") for bk in ser["bio"].keys())

    # Legacy checkpoint poisoning check: inject fake stale CPU/meta _part_cache into payload
    sfc2 = init_surface_state(st.clone())
    ser_legacy = dict(ser)
    ser_legacy["_part_cache"] = (("stale",), ("bad",))
    run_aoba_mod._restore_surface(sfc2, ser_legacy, torch.device("cpu"))
    assert getattr(sfc2, "_part_cache", None) is None

    # Direct device-mismatch defense inside _get_surface_partition_cache
    stale_key = (int(sfc2.surf_type.data_ptr()), int(getattr(sfc2, "_surf_type_version", 0)), n_tot, str(sfc2.surf_type.device))
    meta_idx = torch.empty(10, dtype=torch.long, device="meta")
    sfc2._part_cache = (stale_key, (meta_idx, meta_idx, meta_idx.bool(), meta_idx.bool(), meta_idx.bool()))  # type: ignore[attr-defined]
    rebuilt = _get_surface_partition_cache(sfc2)
    assert rebuilt is not None and rebuilt[0].device == sfc2.surf_type.device
