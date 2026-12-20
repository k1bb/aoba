"""Regression tests for all v11 audit remediations (Phases 3-6)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from aoba import biosphere as _bio
from aoba import constants as C
from aoba.aerosols import (
    BC_AGE_TAU_S,
    BC_FIRE_PHIL_INIT,
    LW_K_ABS_BC,
    compute_arg00_ccn_m3,
    init_natural_aerosol_state,
    step_natural_aerosols_column,
)
from aoba.cmip7_diag import CMIP7_META, CMIP7MonthlyAccumulator, sample_cmip7_fields
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.gravity_wave import _deposit_sp_lid_gw_flux
from aoba.land_carbon import init_land_carbon_state, step_land_carbon_and_fire
from aoba.maml_land_subgrid import (
    distribute_lulcc_to_maml_tiles,
    init_maml_subgrid_land_state,
    step_maml_wetlands_lakes,
)
from aoba.microphysics import compute_natural_ccn_inp
from aoba.ocean_coupler import (
    apply_atm_surface_increments_to_ocn_sfc,
    atm_to_ocn_conservative_flux,
    build_ocean_atmos_coupler,
)
from aoba.ocean_ogcm import GM_SLOPE_MAX, SHEAR_NU_0, SHEAR_RI_0
from aoba.ozone_chemistry import step_stratospheric_ch4_oxidation
from aoba.params import default_config_dict
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import (
    DSL_DMAX_MM,
    SURF_LAND,
    SURF_OCEAN,
    _land_post_newton_core,
    _ocean_seaice_post_core,
    _surface_land_pre_newton_core,
    compute_surface_albedos,
    init_surface_state,
    step_multilayer_soil_hydrology,
    step_multilayer_soil_thermodynamics,
)


def test_phase3_arg00_ccn_and_no_double_counting() -> None:
    nz, nc = 4, 2
    rho_d = torch.ones((nz, nc))
    q_zero = torch.zeros((nz, nc))
    q_so4_low = torch.full((nz, nc), 1.0e-10)
    q_so4_hi = torch.full((nz, nc), 2.0e-9)

    ccn_low = compute_arg00_ccn_m3(rho_d, q_zero, q_so4_low, q_zero, q_zero, w_eff=0.5)
    ccn_hi = compute_arg00_ccn_m3(rho_d, q_zero, q_so4_hi, q_zero, q_zero, w_eff=0.5)
    ccn_w2 = compute_arg00_ccn_m3(rho_d, q_zero, q_so4_hi, q_zero, q_zero, w_eff=2.0)

    assert float(ccn_low.min()) > 0.0
    assert torch.all(ccn_hi > ccn_low)
    assert torch.all(ccn_w2 > ccn_hi)

    # When ccn_aero is supplied to compute_natural_ccn_inp, it must NOT double-count baseline CCN_OCEAN/LAND
    temp_k = torch.full((nz, nc), 280.0)
    w_up = torch.full((nz, nc), 0.4)
    u10 = torch.full((nc,), 15.0)
    is_land = torch.tensor([True, False])
    supplied = torch.full((nz, nc), 1.2e8)
    n_act_with, _ = compute_natural_ccn_inp(
        rho_d=rho_d, temp=temp_k, w_eff=w_up, is_ocean=~is_land, u_sfc=u10, q_dust=None, ccn_aero=supplied
    )
    # Without double-counting, ocean base (~90 cm^-3) and land base (95 cm^-3) are NOT added on top
    assert torch.allclose(n_act_with, supplied, rtol=1e-4)


def test_phase3_bc_aging_and_opt_constants() -> None:
    assert abs(LW_K_ABS_BC - 75.0) < 1e-6
    assert abs(BC_AGE_TAU_S - 1.5 * 86400.0) < 1e-3

    nz, nc = 6, 2
    aero = init_natural_aerosol_state(nz, nc, torch.device("cpu"))
    assert aero.f_bc_phil is not None
    assert aero.f_bc_phil.shape == (nz, nc)

    rho_d = torch.ones((nz, nc))
    dz_c = torch.full((nz, nc), 500.0)
    surf = torch.tensor([SURF_LAND, SURF_LAND], dtype=torch.int32)
    sst = torch.full((nc,), 290.0)
    u10 = torch.full((nc,), 4.0)
    f_ice = torch.zeros((nc,))
    precip = torch.zeros((nc,))
    fire_bc = torch.full((nc,), 1.0e-9)

    step_natural_aerosols_column(
        aero, rho_d, dz_c, surf, sst, u10, f_ice, precip, dt=1800.0,
        fire_bc_kg_m2s=fire_bc, fire_intensity_kw_m=torch.full((nc,), 500.0),
    )
    f_after_fire = aero.f_bc_phil.clone()
    # Hydrophobic fresh fire BC starts partially hydrophilic near BC_FIRE_PHIL_INIT (< 0.99)
    assert float(f_after_fire[0, 0]) > 0.0
    assert float(f_after_fire[0, 0]) < 0.99

    # Subsequent steps without fresh fire age f_bc_phil smoothly toward 1.0 with tau = 1.5 d
    step_natural_aerosols_column(
        aero, rho_d, dz_c, surf, sst, u10, f_ice, precip, dt=86400.0,
        fire_bc_kg_m2s=torch.zeros((nc,)),
    )
    assert float(aero.f_bc_phil[0, 0]) > float(f_after_fire[0, 0])


def test_phase3_stratospheric_ch4_sunlit_tape_recorder() -> None:
    nz, nc = 4, 3
    p_pa = torch.tensor([[95000.0], [10000.0], [3000.0], [10.0]]).expand(nz, nc)
    temp = torch.full((nz, nc), 220.0)
    q_v = torch.tensor([
        [0.01, 0.01, 0.01],
        [4.0e-6, 4.0e-6, 4.0e-6],   # 100 hPa cold-point level (must stay untouched)
        [1.0e-6, 8.0e-6, 1.0e-6],   # 30 hPa: col 0 dry sunlit, col 1 moist tape-recorder sunlit, col 2 dark
        [3.0e-6, 3.0e-6, 3.0e-6],
    ])
    rho_d = p_pa / (C.R_D * temp)
    exner = (p_pa / C.P_REF) ** C.KAPPA_D
    theta_m = (temp / exner) * (1.0 + C.RV_OVER_RD * q_v)
    atmos = SimpleNamespace(
        rho_d=rho_d,
        theta_m=theta_m,
        q_v=q_v.clone(),
        q_n=torch.zeros_like(q_v),
    )
    mu0 = torch.tensor([0.8, 0.8, 0.0])  # col 2 in polar night
    q_pre = atmos.q_v.clone()
    step_stratospheric_ch4_oxidation(atmos, crm=None, ch4_ppmv=2.0, dt=86400.0, mu0=mu0)

    # Below 70 hPa (row 0, row 1 at 100 hPa) untouched
    assert torch.allclose(atmos.q_v[1], q_pre[1], atol=1e-12)
    # 30 hPa sunlit dry column hydrates
    assert float(atmos.q_v[2, 0]) > float(q_pre[2, 0])
    # 30 hPa moist column is NOT artificially dehydrated (tape recorder preserved)
    assert float(atmos.q_v[2, 1]) >= float(q_pre[2, 1]) - 1e-12
    # 30 hPa dark polar-night column stays quiescent
    assert abs(float(atmos.q_v[2, 2]) - float(q_pre[2, 2])) < 1e-12


def test_phase3_sp_lid_gw_flux_handoff() -> None:
    nz, nc = 10, 2
    z_rel_c = torch.linspace(500.0, 25000.0, nz).unsqueeze(1).expand(nz, nc)
    dz_c = torch.full((nz, nc), 2500.0)
    rho_d = 1.2 * torch.exp(-z_rel_c / 7500.0)
    theta_v = 300.0 * torch.exp(z_rel_c / 30000.0)
    u_cell = torch.linspace(5.0, 30.0, nz).unsqueeze(1).expand(nz, nc)
    v_cell = torch.zeros_like(u_cell)
    tau_x = torch.tensor([0.05, -0.04])
    tau_y = torch.tensor([0.02, 0.01])

    du, dv = _deposit_sp_lid_gw_flux(
        rho_d, theta_v, u_cell, v_cell, z_rel_c, dz_c, tau_x, tau_y, k_lid=5, k_h=2.0 * math.pi / 200000.0
    )
    # Zero below lid, nonzero conservative deposition at/above lid
    assert torch.allclose(du[:5], torch.zeros_like(du[:5]))
    assert torch.allclose(dv[:5], torch.zeros_like(dv[:5]))
    assert float(du[5:].abs().sum()) > 0.0


def test_phase4_coupler_gradient_remap_and_ocean_constants() -> None:
    assert abs(SHEAR_NU_0 - 5.0e-3) < 1e-9
    assert abs(SHEAR_RI_0 - 0.70) < 1e-9
    assert abs(GM_SLOPE_MAX - 1.0e-2) < 1e-9
    assert "zostoga" in CMIP7_META

    atm_mesh = build_scvt_mesh(0)
    ocn_mesh = build_scvt_mesh(1)
    # All-ocean aqua test so coastal differences don't mask conservation
    atm_mesh.surf_type = torch.full((atm_mesh.n_cells,), SURF_OCEAN, dtype=torch.int32)
    ocn_mesh.surf_type = torch.full((ocn_mesh.n_cells,), SURF_OCEAN, dtype=torch.int32)

    coupler = build_ocean_atmos_coupler(atm_mesh, ocn_mesh, device=torch.device("cpu"))
    assert coupler.atm_grad_w is not None and coupler.ocn_offset_xyz is not None

    # Smooth zonal gradient field on atm grid
    atm_flux = torch.cos(atm_mesh.lat_cell) * torch.sin(atm_mesh.lon_cell) + 2.0
    ocn_flux = atm_to_ocn_conservative_flux(coupler, atm_flux)
    int_atm = float((atm_flux * coupler.atm_area).sum().item())
    int_ocn = float((ocn_flux * coupler.ocn_area).sum().item())
    assert abs(int_ocn - int_atm) / max(abs(int_atm), 1.0) < 1.0e-5

    # Non-extremum multi-child parents must produce smooth nonzero sub-cell gradients
    stds = []
    for p in range(atm_mesh.n_cells):
        siblings = (coupler.ocn_to_atm_idx == p).nonzero(as_tuple=False).reshape(-1)
        if siblings.numel() > 1:
            stds.append(float(ocn_flux[siblings].std().item()))
    n_varying = sum(1 for s in stds if s > 1.0e-3)
    assert n_varying >= 6
    assert max(stds) > 0.05


def test_phase4_seaice_salinity_freezing_melt_pond_and_zostoga() -> None:
    n = 2
    t_ml = torch.tensor([271.5, 271.5])
    comp0 = torch.zeros(n)
    h_ml = torch.full((n,), 20.0)
    m_si = torch.full((n,), 450.0)
    t_si = torch.full((n,), 272.5)
    swe_si = torch.tensor([0.0, 0.0])
    f_ice = torch.ones(n)
    qsat_ow = torch.full((n,), 3.4e-3)
    qsat_si = torch.full((n,), 3.4e-3)
    ga = torch.full((n,), 0.01)
    rho = torch.full((n,), 1.25)
    cp = torch.full((n,), 1005.0)
    t_air = torch.full((n,), 276.0)
    qv = torch.full((n,), 3.5e-3)
    sw1d = torch.full((n,), 250.0)
    sw1f = torch.full((n,), 50.0)
    sw2d = torch.full((n,), 200.0)
    sw2f = torch.full((n,), 30.0)
    lw_dn = torch.full((n,), 330.0)
    psnow = torch.zeros(n)
    mu0 = torch.full((n,), 0.6)
    s_ocn = torch.tensor([34.7, 5.0])  # saline ocean vs low-salinity Arctic shelf
    fp_in = torch.zeros(n)

    out = _ocean_seaice_post_core(
        t_ml, comp0, h_ml, m_si, t_si, swe_si, f_ice, qsat_ow, qsat_si,
        ga, ga, rho, cp, t_air, qv, torch.full((n,), 200.0),
        sw1d, sw1f, sw2d, sw2f, lw_dn, psnow, mu0, dt=1800.0,
        s_ocean_ml=s_ocn, f_pond=fp_in, return_f_pond=True,
    )
    assert len(out) == 11
    f_pond_next = out[10]
    assert torch.all(f_pond_next > 0.0)

    # Low-pond vs high-pond albedo check
    sfc = init_surface_state(torch.tensor([SURF_OCEAN, SURF_OCEAN], dtype=torch.int32), torch.full((n,), 271.5), torch.zeros(n))
    sfc.m_seaice = m_si.clone()
    sfc.f_pond = torch.tensor([0.0, 0.50])
    alb = compute_surface_albedos(sfc, mu0)
    assert float(alb[0][1]) < float(alb[0][0])  # VIS direct albedo drops over melt ponds

    # Steric sea-level anomaly zostoga check on a coupled state
    flat_cfg = {
        k: v
        for section in default_config_dict().values()
        if isinstance(section, dict)
        for k, v in section.items()
        if k in AOBAConfig.__dataclass_fields__
    }
    cfg = AOBAConfig(**{
        **flat_cfg,
        "glevel": 0, "nz": 8, "z_top": 16000.0, "z_sponge_base": 12000.0,
        "crm_nx": 2, "crm_ny": 1, "crm_dx": 8000.0, "use_earth2014": False,
        "ocean_mode": "ogcm_3d", "ocean_glevel": 0, "ocean_nz": 4,
    })
    model = init_aoba_model(cfg, device="cpu")
    assert model.ogcm is not None and model.ogcm.rho_mean_init > 900.0
    # Warm entire ocean by +2 K -> seawater expands -> positive zostoga
    model.ogcm.temp = model.ogcm.temp + 2.0
    fields, masks = sample_cmip7_fields(model, include_plev19=False, include_ocean_3d=False)
    assert "zostoga" in fields
    assert float(fields["zostoga"].item()) > 0.0


def test_phase5_land_energy_closure_and_soil_aquifer_bedrock_peat() -> None:
    # 1. Exact land energy closure when soil/transpiration/snow evaporation are moisture-clamped to 0
    n = 2
    t_zero = torch.full((n,), 295.0)
    dt_z = torch.zeros(n)
    ones = torch.ones(n)
    zeros = torch.zeros(n)
    bool_true = torch.ones(n, dtype=torch.bool)
    bool_false = torch.zeros(n, dtype=torch.bool)
    res = _land_post_newton_core(
        t_sun_cur=t_zero, t_sh_cur=t_zero, t_sun_new=t_zero, t_sh_new=t_zero,
        t_gnd_new=t_zero, t_gnd_final=t_zero, dt2_fin=dt_z,
        q_melt_avail=dt_z, q_af=torch.full((n,), 0.005),
        wh_0=ones * 0.2, wh_1=ones * 0.2, wh_2=ones * 0.6,
        ww_0=ones * 0.2, ww_1=ones * 0.2, ww_2=ones * 0.6,
        gh_0=ones * 0.02, gh_1=ones * 0.02, gh_2=ones * 0.02,
        ga_land=ones * 0.02, rho_sfc=ones * 1.2, rho_cp=ones * 1.2 * 1005.0,
        h_0=ones * 20.0, h_1=ones * 10.0, h_2=ones * 15.0,
        g_trans_sun=ones * 0.01, g_trans_sh=ones * 0.01,
        g_inter_sun=ones * 0.005, g_inter_sh=ones * 0.005,
        g_soil_snowfree=ones * 0.01, g_snow_subl=zeros,
        qsat_sun=torch.full((n,), 0.025), dq_sun=zeros,
        qsat_sh=torch.full((n,), 0.025), dq_sh=zeros,
        qsat_gnd=torch.full((n,), 0.025), dq_gnd=zeros,
        h_soil=ones, dry_soil_cap=bool_false,
        dhq_gnd_dT=zeros, j22_s=ones,
        qv_1=torch.full((n,), 0.005), a_sn=zeros,
        has_veg=bool_true, has_sun=bool_true, has_sh=bool_true, has_snow=bool_false,
        is_terrestrial=bool_true, is_ice=bool_false,
        f_veg_rad=ones * 0.5, f_sun_area=ones * 0.5, f_sh_area=ones * 0.5,
        lw_refl_c=ones, sw_abs=torch.full((n,), 500.0), lw_down=torch.full((n,), 350.0),
        lai_exp=ones * 2.0, wc_cap=ones * 0.2, w_canopy=zeros,
        w_avail_root=zeros, s_root_cap=ones * 100.0, water_stress=ones,
        swe_land=zeros, swe_max_season=zeros, snow_age=zeros,
        w_liq_soil0=ones * 0.01, t_soil0=torch.full((n,), 265.0),
        precip_rain=zeros, precip_snow=ones * 1.0e-4, dt=900.0,
        w_snow_canopy=zeros.clone(), return_snow_canopy=True,
    )
    shf_l, lhf_l, g_into_soil, wc_next, rain_thru = res[3], res[4], res[8], res[9], res[10]
    melt_tot, swe_next, emiss_l, w_sn_can_next = res[11], res[14], res[18], res[19]
    t_skin = res[2]
    # Note: shf + lhf + lw_up + g_soil + L_f * melt == sw_abs + lw_down
    lw_up_expected = (1.0 - emiss_l) * 350.0 + emiss_l * C.STEFAN_BOLTZMANN * (t_skin ** 4)
    eb_res = 500.0 + 350.0 - lw_up_expected - shf_l - lhf_l - g_into_soil - C.L_F0 * melt_tot
    assert float(eb_res.abs().max()) < 1e-2
    # Dry canopy/soil/root forced zero evaporation -> lhf_l is zero & all deficit moved into shf_l
    assert float(lhf_l.abs().max()) < 1e-5
    assert float(shf_l[0]) > 45.0
    # Canopy snow water mass balance: swe_next + w_sn_can_next == 0.0001 * 900
    assert abs(float((swe_next + w_sn_can_next - 1e-4 * 900.0).abs().max())) < 1e-4

    # 2. Aquifer mass conservation + organic peat porosity
    w_liq = torch.full((5, 2), 0.35)
    w_ice = torch.zeros((5, 2))
    is_ice = torch.zeros(2, dtype=torch.bool)
    f_org = torch.cat([torch.zeros((5, 1)), torch.full((5, 1), 0.8)], dim=1)
    w_aq0 = torch.tensor([300.0, 300.0])
    dz = torch.tensor([0.05, 0.15, 0.40, 0.80, 1.60]).unsqueeze(1)
    mass0 = (w_liq * dz * 1000.0).sum(dim=0) + w_aq0
    wl1, sfc_r, sub_r, aq1 = step_multilayer_soil_hydrology(
        w_liq, w_ice, torch.full((2,), 5e-4), torch.zeros(2), torch.zeros(2), torch.zeros(2),
        torch.zeros(2), torch.full((2,), 100.0), is_ice, dt=3600.0,
        w_aquifer_mm=w_aq0, f_org_soil=f_org, return_aquifer=True,
    )
    mass1 = (wl1 * dz * 1000.0).sum(dim=0) + aq1 + (sfc_r + sub_r) * 3600.0 - 5e-4 * 3600.0
    assert torch.allclose(mass1, mass0, atol=1e-2)

    # 3. Deep bedrock heat conservation + peat insulation
    t_soil = torch.full((5, 2), 278.0)
    t_deep0 = torch.full((2,), 274.0)
    t1, _, _, t_deep1 = step_multilayer_soil_thermodynamics(
        t_soil, w_liq, w_ice, torch.full((2,), 50.0), dt=3600.0,
        t_soil_deep=t_deep0, f_org_soil=f_org, return_deep=True,
    )
    # Deep bedrock warms up slightly in response to warmer layer 4
    assert torch.all(t_deep1 > t_deep0)
    # Peat column keeps surface heat closer to top layer -> top layer warms MORE than mineral soil
    assert float(t1[0, 1]) > float(t1[0, 0])


def test_phase5_fire_accum_lai_cleaf_and_maml_crop_wetland() -> None:
    # MAML crop vs wetland non-overlap
    n_sub = 4
    nc = 2
    surf_sub = torch.full((nc * n_sub,), SURF_LAND, dtype=torch.int32)
    sigma_sub = torch.full((nc * n_sub,), 20.0)
    ml = init_maml_subgrid_land_state(surf_sub, sigma_sub, nc, n_sub)
    ml.f_wetland = torch.tensor([0.7, 0.2, 0.0, 0.0] * nc)
    fc_sub, fp_sub, _, _ = distribute_lulcc_to_maml_tiles(
        ml, torch.tensor([0.4, 0.4]), torch.tensor([0.1, 0.1]),
        torch.zeros(nc), torch.zeros(nc), surf_sub, nc, n_sub,
    )
    assert torch.all(fc_sub + ml.f_wetland <= 1.0 + 1e-6)
    step_maml_wetlands_lakes(
        ml, surf_sub, sigma_sub, torch.full((nc * n_sub,), 0.42),
        torch.full((nc * n_sub,), 285.0), torch.full((nc,), 1e10), nc, n_sub, dt=86400.0,
        f_crop=torch.ones_like(fc_sub),
    )
    assert float(ml.f_wetland.max()) < 0.7  # drained/cropped tiles decay wetland target

    # Smooth fire_accum overshoot + bio.lai <-> lc.c_leaf coupling
    m_tot = 4
    lc = init_land_carbon_state(
        torch.full((m_tot,), SURF_LAND, dtype=torch.int32),
        torch.full((m_tot,), 3.0), torch.full((m_tot,), 10.0), torch.device("cpu"),
    )
    bio = init_surface_state(
        torch.full((m_tot,), SURF_LAND, dtype=torch.int32),
        torch.full((m_tot,), 290.0), torch.zeros(m_tot),
    ).bio
    bio.lai = torch.full((m_tot,), 5.0)
    lc.c_leaf = torch.full((m_tot,), 0.01)  # depleted leaf carbon
    step_land_carbon_and_fire(
        lc=lc, surf_type=torch.full((m_tot,), SURF_LAND, dtype=torch.int32),
        gpp_umol=torch.zeros(m_tot), resp_leaf_umol=torch.zeros(m_tot),
        lai=bio.lai, h_canopy=bio.h_canopy,
        t_soil=torch.full((5, m_tot), 295.0),
        w_liq_soil=torch.full((5, m_tot), 0.25),
        w_ice_soil=torch.zeros((5, m_tot)),
        f_snow=torch.zeros(m_tot), t_sfc_k=torch.full((m_tot,), 295.0),
        vpd_pa=torch.full((m_tot,), 1200.0), u10_ms=torch.full((m_tot,), 3.0),
        precip_kgm2s=torch.zeros(m_tot), dt=86400.0,
        bio=bio, enable_nitrogen=False,
    )
    # High LAI with depleted c_leaf must relax downward
    assert float(bio.lai.max()) < 5.0


def test_phase6_constants_dsl_and_live_ha_vcmax() -> None:
    assert abs(C.GRAVITY - 9.80665) < 1e-6
    assert abs(DSL_DMAX_MM - 15.0) < 1e-6
    assert 0.45 <= AOBAConfig().cloud_sw_inhomog <= 0.85
    assert abs(AOBAConfig().cloud_sw_inhomog - default_config_dict()["forcing"]["cloud_sw_inhomog"]) < 1e-6
    assert abs(default_config_dict()["constants"]["gravity"] - 9.80665) < 1e-6

    # DSL cap strictly <= 0.015 m (15 mm) even for completely dry soil
    n = 2
    zero = torch.zeros(n)
    one = torch.ones(n)
    pre_out = _surface_land_pre_newton_core(
        sw1_dir_down=one * 200.0, sw1_dif_down=one * 50.0,
        sw2_dir_down=one * 150.0, sw2_dif_down=one * 30.0,
        alb_vis_dir=one * 0.2, alb_vis_dif=one * 0.2,
        alb_nir_dir=one * 0.3, alb_nir_dif=one * 0.3,
        h_exp=one * 5.0, lai_exp=one * 1.0, a_sn=zero,
        temp_1=one * 295.0, qv_1=one * 0.01,
        pres_1=one * 99000.0, pres_sfc=one * 100000.0,
        mu0=one * 0.6, l_sun=one * 0.5, l_sh=one * 0.5,
        k_db_inst=one * 0.5, kd_par_inst=one * 0.5, chi_leaf=zero,
        snow_age=zero, w_liq_soil0=zero, w_ice_soil0=zero,
        t_soil0=one * 295.0, w_canopy=zero, swe_land=zero,
    )
    r_soil = pre_out[22]
    d_vap = 2.12e-5 * ((295.0 / C.T_FREEZE) ** 1.75)
    theta_air = 0.43 * (abs(-0.20) * 1.0e3 / 1.0e7) ** (1.0 / 5.39)
    phi_air = 0.43 - theta_air
    tau_soil = (phi_air ** 2) * (phi_air / 0.43) ** (3.0 / 5.39)
    d_sl_inferred = r_soil * d_vap * tau_soil
    assert float(d_sl_inferred.max()) <= 0.015 + 1e-5

    # Live HA_VCMAX shifts peaked_arrhenius
    old_ha = _bio.HA_VCMAX
    try:
        tl = torch.tensor([310.0])
        tg = torch.tensor([290.0])
        v1 = float(_bio.peaked_arrhenius(tl, tg, _bio.HA_VCMAX).item())
        _bio.HA_VCMAX = old_ha + 10000.0
        v2 = float(_bio.peaked_arrhenius(tl, tg, _bio.HA_VCMAX).item())
        assert abs(v2 - v1) > 1.0e-3
    finally:
        _bio.HA_VCMAX = old_ha
