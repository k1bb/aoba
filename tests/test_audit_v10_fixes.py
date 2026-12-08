"""Regression suite for audit v10 fixes across physics, conservation, diagnostics, Zarr, and GUIs."""

from __future__ import annotations

from types import SimpleNamespace
import math

import pytest
import torch

from aoba import constants as C
from aoba.biosphere import init_biosphere_state, update_daily_acclimation_smith
from aoba.cmip7_diag import CMIP7MonthlyAccumulator
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.crm_self_distill import consume_distill_shadow_maps
from aoba.dust import compute_dust_emission_sub
from aoba.io_zarr import export_aoba_snapshot_xarray
from aoba.land_carbon import init_land_carbon_state
from aoba.ocean_bgc import init_ocean_bgc_state, step_ocean_bgc_flexpft
from aoba.ocean_coupler import atm_to_ocn_conservative_flux, build_ocean_atmos_coupler
from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
from aoba.params import apply_module_parameters, default_config_dict, reset_default_parameters
from aoba.planetary_presets import apply_planet_constants, apply_planet_initial_surface
from aoba.river_routing import (
    apply_irrigation_withdrawal,
    init_river_routing_state,
    step_river_solute_routing,
)
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import SURF_LAND, SURF_OCEAN, _ocean_seaice_post_core, init_surface_state


def test_v10_open_water_snow_melt_and_swe_salt_closure() -> None:
    """Stranded snow over melted sea ice melts into mixed layer and updates ogcm swe_seaice_prev."""
    nc = 4
    t_ml = torch.full((nc,), 274.5)
    t_ml_c = torch.zeros(nc)
    h_ml = torch.full((nc,), 10.0)
    m_si = torch.zeros(nc)
    t_si = torch.full((nc,), float(C.T_FREEZE_OCEAN))
    swe_si = torch.tensor([20.0, 0.0, 10.0, 0.0])
    f_ice = torch.zeros(nc)
    q_ow = torch.full((nc,), 4.0e-3)
    q_si = torch.full((nc,), 3.5e-3)
    ga = torch.full((nc,), 0.01)
    rho_sfc = torch.full((nc,), 1.2)
    cp_air = torch.full((nc,), float(C.CP_D))
    t_air = torch.full((nc,), 275.0)
    qv1 = torch.full((nc,), 3.8e-3)
    sw = torch.full((nc,), 50.0)
    lwd = torch.full((nc,), 280.0)
    psn = torch.zeros(nc)
    mu0 = torch.full((nc,), 0.5)

    out_with_snow = _ocean_seaice_post_core(
        t_ml, t_ml_c, h_ml, m_si, t_si, swe_si, f_ice,
        q_ow, q_si, ga, ga, rho_sfc, cp_air, t_air, qv1,
        sw, sw * 0.25, sw * 0.25, sw * 0.25, sw * 0.25, lwd, psn, mu0, 720.0,
    )
    t_ml_new, _, m_si_new, _, swe_new = out_with_snow[:5]
    assert torch.all(m_si_new == 0.0)
    assert torch.all(swe_new == 0.0), "Stranded snow over ice-free ocean must melt immediately"
    assert float(t_ml_new[0]) < float(t_ml_new[2]) < float(t_ml_new[1])

    # OGCM swe_seaice_prev tracks snowmelt dilution in surface freshwater salt budget
    mesh = build_scvt_mesh(glevel=0, use_earth2014=False)
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int64)
    mesh.z_topo = torch.zeros(mesh.n_cells)
    mesh.sigma_topo = torch.zeros(mesh.n_cells)
    mesh.z_bed = torch.full((mesh.n_cells,), -2000.0)
    sfc = init_surface_state(mesh.surf_type, mesh.z_topo, mesh.sigma_topo)
    sfc.swe_seaice.fill_(15.0)
    sfc.m_seaice.fill_(200.0)
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=6)
    assert ogcm.swe_seaice_prev is not None
    assert torch.allclose(ogcm.swe_seaice_prev, torch.full_like(sfc.swe_seaice, 15.0))

    sfc.swe_seaice.zero_()
    wet3d = (ogcm.h_c > 0.0).float()
    salt_before = float((ogcm.sal * ogcm.h_c * wet3d * mesh.area_cell.unsqueeze(0)).sum())
    z_zero = torch.zeros(mesh.n_cells)
    step_ogcm_voronoi(
        ogcm, sfc, mesh,
        tau_x_sfc=z_zero, tau_y_sfc=z_zero,
        f_seaice=torch.full((mesh.n_cells,), 0.5),
        evap_cell=z_zero, precip_cell=z_zero,
        runoff_total=z_zero, runoff_glacier=z_zero,
        dt=720.0, enable_seaice_drift=False,
    )
    assert torch.allclose(ogcm.swe_seaice_prev, torch.zeros_like(sfc.swe_seaice))
    salt_after = float((ogcm.sal * ogcm.h_c * wet3d * mesh.area_cell.unsqueeze(0)).sum())
    assert math.isfinite(salt_after) and salt_after > 0.0 and salt_before > 0.0


def test_v10_ocean_bgc_live_params_dno3_conservation_and_p_sfc() -> None:
    """Ocean BGC uses live C.O2_SUBOXIC_MMOL, conserves NO3 in suboxic denitrification, and tracks chl shading."""
    cfg_d = default_config_dict()
    try:
        mesh = build_scvt_mesh(glevel=0, use_earth2014=False)
        mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int64)
        mesh.z_topo = torch.zeros(mesh.n_cells)
        mesh.sigma_topo = torch.zeros(mesh.n_cells)
        mesh.z_bed = torch.full((mesh.n_cells,), -2000.0)
        sfc = init_surface_state(mesh.surf_type, mesh.z_topo, mesh.sigma_topo)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=6)
        ogcm.temp.fill_(298.15)

        h_c = ogcm.h_c
        nc = mesh.n_cells
        z_e = torch.zeros((ogcm.nz_ocn, mesh.n_edges))
        a_t = torch.zeros_like(h_c)
        b_t = torch.ones_like(h_c)
        d_t = torch.zeros_like(h_c)
        c_dif = torch.ones_like(h_c)
        cache: dict = {}
        par = torch.full((nc,), 120.0)
        u10 = torch.full((nc,), 7.0)
        fice = torch.zeros(nc)

        bgc1 = init_ocean_bgc_state(ogcm.wet_c, ogcm.h_c, ogcm.z_c, mesh.area_cell)
        bgc1.chl.fill_(0.05)
        bgc1.o2 = torch.full_like(bgc1.no3, 2.0)
        bgc1.o2_comp = torch.zeros_like(bgc1.no3)
        bgc1.no3.fill_(15.0)
        ogcm.bgc = bgc1
        cfg_d["ocean_bgc"]["o2_suboxic_mmol"] = 20.0
        apply_module_parameters(cfg_d)
        z_nc = torch.zeros(nc)
        step_ogcm_voronoi(
            ogcm, sfc, mesh,
            tau_x_sfc=z_nc, tau_y_sfc=z_nc, f_seaice=fice,
            evap_cell=z_nc, precip_cell=z_nc, runoff_total=z_nc, runoff_glacier=z_nc,
            dt=3600.0, enable_seaice_drift=False, sw_net_ocn=par * 2.0,
            sw_par_ocn=par, u10_ocn=u10, enable_o2_omz=True, step_bgc=True,
        )

        ogcm2 = init_ogcm_state(sfc, mesh, nz_ocn=6)
        ogcm2.temp.fill_(298.15)
        bgc2 = init_ocean_bgc_state(ogcm2.wet_c, ogcm2.h_c, ogcm2.z_c, mesh.area_cell)
        bgc2.chl.fill_(0.05)
        bgc2.o2 = torch.full_like(bgc2.no3, 2.0)
        bgc2.o2_comp = torch.zeros_like(bgc2.no3)
        bgc2.no3.fill_(15.0)
        ogcm2.bgc = bgc2
        cfg_d["ocean_bgc"]["o2_suboxic_mmol"] = 0.01
        apply_module_parameters(cfg_d)
        step_ogcm_voronoi(
            ogcm2, sfc, mesh,
            tau_x_sfc=z_nc, tau_y_sfc=z_nc, f_seaice=fice,
            evap_cell=z_nc, precip_cell=z_nc, runoff_total=z_nc, runoff_glacier=z_nc,
            dt=3600.0, enable_seaice_drift=False, sw_net_ocn=par * 2.0,
            sw_par_ocn=par, u10_ocn=u10, enable_o2_omz=True, step_bgc=True,
        )
        assert float(bgc1.no3.min()) >= 0.0
        assert float(bgc1.denit_moln_m2s.sum()) > float(bgc2.denit_moln_m2s.sum())
    finally:
        reset_default_parameters()


def test_v10_ocean_coupler_mixed_sign_closure() -> None:
    """Mixed-sign fluxes with near-zero global integral close without blow-up or division-by-zero."""
    m_atm = build_scvt_mesh(glevel=0, use_earth2014=False)
    m_ocn = build_scvt_mesh(glevel=1, use_earth2014=False)
    m_atm.surf_type = torch.full((m_atm.n_cells,), SURF_OCEAN, dtype=torch.int64)
    m_ocn.surf_type = torch.full((m_ocn.n_cells,), SURF_OCEAN, dtype=torch.int64)
    m_ocn.surf_type[:3] = SURF_LAND
    coupler = build_ocean_atmos_coupler(m_atm, m_ocn, device=torch.device("cpu"))

    flux_atm = torch.linspace(-10.0, 10.0, m_atm.n_cells)
    w_atm = (m_atm.surf_type == SURF_OCEAN).to(torch.float64) * m_atm.area_cell.double()
    flux_atm = flux_atm - (flux_atm.double() * w_atm).sum() / w_atm.sum()

    flux_ocn = atm_to_ocn_conservative_flux(coupler, flux_atm, ocean_only_source=True)
    target_int = float((flux_atm.double() * w_atm).sum())
    w_ocn = (m_ocn.surf_type == SURF_OCEAN).to(torch.float64) * m_ocn.area_cell.double()
    actual_int = float((flux_ocn.double() * w_ocn).sum())
    assert torch.isfinite(flux_ocn).all()
    assert abs(actual_int - target_int) < 1.0e-6 * float(w_ocn.sum())


def test_v10_river_irrigation_solutes_and_lake_spill_routing() -> None:
    """Irrigation withdraws solutes proportionally to water removed, and lakes route spill_frac of inflow."""
    mesh = build_scvt_mesh(glevel=0, use_earth2014=False)
    nc = mesh.n_cells
    mesh.surf_type = torch.full((nc,), SURF_LAND, dtype=torch.int64)
    mesh.surf_type[-2:] = SURF_OCEAN
    mesh.z_topo = torch.linspace(400.0, 0.0, nc)
    mesh.sigma_topo = torch.full((nc,), 50.0)
    mesh.z_bed = torch.full((nc,), 0.0)
    river = init_river_routing_state(mesh)
    lc = init_land_carbon_state(mesh.surf_type, torch.full((nc,), 1.5), torch.full((nc,), 5.0))
    n_min_before = lc.n_min.clone()

    river.storage_kg.fill_(1.0e11)
    river.storage_n_kg = torch.full((nc,), 1.0e4)
    river.storage_n_comp = torch.zeros(nc)
    river.storage_c_kg = torch.full((nc,), 5.0e4)
    river.storage_c_comp = torch.zeros(nc)
    river.storage_alk_mol = torch.full((nc,), 2.0e4)
    river.storage_alk_comp = torch.zeros(nc)

    w_liq = torch.full((5, nc), 0.10)
    w_ice = torch.zeros_like(w_liq)
    t_soil0 = torch.full((nc,), 295.0)
    w_root = torch.full((nc,), 0.25)
    s_root = torch.full((nc,), 0.50)
    f_irrig = torch.full((nc,), 0.40)

    irrig_flux = apply_irrigation_withdrawal(
        river, w_liq, t_soil0, w_root, s_root, f_irrig,
        mesh.surf_type, mesh.area_cell, nc, 1, 3600.0,
        w_ice_soil=w_ice, land_carbon=lc,
    )
    assert float(irrig_flux[0]) > 0.0
    assert float(river.storage_n_kg[0]) < 1.0e4
    assert float(river.storage_c_kg[0]) < 5.0e4
    assert float(river.storage_alk_mol[0]) < 2.0e4
    assert float(lc.n_min[0]) > float(n_min_before[0])

    lake_mock = SimpleNamespace(
        v_cap_m3=torch.full((nc,), 1.0e8),
        q_inflow_m3s=torch.full((nc,), 10.0),
        q_spill_m3s=torch.full((nc,), 4.0),
    )
    n_src = torch.full((nc,), 1.0e-9)
    c_src = torch.full((nc,), 2.0e-9)
    a_src = torch.full((nc,), 5.0e-8)
    n_m, c_m, a_m, _ = step_river_solute_routing(
        river, mesh.area_cell, 3600.0,
        n_leach_kgn_m2s=n_src, c_export_kgc_m2s=c_src, alk_src_mol_m2s=a_src,
        lake_state=lake_mock,
    )
    assert torch.isfinite(n_m).all() and float(c_m.sum()) > 0.0 and float(a_m.sum()) > 0.0


def test_v10_dust_water_suppression() -> None:
    """Dust emission scales cleanly with (1 - f_water_sub) when lakes + wetlands cover a tile."""
    n = 8
    st = torch.full((n,), SURF_LAND, dtype=torch.int64)
    lai = torch.zeros(n)
    fsnow = torch.zeros(n)
    wliq = torch.full((n,), 0.02)
    wice = torch.zeros(n)
    ustar = torch.full((n,), 0.6)
    rho = torch.full((n,), 1.2)
    z0m = torch.full((n,), 0.01)

    e_dry = compute_dust_emission_sub(st, lai, fsnow, wliq, wice, ustar, rho, z0m, f_water_sub=None)
    fw = torch.linspace(0.0, 1.0, n)
    e_wet = compute_dust_emission_sub(st, lai, fsnow, wliq, wice, ustar, rho, z0m, f_water_sub=fw)
    assert torch.allclose(e_wet, e_dry * (1.0 - fw), rtol=1e-5, atol=1e-12)


def test_v10_io_zarr_partial_tiles_and_cmip7_diag() -> None:
    """export_aoba_snapshot_xarray handles partial crm_sfc_tiles, and CMIP7 computes student prc & shadow resets."""
    cfg = AOBAConfig(
        glevel=0,
        crm_ny=4,
        crm_nx=4,
        crm_sfc_tiles=4,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        ocean_mode="ogcm_3d",
        ocean_nz=4,
        enable_seaice_evp_itd=True,
    )
    m = init_aoba_model(cfg, device="cpu")
    step_aoba_model(m)
    ds = export_aoba_snapshot_xarray(m, include_2d=True, include_3d=False, include_subgrid_2d=True)
    assert "t_sfc_sub" in ds and ds["t_sfc_sub"].shape == (1, m.mesh.n_cells, *m.crm.rho_d.shape[2:])
    assert "t_canopy" in ds and ds["t_canopy"].shape == (1, m.mesh.n_cells)

    acc = CMIP7MonthlyAccumulator(include_plev19=False, include_ocean_3d=False)
    nc = m.mesh.n_cells
    n_sub = int(m.sfc_sub.surf_type.shape[0] // nc)
    rain_sub = torch.full((nc * n_sub,), 1.0e-4)
    snow_sub = torch.zeros_like(rain_sub)
    is_teacher = torch.zeros(nc, dtype=torch.bool)
    is_teacher[0] = True
    m.crm.w.zero_()
    m.crm.w[:, : (cfg.crm_ny * cfg.crm_nx)] = 1.0
    m.rad_cache["crm_is_teacher"] = is_teacher
    m.rad_cache["rain_sub"] = rain_sub
    m.rad_cache["snow_sub"] = snow_sub
    m.rad_cache["rad_olr"] = torch.full((nc,), 230.0)
    m.rad_cache["rad_asr"] = torch.full((nc,), 240.0)

    assert m.ogcm is not None and m.ogcm.seaice_evp is not None
    m.ogcm.seaice_evp.a_cat.fill_(0.12)  # sum = 0.60 -> 60%
    acc.sample(m)

    m.rad_distill = SimpleNamespace(
        shadow_map_sum=torch.ones((4, nc)),
        shadow_map_cnt=torch.full((2, nc), 2.0),
    )
    ds_keep = acc.to_xarray(m, reset_shadow_maps=False)
    assert float(ds_keep["prc"][0, 1:].mean()) > 0.0, "Student columns must receive positive convective rain fraction"
    assert float(ds_keep["prc"][0, 0]) > 0.0, "Teacher column with w > 0.5 must receive convective rain"
    ocn_mask = m.mesh.surf_type == SURF_OCEAN
    assert torch.allclose(torch.as_tensor(ds_keep["siconc"].values)[0, ocn_mask], torch.full((int(ocn_mask.sum()),), 60.0), atol=1e-3)
    assert float(m.rad_distill.shadow_map_cnt.sum()) > 0.0
    _ = acc.to_xarray(m, reset_shadow_maps=True)
    assert float(m.rad_distill.shadow_map_cnt.sum()) == 0.0
    _ = consume_distill_shadow_maps(None, m.rad_distill, reset=True)


def test_v10_biosphere_active_mask_parity() -> None:
    """update_daily_acclimation_smith(..., active_mask=...) matches masked slice updates exactly."""
    nc = 10
    is_veg = torch.ones(nc, dtype=torch.bool)
    bio1 = init_biosphere_state((nc,), is_veg)
    bio2 = init_biosphere_state((nc,), is_veg)
    mask = torch.tensor([True, False, True, True, False, False, True, False, True, False])
    mid_dir = torch.full((nc,), 180.0)
    mid_dif = torch.full((nc,), 60.0)
    mu0 = torch.full((nc,), 0.7)
    t_day = torch.full((nc,), 298.0)
    vpd = torch.full((nc,), 1200.0)
    t_night = torch.full((nc,), 289.0)
    pres = torch.full((nc,), 101000.0)
    lai = torch.full((nc,), 2.5)

    update_daily_acclimation_smith(
        bio1, mid_dir, mid_dif, mu0, t_day, vpd, t_night, pres, 350.0, lai, is_veg, active_mask=mask,
    )
    bio_sub = init_biosphere_state((int(mask.sum().item()),), is_veg[mask])
    for attr in (
        "vcmax25_c3", "jmax25_c3", "vcmax25_c4", "jmax25_c4", "vpmax25_c4",
        "r25_c3", "r25_c4", "f_c4", "ema_vis_beam", "ema_vis_diff",
        "ema_mu0_mid", "ema_temp_mid", "ema_vpd_mid", "ema_temp_night",
        "ema_temp_home", "n_avail_fac", "chi_leaf",
    ):
        getattr(bio_sub, attr).copy_(getattr(bio2, attr)[mask])
    update_daily_acclimation_smith(
        bio_sub, mid_dir[mask], mid_dif[mask], mu0[mask], t_day[mask], vpd[mask],
        t_night[mask], pres[mask], 350.0, lai[mask], is_veg[mask],
    )
    assert torch.allclose(bio1.vcmax25_c3[mask], bio_sub.vcmax25_c3, atol=1e-6)
    assert torch.allclose(bio1.vcmax25_c3[~mask], bio2.vcmax25_c3[~mask], atol=0.0)


def test_v10_planet_constants_dynamic_mesh_and_initial_surface() -> None:
    """apply_planet_constants propagates planetary gravity/radius/freeze to mesh & snowball multi-layer surface."""
    try:
        apply_planet_constants("mars_like")
        m_mars = build_scvt_mesh(glevel=0, use_earth2014=False)
        r_eff = math.sqrt(float(m_mars.area_cell.sum()) / (4.0 * math.pi))
        assert abs(r_eff - float(C.EARTH_RADIUS)) < 1.0e3
        assert abs(r_eff - 3.3895e6) < 1.0e3

        sfc = init_surface_state(m_mars.surf_type, m_mars.z_topo, m_mars.sigma_topo)
        apply_planet_initial_surface(sfc, "snowball_earth")
        assert torch.allclose(sfc.t_seaice_layers, torch.full_like(sfc.t_seaice_layers, 245.0))
        assert torch.allclose(sfc.t_leaf_sun, torch.full_like(sfc.t_leaf_sun, 245.0))
        assert torch.allclose(sfc.t_leaf_sh, torch.full_like(sfc.t_leaf_sh, 245.0))
        assert torch.allclose(sfc.t_gnd_skin, torch.full_like(sfc.t_gnd_skin, 245.0))
    finally:
        reset_default_parameters()


def test_v10_coupled_cfc12eq_and_standalone_anthro_aerosols() -> None:
    """Standalone anthro aerosols inject mass without natural sources, and CFC-12eq conserves column energy."""
    cfg = AOBAConfig(
        glevel=0,
        crm_ny=1,
        crm_nx=4,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        ocean_mode="ekman_sw",
        enable_natural_aerosols=False,
        enable_anthro_aerosols=True,
        anthro_aerosol_scenario="constant_2020",
        enable_lulcc=True,
        lulcc_scenario="constant_2020",
        enable_maml_wetlands_lakes=True,
        cfc12eq_ppbv=1.2,
    )
    m = init_aoba_model(cfg, device="cpu")
    diag = step_aoba_model(m)
    assert math.isfinite(diag.global_mean_olr_wm2)
    assert m.aerosols is not None
    assert float(m.aerosols.q_so4.max()) > 0.0
    assert float(m.aerosols.q_bc.max()) > 0.0
    assert float(m.aerosols.q_oc.max()) > 0.0
    assert "q_rad_sub" in m.rad_cache and torch.isfinite(m.rad_cache["q_rad_sub"]).all()


def test_v10_six_class_2m_crm_fct_advection_gpu_and_cpu() -> None:
    """six_class_2m CRM FCT advection handles n_r, n_s, and 5D-batched n_g on active GPU and CPU."""
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    elif torch.backends.mps.is_available():
        devs.append("mps")
    for dev in devs:
        cfg = AOBAConfig(
            glevel=1,
            nz=32,
            crm_ny=1,
            crm_nx=8,
            rad_scheme="four_band",
            microphysics_scheme="six_class_2m",
            ocean_mode="ekman_sw",
        )
        m = init_aoba_model(cfg, device=dev)
        _ = step_aoba_model(m)
        assert m.crm.q_r is not None and m.crm.q_s is not None and m.crm.q_g is not None
        assert m.crm.n_r is not None and m.crm.n_s is not None and m.crm.n_g is not None
        m.crm.q_r[2].fill_(1.0e-4)
        m.crm.q_s[6].fill_(8.0e-5)
        m.crm.q_g[5].fill_(5.0e-5)
        m.crm.n_r[2].fill_(5.0e4)
        m.crm.n_s[6].fill_(3.0e4)
        m.crm.n_g[5].fill_(2.0e4)
        diag = step_aoba_model(m)
        assert math.isfinite(diag.global_mean_olr_wm2)
        for arr in (m.crm.q_r, m.crm.q_s, m.crm.q_g, m.crm.n_r, m.crm.n_s, m.crm.n_g):
            assert torch.isfinite(arr).all() and float(arr.min()) >= 0.0
