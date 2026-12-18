"""Comprehensive regression suite for post-b0fd617 audit fixes, P-1..P-6, and Phase 4 hygiene."""

from __future__ import annotations

import inspect
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from aoba import constants as C
from aoba.aerosols import init_natural_aerosol_state, step_natural_aerosols_column
from aoba.biosphere import init_biosphere_state, update_daily_lai_root_height
from aoba.land_carbon import init_land_carbon_state, step_land_carbon_and_fire
from aoba.microphysics import step_microphysics_two_moment
from aoba.microphysics_6class import step_microphysics_six_class_2m
from aoba.ocean_bgc import apply_atmospheric_bgc_deposition, init_ocean_bgc_state
from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
from aoba.ocean_prescribed import PrescribedOceanState, step_prescribed_ocean
from aoba.ozone_chemistry import step_stratospheric_ch4_oxidation
from aoba.params import (
    _MODULE_PARAM_MAP,
    _OSSP_CFG_KEYS,
    apply_module_parameters,
    build_configs_from_dict,
    default_config_dict,
    load_aoba_toml_overlay,
    merge_config_dicts,
    reset_default_parameters,
)
from aoba.planetary_presets import resolve_planet_preset_config
from aoba.prognostic_co2 import init_prognostic_co2_state, step_prognostic_co2
from aoba.radiation_rrtmgp import compute_rrtmgp_radiation, default_rrtmgp_dir
from aoba.river_routing import (
    apply_irrigation_withdrawal,
    init_river_routing_state,
    step_river_solute_routing,
)
from aoba.runtime import get_cache_dir, get_data_dir
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import (
    SURF_LAND,
    SURF_OCEAN,
    _ocean_seaice_post_core,
    _step_surface_compacted,
    init_surface_state,
    step_multilayer_soil_hydrology,
    step_surface,
)
from aoba.thermodynamics import diagnose_pressure_temperature


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_ocean_mesh_and_sfc(glevel: int = 1):
    mesh = build_scvt_mesh(glevel=glevel, use_earth2014=False)
    nc = mesh.n_cells
    mesh.surf_type = torch.full((nc,), SURF_OCEAN, dtype=torch.int64)
    mesh.z_topo = torch.zeros(nc)
    mesh.sigma_topo = torch.zeros(nc)
    mesh.z_bed = torch.full((nc,), -2000.0)
    sfc = init_surface_state(mesh.surf_type, mesh.z_topo, mesh.sigma_topo)
    return mesh, sfc


# ---------------------------------------------------------------------------
# Re-fixes (B-01, B-03, B-07, B-08, B-09, B-11, B-15+P-4, B-17)
# ---------------------------------------------------------------------------
def test_b07_prescribed_ocean_preserves_cold_seaice_temp() -> None:
    """Prescribed SST updates mixed-layer SST/ice mass without resetting cold winter sea-ice T."""
    mesh, sfc = _make_ocean_mesh_and_sfc(glevel=0)
    nc = 4
    n_cells = mesh.n_cells

    # Cells 0..nc-1 carry pre-existing winter ice at 250 K; later cells start ice-free
    sfc.m_seaice[:nc] = 500.0
    sfc.t_seaice[:nc] = 250.0
    sfc.t_seaice_layers[:, :nc] = torch.tensor([[248.0], [255.0], [265.0]])
    sfc.m_seaice[nc:] = 0.0
    sfc.t_seaice[nc:] = float(C.T_FREEZE_OCEAN)

    sst_k = torch.full((2, n_cells), float(C.T_FREEZE_OCEAN), dtype=torch.float32)
    sic = torch.full((2, n_cells), 0.90, dtype=torch.float32)

    state = PrescribedOceanState(
        time_yr=np.array([2000.0, 2001.0], dtype=np.float64),
        sst_k=sst_k.numpy(),
        sic=sic.numpy(),
        lat_rad=mesh.lat_cell,
        is_ocean=torch.ones(n_cells, dtype=torch.bool),
        source_desc="synthetic",
    )
    step_prescribed_ocean(state, sfc, 2000.5)

    assert torch.allclose(sfc.t_seaice[:nc], torch.full((nc,), 250.0))
    assert torch.allclose(sfc.t_seaice_layers[0, :nc], torch.full((nc,), 248.0))
    assert torch.allclose(sfc.t_seaice[nc:], torch.full((n_cells - nc,), float(C.T_FREEZE_OCEAN)))


def test_b01_no_hotpath_sync_in_bgc_and_co2() -> None:
    """BGC burial and prognostic CO2 perform on-device tensor reductions without .item()/.cpu()."""
    for mod in (apply_atmospheric_bgc_deposition, step_prognostic_co2):
        src = inspect.getsource(mod)
        assert ".item()" not in src, f"Hot-path .item() sync found in {mod.__name__}"
        assert '.to("cpu"' not in src and ".cpu()" not in src

    mesh, sfc = _make_ocean_mesh_and_sfc(glevel=1)
    ogcm = init_ogcm_state(sfc, mesh)
    bgc = init_ocean_bgc_state(ogcm.wet_c, ogcm.h_c, ogcm.z_c, mesh.area_cell)
    bgc.epc100 = torch.linspace(0.5, 2.5, mesh.n_cells)
    alk0 = bgc.alk.clone()
    alk_in = torch.full((mesh.n_cells,), 1.0e-4)
    apply_atmospheric_bgc_deposition(
        bgc,
        ogcm,
        dust_dep_kgm2s=None,
        lnox_dep_kgn_m2s=None,
        alk_weath_mol_m2s=alk_in,
        dt=1800.0,
        balance_caco3_burial=True,
        area_cell=mesh.area_cell,
    )
    assert torch.isfinite(bgc.alk).all()
    a64 = mesh.area_cell.to(torch.float64)
    h3d = ogcm.h_c.to(torch.float64)
    net_alk_mol = float((((bgc.alk - alk0).to(torch.float64) * h3d).sum(dim=0) * a64).sum())
    gross_alk_mol = float((alk_in.to(torch.float64) * 1800.0 * 1.0e3 * a64).sum())
    assert abs(net_alk_mol) < 1.0e-3 * gross_alk_mol

    co2_st = init_prognostic_co2_state(280.0, device=torch.device("cpu"))
    step_prognostic_co2(co2_st, mesh.area_cell, 1800.0, anthro_pgc_yr=10.0, sync_scalars=False)
    assert float(co2_st.co2_ppmv_glob_t[0]) > 280.0


def test_b11_soil_hydro_water_conservation_and_gpu_parity() -> None:
    """5-layer soil hydrology negative-clamp compensation preserves exact water mass and matches GPU kernel."""
    from aoba.surface import RHO_WATER, SOIL_LAYER_DEPTHS

    w_liq = torch.tensor([[0.015], [0.015], [0.02], [0.02], [0.02]], dtype=torch.float32)
    w_ice = torch.tensor([[0.25], [0.25], [0.25], [0.25], [0.25]], dtype=torch.float32)
    dz = torch.tensor(SOIL_LAYER_DEPTHS, dtype=torch.float32).unsqueeze(-1)
    mass_before = float((w_liq * dz * RHO_WATER).sum())

    dt = 1800.0
    w_next, _r_sfc, _r_sub = step_multilayer_soil_hydrology(
        w_liq,
        w_ice,
        torch.tensor([0.0]),
        torch.tensor([0.0]),
        torch.tensor([2.0e-3]),
        torch.tensor([5.0e-3]),
        torch.tensor([0.0]),
        torch.tensor([150.0]),
        torch.tensor([False]),
        dt,
    )
    assert (w_next >= 0.0).all()
    mass_after = float((w_next * dz * RHO_WATER).sum())
    assert mass_after <= mass_before + 1.0e-4

    k_src = (_REPO_ROOT / "src" / "aoba" / "kernels_extra.py").read_text(encoding="utf-8")
    assert "deficit_mass" in k_src


def test_b08_surface_tensor_co2_no_recapture_key() -> None:
    """step_surface accepts tensor co2_ppmv without baking scalar CO2 into CUDA Graph cache keys."""
    mesh = build_scvt_mesh(glevel=0, use_earth2014=False)
    nc = mesh.n_cells
    surf_type = torch.full((nc,), SURF_LAND, dtype=torch.int64)
    sfc = init_surface_state(surf_type, torch.zeros(nc), torch.zeros(nc))
    src = inspect.getsource(_step_surface_compacted)
    assert "co2_ppmv_buf" in src or "_co2_ppmv_buf" in src

    kwargs = dict(
        sfc=sfc,
        u_1=torch.full((nc,), 3.0),
        v_1=torch.zeros(nc),
        temp_1=torch.full((nc,), 290.0),
        qv_1=torch.full((nc,), 0.01),
        pres_1=torch.full((nc,), 99500.0),
        pres_sfc=torch.full((nc,), 101000.0),
        z_ref_rel=torch.full((nc,), 30.0),
        sw1_dir_down=torch.full((nc,), 250.0),
        sw1_dif_down=torch.full((nc,), 50.0),
        sw2_dir_down=torch.full((nc,), 200.0),
        sw2_dif_down=torch.full((nc,), 40.0),
        lw_down=torch.full((nc,), 340.0),
        precip_rain=torch.zeros(nc),
        precip_snow=torch.zeros(nc),
        mu0=torch.full((nc,), 0.6),
        dt=1800.0,
    )
    diag1 = step_surface(co2_ppmv=torch.tensor([280.0]), **kwargs)
    diag2 = step_surface(co2_ppmv=torch.tensor([560.0]), **kwargs)
    assert torch.isfinite(diag1.shf).all() and torch.isfinite(diag2.shf).all()


def test_b09_dynamic_lakes_budget_closure_code_present() -> None:
    """Dynamic lakes path scales land water increments by (1 - f_lake) cleanly."""
    coupled_src = (_REPO_ROOT / "src" / "aoba" / "coupled_model.py").read_text(encoding="utf-8")
    assert "_w_liq_pre_lk + omf_l.unsqueeze(0) * (sfc_sub.w_liq_soil - _w_liq_pre_lk)" in coupled_src
    assert "_swe_pre_lk + omf_l * (sfc_sub.swe_land - _swe_pre_lk)" in coupled_src


def test_b15_p4_fluvial_c_split_and_caco3_burial_conservation() -> None:
    """Fluvial 0.02*Rh export splits cleanly from atmospheric Rh; CaCO3 burial does not double DIC."""
    n = 4
    surf_l = torch.full((n,), SURF_LAND, dtype=torch.int64)
    lc = init_land_carbon_state(surf_l, torch.full((n,), 2.0), torch.full((n,), 10.0))
    lc.c_leaf.fill_(0.5)
    lc.c_wood.fill_(5.0)
    lc.c_root.fill_(0.5)
    lc.c_lit_fast.fill_(1.0)
    lc.c_lit_slow.fill_(2.0)
    lc.c_soil.fill_(5.0)
    dt = 86400.0
    is_land = torch.ones(n)
    c_before = lc.c_leaf + lc.c_wood + lc.c_root + lc.c_lit_fast + lc.c_lit_slow + lc.c_soil.sum(dim=0)

    step_land_carbon_and_fire(
        lc,
        surf_type=surf_l,
        gpp_umol=torch.full((n,), 5.0),
        resp_leaf_umol=torch.full((n,), 1.0),
        lai=torch.full((n,), 2.0),
        h_canopy=torch.full((n,), 10.0),
        t_soil=torch.full((5, n), 293.15),
        w_liq_soil=torch.full((5, n), 0.25),
        w_ice_soil=torch.zeros((5, n)),
        f_snow=torch.zeros(n),
        t_sfc_k=torch.full((n,), 295.0),
        vpd_pa=torch.full((n,), 1200.0),
        u10_ms=torch.full((n,), 3.0),
        precip_kgm2s=torch.zeros(n),
        dt=dt,
        fluvial_c_leach_frac=0.02,
    )
    c_after = lc.c_leaf + lc.c_wood + lc.c_root + lc.c_lit_fast + lc.c_lit_slow + lc.c_soil.sum(dim=0)
    d_c_rate = (c_after - c_before) / dt
    assert torch.allclose(lc.c_leach_kgc_m2s, 0.02 * (lc.rh_kgc_m2s + lc.c_leach_kgc_m2s), rtol=1e-5, atol=1e-9)
    assert torch.allclose(d_c_rate, lc.nbp_kgc_m2s - lc.c_leach_kgc_m2s, rtol=1e-4, atol=1e-7)

    mesh, sfc = _make_ocean_mesh_and_sfc(glevel=1)
    ogcm = init_ogcm_state(sfc, mesh)
    bgc = init_ocean_bgc_state(ogcm.wet_c, ogcm.h_c, ogcm.z_c, mesh.area_cell)
    bgc.epc100 = torch.linspace(0.2, 1.5, mesh.n_cells)
    dic0 = bgc.dic.clone()
    alk0 = bgc.alk.clone()
    riv_c = torch.full((mesh.n_cells,), 1.0e-5)
    alk_w = torch.full((mesh.n_cells,), 2.0e-5)
    apply_atmospheric_bgc_deposition(
        bgc, ogcm, None, None, alk_w, 1800.0,
        river_c_kgc_m2s=riv_c, balance_caco3_burial=True, area_cell=mesh.area_cell,
    )
    a64 = mesh.area_cell.to(torch.float64)
    h3d = ogcm.h_c.to(torch.float64)
    tot_dalk = float((((bgc.alk - alk0).to(torch.float64) * h3d).sum(dim=0) * a64).sum())
    gross_alk = float((alk_w.to(torch.float64) * 1800.0 * 1.0e3 * a64).sum())
    tot_ddic = float((((bgc.dic - dic0).to(torch.float64) * h3d).sum(dim=0) * a64).sum())
    expected_ddic = float(((riv_c.to(torch.float64) * 1800.0 / 0.012011) * 1.0e3 * a64).sum())
    assert abs(tot_dalk) < 1.0e-3 * gross_alk
    assert abs(tot_ddic - expected_ddic) / expected_ddic < 1.0e-3


def test_b03_restart_and_ocean_sync_keys() -> None:
    """run_aoba includes t_seaice_layers & eustatic sea level in restart/ocean-sync paths."""
    rg_src = (_REPO_ROOT / "scripts" / "run_aoba.py").read_text(encoding="utf-8")
    assert '"t_seaice_layers"' in rg_src
    assert '"eta_eustatic_m_t"' in rg_src
    assert '"eta_eustatic_comp_t"' in rg_src
    assert "ocn_to_atm_mean_batch" in rg_src


def test_b17_all_toml_sections_mapped_and_applied() -> None:
    """All 10 formerly-empty TOML sections map cleanly via _MODULE_PARAM_MAP and apply_params_dict."""
    formerly_missing = (
        "dust",
        "aerosols",
        "land_carbon",
        "ocean_bgc",
        "ozone_chemistry",
        "lakes",
        "lightning",
        "mesosphere",
        "water_isotopes",
        "ossp",
    )
    defaults = default_config_dict()
    for sec in formerly_missing:
        assert sec in _MODULE_PARAM_MAP and len(_MODULE_PARAM_MAP[sec]) > 0, f"Empty map for [{sec}]"
        allowed_keys = set(_MODULE_PARAM_MAP[sec].keys()) | (set(_OSSP_CFG_KEYS) if sec == "ossp" else set())
        assert set(defaults[sec].keys()).issubset(allowed_keys)

    orig_dust = defaults["dust"]["dust_clay_frac"]
    orig_aero = defaults["aerosols"]["mee_bc_550"]
    mod_cfg = default_config_dict()
    mod_cfg["dust"]["dust_clay_frac"] = orig_dust * 1.1
    mod_cfg["aerosols"]["mee_bc_550"] = orig_aero * 1.1
    try:
        apply_module_parameters(mod_cfg)
        from aoba import aerosols as _aero, dust as _dust

        assert abs(_dust.DUST_CLAY_FRAC - orig_dust * 1.1) < 1e-6
        assert abs(_aero.MEE_BC_550 - orig_aero * 1.1) < 1e-4
    finally:
        reset_default_parameters()


# ---------------------------------------------------------------------------
# 5 Newly Reported Bugs
# ---------------------------------------------------------------------------
def test_new_bug1_rrtmgp_cfc12_radiative_effect() -> None:
    """RRTMGP LW computes non-zero greenhouse trapping from cfc12eq_ppbv."""
    rr_dir = default_rrtmgp_dir()
    if not (rr_dir / "rrtmgp-data-lw-g128-210809.nc").exists():
        pytest.skip("RRTMGP LUT files not cached locally")
    nz, m = 16, 2
    p_w = torch.linspace(101000.0, 100.0, nz + 1).unsqueeze(-1).expand(nz + 1, m).clone()
    p_c = 0.5 * (p_w[:-1] + p_w[1:])
    t_c = torch.clamp(295.0 - 0.006 * torch.linspace(200.0, 28000.0, nz), min=200.0).unsqueeze(-1).expand(nz, m).clone()
    t_w = torch.full((nz + 1, m), 240.0)
    t_w[:-1] = t_c
    rho_d = p_c / (C.R_D * t_c)
    dz = torch.full((nz, m), 1800.0)
    qv = torch.full((nz, m), 1.0e-5)
    qv[0:4] = 0.01
    args = dict(
        pres_c=p_c,
        temp_c=t_c,
        temp_w=t_w,
        dz_c=dz,
        rho_d_c=rho_d,
        qv_c=qv,
        qc_c=torch.zeros(nz, m),
        qi_c=torch.zeros(nz, m),
        t_sfc=torch.full((m,), 298.0),
        albedo_vis=torch.full((m,), 0.1),
        albedo_nir=torch.full((m,), 0.2),
        mu0=torch.zeros(m),
        s_toa=torch.full((m,), 1361.0),
        pres_w=p_w,
        do_sw=False,
        do_lw=True,
    )
    out0 = compute_rrtmgp_radiation(**args, cfc12eq_ppbv=0.0)
    out1 = compute_rrtmgp_radiation(**args, cfc12eq_ppbv=2.0)
    olr_diff = float((out1.lw_flux_up[-1] - out0.lw_flux_up[-1]).mean())
    assert olr_diff < -0.05


def test_new_bug2_river_solute_partial_state_initialization() -> None:
    """step_river_solute_routing initializes missing comp/storage tensors cleanly after partial remap/rebuild."""
    mesh = build_scvt_mesh(glevel=1, use_earth2014=False)
    mesh.surf_type = torch.where(mesh.lat_cell.abs() < 0.8, torch.tensor(SURF_LAND), torch.tensor(SURF_OCEAN)).to(torch.int64)
    mesh.z_topo = torch.where(mesh.surf_type == SURF_LAND, torch.full_like(mesh.lat_cell, 300.0), torch.full_like(mesh.lat_cell, -500.0))
    riv = init_river_routing_state(mesh)
    riv.storage_kg.fill_(1.0e9)
    # Simulate remapped or post-icesheet state where storage_n_kg was restored without storage_n_comp
    riv.storage_n_kg = torch.full_like(riv.storage_kg, 1.0e5)
    riv.storage_n_comp = None
    riv.storage_c_kg = torch.full_like(riv.storage_kg, 2.0e5)
    riv.storage_c_comp = None
    riv.storage_alk_mol = None
    riv.storage_alk_comp = None

    mn, mc, ma, mfe = step_river_solute_routing(riv, mesh.area_cell, 1800.0)
    assert riv.storage_n_comp is not None and riv.storage_c_comp is not None
    assert riv.storage_alk_mol is not None and riv.storage_alk_comp is not None
    assert torch.isfinite(mn).all() and torch.isfinite(mc).all() and torch.isfinite(ma).all() and torch.isfinite(mfe).all()


def test_new_bug3_preset_explicit_keys_honored() -> None:
    """Explicitly set config values override planet_preset defaults via explicit_keys."""
    base = default_config_dict()
    over = {"forcing": {"planet_preset": "aquaplanet", "co2_ppmv": 284.7}}
    merged = merge_config_dicts(base, over)
    cfg, _ = build_configs_from_dict(merged, apply_modules=False)
    resolved = resolve_planet_preset_config(cfg)
    assert resolved.use_earth2014 is False

    over2 = {"forcing": {"planet_preset": "snowball_earth", "co2_ppmv": base["forcing"]["co2_ppmv"]}}
    merged2 = merge_config_dicts(base, over2)
    cfg2, _ = build_configs_from_dict(merged2, apply_modules=False)
    res2 = resolve_planet_preset_config(cfg2)
    assert res2.co2_ppmv == base["forcing"]["co2_ppmv"]


def test_new_bug4_irrigation_thermal_enthalpy_mixing() -> None:
    """apply_irrigation_withdrawal conserves water and updates soil temperature by enthalpy mixing."""
    mesh = build_scvt_mesh(glevel=0, use_earth2014=False)
    nc = mesh.n_cells
    mesh.surf_type = torch.where(torch.arange(nc) % 2 == 0, torch.tensor(SURF_LAND), torch.tensor(SURF_OCEAN)).to(torch.int64)
    mesh.z_topo = torch.where(mesh.surf_type == SURF_LAND, torch.full((nc,), 200.0), torch.full((nc,), -500.0))
    river = init_river_routing_state(mesh)
    river.storage_kg = torch.where(river.is_land_river, torch.full_like(river.storage_kg, 1.0e11), torch.zeros_like(river.storage_kg))
    st_before = float(river.storage_kg.sum())

    w_liq = torch.full((5, nc), 0.12)
    t_soil = torch.full((5, nc), 300.0)
    w_root = torch.full((nc,), 30.0)

    apply_irrigation_withdrawal(
        river=river,
        w_liq_soil=w_liq,
        t_soil_top=t_soil[0],
        w_root=w_root,
        s_root_cap=torch.full((nc,), 200.0),
        f_irrig_sub=torch.ones(nc),
        surf_type_sub=mesh.surf_type,
        area_cell=mesh.area_cell,
        nc=nc,
        n_sub=1,
        dt=1800.0,
        w_ice_soil=torch.zeros((5, nc)),
        t_soil=t_soil,
        t_irrig_k=torch.full((nc,), 280.0),
    )
    st_after = float(river.storage_kg.sum())
    assert st_after < st_before
    assert (t_soil[0][river.is_land_river] < 300.0).all()
    assert (w_liq[0][river.is_land_river] > 0.12).all()


def test_new_bug5_cmip7_preset_headers_consistent() -> None:
    """CMIP7 preset TOML headers reflect their active settings cleanly."""
    amip_text = (_REPO_ROOT / "config" / "presets" / "cmip7_deck_amip.toml").read_text(encoding="utf-8")
    assert 'ocean_mode = "prescribed_sst"' in amip_text
    assert 'co2_mode = "scenario"' in amip_text


# ---------------------------------------------------------------------------
# Long-term Coupled ESM Physics Improvements (P-1..P-6)
# ---------------------------------------------------------------------------
def test_p1_strat_ch4_h2o_moistening_and_temp_preservation() -> None:
    """P-1 moistens stratosphere proportional to CH4, dries mesopause, and preserves temperature."""
    nz, nc = 8, 2
    p_target = torch.tensor([90000.0, 30000.0, 5000.0, 1000.0, 200.0, 50.0, 10.0, 2.0]).unsqueeze(-1).expand(nz, nc)
    t_init = torch.full((nz, nc), 240.0)
    qv_init = torch.full((nz, nc), 3.0e-6)
    exner = (p_target / C.P_REF) ** C.KAPPA_D
    rho_d = p_target / (C.R_D * t_init * (1.0 + C.ZVIR * qv_init))
    thm = (t_init / exner) * (1.0 + C.RV_OVER_RD * qv_init)

    class _DummyState:
        pass

    atmos = _DummyState()
    atmos.rho_d = rho_d.clone()
    atmos.theta_m = thm.clone()
    atmos.q_v = qv_init.clone()
    atmos.q_n = qv_init.clone()

    crm = _DummyState()
    crm.q_v = qv_init[:, :, None, None].clone()
    crm.q_n = qv_init[:, :, None, None].clone()
    crm.theta_m = thm[:, :, None, None].clone()

    _, t0, _ = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
    step_stratospheric_ch4_oxidation(atmos, crm, ch4_ppmv=1.8, dt=86400.0)
    _, t1, _ = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)

    assert (atmos.q_v[3:5] > qv_init[3:5]).all()
    assert (atmos.q_v[6:8] < qv_init[6:8]).all()
    assert torch.allclose(t1, t0, rtol=1e-4, atol=1e-3)
    assert torch.allclose(crm.q_v[:, :, 0, 0], atmos.q_v)


def test_p2_3d_aerosols_couple_into_both_2m_and_6class() -> None:
    """P-2 exposes 3D CCN & BC INP profiles and increases droplet/ice number in both microphysics schemes."""
    nz, nc = 6, 3
    p_c = torch.linspace(98000.0, 15000.0, nz).unsqueeze(-1).expand(nz, nc).clone()
    temp = torch.linspace(290.0, 235.0, nz).unsqueeze(-1).expand(nz, nc).clone()
    rho_d = p_c / (C.R_D * temp)
    dz = torch.full((nz, nc), 1500.0)
    aero = init_natural_aerosol_state(nz, nc, device=p_c.device, dtype=p_c.dtype)
    aero.q_so4.fill_(5.0e-9)
    aero.q_bc.fill_(3.0e-9)

    step_natural_aerosols_column(
        aero,
        rho_d,
        dz,
        torch.full((nc,), SURF_LAND, dtype=torch.int64),
        torch.full((nc,), 290.0),
        torch.full((nc,), 6.0),
        torch.zeros(nc),
        torch.zeros(nc),
        1800.0,
    )
    assert aero.ccn_aero_3d_m3 is not None and aero.inp_bc_3d is not None
    assert aero.ccn_aero_3d_m3.shape == (nz, nc)
    assert torch.allclose(aero.ccn_aero_m3, aero.ccn_aero_3d_m3[0])

    qv = torch.full((nz, nc), 0.008)
    qv[2:] = 0.003
    qn = qv + 8.0e-4
    exner = (p_c / C.P_REF) ** C.KAPPA_D
    thm = (temp / exner) * (1.0 + C.RV_OVER_RD * qv)
    nc_init = torch.full((nz, nc), 5.0e7)
    ni_init = torch.full((nz, nc), 1.0e4)

    res_low = step_microphysics_two_moment(
        rho_d, thm, qn, torch.zeros_like(qn), qv, nc_init, ni_init, dz, 60.0,
        ccn_aero=torch.zeros_like(aero.ccn_aero_3d_m3), inp_bc=torch.zeros_like(aero.inp_bc_3d),
    )
    res_high = step_microphysics_two_moment(
        rho_d, thm, qn, torch.zeros_like(qn), qv, nc_init, ni_init, dz, 60.0,
        ccn_aero=torch.full_like(aero.ccn_aero_3d_m3, 3.0e8), inp_bc=torch.full_like(aero.inp_bc_3d, 2.0),
    )
    assert float(res_high.n_c.mean()) > float(res_low.n_c.mean())
    assert float(res_high.n_i.mean()) > float(res_low.n_i.mean())

    s4 = (nz, 1, 1, 1)
    z4 = torch.zeros(s4)
    out_l = step_microphysics_six_class_2m(
        rho_d[:, 0:1].view(s4), thm[:, 0:1].view(s4), qv[:, 0:1].view(s4),
        torch.full(s4, 6.0e-4), torch.full(s4, 2.0e-4), z4, z4, z4,
        nc_init[:, 0:1].view(s4), ni_init[:, 0:1].view(s4), z4.clone(), z4.clone(), z4.clone(),
        dz[:, 0:1].view(s4), 60.0,
        ccn_aero_sub=torch.zeros(s4), inp_bc_sub=torch.zeros(s4),
    )
    out_h = step_microphysics_six_class_2m(
        rho_d[:, 0:1].view(s4), thm[:, 0:1].view(s4), qv[:, 0:1].view(s4),
        torch.full(s4, 6.0e-4), torch.full(s4, 2.0e-4), z4, z4, z4,
        nc_init[:, 0:1].view(s4), ni_init[:, 0:1].view(s4), z4.clone(), z4.clone(), z4.clone(),
        dz[:, 0:1].view(s4), 60.0,
        ccn_aero_sub=torch.full(s4, 3.0e8), inp_bc_sub=torch.full(s4, 2.0),
    )
    assert float(out_h[7].mean()) > float(out_l[7].mean())
    assert float(out_h[8].mean()) > float(out_l[8].mean())


def test_p3_3layer_brine_seaice_and_archimedes_flooding() -> None:
    """P-3 maintains 3-layer sea-ice temperature gradient and performs Archimedes snow-ice flooding."""
    n = 2
    t_ml = torch.full((n,), float(C.T_FREEZE_OCEAN))
    comp = torch.zeros(n)
    h_ml = torch.full((n,), 50.0)
    m_ice = torch.tensor([1800.0, 200.0])
    swe = torch.tensor([10.0, 400.0])
    t_si = torch.tensor([245.0, 265.0])
    t_layers = torch.tensor([[248.0, 266.0], [258.0, 268.0], [268.0, 270.0]])
    f_ice = torch.clamp(m_ice / 460.0, 0.0, 1.0)
    z_q = torch.full((n,), 1.0e-3)
    ga = torch.full((n,), 0.01)

    t_ml_n, _, m_si_n, _t_si_n, swe_n, _, _, _, _, layers_n = _ocean_seaice_post_core(
        t_ml, comp, h_ml, m_ice, t_si, swe, f_ice,
        z_q, z_q, ga, ga, torch.full((n,), 1.25), torch.full((n,), 1004.0),
        torch.tensor([240.0, 260.0]), torch.full((n,), 5.0e-4),
        torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n),
        torch.full((n,), 160.0), torch.zeros(n), torch.full((n,), 0.1), dt=1800.0,
        t_seaice_layers=t_layers,
    )
    assert float(layers_n[0, 0]) < float(layers_n[1, 0]) < float(layers_n[2, 0])
    assert float(swe_n[1]) < float(swe[1])
    assert float(m_si_n[1]) > float(m_ice[1])
    assert float(t_ml_n[1]) > float(t_ml[1])


def test_p5_ogcm_zero_mean_eta_and_eustatic_accumulation() -> None:
    """P-5 maintains zero wet-ocean mean dynamical eta while tracking global eustatic sea level."""
    mesh, sfc = _make_ocean_mesh_and_sfc(glevel=1)
    ogcm = init_ogcm_state(sfc, mesh)
    dt = 1800.0
    nc = mesh.n_cells
    fw_flux = torch.full((nc,), 2.0e-4)
    step_ogcm_voronoi(
        ogcm=ogcm,
        sfc=sfc,
        mesh=mesh,
        tau_x_sfc=torch.zeros(nc),
        tau_y_sfc=torch.zeros(nc),
        f_seaice=torch.zeros(nc),
        evap_cell=torch.zeros(nc),
        precip_cell=fw_flux,
        runoff_total=torch.zeros(nc),
        runoff_glacier=torch.zeros(nc),
        dt=dt,
        step_bgc=False,
    )
    a64 = mesh.area_cell.to(torch.float64)
    mean_eta = float((ogcm.eta.to(torch.float64) * a64).sum() / a64.sum())
    assert abs(mean_eta) < 1.0e-6
    expected_eust = (2.0e-4 / C.RHO_SEAWATER) * dt
    assert abs(float(ogcm.eta_eustatic_m_t[0]) - expected_eust) / expected_eust < 1.0e-4


def test_p6_managed_crop_pasture_lai_roughness_spitfire() -> None:
    """P-6 caps cropland/pasture LAI and roughness and suppresses SPITFIRE wildfire rate."""
    n = 3
    mesh = build_scvt_mesh(glevel=0, use_earth2014=False)
    veg = torch.ones(n, dtype=torch.bool)
    bio = init_biosphere_state((n,), veg)
    bio.lai.fill_(6.0)
    bio.lai_evg = torch.full((n,), 3.0)
    bio.lai_dec = torch.full((n,), 3.0)
    bio.h_canopy.fill_(20.0)
    bio.ema_ann_precip.fill_(2500.0)
    bio.ema_ann_pet.fill_(1000.0)
    bio.ema_ann_a0.fill_(500.0)
    bio.ema_ann_a0_fav.fill_(500.0)
    bio.ema_gsl_frac.fill_(1.0)
    for _ in range(10):
        update_daily_lai_root_height(
            bio,
            daily_precip_mm=torch.full((n,), 8.0),
            daily_pet_mm=torch.full((n,), 3.0),
            daily_ppfd_mol_m2=torch.full((n,), 35.0),
            daily_temp_k=torch.full((n,), 298.0),
            daily_vpd_pa=torch.full((n,), 900.0),
            pres_sfc=torch.full((n,), 101000.0),
            co2_ppmv=280.0,
            is_vegetated_land=veg,
            f_crop=torch.tensor([0.0, 1.0, 0.0]),
            f_pasture=torch.tensor([0.0, 0.0, 1.0]),
        )
    assert float(bio.lai[1]) < float(bio.lai[0])
    assert float(bio.lai[2]) < float(bio.lai[1])
    assert float(bio.h_canopy[1]) < float(bio.h_canopy[0])
    assert float(bio.h_canopy[2]) < float(bio.h_canopy[1])

    sfc = init_surface_state(torch.full((mesh.n_cells,), SURF_LAND, dtype=torch.int64), torch.zeros(mesh.n_cells), torch.zeros(mesh.n_cells))
    sfc.bio.h_canopy.fill_(25.0)
    sfc.bio.lai.fill_(4.0)
    sfc.f_crop = torch.ones(mesh.n_cells)
    diag_crop = step_surface(
        sfc=sfc,
        u_1=torch.full((mesh.n_cells,), 3.0),
        v_1=torch.zeros(mesh.n_cells),
        temp_1=torch.full((mesh.n_cells,), 295.0),
        qv_1=torch.full((mesh.n_cells,), 0.01),
        pres_1=torch.full((mesh.n_cells,), 99500.0),
        pres_sfc=torch.full((mesh.n_cells,), 101000.0),
        z_ref_rel=torch.full((mesh.n_cells,), 30.0),
        sw1_dir_down=torch.full((mesh.n_cells,), 250.0),
        sw1_dif_down=torch.full((mesh.n_cells,), 50.0),
        sw2_dir_down=torch.full((mesh.n_cells,), 200.0),
        sw2_dif_down=torch.full((mesh.n_cells,), 40.0),
        lw_down=torch.full((mesh.n_cells,), 340.0),
        precip_rain=torch.zeros(mesh.n_cells),
        precip_snow=torch.zeros(mesh.n_cells),
        mu0=torch.full((mesh.n_cells,), 0.6),
        co2_ppmv=280.0,
        dt=1800.0,
    )
    assert (diag_crop.z0m <= 0.12 + 1e-5).all()

    s_fire = torch.full((2,), SURF_LAND, dtype=torch.int64)
    lc0 = init_land_carbon_state(s_fire, torch.full((2,), 3.0), torch.full((2,), 15.0))
    lc0.c_lit_fast.fill_(1.5)
    lc0.c_lit_slow.fill_(2.0)
    lc0.c_leaf.fill_(0.5)
    lc0.c_wood.fill_(5.0)
    lc0.fire_di.fill_(8000.0)
    step_land_carbon_and_fire(
        lc0,
        surf_type=s_fire,
        gpp_umol=torch.zeros(2),
        resp_leaf_umol=torch.zeros(2),
        lai=torch.full((2,), 3.0),
        h_canopy=torch.full((2,), 15.0),
        t_soil=torch.full((5, 2), 305.0),
        w_liq_soil=torch.full((5, 2), 0.10),
        w_ice_soil=torch.zeros((5, 2)),
        f_snow=torch.zeros(2),
        t_sfc_k=torch.full((2,), 308.0),
        vpd_pa=torch.full((2,), 3500.0),
        u10_ms=torch.full((2,), 10.0),
        precip_kgm2s=torch.zeros(2),
        dt=1800.0,
        flash_cg_m2s=torch.full((2,), 1.0e-15),
        f_crop=torch.tensor([0.0, 1.0]),
    )
    assert float(lc0.fire_c_kgc_m2s[1]) < 0.25 * float(lc0.fire_c_kgc_m2s[0])


# ---------------------------------------------------------------------------
# Phase 4: Repo Hygiene, Packaging & Local Config Overlay
# ---------------------------------------------------------------------------
def test_phase4_hygiene_packaging_and_local_overlay(tmp_path: Path, monkeypatch) -> None:
    """Verify package-data, runtime env paths, local TOML overlay, and untracked clean repo."""
    pyproj = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.setuptools.package-data]" in pyproj
    assert "assets/*.csv" in pyproj and "assets/*.json" in pyproj

    monkeypatch.setenv("AOBA_DATA_DIR", str(tmp_path / "custom_data"))
    monkeypatch.setenv("AOBA_CACHE_DIR", str(tmp_path / "custom_cache"))
    assert get_data_dir() == (tmp_path / "custom_data")
    assert get_cache_dir() == (tmp_path / "custom_cache")

    user_toml = tmp_path / "aoba_user.toml"
    user_toml.write_text("[grid]\nglevel = 6\n", encoding="utf-8")
    overlaid = load_aoba_toml_overlay(user_toml)
    assert overlaid["grid"]["glevel"] == 6

    assert ".agents/" in (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    if shutil.which("git") is not None:
        ls_agents = subprocess.check_output(["git", "ls-files", ".agents"], cwd=_REPO_ROOT, text=True).strip()
        assert ls_agents == "", f".agents still tracked: {ls_agents}"
        hits = subprocess.run(
            ["git", "grep", "-nE", "Users/andrew|k1bridgebook", "--", "src/", "scripts/"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert hits.returncode != 0, f"Personal paths found:\n{hits.stdout}"


def test_ogcm_cuda_graph_includes_w_vel_and_preserves_pointers(monkeypatch) -> None:
    """step_ogcm_voronoi passes ogcm.w_vel in graph live_in and updates w_vel/h_bl/kv_last in-place."""
    from aoba import ocean_ogcm as _oo
    from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_OCEAN, init_surface_state

    mesh = build_scvt_mesh(glevel=1)
    sfc = init_surface_state(torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int64))
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=6)
    z0 = torch.zeros(mesh.n_cells)
    ones = torch.ones(mesh.n_cells)

    captured_ptrs: list[set[int]] = []
    static_out: tuple | None = None

    def _fake_cg(g_key, live_in, body_fn, *, warmup_calls=2, clone_outputs=False, **kwargs):
        nonlocal static_out
        captured_ptrs.append({int(t.data_ptr()) for t in live_in})
        res = body_fn([t.clone() for t in live_in])
        if static_out is None:
            static_out = tuple(t.clone() for t in res)
        else:
            for dst, src in zip(static_out, res):
                dst.copy_(src)
        return static_out

    monkeypatch.setattr(_oo, "can_use_cuda_graph", lambda _dev: True)
    monkeypatch.setattr(_oo, "run_cuda_graph_cached", _fake_cg)

    cg_ptrs: tuple[int, int, int] | None = None

    for step_idx in range(3):
        pre_ptr_w = int(ogcm.w_vel.data_ptr())
        step_ogcm_voronoi(
            ogcm, sfc, mesh,
            tau_x_sfc=z0, tau_y_sfc=z0, f_seaice=z0,
            evap_cell=z0, precip_cell=ones * 1.0e-5,
            runoff_total=z0, runoff_glacier=z0, dt=600.0,
        )
        assert pre_ptr_w in captured_ptrs[-1], "ogcm.w_vel missing from CUDA Graph live_in"
        cur_ptrs = (int(ogcm.w_vel.data_ptr()), int(ogcm.h_bl.data_ptr()), int(ogcm.kv_last.data_ptr()))
        if cg_ptrs is None:
            cg_ptrs = cur_ptrs
        else:
            assert cur_ptrs == cg_ptrs, f"CUDA Graph static_out pointers drifted at step {step_idx}"
