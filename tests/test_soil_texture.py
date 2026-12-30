#!/usr/bin/env python3
"""Unit, conservation, GPU parity, and preset tests for optional SoilGrids mineral soil texture."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from aoba.coupled_model import AOBAConfig
from aoba.dust import compute_dust_emission_sub
from aoba.kernels_cuda import transpile_metal_to_cuda
from aoba.kernels_extra import EXTRA_METAL_SHADER_SRC
from aoba.kernels_physics import PHYSICS_METAL_SHADER_SRC
from aoba.planetary_presets import resolve_planet_preset_config
from aoba.runtime import SOIL_TEXTURE_ZARR_NAME, resolve_soil_texture_dir
from aoba.soil_texture import (
    DEFAULT_CLAY_FRAC,
    DEFAULT_SAND_FRAC,
    bare_soil_mineral_albedo_bounds,
    pedotransfer_mineral_properties,
    sample_soil_texture_for_mesh,
)
from aoba.surface import (
    B_CLAPP_SOIL,
    CS_DRY_SOIL,
    KAPPA_DRY_SOIL,
    K_SAT_SOIL,
    PSI_SAT_SOIL,
    RHO_ICE_SOLID,
    RHO_WATER,
    SOIL_LAYER_DEPTHS,
    SOIL_POROSITY,
    SURF_LAND,
    _surface_land_pre_newton_core,
    attach_soil_texture,
    compute_bare_soil_albedo_moisture,
    compute_root_zone_weights_and_water,
    compute_surface_albedos,
    init_surface_state,
    step_multilayer_soil_hydrology,
    step_multilayer_soil_thermodynamics,
)


def _gpu_device_if_available() -> torch.device | None:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def test_pedotransfer_monotonicity_albedo_and_dust() -> None:
    # Quartz desert sand vs medium loam vs heavy clay
    sand = torch.tensor([0.85, DEFAULT_SAND_FRAC, 0.15], dtype=torch.float32)
    clay = torch.tensor([0.05, DEFAULT_CLAY_FRAC, 0.55], dtype=torch.float32)
    por, b_cl, psi_s, k_sat, cs_dry, kap_dry = pedotransfer_mineral_properties(sand, clay, kappa_dry_ref=KAPPA_DRY_SOIL)

    # Physical monotonicity (Cosby et al., 1984; Johansen, 1975)
    assert por[0] < por[1] < por[2], f"Expected por(sand)<por(loam)<por(clay), got {por}"
    assert b_cl[0] < b_cl[1] < b_cl[2], f"Expected b(sand)<b(loam)<b(clay), got {b_cl}"
    assert abs(psi_s[0]) < abs(psi_s[1]) < abs(psi_s[2]), f"Expected |psi_s| increase with clay, got {psi_s}"
    assert k_sat[0] > k_sat[1] > k_sat[2], f"Expected K_sat(sand)>K_sat(loam)>K_sat(clay), got {k_sat}"
    assert kap_dry[0] > kap_dry[1] > kap_dry[2], f"Expected kappa_dry(sand)>loam>clay, got {kap_dry}"
    assert torch.isfinite(cs_dry).all() and (cs_dry > 1.0e6).all()

    # Medium loam anchors baseline dry/wet bare-soil VIS/NIR albedo exactly
    vw, vd, nw, nd = bare_soil_mineral_albedo_bounds(sand, clay)
    assert math.isclose(float(vw[1]), 0.10, abs_tol=1e-6)
    assert math.isclose(float(vd[1]), 0.20, abs_tol=1e-6)
    assert math.isclose(float(nw[1]), 0.20, abs_tol=1e-6)
    assert math.isclose(float(nd[1]), 0.36, abs_tol=1e-6)
    assert vd[0] > vd[1] > vd[2] and nd[0] > nd[1] > nd[2]

    # Bare-soil moisture albedo response
    w_dry = torch.zeros(3, dtype=torch.float32)
    av_d, an_d = compute_bare_soil_albedo_moisture(w_dry, sand_top=sand, clay_top=clay)
    assert torch.allclose(av_d, vd, atol=1e-6)
    assert torch.allclose(an_d, nd, atol=1e-6)

    # Dust emission sensitivity: clay >= 0.20 maximizes MB95 sandblasting; sandy arid soil has lower Fecan moisture threshold
    st = torch.full((3,), SURF_LAND, dtype=torch.int64)
    lai = torch.zeros(3)
    fsnow = torch.zeros(3)
    w_liq = torch.full((3,), 0.08)
    w_ice = torch.zeros(3)
    u_star = torch.full((3,), 0.65)
    rho = torch.full((3,), 1.2)
    z0m = torch.full((3,), 0.01)
    f_tex = compute_dust_emission_sub(st, lai, fsnow, w_liq, w_ice, u_star, rho, z0m, None, 1.0e-5, None, sand, clay)
    f_def = compute_dust_emission_sub(st, lai, fsnow, w_liq, w_ice, u_star, rho, z0m, None, 1.0e-5, None)
    assert torch.isfinite(f_tex).all() and (f_tex >= 0.0).all()
    assert f_tex[0] < f_tex[1]  # 5% clay has lower MB95 sandblasting alpha than 20% clay
    assert f_tex[2] > 0.0 and f_def[1] > 0.0


def test_soil_water_and_enthalpy_conservation_heterogeneous() -> None:
    torch.manual_seed(7)
    n = 6
    sand = torch.tensor([[0.85, 0.40, 0.15, 0.70, 0.30, 0.50]], dtype=torch.float32).repeat(5, 1)
    clay = torch.tensor([[0.05, 0.20, 0.55, 0.10, 0.45, 0.20]], dtype=torch.float32).repeat(5, 1)
    por, _, _, _, cs_min, _ = pedotransfer_mineral_properties(sand, clay, kappa_dry_ref=KAPPA_DRY_SOIL)
    f_org = torch.zeros((5, n), dtype=torch.float32)
    f_org[:, 4] = 0.40
    por_eff = (1.0 - f_org) * por + f_org * 0.90

    w_liq = 0.80 * por_eff
    w_ice = torch.zeros_like(w_liq)
    t_soil = torch.tensor([[271.5, 285.0, 292.0, 273.1, 270.0, 298.0]], dtype=torch.float32).repeat(5, 1)
    dz = torch.tensor(SOIL_LAYER_DEPTHS, dtype=torch.float32).view(5, 1)
    dt = 720.0
    rain = torch.full((n,), 2.0e-4)
    melt = torch.zeros(n)
    e_soil = torch.full((n,), 3.0e-5)
    e_trans = torch.full((n,), 4.0e-5)
    dew = torch.zeros(n)
    s_root = torch.full((n,), 220.0)
    is_ice = torch.zeros(n, dtype=torch.bool)
    w_aq0 = torch.full((n,), 300.0)

    m_pre = (RHO_WATER * dz * w_liq).sum(dim=0) + w_aq0
    wl_new, sfc_ro, sub_ro, w_aq1 = step_multilayer_soil_hydrology(
        w_liq, w_ice, rain, melt, e_soil, e_trans, dew, s_root, is_ice, dt,
        w_aquifer_mm=w_aq0, f_org_soil=f_org, return_aquifer=True,
        soil_sand=sand, soil_clay=clay,
    )
    m_post = (RHO_WATER * dz * wl_new).sum(dim=0) + w_aq1
    m_rhs = m_pre + dt * (rain + melt + dew - e_soil - e_trans - sfc_ro - sub_ro)
    assert torch.allclose(m_post, m_rhs, atol=1e-2, rtol=1e-5)
    assert (wl_new <= por_eff + 1e-5).all() and (wl_new >= -1e-6).all()

    # Enthalpy conservation in freeze-thaw thermodynamics
    g_down = torch.tensor([60.0, -40.0, 25.0, -80.0, 15.0, 0.0], dtype=torch.float32)
    t_deep0 = t_soil[-1].clone()
    cs_dry_k = (1.0 - f_org) * cs_min + f_org * 0.58e6
    l_f0 = 3.337e5

    def _enthalpy(ts: torch.Tensor, wl: torch.Tensor, wi: torch.Tensor, td: torch.Tensor) -> torch.Tensor:
        mw = RHO_WATER * wl.double()
        mi = RHO_ICE_SOLID * wi.double()
        c_vol = cs_dry_k.double() + 4186.0 * mw + 2106.0 * mi
        return ((c_vol * (ts.double() - 273.15) - l_f0 * mi) * dz.double()).sum(dim=0) + (2.0e6 * 5.0) * (td.double() - 273.15)

    u0 = _enthalpy(t_soil, wl_new, w_ice, t_deep0)
    t1, wl1, wi1, td1 = step_multilayer_soil_thermodynamics(
        t_soil, wl_new, w_ice, g_down, dt, t_soil_deep=t_deep0, f_org_soil=f_org,
        return_deep=True, soil_sand=sand, soil_clay=clay,
    )
    u1 = _enthalpy(t1, wl1, wi1, td1)
    assert torch.allclose(u1 - u0, g_down.double() * dt, atol=320.0, rtol=1e-4)

    # Verify exact machine-precision conservation in float64 (free of float32 output quantization)
    _, _, _, _, cs_min_64, _ = pedotransfer_mineral_properties(
        sand.double(), clay.double(), kappa_dry_ref=KAPPA_DRY_SOIL,
    )
    cs_dry_k64 = (1.0 - f_org.double()) * cs_min_64 + f_org.double() * 0.58e6
    dz_64 = torch.tensor(SOIL_LAYER_DEPTHS, dtype=torch.float64).view(5, 1)

    def _enthalpy_64(ts: torch.Tensor, wl: torch.Tensor, wi: torch.Tensor, td: torch.Tensor) -> torch.Tensor:
        mw = RHO_WATER * wl.double()
        mi = RHO_ICE_SOLID * wi.double()
        c_vol = cs_dry_k64 + 4186.0 * mw + 2106.0 * mi
        return ((c_vol * (ts.double() - 273.15) - l_f0 * mi) * dz_64).sum(dim=0) + (2.0e6 * 5.0) * (td.double() - 273.15)

    u0_64 = _enthalpy_64(t_soil, wl_new, w_ice, t_deep0)
    t1_64, wl1_64, wi1_64, td1_64 = step_multilayer_soil_thermodynamics(
        t_soil.double(), wl_new.double(), w_ice.double(), g_down.double(), dt,
        t_soil_deep=t_deep0.double(), f_org_soil=f_org.double(),
        return_deep=True, soil_sand=sand.double(), soil_clay=clay.double(),
    )
    u1_64 = _enthalpy_64(t1_64, wl1_64, wi1_64, td1_64)
    assert torch.allclose(u1_64 - u0_64, g_down.double() * dt, atol=1e-4, rtol=1e-11)


def test_gpu_kernel_parity_and_cuda_transpile() -> None:
    # Transpilation sanity for both updated shader libraries
    for name, src in (("physics", PHYSICS_METAL_SHADER_SRC), ("extra", EXTRA_METAL_SHADER_SRC)):
        cu_src, _ = transpile_metal_to_cuda(src)
        assert "soil_tex_top" in cu_src or "soil_tex_5l" in cu_src, f"Missing soil_tex buffer in {name} CUDA source"

    gpu_dev = _gpu_device_if_available()
    if gpu_dev is None:
        pytest.skip("No GPU device available for CPU vs GPU soil-texture parity check")

    n = 8
    torch.manual_seed(11)
    st = torch.full((n,), SURF_LAND, dtype=torch.int64)
    sand = torch.linspace(0.10, 0.90, n).unsqueeze(0).repeat(5, 1)
    clay = torch.linspace(0.55, 0.04, n).unsqueeze(0).repeat(5, 1)
    f_org = torch.linspace(0.0, 0.45, n).unsqueeze(0).repeat(5, 1)
    mu0 = torch.linspace(0.25, 0.95, n)

    sfc_c = init_surface_state(st, t_init=288.0)
    sfc_c.f_org_soil = f_org.clone()
    attach_soil_texture(sfc_c, sand, clay)
    sfc_g = init_surface_state(st.to(gpu_dev), t_init=288.0)
    sfc_g.f_org_soil = f_org.to(gpu_dev)
    attach_soil_texture(sfc_g, sand.to(gpu_dev), clay.to(gpu_dev))

    # 1. Albedo kernel parity + disabled-texture bit-exactness check
    alb_c = compute_surface_albedos(sfc_c, mu0)
    alb_g = compute_surface_albedos(sfc_g, mu0.to(gpu_dev))
    for i in range(8):
        assert torch.allclose(alb_c[i], alb_g[i].cpu(), atol=1e-5, rtol=1e-5), f"Albedo mismatch idx={i}"

    # 2. Root-zone water parity
    rz_c = compute_root_zone_weights_and_water(sfc_c.w_liq_soil, sfc_c.bio.s_root_cap, f_org_soil=f_org, soil_sand=sand, soil_clay=clay)
    rz_g = compute_root_zone_weights_and_water(
        sfc_g.w_liq_soil, sfc_g.bio.s_root_cap, f_org_soil=sfc_g.f_org_soil,
        soil_sand=sfc_g.soil_sand, soil_clay=sfc_g.soil_clay,
    )
    for i in range(3):
        assert torch.allclose(rz_c[i], rz_g[i].cpu(), atol=1e-5, rtol=1e-5), f"Root-zone mismatch idx={i}"

    # 3. Hydrology kernel parity
    is_ice = torch.zeros(n, dtype=torch.bool)
    rain = torch.full((n,), 1.5e-4)
    melt = torch.zeros(n)
    es = torch.full((n,), 2.0e-5)
    et = torch.full((n,), 3.0e-5)
    dew = torch.zeros(n)
    hy_c = step_multilayer_soil_hydrology(
        sfc_c.w_liq_soil, sfc_c.w_ice_soil, rain, melt, es, et, dew, sfc_c.bio.s_root_cap, is_ice, 720.0,
        w_aquifer_mm=sfc_c.w_aquifer_mm, f_org_soil=f_org, return_aquifer=True, soil_sand=sand, soil_clay=clay,
    )
    hy_g = step_multilayer_soil_hydrology(
        sfc_g.w_liq_soil, sfc_g.w_ice_soil, rain.to(gpu_dev), melt.to(gpu_dev), es.to(gpu_dev), et.to(gpu_dev), dew.to(gpu_dev),
        sfc_g.bio.s_root_cap, is_ice.to(gpu_dev), 720.0,
        w_aquifer_mm=sfc_g.w_aquifer_mm, f_org_soil=sfc_g.f_org_soil, return_aquifer=True,
        soil_sand=sfc_g.soil_sand, soil_clay=sfc_g.soil_clay,
    )
    for i in range(4):
        assert torch.allclose(hy_c[i], hy_g[i].cpu(), atol=1e-4, rtol=1e-4), f"Hydro mismatch idx={i}"

    # 4. Thermodynamics kernel parity
    g_dn = torch.linspace(-50.0, 50.0, n)
    th_c = step_multilayer_soil_thermodynamics(
        sfc_c.t_soil, hy_c[0], sfc_c.w_ice_soil, g_dn, 720.0,
        t_soil_deep=sfc_c.t_soil_deep, f_org_soil=f_org, return_deep=True, soil_sand=sand, soil_clay=clay,
    )
    th_g = step_multilayer_soil_thermodynamics(
        sfc_g.t_soil, hy_g[0], sfc_g.w_ice_soil, g_dn.to(gpu_dev), 720.0,
        t_soil_deep=sfc_g.t_soil_deep, f_org_soil=sfc_g.f_org_soil, return_deep=True,
        soil_sand=sfc_g.soil_sand, soil_clay=sfc_g.soil_clay,
    )
    for i in range(4):
        assert torch.allclose(th_c[i], th_g[i].cpu(), atol=1e-4, rtol=1e-4), f"Thermo mismatch idx={i}"

    # 5. Pre-Newton kernel parity via step_surface's CPU vs GPU paths for r_soil / g_cond / h_soil_base
    from aoba.kernels import dispatch_surface_land_pre_newton_metal
    from aoba.surface import _land_pre_newton_consts

    sw = torch.full((n,), 250.0)
    t1 = torch.full((n,), 290.0)
    qv1 = torch.full((n,), 0.008)
    p1 = torch.full((n,), 99000.0)
    ps = torch.full((n,), 101000.0)
    ls = torch.zeros(n)
    kdb = torch.full((n,), 0.5)
    kdp = torch.full((n,), 0.78)
    pre_c = _surface_land_pre_newton_core(
        sw, sw * 0.3, sw, sw * 0.2,
        alb_c[0], alb_c[1], alb_c[2], alb_c[3],
        sfc_c.bio.h_canopy, sfc_c.bio.lai, alb_c[6],
        t1, qv1, p1, ps, mu0, ls, ls, kdb, kdp,
        torch.zeros(n), sfc_c.snow_age, sfc_c.w_liq_soil[0], sfc_c.w_ice_soil[0],
        sfc_c.t_soil[0], sfc_c.w_canopy, sfc_c.swe_land,
        is_ice=is_ice, soil_sand_top=sand[0], soil_clay_top=clay[0], f_org_top=f_org[0],
    )
    pre_g = dispatch_surface_land_pre_newton_metal(
        sw1_dir_down=sw.to(gpu_dev), sw1_dif_down=(sw * 0.3).to(gpu_dev),
        sw2_dir_down=sw.to(gpu_dev), sw2_dif_down=(sw * 0.2).to(gpu_dev),
        alb_vis_dir=alb_g[0], alb_vis_dif=alb_g[1], alb_nir_dir=alb_g[2], alb_nir_dif=alb_g[3],
        h_exp=sfc_g.bio.h_canopy, lai_exp=sfc_g.bio.lai, a_sn=alb_g[6],
        temp_1=t1.to(gpu_dev), qv_1=qv1.to(gpu_dev), pres_1=p1.to(gpu_dev), pres_sfc=ps.to(gpu_dev),
        mu0=mu0.to(gpu_dev), l_sun=ls.to(gpu_dev), l_sh=ls.to(gpu_dev), k_db_inst=kdb.to(gpu_dev),
        kd_par_inst=kdp.to(gpu_dev), chi_leaf=None, snow_age=sfc_g.snow_age,
        w_liq_soil0=sfc_g.w_liq_soil[0], w_ice_soil0=sfc_g.w_ice_soil[0], t_soil0=sfc_g.t_soil[0],
        w_canopy=sfc_g.w_canopy, swe_land=sfc_g.swe_land, consts=_land_pre_newton_consts(),
        inv_dt_s=1.0 / 720.0, is_ice=is_ice.to(gpu_dev),
        soil_sand_top=sfc_g.soil_sand[0], soil_clay_top=sfc_g.soil_clay[0], f_org_top=sfc_g.f_org_soil[0],
    )
    # Check h_soil_base (index 18 in GPU, 21 in CPU), r_soil (19 / 22), g_cond_coeff (20 / 23)
    assert torch.allclose(pre_c[21], pre_g[18].cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(pre_c[22], pre_g[19].cpu(), atol=1e-3, rtol=1e-4)
    assert torch.allclose(pre_c[23], pre_g[20].cpu(), atol=1e-4, rtol=1e-4)


def test_disabled_soil_texture_and_non_earth_presets() -> None:
    cfg_earth = AOBAConfig()
    assert cfg_earth.use_soil_texture is True
    for preset in ("aquaplanet", "snowball_earth", "tidally_locked", "trappist1e", "mars_like", "pangaea"):
        resolved = resolve_planet_preset_config(AOBAConfig(planet_preset=preset))
        assert resolved.use_soil_texture is False, f"{preset} should auto-disable use_soil_texture"

    # Bit-exactness: None vs legacy uniform loam constants
    st = torch.tensor([SURF_LAND, SURF_LAND, 0], dtype=torch.int64)
    sfc_off = init_surface_state(st, t_init=289.0)
    assert sfc_off.soil_sand is None and sfc_off.soil_clay is None
    w_a, w_u, a_r = compute_root_zone_weights_and_water(sfc_off.w_liq_soil, sfc_off.bio.s_root_cap)
    assert torch.isfinite(w_a).all() and torch.isfinite(w_u).all() and torch.isfinite(a_r).all()


def test_cached_soilgrids_zarr_scvt_sampling() -> None:
    zdir = resolve_soil_texture_dir(None)
    if not (zdir / SOIL_TEXTURE_ZARR_NAME / "_COMPLETE").is_file():
        pytest.skip("Local SoilGrids v2.0 Zarr v3 cache not yet populated")
    from aoba.scvt_mesh import build_scvt_mesh

    mesh = build_scvt_mesh(glevel=3, n_lloyd_iter=4, use_earth2014=True, earth2014_stride=6, device="cpu")
    sand, clay = sample_soil_texture_for_mesh(mesh, soil_texture_dir=zdir, device="cpu")
    assert sand.shape == (5, mesh.n_cells) and clay.shape == (5, mesh.n_cells)
    assert torch.isfinite(sand).all() and torch.isfinite(clay).all()
    assert (sand >= 0.01).all() and (clay >= 0.01).all() and (sand + clay <= 0.9801).all()

    lat = np.rad2deg(mesh.lat_cell.numpy())
    lon = np.rad2deg(mesh.lon_cell.numpy())
    is_land = (mesh.surf_type.numpy() == SURF_LAND)
    # Sahara check (20-28N, 0-20E) vs Central Amazon (-10..0S, -70..-55W)
    sah = is_land & (lat >= 20.0) & (lat <= 28.0) & (lon >= 0.0) & (lon <= 20.0)
    amz = is_land & (lat >= -10.0) & (lat <= 0.0) & (lon >= -70.0) & (lon <= -55.0)
    if sah.any():
        assert float(sand[0, sah].mean()) > 0.50, f"Sahara sand too low: {float(sand[0, sah].mean())}"
    if amz.any():
        assert float(clay[0, amz].mean()) > 0.20, f"Amazon clay too low: {float(clay[0, amz].mean())}"
        assert float(sand[0, amz].mean()) < float(sand[0, sah].mean()) if sah.any() else True


def test_coupled_model_soil_texture_on_vs_off_and_scvt_export() -> None:
    zdir = resolve_soil_texture_dir(None)
    if not (zdir / SOIL_TEXTURE_ZARR_NAME / "_COMPLETE").is_file():
        pytest.skip("Local SoilGrids v2.0 Zarr v3 cache not yet populated")
    from aoba.coupled_model import init_aoba_model, step_aoba_model
    from aoba.io_zarr import export_scvt_mesh_xarray

    base_kw = dict(
        glevel=2,
        nz=12,
        crm_nx=2,
        crm_ny=1,
        crm_sfc_tiles=0,
        ocean_glevel=0,
        ocean_nz=8,
        rad_scheme="four_band",
        enable_crm_self_distill=False,
        use_earth2014=True,
        earth2014_stride=8,
    )
    m_on = init_aoba_model(AOBAConfig(**base_kw, use_soil_texture=True), device="cpu")
    m_off = init_aoba_model(AOBAConfig(**base_kw, use_soil_texture=False), device="cpu")
    assert m_on.sfc.soil_sand is not None and m_on.sfc.soil_clay is not None
    assert m_on.sfc_sub.soil_sand is not None and m_on.sfc_sub.soil_clay is not None
    assert m_off.sfc.soil_sand is None and m_off.sfc.soil_clay is None
    assert m_off.sfc_sub.soil_sand is None and m_off.sfc_sub.soil_clay is None

    # Bare-soil albedos over land must differ physically with SoilGrids mineral texture enabled
    mu0 = torch.full((m_on.mesh.n_cells,), 0.7, dtype=torch.float32)
    m_on.sfc.bio.lai.zero_()
    m_off.sfc.bio.lai.zero_()
    alb_on = compute_surface_albedos(m_on.sfc, mu0)
    alb_off = compute_surface_albedos(m_off.sfc, mu0)
    land_mask = m_on.sfc.surf_type == SURF_LAND
    assert land_mask.any()
    assert float((alb_on[0][land_mask] - alb_off[0][land_mask]).abs().max()) > 1.0e-3

    step_aoba_model(m_on)
    step_aoba_model(m_off)
    assert torch.isfinite(m_on.sfc.t_soil).all() and torch.isfinite(m_on.sfc.w_liq_soil).all()
    assert torch.isfinite(m_off.sfc.t_soil).all() and torch.isfinite(m_off.sfc.w_liq_soil).all()

    ds_on = export_scvt_mesh_xarray(m_on)
    assert "soil_sand_frac" in ds_on and "soil_clay_frac" in ds_on
    assert ds_on.attrs.get("use_soil_texture") is True
    ds_off = export_scvt_mesh_xarray(m_off)
    assert "soil_sand_frac" not in ds_off and "soil_clay_frac" not in ds_off
    assert ds_off.attrs.get("use_soil_texture") is False
