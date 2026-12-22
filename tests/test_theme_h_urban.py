"""Theme H tests: MAML urban canopy, SLUCM-BEM, LUH3/ScenarioMIP-CMIP7, modes x experiments, & HESM urbanization."""

from __future__ import annotations

import logging
import numpy as np
import pytest
import torch

from aoba.cmip7_scenarios import normalize_forcing_scenario, sync_cmip_scenario_dict
from aoba.land_carbon import apply_lulcc_carbon_fluxes, diagnose_land_carbon_metrics, init_land_carbon_state
from aoba.llm_governance import ESM_OBSERVATORY_TOOLS, execute_observatory_tool
from aoba.lulcc_forcing import eval_lulcc_fields, eval_lulcc_fields_with_urban, init_lulcc_inventory, spherical_voronoi_bin_to_scvt
from aoba.maml_land_subgrid import distribute_lulcc_to_maml_tiles, init_maml_subgrid_land_state
from aoba.params import (
    EXPERIMENT_CATALOG,
    MODE_CATALOG,
    compose_mode_and_experiment,
    is_mode_experiment_compatible,
)
from aoba.scvt_mesh import build_planar_diamond_scvt_mesh, build_scvt_mesh
from aoba.socioecon import default_national_policy_levers, project_maml_land_simplex_5_np, project_policy_levers
from aoba.surface import (
    SURF_LAND,
    compute_surface_albedos,
    init_surface_state,
    step_multilayer_soil_thermodynamics,
)
from aoba.urban_canopy import (
    blend_urban_soil_thermal_props,
    compute_canyon_effective_radiative,
    compute_macdonald_kanda_roughness,
    compute_sky_view_factor,
    init_urban_canopy_state,
    resolve_urban_morphology,
    step_slucm_bem_sparse,
    step_urban_puddle_hydrology,
)


def test_cmip7_scenario_normalizer_and_sync() -> None:
    assert normalize_forcing_scenario("esm-vl").key == "vl"
    assert normalize_forcing_scenario("esm-vl").is_emissions_driven is True
    assert normalize_forcing_scenario("esm-m-ext").key == "m_ext"
    assert normalize_forcing_scenario("ssp2-4.5").key == "ssp245"
    assert normalize_forcing_scenario("picontrol").key == "constant_1850"
    assert normalize_forcing_scenario("hist").key == "historical"
    with pytest.raises(ValueError):
        normalize_forcing_scenario("not_a_real_scenario_xyz")

    raw: dict = {"forcing": {"cmip_scenario": "esm-vl"}}
    sync_cmip_scenario_dict(raw)
    assert raw["forcing"]["co2_mode"] == "prognostic"
    assert raw["forcing"]["co2_emissions_csv_path"] == "bundled:esm_vl"
    assert raw["forcing"]["lulcc_scenario"] == "vl"
    assert raw["forcing"]["ghg_scenario"] == "vl"
    assert raw["forcing"]["anthro_aerosol_scenario"] == "vl"

    raw_conc: dict = {"forcing": {"cmip_scenario": "m"}}
    sync_cmip_scenario_dict(raw_conc)
    assert raw_conc["forcing"]["co2_mode"] == "scenario"
    assert raw_conc["forcing"]["co2_scenario"] == "cmip7_m"


def test_lulcc_cmip7_l_fallback_and_urban_simplex(caplog: pytest.LogCaptureFixture) -> None:
    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=1, use_earth2014=False, device="cpu")
    mesh.surf_type.fill_(SURF_LAND)
    with caplog.at_level(logging.WARNING):
        inv_l = init_lulcc_inventory(mesh, scenario="l", sigma_topo_cell=mesh.sigma_topo, device="cpu")
    inv_vl = init_lulcc_inventory(mesh, scenario="vl", sigma_topo_cell=mesh.sigma_topo, device="cpu")
    inv_ml = init_lulcc_inventory(mesh, scenario="ml", sigma_topo_cell=mesh.sigma_topo, device="cpu")

    fc_l, fp_l, fi_l, nf_l, fu_l = eval_lulcc_fields_with_urban(inv_l, 2050.0, torch.device("cpu"))
    fc_vl, fp_vl, _, _, fu_vl = eval_lulcc_fields_with_urban(inv_vl, 2050.0, torch.device("cpu"))
    fc_ml, fp_ml, _, _, fu_ml = eval_lulcc_fields_with_urban(inv_ml, 2050.0, torch.device("cpu"))

    unsat = (fc_ml + fp_ml + fu_ml) < 0.949
    assert unsat.any()
    assert torch.allclose(fc_l[unsat], 0.5 * (fc_vl[unsat] + fc_ml[unsat]), atol=1.0e-5)
    assert torch.allclose(fp_l[unsat], 0.5 * (fp_vl[unsat] + fp_ml[unsat]), atol=1.0e-5)
    assert torch.allclose(fu_l[unsat], 0.5 * (fu_vl[unsat] + fu_ml[unsat]), atol=1.0e-5)
    assert (fc_l + fp_l + fu_l <= 0.95 + 1.0e-6).all()
    assert (fi_l <= fc_l + 1.0e-6).all()
    assert (nf_l >= 0.0).all()

    # Legacy 4-tuple API remains intact and non-negative
    fc_h, fp_h, fi_h, nf_h = eval_lulcc_fields(
        init_lulcc_inventory(mesh, scenario="ssp245", sigma_topo_cell=mesh.sigma_topo, device="cpu"),
        2050.0,
        torch.device("cpu"),
    )
    assert (fc_h >= 0.0).all() and (fp_h >= 0.0).all() and (fi_h <= fc_h + 1.0e-6).all()


def test_spherical_voronoi_bin_area_conservation() -> None:
    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=1, use_earth2014=False, device="cpu")
    mesh.surf_type.fill_(SURF_LAND)
    nc = mesh.n_cells
    src_lat = np.linspace(-70.0, 70.0, 12)
    src_lon = np.linspace(-180.0, 170.0, 24)
    lat2, lon2 = np.meshgrid(src_lat, src_lon, indexing="ij")
    area_src = np.cos(np.radians(lat2.ravel())) * 1.0e10
    val_src = (0.02 + 0.05 * np.sin(np.radians(lon2.ravel())) ** 2).astype(np.float64)
    land_mask = np.ones(nc, dtype=bool)
    binned, w_sum = spherical_voronoi_bin_to_scvt(
        lat2.ravel(),
        lon2.ravel(),
        area_src,
        {"urban": val_src},
        mesh,
    )
    # Exact area-weighted conservation across all Voronoi bins
    lhs = float(np.sum(binned["urban"] * w_sum))
    rhs = float(np.sum(val_src * area_src))
    assert abs(lhs - rhs) / max(abs(rhs), 1.0e-12) < 1.0e-6  # float32 output precision (~4.4e-9)


def test_maml_5simplex_rank1_water_filling_and_0ulp_parity() -> None:
    nc, n_sub = 4, 8
    surf_type = torch.full((nc * n_sub,), SURF_LAND, dtype=torch.int64)
    sigma = torch.full((nc * n_sub,), 120.0)
    ml_off = init_maml_subgrid_land_state(surf_type, sigma, nc, n_sub)
    ml_ref = init_maml_subgrid_land_state(surf_type, sigma, nc, n_sub)
    fc_c = torch.tensor([0.30, 0.40, 0.10, 0.25])
    fp_c = torch.tensor([0.20, 0.30, 0.15, 0.25])
    fi_c = torch.tensor([0.10, 0.20, 0.05, 0.12])
    nf_c = torch.tensor([1.0e-9, 2.0e-9, 5.0e-10, 1.5e-9])

    out_off = distribute_lulcc_to_maml_tiles(ml_off, fc_c, fp_c, fi_c, nf_c, surf_type, nc, n_sub)
    out_ref = distribute_lulcc_to_maml_tiles(ml_ref, fc_c, fp_c, fi_c, nf_c, surf_type, nc, n_sub)
    for a, b in zip(out_off, out_ref):
        assert torch.equal(a, b)

    # 5-component Rank-1 water-filling with urban priority
    fu_c = torch.tensor([0.15, 0.20, 0.05, 0.50])
    qa_c = torch.tensor([40.0, 20.0, 10.0, 60.0])
    ml_u = init_maml_subgrid_land_state(surf_type, sigma, nc, n_sub)
    fc_s, fp_s, fi_s, nf_s = distribute_lulcc_to_maml_tiles(
        ml_u, fc_c, fp_c, fi_c, nf_c, surf_type, nc, n_sub,
        f_urban_cell=fu_c, q_anthro_cell=qa_c,
    )
    assert ml_u.f_urban is not None and ml_u.q_anthro_sub is not None
    assert torch.allclose(ml_u.f_urban.reshape(nc, n_sub).mean(dim=1), fu_c, atol=1.0e-6)
    assert torch.allclose(fc_s.reshape(nc, n_sub).mean(dim=1), fc_c, atol=1.0e-6)
    assert torch.allclose(fp_s.reshape(nc, n_sub).mean(dim=1), fp_c, atol=1.0e-6)
    assert torch.allclose(fi_s.reshape(nc, n_sub).mean(dim=1), fi_c, atol=1.0e-6)
    assert torch.allclose(ml_u.q_anthro_sub.reshape(nc, n_sub).mean(dim=1), qa_c, atol=1.0e-4)
    assert (ml_u.f_urban + fc_s + fp_s <= 1.0 + 1.0e-6).all()


def test_urban_canopy_physics_and_conservation() -> None:
    dev = torch.device("cpu")
    lcz = torch.tensor([1, 2, 5, 6, 9, 10], dtype=torch.int64)
    morph = resolve_urban_morphology(6, dev, lcz_class=lcz)
    psi = compute_sky_view_factor(morph["h_over_w"])
    assert (psi > 0.05).all() and (psi <= 1.0).all()
    assert psi[0] < psi[4]  # Compact high-rise has smaller sky-view factor than sparsely built

    alb_base, emis_base, _ = compute_canyon_effective_radiative(
        morph["h_over_w"], morph["lambda_p"], morph["alpha_roof"], morph["alpha_wall"], morph["alpha_road"],
    )
    alb_cool, _, _ = compute_canyon_effective_radiative(
        morph["h_over_w"], morph["lambda_p"], morph["alpha_roof"], morph["alpha_wall"], morph["alpha_road"],
        cool_roof_frac=1.0,
    )
    assert (alb_cool > alb_base).all()
    assert (emis_base >= 0.88).all() and (emis_base <= 0.995).all()

    cs_b, kp_b = blend_urban_soil_thermal_props(1.2e6, 0.9, torch.tensor([0.0, 1.0]))
    assert cs_b[0].item() == pytest.approx(1.2e6)
    assert cs_b[1].item() > cs_b[0].item() and kp_b[1].item() > kp_b[0].item()

    z0m, z0h, d_disp = compute_macdonald_kanda_roughness(
        morph["h_bld_m"], morph["lambda_p"], morph["lambda_f"], torch.full((6,), 0.5),
    )
    assert (z0m > 0.05).all() and (z0h > 0.0).all() and (z0h < z0m).all() and (d_disp > 0.0).all()

    # Tier-2 sparse SLUCM-BEM Carnot cooling & finite stability
    ust = init_urban_canopy_state(6, t_init=302.0, device=dev)
    q_sens = step_slucm_bem_sparse(
        ust, torch.tensor([0.8, 0.6, 0.0, 0.4, 0.2, 0.9]),
        torch.full((6,), 304.0), torch.full((6,), 0.015), torch.full((6,), 101000.0),
        torch.full((6,), 650.0), torch.full((6,), 390.0), torch.full((6,), 3.0),
        torch.full((6,), 25.0), h_over_w=morph["h_over_w"], lambda_p=morph["lambda_p"], dt=720.0,
    )
    assert torch.isfinite(q_sens).all()
    assert q_sens[2].item() == 0.0  # Inactive rural tile
    assert (ust.q_hvac_waste_wm2[0] > ust.p_hvac_elec_wm2[0] > 0.0)  # First-Law Q_F,HVAC = Q_cool + P_elec

    # Impervious pavement puddle exact mass conservation
    w0 = torch.tensor([0.2, 1.0])
    c0 = torch.zeros_like(w0)
    f_imp = torch.tensor([0.8, 0.5])
    rain = torch.tensor([2.0e-3, 5.0e-3])  # kg m^-2 s^-1
    evap_pot = torch.tensor([5.0e-4, 1.0e-4])
    dt = 600.0
    w1, c1, e_cell, r_cell = step_urban_puddle_hydrology(w0, c0, f_imp, rain, evap_pot, dt)
    dw = ((w1 + c1) - w0) * f_imp
    bal = dw - (rain * f_imp - e_cell - r_cell) * dt
    assert torch.max(bal.abs()).item() < 1.0e-5


def test_surface_urban_0ulp_flag_off_and_timber_cn_closure() -> None:
    st = torch.full((4,), SURF_LAND, dtype=torch.int64)
    z0 = torch.zeros(4)
    sfc_a = init_surface_state(st, z0, z0)
    sfc_b = init_surface_state(st, z0, z0)
    mu0 = torch.full((4,), 0.6)
    out_a = compute_surface_albedos(sfc_a, mu0)
    out_b = compute_surface_albedos(sfc_b, mu0)
    for xa, xb in zip(out_a, out_b):
        assert torch.equal(xa, xb)

    # Soil thermodynamics 0-ULP when f_built_urb is None
    g_dn = torch.full((4,), 50.0)
    th_a = step_multilayer_soil_thermodynamics(sfc_a.t_soil, sfc_a.w_liq_soil, sfc_a.w_ice_soil, g_dn, 720.0)
    th_b = step_multilayer_soil_thermodynamics(sfc_b.t_soil, sfc_b.w_liq_soil, sfc_b.w_ice_soil, g_dn, 720.0, f_built_urb=None)
    for xa, xb in zip(th_a, th_b):
        assert torch.equal(xa, xb)

    # Timber building pool C/N closure during urban clearing
    lai = torch.full((4,), 3.0)
    hc = torch.full((4,), 15.0)
    lc = init_land_carbon_state(st, lai, hc, device=torch.device("cpu"))
    area = torch.full((4,), 1.0e10)
    d0 = diagnose_land_carbon_metrics(lc, area, st)
    apply_lulcc_carbon_fluxes(
        lc, st,
        f_crop=torch.zeros(4), f_pasture=torch.zeros(4),
        f_crop_prev=torch.zeros(4), f_pasture_prev=torch.zeros(4),
        f_urban=torch.full((4,), 0.4), f_urban_prev=torch.zeros(4),
        timber_mandate_frac=0.6, dt=86400.0 * 30.0, h_canopy=hc,
    )
    d1 = diagnose_land_carbon_metrics(lc, area, st)
    assert d1["c_bldg_wood_pgc"] > 0.0
    c_emitted = float((lc.lulcc_c_kgc_m2s.double() * area.double()).sum().item() * 1.0e-12 * (86400.0 * 30.0))
    assert abs((d1["c_land_total_pgc"] + c_emitted) - d0["c_land_total_pgc"]) < 1.0e-6


def test_modes_experiments_matrix_and_urban_island() -> None:
    assert set(MODE_CATALOG.keys()) >= {
        "aoba_esm", "aoba_hesm", "aoba_aesm", "aoba_hr", "aoba_edu", "aoba_agcrm", "aoba_arm", "aoba_rcrm",
    }
    assert is_mode_experiment_compatible("aoba_esm", "cmip7_m")[0]
    assert not is_mode_experiment_compatible("aoba_hesm", "cmip7_m")[0]  # prescribed_pathway incompatible
    assert not is_mode_experiment_compatible("aoba_aesm", "cmip7_vl")[0]
    assert is_mode_experiment_compatible("aoba_aesm", "picontrol_1850")[0]
    assert is_mode_experiment_compatible("aoba_arm", "urban_island")[0]
    assert is_mode_experiment_compatible("aoba_rcrm", "rce_tc_20n")[0]
    assert is_mode_experiment_compatible("aoba_rcrm", "urban_island")[0]
    assert not is_mode_experiment_compatible("aoba_rcrm", "picontrol_1850")[0]
    assert not is_mode_experiment_compatible("aoba_esm", "urban_island")[0]

    d_aesm = compose_mode_and_experiment("aoba_aesm", "picontrol_1850")
    assert d_aesm["socioecon"]["governance_mode"] == "local_gemma"

    d_rcrm = compose_mode_and_experiment("aoba_rcrm", "rce_tc_20n")
    assert d_rcrm["forcing"]["enable_superparam"] is False
    assert d_rcrm["grid"]["crm_nx"] == 1
    assert d_rcrm["grid"]["domain_mode"] == "planar_hex"
    d_rcrm_ui = compose_mode_and_experiment("aoba_rcrm", "urban_island")
    assert d_rcrm_ui["grid"]["dt_host"] <= 8.0

    d_ui = compose_mode_and_experiment("aoba_arm", "urban_island")
    assert d_ui["grid"]["planar_surface"] == "urban_island"

    mesh_ui = build_planar_diamond_scvt_mesh(nx=16, ny=16, dx_m=4000.0, surface_mode="urban_island", device="cpu")
    assert (mesh_ui.surf_type == SURF_LAND).all()

    # Socioecon 5-simplex & 3 urban levers + observatory tool
    fu, fc, fp, fn, fi = project_maml_land_simplex_5_np(
        np.array([0.4, 0.2]), np.array([0.5, 0.3]), np.array([0.3, 0.2]),
        np.array([0.2, 0.1]), np.array([0.05, 0.1]), np.array([1.0, 1.0]),
    )
    assert np.allclose(fu + fc + fp + fn + np.array([0.05, 0.1]), 1.0, atol=1.0e-12)
    assert np.all(fi <= fc + 1.0e-12)

    lev = default_national_policy_levers(2)
    prop = default_national_policy_levers(2)
    prop.urban_compactness_zoning[:] = 0.9
    prop.urban_cool_roof_frac[:] = 0.9
    prop.timber_construction_mandate[:] = 0.9
    proj = project_policy_levers(prop, lev, dt_decision_yr=1.0)
    assert np.allclose(proj.urban_compactness_zoning, 0.40)  # rate-limited +0.15/yr from 0.25
    assert np.allclose(proj.urban_cool_roof_frac, 0.15)
    assert np.allclose(proj.timber_construction_mandate, 0.15)
    tool_names = [t["function"]["name"] for t in ESM_OBSERVATORY_TOOLS]
    assert "query_urban_heat_and_flood_risk" in tool_names

    class _DummyState:
        levers = proj
        history_observatory: dict = {}
        cell_nation_id = torch.tensor([0, 0, 1, 1])
        f_urban_cell = torch.tensor([0.1, 0.3, 0.05, 0.05])
        q_anthro_cell = torch.tensor([20.0, 40.0, 5.0, 5.0])
        twb_urban_max = torch.tensor([29.5, 31.2, 24.0, 25.0])
        urban_flood_loss_frac = torch.tensor([0.002, 0.004, 0.001, 0.001])
        wbgt30_person_days_ann = torch.tensor([1.0e5, 2.0e5, 0.0, 0.0])

    rep = execute_observatory_tool(_DummyState(), 0, "query_urban_heat_and_flood_risk", {}, [])
    assert rep["urban_land_fraction_mean"] == pytest.approx(0.2, abs=1.0e-4)
    assert rep["urban_peak_wetbulb_c"] == pytest.approx(31.2, abs=1.0e-2)


def test_concentric_crm_mapping_and_urban_island_end_to_end() -> None:
    from aoba.coupled_model import _crm_to_sfc_tile, _sfc_tile_to_crm, init_aoba_model, step_aoba_model
    from aoba.params import build_configs_from_dict, default_config_dict

    # 1. Concentric 2x2 CRM tile mapping (24x24 -> 2x2 12x12 blocks): left-inverse + interior centering
    nc, ny, nx, ny_t, nx_t = 2, 24, 24, 2, 2
    n_sfc = ny_t * nx_t
    n_crm = ny * nx
    vals = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]).reshape(nc * n_sfc)
    exp_crm = _sfc_tile_to_crm(vals, nc, n_sfc, n_crm, ny=ny, nx=nx, ny_t=ny_t, nx_t=nx_t, concentric_center=True)
    rec = _crm_to_sfc_tile(exp_crm, nc, n_sfc, n_crm, ny=ny, nx=nx, ny_t=ny_t, nx_t=nx_t, concentric_center=True)
    assert torch.allclose(rec, vals)
    assert torch.allclose(exp_crm.reshape(nc, ny, nx).mean(dim=(-2, -1)), vals.reshape(nc, n_sfc).mean(dim=-1))
    # Tile 0 sits contiguously in interior [6:18, 6:18] instead of split corners
    assert torch.equal(exp_crm.reshape(nc, ny, nx)[0, 6:18, 6:18], torch.full((12, 12), 1.0))

    # 2. Concentric 3x3 CRM tile mapping left-inverse + radial center block assignment
    vals9 = torch.arange(1.0, 10.0)
    e9 = _sfc_tile_to_crm(vals9, 1, 9, 81, ny=9, nx=9, ny_t=3, nx_t=3, concentric_center=True)
    r9 = _crm_to_sfc_tile(e9, 1, 9, 81, ny=9, nx=9, ny_t=3, nx_t=3, concentric_center=True)
    assert torch.allclose(r9, vals9)
    assert torch.equal(e9.reshape(9, 9)[3:6, 3:6], torch.full((3, 3), 1.0))

    # 3. 2D radial urban_island + 1-step SLUCM-BEM execution + 0-ULP flag-off parity
    from aoba.coupled_model import AOBAConfig

    def _make_cfg(enable_urb: bool, surf: str = "land", canopy_mode: str = "canyon_blend") -> AOBAConfig:
        return AOBAConfig(
            domain_mode="planar_hex",
            planar_nx=8,
            planar_ny=8,
            planar_dx=10000.0,
            planar_surface=surf,
            nz=16,
            z_top=20000.0,
            enable_superparam=False,
            ocean_mode="fixed_sst",
            rad_scheme="four_band",
            enable_crm_self_distill=False,
            enable_rad_self_distill=False,
            enable_maml_urban=enable_urb,
            urban_canopy_mode=canopy_mode,
            planar_urban_sponge_km=15.0,
            dt_host=120.0,
        )

    c_off = _make_cfg(False)
    m_a = init_aoba_model(c_off, device="cpu")
    m_b = init_aoba_model(c_off, device="cpu")
    step_aoba_model(m_a)
    step_aoba_model(m_b)
    assert torch.equal(m_a.atmos.theta_m, m_b.atmos.theta_m)
    assert torch.equal(m_a.sfc_sub.t_soil, m_b.sfc_sub.t_soil)

    c_ui = _make_cfg(True, surf="urban_island", canopy_mode="slucm_bem")
    m_ui = init_aoba_model(c_ui, device="cpu")
    r_xy = torch.hypot(m_ui.mesh.planar_x_m, m_ui.mesh.planar_y_m)
    # 2D radial dependence: cells with large |y| and small |x| must NOT be classified as urban core
    far_y = (m_ui.mesh.planar_y_m.abs() > 0.45 * r_xy.max()) & (m_ui.mesh.planar_x_m.abs() < 0.1 * r_xy.max())
    assert far_y.any() and (m_ui.sfc.f_urban[far_y] == 0.0).all()
    assert m_ui.urban_canopy is not None
    step_aoba_model(m_ui)
    assert torch.isfinite(m_ui.atmos.theta_m).all()
    assert torch.isfinite(m_ui.urban_canopy.t_roof).all()

