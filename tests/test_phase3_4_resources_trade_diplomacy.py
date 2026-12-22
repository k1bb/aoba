"""Phase III & IV tests: fisheries/EEZ, livestock, GW/dams/transboundary water, 4-sector trade/minerals, governance, and full coupled readiness/parity."""

from __future__ import annotations

import math
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import numpy as np
import pytest
import torch

from aoba.coupled_model import init_aoba_model, step_aoba_model
from aoba.io_zarr import export_aoba_snapshot_xarray, load_zarr, save_zarr
from aoba.llm_governance import ESM_OBSERVATORY_TOOLS, execute_observatory_tool
from aoba.marine_fish import build_map_free_eez_map, init_marine_fish_state, step_marine_fish_and_fisheries
from aoba.scvt_mesh import build_scvt_mesh
from aoba.params import AOBAConfig
from aoba.river_routing import (
    RiverRoutingState,
    classify_transboundary_water_scarcity,
    ensure_deep_groundwater_dams_state,
    step_deep_groundwater_and_dams,
)
from aoba.socioecon import (
    N_MINERALS,
    N_TRADE_SECTORS,
    POLICY_CLIPS,
    clone_policy_levers,
    init_socioecon_state,
    project_policy_levers,
    solve_gravity_trade_4sector,
    step_critical_minerals,
    step_hesm_livestock,
    step_socioecon_annual,
)


def _make_mini_socioecon(n_nations_target: int | None = None):
    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=2, use_earth2014=False, device=torch.device("cpu"))
    lat_deg = torch.rad2deg(mesh.lat_cell)
    lon_deg = torch.rad2deg(mesh.lon_cell)
    land_a = (lat_deg > -20.0) & (lat_deg < 55.0) & (lon_deg > -20.0) & (lon_deg < 110.0)
    land_b = (lat_deg > -40.0) & (lat_deg < 55.0) & (lon_deg > -120.0) & (lon_deg < -45.0)
    is_land = land_a | land_b
    mesh.surf_type = torch.where(is_land, torch.ones_like(mesh.surf_type), torch.zeros_like(mesh.surf_type))
    mesh.ocean_frac = torch.where(is_land, torch.zeros_like(mesh.ocean_frac), torch.ones_like(mesh.ocean_frac))
    mesh.z_topo = torch.where(is_land, 300.0 + 400.0 * torch.abs(torch.sin(mesh.lon_cell * 2.0)), torch.zeros_like(mesh.z_topo))
    mesh.sigma_topo = torch.where(is_land, torch.full_like(mesh.sigma_topo, 120.0), torch.zeros_like(mesh.sigma_topo))
    cfg = AOBAConfig(
        glevel=2,
        nz=8,
        enable_socioecon=True,
        socioecon_n_nations=4,
        enable_hesm_fisheries=True,
        enable_hesm_livestock=True,
        enable_bilateral_trade_minerals=True,
        enable_deep_groundwater_dams=True,
        use_earth2014=False,
        use_soil_texture=False,
    )
    st = init_socioecon_state(mesh, cfg, device=torch.device("cpu"), dtype=torch.float64)
    if n_nations_target is not None:
        assert st.n_nations >= n_nations_target
    return mesh, cfg, st


def test_theme_a_econ_map_free_eez_dateline_and_high_seas_moratorium() -> None:
    """200 nm EEZ assignment wraps cleanly across the dateline and High Seas moratorium zeroes High Seas catch."""
    # Land cell just west of dateline (+179.5 deg); ocean cells just east (-179.5 deg) and far away (0 deg)
    land_lat = torch.tensor([0.0], dtype=torch.float32)
    land_lon = torch.tensor([math.radians(179.5)], dtype=torch.float32)
    land_nat = torch.tensor([7], dtype=torch.int64)

    ocn_lat = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    ocn_lon = torch.tensor([math.radians(-179.5), math.radians(-165.0), math.radians(0.0)], dtype=torch.float32)
    ocn_wet = torch.ones(3, dtype=torch.float32)

    eez = build_map_free_eez_map(ocn_lat, ocn_lon, ocn_wet, land_lat, land_lon, land_nat, eez_radius_km=370.4)
    assert int(eez[0].item()) == 7, "Dateline-adjacent ocean cell should belong to nation 7 EEZ."
    assert int(eez[1].item()) == -1 and int(eez[2].item()) == -1

    # High Seas moratorium sets High Seas catch strictly to 0.0 while keeping EEZ active
    n_o = 2
    eez_2 = torch.tensor([0, -1], dtype=torch.int64)
    st_open = init_marine_fish_state(n_o, torch.ones(n_o, dtype=torch.bool), dtype=torch.float64, eez_nation_id=eez_2)
    st_ban = init_marine_fish_state(n_o, torch.ones(n_o, dtype=torch.bool), dtype=torch.float64, eez_nation_id=eez_2)
    kwargs = dict(
        wet_sfc=torch.ones(n_o, dtype=torch.bool),
        t_pel_k=torch.full((n_o,), 286.15, dtype=torch.float64),
        t_bot_k=torch.full((n_o,), 278.15, dtype=torch.float64),
        o2_pel_mmol_m3=torch.full((n_o,), 220.0, dtype=torch.float64),
        o2_bot_mmol_m3=torch.full((n_o,), 180.0, dtype=torch.float64),
        sal_pel_psu=torch.full((n_o,), 35.0, dtype=torch.float64),
        sal_bot_psu=torch.full((n_o,), 35.0, dtype=torch.float64),
        npp_int_molc_m2s=torch.full((n_o,), 2.0e-6, dtype=torch.float64),
        det_rain_c_mol_m2s=torch.full((n_o,), 3.0e-7, dtype=torch.float64),
        det_rain_n_mol_m2s=torch.full((n_o,), 5.0e-8, dtype=torch.float64),
        fe_sfc_nm=torch.full((n_o,), 1.0, dtype=torch.float64),
        depth_m=torch.full((n_o,), 1000.0, dtype=torch.float64),
        dt=86400.0 * 10.0,
        enable_fisheries=True,
        cell_area_m2=torch.full((n_o,), 1.0e10, dtype=torch.float64),
        n_nations=1,
    )
    out_open = step_marine_fish_and_fisheries(st_open, high_seas_moratorium_active=False, **kwargs)
    out_ban = step_marine_fish_and_fisheries(st_ban, high_seas_moratorium_active=True, **kwargs)
    assert float(out_open["harvest_c_kgc_m2s"][1].item()) > 0.0
    assert float(out_ban["harvest_c_kgc_m2s"][1].item()) == 0.0
    assert float(out_ban["harvest_c_kgc_m2s"][0].item()) > 0.0


def test_theme_b_live_dmi_cn_balance_and_methane_abatement() -> None:
    """Livestock closes DMI C & N balances (< 1e-12) and methane abatement lowers CH4 emissions."""
    mesh, _, st = _make_mini_socioecon(n_nations_target=1)
    k = st.n_nations
    crop_y = np.full((k,), 120.0, dtype=np.float64)
    f_past = np.full((mesh.n_cells,), 0.35, dtype=np.float64)
    area = mesh.area_cell.detach().cpu().numpy().astype(np.float64)

    res0 = step_hesm_livestock(
        st, crop_yield_k=crop_y, f_pasture_cell=f_past, area_cell=area, abate_rate_k=np.zeros(k)
    )
    res1 = step_hesm_livestock(
        st, crop_yield_k=crop_y, f_pasture_cell=f_past, area_cell=area, abate_rate_k=np.full(k, 0.5)
    )
    assert res0["dmi_c_balance_err"] < 1.0e-12
    assert res0["dmi_n_balance_err"] < 1.0e-12
    assert res1["dmi_c_balance_err"] < 1.0e-12
    assert res1["ch4_tgyr"] < res0["ch4_tgyr"]


def _make_chain_river(nc: int = 4) -> RiverRoutingState:
    z = torch.zeros(nc, dtype=torch.float64)
    return RiverRoutingState(
        downstream_idx=torch.tensor([1, 2, 3, 3], dtype=torch.int64),
        reach_len_m=torch.full((nc,), 1.0e5, dtype=torch.float64),
        channel_slope=torch.full((nc,), 1.0e-3, dtype=torch.float64),
        flow_vel_ms=torch.full((nc,), 1.0, dtype=torch.float64),
        drain_area_m2=torch.full((nc,), 1.0e10, dtype=torch.float64),
        is_land_river=torch.tensor([True, True, True, False], dtype=torch.bool),
        storage_kg=torch.tensor([5.0e11, 5.0e11, 5.0e11, 0.0], dtype=torch.float64),
        storage_comp=z.clone(),
        discharge_m3s=torch.tensor([500.0, 500.0, 500.0, 0.0], dtype=torch.float64),
        mouth_flux_kgm2s=z.clone(),
    )


def test_theme_c_gw_dams_h2o_conservation_baseflow_collapse_and_rules() -> None:
    """Deep GW/dams conserve H2O (< 1e-12), collapse baseflow below critical threshold, raise pumping cost, and throttle cross-border release."""
    nc = 4
    area = torch.full((nc,), 1.0e10, dtype=torch.float64)
    riv = _make_chain_river(nc)
    # Purpose: cell 0 = irrigation (1), cell 1 = hydro (2)
    res_cap = torch.tensor([1.0e13, 1.0e13, 0.0, 0.0], dtype=torch.float64)
    res_purp = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
    ensure_deep_groundwater_dams_state(riv, area, res_cap_kg=res_cap, res_purpose=res_purp)
    riv.res_storage_kg = torch.tensor([7.0e12, 7.0e12, 0.0, 0.0], dtype=torch.float64)
    # Force cell 2 below critical baseflow threshold
    riv.w_gw_ren[2] = 0.5 * riv.w_crit_stream[2]

    def _tot_h2o() -> torch.Tensor:
        return (
            (riv.storage_kg + riv.storage_comp)
            + (riv.w_gw_ren + riv.w_gw_ren_comp)
            + (riv.w_gw_nonren + riv.w_gw_nonren_comp)
            + (riv.res_storage_kg + riv.res_storage_comp)
        )

    h0 = _tot_h2o().clone()
    dt = 86400.0
    out = step_deep_groundwater_and_dams(
        riv,
        area,
        dt,
        recharge_kgm2s=torch.full((nc,), 1.0e-6, dtype=torch.float64),
        irrig_demand_kg_s=torch.tensor([5.0e6, 0.0, 1.0e6, 0.0], dtype=torch.float64),
        nation_id=torch.tensor([0, 0, 1, -1], dtype=torch.int64),
        transboundary_release_share=0.5,
        day_of_year=196,
    )
    h_in = torch.full((nc,), 1.0e-6, dtype=torch.float64) * area * dt * riv.is_land_river.to(torch.float64)
    h_et = out["consumptive_et_kg_s"] * dt
    rel_err = ((_tot_h2o() - h0 - (h_in - h_et)).abs() / h0.clamp(min=1.0)).max().item()
    assert rel_err < 1.0e-12
    assert bool(out["gw_env_flow_violated"][2].item()) is True
    assert float(out["baseflow_m3s"][2].item()) == 0.0
    assert float(out["pumping_cost_mult"][2].item()) > 1.0

    # Hanasaki irrigation vs hydro release and cross-border throttling check
    riv_full = _make_chain_river(nc)
    riv_throt = _make_chain_river(nc)
    for rv in (riv_full, riv_throt):
        ensure_deep_groundwater_dams_state(rv, area, res_cap_kg=res_cap, res_purpose=res_purp)
        rv.res_storage_kg = torch.tensor([7.0e12, 7.0e12, 0.0, 0.0], dtype=torch.float64)
    nid = torch.tensor([0, 0, 1, -1], dtype=torch.int64)
    out_f = step_deep_groundwater_and_dams(
        riv_full, area, dt, nation_id=nid, transboundary_release_share=1.0,
        irrig_demand_kg_s=torch.tensor([1.0e6, 0.0, 0.0, 0.0], dtype=torch.float64), day_of_year=196,
    )
    out_t = step_deep_groundwater_and_dams(
        riv_throt, area, dt, nation_id=nid, transboundary_release_share=0.25,
        irrig_demand_kg_s=torch.tensor([1.0e6, 0.0, 0.0, 0.0], dtype=torch.float64), day_of_year=196,
    )
    # Cross-border cell 1 (nation 0 -> nation 1) is throttled
    assert float(out_t["dam_release_m3s"][1].item()) < float(out_f["dam_release_m3s"][1].item())
    # Irrigation dam (cell 0) differs from hydro dam (cell 1) release under seasonal demand
    assert float(out_f["dam_release_m3s"][0].item()) != float(out_f["dam_release_m3s"][1].item())


def test_theme_c_munia_transboundary_scarcity_typology() -> None:
    """classify_transboundary_water_scarcity distinguishes NNN, SNN, SNS, and SSS regimes."""
    riv = _make_chain_river(nc=5)
    riv.downstream_idx = torch.tensor([1, 4, 3, 4, 4], dtype=torch.int64)
    riv.is_land_river = torch.tensor([True, True, True, True, False], dtype=torch.bool)
    nid = torch.tensor([0, 1, 2, 3, -1], dtype=torch.int64)

    # Pair A (0->1): upstream withdraws 80/100 -> local avail=120, rem avail=40; demand=25 -> s_loc=0.208 (<0.4), s_tot=0.625 (>=0.4) => SNN
    # Pair B (2->3): upstream withdraws 20/100 -> local avail=120, rem avail=100; demand=60 -> s_loc=0.5 (>=0.4), s_tot=0.6 (<0.8), dep=0.167 => SNS
    out = classify_transboundary_water_scarcity(
        riv,
        nid,
        local_demand_m3s=torch.tensor([80.0, 25.0, 20.0, 60.0, 0.0], dtype=torch.float64),
        local_runoff_m3s=torch.tensor([100.0, 20.0, 100.0, 20.0, 0.0], dtype=torch.float64),
    )
    assert out["nation_summary"][1]["regime"] == "SNN"
    assert out["nation_summary"][3]["regime"] == "SNS"

    # SSS: local_avail=120, rem_avail=25; demand=55 -> s_loc=0.458 (>=0.4), s_tot=2.20 (>=0.8) => SSS
    out_sss = classify_transboundary_water_scarcity(
        riv,
        nid,
        local_demand_m3s=torch.tensor([95.0, 55.0, 0.0, 1.0, 0.0], dtype=torch.float64),
        local_runoff_m3s=torch.tensor([100.0, 20.0, 100.0, 20.0, 0.0], dtype=torch.float64),
    )
    assert out_sss["nation_summary"][1]["regime"] == "SSS"
    assert out_sss["nation_summary"][2]["regime"] == "NNN"


def test_theme_d_gravity_trade_4sector_and_food_export_ban() -> None:
    """4-sector gravity trade satisfies sum_i pi_ni == 1 and food export ban raises importer food price index."""
    k = 3
    tech = np.array([[2.0, 0.5, 1.0], [1.0, 2.5, 0.8], [1.5, 1.2, 2.0], [0.8, 1.0, 2.5]], dtype=np.float64)
    cost = np.ones((N_TRADE_SECTORS, k), dtype=np.float64)
    dist = np.array([[0.0, 3000.0, 5000.0], [3000.0, 0.0, 4000.0], [5000.0, 4000.0, 0.0]], dtype=np.float64)
    tar_free = np.zeros((N_TRADE_SECTORS, k, k), dtype=np.float64)
    tar_ban = tar_free.copy()
    tar_ban[0, 1, 0] = 2.0  # Nation 0 restricts food exports to importer 1

    pi_free, p_free = solve_gravity_trade_4sector(tech, cost, dist, tar_free)
    pi_ban, p_ban = solve_gravity_trade_4sector(tech, cost, dist, tar_ban)

    assert pi_free.shape == (N_TRADE_SECTORS, k, k)
    assert float(np.max(np.abs(np.sum(pi_free, axis=2) - 1.0))) < 1.0e-12
    assert float(np.max(np.abs(np.sum(pi_ban, axis=2) - 1.0))) < 1.0e-12
    assert float(p_ban[0, 1]) > float(p_free[0, 1])


def test_theme_d_critical_minerals_mass_conservation_and_scarcity_premium() -> None:
    """5-mineral stock/reserve/waste loop conserves mass (< 1e-12) and raises scarcity cost premium under rapid buildout."""
    _, _, st = _make_mini_socioecon(n_nations_target=1)
    k = st.n_nations
    cap = np.full((k, 6), 5.0, dtype=np.float64)
    dcap_lo = np.zeros((k, 6), dtype=np.float64)
    dcap_hi = np.full((k, 6), 50.0, dtype=np.float64)

    res_lo = step_critical_minerals(st, dcap_lo, cap, dt_yr=1.0)
    res_hi = step_critical_minerals(st, dcap_hi, cap, dt_yr=2.0)

    assert res_lo["extracted_mt"].shape == (N_MINERALS,)
    assert res_lo["mineral_mass_rel_err"] < 1.0e-12
    assert res_hi["mineral_mass_rel_err"] < 1.0e-12
    assert float(np.mean(res_hi["scarcity_mult_k"])) > float(np.mean(res_lo["scarcity_mult_k"]))


def test_phase4_pi_u_clips_new_levers_and_all_5_new_observatory_tools() -> None:
    """Pi_U enforces bounds/step limits on all 8 new levers and all 5 new observatory tools execute cleanly."""
    _, _, st = _make_mini_socioecon(n_nations_target=1)
    new_levers = (
        "fishery_msy_reg_strength",
        "fishery_subsidy_rate",
        "high_seas_moratorium_vote",
        "livestock_methane_abate_rate",
        "groundwater_extract_cap",
        "transboundary_water_release_share",
        "food_export_ban_rate",
        "mineral_recycling_invest_rate",
    )
    prev = clone_policy_levers(st.levers)
    adv = clone_policy_levers(st.levers)
    for idx, attr in enumerate(new_levers):
        arr = getattr(adv, attr)
        arr[:] = [float("nan"), float("inf"), -1.0e6, 1.0e6][idx % 4]

    proj = project_policy_levers(adv, prev, dt_decision_yr=1.0)
    for attr in new_levers:
        lo, hi, du = POLICY_CLIPS[attr]
        val = np.asarray(getattr(proj, attr), dtype=np.float64)
        pval = np.asarray(getattr(prev, attr), dtype=np.float64)
        assert np.all(np.isfinite(val))
        assert np.all((val >= lo) & (val <= hi))
        assert np.all(np.abs(val - pval) <= du + 1.0e-12)

    new_tools = (
        "inspect_fisheries_and_marine_stocks",
        "inspect_livestock_and_feed_balance",
        "inspect_groundwater_and_transboundary_rivers",
        "inspect_bilateral_trade_and_supply_chains",
        "inspect_critical_minerals_and_recycling",
    )
    reg_names = {t["function"]["name"] for t in ESM_OBSERVATORY_TOOLS}
    for tname in new_tools:
        assert tname in reg_names
        out = execute_observatory_tool(st, 0, tname, {}, [])
        assert isinstance(out, dict) and "error" not in out


def test_standard_esm_readiness_all_8_flags_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standard-ESM readiness: enable all 8 physical/ecological flags, step 2x, export Zarr v3, and restart round-trip."""
    from run_aoba import _load_restart_into_model, _save_restart_atomic

    monkeypatch.setenv("AOBA_OUTPUT_DIR", str(tmp_path / "out_ready"))
    cfg = AOBAConfig(
        glevel=0,
        nz=8,
        crm_nx=2,
        crm_ny=1,
        crm_sfc_tiles=0,
        ocean_mode="ogcm_3d",
        ocean_glevel=0,
        ocean_nz=8,
        enable_ocean_bgc=True,
        enable_land_carbon=True,
        enable_river_routing=True,
        enable_dynamic_icesheet=True,
        enable_natural_aerosols=True,
        enable_superparam=False,
        rad_scheme="four_band",
        use_earth2014=False,
        use_soil_texture=False,
        enable_marine_microbial_loop=True,
        enable_explicit_soil_microbes=True,
        enable_land_phosphorus=True,
        enable_marine_fish=True,
        enable_terrestrial_fauna=True,
        enable_pico_icebergs=True,
        enable_mam4_aerosols=True,
        enable_deep_groundwater_dams=True,
    )
    model = init_aoba_model(cfg, device="cpu")
    for _ in range(2):
        step_aoba_model(model, compute_diagnostics=True)

    assert torch.isfinite(model.atmos.theta_m).all()
    assert model.ogcm is not None and torch.isfinite(model.ogcm.temp).all()
    assert model.ogcm.bgc is not None and model.ogcm.bgc.doc_sl is not None and torch.isfinite(model.ogcm.bgc.doc_sl).all()
    assert model.land_carbon is not None and model.land_carbon.c_som_p is not None and model.land_carbon.p_sol is not None
    assert model.marine_fish is not None and torch.isfinite(model.marine_fish.fish_spec).all()
    assert model.terrestrial_fauna is not None and torch.isfinite(model.terrestrial_fauna.fauna_mass).all()
    assert model.icebergs is not None and torch.isfinite(model.icebergs.berg_mass_10).all()
    assert model.aerosols is not None and model.aerosols.mam4_q_spec is not None and torch.isfinite(model.aerosols.mam4_q_spec).all()
    assert model.river is not None and model.river.w_gw_ren is not None and torch.isfinite(model.river.w_gw_ren).all()

    ds = export_aoba_snapshot_xarray(model, include_2d=True, include_3d=False, include_subgrid_2d=False)
    for var in (
        "ocn_doc_sl_sfc",
        "soil_c_som_p",
        "soil_p_sol",
        "fish_biomass_gm2",
        "fauna_mass_tot_kgc_m2",
        "berg_mass_tot_kgm2",
        "mam4_aged_frac_sfc",
        "w_gw_ren_kg",
    ):
        assert var in ds.data_vars, f"Missing Zarr diagnostic variable: {var}"

    zarr_path = save_zarr(ds, tmp_path / "snap.zarr", overwrite=True)
    ds_back = load_zarr(zarr_path)
    assert "fish_biomass_gm2" in ds_back.data_vars

    ckpt = tmp_path / "restart_all8.pt"
    _save_restart_atomic(model, ckpt)
    model2 = init_aoba_model(cfg, device="cpu")
    _load_restart_into_model(model2, ckpt, torch.device("cpu"))
    assert model2.step_count == 2
    assert model2.marine_fish is not None and torch.allclose(model2.marine_fish.fish_spec, model.marine_fish.fish_spec)
    assert model2.terrestrial_fauna is not None and torch.allclose(model2.terrestrial_fauna.fauna_mass, model.terrestrial_fauna.fauna_mass)
    assert model2.icebergs is not None and torch.allclose(model2.icebergs.berg_mass_10, model.icebergs.berg_mass_10)


def test_all_12_flags_off_coupled_parity() -> None:
    """With all 12 roadmap flags False, coupled stepping allocates no optional states and matches a fresh run identically."""
    base_kwargs = dict(
        glevel=0,
        nz=8,
        crm_nx=2,
        crm_ny=1,
        crm_sfc_tiles=0,
        ocean_mode="ogcm_3d",
        ocean_glevel=0,
        ocean_nz=8,
        enable_ocean_bgc=True,
        enable_land_carbon=True,
        enable_river_routing=True,
        enable_dynamic_icesheet=True,
        enable_natural_aerosols=True,
        enable_superparam=False,
        rad_scheme="four_band",
        use_earth2014=False,
        use_soil_texture=False,
        enable_marine_microbial_loop=False,
        marine_microbe_quasi_steady=False,
        enable_explicit_soil_microbes=False,
        enable_land_phosphorus=False,
        enable_marine_fish=False,
        enable_terrestrial_fauna=False,
        enable_pico_icebergs=False,
        enable_mam4_aerosols=False,
        enable_deep_groundwater_dams=False,
        enable_hesm_fisheries=False,
        enable_hesm_livestock=False,
        enable_bilateral_trade_minerals=False,
    )
    m1 = init_aoba_model(AOBAConfig(**base_kwargs), device="cpu")
    m2 = init_aoba_model(AOBAConfig(**base_kwargs), device="cpu")
    step_aoba_model(m1, compute_diagnostics=True)
    step_aoba_model(m2, compute_diagnostics=True)

    assert m1.marine_fish is None
    assert m1.terrestrial_fauna is None
    assert m1.icebergs is None
    assert m1.ogcm is not None and m1.ogcm.bgc is not None and m1.ogcm.bgc.doc_sl is None
    assert m1.land_carbon is not None and m1.land_carbon.c_mic_r is None and m1.land_carbon.p_sol is None
    assert m1.aerosols is not None and m1.aerosols.mam4_q_spec is None
    assert m1.river is not None and m1.river.w_gw_ren is None

    assert torch.equal(m1.atmos.theta_m, m2.atmos.theta_m)
    assert torch.equal(m1.ogcm.temp, m2.ogcm.temp)
    assert torch.equal(m1.ogcm.bgc.no3, m2.ogcm.bgc.no3)
    assert torch.equal(m1.land_carbon.c_leaf, m2.land_carbon.c_leaf)
