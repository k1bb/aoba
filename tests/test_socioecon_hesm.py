#!/usr/bin/env python3
"""Unit and coupled tests for AOBA Endogenous Socioeconomics & Local-Gemma Governance (HESM)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import xarray as xr

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model  # noqa: E402
from aoba.io_zarr import export_aoba_snapshot_xarray, save_zarr  # noqa: E402
from aoba.llm_governance import (  # noqa: E402
    COP_JSON_SCHEMA,
    LocalGemmaBackend,
    build_cop_round1_prompt,
    build_cop_round2_prompt,
    build_domestic_prompt,
    evaluate_governance_cycle,
    make_governance_callback,
    update_myopic_voter_approval,
)
from aoba.scvt_mesh import build_scvt_mesh  # noqa: E402
from aoba.socioecon import (  # noqa: E402
    MAX_DELTAX_BUDGET_SHARE,
    MAX_DELTAX_ENERGY_SHARE,
    POLICY_CLIPS,
    accumulate_socioecon_step,
    build_hesm_telemetry_dict,
    clone_policy_levers,
    compute_bargaining_power_np,
    default_national_policy_levers,
    init_socioecon_state,
    partition_scvt_nations,
    project_maml_land_simplex_np,
    project_policy_levers,
    step_socioecon_annual,
)
from aoba.surface import SURF_LAND  # noqa: E402


def _make_mixed_mesh(glevel: int = 2, device: str = "cpu"):
    mesh = build_scvt_mesh(glevel=glevel, n_lloyd_iter=2, use_earth2014=False, device=device)
    lat_deg = torch.rad2deg(mesh.lat_cell)
    lon_deg = torch.rad2deg(mesh.lon_cell)
    # Create two synthetic continents + oceans purely from coordinates for unit testing
    land_a = (lat_deg > -20.0) & (lat_deg < 55.0) & (lon_deg > -20.0) & (lon_deg < 110.0)
    land_b = (lat_deg > -40.0) & (lat_deg < 55.0) & (lon_deg > -120.0) & (lon_deg < -45.0)
    is_land = land_a | land_b
    mesh.surf_type = torch.where(is_land, torch.ones_like(mesh.surf_type), torch.zeros_like(mesh.surf_type))
    mesh.ocean_frac = torch.where(is_land, torch.zeros_like(mesh.ocean_frac), torch.ones_like(mesh.ocean_frac))
    mesh.z_topo = torch.where(is_land, 300.0 + 400.0 * torch.abs(torch.sin(mesh.lon_cell * 2.0)), torch.zeros_like(mesh.z_topo))
    mesh.sigma_topo = torch.where(is_land, torch.full_like(mesh.sigma_topo, 120.0), torch.zeros_like(mesh.sigma_topo))
    return mesh


def test_hesm_conservation_partition_and_reserves_cpu_mps() -> None:
    """Verify exact C/N, gravity migration zero-sum, land simplex (+lakes), W_b=1, & reserve conservation."""
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")

    for dev in devs:
        mesh = _make_mixed_mesh(glevel=2, device=dev)
        nc = int(mesh.n_cells)
        for k_req in (1, 5, 12, 32):
            nid, k_got, _, d_mat = partition_scvt_nations(mesh, k_req)
            nid_np = nid.detach().cpu().numpy()
            land_mask = (mesh.surf_type.detach().cpu().numpy() == SURF_LAND)
            n_land = int(np.sum(land_mask))
            assert k_got == min(k_req, n_land)
            assert np.all(nid_np[~land_mask] == -1)
            assert np.all((nid_np[land_mask] >= 0) & (nid_np[land_mask] < k_got))
            assert len(np.unique(nid_np[land_mask])) == k_got
            assert d_mat.shape == (k_got, k_got) and np.allclose(d_mat, d_mat.T)

        cfg = AOBAConfig(
            enable_socioecon=True,
            socioecon_n_nations=8,
            socioecon_init_mode="historical_1850",
            governance_mode="heuristic",
            gemma_seed=42,
        )
        lake_f = torch.where(
            mesh.surf_type == SURF_LAND,
            torch.full((nc,), 0.12, device=dev, dtype=torch.float32),
            torch.zeros((nc,), device=dev, dtype=torch.float32),
        )
        state = init_socioecon_state(mesh, cfg, f_lake_cell=lake_f, device=torch.device(dev))
        assert state.n_nations == 8
        assert abs(float(np.sum(state.bargaining_power_w)) - 1.0) < 1.0e-14

        gov_cb = make_governance_callback(cfg)
        for yr in range(6):
            # Feed realistic climate accumulators cleanly
            t_k = torch.full((nc,), 289.0 + 0.2 * yr, device=dev, dtype=torch.float32)
            p_pa = torch.full((nc,), 101000.0, device=dev, dtype=torch.float32)
            qv = torch.full((nc,), 0.011, device=dev, dtype=torch.float32)
            pr = torch.full((nc,), 3.0e-5, device=dev, dtype=torch.float32)
            for _ in range(3):
                accumulate_socioecon_step(
                    state,
                    t_air_k=t_k,
                    pres_sfc_pa=p_pa,
                    qv_sfc=qv,
                    precip_rate_kgm2s=pr,
                    dt=86400.0,
                    gpp_cell_umol=torch.full((nc,), 3.5, device=dev, dtype=torch.float32),
                )
            diag = step_socioecon_annual(state, mesh, cfg, dt_yr=1.0, f_lake_cell=lake_f, governance_callback=gov_cb)
            # 1. Gravity migration exact zero-sum
            assert abs(diag["mig_sum_err"]) / max(diag["global_pop"], 1.0) < 1.0e-12
            # 2. Bargaining power sum == 1 to machine precision
            assert abs(float(np.sum(state.bargaining_power_w)) - 1.0) < 1.0e-14
            # 3. Non-negative population, GDP, capital, reserves
            pop_np = state.population.detach().cpu().to(torch.float64).numpy()
            assert np.all(pop_np >= 0.0) and np.all(np.isfinite(pop_np))
            assert state.fossil_reserve_coal_pgc >= 0.0 and state.fossil_reserve_oilgas_pgc >= 0.0
            # 4. Exact MAML land-area simplex with lakes: fc + fp + fnat + flake == 1 on all land cells
            land_np = (mesh.surf_type.detach().cpu().numpy() == SURF_LAND)
            fc = state.f_crop_cell.detach().cpu().to(torch.float64).numpy()[land_np]
            fp = state.f_pasture_cell.detach().cpu().to(torch.float64).numpy()[land_np]
            fn = state.f_nat_cell.detach().cpu().to(torch.float64).numpy()[land_np]
            fl = state.f_lake_cell.detach().cpu().to(torch.float64).numpy()[land_np]
            fi = state.f_irrig_cell.detach().cpu().to(torch.float64).numpy()[land_np]
            assert np.max(np.abs((fc + fp + fn + fl) - 1.0)) < 1.0e-6
            assert np.all(fi <= fc + 1.0e-7) and np.all(fi >= -1.0e-9)

        # 5. Reserve exhaustion clamp check: force reserves near 0 and confirm no negative stock
        state.fossil_reserve_coal_pgc = 1.0e-4
        state.fossil_reserve_oilgas_pgc = 1.0e-4
        res_before = state.fossil_reserve_coal_pgc + state.fossil_reserve_oilgas_pgc
        cum_before = state.c_anthro_cum_pgc
        step_socioecon_annual(state, mesh, cfg, dt_yr=1.0, f_lake_cell=lake_f)
        assert state.fossil_reserve_coal_pgc >= 0.0 and state.fossil_reserve_oilgas_pgc >= 0.0
        # Global fossil C conservation across reserve + extracted cumulative accounting (allowing tiny clean-tech residual)
        assert (state.fossil_reserve_coal_pgc + state.fossil_reserve_oilgas_pgc) <= res_before + 1.0e-12
        assert state.c_anthro_cum_pgc >= cum_before


def test_projector_pi_u_under_adversarial_and_malformed_json() -> None:
    """Verify Pi_U preserves simplexes, scalar ranges, land closure, and step clips under extreme inputs."""
    k = 6
    prev = default_national_policy_levers(k)
    rng = np.random.default_rng(12345)

    for trial in range(25):
        prop = clone_policy_levers(prev)
        # Inject NaNs, Infs, negatives, and extreme numbers
        prop.carbon_tax_usd_tco2 = rng.uniform(-5000.0, 1.0e6, size=(k,))
        prop.carbon_tax_usd_tco2[0] = float("nan")
        prop.carbon_tax_usd_tco2[1] = float("inf")
        prop.energy_invest_weights = rng.normal(loc=0.5, scale=50.0, size=(k, 4))
        prop.energy_invest_weights[0, :] = [float("nan"), -100.0, float("-inf"), 1.0e9]
        prop.budget_weights = rng.normal(loc=0.2, scale=10.0, size=(k, 5))
        prop.budget_weights[1, :] = [float("nan"), 1.0e5, -2.0, float("inf"), -0.5]
        prop.adaptation_invest_rate = rng.uniform(-10.0, 10.0, size=(k,))
        prop.desulfurization_rate = rng.uniform(-5.0, 5.0, size=(k,))
        prop.sai_so2_tg_yr = rng.uniform(-20.0, 500.0, size=(k,))
        prop.ag_expansion_rate = rng.uniform(-2.0, 2.0, size=(k,))

        proj = project_policy_levers(prop, prev, dt_decision_yr=1.0)
        for attr, (lo, hi, du) in POLICY_CLIPS.items():
            v_now = getattr(proj, attr)
            v_prev = getattr(prev, attr)
            assert np.all(np.isfinite(v_now))
            assert np.all((v_now >= lo - 1.0e-12) & (v_now <= hi + 1.0e-12)), f"{attr} violated bounds"
            # adaptation & climate_finance share simultaneous budget step constraint
            assert np.all(np.abs(v_now - v_prev) <= max(du, MAX_DELTAX_BUDGET_SHARE) + 1.0e-10), f"{attr} violated step bound"

        # Exact simplexes AND exact step bounds simultaneously
        assert np.all(proj.energy_invest_weights >= -1.0e-15)
        assert np.max(np.abs(np.sum(proj.energy_invest_weights, axis=1) - 1.0)) < 1.0e-14
        assert np.max(np.abs(proj.energy_invest_weights - prev.energy_invest_weights)) <= MAX_DELTAX_ENERGY_SHARE + 1.0e-12

        assert np.all(proj.budget_weights >= -1.0e-15)
        assert np.max(np.abs(np.sum(proj.budget_weights, axis=1) - 1.0)) < 1.0e-14
        assert np.max(np.abs(proj.budget_weights - prev.budget_weights)) <= MAX_DELTAX_BUDGET_SHARE + 1.0e-12
        assert np.allclose(proj.adaptation_invest_rate, proj.budget_weights[:, 3], atol=1.0e-14)
        assert np.allclose(proj.climate_finance_rate, proj.budget_weights[:, 4], atol=1.0e-14)
        prev = proj

    # Float64 land simplex stress check
    is_land = np.ones((100,), dtype=np.float64)
    fc, fp, fn, fi = project_maml_land_simplex_np(
        rng.uniform(-1.0, 5.0, size=(100,)),
        rng.uniform(-1.0, 5.0, size=(100,)),
        rng.uniform(-1.0, 5.0, size=(100,)),
        rng.uniform(0.0, 0.85, size=(100,)),
        is_land,
    )
    fl = np.minimum(np.maximum(0.0, 1.0 - fc - fp - fn), 0.85)
    assert np.max(np.abs((fc + fp + fn + fl) - 1.0)) < 1.0e-14
    assert np.all((fi >= 0.0) & (fi <= fc + 1.0e-14))

    # Malformed LLM JSON mock fallback preserves invariants
    class _BrokenGemmaBackend(LocalGemmaBackend):
        def infer_json(self, prompt: str, schema: dict) -> dict | None:
            self.inference_calls += 1
            self.fallback_count += 1
            return None  # Simulates corrupt/malformed LLM JSON output

    mesh = _make_mixed_mesh(glevel=2, device="cpu")
    cfg = AOBAConfig(enable_socioecon=True, socioecon_n_nations=4, governance_mode="local_gemma", gemma_seed=7)
    st = init_socioecon_state(mesh, cfg)
    bad_backend = _BrokenGemmaBackend("local_gemma", "/nonexistent/gemma.gguf", 7)
    prop_broken = evaluate_governance_cycle(st, cfg, year_idx=4, backend=bad_backend)
    proj_broken = project_policy_levers(prop_broken, st.levers)
    assert bad_backend.fallback_count > 0
    assert np.max(np.abs(np.sum(proj_broken.energy_invest_weights, axis=1) - 1.0)) < 1.0e-14
    assert np.max(np.abs(np.sum(proj_broken.budget_weights, axis=1) - 1.0)) < 1.0e-14


def test_stationary_post_warming_climate_zero_growth_drift() -> None:
    """Confirm Omega_i settles to a constant level with ZERO permanent negative growth-rate drift."""
    mesh = _make_mixed_mesh(glevel=2, device="cpu")
    nc = int(mesh.n_cells)
    cfg = AOBAConfig(enable_socioecon=True, socioecon_n_nations=6, governance_mode="heuristic", gemma_seed=42)
    state = init_socioecon_state(mesh, cfg)

    # First apply +4.5 K warming transition, then hold climate strictly stationary for 40 years
    omega_series: list[float] = []
    gdp_series: list[float] = []
    tfp_series: list[float] = []

    for yr in range(45):
        t_k_val = 287.0 + min(4.5, 0.9 * yr)
        accumulate_socioecon_step(
            state,
            t_air_k=torch.full((nc,), t_k_val, dtype=torch.float32),
            pres_sfc_pa=torch.full((nc,), 101325.0, dtype=torch.float32),
            qv_sfc=torch.full((nc,), 0.012, dtype=torch.float32),
            precip_rate_kgm2s=torch.full((nc,), 3.5e-5, dtype=torch.float32),
            dt=86400.0,
            gpp_cell_umol=torch.full((nc,), 4.0, dtype=torch.float32),
        )
        diag = step_socioecon_annual(state, mesh, cfg, dt_yr=1.0)
        omega_series.append(float(diag["mean_omega_tfp"]))
        gdp_series.append(float(diag["global_gdp_tusd"]))
        land_mask = (mesh.surf_type.numpy() == SURF_LAND)
        tfp_series.append(float(np.mean(state.tfp_base.numpy()[land_mask])))

    # During stationary warm phase (years 35..44): Omega converges to a steady level (<1e-4 drift)
    # and never degrades growth or TFP via permanent lag drift (monotonically bounded from below).
    for t in range(20, 44):
        assert omega_series[t + 1] >= omega_series[t] - 1.0e-7
    late_omega = omega_series[35:]
    assert max(late_omega) - min(late_omega) < 1.0e-3
    assert 0.50 < late_omega[-1] < 1.0  # Reflects contemporary warm-climate level damage
    late_gdp_growth = [(gdp_series[t + 1] - gdp_series[t]) / gdp_series[t] for t in range(25, 44)]
    late_tfp_growth = [(tfp_series[t + 1] - tfp_series[t]) / tfp_series[t] for t in range(25, 44)]
    assert min(late_tfp_growth) > 0.010, f"TFP growth suffered drift: {min(late_tfp_growth)}"
    assert np.mean(late_gdp_growth) > 0.005, f"GDP growth turned negative under stationary climate: {np.mean(late_gdp_growth)}"


def test_asymmetric_bargaining_power_vs_one_nation_one_vote_and_governance() -> None:
    """Verify W_b(t) diverges from 1-nation-1-vote, COP Round-2 prompt ordering, and myopic voter turnover."""
    mesh = _make_mixed_mesh(glevel=2, device="cpu")
    cfg = AOBAConfig(enable_socioecon=True, socioecon_n_nations=5, governance_mode="heuristic", gemma_seed=42)
    st_asym = init_socioecon_state(mesh, cfg)

    # Construct 1 superpower (nation 0 has ~70% of population/GDP/energy) vs 4 small states
    k = st_asym.n_nations
    assert k == 5
    nid_np = st_asym.nation_id.numpy()
    p_np = np.where(nid_np == 0, 1.0e8, np.where(nid_np > 0, 1.0e6, 0.0))
    g_np = np.where(nid_np == 0, 1.0, np.where(nid_np > 0, 0.01, 0.0))
    e_np = np.where(nid_np == 0, 50.0, np.where(nid_np > 0, 0.5, 0.0))

    st_asym.population = torch.as_tensor(p_np, dtype=torch.float32)
    st_asym.gdp_cell = torch.as_tensor(g_np, dtype=torch.float32)
    st_asym.capital = torch.as_tensor(g_np * 2.5, dtype=torch.float32)
    st_asym.energy_cap_cell = torch.as_tensor(np.stack([0.6 * e_np * 0.02, 0.2 * e_np * 0.02, 0.2 * e_np * 0.02, np.zeros_like(e_np)], axis=-1), dtype=torch.float32)

    p_b = np.array([float(np.sum(p_np[nid_np == b])) for b in range(k)])
    y_b = np.array([float(np.sum(g_np[nid_np == b])) for b in range(k)])
    e_b = np.array([float(np.sum(e_np[nid_np == b])) for b in range(k)])

    w_asym = compute_bargaining_power_np(p_b, y_b, e_b, (0.50, 0.35, 0.15))
    w_1n1v = np.full((k,), 1.0 / k, dtype=np.float64)
    assert w_asym[0] > 0.70 and abs(np.sum(w_asym) - 1.0) < 1.0e-14

    # Suppose ONLY Nation 0 joins CBAM and requests SAI = 5 Tg/yr, while 4 small nations oppose CBAM and vote YES to SAI ban
    st_asym.bargaining_power_w = w_asym.copy()
    st_asym.nation_pop = p_b.copy()
    st_asym.nation_gdp = y_b.copy()
    st_asym.nation_energy_ej = e_b.copy()
    st_asym.levers.join_cbam[:] = [True, False, False, False, False]
    st_asym.levers.sai_moratorium_vote[:] = [False, True, True, True, True]
    st_asym.levers.sai_so2_tg_yr[:] = [5.0, 0.0, 0.0, 0.0, 0.0]
    st_asym.levers.ndc_target_frac[0] = 0.80  # Partial defection on NDC to inspect defection shield

    # Case A: Asymmetric W_b(t) -> Nation 0 alone meets CBAM quorum (>=0.55) AND blocks SAI moratorium!
    st_asym.prev_levers = clone_policy_levers(st_asym.levers)
    step_socioecon_annual(st_asym, mesh, cfg, dt_yr=1.0)
    assert st_asym.cbam_active is True
    assert st_asym.sai_moratorium_active is False
    sai_asym = st_asym.sai_so2_glob_tgyr
    pen_asym = float(st_asym.nation_defection_penalty[0])

    # Case B: Equal 1-nation-1-vote (W_b = 1/K = 0.20) -> CBAM fails (0.20 < 0.55), SAI ban passes (0.80 >= 0.55), & Nation 0 faces stronger penalty!
    st_eq = init_socioecon_state(mesh, cfg)
    st_eq.population = torch.as_tensor(p_np, dtype=torch.float32)
    st_eq.gdp_cell = torch.as_tensor(g_np, dtype=torch.float32)
    st_eq.capital = torch.as_tensor(g_np * 2.5, dtype=torch.float32)
    st_eq.energy_cap_cell = st_asym.energy_cap_cell.clone()
    st_eq.bargaining_power_w = w_1n1v.copy()
    st_eq.nation_pop = p_b.copy()
    st_eq.nation_gdp = y_b.copy()
    st_eq.nation_energy_ej = e_b.copy()
    st_eq.levers.join_cbam[:] = [True, False, False, False, False]
    st_eq.levers.sai_moratorium_vote[:] = [False, True, True, True, True]
    st_eq.levers.sai_so2_tg_yr[:] = [5.0, 0.0, 0.0, 0.0, 0.0]
    st_eq.levers.ndc_target_frac[0] = 0.80
    st_eq.prev_levers = clone_policy_levers(st_eq.levers)
    step_socioecon_annual(st_eq, mesh, cfg, dt_yr=1.0)
    assert st_eq.cbam_active is False
    assert st_eq.sai_moratorium_active is True
    assert st_eq.sai_so2_glob_tgyr < sai_asym  # Moratorium suppresses SAI under 1-nation-1-vote
    assert float(st_eq.nation_defection_penalty[0]) > pen_asym  # Superpower shield reduces penalty under W_b(t)

    # Verify Round-2 COP prompt puts top-W_b major power first
    r1_props = [
        {"ndc_target_frac": 0.4, "join_cbam": True, "climate_finance_rate": 0.01, "sai_so2_tg_yr": 0.0, "sai_moratorium_vote": False, "statement": f"Nation {i} stance"}
        for i in range(k)
    ]
    r2_prompt = build_cop_round2_prompt(st_asym, 3, r1_props)
    assert r2_prompt.startswith('{"major_powers_statements_and_compliance_priority":')
    idx_top = r2_prompt.index('"major_power_nation_id": 0')
    idx_self = r2_prompt.index('"your_nation_id": 3')
    assert idx_top < idx_self

    # Verify myopic voter shock triggers continuous cabinet mandate shift cleanly
    st_asym.history_nation["gdp_growth"][0] = [-0.08, -0.08, -0.08]
    st_asym.history_nation["food_inflation"][0] = [0.28, 0.30, 0.32]
    st_asym.history_nation["disaster_depr"][0] = [0.12, 0.14, 0.15]
    st_asym.levers.carbon_tax_usd_tco2[0] = 80.0
    st_asym.prev_levers.carbon_tax_usd_tco2[0] = 0.0
    st_asym.voter_approval[0] = 0.40
    old_traits = st_asym.cabinet_traits[0].copy()
    turned = update_myopic_voter_approval(st_asym, year_idx=1, seed=42)
    assert 0 in turned and float(np.linalg.norm(st_asym.cabinet_traits[0] - old_traits)) >= 0.12
    assert np.all((st_asym.cabinet_traits >= 0.05) & (st_asym.cabinet_traits <= 0.95))


def test_coupled_aoba_bit_exact_disabled_and_zarr_provenance() -> None:
    """Confirm enable_socioecon=False bit-exactness, end-to-end coupled step, Zarr v3 export, & SHA invariance."""
    # 1. Bit-exact baseline invariance when enable_socioecon=False
    cfg_a = AOBAConfig(
        glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8,
        use_earth2014=False, rad_scheme="four_band", enable_crm_self_distill=False,
        enable_rad_self_distill=False, enable_socioecon=False, dt_host=720.0,
    )
    cfg_b = AOBAConfig(
        glevel=1, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8,
        use_earth2014=False, rad_scheme="four_band", enable_crm_self_distill=False,
        enable_rad_self_distill=False, enable_socioecon=False, dt_host=720.0,
    )
    torch.manual_seed(0)
    np.random.seed(0)
    m_a = init_aoba_model(cfg_a, device="cpu")
    for _ in range(3):
        step_aoba_model(m_a)

    torch.manual_seed(0)
    np.random.seed(0)
    m_b = init_aoba_model(cfg_b, device="cpu")
    assert m_a.socioecon is None and m_b.socioecon is None
    for _ in range(3):
        step_aoba_model(m_b)
    assert torch.equal(m_a.atmos.theta_m, m_b.atmos.theta_m)
    assert torch.equal(m_a.atmos.q_v, m_b.atmos.q_v)
    assert torch.equal(m_a.sfc.t_canopy, m_b.sfc.t_canopy)

    # 2. End-to-end coupled HESM + prognostic CO2/CH4/N2O + LULCC + Zarr v3 export
    # Use planet_preset="pangaea" so deterministic land continents exist offline without Earth2014 download.
    cfg_hesm = AOBAConfig(
        glevel=2, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8,
        planet_preset="pangaea", use_earth2014=False, rad_scheme="four_band",
        enable_crm_self_distill=False, enable_rad_self_distill=False, enable_socioecon=True,
        socioecon_n_nations=6, governance_mode="heuristic", co2_mode="prognostic",
        enable_prognostic_ch4_n2o=True, enable_lulcc=True, enable_anthro_aerosols=True,
        enable_anthro_ndep=True, gemma_seed=99, dt_host=720.0,
    )
    m_h = init_aoba_model(cfg_hesm, device="cpu")
    assert m_h.socioecon is not None and m_h.socioecon.n_nations >= 1
    for _ in range(3):
        diag = step_aoba_model(m_h)
        assert math.isfinite(diag.global_mean_t_sfc_k)

    # Trigger an explicit annual HESM step + governance update
    step_socioecon_annual(
        m_h.socioecon,
        m_h.mesh,
        cfg_hesm,
        dt_yr=1.0,
        f_lake_cell=(m_h.lakes.f_lake if m_h.lakes is not None else None),
        governance_callback=make_governance_callback(cfg_hesm),
    )

    ds = export_aoba_snapshot_xarray(m_h, include_2d=True, include_3d=False, include_subgrid_2d=False)
    for var_name in (
        "nation_id",
        "population",
        "gdp",
        "bargaining_power_w",
        "tfp_climate_level_mult",
        "capital_disaster_depr",
        "nation_bargaining_power_w",
        "nation_carbon_tax_usd_tco2",
    ):
        assert var_name in ds, f"Missing Zarr HESM variable: {var_name}"
    assert int(ds.attrs["hesm_gemma_seed"]) == 99
    assert ds.attrs["hesm_governance_mode"] == "heuristic"

    with tempfile.TemporaryDirectory() as tmpdir:
        z_p = Path(tmpdir) / "hesm_snap.zarr"
        save_zarr(ds, z_p, overwrite=True)
        ds_re = xr.open_zarr(z_p, consolidated=False)
        assert "tfp_climate_level_mult" in ds_re and "population" in ds_re

    # 3. Safety & Provenance invariants: formulation_ja.md SHA-256 unchanged, synchronized HESM tags, zero Kotz 2024 in src/
    ja_sha = hashlib.sha256((_REPO_ROOT / "docs" / "formulation_ja.md").read_bytes()).hexdigest()
    assert ja_sha == "c71d0cb37abd92f76815e9562a1f5965025dcfcc02bb0c2fb1462561da991312"

    hesm_ja = (_REPO_ROOT / "docs" / "formulation_hesm_ja.md").read_text(encoding="utf-8")
    hesm_en = (_REPO_ROOT / "docs" / "formulation_hesm.md").read_text(encoding="utf-8")
    ja_tags = re.findall(r"\\tag\{([^}]+)\}", hesm_ja)
    en_tags = re.findall(r"\\tag\{([^}]+)\}", hesm_en)
    assert len(ja_tags) == 34 and ja_tags == en_tags

    for py_p in (_REPO_ROOT / "src" / "aoba").glob("*.py"):
        txt_py = py_p.read_text(encoding="utf-8")
        assert not re.search(r"kotz.*2024|2024.*kotz", txt_py, re.IGNORECASE), f"Retracted reference found in {py_p}"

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
for (const p of ["docs/formulation_hesm.md", "docs/formulation_hesm_ja.md"]) {
  const r = renderMarkdownWithMath(fs.readFileSync(p, "utf8"));
  const stripped = r.html.replace(/<pre><code>[\s\S]*?<\/code><\/pre>/g, "").replace(/<code>[\s\S]*?<\/code>/g, "");
  const stray = stripped.match(/\\[A-Za-z]+/g);
  if (stray) { console.error("Stray LaTeX:", p, stray.slice(0, 5)); process.exit(1); }
}
"""
        proc = subprocess.run(["node", "-e", js], cwd=str(_REPO_ROOT), capture_output=True, text=True)
        assert proc.returncode == 0, f"HESM doc Studio LaTeX render failed: {proc.stderr}"


def test_gemma_cache_resolution_offline_fallback_and_real_local_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AOBA_GEMMA_CACHE_DIR / AOBA_DATA_DIR resolution, offline fallback, and cached Gemma inference."""
    from aoba.llm_governance import (
        DEFAULT_GEMMA_REPO_ID,
        DOMESTIC_JSON_SCHEMA,
        LocalGemmaBackend,
        ensure_local_gemma_model,
        resolve_gemma_models_root,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        monkeypatch.setenv("AOBA_GEMMA_CACHE_DIR", str(tmp_path / "custom_models"))
        assert resolve_gemma_models_root() == (tmp_path / "custom_models")

        monkeypatch.delenv("AOBA_GEMMA_CACHE_DIR", raising=False)
        monkeypatch.setenv("AOBA_DATA_DIR", str(tmp_path / "cluster_data"))
        assert resolve_gemma_models_root() == (tmp_path / "cluster_data" / "models")

        # Offline flag prevents network calls and returns None when cache is unpopulated
        monkeypatch.setenv("AOBA_GEMMA_OFFLINE", "1")
        assert ensure_local_gemma_model("", auto_download=True) is None
        be_off = LocalGemmaBackend("local_gemma", "", seed=42, device="cpu")
        assert be_off.backend_used == "heuristic"
        assert be_off.infer_json("{}", DOMESTIC_JSON_SCHEMA) is None

    # Restore default env and exercise real Gemma inference if default weights are cached locally
    monkeypatch.delenv("AOBA_GEMMA_CACHE_DIR", raising=False)
    monkeypatch.delenv("AOBA_DATA_DIR", raising=False)
    monkeypatch.delenv("AOBA_GEMMA_OFFLINE", raising=False)
    cached_default = ensure_local_gemma_model(DEFAULT_GEMMA_REPO_ID, auto_download=False)
    if cached_default is not None and os.environ.get("AOBA_SKIP_LOCAL_GEMMA_LOAD", "0") != "1":
        be_live = LocalGemmaBackend("local_gemma", "", seed=42)
        assert be_live.backend_used.startswith("transformers_local:")
        sample_p = (
            '{"nation_id": 0, "persona": "technocratic_adapt", "gdp_growth": 0.02, '
            '"food_inflation": 0.03, "energy_inflation": 0.03, "disaster_depr": 0.01, '
            '"heatwave_days": 8.0, "current_carbon_tax_usd_tco2": 10.0, '
            '"current_energy_weights": [0.25, 0.25, 0.35, 0.15]}'
        )
        out = be_live.infer_json(sample_p, DOMESTIC_JSON_SCHEMA)
        assert be_live.inference_calls == 1
        assert isinstance(out, dict) and be_live.fallback_count == 0


def test_hesm_gui_borders_urban_and_monitor_endpoints() -> None:
    """Verify HESM telemetry builder, RGB national border & urban rasters, and Studio GUI endpoints."""
    import base64
    import http.server
    import json as _json
    import threading
    import urllib.request

    gui_dir = _REPO_ROOT / "scripts"
    if str(gui_dir) not in sys.path:
        sys.path.insert(0, str(gui_dir))
    import aoba_config_gui as gui_mod  # type: ignore

    from aoba.llm_governance import DEFAULT_GEMMA_REPO_ID, make_governance_callback
    from aoba.socioecon import build_hesm_telemetry_dict

    cfg = AOBAConfig(
        glevel=2, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8,
        planet_preset="pangaea", use_earth2014=False, rad_scheme="four_band",
        enable_crm_self_distill=False, enable_rad_self_distill=False,
        enable_socioecon=True, socioecon_n_nations=6, governance_mode="heuristic",
        gemma_seed=42, dt_host=720.0,
    )
    model = init_aoba_model(cfg, device="cpu")
    assert model.socioecon is not None and model.socioecon.n_nations >= 2

    # Boost one land cell above 1000 persons/km^2 so urban cluster (>300/km^2) is populated cleanly
    land_idx = torch.nonzero(model.mesh.surf_type == SURF_LAND, as_tuple=False).reshape(-1)
    assert int(land_idx.numel()) >= 4
    pop_np = model.socioecon.population.numpy().copy()
    area_km2 = model.mesh.area_cell.numpy() * 1.0e-6
    hot_i = int(land_idx[0].item())
    pop_np[hot_i] = 1200.0 * max(float(area_km2[hot_i]), 1.0)
    model.socioecon.population = torch.as_tensor(pop_np, dtype=model.socioecon.population.dtype)

    # Trigger emergent summit after warming + heatstroke crisis so round1/round2 negotiation log is populated
    step_socioecon_annual(
        model.socioecon,
        model.mesh,
        cfg,
        dt_yr=1.0,
        governance_callback=make_governance_callback(cfg, device="cpu"),
    )
    model.socioecon.annual_year_count = 3
    nc_g = int(model.mesh.n_cells)
    for _y in range(8):
        accumulate_socioecon_step(
            model.socioecon,
            t_air_k=torch.full((nc_g,), 290.0 + 0.35 * _y, dtype=torch.float32),
            pres_sfc_pa=torch.full((nc_g,), 101325.0, dtype=torch.float32),
            qv_sfc=torch.full((nc_g,), 0.015 + 0.0012 * _y, dtype=torch.float32),
            precip_rate_kgm2s=torch.full((nc_g,), 3.0e-5, dtype=torch.float32),
            dt=86400.0,
            co2_ppmv=284.3 + 18.0 * _y,
        )
        step_socioecon_annual(
            model.socioecon,
            model.mesh,
            cfg,
            dt_yr=1.0,
            governance_callback=make_governance_callback(cfg, device="cpu"),
        )

    telem = build_hesm_telemetry_dict(model.socioecon, model.mesh, year=model.socioecon.annual_year_count)
    assert telem["enabled"] is True
    assert telem["urban_cells_count"] >= 1
    assert len(telem["nations"]) == model.socioecon.n_nations
    assert telem["summit_regime_inaugurated"] is True
    assert telem["latest_cop_summit"] is not None
    assert len(telem["latest_cop_summit"]["round2"]) == model.socioecon.n_nations

    # Verify CPUGlobePreviewEngine regridder generates borders + urban city-light rasters
    eng = gui_mod.CPUGlobePreviewEngine()
    lat_deg = np.rad2deg(model.mesh.lat_cell.numpy()).astype(np.float32)
    lon_deg = np.rad2deg(model.mesh.lon_cell.numpy()).astype(np.float32)
    nid_arr = model.socioecon.nation_id.numpy().astype(np.int16)
    pd_arr = (model.socioecon.population.numpy() / np.maximum(area_km2, 1.0)).astype(np.float32)
    raster = eng.regrid_fields(
        lat_deg,
        lon_deg,
        np.full_like(lat_deg, 15.0),
        np.full_like(lat_deg, 2.0),
        np.full_like(lat_deg, 2.5),
        model.mesh.surf_type.numpy().astype(np.int8),
        nation_id=nid_arr,
        pop_density_km2=pd_arr,
    )
    for key in ("nation_id_b64", "border_b64", "urban_b64", "pop_dens_b64"):
        assert key in raster, f"Missing HESM raster key: {key}"
    border_bytes = np.frombuffer(base64.b64decode(raster["border_b64"]), dtype=np.uint8)
    urban_bytes = np.frombuffer(base64.b64decode(raster["urban_b64"]), dtype=np.uint8)
    assert int(np.sum(border_bytes == 1)) > 0, "Expected terrestrial national borders on Pangaea"
    assert int(np.max(urban_bytes)) > 40, "Expected elevated urban density mask on boosted city cell"

    # Verify /api/hesm/status and /api/monitor/snapshot serving hesm_live.json + live_preview.npz
    run_aoba_dir = _REPO_ROOT / "scripts"
    if str(run_aoba_dir) not in sys.path:
        sys.path.insert(0, str(run_aoba_dir))
    import run_aoba as runner_mod  # type: ignore

    with tempfile.TemporaryDirectory() as tmpdir:
        out_p = Path(tmpdir)
        runner_mod._write_live_preview_atomic(
            model, out_p / "live_preview.npz", 2000, 1.0, 1.0, 0.5, async_write=False
        )
        assert (out_p / "hesm_live.json").is_file()

        srv = gui_mod.create_gui_server(gui_mod.default_toml_path(), host="127.0.0.1", port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            assert "hesm-monitor-card" in html and "hima-borders" in html and "hima-urban" in html

            st_hesm = _json.loads(urllib.request.urlopen(f"{base}/api/hesm/status").read().decode("utf-8"))
            assert st_hesm["ok"] is True and st_hesm["default_repo"] == DEFAULT_GEMMA_REPO_ID

            import urllib.parse

            mon = _json.loads(
                urllib.request.urlopen(
                    f"{base}/api/monitor/snapshot?out_dir={urllib.parse.quote(str(out_p))}&source=live"
                ).read().decode("utf-8")
            )
            assert mon["ok"] is True
            assert mon["hesm"] is not None and mon["hesm"]["urban_cells_count"] >= 1
            assert "border_b64" in mon["raster"] and "urban_b64" in mon["raster"]
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)


def test_hesm_year0_year1_gdp_continuity_and_restart_serialization() -> None:
    """Verify Year-0->Year-1 GDP continuity under omega0 normalization and closure-safe restart save."""
    from aoba.coupled_model import AOBAConfig, init_aoba_model
    from aoba.socioecon import GDP_1850_GLOBAL_TUSD, accumulate_socioecon_step, step_socioecon_annual

    mixed_mesh = _make_mixed_mesh(glevel=2, device="cpu")
    nc_m = int(mixed_mesh.n_cells)
    cfg = AOBAConfig(
        glevel=1,
        nz=8,
        crm_nx=2,
        crm_ny=1,
        crm_sfc_tiles=0,
        ocean_glevel=0,
        ocean_nz=8,
        use_earth2014=False,
        dt_host=720.0,
        enable_socioecon=True,
        socioecon_n_nations=4,
        governance_mode="heuristic",
        gemma_seed=42,
    )
    se = init_socioecon_state(mixed_mesh, cfg)
    lat_deg = np.rad2deg(mixed_mesh.lat_cell.numpy())
    zt = np.maximum(mixed_mesh.z_topo.numpy(), 0.0)
    t_est_k = torch.as_tensor(273.15 + 27.0 - 0.55 * np.abs(lat_deg) - 0.0065 * zt, dtype=torch.float32)

    gdp0 = float(se.gdp_cell.sum().item())
    assert abs(gdp0 - GDP_1850_GLOBAL_TUSD) / GDP_1850_GLOBAL_TUSD < 0.02

    accumulate_socioecon_step(
        se,
        t_air_k=t_est_k,
        pres_sfc_pa=torch.full((nc_m,), 101325.0, dtype=torch.float32),
        qv_sfc=torch.full((nc_m,), 0.010, dtype=torch.float32),
        precip_rate_kgm2s=torch.full((nc_m,), 2.5e-5, dtype=torch.float32),
        dt=86400.0,
        gpp_cell_umol=torch.full((nc_m,), 4.0, dtype=torch.float32),
    )
    diag = step_socioecon_annual(se, mixed_mesh, cfg, dt_yr=1.0)
    gdp1 = float(diag["global_gdp_tusd"])
    assert 0.90 * GDP_1850_GLOBAL_TUSD <= gdp1 <= 1.15 * GDP_1850_GLOBAL_TUSD, (
        f"Unexpected Year-0->Year-1 GDP discontinuity: gdp0={gdp0:.3f} gdp1={gdp1:.3f}"
    )

    model = init_aoba_model(cfg, device="cpu")
    assert model.socioecon is not None
    nc = int(model.mesh.n_cells)
    run_aoba_dir = _REPO_ROOT / "scripts"
    if str(run_aoba_dir) not in sys.path:
        sys.path.insert(0, str(run_aoba_dir))
    import run_aoba as runner_mod  # type: ignore

    # Inject an unpicklable local closure into governance_meta["_cached_gov_cb"] and verify restart save
    model.socioecon.governance_meta["_cached_gov_cb"] = lambda *args, **kwargs: None
    with tempfile.TemporaryDirectory() as tmpdir:
        rst_p = Path(tmpdir) / "restart.pt"
        runner_mod._save_restart_atomic(model, rst_p)
        ckpt = torch.load(rst_p, map_location="cpu", weights_only=False)
        assert ckpt.get("socioecon") is not None
        assert "_cached_gov_cb" not in ckpt["socioecon"].get("governance_meta", {})
        assert tuple(ckpt["socioecon"]["nation_id"].shape) == (nc,)


def test_emergent_discovery_minimal_prompt_and_gemma4_parser() -> None:
    """Verify zero climate framing in default prompt, Gemma 4 tool DSL parsing, and calm-vs-warming bifurcation."""
    from aoba.llm_governance import (
        build_domestic_prompt,
        extract_gemma4_thought,
        make_governance_callback,
        parse_gemma4_tool_calls,
    )

    # 1. Verify Gemma 4 native thought + tool-call DSL parser
    raw_tc = (
        '<|channel>thought\nHeat-illness work losses jumped unexpectedly; check weather archive.<channel|>'
        '<|tool_call>call:query_weather_archive{scope:<|"|>global<|"|>,window_years:30}<tool_call|><turn|>'
    )
    assert "Heat-illness work losses jumped" in extract_gemma4_thought(raw_tc)
    parsed = parse_gemma4_tool_calls(raw_tc)
    assert parsed == [{"name": "query_weather_archive", "arguments": {"scope": "global", "window_years": 30}}]

    # 2. Calm pre-industrial regime -> zero prohibited framing terms, zero summit calls, zero tax, zero SAI
    mesh = _make_mixed_mesh(glevel=2, device="cpu")
    nc = int(mesh.n_cells)
    cfg = AOBAConfig(
        enable_socioecon=True,
        socioecon_n_nations=6,
        socioecon_init_mode="historical_1850",
        governance_mode="heuristic",
        gemma_seed=42,
    )
    se_calm = init_socioecon_state(mesh, cfg)
    gov_cb = make_governance_callback(cfg, device="cpu")
    for _yr in range(5):
        accumulate_socioecon_step(
            se_calm,
            t_air_k=torch.full((nc,), 287.0, dtype=torch.float32),
            pres_sfc_pa=torch.full((nc,), 101325.0, dtype=torch.float32),
            qv_sfc=torch.full((nc,), 0.009, dtype=torch.float32),
            precip_rate_kgm2s=torch.full((nc,), 2.5e-5, dtype=torch.float32),
            dt=86400.0,
            co2_ppmv=284.3,
        )
        step_socioecon_annual(se_calm, mesh, cfg, dt_yr=1.0, governance_callback=gov_cb)
        p_txt = build_domestic_prompt(se_calm, 0).lower()
        for banned in ("climate", "warming", "co2", "carbon", "greenhouse", "1850", "cop", "geoengineering", "heatstroke", "heat_illness", "heatwave", "wetbulb"):
            assert banned not in p_txt, f"Prohibited framing term '{banned}' leaked into domestic prompt: {p_txt}"
    assert bool(se_calm.governance_meta.get("summit_regime_inaugurated", False)) is False
    assert int(se_calm.governance_meta.get("total_tool_calls", 0)) == 0
    assert float(np.max(se_calm.levers.carbon_tax_usd_tco2)) == 0.0
    assert float(np.max(se_calm.levers.sai_so2_tg_yr)) == 0.0

    # 3. Warming + wet-bulb heatstroke regime -> tool investigation -> discovery -> fuel tax + clean pivot + summit
    se_warm = init_socioecon_state(mesh, cfg)
    gov_cb_w = make_governance_callback(cfg, device="cpu")
    # Seed 5 calm baseline years followed by 10 years of strong warming + humidity + rising CO2
    for yr in range(15):
        dt_w = 0.0 if yr < 5 else 0.55 * (yr - 4)
        qv_w = 0.011 if yr < 5 else 0.011 + 0.0018 * (yr - 4)
        co2_w = 284.3 if yr < 5 else 284.3 + 16.0 * (yr - 4)
        accumulate_socioecon_step(
            se_warm,
            t_air_k=torch.full((nc,), 296.0 + dt_w, dtype=torch.float32),
            pres_sfc_pa=torch.full((nc,), 101325.0, dtype=torch.float32),
            qv_sfc=torch.full((nc,), qv_w, dtype=torch.float32),
            precip_rate_kgm2s=torch.full((nc,), 2.8e-5, dtype=torch.float32),
            dt=86400.0,
            co2_ppmv=co2_w,
        )
        step_socioecon_annual(se_warm, mesh, cfg, dt_yr=1.0, governance_callback=gov_cb_w)

    assert int(se_warm.governance_meta.get("total_tool_calls", 0)) > 0
    assert int(se_warm.governance_meta.get("nations_discovered_warming", 0)) >= 1
    assert bool(se_warm.governance_meta.get("summit_regime_inaugurated", False)) is True
    assert float(np.max(se_warm.levers.carbon_tax_usd_tco2)) > 0.0
    # Pre-industrial per-capita GDP (< $5,000) still blocks unilateral SAI deployment
    assert float(np.max(se_warm.levers.sai_so2_tg_yr)) == 0.0


def test_six_source_power_petrostates_pv_albedo_water_aging_and_world_orders() -> None:
    """Verify 6-source power physics, petrostate zero-sum rents, PV albedo, aquifer irrigation, aging, poverty & 4 world orders."""
    from aoba.llm_governance import execute_observatory_tool, make_governance_callback
    from aoba.river_routing import apply_irrigation_withdrawal, init_river_routing_state
    from aoba.socioecon import (
        COAL_RESERVE_INIT_PGC,
        OILGAS_RESERVE_INIT_PGC,
        _coerce_energy_weights_6,
        resolve_alignment_blocs,
    )
    from aoba.surface import compute_surface_albedos, init_surface_state

    # 1. Legacy 4->6 energy vector coercion
    w6 = _coerce_energy_weights_6([0.40, 0.20, 0.30, 0.10])
    assert w6.shape == (6,) and abs(float(np.sum(w6)) - 1.0) < 1.0e-14

    # 2. Solar PV albedo darkening in compute_surface_albedos (Li et al., 2018)
    sfc = init_surface_state(torch.ones((4,), dtype=torch.int64))
    sfc.bio.lai.fill_(0.0)
    sfc.w_liq_soil.fill_(0.08)  # Bright dry desert soil
    mu0 = torch.full((4,), 0.85, dtype=torch.float32)
    avd0, _, and0, _, _, _, _, _ = compute_surface_albedos(sfc, mu0)
    sfc.f_solar_pv = torch.tensor([0.0, 0.10, 0.25, 0.40], dtype=torch.float32)
    avd1, _, and1, _, _, _, _, _ = compute_surface_albedos(sfc, mu0)
    assert abs(float(avd1[0] - avd0[0])) < 1.0e-6
    assert float(avd1[3]) < float(avd0[3]) - 0.01 and float(and1[3]) < float(and0[3]) - 0.02

    # 3. Conservative river + aquifer irrigation pumping (15 mm dead-storage floor)
    mesh = _make_mixed_mesh(glevel=2, device="cpu")
    nc = int(mesh.n_cells)
    riv = init_river_routing_state(mesh, device="cpu")
    riv.storage_kg.zero_()  # Empty river forces aquifer fallback!
    sfc_ir = init_surface_state(mesh.surf_type)
    sfc_ir.w_liq_soil.fill_(0.12)
    sfc_ir.t_soil.fill_(292.0)
    sfc_ir.w_aquifer_mm = torch.full((nc,), 50.0, dtype=torch.float32)
    f_irr = torch.where(mesh.surf_type == SURF_LAND, torch.full((nc,), 0.8), torch.zeros((nc,)))
    aq_pre = sfc_ir.w_aquifer_mm.clone()
    w01_pre = sfc_ir.w_liq_soil[0] * 1000.0 * 0.05 + sfc_ir.w_liq_soil[1] * 1000.0 * 0.15
    apply_irrigation_withdrawal(
        riv, sfc_ir.w_liq_soil, sfc_ir.t_soil[0], sfc_ir.w_root, sfc_ir.bio.s_root_cap,
        f_irr, mesh.surf_type, mesh.area_cell, nc, 1, 3600.0,
        w_ice_soil=sfc_ir.w_ice_soil, t_soil=sfc_ir.t_soil, w_aquifer_sub=sfc_ir.w_aquifer_mm,
    )
    w01_post = sfc_ir.w_liq_soil[0] * 1000.0 * 0.05 + sfc_ir.w_liq_soil[1] * 1000.0 * 0.15
    da_soil = w01_post - w01_pre
    da_aq = aq_pre - sfc_ir.w_aquifer_mm
    assert float(da_aq.max()) > 0.05
    assert torch.allclose(da_soil, da_aq, atol=1.0e-4)
    assert float(sfc_ir.w_aquifer_mm.min()) >= 15.0 - 1.0e-5

    # 4. Geological fossil basin endowments, petrostate rents, nuclear maturity gate, aging & poverty
    cfg = AOBAConfig(
        enable_socioecon=True, socioecon_n_nations=6, socioecon_init_mode="historical_1850",
        governance_mode="heuristic", cop_max_rounds=4, gemma_seed=42, use_earth2014=False,
    )
    st = init_socioecon_state(mesh, cfg)
    assert abs(float(np.sum(st.nation_oilgas_reserve_pgc)) - OILGAS_RESERVE_INIT_PGC) < 1.0e-6
    assert abs(float(np.sum(st.nation_coal_reserve_pgc)) - COAL_RESERVE_INIT_PGC) < 1.0e-6
    # Verify nuclear maturity gate blocks fission ramp below $2,500 GDP/capita
    prop = clone_policy_levers(st.levers)
    prop.energy_invest_weights[:, 5] = 0.25
    proj_poor = project_policy_levers(prop, st.levers, nation_gdp_pc_usd=np.full((st.n_nations,), 900.0))
    assert np.max(proj_poor.energy_invest_weights[:, 5]) < 1.0e-12
    proj_rich = project_policy_levers(prop, st.levers, nation_gdp_pc_usd=np.full((st.n_nations,), 15000.0))
    assert np.min(proj_rich.energy_invest_weights[:, 5]) > 0.05

    # Verify zero-sum fuel rents, 3-cohort aging simplex, poverty response & wind/hydro resource tools
    for _yr in range(3):
        accumulate_socioecon_step(
            st,
            t_air_k=torch.full((nc,), 290.0, dtype=torch.float32),
            pres_sfc_pa=torch.full((nc,), 101325.0, dtype=torch.float32),
            qv_sfc=torch.full((nc,), 0.010, dtype=torch.float32),
            precip_rate_kgm2s=torch.full((nc,), 2.5e-5, dtype=torch.float32),
            dt=86400.0,
            wind_sfc_ms=torch.full((nc,), 7.5 if _yr == 0 else 2.5, dtype=torch.float32),
            river_discharge_m3s=torch.full((nc,), 500.0 if _yr == 0 else 180.0, dtype=torch.float32),
            sw_sfc_down_wm2=torch.full((nc,), 220.0, dtype=torch.float32),
            w_aquifer_mm=torch.full((nc,), 80.0, dtype=torch.float32),
            river_storage_kg=torch.full((nc,), 1.0e11, dtype=torch.float32),
            evap_rate_kgm2s=torch.full((nc,), 1.8e-5, dtype=torch.float32),
        )
        step_socioecon_annual(st, mesh, cfg, dt_yr=1.0)
    assert abs(float(np.sum(st.nation_fuel_trade_balance_tusd))) < 1.0e-12
    assert np.max(np.abs(np.sum(st.nation_age_shares, axis=1) - 1.0)) < 1.0e-14
    assert float(np.mean(st.nation_wind_cf_rel)) < 0.50
    assert float(np.mean(st.nation_hydro_cf_rel)) < 0.50
    reqs: list[dict] = []
    grid_diag = execute_observatory_tool(st, 0, "inspect_energy_and_power_grid", {"window_years": 5}, reqs)
    assert "solar_pv_cf_rel" in grid_diag and "nuclear_cooling_cf_rel" in grid_diag

    # 5. Micro-founded emergent international order (zero hardcoded regime switches!) + cycle-safe blocs
    # Cycle tie-break: A->B->A resolves to member with highest bargaining power W_m
    r_cyc, bp_cyc, sig_cyc = resolve_alignment_blocs(
        np.array([1, 0, -1], dtype=np.int64),
        np.array([0.8, 0.8, 0.0], dtype=np.float64),
        np.array([0.2, 0.5, 0.3], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        np.array([0.04, 0.04, 0.25], dtype=np.float64),
    )
    assert int(r_cyc[0]) == 1 and int(r_cyc[1]) == 1 and int(r_cyc[2]) == 2
    assert abs(float(bp_cyc[1]) - 0.7) < 1.0e-12 and float(sig_cyc[0, 1]) > 0.75 and float(sig_cyc[0, 2]) < 1.0e-12

    # 5a. Mutual protectionism & unaligned autonomy -> zero integration, higher tariffs, discounted learning
    st_frag = init_socioecon_state(mesh, cfg)
    st_frag.global_trust = 0.22
    st_frag.levers.align_with_nation_id[:] = -1
    st_frag.levers.policy_alignment_strength[:] = 0.0
    st_frag.levers.import_tariff_rate[:] = 0.28
    d_frag = step_socioecon_annual(st_frag, mesh, cfg, dt_yr=1.0)
    assert d_frag["mean_market_integration"] < 1.0e-12
    assert d_frag["mean_bilateral_tariff"] > 0.20
    assert d_frag["learn_eff"] < 0.65

    # 5b. Reciprocal horizontal openness (no single hegemon) -> market integration & zero-sum transfers
    st_co = init_socioecon_state(mesh, cfg)
    st_co.global_trust = 0.62
    st_co.levers.align_with_nation_id[:] = -1
    st_co.levers.policy_alignment_strength[:] = 0.75
    st_co.levers.tariff_cap_pledge[:] = 0.04
    st_co.levers.import_tariff_rate[:] = 0.04
    st_co.levers.climate_finance_rate[:] = 0.01
    d_co = step_socioecon_annual(st_co, mesh, cfg, dt_yr=1.0)
    assert d_co["mean_market_integration"] > 0.30
    assert d_co["dominant_bloc_power_share"] < 0.60
    assert d_co["learn_eff"] > d_frag["learn_eff"]
    assert abs(float(np.sum(st_co.nation_net_transfer_tusd))) < 1.0e-12

    # 5c. De facto hegemonic world government emerging purely from followers aligning to Nation #0
    st_wg = init_socioecon_state(mesh, cfg)
    st_wg.global_trust = 0.80
    st_wg.levers.align_with_nation_id[:] = 0
    st_wg.levers.align_with_nation_id[0] = -1
    st_wg.levers.policy_alignment_strength[:] = 0.90
    st_wg.levers.tariff_cap_pledge[0] = 0.01
    st_wg.levers.carbon_tax_usd_tco2[0] = 80.0
    st_wg.levers.carbon_tax_usd_tco2[1:] = 0.0
    st_wg.levers.desulfurization_rate[0] = 0.90
    st_wg.levers.desulfurization_rate[1:] = 0.10
    st_wg.levers.import_tariff_rate[:] = 0.15
    st_wg.levers.climate_finance_rate[:] = 0.01
    d_wg = step_socioecon_annual(st_wg, mesh, cfg, dt_yr=1.0)
    assert d_wg["dominant_bloc_leader_id"] == 0
    assert abs(d_wg["dominant_bloc_power_share"] - 1.0) < 1.0e-12
    assert d_wg["mean_bilateral_tariff"] < 0.02
    assert float(st_wg.nation_effective_ctax[1]) > 40.0
    assert float(st_wg.nation_effective_desulf[1]) > 0.50
    assert abs(float(np.sum(st_wg.nation_net_transfer_tusd))) < 1.0e-12

    # 6. Food-vs-biofuel cropland allocation trade-off (check both raw harvest and unsaturated food supply index)
    st_food = init_socioecon_state(mesh, cfg)
    st_bio = init_socioecon_state(mesh, cfg)
    st_food.population = st_food.population * 5.0
    st_bio.population = st_bio.population * 5.0
    st_food.levers.biofuel_cropland_share[:] = 0.0
    st_bio.levers.biofuel_cropland_share[:] = 0.45
    d_food = step_socioecon_annual(st_food, mesh, cfg, dt_yr=1.0)
    d_bio = step_socioecon_annual(st_bio, mesh, cfg, dt_yr=1.0)
    assert d_bio["global_biofuel_ej_yr"] > 0.05 and d_food["global_biofuel_ej_yr"] < 1.0e-12
    assert float(st_bio.ag_yield_cell.sum().item()) < float(st_food.ag_yield_cell.sum().item())
    assert float(np.mean(st_bio.nation_food_supply_idx)) < float(np.mean(st_food.nation_food_supply_idx))
    assert float(np.mean(st_bio.nation_food_inflation)) > float(np.mean(st_food.nation_food_inflation))

    # 7. Coupled MAML <-> policy cropland synchronization even when cfg.enable_lulcc = False
    cfg_c = AOBAConfig(
        glevel=2, nz=8, crm_nx=2, crm_ny=1, crm_sfc_tiles=0, ocean_mode="ekman_sw", enable_superparam=True,
        planet_preset="pangaea", enable_lulcc=False, enable_socioecon=True, socioecon_n_nations=3,
        enable_land_carbon=True, enable_river_routing=True, rad_scheme="four_band",
        o3_mode="rcemip", enable_dust=False, enable_natural_aerosols=False,
        enable_anthro_aerosols=False, use_earth2014=False,
    )
    m_c = init_aoba_model(cfg_c, device="cpu")
    assert m_c.maml_land is not None and m_c.socioecon is not None and m_c.maml_land.f_crop is not None
    fc0_m = float(m_c.maml_land.f_crop.mean().item())
    m_c.socioecon.f_crop_cell = torch.clamp(m_c.socioecon.f_crop_cell + 0.10 * (m_c.mesh.surf_type == SURF_LAND).to(m_c.socioecon.f_crop_cell.dtype), 0.0, 0.85)
    step_aoba_model(m_c, compute_diagnostics=False)
    fc1_m = float(m_c.maml_land.f_crop.mean().item())
    assert fc1_m > fc0_m + 0.005, f"MAML f_crop did not track socioecon policy when enable_lulcc=False: {fc0_m} -> {fc1_m}"

    # Strictly on-demand multi-round summit: convenes on explicit request even on year 3 (not % 4),
    # and does NOT auto-convene on year 8 (multiple of 4) when zero nations request a summit.
    st_wg.cabinet_traits = np.array([
        [0.78, 0.72, 0.60],
        [0.68, 0.65, 0.45],
        [0.32, 0.30, 0.25],
        [0.25, 0.42, 0.50],
        [0.20, 0.18, 0.35],
        [0.52, 0.55, 0.80],
    ], dtype=np.float64)
    pending_reqs: list[dict] = []
    execute_observatory_tool(
        st_wg, 0, "call_international_summit",
        {"agenda": "Reciprocal tariff reduction and market alignment", "proposed_action": "Cap tariffs and align standards"},
        pending_reqs,
    )
    st_wg.governance_meta["pending_summit_requests"] = pending_reqs
    evaluate_governance_cycle(st_wg, cfg, year_idx=3)
    cs = st_wg.governance_meta["latest_cop_summit"]
    assert int(cs["year"]) == 3
    assert 2 <= int(cs["num_rounds"]) <= 4
    assert len(cs["rounds"]) == int(cs["num_rounds"])
    assert cs["round1"] == cs["rounds"][0] and cs["round2"] == cs["rounds"][-1]
    assert all(float(r["sai_so2_tg_yr"]) == 0.0 for r in cs["round2"])
    # Verify year 8 (multiple of 4, summit_regime_inaugurated=True) does NOT trigger an unrequested summit
    evaluate_governance_cycle(st_wg, cfg, year_idx=8)
    assert int(st_wg.governance_meta["latest_cop_summit"]["year"]) == 3

    # Verify zero categorical persona leakage, multi-year cabinet memory persistence,
    # and domestic longitudinal + foreign intelligence observatory tools.
    p_dom_y9 = build_domestic_prompt(st_wg, 0)
    p_r1 = build_cop_round1_prompt(st_wg, 0)
    p_r2 = build_cop_round2_prompt(st_wg, 0, cs["round1"])
    tel = build_hesm_telemetry_dict(st_wg, mesh)
    for blob in (p_dom_y9, p_r1, p_r2, json.dumps(tel)):
        assert '"persona"' not in blob
        assert '"cabinet_orientation"' not in blob
        assert '"your_persona"' not in blob
    dom_obj = json.loads(p_dom_y9)
    assert "electoral_mandate_weights" in dom_obj
    assert "international_overview" in dom_obj
    j_mem = dom_obj["institutional_memory"]["recent_cabinet_journal"]
    assert len(j_mem) >= 2 and int(j_mem[-1]["year"]) == 8
    assert dom_obj["institutional_memory"]["last_summit_record"]["year"] == 3

    r_dom = execute_observatory_tool(st_wg, 0, "inspect_domestic_macro_and_fiscal", {"window_years": 10}, [])
    assert "gdp_growth_pct" in r_dom and len(r_dom["recent_cabinet_journal"]) >= 2
    r_for = execute_observatory_tool(st_wg, 0, "inspect_foreign_nations_and_trade", {"target_nation_id": -1}, [])
    assert len(r_for["foreign_nations"]) == st_wg.n_nations
    assert "global_summary" in r_for and "import_tariff_rate" in r_for["foreign_nations"][0]
    assert "recent_heatwave_days" not in json.dumps(r_for)
    assert "co2_ppmv" not in json.dumps(r_for)


if __name__ == "__main__":
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__, "-v"]))
