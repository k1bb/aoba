"""Regression tests for 6-domain audit Batch C fixes (Domain 3 — OSSP & Restart Continuity):
1. `extract_crm_distill_features(..., k_top_crm=...)` zeroes dthm_ls/dqn_ls above rigid lid identically.
2. `GPURadReplayBuffer.push` filters NaN/Inf and excludes `is_strat=False` rows from permanent reservoir;
   default `sample(B)` preserves 5-tuple contract, `return_strat=True` yields 6-tuple.
3. Lightning `_push_all_lightning_dual` shuffles & excludes `all_valid_t == 0` from reservoir;
   `_ring_push_masked_active` front-packs accepted storms during growth (zero holes).
4. `_is_ossp_forcing_shifted` detects `n2o_ppmv`, `co2_mode/scenario`, `solar_constant`, `volcanic_so2_tg`,
   and stays backward-compatible with legacy 5-key signatures.
5. `_is_physics_shifted` skips newly added keys absent from older checkpoints.
6. `evaluate_crm_shadow_on_teachers` keys CUDA Graph by `use_ema_sh` and clones `shadow_metrics_gpu`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import torch

sys.path.insert(0, str(Path("scripts").resolve()))
from run_aoba import _is_ossp_forcing_shifted, _is_physics_shifted, _ossp_forcing_signature

from aoba.crm_self_distill import (
    GPURadReplayBuffer,
    _N_RAD_PROF_IN,
    _N_RAD_SCAL_IN,
    extract_crm_distill_features,
)
from aoba.lightning_explicit import (
    _push_all_lightning_dual,
    _ring_push_masked_active,
    init_lightning_self_distill_state,
)


def test_extract_crm_distill_features_k_top_crm_parity() -> None:
    """Channels for dthm_ls and dqn_ls above k_top_crm must match zeroed teacher inputs identically."""
    dev = torch.device("cpu")
    nz, nc = 16, 4
    rho = torch.full((nz, nc), 1.0, device=dev)
    thm = torch.full((nz, nc), 300.0, device=dev)
    qv = torch.full((nz, nc), 0.005, device=dev)
    qc = torch.zeros((nz, nc), device=dev)
    qi = torch.zeros((nz, nc), device=dev)
    qp = torch.zeros((nz, nc), device=dev)
    u = torch.zeros((nz, nc), device=dev)
    v = torch.zeros((nz, nc), device=dev)
    dz = torch.full((nz, nc), 500.0, device=dev)
    dthm = torch.randn((nz, nc), device=dev) * 1.0e-3
    dqn = torch.randn((nz, nc), device=dev) * 1.0e-6
    qr = torch.zeros((nz, nc), device=dev)
    s1 = torch.zeros((nc,), device=dev)
    k_top = 8

    dthm_z = dthm.clone(); dthm_z[k_top:] = 0.0
    dqn_z = dqn.clone(); dqn_z[k_top:] = 0.0
    x_stu, _, _ = extract_crm_distill_features(
        rho, thm, qv, qc, qi, qp, u, v, dz, dthm, dqn, qr,
        s1, s1, s1, s1, s1, s1, s1, 720.0, k_top_crm=k_top,
    )
    x_tea, _, _ = extract_crm_distill_features(
        rho, thm, qv, qc, qi, qp, u, v, dz, dthm_z, dqn_z, qr,
        s1, s1, s1, s1, s1, s1, s1, 720.0,
    )
    assert torch.allclose(x_stu, x_tea, atol=0.0, rtol=0.0), "Student/teacher features diverged above rigid lid!"


def test_rad_replay_nan_and_strat_filter_and_backward_compat() -> None:
    """GPURadReplayBuffer drops NaN/Inf rows, keeps OOD out of permanent reservoir, and stays 5-tuple by default."""
    dev = torch.device("cpu")
    nz = 8
    buf = GPURadReplayBuffer(capacity=1024, nz=nz, device=dev)
    b = 40
    x = torch.randn((b, buf.d_in), device=dev)
    cp = torch.ones((b, nz), device=dev) * 1000.0
    cs = torch.ones((b, 8), device=dev)
    tqr = torch.zeros((b, nz), device=dev)
    ts = torch.ones((b, 7), device=dev) * 200.0
    # Inject 2 NaN rows and 10 OOD rows
    x[0, 0] = float("nan")
    ts[1, 5] = float("inf")
    is_strat = torch.ones((b,), device=dev, dtype=torch.bool)
    is_strat[30:] = False

    buf.push(x, cp, cs, tqr, ts, is_strat=is_strat)
    assert buf.ring_size > 0
    assert torch.isfinite(buf.x[: buf.ring_size]).all()
    assert torch.isfinite(buf.tgt_s[: buf.ring_size]).all()
    # Every row admitted to the permanent reservoir MUST be spatially stratified (True)
    if buf.res_size > 0:
        assert bool(buf.is_strat[buf.ring_cap : buf.ring_cap + buf.res_size].all().item())
    # Default 5-tuple backward compat & 6-tuple with return_strat=True
    s5 = buf.sample(16)
    s6 = buf.sample(16, return_strat=True)
    assert len(s5) == 5 and len(s6) == 6 and s6[5].dtype == torch.bool


def test_lightning_dual_push_and_active_reservoir_no_holes() -> None:
    """Lightning all-sky reservoir rejects invalid rows and active reservoir front-packs accepted storms."""
    dev = torch.device("cpu")
    st = init_lightning_self_distill_state(device=dev)
    b = 32
    d_in = int(st.all_x.shape[1])
    x = torch.randn((b, d_in), device=dev)
    hit = torch.zeros((b,), device=dev)
    ccd = torch.zeros((b,), device=dev)
    fl = torch.zeros((b,), device=dev)
    gate = torch.ones((b,), device=dev)
    # Place 8 OOD rows (valid=0) at tail, matching _select_hybrid_teacher_indices layout
    valid = torch.ones((b,), device=dev)
    valid[-8:] = 0.0
    _push_all_lightning_dual(st, x, hit, ccd, valid, fl, gate)
    rc = max(int(st.all_x.shape[0]) // 2, 1)
    assert st.all_res_size > 0
    assert bool((st.all_valid[rc : rc + st.all_res_size] > 0.5).all().item())

    # Active storm reservoir growth with p_acc < 1 (simulating post-self-heal act_seen >> res_cap)
    cap_a = int(st.act_x.shape[0])
    rc_a = max(cap_a // 2, 1)
    res_a = cap_a - rc_a
    st.act_res_size_gpu = torch.zeros((), device=dev, dtype=torch.int64)
    st.act_res_ptr_gpu = torch.zeros((), device=dev, dtype=torch.int64)
    st.act_seen_gpu = torch.tensor(res_a * 20, device=dev, dtype=torch.int64)  # forces p_acc = 0.05
    k_top = 64
    for _ in range(5):
        _ring_push_masked_active(
            st,
            torch.randn((k_top, d_in), device=dev),
            torch.ones((k_top,), device=dev),
            torch.full((k_top,), 0.5, device=dev),
            torch.ones((k_top,), device=dev),
            torch.full((k_top,), 0.5, device=dev),
            torch.ones((k_top,), device=dev),
        )
    sz = int(st.act_res_size_gpu.item())
    assert sz > 0
    assert bool((st.act_valid[rc_a : rc_a + sz] > 0.5).all().item()), "Empty holes found in active storm reservoir!"


def test_restart_forcing_and_physics_signatures_extended_and_backward_compat() -> None:
    """Verify extended forcing detection, legacy 5-key compat, and skip-missing physics keys."""
    cfg_base = SimpleNamespace(
        co2_ppmv=284.3, ch4_ppmv=0.80825, n2o_ppmv=0.27302, cfc12eq_ppbv=0.0,
        co2_mode="constant", co2_scenario="obs_historical_noaa",
        ghg_mode="constant", ghg_scenario="",
        anthro_aerosol_scenario="constant_1850",
        enable_anthro_aerosols=True, enable_aerosol_rad_forcing=True,
        enable_volcanic_aerosols=False, volcanic_mode="", volcanic_so2_tg=0.0, sai_so2_tg_yr=0.0,
        solar_constant=1361.0, enable_solar_cycle=False, solar_mode="",
        obliquity_deg=23.44, eccentricity=0.0167, perihelion_deg=102.9, insolation_mode="",
        amip_sst_offset_k=0.0,
    )
    sig_full = _ossp_forcing_signature(cfg_base)
    assert not _is_ossp_forcing_shifted(sig_full, cfg_base)
    for attr, val in [
        ("n2o_ppmv", 0.34),
        ("co2_mode", "1pct_co2"),
        ("ghg_scenario", "constant_2014"),
        ("solar_constant", 1415.0),
        ("volcanic_so2_tg", 20.0),
    ]:
        cfg_mod = SimpleNamespace(**{**cfg_base.__dict__, attr: val})
        assert _is_ossp_forcing_shifted(sig_full, cfg_mod), f"Failed to detect {attr}={val}"

    # Legacy 5-key signature must NOT falsely trigger on new keys
    legacy = {
        "co2_ppmv": 284.3, "ch4_ppmv": 0.80825, "n2o_ppmv": 0.27302,
        "anthro_aerosol_scenario": "constant_1850", "amip_sst_offset_k": 0.0,
    }
    assert not _is_ossp_forcing_shifted(legacy, cfg_base)

    # _is_physics_shifted must ignore keys added after older checkpoint save
    assert _is_physics_shifted({"a": 1.0}, {"a": 1.0, "new_key": 2.0}) == []
    assert _is_physics_shifted({"a": 1.0}, {"a": 2.0, "new_key": 2.0}) == ["a"]


def test_crm_shadow_graph_ema_key_and_no_alias_clone() -> None:
    """Shadow CUDA Graph must key on use_ema_sh and clone shadow_metrics_gpu."""
    src = Path("src/aoba/crm_self_distill.py").read_text(encoding="utf-8")
    assert "use_ema_sh = (state.ema_net is not None) and (int(state.steps_seen) >= int(state.warmup_steps))" in src
    assert "bool(use_ema_sh)," in src
    assert "state.shadow_metrics_gpu = torch.where(_has_vm_any, res_sh[0], state.shadow_metrics_gpu).clone()" in src
    assert "state.shadow_metrics_gpu = res_sh[0].clone()" in src
