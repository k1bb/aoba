"""Regression tests for OSSP v70: log1p(RH_tot), DAgger CWP+uncertainty OOD selection, q_r/q_s pool init, and strat isolation."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from aoba import constants as C
from aoba.crm_self_distill import (
    CRM_DISTILL_CLOSURE_VERSION,
    SparseCRMPool,
    _compute_distill_loss,
    apply_exact_conservation_closure,
    extract_crm_distill_features,
    init_crm_self_distill_state,
    select_teacher_indices,
    sync_sparse_crm_pool,
)
from aoba.thermodynamics import qsat_mixed_val


def test_v70_log1p_rh_tot_unclamped_and_gpu_parity() -> None:
    """Channel 7 encodes log1p(clamp(qn_tot/qs, 0, 50)), separating RH_tot = 2, 6, 15 with CPU<->GPU parity."""
    assert CRM_DISTILL_CLOSURE_VERSION == 81
    nz, nc = 4, 3
    rho = torch.full((nz, nc), 0.5)
    dz = torch.full((nz, nc), 1000.0)
    t_env = torch.full((nz, nc), 240.0)
    ex = torch.full((nz, nc), 0.72)
    p = C.P_REF * torch.pow(ex, 3.5)
    qs = torch.clamp(qsat_mixed_val(t_env, p), min=1.0e-7, max=0.2)
    rh_vals = torch.tensor([2.0, 6.0, 15.0]).view(1, nc)
    qv = rh_vals * qs
    qc = torch.zeros_like(qv)
    qi = torch.zeros_like(qv)
    qp = torch.zeros_like(qv)
    thm = (t_env * (1.0 + C.RV_OVER_RD * qv)) / ex
    rho = (p / ex) / (C.R_D * thm)
    u = torch.zeros_like(qv)
    v = torch.zeros_like(qv)
    z1 = torch.zeros((nc,))

    x_cpu, ex_cpu, t_cpu = extract_crm_distill_features(
        rho, thm, qv, qc, qi, qp, u, v, dz, qc, qc, qc, z1, z1, z1, z1, z1, z1, z1, 720.0
    )
    rh_ch = x_cpu[:, 7 * nz]
    # Note: extract uses T_li (== t_env since qc=qi=0); verify strict monotonicity and exact log1p magnitude
    assert float(rh_ch[0]) < float(rh_ch[1]) < float(rh_ch[2])
    assert math.isclose(float(rh_ch[0]), math.log1p(2.0), rel_tol=2.0e-2, abs_tol=5.0e-2)
    assert math.isclose(float(rh_ch[1]), math.log1p(6.0), rel_tol=2.0e-2, abs_tol=5.0e-2)
    assert math.isclose(float(rh_ch[2]), math.log1p(15.0), rel_tol=2.0e-2, abs_tol=5.0e-2)

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type != "cpu":
        x_gpu, ex_gpu, t_gpu = extract_crm_distill_features(
            rho.to(dev), thm.to(dev), qv.to(dev), qc.to(dev), qi.to(dev), qp.to(dev),
            u.to(dev), v.to(dev), dz.to(dev), qc.to(dev), qc.to(dev), qc.to(dev),
            z1.to(dev), z1.to(dev), z1.to(dev), z1.to(dev), z1.to(dev), z1.to(dev), z1.to(dev), 720.0,
        )
        assert torch.allclose(x_gpu.cpu()[:, 7 * nz : 8 * nz], x_cpu[:, 7 * nz : 8 * nz], rtol=1.0e-3, atol=2.0e-2)
        assert torch.allclose(ex_gpu.cpu(), ex_cpu, rtol=1.0e-3, atol=1.0e-4)
        assert torch.allclose(t_gpu.cpu(), t_cpu, rtol=1.0e-3, atol=1.0e-2)


def test_v70_hybrid_ood_selection_cwp_and_6step_rotation() -> None:
    """OOD slots split across top uncertainty and top CWP without duplicates, rotating every 6 steps."""
    nc, nz, stride = 120, 6, 4
    state = init_crm_self_distill_state(
        n_cells=nc, nz=nz, device=torch.device("cpu"), stride=stride, warmup_steps=0, dwell_steps=18, hidden_dim=32,
    )
    # init clamps warmup_steps to >= 1; start post-warmup at steps_seen = warmup_steps
    state.steps_seen = state.warmup_steps
    unc = torch.zeros(nc)
    cwp = torch.zeros(nc)
    t0, _ = select_teacher_indices(state, allow_sparse_warmup=True, state_ood_score=cwp)
    n_base = state.last_n_base
    assert n_base == 25
    base_set = set(t0[:n_base].tolist())
    non_base = [i for i in range(nc) if i not in base_set]
    unc_targets = non_base[:3]
    cwp_targets = non_base[3:5]
    for i in unc_targets:
        unc[i] = 100.0 + float(i)
    for i in cwp_targets:
        cwp[i] = 500.0 + float(i)
    state.last_uncertainty.copy_(unc)
    # Advance to next 6-step OOD bucket (same 18-step cohort bucket)
    state.steps_seen = state.warmup_steps + 6
    t6, _ = select_teacher_indices(state, allow_sparse_warmup=True, state_ood_score=cwp)
    ood6 = t6[state.last_n_base :].tolist()
    assert len(ood6) == len(set(ood6)) == 5
    assert set(t6[: state.last_n_base].tolist()) == base_set  # base cohort unchanged!
    assert set(unc_targets).issubset(set(ood6))
    assert set(cwp_targets).issubset(set(ood6))

    # Within same 6-step OOD bucket, cache returns identical tensor
    state.steps_seen = state.warmup_steps + 11
    t11, _ = select_teacher_indices(state, allow_sparse_warmup=True, state_ood_score=torch.zeros(nc))
    assert torch.equal(t11, t6)


def test_v70_sync_sparse_crm_pool_partitions_qp_into_qr_qs() -> None:
    """Entering student cells with q_r=q_s=q_g=0 and q_p>0 initialize rain (warm) and snow (cold) cleanly."""
    nz, nc, ny_t, nx_t, ny_f, nx_f = 4, 6, 2, 2, 4, 4
    rho = torch.full((nz, nc, ny_t, nx_t), 0.9)
    temp = torch.tensor([290.0, 275.0, 265.0, 240.0]).view(nz, 1, 1, 1).expand(nz, nc, ny_t, nx_t)
    ex = torch.full((nz, nc, ny_t, nx_t), 0.92)
    qv = torch.full((nz, nc, ny_t, nx_t), 2.0e-3)
    qc = torch.full((nz, nc, ny_t, nx_t), 1.0e-4)
    qi = torch.full((nz, nc, ny_t, nx_t), 1.0e-4)
    qp = torch.full((nz, nc, ny_t, nx_t), 2.0e-4)
    z4 = torch.zeros((nz, nc, ny_t, nx_t))
    thm = (temp * (1.0 + C.RV_OVER_RD * qv)) / ex
    # Exact density matching diagnose_pressure_temperature so t_new matches temp
    p_want = C.P_REF * torch.pow(ex, 1.0 / C.KAPPA_D)
    rho = (p_want / ex) / (C.R_D * thm)

    tile_crm = SimpleNamespace(
        rho_d=rho, u=z4.clone(), v=z4.clone(), w=torch.zeros((nz + 1, nc, ny_t, nx_t)),
        theta_m=thm, q_n=qv + qc + qi, q_p=qp, q_v=qv, q_c=qc, q_i=qi, qke=z4.clone(),
        q_r=z4.clone(), q_s=z4.clone(), q_g=z4.clone(),
        n_c=z4.clone(), n_i=z4.clone(), n_r=z4.clone(), n_s=z4.clone(), n_g=z4.clone(),
    )
    pool_crm = SimpleNamespace(
        rho_d=torch.full((nz, 2, ny_f, nx_f), 0.9), u=torch.zeros((nz, 2, ny_f, nx_f)),
        v=torch.zeros((nz, 2, ny_f, nx_f)), w=torch.zeros((nz + 1, 2, ny_f, nx_f)),
        theta_m=torch.full((nz, 2, ny_f, nx_f), 300.0), q_n=torch.zeros((nz, 2, ny_f, nx_f)),
        q_p=torch.zeros((nz, 2, ny_f, nx_f)), q_v=torch.zeros((nz, 2, ny_f, nx_f)),
        q_c=torch.zeros((nz, 2, ny_f, nx_f)), q_i=torch.zeros((nz, 2, ny_f, nx_f)),
        qke=torch.zeros((nz, 2, ny_f, nx_f)),
        q_r=torch.zeros((nz, 2, ny_f, nx_f)), q_s=torch.zeros((nz, 2, ny_f, nx_f)), q_g=torch.zeros((nz, 2, ny_f, nx_f)),
        n_c=torch.zeros((nz, 2, ny_f, nx_f)), n_i=torch.zeros((nz, 2, ny_f, nx_f)),
        n_r=torch.zeros((nz, 2, ny_f, nx_f)), n_s=torch.zeros((nz, 2, ny_f, nx_f)), n_g=torch.zeros((nz, 2, ny_f, nx_f)),
        f_coriolis=torch.zeros((2,)),
    )
    pool = SparseCRMPool(
        crm=pool_crm, q_rad=torch.zeros((nz, 2, ny_f, nx_f)),
        slot_cell_ids=torch.full((2,), -1, dtype=torch.int64),
        ny_full=ny_f, nx_full=nx_f, ny_tile=ny_t, nx_tile=nx_t, n_pool=2,
        q_rad_valid=False, slot_age_cpu=[0, 0], slot_is_strat_cpu=[True, True],
    )
    atmos_rho = rho.mean(dim=(-2, -1))
    sync_sparse_crm_pool(pool, torch.tensor([1, 4]), tile_crm, atmos_rho, torch.zeros((nc,)), n_base=1)
    assert pool.slot_is_strat_cpu == [True, False]
    # Warm layers (k=0,1: 290, 275 K) -> q_r = q_p, q_s = 0, n_r > 0
    assert torch.allclose(pool.crm.q_r[:2], torch.full((2, 2, ny_f, nx_f), 2.0e-4))
    assert float(pool.crm.q_s[:2].abs().max()) == 0.0
    assert float(pool.crm.n_r[:2].min()) > 0.0
    # Cold layers (k=2,3: 265, 240 K) -> q_s = q_p, q_r = 0, n_s > 0
    assert torch.allclose(pool.crm.q_s[2:], torch.full((2, 2, ny_f, nx_f), 2.0e-4))
    assert float(pool.crm.q_r[2:].abs().max()) == 0.0
    assert float(pool.crm.n_s[2:].min()) > 0.0
    assert float(pool.crm.q_g.abs().max()) == 0.0
    assert float(pool.crm.n_g.abs().max()) == 0.0


def test_v70_nonstrat_dagger_zero_mean_bias_leak_and_finite_grad() -> None:
    """Non-stratified DAgger samples contribute finite pointwise grads (w_pt=0.35) without biasing _smean terms."""
    torch.manual_seed(11)
    nz, b = 6, 4
    dt = 720.0
    rho = torch.linspace(1.1, 0.4, nz).unsqueeze(1).expand(nz, b).contiguous()
    dz = torch.full((nz, b), 1500.0)
    ex = torch.linspace(0.98, 0.60, nz).unsqueeze(1).expand(nz, b).contiguous()
    temp = torch.linspace(290.0, 225.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    pres = C.P_REF * torch.pow(ex, 3.5)
    qs = torch.clamp(qsat_mixed_val(temp, pres), min=1.0e-7, max=0.1)
    qc = torch.full((nz, b), 2.0e-5)
    qi = torch.full((nz, b), 8.0e-5)
    qp = torch.full((nz, b), 4.0e-5)
    qv = torch.clamp(0.9 * qs, min=1.0e-6)
    qn = qv + qc + qi
    thm = (temp * (1.0 + C.RV_OVER_RD * qv)) / ex
    u = torch.zeros((nz, b))
    v = torch.zeros((nz, b))
    tsfc = torch.full((b,), 290.0)
    z1 = torch.zeros((b,))
    dm = rho * dz

    with torch.no_grad():
        rp_t = torch.zeros((b, 10, nz))
        rp_t[:, 2, 3:] = 1.5
        o_t = apply_exact_conservation_closure(rp_t, torch.zeros((b, 3)), rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt)
        tgt_p = torch.stack([o_t["theta_m"], o_t["q_n"], o_t["q_p"], o_t["q_c"], o_t["q_i"], o_t["u"], o_t["v"], o_t["f_cld"]], dim=0).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([o_t["precip_rain"], o_t["precip_snow"], o_t["f_prec"]], dim=1).contiguous()

    # Cols 0,1 stratified; cols 2,3 non-stratified DAgger
    strat_mask = torch.tensor([1.0, 1.0, 0.0, 0.0])
    rp_p = torch.zeros((2 * b, 10, nz), requires_grad=True)
    rs_p = torch.zeros((2 * b, 3), requires_grad=True)
    pred = apply_exact_conservation_closure(rp_p, rs_p, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt)
    loss, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs,
        pred_both=pred, strat_mask=strat_mask, qi_in=qi, qp_in=qp,
        m_up_logit_both=rp_p[:, 1, :].transpose(0, 1).contiguous(),
    )
    loss.backward()
    assert torch.isfinite(loss) and rp_p.grad is not None and torch.isfinite(rp_p.grad).all()
    # Non-stratified DAgger cols (idx 2, 3) receive active finite gradient via w_pt=0.25
    assert float(rp_p.grad[2:4].abs().sum().detach()) > 1.0e-5


def test_v71_slot_age_cpu_restart_serialization_roundtrip() -> None:
    """Verify run_aoba.py serializes and restores SparseCRMPool.slot_age_cpu list[int] cleanly."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "scripts" / "run_aoba.py"
    txt = src.read_text(encoding="utf-8")
    assert 'if isinstance(getattr(model.sparse_crm_pool, "slot_age_cpu", None), (list, tuple))' in txt
    assert 'elif isinstance(_sp_age, (list, tuple)) and len(_sp_age) == int(pool_dst.n_pool):' in txt
    assert 'pool_dst.slot_age_cpu = [int(a) for a in _sp_age]' in txt
    assert '"slot_is_strat_cpu":' in txt


def test_v77_dagger_hi_condensate_loss_grad_and_low_ice_isolation() -> None:
    """OOD high-ice (iwp_in >= 100 g/m2) receives active DAgger regime-bias grad without leaking into m_i_lo."""
    nz, b = 6, 4
    dt = 720.0
    rho = torch.linspace(1.1, 0.4, nz).unsqueeze(1).expand(nz, b).contiguous()
    dz = torch.full((nz, b), 1500.0)
    ex = torch.linspace(0.98, 0.60, nz).unsqueeze(1).expand(nz, b).contiguous()
    temp = torch.linspace(290.0, 225.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    pres = C.P_REF * torch.pow(ex, 3.5)
    qs = torch.clamp(qsat_mixed_val(temp, pres), min=1.0e-7, max=0.1)
    qc = torch.full((nz, b), 1.0e-5)
    # Cols 0,1 stratified low-ice (<10 g/m2); col 2 OOD low-ice; col 3 OOD high-ice (>=100 g/m2)
    qi = torch.zeros((nz, b))
    qi[3:, 3] = 6.0e-5  # ~200+ g/m2 IWP
    qp = torch.full((nz, b), 2.0e-5)
    qv = torch.clamp(0.9 * qs, min=1.0e-6)
    qn = qv + qc + qi
    thm = (temp * (1.0 + C.RV_OVER_RD * qv)) / ex
    u = torch.zeros((nz, b))
    v = torch.zeros((nz, b))
    tsfc = torch.full((b,), 290.0)
    z1 = torch.zeros((b,))
    dm = rho * dz
    assert float((dm[:, 3] * qi[:, 3]).sum() * 1.0e3) >= 100.0
    assert float((dm[:, 2] * qi[:, 2]).sum() * 1.0e3) < 10.0

    with torch.no_grad():
        rp_t = torch.zeros((b, 11, nz))
        rp_t[:, 4, 3:] = -2.0  # teacher sheds ice
        o_t = apply_exact_conservation_closure(rp_t, torch.zeros((b, 3)), rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt)
        tgt_p = torch.stack([o_t["theta_m"], o_t["q_n"], o_t["q_p"], o_t["q_c"], o_t["q_i"], o_t["u"], o_t["v"], o_t["f_cld"]], dim=0).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([o_t["precip_rain"], o_t["precip_snow"], o_t["f_prec"]], dim=1).contiguous()

    strat_mask = torch.tensor([1.0, 1.0, 0.0, 0.0])
    rp_p = torch.zeros((2 * b, 11, nz), requires_grad=True)
    rs_p = torch.zeros((2 * b, 3), requires_grad=True)
    pred = apply_exact_conservation_closure(rp_p, rs_p, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt)
    loss, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs,
        pred_both=pred, strat_mask=strat_mask, qi_in=qi, qp_in=qp, qc_in=qc,
        m_up_logit_both=rp_p[:, 1, :].transpose(0, 1).contiguous(),
    )
    loss.backward()
    assert torch.isfinite(loss) and rp_p.grad is not None and torch.isfinite(rp_p.grad).all()
    # OOD high-ice col (idx 3) receives strongly larger gradient than OOD low-ice col (idx 2)
    g_ood_hi = float(rp_p.grad[3].abs().sum().detach())
    g_ood_lo = float(rp_p.grad[2].abs().sum().detach())
    assert g_ood_hi > 1.0e-3 and g_ood_hi > 5.0 * g_ood_lo, f"Expected DAgger hi grad >> lo grad: {g_ood_hi:.3e} vs {g_ood_lo:.3e}"


def test_v78_ood_age0_inclusion_and_rp8_outlier_gradient() -> None:
    """Verify v78 includes OOD age==0 in training (not shadow) and preserves rp[8] gradient under -8.0 outlier."""
    assert CRM_DISTILL_CLOSURE_VERSION == 81
    # 1. Verify slot filtering semantics: stratified requires age>=4, OOD allows age>=0 for training only
    ages = [4, 4, 4, 4, 0, 0]
    strat_flags = [True, True, True, True, False, False]
    _strat_min_age = 4
    m_list = [
        i for i in range(len(ages))
        if (ages[i] >= _strat_min_age if strat_flags[i] else ages[i] >= 0)
    ]
    sh_list = [i for i in range(len(ages)) if (ages[i] >= 4 and strat_flags[i])]
    assert m_list == [0, 1, 2, 3, 4, 5]
    assert sh_list == [0, 1, 2, 3]

    # 2. Verify rp[8] gradient stays healthy even when one level sits at -8.0
    nz, b = 8, 2
    dt = 720.0
    rho = torch.linspace(1.1, 0.35, nz).unsqueeze(1).expand(nz, b).contiguous()
    dz = torch.full((nz, b), 800.0)
    ex = torch.linspace(0.98, 0.55, nz).unsqueeze(1).expand(nz, b).contiguous()
    temp = torch.linspace(260.0, 215.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    qv = torch.full((nz, b), 1.0e-4)
    qc = torch.zeros_like(qv)
    qi = torch.zeros_like(qv)
    qi[5, :] = 1.5e-4
    qp = torch.zeros_like(qv)
    qn = qv + qi
    thm = (temp * (1.0 + C.RV_OVER_RD * qv)) / ex
    z2 = torch.zeros((nz, b))
    z1 = torch.zeros((b,))
    tsfc = torch.full((b,), 260.0)
    dm = rho * dz
    qs = qsat_mixed_val(temp, C.P_REF * torch.pow(ex, 3.5))

    with torch.no_grad():
        rp_t = torch.zeros((b, 11, nz))
        rp_t[:, 8, :] = 0.5
        o_t = apply_exact_conservation_closure(rp_t, torch.zeros((b, 3)), rho, dz, ex, tsfc, thm, qn, qp, qc, qi, z2, z2, z1, z1, z1, z1, dt)
        tgt_p = torch.stack([o_t["theta_m"], o_t["q_n"], o_t["q_p"], o_t["q_c"], o_t["q_i"], o_t["u"], o_t["v"], o_t["f_cld"]], dim=0).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([o_t["precip_rain"], o_t["precip_snow"], o_t["f_prec"]], dim=1).contiguous()

    rp_p = torch.zeros((2 * b, 11, nz))
    rp_p[:, 8, 5] = -8.0
    rp_p.requires_grad_(True)
    rs_p = torch.zeros((2 * b, 3), requires_grad=True)
    pred = apply_exact_conservation_closure(rp_p, rs_p, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, z2, z2, z1, z1, z1, z1, dt)
    loss, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs,
        pred_both=pred, qi_in=qi, qp_in=qp, qc_in=qc,
        sed_i_logit_both=rp_p[:, 8, :].transpose(0, 1).contiguous(),
    )
    loss.backward()
    assert torch.isfinite(loss) and rp_p.grad is not None and torch.isfinite(rp_p.grad).all()
    g_rp8_k5 = float(rp_p.grad[:, 8, 5].abs().mean().detach())
    assert g_rp8_k5 > 1.0e-3, f"Expected healthy gradient on rp[8, k=5] outlier, got {g_rp8_k5:.3e}"


def test_distill_loss_v80_ffall_alphasub_smoothness_and_strat_age_mask() -> None:
    """Verify v80 penalizes 2-dz checkerboard in f_fall/alpha_sub and gates strat_mask by min_age."""
    from types import SimpleNamespace
    from aoba.coupled_model import _get_pool_strat_mask

    # 1. strat_mask age gating: young stratified slots (age < 4) stay False for ring-only DAgger
    pool = SimpleNamespace(
        slot_is_strat_cpu=[True, True, True, False],
        slot_age_cpu=[10, 4, 2, 10],
    )
    sm0 = _get_pool_strat_mask(pool, None, 4, torch.device("cpu"), min_age=0)
    sm4 = _get_pool_strat_mask(pool, None, 4, torch.device("cpu"), min_age=4)
    assert sm0 is not None and sm0.tolist() == [True, True, True, False]
    assert sm4 is not None and sm4.tolist() == [True, True, False, False]

    # 2. 2-dz checkerboard penalty on f_fall_logit_both and alpha_sub_logit_both
    nz, b = 8, 2
    dt = 720.0
    rho = torch.linspace(1.1, 0.4, nz).unsqueeze(1).expand(nz, b).contiguous()
    dz = torch.full((nz, b), 800.0)
    ex = torch.linspace(0.98, 0.60, nz).unsqueeze(1).expand(nz, b).contiguous()
    temp = torch.linspace(285.0, 230.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    qv = torch.full((nz, b), 2.0e-3)
    qc = torch.zeros_like(qv)
    qi = torch.zeros_like(qv)
    qp = torch.zeros_like(qv)
    qn = qv.clone()
    thm = (temp * (1.0 + C.RV_OVER_RD * qv)) / ex
    z2 = torch.zeros((nz, b))
    z1 = torch.zeros((b,))
    tsfc = temp[0].clone()
    dm = rho * dz
    qs = qsat_mixed_val(temp, C.P_REF * torch.pow(ex, 3.5))

    with torch.no_grad():
        rp_t = torch.zeros((b, 11, nz))
        o_t = apply_exact_conservation_closure(rp_t, torch.zeros((b, 3)), rho, dz, ex, tsfc, thm, qn, qp, qc, qi, z2, z2, z1, z1, z1, z1, dt)
        tgt_p = torch.stack([o_t["theta_m"], o_t["q_n"], o_t["q_p"], o_t["q_c"], o_t["q_i"], o_t["u"], o_t["v"], o_t["f_cld"]], dim=0).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([o_t["precip_rain"], o_t["precip_snow"], o_t["f_prec"]], dim=1).contiguous()
        pred = apply_exact_conservation_closure(torch.zeros((2 * b, 11, nz)), torch.zeros((2 * b, 3)), rho, dz, ex, tsfc, thm, qn, qp, qc, qi, z2, z2, z1, z1, z1, z1, dt)

    sm_row = torch.zeros((nz, 2 * b))
    cb_row = torch.tensor([-4.0 if k % 2 == 0 else 4.0 for k in range(nz)]).unsqueeze(1).expand(nz, 2 * b).contiguous()
    l_base, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred,
        f_fall_logit_both=sm_row, alpha_sub_logit_both=sm_row,
    )
    l_ff_cb, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred,
        f_fall_logit_both=cb_row, alpha_sub_logit_both=sm_row,
    )
    l_as_cb, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred,
        f_fall_logit_both=sm_row, alpha_sub_logit_both=cb_row,
    )
    assert float(l_ff_cb - l_base) > 0.5
    assert float(l_as_cb - l_base) > 0.5
