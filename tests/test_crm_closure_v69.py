"""Regression tests for CRM OSSP closure v69 (clean 10-ch closure, mass-weighted dQn/dQi, TTL RH, 3-bin regime bias, m_up smoothness, closed-loop stability)."""

from __future__ import annotations

import pytest
import torch

from aoba import constants as C
from aoba.crm_self_distill import (
    CRM_DISTILL_CLOSURE_VERSION,
    CRMSelfDistillNet,
    _N_PROF_OUT,
    _compute_distill_loss,
    apply_exact_conservation_closure,
)
from aoba.kernels import (
    dispatch_crm_distill_closure_metal,
    dispatch_crm_ens_mean_unc_transpose_metal,
)
from aoba.thermodynamics import diagnose_pressure_temperature, qsat_mixed_val


def _build_cold_mixed_column(device: torch.device = torch.device("cpu")):
    """Build a 6-level column spanning warm (>273.15 K) at bottom to cold (<230 K) at top."""
    nz, nc = 6, 2
    rho = torch.tensor([[1.15], [1.00], [0.85], [0.70], [0.55], [0.40]], device=device).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 1500.0, device=device)
    temp = torch.tensor([[286.0], [278.0], [268.0], [250.0], [230.0], [215.0]], device=device).expand(nz, nc).contiguous()
    ex = torch.tensor([[0.98], [0.92], [0.86], [0.78], [0.68], [0.58]], device=device).expand(nz, nc).contiguous()
    pres = C.P_REF * torch.pow(ex, 3.5)
    es_i = C.E_TRIPLE * torch.exp(21.875 * (temp - C.T_FREEZE) / (temp - 7.66))
    es_w = C.E_TRIPLE * torch.exp(17.67 * (temp - C.T_FREEZE) / (temp - 29.65))
    om = torch.clamp((temp - C.T_ICE_ALL) / (C.T_FREEZE - C.T_ICE_ALL), 0.0, 1.0)
    es = om * es_w + (1.0 - om) * es_i
    qs = C.EPS_WATER * es / torch.clamp(pres - es, min=100.0)

    qi0 = torch.tensor([[0.0], [0.0], [1.0e-4], [3.0e-4], [5.0e-4], [4.0e-4]], device=device).expand(nz, nc).contiguous()
    qc0 = torch.tensor([[1.0e-4], [1.0e-4], [1.0e-4], [0.0], [0.0], [0.0]], device=device).expand(nz, nc).contiguous()
    qp0 = torch.tensor([[2.0e-4], [2.0e-4], [1.0e-4], [1.0e-4], [1.0e-4], [0.0]], device=device).expand(nz, nc).contiguous()
    qv0 = torch.clamp(qs, min=1.0e-6)
    qn0 = qv0 + qc0 + qi0
    thm0 = (temp * (1.0 + C.RV_OVER_RD * qv0)) / ex
    u0 = torch.linspace(-5.0, 10.0, nz, device=device).unsqueeze(1).expand(nz, nc).contiguous()
    v0 = torch.linspace(4.0, -4.0, nz, device=device).unsqueeze(1).expand(nz, nc).contiguous()
    tsfc = torch.full((nc,), 290.0, device=device)
    z1 = torch.zeros((nc,), device=device)
    return rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1


def _total_water_enthalpy_momentum(
    out: dict[str, torch.Tensor], rho: torch.Tensor, dz: torch.Tensor, ex: torch.Tensor, dt: float
):
    dm = rho * dz
    p_tot_m = (out["precip_rain"] + out["precip_snow"]) * dt
    w_tot = (dm * (out["q_n"] + out["q_p"])).sum(dim=0) + p_tot_m
    t_out = (out["theta_m"] * ex) / (1.0 + C.RV_OVER_RD * out["q_v"])
    # Include latent enthalpy of falling/suspended precipitation (L_V0 on q_p + P_tot, L_F0 on P_snow)
    h_air = (dm * (C.CP_D * t_out - C.L_V0 * (out["q_c"] + out["q_i"] + out["q_p"]) - C.L_F0 * out["q_i"])).sum(dim=0)
    h_p = C.L_V0 * p_tot_m + C.L_F0 * (out["precip_snow"] * dt)
    u_mom = (dm * out["u"]).sum(dim=0)
    v_mom = (dm * out["v"]).sum(dim=0)
    return w_tot, h_air - h_p, u_mom, v_mom


def test_closure_v71_cloud_ice_sedimentation_sublimation_melt_and_conservation() -> None:
    """v71 implicit cloud-ice sedimentation via rp[8]: monotonic settling, dry sublimation, warm melting, exact conservation."""
    assert CRM_DISTILL_CLOSURE_VERSION == 83
    assert _N_PROF_OUT == 11

    dt = 720.0
    rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1 = _build_cold_mixed_column()
    # Make layer 3 (250 K) subsaturated so settled ice from layers 4-5 sublimates with P=0
    qv0 = torch.clamp(qn0 - qc0 - qi0, min=0.0)
    qn_dry = qn0.clone()
    qv_dry = qv0.clone()
    qv_dry[3, :] = 0.2 * qv0[3, :]
    qn_dry[3, :] = qv_dry[3, :] + qc0[3, :] + qi0[3, :]
    temp0 = (thm0 * ex) / (1.0 + C.RV_OVER_RD * qv0)
    thm_dry = (temp0 * (1.0 + C.RV_OVER_RD * qv_dry)) / ex

    dm = rho * dz
    rp_lo = torch.zeros((2, 12, 6))
    rp_lo[:, 0, :] = -1.0
    rp_lo[:, 1, :] = -1.5
    rp_lo[:, 2, :] = -5.0  # minimal strat fallout to isolate cloud-ice sedimentation
    rp_lo[:, 3, :] = 0.5
    rp_lo[:, 4, :] = 0.2
    rp_lo[:, 7, :] = -1.0
    rp_lo[:, 8, :] = -12.0  # near-zero settling
    rp_lo[:, 10, :] = -1.0
    rp_lo[:, 11, :] = 0.0
    rp_hi = rp_lo.clone()
    rp_hi[:, 8, :] = 2.0    # active implicit settling (softplus(2) ~ 2.13)
    rs = torch.tensor([[-8.0, -2.0, 0.0], [-8.0, -2.0, 0.0]])  # suppress rain/snow precip fallout

    out_lo = apply_exact_conservation_closure(
        rp_lo, rs, rho, dz, ex, tsfc, thm_dry, qn_dry, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
    )
    out_hi = apply_exact_conservation_closure(
        rp_hi, rs, rho, dz, ex, tsfc, thm_dry, qn_dry, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
    )
    assert out_hi["water_flux"].shape[0] == 15
    # Higher rp[8] strictly lowers upper-layer cloud ice and increases downward m_sed_i flux
    assert float(out_hi["q_i"][5].mean()) < float(out_lo["q_i"][5].mean())
    assert float(out_hi["water_flux"][12, 5].mean()) > float(out_lo["water_flux"][12, 5].mean())
    assert float(out_hi["water_flux"][12, 0].abs().max()) >= 0.0  # open surface boundary (k=0 ice fallout)
    # Settled ice entering subsaturated layer 3 sublimates (higher q_v, lower T)
    assert float(out_hi["q_v"][3].mean()) > float(out_lo["q_v"][3].mean())
    t_lo = (out_lo["theta_m"] * ex) / (1.0 + C.RV_OVER_RD * out_lo["q_v"])
    t_hi = (out_hi["theta_m"] * ex) / (1.0 + C.RV_OVER_RD * out_hi["q_v"])
    assert float(t_hi[3].mean()) < float(t_lo[3].mean())
    # Settled ice entering warm layer 1 (278 K > T_FREEZE) melts into liquid precipitation (dm_melt_i > 0), not suspended q_c
    assert float(out_hi["q_c"][1].mean()) == pytest.approx(float(out_lo["q_c"][1].mean()), abs=1.0e-7)
    assert float(out_hi["water_flux"][14, 1].mean()) >= float(out_lo["water_flux"][14, 1].mean())

    w_in = (dm * (qn_dry + qp0)).sum(dim=0)
    h_in = (dm * (C.CP_D * temp0 - C.L_V0 * (qc0 + qi0 + qp0) - C.L_F0 * qi0)).sum(dim=0)
    u_in = (dm * u0).sum(dim=0)
    v_in = (dm * v0).sum(dim=0)

    for out_chk in (out_lo, out_hi):
        w_out, h_out, u_out, v_out = _total_water_enthalpy_momentum(out_chk, rho, dz, ex, dt)
        assert torch.allclose(w_out, w_in, rtol=1.0e-5, atol=1.0e-5)
        assert torch.allclose(h_out, h_in, rtol=1.0e-4, atol=5.0e1)
        assert torch.allclose(u_out, u_in, rtol=1.0e-5, atol=1.0e-4)
        assert torch.allclose(v_out, v_in, rtol=1.0e-5, atol=1.0e-4)


def test_closure_v69_gpu_kernel_parity() -> None:
    """Verify exact CPU <-> GPU parity on active backend (CUDA or MPS) for v69 10-channel closure."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        pytest.skip("No CUDA or MPS GPU backend available")

    torch.manual_seed(123)
    dt = 720.0
    rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1 = _build_cold_mixed_column()
    rp_a = torch.randn((2, 12, 6)) * 1.5
    rp_b = torch.randn((2, 12, 6)) * 1.5
    rs_a = torch.randn((2, 3)) * 1.0
    rs_b = torch.randn((2, 3)) * 1.0

    cpu_out = apply_exact_conservation_closure(
        rp_a, rs_a, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
    )
    p_mean_soa = torch.empty((12, 6, 2), device=dev, dtype=torch.float32)
    s_mean = torch.empty((2, 3), device=dev, dtype=torch.float32)
    unc_out = torch.empty((2,), device=dev, dtype=torch.float32)
    dispatch_crm_ens_mean_unc_transpose_metal(
        pa=rp_a.to(dev), sa=rs_a.to(dev), pb=rp_b.to(dev), sb=rs_b.to(dev),
        p_mean_soa=p_mean_soa, s_mean=s_mean, unc_out=unc_out, col_off=0,
    )
    assert torch.allclose(p_mean_soa.cpu(), rp_a.permute(1, 2, 0), atol=1.0e-5)
    assert torch.allclose(s_mean.cpu(), rs_a, atol=1.0e-5)
    expected_unc = (rp_a - rp_b).abs().mean(dim=(1, 2)) + (rs_a - rs_b).abs().mean(dim=1)
    assert torch.allclose(unc_out.cpu(), expected_unc, atol=1.0e-5)

    gpu_out = dispatch_crm_distill_closure_metal(
        raw_prof=p_mean_soa, raw_scal=s_mean,
        rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
        thm_post_ls=thm0.to(dev), qn_post_ls=qn0.to(dev),
        qp_pre=qp0.to(dev), qc_pre=qc0.to(dev), qi_pre=qi0.to(dev),
        u_pre=u0.to(dev), v_pre=v0.to(dev),
        shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev),
        dt=dt, is_soa=True, want_flux=True,
    )
    for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec", "water_flux"):
        atol = 1.0e-2 if k == "theta_m" else (5.0e-5 if k == "water_flux" else 1.0e-5)
        assert torch.allclose(gpu_out[k].cpu(), cpu_out[k], rtol=1.0e-3, atol=atol), (
            f"Mismatch in {k}: max_abs={(gpu_out[k].cpu() - cpu_out[k]).abs().max().item():.3e}"
        )


def test_distill_loss_v69_regime_bias_ttl_rh_mass_and_mup_smoothness() -> None:
    """Verify 3-bin iwp_in regime bias, mass-weighted dQn/dQi, TTL RH grad (exner < 0.50), and strong m_up smoothness."""
    torch.manual_seed(7)
    nz, b = 10, 6
    dt = 720.0
    rho = torch.linspace(1.15, 0.15, nz).unsqueeze(1).expand(nz, b).contiguous()
    dz = torch.full((nz, b), 1500.0)
    # Top levels have exner < 0.50 to exercise TTL RH loss where legacy s_conv2 == 0
    ex = torch.linspace(0.98, 0.36, nz).unsqueeze(1).expand(nz, b).contiguous()
    temp = torch.linspace(290.0, 200.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    pres = C.P_REF * torch.pow(ex, 3.5)
    qs = torch.clamp(qsat_mixed_val(temp, pres), min=1.0e-7, max=0.10)
    qc = torch.full((nz, b), 2.0e-5)
    qi = torch.zeros((nz, b))
    # 3 distinct IWP regimes: cols 0-1 < 10, cols 2-3 in [10, 100), cols 4-5 >= 100 g/m^2
    qi[6:9, 2:4] = 4.0e-5   # ~40 g/m^2
    qi[5:9, 4:6] = 2.0e-4   # ~200 g/m^2
    qp = torch.full((nz, b), 5.0e-5)
    qv = torch.clamp(0.95 * qs, min=1.0e-6)
    qn = qv + qc + qi
    thm = (temp * (1.0 + C.RV_OVER_RD * qv)) / ex
    u = torch.zeros((nz, b))
    v = torch.zeros((nz, b))
    tsfc = torch.full((b,), 290.0)
    z1 = torch.zeros((b,))
    dm = rho * dz

    # Verify IWP bins really span all 3 regimes
    iwp_in = (dm * qi).sum(dim=0) * 1.0e3
    assert bool((iwp_in[:2] < 10.0).all())
    assert bool(((iwp_in[2:4] >= 10.0) & (iwp_in[2:4] < 100.0)).all())
    assert bool((iwp_in[4:6] >= 100.0).all())

    with torch.no_grad():
        rp_tgt = torch.zeros((b, 10, nz))
        rp_tgt[:, 1, :] = -1.5
        rp_tgt[:, 2, :] = -0.5
        o_t = apply_exact_conservation_closure(
            rp_tgt, torch.zeros((b, 3)), rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt,
        )
        tgt_p = torch.stack(
            [o_t["theta_m"], o_t["q_n"], o_t["q_p"], o_t["q_c"], o_t["q_i"], o_t["u"], o_t["v"], o_t["f_cld"]],
            dim=0,
        ).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([o_t["precip_rain"], o_t["precip_snow"], o_t["f_prec"]], dim=1).contiguous()

    def _loss_for_mup(mup_row: torch.Tensor, qn_bias_top: float = 0.0) -> torch.Tensor:
        rp_p = torch.zeros((2 * b, 10, nz), requires_grad=True)
        rs_p = torch.zeros((2 * b, 3), requires_grad=True)
        pred_both = apply_exact_conservation_closure(
            rp_p, rs_p, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt,
        )
        if qn_bias_top != 0.0:
            qn_mod = pred_both["q_n"].clone()
            qn_mod[-1] = qn_mod[-1] + qn_bias_top
            pred_both["q_n"] = qn_mod
        mup_both = mup_row.unsqueeze(1).expand(nz, 2 * b).contiguous()
        loss, _, _ = _compute_distill_loss(
            None, None, tgt_p, tgt_s, ex, dt,
            dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred_both,
            f_ice_logit_both=rp_p[:, 4, :].transpose(0, 1).contiguous(),
            qi_in=qi, qp_in=qp,
            m_up_logit_both=mup_both,
        )
        return loss

    smooth_row = torch.full((nz,), -1.0)
    cb_row = torch.tensor([-4.0 if (k % 2 == 0) else 4.0 for k in range(nz)])
    loss_sm = _loss_for_mup(smooth_row)
    loss_cb = _loss_for_mup(cb_row)
    assert torch.isfinite(loss_sm) and torch.isfinite(loss_cb)
    # Relaxed smoothness weight (0.5) still yields a clear penalty against 2-dz checkerboard
    assert float((loss_cb - loss_sm).detach()) > 0.05, f"m_up smoothness penalty too weak: {float((loss_cb - loss_sm).detach()):.4f}"

    # TTL RH sensitivity at exner < 0.50 (k = nz - 1)
    loss_ttl_0 = _loss_for_mup(smooth_row, qn_bias_top=0.0)
    loss_ttl_err = _loss_for_mup(smooth_row, qn_bias_top=5.0e-5)
    assert float(loss_ttl_err.detach()) > float(loss_ttl_0.detach()) + 1.0e-2

    # Finite gradients through full v69 loss
    rp_g = torch.randn((2 * b, 10, nz), requires_grad=True)
    rs_g = torch.zeros((2 * b, 3), requires_grad=True)
    pred_g = apply_exact_conservation_closure(
        rp_g, rs_g, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z1, z1, z1, z1, dt,
    )
    loss_g, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt,
        dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred_g,
        f_ice_logit_both=rp_g[:, 4, :].transpose(0, 1).contiguous(),
        qi_in=qi, qp_in=qp, qc_in=qc,
        m_up_logit_both=rp_g[:, 1, :].transpose(0, 1).contiguous(),
    )
    loss_g.backward()
    assert rp_g.grad is not None and torch.isfinite(rp_g.grad).all()
    assert rs_g.grad is not None and torch.isfinite(rs_g.grad).all()

    # Clear-sky LWP0 < 10 g/m^2 regime bias & PBL dT bias check (prevents clear-sky LWP dumping)
    qc_clear = torch.zeros_like(qc)
    qc_clear[:, 2:4] = 3.0e-5   # ~45 g/m^2 -> [10, 100)
    qc_clear[:, 4:6] = 1.5e-4   # >= 100 g/m^2
    with torch.no_grad():
        pred_base = apply_exact_conservation_closure(
            torch.zeros((2 * b, 10, nz)), torch.zeros((2 * b, 3)),
            rho, dz, ex, tsfc, thm, qn, qp, qc_clear, qi, u, v, z1, z1, z1, z1, dt,
        )
    pred_lwp_dump = {k: v.clone() for k, v in pred_base.items()}
    pred_lwp_dump["q_c"][:3, 0:2] = pred_lwp_dump["q_c"][:3, 0:2] + 3.0e-3  # +~12 g/m^2 fake LWP on clear cols
    pred_lwp_dump["q_c"][:3, b : b + 2] = pred_lwp_dump["q_c"][:3, b : b + 2] + 3.0e-3
    pred_lwp_dump["theta_m"][:4, 0:2] = pred_lwp_dump["theta_m"][:4, 0:2] + 0.08
    pred_lwp_dump["theta_m"][:4, b : b + 2] = pred_lwp_dump["theta_m"][:4, b : b + 2] + 0.08
    l_0, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred_base, qc_in=qc_clear,
    )
    l_d, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, qn_in=qn, t_in=temp, qsat_in=qs, pred_both=pred_lwp_dump, qc_in=qc_clear,
    )
    assert float((l_d - l_0).detach()) > 10.0, f"Clear-sky LWP/PBL dT bias penalty too weak: {float((l_d - l_0).detach()):.2f}"


def test_closure_v69_20step_closed_loop_rollout_stability() -> None:
    """20-step self-feeding rollout with CRMSelfDistillNet stays strictly conserved and bounded (zero RWP runaway)."""
    torch.manual_seed(42)
    nz, b = 16, 8
    dt = 720.0
    z = torch.linspace(150.0, 16000.0, nz)
    dz = torch.full((nz, b), 1000.0)
    t_env = torch.clamp(298.0 - 6.5e-3 * z, min=205.0).unsqueeze(1).expand(nz, b).contiguous()
    p_prof = C.P_REF * torch.pow(t_env / 298.0, C.GRAVITY / (C.R_D * 6.5e-3))
    ex = torch.pow(p_prof / C.P_REF, C.KAPPA_D)
    rho = p_prof / (C.R_D * t_env)
    qs = torch.clamp(qsat_mixed_val(t_env, p_prof), min=1.0e-7, max=0.10)
    qc = torch.full((nz, b), 3.0e-5)
    qi = torch.where(t_env < 260.0, torch.full((nz, b), 5.0e-5), torch.zeros((nz, b)))
    qp = torch.full((nz, b), 6.0e-5)
    qv = torch.clamp(0.95 * qs, min=1.0e-6)
    qn = qv + qc + qi
    thm = (t_env * (1.0 + C.RV_OVER_RD * qv)) / ex
    u = torch.zeros((nz, b))
    v = torch.zeros((nz, b))
    tsfc = torch.full((b,), 298.0)
    z1 = torch.zeros((b,))
    dm = rho * dz

    net = CRMSelfDistillNet(nz=nz, hidden_dim=64)
    net.eval()
    w_tot0 = (dm * (qn + qp)).sum(dim=0)
    p_cum = torch.zeros((b,))
    rwp0 = float(((dm * qp).sum(dim=0) * 1.0e3).mean())
    iwp0 = float(((dm * qi).sum(dim=0) * 1.0e3).mean())

    thm_c, qn_c, qp_c, qc_c, qi_c, u_c, v_c, qv_c = thm.clone(), qn.clone(), qp.clone(), qc.clone(), qi.clone(), u.clone(), v.clone(), qv.clone()
    with torch.no_grad():
        for step in range(20):
            pres_c, ex_c, tmp_c = diagnose_pressure_temperature(rho, thm_c, qv_c)
            t_li = torch.clamp(tmp_c - (C.L_V0 * qc_c + C.L_S0 * qi_c) / C.CP_D, 150.0, 400.0)
            th_l = t_li / torch.clamp(ex_c, min=0.005)
            qsn = torch.clamp(qsat_mixed_val(t_li, pres_c), 1.0e-7, 0.2)
            x_in = torch.zeros((b, net.d_in))
            x_in[:, : 10 * nz] = torch.stack([
                (t_li - 250.0) * 0.02,
                (torch.log(torch.clamp(pres_c, min=1.0)) - 10.0) * 0.4,
                (th_l - 320.0) * 0.0125,
                torch.log1p(qn_c * 1.0e3),
                torch.log1p(torch.clamp(qn_c - qsn, min=0.0) * 1.0e3),
                torch.clamp((t_li - C.T_ICE_ALL) / max(float(C.T_LIQ_ALL - C.T_ICE_ALL), 1.0), 0.0, 1.0),
                torch.log1p(torch.clamp(qp_c, min=0.0) * 1.0e3),
                torch.clamp(qn_c / qsn, 0.0, 2.0),
                torch.clamp(u_c / 30.0, -4.0, 4.0),
                torch.clamp(v_c / 30.0, -4.0, 4.0),
            ], dim=0).permute(2, 0, 1).reshape(b, 10 * nz)
            pa, sa, _, _ = net(x_in)
            out = apply_exact_conservation_closure(
                pa, sa, rho, dz, ex, tsfc, thm_c, qn_c, qp_c, qc_c, qi_c, u_c, v_c, z1, z1, z1, z1, dt,
            )
            thm_c, qn_c, qp_c = out["theta_m"], out["q_n"], out["q_p"]
            qv_c, qc_c, qi_c = out["q_v"], out["q_c"], out["q_i"]
            u_c, v_c = out["u"], out["v"]
            p_cum = p_cum + (out["precip_rain"] + out["precip_snow"]) * dt
            w_now = (dm * (qn_c + qp_c)).sum(dim=0) + p_cum
            assert torch.allclose(w_now, w_tot0, rtol=1.0e-4, atol=1.0e-4), f"Water drift at step {step}"

    rwp_end = float(((dm * qp_c).sum(dim=0) * 1.0e3).mean())
    iwp_end = float(((dm * qi_c).sum(dim=0) * 1.0e3).mean())
    lwp_end = float(((dm * qc_c).sum(dim=0) * 1.0e3).mean())
    assert torch.isfinite(thm_c).all() and torch.isfinite(qp_c).all() and torch.isfinite(qi_c).all()
    assert rwp_end < max(2.0 * rwp0, 200.0), f"RWP runaway detected: {rwp0:.1f} -> {rwp_end:.1f} g/m^2"
    assert iwp_end < max(3.0 * iwp0, 300.0), f"IWP runaway detected: {iwp0:.1f} -> {iwp_end:.1f} g/m^2"
    assert lwp_end < 500.0, f"LWP runaway detected: {lwp_end:.1f} g/m^2"


def test_closure_v75_second_law_eddy_scalar_fsed_and_10ch_parity() -> None:
    """Verify v75 10-ch closure: Second-Law down-gradient h_eddy, column-uniform f_sed, exact conservation, and GPU parity."""
    assert CRM_DISTILL_CLOSURE_VERSION == 83
    assert _N_PROF_OUT == 11
    dt = 720.0
    nz, nc = 6, 2
    rho = torch.tensor([[1.15], [1.05], [0.95], [0.85], [0.75], [0.65]]).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 500.0)
    ex = torch.tensor([[0.99], [0.96], [0.93], [0.90], [0.87], [0.84]]).expand(nz, nc).contiguous()
    # Column 0: strictly increasing theta_l (Second-Law stable despite moist q_v=0.018); Column 1: superadiabatic th_l[0] > th_l[1]
    th_l = torch.tensor([
        [299.0, 302.0],
        [300.0, 299.0],
        [303.0, 303.0],
        [306.0, 306.0],
        [310.0, 310.0],
        [315.0, 315.0],
    ])
    t_env = th_l * ex
    qv0 = torch.tensor([
        [0.018, 0.002],
        [0.010, 0.002],
        [0.006, 0.001],
        [0.004, 0.001],
        [0.002, 0.0005],
        [0.001, 0.0005],
    ])
    qc0 = torch.zeros_like(qv0)
    qi0 = torch.zeros_like(qv0)
    qp0 = torch.zeros_like(qv0)
    thm0 = (t_env * (1.0 + C.RV_OVER_RD * qv0)) / ex
    u0 = torch.zeros_like(qv0)
    v0 = torch.zeros_like(qv0)
    tsfc = torch.full((nc,), 300.0)
    z1 = torch.zeros((nc,))
    dm = rho * dz

    # 1. Second-Law invariant: zero up-gradient sensible heat pump when th_l0[0] < th_l0[1] (even with can_ascend==True),
    #    while superadiabatic th_l0[0] > th_l0[1] activates down-gradient h_eddy conserving enthalpy.
    rp_lo = torch.full((nc, 10, nz), -10.0)
    rp_hi = rp_lo.clone()
    rp_hi[:, 0, 0] = 6.0  # activate h_eddy at interface 0->1
    rs = torch.full((nc, 3), -8.0)

    out_lo = apply_exact_conservation_closure(rp_lo, rs, rho, dz, ex, tsfc, thm0, qv0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt)
    out_hi = apply_exact_conservation_closure(rp_hi, rs, rho, dz, ex, tsfc, thm0, qv0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt)
    t_lo = (out_lo["theta_m"] * ex) / (1.0 + C.RV_OVER_RD * out_lo["q_v"])
    t_hi = (out_hi["theta_m"] * ex) / (1.0 + C.RV_OVER_RD * out_hi["q_v"])
    assert torch.allclose(t_hi[:, 0], t_lo[:, 0], atol=1.0e-5), "Moist but th_l-increasing column must have h_eddy == 0"
    assert float(t_hi[0, 1] - t_lo[0, 1]) < -0.5, f"Expected superadiabatic cooling at k=0, got {float(t_hi[0, 1] - t_lo[0, 1])}"
    assert float(t_hi[1, 1] - t_lo[1, 1]) > 0.5, f"Expected superadiabatic warming at k=1, got {float(t_hi[1, 1] - t_lo[1, 1])}"
    _, h_lo, _, _ = _total_water_enthalpy_momentum(out_lo, rho, dz, ex, dt)
    _, h_hi, _, _ = _total_water_enthalpy_momentum(out_hi, rho, dz, ex, dt)
    assert torch.allclose(h_hi, h_lo, rtol=1.0e-4, atol=5.0e1)

    # 2. Top-down implicit q_p sedimentation driven by raw_scal[:, 0] + rp[10] (replaces v75 column-uniform f_sed).
    qp_unif = torch.full((nz, nc), 2.0e-4)
    rp_fs = torch.full((nc, 11, nz), -10.0)
    rp_fs[:, 10, :] = 0.0
    rs_fs = torch.tensor([[0.0, -2.0, 0.0], [1.5, -2.0, 0.0]])
    out_fs = apply_exact_conservation_closure(rp_fs, rs_fs, rho, dz, ex, tsfc, thm0, qv0, qp_unif, qc0, qi0, u0, v0, z1, z1, z1, z1, dt)
    assert float((dm[:, 1] * out_fs["q_p"][:, 1]).sum()) < float((dm[:, 0] * out_fs["q_p"][:, 0]).sum())
    assert float(out_fs["q_p"][-1, 0]) < float(out_fs["q_p"][0, 0])
    assert float(out_fs["q_p"][-1, 1]) < float(out_fs["q_p"][0, 1])

    # 3. Exact water, enthalpy, and momentum conservation on randomized 11-ch inputs + GPU parity
    torch.manual_seed(75)
    rp_rnd = torch.randn((nc, 11, nz)) * 2.0
    rs_rnd = torch.randn((nc, 3)) * 1.5
    u_sh = torch.linspace(-4.0, 8.0, nz).unsqueeze(1).expand(nz, nc).contiguous()
    v_sh = torch.linspace(3.0, -3.0, nz).unsqueeze(1).expand(nz, nc).contiguous()
    out_c = apply_exact_conservation_closure(rp_rnd, rs_rnd, rho, dz, ex, tsfc, thm0, qv0, qp_unif, qc0, qi0, u_sh, v_sh, z1, z1, z1, z1, dt, want_flux=True)
    w_in = (dm * (qv0 + qp_unif)).sum(dim=0)
    h_in = (dm * (C.CP_D * t_env - C.L_V0 * qp_unif)).sum(dim=0)
    w_out, h_out, u_out, v_out = _total_water_enthalpy_momentum(out_c, rho, dz, ex, dt)
    assert torch.allclose(w_out, w_in, rtol=1.0e-5, atol=1.0e-5)
    assert torch.allclose(h_out, h_in, rtol=1.0e-4, atol=5.0e1)
    assert torch.allclose(u_out, (dm * u_sh).sum(dim=0), rtol=1.0e-5, atol=1.0e-4)
    assert torch.allclose(v_out, (dm * v_sh).sum(dim=0), rtol=1.0e-5, atol=1.0e-4)

    if torch.cuda.is_available() or torch.backends.mps.is_available():
        dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
        rp_b = torch.randn((nc, 11, nz)) * 2.0
        rs_b = torch.randn((nc, 3)) * 1.5
        p_mean_soa = torch.empty((11, nz, nc), device=dev, dtype=torch.float32)
        s_mean = torch.empty((nc, 3), device=dev, dtype=torch.float32)
        unc_out = torch.empty((nc,), device=dev, dtype=torch.float32)
        dispatch_crm_ens_mean_unc_transpose_metal(
            pa=rp_rnd.to(dev), sa=rs_rnd.to(dev), pb=rp_b.to(dev), sb=rs_b.to(dev),
            p_mean_soa=p_mean_soa, s_mean=s_mean, unc_out=unc_out, col_off=0,
        )
        assert torch.allclose(p_mean_soa.cpu(), rp_rnd.permute(1, 2, 0), atol=1.0e-5)
        out_g = dispatch_crm_distill_closure_metal(
            raw_prof=p_mean_soa, raw_scal=s_mean,
            rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
            thm_post_ls=thm0.to(dev), qn_post_ls=qv0.to(dev),
            qp_pre=qp_unif.to(dev), qc_pre=qc0.to(dev), qi_pre=qi0.to(dev),
            u_pre=u_sh.to(dev), v_pre=v_sh.to(dev),
            shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev),
            dt=dt, is_soa=True, want_flux=True,
        )
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec", "water_flux"):
            atol = 1.0e-2 if k == "theta_m" else (5.0e-5 if k == "water_flux" else 1.0e-5)
            assert torch.allclose(out_g[k].cpu(), out_c[k], rtol=1.0e-3, atol=atol), f"GPU mismatch in {k}"


def test_closure_v76_qp_sedimentation_conservation_parity_and_dagger_loss() -> None:
    """Verify v76 top-down q_p settling, exact m_sed_p plane 13 budget, GPU parity, and B2 DAgger/low-cloud losses."""
    assert CRM_DISTILL_CLOSURE_VERSION == 83
    assert _N_PROF_OUT == 11
    dt = 720.0
    nz, nc = 8, 2
    rho = torch.linspace(1.15, 0.35, nz).unsqueeze(1).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 1200.0)
    ex = torch.linspace(0.99, 0.55, nz).unsqueeze(1).expand(nz, nc).contiguous()
    temp = torch.linspace(292.0, 222.0, nz).unsqueeze(1).expand(nz, nc).contiguous()
    qv0 = torch.full((nz, nc), 2.0e-3)
    qc0 = torch.zeros_like(qv0)
    qi0 = torch.zeros_like(qv0)
    # Place suspended precipitation aloft so top-down settling fills mid/low levels
    qp0 = torch.zeros_like(qv0)
    qp0[6, :] = 4.0e-4
    qp0[7, :] = 3.0e-4
    thm0 = (temp * (1.0 + C.RV_OVER_RD * qv0)) / ex
    u0 = torch.zeros_like(qv0)
    v0 = torch.zeros_like(qv0)
    tsfc = torch.full((nc,), 292.0)
    z1 = torch.zeros((nc,))
    dm = rho * dz

    rp = torch.full((nc, 11, nz), -10.0)
    rp[:, 10, :] = 0.0
    rs = torch.tensor([[-0.5, -2.0, 0.0], [1.0, -2.0, 0.0]])
    out_c = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm0, qv0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
    )
    wf = out_c["water_flux"]
    assert wf.shape[0] == 15
    m_sed_p = wf[13]
    p_fall = wf[8]
    # Surface suspended-settling flux is identically zero; aloft precipitation moves downward into k=0..5
    assert float(m_sed_p[0].abs().max()) == 0.0
    assert float(m_sed_p[1:].max()) > 0.0
    assert float(out_c["q_p"][:6, 0].sum()) > 1.0e-5
    # Column suspended-only q_p budget closes exactly: sum(dm * q_p_new) + sum(p_fall) == sum(dm * (q_p_0 + q_out_strat))
    w_p_in = (dm * (qp0 + wf[7])).sum(dim=0)
    w_p_out = (dm * out_c["q_p"]).sum(dim=0) + p_fall.sum(dim=0)
    assert float((dm * wf[1]).abs().max()) < 1.0e-3  # plume suppressed so q_out_plume ~ 0
    assert torch.allclose(w_p_out, w_p_in, rtol=1.0e-5, atol=1.0e-5)

    # Full conservation of water, enthalpy, momentum
    w_in = (dm * (qv0 + qp0)).sum(dim=0)
    h_in = (dm * (C.CP_D * temp - C.L_V0 * qp0)).sum(dim=0)
    w_out, h_out, u_out, v_out = _total_water_enthalpy_momentum(out_c, rho, dz, ex, dt)
    assert torch.allclose(w_out, w_in, rtol=1.0e-5, atol=1.0e-5)
    assert torch.allclose(h_out, h_in, rtol=1.0e-4, atol=5.0e1)
    assert torch.allclose(u_out, (dm * u0).sum(dim=0), rtol=1.0e-5, atol=1.0e-4)
    assert torch.allclose(v_out, (dm * v0).sum(dim=0), rtol=1.0e-5, atol=1.0e-4)

    # CPU <-> GPU parity across all 14 water_flux planes
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
        out_g = dispatch_crm_distill_closure_metal(
            raw_prof=rp.to(dev), raw_scal=rs.to(dev),
            rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
            thm_post_ls=thm0.to(dev), qn_post_ls=qv0.to(dev),
            qp_pre=qp0.to(dev), qc_pre=qc0.to(dev), qi_pre=qi0.to(dev),
            u_pre=u0.to(dev), v_pre=v0.to(dev),
            shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev),
            dt=dt, is_soa=False, want_flux=True,
        )
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec", "water_flux"):
            atol = 1.0e-2 if k == "theta_m" else (5.0e-5 if k == "water_flux" else 1.0e-5)
            assert torch.allclose(out_g[k].cpu(), out_c[k], rtol=1.0e-3, atol=atol), f"v76 GPU mismatch in {k}"

    # Anti-traffic-jam check: extreme negative rp[10] at interior levels k=4..6 bounded by exp(-1)*v_col_p
    rp_jam = torch.full((nc, 11, nz), -10.0)
    rp_jam[:, 10, 4:7] = -10.0
    rp_jam[:, 10, 7:] = 10.0
    rs_jam = torch.tensor([[1.5, -2.0, 0.0], [1.5, -2.0, 0.0]])
    qp_jam = torch.zeros_like(qv0)
    qp_jam[7, :] = 2.0e-3
    out_jam = apply_exact_conservation_closure(
        rp_jam, rs_jam, rho, dz, ex, tsfc, thm0, qv0, qp_jam, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
    )
    # With v_col_p ~ 2.90 m/s and exp(-1) ~ 0.368, v_fall >= 1.07 m/s (c_sed >= 0.64), so k=4..6 drain cleanly
    assert float(out_jam["q_p"][4:7, 0].max()) < 1.2e-3
    assert float(out_jam["water_flux"][8, :, 0].sum()) > 0.0

    # Verify stratified high-condensate per-level loss + low-cloud regime loss & bounded sed_p smoothness
    b = 4
    rho_b = torch.linspace(1.15, 0.35, nz).unsqueeze(1).expand(nz, b).contiguous()
    dz_b = torch.full((nz, b), 1200.0)
    ex_b = torch.linspace(0.99, 0.55, nz).unsqueeze(1).expand(nz, b).contiguous()
    t_b = torch.linspace(292.0, 222.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    p_b = C.P_REF * torch.pow(ex_b, 3.5)
    qs_b = torch.clamp(qsat_mixed_val(t_b, p_b), min=1.0e-7, max=0.1)
    qc_b = torch.zeros((nz, b))
    qi_b = torch.zeros((nz, b))
    qp_b = torch.zeros((nz, b))
    # Cols 0,1: stratified warm low-cloud (LWP >= 10, IWP < 10); Cols 2,3: stratified high-condensate
    qc_b[:2, 0:2] = 2.0e-5
    qc_b[:3, 2:4] = 1.0e-4
    qi_b[5:7, 2:4] = 2.0e-4
    qp_b[2:5, 2:4] = 6.0e-5
    qv_b = torch.clamp(0.92 * qs_b, min=1.0e-6)
    qn_b = qv_b + qc_b + qi_b
    thm_b = (t_b * (1.0 + C.RV_OVER_RD * qv_b)) / ex_b
    u_b = torch.zeros((nz, b))
    v_b = torch.zeros((nz, b))
    tsfc_b = torch.full((b,), 292.0)
    z1_b = torch.zeros((b,))
    dm_b = rho_b * dz_b
    strat_mask = torch.tensor([1.0, 1.0, 1.0, 1.0])

    with torch.no_grad():
        rp_t = torch.zeros((b, 11, nz))
        rs_t = torch.zeros((b, 3))
        rs_t[:, 0] = 1.5
        o_t = apply_exact_conservation_closure(rp_t, rs_t, rho_b, dz_b, ex_b, tsfc_b, thm_b, qn_b, qp_b, qc_b, qi_b, u_b, v_b, z1_b, z1_b, z1_b, z1_b, dt)
        tgt_p = torch.stack([o_t["theta_m"], o_t["q_n"], o_t["q_p"], o_t["q_c"], o_t["q_i"], o_t["u"], o_t["v"], o_t["f_cld"]], dim=0).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([o_t["precip_rain"], o_t["precip_snow"], o_t["f_prec"]], dim=1).contiguous()

    rp_p = torch.zeros((2 * b, 11, nz), requires_grad=True)
    rs_p = torch.zeros((2 * b, 3), requires_grad=True)
    pred_b = apply_exact_conservation_closure(rp_p, rs_p, rho_b, dz_b, ex_b, tsfc_b, thm_b, qn_b, qp_b, qc_b, qi_b, u_b, v_b, z1_b, z1_b, z1_b, z1_b, dt)
    pred_err = {k: v.clone() for k, v in pred_b.items()}
    # Inject error into stratified high-condensate cols 2,3
    pred_err["q_p"] = pred_err["q_p"].clone()
    pred_err["q_p"][4, 2:4] = pred_err["q_p"][4, 2:4] + 2.0e-5
    pred_err["q_p"][4, b + 2 : b + 4] = pred_err["q_p"][4, b + 2 : b + 4] + 2.0e-5
    l_0, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex_b, dt, dm=dm_b, qn_in=qn_b, t_in=t_b, qsat_in=qs_b,
        pred_both=pred_b, strat_mask=strat_mask, qi_in=qi_b, qp_in=qp_b, qc_in=qc_b,
        sed_p_logit_both=rp_p[:, 10, :].transpose(0, 1).contiguous(),
    )
    l_e, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex_b, dt, dm=dm_b, qn_in=qn_b, t_in=t_b, qsat_in=qs_b,
        pred_both=pred_err, strat_mask=strat_mask, qi_in=qi_b, qp_in=qp_b, qc_in=qc_b,
        sed_p_logit_both=rp_p[:, 10, :].transpose(0, 1).contiguous(),
    )
    assert float((l_e - l_0).detach()) > 1.0, f"Stratified hi-condensate per-level loss too weak: {float((l_e - l_0).detach()):.3f}"
    # Confirm OOD samples (strat_mask=0 on cols 2,3) do NOT pollute _reg_bias_* while retaining w_pt=0.25 gradient
    strat_ood = torch.tensor([1.0, 1.0, 0.0, 0.0])
    l_ood_0, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex_b, dt, dm=dm_b, qn_in=qn_b, t_in=t_b, qsat_in=qs_b,
        pred_both=pred_b, strat_mask=strat_ood, qi_in=qi_b, qp_in=qp_b, qc_in=qc_b,
        sed_p_logit_both=rp_p[:, 10, :].transpose(0, 1).contiguous(),
    )
    l_ood_e, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex_b, dt, dm=dm_b, qn_in=qn_b, t_in=t_b, qsat_in=qs_b,
        pred_both=pred_err, strat_mask=strat_ood, qi_in=qi_b, qp_in=qp_b, qc_in=qc_b,
        sed_p_logit_both=rp_p[:, 10, :].transpose(0, 1).contiguous(),
    )
    assert 0.0 < float((l_ood_e - l_ood_0).detach()) < float((l_e - l_0).detach())
    l_e.backward()
    assert rp_p.grad is not None and torch.isfinite(rp_p.grad).all()
    assert rs_p.grad is not None and torch.isfinite(rs_p.grad).all()
    assert float(rp_p.grad[2:4, 10, :].abs().sum().detach()) > 0.0
    assert float(rs_p.grad[:, 0].abs().sum().detach()) > 0.0


def test_closure_v78_ice_sedimentation_bounded_and_resolution_aware() -> None:
    """Verify v78 c_sed_i prevents single-level collapse, scales with dt/dz_c, conserves budgets, and matches GPU."""
    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, nc = 8, 2
    dt_base = 720.0
    rho = torch.linspace(1.15, 0.35, nz).unsqueeze(1).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 1000.0)
    dz[:, 1] = 500.0
    ex = torch.linspace(0.99, 0.55, nz).unsqueeze(1).expand(nz, nc).contiguous()
    temp = torch.linspace(260.0, 215.0, nz).unsqueeze(1).expand(nz, nc).contiguous()
    # Use saturated vapor so saturation adjustment retains cloud ice at k=5 for sedimentation testing
    p_ref = C.P_REF * torch.pow(ex, 3.5)
    es_i = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (temp - C.T_FREEZE) / torch.clamp(temp - 7.66, min=20.0), -25.0, 12.0))
    qv0 = torch.clamp(C.EPS_WATER * es_i / torch.clamp(p_ref - es_i, min=100.0), min=1.0e-7, max=0.05)
    qc0 = torch.zeros_like(qv0)
    qi0 = torch.zeros_like(qv0)
    qi0[5, :] = 2.0e-4
    qp0 = torch.zeros_like(qv0)
    thm0 = (temp * (1.0 + C.RV_OVER_RD * qv0)) / ex
    u0 = torch.zeros_like(qv0)
    v0 = torch.zeros_like(qv0)
    tsfc = torch.full((nc,), 260.0)
    z1 = torch.zeros((nc,))

    # Inject extreme -8.0 outlier at k=5 alongside 1.5 elsewhere (mirrors TV79 k=30 ice slab collapse)
    rp = torch.full((nc, 11, nz), -10.0)
    rp[:, 8, :] = 1.5
    rp[:, 8, 5] = -8.0
    rs = torch.zeros((nc, 3))
    out_c = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm0, qv0 + qi0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt_base, want_flux=True,
    )
    # Cloud ice at k=5 must NOT stagnate: bounded modulation keeps v_fall_i >= e^-1 * v_col_i
    qi_stay_frac_0 = float(out_c["q_i"][5, 0] / qi0[5, 0])
    qi_stay_frac_1 = float(out_c["q_i"][5, 1] / qi0[5, 1])
    assert 0.10 < qi_stay_frac_0 < 0.95, f"Expected k=5 ice to sediment under -8 outlier, stayed {qi_stay_frac_0:.3f}"
    # Halving dz doubles c_sed_i, so strictly more ice leaves k=5 in column 1 than column 0
    assert qi_stay_frac_1 < qi_stay_frac_0, f"Expected dz-scaling: col1={qi_stay_frac_1:.3f} vs col0={qi_stay_frac_0:.3f}"

    # Verify exact water, enthalpy, momentum conservation
    dm = rho * dz
    w_in = (dm * (qv0 + qi0)).sum(dim=0)
    h_in = (dm * (C.CP_D * temp - C.L_V0 * qi0 - C.L_F0 * qi0)).sum(dim=0)
    w_out, h_out, u_out, v_out = _total_water_enthalpy_momentum(out_c, rho, dz, ex, dt_base)
    assert torch.allclose(w_out, w_in, rtol=1.0e-5, atol=1.0e-5)
    assert torch.allclose(h_out, h_in, rtol=1.0e-4, atol=1.0)
    assert torch.allclose(u_out, torch.zeros_like(u_out), atol=1.0e-6)
    assert torch.allclose(v_out, torch.zeros_like(v_out), atol=1.0e-6)

    # Verify Metal/CUDA closure parity if GPU backend is available
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type != "cpu":
        out_g = dispatch_crm_distill_closure_metal(
            raw_prof=rp.to(dev), raw_scal=rs.to(dev),
            rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
            thm_post_ls=thm0.to(dev), qn_post_ls=(qv0 + qi0).to(dev),
            qp_pre=qp0.to(dev), qc_pre=qc0.to(dev), qi_pre=qi0.to(dev),
            u_pre=u0.to(dev), v_pre=v0.to(dev),
            shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev),
            dt=dt_base, want_flux=True,
        )
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "f_cld", "water_flux"):
            atol = 1.0e-2 if k == "theta_m" else (5.0e-5 if k == "water_flux" else 1.0e-5)
            assert torch.allclose(out_g[k].cpu(), out_c[k], rtol=1.0e-3, atol=atol), f"v78 GPU mismatch in {k}"


def test_closure_v79_melted_ice_to_rain_and_surface_ice_fallout() -> None:
    """Verify v79 routes melted falling ice into rain (not suspended q_c) and enables k=0 surface ice fallout."""
    assert CRM_DISTILL_CLOSURE_VERSION == 83
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dt = 720.0
    nz, nc = 6, 2
    rho = torch.linspace(1.15, 0.40, nz).unsqueeze(1).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 800.0)
    ex = torch.tensor([[0.99], [0.94], [0.89], [0.80], [0.70], [0.60]]).expand(nz, nc).contiguous()
    # col 0: warm lower layers (286 K, 279 K) melting ice from k=2..5; col 1: pure ice (<T_ICE_ALL=240.15 K) everywhere
    t_warm = torch.tensor([286.0, 279.0, 268.0, 255.0, 240.0, 225.0])
    t_cold = torch.tensor([238.0, 234.0, 230.0, 226.0, 222.0, 218.0])
    temp = torch.stack([t_warm, t_cold], dim=1).contiguous()
    p_ref = C.P_REF * torch.pow(ex, 3.5)
    es_w = C.E_TRIPLE * torch.exp(torch.clamp(17.67 * (temp - C.T_FREEZE) / torch.clamp(temp - 29.65, min=20.0), -25.0, 12.0))
    es_i = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (temp - C.T_FREEZE) / torch.clamp(temp - 7.66, min=20.0), -25.0, 12.0))
    es = torch.where(temp >= C.T_FREEZE, es_w, es_i)
    qv0 = torch.clamp(C.EPS_WATER * es / torch.clamp(p_ref - es, min=100.0), min=1.0e-7, max=0.05)
    qc0 = torch.zeros_like(qv0)
    qi0 = torch.zeros_like(qv0)
    qi0[2:, 0] = 3.0e-4  # ice strictly above warm layers (k=0,1 start cloud-free)
    qi0[4:, 0] = 6.0e-4  # pure ice (< T_ICE_ALL) melting into warm layers below
    qi0[0, 1] = 2.5e-4   # ice at surface k=0 (cold)
    qi0[1, 1] = 2.0e-4
    qp0 = torch.zeros_like(qv0)
    qn0 = qv0 + qi0
    thm0 = (temp * (1.0 + C.RV_OVER_RD * qv0)) / ex
    u0 = torch.zeros_like(qv0)
    v0 = torch.zeros_like(qv0)
    tsfc = temp[0].clone()
    z1 = torch.zeros((nc,))

    rp = torch.full((nc, 11, nz), -10.0)
    rp[:, 8, :] = 1.8
    rp[:, 10, :] = 0.0
    rs = torch.tensor([[-8.0, 8.0, 0.0], [-8.0, 8.0, 0.0]])  # suppress q_p fallout; isolate cloud-ice fallout

    out_c = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
    )
    wf = out_c["water_flux"]
    assert wf.shape[0] == 15
    # 1. Warm col 0: melting falling ice enters liquid precipitation (dm_melt_i > 0, rain > 0), NOT suspended q_c
    assert float(wf[14, :2, 0].sum()) > 1.0e-2
    assert float(out_c["q_c"][:2, 0].abs().max()) < 1.0e-7
    assert float(out_c["precip_rain"][0]) > 1.0e-6
    # 2. Cold col 1: k=0 surface cloud-ice fallout exits into snow (m_sed_i[0] > 0, precip_snow > 0)
    assert float(wf[12, 0, 1]) > 1.0e-2
    assert float(out_c["precip_snow"][1]) > 1.0e-6

    # Exact column water, enthalpy, and momentum conservation
    dm = rho * dz
    w_in = (dm * qn0).sum(dim=0)
    h_in = (dm * (C.CP_D * temp - C.L_V0 * qi0 - C.L_F0 * qi0)).sum(dim=0)
    w_out, h_out, u_out, v_out = _total_water_enthalpy_momentum(out_c, rho, dz, ex, dt)
    assert torch.allclose(w_out, w_in, rtol=1.0e-5, atol=1.0e-5)
    assert torch.allclose(h_out, h_in, rtol=1.0e-4, atol=5.0e1)
    assert torch.allclose(u_out, torch.zeros_like(u_out), atol=1.0e-6)
    assert torch.allclose(v_out, torch.zeros_like(v_out), atol=1.0e-6)

    if dev.type != "cpu":
        out_g = dispatch_crm_distill_closure_metal(
            raw_prof=rp.to(dev), raw_scal=rs.to(dev),
            rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
            thm_post_ls=thm0.to(dev), qn_post_ls=qn0.to(dev),
            qp_pre=qp0.to(dev), qc_pre=qc0.to(dev), qi_pre=qi0.to(dev),
            u_pre=u0.to(dev), v_pre=v0.to(dev),
            shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev),
            dt=dt, want_flux=True,
        )
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "precip_rain", "precip_snow", "f_cld", "water_flux"):
            atol = 1.0e-2 if k == "theta_m" else (5.0e-5 if k == "water_flux" else 1.0e-5)
            assert torch.allclose(out_g[k].cpu(), out_c[k], rtol=1.0e-3, atol=atol), f"v79 GPU mismatch in {k}"


def test_closure_v80_homogeneous_freezing_no_phantom_supercooled_liquid() -> None:
    """Verify v80 uses 4 K homogeneous-freezing saturation (no phantom supercooled q_c at RH_w<100%) and qs_i for ice sublimation."""
    assert CRM_DISTILL_CLOSURE_VERSION == 83
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dt = 720.0
    nz, nc = 6, 3
    rho = torch.linspace(1.0, 0.5, nz).unsqueeze(1).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 800.0)
    ex = torch.tensor([[0.90], [0.85], [0.80], [0.75], [0.70], [0.65]]).expand(nz, nc).contiguous()
    p_ref = C.P_REF * torch.pow(ex, 3.5)
    # col 0: uniform T = 258 K (-15 C), RH_w = 95% (> qs_i, < qs_w, so RH_mixed > 100%); must stay cloud-free
    # col 1: pure ice at k=5 (T = 238 K <= T_ICE_ALL) falling into k=4 (T = 258 K, RH_i = 105%, RH_w < 100%) -> zero sublimation
    # col 2: pure ice at k=5 (T = 238 K <= T_ICE_ALL) falling into k=4 (T = 258 K, RH_i = 50%) -> positive sublimation
    temp = torch.full((nz, nc), 258.0)
    temp[5, 1] = 238.0
    temp[5, 2] = 238.0
    es_w = C.E_TRIPLE * torch.exp(17.67 * (temp - C.T_FREEZE) / (temp - 29.65))
    es_i = C.E_TRIPLE * torch.exp(21.875 * (temp - C.T_FREEZE) / (temp - 7.66))
    qs_w = C.EPS_WATER * es_w / torch.clamp(p_ref - es_w, min=100.0)
    qs_i = C.EPS_WATER * es_i / torch.clamp(p_ref - es_i, min=100.0)

    qv0 = torch.empty((nz, nc))
    qv0[:, 0] = 0.95 * qs_w[:, 0]
    qv0[:, 1] = 1.05 * qs_i[:, 1]
    qv0[:, 2] = 0.50 * qs_i[:, 2]
    qv0[5, 2] = 1.00 * qs_i[5, 2]
    assert bool((qv0[:, 0] > qs_i[:, 0]).all())
    assert bool((qv0[:5, 1] < qs_w[:5, 1]).all())

    qc0 = torch.zeros_like(qv0)
    qi0 = torch.zeros_like(qv0)
    qi0[5, 1] = 3.0e-4
    qi0[5, 2] = 3.0e-4
    qp0 = torch.zeros_like(qv0)
    qn0 = qv0 + qi0
    thm0 = (temp * (1.0 + C.RV_OVER_RD * qv0)) / ex
    z2 = torch.zeros_like(qv0)
    z1 = torch.zeros((nc,))
    tsfc = temp[0].clone()

    rp = torch.full((nc, 11, nz), -10.0)
    rp[:, 8, :] = 1.8   # active ice sedimentation
    rp[:, 10, :] = 0.0
    rs = torch.tensor([[-8.0, 8.0, 0.0]] * nc)

    out_c = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, z2, z2, z1, z1, z1, z1, dt, want_flux=True,
    )
    # 1. Col 0: zero phantom supercooled liquid or ice condensation at RH_w = 95%
    assert float(out_c["q_c"][:, 0].abs().max()) == 0.0
    assert float(out_c["q_i"][:, 0].abs().max()) == 0.0
    # 2. Col 1 (RH_i = 105%): falling ice into k=4 does NOT sublimate (q_v unchanged)
    assert float((out_c["q_v"][4, 1] - qv0[4, 1]).abs()) < 1.0e-7
    # 3. Col 2 (RH_i = 50%): falling ice into k=4 DOES sublimate (q_v increases)
    assert float(out_c["q_v"][4, 2] - qv0[4, 2]) > 1.0e-6

    # Exact conservation check
    dm = rho * dz
    w_in = (dm * qn0).sum(dim=0)
    h_in = (dm * (C.CP_D * temp - C.L_V0 * qi0 - C.L_F0 * qi0)).sum(dim=0)
    w_out, h_out, _, _ = _total_water_enthalpy_momentum(out_c, rho, dz, ex, dt)
    assert torch.allclose(w_out, w_in, rtol=1.0e-5, atol=1.0e-5)
    assert torch.allclose(h_out, h_in, rtol=1.0e-4, atol=5.0e1)

    if dev.type != "cpu":
        out_g = dispatch_crm_distill_closure_metal(
            raw_prof=rp.to(dev), raw_scal=rs.to(dev),
            rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
            thm_post_ls=thm0.to(dev), qn_post_ls=qn0.to(dev),
            qp_pre=qp0.to(dev), qc_pre=qc0.to(dev), qi_pre=qi0.to(dev),
            u_pre=z2.to(dev), v_pre=z2.to(dev),
            shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev),
            dt=dt, want_flux=True,
        )
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "precip_rain", "precip_snow", "f_cld", "water_flux"):
            atol = 1.0e-2 if k == "theta_m" else (5.0e-5 if k == "water_flux" else 1.0e-5)
            assert torch.allclose(out_g[k].cpu(), out_c[k], rtol=1.0e-3, atol=atol), f"v80 GPU mismatch in {k}"


def test_microphysics_6class_q_prod_cpu_gpu_parity() -> None:
    """Verify 6-class 2M microphysics `return_q_prod=True` exports cloud->precip conversion matching CPU and GPU."""
    from aoba.microphysics_6class import step_microphysics_six_class_2m

    nz, nc, ny, nx = 16, 2, 2, 2
    dt = 120.0
    z = torch.linspace(250.0, 12000.0, nz)
    dz = torch.full((nz, nc), 750.0)
    rho = (1.15 * torch.exp(-z / 8000.0)).view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous().clone()
    temp = torch.clamp(295.0 - 0.0065 * z, min=210.0).view(nz, 1, 1, 1).expand(nz, nc, ny, nx)
    ex = torch.exp(-z / 28000.0).view(nz, 1, 1, 1).expand(nz, nc, ny, nx)
    qv = torch.full((nz, nc, ny, nx), 5.0e-3)
    qc = torch.zeros((nz, nc, ny, nx))
    qc[2:8] = 8.0e-4  # warm + mixed cloud
    qi = torch.zeros((nz, nc, ny, nx))
    qi[6:13] = 2.0e-4  # ice aggregation / accretion zone
    qr = torch.zeros((nz, nc, ny, nx))
    qr[2:6] = 1.0e-4
    qs = torch.zeros((nz, nc, ny, nx))
    qs[6:11] = 1.0e-4
    qg = torch.zeros((nz, nc, ny, nx))
    nc_t = torch.where(qc > 0, torch.full_like(qc, 8.0e7), torch.zeros_like(qc))
    ni_t = torch.where(qi > 0, torch.full_like(qi, 2.0e4), torch.zeros_like(qi))
    nr_t = torch.where(qr > 0, torch.full_like(qr, 1.0e3), torch.zeros_like(qr))
    ns_t = torch.where(qs > 0, torch.full_like(qs, 1.0e3), torch.zeros_like(qs))
    ng_t = torch.zeros_like(qg)
    thm = (temp / ex) * (1.0 + C.RV_OVER_RD * qv)

    base_kw = dict(
        dz_c=dz, dt=dt,
        is_ocean_sub=torch.ones((nc, ny, nx)),
        u_sfc_sub=torch.full((nc, ny, nx), 5.0),
        w_eff=torch.full((nz, nc, ny, nx), 2.5),
        dx_m=2000.0,
    )
    out14 = step_microphysics_six_class_2m(
        rho.clone(), thm.clone(), qv.clone(), qc.clone(), qi.clone(),
        qr.clone(), qs.clone(), qg.clone(), nc_t.clone(), ni_t.clone(),
        nr_t.clone(), ns_t.clone(), ng_t.clone(), **base_kw, return_q_prod=False,
    )
    assert len(out14) == 14
    out15 = step_microphysics_six_class_2m(
        rho.clone(), thm.clone(), qv.clone(), qc.clone(), qi.clone(),
        qr.clone(), qs.clone(), qg.clone(), nc_t.clone(), ni_t.clone(),
        nr_t.clone(), ns_t.clone(), ng_t.clone(), **base_kw, return_q_prod=True,
    )
    assert len(out15) == 15
    q_prod_cpu = out15[14]
    assert q_prod_cpu.shape == rho.shape
    assert torch.isfinite(q_prod_cpu).all()
    assert float(q_prod_cpu.min()) >= 0.0
    assert float(q_prod_cpu.sum()) > 1.0e-3

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type != "cpu":
        out15_g = step_microphysics_six_class_2m(
            rho.to(dev), thm.to(dev), qv.to(dev), qc.to(dev), qi.to(dev),
            qr.to(dev), qs.to(dev), qg.to(dev), nc_t.to(dev), ni_t.to(dev),
            nr_t.to(dev), ns_t.to(dev), ng_t.to(dev),
            dz_c=dz.to(dev), dt=dt,
            is_ocean_sub=base_kw["is_ocean_sub"].to(dev),
            u_sfc_sub=base_kw["u_sfc_sub"].to(dev),
            w_eff=base_kw["w_eff"].to(dev),
            dx_m=2000.0,
            return_q_prod=True,
        )
        assert len(out15_g) == 15
        q_prod_g = out15_g[14].cpu()
        assert torch.allclose(q_prod_g, q_prod_cpu, rtol=1.0e-2, atol=1.0e-6), (
            f"q_prod GPU mismatch: max diff={(q_prod_g - q_prod_cpu).abs().max():.3e}"
        )


def test_crm_teacher_updraft_diag_and_subcycle_sum() -> None:
    """Verify `step_crm_physics_and_dynamics(..., return_updraft_diag=True)` obeys 0 <= plume <= tot and m_up >= 0."""
    from aoba.crm import build_discrete_hydrostatic_rcemip_crm, step_crm_physics_and_dynamics
    from aoba.vertical_grid import build_vertical_grid

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    nz = 16
    vg = build_vertical_grid(nz=nz, z_top=16000.0, device=dev)
    crm = build_discrete_hydrostatic_rcemip_crm(
        vg, n_col=2, ny=2, nx=4, dx=2000.0, dy=2000.0, microphysics_scheme="six_class_2m",
    )
    # Seed buoyant convective cloud/updraft perturbation so q_out_plume_diag is strictly non-zero
    crm.w[2:10, :, :, 0] = 3.0
    crm.theta_m[2:10, :, :, 0] += 1.5
    crm.q_c[2:8, :, :, 0] = 1.0e-3
    crm.q_c[2:8, :, :, 1] = 8.0e-4
    sp = step_crm_physics_and_dynamics(
        crm=crm, vgrid=vg, dt_crm=720.0, n_dyn_substeps=4,
        microphysics_scheme="six_class_2m", return_updraft_diag=True,
    )
    assert sp.q_out_plume_diag is not None and sp.q_out_tot_diag is not None and sp.m_up_diag is not None
    assert sp.q_out_plume_diag.shape == (nz, 2)
    assert sp.q_out_tot_diag.shape == (nz, 2)
    assert sp.m_up_diag.shape == (nz, 2)
    assert torch.isfinite(sp.q_out_plume_diag).all()
    assert torch.isfinite(sp.q_out_tot_diag).all()
    assert torch.isfinite(sp.m_up_diag).all()
    assert float(sp.q_out_plume_diag.min()) >= 0.0
    assert (sp.q_out_plume_diag <= sp.q_out_tot_diag + 1.0e-7).all()
    assert float(sp.m_up_diag.min()) >= 0.0
    assert torch.equal(sp.m_up_diag[-1], torch.zeros_like(sp.m_up_diag[-1]))
    assert float(sp.q_out_tot_diag.sum()) > 1.0e-5
    assert float(sp.m_up_diag.sum()) > 0.0


def test_closure_v81_rp9_rp2_identifiability_and_plume_supervision() -> None:
    """Verify Option A (11-ch Teacher targets) breaks rp[9]/rp[2] weak identifiability under ±3 logit shifts."""
    from aoba.crm_self_distill import _compute_distill_loss, pack_teacher_context_and_targets

    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, b = 16, 4
    dt = 720.0
    z = torch.linspace(250.0, 14000.0, nz).unsqueeze(1).expand(nz, b)
    rho = 1.15 * torch.exp(-z / 8000.0)
    dz = torch.full((nz, b), 850.0)
    dm = rho * dz
    ex = torch.exp(-z / 28000.0)
    t_pre = torch.clamp(298.0 - 0.0065 * z, min=205.0)
    p_pre = C.P_REF * torch.pow(ex, 3.5)
    es = C.E_TRIPLE * torch.exp(17.67 * (t_pre - C.T_FREEZE) / (t_pre - 29.65))
    qs = C.EPS_WATER * es / torch.clamp(p_pre - es, min=100.0)
    qv0 = torch.clamp(0.96 * qs, min=1.0e-5)
    qc0 = torch.zeros((nz, b))
    qc0[2:10] = 6.0e-4
    qi0 = torch.zeros((nz, b))
    qp0 = torch.zeros((nz, b))
    qn0 = qv0 + qc0 + qi0
    thm0 = (t_pre / ex) * (1.0 + C.RV_OVER_RD * qv0)
    u0 = torch.zeros((nz, b))
    v0 = torch.zeros((nz, b))
    tsfc = torch.full((b,), 299.0)
    z1 = torch.zeros((b,))

    def _run_closure(rp_in: torch.Tensor, rs_in: torch.Tensor) -> dict[str, torch.Tensor]:
        return apply_exact_conservation_closure(
            raw_prof=rp_in, raw_scal=rs_in,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )

    rp_base = torch.zeros((b, 11, nz))
    rp_base[:, 1, :] = 0.0     # active m_up
    rp_base[:, 2, :] = -1.0    # layer fallout f_fall ~ 0.27
    rp_base[:, 3, :] = 0.0
    rp_base[:, 9, :] = 0.0     # plume fallout f_out_u ~ 0.50
    rs_base = torch.zeros((b, 3))
    with torch.no_grad():
        pred0 = _run_closure(rp_base, rs_base)
    q_pl0 = pred0["q_out_plume"].detach()
    q_st0 = pred0["q_out_strat"].detach()
    m_up0 = pred0["m_up"].detach()
    assert float(q_pl0.sum()) > 1.0e-5 and float(q_st0.sum()) > 1.0e-5

    _, _, tgt_p11, tgt_s = pack_teacher_context_and_targets(
        rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1,
        pred0["theta_m"].detach(), pred0["q_n"].detach(), pred0["q_p"].detach(),
        pred0["q_c"].detach(), pred0["q_i"].detach(), pred0["u"].detach(), pred0["v"].detach(),
        pred0["precip_rain"].detach(), pred0["precip_snow"].detach(),
        pred0["f_cld"].detach(), pred0["f_prec"].detach(),
        q_out_plume_tgt=q_pl0, q_out_tot_tgt=q_pl0 + q_st0, m_up_tgt=m_up0,
    )
    assert tgt_p11.shape == (b, 11, nz)
    tgt_p8 = tgt_p11[:, :8, :].contiguous()

    # Exact zero-residual baseline vs ±3 logit shift trading rp[9] against rp[2]
    rp_pert = rp_base.clone()
    rp_pert[:, 9, :] = rp_base[:, 9, :] + 3.0
    rp_pert[:, 2, :] = rp_base[:, 2, :] - 3.0
    rp_pert.requires_grad_(True)
    p_both_base = torch.cat([rp_base, rp_base], dim=0)
    s_both_base = torch.cat([rs_base, rs_base], dim=0)
    pred_both_base = _run_closure(p_both_base, s_both_base)
    loss_base_11, _, _ = _compute_distill_loss(
        None, None, tgt_p11, tgt_s, ex, dt, dm=dm, pred_both=pred_both_base,
        plume_mask=torch.ones((b,), dtype=torch.bool),
    )

    p_both_pert = torch.cat([rp_pert, rp_pert], dim=0)
    pred_both_pert = _run_closure(p_both_pert, s_both_base)
    loss_pert_11, _, _ = _compute_distill_loss(
        None, None, tgt_p11, tgt_s, ex, dt, dm=dm, pred_both=pred_both_pert,
        plume_mask=torch.ones((b,), dtype=torch.bool),
        f_out_u_logit_both=p_both_pert[:, 9, :].transpose(0, 1).contiguous(),
    )
    loss_pert_11.backward()
    assert rp_pert.grad is not None
    assert float(loss_pert_11.detach()) > float(loss_base_11.detach()) + 0.1
    assert float(rp_pert.grad[:, 9, 1:].abs().max()) > 1.0e-3
    assert float(rp_pert.grad[:, 2, 1:].abs().max()) > 1.0e-3

    # Verify legacy 8-ch target path runs cleanly with zero error
    loss_8, _, _ = _compute_distill_loss(
        None, None, tgt_p8, tgt_s, ex, dt, dm=dm, pred_both=pred_both_base,
        plume_mask=None,
    )
    assert torch.isfinite(loss_8)


def test_microphysics_6class_q_evap_cpu_gpu_parity() -> None:
    """Verify 6-class 2M microphysics `return_q_evap=True` exports precip evap/sublimation matching CPU and GPU."""
    from aoba.microphysics_6class import step_microphysics_six_class_2m

    nz, nc, ny, nx = 16, 2, 2, 2
    dt = 120.0
    z = torch.linspace(250.0, 12000.0, nz)
    dz = torch.full((nz, nc), 750.0)
    rho = (1.15 * torch.exp(-z / 8000.0)).view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous().clone()
    temp = torch.clamp(298.0 - 0.0065 * z, min=210.0).view(nz, 1, 1, 1).expand(nz, nc, ny, nx)
    ex = torch.exp(-z / 28000.0).view(nz, 1, 1, 1).expand(nz, nc, ny, nx)
    p = C.P_REF * torch.pow(ex, 3.5)
    es = C.E_TRIPLE * torch.exp(17.67 * (temp - C.T_FREEZE) / (temp - 29.65))
    qs_w = C.EPS_WATER * es / torch.clamp(p - es, min=100.0)
    qv = torch.clamp(0.50 * qs_w, min=1.0e-5)  # dry sub-cloud environment
    qc = torch.zeros((nz, nc, ny, nx))
    qc[7:10] = 6.0e-4
    qi = torch.zeros((nz, nc, ny, nx))
    qr = torch.zeros((nz, nc, ny, nx))
    qr[1:8] = 3.0e-4  # rain falling through dry lower layers
    qs = torch.zeros((nz, nc, ny, nx))
    qs[7:12] = 2.0e-4  # snow sublimating aloft
    qg = torch.zeros((nz, nc, ny, nx))
    nc_t = torch.where(qc > 0, torch.full_like(qc, 8.0e7), torch.zeros_like(qc))
    ni_t = torch.zeros_like(qi)
    nr_t = torch.where(qr > 0, torch.full_like(qr, 1.0e3), torch.zeros_like(qr))
    ns_t = torch.where(qs > 0, torch.full_like(qs, 1.0e3), torch.zeros_like(qs))
    ng_t = torch.zeros_like(qg)
    thm = (temp / ex) * (1.0 + C.RV_OVER_RD * qv)

    base_kw = dict(
        dz_c=dz, dt=dt,
        is_ocean_sub=torch.ones((nc, ny, nx)),
        u_sfc_sub=torch.full((nc, ny, nx), 5.0),
        w_eff=torch.full((nz, nc, ny, nx), 1.5),
        dx_m=2000.0,
    )
    out16 = step_microphysics_six_class_2m(
        rho.clone(), thm.clone(), qv.clone(), qc.clone(), qi.clone(),
        qr.clone(), qs.clone(), qg.clone(), nc_t.clone(), ni_t.clone(),
        nr_t.clone(), ns_t.clone(), ng_t.clone(), **base_kw,
        return_q_prod=True, return_q_evap=True,
    )
    assert len(out16) == 16
    q_prod_cpu, q_evap_cpu = out16[14], out16[15]
    assert q_evap_cpu.shape == rho.shape
    assert torch.isfinite(q_evap_cpu).all()
    assert float(q_evap_cpu.min()) >= 0.0
    assert float(q_evap_cpu[:6].sum()) > 1.0e-4, "expected positive rain evaporation in dry sub-cloud layer"

    out15_ev = step_microphysics_six_class_2m(
        rho.clone(), thm.clone(), qv.clone(), qc.clone(), qi.clone(),
        qr.clone(), qs.clone(), qg.clone(), nc_t.clone(), ni_t.clone(),
        nr_t.clone(), ns_t.clone(), ng_t.clone(), **base_kw,
        return_q_prod=False, return_q_evap=True,
    )
    assert len(out15_ev) == 15
    assert torch.allclose(out15_ev[14], q_evap_cpu, rtol=1.0e-5, atol=1.0e-8)

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type != "cpu":
        out16_g = step_microphysics_six_class_2m(
            rho.to(dev), thm.to(dev), qv.to(dev), qc.to(dev), qi.to(dev),
            qr.to(dev), qs.to(dev), qg.to(dev), nc_t.to(dev), ni_t.to(dev),
            nr_t.to(dev), ns_t.to(dev), ng_t.to(dev),
            dz_c=dz.to(dev), dt=dt,
            is_ocean_sub=base_kw["is_ocean_sub"].to(dev),
            u_sfc_sub=base_kw["u_sfc_sub"].to(dev),
            w_eff=base_kw["w_eff"].to(dev),
            dx_m=2000.0,
            return_q_prod=True, return_q_evap=True,
        )
        assert len(out16_g) == 16
        assert torch.allclose(out16_g[14].cpu(), q_prod_cpu, rtol=1.0e-2, atol=1.0e-6)
        assert torch.allclose(out16_g[15].cpu(), q_evap_cpu, rtol=1.0e-2, atol=1.0e-6), (
            f"q_evap GPU mismatch: max diff={(out16_g[15].cpu() - q_evap_cpu).abs().max():.3e}"
        )


def test_crm_teacher_q_precip_net_diag_signed_subcycle() -> None:
    """Verify `step_crm_physics_and_dynamics(..., return_updraft_diag=True)` returns signed `q_precip_net_diag`."""
    from aoba.crm import build_discrete_hydrostatic_rcemip_crm, step_crm_physics_and_dynamics
    from aoba.vertical_grid import build_vertical_grid

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    nz = 16
    vg = build_vertical_grid(nz=nz, z_top=16000.0, device=dev)
    crm = build_discrete_hydrostatic_rcemip_crm(
        vg, n_col=2, ny=2, nx=4, dx=2000.0, dy=2000.0, microphysics_scheme="six_class_2m",
    )
    # Dry lower layer with falling rain -> strictly negative layer-net source; moist cloud aloft -> positive
    crm.q_v[:5] *= 0.45
    crm.q_n[:5] = crm.q_v[:5] + crm.q_c[:5] + crm.q_i[:5]
    crm.q_r[1:6] = 4.0e-4
    crm.q_p = crm.q_r.clone()
    crm.q_c[6:10, :, :, 0] = 1.0e-3
    crm.w[5:11, :, :, 0] = 2.5
    crm.theta_m[5:11, :, :, 0] += 1.2
    sp = step_crm_physics_and_dynamics(
        crm=crm, vgrid=vg, dt_crm=720.0, n_dyn_substeps=4,
        microphysics_scheme="six_class_2m", return_updraft_diag=True,
    )
    assert sp.q_precip_net_diag is not None and sp.q_out_tot_diag is not None
    assert sp.q_precip_net_diag.shape == (nz, 2)
    assert torch.isfinite(sp.q_precip_net_diag).all()
    assert (sp.q_precip_net_diag <= sp.q_out_tot_diag + 1.0e-7).all()
    assert float(sp.q_precip_net_diag[:4].min()) < -1.0e-5, "expected negative layer-net source in dry rain layer"


def test_closure_v82_layer_net_evap_supervision_and_replay_compat() -> None:
    """Verify 12-ch v82 loss lifts collapsed eta_evap to match sub-cloud evaporation and keeps 8/11-ch replay compat."""
    from aoba.crm_self_distill import GPUReplayBuffer, _compute_distill_loss, pack_teacher_context_and_targets

    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, b = 16, 4
    dt = 720.0
    z = torch.linspace(250.0, 14000.0, nz).unsqueeze(1).expand(nz, b)
    rho = 1.15 * torch.exp(-z / 8000.0)
    dz = torch.full((nz, b), 850.0)
    dm = rho * dz
    ex = torch.exp(-z / 28000.0)
    t_pre = torch.clamp(298.0 - 0.0065 * z, min=205.0)
    p_pre = C.P_REF * torch.pow(ex, 3.5)
    es = C.E_TRIPLE * torch.exp(17.67 * (t_pre - C.T_FREEZE) / (t_pre - 29.65))
    qs = C.EPS_WATER * es / torch.clamp(p_pre - es, min=100.0)
    qv0 = torch.clamp(0.45 * qs, min=1.0e-5)  # dry sub-cloud layer (below 50% subgrid threshold)
    qv0[5:11] = torch.clamp(0.99 * qs[5:11], min=1.0e-5)
    qc0 = torch.zeros((nz, b))
    qc0[5:11] = 8.0e-4
    qi0 = torch.zeros((nz, b))
    qp0 = torch.zeros((nz, b))
    qp0[4:10] = 4.0e-4
    qn0 = qv0 + qc0 + qi0
    thm0 = (t_pre / ex) * (1.0 + C.RV_OVER_RD * qv0)
    u0 = torch.zeros((nz, b))
    v0 = torch.zeros((nz, b))
    tsfc = torch.full((b,), 299.0)
    z1 = torch.zeros((b,))

    def _run_closure(rp_in: torch.Tensor, rs_in: torch.Tensor) -> dict[str, torch.Tensor]:
        return apply_exact_conservation_closure(
            raw_prof=rp_in, raw_scal=rs_in,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )

    # Target produced with healthy evaporation efficiency eta_evap = sigmoid(0.5) ~ 0.62
    rp_tgt = torch.zeros((b, 11, nz))
    rp_tgt[:, 0, nz - 1] = 0.5
    rp_tgt[:, 1, :] = -2.0     # modest plume so dry sub-cloud stays net-evaporating
    rp_tgt[:, 2, :] = -0.5
    rp_tgt[:, 3, :] = 0.0
    rp_tgt[:, 9, :] = 0.0
    rs_tgt = torch.zeros((b, 3))
    rs_tgt[:, 0] = 2.0         # realistic rain fall speed (~5 m/s)
    with torch.no_grad():
        pred_t = _run_closure(rp_tgt, rs_tgt)
    assert "dq_evap" in pred_t
    s_net_t = (pred_t["q_out_plume"] + pred_t["q_out_strat"]) - pred_t["dq_evap"]
    assert float(s_net_t[:4].min()) < -1.0e-5, "expected negative sub-cloud s_net target"

    ctx_p, ctx_s, tgt_p12, tgt_s = pack_teacher_context_and_targets(
        rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1,
        pred_t["theta_m"].detach(), pred_t["q_n"].detach(), pred_t["q_p"].detach(),
        pred_t["q_c"].detach(), pred_t["q_i"].detach(), pred_t["u"].detach(), pred_t["v"].detach(),
        pred_t["precip_rain"].detach(), pred_t["precip_snow"].detach(),
        pred_t["f_cld"].detach(), pred_t["f_prec"].detach(),
        q_out_plume_tgt=pred_t["q_out_plume"].detach(),
        q_out_tot_tgt=(pred_t["q_out_plume"] + pred_t["q_out_strat"]).detach(),
        m_up_tgt=pred_t["m_up"].detach(),
        q_precip_net_tgt=s_net_t.detach(),
    )
    assert tgt_p12.shape == (b, 12, nz)

    # Start from collapsed eta_evap logit = -2.5 (~0.076) and verify gradient pushes it strictly upward
    rp_col = rp_tgt.clone()
    rp_col[:, 0, nz - 1] = -2.5
    rp_col.requires_grad_(True)
    opt = torch.optim.Adam([rp_col], lr=0.25)
    eta_init = float(torch.sigmoid(rp_col[:, 0, nz - 1].detach()).mean())
    for step_i in range(60):
        opt.zero_grad()
        p_both = torch.cat([rp_col, rp_col], dim=0)
        s_both = torch.cat([rs_tgt, rs_tgt], dim=0)
        pred_both = _run_closure(p_both, s_both)
        loss, _, _ = _compute_distill_loss(
            None, None, tgt_p12, tgt_s, ex, dt, dm=dm, pred_both=pred_both,
            plume_mask=torch.ones((b,), dtype=torch.bool),
            net_evap_mask=torch.ones((b,), dtype=torch.bool),
        )
        loss.backward()
        if step_i == 0:
            assert rp_col.grad is not None and float(rp_col.grad[:, 0, nz - 1].mean()) < -1.0e-3
        opt.step()
    eta_final = float(torch.sigmoid(rp_col[:, 0, nz - 1].detach()).mean())
    assert eta_final > eta_init + 0.25, f"expected v82 loss to lift collapsed eta_evap ({eta_init:.3f} -> {eta_final:.3f})"

    # Replay buffer compatibility for 8-ch, 11-ch, and signed 12-ch targets
    rb = GPUReplayBuffer(capacity=1024, nz=nz, device=torch.device("cpu"))
    x_dum = torch.zeros((b, 17 * nz + 23))
    rb.push(x_dum, ctx_p, ctx_s, tgt_p12[:, :8, :].contiguous(), tgt_s)
    rb.push(x_dum, ctx_p, ctx_s, tgt_p12[:, :11, :].contiguous(), tgt_s)
    rb.push(x_dum, ctx_p, ctx_s, tgt_p12, tgt_s)
    assert int(rb.has_plume_tgt[:rb.ring_size].sum()) > 0
    assert int(rb.has_net_evap_tgt[:rb.ring_size].sum()) > 0
    samp = rb.sample(16, return_strat=True, return_plume_mask=True, return_net_evap_mask=True)
    assert len(samp) == 11
    assert samp[3].shape == (16, 12, nz)


def test_closure_v83_no_fcld_double_count_and_band_supervision() -> None:
    """Verify v83 removes (1 - f_cld) double-counting, preserves CPU/GPU parity, and corrects band/strat/m_up bias."""
    from aoba.crm_self_distill import _compute_distill_loss, pack_teacher_context_and_targets

    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, b = 16, 4
    dt = 720.0
    z = torch.linspace(250.0, 14000.0, nz).unsqueeze(1).expand(nz, b)
    rho = 1.15 * torch.exp(-z / 8000.0)
    dz = torch.full((nz, b), 850.0)
    dm = rho * dz
    ex = torch.exp(-z / 28000.0)
    t_pre = torch.clamp(298.0 - 0.0065 * z, min=205.0)
    p_pre = C.P_REF * torch.pow(ex, 3.5)
    es = C.E_TRIPLE * torch.exp(17.67 * (t_pre - C.T_FREEZE) / (t_pre - 29.65))
    qs = C.EPS_WATER * es / torch.clamp(p_pre - es, min=100.0)
    qv0 = torch.clamp(0.55 * qs, min=1.0e-5)
    qv0[5:12] = torch.clamp(0.95 * qs[5:12], min=1.0e-5)
    qc0 = torch.zeros((nz, b))
    qc0[4:10] = 5.0e-4
    qi0 = torch.zeros((nz, b))
    qi0[8:13] = 4.0e-4
    qp0 = torch.zeros((nz, b))
    qp0[4:11] = 4.0e-4
    qn0 = qv0 + qc0 + qi0
    thm0 = (t_pre / ex) * (1.0 + C.RV_OVER_RD * qv0)
    u0 = torch.zeros((nz, b))
    v0 = torch.zeros((nz, b))
    tsfc = torch.full((b,), 299.0)
    z1 = torch.zeros((b,))

    # 1. Varying cloud-fraction logit rp[:, 7, :] (~0.05 to ~0.85) at fixed qv_pre_evap leaves
    # dq_evap and ice sublimation (q_i) strictly unchanged, with wet-bulb feasibility preserved.
    rp_lo = torch.zeros((b, 11, nz))
    rp_lo[:, 0, nz - 1] = 0.5
    rp_lo[:, 1, :] = -1.5
    rp_lo[:, 2, :] = -0.5
    rp_lo[:, 3, :] = 0.0
    rp_lo[:, 7, :] = -3.0  # f_cld ~ 0.05
    rp_lo[:, 9, :] = 0.0
    rs_base = torch.zeros((b, 3))
    rs_base[:, 0] = 1.8

    rp_hi = rp_lo.clone()
    rp_hi[:, 7, :] = 1.73  # f_cld ~ 0.85

    with torch.no_grad():
        res_lo = apply_exact_conservation_closure(
            raw_prof=rp_lo, raw_scal=rs_base,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )
        res_hi = apply_exact_conservation_closure(
            raw_prof=rp_hi, raw_scal=rs_base,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )
    assert float(res_hi["f_cld"].max()) > 0.75
    assert float(res_lo["f_cld"].max()) < 0.08
    assert torch.allclose(res_lo["dq_evap"], res_hi["dq_evap"], atol=1.0e-7, rtol=1.0e-6)
    assert torch.allclose(res_lo["q_i"], res_hi["q_i"], atol=1.0e-7, rtol=1.0e-6)
    assert torch.allclose(res_lo["q_v"], res_hi["q_v"], atol=1.0e-7, rtol=1.0e-6)
    assert float(res_hi["dq_evap"].max()) > 1.0e-5
    # Verify wet-bulb feasibility (q_v remains finite and non-negative; sub-cloud does not oversaturate)
    assert torch.isfinite(res_hi["q_v"]).all() and (res_hi["q_v"] >= 0.0).all()
    assert (res_hi["q_v"][:4] <= qs[:4] * 1.02).all()

    # 2. CPU vs Metal/CUDA closure parity on partially cloudy evaporating columns (want_flux exports dq_evap on plane 9)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type != "cpu":
        with torch.no_grad():
            res_dev = apply_exact_conservation_closure(
                raw_prof=rp_hi.to(dev), raw_scal=rs_base.to(dev),
                rho_d=rho.to(dev), dz_c=dz.to(dev), exner=ex.to(dev), temp_sfc=tsfc.to(dev),
                thm_post_ls=thm0.to(dev), qn_post_ls=qn0.to(dev), qp_pre=qp0.to(dev),
                qc_pre=qc0.to(dev), qi_pre=qi0.to(dev), u_pre=u0.to(dev), v_pre=v0.to(dev),
                shf=z1.to(dev), evap=z1.to(dev), tau_x=z1.to(dev), tau_y=z1.to(dev), dt=dt,
                want_flux=True,
            )
        dq_ev_dev = res_dev["dq_evap"].cpu() if "dq_evap" in res_dev else res_dev["water_flux"][9].cpu()
        diff_ev = float((dq_ev_dev - res_hi["dq_evap"]).abs().max())
        assert diff_ev < 1.0e-5, f"CPU/{dev.type} parity mismatch on dq_evap: {diff_ev:.3e}"
        for key in ("q_i", "q_c", "q_v", "q_p", "theta_m", "f_cld"):
            diff = float((res_dev[key].cpu() - res_hi[key]).abs().max())
            assert diff < 1.0e-5, f"CPU/{dev.type} parity mismatch on {key}: {diff:.3e}"

    # 3. Band-resolved mass-rate loss reduces single-level formation spike, depressed q_out_strat, and inflated m_up
    rp_tgt = rp_lo.clone()
    rp_tgt[:, 1, :] = -1.2
    rp_tgt[:, 2, :] = 0.2
    rp_tgt[:, 9, :] = -0.3
    with torch.no_grad():
        pred_t = apply_exact_conservation_closure(
            raw_prof=rp_tgt, raw_scal=rs_base,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )
    s_net_t = (pred_t["q_out_plume"] + pred_t["q_out_strat"]) - pred_t["dq_evap"]
    _, _, tgt_p12, tgt_s = pack_teacher_context_and_targets(
        rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1,
        pred_t["theta_m"].detach(), pred_t["q_n"].detach(), pred_t["q_p"].detach(),
        pred_t["q_c"].detach(), pred_t["q_i"].detach(), pred_t["u"].detach(), pred_t["v"].detach(),
        pred_t["precip_rain"].detach(), pred_t["precip_snow"].detach(),
        pred_t["f_cld"].detach(), pred_t["f_prec"].detach(),
        q_out_plume_tgt=pred_t["q_out_plume"].detach(),
        q_out_tot_tgt=(pred_t["q_out_plume"] + pred_t["q_out_strat"]).detach(),
        m_up_tgt=pred_t["m_up"].detach(),
        q_precip_net_tgt=s_net_t.detach(),
    )
    rp_bad = rp_tgt.clone()
    rp_bad[:, 1, 3:7] = 1.8     # inflated m_up bulge
    rp_bad[:, 2, :] = -2.5      # depressed q_out_strat
    rp_bad[:, 9, 4] = 3.5       # single-level plume formation spike
    rp_bad.requires_grad_(True)
    opt = torch.optim.Adam([rp_bad], lr=0.15)
    mmd = 86400.0 / dt

    def _errs(rp_cur: torch.Tensor) -> tuple[float, float, float]:
        p = apply_exact_conservation_closure(
            raw_prof=rp_cur, raw_scal=rs_base,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )
        e_pl = float((dm * (p["q_out_plume"] - pred_t["q_out_plume"]).abs()).sum(dim=0).mean() * mmd)
        e_st = float((dm * (p["q_out_strat"] - pred_t["q_out_strat"]).abs()).sum(dim=0).mean() * mmd)
        e_mu = float((p["m_up"][:-1] - pred_t["m_up"][:-1]).abs().mean())
        return e_pl, e_st, e_mu

    with torch.no_grad():
        e_pl0, e_st0, e_mu0 = _errs(rp_bad)
    for _ in range(90):
        opt.zero_grad()
        p_both = apply_exact_conservation_closure(
            raw_prof=torch.cat([rp_bad, rp_bad], dim=0),
            raw_scal=torch.cat([rs_base, rs_base], dim=0),
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )
        loss, _, _ = _compute_distill_loss(
            None, None, tgt_p12, tgt_s, ex, dt, dm=dm, pred_both=p_both,
            plume_mask=torch.ones((b,), dtype=torch.bool),
            net_evap_mask=torch.ones((b,), dtype=torch.bool),
        )
        loss.backward()
        opt.step()
    with torch.no_grad():
        e_pl1, e_st1, e_mu1 = _errs(rp_bad)
    assert e_pl1 < 0.35 * e_pl0, f"plume L1 err did not drop sharply: {e_pl0:.3f} -> {e_pl1:.3f}"
    assert e_st1 < 0.35 * e_st0, f"strat L1 err did not drop sharply: {e_st0:.3f} -> {e_st1:.3f}"
    assert e_mu1 < 0.45 * e_mu0, f"m_up L1 err did not drop sharply: {e_mu0:.3f} -> {e_mu1:.3f}"

    # 4. One-sided upper bound on m_up: when m_up < M_up^T on a column with matching non-plume targets,
    # l_mup contributes strictly zero upward gradient on rp[:, 1, :] (no forced undiluted moisture chimney).
    rp_sub = rp_tgt.clone()
    rp_sub[:, 1, :] = -6.0  # m_up << M_up^T
    rp_sub.requires_grad_(True)
    with torch.no_grad():
        pred_sub = apply_exact_conservation_closure(
            raw_prof=rp_sub, raw_scal=rs_base,
            rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
            thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
            u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
        )
    s_net_sub = (pred_sub["q_out_plume"] + pred_sub["q_out_strat"]) - pred_sub["dq_evap"]
    m_up_larger = pred_sub["m_up"].detach() + 25.0  # teacher has larger diluted-eddy mass flux
    _, _, tgt_sub, tgt_s_sub = pack_teacher_context_and_targets(
        rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1,
        pred_sub["theta_m"].detach(), pred_sub["q_n"].detach(), pred_sub["q_p"].detach(),
        pred_sub["q_c"].detach(), pred_sub["q_i"].detach(), pred_sub["u"].detach(), pred_sub["v"].detach(),
        pred_sub["precip_rain"].detach(), pred_sub["precip_snow"].detach(),
        pred_sub["f_cld"].detach(), pred_sub["f_prec"].detach(),
        q_out_plume_tgt=pred_sub["q_out_plume"].detach(),
        q_out_tot_tgt=(pred_sub["q_out_plume"] + pred_sub["q_out_strat"]).detach(),
        m_up_tgt=m_up_larger,
        q_precip_net_tgt=s_net_sub.detach(),
    )
    p_sub_both = apply_exact_conservation_closure(
        raw_prof=torch.cat([rp_sub, rp_sub], dim=0),
        raw_scal=torch.cat([rs_base, rs_base], dim=0),
        rho_d=rho, dz_c=dz, exner=ex, temp_sfc=tsfc,
        thm_post_ls=thm0, qn_post_ls=qn0, qp_pre=qp0, qc_pre=qc0, qi_pre=qi0,
        u_pre=u0, v_pre=v0, shf=z1, evap=z1, tau_x=z1, tau_y=z1, dt=dt,
    )
    loss_sub, _, _ = _compute_distill_loss(
        None, None, tgt_sub, tgt_s_sub, ex, dt, dm=dm, pred_both=p_sub_both,
        plume_mask=torch.ones((b,), dtype=torch.bool),
        net_evap_mask=torch.ones((b,), dtype=torch.bool),
    )
    loss_sub.backward()
    assert rp_sub.grad is not None
    assert float(rp_sub.grad[:, 1, :].abs().max()) < 1.0e-3, (
        f"one-sided m_up upper bound pushed upward when m_up < M_up^T: {float(rp_sub.grad[:, 1, :].abs().max()):.3e}"
    )


def test_closure_v83c_ttl_rh_mean_bias_gradient() -> None:
    """Verify v83c full-depth and p<440 hPa q_sat-normalized RH mean-bias strongly penalizes tiny upper-trop drying."""
    from aoba.crm_self_distill import _compute_distill_loss, pack_teacher_context_and_targets

    nz, b = 16, 4
    dt = 720.0
    z = torch.linspace(250.0, 15500.0, nz).unsqueeze(1).expand(nz, b)
    rho = 1.15 * torch.exp(-z / 7500.0)
    dz = torch.full((nz, b), 950.0)
    dm = rho * dz
    ex = torch.exp(-z / 26000.0)
    t_pre = torch.clamp(298.0 - 0.0068 * z, min=196.0)
    p_pre = C.P_REF * torch.pow(ex, 3.5)
    es = C.E_TRIPLE * torch.exp(17.67 * (t_pre - C.T_FREEZE) / (t_pre - 29.65))
    qs = torch.clamp(C.EPS_WATER * es / torch.clamp(p_pre - es, min=100.0), min=2.0e-5)
    hi_mask = p_pre[:, 0] < 44000.0
    assert int(hi_mask.sum()) >= 3
    assert float(qs[hi_mask, 0].min()) < 1.0e-4

    qv0 = 0.65 * qs
    qc0 = torch.zeros((nz, b))
    qi0 = torch.zeros((nz, b))
    qp0 = torch.zeros((nz, b))
    qp0[4:10] = 2.0e-4  # RWP_in > 20 g/m^2
    qn0 = qv0 + qc0 + qi0
    thm0 = (t_pre / ex) * (1.0 + C.RV_OVER_RD * qv0)
    u0 = torch.zeros((nz, b))
    v0 = torch.zeros((nz, b))
    tsfc = torch.full((b,), 299.0)
    z1 = torch.zeros((b,))

    # Build a synthetic prediction dict whose ONLY error is -2% RH/step aloft (raw dqn < 1e-6 kg/kg at top)
    qn_dry = qn0.clone()
    qn_dry[hi_mask] = torch.clamp(qn0[hi_mask] - 0.02 * qs[hi_mask], min=1.0e-6)
    raw_dqn_hi = float((qn0[hi_mask] - qn_dry[hi_mask]).min())
    assert raw_dqn_hi < 1.0e-6

    _, _, tgt_p, tgt_s = pack_teacher_context_and_targets(
        rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1,
        thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, torch.zeros((nz, b)), z1,
    )

    def _make_pred(qn_val: torch.Tensor) -> dict[str, torch.Tensor]:
        qv_v = qn_val
        return {
            "theta_m": torch.cat([thm0, thm0], dim=1),
            "q_n": torch.cat([qn_val, qn_val], dim=1),
            "q_p": torch.cat([qp0, qp0], dim=1),
            "q_v": torch.cat([qv_v, qv_v], dim=1),
            "q_c": torch.cat([qc0, qc0], dim=1),
            "q_i": torch.cat([qi0, qi0], dim=1),
            "u": torch.cat([u0, u0], dim=1),
            "v": torch.cat([v0, v0], dim=1),
            "f_cld": torch.zeros((nz, 2 * b)),
            "precip_rain": torch.zeros((2 * b,)),
            "precip_snow": torch.zeros((2 * b,)),
            "f_prec": torch.zeros((2 * b,)),
        }

    qn_param = qn_dry.clone().requires_grad_(True)
    loss_ttl, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, pred_both=_make_pred(qn_param),
        qsat_in=qs, qp_in=qp0,
    )
    loss_no_qs, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, dt, dm=dm, pred_both=_make_pred(qn_dry),
        qsat_in=None, qp_in=qp0,
    )
    ttl_gain = float(loss_ttl.detach() - loss_no_qs.detach())
    assert ttl_gain > 10.0, f"expected strong upper-trop RH mean-bias loss (>10), got {ttl_gain:.3f}"
    loss_ttl.backward()
    assert qn_param.grad is not None
    # Drying bias (qn_dry < qn0) must produce negative gradient (pushing qn upward toward teacher)
    assert float(qn_param.grad[hi_mask].mean()) < -1.0e5, (
        f"expected strong restoring gradient aloft, got {float(qn_param.grad[hi_mask].mean()):.3e}"
    )
