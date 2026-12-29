"""Regression tests for CRM OSSP closure v68 (cloud-ice sedimentation, per-level f_sed, regime bias loss, m_up smoothness)."""

from __future__ import annotations

import pytest
import torch

from aoba import constants as C
from aoba.crm_self_distill import (
    CRM_DISTILL_CLOSURE_VERSION,
    _N_PROF_OUT,
    _compute_distill_loss,
    apply_exact_conservation_closure,
)
from aoba.kernels import (
    dispatch_crm_distill_closure_metal,
    dispatch_crm_ens_mean_unc_transpose_metal,
)


def _build_cold_mixed_column(device: torch.device = torch.device("cpu")):
    """Build a 6-level column spanning warm (>273.15 K) at bottom to cold (<230 K) at top."""
    nz, nc = 6, 2
    rho = torch.tensor([[1.15], [1.00], [0.85], [0.70], [0.55], [0.40]], device=device).expand(nz, nc).contiguous()
    dz = torch.full((nz, nc), 1500.0, device=device)
    temp = torch.tensor([[286.0], [278.0], [268.0], [250.0], [230.0], [215.0]], device=device).expand(nz, nc).contiguous()
    ex = torch.tensor([[0.98], [0.92], [0.86], [0.78], [0.68], [0.58]], device=device).expand(nz, nc).contiguous()
    pres = C.P_REF * torch.pow(ex, 3.5)
    # Supersaturated upper ice layers + moist lower layers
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
    u0 = torch.zeros((nz, nc), device=device)
    v0 = torch.zeros((nz, nc), device=device)
    tsfc = torch.full((nc,), 290.0, device=device)
    z1 = torch.zeros((nc,), device=device)
    return rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1


def _total_water_and_enthalpy(out: dict[str, torch.Tensor], rho: torch.Tensor, dz: torch.Tensor, ex: torch.Tensor, dt: float):
    dm = rho * dz
    w_tot = (dm * (out["q_n"] + out["q_p"])).sum(dim=0) + (out["precip_rain"] + out["precip_snow"]) * dt
    t_out = (out["theta_m"] * ex) / (1.0 + C.RV_OVER_RD * out["q_v"])
    # Liquid-ice temperature enthalpy + falling surface water latent terms
    h_air = (dm * (C.CP_D * t_out - C.L_V0 * (out["q_c"] + out["q_i"]) - C.L_F0 * out["q_i"])).sum(dim=0)
    h_p = C.L_F0 * (out["precip_snow"] * dt)
    return w_tot, h_air - h_p


def test_closure_v68_ice_sedimentation_conservation_and_melting() -> None:
    """rp[8] moves cloud ice downward, melts into q_c across 273.15 K, updates f_cld, and conserves water + enthalpy."""
    assert CRM_DISTILL_CLOSURE_VERSION == 68
    assert _N_PROF_OUT == 11

    dt = 720.0
    rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1 = _build_cold_mixed_column()
    rp_no_sed = torch.zeros((2, 11, 6))
    rp_no_sed[:, 1, :] = -20.0  # disable plume ascent
    rp_no_sed[:, 2, :] = -20.0  # disable stratiform autoconversion
    rp_no_sed[:, 3, :] = 1.0    # keep subgrid cloud
    rp_no_sed[:, 7, :] = 0.0    # f_cld ~ 0.5 * cap
    rp_no_sed[:, 8, :] = -20.0  # disable ice sedimentation
    rp_no_sed[:, 10, :] = 0.0
    rs = torch.tensor([[-20.0, -2.0, 0.0], [-20.0, -2.0, 0.0]])  # disable precip fallout

    rp_sed = rp_no_sed.clone()
    rp_sed[:, 8, :] = 3.0  # strong downward cloud-ice sedimentation (sigmoid(3) ~ 0.95)

    out_no = apply_exact_conservation_closure(
        rp_no_sed, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt,
    )
    out_yes = apply_exact_conservation_closure(
        rp_sed, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt,
    )

    dm = rho * dz
    # Water mass conserved strictly across both no-sed and active-sed runs
    w_in = (dm * (qn0 + qp0)).sum(dim=0)
    w_no, h_no = _total_water_and_enthalpy(out_no, rho, dz, ex, dt)
    w_yes, h_yes = _total_water_and_enthalpy(out_yes, rho, dz, ex, dt)
    assert torch.allclose(w_no, w_in, rtol=1.0e-5, atol=1.0e-5)
    assert torch.allclose(w_yes, w_in, rtol=1.0e-5, atol=1.0e-5)
    # Enthalpy conserved strictly across sedimentation + Stefan melting
    assert torch.allclose(h_yes, h_no, rtol=1.0e-4, atol=5.0e1)

    # Top-level cloud ice drops strongly while lower warm level receives melted liquid water
    assert float(out_yes["q_i"][5, 0]) < 0.15 * float(out_no["q_i"][5, 0])
    assert float(out_yes["q_c"][1, 0]) > float(out_no["q_c"][1, 0])
    # Post-sedimentation cloud fraction responds downward at drained top level
    assert float(out_yes["f_cld"][5, 0]) <= float(out_no["f_cld"][5, 0]) + 1.0e-6


def test_closure_v68_per_level_fsed_decouples_low_and_high_fallout() -> None:
    """rp[10] increases low-level rain fallout while keeping high-level snow/precip retained."""
    dt = 720.0
    rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1 = _build_cold_mixed_column()
    rp = torch.zeros((2, 11, 6))
    rp[:, 1, :] = -20.0
    rp[:, 2, :] = -20.0
    rp[:, 8, :] = -20.0
    rp[:, 0, :] = -20.0  # suppress subcloud evap for crisp mass test
    rp[:, 10, 0] = 4.0   # fast fallout at k=0 (warm rain)
    rp[:, 10, 1] = 4.0
    rp[:, 10, 4] = -4.0  # slow fallout at k=4 (upper snow/ice)
    rp[:, 10, 5] = -4.0
    rs = torch.tensor([[0.0, -5.0, 0.0], [0.0, -5.0, 0.0]])  # baseline f_sed = 0.5

    out_split = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt,
    )
    rp_flat = rp.clone()
    rp_flat[:, 10, :] = 0.0
    out_flat = apply_exact_conservation_closure(
        rp_flat, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt,
    )

    assert float(out_split["q_p"][0, 0]) < 0.1 * float(out_flat["q_p"][0, 0])
    assert float(out_split["q_p"][4, 0]) > 1.5 * float(out_flat["q_p"][4, 0])
    assert float(out_split["precip_rain"][0]) > float(out_flat["precip_rain"][0])


def test_closure_v68_gpu_kernel_parity_11ch_and_10ch() -> None:
    """Verify exact CPU <-> GPU parity on active backend (CUDA or MPS) for 11-channel and legacy 10-channel closures."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        pytest.skip("No CUDA or MPS GPU backend available")

    torch.manual_seed(123)
    dt = 720.0
    rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1 = _build_cold_mixed_column()
    for n_prof in (11, 10):
        rp_a = torch.randn((2, n_prof, 6)) * 1.5
        rp_b = torch.randn((2, n_prof, 6)) * 1.5
        rs_a = torch.randn((2, 3)) * 1.0
        rs_b = torch.randn((2, 3)) * 1.0
        rp_a[:, 8, :] = 2.0  # exercise cloud-ice sedimentation strongly
        if n_prof >= 11:
            rp_a[:, 10, :2] = 2.5
            rp_a[:, 10, 4:] = -2.5

        cpu_out = apply_exact_conservation_closure(
            rp_a, rs_a, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1, z1, z1, z1, dt, want_flux=True,
        )
        p_mean_soa = torch.empty((n_prof, 6, 2), device=dev, dtype=torch.float32)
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
                f"n_prof={n_prof} mismatch in {k}: max_abs={(gpu_out[k].cpu() - cpu_out[k]).abs().max().item():.3e}"
            )


def test_distill_loss_regime_bias_and_mup_smoothness() -> None:
    """Regime-stratified loss and m_up 2nd-difference penalty produce finite grads and penalize checkerboards."""
    torch.manual_seed(7)
    nz, b = 8, 4
    dt = 720.0
    rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0, z1 = _build_cold_mixed_column()
    # Expand to [8, 4]
    def _exp(t: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(t.T.unsqueeze(1), size=nz, mode="linear", align_corners=True).squeeze(1).T.repeat(1, 2)

    rho8, dz8, ex8 = _exp(rho), _exp(dz), _exp(ex)
    thm8, qn8, qp8, qc8, qi8, u8, v8 = _exp(thm0), _exp(qn0), _exp(qp0), _exp(qc0), _exp(qi0), _exp(u0), _exp(v0)
    # Give half the columns low IWP (<20 g/m^2) and half high IWP (>=20 g/m^2)
    qi8[:, :2] = 0.0
    qp8[:, :2] = 0.0
    dm8 = rho8 * dz8
    tsfc8 = torch.full((b,), 290.0)
    z1_8 = torch.zeros((b,))

    tgt_p = torch.stack([thm8, qn8, qp8, qc8, qi8, u8, v8, torch.full_like(qn8, 0.1)], dim=0).permute(2, 0, 1).contiguous()
    tgt_s = torch.full((b, 3), 1.0e-5)
    strat = torch.ones((b,), dtype=torch.bool)

    def _eval_with_mup(mup_vals: torch.Tensor) -> torch.Tensor:
        rp = torch.zeros((2 * b, 11, nz), requires_grad=True)
        rp_mod = rp.clone()
        rp_mod[:, 1, :] = mup_vals
        rs = torch.zeros((2 * b, 3), requires_grad=True)
        pb = apply_exact_conservation_closure(
            rp_mod, rs, rho8, dz8, ex8, tsfc8, thm8, qn8, qp8, qc8, qi8, u8, v8, z1_8, z1_8, z1_8, z1_8, dt,
        )
        loss, _, _ = _compute_distill_loss(
            None, None, tgt_p, tgt_s, ex8, dt,
            dm=dm8, qn_in=qn8, pred_both=pb, strat_mask=strat,
            f_ice_logit_both=rp_mod[:, 4, :].transpose(0, 1).contiguous(),
            qi_in=qi8, qp_in=qp8,
            m_up_logit_both=rp_mod[:, 1, :].transpose(0, 1).contiguous(),
        )
        loss.backward()
        assert torch.isfinite(loss)
        assert rp.grad is not None and torch.isfinite(rp.grad).all()
        return loss.detach()

    smooth = torch.zeros(nz)
    checker = torch.tensor([5.0, -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, -5.0])
    l_smooth = _eval_with_mup(smooth)
    l_check = _eval_with_mup(checker)
    assert float(l_check) > float(l_smooth)
