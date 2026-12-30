"""Tests for six_class_2m snow/graupel cloud-ice accretion and two_moment vt_cloud_ice parity."""

from __future__ import annotations

import torch

from aoba import constants as C
from aoba import microphysics as mp
from aoba.microphysics_6class import step_microphysics_six_class_2m


def _make_cold_column(temp_k: float, qi0: float = 5.0e-5, qs0: float = 2.0e-4, qg0: float = 1.0e-4):
    nz, nc = 4, 2
    p = torch.full((nz, nc, 1, 1), 40000.0)
    t = torch.full((nz, nc, 1, 1), temp_k)
    ex = (p / C.P_REF) ** C.KAPPA_D
    rd = p / (C.R_D * t)
    e_i = C.E_TRIPLE * torch.exp(21.875 * (t - C.T_FREEZE) / (t - 7.66))
    qv = torch.clamp(C.EPS_WATER * e_i / (p - e_i), min=1.0e-6)
    qc = torch.zeros_like(qv)
    qi = torch.full_like(qv, qi0)
    qr = torch.zeros_like(qv)
    qs = torch.full_like(qv, qs0)
    qg = torch.full_like(qv, qg0)
    nc_t = torch.zeros_like(qv)
    ni_t = torch.full_like(qv, 2.0e4)
    nr_t = torch.zeros_like(qv)
    ns_t = torch.full_like(qv, 1.0e4)
    ng_t = torch.full_like(qv, 2.0e3)
    th = (t / ex) * (1.0 + C.RV_OVER_RD * qv)
    dz = torch.full((nz, 1, 1, 1), 500.0)
    return rd, th, qv, qc, qi, qr, qs, qg, nc_t, ni_t, nr_t, ns_t, ng_t, dz


def test_micro6_ice_accretion_conservation_and_e_sensitivity() -> None:
    """Active E_SI/E_GI accelerates qi -> qs/qg, depletes ni proportionally, and conserves total water."""
    args = _make_cold_column(temp_k=245.15, qi0=6.0e-5, qs0=3.0e-4, qg0=2.0e-4)
    rd, dz = args[0], args[-1]
    mass = rd * dz.view(-1, 1, 1, 1)

    orig_esi, orig_egi, orig_agg = mp.E_SI, mp.E_GI, mp.RATE_ICE_AGGREG
    try:
        mp.RATE_ICE_AGGREG = 0.0  # isolate accretion alone
        mp.E_SI = 0.0
        mp.E_GI = 0.0
        out0 = step_microphysics_six_class_2m(*args, 300.0)

        mp.E_SI = 0.25
        mp.E_GI = 0.15
        out1 = step_microphysics_six_class_2m(*args, 300.0)

        # Solid-phase water + surface precip mass conserved between E=0 and E>0 runs
        def tot_water(out):
            _, qv, qc, qi, qr, qs, qg, *_ , pr, ps = out
            return ((qv + qc + qi + qr + qs + qg) * mass).sum(dim=0) + 300.0 * (pr + ps)

        assert torch.allclose(tot_water(out0), tot_water(out1), rtol=1e-5, atol=1e-6)
        # Accretion moves cloud ice into snow/graupel (~8.6% in 300 s analytically) and reduces n_i proportionally
        assert float(out1[3].mean()) < float(out0[3].mean()) * 0.95
        assert float((out1[5] + out1[6]).mean()) > float((out0[5] + out0[6]).mean())
        assert float(out1[8].mean()) < float(out0[8].mean()) * 0.95
        # Snow/graupel number is unchanged by ice collection (no new snow/graupel particles created)
        assert float(out1[10].sum()) <= float(out0[10].sum()) * 1.001 + 1e-3

        # Zero accretion at warm temperatures T >= T_FREEZE
        warm_args = _make_cold_column(temp_k=280.15, qi0=6.0e-5, qs0=3.0e-4, qg0=2.0e-4)
        mp.E_SI = 0.0
        mp.E_GI = 0.0
        w0 = step_microphysics_six_class_2m(*warm_args, 60.0)
        mp.E_SI = 0.5
        mp.E_GI = 0.5
        w1 = step_microphysics_six_class_2m(*warm_args, 60.0)
        assert torch.allclose(w0[3], w1[3], rtol=1e-6, atol=1e-10)
    finally:
        mp.E_SI, mp.E_GI, mp.RATE_ICE_AGGREG = orig_esi, orig_egi, orig_agg


def test_micro6_ice_accretion_cpu_mps_parity() -> None:
    """Verify exact CPU <-> GPU parity for six_class_2m with snow/graupel ice accretion and pr_out merge."""
    args = _make_cold_column(temp_k=248.15, qi0=6.0e-5, qs0=3.0e-4, qg0=2.0e-4)
    out_cpu = step_microphysics_six_class_2m(*args, 300.0)
    assert all(torch.isfinite(t).all() for t in out_cpu)

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        gargs = tuple(t.to(dev) for t in args)
        out_gpu = step_microphysics_six_class_2m(*gargs, 300.0)
        max_rel = max(
            float((a - b.cpu()).abs().max() / max(float(a.abs().max()), 1e-12))
            for a, b in zip(out_cpu, out_gpu)
        )
        assert max_rel < 5.0e-4, f"six_class_2m CPU/MPS mismatch: max_rel={max_rel}"


def test_two_moment_vt_cloud_ice_unclamped_parity() -> None:
    """Verify two_moment honors vt_cloud_ice=0.75 on CPU (no hidden 0.30 cap) and matches MPS."""
    from aoba.microphysics import step_microphysics_two_moment

    nz, nc = 6, 2
    p = torch.full((nz, nc, 1, 1), 35000.0)
    t = torch.full((nz, nc, 1, 1), 235.15)
    ex = (p / C.P_REF) ** C.KAPPA_D
    rd = p / (C.R_D * t)
    e_i = C.E_TRIPLE * torch.exp(21.875 * (t - C.T_FREEZE) / (t - 7.66))
    qv = torch.clamp(C.EPS_WATER * e_i / (p - e_i), min=1.0e-6)
    qc = torch.zeros_like(qv)
    qi = torch.zeros_like(qv)
    qi[-1] = 1.0e-4
    qp = torch.zeros_like(qv)
    nc_t = torch.zeros_like(qv)
    ni_t = torch.zeros_like(qv)
    ni_t[-1] = 1.0e5
    th = (t / ex) * (1.0 + C.RV_OVER_RD * qv)
    dz = torch.full((nz, 1, 1, 1), 500.0)

    qn = qv + qc + qi
    orig_vt, orig_agg = mp.VT_CLOUD_ICE, mp.RATE_ICE_AGGREG
    try:
        mp.RATE_ICE_AGGREG = 0.0
        mp.VT_CLOUD_ICE = 0.30
        mp.recompute_derived_constants()
        out_slow = step_microphysics_two_moment(rd, th, qn, qp, qv, nc_t, ni_t, dz, 300.0)
        mp.VT_CLOUD_ICE = 0.75
        mp.recompute_derived_constants()
        out_fast = step_microphysics_two_moment(rd, th, qn, qp, qv, nc_t, ni_t, dz, 300.0)
        # Top-layer cloud ice must sediment noticeably faster at vt=0.75 than at vt=0.30
        assert float(out_fast.q_i[-1].mean()) < float(out_slow.q_i[-1].mean()) * 0.85

        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            out_g = step_microphysics_two_moment(
                rd.to(dev), th.to(dev), qn.to(dev), qp.to(dev), qv.to(dev),
                nc_t.to(dev), ni_t.to(dev), dz.to(dev), 300.0,
            )
            pairs = [
                (out_fast.theta_m_c, out_g.theta_m_c),
                (out_fast.q_v, out_g.q_v),
                (out_fast.q_c, out_g.q_c),
                (out_fast.q_i, out_g.q_i),
                (out_fast.q_p, out_g.q_p),
                (out_fast.n_i, out_g.n_i),
            ]
            max_rel = max(
                float((a - b.cpu()).abs().max() / max(float(a.abs().max()), 1e-12))
                for a, b in pairs
            )
            assert max_rel < 5.0e-4, f"two_moment vt_cloud_ice CPU/MPS mismatch: max_rel={max_rel}"
    finally:
        mp.VT_CLOUD_ICE, mp.RATE_ICE_AGGREG = orig_vt, orig_agg
        mp.recompute_derived_constants()
