"""Verification tests for AOBA's 2-moment cloud microphysics, natural CCN/INP activation,
prognostic effective radii, and direct optical coupling to CKD radiation.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.microphysics import (
    compute_natural_ccn_inp,
    diagnose_cloud_effective_radii,
    step_microphysics_two_moment,
)
from aoba.thermodynamics import rcemip_analytic_sounding
from aoba.vertical_grid import build_vertical_grid, compute_stf_heights


def test_2m_water_conservation_and_albrecht_twomey_physics() -> None:
    """Verify exact column water conservation and marine vs continental/dusty droplet physics."""
    vgrid = build_vertical_grid(nz=32, device="cpu")
    z_w, z_c, dz_c = compute_stf_heights(vgrid, torch.zeros(2))
    snd = rcemip_analytic_sounding(z_c, z_w, sst=300.0)

    rho_d = snd["rho_d_c"].clone()
    theta_m = snd["theta_m_c"].clone()
    qv0 = snd["qv_c"].clone()
    qn = qv0.clone()
    qp = torch.zeros_like(qn)
    # Inject identical warm cloud liquid anomaly into col 0 (clean ocean) and col 1 (dusty land)
    qn[6:10, :] = qn[6:10, :] + 1.8e-3

    is_ocean = torch.tensor([True, False])
    u_sfc = torch.tensor([4.0, 4.0])
    q_dust = torch.zeros_like(qn)
    q_dust[:, 1] = 2.0e-7  # dusty continental air mass
    w_eff = torch.full_like(qn, 0.8)

    nc = torch.zeros_like(qn)
    ni = torch.zeros_like(qn)
    init_water = (rho_d * (qn + qp) * dz_c).sum(dim=0)
    tot_precip = torch.zeros(2)
    qv_cur = qv0.clone()

    for _ in range(15):
        res = step_microphysics_two_moment(
            rho_d, theta_m, qn, qp, qv_cur, nc, ni, dz_c, dt=30.0,
            w_eff=w_eff, is_ocean=is_ocean, u_sfc=u_sfc, q_dust=q_dust,
        )
        theta_m, qn, qp, qv_cur = res.theta_m_c, res.q_n, res.q_p, res.q_v
        nc, ni = res.n_c, res.n_i
        tot_precip = tot_precip + (res.precip_rain + res.precip_snow) * 30.0

    final_water = (rho_d * (qn + qp) * dz_c).sum(dim=0) + tot_precip
    rel_err = torch.abs(final_water - init_water) / init_water
    assert float(rel_err.max().item()) < 1.0e-5, f"2M water conservation err={rel_err}"

    # Twomey + Albrecht check: dusty continental col 1 has higher N_c, smaller r_e, less warm rain
    re_l, re_i = diagnose_cloud_effective_radii(rho_d, res.q_c, res.q_i, nc, ni)
    assert float(nc[7, 1].item()) > float(nc[7, 0].item()) * 1.5
    assert float(re_l[7, 1].item()) < float(re_l[7, 0].item()) - 1.5
    assert float(tot_precip[0].item()) > float(tot_precip[1].item())


def test_natural_ccn_inp_dust_and_temperature_response() -> None:
    rho = torch.ones(4)
    temp = torch.tensor([260.0, 243.0, 238.0, 225.0])
    _, n_clean = compute_natural_ccn_inp(rho, temp, q_dust=torch.zeros(4))
    _, n_dusty = compute_natural_ccn_inp(rho, temp, q_dust=torch.full((4,), 2.0e-7))
    # Secondary-ice floor holds in warm mixed-phase (260 K); colder T increases INP monotonically
    assert float(n_clean[1]) > float(n_clean[0])
    assert float(n_clean[2]) > float(n_clean[1])
    # Dust enhances heterogeneous INP in mixed-phase zone (243 K)
    assert float(n_dusty[1]) > float(n_clean[1]) * 1.5


def test_coupled_all_three_pillars_cpu_and_mps() -> None:
    """Verify full coupled AOBA with CKD radiation + 3D OGCM + 2M microphysics on CPU & MPS."""
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devs:
        cfg = AOBAConfig(
            glevel=1, nz=16, z_top=36000.0, crm_nx=4, crm_ny=1,
            use_earth2014=False, rad_scheme="ckd", ocean_mode="ogcm_3d",
            ocean_nz=8, microphysics_scheme="two_moment", enable_nonoro_gwd=True,
        )
        m = init_aoba_model(cfg, device=dev)
        for _ in range(4):
            d = step_aoba_model(m)
        assert torch.isfinite(torch.tensor(d.global_mean_t_sfc_k))
        assert torch.isfinite(torch.tensor(d.global_mean_olr_wm2))
        assert m.crm.n_c is not None and m.crm.n_i is not None
        assert torch.isfinite(m.crm.n_c).all() and torch.isfinite(m.crm.n_i).all()
        assert m.ogcm is not None and torch.isfinite(m.ogcm.temp).all() and torch.isfinite(m.ogcm.sal).all()


def test_six_class_cold_cirrus_nucleation_and_habit_fallspeed_parity() -> None:
    """Verify cold-cirrus homogeneous freezing, temperature-habit ice retention, and CPU-GPU parity."""
    import math
    import os
    from aoba import constants as C
    from aoba.microphysics_6class import step_microphysics_six_class_2m
    from aoba.thermodynamics import qsat_mixed_val

    nz, nc, ny, nx = 6, 2, 1, 2
    rho = torch.full((nz, nc, ny, nx), 0.5)
    t_cold, t_warm = 215.0, 250.0
    qv = torch.zeros_like(rho)
    thm = torch.empty((nz, nc, ny, nx))
    for _ in range(5):
        p0 = rho[0, 0, 0, 0] * C.R_D * t_cold * (1.0 + C.RV_OVER_RD * qv[0, 0, 0, 0])
        p1 = rho[0, 1, 0, 0] * C.R_D * t_warm * (1.0 + C.RV_OVER_RD * qv[0, 1, 0, 0])
        ex0 = (p0 / C.P_REF) ** (C.R_D / C.CP_D)
        ex1 = (p1 / C.P_REF) ** (C.R_D / C.CP_D)
        qv[:, 0] = qsat_mixed_val(torch.tensor(t_cold), p0)
        # Initialize the 250 K column at ice saturation so the test isolates temperature-habit
        # fallspeed retention rather than WBF vapor deposition onto pre-existing ice crystals.
        e_i_w = C.E_TRIPLE * math.exp(21.875 * (t_warm - C.T_FREEZE) / (t_warm - 7.66))
        qv[:, 1] = C.EPS_WATER * e_i_w / (p1 - e_i_w)
        thm[:, 0] = (t_cold / ex0) * (1.0 + C.RV_OVER_RD * qv[:, 0])
        thm[:, 1] = (t_warm / ex1) * (1.0 + C.RV_OVER_RD * qv[:, 1])
    qc = torch.zeros_like(rho)
    qi = torch.zeros_like(rho)
    qi[-1] = 1.5e-5
    ni = torch.zeros_like(rho)
    ni[-1] = 1.0e3
    z = torch.zeros_like(rho)
    dz = torch.full((nz, nc), 500.0)

    out_cpu = step_microphysics_six_class_2m(
        rho, thm, qv, qc, qi, z, z, z, z, ni, z, z, z,
        dz, 1800.0, dx_m=4000.0,
    )
    ni_cpu, qi_cpu = out_cpu[8], out_cpu[3]
    assert float(ni_cpu[-1, 0, 0, 0]) > 2.0 * float(ni_cpu[-1, 1, 0, 0])
    assert float(qi_cpu[-1, 0, 0, 0]) > float(qi_cpu[-1, 1, 0, 0])
    assert float(qi_cpu[0, 0, 0, 0] / qi_cpu[-1, 0, 0, 0]) < float(qi_cpu[0, 1, 0, 0] / qi_cpu[-1, 1, 0, 0])

    if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
        dev = torch.device("mps")
        out_gpu = step_microphysics_six_class_2m(
            rho.to(dev), thm.to(dev), qv.to(dev), qc.to(dev), qi.to(dev),
            z.to(dev), z.to(dev), z.to(dev), z.to(dev), ni.to(dev), z.to(dev), z.to(dev), z.to(dev),
            dz.to(dev), 1800.0, dx_m=4000.0,
        )
        assert float((out_gpu[3].cpu() - qi_cpu).abs().max().item()) < 1.0e-6
        assert float((out_gpu[8].cpu() - ni_cpu).abs().max().item()) < 25.0


def test_six_class_scale_aware_accretion_enhancement_parity() -> None:
    """Verify scale-aware KK00 cloud-rain overlap enhancement (`compute_kk00_accr_enhance_6c`) & CPU-GPU parity."""
    import math
    import os
    import pytest
    from aoba import constants as C
    from aoba.microphysics_6class import compute_kk00_accr_enhance_6c, step_microphysics_six_class_2m
    from aoba.thermodynamics import qsat_mixed_val

    assert compute_kk00_accr_enhance_6c(50.0) == pytest.approx(1.0)
    e_2km = compute_kk00_accr_enhance_6c(2000.0)
    e_4km = compute_kk00_accr_enhance_6c(4000.0)
    assert 2.5 < e_2km < 3.4
    assert e_4km > e_2km
    assert 3.2 < e_4km < 4.6
    assert compute_kk00_accr_enhance_6c(20000.0) == pytest.approx(5.5)

    nz, nc, ny, nx = 4, 1, 1, 2
    rho = torch.full((nz, nc, ny, nx), 1.0)
    t_warm = 285.0
    qv = torch.zeros_like(rho)
    thm = torch.empty_like(rho)
    for _ in range(5):
        p = rho[0, 0, 0, 0] * C.R_D * t_warm * (1.0 + C.RV_OVER_RD * qv[0, 0, 0, 0])
        ex = (p / C.P_REF) ** (C.R_D / C.CP_D)
        qv.fill_(float(qsat_mixed_val(torch.tensor(t_warm), p)))
        thm.copy_((t_warm / ex) * (1.0 + C.RV_OVER_RD * qv))

    qc = torch.full_like(rho, 4.0e-4)
    qr = torch.full_like(rho, 5.0e-4)
    z = torch.zeros_like(rho)
    dz = torch.full((nz, nc), 500.0)

    out_50 = step_microphysics_six_class_2m(
        rho, thm, qv, qc, z, qr, z, z, z, z, z, z, z, dz, 300.0, dx_m=50.0,
    )
    out_2km = step_microphysics_six_class_2m(
        rho, thm, qv, qc, z, qr, z, z, z, z, z, z, z, dz, 300.0, dx_m=2000.0,
    )
    # Stronger accretion + autoconversion at 2 km drains more cloud water into rain
    assert float(out_2km[2].mean()) < float(out_50[2].mean())

    if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
        dev = torch.device("mps")
        out_gpu = step_microphysics_six_class_2m(
            rho.to(dev), thm.to(dev), qv.to(dev), qc.to(dev), z.to(dev), qr.to(dev),
            z.to(dev), z.to(dev), z.to(dev), z.to(dev), z.to(dev), z.to(dev), z.to(dev),
            dz.to(dev), 300.0, dx_m=2000.0,
        )
        assert float((out_gpu[2].cpu() - out_2km[2]).abs().max().item()) < 1.0e-6
        assert float((out_gpu[4].cpu() - out_2km[4]).abs().max().item()) < 1.0e-6

    # Mixed-phase supercooled cloud + snow + WBF deposition & riming CPU vs MPS parity
    t_cold = torch.tensor(265.15)
    qv_c = torch.zeros_like(rho)
    thm_c = torch.empty_like(rho)
    for _ in range(5):
        p_c = rho[0, 0, 0, 0] * C.R_D * t_cold * (1.0 + C.RV_OVER_RD * qv_c[0, 0, 0, 0])
        ex_c = (p_c / C.P_REF) ** (C.R_D / C.CP_D)
        qv_c.fill_(float(qsat_mixed_val(t_cold, p_c)) * 1.15)
        thm_c.copy_((t_cold / ex_c) * (1.0 + C.RV_OVER_RD * qv_c))
    qc_c = torch.full_like(rho, 2.0e-4)
    qi_c = torch.full_like(rho, 5.0e-5)
    qs_c = torch.full_like(rho, 2.0e-4)
    out_mp_cpu = step_microphysics_six_class_2m(
        rho, thm_c, qv_c, qc_c, qi_c, z, qs_c, z, z, z, z, z, z, dz, 300.0, dx_m=4000.0,
    )
    assert float(out_mp_cpu[3].mean()) > float(qi_c.mean()) * 0.4  # Active mixed-phase ice/WBF
    assert float(out_mp_cpu[6].mean()) > 0.0  # Riming graupel production
    if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
        dev = torch.device("mps")
        out_mp_gpu = step_microphysics_six_class_2m(
            rho.to(dev), thm_c.to(dev), qv_c.to(dev), qc_c.to(dev), qi_c.to(dev),
            z.to(dev), qs_c.to(dev), z.to(dev), z.to(dev), z.to(dev), z.to(dev), z.to(dev), z.to(dev),
            dz.to(dev), 300.0, dx_m=4000.0,
        )
        for idx_f in (0, 1, 2, 3, 5, 6):
            tol = 1.0e-4 if idx_f == 0 else 5.0e-6  # theta_m ~ 288 K has 1 float32 ULP = 3.05e-5 K
            assert float((out_mp_gpu[idx_f].cpu() - out_mp_cpu[idx_f]).abs().max().item()) < tol


def test_six_class_flux_evap_conservation_activation_and_student_re() -> None:
    """Verify flux-aware in-sedimentation evaporation, enthalpy/mass conservation, n_c activation, and student r_e."""
    import math
    import os
    from aoba import constants as C
    from aoba.coupled_model import _estimate_student_re_liq
    from aoba.microphysics_6class import step_microphysics_six_class_2m
    from aoba.thermodynamics import diagnose_pressure_temperature, qsat_mixed_val

    nz, nc, ny, nx = 8, 1, 1, 2
    rho = torch.linspace(1.15, 0.65, nz).view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    dz = torch.full((nz, nc), 500.0)
    t_prof = torch.linspace(296.0, 268.0, nz).view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    qv = torch.zeros_like(rho)
    thm = torch.empty_like(rho)
    for _ in range(5):
        pres = rho * C.R_D * t_prof * (1.0 + C.RV_OVER_RD * qv)
        ex = (pres / C.P_REF) ** (C.R_D / C.CP_D)
        qsat = qsat_mixed_val(t_prof, pres)
        # Col 0: dry sub-cloud below aloft rain/snow; Col 1: supersaturated cloud-condensation col at k=0..5
        qv[:, :, :, 0] = 0.40 * qsat[:, :, :, 0]
        qv[:, :, :, 1] = 1.05 * qsat[:, :, :, 1]
        thm.copy_((t_prof / ex) * (1.0 + C.RV_OVER_RD * qv))

    z = torch.zeros_like(rho)
    qr = torch.zeros_like(rho)
    qs = torch.zeros_like(rho)
    # Place rain and snow aloft at k=6..7 falling through completely dry k=0..5 at dt=720 s
    qr[6:, :, :, 0] = 2.0e-3
    qs[6:, :, :, 0] = 1.5e-3
    nr = torch.where(qr > 0.0, torch.full_like(qr, 2.0e4), z)
    ns = torch.where(qs > 0.0, torch.full_like(qs, 1.0e4), z)
    is_o = torch.tensor([[[1.0, 0.0]]])  # Col 0 ocean, Col 1 land

    out = step_microphysics_six_class_2m(
        rho, thm, qv, z, z, qr, qs, z, z, z, nr, ns, z, dz, 720.0,
        is_ocean_sub=is_o, dx_m=4000.0,
    )
    th_1, qv_1, qc_1, qi_1, qr_1, qs_1, qg_1, nc_1, ni_1, nr_1, ns_1, ng_1, pr_r, pr_s = out

    # 1. Exact column water mass conservation
    m_k = rho * dz.view(nz, nc, 1, 1)
    qtot_0 = (m_k * (qv + qr + qs)).sum(dim=0)
    qtot_1 = (m_k * (qv_1 + qc_1 + qi_1 + qr_1 + qs_1 + qg_1)).sum(dim=0) + 720.0 * (pr_r + pr_s)
    rel_mass_err = float(((qtot_1 - qtot_0).abs() / qtot_0).max().item())
    assert rel_mass_err < 1.0e-5, f"6-class flux-evap water conservation error {rel_mass_err}"

    # 2. Exact moist enthalpy conservation at step Exner function (H = cp_d*T + Lv0*qv - Lf0*(qi+qs+qg))
    _, ex_0, t_0 = diagnose_pressure_temperature(rho, thm, qv)
    t_1 = ex_0 * th_1 / (1.0 + C.RV_OVER_RD * qv_1)
    h_0 = (m_k * (C.CP_D * t_0 + C.L_V0 * qv - C.L_F0 * qs)).sum(dim=0)
    h_1 = (m_k * (C.CP_D * t_1 + C.L_V0 * qv_1 - C.L_F0 * (qi_1 + qs_1 + qg_1))).sum(dim=0) - 720.0 * C.L_F0 * pr_s
    rel_h_err = float(((h_1 - h_0).abs() / h_0.abs()).max().item())
    assert rel_h_err < 1.0e-5, f"6-class flux-evap enthalpy conservation error {rel_h_err}"

    # 3. Aloft rain/snow must significantly moisten and cool dry sub-cloud levels k=0..5 at dt=720s
    dqv_sub = float((qv_1[:6, :, :, 0] - qv[:6, :, :, 0]).mean().item())
    dt_sub = float((t_1[:6, :, :, 0] - t_0[:6, :, :, 0]).mean().item())
    assert dqv_sub > 2.0e-4, f"Expected substantial sub-cloud flux evaporation, got dqv={dqv_sub}"
    assert dt_sub < -0.5, f"Expected evaporative cooling in dry sub-cloud layer, got dT={dt_sub}"

    # 4. Post-condensation droplet activation in supersaturated Col 1 (qc: 0 -> >1e-4 must activate n_c)
    assert float(qc_1[2, 0, 0, 1].item()) > 1.0e-4
    assert float(nc_1[2, 0, 0, 1].item()) > 1.0e7, f"Post-condensation n_c missing: {nc_1[2, 0, 0, 1].item()}"

    # 5. CPU vs GPU (MPS/CUDA) parity on dry sub-cloud flux evap + condensation activation
    dev_g = (
        torch.device("mps")
        if (torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1")
        else (torch.device("cuda") if torch.cuda.is_available() else None)
    )
    if dev_g is not None:
        out_g = step_microphysics_six_class_2m(
            rho.to(dev_g), thm.to(dev_g), qv.to(dev_g), z.to(dev_g), z.to(dev_g),
            qr.to(dev_g), qs.to(dev_g), z.to(dev_g), z.to(dev_g), z.to(dev_g),
            nr.to(dev_g), ns.to(dev_g), z.to(dev_g), dz.to(dev_g), 720.0,
            is_ocean_sub=is_o.to(dev_g), dx_m=4000.0,
        )
        for idx_f, (a, b) in enumerate(zip(out, out_g)):
            scale = max(float(a.abs().max().item()), 1.0e-12)
            rel_d = float((a - b.cpu()).abs().max().item()) / scale
            assert rel_d < 1.0e-4, f"CPU vs {dev_g.type} parity mismatch on output[{idx_f}]: rel={rel_d}"

    # 6. OSSP student r_e helper responds physically to marine vs continental CCN
    qc_stu = torch.full((nz, 2), 2.0e-4)
    rho_stu = torch.ones((nz, 2))
    ccn_2d = torch.tensor([4.5e7, 4.0e8])  # 45/cm3 ocean vs 400/cm3 land
    re_stu = _estimate_student_re_liq(
        rho_stu, qc_stu, None, ccn_2d, torch.tensor([True, False]), None, slice(0, 2), 1, 10.5
    )
    assert float(re_stu[:, 0].mean().item()) > 11.0
    assert float(re_stu[:, 1].mean().item()) < 6.5
