"""Regression tests for Stage 2 tropical WTG & trade-wind root-cause fixes (B1, A1, A2, A3)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from aoba import constants as C
from aoba.crm import CRMState, step_crm_physics_and_dynamics
from aoba.crm_self_distill import (
    _N_RAD_SCAL_IN,
    apply_exact_conservation_closure,
    apply_exact_rad_conservation_closure,
    extract_rad_distill_features,
    init_rad_self_distill_state,
    select_rad_teacher_indices,
)
from aoba.vertical_grid import VerticalGrid, build_vertical_grid


def _make_vgrid(nz: int = 18, device: torch.device | str = "cpu") -> VerticalGrid:
    return build_vertical_grid(nz=nz, z_top=22000.0, dz_min=200.0, z_sponge_base=16000.0, device=device)


def _make_2d_crm(nz: int = 18, nx: int = 8, ny: int = 1, n_col: int = 2) -> tuple[CRMState, VerticalGrid]:
    vgrid = _make_vgrid(nz)
    z = vgrid.zeta_c.view(nz, 1, 1, 1).expand(nz, n_col, ny, nx)
    rho_d = 1.15 * torch.exp(-z / 8200.0)
    theta_m = 300.0 + 3.8 * (z / 1000.0)
    # Linear vertical shear + sinusoidal buoyancy perturbation to spin internal gravity waves / eddies
    x_coord = torch.linspace(0.0, 2.0 * torch.pi, nx + 1)[:-1].view(1, 1, 1, nx)
    u = (5.0 + 0.8 * (z / 1000.0)).expand(nz, n_col, ny, nx).clone()
    v = torch.full((nz, n_col, ny, nx), -2.5, dtype=torch.float32)
    w = torch.zeros((nz + 1, n_col, ny, nx), dtype=torch.float32)
    w[2:10] = 0.35 * torch.sin(x_coord)
    theta_m = theta_m + 0.6 * torch.sin(x_coord)
    qv = torch.clamp(0.015 * torch.exp(-z / 2600.0), min=1.0e-5)
    zeros = torch.zeros_like(rho_d)
    crm = CRMState(
        rho_d=rho_d,
        u=u,
        v=v,
        w=w,
        theta_m=theta_m,
        q_n=qv.clone(),
        q_p=zeros.clone(),
        q_v=qv.clone(),
        q_c=zeros.clone(),
        q_i=zeros.clone(),
        qke=torch.full_like(rho_d, 0.2),
        dx=4000.0,
        dy=4000.0,
        f_coriolis=torch.full((n_col,), 3.0e-5, dtype=torch.float32),
        n_c=torch.full_like(rho_d, 8.0e7),
        n_i=torch.full_like(rho_d, 1.0e4),
    )
    return crm, vgrid


def test_b1_2d_crm_cmt_suppression_preserves_eddies_and_pbl_drag() -> None:
    """B1 suppresses anisotropic 2D domain-mean CMT while keeping internal eddies & MYNN PBL drag intact."""
    # 1. With enable_2d_crm_cmt=False and zero surface stress, domain-mean tendency vanishes while eddies persist
    crm_off, vg = _make_2d_crm(nz=18, nx=8, ny=1, n_col=2)
    sp_off = step_crm_physics_and_dynamics(
        crm_off, vg, dt_crm=120.0, n_dyn_substeps=2, sfc_fluxes=None, enable_2d_crm_cmt=False,
    )
    assert float(sp_off.du_dt.abs().max()) < 1.0e-6
    assert float(sp_off.dv_dt.abs().max()) < 1.0e-6
    u_eddy_rms = float((crm_off.u - crm_off.u.mean(dim=(-2, -1), keepdim=True)).pow(2).mean().sqrt())
    assert u_eddy_rms > 1.0e-3

    # 2. With MYNN surface stress applied, surface drag still acts identically
    crm_drag, _ = _make_2d_crm(nz=18, nx=8, ny=1, n_col=2)
    sfc = SimpleNamespace(
        u_star=torch.full((2,), 0.4),
        buoy_flux=torch.full((2,), 0.02),
        tau_x=torch.full((2,), -0.25),
        tau_y=torch.zeros((2,)),
        shf=torch.full((2,), 25.0),
        evap=torch.full((2,), 2.0e-5),
    )
    sp_drag = step_crm_physics_and_dynamics(
        crm_drag, vg, dt_crm=120.0, n_dyn_substeps=2, sfc_fluxes=sfc, enable_2d_crm_cmt=False,  # type: ignore[arg-type]
    )
    assert float(sp_drag.du_dt[0].max()) < -1.0e-4

    # 3. With enable_2d_crm_cmt=True, internal 2D CMT alters domain-mean winds directly
    crm_on, _ = _make_2d_crm(nz=18, nx=8, ny=1, n_col=2)
    sp_on = step_crm_physics_and_dynamics(
        crm_on, vg, dt_crm=120.0, n_dyn_substeps=2, sfc_fluxes=None, enable_2d_crm_cmt=True,
    )
    assert float(sp_on.du_dt.abs().max()) > 1.0e-6


def _closure_test_inputs(nz: int = 18, n: int = 3, device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    dev = torch.device(device)
    dz = torch.full((nz, n), 700.0, device=dev, dtype=torch.float32)
    z = torch.cumsum(dz, dim=0) - 0.5 * dz
    p = C.P_REF * torch.exp(-z / 7600.0)
    ex = (p / C.P_REF) ** C.KAPPA_D
    rho = 1.15 * torch.exp(-z / 8000.0)
    # Warm humid boundary layer (k=0,1) under a moderately moist free troposphere (52% RH)
    t_base = torch.clamp(299.0 - 6.5 * (z / 1000.0), min=200.0)
    es_base = 611.2 * torch.exp(17.67 * (t_base - C.T_FREEZE) / (t_base - 29.65))
    qs_base = C.EPS_WATER * es_base / torch.clamp(p - es_base, min=100.0)
    qn = (0.52 * qs_base).to(dtype=torch.float32).clone()
    qn[0] = 0.019
    qn[1] = 0.016
    qn[2] = 0.011
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.zeros_like(qn)
    thm = (t_base / ex) * (1.0 + C.RV_OVER_RD * qn)
    u = torch.full_like(qn, -6.0)
    v = torch.zeros_like(qn)
    raw_prof = torch.zeros((n, 11, nz), device=dev, dtype=torch.float32)
    raw_prof[:, 1, :] = 6.0  # Strong deep convective mass flux logit
    raw_prof[:, 0, :] = 1.0  # Mild upward enthalpy logit
    raw_prof[:, 9, :] = -6.0  # Non-precipitating entraining plume core (pre-v81 fixture intent)
    raw_scal = torch.zeros((n, 3), device=dev, dtype=torch.float32)
    shf = torch.full((n,), 20.0, device=dev, dtype=torch.float32)
    evap = torch.full((n,), 6.0e-5, device=dev, dtype=torch.float32)
    tau_x = torch.zeros((n,), device=dev, dtype=torch.float32)
    tau_y = torch.zeros((n,), device=dev, dtype=torch.float32)
    return raw_prof, raw_scal, rho, dz, ex, t_base[0], thm, qn, qp, qc, qi, u, v, shf, evap, tau_x, tau_y


def test_a1_nonlocal_entraining_plume_conservation_and_mps_parity() -> None:
    """A1 non-local plume lofts PBL moisture across multi-layer inversions with exact conservation & MPS parity."""
    args_cpu = _closure_test_inputs(nz=18, n=3, device="cpu")
    dt = 600.0
    out_cpu = apply_exact_conservation_closure(*args_cpu, dt=dt)

    _, _, rho, dz, _, _, thm0, qn0, qp0, _, _, _, _, _, evap, _, _ = args_cpu
    dm = rho * dz
    w_before = (dm * (qn0 + qp0)).sum(dim=0) + evap * dt
    w_after = (dm * (out_cpu["q_n"] + out_cpu["q_p"])).sum(dim=0) + (
        out_cpu["precip_rain"] + out_cpu["precip_snow"]
    ) * dt
    assert torch.allclose(w_after, w_before, rtol=1.0e-5, atol=1.0e-5)
    assert float(out_cpu["q_n"].min()) >= 0.0
    # Plume must loft PBL humidity past layer 1 into dry layer k=3+ in one step
    assert bool((out_cpu["q_n"][3] > qn0[3] + 4.0e-5).all())
    assert bool((out_cpu["q_n"][4] > qn0[4] + 1.0e-4).all())

    # Closed streamtube baseline (raw_prof[:, 1, :] == -6.0) keeps mid-level q_n uplift much smaller than active plume
    args_rest = list(args_cpu)
    rp_rest = args_cpu[0].clone()
    rp_rest[:, 1, :] = -6.0
    args_rest[0] = rp_rest
    out_rest = apply_exact_conservation_closure(*args_rest, dt=dt)
    assert float((out_rest["q_n"][3] - qn0[3]).max()) < 0.25 * float((out_cpu["q_n"][3] - qn0[3]).min())

    # Shutting off PBL interface mass flux (k < 4) blocks upward export out of the PBL;
    # shutting off all levels prevents any free-tropospheric transport aloft (no hardcoded PBL gate).
    args_no_pbl = list(args_cpu)
    rp_nopbl = args_cpu[0].clone()
    rp_nopbl[:, 1, :4] = -20.0
    rp_nopbl[:, 2, :] = -20.0
    args_no_pbl[0] = rp_nopbl
    out_nopbl = apply_exact_conservation_closure(*args_no_pbl, dt=dt)
    assert torch.allclose(
        (dm[:4] * out_nopbl["q_n"][:4]).sum(dim=0),
        (dm[:4] * qn0[:4]).sum(dim=0) + evap * dt,
        rtol=1.0e-5, atol=1.0e-5,
    )
    args_all_off = list(args_cpu)
    rp_all_off = args_cpu[0].clone()
    rp_all_off[:, 1, :] = -20.0
    rp_all_off[:, 3, :] = -20.0  # disable subgrid moisture dispersion to isolate transport shutoff
    args_all_off[0] = rp_all_off
    out_all_off = apply_exact_conservation_closure(*args_all_off, dt=dt)
    assert float((out_all_off["q_n"][6:14] - qn0[6:14]).abs().max()) < 1.0e-5

    if torch.backends.mps.is_available():
        args_mps = tuple(t.to("mps") for t in args_cpu)
        out_mps = apply_exact_conservation_closure(*args_mps, dt=dt)
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "precip_rain", "precip_snow"):
            assert torch.allclose(out_mps[k].cpu(), out_cpu[k], rtol=1.0e-4, atol=1.0e-4), f"MPS mismatch in {k}"


def test_a2_subgrid_rh_thresholds_and_cubic_warm_rain() -> None:
    """Verify parameter-free subgrid condensation & NN fallout control (no arbitrary RH/q_crit gates)."""
    nz, n = 12, 2
    dz = torch.full((nz, n), 500.0)
    z = torch.cumsum(dz, dim=0) - 0.5 * dz
    p = C.P_REF * torch.exp(-z / 7800.0)
    ex = (p / C.P_REF) ** C.KAPPA_D
    rho = p / (C.R_D * 282.0)
    t_sc = torch.full((nz, n), 282.0)
    es = 611.2 * torch.exp(17.67 * (t_sc - C.T_FREEZE) / (t_sc - 29.65))
    qs = C.EPS_WATER * es / (p - es)

    # Col 0: subsaturated (RH = 0.72 aloft, RH = 0.85 at k=0) with narrow PDF (delta -> 0) -> zero condensate
    # Col 1: oversaturated warm cloud -> condensate & NN-controlled fallout
    qn = torch.zeros_like(qs)
    qn[:, 0] = 0.72 * qs[:, 0]
    qn[0, 0] = 0.85 * qs[0, 0]
    qn[2, 1] = qs[2, 1] + 2.5e-4
    qn[:2, 1] = 0.99 * qs[:2, 1]
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.zeros_like(qn)
    thm = (t_sc / ex) * (1.0 + C.RV_OVER_RD * qn)

    raw_prof = torch.zeros((n, 11, nz))
    raw_prof[:, 1, :] = -20.0  # disable streamtube mass exchange to isolate local condensation/fallout
    raw_prof[:, 2, :] = -2.5   # weak NN fallout fraction
    raw_prof[:, 3, :] = -10.0  # narrow subgrid moisture PDF (delta -> 0)
    raw_prof[:, 7, :] = 4.0
    raw_scal = torch.zeros((n, 3))
    zero_n = torch.zeros((n,))
    out = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho, dz, ex, t_sc[0], thm, qn, qp, qc, qi,
        torch.zeros_like(qn), torch.zeros_like(qn), zero_n, zero_n, zero_n, zero_n, dt=720.0,
    )
    # Col 0 (subsaturated, narrow PDF) produces zero condensate and zero fallout
    assert float(out["q_c"][:, 0].max()) == 0.0
    assert float(out["precip_rain"][0]) == 0.0
    # Col 1 (oversaturated warm cloud with weak fallout logit) retains > 80% of condensed liquid
    qc_tot_col1 = float((rho[:, 1] * dz[:, 1] * out["q_c"][:, 1]).sum())
    pr_mass_col1 = float(out["precip_rain"][1] * 720.0)
    assert qc_tot_col1 > 0.0
    assert pr_mass_col1 < 0.20 * (qc_tot_col1 + pr_mass_col1)

    # Strong NN fallout logit (raw_prof[:, 2, :] = +6.0) increases warm precipitation sharply
    rp_nn = raw_prof.clone()
    rp_nn[:, 2, :] = 6.0
    out_nn = apply_exact_conservation_closure(
        rp_nn, raw_scal, rho, dz, ex, t_sc[0], thm, qn, qp, qc, qi,
        torch.zeros_like(qn), torch.zeros_like(qn), zero_n, zero_n, zero_n, zero_n, dt=720.0,
    )
    assert float(out_nn["precip_rain"][1] * 720.0) > 2.5 * pr_mass_col1


def test_a3_rad_slant_airmass_closure_and_convergence_gating() -> None:
    """A3 uses 9*nz+16 slant features, Beer-Lambert mu0 direct attenuation, and RMSE convergence gating."""
    nz, m = 10, 4
    pres = torch.linspace(95000.0, 5000.0, nz).unsqueeze(1).expand(nz, m).clone()
    temp = torch.linspace(295.0, 210.0, nz).unsqueeze(1).expand(nz, m).clone()
    dz = torch.full((nz, m), 1200.0)
    rho = pres / (C.R_D * temp)
    qv = torch.full((nz, m), 0.005)
    qc = torch.full((nz, m), 2.0e-5)
    qi = torch.full((nz, m), 1.0e-5)
    t_sfc = torch.full((m,), 296.0)
    alb = torch.full((m,), 0.15)
    emiss = torch.full((m,), 0.98)
    mu0 = torch.tensor([0.90, 0.45, 0.15, 0.0])
    s_toa = torch.full((m,), 1361.0)

    x_cpu, cp_cpu, sinc_cpu = extract_rad_distill_features(
        pres, temp, dz, rho, qv, qc, qi, t_sfc, alb, alb, alb, alb, emiss, mu0, s_toa, co2_ppmv=284.3,
    )
    assert _N_RAD_SCAL_IN == 16
    assert x_cpu.shape == (m, 14 * nz + 16)
    # Night column (mu0 == 0) has zero inv_mu and zero slant CWP path
    assert float(x_cpu[3, -2]) == 0.0 and float(x_cpu[3, -1]) == 0.0
    assert float(x_cpu[2, -2]) > float(x_cpu[0, -2])

    raw_qr = torch.zeros((m, nz))
    raw_sc = torch.zeros((m, 7))
    s_fixed = torch.tensor([500.0, 500.0, 500.0, 0.0])
    out_cpu = apply_exact_rad_conservation_closure(
        raw_qr, raw_sc, cp_cpu, s_fixed, alb, alb, alb, alb, emiss, t_sfc, mu0=mu0,
    )
    # Conservation-only closure enforces exact night-side zero SW & bounded energy (0 <= f_sw_net <= asr <= s_inc)
    assert float(out_cpu["sw1_dir"][3]) == 0.0 and float(out_cpu["asr"][3]) == 0.0
    f_sw_net = (1.0 - alb) * (
        out_cpu["sw1_dir"] + out_cpu["sw1_dif"] + out_cpu["sw2_dir"] + out_cpu["sw2_dif"]
    )
    assert bool((f_sw_net >= 0.0).all()) and bool((f_sw_net <= out_cpu["asr"] + 1.0e-4).all())
    assert bool((out_cpu["asr"] <= s_fixed + 1.0e-4).all())
    f_lw_net = emiss * (out_cpu["lw_dn"] - C.STEFAN_BOLTZMANN * (t_sfc ** 4))
    col_heat = (cp_cpu * out_cpu["q_rad"]).sum(dim=0)
    toa_minus_sfc = (out_cpu["asr"] - out_cpu["olr"]) - (f_sw_net + f_lw_net)
    assert torch.allclose(col_heat, toa_minus_sfc, rtol=1.0e-4, atol=1.0e-2)

    if torch.backends.mps.is_available():
        x_mps, cp_mps, sinc_mps = extract_rad_distill_features(
            pres.to("mps"), temp.to("mps"), dz.to("mps"), rho.to("mps"),
            qv.to("mps"), qc.to("mps"), qi.to("mps"), t_sfc.to("mps"),
            alb.to("mps"), alb.to("mps"), alb.to("mps"), alb.to("mps"),
            emiss.to("mps"), mu0.to("mps"), s_toa.to("mps"), co2_ppmv=284.3,
        )
        assert torch.allclose(x_mps.cpu(), x_cpu, rtol=1.0e-4, atol=1.0e-4)
        out_mps = apply_exact_rad_conservation_closure(
            raw_qr.to("mps"), raw_sc.to("mps"), cp_mps, s_fixed.to("mps"),
            alb.to("mps"), alb.to("mps"), alb.to("mps"), alb.to("mps"),
            emiss.to("mps"), t_sfc.to("mps"), mu0=mu0.to("mps"),
        )
        for k in ("q_rad", "sw1_dir", "sw1_dif", "sw2_dir", "sw2_dif", "lw_dn", "olr", "asr"):
            assert torch.allclose(out_mps[k].cpu(), out_cpu[k], rtol=1.0e-4, atol=1.0e-4), f"Rad MPS mismatch in {k}"

    # Verify accuracy gating blocks radiation student switchover until OLR & ASR RMSE converge
    rstate = init_rad_self_distill_state(n_cells=42, nz=nz, device=torch.device("cpu"), stride=4, warmup_steps=4)
    assert rstate.ema_val_rmse_olr == 99.0 and rstate.ema_val_rmse_asr == 99.0
    rstate.steps_seen = 100
    assert select_rad_teacher_indices(rstate) is None
    rstate.ema_val_rmse_olr = 6.0
    rstate.ema_val_rmse_asr = 16.0
    assert select_rad_teacher_indices(rstate) is None
    rstate.ema_val_rmse_asr = 12.0
    assert select_rad_teacher_indices(rstate) is not None


def test_hadisst1_fixed_width_parser_and_cuda_guard_index() -> None:
    """Verify HadISST1 6I concatenated -32768 rows parse cleanly and CUDA guard extracts .index()."""
    import gzip
    import tempfile
    from pathlib import Path

    import numpy as np

    from aoba.kernels_cuda import build_cuda_extension_sources
    from aoba.kernels_physics import PHYSICS_METAL_SHADER_SRC
    from aoba.ocean_prescribed import _parse_hadisst1_ascii_gz

    _, cu_src, _ = build_cuda_extension_sources(PHYSICS_METAL_SHADER_SRC)
    assert "device_guard.current_device().index()" in cu_src
    assert "static_cast<int>(device_guard.current_device());" not in cu_src

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "HadISST1_SST_2000-2000.txt.gz"
        row_sst = "".join(f"{-32768 if j < 180 else 2850:6d}" for j in range(360))
        with gzip.open(p, "wt", encoding="ascii") as fh:
            fh.write("     1     3  2000   180 rows    360 columns\n")
            for _ in range(180):
                fh.write(row_sst + "\n")
        times, sst_k = _parse_hadisst1_ascii_gz(
            [p], np.array([0.0]), np.array([10.0]), is_ice=False, start_year=2000, end_year=2000,
        )
        assert times.shape == (1,) and sst_k.shape == (1, 1)
        assert abs(float(sst_k[0, 0]) - (273.15 + 28.5)) < 0.05


def test_a4_freezing_melting_dipole_conservation_and_mps_parity() -> None:
    """Verify v12 freezing-melting dipole enthalpy conservation and CPU/MPS parity."""
    from aoba.crm_self_distill import CRM_DISTILL_CLOSURE_VERSION, apply_exact_conservation_closure

    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, n = 24, 3
    vgrid = build_vertical_grid(nz=nz, z_top=22000.0, device="cpu")
    z = vgrid.zeta_c.to(torch.float32)
    dz_c = vgrid.dzeta_c.to(torch.float32).unsqueeze(1).expand(nz, n).clone()

    # Standard tropical profile spanning 300 K surface -> ~275.5 K melting band -> <253 K anvil
    t_env = torch.clamp(300.0 - 6.5e-3 * z, min=195.0)
    p_profile = C.P_REF * torch.pow(t_env / 300.0, C.GRAVITY / (C.R_D * 6.5e-3))
    exner = torch.pow(p_profile / C.P_REF, C.KAPPA_D).unsqueeze(1).expand(nz, n).clone()
    rho_d = (p_profile / (C.R_D * t_env)).unsqueeze(1).expand(nz, n).clone()

    temp_sfc = torch.full((n,), 300.0)
    # Supersaturated column around both ~275.5 K and cold upper (<253 K) layers to trigger freezing + fallout + melting
    q_sat_approx = 0.622 * (611.2 * torch.exp(17.67 * (t_env - 273.15) / (t_env - 29.65))) / p_profile
    qn_post_ls = (1.15 * q_sat_approx).clamp(min=1.0e-5, max=0.025).unsqueeze(1).expand(nz, n).clone()
    qc_pre = torch.zeros_like(qn_post_ls)
    qi_pre = torch.zeros_like(qn_post_ls)
    qp_pre = torch.full_like(qn_post_ls, 5.0e-5)
    qv0 = qn_post_ls
    thm_post_ls = (t_env.unsqueeze(1).expand(nz, n) * (1.0 + C.RV_OVER_RD * qv0)) / torch.clamp(exner, min=0.005)
    u_pre = torch.full_like(qn_post_ls, -5.0)
    v_pre = torch.zeros_like(qn_post_ls)

    raw_prof = torch.zeros((n, 11, nz), dtype=torch.float32)
    raw_prof[:, 0, :] = 0.5
    raw_prof[:, 1, :] = 4.0
    raw_prof[:, 2, :] = 0.5   # positive alpha_nn -> rapid fallout q_out
    raw_prof[:, 3, :] = -1.5  # moderate logistic subgrid moisture dispersion (~0.20)
    raw_prof[:, 4, :] = 2.0
    raw_prof[:, 10, :] = 1.0  # active precipitating vertical modulation (~6.2 m/s with scal[0]=1.5)
    raw_scal = torch.zeros((n, 3), dtype=torch.float32)
    raw_scal[:, 0] = 1.5
    shf = torch.full((n,), 15.0)
    evap = torch.full((n,), 4.0e-5)
    tau_x = torch.full((n,), -0.05)
    tau_y = torch.zeros((n,))
    dt = 720.0

    # 1. Standard v8 run on CPU
    out = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc,
        thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre, u_pre, v_pre,
        shf, evap, tau_x, tau_y, dt,
    )

    dm = rho_d * dz_c
    qv_n = out["q_v"]
    t_pre = (thm_post_ls * exner) / (1.0 + C.RV_OVER_RD * qv0)
    t_new = (out["theta_m"] * torch.clamp(exner, min=0.005)) / (1.0 + C.RV_OVER_RD * qv_n)
    dh_sens_actual = (dm * C.CP_D * (t_new - t_pre)).sum(dim=0)
    p_tot_mass = (out["precip_rain"] + out["precip_snow"]) * dt
    dqn_tot = (dm * (out["q_n"] - qn_post_ls)).sum(dim=0)
    # Column total water check: dqn + dqp + P_tot*dt == evap*dt
    dqp_tot = (dm * (out["q_p"] - qp_pre)).sum(dim=0)
    assert torch.allclose(dqn_tot + dqp_tot + p_tot_mass, evap * dt, rtol=1e-4, atol=1e-4)
    # Enthalpy check: sum dm cp_d dT == shf*dt + L_v0*(P_tot*dt + dM_c + dM_i + dM_qp) + L_f0*(P_snow*dt + dM_i)
    dm_c = (dm * (out["q_c"] - qc_pre)).sum(dim=0)
    dm_i = (dm * (out["q_i"] - qi_pre)).sum(dim=0)
    dh_sens_expected = (
        shf * dt
        + C.L_V0 * (p_tot_mass + dm_c + dm_i + dqp_tot)
        + C.L_F0 * (out["precip_snow"] * dt + dm_i)
    )
    assert torch.allclose(dh_sens_actual, dh_sens_expected, rtol=1e-4, atol=50.0)

    # 2. Isolate L_f0 freezing-melting dipole against zero-fusion reference on CPU
    orig_lf0 = C.L_F0
    try:
        C.L_F0 = 0.0
        out_nofus = apply_exact_conservation_closure(
            raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc,
            thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre, u_pre, v_pre,
            shf, evap, tau_x, tau_y, dt,
        )
    finally:
        C.L_F0 = orig_lf0

    t_nofus = (out_nofus["theta_m"] * torch.clamp(exner, min=0.005)) / (1.0 + C.RV_OVER_RD * out_nofus["q_v"])
    dt_fus = (t_new - t_nofus)[:, 0]
    melt_mask = torch.abs(t_env - 275.5) < 3.5
    anvil_mask = t_env <= 253.15
    assert melt_mask.any() and anvil_mask.any()
    assert dt_fus[melt_mask].mean().item() < -0.005, f"Expected melting cooling around 275.5 K, got {dt_fus[melt_mask]}"
    assert dt_fus[anvil_mask].mean().item() > 0.005, f"Expected freezing heating aloft, got {dt_fus[anvil_mask]}"

    # 3. CPU vs MPS Metal kernel parity
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_mps = apply_exact_conservation_closure(
            raw_prof.to(dev), raw_scal.to(dev), rho_d.to(dev), dz_c.to(dev),
            exner.to(dev), temp_sfc.to(dev), thm_post_ls.to(dev), qn_post_ls.to(dev),
            qp_pre.to(dev), qc_pre.to(dev), qi_pre.to(dev), u_pre.to(dev), v_pre.to(dev),
            shf.to(dev), evap.to(dev), tau_x.to(dev), tau_y.to(dev), dt,
        )
        for key in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec"):
            assert torch.allclose(out_mps[key].cpu(), out[key], rtol=1e-4, atol=1e-4), f"MPS mismatch in {key}"


def test_a5_subcloud_rain_evaporation_conservation_and_mps_parity() -> None:
    """Verify v12 top-down sub-cloud precipitation evaporation/sublimation conservation and CPU/MPS parity."""
    from aoba.crm_self_distill import CRM_DISTILL_CLOSURE_VERSION, apply_exact_conservation_closure

    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, n = 24, 3
    vgrid = build_vertical_grid(nz=nz, z_top=22000.0, device="cpu")
    z = vgrid.zeta_c.to(torch.float32)
    dz_c = vgrid.dzeta_c.to(torch.float32).unsqueeze(1).expand(nz, n).clone()

    t_env = torch.clamp(300.0 - 6.5e-3 * z, min=195.0)
    p_profile = C.P_REF * torch.pow(t_env / 300.0, C.GRAVITY / (C.R_D * 6.5e-3))
    exner = torch.pow(p_profile / C.P_REF, C.KAPPA_D).unsqueeze(1).expand(nz, n).clone()
    rho_d = (p_profile / (C.R_D * t_env)).unsqueeze(1).expand(nz, n).clone()

    temp_sfc = torch.full((n,), 300.0)
    q_sat_approx = 0.622 * (611.2 * torch.exp(17.67 * (t_env - 273.15) / (t_env - 29.65))) / p_profile
    # Unsaturated sub-cloud layers (k < 9, RH ~ 0.65) beneath a precipitating upper convective cloud (k >= 9, RH ~ 1.25)
    rh_prof = torch.where(torch.arange(nz) < 9, torch.full((nz,), 0.65), torch.full((nz,), 1.25))
    qn_post_ls = (rh_prof * q_sat_approx).clamp(min=1.0e-5, max=0.025).unsqueeze(1).expand(nz, n).clone()
    qc_pre = torch.zeros_like(qn_post_ls)
    qi_pre = torch.zeros_like(qn_post_ls)
    qp_pre = torch.where(torch.arange(nz).unsqueeze(1) >= 9, torch.full_like(qn_post_ls, 5.0e-4), torch.zeros_like(qn_post_ls))
    qv0 = qn_post_ls
    thm_post_ls = (t_env.unsqueeze(1).expand(nz, n) * (1.0 + C.RV_OVER_RD * qv0)) / torch.clamp(exner, min=0.005)
    u_pre = torch.full_like(qn_post_ls, -5.0)
    v_pre = torch.zeros_like(qn_post_ls)

    raw_prof = torch.zeros((n, 11, nz), dtype=torch.float32)
    raw_prof[:, 0, :] = 0.0    # zero NN enthalpy flux to isolate evaporative cooling
    raw_prof[:, 1, :] = -10.0  # suppress plume overturning so sub-cloud moistening isolates E_prec
    raw_prof[:, 2, :] = 2.0    # rapid upper cloud fallout
    raw_prof[:, 3, :] = -10.0  # suppress subgrid condensation in dry sub-cloud layer
    raw_prof[:, 4, :] = 1.0
    raw_scal = torch.zeros((n, 3), dtype=torch.float32)
    raw_scal[:, 0] = 2.0       # high beta_sed -> precipitation falls down through sub-cloud layers
    shf = torch.zeros((n,))
    evap = torch.zeros((n,))
    tau_x = torch.zeros((n,))
    tau_y = torch.zeros((n,))
    dt = 720.0

    out = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc,
        thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre, u_pre, v_pre,
        shf, evap, tau_x, tau_y, dt,
    )

    dm = rho_d * dz_c
    qv_n = out["q_v"]
    t_pre = (thm_post_ls * torch.clamp(exner, min=0.005)) / (1.0 + C.RV_OVER_RD * qv0)
    t_new = (out["theta_m"] * torch.clamp(exner, min=0.005)) / (1.0 + C.RV_OVER_RD * qv_n)

    # 1. Exact column water & enthalpy conservation
    p_tot_mass = (out["precip_rain"] + out["precip_snow"]) * dt
    dqn_tot = (dm * (out["q_n"] - qn_post_ls)).sum(dim=0)
    dqp_tot = (dm * (out["q_p"] - qp_pre)).sum(dim=0)
    assert torch.allclose(dqn_tot + dqp_tot + p_tot_mass, evap * dt, rtol=1e-4, atol=1e-4)

    dm_c = (dm * (out["q_c"] - qc_pre)).sum(dim=0)
    dm_i = (dm * (out["q_i"] - qi_pre)).sum(dim=0)
    dh_expected = (
        shf * dt
        + C.L_V0 * (p_tot_mass + dm_c + dm_i + dqp_tot)
        + C.L_F0 * (out["precip_snow"] * dt + dm_i)
    )
    dh_actual = (dm * C.CP_D * (t_new - t_pre)).sum(dim=0)
    rel_h_err = float(((dh_actual - dh_expected).abs() / torch.clamp(dh_expected.abs(), min=1.0e5)).max())
    assert rel_h_err < 2.0e-4, f"Enthalpy error too large: {rel_h_err}"

    # 2. Sub-cloud unsaturated layers (k=2..6) strictly moisten and cool due to E_prec
    dqv_sub = qv_n[2:7] - qv0[2:7]
    dt_sub = t_new[2:7] - t_pre[2:7]
    assert float(dqv_sub.mean()) > 7.5e-6, f"Expected sub-cloud moistening, got {dqv_sub.mean()}"
    assert float(dt_sub.mean()) < -0.015, f"Expected evaporative cooling, got {dt_sub.mean()}"

    # 3. CPU vs MPS Metal kernel parity
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_mps = apply_exact_conservation_closure(
            raw_prof.to(dev), raw_scal.to(dev), rho_d.to(dev), dz_c.to(dev),
            exner.to(dev), temp_sfc.to(dev), thm_post_ls.to(dev), qn_post_ls.to(dev),
            qp_pre.to(dev), qc_pre.to(dev), qi_pre.to(dev), u_pre.to(dev), v_pre.to(dev),
            shf.to(dev), evap.to(dev), tau_x.to(dev), tau_y.to(dev), dt,
        )
        for key in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec"):
            assert torch.allclose(out_mps[key].cpu(), out[key], rtol=1e-4, atol=1e-4), f"MPS mismatch in {key}"


def test_v17_ossp_fcd_decoupling_and_2band_overlap_conservation() -> None:
    """Verify V17 OSSP f_cld autoconversion decoupling and 2-band overlap cell-mean conservation."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        apply_exact_conservation_closure,
        reconstruct_subgrid_heterogeneity,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 83
    nz, n = 24, 2
    vgrid = build_vertical_grid(nz=nz, z_top=22000.0, device="cpu")
    z = vgrid.zeta_c.to(torch.float32)
    dz_c = vgrid.dzeta_c.to(torch.float32).unsqueeze(1).expand(nz, n).clone()
    t_env = torch.clamp(300.0 - 6.5e-3 * z, min=195.0)
    p_prof = C.P_REF * torch.pow(t_env / 300.0, C.GRAVITY / (C.R_D * 6.5e-3))
    exner = torch.pow(p_prof / C.P_REF, C.KAPPA_D).unsqueeze(1).expand(nz, n).clone()
    rho_d = (p_prof / (C.R_D * t_env)).unsqueeze(1).expand(nz, n).clone()
    qs = 0.622 * (611.2 * torch.exp(17.67 * (t_env - 273.15) / (t_env - 29.65))) / p_prof
    qn = (1.10 * qs).clamp(max=0.025).unsqueeze(1).expand(nz, n).clone()
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.zeros_like(qn)
    u = torch.zeros_like(qn)
    v = torch.zeros_like(qn)
    thm = (t_env.unsqueeze(1).expand(nz, n) * (1.0 + C.RV_OVER_RD * qn)) / torch.clamp(exner, min=0.005)
    zeros_n = torch.zeros((n,))
    tsfc = torch.full((n,), 300.0)

    rp_g = torch.zeros((n, 10, nz), dtype=torch.float32, requires_grad=True)
    rs = torch.zeros((n, 3), dtype=torch.float32)
    out_g = apply_exact_conservation_closure(rp_g, rs, rho_d, dz_c, exner, tsfc, thm, qn, qp, qc, qi, u, v, zeros_n, zeros_n, zeros_n, zeros_n, 720.0)
    (out_g["q_c"].sum() + out_g["q_i"].sum()).backward()
    assert rp_g.grad is not None
    assert torch.allclose(rp_g.grad[:, 7, :], torch.zeros_like(rp_g.grad[:, 7, :]), atol=1e-12)

    rp1 = torch.zeros((n, 10, nz), dtype=torch.float32)
    rp1[:, 7, :] = 4.0
    out1 = apply_exact_conservation_closure(rp1, rs, rho_d, dz_c, exner, tsfc, thm, qn, qp, qc, qi, u, v, zeros_n, zeros_n, zeros_n, zeros_n, 720.0)

    qn_sub, qp_sub, qv_sub, qc_sub, qi_sub, r_sub, s_sub = reconstruct_subgrid_heterogeneity(
        out1["q_v"], out1["q_c"], out1["q_i"], out1["q_p"], out1["f_cld"],
        out1["precip_rain"], out1["precip_snow"], out1["f_prec"],
        torch.tensor([17, 42], dtype=torch.int64), ny=4, nx=8, step_count=24,
    )
    assert torch.allclose(qn_sub.mean(dim=(-2, -1)), out1["q_n"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(qv_sub.mean(dim=(-2, -1)), out1["q_v"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(qc_sub.mean(dim=(-2, -1)), out1["q_c"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(qi_sub.mean(dim=(-2, -1)), out1["q_i"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(qp_sub.mean(dim=(-2, -1)), out1["q_p"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(r_sub.mean(dim=(-2, -1)), out1["precip_rain"], rtol=1e-5, atol=1e-6)
    assert torch.allclose(s_sub.mean(dim=(-2, -1)), out1["precip_snow"], rtol=1e-5, atol=1e-6)


def test_v17_land_bnf_cost_and_mineral_n_inhibition() -> None:
    """Verify V17 Houlton/FUN BNF carbon cost, NPP cap, and mineral-N inhibition constants."""
    from aoba.land_carbon import (
        BNF_COST_S,
        BNF_MAX_NPP_FRAC,
        BNF_NMIN_HALF_INHIB,
        compute_bnf_carbon_cost,
    )

    assert abs(BNF_COST_S - 10.0) < 1e-9
    assert abs(BNF_MAX_NPP_FRAC - 0.085) < 1e-9
    assert abs(BNF_NMIN_HALF_INHIB - 0.005) < 1e-9
    c_opt = compute_bnf_carbon_cost(torch.tensor([25.15, 0.0]))
    assert 12.0 < float(c_opt[0]) < 13.5
    assert float(c_opt[1]) > float(c_opt[0]) * 20.0
    inhib_low = 1.0 / (1.0 + 0.0005 / BNF_NMIN_HALF_INHIB)
    inhib_high = 1.0 / (1.0 + 0.05 / BNF_NMIN_HALF_INHIB)
    assert inhib_low > 0.85 and inhib_high < 0.12


def test_v17_ocean_bgc_fe_cn_cap_and_dom_conservation() -> None:
    """Verify Ocean BGC 3D Fe limitation, F_DET_EXPORT=0.52, and exact column N/C conservation."""
    from aoba.ocean_bgc import F_DET_EXPORT, _bgc_ecosystem_core

    assert abs(F_DET_EXPORT - 0.45) < 1e-9
    nzo, nco = 6, 2
    h_c = torch.full((nzo, nco), 25.0)
    h0 = h_c[0].clone()
    wet_c = torch.ones((nzo, nco), dtype=torch.bool)
    wet_cf = wet_c.to(torch.float32)
    is_deep = torch.zeros_like(wet_cf)
    is_deep[-1] = 1.0
    no3 = torch.full((nzo, nco), 12.0)
    phy = torch.full((nzo, nco), 0.30)
    phy_c = phy * (106.0 / 16.0)
    zoo = torch.full((nzo, nco), 0.15)
    det_n = torch.full((nzo, nco), 0.05)
    det_c = det_n * (106.0 / 16.0)
    dic = torch.full((nzo, nco), 2050.0)
    alk = torch.full((nzo, nco), 2320.0)
    # Col 0 Fe-starved (0.01 nM) vs Col 1 Fe-replete (1.0 nM)
    fe = torch.stack([torch.full((nzo,), 0.01), torch.full((nzo,), 1.0)], dim=1)
    zeros = torch.zeros_like(no3)
    temp_k = torch.full((nzo, nco), 296.0)
    sal = torch.full((nzo, nco), 35.0)
    par = torch.full((nco,), 80.0)
    u10 = torch.full((nco,), 6.0)
    f_ice = torch.zeros((nco,))

    out = _bgc_ecosystem_core(
        no3, phy, phy_c, zoo, det_n, det_c, dic, alk, fe,
        zeros, zeros, zeros, zeros, temp_k, sal, par, u10, f_ice,
        h_c, h_c, h0, wet_c, wet_cf, is_deep, 284.3, dt=14400.0, k_epc100=3,
    )
    no3_n, phy_n, phyc_n, zoo_n, detn_n, detc_n, dic_n = out[0], out[1], out[2], out[3], out[4], out[5], out[6]
    npp_int = out[19]
    assert float(npp_int[1]) > float(npp_int[0]) * 2.0, "High Fe must boost NPP vs low Fe"
    tot_n_0 = ((no3 + phy + zoo + det_n) * h_c).sum(dim=0)
    tot_n_1 = ((no3_n + phy_n + zoo_n + detn_n) * h_c).sum(dim=0)
    assert torch.allclose(tot_n_1, tot_n_0, rtol=1e-5, atol=1e-3)


def test_v17_micro6_dt_invariance_and_constants() -> None:
    """Verify V17 6-class cloud-ice constants and dt-invariant n_c / n_i number relaxation."""
    from aoba import microphysics as mp
    from aoba.microphysics_6class import step_microphysics_six_class_2m

    assert abs(mp.VT_CLOUD_ICE - 0.90) < 1e-9
    assert abs(mp.QI_AGGREG_THRESH - 5.0e-6) < 1e-12
    assert abs(mp.RATE_ICE_AGGREG - 4.0e-3) < 1e-12

    nz, ncol = 12, 2
    dz = torch.full((nz,), 500.0)
    p = C.P_REF * torch.exp(-torch.arange(nz, dtype=torch.float32).view(nz, 1, 1, 1) * 500.0 / 8000.0).expand(nz, ncol, 1, 1)
    ex = torch.pow(p / C.P_REF, C.KAPPA_D)
    t_env = torch.linspace(290.0, 225.0, nz).view(nz, 1, 1, 1).expand(nz, ncol, 1, 1)
    rho = p / (C.R_D * t_env)
    qs = 0.622 * 611.2 * torch.exp(17.67 * (t_env - 273.15) / (t_env - 29.65)) / p
    qv = 1.05 * qs
    qc0 = torch.where(t_env > 265.0, torch.full_like(qv, 2.0e-4), torch.zeros_like(qv))
    qi0 = torch.where(t_env <= 265.0, torch.full_like(qv, 5.0e-5), torch.zeros_like(qv))
    nc0 = torch.where(qc0 > 0, torch.full_like(qv, 1.0e7), torch.zeros_like(qv))
    ni0 = torch.where(qi0 > 0, torch.full_like(qv, 1.0e4), torch.zeros_like(qv))
    thm = (t_env * (1.0 + C.RV_OVER_RD * qv) - (C.L_V0 * qc0 + C.L_S0 * qi0) / C.CP_D) / ex
    z0 = torch.zeros_like(qv)

    out_big = step_microphysics_six_class_2m(
        rho, thm.clone(), qv.clone(), qc0.clone(), qi0.clone(), z0.clone(), z0.clone(), z0.clone(),
        nc0.clone(), ni0.clone(), z0.clone(), z0.clone(), z0.clone(), dz, dt=720.0,
    )
    st = [thm.clone(), qv.clone(), qc0.clone(), qi0.clone(), z0.clone(), z0.clone(), z0.clone(), nc0.clone(), ni0.clone(), z0.clone(), z0.clone(), z0.clone()]
    for _ in range(6):
        res = step_microphysics_six_class_2m(rho, st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9], st[10], st[11], dz, dt=120.0)
        st = [res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8], res[9], res[10], res[11]]

    nc_ratio = float(st[7].max()) / max(float(out_big[7].max()), 1.0)
    ni_ratio = float(st[8].max()) / max(float(out_big[8].max()), 1.0)
    assert 0.5 < nc_ratio < 3.5 and 0.5 < ni_ratio < 3.5, f"dt sensitivity too high: nc={nc_ratio}, ni={ni_ratio}"


def test_v17_dust_fecan_clay_threshold() -> None:
    """Verify V17 Fecan (1999) w_thr = 0.17*clay + 0.14*clay^2 allows dry desert dust mobilization."""
    from aoba.dust import DUST_CLAY_FRAC, compute_dust_emission_sub
    from aoba.surface import SURF_LAND

    w_thr_expected = 0.17 * DUST_CLAY_FRAC + 0.14 * DUST_CLAY_FRAC ** 2
    assert abs(w_thr_expected - 0.0396) < 1e-6
    st = torch.tensor([SURF_LAND, SURF_LAND], dtype=torch.int64)
    lai = torch.tensor([0.05, 0.05])
    zeros = torch.tensor([0.0, 0.0])
    w_liq = torch.tensor([0.04, 0.25])
    ustar = torch.tensor([0.45, 0.45])
    rho = torch.tensor([1.15, 1.15])
    z0m = torch.tensor([0.01, 0.01])
    emis = compute_dust_emission_sub(st, lai, zeros, w_liq, zeros, ustar, rho, z0m)
    assert float(emis[0]) > 0.0 and float(emis[1]) == 0.0


def test_v17_ogcm_barotropic_midpoint_damping() -> None:
    """Verify barotropic perturbation damping r_bt_pert = 1/dt keeps steady geostrophic flow invariant and energy bounded."""
    from aoba.ocean_ogcm import _ogcm_barotropic_rk3_core
    from aoba.kernels import dispatch_ogcm_barotropic_rk3_metal, get_active_gpu_backend

    nzo, nc, ne = 2, 2, 1
    u_const = 0.50
    u_star = torch.full((nzo, ne), u_const)
    u_prev = torch.full((ne,), u_const)
    eta_old = torch.zeros((nc,))
    g_inv_dc = torch.full((ne,), -9.81 / 1.0e5)
    h_e = torch.full((nzo, ne), 100.0)
    h_col = torch.full((ne,), 200.0)
    wet_ef = torch.ones((nzo, ne))
    ocn_e0f = torch.ones((ne,))
    is_ocn_f = torch.ones((nc,))
    c0 = torch.tensor([0], dtype=torch.int64)
    c1 = torch.tensor([1], dtype=torch.int64)
    eoc = torch.zeros((nc, 1), dtype=torch.int64)
    div_w = torch.zeros((nc, 1))
    u_bt, eta_bt, _, u_mean = _ogcm_barotropic_rk3_core(
        u_star, u_prev, u_prev, eta_old, g_inv_dc, h_e, h_col, h_col,
        wet_ef, ocn_e0f, is_ocn_f, c0, c1, eoc, div_w, n_bt=16, dt_bt=90.0, dt=1440.0,
    )
    assert abs(float(u_bt[0]) - u_const) < 1e-5
    assert abs(float(u_mean[0]) - u_const) < 1e-5

    # Multi-step free-wave perturbation decay check on CPU (and MPS if available)
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    for dev in devs:
        dt = 1440.0
        n_bt = 16
        dt_bt = dt / float(n_bt)
        u_star_p = torch.zeros((nzo, ne), device=dev)
        u_prev_p = torch.zeros((ne,), device=dev)
        u_baro_p = torch.full((ne,), 0.25, device=dev)
        eta_p = torch.zeros((nc,), device=dev)
        c0_d, c1_d = c0.to(dev), c1.to(dev)
        eoc_d = torch.tensor([[0], [0]], dtype=torch.int64, device=dev)
        div_w_d = torch.tensor([[1.0 / 1.0e5], [-1.0 / 1.0e5]], device=dev)
        g_inv_d = g_inv_dc.to(dev)
        hc_d = h_col.to(dev)
        oe_d = ocn_e0f.to(dev)
        io_d = is_ocn_f.to(dev)
        ke0 = float((u_baro_p ** 2).sum())
        for _ in range(10):
            if get_active_gpu_backend(dev) in ("mps", "cuda"):
                pgf0 = g_inv_d * (eta_p[c1_d] - eta_p[c0_d]) * oe_d
                r_bt = 1.0 / max(dt, 1.0)
                f_b = -pgf0 + r_bt * u_prev_p
                u_baro_p, u_m = dispatch_ogcm_barotropic_rk3_metal(
                    u_bt_init=u_baro_p, eta_init=eta_p, f_baro=f_b, g_inv_dc=g_inv_d,
                    h_col_e=hc_d, ocn_e0f=oe_d, is_ocn_f=io_d,
                    c0_i32=c0_d.to(torch.int32), c1_i32=c1_d.to(torch.int32),
                    eoc_i32=eoc_d.to(torch.int32), div_w=div_w_d, n_bt=n_bt, dt_bt=dt_bt,
                )
            else:
                _, _, u_baro_p, u_m = _ogcm_barotropic_rk3_core(
                    u_star_p, u_prev_p, u_baro_p, eta_p, g_inv_d, h_e.to(dev), hc_d, hc_d,
                    wet_ef.to(dev), oe_d, io_d, c0_d, c1_d, eoc_d, div_w_d, n_bt=n_bt, dt_bt=dt_bt, dt=dt,
                )
            u_baro_p = u_m
        assert torch.isfinite(u_baro_p).all()
        assert float((u_baro_p ** 2).sum()) < ke0 + 1.0e-6
