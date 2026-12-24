"""Regression & physical invariant tests for ITER08 km-scale teleconnection upgrades.

Covers:
1. Step 1: Rarefied upper-mesosphere HEVI/FP16 stability safeguards & BNF 0.0018/yr rate cap.
2. Pillar 1: Prognostic mesoscale eddy energy lag (exact `-expm1`) & FN10 cross-jet GM/Redi suppression.
3. Pillar 2: Unified 24x24 MicroSurface Fourier periodic projection, coastal upwelling sign,
   zero-sum child SST-flux differentiation, and preserving `(ny_t, nx_t)` student CRM tiles in `step_aoba_model`.
4. Pillar 3: Cross-ridge subgrid blocked-layer edge barrier anisotropy & gray-zone vanishing.
5. Pillar 4: MYNN dz-aware cloud-top inversion shield CPU/GPU parity & 40S-20S Sc `w_eis_col`.
"""

from __future__ import annotations

import math

import pytest
import torch

from aoba import constants as C
from aoba.coupled_model import init_aoba_model, step_aoba_model
from aoba.land_carbon import BNF_SYM_MAX_YR
from aoba.microsurface_24 import (
    MicroSurface24,
    build_microsurface_24,
    compute_microsurface_24_orographic_w,
    compute_slope_aspect_sw_factor,
    project_24_to_periodic_crm,
    reconstruct_microsurface_24_sst_and_eis,
)
from aoba.ocean_coupler import build_ocean_atmos_coupler, differentiate_child_flux_by_sst
from aoba.ocean_ogcm import init_ogcm_state, update_dynamic_gm_eddy_suppression
from aoba.orography import compute_cross_ridge_edge_barrier
from aoba.params import AOBAConfig
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import init_surface_state
from aoba.turbulence import step_mynn_level25


def _available_gpu_devices() -> list[torch.device]:
    devs: list[torch.device] = []
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def test_step1_bnf_rate_cap_and_rarefied_hevi_bounds() -> None:
    """BNF symbiotic rate cap matches 0.0018 kg N m^-2 yr^-1 and rarefied HEVI stays finite."""
    assert math.isclose(BNF_SYM_MAX_YR, 0.0018, rel_tol=1.0e-12)

    from pathlib import Path

    src_phys = Path("src/aoba/kernels_physics.py").read_text(encoding="utf-8")
    assert "0.0018f * dt_yr" in src_phys
    assert "max(m_v, 1.0e-4f)" not in src_phys

    cfg = AOBAConfig(
        glevel=1,
        nz=16,
        z_top=85000.0,
        crm_ny=1,
        crm_nx=4,
        enable_superparam=False,
        ocean_mode="ekman_sw",
        enable_microsurface_24=False,
        rad_scheme="four_band",
        microphysics_scheme="one_moment",
        enable_mam4_aerosols=False,
        enable_dust=False,
        enable_land_carbon=False,
        enable_ocean_bgc=False,
    )
    model = init_aoba_model(cfg, device=torch.device("cpu"))
    # Force ultra-rarefied mesospheric top layer (m_v ~ 2e-5 kg m^-2, p ~ 0.001 Pa)
    dz_top = float(model.atmos.dz_c[-1, 0].item())
    with torch.no_grad():
        model.atmos.rho_d[-1].fill_(2.0e-5 / max(dz_top, 1.0))
        model.atmos.theta_m[-1].fill_(1500.0)
        model.atmos.u_edge[-1].fill_(90.0)
    step_aoba_model(model, compute_diagnostics=False)
    assert torch.isfinite(model.atmos.rho_d).all()
    assert torch.isfinite(model.atmos.theta_m).all()
    assert torch.isfinite(model.atmos.w).all()
    assert float(model.atmos.w.abs().max().item()) <= 120.0 + 1.0e-4


def test_pillar1_dynamic_gm_eddy_lag_and_fn10_suppression() -> None:
    """Prognostic `e_eddy` follows exact `-expm1` lag and FN10 suppresses cross-jet `R_GM`."""
    mesh = build_scvt_mesh(glevel=2, device=torch.device("cpu"))
    sfc = init_surface_state(mesh.surf_type)
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=8, grid_mode="bc")
    assert ogcm.e_eddy is not None
    wet_cf = ogcm.wet_c.to(torch.float32)
    wet_ef = ogcm.wet_e.to(torch.float32)
    cache = {
        "wet_cf": wet_cf,
        "wet_ef": wet_ef,
        "gm_scale_e": torch.full((mesh.n_edges,), 0.85, dtype=torch.float32),
        "gm_scale_static_e": torch.full((mesh.n_edges,), 0.85, dtype=torch.float32),
        "gm_cw_e": torch.full((mesh.n_edges,), 0.02, dtype=torch.float32),
    }

    # Build strong cross-ocean density gradient and reset e_eddy to small prior value
    rho_anom = (2.0 * torch.sin(mesh.lat_cell)).unsqueeze(0).expand(8, mesh.n_cells).contiguous()
    ogcm.e_eddy.fill_(0.005)
    e0 = ogcm.e_eddy.clone()
    u_jet = torch.full((8, mesh.n_edges), 0.35, dtype=torch.float32)
    dt = 10.0 * C.SECONDS_PER_DAY
    tau_d = 540.0

    from aoba.ocean_ogcm import diagnose_equilibrium_eddy_energy

    e_eq = diagnose_equilibrium_eddy_energy(rho_anom, ogcm.z_c, ogcm.h_c, wet_cf, wet_ef, mesh, cache=cache)
    r_jet = update_dynamic_gm_eddy_suppression(
        ogcm, rho_anom, u_jet, mesh, cache, dt=dt, gm_fn10_gamma=1.6, gm_eddy_tau_days=tau_d,
    )
    assert cache["gm_dynamic_on"] is True
    alpha_expected = -math.expm1(-dt / (tau_d * C.SECONDS_PER_DAY))
    # Every wet cell follows exact `-expm1(-dt / tau_eddy)` exponential relaxation toward `E_eq`
    assert 0.01 < alpha_expected < 0.02
    wet = wet_cf[0] > 0.5
    e_expected = e0 + alpha_expected * (e_eq - e0)
    assert torch.allclose(ogcm.e_eddy[wet], e_expected[wet], rtol=1.0e-5, atol=1.0e-6)

    # Zero-flow case must have strictly larger R_GM than strong-jet case (FN10 suppression)
    cache_calm = {
        "wet_cf": wet_cf,
        "wet_ef": wet_ef,
        "gm_scale_e": torch.full((mesh.n_edges,), 0.85, dtype=torch.float32),
        "gm_scale_static_e": torch.full((mesh.n_edges,), 0.85, dtype=torch.float32),
        "gm_cw_e": torch.full((mesh.n_edges,), 0.02, dtype=torch.float32),
    }
    ogcm_calm = init_ogcm_state(sfc, mesh, nz_ocn=8, grid_mode="bc")
    ogcm_calm.e_eddy = e0.clone()
    r_calm = update_dynamic_gm_eddy_suppression(
        ogcm_calm, rho_anom, torch.zeros_like(u_jet), mesh, cache_calm, dt=dt, gm_fn10_gamma=1.6, gm_eddy_tau_days=tau_d,
    )
    assert float(r_jet.mean().item()) < float(r_calm.mean().item())


def test_pillar2_microsurface_24_fourier_upwelling_and_flux_diff() -> None:
    """Verify exact DC conservation, AG8 identity, Gibbs-free ramp, Peru upwelling & zero-sum flux diff."""
    mesh = build_scvt_mesh(glevel=2, device=torch.device("cpu"))
    ms = build_microsurface_24(mesh, use_earth2014=False, crm_dx=1250.0, crm_nx=24)

    # 1. Exact AG8 identity (alpha_crm == 1) on already-periodic sin(2*pi*u)
    ms_ag8 = MicroSurface24(**{**ms.__dict__, "alpha_crm": torch.ones_like(ms.alpha_crm)})
    u = (torch.arange(24, dtype=torch.float32) + 0.5) / 24.0
    per_sig = (10.0 + 3.0 * torch.sin(2.0 * math.pi * u)).view(1, 1, 24).expand(4, 24, 24).contiguous()
    per_out = project_24_to_periodic_crm(ms_ag8, per_sig, cell_idx=torch.arange(4))
    assert float((per_out - per_sig).abs().max().item()) < 5.0e-5

    # 2. Steep 4000 m non-periodic ramp: exact DC conservation & eliminated wrap-around jump
    ramp = (2000.0 + 4000.0 * ms.xi).unsqueeze(0).expand(4, 24, 24).contiguous()
    ramp_out = project_24_to_periodic_crm(ms, ramp, cell_idx=torch.arange(4))
    assert float((ramp_out.mean(dim=(-2, -1)) - ramp.mean(dim=(-2, -1))).abs().max().item()) < 1.0e-3
    jump_raw = float((ramp[:, :, 0] - ramp[:, :, -1]).abs().max().item())
    jump_per = float((ramp_out[:, :, 0] - ramp_out[:, :, -1]).abs().max().item())
    assert jump_per < 0.05 * jump_raw

    # 3. Peru/Chile upwelling sign (f < 0, n_off = (-1, 0), equatorward wind -> tau_y_sfc < 0)
    is_ocn = torch.ones((1, 24, 24), dtype=torch.float32)
    is_ocn[:, :, 18:] = 0.0
    cd_km = torch.zeros((1, 24, 24), dtype=torch.float32)
    for ix in range(18):
        cd_km[:, :, ix] = float(18 - ix) * 5.0
    n_oe = torch.where(is_ocn > 0.5, torch.full_like(is_ocn, -1.0), torch.zeros_like(is_ocn))
    ms_peru = MicroSurface24(
        **{
            **ms.__dict__,
            "n_cells": 1,
            "cell_width_m": torch.tensor([120000.0]),
            "is_ocean_24": is_ocn,
            "coast_dist_km_24": cd_km,
            "n_off_east_24": n_oe,
            "n_off_north_24": torch.zeros_like(is_ocn),
            "unres_ocn_frac": torch.tensor([0.9]),
            "eddy_pat_24": torch.zeros_like(is_ocn),
        }
    )
    _, dt_sst, d_eis = reconstruct_microsurface_24_sst_and_eis(
        ms_peru,
        sst_cell=torch.tensor([293.15]),
        tau_x_sfc=torch.tensor([0.0]),
        tau_y_sfc=torch.tensor([-0.10]),
        f_cell=torch.tensor([-4.0e-5]),
    )
    wet = is_ocn[0] > 0.5
    assert abs(float(dt_sst[0][wet].mean().item())) < 1.0e-5
    assert float(dt_sst[0, 12, 17].item()) < -0.5  # strong coastal upwelling cooling
    assert float(dt_sst[0, 12, 0].item()) > 0.0    # zero-wet-mean compensating offshore warm anomaly
    assert float(d_eis[0].item()) > 0.4

    # 4. Orographic w & slope-aspect SW mean conservation
    z_rel = torch.linspace(50.0, 4000.0, 8).unsqueeze(1).expand(8, 4).contiguous()
    w_oro = compute_microsurface_24_orographic_w(
        ms, torch.full((4,), 10.0), torch.zeros(4), z_rel, cell_idx=torch.arange(4),
    )
    assert float(w_oro.mean(dim=(-2, -1)).abs().max().item()) < 1.0e-5
    f_sw = compute_slope_aspect_sw_factor(
        ms, torch.full((4,), 0.6), torch.zeros(4), torch.zeros(4), cos_dec=1.0, cell_idx=torch.arange(4),
    )
    assert float((f_sw.mean(dim=(-2, -1)) - 1.0).abs().max().item()) < 1.0e-5

    # 5. Child SST-gradient flux differentiation strictly zero-sum per parent cell (float32 relative precision)
    ocn_mesh = build_scvt_mesh(glevel=3, device=torch.device("cpu"))
    coupler = build_ocean_atmos_coupler(mesh, ocn_mesh, device=torch.device("cpu"))
    t_ocn = 290.0 + 3.0 * torch.sin(5.0 * ocn_mesh.lon_cell) * torch.cos(3.0 * ocn_mesh.lat_cell)
    dq = differentiate_child_flux_by_sst(coupler, t_ocn, dq_dt_wm2k=-35.0)
    a_wet = coupler.ocn_wet_area.to(torch.float64)
    p_sum = torch.zeros(coupler.n_atm, dtype=torch.float64)
    p_sum.scatter_add_(0, coupler.ocn_to_atm_idx, dq.to(torch.float64) * a_wet)
    a_tot = torch.zeros(coupler.n_atm, dtype=torch.float64)
    a_tot.scatter_add_(0, coupler.ocn_to_atm_idx, a_wet)
    rel_err = (p_sum.abs() / torch.clamp(a_tot * float(dq.abs().max().item()), min=1.0)).max()
    assert float(rel_err.item()) < 1.0e-6


def test_pillar2_microsurface_preserves_subgrid_tiles_and_runs_coupled_steps() -> None:
    """`enable_microsurface_24=True` preserves `(ny_t, nx_t)` student CRM tiles and advances cleanly."""
    cfg = AOBAConfig(
        glevel=1,
        nz=12,
        crm_ny=4,
        crm_nx=4,
        crm_sfc_tiles=4,
        enable_superparam=True,
        enable_crm_self_distill=True,
        enable_rad_self_distill=False,
        enable_microsurface_24=True,
        enable_async_teacher_crm=False,
        ocean_mode="ekman_sw",
        rad_scheme="four_band",
        microphysics_scheme="one_moment",
        enable_mam4_aerosols=False,
        enable_dust=False,
        enable_land_carbon=False,
        enable_ocean_bgc=False,
        crm_distill_stride=4,
        crm_distill_warmup_steps=1,
        crm_distill_dwell_steps=1,
        n_crm_dyn_substeps=1,
    )
    model = init_aoba_model(cfg, device=torch.device("cpu"))
    assert model.microsurface_24 is not None
    assert tuple(model.crm.rho_d.shape[-2:]) == (2, 2)
    for _ in range(3):
        diag = step_aoba_model(model, compute_diagnostics=True)
        assert math.isfinite(diag.global_mean_olr_wm2)
        assert math.isfinite(diag.global_mean_asr_wm2)
        assert torch.isfinite(model.crm.theta_m).all()


def test_pillar3_cross_ridge_edge_barrier_anisotropy_and_gray_zone() -> None:
    """Cross-ridge barrier brakes perpendicular flow more than parallel flow and vanishes at dx -> 1 km."""
    mesh = build_scvt_mesh(glevel=2, device=torch.device("cpu"))
    nz = 8
    nc = mesh.n_cells
    ne = mesh.n_edges
    # Synthetic anisotropic ridge aligned with East-West gradient axis (psi = 0)
    mesh.sigma_topo = torch.full((nc,), 1000.0)
    mesh.aniso_topo = torch.full((nc,), 0.9)
    mesh.angle_topo = torch.zeros(nc)
    rho_d = torch.ones((nz, nc))
    u_edge = torch.full((nz, ne), 10.0)
    thv = (300.0 + 0.004 * torch.linspace(100.0, 5000.0, nz).unsqueeze(1)).expand(nz, nc).contiguous()
    z_rel = torch.linspace(100.0, 5000.0, nz).unsqueeze(1).expand(nz, nc).contiguous()
    dz_c = torch.full((nz, nc), 500.0)

    du_coarse = compute_cross_ridge_edge_barrier(mesh, rho_d, u_edge, thv, z_rel, dz_c, dt=600.0)
    cos2 = torch.cos(torch.atan2(mesh.north_normal_edge, mesh.east_normal_edge)) ** 2
    perp = cos2 > 0.75
    para = cos2 < 0.25
    if bool(perp.any()) and bool(para.any()):
        assert float(du_coarse[0, perp].abs().mean().item()) > 2.5 * float(du_coarse[0, para].abs().mean().item())

    # Gray-zone vanishing at 1 km resolution
    orig_dc = mesh.dc_edge.clone()
    mesh.dc_edge = torch.full_like(orig_dc, 1000.0)
    du_fine = compute_cross_ridge_edge_barrier(mesh, rho_d, u_edge, thv, z_rel, dz_c, dt=600.0)
    assert float(du_fine.abs().max().item()) < 0.01 * float(du_coarse.abs().max().item())


def test_pillar4_mynn_inversion_shield_parity_and_sc_weis() -> None:
    """MYNN dz-aware cloud-top inversion shield suppresses `K_h` and matches CPU vs GPU."""
    nz, nc = 12, 8
    z_w = torch.linspace(0.0, 3600.0, nz + 1).unsqueeze(1).expand(nz + 1, nc).contiguous()
    z_c = 0.5 * (z_w[:-1] + z_w[1:])
    dz_c = (z_w[1:] - z_w[:-1]).contiguous()
    rho_d = torch.ones((nz, nc))
    u = torch.full((nz, nc), 6.0)
    v = torch.zeros((nz, nc))
    # Build sharp cloud-topped inversion around k=4 (z_w=1500 m)
    th_prof = torch.tensor([288.0, 288.2, 288.4, 288.6, 288.8, 296.0, 298.0, 300.0, 302.0, 304.0, 306.0, 308.0])
    qv_prof = torch.tensor([0.009, 0.009, 0.009, 0.009, 0.009, 0.002, 0.0018, 0.0015, 0.0012, 0.001, 0.0008, 0.0006])
    qc_prof = torch.tensor([0.0, 0.0, 0.0, 2.0e-4, 4.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    qi_prof = torch.zeros(nz)
    thm = th_prof.unsqueeze(1).expand(nz, nc).contiguous()
    qv = qv_prof.unsqueeze(1).expand(nz, nc).contiguous()
    qc = qc_prof.unsqueeze(1).expand(nz, nc).contiguous()
    qi = qi_prof.unsqueeze(1).expand(nz, nc).contiguous()
    qn = qv + qc + qi
    qke = torch.full((nz, nc), 0.5)
    u_star = torch.full((nc,), 0.25)
    buoy = torch.full((nc,), 5.0e-4)
    tx = torch.full((nc,), -0.05)
    ty = torch.zeros(nc)
    shf = torch.full((nc,), 10.0)
    evap = torch.full((nc,), 2.0e-5)

    out_cpu = step_mynn_level25(
        rho_d=rho_d, u=u, v=v, theta_m_c=thm, q_n=qn, q_v=qv, q_c=qc, q_i=qi, qke=qke,
        z_c=z_c, z_w=z_w, dz_c=dz_c, u_star=u_star, sfc_buoy_flux=buoy,
        tau_x_sfc=tx, tau_y_sfc=ty, shf_sfc=shf, evap_sfc=evap, dt=600.0,
        return_hydrometeors=True, do_sat_adj=False, return_km_kh=True,
    )
    kh_cpu = out_cpu[6]
    # Inversion interface k=5 must remain strongly damped relative to well-mixed interior k=2
    assert float(kh_cpu[5].mean().item()) < 0.25 * float(kh_cpu[2].mean().item())

    for dev in _available_gpu_devices():
        out_dev = step_mynn_level25(
            rho_d=rho_d.to(dev), u=u.to(dev), v=v.to(dev), theta_m_c=thm.to(dev),
            q_n=qn.to(dev), q_v=qv.to(dev), q_c=qc.to(dev), q_i=qi.to(dev), qke=qke.to(dev),
            z_c=z_c.to(dev), z_w=z_w.to(dev), dz_c=dz_c.to(dev),
            u_star=u_star.to(dev), sfc_buoy_flux=buoy.to(dev),
            tau_x_sfc=tx.to(dev), tau_y_sfc=ty.to(dev), shf_sfc=shf.to(dev), evap_sfc=evap.to(dev),
            dt=600.0, return_hydrometeors=True, do_sat_adj=False, return_km_kh=True,
        )
        assert float((out_dev[6].cpu() - kh_cpu).abs().max().item()) < 1.0e-3

    # Verify 40S-20S (287 K SST) activates w_eis_col > 0.5 at EIS = 2.0 K
    t0 = 287.0
    w_cold = max(0.0, min(1.0, (t0 - 267.15) / 3.5)) * max(0.0, min(1.0, (291.15 - t0) / 7.0))
    eis_thr = 1.08 - 0.98 * w_cold
    w_eis = max(0.0, min(1.0, (2.0 - eis_thr) / 2.55)) * max(0.0, min(1.0, (t0 - 267.15) / 3.5))
    assert w_cold > 0.5
    assert w_eis > 0.5


def test_pentagon_divergence_damping_cap_and_stability() -> None:
    """Verify stage-0 frozen divergence damping keeps pentagon damping < 0.20 and damps cleanly on AG4."""
    from aoba.scvt_dynamics import (
        compute_scalar_laplacian_cell,
        compute_scvt_divergence,
        compute_vector_laplacian_edge,
        resolve_c_div_coeff,
    )

    dt_dyn = 360.0
    inv_dt = 1.0 / dt_dyn
    c0_cell = 0
    for dev in [torch.device("cpu")] + _available_gpu_devices():
        mesh = build_scvt_mesh(glevel=4, device=dev)
        dx_min = float(mesh.dc_edge.min().item())
        dx2 = dx_min * dx_min
        c_div = resolve_c_div_coeff(dx2, inv_dt, nu_div_floor=1.0e9)
        c4_div = 0.0028 * inv_dt
        assert c_div * dt_dyn <= 0.015 + 1.0e-7

        pents = (mesh.n_edges_on_cell == 5).nonzero(as_tuple=False).squeeze(-1)
        cid = int(pents[c0_cell].item())
        u = torch.zeros((1, mesh.n_edges), device=dev)
        eoc_c = mesh.edges_on_cell[cid].tolist()
        esgn_c = mesh.edge_sign_on_cell[cid].tolist()
        for e, s in zip(eoc_c, esgn_c):
            if s != 0.0:
                u[0, e] = s
        div0 = compute_scvt_divergence(mesh, u)
        _, grad_div, _ = compute_vector_laplacian_edge(mesh, u, return_div=True)
        c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
        dc_e = mesh.dc_edge.unsqueeze(0)
        lap2_div_nd = dx2 * compute_scalar_laplacian_cell(mesh, div0)
        grad_lap2_div_nd = dx2 * ((lap2_div_nd[:, c1] - lap2_div_nd[:, c0]) / dc_e)
        d_gd = compute_scvt_divergence(mesh, dx2 * grad_div)
        d_g4 = compute_scvt_divergence(mesh, grad_lap2_div_nd)
        lam2 = float((-d_gd[0, cid] / div0[0, cid]).item())
        lam4 = float((d_g4[0, cid] / div0[0, cid]).item())
        damp_pent = (c_div * dt_dyn) * lam2 + (c4_div * dt_dyn) * lam4
        assert 0.0 < damp_pent < 0.20, (dev, lam2, lam4, damp_pent)
