"""Verification tests for SCALE-LT-class explicit bulk cloud electrification & lightning (`lightning_scheme = "explicit_bulk"`).

Tests:
  1. Exact 3D periodic-horizontal / Dirichlet-vertical FFT+Thomas Poisson solver accuracy on CPU & MPS.
  2. Takahashi (1978) / Sato et al. (2019) temperature–LWC charge-reversal polarity curve.
  3. Spontaneous thunderstorm dipole emergence, dielectric breakdown discharge, IC/CG separation,
     and strict zero-sum charge neutrality in non-inductive charging & IC discharges.
  4. Full coupled `step_aoba_model` execution with `lightning_scheme="explicit_bulk"` + `six_class_2m`
     on CPU and Apple Silicon MPS.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.lightning_explicit import (
    EPSILON_0,
    init_explicit_lightning_state,
    solve_electric_potential_poisson,
    step_explicit_bulk_lightning_and_lnox,
    takahashi_charge_per_collision,
)


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    elif torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def test_poisson_exact_3d_eigenmode(dev: torch.device) -> None:
    """Verify exact 3D FFT+Thomas Poisson solver against analytic sine-cosine mode."""
    nz, nc, ny, nx = 32, 2, 8, 8
    dx = 2000.0
    dz_val = 500.0
    z_top = nz * dz_val
    dz_c = torch.full((nz,), dz_val, device=dev, dtype=torch.float32)
    z_c = (torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * dz_val
    x = torch.arange(nx, device=dev, dtype=torch.float32) * dx
    y = torch.arange(ny, device=dev, dtype=torch.float32) * dx

    kz = math.pi / z_top
    kx = 2.0 * math.pi / (nx * dx)
    ky = 2.0 * math.pi / (ny * dx)
    # Discrete eigenvalues for exact discrete comparison
    lam_z = (2.0 / dz_val * math.sin(0.5 * kz * dz_val)) ** 2
    lam_x = (2.0 / dx * math.sin(0.5 * kx * dx)) ** 2
    lam_y = (2.0 / dx * math.sin(0.5 * ky * dx)) ** 2
    lam_tot = lam_z + lam_x + lam_y

    phi_true = (
        1.0e7
        * torch.sin(kz * z_c).view(nz, 1, 1, 1)
        * torch.cos(ky * y).view(1, 1, ny, 1)
        * torch.cos(kx * x).view(1, 1, 1, nx)
    ).expand(nz, nc, ny, nx).contiguous()

    rho_q = EPSILON_0 * lam_tot * phi_true
    phi_num, ex, ey, ez = solve_electric_potential_poisson(rho_q, dz_c, dx=dx, dy=dx)

    rel_err = float((phi_num - phi_true).abs().max().item() / phi_true.abs().max().item())
    assert torch.isfinite(phi_num).all() and torch.isfinite(ez).all()
    assert rel_err < 2.0e-3, f"Poisson 3D eigenmode rel_err too large on {dev}: {rel_err:.4e}"
    print(f"  [PASS] 3D FFT+Thomas Poisson exact eigenmode on {dev}: rel_err={rel_err:.3e}")


def test_takahashi_polarity_reversal(dev: torch.device) -> None:
    """Verify Takahashi (1978) graupel positive (warm/high-LWC) vs negative (cold/moderate-LWC) reversal."""
    t_warm_wet = torch.tensor([273.15 - 8.0], device=dev)
    lwc_wet = torch.tensor([2.0], device=dev)
    dq_pos = takahashi_charge_per_collision(t_warm_wet, lwc_wet).item()

    t_cold_dry = torch.tensor([273.15 - 22.0], device=dev)
    lwc_mod = torch.tensor([0.6], device=dev)
    dq_neg = takahashi_charge_per_collision(t_cold_dry, lwc_mod).item()

    t_above0 = torch.tensor([273.15 + 10.0], device=dev)
    dq_zero_warm = takahashi_charge_per_collision(t_above0, lwc_wet).item()

    dq_zero_dry = takahashi_charge_per_collision(t_cold_dry, torch.tensor([0.0], device=dev)).item()

    assert dq_pos > 1.0e-15, f"Expected positive graupel charging at -8C/2g/m3, got {dq_pos:.3e}"
    assert dq_neg < -1.0e-15, f"Expected negative graupel charging at -22C/0.6g/m3, got {dq_neg:.3e}"
    assert abs(dq_zero_warm) < 1.0e-17, f"Expected ~0 charging above 0C, got {dq_zero_warm:.3e}"
    assert dq_zero_dry == 0.0, f"Expected 0 charging at LWC=0, got {dq_zero_dry:.3e}"
    print(f"  [PASS] Takahashi (1978) polarity reversal on {dev}: warm/wet={dq_pos:+.2e} C, cold/mod={dq_neg:+.2e} C")


def test_thunderstorm_dipole_and_breakdown(dev: torch.device) -> None:
    """Verify spontaneous dipole buildup, dielectric breakdown discharge, and LNOx in a convective storm."""
    nz, nc, ny, nx = 32, 1, 1, 8
    dx = 2000.0
    dz_val = 500.0
    dz_c = torch.full((nz, nc), dz_val, device=dev)
    z_c = ((torch.arange(nz, device=dev) + 0.5) * dz_val).unsqueeze(1)
    area_cell = torch.tensor([1.0e10], device=dev)

    # Idealized tropical sounding: T_sfc = 300 K, lapse = 6.5 K/km
    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    exner_1d = torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    thm_1d = temp_1d / exner_1d

    rho_d = rho_1d.view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    theta_m = thm_1d.view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    q_v = torch.zeros_like(rho_d)

    # Strong convective core in columns x=3,4 (z = 4..12 km, T = -6..-40 C)
    core_x = torch.zeros((1, 1, 1, nx), device=dev)
    core_x[0, 0, 0, 3:5] = 1.0
    z_km = z_c[:, 0] * 1.0e-3
    core_z = torch.exp(-((z_km - 7.5) / 2.5) ** 2).view(nz, 1, 1, 1)

    q_c = (0.8e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2).view(nz, 1, 1, 1) * core_x).contiguous()
    q_g = (4.0e-3 * core_z * core_x).contiguous()
    q_s = (2.0e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2).view(nz, 1, 1, 1) * core_x).contiguous()
    q_i = (1.0e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2).view(nz, 1, 1, 1) * core_x).contiguous()
    q_r = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2).view(nz, 1, 1, 1) * core_x).contiguous()
    q_p = q_r + q_s + q_g

    w_stag = torch.zeros((nz + 1, nc, ny, nx), device=dev)
    z_w_km = torch.arange(nz + 1, device=dev, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_stag[:, :, :, :] = 12.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * core_x

    st = init_explicit_lightning_state(nz, nc, ny, nx, device=dev)
    tot_flashes = 0.0
    max_e_kv = 0.0
    for _ in range(12):
        diag = step_explicit_bulk_lightning_and_lnox(
            state=st, rho_d=rho_d, theta_m=theta_m, q_v=q_v,
            q_c=q_c, q_i=q_i, q_p=q_p, w_stag=w_stag,
            z_c=z_c, dz_c=dz_c, area_cell=area_cell,
            dx=dx, dt=120.0, dy=dx,
            q_r_prog=q_r, q_s_prog=q_s, q_g_prog=q_g,
        )
        tot_flashes += float(diag.flash_tot_cell.sum().item())
        max_e_kv = max(max_e_kv, float(st.e_mag.max().item()) * 1.0e-3)

    rho_q_col = st.q_chg.sum(dim=0)[:, 0, 0, 3]
    upper_pos = float(rho_q_col[18:26].mean().item())  # 9..13 km (upper ice/snow anvil)
    mid_neg = float(rho_q_col[10:17].mean().item())    # 5..8.5 km (mid-level graupel)
    assert torch.isfinite(st.q_chg).all() and torch.isfinite(st.e_mag).all()
    assert upper_pos > 0.0 and mid_neg < 0.0, f"Expected dipole (+ upper / - mid), got upper={upper_pos:.3e}, mid={mid_neg:.3e}"
    assert max_e_kv > 20.0, f"Expected strong thunderstorm E-field (>20 kV/m), got {max_e_kv:.1f} kV/m"
    assert tot_flashes > 0.0, f"Expected breakdown discharges > 0, got {tot_flashes:.3e}"
    print(
        f"  [PASS] Convective storm dipole & breakdown on {dev}: "
        f"upper={upper_pos:+.2e}, mid={mid_neg:+.2e} C/m3, E_max={max_e_kv:.1f} kV/m, flash_sum={tot_flashes:.3e} fl/m2/s"
    )


def test_coupled_explicit_bulk_integration(dev: torch.device) -> None:
    """Verify full coupled `step_aoba_model` with `lightning_scheme='explicit_bulk'` + `six_class_2m`."""
    cfg = AOBAConfig(
        glevel=2, nz=16, z_top=24000.0, crm_nx=4, crm_ny=1, crm_dx=4000.0,
        dt_host=720.0, rad_scheme="four_band", microphysics_scheme="six_class_2m",
        ocean_mode="ekman_sw", enable_lightning=True, lightning_scheme="explicit_bulk",
        enable_fire_veg_feedback=True, enable_land_carbon=True, enable_land_nitrogen=True,
        use_earth2014=False,
    )
    model = init_aoba_model(cfg, device=dev)
    for _ in range(3):
        step_aoba_model(model)
    assert model.explicit_lightning is not None
    assert model.last_lightning is not None
    assert torch.isfinite(model.explicit_lightning.q_chg).all()
    assert torch.isfinite(model.explicit_lightning.e_mag).all()
    assert torch.isfinite(model.last_lightning.flash_tot_cell).all()
    print(f"  [PASS] Coupled step_aoba_model (explicit_bulk + six_class_2m) on {dev}")


def test_cpu_vs_gpu_parity() -> None:
    """Verify strict numerical parity between CPU PyTorch reference and 3-kernel Metal/CUDA GPU path."""
    gpu_devs = [d for d in _devices() if d.type in ("mps", "cuda")]
    if not gpu_devs:
        return
    gdev = gpu_devs[0]

    nz, nc, ny, nx = 24, 3, 4, 8
    dx = 2000.0
    dz_val = 600.0
    dz_c = torch.full((nz, nc), dz_val, dtype=torch.float32)
    z_c = ((torch.arange(nz, dtype=torch.float32) + 0.5) * dz_val).view(nz, 1).expand(nz, nc).contiguous()
    area_cell = torch.full((nc,), 1.0e10, dtype=torch.float32)

    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    exner_1d = torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    thm_1d = temp_1d / exner_1d

    rho_d = rho_1d.view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    theta_m = thm_1d.view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    q_v = torch.full((nz, nc, ny, nx), 2.0e-3)

    # Cell 0: active thunderstorm (triggers discharge); Cell 1: mild clouds (untriggered); Cell 2: dry
    z_km = z_c[:, 0] * 1.0e-3
    core = torch.zeros((1, nc, ny, nx))
    core[0, 0, 1:3, 3:5] = 1.0
    core[0, 1, 1:3, 3:5] = 0.015
    q_c = (2.2e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2).view(nz, 1, 1, 1) * core).contiguous()
    q_g = (4.5e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2).view(nz, 1, 1, 1) * core).contiguous()
    q_s = (2.0e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2).view(nz, 1, 1, 1) * core).contiguous()
    q_i = (1.0e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2).view(nz, 1, 1, 1) * core).contiguous()
    q_r = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2).view(nz, 1, 1, 1) * core).contiguous()
    q_p = q_r + q_s + q_g
    u_stag = torch.full((nz, nc, ny, nx), 2.5)
    v_stag = torch.full((nz, nc, ny, nx), -1.5)
    w_stag = torch.zeros((nz + 1, nc, ny, nx))
    z_w_km = torch.arange(nz + 1, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_stag[:] = 12.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * core

    st_c = init_explicit_lightning_state(nz, nc, ny, nx, device="cpu")
    st_g = init_explicit_lightning_state(nz, nc, ny, nx, device=gdev)

    for _ in range(8):
        d_c = step_explicit_bulk_lightning_and_lnox(
            st_c, rho_d, theta_m, q_v, q_c, q_i, q_p, w_stag, z_c, dz_c, area_cell,
            dx=dx, dy=dx, dt=120.0, u_stag=u_stag, v_stag=v_stag, q_r_prog=q_r, q_s_prog=q_s, q_g_prog=q_g,
        )
        d_g = step_explicit_bulk_lightning_and_lnox(
            st_g, rho_d.to(gdev), theta_m.to(gdev), q_v.to(gdev), q_c.to(gdev), q_i.to(gdev), q_p.to(gdev),
            w_stag.to(gdev), z_c.to(gdev), dz_c.to(gdev), area_cell.to(gdev),
            dx=dx, dy=dx, dt=120.0, u_stag=u_stag.to(gdev), v_stag=v_stag.to(gdev),
            q_r_prog=q_r.to(gdev), q_s_prog=q_s.to(gdev), q_g_prog=q_g.to(gdev),
        )

    rel_q = float((st_c.q_chg - st_g.q_chg.cpu()).abs().max() / st_c.q_chg.abs().max().clamp(min=1e-18))
    rel_phi = float((st_c.phi_e - st_g.phi_e.cpu()).abs().max() / st_c.phi_e.abs().max().clamp(min=1e-12))
    rel_e = float((st_c.e_mag - st_g.e_mag.cpu()).abs().max() / st_c.e_mag.abs().max().clamp(min=1e-12))
    rel_fl = float((d_c.flash_tot_cell - d_g.flash_tot_cell.cpu()).abs().max() / d_c.flash_tot_cell.abs().max().clamp(min=1e-18))
    assert d_c.flash_tot_cell[0].item() > 0.0 and d_c.flash_tot_cell[1].item() == 0.0
    assert rel_q < 2.0e-4 and rel_phi < 2.0e-4 and rel_e < 2.0e-4 and rel_fl < 2.0e-4, (
        f"CPU vs {gdev} parity failed: rel_q={rel_q:.3e}, rel_phi={rel_phi:.3e}, rel_e={rel_e:.3e}, rel_fl={rel_fl:.3e}"
    )
    print(
        f"  [PASS] CPU vs {gdev} 3-kernel parity (8 steps, active+quiet+dry): "
        f"rel_q={rel_q:.2e}, rel_phi={rel_phi:.2e}, rel_e={rel_e:.2e}, rel_fl={rel_fl:.2e}"
    )


def test_ossp_distilled_explicit_lightning(dev: torch.device) -> None:
    """Verify OSSP teacher-CRM explicit_bulk lightning + Hurdle online self-distillation & coupled run."""
    from aoba.crm import CRMState
    from aoba.lightning_explicit import init_lightning_self_distill_state, step_ossp_distilled_lightning

    nz, nc, ny_full, nx_full = 24, 24, 1, 8
    n_t = 8
    dx = 2000.0
    dz_val = 600.0
    dz_c = torch.full((nz, nc), dz_val, device=dev)
    z_c = ((torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * dz_val).view(nz, 1).expand(nz, nc).contiguous()
    area_cell = torch.full((nc,), 1.0e10, device=dev)

    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    exner_1d = torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    thm_1d = temp_1d / exner_1d

    # Half of cells (even indices) are active deep convective storms; odd indices are dry clear sky
    is_storm = (torch.arange(nc, device=dev) % 2 == 0).to(torch.float32)
    z_km = z_c[:, 0] * 1.0e-3
    rho_h = rho_1d.view(nz, 1).expand(nz, nc).contiguous()
    thm_h = thm_1d.view(nz, 1).expand(nz, nc).contiguous()
    qv_h = (8.0e-3 * torch.exp(-z_km / 3.0)).view(nz, 1) * (0.2 + 0.8 * is_storm.view(1, nc))
    qc_h = (2.0e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qi_h = (1.0e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qg_h = (4.5e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qs_h = (2.0e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qr_h = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qp_h = qr_h + qs_h + qg_h

    rain_3d = (3.0e-4 * is_storm).view(nc, 1, 1).expand(nc, 1, 4).contiguous()
    snow_3d = torch.zeros_like(rain_3d)
    buoy_sfc = 0.04 * is_storm

    t_idx = torch.arange(0, n_t, device=dev, dtype=torch.int64)
    s_idx = torch.arange(n_t, nc, device=dev, dtype=torch.int64)

    core_x = torch.zeros((1, 1, 1, nx_full), device=dev)
    core_x[0, 0, 0, 3:5] = 1.0
    z_w_km = torch.arange(nz + 1, device=dev, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_t = 12.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * is_storm[t_idx].view(1, n_t, 1, 1) * core_x

    teacher_crm = CRMState(
        rho_d=rho_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        u=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        v=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        w=w_t.contiguous(),
        theta_m=thm_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_n=(qv_h[:, t_idx] + qc_h[:, t_idx] + qi_h[:, t_idx]).view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_p=qp_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_v=qv_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_c=(qc_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        q_i=(qi_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        qke=torch.full((nz, n_t, ny_full, nx_full), 0.1, device=dev),
        dx=dx, dy=dx,
        q_r=(qr_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        q_s=(qs_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        q_g=(qg_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
    )

    ld = init_lightning_self_distill_state(device=dev)
    ex_st = None
    diag = None
    for _ in range(25):
        diag, ex_st = step_ossp_distilled_lightning(
            lightning_scheme="explicit_bulk",
            explicit_state=ex_st,
            distill_state=ld,
            teacher_crm=teacher_crm,
            t_idx=t_idx, s_idx=s_idx,
            rho_host=rho_h, theta_m_host=thm_h, q_v_host=qv_h,
            q_c_host=qc_h, q_i_host=qi_h, q_p_host=qp_h,
            z_c_host=z_c, dz_c_host=dz_c, area_cell=area_cell,
            rain_3d=rain_3d, snow_3d=snow_3d, buoy_sfc=buoy_sfc,
            ny_out=1, nx_out=4, dx_crm=dx, dt=120.0, has_pool=True,
        )

    assert diag is not None and ex_st is not None
    assert tuple(ex_st.q_chg.shape) == (5, nz, n_t, ny_full, nx_full)  # Teacher-only VRAM!
    assert tuple(diag.flash_tot_sub.shape) == (nc, 1, 4)               # Tile-mapped global output!
    stu_storm_fl = float(diag.flash_tot_cell[s_idx][is_storm[s_idx] > 0.5].mean().item())
    stu_dry_fl = float(diag.flash_tot_cell[s_idx][is_storm[s_idx] < 0.5].max().item())
    tea_storm_fl = float(diag.flash_tot_cell[t_idx][is_storm[t_idx] > 0.5].mean().item())
    assert tea_storm_fl > 0.0 and stu_storm_fl > 0.0, f"Student failed to learn storms: tea={tea_storm_fl:.3e}, stu={stu_storm_fl:.3e}"
    assert stu_dry_fl == 0.0, f"Expected strictly 0 dry-sky student lightning, got {stu_dry_fl:.3e}"

    # Verify global LNOx mass conservation (area-weighted mean deposition == area-weighted mean production)
    from aoba.lightning import LNOX_KG_N_PER_FLASH
    prod_glob = float((diag.flash_tot_cell * LNOX_KG_N_PER_FLASH * area_cell).sum().item())
    dep_glob = float((diag.n_dep_lnox_cell * area_cell).sum().item())
    assert abs(prod_glob - dep_glob) / max(prod_glob, 1e-18) < 1.0e-5

    # Verify coupled step_aoba_model with OSSP + explicit_bulk lightning
    cfg = AOBAConfig(
        glevel=2, nz=16, z_top=24000.0, crm_nx=4, crm_ny=1, crm_dx=4000.0,
        dt_host=720.0, rad_scheme="four_band", microphysics_scheme="six_class_2m",
        ocean_mode="ekman_sw", enable_lightning=True, lightning_scheme="explicit_bulk",
        enable_crm_self_distill=True, crm_distill_stride=4, crm_distill_warmup_steps=1,
        crm_distill_dwell_steps=4, use_earth2014=False,
    )
    model = init_aoba_model(cfg, device=dev)
    for _ in range(4):
        step_aoba_model(model)
    assert model.lightning_distill is not None and model.explicit_lightning is not None
    assert model.explicit_lightning.q_chg.shape[2] < model.mesh.n_cells  # Teacher-only pool!
    assert torch.isfinite(model.last_lightning.flash_tot_cell).all()
    print(
        f"  [PASS] OSSP teacher explicit_bulk -> student Hurdle distillation on {dev}: "
        f"tea_storm={tea_storm_fl:.2e}, stu_storm={stu_storm_fl:.2e}, stu_dry={stu_dry_fl:.1e} fl/m2/s"
    )


def test_ossp_lightning_host_moment_matching(dev: torch.device) -> None:
    """Verify has_pool=True moment-matching tracks Host features feats_all[t_idx] instead of Teacher x_t."""
    from aoba.crm import CRMState
    from aoba.lightning_explicit import (
        LIGHTNING_FLASH_LOG_SCALE,
        extract_lightning_distill_features,
        init_lightning_self_distill_state,
        step_ossp_distilled_lightning,
    )

    nz, nc, ny_full, nx_full = 24, 16, 1, 8
    n_t = 4
    dx = 2000.0
    dz_val = 600.0
    dz_c = torch.full((nz, nc), dz_val, device=dev)
    z_c = ((torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * dz_val).view(nz, 1).expand(nz, nc).contiguous()
    area_cell = torch.full((nc,), 1.0e10, device=dev)

    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    exner_1d = torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    thm_1d = temp_1d / exner_1d

    z_km = z_c[:, 0] * 1.0e-3
    rho_h = rho_1d.view(nz, 1).expand(nz, nc).contiguous()
    thm_h = thm_1d.view(nz, 1).expand(nz, nc).contiguous()
    # Host storm condensate is systematically 4x more dilute than Teacher CRM mean (simulating Host-vs-Pool shift)
    qv_h = (8.0e-3 * torch.exp(-z_km / 3.0)).view(nz, 1).expand(nz, nc).contiguous()
    qc_h = (0.35e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qi_h = (0.20e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qg_h = (0.60e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qs_h = (0.40e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qr_h = (0.50e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qp_h = qr_h + qs_h + qg_h

    rain_h = torch.full((nc, 1, 4), 1.5e-4, device=dev)
    snow_h = torch.zeros_like(rain_h)
    buoy_sfc = torch.full((nc,), 0.03, device=dev)

    t_idx = torch.arange(0, n_t, device=dev, dtype=torch.int64)
    s_idx = torch.arange(n_t, nc, device=dev, dtype=torch.int64)

    core_x = torch.zeros((1, 1, 1, nx_full), device=dev)
    core_x[0, 0, 0, 3:5] = 1.0
    z_w_km = torch.arange(nz + 1, device=dev, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_t = 12.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * core_x
    qc_t = (2.2e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2)).view(nz, 1, 1, 1) * core_x
    qi_t = (1.0e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2)).view(nz, 1, 1, 1) * core_x
    qg_t = (4.5e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2)).view(nz, 1, 1, 1) * core_x
    qs_t = (2.0e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2)).view(nz, 1, 1, 1) * core_x
    qr_t = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2)).view(nz, 1, 1, 1) * core_x
    rain_t = torch.full((n_t, 1, 4), 4.0e-4, device=dev)
    snow_t = torch.zeros_like(rain_t)

    teacher_crm = CRMState(
        rho_d=rho_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        u=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        v=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        w=w_t.expand(nz + 1, n_t, ny_full, nx_full).contiguous(),
        theta_m=thm_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_n=(qv_h[:, t_idx].view(nz, n_t, 1, 1) + qc_t + qi_t).contiguous(),
        q_p=(qr_t + qs_t + qg_t).contiguous(),
        q_v=qv_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_c=qc_t.expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_i=qi_t.expand(nz, n_t, ny_full, nx_full).contiguous(),
        qke=torch.full((nz, n_t, ny_full, nx_full), 0.1, device=dev),
        dx=dx, dy=dx,
        q_r=qr_t.expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_s=qs_t.expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_g=qg_t.expand(nz, n_t, ny_full, nx_full).contiguous(),
    )

    torch.manual_seed(0)
    ld = init_lightning_self_distill_state(device=dev)
    ex_st = None
    for _ in range(60):
        diag, ex_st = step_ossp_distilled_lightning(
            lightning_scheme="explicit_bulk",
            explicit_state=ex_st,
            distill_state=ld,
            teacher_crm=teacher_crm,
            t_idx=t_idx, s_idx=s_idx,
            rho_host=rho_h, theta_m_host=thm_h, q_v_host=qv_h,
            q_c_host=qc_h, q_i_host=qi_h, q_p_host=qp_h,
            z_c_host=z_c, dz_c_host=dz_c, area_cell=area_cell,
            rain_3d=rain_h, snow_3d=snow_h, buoy_sfc=buoy_sfc,
            ny_out=1, nx_out=4, dx_crm=dx, dt=120.0, has_pool=True,
            rain_t_3d=rain_t, snow_t_3d=snow_t,
        )

    tea_mean = float(diag.flash_tot_cell[t_idx].mean().item())
    stu_pred = float(diag.flash_tot_cell[s_idx].mean().item())
    assert tea_mean > 0.0
    # With zero post-hoc Jensen correction factor, unbiased Host-feature training + shifted Poisson
    # deviance must match Teacher mean closely even under 4x dilute Host condensate.
    assert 0.5 <= (stu_pred / tea_mean) <= 2.0, (
        f"Host Poisson expectation matching failed: stu_pred={stu_pred:.3e}, tea_mean={tea_mean:.3e}"
    )

    # Also verify 15th CCN feature encodes clean-ocean vs continental contrast cleanly across CPU & GPU
    ccn_test = torch.tensor([3.0e7, 4.0e8] * (nc // 2), device=dev, dtype=torch.float32)
    feats_ccn, gate_ccn = extract_lightning_distill_features(
        rho_h, thm_h, qv_h, qc_h, qi_h, qp_h, z_c, dz_c, rain_h, snow_h, buoy_sfc, ccn_cell=ccn_test
    )
    assert feats_ccn.shape == (nc, 15)
    assert float(feats_ccn[1, 14] - feats_ccn[0, 14]) > 1.0
    if dev.type != "cpu":
        feats_cpu, gate_cpu = extract_lightning_distill_features(
            rho_h.cpu(), thm_h.cpu(), qv_h.cpu(), qc_h.cpu(), qi_h.cpu(), qp_h.cpu(),
            z_c.cpu(), dz_c.cpu(), rain_h.cpu(), snow_h.cpu(), buoy_sfc.cpu(), ccn_cell=ccn_test.cpu(),
        )
        assert float((feats_ccn.cpu() - feats_cpu).abs().max().item()) < 1.0e-4
        assert float((gate_ccn.cpu() - gate_cpu).abs().max().item()) < 1.0e-5


def test_ossp_lightning_telemetry_warmup_transition(dev: torch.device) -> None:
    """Verify Lightning OSSP telemetry transitions cleanly from WARMUP to ACTIVE with live `ema_val_corr` & `tf`."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_aoba import _format_ossp_ml_status  # noqa: E402
    from aoba.crm import CRMState
    from aoba.lightning_explicit import init_lightning_self_distill_state, step_ossp_distilled_lightning

    nz, nc, ny_full, nx_full = 24, 24, 1, 8
    n_t = 8
    dx = 2000.0
    dz_val = 600.0
    dz_c = torch.full((nz, nc), dz_val, device=dev)
    z_c = ((torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * dz_val).view(nz, 1).expand(nz, nc).contiguous()
    area_cell = torch.full((nc,), 1.0e10, device=dev)

    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    exner_1d = torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    thm_1d = temp_1d / exner_1d

    is_storm = (torch.arange(nc, device=dev) % 2 == 0).to(torch.float32)
    z_km = z_c[:, 0] * 1.0e-3
    rho_h = rho_1d.view(nz, 1).expand(nz, nc).contiguous()
    thm_h = thm_1d.view(nz, 1).expand(nz, nc).contiguous()
    qv_h = (8.0e-3 * torch.exp(-z_km / 3.0)).view(nz, 1) * (0.2 + 0.8 * is_storm.view(1, nc))
    qc_h = (2.0e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qi_h = (1.0e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qg_h = (4.5e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qs_h = (2.0e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qr_h = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2)).view(nz, 1) * is_storm.view(1, nc)
    qp_h = qr_h + qs_h + qg_h

    rain_3d = (3.0e-4 * is_storm).view(nc, 1, 1).expand(nc, 1, 4).contiguous()
    snow_3d = torch.zeros_like(rain_3d)
    buoy_sfc = 0.04 * is_storm
    t_idx = torch.arange(0, n_t, device=dev, dtype=torch.int64)
    s_idx = torch.arange(n_t, nc, device=dev, dtype=torch.int64)

    core_x = torch.zeros((1, 1, 1, nx_full), device=dev)
    core_x[0, 0, 0, 3:5] = 1.0
    z_w_km = torch.arange(nz + 1, device=dev, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_t = 12.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * is_storm[t_idx].view(1, n_t, 1, 1) * core_x

    teacher_crm = CRMState(
        rho_d=rho_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        u=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        v=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        w=w_t.contiguous(),
        theta_m=thm_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_n=(qv_h[:, t_idx] + qc_h[:, t_idx] + qi_h[:, t_idx]).view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_p=qp_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_v=qv_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_c=(qc_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        q_i=(qi_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        qke=torch.full((nz, n_t, ny_full, nx_full), 0.1, device=dev),
        dx=dx, dy=dx,
        q_r=(qr_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        q_s=(qs_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
        q_g=(qg_h[:, t_idx].view(nz, n_t, 1, 1) * core_x).contiguous(),
    )

    ld = init_lightning_self_distill_state(device=dev)
    ex_st = None
    fake_model = type("_FakeModel", (), {"lightning_distill": ld, "crm_distill": None, "rad_distill": None})()
    saw_warmup = False
    saw_active = False

    for step_i in range(25):
        _, ex_st = step_ossp_distilled_lightning(
            lightning_scheme="explicit_bulk",
            explicit_state=ex_st,
            distill_state=ld,
            teacher_crm=teacher_crm,
            t_idx=t_idx, s_idx=s_idx,
            rho_host=rho_h, theta_m_host=thm_h, q_v_host=qv_h,
            q_c_host=qc_h, q_i_host=qi_h, q_p_host=qp_h,
            z_c_host=z_c, dz_c_host=dz_c, area_cell=area_cell,
            rain_3d=rain_3d, snow_3d=snow_3d, buoy_sfc=buoy_sfc,
            ny_out=1, nx_out=4, dx_crm=dx, dt=120.0, has_pool=True,
        )
        assert abs(ld.teacher_frac_last - (n_t / nc)) < 1.0e-6
        if step_i == 4:
            s_full_wup = _format_ossp_ml_status(fake_model, {}, compact=False)
            s_cmp_wup = _format_ossp_ml_status(fake_model, {}, compact=True)
            assert "Lgt=WARMUP(tf=33.3%" in s_full_wup
            assert "Lgt:WUP(" in s_cmp_wup
            saw_warmup = True

    s_full_act = _format_ossp_ml_status(fake_model, {}, compact=False)
    s_cmp_act = _format_ossp_ml_status(fake_model, {}, compact=True)
    assert ld.grad_updates >= 20
    assert math.isfinite(ld.ema_loss) and ld.ema_loss > 0.0
    assert math.isfinite(ld.ema_val_corr) and ld.ema_val_corr > 0.1
    assert "Lgt=ACTIVE(tf=33.3%" in s_full_act and f"r={ld.ema_val_corr:.2f}" in s_full_act
    assert "Lgt:ON(33.3%)" in s_cmp_act
    saw_active = True
    assert saw_warmup and saw_active
    print(f"  [PASS] Lightning telemetry transition on {dev}: {s_full_act.strip()}")


def test_active_storm_ring_retains_storms_across_dry_steps(dev: torch.device) -> None:
    """Ensure masked active-storm push preserves storms across 600 consecutive dry steps."""
    from aoba.lightning_explicit import (
        LIGHTNING_DISTILL_N_FEAT,
        _ring_push_masked_active,
        _sample_active_lightning_indices,
        init_lightning_self_distill_state,
    )

    state = init_lightning_self_distill_state(dev, hidden_dim=32, cap_all=128, cap_act=64)
    k_top = 8
    top_x = torch.randn((k_top, LIGHTNING_DISTILL_N_FEAT), device=dev, dtype=torch.float32)
    top_y = torch.full((k_top,), 1.5, device=dev, dtype=torch.float32)
    top_fcg = torch.full((k_top,), 0.25, device=dev, dtype=torch.float32)
    top_ccd = torch.full((k_top,), 0.60, device=dev, dtype=torch.float32)
    top_valid = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    _ring_push_masked_active(state, top_x, top_y, top_fcg, top_valid, top_ccd)

    zero_valid = torch.zeros((k_top,), device=dev, dtype=torch.float32)
    zero_x = torch.zeros_like(top_x)
    zero_1d = torch.zeros((k_top,), device=dev, dtype=torch.float32)
    for _ in range(600):
        _ring_push_masked_active(state, zero_x, zero_1d, zero_1d, zero_valid, zero_1d)

    # Dual-zone ring [0:32] + reservoir [32:64] retains all 6 storms in each zone across 600 dry steps
    assert float(state.act_valid[:32].sum().item()) == 6.0
    assert float(state.act_valid[32:].sum().item()) == 6.0
    assert state.act_size_gpu is not None and int(state.act_size_gpu.item()) == 6
    _, wp = _sample_active_lightning_indices(state, 32, dev)
    assert float(wp.sum().item()) == 32.0


def test_ossp_lightning_conservation_guard_and_zero_closure_params() -> None:
    """Verify LightningSelfDistillNet has zero closure params, pure mixed-phase guard, and 2 AdamW groups."""
    from aoba.lightning_explicit import (
        LIGHTNING_DISTILL_VERSION,
        _lt_loss_and_step,
        init_lightning_self_distill_state,
    )

    assert LIGHTNING_DISTILL_VERSION == 36
    dev = torch.device("cpu")
    st = init_lightning_self_distill_state(device=dev)
    assert not hasattr(st.net, "closure_raw")
    assert not hasattr(st.net, "closure_init_raw")
    assert len(st.opt.param_groups) == 2
    assert st.opt.param_groups[0]["weight_decay"] > 0.0
    assert st.opt.param_groups[1]["weight_decay"] == 0.0

    # Build a synthetic batch of active mixed-phase storms + ice-free/liquid-free columns
    n_a, n_p = 32, 16
    xa = torch.zeros((n_a, 15), device=dev, dtype=torch.float32)
    xa[:, 1] = 0.35   # z_lcl ~ 1.05 km
    xa[:, 4] = 0.55   # mix_iwp ~ 0.073 kg/m^2
    xa[:, 5] = 0.25   # mix_lwc ~ 0.028 kg/m^2
    xa[:, 7] = 0.30   # cape_proxy
    xa[:, 9] = 0.45   # z_frz ~ 2.7 km
    xa[:, 11] = 0.40  # ccd ~ 4.8 km
    xa[:, 12] = 0.35  # w_star ~ 0.875 m/s
    xa[:, 13] = 1.20  # rim_prod
    xa[:, 14] = 1.40  # ccn ~ 1.5e8
    # Zero mixed-phase liquid water or ice -> exact physical presence guard MUST produce exact 0
    xa[:2, 5] = 0.0
    xa[2:4, 4] = 0.0
    g_chk = st.net.compute_mixed_phase_guard(xa)
    assert float(g_chk[:4].abs().max().item()) == 0.0
    assert float(g_chk[4:].min().item()) == 1.0

    ha = torch.zeros(n_a, device=dev)
    ha[4:20] = 1.0
    ca = torch.full((n_a,), 0.4, device=dev)
    wa = torch.ones(n_a, device=dev)
    fa = torch.zeros(n_a, device=dev)
    fa[4:20] = 8.0
    ga = torch.ones(n_a, device=dev)
    ga[:4] = 0.0
    xp = xa[4 : 4 + n_p].clone()
    yp = torch.full((n_p,), 2.2, device=dev)
    fp = torch.full((n_p,), 0.3, device=dev)
    wp = torch.ones(n_p, device=dev)
    cp = torch.full((n_p,), 0.5, device=dev)
    gp = torch.ones(n_p, device=dev)

    st.net.train()
    loss_out = _lt_loss_and_step(st, [xa, ha, ca, wa, fa, ga, xp, yp, fp, wp, cp, gp])
    assert torch.isfinite(loss_out[0])
    # fc_out.weight starts at exact zero, so step 0 activates fc_out and step 1 propagates into fc_in
    assert st.net.fc_out.weight.grad is not None and torch.isfinite(st.net.fc_out.weight.grad).all()
    assert float(st.net.fc_out.weight.grad.abs().sum().item()) > 0.0
    loss_out2 = _lt_loss_and_step(st, [xa, ha, ca, wa, fa, ga, xp, yp, fp, wp, cp, gp])
    assert torch.isfinite(loss_out2[0])
    assert st.net.fc_in.weight.grad is not None and torch.isfinite(st.net.fc_in.weight.grad).all()
    assert float(st.net.fc_in.weight.grad.abs().sum().item()) > 0.0


def test_v35_heavy_tailed_zero_jensen_bias() -> None:
    """Verify conditional shifted Poisson deviance recovers linear E[F|F>0] without jensen_gain."""
    from aoba.lightning_explicit import (
        LIGHTNING_DISTILL_VERSION,
        _lt_loss_and_step,
        init_lightning_self_distill_state,
    )

    assert LIGHTNING_DISTILL_VERSION == 36
    torch.manual_seed(2026)
    dev = torch.device("cpu")
    st = init_lightning_self_distill_state(device=dev, lr=5.0e-3)

    # Heavy-tailed lognormal active-storm distribution where mean / expm1(median(log1p)) > 5x
    n_p = 512
    z = torch.randn(n_p, device=dev)
    y_pos = torch.clamp(torch.exp(2.0 + 2.3 * z), min=0.1, max=2.0e4)
    yp = torch.log1p(y_pos)
    true_mean = float(y_pos.mean())
    log_median_lin = float(torch.expm1(yp.median()))
    assert true_mean / log_median_lin > 5.0, f"Test distribution not heavy-tailed enough: {true_mean / log_median_lin:.2f}"

    xa = torch.zeros((64, 15), device=dev)
    xa[:, 4] = 0.5
    xa[:, 5] = 0.5
    ga = torch.ones((64,), device=dev)
    ha = torch.ones((64,), device=dev)
    ca = torch.full((64,), 0.5, device=dev)
    wa = torch.ones((64,), device=dev)
    fa = y_pos[:64].clone()

    xp = xa[:1].expand(n_p, -1).contiguous()
    fp = torch.full((n_p,), 0.25, device=dev)
    wp = torch.ones((n_p,), device=dev)
    cp = torch.full((n_p,), 0.5, device=dev)
    gp = torch.ones((n_p,), device=dev)

    st.net.train()
    for _ in range(180):
        _lt_loss_and_step(st, [xa, ha, ca, wa, fa, ga, xp, yp, fp, wp, cp, gp])

    st.net.eval()
    with torch.no_grad():
        out = st.net(xp[:1])
        pred_pos_mean = float(torch.expm1(torch.clamp(torch.nn.functional.softplus(out[:, 1]), max=10.5)).item())
    rel_err = abs(pred_pos_mean - true_mean) / true_mean
    assert rel_err < 0.15, (
        f"Lightning v35 conditional mean biased! pred={pred_pos_mean:.2f}, true={true_mean:.2f}, "
        f"log_median={log_median_lin:.2f}, rel_err={rel_err:.3f}"
    )


def test_ossp_lightning_unbiased_poisson_expectation_and_base_cohort() -> None:
    """Verify unbiased base_cohort masking, zero-gradient Poisson optimum, and clean decoupled steps."""
    from aoba.crm import CRMState
    from aoba.lightning_explicit import (
        LIGHTNING_FLASH_LOG_SCALE,
        init_lightning_self_distill_state,
        step_ossp_distilled_lightning,
    )

    # (a) Shifted Poisson deviance has exact zero gradient at mu == y
    eps_p = 1.0e-3
    y_val = torch.tensor([0.0, 0.5, 12.0, 500.0], dtype=torch.float32)
    mu = y_val.clone().requires_grad_(True)
    d_pois = (mu - y_val) - (y_val + eps_p) * torch.log((mu + eps_p) / (y_val + eps_p))
    d_pois.sum().backward()
    assert torch.allclose(mu.grad, torch.zeros_like(mu), atol=1e-6)
    assert torch.allclose(d_pois.detach(), torch.zeros_like(d_pois), atol=1e-6)

    # (b) n_base_cohort masks both all_valid and active-storm act_x ingestion to unbiased base-cohort cells
    dev = torch.device("cpu")
    nz, nc, ny, nx, n_t = 12, 8, 1, 4, 4
    dz_c = torch.full((nz, nc), 800.0, device=dev)
    z_c = ((torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * 800.0).view(nz, 1).expand(nz, nc).contiguous()
    area = torch.full((nc,), 1.0e10, device=dev)
    temp = torch.clamp(300.0 - 6.5e-3 * z_c, min=210.0)
    pres = 101325.0 * torch.pow(temp / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho = pres / (287.04 * temp)
    ex = torch.pow(pres / 100000.0, 287.04 / 1004.64)
    thm = temp / ex
    qv = 8.0e-3 * torch.exp(-z_c / 3000.0)
    qc = torch.full((nz, nc), 1.0e-4, device=dev)
    qi = torch.full((nz, nc), 1.0e-4, device=dev)
    qp = torch.full((nz, nc), 2.0e-4, device=dev)
    rain = torch.full((nc, ny, nx), 1.0e-4, device=dev)
    snow = torch.zeros_like(rain)
    buoy = torch.full((nc,), 0.03, device=dev)
    t_idx = torch.arange(0, n_t, device=dev, dtype=torch.int64)
    s_idx = torch.arange(n_t, nc, device=dev, dtype=torch.int64)

    st = init_lightning_self_distill_state(device=dev)
    st.grad_updates = 60
    st.steps_seen = 60
    st.slot_dwell_age = torch.full((n_t,), 5, device=dev, dtype=torch.int32)
    with torch.no_grad():
        st.net.fc_out.bias[0] = 2.0

    crm_t = CRMState(
        rho_d=rho[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        theta_m=thm[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        q_n=(qv + qc + qi)[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        q_p=qp[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        q_r=qp[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        q_s=torch.zeros((nz, n_t, ny, nx), device=dev),
        q_g=torch.zeros((nz, n_t, ny, nx), device=dev),
        q_v=qv[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        q_c=qc[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        q_i=qi[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny, nx).contiguous(),
        qke=torch.full((nz, n_t, ny, nx), 0.1, device=dev),
        u=torch.zeros((nz, n_t, ny, nx), device=dev),
        v=torch.zeros((nz, n_t, ny, nx), device=dev),
        w=torch.zeros((nz + 1, n_t, ny, nx), device=dev),
        dx=2000.0,
        dy=2000.0,
    )
    # Only the targeted non-base slots [2, 3] flash
    fl = torch.tensor([0.0, 0.0, 5.0e-12, 8.0e-12], device=dev, dtype=torch.float32)
    z_t = torch.zeros((n_t,), device=dev, dtype=torch.float32)
    fake_diag = type("_FakeDiag", (), {
        "flash_tot_cell": fl,
        "flash_cg_cell": 0.3 * fl,
        "flash_tot_sub": fl.view(n_t, 1, 1).expand(n_t, ny, nx),
        "flash_cg_sub": (0.3 * fl).view(n_t, 1, 1).expand(n_t, ny, nx),
        "f_cg_sub": torch.full((n_t, ny, nx), 0.3, device=dev, dtype=torch.float32),
        "cold_cloud_km_sub": torch.full((n_t, ny, nx), 5.0, device=dev, dtype=torch.float32),
        "n_dep_lnox_cell": z_t,
        "n_dep_lnox_sub": torch.zeros((n_t, ny, nx), device=dev, dtype=torch.float32),
    })()

    step_ossp_distilled_lightning(
        lightning_scheme="explicit_bulk", explicit_state=None, distill_state=st,
        teacher_crm=crm_t, t_idx=t_idx, s_idx=s_idx,
        rho_host=rho, theta_m_host=thm, q_v_host=qv, q_c_host=qc, q_i_host=qi, q_p_host=qp,
        z_c_host=z_c, dz_c_host=dz_c, area_cell=area, rain_3d=rain, snow_3d=snow, buoy_sfc=buoy,
        dt=600.0, ny_out=ny, nx_out=nx, dx_crm=2000.0, has_pool=True, teacher_only=True,
        precomputed_teacher_out=(fake_diag, None), n_base_cohort=2,
    )
    ring_cap = st.all_x.shape[0] // 2
    n_ring_in = int(st.all_ring_size)
    n_res_in = int(st.all_res_size)
    # Shuffled ring holds 3 slots; permanent reservoir strictly admits only valid (base-cohort) rows
    assert n_ring_in == 3
    assert st.all_valid[:n_ring_in].sum().item() + st.all_valid[ring_cap : ring_cap + n_res_in].sum().item() == pytest.approx(2.0)
    if n_res_in > 0:
        assert bool((st.all_valid[ring_cap : ring_cap + n_res_in] > 0.5).all().item())
        assert st.all_fl[ring_cap : ring_cap + n_res_in].sum().item() == pytest.approx(0.0)
    assert st.act_valid[: st.act_x.shape[0] // 2].sum().item() == pytest.approx(0.0)
    assert st.act_valid[st.act_x.shape[0] // 2 :].sum().item() == pytest.approx(0.0)

    # (c) Decoupled student_only step executes cleanly with zero NaNs
    diag_s, _ = step_ossp_distilled_lightning(
        lightning_scheme="explicit_bulk", explicit_state=None, distill_state=st,
        teacher_crm=None, t_idx=t_idx, s_idx=s_idx,
        rho_host=rho, theta_m_host=thm, q_v_host=qv, q_c_host=qc, q_i_host=qi, q_p_host=qp,
        z_c_host=z_c, dz_c_host=dz_c, area_cell=area, rain_3d=rain, snow_3d=snow, buoy_sfc=buoy,
        dt=600.0, ny_out=ny, nx_out=nx, dx_crm=2000.0, has_pool=True, student_only=True,
    )
    assert torch.isfinite(diag_s.flash_tot_cell).all()
    assert not hasattr(st, "ema_tea_fl_gpu")
    assert not hasattr(st, "ema_stu_fl_gpu")


def test_ossp_lightning_dual_zone_replay_ema_and_ood_lr() -> None:
    """Verify dual-zone ring+reservoir buffers, restart min_replay guard, EMA net, and adaptive OOD LR."""
    from aoba.lightning_explicit import (
        _push_all_lightning_dual,
        _ring_push_masked_active,
        _sample_active_lightning_indices,
        _sample_all_lightning_indices,
        init_lightning_self_distill_state,
    )

    dev = torch.device("cpu")
    st = init_lightning_self_distill_state(device=dev, cap_all=64, cap_act=32)
    assert st.ema_net is not None
    assert not hasattr(st, "ema_teacher_flash_mean")

    # Push 160 all-sky samples (20 steps x 8 -> 6/ring + 2/res -> res_seen=40 > 32) to exercise replacement
    for step in range(20):
        x = torch.full((8, 15), float(step), device=dev)
        h = torch.zeros(8, device=dev)
        c = torch.full((8,), 0.4, device=dev)
        v = torch.ones(8, device=dev)
        f = torch.full((8,), 1.0, device=dev)
        g = torch.ones(8, device=dev)
        _push_all_lightning_dual(st, x, h, c, v, f, g)
    assert st.all_ring_size == 32
    assert st.all_res_size == 32
    assert st.all_size == 64
    assert st.all_res_seen == 40
    idx_a = _sample_all_lightning_indices(st, 40, dev)
    assert (idx_a < 32).sum().item() == 20
    assert (idx_a >= 32).sum().item() == 20

    # Active storm dual-zone ring + reservoir (zero CPU-GPU sync)
    for step in range(10):
        tx = torch.full((6, 15), float(step), device=dev)
        ty = torch.full((6,), 2.0, device=dev)
        tf = torch.full((6,), 0.3, device=dev)
        tv = torch.tensor([1, 1, 1, 1, 0, 0], device=dev, dtype=torch.float32)
        tc = torch.full((6,), 0.5, device=dev)
        tg = torch.ones(6, device=dev)
        _ring_push_masked_active(st, tx, ty, tf, tv, tc, tg)
    assert int(st.act_size_gpu.item()) == 16
    assert int(st.act_res_size_gpu.item()) == 16
    assert int(st.act_seen_gpu.item()) == 40
    idx_p, wp_p = _sample_active_lightning_indices(st, 20, dev)
    assert idx_p.shape == (20,) and wp_p.shape == (20,)
    assert (idx_p < 16).sum().item() == 10
    assert (idx_p >= 16).sum().item() == 10
    assert float(wp_p.min().item()) == 1.0


def test_v36_async_teacher_presliced_rain_feature_parity() -> None:
    """Verify Lightning v36 accepts pre-sliced post-Student-CRM teacher features with non-zero rain & riming."""
    from aoba import constants as C
    from aoba.lightning import LightningDiagnostics
    from aoba.lightning_explicit import (
        LIGHTNING_DISTILL_VERSION,
        init_lightning_self_distill_state,
        step_ossp_distilled_lightning,
    )

    assert LIGHTNING_DISTILL_VERSION >= 36
    dev = torch.device("cpu")
    nz, nc, n_t = 12, 16, 4
    t_idx = torch.tensor([2, 5, 9, 13], device=dev, dtype=torch.int64)
    s_idx = torch.tensor([i for i in range(nc) if i not in {2, 5, 9, 13}], device=dev, dtype=torch.int64)
    st = init_lightning_self_distill_state(device=dev, cap_all=64, cap_act=32)
    st.slot_dwell_age = torch.full((n_t,), 4, device=dev, dtype=torch.int32)

    dz_val = 1500.0
    z_c = (torch.arange(nz, device=dev, dtype=torch.float32) + 0.5).view(nz, 1).expand(nz, n_t).contiguous() * dz_val
    dz_c = torch.full((nz, n_t), dz_val, device=dev)
    t_prof = torch.clamp(298.0 - 6.5e-3 * z_c, min=200.0)
    p_prof = C.P_REF * torch.pow(t_prof / 298.0, C.GRAVITY / (C.R_D * 6.5e-3))
    ex_prof = torch.pow(p_prof / C.P_REF, C.KAPPA_D)
    rho_t = p_prof / (C.R_D * t_prof)
    thm_t = t_prof / ex_prof
    qv_t = torch.full((nz, n_t), 4.0e-3, device=dev)
    qc_t = torch.full((nz, n_t), 5.0e-4, device=dev)
    qi_t = torch.full((nz, n_t), 4.0e-4, device=dev)
    qp_t = torch.full((nz, n_t), 6.0e-4, device=dev)
    rain_t = torch.full((n_t, 2, 2), 2.5e-4, device=dev)  # ~21.6 mm/day
    snow_t = torch.zeros_like(rain_t)
    buoy_t = torch.full((n_t,), 0.02, device=dev)
    ccn_t = torch.full((n_t,), 1.0e8, device=dev)
    area_cell = torch.full((nc,), 1.0e10, device=dev)

    fl_sub = torch.full((n_t, 2, 2), 5.0e-11, device=dev)
    pre_diag = LightningDiagnostics(
        flash_tot_sub=fl_sub,
        flash_cg_sub=0.2 * fl_sub,
        f_cg_sub=torch.full_like(fl_sub, 0.2),
        cold_cloud_km_sub=torch.full_like(fl_sub, 8.0),
        flash_tot_cell=fl_sub.mean(dim=(-2, -1)),
        flash_cg_cell=(0.2 * fl_sub).mean(dim=(-2, -1)),
        n_dep_lnox_sub=torch.zeros_like(fl_sub),
        n_dep_lnox_cell=torch.zeros((n_t,), device=dev),
    )

    class _DummyPoolCRM:
        rho_d = torch.ones((nz, n_t, 2, 2), device=dev)

    step_ossp_distilled_lightning(
        lightning_scheme="explicit_bulk",
        explicit_state=None,
        distill_state=st,
        teacher_crm=_DummyPoolCRM(),
        t_idx=t_idx,
        s_idx=s_idx,
        rho_host=rho_t,
        theta_m_host=thm_t,
        q_v_host=qv_t,
        q_c_host=qc_t,
        q_i_host=qi_t,
        q_p_host=qp_t,
        z_c_host=z_c,
        dz_c_host=dz_c,
        area_cell=area_cell,
        rain_3d=rain_t,
        snow_3d=snow_t,
        buoy_sfc=buoy_t,
        ny_out=2,
        nx_out=2,
        dx_crm=1250.0,
        dt=720.0,
        has_pool=True,
        k_top_trop=nz,
        ccn_cell=ccn_t,
        teacher_only=True,
        precomputed_teacher_out=(pre_diag, None),
    )
    assert st.all_ring_size >= 3
    n_r = st.all_ring_size
    assert float(st.all_x[:n_r, 0].mean().item()) > 2.5, "Async pre-sliced rain feature missing"
    assert float(st.all_x[:n_r, 13].mean().item()) > 2.5, "Async pre-sliced riming feature missing"
    assert abs(st.teacher_frac_last - float(n_t) / float(nc)) < 1.0e-7, (
        f"Expected teacher_frac_last={float(n_t)/float(nc):.4f}, got {st.teacher_frac_last:.4f}"
    )


def test_explicit_lightning_no_q_clamp_saturation_and_lo_contrast(dev: torch.device) -> None:
    """Verify multi-flash M_cyc scaling eliminates Q_CLAMP saturation and preserves L/O droplet contrast."""
    nz, nc, ny, nx = 32, 2, 8, 8
    dx = 1250.0
    dz_val = 500.0
    dz_c = torch.full((nz, nc), dz_val, device=dev)
    z_c = ((torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * dz_val).view(nz, 1).expand(nz, nc).contiguous()
    area_cell = torch.full((nc,), 1.0e10, device=dev)

    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    exner_1d = torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    thm_1d = temp_1d / exner_1d

    rho_d = rho_1d.view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    theta_m = thm_1d.view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
    q_v = torch.zeros_like(rho_d)
    z_km = z_c[:, 0] * 1.0e-3
    core = torch.zeros((1, 1, ny, nx), device=dev)
    core[0, 0, 3:5, 3:5] = 1.0
    q_c = (1.5e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2).view(nz, 1, 1, 1) * core).expand(nz, nc, ny, nx).contiguous()
    q_g = (3.5e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2).view(nz, 1, 1, 1) * core).expand(nz, nc, ny, nx).contiguous()
    q_s = (1.5e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2).view(nz, 1, 1, 1) * core).expand(nz, nc, ny, nx).contiguous()
    q_i = (0.8e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2).view(nz, 1, 1, 1) * core).expand(nz, nc, ny, nx).contiguous()
    q_r = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2).view(nz, 1, 1, 1) * core).expand(nz, nc, ny, nx).contiguous()
    q_p = q_r + q_s + q_g
    z_w_km = torch.arange(nz + 1, device=dev, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_stag = (10.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * core).expand(nz + 1, nc, ny, nx).contiguous()

    # Cell 0: clean tropical ocean (80 cm^-3); Cell 1: continental polluted (260 cm^-3)
    n_c_prog = torch.empty((nz, nc, ny, nx), device=dev)
    n_c_prog[:, 0] = 80.0e6 / 1.225
    n_c_prog[:, 1] = 260.0e6 / 1.225

    st = init_explicit_lightning_state(nz, nc, ny, nx, device=dev)
    fl_ocn = 0.0
    fl_lnd = 0.0
    for _ in range(6):
        diag = step_explicit_bulk_lightning_and_lnox(
            st, rho_d, theta_m, q_v, q_c, q_i, q_p, w_stag, z_c, dz_c, area_cell,
            dx=dx, dy=dx, dt=720.0, q_r_prog=q_r, q_s_prog=q_s, q_g_prog=q_g, n_c_prog=n_c_prog,
        )
        fl_ocn += float(diag.flash_tot_cell[0].item())
        fl_lnd += float(diag.flash_tot_cell[1].item())

    assert torch.isfinite(st.q_chg).all()
    assert float(st.q_chg.abs().max().item()) < 1.0e-6  # Far below 1e-3 overflow safety valve
    assert fl_ocn > 0.0 and fl_lnd > 0.0
    ratio = fl_lnd / fl_ocn
    assert ratio > 5.0, f"Expected unsaturated L/O flash ratio > 5x from f_drop, got {ratio:.2f}x"


def test_lightning_hurdle_unbiased_active_mask_and_detached_prob() -> None:
    """Verify non-base-cohort storms stay out of `act_x`, `loss_pois` leaves `p_strike` alone, and OOD rate is capped."""
    import math
    from aoba.crm import CRMState
    from aoba.lightning_explicit import (
        LIGHTNING_FLASH_LOG_SCALE,
        _lt_loss_and_step,
        _ring_push_masked_active,
        init_lightning_self_distill_state,
        step_ossp_distilled_lightning,
    )

    dev = torch.device("cpu")
    ld = init_lightning_self_distill_state(device=dev, cap_all=256, cap_act=64)

    # 1. Extreme OOD feature input must obey the tightened overflow safety valve (max log_rate = 10.5)
    x_ood = torch.full((4, 15), 100.0, device=dev)
    with torch.no_grad():
        ld.net.fc_out.bias.copy_(torch.tensor([50.0, 50.0, 0.0, 0.0]))
        fl_ood, _, _ = ld.net.predict_flash_components(x_ood, phys_gate=torch.ones(4, device=dev))
    assert float(fl_ood.max().item()) <= LIGHTNING_FLASH_LOG_SCALE * math.expm1(10.5) * (1.0 + 1e-5)

    # 2. Detached p_strike in loss_pois: when BCE gradient is zeroed via matching label? Verify directly:
    #    setting `pred_a[:, 0]` gradient via loss_pois only -> compare grad w.r.t. fc_out.bias[0] with ha=0 vs ha=1
    ld2 = init_lightning_self_distill_state(device=dev, cap_all=256, cap_act=64)
    ld2.net.fc_out.bias.data.copy_(torch.tensor([0.0, 2.0, 0.0, 0.0]))
    xa = torch.ones((8, 15), device=dev)
    ha = torch.zeros((8,), device=dev)
    ca = torch.zeros((8,), device=dev)
    wa = torch.ones((8,), device=dev)
    fa = torch.full((8,), 1000.0, device=dev)  # huge target so coupled loss_pois would push logit_p strongly positive!
    ga = torch.ones((8,), device=dev)
    _lt_loss_and_step(ld2, [xa, ha, ca, wa, fa, ga])
    # With detached p_raw_a in loss_pois, logit_p bias must move NEGATIVE (following pure BCE ha=0), never positive!
    assert float(ld2.net.fc_out.bias[0].item()) < 0.0, f"p_strike collided with loss_pois: {ld2.net.fc_out.bias[0].item()}"

    # 3. _ring_push_masked_active counter must count accepted reservoir items (not unaccepted n_add)
    ld3 = init_lightning_self_distill_state(device=dev, cap_all=256, cap_act=32)
    ld3.act_seen_gpu.fill_(1000)  # forces p_acc ~ 16/1016 << 1
    top_x = torch.randn((16, 15), device=dev)
    top_y = torch.ones((16,), device=dev)
    top_fcg = torch.full((16,), 0.5, device=dev)
    top_valid = torch.ones((16,), device=dev)
    top_ccd = torch.full((16,), 0.5, device=dev)
    torch.manual_seed(7)
    _ring_push_masked_active(ld3, top_x, top_y, top_fcg, top_valid, top_ccd)
    # With p_acc ~ 0.02 and 16 items, exact accepted count must be << 16 (not blindly incremented by n_add=16)
    assert int(ld3.act_res_size_gpu.item()) < 16

    # 4. Non-base-cohort storms (strat_mask == 0) must not enter act_x when base cohort has valid entries
    nz, nc, ny_full, nx_full, n_t = 24, 8, 1, 8, 4
    dx, dz_val = 2000.0, 600.0
    dz_c = torch.full((nz, nc), dz_val, device=dev)
    z_c = ((torch.arange(nz, device=dev, dtype=torch.float32) + 0.5) * dz_val).view(nz, 1).expand(nz, nc).contiguous()
    area_cell = torch.full((nc,), 1.0e10, device=dev)
    temp_1d = torch.clamp(300.0 - 6.5e-3 * z_c[:, 0], min=200.0)
    pres_1d = 101325.0 * torch.pow(temp_1d / 300.0, 9.81 / (287.04 * 6.5e-3))
    rho_1d = pres_1d / (287.04 * temp_1d)
    thm_1d = temp_1d / torch.pow(pres_1d / 100000.0, 287.04 / 1004.64)
    z_km = z_c[:, 0] * 1.0e-3
    rho_h = rho_1d.view(nz, 1).expand(nz, nc).contiguous()
    thm_h = thm_1d.view(nz, 1).expand(nz, nc).contiguous()
    qv_h = (8.0e-3 * torch.exp(-z_km / 3.0)).view(nz, 1).expand(nz, nc).contiguous()
    qc_h = (2.0e-3 * torch.exp(-((z_km - 6.5) / 1.8) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qi_h = (1.0e-3 * torch.exp(-((z_km - 9.5) / 2.2) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qg_h = (4.5e-3 * torch.exp(-((z_km - 7.5) / 2.5) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qs_h = (2.0e-3 * torch.exp(-((z_km - 8.5) / 2.2) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    qr_h = (2.0e-3 * torch.exp(-((z_km - 2.5) / 1.5) ** 2)).view(nz, 1).expand(nz, nc).contiguous()
    t_idx = torch.arange(n_t, device=dev, dtype=torch.int64)
    s_idx = torch.arange(n_t, nc, device=dev, dtype=torch.int64)
    core_x = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], device=dev).view(1, 1, 1, nx_full)
    z_w_km = torch.arange(nz + 1, device=dev, dtype=torch.float32) * (dz_val * 1.0e-3)
    w_t = 12.0 * torch.exp(-((z_w_km - 7.0) / 3.0) ** 2).view(nz + 1, 1, 1, 1) * core_x
    teacher_crm = CRMState(
        rho_d=rho_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        u=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        v=torch.zeros((nz, n_t, ny_full, nx_full), device=dev),
        w=w_t.expand(nz + 1, n_t, ny_full, nx_full).contiguous(),
        theta_m=thm_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_n=(qv_h[:, t_idx].view(nz, n_t, 1, 1) + qc_h[:, t_idx].view(nz, n_t, 1, 1) + qi_h[:, t_idx].view(nz, n_t, 1, 1)).contiguous(),
        q_p=(qr_h[:, t_idx] + qs_h[:, t_idx] + qg_h[:, t_idx]).view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_v=qv_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_c=qc_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_i=qi_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        qke=torch.full((nz, n_t, ny_full, nx_full), 0.1, device=dev),
        dx=dx, dy=dx,
        q_r=qr_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_s=qs_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
        q_g=qg_h[:, t_idx].view(nz, n_t, 1, 1).expand(nz, n_t, ny_full, nx_full).contiguous(),
    )
    ld4 = init_lightning_self_distill_state(device=dev, cap_all=256, cap_act=64)
    # Mark slots 0..1 as base cohort (quiet) and slots 2..3 as storm-chasing (strat_mask=0)
    rain_h = torch.zeros((nc, 1, 4), device=dev)
    snow_h = torch.zeros((nc, 1, 4), device=dev)
    rain_t = torch.full((n_t, 1, 4), 4.0e-4, device=dev)
    snow_t = torch.zeros_like(rain_t)
    # Quiet slots 0..1 get zero charge/ice by zeroing their q_g, while slots 2..3 have full storm
    teacher_crm.q_g[:, :2] = 0.0
    teacher_crm.q_p[:, :2] = teacher_crm.q_r[:, :2] + teacher_crm.q_s[:, :2]
    strat_mask = torch.tensor([1.0, 1.0, 0.0, 0.0], device=dev)
    ex_st = None
    for _ in range(4):
        _, ex_st = step_ossp_distilled_lightning(
            lightning_scheme="explicit_bulk",
            explicit_state=ex_st,
            distill_state=ld4,
            teacher_crm=teacher_crm,
            t_idx=t_idx, s_idx=s_idx,
            rho_host=rho_h, theta_m_host=thm_h, q_v_host=qv_h,
            q_c_host=qc_h, q_i_host=qi_h, q_p_host=(qr_h + qs_h + qg_h),
            z_c_host=z_c, dz_c_host=dz_c, area_cell=area_cell,
            rain_3d=rain_h, snow_3d=snow_h, buoy_sfc=torch.full((nc,), 1.0e-3, device=dev),
            ny_out=1, nx_out=4, dx_crm=dx, dt=120.0, has_pool=True,
            rain_t_3d=rain_t, snow_t_3d=snow_t, strat_mask=strat_mask,
        )
    assert int(ld4.act_size_gpu.item()) == 0, f"Non-base-cohort storms leaked into act_x: {ld4.act_size_gpu.item()}"


def test_ossp_physics_sig_flushes_replay_while_preserving_weights(tmp_path: Path) -> None:
    """Changing physics_sig flushes stale OSSP replay while keeping weights; forcing_sig alone retains reservoirs."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_aoba import _load_restart_into_model, _save_restart_atomic  # noqa: E402
    from aoba import constants as C
    from aoba import lightning_explicit as _lgte
    from aoba import microphysics_6class as _mp6
    from aoba.coupled_model import AOBAConfig, init_aoba_model

    base_kw = dict(
        glevel=1, nz=16, z_top=24000.0, z_sponge_base=17500.0,
        crm_nx=4, crm_ny=1, crm_dx=4000.0, crm_sfc_tiles=0,
        ocean_glevel=0, ocean_nz=8, rad_scheme="ckd",
        enable_superparam=True, enable_crm_self_distill=True, enable_rad_self_distill=True,
        enable_lightning=True, lightning_scheme="explicit_bulk",
        use_earth2014=False, dt_host=600.0, n_crm_dyn_substeps=10,
    )
    m0 = init_aoba_model(AOBAConfig(**base_kw), device="cpu")
    if m0.lightning_distill is None:
        m0.lightning_distill = _lgte.init_lightning_self_distill_state(device="cpu")
    assert m0.crm_distill is not None and m0.rad_distill is not None and m0.lightning_distill is not None
    # Seed recognizable non-zero weights and non-empty replay counts
    with torch.no_grad():
        for p in m0.crm_distill.net.parameters():
            p.add_(0.01)
        for p in m0.rad_distill.net.parameters():
            p.add_(0.02)
        m0.lightning_distill.net.fc_out.bias.copy_(torch.tensor([-2.0, 1.5, -0.5, 0.2]))
    m0.crm_distill.replay.ring_size = 16
    m0.crm_distill.replay.res_size = 8
    m0.rad_distill.replay.ring_size = 16
    m0.rad_distill.replay.res_size = 8
    m0.lightning_distill.all_size = 24
    m0.lightning_distill.all_ring_size = 16
    m0.lightning_distill.all_res_size = 8
    m0.lightning_distill.act_size_gpu.fill_(10)
    m0.lightning_distill.act_res_size_gpu.fill_(4)
    m0.lightning_distill.ema_val_corr = 0.85

    ckpt_p = tmp_path / "restart_sig.pt"
    _save_restart_atomic(m0, ckpt_p)

    # 1. Forcing-only shift (co2_ppmv x4, identical physics) retains long-term reservoirs
    m_forc = init_aoba_model(AOBAConfig(co2_ppmv=1137.2, **base_kw), device="cpu")
    _load_restart_into_model(m_forc, ckpt_p, torch.device("cpu"))
    assert m_forc.crm_distill.replay.res_size == 8
    assert m_forc.rad_distill.replay.res_size == 8
    assert m_forc.rad_distill.replay.ring_size == 0
    assert m_forc.lightning_distill.all_size == 24
    assert int(m_forc.lightning_distill.act_size_gpu.item()) == 10
    assert m_forc.lightning_distill.ema_val_corr <= 0.35

    # 2. Physics-parameter shift flushes stale replay buffers while preserving warm weights
    old_kk, old_snow, old_qf = _mp6.KK00_6C_SCALE_EXP, C.RAD_SNOW_OPT_FRAC, _lgte.Q_CHARGE_PER_FLASH_C
    try:
        _mp6.KK00_6C_SCALE_EXP = old_kk + 0.05
        C.RAD_SNOW_OPT_FRAC = old_snow + 0.05
        _lgte.Q_CHARGE_PER_FLASH_C = old_qf + 0.2
        m_phys = init_aoba_model(AOBAConfig(**base_kw), device="cpu")
        _load_restart_into_model(m_phys, ckpt_p, torch.device("cpu"))
        assert m_phys.crm_distill.replay.ring_size == 0 and m_phys.crm_distill.replay.res_size == 0
        assert m_phys.rad_distill.replay.ring_size == 0 and m_phys.rad_distill.replay.res_size == 0
        assert m_phys.lightning_distill.all_size == 0 and int(m_phys.lightning_distill.act_size_gpu.item()) == 0
        assert m_phys.crm_distill.ema_val_rmse_thm >= 0.55
        assert m_phys.rad_distill.ema_val_rmse_olr >= 15.0
        assert m_phys.lightning_distill.ema_val_corr == 0.0
        assert torch.allclose(m_phys.lightning_distill.net.fc_out.bias, torch.tensor([-2.0, 1.5, -0.5, 0.2]))
    finally:
        _mp6.KK00_6C_SCALE_EXP = old_kk
        C.RAD_SNOW_OPT_FRAC = old_snow
        _lgte.Q_CHARGE_PER_FLASH_C = old_qf


def main() -> None:
    print("Running SCALE-LT Explicit Bulk Lightning verification tests...")
    for dev in _devices():
        test_poisson_exact_3d_eigenmode(dev)
        test_takahashi_polarity_reversal(dev)
        test_thunderstorm_dipole_and_breakdown(dev)
        test_coupled_explicit_bulk_integration(dev)
        test_ossp_distilled_explicit_lightning(dev)
        test_ossp_lightning_host_moment_matching(dev)
        test_ossp_lightning_telemetry_warmup_transition(dev)
        test_active_storm_ring_retains_storms_across_dry_steps(dev)
    test_lightning_hurdle_unbiased_active_mask_and_detached_prob()
    test_ossp_lightning_conservation_guard_and_zero_closure_params()
    test_cpu_vs_gpu_parity()
    print("ALL EXPLICIT BULK LIGHTNING TESTS PASSED!")


if __name__ == "__main__":
    main()
