"""Phase 1 Milestone 3 Tests: Zalesak 3D FCT, 3D Nonhydrostatic RK3-HEVI CRM, & Coupled RCE."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba.crm import (
    _get_crm_lid_vgrid,
    _resolve_crm_adv_dt_cap,
    _step_crm_physics_and_dynamics_impl,
    build_discrete_hydrostatic_rcemip_crm,
    fct_advect_3d,
    step_coupled_crm_rce,
    step_crm_rk3_hevi,
)
import aoba.crm as _crm_mod
from aoba.surface import SURF_LAND, SURF_OCEAN, init_surface_state
from aoba.vertical_grid import build_vertical_grid


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def test_zalesak_fct_3d_positivity_and_conservation(device: str) -> None:
    """Verify exact mass conservation, strict non-negativity, and shape preservation of 3D FCT."""
    nz, ncol, ny, nx = 16, 2, 8, 8
    dx = dy = 4000.0
    dz_c = torch.linspace(80.0, 600.0, nz, device=device)
    dt = 10.0

    rho0 = torch.exp(-torch.linspace(0.0, 1.5, nz, device=device)).view(nz, 1, 1, 1).expand(nz, ncol, ny, nx).clone()
    # Non-uniform horizontal + vertical mass fluxes satisfying CFL < 0.4
    fx = 3.5 * torch.sin(torch.linspace(0.0, 6.28, nx, device=device)).view(1, 1, 1, nx).expand_as(rho0)
    fy = -2.5 * torch.cos(torch.linspace(0.0, 6.28, ny, device=device)).view(1, 1, ny, 1).expand_as(rho0)
    fz = torch.zeros((nz + 1, ncol, ny, nx), device=device)
    fz[1:-1] = 0.25 * torch.sin(torch.linspace(0.2, 2.9, nz - 1, device=device)).view(nz - 1, 1, 1, 1)

    div_f = (
        (fx - torch.roll(fx, 1, -1)) / dx
        + (fy - torch.roll(fy, 1, -2)) / dy
        + (fz[1:] - fz[:-1]) / dz_c.view(nz, 1, 1, 1)
    )
    rho1 = rho0 - dt * div_f
    assert (rho1 > 0.1).all()

    # Sharp discontinuous square cloud-water cube surrounded by strict zeros
    q = torch.zeros_like(rho0)
    q[3:8, :, 2:5, 2:5] = 4.0e-3
    m0 = (rho0 * q * dz_c.view(nz, 1, 1, 1)).sum(dim=(0, 2, 3))

    q_next = fct_advect_3d(q, rho0, rho1, fx, fy, fz, dx, dy, dz_c, dt)
    m1 = (rho1 * q_next * dz_c.view(nz, 1, 1, 1)).sum(dim=(0, 2, 3))

    assert (q_next >= 0.0).all()
    assert float(q_next.max().item()) <= 4.0e-3 + 1.0e-7
    assert torch.allclose(m1, m0, rtol=2.0e-5, atol=1.0e-7)


def test_crm_hydrostatic_rest_and_warm_bubble(device: str) -> None:
    """Verify resting hydrostatic balance, dry-mass conservation, and rising warm thermal bubble."""
    vgrid = build_vertical_grid(device=device, dtype=torch.float32)
    dz = vgrid.dzeta_c.view(vgrid.nz, 1, 1, 1)

    # 1. Resting hydrostatic atmosphere (zero perturbation)
    crm_rest = build_discrete_hydrostatic_rcemip_crm(vgrid, n_col=1, pert_amplitude_k=0.0)
    mass_0 = (crm_rest.rho_d * dz).sum()
    for _ in range(15):
        step_crm_rk3_hevi(crm_rest, vgrid, dt_dyn=10.0)
    mass_1 = (crm_rest.rho_d * dz).sum()

    assert torch.allclose(mass_1, mass_0, rtol=2.0e-5)
    # Spurious resting vertical velocity in float32 must remain tiny (< 0.02 m s^-1)
    assert float(crm_rest.w.abs().max().item()) < 0.02

    # 2. Warm buoyant bubble (+2.5 K centered near z ~ 1.5 km, iy = 4, ix = 4)
    crm_bub = build_discrete_hydrostatic_rcemip_crm(vgrid, n_col=1, pert_amplitude_k=0.0)
    y_idx = torch.arange(8, device=device, dtype=torch.float32).view(1, 1, 8, 1)
    x_idx = torch.arange(8, device=device, dtype=torch.float32).view(1, 1, 1, 8)
    z_col = vgrid.zeta_c.view(vgrid.nz, 1, 1, 1)
    r2 = ((x_idx - 3.5) / 1.8) ** 2 + ((y_idx - 3.5) / 1.8) ** 2 + ((z_col - 1500.0) / 900.0) ** 2
    bubble = 2.5 * torch.exp(-r2)
    crm_bub.theta_m = crm_bub.theta_m + bubble

    mass_b0 = (crm_bub.rho_d * dz).sum()
    Thm_b0 = (crm_bub.rho_d * crm_bub.theta_m * dz).sum()
    for _ in range(25):
        step_crm_rk3_hevi(crm_bub, vgrid, dt_dyn=8.0)
    mass_b1 = (crm_bub.rho_d * dz).sum()
    Thm_b1 = (crm_bub.rho_d * crm_bub.theta_m * dz).sum()

    assert torch.allclose(mass_b1, mass_b0, rtol=2.0e-5)
    assert torch.allclose(Thm_b1, Thm_b0, rtol=5.0e-5)
    # Bubble core must develop strong positive updraft > 0.5 m s^-1 while domain-mean w ~ 0
    assert float(crm_bub.w[:, 0, 3:5, 3:5].max().item()) > 0.5
    assert abs(float(crm_bub.w.mean().item())) < 0.02


def test_coupled_rce_ocean_and_vegetated_land(device: str) -> None:
    """Verify full coupled 3D CRM + Radiation + Surface + Two-Leaf Biosphere RCE integration."""
    vgrid = build_vertical_grid(device=device, dtype=torch.float32)
    crm = build_discrete_hydrostatic_rcemip_crm(vgrid, n_col=2, pert_amplitude_k=0.10)
    stypes = torch.tensor([SURF_OCEAN, SURF_LAND], device=device)
    sfc = init_surface_state(stypes, t_init=300.0)
    sfc.bio.lai[1] = 3.5
    sfc.bio.h_canopy[1] = 18.0

    mu0 = torch.full((2,), 0.7426, device=device)  # RCEMIP solar zenith cosine
    rad_cache: dict[str, torch.Tensor] = {}

    for step in range(12):
        diag = step_coupled_crm_rce(
            crm=crm,
            sfc=sfc,
            vgrid=vgrid,
            dt_crm=20.0,
            step_idx=step,
            cos_zenith=mu0,
            co2_ppmv=400.0,
            n_dyn_substeps=2,
            rad_stride=4,
            cached_rad_cache=rad_cache,
        )

    assert not torch.isnan(crm.theta_m).any()
    assert not torch.isnan(crm.q_n).any()
    assert (crm.q_n >= 0.0).all()
    assert (crm.q_p >= 0.0).all()
    assert (diag.olr > 150.0).all() and (diag.olr < 380.0).all()
    assert (diag.asr > 150.0).all()
    # Vegetated land column (col 1) must actively assimilate carbon via Two-Leaf EEO biosphere!
    assert float(diag.gpp[1].item()) > 2.0
    assert float(diag.gpp[0].item()) == 0.0


def test_crm_trop_lid_substep_and_shear_conservation() -> None:
    """Verify SP-CRM lid <= 35 km snaps to n_sub=30 and conserves mass under 120 m/s wind shear."""
    import math

    for dev in _available_devices():
        vg_full = build_vertical_grid(nz=64, z_top=78000.0, dz_min=80.0, device=dev, dtype=torch.float32)
        vg_lid = _get_crm_lid_vgrid(vg_full, 46)
        assert float(_crm_mod._resolve_crm_adv_dt_cap(True, float(vg_lid.zeta_w[46].item()), 2000.0)) == 24.0
        assert float(_crm_mod._resolve_crm_adv_dt_cap(True, float(vg_full.zeta_w[64].item()), 2000.0)) < 16.0
        assert abs(float(_crm_mod._resolve_crm_adv_dt_cap(False, 28000.0, 1250.0)) - 45.0) < 1.0e-6
        assert float(_crm_mod._resolve_crm_adv_dt_cap(False, 90000.0, 1250.0)) < 16.0

        crm = build_discrete_hydrostatic_rcemip_crm(
            vg_lid, n_col=2, ny=1, nx=32, dx=2000.0, dy=2000.0, pert_amplitude_k=0.15
        )
        # Apply severe 120 m/s vertical shear (-40 to +80 m/s -> Galilean half-span 60 m/s) + clouds
        nz, n_col, ny, nx = crm.rho_d.shape
        z_frac = torch.linspace(0.0, 1.0, nz, device=dev, dtype=torch.float32).view(nz, 1, 1, 1)
        crm.u = (-40.0 + 120.0 * z_frac).expand(nz, n_col, ny, nx).clone()
        x_wave = torch.sin(torch.linspace(0.0, 2.0 * math.pi, nx, device=dev, dtype=torch.float32)).view(1, 1, 1, nx)
        crm.u = crm.u + 5.0 * x_wave
        crm.theta_m = crm.theta_m + 1.5 * torch.exp(-((vg_lid.zeta_c.view(nz, 1, 1, 1) - 3000.0) / 1500.0) ** 2) * x_wave
        crm.q_c[:, :, :, 12:20] = 5.0e-4
        crm.q_n = crm.q_v + crm.q_c + crm.q_i

        dz_4d = vg_lid.dzeta_c.view(nz, 1, 1, 1)
        dry0 = float((crm.rho_d * dz_4d).sum().item())
        wat0 = float((crm.rho_d * (crm.q_n + crm.q_p) * dz_4d).sum().item())

        zeros_2d = torch.zeros((nz, n_col), device=dev, dtype=torch.float32)

        # Count outer RK3 calls on step 0 to verify exact n_sub == 30
        call_cnt = [0]
        orig_rk3 = _crm_mod.step_crm_rk3_hevi

        def _counted_rk3(*args, **kwargs):
            call_cnt[0] += 1
            return orig_rk3(*args, **kwargs)

        _crm_mod.step_crm_rk3_hevi = _counted_rk3
        precip_cum = 0.0
        try:
            for s in range(3):
                sp = _step_crm_physics_and_dynamics_impl(
                    crm=crm,
                    vgrid=vg_lid,
                    dt_crm=720.0,
                    n_dyn_substeps=1,
                    dtheta_m_ls_dt=zeros_2d,
                    dq_n_ls_dt=zeros_2d,
                    sfc_fluxes=None,
                    rad_heating_k_s=zeros_2d,
                    microphysics_scheme="six_class_2m",
                )
                if s == 0:
                    assert call_cnt[0] == 30, f"Expected n_sub=30 for z_lid<=35km, got {call_cnt[0]}"
                precip_cum += float((sp.precip_rain + sp.precip_snow).sum().item()) * float(ny * nx) * 720.0
        finally:
            _crm_mod.step_crm_rk3_hevi = orig_rk3

        for t in (crm.rho_d, crm.theta_m, crm.q_n, crm.q_p, crm.u, crm.w):
            assert torch.isfinite(t).all()
        for q in (crm.q_n, crm.q_p, crm.q_v, crm.q_c, crm.q_i):
            assert float(q.min().item()) >= 0.0

        dry1 = float((crm.rho_d * dz_4d).sum().item())
        wat1 = float((crm.rho_d * (crm.q_n + crm.q_p) * dz_4d).sum().item()) + precip_cum
        assert abs(dry1 - dry0) / dry0 < 1.0e-4, f"Dry mass drift on {dev}: {abs(dry1 - dry0) / dry0}"
        assert abs(wat1 - wat0) / max(wat0, 1.0e-6) < 1.0e-4, f"Water drift on {dev}: {abs(wat1 - wat0) / wat0}"


def test_crm_3d_extreme_shear_n16_conservation() -> None:
    """Verify 3D Courant-guarded WS3 + Courant-blended theta_m + FCT substepping at n_sub=16."""
    import math

    for dev in _available_devices():
        vg_full = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=dev, dtype=torch.float32)
        vg_lid = _get_crm_lid_vgrid(vg_full, 44)

        # Part A: Full physics + 6-class 2M microphysics + FCT conservation under strong 3D jet shear
        crm = build_discrete_hydrostatic_rcemip_crm(
            vg_lid, n_col=1, ny=24, nx=24, dx=1250.0, dy=1250.0, pert_amplitude_k=0.25
        )
        nz, n_col, ny, nx = crm.rho_d.shape
        z_frac = torch.linspace(0.0, 1.0, nz, device=dev, dtype=torch.float32).view(nz, 1, 1, 1)
        x_ph = torch.linspace(0.0, 2.0 * math.pi, nx, device=dev, dtype=torch.float32).view(1, 1, 1, nx)
        y_ph = torch.linspace(0.0, 2.0 * math.pi, ny, device=dev, dtype=torch.float32).view(1, 1, ny, 1)
        crm.u = (-15.0 + 70.0 * z_frac) + 6.0 * torch.sin(x_ph) * torch.cos(y_ph)
        crm.v = (-15.0 + 40.0 * z_frac) + 6.0 * torch.cos(x_ph) * torch.sin(y_ph)
        crm.w[1:-1] = 4.0 * torch.sin(x_ph) * torch.sin(y_ph) * torch.sin(math.pi * z_frac[:-1])
        crm.q_c[:, :, 8:16, 8:16] = 6.0e-4
        crm.q_n = crm.q_v + crm.q_c + crm.q_i

        dz_4d = vg_lid.dzeta_c.view(nz, 1, 1, 1)
        dry0 = float((crm.rho_d * dz_4d).sum().item())
        wat0 = float((crm.rho_d * (crm.q_n + crm.q_p) * dz_4d).sum().item())
        zeros_2d = torch.zeros((nz, n_col), device=dev, dtype=torch.float32)

        call_cnt = [0]
        orig_rk3 = _crm_mod.step_crm_rk3_hevi

        def _counted_rk3(*args, **kwargs):
            call_cnt[0] += 1
            return orig_rk3(*args, **kwargs)

        _crm_mod.step_crm_rk3_hevi = _counted_rk3
        precip_cum = 0.0
        try:
            for _ in range(2):
                sp = _step_crm_physics_and_dynamics_impl(
                    crm=crm,
                    vgrid=vg_lid,
                    dt_crm=720.0,
                    n_dyn_substeps=16,
                    dtheta_m_ls_dt=zeros_2d,
                    dq_n_ls_dt=zeros_2d,
                    sfc_fluxes=None,
                    rad_heating_k_s=zeros_2d,
                    microphysics_scheme="six_class_2m",
                )
                precip_cum += float((sp.precip_rain + sp.precip_snow).sum().item()) * float(ny * nx) * 720.0
        finally:
            _crm_mod.step_crm_rk3_hevi = orig_rk3

        assert call_cnt[0] == 32, f"Expected n_sub=16 per 720s step (32 total), got {call_cnt[0]}"
        for t in (crm.rho_d, crm.theta_m, crm.q_n, crm.q_p, crm.u, crm.v, crm.w):
            assert torch.isfinite(t).all()
        for q in (crm.q_n, crm.q_p, crm.q_v, crm.q_c, crm.q_i):
            assert float(q.min().item()) >= 0.0
        dry1 = float((crm.rho_d * dz_4d).sum().item())
        wat1 = float((crm.rho_d * (crm.q_n + crm.q_p) * dz_4d).sum().item()) + precip_cum
        assert abs(dry1 - dry0) / dry0 < 1.0e-5, f"3D dry mass drift on {dev}: {abs(dry1 - dry0) / dry0}"
        assert abs(wat1 - wat0) / max(wat0, 1.0e-6) < 1.0e-4, f"3D water drift on {dev}: {abs(wat1 - wat0) / wat0}"

        # Part B: Extreme super-shear dynamical stress test on RK3-HEVI (C_L1 > 3.5 at dt_dyn = 45 s)
        crm_s = build_discrete_hydrostatic_rcemip_crm(
            vg_lid, n_col=1, ny=24, nx=24, dx=1250.0, dy=1250.0, pert_amplitude_k=0.25
        )
        crm_s.u = (-15.0 + 110.0 * z_frac) + 6.0 * torch.sin(x_ph) * torch.cos(y_ph)
        crm_s.v = (-20.0 + 105.0 * z_frac) + 6.0 * torch.cos(x_ph) * torch.sin(y_ph)
        crm_s.w[1:-1] = 8.0 * torch.sin(x_ph) * torch.sin(y_ph) * torch.sin(math.pi * z_frac[:-1])
        dry_s0 = float((crm_s.rho_d * dz_4d).sum().item())
        for _ in range(16):
            step_crm_rk3_hevi(crm_s, vg_lid, dt_dyn=45.0)
        for t in (crm_s.rho_d, crm_s.theta_m, crm_s.u, crm_s.v, crm_s.w):
            assert torch.isfinite(t).all()
        dry_s1 = float((crm_s.rho_d * dz_4d).sum().item())
        assert abs(dry_s1 - dry_s0) / dry_s0 < 1.0e-5, f"3D super-shear dry mass drift on {dev}: {abs(dry_s1 - dry_s0) / dry_s0}"


if __name__ == "__main__":
    for dev in _available_devices():
        print(f"Running Phase 1 Milestone 3 CRM/FCT/RCE tests on device={dev}...")
        test_zalesak_fct_3d_positivity_and_conservation(dev)
        test_crm_hydrostatic_rest_and_warm_bubble(dev)
        test_coupled_rce_ocean_and_vegetated_land(dev)
    test_crm_trop_lid_substep_and_shear_conservation()
    print("ALL PHASE 1 MILESTONE 3 CRM, FCT & COUPLED RCE TESTS PASSED!")
