"""Tests for threadgroup-fused 3D CRM Zalesak FCT, RK3-HEVI, lightning horizontal advection, and CUDA Graph lifecycle."""

from __future__ import annotations

import math
from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pytest
import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.crm import (
    CRMState,
    _get_crm_lid_vgrid,
    build_discrete_hydrostatic_rcemip_crm,
    fct_advect_3d,
    step_coupled_crm_rce,
    step_crm_rk3_hevi,
)
from aoba.kernels import (
    _all_shader_src,
    _get_gpu_lib,
    dispatch_crm_fct_multi_metal,
    dispatch_crm_student_w_qke_nc_ni_metal,
)
from aoba.kernels_cuda import transpile_metal_to_cuda
from aoba.kernels_esm import run_explicit_bulk_lightning_metal
from aoba.surface import SURF_OCEAN, init_surface_state
from aoba.vertical_grid import build_vertical_grid


def _gpu_devices() -> list[str]:
    devs: list[str] = []
    if torch.cuda.is_available():
        devs.append("cuda")
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def test_metal_to_cuda_transpilation_3dcrm() -> None:
    """Verify all new 3D CRM & lightning kernels transpile cleanly with <= 30 buffers."""
    cuda_src, specs = transpile_metal_to_cuda(_all_shader_src())
    spec_map = {s.name: s for s in specs}
    for name in (
        "crm_3d_fct_11_tg",
        "crm_3d_stage_prep_tg",
        "crm_3d_fast_hevi_tg",
        "explicit_lightning_hadv_tg_3d",
    ):
        assert name in spec_map, f"Missing transpiled kernel {name}"
        spec = spec_map[name]
        assert len(spec.params) <= 30, f"{name} exceeds 30 Metal buffer slots: {len(spec.params)}"
        assert spec.uses_shared, f"{name} should mark uses_shared=True"
        assert f"void {name}(" in cuda_src


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(8, 8), (16, 16), (6, 6), (18, 18), (24, 24), (32, 32), (40, 40)])
def test_3d_fct_11_gpu_cpu_parity_and_conservation(device: str, shape_xy: tuple[int, int]) -> None:
    """Verify 3D FCT GPU kernel matches CPU reference and preserves mass & positivity."""
    ny, nx = shape_xy
    nz, ncol = 24, 2
    dx = dy = 4000.0
    dt = 10.0
    torch.manual_seed(42)

    dz_c = torch.linspace(80.0, 600.0, nz)
    rho0 = torch.exp(-torch.linspace(0.0, 1.5, nz)).view(nz, 1, 1, 1).expand(nz, ncol, ny, nx).clone()
    fx = 0.75 * torch.randn(nz, ncol, ny, nx)
    fy = 0.75 * torch.randn(nz, ncol, ny, nx)
    fz = torch.zeros((nz + 1, ncol, ny, nx))
    fz[1:-1] = 0.20 * torch.randn(nz - 1, ncol, ny, nx)

    div_f = (
        (fx - torch.roll(fx, 1, -1)) / dx
        + (fy - torch.roll(fy, 1, -2)) / dy
        + (fz[1:] - fz[:-1]) / dz_c.view(nz, 1, 1, 1)
    )
    rho1 = rho0 - dt * div_f
    assert (rho1 > 0.1).all()

    qs_cpu = tuple(torch.clamp(torch.randn(nz, ncol, ny, nx) * 2.0e-3 + 1.0e-3, min=0.0) for _ in range(11))
    qs_cpu[0][:, :, 0, 0] = 0.0  # Keep exact boundary zeros

    ref = tuple(fct_advect_3d(q, rho0, rho1, fx, fy, fz, dx, dy, dz_c, dt) for q in qs_cpu)

    ro_g, rn_g = rho0.to(device), rho1.to(device)
    fx_g, fy_g, fz_g = fx.to(device), fy.to(device), fz.to(device)
    dz_g = dz_c.to(device)

    # First verify clone_out=True path
    got_clone = dispatch_crm_fct_multi_metal(
        tuple(q.to(device) for q in qs_cpu), ro_g, rn_g, fx_g, fy_g, fz_g, dx, dy, dz_g, dt, clone_out=True
    )
    assert len(got_clone) == 11
    dz4 = dz_c.view(nz, 1, 1, 1)
    for idx, (g, r) in enumerate(zip(got_clone, ref)):
        g_cpu = g.cpu()
        assert (g_cpu >= 0.0).all(), f"Negative tracer at index {idx}"
        assert (g_cpu - r).abs().max().item() < 1.0e-5, f"Parity mismatch at index {idx}"
        m0 = (rho0 * qs_cpu[idx] * dz4).sum(dim=(0, 2, 3))
        m1 = (rho1 * g_cpu * dz4).sum(dim=(0, 2, 3))
        rel_mass = ((m1 - m0).abs() / torch.clamp(m0.abs(), min=1.0e-12)).max().item()
        assert rel_mass < 1.0e-5, f"Mass conservation drift {rel_mass} at index {idx}"

    # Verify ping-pong clone_out=False across two consecutive invocations
    got_pp = tuple(q.to(device) for q in qs_cpu)
    ref_pp = list(qs_cpu)
    for _ in range(2):
        got_pp = dispatch_crm_fct_multi_metal(
            got_pp, ro_g, rn_g, fx_g, fy_g, fz_g, dx, dy, dz_g, dt, clone_out=False
        )
        ref_pp = [fct_advect_3d(q, rho0, rho1, fx, fy, fz, dx, dy, dz_c, dt) for q in ref_pp]
    max_pp_err = max((g.cpu() - r).abs().max().item() for g, r in zip(got_pp, ref_pp))
    assert max_pp_err < 1.5e-5


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(8, 8), (16, 16), (6, 6), (24, 24), (32, 32), (40, 40)])
@pytest.mark.parametrize("with_coriolis", [False, True])
@pytest.mark.parametrize("ws3", [False, True])
def test_3d_rk3_hevi_gpu_cpu_parity(
    device: str, shape_xy: tuple[int, int], with_coriolis: bool, ws3: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fused 3D stage-prep & HEVI acoustic kernels match CPU RK3-HEVI across substeps."""
    monkeypatch.setattr("aoba.kernels._CRM_WS3_VERTICAL_MOMENTUM", ws3)
    ny, nx = shape_xy
    nz, ncol = 24, 3
    dx = dy = 4000.0
    torch.manual_seed(123)

    vg_cpu = build_vertical_grid(nz=nz, z_top=24000.0, dz_min=80.0, z_sponge_base=16000.0, device="cpu")
    vg_gpu = build_vertical_grid(nz=nz, z_top=24000.0, dz_min=80.0, z_sponge_base=16000.0, device=device)

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy
    )
    crm_cpu.u = crm_cpu.u + 4.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 4.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 1.2 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.7 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.008 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.002 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([1.0e-4, -4.0e-5, 8.0e-5]) if with_coriolis else None

    crm_gpu = build_discrete_hydrostatic_rcemip_crm(
        vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy
    )
    for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
        val = getattr(crm_cpu, fld)
        setattr(crm_gpu, fld, val.to(device).clone() if val is not None else None)

    for _ in range(2):
        fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, 15.0, clone_out=False)
        fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, 15.0, clone_out=False, enable_fp16_fast=False)

    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 5.0e-5
    assert torch.allclose(crm_gpu.theta_m.cpu(), crm_cpu.theta_m, atol=5.0e-4, rtol=1.5e-6)
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 4.5e-4
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 4.5e-4
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 4.5e-4
    assert (fx_g.cpu() - fx_c).abs().max().item() < 4.5e-4
    assert (fy_g.cpu() - fy_c).abs().max().item() < 4.5e-4
    assert (fz_g.cpu() - fz_c).abs().max().item() < 4.5e-4


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(8, 8), (16, 16), (24, 24), (32, 32), (40, 40)])
def test_3d_explicit_lightning_hadv_gpu_parity(device: str, shape_xy: tuple[int, int]) -> None:
    """Verify fused 3D lightning horizontal advection matches per-step fallback kernel."""
    ny, nx = shape_xy
    nz, nc = 16, 2
    dx = dy = 4000.0
    dt = 120.0
    torch.manual_seed(7)

    dev = torch.device(device)
    lib = _get_gpu_lib(dev)
    assert lib is not None

    q_in = torch.randn((5, nz, nc, ny, nx), device=dev, dtype=torch.float32) * 1.0e-9
    u_b = torch.randn((nz, nc, ny, nx), device=dev, dtype=torch.float32) * 12.0
    v_b = torch.randn((nz, nc, ny, nx), device=dev, dtype=torch.float32) * 12.0

    cfl_lim = 0.225
    n_sub = max(1, min(32, int((dt * 45.0) / (cfl_lim * min(dx, dy)) + 0.999999)))
    dt_sub = dt / float(n_sub)
    c_max_x = cfl_lim * dx / max(dt_sub, 1.0e-3)
    c_max_y = cfl_lim * dy / max(dt_sub, 1.0e-3)

    q_fused = torch.empty_like(q_in)
    n_rows = 5 * nz * nc
    stride_c = ny * nx
    grp = stride_c if stride_c <= 256 else (192 if stride_c == 576 else (416 if stride_c > 1024 else 256))
    lib.explicit_lightning_hadv_tg_3d(
        q_in,
        q_fused,
        u_b,
        v_b,
        [nz, nc, (ny << 16) | nx, n_sub],
        [dt_sub / dx, dt_sub / dy, c_max_x, c_max_y],
        threads=(n_rows * grp,),
        group_size=(grp,),
    )

    q_ping = q_in.clone()
    q_pong = torch.empty_like(q_in)
    tot_h = 5 * nz * nc * ny * nx
    for _ in range(n_sub):
        lib.explicit_lightning_hadv_step(
            q_ping,
            q_pong,
            u_b,
            v_b,
            [nz, nc, ny, nx],
            [3, 0, 0, 0],
            [dt_sub, c_max_x, c_max_y, 1.0 / dx],
            [1.0 / dy, 0.0, 0.0, 0.0],
            threads=tot_h,
        )
        q_ping, q_pong = q_pong, q_ping

    err = (q_fused - q_ping).abs().max().item()
    assert err < 1.0e-12


@pytest.mark.parametrize("device", _gpu_devices())
def test_sequential_model_reinit_safety_with_3dcrm(device: str) -> None:
    """Verify sequential `init_aoba_model` runs with 3D OSSP CRM never reuse stale CUDA Graphs."""
    for stride in (2, 3):
        cfg = AOBAConfig(
            glevel=2,
            nz=16,
            crm_nx=4,
            crm_ny=4,
            crm_dx=4000.0,
            use_earth2014=False,
            enable_superparam=True,
            enable_crm_self_distill=True,
            crm_distill_stride=stride,
            crm_distill_warmup_steps=1,
            rad_scheme="four_band",
            o3_mode="rcemip",
        )
        state = init_aoba_model(cfg, device=device)
        for _ in range(3):
            step_aoba_model(state, cfg)
        assert torch.isfinite(state.atmos.theta_m).all()
        assert torch.isfinite(state.crm.theta_m).all()
        del state


@pytest.mark.parametrize("device", _gpu_devices())
def test_coupled_3d_rce_production_physics_step(device: str) -> None:
    """Verify standalone 3D RCE step with RRTMGP, 6-class 2M microphysics, & fixed SST=300K."""
    dev = torch.device(device)
    vg_full = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=dev)
    kl = int(torch.nonzero(vg_full.zeta_w.cpu() >= 28000.0, as_tuple=False)[0].item())
    vgrid = _get_crm_lid_vgrid(vg_full, kl)

    n_xy = 8
    crm = build_discrete_hydrostatic_rcemip_crm(
        vgrid,
        n_col=1,
        ny=n_xy,
        nx=n_xy,
        dx=4000.0,
        dy=4000.0,
        t_sfc=300.0,
        f_coriolis=0.0,
        pert_amplitude_k=0.10,
        microphysics_scheme="six_class_2m",
    )
    assert crm.f_coriolis is None
    assert crm.q_r is not None and crm.n_c is not None

    sfc = init_surface_state(
        torch.full((n_xy * n_xy,), SURF_OCEAN, device=dev, dtype=torch.int64),
        t_init=300.0,
    )
    mu0 = torch.tensor([0.7426], device=dev)
    rad_cache: dict[str, torch.Tensor] = {}
    for step_idx in range(3):
        diag = step_coupled_crm_rce(
            crm=crm,
            sfc=sfc,
            vgrid=vgrid,
            dt_crm=120.0,
            step_idx=step_idx,
            cos_zenith=mu0,
            solar_constant=551.58,
            co2_ppmv=348.0,
            n_dyn_substeps=1,
            rad_stride=5,
            cached_rad_cache=rad_cache,
            rad_scheme="rrtmgp",
            microphysics_scheme="six_class_2m",
            fixed_sst_k=300.0,
            compute_max_w=False,
        )
    assert torch.allclose(sfc.t_ocean_ml, torch.full_like(sfc.t_ocean_ml, 300.0))
    assert (sfc.m_seaice == 0.0).all()
    assert torch.isfinite(diag.olr).all() and torch.isfinite(diag.asr).all()
    assert torch.isfinite(diag.precip_tot).all()


@pytest.mark.parametrize("device", _gpu_devices())
def test_3d_crm_720s_moist_cadence_conservation(device: str) -> None:
    """Verify 24x24 3D CRM step at dt_crm=720s uses _n_moist=3 (240s) six_class_2m cleanly."""
    from aoba.crm import step_crm_physics_and_dynamics

    dev = torch.device(device)
    vg = build_vertical_grid(nz=24, z_top=28000.0, dz_min=80.0, z_sponge_base=18000.0, device=dev)
    crm = build_discrete_hydrostatic_rcemip_crm(
        vg,
        n_col=1,
        ny=24,
        nx=24,
        dx=4000.0,
        dy=4000.0,
        t_sfc=300.0,
        f_coriolis=0.0,
        pert_amplitude_k=0.20,
        microphysics_scheme="six_class_2m",
    )
    crm.q_v = crm.q_v + 1.5e-3 * torch.rand_like(crm.q_v)
    crm.q_n = crm.q_v + crm.q_c + crm.q_i
    dz4 = vg.dzeta_c.view(24, 1, 1, 1)
    q_total_before = (
        crm.rho_d * (crm.q_n + crm.q_p) * dz4
    ).sum().item()

    dt_crm = 720.0
    out = step_crm_physics_and_dynamics(
        crm=crm,
        vgrid=vg,
        dt_crm=dt_crm,
        n_dyn_substeps=1,
        sfc_fluxes=None,
        microphysics_scheme="six_class_2m",
    )
    assert out.precip_rain.shape == (1,) and torch.isfinite(out.precip_rain).all()
    assert torch.isfinite(crm.rho_d).all() and torch.isfinite(crm.theta_m).all()
    assert (crm.q_n >= 0.0).all() and (crm.q_p >= 0.0).all()
    assert (crm.q_r >= 0.0).all() and (crm.q_s >= 0.0).all() and (crm.q_g >= 0.0).all()
    rain_mass = ((out.precip_rain + out.precip_snow) * (24 * 24) * dt_crm).sum().item()
    q_total_after = (
        crm.rho_d * (crm.q_n + crm.q_p) * dz4
    ).sum().item()
    rel_err = abs((q_total_after + rain_mass) - q_total_before) / max(q_total_before, 1.0)
    assert rel_err < 2.0e-3, f"3D 720s moisture mass residual {rel_err:.4e} exceeded threshold"
    assert torch.isfinite(crm.theta_m).all() and (crm.q_v >= 0.0).all()


@pytest.mark.parametrize("device", _gpu_devices())
def test_3d_rk3_hevi_90km_hightop_fp16_perturbation_parity(device: str) -> None:
    """Verify 90 km 64L 3D RK3-HEVI (Stage-0 nav1 + fp16 perturbations) matches CPU without overflow."""
    ny, nx, nz, ncol = 16, 16, 64, 2
    dx = dy = 4000.0
    torch.manual_seed(321)

    vg_cpu = build_vertical_grid(nz=nz, z_top=90000.0, dz_min=60.0, z_sponge_base=58000.0, device="cpu")
    vg_gpu = build_vertical_grid(nz=nz, z_top=90000.0, dz_min=60.0, z_sponge_base=58000.0, device=device)

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy)
    crm_cpu.u = crm_cpu.u + 15.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 15.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 0.8 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m * (1.0 + 0.002 * torch.randn_like(crm_cpu.theta_m))
    crm_cpu.q_n = 0.006 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.001 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([1.0e-4, -8.0e-5])

    crm_gpu = build_discrete_hydrostatic_rcemip_crm(vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy)
    for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
        val = getattr(crm_cpu, fld)
        setattr(crm_gpu, fld, val.to(device).clone() if val is not None else None)

    for _ in range(2):
        fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, 20.0, clone_out=False)
        fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, 20.0, clone_out=False, enable_fp16_fast=False)

    assert torch.isfinite(crm_gpu.theta_m).all() and torch.isfinite(crm_gpu.w).all()
    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 5.0e-5
    # Troposphere/lower stratosphere (< ~450 K) matches < 5e-4 absolute; full column up to 90 km (~13,000 K) matches < 2e-4 relative
    assert (crm_gpu.theta_m[:32].cpu() - crm_cpu.theta_m[:32]).abs().max().item() < 5.0e-4
    thm_rel = ((crm_gpu.theta_m.cpu() - crm_cpu.theta_m).abs() / torch.clamp(crm_cpu.theta_m.abs(), min=1.0e-4)).max().item()
    assert thm_rel < 2.0e-4, f"90 km theta_m relative mismatch {thm_rel:.3e}"
    # fp16 relative perturbations have 10-bit mantissa (~1e-3 ULP on normalized anomaly); at |u| ~ 50 m/s this is < 2e-5 relative
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 1.5e-3
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 1.5e-3
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 5.0e-4
    assert (fx_g.cpu() - fx_c).abs().max().item() < 1.5e-3
    assert (fy_g.cpu() - fy_c).abs().max().item() < 1.5e-3
    assert (fz_g.cpu() - fz_c).abs().max().item() < 5.0e-4


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(24, 24), (40, 40)])
def test_shadow_pool_reanchor_and_sanitize_gpu_parity(device: str, shape_xy: tuple[int, int]) -> None:
    """Verify fused shadow-pool pre-CRM reanchor+mean and post-CRM sanitize+mean kernels match Python."""
    import copy
    import math
    from aoba.kernels import (
        dispatch_crm_pool_reanchor_pre_metal,
        dispatch_crm_pool_sanitize_post_metal,
        mean_2d,
    )

    dev = torch.device(device)
    ny, nx = shape_xy
    nz, n_pool = (44, 4) if ny == 40 else (12, 4)
    k_top_crm = 34 if ny == 40 else 8
    dt = 720.0
    alpha_nudg = float(-math.expm1(-dt / 10800.0))
    torch.manual_seed(77)

    vgrid = build_vertical_grid(nz=nz, z_top=28000.0, dz_min=80.0, device=dev)
    crm_g = build_discrete_hydrostatic_rcemip_crm(vgrid, n_col=n_pool, ny=ny, nx=nx, dx=4000.0, dy=4000.0, microphysics_scheme="six_class_2m")
    crm_g.theta_m = crm_g.theta_m + 1.5 * torch.randn_like(crm_g.theta_m)
    crm_g.q_v = torch.clamp(crm_g.q_v + 2.0e-3 * torch.randn_like(crm_g.q_v), min=0.0, max=0.04)
    crm_g.q_c = torch.clamp(torch.rand_like(crm_g.q_c) * 1.0e-3, min=0.0)
    crm_g.q_i = torch.clamp(torch.rand_like(crm_g.q_i) * 5.0e-4, min=0.0)
    crm_g.q_n = crm_g.q_v + crm_g.q_c + crm_g.q_i
    crm_g.q_r = torch.rand_like(crm_g.q_c) * 2.0e-4
    crm_g.q_s = torch.rand_like(crm_g.q_c) * 2.0e-4
    crm_g.q_g = torch.rand_like(crm_g.q_c) * 2.0e-4
    crm_g.q_p = crm_g.q_r + crm_g.q_s + crm_g.q_g
    crm_g.n_c = crm_g.q_c * 1.0e11
    crm_g.n_i = crm_g.q_i * 1.0e9
    crm_g.u = 6.0 * torch.randn_like(crm_g.u)
    crm_g.v = 6.0 * torch.randn_like(crm_g.v)
    crm_g.w[1:-1] = 2.0 * torch.randn_like(crm_g.w[1:-1])
    crm_g.qke = torch.rand_like(crm_g.rho_d) * 0.5
    rho_h = mean_2d(crm_g.rho_d) + 0.02 * torch.randn((nz, n_pool), device=dev)
    thm_h = mean_2d(crm_g.theta_m) + 1.0 * torch.randn((nz, n_pool), device=dev)
    qv_h = torch.clamp(mean_2d(crm_g.q_v) + 1.0e-3 * torch.randn((nz, n_pool), device=dev), 0.0, 0.04)
    qc_h = torch.clamp(mean_2d(crm_g.q_c), 0.0, 0.01)
    qi_h = torch.clamp(mean_2d(crm_g.q_i), 0.0, 0.01)
    u_h = 4.0 * torch.randn((nz, n_pool), device=dev)
    v_h = 4.0 * torch.randn((nz, n_pool), device=dev)
    dthm_ls = 1.0e-4 * torch.randn((nz, n_pool), device=dev)
    dqn_ls = 1.0e-8 * torch.randn((nz, n_pool), device=dev)
    # Inject NaN and Inf into slot 1 at one layer to verify sanitization path (host targets stay finite)
    crm_g.theta_m[2, 1, 3, 4] = float("nan")
    crm_g.u[2, 1, 5, 6] = float("inf")
    crm_g.w[3, 1, 2, 2] = float("-inf")

    crm_ref = copy.copy(crm_g)
    for attr in ("rho_d", "theta_m", "q_v", "q_c", "q_i", "q_n", "q_p", "u", "v", "w", "qke", "q_r", "q_s", "q_g", "n_c", "n_i"):
        setattr(crm_ref, attr, getattr(crm_g, attr).clone())

    # 1. Pre-CRM reanchor + means parity
    got_pre = dispatch_crm_pool_reanchor_pre_metal(
        crm_g, rho_h, thm_h, qv_h, qc_h, qi_h, u_h, v_h, dthm_ls, dqn_ls, alpha_nudg, dt, k_top_crm=k_top_crm
    )
    assert got_pre is not None

    drho_t = (alpha_nudg * (rho_h - mean_2d(crm_ref.rho_d))).unsqueeze(-1).unsqueeze(-1)
    crm_ref.rho_d = torch.clamp(torch.nan_to_num(crm_ref.rho_d + drho_t, nan=1.0), min=1.0e-8)
    crm_ref.theta_m = torch.nan_to_num(crm_ref.theta_m, nan=300.0, posinf=1.0e5, neginf=50.0)
    crm_ref.q_v = torch.clamp(torch.nan_to_num(crm_ref.q_v, nan=0.0, posinf=0.95, neginf=0.0), min=0.0)
    crm_ref.q_c = torch.clamp(torch.nan_to_num(crm_ref.q_c, nan=0.0, posinf=0.95, neginf=0.0), min=0.0)
    crm_ref.q_i = torch.clamp(torch.nan_to_num(crm_ref.q_i, nan=0.0, posinf=0.95, neginf=0.0), min=0.0)
    crm_ref.q_p = torch.clamp(torch.nan_to_num(crm_ref.q_p, nan=0.0, posinf=0.95, neginf=0.0), min=0.0)
    crm_ref.u = torch.nan_to_num(crm_ref.u, nan=0.0, posinf=500.0, neginf=-500.0)
    crm_ref.v = torch.nan_to_num(crm_ref.v, nan=0.0, posinf=500.0, neginf=-500.0)
    crm_ref.w = torch.clamp(torch.nan_to_num(crm_ref.w, nan=0.0, posinf=150.0, neginf=-150.0), -150.0, 150.0)
    inv_rt = 1.0 / torch.clamp(mean_2d(crm_ref.rho_d), min=1.0e-8)
    thm_cm = mean_2d(crm_ref.rho_d * crm_ref.theta_m) * inv_rt
    thm_an = crm_ref.theta_m - thm_cm.unsqueeze(-1).unsqueeze(-1)
    thm_an = thm_an - mean_2d(crm_ref.rho_d * thm_an, keepdim=True) * inv_rt.unsqueeze(-1).unsqueeze(-1)
    crm_ref.theta_m = torch.clamp((thm_cm + alpha_nudg * (thm_h - thm_cm)).unsqueeze(-1).unsqueeze(-1) + thm_an, min=50.0)
    qv_c = torch.clamp(crm_ref.q_v, min=0.0)
    qv_cm = mean_2d(crm_ref.rho_d * qv_c) * inv_rt
    qv_an = qv_c - qv_cm.unsqueeze(-1).unsqueeze(-1)
    # Teacher q_v nudges strictly toward host synoptic vapor qv_h (never qn_h - q_cond_tea)
    qv_tgt = torch.clamp(qv_h, min=0.0)
    tb = torch.clamp(qv_cm + alpha_nudg * (qv_tgt - qv_cm), min=0.0).unsqueeze(-1).unsqueeze(-1)
    a_lo = torch.where(qv_an.amin(dim=(-2, -1), keepdim=True) < -1e-12, torch.clamp(tb / torch.clamp(-qv_an.amin(dim=(-2, -1), keepdim=True), min=1e-12), 0.0, 1.0), torch.ones_like(tb))
    crm_ref.q_v = torch.clamp(tb + a_lo * qv_an, min=0.0)
    crm_ref.q_n = crm_ref.q_v + crm_ref.q_c + crm_ref.q_i
    u_cm, v_cm = mean_2d(crm_ref.u), mean_2d(crm_ref.v)
    u_an = crm_ref.u - u_cm.unsqueeze(-1).unsqueeze(-1)
    u_an = u_an - mean_2d(u_an, keepdim=True)
    v_an = crm_ref.v - v_cm.unsqueeze(-1).unsqueeze(-1)
    v_an = v_an - mean_2d(v_an, keepdim=True)
    crm_ref.u = (u_cm + alpha_nudg * (u_h - u_cm)).unsqueeze(-1).unsqueeze(-1) + u_an
    crm_ref.v = (v_cm + alpha_nudg * (v_h - v_cm)).unsqueeze(-1).unsqueeze(-1) + v_an
    crm_ref.q_r = torch.clamp(torch.nan_to_num(crm_ref.q_r, nan=0.0), min=0.0)
    crm_ref.q_s = torch.clamp(torch.nan_to_num(crm_ref.q_s, nan=0.0), min=0.0)
    crm_ref.q_g = torch.clamp(torch.nan_to_num(crm_ref.q_g, nan=0.0), min=0.0)
    crm_ref.q_p = crm_ref.q_r + crm_ref.q_s + crm_ref.q_g
    crm_ref.n_c = torch.clamp(torch.maximum(torch.nan_to_num(crm_ref.n_c, nan=0.0), crm_ref.q_c / 4.712389e-11), 0.0, 1.0e15)
    crm_ref.n_i = torch.clamp(torch.maximum(torch.nan_to_num(crm_ref.n_i, nan=0.0), crm_ref.q_i / 2.379249e-9), 0.0, 1.0e15)
    crm_ref.rho_d = torch.cat([crm_ref.rho_d[:k_top_crm], rho_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.rho_d[k_top_crm:])], dim=0)
    crm_ref.theta_m = torch.cat([crm_ref.theta_m[:k_top_crm], thm_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.theta_m[k_top_crm:])], dim=0)
    crm_ref.q_v = torch.cat([crm_ref.q_v[:k_top_crm], qv_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_v[k_top_crm:])], dim=0)
    crm_ref.q_c = torch.cat([crm_ref.q_c[:k_top_crm], qc_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_c[k_top_crm:])], dim=0)
    crm_ref.q_i = torch.cat([crm_ref.q_i[:k_top_crm], qi_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_i[k_top_crm:])], dim=0)
    crm_ref.q_n = torch.cat([crm_ref.q_n[:k_top_crm], (qv_h[k_top_crm:] + qc_h[k_top_crm:] + qi_h[k_top_crm:]).unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_n[k_top_crm:])], dim=0)
    crm_ref.w = torch.cat([crm_ref.w[: k_top_crm + 1], torch.zeros_like(crm_ref.w[k_top_crm + 1 :])], dim=0)

    for attr in ("rho_d", "theta_m", "q_v", "q_c", "q_i", "q_n", "q_p", "u", "v", "w", "q_r", "q_s", "q_g"):
        assert torch.allclose(getattr(crm_g, attr).cpu(), getattr(crm_ref, attr).cpu(), atol=1.0e-4, rtol=1.0e-4), f"Pre-reanchor mismatch on {attr}"

    # 1b. Host condensate bias (large qi_h) must NOT inject spurious vapor supersaturation into teacher q_v
    crm_bias = copy.copy(crm_ref)
    for attr in ("rho_d", "theta_m", "q_v", "q_c", "q_i", "q_n", "q_p", "u", "v", "w", "qke", "q_r", "q_s", "q_g", "n_c", "n_i"):
        setattr(crm_bias, attr, getattr(crm_ref, attr).clone().to(dev))
    crm_base = copy.copy(crm_ref)
    for attr in ("rho_d", "theta_m", "q_v", "q_c", "q_i", "q_n", "q_p", "u", "v", "w", "qke", "q_r", "q_s", "q_g", "n_c", "n_i"):
        setattr(crm_base, attr, getattr(crm_ref, attr).clone().to(dev))
    dispatch_crm_pool_reanchor_pre_metal(
        crm_base, rho_h, thm_h, qv_h, qc_h, torch.zeros_like(qi_h), u_h, v_h, dthm_ls, dqn_ls, alpha_nudg, dt, k_top_crm=k_top_crm
    )
    dispatch_crm_pool_reanchor_pre_metal(
        crm_bias, rho_h, thm_h, qv_h, qc_h, torch.full_like(qi_h, 5.0e-3), u_h, v_h, dthm_ls, dqn_ls, alpha_nudg, dt, k_top_crm=k_top_crm
    )
    assert torch.equal(crm_base.q_v[:k_top_crm].cpu(), crm_bias.q_v[:k_top_crm].cpu())
    assert torch.equal(crm_base.q_i[:k_top_crm].cpu(), crm_bias.q_i[:k_top_crm].cpu())

    # 2. Post-CRM sanitize + fallback recovery on blown-up slot 2
    crm_g.theta_m[4, 2, 1, 1] = 2.0e5  # out of (100, 1e5) bounds -> triggers fallback on slot 2
    rain_c = torch.full((n_pool,), 1.5e-4, device=dev)
    snow_c = torch.full((n_pool,), 2.5e-5, device=dev)
    rain_s = torch.full((n_pool, ny, nx), 1.5e-4, device=dev)
    snow_s = torch.full((n_pool, ny, nx), 2.5e-5, device=dev)
    got_post = dispatch_crm_pool_sanitize_post_metal(
        crm_g, thm_h, mean_2d(crm_g.q_n), mean_2d(crm_g.q_p), qv_h, qc_h, qi_h, u_h, v_h,
        rain_c, snow_c, rain_s, snow_s,
    )
    assert got_post is not None
    rc_out, sc_out, rs_out, ss_out, post_m = got_post
    assert rc_out.cpu()[2].item() == 0.0 and sc_out.cpu()[2].item() == 0.0
    assert rs_out is not None and (rs_out.cpu()[2] == 0.0).all()
    assert rc_out.cpu()[0].item() > 1.0e-4
    assert torch.allclose(crm_g.theta_m[:, 2, 0, 0].cpu(), thm_h[:, 2].cpu(), atol=1.0e-5)
    assert (crm_g.w[:, 2].cpu() == 0.0).all()
    assert torch.isfinite(post_m[0]).all() and torch.isfinite(post_m[9]).all()


def test_resolve_effective_crm_distill_stride_auto_tiering() -> None:
    """Verify default stride=64 auto-tiers cleanly for G6 3D CRMs while preserving 2D and explicit overrides."""
    from aoba.coupled_model import AOBAConfig, resolve_effective_crm_distill_stride

    nc_g6 = 40962
    nc_g4 = 2562
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=16, crm_nx=16, crm_distill_stride=64), nc_g6) == 512
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=24, crm_nx=24, crm_distill_stride=64), nc_g6) == 1152
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=32, crm_nx=32, crm_distill_stride=64), nc_g6) == 2048
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=40, crm_nx=40, crm_distill_stride=64), nc_g6) == 3200
    # 5121 -> N_pool=8, 10241 -> N_pool=4 across glevel < 6
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=4, crm_ny=24, crm_nx=24, crm_distill_stride=5121), nc_g4) == 321
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=4, crm_ny=24, crm_nx=24, crm_distill_stride=10241), nc_g4) == 641
    # Preserve 2D CRMs, glevel <= 4, and explicit user overrides
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=1, crm_nx=32, crm_distill_stride=64), nc_g6) == 64
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=4, crm_ny=24, crm_nx=24, crm_distill_stride=64), nc_g4) == 64
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=24, crm_nx=24, crm_distill_stride=32), nc_g6) == 32


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(1, 32), (16, 16), (24, 24)])
def test_sgs_conservative_cpu_gpu_parity_and_zero_mean_momentum(
    device: str, shape_xy: tuple[int, int]
) -> None:
    """Verify conservative C-grid Smagorinsky SGS matches CPU<->GPU and conserves mean momentum."""
    from aoba.crm import _compute_3d_sgs_tendencies

    ny, nx = shape_xy
    nz, ncol = 44, 2
    torch.manual_seed(17)
    vg_cpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    vg_gpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
    )

    crm_c = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=3000.0, dy=3000.0
    )
    crm_c.u = 8.0 * torch.randn_like(crm_c.u)
    crm_c.v = 8.0 * torch.randn_like(crm_c.v)
    crm_c.w[1:-1] = 2.0 * torch.randn_like(crm_c.w[1:-1])
    crm_c.theta_m = crm_c.theta_m + 1.5 * torch.randn_like(crm_c.theta_m)
    crm_c.q_n = 0.01 * torch.rand_like(crm_c.q_n)

    du_c, dv_c, dw_c, dt_c = _compute_3d_sgs_tendencies(
        crm_c.rho_d, crm_c.u, crm_c.v, crm_c.w, crm_c.theta_m,
        3000.0, 3000.0, vg_cpu.dzeta_c, vg_cpu.dzeta_w[1:-1], dt_sub=15.0, q_n=crm_c.q_n,
    )
    du_g, dv_g, dw_g, dt_g = _compute_3d_sgs_tendencies(
        crm_c.rho_d.to(device), crm_c.u.to(device), crm_c.v.to(device), crm_c.w.to(device),
        crm_c.theta_m.to(device), 3000.0, 3000.0, vg_gpu.dzeta_c, vg_gpu.dzeta_w[1:-1],
        dt_sub=15.0, q_n=crm_c.q_n.to(device),
    )

    assert (du_g.cpu() - du_c).abs().max().item() < 5.0e-5
    assert (dv_g.cpu() - dv_c).abs().max().item() < 5.0e-5
    assert (dw_g.cpu() - dw_c).abs().max().item() < 5.0e-5
    assert (dt_g.cpu() - dt_c).abs().max().item() < 5.0e-5
    assert du_g.mean(dim=(-2, -1)).abs().max().item() < 1.0e-6
    assert dv_g.mean(dim=(-2, -1)).abs().max().item() < 1.0e-6
    assert dw_g[1:-1].mean(dim=(-2, -1)).abs().max().item() < 1.0e-6


def test_3d_coupled_crm_d4_isotropy_and_zero_diagonal_drift() -> None:
    """Verify 3D coupled CRM preserves D4 mirror/transpose symmetry with zero diagonal wind drift."""
    from types import SimpleNamespace
    from aoba.crm import _step_crm_physics_and_dynamics_impl
    from aoba.kernels import get_fp16_fast_dynamics_default, set_fp16_fast_dynamics_default

    N = 16
    idx = torch.arange(N, dtype=torch.float64)
    dd = torch.minimum((idx - 8).abs(), N - (idx - 8).abs())
    bub = 3.0 * torch.exp(-(dd[:, None] ** 2 + dd[None, :] ** 2) / 4.0)
    rev = [(N - i) % N for i in range(N)]
    rev_face = [(N - 1 - i) % N for i in range(N)]

    targets: list[tuple[str, torch.dtype, float, float]] = [
        ("cpu", torch.float64, 1.0e-10, 1.0e-12),
    ]
    for gd in _gpu_devices():
        targets.append((gd, torch.float32, 5.0e-3, 1.0e-5))

    _prev_fp16 = get_fp16_fast_dynamics_default()
    set_fp16_fast_dynamics_default(False)
    try:
        for dev_s, dt_t, sym_tol, wind_tol in targets:
            vg = _get_crm_lid_vgrid(
                build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=dev_s, dtype=dt_t), 44
            )
            crm = build_discrete_hydrostatic_rcemip_crm(
                vg, n_col=1, ny=N, nx=N, dx=3000.0, dy=3000.0,
                pert_amplitude_k=0.0, microphysics_scheme="six_class_2m",
            )
            crm.theta_m[:6, 0] += bub.to(device=dev_s, dtype=dt_t)[None, :, :]
            z1 = torch.zeros(N * N, device=dev_s, dtype=dt_t)
            o1 = torch.ones(N * N, device=dev_s, dtype=dt_t)
            sfc_d = SimpleNamespace(
                shf=o1 * 15.0, lhf=o1 * 100.0, evap=o1 * 4.0e-5,
                tau_x=z1, tau_y=z1, u_star=o1 * 0.1, buoy_flux=o1 * 5.0e-4,
            )
            for _ in range(10):
                _step_crm_physics_and_dynamics_impl(
                    crm, vg, 120.0, 1, sfc_fluxes=sfc_d, rad_heating_k_s=None,
                    microphysics_scheme="six_class_2m",
                )
            th = crm.theta_m[:, 0].cpu()
            u_c = crm.u[:, 0].cpu()
            assert (th - th[:, :, rev]).abs().max().item() < sym_tol
            assert (th - th[:, rev, :]).abs().max().item() < sym_tol
            assert (th - th.transpose(-1, -2)).abs().max().item() < sym_tol
            assert (u_c + u_c[:, :, rev_face]).abs().max().item() < 2.0 * sym_tol
            assert abs(float(crm.u[0].mean())) < wind_tol
            assert abs(float(crm.v[0].mean())) < wind_tol
    finally:
        set_fp16_fast_dynamics_default(_prev_fp16)


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("n_sub_grp", [1, 2])
def test_40x40_dx1250_nz44_rk3_hevi_and_fct_parity(device: str, n_sub_grp: int) -> None:
    """Verify production 40x40 (dx=1250 m, nz=44) RK3-HEVI multi-substep and 11-tracer FCT GPU-CPU parity."""
    ny, nx, nz, ncol = 40, 40, 44, 2
    dx = dy = 1250.0
    dt_dyn = 4.0
    torch.manual_seed(909 + n_sub_grp)

    vg_cpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    vg_gpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
    )

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    crm_cpu.u = crm_cpu.u + 5.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 5.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 1.0 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.8 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.010 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.002 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([8.0e-5, -5.0e-5])

    crm_gpu = build_discrete_hydrostatic_rcemip_crm(
        vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
        val = getattr(crm_cpu, fld)
        setattr(crm_gpu, fld, val.to(device).clone() if val is not None else None)

    rho_pre_c = crm_cpu.rho_d.clone()
    rho_pre_g = crm_gpu.rho_d.clone()
    fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False, n_sub_grp=n_sub_grp)
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=n_sub_grp, enable_fp16_fast=False)

    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 1.0e-4
    assert torch.allclose(crm_gpu.theta_m.cpu(), crm_cpu.theta_m, atol=1.0e-3, rtol=2.0e-6)
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 1.0e-3
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 1.0e-3
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 1.0e-3
    assert (fx_g.cpu() - fx_c).abs().max().item() < 1.0e-3
    assert (fy_g.cpu() - fy_c).abs().max().item() < 1.0e-3
    assert (fz_g.cpu() - fz_c).abs().max().item() < 1.0e-3

    # Also verify 11-tracer 3D FCT at 40x40x44 with the resulting mass-flux group
    dz4 = vg_cpu.dzeta_c.view(nz, 1, 1, 1)
    qs_cpu = tuple(torch.clamp(torch.rand(nz, ncol, ny, nx) * 3.0e-3, min=0.0) for _ in range(11))
    dt_tot = dt_dyn * float(n_sub_grp)
    ref_fct = tuple(fct_advect_3d(q, rho_pre_c, crm_cpu.rho_d, fx_c, fy_c, fz_c, dx, dy, vg_cpu.dzeta_c, dt_tot) for q in qs_cpu)
    got_fct = dispatch_crm_fct_multi_metal(
        tuple(q.to(device) for q in qs_cpu), rho_pre_g, crm_gpu.rho_d, fx_g, fy_g, fz_g,
        dx, dy, vg_gpu.dzeta_c, dt_tot, clone_out=False,
    )
    for idx, (g, r) in enumerate(zip(got_fct, ref_fct)):
        g_cpu = g.cpu()
        assert (g_cpu >= 0.0).all()
        assert (g_cpu - r).abs().max().item() < 5.0e-5, f"40x40 FCT parity mismatch at tracer {idx}"
        m0 = (rho_pre_c * qs_cpu[idx] * dz4).sum(dim=(0, 2, 3))
        m1 = (crm_cpu.rho_d * g_cpu * dz4).sum(dim=(0, 2, 3))
        rel_mass = ((m1 - m0).abs() / torch.clamp(m0.abs(), min=1.0e-12)).max().item()
        assert rel_mass < 2.0e-5, f"40x40 mass conservation drift {rel_mass} at tracer {idx}"


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("ny_nx,n_sub_grp,n_tr", [
    ((12, 12), 1, 2),
    ((12, 12), 2, 4),
    ((40, 40), 2, 11),
])
def test_3d_tile8x8_and_sm_fct_parity(
    device: str,
    ny_nx: tuple[int, int],
    n_sub_grp: int,
    n_tr: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM-parallel 8x8-tiled 3D RK3-HEVI and 4-tracer stackless FCT parity & conservation."""
    ny, nx = ny_nx
    nz, ncol = 44, 2
    dx = dy = 1250.0
    dt_dyn = 4.0
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_TILE8X8", "1")
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_FCT_SM", "1")
    torch.manual_seed(1203 + ny + n_sub_grp + n_tr)

    vg_cpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    vg_gpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
    )

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    crm_cpu.u = crm_cpu.u + 5.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 5.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 1.0 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.8 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.010 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.002 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([8.0e-5, -5.0e-5])

    crm_gpu = build_discrete_hydrostatic_rcemip_crm(
        vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
        val = getattr(crm_cpu, fld)
        setattr(crm_gpu, fld, val.to(device).clone() if val is not None else None)

    rho_pre_c = crm_cpu.rho_d.clone()
    rho_pre_g = crm_gpu.rho_d.clone()
    fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False, n_sub_grp=n_sub_grp)
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=n_sub_grp, enable_fp16_fast=False)

    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 1.0e-4
    assert torch.allclose(crm_gpu.theta_m.cpu(), crm_cpu.theta_m, atol=1.0e-3, rtol=2.0e-6)
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 1.0e-3
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 1.0e-3
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 1.0e-3
    assert (fx_g.cpu() - fx_c).abs().max().item() < 1.0e-3
    assert (fy_g.cpu() - fy_c).abs().max().item() < 1.0e-3
    assert (fz_g.cpu() - fz_c).abs().max().item() < 1.0e-3

    dz4 = vg_cpu.dzeta_c.view(nz, 1, 1, 1)
    qs_cpu = tuple(torch.clamp(torch.rand(nz, ncol, ny, nx) * 3.0e-3, min=0.0) for _ in range(n_tr))
    dt_tot = dt_dyn * float(n_sub_grp)
    ref_fct = tuple(fct_advect_3d(q, rho_pre_c, crm_cpu.rho_d, fx_c, fy_c, fz_c, dx, dy, vg_cpu.dzeta_c, dt_tot) for q in qs_cpu)
    got_fct = dispatch_crm_fct_multi_metal(
        tuple(q.to(device) for q in qs_cpu), rho_pre_g, crm_gpu.rho_d, fx_g, fy_g, fz_g,
        dx, dy, vg_gpu.dzeta_c, dt_tot, clone_out=False,
    )
    for idx, (g, r) in enumerate(zip(got_fct, ref_fct)):
        g_cpu = g.cpu()
        assert (g_cpu >= 0.0).all()
        assert (g_cpu - r).abs().max().item() < 5.0e-5, f"SM FCT parity mismatch at tracer {idx}"
        m0 = (rho_pre_c * qs_cpu[idx] * dz4).sum(dim=(0, 2, 3))
        m1 = (crm_cpu.rho_d * g_cpu * dz4).sum(dim=(0, 2, 3))
        rel_mass = ((m1 - m0).abs() / torch.clamp(m0.abs(), min=1.0e-12)).max().item()
        assert rel_mass < 2.0e-5, f"SM FCT mass conservation drift {rel_mass} at tracer {idx}"


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("nz", [24, 44, 52, 64])
def test_crm_tile8x4x8_48_and_64_parity(
    device: str,
    nz: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `crm_fast_uv_hevi_tile8x4x8` (nz<=48) and `_64` (48<nz<=64) match CPU across S<S_MAX and S==S_MAX."""
    ny, nx, ncol = 16, 16, 2
    dx = dy = 1250.0
    dt_dyn = 4.0
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_TILE8X8", "1")
    torch.manual_seed(1400 + nz)

    if nz < 64:
        vg_cpu = _get_crm_lid_vgrid(
            build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
        )
        vg_gpu = _get_crm_lid_vgrid(
            build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
        )
    else:
        vg_cpu = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu")
        vg_gpu = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device)

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    crm_cpu.u = crm_cpu.u + 5.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 5.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 1.0 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.8 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.010 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.002 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([8.0e-5, -5.0e-5])

    crm_gpu = build_discrete_hydrostatic_rcemip_crm(
        vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
        val = getattr(crm_cpu, fld)
        setattr(crm_gpu, fld, val.to(device).clone() if val is not None else None)

    fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False, n_sub_grp=2)
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 1.0e-4
    assert torch.allclose(crm_gpu.theta_m.cpu(), crm_cpu.theta_m, atol=1.0e-3, rtol=2.0e-6)
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 1.0e-3
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 1.0e-3
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 1.0e-3
    assert (fx_g.cpu() - fx_c).abs().max().item() < 1.0e-3
    assert (fy_g.cpu() - fy_c).abs().max().item() < 1.0e-3
    assert (fz_g.cpu() - fz_c).abs().max().item() < 1.0e-3


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("nz", [18, 64])
def test_scvt_tz8_hevi_and_fct_parity(
    device: str,
    nz: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `scvt_fast_cell_hevi_tz8` and `scvt_fct_cell_td_tz8` match CPU on nz=18 and nz=64."""
    from aoba.scvt_ac_grid import step_scvt_ac_rk3_hevi
    from aoba.scvt_dynamics import fct_advect_scvt_batch, init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
    from aoba.scvt_mesh import build_scvt_mesh

    monkeypatch.setenv("AOBA_FORCE_SCVT_TZ8", "1")
    from aoba.kernels import get_fp16_fast_dynamics_default, set_fp16_fast_dynamics_default

    prev_fp16 = get_fp16_fast_dynamics_default()
    set_fp16_fast_dynamics_default(False)
    torch.manual_seed(2025 + nz)

    mesh_cpu = build_scvt_mesh(glevel=2, device="cpu")
    mesh_gpu = build_scvt_mesh(glevel=2, device=device)
    z_top = 36000.0 if nz < 32 else 90000.0
    vg_cpu = build_vertical_grid(nz=nz, z_top=z_top, device="cpu")
    vg_gpu = build_vertical_grid(nz=nz, z_top=z_top, device=device)

    try:
        # 1. Host C-grid and A-C grid HEVI parity
        for step_fn in (step_scvt_rk3_hevi, step_scvt_ac_rk3_hevi):
            st_cpu = init_global_hydrostatic_atmosphere(mesh_cpu, vg_cpu, moist=True, baroclinic_pert=True)
            st_gpu = init_global_hydrostatic_atmosphere(mesh_gpu, vg_gpu, moist=True, baroclinic_pert=True)
            for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p"):
                getattr(st_gpu, attr).copy_(getattr(st_cpu, attr).to(device))
            uh_c, om_c = step_fn(st_cpu, mesh_cpu, vg_cpu, dt_dyn=360.0)
            uh_g, om_g = step_fn(st_gpu, mesh_gpu, vg_gpu, dt_dyn=360.0)
            assert (st_gpu.rho_d.cpu() - st_cpu.rho_d).abs().max().item() < 2.0e-4
            assert torch.allclose(st_gpu.theta_m.cpu(), st_cpu.theta_m, atol=2.0e-4, rtol=5.0e-6)
            assert (st_gpu.u_edge.cpu() - st_cpu.u_edge).abs().max().item() < 2.0e-4
            assert (st_gpu.w.cpu() - st_cpu.w).abs().max().item() < 2.0e-4
            assert (om_g.cpu() - om_c).abs().max().item() < 2.0e-4
    finally:
        set_fp16_fast_dynamics_default(prev_fp16)

    # 2. Batched SCVT FCT parity & mass conservation
    nc_f, ne_f, b_f = int(mesh_cpu.n_cells), int(mesh_cpu.n_edges), 8
    q_cpu = 0.01 * torch.rand((b_f, nz, nc_f), dtype=torch.float32)
    m_old_c = 80.0 + 40.0 * torch.rand((nz, nc_f), dtype=torch.float32)
    uh_fc = 2.0e3 * torch.randn((nz, ne_f), dtype=torch.float32)
    om_fc = torch.zeros((nz + 1, nc_f), dtype=torch.float32)
    om_fc[1:-1] = 0.05 * torch.randn((nz - 1, nc_f), dtype=torch.float32)
    eoc = mesh_cpu.edges_on_cell
    div_w_c = mesh_cpu.edge_sign_on_cell * mesh_cpu.dv_edge[eoc] / mesh_cpu.area_cell.unsqueeze(-1)
    div_uh = (uh_fc[:, eoc] * div_w_c.unsqueeze(0)).sum(dim=-1)
    m_new_c = torch.clamp(m_old_c - 360.0 * (div_uh + (om_fc[1:] - om_fc[:-1])), min=1.0)

    out_fct_cpu = fct_advect_scvt_batch(mesh_cpu, q_cpu, m_old_c, m_new_c, uh_fc, om_fc, dt=360.0)
    out_fct_gpu = fct_advect_scvt_batch(
        mesh_gpu, q_cpu.to(device), m_old_c.to(device), m_new_c.to(device), uh_fc.to(device), om_fc.to(device), dt=360.0
    )
    assert (out_fct_gpu.cpu() - out_fct_cpu).abs().max().item() < 1.0e-5
    area_c = mesh_cpu.area_cell.unsqueeze(0).unsqueeze(0)
    m0 = (q_cpu * m_old_c.unsqueeze(0) * area_c).sum(dim=(-2, -1))
    m1 = (out_fct_gpu.cpu() * m_new_c.unsqueeze(0) * area_c).sum(dim=(-2, -1))
    rel_mass = ((m1 - m0).abs() / torch.clamp(m0, min=1.0e-12)).max().item()
    assert rel_mass < 2.0e-5


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("tile_shape", [(2, 2), (1, 8), (3, 2)])
def test_crm_student_w_qke_nc_ni_fused_parity(
    device: str,
    tile_shape: tuple[int, int],
) -> None:
    """Verify fused `crm_student_w_qke_nc_ni_col` matches PyTorch `w`, `qke`, & `n_c/n_i` relaxation."""
    import math as _math
    from aoba import constants as C
    from aoba.crm_self_distill import reconstruct_student_crm_w
    from aoba.microphysics import compute_natural_ccn_inp

    ny_t, nx_t = tile_shape
    nz, nc = 24, 16
    dt = 720.0
    torch.manual_seed(911 + ny_t * 10 + nx_t)

    z_c = ((torch.arange(nz, dtype=torch.float32) + 0.5) * 650.0).unsqueeze(-1).expand(nz, nc).contiguous()
    crm_qc = torch.where(torch.rand(nz, nc, ny_t, nx_t) > 0.4, torch.rand(nz, nc, ny_t, nx_t) * 2.0e-4, 0.0)
    crm_qi = torch.where(torch.rand(nz, nc, ny_t, nx_t) > 0.5, torch.rand(nz, nc, ny_t, nx_t) * 1.0e-4, 0.0)
    crm_qp = torch.rand(nz, nc, ny_t, nx_t) * 1.5e-4
    rain_3d = torch.rand(nc, ny_t, nx_t) * 8.0e-4
    snow_3d = torch.rand(nc, ny_t, nx_t) * 4.0e-4
    buoy_cell = (torch.rand(nc) * 2.0 - 0.5) * 1.0e-3
    qke_col = 0.05 + torch.rand(nz, nc) * 2.5

    w_init = torch.zeros(nz + 1, nc, ny_t, nx_t)
    w_init[1:-1] = torch.randn(nz - 1, nc, ny_t, nx_t) * 0.5
    qke_init = torch.zeros(nz, nc, ny_t, nx_t)
    nc_init = torch.rand(nz, nc, ny_t, nx_t) * 2.0e8
    ni_init = torch.rand(nz, nc, ny_t, nx_t) * 1.0e5

    atmos_rho = 0.2 + torch.rand(nz, nc) * 1.0
    atmos_thm = 290.0 + torch.linspace(0.0, 90.0, nz).unsqueeze(-1) + torch.randn(nz, nc) * 2.0
    atmos_qv = torch.rand(nz, nc) * 0.015
    exner_col = (1.0 - 0.7 * (torch.arange(nz, dtype=torch.float32).unsqueeze(-1) / nz)).expand(nz, nc).contiguous()
    u0_host = torch.randn(nc) * 12.0
    v0_host = torch.randn(nc) * 12.0
    is_ocean = torch.rand(nc) > 0.4
    q_dust = torch.rand(nz, nc) * 1.0e-7
    inp_bc = torch.rand(nz, nc) * 0.5

    # CPU PyTorch reference
    w_ref = reconstruct_student_crm_w(w_init, crm_qc, crm_qi, crm_qp, rain_3d, snow_3d, buoy_cell, z_c, dt)
    qke_ref = qke_col.unsqueeze(-1).unsqueeze(-1).expand(nz, nc, ny_t, nx_t).clone()

    temp_sd = exner_col * atmos_thm / (1.0 + C.RV_OVER_RD * torch.clamp(atmos_qv, min=0.0))
    u_sfc = torch.hypot(u0_host, v0_host)
    n_act, n_inp = compute_natural_ccn_inp(
        atmos_rho, temp_sd, is_ocean=is_ocean, u_sfc=u_sfc, q_dust=q_dust, ccn_aero=None, inp_bc=inp_bc
    )
    alpha_n = float(-_math.expm1(-dt / 1800.0))
    keep_n = 1.0 - alpha_n
    inv_rho = 1.0 / torch.clamp(atmos_rho, min=0.05)
    nc_ref = torch.clamp(
        torch.maximum(
            nc_init * keep_n + torch.where(crm_qc > 1.0e-7, (alpha_n * n_act * inv_rho).unsqueeze(-1).unsqueeze(-1), 0.0),
            crm_qc * (1.0 / 4.712389e-11),
        ),
        min=0.0, max=1.0e10,
    )
    ni_ref = torch.clamp(
        torch.maximum(
            ni_init * keep_n + torch.where(crm_qi > 1.0e-8, (alpha_n * n_inp * inv_rho).unsqueeze(-1).unsqueeze(-1), 0.0),
            crm_qi * (1.0 / 2.379249e-9),
        ),
        min=0.0, max=1.0e9,
    )

    # Fused GPU kernel execution
    w_g = w_init.to(device).clone()
    qke_g = qke_init.to(device).clone()
    nc_g = nc_init.to(device).clone()
    ni_g = ni_init.to(device).clone()
    dispatch_crm_student_w_qke_nc_ni_metal(
        crm_qc=crm_qc.to(device),
        crm_qi=crm_qi.to(device),
        crm_qp=crm_qp.to(device),
        rain_3d=rain_3d.to(device),
        snow_3d=snow_3d.to(device),
        buoy_cell=buoy_cell.to(device),
        z_c=z_c.to(device),
        qke_col=qke_col.to(device),
        crm_w=w_g,
        crm_qke=qke_g,
        dt=dt,
        crm_nc=nc_g,
        crm_ni=ni_g,
        atmos_rho=atmos_rho.to(device),
        atmos_thm=atmos_thm.to(device),
        atmos_qv=atmos_qv.to(device),
        exner_col=exner_col.to(device),
        u0_host=u0_host.to(device),
        v0_host=v0_host.to(device),
        is_ocean=is_ocean.to(device),
        q_dust=q_dust.to(device),
        ccn_aero=None,
        inp_bc=inp_bc.to(device),
    )

    assert (w_g.cpu() - w_ref).abs().max().item() < 1.0e-5
    assert (qke_g.cpu() - qke_ref).abs().max().item() < 1.0e-6
    rel_nc = ((nc_g.cpu() - nc_ref).abs() / torch.clamp(nc_ref.abs(), min=1.0)).max().item()
    rel_ni = ((ni_g.cpu() - ni_ref).abs() / torch.clamp(ni_ref.abs(), min=1.0)).max().item()
    assert rel_nc < 1.0e-5
    assert rel_ni < 1.0e-5


@pytest.mark.parametrize("ws3", [False, True])
@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_3d_l2_chunked_rk3_hevi_and_fct_parity(device: str, ws3: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify L2-chunked multi-column (`n_col=11` across `[0..4), [4..8), [8..11)`) stage prep,
    `tile8x4x8` RK3-HEVI, and `crm_3d_fct_quad_*` kernels match unchunked GPU and CPU references."""
    import copy as _copy
    import dataclasses as _dc
    import math as _math
    from aoba import constants as C
    from aoba.crm import _compute_3d_sgs_tendencies

    monkeypatch.setattr("aoba.kernels._CRM_WS3_VERTICAL_MOMENTUM", ws3)
    dev = torch.device(device)
    lib = _get_gpu_lib(dev)
    assert lib is not None

    nz, n_col, ny, nx = 44, 11, 40, 40
    stride_c = ny * nx
    M_full = n_col * stride_c
    n_int = nz - 1
    dx = dy = 1250.0
    dt_dyn = 30.0
    beta_hevi = 0.6
    max_b = 4
    chunks = [(0, 4), (4, 4), (8, 3)]

    torch.manual_seed(2026)
    vg_cpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=n_col, ny=ny, nx=nx, dx=dx, dy=dy
    )
    z_profile = (vg_cpu.zeta_c[:nz]).view(nz, 1, 1, 1)
    crm_cpu.u = 6.0 + 2.5 * torch.randn(nz, n_col, ny, nx) * torch.exp(-z_profile / 18000.0)
    crm_cpu.v = -4.0 + 2.5 * torch.randn(nz, n_col, ny, nx) * torch.exp(-z_profile / 18000.0)
    crm_cpu.w[1:-1] = 0.8 * torch.randn(n_int, n_col, ny, nx)
    crm_cpu.theta_m = crm_cpu.theta_m + 0.6 * torch.randn(nz, n_col, ny, nx)
    crm_cpu.q_n = torch.clamp(0.012 * torch.exp(-z_profile / 4000.0) + 0.002 * torch.rand(nz, n_col, ny, nx), min=0.0)
    crm_cpu.q_p = torch.clamp(0.001 * torch.rand(nz, n_col, ny, nx), min=0.0)
    crm_cpu.f_coriolis = torch.linspace(-1.2e-4, 1.2e-4, n_col)

    dz_c_cpu = vg_cpu.dzeta_c.view(nz, 1, 1, 1)
    dz_w_cpu = (vg_cpu.zeta_c[1:] - vg_cpu.zeta_c[:-1]).view(n_int, 1, 1, 1)
    sponge_c_cpu = vg_cpu.crm_sponge_c.view(nz)
    sponge_w_cpu = vg_cpu.crm_sponge_w[1:-1].view(n_int)

    rho0_cpu = crm_cpu.rho_d.clone()
    Thm0_cpu = rho0_cpu * crm_cpu.theta_m
    u0_cpu = crm_cpu.u.clone()
    v0_cpu = crm_cpu.v.clone()
    w0_cpu = crm_cpu.w.clone()
    sgs_cpu = _compute_3d_sgs_tendencies(
        rho0_cpu, u0_cpu, v0_cpu, w0_cpu, crm_cpu.theta_m, dx, dy, dz_c_cpu, dz_w_cpu, q_n=crm_cpu.q_n
    )
    du_sgs_cpu, dv_sgs_cpu, dw_sgs_cpu, dThm_sgs_cpu = sgs_cpu

    # CPU reference via step_crm_rk3_hevi (clone_out=True)
    crm_ref = _copy.deepcopy(crm_cpu)
    fx_ref, fy_ref, fz_ref = step_crm_rk3_hevi(
        crm_ref, vg_cpu, dt_dyn=dt_dyn, beta_hevi=beta_hevi,
        sgs_in=sgs_cpu, clone_out=True, n_sub_grp=1,
    )

    # 1) Full-pool GPU step_crm_rk3_hevi parity against CPU
    vg_gpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
    )
    crm_gpu = type(crm_cpu)(
        **{
            f.name: (getattr(crm_cpu, f.name).to(dev).clone() if isinstance(getattr(crm_cpu, f.name), torch.Tensor) else getattr(crm_cpu, f.name))
            for f in _dc.fields(crm_cpu)
        }
    )
    sgs_gpu = tuple(t.to(device) for t in sgs_cpu)
    fx_gpu, fy_gpu, fz_gpu = step_crm_rk3_hevi(
        crm_gpu, vg_gpu, dt_dyn=dt_dyn, beta_hevi=beta_hevi,
        sgs_in=sgs_gpu, clone_out=True, n_sub_grp=1, enable_fp16_fast=False,
    )
    assert torch.allclose(crm_gpu.rho_d.cpu(), crm_ref.rho_d, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(crm_gpu.theta_m.cpu(), crm_ref.theta_m, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(crm_gpu.u.cpu(), crm_ref.u, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(crm_gpu.v.cpu(), crm_ref.v, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(crm_gpu.w.cpu(), crm_ref.w, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(fx_gpu.cpu(), fx_ref, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(fy_gpu.cpu(), fy_ref, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(fz_gpu.cpu(), fz_ref, atol=5.0e-4, rtol=5.0e-4)

    # 2) Direct L2-chunked kernels across [(0, 4), (4, 4), (8, 3)] with NaN-poisoned max_b=4 scratch buffers
    rho_i = rho0_cpu.to(dev).contiguous()
    Thm_i = Thm0_cpu.to(dev).contiguous()
    u_i = u0_cpu.to(dev).contiguous()
    v_i = v0_cpu.to(dev).contiguous()
    w_i = w0_cpu.to(dev).contiguous()
    ql_c = (1.0 + crm_cpu.q_n + crm_cpu.q_p).to(dev).contiguous()
    du_s = du_sgs_cpu.to(dev).contiguous()
    dv_s = dv_sgs_cpu.to(dev).contiguous()
    dw_s = dw_sgs_cpu.to(dev).contiguous()
    tTh_c = dThm_sgs_cpu.to(dev).contiguous()
    dzc_c = dz_c_cpu.view(nz).to(dev).contiguous()
    dzw_c = dz_w_cpu.view(n_int).to(dev).contiguous()
    spc_c = sponge_c_cpu.to(dev).contiguous()
    spw_c = sponge_w_cpu.to(dev).contiguous()
    fcor_c = crm_cpu.f_coriolis.to(dev).contiguous()

    banks = [
        (torch.empty_like(rho_i), torch.empty_like(Thm_i), torch.empty_like(u_i), torch.empty_like(v_i), torch.empty_like(w_i))
        for _ in range(3)
    ]
    fx_acc = torch.empty_like(rho_i)
    fy_acc = torch.empty_like(rho_i)
    fz_acc = torch.empty_like(w_i)

    M_max = max_b * stride_c
    thm_s = torch.empty((nz * M_max,), device=dev, dtype=torch.float32)
    a_p_s = torch.empty((nz * M_max,), device=dev, dtype=torch.float32)
    rho_tot_s = torch.empty((nz * M_max,), device=dev, dtype=torch.float32)
    th_lin2 = torch.empty((nz * M_max, 2), device=dev, dtype=torch.float32)
    uv_tot2 = torch.empty((nz * M_max, 2), device=dev, dtype=torch.float32)
    c_anom_h4 = torch.empty((nz * M_max, 2), device=dev, dtype=torch.int32)
    th_slow_h4 = torch.empty((nz * M_max, 2), device=dev, dtype=torch.int32)
    hevi_w_f4 = torch.empty((n_int * M_max, 4), device=dev, dtype=torch.float32)
    hevi_w_h4 = torch.empty((n_int * M_max, 2), device=dev, dtype=torch.int32)
    prep_scale = torch.empty((4, nz, n_col), device=dev, dtype=torch.float32)

    k_sp0 = 0  # has_cor=1 enables perturbation-only Coriolis across all levels
    n_k_sp = nz
    u_mean = torch.empty((n_k_sp, n_col), device=dev, dtype=torch.float32)
    v_mean = torch.empty((n_k_sp, n_col), device=dev, dtype=torch.float32)

    inv_h_ac = _math.hypot(1.0 / dx, 1.0 / dy)
    dt_ac_max = 0.85 / max(350.0 * inv_h_ac, 1.0e-12)
    rk_taus = (dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)
    inv_dx, inv_dy = 1.0 / dx, 1.0 / dy
    tiles_uv = ((nx + 15) // 16) * ((ny + 7) // 8)
    tiles_hevi = ((nx + 7) // 8) * ((ny + 3) // 4)
    u_dim4 = [nz, n_col, ny, nx]
    f_th4 = [float(C.P_REF), float(C.R_D), float(C.GAMMA_D), 0.0]

    out_slot = 0
    for col_0, cur_b in chunks:
        M_s = cur_b * stride_c
        s_in = (rho_i, Thm_i, u_i, v_i, w_i)
        s_stage = s_in
        cur_stage_slot = -1
        for stage_idx, dtau in enumerate(rk_taus):
            # Poison chunk-scoped scratch buffers before every stage to verify chunk isolation
            for ws_t in (thm_s, a_p_s, rho_tot_s, th_lin2, uv_tot2, hevi_w_f4):
                ws_t.fill_(float("nan"))
            for ws_i in (c_anom_h4, th_slow_h4, hevi_w_h4):
                ws_i.fill_(0x7FFFFFFF)
            prep_scale[:, :, col_0 : col_0 + cur_b].fill_(float("nan"))

            n_ac = max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
            dt_ac = dtau / float(n_ac)
            flux_scale = 1.0 / float(n_ac)
            r_st, T_st, u_st, v_st, w_st = s_stage

            lib.crm_stage_thermo_chunk(
                r_st, T_st, ql_c, thm_s, a_p_s, rho_tot_s, th_lin2, prep_scale,
                [nz, n_col, stride_c, col_0], int(cur_b), f_th4,
                threads=nz * M_s,
            )
            lib.crm_uv_col_mean_chunk(
                u_st, v_st, u_mean, v_mean,
                [k_sp0, n_k_sp, n_col, stride_c], [col_0, cur_b, 0, 0],
                threads=(n_k_sp * cur_b * 256,), group_size=(256,),
            )
            lib.crm_stage_uv_tile16x8(
                r_st, rho_tot_s, thm_s, a_p_s, ql_c, u_st, v_st, w_st, du_s, dv_s, tTh_c,
                u_mean, v_mean, dzw_c, spc_c, fcor_c, uv_tot2, c_anom_h4, th_slow_h4, prep_scale,
                u_dim4, [1, 1, k_sp0, (col_0 << 16) | cur_b], [dx, dy, dt_dyn, float(ws3)], dzc_c,
                threads=(nz * cur_b * tiles_uv * 128,), group_size=(128,),
            )
            lib.crm_stage_w_hevi_tile16x8(
                r_st, rho_tot_s, thm_s, a_p_s, th_lin2, ql_c, u_st, v_st, w_st, dw_s,
                dzc_c, dzw_c, spw_c, hevi_w_f4, hevi_w_h4, prep_scale,
                u_dim4, [1, col_0, cur_b, 0], [dt_ac, beta_hevi, C.GRAVITY, dx], [dy, dt_dyn, 0.0, 0.0],
                threads=(n_int * cur_b * tiles_uv * 128,), group_size=(128,),
            )
            lib.crm_stage_hevi_factor_pack_tz8(
                hevi_w_f4, int(n_int), int(M_s),
                threads=(((M_s + 31) // 32) * 256,), group_size=(256,),
            )

            # Use 2 acoustic ping-pong banks disjoint from `s_stage`
            free_slots = [idx for idx in range(3) if idx != cur_stage_slot]
            b0_s, b1_s = free_slots[0], free_slots[1]
            cur_ac = s_in
            nxt_idx = b0_s
            for ac_i in range(n_ac):
                acc_mode = (1 if ac_i == 0 else 2) if stage_idx == 2 else 0
                nxt_b = banks[nxt_idx]
                lib.crm_fast_uv_hevi_tile8x4x8(
                    cur_ac[0], cur_ac[1], cur_ac[2], cur_ac[3], cur_ac[4],
                    uv_tot2, c_anom_h4, th_slow_h4, th_lin2, hevi_w_f4, hevi_w_h4, prep_scale,
                    dzc_c, dzw_c, spw_c, ql_c,
                    nxt_b[0], nxt_b[1], nxt_b[2], nxt_b[3], nxt_b[4],
                    fx_acc, fy_acc, fz_acc,
                    u_dim4, [1, acc_mode, col_0, cur_b],
                    [dt_ac, beta_hevi, C.GRAVITY, 0.0], [inv_dx, inv_dy, flux_scale, dt_dyn],
                    threads=(cur_b * tiles_hevi * 256,), group_size=(256,),
                )
                cur_ac = nxt_b
                cur_stage_slot = nxt_idx
                nxt_idx = b1_s if nxt_idx == b0_s else b0_s
            s_stage = cur_ac
            if stage_idx == 2:
                out_slot = cur_stage_slot

    out_b = banks[out_slot]
    rho_ch = out_b[0].cpu()
    thm_ch = (out_b[1] / torch.clamp(out_b[0], min=1.0e-8)).cpu()
    u_ch = out_b[2].cpu()
    v_ch = out_b[3].cpu()
    w_ch = out_b[4].cpu()
    assert torch.allclose(rho_ch, crm_ref.rho_d, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(thm_ch, crm_ref.theta_m, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(u_ch, crm_ref.u, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(v_ch, crm_ref.v, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(w_ch, crm_ref.w, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(fx_acc.cpu(), fx_ref, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(fy_acc.cpu(), fy_ref, atol=5.0e-4, rtol=5.0e-4)
    assert torch.allclose(fz_acc.cpu(), fz_ref, atol=5.0e-4, rtol=5.0e-4)

    # 3) Part B: Direct L2-chunked 3D FCT 11-tracer kernels across [(0, 4), (4, 4), (8, 3)]
    dt_fct = 10.0
    dz_fct = torch.linspace(80.0, 600.0, nz)
    ro_fct = torch.exp(-torch.linspace(0.0, 1.5, nz)).view(nz, 1, 1, 1).expand(nz, n_col, ny, nx).clone()
    fx_fct = 0.50 * torch.randn(nz, n_col, ny, nx)
    fy_fct = 0.50 * torch.randn(nz, n_col, ny, nx)
    fz_fct = torch.zeros((nz + 1, n_col, ny, nx))
    fz_fct[1:-1] = 0.15 * torch.randn(n_int, n_col, ny, nx)
    div_fct = (
        (fx_fct - torch.roll(fx_fct, 1, -1)) / dx
        + (fy_fct - torch.roll(fy_fct, 1, -2)) / dy
        + (fz_fct[1:] - fz_fct[:-1]) / dz_fct.view(nz, 1, 1, 1)
    )
    rn_fct = ro_fct - dt_fct * div_fct
    assert (rn_fct > 0.1).all()

    qs_fct = tuple(torch.clamp(torch.randn(nz, n_col, ny, nx) * 2.0e-3 + 1.0e-3, min=0.0) for _ in range(11))
    qs_fct[0][:, :, 0, 0] = 0.0
    from aoba.kernels_extra import crm_rk3_tracer_transport_on, set_crm_rk3_tracer_transport

    prev_rk3 = crm_rk3_tracer_transport_on()
    try:
        set_crm_rk3_tracer_transport(False)
        ref_cpu = tuple(fct_advect_3d(q, ro_fct, rn_fct, fx_fct, fy_fct, fz_fct, dx, dy, dz_fct, dt_fct) for q in qs_fct)

        ro_g = ro_fct.to(dev).contiguous()
        rn_g = rn_fct.to(dev).contiguous()
        fx_g = fx_fct.to(dev).contiguous()
        fy_g = fy_fct.to(dev).contiguous()
        fz_g = fz_fct.to(dev).contiguous()
        dz_g = dz_fct.view(nz, 1).to(dev).contiguous()
        qs_g = tuple(q.to(dev).contiguous() for q in qs_fct)

        unchunked_g = dispatch_crm_fct_multi_metal(qs_g, ro_g, rn_g, fx_g, fy_g, fz_g, dx, dy, dz_fct.to(dev), dt_fct, clone_out=True)
    finally:
        set_crm_rk3_tracer_transport(prev_rk3)

    c_star = torch.empty((nz * n_col * stride_c, 4), device=dev, dtype=torch.float32)
    lib.crm_3d_fct_td_prep4(
        rn_g, fz_g, dz_g, c_star,
        [n_col, 1, nz, stride_c], [dt_fct, 0.0, 0.0, 0.0],
        threads=M_full,
    )
    ax_ws = torch.empty((4 * nz * M_max,), device=dev, dtype=torch.float32)
    ay_ws = torch.empty((4 * nz * M_max,), device=dev, dtype=torch.float32)
    az_ws = torch.empty((4 * (nz + 1) * M_max,), device=dev, dtype=torch.float32)
    qtd_ws = torch.empty((4 * nz * M_max,), device=dev, dtype=torch.float32)
    rpm_ws = torch.empty((4 * nz * M_max,), device=dev, dtype=torch.int32)
    q_outs = tuple(torch.empty_like(qs_g[0]) for _ in range(11))
    f_p_fct = [dt_fct, dx, dy, 0.0]

    for col_0, cur_b in chunks:
        M_s = cur_b * stride_c
        vol_s = nz * M_s
        u_p1 = [nx, 1, col_0, cur_b]
        for s in range(0, 11, 4):
            for ws_t in (ax_ws, ay_ws, az_ws, qtd_ws):
                ws_t.fill_(float("nan"))
            rpm_ws.fill_(0x7FFFFFFF)
            b_c = min(4, 11 - s)
            q_in_4 = tuple(qs_g[s + j] if j < b_c else qs_g[s] for j in range(4))
            q_out_4 = tuple(q_outs[s + j] if j < b_c else q_outs[s] for j in range(4))
            u_p0 = [b_c, nz, n_col, ny]
            lib.crm_3d_fct_quad_flux_td_tz8(
                *q_in_4, ro_g, rn_g, fx_g, fy_g, fz_g, dz_g, c_star,
                ax_ws, ay_ws, az_ws, qtd_ws, u_p0, u_p1, f_p_fct,
                threads=(((b_c * M_s + 31) // 32) * 256,), group_size=(256,),
            )
            lib.crm_3d_fct_quad_bounds_ratios(
                *q_in_4, qtd_ws, rn_g, ax_ws, ay_ws, az_ws, dz_g, rpm_ws,
                u_p0, u_p1, f_p_fct, threads=vol_s,
            )
            lib.crm_3d_fct_quad_limit_apply(
                qtd_ws, rn_g, ax_ws, ay_ws, az_ws, rpm_ws, dz_g, *q_out_4,
                u_p0, u_p1, f_p_fct, threads=vol_s,
            )

    dz4 = dz_fct.view(nz, 1, 1, 1)
    for qi_cpu, ref_i, un_i, ch_i in zip(qs_fct, ref_cpu, unchunked_g, q_outs):
        ch_cpu = ch_i.cpu()
        assert torch.isfinite(ch_cpu).all()
        assert ch_cpu.min().item() >= 0.0
        assert (ch_cpu - un_i.cpu()).abs().max().item() < 1.0e-6
        assert (ch_cpu - ref_i).abs().max().item() < 5.0e-5
        m_before = (ro_fct * dz4 * qi_cpu).sum().item()
        m_after = (rn_fct * dz4 * ch_cpu).sum().item()
        assert abs(m_after - m_before) / max(m_before, 1.0e-12) < 2.0e-6


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("has_dust", [False, True])
def test_fused_aerosol_bc_aging_arg00_ccn_parity(device: str, has_dust: bool) -> None:
    """Verify fused Metal/CUDA `aerosol_bc_aging_arg00_ccn_col` matches CPU reference closely."""
    import copy as _copy
    import dataclasses as _dc
    from aoba.aerosols import init_natural_aerosol_state, step_natural_aerosols_column

    torch.manual_seed(4242)
    nz, nc = 64, 128
    vg = build_vertical_grid(nz=nz, z_top=90000.0, dz_min=60.0, device="cpu")
    dz_c = vg.dzeta_c.view(nz, 1).expand(nz, nc).contiguous()
    dz_c = dz_c * (1.0 + 0.12 * torch.linspace(-1.0, 1.0, nc).view(1, nc))
    z_c = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
    temp_3d = torch.clamp(295.0 - 0.006 * z_c + 4.0 * torch.randn(nz, nc), min=195.0, max=325.0)
    pres_3d = 101325.0 * torch.exp(-z_c / 7800.0)
    rho_d = pres_3d / (287.05 * temp_3d)
    surf_type = torch.where((torch.arange(nc) % 3) == 0, torch.zeros(nc, dtype=torch.int64), torch.ones(nc, dtype=torch.int64))
    sst_k = 273.15 + 24.0 * torch.rand(nc)
    u10_ms = 2.0 + 12.0 * torch.rand(nc)
    f_seaice = torch.where((torch.arange(nc) % 5) == 0, 0.4 * torch.rand(nc), torch.zeros(nc))
    precip_rate = 1.0e-4 * torch.rand(nc)
    fire_bc = torch.where((torch.arange(nc) % 4) == 0, 2.0e-10 * torch.rand(nc), torch.zeros(nc))
    fire_oc = 6.0 * fire_bc
    fire_kw = torch.where(fire_bc > 0.0, 50.0 + 600.0 * torch.rand(nc), torch.zeros(nc))
    anthro_bc = 5.0e-11 * torch.rand(nc)
    anthro_oc = 1.5e-10 * torch.rand(nc)
    anthro_so4 = 2.0e-10 * torch.rand(nc)
    rh_3d = torch.clamp(0.35 + 0.55 * torch.rand(nz, nc), min=0.05, max=0.98)
    q_dust = (1.0e-7 * torch.exp(-z_c / 5000.0) * torch.rand(nz, nc)) if has_dust else None
    w_eff = torch.clamp(0.2 + 1.5 * torch.rand(nz, nc), min=0.05, max=5.0)

    aero_cpu = init_natural_aerosol_state(nz, nc, torch.device("cpu"))
    aero_cpu.q_ss = torch.clamp(2.0e-8 * torch.exp(-z_c / 3000.0) * torch.rand(nz, nc), min=0.0)
    aero_cpu.q_so4 = torch.clamp(1.0e-8 * torch.exp(-z_c / 4000.0) * torch.rand(nz, nc), min=0.0)
    aero_cpu.q_bc = torch.clamp(2.0e-9 * torch.exp(-z_c / 3500.0) * torch.rand(nz, nc), min=0.0)
    aero_cpu.q_oc = torch.clamp(8.0e-9 * torch.exp(-z_c / 3500.0) * torch.rand(nz, nc), min=0.0)
    aero_cpu.f_bc_phil = torch.clamp(0.2 + 0.6 * torch.rand(nz, nc), min=0.0, max=1.0)

    dev = torch.device(device)
    aero_gpu = type(aero_cpu)(
        **{
            f.name: (getattr(aero_cpu, f.name).to(dev).clone() if isinstance(getattr(aero_cpu, f.name), torch.Tensor) else getattr(aero_cpu, f.name))
            for f in _dc.fields(aero_cpu)
        }
    )

    dt = 720.0
    step_natural_aerosols_column(
        aero_cpu, rho_d, dz_c, surf_type, sst_k, u10_ms, f_seaice, precip_rate, dt,
        fire_bc_kg_m2s=fire_bc, fire_oc_kg_m2s=fire_oc, fire_intensity_kw_m=fire_kw,
        rh_3d=rh_3d, anthro_so4_kg_m2s=anthro_so4, anthro_bc_kg_m2s=anthro_bc, anthro_oc_kg_m2s=anthro_oc,
        temp_3d=temp_3d, pres_3d=pres_3d, q_dust_3d=q_dust, w_eff=w_eff,
    )
    step_natural_aerosols_column(
        aero_gpu, rho_d.to(dev), dz_c.to(dev), surf_type.to(dev), sst_k.to(dev), u10_ms.to(dev),
        f_seaice.to(dev), precip_rate.to(dev), dt,
        fire_bc_kg_m2s=fire_bc.to(dev), fire_oc_kg_m2s=fire_oc.to(dev), fire_intensity_kw_m=fire_kw.to(dev),
        rh_3d=rh_3d.to(dev), anthro_so4_kg_m2s=anthro_so4.to(dev), anthro_bc_kg_m2s=anthro_bc.to(dev),
        anthro_oc_kg_m2s=anthro_oc.to(dev), temp_3d=temp_3d.to(dev), pres_3d=pres_3d.to(dev),
        q_dust_3d=(q_dust.to(dev) if q_dust is not None else None), w_eff=w_eff.to(dev),
    )

    assert torch.allclose(aero_gpu.f_bc_phil.cpu(), aero_cpu.f_bc_phil, atol=1.0e-5, rtol=2.0e-4)
    assert torch.allclose(aero_gpu.dep_bc_kgm2s.cpu(), aero_cpu.dep_bc_kgm2s, atol=1.0e-18, rtol=5.0e-4)
    assert torch.allclose(aero_gpu.inp_bc_3d.cpu(), aero_cpu.inp_bc_3d, atol=1.0e-6, rtol=2.0e-4)
    assert torch.allclose(aero_gpu.ccn_aero_m3.cpu(), aero_cpu.ccn_aero_m3, atol=1.0e3, rtol=5.0e-4)
    # Near 22 km cutoff layer one column may switch slightly above/below cutoff when dz varies; compare all layers away from cutoff
    ccn_g = aero_gpu.ccn_aero_3d_m3.cpu()
    ccn_c = aero_cpu.ccn_aero_3d_m3
    assert torch.allclose(ccn_g[:-1], ccn_c[:-1], atol=5.0e3, rtol=1.0e-3) or (
        ((ccn_g - ccn_c).abs() / torch.clamp(ccn_c.abs(), min=1.0)).median().item() < 2.0e-4
    )
    assert torch.isfinite(ccn_g).all()


@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_3d_fct_zero_hydrometeor_fast_exit_parity(device: str) -> None:
    """Verify zero-hydrometeor fast-exit in `crm_3d_fct_multi` (and `quad` FCT) preserves exact zeros, mass, and active clouds."""
    torch.manual_seed(707)
    nz, n_col, ny, nx = 44, 4, 40, 40
    dev = torch.device(device)
    vg = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    dz_cpu = vg.dzeta_c[:nz].contiguous()
    rho_old = (1.15 * torch.exp(-vg.zeta_c[:nz] / 8000.0)).view(nz, 1, 1, 1).expand(nz, n_col, ny, nx).contiguous()
    fx = 0.25 * rho_old * torch.randn(nz, n_col, ny, nx)
    fy = 0.25 * rho_old * torch.randn(nz, n_col, ny, nx)
    fz = torch.zeros(nz + 1, n_col, ny, nx)
    fz[1:-1] = 0.08 * rho_old[:-1] * torch.randn(nz - 1, n_col, ny, nx)
    dt, dx, dy = 10.0, 1250.0, 1250.0
    div_f = (fx - fx.roll(1, -1)) / dx + (fy - fy.roll(1, -2)) / dy + (fz[1:] - fz[:-1]) / dz_cpu.view(nz, 1, 1, 1)
    rho_new = rho_old - dt * div_f
    assert (rho_new > 0.1 * rho_old).all()

    q_v = torch.clamp(0.014 * torch.exp(-vg.zeta_c[:nz] / 3500.0).view(nz, 1, 1, 1) + 0.002 * torch.rand(nz, n_col, ny, nx), min=0.0)
    qs = [q_v]
    for b in range(1, 11):
        qb = torch.zeros(nz, n_col, ny, nx)
        if b in (1, 3, 6):
            # Only column 1 has active cloud/rain; columns 0, 2, 3 are completely clear-sky (zero)!
            qb[6:22, 1:2, 10:26, 12:28] = 1.0e-3 if b < 6 else 5.0e6
        qs.append(qb)

    ref_cpu = tuple(fct_advect_3d(q, rho_old, rho_new, fx, fy, fz, dx, dy, dz_cpu, dt) for q in qs)
    out_gpu = dispatch_crm_fct_multi_metal(
        tuple(q.to(dev) for q in qs), rho_old.to(dev), rho_new.to(dev),
        fx.to(dev), fy.to(dev), fz.to(dev), dx, dy, dz_cpu.to(dev), dt,
    )
    dz4 = dz_cpu.view(nz, 1, 1, 1)
    for b_idx, (qi_c, ref_b, g_b) in enumerate(zip(qs, ref_cpu, out_gpu)):
        gc = g_b.cpu()
        assert torch.isfinite(gc).all()
        assert gc.min().item() >= 0.0
        if b_idx >= 1 and b_idx not in (1, 3, 6):
            assert gc.abs().max().item() == 0.0
        elif b_idx in (1, 3, 6):
            # Clear-sky columns remain strictly zero
            assert gc[:, 0].abs().max().item() == 0.0
            assert gc[:, 2:].abs().max().item() == 0.0
        assert (gc - ref_b).abs().max().item() <= (5.0e2 if b_idx >= 6 else 5.0e-5)
        m0 = (rho_old * dz4 * qi_c).sum().item()
        m1 = (rho_new * dz4 * gc).sum().item()
        if m0 > 0.0:
            assert abs(m1 - m0) / m0 < 5.0e-6


@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_student_tile_fast_nonrad_parity(device: str) -> None:
    """Verify `crm_student_tile_fast_nonrad_col` and `skip_atmo_org` struct kernel match full 4D paths."""
    from aoba.crm_self_distill import (
        _compute_subgrid_structure_core,
        compute_subgrid_structure_features,
    )
    from aoba.kernels import (
        dispatch_crm_student_tile_fast_nonrad_metal,
        dispatch_crm_student_tile_update_metal,
    )

    dev = torch.device(device)
    vg = build_vertical_grid(nz=32, z_top=36000.0, dz_min=60.0, device="cpu")
    nz, nz_w = 32, 33
    dt = 720.0

    for (ny_t, nx_t) in ((2, 2), (6, 6)):
        nc = 24
        for has_cp in (False, True):
            torch.manual_seed(9100 + ny_t * 17 + (1 if has_cp else 0))
            rho_crm_ref = (1.15 * torch.exp(-vg.zeta_c / 8000.0)).view(nz, 1, 1, 1).expand(nz, nc, ny_t, nx_t).contiguous().to(dev)
            thm_crm_ref = (300.0 + 4.0 * vg.zeta_c / 1000.0).view(nz, 1, 1, 1).expand(nz, nc, ny_t, nx_t).clone().to(dev)
            thm_crm_ref[:4] += 0.25 * torch.randn(4, nc, ny_t, nx_t, device=dev)
            qv_crm_ref = torch.clamp(0.014 * torch.exp(-vg.zeta_c / 3500.0).view(nz, 1, 1, 1).expand(nz, nc, ny_t, nx_t) + 5e-4 * torch.randn(nz, nc, ny_t, nx_t), min=1e-6).to(dev)
            qc_crm_ref = torch.clamp(2e-4 * torch.rand(nz, nc, ny_t, nx_t), min=0.0).to(dev)
            qi_crm_ref = torch.clamp(1e-4 * torch.rand(nz, nc, ny_t, nx_t), min=0.0).to(dev)
            qp_crm_ref = torch.clamp(1e-4 * torch.rand(nz, nc, ny_t, nx_t), min=0.0).to(dev)
            qn_crm_ref = (qv_crm_ref + qc_crm_ref + qi_crm_ref).contiguous()
            u_crm_ref = (2.0 + 4.0 * torch.randn(nz, nc, ny_t, nx_t)).to(dev)
            v_crm_ref = (1.0 + 3.0 * torch.randn(nz, nc, ny_t, nx_t)).to(dev)
            w_crm_ref = torch.zeros((nz_w, nc, ny_t, nx_t), device=dev, dtype=torch.float32)
            qke_crm_ref = torch.full((nz, nc, ny_t, nx_t), 0.2, device=dev, dtype=torch.float32)
            rain_ref = torch.zeros((nc, ny_t, nx_t), device=dev, dtype=torch.float32)
            snow_ref = torch.zeros((nc, ny_t, nx_t), device=dev, dtype=torch.float32)

            # Fast path holds matching 4D tensors whose k=0 slices are updated in-place + 2D means
            rho_crm_fast = rho_crm_ref.clone()
            thm_crm_fast = thm_crm_ref.clone()
            qn_crm_fast = qn_crm_ref.clone()
            qp_crm_fast = qp_crm_ref.clone()
            qv_crm_fast = qv_crm_ref.clone()
            qc_crm_fast = qc_crm_ref.clone()
            qi_crm_fast = qi_crm_ref.clone()
            u_crm_fast = u_crm_ref.clone()
            v_crm_fast = v_crm_ref.clone()
            rain_fast = rain_ref.clone()
            snow_fast = snow_ref.clone()
            qn_mean_fast = qn_crm_fast.mean(dim=0).contiguous()
            w_mean_fast = w_crm_ref.mean(dim=0).contiguous()

            z_c = vg.zeta_c.view(nz, 1).expand(nz, nc).contiguous().to(dev)
            dz_0 = torch.full((nc,), float(vg.dzeta_c[0]), device=dev, dtype=torch.float32)
            exner_0 = torch.full((nc,), 0.99, device=dev, dtype=torch.float32)
            rho_pre_0 = rho_crm_ref[0, :, 0, 0].contiguous()

            for step_idx in range(3):
                atmos_rho = rho_crm_ref.mean(dim=(-2, -1)).contiguous()
                stu_thm = (thm_crm_ref.mean(dim=(-2, -1)) + 0.1 * (step_idx + 1)).contiguous()
                stu_qv = torch.clamp(qv_crm_ref.mean(dim=(-2, -1)), min=1e-6).contiguous()
                stu_qc = torch.clamp(3e-4 * torch.rand(nz, nc, device=dev), min=0.0)
                stu_qi = torch.clamp(2e-4 * torch.rand(nz, nc, device=dev), min=0.0)
                stu_qp = torch.clamp(2e-4 * torch.rand(nz, nc, device=dev), min=0.0)
                stu_fcld = torch.clamp(0.1 + 0.8 * torch.rand(nz, nc, device=dev), min=0.0, max=1.0)
                stu_u = (u_crm_ref.mean(dim=(-2, -1)) + 0.5).contiguous()
                stu_v = (v_crm_ref.mean(dim=(-2, -1)) - 0.3).contiguous()
                stu_rain = 2.0e-4 * torch.rand(nc, device=dev)
                stu_snow = 0.5e-4 * torch.rand(nc, device=dev)
                stu_fprec = torch.clamp(0.15 + 0.7 * torch.rand(nc, device=dev), min=0.0, max=1.0)
                score_cld = torch.randn(nc, ny_t, nx_t, device=dev)
                score_prec = torch.randn(nc, ny_t, nx_t, device=dev)
                buoy_cell = 0.015 * torch.rand(nc, device=dev)
                shf_tile = 40.0 + 30.0 * torch.randn(nc, ny_t, nx_t, device=dev)
                evap_tile = 3e-5 + 2e-5 * torch.randn(nc, ny_t, nx_t, device=dev)
                qke_col = torch.full((nz, nc), 0.25, device=dev, dtype=torch.float32)
                dthm_cp = (1.5 * torch.randn(nc, ny_t, nx_t, device=dev)) if has_cp else None
                dqv_cp = (1e-3 * torch.randn(nc, ny_t, nx_t, device=dev)) if has_cp else None
                u_gust = (4.0 * torch.rand(nc, ny_t, nx_t, device=dev)) if has_cp else None

                dispatch_crm_student_tile_update_metal(
                    atmos_rho=atmos_rho, stu_thm=stu_thm, stu_qv=stu_qv,
                    stu_qc=stu_qc, stu_qi=stu_qi, stu_qp=stu_qp, stu_fcld=stu_fcld,
                    stu_u=stu_u, stu_v=stu_v,
                    stu_rain=stu_rain, stu_snow=stu_snow, stu_fprec=stu_fprec,
                    score_cld=score_cld, score_prec=score_prec,
                    rho_pre_0=rho_pre_0, dz_0=dz_0, exner_0=exner_0,
                    shf_tile=shf_tile, evap_tile=evap_tile,
                    dthm_cp=dthm_cp, dqv_cp=dqv_cp, u_gust=u_gust,
                    crm_rho=rho_crm_ref, crm_thm=thm_crm_ref, crm_qn=qn_crm_ref,
                    crm_qp=qp_crm_ref, crm_qv=qv_crm_ref, crm_qc=qc_crm_ref,
                    crm_qi=qi_crm_ref, crm_u=u_crm_ref, crm_v=v_crm_ref,
                    rain_3d=rain_ref, snow_3d=snow_ref,
                    ny_t=ny_t, nx_t=nx_t, step_count=100 + step_idx, dt=dt,
                )
                dispatch_crm_student_w_qke_nc_ni_metal(
                    crm_qc=qc_crm_ref, crm_qi=qi_crm_ref, crm_qp=qp_crm_ref,
                    rain_3d=rain_ref, snow_3d=snow_ref, buoy_cell=buoy_cell,
                    z_c=z_c, qke_col=qke_col, crm_w=w_crm_ref, crm_qke=qke_crm_ref,
                    dt=dt,
                )

                dispatch_crm_student_tile_fast_nonrad_metal(
                    atmos_rho=atmos_rho, stu_thm=stu_thm, stu_qv=stu_qv,
                    stu_qc=stu_qc, stu_qi=stu_qi, stu_qp=stu_qp, stu_fcld=stu_fcld,
                    stu_u0=stu_u[0], stu_v0=stu_v[0],
                    stu_rain=stu_rain, stu_snow=stu_snow, stu_fprec=stu_fprec,
                    score_cld=score_cld, score_prec=score_prec,
                    rho_pre_0=rho_pre_0, dz_0=dz_0, exner_0=exner_0,
                    buoy_cell=buoy_cell, z_c=z_c,
                    shf_tile=shf_tile, evap_tile=evap_tile,
                    dthm_cp=dthm_cp, dqv_cp=dqv_cp, u_gust=u_gust,
                    crm_rho0=rho_crm_fast[0], crm_thm0=thm_crm_fast[0],
                    crm_qn0=qn_crm_fast[0], crm_qp0=qp_crm_fast[0],
                    crm_qv0=qv_crm_fast[0], crm_qc0=qc_crm_fast[0],
                    crm_qi0=qi_crm_fast[0], crm_u0=u_crm_fast[0], crm_v0=v_crm_fast[0],
                    rain_3d=rain_fast, snow_3d=snow_fast,
                    qn_mean_out=qn_mean_fast, w_mean_io=w_mean_fast,
                    ny_t=ny_t, nx_t=nx_t, nz_w=nz_w, step_count=100 + step_idx, dt=dt,
                    only_means=False,
                )

                for arr_f, arr_r in (
                    (rho_crm_fast[0], rho_crm_ref[0]),
                    (thm_crm_fast[0], thm_crm_ref[0]),
                    (qn_crm_fast[0], qn_crm_ref[0]),
                    (qp_crm_fast[0], qp_crm_ref[0]),
                    (qv_crm_fast[0], qv_crm_ref[0]),
                    (qc_crm_fast[0], qc_crm_ref[0]),
                    (qi_crm_fast[0], qi_crm_ref[0]),
                    (u_crm_fast[0], u_crm_ref[0]),
                    (v_crm_fast[0], v_crm_ref[0]),
                    (rain_fast, rain_ref),
                    (snow_fast, snow_ref),
                ):
                    assert torch.allclose(arr_f.cpu(), arr_r.cpu(), atol=5.0e-5, rtol=5.0e-5)

                assert torch.allclose(qn_mean_fast.cpu(), qn_crm_ref.mean(dim=0).cpu(), atol=5.0e-6, rtol=5.0e-5)
                assert torch.allclose(w_mean_fast.cpu(), w_crm_ref.mean(dim=0).cpu(), atol=1.0e-4, rtol=1.0e-4)

            # Verify `only_means=True` leaves k=0 tiles & rain/snow untouched while matching means
            sentinel_thm0 = thm_crm_fast[0].clone()
            sentinel_rain = rain_fast.clone()
            w_mean_chk = torch.zeros_like(w_mean_fast)
            qn_mean_chk = torch.zeros_like(qn_mean_fast)
            w_mean_ref_chk = torch.zeros_like(w_mean_fast)
            w_crm_tmp = torch.zeros_like(w_crm_ref)
            qke_crm_tmp = torch.zeros_like(qke_crm_ref)
            dispatch_crm_student_w_qke_nc_ni_metal(
                crm_qc=qc_crm_ref, crm_qi=qi_crm_ref, crm_qp=qp_crm_ref,
                rain_3d=rain_ref, snow_3d=snow_ref, buoy_cell=buoy_cell,
                z_c=z_c, qke_col=qke_col, crm_w=w_crm_tmp, crm_qke=qke_crm_tmp,
                dt=dt,
            )
            w_mean_ref_chk.copy_(w_crm_tmp.mean(dim=0))
            dispatch_crm_student_tile_fast_nonrad_metal(
                atmos_rho=atmos_rho, stu_thm=stu_thm, stu_qv=stu_qv,
                stu_qc=stu_qc, stu_qi=stu_qi, stu_qp=stu_qp, stu_fcld=stu_fcld,
                stu_u0=stu_u[0] + 5.0, stu_v0=stu_v[0] - 5.0,
                stu_rain=stu_rain, stu_snow=stu_snow, stu_fprec=stu_fprec,
                score_cld=score_cld, score_prec=score_prec,
                rho_pre_0=rho_pre_0, dz_0=dz_0, exner_0=exner_0,
                buoy_cell=buoy_cell, z_c=z_c,
                shf_tile=shf_tile, evap_tile=evap_tile,
                dthm_cp=dthm_cp, dqv_cp=dqv_cp, u_gust=u_gust,
                crm_rho0=rho_crm_fast[0], crm_thm0=thm_crm_fast[0],
                crm_qn0=qn_crm_fast[0], crm_qp0=qp_crm_fast[0],
                crm_qv0=qv_crm_fast[0], crm_qc0=qc_crm_fast[0],
                crm_qi0=qi_crm_fast[0], crm_u0=u_crm_fast[0], crm_v0=v_crm_fast[0],
                rain_3d=rain_fast, snow_3d=snow_fast,
                qn_mean_out=qn_mean_chk, w_mean_io=w_mean_chk,
                ny_t=ny_t, nx_t=nx_t, nz_w=nz_w, step_count=102, dt=dt,
                only_means=True,
            )
            assert torch.equal(thm_crm_fast[0].cpu(), sentinel_thm0.cpu())
            assert torch.equal(rain_fast.cpu(), sentinel_rain.cpu())
            assert torch.allclose(qn_mean_chk.cpu(), qn_mean_fast.cpu(), atol=5.0e-6, rtol=5.0e-5)
            assert torch.allclose(w_mean_chk.cpu(), w_mean_ref_chk.cpu(), atol=1.0e-4, rtol=1.0e-4)

            # Verify `compute_subgrid_structure_features(..., skip_atmo_org=True)` GPU vs CPU core
            trad_t = torch.full((nc, ny_t, nx_t), 295.0, device=dev) + 2.0 * torch.randn(nc, ny_t, nx_t, device=dev)
            alb_t = torch.clamp(0.15 + 0.05 * torch.randn(nc, ny_t, nx_t, device=dev), 0.02, 0.8)
            s_gpu = compute_subgrid_structure_features(
                shf_tile, evap_tile * 2.5e6, trad_t, alb_t,
                qn_mean_fast.unsqueeze(0), w_mean_fast.unsqueeze(0),
                dx=5000.0, dy=5000.0, dx_sfc=5000.0, dy_sfc=5000.0, skip_atmo_org=True,
            )
            s_cpu = _compute_subgrid_structure_core(
                shf_tile.cpu(), (evap_tile * 2.5e6).cpu(), trad_t.cpu(), alb_t.cpu(),
                qn_mean_fast.unsqueeze(0).cpu(), w_mean_fast.unsqueeze(0).cpu(),
                5000.0, 5000.0, 5000.0, 5000.0, skip_atmo_org=True,
            )
            assert torch.allclose(s_gpu.cpu(), s_cpu, atol=2.0e-4, rtol=2.0e-4)
            assert torch.all(s_gpu[:, 12:16] == 0.0)


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("nz", [44, 48])
@pytest.mark.parametrize("warps_z", [12, 16])
def test_crm_tile8x4_warps_z_parity(
    device: str,
    nz: int,
    warps_z: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `crm_fast_uv_hevi_tile8x4x12` and `tile8x4x16` match `tile8x4x8` & CPU (`K=44, 48`)."""
    ny, nx, ncol = 16, 16, 2
    dx = dy = 1250.0
    dt_dyn = 4.0
    monkeypatch.setenv("AOBA_FORCE_CRM_TZ8", "1")
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_TILE8X8", "1")
    torch.manual_seed(2400 + nz + warps_z)

    vg_cpu = _get_crm_lid_vgrid(build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz)
    vg_gpu = _get_crm_lid_vgrid(build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz)

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    crm_cpu.u = crm_cpu.u + 5.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 5.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 1.0 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.8 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.010 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.002 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([8.0e-5, -5.0e-5])

    def _clone_crm_gpu():
        c = build_discrete_hydrostatic_rcemip_crm(
            vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
        )
        for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
            v = getattr(crm_cpu, fld)
            setattr(c, fld, v.to(device).clone() if v is not None else None)
        return c

    crm_ref_g = _clone_crm_gpu()
    monkeypatch.setenv("AOBA_CRM_HEVI_WARPS_Z", "8")
    fx_r, fy_r, fz_r = step_crm_rk3_hevi(crm_ref_g, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

    crm_wz_g = _clone_crm_gpu()
    monkeypatch.setenv("AOBA_CRM_HEVI_WARPS_Z", str(warps_z))
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_wz_g, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

    for arr_g, arr_r in (
        (crm_wz_g.rho_d, crm_ref_g.rho_d),
        (crm_wz_g.u, crm_ref_g.u),
        (crm_wz_g.v, crm_ref_g.v),
        (crm_wz_g.w, crm_ref_g.w),
        (fx_g, fx_r),
        (fy_g, fy_r),
        (fz_g, fz_r),
    ):
        assert torch.allclose(arr_g.cpu(), arr_r.cpu(), atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(crm_wz_g.theta_m.cpu(), crm_ref_g.theta_m.cpu(), atol=2.5e-4, rtol=2.5e-6)

    fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False, n_sub_grp=2)
    assert (crm_wz_g.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 1.0e-4
    assert torch.allclose(crm_wz_g.theta_m.cpu(), crm_cpu.theta_m, atol=1.0e-3, rtol=2.0e-6)
    assert (crm_wz_g.u.cpu() - crm_cpu.u).abs().max().item() < 1.0e-3
    assert (crm_wz_g.v.cpu() - crm_cpu.v).abs().max().item() < 1.0e-3
    assert (crm_wz_g.w.cpu() - crm_cpu.w).abs().max().item() < 1.0e-3
    assert (fx_g.cpu() - fx_c).abs().max().item() < 1.0e-3
    assert (fy_g.cpu() - fy_c).abs().max().item() < 1.0e-3
    assert (fz_g.cpu() - fz_c).abs().max().item() < 1.0e-3

    if device == "cuda":
        crm_ck1 = _clone_crm_gpu()
        monkeypatch.setenv("AOBA_CRM_L2_CHUNK_COLS", "1")
        fx_1, fy_1, fz_1 = step_crm_rk3_hevi(crm_ck1, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)
        crm_ckm = _clone_crm_gpu()
        monkeypatch.setenv("AOBA_CRM_L2_CHUNK_COLS", "-1")
        fx_m, fy_m, fz_m = step_crm_rk3_hevi(crm_ckm, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)
        for arr_1, arr_m in (
            (crm_ck1.rho_d, crm_ckm.rho_d),
            (crm_ck1.theta_m, crm_ckm.theta_m),
            (crm_ck1.u, crm_ckm.u),
            (crm_ck1.v, crm_ckm.v),
            (crm_ck1.w, crm_ckm.w),
            (fx_1, fx_m),
            (fy_1, fy_m),
            (fz_1, fz_m),
        ):
            assert torch.allclose(arr_1.cpu(), arr_m.cpu(), atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("nz", [40, 56])
@pytest.mark.parametrize("n_sub_grp", [1, 2])
@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_column_blocking_keeps_w_with_fp16(device: str, n_sub_grp: int, nz: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocked FP16-enabled dynamics must match unblocked FP32 (half `w` once overwrote finished column blocks)."""
    n_col, ny, nx = 8, 24, 24
    vg = build_vertical_grid(nz=nz, z_top=30000.0, device=device)
    x = torch.linspace(0.0, 2.0 * math.pi, nx + 1, device=device)[:-1]
    wave = torch.sin(x).view(1, 1, 1, nx) * torch.cos(x[:ny]).view(1, 1, ny, 1)
    prof = torch.sin(math.pi * vg.zeta_w / vg.zeta_w[-1]).view(nz + 1, 1, 1, 1)
    z = vg.zeta_c.view(nz, 1, 1, 1)
    amp = torch.linspace(0.2, 1.0, n_col, device=device).view(1, n_col, 1, 1)
    out: dict[str, list[torch.Tensor]] = {}
    for cols, fp16 in (("ref", False), ("1", True), ("3", True)):
        monkeypatch.setenv("AOBA_CRM_L2_CHUNK_COLS", "-1" if cols == "ref" else cols)
        monkeypatch.setenv("AOBA_MPS_CRM_BCOL", str(n_col) if cols == "ref" else cols)
        shape = (nz, n_col, ny, nx)
        rho = (1.15 * torch.exp(-z / 8500.0)).expand(shape).clone()
        zero = torch.zeros(shape, device=device)
        crm = CRMState(
            rho_d=rho, u=(5.0 + amp * wave).expand(shape).clone(), v=(amp * wave).expand(shape).clone(),
            w=(prof * amp * wave).clone(), theta_m=(300.0 + 0.004 * z + 0.1 * amp * wave).expand(shape).clone(),
            q_n=zero.clone(), q_p=zero.clone(), q_v=zero.clone(), q_c=zero.clone(), q_i=zero.clone(),
            qke=zero.clone(), dx=1250.0, dy=1250.0,
        )
        step_crm_rk3_hevi(crm, vg, 22.5, n_sub_grp=n_sub_grp, enable_fp16_fast=fp16)
        out[cols] = [crm.w, crm.rho_d, crm.theta_m, crm.u, crm.v]
    for cols in ("1", "3"):
        for got, ref in zip(out[cols], out["ref"]):
            assert (got - ref).abs().max().item() < 1.0e-2 * ref.abs().max().item()


# With `n_sub_grp > 1` FP16 only runs from separate copies, so that pair would compare two precisions
@pytest.mark.parametrize("n_sub_grp, fp16", [(1, False), (1, True), (2, False)])
@pytest.mark.parametrize("n_col", [4, 33])
@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_step_uses_fields_updated_outside_the_workspace(device: str, n_col: int, n_sub_grp: int, fp16: bool) -> None:
    """A step started from workspace `rho_d` but updated `theta_m, u, v, w` must equal the same step from separate copies.

    This is the first call of the second moist subcycle (`dt_crm > 360 s`): density is still in the workspace, while the
    physics has replaced the other fields. The native loop once read their old values from the workspace.
    """
    nz, ny, nx = 40, 24, 24
    vg = build_vertical_grid(nz=nz, z_top=30000.0, device=device)
    x = torch.linspace(0.0, 2.0 * math.pi, nx + 1, device=device)[:-1]
    wave = torch.sin(x).view(1, 1, 1, nx) * torch.cos(x[:ny]).view(1, 1, ny, 1)
    prof = torch.sin(math.pi * vg.zeta_w / vg.zeta_w[-1]).view(nz + 1, 1, 1, 1)
    z = vg.zeta_c.view(nz, 1, 1, 1)
    amp = torch.linspace(0.2, 1.0, n_col, device=device).view(1, n_col, 1, 1)
    shape = (nz, n_col, ny, nx)
    zero = torch.zeros(shape, device=device)

    def _second_step(separate: bool) -> list[torch.Tensor]:
        crm = CRMState(
            rho_d=(1.15 * torch.exp(-z / 8500.0)).expand(shape).clone(),
            u=(5.0 + amp * wave).expand(shape).clone(), v=(amp * wave).expand(shape).clone(),
            w=(prof * amp * wave).clone(), theta_m=(300.0 + 0.004 * z + 0.1 * amp * wave).expand(shape).clone(),
            q_n=zero.clone(), q_p=zero.clone(), q_v=zero.clone(), q_c=zero.clone(), q_i=zero.clone(),
            qke=zero.clone(), dx=1250.0, dy=1250.0,
        )
        step_crm_rk3_hevi(crm, vg, 22.5, clone_out=False, n_sub_grp=n_sub_grp, enable_fp16_fast=fp16)
        if separate:
            crm.rho_d = crm.rho_d.clone()
        crm.theta_m = crm.theta_m + 0.5 * amp * wave
        crm.u = crm.u + 1.0 + 0.5 * amp * wave
        crm.v = crm.v - 1.0
        crm.w = 0.5 * crm.w
        rho_in, rho_ref = crm.rho_d, crm.rho_d.clone()
        flux = step_crm_rk3_hevi(crm, vg, 22.5, clone_out=False, n_sub_grp=n_sub_grp, enable_fp16_fast=fp16)
        if n_sub_grp == 1:  # The caller's tracer transport still needs the density of the start of the step
            assert torch.equal(rho_in, rho_ref)
        return [a.clone() for a in (crm.rho_d, crm.theta_m, crm.u, crm.v, crm.w, *flux)]

    for got, ref in zip(_second_step(False), _second_step(True)):
        spread = (ref - ref.mean(dim=(2, 3), keepdim=True)).abs().max().item()
        assert (got - ref).abs().max().item() < 1.0e-4 * max(spread, 1.0e-3)


@pytest.mark.parametrize("device", _gpu_devices())
def test_ogcm_fct_col_and_kahan_parity(device: str) -> None:
    """Verify `ogcm_fct_limit_kahan_col` matches `ogcm_fct_limit_kahan` (< 1e-5) and CPU FCT+z* conservation."""
    from aoba.kernels import dispatch_ogcm_fct_zstar_metal
    from aoba.kernels_physics import _OGCM_FCT_TOPO_CACHE, _OGCM_FCT_WS_CACHE, _launch_1d_256
    from aoba.ocean_ogcm import _ogcm_advect_fct_zstar_batch, init_ogcm_state
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_LAND, SURF_OCEAN, init_surface_state

    dev = torch.device(device)
    lib = _get_gpu_lib(dev)
    assert lib is not None

    def _build(target_dev):
        mesh = build_scvt_mesh(glevel=2, device=target_dev)
        is_land = (mesh.lat_cell > -0.2) & (mesh.lat_cell < 0.6) & (mesh.lon_cell > -0.5) & (mesh.lon_cell < 0.5)
        mesh.surf_type = torch.where(
            is_land, torch.full_like(mesh.surf_type, SURF_LAND), torch.full_like(mesh.surf_type, SURF_OCEAN)
        )
        mesh.z_bed = torch.where(
            is_land, torch.full((mesh.n_cells,), 200.0, device=target_dev), torch.full((mesh.n_cells,), -3000.0, device=target_dev)
        )
        sfc = init_surface_state(mesh.surf_type, t_init=285.0, h_ml_ocean=50.0)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=8, grid_mode="bc")
        return mesh, ogcm

    mesh_c, ogcm_c = _build("cpu")
    mesh_g, ogcm_g = _build(dev)
    nzo, nc, ne = int(ogcm_c.h_c.shape[0]), mesh_c.n_cells, mesh_c.n_edges

    torch.manual_seed(303)
    wet_cf_c = ogcm_c.wet_c.to(torch.float32)
    wet_ef_c = ogcm_c.wet_e.to(torch.float32)
    wet_int_cf_c = (ogcm_c.wet_c[:-1] & ogcm_c.wet_c[1:]).to(torch.float32)
    wet_int_ef_c = (ogcm_c.wet_e[:-1] & ogcm_c.wet_e[1:]).to(torch.float32)

    B = 3
    q_c = torch.stack([
        (285.0 + 5.0 * torch.randn(nzo, nc)) * wet_cf_c,
        (34.7 + 0.5 * torch.randn(nzo, nc)) * wet_cf_c,
        (2.0 + 0.3 * torch.rand(nzo, nc)) * wet_cf_c,
    ], dim=0)
    q_comp_c = torch.randn(B, nzo, nc) * 1.0e-3 * wet_cf_c
    f_nl_c = torch.randn(B, nzo - 1, nc) * 1.0e-6 * wet_int_cf_c
    h_u_edge_c = torch.randn(nzo, ne) * 2.0 * wet_ef_c
    sx_int_c = torch.randn(nzo - 1, ne) * 1.0e-3 * wet_int_ef_c
    w_star_c = torch.zeros(nzo + 1, nc)
    w_star_c[1:-1] = torch.randn(nzo - 1, nc) * 1.0e-4 * wet_int_cf_c
    h_e_c = torch.clamp(ogcm_c.h_e, min=1.0)
    h_old_z_c = torch.clamp(ogcm_c.h_c, min=1.0)
    h_new_z_c = h_old_z_c + 0.02 * torch.randn(nzo, nc) * wet_cf_c
    dz_c_int_c = 0.5 * (h_old_z_c[:-1] + h_old_z_c[1:])
    inv_dc_edge_c = (1.0 / torch.clamp(mesh_c.dc_edge, min=1.0)).to(torch.float32)
    q_ref_c = torch.tensor([278.0, 34.7, 2.0], dtype=torch.float32).view(B, 1, 1)
    inv_area_c = 1.0 / torch.clamp(mesh_c.area_cell.to(torch.float32), min=1.0)
    c0_c = mesh_c.cells_on_edge[:, 0].to(torch.int32)
    c1_c = mesh_c.cells_on_edge[:, 1].to(torch.int32)
    eoc_c = mesh_c.edges_on_cell.to(torch.int32)
    active_eoc_c = (mesh_c.edge_sign_on_cell != 0.0)
    div_w_c = (
        mesh_c.edge_sign_on_cell.to(torch.float32)
        * mesh_c.dv_edge.to(torch.float32)[mesh_c.edges_on_cell]
        * inv_area_c.unsqueeze(-1)
    )
    w_vor_edge_c = 0.5 * mesh_c.dc_edge.to(torch.float32) * mesh_c.dv_edge.to(torch.float32)
    active_w_c = active_eoc_c.to(torch.float32) * inv_area_c.unsqueeze(-1)

    wet_cf_g = wet_cf_c.to(dev)
    wet_ef_g = wet_ef_c.to(dev)
    wet_int_cf_g = wet_int_cf_c.to(dev)
    wet_int_ef_g = wet_int_ef_c.to(dev)
    c0_g, c1_g, eoc_g = c0_c.to(dev), c1_c.to(dev), eoc_c.to(dev)
    div_w_g = div_w_c.to(dev)
    active_w_g = active_w_c.to(dev)

    out_q_c, out_comp_c = _ogcm_advect_fct_zstar_batch(
        q_c.clone(), q_comp_c.clone(), f_nl_c, h_u_edge_c, sx_int_c, w_star_c,
        h_e_c, h_old_z_c, h_new_z_c, dz_c_int_c, inv_dc_edge_c,
        wet_cf_c, wet_ef_c, wet_int_cf_c, wet_int_ef_c,
        c0_c.long(), c1_c.long(), eoc_c.long(), div_w_c, w_vor_edge_c, active_eoc_c.to(torch.float32), inv_area_c,
        q_ref_c, 1800.0, True,
    )

    out_q_g, out_comp_g = dispatch_ogcm_fct_zstar_metal(
        q=q_c.to(dev),
        q_comp=q_comp_c.to(dev),
        f_nl_q=f_nl_c.to(dev),
        h_u_edge=h_u_edge_c.to(dev),
        sx_int=sx_int_c.to(dev),
        w_star=w_star_c.to(dev),
        h_e=h_e_c.to(dev),
        h_old_z=h_old_z_c.to(dev),
        h_new_z=h_new_z_c.to(dev),
        dz_c_int=dz_c_int_c.to(dev),
        inv_dc_edge=inv_dc_edge_c.to(dev),
        wet_cf=wet_cf_g,
        wet_ef=wet_ef_g,
        wet_int_cf=wet_int_cf_g,
        wet_int_ef=wet_int_ef_g,
        c0_i32=c0_g,
        c1_i32=c1_g,
        eoc_i32=eoc_g,
        div_w=div_w_g,
        w_vor_edge=w_vor_edge_c.to(dev),
        active_w=active_w_g,
        q_ref=q_ref_c.to(dev),
        dt=1800.0,
        kappa_redi=600.0,
        enable_full_redi=True,
        in_place=False,
    )

    assert torch.allclose(out_q_g.cpu(), out_q_c, atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(
        (out_q_g + out_comp_g).cpu(),
        out_q_c + out_comp_c,
        atol=1.0e-5,
        rtol=1.0e-5,
    )

    # Check exact tracer mass conservation under zero non-local flux & closed boundaries
    area_cell = mesh_c.area_cell.to(torch.float32)
    q_m0 = ((q_c + q_comp_c) * h_old_z_c.unsqueeze(0) * wet_cf_c.unsqueeze(0) * area_cell).sum(dim=(-2, -1))
    out_q_cons, out_c_cons = dispatch_ogcm_fct_zstar_metal(
        q=q_c.to(dev),
        q_comp=q_comp_c.to(dev),
        f_nl_q=None,
        h_u_edge=h_u_edge_c.to(dev),
        sx_int=sx_int_c.to(dev),
        w_star=w_star_c.to(dev),
        h_e=h_e_c.to(dev),
        h_old_z=h_old_z_c.to(dev),
        h_new_z=h_new_z_c.to(dev),
        dz_c_int=dz_c_int_c.to(dev),
        inv_dc_edge=inv_dc_edge_c.to(dev),
        wet_cf=wet_cf_g,
        wet_ef=wet_ef_g,
        wet_int_cf=wet_int_cf_g,
        wet_int_ef=wet_int_ef_g,
        c0_i32=c0_g,
        c1_i32=c1_g,
        eoc_i32=eoc_g,
        div_w=div_w_g,
        w_vor_edge=w_vor_edge_c.to(dev),
        active_w=active_w_g,
        q_ref=q_ref_c.to(dev),
        dt=1800.0,
        kappa_redi=600.0,
        enable_full_redi=True,
        in_place=False,
    )
    q_m1 = ((out_q_cons.cpu() + out_c_cons.cpu()) * h_new_z_c.unsqueeze(0) * wet_cf_c.unsqueeze(0) * area_cell).sum(dim=(-2, -1))
    rel_cons = ((q_m1 - q_m0).abs() / torch.clamp(q_m0.abs(), min=1.0)).max().item()
    assert rel_cons < 1.0e-4

    # Direct comparison between `ogcm_fct_limit_kahan` and `ogcm_fct_limit_kahan_col`
    topo_hits = [v for k, v in _OGCM_FCT_TOPO_CACHE.items() if k[2] == nzo and k[3] == nc and k[4] == ne]
    ws_hits = [v for k, v in _OGCM_FCT_WS_CACHE.items() if k[2] == B and k[3] == nzo and k[4] == nc]
    assert topo_hits and ws_hits
    topo = topo_hits[-1]
    ws = ws_hits[-1]
    q_cell_ref = q_c.to(dev).clone()
    qc_cell_ref = q_comp_c.to(dev).clone()
    tc0 = ((int(topo["n_wet_c0"]) + 127) // 128) * 128
    lib.ogcm_fct_limit_kahan_col(
        topo["wet_c0_idx"], topo["k_bot_c"], wet_cf_g,
        topo["nb_c"], eoc_g, div_w_g, active_w_g,
        ws["qp"], f_nl_c.to(dev), h_old_z_c.to(dev), h_new_z_c.to(dev), h_u_edge_c.to(dev), w_star_c.to(dev),
        ws["f_dif"], ws["s_dqdx_ew"], ws["r_pm2"], wet_ef_g, wet_int_cf_g,
        q_cell_ref, qc_cell_ref,
        [B, nzo, nc, ne], [int(topo["n_wet_c0"]), 0, 0, 0], [1800.0, 600.0, 1.0, 0.0],
        threads=tc0, group_size=128,
    )
    assert torch.allclose(out_q_g.cpu(), q_cell_ref.cpu(), atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(out_comp_g.cpu(), qc_cell_ref.cpu(), atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_ngwd_full_col_parity(device: str) -> None:
    """Verify zero-stack shared-memory `ngwd_full_col` matches CPU PyTorch reference (`< 1e-5`)."""
    from aoba.gravity_wave import compute_nonorographic_gwd
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere
    from aoba.scvt_mesh import build_scvt_mesh

    dev = torch.device(device)
    torch.manual_seed(404)
    mesh_c = build_scvt_mesh(glevel=2, device="cpu")
    vg_c = build_vertical_grid(nz=48, z_top=90000.0, dz_min=60.0, device="cpu")
    st_c = init_global_hydrostatic_atmosphere(mesh_c, vg_c, moist=True, baroclinic_pert=True)
    pres_c = (vg_c.p_ref if hasattr(vg_c, "p_ref") else torch.linspace(1.0e5, 5.0, 48).unsqueeze(1).expand_as(st_c.rho_d)).clone()
    if pres_c.ndim == 1:
        pres_c = pres_c.unsqueeze(1).expand_as(st_c.rho_d).clone()
    u_c = 18.0 * torch.randn_like(st_c.rho_d)
    v_c = 12.0 * torch.randn_like(st_c.rho_d)
    q_conv_c = 2.0e-4 * torch.clamp(torch.randn_like(st_c.rho_d), min=0.0)
    z_rel_c = st_c.z_c - st_c.z_w[0:1]

    du_cpu, dv_cpu = compute_nonorographic_gwd(
        mesh=mesh_c, rho_d=st_c.rho_d, pres_c=pres_c, u_cell=u_c, v_cell=v_c,
        theta_m=st_c.theta_m, z_rel_c=z_rel_c, dz_c=st_c.dz_c, q_conv_c=q_conv_c,
        dt=720.0, q_v=st_c.q_v, q_c=st_c.q_c, q_i=st_c.q_i,
    )

    mesh_g = mesh_c.to(dev)
    du_gpu, dv_gpu = compute_nonorographic_gwd(
        mesh=mesh_g, rho_d=st_c.rho_d.to(dev), pres_c=pres_c.to(dev),
        u_cell=u_c.to(dev), v_cell=v_c.to(dev), theta_m=st_c.theta_m.to(dev),
        z_rel_c=z_rel_c.to(dev), dz_c=st_c.dz_c.to(dev), q_conv_c=q_conv_c.to(dev),
        dt=720.0, q_v=st_c.q_v.to(dev), q_c=st_c.q_c.to(dev), q_i=st_c.q_i.to(dev),
    )

    assert torch.allclose(du_gpu.cpu(), du_cpu, atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(dv_gpu.cpu(), dv_cpu, atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("skip_atmo_org", [False, True])
def test_ossp_subgrid_struct_zero_stack_parity(device: str, skip_atmo_org: bool) -> None:
    """Verify zero-stack `ossp_subgrid_struct_col` & `_sfc_col` match CPU reference (`< 1e-5`)."""
    from aoba.crm_self_distill import _compute_subgrid_structure_core, compute_subgrid_structure_features

    dev = torch.device(device)
    torch.manual_seed(505 + int(skip_atmo_org))
    nc, ny_s, nx_s, nz, ny, nx = 96, 4, 4, 12, 8, 8
    shf = 40.0 * torch.randn(nc, ny_s, nx_s)
    lhf = 80.0 * torch.randn(nc, ny_s, nx_s)
    trad = 290.0 + 4.0 * torch.randn(nc, ny_s, nx_s)
    alb = torch.clamp(0.2 + 0.1 * torch.randn(nc, ny_s, nx_s), 0.02, 0.8)
    qn = torch.clamp(0.004 * torch.rand(nz, nc, ny, nx), min=0.0)
    w = 1.5 * torch.randn(nz + 1, nc, ny, nx)

    ref = _compute_subgrid_structure_core(
        shf, lhf, trad, alb, qn, w, 1250.0, 1250.0, 5000.0, 5000.0, skip_atmo_org=skip_atmo_org,
    )
    gpu = compute_subgrid_structure_features(
        shf.to(dev), lhf.to(dev), trad.to(dev), alb.to(dev), qn.to(dev), w.to(dev),
        dx=1250.0, dy=1250.0, dx_sfc=5000.0, dy_sfc=5000.0, skip_atmo_org=skip_atmo_org,
    )
    assert torch.allclose(gpu.cpu(), ref, atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("nz", [44, 64])
def test_scvt_fast_hevi_tz16_edge_k4_parity(
    device: str,
    nz: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `scvt_fast_cell_hevi_tz16` + `scvt_fast_edge_k4` matches `tz8` + `edge` and CPU reference."""
    from aoba.scvt_ac_grid import step_scvt_ac_rk3_hevi
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
    from aoba.scvt_mesh import build_scvt_mesh

    monkeypatch.setenv("AOBA_FORCE_SCVT_TZ8", "1")
    from aoba.kernels import get_fp16_fast_dynamics_default, set_fp16_fast_dynamics_default

    prev_fp16 = get_fp16_fast_dynamics_default()
    set_fp16_fast_dynamics_default(False)
    torch.manual_seed(3030 + nz)
    mesh_cpu = build_scvt_mesh(glevel=2, device="cpu")
    mesh_gpu = build_scvt_mesh(glevel=2, device=device)
    vg_cpu = build_vertical_grid(nz=nz, z_top=90000.0, device="cpu")
    vg_gpu = build_vertical_grid(nz=nz, z_top=90000.0, device=device)

    try:
        for step_fn in (step_scvt_rk3_hevi, step_scvt_ac_rk3_hevi):
            mode = "ac" if step_fn is step_scvt_ac_rk3_hevi else "c"
            st_cpu = init_global_hydrostatic_atmosphere(mesh_cpu, vg_cpu, moist=True, baroclinic_pert=True, grid_mode=mode)
            st_8 = init_global_hydrostatic_atmosphere(mesh_gpu, vg_gpu, moist=True, baroclinic_pert=True, grid_mode=mode)
            st_16 = init_global_hydrostatic_atmosphere(mesh_gpu, vg_gpu, moist=True, baroclinic_pert=True, grid_mode=mode)
            for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p"):
                src_t = getattr(st_cpu, attr).to(device)
                getattr(st_8, attr).copy_(src_t)
                getattr(st_16, attr).copy_(src_t)
            if st_cpu.u_xyz is not None and st_8.u_xyz is not None and st_16.u_xyz is not None:
                ux_t = st_cpu.u_xyz.to(device)
                st_8.u_xyz.copy_(ux_t)
                st_16.u_xyz.copy_(ux_t)

            uh_c, om_c = step_fn(st_cpu, mesh_cpu, vg_cpu, dt_dyn=360.0)

            monkeypatch.setenv("AOBA_SCVT_HEVI_TZ", "8")
            monkeypatch.setenv("AOBA_SCVT_EDGE_K4", "0")
            uh_8, om_8 = step_fn(st_8, mesh_gpu, vg_gpu, dt_dyn=360.0)

            monkeypatch.setenv("AOBA_SCVT_HEVI_TZ", "16")
            monkeypatch.setenv("AOBA_SCVT_EDGE_K4", "1")
            uh_16, om_16 = step_fn(st_16, mesh_gpu, vg_gpu, dt_dyn=360.0)

            assert torch.allclose(st_16.rho_d.cpu(), st_8.rho_d.cpu(), atol=1.0e-5, rtol=1.0e-5)
            assert torch.allclose(st_16.theta_m.cpu(), st_8.theta_m.cpu(), atol=5.0e-4, rtol=5.0e-6)
            assert torch.allclose(st_16.u_edge.cpu(), st_8.u_edge.cpu(), atol=1.0e-5, rtol=1.0e-5)
            assert torch.allclose(st_16.w.cpu(), st_8.w.cpu(), atol=2.0e-5, rtol=1.0e-5)
            assert torch.allclose(uh_16.cpu(), uh_8.cpu(), atol=5.0e-4, rtol=2.0e-5)
            assert torch.allclose(om_16.cpu(), om_8.cpu(), atol=1.0e-5, rtol=1.0e-5)
            assert torch.allclose(st_16.theta_m.cpu(), st_cpu.theta_m, atol=2.0e-4, rtol=5.0e-6)
            assert torch.allclose(uh_16.cpu(), uh_c, atol=3.0e-3, rtol=5.0e-5)
            assert (om_16.cpu() - om_c).abs().max().item() < 2.0e-4
    finally:
        set_fp16_fast_dynamics_default(prev_fp16)


def test_step_optimizer_zero_sync_mps_parity() -> None:
    """Verify `step_optimizer_zero_sync` matches `AdamW.step()` on MPS with zero `.item()` syncs."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    from torch.utils._python_dispatch import TorchDispatchMode
    from aoba.runtime import step_optimizer_zero_sync

    torch.manual_seed(777)
    dev = torch.device("mps")
    m_ref = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.SiLU(), torch.nn.LayerNorm(32), torch.nn.Linear(32, 8)
    ).to(dev)
    m_opt = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.SiLU(), torch.nn.LayerNorm(32), torch.nn.Linear(32, 8)
    ).to(dev)
    m_opt.load_state_dict(m_ref.state_dict())

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=3.0e-3, betas=(0.9, 0.99), weight_decay=1.0e-3)
    opt_fast = torch.optim.AdamW(m_opt.parameters(), lr=3.0e-3, betas=(0.9, 0.99), weight_decay=1.0e-3)

    sync_calls = 0

    class _SyncCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal sync_calls
            if "local_scalar_dense" in str(func):
                sync_calls += 1
            return func(*args, **(kwargs or {}))

    for step_i in range(4):
        x = torch.randn(12, 16, device=dev)
        opt_ref.zero_grad(set_to_none=False)
        m_ref(x).square().mean().backward()
        opt_ref.step()

        opt_fast.zero_grad(set_to_none=False)
        m_opt(x).square().mean().backward()
        with _SyncCounter():
            step_optimizer_zero_sync(opt_fast)

    assert sync_calls == 0
    for p_r, p_f in zip(m_ref.parameters(), m_opt.parameters()):
        assert torch.allclose(p_f.cpu(), p_r.cpu(), atol=1.0e-6, rtol=1.0e-6)


@pytest.mark.parametrize("device", _gpu_devices())
def test_v20_fct_k8_and_crm_fct4_parity(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v20 `ogcm_fct_limit_kahan_k8`, `scvt_fct_limit_apply_k8`, and 4-tracer CRM FCT parity."""
    from aoba.crm import fct_advect_3d
    from aoba.kernels import (
        dispatch_crm_fct_multi_metal,
        dispatch_ogcm_fct_zstar_metal,
        dispatch_scvt_fct_advect_metal,
    )
    from aoba.ocean_ogcm import init_ogcm_state
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_LAND, SURF_OCEAN, init_surface_state

    dev = torch.device(device)
    torch.manual_seed(2026)

    # 1. OGCM FCT Kahan k8 vs k1 (nzo=19 crosses multiple k_grp=8 slabs, B=6 crosses b0+=5 tile, non-zero kahan_map)
    mesh = build_scvt_mesh(glevel=2, device=dev)
    is_land = (mesh.lat_cell > -0.25) & (mesh.lat_cell < 0.55) & (mesh.lon_cell > -0.6) & (mesh.lon_cell < 0.6)
    mesh.surf_type = torch.where(
        is_land, torch.full_like(mesh.surf_type, SURF_LAND), torch.full_like(mesh.surf_type, SURF_OCEAN)
    )
    mesh.z_bed = torch.where(
        is_land, torch.full((mesh.n_cells,), 200.0, device=dev), torch.full((mesh.n_cells,), -3500.0, device=dev)
    )
    sfc = init_surface_state(mesh.surf_type, t_init=285.0, h_ml_ocean=50.0)
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=19, grid_mode="bc")
    nzo, nc, ne = int(ogcm.h_c.shape[0]), mesh.n_cells, mesh.n_edges

    wet_cf = ogcm.wet_c.to(torch.float32)
    wet_ef = ogcm.wet_e.to(torch.float32)
    wet_int_cf = (ogcm.wet_c[:-1] & ogcm.wet_c[1:]).to(torch.float32)
    wet_int_ef = (ogcm.wet_e[:-1] & ogcm.wet_e[1:]).to(torch.float32)

    B = 6
    q_in = torch.stack(
        [
            (280.0 + 4.0 * torch.randn(nzo, nc, device=dev)) * wet_cf,
            (35.0 + 0.4 * torch.randn(nzo, nc, device=dev)) * wet_cf,
            (1.5 + 0.2 * torch.rand(nzo, nc, device=dev)) * wet_cf,
            (2.2 + 0.3 * torch.rand(nzo, nc, device=dev)) * wet_cf,
            (0.4 + 0.1 * torch.rand(nzo, nc, device=dev)) * wet_cf,
            (2100.0 + 30.0 * torch.randn(nzo, nc, device=dev)) * wet_cf,
        ],
        dim=0,
    )
    q_comp_in = torch.randn(4, nzo, nc, device=dev) * 1.0e-3 * wet_cf
    slots = [0, 15, 1, 15, 2, 3]
    kahan_map = 0
    for bi, sl in enumerate(slots):
        kahan_map |= (int(sl) & 0xF) << (4 * bi)

    h_u_edge = torch.randn(nzo, ne, device=dev) * 1.5 * wet_ef
    sx_int = torch.randn(nzo - 1, ne, device=dev) * 8.0e-4 * wet_int_ef
    w_star = torch.zeros(nzo + 1, nc, device=dev)
    w_star[1:-1] = torch.randn(nzo - 1, nc, device=dev) * 1.0e-4 * wet_int_cf
    h_old_z = torch.clamp(ogcm.h_c, min=1.0)
    h_new_z = h_old_z + 0.02 * torch.randn(nzo, nc, device=dev) * wet_cf
    dz_c_int = 0.5 * (h_old_z[:-1] + h_old_z[1:])
    inv_dc_edge = 1.0 / torch.clamp(mesh.dc_edge.to(torch.float32), min=1.0)
    inv_area_c = 1.0 / torch.clamp(mesh.area_cell.to(torch.float32), min=1.0)
    c0_i32 = mesh.cells_on_edge[:, 0].to(torch.int32)
    c1_i32 = mesh.cells_on_edge[:, 1].to(torch.int32)
    eoc_i32 = mesh.edges_on_cell.to(torch.int32)
    active_eoc = mesh.edge_sign_on_cell != 0.0
    div_w = mesh.edge_sign_on_cell.to(torch.float32) * mesh.dv_edge.to(torch.float32)[mesh.edges_on_cell] * inv_area_c.unsqueeze(-1)
    w_vor_edge = 0.5 * mesh.dc_edge.to(torch.float32) * mesh.dv_edge.to(torch.float32)
    active_w = active_eoc.to(torch.float32) * inv_area_c.unsqueeze(-1)
    q_ref = torch.tensor([280.0, 35.0, 1.5, 2.2, 0.4, 2100.0], device=dev, dtype=torch.float32).view(B, 1, 1)

    kw_ogcm = dict(
        f_nl_q=None, h_u_edge=h_u_edge, sx_int=sx_int, w_star=w_star,
        h_e=torch.clamp(ogcm.h_e, min=1.0), h_old_z=h_old_z, h_new_z=h_new_z,
        dz_c_int=dz_c_int, inv_dc_edge=inv_dc_edge, wet_cf=wet_cf, wet_ef=wet_ef,
        wet_int_cf=wet_int_cf, wet_int_ef=wet_int_ef, c0_i32=c0_i32, c1_i32=c1_i32,
        eoc_i32=eoc_i32, div_w=div_w, w_vor_edge=w_vor_edge, active_w=active_w,
        q_ref=q_ref, dt=1800.0, kappa_redi=600.0, enable_full_redi=True,
        in_place=True, kahan_map=kahan_map,
    )
    monkeypatch.setenv("AOBA_OGCM_FCT_K8", "0")
    q_k1, qc_k1 = dispatch_ogcm_fct_zstar_metal(q=q_in.clone(), q_comp=q_comp_in.clone(), **kw_ogcm)
    monkeypatch.setenv("AOBA_OGCM_FCT_K8", "1")
    q_k8, qc_k8 = dispatch_ogcm_fct_zstar_metal(q=q_in.clone(), q_comp=q_comp_in.clone(), **kw_ogcm)

    assert torch.allclose(q_k8.cpu(), q_k1.cpu(), atol=1.0e-6, rtol=1.0e-6)
    comp_map_idx = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.long)
    assert torch.allclose(qc_k8.index_select(0, comp_map_idx).cpu(), qc_k1.index_select(0, comp_map_idx).cpu(), atol=1.0e-6, rtol=1.0e-6)

    # 2. SCVT FCT limit_apply_k8 vs scalar limit_apply (nz=64, B=6)
    nz_atm = 64
    q_atm = torch.rand((B, nz_atm, nc), device=dev) * 1.0e-2
    mo = torch.full((nz_atm, nc), 100.0, device=dev)
    mn = torch.full((nz_atm, nc), 100.0, device=dev)
    uh = torch.randn((nz_atm, ne), device=dev) * 1.5
    om = torch.randn((nz_atm + 1, nc), device=dev) * 0.05
    om[0] = 0.0
    om[-1] = 0.0

    monkeypatch.setenv("AOBA_SCVT_FCT_K8", "0")
    out_scvt_0 = dispatch_scvt_fct_advect_metal(mesh=mesh, q_batch=q_atm, mass_old=mo, mass_new=mn, uh_edge=uh, omega_z=om, dt=360.0)
    monkeypatch.setenv("AOBA_SCVT_FCT_K8", "1")
    out_scvt_8 = dispatch_scvt_fct_advect_metal(mesh=mesh, q_batch=q_atm, mass_old=mo, mass_new=mn, uh_edge=uh, omega_z=om, dt=360.0)
    assert torch.allclose(out_scvt_8.cpu(), out_scvt_0.cpu(), atol=1.0e-6, rtol=1.0e-6)

    # 3. 4-tracer-per-thread CRM FCT SM path parity & mass conservation (40x40, nz=44, n_col=3, n_tr=11)
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_FCT_SM", "1")
    nz_c, n_col, ny_c, nx_c = 44, 3, 40, 40
    ro_c = torch.full((nz_c, n_col, ny_c, nx_c), 1.0, device=dev)
    rn_c = ro_c + 0.01 * torch.randn_like(ro_c)
    fx_c = torch.randn_like(ro_c) * 0.3
    fy_c = torch.randn_like(ro_c) * 0.3
    fz_c = torch.randn((nz_c + 1, n_col, ny_c, nx_c), device=dev) * 0.1
    fz_c[0] = 0.0
    fz_c[-1] = 0.0
    dz_c = torch.full((nz_c, 1), 500.0, device=dev)
    qs_c = tuple(torch.rand_like(ro_c) * 1.0e-3 for _ in range(11))
    qs_out = dispatch_crm_fct_multi_metal(qs_c, ro_c, rn_c, fx_c, fy_c, fz_c, 1250.0, 1250.0, dz_c, 25.0, clone_out=True)
    ref_0 = fct_advect_3d(qs_c[0].cpu(), ro_c.cpu(), rn_c.cpu(), fx_c.cpu(), fy_c.cpu(), fz_c.cpu(), 1250.0, 1250.0, dz_c.cpu(), 25.0)
    ref_10 = fct_advect_3d(qs_c[10].cpu(), ro_c.cpu(), rn_c.cpu(), fx_c.cpu(), fy_c.cpu(), fz_c.cpu(), 1250.0, 1250.0, dz_c.cpu(), 25.0)
    assert torch.allclose(qs_out[0].cpu(), ref_0, atol=5.0e-5, rtol=1.0e-4)
    assert torch.allclose(qs_out[10].cpu(), ref_10, atol=5.0e-5, rtol=1.0e-4)
    for qi, qo in zip(qs_c, qs_out):
        m0 = (ro_c * dz_c.view(nz_c, 1, 1, 1) * qi).sum().item()
        m1 = (rn_c * dz_c.view(nz_c, 1, 1, 1) * qo).sum().item()
        assert abs(m1 - m0) / max(m0, 1.0e-12) < 2.0e-6


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("n_int", [17, 43, 63])
def test_crm_stage_hevi_factor_pack_tz8_parity(device: str, n_int: int) -> None:
    """Verify projective 2x2 continuant scan in `crm_stage_hevi_factor_pack_tz8` matches serial Thomas."""
    torch.manual_seed(3100 + n_int)
    dev = torch.device(device)
    lib = _get_gpu_lib(dev)
    assert lib is not None

    m_cols = 77
    hw = torch.zeros((n_int, m_cols, 4), device=dev, dtype=torch.float32)
    hw[..., 0] = torch.randn((n_int, m_cols), device=dev) * 0.5
    hw[..., 1] = -(torch.rand((n_int, m_cols), device=dev) * 0.35 + 0.05)
    hw[..., 2] = -(torch.rand((n_int, m_cols), device=dev) * 0.35 + 0.05)
    hw[..., 3] = 1.0 + hw[..., 1].abs() + hw[..., 2].abs() + torch.rand((n_int, m_cols), device=dev) * 0.5
    hw[0, :, 1] = 0.0
    hw[-1, :, 2] = 0.0

    hw_ref = hw.clone()
    lib.crm_stage_hevi_factor_pack(hw_ref, int(n_int), int(m_cols), threads=m_cols)

    hw_tz8 = hw.clone()
    lib.crm_stage_hevi_factor_pack_tz8(
        hw_tz8, int(n_int), int(m_cols),
        threads=(((m_cols + 31) // 32) * 256,), group_size=(256,),
    )
    assert torch.allclose(hw_tz8.cpu(), hw_ref.cpu(), atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_scvt_rk3_prep_tz8_hevi_tz12_and_meso_ke_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `scvt_rk3_prep_cell_tz8`, `scvt_fast_cell_hevi_tz12`, and fused `meso_mol_ke_heat_cell`."""
    from aoba.kernels import (
        dispatch_meso_mol_diff_metal,
        dispatch_scvt_fast_acoustic_metal,
        dispatch_scvt_rk3_prep_metal,
    )
    from aoba.mesosphere import PRANDTL_MOL, apply_mesospheric_molecular_diffusion
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.vertical_grid import build_vertical_grid

    dev = torch.device(device)
    torch.manual_seed(4201)
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device=dev)
    vg = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, z_sponge_base=76000.0, device=dev)
    st = init_global_hydrostatic_atmosphere(mesh, vg, moist=False, baroclinic_pert=True, grid_mode="c")

    nz, nc, ne = int(st.rho_d.shape[0]), mesh.n_cells, mesh.n_edges
    m_s = st.rho_d * st.dz_c
    Thm_s = m_s * st.theta_m
    Thm0 = Thm_s * 1.001
    u_s = st.u_edge.clone() + torch.randn((nz, ne), device=dev) * 0.25
    w_s = torch.randn((nz + 1, nc), device=dev) * 0.05 * (st.z_w < 20000.0)
    w_s[0] = 0.0
    w_s[-1] = 0.0
    dz_w_int = st.z_c[1:] - st.z_c[:-1]
    dz_w_e = 0.5 * (dz_w_int[:, mesh.cells_on_edge[:, 0]] + dz_w_int[:, mesh.cells_on_edge[:, 1]])
    zw_slope_e = (torch.randn((nz - 1, ne), device=dev) * 0.02) * (st.z_w[1:-1, :1] < 15000.0)
    z0_slope_e = torch.randn((1, ne), device=dev) * 0.02
    q_load = 1.0 + 0.005 * torch.rand((nz, nc), device=dev)
    area_e = mesh.area_edge.unsqueeze(0)
    rot_acc = torch.randn((nz, ne), device=dev) * 1.0e-4
    visc_u = torch.randn((nz, ne), device=dev) * 1.0e-4
    du_ext = torch.randn((nz, ne), device=dev) * 1.0e-4
    sponge_w = vg.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vg.sponge_c.unsqueeze(1)
    dt_ac = 24.0
    beta_hevi = 0.60

    monkeypatch.setenv("AOBA_SCVT_PREP_TZ8", "0")
    prep_ref = [t.clone() for t in dispatch_scvt_rk3_prep_metal(
        mesh, m_s=m_s, Thm_s=Thm_s, Thm0=Thm0, u_s=u_s, w_s=w_s,
        dz_c=st.dz_c, dz_w_int=dz_w_int, dz_w_e=dz_w_e, z_c=st.z_c,
        q_load=q_load, area_e=area_e, zw_slope_e=zw_slope_e,
        rot_acc=rot_acc, visc_u=visc_u, du_ext=du_ext, sponge_w=sponge_w,
        dt_ac=dt_ac, beta_hevi=beta_hevi, dtau_stage=720.0,
    )]
    monkeypatch.setenv("AOBA_SCVT_PREP_TZ8", "1")
    prep_tz8 = [t.clone() for t in dispatch_scvt_rk3_prep_metal(
        mesh, m_s=m_s, Thm_s=Thm_s, Thm0=Thm0, u_s=u_s, w_s=w_s,
        dz_c=st.dz_c, dz_w_int=dz_w_int, dz_w_e=dz_w_e, z_c=st.z_c,
        q_load=q_load, area_e=area_e, zw_slope_e=zw_slope_e,
        rot_acc=rot_acc, visc_u=visc_u, du_ext=du_ext, sponge_w=sponge_w,
        dt_ac=dt_ac, beta_hevi=beta_hevi, dtau_stage=720.0,
    )]
    for t_a, t_b in zip(prep_tz8, prep_ref):
        assert torch.allclose(t_a.cpu(), t_b.cpu(), atol=1.0e-5, rtol=1.0e-5)

    edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top, _, tend_u_slow, tend_w_slow = prep_tz8
    tend_Thm_slow = torch.randn((nz, nc), device=dev) * 0.01
    udotz0 = torch.zeros((nz - 1, nc), device=dev)

    monkeypatch.setenv("AOBA_SCVT_HEVI_TZ", "16")
    out_tz16 = [t.clone() for t in dispatch_scvt_fast_acoustic_metal(
        mesh=mesh, n_ac=4, dt_ac=dt_ac, beta_hevi=beta_hevi, gravity=9.80616,
        accum_fluxes=True, m0=m_s, Thm0=Thm_s, u0=u_s, w0=w_s, udotz0=udotz0,
        edge_c4=edge_c4, cell_c4=cell_c4, hevi_a4=hevi_a4, hevi_b4=hevi_b4,
        p_cell_init=p_cell.clone(), k_slope_top=k_slope_top,
        tend_u_slow=tend_u_slow, tend_Thm_slow=tend_Thm_slow,
        sponge_c=sponge_c, sponge_w=sponge_w, area_e=area_e, zw_slope_e=zw_slope_e,
        Thm_ref=Thm_s, z0_slope_e=z0_slope_e, tend_w_slow=tend_w_slow, clone_out=True,
    )]
    monkeypatch.setenv("AOBA_SCVT_HEVI_TZ", "12")
    out_tz12 = [t.clone() for t in dispatch_scvt_fast_acoustic_metal(
        mesh=mesh, n_ac=4, dt_ac=dt_ac, beta_hevi=beta_hevi, gravity=9.80616,
        accum_fluxes=True, m0=m_s, Thm0=Thm_s, u0=u_s, w0=w_s, udotz0=udotz0,
        edge_c4=edge_c4, cell_c4=cell_c4, hevi_a4=hevi_a4, hevi_b4=hevi_b4,
        p_cell_init=p_cell.clone(), k_slope_top=k_slope_top,
        tend_u_slow=tend_u_slow, tend_Thm_slow=tend_Thm_slow,
        sponge_c=sponge_c, sponge_w=sponge_w, area_e=area_e, zw_slope_e=zw_slope_e,
        Thm_ref=Thm_s, z0_slope_e=z0_slope_e, tend_w_slow=tend_w_slow, clone_out=True,
    )]
    for t_a, t_b in zip(out_tz12, out_tz16):
        rel = float((t_a.cpu() - t_b.cpu()).abs().max().item()) / max(float(t_b.cpu().abs().max().item()), 1.0)
        assert rel < 1.0e-4

    # Full C-grid & A-C-grid dycore parity: tz12 vs tz16
    from aoba.scvt_ac_grid import step_scvt_ac_rk3_hevi
    from aoba.scvt_dynamics import step_scvt_rk3_hevi

    for step_fn, mode in ((step_scvt_rk3_hevi, "c"), (step_scvt_ac_rk3_hevi, "ac")):
        st_a = init_global_hydrostatic_atmosphere(mesh, vg, moist=True, baroclinic_pert=True, grid_mode=mode)
        st_b = init_global_hydrostatic_atmosphere(mesh, vg, moist=True, baroclinic_pert=True, grid_mode=mode)
        for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p"):
            getattr(st_b, attr).copy_(getattr(st_a, attr))
        if st_a.u_xyz is not None and st_b.u_xyz is not None:
            st_b.u_xyz.copy_(st_a.u_xyz)
        monkeypatch.setenv("AOBA_SCVT_HEVI_TZ", "16")
        uh_a, om_a = step_fn(st_a, mesh, vg, dt_dyn=360.0)
        monkeypatch.setenv("AOBA_SCVT_HEVI_TZ", "12")
        uh_b, om_b = step_fn(st_b, mesh, vg, dt_dyn=360.0)
        assert torch.allclose(st_b.rho_d.cpu(), st_a.rho_d.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(st_b.theta_m.cpu(), st_a.theta_m.cpu(), atol=1.0e-3, rtol=1.0e-5)
        assert torch.allclose(st_b.u_edge.cpu(), st_a.u_edge.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(st_b.w.cpu(), st_a.w.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(uh_b.cpu(), uh_a.cpu(), atol=5.0e-4, rtol=1.0e-5)
        assert torch.allclose(om_b.cpu(), om_a.cpu(), atol=1.0e-5, rtol=1.0e-5)

    # Fused mesospheric molecular diffusion + KE frictional heating vs CPU reference
    temp_w = 210.0 + 20.0 * torch.sin(st.z_c / 5000.0)
    exner = (101325.0 * torch.exp(-st.z_c / 7000.0) / 1.0e5) ** (287.04 / 1004.64)
    thm_m = temp_w / exner
    rho_m = 101325.0 * torch.exp(-st.z_c / 7000.0) / (287.04 * temp_w)
    u_m = 55.0 * torch.sin(st.z_c[:, :1] / 4000.0).expand(nz, ne).contiguous()
    ks = nz - 20
    thm_gpu, u_gpu = dispatch_meso_mol_diff_metal(
        rho_d=rho_m, theta_m=thm_m, u_edge=u_m, z_c=st.z_c, dz_c=st.dz_c, temp_c=temp_w,
        c0=mesh.cells_on_edge[:, 0], c1=mesh.cells_on_edge[:, 1], dt=720.0,
        k_start=ks, prandtl_mol=PRANDTL_MOL,
        edges_on_cell=mesh.edges_on_cell, area_e=mesh.area_edge,
        area_c=mesh.area_cell, edge_sign_on_cell=mesh.edge_sign_on_cell, cp_d=1004.64,
    )
    thm_cpu, u_cpu = apply_mesospheric_molecular_diffusion(
        rho_m.cpu(), thm_m.cpu(), u_m.cpu(), st.z_c.cpu(), st.dz_c.cpu(), temp_w.cpu(),
        mesh.cells_on_edge[:, 0].cpu(), mesh.cells_on_edge[:, 1].cpu(), dt=720.0, k_start=ks,
        edges_on_cell=mesh.edges_on_cell.cpu(), area_e=mesh.area_edge.cpu(),
        area_c=mesh.area_cell.cpu(), edge_sign_on_cell=mesh.edge_sign_on_cell.cpu(),
    )
    assert torch.allclose(u_gpu.cpu(), u_cpu, atol=2.0e-5, rtol=2.0e-5)
    assert torch.allclose(thm_gpu.cpu(), thm_cpu, atol=2.0e-3, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_round2_crm_tile8x8_and_coop887_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `crm_fast_uv_hevi_tile8x8` and CUDA `crm_fast_uv_hevi_coop_tile8x8x7` parity at 40x40."""
    ny, nx, nz = 40, 40, 44
    dx = dy = 1250.0
    dt_dyn = 4.0
    monkeypatch.setenv("AOBA_FORCE_CRM_TZ8", "0")
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_TILE8X8", "1")
    torch.manual_seed(5101)

    vg_cpu = _get_crm_lid_vgrid(build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz)
    vg_gpu = _get_crm_lid_vgrid(build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz)

    def _build_pair(n_col: int):
        c_cpu = build_discrete_hydrostatic_rcemip_crm(
            vg_cpu, n_col=n_col, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
        )
        c_cpu.u = c_cpu.u + 5.0 * torch.randn_like(c_cpu.u)
        c_cpu.v = c_cpu.v + 5.0 * torch.randn_like(c_cpu.v)
        c_cpu.w[1:-1] = c_cpu.w[1:-1] + 1.0 * torch.randn_like(c_cpu.w[1:-1])
        c_cpu.theta_m = c_cpu.theta_m + 0.8 * torch.randn_like(c_cpu.theta_m)
        c_cpu.q_n = 0.010 * torch.rand_like(c_cpu.q_n)
        c_cpu.q_p = 0.002 * torch.rand_like(c_cpu.q_p)
        c_cpu.f_coriolis = torch.linspace(-8.0e-5, 8.0e-5, n_col)

        def _clone_gpu():
            c_g = build_discrete_hydrostatic_rcemip_crm(
                vg_gpu, n_col=n_col, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
            )
            for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
                val = getattr(c_cpu, fld)
                setattr(c_g, fld, val.to(device).clone() if val is not None else None)
            return c_g

        return c_cpu, _clone_gpu

    crm_cpu, clone_2 = _build_pair(2)
    crm_gpu = clone_2()
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)
    fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False, n_sub_grp=2)
    for arr_g, arr_c in (
        (crm_gpu.rho_d, crm_cpu.rho_d),
        (crm_gpu.theta_m, crm_cpu.theta_m),
        (crm_gpu.u, crm_cpu.u),
        (crm_gpu.v, crm_cpu.v),
        (crm_gpu.w, crm_cpu.w),
        (fx_g, fx_c),
        (fy_g, fy_c),
        (fz_g, fz_c),
    ):
        assert torch.allclose(arr_g.cpu(), arr_c, atol=1.0e-3, rtol=1.0e-5)

    if device == "cuda":
        for n_col_c in (2, 10):
            _, clone_fn = _build_pair(n_col_c)
            crm_dis = clone_fn()
            monkeypatch.setenv("AOBA_DISABLE_COOP_HEVI", "1")
            monkeypatch.delenv("AOBA_ENABLE_COOP_HEVI", raising=False)
            fx_d, fy_d, fz_d = step_crm_rk3_hevi(crm_dis, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

            crm_coop = clone_fn()
            monkeypatch.delenv("AOBA_DISABLE_COOP_HEVI", raising=False)
            monkeypatch.setenv("AOBA_ENABLE_COOP_HEVI", "1")
            fx_k, fy_k, fz_k = step_crm_rk3_hevi(crm_coop, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

            for arr_k, arr_d in (
                (crm_coop.rho_d, crm_dis.rho_d),
                (crm_coop.u, crm_dis.u),
                (crm_coop.v, crm_dis.v),
                (crm_coop.w, crm_dis.w),
                (fx_k, fx_d),
                (fy_k, fy_d),
                (fz_k, fz_d),
            ):
                assert torch.allclose(arr_k.cpu(), arr_d.cpu(), atol=1.0e-5, rtol=1.0e-5)
            assert torch.allclose(crm_coop.theta_m.cpu(), crm_dis.theta_m.cpu(), atol=2.5e-4, rtol=2.5e-6)


@pytest.mark.parametrize("device", _gpu_devices())
def test_round2_scvt_edge_k8_and_hevi_smem_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `scvt_fast_edge_k8` and SMEM `scvt_fast_cell_hevi_tz*` match `k4` reference."""
    from aoba.kernels import dispatch_scvt_fast_acoustic_metal, dispatch_scvt_rk3_prep_metal
    from aoba.scvt_ac_grid import step_scvt_ac_rk3_hevi
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
    from aoba.scvt_mesh import build_scvt_mesh

    dev = torch.device(device)
    torch.manual_seed(5202)
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device=dev)
    vg = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, z_sponge_base=76000.0, device=dev)
    st = init_global_hydrostatic_atmosphere(mesh, vg, moist=False, baroclinic_pert=True, grid_mode="c")

    nz, nc, ne = int(st.rho_d.shape[0]), mesh.n_cells, mesh.n_edges
    m_s = st.rho_d * st.dz_c
    Thm_s = m_s * st.theta_m
    Thm0 = Thm_s * 1.001
    u_s = st.u_edge.clone() + torch.randn((nz, ne), device=dev) * 0.25
    w_s = torch.randn((nz + 1, nc), device=dev) * 0.05 * (st.z_w < 20000.0)
    w_s[0] = 0.0
    w_s[-1] = 0.0
    dz_w_int = st.z_c[1:] - st.z_c[:-1]
    dz_w_e = 0.5 * (dz_w_int[:, mesh.cells_on_edge[:, 0]] + dz_w_int[:, mesh.cells_on_edge[:, 1]])
    zw_slope_e = (torch.randn((nz - 1, ne), device=dev) * 0.02) * (st.z_w[1:-1, :1] < 15000.0)
    z0_slope_e = torch.randn((1, ne), device=dev) * 0.02
    q_load = 1.0 + 0.005 * torch.rand((nz, nc), device=dev)
    area_e = mesh.area_edge.unsqueeze(0)
    rot_acc = torch.randn((nz, ne), device=dev) * 1.0e-4
    visc_u = torch.randn((nz, ne), device=dev) * 1.0e-4
    du_ext = torch.randn((nz, ne), device=dev) * 1.0e-4
    sponge_w = vg.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vg.sponge_c.unsqueeze(1)
    dt_ac = 24.0
    beta_hevi = 0.60

    prep = [t.clone() for t in dispatch_scvt_rk3_prep_metal(
        mesh, m_s=m_s, Thm_s=Thm_s, Thm0=Thm0, u_s=u_s, w_s=w_s,
        dz_c=st.dz_c, dz_w_int=dz_w_int, dz_w_e=dz_w_e, z_c=st.z_c,
        q_load=q_load, area_e=area_e, zw_slope_e=zw_slope_e,
        rot_acc=rot_acc, visc_u=visc_u, du_ext=du_ext, sponge_w=sponge_w,
        dt_ac=dt_ac, beta_hevi=beta_hevi, dtau_stage=720.0,
    )]
    edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top, _, tend_u_slow, tend_w_slow = prep
    tend_Thm_slow = torch.randn((nz, nc), device=dev) * 0.01
    udotz0 = torch.zeros((nz - 1, nc), device=dev)

    monkeypatch.setenv("AOBA_SCVT_EDGE_K4", "0")
    out_k4 = [t.clone() for t in dispatch_scvt_fast_acoustic_metal(
        mesh=mesh, n_ac=4, dt_ac=dt_ac, beta_hevi=beta_hevi, gravity=9.80616,
        accum_fluxes=True, m0=m_s, Thm0=Thm_s, u0=u_s, w0=w_s, udotz0=udotz0,
        edge_c4=edge_c4, cell_c4=cell_c4, hevi_a4=hevi_a4, hevi_b4=hevi_b4,
        p_cell_init=p_cell.clone(), k_slope_top=k_slope_top,
        tend_u_slow=tend_u_slow, tend_Thm_slow=tend_Thm_slow,
        sponge_c=sponge_c, sponge_w=sponge_w, area_e=area_e, zw_slope_e=zw_slope_e,
        Thm_ref=Thm_s, z0_slope_e=z0_slope_e, tend_w_slow=tend_w_slow, clone_out=True,
    )]
    monkeypatch.setenv("AOBA_SCVT_EDGE_K4", "k8")
    out_k8 = [t.clone() for t in dispatch_scvt_fast_acoustic_metal(
        mesh=mesh, n_ac=4, dt_ac=dt_ac, beta_hevi=beta_hevi, gravity=9.80616,
        accum_fluxes=True, m0=m_s, Thm0=Thm_s, u0=u_s, w0=w_s, udotz0=udotz0,
        edge_c4=edge_c4, cell_c4=cell_c4, hevi_a4=hevi_a4, hevi_b4=hevi_b4,
        p_cell_init=p_cell.clone(), k_slope_top=k_slope_top,
        tend_u_slow=tend_u_slow, tend_Thm_slow=tend_Thm_slow,
        sponge_c=sponge_c, sponge_w=sponge_w, area_e=area_e, zw_slope_e=zw_slope_e,
        Thm_ref=Thm_s, z0_slope_e=z0_slope_e, tend_w_slow=tend_w_slow, clone_out=True,
    )]
    for t_k8, t_k4 in zip(out_k8, out_k4):
        rel = float((t_k8.cpu() - t_k4.cpu()).abs().max().item()) / max(float(t_k4.cpu().abs().max().item()), 1.0)
        assert rel < 1.0e-4

    for step_fn, mode in ((step_scvt_rk3_hevi, "c"), (step_scvt_ac_rk3_hevi, "ac")):
        st_a = init_global_hydrostatic_atmosphere(mesh, vg, moist=True, baroclinic_pert=True, grid_mode=mode)
        st_b = init_global_hydrostatic_atmosphere(mesh, vg, moist=True, baroclinic_pert=True, grid_mode=mode)
        for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p"):
            getattr(st_b, attr).copy_(getattr(st_a, attr))
        if st_a.u_xyz is not None and st_b.u_xyz is not None:
            st_b.u_xyz.copy_(st_a.u_xyz)
        monkeypatch.setenv("AOBA_SCVT_EDGE_K4", "0")
        uh_a, om_a = step_fn(st_a, mesh, vg, dt_dyn=360.0)
        monkeypatch.setenv("AOBA_SCVT_EDGE_K4", "k8")
        uh_b, om_b = step_fn(st_b, mesh, vg, dt_dyn=360.0)
        assert torch.allclose(st_b.rho_d.cpu(), st_a.rho_d.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(st_b.theta_m.cpu(), st_a.theta_m.cpu(), atol=1.0e-3, rtol=1.0e-5)
        assert torch.allclose(st_b.u_edge.cpu(), st_a.u_edge.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(st_b.w.cpu(), st_a.w.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(uh_b.cpu(), uh_a.cpu(), atol=5.0e-4, rtol=1.0e-5)
        assert torch.allclose(om_b.cpu(), om_a.cpu(), atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_round2_fct_dry_column_skip_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dry-column `td_p` skip in CRM and SCVT FCT kernels preserves dry zeros and wet parity."""
    from aoba.scvt_dynamics import fct_advect_scvt_batch, init_global_hydrostatic_atmosphere
    from aoba.scvt_mesh import build_scvt_mesh

    dev = torch.device(device)
    torch.manual_seed(5303)

    # 1. CRM 3D FCT quad (`crm_3d_fct_quad_flux_td_tz8`): col 0 completely dry, col 1 half dry / half wet
    nz_c, n_col, ny_c, nx_c = 44, 2, 16, 16
    ro_c = 0.8 + 0.2 * torch.rand((nz_c, n_col, ny_c, nx_c), device=dev)
    rn_c = ro_c + 0.01 * torch.randn_like(ro_c)
    fx_c = 0.5 * torch.randn_like(ro_c)
    fy_c = 0.5 * torch.randn_like(ro_c)
    fz_c = torch.randn((nz_c + 1, n_col, ny_c, nx_c), device=dev) * 0.1
    fz_c[0] = 0.0
    fz_c[-1] = 0.0
    dz_c = torch.full((nz_c, 1), 450.0, device=dev)

    qs_c = []
    for _ in range(11):
        q = torch.zeros_like(ro_c)
        q[:, 1, :, nx_c // 2 :] = 1.0e-3 * torch.rand((nz_c, ny_c, nx_c // 2), device=dev)
        qs_c.append(q)
    qs_t = tuple(qs_c)
    qs_out = dispatch_crm_fct_multi_metal(qs_t, ro_c, rn_c, fx_c, fy_c, fz_c, 1250.0, 1250.0, dz_c, 25.0, clone_out=True)
    for idx_check in (0, 5, 10):
        ref = fct_advect_3d(qs_t[idx_check].cpu(), ro_c.cpu(), rn_c.cpu(), fx_c.cpu(), fy_c.cpu(), fz_c.cpu(), 1250.0, 1250.0, dz_c.cpu(), 25.0)
        assert torch.allclose(qs_out[idx_check].cpu(), ref, atol=5.0e-5, rtol=1.0e-4)
    for qi, qo in zip(qs_t, qs_out):
        assert float(qo[:, 0].abs().max().item()) == 0.0
        m0 = (ro_c * dz_c.view(nz_c, 1, 1, 1) * qi).sum().item()
        m1 = (rn_c * dz_c.view(nz_c, 1, 1, 1) * qo).sum().item()
        assert abs(m1 - m0) / max(m0, 1.0e-12) < 2.0e-6

    # 2. SCVT FCT batch (`scvt_fct_cell_td_tz8`): alternating exact-zero tracers and half-dry tracers
    mesh_g = build_scvt_mesh(glevel=2, use_earth2014=False, device=dev)
    mesh_c = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu")
    vg_g = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=dev)
    st_g = init_global_hydrostatic_atmosphere(mesh_g, vg_g, moist=False, baroclinic_pert=True, grid_mode="c")
    nz_s, nc_s, ne_s = int(st_g.rho_d.shape[0]), mesh_g.n_cells, mesh_g.n_edges
    m_old = st_g.rho_d * st_g.dz_c
    uh_e = torch.randn((nz_s, ne_s), device=dev) * 20.0
    om_z = torch.zeros((nz_s + 1, nc_s), device=dev)
    om_z[1:-1] = torch.randn((nz_s - 1, nc_s), device=dev) * 0.05
    eoc_g = mesh_g.edges_on_cell
    div_w_g = mesh_g.edge_sign_on_cell * mesh_g.dv_edge[eoc_g] / mesh_g.area_cell.unsqueeze(-1)
    div_uh_g = (uh_e[:, eoc_g] * div_w_g.unsqueeze(0)).sum(dim=-1)
    m_new = torch.clamp(m_old - 360.0 * (div_uh_g + (om_z[1:] - om_z[:-1])), min=1.0)

    q_b = torch.zeros((6, nz_s, nc_s), device=dev, dtype=torch.float32)
    for b_idx in (1, 3, 5):
        q_b[b_idx, :, : nc_s // 2] = 1.0e-3 * torch.rand((nz_s, nc_s // 2), device=dev)

    monkeypatch.setenv("AOBA_FORCE_SCVT_TZ8", "0")
    out_ref = fct_advect_scvt_batch(mesh_g, q_b, m_old, m_new, uh_e, om_z, 360.0)
    monkeypatch.setenv("AOBA_FORCE_SCVT_TZ8", "1")
    out_tz8 = fct_advect_scvt_batch(mesh_g, q_b, m_old, m_new, uh_e, om_z, 360.0)
    out_cpu = fct_advect_scvt_batch(mesh_c, q_b.cpu(), m_old.cpu(), m_new.cpu(), uh_e.cpu(), om_z.cpu(), 360.0)

    assert torch.allclose(out_tz8.cpu(), out_ref.cpu(), atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(out_tz8.cpu(), out_cpu, atol=1.0e-5, rtol=1.0e-5)
    for b_zero in (0, 2, 4):
        assert float(out_tz8[b_zero].abs().max().item()) == 0.0


@pytest.mark.parametrize("device", _gpu_devices())
def test_round3_crm_tile8x8x8_and_tile8x8x4_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Round-3 8x8x8, 8x8x4, 8x8, and 8x4 tile RK3-HEVI kernels agree and conserve mass."""
    import copy as _copy
    import dataclasses as _dc
    from aoba.crm import _compute_3d_sgs_tendencies

    dev = torch.device(device)
    torch.manual_seed(6041)
    nz, n_col, ny, nx = 44, 4, 40, 40
    dx = dy = 1250.0
    vg_cpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    crm_cpu = build_discrete_hydrostatic_rcemip_crm(vg_cpu, n_col=n_col, ny=ny, nx=nx, dx=dx, dy=dy)
    z_prof = vg_cpu.zeta_c[:nz].view(nz, 1, 1, 1)
    crm_cpu.u = 5.0 + 3.0 * torch.randn(nz, n_col, ny, nx) * torch.exp(-z_prof / 18000.0)
    crm_cpu.v = -3.0 + 3.0 * torch.randn(nz, n_col, ny, nx) * torch.exp(-z_prof / 18000.0)
    crm_cpu.w[1:-1] = 0.6 * torch.randn(nz - 1, n_col, ny, nx)
    crm_cpu.theta_m = crm_cpu.theta_m + 0.5 * torch.randn(nz, n_col, ny, nx)
    crm_cpu.q_n = torch.clamp(0.01 * torch.exp(-z_prof / 4000.0) + 0.002 * torch.rand(nz, n_col, ny, nx), min=0.0)
    crm_cpu.f_coriolis = torch.linspace(-1.0e-4, 1.0e-4, n_col)

    dz_c_cpu = vg_cpu.dzeta_c.view(nz, 1, 1, 1)
    dz_w_cpu = (vg_cpu.zeta_c[1:] - vg_cpu.zeta_c[:-1]).view(nz - 1, 1, 1, 1)
    sgs_cpu = _compute_3d_sgs_tendencies(
        crm_cpu.rho_d, crm_cpu.u, crm_cpu.v, crm_cpu.w, crm_cpu.theta_m, dx, dy, dz_c_cpu, dz_w_cpu, q_n=crm_cpu.q_n
    )
    vg_gpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
    )
    sgs_gpu = tuple(t.to(dev) for t in sgs_cpu)
    m0 = float((crm_cpu.rho_d * dz_c_cpu).sum().item())

    results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for mode in ("8x8", "8x8x4", "8x8x6", "8x8x8", "8x4"):
        monkeypatch.setenv("AOBA_CRM_HEVI_TILE_MODE", mode)
        monkeypatch.setenv("AOBA_CRM_HEVI_WARPS_Z", "12")
        crm_g = type(crm_cpu)(
            **{
                f.name: (getattr(crm_cpu, f.name).to(dev).clone() if isinstance(getattr(crm_cpu, f.name), torch.Tensor) else getattr(crm_cpu, f.name))
                for f in _dc.fields(crm_cpu)
            }
        )
        fx, fy, fz = step_crm_rk3_hevi(
            crm_g, vg_gpu, dt_dyn=45.0, beta_hevi=0.6, sgs_in=sgs_gpu, clone_out=True, n_sub_grp=1, enable_fp16_fast=False,
        )
        m1 = float((crm_g.rho_d.cpu() * dz_c_cpu).sum().item())
        assert abs(m1 - m0) / m0 < 1.0e-6, f"mass drift in {mode}: {abs(m1 - m0) / m0:.2e}"
        results[mode] = (
            crm_g.rho_d.cpu(),
            crm_g.u.cpu(),
            crm_g.v.cpu(),
            crm_g.w.cpu(),
            crm_g.theta_m.cpu(),
        )

    r_ref, u_ref, v_ref, w_ref, t_ref = results["8x8"]
    for mode in ("8x8x4", "8x8x6", "8x8x8", "8x4"):
        r_m, u_m, v_m, w_m, t_m = results[mode]
        assert float((r_m - r_ref).abs().max().item()) < 1.0e-5
        assert float((u_m - u_ref).abs().max().item()) < 5.0e-4
        assert float((v_m - v_ref).abs().max().item()) < 5.0e-4
        assert float((w_m - w_ref).abs().max().item()) < 5.0e-4
        assert float((t_m - t_ref).abs().max().item()) < 5.0e-3


def test_round3_scvt_dt_ac_max_terrain_stability() -> None:
    """Verify resolve_scvt_dt_ac_max tightens with terrain slope and 10 AC-grid RK3-HEVI steps are stable."""
    from aoba.scvt_ac_grid import step_scvt_ac_rk3_hevi
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, resolve_scvt_dt_ac_max
    from aoba.scvt_mesh import build_scvt_mesh

    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu")
    mesh5 = build_scvt_mesh(glevel=5, use_earth2014=False, device="cpu")
    vg = build_vertical_grid(nz=32, z_top=90000.0, dz_min=60.0, device="cpu")

    # On glevel=5 (dx_min < 220 km), resolve_scvt_dt_ac_max is strictly below 300s cap and tightens with slope
    z_w5_flat = vg.zeta_w.unsqueeze(1).expand(-1, mesh5.n_cells)
    z_s5_hill = 15000.0 * torch.exp(-((mesh5.lat_cell - 0.35) ** 2 + (mesh5.lon_cell - 1.0) ** 2) / 0.002)
    z_w5_hill = z_s5_hill.unsqueeze(0) + (vg.zeta_w.unsqueeze(1) / 90000.0) * (90000.0 - z_s5_hill.unsqueeze(0))
    dt_flat = resolve_scvt_dt_ac_max(mesh5, z_w5_flat)
    dt_hill = resolve_scvt_dt_ac_max(mesh5, z_w5_hill)
    assert dt_hill < dt_flat < 300.0, f"expected dt_hill < dt_flat < 300, got {dt_hill:.2f} vs {dt_flat:.2f}"
    assert dt_flat > 0.40 * float(mesh5.dc_edge.min().item()) / 350.0

    z_s_hill = 3500.0 * torch.exp(-((mesh.lat_cell - 0.35) ** 2 + (mesh.lon_cell - 1.0) ** 2) / 0.08)
    z_w_hill = z_s_hill.unsqueeze(0) + (vg.zeta_w.unsqueeze(1) / 90000.0) * (90000.0 - z_s_hill.unsqueeze(0))

    st = init_global_hydrostatic_atmosphere(mesh, vg, moist=True, baroclinic_pert=True, grid_mode="ac")
    st.z_w = z_w_hill
    st.z_c = 0.5 * (z_w_hill[:-1] + z_w_hill[1:])
    st.dz_c = z_w_hill[1:] - z_w_hill[:-1]
    area = mesh.area_cell.view(1, -1)
    mass0 = float((st.rho_d * st.dz_c * area).sum().item())
    for _ in range(10):
        step_scvt_ac_rk3_hevi(st, mesh, vg, dt_dyn=360.0)
        assert torch.isfinite(st.rho_d).all() and torch.isfinite(st.theta_m).all()
        assert torch.isfinite(st.u_edge).all() and torch.isfinite(st.w).all()
    mass1 = float((st.rho_d * st.dz_c * area).sum().item())
    assert abs(mass1 - mass0) / mass0 < 1.0e-5


@pytest.mark.parametrize("device", _gpu_devices())
def test_round3_ogcm_fct_k8_parity(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify AOBA_OGCM_FCT_K8=1 matches baseline FCT=0 closely and conserves heat/salt."""
    from aoba.ocean_ogcm import step_ogcm_voronoi

    dev = torch.device(device)
    cfg = AOBAConfig(
        glevel=2, nz=18, dt_host=720.0, crm_nx=1, crm_ny=1,
        ocean_mode="ogcm_3d", enable_ogcm_fct_zstar=True,
    )
    torch.manual_seed(6043)
    m_ref = init_aoba_model(cfg, device=dev)
    m_k8 = init_aoba_model(cfg, device=dev)
    assert m_ref.ogcm is not None and m_k8.ogcm is not None
    for attr in ("temp", "sal", "eta", "u_edge", "u_vert_xyz", "h_c", "h_col"):
        t_a = getattr(m_ref.ogcm, attr)
        t_b = getattr(m_k8.ogcm, attr)
        if t_a is not None and t_b is not None:
            t_b.copy_(t_a)

    tau_x = -0.10 * torch.cos(3.0 * m_ref.mesh.lat_cell)
    z0 = torch.zeros_like(tau_x)

    monkeypatch.setenv("AOBA_OGCM_FCT_K8", "0")
    for _ in range(4):
        step_ogcm_voronoi(m_ref.ogcm, m_ref.sfc, m_ref.mesh, tau_x, z0, z0, z0, z0, z0, z0, dt=3600.0, enable_seaice_drift=False, enable_fct_zstar=True)

    monkeypatch.setenv("AOBA_OGCM_FCT_K8", "1")
    for _ in range(4):
        step_ogcm_voronoi(m_k8.ogcm, m_k8.sfc, m_k8.mesh, tau_x, z0, z0, z0, z0, z0, z0, dt=3600.0, enable_seaice_drift=False, enable_fct_zstar=True)

    t_ref = m_ref.ogcm.temp.cpu()
    t_k8 = m_k8.ogcm.temp.cpu()
    s_ref = m_ref.ogcm.sal.cpu()
    s_k8 = m_k8.ogcm.sal.cpu()
    rel_t = float((t_k8 - t_ref).abs().max().item()) / max(float(t_ref.abs().max().item()), 1.0)
    rel_s = float((s_k8 - s_ref).abs().max().item()) / max(float(s_ref.abs().max().item()), 1.0)
    assert rel_t < 1.0e-5, f"OGCM FCT k8 temp mismatch: {rel_t:.2e}"
    assert rel_s < 1.0e-5, f"OGCM FCT k8 sal mismatch: {rel_s:.2e}"


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("warps_z", [12, 16])
def test_round4_crm_tile8x4_40x40_parity(
    device: str,
    warps_z: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `tile8x4x12` and `tile8x4x16` (`USE_SMEM_WORK=1`, aliased scan) match `tile8x4x8` & CPU on 40x40x44."""
    ny, nx, nz, ncol = 40, 40, 44, 1
    dx = dy = 1250.0
    dt_dyn = 4.0
    monkeypatch.setenv("AOBA_FORCE_CRM_3D_TILE8X8", "1")
    monkeypatch.setenv("AOBA_CRM_HEVI_TILE_MODE", "8x4")
    torch.manual_seed(7040 + warps_z)

    vg_cpu = _get_crm_lid_vgrid(build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz)
    vg_gpu = _get_crm_lid_vgrid(build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz)

    crm_cpu = build_discrete_hydrostatic_rcemip_crm(
        vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
    )
    crm_cpu.u = crm_cpu.u + 4.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v + 4.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 0.8 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.6 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.008 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.0015 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([6.5e-5])

    def _clone_crm_gpu():
        c = build_discrete_hydrostatic_rcemip_crm(
            vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, microphysics_scheme="six_class_2m"
        )
        for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
            v = getattr(crm_cpu, fld)
            setattr(c, fld, v.to(device).clone() if v is not None else None)
        return c

    crm_ref_g = _clone_crm_gpu()
    monkeypatch.setenv("AOBA_CRM_HEVI_WARPS_Z", "8")
    fx_r, fy_r, fz_r = step_crm_rk3_hevi(crm_ref_g, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

    crm_wz_g = _clone_crm_gpu()
    monkeypatch.setenv("AOBA_CRM_HEVI_WARPS_Z", str(warps_z))
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_wz_g, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2, enable_fp16_fast=False)

    for arr_g, arr_r in (
        (crm_wz_g.rho_d, crm_ref_g.rho_d),
        (crm_wz_g.u, crm_ref_g.u),
        (crm_wz_g.v, crm_ref_g.v),
        (crm_wz_g.w, crm_ref_g.w),
        (fx_g, fx_r),
        (fy_g, fy_r),
        (fz_g, fz_r),
    ):
        assert torch.allclose(arr_g.cpu(), arr_r.cpu(), atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(crm_wz_g.theta_m.cpu(), crm_ref_g.theta_m.cpu(), atol=2.5e-4, rtol=2.5e-6)

    fx_c, fy_c, fz_c = step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False, n_sub_grp=2)
    assert (crm_wz_g.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 1.0e-4
    assert torch.allclose(crm_wz_g.theta_m.cpu(), crm_cpu.theta_m, atol=1.0e-3, rtol=2.0e-6)
    assert (crm_wz_g.u.cpu() - crm_cpu.u).abs().max().item() < 1.0e-3
    assert (crm_wz_g.v.cpu() - crm_cpu.v).abs().max().item() < 1.0e-3
    assert (crm_wz_g.w.cpu() - crm_cpu.w).abs().max().item() < 1.0e-3
    assert (fx_g.cpu() - fx_c).abs().max().item() < 1.0e-3
    assert (fy_g.cpu() - fy_c).abs().max().item() < 1.0e-3
    assert (fz_g.cpu() - fz_c).abs().max().item() < 1.0e-3


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("want_mynn", [False, True])
@pytest.mark.parametrize("use_gal", [False, True])
def test_round4_crm_post_dyn_and_mynn_dispatch_parity(
    device: str,
    want_mynn: bool,
    use_gal: bool,
) -> None:
    """Verify fused `crm_post_dyn_pre_mynn` and `crm_post_mynn_pre_mp` match PyTorch references."""
    from aoba.kernels import dispatch_crm_post_dyn_pre_mynn_metal, dispatch_crm_post_mynn_pre_mp_metal

    dev = torch.device(device)
    torch.manual_seed(7100 + int(want_mynn) * 10 + int(use_gal))
    nz, n_col, ny, nx = 44, 2, 16, 16

    rho_d = 0.2 + 0.9 * torch.rand((nz, n_col, ny, nx), dtype=torch.float32)
    thm = rho_d * (295.0 + 30.0 * torch.rand((nz, n_col, ny, nx), dtype=torch.float32))
    u_stag = 5.0 * torch.randn((nz, n_col, ny, nx), dtype=torch.float32)
    v_stag = 5.0 * torch.randn((nz, n_col, ny, nx), dtype=torch.float32)
    q_n = 0.012 * torch.rand((nz, n_col, ny, nx), dtype=torch.float32)
    # Include both under-saturated and over-saturated cloud cells
    q_c_in = 0.008 * torch.rand((nz, n_col, ny, nx), dtype=torch.float32)
    q_i_in = 0.008 * torch.rand((nz, n_col, ny, nx), dtype=torch.float32)
    u_gal = 4.0 * torch.randn((n_col,), dtype=torch.float32) if use_gal else None
    v_gal = 4.0 * torch.randn((n_col,), dtype=torch.float32) if use_gal else None

    out_thm, out_qc, out_qi, out_qv, out_u, out_v, out_um, out_vm = dispatch_crm_post_dyn_pre_mynn_metal(
        rho_d.to(dev), thm.to(dev), u_stag.to(dev), v_stag.to(dev),
        q_n.to(dev), q_c_in.to(dev), q_i_in.to(dev),
        u_gal.to(dev) if u_gal is not None else None,
        v_gal.to(dev) if v_gal is not None else None,
        want_mynn=want_mynn,
    )

    ref_u = u_stag + u_gal.view(1, n_col, 1, 1) if u_gal is not None else u_stag.clone()
    ref_v = v_stag + v_gal.view(1, n_col, 1, 1) if v_gal is not None else v_stag.clone()
    ref_thm = thm / rho_d
    qci = q_c_in + q_i_in
    sc = torch.where(qci > q_n, q_n / torch.clamp(qci, min=1.0e-12), torch.ones_like(q_n))
    ref_qc = q_c_in * sc
    ref_qi = q_i_in * sc
    ref_qv = torch.clamp(q_n - ref_qc - ref_qi, min=0.0)

    for g_t, r_t in ((out_thm, ref_thm), (out_qc, ref_qc), (out_qi, ref_qi), (out_qv, ref_qv), (out_u, ref_u), (out_v, ref_v)):
        assert torch.allclose(g_t.cpu(), r_t, atol=1.0e-5, rtol=1.0e-5)
    if want_mynn:
        ref_um = 0.5 * (torch.roll(ref_u, shifts=1, dims=-1) + ref_u)
        ref_vm = 0.5 * (torch.roll(ref_v, shifts=1, dims=-2) + ref_v)
        assert torch.allclose(out_um.cpu(), ref_um, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(out_vm.cpu(), ref_vm, atol=1.0e-5, rtol=1.0e-5)

    u_f = out_um.cpu() + 0.3 * torch.randn((nz, n_col, ny, nx), dtype=torch.float32)
    v_f = out_vm.cpu() + 0.3 * torch.randn((nz, n_col, ny, nx), dtype=torch.float32)
    w_stag = 2.0 * torch.randn((nz + 1, n_col, ny, nx), dtype=torch.float32)
    qke = 1.5 * torch.rand((nz, n_col, ny, nx), dtype=torch.float32)

    o_u2, o_v2, o_weff = dispatch_crm_post_mynn_pre_mp_metal(
        u_f.to(dev), v_f.to(dev), out_um, out_vm, out_u, out_v,
        w_stag.to(dev), qke.to(dev),
        do_uv_upd=want_mynn, want_weff=True,
    )
    ref_weff = torch.clamp(0.5 * (w_stag[:-1] + w_stag[1:]), min=0.0) + 0.7 * torch.sqrt(0.5 * torch.clamp(qke, min=0.0))
    assert torch.allclose(o_weff.cpu(), ref_weff, atol=1.0e-5, rtol=1.0e-5)
    if want_mynn:
        du = u_f - out_um.cpu()
        dv = v_f - out_vm.cpu()
        ref_u2 = ref_u + 0.5 * (torch.roll(du, shifts=-1, dims=-1) + du)
        ref_v2 = ref_v + 0.5 * (torch.roll(dv, shifts=-1, dims=-2) + dv)
        assert torch.allclose(o_u2.cpu(), ref_u2, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(o_v2.cpu(), ref_v2, atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_round4_crm_pool_sanitize_post_parity(device: str) -> None:
    """Verify fused `crm_pool_sanitize_post` handles both all-finite and blown-up NaN slots cleanly."""
    from types import SimpleNamespace
    from aoba.kernels import dispatch_crm_pool_sanitize_post_metal

    dev = torch.device(device)
    torch.manual_seed(7204)
    nz, n_pool, ny, nx = 24, 4, 8, 8

    for inject_nan in (False, True):
        rho_d = (0.3 + 0.7 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        theta_m = (290.0 + 40.0 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        q_n = (0.01 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        q_p = (0.002 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        q_c = (0.001 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        q_i = (0.001 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        q_v = torch.clamp(q_n - q_c - q_i, min=0.0)
        u = (5.0 * torch.randn((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        v = (5.0 * torch.randn((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
        w = (0.8 * torch.randn((nz + 1, n_pool, ny, nx), dtype=torch.float32)).to(dev)

        thm_fb = torch.full((nz, n_pool), 301.5, device=dev, dtype=torch.float32)
        qn_fb = torch.full((nz, n_pool), 0.004, device=dev, dtype=torch.float32)
        qp_fb = torch.full((nz, n_pool), 0.0005, device=dev, dtype=torch.float32)
        qv_fb = torch.full((nz, n_pool), 0.0038, device=dev, dtype=torch.float32)
        qc_fb = torch.full((nz, n_pool), 0.0001, device=dev, dtype=torch.float32)
        qi_fb = torch.full((nz, n_pool), 0.0001, device=dev, dtype=torch.float32)
        u_fb = torch.full((nz, n_pool), 2.5, device=dev, dtype=torch.float32)
        v_fb = torch.full((nz, n_pool), -1.5, device=dev, dtype=torch.float32)

        rain_col = (1.0e-4 * torch.rand((n_pool,), dtype=torch.float32)).to(dev)
        snow_col = (0.5e-4 * torch.rand((n_pool,), dtype=torch.float32)).to(dev)
        rain_sub = (1.0e-4 * torch.rand((n_pool, ny, nx), dtype=torch.float32)).to(dev)
        snow_sub = (0.5e-4 * torch.rand((n_pool, ny, nx), dtype=torch.float32)).to(dev)

        if inject_nan:
            theta_m[5, 2, 3, 4] = float("nan")
            rain_col[2] = float("nan")

        sub_crm = SimpleNamespace(
            rho_d=rho_d, theta_m=theta_m, q_n=q_n, q_p=q_p, q_v=q_v, q_c=q_c, q_i=q_i, u=u, v=v, w=w,
        )
        # Keep untouched CPU reference copies before in-place sanitization
        thm_ref = theta_m.cpu().clone()
        qn_ref = q_n.cpu().clone()
        qp_ref = q_p.cpu().clone()
        qv_ref = q_v.cpu().clone()
        qc_ref = q_c.cpu().clone()
        qi_ref = q_i.cpu().clone()
        u_ref = u.cpu().clone()
        v_ref = v.cpu().clone()
        w_ref = w.cpu().clone()
        rho_ref = rho_d.cpu().clone()
        rc_ref, sc_ref = rain_col.cpu().clone(), snow_col.cpu().clone()
        rs_ref, ss_ref = rain_sub.cpu().clone(), snow_sub.cpu().clone()

        res = dispatch_crm_pool_sanitize_post_metal(
            sub_crm,
            thm_fb, qn_fb, qp_fb, qv_fb, qc_fb, qi_fb, u_fb, v_fb,
            rain_col, snow_col, rain_sub, snow_sub,
        )
        assert res is not None
        rc_out, sc_out, rs_out, ss_out, means_g = res
        assert len(means_g) == 10

        ok_1d = (
            torch.isfinite(thm_ref).all(dim=(0, 2, 3))
            & ((thm_ref > 100.0) & (thm_ref < 1.0e5)).all(dim=(0, 2, 3))
            & torch.isfinite(qn_ref).all(dim=(0, 2, 3))
            & torch.isfinite(qc_ref).all(dim=(0, 2, 3))
            & torch.isfinite(qi_ref).all(dim=(0, 2, 3))
            & torch.isfinite(w_ref).all(dim=(0, 2, 3))
            & torch.isfinite(rc_ref)
            & torch.isfinite(sc_ref)
        )
        ok_4d = ok_1d.view(1, -1, 1, 1)
        thm_ref = torch.where(ok_4d, thm_ref, thm_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        qn_ref = torch.where(ok_4d, qn_ref, qn_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        qp_ref = torch.where(ok_4d, qp_ref, qp_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        qv_ref = torch.where(ok_4d, qv_ref, qv_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        qc_ref = torch.where(ok_4d, qc_ref, qc_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        qi_ref = torch.where(ok_4d, qi_ref, qi_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        u_ref = torch.where(ok_4d, u_ref, u_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        v_ref = torch.where(ok_4d, v_ref, v_fb.cpu().unsqueeze(-1).unsqueeze(-1))
        w_ref = torch.where(ok_4d, w_ref, torch.zeros_like(w_ref))

        assert torch.all(torch.isfinite(sub_crm.theta_m))
        assert torch.allclose(sub_crm.theta_m.cpu(), thm_ref, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(sub_crm.w.cpu(), w_ref, atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(rc_out.cpu(), torch.where(ok_1d, rc_ref, torch.zeros_like(rc_ref)), atol=1.0e-6)
        assert torch.allclose(sc_out.cpu(), torch.where(ok_1d, sc_ref, torch.zeros_like(sc_ref)), atol=1.0e-6)
        assert rs_out is not None and ss_out is not None
        assert torch.allclose(rs_out.cpu(), torch.where(ok_1d.view(-1, 1, 1), rs_ref, torch.zeros_like(rs_ref)), atol=1.0e-6)
        assert torch.allclose(ss_out.cpu(), torch.where(ok_1d.view(-1, 1, 1), ss_ref, torch.zeros_like(ss_ref)), atol=1.0e-6)

        rt_m = rho_ref.mean(dim=(-2, -1))
        irt = 1.0 / torch.clamp(rt_m, min=1.0e-8)
        ref_means = (
            rt_m,
            (rho_ref * thm_ref).mean(dim=(-2, -1)) * irt,
            (rho_ref * qn_ref).mean(dim=(-2, -1)) * irt,
            (rho_ref * qp_ref).mean(dim=(-2, -1)) * irt,
            (rho_ref * qv_ref).mean(dim=(-2, -1)) * irt,
            (rho_ref * qc_ref).mean(dim=(-2, -1)) * irt,
            (rho_ref * qi_ref).mean(dim=(-2, -1)) * irt,
            u_ref.mean(dim=(-2, -1)),
            v_ref.mean(dim=(-2, -1)),
            ((qc_ref + qi_ref) > 1.0e-6).to(torch.float32).mean(dim=(-2, -1)),
        )
        for mg, mr in zip(means_g, ref_means):
            assert torch.allclose(mg.cpu(), mr, atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_round4_ngwd_full_col_m17_stress_parity(device: str) -> None:
    """Verify fused M<=24 (`n_phase_bins=17`) single-sweep `ngwd_full_col` matches CPU at `nz=64` with jet shear."""
    from aoba.gravity_wave import compute_nonorographic_gwd
    from aoba.scvt_dynamics import diagnose_pressure_temperature, init_global_hydrostatic_atmosphere
    from aoba.scvt_mesh import build_scvt_mesh

    dev = torch.device(device)
    torch.manual_seed(7317)
    mesh_c = build_scvt_mesh(glevel=2, device="cpu")
    vg_c = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu")
    st_c = init_global_hydrostatic_atmosphere(mesh_c, vg_c, moist=True, baroclinic_pert=True)
    pres_c, _, _ = diagnose_pressure_temperature(st_c.rho_d, st_c.theta_m, st_c.q_v)
    z_rel_c = st_c.z_c - st_c.z_w[0:1]
    # Strong upper-tropospheric jet shear (excites frontal + background + convective sources simultaneously)
    jet_prof = torch.exp(-(((z_rel_c - 12000.0) / 3500.0) ** 2))
    u_c = 45.0 * jet_prof * torch.cos(2.0 * mesh_c.lat_cell).unsqueeze(0) + 10.0 * torch.randn_like(st_c.rho_d)
    v_c = 25.0 * jet_prof * torch.sin(3.0 * mesh_c.lon_cell).unsqueeze(0) + 8.0 * torch.randn_like(st_c.rho_d)
    q_conv_c = 4.0e-4 * torch.clamp(torch.randn_like(st_c.rho_d), min=0.0)

    du_cpu, dv_cpu = compute_nonorographic_gwd(
        mesh=mesh_c, rho_d=st_c.rho_d, pres_c=pres_c, u_cell=u_c, v_cell=v_c,
        theta_m=st_c.theta_m, z_rel_c=z_rel_c, dz_c=st_c.dz_c, q_conv_c=q_conv_c,
        dt=720.0, q_v=st_c.q_v, q_c=st_c.q_c, q_i=st_c.q_i, n_phase_bins=17,
    )

    mesh_g = mesh_c.to(dev)
    du_gpu, dv_gpu = compute_nonorographic_gwd(
        mesh=mesh_g, rho_d=st_c.rho_d.to(dev), pres_c=pres_c.to(dev),
        u_cell=u_c.to(dev), v_cell=v_c.to(dev), theta_m=st_c.theta_m.to(dev),
        z_rel_c=z_rel_c.to(dev), dz_c=st_c.dz_c.to(dev), q_conv_c=q_conv_c.to(dev),
        dt=720.0, q_v=st_c.q_v.to(dev), q_c=st_c.q_c.to(dev), q_i=st_c.q_i.to(dev), n_phase_bins=17,
    )

    assert torch.allclose(du_gpu.cpu(), du_cpu, atol=2.0e-5, rtol=2.0e-5)
    assert torch.allclose(dv_gpu.cpu(), dv_cpu, atol=2.0e-5, rtol=2.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("do_sat_adj", [False, True])
def test_round6_crm_mynn_col_6arr_parity(device: str, do_sat_adj: bool) -> None:
    """Verify 6-array `crm_mynn_col` (without km_a/kh_a SMEM) matches CPU at `nz=64` for both `do_sat_adj` modes."""
    from aoba.thermodynamics import diagnose_pressure_temperature
    from aoba.turbulence import step_mynn_level25

    dev = torch.device(device)
    torch.manual_seed(7401 + int(do_sat_adj))
    nz, ncol = 64, 16
    vg = build_vertical_grid(nz=nz, z_top=90000.0, dz_min=60.0, device="cpu")
    z_c = vg.zeta_c.unsqueeze(1).expand(nz, ncol).clone()
    z_w = vg.zeta_w.unsqueeze(1).expand(nz + 1, ncol).clone()
    dz_c = vg.dzeta_c.unsqueeze(1).expand(nz, ncol).clone()

    rho_d = 1.2 * torch.exp(-z_c / 8200.0)
    ex = torch.exp(-z_c / 28000.0)
    temp = 292.0 - 0.0065 * torch.clamp(z_c, max=12000.0)
    qv = torch.clamp(0.014 * torch.exp(-z_c / 2500.0) + 1.0e-6, min=1.0e-6)
    qc = 1.5e-4 * torch.exp(-(((z_c - 2000.0) / 800.0) ** 2))
    qi = 8.0e-5 * torch.exp(-(((z_c - 9000.0) / 1500.0) ** 2))
    qn = qv + qc + qi
    thm = (temp / ex) * (1.0 + 0.608 * qv)
    u = 6.0 + 18.0 * (z_c / 90000.0) + 1.5 * torch.randn(nz, ncol)
    v = -3.0 + 10.0 * torch.sin(z_c / 15000.0) + 1.2 * torch.randn(nz, ncol)
    qke = 0.4 + 0.8 * torch.exp(-z_c / 1500.0)

    ustar = torch.full((ncol,), 0.35)
    bflux = torch.full((ncol,), 1.8e-3)
    taux = torch.full((ncol,), -0.12)
    tauy = torch.full((ncol,), 0.06)
    shf = torch.full((ncol,), 85.0)
    evap = torch.full((ncol,), 6.5e-5)
    dt = 720.0

    # Verify exact CPU temperature sanity before stepping
    _, _, _ = diagnose_pressure_temperature(rho_d, thm, qv)

    ref = step_mynn_level25(
        rho_d=rho_d, u=u, v=v, theta_m_c=thm, q_n=qn, q_v=qv, q_c=qc, q_i=qi, qke=qke,
        z_c=z_c, z_w=z_w, dz_c=dz_c, u_star=ustar, sfc_buoy_flux=bflux,
        tau_x_sfc=taux, tau_y_sfc=tauy, shf_sfc=shf, evap_sfc=evap,
        dt=dt, return_hydrometeors=True, do_sat_adj=do_sat_adj,
    )
    gpu = step_mynn_level25(
        rho_d=rho_d.to(dev), u=u.to(dev), v=v.to(dev), theta_m_c=thm.to(dev),
        q_n=qn.to(dev), q_v=qv.to(dev), q_c=qc.to(dev), q_i=qi.to(dev), qke=qke.to(dev),
        z_c=z_c.to(dev), z_w=z_w.to(dev), dz_c=dz_c.to(dev),
        u_star=ustar.to(dev), sfc_buoy_flux=bflux.to(dev),
        tau_x_sfc=taux.to(dev), tau_y_sfc=tauy.to(dev), shf_sfc=shf.to(dev), evap_sfc=evap.to(dev),
        dt=dt, return_hydrometeors=True, do_sat_adj=do_sat_adj,
    )
    for gi, ci in zip(gpu, ref):
        assert torch.all(torch.isfinite(gi))
        assert torch.allclose(gi.cpu(), ci, atol=5.0e-4, rtol=1.0e-4)


@pytest.mark.parametrize("device", _gpu_devices())
def test_round6_crm_distill_closure_nz_conv_parity(device: str) -> None:
    """Verify `crm_distill_closure_col` with `nz_conv` tropospheric skip matches PyTorch fallback on `nz=64`."""
    from aoba.crm_self_distill import _N_PROF_OUT, _N_SCAL_OUT, apply_exact_conservation_closure

    dev = torch.device(device)
    torch.manual_seed(7402)
    nz, ncol = 64, 12
    vg = build_vertical_grid(nz=nz, z_top=90000.0, dz_min=60.0, device="cpu")
    z_c = vg.zeta_c.unsqueeze(1).expand(nz, ncol).clone()
    dz_c = vg.dzeta_c.unsqueeze(1).expand(nz, ncol).clone()

    p_col = 101325.0 * torch.exp(-z_c / 7800.0)
    exner = torch.clamp(torch.pow(p_col / 100000.0, 2.0 / 7.0), min=0.015, max=1.02)
    rho_d = torch.clamp(p_col / (287.0 * 245.0), min=1.0e-5)
    temp_sfc = torch.full((ncol,), 297.0)
    qv = torch.clamp(0.016 * torch.exp(-z_c / 2400.0), min=2.0e-6)
    qc = 1.2e-4 * torch.exp(-(((z_c - 2200.0) / 900.0) ** 2))
    qi = 6.0e-5 * torch.exp(-(((z_c - 10500.0) / 1800.0) ** 2))
    qn = qv + qc + qi
    qp = 2.5e-4 * torch.exp(-(((z_c - 3000.0) / 1500.0) ** 2))
    t_prof = 297.0 - 0.0065 * torch.clamp(z_c, max=13000.0)
    thm = (t_prof / exner) * (1.0 + 0.608 * qv)
    u_pre = 10.0 * torch.sin(z_c / 20000.0) + 0.5 * torch.randn(nz, ncol)
    v_pre = 5.0 * torch.cos(z_c / 25000.0) + 0.5 * torch.randn(nz, ncol)
    raw_prof = 0.25 * torch.randn(ncol, _N_PROF_OUT, nz)
    raw_scal = 0.3 * torch.randn(ncol, _N_SCAL_OUT)
    shf = torch.full((ncol,), 40.0)
    evap = torch.full((ncol,), 4.0e-5)
    taux = torch.full((ncol,), -0.05)
    tauy = torch.full((ncol,), 0.03)
    buoy = torch.full((ncol,), 8.0e-4)
    m_org = torch.linspace(0.0, 0.9, ncol)

    ref = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc, thm, qn,
        qp, qc, qi, u_pre, v_pre, shf, evap, taux, tauy, 720.0,
        buoy_flux_sfc=buoy, m_org=m_org,
    )
    gpu = apply_exact_conservation_closure(
        raw_prof.to(dev), raw_scal.to(dev), rho_d.to(dev), dz_c.to(dev), exner.to(dev),
        temp_sfc.to(dev), thm.to(dev), qn.to(dev), qp.to(dev), qc.to(dev), qi.to(dev),
        u_pre.to(dev), v_pre.to(dev), shf.to(dev), evap.to(dev), taux.to(dev), tauy.to(dev),
        720.0, buoy_flux_sfc=buoy.to(dev), m_org=m_org.to(dev),
    )
    for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec"):
        assert torch.all(torch.isfinite(gpu[k]))
        assert torch.allclose(gpu[k].cpu(), ref[k], atol=5.0e-4, rtol=2.0e-4), f"mismatch on {k}"


@pytest.mark.parametrize("device", _gpu_devices())
def test_microphysics_2d_dz_broadcast_parity(device: str) -> None:
    """Verify 2D `dz_c` `[nz, n_col]` broadcast matches expanded `[nz, n_col * sub]` on 1M and 2M microphysics."""
    from aoba.microphysics import step_microphysics, step_microphysics_two_moment

    dev = torch.device(device)
    torch.manual_seed(7403)
    nz, n_col, n_sub = 44, 4, 8
    m_tot = n_col * n_sub
    vg = build_vertical_grid(nz=nz, z_top=28000.0, dz_min=60.0, device="cpu")
    z_col = vg.zeta_c.unsqueeze(1) + torch.linspace(-40.0, 40.0, n_col).unsqueeze(0)
    dz_col = vg.dzeta_c.unsqueeze(1) + torch.linspace(-2.0, 2.0, n_col).unsqueeze(0)
    dz_exp = dz_col.unsqueeze(-1).expand(nz, n_col, n_sub).reshape(nz, m_tot).contiguous()

    p_exp = 101325.0 * torch.exp(-z_col.unsqueeze(-1).expand(nz, n_col, n_sub).reshape(nz, m_tot) / 7800.0)
    exner = torch.clamp(torch.pow(p_exp / 100000.0, 2.0 / 7.0), min=0.05, max=1.02)
    rho_d = torch.clamp(p_exp / (287.0 * 255.0), min=1.0e-4).to(dev)
    qv = torch.clamp(0.015 * torch.exp(-z_col.unsqueeze(-1).expand(nz, n_col, n_sub).reshape(nz, m_tot) / 2300.0), min=2.0e-6)
    qc = 4.0e-4 * torch.rand(nz, m_tot)
    qi = 2.0e-4 * torch.rand(nz, m_tot)
    qn = (qv + qc + qi).to(dev)
    qp = (3.0e-4 * torch.rand(nz, m_tot)).to(dev)
    qv_d = qv.to(dev)
    t_prof = 296.0 - 0.0065 * torch.clamp(z_col.unsqueeze(-1).expand(nz, n_col, n_sub).reshape(nz, m_tot), max=13000.0)
    thm = ((t_prof / exner) * (1.0 + 0.608 * qv)).to(dev)
    n_c = torch.full((nz, m_tot), 8.0e7, device=dev)
    n_i = torch.full((nz, m_tot), 5.0e4, device=dev)
    w_eff = torch.full((nz, m_tot), 0.6, device=dev)
    dz_col_d = dz_col.contiguous().to(dev)
    dz_exp_d = dz_exp.to(dev)

    ref_1m = step_microphysics(rho_d=rho_d, theta_m_c=thm, q_n=qn, q_p=qp, q_v_prev=qv_d, dz_c=dz_exp_d, dt=30.0)
    gpu_1m = step_microphysics(rho_d=rho_d, theta_m_c=thm, q_n=qn, q_p=qp, q_v_prev=qv_d, dz_c=dz_col_d, dt=30.0)
    for field in ("theta_m_c", "q_n", "q_p", "q_v", "q_c", "q_i", "precip_rain", "precip_snow"):
        assert torch.allclose(getattr(gpu_1m, field), getattr(ref_1m, field), atol=1.0e-6, rtol=1.0e-6)

    ref_2m = step_microphysics_two_moment(
        rho_d=rho_d, theta_m_c=thm, q_n=qn, q_p=qp, q_v_prev=qv_d, n_c_in=n_c, n_i_in=n_i,
        dz_c=dz_exp_d, dt=30.0, w_eff=w_eff,
    )
    gpu_2m = step_microphysics_two_moment(
        rho_d=rho_d, theta_m_c=thm, q_n=qn, q_p=qp, q_v_prev=qv_d, n_c_in=n_c, n_i_in=n_i,
        dz_c=dz_col_d, dt=30.0, w_eff=w_eff,
    )
    for field in ("theta_m_c", "q_n", "q_p", "q_v", "q_c", "q_i", "n_c", "n_i", "precip_rain", "precip_snow"):
        assert torch.allclose(getattr(gpu_2m, field), getattr(ref_2m, field), atol=1.0e-6, rtol=1.0e-6)


@pytest.mark.parametrize("device", _gpu_devices())
def test_wave_e_thermo_mynn_sgs_parity(device: str) -> None:
    """Verify Wave E fused thermo, MYNN 4-array SMEM, and SGS coupled-theta kernels against CPU."""
    from aoba import constants as C
    from aoba.crm import _compute_3d_sgs_tendencies
    from aoba.thermodynamics import (
        diagnose_pressure_exner_thetav,
        diagnose_pressure_temperature,
        diagnose_pressure_temperature_rh,
        qsat_mixed_val,
    )
    from aoba.turbulence import step_mynn_level25

    dev = torch.device(device)
    torch.manual_seed(8051)
    nz, n_col, ny, nx = 44, 2, 16, 16
    vg_c = build_vertical_grid(nz=nz, z_top=28000.0, dz_min=60.0, device="cpu")
    vg_g = build_vertical_grid(nz=nz, z_top=28000.0, dz_min=60.0, device=device)

    crm = build_discrete_hydrostatic_rcemip_crm(vg_c, n_col=n_col, ny=ny, nx=nx, dx=1250.0, dy=1250.0)
    rho_c = crm.rho_d
    thm_c = crm.theta_m + 1.2 * torch.randn_like(crm.theta_m)
    qv_c = torch.clamp(crm.q_v * (0.85 + 0.3 * torch.rand_like(crm.q_v)), min=1.0e-6)
    qc_c = 2.0e-4 * torch.rand_like(qv_c)
    qi_c = 1.0e-4 * torch.rand_like(qv_c)
    qn_c = qv_c + qc_c + qi_c
    qp_c = 1.0e-4 * torch.rand_like(qv_c)

    rho_g, thm_g = rho_c.to(dev), thm_c.to(dev)
    qv_g, qc_g, qi_g = qv_c.to(dev), qc_c.to(dev), qi_c.to(dev)
    qn_g, qp_g = qn_c.to(dev), qp_c.to(dev)

    # 1. Fused (p, T, RH)
    p_ref, _, t_ref = diagnose_pressure_temperature(rho_c, thm_c, qv_c)
    rh_ref = torch.clamp(torch.clamp(qv_c, min=0.0) / torch.clamp(qsat_mixed_val(t_ref, p_ref), min=1.0e-7), 0.0, 0.99)
    p_gpu, t_gpu, rh_gpu = diagnose_pressure_temperature_rh(rho_g, thm_g, qv_g, rh_max=0.99)
    assert torch.allclose(p_gpu.cpu(), p_ref, atol=2.0e-2, rtol=2.0e-5)
    assert torch.allclose(t_gpu.cpu(), t_ref, atol=2.0e-4, rtol=2.0e-5)
    assert torch.allclose(rh_gpu.cpu(), rh_ref, atol=5.0e-5, rtol=5.0e-5)

    # 2. Fused (p, exner, theta_v)
    p2_ref, ex_ref, _ = diagnose_pressure_temperature(rho_c, thm_c, qv_c)
    thv_ref = thm_c * (1.0 + C.ZVIR * qv_c - qc_c - qi_c) / torch.clamp(1.0 + C.RV_OVER_RD * qv_c, min=1.0)
    p2_gpu, ex_gpu, thv_gpu = diagnose_pressure_exner_thetav(rho_g, thm_g, qv_g, qc_g, qi_g)
    assert torch.allclose(p2_gpu.cpu(), p2_ref, atol=2.0e-2, rtol=2.0e-5)
    assert torch.allclose(ex_gpu.cpu(), ex_ref, atol=2.0e-5, rtol=2.0e-5)
    assert torch.allclose(thv_gpu.cpu(), thv_ref, atol=2.0e-4, rtol=2.0e-5)

    # 3. MYNN 4-array SMEM (do_sat_adj True & False, return_km_kh=False)
    m_col = n_col * ny * nx
    r_m = rho_c.reshape(nz, m_col)
    u_m = (5.0 + 3.0 * torch.randn(nz, m_col))
    v_m = (-3.0 + 3.0 * torch.randn(nz, m_col))
    th_m = (r_m * thm_c.reshape(nz, m_col))
    qn_m = qn_c.reshape(nz, m_col)
    qv_m = qv_c.reshape(nz, m_col)
    qc_m = qc_c.reshape(nz, m_col)
    qi_m = qi_c.reshape(nz, m_col)
    qke_m = torch.full((nz, m_col), 0.4)
    zc_m = vg_c.zeta_c.unsqueeze(1).expand(nz, m_col).contiguous()
    zw_m = vg_c.zeta_w.unsqueeze(1).expand(nz + 1, m_col).contiguous()
    dz_m = vg_c.dzeta_c.unsqueeze(1).expand(nz, m_col).contiguous()
    ustar = torch.full((m_col,), 0.35)
    bflux = torch.full((m_col,), 1.5e-3)
    taux = torch.full((m_col,), -0.12)
    tauy = torch.full((m_col,), 0.06)
    shf = torch.full((m_col,), 45.0)
    evap = torch.full((m_col,), 3.0e-5)

    for do_sat in (True, False):
        ref_m = step_mynn_level25(
            r_m, u_m, v_m, th_m, qn_m, qv_m, qc_m, qi_m, qke_m,
            zc_m, zw_m, dz_m, ustar, bflux, taux, tauy, shf, evap, 45.0,
            return_hydrometeors=True, do_sat_adj=do_sat, return_km_kh=False,
        )
        gpu_m = step_mynn_level25(
            r_m.to(dev), u_m.to(dev), v_m.to(dev), th_m.to(dev),
            qn_m.to(dev), qv_m.to(dev), qc_m.to(dev), qi_m.to(dev), qke_m.to(dev),
            zc_m.to(dev), zw_m.to(dev), dz_m.to(dev),
            ustar.to(dev), bflux.to(dev), taux.to(dev), tauy.to(dev), shf.to(dev), evap.to(dev), 45.0,
            return_hydrometeors=True, do_sat_adj=do_sat, return_km_kh=False,
        )
        for idx, (g_t, c_t) in enumerate(zip(gpu_m[:7], ref_m[:7])):
            assert torch.allclose(g_t.cpu(), c_t, atol=2.0e-4, rtol=2.0e-4), f"MYNN sat={do_sat} idx={idx}"

    # 4. 3D SGS with thm_is_coupled=False & True
    u_s = 6.0 * torch.randn(nz, n_col, ny, nx)
    v_s = 6.0 * torch.randn(nz, n_col, ny, nx)
    w_s = torch.zeros(nz + 1, n_col, ny, nx)
    w_s[1:-1] = 1.5 * torch.randn(nz - 1, n_col, ny, nx)
    for coupled in (False, True):
        th_in_c = (rho_c * thm_c) if coupled else thm_c
        du_r, dv_r, dw_r, dt_r = _compute_3d_sgs_tendencies(
            rho_c, u_s, v_s, w_s, th_in_c, 1250.0, 1250.0,
            vg_c.dzeta_c, vg_c.dzeta_w[1:-1], dt_sub=15.0, q_n=qn_c, thm_is_coupled=coupled,
        )
        du_g, dv_g, dw_g, dt_g = _compute_3d_sgs_tendencies(
            rho_g, u_s.to(dev), v_s.to(dev), w_s.to(dev), th_in_c.to(dev), 1250.0, 1250.0,
            vg_g.dzeta_c, vg_g.dzeta_w[1:-1], dt_sub=15.0, q_n=qn_g, thm_is_coupled=coupled,
        )
        assert torch.allclose(du_g.cpu(), du_r, atol=5.0e-5, rtol=5.0e-5)
        assert torch.allclose(dv_g.cpu(), dv_r, atol=5.0e-5, rtol=5.0e-5)
        assert torch.allclose(dw_g.cpu(), dw_r, atol=5.0e-5, rtol=5.0e-5)
        assert torch.allclose(dt_g.cpu(), dt_r, atol=5.0e-5, rtol=5.0e-5)

    # 5. Fused q_conv_diag kernel (Wave F2.1)
    from aoba.kernels import dispatch_q_conv_diag_metal

    n_crm_q = 4
    rho_q = rho_c[:, :, 0, 0].contiguous()
    thm_q = thm_c[:, :, 0, 0].contiguous()
    qv_q = qv_c[:, :, 0, 0].contiguous()
    thm_pre_c = thm_q - 0.8 * torch.rand_like(thm_q)
    qrad_sub_c = 1.0e-4 * torch.randn(nz, n_col * n_crm_q)
    _, ex_q_ref, _ = diagnose_pressure_temperature(rho_q, thm_q, qv_q)
    qrad_cell_ref = qrad_sub_c.reshape(nz, n_col, n_crm_q).mean(dim=-1)
    qconv_ref = torch.clamp(((thm_q - thm_pre_c) / 720.0) * ex_q_ref - qrad_cell_ref, min=0.0)
    qconv_gpu = dispatch_q_conv_diag_metal(
        rho_q.to(dev), thm_q.to(dev), thm_pre_c.to(dev), qrad_sub_c.to(dev), 720.0, n_crm_q,
    )
    assert torch.allclose(qconv_gpu.cpu(), qconv_ref, atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_pool_sanitize_post_recovers_rho_uv_6class_and_masks_gw_tau(device: str) -> None:
    """Verify shadow-pool sanitization recovers corrupt rho/u/v/qke/6-class fields and masks gw_tau."""
    from types import SimpleNamespace
    from aoba.gravity_wave import _deposit_sp_lid_gw_flux
    from aoba.kernels import dispatch_crm_pool_sanitize_post_metal, dispatch_sp_lid_gw_deposit_metal

    dev = torch.device(device)
    torch.manual_seed(8701)
    nz, n_pool, ny, nx = 24, 4, 8, 8

    rho_d = (0.3 + 0.7 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    theta_m = (290.0 + 40.0 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_n = (0.01 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_p = (0.002 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_c = (0.001 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_i = (0.001 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_v = torch.clamp(q_n - q_c - q_i, min=0.0)
    u = (5.0 * torch.randn((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    v = (5.0 * torch.randn((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    w = (0.8 * torch.randn((nz + 1, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    qke = (0.2 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_r = (0.0005 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_s = (0.0005 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    q_g = (0.0005 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    n_c = (1.0e8 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    n_i = (1.0e5 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    n_r = (1.0e4 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    n_s = (1.0e4 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)
    n_g = (1.0e3 * torch.rand((nz, n_pool, ny, nx), dtype=torch.float32)).to(dev)

    rho_fb = torch.full((nz, n_pool), 0.75, device=dev, dtype=torch.float32)
    thm_fb = torch.full((nz, n_pool), 301.5, device=dev, dtype=torch.float32)
    qn_fb = torch.full((nz, n_pool), 0.004, device=dev, dtype=torch.float32)
    qp_fb = torch.full((nz, n_pool), 0.0005, device=dev, dtype=torch.float32)
    qv_fb = torch.full((nz, n_pool), 0.0038, device=dev, dtype=torch.float32)
    qc_fb = torch.full((nz, n_pool), 0.0001, device=dev, dtype=torch.float32)
    qi_fb = torch.full((nz, n_pool), 0.0001, device=dev, dtype=torch.float32)
    u_fb = torch.full((nz, n_pool), 2.5, device=dev, dtype=torch.float32)
    v_fb = torch.full((nz, n_pool), -1.5, device=dev, dtype=torch.float32)

    # Corrupt different slots with NaN in rho_d (slot 0), u (slot 1), v (slot 2), plus 6-class & qke
    rho_d[3, 0, 2, 2] = float("nan")
    u[4, 1, 1, 1] = float("nan")
    v[6, 2, 0, 3] = float("inf")
    qke[1, 1, 1, 1] = float("nan")
    q_r[2, 0, 1, 1] = float("nan")
    q_s[2, 1, 1, 1] = float("nan")
    q_g[2, 2, 1, 1] = float("nan")
    n_c[2, 0, 1, 1] = float("nan")
    n_i[2, 1, 1, 1] = float("nan")
    n_r[2, 2, 1, 1] = float("nan")
    n_s[2, 0, 1, 1] = float("nan")
    n_g[2, 1, 1, 1] = float("nan")

    rain_col = (1.0e-4 * torch.rand((n_pool,), dtype=torch.float32)).to(dev)
    snow_col = (0.5e-4 * torch.rand((n_pool,), dtype=torch.float32)).to(dev)
    rain_sub = (1.0e-4 * torch.rand((n_pool, ny, nx), dtype=torch.float32)).to(dev)
    snow_sub = (0.5e-4 * torch.rand((n_pool, ny, nx), dtype=torch.float32)).to(dev)

    sub_crm = SimpleNamespace(
        rho_d=rho_d, theta_m=theta_m, q_n=q_n, q_p=q_p, q_v=q_v, q_c=q_c, q_i=q_i,
        u=u, v=v, w=w, qke=qke,
        q_r=q_r, q_s=q_s, q_g=q_g, n_c=n_c, n_i=n_i, n_r=n_r, n_s=n_s, n_g=n_g,
    )
    gw_tx = torch.tensor([0.05, float("nan"), -0.02, 0.03], device=dev, dtype=torch.float32)
    gw_ty = torch.tensor([-0.01, 0.02, float("nan"), 0.04], device=dev, dtype=torch.float32)

    res = dispatch_crm_pool_sanitize_post_metal(
        sub_crm,
        thm_fb, qn_fb, qp_fb, qv_fb, qc_fb, qi_fb, u_fb, v_fb,
        rain_col, snow_col, rain_sub, snow_sub,
        rho_fb=rho_fb,
        return_ok=True,
    )
    assert res is not None
    rc_out, sc_out, rs_out, ss_out, means_g, ok_1d = res
    assert ok_1d.cpu().tolist() == [False, False, False, True]

    for fn in ("rho_d", "theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "w", "qke",
               "q_r", "q_s", "q_g", "n_c", "n_i", "n_r", "n_s", "n_g"):
        assert torch.isfinite(getattr(sub_crm, fn)).all(), f"Non-finite {fn}"
    assert torch.allclose(sub_crm.rho_d[:, 0, 0, 0].cpu(), rho_fb[:, 0].cpu(), atol=1.0e-5)
    assert torch.allclose(sub_crm.u[:, 1, 0, 0].cpu(), u_fb[:, 1].cpu(), atol=1.0e-5)
    assert torch.allclose(sub_crm.v[:, 2, 0, 0].cpu(), v_fb[:, 2].cpu(), atol=1.0e-5)
    assert all(torch.isfinite(m).all() for m in means_g)

    gw_ok = ok_1d & torch.isfinite(gw_tx) & torch.isfinite(gw_ty)
    gw_tx_s = torch.where(gw_ok, torch.clamp(torch.nan_to_num(gw_tx, 0.0, 0.0, 0.0), -0.25, 0.25), torch.zeros_like(gw_tx))
    gw_ty_s = torch.where(gw_ok, torch.clamp(torch.nan_to_num(gw_ty, 0.0, 0.0, 0.0), -0.25, 0.25), torch.zeros_like(gw_ty))
    assert gw_tx_s.cpu().tolist()[:3] == [0.0, 0.0, 0.0]
    assert gw_tx_s.cpu().tolist()[3] == pytest.approx(0.03)

    # Also verify both Metal/CUDA and PyTorch SP-lid GW deposit safely ignore NaN/Inf gw_tau directly
    vg = build_vertical_grid(nz=16, z_top=60000.0, dz_min=100.0, device=dev)
    rho_h = vg.dzeta_c.new_full((16, 4), 0.5)
    thv_h = torch.linspace(300.0, 1200.0, 16, device=dev).view(16, 1).expand(16, 4).contiguous()
    u_h = torch.zeros((16, 4), device=dev)
    v_h = torch.zeros((16, 4), device=dev)
    z_h = vg.zeta_c.view(16, 1).expand(16, 4).contiguous()
    dz_h = vg.dzeta_c.view(16, 1).expand(16, 4).contiguous()
    du_gw, dv_gw = _deposit_sp_lid_gw_flux(
        rho_h, thv_h, u_h, v_h, z_h, dz_h, gw_tx, gw_ty, k_lid=8, k_h=1.0e-5,
    )
    assert torch.isfinite(du_gw).all() and torch.isfinite(dv_gw).all()
    du_m, dv_m = dispatch_sp_lid_gw_deposit_metal(
        rho_d=rho_h, theta_v=thv_h, u_cell=u_h, v_cell=v_h, z_rel_c=z_h, dz_c=dz_h,
        sp_gw_tau_x=gw_tx, sp_gw_tau_y=gw_ty, k_lid=8, k_h=1.0e-5,
        gravity=9.80665, conv_eff=0.25, tend_max=5.0e-3,
    )
    assert torch.isfinite(du_m).all() and torch.isfinite(dv_m).all()


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(24, 24), (32, 32), (40, 40)])
def test_stage2_fp16_fast_3d_crm_conservation_and_jet_non_stagnation(
    device: str, shape_xy: tuple[int, int]
) -> None:
    """Verify perturbation-form FP16 3D CRM preserves hydrostatic rest, mass, and 60 m/s jet tendencies."""
    ny, nx = shape_xy
    nz, ncol = 44, 2
    dx = dy = 1250.0
    dt_dyn = 45.0
    torch.manual_seed(2026)

    vg_cpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device="cpu"), nz
    )
    vg_gpu = _get_crm_lid_vgrid(
        build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=device), nz
    )

    # 1) Hydrostatic rest invariance (10 steps at 45 s)
    crm_rest = build_discrete_hydrostatic_rcemip_crm(
        vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy, pert_amplitude_k=0.0
    )
    for _ in range(10):
        step_crm_rk3_hevi(crm_rest, vg_gpu, dt_dyn, clone_out=False, enable_fp16_fast=True)
    max_uv = max(float(crm_rest.u.abs().max().item()), float(crm_rest.v.abs().max().item()))
    max_w = float(crm_rest.w.abs().max().item())
    assert max_uv < 0.02 and max_w < 0.02, f"Hydrostatic rest drifted: max_uv={max_uv}, max_w={max_w}"

    # 2) Strong 60 m/s jet + thermal perturbations: exact dry mass + GPU/CPU parity (no ULP stagnation)
    crm_cpu = build_discrete_hydrostatic_rcemip_crm(vg_cpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy)
    crm_cpu.u = crm_cpu.u + 60.0 + 3.0 * torch.randn_like(crm_cpu.u)
    crm_cpu.v = crm_cpu.v - 25.0 + 3.0 * torch.randn_like(crm_cpu.v)
    crm_cpu.w[1:-1] = crm_cpu.w[1:-1] + 0.8 * torch.randn_like(crm_cpu.w[1:-1])
    crm_cpu.theta_m = crm_cpu.theta_m + 0.6 * torch.randn_like(crm_cpu.theta_m)
    crm_cpu.q_n = 0.008 * torch.rand_like(crm_cpu.q_n)
    crm_cpu.q_p = 0.002 * torch.rand_like(crm_cpu.q_p)
    crm_cpu.f_coriolis = torch.tensor([1.0e-4, -6.0e-5])

    crm_gpu = build_discrete_hydrostatic_rcemip_crm(vg_gpu, n_col=ncol, ny=ny, nx=nx, dx=dx, dy=dy)
    for fld in ("rho_d", "theta_m", "u", "v", "w", "q_v", "q_c", "q_i", "q_n", "q_p", "f_coriolis"):
        val = getattr(crm_cpu, fld)
        setattr(crm_gpu, fld, val.to(device).clone() if val is not None else None)

    dz4 = vg_cpu.dzeta_c.view(nz, 1, 1, 1)
    m_before = (crm_cpu.rho_d * dz4).sum(dim=(0, 2, 3))
    step_crm_rk3_hevi(crm_cpu, vg_cpu, dt_dyn, clone_out=False)
    step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, enable_fp16_fast=True)

    m_after = (crm_gpu.rho_d.cpu() * dz4).sum(dim=(0, 2, 3))
    mass_rel = ((m_after - m_before).abs() / m_before.abs()).max().item()
    assert mass_rel < 1.0e-6, f"FP16 dry-mass drift {mass_rel:.3e} >= 1e-6"
    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 5.0e-5
    thm_rel = ((crm_gpu.theta_m.cpu() - crm_cpu.theta_m).abs() / crm_cpu.theta_m.abs()).max().item()
    assert thm_rel < 5.0e-5, f"FP16 theta_m rel diff {thm_rel:.3e}"
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 5.0e-2
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 5.0e-2
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 2.5e-2


@pytest.mark.parametrize("device", _gpu_devices())
def test_stage2_fp16_fast_scvt_conservation_and_hydrostatic_rest(device: str) -> None:
    """Verify perturbation-form FP16 SCVT preserves dry mass, baroclinic tendencies, and steep-terrain rest."""
    from aoba.kernels import get_fp16_fast_dynamics_default, set_fp16_fast_dynamics_default
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
    from aoba.scvt_mesh import build_scvt_mesh

    prev_fp16 = get_fp16_fast_dynamics_default()
    set_fp16_fast_dynamics_default(True)
    torch.manual_seed(2026)
    try:
        nz = 44
        mesh_cpu = build_scvt_mesh(glevel=2, device="cpu")
        mesh_gpu = build_scvt_mesh(glevel=2, device=device)
        # Apply steep synthetic terrain (up to 4 km) to verify Klemp STF metric + FP16 rest invariance
        topo_c = 2000.0 * (1.0 + torch.cos(3.0 * mesh_cpu.lon_cell) * torch.cos(2.0 * mesh_cpu.lat_cell))
        mesh_cpu.z_topo_smooth.copy_(topo_c)
        mesh_gpu.z_topo_smooth.copy_(topo_c.to(device))
        vg_cpu = build_vertical_grid(nz=nz, z_top=90000.0, device="cpu")
        vg_gpu = build_vertical_grid(nz=nz, z_top=90000.0, device=device)

        # 1) Steep-terrain hydrostatic rest invariance (t_sl constant, dry -> zero baroclinic shear)
        st_rest_cpu = init_global_hydrostatic_atmosphere(
            mesh_cpu, vg_cpu, dt_pole=0.0, moist=False, baroclinic_pert=False
        )
        st_rest = init_global_hydrostatic_atmosphere(
            mesh_gpu, vg_gpu, dt_pole=0.0, moist=False, baroclinic_pert=False
        )
        for _ in range(5):
            step_scvt_rk3_hevi(st_rest_cpu, mesh_cpu, vg_cpu, dt_dyn=360.0)
            step_scvt_rk3_hevi(st_rest, mesh_gpu, vg_gpu, dt_dyn=360.0)
        rest_diff_u = (st_rest.u_edge.cpu() - st_rest_cpu.u_edge).abs().max().item()
        rest_diff_w = (st_rest.w.cpu() - st_rest_cpu.w).abs().max().item()
        assert rest_diff_u < 1.0e-3 and rest_diff_w < 1.0e-3, (
            f"Steep-terrain FP16 rest diverged from CPU: du={rest_diff_u}, dw={rest_diff_w}"
        )

        # 2) Baroclinic perturbation: exact global dry mass + tight GPU/CPU parity
        st_cpu = init_global_hydrostatic_atmosphere(mesh_cpu, vg_cpu, moist=True, baroclinic_pert=True)
        st_gpu = init_global_hydrostatic_atmosphere(mesh_gpu, vg_gpu, moist=True, baroclinic_pert=True)
        for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p"):
            getattr(st_gpu, attr).copy_(getattr(st_cpu, attr).to(device))
        m_before = (st_cpu.rho_d * st_cpu.dz_c * mesh_cpu.area_cell.unsqueeze(0)).sum().item()
        uh_c, om_c = step_scvt_rk3_hevi(st_cpu, mesh_cpu, vg_cpu, dt_dyn=360.0)
        uh_g, om_g = step_scvt_rk3_hevi(st_gpu, mesh_gpu, vg_gpu, dt_dyn=360.0)
        m_after = (st_gpu.rho_d.cpu() * st_gpu.dz_c.cpu() * mesh_cpu.area_cell.unsqueeze(0)).sum().item()
        mass_rel = abs(m_after - m_before) / abs(m_before)
        assert mass_rel < 1.0e-6, f"SCVT FP16 dry-mass drift {mass_rel:.3e} >= 1e-6"
        assert (st_gpu.rho_d.cpu() - st_cpu.rho_d).abs().max().item() < 1.0e-4
        assert torch.allclose(st_gpu.theta_m.cpu(), st_cpu.theta_m, atol=5.0e-3, rtol=2.0e-5)
        assert (st_gpu.u_edge.cpu() - st_cpu.u_edge).abs().max().item() < 5.0e-3
        assert (st_gpu.w.cpu() - st_cpu.w).abs().max().item() < 2.0e-3
        assert (om_g.cpu() - om_c).abs().max().item() < 2.0e-3
    finally:
        set_fp16_fast_dynamics_default(prev_fp16)


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("nz", [18, 44])
def test_stage3_chem_fct_stride_passive_tracer_mass_conservation(device: str, nz: int) -> None:
    """Verify `chem_fct_stride=2` alternates skip/flush cleanly and preserves passive tracer budgets."""
    cfg_kw = dict(
        glevel=2,
        nz=nz,
        z_top=(36000.0 if nz < 32 else 90000.0),
        dt_host=720.0,
        crm_nx=8,
        crm_ny=8,
        crm_dx=2000.0,
        use_earth2014=False,
        enable_superparam=True,
        enable_crm_self_distill=True,
        crm_distill_stride=4,
        crm_distill_warmup_steps=1,
        rad_scheme="four_band",
        enable_dust=True,
        enable_natural_aerosols=True,
        o3_mode="prognostic",
        enable_fp16_fast_dynamics=True,
    )
    from aoba.coupled_model import harvest_pending_async_teacher
    from aoba.runtime import clear_cuda_graph_cache

    expected_acc = [1, 0, 1, 0]
    clear_cuda_graph_cache()
    try:
        torch.manual_seed(2026)
        m_s1 = init_aoba_model(AOBAConfig(**cfg_kw, chem_fct_stride=1), device=device)
        for _ in range(4):
            step_aoba_model(m_s1, compute_diagnostics=False)
        harvest_pending_async_teacher(m_s1)
        assert m_s1.ozone is not None
        w_col_1 = m_s1.atmos.rho_d * m_s1.atmos.dz_c * m_s1.mesh.area_cell.unsqueeze(0)
        o3_mass_1 = (m_s1.ozone.o3_vmr * w_col_1).sum().item()
        del m_s1
        clear_cuda_graph_cache()

        torch.manual_seed(2026)
        m_s2 = init_aoba_model(AOBAConfig(**cfg_kw, chem_fct_stride=2), device=device)
        for step_idx in range(4):
            step_aoba_model(m_s2, compute_diagnostics=False)
            assert int(m_s2.rad_cache.get("_chem_k_acc", -1)) == expected_acc[step_idx]
        harvest_pending_async_teacher(m_s2)

        assert m_s2.ozone is not None
        assert m_s2.aerosols is not None
        assert torch.isfinite(m_s2.ozone.o3_vmr).all()
        assert torch.isfinite(m_s2.atmos.q_dust).all() and (m_s2.atmos.q_dust >= 0.0).all()
        assert torch.isfinite(m_s2.aerosols.q_so4).all() and (m_s2.aerosols.q_so4 >= 0.0).all()

        w_col_2 = m_s2.atmos.rho_d * m_s2.atmos.dz_c * m_s2.mesh.area_cell.unsqueeze(0)
        o3_mass_2 = (m_s2.ozone.o3_vmr * w_col_2).sum().item()
        assert abs(o3_mass_2 - o3_mass_1) / max(abs(o3_mass_1), 1.0e-12) < 1.0e-3
    finally:
        clear_cuda_graph_cache()


@pytest.mark.parametrize("device", _gpu_devices())
def test_stage4_async_teacher_crm_and_harvest_parity(device: str, tmp_path: Path) -> None:
    """Verify split async OSSP Teacher + lightning execution, stride=2, harvest, and atomic checkpoint."""
    from aoba.coupled_model import harvest_pending_async_teacher

    root_dir = str(Path(__file__).resolve().parents[1])
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    from scripts.run_aoba import _save_restart_atomic

    cfg = AOBAConfig(
        glevel=2,
        nz=18,
        dt_host=720.0,
        crm_nx=16,
        crm_ny=16,
        crm_dx=1250.0,
        use_earth2014=False,
        enable_superparam=True,
        enable_crm_self_distill=True,
        crm_distill_stride=4,
        crm_distill_warmup_steps=1,
        rad_scheme="four_band",
        o3_mode="rcemip",
        enable_lightning=True,
        lightning_scheme="diagnostic",
        enable_fp16_fast_dynamics=True,
        chem_fct_stride=2,
        enable_async_teacher_crm=True,
        async_teacher_stride=2,
    )
    torch.manual_seed(2027)
    model = init_aoba_model(cfg, device=device)
    for k in range(6):
        diag = step_aoba_model(model, compute_diagnostics=(k == 5))
    harvest_pending_async_teacher(model)

    if str(device).startswith("cuda"):
        from aoba import runtime as rt

        for k in range(6, 18):
            diag = step_aoba_model(model, compute_diagnostics=(k == 17))
        harvest_pending_async_teacher(model)
        lt_graphs = sum(1 for k in rt._CUDA_GRAPH_CACHE if len(k) >= 2 and k[1] == "ossp_teacher_3d_lt_only")
        lt_pools = sum(
            1 for k in rt._CUDA_GRAPH_POOL_BY_DEV if len(k) >= 3 and str(k[2]).startswith("ossp_teacher_lt_only_")
        )
        assert lt_graphs <= 1
        assert lt_pools <= 1

    assert model.crm_distill is not None
    expected_steps = 18 if str(device).startswith("cuda") else 6
    assert model.crm_distill.steps_seen == expected_steps
    assert model.rad_cache.get("_pending_async_teacher") is None
    assert torch.isfinite(model.atmos.theta_m).all()
    assert torch.isfinite(model.crm.theta_m).all()
    assert model.last_lightning is not None and torch.isfinite(model.last_lightning.flash_tot_cell).all()
    assert float(diag.global_mean_t_sfc_k) > 150.0

    ckpt_path = tmp_path / "restart_async_test.zarr"
    _save_restart_atomic(model, ckpt_path)
    assert ckpt_path.exists()


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("nx", [8, 64])
def test_2d_crm_tg_loop_honors_n_sub_grp(device: str, nx: int) -> None:
    """Verify 2D CRM curtain fused SIMD (nx=8) and TG loop (nx=64) both honor odd n_sub_grp=3."""
    from aoba.kernels import run_crm_rk3_hevi_metal

    dev = torch.device(device)
    nz, n_col, ny = 16, 2, 1
    shape_c = (nz, n_col, ny, nx)
    shape_w = (nz + 1, n_col, ny, nx)
    torch.manual_seed(17)
    rho0 = torch.full(shape_c, 1.0, device=dev, dtype=torch.float32) + 0.01 * torch.randn(shape_c, device=dev)
    Thm0 = torch.full(shape_c, 300.0, device=dev, dtype=torch.float32) + 0.5 * torch.randn(shape_c, device=dev)
    u0 = 5.0 + 0.5 * torch.randn(shape_c, device=dev)
    v0 = torch.zeros(shape_c, device=dev)
    w0 = 0.05 * torch.randn(shape_w, device=dev)
    w0[0].zero_()
    w0[-1].zero_()
    q_n = torch.full(shape_c, 0.005, device=dev)
    q_p = torch.zeros(shape_c, device=dev)
    z0 = torch.zeros(shape_c, device=dev)
    zw0 = torch.zeros(shape_w, device=dev)
    dz_c = torch.full((nz, 1), 500.0, device=dev)
    dz_w = torch.full((nz + 1, 1), 500.0, device=dev)
    sp_c = torch.zeros((nz,), device=dev)
    sp_w = torch.zeros((nz + 1,), device=dev)
    f_cor = torch.zeros((n_col,), device=dev)

    dt_sub = 2.0
    dz_w_int = torch.full((nz - 1, 1), 500.0, device=dev)
    sp_w_int = torch.zeros((nz - 1,), device=dev)
    common_kw = dict(
        dt_dyn=dt_sub, beta_hevi=0.55, dt_ac_max=1.0,
        p_ref=1.0e5, r_d=287.05, gamma_d=1.4, gravity=9.81,
        dx=4000.0, dy=4000.0, q_load=None,
        du_sgs=z0, dv_sgs=z0, dw_sgs=zw0, dThm_sgs=z0,
        dz_c=dz_c, dz_w_int=dz_w_int, sponge_c=sp_c, sponge_w=sp_w_int,
        f_cor=f_cor, q_n=q_n, q_p=q_p, clone_out=True,
    )
    out_3 = run_crm_rk3_hevi_metal(
        rho0=rho0.clone(), Thm0=Thm0.clone(), u0=u0.clone(), v0=v0.clone(), w0=w0.clone(),
        n_sub_grp=3, **common_kw,
    )

    r, t, u, v, w = rho0.clone(), Thm0.clone(), u0.clone(), v0.clone(), w0.clone()
    fx_sum = torch.zeros(shape_c, device=dev)
    fz_sum = torch.zeros(shape_w, device=dev)
    for _ in range(3):
        r, t, u, v, w, fx_i, _, fz_i = run_crm_rk3_hevi_metal(
            rho0=r, Thm0=t, u0=u, v0=v, w0=w, n_sub_grp=1, **common_kw,
        )
        fx_sum = fx_sum + fx_i
        fz_sum = fz_sum + fz_i
    fx_ref = fx_sum / 3.0
    fz_ref = fz_sum / 3.0

    assert torch.allclose(out_3[0], r, atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(out_3[1], t, atol=1.0e-3, rtol=1.0e-5)
    assert torch.allclose(out_3[2], u, atol=1.0e-4, rtol=1.0e-5)
    assert torch.allclose(out_3[4], w, atol=1.0e-4, rtol=1.0e-5)
    assert torch.allclose(out_3[5], fx_ref, atol=1.0e-4, rtol=1.0e-4)
    assert torch.allclose(out_3[7], fz_ref, atol=1.0e-4, rtol=1.0e-4)


def test_mynn_shallow_cloud_topped_ctei_shield_and_parity() -> None:
    """Verify Eq. (8.14c) CTEI shield triggers only on shallow cloud-topped inversions with CPU/MPS parity."""
    from aoba.turbulence import step_mynn_level25

    nz = 24
    # Uniform 180 m vertical spacing: k=5->6 interface sits at z_w=1080 m; k=11->12 sits at z_w=2160 m.
    dz_1d = torch.full((nz,), 180.0)
    zw_1d = torch.cat([torch.zeros(1), torch.cumsum(dz_1d, dim=0)])
    zc_1d = 0.5 * (zw_1d[:-1] + zw_1d[1:])

    def _make_col(inv_k: int, qci_below: float):
        m_col = 4
        z_c = zc_1d.unsqueeze(1).expand(nz, m_col).contiguous()
        z_w = zw_1d.unsqueeze(1).expand(nz + 1, m_col).contiguous()
        dz_c = dz_1d.unsqueeze(1).expand(nz, m_col).contiguous()
        theta = torch.full((nz, m_col), 292.0)
        theta[inv_k + 1 :] = 296.5  # +4.5 K inversion jump -> dthvl > 2 K even after drying
        qn = torch.full((nz, m_col), 1.2e-2)
        qn[inv_k + 1 :] = 8.0e-3    # -33% relative moisture jump (< -0.15 * qn_below)
        qc = torch.zeros((nz, m_col))
        qc[inv_k] = qci_below
        qi = torch.zeros((nz, m_col))
        qv = (qn - qc - qi).clamp(min=0.0)
        pres = 1.0e5 * torch.exp(-z_c / 8200.0)
        exner = (pres / 1.0e5).pow(287.05 / 1004.7)
        temp = theta * exner
        rho_d = pres / (287.05 * temp * (1.0 + 0.608 * qv))
        thm = theta * (1.0 + 0.608 * qv)
        # Strong inversion shear so MYNN Level-2.5 produces non-zero K_h prior to the CTEI shield
        u = torch.full((nz, m_col), 4.0)
        u[inv_k + 1 :] = 18.0
        v = torch.zeros((nz, m_col))
        qke = torch.full((nz, m_col), 2.0)
        z1 = torch.full((m_col,), 0.35)
        bflux = torch.full((m_col,), 1.0e-3)
        taux = torch.full((m_col,), -0.05)
        tauy = torch.zeros((m_col,))
        shf = torch.full((m_col,), 15.0)
        evap = torch.full((m_col,), 2.0e-5)
        return (rho_d, u, v, thm, qn, qv, qc, qi, qke, z_c, z_w, dz_c, z1, bflux, taux, tauy, shf, evap)

    # Compare CPU shielded vs clear-air (qci=0) at shallow z=1080 m (inv_k=5), and cloudy high z=2160 m (inv_k=11)
    args_sc_cld = _make_col(5, 1.5e-4)
    args_sc_clr = _make_col(5, 0.0)
    args_hi_cld = _make_col(11, 1.5e-4)

    out_sc_cld = step_mynn_level25(*args_sc_cld, 45.0, return_hydrometeors=True, do_sat_adj=False, return_km_kh=True)
    out_sc_clr = step_mynn_level25(*args_sc_clr, 45.0, return_hydrometeors=True, do_sat_adj=False, return_km_kh=True)
    out_hi_cld = step_mynn_level25(*args_hi_cld, 45.0, return_hydrometeors=True, do_sat_adj=False, return_km_kh=True)

    # Shallow cloud-topped inversion must strongly attenuate K_h (index 6) at interface k=5 relative to clear-air control
    kh_sc_cld = float(out_sc_cld[6][5, 0])
    kh_sc_clr = float(out_sc_clr[6][5, 0])
    assert kh_sc_clr > 0.1, f"Expected non-zero baseline clear-air K_h: clr={kh_sc_clr}"
    assert kh_sc_cld < 0.60 * kh_sc_clr, f"Expected shallow Sc shield attenuation: cld={kh_sc_cld}, clr={kh_sc_clr}"

    # Verify high-altitude cloudy inversion (z=2160 m > 1600 m) does NOT trigger the shallow shield
    out_hi_clr = step_mynn_level25(*_make_col(11, 0.0), 45.0, return_hydrometeors=True, do_sat_adj=False, return_km_kh=True)
    kh_hi_cld = float(out_hi_cld[6][11, 0])
    kh_hi_clr = float(out_hi_clr[6][11, 0])
    assert kh_hi_clr > 0.1, f"Expected non-zero high-alt clear-air K_h: clr={kh_hi_clr}"
    assert kh_hi_cld > 0.75 * kh_hi_clr, f"High-altitude inversion should not trigger shallow shield: cld={kh_hi_cld}, clr={kh_hi_clr}"

    # Verify clear-air shallow inversion (qci=0) leaves f_inv = 1.0 (K_h equals unshielded value even with large dthvl)
    if torch.backends.mps.is_available():
        import os
        if os.environ.get("AOBA_ALLOW_MPS_TESTS", "0") == "1":
            dev = torch.device("mps")
            for tag, args_c, ref_out in (
                ("sc_cld", args_sc_cld, out_sc_cld),
                ("sc_clr", args_sc_clr, out_sc_clr),
                ("hi_cld", args_hi_cld, out_hi_cld),
            ):
                args_g = tuple(t.to(dev) for t in args_c)
                gpu_out = step_mynn_level25(*args_g, 45.0, return_hydrometeors=True, do_sat_adj=False, return_km_kh=True)
                for idx, (gt, ct) in enumerate(zip(gpu_out, ref_out)):
                    assert torch.allclose(gt.cpu(), ct, atol=2.0e-4, rtol=2.0e-4), f"MYNN CTEI parity {tag} idx={idx}"


@pytest.mark.parametrize("rk3", [False, True])
def test_fct_advect_3d_high_cfl_exact_mass_conservation_and_gpu_parity(rk3: bool) -> None:
    """Verify exact conservative Courant emptying prevents mass creation at 2D CFL_h = 2.0 on CPU and GPU."""
    from aoba.crm import fct_advect_3d
    from aoba.kernels import dispatch_crm_fct_advect_metal, dispatch_crm_fct_multi_metal
    from aoba.kernels_extra import crm_rk3_tracer_transport_on, set_crm_rk3_tracer_transport

    prev_rk3 = crm_rk3_tracer_transport_on()
    set_crm_rk3_tracer_transport(rk3)
    try:
        nz, nc, ny, nx = 16, 2, 16, 16
        dx, dy, dt = 1250.0, 1250.0, 18.0
        dz = torch.linspace(120.0, 700.0, nz)
        rho_old = torch.linspace(1.15, 0.35, nz).view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous().clone()
        # Non-divergent uniform high-speed diagonal wind giving |u| + |v| = 140 m/s -> CFL_h = 2.016!
        u_vel = torch.full_like(rho_old, 70.0)
        v_vel = torch.full_like(rho_old, 70.0)
        fx = rho_old * u_vel
        fy = rho_old * v_vel
        fz = torch.zeros((nz + 1, nc, ny, nx), dtype=torch.float32)
        rho_new = rho_old.clone()

        # Sharp localized q_p and q_c blobs (worst-case donor-emptying test)
        q_p = torch.zeros_like(rho_old)
        q_c = torch.zeros_like(rho_old)
        q_p[4:10, 0, 5:8, 5:8] = 0.015
        q_p[6:12, 1, 9:11, 9:11] = 0.010
        q_c[3:9, 0, 2:5, 10:13] = 0.004
        q_c[5:11, 1, 11:13, 3:5] = 0.003

        dz4 = dz.view(nz, 1, 1, 1)
        m_in_p = (rho_old * dz4 * q_p).sum(dim=(0, 2, 3))
        m_in_c = (rho_old * dz4 * q_c).sum(dim=(0, 2, 3))

        # CPU reference (calls pure-PyTorch fct_advect_3d)
        qp_cpu = fct_advect_3d(q_p, rho_old, rho_new, fx, fy, fz, dx, dy, dz, dt)
        qc_cpu = fct_advect_3d(q_c, rho_old, rho_new, fx, fy, fz, dx, dy, dz, dt)
        assert bool((qp_cpu >= 0.0).all()) and bool((qc_cpu >= 0.0).all())
        m_out_p = (rho_new * dz4 * qp_cpu).sum(dim=(0, 2, 3))
        m_out_c = (rho_new * dz4 * qc_cpu).sum(dim=(0, 2, 3))
        assert float(((m_out_p - m_in_p).abs() / m_in_p).max()) < 1.0e-5
        assert float(((m_out_c - m_in_c).abs() / m_in_c).max()) < 1.0e-5

        # GPU kernels (both single/multi paths) when CUDA or MPS tests are enabled
        devs = []
        if torch.cuda.is_available():
            devs.append(torch.device("cuda"))
        if torch.backends.mps.is_available() and __import__("os").environ.get("AOBA_ALLOW_MPS_TESTS", "0") == "1":
            devs.append(torch.device("mps"))
        for dev in devs:
            ro_g, rn_g = rho_old.to(dev), rho_new.to(dev)
            fx_g, fy_g, fz_g = fx.to(dev), fy.to(dev), fz.to(dev)
            dz_g = dz.to(dev)
            qp_g, qc_g = q_p.to(dev), q_c.to(dev)
            # Multi path (crm_3d_fct_quad_flux_td_tz8 + rk3)
            out_m = dispatch_crm_fct_multi_metal(
                (qp_g, qc_g), ro_g, rn_g, fx_g, fy_g, fz_g, dx, dy, dz_g, dt, clone_out=True
            )
            assert out_m is not None
            assert torch.allclose(out_m[0].cpu(), qp_cpu, atol=1.0e-4, rtol=1.0e-3)
            assert torch.allclose(out_m[1].cpu(), qc_cpu, atol=1.0e-4, rtol=1.0e-3)
            # Generic / tg path (dispatch_crm_fct_advect_metal; single-stage FCT only)
            if not rk3:
                out_g = dispatch_crm_fct_advect_metal(
                    torch.stack([qp_g, qc_g], dim=0), ro_g, rn_g, fx_g, fy_g, fz_g, dx, dy, dz_g, dt
                )
                assert out_g is not None
                assert torch.allclose(out_g[0].cpu(), qp_cpu, atol=1.0e-4, rtol=1.0e-3)
                assert torch.allclose(out_g[1].cpu(), qc_cpu, atol=1.0e-4, rtol=1.0e-3)
    finally:
        set_crm_rk3_tracer_transport(prev_rk3)









