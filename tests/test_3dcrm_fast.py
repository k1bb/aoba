"""Tests for threadgroup-fused 3D CRM Zalesak FCT, RK3-HEVI, lightning horizontal advection, and CUDA Graph lifecycle."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pytest
import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.crm import (
    _get_crm_lid_vgrid,
    build_discrete_hydrostatic_rcemip_crm,
    fct_advect_3d,
    step_coupled_crm_rce,
    step_crm_rk3_hevi,
)
from aoba.kernels import _all_shader_src, _get_gpu_lib, dispatch_crm_fct_multi_metal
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
@pytest.mark.parametrize("shape_xy", [(8, 8), (16, 16), (6, 6), (18, 18), (24, 24), (32, 32)])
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
@pytest.mark.parametrize("shape_xy", [(8, 8), (16, 16), (6, 6), (24, 24), (32, 32)])
@pytest.mark.parametrize("with_coriolis", [False, True])
def test_3d_rk3_hevi_gpu_cpu_parity(
    device: str, shape_xy: tuple[int, int], with_coriolis: bool
) -> None:
    """Verify fused 3D stage-prep & HEVI acoustic kernels match CPU RK3-HEVI across substeps."""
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
        fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, 15.0, clone_out=False)

    assert (crm_gpu.rho_d.cpu() - crm_cpu.rho_d).abs().max().item() < 5.0e-5
    assert (crm_gpu.theta_m.cpu() - crm_cpu.theta_m).abs().max().item() < 5.0e-4
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 4.5e-4
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 4.5e-4
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 4.5e-4
    assert (fx_g.cpu() - fx_c).abs().max().item() < 4.5e-4
    assert (fy_g.cpu() - fy_c).abs().max().item() < 4.5e-4
    assert (fz_g.cpu() - fz_c).abs().max().item() < 4.5e-4


@pytest.mark.parametrize("device", _gpu_devices())
@pytest.mark.parametrize("shape_xy", [(8, 8), (16, 16), (24, 24), (32, 32)])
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
    grp = stride_c if stride_c <= 256 else (192 if stride_c == 576 else 256)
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
        fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, 20.0, clone_out=False)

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
def test_shadow_pool_reanchor_and_sanitize_gpu_parity(device: str) -> None:
    """Verify fused shadow-pool pre-CRM reanchor+mean and post-CRM sanitize+mean kernels match Python."""
    import copy
    import math
    from aoba.kernels import (
        dispatch_crm_pool_reanchor_pre_metal,
        dispatch_crm_pool_sanitize_post_metal,
        mean_2d,
    )

    dev = torch.device(device)
    nz, n_pool, ny, nx = 12, 4, 24, 24
    k_top_crm = 8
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

    drho_t = (rho_h - mean_2d(crm_ref.rho_d)).unsqueeze(-1).unsqueeze(-1)
    crm_ref.rho_d = torch.clamp(torch.nan_to_num(crm_ref.rho_d + drho_t, nan=1.0), min=1.0e-8)
    crm_ref.theta_m = torch.nan_to_num(crm_ref.theta_m, nan=300.0, posinf=600.0, neginf=150.0)
    crm_ref.q_v = torch.nan_to_num(crm_ref.q_v, nan=0.0, posinf=0.06, neginf=0.0)
    crm_ref.q_c = torch.nan_to_num(crm_ref.q_c, nan=0.0, posinf=0.015, neginf=0.0)
    crm_ref.q_i = torch.nan_to_num(crm_ref.q_i, nan=0.0, posinf=0.015, neginf=0.0)
    crm_ref.q_p = torch.nan_to_num(crm_ref.q_p, nan=0.0, posinf=0.02, neginf=0.0)
    crm_ref.u = torch.nan_to_num(crm_ref.u, nan=0.0, posinf=150.0, neginf=-150.0)
    crm_ref.v = torch.nan_to_num(crm_ref.v, nan=0.0, posinf=150.0, neginf=-150.0)
    crm_ref.w = torch.clamp(torch.nan_to_num(crm_ref.w, nan=0.0, posinf=35.0, neginf=-35.0), -35.0, 35.0)
    inv_rt = 1.0 / torch.clamp(mean_2d(crm_ref.rho_d), min=1.0e-8)
    thm_cm = mean_2d(crm_ref.rho_d * crm_ref.theta_m) * inv_rt
    thm_an = torch.clamp(crm_ref.theta_m - thm_cm.unsqueeze(-1).unsqueeze(-1), -12.0, 12.0)
    thm_an = thm_an - mean_2d(crm_ref.rho_d * thm_an, keepdim=True) * inv_rt.unsqueeze(-1).unsqueeze(-1)
    crm_ref.theta_m = torch.clamp((thm_cm + alpha_nudg * (thm_h - thm_cm)).unsqueeze(-1).unsqueeze(-1) + thm_an, min=100.0)
    qv_c = torch.clamp(crm_ref.q_v, 0.0, 0.06)
    qv_cm = mean_2d(crm_ref.rho_d * qv_c) * inv_rt
    qv_an = qv_c - qv_cm.unsqueeze(-1).unsqueeze(-1)
    qn_h = torch.clamp(qv_h, 0.0, 0.06) + torch.clamp(qc_h, 0.0, 0.015) + torch.clamp(qi_h, 0.0, 0.015)
    qv_tgt = torch.clamp(qn_h - mean_2d(crm_ref.rho_d * (crm_ref.q_c + crm_ref.q_i)) * inv_rt, min=0.0)
    tb = torch.clamp(qv_cm + alpha_nudg * (torch.clamp(qv_tgt, 0.0, 0.06) - qv_cm), 0.0, 0.06).unsqueeze(-1).unsqueeze(-1)
    a_lo = torch.where(qv_an.amin(dim=(-2, -1), keepdim=True) < -1e-12, torch.clamp(tb / torch.clamp(-qv_an.amin(dim=(-2, -1), keepdim=True), min=1e-12), 0.0, 1.0), torch.ones_like(tb))
    a_hi = torch.where(qv_an.amax(dim=(-2, -1), keepdim=True) > 1e-12, torch.clamp((0.06 - tb) / torch.clamp(qv_an.amax(dim=(-2, -1), keepdim=True), min=1e-12), 0.0, 1.0), torch.ones_like(tb))
    crm_ref.q_v = torch.clamp(tb + torch.minimum(a_lo, a_hi) * qv_an, 0.0, 0.06)
    crm_ref.q_n = crm_ref.q_v + crm_ref.q_c + crm_ref.q_i
    u_cm, v_cm = mean_2d(crm_ref.u), mean_2d(crm_ref.v)
    u_an = torch.clamp(crm_ref.u - u_cm.unsqueeze(-1).unsqueeze(-1), -25.0, 25.0)
    u_an = u_an - mean_2d(u_an, keepdim=True)
    v_an = torch.clamp(crm_ref.v - v_cm.unsqueeze(-1).unsqueeze(-1), -25.0, 25.0)
    v_an = v_an - mean_2d(v_an, keepdim=True)
    crm_ref.u = (u_cm + alpha_nudg * (u_h - u_cm)).unsqueeze(-1).unsqueeze(-1) + u_an
    crm_ref.v = (v_cm + alpha_nudg * (v_h - v_cm)).unsqueeze(-1).unsqueeze(-1) + v_an
    crm_ref.q_r = torch.clamp(torch.nan_to_num(crm_ref.q_r, nan=0.0), 0.0, 0.02)
    crm_ref.q_s = torch.clamp(torch.nan_to_num(crm_ref.q_s, nan=0.0), 0.0, 0.02)
    crm_ref.q_g = torch.clamp(torch.nan_to_num(crm_ref.q_g, nan=0.0), 0.0, 0.02)
    crm_ref.q_p = crm_ref.q_r + crm_ref.q_s + crm_ref.q_g
    crm_ref.n_c = torch.clamp(torch.maximum(torch.nan_to_num(crm_ref.n_c, nan=0.0), crm_ref.q_c / 4.2e-12), 0.0, 1.0e10)
    crm_ref.n_i = torch.clamp(torch.maximum(torch.nan_to_num(crm_ref.n_i, nan=0.0), crm_ref.q_i / 1.6e-10), 0.0, 1.0e9)
    crm_ref.theta_m = torch.cat([crm_ref.theta_m[:k_top_crm], thm_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.theta_m[k_top_crm:])], dim=0)
    crm_ref.q_v = torch.cat([crm_ref.q_v[:k_top_crm], qv_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_v[k_top_crm:])], dim=0)
    crm_ref.q_c = torch.cat([crm_ref.q_c[:k_top_crm], qc_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_c[k_top_crm:])], dim=0)
    crm_ref.q_i = torch.cat([crm_ref.q_i[:k_top_crm], qi_h[k_top_crm:].unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_i[k_top_crm:])], dim=0)
    crm_ref.q_n = torch.cat([crm_ref.q_n[:k_top_crm], (qv_h[k_top_crm:] + qc_h[k_top_crm:] + qi_h[k_top_crm:]).unsqueeze(-1).unsqueeze(-1).expand_as(crm_ref.q_n[k_top_crm:])], dim=0)
    crm_ref.w = torch.cat([crm_ref.w[: k_top_crm + 1], torch.zeros_like(crm_ref.w[k_top_crm + 1 :])], dim=0)

    for attr in ("rho_d", "theta_m", "q_v", "q_c", "q_i", "q_n", "q_p", "u", "v", "w", "q_r", "q_s", "q_g"):
        assert torch.allclose(getattr(crm_g, attr).cpu(), getattr(crm_ref, attr).cpu(), atol=1.0e-4, rtol=1.0e-4), f"Pre-reanchor mismatch on {attr}"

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
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=24, crm_nx=24, crm_distill_stride=64), nc_g6) == 192
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=32, crm_nx=32, crm_distill_stride=64), nc_g6) == 192
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=16, crm_nx=16, crm_distill_stride=64), nc_g6) == 128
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
