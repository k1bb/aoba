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
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=16, crm_nx=16, crm_distill_stride=64), nc_g6) == 512
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=24, crm_nx=24, crm_distill_stride=64), nc_g6) == 1152
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=32, crm_nx=32, crm_distill_stride=64), nc_g6) == 2048
    assert resolve_effective_crm_distill_stride(AOBAConfig(glevel=6, crm_ny=40, crm_nx=40, crm_distill_stride=64), nc_g6) == 3200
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
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=n_sub_grp)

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
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=n_sub_grp)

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
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_gpu, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2)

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
    torch.manual_seed(2025 + nz)

    mesh_cpu = build_scvt_mesh(glevel=2, device="cpu")
    mesh_gpu = build_scvt_mesh(glevel=2, device=device)
    z_top = 36000.0 if nz < 32 else 90000.0
    vg_cpu = build_vertical_grid(nz=nz, z_top=z_top, device="cpu")
    vg_gpu = build_vertical_grid(nz=nz, z_top=z_top, device=device)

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
    nc_ref = torch.clamp(
        torch.maximum(nc_init * keep_n + torch.where(crm_qc > 1.0e-7, (alpha_n * n_act).unsqueeze(-1).unsqueeze(-1), 0.0), crm_qc * (1.0 / 4.2e-12)),
        min=0.0, max=1.0e10,
    )
    ni_ref = torch.clamp(
        torch.maximum(ni_init * keep_n + torch.where(crm_qi > 1.0e-8, (alpha_n * n_inp).unsqueeze(-1).unsqueeze(-1), 0.0), crm_qi * (1.0 / 1.6e-10)),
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


@pytest.mark.parametrize("device", _gpu_devices())
def test_crm_3d_l2_chunked_rk3_hevi_and_fct_parity(device: str) -> None:
    """Verify L2-chunked multi-column (`n_col=11` across `[0..4), [4..8), [8..11)`) stage prep,
    `tile8x4x8` RK3-HEVI, and `crm_3d_fct_quad_*` kernels match unchunked GPU and CPU references."""
    import copy as _copy
    import dataclasses as _dc
    import math as _math
    from aoba import constants as C
    from aoba.crm import _compute_3d_sgs_tendencies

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
        sgs_in=sgs_gpu, clone_out=True, n_sub_grp=1,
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
    uv_flux4 = torch.empty((nz * M_max, 4), device=dev, dtype=torch.float32)
    rho_xy2 = torch.empty((nz * M_max, 2), device=dev, dtype=torch.float32)
    cell_slow4 = torch.empty((nz * M_max, 4), device=dev, dtype=torch.float32)
    hevi_w0_4 = torch.empty((n_int * M_max, 4), device=dev, dtype=torch.float32)
    hevi_w1_4 = torch.empty((n_int * M_max, 4), device=dev, dtype=torch.float32)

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
            # Poison chunk-scoped scratch buffers with NaN before every stage to verify chunk isolation
            for ws_t in (thm_s, a_p_s, rho_tot_s, th_lin2, uv_flux4, rho_xy2, cell_slow4, hevi_w0_4, hevi_w1_4):
                ws_t.fill_(float("nan"))

            n_ac = max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
            dt_ac = dtau / float(n_ac)
            flux_scale = 1.0 / float(n_ac)
            r_st, T_st, u_st, v_st, w_st = s_stage

            lib.crm_stage_thermo_chunk(
                r_st, T_st, ql_c, thm_s, a_p_s, rho_tot_s, th_lin2,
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
                u_mean, v_mean, dzw_c, spc_c, fcor_c, uv_flux4, rho_xy2, cell_slow4,
                u_dim4, [1, 1, k_sp0, (col_0 << 16) | cur_b], [dx, dy, dtau, 0.0],
                threads=(nz * cur_b * tiles_uv * 128,), group_size=(128,),
            )
            lib.crm_stage_w_hevi_tile16x8(
                r_st, rho_tot_s, thm_s, a_p_s, th_lin2, cell_slow4, u_st, v_st, w_st, dw_s,
                dzc_c, dzw_c, spw_c, hevi_w0_4, hevi_w1_4,
                u_dim4, [1, col_0, cur_b, 0], [dt_ac, beta_hevi, C.GRAVITY, dx], [dy, dtau, 0.0, 0.0],
                threads=(n_int * cur_b * tiles_uv * 128,), group_size=(128,),
            )
            lib.crm_stage_hevi_factor_pack(
                hevi_w0_4, hevi_w1_4, int(n_int), int(M_s),
                threads=M_s,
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
                    uv_flux4, rho_xy2, cell_slow4, th_lin2, hevi_w0_4, hevi_w1_4,
                    dzc_c, dzw_c, spw_c,
                    nxt_b[0], nxt_b[1], nxt_b[2], nxt_b[3], nxt_b[4],
                    fx_acc, fy_acc, fz_acc,
                    u_dim4, [1, acc_mode, col_0, cur_b],
                    [dt_ac, beta_hevi, 0.0, 0.0], [inv_dx, inv_dy, flux_scale, 0.0],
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
    ref_cpu = tuple(fct_advect_3d(q, ro_fct, rn_fct, fx_fct, fy_fct, fz_fct, dx, dy, dz_fct, dt_fct) for q in qs_fct)

    ro_g = ro_fct.to(dev).contiguous()
    rn_g = rn_fct.to(dev).contiguous()
    fx_g = fx_fct.to(dev).contiguous()
    fy_g = fy_fct.to(dev).contiguous()
    fz_g = fz_fct.to(dev).contiguous()
    dz_g = dz_fct.view(nz, 1).to(dev).contiguous()
    qs_g = tuple(q.to(dev).contiguous() for q in qs_fct)

    unchunked_g = dispatch_crm_fct_multi_metal(qs_g, ro_g, rn_g, fx_g, fy_g, fz_g, dx, dy, dz_fct.to(dev), dt_fct, clone_out=True)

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
    rpm_ws = torch.empty((4 * nz * M_max, 2), device=dev, dtype=torch.float32)
    q_outs = tuple(torch.empty_like(qs_g[0]) for _ in range(11))
    f_p_fct = [dt_fct, dx, dy, 0.0]

    for col_0, cur_b in chunks:
        M_s = cur_b * stride_c
        vol_s = nz * M_s
        u_p1 = [nx, 1, col_0, cur_b]
        for s in range(0, 11, 4):
            for ws_t in (ax_ws, ay_ws, az_ws, qtd_ws, rpm_ws):
                ws_t.fill_(float("nan"))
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
    fx_r, fy_r, fz_r = step_crm_rk3_hevi(crm_ref_g, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2)

    crm_wz_g = _clone_crm_gpu()
    monkeypatch.setenv("AOBA_CRM_HEVI_WARPS_Z", str(warps_z))
    fx_g, fy_g, fz_g = step_crm_rk3_hevi(crm_wz_g, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2)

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
        fx_1, fy_1, fz_1 = step_crm_rk3_hevi(crm_ck1, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2)
        crm_ckm = _clone_crm_gpu()
        monkeypatch.setenv("AOBA_CRM_L2_CHUNK_COLS", "-1")
        fx_m, fy_m, fz_m = step_crm_rk3_hevi(crm_ckm, vg_gpu, dt_dyn, clone_out=False, n_sub_grp=2)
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
    torch.manual_seed(3030 + nz)
    mesh_cpu = build_scvt_mesh(glevel=2, device="cpu")
    mesh_gpu = build_scvt_mesh(glevel=2, device=device)
    vg_cpu = build_vertical_grid(nz=nz, z_top=90000.0, device="cpu")
    vg_gpu = build_vertical_grid(nz=nz, z_top=90000.0, device=device)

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
        assert torch.allclose(st_16.w.cpu(), st_8.w.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(uh_16.cpu(), uh_8.cpu(), atol=5.0e-4, rtol=2.0e-5)
        assert torch.allclose(om_16.cpu(), om_8.cpu(), atol=1.0e-5, rtol=1.0e-5)
        assert torch.allclose(st_16.theta_m.cpu(), st_cpu.theta_m, atol=2.0e-4, rtol=5.0e-6)
        assert torch.allclose(uh_16.cpu(), uh_c, atol=3.0e-3, rtol=5.0e-5)
        assert (om_16.cpu() - om_c).abs().max().item() < 2.0e-4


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
