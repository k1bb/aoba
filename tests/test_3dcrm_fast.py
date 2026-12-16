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
    assert (crm_gpu.u.cpu() - crm_cpu.u).abs().max().item() < 3.0e-4
    assert (crm_gpu.v.cpu() - crm_cpu.v).abs().max().item() < 3.0e-4
    assert (crm_gpu.w.cpu() - crm_cpu.w).abs().max().item() < 3.0e-4
    assert (fx_g.cpu() - fx_c).abs().max().item() < 3.0e-4
    assert (fy_g.cpu() - fy_c).abs().max().item() < 3.0e-4
    assert (fz_g.cpu() - fz_c).abs().max().item() < 3.0e-4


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
