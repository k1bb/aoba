"""Verification suite for AOBA's single-source Metal-to-CUDA transpiler and CUDA kernel backend.

Compiles the exact transpiled CUDA C++17 kernel bodies using the host C++17 compiler
(`clang++`/`g++`) with genuine 32-lane warp-shuffle and 64-thread shared-memory barrier
emulation, verifies PyTorch C++ extension header syntax, and asserts numerical parity
against PyTorch CPU & Apple Silicon Metal across individual physics/dynamics kernels and
a full coupled AOBA global step (CKD radiation + 3D OGCM + 2-moment microphysics + GWD).
When executed on an NVIDIA CUDA host, also runs end-to-end native CUDA parity checks.
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.kernels import (
    _all_shader_src,
    get_active_gpu_backend,
    solve_tridiagonal_pytorch,
)
from aoba.kernels_cuda import (
    KernelSpec,
    build_cuda_extension_sources,
    build_host_cpp_verification_source,
)
from aoba.kernels_extra import (
    run_crm_fct_pair_metal,
    run_crm_microphysics_2m_metal,
    run_crm_mynn_metal,
    run_crm_sgs_metal,
)
from aoba.kernels_physics import run_rad_ckd_metal
from aoba.microphysics import _get_mp2m_metal_consts, step_microphysics_two_moment
from aoba.radiation_ckd import compute_ckd_radiation, pack_ckd_tables_flat
from aoba.runtime import synchronize_device


class _HostCUDACallable:
    """ctypes wrapper invoking a compiled C++17 host-emulated transpiled CUDA kernel."""

    _PTR_KINDS = (
        "f32_const_ptr", "f32_ptr",
        "f16_const_ptr", "f16_ptr",
        "f32x2_const_ptr", "f32x2_ptr",
        "f32x4_const_ptr", "f32x4_ptr",
        "i32_const_ptr", "u32_const_ptr", "u32_ptr",
        "u32x2_const_ptr", "u32x2_ptr",
        "u8_const_ptr", "u8_ptr",
    )

    def __init__(self, c_fn: Any, spec: KernelSpec) -> None:
        self._fn = c_fn
        self._spec = spec
        argtypes: list[Any] = []
        for p in spec.params:
            if p.kind in self._PTR_KINDS:
                argtypes.append(ctypes.c_void_p)
            elif p.kind in ("uint", "ulong"):
                argtypes.append(ctypes.c_uint64)
            elif p.kind == "float":
                argtypes.append(ctypes.c_double)
            elif p.kind == "ulong4":
                argtypes.append(ctypes.POINTER(ctypes.c_uint64))
            elif p.kind == "float4":
                argtypes.append(ctypes.POINTER(ctypes.c_float))
            else:
                raise ValueError(f"Unsupported KernelParam kind: {p.kind}")
        argtypes.extend([ctypes.c_int64, ctypes.c_int64])
        self._fn.argtypes = argtypes
        self._fn.restype = None

    def __call__(
        self,
        *args: Any,
        threads: int | tuple[int, ...] = 0,
        group_size: int | tuple[int, ...] | None = None,
    ) -> None:
        n_threads = int(threads[0]) if isinstance(threads, (tuple, list)) else int(threads)
        grp = 0 if group_size is None else (int(group_size[0]) if isinstance(group_size, (tuple, list)) else int(group_size))
        keepalive: list[Any] = []
        c_args: list[Any] = []
        for a, p in zip(args, self._spec.params):
            if p.kind in self._PTR_KINDS:
                t: torch.Tensor = a
                if not t.is_contiguous():
                    assert p.kind not in ("f32_ptr", "f16_ptr", "f32x2_ptr", "f32x4_ptr", "u32_ptr", "u32x2_ptr", "u8_ptr"), (
                        f"Non-contiguous output buffer {p.name} ({p.kind}) in {self._spec.name}"
                    )
                    t = t.contiguous()
                    keepalive.append(t)
                c_args.append(ctypes.c_void_p(t.data_ptr()))
            elif p.kind in ("uint", "ulong"):
                c_args.append(ctypes.c_uint64(int(a)))
            elif p.kind == "float":
                c_args.append(ctypes.c_double(float(a)))
            elif p.kind == "ulong4":
                arr = (ctypes.c_uint64 * 4)(int(a[0]), int(a[1]), int(a[2]), int(a[3]))
                keepalive.append(arr)
                c_args.append(arr)
            elif p.kind == "float4":
                arr = (ctypes.c_float * 4)(float(a[0]), float(a[1]), float(a[2]), float(a[3]))
                keepalive.append(arr)
                c_args.append(arr)
            else:
                raise ValueError(f"Unsupported KernelParam kind: {p.kind}")
        self._fn(*c_args, ctypes.c_int64(n_threads), ctypes.c_int64(grp))


class _HostCUDASimLib:
    """Drop-in host-CPU simulator executing ALL 43 transpiled CUDA kernels natively."""

    def __init__(self, dylib_path: Path, specs: list[KernelSpec]) -> None:
        self._cdll = ctypes.CDLL(str(dylib_path))
        self._specs = {s.name: s for s in specs}
        for s in specs:
            c_fn = getattr(self._cdll, f"host_run_{s.name}")
            setattr(self, s.name, _HostCUDACallable(c_fn, s))


@pytest.fixture(scope="module")
def host_cuda_sim() -> tuple[_HostCUDASimLib, list[KernelSpec]]:
    compiler = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("No C++17 host compiler available")

    msl = _all_shader_src()
    host_src, specs = build_host_cpp_verification_source(msl)
    td = tempfile.mkdtemp(prefix="aoba_cuda_sim_")
    cpp_path = Path(td) / "aoba_cuda_sim.cpp"
    ext_suffix = ".dylib" if sysconfig.get_platform().startswith("macosx") else ".so"
    so_path = Path(td) / f"aoba_cuda_sim{ext_suffix}"
    cpp_path.write_text(host_src, encoding="utf-8")

    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        "-pthread",
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        str(cpp_path),
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Transpiled CUDA kernel compilation failed:\n{res.stderr}"
    return _HostCUDASimLib(so_path, specs), specs


def test_transpiler_and_pytorch_cpp_binding_syntax(host_cuda_sim: tuple[_HostCUDASimLib, list[KernelSpec]]) -> None:
    """Verify all transpiled kernels and PyTorch pybind11 C++ bindings parse cleanly."""
    _, specs = host_cuda_sim
    assert len(specs) >= 122
    names = {s.name for s in specs}
    for required in (
        "batched_thomas",
        "crm_2d_stage_prep_simd",
        "crm_2d_fast_hevi_simd",
        "crm_2d_sgs_simd",
        "crm_2d_fct_simd_pair",
        "crm_microphysics_col",
        "crm_microphysics_2m_col",
        "rad_ckd_col",
        "rad_four_band_col",
        "crm_mynn_col",
        "scvt_fast_edge",
        "scvt_fast_cell_hevi",
        "surface_albedos_col",
        "surface_transfer_col",
        "two_leaf_gas_exchange_col",
        "dust_column_col",
        "oro_gwd_col",
        "ngwd_propagate_col",
    ):
        assert required in names

    # Also syntax-check the PyTorch C++ pybind11 wrapper source against real Torch headers
    compiler = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None
    cpp_src, cuda_src, _ = build_cuda_extension_sources(_all_shader_src())
    assert "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)" in cpp_src
    assert "C10_CUDA_KERNEL_LAUNCH_CHECK();" in cuda_src

    from torch.utils.cpp_extension import include_paths

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "binding_check.cpp"
        p.write_text("#include <torch/extension.h>\n" + cpp_src, encoding="utf-8")
        inc_flags = [f"-I{d}" for d in include_paths()] + [f"-I{sysconfig.get_path('include')}"]
        # Use C++20 for PyTorch >= 2.10, falling back to C++17 on older toolchains
        res = subprocess.run(
            [compiler, "-std=c++20", "-fsyntax-only", "-DTORCH_EXTENSION_NAME=aoba_test_ext", *inc_flags, str(p)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"PyTorch C++ binding syntax check failed:\n{res.stderr}"


def test_cuda_batched_thomas_and_simd_crm_kernels(host_cuda_sim: tuple[_HostCUDASimLib, list[KernelSpec]]) -> None:
    """Verify batched_thomas, 2D SIMD FCT pair, 2D SIMD SGS, and partial-warp tail safety."""
    sim_lib, _ = host_cuda_sim
    torch.manual_seed(42)

    # 1. batched_thomas (M=137 deliberately non-multiple of CUDA block_size=128)
    K, M = 44, 137
    dl = torch.randn(K, M) * 0.1
    du = torch.randn(K, M) * 0.1
    d = torch.full((K, M), 2.5) + torch.rand(K, M) * 0.5
    rhs = torch.randn(K, M)
    ref = solve_tridiagonal_pytorch(dl, d, du, rhs)
    out = torch.empty_like(rhs)
    sim_lib.batched_thomas(dl, d, du, rhs, out, K, M, threads=M)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # 2. CRM 2D SIMD SGS + FCT pair on n_col=10, nx=8 (10 % 8 == 2 -> tests partial tail warp!)
    nz, n_col, ny, nx = 16, 10, 1, 8
    rho = torch.full((nz, n_col, ny, nx), 1.1) + 0.05 * torch.randn(nz, n_col, ny, nx)
    u = 5.0 * torch.randn(nz, n_col, ny, nx)
    v = 3.0 * torch.randn(nz, n_col, ny, nx)
    w = 0.5 * torch.randn(nz + 1, n_col, ny, nx)
    w[0] = 0.0
    w[-1] = 0.0
    thm = torch.linspace(300.0, 360.0, nz).view(nz, 1, 1, 1).expand(nz, n_col, ny, nx).clone()
    dz_c = torch.full((nz, 1), 1000.0)
    dz_w = torch.full((nz - 1, 1), 1000.0)

    from aoba.crm import _compute_3d_sgs_tendencies, fct_advect_3d
    from aoba import constants as C

    du_ref, dv_ref, dw_ref, dth_ref = _compute_3d_sgs_tendencies(rho, u, v, w, thm, 4000.0, 4000.0, dz_c, dz_w)
    du_cu, dv_cu, dw_cu, dth_cu = run_crm_sgs_metal(sim_lib, rho, u, v, w, thm, 4000.0, 4000.0, dz_c, dz_w, C.GRAVITY, 0.18)
    assert torch.allclose(du_cu, du_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(dv_cu, dv_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(dw_cu, dw_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(dth_cu, dth_ref, atol=1e-4, rtol=1e-4)

    q0 = torch.rand(nz, n_col, ny, nx) * 0.01
    q1 = torch.rand(nz, n_col, ny, nx) * 0.002
    fx = rho * u
    fy = torch.zeros_like(fx)
    fz = torch.zeros(nz + 1, n_col, ny, nx)
    fz[1:-1] = 0.5 * (rho[:-1] + rho[1:]) * w[1:-1]
    q0_ref = fct_advect_3d(q0, rho, rho, fx, fy, fz, 4000.0, 4000.0, dz_c, 10.0)
    q1_ref = fct_advect_3d(q1, rho, rho, fx, fy, fz, 4000.0, 4000.0, dz_c, 10.0)
    q0_cu, q1_cu = run_crm_fct_pair_metal(sim_lib, q0, q1, rho, rho, fx, fy, fz, 4000.0, 4000.0, dz_c, 10.0)
    assert torch.allclose(q0_cu, q0_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(q1_cu, q1_ref, atol=1e-5, rtol=1e-4)


def test_cuda_rad_ckd_and_2m_microphysics_parity(host_cuda_sim: tuple[_HostCUDASimLib, list[KernelSpec]]) -> None:
    """Verify transpiled CUDA `rad_ckd_col` and `crm_microphysics_2m_col` match PyTorch reference."""
    sim_lib, _ = host_cuda_sim
    torch.manual_seed(7)
    nz, M = 24, 15  # non-multiple of block size
    p = torch.logspace(5.0, 2.0, nz).view(nz, 1).expand(nz, M).contiguous()
    T = torch.linspace(292.0, 215.0, nz).view(nz, 1).expand(nz, M).contiguous()
    rho = p / (287.05 * T)
    dz = torch.full((nz, 1), 1500.0)
    qv = (0.012 * (p / 1e5) ** 3).clamp(min=3e-6)
    qc = torch.zeros(nz, M)
    qc[3:6] = 2.0e-4
    qi = torch.zeros(nz, M)
    qi[12:15] = 4.0e-5
    o3 = torch.full((nz, M), 2.0e-6)
    re_l = torch.full((nz, M), 10.0)
    re_i = torch.full((nz, M), 45.0)
    t_sfc = torch.full((M,), 294.0)
    alb = torch.full((M,), 0.12)
    mu0 = torch.linspace(0.0, 0.9, M)

    pres_w = torch.zeros(nz + 1, M)
    pres_w[0] = p[0] * 1.05
    pres_w[1:-1] = 0.5 * (p[:-1] + p[1:])
    pres_w[-1] = p[-1] * 0.5
    temp_w = torch.zeros(nz + 1, M)
    temp_w[0] = t_sfc
    temp_w[1:-1] = 0.5 * (T[:-1] + T[1:])
    temp_w[-1] = T[-1]
    ref = compute_ckd_radiation(
        pres_c=p, pres_w=pres_w, temp_c=T, temp_w=temp_w, dz_c=dz, rho_d_c=rho,
        qv_c=qv, qc_c=qc, qi_c=qi, t_sfc=t_sfc,
        albedo_vis=alb, albedo_nir=alb, mu0=mu0, s_toa=torch.full((M,), 1361.0),
        co2_ppmv=284.3, ch4_ppmv=0.80825, n2o_ppmv=0.27302,
        re_liq_um=re_l, re_ice_um=re_i, cloud_sw_inhomog=0.65,
        albedo_vis_dif=alb, albedo_nir_dif=alb, o3_vmr_c=o3, o3_lw_coupling=True,
    )
    sw_up, sw_dn, lw_up, lw_dn, qrad, _ = run_rad_ckd_metal(
        sim_lib,
        pres_c=p, pres_w=pres_w, temp_c=T, temp_w=temp_w, dz_c=dz, rho_d_c=rho,
        qv_c=qv, qc_c=qc, qi_c=qi, t_sfc=t_sfc,
        albedo_vis=alb, albedo_nir=alb, mu0=mu0, s_toa=torch.full((M,), 1361.0),
        co2_ppmv=284.3, ch4_ppmv=0.80825, n2o_ppmv=0.27302, emiss_sfc=0.98,
        re_liq_um=re_l, re_ice_um=re_i, cloud_sw_inhomog=0.65,
        albedo_vis_dif=alb, albedo_nir_dif=alb, q_dust_c=None, o3_vmr_c=o3,
        o3_lw_coupling=True, ckd_tables=pack_ckd_tables_flat(),
    )
    assert torch.allclose(sw_up, ref.sw_flux_up, atol=2e-2, rtol=1e-4)
    assert torch.allclose(sw_dn, ref.sw_flux_dn, atol=2e-2, rtol=1e-4)
    assert torch.allclose(lw_up, ref.lw_flux_up, atol=2e-2, rtol=1e-4)
    assert torch.allclose(lw_dn, ref.lw_flux_dn, atol=2e-2, rtol=1e-4)
    assert torch.allclose(qrad[2], ref.q_rad_net, atol=2e-5, rtol=1e-4)

    # 2-moment microphysics
    thm = T * (1e5 / p) ** (287.05 / 1004.64)
    qn = qv + qc + qi
    qp = torch.zeros(nz, M)
    nc = torch.where(qc > 0, torch.full_like(qc, 8.0e7), torch.zeros_like(qc))
    ni = torch.where(qi > 0, torch.full_like(qi, 5.0e4), torch.zeros_like(qi))
    w_eff = torch.full((nz, M), 0.8)
    is_ocean = (torch.arange(M) % 2 == 1)
    u_sfc = torch.full((M,), 7.5)
    q_dust = torch.full((nz, M), 1e-8)

    res_ref = step_microphysics_two_moment(
        rho, thm, qn, qp, qv, nc, ni, dz, 30.0,
        w_eff=w_eff, is_ocean=is_ocean, u_sfc=u_sfc, q_dust=q_dust,
    )
    res_cu = run_crm_microphysics_2m_metal(
        sim_lib,
        rho_d=rho, theta_m_c=thm, q_n=qn, q_p=qp, q_v_prev=qv, n_c_in=nc, n_i_in=ni,
        dz_c=dz, dt=30.0, w_eff=w_eff, is_ocean=is_ocean, u_sfc=u_sfc, q_dust=q_dust,
        mp_consts=_get_mp2m_metal_consts(),
    )
    assert torch.allclose(res_cu[0], res_ref.theta_m_c, atol=5e-4, rtol=1e-4)
    assert torch.allclose(res_cu[1], res_ref.q_n, atol=5e-6, rtol=1e-4)
    assert torch.allclose(res_cu[5], res_ref.q_c, atol=5e-6, rtol=1e-4)
    assert torch.allclose(res_cu[6], res_ref.q_i, atol=5e-6, rtol=1e-4)
    assert torch.allclose(res_cu[7], res_ref.n_c, atol=5e3, rtol=1e-3)
    assert torch.allclose(res_cu[8], res_ref.n_i, atol=2e2, rtol=1e-3)
    assert torch.allclose(res_cu[9], res_ref.precip_rain, atol=1e-6, rtol=1e-4)


def test_full_coupled_aoba_step_through_transpiled_cuda_kernels(
    host_cuda_sim: tuple[_HostCUDASimLib, list[KernelSpec]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route ALL fused GPU kernels of a full coupled AOBA run through transpiled CUDA C++17."""
    sim_lib, _ = host_cuda_sim

    cfg = AOBAConfig(
        glevel=1, nz=16, z_top=36000.0, crm_nx=4, crm_ny=1,
        use_earth2014=False, rad_scheme="ckd", ocean_mode="ogcm_3d",
        ocean_nz=6, microphysics_scheme="two_moment", enable_nonoro_gwd=True,
    )
    torch.manual_seed(123)
    m_ref = init_aoba_model(cfg, device="cpu")
    for _ in range(3):
        d_ref = step_aoba_model(m_ref)

    # Monkeypatch GPU dispatch hooks so CPU tensors route through our compiled CUDA C++17 sim_lib
    import aoba.kernels as ak
    import aoba.scvt_dynamics as sd

    monkeypatch.setattr(ak, "_get_gpu_lib", lambda dev=None: sim_lib)
    monkeypatch.setattr(
        ak, "can_use_crm_metal",
        lambda t, max_nz=ak._MAX_COL_METAL_K: (
            t.dtype == torch.float32 and 2 <= t.shape[0] <= int(max_nz) and not t.requires_grad
        ),
    )
    monkeypatch.setattr(
        ak, "can_use_elem_metal",
        lambda t: t.dtype == torch.float32 and t.numel() > 0 and not t.requires_grad,
    )
    monkeypatch.setattr(
        sd, "_can_use_scvt_metal",
        lambda x: x.dtype == torch.float32 and not x.requires_grad and (x.ndim == 1 or (x.ndim == 2 and x.shape[0] <= ak._MAX_COL_METAL_K)),
    )
    # Also update imported bindings inside modules
    import aoba.biosphere as bio
    import aoba.crm as crm_mod
    import aoba.dust as dust_mod
    import aoba.gravity_wave as gw_mod
    import aoba.microphysics as mp_mod
    import aoba.orography as oro_mod
    import aoba.radiation as rad_mod
    import aoba.radiation_ckd as ckd_mod
    import aoba.scvt_mesh as mesh_mod
    import aoba.surface as sfc_mod
    import aoba.turbulence as turb_mod

    for mod in (crm_mod, mp_mod, rad_mod, ckd_mod, turb_mod, dust_mod, gw_mod, oro_mod, sd):
        if hasattr(mod, "can_use_crm_metal"):
            monkeypatch.setattr(mod, "can_use_crm_metal", ak.can_use_crm_metal)
    for mod in (bio, turb_mod, sfc_mod, mesh_mod, sd):
        if hasattr(mod, "can_use_elem_metal"):
            monkeypatch.setattr(mod, "can_use_elem_metal", ak.can_use_elem_metal)

    torch.manual_seed(123)
    m_cu = init_aoba_model(cfg, device="cpu")
    for _ in range(3):
        d_cu = step_aoba_model(m_cu)

    assert abs(d_cu.global_mean_t_sfc_k - d_ref.global_mean_t_sfc_k) < 1e-2
    assert abs(d_cu.global_mean_olr_wm2 - d_ref.global_mean_olr_wm2) < 0.2
    assert abs(d_cu.global_mean_asr_wm2 - d_ref.global_mean_asr_wm2) < 0.2
    assert abs(d_cu.global_mean_precip_mm_day - d_ref.global_mean_precip_mm_day) < 0.05
    assert torch.allclose(m_cu.atmos.theta_m, m_ref.atmos.theta_m, atol=5e-2, rtol=1e-3)
    assert torch.allclose(m_cu.atmos.u_edge, m_ref.atmos.u_edge, atol=5e-2, rtol=1e-3)


def test_real_cuda_backend_when_available() -> None:
    """Run native CUDA JIT kernel compilation & coupled parity check when an NVIDIA GPU is present."""
    if not torch.cuda.is_available():
        pytest.skip("No NVIDIA CUDA GPU present on this machine")

    assert get_active_gpu_backend("cuda") == "cuda"
    cfg = AOBAConfig(
        glevel=1, nz=16, z_top=36000.0, crm_nx=8, crm_ny=1,
        use_earth2014=False, rad_scheme="ckd", ocean_mode="ogcm_3d",
        ocean_nz=6, microphysics_scheme="two_moment", enable_nonoro_gwd=True,
    )
    torch.manual_seed(99)
    m_cpu = init_aoba_model(cfg, device="cpu")
    for _ in range(3):
        d_cpu = step_aoba_model(m_cpu)

    torch.manual_seed(99)
    m_gpu = init_aoba_model(cfg, device="cuda")
    for _ in range(3):
        d_gpu = step_aoba_model(m_gpu)
    synchronize_device("cuda")

    assert abs(d_gpu.global_mean_t_sfc_k - d_cpu.global_mean_t_sfc_k) < 1e-2
    assert abs(d_gpu.global_mean_olr_wm2 - d_cpu.global_mean_olr_wm2) < 0.2
    assert abs(d_gpu.global_mean_asr_wm2 - d_cpu.global_mean_asr_wm2) < 0.2


def test_crm_fct11_rk3_and_scvt_smag_gpu_parity() -> None:
    """Verify GPU parity for multi-warp FCT11, compressed RK3-HEVI, and fused SCVT Smagorinsky."""
    from aoba.autotune import override_autotune_config
    from aoba.kernels import (
        dispatch_crm_fct_advect_metal,
        dispatch_crm_fct_multi_metal,
        run_crm_rk3_hevi_metal,
    )
    from aoba.scvt_dynamics import GlobalAtmosState, apply_scvt_storm_smagorinsky
    from aoba.scvt_mesh import build_scvt_mesh

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        pytest.skip("No GPU backend (CUDA or MPS) available")

    torch.manual_seed(7)

    # 1. CRM FCT11 (nz=1,46,60 x group_size=32,64,128,256) vs batched FCT
    for nz_t in (1, 46, 60):
        n_col, ny, nx = 64, 1, 32
        dz_c = torch.full((nz_t, n_col), 400.0, device=dev, dtype=torch.float32)
        rho0 = 0.8 + 0.2 * torch.rand((nz_t, n_col, ny, nx), device=dev)
        rho1 = rho0 + 0.01 * torch.randn_like(rho0)
        fx = 0.4 * torch.randn_like(rho0)
        fy = torch.zeros_like(rho0)
        fz = torch.zeros((nz_t + 1, n_col, ny, nx), device=dev)
        if nz_t > 1:
            fz[1:-1] = 0.05 * torch.randn((nz_t - 1, n_col, ny, nx), device=dev)
        qs = tuple(1.0e-3 * torch.rand_like(rho0) for _ in range(11))
        ref = dispatch_crm_fct_advect_metal(torch.stack(qs, dim=0), rho0, rho1, fx, fy, fz, 2000.0, 2000.0, dz_c, 18.0)
        for gs in (32, 64, 128, 256):
            with override_autotune_config({"block_sizes": {"crm_2d_fct_11": gs}, "flags": {"use_crm_fct_11_smem": False}}):
                out = dispatch_crm_fct_multi_metal(qs, rho0, rho1, fx, fy, fz, 2000.0, 2000.0, dz_c, 18.0, clone_out=True)
            diff = max((out[i] - ref[i]).abs().max().item() for i in range(11))
            assert diff < 1.0e-5, f"FCT11 parity failed (nz={nz_t}, gs={gs}): diff={diff}"

    # 2. CRM RK3-HEVI (smem_48 & smem_64 vs reg)
    for nz_t, key in ((46, "use_crm_rk3_smem_48"), (60, "use_crm_rk3_smem_64")):
        n_col, ny, nx = 64, 1, 32
        dz_c = torch.full((nz_t, n_col), 450.0, device=dev)
        dz_w = torch.full((nz_t - 1, n_col), 450.0, device=dev)
        rho = 0.9 + 0.1 * torch.rand((nz_t, n_col, ny, nx), device=dev)
        thm = 300.0 + 2.0 * torch.randn_like(rho)
        u = 5.0 * torch.randn_like(rho)
        v = 3.0 * torch.randn_like(rho)
        w = torch.zeros((nz_t + 1, n_col, ny, nx), device=dev)
        w[1:-1] = 0.3 * torch.randn((nz_t - 1, n_col, ny, nx), device=dev)
        qn = 1.0e-3 * torch.rand_like(rho)
        qp = 1.0e-4 * torch.rand_like(rho)
        du = 1.0e-3 * torch.randn_like(u)
        dv = 1.0e-3 * torch.randn_like(v)
        dw = 1.0e-3 * torch.randn_like(w)
        d_thm = 1.0e-2 * torch.randn_like(thm)
        spc = torch.zeros(nz_t, device=dev)
        spw = torch.zeros(nz_t - 1, device=dev)
        with override_autotune_config({"block_sizes": {}, "flags": {key: False}}):
            ref_r = run_crm_rk3_hevi_metal(
                18.0, 0.55, 5.0, 1.0e5, 287.058, 1.4, 9.81, 2000.0, 2000.0,
                rho, thm, u, v, w, None, du, dv, dw, d_thm, dz_c, dz_w, spc, spw, None,
                q_n=qn, q_p=qp, n_sub_grp=2, clone_out=True,
            )
        with override_autotune_config({"block_sizes": {}, "flags": {key: True}}):
            sm_r = run_crm_rk3_hevi_metal(
                18.0, 0.55, 5.0, 1.0e5, 287.058, 1.4, 9.81, 2000.0, 2000.0,
                rho, thm, u, v, w, None, du, dv, dw, d_thm, dz_c, dz_w, spc, spw, None,
                q_n=qn, q_p=qp, n_sub_grp=2, clone_out=True,
            )
        diff_r = max(
            ((a - b).abs().max() / torch.clamp(a.abs().max(), min=1.0)).item()
            for a, b in zip(ref_r[:5], sm_r[:5])
        )
        assert diff_r < 2.0e-3, f"RK3-HEVI parity failed (nz={nz_t}): rel_diff={diff_r}"

    # 3. SCVT Storm Smagorinsky (mode='ac', n_sub=4, extra_scalars=[q_c, q_i, q_p]) vs CPU reference
    mesh_gpu = build_scvt_mesh(glevel=3, device=dev)
    mesh_cpu = build_scvt_mesh(glevel=3, device="cpu")
    nz_s, nc, ne = 32, int(mesh_gpu.n_cells), int(mesh_gpu.n_edges)
    z2_c = torch.zeros((nz_s, nc))
    st_cpu = GlobalAtmosState(
        rho_d=0.5 + 0.5 * torch.rand((nz_s, nc)),
        theta_m=280.0 + 30.0 * torch.rand((nz_s, nc)),
        q_n=1.0e-2 * torch.rand((nz_s, nc)),
        q_p=z2_c.clone(), q_v=z2_c.clone(), q_c=z2_c.clone(), q_i=z2_c.clone(),
        u_edge=10.0 * torch.randn((nz_s, ne)),
        w=0.5 * torch.randn((nz_s + 1, nc)),
        z_w=torch.zeros((nz_s + 1, nc)),
        z_c=z2_c.clone(),
        dz_c=torch.full((nz_s, nc), 500.0),
        u_xyz=10.0 * torch.randn((3, nz_s, nc)),
        grid_mode="ac",
    )
    ex_cpu = [1.0e-3 * torch.rand((nz_s, nc)) for _ in range(3)]
    st_gpu = GlobalAtmosState(
        rho_d=st_cpu.rho_d.to(dev), theta_m=st_cpu.theta_m.to(dev), q_n=st_cpu.q_n.to(dev),
        q_p=st_cpu.q_p.to(dev), q_v=st_cpu.q_v.to(dev), q_c=st_cpu.q_c.to(dev), q_i=st_cpu.q_i.to(dev),
        u_edge=st_cpu.u_edge.to(dev), w=st_cpu.w.to(dev), z_w=st_cpu.z_w.to(dev), z_c=st_cpu.z_c.to(dev),
        dz_c=st_cpu.dz_c.to(dev), u_xyz=st_cpu.u_xyz.to(dev), grid_mode="ac",
    )
    ex_gpu = [t.to(dev) for t in ex_cpu]
    out_cpu = apply_scvt_storm_smagorinsky(
        st_cpu, mesh_cpu, 720.0, extra_scalars=ex_cpu,
        sp_div_len_m=800000.0, sp_qv_len_m=400000.0, sp_th_len_m=180000.0,
    )
    out_gpu = apply_scvt_storm_smagorinsky(
        st_gpu, mesh_gpu, 720.0, extra_scalars=ex_gpu,
        sp_div_len_m=800000.0, sp_qv_len_m=400000.0, sp_th_len_m=180000.0,
    )
    assert out_cpu is not None and out_gpu is not None
    assert (st_gpu.q_n.cpu() - st_cpu.q_n).abs().max().item() < 1.0e-4
    assert torch.allclose(st_gpu.theta_m.cpu(), st_cpu.theta_m, atol=1.0e-4, rtol=2.0e-6)
    assert (st_gpu.u_edge.cpu() - st_cpu.u_edge).abs().max().item() < 1.0e-4
    assert (st_gpu.w.cpu() - st_cpu.w).abs().max().item() < 1.0e-4
    assert (st_gpu.u_xyz.cpu() - st_cpu.u_xyz).abs().max().item() < 1.0e-4
    assert max((g.cpu() - c).abs().max().item() for g, c in zip(out_gpu, out_cpu)) < 1.0e-4


def test_scvt_fct_and_ac_helmholtz_gpu_parity() -> None:
    """Verify GPU parity for tiled/packed SCVT batched FCT and fused AC-grid Helmholtz/HEVI kernels."""
    from aoba.scvt_ac_grid import couple_ac_helmholtz, step_scvt_ac_rk3_hevi
    from aoba.scvt_dynamics import (
        fct_advect_scvt_batch,
        init_global_hydrostatic_atmosphere,
    )
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.vertical_grid import build_vertical_grid

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        pytest.skip("No GPU backend (CUDA or MPS) available")

    torch.manual_seed(17)

    # 1. Batched SCVT Zalesak FCT (B=14, nz=48, glevel=2) GPU vs CPU + mass conservation
    mesh_cpu = build_scvt_mesh(glevel=2, device="cpu")
    mesh_gpu = build_scvt_mesh(glevel=2, device=dev)
    nz_f, nc_f, ne_f, b_f = 48, int(mesh_cpu.n_cells), int(mesh_cpu.n_edges), 14
    q_cpu = 0.01 * torch.rand((b_f, nz_f, nc_f), dtype=torch.float32)
    m_old_c = 80.0 + 40.0 * torch.rand((nz_f, nc_f), dtype=torch.float32)
    uh_c = 2.0e3 * torch.randn((nz_f, ne_f), dtype=torch.float32)
    om_c = torch.zeros((nz_f + 1, nc_f), dtype=torch.float32)
    om_c[1:-1] = 0.05 * torch.randn((nz_f - 1, nc_f), dtype=torch.float32)
    # Construct m_new consistent with divergence + vertical flux
    c0, c1 = mesh_cpu.cells_on_edge[:, 0], mesh_cpu.cells_on_edge[:, 1]
    eoc = mesh_cpu.edges_on_cell
    div_w_c = (mesh_cpu.edge_sign_on_cell * mesh_cpu.dv_edge[eoc] / mesh_cpu.area_cell.unsqueeze(-1))
    div_uh = (uh_c[:, eoc] * div_w_c.unsqueeze(0)).sum(dim=-1)
    m_new_c = torch.clamp(m_old_c - 360.0 * (div_uh + (om_c[1:] - om_c[:-1])), min=1.0)

    out_fct_cpu = fct_advect_scvt_batch(mesh_cpu, q_cpu, m_old_c, m_new_c, uh_c, om_c, dt=360.0)
    out_fct_gpu = fct_advect_scvt_batch(
        mesh_gpu, q_cpu.to(dev), m_old_c.to(dev), m_new_c.to(dev), uh_c.to(dev), om_c.to(dev), dt=360.0
    )
    fct_diff = (out_fct_gpu.cpu() - out_fct_cpu).abs().max().item()
    assert fct_diff < 1.0e-5, f"SCVT FCT GPU vs CPU parity failed: {fct_diff}"

    area_c = mesh_cpu.area_cell.unsqueeze(0).unsqueeze(0)
    mass_before = (q_cpu * m_old_c.unsqueeze(0) * area_c).sum(dim=(-2, -1))
    mass_after_gpu = (out_fct_gpu.cpu() * m_new_c.unsqueeze(0) * area_c).sum(dim=(-2, -1))
    rel_mass_err = ((mass_after_gpu - mass_before).abs() / torch.clamp(mass_before, min=1.0e-12)).max().item()
    assert rel_mass_err < 1.0e-5, f"SCVT FCT mass conservation failed: {rel_mass_err}"

    # 2. Standalone couple_ac_helmholtz (non-tangent input) + step_scvt_ac_rk3_hevi (glevel=2, nz=32) GPU vs CPU
    vg_cpu = build_vertical_grid(nz=32, z_top=48000.0, device="cpu")
    vg_gpu = build_vertical_grid(nz=32, z_top=48000.0, device=dev)
    st_cpu = init_global_hydrostatic_atmosphere(mesh_cpu, vg_cpu, moist=True, baroclinic_pert=True)
    st_gpu = init_global_hydrostatic_atmosphere(mesh_gpu, vg_gpu, moist=True, baroclinic_pert=True)
    for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p"):
        getattr(st_gpu, attr).copy_(getattr(st_cpu, attr).to(dev))
    init_snap = {attr: getattr(st_gpu, attr).clone() for attr in ("rho_d", "theta_m", "u_edge", "w", "q_n", "q_p")}

    u_c_in = 8.0 * torch.randn((32, int(mesh_cpu.n_edges)), dtype=torch.float32)
    u_a_in = 8.0 * torch.randn((3, 32, nc_f), dtype=torch.float32)  # deliberately non-tangent
    uc_c, ua_c, rms_c = couple_ac_helmholtz(mesh_cpu, u_c_in, u_a_in)
    uc_g, ua_g, rms_g = couple_ac_helmholtz(mesh_gpu, u_c_in.to(dev), u_a_in.to(dev))
    assert (uc_g.cpu() - uc_c).abs().max().item() < 1.0e-4
    assert (ua_g.cpu() - ua_c).abs().max().item() < 1.0e-4
    assert abs(float(rms_g.cpu()) - float(rms_c)) < 1.0e-4

    uh_c_step, om_c_step = step_scvt_ac_rk3_hevi(st_cpu, mesh_cpu, vg_cpu, dt_dyn=360.0)
    uh_g_step, om_g_step = step_scvt_ac_rk3_hevi(st_gpu, mesh_gpu, vg_gpu, dt_dyn=360.0)
    assert (st_gpu.rho_d.cpu() - st_cpu.rho_d).abs().max().item() < 1.0e-4
    assert torch.allclose(st_gpu.theta_m.cpu(), st_cpu.theta_m, atol=1.0e-4, rtol=2.0e-6)
    assert (st_gpu.u_edge.cpu() - st_cpu.u_edge).abs().max().item() < 1.0e-4
    assert (st_gpu.u_xyz.cpu() - st_cpu.u_xyz).abs().max().item() < 1.0e-4
    assert (st_gpu.w.cpu() - st_cpu.w).abs().max().item() < 1.0e-4
    m_cell_ref = st_cpu.rho_d * vg_cpu.dzeta_c.unsqueeze(-1)
    m_edge_ref = 0.5 * (m_cell_ref[:, c0] + m_cell_ref[:, c1])
    assert ((uh_g_step.cpu() - uh_c_step).abs() / m_edge_ref).max().item() < 1.0e-5
    assert (om_g_step.cpu() - om_c_step).abs().max().item() < 1.0e-4

    # 3. Verify scvt_fast_cell_hevi L2 stackless variant matches 768B stack variant < 1e-6
    from aoba.autotune import override_autotune_config

    st_g2 = init_global_hydrostatic_atmosphere(mesh_gpu, vg_gpu, moist=True, baroclinic_pert=True)
    for attr, val in init_snap.items():
        getattr(st_g2, attr).copy_(val)
    with override_autotune_config({"block_sizes": {}, "flags": {"use_scvt_hevi_l2_stack": True}}):
        uh_l2, om_l2 = step_scvt_ac_rk3_hevi(st_g2, mesh_gpu, vg_gpu, dt_dyn=360.0)
    assert (st_g2.rho_d - st_gpu.rho_d).abs().max().item() < 1.0e-6
    assert (st_g2.theta_m - st_gpu.theta_m).abs().max().item() < 1.0e-6
    assert (st_g2.u_edge - st_gpu.u_edge).abs().max().item() < 1.0e-6
    assert (st_g2.w - st_gpu.w).abs().max().item() < 1.0e-6
    assert (uh_l2 - uh_g_step).abs().max().item() < 1.0e-6
    assert (om_l2 - om_g_step).abs().max().item() < 1.0e-6


def test_ogcm_voronoi_and_waves_cuda_graph_capture_no_fallback() -> None:
    """Verify `ogcm_voronoi` and `ocean_waves` CUDA Graphs capture with zero stream-capture fallbacks."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    from aoba.runtime import _CUDA_GRAPH_CACHE, can_use_cuda_graph, clear_cuda_graph_cache

    dev = torch.device("cuda:0")
    clear_cuda_graph_cache(dev.index or 0)
    cfg = AOBAConfig(
        glevel=2,
        nz=12,
        z_top=36000.0,
        dz_min=150.0,
        z_sponge_base=28000.0,
        crm_nx=2,
        crm_ny=1,
        dt_host=360.0,
        rad_stride=1,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        ocean_mode="ogcm_3d",
        ocean_glevel=2,
        ocean_nz=8,
        ocean_stride=2,
        ocean_bgc_stride=2,
        enable_ocean_bgc=True,
        enable_ocean_o2_omz=True,
        enable_seaice_evp_itd=True,
        enable_wave_coupling=True,
        enable_crm_self_distill=False,
        enable_rad_self_distill=False,
        use_earth2014=False,
    )
    model = init_aoba_model(cfg, device=dev)
    for _ in range(14):
        step_aoba_model(model, compute_diagnostics=False, sync_host_surface=False)
    torch.cuda.synchronize(dev)

    if can_use_cuda_graph(dev):
        vor_slots = [v for k, v in _CUDA_GRAPH_CACHE.items() if len(k) >= 3 and k[2] == "ogcm_voronoi"]
        wav_slots = [v for k, v in _CUDA_GRAPH_CACHE.items() if len(k) >= 3 and k[2] == "ocean_waves"]
        assert vor_slots and any(s.get("graph") is not None for s in vor_slots)
        assert wav_slots and any(s.get("graph") is not None for s in wav_slots)
        failed = [k for k, v in _CUDA_GRAPH_CACHE.items() if bool(v.get("failed", False))]
        assert failed == [], f"CUDA Graph capture failed for: {failed}"
    assert torch.isfinite(model.atmos.theta_m).all()
    assert model.ogcm is not None and torch.isfinite(model.ogcm.temp).all()


@pytest.mark.parametrize("ws3", [False, True])
@pytest.mark.parametrize("nz", [24, 52])
def test_2d_crm_kernels_match_torch_in_strong_shear(
    host_cuda_sim: tuple[_HostCUDASimLib, list[KernelSpec]], monkeypatch: pytest.MonkeyPatch, nz: int, ws3: bool
) -> None:
    """All 2-D RK3-HEVI kernels advect u, v vertically like the PyTorch step, with first- and third-order differences."""
    import aoba.kernels as K
    from aoba import constants as C
    from aoba.crm import step_crm_rk3_hevi

    sim_lib, _ = host_cuda_sim
    monkeypatch.setattr(K, "_CRM_WS3_VERTICAL_MOMENTUM", ws3)
    torch.manual_seed(5)
    n_col, nx = 4, 8
    shape = (nz, n_col, 1, nx)
    dz_c = (200.0 * 1.04 ** torch.arange(nz, dtype=torch.float32)).view(nz, 1, 1, 1)
    dz_w = 0.5 * (dz_c[1:] + dz_c[:-1])
    z = torch.cumsum(dz_c, 0) - 0.5 * dz_c
    rho = 1.1 * torch.exp(-z / 9000.0) * (1.0 + 0.002 * torch.randn(shape))
    thm = (300.0 + 0.004 * z) + 0.2 * torch.randn(shape)
    u = 30.0 * torch.sin(z / 3000.0) + 2.0 * torch.randn(shape)
    v = 15.0 * torch.cos(z / 2000.0) + 2.0 * torch.randn(shape)
    w = torch.zeros(nz + 1, n_col, 1, nx)
    w[1:-1] = 12.0 * torch.randn(nz - 1, n_col, 1, nx)
    w[3, 0, 0, 2] = 30.0  # above the 0.45 Courant limit of the momentum advection
    sgs = (torch.zeros(shape), torch.zeros(shape), torch.zeros_like(w), torch.zeros(shape))
    sp_c = torch.cat([torch.zeros(nz - 4), torch.linspace(1e-4, 1e-3, 4)])
    sp_w = torch.cat([torch.zeros(nz - 3), torch.linspace(1e-4, 1e-3, 4)])
    q_n, q_p, dx, dt, beta = torch.full(shape, 0.004), torch.full(shape, 0.0005), 2000.0, 4.0, 0.6

    crm = SimpleNamespace(rho_d=rho, u=u, v=v, w=w, theta_m=thm, q_n=q_n, q_p=q_p, dx=dx, dy=dx, f_coriolis=None)
    vgrid = SimpleNamespace(crm_sponge_c=sp_c, crm_sponge_w=sp_w)
    step_crm_rk3_hevi(crm, vgrid, dt, beta, z_c_col=z.view(nz, 1), dz_c_col=dz_c.view(nz, 1), sgs_in=sgs)
    ref = (crm.rho_d, crm.rho_d * crm.theta_m, crm.u, crm.v, crm.w)
    assert (crm.u - u).abs().max() > 1.0

    def check(out: tuple[torch.Tensor, ...], name: str) -> None:
        for got, want, tol, field in zip(out, ref, (2e-5, 5e-3, 1e-2, 1e-2, 5e-3), ("rho", "Thm", "u", "v", "w")):
            assert (got - want).abs().max() < tol, f"{name} {field}: {float((got - want).abs().max()):.2e}"

    # 1. Two-kernel split (`crm_2d_stage_prep_simd` + `crm_2d_fast_hevi_simd`)
    monkeypatch.setattr(K, "_get_gpu_lib", lambda *_a, **_k: sim_lib)
    dt_ac_max = 0.85 * dx / 350.0
    out = K.run_crm_rk3_hevi_metal(
        dt, beta, dt_ac_max, C.P_REF, C.R_D, C.GAMMA_D, C.GRAVITY, dx, dx,
        rho, rho * thm, u, v, w, None, *sgs, dz_c, dz_w, sp_c, sp_w[1:-1], None, q_n=q_n, q_p=q_p,
    )
    check(out, "stage_prep")

    # 2. Fused kernels, called as in `run_crm_rk3_hevi_metal`
    n_ac = [max(1, math.ceil(tau / dt_ac_max)) for tau in (dt / 3.0, dt / 2.0, dt)]
    n_tg = (n_col * nx + 31) // 32
    for name in ("crm_2d_rk3_stage_fused_simd", "crm_2d_rk3_smem_simd" if nz <= 48 else "crm_2d_rk3_smem_simd_64"):
        out = tuple(torch.empty_like(t) for t in (rho, thm, u, v, w))
        bank = tuple(torch.empty_like(t) for t in out)
        getattr(sim_lib, name)(
            rho, rho * thm, u, v, w, *out, *bank, q_n, q_p, *sgs,
            (1.0 / dz_c).view(nz, 1).contiguous(), (1.0 / dz_w).view(nz - 1, 1).contiguous(),
            torch.cat([sp_c, sp_w[1:-1]]), torch.zeros(1),
            torch.empty(n_tg, nz, 4, 32, 4), torch.empty(shape), torch.empty_like(w),
            [nz, n_col, (int(ws3) << 31) | (n_tg << 16) | nx, (1 << 18) | (n_ac[0] << 12) | (n_ac[1] << 6) | n_ac[2]],
            [C.P_REF, C.R_D, C.GAMMA_D, dx], [dt, beta, C.GRAVITY, 1.0],
            threads=(n_tg * 32,), group_size=(32,),
        )
        check(out, name)
