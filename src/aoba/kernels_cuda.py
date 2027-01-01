"""Automatic single-source Metal-to-CUDA transpiler and PyTorch CUDA kernel backend for AOBA.

Translates AOBA's 56 fused Metal compute shaders (`kernels.py`, `kernels_extra.py`,
`kernels_physics.py`, `kernels_esm.py`) directly into native NVIDIA CUDA C++17 kernels compiled on demand
via `torch.utils.cpp_extension.load_inline`, exposing an identical `lib.<kernel>(...,
threads=..., group_size=...)` dispatch interface so every physics and dynamics module
automatically accelerates on both Apple Silicon (`mps`) and NVIDIA GPUs (`cuda`) from a
single source of truth.

References
----------
- NVIDIA CUDA C++ Programming Guide (warp shuffle primitives `__shfl_sync`,
  `__shfl_xor_sync`, shared memory synchronization `__syncthreads`, IEEE-754 float32 math).
- PyTorch C++/CUDA Extension API (`torch.utils.cpp_extension.load_inline`,
  `at::cuda::getCurrentCUDAStream`, `c10::cuda::CUDAGuard`).
- AOBA Metal shader specification (`src/aoba/kernels.py`, `src/aoba/kernels_extra.py`,
  `src/aoba/kernels_physics.py`).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
from dataclasses import dataclass
from typing import Any
import warnings
import torch


_CUDA_LIB_CACHE: dict[str, Any] = {}
_CUDA_LIB_FAILED: set[str] = set()

# Register-heavy column kernels achieve higher SM occupancy at block_size=128 on A100/H100
_HEAVY_COL_KERNELS: frozenset[str] = frozenset({
    "rad_ckd_col",
    "rad_four_band_col",
    "crm_microphysics_col",
    "crm_microphysics_2m_col",
    "crm_mynn_col",
    "crm_mynn_col_128",
    "crm_fast_hevi_col",
    "scvt_fast_cell_hevi",
    "scvt_fast_cell_hevi_l2",
    "scvt_fast_cell_hevi_128",
    "scvt_fast_cell_hevi_128_l2",
    "oro_gwd_col",
    "ngwd_propagate_col",
    "dust_column_col",
    "natural_aerosol_4sp_col",
    "aerosol_bc_aging_arg00_ccn_col",
    "ocean_bgc_column_col",
    "two_leaf_gas_exchange_col",
    "surface_transfer_col",
    "rad_rrtmgp_lw_grp",
    "rad_rrtmgp_sw_grp",
    "rad_ckd_hd_col",
    "microphysics_6class_col",
    "ozone_chem_col",
    "dynamic_lake_step_col",
    "ogcm_multi_vdiff_col",
    "conv_cmt_col",
    "crm_distill_closure_col",
    "crm_3d_fct_quad_flux_td_col",
    "ogcm_fct_limit_kahan_col",
    "ogcm_fct_limit_kahan_k8",
})

_DYN_COL_SMEM_KERNELS: dict[str, tuple[int, str, int]] = {
    "crm_mynn_col": (4, "u_dim[0]", 64),
    "explicit_lightning_charge_col": (7, "u_p0[0]", 64),
}

_KERNEL_MAX_THREADS: dict[str, int] = {
    "crm_3d_fct_11_tg": 416,
    "crm_3d_stage_prep_tg": 416,
    "crm_3d_fast_hevi_tg": 416,
    "crm_3d_rk3_stage0_nav1_tg": 416,
    "explicit_lightning_hadv_tg_3d": 416,
    "crm_pool_reanchor_pre_tg": 512,
    "ossp_subgrid_struct_col": 64,
    "ngwd_full_col": 32,
    "crm_mynn_col": 32,
    "explicit_lightning_charge_col": 32,
    "crm_fast_uv_hevi_tile8x4x12": 384,
    "crm_fast_uv_hevi_tile8x4x16": 512,
    "crm_fast_uv_hevi_tile8x8x4": 256,
    "crm_fast_uv_hevi_tile8x8x6": 384,
    "crm_fast_uv_hevi_tile8x8x8": 512,
    "scvt_fast_cell_hevi_tz12": 384,
    "scvt_fast_cell_hevi_tz16": 512,
}

_KERNEL_MIN_BLOCKS: dict[str, int] = {
    "crm_fast_uv_hevi_tile8x4x8": 2,
    "crm_fast_uv_hevi_tile8x4x8_64": 1,
    "crm_fast_uv_hevi_tile8x4x12": 2,
    "crm_fast_uv_hevi_tile8x4x16": 2,
    "crm_fast_uv_hevi_tile8x8x4": 2,
    "crm_fast_uv_hevi_tile8x8x6": 2,
    "crm_fast_uv_hevi_tile8x8x8": 1,
    "crm_3d_fct_quad_flux_td_tz8": 2,
    "scvt_fast_cell_hevi_tz8": 2,
    "scvt_fast_cell_hevi_tz12": 2,
    "scvt_fast_cell_hevi_tz16": 1,
    "scvt_fct_cell_td_tz8": 2,
    "ngwd_full_col": 16,
}


@dataclass(frozen=True)
class KernelParam:
    """Single parsed parameter of a Metal/CUDA compute kernel."""

    name: str
    kind: str  # 'f32_const_ptr', 'f32_ptr', 'f32x4_const_ptr', 'f32x4_ptr', 'i32_const_ptr', 'uint', 'ulong', 'float', 'ulong4', 'float4'
    buffer_index: int


@dataclass(frozen=True)
class KernelSpec:
    """Metadata for a transpiled compute kernel."""

    name: str
    params: tuple[KernelParam, ...]
    uses_simd: bool
    uses_shared: bool
    shared_bytes: int = 0


def _strip_comments(text: str) -> str:
    """Remove C/C++ line and block comments from parameter lists."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of `close_ch` matching `open_ch` at `open_idx`, ignoring comments."""
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n:
            nxt = src[i + 1]
            if nxt == "/":
                nl = src.find("\n", i + 2)
                i = n if nl < 0 else nl + 1
                continue
            if nxt == "*":
                end = src.find("*/", i + 2)
                i = n if end < 0 else end + 2
                continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch!r} at offset {open_idx}")


def _find_matching_brace(src: str, open_idx: int) -> int:
    """Return index of '}' matching '{' at `open_idx`, ignoring comments."""
    return _find_matching_delim(src, open_idx, "{", "}")


def _parse_buffer_param(decl_no_attr: str, buf_idx: int) -> KernelParam:
    """Parse a normalized Metal `[[buffer(i)]]` declaration into a `KernelParam`."""
    s = " ".join(decl_no_attr.split())
    m = re.match(r"^(.*?)\s+([A-Za-z_]\w*)$", s)
    if not m:
        raise ValueError(f"Cannot parse Metal parameter declaration: {decl_no_attr!r}")
    type_part = re.sub(r"\s*([*&])\s*", r"\1", m.group(1).strip())
    name = m.group(2)

    mapping = {
        "device const float*": "f32_const_ptr",
        "device float*": "f32_ptr",
        "device const half*": "f16_const_ptr",
        "device half*": "f16_ptr",
        "device const float2*": "f32x2_const_ptr",
        "device float2*": "f32x2_ptr",
        "device const float4*": "f32x4_const_ptr",
        "device float4*": "f32x4_ptr",
        "device const int*": "i32_const_ptr",
        "device const uint*": "u32_const_ptr",
        "device uint*": "u32_ptr",
        "device const uint2*": "u32x2_const_ptr",
        "device uint2*": "u32x2_ptr",
        "device const uchar*": "u8_const_ptr",
        "device uchar*": "u8_ptr",
        "constant uint&": "uint",
        "constant ulong&": "ulong",
        "constant float&": "float",
        "constant ulong4&": "ulong4",
        "constant float4&": "float4",
    }
    if type_part not in mapping:
        raise ValueError(f"Unsupported Metal parameter type {type_part!r} in {decl_no_attr!r}")
    return KernelParam(name=name, kind=mapping[type_part], buffer_index=buf_idx)


def _cuda_param_decl(p: KernelParam) -> str:
    """Return CUDA `__global__` parameter declaration for `p` (`__restrict__` on read-only ptrs)."""
    decls = {
        "f32_const_ptr": f"const float* __restrict__ {p.name}",
        "f32_ptr": f"float* {p.name}",
        "f16_const_ptr": f"const half* __restrict__ {p.name}",
        "f16_ptr": f"half* {p.name}",
        "f32x2_const_ptr": f"const float2* __restrict__ {p.name}",
        "f32x2_ptr": f"float2* {p.name}",
        "f32x4_const_ptr": f"const float4* __restrict__ {p.name}",
        "f32x4_ptr": f"float4* {p.name}",
        "i32_const_ptr": f"const int* __restrict__ {p.name}",
        "u32_const_ptr": f"const uint* __restrict__ {p.name}",
        "u32_ptr": f"uint* {p.name}",
        "u32x2_const_ptr": f"const uint2* __restrict__ {p.name}",
        "u32x2_ptr": f"uint2* {p.name}",
        "u8_const_ptr": f"const unsigned char* __restrict__ {p.name}",
        "u8_ptr": f"unsigned char* {p.name}",
        "uint": f"uint {p.name}",
        "ulong": f"ulong {p.name}",
        "float": f"float {p.name}",
        "ulong4": f"aoba_ulong4 {p.name}",
        "float4": f"float4 {p.name}",
    }
    return decls[p.kind]


def _transform_body_code(code: str) -> str:
    """Translate MSL expressions/qualifiers inside helpers and kernel bodies to CUDA C++17."""
    # Address-space qualifiers on local pointers/references and shared arrays
    code = re.sub(
        r"\bthreadgroup_barrier\s*\(\s*mem_flags::(?:mem_threadgroup|mem_device)(?:\s*\|\s*mem_flags::(?:mem_threadgroup|mem_device))?\s*\)",
        "AOBA_SYNCTHREADS()",
        code,
    )
    code = re.sub(
        r"\bsimdgroup_barrier\s*\(\s*mem_flags::(?:mem_threadgroup|mem_device)(?:\s*\|\s*mem_flags::(?:mem_threadgroup|mem_device))?\s*\)",
        "AOBA_SYNCWARP()",
        code,
    )
    # Strip Metal address-space qualifier on pointers/references to shared memory
    # (e.g., `threadgroup float* wm = ...` -> `float* wm = ...`) before turning
    # shared array declarations (`threadgroup float sm[...]`) into `__shared__`.
    code = re.sub(
        r"\bthreadgroup\s+((?:const\s+)?[A-Za-z_]\w*\s*[*&])",
        r"\1",
        code,
    )
    code = re.sub(r"\bthreadgroup\b", "AOBA_SHARED", code)
    code = re.sub(r"\bdevice\s+const\b", "const", code)
    code = re.sub(r"\bdevice\b\s+", "", code)
    code = re.sub(r"\bthread\s+const\b", "const", code)
    code = re.sub(r"\bthread\b\s+", "", code)

    # Warp shuffle intrinsics
    code = re.sub(r"\bsimd_shuffle_xor\s*\(", "aoba_shfl_xor(", code)
    code = re.sub(r"\bsimd_shuffle\s*\(", "aoba_shfl(", code)

    # Portable loop unrolling: active on Metal & nvcc (__CUDACC__), zero warnings on C++17 host sim
    code = re.sub(
        r"^\s*#pragma\s+unroll\b([^\n]*)",
        lambda m: f"#ifdef __CUDACC__\n#pragma unroll{m.group(1)}\n#endif",
        code,
        flags=re.M,
    )
    # Vector constructors (handles both 1-arg splats like float4(0.0f) and N-arg constructors)
    code = re.sub(r"\bfloat4\s*\(", "aoba_float4(", code)
    code = re.sub(r"\bfloat2\s*\(", "aoba_float2(", code)
    return code


_CUDA_PREAMBLE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#endif

namespace aoba_k {

using uint = unsigned int;
using ushort = unsigned short;
using uchar = unsigned char;
using ulong = unsigned long long;

struct aoba_ulong4 {
    unsigned long long x;
    unsigned long long y;
    unsigned long long z;
    unsigned long long w;
};

#ifdef __CUDACC__
using half = ::__half;
#define AOBA_GLOBAL __global__
#define AOBA_LAUNCH_BOUNDS(mx) __launch_bounds__(mx, 1)
#define AOBA_LAUNCH_BOUNDS2(mx, mb) __launch_bounds__(mx, mb)
#define AOBA_DEVICE __device__ __forceinline__
#define AOBA_SHARED __shared__
#define AOBA_SYNCTHREADS() __syncthreads()
#define AOBA_SYNCWARP() __syncwarp()
#define AOBA_WARP_SYNC() __syncwarp()
#define AOBA_UNROLL _Pragma("unroll")

extern __shared__ float _aoba_smem_col_dyn[];
struct _AobaSmemColArr {
    uint base;
    uint stride;
    AOBA_DEVICE float& operator[](uint k) const {
        return _aoba_smem_col_dyn[base + k * stride];
    }
    AOBA_DEVICE float& operator[](int k) const {
        return _aoba_smem_col_dyn[base + static_cast<uint>(k) * stride];
    }
};

AOBA_DEVICE float h2f(half h) { return __half2float(h); }
AOBA_DEVICE half f2h(float f) { return __float2half_rn(fminf(fmaxf(f, -65500.0f), 65500.0f)); }
AOBA_DEVICE uint pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f), fminf(fmaxf(b, -65500.0f), 65500.0f));
    uint u = 0u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}
AOBA_DEVICE void unpack_h2(uint u, float &a, float &b) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    a = __low2float(h);
    b = __high2float(h);
}
AOBA_DEVICE float2 unpack_h2(uint u) {
    float a, b;
    unpack_h2(u, a, b);
    return make_float2(a, b);
}
AOBA_DEVICE uint2 pack_h4(float a, float b, float c, float d) {
    return make_uint2(pack_h2(a, b), pack_h2(c, d));
}
AOBA_DEVICE void unpack_h4(uint2 u, float &a, float &b, float &c, float &d) {
    unpack_h2(u.x, a, b);
    unpack_h2(u.y, c, d);
}
AOBA_DEVICE float4 unpack_h4(uint2 u) {
    float a, b, c, d;
    unpack_h4(u, a, b, c, d);
    return make_float4(a, b, c, d);
}
AOBA_DEVICE uint pack_u16_2(float a, float b) {
    uint ia = static_cast<uint>(fminf(fmaxf(a, 0.0f) * 65535.0f + 0.5f, 65535.0f));
    uint ib = static_cast<uint>(fminf(fmaxf(b, 0.0f) * 65535.0f + 0.5f, 65535.0f));
    return ia | (ib << 16u);
}
AOBA_DEVICE void unpack_u16_2(uint u, float &a, float &b) {
    a = static_cast<float>(u & 0xFFFFu) * (1.0f / 65535.0f);
    b = static_cast<float>(u >> 16u) * (1.0f / 65535.0f);
}
AOBA_DEVICE float2 unpack_u16_2(uint u) {
    return make_float2(
        static_cast<float>(u & 0xFFFFu) * (1.0f / 65535.0f),
        static_cast<float>(u >> 16u) * (1.0f / 65535.0f)
    );
}
AOBA_DEVICE uint2 pack_u2(uint a, uint b) { return make_uint2(a, b); }
AOBA_DEVICE uint f32_to_u32(float v) { return __float_as_uint(v); }
AOBA_DEVICE float u32_to_f32(uint u) { return __uint_as_float(u); }

AOBA_DEVICE float2 aoba_float2(float x, float y) { return make_float2(x, y); }
AOBA_DEVICE float2 aoba_float2(float v) { return make_float2(v, v); }
AOBA_DEVICE float4 aoba_float4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
AOBA_DEVICE float4 aoba_float4(float v) { return make_float4(v, v, v, v); }

AOBA_DEVICE float aoba_shfl(float val, uint src_lane) {
    return __shfl_sync(0xffffffffu, val, static_cast<int>(src_lane));
}
AOBA_DEVICE float aoba_shfl_xor(float val, uint lane_mask) {
    return __shfl_xor_sync(0xffffffffu, val, static_cast<int>(lane_mask));
}
AOBA_DEVICE float aoba_shfl_xor(float val, ushort lane_mask) {
    return __shfl_xor_sync(0xffffffffu, val, static_cast<int>(lane_mask));
}

AOBA_DEVICE float max(float a, float b) { return fmaxf(a, b); }
AOBA_DEVICE float min(float a, float b) { return fminf(a, b); }
AOBA_DEVICE int max(int a, int b) { return a > b ? a : b; }
AOBA_DEVICE int min(int a, int b) { return a < b ? a : b; }
AOBA_DEVICE uint max(uint a, uint b) { return a > b ? a : b; }
AOBA_DEVICE uint min(uint a, uint b) { return a < b ? a : b; }
AOBA_DEVICE ulong max(ulong a, ulong b) { return a > b ? a : b; }
AOBA_DEVICE ulong min(ulong a, ulong b) { return a < b ? a : b; }
AOBA_DEVICE float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
AOBA_DEVICE int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }
AOBA_DEVICE uint clamp(uint x, uint lo, uint hi) { return x < lo ? lo : (x > hi ? hi : x); }
AOBA_DEVICE ulong clamp(ulong x, ulong lo, ulong hi) { return x < lo ? lo : (x > hi ? hi : x); }
AOBA_DEVICE float fabs(float x) { return fabsf(x); }
AOBA_DEVICE float floor(float x) { return floorf(x); }
AOBA_DEVICE float exp(float x) { return expf(x); }
AOBA_DEVICE float exp2(float x) { return exp2f(x); }
AOBA_DEVICE float expm1(float x) { return expm1f(x); }
AOBA_DEVICE float log(float x) { return logf(x); }
AOBA_DEVICE float log2(float x) { return log2f(x); }
AOBA_DEVICE float log1p(float x) { return log1pf(x); }
AOBA_DEVICE float pow(float a, float b) { return powf(a, b); }
AOBA_DEVICE float sqrt(float x) { return sqrtf(x); }
AOBA_DEVICE float rsqrt(float x) { return rsqrtf(x); }
AOBA_DEVICE float sin(float x) { return sinf(x); }
AOBA_DEVICE float cos(float x) { return cosf(x); }
AOBA_DEVICE float tanh(float x) { return tanhf(x); }
AOBA_DEVICE float acos(float x) { return acosf(x); }
AOBA_DEVICE float atan(float x) { return atanf(x); }
AOBA_DEVICE float atan2(float y, float x) { return atan2f(y, x); }
AOBA_DEVICE float fma(float a, float b, float c) { return fmaf(a, b, c); }
AOBA_DEVICE bool isnan(float x) { return ::isnan(x); }
AOBA_DEVICE bool isinf(float x) { return ::isinf(x); }

#define AOBA_GRID_GID() (static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x) + static_cast<unsigned long long>(threadIdx.x))
#define AOBA_LOCAL_LID() (threadIdx.x)
#define AOBA_GROUP_ID() (blockIdx.x)
#define AOBA_SIMD_LANE() (threadIdx.x & 31u)
#endif
"""


def transpile_metal_to_cuda(msl_src: str) -> tuple[str, list[KernelSpec]]:
    """Transpile AOBA's Metal shader source into CUDA C++17 kernel bodies + metadata."""
    cleaned = re.sub(r"^\s*#include\s*<metal_stdlib>\s*$", "", msl_src, flags=re.M)
    cleaned = re.sub(r"^\s*using\s+namespace\s+metal\s*;\s*$", "", cleaned, flags=re.M)

    out_chunks: list[str] = [_CUDA_PREAMBLE]
    specs: list[KernelSpec] = []

    pos = 0
    n = len(cleaned)
    kernel_pat = re.compile(r"\bkernel\s+void\s+(\w+)\s*\(")

    while pos < n:
        m = kernel_pat.search(cleaned, pos)
        if m is None:
            tail = cleaned[pos:]
            out_chunks.append(_transform_non_kernel_chunk(tail))
            break

        # Emit everything before this kernel (helper functions, #define, comments)
        prefix = cleaned[pos:m.start()]
        out_chunks.append(_transform_non_kernel_chunk(prefix))

        kname = m.group(1)
        # Find matching ')' for parameter list, ignoring line/block comments
        p_open = m.end() - 1
        p_close = _find_matching_delim(cleaned, p_open, "(", ")")
        params_raw = cleaned[p_open + 1:p_close]

        brace_open = cleaned.find("{", p_close)
        brace_close = _find_matching_brace(cleaned, brace_open)
        body_raw = cleaned[brace_open + 1:brace_close]

        # Parse kernel parameters
        params_nc = _strip_comments(params_raw)
        buf_params: list[KernelParam] = []
        id_inits: list[str] = []

        for raw_item in params_nc.split(","):
            item = " ".join(raw_item.split())
            if not item:
                continue
            attr_m = re.search(r"\[\[\s*([^\]]+?)\s*\]\]", item)
            if not attr_m:
                raise ValueError(f"Kernel {kname} parameter missing [[...]] attribute: {item!r}")
            attr = attr_m.group(1).strip()
            decl_no_attr = item[:attr_m.start()].strip()

            buf_m = re.match(r"^buffer\s*\(\s*(\d+)\s*\)$", attr)
            if buf_m:
                buf_params.append(_parse_buffer_param(decl_no_attr, int(buf_m.group(1))))
            else:
                var_m = re.match(r"^(?:const\s+)?(?:uint|int|ushort|ulong)\s+([A-Za-z_]\w*)$", decl_no_attr)
                if not var_m:
                    raise ValueError(f"Kernel {kname} unexpected thread-id param: {item!r}")
                vname = var_m.group(1)
                if attr == "thread_position_in_grid":
                    id_inits.append(f"    const ulong {vname} = AOBA_GRID_GID();")
                elif attr == "thread_position_in_threadgroup":
                    id_inits.append(f"    const uint {vname} = AOBA_LOCAL_LID();")
                elif attr == "threadgroup_position_in_grid":
                    id_inits.append(f"    const uint {vname} = AOBA_GROUP_ID();")
                elif attr == "thread_index_in_simdgroup":
                    id_inits.append(f"    const uint {vname} = AOBA_SIMD_LANE();")
                else:
                    raise ValueError(f"Kernel {kname} unsupported attribute [[{attr}]]")

        # Validate buffer indices are contiguous 0..K-1 in declaration order
        expected_idxs = list(range(len(buf_params)))
        actual_idxs = [p.buffer_index for p in buf_params]
        if actual_idxs != expected_idxs:
            buf_params.sort(key=lambda p: p.buffer_index)
            if [p.buffer_index for p in buf_params] != expected_idxs:
                raise ValueError(f"Kernel {kname} non-contiguous buffer indices: {actual_idxs}")

        body_cuda = _transform_body_code(body_raw)
        body_nc = _strip_comments(body_cuda)
        uses_simd = (
            ("aoba_shfl(" in body_nc)
            or ("aoba_shfl_xor(" in body_nc)
            or any("AOBA_SIMD_LANE()" in x for x in id_inits)
        )
        uses_shared = ("AOBA_SHARED" in body_nc) or ("AOBA_SYNCTHREADS()" in body_nc) or ("_smem" in kname)
        _smem_type_bytes = {
            "float4": 16, "ulong2": 16, "float2": 8, "double": 8, "ulong": 8,
            "float": 4, "int": 4, "uint": 4, "half": 2, "ushort": 2, "uchar": 1, "char": 1,
        }
        shared_bytes = 0
        for _sm in re.finditer(
            r"\bAOBA_SHARED\s+(float4|ulong2|float2|double|ulong|float|int|uint|half|ushort|uchar|char)\s+[A-Za-z_]\w*\s*\[\s*(\d+)u?\s*\]",
            body_nc,
        ):
            shared_bytes += _smem_type_bytes.get(_sm.group(1), 4) * int(_sm.group(2))

        if (kname in ("scvt_fast_cell_hevi_tz8", "scvt_fast_cell_hevi_tz12", "scvt_fast_cell_hevi_tz16")
                or "AOBA_SCVT_FAST_CELL_HEVI_TZ_BODY" in body_nc):
            uses_shared = True
            shared_bytes = max(
                shared_bytes,
                {"scvt_fast_cell_hevi_tz8": 45056, "scvt_fast_cell_hevi_tz12": 46080, "scvt_fast_cell_hevi_tz16": 47104}.get(kname, 0),
            )
        param_sig = ",\n    ".join(_cuda_param_decl(p) for p in buf_params)
        id_block = "\n".join(id_inits) + ("\n" if id_inits else "")
        if kname in _KERNEL_MAX_THREADS or kname in _KERNEL_MIN_BLOCKS:
            mx = _KERNEL_MAX_THREADS.get(kname, 256)
            mb = _KERNEL_MIN_BLOCKS.get(kname, 1)
            lb_attr = f" AOBA_LAUNCH_BOUNDS2({mx}, {mb})"
        else:
            lb_attr = ""
        out_chunks.append(
            f"\nAOBA_GLOBAL{lb_attr} void {kname}(\n    {param_sig}\n) {{\n{id_block}{body_cuda}\n}}\n"
        )
        specs.append(
            KernelSpec(
                name=kname,
                params=tuple(buf_params),
                uses_simd=uses_simd,
                uses_shared=uses_shared,
                shared_bytes=shared_bytes,
            )
        )
        pos = brace_close + 1

    if "AOBA_CRM_FAST_UV_HEVI_TILE8X4X8_BODY" in msl_src:
        out_chunks.append(
            r"""
#ifdef __CUDACC__
struct CoopHeviSharedPtrs {
    const float* cur[5];
    float* nxt[5];
    unsigned long long acc_m;
};
#define AOBA_CRM_FAST_UV_HEVI_COOP_KERNEL(KNAME, MIN_BLK, S_MAX) \
AOBA_GLOBAL AOBA_LAUNCH_BOUNDS2(256, MIN_BLK) void KNAME( \
    const float* __restrict__ rho_in, const float* __restrict__ Thm_in, \
    const float* __restrict__ u_in, const float* __restrict__ v_in, const float* __restrict__ w_in, \
    float* rho_b0, float* Thm_b0, float* u_b0, float* v_b0, float* w_b0, \
    float* rho_b1, float* Thm_b1, float* u_b1, float* v_b1, float* w_b1, \
    const float2* __restrict__ uv_tot2, const ::uint2* __restrict__ c_anom_h4, \
    const ::uint2* __restrict__ th_slow_h4, const float2* __restrict__ th_lin2, \
    const float4* __restrict__ hevi_w_f4, const ::uint2* __restrict__ hevi_w_h4, \
    const float* __restrict__ prep_scale, \
    const float* __restrict__ dz_c, const float* __restrict__ dz_w_int, const float* __restrict__ sponge_w, \
    const float* __restrict__ q_load, \
    float* fx_acc, float* fy_acc, float* fz_acc, \
    aoba_ulong4 u_dim, aoba_ulong4 u_coop, float4 f_p0, float4 f_p1 \
) { \
    ::cooperative_groups::grid_group _coop_grid = ::cooperative_groups::this_grid(); \
    __shared__ float sm_p[480]; \
    __shared__ float sm_thm[480]; \
    __shared__ float sm_fx[288]; \
    __shared__ float sm_fThx[288]; \
    __shared__ float sm_fy[320]; \
    __shared__ float sm_fThy[320]; \
    __shared__ float sm_work[1]; \
    __shared__ CoopHeviSharedPtrs _sm_ptrs; \
    const uint _n_ac = static_cast<uint>(u_coop.y >> 2ULL); \
    const uint _first_acc = static_cast<uint>(u_coop.y & 3ULL); \
    _Pragma("unroll 1") \
    for (uint _ac_i = 0u; _ac_i < _n_ac; ++_ac_i) { \
        if (threadIdx.x == 0u) { \
            _sm_ptrs.cur[0] = (_ac_i == 0u) ? rho_in : (((_ac_i & 1u) != 0u) ? rho_b0 : rho_b1); \
            _sm_ptrs.cur[1] = (_ac_i == 0u) ? Thm_in : (((_ac_i & 1u) != 0u) ? Thm_b0 : Thm_b1); \
            _sm_ptrs.cur[2] = (_ac_i == 0u) ? u_in   : (((_ac_i & 1u) != 0u) ? u_b0   : u_b1); \
            _sm_ptrs.cur[3] = (_ac_i == 0u) ? v_in   : (((_ac_i & 1u) != 0u) ? v_b0   : v_b1); \
            _sm_ptrs.cur[4] = (_ac_i == 0u) ? w_in   : (((_ac_i & 1u) != 0u) ? w_b0   : w_b1); \
            _sm_ptrs.nxt[0] = ((_ac_i & 1u) == 0u) ? rho_b0 : rho_b1; \
            _sm_ptrs.nxt[1] = ((_ac_i & 1u) == 0u) ? Thm_b0 : Thm_b1; \
            _sm_ptrs.nxt[2] = ((_ac_i & 1u) == 0u) ? u_b0   : u_b1; \
            _sm_ptrs.nxt[3] = ((_ac_i & 1u) == 0u) ? v_b0   : v_b1; \
            _sm_ptrs.nxt[4] = ((_ac_i & 1u) == 0u) ? w_b0   : w_b1; \
            _sm_ptrs.acc_m = (_first_acc == 0u) ? 0ULL : ((_ac_i == 0u) ? static_cast<unsigned long long>(_first_acc) : 2ULL); \
        } \
        __syncthreads(); \
        const uint ltid = AOBA_LOCAL_LID(); \
        const uint tg_id = AOBA_GROUP_ID(); \
        const aoba_ulong4 u_flg{u_coop.x, _sm_ptrs.acc_m, u_coop.z, u_coop.w}; \
        { \
            AOBA_CRM_FAST_UV_HEVI_TILE8X4X8_BODY(S_MAX) \
        } \
        if (_ac_i + 1u < _n_ac) { \
            _coop_grid.sync(); \
        } \
    } \
}
#define rho_cur (_sm_ptrs.cur[0])
#define Thm_cur (_sm_ptrs.cur[1])
#define u_cur   (_sm_ptrs.cur[2])
#define v_cur   (_sm_ptrs.cur[3])
#define w_cur   (_sm_ptrs.cur[4])
#define rho_nxt (_sm_ptrs.nxt[0])
#define Thm_nxt (_sm_ptrs.nxt[1])
#define u_nxt   (_sm_ptrs.nxt[2])
#define v_nxt   (_sm_ptrs.nxt[3])
#define w_nxt   (_sm_ptrs.nxt[4])
AOBA_CRM_FAST_UV_HEVI_COOP_KERNEL(crm_fast_uv_hevi_coop_tile8x4x8, 2, 6u)
AOBA_CRM_FAST_UV_HEVI_COOP_KERNEL(crm_fast_uv_hevi_coop_tile8x4x8_64, 1, 8u)
#undef w_nxt
#undef v_nxt
#undef u_nxt
#undef Thm_nxt
#undef rho_nxt
#undef w_cur
#undef v_cur
#undef u_cur
#undef Thm_cur
#undef rho_cur
#undef AOBA_CRM_FAST_UV_HEVI_COOP_KERNEL

AOBA_GLOBAL AOBA_LAUNCH_BOUNDS2(384, 2) void crm_fast_uv_hevi_coop_tile8x8x6(
    const float* __restrict__ rho_in, const float* __restrict__ Thm_in,
    const float* __restrict__ u_in, const float* __restrict__ v_in, const float* __restrict__ w_in,
    float* rho_b0, float* Thm_b0, float* u_b0, float* v_b0, float* w_b0,
    float* rho_b1, float* Thm_b1, float* u_b1, float* v_b1, float* w_b1,
    const float2* __restrict__ uv_tot2, const ::uint2* __restrict__ c_anom_h4,
    const ::uint2* __restrict__ th_slow_h4, const float2* __restrict__ th_lin2,
    const float4* __restrict__ hevi_w_f4, const ::uint2* __restrict__ hevi_w_h4,
    const float* __restrict__ prep_scale,
    const float* __restrict__ dz_c, const float* __restrict__ dz_w_int, const float* __restrict__ sponge_w,
    const float* __restrict__ q_load,
    float* fx_acc, float* fy_acc, float* fz_acc,
    aoba_ulong4 u_dim, aoba_ulong4 u_coop, float4 f_p0, float4 f_p1
) {
    ::cooperative_groups::grid_group _coop_grid = ::cooperative_groups::this_grid();
    const uint K = static_cast<uint>(u_dim.x);
    const uint n_col = static_cast<uint>(u_dim.y);
    const uint ny = static_cast<uint>(u_dim.z);
    const uint nx = static_cast<uint>(u_dim.w);
    const uint dz_cols = static_cast<uint>(u_coop.x);
    const uint _n_ac = static_cast<uint>(u_coop.y >> 2ULL);
    const uint _first_acc = static_cast<uint>(u_coop.y & 3ULL);
    const uint col_0 = (u_coop.w > 0ULL) ? static_cast<uint>(u_coop.z) : 0u;
    const uint cur_b = (u_coop.w > 0ULL) ? static_cast<uint>(u_coop.w) : n_col;
    if (K < 2u || K > 46u || nx < 2u || ny < 2u) return;

    const uint tiles_x = (nx + 7u) >> 3u;
    const uint tiles_y = (ny + 7u) >> 3u;
    const uint tiles_per_col = tiles_x * tiles_y;
    const uint tg_id = AOBA_GROUP_ID();
    const uint col_loc = tg_id / tiles_per_col;
    if (col_loc >= cur_b) return;
    const uint col = col_0 + col_loc;
    if (col >= n_col) return;

    const uint stride_c = ny * nx;
    const uint M = n_col * stride_c;
    const uint M_s = cur_b * stride_c;
    const uint ltid = AOBA_LOCAL_LID();
    const uint xy = ltid & 63u;
    const uint lz = ltid >> 6u;
    const uint lx = xy & 7u;
    const uint ly = xy >> 3u;

    const uint t_rem = tg_id - col_loc * tiles_per_col;
    const uint ty = t_rem / tiles_x;
    const uint tx = t_rem - ty * tiles_x;
    const uint tx0 = tx * 8u;
    const uint ty0 = ty * 8u;
    const uint tw = min(8u, nx - tx0);
    const uint th = min(8u, ny - ty0);
    const bool active = (lx < tw) && (ly < th);
    const bool is_perim_T = active && (lx == 0u || lx + 1u == tw || ly == 0u || ly + 1u == th);
    const bool is_right_u = active && (lx + 1u == tw);
    const bool is_top_v = active && (ly + 1u == th);

    const uint base_col = col * stride_c;
    const uint base_col_s = col_loc * stride_c;
    const uint col_dz = (dz_cols > 1u) ? col : 0u;
    const uint tid_loc = active ? ((ty0 + ly) * nx + (tx0 + lx)) : 0u;
    const uint tid = base_col + tid_loc;
    const uint tid_s = base_col_s + tid_loc;

    const uint ix_l = (tx0 > 0u) ? (tx0 - 1u) : (nx - 1u);
    const uint ix_r = (tx0 + tw < nx) ? (tx0 + tw) : 0u;
    const uint iy_b = (ty0 > 0u) ? (ty0 - 1u) : (ny - 1u);
    const uint iy_t = (ty0 + th < ny) ? (ty0 + th) : 0u;

    uint h_p_pk = 0u;
    if (xy < 8u && xy < th) {
        h_p_pk = 0x80000000u | (((xy + 1u) * 10u) << 20u) | ((ty0 + xy) * nx + ix_l);
    } else if (xy >= 8u && xy < 16u && (xy - 8u) < th) {
        const uint hs = xy - 8u;
        h_p_pk = 0x80000000u | (((hs + 1u) * 10u + (tw + 1u)) << 20u) | ((ty0 + hs) * nx + ix_r);
    } else if (xy >= 16u && xy < 24u && (xy - 16u) < tw) {
        const uint hs = xy - 16u;
        h_p_pk = 0x80000000u | ((hs + 1u) << 20u) | (iy_b * nx + (tx0 + hs));
    } else if (xy >= 24u && xy < 32u && (xy - 24u) < tw) {
        const uint hs = xy - 24u;
        h_p_pk = 0x80000000u | (((th + 1u) * 10u + hs + 1u) << 20u) | (iy_t * nx + (tx0 + hs));
    }

    uint h_f_pk = 0u;
    uint h_f_loc = 0u;
    if (xy < 8u && xy < th) {
        const uint dph = (xy + 1u) * 10u;
        h_f_loc = (ty0 + xy) * nx + ix_l;
        h_f_pk = 0x80000000u | (dph << 18u) | ((dph + 1u) << 10u) | (xy * 9u);
    } else if (xy >= 8u && xy < 16u && (xy - 8u) < tw) {
        const uint hs = xy - 8u;
        h_f_loc = iy_b * nx + (tx0 + hs);
        h_f_pk = 0x80000000u | 0x40000000u | ((hs + 1u) << 18u) | ((10u + hs + 1u) << 10u) | hs;
    }

    const float dt_ac = f_p0.x;
    const float beta = f_p0.y;
    const float gravity = f_p0.z;
    const float inv_dx = f_p1.x;
    const float inv_dy = f_p1.y;
    const float flux_scale = f_p1.z;
    const float dtau_f = f_p1.w;

    const uint S = (K + 5u) / 6u;
    const uint k0 = lz * S;
    const uint k1 = min(K, k0 + S);

    extern __shared__ float sm_dyn[];
    float* const sm_r     = &sm_dyn[0];
    float* const sm_T     = &sm_dyn[2944];
    float* const sm_u     = &sm_dyn[5888];
    float* const sm_v     = &sm_dyn[8832];
    float* const sm_w     = &sm_dyn[11776];
    float* const sm_alpha = &sm_dyn[14784];
    float* const sm_p     = &sm_dyn[17728];
    float* const sm_f     = &sm_dyn[18328];
    float* const sm_thm   = &sm_dyn[20056];

    float* const sm_scan0 = &sm_f[0];
    float* const sm_scan1 = &sm_f[384];
    float* const sm_scan2 = &sm_f[768];
    float* const sm_ptop  = &sm_f[1152];
    float* const sm_rttop = &sm_p[0];

    const uint p_off = lz * 100u;
    const uint f_off = lz * 288u;
    float* const sm_fx   = &sm_f[f_off];
    float* const sm_fThx = &sm_f[f_off + 72u];
    float* const sm_fy   = &sm_f[f_off + 144u];
    float* const sm_fThy = &sm_f[f_off + 216u];

    if (active) {
        _Pragma("unroll 1")
        for (uint k = k0; k < k1; ++k) {
            const uint idx = k * M + tid;
            const uint k64 = k * 64u + xy;
            sm_r[k64] = rho_in[idx];
            sm_T[k64] = Thm_in[idx];
            sm_u[k64] = u_in[idx];
            sm_v[k64] = v_in[idx];
            sm_w[k64] = w_in[idx];
        }
        if (lz == 0u) {
            sm_w[K * 64u + xy] = w_in[K * M + tid];
        }
    }
    __syncthreads();

    _Pragma("unroll 1")
    for (uint _ac_i = 0u; _ac_i < _n_ac; ++_ac_i) {
        const float* const rho_h_src = (_ac_i == 0u) ? rho_in : (((_ac_i & 1u) != 0u) ? rho_b0 : rho_b1);
        const float* const Thm_h_src = (_ac_i == 0u) ? Thm_in : (((_ac_i & 1u) != 0u) ? Thm_b0 : Thm_b1);
        const float* const u_h_src   = (_ac_i == 0u) ? u_in   : (((_ac_i & 1u) != 0u) ? u_b0   : u_b1);
        const float* const v_h_src   = (_ac_i == 0u) ? v_in   : (((_ac_i & 1u) != 0u) ? v_b0   : v_b1);
        float* const rho_dst = ((_ac_i & 1u) == 0u) ? rho_b0 : rho_b1;
        float* const Thm_dst = ((_ac_i & 1u) == 0u) ? Thm_b0 : Thm_b1;
        float* const u_dst   = ((_ac_i & 1u) == 0u) ? u_b0   : u_b1;
        float* const v_dst   = ((_ac_i & 1u) == 0u) ? v_b0   : v_b1;
        float* const w_dst   = ((_ac_i & 1u) == 0u) ? w_b0   : w_b1;
        const uint accum = (_first_acc == 0u) ? 0u : ((_ac_i == 0u) ? _first_acc : 2u);
        const bool is_last_ac = (_ac_i + 1u == _n_ac);

        float dp_blend_prev = 0.0f;
        float rtot_blend_prev = 0.0f;
        float fz_old_below = 0.0f;
        float thm_w_below = 0.0f;
        float rr_below = 1.0f;
        float rr_k0_below = 1.0f;
        float thm_w_k0_below = 0.0f;
        float r_cur = 1.0f;
        float T_cur = 300.0f;
        float thm_k = 300.0f;
        float2 tl_cur = make_float2(0.0f, 0.0f);
        float r_k1_bnd = 1.0f;
        float T_k1_bnd = 300.0f;
        float w_k1_bnd = 0.0f;

        if (active && k0 < K) {
            r_cur = sm_r[k0 * 64u + xy];
            T_cur = sm_T[k0 * 64u + xy];
            thm_k = T_cur / max(r_cur, 1.0e-8f);
            tl_cur = th_lin2[k0 * M_s + tid_s];
            if (k0 > 0u) {
                const uint idx_m1_s = (k0 - 1u) * M_s + tid_s;
                const float r_m1 = sm_r[(k0 - 1u) * 64u + xy];
                const float T_m1 = sm_T[(k0 - 1u) * 64u + xy];
                const float thm_m1 = T_m1 / max(r_m1, 1.0e-8f);
                const float w_k0 = sm_w[k0 * 64u + xy];
                const ::uint2 hh_m1_u = hevi_w_h4[idx_m1_s];
                const float2 hh_m1 = unpack_h2(hh_m1_u.x);
                const float rw_ref_m1 = 0.5f * (prep_scale[(k0 - 1u) * n_col + col] + prep_scale[k0 * n_col + col]);
                const float thw_ref_m1 = 0.5f * (prep_scale[(K + k0 - 1u) * n_col + col] + prep_scale[(K + k0) * n_col + col]);
                fz_old_below = (rw_ref_m1 * (1.0f + hh_m1.x)) * w_k0;
                rr_k0_below = u32_to_f32(hh_m1_u.y);
                thm_w_k0_below = thw_ref_m1 * (1.0f + hh_m1.y);
                const float sgn_dn = (w_k0 > 0.0f) ? 1.0f : ((w_k0 < 0.0f) ? -1.0f : 0.0f);
                const float dz_wd = dz_w_int[(k0 - 1u) * dz_cols + col_dz];
                const float cfl_dn = fabsf(w_k0) * (dt_ac / max(dz_wd, 1.0f));
                const float beta_dn = min(1.0f, max(0.0f, (cfl_dn - 0.15f) * 4.0f));
                thm_w_below = 0.5f * (thm_m1 + thm_k) - 0.5f * beta_dn * sgn_dn * (thm_k - thm_m1);
            }
            if (k1 < K) {
                r_k1_bnd = sm_r[k1 * 64u + xy];
                T_k1_bnd = sm_T[k1 * 64u + xy];
                w_k1_bnd = sm_w[k1 * 64u + xy];
            }
        }
        __syncthreads();

        const float fz_old_k0_below = fz_old_below;
        float dp_blend_0 = 0.0f;
        float rtot_blend_0 = 0.0f;

        _Pragma("unroll 1")
        for (uint s = 0u; s < S; ++s) {
            const uint k = k0 + s;
            const bool in_part = (k < k1);
            const uint kM = k * M;
            const uint kMs = k * M_s;
            const uint idx = kM + tid;
            const uint idx_s = kMs + tid_s;
            if (in_part) {
                if (active) {
                    sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)] = tl_cur.x * (T_cur - tl_cur.y);
                    sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)] = thm_k;
                }
                if ((h_p_pk & 0x80000000u) != 0u) {
                    const uint h_loc = h_p_pk & 0xFFFFFu;
                    const uint h_sm = (h_p_pk >> 20u) & 0x7FFu;
                    const float2 tl = th_lin2[kMs + base_col_s + h_loc];
                    const float Thm_hp = Thm_h_src[kM + base_col + h_loc];
                    sm_p[p_off + h_sm] = tl.x * (Thm_hp - tl.y);
                    sm_thm[p_off + h_sm] = Thm_hp / max(rho_h_src[kM + base_col + h_loc], 1.0e-8f);
                }
            }
            __syncthreads();

            float q_load_v = 1.0f;
            float tTh_v = 0.0f;
            const float r_ref = in_part ? prep_scale[k * n_col + col] : 1.0f;
            const float th_ref = in_part ? prep_scale[(K + k) * n_col + col] : 300.0f;
            if (in_part) {
                if (active) {
                    const uint k64 = k * 64u + xy;
                    const float dp_self = sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)];
                    const float dp_xp   = sm_p[p_off + (ly + 1u) * 10u + (lx + 2u)];
                    const float dp_yp   = sm_p[p_off + (ly + 2u) * 10u + (lx + 1u)];
                    const float2 uv2 = uv_tot2[idx_s];
                    const float4 ca = unpack_h4(c_anom_h4[idx_s]);
                    const ::uint2 ts_u2 = th_slow_h4[idx_s];
                    const float2 ts_th = unpack_h2(ts_u2.x);
                    q_load_v = q_load[idx];
                    tTh_v = u32_to_f32(ts_u2.y);
                    const float u0_v = sm_u[k64];
                    const float v0_v = sm_v[k64];
                    const float u1_v = u0_v + dt_ac * (uv2.x - (dp_xp - dp_self) * (inv_dx * ((1.0f + ca.z) / r_ref)));
                    const float v1_v = v0_v + dt_ac * (uv2.y - (dp_yp - dp_self) * (inv_dy * ((1.0f + ca.w) / r_ref)));
                    sm_u[k64] = u1_v;
                    sm_v[k64] = v1_v;
                    const float fx_v = (r_ref * (1.0f + ca.x)) * (1.10f * u1_v - 0.10f * u0_v);
                    const float fy_v = (r_ref * (1.0f + ca.y)) * (1.10f * v1_v - 0.10f * v0_v);
                    float th_x_ws3 = th_ref * (1.0f + ts_th.x);
                    float th_y_ws3 = th_ref * (1.0f + ts_th.y);
                    if (dtau_f > 0.0f) {
                        const float c_l1 = (fabsf(u0_v) * inv_dx + fabsf(v0_v) * inv_dy) * dtau_f;
                        const float w_upw = min(1.0f, max(0.0f, (c_l1 - 0.80f) * 2.5f));
                        const float thm_self = sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)];
                        const float thm_xp = sm_thm[p_off + (ly + 1u) * 10u + (lx + 2u)];
                        const float thm_yp = sm_thm[p_off + (ly + 2u) * 10u + (lx + 1u)];
                        const float thm_ux = (fx_v >= 0.0f) ? thm_self : thm_xp;
                        const float thm_uy = (fy_v >= 0.0f) ? thm_self : thm_yp;
                        th_x_ws3 += w_upw * (thm_ux - th_x_ws3);
                        th_y_ws3 += w_upw * (thm_uy - th_y_ws3);
                    }
                    sm_fx[ly * 9u + (lx + 1u)] = fx_v;
                    sm_fThx[ly * 9u + (lx + 1u)] = fx_v * th_x_ws3;
                    sm_fy[(ly + 1u) * 8u + lx] = fy_v;
                    sm_fThy[(ly + 1u) * 8u + lx] = fy_v * th_y_ws3;
                    if (accum == 1u) {
                        fx_acc[idx] = fx_v * flux_scale;
                        fy_acc[idx] = fy_v * flux_scale;
                    } else if (accum == 2u) {
                        fx_acc[idx] += fx_v * flux_scale;
                        fy_acc[idx] += fy_v * flux_scale;
                    }
                }
                if ((h_f_pk & 0x80000000u) != 0u) {
                    const bool is_y = (h_f_pk & 0x40000000u) != 0u;
                    const uint dph_i = (h_f_pk >> 18u) & 0xFFu;
                    const uint dp0_i = (h_f_pk >> 10u) & 0xFFu;
                    const uint fsm_i = h_f_pk & 0x3FFu;
                    const uint ih = kM + base_col + h_f_loc;
                    const uint ih_s = kMs + base_col_s + h_f_loc;
                    const float dp_h = sm_p[p_off + dph_i];
                    const float dp_0 = sm_p[p_off + dp0_i];
                    const float2 uv2_h = uv_tot2[ih_s];
                    const float4 ca_h = unpack_h4(c_anom_h4[ih_s]);
                    const float2 ts_th_h = unpack_h2(th_slow_h4[ih_s].x);
                    const float uv_adv = is_y ? uv2_h.y : uv2_h.x;
                    const float ca_inv = is_y ? ca_h.w : ca_h.z;
                    const float ca_r = is_y ? ca_h.y : ca_h.x;
                    const float th_s = is_y ? ts_th_h.y : ts_th_h.x;
                    const float inv_d_h = is_y ? inv_dy : inv_dx;
                    const float u_ih = u_h_src[ih];
                    const float v_ih = v_h_src[ih];
                    const float u0_h = is_y ? v_ih : u_ih;
                    const float u1_h = u0_h + dt_ac * (uv_adv - (dp_0 - dp_h) * (inv_d_h * ((1.0f + ca_inv) / r_ref)));
                    const float f_h = (r_ref * (1.0f + ca_r)) * (1.10f * u1_h - 0.10f * u0_h);
                    float th_face_h = th_ref * (1.0f + th_s);
                    if (dtau_f > 0.0f) {
                        const float c_l1_h = (fabsf(u_ih) * inv_dx + fabsf(v_ih) * inv_dy) * dtau_f;
                        const float w_upw_h = min(1.0f, max(0.0f, (c_l1_h - 0.80f) * 2.5f));
                        const float thm_h_l = sm_thm[p_off + dph_i];
                        const float thm_0_r = sm_thm[p_off + dp0_i];
                        const float thm_up_h = (f_h >= 0.0f) ? thm_h_l : thm_0_r;
                        th_face_h += w_upw_h * (thm_up_h - th_face_h);
                    }
                    if (is_y) {
                        sm_fy[fsm_i] = f_h;
                        sm_fThy[fsm_i] = f_h * th_face_h;
                    } else {
                        sm_fx[fsm_i] = f_h;
                        sm_fThx[fsm_i] = f_h * th_face_h;
                    }
                }
            }
            __syncthreads();

            if (in_part && active) {
                const float fx_0 = sm_fx[ly * 9u + (lx + 1u)];
                const float fx_m = sm_fx[ly * 9u + lx];
                const float fy_0 = sm_fy[(ly + 1u) * 8u + lx];
                const float fy_m = sm_fy[ly * 8u + lx];
                const float div_h_rho = (fx_0 - fx_m) * inv_dx + (fy_0 - fy_m) * inv_dy;
                const float fThx_0 = sm_fThx[ly * 9u + (lx + 1u)];
                const float fThx_m = sm_fThx[ly * 9u + lx];
                const float fThy_0 = sm_fThy[(ly + 1u) * 8u + lx];
                const float fThy_m = sm_fThy[ly * 8u + lx];
                const float div_h_Thm = (fThx_0 - fThx_m) * inv_dx + (fThy_0 - fThy_m) * inv_dy;

                float r_next = 1.0f;
                float T_next = 300.0f;
                float thm_kp = 300.0f;
                float2 tl_next = make_float2(0.0f, 0.0f);
                float fz_old_above = 0.0f;
                float thm_w_above = 0.0f;
                float rr_above = 1.0f;
                if (k + 1u < K) {
                    const bool at_seg_top = (k + 1u == k1);
                    r_next = at_seg_top ? r_k1_bnd : sm_r[(k + 1u) * 64u + xy];
                    T_next = at_seg_top ? T_k1_bnd : sm_T[(k + 1u) * 64u + xy];
                    const float w_up = at_seg_top ? w_k1_bnd : sm_w[(k + 1u) * 64u + xy];
                    tl_next = th_lin2[(k + 1u) * M_s + tid_s];
                    thm_kp = T_next / max(r_next, 1.0e-8f);
                    const float rw_ref_k = 0.5f * (r_ref + prep_scale[(k + 1u) * n_col + col]);
                    const ::uint2 hh_up_u = hevi_w_h4[idx_s];
                    const float2 hh_up = unpack_h2(hh_up_u.x);
                    fz_old_above = (rw_ref_k * (1.0f + hh_up.x)) * w_up;
                    rr_above = u32_to_f32(hh_up_u.y);
                    const float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                    const float dz_wu = dz_w_int[k * dz_cols + col_dz];
                    const float cfl_up = fabsf(w_up) * (dt_ac / max(dz_wu, 1.0f));
                    const float beta_up = min(1.0f, max(0.0f, (cfl_up - 0.15f) * 4.0f));
                    thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
                }

                const float dz_val = dz_c[k * dz_cols + col_dz];
                const float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
                const float T_dag = T_cur + dt_ac * (-div_h_Thm - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val + tTh_v);
                sm_r[k * 64u + xy] = r_dag;
                sm_T[k * 64u + xy] = T_dag;

                const float T_blend = (1.0f - beta) * T_cur + beta * T_dag;
                const float dp_blend = tl_cur.x * (T_blend - tl_cur.y);
                const float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load_v;
                if (s == 0u) {
                    dp_blend_0 = dp_blend;
                    rtot_blend_0 = rtot_blend;
                } else {
                    const uint um = k - 1u;
                    const uint idx_ms = um * M_s + tid_s;
                    const float4 hb = hevi_w_f4[idx_ms];
                    const float dz_wm = dz_w_int[um * dz_cols + col_dz];
                    const float dt_ac_cp = (dt_ac / dz_wm) * rr_below;
                    const float dt_ac_cg = (0.5f * dt_ac * gravity) * rr_below;
                    const float rhs_m = hb.x
                                      - dt_ac_cp * (dp_blend - dp_blend_prev)
                                      - dt_ac_cg * (rtot_blend + rtot_blend_prev)
                                      - (dt_ac * sponge_w[um]) * fz_old_below;
                    sm_alpha[k * 64u + xy] = rhs_m * hb.w;
                }
                dp_blend_prev = dp_blend;
                rtot_blend_prev = rtot_blend;
                fz_old_below = fz_old_above;
                thm_w_below = thm_w_above;
                rr_below = rr_above;
                r_cur = r_next;
                T_cur = T_next;
                thm_k = thm_kp;
                tl_cur = tl_next;
            }
        }
        __syncthreads();

        sm_ptop[ltid] = dp_blend_prev;
        sm_rttop[ltid] = rtot_blend_prev;
        __syncthreads();

        if (active && lz > 0u && k0 < K) {
            const uint prev_u = (lz - 1u) * 64u + xy;
            const float dp_p = sm_ptop[prev_u];
            const float rt_p = sm_rttop[prev_u];
            const uint um0 = k0 - 1u;
            const uint idx_ms0 = um0 * M_s + tid_s;
            const float4 hf = hevi_w_f4[idx_ms0];
            const float dz_wm0 = dz_w_int[um0 * dz_cols + col_dz];
            const float dt_ac_cp0 = (dt_ac / dz_wm0) * rr_k0_below;
            const float dt_ac_cg0 = (0.5f * dt_ac * gravity) * rr_k0_below;
            const float rhs_m0 = hf.x
                               - dt_ac_cp0 * (dp_blend_0 - dp_p)
                               - dt_ac_cg0 * (rtot_blend_0 + rt_p)
                               - (dt_ac * sponge_w[um0]) * fz_old_k0_below;
            sm_alpha[k0 * 64u + xy] = rhs_m0 * hf.w;
        }

        float A_loc = 1.0f;
        float B_loc = 0.0f;
        if (active) {
            _Pragma("unroll 1")
            for (uint k = max(1u, k0); k < k1; ++k) {
                const float beta_k = hevi_w_f4[(k - 1u) * M_s + tid_s].y;
                A_loc = beta_k * A_loc;
                B_loc = fmaf(beta_k, B_loc, sm_alpha[k * 64u + xy]);
            }
        }
        sm_scan0[ltid] = A_loc;
        sm_scan1[ltid] = B_loc;
        __syncthreads();

        float d_run = 0.0f;
        for (uint p = 0u; p < lz; ++p) {
            const uint up = p * 64u + xy;
            d_run = fmaf(sm_scan0[up], d_run, sm_scan1[up]);
        }
        if (active) {
            _Pragma("unroll 1")
            for (uint k = max(1u, k0); k < k1; ++k) {
                const float beta_k = hevi_w_f4[(k - 1u) * M_s + tid_s].y;
                d_run = fmaf(beta_k, d_run, sm_alpha[k * 64u + xy]);
                sm_alpha[k * 64u + xy] = d_run;
            }
        }

        float C_loc = 1.0f;
        float D_loc = 0.0f;
        if (active && k0 < k1) {
            _Pragma("unroll 1")
            for (int ki = static_cast<int>(k1) - 1; ki >= static_cast<int>(max(1u, k0)); --ki) {
                const uint k = static_cast<uint>(ki);
                const float gamma_k = hevi_w_f4[(k - 1u) * M_s + tid_s].z;
                C_loc = gamma_k * C_loc;
                D_loc = fmaf(gamma_k, D_loc, sm_alpha[k * 64u + xy]);
            }
        }
        __syncthreads();
        sm_scan0[ltid] = C_loc;
        sm_scan1[ltid] = D_loc;
        sm_scan2[ltid] = (active && lz > 0u && k0 < K) ? thm_w_k0_below : 0.0f;
        __syncthreads();

        if (active && k0 < K) {
            if (lz == 0u) {
                sm_w[xy] = 0.0f;
                sm_w[K * 64u + xy] = 0.0f;
                if (is_last_ac) {
                    w_dst[tid] = 0.0f;
                    w_dst[K * M + tid] = 0.0f;
                }
                if (accum == 1u) {
                    fz_acc[tid] = 0.0f;
                    fz_acc[K * M + tid] = 0.0f;
                }
            }
            float dfz_above = 0.0f;
            for (int pi = 5; pi > static_cast<int>(lz); --pi) {
                const uint up = static_cast<uint>(pi) * 64u + xy;
                dfz_above = fmaf(sm_scan0[up], dfz_above, sm_scan1[up]);
            }
            float thm_w_above = (k1 < K && lz + 1u < 6u) ? sm_scan2[(lz + 1u) * 64u + xy] : 0.0f;
            _Pragma("unroll 1")
            for (int ki = static_cast<int>(k1) - 1; ki >= static_cast<int>(k0); --ki) {
                const uint k = static_cast<uint>(ki);
                const uint k64 = k * 64u + xy;
                const uint idx_l = k * M + tid;
                float dfz_below = 0.0f;
                float thm_w_below_v = 0.0f;
                if (k >= 1u) {
                    const uint um_s = (k - 1u) * M_s + tid_s;
                    const float2 hh_m = unpack_h2(hevi_w_h4[um_s].x);
                    const float gamma_k = hevi_w_f4[um_s].z;
                    const float rw_ref_m = 0.5f * (prep_scale[(k - 1u) * n_col + col] + prep_scale[k * n_col + col]);
                    const float thw_ref_m = 0.5f * (prep_scale[(K + k - 1u) * n_col + col] + prep_scale[(K + k) * n_col + col]);
                    const float rdw_m = rw_ref_m * (1.0f + hh_m.x);
                    thm_w_below_v = thw_ref_m * (1.0f + hh_m.y);
                    dfz_below = fmaf(gamma_k, dfz_above, sm_alpha[k64]);
                    const float fz_old_m = rdw_m * sm_w[k64];
                    const float w_new = (fz_old_m + dfz_below) / max(rdw_m, 1.0e-8f);
                    sm_w[k64] = w_new;
                    if (is_last_ac) {
                        w_dst[idx_l] = w_new;
                    }
                    if (accum == 1u) {
                        fz_acc[idx_l] = (fz_old_m + beta * dfz_below) * flux_scale;
                    } else if (accum == 2u) {
                        fz_acc[idx_l] += (fz_old_m + beta * dfz_below) * flux_scale;
                    }
                }
                const float dz_val = dz_c[k * dz_cols + col_dz];
                const float r_new = max(sm_r[k64] - beta * dt_ac * (dfz_above - dfz_below) / dz_val, 1.0e-8f);
                const float T_new = sm_T[k64] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_below_v * dfz_below) / dz_val;
                if (is_last_ac) {
                    rho_dst[idx_l] = r_new;
                    Thm_dst[idx_l] = T_new;
                    u_dst[idx_l] = sm_u[k64];
                    v_dst[idx_l] = sm_v[k64];
                } else {
                    sm_r[k64] = r_new;
                    sm_T[k64] = T_new;
                    if (is_perim_T) {
                        rho_dst[idx_l] = r_new;
                        Thm_dst[idx_l] = T_new;
                    }
                    if (is_right_u || is_top_v) {
                        u_dst[idx_l] = sm_u[k64];
                        v_dst[idx_l] = sm_v[k64];
                    }
                }
                dfz_above = dfz_below;
                thm_w_above = thm_w_below_v;
            }
        }
        if (!is_last_ac) {
            __syncthreads();
            _coop_grid.sync();
        }
    }
}
#endif
"""
        )

    out_chunks.append("\n} // namespace aoba_k\n")
    return "".join(out_chunks), specs


def _transform_non_kernel_chunk(chunk: str) -> str:
    """Transform inline helper functions and non-kernel code outside kernel definitions."""
    if not chunk.strip():
        return chunk
    # Convert MSL `inline <ret> <name>(` to `AOBA_DEVICE <ret> <name>(`
    chunk = re.sub(r"\binline\s+((?:void|float|float2|float4|half|int|uint|bool)\s+[A-Za-z_]\w*\s*\()", r"AOBA_DEVICE \1", chunk)
    return _transform_body_code(chunk)


def _cpp_wrapper_param(p: KernelParam) -> str:
    """Return C++ pybind11 launcher parameter type for `p`."""
    if p.kind in ("f32_const_ptr", "f32_ptr", "f16_const_ptr", "f16_ptr", "f32x2_const_ptr", "f32x2_ptr", "f32x4_const_ptr", "f32x4_ptr", "i32_const_ptr", "u32_const_ptr", "u32_ptr", "u32x2_const_ptr", "u32x2_ptr", "u8_const_ptr", "u8_ptr"):
        return f"const torch::Tensor& {p.name}"
    if p.kind in ("uint", "ulong"):
        return f"int64_t {p.name}"
    if p.kind == "float":
        return f"double {p.name}"
    if p.kind == "ulong4":
        return f"const std::array<int64_t, 4>& {p.name}"
    if p.kind == "float4":
        return f"const std::array<double, 4>& {p.name}"
    raise ValueError(f"Unknown param kind: {p.kind}")


def _cuda_call_arg(p: KernelParam) -> str:
    """Return expression passing `p` from C++ launcher into `__global__` CUDA kernel."""
    if p.kind == "f32_const_ptr":
        return f"{p.name}.data_ptr<float>()"
    if p.kind == "f32_ptr":
        return f"{p.name}.data_ptr<float>()"
    if p.kind == "f16_const_ptr":
        return f"reinterpret_cast<const aoba_k::half*>({p.name}.data_ptr<at::Half>())"
    if p.kind == "f16_ptr":
        return f"reinterpret_cast<aoba_k::half*>({p.name}.data_ptr<at::Half>())"
    if p.kind == "f32x2_const_ptr":
        return f"reinterpret_cast<const float2*>({p.name}.data_ptr<float>())"
    if p.kind == "f32x2_ptr":
        return f"reinterpret_cast<float2*>({p.name}.data_ptr<float>())"
    if p.kind == "f32x4_const_ptr":
        return f"reinterpret_cast<const float4*>({p.name}.data_ptr<float>())"
    if p.kind == "f32x4_ptr":
        return f"reinterpret_cast<float4*>({p.name}.data_ptr<float>())"
    if p.kind == "i32_const_ptr":
        return f"{p.name}.data_ptr<int32_t>()"
    if p.kind == "u32_const_ptr":
        return f"reinterpret_cast<const aoba_k::uint*>({p.name}.data_ptr())"
    if p.kind == "u32_ptr":
        return f"reinterpret_cast<aoba_k::uint*>({p.name}.data_ptr())"
    if p.kind == "u32x2_const_ptr":
        return f"reinterpret_cast<const uint2*>({p.name}.data_ptr())"
    if p.kind == "u32x2_ptr":
        return f"reinterpret_cast<uint2*>({p.name}.data_ptr())"
    if p.kind == "u8_const_ptr":
        return f"{p.name}.data_ptr<uint8_t>()"
    if p.kind == "u8_ptr":
        return f"{p.name}.data_ptr<uint8_t>()"
    if p.kind == "uint":
        return f"static_cast<aoba_k::uint>({p.name})"
    if p.kind == "ulong":
        return f"static_cast<aoba_k::ulong>({p.name})"
    if p.kind == "float":
        return f"static_cast<float>({p.name})"
    if p.kind == "ulong4":
        return (
            f"aoba_k::aoba_ulong4{{static_cast<unsigned long long>({p.name}[0]), "
            f"static_cast<unsigned long long>({p.name}[1]), "
            f"static_cast<unsigned long long>({p.name}[2]), "
            f"static_cast<unsigned long long>({p.name}[3])}}"
        )
    if p.kind == "float4":
        return (
            f"make_float4(static_cast<float>({p.name}[0]), static_cast<float>({p.name}[1]), "
            f"static_cast<float>({p.name}[2]), static_cast<float>({p.name}[3]))"
        )
    raise ValueError(f"Unknown param kind: {p.kind}")


def build_cuda_extension_sources(msl_src: str) -> tuple[str, str, list[KernelSpec]]:
    """Generate `(cpp_sources, cuda_sources, specs)` ready for `load_inline`."""
    cuda_kernels_src, specs = transpile_metal_to_cuda(msl_src)

    cuda_launchers: list[str] = [
        "#include <array>\n",
        "#include <atomic>\n",
        "#include <cstdlib>\n",
        "#include <ATen/cuda/CUDAContext.h>\n",
        "#include <c10/cuda/CUDAGuard.h>\n",
        "#include <c10/cuda/CUDAException.h>\n",
        cuda_kernels_src,
        "\n// --- PyTorch CUDA Kernel Launchers ---\n",
    ]
    cpp_decls: list[str] = [
        "#include <array>\n",
        "#include <pybind11/stl.h>\n\n",
    ]
    pybind_defs: list[str] = []

    for spec in specs:
        sig_params = [_cpp_wrapper_param(p) for p in spec.params] + [
            "int64_t total_threads",
            "int64_t group_size",
        ]
        sig_str = ", ".join(sig_params)
        cpp_decls.append(f"void launch_{spec.name}({sig_str});\n")
        pybind_defs.append(f'    m.def("{spec.name}", &launch_{spec.name});\n')

        first_tensor = next(
            p.name for p in spec.params
            if p.kind in ("f32_const_ptr", "f32_ptr", "f16_const_ptr", "f16_ptr", "f32x2_const_ptr", "f32x2_ptr", "f32x4_const_ptr", "f32x4_ptr", "i32_const_ptr", "u32_const_ptr", "u32_ptr", "u32x2_const_ptr", "u32x2_ptr", "u8_const_ptr", "u8_ptr")
        )
        checks: list[str] = []
        for p in spec.params:
            if p.kind in ("f32_const_ptr", "f32_ptr", "f32x2_const_ptr", "f32x2_ptr", "f32x4_const_ptr", "f32x4_ptr"):
                checks.append(
                    f'    TORCH_CHECK({p.name}.is_cuda() && {p.name}.is_contiguous() '
                    f'&& {p.name}.scalar_type() == torch::kFloat32, '
                    f'"{spec.name}: {p.name} must be contiguous CUDA float32");'
                )
            elif p.kind in ("f16_const_ptr", "f16_ptr"):
                checks.append(
                    f'    TORCH_CHECK({p.name}.is_cuda() && {p.name}.is_contiguous() '
                    f'&& {p.name}.scalar_type() == torch::kFloat16, '
                    f'"{spec.name}: {p.name} must be contiguous CUDA float16");'
                )
            elif p.kind == "i32_const_ptr":
                checks.append(
                    f'    TORCH_CHECK({p.name}.is_cuda() && {p.name}.is_contiguous() '
                    f'&& {p.name}.scalar_type() == torch::kInt32, '
                    f'"{spec.name}: {p.name} must be contiguous CUDA int32");'
                )
            elif p.kind in ("u32_const_ptr", "u32_ptr", "u32x2_const_ptr", "u32x2_ptr"):
                checks.append(
                    f'    TORCH_CHECK({p.name}.is_cuda() && {p.name}.is_contiguous() '
                    f'&& ({p.name}.element_size() == 4 || {p.name}.scalar_type() == torch::kFloat16), '
                    f'"{spec.name}: {p.name} must be contiguous 32-bit/16-bit packed CUDA tensor");'
                )
            elif p.kind in ("u8_const_ptr", "u8_ptr"):
                checks.append(
                    f'    TORCH_CHECK({p.name}.is_cuda() && {p.name}.is_contiguous() '
                    f'&& {p.name}.scalar_type() == torch::kUInt8, '
                    f'"{spec.name}: {p.name} must be contiguous CUDA uint8");'
                )

        default_block = 128 if spec.name in _HEAVY_COL_KERNELS else 256
        call_args = ",\n        ".join(_cuda_call_arg(p) for p in spec.params)
        dyn_spec = _DYN_COL_SMEM_KERNELS.get(spec.name)
        if dyn_spec is not None:
            n_arr, nz_expr, max_nz = dyn_spec
            launch_body = f"""
    static int _s_optin_{spec.name}[32] = {{}};
    static int _s_cfg_{spec.name}[32] = {{}};
    const int _dev_id = static_cast<int>(device_guard.current_device().index());
    int _optin = (_dev_id >= 0 && _dev_id < 32) ? _s_optin_{spec.name}[_dev_id] : 0;
    if (_optin <= 0) {{
        cudaDeviceGetAttribute(&_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, _dev_id);
        if (_optin <= 0) _optin = 49152;
        if (_dev_id >= 0 && _dev_id < 32) _s_optin_{spec.name}[_dev_id] = _optin;
    }}
    const int64_t _nz_s = std::min<int64_t>(std::max<int64_t>({nz_expr}, 1), {max_nz});
    const int64_t _per_t = {n_arr}LL * _nz_s * 4LL;
    const int64_t _blk = (_optin >= 32LL * _per_t) ? 32LL : ((_optin >= 16LL * _per_t) ? 16LL : 8LL);
    const size_t _smem_b = static_cast<size_t>(_blk * _per_t);
    if (_smem_b > 16384ULL && _dev_id >= 0 && _dev_id < 32 && _s_cfg_{spec.name}[_dev_id] < static_cast<int>(_smem_b)) {{
        if (_smem_b > 49152ULL) {{
            cudaFuncSetAttribute(aoba_k::{spec.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(_smem_b));
        }}
        cudaFuncSetAttribute(aoba_k::{spec.name}, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        _s_cfg_{spec.name}[_dev_id] = static_cast<int>(_smem_b);
    }}
    const int64_t _eff_grid = (total_threads + _blk - 1) / _blk;
    aoba_k::{spec.name}<<<static_cast<unsigned int>(_eff_grid), static_cast<unsigned int>(_blk), _smem_b, stream>>>(
        {call_args}
    );"""
        else:
            carveout_code = ""
            if spec.uses_shared and (spec.shared_bytes > 24576 or spec.name in ("ngwd_full_col", "crm_fast_uv_hevi_tile8x4x16")):
                carveout_val = "50" if spec.name == "crm_fast_uv_hevi_tile8x4x16" else "cudaSharedmemCarveoutMaxShared"
                carveout_code = (
                    f"\n    static std::atomic<bool> _smem_cfg_{spec.name}[32]{{}};"
                    f"\n    const int _dev_id = static_cast<int>(device_guard.current_device().index());"
                    f"\n    if (_dev_id >= 0 && _dev_id < 32 && !_smem_cfg_{spec.name}[_dev_id].load(std::memory_order_acquire)) {{"
                    f"\n        cudaFuncSetAttribute(aoba_k::{spec.name}, cudaFuncAttributePreferredSharedMemoryCarveout, {carveout_val});"
                    f"\n        _smem_cfg_{spec.name}[_dev_id].store(true, std::memory_order_release);"
                    f"\n    }}"
                )
            launch_body = f"""{carveout_code}
    aoba_k::{spec.name}<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(block), 0, stream>>>(
        {call_args}
    );"""

        cuda_launchers.append(
            f"""
void launch_{spec.name}({sig_str}) {{
    if (total_threads <= 0) return;
{chr(10).join(checks)}
    const c10::cuda::CUDAGuard device_guard({first_tensor}.device());
    const int64_t block = (group_size > 0) ? group_size : {default_block};
    const int64_t grid = (total_threads + block - 1) / block;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();{launch_body}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
        )

    spec_names = {s.name for s in specs}

    if {"seaice_evp_stress_cell", "seaice_evp_vel_s1_edge", "seaice_evp_vel_s2_edge"} <= spec_names:
        _evp_sig = (
            "const torch::Tensor& ocn_c_idx, const torch::Tensor& ocn_e_idx, "
            "const torch::Tensor& u_cur, const torch::Tensor& p_str_c, "
            "const torch::Tensor& eoc_i32, const torch::Tensor& w11_c, const torch::Tensor& w22_c, const torch::Tensor& w12_c, "
            "const torch::Tensor& s1, const torch::Tensor& s2, const torch::Tensor& s12, const torch::Tensor& ss, "
            "const torch::Tensor& m_e_c, const torch::Tensor& a_e_c, const torch::Tensor& tau_c, const torch::Tensor& uo_c, "
            "const torch::Tensor& geta_c, const torch::Tensor& hi_c, const torch::Tensor& dw0_c, const torch::Tensor& dw1_c, "
            "const torch::Tensor& c0_i32, const torch::Tensor& c1_i32, const torch::Tensor& ep_idx_i32, const torch::Tensor& cor_c, "
            "const torch::Tensor& u_half, const torch::Tensor& f_ext, "
            "const std::array<int64_t, 4>& u_cell_dim, const std::array<double, 4>& f_cell_p, "
            "const std::array<int64_t, 4>& u_edge_dim, const std::array<double, 4>& f_s1_p, const std::array<double, 4>& f_s2_p, "
            "int64_t n_sub, int64_t n_ocn_c, int64_t n_ocn_e, "
            "int64_t tc_t, int64_t tc_gs, int64_t te_t, int64_t te_gs"
        )
        cpp_decls.append(f"void launch_seaice_evp_subcycle_loop({_evp_sig});\n")
        pybind_defs.append('    m.def("seaice_evp_subcycle_loop", &launch_seaice_evp_subcycle_loop);\n')
        cuda_launchers.append(
            f"""
void launch_seaice_evp_subcycle_loop({_evp_sig}) {{
    if (n_sub <= 0) return;
    for (const auto* tp : {{&u_cur, &p_str_c, &w11_c, &w22_c, &w12_c, &s1, &s2, &s12, &ss, &m_e_c, &a_e_c, &tau_c, &uo_c, &geta_c, &hi_c, &dw0_c, &dw1_c, &cor_c, &u_half, &f_ext}}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "seaice_evp_subcycle_loop: float32 tensor invalid");
    }}
    for (const auto* ip : {{&ocn_c_idx, &ocn_e_idx, &eoc_i32, &c0_i32, &c1_i32, &ep_idx_i32}}) {{
        TORCH_CHECK(ip->is_cuda() && ip->is_contiguous() && ip->scalar_type() == torch::kInt32, "seaice_evp_subcycle_loop: int32 tensor invalid");
    }}
    const c10::cuda::CUDAGuard device_guard(u_cur.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int* oc_p = ocn_c_idx.data_ptr<int32_t>();
    const int* oe_p = ocn_e_idx.data_ptr<int32_t>();
    float* ucur_p = u_cur.data_ptr<float>();
    const float* pstr_p = p_str_c.data_ptr<float>();
    const int* eoc_p = eoc_i32.data_ptr<int32_t>();
    const float* w11_p = w11_c.data_ptr<float>();
    const float* w22_p = w22_c.data_ptr<float>();
    const float* w12_p = w12_c.data_ptr<float>();
    float* s1_p = s1.data_ptr<float>();
    float* s2_p = s2.data_ptr<float>();
    float* s12_p = s12.data_ptr<float>();
    float* ss_p = ss.data_ptr<float>();
    const float* me_p = m_e_c.data_ptr<float>();
    const float* ae_p = a_e_c.data_ptr<float>();
    const float* tau_p = tau_c.data_ptr<float>();
    const float* uo_p = uo_c.data_ptr<float>();
    const float* geta_p = geta_c.data_ptr<float>();
    const float* hi_p = hi_c.data_ptr<float>();
    const float* dw0_p = dw0_c.data_ptr<float>();
    const float* dw1_p = dw1_c.data_ptr<float>();
    const int* c0_p = c0_i32.data_ptr<int32_t>();
    const int* c1_p = c1_i32.data_ptr<int32_t>();
    const int* ep_p = ep_idx_i32.data_ptr<int32_t>();
    const float* cor_p = cor_c.data_ptr<float>();
    float* uhalf_p = u_half.data_ptr<float>();
    float* fext_p = f_ext.data_ptr<float>();
    const aoba_k::aoba_ulong4 ucd{{static_cast<unsigned long long>(u_cell_dim[0]), static_cast<unsigned long long>(u_cell_dim[1]), static_cast<unsigned long long>(u_cell_dim[2]), static_cast<unsigned long long>(u_cell_dim[3])}};
    const float4 fcp = make_float4(static_cast<float>(f_cell_p[0]), static_cast<float>(f_cell_p[1]), static_cast<float>(f_cell_p[2]), static_cast<float>(f_cell_p[3]));
    const aoba_k::aoba_ulong4 ued{{static_cast<unsigned long long>(u_edge_dim[0]), static_cast<unsigned long long>(u_edge_dim[1]), static_cast<unsigned long long>(u_edge_dim[2]), static_cast<unsigned long long>(u_edge_dim[3])}};
    const float4 fs1p = make_float4(static_cast<float>(f_s1_p[0]), static_cast<float>(f_s1_p[1]), static_cast<float>(f_s1_p[2]), static_cast<float>(f_s1_p[3]));
    const float4 fs2p = make_float4(static_cast<float>(f_s2_p[0]), static_cast<float>(f_s2_p[1]), static_cast<float>(f_s2_p[2]), static_cast<float>(f_s2_p[3]));
    const unsigned int blk_c = static_cast<unsigned int>((tc_gs > 0) ? tc_gs : 256);
    const unsigned int grd_c = static_cast<unsigned int>((tc_t + blk_c - 1) / blk_c);
    const unsigned int blk_e = static_cast<unsigned int>((te_gs > 0) ? te_gs : 256);
    const unsigned int grd_e = static_cast<unsigned int>((te_t + blk_e - 1) / blk_e);
    for (int64_t s = 0; s < n_sub; ++s) {{
        if (n_ocn_c > 0 && tc_t > 0) {{
            aoba_k::seaice_evp_stress_cell<<<grd_c, blk_c, 0, stream>>>(
                oc_p, ucur_p, pstr_p, eoc_p, w11_p, w22_p, w12_p,
                s1_p, s2_p, s12_p, ss_p, ucd, fcp
            );
        }}
        if (n_ocn_e > 0 && te_t > 0) {{
            aoba_k::seaice_evp_vel_s1_edge<<<grd_e, blk_e, 0, stream>>>(
                oe_p, ucur_p, s1_p, s2_p, s12_p, me_p, ae_p, tau_p, uo_p, geta_p, hi_p,
                dw0_p, dw1_p, c0_p, c1_p, ep_p, cor_p, uhalf_p, fext_p, ued, fs1p
            );
            aoba_k::seaice_evp_vel_s2_edge<<<grd_e, blk_e, 0, stream>>>(
                oe_p, ucur_p, uhalf_p, fext_p, me_p, ae_p, uo_p, hi_p,
                ep_p, cor_p, ued, fs2p
            );
        }}
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
        )

    if {"ogcm_bt_eta_cell", "ogcm_bt_vel_edge"} <= spec_names:
        _bt_sig = (
            "const torch::Tensor& ocn_c_idx, const torch::Tensor& ocn_e_idx, "
            "const torch::Tensor& eta_a, const torch::Tensor& eta_b, const torch::Tensor& eta_fb, "
            "const torch::Tensor& u_bt_a, const torch::Tensor& u_bt_b, const torch::Tensor& flux_bt, const torch::Tensor& u_bt_acc, "
            "const torch::Tensor& eoc_i32, const torch::Tensor& dw, "
            "const torch::Tensor& f_b, const torch::Tensor& g_i, const torch::Tensor& hc_e, "
            "const torch::Tensor& c0_i32, const torch::Tensor& c1_i32, "
            "const std::array<int64_t, 4>& u_cell_dim, const std::array<double, 4>& p_eta, "
            "const std::array<int64_t, 4>& u_vel_acc, const std::array<double, 4>& p_vel, "
            "int64_t n_bt, int64_t tc_t, int64_t tc_gs, int64_t te_t, int64_t te_gs"
        )
        cpp_decls.append(f"int64_t launch_ogcm_bt_subcycle_loop({_bt_sig});\n")
        pybind_defs.append('    m.def("ogcm_bt_subcycle_loop", &launch_ogcm_bt_subcycle_loop);\n')
        cuda_launchers.append(
            f"""
int64_t launch_ogcm_bt_subcycle_loop({_bt_sig}) {{
    if (n_bt <= 0) return 0;
    for (const auto* tp : {{&eta_a, &eta_b, &eta_fb, &u_bt_a, &u_bt_b, &flux_bt, &u_bt_acc, &dw, &f_b, &g_i, &hc_e}}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "ogcm_bt_subcycle_loop: float32 tensor invalid");
    }}
    for (const auto* ip : {{&ocn_c_idx, &ocn_e_idx, &eoc_i32, &c0_i32, &c1_i32}}) {{
        TORCH_CHECK(ip->is_cuda() && ip->is_contiguous() && ip->scalar_type() == torch::kInt32, "ogcm_bt_subcycle_loop: int32 tensor invalid");
    }}
    const c10::cuda::CUDAGuard device_guard(eta_a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int* oc_p = ocn_c_idx.data_ptr<int32_t>();
    const int* oe_p = ocn_e_idx.data_ptr<int32_t>();
    float* eta_cur_p = eta_a.data_ptr<float>();
    float* eta_nxt_p = eta_b.data_ptr<float>();
    float* etafb_p = eta_fb.data_ptr<float>();
    float* u_cur_p = u_bt_a.data_ptr<float>();
    float* u_nxt_p = u_bt_b.data_ptr<float>();
    float* flux_p = flux_bt.data_ptr<float>();
    float* uacc_p = u_bt_acc.data_ptr<float>();
    const int* eoc_p = eoc_i32.data_ptr<int32_t>();
    const float* dw_p = dw.data_ptr<float>();
    const float* fb_p = f_b.data_ptr<float>();
    const float* gi_p = g_i.data_ptr<float>();
    const float* hce_p = hc_e.data_ptr<float>();
    const int* c0_p = c0_i32.data_ptr<int32_t>();
    const int* c1_p = c1_i32.data_ptr<int32_t>();
    const aoba_k::aoba_ulong4 ucd{{static_cast<unsigned long long>(u_cell_dim[0]), static_cast<unsigned long long>(u_cell_dim[1]), static_cast<unsigned long long>(u_cell_dim[2]), static_cast<unsigned long long>(u_cell_dim[3])}};
    const aoba_k::aoba_ulong4 uva{{static_cast<unsigned long long>(u_vel_acc[0]), static_cast<unsigned long long>(u_vel_acc[1]), static_cast<unsigned long long>(u_vel_acc[2]), static_cast<unsigned long long>(u_vel_acc[3])}};
    const float4 feta = make_float4(static_cast<float>(p_eta[0]), static_cast<float>(p_eta[1]), static_cast<float>(p_eta[2]), static_cast<float>(p_eta[3]));
    const float4 fvel = make_float4(static_cast<float>(p_vel[0]), static_cast<float>(p_vel[1]), static_cast<float>(p_vel[2]), static_cast<float>(p_vel[3]));
    const unsigned int blk_c = static_cast<unsigned int>((tc_gs > 0) ? tc_gs : 256);
    const unsigned int grd_c = static_cast<unsigned int>((tc_t + blk_c - 1) / blk_c);
    const unsigned int blk_e = static_cast<unsigned int>((te_gs > 0) ? te_gs : 256);
    const unsigned int grd_e = static_cast<unsigned int>((te_t + blk_e - 1) / blk_e);
    for (int64_t s = 0; s < n_bt; ++s) {{
        if (tc_t > 0) {{
            aoba_k::ogcm_bt_eta_cell<<<grd_c, blk_c, 0, stream>>>(
                oc_p, eta_cur_p, flux_p, eoc_p, dw_p, eta_nxt_p, etafb_p, ucd, feta
            );
        }}
        if (te_t > 0) {{
            aoba_k::ogcm_bt_vel_edge<<<grd_e, blk_e, 0, stream>>>(
                oe_p, u_cur_p, etafb_p, fb_p, gi_p, hce_p, c0_p, c1_p, u_nxt_p, flux_p, uacc_p, uva, fvel
            );
        }}
        float* tu = u_cur_p; u_cur_p = u_nxt_p; u_nxt_p = tu;
        float* te = eta_cur_p; eta_cur_p = eta_nxt_p; eta_nxt_p = te;
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return (n_bt & 1LL);
}}
"""
        )

    if "ocean_wave_swell_step" in spec_names:
        _sw_sig = (
            "const torch::Tensor& ocn_c_idx, const torch::Tensor& eoc_c, const torch::Tensor& nb_c, "
            "const torch::Tensor& act_c, const torch::Tensor& inv_a, const torch::Tensor& ce_c, const torch::Tensor& of_c, "
            "const torch::Tensor& e_a, const torch::Tensor& p_a, const torch::Tensor& e_b, const torch::Tensor& p_b, "
            "const std::array<int64_t, 4>& u_dim, int64_t n_sub, int64_t t256, int64_t gs256"
        )
        cpp_decls.append(f"int64_t launch_ocean_wave_swell_loop({_sw_sig});\n")
        pybind_defs.append('    m.def("ocean_wave_swell_loop", &launch_ocean_wave_swell_loop);\n')
        cuda_launchers.append(
            f"""
int64_t launch_ocean_wave_swell_loop({_sw_sig}) {{
    if (n_sub <= 0 || t256 <= 0) return 0;
    for (const auto* tp : {{&act_c, &inv_a, &ce_c, &of_c, &e_a, &p_a, &e_b, &p_b}}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "ocean_wave_swell_loop: float32 tensor invalid");
    }}
    for (const auto* ip : {{&ocn_c_idx, &eoc_c, &nb_c}}) {{
        TORCH_CHECK(ip->is_cuda() && ip->is_contiguous() && ip->scalar_type() == torch::kInt32, "ocean_wave_swell_loop: int32 tensor invalid");
    }}
    const c10::cuda::CUDAGuard device_guard(e_a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int* oc_p = ocn_c_idx.data_ptr<int32_t>();
    const int* eoc_p = eoc_c.data_ptr<int32_t>();
    const int* nb_p = nb_c.data_ptr<int32_t>();
    const float* act_p = act_c.data_ptr<float>();
    const float* inva_p = inv_a.data_ptr<float>();
    const float* ce_p = ce_c.data_ptr<float>();
    const float* of_p = of_c.data_ptr<float>();
    float* e_cur_p = e_a.data_ptr<float>();
    float* p_cur_p = p_a.data_ptr<float>();
    float* e_nxt_p = e_b.data_ptr<float>();
    float* p_nxt_p = p_b.data_ptr<float>();
    const aoba_k::aoba_ulong4 udim{{static_cast<unsigned long long>(u_dim[0]), static_cast<unsigned long long>(u_dim[1]), static_cast<unsigned long long>(u_dim[2]), static_cast<unsigned long long>(u_dim[3])}};
    const unsigned int blk = static_cast<unsigned int>((gs256 > 0) ? gs256 : 256);
    const unsigned int grd = static_cast<unsigned int>((t256 + blk - 1) / blk);
    for (int64_t s = 0; s < n_sub; ++s) {{
        aoba_k::ocean_wave_swell_step<<<grd, blk, 0, stream>>>(
            oc_p, eoc_p, nb_p, act_p, inva_p, ce_p, of_p, e_cur_p, p_cur_p, e_nxt_p, p_nxt_p, udim
        );
        float* te = e_cur_p; e_cur_p = e_nxt_p; e_nxt_p = te;
        float* tp = p_cur_p; p_cur_p = p_nxt_p; p_nxt_p = tp;
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return (n_sub & 1LL);
}}
"""
        )

    if {"scvt_fast_edge", "scvt_fast_edge_k4", "scvt_fast_edge_k8", "scvt_pack_fast_edge_fp16", "scvt_pack_fast_edge_fp16_red", "scvt_pack_fast_edge_fp16_pack", "scvt_fast_edge_k8_fp16", "scvt_fast_cell_hevi", "scvt_fast_cell_hevi_l2", "scvt_fast_cell_hevi_128", "scvt_fast_cell_hevi_128_l2", "scvt_fast_cell_hevi_tz8", "scvt_fast_cell_hevi_tz12", "scvt_fast_cell_hevi_tz16"} <= spec_names:
        _scvt_sig = (
            "const torch::Tensor& c0_i32, const torch::Tensor& c1_i32, const torch::Tensor& eoc_i32, "
            "const torch::Tensor& div_w, const torch::Tensor& uz_w, const torch::Tensor& zw_c, "
            "const torch::Tensor& z0_c, const torch::Tensor& spc_c, const torch::Tensor& spw_c, "
            "const torch::Tensor& edge_c4, const torch::Tensor& cell_c4, const torch::Tensor& hevi_a4, const torch::Tensor& hevi_b4, "
            "const torch::Tensor& tu_c, const torch::Tensor& tth_c, const torch::Tensor& tw_c, const torch::Tensor& k_slope_top, "
            "const torch::Tensor& m0, const torch::Tensor& Thm0, const torch::Tensor& u0, const torch::Tensor& w0, const torch::Tensor& udotz0, "
            "const torch::Tensor& m_a, const torch::Tensor& Thm_a, const torch::Tensor& u_a, const torch::Tensor& w_a, const torch::Tensor& udz_a, "
            "const torch::Tensor& m_b, const torch::Tensor& Thm_b, const torch::Tensor& u_b, const torch::Tensor& w_b, const torch::Tensor& udz_b, "
            "const torch::Tensor& uh_fTh, const torch::Tensor& uh_acc, const torch::Tensor& om_acc, const torch::Tensor& p_cell, "
            "const torch::Tensor& edge_h4_buf, const torch::Tensor& au0_h_buf, const torch::Tensor& dp_h_buf, const torch::Tensor& edge_sc_buf, "
            "const std::array<int64_t, 4>& u_p_edge, const std::array<double, 4>& f_p, "
            "int64_t n_ac, int64_t accum_u, int64_t hevi_variant, "
            "int64_t t_fe, int64_t gs_fe, int64_t t_fh, int64_t gs_fh"
        )
        cpp_decls.append(f"int64_t launch_scvt_fast_acoustic_loop({_scvt_sig});\n")
        pybind_defs.append('    m.def("scvt_fast_acoustic_loop", &launch_scvt_fast_acoustic_loop);\n')
        cuda_launchers.append(
            f"""
int64_t launch_scvt_fast_acoustic_loop({_scvt_sig}) {{
    if (n_ac <= 0) return -1;
    for (const auto* tp : {{&div_w, &uz_w, &zw_c, &z0_c, &spc_c, &spw_c, &edge_c4, &cell_c4, &hevi_a4, &hevi_b4, &tu_c, &tth_c, &tw_c, &k_slope_top, &m0, &Thm0, &u0, &w0, &udotz0, &m_a, &Thm_a, &u_a, &w_a, &udz_a, &m_b, &Thm_b, &u_b, &w_b, &udz_b, &uh_fTh, &uh_acc, &om_acc, &p_cell, &edge_h4_buf, &au0_h_buf, &dp_h_buf, &edge_sc_buf}}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "scvt_fast_acoustic_loop: float32 tensor invalid");
    }}
    for (const auto* ip : {{&c0_i32, &c1_i32, &eoc_i32}}) {{
        TORCH_CHECK(ip->is_cuda() && ip->is_contiguous() && ip->scalar_type() == torch::kInt32, "scvt_fast_acoustic_loop: int32 tensor invalid");
    }}
    const c10::cuda::CUDAGuard device_guard(m0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int* c0_p = c0_i32.data_ptr<int32_t>();
    const int* c1_p = c1_i32.data_ptr<int32_t>();
    const int* eoc_p = eoc_i32.data_ptr<int32_t>();
    const float* divw_p = div_w.data_ptr<float>();
    const float* uzw_p = uz_w.data_ptr<float>();
    const float* zwc_p = zw_c.data_ptr<float>();
    const float* z0c_p = z0_c.data_ptr<float>();
    const float* spcc_p = spc_c.data_ptr<float>();
    const float* spwc_p = spw_c.data_ptr<float>();
    const float4* ec4_p = reinterpret_cast<const float4*>(edge_c4.data_ptr<float>());
    const float4* cc4_p = reinterpret_cast<const float4*>(cell_c4.data_ptr<float>());
    const float4* ha4_p = reinterpret_cast<const float4*>(hevi_a4.data_ptr<float>());
    const float4* hb4_p = reinterpret_cast<const float4*>(hevi_b4.data_ptr<float>());
    const float* tuc_p = tu_c.data_ptr<float>();
    const float* tthc_p = tth_c.data_ptr<float>();
    const float* twc_p = tw_c.data_ptr<float>();
    const float* kst_p = k_slope_top.data_ptr<float>();
    float2* uhf_p = reinterpret_cast<float2*>(uh_fTh.data_ptr<float>());
    float* uha_p = uh_acc.data_ptr<float>();
    float* oma_p = om_acc.data_ptr<float>();
    float* pc_p = p_cell.data_ptr<float>();
    float* eh4_p = edge_h4_buf.data_ptr<float>();
    float* au0_p = au0_h_buf.data_ptr<float>();
    float* dph_p = dp_h_buf.data_ptr<float>();
    float* esc_p = edge_sc_buf.data_ptr<float>();
    const float* mc_p = m0.data_ptr<float>();
    const float* Tc_p = Thm0.data_ptr<float>();
    const float* uc_p = u0.data_ptr<float>();
    const float* wc_p = w0.data_ptr<float>();
    const float* uzc_p = udotz0.data_ptr<float>();
    float* m_bank[2] = {{m_a.data_ptr<float>(), m_b.data_ptr<float>()}};
    float* T_bank[2] = {{Thm_a.data_ptr<float>(), Thm_b.data_ptr<float>()}};
    float* u_bank[2] = {{u_a.data_ptr<float>(), u_b.data_ptr<float>()}};
    float* w_bank[2] = {{w_a.data_ptr<float>(), w_b.data_ptr<float>()}};
    float* uz_bank[2] = {{udz_a.data_ptr<float>(), udz_b.data_ptr<float>()}};
    const aoba_k::aoba_ulong4 uedge{{static_cast<unsigned long long>(u_p_edge[0]), static_cast<unsigned long long>(u_p_edge[1]), static_cast<unsigned long long>(u_p_edge[2]), static_cast<unsigned long long>(u_p_edge[3])}};
    const float4 fp4 = make_float4(static_cast<float>(f_p[0]), static_cast<float>(f_p[1]), static_cast<float>(f_p[2]), static_cast<float>(f_p[3]));
    const unsigned int blk_fe = static_cast<unsigned int>((gs_fe > 0) ? gs_fe : 128);
    const unsigned int grd_fe = static_cast<unsigned int>((t_fe + blk_fe - 1) / blk_fe);
    unsigned int blk_fh = static_cast<unsigned int>((gs_fh > 0) ? gs_fh : 128);
    unsigned int grd_fh = static_cast<unsigned int>((t_fh + blk_fh - 1) / blk_fh);
    const int64_t use_edge_k4 = (hevi_variant >> 8) & 1;
    const bool tz_auto = ((hevi_variant >> 9) & 1) != 0;
    const int64_t use_edge_k8 = (hevi_variant >> 10) & 1;
    const bool use_fp16_fast = ((hevi_variant >> 11) & 1) != 0;
    int64_t hv_base = hevi_variant & 0xff;
    static int cached_bps_dev = -1;
    static int cached_tz16_bps = 1;
    static int cached_tz12_bps = 1;
    {{
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        if (cached_bps_dev != cur_dev) {{
            cudaFuncSetAttribute(aoba_k::scvt_fast_cell_hevi_tz16, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(aoba_k::scvt_fast_cell_hevi_tz12, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(aoba_k::scvt_fast_cell_hevi_tz8, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cached_tz16_bps, aoba_k::scvt_fast_cell_hevi_tz16, 512, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cached_tz12_bps, aoba_k::scvt_fast_cell_hevi_tz12, 384, 0);
            cached_bps_dev = cur_dev;
        }}
    }}
    if (hv_base == 5 && tz_auto && uedge.x <= 64ull) {{
        if (cached_tz12_bps >= 2 && cached_tz16_bps < 2) {{
            hv_base = 6;
            blk_fh = 384u;
            grd_fh = static_cast<unsigned int>((uedge.y + 31ull) / 32ull);
        }}
    }}
    if (use_fp16_fast) {{
        const aoba_k::aoba_ulong4 up_pk{{uedge.x, uedge.y, uedge.z, 0ULL}};
        if (edge_sc_buf.numel() >= static_cast<int64_t>(uedge.x * 48ull)) {{
            aoba_k::scvt_pack_fast_edge_fp16_red<<<static_cast<unsigned int>(uedge.x * 8ull), 256u, 0, stream>>>(
                c0_p, c1_p, ec4_p, cc4_p, tuc_p, esc_p, up_pk
            );
            aoba_k::scvt_pack_fast_edge_fp16_pack<<<static_cast<unsigned int>(uedge.x * 16ull), 256u, 0, stream>>>(
                c0_p, c1_p, ec4_p, cc4_p, tuc_p, pc_p, eh4_p, au0_p, dph_p, esc_p, up_pk
            );
        }} else {{
            aoba_k::scvt_pack_fast_edge_fp16<<<static_cast<unsigned int>(uedge.x), 256u, 0, stream>>>(
                c0_p, c1_p, ec4_p, cc4_p, tuc_p, pc_p, eh4_p, au0_p, dph_p, esc_p, up_pk
            );
        }}
    }}
    int64_t cur_idx = -1;
    int64_t nxt_idx = 0;
    for (int64_t ac_i = 0; ac_i < n_ac; ++ac_i) {{
        float* mn_p = m_bank[nxt_idx];
        float* Tn_p = T_bank[nxt_idx];
        float* un_p = u_bank[nxt_idx];
        float* wn_p = w_bank[nxt_idx];
        float* uzn_p = uz_bank[nxt_idx];
        const unsigned long long wp_bit = (ac_i + 1 < n_ac) ? 1ULL : 0ULL;
        const unsigned long long wp_flags = (use_fp16_fast ? (wp_bit << 2) : 0ULL) | (wp_bit << 1) | static_cast<unsigned long long>(accum_u);
        const aoba_k::aoba_ulong4 ucell{{uedge.x, uedge.y, uedge.z, wp_flags}};
        float* active_pc = use_fp16_fast ? dph_p : pc_p;
        if (t_fe > 0) {{
            if (use_fp16_fast) {{
                aoba_k::scvt_fast_edge_k8_fp16<<<grd_fe, blk_fe, 0, stream>>>(
                    c0_p, c1_p, eh4_p, au0_p, spcc_p, dph_p, uc_p, un_p, uhf_p, uha_p, esc_p, uedge, fp4
                );
            }} else if (use_edge_k8) {{
                aoba_k::scvt_fast_edge_k8<<<grd_fe, blk_fe, 0, stream>>>(
                    c0_p, c1_p, ec4_p, tuc_p, spcc_p, pc_p, uc_p, un_p, uhf_p, uha_p, uedge, fp4
                );
            }} else if (use_edge_k4) {{
                aoba_k::scvt_fast_edge_k4<<<grd_fe, blk_fe, 0, stream>>>(
                    c0_p, c1_p, ec4_p, tuc_p, spcc_p, pc_p, uc_p, un_p, uhf_p, uha_p, uedge, fp4
                );
            }} else {{
                aoba_k::scvt_fast_edge<<<grd_fe, blk_fe, 0, stream>>>(
                    c0_p, c1_p, ec4_p, tuc_p, spcc_p, pc_p, uc_p, un_p, uhf_p, uha_p, uedge, fp4
                );
            }}
        }}
        if (t_fh > 0) {{
            if (hv_base == 6) {{
                aoba_k::scvt_fast_cell_hevi_tz12<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }} else if (hv_base == 5) {{
                aoba_k::scvt_fast_cell_hevi_tz16<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }} else if (hv_base == 4) {{
                aoba_k::scvt_fast_cell_hevi_tz8<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }} else if (hv_base == 3) {{
                aoba_k::scvt_fast_cell_hevi_128_l2<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }} else if (hv_base == 2) {{
                aoba_k::scvt_fast_cell_hevi_128<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }} else if (hv_base == 1) {{
                aoba_k::scvt_fast_cell_hevi_l2<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }} else {{
                aoba_k::scvt_fast_cell_hevi<<<grd_fh, blk_fh, 0, stream>>>(
                    eoc_p, divw_p, uzw_p, zwc_p, un_p, uhf_p, mc_p, Tc_p, wc_p, uzc_p,
                    cc4_p, tthc_p, ha4_p, hb4_p, spwc_p, kst_p, mn_p, Tn_p, wn_p, uzn_p, oma_p, active_pc, ucell, fp4, z0c_p, twc_p
                );
            }}
        }}
        mc_p = mn_p; Tc_p = Tn_p; uc_p = un_p; wc_p = wn_p; uzc_p = uzn_p;
        int64_t next_free = (cur_idx == 0) ? 0 : 1;
        cur_idx = nxt_idx;
        nxt_idx = next_free;
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return cur_idx;
}}
"""
        )

    if {"crm_stage_thermo_pack", "crm_uv_col_mean_tg", "crm_stage_uv_pack", "crm_stage_w_hevi_pack", "crm_stage_hevi_factor_pack", "crm_stage_hevi_factor_pack_tz8", "crm_stage_thermo_chunk", "crm_uv_col_mean_chunk", "crm_stage_uv_tile16x8", "crm_stage_w_hevi_tile16x8", "crm_fast_uv_hevi_tile8x8", "crm_fast_uv_hevi_tile8x4x8", "crm_fast_uv_hevi_tile8x4x8_64", "crm_fast_uv_hevi_tile8x4x12", "crm_fast_uv_hevi_tile8x4x16", "crm_reconstruct_rho_from_flux"} <= spec_names:
        _crm_sm_sig = (
            "const torch::Tensor& rho0_c, const torch::Tensor& Thm0_c, const torch::Tensor& u0_c, const torch::Tensor& v0_c, const torch::Tensor& w0_c, "
            "const torch::Tensor& rho_a, const torch::Tensor& Thm_a, const torch::Tensor& u_a, const torch::Tensor& v_a, const torch::Tensor& w_a, "
            "const torch::Tensor& rho_b, const torch::Tensor& Thm_b, const torch::Tensor& u_b, const torch::Tensor& v_b, const torch::Tensor& w_b, "
            "const torch::Tensor& rho_c, const torch::Tensor& Thm_c, const torch::Tensor& u_c, const torch::Tensor& v_c, const torch::Tensor& w_c, "
            "const torch::Tensor& ql_c, const torch::Tensor& du_s, const torch::Tensor& dv_s, const torch::Tensor& dw_s, const torch::Tensor& tTh_c, "
            "const torch::Tensor& dzc_c, const torch::Tensor& dzw_c, const torch::Tensor& spc_c, const torch::Tensor& spw_c, const torch::Tensor& fcor_c, "
            "const torch::Tensor& thm_s, const torch::Tensor& a_p_s, const torch::Tensor& rho_tot_s, const torch::Tensor& th_lin2, "
            "const torch::Tensor& prep_scale, const torch::Tensor& u_mean, const torch::Tensor& v_mean, "
            "const torch::Tensor& uv_tot2, const torch::Tensor& c_anom_h4, const torch::Tensor& th_slow_h4, "
            "const torch::Tensor& hevi_w_f4, const torch::Tensor& hevi_w_h4, "
            "const torch::Tensor& fx_acc, const torch::Tensor& fy_acc, const torch::Tensor& fz_acc, "
            "const std::array<int64_t, 4>& u_dim, const std::array<int64_t, 4>& u_suv_flg, "
            "const std::array<double, 4>& f_p0, const std::array<double, 4>& f_p1, "
            "const std::array<int64_t, 4>& stage_cfg, int64_t init_slot, "
            "int64_t t_th, int64_t gs_th, int64_t t_uv, int64_t gs_uv, "
            "int64_t t_wh, int64_t gs_wh, int64_t t_hf, int64_t gs_hf, "
            "int64_t t_tile, int64_t gs_tile"
        )
        cpp_decls.append(f"int64_t launch_crm_rk3_hevi_sm_loop({_crm_sm_sig});\n")
        pybind_defs.append('    m.def("crm_rk3_hevi_sm_loop", &launch_crm_rk3_hevi_sm_loop);\n')
        cuda_launchers.append(
            f"""
int64_t launch_crm_rk3_hevi_sm_loop({_crm_sm_sig}) {{
    for (const auto* tp : {{
        &rho0_c, &Thm0_c, &u0_c, &v0_c, &w0_c,
        &rho_a, &Thm_a, &u_a, &v_a, &w_a,
        &rho_b, &Thm_b, &u_b, &v_b, &w_b,
        &rho_c, &Thm_c, &u_c, &v_c, &w_c,
        &ql_c, &du_s, &dv_s, &dw_s, &tTh_c,
        &dzc_c, &dzw_c, &spc_c, &spw_c, &fcor_c,
        &thm_s, &a_p_s, &rho_tot_s, &th_lin2, &prep_scale, &u_mean, &v_mean,
        &uv_tot2, &hevi_w_f4,
        &fx_acc, &fy_acc, &fz_acc
    }}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "crm_rk3_hevi_sm_loop: float32 tensor invalid");
    }}
    for (const auto* tp : {{&c_anom_h4, &th_slow_h4, &hevi_w_h4}}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->element_size() == 4, "crm_rk3_hevi_sm_loop: packed 32-bit tensor invalid");
    }}
    const c10::cuda::CUDAGuard device_guard(rho0_c.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    float* rho_s_arr[4] = {{rho_a.data_ptr<float>(), rho_b.data_ptr<float>(), rho_c.data_ptr<float>(), rho0_c.data_ptr<float>()}};
    float* Thm_s_arr[4] = {{Thm_a.data_ptr<float>(), Thm_b.data_ptr<float>(), Thm_c.data_ptr<float>(), Thm0_c.data_ptr<float>()}};
    float* u_s_arr[4]   = {{u_a.data_ptr<float>(),   u_b.data_ptr<float>(),   u_c.data_ptr<float>(),   u0_c.data_ptr<float>()}};
    float* v_s_arr[4]   = {{v_a.data_ptr<float>(),   v_b.data_ptr<float>(),   v_c.data_ptr<float>(),   v0_c.data_ptr<float>()}};
    float* w_s_arr[4]   = {{w_a.data_ptr<float>(),   w_b.data_ptr<float>(),   w_c.data_ptr<float>(),   w0_c.data_ptr<float>()}};

    const float* ql_p   = ql_c.data_ptr<float>();
    const float* dus_p  = du_s.data_ptr<float>();
    const float* dvs_p  = dv_s.data_ptr<float>();
    const float* dws_p  = dw_s.data_ptr<float>();
    const float* tTh_p  = tTh_c.data_ptr<float>();
    const float* dzc_p  = dzc_c.data_ptr<float>();
    const float* dzw_p  = dzw_c.data_ptr<float>();
    const float* spc_p  = spc_c.data_ptr<float>();
    const float* spw_p  = spw_c.data_ptr<float>();
    const float* fcor_p = fcor_c.data_ptr<float>();

    float* thms_p = thm_s.data_ptr<float>();
    float* aps_p  = a_p_s.data_ptr<float>();
    float* rts_p  = rho_tot_s.data_ptr<float>();
    float2* thl_p = reinterpret_cast<float2*>(th_lin2.data_ptr<float>());
    float* psc_p  = prep_scale.data_ptr<float>();
    float* um_p   = u_mean.data_ptr<float>();
    float* vm_p   = v_mean.data_ptr<float>();
    float2* uv2_p = reinterpret_cast<float2*>(uv_tot2.data_ptr<float>());
    ::uint2* cah_p = reinterpret_cast<::uint2*>(c_anom_h4.data_ptr());
    ::uint2* tsh_p = reinterpret_cast<::uint2*>(th_slow_h4.data_ptr());
    float4* hwf_p = reinterpret_cast<float4*>(hevi_w_f4.data_ptr<float>());
    ::uint2* hwh_p = reinterpret_cast<::uint2*>(hevi_w_h4.data_ptr());
    float* fxa_p  = fx_acc.data_ptr<float>();
    float* fya_p  = fy_acc.data_ptr<float>();
    float* fza_p  = fz_acc.data_ptr<float>();

    const int64_t nz = u_dim[0];
    const int64_t n_col = u_dim[1];
    const int64_t ny = u_dim[2];
    const int64_t nx = u_dim[3];
    const int64_t stride_c = ny * nx;
    const int64_t M = n_col * stride_c;
    const int64_t total_pts = nz * M;
    const int64_t n_int = nz - 1;
    const int64_t dz_cols = u_suv_flg[0];
    const int64_t k_sp0 = u_suv_flg[2];

    const aoba_k::aoba_ulong4 udim4{{static_cast<unsigned long long>(nz), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(ny), static_cast<unsigned long long>(nx)}};
    const aoba_k::aoba_ulong4 usuv4{{static_cast<unsigned long long>(dz_cols), static_cast<unsigned long long>(u_suv_flg[1]), static_cast<unsigned long long>(k_sp0), static_cast<unsigned long long>(u_suv_flg[3])}};
    const float p_ref = static_cast<float>(f_p0[0]);
    const float r_d = static_cast<float>(f_p0[1]);
    const float gamma_d = static_cast<float>(f_p0[2]);
    const float dx = static_cast<float>(f_p0[3]);
    const float dy = static_cast<float>(f_p1[0]);
    const double dt_dyn = f_p1[1];
    const float beta_hevi = static_cast<float>(f_p1[2]);
    const float gravity = static_cast<float>(f_p1[3]);
    const float inv_dx = 1.0f / dx;
    const float inv_dy = 1.0f / dy;
    const float4 fth4 = make_float4(p_ref, r_d, gamma_d, 0.0f);

    const double rk_taus[3] = {{dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn}};
    const int64_t n_grp = (stage_cfg[3] > 0) ? stage_cfg[3] : 1;
    const double inv_ngrp = 1.0 / static_cast<double>(n_grp);

    const unsigned int blk_th = static_cast<unsigned int>((gs_th > 0) ? gs_th : 256);
    const unsigned int grd_th = static_cast<unsigned int>((t_th + blk_th - 1) / blk_th);
    const unsigned int blk_uv = static_cast<unsigned int>((gs_uv > 0) ? gs_uv : 256);
    const unsigned int grd_uv = static_cast<unsigned int>((t_uv + blk_uv - 1) / blk_uv);
    const unsigned int blk_wh = static_cast<unsigned int>((gs_wh > 0) ? gs_wh : 256);
    const unsigned int grd_wh = static_cast<unsigned int>((t_wh + blk_wh - 1) / blk_wh);
    const unsigned int blk_hf = (M <= 6400) ? 32u : static_cast<unsigned int>((gs_hf > 0) ? gs_hf : 256);
    const unsigned int grd_hf = (M <= 6400) ? static_cast<unsigned int>((M + 31) / 32) : static_cast<unsigned int>((t_hf + blk_hf - 1) / blk_hf);
    const unsigned int blk_tl = static_cast<unsigned int>((gs_tile > 0) ? gs_tile : 64);
    const unsigned int grd_tl = static_cast<unsigned int>((t_tile + blk_tl - 1) / blk_tl);

    const bool enable_fp16_fast = ((init_slot & 0x100) != 0);
    const float ws3_v = ((init_slot & 0x200) != 0) ? 1.0f : 0.0f;  // third-order vertical advection of u, v
    const int64_t init_raw = init_slot & 0xFF;
    const int64_t safe_init = (init_raw >= 0 && init_raw <= 3) ? init_raw : 3;
    int64_t out_slot = safe_init;

    if (ny >= 2 && nx >= 2 && nz >= 2 && nz <= 64) {{
        constexpr size_t kCoop886Smem = 20656ULL * sizeof(float);
        static int s_l2_bytes[32] = {{}};
        static int s_sm_cnt[32] = {{}};
        static int s_coop_ok[32] = {{}};
        static int s_coop_bps48[32] = {{}};
        static int s_coop_bps64[32] = {{}};
        static int s_coop_bps887[32] = {{}};
        static int s_h16_bps[32] = {{}};
        static int s_h12_bps[32] = {{}};
        static int s_h8_bps[32] = {{}};
        static int s_h888_bps[32] = {{}};
        static int s_h886_bps[32] = {{}};
        static int s_h884_bps[32] = {{}};
        const int dev_id = static_cast<int>(device_guard.current_device().index());
        int l2_bytes = (dev_id >= 0 && dev_id < 32) ? s_l2_bytes[dev_id] : 0;
        int sm_cnt = (dev_id >= 0 && dev_id < 32) ? s_sm_cnt[dev_id] : 0;
        int coop_ok = (dev_id >= 0 && dev_id < 32) ? s_coop_ok[dev_id] : -1;
        int bps48 = (dev_id >= 0 && dev_id < 32) ? s_coop_bps48[dev_id] : 0;
        int bps64 = (dev_id >= 0 && dev_id < 32) ? s_coop_bps64[dev_id] : 0;
        int bps887 = (dev_id >= 0 && dev_id < 32) ? s_coop_bps887[dev_id] : 0;
        int h16_bps = (dev_id >= 0 && dev_id < 32) ? s_h16_bps[dev_id] : 0;
        int h12_bps = (dev_id >= 0 && dev_id < 32) ? s_h12_bps[dev_id] : 0;
        int h8_bps = (dev_id >= 0 && dev_id < 32) ? s_h8_bps[dev_id] : 0;
        int h888_bps = (dev_id >= 0 && dev_id < 32) ? s_h888_bps[dev_id] : 0;
        int h886_bps = (dev_id >= 0 && dev_id < 32) ? s_h886_bps[dev_id] : 0;
        int h884_bps = (dev_id >= 0 && dev_id < 32) ? s_h884_bps[dev_id] : 0;
        if (l2_bytes <= 0 || sm_cnt <= 0 || coop_ok < 0) {{
            cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev_id);
            cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev_id);
            cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev_id);
            if (l2_bytes <= 0) l2_bytes = 6 * 1024 * 1024;
            if (sm_cnt <= 0) sm_cnt = 108;
            cudaFuncSetAttribute(aoba_k::crm_fast_uv_hevi_tile8x4x16, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
            cudaFuncSetAttribute(aoba_k::crm_fast_uv_hevi_tile8x8x6, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(aoba_k::crm_fast_uv_hevi_tile8x8x4, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(aoba_k::crm_fast_uv_hevi_tile8x8x8, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h16_bps, aoba_k::crm_fast_uv_hevi_tile8x4x16, 512, 0) != cudaSuccess) h16_bps = 1;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h12_bps, aoba_k::crm_fast_uv_hevi_tile8x4x12, 384, 0) != cudaSuccess) h12_bps = 1;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h8_bps, aoba_k::crm_fast_uv_hevi_tile8x4x8, 256, 0) != cudaSuccess) h8_bps = 2;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h888_bps, aoba_k::crm_fast_uv_hevi_tile8x8x8, 512, 0) != cudaSuccess) h888_bps = 1;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h886_bps, aoba_k::crm_fast_uv_hevi_tile8x8x6, 384, 0) != cudaSuccess) h886_bps = 2;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&h884_bps, aoba_k::crm_fast_uv_hevi_tile8x8x4, 256, 0) != cudaSuccess) h884_bps = 2;
            if (coop_ok > 0) {{
                cudaFuncSetAttribute(aoba_k::crm_fast_uv_hevi_coop_tile8x8x6, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(aoba_k::crm_fast_uv_hevi_coop_tile8x8x6, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kCoop886Smem));
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps887, aoba_k::crm_fast_uv_hevi_coop_tile8x8x6, 384, kCoop886Smem) != cudaSuccess) bps887 = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps48, aoba_k::crm_fast_uv_hevi_coop_tile8x4x8, 256, 0) != cudaSuccess) bps48 = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps64, aoba_k::crm_fast_uv_hevi_coop_tile8x4x8_64, 256, 0) != cudaSuccess) bps64 = 0;
            }}
            if (dev_id >= 0 && dev_id < 32) {{
                s_l2_bytes[dev_id] = l2_bytes;
                s_sm_cnt[dev_id] = sm_cnt;
                s_coop_ok[dev_id] = (coop_ok > 0) ? 1 : 0;
                s_coop_bps48[dev_id] = bps48;
                s_coop_bps64[dev_id] = bps64;
                s_coop_bps887[dev_id] = bps887;
                s_h16_bps[dev_id] = h16_bps;
                s_h12_bps[dev_id] = h12_bps;
                s_h8_bps[dev_id] = h8_bps;
                s_h888_bps[dev_id] = h888_bps;
                s_h886_bps[dev_id] = h886_bps;
                s_h884_bps[dev_id] = h884_bps;
            }}
        }}
        const char* ev = std::getenv("AOBA_CRM_L2_CHUNK_COLS");
        const int64_t env_b = (ev && *ev) ? static_cast<int64_t>(std::atoi(ev)) : 0;
        const char* evc = std::getenv("AOBA_ENABLE_COOP_HEVI");
        const char* evd = std::getenv("AOBA_DISABLE_COOP_HEVI");
        const int force_coop = (evc && *evc == '1') ? 1 : 0;
        const int dis_coop = ((evd && *evd == '1') || (evc && *evc == '0')) ? 1 : 0;
        const char* evw = std::getenv("AOBA_CRM_HEVI_WARPS_Z");
        int hevi_wz = 16;
        if (evw && *evw) {{
            const int wv = std::atoi(evw);
            hevi_wz = (wv == 8 || wv == 12 || wv == 16) ? wv : 16;
        }} else if (nz <= 48 && h12_bps >= 2 && h16_bps < 2) {{
            hevi_wz = 12;
        }}
        const char* evtm = std::getenv("AOBA_CRM_HEVI_TILE_MODE");
        const char* evtz = std::getenv("AOBA_FORCE_CRM_TZ8");
        const bool force_tz8 = (evtz && *evtz == '1');
        const bool has_explicit_wz = (evw && *evw);
        int tmode = 3; // 0=8x8x8, 1=8x8x4, 2=8x8, 3=8x4, 4=8x8x6
        if (evtm && *evtm && nz <= 48) {{
            if (std::strcmp(evtm, "8x8x6") == 0) tmode = 4;
            else if (std::strcmp(evtm, "8x8x8") == 0) tmode = 0;
            else if (std::strcmp(evtm, "8x8x4") == 0) tmode = 1;
            else if (std::strcmp(evtm, "8x8") == 0) tmode = 2;
            else tmode = 3;
        }} else if (evtm && std::strcmp(evtm, "8x8") == 0) {{
            tmode = 2;
        }} else {{
            tmode = 3;
        }}
        const int64_t tiles_x8 = (nx + 7) / 8;
        const int64_t tiles_y4 = (ny + 3) / 4;
        const int64_t tiles_y8 = (ny + 7) / 8;
        const int64_t tiles_c88 = tiles_x8 * tiles_y8;
        const int64_t tiles_per_col_hevi = tiles_x8 * tiles_y4;
        const int64_t active_tiles_per_col = (tmode == 3) ? tiles_per_col_hevi : tiles_c88;
        const bool can_coop_887 = (dis_coop == 0) && (coop_ok > 0) && (nz <= 46) && (bps887 >= 2) && (tiles_c88 > 0) && (
            (force_coop > 0) || (enable_fp16_fast && (n_col * tiles_c88 <= static_cast<int64_t>(bps887) * static_cast<int64_t>(sm_cnt)))
        );
        const int64_t max_coop_887 = can_coop_887 ? ((static_cast<int64_t>(bps887) * static_cast<int64_t>(sm_cnt)) / tiles_c88) : 0;
        const int bps = (nz <= 48) ? bps48 : bps64;
        const int64_t max_coop_848 = (dis_coop == 0 && force_coop > 0 && coop_ok > 0 && bps > 0 && tiles_per_col_hevi > 0)
            ? ((static_cast<int64_t>(bps) * static_cast<int64_t>(sm_cnt)) / tiles_per_col_hevi)
            : 0;
        int64_t b_col = n_col;
        bool use_coop_887 = false;
        bool use_coop = false;
        if (max_coop_887 >= 1 && (n_col <= max_coop_887 || force_coop > 0)) {{
            use_coop = true;
            use_coop_887 = true;
            const int64_t l2_max_c = std::max<int64_t>(1, static_cast<int64_t>(0.92 * static_cast<double>(l2_bytes)) / std::max<int64_t>(nz * stride_c * 64LL, 1LL));
            int64_t cap_b = (env_b > 0) ? std::min<int64_t>(max_coop_887, env_b) : std::min<int64_t>(max_coop_887, l2_max_c);
            cap_b = std::max<int64_t>(1, std::min<int64_t>(n_col, cap_b));
            const int64_t n_chunks = (n_col + cap_b - 1) / cap_b;
            b_col = (n_col + n_chunks - 1) / n_chunks;
        }} else if (max_coop_848 >= 1) {{
            use_coop = true;
            const int64_t l2_max_c = std::max<int64_t>(1, static_cast<int64_t>(0.85 * static_cast<double>(l2_bytes)) / std::max<int64_t>(nz * stride_c * 88LL, 1LL));
            int64_t cap_b = (env_b > 0) ? std::min<int64_t>(max_coop_848, env_b) : std::min<int64_t>(max_coop_848, l2_max_c);
            cap_b = std::max<int64_t>(1, std::min<int64_t>(n_col, cap_b));
            const int64_t n_chunks = (n_col + cap_b - 1) / cap_b;
            b_col = (n_col + n_chunks - 1) / n_chunks;
        }} else if (env_b < 0) {{
            b_col = n_col;
        }} else if (env_b > 0) {{
            b_col = std::min<int64_t>(n_col, env_b);
        }} else {{
            const int bps_h = (nz <= 48) ? ((hevi_wz == 16) ? h16_bps : ((hevi_wz == 12) ? h12_bps : h8_bps)) : 1;
            const int bps_active = (tmode == 4) ? h886_bps : ((tmode == 0) ? h888_bps : ((tmode == 1) ? h884_bps : ((tmode == 2) ? 2 : bps_h)));
            const int64_t col_ws_bytes = nz * stride_c * 88LL;
            if (l2_bytes > 0 && bps_active > 0 && sm_cnt > 0 && active_tiles_per_col > 0 &&
                n_col * col_ws_bytes > static_cast<int64_t>(0.80 * static_cast<double>(l2_bytes))) {{
                const int64_t wave_blocks = static_cast<int64_t>(bps_active) * static_cast<int64_t>(sm_cnt);
                const int64_t wave1_cols = wave_blocks / active_tiles_per_col;
                const int64_t l2_fit_cols = std::max<int64_t>(
                    1, static_cast<int64_t>(0.80 * static_cast<double>(l2_bytes)) / std::max<int64_t>(col_ws_bytes, 1LL));
                int64_t cap_b = n_col;
                if (wave1_cols >= 1 && (wave1_cols * active_tiles_per_col * 4 >= wave_blocks * 3)) {{
                    cap_b = std::max<int64_t>(1, std::min<int64_t>(wave1_cols, l2_fit_cols));
                }} else if (l2_fit_cols < n_col) {{
                    cap_b = l2_fit_cols;
                }}
                if (cap_b < n_col) {{
                    const int64_t n_chunks = (n_col + cap_b - 1) / cap_b;
                    b_col = (n_col + n_chunks - 1) / n_chunks;
                }}
            }}
        }}
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool in_cap = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) && (cap_st != cudaStreamCaptureStatusNone);
        // Half-precision intermediate `w` is stored densely (2-byte stride) in the full-size float bank, so with
        // column blocking (b_col < n_col) a later block would overwrite the finished float32 `w` of earlier blocks.
        const bool can_fp16_state = enable_fp16_fast && (b_col >= n_col) && (n_grp == 1 || safe_init == 3);
        bool ran_fp16_stage2 = false;
        const unsigned int tiles_uv = static_cast<unsigned int>(((nx + 15) / 16) * ((ny + 7) / 8));
        for (int64_t col_0 = 0; col_0 < n_col; col_0 += b_col) {{
            const int64_t cur_b = std::min<int64_t>(b_col, n_col - col_0);
            const int64_t M_s = cur_b * stride_c;
            const int64_t total_chunk = nz * M_s;
            const unsigned int grd_th_c = static_cast<unsigned int>((total_chunk + 255) / 256);
            const unsigned int grd_uv_c = static_cast<unsigned int>(nz * cur_b) * tiles_uv;
            const unsigned int grd_wh_c = static_cast<unsigned int>(n_int * cur_b) * tiles_uv;
            const unsigned int grd_hf_c = static_cast<unsigned int>((M_s + 31) / 32);
            const unsigned int grd_tl_c = static_cast<unsigned int>(cur_b * active_tiles_per_col);
            const unsigned int grd_coop_c = static_cast<unsigned int>(cur_b * (use_coop_887 ? tiles_c88 : tiles_per_col_hevi));
            const aoba_k::aoba_ulong4 udim_th_c{{static_cast<unsigned long long>(nz), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(stride_c), static_cast<unsigned long long>(col_0)}};
            const aoba_k::aoba_ulong4 usuv_c{{static_cast<unsigned long long>(dz_cols), static_cast<unsigned long long>(u_suv_flg[1]), static_cast<unsigned long long>(k_sp0), static_cast<unsigned long long>((col_0 << 16) | cur_b)}};
            const aoba_k::aoba_ulong4 uwh_c{{static_cast<unsigned long long>(dz_cols), static_cast<unsigned long long>(col_0), static_cast<unsigned long long>(cur_b), 0ULL}};

            int64_t cur_slot = safe_init;
            for (int64_t sub_i = 0; sub_i < n_grp; ++sub_i) {{
                int64_t b0 = (cur_slot == 0) ? 1 : 0;
                int64_t b1 = (cur_slot == 2) ? 1 : 2;
                if (cur_slot == 1) {{ b0 = 0; b1 = 2; }}
                const int64_t s_in = cur_slot;
                int64_t s_stage = cur_slot;
                for (int stage_idx = 0; stage_idx < 3; ++stage_idx) {{
                    const double dtau = rk_taus[stage_idx];
                    const int64_t n_ac = (stage_cfg[stage_idx] > 0) ? stage_cfg[stage_idx] : 1;
                    const double dt_ac = dtau / static_cast<double>(n_ac);
                    const float dt_ac_f = static_cast<float>(dt_ac);
                    const float dt_dyn_f = static_cast<float>(dt_dyn);
                    const float flux_scale = static_cast<float>((1.0 / static_cast<double>(n_ac)) * inv_ngrp);

                    const float* r_st = rho_s_arr[s_stage];
                    const float* T_st = Thm_s_arr[s_stage];
                    const float* u_st = u_s_arr[s_stage];
                    const float* v_st = v_s_arr[s_stage];
                    const float* w_st = w_s_arr[s_stage];

                    aoba_k::crm_stage_thermo_chunk<<<grd_th_c, 256u, 0, stream>>>(
                        r_st, T_st, ql_p, thms_p, aps_p, rts_p, thl_p, psc_p,
                        udim_th_c, static_cast<aoba_k::uint>(cur_b), fth4
                    );
                    if (k_sp0 < nz) {{
                        const int64_t n_ksp = nz - k_sp0;
                        const aoba_k::aoba_ulong4 umean_dim{{static_cast<unsigned long long>(k_sp0), static_cast<unsigned long long>(n_ksp), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(stride_c)}};
                        const aoba_k::aoba_ulong4 umean_chk{{static_cast<unsigned long long>(col_0), static_cast<unsigned long long>(cur_b), 0ULL, 0ULL}};
                        aoba_k::crm_uv_col_mean_chunk<<<static_cast<unsigned int>(n_ksp * cur_b), 256u, 0, stream>>>(
                            u_st, v_st, um_p, vm_p, umean_dim, umean_chk
                        );
                    }}
                    const float4 fsuv = make_float4(dx, dy, dt_dyn_f, ws3_v);
                    aoba_k::crm_stage_uv_tile16x8<<<grd_uv_c, 128u, 0, stream>>>(
                        r_st, rts_p, thms_p, aps_p, ql_p, u_st, v_st, w_st, dus_p, dvs_p, tTh_p,
                        um_p, vm_p, dzw_p, spc_p, fcor_p, uv2_p, cah_p, tsh_p, psc_p, udim4, usuv_c, fsuv, dzc_p
                    );
                    const float4 fwh0 = make_float4(dt_ac_f, beta_hevi, gravity, dx);
                    const float4 fwh1 = make_float4(dy, dt_dyn_f, 0.0f, 0.0f);
                    aoba_k::crm_stage_w_hevi_tile16x8<<<grd_wh_c, 128u, 0, stream>>>(
                        r_st, rts_p, thms_p, aps_p, thl_p, ql_p, u_st, v_st, w_st, dws_p,
                        dzc_p, dzw_p, spw_p, hwf_p, hwh_p, psc_p, udim4, uwh_c, fwh0, fwh1
                    );
                    if (n_int <= 64) {{
                        aoba_k::crm_stage_hevi_factor_pack_tz8<<<grd_hf_c, 256u, 0, stream>>>(
                            hwf_p, static_cast<aoba_k::uint>(n_int), static_cast<aoba_k::uint>(M_s)
                        );
                    }} else {{
                        aoba_k::crm_stage_hevi_factor_pack<<<grd_hf_c, 32u, 0, stream>>>(
                            hwf_p, static_cast<aoba_k::uint>(n_int), static_cast<aoba_k::uint>(M_s)
                        );
                    }}

                    const bool accum_st = (stage_idx == 2);
                    const float4 ft0 = make_float4(dt_ac_f, beta_hevi, gravity, 0.0f);
                    const float4 ft1 = make_float4(inv_dx, inv_dy, flux_scale, dt_dyn_f);
                    bool launched_coop = false;
                    if (use_coop && n_ac >= 2) {{
                        const unsigned long long first_acc_mode = accum_st ? ((sub_i == 0) ? 1ULL : 2ULL) : 0ULL;
                        const float* p_rin = rho_s_arr[s_in];
                        const float* p_Tin = Thm_s_arr[s_in];
                        const float* p_uin = u_s_arr[s_in];
                        const float* p_vin = v_s_arr[s_in];
                        const float* p_win = w_s_arr[s_in];
                        float* p_rb0 = rho_s_arr[b0];
                        float* p_Tb0 = Thm_s_arr[b0];
                        float* p_ub0 = u_s_arr[b0];
                        float* p_vb0 = v_s_arr[b0];
                        float* p_wb0 = w_s_arr[b0];
                        float* p_rb1 = rho_s_arr[b1];
                        float* p_Tb1 = Thm_s_arr[b1];
                        float* p_ub1 = u_s_arr[b1];
                        float* p_vb1 = v_s_arr[b1];
                        float* p_wb1 = w_s_arr[b1];
                        aoba_k::aoba_ulong4 udim_arg = udim4;
                        aoba_k::aoba_ulong4 ucoop_arg{{
                            static_cast<unsigned long long>(dz_cols),
                            (static_cast<unsigned long long>(n_ac) << 2ULL) | first_acc_mode,
                            static_cast<unsigned long long>(col_0),
                            static_cast<unsigned long long>(cur_b)
                        }};
                        float4 ft0_arg = ft0;
                        float4 ft1_arg = ft1;
                        void* coop_args[] = {{
                            &p_rin, &p_Tin, &p_uin, &p_vin, &p_win,
                            &p_rb0, &p_Tb0, &p_ub0, &p_vb0, &p_wb0,
                            &p_rb1, &p_Tb1, &p_ub1, &p_vb1, &p_wb1,
                            &uv2_p, &cah_p, &tsh_p, &thl_p, &hwf_p, &hwh_p, &psc_p,
                            &dzc_p, &dzw_p, &spw_p, &ql_p,
                            &fxa_p, &fya_p, &fza_p,
                            &udim_arg, &ucoop_arg, &ft0_arg, &ft1_arg
                        }};
                        void* coop_fn = use_coop_887
                            ? reinterpret_cast<void*>(aoba_k::crm_fast_uv_hevi_coop_tile8x8x6)
                            : ((nz <= 48)
                                ? reinterpret_cast<void*>(aoba_k::crm_fast_uv_hevi_coop_tile8x4x8)
                                : reinterpret_cast<void*>(aoba_k::crm_fast_uv_hevi_coop_tile8x4x8_64));
                        const unsigned int coop_bdim = use_coop_887 ? 384u : 256u;
                        const size_t coop_smem = use_coop_887 ? kCoop886Smem : 0ULL;
                        cudaError_t cerr = cudaLaunchCooperativeKernel(coop_fn, dim3(grd_coop_c), dim3(coop_bdim), coop_args, coop_smem, stream);
                        if (cerr == cudaSuccess) {{
                            s_stage = ((n_ac & 1) != 0) ? b0 : b1;
                            launched_coop = true;
                        }} else {{
                            if (in_cap) {{
                                TORCH_CHECK(cerr == cudaSuccess, "crm_fast_uv_hevi_coop launch failed: ", cudaGetErrorString(cerr));
                            }}
                            (void)cudaGetLastError();
                            use_coop = false;
                        }}
                    }}
                    if (!launched_coop) {{
                        const bool stage_fp16 = can_fp16_state && (n_ac >= 2);
                        if (stage_fp16 && accum_st) {{
                            ran_fp16_stage2 = true;
                        }}
                        int64_t cur_ac = s_in;
                        int64_t nxt_ac = b0;
                        for (int64_t ac_i = 0; ac_i < n_ac; ++ac_i) {{
                            unsigned long long acc_mode = accum_st ? ((sub_i == 0 && ac_i == 0) ? 1ULL : 2ULL) : 0ULL;
                            if (stage_fp16) {{
                                acc_mode |= ((ac_i > 0) ? 4ULL : 0ULL) | ((ac_i + 1 < n_ac) ? 8ULL : 0ULL);
                            }}
                            const aoba_k::aoba_ulong4 utflg{{static_cast<unsigned long long>(dz_cols), acc_mode, static_cast<unsigned long long>(col_0), static_cast<unsigned long long>(cur_b)}};
                            if (tmode == 4 && nz <= 48) {{
                                aoba_k::crm_fast_uv_hevi_tile8x8x6<<<grd_tl_c, 384u, 0, stream>>>(
                                    rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                    uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                    rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                    fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                );
                            }} else if (tmode == 0 && nz <= 48) {{
                                aoba_k::crm_fast_uv_hevi_tile8x8x8<<<grd_tl_c, 512u, 0, stream>>>(
                                    rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                    uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                    rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                    fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                );
                            }} else if (tmode == 1 && nz <= 48) {{
                                aoba_k::crm_fast_uv_hevi_tile8x8x4<<<grd_tl_c, 256u, 0, stream>>>(
                                    rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                    uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                    rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                    fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                );
                            }} else if (tmode == 2) {{
                                aoba_k::crm_fast_uv_hevi_tile8x8<<<grd_tl_c, 64u, 0, stream>>>(
                                    rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                    uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                    rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                    fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                );
                            }} else if (nz <= 48) {{
                                if (hevi_wz == 16) {{
                                    aoba_k::crm_fast_uv_hevi_tile8x4x16<<<grd_tl_c, 512u, 0, stream>>>(
                                        rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                        uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                        rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                        fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                    );
                                }} else if (hevi_wz == 12) {{
                                    aoba_k::crm_fast_uv_hevi_tile8x4x12<<<grd_tl_c, 384u, 0, stream>>>(
                                        rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                        uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                        rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                        fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                    );
                                }} else {{
                                    aoba_k::crm_fast_uv_hevi_tile8x4x8<<<grd_tl_c, 256u, 0, stream>>>(
                                        rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                        uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                        rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                        fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                    );
                                }}
                            }} else {{
                                aoba_k::crm_fast_uv_hevi_tile8x4x8_64<<<grd_tl_c, 256u, 0, stream>>>(
                                    rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                                    uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                                    rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                                    fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                                );
                            }}
                            cur_ac = nxt_ac;
                            nxt_ac = (cur_ac == b0) ? b1 : b0;
                        }}
                        s_stage = cur_ac;
                    }}
                }}
                cur_slot = s_stage;
            }}
            out_slot = cur_slot;
        }}
        if (ran_fp16_stage2 && out_slot >= 0 && out_slot < 3) {{
            const float4 f_rec = make_float4(static_cast<float>(static_cast<double>(n_grp) * dt_dyn), inv_dx, inv_dy, 0.0f);
            const unsigned int grd_rec = static_cast<unsigned int>((nz * M + 255) / 256);
            aoba_k::crm_reconstruct_rho_from_flux<<<grd_rec, 256u, 0, stream>>>(
                rho_s_arr[safe_init], fxa_p, fya_p, fza_p, dzc_p, rho_s_arr[out_slot],
                udim4, static_cast<aoba_k::uint>(dz_cols), f_rec
            );
        }}
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out_slot;
    }}

    int64_t cur_slot = safe_init;
    for (int64_t sub_i = 0; sub_i < n_grp; ++sub_i) {{
        int64_t b0 = (cur_slot == 0) ? 1 : 0;
        int64_t b1 = (cur_slot == 2) ? 1 : 2;
        if (cur_slot == 1) {{ b0 = 0; b1 = 2; }}
        const int64_t s_in = cur_slot;
        int64_t s_stage = cur_slot;
        for (int stage_idx = 0; stage_idx < 3; ++stage_idx) {{
            const double dtau = rk_taus[stage_idx];
            const int64_t n_ac = (stage_cfg[stage_idx] > 0) ? stage_cfg[stage_idx] : 1;
            const double dt_ac = dtau / static_cast<double>(n_ac);
            const float dt_ac_f = static_cast<float>(dt_ac);
            const float dt_dyn_f = static_cast<float>(dt_dyn);
            const float flux_scale = static_cast<float>((1.0 / static_cast<double>(n_ac)) * inv_ngrp);

            const float* r_st = rho_s_arr[s_stage];
            const float* T_st = Thm_s_arr[s_stage];
            const float* u_st = u_s_arr[s_stage];
            const float* v_st = v_s_arr[s_stage];
            const float* w_st = w_s_arr[s_stage];

            const aoba_k::aoba_ulong4 udim_thp{{static_cast<unsigned long long>(nz), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(stride_c), 0ULL}};
            aoba_k::crm_stage_thermo_pack<<<grd_th, blk_th, 0, stream>>>(
                r_st, T_st, ql_p, thms_p, aps_p, rts_p, thl_p, psc_p,
                udim_thp, fth4
            );
            if (k_sp0 < nz) {{
                const int64_t n_ksp = nz - k_sp0;
                const aoba_k::aoba_ulong4 umean_dim{{static_cast<unsigned long long>(k_sp0), static_cast<unsigned long long>(n_ksp), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(ny * nx)}};
                aoba_k::crm_uv_col_mean_tg<<<static_cast<unsigned int>(n_ksp * n_col), 256u, 0, stream>>>(
                    u_st, v_st, um_p, vm_p, umean_dim
                );
            }}
            const float4 fsuv = make_float4(dx, dy, dt_dyn_f, ws3_v);
            aoba_k::crm_stage_uv_pack<<<grd_uv, blk_uv, 0, stream>>>(
                r_st, rts_p, thms_p, aps_p, ql_p, u_st, v_st, w_st, dus_p, dvs_p, tTh_p,
                um_p, vm_p, dzw_p, spc_p, fcor_p, uv2_p, cah_p, tsh_p, psc_p, udim4, usuv4, fsuv, dzc_p
            );
            const float4 fwh0 = make_float4(dt_ac_f, beta_hevi, gravity, dx);
            const float4 fwh1 = make_float4(dy, dt_dyn_f, 0.0f, 0.0f);
            aoba_k::crm_stage_w_hevi_pack<<<grd_wh, blk_wh, 0, stream>>>(
                r_st, rts_p, thms_p, aps_p, thl_p, ql_p, u_st, v_st, w_st, dws_p,
                dzc_p, dzw_p, spw_p, hwf_p, hwh_p, psc_p, udim4, static_cast<aoba_k::uint>(dz_cols), fwh0, fwh1
            );
            if (n_int <= 64) {{
                const unsigned int grd_hf_tz = static_cast<unsigned int>((M + 31) / 32);
                aoba_k::crm_stage_hevi_factor_pack_tz8<<<grd_hf_tz, 256u, 0, stream>>>(
                    hwf_p, static_cast<aoba_k::uint>(n_int), static_cast<aoba_k::uint>(M)
                );
            }} else {{
                aoba_k::crm_stage_hevi_factor_pack<<<grd_hf, blk_hf, 0, stream>>>(
                    hwf_p, static_cast<aoba_k::uint>(n_int), static_cast<aoba_k::uint>(M)
                );
            }}

            int64_t cur_ac = s_in;
            int64_t nxt_ac = b0;
            const bool accum_st = (stage_idx == 2);
            const float4 ft0 = make_float4(dt_ac_f, beta_hevi, gravity, 0.0f);
            const float4 ft1 = make_float4(inv_dx, inv_dy, flux_scale, dt_dyn_f);
            for (int64_t ac_i = 0; ac_i < n_ac; ++ac_i) {{
                const unsigned long long acc_mode = accum_st ? ((sub_i == 0 && ac_i == 0) ? 1ULL : 2ULL) : 0ULL;
                const aoba_k::aoba_ulong4 utflg{{static_cast<unsigned long long>(dz_cols), acc_mode, 0ULL, 0ULL}};
                aoba_k::crm_fast_uv_hevi_tile8x8<<<grd_tl, blk_tl, 0, stream>>>(
                    rho_s_arr[cur_ac], Thm_s_arr[cur_ac], u_s_arr[cur_ac], v_s_arr[cur_ac], w_s_arr[cur_ac],
                    uv2_p, cah_p, tsh_p, thl_p, hwf_p, hwh_p, psc_p, dzc_p, dzw_p, spw_p, ql_p,
                    rho_s_arr[nxt_ac], Thm_s_arr[nxt_ac], u_s_arr[nxt_ac], v_s_arr[nxt_ac], w_s_arr[nxt_ac],
                    fxa_p, fya_p, fza_p, udim4, utflg, ft0, ft1
                );
                cur_ac = nxt_ac;
                nxt_ac = (cur_ac == b0) ? b1 : b0;
            }}
            s_stage = cur_ac;
        }}
        cur_slot = s_stage;
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return cur_slot;
}}
"""
        )

    if {"crm_3d_fct_cstar_prep", "crm_3d_fct_td_prep4", "crm_3d_fct_quad_flux_td_col", "crm_3d_fct_quad_flux_td_tz8", "crm_3d_fct_quad_bounds_ratios", "crm_3d_fct_quad_limit_apply"} <= spec_names:
        _fct_sm_sig = (
            "const torch::Tensor& q0_i, const torch::Tensor& q1_i, const torch::Tensor& q2_i, const torch::Tensor& q3_i, "
            "const torch::Tensor& q4_i, const torch::Tensor& q5_i, const torch::Tensor& q6_i, const torch::Tensor& q7_i, "
            "const torch::Tensor& q8_i, const torch::Tensor& q9_i, const torch::Tensor& q10_i, "
            "const torch::Tensor& rho_old, const torch::Tensor& rho_new, const torch::Tensor& fx, const torch::Tensor& fy, "
            "const torch::Tensor& fz, const torch::Tensor& dz_c, const torch::Tensor& c_star, "
            "const torch::Tensor& ax, const torch::Tensor& ay, const torch::Tensor& az, const torch::Tensor& q_td, const torch::Tensor& r_pm, "
            "const torch::Tensor& q0_o, const torch::Tensor& q1_o, const torch::Tensor& q2_o, const torch::Tensor& q3_o, "
            "const torch::Tensor& q4_o, const torch::Tensor& q5_o, const torch::Tensor& q6_o, const torch::Tensor& q7_o, "
            "const torch::Tensor& q8_o, const torch::Tensor& q9_o, const torch::Tensor& q10_o, "
            "const std::array<int64_t, 4>& u_prep, const std::array<int64_t, 4>& u_meta, const std::array<double, 4>& f_p, "
            "int64_t t_p, int64_t gs_p, int64_t gs_c, int64_t gs_r, int64_t gs_l"
        )
        cpp_decls.append(f"void launch_crm_3d_fct_11_sm({_fct_sm_sig});\n")
        pybind_defs.append('    m.def("crm_3d_fct_11_sm", &launch_crm_3d_fct_11_sm);\n')
        cuda_launchers.append(
            f"""
void launch_crm_3d_fct_11_sm({_fct_sm_sig}) {{
    for (const auto* tp : {{
        &q0_i, &q1_i, &q2_i, &q3_i, &q4_i, &q5_i, &q6_i, &q7_i, &q8_i, &q9_i, &q10_i,
        &rho_old, &rho_new, &fx, &fy, &fz, &dz_c, &c_star,
        &ax, &ay, &az, &q_td,
        &q0_o, &q1_o, &q2_o, &q3_o, &q4_o, &q5_o, &q6_o, &q7_o, &q8_o, &q9_o, &q10_o
    }}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "crm_3d_fct_11_sm: float32 tensor invalid");
    }}
    TORCH_CHECK(r_pm.is_cuda() && r_pm.is_contiguous() && r_pm.element_size() == 4, "crm_3d_fct_11_sm: r_pm 32-bit tensor invalid");
    const c10::cuda::CUDAGuard device_guard(rho_new.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float* qi_arr[11] = {{
        q0_i.data_ptr<float>(), q1_i.data_ptr<float>(), q2_i.data_ptr<float>(), q3_i.data_ptr<float>(),
        q4_i.data_ptr<float>(), q5_i.data_ptr<float>(), q6_i.data_ptr<float>(), q7_i.data_ptr<float>(),
        q8_i.data_ptr<float>(), q9_i.data_ptr<float>(), q10_i.data_ptr<float>()
    }};
    float* qo_arr[11] = {{
        q0_o.data_ptr<float>(), q1_o.data_ptr<float>(), q2_o.data_ptr<float>(), q3_o.data_ptr<float>(),
        q4_o.data_ptr<float>(), q5_o.data_ptr<float>(), q6_o.data_ptr<float>(), q7_o.data_ptr<float>(),
        q8_o.data_ptr<float>(), q9_o.data_ptr<float>(), q10_o.data_ptr<float>()
    }};

    const float* ro_p = rho_old.data_ptr<float>();
    const float* rn_p = rho_new.data_ptr<float>();
    const float* fx_p = fx.data_ptr<float>();
    const float* fy_p = fy.data_ptr<float>();
    const float* fz_p = fz.data_ptr<float>();
    const float* dz_p = dz_c.data_ptr<float>();
    float* cs_p = c_star.data_ptr<float>();
    float* ax_p = ax.data_ptr<float>();
    float* ay_p = ay.data_ptr<float>();
    float* az_p = az.data_ptr<float>();
    float* qtd_p = q_td.data_ptr<float>();
    aoba_k::uint* rpm_p = reinterpret_cast<aoba_k::uint*>(r_pm.data_ptr());

    const int64_t n_col = u_prep[0];
    const int64_t dz_cols = u_prep[1];
    const int64_t nz = u_prep[2];
    const int64_t stride_c = u_prep[3];
    const int64_t n_tr = u_meta[0];
    const int64_t ny = u_meta[1];
    const int64_t nx = u_meta[2];
    if (n_tr <= 0) return;

    const aoba_k::aoba_ulong4 uprep4{{static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(dz_cols), static_cast<unsigned long long>(nz), static_cast<unsigned long long>(stride_c)}};
    const float4 fp4 = make_float4(static_cast<float>(f_p[0]), static_cast<float>(f_p[1]), static_cast<float>(f_p[2]), static_cast<float>(f_p[3]));
    const unsigned int blk_p = static_cast<unsigned int>((gs_p > 0) ? gs_p : 256);
    const unsigned int grd_p = static_cast<unsigned int>((t_p + blk_p - 1) / blk_p);
    if (t_p > 0) {{
        if (nz <= 64) {{
            aoba_k::crm_3d_fct_td_prep4<<<grd_p, blk_p, 0, stream>>>(rn_p, fz_p, dz_p, reinterpret_cast<float4*>(cs_p), uprep4, fp4);
        }} else {{
            aoba_k::crm_3d_fct_cstar_prep<<<grd_p, blk_p, 0, stream>>>(rn_p, fz_p, dz_p, cs_p, uprep4, fp4);
        }}
    }}

    const int64_t M = n_col * stride_c;
    const unsigned int blk_c = static_cast<unsigned int>((gs_c > 0) ? gs_c : 128);
    const unsigned int blk_r = static_cast<unsigned int>((gs_r > 0) ? gs_r : 256);
    const unsigned int blk_l = static_cast<unsigned int>((gs_l > 0) ? gs_l : 256);

    if (nz <= 64 && ny >= 2 && nx >= 2) {{
        static int s_fct_l2[32] = {{}};
        const int dev_id = static_cast<int>(device_guard.current_device().index());
        int l2_bytes = (dev_id >= 0 && dev_id < 32) ? s_fct_l2[dev_id] : 0;
        if (l2_bytes <= 0) {{
            cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev_id);
            if (l2_bytes <= 0) l2_bytes = 6 * 1024 * 1024;
            if (dev_id >= 0 && dev_id < 32) s_fct_l2[dev_id] = l2_bytes;
        }}
        static int64_t env_bf = -2;
        if (env_bf == -2) {{
            const char* ev = std::getenv("AOBA_CRM_FCT_L2_CHUNK_COLS");
            env_bf = (ev && *ev) ? std::max<int64_t>(std::atoi(ev), 0) : 0;
        }}
        const int64_t bytes_per_fct_col = nz * stride_c * (std::min<int64_t>(4, n_tr) * 24LL + 32LL);
        const int64_t l2_budget = static_cast<int64_t>(0.92 * static_cast<double>(l2_bytes));
        int64_t b_col = n_col;
        if (env_bf > 0) {{
            b_col = std::min<int64_t>(n_col, env_bf);
        }} else if (n_col * bytes_per_fct_col > l2_budget) {{
            const int64_t max_b = std::max<int64_t>(1, l2_budget / std::max<int64_t>(bytes_per_fct_col, 1LL));
            const int64_t n_chunks = (n_col + max_b - 1) / max_b;
            b_col = (n_col + n_chunks - 1) / n_chunks;
        }}
        for (int64_t col_0 = 0; col_0 < n_col; col_0 += b_col) {{
            const int64_t cur_b = std::min<int64_t>(b_col, n_col - col_0);
            const int64_t M_s = cur_b * stride_c;
            const int64_t vol_s = nz * M_s;
            const aoba_k::aoba_ulong4 u1{{static_cast<unsigned long long>(nx), static_cast<unsigned long long>(dz_cols), static_cast<unsigned long long>(col_0), static_cast<unsigned long long>(cur_b)}};
            for (int64_t s = 0; s < n_tr; s += 4) {{
                const int64_t b_c = std::min<int64_t>(4, n_tr - s);
                const float* qi0 = qi_arr[s];
                const float* qi1 = (b_c > 1) ? qi_arr[s + 1] : qi0;
                const float* qi2 = (b_c > 2) ? qi_arr[s + 2] : qi0;
                const float* qi3 = (b_c > 3) ? qi_arr[s + 3] : qi0;
                float* qo0 = qo_arr[s];
                float* qo1 = (b_c > 1) ? qo_arr[s + 1] : qo0;
                float* qo2 = (b_c > 2) ? qo_arr[s + 2] : qo0;
                float* qo3 = (b_c > 3) ? qo_arr[s + 3] : qo0;

                const aoba_k::aoba_ulong4 u0{{static_cast<unsigned long long>(b_c), static_cast<unsigned long long>(nz), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(ny)}};
                const unsigned int grd_tz8 = static_cast<unsigned int>((b_c * M_s + 31) / 32);
                const unsigned int grd_r = static_cast<unsigned int>((vol_s + blk_r - 1) / blk_r);
                const unsigned int grd_l = static_cast<unsigned int>((vol_s + blk_l - 1) / blk_l);
                aoba_k::crm_3d_fct_quad_flux_td_tz8<<<grd_tz8, 256u, 0, stream>>>(
                    qi0, qi1, qi2, qi3, ro_p, rn_p, fx_p, fy_p, fz_p, dz_p, reinterpret_cast<const float4*>(cs_p),
                    ax_p, ay_p, az_p, qtd_p, u0, u1, fp4
                );
                aoba_k::crm_3d_fct_quad_bounds_ratios<<<grd_r, blk_r, 0, stream>>>(
                    qi0, qi1, qi2, qi3, qtd_p, rn_p, ax_p, ay_p, az_p, dz_p, rpm_p, u0, u1, fp4
                );
                aoba_k::crm_3d_fct_quad_limit_apply<<<grd_l, blk_l, 0, stream>>>(
                    qtd_p, rn_p, ax_p, ay_p, az_p, rpm_p, dz_p, qo0, qo1, qo2, qo3, u0, u1, fp4
                );
            }}
        }}
    }} else {{
        const int64_t vol_pts = nz * M;
        const aoba_k::aoba_ulong4 u1{{static_cast<unsigned long long>(nx), static_cast<unsigned long long>(dz_cols), 0ULL, 0ULL}};
        for (int64_t s = 0; s < n_tr; s += 4) {{
            const int64_t b_c = std::min<int64_t>(4, n_tr - s);
            const float* qi0 = qi_arr[s];
            const float* qi1 = (b_c > 1) ? qi_arr[s + 1] : qi0;
            const float* qi2 = (b_c > 2) ? qi_arr[s + 2] : qi0;
            const float* qi3 = (b_c > 3) ? qi_arr[s + 3] : qi0;
            float* qo0 = qo_arr[s];
            float* qo1 = (b_c > 1) ? qo_arr[s + 1] : qo0;
            float* qo2 = (b_c > 2) ? qo_arr[s + 2] : qo0;
            float* qo3 = (b_c > 3) ? qo_arr[s + 3] : qo0;

            const aoba_k::aoba_ulong4 u0{{static_cast<unsigned long long>(b_c), static_cast<unsigned long long>(nz), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(ny)}};
            const unsigned int grd_c = static_cast<unsigned int>((b_c * M + blk_c - 1) / blk_c);
            const unsigned int grd_r = static_cast<unsigned int>((vol_pts + blk_r - 1) / blk_r);
            const unsigned int grd_l = static_cast<unsigned int>((vol_pts + blk_l - 1) / blk_l);
            aoba_k::crm_3d_fct_quad_flux_td_col<<<grd_c, blk_c, 0, stream>>>(
                qi0, qi1, qi2, qi3, ro_p, rn_p, fx_p, fy_p, fz_p, dz_p, cs_p,
                ax_p, ay_p, az_p, qtd_p, u0, u1, fp4
            );
            aoba_k::crm_3d_fct_quad_bounds_ratios<<<grd_r, blk_r, 0, stream>>>(
                qi0, qi1, qi2, qi3, qtd_p, rn_p, ax_p, ay_p, az_p, dz_p, rpm_p, u0, u1, fp4
            );
            aoba_k::crm_3d_fct_quad_limit_apply<<<grd_l, blk_l, 0, stream>>>(
                qtd_p, rn_p, ax_p, ay_p, az_p, rpm_p, dz_p, qo0, qo1, qo2, qo3, u0, u1, fp4
            );
        }}
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
        )

    if {"crm_3d_fct_td_prep4", "crm_3d_fct_quad_flux_td_tz8", "crm_3d_fct_rk3_delta", "crm_3d_fct_rk3_flux_add", "crm_3d_fct_quad_bounds_ratios", "crm_3d_fct_quad_limit_apply"} <= spec_names:
        _fct_sm_rk3_sig = (
            "const torch::Tensor& q0_i, const torch::Tensor& q1_i, const torch::Tensor& q2_i, const torch::Tensor& q3_i, "
            "const torch::Tensor& q4_i, const torch::Tensor& q5_i, const torch::Tensor& q6_i, const torch::Tensor& q7_i, "
            "const torch::Tensor& q8_i, const torch::Tensor& q9_i, const torch::Tensor& q10_i, "
            "const torch::Tensor& rho_old, const torch::Tensor& rho_new, const torch::Tensor& fx, const torch::Tensor& fy, "
            "const torch::Tensor& fz, const torch::Tensor& dz_c, const torch::Tensor& c_star, "
            "const torch::Tensor& ax, const torch::Tensor& ay, const torch::Tensor& az, const torch::Tensor& q_td, const torch::Tensor& r_pm, "
            "const torch::Tensor& d0, const torch::Tensor& d1, "
            "const torch::Tensor& q0_o, const torch::Tensor& q1_o, const torch::Tensor& q2_o, const torch::Tensor& q3_o, "
            "const torch::Tensor& q4_o, const torch::Tensor& q5_o, const torch::Tensor& q6_o, const torch::Tensor& q7_o, "
            "const torch::Tensor& q8_o, const torch::Tensor& q9_o, const torch::Tensor& q10_o, "
            "const std::array<int64_t, 4>& u_prep, const std::array<int64_t, 4>& u_meta, const std::array<double, 4>& f_p, "
            "int64_t t_p, int64_t gs_p, int64_t gs_r, int64_t gs_l, int64_t gs_rk3"
        )
        cpp_decls.append(f"void launch_crm_3d_fct_11_sm_rk3({_fct_sm_rk3_sig});\n")
        pybind_defs.append('    m.def("crm_3d_fct_11_sm_rk3", &launch_crm_3d_fct_11_sm_rk3);\n')
        cuda_launchers.append(
            f"""
void launch_crm_3d_fct_11_sm_rk3({_fct_sm_rk3_sig}) {{
    for (const auto* tp : {{
        &q0_i, &q1_i, &q2_i, &q3_i, &q4_i, &q5_i, &q6_i, &q7_i, &q8_i, &q9_i, &q10_i,
        &rho_old, &rho_new, &fx, &fy, &fz, &dz_c, &c_star,
        &ax, &ay, &az, &q_td, &d0, &d1,
        &q0_o, &q1_o, &q2_o, &q3_o, &q4_o, &q5_o, &q6_o, &q7_o, &q8_o, &q9_o, &q10_o
    }}) {{
        TORCH_CHECK(tp->is_cuda() && tp->is_contiguous() && tp->scalar_type() == torch::kFloat32, "crm_3d_fct_11_sm_rk3: float32 tensor invalid");
    }}
    TORCH_CHECK(r_pm.is_cuda() && r_pm.is_contiguous() && r_pm.element_size() == 4, "crm_3d_fct_11_sm_rk3: r_pm 32-bit tensor invalid");
    const c10::cuda::CUDAGuard device_guard(rho_new.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float* qi_arr[11] = {{
        q0_i.data_ptr<float>(), q1_i.data_ptr<float>(), q2_i.data_ptr<float>(), q3_i.data_ptr<float>(),
        q4_i.data_ptr<float>(), q5_i.data_ptr<float>(), q6_i.data_ptr<float>(), q7_i.data_ptr<float>(),
        q8_i.data_ptr<float>(), q9_i.data_ptr<float>(), q10_i.data_ptr<float>()
    }};
    float* qo_arr[11] = {{
        q0_o.data_ptr<float>(), q1_o.data_ptr<float>(), q2_o.data_ptr<float>(), q3_o.data_ptr<float>(),
        q4_o.data_ptr<float>(), q5_o.data_ptr<float>(), q6_o.data_ptr<float>(), q7_o.data_ptr<float>(),
        q8_o.data_ptr<float>(), q9_o.data_ptr<float>(), q10_o.data_ptr<float>()
    }};

    const float* ro_p = rho_old.data_ptr<float>();
    const float* rn_p = rho_new.data_ptr<float>();
    const float* fx_p = fx.data_ptr<float>();
    const float* fy_p = fy.data_ptr<float>();
    const float* fz_p = fz.data_ptr<float>();
    const float* dz_p = dz_c.data_ptr<float>();
    float* cs_p = c_star.data_ptr<float>();
    float* ax_p = ax.data_ptr<float>();
    float* ay_p = ay.data_ptr<float>();
    float* az_p = az.data_ptr<float>();
    float* qtd_p = q_td.data_ptr<float>();
    float* d0_p = d0.data_ptr<float>();
    float* d1_p = d1.data_ptr<float>();
    aoba_k::uint* rpm_p = reinterpret_cast<aoba_k::uint*>(r_pm.data_ptr());

    const int64_t n_col = u_prep[0];
    const int64_t dz_cols = u_prep[1];
    const int64_t nz = u_prep[2];
    const int64_t stride_c = u_prep[3];
    const int64_t n_tr = u_meta[0];
    const int64_t ny = u_meta[1];
    const int64_t nx = u_meta[2];
    if (n_tr <= 0) return;

    const float dt_f = static_cast<float>(f_p[0]);
    const float dx_f = static_cast<float>(f_p[1]);
    const float dy_f = static_cast<float>(f_p[2]);
    const aoba_k::aoba_ulong4 uprep4{{static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(dz_cols), static_cast<unsigned long long>(nz), static_cast<unsigned long long>(stride_c)}};
    const float4 fp4 = make_float4(dt_f, dx_f, dy_f, 1.0f);
    const unsigned int blk_p = static_cast<unsigned int>((gs_p > 0) ? gs_p : 256);
    const unsigned int grd_p = static_cast<unsigned int>((t_p + blk_p - 1) / blk_p);
    if (t_p > 0) {{
        aoba_k::crm_3d_fct_td_prep4<<<grd_p, blk_p, 0, stream>>>(rn_p, fz_p, dz_p, reinterpret_cast<float4*>(cs_p), uprep4, fp4);
    }}

    const int64_t M = n_col * stride_c;
    const int64_t vol_pts = nz * M;
    const unsigned int blk_r = static_cast<unsigned int>((gs_r > 0) ? gs_r : 256);
    const unsigned int blk_l = static_cast<unsigned int>((gs_l > 0) ? gs_l : 256);
    const unsigned int blk_k = static_cast<unsigned int>((gs_rk3 > 0) ? gs_rk3 : 256);
    const unsigned int grd_r = static_cast<unsigned int>((vol_pts + blk_r - 1) / blk_r);
    const unsigned int grd_l = static_cast<unsigned int>((vol_pts + blk_l - 1) / blk_l);
    const aoba_k::aoba_ulong4 u1{{static_cast<unsigned long long>(nx), static_cast<unsigned long long>(dz_cols), 0ULL, 0ULL}};
    const aoba_k::aoba_ulong4 u1_d0{{static_cast<unsigned long long>(nx), static_cast<unsigned long long>(dz_cols), 0ULL, 0ULL}};
    const aoba_k::aoba_ulong4 u1_d1{{static_cast<unsigned long long>(nx), static_cast<unsigned long long>(dz_cols), 1ULL, 0ULL}};
    const aoba_k::aoba_ulong4 u1_fa{{static_cast<unsigned long long>(nx), 0ULL, 0ULL, 0ULL}};
    const float4 fp_s0 = make_float4(static_cast<float>((1.0 / 3.0) * f_p[0]), dx_f, dy_f, static_cast<float>(1.0 / 3.0));
    const float4 fp_s1 = make_float4(static_cast<float>(0.5 * f_p[0]), dx_f, dy_f, 0.5f);

    for (int64_t s = 0; s < n_tr; s += 4) {{
        const int64_t b_c = std::min<int64_t>(4, n_tr - s);
        const float* qi0 = qi_arr[s];
        const float* qi1 = (b_c > 1) ? qi_arr[s + 1] : qi0;
        const float* qi2 = (b_c > 2) ? qi_arr[s + 2] : qi0;
        const float* qi3 = (b_c > 3) ? qi_arr[s + 3] : qi0;
        float* qo0 = qo_arr[s];
        float* qo1 = (b_c > 1) ? qo_arr[s + 1] : qo0;
        float* qo2 = (b_c > 2) ? qo_arr[s + 2] : qo0;
        float* qo3 = (b_c > 3) ? qo_arr[s + 3] : qo0;

        const aoba_k::aoba_ulong4 u0{{static_cast<unsigned long long>(b_c), static_cast<unsigned long long>(nz), static_cast<unsigned long long>(n_col), static_cast<unsigned long long>(ny)}};
        const unsigned int grd_tz8 = static_cast<unsigned int>((b_c * M + 31) / 32);
        const unsigned int grd_k = static_cast<unsigned int>((b_c * vol_pts + blk_k - 1) / blk_k);
        aoba_k::crm_3d_fct_quad_flux_td_tz8<<<grd_tz8, 256u, 0, stream>>>(
            qi0, qi1, qi2, qi3, ro_p, rn_p, fx_p, fy_p, fz_p, dz_p, reinterpret_cast<const float4*>(cs_p),
            ax_p, ay_p, az_p, qtd_p, u0, u1, fp4
        );
        aoba_k::crm_3d_fct_rk3_delta<<<grd_k, blk_k, 0, stream>>>(
            qi0, qi1, qi2, qi3, d0_p, ro_p, rn_p, fx_p, fy_p, fz_p, dz_p, d0_p, u0, u1_d0, fp_s0
        );
        aoba_k::crm_3d_fct_rk3_delta<<<grd_k, blk_k, 0, stream>>>(
            qi0, qi1, qi2, qi3, d0_p, ro_p, rn_p, fx_p, fy_p, fz_p, dz_p, d1_p, u0, u1_d1, fp_s1
        );
        aoba_k::crm_3d_fct_rk3_flux_add<<<grd_k, blk_k, 0, stream>>>(
            d1_p, fx_p, fy_p, fz_p, ax_p, ay_p, az_p, u0, u1_fa
        );
        aoba_k::crm_3d_fct_quad_bounds_ratios<<<grd_r, blk_r, 0, stream>>>(
            qi0, qi1, qi2, qi3, qtd_p, rn_p, ax_p, ay_p, az_p, dz_p, rpm_p, u0, u1, fp4
        );
        aoba_k::crm_3d_fct_quad_limit_apply<<<grd_l, blk_l, 0, stream>>>(
            qtd_p, rn_p, ax_p, ay_p, az_p, rpm_p, dz_p, qo0, qo1, qo2, qo3, u0, u1, fp4
        );
    }}
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}
"""
        )

    cpp_src = (
        "".join(cpp_decls)
        + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
        + "".join(pybind_defs)
        + "}\n"
    )
    cuda_src = "".join(cuda_launchers)
    return cpp_src, cuda_src, specs


def _conv_f32(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _conv_f16(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.float16:
        t = t.to(dtype=torch.float16)
    return t if t.is_contiguous() else t.contiguous()


def _conv_i32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.int32:
        t = t.to(dtype=torch.int32)
    return t if t.is_contiguous() else t.contiguous()


def _conv_u32(t: torch.Tensor) -> torch.Tensor:
    if t.element_size() != 4:
        t = t.to(dtype=torch.int32)
    return t if t.is_contiguous() else t.contiguous()


def _conv_u8(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.uint8:
        t = t.to(dtype=torch.uint8)
    return t if t.is_contiguous() else t.contiguous()


def _conv_ulong4(val: Any) -> list[int]:
    return [int(val[0]), int(val[1]), int(val[2]), int(val[3])]


def _conv_float4(val: Any) -> list[float]:
    return [float(val[0]), float(val[1]), float(val[2]), float(val[3])]


_CONVERTER_BY_KIND = {
    "f32_const_ptr": _conv_f32,
    "f32_ptr": _conv_f32,
    "f16_const_ptr": _conv_f16,
    "f16_ptr": _conv_f16,
    "f32x2_const_ptr": _conv_f32,
    "f32x2_ptr": _conv_f32,
    "f32x4_const_ptr": _conv_f32,
    "f32x4_ptr": _conv_f32,
    "i32_const_ptr": _conv_i32,
    "u32_const_ptr": _conv_u32,
    "u32_ptr": _conv_u32,
    "u32x2_const_ptr": _conv_u32,
    "u32x2_ptr": _conv_u32,
    "u8_const_ptr": _conv_u8,
    "u8_ptr": _conv_u8,
    "uint": int,
    "ulong": int,
    "float": float,
    "ulong4": _conv_ulong4,
    "float4": _conv_float4,
}


class _CUDAKernelCallable:
    """Callable matching `torch.mps.compile_shader` kernel invocation signature."""

    __slots__ = ("_fn", "_name", "_convs", "_n_params", "_dev_idx")

    def __init__(self, fn: Any, spec: KernelSpec, dev_idx: int = 0) -> None:
        self._fn = fn
        self._name = spec.name
        self._convs = tuple(_CONVERTER_BY_KIND[p.kind] for p in spec.params)
        self._n_params = len(spec.params)
        self._dev_idx = int(dev_idx)

    def __call__(
        self,
        *args: Any,
        threads: int | tuple[int, ...] = 0,
        group_size: int | tuple[int, ...] | None = None,
    ) -> None:
        n_threads = int(threads[0]) if isinstance(threads, (tuple, list)) else int(threads)
        if group_size is None:
            from aoba.autotune import get_tuned_block_size

            grp = get_tuned_block_size(self._name, 0, self._dev_idx)
        elif isinstance(group_size, (tuple, list)):
            grp = int(group_size[0])
        else:
            grp = int(group_size)
        if len(args) != self._n_params:
            raise TypeError(
                f"CUDA kernel {self._name} expected {self._n_params} args, got {len(args)}"
            )
        norm_args = [c(a) for c, a in zip(self._convs, args)]
        self._fn(*norm_args, n_threads, grp)


class _CUDALibProxy:
    """Drop-in CUDA counterpart to `torch.mps.compile_shader`'s library object."""

    def __init__(self, ext_module: Any, specs: list[KernelSpec], dev_idx: int = 0) -> None:
        self._ext = ext_module
        self._specs = {s.name: s for s in specs}
        for s in specs:
            setattr(self, s.name, _CUDAKernelCallable(getattr(ext_module, s.name), s, dev_idx=dev_idx))
        for helper_name in (
            "seaice_evp_subcycle_loop",
            "ogcm_bt_subcycle_loop",
            "ocean_wave_swell_loop",
            "scvt_fast_acoustic_loop",
            "crm_rk3_hevi_sm_loop",
            "crm_3d_fct_11_sm",
            "crm_3d_fct_11_sm_rk3",
        ):
            if hasattr(ext_module, helper_name):
                setattr(self, helper_name, getattr(ext_module, helper_name))

    @property
    def kernel_names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())


def get_cuda_cache_dir(key_hash: str) -> Path:
    """Return persistent directory for compiled CUDA extension artifacts."""
    base_env = os.environ.get("AOBA_CUDA_CACHE_DIR", "").strip()
    if base_env:
        base = Path(base_env).expanduser()
    else:
        base = Path.home() / ".cache" / "aoba_cuda_ext"
    target = base / f"aoba_cuda_{key_hash}"
    target.mkdir(parents=True, exist_ok=True)
    return target


_CUDA_BACKEND_REV = "v21_fp16fast_coop886_uvhalo"
_CUDA_HASH_CACHE: dict[tuple[bool, int, int], tuple[str, str]] = {}


def get_cuda_lib(msl_src: str, device: torch.device | int | str | None = None) -> _CUDALibProxy | None:
    """Compile (or load cached) AOBA CUDA kernel extension when running on NVIDIA CUDA."""
    if not torch.cuda.is_available():
        return None
    if os.environ.get("AOBA_DISABLE_CUDA_KERNELS") == "1":
        return None

    import fcntl
    from aoba.runtime import resolve_device_index

    dev_idx = resolve_device_index(device)
    fast_math = os.environ.get("AOBA_CUDA_FAST_MATH") == "1"
    cc_major, cc_minor = torch.cuda.get_device_capability(dev_idx)
    h_ckey = (fast_math, int(cc_major), int(cc_minor))
    h_cached = _CUDA_HASH_CACHE.get(h_ckey)
    if h_cached is not None and h_cached[0] is msl_src:
        key = h_cached[1]
    else:
        hasher = hashlib.sha256()
        hasher.update(msl_src.encode("utf-8"))
        hasher.update(
            f"|rev={_CUDA_BACKEND_REV}|pt={torch.__version__}|cu={torch.version.cuda}"
            f"|sm={cc_major}{cc_minor}|fm={int(fast_math)}".encode()
        )
        key = hasher.hexdigest()[:12]
        _CUDA_HASH_CACHE[h_ckey] = (msl_src, key)

    if key in _CUDA_LIB_CACHE:
        return _CUDA_LIB_CACHE[key]
    if key in _CUDA_LIB_FAILED:
        return None

    try:
        from torch.utils.cpp_extension import load_inline

        cpp_src, cuda_src, specs = build_cuda_extension_sources(msl_src)
        build_dir = get_cuda_cache_dir(key)
        mod_name = f"aoba_cuda_kernels_{key}"
        # Do not force -std=c++17: PyTorch >= 2.10 requires C++20 and load_inline supplies the right -std automatically.
        extra_cuda = ["-O3"]
        if fast_math:
            extra_cuda.append("--use_fast_math")
        verbose = os.environ.get("AOBA_CUDA_VERBOSE") == "1"
        with open(build_dir / ".build.lock", "w", encoding="utf-8") as _lock_f:
            fcntl.flock(_lock_f, fcntl.LOCK_EX)
            if verbose or not any(build_dir.glob(f"{mod_name}*.so")):
                print(
                    f"[AOBA CUDA] Compiling {len(specs)} fused CUDA kernels for "
                    f"{torch.cuda.get_device_name(dev_idx)} (sm_{cc_major}{cc_minor}) into {build_dir} ...",
                    flush=True,
                )
            ext = load_inline(
                name=mod_name,
                cpp_sources=cpp_src,
                cuda_sources=cuda_src,
                functions=None,
                extra_cflags=["-O3"],
                extra_cuda_cflags=extra_cuda,
                build_directory=str(build_dir),
                verbose=verbose,
                with_cuda=True,
            )
        proxy = _CUDALibProxy(ext, specs, dev_idx=dev_idx)
        _CUDA_LIB_CACHE[key] = proxy
        return proxy
    except Exception as exc:
        if os.environ.get("AOBA_REQUIRE_CUDA_KERNELS") == "1":
            raise
        _CUDA_LIB_FAILED.add(key)
        warnings.warn(
            f"AOBA CUDA fused kernel compilation unavailable ({exc}); falling back to PyTorch CUDA ops.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


# ---------------------------------------------------------------------------
# Host C++17 Verification Harness (allows strict compiler + numerical parity
# verification of ALL 43 transpiled CUDA kernels even on machines without nvcc)
# ---------------------------------------------------------------------------
_HOST_CPP_SHIM = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }

namespace aoba_sim {
struct SpinBarrier {
    const int n_threads;
    std::atomic<int> arrived{0};
    std::atomic<int> phase{0};
    explicit SpinBarrier(int n) : n_threads(n) {}
    void wait() {
        const int p = phase.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(p + 1, std::memory_order_release);
        } else {
            while (phase.load(std::memory_order_acquire) == p) {
                std::this_thread::yield();
            }
        }
    }
};

struct BlockCtx {
    uint64_t block_idx;
    uint32_t block_dim;
    SpinBarrier* block_barrier;
    SpinBarrier* warp_barriers[16];
    float warp_buf[16][32];
};

thread_local uint32_t tl_tid = 0;
thread_local BlockCtx* tl_ctx = nullptr;
} // namespace aoba_sim

#define AOBA_GLOBAL inline
#define AOBA_DEVICE inline
#define AOBA_SHARED static thread_local
// NOTE: for kernels using shared memory, we override AOBA_SHARED via block-scoped macro below.
"""


def build_host_cpp_verification_source(msl_src: str) -> tuple[str, list[KernelSpec]]:
    """Build a standalone C++17 source file that compiles & executes ALL transpiled CUDA kernels on CPU.

    This executes the exact same transpiled kernel bodies produced by `transpile_metal_to_cuda`
    (with genuine 32-lane warp shuffle emulation and multi-warp block barrier emulation) so every
    syntax rule, type, indexing offset, warp shuffle, and physics formula can be verified on macOS
    with `clang++ -std=c++17 -O2 -Wall -Wextra -Werror` before deploying to NVIDIA GPUs.
    """
    cuda_kernels_src, specs = transpile_metal_to_cuda(msl_src)

    # Replace `#ifdef __CUDACC__ ... #endif` block in preamble with host-CPU C++17 emulation
    host_math_block = r"""
#ifndef __CUDACC__
#define AOBA_GLOBAL inline
#define AOBA_LAUNCH_BOUNDS(mx)
#define AOBA_LAUNCH_BOUNDS2(mx, mb)
#define AOBA_DEVICE inline
#define AOBA_SHARED static
#define AOBA_SYNCTHREADS() aoba_sim::tl_ctx->block_barrier->wait()
#define AOBA_SYNCWARP() aoba_sim::tl_ctx->warp_barriers[aoba_sim::tl_tid >> 5u]->wait()
#define AOBA_WARP_SYNC() aoba_sim::tl_ctx->warp_barriers[aoba_sim::tl_tid >> 5u]->wait()
#define AOBA_UNROLL

struct half { uint16_t bits; };
AOBA_DEVICE float h2f(half h) {
    uint32_t x = static_cast<uint32_t>(h.bits);
    uint32_t sign = (x & 0x8000u) << 16;
    uint32_t exp = (x >> 10) & 0x1Fu;
    uint32_t mant = x & 0x03FFu;
    uint32_t fbits = 0u;
    if (exp == 0u) {
        if (mant != 0u) {
            int e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        } else {
            fbits = sign;
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}
AOBA_DEVICE half f2h(float f) {
    f = fminf(fmaxf(f, -65500.0f), 65500.0f);
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    uint16_t bits = 0u;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (mant == 0u) {
            bits = static_cast<uint16_t>(sign | 0x7C00u);
        } else {
            uint16_t nan_m = static_cast<uint16_t>(mant >> 13);
            if (nan_m == 0u) nan_m = 1u;
            bits = static_cast<uint16_t>(sign | 0x7C00u | nan_m);
        }
    } else if (exp >= 31) {
        bits = static_cast<uint16_t>(sign | 0x7C00u);
    } else if (exp <= 0) {
        if (exp < -10) {
            bits = static_cast<uint16_t>(sign);
        } else {
            mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
            uint32_t round_bit = 0x00001000u;
            if ((mant & round_bit) != 0u && ((mant & (round_bit - 1u)) != 0u || (mant & (round_bit << 1)) != 0u)) {
                mant += round_bit;
            }
            bits = static_cast<uint16_t>(sign | (mant >> 13));
        }
    } else {
        uint32_t round_bit = 0x00001000u;
        if ((mant & round_bit) != 0u && ((mant & (round_bit - 1u)) != 0u || (mant & (round_bit << 1)) != 0u)) {
            mant += round_bit;
            if ((mant & 0x00800000u) != 0u) {
                mant = 0u;
                exp += 1;
            }
        }
        if (exp >= 31) {
            bits = static_cast<uint16_t>(sign | 0x7C00u);
        } else {
            bits = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
        }
    }
    return half{bits};
}
AOBA_DEVICE float2 aoba_float2(float x, float y) { return make_float2(x, y); }
AOBA_DEVICE float2 aoba_float2(float v) { return make_float2(v, v); }
AOBA_DEVICE float4 aoba_float4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
AOBA_DEVICE float4 aoba_float4(float v) { return make_float4(v, v, v, v); }
AOBA_DEVICE uint pack_h2(float a, float b) {
    return static_cast<uint>(f2h(a).bits) | (static_cast<uint>(f2h(b).bits) << 16u);
}
AOBA_DEVICE void unpack_h2(uint u, float &a, float &b) {
    a = h2f(half{static_cast<uint16_t>(u & 0xFFFFu)});
    b = h2f(half{static_cast<uint16_t>(u >> 16u)});
}
AOBA_DEVICE float2 unpack_h2(uint u) {
    float a, b;
    unpack_h2(u, a, b);
    return make_float2(a, b);
}
AOBA_DEVICE uint2 pack_h4(float a, float b, float c, float d) {
    return make_uint2(pack_h2(a, b), pack_h2(c, d));
}
AOBA_DEVICE void unpack_h4(uint2 u, float &a, float &b, float &c, float &d) {
    unpack_h2(u.x, a, b);
    unpack_h2(u.y, c, d);
}
AOBA_DEVICE float4 unpack_h4(uint2 u) {
    float a, b, c, d;
    unpack_h4(u, a, b, c, d);
    return make_float4(a, b, c, d);
}
AOBA_DEVICE uint pack_u16_2(float a, float b) {
    uint ia = static_cast<uint>(std::fmin(std::fmax(a, 0.0f) * 65535.0f + 0.5f, 65535.0f));
    uint ib = static_cast<uint>(std::fmin(std::fmax(b, 0.0f) * 65535.0f + 0.5f, 65535.0f));
    return ia | (ib << 16u);
}
AOBA_DEVICE void unpack_u16_2(uint u, float &a, float &b) {
    a = static_cast<float>(u & 0xFFFFu) * (1.0f / 65535.0f);
    b = static_cast<float>(u >> 16u) * (1.0f / 65535.0f);
}
AOBA_DEVICE float2 unpack_u16_2(uint u) {
    return make_float2(
        static_cast<float>(u & 0xFFFFu) * (1.0f / 65535.0f),
        static_cast<float>(u >> 16u) * (1.0f / 65535.0f)
    );
}
AOBA_DEVICE uint2 pack_u2(uint a, uint b) { return make_uint2(a, b); }
AOBA_DEVICE uint f32_to_u32(float v) {
    uint u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}
AOBA_DEVICE float u32_to_f32(uint u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

AOBA_DEVICE float aoba_shfl(float val, uint src_lane) {
    const uint w = aoba_sim::tl_tid >> 5u;
    const uint lane = aoba_sim::tl_tid & 31u;
    aoba_sim::tl_ctx->warp_buf[w][lane] = val;
    aoba_sim::tl_ctx->warp_barriers[w]->wait();
    const float out = aoba_sim::tl_ctx->warp_buf[w][src_lane & 31u];
    aoba_sim::tl_ctx->warp_barriers[w]->wait();
    return out;
}
AOBA_DEVICE float aoba_shfl_xor(float val, uint lane_mask) {
    const uint lane = aoba_sim::tl_tid & 31u;
    return aoba_shfl(val, lane ^ lane_mask);
}
AOBA_DEVICE float aoba_shfl_xor(float val, ushort lane_mask) {
    const uint lane = aoba_sim::tl_tid & 31u;
    return aoba_shfl(val, lane ^ static_cast<uint>(lane_mask));
}

AOBA_DEVICE float max(float a, float b) { return std::fmax(a, b); }
AOBA_DEVICE float min(float a, float b) { return std::fmin(a, b); }
AOBA_DEVICE int max(int a, int b) { return a > b ? a : b; }
AOBA_DEVICE int min(int a, int b) { return a < b ? a : b; }
AOBA_DEVICE uint max(uint a, uint b) { return a > b ? a : b; }
AOBA_DEVICE uint min(uint a, uint b) { return a < b ? a : b; }
AOBA_DEVICE float clamp(float x, float lo, float hi) { return std::fmin(std::fmax(x, lo), hi); }
AOBA_DEVICE int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }
AOBA_DEVICE uint clamp(uint x, uint lo, uint hi) { return x < lo ? lo : (x > hi ? hi : x); }
AOBA_DEVICE float fabs(float x) { return std::fabs(x); }
AOBA_DEVICE float floor(float x) { return std::floor(x); }
AOBA_DEVICE float exp(float x) { return std::exp(x); }
AOBA_DEVICE float exp2(float x) { return std::exp2(x); }
AOBA_DEVICE float expm1(float x) { return std::expm1(x); }
AOBA_DEVICE float log(float x) { return std::log(x); }
AOBA_DEVICE float log2(float x) { return std::log2(x); }
AOBA_DEVICE float log1p(float x) { return std::log1p(x); }
AOBA_DEVICE float pow(float a, float b) { return std::pow(a, b); }
AOBA_DEVICE float sqrt(float x) { return std::sqrt(x); }
AOBA_DEVICE float rsqrt(float x) { return 1.0f / std::sqrt(x); }
AOBA_DEVICE float sin(float x) { return std::sin(x); }
AOBA_DEVICE float cos(float x) { return std::cos(x); }
AOBA_DEVICE float tanh(float x) { return std::tanh(x); }
AOBA_DEVICE float acos(float x) { return std::acos(x); }
AOBA_DEVICE float atan(float x) { return std::atan(x); }
AOBA_DEVICE float atan2(float y, float x) { return std::atan2(y, x); }
AOBA_DEVICE float fma(float a, float b, float c) { return std::fma(a, b, c); }
AOBA_DEVICE bool isnan(float x) { return std::isnan(x); }
AOBA_DEVICE bool isinf(float x) { return std::isinf(x); }
AOBA_DEVICE bool isfinite(float x) { return std::isfinite(x); }

#define AOBA_GRID_GID() (aoba_sim::tl_ctx->block_idx * static_cast<uint64_t>(aoba_sim::tl_ctx->block_dim) + static_cast<uint64_t>(aoba_sim::tl_tid))
#define AOBA_LOCAL_LID() (aoba_sim::tl_tid)
#define AOBA_GROUP_ID() (static_cast<uint32_t>(aoba_sim::tl_ctx->block_idx))
#define AOBA_SIMD_LANE() (aoba_sim::tl_tid & 31u)
#endif
"""

    # Build C-ABI extern "C" entrypoints callable via ctypes for every kernel
    c_wrappers: list[str] = ['\nextern "C" {\n']
    for spec in specs:
        c_params: list[str] = []
        call_args: list[str] = []
        for p in spec.params:
            if p.kind == "f32_const_ptr":
                c_params.append(f"const float* {p.name}")
                call_args.append(p.name)
            elif p.kind == "f32_ptr":
                c_params.append(f"float* {p.name}")
                call_args.append(p.name)
            elif p.kind == "f16_const_ptr":
                c_params.append(f"const uint16_t* {p.name}")
                call_args.append(f"reinterpret_cast<const aoba_k::half*>({p.name})")
            elif p.kind == "f16_ptr":
                c_params.append(f"uint16_t* {p.name}")
                call_args.append(f"reinterpret_cast<aoba_k::half*>({p.name})")
            elif p.kind == "f32x2_const_ptr":
                c_params.append(f"const float* {p.name}")
                call_args.append(f"reinterpret_cast<const float2*>({p.name})")
            elif p.kind == "f32x2_ptr":
                c_params.append(f"float* {p.name}")
                call_args.append(f"reinterpret_cast<float2*>({p.name})")
            elif p.kind == "f32x4_const_ptr":
                c_params.append(f"const float* {p.name}")
                call_args.append(f"reinterpret_cast<const float4*>({p.name})")
            elif p.kind == "f32x4_ptr":
                c_params.append(f"float* {p.name}")
                call_args.append(f"reinterpret_cast<float4*>({p.name})")
            elif p.kind == "i32_const_ptr":
                c_params.append(f"const int32_t* {p.name}")
                call_args.append(p.name)
            elif p.kind == "u32_const_ptr":
                c_params.append(f"const uint32_t* {p.name}")
                call_args.append(p.name)
            elif p.kind == "u32_ptr":
                c_params.append(f"uint32_t* {p.name}")
                call_args.append(p.name)
            elif p.kind == "u32x2_const_ptr":
                c_params.append(f"const uint32_t* {p.name}")
                call_args.append(f"reinterpret_cast<const uint2*>({p.name})")
            elif p.kind == "u32x2_ptr":
                c_params.append(f"uint32_t* {p.name}")
                call_args.append(f"reinterpret_cast<uint2*>({p.name})")
            elif p.kind == "u8_const_ptr":
                c_params.append(f"const uint8_t* {p.name}")
                call_args.append(p.name)
            elif p.kind == "u8_ptr":
                c_params.append(f"uint8_t* {p.name}")
                call_args.append(p.name)
            elif p.kind == "uint":
                c_params.append(f"uint64_t {p.name}")
                call_args.append(f"static_cast<aoba_k::uint>({p.name})")
            elif p.kind == "ulong":
                c_params.append(f"uint64_t {p.name}")
                call_args.append(f"static_cast<aoba_k::ulong>({p.name})")
            elif p.kind == "float":
                c_params.append(f"double {p.name}")
                call_args.append(f"static_cast<float>({p.name})")
            elif p.kind == "ulong4":
                c_params.append(f"const uint64_t* {p.name}")
                call_args.append(
                    f"aoba_k::aoba_ulong4{{{p.name}[0], {p.name}[1], {p.name}[2], {p.name}[3]}}"
                )
            elif p.kind == "float4":
                c_params.append(f"const float* {p.name}")
                call_args.append(f"make_float4({p.name}[0], {p.name}[1], {p.name}[2], {p.name}[3])")

        c_params.extend(["int64_t total_threads", "int64_t group_size"])
        c_sig = ", ".join(c_params)
        arg_str = ", ".join(call_args)

        if spec.uses_simd or spec.uses_shared:
            c_wrappers.append(
                f"""
void host_run_{spec.name}({c_sig}) {{
    const uint32_t bdim = std::min<uint32_t>(512u, (group_size > 0) ? static_cast<uint32_t>(group_size) : 64u);
    const uint64_t n_blocks = static_cast<uint64_t>((total_threads + static_cast<int64_t>(bdim) - 1) / static_cast<int64_t>(bdim));
    for (uint64_t blk = 0u; blk < n_blocks; ++blk) {{
        aoba_sim::SpinBarrier b_bar(static_cast<int>(bdim));
        std::array<std::unique_ptr<aoba_sim::SpinBarrier>, 16> w_bars;
        aoba_sim::SpinBarrier* w_ptrs[16];
        for (int wi = 0; wi < 16; ++wi) {{
            w_bars[wi] = std::make_unique<aoba_sim::SpinBarrier>(std::min<int>(32, std::max<int>(1, static_cast<int>(bdim) - wi * 32)));
            w_ptrs[wi] = w_bars[wi].get();
        }}
        aoba_sim::BlockCtx ctx{{blk, bdim, &b_bar, {{
            w_ptrs[0], w_ptrs[1], w_ptrs[2], w_ptrs[3], w_ptrs[4], w_ptrs[5], w_ptrs[6], w_ptrs[7],
            w_ptrs[8], w_ptrs[9], w_ptrs[10], w_ptrs[11], w_ptrs[12], w_ptrs[13], w_ptrs[14], w_ptrs[15]
        }}, {{}}}};
        std::vector<std::thread> workers;
        workers.reserve(bdim);
        for (uint32_t tid = 0u; tid < bdim; ++tid) {{
            workers.emplace_back([&, tid]() {{
                aoba_sim::tl_tid = tid;
                aoba_sim::tl_ctx = &ctx;
                aoba_k::{spec.name}({arg_str});
            }});
        }}
        for (auto& th : workers) th.join();
    }}
}}
"""
            )
        else:
            c_wrappers.append(
                f"""
void host_run_{spec.name}({c_sig}) {{
    (void)group_size;
    // Deliberately round up to block=128 just like CUDA to test every kernel's gid bounds guard!
    const uint32_t bdim = 128u;
    const uint64_t n_blocks = static_cast<uint64_t>((total_threads + static_cast<int64_t>(bdim) - 1) / static_cast<int64_t>(bdim));
    aoba_sim::BlockCtx ctx{{0u, bdim, nullptr, {{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}}, {{}}}};
    aoba_sim::tl_ctx = &ctx;
    for (uint64_t blk = 0u; blk < n_blocks; ++blk) {{
        ctx.block_idx = blk;
        for (uint32_t tid = 0u; tid < bdim; ++tid) {{
            aoba_sim::tl_tid = tid;
            aoba_k::{spec.name}({arg_str});
        }}
    }}
}}
"""
            )
    c_wrappers.append('} // extern "C"\n')

    # Inject host_math_block right after `#endif` in cuda_kernels_src
    anchor = "#define AOBA_SIMD_LANE() (threadIdx.x & 31u)\n#endif"
    assert anchor in cuda_kernels_src
    patched_kernels = cuda_kernels_src.replace(anchor, anchor + "\n" + host_math_block, 1)

    full_host_src = (
        _HOST_CPP_SHIM.replace("#define AOBA_GLOBAL inline\n#define AOBA_DEVICE inline\n#define AOBA_SHARED static thread_local\n", "")
        + "\n"
        + patched_kernels
        + "\n"
        + "".join(c_wrappers)
    )
    return full_host_src, specs
