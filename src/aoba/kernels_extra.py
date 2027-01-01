"""Extra Metal shaders and wrappers for AOBA GPU acceleration (FCT, SGS, microphysics, SCVT)."""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from aoba import constants as C
from aoba.runtime import clear_cuda_graph_cache, is_in_cuda_graph_capture_or_prep, resolve_device_index, should_pin_gpu_workspace

_MAX_WS_CACHE: int = 128
_MAX_CONST_BUF_CACHE: int = 2048
_FCT_WS_CACHE: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
_SGS_WS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_SCVT_WS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_CONST_BUF_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _cache_put(
    cache: dict[tuple[Any, ...], Any],
    key: tuple[Any, ...],
    val: Any,
    limit: int = _MAX_WS_CACHE,
) -> None:
    if len(cache) >= limit:
        evict_key = next(iter(cache))
        cache.pop(evict_key)
        if (
            not is_in_cuda_graph_capture_or_prep("cuda")
            and isinstance(evict_key, tuple)
            and len(evict_key) >= 2
            and evict_key[0] == "cuda"
        ):
            clear_cuda_graph_cache(int(evict_key[1]))
    cache[key] = val


EXTRA_METAL_SHADER_SRC: str = r"""
// =========================================================================
// 5. Batched 3D Zalesak Flux-Corrected Transport (FCT) Kernels
// =========================================================================

// Exact conservative Courant emptying factor c_out in (0, 1] for explicit 2D horizontal
// donor-cell upwind predictor (prevents max(..., 0) mass creation when 2D CFL > 1.0).
inline float aoba_fct_cout_cell(
    device const float* rho_old,
    device const float* fx,
    device const float* fy,
    ulong f_k_base,
    uint ny,
    uint nx,
    uint iy,
    uint ix,
    float dt,
    float inv_dx,
    float inv_dy)
{
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    ulong loc = f_k_base + ulong(iy) * ulong(nx) + ulong(ix);
    float fx_s = fx[loc];
    float fx_m = fx[f_k_base + ulong(iy) * ulong(nx) + ulong(ix_m1)];
    float out_rate = (max(fx_s, 0.0f) - min(fx_m, 0.0f)) * inv_dx;
    if (ny > 1u) {
        uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
        float fy_s = fy[loc];
        float fy_m = fy[f_k_base + ulong(iy_m1) * ulong(nx) + ulong(ix)];
        out_rate += (max(fy_s, 0.0f) - min(fy_m, 0.0f)) * inv_dy;
    }
    float rho_s = max(rho_old[loc], 1.0e-8f);
    float denom = dt * out_rate;
    return (denom > rho_s) ? (rho_s / denom) : 1.0f;
}

kernel void crm_fct_flux_td(
    device const float* q          [[buffer(0)]],   // [B, nz, n_col, ny, nx]
    device const float* rho_old    [[buffer(1)]],   // [nz, n_col, ny, nx]
    device const float* rho_new    [[buffer(2)]],   // [nz, n_col, ny, nx]
    device const float* fx         [[buffer(3)]],   // [nz, n_col, ny, nx]
    device const float* fy         [[buffer(4)]],   // [nz, n_col, ny, nx]
    device const float* fz         [[buffer(5)]],   // [nz+1, n_col, ny, nx]
    device const float* dz_c       [[buffer(6)]],   // [nz, dz_cols]
    device float* ax_out           [[buffer(7)]],   // [B, nz, n_col, ny, nx]
    device float* ay_out           [[buffer(8)]],   // [B, nz, n_col, ny, nx]
    device float* az_out           [[buffer(9)]],   // [B, nz+1, n_col, ny, nx]
    device float* q_td             [[buffer(10)]],  // [B, nz, n_col, ny, nx]
    constant ulong4& u_p0          [[buffer(11)]],  // [B, nz, n_col, ny]
    constant ulong4& u_p1          [[buffer(12)]],  // [nx, dz_cols, 0, 0]
    constant float4& f_p           [[buffer(13)]],  // [dt, dx, dy, 0]
    uint gid [[thread_position_in_grid]])
{
    // Column-wise implicit-vertical donor-cell predictor + anti-diffusive fluxes:
    // Strictly conservative, constant-preserving, and unconditionally monotone for any
    // vertical Courant number |w|*dt/dz (including strong convective downdrafts on stretched grids).
    ulong B_u = ulong(u_p0.x);
    ulong nz_u = ulong(u_p0.y);
    ulong n_col_u = ulong(u_p0.z);
    ulong ny_u = ulong(u_p0.w);
    ulong nx_u = ulong(u_p1.x);
    ulong dz_cols_u = ulong(u_p1.y);
    ulong gid_u = ulong(gid);
    uint nz = uint(nz_u);

    ulong stride_c = ny_u * nx_u;
    ulong M_u = n_col_u * stride_c;
    if (gid_u >= B_u * M_u || nz < 1u || nz > 128u) return;

    ulong b_u = gid_u / M_u;
    ulong tid_u = gid_u - b_u * M_u;
    ulong col_u = tid_u / stride_c;
    ulong rem_u = tid_u - col_u * stride_c;
    ulong iy_u = rem_u / nx_u;
    ulong ix_u = rem_u - iy_u * nx_u;
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;
    uint ny = uint(ny_u);
    uint nx = uint(nx_u);
    uint ix = uint(ix_u);
    uint iy = uint(iy_u);

    ulong ix_m1 = ulong((ix > 0u) ? (ix - 1u) : (nx - 1u));
    ulong ix_p1 = ulong((ix + 1u < nx) ? (ix + 1u) : 0u);
    ulong ix_p2 = ulong((ix + 2u < nx) ? (ix + 2u) : ((nx == 1u) ? 0u : (ix + 2u - nx)));
    ulong iy_m1 = ulong((iy > 0u) ? (iy - 1u) : (ny - 1u));
    ulong iy_p1 = ulong((iy + 1u < ny) ? (iy + 1u) : 0u);
    ulong iy_p2 = ulong((iy + 2u < ny) ? (iy + 2u) : ((ny == 1u) ? 0u : (iy + 2u - ny)));

    ulong vol_pts = nz_u * M_u;
    ulong q_b_base = b_u * vol_pts;
    ulong az_base = b_u * (nz_u + 1ul) * M_u;
    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;

    float q_loc[128];
    float qt_loc[128];
    float c_star[128];
    float d_star[128];

    float c_prev = 0.0f;
    float d_prev = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        ulong loc = ulong(k) * M_u + tid_u;
        ulong qidx = q_b_base + loc;
        ulong q_k_base = q_b_base + ulong(k) * M_u + col_u * stride_c;
        ulong f_k_base = ulong(k) * M_u + col_u * stride_c;

        float q0 = q[qidx];
        q_loc[k] = q0;
        float q_xm1 = q[q_k_base + iy_u * nx_u + ix_m1];
        float q_xp1 = q[q_k_base + iy_u * nx_u + ix_p1];
        float q_xp2 = q[q_k_base + iy_u * nx_u + ix_p2];

        float fx_self = fx[loc];
        float fx_xm1  = fx[f_k_base + iy_u * nx_u + ix_m1];
        float co_self = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, iy, ix, dt, inv_dx, inv_dy);
        float co_xm1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, iy, uint(ix_m1), dt, inv_dx, inv_dy);
        float co_xp1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, iy, uint(ix_p1), dt, inv_dx, inv_dy);
        float fl_x_self = max(fx_self, 0.0f) * (co_self * q0)    + min(fx_self, 0.0f) * (co_xp1 * q_xp1);
        float fl_x_xm1  = max(fx_xm1,  0.0f) * (co_xm1  * q_xm1) + min(fx_xm1,  0.0f) * (co_self * q0);
        float fh_x_self = fx_self * ((-q_xm1 + 7.0f * q0 + 7.0f * q_xp1 - q_xp2) * (1.0f / 12.0f));
        ax_out[qidx] = fh_x_self - fl_x_self;

        float div_fl_y = 0.0f;
        if (ny > 1u) {
            float q_ym1 = q[q_k_base + iy_m1 * nx_u + ix_u];
            float q_yp1 = q[q_k_base + iy_p1 * nx_u + ix_u];
            float q_yp2 = q[q_k_base + iy_p2 * nx_u + ix_u];
            float fy_self = fy[loc];
            float fy_ym1  = fy[f_k_base + iy_m1 * nx_u + ix_u];
            float co_ym1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, uint(iy_m1), ix, dt, inv_dx, inv_dy);
            float co_yp1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, uint(iy_p1), ix, dt, inv_dx, inv_dy);
            float fl_y_self = max(fy_self, 0.0f) * (co_self * q0)    + min(fy_self, 0.0f) * (co_yp1 * q_yp1);
            float fl_y_ym1  = max(fy_ym1,  0.0f) * (co_ym1  * q_ym1) + min(fy_ym1,  0.0f) * (co_self * q0);
            float fh_y_self = fy_self * ((-q_ym1 + 7.0f * q0 + 7.0f * q_yp1 - q_yp2) * (1.0f / 12.0f));
            ay_out[qidx] = fh_y_self - fl_y_self;
            div_fl_y = (fl_y_self - fl_y_ym1) * inv_dy;
        }

        float dz_k = dz_c[ulong(k) * dz_cols_u + col_dz_u];
        float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx + div_fl_y;
        float rhs_k = max(rho_old[loc] * dz_k * q0 - dt * dz_k * div_fl_h, 0.0f);

        float fz_dn = (k > 0u) ? fz[ulong(k) * M_u + tid_u] : 0.0f;
        float fz_up = (k + 1u < nz) ? fz[ulong(k + 1u) * M_u + tid_u] : 0.0f;
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
        float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f;
        float b_k = max(rho_new[loc], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));

        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev);
        float inv_den = 1.0f / max(den, 1.0e-20f);
        c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f;
        d_prev = (k == 0u) ? (rhs_k * inv_den) : ((rhs_k - a_k * d_prev) * inv_den);
        c_star[k] = c_prev;
        d_star[k] = d_prev;
    }

    float q_next = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        float sol = (ki == int(nz) - 1) ? d_star[k] : (d_star[k] - c_star[k] * q_next);
        q_next = max(sol, 0.0f);
        qt_loc[k] = q_next;
        q_td[q_b_base + ulong(k) * M_u + tid_u] = q_next;
    }

    az_out[az_base + tid_u] = 0.0f;
    az_out[az_base + nz_u * M_u + tid_u] = 0.0f;
    for (uint m = 1u; m < nz; ++m) {
        float fz_m = fz[ulong(m) * M_u + tid_u];
        float fl_z_impl = max(fz_m, 0.0f) * qt_loc[m - 1u] + min(fz_m, 0.0f) * qt_loc[m];
        float fh_z;
        if (nz >= 4u && m >= 2u && m <= nz - 2u) {
            fh_z = fz_m * ((-q_loc[m - 2u] + 7.0f * q_loc[m - 1u] + 7.0f * q_loc[m] - q_loc[m + 1u]) * (1.0f / 12.0f));
        } else {
            fh_z = fz_m * (0.5f * (q_loc[m - 1u] + q_loc[m]));
        }
        az_out[az_base + ulong(m) * M_u + tid_u] = fh_z - fl_z_impl;
    }
}

kernel void crm_fct_bounds_ratios(
    device const float* q          [[buffer(0)]],
    device const float* q_td       [[buffer(1)]],
    device const float* rho_new    [[buffer(2)]],
    device const float* ax         [[buffer(3)]],
    device const float* ay         [[buffer(4)]],
    device const float* az         [[buffer(5)]],
    device const float* dz_c       [[buffer(6)]],
    device float* r_plus           [[buffer(7)]],
    device float* r_minus          [[buffer(8)]],
    constant ulong4& u_p0          [[buffer(9)]],
    constant ulong4& u_p1          [[buffer(10)]],
    constant float4& f_p           [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_p0.x);
    ulong nz_u = ulong(u_p0.y);
    ulong n_col_u = ulong(u_p0.z);
    ulong ny_u = ulong(u_p0.w);
    ulong nx_u = ulong(u_p1.x);
    ulong dz_cols_u = ulong(u_p1.y);
    ulong gid_u = ulong(gid);

    ulong stride_c = ny_u * nx_u;
    ulong M_u = n_col_u * stride_c;
    ulong vol_pts = nz_u * M_u;
    if (gid_u >= B_u * vol_pts) return;

    ulong b_u = gid_u / vol_pts;
    ulong loc_u = gid_u - b_u * vol_pts;
    ulong k_u = loc_u / M_u;
    ulong tid_u = loc_u - k_u * M_u;
    ulong col_u = tid_u / stride_c;
    ulong rem_u = tid_u - col_u * stride_c;
    ulong iy_u = rem_u / nx_u;
    ulong ix_u = rem_u - iy_u * nx_u;
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;
    uint nz = uint(nz_u);
    uint ny = uint(ny_u);
    uint nx = uint(nx_u);
    uint k = uint(k_u);
    uint iy = uint(iy_u);
    uint ix = uint(ix_u);

    ulong ix_m1 = ulong((ix > 0u) ? (ix - 1u) : (nx - 1u));
    ulong ix_p1 = ulong((ix + 1u < nx) ? (ix + 1u) : 0u);
    ulong km1 = ulong((k > 0u) ? (k - 1u) : 0u);
    ulong kp1 = ulong((k + 1u < nz) ? (k + 1u) : (nz - 1u));

    ulong q_base = b_u * vol_pts;
    ulong base_k = q_base + k_u * M_u + col_u * stride_c;
    ulong idx_xm1 = base_k + iy_u * nx_u + ix_m1;
    ulong idx_xp1 = base_k + iy_u * nx_u + ix_p1;
    ulong idx_km1 = q_base + km1 * M_u + tid_u;
    ulong idx_kp1 = q_base + kp1 * M_u + tid_u;

    float q0 = q[gid_u];
    float qtd0 = q_td[gid_u];
    float q_max = max(q0, qtd0);
    float q_min = min(q0, qtd0);

    q_max = max(q_max, max(q[idx_xm1], q_td[idx_xm1]));
    q_max = max(q_max, max(q[idx_xp1], q_td[idx_xp1]));
    q_max = max(q_max, max(q[idx_km1], q_td[idx_km1]));
    q_max = max(q_max, max(q[idx_kp1], q_td[idx_kp1]));

    q_min = min(q_min, min(q[idx_xm1], q_td[idx_xm1]));
    q_min = min(q_min, min(q[idx_xp1], q_td[idx_xp1]));
    q_min = min(q_min, min(q[idx_km1], q_td[idx_km1]));
    q_min = min(q_min, min(q[idx_kp1], q_td[idx_kp1]));

    float ax_s = ax[gid_u];
    float ax_m = ax[idx_xm1];
    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;
    float py_plus = 0.0f;
    float py_minus = 0.0f;

    if (ny > 1u) {
        ulong iy_m1 = ulong((iy > 0u) ? (iy - 1u) : (ny - 1u));
        ulong iy_p1 = ulong((iy + 1u < ny) ? (iy + 1u) : 0u);
        ulong idx_ym1 = base_k + iy_m1 * nx_u + ix_u;
        ulong idx_yp1 = base_k + iy_p1 * nx_u + ix_u;
        q_max = max(q_max, max(q[idx_ym1], q_td[idx_ym1]));
        q_max = max(q_max, max(q[idx_yp1], q_td[idx_yp1]));
        q_min = min(q_min, min(q[idx_ym1], q_td[idx_ym1]));
        q_min = min(q_min, min(q[idx_yp1], q_td[idx_yp1]));
        float ay_s = ay[gid_u];
        float ay_m = ay[idx_ym1];
        py_plus  = (max(ay_m, 0.0f) - min(ay_s, 0.0f)) * inv_dy;
        py_minus = (max(ay_s, 0.0f) - min(ay_m, 0.0f)) * inv_dy;
    }

    ulong az_base = b_u * (nz_u + 1ul) * M_u;
    float az_dn = az[az_base + k_u * M_u + tid_u];
    float az_up = az[az_base + (k_u + 1ul) * M_u + tid_u];
    float inv_dz = 1.0f / dz_c[k_u * dz_cols_u + col_dz_u];

    float p_plus = dt * ((max(ax_m, 0.0f) - min(ax_s, 0.0f)) * inv_dx + py_plus + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz);
    float p_minus = dt * ((max(ax_s, 0.0f) - min(ax_m, 0.0f)) * inv_dx + py_minus + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz);

    float rho_safe = max(rho_new[loc_u], 1.0e-8f);
    float q_plus = rho_safe * max(q_max - qtd0, 0.0f);
    float q_minus = rho_safe * max(qtd0 - q_min, 0.0f);
    float eps = 1.0e-20f;

    r_plus[gid_u]  = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f;
    r_minus[gid_u] = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;
}

kernel void crm_fct_limit_apply(
    device const float* q_td       [[buffer(0)]],
    device const float* rho_new    [[buffer(1)]],
    device const float* ax         [[buffer(2)]],
    device const float* ay         [[buffer(3)]],
    device const float* az         [[buffer(4)]],
    device const float* r_plus     [[buffer(5)]],
    device const float* r_minus    [[buffer(6)]],
    device const float* dz_c       [[buffer(7)]],
    device float* q_out            [[buffer(8)]],
    constant ulong4& u_p0          [[buffer(9)]],
    constant ulong4& u_p1          [[buffer(10)]],
    constant float4& f_p           [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_p0.x);
    ulong nz_u = ulong(u_p0.y);
    ulong n_col_u = ulong(u_p0.z);
    ulong ny_u = ulong(u_p0.w);
    ulong nx_u = ulong(u_p1.x);
    ulong dz_cols_u = ulong(u_p1.y);
    ulong gid_u = ulong(gid);

    ulong stride_c = ny_u * nx_u;
    ulong M_u = n_col_u * stride_c;
    ulong vol_pts = nz_u * M_u;
    if (gid_u >= B_u * vol_pts) return;

    ulong b_u = gid_u / vol_pts;
    ulong loc_u = gid_u - b_u * vol_pts;
    ulong k_u = loc_u / M_u;
    ulong tid_u = loc_u - k_u * M_u;
    ulong col_u = tid_u / stride_c;
    ulong rem_u = tid_u - col_u * stride_c;
    ulong iy_u = rem_u / nx_u;
    ulong ix_u = rem_u - iy_u * nx_u;
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;
    uint nz = uint(nz_u);
    uint ny = uint(ny_u);
    uint nx = uint(nx_u);
    uint k = uint(k_u);
    uint iy = uint(iy_u);
    uint ix = uint(ix_u);

    ulong ix_m1 = ulong((ix > 0u) ? (ix - 1u) : (nx - 1u));
    ulong ix_p1 = ulong((ix + 1u < nx) ? (ix + 1u) : 0u);

    ulong base_k = b_u * vol_pts + k_u * M_u + col_u * stride_c;
    ulong idx_xm1 = base_k + iy_u * nx_u + ix_m1;
    ulong idx_xp1 = base_k + iy_u * nx_u + ix_p1;

    float rp_0 = r_plus[gid_u];
    float rm_0 = r_minus[gid_u];

    float ax_s = ax[gid_u];
    float ax_m = ax[idx_xm1];
    float rp_xp1 = r_plus[idx_xp1];
    float rm_xp1 = r_minus[idx_xp1];
    float rp_xm1 = r_plus[idx_xm1];
    float rm_xm1 = r_minus[idx_xm1];
    float cx_s = (ax_s >= 0.0f) ? min(rm_0, rp_xp1) : min(rp_0, rm_xp1);
    float cx_m = (ax_m >= 0.0f) ? min(rm_xm1, rp_0) : min(rp_xm1, rm_0);

    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;
    float div_y_anti = 0.0f;
    if (ny > 1u) {
        ulong iy_m1 = ulong((iy > 0u) ? (iy - 1u) : (ny - 1u));
        ulong iy_p1 = ulong((iy + 1u < ny) ? (iy + 1u) : 0u);
        ulong idx_ym1 = base_k + iy_m1 * nx_u + ix_u;
        ulong idx_yp1 = base_k + iy_p1 * nx_u + ix_u;
        float ay_s = ay[gid_u];
        float ay_m = ay[idx_ym1];
        float rp_yp1 = r_plus[idx_yp1];
        float rm_yp1 = r_minus[idx_yp1];
        float rp_ym1 = r_plus[idx_ym1];
        float rm_ym1 = r_minus[idx_ym1];
        float cy_s = (ay_s >= 0.0f) ? min(rm_0, rp_yp1) : min(rp_0, rm_yp1);
        float cy_m = (ay_m >= 0.0f) ? min(rm_ym1, rp_0) : min(rp_ym1, rm_0);
        div_y_anti = (cy_s * ay_s - cy_m * ay_m) * inv_dy;
    }

    ulong az_base = b_u * (nz_u + 1ul) * M_u;
    float az_dn_lim = 0.0f;
    float az_up_lim = 0.0f;
    if (k > 0u) {
        float az_dn = az[az_base + k_u * M_u + tid_u];
        float rp_km1 = r_plus[gid_u - M_u];
        float rm_km1 = r_minus[gid_u - M_u];
        float cz_dn = (az_dn >= 0.0f) ? min(rm_km1, rp_0) : min(rp_km1, rm_0);
        az_dn_lim = cz_dn * az_dn;
    }
    if (k + 1u < nz) {
        float az_up = az[az_base + (k_u + 1ul) * M_u + tid_u];
        float rp_kp1 = r_plus[gid_u + M_u];
        float rm_kp1 = r_minus[gid_u + M_u];
        float cz_up = (az_up >= 0.0f) ? min(rm_0, rp_kp1) : min(rp_0, rm_kp1);
        az_up_lim = cz_up * az_up;
    }

    float inv_dz = 1.0f / dz_c[k_u * dz_cols_u + col_dz_u];
    float div_anti = (cx_s * ax_s - cx_m * ax_m) * inv_dx + div_y_anti + (az_up_lim - az_dn_lim) * inv_dz;
    float rho_safe = max(rho_new[loc_u], 1.0e-8f);
    q_out[gid_u] = max(q_td[gid_u] - (dt / rho_safe) * div_anti, 0.0f);
}

// =========================================================================
// 6. 3D Smagorinsky-Lilly SGS Turbulence Kernels
// =========================================================================

inline float scotti_p2(float z) {
    return z * (0.98f + z * (0.073f + z * (-0.418f + 0.120f * z)));
}

inline float scotti_p3(float z) {
    return z * (0.976f + z * (0.188f + z * (1.169f + z * (0.755f - 0.151f * z))));
}

inline float scotti_p1(float z) {
    return 2.5f * scotti_p2(z) - 1.5f * pow(max(cos(z), 0.0f), 2.0f / 3.0f) * sin(z);
}

inline float scotti_aspect(float aspect) {
    float a = max(aspect, 1.0f);
    float b1 = atan(1.0f / a);
    float b2 = 1.57079632679f - b1;
    float bracket =
        4.0f * scotti_p1(b1) * pow(a, 1.0f / 3.0f)
        + 0.222f * scotti_p2(b1) * pow(a, -5.0f / 3.0f)
        + 0.077f * scotti_p3(b1) * pow(a, -11.0f / 3.0f)
        - 3.0f * b1
        + 4.0f * scotti_p1(b2)
        + 0.222f * scotti_p2(b2)
        + 0.077f * scotti_p3(b2)
        - 3.0f * b2;
    return 1.736f * pow(a, 1.0f / 3.0f) * pow(max(bracket, 0.1f), -0.75f);
}

kernel void crm_sgs_eddy_uv(
    device const float* u          [[buffer(0)]],
    device const float* v          [[buffer(1)]],
    device const float* w          [[buffer(2)]],
    device const float* theta_m    [[buffer(3)]],
    device const float* dz_c       [[buffer(4)]],
    device const float* dz_w_int   [[buffer(5)]],
    device const float* cs_lam2_b  [[buffer(6)]],   // [nz, dz_cols] precomputed (c_s * lam)^2
    device float* nu_sgs_out       [[buffer(7)]],
    device float* d_sgs_out        [[buffer(8)]],
    constant ulong4& u_p0          [[buffer(9)]],   // [nz, n_col, ny, nx]
    constant uint& dz_cols         [[buffer(10)]],
    constant float4& f_p           [[buffer(11)]],  // [dx, dy, gravity, nu_max]
    device const float* rho_d      [[buffer(12)]],
    device const float* q_n        [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (gid >= nz * M) return;

    uint k = gid / M;
    uint tid = gid - k * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint dz_c_n = dz_cols & 0x0FFFFFFFu;
    bool has_qn = (dz_cols & 0x10000000u) != 0u;
    bool thm_coupled = (dz_cols & 0x20000000u) != 0u;
    uint col_dz = (dz_c_n > 1u) ? col : 0u;

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;

    uint base_k = k * M + col * stride_c;
    uint idx_xm1 = base_k + iy * nx + ix_m1;
    uint idx_xp1 = base_k + iy * nx + ix_p1;

    float dx = f_p.x;
    float dy = f_p.y;
    float gravity = f_p.z;
    float nu_max = f_p.w;
    float inv_dx = 1.0f / dx;
    float inv_dy = 1.0f / dy;

    float u0 = u[gid];
    float u_xm1 = u[idx_xm1];
    float v0 = v[gid];
    float v_xm1 = v[idx_xm1];
    float v_xp1 = v[idx_xp1];

    float du_dx = (u0 - u_xm1) * inv_dx;
    float dv_dy = 0.0f;
    float du_dy = 0.0f;
    float dv_dx = 0.5f * (v_xp1 - v_xm1) * inv_dx;

    float uc_0 = 0.5f * (u0 + u_xm1);
    float vc_0 = v0;

    if (ny > 1u) {
        uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
        uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
        uint idx_ym1 = base_k + iy_m1 * nx + ix;
        uint idx_yp1 = base_k + iy_p1 * nx + ix;
        uint idx_ym1_xm1 = base_k + iy_m1 * nx + ix_m1;
        uint idx_yp1_xm1 = base_k + iy_p1 * nx + ix_m1;
        uint idx_ym1_xp1 = base_k + iy_m1 * nx + ix_p1;

        float u_ym1 = u[idx_ym1];
        float u_yp1 = u[idx_yp1];
        float v_ym1 = v[idx_ym1];

        dv_dy = (v0 - v_ym1) * inv_dy;
        float uc_yp1 = 0.5f * (u_yp1 + u[idx_yp1_xm1]);
        float uc_ym1 = 0.5f * (u_ym1 + u[idx_ym1_xm1]);
        du_dy = 0.5f * (uc_yp1 - uc_ym1) * inv_dy;

        vc_0 = 0.5f * (v0 + v_ym1);
        float vc_xp1 = 0.5f * (v_xp1 + v[idx_ym1_xp1]);
        float vc_xm1 = 0.5f * (v_xm1 + v[idx_ym1_xm1]);
        dv_dx = 0.5f * (vc_xp1 - vc_xm1) * inv_dx;
    }

    float dz = dz_c[k * dz_c_n + col_dz];
    float dw_dz = (w[(k + 1u) * M + tid] - w[k * M + tid]) / dz;

    float du_dz = 0.0f;
    float dv_dz = 0.0f;
    float n2 = 0.0f;
    float th0 = theta_m[gid];
    if (thm_coupled) th0 /= rho_d[gid];
    if (has_qn) th0 /= max(1.0f + q_n[gid], 1.0f);

    if (k + 1u < nz) {
        float dzw = dz_w_int[k * dz_c_n + col_dz];
        uint kp1_base = (k + 1u) * M + col * stride_c;
        float uc_kp1 = 0.5f * (u[kp1_base + iy * nx + ix] + u[kp1_base + iy * nx + ix_m1]);
        float vc_kp1 = (ny > 1u)
            ? (0.5f * (v[kp1_base + iy * nx + ix] + v[kp1_base + (((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix)]))
            : v[kp1_base + ix];
        du_dz += 0.5f * (uc_kp1 - uc_0) / dzw;
        dv_dz += 0.5f * (vc_kp1 - vc_0) / dzw;
        uint idx_kp1 = (k + 1u) * M + tid;
        float th_kp1 = theta_m[idx_kp1];
        if (thm_coupled) th_kp1 /= rho_d[idx_kp1];
        if (has_qn) th_kp1 /= max(1.0f + q_n[idx_kp1], 1.0f);
        n2 += 0.5f * (gravity / max(0.5f * (th_kp1 + th0), 200.0f)) * ((th_kp1 - th0) / dzw);
    }
    if (k > 0u) {
        float dzw = dz_w_int[(k - 1u) * dz_c_n + col_dz];
        uint km1_base = (k - 1u) * M + col * stride_c;
        float uc_km1 = 0.5f * (u[km1_base + iy * nx + ix] + u[km1_base + iy * nx + ix_m1]);
        float vc_km1 = (ny > 1u)
            ? (0.5f * (v[km1_base + iy * nx + ix] + v[km1_base + (((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix)]))
            : v[km1_base + ix];
        du_dz += 0.5f * (uc_0 - uc_km1) / dzw;
        dv_dz += 0.5f * (vc_0 - vc_km1) / dzw;
        uint idx_km1 = (k - 1u) * M + tid;
        float th_km1 = theta_m[idx_km1];
        if (thm_coupled) th_km1 /= rho_d[idx_km1];
        if (has_qn) th_km1 /= max(1.0f + q_n[idx_km1], 1.0f);
        n2 += 0.5f * (gravity / max(0.5f * (th0 + th_km1), 200.0f)) * ((th0 - th_km1) / dzw);
    }

    float s2 = 2.0f * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz)
             + (du_dy + dv_dx) * (du_dy + dv_dx)
             + du_dz * du_dz + dv_dz * dv_dz;
    float strain_mag = sqrt(max(s2, 1.0e-12f));

    float cs_lam2_s = cs_lam2_b[k * dz_c_n + col_dz] * strain_mag;

    float ri = max(n2 / max(strain_mag * strain_mag, 1.0e-10f), -50.0f);
    float pr_n = 0.70f;
    float ri_c = 0.25f;
    float g_coef = (1.0f - pr_n) / ri_c;

    float nu_sgs = 0.0f;
    float d_sgs = 0.0f;
    if (ri < 0.0f) {
        nu_sgs = cs_lam2_s * sqrt(1.0f - 16.0f * ri);
        d_sgs  = (cs_lam2_s / pr_n) * sqrt(1.0f - 40.0f * ri);
    } else if (ri < ri_c) {
        float sf = 1.0f - ri / ri_c;
        float stab_fac = sf * sf * sf * sf;
        nu_sgs = cs_lam2_s * stab_fac;
        d_sgs  = (cs_lam2_s / pr_n) * stab_fac * (1.0f - g_coef * ri);
    }

    float nu_bg = 0.001f * (dx * dy) / 10.0f;
    if (nu_max > 0.0f) {
        nu_sgs = min(nu_sgs, max(nu_max - nu_bg, 0.0f));
        d_sgs  = min(d_sgs, nu_max);
    }

    nu_sgs_out[gid] = nu_sgs;
    d_sgs_out[gid] = d_sgs;
}

kernel void crm_sgs_heat_w(
    device const float* rho_d      [[buffer(0)]],
    device const float* u          [[buffer(1)]],
    device const float* v          [[buffer(2)]],
    device const float* w          [[buffer(3)]],
    device const float* theta_m    [[buffer(4)]],
    device const float* nu_sgs     [[buffer(5)]],
    device const float* d_sgs      [[buffer(6)]],
    device float* du_sgs_out       [[buffer(7)]],
    device float* dv_sgs_out       [[buffer(8)]],
    device float* dw_sgs_out       [[buffer(9)]],
    device float* dThm_sgs_out     [[buffer(10)]],
    constant ulong4& u_p0          [[buffer(11)]],
    constant float4& f_p           [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_p0.x) & 0xFFFFu;
    bool thm_coupled = (uint(u_p0.x) & 0x10000u) != 0u;
    uint n_col = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (gid >= nz * M) return;

    uint k = gid / M;
    uint tid = gid - k * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;

    float dx = f_p.x;
    float dy = f_p.y;
    float inv_dx = 1.0f / dx;
    float inv_dy = 1.0f / dy;
    float inv_dx2 = inv_dx * inv_dx;
    float inv_dy2 = inv_dy * inv_dy;
    float nu_bg = 0.001f * (dx * dy) / 10.0f;

    uint base_k = k * M + col * stride_c;
    uint idx_xm1 = base_k + iy * nx + ix_m1;
    uint idx_xp1 = base_k + iy * nx + ix_p1;

    float u0 = u[gid];
    float v0 = v[gid];
    float nu0 = nu_sgs[gid] + nu_bg;
    float nu_xp1 = nu_sgs[idx_xp1] + nu_bg;
    float nu_xm1 = nu_sgs[idx_xm1] + nu_bg;
    float r0  = rho_d[gid];
    float th0 = thm_coupled ? (theta_m[gid] / r0) : theta_m[gid];
    float d0  = d_sgs[gid];

    float du_v = (nu_xp1 * (u[idx_xp1] - u0) - nu0 * (u0 - u[idx_xm1])) * inv_dx2;
    float dv_v = 0.0f;
    float div_fth_y = 0.0f;

    if (ny > 1u) {
        uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
        uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
        uint idx_ym1 = base_k + iy_m1 * nx + ix;
        uint idx_yp1 = base_k + iy_p1 * nx + ix;
        uint idx_yp1_xp1 = base_k + iy_p1 * nx + ix_p1;
        uint idx_yp1_xm1 = base_k + iy_p1 * nx + ix_m1;
        uint idx_ym1_xp1 = base_k + iy_m1 * nx + ix_p1;

        float nu_yp1 = nu_sgs[idx_yp1] + nu_bg;
        float nu_ym1 = nu_sgs[idx_ym1] + nu_bg;
        float nu_xy_pp = 0.25f * (nu0 + nu_xp1 + nu_yp1 + (nu_sgs[idx_yp1_xp1] + nu_bg));
        float nu_xy_mp = 0.25f * (nu_ym1 + (nu_sgs[idx_ym1_xp1] + nu_bg) + nu0 + nu_xp1);
        float nu_xy_pm = 0.25f * (nu_xm1 + nu0 + (nu_sgs[idx_yp1_xm1] + nu_bg) + nu_yp1);

        du_v += (nu_xy_pp * (u[idx_yp1] - u0) - nu_xy_mp * (u0 - u[idx_ym1])) * inv_dy2;
        dv_v = (nu_xy_pp * (v[idx_xp1] - v0) - nu_xy_pm * (v0 - v[idx_xm1])) * inv_dx2
             + (nu_yp1 * (v[idx_yp1] - v0) - nu0 * (v0 - v[idx_ym1])) * inv_dy2;

        if (k == 0u) {
            dw_sgs_out[tid] = 0.0f;
            dw_sgs_out[nz * M + tid] = 0.0f;
        } else {
            float w0 = w[gid];
            float nu_w_0 = 0.5f * (nu_sgs[gid - M] + nu_sgs[gid]) + nu_bg;
            float nu_w_xp1 = 0.5f * (nu_sgs[idx_xp1 - M] + nu_sgs[idx_xp1]) + nu_bg;
            float nu_w_xm1 = 0.5f * (nu_sgs[idx_xm1 - M] + nu_sgs[idx_xm1]) + nu_bg;
            float nu_w_yp1 = 0.5f * (nu_sgs[idx_yp1 - M] + nu_sgs[idx_yp1]) + nu_bg;
            float nu_w_ym1 = 0.5f * (nu_sgs[idx_ym1 - M] + nu_sgs[idx_ym1]) + nu_bg;
            float dw_v = (0.5f * (nu_w_0 + nu_w_xp1) * (w[idx_xp1] - w0) - 0.5f * (nu_w_xm1 + nu_w_0) * (w0 - w[idx_xm1])) * inv_dx2
                       + (0.5f * (nu_w_0 + nu_w_yp1) * (w[idx_yp1] - w0) - 0.5f * (nu_w_ym1 + nu_w_0) * (w0 - w[idx_ym1])) * inv_dy2;
            dw_sgs_out[gid] = dw_v;
        }
        float r_yp1 = rho_d[idx_yp1];
        float r_ym1 = rho_d[idx_ym1];
        float th_yp1 = thm_coupled ? (theta_m[idx_yp1] / r_yp1) : theta_m[idx_yp1];
        float th_ym1 = thm_coupled ? (theta_m[idx_ym1] / r_ym1) : theta_m[idx_ym1];
        float fth_yp = -0.5f * (r0 + r_yp1) * 0.5f * (d0 + d_sgs[idx_yp1]) * (th_yp1 - th0) * inv_dy;
        float fth_ym = -0.5f * (r_ym1 + r0) * 0.5f * (d_sgs[idx_ym1] + d0) * (th0 - th_ym1) * inv_dy;
        div_fth_y = (fth_yp - fth_ym) * inv_dy;
    } else {
        float nu_xy_pp = 0.5f * (nu0 + nu_xp1);
        float nu_xy_pm = 0.5f * (nu_xm1 + nu0);
        dv_v = (nu_xy_pp * (v[idx_xp1] - v0) - nu_xy_pm * (v0 - v[idx_xm1])) * inv_dx2;

        if (k == 0u) {
            dw_sgs_out[tid] = 0.0f;
            dw_sgs_out[nz * M + tid] = 0.0f;
        } else {
            float w0 = w[gid];
            float nu_w_0 = 0.5f * (nu_sgs[gid - M] + nu_sgs[gid]) + nu_bg;
            float nu_w_xp1 = 0.5f * (nu_sgs[idx_xp1 - M] + nu_sgs[idx_xp1]) + nu_bg;
            float nu_w_xm1 = 0.5f * (nu_sgs[idx_xm1 - M] + nu_sgs[idx_xm1]) + nu_bg;
            dw_sgs_out[gid] = (0.5f * (nu_w_0 + nu_w_xp1) * (w[idx_xp1] - w0) - 0.5f * (nu_w_xm1 + nu_w_0) * (w0 - w[idx_xm1])) * inv_dx2;
        }
    }

    du_sgs_out[gid] = du_v;
    dv_sgs_out[gid] = dv_v;

    float r_x1 = rho_d[idx_xp1];
    float r_xm = rho_d[idx_xm1];
    float th_x1 = thm_coupled ? (theta_m[idx_xp1] / r_x1) : theta_m[idx_xp1];
    float th_xm = thm_coupled ? (theta_m[idx_xm1] / r_xm) : theta_m[idx_xm1];
    float d_x1 = d_sgs[idx_xp1];
    float d_xm = d_sgs[idx_xm1];

    float fth_xp = -0.5f * (r0 + r_x1) * 0.5f * (d0 + d_x1) * (th_x1 - th0) * inv_dx;
    float fth_xm = -0.5f * (r_xm + r0) * 0.5f * (d_xm + d0) * (th0 - th_xm) * inv_dx;

    dThm_sgs_out[gid] = -(fth_xp - fth_xm) * inv_dx - div_fth_y;
}

// =========================================================================
// 7. Fused Column-Local Bulk Microphysics & Implicit Sedimentation Kernel
// =========================================================================

inline float mp_esat_w(float T, float e_tr, float t_frz) {
    float tc = max(T, 160.0f) - t_frz;
    return e_tr * exp(17.67f * tc / (tc + 243.50f));
}

inline float mp_esat_i(float T, float e_tr, float t_frz) {
    float ts = max(T, 120.0f);
    return e_tr * exp(21.8745584f * (ts - t_frz) / (ts - 7.66f));
}

inline void mp_qsat_mix(
    float T, float pres, float e_tr, float t_frz, float t_ice, float t_liq, float eps_w,
    thread float& qsat, thread float& dqsat_dT)
{
    float omega = clamp((T - t_ice) / (t_liq - t_ice), 0.0f, 1.0f);
    float ew = mp_esat_w(T, e_tr, t_frz);
    float ei = mp_esat_i(T, e_tr, t_frz);
    float dw = max(pres - ew, 0.05f * pres);
    float di = max(pres - ei, 0.05f * pres);
    float qsw = eps_w * ew / dw;
    float qsi = eps_w * ei / di;
    qsat = omega * qsw + (1.0f - omega) * qsi;

    float t_w = max(T, 160.0f);
    float t_i = max(T, 120.0f);
    float cw = t_w - t_frz + 243.50f;
    float ci = t_i - 7.66f;
    float dew = ew * (17.67f * 243.50f) / (cw * cw);
    float dei = ei * (21.8745584f * (t_frz - 7.66f)) / (ci * ci);
    float dqsw = eps_w * pres * dew / (dw * dw);
    float dqsi = eps_w * pres * dei / (di * di);
    float domega = (T > t_ice && T < t_liq) ? (1.0f / (t_liq - t_ice)) : 0.0f;
    dqsat_dT = omega * dqsw + (1.0f - omega) * dqsi + domega * (qsw - qsi);
}

inline void mp_sat_adj(
    float t_li, float pres, float qn_in,
    float e_tr, float t_frz, float t_ice, float t_liq, float eps_w,
    float lv0, float ls0, float cpd,
    thread float& T_out, thread float& qv_out, thread float& qc_out, thread float& qi_out, thread float& qsat_out)
{
    float qn = max(qn_in, 0.0f);
    float qsat0, dq0;
    mp_qsat_mix(t_li, pres, e_tr, t_frz, t_ice, t_liq, eps_w, qsat0, dq0);
    if (qn <= qsat0) {
        T_out = t_li;
        qv_out = qn;
        qc_out = 0.0f;
        qi_out = 0.0f;
        qsat_out = qsat0;
        return;
    }
    float T = t_li;
    float t_hi = t_li + (ls0 / cpd) * qn;
    for (int it = 0; it < 6; ++it) {
        float qsat, dqsat;
        mp_qsat_mix(T, pres, e_tr, t_frz, t_ice, t_liq, eps_w, qsat, dqsat);
        bool sat_it = qn > qsat;
        float qc_tmp = sat_it ? (qn - qsat) : 0.0f;
        float om = clamp((T - t_ice) / (t_liq - t_ice), 0.0f, 1.0f);
        float leff = om * lv0 + (1.0f - om) * ls0;
        float res = T - t_li - (leff / cpd) * qc_tmp;
        float dl = (T > t_ice && T < t_liq) ? ((lv0 - ls0) / (t_liq - t_ice)) : 0.0f;
        float df = sat_it ? max(1.0f + (leff / cpd) * dqsat - (dl / cpd) * qc_tmp, 1.0f) : 1.0f;
        float step_t = clamp(res / df, -40.0f, 40.0f);
        T = clamp(T - step_t, t_li, t_hi);
    }
    float qsat_f, dq_f;
    mp_qsat_mix(T, pres, e_tr, t_frz, t_ice, t_liq, eps_w, qsat_f, dq_f);
    float qcond = max(qn - qsat_f, 0.0f);
    float om_f = clamp((T - t_ice) / (t_liq - t_ice), 0.0f, 1.0f);
    T_out = T;
    qv_out = qn - qcond;
    qc_out = om_f * qcond;
    qi_out = (1.0f - om_f) * qcond;
    qsat_out = qsat_f;
}

kernel void crm_microphysics_col(
    device const float* rho_d      [[buffer(0)]],
    device const float* theta_m_c  [[buffer(1)]],
    device const float* q_n_in     [[buffer(2)]],
    device const float* q_p_in     [[buffer(3)]],
    device const float* q_v_prev   [[buffer(4)]],
    device const float* dz_c       [[buffer(5)]],
    device float* thm_out          [[buffer(6)]],
    device float* qn_out           [[buffer(7)]],
    device float* qp_out           [[buffer(8)]],
    device float* temp_out         [[buffer(9)]],
    device float* qv_out           [[buffer(10)]],
    device float* qc_out           [[buffer(11)]],
    device float* qi_out           [[buffer(12)]],
    device float* rain_out         [[buffer(13)]],
    device float* snow_out         [[buffer(14)]],
    constant ulong4& u_dim         [[buffer(15)]],  // [nz, n_col, stride_c, dz_cols]
    constant float& dt             [[buffer(16)]],
    device const float* mp         [[buffer(17)]],  // precomputed static constants
    uint m [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint stride_c = uint(u_dim.z);
    uint dz_cols = uint(u_dim.w);
    uint M = n_col * stride_c;
    if (m >= M || nz > 64u) return;

    uint col = m / stride_c;
    uint col_dz = (dz_cols == n_col) ? col : ((dz_cols > 1u) ? (m / max(M / dz_cols, 1u)) : 0u);

    float p_ref     = mp[0];
    float r_d       = mp[1];
    float r_v       = mp[2];
    float cp_d      = mp[3];
    float gamma_d   = mp[4];
    float kappa_d   = mp[5];
    float rv_ov_rd  = mp[6];
    float eps_w     = mp[7];
    float lv0       = mp[8];
    float ls0       = mp[10];
    float e_tr      = mp[11];
    float t_frz     = mp[12];
    float t_tri     = mp[13];
    float t_ice     = mp[14];
    float t_liq     = mp[15];
    float qc_thresh = mp[16];
    float qi_thresh = mp[17];
    float r_auto    = mp[18];
    float r_aggr    = mp[19];
    float vt_ci     = mp[20];
    float t0_p      = mp[21];
    float t00_p     = mp[22];
    float t0_g      = mp[23];
    float t00_g     = mp[24];
    float diff_v    = mp[25];
    float k_th_a    = mp[26];
    float c_r       = mp[27];
    float c_s       = mp[28];
    float c_g       = mp[29];
    float n0_r      = mp[30];
    float n0_s      = mp[31];
    float n0_g      = mp[32];
    float b_r       = mp[33];
    float b_s       = mp[34];
    float b_g       = mp[35];
    float fp_r      = mp[36];
    float fp_s      = mp[37];
    float fp_g      = mp[38];
    float ac_rc     = mp[39];
    float ac_sc     = mp[40];
    float ac_gc     = mp[41];
    float ac_ri     = mp[42];
    float ac_si     = mp[43];
    float ac_gi     = mp[44];
    float aem_r     = mp[45];
    float bem_r     = mp[46];
    float aem_s     = mp[47];
    float bem_s     = mp[48];
    float aem_g     = mp[49];
    float bem_g     = mp[50];
    float n_drop    = mp[51];
    float d_drop    = (n_drop > 0.0f) ? max(0.146f - 0.05964f * log(max(n_drop, 1.0f) / 2000.0f), 0.05f) : 0.0f;

    float eps_small = 1.0e-15f;
    float exp_r = 0.25f * (3.0f + b_r);
    float exp_s = 0.25f * (3.0f + b_s);
    float exp_g = 0.25f * (3.0f + b_g);
    float ev_exp_r = 0.125f * (5.0f + b_r);
    float ev_exp_s = 0.125f * (5.0f + b_s);
    float ev_exp_g = 0.125f * (5.0f + b_g);
    float f_exp_r = 1.0f + 0.25f * b_r;
    float f_exp_s = 1.0f + 0.25f * b_s;
    float f_exp_g = 1.0f + 0.25f * b_g;
    float kg_d = gamma_d * kappa_d;

    float eps_acc_r = pow(eps_small, exp_r);
    float eps_acc_s = pow(eps_small, exp_s);
    float eps_acc_g = pow(eps_small, exp_g);
    float eps_ev_r  = pow(eps_small, ev_exp_r);
    float eps_ev_s  = pow(eps_small, ev_exp_s);
    float eps_ev_g  = pow(eps_small, ev_exp_g);
    float eps_fl_r  = pow(eps_small, f_exp_r);
    float eps_fl_s  = pow(eps_small, f_exp_s);
    float eps_fl_g  = pow(eps_small, f_exp_g);

    float tli_a[64];
    float pres_a[64];
    float exn_a[64];
    float qn_a[64];
    float qp_a[64];
    float qi_a[64];
    float qv_a[64];
    float qc_a[64];
    float temp0_a[64];
    float mass_a[64];
    float ratep_a[64];
    float rho_a[64];
    float omp_a[64];
    uchar unchanged_a[64];
    float omega_p_s0 = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + m;
        float rd = rho_d[idx];
        float thm = theta_m_c[idx];
        float qn = max(q_n_in[idx], 0.0f);
        float qp = max(q_p_in[idx], 0.0f);
        float qvg = min(max(q_v_prev[idx], 0.0f), qn);

        float arg = max(r_d * rd * thm / p_ref, 1.0e-8f);
        float exner = pow(arg, kg_d);
        float pres = p_ref * arg * exner;
        float temp_old = exner * (thm / (1.0f + rv_ov_rd * qvg));
        float q_cond_old = max(qn - qvg, 0.0f);
        float om_n_old = clamp((temp_old - t_ice) / (t_liq - t_ice), 0.0f, 1.0f);
        float t_li = temp_old - (om_n_old * lv0 + (1.0f - om_n_old) * ls0) * q_cond_old / cp_d;

        float temp, qv, qc, qi, qsat_mix;
        mp_sat_adj(t_li, pres, qn, e_tr, t_frz, t_ice, t_liq, eps_w, lv0, ls0, cp_d, temp, qv, qc, qi, qsat_mix);

        float om_p_old = clamp((temp - t00_p) / (t0_p - t00_p), 0.0f, 1.0f);
        float om_g_old = clamp((temp - t00_g) / (t0_g - t00_g), 0.0f, 1.0f);

        float conv_delta = 0.0f;
        float inv_sqrt_rd = rsqrt(max(rd, 0.01f));
        if (qc + qi > 0.0f) {
            float ice_tfac = exp(0.025f * (temp - t_tri));
            float dq_auto;
            if (n_drop > 0.0f) {
                float rho_qc = rd * qc;
                dq_auto = (16.7f * d_drop * rho_qc * rho_qc * qc) / (5.0f * d_drop * rho_qc + 3.6e-5f * n_drop);
            } else {
                dq_auto = r_auto * max(qc - qc_thresh, 0.0f);
            }
            float dq_aggr = r_aggr * ice_tfac * max(qi - qi_thresh, 0.0f);

            float accr_c = 0.0f;
            float accr_i = 0.0f;
            if (qp > 1.0e-12f) {
                float qr = om_p_old * qp;
                float qs = (1.0f - om_p_old) * (1.0f - om_g_old) * qp;
                float qg = (1.0f - om_p_old) * om_g_old * qp;
                float qr_pow = pow(max(rd * qr, 0.0f) + eps_small, exp_r) - eps_acc_r;
                float qs_pow = pow(max(rd * qs, 0.0f) + eps_small, exp_s) - eps_acc_s;
                float qg_pow = pow(max(rd * qg, 0.0f) + eps_small, exp_g) - eps_acc_g;
                accr_c = inv_sqrt_rd * qc * (ac_rc * qr_pow + ac_sc * qs_pow + ac_gc * qg_pow);
                accr_i = inv_sqrt_rd * ice_tfac * qi * (ac_ri * qr_pow + ac_si * qs_pow + ac_gi * qg_pow);
            }
            conv_delta = min((dq_auto + dq_aggr + accr_c + accr_i) * dt, qc + qi);
        }
        float qn_mid = qn - conv_delta;
        float qp_mid = qp + conv_delta;

        float evap_delta = 0.0f;
        float subsat = max(1.0f - qv / max(qsat_mix, 1.0e-8f), 0.0f);
        if (qp_mid > 1.0e-12f && subsat > 0.0f) {
            float ew = mp_esat_w(temp, e_tr, t_frz);
            float ei = mp_esat_i(temp, e_tr, t_frz);
            float ab_liq = (lv0 / (k_th_a * temp)) * (lv0 / (r_v * temp) - 1.0f) + (r_v * temp) / (diff_v * max(ew, 1.0e-3f));
            float ab_ice = (ls0 / (k_th_a * temp)) * (ls0 / (r_v * temp) - 1.0f) + (r_v * temp) / (diff_v * max(ei, 1.0e-4f));

            float qrm = om_p_old * qp_mid;
            float qsm = (1.0f - om_p_old) * (1.0f - om_g_old) * qp_mid;
            float qgm = (1.0f - om_p_old) * om_g_old * qp_mid;

            float rrq = max(rd * qrm, 0.0f);
            float rsq = max(rd * qsm, 0.0f);
            float rgq = max(rd * qgm, 0.0f);
            float rd_m025 = pow(rd, -0.25f);

            float vent_r = aem_r * sqrt(rrq) + bem_r * (pow(rrq + eps_small, ev_exp_r) - eps_ev_r) * rd_m025;
            float vent_s = aem_s * sqrt(rsq) + bem_s * (pow(rsq + eps_small, ev_exp_s) - eps_ev_s) * rd_m025;
            float vent_g = aem_g * sqrt(rgq) + bem_g * (pow(rgq + eps_small, ev_exp_g) - eps_ev_g) * rd_m025;

            float evap_r = (2.0f * 3.14159265f * c_r * n0_r / (rd * ab_liq)) * vent_r * subsat;
            float subl_s = (2.0f * 3.14159265f * c_s * n0_s / (rd * ab_ice)) * vent_s * subsat;
            float subl_g = (2.0f * 3.14159265f * c_g * n0_g / (rd * ab_ice)) * vent_g * subsat;

            float l_wb = om_p_old * lv0 + (1.0f - om_p_old) * ls0;
            float t_wb = max(temp, 150.0f);
            float wb_den = 1.0f + (l_wb * l_wb * qsat_mix) / (cp_d * r_v * t_wb * t_wb);
            float max_evap = min(qp_mid, max(qsat_mix - qv, 0.0f) / wb_den);
            evap_delta = min((evap_r + subl_s + subl_g) * dt, max_evap);
        }

        float qn_after = qn_mid + evap_delta;
        float qp_after = qp_mid - evap_delta;
        float leff_prec = om_p_old * lv0 + (1.0f - om_p_old) * ls0;
        float dt_li_micro = (leff_prec / cp_d) * (conv_delta - evap_delta);
        float t_li_after = t_li + dt_li_micro;

        float rate_p = 0.0f;
        if (qp_after > 1.0e-12f) {
            float qrs = om_p_old * qp_after;
            float qss = (1.0f - om_p_old) * (1.0f - om_g_old) * qp_after;
            float qgs = (1.0f - om_p_old) * om_g_old * qp_after;
            float flux_p0 =
                fp_r * inv_sqrt_rd * (pow(max(rd * qrs, 0.0f) + eps_small, f_exp_r) - eps_fl_r)
                + fp_s * inv_sqrt_rd * (pow(max(rd * qss, 0.0f) + eps_small, f_exp_s) - eps_fl_s)
                + fp_g * inv_sqrt_rd * (pow(max(rd * qgs, 0.0f) + eps_small, f_exp_g) - eps_fl_g);
            rate_p = min(flux_p0 / qp_after, 15.0f * rd);
        }

        if (k == 0u) omega_p_s0 = om_p_old;
        tli_a[k] = t_li_after;
        pres_a[k] = pres;
        exn_a[k] = exner;
        qn_a[k] = qn_after;
        qp_a[k] = qp_after;
        qi_a[k] = qi;
        qv_a[k] = qv;
        qc_a[k] = qc;
        temp0_a[k] = temp;
        unchanged_a[k] = (conv_delta == 0.0f && evap_delta == 0.0f) ? 1u : 0u;
        mass_a[k] = max(rd * dz_c[k * dz_cols + col_dz], 1.0e-4f);
        ratep_a[k] = rate_p;
        rho_a[k] = rd;
        omp_a[k] = om_p_old;
    }

    float qp_above = 0.0f;
    float qi_above = 0.0f;
    float ratep_above = 0.0f;
    float rateqi_above = 0.0f;
    float omp_above = 1.0f;

    for (int k_i = int(nz) - 1; k_i >= 0; --k_i) {
        uint k = uint(k_i);
        float inv_mass = 1.0f / mass_a[k];

        float diag_p = 1.0f + dt * ratep_a[k] * inv_mass;
        float flux_in_p = (k + 1u < nz) ? (ratep_above * qp_above) : 0.0f;
        float du_qp = -dt * inv_mass * flux_in_p;
        float qp_sed = max((qp_a[k] - du_qp) / diag_p, 0.0f);
        float dq_melt_sed = (k + 1u < nz) ? ((omp_a[k] - omp_above) * (dt * flux_in_p * inv_mass)) : 0.0f;
        qp_above = qp_sed;
        ratep_above = ratep_a[k];
        omp_above = omp_a[k];

        float rate_qi = rho_a[k] * vt_ci;
        float diag_qi = 1.0f + dt * rate_qi * inv_mass;
        float du_qi = (k + 1u < nz) ? (-dt * rateqi_above * inv_mass) * qi_above : 0.0f;
        float qi_sed = max((qi_a[k] - du_qi) / diag_qi, 0.0f);
        qi_above = qi_sed;
        rateqi_above = rate_qi;

        if (k == 0u) {
            float p_sfc_tot = ratep_a[0] * qp_sed;
            float flux_qi0 = rate_qi * qi_sed;
            rain_out[m] = omega_p_s0 * (p_sfc_tot + flux_qi0);
            snow_out[m] = (1.0f - omega_p_s0) * (p_sfc_tot + flux_qi0);
            dq_melt_sed += omega_p_s0 * (dt * flux_qi0 * inv_mass);
        }

        float dqn_sed = qi_sed - qi_a[k];
        float qn_final = max(qn_a[k] + dqn_sed, 0.0f);

        float t_new, qv_new, qc_new, qi_new;
        if (unchanged_a[k] != 0u && dqn_sed == 0.0f && dq_melt_sed == 0.0f) {
            t_new = temp0_a[k];
            qv_new = qv_a[k];
            qc_new = qc_a[k];
            qi_new = qi_a[k];
        } else {
            float t_li_final = tli_a[k] - (ls0 / cp_d) * dqn_sed - ((lv0 - ls0) * (-1.0f) / cp_d) * dq_melt_sed;
            float qsat_u;
            mp_sat_adj(t_li_final, pres_a[k], qn_final, e_tr, t_frz, t_ice, t_liq, eps_w, lv0, ls0, cp_d, t_new, qv_new, qc_new, qi_new, qsat_u);
        }

        uint idx = k * M + m;
        thm_out[idx] = (t_new / exn_a[k]) * (1.0f + rv_ov_rd * qv_new);
        qn_out[idx] = qn_final;
        qp_out[idx] = qp_sed;
        temp_out[idx] = t_new;
        qv_out[idx] = qv_new;
        qc_out[idx] = qc_new;
        qi_out[idx] = qi_new;
    }
}

kernel void crm_microphysics_2m_col(
    device const float* rho_d      [[buffer(0)]],
    device const float* theta_m_c  [[buffer(1)]],
    device const float* q_n_in     [[buffer(2)]],
    device const float* q_p_in     [[buffer(3)]],
    device const float* q_v_prev   [[buffer(4)]],
    device const float* n_c_in     [[buffer(5)]],
    device const float* n_i_in     [[buffer(6)]],
    device const float* dz_c       [[buffer(7)]],
    device const float* w_eff_in   [[buffer(8)]],
    device const float* q_dust_in  [[buffer(9)]],
    device const float* sfc_2m     [[buffer(10)]],  // [2, M]: row 0 = is_ocean_f, row 1 = u_sfc
    device float* thm_out          [[buffer(11)]],
    device float* qn_out           [[buffer(12)]],
    device float* qp_out           [[buffer(13)]],
    device float* temp_out         [[buffer(14)]],
    device float* qv_out           [[buffer(15)]],
    device float* qc_out           [[buffer(16)]],
    device float* qi_out           [[buffer(17)]],
    device float* nc_out           [[buffer(18)]],
    device float* ni_out           [[buffer(19)]],
    device float* rain_out         [[buffer(20)]],
    device float* snow_out         [[buffer(21)]],
    device const float* ccn_3d_in  [[buffer(22)]],  // optional [nz, M] 3D CCN [m^-3]
    device const float* inp_bc_in  [[buffer(23)]],  // optional [nz, M] 3D BC INP factor [-]
    constant ulong4& u_dim         [[buffer(24)]],  // [nz, M, dz_cols, flags]
    constant float& dt             [[buffer(25)]],
    device const float* mp         [[buffer(26)]],  // 61 constants
    uint m [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint M = uint(u_dim.y);
    uint dz_cols = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    if (m >= M || nz == 0u || nz > 64u) return;

    bool has_weff = (flags & 1u) != 0u;
    bool has_sfc  = (flags & 2u) != 0u;
    bool has_dust = (flags & 4u) != 0u;
    bool has_ccn_aero = (flags & 8u) != 0u;
    bool has_ccn_3d   = (flags & 16u) != 0u;
    bool has_inp_bc   = (flags & 32u) != 0u;
    uint col_dz = (dz_cols == M) ? m : ((dz_cols > 1u) ? (m / max(M / dz_cols, 1u)) : 0u);

    float p_ref     = mp[0];
    float r_d       = mp[1];
    float r_v       = mp[2];
    float cp_d      = mp[3];
    float gamma_d   = mp[4];
    float kappa_d   = mp[5];
    float rv_ov_rd  = mp[6];
    float eps_w     = mp[7];
    float lv0       = mp[8];
    float ls0       = mp[10];
    float e_tr      = mp[11];
    float t_frz     = mp[12];
    float t_tri     = mp[13];
    float t_ice     = mp[14];
    float t_liq     = mp[15];
    float qi_thresh = mp[17];
    float r_aggr    = mp[19];
    float vt_ci     = mp[20];
    float t0_p      = mp[21];
    float t00_p     = mp[22];
    float t0_g      = mp[23];
    float t00_g     = mp[24];
    float diff_v    = mp[25];
    float k_th_a    = mp[26];
    float c_r       = mp[27];
    float c_s       = mp[28];
    float c_g       = mp[29];
    float n0_r      = mp[30];
    float n0_s      = mp[31];
    float n0_g      = mp[32];
    float b_r       = mp[33];
    float b_s       = mp[34];
    float b_g       = mp[35];
    float fp_r      = mp[36];
    float fp_s      = mp[37];
    float fp_g      = mp[38];
    float ac_rc     = mp[39];
    float ac_sc     = mp[40];
    float ac_gc     = mp[41];
    float ac_ri     = mp[42];
    float ac_si     = mp[43];
    float ac_gi     = mp[44];
    float aem_r     = mp[45];
    float bem_r     = mp[46];
    float aem_s     = mp[47];
    float bem_s     = mp[48];
    float aem_g     = mp[49];
    float bem_g     = mp[50];
    float n_drop_fb = mp[51];
    float ccn_ocn0  = mp[52];
    float ccn_lnd0  = mp[53];
    float ccn_dust  = mp[54];
    float inp_dust  = mp[55];
    float kk00_c    = mp[56];
    float rho_ci    = mp[57];
    float rei_min   = mp[58];
    float rei_max   = mp[59];
    float inp_min   = mp[60];

    float eps_small = 1.0e-15f;
    float exp_r = 0.25f * (3.0f + b_r);
    float exp_s = 0.25f * (3.0f + b_s);
    float exp_g = 0.25f * (3.0f + b_g);
    float ev_exp_r = 0.125f * (5.0f + b_r);
    float ev_exp_s = 0.125f * (5.0f + b_s);
    float ev_exp_g = 0.125f * (5.0f + b_g);
    float f_exp_r = 1.0f + 0.25f * b_r;
    float f_exp_s = 1.0f + 0.25f * b_s;
    float f_exp_g = 1.0f + 0.25f * b_g;
    float kg_d = gamma_d * kappa_d;

    float eps_acc_r = pow(eps_small, exp_r);
    float eps_acc_s = pow(eps_small, exp_s);
    float eps_acc_g = pow(eps_small, exp_g);
    float eps_ev_r  = pow(eps_small, ev_exp_r);
    float eps_ev_s  = pow(eps_small, ev_exp_s);
    float eps_ev_g  = pow(eps_small, ev_exp_g);
    float eps_fl_r  = pow(eps_small, f_exp_r);
    float eps_fl_s  = pow(eps_small, f_exp_s);
    float eps_fl_g  = pow(eps_small, f_exp_g);

    float ccn_base_col = n_drop_fb;
    if (has_sfc) {
        float is_o = sfc_2m[m];
        float u10 = clamp(sfc_2m[M + m], 0.0f, 35.0f);
        float c_ocn = clamp(ccn_ocn0 * exp(0.055f * u10), 30.0f, 140.0f);
        ccn_base_col = (is_o > 0.5f) ? c_ocn : ccn_lnd0;
    }
    if (has_ccn_aero) {
        ccn_base_col = clamp(sfc_2m[2u * M + m] * 1.0e-6f, 0.0f, 5000.0f);
    }

    float tli_a[64];
    float pres_a[64];
    float exn_a[64];
    float qn_a[64];
    float qp_a[64];
    float qi_a[64];
    float nc_a[64];
    float ni_a[64];
    float mass_a[64];
    float ratep_a[64];
    float rateqi_a[64];
    float rho_a[64];
    float omp_a[64];
    float omega_p_s0 = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + m;
        float rd = rho_d[idx];
        float rd_safe = max(rd, 1.0e-3f);
        float thm = theta_m_c[idx];
        float qn = max(q_n_in[idx], 0.0f);
        float qp = max(q_p_in[idx], 0.0f);
        float nc_c = max(n_c_in[idx], 0.0f);
        float ni_c = max(n_i_in[idx], 0.0f);
        float qvg = min(max(q_v_prev[idx], 0.0f), qn);

        float arg = max(r_d * rd * thm / p_ref, 1.0e-8f);
        float exner = pow(arg, kg_d);
        float pres = p_ref * arg * exner;
        float temp_old = exner * (thm / (1.0f + rv_ov_rd * qvg));
        float q_cond_old = max(qn - qvg, 0.0f);
        float om_n_old = clamp((temp_old - t_ice) / (t_liq - t_ice), 0.0f, 1.0f);
        float t_li = temp_old - (om_n_old * lv0 + (1.0f - om_n_old) * ls0) * q_cond_old / cp_d;

        float temp, qv, qc, qi, qsat_mix;
        mp_sat_adj(t_li, pres, qn, e_tr, t_frz, t_ice, t_liq, eps_w, lv0, ls0, cp_d, temp, qv, qc, qi, qsat_mix);

        float om_p_old = clamp((temp - t00_p) / (t0_p - t00_p), 0.0f, 1.0f);
        float om_g_old = clamp((temp - t00_g) / (t0_g - t00_g), 0.0f, 1.0f);

        // Natural CCN & INP activation (no double-counting when ARG00 CCN is active)
        float dust_ug = has_dust ? max(rd * q_dust_in[idx] * 1.0e9f, 0.0f) : 0.0f;
        float n_act_m3;
        if (has_ccn_3d || has_ccn_aero) {
            float n_ccn_arg_cm3 = has_ccn_3d ? clamp(ccn_3d_in[idx] * 1.0e-6f, 0.0f, 5000.0f) : ccn_base_col;
            float w_mod = 1.0f;
            if (has_weff) {
                float wp = clamp(w_eff_in[idx], 0.05f, 20.0f);
                w_mod = clamp(pow(wp / 0.4f, 0.25f), 0.5f, 2.0f);
            }
            n_act_m3 = clamp(n_ccn_arg_cm3 * w_mod, 15.0f, 600.0f) * 1.0e6f;
        } else {
            float n_ccn_cm3 = ccn_base_col + (has_dust ? (ccn_dust * sqrt(dust_ug / 10.0f + 1.0e-6f)) : 0.0f);
            float act_fac = 0.85f;
            if (has_weff) {
                float wp = clamp(w_eff_in[idx], 0.05f, 20.0f);
                act_fac = pow(wp / (wp + 0.35f), 0.45f);
            }
            n_act_m3 = clamp(n_ccn_cm3 * act_fac, 15.0f, 450.0f) * 1.0e6f;
        }

        float dt_sup = clamp(t_frz - temp, 0.0f, 40.0f);
        float inp_enh = 1.0f + (has_dust ? (inp_dust * pow(dust_ug / 10.0f, 0.4f)) : 0.0f) + (has_inp_bc ? clamp(inp_bc_in[idx], 0.0f, 2.0f) : 0.0f);
        float n_het = clamp(5.0f * exp(0.304f * dt_sup) * inp_enh, inp_min, 5.0e5f);
        float hom_f = clamp((238.0f - temp) / 6.0f, 0.0f, 1.0f);
        float n_inp_m3 = clamp((1.0f - hom_f) * n_het + hom_f * 2.0e5f, inp_min, 5.0e5f);

        float nc_act = (qc > 1.0e-7f) ? max(nc_c, n_act_m3 / rd_safe) : 0.0f;
        float ni_act = (qi > 1.0e-8f) ? max(ni_c, n_inp_m3 / rd_safe) : 0.0f;
        float nc_cm3 = clamp(rd_safe * nc_act * 1.0e-6f, 10.0f, 600.0f);

        float liq_sink = 0.0f;
        float ice_sink = 0.0f;
        float inv_sqrt_rd = rsqrt(max(rd, 0.01f));
        if (qc + qi > 0.0f) {
            float ice_tfac = exp(0.025f * (temp - t_tri));
            float dq_auto = (qc > 1.0e-6f) ? (kk00_c * pow(qc, 2.47f) * pow(nc_cm3, -1.79f)) : 0.0f;
            float dq_aggr = r_aggr * ice_tfac * max(qi - qi_thresh, 0.0f);

            float accr_c = 0.0f;
            float accr_i = 0.0f;
            if (qp > 1.0e-12f) {
                float qr = om_p_old * qp;
                float qs = (1.0f - om_p_old) * (1.0f - om_g_old) * qp;
                float qg = (1.0f - om_p_old) * om_g_old * qp;
                float qr_pow = pow(max(rd * qr, 0.0f) + eps_small, exp_r) - eps_acc_r;
                float qs_pow = pow(max(rd * qs, 0.0f) + eps_small, exp_s) - eps_acc_s;
                float qg_pow = pow(max(rd * qg, 0.0f) + eps_small, exp_g) - eps_acc_g;
                accr_c = inv_sqrt_rd * qc * (ac_rc * qr_pow + ac_sc * qs_pow + ac_gc * qg_pow);
                accr_i = inv_sqrt_rd * ice_tfac * qi * (ac_ri * qr_pow + ac_si * qs_pow + ac_gi * qg_pow);
            }
            liq_sink = min((dq_auto + accr_c) * dt, qc);
            ice_sink = min((dq_aggr + accr_i) * dt, qi);
        }
        float conv_delta = liq_sink + ice_sink;
        float nc_mid = (qc > 1.0e-9f) ? nc_act * clamp(1.0f - liq_sink / qc, 0.0f, 1.0f) : 0.0f;
        float ni_mid = (qi > 1.0e-9f) ? ni_act * clamp(1.0f - ice_sink / qi, 0.0f, 1.0f) : 0.0f;

        float qn_mid = qn - conv_delta;
        float qp_mid = qp + conv_delta;

        float evap_delta = 0.0f;
        float subsat = max(1.0f - qv / max(qsat_mix, 1.0e-8f), 0.0f);
        if (qp_mid > 1.0e-12f && subsat > 0.0f) {
            float ew = mp_esat_w(temp, e_tr, t_frz);
            float ei = mp_esat_i(temp, e_tr, t_frz);
            float ab_liq = (lv0 / (k_th_a * temp)) * (lv0 / (r_v * temp) - 1.0f) + (r_v * temp) / (diff_v * max(ew, 1.0e-3f));
            float ab_ice = (ls0 / (k_th_a * temp)) * (ls0 / (r_v * temp) - 1.0f) + (r_v * temp) / (diff_v * max(ei, 1.0e-4f));

            float qrm = om_p_old * qp_mid;
            float qsm = (1.0f - om_p_old) * (1.0f - om_g_old) * qp_mid;
            float qgm = (1.0f - om_p_old) * om_g_old * qp_mid;

            float rrq = max(rd * qrm, 0.0f);
            float rsq = max(rd * qsm, 0.0f);
            float rgq = max(rd * qgm, 0.0f);
            float rd_m025 = pow(max(rd, 0.01f), -0.25f);

            float vent_r = aem_r * sqrt(rrq) + bem_r * (pow(rrq + eps_small, ev_exp_r) - eps_ev_r) * rd_m025;
            float vent_s = aem_s * sqrt(rsq) + bem_s * (pow(rsq + eps_small, ev_exp_s) - eps_ev_s) * rd_m025;
            float vent_g = aem_g * sqrt(rgq) + bem_g * (pow(rgq + eps_small, ev_exp_g) - eps_ev_g) * rd_m025;

            float evap_r = (2.0f * 3.14159265f * c_r * n0_r / (rd_safe * ab_liq)) * vent_r * subsat;
            float subl_s = (2.0f * 3.14159265f * c_s * n0_s / (rd_safe * ab_ice)) * vent_s * subsat;
            float subl_g = (2.0f * 3.14159265f * c_g * n0_g / (rd_safe * ab_ice)) * vent_g * subsat;

            float l_wb = om_p_old * lv0 + (1.0f - om_p_old) * ls0;
            float t_wb = max(temp, 150.0f);
            float wb_den = 1.0f + (l_wb * l_wb * qsat_mix) / (cp_d * r_v * t_wb * t_wb);
            float max_evap = min(qp_mid, max(qsat_mix - qv, 0.0f) / wb_den);
            evap_delta = min((evap_r + subl_s + subl_g) * dt, max_evap);
        }

        float qn_after = qn_mid + evap_delta;
        float qp_after = qp_mid - evap_delta;
        float leff_prec = om_p_old * lv0 + (1.0f - om_p_old) * ls0;
        float t_li_after = t_li + (leff_prec / cp_d) * (conv_delta - evap_delta);

        float rate_p = 0.0f;
        if (qp_after > 1.0e-12f) {
            float qrs = om_p_old * qp_after;
            float qss = (1.0f - om_p_old) * (1.0f - om_g_old) * qp_after;
            float qgs = (1.0f - om_p_old) * om_g_old * qp_after;
            float flux_p0 =
                fp_r * inv_sqrt_rd * (pow(max(rd * qrs, 0.0f) + eps_small, f_exp_r) - eps_fl_r)
                + fp_s * inv_sqrt_rd * (pow(max(rd * qss, 0.0f) + eps_small, f_exp_s) - eps_fl_s)
                + fp_g * inv_sqrt_rd * (pow(max(rd * qgs, 0.0f) + eps_small, f_exp_g) - eps_fl_g);
            rate_p = min(flux_p0 / qp_after, 15.0f * rd);
        }

        // Size-aware ice terminal velocity
        float re_i = 48.0f;
        if (qi > 1.0e-8f && ni_mid > 10.0f) {
            float den_i = (4.1887902f * rho_ci) * ni_mid;
            re_i = clamp(1.15f * pow(qi / den_i, 0.33333334f) * 1.0e6f, rei_min, rei_max);
        }
        float vt_ice_eff = clamp(vt_ci * (re_i / 48.0f), 0.04f, 1.0f);

        if (k == 0u) omega_p_s0 = om_p_old;
        tli_a[k] = t_li_after;
        pres_a[k] = pres;
        exn_a[k] = exner;
        qn_a[k] = qn_after;
        qp_a[k] = qp_after;
        qi_a[k] = qi;
        nc_a[k] = nc_mid;
        ni_a[k] = ni_mid;
        mass_a[k] = max(rd * dz_c[k * dz_cols + col_dz], 1.0e-4f);
        ratep_a[k] = rate_p;
        rateqi_a[k] = rd * vt_ice_eff;
        rho_a[k] = rd_safe;
        omp_a[k] = om_p_old;
    }

    float qp_above = 0.0f;
    float qi_above = 0.0f;
    float ni_above = 0.0f;
    float ratep_above = 0.0f;
    float rateqi_above = 0.0f;
    float omp_above = 1.0f;

    for (int k_i = int(nz) - 1; k_i >= 0; --k_i) {
        uint k = uint(k_i);
        float inv_mass = 1.0f / mass_a[k];

        float diag_p = 1.0f + dt * ratep_a[k] * inv_mass;
        float flux_in_p = (k + 1u < nz) ? (ratep_above * qp_above) : 0.0f;
        float du_qp = -dt * inv_mass * flux_in_p;
        float qp_sed = max((qp_a[k] - du_qp) / diag_p, 0.0f);
        float dq_melt_sed = (k + 1u < nz) ? ((omp_a[k] - omp_above) * (dt * flux_in_p * inv_mass)) : 0.0f;
        qp_above = qp_sed;
        ratep_above = ratep_a[k];
        omp_above = omp_a[k];

        float rqi = rateqi_a[k];
        float diag_qi = 1.0f + dt * rqi * inv_mass;
        float du_qi = (k + 1u < nz) ? (-dt * rateqi_above * inv_mass) * qi_above : 0.0f;
        float du_ni = (k + 1u < nz) ? (-dt * rateqi_above * inv_mass) * ni_above : 0.0f;
        float qi_sed = max((qi_a[k] - du_qi) / diag_qi, 0.0f);
        float ni_sed = max((ni_a[k] - du_ni) / diag_qi, 0.0f);
        qi_above = qi_sed;
        ni_above = ni_sed;
        rateqi_above = rqi;

        if (k == 0u) {
            float p_sfc_tot = ratep_a[0] * qp_sed;
            float flux_qi0 = rqi * qi_sed;
            rain_out[m] = omega_p_s0 * (p_sfc_tot + flux_qi0);
            snow_out[m] = (1.0f - omega_p_s0) * (p_sfc_tot + flux_qi0);
            dq_melt_sed += omega_p_s0 * (dt * flux_qi0 * inv_mass);
        }

        float dqn_sed = qi_sed - qi_a[k];
        float qn_final = max(qn_a[k] + dqn_sed, 0.0f);
        float t_li_final = tli_a[k] - (ls0 / cp_d) * dqn_sed - ((ls0 - lv0) / cp_d) * dq_melt_sed;
        float t_new, qv_new, qc_new, qi_new, qsat_u;
        mp_sat_adj(t_li_final, pres_a[k], qn_final, e_tr, t_frz, t_ice, t_liq, eps_w, lv0, ls0, cp_d, t_new, qv_new, qc_new, qi_new, qsat_u);

        float rd_s = rho_a[k];
        uint idx = k * M + m;
        thm_out[idx] = (t_new / exn_a[k]) * (1.0f + rv_ov_rd * qv_new);
        qn_out[idx] = qn_final;
        qp_out[idx] = qp_sed;
        temp_out[idx] = t_new;
        qv_out[idx] = qv_new;
        qc_out[idx] = qc_new;
        qi_out[idx] = qi_new;
        nc_out[idx] = (qc_new > 1.0e-7f) ? clamp(nc_a[k], 10.0e6f / rd_s, 600.0e6f / rd_s) : 0.0f;
        ni_out[idx] = (qi_new > 1.0e-8f) ? clamp(ni_sed, inp_min / rd_s, 5.0e5f / rd_s) : 0.0f;
    }
}

// =========================================================================
// 8. Global SCVT Fast Acoustic-HEVI Sub-Step Kernels
// =========================================================================

kernel void scvt_slope_top_cell(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* esign      [[buffer(1)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(2)]],   // [nz-1, N_edges]
    device float* k_slope_top      [[buffer(3)]],   // [N_cells]
    constant ulong4& u_p           [[buffer(4)]],   // [nz, N_cells, N_edges, 0]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    if (c >= n_cells || nz < 2u || nz > 128u) return;

    uint e_id[6];
    uint active_d = 0u;
    for (uint d = 0u; d < 6u; ++d) {
        if (esign[c * 6u + d] != 0.0f) {
            e_id[active_d++] = uint(eoc[c * 6u + d]);
        }
    }
    int top_m = 0;
    for (uint m = 0u; m + 1u < nz; ++m) {
        uint eb = m * n_edges;
        bool nz_sl = false;
        for (uint d = 0u; d < active_d; ++d) {
            if (zw_slope_e[eb + e_id[d]] != 0.0f) {
                nz_sl = true;
                break;
            }
        }
        if (nz_sl) top_m = int(m + 1u);
    }
    k_slope_top[c] = float(top_m);
}

kernel void scvt_fast_edge(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const float4* edge_c4   [[buffer(2)]],   // [nz, N_edges]: (fz_avg/(rtot*dc), fz_dif/(rtot*dc), m_edge, thm_e)
    device const float* tend_u_sl  [[buffer(3)]],   // [nz, N_edges]
    device const float* sponge_c   [[buffer(4)]],   // [nz]
    device const float* p_cell     [[buffer(5)]],   // [nz, N_cells]
    device const float* u_c        [[buffer(6)]],   // [nz, N_edges]
    device float* u_n              [[buffer(7)]],   // [nz, N_edges]
    device float2* uh_fTh          [[buffer(8)]],   // [nz, N_edges] float2(uh, fTh)
    device float* uh_accum         [[buffer(9)]],   // [nz, N_edges]
    constant ulong4& u_p           [[buffer(10)]],  // [nz, N_cells, N_edges, accum]
    constant float4& f_p           [[buffer(11)]],  // [dt_ac, beta_hevi, gravity, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint accum = uint(u_p.w);
    if (gid >= nz * n_edges) return;

    uint k = gid / n_edges;
    uint e = gid - k * n_edges;
    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    uint cbase = k * n_cells;
    float p0 = p_cell[cbase + c0];
    float p1 = p_cell[cbase + c1];
    float4 ec = edge_c4[gid];
    // Symmetric-difference PGF: -(fz_avg*(p1 - p0) + fz_dif*0.5*(p1 + p0)) / (rtot_e * dc_e)
    float pgf = -fma(ec.x, (p1 - p0), ec.y * (0.5f * (p1 + p0)));

    float dt_ac = f_p.x;
    float u0 = u_c[gid];
    float inv_sp = 1.0f / (1.0f + dt_ac * sponge_c[k]);
    float un = (u0 + dt_ac * (tend_u_sl[gid] + pgf)) * inv_sp;
    float uh = ec.z * (1.10f * un - 0.10f * u0);

    u_n[gid] = un;
    uh_fTh[gid] = float2(uh, uh * ec.w);
    if (accum != 0u) {
        uh_accum[gid] += uh;
    }
}

kernel void scvt_fast_edge_k4(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const float4* edge_c4   [[buffer(2)]],   // [nz, N_edges]
    device const float* tend_u_sl  [[buffer(3)]],   // [nz, N_edges]
    device const float* sponge_c   [[buffer(4)]],   // [nz]
    device const float* p_cell     [[buffer(5)]],   // [nz, N_cells]
    device const float* u_c        [[buffer(6)]],   // [nz, N_edges]
    device float* u_n              [[buffer(7)]],   // [nz, N_edges]
    device float2* uh_fTh          [[buffer(8)]],   // [nz, N_edges] float2(uh, fTh)
    device float* uh_accum         [[buffer(9)]],   // [nz, N_edges]
    constant ulong4& u_p           [[buffer(10)]],  // [nz, N_cells, N_edges, accum]
    constant float4& f_p           [[buffer(11)]],  // [dt_ac, beta_hevi, gravity, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint accum = uint(u_p.w);
    uint n_kz = (nz + 3u) >> 2u;
    if (gid >= n_kz * n_edges) return;

    uint kz = gid / n_edges;
    uint e = gid - kz * n_edges;
    uint k0 = kz << 2u;
    uint k1 = min(nz, k0 + 4u);
    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    float dt_ac = f_p.x;

    AOBA_UNROLL
    for (uint s = 0u; s < 4u; ++s) {
        uint k = k0 + s;
        if (k < k1) {
            uint egid = k * n_edges + e;
            uint cbase = k * n_cells;
            float p0 = p_cell[cbase + c0];
            float p1 = p_cell[cbase + c1];
            float4 ec = edge_c4[egid];
            float pgf = -fma(ec.x, (p1 - p0), ec.y * (0.5f * (p1 + p0)));
            float u0 = u_c[egid];
            float inv_sp = 1.0f / (1.0f + dt_ac * sponge_c[k]);
            float un = (u0 + dt_ac * (tend_u_sl[egid] + pgf)) * inv_sp;
            float uh = ec.z * (1.10f * un - 0.10f * u0);
            u_n[egid] = un;
            uh_fTh[egid] = float2(uh, uh * ec.w);
            if (accum != 0u) {
                uh_accum[egid] += uh;
            }
        }
    }
}

kernel void scvt_fast_edge_k8(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const float4* edge_c4   [[buffer(2)]],   // [nz, N_edges]
    device const float* tend_u_sl  [[buffer(3)]],   // [nz, N_edges]
    device const float* sponge_c   [[buffer(4)]],   // [nz]
    device const float* p_cell     [[buffer(5)]],   // [nz, N_cells]
    device const float* u_c        [[buffer(6)]],   // [nz, N_edges]
    device float* u_n              [[buffer(7)]],   // [nz, N_edges]
    device float2* uh_fTh          [[buffer(8)]],   // [nz, N_edges] float2(uh, fTh)
    device float* uh_accum         [[buffer(9)]],   // [nz, N_edges]
    constant ulong4& u_p           [[buffer(10)]],  // [nz, N_cells, N_edges, accum]
    constant float4& f_p           [[buffer(11)]],  // [dt_ac, beta_hevi, gravity, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint accum = uint(u_p.w);
    uint n_kz = (nz + 7u) >> 3u;
    if (gid >= n_kz * n_edges) return;

    uint kz = gid / n_edges;
    uint e = gid - kz * n_edges;
    uint k0 = kz << 3u;
    uint k1 = min(nz, k0 + 8u);
    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    float dt_ac = f_p.x;

    AOBA_UNROLL
    for (uint s = 0u; s < 8u; ++s) {
        uint k = k0 + s;
        if (k < k1) {
            uint egid = k * n_edges + e;
            uint cbase = k * n_cells;
            float p0 = p_cell[cbase + c0];
            float p1 = p_cell[cbase + c1];
            float4 ec = edge_c4[egid];
            float pgf = -fma(ec.x, (p1 - p0), ec.y * (0.5f * (p1 + p0)));
            float u0 = u_c[egid];
            float inv_sp = 1.0f / (1.0f + dt_ac * sponge_c[k]);
            float un = (u0 + dt_ac * (tend_u_sl[egid] + pgf)) * inv_sp;
            float uh = ec.z * (1.10f * un - 0.10f * u0);
            u_n[egid] = un;
            uh_fTh[egid] = float2(uh, uh * ec.w);
            if (accum != 0u) {
                uh_accum[egid] += uh;
            }
        }
    }
}

kernel void scvt_pack_fast_edge_fp16(
    device const int* c0_arr      [[buffer(0)]],
    device const int* c1_arr      [[buffer(1)]],
    device const float4* edge_c4  [[buffer(2)]],
    device const float4* cell_c4  [[buffer(3)]],
    device const float* tend_u_sl [[buffer(4)]],
    device const float* p_init    [[buffer(5)]],
    device float* edge_h4_buf     [[buffer(6)]],
    device float* au0_h_buf       [[buffer(7)]],
    device float* dp_h_buf        [[buffer(8)]],
    device float* edge_sc_buf     [[buffer(9)]],
    constant ulong4& u_p          [[buffer(10)]], // [nz, n_cells, n_edges, 0]
    uint lid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint k = tg_id;
    if (k >= nz || lid >= 256u) return;

    uint ebase = k * n_edges;
    uint cbase = k * n_cells;
    float mx_x = 0.0f;
    float mx_y = 0.0f;
    float mx_z = 0.0f;
    float mx_w = 0.0f;
    float mx_au = 0.0f;
    for (uint e = lid; e < n_edges; e += 256u) {
        uint egid = ebase + e;
        float4 ec = edge_c4[egid];
        float ps0 = cell_c4[cbase + uint(c0_arr[e])].x;
        float ps1 = cell_c4[cbase + uint(c1_arr[e])].x;
        float au0 = tend_u_sl[egid] - fma(ec.x, (ps1 - ps0), ec.y * (0.5f * (ps1 + ps0)));
        mx_x = max(mx_x, isfinite(ec.x) ? min(fabs(ec.x), 1.0e30f) : 0.0f);
        mx_y = max(mx_y, isfinite(ec.y) ? min(fabs(ec.y), 1.0e30f) : 0.0f);
        mx_z = max(mx_z, isfinite(ec.z) ? min(fabs(ec.z), 1.0e30f) : 0.0f);
        mx_w = max(mx_w, isfinite(ec.w) ? min(fabs(ec.w), 1.0e30f) : 0.0f);
        mx_au = max(mx_au, isfinite(au0) ? min(fabs(au0), 1.0e30f) : 0.0f);
    }

    threadgroup float sm_mx[1280];
    sm_mx[lid] = mx_x;
    sm_mx[256u + lid] = mx_y;
    sm_mx[512u + lid] = mx_z;
    sm_mx[768u + lid] = mx_w;
    sm_mx[1024u + lid] = mx_au;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sm_mx[lid] = max(sm_mx[lid], sm_mx[lid + s]);
            sm_mx[256u + lid] = max(sm_mx[256u + lid], sm_mx[256u + lid + s]);
            sm_mx[512u + lid] = max(sm_mx[512u + lid], sm_mx[512u + lid + s]);
            sm_mx[768u + lid] = max(sm_mx[768u + lid], sm_mx[768u + lid + s]);
            sm_mx[1024u + lid] = max(sm_mx[1024u + lid], sm_mx[1024u + lid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float sc_x = max(sm_mx[0] * (1.0f / 16384.0f), 1.0e-20f);
    float sc_y = max(sm_mx[256] * (1.0f / 16384.0f), 1.0e-20f);
    float sc_z = max(sm_mx[512] * (1.0f / 16384.0f), 1.0e-20f);
    float sc_w = max(sm_mx[768] * (1.0f / 16384.0f), 1.0e-20f);
    float sc_au = max(sm_mx[1024] * (1.0f / 16384.0f), 1.0e-12f);
    float dp_sc = max(cell_c4[cbase].x * 1.0e-3f, 1.0e-5f);
    if (lid == 0u) {
        uint sc_off = k * 8u;
        edge_sc_buf[sc_off + 0u] = sc_x;
        edge_sc_buf[sc_off + 1u] = sc_y;
        edge_sc_buf[sc_off + 2u] = sc_z;
        edge_sc_buf[sc_off + 3u] = sc_w;
        edge_sc_buf[sc_off + 4u] = sc_au;
        edge_sc_buf[sc_off + 5u] = dp_sc;
    }

    float inv_x = 1.0f / sc_x;
    float inv_y = 1.0f / sc_y;
    float inv_z = 1.0f / sc_z;
    float inv_w = 1.0f / sc_w;
    float inv_au = 1.0f / sc_au;
    float inv_dp = 1.0f / dp_sc;
    for (uint e = lid; e < n_edges; e += 256u) {
        uint egid = ebase + e;
        float4 ec = edge_c4[egid];
        float ps0 = cell_c4[cbase + uint(c0_arr[e])].x;
        float ps1 = cell_c4[cbase + uint(c1_arr[e])].x;
        float au0 = tend_u_sl[egid] - fma(ec.x, (ps1 - ps0), ec.y * (0.5f * (ps1 + ps0)));
        ((device uint2*)edge_h4_buf)[egid] = pack_h4(ec.x * inv_x, ec.y * inv_y, ec.z * inv_z, ec.w * inv_w);
        ((device half*)au0_h_buf)[egid] = f2h(au0 * inv_au);
    }
    for (uint c = lid; c < n_cells; c += 256u) {
        uint cidx = cbase + c;
        ((device half*)dp_h_buf)[cidx] = f2h((p_init[cidx] - cell_c4[cidx].x) * inv_dp);
    }
}

kernel void scvt_pack_fast_edge_fp16_red(
    device const int* c0_arr      [[buffer(0)]],
    device const int* c1_arr      [[buffer(1)]],
    device const float4* edge_c4  [[buffer(2)]],
    device const float4* cell_c4  [[buffer(3)]],
    device const float* tend_u_sl [[buffer(4)]],
    device float* edge_sc_buf     [[buffer(5)]],
    constant ulong4& u_p          [[buffer(6)]], // [nz, n_cells, n_edges, 0]
    uint lid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint k = tg_id >> 3u;
    uint ch = tg_id & 7u;
    if (k >= nz || lid >= 256u) return;

    uint ebase = k * n_edges;
    uint cbase = k * n_cells;
    uint chunk_e = (n_edges + 7u) >> 3u;
    uint e0 = ch * chunk_e;
    uint e1 = min(e0 + chunk_e, n_edges);

    float mx_x = 0.0f;
    float mx_y = 0.0f;
    float mx_z = 0.0f;
    float mx_w = 0.0f;
    float mx_au = 0.0f;
    for (uint e = e0 + lid; e < e1; e += 256u) {
        uint egid = ebase + e;
        float4 ec = edge_c4[egid];
        float ps0 = cell_c4[cbase + uint(c0_arr[e])].x;
        float ps1 = cell_c4[cbase + uint(c1_arr[e])].x;
        float au0 = tend_u_sl[egid] - fma(ec.x, (ps1 - ps0), ec.y * (0.5f * (ps1 + ps0)));
        mx_x = max(mx_x, isfinite(ec.x) ? min(fabs(ec.x), 1.0e30f) : 0.0f);
        mx_y = max(mx_y, isfinite(ec.y) ? min(fabs(ec.y), 1.0e30f) : 0.0f);
        mx_z = max(mx_z, isfinite(ec.z) ? min(fabs(ec.z), 1.0e30f) : 0.0f);
        mx_w = max(mx_w, isfinite(ec.w) ? min(fabs(ec.w), 1.0e30f) : 0.0f);
        mx_au = max(mx_au, isfinite(au0) ? min(fabs(au0), 1.0e30f) : 0.0f);
    }

    threadgroup float sm_mx[1280];
    sm_mx[lid] = mx_x;
    sm_mx[256u + lid] = mx_y;
    sm_mx[512u + lid] = mx_z;
    sm_mx[768u + lid] = mx_w;
    sm_mx[1024u + lid] = mx_au;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sm_mx[lid] = max(sm_mx[lid], sm_mx[lid + s]);
            sm_mx[256u + lid] = max(sm_mx[256u + lid], sm_mx[256u + lid + s]);
            sm_mx[512u + lid] = max(sm_mx[512u + lid], sm_mx[512u + lid + s]);
            sm_mx[768u + lid] = max(sm_mx[768u + lid], sm_mx[768u + lid + s]);
            sm_mx[1024u + lid] = max(sm_mx[1024u + lid], sm_mx[1024u + lid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        uint poff = nz * 8u + (k * 8u + ch) * 5u;
        edge_sc_buf[poff + 0u] = sm_mx[0];
        edge_sc_buf[poff + 1u] = sm_mx[256];
        edge_sc_buf[poff + 2u] = sm_mx[512];
        edge_sc_buf[poff + 3u] = sm_mx[768];
        edge_sc_buf[poff + 4u] = sm_mx[1024];
    }
}

kernel void scvt_pack_fast_edge_fp16_pack(
    device const int* c0_arr      [[buffer(0)]],
    device const int* c1_arr      [[buffer(1)]],
    device const float4* edge_c4  [[buffer(2)]],
    device const float4* cell_c4  [[buffer(3)]],
    device const float* tend_u_sl [[buffer(4)]],
    device const float* p_init    [[buffer(5)]],
    device float* edge_h4_buf     [[buffer(6)]],
    device float* au0_h_buf       [[buffer(7)]],
    device float* dp_h_buf        [[buffer(8)]],
    device float* edge_sc_buf     [[buffer(9)]],
    constant ulong4& u_p          [[buffer(10)]], // [nz, n_cells, n_edges, 0]
    uint lid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint k = tg_id >> 4u;
    uint ch = tg_id & 15u;
    if (k >= nz || lid >= 256u) return;

    float mx_x = 0.0f;
    float mx_y = 0.0f;
    float mx_z = 0.0f;
    float mx_w = 0.0f;
    float mx_au = 0.0f;
    uint pbase = nz * 8u + k * 40u;
    for (uint p = 0u; p < 8u; ++p) {
        uint poff = pbase + p * 5u;
        mx_x = max(mx_x, edge_sc_buf[poff + 0u]);
        mx_y = max(mx_y, edge_sc_buf[poff + 1u]);
        mx_z = max(mx_z, edge_sc_buf[poff + 2u]);
        mx_w = max(mx_w, edge_sc_buf[poff + 3u]);
        mx_au = max(mx_au, edge_sc_buf[poff + 4u]);
    }

    uint cbase = k * n_cells;
    float sc_x = max(mx_x * (1.0f / 16384.0f), 1.0e-20f);
    float sc_y = max(mx_y * (1.0f / 16384.0f), 1.0e-20f);
    float sc_z = max(mx_z * (1.0f / 16384.0f), 1.0e-20f);
    float sc_w = max(mx_w * (1.0f / 16384.0f), 1.0e-20f);
    float sc_au = max(mx_au * (1.0f / 16384.0f), 1.0e-12f);
    float dp_sc = max(cell_c4[cbase].x * 1.0e-3f, 1.0e-5f);
    if (ch == 0u && lid == 0u) {
        uint sc_off = k * 8u;
        edge_sc_buf[sc_off + 0u] = sc_x;
        edge_sc_buf[sc_off + 1u] = sc_y;
        edge_sc_buf[sc_off + 2u] = sc_z;
        edge_sc_buf[sc_off + 3u] = sc_w;
        edge_sc_buf[sc_off + 4u] = sc_au;
        edge_sc_buf[sc_off + 5u] = dp_sc;
    }

    float inv_x = 1.0f / sc_x;
    float inv_y = 1.0f / sc_y;
    float inv_z = 1.0f / sc_z;
    float inv_w = 1.0f / sc_w;
    float inv_au = 1.0f / sc_au;
    float inv_dp = 1.0f / dp_sc;

    uint ebase = k * n_edges;
    uint chunk_e = (n_edges + 15u) >> 4u;
    uint e0 = ch * chunk_e;
    uint e1 = min(e0 + chunk_e, n_edges);
    for (uint e = e0 + lid; e < e1; e += 256u) {
        uint egid = ebase + e;
        float4 ec = edge_c4[egid];
        float ps0 = cell_c4[cbase + uint(c0_arr[e])].x;
        float ps1 = cell_c4[cbase + uint(c1_arr[e])].x;
        float au0 = tend_u_sl[egid] - fma(ec.x, (ps1 - ps0), ec.y * (0.5f * (ps1 + ps0)));
        ((device uint2*)edge_h4_buf)[egid] = pack_h4(ec.x * inv_x, ec.y * inv_y, ec.z * inv_z, ec.w * inv_w);
        ((device half*)au0_h_buf)[egid] = f2h(au0 * inv_au);
    }

    uint chunk_c = (n_cells + 15u) >> 4u;
    uint c0_i = ch * chunk_c;
    uint c1_i = min(c0_i + chunk_c, n_cells);
    for (uint c = c0_i + lid; c < c1_i; c += 256u) {
        uint cidx = cbase + c;
        ((device half*)dp_h_buf)[cidx] = f2h((p_init[cidx] - cell_c4[cidx].x) * inv_dp);
    }
}

kernel void scvt_fast_edge_k8_fp16(
    device const int* c0_arr      [[buffer(0)]],
    device const int* c1_arr      [[buffer(1)]],
    device const float* edge_h4_b [[buffer(2)]],
    device const float* au0_h_b   [[buffer(3)]],
    device const float* sponge_c  [[buffer(4)]],
    device const float* dp_h_b    [[buffer(5)]],
    device const float* u_c       [[buffer(6)]],
    device float* u_n             [[buffer(7)]],
    device float2* uh_fTh         [[buffer(8)]],
    device float* uh_accum        [[buffer(9)]],
    device const float* edge_sc   [[buffer(10)]],
    constant ulong4& u_p          [[buffer(11)]],
    constant float4& f_p          [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    uint accum = uint(u_p.w);
    uint n_kz = (nz + 7u) >> 3u;
    if (gid >= n_kz * n_edges) return;

    uint kz = gid / n_edges;
    uint e = gid - kz * n_edges;
    uint k0 = kz << 3u;
    uint k1 = min(nz, k0 + 8u);
    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    float dt_ac = f_p.x;

    AOBA_UNROLL
    for (uint s = 0u; s < 8u; ++s) {
        uint k = k0 + s;
        if (k < k1) {
            uint egid = k * n_edges + e;
            uint cbase = k * n_cells;
            uint sc_off = k * 8u;
            float sc_x = edge_sc[sc_off + 0u];
            float sc_y = edge_sc[sc_off + 1u];
            float sc_z = edge_sc[sc_off + 2u];
            float sc_w = edge_sc[sc_off + 3u];
            float sc_au = edge_sc[sc_off + 4u];
            float dp_sc = edge_sc[sc_off + 5u];
            float dp0 = h2f(((device const half*)dp_h_b)[cbase + c0]) * dp_sc;
            float dp1 = h2f(((device const half*)dp_h_b)[cbase + c1]) * dp_sc;
            float4 ec = unpack_h4(((device const uint2*)edge_h4_b)[egid]);
            float au0 = h2f(((device const half*)au0_h_b)[egid]) * sc_au;
            float pgf = -fma(ec.x * sc_x, (dp1 - dp0), (ec.y * sc_y) * (0.5f * (dp1 + dp0)));
            float u0 = u_c[egid];
            float inv_sp = 1.0f / (1.0f + dt_ac * sponge_c[k]);
            float un = (u0 + dt_ac * (au0 + pgf)) * inv_sp;
            float uh = (ec.z * sc_z) * (1.10f * un - 0.10f * u0);
            u_n[egid] = un;
            uh_fTh[egid] = float2(uh, uh * (ec.w * sc_w));
            if (accum != 0u) {
                uh_accum[egid] += uh;
            }
        }
    }
}

#define AOBA_SCVT_FAST_CELL_HEVI_BODY(MAX_NZ, HEVI_MD, HEVI_TD, HEVI_DP_DECL, HEVI_DP) \
    uint nz = uint(u_p.x); \
    uint n_cells = uint(u_p.y); \
    uint n_edges = uint(u_p.z); \
    uint flags = uint(u_p.w); \
    uint accum = flags & 1u; \
    bool write_p = ((flags >> 1u) & 1u) != 0u; \
    bool write_dp_fp16 = ((flags >> 2u) & 1u) != 0u; \
    if (c >= n_cells || nz < 2u || nz > (MAX_NZ)) return; \
    uint n_int = nz - 1u; \
    float dt_ac = f_p.x; \
    float beta = f_p.y; \
    uint k_top = uint(max(int(k_slope_top[c] + 0.5f), 0)); \
    uint e_id[6]; \
    float div_w[6]; \
    float uz_w[6]; \
    for (uint d = 0u; d < 6u; ++d) { \
        e_id[d] = uint(eoc[c * 6u + d]); \
        div_w[d] = div_w_in[c * 6u + d]; \
        uz_w[d] = (k_top > 0u) ? uz_w_in[c * 6u + d] : 0.0f; \
    } \
    HEVI_DP_DECL; \
    float m_0   = m_c[c]; \
    float T_0   = Thm_c[c]; \
    float m_p1  = (nz > 1u) ? m_c[n_cells + c] : m_0; \
    float T_p1  = (nz > 1u) ? Thm_c[n_cells + c] : T_0; \
    float m_p2  = (nz > 2u) ? m_c[2u * n_cells + c] : m_p1; \
    float T_p2  = (nz > 2u) ? Thm_c[2u * n_cells + c] : T_p1; \
    float th_0  = T_0 / max(m_0, 1.0e-5f); \
    float th_p1 = T_p1 / max(m_p1, 1.0e-5f); \
    float th_p2 = T_p2 / max(m_p2, 1.0e-5f); \
    float th_m1 = th_0; \
    float om_dn = 0.0f; \
    float thw_dn = 0.0f; \
    float uz_next_dn = 0.0f; \
    float uz_old_dn = 0.0f; \
    float4 ha_dn = float4(0.0f); \
    float p_blend_prev = 0.0f; \
    float rtot_blend_prev = 0.0f; \
    float d_prev = 0.0f; \
    float u_prev_e[6]; \
    float w0_sfc = 0.0f; \
    if (k_top > 0u) { \
        for (uint d = 0u; d < 6u; ++d) { \
            float u0e = (uz_w[d] != 0.0f) ? u_n[e_id[d]] : 0.0f; \
            u_prev_e[d] = u0e; \
            if (uz_w[d] != 0.0f) { \
                w0_sfc = fma(uz_w[d], u0e * z0_slope_e[e_id[d]], w0_sfc); \
            } \
        } \
    } \
    for (uint k = 0u; k < nz; ++k) { \
        uint cidx = k * n_cells + c; \
        uint ebase = k * n_edges; \
        float om_up = 0.0f; \
        float thw_up = 0.0f; \
        float uz_next_up = 0.0f; \
        float uz_old_up = 0.0f; \
        float4 ha_up = float4(0.0f); \
        if (k < n_int) { \
            if (k < k_top) { \
                float uz_sum = 0.0f; \
                uint eb1 = (k + 1u) * n_edges; \
                for (uint d = 0u; d < 6u; ++d) { \
                    if (uz_w[d] != 0.0f) { \
                        uint eid = e_id[d]; \
                        float u_hi = u_n[eb1 + eid]; \
                        float u_int = 0.5f * (u_prev_e[d] + u_hi); \
                        u_prev_e[d] = u_hi; \
                        uz_sum = fma(uz_w[d], u_int * zw_slope_e[ebase + eid], uz_sum); \
                    } \
                } \
                uz_next_up = uz_sum; \
                udotz_n[cidx] = uz_sum; \
                uz_old_up = udotz_c[cidx]; \
            } \
            ha_up = hevi_a4[cidx]; \
            om_up = ha_up.x * (w_c[(k + 1u) * n_cells + c] - uz_old_up); \
            if (k >= 1u && k + 2u < nz) { \
                float sgn = (om_up > 0.0f) ? 1.0f : ((om_up < 0.0f) ? -1.0f : 0.0f); \
                float th_c4 = (7.0f * (th_0 + th_p1) - (th_m1 + th_p2)) * (1.0f / 12.0f); \
                float th_d3 = (3.0f * (th_p1 - th_0) - (th_p2 - th_m1)) * (1.0f / 12.0f); \
                thw_up = th_c4 - 0.25f * sgn * th_d3 - (dt_ac * om_up / max(m_0 + m_p1, 2.0e-5f)) * (th_p1 - th_0); \
            } else { \
                thw_up = 0.5f * (th_0 + th_p1); \
            } \
        } \
        float d_m = 0.0f; \
        float d_Th = 0.0f; \
        for (uint d = 0u; d < 6u; ++d) { \
            float dw = div_w[d]; \
            if (dw != 0.0f) { \
                float2 uf = uh_fTh[ebase + e_id[d]]; \
                d_m  = fma(dw, uf.x, d_m); \
                d_Th = fma(dw, uf.y, d_Th); \
            } \
        } \
        float4 cc = cell_c4[cidx]; \
        float mk = m_0; \
        float Thmk = T_0; \
        float md = mk - dt_ac * (d_m + (om_up - om_dn)); \
        float Td = Thmk + dt_ac * (-d_Th - (thw_up * om_up - thw_dn * om_dn) + tend_Thm[cidx]); \
        HEVI_MD(k, cidx) = md; \
        HEVI_TD(k, cidx) = Td; \
        float tr_k = cc.z; \
        float p_blend_k = fma(cc.y, (1.0f - beta) * (Thmk - tr_k) + beta * (Td - tr_k), cc.x); \
        float rtot_blend_k = ((1.0f - beta) * mk + beta * md) * cc.w; \
        if (k >= 1u) { \
            uint m = k - 1u; \
            uint midx = m * n_cells + c; \
            float inv_piv = hevi_b4[midx].x; \
            float rdw_dn = ha_dn.x; \
            float rhs = -rdw_dn * (uz_next_dn - uz_old_dn) \
                        + (dt_ac * rdw_dn) * tend_w_sl[midx] \
                        - ha_dn.y * (p_blend_k - p_blend_prev) \
                        - ha_dn.z * (rtot_blend_prev + rtot_blend_k) \
                        - (dt_ac * sponge_w[m]) * (rdw_dn * w_c[cidx]); \
            d_prev = (m == 0u) ? (rhs * inv_piv) : ((rhs - ha_dn.w * d_prev) * inv_piv); \
            HEVI_DP(m, cidx) = d_prev; \
        } \
        om_dn = om_up; \
        thw_dn = thw_up; \
        uz_next_dn = uz_next_up; \
        uz_old_dn = uz_old_up; \
        ha_dn = ha_up; \
        p_blend_prev = p_blend_k; \
        rtot_blend_prev = rtot_blend_k; \
        m_0 = m_p1; T_0 = T_p1; \
        m_p1 = m_p2; T_p1 = T_p2; \
        th_m1 = th_0; \
        th_0 = th_p1; \
        th_p1 = th_p2; \
        if (k + 3u < nz) { \
            uint idx3 = (k + 3u) * n_cells + c; \
            m_p2 = m_c[idx3]; \
            T_p2 = Thm_c[idx3]; \
            th_p2 = T_p2 / max(m_p2, 1.0e-5f); \
        } \
    } \
    w_n[c] = w0_sfc; \
    w_n[nz * n_cells + c] = 0.0f; \
    float dom_up = 0.0f; \
    float thw_up = 0.0f; \
    float b_dt = beta * dt_ac; \
    for (int k_i = int(nz) - 1; k_i >= 0; --k_i) { \
        uint k = uint(k_i); \
        uint cidx = k * n_cells + c; \
        float dom_dn = 0.0f; \
        float thw_dn = 0.0f; \
        if (k > 0u) { \
            uint m = k - 1u; \
            uint midx = m * n_cells + c; \
            float4 hb = hevi_b4[midx]; \
            dom_dn = HEVI_DP(m, cidx) - hb.y * dom_up; \
            thw_dn = hb.z; \
            float uz_old = (m < k_top) ? udotz_c[midx] : 0.0f; \
            float uz_nxt = (m < k_top) ? udotz_n[midx] : 0.0f; \
            float w_rel = w_c[cidx] - uz_old; \
            w_n[cidx] = clamp(uz_nxt + fma(dom_dn, hb.w, w_rel), -120.0f, 120.0f); \
            if (accum != 0u) { \
                float om_old_m = hevi_a4[midx].x * w_rel; \
                om_accum[cidx] += om_old_m + beta * dom_dn; \
            } \
        } \
        float md_k = HEVI_MD(k, cidx); \
        float Td_k = HEVI_TD(k, cidx); \
        float m_raw = md_k - b_dt * (dom_up - dom_dn); \
        float T_fin = Td_k - b_dt * (thw_up * dom_up - thw_dn * dom_dn); \
        if (!(m_raw >= 1.0e-5f)) { \
            float th_safe = clamp(Thm_c[cidx] / max(m_c[cidx], 1.0e-5f), 100.0f, 50000.0f); \
            m_raw = 1.0e-5f; \
            T_fin = th_safe * 1.0e-5f; \
        } else { \
            T_fin = clamp(T_fin, 100.0f * m_raw, 50000.0f * m_raw); \
        } \
        m_n[cidx]   = m_raw; \
        Thm_n[cidx] = T_fin; \
        if (write_p) { \
            float4 cc = cell_c4[cidx]; \
            if (write_dp_fp16) { \
                float inv_dp = 1.0f / max(cell_c4[k * n_cells].x * 1.0e-3f, 1.0e-5f); \
                ((device half*)p_cell_n)[cidx] = f2h((cc.y * (T_fin - cc.z)) * inv_dp); \
            } else { \
                p_cell_n[cidx] = fma(cc.y, T_fin - cc.z, cc.x); \
            } \
        } \
        dom_up = dom_dn; \
        thw_up = thw_dn; \
    }

kernel void scvt_fast_cell_hevi(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint c [[thread_position_in_grid]])
{
    float m_dag[64];
    float T_dag[64];
#define _HEVI_MD64(k, cidx) (m_dag[(k)])
#define _HEVI_TD64(k, cidx) (T_dag[(k)])
#define _HEVI_DP64_DECL float dp[64]
#define _HEVI_DP64(m, cidx) (dp[(m)])
    AOBA_SCVT_FAST_CELL_HEVI_BODY(64u, _HEVI_MD64, _HEVI_TD64, _HEVI_DP64_DECL, _HEVI_DP64)
#undef _HEVI_MD64
#undef _HEVI_TD64
#undef _HEVI_DP64_DECL
#undef _HEVI_DP64
}

kernel void scvt_fast_cell_hevi_l2(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint c [[thread_position_in_grid]])
{
#define _HEVI_MD64_L2(k, cidx) (m_n[(cidx)])
#define _HEVI_TD64_L2(k, cidx) (Thm_n[(cidx)])
#define _HEVI_DP64_L2_DECL typedef float _aoba_dp_l2_64_t
#define _HEVI_DP64_L2(m, cidx) (w_n[(cidx)])
    AOBA_SCVT_FAST_CELL_HEVI_BODY(64u, _HEVI_MD64_L2, _HEVI_TD64_L2, _HEVI_DP64_L2_DECL, _HEVI_DP64_L2)
#undef _HEVI_MD64_L2
#undef _HEVI_TD64_L2
#undef _HEVI_DP64_L2_DECL
#undef _HEVI_DP64_L2
}

#ifdef __CUDACC__
#define _SCVT_HEVI_DECL_SMEM(TG_SIZE) \
    threadgroup float sm_s0[(TG_SIZE)]; \
    threadgroup float sm_s1[(TG_SIZE)]; \
    threadgroup float sm_thw[2016]; \
    threadgroup float sm_rdw[2016]; \
    threadgroup float sm_mdag[2048]; \
    threadgroup float sm_Tdag[2048]; \
    threadgroup float sm_alpha[2048]
#define _SCVT_HEVI_DECL_DAG(MAX_S)
#define _SCVT_HEVI_INIT_DAG(s) ((void)0)
#define _SCVT_HEVI_DECL_AG(MAX_S)
#define _SCVT_HEVI_INIT_AG(s) ((void)0)
#define _SCVT_HEVI_STORE_DAG(s, k, tx, md_v, Td_v) \
    sm_mdag[(k) * 32u + (tx)] = (md_v); \
    sm_Tdag[(k) * 32u + (tx)] = (Td_v)
#define _SCVT_HEVI_LOAD_MDAG(s, k, tx) (sm_mdag[(k) * 32u + (tx)])
#define _SCVT_HEVI_LOAD_TDAG(s, k, tx) (sm_Tdag[(k) * 32u + (tx)])
#define _SCVT_HEVI_STORE_ALPHA(s, k, tx, val) sm_alpha[(k) * 32u + (tx)] = (val)
#define _SCVT_HEVI_LOAD_ALPHA(s, k, tx) (sm_alpha[(k) * 32u + (tx)])
#define _SCVT_HEVI_STORE_GAMMA(s, val) ((void)(val))
#define _SCVT_HEVI_LOAD_GAMMA(s, um, n_int, n_cells, c, hb_p) \
    (((um) + 1u >= (n_int)) ? 0.0f : (-(hb_p)[(um) * (n_cells) + (c)].y))
#define _SCVT_HEVI_SAVE_SMEM(um, tx, thw_v, rdw_v) \
    sm_thw[(um) * 32u + (tx)] = (thw_v); \
    sm_rdw[(um) * 32u + (tx)] = (rdw_v)
#define _SCVT_HEVI_SAVE_THW_K0(um0, tx, thw_v, thw_k0_var) \
    sm_thw[(um0) * 32u + (tx)] = (thw_v)
#define _SCVT_HEVI_WRITE_S2(ltid, active, lz, k0, nz, thw_k0_var) ((void)(thw_k0_var))
#define _SCVT_HEVI_THW_UP(k1, nz, lz, WARPS_Z, tx) \
    (((k1) < (nz)) ? sm_thw[((k1) - 1u) * 32u + (tx)] : 0.0f)
#define _SCVT_HEVI_LOAD_M(m, midx, tx, ha_p, hb_p, rdw_out, thw_out) \
    rdw_out = sm_rdw[(m) * 32u + (tx)]; \
    thw_out = sm_thw[(m) * 32u + (tx)]
#else
#define _SCVT_HEVI_DECL_SMEM(TG_SIZE) \
    threadgroup float sm_s0[(TG_SIZE)]; \
    threadgroup float sm_s1[(TG_SIZE)]; \
    threadgroup float sm_s2[(TG_SIZE)]
#define _SCVT_HEVI_DECL_DAG(MAX_S) \
    float m_dag[(MAX_S)]; \
    float T_dag[(MAX_S)];
#define _SCVT_HEVI_INIT_DAG(s) \
    m_dag[(s)] = 1.0f; \
    T_dag[(s)] = 300.0f
#define _SCVT_HEVI_DECL_AG(MAX_S) \
    float alpha_r[(MAX_S)]; \
    float gamma_r[(MAX_S)];
#define _SCVT_HEVI_INIT_AG(s) \
    alpha_r[(s)] = 0.0f; \
    gamma_r[(s)] = 1.0f
#define _SCVT_HEVI_STORE_DAG(s, k, tx, md_v, Td_v) \
    m_dag[(s)] = (md_v); \
    T_dag[(s)] = (Td_v)
#define _SCVT_HEVI_LOAD_MDAG(s, k, tx) (m_dag[(s)])
#define _SCVT_HEVI_LOAD_TDAG(s, k, tx) (T_dag[(s)])
#define _SCVT_HEVI_STORE_ALPHA(s, k, tx, val) alpha_r[(s)] = (val)
#define _SCVT_HEVI_LOAD_ALPHA(s, k, tx) (alpha_r[(s)])
#define _SCVT_HEVI_STORE_GAMMA(s, val) gamma_r[(s)] = (val)
#define _SCVT_HEVI_LOAD_GAMMA(s, um, n_int, n_cells, c, hb_p) (gamma_r[(s)])
#define _SCVT_HEVI_SAVE_SMEM(um, tx, thw_v, rdw_v) ((void)0)
#define _SCVT_HEVI_SAVE_THW_K0(um0, tx, thw_v, thw_k0_var) \
    (thw_k0_var) = (thw_v)
#define _SCVT_HEVI_WRITE_S2(ltid, active, lz, k0, nz, thw_k0_var) \
    sm_s2[(ltid)] = ((active) && (lz) > 0u && (k0) < (nz)) ? (thw_k0_var) : 0.0f
#define _SCVT_HEVI_THW_UP(k1, nz, lz, WARPS_Z, tx) \
    (((k1) < (nz) && (lz) + 1u < (WARPS_Z)) ? sm_s2[((lz) + 1u) * 32u + (tx)] : 0.0f)
#define _SCVT_HEVI_LOAD_M(m, midx, tx, ha_p, hb_p, rdw_out, thw_out) \
    rdw_out = (ha_p)[(midx)].x; \
    thw_out = (hb_p)[(midx)].z
#endif

#define AOBA_SCVT_FAST_CELL_HEVI_TZ_BODY(WARPS_Z, MAX_S, TG_SIZE, LAST_SI) \
    uint nz = uint(u_p.x); \
    uint n_cells = uint(u_p.y); \
    uint n_edges = uint(u_p.z); \
    uint flags = uint(u_p.w); \
    uint accum = flags & 1u; \
    bool write_p = ((flags >> 1u) & 1u) != 0u; \
    bool write_dp_fp16 = ((flags >> 2u) & 1u) != 0u; \
    if (nz < 2u || nz > 64u) return; \
    uint n_int = nz - 1u; \
    uint tx = ltid & 31u; \
    uint lz = ltid >> 5u; \
    uint c = tg_id * 32u + tx; \
    bool active = (c < n_cells); \
    uint S = (nz + (WARPS_Z) - 1u) / (WARPS_Z); \
    uint k0 = lz * S; \
    uint k1 = min(nz, k0 + S); \
    float dt_ac = f_p.x; \
    float beta = f_p.y; \
    uint k_top = active ? uint(max(int(k_slope_top[c] + 0.5f), 0)) : 0u; \
    threadgroup uint sm_eid[192]; \
    threadgroup float sm_divw[192]; \
    threadgroup float sm_uzw[192]; \
    if (lz < 6u) { \
        uint sm_idx = lz * 32u + tx; \
        if (active) { \
            uint g_off = c * 6u + lz; \
            sm_eid[sm_idx] = uint(eoc[g_off]); \
            sm_divw[sm_idx] = div_w_in[g_off]; \
            sm_uzw[sm_idx] = (k_top > 0u) ? uz_w_in[g_off] : 0.0f; \
        } else { \
            sm_eid[sm_idx] = 0u; \
            sm_divw[sm_idx] = 0.0f; \
            sm_uzw[sm_idx] = 0.0f; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    _SCVT_HEVI_DECL_DAG(MAX_S) \
    _SCVT_HEVI_DECL_AG(MAX_S) \
    float beta_r[(MAX_S)]; \
    AOBA_UNROLL \
    for (uint s = 0u; s < (MAX_S); ++s) { \
        _SCVT_HEVI_INIT_DAG(s); \
        _SCVT_HEVI_INIT_AG(s); \
        beta_r[s] = 1.0f; \
    } \
    _SCVT_HEVI_DECL_SMEM(TG_SIZE); \
    float duz_k0_dn = 0.0f; \
    float thw_k0_dn = 0.0f; \
    float p_blend_prev = 0.0f; \
    float rtot_blend_prev = 0.0f; \
    float p_blend_0 = 0.0f; \
    float rtot_blend_0 = 0.0f; \
    { \
        float m_0 = 1.0f, T_0 = 300.0f, m_p1 = 1.0f, T_p1 = 300.0f; \
        float th_m1 = 300.0f, th_0 = 300.0f, th_p1 = 300.0f, th_p2 = 300.0f; \
        float om_dn = 0.0f, thw_dn = 0.0f, uz_next_dn = 0.0f, uz_old_dn = 0.0f; \
        float4 ha_dn = float4(0.0f); \
        float u_prev_e[6]; \
        AOBA_UNROLL \
        for (uint d = 0u; d < 6u; ++d) u_prev_e[d] = 0.0f; \
        if (active && k0 < nz) { \
            uint idx0 = k0 * n_cells + c; \
            m_0 = m_c[idx0]; \
            T_0 = Thm_c[idx0]; \
            m_p1 = (k0 + 1u < nz) ? m_c[(k0 + 1u) * n_cells + c] : m_0; \
            T_p1 = (k0 + 1u < nz) ? Thm_c[(k0 + 1u) * n_cells + c] : T_0; \
            float m_p2_i = (k0 + 2u < nz) ? m_c[(k0 + 2u) * n_cells + c] : m_p1; \
            float T_p2_i = (k0 + 2u < nz) ? Thm_c[(k0 + 2u) * n_cells + c] : T_p1; \
            th_0 = T_0 / max(m_0, 1.0e-5f); \
            th_p1 = T_p1 / max(m_p1, 1.0e-5f); \
            th_p2 = T_p2_i / max(m_p2_i, 1.0e-5f); \
            if (k0 == 0u) { \
                th_m1 = th_0; \
                float w0_sfc = 0.0f; \
                if (k_top > 0u) { \
                    AOBA_UNROLL \
                    for (uint d = 0u; d < 6u; ++d) { \
                        float uzw_d = sm_uzw[d * 32u + tx]; \
                        if (uzw_d != 0.0f) { \
                            uint eid = sm_eid[d * 32u + tx]; \
                            float u0e = u_n[eid]; \
                            u_prev_e[d] = u0e; \
                            w0_sfc = fma(uzw_d, u0e * z0_slope_e[eid], w0_sfc); \
                        } \
                    } \
                } \
                w_n[c] = w0_sfc; \
                w_n[nz * n_cells + c] = 0.0f; \
            } else { \
                uint m_bot = k0 - 1u; \
                uint idx_m1 = m_bot * n_cells + c; \
                float m_m1 = m_c[idx_m1]; \
                float T_m1 = Thm_c[idx_m1]; \
                th_m1 = T_m1 / max(m_m1, 1.0e-5f); \
                if (m_bot < k_top) { \
                    float uz_sum = 0.0f; \
                    uint eb_m = m_bot * n_edges; \
                    uint eb_0 = k0 * n_edges; \
                    AOBA_UNROLL \
                    for (uint d = 0u; d < 6u; ++d) { \
                        float uzw_d = sm_uzw[d * 32u + tx]; \
                        if (uzw_d != 0.0f) { \
                            uint eid = sm_eid[d * 32u + tx]; \
                            float u_lo = u_n[eb_m + eid]; \
                            float u_hi = u_n[eb_0 + eid]; \
                            u_prev_e[d] = u_hi; \
                            float u_int = 0.5f * (u_lo + u_hi); \
                            uz_sum = fma(uzw_d, u_int * zw_slope_e[eb_m + eid], uz_sum); \
                        } \
                    } \
                    uz_next_dn = uz_sum; \
                    uz_old_dn = udotz_c[idx_m1]; \
                } else if (k0 < k_top) { \
                    uint eb_0 = k0 * n_edges; \
                    AOBA_UNROLL \
                    for (uint d = 0u; d < 6u; ++d) { \
                        if (sm_uzw[d * 32u + tx] != 0.0f) u_prev_e[d] = u_n[eb_0 + sm_eid[d * 32u + tx]]; \
                    } \
                } \
                ha_dn = hevi_a4[idx_m1]; \
                om_dn = ha_dn.x * (w_c[idx0] - uz_old_dn); \
                if (m_bot >= 1u && m_bot + 2u < nz) { \
                    uint idx_m2 = (k0 - 2u) * n_cells + c; \
                    float th_m2 = Thm_c[idx_m2] / max(m_c[idx_m2], 1.0e-5f); \
                    float sgn = (om_dn > 0.0f) ? 1.0f : ((om_dn < 0.0f) ? -1.0f : 0.0f); \
                    float th_c4 = (7.0f * (th_m1 + th_0) - (th_m2 + th_p1)) * (1.0f / 12.0f); \
                    float th_d3 = (3.0f * (th_0 - th_m1) - (th_p1 - th_m2)) * (1.0f / 12.0f); \
                    thw_dn = th_c4 - 0.25f * sgn * th_d3 - (dt_ac * om_dn / max(m_m1 + m_0, 2.0e-5f)) * (th_0 - th_m1); \
                } else { \
                    thw_dn = 0.5f * (th_m1 + th_0); \
                } \
            } \
        } \
        duz_k0_dn = uz_next_dn - uz_old_dn; \
        AOBA_UNROLL \
    for (uint s = 0u; s < (MAX_S); ++s) { \
        uint k = k0 + s; \
        if (active && k < k1) { \
            uint cidx = k * n_cells + c; \
            uint ebase = k * n_edges; \
            float om_up = 0.0f; \
            float thw_up = 0.0f; \
            float uz_next_up = 0.0f; \
            float uz_old_up = 0.0f; \
            float4 ha_up = float4(0.0f); \
            if (k < n_int) { \
                if (k < k_top) { \
                    float uz_sum = 0.0f; \
                    uint eb1 = (k + 1u) * n_edges; \
                    AOBA_UNROLL \
                    for (uint d = 0u; d < 6u; ++d) { \
                        float uzw_d = sm_uzw[d * 32u + tx]; \
                        if (uzw_d != 0.0f) { \
                            uint eid = sm_eid[d * 32u + tx]; \
                            float u_hi = u_n[eb1 + eid]; \
                            float u_int = 0.5f * (u_prev_e[d] + u_hi); \
                            u_prev_e[d] = u_hi; \
                            uz_sum = fma(uzw_d, u_int * zw_slope_e[ebase + eid], uz_sum); \
                        } \
                    } \
                    uz_next_up = uz_sum; \
                    udotz_n[cidx] = uz_sum; \
                    uz_old_up = udotz_c[cidx]; \
                } \
                ha_up = hevi_a4[cidx]; \
                om_up = ha_up.x * (w_c[(k + 1u) * n_cells + c] - uz_old_up); \
                if (k >= 1u && k + 2u < nz) { \
                    float sgn = (om_up > 0.0f) ? 1.0f : ((om_up < 0.0f) ? -1.0f : 0.0f); \
                    float th_c4 = (7.0f * (th_0 + th_p1) - (th_m1 + th_p2)) * (1.0f / 12.0f); \
                    float th_d3 = (3.0f * (th_p1 - th_0) - (th_p2 - th_m1)) * (1.0f / 12.0f); \
                    thw_up = th_c4 - 0.25f * sgn * th_d3 - (dt_ac * om_up / max(m_0 + m_p1, 2.0e-5f)) * (th_p1 - th_0); \
                } else { \
                    thw_up = 0.5f * (th_0 + th_p1); \
                } \
            } \
            float d_m = 0.0f; \
            float d_Th = 0.0f; \
            AOBA_UNROLL \
            for (uint d = 0u; d < 6u; ++d) { \
                float dw = sm_divw[d * 32u + tx]; \
                if (dw != 0.0f) { \
                    float2 uf = uh_fTh[ebase + sm_eid[d * 32u + tx]]; \
                    d_m  = fma(dw, uf.x, d_m); \
                    d_Th = fma(dw, uf.y, d_Th); \
                } \
            } \
            float4 cc = cell_c4[cidx]; \
            float mk = m_0; \
            float Thmk = T_0; \
            float md = mk - dt_ac * (d_m + (om_up - om_dn)); \
            float Td = Thmk + dt_ac * (-d_Th - (thw_up * om_up - thw_dn * om_dn) + tend_Thm[cidx]); \
            _SCVT_HEVI_STORE_DAG(s, k, tx, md, Td); \
            float tr_k = cc.z; \
            float p_blend_k = fma(cc.y, (1.0f - beta) * (Thmk - tr_k) + beta * (Td - tr_k), cc.x); \
            float rtot_blend_k = ((1.0f - beta) * mk + beta * md) * cc.w; \
            if (s == 0u) { \
                p_blend_0 = p_blend_k; \
                rtot_blend_0 = rtot_blend_k; \
            } else { \
                uint um = k - 1u; \
                uint midx = um * n_cells + c; \
                float4 hb = hevi_b4[midx]; \
                float rdw_dn = ha_dn.x; \
                _SCVT_HEVI_SAVE_SMEM(um, tx, hb.z, rdw_dn); \
                float rhs = -rdw_dn * (uz_next_dn - uz_old_dn) \
                            + (dt_ac * rdw_dn) * tend_w_sl[midx] \
                            - ha_dn.y * (p_blend_k - p_blend_prev) \
                            - ha_dn.z * (rtot_blend_prev + rtot_blend_k) \
                            - (dt_ac * sponge_w[um]) * (rdw_dn * w_c[cidx]); \
                _SCVT_HEVI_STORE_ALPHA(s, k, tx, rhs * hb.x); \
                beta_r[s] = (um == 0u) ? 0.0f : (-ha_dn.w * hb.x); \
                _SCVT_HEVI_STORE_GAMMA(s, (um + 1u >= n_int) ? 0.0f : (-hb.y)); \
            } \
            om_dn = om_up; \
            thw_dn = thw_up; \
            uz_next_dn = uz_next_up; \
            uz_old_dn = uz_old_up; \
            ha_dn = ha_up; \
            p_blend_prev = p_blend_k; \
            rtot_blend_prev = rtot_blend_k; \
            m_0 = m_p1; T_0 = T_p1; \
            if (k + 2u < nz) { \
                uint idx2 = (k + 2u) * n_cells + c; \
                m_p1 = m_c[idx2]; \
                T_p1 = Thm_c[idx2]; \
            } \
            th_m1 = th_0; \
            th_0 = th_p1; \
            th_p1 = th_p2; \
            if (k + 3u < nz) { \
                uint idx3 = (k + 3u) * n_cells + c; \
                th_p2 = Thm_c[idx3] / max(m_c[idx3], 1.0e-5f); \
            } \
        } \
    } \
    } \
    sm_s0[ltid] = p_blend_prev; \
    sm_s1[ltid] = rtot_blend_prev; \
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); \
    if (active && lz > 0u && k0 < nz) { \
        uint prev_u = (lz - 1u) * 32u + tx; \
        float p_prev = sm_s0[prev_u]; \
        float rt_prev = sm_s1[prev_u]; \
        uint um0 = k0 - 1u; \
        uint midx0 = um0 * n_cells + c; \
        float4 ha_k0_dn = hevi_a4[midx0]; \
        float4 hb0 = hevi_b4[midx0]; \
        float rdw_dn0 = ha_k0_dn.x; \
        _SCVT_HEVI_SAVE_SMEM(um0, tx, hb0.z, rdw_dn0); \
        _SCVT_HEVI_SAVE_THW_K0(um0, tx, hb0.z, thw_k0_dn); \
        float rhs0 = -rdw_dn0 * duz_k0_dn \
                     + (dt_ac * rdw_dn0) * tend_w_sl[midx0] \
                     - ha_k0_dn.y * (p_blend_0 - p_prev) \
                     - ha_k0_dn.z * (rt_prev + rtot_blend_0) \
                     - (dt_ac * sponge_w[um0]) * (rdw_dn0 * w_c[k0 * n_cells + c]); \
        _SCVT_HEVI_STORE_ALPHA(0u, k0, tx, rhs0 * hb0.x); \
        beta_r[0] = (um0 == 0u) ? 0.0f : (-ha_k0_dn.w * hb0.x); \
        _SCVT_HEVI_STORE_GAMMA(0u, (um0 + 1u >= n_int) ? 0.0f : (-hb0.y)); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float A_loc = 1.0f; \
    float B_loc = 0.0f; \
    AOBA_UNROLL \
    for (uint s = 0u; s < (MAX_S); ++s) { \
        uint k = k0 + s; \
        if (active && k >= 1u && k < k1) { \
            A_loc = beta_r[s] * A_loc; \
            B_loc = fma(beta_r[s], B_loc, _SCVT_HEVI_LOAD_ALPHA(s, k, tx)); \
        } \
    } \
    sm_s0[ltid] = A_loc; \
    sm_s1[ltid] = B_loc; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float d_run = 0.0f; \
    for (uint p = 0u; p < lz; ++p) { \
        uint up = p * 32u + tx; \
        d_run = fma(sm_s0[up], d_run, sm_s1[up]); \
    } \
    AOBA_UNROLL \
    for (uint s = 0u; s < (MAX_S); ++s) { \
        uint k = k0 + s; \
        if (active && k >= 1u && k < k1) { \
            d_run = fma(beta_r[s], d_run, _SCVT_HEVI_LOAD_ALPHA(s, k, tx)); \
            _SCVT_HEVI_STORE_ALPHA(s, k, tx, d_run); \
        } else if (active && k < k1) { \
            _SCVT_HEVI_STORE_ALPHA(s, k, tx, 0.0f); \
        } \
    } \
    float C_loc = 1.0f; \
    float D_loc = 0.0f; \
    AOBA_UNROLL \
    for (int si = (LAST_SI); si >= 0; --si) { \
        uint s = uint(si); \
        uint k = k0 + s; \
        if (active && k >= 1u && k < k1) { \
            float g_k = _SCVT_HEVI_LOAD_GAMMA(s, k - 1u, n_int, n_cells, c, hevi_b4); \
            C_loc = g_k * C_loc; \
            D_loc = fma(g_k, D_loc, _SCVT_HEVI_LOAD_ALPHA(s, k, tx)); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    sm_s0[ltid] = C_loc; \
    sm_s1[ltid] = D_loc; \
    _SCVT_HEVI_WRITE_S2(ltid, active, lz, k0, nz, thw_k0_dn); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (!active || k0 >= nz) return; \
    float dom_up = 0.0f; \
    for (int pi = int((WARPS_Z) - 1u); pi > int(lz); --pi) { \
        uint up = uint(pi) * 32u + tx; \
        dom_up = fma(sm_s0[up], dom_up, sm_s1[up]); \
    } \
    float thw_up = _SCVT_HEVI_THW_UP(k1, nz, lz, WARPS_Z, tx); \
    float b_dt = beta * dt_ac; \
    AOBA_UNROLL \
    for (int si = (LAST_SI); si >= 0; --si) { \
        uint s = uint(si); \
        uint k = k0 + s; \
        if (k < k1) { \
            uint cidx = k * n_cells + c; \
            float dom_dn = 0.0f; \
            float thw_dn_v = 0.0f; \
            if (k > 0u) { \
                uint m = k - 1u; \
                uint midx = m * n_cells + c; \
                float rdw_m = 0.0f; \
                _SCVT_HEVI_LOAD_M(m, midx, tx, hevi_a4, hevi_b4, rdw_m, thw_dn_v); \
                dom_dn = fma(_SCVT_HEVI_LOAD_GAMMA(s, m, n_int, n_cells, c, hevi_b4), dom_up, _SCVT_HEVI_LOAD_ALPHA(s, k, tx)); \
                float uz_old = (m < k_top) ? udotz_c[midx] : 0.0f; \
                float uz_nxt = (m < k_top) ? udotz_n[midx] : 0.0f; \
                float w_rel = w_c[cidx] - uz_old; \
                w_n[cidx] = clamp(uz_nxt + (w_rel + dom_dn / max(rdw_m, 1.0e-8f)), -120.0f, 120.0f); \
                if (accum != 0u) { \
                    float om_old_m = rdw_m * w_rel; \
                    om_accum[cidx] += om_old_m + beta * dom_dn; \
                } \
            } \
            float md_k = _SCVT_HEVI_LOAD_MDAG(s, k, tx); \
            float Td_k = _SCVT_HEVI_LOAD_TDAG(s, k, tx); \
            float m_raw = md_k - b_dt * (dom_up - dom_dn); \
            float T_fin = Td_k - b_dt * (thw_up * dom_up - thw_dn_v * dom_dn); \
            if (!(m_raw >= 1.0e-5f)) { \
                float th_safe = clamp(Thm_c[cidx] / max(m_c[cidx], 1.0e-5f), 100.0f, 50000.0f); \
                m_raw = 1.0e-5f; \
                T_fin = th_safe * 1.0e-5f; \
            } else { \
                T_fin = clamp(T_fin, 100.0f * m_raw, 50000.0f * m_raw); \
            } \
            m_n[cidx] = m_raw; \
            Thm_n[cidx] = T_fin; \
            if (write_p) { \
                float4 cc = cell_c4[cidx]; \
                if (write_dp_fp16) { \
                    float inv_dp = 1.0f / max(cell_c4[k * n_cells].x * 1.0e-3f, 1.0e-5f); \
                    ((device half*)p_cell_n)[cidx] = f2h((cc.y * (T_fin - cc.z)) * inv_dp); \
                } else { \
                    p_cell_n[cidx] = fma(cc.y, T_fin - cc.z, cc.x); \
                } \
            } \
            dom_up = dom_dn; \
            thw_up = thw_dn_v; \
        } \
    }

kernel void scvt_fast_cell_hevi_tz8(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    AOBA_SCVT_FAST_CELL_HEVI_TZ_BODY(8u, 8u, 256, 7)
}

kernel void scvt_fast_cell_hevi_tz12(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    AOBA_SCVT_FAST_CELL_HEVI_TZ_BODY(12u, 6u, 384, 5)
}

kernel void scvt_fast_cell_hevi_tz16(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    AOBA_SCVT_FAST_CELL_HEVI_TZ_BODY(16u, 4u, 512, 3)
}

// =========================================================================
// 9. Fused Column-Local MYNN Level 2.5 Boundary-Layer Turbulence Kernel
// =========================================================================

inline float mynn_erff(float x) {
    float sign = (x >= 0.0f) ? 1.0f : -1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t) * exp(-ax * ax);
    return sign * y;
}

inline void mynn_thomas_solve(
    uint nz,
    thread const float* dl,
    thread const float* d,
    thread const float* du,
    thread const float* rhs,
    thread float* out)
{
    float cp[64];
    float dp[64];
    float inv0 = 1.0f / d[0];
    cp[0] = (nz > 1u) ? (du[0] * inv0) : 0.0f;
    dp[0] = rhs[0] * inv0;
    for (uint k = 1u; k < nz; ++k) {
        float inv = 1.0f / (d[k] - dl[k] * cp[k - 1u]);
        cp[k] = (k + 1u < nz) ? (du[k] * inv) : 0.0f;
        dp[k] = (rhs[k] - dl[k] * dp[k - 1u]) * inv;
    }
    out[nz - 1u] = dp[nz - 1u];
    for (int k_i = int(nz) - 2; k_i >= 0; --k_i) {
        uint k = uint(k_i);
        out[k] = dp[k] - cp[k] * out[k + 1u];
    }
}

kernel void crm_mynn_col(
    device const float* rho_d      [[buffer(0)]],
    device const float* u_in       [[buffer(1)]],
    device const float* v_in       [[buffer(2)]],
    device const float* thm_in     [[buffer(3)]],
    device const float* qn_in      [[buffer(4)]],
    device const float* qv_in      [[buffer(5)]],
    device const float* qc_in      [[buffer(6)]],
    device const float* qi_in      [[buffer(7)]],
    device const float* qke_in     [[buffer(8)]],
    device const float* z_c        [[buffer(9)]],   // [nz, dz_cols]
    device const float* z_w        [[buffer(10)]],  // [nz+1, dz_cols]
    device const float* dz_c       [[buffer(11)]],  // [nz, dz_cols]
    device const float* sfc6       [[buffer(12)]],  // [6, M]
    device float* u_out            [[buffer(13)]],
    device float* v_out            [[buffer(14)]],
    device float* thm_out          [[buffer(15)]],
    device float* qn_out           [[buffer(16)]],
    device float* qke_out          [[buffer(17)]],
    device float* km_out           [[buffer(18)]],  // [nz-1, M]
    device float* kh_out           [[buffer(19)]],  // [nz-1, M]
    device float* qv_out           [[buffer(20)]],
    device float* qc_out           [[buffer(21)]],
    device float* qi_out           [[buffer(22)]],
    constant ulong4& u_dim         [[buffer(23)]],  // [nz, M, dz_cols, no_sat_adj]
    constant float& dt             [[buffer(24)]],
    device const float* mp         [[buffer(25)]],  // [static constants...]
    uint m [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint M = uint(u_dim.y);
    uint dz_cols = uint(u_dim.z);
    if (m >= M || nz < 2u || nz > 64u) return;
    uint col_dz = (dz_cols == M) ? m : ((dz_cols > 1u) ? (m / max(M / dz_cols, 1u)) : 0u);
    uint n_int = nz - 1u;
    bool no_sat_adj = (u_dim.w != 0u);

    float p_ref    = mp[0];
    float r_d      = mp[1];
    float cp_d     = mp[2];
    float cp_v     = mp[3];
    float gamma_d  = mp[4];
    float kappa_d  = mp[5];
    float rv_ov_rd = mp[6];
    float eps_w    = mp[7];
    float zvir     = mp[8];
    float gravity  = mp[9];
    float kappa_vk = mp[10];
    float lv0      = mp[11];
    float ls0      = mp[12];
    float e_tr     = mp[13];
    float t_frz    = mp[14];
    float t_ice    = mp[15];
    float t_liq    = mp[16];
    float tke_min  = mp[17];
    float B1       = mp[18];
    float B2       = mp[19];
    float C1       = mp[20];
    float C2       = mp[21];
    float C3       = mp[22];
    float C5       = mp[23];
    float A1       = mp[24];
    float A2       = mp[25];
    float GAM1     = mp[26];
    float GAM2     = mp[27];
    float F1       = mp[28];
    float F2       = mp[29];
    float RF1      = mp[30];
    float RF2      = mp[31];
    float RFC      = mp[32];

    float u_star       = sfc6[m];
    float sfc_buoy     = sfc6[M + m];
    float tau_x_sfc    = sfc6[2u * M + m];
    float tau_y_sfc    = sfc6[3u * M + m];
    float shf_sfc      = sfc6[4u * M + m];
    float evap_sfc     = sfc6[5u * M + m];

    float gk = gamma_d * kappa_d;
    float inv_pref_rd = r_d / p_ref;
    float q2_floor = 2.0f * tke_min;
    float q_min_vel = sqrt(q2_floor);
    float zw0 = z_w[col_dz];

    // Pass 1 (zero local arrays, early break at 4 km): turbulent length scale l_t_col + PBL LWP for top-down cooling
    float num_lt = 0.0f;
    float den_lt = 0.0f;
    float lwp_pbl = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint dz_idx = k * dz_cols + col_dz;
        float zrel = z_c[dz_idx] - zw0;
        if (zrel > 4000.0f) break;
        float qvel = sqrt(max(qke_in[k * M + m], q2_floor));
        float q_exc = max(qvel - q_min_vel, 0.0f);
        float dzc = dz_c[dz_idx];
        num_lt += q_exc * zrel * dzc;
        den_lt += q_exc * dzc;
        if (zrel <= 2500.0f) {
            lwp_pbl += rho_d[k * M + m] * max(qc_in[k * M + m], 0.0f) * dzc;
        }
    }

    float l_t_col = clamp(0.23f * num_lt / max(den_lt, 1.0e-4f), 20.0f, 500.0f);
    float u_brad = min(40.0f * lwp_pbl, 40.0f);
    float b_rad = 1.6e-3f * ((u_brad < 1.0e-3f) ? (u_brad * (1.0f - 0.5f * u_brad)) : (1.0f - exp(-u_brad)));
    float b_eff = sfc_buoy + b_rad;
    float us_safe = max(u_star, 0.02f);
    float b_sfc_nz = (fabs(b_eff) < 1.0e-9f) ? 1.0e-9f : b_eff;
    float l_mo = -(us_safe * us_safe * us_safe) / (kappa_vk * b_sfc_nz);
    float q_conv = (b_eff > 0.0f) ? exp2((1.0f / 3.0f) * log2(b_eff * l_t_col)) : 0.0f;
    float af_ratio = (A1 * F1) / (A2 * F2);
    float inv_af_ratio = 1.0f / af_ratio;

    // Compact 4x[nz] dynamic SMEM (CUDA, STACK=0) / 4x[64] stack (Metal)
#ifdef __CUDACC__
    const uint _sm_str = blockDim.x;
    const uint _sm_off = threadIdx.x;
    const _AobaSmemColArr prod_c {(0u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr l_c    {(1u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr cp_a   {(2u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr dp0_a  {(3u * nz) * _sm_str + _sm_off, _sm_str};
#else
    float prod_c[64], l_c[64];
    float cp_a[64], dp0_a[64];
#endif

    // Pass 2 (streaming 2-scalar sliding window): diagnose Km, Kh, l_c, prod_c
    float u_p = 0.0f, v_p = 0.0f, qn_p = 0.0f, qci_p = 0.0f;
    float pres_p = 0.0f, temp_p = 0.0f, th_p = 0.0f, thl_p = 0.0f, zc_p = 0.0f, qvel_p = 0.0f;
    float exn0 = 1.0f;
    float zc0 = zw0 + 1.0f;
    float qv0 = 0.0f;
    prod_c[0] = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + m;
        uint dz_idx = k * dz_cols + col_dz;
        float rd = rho_d[idx];
        float thm = thm_in[idx];
        float qn = qn_in[idx];
        float qv = max(qv_in[idx], 0.0f);
        float qc = qc_in[idx];
        float qi = qi_in[idx];
        float qvel = sqrt(max(qke_in[idx], q2_floor));
        float arg = max(rd * thm * inv_pref_rd, 1.0e-8f);
        float exner = exp2(gk * log2(arg));
        float pres = p_ref * arg * exner;
        float theta = thm / (1.0f + rv_ov_rd * qv);
        float temp = exner * theta;
        float theta_l = theta - (lv0 * qc + ls0 * qi) / (cp_d * exner);
        float u_c = u_in[idx];
        float v_c = v_in[idx];
        float zc = z_c[dz_idx];
        float qci = qc + qi;

        if (k == 0u) {
            exn0 = exner;
            zc0 = zc;
            qv0 = qv;
        } else {
            uint i = k - 1u;
            float dz_int = max(zc - zc_p, 1.0f);
            float inv_dz_int = 1.0f / dz_int;
            float z_int = z_w[k * dz_cols + col_dz] - zw0;

            float du_dz = (u_c - u_p) * inv_dz_int;
            float dv_dz = (v_c - v_p) * inv_dz_int;
            float dthl_dz = (theta_l - thl_p) * inv_dz_int;
            float dqn_dz = (qn - qn_p) * inv_dz_int;
            float shear2 = du_dz * du_dz + dv_dz * dv_dz + 1.0e-10f;

            float q_int = 0.5f * (qvel + qvel_p);
            float q2_int = q_int * q_int;
            float temp_int = 0.5f * (temp + temp_p);
            float pres_int = 0.5f * (pres + pres_p);
            float theta_int = 0.5f * (theta + th_p);
            float qn_int = 0.5f * (qn + qn_p);
            float qc_int = 0.5f * (qci + qci_p);

            float qsl, dqsl;
            mp_qsat_mix(temp_int, pres_int, e_tr, t_frz, t_ice, t_liq, eps_w, qsl, dqsl);
            float a_cond = 1.0f / (1.0f + (lv0 / cp_d) * dqsl);
            float b_cond = (temp_int / theta_int) * dqsl;
            float c_cond = (1.0f + zvir * qn_int - (1.0f + zvir) * qc_int) * (theta_int * lv0 / (temp_int * cp_d)) - (1.0f + zvir) * theta_int;

            float r_sub = clamp((qn_int - 0.865f * qsl) / max(0.270f * qsl, 1.0e-7f), 0.0f, 1.0f);
            float r_qc = clamp(qc_int / max(0.02f * qsl, 1.0e-5f), 0.0f, 1.0f);
            float r_grid = max(r_qc, r_sub);
            float beta_th0 = 1.0f + zvir * qn_int - (1.0f + zvir) * qc_int - r_grid * a_cond * b_cond * c_cond;
            float beta_q0 = zvir * theta_int + r_grid * a_cond * c_cond;
            float n2_init = (gravity / theta_int) * (beta_th0 * dthl_dz + beta_q0 * dqn_dz);

            float zeta = clamp(z_int / l_mo, -10.0f, 5.0f);
            float l_surf;
            if (zeta < 0.0f) {
                l_surf = kappa_vk * z_int * exp2(0.20f * log2(max(1.0f - 100.0f * zeta, 1.0f)));
            } else if (zeta < 1.0f) {
                l_surf = kappa_vk * z_int / (1.0f + 2.7f * zeta);
            } else {
                l_surf = kappa_vk * z_int / 3.7f;
            }

            float inv_lb = 0.0f;
            if (n2_init > 1.0e-8f) {
                float n_bv = sqrt(n2_init);
                float b_rad_g = b_rad / (1.0f + clamp(n2_init * (1.0f / 1.5e-4f), 0.0f, 10.0f));
                float b_eff_loc = max(sfc_buoy + b_rad_g, 0.0f);
                float q_conv_loc = (b_eff_loc > 0.0f) ? exp2((1.0f / 3.0f) * log2(b_eff_loc * l_t_col)) : 0.0f;
                float lb_base = q_int / n_bv;
                float lb = (zeta < 0.0f) ? ((1.0f + 5.0f * sqrt(q_conv_loc / max(l_t_col * n_bv, 1.0e-6f))) * lb_base) : lb_base;
                inv_lb = 1.0f / max(lb, 1.0f);
            }

            float l_cap = 30.0f + 120.0f * exp(-max((z_int - 1000.0f) / 800.0f, 0.0f));
            float l_master = clamp(1.0f / (1.0f / max(l_surf, 0.5f) + 1.0f / l_t_col + inv_lb), 0.5f, l_cap);
            if (i == 0u) l_c[0] = l_master;
            else         l_c[i] = 0.5f * (l_c[i] + l_master);
            l_c[k] = l_master;

            float beta_th = beta_th0;
            float beta_q = beta_q0;
            float n2 = (gravity / theta_int) * (beta_th * dthl_dz + beta_q * dqn_dz);

            float ri = clamp(n2 / shear2, -10.0f, 5.0f);
            float disc = max(ri * ri + 2.0f * af_ratio * (RF1 - 2.0f * RF2) * ri + (af_ratio * RF1) * (af_ratio * RF1), 0.0f);
            float rf = min(0.5f * inv_af_ratio * (ri + af_ratio * RF1 - sqrt(disc)), RFC - 1.0e-4f);
            float sh2 = max(3.0f * A2 * (GAM1 + GAM2) * (RFC - rf) / (1.0f - rf), 0.0f);
            float sm2 = max(af_ratio * ((RF1 - rf) / max(RF2 - rf, 1.0e-5f)) * sh2, 0.0f);
            float q2_lev2 = max(B1 * (l_master * l_master) * sm2 * (1.0f - rf) * shear2, 0.0f);

            float alpha_c = (q2_lev2 > q2_int) ? (q_int / sqrt(max(q2_lev2, 1.0e-8f))) : 1.0f;
            float ac2 = alpha_c * alpha_c;
            float l2_ov_q2 = (l_master * l_master) / q2_int;
            float g_m = min(l2_ov_q2 * shear2, 1.0e4f);
            float g_h = clamp(-l2_ov_q2 * n2, -4.0f, 0.028f);

            float phi1 = 1.0f - 3.0f * ac2 * A2 * B2 * (1.0f - C3) * g_h;
            float phi2 = 1.0f - 9.0f * ac2 * A1 * A2 * (1.0f - C2) * g_h;
            float phi3 = phi1 + 9.0f * ac2 * (A2 * A2) * (1.0f - C2) * (1.0f - C5) * g_h;
            float phi4 = phi1 - 12.0f * ac2 * A1 * A2 * (1.0f - C2) * g_h;
            float phi5 = 6.0f * ac2 * (A1 * A1) * g_m;
            float denom25 = max(phi2 * phi4 + phi5 * phi3, 1.0e-5f);

            float s_m = clamp(alpha_c * A1 * (phi3 - 3.0f * C1 * phi4) / denom25, 0.0f, 2.5f);
            float s_h = clamp(alpha_c * A2 * (phi2 + 3.0f * C1 * phi5) / denom25, 0.0f, 3.0f);

            float km = clamp(l_master * q_int * s_m, 0.0f, 500.0f);
            float kh = clamp(l_master * q_int * s_h, 0.0f, 500.0f);
            // Vertical-spacing-aware shallow cloud-topped CTEI PBL inversion shield (AOBA Formulation Eq. 8.14c)
            float dthl_inv = theta_l - thl_p;
            float dqn_inv = qn - qn_p;
            float dthvl_inv = dthl_inv + 0.61f * theta_int * dqn_inv;
            if (z_int >= 400.0f && z_int <= 1600.0f && qci_p > 1.0e-5f && (theta - th_p) > 1.0f && dthvl_inv > 2.0f && dqn_inv < -0.15f * max(qn_p, 1.0e-4f)) {
                float dz_excess = max(dz_int * (1.0f / 35.0f) - 1.0f, 0.0f);
                float inv_str = clamp((dthvl_inv - 2.0f) * (1.0f / 4.0f), 0.0f, 1.0f);
                float f_inv = 1.0f / (1.0f + 0.55f * dz_excess * inv_str);
                kh *= f_inv;
                km *= (0.5f + 0.5f * f_inv);
            }
            km_out[i * M + m] = km;
            kh_out[i * M + m] = kh;

            float prod_i = 2.0f * (km * shear2 - kh * n2);
            prod_c[i] += 0.5f * prod_i;
            prod_c[k] = 0.5f * prod_i;
        }
        u_p = u_c; v_p = v_c; qn_p = qn; qci_p = qci;
        pres_p = pres; temp_p = temp; th_p = theta; thl_p = theta_l; zc_p = zc; qvel_p = qvel;
    }

    float zrel0 = max(zc0 - zw0, 1.0f);
    prod_c[0] += 2.0f * max((u_star * u_star * u_star) / (kappa_vk * zrel0) + sfc_buoy, 0.0f);

    // Pass 3: streaming QKE tridiagonal solve (0 matrix arrays!)
    {
        float rd_cur = rho_d[m];
        float zc_cur = z_c[col_dz];
        float fc_dn = 0.0f;
        float cp_prev = 0.0f;
        float dp_prev = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            if (k < n_int) {
                rd_nxt = rho_d[(k + 1u) * M + m];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * 3.0f * (0.5f * (rd_cur + rd_nxt)) * km_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float q2_k = max(qke_in[idx], q2_floor);
            float qvel_k = sqrt(q2_k);
            float pr_k = prod_c[k];
            float prod_pos = max(pr_k, 0.0f);
            float buoy_sink = max(-pr_k, 0.0f) / q2_k;
            float q_eq_arg = 0.5f * B1 * l_c[k] * prod_pos;
            float q_eq = (q_eq_arg > 0.0f) ? exp2((1.0f / 3.0f) * log2(q_eq_arg)) : 0.0f;
            float q_diss = max(qvel_k, q_eq);
            float diag_k = 1.0f - dl_k - du_k + dt * (2.0f * q_diss / (B1 * l_c[k]) + buoy_sink);
            float rhs_k = q2_k + dt * prod_pos;
            float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
            cp_prev = du_k * inv_p;
            dp_prev = ((k == 0u) ? rhs_k : (rhs_k - dl_k * dp_prev)) * inv_p;
            cp_a[k] = cp_prev;
            dp0_a[k] = dp_prev;
            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
        }
        float x_up = dp0_a[n_int];
        qke_out[n_int * M + m] = clamp(x_up, q2_floor, 100.0f);
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            x_up = dp0_a[k] - cp_a[k] * x_up;
            qke_out[k * M + m] = clamp(x_up, q2_floor, 100.0f);
        }
    }

    // Pass 4: fused u & v streaming tridiagonal solve (reads rho_d, z_c, dz_c, km_a ONCE!)
    {
        float rd_cur = rho_d[m];
        float zc_cur = z_c[col_dz];
        float mass0 = rd_cur * dz_c[col_dz];
        float lim0 = 0.5f * mass0 / max(dt, 1.0f);
        float u0 = u_in[m];
        float v0 = v_in[m];
        bool opp_u = (tau_x_sfc * u0) < 0.0f;
        float r_u = opp_u ? (fabs(tau_x_sfc) / max(fabs(u0), 0.10f)) : 0.0f;
        float rem_u = opp_u ? (tau_x_sfc + r_u * u0) : clamp(tau_x_sfc, -lim0, lim0);
        bool opp_v = (tau_y_sfc * v0) < 0.0f;
        float r_v = opp_v ? (fabs(tau_y_sfc) / max(fabs(v0), 0.10f)) : 0.0f;
        float rem_v = opp_v ? (tau_y_sfc + r_v * v0) : clamp(tau_y_sfc, -lim0, lim0);

        float fc_dn = 0.0f;
        float u_dn = u_in[m], v_dn = v_in[m];
        float u_cur = u_dn, v_cur = v_dn;
        float cpu = 0.0f, cpv = 0.0f, dpu = 0.0f, dpv = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            float u_up = u_cur;
            float v_up = v_cur;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_nxt = rho_d[idx_n];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * (0.5f * (rd_cur + rd_nxt)) * km_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
                u_up = u_in[idx_n];
                v_up = v_in[idx_n];
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float diag_base = 1.0f - dl_k - du_k;
            float diag_u = diag_base + ((k == 0u) ? (dt * r_u * inv_mass) : 0.0f);
            float diag_v = diag_base + ((k == 0u) ? (dt * r_v * inv_mass) : 0.0f);
            float rhs_u = (fc_up * (u_up - u_cur) - fc_dn * (u_cur - u_dn) + ((k == 0u) ? (dt * (rem_u - r_u * u_cur)) : 0.0f)) * inv_mass;
            float rhs_v = (fc_up * (v_up - v_cur) - fc_dn * (v_cur - v_dn) + ((k == 0u) ? (dt * (rem_v - r_v * v_cur)) : 0.0f)) * inv_mass;

            float ip_u = 1.0f / max((k == 0u) ? diag_u : (diag_u - dl_k * cpu), 1.0e-12f);
            cpu = du_k * ip_u;
            dpu = ((k == 0u) ? rhs_u : (rhs_u - dl_k * dpu)) * ip_u;
            cp_a[k] = cpu;
            dp0_a[k] = dpu;

            float ip_v = 1.0f / max((k == 0u) ? diag_v : (diag_v - dl_k * cpv), 1.0e-12f);
            cpv = du_k * ip_v;
            dpv = ((k == 0u) ? rhs_v : (rhs_v - dl_k * dpv)) * ip_v;
            prod_c[k] = cpv;
            l_c[k] = dpv;

            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
            u_dn = u_cur;
            v_dn = v_cur;
            u_cur = u_up;
            v_cur = v_up;
        }
        float xu = dp0_a[n_int];
        float xv = l_c[n_int];
        dp0_a[n_int] = xu;
        l_c[n_int] = xv;
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            xu = dp0_a[k] - cp_a[k] * xu;
            xv = l_c[k] - prod_c[k] * xv;
            dp0_a[k] = xu;
            l_c[k] = xv;
        }
        // Pass 4b: telescoping flux reconstruction + exact discrete KE frictional dissipation
        float tx_eff = rem_u - r_u * (u0 + dp0_a[0]);
        float ty_eff = rem_v - r_v * (v0 + l_c[0]);
        float rd_f = rho_d[m];
        float zc_f = z_c[col_dz];
        float u_ic = u0;
        float v_ic = v0;
        float fu_dn = 0.0f;
        float fv_dn = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_f * dz_c[k * dz_cols + col_dz]);
            float rd_n = 0.0f, zc_n = zc_f, u_in_n = u_ic, v_in_n = v_ic;
            float fu_up = 0.0f, fv_up = 0.0f;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_n = rho_d[idx_n];
                zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                u_in_n = u_in[idx_n];
                v_in_n = v_in[idx_n];
                float fc_m = dt * (0.5f * (rd_f + rd_n)) * km_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                fu_up = fc_m * ((u_in_n - u_ic) + (dp0_a[k + 1u] - dp0_a[k]));
                fv_up = fc_m * ((v_in_n - v_ic) + (l_c[k + 1u] - l_c[k]));
            }
            u_out[idx] = u_ic + (fu_up - fu_dn + ((k == 0u) ? (dt * tx_eff) : 0.0f)) * inv_mass;
            v_out[idx] = v_ic + (fv_up - fv_dn + ((k == 0u) ? (dt * ty_eff) : 0.0f)) * inv_mass;
            fu_dn = fu_up;
            fv_dn = fv_up;
            rd_f = rd_n;
            zc_f = zc_n;
            u_ic = u_in_n;
            v_ic = v_in_n;
        }
        rd_f = rho_d[m];
        zc_f = z_c[col_dz];
        float u_f = u_out[m];
        float v_f = v_out[m];
        float de_dn_half = max(-dt * (tx_eff * u_f + ty_eff * v_f), 0.0f);
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float mass_k = rd_f * dz_c[k * dz_cols + col_dz];
            float du_s = u_f - u_in[idx];
            float dv_s = v_f - v_in[idx];
            float de_k = 0.5f * mass_k * (du_s * du_s + dv_s * dv_s) + de_dn_half;
            float de_up_half = 0.0f;
            if (k < n_int) {
                float rd_n = rho_d[(k + 1u) * M + m];
                float zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                float u_n = u_out[(k + 1u) * M + m];
                float v_n = v_out[(k + 1u) * M + m];
                float fc_m = dt * (0.5f * (rd_f + rd_n)) * km_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                float du_i = u_n - u_f;
                float dv_i = v_n - v_f;
                de_up_half = 0.5f * fc_m * (du_i * du_i + dv_i * dv_i);
                de_k += de_up_half;
                rd_f = rd_n;
                zc_f = zc_n;
                u_f = u_n;
                v_f = v_n;
            }
            thm_out[idx] = clamp(de_k / (cp_d * mass_k), 0.0f, 2.0f);
            de_dn_half = de_up_half;
        }
    }

    // Pass 5: single-factorization fused scalar (theta / q) increment-form tridiagonal solve
    // + telescoping flux reconstruction (reuses 4 SMEM arrays + write-only output staging -> 0 extra stack arrays!)
    float cp_eff0 = cp_d + cp_v * qv0;
    float shf_num = dt * (shf_sfc / (cp_eff0 * exn0));
    float evap_num = dt * evap_sfc;

    float rd_cur = rho_d[m];
    float zc_cur = z_c[col_dz];
    float fc_dn = 0.0f;
    float cp_prev = 0.0f;

    if (!no_sat_adj) {
        float thl0 = (thm_in[m] / (1.0f + rv_ov_rd * qv0)) - (lv0 * qc_in[m] + ls0 * qi_in[m]) / (cp_d * exn0);
        float d_thl = 0.0f, d_qn = 0.0f;
        float thl_dn = thl0, thl_cur = thl0;
        float qn_dn = qn_in[m], qn_cur = qn_dn;
        for (uint k = 0u; k < nz; ++k) {
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            float thl_up = thl_cur;
            float qn_up = qn_cur;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_nxt = rho_d[idx_n];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * (0.5f * (rd_cur + rd_nxt)) * kh_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
                float thm_n = thm_in[idx_n];
                float qv_n = max(qv_in[idx_n], 0.0f);
                float qc_n = qc_in[idx_n];
                float qi_n = qi_in[idx_n];
                float arg_n = max(rd_nxt * thm_n * inv_pref_rd, 1.0e-8f);
                float exn_n = exp2(gk * log2(arg_n));
                thl_up = (thm_n / (1.0f + rv_ov_rd * qv_n)) - (lv0 * qc_n + ls0 * qi_n) / (cp_d * exn_n);
                qn_up = qn_in[idx_n];
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float diag_k = 1.0f - dl_k - du_k;
            float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
            cp_prev = du_k * inv_p;
            cp_a[k] = cp_prev;

            float rhs_thl = (fc_up * (thl_up - thl_cur) - fc_dn * (thl_cur - thl_dn) + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float rhs_qn  = (fc_up * (qn_up  - qn_cur)  - fc_dn * (qn_cur  - qn_dn)  + ((k == 0u) ? evap_num : 0.0f)) * inv_mass;
            d_thl = ((k == 0u) ? rhs_thl : (rhs_thl - dl_k * d_thl)) * inv_p;
            d_qn  = ((k == 0u) ? rhs_qn  : (rhs_qn  - dl_k * d_qn))  * inv_p;
            dp0_a[k] = d_thl;
            l_c[k]   = d_qn;

            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
            thl_dn = thl_cur;
            qn_dn = qn_cur;
            thl_cur = thl_up;
            qn_cur = qn_up;
        }
        float x_thl = dp0_a[n_int];
        float x_qn  = l_c[n_int];
        dp0_a[n_int] = x_thl;
        l_c[n_int]   = x_qn;
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            float cpk = cp_a[k];
            x_thl = dp0_a[k] - cpk * x_thl;
            x_qn  = l_c[k]   - cpk * x_qn;
            dp0_a[k] = x_thl;
            l_c[k]   = x_qn;
        }
        float rd_f = rho_d[m];
        float zc_f = z_c[col_dz];
        float f_thl_dn = 0.0f, f_qn_dn = 0.0f;
        float thl_f = thl0, qn_f = qn_in[m];
        float arg_f = max(rd_f * thm_in[m] * inv_pref_rd, 1.0e-8f);
        float exn_k = exn0;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_f * dz_c[k * dz_cols + col_dz]);
            float rd_n = 0.0f, zc_n = zc_f, thl_n = thl_f, qn_n = qn_f;
            float arg_n = arg_f, exn_n = exn_k;
            float f_thl_up = 0.0f, f_qn_up = 0.0f;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_n = rho_d[idx_n];
                zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                float thm_n = thm_in[idx_n];
                float qv_n = max(qv_in[idx_n], 0.0f);
                float qc_n = qc_in[idx_n];
                float qi_n = qi_in[idx_n];
                arg_n = max(rd_n * thm_n * inv_pref_rd, 1.0e-8f);
                exn_n = exp2(gk * log2(arg_n));
                thl_n = (thm_n / (1.0f + rv_ov_rd * qv_n)) - (lv0 * qc_n + ls0 * qi_n) / (cp_d * exn_n);
                qn_n = qn_in[idx_n];
                float fc_k = dt * (0.5f * (rd_f + rd_n)) * kh_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                f_thl_up = fc_k * ((thl_n - thl_f) + (dp0_a[k + 1u] - dp0_a[k]));
                f_qn_up  = fc_k * ((qn_n  - qn_f)  + (l_c[k + 1u]   - l_c[k]));
            }
            float thl_new = thl_f + (f_thl_up - f_thl_dn + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float qn_new  = max(qn_f + (f_qn_up - f_qn_dn + ((k == 0u) ? evap_num : 0.0f)) * inv_mass, 0.0f);
            float pres_k = p_ref * arg_f * exn_k;
            float dT_fric_k = thm_out[idx];
            float thl_f_h = thl_new + dT_fric_k / max(exn_k, 0.005f);
            float t_new, qv_new, qc_new, qi_new, qsat_u;
            mp_sat_adj(thl_f_h * exn_k, pres_k, qn_new, e_tr, t_frz, t_ice, t_liq, eps_w, lv0, ls0, cp_d, t_new, qv_new, qc_new, qi_new, qsat_u);
            qn_out[idx]  = qn_new;
            qv_out[idx]  = qv_new;
            qc_out[idx]  = qc_new;
            qi_out[idx]  = qi_new;
            thm_out[idx] = (t_new / exn_k) * (1.0f + rv_ov_rd * qv_new);
            f_thl_dn = f_thl_up;
            f_qn_dn = f_qn_up;
            rd_f = rd_n;
            zc_f = zc_n;
            thl_f = thl_n;
            qn_f = qn_n;
            arg_f = arg_n;
            exn_k = exn_n;
        }
    } else {
        float th_dn, qv_dn, qc_dn, qi_dn;
        {
            float thm_k = thm_in[m];
            float qv_raw = max(qv_in[m], 0.0f);
            th_dn = thm_k / (1.0f + rv_ov_rd * qv_raw);
            float qn_k = max(qn_in[m], 0.0f);
            qc_dn = max(qc_in[m], 0.0f);
            qi_dn = max(qi_in[m], 0.0f);
            float qci_k = qc_dn + qi_dn;
            if (qci_k > qn_k) {
                float sc = qn_k / max(qci_k, 1.0e-12f);
                qc_dn *= sc;
                qi_dn *= sc;
            }
            qv_dn = max(qn_k - qc_dn - qi_dn, 0.0f);
        }
        float th_cur = th_dn, qv_cur = qv_dn, qc_cur = qc_dn, qi_cur = qi_dn;
        float d_th = 0.0f, d_qv = 0.0f, d_qc = 0.0f, d_qi = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            float th_up = th_cur, qv_up = qv_cur, qc_up = qc_cur, qi_up = qi_cur;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_nxt = rho_d[idx_n];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * (0.5f * (rd_cur + rd_nxt)) * kh_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
                float thm_u = thm_in[idx_n];
                float qv_ru = max(qv_in[idx_n], 0.0f);
                th_up = thm_u / (1.0f + rv_ov_rd * qv_ru);
                float qn_u = max(qn_in[idx_n], 0.0f);
                qc_up = max(qc_in[idx_n], 0.0f);
                qi_up = max(qi_in[idx_n], 0.0f);
                float qci_u = qc_up + qi_up;
                if (qci_u > qn_u) {
                    float sc = qn_u / max(qci_u, 1.0e-12f);
                    qc_up *= sc;
                    qi_up *= sc;
                }
                qv_up = max(qn_u - qc_up - qi_up, 0.0f);
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float diag_k = 1.0f - dl_k - du_k;
            float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
            cp_prev = du_k * inv_p;
            cp_a[k] = cp_prev;

            float thm_k = thm_in[idx];
            float arg_k = max(rd_cur * thm_k * inv_pref_rd, 1.0e-8f);
            float exn_k = exp2(gk * log2(arg_k));
            thm_out[idx] = thm_out[idx] / max(exn_k, 0.005f);  // Convert dT_fric [K] -> dtheta_fric [K]

            float rhs_th = (fc_up * (th_up - th_cur) - fc_dn * (th_cur - th_dn) + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float rhs_qv = (fc_up * (qv_up - qv_cur) - fc_dn * (qv_cur - qv_dn) + ((k == 0u) ? evap_num : 0.0f)) * inv_mass;
            float rhs_qc = (fc_up * (qc_up - qc_cur) - fc_dn * (qc_cur - qc_dn)) * inv_mass;
            float rhs_qi = (fc_up * (qi_up - qi_cur) - fc_dn * (qi_cur - qi_dn)) * inv_mass;
            d_th = ((k == 0u) ? rhs_th : (rhs_th - dl_k * d_th)) * inv_p;
            d_qv = ((k == 0u) ? rhs_qv : (rhs_qv - dl_k * d_qv)) * inv_p;
            d_qc = ((k == 0u) ? rhs_qc : (rhs_qc - dl_k * d_qc)) * inv_p;
            d_qi = ((k == 0u) ? rhs_qi : (rhs_qi - dl_k * d_qi)) * inv_p;
            dp0_a[k]   = d_th;
            l_c[k]     = d_qv;
            prod_c[k]  = d_qc;
            qi_out[idx] = d_qi;

            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
            th_dn = th_cur; qv_dn = qv_cur; qc_dn = qc_cur; qi_dn = qi_cur;
            th_cur = th_up; qv_cur = qv_up; qc_cur = qc_up; qi_cur = qi_up;
        }
        float x_th = dp0_a[n_int], x_qv = l_c[n_int], x_qc = prod_c[n_int], x_qi = qi_out[n_int * M + m];
        dp0_a[n_int] = x_th; l_c[n_int] = x_qv; prod_c[n_int] = x_qc; qi_out[n_int * M + m] = x_qi;
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            float cpk = cp_a[k];
            x_th = dp0_a[k]        - cpk * x_th;
            x_qv = l_c[k]          - cpk * x_qv;
            x_qc = prod_c[k]       - cpk * x_qc;
            x_qi = qi_out[k * M + m] - cpk * x_qi;
            dp0_a[k] = x_th; l_c[k] = x_qv; prod_c[k] = x_qc; qi_out[k * M + m] = x_qi;
        }
        float rd_f = rho_d[m];
        float zc_f = z_c[col_dz];
        float f_th_dn = 0.0f, f_qv_dn = 0.0f, f_qc_dn = 0.0f, f_qi_dn = 0.0f;
        float th_f, qv_f, qc_f, qi_f;
        {
            float thm_k = thm_in[m];
            float qv_raw = max(qv_in[m], 0.0f);
            th_f = thm_k / (1.0f + rv_ov_rd * qv_raw);
            float qn_k = max(qn_in[m], 0.0f);
            qc_f = max(qc_in[m], 0.0f);
            qi_f = max(qi_in[m], 0.0f);
            float qci_k = qc_f + qi_f;
            if (qci_k > qn_k) {
                float sc = qn_k / max(qci_k, 1.0e-12f);
                qc_f *= sc;
                qi_f *= sc;
            }
            qv_f = max(qn_k - qc_f - qi_f, 0.0f);
        }
        float d_qi_cur = qi_out[m];
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_f * dz_c[k * dz_cols + col_dz]);
            float rd_n = 0.0f, zc_n = zc_f;
            float th_n = th_f, qv_n = qv_f, qc_n = qc_f, qi_n = qi_f;
            float d_qi_nxt = d_qi_cur;
            float f_th_up = 0.0f, f_qv_up = 0.0f, f_qc_up = 0.0f, f_qi_up = 0.0f;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_n = rho_d[idx_n];
                zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                d_qi_nxt = qi_out[idx_n];
                float thm_u = thm_in[idx_n];
                float qv_ru = max(qv_in[idx_n], 0.0f);
                th_n = thm_u / (1.0f + rv_ov_rd * qv_ru);
                float qn_u = max(qn_in[idx_n], 0.0f);
                qc_n = max(qc_in[idx_n], 0.0f);
                qi_n = max(qi_in[idx_n], 0.0f);
                float qci_u = qc_n + qi_n;
                if (qci_u > qn_u) {
                    float sc = qn_u / max(qci_u, 1.0e-12f);
                    qc_n *= sc;
                    qi_n *= sc;
                }
                qv_n = max(qn_u - qc_n - qi_n, 0.0f);
                float fc_k = dt * (0.5f * (rd_f + rd_n)) * kh_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                f_th_up = fc_k * ((th_n - th_f) + (dp0_a[k + 1u]  - dp0_a[k]));
                f_qv_up = fc_k * ((qv_n - qv_f) + (l_c[k + 1u]    - l_c[k]));
                f_qc_up = fc_k * ((qc_n - qc_f) + (prod_c[k + 1u] - prod_c[k]));
                f_qi_up = fc_k * ((qi_n - qi_f) + (d_qi_nxt       - d_qi_cur));
            }
            float th_new = th_f + (f_th_up - f_th_dn + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float qv_new = max(qv_f + (f_qv_up - f_qv_dn + ((k == 0u) ? evap_num : 0.0f)) * inv_mass, 0.0f);
            float qc_new = max(qc_f + (f_qc_up - f_qc_dn) * inv_mass, 0.0f);
            float qi_new = max(qi_f + (f_qi_up - f_qi_dn) * inv_mass, 0.0f);
            float dth_fric_k = thm_out[idx];
            qv_out[idx]  = qv_new;
            qc_out[idx]  = qc_new;
            qi_out[idx]  = qi_new;
            qn_out[idx]  = qv_new + qc_new + qi_new;
            thm_out[idx] = (th_new + dth_fric_k) * (1.0f + rv_ov_rd * qv_new);
            f_th_dn = f_th_up; f_qv_dn = f_qv_up; f_qc_dn = f_qc_up; f_qi_dn = f_qi_up;
            rd_f = rd_n; zc_f = zc_n;
            th_f = th_n; qv_f = qv_n; qc_f = qc_n; qi_f = qi_n;
            d_qi_cur = d_qi_nxt;
        }
    }
}

// =========================================================================
// 10. 2D (ny == 1, nx <= 32, nz <= 32 / 48) Threadgroup-Fused CRM Fast Acoustic-HEVI Loops
// =========================================================================

kernel void crm_2d_fast_hevi_loop(
    device float* rho_s            [[buffer(0)]],   // [nz, n_col, 1, nx] (initialized to rho0, updated in-place)
    device float* Thm_s            [[buffer(1)]],   // [nz, n_col, 1, nx]
    device float* u_s              [[buffer(2)]],   // [nz, n_col, 1, nx]
    device float* v_s              [[buffer(3)]],   // [nz, n_col, 1, nx]
    device float* w_s              [[buffer(4)]],   // [nz+1, n_col, 1, nx]
    device const float* rho_x      [[buffer(5)]],
    device const float* rtot_x_inv [[buffer(6)]],
    device const float* thm_x_eff  [[buffer(7)]],
    device const float* a_p_s      [[buffer(8)]],   // pres_s - dp_dThm_s * Thm_ref
    device const float* dp_dThm_s  [[buffer(9)]],
    device const float* q_load     [[buffer(10)]],
    device const float* tend_u_sl  [[buffer(11)]],
    device const float* tend_v_sl  [[buffer(12)]],
    device const float* tend_w_sl  [[buffer(13)]],  // [nz-1, n_col, 1, nx]
    device const float* tend_Thm   [[buffer(14)]],
    device const float* rho_dw     [[buffer(15)]],  // [nz-1, ...]
    device const float* rho_tot_w  [[buffer(16)]],
    device const float* thm_w      [[buffer(17)]],
    device const float* dl         [[buffer(18)]],
    device const float* inv_den_b  [[buffer(19)]],  // pre-factored inv_den in diag
    device const float* c_star_b   [[buffer(20)]],  // pre-factored c_star in du
    device const float* dz_c       [[buffer(21)]],  // [nz, dz_cols]
    device const float* dz_w_int   [[buffer(22)]],  // [nz-1, dz_cols]
    device const float* sponge_w   [[buffer(23)]],  // [nz-1]
    device float* fx_acc           [[buffer(24)]],
    device float* fy_acc           [[buffer(25)]],
    device float* fz_acc           [[buffer(26)]],
    constant ulong4& u_p0           [[buffer(27)]],  // [nz, n_col, nx, (dz_cols<<16)|(n_ac<<1)|accum]
    constant float4& f_p           [[buffer(28)]],  // [dt_ac, beta_hevi, gravity, dx]
    device const float* Thm_ref    [[buffer(29)]],  // stage linearization Thm_s
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w >> 16u);
    uint pk = uint(u_p0.w & 0xFFFFu);
    uint n_ac = (pk >> 1u) & 0x7FFFu;
    uint accum = pk & 1u;

    uint local_c = lid / nx;
    uint ix = lid - local_c * nx;
    uint c_tg = 64u / nx;
    uint col = tg_id * c_tg + local_c;
    bool active = (col < n_col);

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint lid_xm1 = local_c * nx + ix_m1;
    uint lid_xp1 = local_c * nx + ix_p1;
    uint M = n_col * nx;
    uint tid = active ? (col * nx + ix) : 0u;
    uint col_dz = (dz_cols > 1u && active) ? col : 0u;

    float dt_ac = f_p.x;
    float beta = f_p.y;
    float gravity = f_p.z;
    float inv_dx = 1.0f / f_p.w;

    threadgroup float tg_P[2048];
    threadgroup float tg_fx[2048];

    float d_star[32];

    for (uint ac = 0u; ac < n_ac; ++ac) {
        if (active) {
            for (uint k = 0u; k < nz; ++k) {
                uint idx = k * M + tid;
                tg_P[k * 64u + lid] = fma(dp_dThm_s[idx], Thm_s[idx] - Thm_ref[idx], a_p_s[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            bool last_ac = (ac + 1u == n_ac);
            float n_ac_f = float(n_ac);
            for (uint k = 0u; k < nz; ++k) {
                uint idx = k * M + tid;
                float p_k0 = tg_P[k * 64u + lid];
                float p_k1 = tg_P[k * 64u + lid_xp1];

                float pgf_u = -(p_k1 - p_k0) * inv_dx * rtot_x_inv[idx];
                float u0 = u_s[idx];
                float u_n = u0 + dt_ac * (tend_u_sl[idx] + pgf_u);

                float fx_k = rho_x[idx] * (1.10f * u_n - 0.10f * u0);
                tg_fx[k * 64u + lid] = fx_k;
                if (accum != 0u) {
                    fx_acc[idx] += fx_k;
                }
                u_s[idx] = u_n;
                if (last_ac) {
                    float v0 = v_s[idx];
                    float tv = tend_v_sl[idx];
                    float v_n = v0 + (n_ac_f * dt_ac) * tv;
                    v_s[idx] = v_n;
                    if (accum != 0u) {
                        fy_acc[idx] += n_ac_f * rho_s[idx] * (v0 + (0.5f * n_ac_f + 0.6f) * dt_ac * tv);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            float p_blend_prev = 0.0f;
            float rtot_blend_prev = 0.0f;
            float fz_old_below = 0.0f;
            float thm_w_below = 0.0f;
            float d_prev = 0.0f;

            for (uint k = 0u; k < nz; ++k) {
                uint idx = k * M + tid;
                uint idx_xm = k * M + col * nx + ix_m1;

                float fx_0 = tg_fx[k * 64u + lid];
                float fx_m = tg_fx[k * 64u + lid_xm1];
                float div_h_rho = (fx_0 - fx_m) * inv_dx;
                float div_h_Thm = (fx_0 * thm_x_eff[idx] - fx_m * thm_x_eff[idx_xm]) * inv_dx;

                float r_cur = rho_s[idx];
                float T_cur = Thm_s[idx];
                float fz_old_above = 0.0f;
                float thm_w_above = 0.0f;
                if (k < nz - 1u) {
                    uint idx_p = (k + 1u) * M + tid;
                    float w_up = w_s[idx_p];
                    fz_old_above = rho_dw[idx] * w_up;
                    float thm_k = T_cur / max(r_cur, 1.0e-8f);
                    float thm_kp = Thm_s[idx_p] / max(rho_s[idx_p], 1.0e-8f);
                    float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                    float beta_up = clamp((fabs(w_up) * (dt_ac / max(dz_w_int[k * dz_cols + col_dz], 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                    thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
                }

                float dz_val = dz_c[k * dz_cols + col_dz];
                float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
                float T_dag = T_cur + dt_ac * (
                    -div_h_Thm
                    - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                    + tend_Thm[idx]
                );
                rho_s[idx] = r_dag;
                Thm_s[idx] = T_dag;

                float ap = a_p_s[idx];
                float dp = dp_dThm_s[idx];
                float p_blend = fma(dp, (1.0f - beta) * T_cur + beta * T_dag - Thm_ref[idx], ap);
                float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load[idx];

                if (k >= 1u) {
                    uint um = k - 1u;
                    uint idx_m = um * M + tid;
                    float dz_w_val = dz_w_int[um * dz_cols + col_dz];
                    float nh_imb = (p_blend - p_blend_prev) / dz_w_val + 0.5f * (rtot_blend + rtot_blend_prev) * gravity;
                    float rdw_m = rho_dw[idx_m];
                    float rtw_m = max(rho_tot_w[idx_m], 1.0e-8f);
                    float rhs_m = dt_ac * (
                        rdw_m * tend_w_sl[idx_m]
                        - (rdw_m / rtw_m) * nh_imb
                        - sponge_w[um] * fz_old_below
                    );
                    float inv_den = inv_den_b[idx_m];
                    d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - dl[idx_m] * d_prev) * inv_den);
                    d_star[um] = d_prev;
                }
                p_blend_prev = p_blend;
                rtot_blend_prev = rtot_blend;
                fz_old_below = fz_old_above;
                thm_w_below = thm_w_above;
            }

            w_s[tid] = 0.0f;
            w_s[nz * M + tid] = 0.0f;

            float dfz_above = 0.0f;
            float thm_w_above = 0.0f;
            for (int m = int(nz) - 2; m >= 0; --m) {
                uint um = uint(m);
                uint idx_m = um * M + tid;
                float dfz_cur = (m == int(nz) - 2) ? d_star[um] : (d_star[um] - c_star_b[idx_m] * dfz_above);
                float rdw_m = rho_dw[idx_m];
                uint w_idx = (um + 1u) * M + tid;
                float fz_old_m = rdw_m * w_s[w_idx];
                float fz_new_m = fz_old_m + dfz_cur;
                w_s[w_idx] = fz_new_m / max(rdw_m, 1.0e-8f);
                if (accum != 0u) {
                    fz_acc[w_idx] += (fz_old_m + beta * dfz_cur);
                }

                uint k_layer = um + 1u;
                uint idx_l = k_layer * M + tid;
                float thm_w_m = thm_w[idx_m];
                float dz_val = dz_c[k_layer * dz_cols + col_dz];
                rho_s[idx_l] = max(rho_s[idx_l] - beta * dt_ac * (dfz_above - dfz_cur) / dz_val, 1.0e-8f);
                Thm_s[idx_l] = Thm_s[idx_l] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) / dz_val;

                dfz_above = dfz_cur;
                thm_w_above = thm_w_m;
            }
            float dz_0 = dz_c[col_dz];
            rho_s[tid] = max(rho_s[tid] - beta * dt_ac * dfz_above / dz_0, 1.0e-8f);
            Thm_s[tid] = Thm_s[tid] - beta * dt_ac * (thm_w_above * dfz_above) / dz_0;
        }
    }
}

kernel void crm_2d_fast_hevi_loop_64(
    device float* rho_s            [[buffer(0)]],
    device float* Thm_s            [[buffer(1)]],
    device float* u_s              [[buffer(2)]],
    device float* v_s              [[buffer(3)]],
    device float* w_s              [[buffer(4)]],
    device const float* rho_x      [[buffer(5)]],
    device const float* rtot_x_inv [[buffer(6)]],
    device const float* thm_x_eff  [[buffer(7)]],
    device const float* a_p_s      [[buffer(8)]],
    device const float* dp_dThm_s  [[buffer(9)]],
    device const float* q_load     [[buffer(10)]],
    device const float* tend_u_sl  [[buffer(11)]],
    device const float* tend_v_sl  [[buffer(12)]],
    device const float* tend_w_sl  [[buffer(13)]],
    device const float* tend_Thm   [[buffer(14)]],
    device const float* rho_dw     [[buffer(15)]],
    device const float* rho_tot_w  [[buffer(16)]],
    device const float* thm_w      [[buffer(17)]],
    device const float* dl         [[buffer(18)]],
    device const float* inv_den_b  [[buffer(19)]],
    device const float* c_star_b   [[buffer(20)]],
    device const float* dz_c       [[buffer(21)]],
    device const float* dz_w_int   [[buffer(22)]],
    device const float* sponge_w   [[buffer(23)]],
    device float* fx_acc           [[buffer(24)]],
    device float* fy_acc           [[buffer(25)]],
    device float* fz_acc           [[buffer(26)]],
    constant ulong4& u_p0           [[buffer(27)]],
    constant float4& f_p           [[buffer(28)]],
    device const float* Thm_ref    [[buffer(29)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w >> 16u);
    uint pk = uint(u_p0.w & 0xFFFFu);
    uint n_ac = (pk >> 1u) & 0x7FFFu;
    uint accum = pk & 1u;

    uint local_c = lid / nx;
    uint ix = lid - local_c * nx;
    uint c_tg = 64u / nx;
    uint col = tg_id * c_tg + local_c;
    bool active = (col < n_col);

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint lid_xm1 = local_c * nx + ix_m1;
    uint lid_xp1 = local_c * nx + ix_p1;
    uint M = n_col * nx;
    uint tid = active ? (col * nx + ix) : 0u;
    uint col_dz = (dz_cols > 1u && active) ? col : 0u;

    float dt_ac = f_p.x;
    float beta = f_p.y;
    float gravity = f_p.z;
    float inv_dx = 1.0f / f_p.w;

    // Total shared memory = 16 KB (4 KB + 12 KB), allowing 2 concurrent threadgroups per core on M1 Max
    threadgroup float tg_P[1024];    // 16 * 64 = 4 KB
    threadgroup float tg_fx[3072];   // 48 * 64 = 12 KB

    float d_star[48];

    for (uint ac = 0u; ac < n_ac; ++ac) {
        bool last_ac = (ac + 1u == n_ac);
        float n_ac_f = float(n_ac);
        for (uint kb = 0u; kb < nz; kb += 16u) {
            uint k_end = min(kb + 16u, nz);
            if (active) {
                for (uint k = kb; k < k_end; ++k) {
                    uint idx = k * M + tid;
                    tg_P[(k - kb) * 64u + lid] = fma(dp_dThm_s[idx], Thm_s[idx] - Thm_ref[idx], a_p_s[idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                for (uint k = kb; k < k_end; ++k) {
                    uint idx = k * M + tid;
                    float p_k0 = tg_P[(k - kb) * 64u + lid];
                    float p_k1 = tg_P[(k - kb) * 64u + lid_xp1];

                    float pgf_u = -(p_k1 - p_k0) * inv_dx * rtot_x_inv[idx];
                    float u0 = u_s[idx];
                    float u_n = u0 + dt_ac * (tend_u_sl[idx] + pgf_u);

                    float fx_k = rho_x[idx] * (1.10f * u_n - 0.10f * u0);
                    tg_fx[k * 64u + lid] = fx_k;
                    if (accum != 0u) {
                        fx_acc[idx] += fx_k;
                    }
                    u_s[idx] = u_n;
                    if (last_ac) {
                        float v0 = v_s[idx];
                        float tv = tend_v_sl[idx];
                        float v_n = v0 + (n_ac_f * dt_ac) * tv;
                        v_s[idx] = v_n;
                        if (accum != 0u) {
                            fy_acc[idx] += n_ac_f * rho_s[idx] * (v0 + (0.5f * n_ac_f + 0.6f) * dt_ac * tv);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            float p_blend_prev = 0.0f;
            float rtot_blend_prev = 0.0f;
            float fz_old_below = 0.0f;
            float thm_w_below = 0.0f;
            float d_prev = 0.0f;

            for (uint k = 0u; k < nz; ++k) {
                uint idx = k * M + tid;
                uint idx_xm = k * M + col * nx + ix_m1;

                float fx_0 = tg_fx[k * 64u + lid];
                float fx_m = tg_fx[k * 64u + lid_xm1];
                float div_h_rho = (fx_0 - fx_m) * inv_dx;
                float div_h_Thm = (fx_0 * thm_x_eff[idx] - fx_m * thm_x_eff[idx_xm]) * inv_dx;

                float r_cur = rho_s[idx];
                float T_cur = Thm_s[idx];
                float fz_old_above = 0.0f;
                float thm_w_above = 0.0f;
                if (k < nz - 1u) {
                    uint idx_p = (k + 1u) * M + tid;
                    float w_up = w_s[idx_p];
                    fz_old_above = rho_dw[idx] * w_up;
                    float thm_k = T_cur / max(r_cur, 1.0e-8f);
                    float thm_kp = Thm_s[idx_p] / max(rho_s[idx_p], 1.0e-8f);
                    float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                    float beta_up = clamp((fabs(w_up) * (dt_ac / max(dz_w_int[k * dz_cols + col_dz], 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                    thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
                }

                float dz_val = dz_c[k * dz_cols + col_dz];
                float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
                float T_dag = T_cur + dt_ac * (
                    -div_h_Thm
                    - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                    + tend_Thm[idx]
                );
                rho_s[idx] = r_dag;
                Thm_s[idx] = T_dag;

                float ap = a_p_s[idx];
                float dp = dp_dThm_s[idx];
                float p_blend = fma(dp, (1.0f - beta) * T_cur + beta * T_dag - Thm_ref[idx], ap);
                float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load[idx];

                if (k >= 1u) {
                    uint um = k - 1u;
                    uint idx_m = um * M + tid;
                    float dz_w_val = dz_w_int[um * dz_cols + col_dz];
                    float nh_imb = (p_blend - p_blend_prev) / dz_w_val + 0.5f * (rtot_blend + rtot_blend_prev) * gravity;
                    float rdw_m = rho_dw[idx_m];
                    float rtw_m = max(rho_tot_w[idx_m], 1.0e-8f);
                    float rhs_m = dt_ac * (
                        rdw_m * tend_w_sl[idx_m]
                        - (rdw_m / rtw_m) * nh_imb
                        - sponge_w[um] * fz_old_below
                    );
                    float inv_den = inv_den_b[idx_m];
                    d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - dl[idx_m] * d_prev) * inv_den);
                    d_star[um] = d_prev;
                }
                p_blend_prev = p_blend;
                rtot_blend_prev = rtot_blend;
                fz_old_below = fz_old_above;
                thm_w_below = thm_w_above;
            }

            w_s[tid] = 0.0f;
            w_s[nz * M + tid] = 0.0f;

            float dfz_above = 0.0f;
            float thm_w_above = 0.0f;
            for (int m = int(nz) - 2; m >= 0; --m) {
                uint um = uint(m);
                uint idx_m = um * M + tid;
                float dfz_cur = (m == int(nz) - 2) ? d_star[um] : (d_star[um] - c_star_b[idx_m] * dfz_above);
                float rdw_m = rho_dw[idx_m];
                uint w_idx = (um + 1u) * M + tid;
                float fz_old_m = rdw_m * w_s[w_idx];
                float fz_new_m = fz_old_m + dfz_cur;
                w_s[w_idx] = fz_new_m / max(rdw_m, 1.0e-8f);
                if (accum != 0u) {
                    fz_acc[w_idx] += (fz_old_m + beta * dfz_cur);
                }

                uint k_layer = um + 1u;
                uint idx_l = k_layer * M + tid;
                float thm_w_m = thm_w[idx_m];
                float dz_val = dz_c[k_layer * dz_cols + col_dz];
                rho_s[idx_l] = max(rho_s[idx_l] - beta * dt_ac * (dfz_above - dfz_cur) / dz_val, 1.0e-8f);
                Thm_s[idx_l] = Thm_s[idx_l] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) / dz_val;

                dfz_above = dfz_cur;
                thm_w_above = thm_w_m;
            }
            float dz_0 = dz_c[col_dz];
            rho_s[tid] = max(rho_s[tid] - beta * dt_ac * dfz_above / dz_0, 1.0e-8f);
            Thm_s[tid] = Thm_s[tid] - beta * dt_ac * (thm_w_above * dfz_above) / dz_0;
        }
    }
}

// 128-thread fused 2D acoustic-HEVI loop for RCE_large (`ny == 1, nx in {64, 128}, nz <= 64`).
// Uses only 512 bytes of threadgroup SRAM (`tg_row[128]`) for peak occupancy on Apple Silicon & A100.
kernel void crm_2d_fast_hevi_loop_tg128(
    device float* rho_s            [[buffer(0)]],
    device float* Thm_s            [[buffer(1)]],
    device float* u_s              [[buffer(2)]],
    device float* v_s              [[buffer(3)]],
    device float* w_s              [[buffer(4)]],
    device const float* rho_x      [[buffer(5)]],
    device const float* rtot_x_inv [[buffer(6)]],
    device const float* thm_x_eff  [[buffer(7)]],
    device const float* a_p_s      [[buffer(8)]],
    device const float* dp_dThm_s  [[buffer(9)]],
    device const float* q_load     [[buffer(10)]],
    device const float* tend_u_sl  [[buffer(11)]],
    device const float* tend_v_sl  [[buffer(12)]],
    device const float* tend_w_sl  [[buffer(13)]],
    device const float* tend_Thm   [[buffer(14)]],
    device const float* rho_dw     [[buffer(15)]],
    device const float* rho_tot_w  [[buffer(16)]],
    device const float* thm_w      [[buffer(17)]],
    device const float* dl         [[buffer(18)]],
    device const float* inv_den_b  [[buffer(19)]],
    device const float* c_star_b   [[buffer(20)]],
    device const float* dz_c       [[buffer(21)]],
    device const float* dz_w_int   [[buffer(22)]],
    device const float* sponge_w   [[buffer(23)]],
    device float* fx_acc           [[buffer(24)]],
    device float* fy_acc           [[buffer(25)]],
    device float* fz_acc           [[buffer(26)]],
    constant ulong4& u_p0          [[buffer(27)]],
    constant float4& f_p           [[buffer(28)]],
    device const float* Thm_ref    [[buffer(29)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w >> 16u);
    uint pk = uint(u_p0.w & 0xFFFFu);
    uint n_ac = (pk >> 1u) & 0x7FFFu;
    uint accum = pk & 1u;

    uint local_c = lid / nx;
    uint ix = lid - local_c * nx;
    uint c_tg = 128u / nx;
    uint col = tg_id * c_tg + local_c;
    bool active = (col < n_col);

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint lid_xm1 = local_c * nx + ix_m1;
    uint lid_xp1 = local_c * nx + ix_p1;
    uint M = n_col * nx;
    uint tid = active ? (col * nx + ix) : 0u;
    uint col_dz = (dz_cols > 1u && active) ? col : 0u;

    float dt_ac = f_p.x;
    float beta = f_p.y;
    float gravity = f_p.z;
    float inv_dx = 1.0f / f_p.w;

    threadgroup float tg_row[128];
    float d_star[64];

    for (uint ac = 0u; ac < n_ac; ++ac) {
        bool last_ac = (ac + 1u == n_ac);
        float n_ac_f = float(n_ac);

        float p_blend_prev = 0.0f;
        float rtot_blend_prev = 0.0f;
        float fz_old_below = 0.0f;
        float thm_w_below = 0.0f;
        float d_prev = 0.0f;

        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + tid;
            float r_cur = active ? rho_s[idx] : 1.0f;
            float T_cur = active ? Thm_s[idx] : 300.0f;
            float T_ref_k = active ? Thm_ref[idx] : 300.0f;
            float ap = active ? a_p_s[idx] : 0.0f;
            float dp = active ? dp_dThm_s[idx] : 0.0f;
            float p_k0 = fma(dp, T_cur - T_ref_k, ap);
            tg_row[lid] = p_k0;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float fx_0 = 0.0f;
            if (active) {
                float p_k1 = tg_row[lid_xp1];
                float pgf_u = -(p_k1 - p_k0) * inv_dx * rtot_x_inv[idx];
                float u0 = u_s[idx];
                float u_n = u0 + dt_ac * (tend_u_sl[idx] + pgf_u);
                fx_0 = rho_x[idx] * (1.10f * u_n - 0.10f * u0);
                if (accum != 0u) {
                    fx_acc[idx] += fx_0;
                }
                u_s[idx] = u_n;
                if (last_ac) {
                    float v0 = v_s[idx];
                    float tv = tend_v_sl[idx];
                    float v_n = v0 + (n_ac_f * dt_ac) * tv;
                    v_s[idx] = v_n;
                    if (accum != 0u) {
                        fy_acc[idx] += n_ac_f * r_cur * (v0 + (0.5f * n_ac_f + 0.6f) * dt_ac * tv);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_row[lid] = fx_0;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                uint idx_xm = k * M + col * nx + ix_m1;
                float fx_m = tg_row[lid_xm1];
                float div_h_rho = (fx_0 - fx_m) * inv_dx;
                float div_h_Thm = (fx_0 * thm_x_eff[idx] - fx_m * thm_x_eff[idx_xm]) * inv_dx;

                float fz_old_above = 0.0f;
                float thm_w_above = 0.0f;
                if (k < nz - 1u) {
                    uint idx_p = (k + 1u) * M + tid;
                    float w_up = w_s[idx_p];
                    fz_old_above = rho_dw[idx] * w_up;
                    float thm_k = T_cur / max(r_cur, 1.0e-8f);
                    float thm_kp = Thm_s[idx_p] / max(rho_s[idx_p], 1.0e-8f);
                    float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                    float beta_up = clamp((fabs(w_up) * (dt_ac / max(dz_w_int[k * dz_cols + col_dz], 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                    thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
                }

                float dz_val = dz_c[k * dz_cols + col_dz];
                float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
                float T_dag = T_cur + dt_ac * (
                    -div_h_Thm
                    - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                    + tend_Thm[idx]
                );
                rho_s[idx] = r_dag;
                Thm_s[idx] = T_dag;

                float p_blend = fma(dp, (1.0f - beta) * T_cur + beta * T_dag - T_ref_k, ap);
                float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load[idx];

                if (k >= 1u) {
                    uint um = k - 1u;
                    uint idx_m = um * M + tid;
                    float dz_w_val = dz_w_int[um * dz_cols + col_dz];
                    float nh_imb = (p_blend - p_blend_prev) / dz_w_val + 0.5f * (rtot_blend + rtot_blend_prev) * gravity;
                    float rdw_m = rho_dw[idx_m];
                    float rtw_m = max(rho_tot_w[idx_m], 1.0e-8f);
                    float rhs_m = dt_ac * (
                        rdw_m * tend_w_sl[idx_m]
                        - (rdw_m / rtw_m) * nh_imb
                        - sponge_w[um] * fz_old_below
                    );
                    float inv_den = inv_den_b[idx_m];
                    d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - dl[idx_m] * d_prev) * inv_den);
                    d_star[um] = d_prev;
                }
                p_blend_prev = p_blend;
                rtot_blend_prev = rtot_blend;
                fz_old_below = fz_old_above;
                thm_w_below = thm_w_above;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            w_s[tid] = 0.0f;
            w_s[nz * M + tid] = 0.0f;

            float dfz_above = 0.0f;
            float thm_w_above = 0.0f;
            for (int m = int(nz) - 2; m >= 0; --m) {
                uint um = uint(m);
                uint idx_m = um * M + tid;
                float dfz_cur = (m == int(nz) - 2) ? d_star[um] : (d_star[um] - c_star_b[idx_m] * dfz_above);
                float rdw_m = rho_dw[idx_m];
                uint w_idx = (um + 1u) * M + tid;
                float fz_old_m = rdw_m * w_s[w_idx];
                float fz_new_m = fz_old_m + dfz_cur;
                w_s[w_idx] = fz_new_m / max(rdw_m, 1.0e-8f);
                if (accum != 0u) {
                    fz_acc[w_idx] += (fz_old_m + beta * dfz_cur);
                }

                uint k_layer = um + 1u;
                uint idx_l = k_layer * M + tid;
                float thm_w_m = thm_w[idx_m];
                float dz_val = dz_c[k_layer * dz_cols + col_dz];
                rho_s[idx_l] = max(rho_s[idx_l] - beta * dt_ac * (dfz_above - dfz_cur) / dz_val, 1.0e-8f);
                Thm_s[idx_l] = Thm_s[idx_l] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) / dz_val;

                dfz_above = dfz_cur;
                thm_w_above = thm_w_m;
            }
            float dz_0 = dz_c[col_dz];
            rho_s[tid] = max(rho_s[tid] - beta * dt_ac * dfz_above / dz_0, 1.0e-8f);
            Thm_s[tid] = Thm_s[tid] - beta * dt_ac * (thm_w_above * dfz_above) / dz_0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 10b. Zero-Shared-Memory SIMD-Shuffle Fused 2D CRM Kernels
//      (ny == 1, nx in {2,4,8,16,32}, nz <= 48, 0 KB threadgroup memory)
// =========================================================================

kernel void crm_2d_stage_prep_simd(
    device const float* rho_s      [[buffer(0)]],
    device const float* Thm_s      [[buffer(1)]],
    device const float* u_s        [[buffer(2)]],
    device const float* v_s        [[buffer(3)]],
    device const float* w_s        [[buffer(4)]],
    device const float* q_n_in     [[buffer(5)]],
    device const float* q_p_in     [[buffer(6)]],
    device const float* du_sgs     [[buffer(7)]],
    device const float* dv_sgs     [[buffer(8)]],
    device const float* dw_sgs     [[buffer(9)]],
    device const float* dz_c       [[buffer(10)]],
    device const float* dz_w_int   [[buffer(11)]],
    device const float* sponge_c   [[buffer(12)]],
    device const float* sponge_w   [[buffer(13)]],
    device float4* stage_c0        [[buffer(14)]],  // [nz, M] (a_p_s, dp_dThm_s, rho_x, rtot_x_inv)
    device float4* stage_c1        [[buffer(15)]],  // [nz, M] (thm_x_eff, tend_u_sl, tend_v_sl, q_load)
    device float4* stage_w0        [[buffer(16)]],  // [nz-1, M] (rho_dw, rho_tot_w, thm_w, tend_w_sl)
    device float4* stage_w1        [[buffer(17)]],  // [nz-1, M] (dl, inv_den, c_star, 0)
    constant ulong4& u_p0          [[buffer(18)]],  // [nz, n_col, nx, (ws3_v<<16)|dz_cols]
    constant float4& f_p0          [[buffer(19)]],  // [p_ref, r_d, gamma_d, dx]
    constant float4& f_p1          [[buffer(20)]],  // [dt_ac, beta_hevi, gravity, 0]
    device float* Thm_ref          [[buffer(21)]],
    uint gid                       [[thread_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w) & 0xFFFFu;
    bool ws3_v = ((uint(u_p0.w) >> 16u) & 1u) != 0u;  // enable_crm_ws3_vertical_momentum

    uint col = gid / nx;
    uint ix = gid - col * nx;
    bool active = (col < n_col);
    uint col_s = active ? col : 0u;
    uint M = n_col * nx;
    uint tid = col_s * nx + ix;
    uint col_dz = (dz_cols > 1u) ? col_s : 0u;

    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm2 = ushort(lane_base + ((ix + nx - 2u) & mask));
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask));

    float p_ref   = f_p0.x;
    float r_d     = f_p0.y;
    float gamma_d = f_p0.z;
    float inv_dx  = 1.0f / f_p0.w;
    float dt_ac   = f_p1.x;
    float beta    = f_p1.y;
    float gravity = f_p1.z;
    float dtau_2d = f_p1.w;
    float bdt2    = (beta * dt_ac) * (beta * dt_ac);
    float inv_nx  = 1.0f / float(nx);

    float r_cur = rho_s[tid];
    float T_cur = Thm_s[tid];
    float q_cur = 1.0f + q_n_in[tid] + q_p_in[tid];
    float u_cur = u_s[tid];
    float v_cur = v_s[tid];
    float thm_cur = T_cur / max(r_cur, 1.0e-8f);
    float p_cur = p_ref * pow(max((r_d * T_cur) / p_ref, 1.0e-7f), gamma_d);
    float dp_cur = gamma_d * p_cur / max(T_cur, 1.0e-6f);
    float ap_cur = p_cur;
    float rtot_cur = r_cur * q_cur;
    float dz_cur = dz_c[col_dz];

    float w_prev2 = 0.0f;
    float w_below = w_s[tid];
    float w_cur   = w_s[M + tid];

    float r_prev = 0.0f, q_prev = 0.0f, u_prev = 0.0f, v_prev = 0.0f;
    float thm_prev = 0.0f, rtot_prev = 0.0f, dp_prev = 0.0f, dz_prev = 1.0f;
    float w_ux_dn = 0.0f;
    float wue_dn = 0.0f, wve_dn = 0.0f, uf_dn = 0.0f, vf_dn = 0.0f;
    float thw_prev_m = 0.0f;
    float c_prev = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;

        float r_next = 0.0f, T_next = 0.0f, q_next = 0.0f, u_next = 0.0f, v_next = 0.0f;
        float thm_next = 0.0f, dp_next = 0.0f, ap_next = 0.0f, rtot_next = 0.0f, dz_next = 1.0f;
        if (k + 1u < nz) {
            uint idx_n = (k + 1u) * M + tid;
            r_next = rho_s[idx_n];
            T_next = Thm_s[idx_n];
            q_next = 1.0f + q_n_in[idx_n] + q_p_in[idx_n];
            u_next = u_s[idx_n];
            v_next = v_s[idx_n];
            thm_next = T_next / max(r_next, 1.0e-8f);
            float p_n = p_ref * pow(max((r_d * T_next) / p_ref, 1.0e-7f), gamma_d);
            dp_next = gamma_d * p_n / max(T_next, 1.0e-6f);
            ap_next = p_n;
            rtot_next = r_next * q_next;
            dz_next = dz_c[(k + 1u) * dz_cols + col_dz];
        }

        float r_xp1 = simd_shuffle(r_cur, l_xp1);
        float rtot_xp1 = simd_shuffle(rtot_cur, l_xp1);
        float rho_x_v = 0.5f * (r_cur + r_xp1);
        float rtot_xi = 1.0f / max(0.5f * (rtot_cur + rtot_xp1), 1.0e-8f);

        float th_xm1 = simd_shuffle(thm_cur, l_xm1);
        float th_xp1 = simd_shuffle(thm_cur, l_xp1);
        float th_xp2 = simd_shuffle(thm_cur, l_xp2);
        float sgn_u = (u_cur > 0.0f) ? 1.0f : ((u_cur < 0.0f) ? -1.0f : 0.0f);
        float thm_xe = (
            (-th_xm1 + 7.0f * thm_cur + 7.0f * th_xp1 - th_xp2)
            + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * thm_cur - th_xm1)
        ) * (1.0f / 12.0f);

        float u_xm2 = simd_shuffle(u_cur, l_xm2);
        float u_xm1 = simd_shuffle(u_cur, l_xm1);
        float u_xp1 = simd_shuffle(u_cur, l_xp1);
        float u_xp2 = simd_shuffle(u_cur, l_xp2);
        float v_xm2 = simd_shuffle(v_cur, l_xm2);
        float v_xm1 = simd_shuffle(v_cur, l_xm1);
        float v_xp1 = simd_shuffle(v_cur, l_xp1);
        float v_xp2 = simd_shuffle(v_cur, l_xp2);

        float u_c_left  = 0.5f * (u_cur + u_xm1);
        float u_c_right = 0.5f * (u_cur + u_xp1);
        float adv_u = -(
            u_c_right * (ws3_face(u_xm1, u_cur, u_xp1, u_xp2, u_c_right) - u_cur)
            - u_c_left * (ws3_face(u_xm2, u_xm1, u_cur, u_xp1, u_c_left) - u_cur)
        ) * inv_dx;
        float adv_v = -(
            u_cur * (ws3_face(v_xm1, v_cur, v_xp1, v_xp2, u_cur) - v_cur)
            - u_xm1 * (ws3_face(v_xm2, v_xm1, v_cur, v_xp1, u_xm1) - v_cur)
        ) * inv_dx;

        float w_ux_up = 0.0f;
        float vadv_u = 0.0f;
        float vadv_v = 0.0f;
        float wue_up = 0.0f, wve_up = 0.0f, uf_up = 0.0f, vf_up = 0.0f;
        if (ws3_v) {
            if (k + 1u < nz) {
                float idzw_up = 1.0f / dz_w_int[k * dz_cols + col_dz];
                float w_cur_xp1 = simd_shuffle(w_cur, l_xp1);
                wue_up = 0.5f * (w_cur + w_cur_xp1);
                wve_up = w_cur;
                wue_up /= ((dtau_2d > 0.0f) ? max(1.0f, fabs(wue_up) * (dtau_2d / 0.45f) * idzw_up) : 1.0f);
                wve_up /= ((dtau_2d > 0.0f) ? max(1.0f, fabs(wve_up) * (dtau_2d / 0.45f) * idzw_up) : 1.0f);
                if (k > 0u && k + 2u < nz) {
                    uf_up = ws3_face(u_prev, u_cur, u_next, u_s[(k + 2u) * M + tid], wue_up);
                    vf_up = ws3_face(v_prev, v_cur, v_next, v_s[(k + 2u) * M + tid], wve_up);
                } else {
                    uf_up = 0.5f * (u_cur + u_next);
                    vf_up = 0.5f * (v_cur + v_next);
                }
            }
            vadv_u = -(wue_up * (uf_up - u_cur) - wue_dn * (uf_dn - u_cur)) / dz_cur;
            vadv_v = -(wve_up * (vf_up - v_cur) - wve_dn * (vf_dn - v_cur)) / dz_cur;
        } else {
            if (k + 1u < nz) {
                float dzw_up = dz_w_int[k * dz_cols + col_dz];
                float w_cur_xp1 = simd_shuffle(w_cur, l_xp1);
                w_ux_up = 0.5f * (w_cur + w_cur_xp1);
                if (w_ux_up < 0.0f) {
                    float lim = (dtau_2d > 0.0f) ? max(1.0f, (-w_ux_up) * (dtau_2d / 0.45f) / dzw_up) : 1.0f;
                    vadv_u += (-w_ux_up / lim) * (u_next - u_cur) / dzw_up;
                }
                if (w_cur < 0.0f) {
                    float lim = (dtau_2d > 0.0f) ? max(1.0f, (-w_cur) * (dtau_2d / 0.45f) / dzw_up) : 1.0f;
                    vadv_v += (-w_cur / lim) * (v_next - v_cur) / dzw_up;
                }
            }
            if (k > 0u) {
                float dzw_dn = dz_w_int[(k - 1u) * dz_cols + col_dz];
                if (w_ux_dn > 0.0f) {
                    float lim = (dtau_2d > 0.0f) ? max(1.0f, w_ux_dn * (dtau_2d / 0.45f) / dzw_dn) : 1.0f;
                    vadv_u += (-w_ux_dn / lim) * (u_cur - u_prev) / dzw_dn;
                }
                if (w_below > 0.0f) {
                    float lim = (dtau_2d > 0.0f) ? max(1.0f, w_below * (dtau_2d / 0.45f) / dzw_dn) : 1.0f;
                    vadv_v += (-w_below / lim) * (v_cur - v_prev) / dzw_dn;
                }
            }
        }

        float sp = sponge_c[k];
        float damp_u = 0.0f;
        float damp_v = 0.0f;
        if (sp > 0.0f) {
            float usum = u_cur;
            float vsum = v_cur;
            for (uint s = 1u; s < nx; s <<= 1u) {
                usum += simd_shuffle_xor(usum, ushort(s));
                vsum += simd_shuffle_xor(vsum, ushort(s));
            }
            damp_u = sp * (u_cur - usum * inv_nx);
            damp_v = sp * (v_cur - vsum * inv_nx);
        }

        float tu_sl = adv_u + vadv_u + du_sgs[idx] - damp_u;
        float tv_sl = adv_v + vadv_v + dv_sgs[idx] - damp_v;

        if (active) {
            stage_c0[idx] = float4(ap_cur, dp_cur, rho_x_v, rtot_xi);
            stage_c1[idx] = float4(thm_xe, tu_sl, tv_sl, q_cur);
            Thm_ref[idx] = T_cur;
        }

        if (k >= 1u) {
            uint m = k - 1u;
            uint midx = m * M + tid;
            float u_w_right = 0.5f * (u_prev + u_cur);
            float u_w_left  = simd_shuffle(u_w_right, l_xm1);

            float w_int = w_below;
            float w_xm2 = simd_shuffle(w_int, l_xm2);
            float w_xm1 = simd_shuffle(w_int, l_xm1);
            float w_xp1 = simd_shuffle(w_int, l_xp1);
            float w_xp2 = simd_shuffle(w_int, l_xp2);
            float adv_w_h = -(
                u_w_right * (ws3_face(w_xm1, w_int, w_xp1, w_xp2, u_w_right) - w_int)
                - u_w_left * (ws3_face(w_xm2, w_xm1, w_int, w_xp1, u_w_left) - w_int)
            ) * inv_dx;

            float dw_dz_dn = (w_int - w_prev2) / dz_prev;
            float dw_dz_up = (w_cur - w_int) / dz_cur;
            float w_pos_2d = max(w_int, 0.0f);
            float w_neg_2d = min(w_int, 0.0f);
            float lim_p2d = (dtau_2d > 0.0f) ? max(1.0f, w_pos_2d * (dtau_2d / 0.50f) / dz_prev) : 1.0f;
            float lim_n2d = (dtau_2d > 0.0f) ? max(1.0f, (-w_neg_2d) * (dtau_2d / 0.50f) / dz_cur) : 1.0f;
            float adv_w_v = -((w_pos_2d / lim_p2d) * dw_dz_dn + (w_neg_2d / lim_n2d) * dw_dz_up);
            float tw_sl = adv_w_h + adv_w_v + dw_sgs[idx];

            float rdw = 0.5f * (r_prev + r_cur);
            float rtw = 0.5f * (rtot_prev + rtot_cur);
            float thw = 0.5f * (thm_prev + thm_cur);
            float dz_wm = dz_w_int[m * dz_cols + col_dz];

            float fac_p = bdt2 * (rdw / (rtw * dz_wm));
            float fac_g = bdt2 * (0.5f * gravity * (rdw / rtw));
            float c_dn = dp_prev / dz_prev;
            float c_up = dp_cur / dz_cur;

            float diag_m = max(
                1.0f + dt_ac * sponge_w[m] + fac_p * thw * (c_up + c_dn) + fac_g * (q_cur / dz_cur - q_prev / dz_prev),
                0.5f
            );
            float dl_m = (m > 0u) ? (-fac_p * c_dn * thw_prev_m + fac_g * (q_prev / dz_prev)) : 0.0f;
            float du_m = (m + 1u < nz - 1u)
                ? (-fac_p * c_up * (0.5f * (thm_cur + thm_next)) - fac_g * (q_cur / dz_cur))
                : 0.0f;

            float inv_den = 1.0f / max((m == 0u) ? diag_m : (diag_m - dl_m * c_prev), 1.0e-6f);
            c_prev = (m + 1u < nz - 1u) ? (du_m * inv_den) : 0.0f;
            thw_prev_m = thw;

            if (active) {
                stage_w0[midx] = float4(rdw, rtw, thw, tw_sl);
                stage_w1[midx] = float4(dl_m, inv_den, c_prev, 0.0f);
            }
        }

        r_prev = r_cur; q_prev = q_cur; u_prev = u_cur; v_prev = v_cur;
        thm_prev = thm_cur; rtot_prev = rtot_cur; dp_prev = dp_cur; dz_prev = dz_cur;
        w_ux_dn = w_ux_up;
        wue_dn = wue_up; wve_dn = wve_up; uf_dn = uf_up; vf_dn = vf_up;

        r_cur = r_next; T_cur = T_next; q_cur = q_next; u_cur = u_next; v_cur = v_next;
        thm_cur = thm_next; dp_cur = dp_next; ap_cur = ap_next; rtot_cur = rtot_next; dz_cur = dz_next;
        w_prev2 = w_below;
        w_below = w_cur;
        w_cur = (k + 2u <= nz) ? w_s[(k + 2u) * M + tid] : 0.0f;
    }
}

kernel void crm_2d_fast_hevi_simd(
    device const float* rho0       [[buffer(0)]],
    device const float* Thm0       [[buffer(1)]],
    device const float* u0_in      [[buffer(2)]],
    device const float* v0_in      [[buffer(3)]],
    device const float* w0_in      [[buffer(4)]],
    device float* rho_s            [[buffer(5)]],
    device float* Thm_s            [[buffer(6)]],
    device float* u_s              [[buffer(7)]],
    device float* v_s              [[buffer(8)]],
    device float* w_s              [[buffer(9)]],
    device const float4* stage_c0  [[buffer(10)]],  // (a_p_s, dp_dThm_s, rho_x, rtot_x_inv)
    device const float4* stage_c1  [[buffer(11)]],  // (thm_x_eff, tend_u_sl, tend_v_sl, q_load)
    device const float4* stage_w0  [[buffer(12)]],  // (rho_dw, rho_tot_w, thm_w, tend_w_sl)
    device const float4* stage_w1  [[buffer(13)]],  // (dl, inv_den, c_star, 0)
    device const float* tend_Thm   [[buffer(14)]],
    device const float* dz_c       [[buffer(15)]],
    device const float* dz_w_int   [[buffer(16)]],
    device const float* sponge_w   [[buffer(17)]],
    device float* fx_acc           [[buffer(18)]],
    device float* fz_acc           [[buffer(19)]],
    constant ulong4& u_p0          [[buffer(20)]],  // [nz, n_col, nx, (dz_cols<<16)|(n_ac<<1)|accum]
    constant float4& f_p           [[buffer(21)]],  // [dt_ac, beta_hevi, gravity, dx]
    device const float* Thm_ref    [[buffer(22)]],
    uint gid                       [[thread_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w >> 16u);
    uint pk = uint(u_p0.w & 0xFFFFu);
    uint n_ac = (pk >> 1u) & 0x7FFFu;
    uint accum = pk & 1u;

    uint col = gid / nx;
    uint ix = gid - col * nx;
    bool active = (col < n_col);
    uint col_s = active ? col : 0u;
    uint M = n_col * nx;
    uint tid = col_s * nx + ix;
    uint col_dz = (dz_cols > 1u) ? col_s : 0u;

    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));

    float dt_ac   = f_p.x;
    float beta    = f_p.y;
    float gravity = f_p.z;
    float inv_dx  = 1.0f / f_p.w;
    float n_ac_f  = float(n_ac);
    float inv_nac = 1.0f / n_ac_f;

    // 0 KB threadgroup memory => maximum SIMD occupancy & full global-load latency hiding on Apple GPU
    float d_star[64];

    for (uint ac = 0u; ac < n_ac; ++ac) {
        bool first_ac = (ac == 0u);
        bool last_ac  = (ac + 1u == n_ac);

        float p_blend_prev = 0.0f;
        float rtot_blend_prev = 0.0f;
        float fz_old_below = 0.0f;
        float thm_w_below = 0.0f;
        float d_prev = 0.0f;
        float4 w0_below = float4(0.0f);

        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + tid;
            float4 c0 = stage_c0[idx];
            float4 c1 = stage_c1[idx];

            float r_cur = first_ac ? rho0[idx] : rho_s[idx];
            float T_cur = first_ac ? Thm0[idx] : Thm_s[idx];
            float u_old = first_ac ? u0_in[idx] : u_s[idx];
            float T_ref_k = Thm_ref[idx];

            float ap = c0.x;
            float dp = c0.y;
            float p_k0 = fma(dp, T_cur - T_ref_k, ap);
            float p_k1 = simd_shuffle(p_k0, l_xp1);

            float pgf_u = -(p_k1 - p_k0) * inv_dx * c0.w;
            float u_n = u_old + dt_ac * (c1.y + pgf_u);
            float fx_k = c0.z * (1.10f * u_n - 0.10f * u_old);
            float fx_thm_k = fx_k * c1.x;

            float fx_m = simd_shuffle(fx_k, l_xm1);
            float fx_thm_m = simd_shuffle(fx_thm_k, l_xm1);

            if (active) {
                u_s[idx] = u_n;
                if (accum != 0u) {
                    float fx_sum = first_ac ? fx_k : (fx_acc[idx] + fx_k);
                    fx_acc[idx] = last_ac ? (fx_sum * inv_nac) : fx_sum;
                }
                if (last_ac) {
                    v_s[idx] = v0_in[idx] + (n_ac_f * dt_ac) * c1.z;
                }
            }

            float div_h_rho = (fx_k - fx_m) * inv_dx;
            float div_h_Thm = (fx_thm_k - fx_thm_m) * inv_dx;

            float4 w0_ab = float4(0.0f);
            float fz_old_above = 0.0f;
            float thm_w_above = 0.0f;
            if (k + 1u < nz) {
                uint idx_p = (k + 1u) * M + tid;
                w0_ab = stage_w0[idx];
                float w_ab = first_ac ? w0_in[idx_p] : w_s[idx_p];
                fz_old_above = w0_ab.x * w_ab;
                float r_next = first_ac ? rho0[idx_p] : rho_s[idx_p];
                float T_next = first_ac ? Thm0[idx_p] : Thm_s[idx_p];
                float thm_k = T_cur / max(r_cur, 1.0e-8f);
                float thm_kp = T_next / max(r_next, 1.0e-8f);
                float sgn_up = (w_ab > 0.0f) ? 1.0f : ((w_ab < 0.0f) ? -1.0f : 0.0f);
                float beta_up = clamp((fabs(w_ab) * (dt_ac / max(dz_w_int[k * dz_cols + col_dz], 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
            }

            float dz_val = dz_c[k * dz_cols + col_dz];
            float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
            float T_dag = T_cur + dt_ac * (
                -div_h_Thm
                - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                + tend_Thm[idx]
            );
            if (active) {
                rho_s[idx] = r_dag;
                Thm_s[idx] = T_dag;
            }

            float p_blend = fma(dp, (1.0f - beta) * T_cur + beta * T_dag - T_ref_k, ap);
            float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * c1.w;

            if (k >= 1u) {
                uint um = k - 1u;
                uint idx_m = um * M + tid;
                float4 w1_m = stage_w1[idx_m];
                float dz_w_val = dz_w_int[um * dz_cols + col_dz];
                float nh_imb = (p_blend - p_blend_prev) / dz_w_val + 0.5f * (rtot_blend + rtot_blend_prev) * gravity;
                float rdw_m = w0_below.x;
                float rtw_m = max(w0_below.y, 1.0e-8f);
                float rhs_m = dt_ac * (
                    rdw_m * w0_below.w
                    - (rdw_m / rtw_m) * nh_imb
                    - sponge_w[um] * fz_old_below
                );
                float inv_den = w1_m.y;
                d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - w1_m.x * d_prev) * inv_den);
                d_star[um] = d_prev;
            }

            p_blend_prev = p_blend;
            rtot_blend_prev = rtot_blend;
            fz_old_below = fz_old_above;
            thm_w_below = thm_w_above;
            w0_below = w0_ab;
        }

        if (active) {
            w_s[tid] = 0.0f;
            w_s[nz * M + tid] = 0.0f;
            if (accum != 0u && first_ac) {
                fz_acc[tid] = 0.0f;
                fz_acc[nz * M + tid] = 0.0f;
            }

            float dfz_above = 0.0f;
            float thm_w_above = 0.0f;
            for (int m = int(nz) - 2; m >= 0; --m) {
                uint um = uint(m);
                uint idx_m = um * M + tid;
                float4 w0_m = stage_w0[idx_m];
                float4 w1_m = stage_w1[idx_m];
                float dfz_cur = (m == int(nz) - 2) ? d_star[um] : (d_star[um] - w1_m.z * dfz_above);
                float rdw_m = w0_m.x;
                uint w_idx = (um + 1u) * M + tid;
                float fz_old_m = rdw_m * (first_ac ? w0_in[w_idx] : w_s[w_idx]);
                float fz_new_m = fz_old_m + dfz_cur;
                w_s[w_idx] = fz_new_m / max(rdw_m, 1.0e-8f);
                if (accum != 0u) {
                    float fz_val = fz_old_m + beta * dfz_cur;
                    float fz_sum = first_ac ? fz_val : (fz_acc[w_idx] + fz_val);
                    fz_acc[w_idx] = last_ac ? (fz_sum * inv_nac) : fz_sum;
                }

                uint k_layer = um + 1u;
                uint idx_l = k_layer * M + tid;
                float thm_w_m = w0_m.z;
                float dz_val = dz_c[k_layer * dz_cols + col_dz];
                rho_s[idx_l] = max(rho_s[idx_l] - beta * dt_ac * (dfz_above - dfz_cur) / dz_val, 1.0e-8f);
                Thm_s[idx_l] = Thm_s[idx_l] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) / dz_val;

                dfz_above = dfz_cur;
                thm_w_above = thm_w_m;
            }
            float dz_0 = dz_c[col_dz];
            rho_s[tid] = max(rho_s[tid] - beta * dt_ac * dfz_above / dz_0, 1.0e-8f);
            Thm_s[tid] = Thm_s[tid] - beta * dt_ac * (thm_w_above * dfz_above) / dz_0;
        }
    }
}

// Fused single-launch 3-stage 2D RK3-HEVI (`nz <= 64`, `nx <= 32`, `32 % nx == 0`, 26 buffers).
// Full-occupancy single-launch multi-substep 3-stage WS-RK3 + HEVI kernel:
// Uses `d_star[64]` (256 B) only, direct 3-bank ping-pong (zero copy), 1-float4 Backward stage read,
// and precomputed `inv_dz_c`/`inv_dz_w` (zero divisions inside the inner acoustic loop).
kernel void crm_2d_rk3_stage_fused_simd(
    device const float* rho0       [[buffer(0)]],
    device const float* Thm0       [[buffer(1)]],
    device const float* u0_in      [[buffer(2)]],
    device const float* v0_in      [[buffer(3)]],
    device const float* w0_in      [[buffer(4)]],
    device float* rho_s            [[buffer(5)]],
    device float* Thm_s            [[buffer(6)]],
    device float* u_s              [[buffer(7)]],
    device float* v_s              [[buffer(8)]],
    device float* w_s              [[buffer(9)]],
    device float* rho_b2           [[buffer(10)]],
    device float* Thm_b2           [[buffer(11)]],
    device float* u_b2             [[buffer(12)]],
    device float* v_b2             [[buffer(13)]],
    device float* w_b2             [[buffer(14)]],
    device const float* q_n_in     [[buffer(15)]],
    device const float* q_p_in     [[buffer(16)]],
    device const float* du_sgs     [[buffer(17)]],
    device const float* dv_sgs     [[buffer(18)]],
    device const float* dw_sgs     [[buffer(19)]],
    device const float* tend_Thm   [[buffer(20)]],
    device const float* inv_dz_c   [[buffer(21)]],
    device const float* inv_dz_w   [[buffer(22)]],
    device const float* sponge_cw  [[buffer(23)]],
    device const float* f_cor_in   [[buffer(24)]],
    device float4* stage_buf       [[buffer(25)]],  // [n_tg, nz, 4, 64] block-contiguous
    device float* fx_acc           [[buffer(26)]],
    device float* fz_acc           [[buffer(27)]],
    constant ulong4& u_p0          [[buffer(28)]],  // [nz, n_col, (ws3_v<<31)|(has_fcor<<30)|(n_workers<<16)|nx, (dz_cols<<18)|(n_ac0<<12)|(n_ac1<<6)|n_ac2]
    constant float4& f_p0          [[buffer(29)]],  // [p_ref, r_d, gamma_d, dx]
    constant float4& f_p1          [[buffer(30)]],  // [dt_dyn, beta_hevi, gravity, n_sub_grp_f]
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx_pk = uint(u_p0.z);
    uint nx = nx_pk & 0xFFFFu;
    uint n_workers_in = (nx_pk >> 16u) & 0x3FFFu;
    bool has_fcor = ((nx_pk >> 30u) & 1u) != 0u;
    bool ws3_v = (nx_pk >> 31u) != 0u;  // enable_crm_ws3_vertical_momentum
    uint dz_cols = uint(u_p0.w >> 18u);
    uint pk = uint(u_p0.w & 0x3FFFFu);
    uint n_sub_grp = uint(f_p1.w + 0.5f);

    uint M = n_col * nx;
    uint c_tg = 32u / nx;
    uint n_tg_tot = (n_col + c_tg - 1u) / c_tg;
    uint n_workers = (n_workers_in > 0u) ? n_workers_in : n_tg_tot;
    uint col_in_tg = lid / nx;
    uint ix = lid - col_in_tg * nx;

    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm2 = ushort(lane_base + ((ix + nx - 2u) & mask));
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask));

    float p_ref   = f_p0.x;
    float r_d     = f_p0.y;
    float gamma_d = f_p0.z;
    float inv_dx  = 1.0f / f_p0.w;
    float dt_dyn  = f_p1.x;
    float beta    = f_p1.y;
    float gravity = f_p1.z;
    float inv_nx  = 1.0f / float(nx);
    float inv_pref_rd = r_d / p_ref;
    uint n_ac2 = pk & 0x3Fu;
    float inv_nac_tot = 1.0f / float(n_ac2 * n_sub_grp);

    device float4* sb = stage_buf + (ulong(tg_id) * ulong(nz) * 128ul) + ulong(lid);
    float d_star[64];
    float r_loc[64];
    float T_loc[64];
    float u_loc[64];
    float w_loc[65];

    for (uint work_tg = tg_id; work_tg < n_tg_tot; work_tg += n_workers) {
        uint col = work_tg * c_tg + col_in_tg;
        bool active = (col < n_col);
        uint col_s = active ? col : 0u;
        uint tid = col_s * nx + ix;
        uint col_dz = (dz_cols > 1u) ? col_s : 0u;
        w_loc[0] = 0.0f;
        w_loc[nz] = 0.0f;

    for (uint sub = 0u; sub < n_sub_grp; ++sub) {
        bool first_sub = (sub == 0u);
        bool last_sub  = (sub + 1u == n_sub_grp);
        // Bank routing:
        // sub==0 & n_sub_grp==1: rho0 -> rho_s (final output in rho_s)
        // sub==0 & n_sub_grp==2: rho0 -> rho_b2 (scratch bank 2)
        // sub==1 & n_sub_grp==2: rho_b2 -> rho_s (final output in rho_s)
        bool use_b2_as_base = (!first_sub) && (((n_sub_grp - sub) & 1u) == 1u);
        bool write_to_b2    = ((n_sub_grp - sub) & 1u) == 0u;

        device const float* r_base = use_b2_as_base ? rho_b2 : (first_sub ? rho0  : rho_s);
        device const float* T_base = use_b2_as_base ? Thm_b2 : (first_sub ? Thm0  : Thm_s);
        device const float* u_base = use_b2_as_base ? u_b2   : (first_sub ? u0_in : u_s);
        device const float* v_base = use_b2_as_base ? v_b2   : (first_sub ? v0_in : v_s);
        device const float* w_base = use_b2_as_base ? w_b2   : (first_sub ? w0_in : w_s);

        device float* r_dst = write_to_b2 ? rho_b2 : rho_s;
        device float* T_dst = write_to_b2 ? Thm_b2 : Thm_s;
        device float* u_dst = write_to_b2 ? u_b2   : u_s;
        device float* v_dst = write_to_b2 ? v_b2   : v_s;
        device float* w_dst = write_to_b2 ? w_b2   : w_s;

        for (uint stg = 0u; stg < 3u; ++stg) {
            uint n_ac = (stg == 0u) ? ((pk >> 12u) & 0x3Fu) : ((stg == 1u) ? ((pk >> 6u) & 0x3Fu) : n_ac2);
            float dtau_2d = (stg == 0u) ? (dt_dyn * (1.0f / 3.0f)) : ((stg == 1u) ? (0.5f * dt_dyn) : dt_dyn);
            float dt_ac   = dtau_2d / float(n_ac);
            float bdt2    = (beta * dt_ac) * (beta * dt_ac);
            uint accum    = (stg == 2u) ? 1u : 0u;
            bool write_out_stage = (stg == 2u);

            device const float* v_in   = (stg == 0u) ? v_base : v_dst;

            // ---- Pass 0 fused with ac == 0 Forward (zero stage_buf reads on ac == 0!) ----
            float r_cur = (stg == 0u) ? r_base[tid] : r_loc[0];
            float T_cur = (stg == 0u) ? T_base[tid] : T_loc[0];
            float q_cur = 1.0f + q_n_in[tid] + q_p_in[tid];
            float u_cur = (stg == 0u) ? u_base[tid] : u_loc[0];
            float v_cur = v_in[tid];
            float thm_cur = T_cur / max(r_cur, 1.0e-8f);
            float p_cur = p_ref * exp2(gamma_d * log2(max(T_cur * inv_pref_rd, 1.0e-7f)));
            float dp_cur = gamma_d * p_cur / max(T_cur, 1.0e-6f);
            float ap_cur = p_cur;
            float rtot_cur = r_cur * q_cur;
            float inv_dz_cur = inv_dz_c[col_dz];

            float w_prev2 = 0.0f;
            float w_below = (stg == 0u) ? w_base[tid] : 0.0f;
            float w_cur   = (stg == 0u) ? w_base[M + tid] : w_loc[1];

            float r_prev = 0.0f, T_prev = 0.0f, q_prev = 0.0f, u_prev = 0.0f, v_prev = 0.0f;
            float thm_prev = 0.0f, rtot_prev = 0.0f, dp_prev = 0.0f, inv_dz_prev = 1.0f;
            float w_ux_dn = 0.0f;
            float wue_dn = 0.0f, wve_dn = 0.0f, uf_dn = 0.0f, vf_dn = 0.0f;
            float thw_prev_m = 0.0f;
            float c_prev = 0.0f;
            float v_new_prev = 0.0f;

            // Fused ac == 0 Forward state
            bool first_acc0 = first_sub;
            bool last_acc0  = last_sub && (n_ac == 1u);
            float p_blend_prev0 = 0.0f;
            float rtot_blend_prev0 = 0.0f;
            float fz_old_below0 = 0.0f;
            float thm_w_below0 = 0.0f;
            float d_prev0 = 0.0f;

            for (uint k = 0u; k < nz; ++k) {
                uint idx = k * M + tid;
                float r_next = 0.0f, T_next = 0.0f, q_next = 0.0f, u_next = 0.0f, v_next = 0.0f;
                float thm_next = 0.0f, dp_next = 0.0f, ap_next = 0.0f, rtot_next = 0.0f, inv_dz_next = 1.0f;
                if (k + 1u < nz) {
                    uint idx_n = (k + 1u) * M + tid;
                    r_next = (stg == 0u) ? r_base[idx_n] : r_loc[k + 1u];
                    T_next = (stg == 0u) ? T_base[idx_n] : T_loc[k + 1u];
                    q_next = 1.0f + q_n_in[idx_n] + q_p_in[idx_n];
                    u_next = (stg == 0u) ? u_base[idx_n] : u_loc[k + 1u];
                    v_next = v_in[idx_n];
                    thm_next = T_next / max(r_next, 1.0e-8f);
                    float p_n = p_ref * exp2(gamma_d * log2(max(T_next * inv_pref_rd, 1.0e-7f)));
                    dp_next = gamma_d * p_n / max(T_next, 1.0e-6f);
                    ap_next = p_n;
                    rtot_next = r_next * q_next;
                    inv_dz_next = inv_dz_c[(k + 1u) * dz_cols + col_dz];
                }

                float r_xp1 = simd_shuffle(r_cur, l_xp1);
                float rtot_xp1 = simd_shuffle(rtot_cur, l_xp1);
                float rho_x_v = 0.5f * (r_cur + r_xp1);
                float rtot_xi = 1.0f / max(0.5f * (rtot_cur + rtot_xp1), 1.0e-8f);

                float th_xm1 = simd_shuffle(thm_cur, l_xm1);
                float th_xp1 = simd_shuffle(thm_cur, l_xp1);
                float th_xp2 = simd_shuffle(thm_cur, l_xp2);
                float sgn_u = (u_cur > 0.0f) ? 1.0f : ((u_cur < 0.0f) ? -1.0f : 0.0f);
                float thm_xe = (
                    (-th_xm1 + 7.0f * thm_cur + 7.0f * th_xp1 - th_xp2)
                    + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * thm_cur - th_xm1)
                ) * (1.0f / 12.0f);

                float u_xm2 = simd_shuffle(u_cur, l_xm2);
                float u_xm1 = simd_shuffle(u_cur, l_xm1);
                float u_xp1 = simd_shuffle(u_cur, l_xp1);
                float u_xp2 = simd_shuffle(u_cur, l_xp2);
                float v_xm2 = simd_shuffle(v_cur, l_xm2);
                float v_xm1 = simd_shuffle(v_cur, l_xm1);
                float v_xp1 = simd_shuffle(v_cur, l_xp1);
                float v_xp2 = simd_shuffle(v_cur, l_xp2);

                float u_c_left  = 0.5f * (u_cur + u_xm1);
                float u_c_right = 0.5f * (u_cur + u_xp1);
                float adv_u = -(
                    u_c_right * (ws3_face(u_xm1, u_cur, u_xp1, u_xp2, u_c_right) - u_cur)
                    - u_c_left * (ws3_face(u_xm2, u_xm1, u_cur, u_xp1, u_c_left) - u_cur)
                ) * inv_dx;
                float adv_v = -(
                    u_cur * (ws3_face(v_xm1, v_cur, v_xp1, v_xp2, u_cur) - v_cur)
                    - u_xm1 * (ws3_face(v_xm2, v_xm1, v_cur, v_xp1, u_xm1) - v_cur)
                ) * inv_dx;

                float w_ux_up = 0.0f;
                float vadv_u = 0.0f;
                float vadv_v = 0.0f;
                float wue_up = 0.0f, wve_up = 0.0f, uf_up = 0.0f, vf_up = 0.0f;
                if (ws3_v) {
                    if (k + 1u < nz) {
                        float idzw_up = inv_dz_w[k * dz_cols + col_dz];
                        float w_cur_xp1 = simd_shuffle(w_cur, l_xp1);
                        wue_up = 0.5f * (w_cur + w_cur_xp1);
                        wve_up = w_cur;
                        wue_up /= max(1.0f, fabs(wue_up) * (dtau_2d / 0.45f) * idzw_up);
                        wve_up /= max(1.0f, fabs(wve_up) * (dtau_2d / 0.45f) * idzw_up);
                        if (k > 0u && k + 2u < nz) {
                            uf_up = ws3_face(u_prev, u_cur, u_next, ((stg == 0u) ? u_base[(k + 2u) * M + tid] : u_loc[k + 2u]), wue_up);
                            vf_up = ws3_face(v_prev, v_cur, v_next, v_in[(k + 2u) * M + tid], wve_up);
                        } else {
                            uf_up = 0.5f * (u_cur + u_next);
                            vf_up = 0.5f * (v_cur + v_next);
                        }
                    }
                    vadv_u = -(wue_up * (uf_up - u_cur) - wue_dn * (uf_dn - u_cur)) * inv_dz_cur;
                    vadv_v = -(wve_up * (vf_up - v_cur) - wve_dn * (vf_dn - v_cur)) * inv_dz_cur;
                } else {
                    if (k + 1u < nz) {
                        float idzw_up = inv_dz_w[k * dz_cols + col_dz];
                        float w_cur_xp1 = simd_shuffle(w_cur, l_xp1);
                        w_ux_up = 0.5f * (w_cur + w_cur_xp1);
                        if (w_ux_up < 0.0f) {
                            float lim = max(1.0f, (-w_ux_up) * (dtau_2d / 0.45f) * idzw_up);
                            vadv_u += (-w_ux_up / lim) * (u_next - u_cur) * idzw_up;
                        }
                        if (w_cur < 0.0f) {
                            float lim = max(1.0f, (-w_cur) * (dtau_2d / 0.45f) * idzw_up);
                            vadv_v += (-w_cur / lim) * (v_next - v_cur) * idzw_up;
                        }
                    }
                    if (k > 0u) {
                        float idzw_dn = inv_dz_w[(k - 1u) * dz_cols + col_dz];
                        if (w_ux_dn > 0.0f) {
                            float lim = max(1.0f, w_ux_dn * (dtau_2d / 0.45f) * idzw_dn);
                            vadv_u += (-w_ux_dn / lim) * (u_cur - u_prev) * idzw_dn;
                        }
                        if (w_below > 0.0f) {
                            float lim = max(1.0f, w_below * (dtau_2d / 0.45f) * idzw_dn);
                            vadv_v += (-w_below / lim) * (v_cur - v_prev) * idzw_dn;
                        }
                    }
                }

                float sp = sponge_cw[k];
                float damp_u = 0.0f;
                float damp_v = 0.0f;
                float um_hor = 0.0f;
                float vm_hor = 0.0f;
                if (sp > 0.0f || has_fcor) {
                    float usum = u_cur;
                    float vsum = v_cur;
                    if (nx > 1u)  { usum += simd_shuffle_xor(usum, ushort(1u));  vsum += simd_shuffle_xor(vsum, ushort(1u)); }
                    if (nx > 2u)  { usum += simd_shuffle_xor(usum, ushort(2u));  vsum += simd_shuffle_xor(vsum, ushort(2u)); }
                    if (nx > 4u)  { usum += simd_shuffle_xor(usum, ushort(4u));  vsum += simd_shuffle_xor(vsum, ushort(4u)); }
                    if (nx > 8u)  { usum += simd_shuffle_xor(usum, ushort(8u));  vsum += simd_shuffle_xor(vsum, ushort(8u)); }
                    if (nx > 16u) { usum += simd_shuffle_xor(usum, ushort(16u)); vsum += simd_shuffle_xor(vsum, ushort(16u)); }
                    um_hor = usum * inv_nx;
                    vm_hor = vsum * inv_nx;
                    if (sp > 0.0f) {
                        damp_u = sp * (u_cur - um_hor);
                        damp_v = sp * (v_cur - vm_hor);
                    }
                }

                float cor_u = 0.0f;
                float cor_v = 0.0f;
                if (has_fcor) {
                    float fcor_c = f_cor_in[col_s];
                    cor_u = fcor_c * (0.5f * (v_cur + v_xp1) - vm_hor);
                    cor_v = -fcor_c * (0.5f * (u_xm1 + u_cur) - um_hor);
                }
                float tu_sl = adv_u + vadv_u + cor_u + du_sgs[idx] - damp_u;
                float tv_sl = adv_v + vadv_v + cor_v + dv_sgs[idx] - damp_v;
                float v_new_k = v_base[idx] + dtau_2d * tv_sl;
                if (k > 0u && active) {
                    v_dst[(k - 1u) * M + tid] = v_new_prev;
                }
                v_new_prev = v_new_k;

                float t_thm_k = tend_Thm[idx];
                if (n_ac > 1u) {
                    sb[k * 128u + 0u]  = float4(ap_cur, dp_cur, rho_x_v, rtot_xi);
                    sb[k * 128u + 32u] = float4(thm_xe, tu_sl, t_thm_k, q_cur);
                }

                // ---- Fused ac == 0 Forward (direct from registers, 0 stage_buf reads!) ----
                float r_cur_a = (stg == 0u) ? r_cur : r_base[idx];
                float T_cur_a = (stg == 0u) ? T_cur : T_base[idx];
                float u_old_a = (stg == 0u) ? u_cur : u_base[idx];
                float p_k0 = fma(dp_cur, T_cur_a - T_cur, ap_cur);
                float p_k1 = simd_shuffle(p_k0, l_xp1);
                float pgf_u = -(p_k1 - p_k0) * inv_dx * rtot_xi;
                float u_n = u_old_a + dt_ac * (tu_sl + pgf_u);
                float fx_k = rho_x_v * (1.10f * u_n - 0.10f * u_old_a);
                float fx_thm_k = fx_k * thm_xe;
                float fx_m = simd_shuffle(fx_k, l_xm1);
                float fx_thm_m = simd_shuffle(fx_thm_k, l_xm1);
                float div_h_rho = (fx_k - fx_m) * inv_dx;
                float div_h_Thm = (fx_thm_k - fx_thm_m) * inv_dx;

                float fz_old_above0 = 0.0f;
                float thm_w_above0 = 0.0f;
                if (k + 1u < nz) {
                    uint idx_p = (k + 1u) * M + tid;
                    float rdw_ab = 0.5f * (r_cur + r_next);
                    float w_ab = (stg == 0u) ? w_cur : w_base[idx_p];
                    fz_old_above0 = rdw_ab * w_ab;
                    float r_np_a = (stg == 0u) ? r_next : r_base[idx_p];
                    float T_np_a = (stg == 0u) ? T_next : T_base[idx_p];
                    float thm_k0 = T_cur_a / max(r_cur_a, 1.0e-8f);
                    float thm_kp0 = T_np_a / max(r_np_a, 1.0e-8f);
                    float sgn_up0 = (w_ab > 0.0f) ? 1.0f : ((w_ab < 0.0f) ? -1.0f : 0.0f);
                    float beta_up0 = clamp((fabs(w_ab) * dt_ac * inv_dz_w[k * dz_cols + col_dz] - 0.15f) * 4.0f, 0.0f, 1.0f);
                    thm_w_above0 = 0.5f * (thm_k0 + thm_kp0) - 0.5f * beta_up0 * sgn_up0 * (thm_kp0 - thm_k0);
                }
                float r_dag0 = r_cur_a - dt_ac * (div_h_rho + (fz_old_above0 - fz_old_below0) * inv_dz_cur);
                float T_dag0 = T_cur_a + dt_ac * (
                    -div_h_Thm
                    - (thm_w_above0 * fz_old_above0 - thm_w_below0 * fz_old_below0) * inv_dz_cur
                    + t_thm_k
                );
                // Store provisional r_dag0/T_dag0/u_n in thread-local storage (zero DRAM traffic!)
                r_loc[k] = r_dag0;
                T_loc[k] = T_dag0;
                u_loc[k] = u_n;
                if (accum != 0u && active) {
                    float fx_sum = first_acc0 ? fx_k : (fx_acc[idx] + fx_k);
                    fx_acc[idx] = last_acc0 ? (fx_sum * inv_nac_tot) : fx_sum;
                }
                if (write_out_stage && n_ac == 1u && active) {
                    u_dst[idx] = u_n;
                }
                float p_blend0 = fma(dp_cur, ((1.0f - beta) * T_cur_a + beta * T_dag0) - T_cur, ap_cur);
                float rtot_blend0 = ((1.0f - beta) * r_cur_a + beta * r_dag0) * q_cur;

                if (k >= 1u) {
                    uint m = k - 1u;
                    float u_w_right = 0.5f * (u_prev + u_cur);
                    float u_w_left  = simd_shuffle(u_w_right, l_xm1);

                    float w_int = w_below;
                    float w_xm2 = simd_shuffle(w_int, l_xm2);
                    float w_xm1 = simd_shuffle(w_int, l_xm1);
                    float w_xp1 = simd_shuffle(w_int, l_xp1);
                    float w_xp2 = simd_shuffle(w_int, l_xp2);
                    float adv_w_h = -(
                        u_w_right * (ws3_face(w_xm1, w_int, w_xp1, w_xp2, u_w_right) - w_int)
                        - u_w_left * (ws3_face(w_xm2, w_xm1, w_int, w_xp1, u_w_left) - w_int)
                    ) * inv_dx;

                    float dw_dz_dn = (w_int - w_prev2) * inv_dz_prev;
                    float dw_dz_up = (w_cur - w_int) * inv_dz_cur;
                    float w_pos_f = max(w_int, 0.0f);
                    float w_neg_f = min(w_int, 0.0f);
                    float lim_pf = max(1.0f, w_pos_f * (dtau_2d / 0.50f) * inv_dz_prev);
                    float lim_nf = max(1.0f, (-w_neg_f) * (dtau_2d / 0.50f) * inv_dz_cur);
                    float adv_w_v = -((w_pos_f / lim_pf) * dw_dz_dn + (w_neg_f / lim_nf) * dw_dz_up);
                    float tw_sl = adv_w_h + adv_w_v + dw_sgs[idx];

                    float rdw = 0.5f * (r_prev + r_cur);
                    float rtw = 0.5f * (rtot_prev + rtot_cur);
                    float thw = 0.5f * (thm_prev + thm_cur);
                    float inv_dz_wm = inv_dz_w[m * dz_cols + col_dz];
                    float rdw_over_rtw = rdw / max(rtw, 1.0e-8f);
                    float spw_m = sponge_cw[nz + m];

                    float fac_p = bdt2 * (rdw_over_rtw * inv_dz_wm);
                    float fac_g = bdt2 * (0.5f * gravity * rdw_over_rtw);
                    float c_dn = dp_prev * inv_dz_prev;
                    float c_up = dp_cur * inv_dz_cur;

                    float diag_m = max(
                        1.0f + dt_ac * spw_m + fac_p * thw * (c_up + c_dn) + fac_g * (q_cur * inv_dz_cur - q_prev * inv_dz_prev),
                        0.5f
                    );
                    float dl_m = (m > 0u) ? (-fac_p * c_dn * thw_prev_m + fac_g * (q_prev * inv_dz_prev)) : 0.0f;
                    float du_m = (m + 1u < nz - 1u)
                        ? (-fac_p * c_up * (0.5f * (thm_cur + thm_next)) - fac_g * (q_cur * inv_dz_cur))
                        : 0.0f;

                    float inv_den = 1.0f / max((m == 0u) ? diag_m : (diag_m - dl_m * c_prev), 1.0e-6f);
                    c_prev = (m + 1u < nz - 1u) ? (du_m * inv_den) : 0.0f;
                    thw_prev_m = thw;

                    if (n_ac > 1u) {
                        sb[m * 128u + 64u] = float4(rdw_over_rtw, rdw * tw_sl, dl_m, inv_den);
                    }
                    sb[m * 128u + 96u] = float4(rdw, thw, c_prev, T_prev);

                    // Fused ac == 0 Thomas forward sweep (direct from registers!)
                    float nh_imb0 = (p_blend0 - p_blend_prev0) * inv_dz_wm + 0.5f * (rtot_blend0 + rtot_blend_prev0) * gravity;
                    float rhs_m0 = dt_ac * (rdw * tw_sl - rdw_over_rtw * nh_imb0 - spw_m * fz_old_below0);
                    d_prev0 = (m == 0u) ? (rhs_m0 * inv_den) : ((rhs_m0 - dl_m * d_prev0) * inv_den);
                    d_star[m] = d_prev0;
                }

                p_blend_prev0 = p_blend0;
                rtot_blend_prev0 = rtot_blend0;
                fz_old_below0 = fz_old_above0;
                thm_w_below0 = thm_w_above0;

                r_prev = r_cur; T_prev = T_cur; q_prev = q_cur; u_prev = u_cur; v_prev = v_cur;
                thm_prev = thm_cur; rtot_prev = rtot_cur; dp_prev = dp_cur; inv_dz_prev = inv_dz_cur;
                w_ux_dn = w_ux_up;
                wue_dn = wue_up; wve_dn = wve_up; uf_dn = uf_up; vf_dn = vf_up;

                r_cur = r_next; T_cur = T_next; q_cur = q_next; u_cur = u_next; v_cur = v_next;
                thm_cur = thm_next; dp_cur = dp_next; ap_cur = ap_next; rtot_cur = rtot_next; inv_dz_cur = inv_dz_next;
                w_prev2 = w_below;
                w_below = w_cur;
                w_cur = (k + 2u <= nz)
                    ? ((stg == 0u) ? w_base[(k + 2u) * M + tid] : ((k + 2u < nz) ? w_loc[k + 2u] : 0.0f))
                    : 0.0f;
            }
            if (n_ac > 1u) {
                sb[(nz - 1u) * 128u + 96u] = float4(0.0f, 0.0f, 0.0f, T_prev);
            }
            if (active) {
                v_dst[(nz - 1u) * M + tid] = v_new_prev;
            }

            // ---- Acoustic loop: ac == 0 already ran Forward in Pass 0; ac >= 1 runs Forward + Backward ----
            for (uint ac = 0u; ac < n_ac; ++ac) {
                bool first_ac = (ac == 0u);
                bool last_ac  = (ac + 1u == n_ac);
                bool first_acc = first_sub && first_ac;
                bool last_acc  = last_sub && last_ac;
                bool flush_dram = write_out_stage && last_ac;

                if (ac > 0u) {
                    float p_blend_prev = 0.0f;
                    float rtot_blend_prev = 0.0f;
                    float fz_old_below = 0.0f;
                    float thm_w_below = 0.0f;
                    float inv_dz_w_below = 0.0f;
                    float d_prev = 0.0f;
                    float r_cur_a = r_loc[0];
                    float T_cur_a = T_loc[0];
                    float thm_cur_a = T_cur_a / max(r_cur_a, 1.0e-8f);

                    for (uint k = 0u; k < nz; ++k) {
                        uint idx = k * M + tid;
                        float4 c0 = sb[k * 128u + 0u];
                        float4 c1 = sb[k * 128u + 32u];
                        float4 w1_k = sb[k * 128u + 96u];
                        float T_base_k = w1_k.w;

                        float u_old   = u_loc[k];

                        float ap = c0.x;
                        float dp = c0.y;
                        float p_k0 = fma(dp, T_cur_a - T_base_k, ap);
                        float p_k1 = simd_shuffle(p_k0, l_xp1);

                        float pgf_u = -(p_k1 - p_k0) * inv_dx * c0.w;
                        float u_n = u_old + dt_ac * (c1.y + pgf_u);
                        float fx_k = c0.z * (1.10f * u_n - 0.10f * u_old);
                        float fx_thm_k = fx_k * c1.x;

                        float fx_m = simd_shuffle(fx_k, l_xm1);
                        float fx_thm_m = simd_shuffle(fx_thm_k, l_xm1);

                        u_loc[k] = u_n;
                        if (flush_dram && active) {
                            u_dst[idx] = u_n;
                        }
                        if (accum != 0u && active) {
                            float fx_sum = first_acc ? fx_k : (fx_acc[idx] + fx_k);
                            fx_acc[idx] = last_acc ? (fx_sum * inv_nac_tot) : fx_sum;
                        }

                        float div_h_rho = (fx_k - fx_m) * inv_dx;
                        float div_h_Thm = (fx_thm_k - fx_thm_m) * inv_dx;

                        float r_next_a = 0.0f;
                        float T_next_a = 0.0f;
                        float thm_next_a = 0.0f;
                        float fz_old_above = 0.0f;
                        float thm_w_above = 0.0f;
                        float inv_dz_w_ab = 0.0f;
                        if (k + 1u < nz) {
                            r_next_a = r_loc[k + 1u];
                            T_next_a = T_loc[k + 1u];
                            thm_next_a = T_next_a / max(r_next_a, 1.0e-8f);
                            float w_ab = w_loc[k + 1u];
                            fz_old_above = w1_k.x * w_ab;
                            inv_dz_w_ab = inv_dz_w[k * dz_cols + col_dz];
                            float sgn_up = (w_ab > 0.0f) ? 1.0f : ((w_ab < 0.0f) ? -1.0f : 0.0f);
                            float beta_up = clamp((fabs(w_ab) * dt_ac * inv_dz_w_ab - 0.15f) * 4.0f, 0.0f, 1.0f);
                            thm_w_above = 0.5f * (thm_cur_a + thm_next_a) - 0.5f * beta_up * sgn_up * (thm_next_a - thm_cur_a);
                        }

                        float inv_dz_k = inv_dz_c[k * dz_cols + col_dz];
                        float r_dag = r_cur_a - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) * inv_dz_k);
                        float T_dag = T_cur_a + dt_ac * (
                            -div_h_Thm
                            - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) * inv_dz_k
                            + c1.z
                        );
                        r_loc[k] = r_dag;
                        T_loc[k] = T_dag;

                        float p_blend = fma(dp, ((1.0f - beta) * T_cur_a + beta * T_dag) - T_base_k, ap);
                        float rtot_blend = ((1.0f - beta) * r_cur_a + beta * r_dag) * c1.w;

                        if (k >= 1u) {
                            uint um = k - 1u;
                            float4 w0_m = sb[um * 128u + 64u];
                            float nh_imb = (p_blend - p_blend_prev) * inv_dz_w_below + 0.5f * (rtot_blend + rtot_blend_prev) * gravity;
                            float rhs_m = dt_ac * (w0_m.y - w0_m.x * nh_imb - sponge_cw[nz + um] * fz_old_below);
                            float inv_den = w0_m.w;
                            d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - w0_m.z * d_prev) * inv_den);
                            d_star[um] = d_prev;
                        }

                        p_blend_prev = p_blend;
                        rtot_blend_prev = rtot_blend;
                        fz_old_below = fz_old_above;
                        thm_w_below = thm_w_above;
                        inv_dz_w_below = inv_dz_w_ab;
                        r_cur_a = r_next_a;
                        T_cur_a = T_next_a;
                        thm_cur_a = thm_next_a;
                    }
                }

                float dfz_above = 0.0f;
                float thm_w_above = 0.0f;
                for (int m = int(nz) - 2; m >= 0; --m) {
                    uint um = uint(m);
                    uint k_layer = um + 1u;
                    uint w_idx = k_layer * M + tid;
                    // Single float4 read (`w1`: rdw, thw, c_prev, T_base) -> 50% less Backward stage_buf traffic!
                    float4 w1_m = sb[um * 128u + 96u];
                    float dfz_cur = (m == int(nz) - 2) ? d_star[um] : (d_star[um] - w1_m.z * dfz_above);
                    float rdw_m = w1_m.x;
                    float w_old_m = first_ac ? w_base[w_idx] : w_loc[k_layer];
                    float fz_old_m = rdw_m * w_old_m;
                    float fz_new_m = fz_old_m + dfz_cur;
                    float w_new = fz_new_m / max(rdw_m, 1.0e-8f);

                    float thm_w_m = w1_m.y;
                    float inv_dz_l = inv_dz_c[k_layer * dz_cols + col_dz];
                    float r_nl = max(r_loc[k_layer] - beta * dt_ac * (dfz_above - dfz_cur) * inv_dz_l, 1.0e-8f);
                    float T_nl = T_loc[k_layer] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) * inv_dz_l;
                    r_loc[k_layer] = r_nl;
                    T_loc[k_layer] = T_nl;
                    w_loc[k_layer] = w_new;
                    if (active) {
                        if (flush_dram) {
                            w_dst[w_idx] = w_new;
                            r_dst[w_idx] = r_nl;
                            T_dst[w_idx] = T_nl;
                        }
                        if (accum != 0u) {
                            float fz_inc = fz_old_m + beta * dfz_cur;
                            float fz_sum = first_acc ? fz_inc : (fz_acc[w_idx] + fz_inc);
                            fz_acc[w_idx] = last_acc ? (fz_sum * inv_nac_tot) : fz_sum;
                        }
                    }
                    dfz_above = dfz_cur;
                    thm_w_above = thm_w_m;
                }
                float inv_dz_0 = inv_dz_c[col_dz];
                float r_n0 = max(r_loc[0] - beta * dt_ac * dfz_above * inv_dz_0, 1.0e-8f);
                float T_n0 = T_loc[0] - beta * dt_ac * (thm_w_above * dfz_above) * inv_dz_0;
                r_loc[0] = r_n0;
                T_loc[0] = T_n0;
                w_loc[0] = 0.0f;
                w_loc[nz] = 0.0f;
                if (active) {
                    if (flush_dram) {
                        w_dst[tid] = 0.0f;
                        w_dst[nz * M + tid] = 0.0f;
                        r_dst[tid] = r_n0;
                        T_dst[tid] = T_n0;
                    }
                    if (accum != 0u && last_acc) {
                        fz_acc[tid] = 0.0f;
                        fz_acc[nz * M + tid] = 0.0f;
                    }
                }
            }
            // Single 32-thread SIMD group executes in lockstep with same-thread v_dst -> v_in reuse;
            // no device-memory cache flush is required between stages.
        }
    }
    }
}

// Zero-spill on-chip shared-memory 3-stage 2D RK3-HEVI (`nz <= 48` and `nz <= 64`).
#define AOBA_CRM_2D_RK3_SMEM_BODY(W_LOC_AT, D_STAR_SET, D_STAR_GET) \
    uint nz = uint(u_p0.x); \
    uint n_col = uint(u_p0.y); \
    uint nx_pk = uint(u_p0.z); \
    uint nx = nx_pk & 0xFFFFu; \
    uint n_workers_in = (nx_pk >> 16u) & 0x3FFFu; \
    bool has_fcor = ((nx_pk >> 30u) & 1u) != 0u; \
    bool ws3_v = (nx_pk >> 31u) != 0u; \
    uint dz_cols = uint(u_p0.w >> 18u); \
    uint pk = uint(u_p0.w & 0x3FFFFu); \
    uint n_sub_grp = uint(f_p1.w + 0.5f); \
    uint M = n_col * nx; \
    uint c_tg = 32u / nx; \
    uint n_tg_tot = (n_col + c_tg - 1u) / c_tg; \
    uint n_workers = (n_workers_in > 0u) ? n_workers_in : n_tg_tot; \
    uint col_in_tg = lid / nx; \
    uint ix = lid - col_in_tg * nx; \
    uint mask = nx - 1u; \
    uint lane_base = simd_lane & (~mask); \
    ushort l_xm2 = ushort(lane_base + ((ix + nx - 2u) & mask)); \
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask)); \
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask)); \
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask)); \
    float p_ref   = f_p0.x; \
    float r_d     = f_p0.y; \
    float gamma_d = f_p0.z; \
    float inv_dx  = 1.0f / f_p0.w; \
    float dt_dyn  = f_p1.x; \
    float beta    = f_p1.y; \
    float gravity = f_p1.z; \
    float inv_nx  = 1.0f / float(nx); \
    float inv_pref_rd = r_d / p_ref; \
    uint n_ac2 = pk & 0x3Fu; \
    float inv_nac_tot = 1.0f / float(n_ac2 * n_sub_grp); \
    device float4* sb = stage_buf + (ulong(tg_id) * ulong(nz) * 128ul) + ulong(lid); \
    for (uint work_tg = tg_id; work_tg < n_tg_tot; work_tg += n_workers) { \
        uint col = work_tg * c_tg + col_in_tg; \
        bool active = (col < n_col); \
        uint col_s = active ? col : 0u; \
        uint tid = col_s * nx + ix; \
        uint col_dz = (dz_cols > 1u) ? col_s : 0u; \
    for (uint sub = 0u; sub < n_sub_grp; ++sub) { \
        bool first_sub = (sub == 0u); \
        bool last_sub  = (sub + 1u == n_sub_grp); \
        bool use_b2_as_base = (!first_sub) && (((n_sub_grp - sub) & 1u) == 1u); \
        bool write_to_b2    = ((n_sub_grp - sub) & 1u) == 0u; \
        device const float* r_base = use_b2_as_base ? rho_b2 : (first_sub ? rho0  : rho_s); \
        device const float* T_base = use_b2_as_base ? Thm_b2 : (first_sub ? Thm0  : Thm_s); \
        device const float* u_base = use_b2_as_base ? u_b2   : (first_sub ? u0_in : u_s); \
        device const float* v_base = use_b2_as_base ? v_b2   : (first_sub ? v0_in : v_s); \
        device const float* w_base = use_b2_as_base ? w_b2   : (first_sub ? w0_in : w_s); \
        device float* r_dst = write_to_b2 ? rho_b2 : rho_s; \
        device float* T_dst = write_to_b2 ? Thm_b2 : Thm_s; \
        device float* u_dst = write_to_b2 ? u_b2   : u_s; \
        device float* v_dst = write_to_b2 ? v_b2   : v_s; \
        device float* w_dst = write_to_b2 ? w_b2   : w_s; \
        for (uint stg = 0u; stg < 3u; ++stg) { \
            uint n_ac = (stg == 0u) ? ((pk >> 12u) & 0x3Fu) : ((stg == 1u) ? ((pk >> 6u) & 0x3Fu) : n_ac2); \
            float dtau_2d = (stg == 0u) ? (dt_dyn * (1.0f / 3.0f)) : ((stg == 1u) ? (0.5f * dt_dyn) : dt_dyn); \
            float dt_ac   = dtau_2d / float(n_ac); \
            float bdt2    = (beta * dt_ac) * (beta * dt_ac); \
            uint accum    = (stg == 2u) ? 1u : 0u; \
            bool write_out_stage = (stg == 2u); \
            device const float* v_in = (stg == 0u) ? v_base : v_dst; \
            float r_cur = (stg == 0u) ? r_base[tid] : r_loc_s[lid]; \
            float T_cur = (stg == 0u) ? T_base[tid] : T_loc_s[lid]; \
            float q_cur = 1.0f + q_n_in[tid] + q_p_in[tid]; \
            float u_cur = (stg == 0u) ? u_base[tid] : u_loc_s[lid]; \
            float v_cur = v_in[tid]; \
            float thm_cur = T_cur / max(r_cur, 1.0e-8f); \
            float p_cur = p_ref * exp2(gamma_d * log2(max(T_cur * inv_pref_rd, 1.0e-7f))); \
            float dp_cur = gamma_d * p_cur / max(T_cur, 1.0e-6f); \
            float ap_cur = p_cur; \
            float rtot_cur = r_cur * q_cur; \
            float inv_dz_cur = inv_dz_c[col_dz]; \
            float w_prev2 = 0.0f; \
            float w_below = (stg == 0u) ? w_base[tid] : 0.0f; \
            float w_cur   = (nz > 1u) ? ((stg == 0u) ? w_base[M + tid] : W_LOC_AT(1u)) : 0.0f; \
            float r_prev = 0.0f, T_prev = 0.0f, q_prev = 0.0f, u_prev = 0.0f, v_prev = 0.0f; \
            float thm_prev = 0.0f, rtot_prev = 0.0f, dp_prev = 0.0f, inv_dz_prev = 1.0f; \
            float w_ux_dn = 0.0f; \
            float wue_dn = 0.0f, wve_dn = 0.0f, uf_dn = 0.0f, vf_dn = 0.0f; \
            float thw_prev_m = 0.0f; \
            float c_prev = 0.0f; \
            float v_new_prev = 0.0f; \
            bool first_acc0 = first_sub; \
            bool last_acc0  = last_sub && (n_ac == 1u); \
            float p_blend_prev0 = 0.0f; \
            float rtot_blend_prev0 = 0.0f; \
            float fz_old_below0 = 0.0f; \
            float thm_w_below0 = 0.0f; \
            float d_prev0 = 0.0f; \
            for (uint k = 0u; k < nz; ++k) { \
                uint idx = k * M + tid; \
                float r_next = 0.0f, T_next = 0.0f, q_next = 0.0f, u_next = 0.0f, v_next = 0.0f; \
                float thm_next = 0.0f, dp_next = 0.0f, ap_next = 0.0f, rtot_next = 0.0f, inv_dz_next = 1.0f; \
                if (k + 1u < nz) { \
                    uint idx_n = (k + 1u) * M + tid; \
                    r_next = (stg == 0u) ? r_base[idx_n] : r_loc_s[(k + 1u) * 32u + lid]; \
                    T_next = (stg == 0u) ? T_base[idx_n] : T_loc_s[(k + 1u) * 32u + lid]; \
                    q_next = 1.0f + q_n_in[idx_n] + q_p_in[idx_n]; \
                    u_next = (stg == 0u) ? u_base[idx_n] : u_loc_s[(k + 1u) * 32u + lid]; \
                    v_next = v_in[idx_n]; \
                    thm_next = T_next / max(r_next, 1.0e-8f); \
                    float p_n = p_ref * exp2(gamma_d * log2(max(T_next * inv_pref_rd, 1.0e-7f))); \
                    dp_next = gamma_d * p_n / max(T_next, 1.0e-6f); \
                    ap_next = p_n; \
                    rtot_next = r_next * q_next; \
                    inv_dz_next = inv_dz_c[(k + 1u) * dz_cols + col_dz]; \
                } \
                float r_xp1 = simd_shuffle(r_cur, l_xp1); \
                float rtot_xp1 = simd_shuffle(rtot_cur, l_xp1); \
                float rho_x_v = 0.5f * (r_cur + r_xp1); \
                float rtot_xi = 1.0f / max(0.5f * (rtot_cur + rtot_xp1), 1.0e-8f); \
                float th_xm1 = simd_shuffle(thm_cur, l_xm1); \
                float th_xp1 = simd_shuffle(thm_cur, l_xp1); \
                float th_xp2 = simd_shuffle(thm_cur, l_xp2); \
                float sgn_u = (u_cur > 0.0f) ? 1.0f : ((u_cur < 0.0f) ? -1.0f : 0.0f); \
                float thm_xe = ((-th_xm1 + 7.0f * thm_cur + 7.0f * th_xp1 - th_xp2) + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * thm_cur - th_xm1)) * (1.0f / 12.0f); \
                float u_xm2 = simd_shuffle(u_cur, l_xm2); \
                float u_xm1 = simd_shuffle(u_cur, l_xm1); \
                float u_xp1 = simd_shuffle(u_cur, l_xp1); \
                float u_xp2 = simd_shuffle(u_cur, l_xp2); \
                float v_xm2 = simd_shuffle(v_cur, l_xm2); \
                float v_xm1 = simd_shuffle(v_cur, l_xm1); \
                float v_xp1 = simd_shuffle(v_cur, l_xp1); \
                float v_xp2 = simd_shuffle(v_cur, l_xp2); \
                float u_c_left  = 0.5f * (u_cur + u_xm1); \
                float u_c_right = 0.5f * (u_cur + u_xp1); \
                float adv_u = -(u_c_right * (ws3_face(u_xm1, u_cur, u_xp1, u_xp2, u_c_right) - u_cur) - u_c_left * (ws3_face(u_xm2, u_xm1, u_cur, u_xp1, u_c_left) - u_cur)) * inv_dx; \
                float adv_v = -(u_cur * (ws3_face(v_xm1, v_cur, v_xp1, v_xp2, u_cur) - v_cur) - u_xm1 * (ws3_face(v_xm2, v_xm1, v_cur, v_xp1, u_xm1) - v_cur)) * inv_dx; \
                float w_ux_up = 0.0f; \
                float vadv_u = 0.0f; \
                float vadv_v = 0.0f; \
                float wue_up = 0.0f, wve_up = 0.0f, uf_up = 0.0f, vf_up = 0.0f; \
                if (ws3_v) { \
                    if (k + 1u < nz) { \
                        float idzw_up = inv_dz_w[k * dz_cols + col_dz]; \
                        float w_cur_xp1 = simd_shuffle(w_cur, l_xp1); \
                        wue_up = 0.5f * (w_cur + w_cur_xp1); \
                        wve_up = w_cur; \
                        wue_up /= max(1.0f, fabs(wue_up) * (dtau_2d / 0.45f) * idzw_up); \
                        wve_up /= max(1.0f, fabs(wve_up) * (dtau_2d / 0.45f) * idzw_up); \
                        if (k > 0u && k + 2u < nz) { \
                            uf_up = ws3_face(u_prev, u_cur, u_next, ((stg == 0u) ? u_base[(k + 2u) * M + tid] : u_loc_s[(k + 2u) * 32u + lid]), wue_up); \
                            vf_up = ws3_face(v_prev, v_cur, v_next, v_in[(k + 2u) * M + tid], wve_up); \
                        } else { \
                            uf_up = 0.5f * (u_cur + u_next); \
                            vf_up = 0.5f * (v_cur + v_next); \
                        } \
                    } \
                    vadv_u = -(wue_up * (uf_up - u_cur) - wue_dn * (uf_dn - u_cur)) * inv_dz_cur; \
                    vadv_v = -(wve_up * (vf_up - v_cur) - wve_dn * (vf_dn - v_cur)) * inv_dz_cur; \
                } else { \
                    if (k + 1u < nz) { \
                        float idzw_up = inv_dz_w[k * dz_cols + col_dz]; \
                        float w_cur_xp1 = simd_shuffle(w_cur, l_xp1); \
                        w_ux_up = 0.5f * (w_cur + w_cur_xp1); \
                        if (w_ux_up < 0.0f) { \
                            float lim = max(1.0f, (-w_ux_up) * (dtau_2d / 0.45f) * idzw_up); \
                            vadv_u += (-w_ux_up / lim) * (u_next - u_cur) * idzw_up; \
                        } \
                        if (w_cur < 0.0f) { \
                            float lim = max(1.0f, (-w_cur) * (dtau_2d / 0.45f) * idzw_up); \
                            vadv_v += (-w_cur / lim) * (v_next - v_cur) * idzw_up; \
                        } \
                    } \
                    if (k > 0u) { \
                        float idzw_dn = inv_dz_w[(k - 1u) * dz_cols + col_dz]; \
                        if (w_ux_dn > 0.0f) { \
                            float lim = max(1.0f, w_ux_dn * (dtau_2d / 0.45f) * idzw_dn); \
                            vadv_u += (-w_ux_dn / lim) * (u_cur - u_prev) * idzw_dn; \
                        } \
                        if (w_below > 0.0f) { \
                            float lim = max(1.0f, w_below * (dtau_2d / 0.45f) * idzw_dn); \
                            vadv_v += (-w_below / lim) * (v_cur - v_prev) * idzw_dn; \
                        } \
                    } \
                } \
                float sp = sponge_cw[k]; \
                float damp_u = 0.0f; \
                float damp_v = 0.0f; \
                float um_hor = 0.0f; \
                float vm_hor = 0.0f; \
                if (sp > 0.0f || has_fcor) { \
                    float usum = u_cur; \
                    float vsum = v_cur; \
                    if (nx > 1u)  { usum += simd_shuffle_xor(usum, ushort(1u));  vsum += simd_shuffle_xor(vsum, ushort(1u)); } \
                    if (nx > 2u)  { usum += simd_shuffle_xor(usum, ushort(2u));  vsum += simd_shuffle_xor(vsum, ushort(2u)); } \
                    if (nx > 4u)  { usum += simd_shuffle_xor(usum, ushort(4u));  vsum += simd_shuffle_xor(vsum, ushort(4u)); } \
                    if (nx > 8u)  { usum += simd_shuffle_xor(usum, ushort(8u));  vsum += simd_shuffle_xor(vsum, ushort(8u)); } \
                    if (nx > 16u) { usum += simd_shuffle_xor(usum, ushort(16u)); vsum += simd_shuffle_xor(vsum, ushort(16u)); } \
                    um_hor = usum * inv_nx; \
                    vm_hor = vsum * inv_nx; \
                    if (sp > 0.0f) { \
                        damp_u = sp * (u_cur - um_hor); \
                        damp_v = sp * (v_cur - vm_hor); \
                    } \
                } \
                float cor_u = 0.0f; \
                float cor_v = 0.0f; \
                if (has_fcor) { \
                    float fcor_c = f_cor_in[col_s]; \
                    cor_u = fcor_c * (0.5f * (v_cur + v_xp1) - vm_hor); \
                    cor_v = -fcor_c * (0.5f * (u_xm1 + u_cur) - um_hor); \
                } \
                float tu_sl = adv_u + vadv_u + cor_u + du_sgs[idx] - damp_u; \
                float tv_sl = adv_v + vadv_v + cor_v + dv_sgs[idx] - damp_v; \
                float v_new_k = v_base[idx] + dtau_2d * tv_sl; \
                if (k > 0u && active) { \
                    v_dst[(k - 1u) * M + tid] = v_new_prev; \
                } \
                v_new_prev = v_new_k; \
                float t_thm_k = tend_Thm[idx]; \
                if (n_ac > 1u) { \
                    sb[k * 128u + 0u]  = float4(ap_cur, dp_cur, rho_x_v, rtot_xi); \
                    sb[k * 128u + 32u] = float4(thm_xe, tu_sl, t_thm_k, q_cur); \
                } \
                float r_cur_a = (stg == 0u) ? r_cur : r_base[idx]; \
                float T_cur_a = (stg == 0u) ? T_cur : T_base[idx]; \
                float u_old_a = (stg == 0u) ? u_cur : u_base[idx]; \
                float p_k0 = fma(dp_cur, T_cur_a - T_cur, ap_cur); \
                float p_k1 = simd_shuffle(p_k0, l_xp1); \
                float pgf_u = -(p_k1 - p_k0) * inv_dx * rtot_xi; \
                float u_n = u_old_a + dt_ac * (tu_sl + pgf_u); \
                float fx_k = rho_x_v * (1.10f * u_n - 0.10f * u_old_a); \
                float fx_thm_k = fx_k * thm_xe; \
                float fx_m = simd_shuffle(fx_k, l_xm1); \
                float fx_thm_m = simd_shuffle(fx_thm_k, l_xm1); \
                float div_h_rho = (fx_k - fx_m) * inv_dx; \
                float div_h_Thm = (fx_thm_k - fx_thm_m) * inv_dx; \
                float fz_old_above0 = 0.0f; \
                float thm_w_above0 = 0.0f; \
                if (k + 1u < nz) { \
                    uint idx_p = (k + 1u) * M + tid; \
                    float rdw_ab = 0.5f * (r_cur + r_next); \
                    float w_ab = (stg == 0u) ? w_cur : w_base[idx_p]; \
                    fz_old_above0 = rdw_ab * w_ab; \
                    float r_np_a = (stg == 0u) ? r_next : r_base[idx_p]; \
                    float T_np_a = (stg == 0u) ? T_next : T_base[idx_p]; \
                    float thm_k0 = T_cur_a / max(r_cur_a, 1.0e-8f); \
                    float thm_kp0 = T_np_a / max(r_np_a, 1.0e-8f); \
                    float sgn_up0 = (w_ab > 0.0f) ? 1.0f : ((w_ab < 0.0f) ? -1.0f : 0.0f); \
                    float beta_up0 = clamp((fabs(w_ab) * dt_ac * inv_dz_w[k * dz_cols + col_dz] - 0.15f) * 4.0f, 0.0f, 1.0f); \
                    thm_w_above0 = 0.5f * (thm_k0 + thm_kp0) - 0.5f * beta_up0 * sgn_up0 * (thm_kp0 - thm_k0); \
                } \
                float r_dag0 = r_cur_a - dt_ac * (div_h_rho + (fz_old_above0 - fz_old_below0) * inv_dz_cur); \
                float T_dag0 = T_cur_a + dt_ac * (-div_h_Thm - (thm_w_above0 * fz_old_above0 - thm_w_below0 * fz_old_below0) * inv_dz_cur + t_thm_k); \
                uint sm_kl = k * 32u + lid; \
                r_loc_s[sm_kl] = r_dag0; \
                T_loc_s[sm_kl] = T_dag0; \
                u_loc_s[sm_kl] = u_n; \
                if (accum != 0u && active) { \
                    float fx_sum = first_acc0 ? fx_k : (fx_acc[idx] + fx_k); \
                    fx_acc[idx] = last_acc0 ? (fx_sum * inv_nac_tot) : fx_sum; \
                } \
                if (write_out_stage && n_ac == 1u && active) { \
                    u_dst[idx] = u_n; \
                } \
                float p_blend0 = fma(dp_cur, ((1.0f - beta) * T_cur_a + beta * T_dag0) - T_cur, ap_cur); \
                float rtot_blend0 = ((1.0f - beta) * r_cur_a + beta * r_dag0) * q_cur; \
                if (k >= 1u) { \
                    uint m = k - 1u; \
                    float u_w_right = 0.5f * (u_prev + u_cur); \
                    float u_w_left  = simd_shuffle(u_w_right, l_xm1); \
                    float w_int = w_below; \
                    float w_xm2 = simd_shuffle(w_int, l_xm2); \
                    float w_xm1 = simd_shuffle(w_int, l_xm1); \
                    float w_xp1 = simd_shuffle(w_int, l_xp1); \
                    float w_xp2 = simd_shuffle(w_int, l_xp2); \
                    float adv_w_h = -(u_w_right * (ws3_face(w_xm1, w_int, w_xp1, w_xp2, u_w_right) - w_int) - u_w_left * (ws3_face(w_xm2, w_xm1, w_int, w_xp1, u_w_left) - w_int)) * inv_dx; \
                    float dw_dz_dn = (w_int - w_prev2) * inv_dz_prev; \
                    float dw_dz_up = (w_cur - w_int) * inv_dz_cur; \
                    float w_pos_f = max(w_int, 0.0f); \
                    float w_neg_f = min(w_int, 0.0f); \
                    float lim_pf = max(1.0f, w_pos_f * (dtau_2d / 0.50f) * inv_dz_prev); \
                    float lim_nf = max(1.0f, (-w_neg_f) * (dtau_2d / 0.50f) * inv_dz_cur); \
                    float adv_w_v = -((w_pos_f / lim_pf) * dw_dz_dn + (w_neg_f / lim_nf) * dw_dz_up); \
                    float tw_sl = adv_w_h + adv_w_v + dw_sgs[idx]; \
                    float rdw = 0.5f * (r_prev + r_cur); \
                    float rtw = 0.5f * (rtot_prev + rtot_cur); \
                    float thw = 0.5f * (thm_prev + thm_cur); \
                    float inv_dz_wm = inv_dz_w[m * dz_cols + col_dz]; \
                    float rdw_over_rtw = rdw / max(rtw, 1.0e-8f); \
                    float spw_m = sponge_cw[nz + m]; \
                    float fac_p = bdt2 * (rdw_over_rtw * inv_dz_wm); \
                    float fac_g = bdt2 * (0.5f * gravity * rdw_over_rtw); \
                    float c_dn = dp_prev * inv_dz_prev; \
                    float c_up = dp_cur * inv_dz_cur; \
                    float diag_m = max(1.0f + dt_ac * spw_m + fac_p * thw * (c_up + c_dn) + fac_g * (q_cur * inv_dz_cur - q_prev * inv_dz_prev), 0.5f); \
                    float dl_m = (m > 0u) ? (-fac_p * c_dn * thw_prev_m + fac_g * (q_prev * inv_dz_prev)) : 0.0f; \
                    float du_m = (m + 1u < nz - 1u) ? (-fac_p * c_up * (0.5f * (thm_cur + thm_next)) - fac_g * (q_cur * inv_dz_cur)) : 0.0f; \
                    float inv_den = 1.0f / max((m == 0u) ? diag_m : (diag_m - dl_m * c_prev), 1.0e-6f); \
                    c_prev = (m + 1u < nz - 1u) ? (du_m * inv_den) : 0.0f; \
                    thw_prev_m = thw; \
                    if (n_ac > 1u) { \
                        sb[m * 128u + 64u] = float4(rdw_over_rtw, rdw * tw_sl, dl_m, inv_den); \
                    } \
                    sb[m * 128u + 96u] = float4(rdw, thw, c_prev, T_prev); \
                    float nh_imb0 = (p_blend0 - p_blend_prev0) * inv_dz_wm + 0.5f * (rtot_blend0 + rtot_blend_prev0) * gravity; \
                    float rhs_m0 = dt_ac * (rdw * tw_sl - rdw_over_rtw * nh_imb0 - spw_m * fz_old_below0); \
                    d_prev0 = (m == 0u) ? (rhs_m0 * inv_den) : ((rhs_m0 - dl_m * d_prev0) * inv_den); \
                    D_STAR_SET(m, d_prev0); \
                } \
                p_blend_prev0 = p_blend0; \
                rtot_blend_prev0 = rtot_blend0; \
                fz_old_below0 = fz_old_above0; \
                thm_w_below0 = thm_w_above0; \
                r_prev = r_cur; T_prev = T_cur; q_prev = q_cur; u_prev = u_cur; v_prev = v_cur; \
                thm_prev = thm_cur; rtot_prev = rtot_cur; dp_prev = dp_cur; inv_dz_prev = inv_dz_cur; \
                w_ux_dn = w_ux_up; \
                wue_dn = wue_up; wve_dn = wve_up; uf_dn = uf_up; vf_dn = vf_up; \
                r_cur = r_next; T_cur = T_next; q_cur = q_next; u_cur = u_next; v_cur = v_next; \
                thm_cur = thm_next; dp_cur = dp_next; ap_cur = ap_next; rtot_cur = rtot_next; inv_dz_cur = inv_dz_next; \
                w_prev2 = w_below; \
                w_below = w_cur; \
                w_cur = (k + 2u <= nz) ? ((stg == 0u) ? w_base[(k + 2u) * M + tid] : ((k + 2u < nz) ? W_LOC_AT(k + 2u) : 0.0f)) : 0.0f; \
            } \
            if (n_ac > 1u) { \
                sb[(nz - 1u) * 128u + 96u] = float4(0.0f, 0.0f, 0.0f, T_prev); \
            } \
            if (active) { \
                v_dst[(nz - 1u) * M + tid] = v_new_prev; \
            } \
            for (uint ac = 0u; ac < n_ac; ++ac) { \
                bool first_ac = (ac == 0u); \
                bool last_ac  = (ac + 1u == n_ac); \
                bool first_acc = first_sub && first_ac; \
                bool last_acc  = last_sub && last_ac; \
                bool flush_dram = write_out_stage && last_ac; \
                if (ac > 0u) { \
                    float p_blend_prev = 0.0f; \
                    float rtot_blend_prev = 0.0f; \
                    float fz_old_below = 0.0f; \
                    float thm_w_below = 0.0f; \
                    float inv_dz_w_below = 0.0f; \
                    float d_prev = 0.0f; \
                    float r_cur_a = r_loc_s[lid]; \
                    float T_cur_a = T_loc_s[lid]; \
                    float thm_cur_a = T_cur_a / max(r_cur_a, 1.0e-8f); \
                    float4 c0_cur = sb[0u]; \
                    float4 c1_cur = sb[32u]; \
                    float4 w1_cur = sb[96u]; \
                    for (uint k = 0u; k < nz; ++k) { \
                        float4 c0_nxt = (k + 1u < nz) ? sb[(k + 1u) * 128u + 0u] : float4(0.0f); \
                        float4 c1_nxt = (k + 1u < nz) ? sb[(k + 1u) * 128u + 32u] : float4(0.0f); \
                        float4 w1_nxt = (k + 1u < nz) ? sb[(k + 1u) * 128u + 96u] : float4(0.0f); \
                        float4 w0_cur = (k >= 1u) ? sb[(k - 1u) * 128u + 64u] : float4(0.0f); \
                        uint idx = k * M + tid; \
                        uint sm_kl = k * 32u + lid; \
                        float4 c0 = c0_cur; \
                        float4 c1 = c1_cur; \
                        float4 w1_k = w1_cur; \
                        float T_base_k = w1_k.w; \
                        float u_old   = u_loc_s[sm_kl]; \
                        float ap = c0.x; \
                        float dp = c0.y; \
                        float p_k0 = fma(dp, T_cur_a - T_base_k, ap); \
                        float p_k1 = simd_shuffle(p_k0, l_xp1); \
                        float pgf_u = -(p_k1 - p_k0) * inv_dx * c0.w; \
                        float u_n = u_old + dt_ac * (c1.y + pgf_u); \
                        float fx_k = c0.z * (1.10f * u_n - 0.10f * u_old); \
                        float fx_thm_k = fx_k * c1.x; \
                        float fx_m = simd_shuffle(fx_k, l_xm1); \
                        float fx_thm_m = simd_shuffle(fx_thm_k, l_xm1); \
                        u_loc_s[sm_kl] = u_n; \
                        if (flush_dram && active) { \
                            u_dst[idx] = u_n; \
                        } \
                        if (accum != 0u && active) { \
                            float fx_sum = first_acc ? fx_k : (fx_acc[idx] + fx_k); \
                            fx_acc[idx] = last_acc ? (fx_sum * inv_nac_tot) : fx_sum; \
                        } \
                        float div_h_rho = (fx_k - fx_m) * inv_dx; \
                        float div_h_Thm = (fx_thm_k - fx_thm_m) * inv_dx; \
                        float r_next_a = 0.0f; \
                        float T_next_a = 0.0f; \
                        float thm_next_a = 0.0f; \
                        float fz_old_above = 0.0f; \
                        float thm_w_above = 0.0f; \
                        float inv_dz_w_ab = 0.0f; \
                        if (k + 1u < nz) { \
                            uint sm_kp = (k + 1u) * 32u + lid; \
                            r_next_a = r_loc_s[sm_kp]; \
                            T_next_a = T_loc_s[sm_kp]; \
                            thm_next_a = T_next_a / max(r_next_a, 1.0e-8f); \
                            float w_ab = W_LOC_AT(k + 1u); \
                            fz_old_above = w1_k.x * w_ab; \
                            inv_dz_w_ab = inv_dz_w[k * dz_cols + col_dz]; \
                            float sgn_up = (w_ab > 0.0f) ? 1.0f : ((w_ab < 0.0f) ? -1.0f : 0.0f); \
                            float beta_up = clamp((fabs(w_ab) * dt_ac * inv_dz_w_ab - 0.15f) * 4.0f, 0.0f, 1.0f); \
                            thm_w_above = 0.5f * (thm_cur_a + thm_next_a) - 0.5f * beta_up * sgn_up * (thm_next_a - thm_cur_a); \
                        } \
                        float inv_dz_k = inv_dz_c[k * dz_cols + col_dz]; \
                        float r_dag = r_cur_a - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) * inv_dz_k); \
                        float T_dag = T_cur_a + dt_ac * (-div_h_Thm - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) * inv_dz_k + c1.z); \
                        r_loc_s[sm_kl] = r_dag; \
                        T_loc_s[sm_kl] = T_dag; \
                        float p_blend = fma(dp, ((1.0f - beta) * T_cur_a + beta * T_dag) - T_base_k, ap); \
                        float rtot_blend = ((1.0f - beta) * r_cur_a + beta * r_dag) * c1.w; \
                        if (k >= 1u) { \
                            uint um = k - 1u; \
                            float4 w0_m = w0_cur; \
                            float nh_imb = (p_blend - p_blend_prev) * inv_dz_w_below + 0.5f * (rtot_blend + rtot_blend_prev) * gravity; \
                            float rhs_m = dt_ac * (w0_m.y - w0_m.x * nh_imb - sponge_cw[nz + um] * fz_old_below); \
                            float inv_den = w0_m.w; \
                            d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - w0_m.z * d_prev) * inv_den); \
                            D_STAR_SET(um, d_prev); \
                        } \
                        p_blend_prev = p_blend; \
                        rtot_blend_prev = rtot_blend; \
                        fz_old_below = fz_old_above; \
                        thm_w_below = thm_w_above; \
                        inv_dz_w_below = inv_dz_w_ab; \
                        r_cur_a = r_next_a; \
                        T_cur_a = T_next_a; \
                        thm_cur_a = thm_next_a; \
                        c0_cur = c0_nxt; \
                        c1_cur = c1_nxt; \
                        w1_cur = w1_nxt; \
                    } \
                } \
                float dfz_above = 0.0f; \
                float thm_w_above = 0.0f; \
                float4 w1_b = sb[(nz - 2u) * 128u + 96u]; \
                for (int m = int(nz) - 2; m >= 0; --m) { \
                    uint um = uint(m); \
                    float4 w1_b_nxt = (um > 0u) ? sb[(um - 1u) * 128u + 96u] : float4(0.0f); \
                    uint k_layer = um + 1u; \
                    uint sm_kl = k_layer * 32u + lid; \
                    uint w_idx = k_layer * M + tid; \
                    float4 w1_m = w1_b; \
                    w1_b = w1_b_nxt; \
                    float dfz_cur = (m == int(nz) - 2) ? D_STAR_GET(um) : (D_STAR_GET(um) - w1_m.z * dfz_above); \
                    float rdw_m = w1_m.x; \
                    float w_old_m = first_ac ? w_base[w_idx] : W_LOC_AT(k_layer); \
                    float fz_old_m = rdw_m * w_old_m; \
                    float fz_new_m = fz_old_m + dfz_cur; \
                    float w_new = fz_new_m / max(rdw_m, 1.0e-8f); \
                    float thm_w_m = w1_m.y; \
                    float inv_dz_l = inv_dz_c[k_layer * dz_cols + col_dz]; \
                    float r_nl = max(r_loc_s[sm_kl] - beta * dt_ac * (dfz_above - dfz_cur) * inv_dz_l, 1.0e-8f); \
                    float T_nl = T_loc_s[sm_kl] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) * inv_dz_l; \
                    r_loc_s[sm_kl] = r_nl; \
                    T_loc_s[sm_kl] = T_nl; \
                    W_LOC_AT(k_layer) = w_new; \
                    if (active) { \
                        if (flush_dram) { \
                            w_dst[w_idx] = w_new; \
                            r_dst[w_idx] = r_nl; \
                            T_dst[w_idx] = T_nl; \
                        } \
                        if (accum != 0u) { \
                            float fz_inc = fz_old_m + beta * dfz_cur; \
                            float fz_sum = first_acc ? fz_inc : (fz_acc[w_idx] + fz_inc); \
                            fz_acc[w_idx] = last_acc ? (fz_sum * inv_nac_tot) : fz_sum; \
                        } \
                    } \
                    dfz_above = dfz_cur; \
                    thm_w_above = thm_w_m; \
                } \
                float inv_dz_0 = inv_dz_c[col_dz]; \
                float r_n0 = max(r_loc_s[lid] - beta * dt_ac * dfz_above * inv_dz_0, 1.0e-8f); \
                float T_n0 = T_loc_s[lid] - beta * dt_ac * (thm_w_above * dfz_above) * inv_dz_0; \
                r_loc_s[lid] = r_n0; \
                T_loc_s[lid] = T_n0; \
                if (active) { \
                    if (flush_dram) { \
                        w_dst[tid] = 0.0f; \
                        w_dst[nz * M + tid] = 0.0f; \
                        r_dst[tid] = r_n0; \
                        T_dst[tid] = T_n0; \
                    } \
                    if (accum != 0u && last_acc) { \
                        fz_acc[tid] = 0.0f; \
                        fz_acc[nz * M + tid] = 0.0f; \
                    } \
                } \
            } \
        } \
    } \
    }

kernel void crm_2d_rk3_smem_simd(
    device const float* rho0       [[buffer(0)]],
    device const float* Thm0       [[buffer(1)]],
    device const float* u0_in      [[buffer(2)]],
    device const float* v0_in      [[buffer(3)]],
    device const float* w0_in      [[buffer(4)]],
    device float* rho_s            [[buffer(5)]],
    device float* Thm_s            [[buffer(6)]],
    device float* u_s              [[buffer(7)]],
    device float* v_s              [[buffer(8)]],
    device float* w_s              [[buffer(9)]],
    device float* rho_b2           [[buffer(10)]],
    device float* Thm_b2           [[buffer(11)]],
    device float* u_b2             [[buffer(12)]],
    device float* v_b2             [[buffer(13)]],
    device float* w_b2             [[buffer(14)]],
    device const float* q_n_in     [[buffer(15)]],
    device const float* q_p_in     [[buffer(16)]],
    device const float* du_sgs     [[buffer(17)]],
    device const float* dv_sgs     [[buffer(18)]],
    device const float* dw_sgs     [[buffer(19)]],
    device const float* tend_Thm   [[buffer(20)]],
    device const float* inv_dz_c   [[buffer(21)]],
    device const float* inv_dz_w   [[buffer(22)]],
    device const float* sponge_cw  [[buffer(23)]],
    device const float* f_cor_in   [[buffer(24)]],
    device float4* stage_buf       [[buffer(25)]],
    device float* fx_acc           [[buffer(26)]],
    device float* fz_acc           [[buffer(27)]],
    constant ulong4& u_p0          [[buffer(28)]],
    constant float4& f_p0          [[buffer(29)]],
    constant float4& f_p1          [[buffer(30)]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float w_loc_s[48u * 32u];
    threadgroup float r_loc_s[48u * 32u];
    threadgroup float T_loc_s[48u * 32u];
    threadgroup float u_loc_s[48u * 32u];
    float d_star_reg[48u];
#define _WL_SM48(k) (w_loc_s[(k) * 32u + lid])
#define _DS_SET48(m, v) do { d_star_reg[(m)] = (v); } while (0)
#define _DS_GET48(m) (d_star_reg[(m)])
    AOBA_CRM_2D_RK3_SMEM_BODY(_WL_SM48, _DS_SET48, _DS_GET48)
#undef _DS_GET48
#undef _DS_SET48
#undef _WL_SM48
}

kernel void crm_2d_rk3_smem_simd_64(
    device const float* rho0       [[buffer(0)]],
    device const float* Thm0       [[buffer(1)]],
    device const float* u0_in      [[buffer(2)]],
    device const float* v0_in      [[buffer(3)]],
    device const float* w0_in      [[buffer(4)]],
    device float* rho_s            [[buffer(5)]],
    device float* Thm_s            [[buffer(6)]],
    device float* u_s              [[buffer(7)]],
    device float* v_s              [[buffer(8)]],
    device float* w_s              [[buffer(9)]],
    device float* rho_b2           [[buffer(10)]],
    device float* Thm_b2           [[buffer(11)]],
    device float* u_b2             [[buffer(12)]],
    device float* v_b2             [[buffer(13)]],
    device float* w_b2             [[buffer(14)]],
    device const float* q_n_in     [[buffer(15)]],
    device const float* q_p_in     [[buffer(16)]],
    device const float* du_sgs     [[buffer(17)]],
    device const float* dv_sgs     [[buffer(18)]],
    device const float* dw_sgs     [[buffer(19)]],
    device const float* tend_Thm   [[buffer(20)]],
    device const float* inv_dz_c   [[buffer(21)]],
    device const float* inv_dz_w   [[buffer(22)]],
    device const float* sponge_cw  [[buffer(23)]],
    device const float* f_cor_in   [[buffer(24)]],
    device float4* stage_buf       [[buffer(25)]],
    device float* fx_acc           [[buffer(26)]],
    device float* fz_acc           [[buffer(27)]],
    constant ulong4& u_p0          [[buffer(28)]],
    constant float4& f_p0          [[buffer(29)]],
    constant float4& f_p1          [[buffer(30)]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float d_star_s[64u * 32u];
    threadgroup float r_loc_s[64u * 32u];
    threadgroup float T_loc_s[64u * 32u];
    threadgroup float u_loc_s[64u * 32u];
    float w_loc_s[65u];
#define _WL_REG(k) (w_loc_s[(k)])
#define _DS_SET64(m, v) do { d_star_s[(m) * 32u + lid] = (v); } while (0)
#define _DS_GET64(m) (d_star_s[(m) * 32u + lid])
    AOBA_CRM_2D_RK3_SMEM_BODY(_WL_REG, _DS_SET64, _DS_GET64)
#undef _DS_GET64
#undef _DS_SET64
#undef _WL_REG
}

kernel void crm_2d_sgs_simd(
    device const float* rho_d      [[buffer(0)]],
    device const float* u          [[buffer(1)]],
    device const float* v          [[buffer(2)]],
    device const float* w          [[buffer(3)]],
    device const float* theta_m    [[buffer(4)]],
    device const float* dz_c       [[buffer(5)]],
    device const float* dz_w_int   [[buffer(6)]],
    device const float* cs_lam2_b  [[buffer(7)]],
    device float* du_sgs_out       [[buffer(8)]],
    device float* dv_sgs_out       [[buffer(9)]],
    device float* dw_sgs_out       [[buffer(10)]],
    device float* dThm_sgs_out     [[buffer(11)]],
    constant ulong4& u_p0          [[buffer(12)]],  // [nz, n_col, nx, dz_cols]
    constant float4& f_p           [[buffer(13)]],  // [dx, dy, gravity, c_s]
    device const float* theta_v    [[buffer(14)]],
    uint gid                       [[thread_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w);

    uint col = gid / nx;
    uint ix = gid - col * nx;
    bool active = (col < n_col);
    uint col_s = active ? col : 0u;
    uint M = n_col * nx;
    uint tid = col_s * nx + ix;
    uint col_dz = (dz_cols > 1u) ? col_s : 0u;

    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));

    float dx = f_p.x;
    float dy = f_p.y;
    float gravity = f_p.z;
    float inv_dx = 1.0f / dx;
    float inv_dx2 = inv_dx * inv_dx;
    float nu_bg = 0.001f * (dx * dy) / 10.0f;

    float u_cur = u[tid];
    float v_cur = v[tid];
    float th_cur = theta_m[tid];
    float thv_cur = theta_v[tid];
    float uc_cur = 0.5f * (u_cur + simd_shuffle(u_cur, l_xm1));
    float w_cur = w[tid];

    float uc_prev = 0.0f, v_prev = 0.0f, thv_prev = 0.0f, nu_prev = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        float w_above = w[(k + 1u) * M + tid];

        float u_next = 0.0f, v_next = 0.0f, th_next = 0.0f, thv_next = 0.0f, uc_next = 0.0f;
        if (k + 1u < nz) {
            uint idx_n = (k + 1u) * M + tid;
            u_next = u[idx_n];
            v_next = v[idx_n];
            th_next = theta_m[idx_n];
            thv_next = theta_v[idx_n];
            uc_next = 0.5f * (u_next + simd_shuffle(u_next, l_xm1));
        }

        float u_xm1 = simd_shuffle(u_cur, l_xm1);
        float u_xp1 = simd_shuffle(u_cur, l_xp1);
        float v_xm1 = simd_shuffle(v_cur, l_xm1);
        float v_xp1 = simd_shuffle(v_cur, l_xp1);

        float du_dx = (u_cur - u_xm1) * inv_dx;
        float dv_dx = 0.5f * (v_xp1 - v_xm1) * inv_dx;
        float dz = dz_c[k * dz_cols + col_dz];
        float dw_dz = (w_above - w_cur) / dz;

        float du_dz = 0.0f;
        float dv_dz = 0.0f;
        float n2 = 0.0f;
        if (k + 1u < nz) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            du_dz += 0.5f * (uc_next - uc_cur) / dzw;
            dv_dz += 0.5f * (v_next - v_cur) / dzw;
            n2 += 0.5f * (gravity / max(0.5f * (thv_next + thv_cur), 200.0f)) * ((thv_next - thv_cur) / dzw);
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            du_dz += 0.5f * (uc_cur - uc_prev) / dzw;
            dv_dz += 0.5f * (v_cur - v_prev) / dzw;
            n2 += 0.5f * (gravity / max(0.5f * (thv_cur + thv_prev), 200.0f)) * ((thv_cur - thv_prev) / dzw);
        }

        float s2 = 2.0f * (du_dx * du_dx + dw_dz * dw_dz) + dv_dx * dv_dx + du_dz * du_dz + dv_dz * dv_dz;
        float strain_mag = sqrt(max(s2, 1.0e-12f));
        float cs_lam2_s = cs_lam2_b[k * dz_cols + col_dz] * strain_mag;
        float ri = max(n2 / max(strain_mag * strain_mag, 1.0e-10f), -50.0f);

        float pr_n = 0.70f;
        float ri_c = 0.25f;
        float g_coef = (1.0f - pr_n) / ri_c;
        float nu_sgs = 0.0f;
        float d_sgs = 0.0f;
        if (ri < 0.0f) {
            nu_sgs = cs_lam2_s * sqrt(1.0f - 16.0f * ri);
            d_sgs  = (cs_lam2_s / pr_n) * sqrt(1.0f - 40.0f * ri);
        } else if (ri < ri_c) {
            float sf = 1.0f - ri / ri_c;
            float stab_fac = sf * sf * sf * sf;
            nu_sgs = cs_lam2_s * stab_fac;
            d_sgs  = (cs_lam2_s / pr_n) * stab_fac * (1.0f - g_coef * ri);
        }
        float nu_max_2d = f_p.w;
        if (nu_max_2d > 0.0f) {
            nu_sgs = min(nu_sgs, max(nu_max_2d - nu_bg, 0.0f));
            d_sgs  = min(d_sgs, nu_max_2d);
        }

        float nu_eff = nu_sgs + nu_bg;
        float nu_xp1 = simd_shuffle(nu_eff, l_xp1);
        float nu_xm1 = simd_shuffle(nu_eff, l_xm1);
        float du_v = (nu_xp1 * (u_xp1 - u_cur) - nu_eff * (u_cur - u_xm1)) * inv_dx2;
        float dv_v = (0.5f * (nu_eff + nu_xp1) * (v_xp1 - v_cur) - 0.5f * (nu_xm1 + nu_eff) * (v_cur - v_xm1)) * inv_dx2;

        float w_xm1 = simd_shuffle(w_cur, l_xm1);
        float w_xp1 = simd_shuffle(w_cur, l_xp1);
        float nu_w = 0.5f * (nu_prev + nu_sgs) + nu_bg;
        float nu_w_xp1 = simd_shuffle(nu_w, l_xp1);
        float nu_w_xm1 = simd_shuffle(nu_w, l_xm1);
        float dw_v = (0.5f * (nu_w + nu_w_xp1) * (w_xp1 - w_cur) - 0.5f * (nu_w_xm1 + nu_w) * (w_cur - w_xm1)) * inv_dx2;

        float r_cur = rho_d[idx];
        float r_xp1 = simd_shuffle(r_cur, l_xp1);
        float d_xp1 = simd_shuffle(d_sgs, l_xp1);
        float th_xp1 = simd_shuffle(th_cur, l_xp1);
        float fth_xp = -0.25f * (r_cur + r_xp1) * (d_sgs + d_xp1) * (th_xp1 - th_cur) * inv_dx;
        float fth_xm = simd_shuffle(fth_xp, l_xm1);
        float dThm_v = -(fth_xp - fth_xm) * inv_dx;

        if (active) {
            du_sgs_out[idx] = du_v;
            dv_sgs_out[idx] = dv_v;
            dThm_sgs_out[idx] = dThm_v;
            if (k == 0u) {
                dw_sgs_out[tid] = 0.0f;
                dw_sgs_out[nz * M + tid] = 0.0f;
            } else {
                dw_sgs_out[idx] = dw_v;
            }
        }

        uc_prev = uc_cur; v_prev = v_cur; thv_prev = thv_cur; nu_prev = nu_sgs;
        u_cur = u_next; v_cur = v_next; th_cur = th_next; thv_cur = thv_next; uc_cur = uc_next;
        w_cur = w_above;
    }
}

kernel void crm_2d_fct_simd_pair(
    device const float* q0_in      [[buffer(0)]],
    device const float* q1_in      [[buffer(1)]],
    device const float* rho_old    [[buffer(2)]],
    device const float* rho_new    [[buffer(3)]],
    device const float* fx         [[buffer(4)]],
    device const float* fz         [[buffer(5)]],
    device const float* dz_c       [[buffer(6)]],
    device float* q0_out           [[buffer(7)]],
    device float* q1_out           [[buffer(8)]],
    constant ulong4& u_p0          [[buffer(9)]],   // [nz, n_col, nx, (dz_cols<<16) | n_tg_per_tr]
    constant float4& f_p           [[buffer(10)]],  // [dt, dx, 0, 0]
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w >> 16u);
    uint n_tg = uint(u_p0.w & 0xFFFFu);

    uint b = tg_id / n_tg;
    uint tg_loc = tg_id - b * n_tg;
    uint g_loc = tg_loc * 64u + lid;

    uint col = g_loc / nx;
    uint ix = g_loc - col * nx;
    bool active = (col < n_col);
    uint col_s = active ? col : 0u;
    uint M = n_col * nx;
    uint tid = col_s * nx + ix;
    uint col_dz = (dz_cols > 1u) ? col_s : 0u;

    device const float* q_in = (b == 0u) ? q0_in : q1_in;
    device float* q_out = (b == 0u) ? q0_out : q1_out;

    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask));

    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float eps = 1.0e-20f;

    float q_td[64];
    float ax[64];
    float az[64];
    float r_p[64];
    float r_m[64];

    // Pass 1: Explicit-horizontal, implicit-vertical monotone donor-cell Thomas solve
    az[0] = 0.0f;
    float q_km1 = 0.0f;
    float q_k   = q_in[tid];
    float q_kp1 = (nz > 1u) ? q_in[M + tid] : q_k;
    float q_kp2 = (nz > 2u) ? q_in[2u * M + tid] : q_kp1;
    float c_prev = 0.0f;
    float d_prev = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        float q_xm1 = simd_shuffle(q_k, l_xm1);
        float q_xp1 = simd_shuffle(q_k, l_xp1);
        float q_xp2 = simd_shuffle(q_k, l_xp2);

        float fx_self = fx[idx];
        float fl_x_self = max(fx_self, 0.0f) * q_k + min(fx_self, 0.0f) * q_xp1;
        float fl_x_xm1  = simd_shuffle(fl_x_self, l_xm1);
        float fh_x_self = fx_self * ((-q_xm1 + 7.0f * q_k + 7.0f * q_xp1 - q_xp2) * (1.0f / 12.0f));
        ax[k] = fh_x_self - fl_x_self;

        if (k + 1u < nz) {
            uint m = k + 1u;
            float fz_up_f = fz[m * M + tid];
            if (nz >= 4u && m >= 2u && m <= nz - 2u) {
                az[m] = fz_up_f * ((-q_km1 + 7.0f * q_k + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f));
            } else {
                az[m] = fz_up_f * (0.5f * (q_k + q_kp1));
            }
        }

        float dz_k = dz_c[k * dz_cols + col_dz];
        float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx;
        float rhs_k = max(rho_old[idx] * dz_k * q_k - dt * dz_k * div_fl_h, 0.0f);

        float fz_dn = (k > 0u) ? fz[k * M + tid] : 0.0f;
        float fz_up = (k + 1u < nz) ? fz[(k + 1u) * M + tid] : 0.0f;
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
        float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f;
        float b_k = max(rho_new[idx], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));

        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev);
        float inv_den = 1.0f / max(den, 1.0e-20f);
        c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f;
        d_prev = (k == 0u) ? (rhs_k * inv_den) : ((rhs_k - a_k * d_prev) * inv_den);
        r_p[k] = c_prev;
        r_m[k] = d_prev;

        q_km1 = q_k;
        q_k = q_kp1;
        q_kp1 = q_kp2;
        q_kp2 = (k + 3u < nz) ? q_in[(k + 3u) * M + tid] : q_kp1;
    }

    float q_next = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        float sol = (ki == int(nz) - 1) ? r_m[k] : (r_m[k] - r_p[k] * q_next);
        q_next = max(sol, 0.0f);
        q_td[k] = q_next;
        float q_orig = q_in[k * M + tid];
        r_p[k] = max(q_orig, q_next);
        r_m[k] = min(q_orig, q_next);
    }
    for (uint m = 1u; m < nz; ++m) {
        float fz_m = fz[m * M + tid];
        float fl_z_impl = max(fz_m, 0.0f) * q_td[m - 1u] + min(fz_m, 0.0f) * q_td[m];
        az[m] -= fl_z_impl;
    }

    // Pass 2: 5-point cross neighborhood bounds + Zalesak ratios R^+, R^-
    float qhi_prev = r_p[0];
    float qlo_prev = r_m[0];
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        float qhi_cur = r_p[k];
        float qlo_cur = r_m[k];
        float qhi_next = (k + 1u < nz) ? r_p[k + 1u] : qhi_cur;
        float qlo_next = (k + 1u < nz) ? r_m[k + 1u] : qlo_cur;

        float qhi_xm1 = simd_shuffle(qhi_cur, l_xm1);
        float qhi_xp1 = simd_shuffle(qhi_cur, l_xp1);
        float qlo_xm1 = simd_shuffle(qlo_cur, l_xm1);
        float qlo_xp1 = simd_shuffle(qlo_cur, l_xp1);

        float q_max = max(qhi_cur, max(max(qhi_prev, qhi_next), max(qhi_xm1, qhi_xp1)));
        float q_min = min(qlo_cur, min(min(qlo_prev, qlo_next), min(qlo_xm1, qlo_xp1)));

        float ax0 = ax[k];
        float ax_m = simd_shuffle(ax0, l_xm1);
        float az_dn = az[k];
        float az_up = (k + 1u < nz) ? az[k + 1u] : 0.0f;
        float inv_dz = 1.0f / dz_c[k * dz_cols + col_dz];

        float p_plus  = dt * ((max(ax_m, 0.0f) - min(ax0, 0.0f)) * inv_dx + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz);
        float p_minus = dt * ((max(ax0, 0.0f) - min(ax_m, 0.0f)) * inv_dx + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz);

        float rho_safe = max(rho_new[idx], 1.0e-8f);
        float q_plus  = rho_safe * max(q_max - q_td[k], 0.0f);
        float q_minus = rho_safe * max(q_td[k] - q_min, 0.0f);

        r_p[k] = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f;
        r_m[k] = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;

        qhi_prev = qhi_cur;
        qlo_prev = qlo_cur;
    }

    // Pass 3: Face limiters & final anti-diffusive correction
    float az_lim_dn = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        float rp0 = r_p[k];
        float rm0 = r_m[k];
        float rp_x1 = simd_shuffle(rp0, l_xp1);
        float rm_x1 = simd_shuffle(rm0, l_xp1);

        float ax0 = ax[k];
        float cx = (ax0 >= 0.0f) ? min(rm0, rp_x1) : min(rp0, rm_x1);
        float ax_lim = cx * ax0;
        float ax_lim_m = simd_shuffle(ax_lim, l_xm1);

        float az_lim_up = 0.0f;
        if (k + 1u < nz) {
            float az_u = az[k + 1u];
            float cz = (az_u >= 0.0f) ? min(rm0, r_p[k + 1u]) : min(rp0, r_m[k + 1u]);
            az_lim_up = cz * az_u;
        }

        float inv_dz = 1.0f / dz_c[k * dz_cols + col_dz];
        float div_anti = (ax_lim - ax_lim_m) * inv_dx + (az_lim_up - az_lim_dn) * inv_dz;
        float rho_safe = max(rho_new[idx], 1.0e-8f);
        if (active) {
            q_out[idx] = max(q_td[k] - (dt / rho_safe) * div_anti, 0.0f);
        }
        az_lim_dn = az_lim_up;
    }
}

// L2-coherent 1..4-tracer 2D Zalesak FCT kernel with unconditionally monotone
// implicit-vertical Thomas donor-cell predictor (nz <= 64, nx in {2,4,8,16,32}).
#define AOBA_CRM_2D_FCT_QUAD_IMPL(TG_SIZE, AZ_AT, RP_AT, RM_AT) \
    uint nz = uint(u_p0.x); \
    uint n_col = uint(u_p0.y); \
    uint nx = uint(u_p0.z); \
    uint dz_cols = uint(u_p0.w >> 16u); \
    uint n_tr = uint(u_p0.w & 0xFFFFu); \
    uint tg_loc = tg_id / n_tr; \
    uint b = tg_id - tg_loc * n_tr; \
    uint g_loc = tg_loc * (TG_SIZE) + lid; \
    uint col = g_loc / nx; \
    uint ix = g_loc - col * nx; \
    bool active = (col < n_col); \
    uint col_s = active ? col : 0u; \
    uint M = n_col * nx; \
    uint tid = col_s * nx + ix; \
    uint col_dz = (dz_cols > 1u) ? col_s : 0u; \
    device const float* q_in = (b == 0u) ? q0_in : ((b == 1u) ? q1_in : ((b == 2u) ? q2_in : q3_in)); \
    device float* q_out = (b == 0u) ? q0_out : ((b == 1u) ? q1_out : ((b == 2u) ? q2_out : q3_out)); \
    uint mask = nx - 1u; \
    uint lane_base = simd_lane & (~mask); \
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask)); \
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask)); \
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask)); \
    float dt = f_p.x; \
    float inv_dx = 1.0f / f_p.y; \
    float eps = 1.0e-20f; \
    AZ_AT(0u) = 0.0f; \
    float q_km1 = 0.0f; \
    float q_k   = q_in[tid]; \
    float q_kp1 = (nz > 1u) ? q_in[M + tid] : q_k; \
    float q_kp2 = (nz > 2u) ? q_in[2u * M + tid] : q_kp1; \
    float c_prev = 0.0f; \
    float d_prev = 0.0f; \
    float fz_dn = 0.0f; \
    for (uint k = 0u; k < nz; ++k) { \
        uint idx = k * M + tid; \
        float q_xp1 = simd_shuffle(q_k, l_xp1); \
        float fx_self = fx[idx]; \
        float fl_x_self = max(fx_self, 0.0f) * q_k + min(fx_self, 0.0f) * q_xp1; \
        float fl_x_xm1  = simd_shuffle(fl_x_self, l_xm1); \
        float fz_up = 0.0f; \
        if (k + 1u < nz) { \
            uint m = k + 1u; \
            fz_up = fz[m * M + tid]; \
            if (nz >= 4u && m >= 2u && m <= nz - 2u) { \
                AZ_AT(m) = fz_up * ((-q_km1 + 7.0f * q_k + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f)); \
            } else { \
                AZ_AT(m) = fz_up * (0.5f * (q_k + q_kp1)); \
            } \
        } \
        float dz_k = dz_c[k * dz_cols + col_dz]; \
        float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx; \
        float rhs_k = max(rho_old[idx] * dz_k * q_k - dt * dz_k * div_fl_h, 0.0f); \
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f; \
        float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f; \
        float b_k = max(rho_new[idx], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f)); \
        fz_dn = fz_up; \
        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev); \
        float inv_den = 1.0f / max(den, 1.0e-20f); \
        c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f; \
        d_prev = (k == 0u) ? (rhs_k * inv_den) : ((rhs_k - a_k * d_prev) * inv_den); \
        RP_AT(k) = c_prev; \
        RM_AT(k) = d_prev; \
        q_km1 = q_k; \
        q_k = q_kp1; \
        q_kp1 = q_kp2; \
        q_kp2 = (k + 3u < nz) ? q_in[(k + 3u) * M + tid] : q_kp1; \
    } \
    float q_next = 0.0f; \
    for (int ki = int(nz) - 1; ki >= 0; --ki) { \
        uint k = uint(ki); \
        uint idx = k * M + tid; \
        float q_above = q_next; \
        float sol = (ki == int(nz) - 1) ? RM_AT(k) : (RM_AT(k) - RP_AT(k) * q_next); \
        q_next = max(sol, 0.0f); \
        if (active) { \
            q_out[idx] = q_next; \
        } \
        if (k + 1u < nz) { \
            uint m = k + 1u; \
            float fz_m = fz[m * M + tid]; \
            AZ_AT(m) -= (max(fz_m, 0.0f) * q_next + min(fz_m, 0.0f) * q_above); \
        } \
        float q_orig = q_in[idx]; \
        RP_AT(k) = max(q_orig, q_next); \
        RM_AT(k) = min(q_orig, q_next); \
    } \
    float qhi_prev = RP_AT(0u); \
    float qlo_prev = RM_AT(0u); \
    for (uint k = 0u; k < nz; ++k) { \
        uint idx = k * M + tid; \
        float qhi_cur = RP_AT(k); \
        float qlo_cur = RM_AT(k); \
        float qhi_next = (k + 1u < nz) ? RP_AT(k + 1u) : qhi_cur; \
        float qlo_next = (k + 1u < nz) ? RM_AT(k + 1u) : qlo_cur; \
        float qhi_xm1 = simd_shuffle(qhi_cur, l_xm1); \
        float qhi_xp1 = simd_shuffle(qhi_cur, l_xp1); \
        float qlo_xm1 = simd_shuffle(qlo_cur, l_xm1); \
        float qlo_xp1 = simd_shuffle(qlo_cur, l_xp1); \
        float q_max = max(qhi_cur, max(max(qhi_prev, qhi_next), max(qhi_xm1, qhi_xp1))); \
        float q_min = min(qlo_cur, min(min(qlo_prev, qlo_next), min(qlo_xm1, qlo_xp1))); \
        float qo = q_in[idx]; \
        float qo_xm1 = simd_shuffle(qo, l_xm1); \
        float qo_xp1 = simd_shuffle(qo, l_xp1); \
        float qo_xp2 = simd_shuffle(qo, l_xp2); \
        float fxs = fx[idx]; \
        float ax0 = fxs * ((-qo_xm1 + 7.0f * qo + 7.0f * qo_xp1 - qo_xp2) * (1.0f / 12.0f)) - (max(fxs, 0.0f) * qo + min(fxs, 0.0f) * qo_xp1); \
        float ax_m = simd_shuffle(ax0, l_xm1); \
        float az_dn = AZ_AT(k); \
        float az_up = (k + 1u < nz) ? AZ_AT(k + 1u) : 0.0f; \
        float inv_dz = 1.0f / dz_c[k * dz_cols + col_dz]; \
        float p_plus  = dt * ((max(ax_m, 0.0f) - min(ax0, 0.0f)) * inv_dx + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz); \
        float p_minus = dt * ((max(ax0, 0.0f) - min(ax_m, 0.0f)) * inv_dx + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz); \
        float rho_safe = max(rho_new[idx], 1.0e-8f); \
        float q_td_k = active ? q_out[idx] : 0.0f; \
        float q_plus  = rho_safe * max(q_max - q_td_k, 0.0f); \
        float q_minus = rho_safe * max(q_td_k - q_min, 0.0f); \
        RP_AT(k) = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f; \
        RM_AT(k) = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f; \
        qhi_prev = qhi_cur; \
        qlo_prev = qlo_cur; \
    } \
    float az_lim_dn = 0.0f; \
    for (uint k = 0u; k < nz; ++k) { \
        uint idx = k * M + tid; \
        float rp0 = RP_AT(k); \
        float rm0 = RM_AT(k); \
        float rp_x1 = simd_shuffle(rp0, l_xp1); \
        float rm_x1 = simd_shuffle(rm0, l_xp1); \
        float qo = q_in[idx]; \
        float qo_xm1 = simd_shuffle(qo, l_xm1); \
        float qo_xp1 = simd_shuffle(qo, l_xp1); \
        float qo_xp2 = simd_shuffle(qo, l_xp2); \
        float fxs = fx[idx]; \
        float ax0 = fxs * ((-qo_xm1 + 7.0f * qo + 7.0f * qo_xp1 - qo_xp2) * (1.0f / 12.0f)) - (max(fxs, 0.0f) * qo + min(fxs, 0.0f) * qo_xp1); \
        float cx = (ax0 >= 0.0f) ? min(rm0, rp_x1) : min(rp0, rm_x1); \
        float ax_lim = cx * ax0; \
        float ax_lim_m = simd_shuffle(ax_lim, l_xm1); \
        float az_lim_up = 0.0f; \
        if (k + 1u < nz) { \
            float az_u = AZ_AT(k + 1u); \
            float cz = (az_u >= 0.0f) ? min(rm0, RP_AT(k + 1u)) : min(rp0, RM_AT(k + 1u)); \
            az_lim_up = cz * az_u; \
        } \
        float inv_dz = 1.0f / dz_c[k * dz_cols + col_dz]; \
        float div_anti = (ax_lim - ax_lim_m) * inv_dx + (az_lim_up - az_lim_dn) * inv_dz; \
        float rho_safe = max(rho_new[idx], 1.0e-8f); \
        if (active) { \
            q_out[idx] = max(q_out[idx] - (dt / rho_safe) * div_anti, 0.0f); \
        } \
        az_lim_dn = az_lim_up; \
    }

kernel void crm_2d_fct_simd_quad(
    device const float* q0_in      [[buffer(0)]],
    device const float* q1_in      [[buffer(1)]],
    device const float* q2_in      [[buffer(2)]],
    device const float* q3_in      [[buffer(3)]],
    device const float* rho_old    [[buffer(4)]],
    device const float* rho_new    [[buffer(5)]],
    device const float* fx         [[buffer(6)]],
    device const float* fz         [[buffer(7)]],
    device const float* dz_c       [[buffer(8)]],
    device float* q0_out           [[buffer(9)]],
    device float* q1_out           [[buffer(10)]],
    device float* q2_out           [[buffer(11)]],
    device float* q3_out           [[buffer(12)]],
    constant ulong4& u_p0          [[buffer(13)]],  // [nz, n_col, nx, (dz_cols<<16) | n_tr]
    constant float4& f_p           [[buffer(14)]],  // [dt, dx, 0, 0]
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    float az[64];
    float r_p[64];
    float r_m[64];
#define _Q_AZ(k) (az[(k)])
#define _Q_RP(k) (r_p[(k)])
#define _Q_RM(k) (r_m[(k)])
    AOBA_CRM_2D_FCT_QUAD_IMPL(64u, _Q_AZ, _Q_RP, _Q_RM)
#undef _Q_AZ
#undef _Q_RP
#undef _Q_RM
}

kernel void crm_2d_fct_simd_quad_smem(
    device const float* q0_in      [[buffer(0)]],
    device const float* q1_in      [[buffer(1)]],
    device const float* q2_in      [[buffer(2)]],
    device const float* q3_in      [[buffer(3)]],
    device const float* rho_old    [[buffer(4)]],
    device const float* rho_new    [[buffer(5)]],
    device const float* fx         [[buffer(6)]],
    device const float* fz         [[buffer(7)]],
    device const float* dz_c       [[buffer(8)]],
    device float* q0_out           [[buffer(9)]],
    device float* q1_out           [[buffer(10)]],
    device float* q2_out           [[buffer(11)]],
    device float* q3_out           [[buffer(12)]],
    constant ulong4& u_p0          [[buffer(13)]],  // [nz, n_col, nx, (dz_cols<<16) | n_tr]
    constant float4& f_p           [[buffer(14)]],  // [dt, dx, 0, 0]
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float az_s[64u * 32u];
    threadgroup float rp_s[64u * 32u];
    threadgroup float rm_s[64u * 32u];
#define _Q_AZ(k) (az_s[(k) * 32u + lid])
#define _Q_RP(k) (rp_s[(k) * 32u + lid])
#define _Q_RM(k) (rm_s[(k) * 32u + lid])
    AOBA_CRM_2D_FCT_QUAD_IMPL(32u, _Q_AZ, _Q_RP, _Q_RM)
#undef _Q_AZ
#undef _Q_RP
#undef _Q_RM
}

#define AOBA_CRM_2D_FCT_SIMD11_IMPL(WARP_GLOBAL, LANE_ID, AZ_AT, RP_AT, RM_AT) \
    uint nz = uint(u_p0.x); \
    uint n_col = uint(u_p0.y); \
    uint nx = uint(u_p0.z); \
    uint dz_cols = uint(u_p0.w >> 16u); \
    uint n_tr = uint(u_p0.w & 0xFFFFu); \
    uint c_tg = 32u / nx; \
    uint n_tg = (n_col + c_tg - 1u) / c_tg; \
    uint warp_g = (WARP_GLOBAL); \
    if (warp_g >= n_tr * n_tg) return; \
    uint tg_loc = warp_g / n_tr; \
    uint b = warp_g - tg_loc * n_tr; \
    uint g_loc = tg_loc * 32u + (LANE_ID); \
    uint col = g_loc / nx; \
    uint ix = g_loc - col * nx; \
    bool active = (col < n_col); \
    uint col_s = active ? col : 0u; \
    uint M = n_col * nx; \
    uint tid = col_s * nx + ix; \
    uint col_dz = (dz_cols > 1u) ? col_s : 0u; \
    device const float* q_in = q0_in; \
    device float* q_out = q0_out; \
    if (b == 1u) { q_in = q1_in; q_out = q1_out; } \
    else if (b == 2u) { q_in = q2_in; q_out = q2_out; } \
    else if (b == 3u) { q_in = q3_in; q_out = q3_out; } \
    else if (b == 4u) { q_in = q4_in; q_out = q4_out; } \
    else if (b == 5u) { q_in = q5_in; q_out = q5_out; } \
    else if (b == 6u) { q_in = q6_in; q_out = q6_out; } \
    else if (b == 7u) { q_in = q7_in; q_out = q7_out; } \
    else if (b == 8u) { q_in = q8_in; q_out = q8_out; } \
    else if (b == 9u) { q_in = q9_in; q_out = q9_out; } \
    else if (b == 10u) { q_in = q10_in; q_out = q10_out; } \
    uint mask = nx - 1u; \
    uint lane_base = simd_lane & (~mask); \
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask)); \
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask)); \
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask)); \
    float dt = f_p.x; \
    float inv_dx = 1.0f / f_p.y; \
    float eps = 1.0e-20f; \
    AZ_AT(0u) = 0.0f; \
    float q_km1 = 0.0f; \
    float q_k = q_in[tid]; \
    float q_kp1 = (nz > 1u) ? q_in[M + tid] : q_k; \
    float q_kp2 = (nz > 2u) ? q_in[2u * M + tid] : q_kp1; \
    float c_prev = 0.0f; \
    float d_prev = 0.0f; \
    float fz_dn = 0.0f; \
    for (uint k = 0u; k < nz; ++k) { \
        uint idx = k * M + tid; \
        float q_xp1 = simd_shuffle(q_k, l_xp1); \
        float fx_self = fx[idx]; \
        float fl_x_self = max(fx_self, 0.0f) * q_k + min(fx_self, 0.0f) * q_xp1; \
        float fl_x_xm1 = simd_shuffle(fl_x_self, l_xm1); \
        float fz_up = 0.0f; \
        if (k + 1u < nz) { \
            uint m = k + 1u; \
            fz_up = fz[m * M + tid]; \
            if (nz >= 4u && m >= 2u && m <= nz - 2u) { \
                AZ_AT(m) = fz_up * ((-q_km1 + 7.0f * q_k + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f)); \
            } else { \
                AZ_AT(m) = fz_up * (0.5f * (q_k + q_kp1)); \
            } \
        } \
        float dz_k = dz_c[k * dz_cols + col_dz]; \
        float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx; \
        float rhs_k = max(rho_old[idx] * dz_k * q_k - dt * dz_k * div_fl_h, 0.0f); \
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f; \
        float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f; \
        float b_k = max(rho_new[idx], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f)); \
        fz_dn = fz_up; \
        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev); \
        float inv_den = 1.0f / max(den, 1.0e-20f); \
        c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f; \
        d_prev = (k == 0u) ? (rhs_k * inv_den) : ((rhs_k - a_k * d_prev) * inv_den); \
        RP_AT(k) = c_prev; \
        RM_AT(k) = d_prev; \
        q_km1 = q_k; \
        q_k = q_kp1; \
        q_kp1 = q_kp2; \
        q_kp2 = (k + 3u < nz) ? q_in[(k + 3u) * M + tid] : q_kp1; \
    } \
    float q_next = 0.0f; \
    for (int ki = int(nz) - 1; ki >= 0; --ki) { \
        uint k = uint(ki); \
        uint idx = k * M + tid; \
        float q_above = q_next; \
        float sol = (ki == int(nz) - 1) ? RM_AT(k) : (RM_AT(k) - RP_AT(k) * q_next); \
        q_next = max(sol, 0.0f); \
        if (active) { \
            q_out[idx] = q_next; \
        } \
        if (k + 1u < nz) { \
            uint m = k + 1u; \
            float fz_m = fz[m * M + tid]; \
            AZ_AT(m) -= (max(fz_m, 0.0f) * q_next + min(fz_m, 0.0f) * q_above); \
        } \
        float q_orig = q_in[idx]; \
        RP_AT(k) = max(q_orig, q_next); \
        RM_AT(k) = min(q_orig, q_next); \
    } \
    /* Fused Pass 3 + 4 (1-layer lagged pipelined overshoot limiting & antidiffusive update) */ \
    float qhi_prev = RP_AT(0u); \
    float qlo_prev = RM_AT(0u); \
    float rp_prev = 1.0f; \
    float rm_prev = 1.0f; \
    float ax0_prev = 0.0f; \
    float q_td_prev = 0.0f; \
    float rho_safe_prev = 1.0f; \
    float inv_dz_prev = 1.0f; \
    float az_lim_dn = 0.0f; \
    for (uint k = 0u; k < nz; ++k) { \
        uint idx = k * M + tid; \
        float qhi_cur = RP_AT(k); \
        float qlo_cur = RM_AT(k); \
        float qhi_next = (k + 1u < nz) ? RP_AT(k + 1u) : qhi_cur; \
        float qlo_next = (k + 1u < nz) ? RM_AT(k + 1u) : qlo_cur; \
        float qhi_xm1 = simd_shuffle(qhi_cur, l_xm1); \
        float qhi_xp1 = simd_shuffle(qhi_cur, l_xp1); \
        float qlo_xm1 = simd_shuffle(qlo_cur, l_xm1); \
        float qlo_xp1 = simd_shuffle(qlo_cur, l_xp1); \
        float q_max = max(qhi_cur, max(max(qhi_prev, qhi_next), max(qhi_xm1, qhi_xp1))); \
        float q_min = min(qlo_cur, min(min(qlo_prev, qlo_next), min(qlo_xm1, qlo_xp1))); \
        float qo = q_in[idx]; \
        float qo_xm1 = simd_shuffle(qo, l_xm1); \
        float qo_xp1 = simd_shuffle(qo, l_xp1); \
        float qo_xp2 = simd_shuffle(qo, l_xp2); \
        float fxs = fx[idx]; \
        float ax0_cur = fxs * ((-qo_xm1 + 7.0f * qo + 7.0f * qo_xp1 - qo_xp2) * (1.0f / 12.0f)) - (max(fxs, 0.0f) * qo + min(fxs, 0.0f) * qo_xp1); \
        float ax_m = simd_shuffle(ax0_cur, l_xm1); \
        float az_dn = AZ_AT(k); \
        float az_up = (k + 1u < nz) ? AZ_AT(k + 1u) : 0.0f; \
        float inv_dz_cur = 1.0f / dz_c[k * dz_cols + col_dz]; \
        float p_plus  = dt * ((max(ax_m, 0.0f) - min(ax0_cur, 0.0f)) * inv_dx + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz_cur); \
        float p_minus = dt * ((max(ax0_cur, 0.0f) - min(ax_m, 0.0f)) * inv_dx + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz_cur); \
        float rho_safe_cur = max(rho_new[idx], 1.0e-8f); \
        float q_td_cur = active ? q_out[idx] : 0.0f; \
        float q_plus  = rho_safe_cur * max(q_max - q_td_cur, 0.0f); \
        float q_minus = rho_safe_cur * max(q_td_cur - q_min, 0.0f); \
        float rp_cur = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f; \
        float rm_cur = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f; \
        if (k >= 1u) { \
            float rp_x1 = simd_shuffle(rp_prev, l_xp1); \
            float rm_x1 = simd_shuffle(rm_prev, l_xp1); \
            float cx = (ax0_prev >= 0.0f) ? min(rm_prev, rp_x1) : min(rp_prev, rm_x1); \
            float ax_lim = cx * ax0_prev; \
            float ax_lim_m = simd_shuffle(ax_lim, l_xm1); \
            float cz = (az_dn >= 0.0f) ? min(rm_prev, rp_cur) : min(rp_prev, rm_cur); \
            float az_lim_up = cz * az_dn; \
            float div_anti = (ax_lim - ax_lim_m) * inv_dx + (az_lim_up - az_lim_dn) * inv_dz_prev; \
            if (active) { \
                q_out[(k - 1u) * M + tid] = max(q_td_prev - (dt / rho_safe_prev) * div_anti, 0.0f); \
            } \
            az_lim_dn = az_lim_up; \
        } \
        rp_prev = rp_cur; \
        rm_prev = rm_cur; \
        ax0_prev = ax0_cur; \
        q_td_prev = q_td_cur; \
        rho_safe_prev = rho_safe_cur; \
        inv_dz_prev = inv_dz_cur; \
        qhi_prev = qhi_cur; \
        qlo_prev = qlo_cur; \
    } \
    if (nz > 0u) { \
        float rp_x1 = simd_shuffle(rp_prev, l_xp1); \
        float rm_x1 = simd_shuffle(rm_prev, l_xp1); \
        float cx = (ax0_prev >= 0.0f) ? min(rm_prev, rp_x1) : min(rp_prev, rm_x1); \
        float ax_lim = cx * ax0_prev; \
        float ax_lim_m = simd_shuffle(ax_lim, l_xm1); \
        float div_anti = (ax_lim - ax_lim_m) * inv_dx - az_lim_dn * inv_dz_prev; \
        if (active) { \
            q_out[(nz - 1u) * M + tid] = max(q_td_prev - (dt / rho_safe_prev) * div_anti, 0.0f); \
        } \
    }

kernel void crm_2d_fct_simd_11_48(
    device const float* q0_in [[buffer(0)]], device const float* q1_in [[buffer(1)]],
    device const float* q2_in [[buffer(2)]], device const float* q3_in [[buffer(3)]],
    device const float* q4_in [[buffer(4)]], device const float* q5_in [[buffer(5)]],
    device const float* q6_in [[buffer(6)]], device const float* q7_in [[buffer(7)]],
    device const float* q8_in [[buffer(8)]], device const float* q9_in [[buffer(9)]],
    device const float* q10_in [[buffer(10)]],
    device const float* rho_old [[buffer(11)]], device const float* rho_new [[buffer(12)]],
    device const float* fx [[buffer(13)]], device const float* fz [[buffer(14)]],
    device const float* dz_c [[buffer(15)]],
    device float* q0_out [[buffer(16)]], device float* q1_out [[buffer(17)]],
    device float* q2_out [[buffer(18)]], device float* q3_out [[buffer(19)]],
    device float* q4_out [[buffer(20)]], device float* q5_out [[buffer(21)]],
    device float* q6_out [[buffer(22)]], device float* q7_out [[buffer(23)]],
    device float* q8_out [[buffer(24)]], device float* q9_out [[buffer(25)]],
    device float* q10_out [[buffer(26)]],
    constant ulong4& u_p0 [[buffer(27)]], constant float4& f_p [[buffer(28)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float az[48];
    float r_p[48];
    float r_m[48];
#define _S11_AZ(k) (az[(k)])
#define _S11_RP(k) (r_p[(k)])
#define _S11_RM(k) (r_m[(k)])
    AOBA_CRM_2D_FCT_SIMD11_IMPL(uint(gid >> 5u), simd_lane, _S11_AZ, _S11_RP, _S11_RM)
#undef _S11_AZ
#undef _S11_RP
#undef _S11_RM
}

kernel void crm_2d_fct_simd_11(
    device const float* q0_in [[buffer(0)]], device const float* q1_in [[buffer(1)]],
    device const float* q2_in [[buffer(2)]], device const float* q3_in [[buffer(3)]],
    device const float* q4_in [[buffer(4)]], device const float* q5_in [[buffer(5)]],
    device const float* q6_in [[buffer(6)]], device const float* q7_in [[buffer(7)]],
    device const float* q8_in [[buffer(8)]], device const float* q9_in [[buffer(9)]],
    device const float* q10_in [[buffer(10)]],
    device const float* rho_old [[buffer(11)]], device const float* rho_new [[buffer(12)]],
    device const float* fx [[buffer(13)]], device const float* fz [[buffer(14)]],
    device const float* dz_c [[buffer(15)]],
    device float* q0_out [[buffer(16)]], device float* q1_out [[buffer(17)]],
    device float* q2_out [[buffer(18)]], device float* q3_out [[buffer(19)]],
    device float* q4_out [[buffer(20)]], device float* q5_out [[buffer(21)]],
    device float* q6_out [[buffer(22)]], device float* q7_out [[buffer(23)]],
    device float* q8_out [[buffer(24)]], device float* q9_out [[buffer(25)]],
    device float* q10_out [[buffer(26)]],
    constant ulong4& u_p0 [[buffer(27)]], constant float4& f_p [[buffer(28)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    float az[64];
    float r_p[64];
    float r_m[64];
#define _S11_AZ(k) (az[(k)])
#define _S11_RP(k) (r_p[(k)])
#define _S11_RM(k) (r_m[(k)])
    AOBA_CRM_2D_FCT_SIMD11_IMPL(uint(gid >> 5u), simd_lane, _S11_AZ, _S11_RP, _S11_RM)
#undef _S11_AZ
#undef _S11_RP
#undef _S11_RM
}

kernel void crm_2d_fct_simd_11_48_smem(
    device const float* q0_in [[buffer(0)]], device const float* q1_in [[buffer(1)]],
    device const float* q2_in [[buffer(2)]], device const float* q3_in [[buffer(3)]],
    device const float* q4_in [[buffer(4)]], device const float* q5_in [[buffer(5)]],
    device const float* q6_in [[buffer(6)]], device const float* q7_in [[buffer(7)]],
    device const float* q8_in [[buffer(8)]], device const float* q9_in [[buffer(9)]],
    device const float* q10_in [[buffer(10)]],
    device const float* rho_old [[buffer(11)]], device const float* rho_new [[buffer(12)]],
    device const float* fx [[buffer(13)]], device const float* fz [[buffer(14)]],
    device const float* dz_c [[buffer(15)]],
    device float* q0_out [[buffer(16)]], device float* q1_out [[buffer(17)]],
    device float* q2_out [[buffer(18)]], device float* q3_out [[buffer(19)]],
    device float* q4_out [[buffer(20)]], device float* q5_out [[buffer(21)]],
    device float* q6_out [[buffer(22)]], device float* q7_out [[buffer(23)]],
    device float* q8_out [[buffer(24)]], device float* q9_out [[buffer(25)]],
    device float* q10_out [[buffer(26)]],
    constant ulong4& u_p0 [[buffer(27)]], constant float4& f_p [[buffer(28)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup float az_s[48u * 32u];
    threadgroup float rp_s[48u * 32u];
    threadgroup float rm_s[48u * 32u];
#define _S11_AZ(k) (az_s[(k) * 32u + lid])
#define _S11_RP(k) (rp_s[(k) * 32u + lid])
#define _S11_RM(k) (rm_s[(k) * 32u + lid])
    AOBA_CRM_2D_FCT_SIMD11_IMPL(tg_id, lid, _S11_AZ, _S11_RP, _S11_RM)
#undef _S11_AZ
#undef _S11_RP
#undef _S11_RM
}

kernel void crm_2d_fct_simd_11_48_shared(
    device const float* q0_in [[buffer(0)]], device const float* q1_in [[buffer(1)]],
    device const float* q2_in [[buffer(2)]], device const float* q3_in [[buffer(3)]],
    device const float* q4_in [[buffer(4)]], device const float* q5_in [[buffer(5)]],
    device const float* q6_in [[buffer(6)]], device const float* q7_in [[buffer(7)]],
    device const float* q8_in [[buffer(8)]], device const float* q9_in [[buffer(9)]],
    device const float* q10_in [[buffer(10)]],
    device const float* rho_old [[buffer(11)]], device const float* rho_new [[buffer(12)]],
    device const float* fx [[buffer(13)]], device const float* fz [[buffer(14)]],
    device const float* dz_c [[buffer(15)]],
    device float* q0_out [[buffer(16)]], device float* q1_out [[buffer(17)]],
    device float* q2_out [[buffer(18)]], device float* q3_out [[buffer(19)]],
    device float* q4_out [[buffer(20)]], device float* q5_out [[buffer(21)]],
    device float* q6_out [[buffer(22)]], device float* q7_out [[buffer(23)]],
    device float* q8_out [[buffer(24)]], device float* q9_out [[buffer(25)]],
    device float* q10_out [[buffer(26)]],
    constant ulong4& u_p0 [[buffer(27)]], constant float4& f_p [[buffer(28)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup float fx_s[48u * 32u];
    threadgroup float fz_s[48u * 32u];
    threadgroup float rho_safe_s[48u * 32u];
    threadgroup float c_star_s[48u * 32u];
    threadgroup float inv_den_s[48u * 32u];
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint nx = uint(u_p0.z);
    uint dz_cols = uint(u_p0.w >> 16u);
    uint n_tr = uint(u_p0.w & 0xFFFFu);
    uint warp_id = lid >> 5u;
    uint lane = simd_lane;
    uint g_loc = tg_id * 32u + lane;
    uint col = g_loc / nx;
    uint ix = g_loc - col * nx;
    bool active = (col < n_col);
    uint col_s = active ? col : 0u;
    uint M = n_col * nx;
    uint tid = col_s * nx + ix;
    uint col_dz = (dz_cols > 1u) ? col_s : 0u;
    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    for (uint k = warp_id; k < nz; k += 11u) {
        uint sm_idx = k * 32u + lane;
        uint idx = k * M + tid;
        fx_s[sm_idx] = fx[idx];
        fz_s[sm_idx] = (k > 0u) ? fz[idx] : 0.0f;
        rho_safe_s[sm_idx] = max(rho_new[idx], 1.0e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp_id == 0u) {
        float c_prev = 0.0f;
        float fz_dn = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint sm_idx = k * 32u + lane;
            float fz_up = (k + 1u < nz) ? fz_s[(k + 1u) * 32u + lane] : 0.0f;
            float dz_k = dz_c[k * dz_cols + col_dz];
            float rho_s = rho_safe_s[sm_idx];
            float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
            float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f;
            float b_k = rho_s * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));
            fz_dn = fz_up;
            float den = (k == 0u) ? b_k : (b_k - a_k * c_prev);
            float inv_den = 1.0f / max(den, 1.0e-20f);
            c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f;
            c_star_s[sm_idx] = c_prev;
            inv_den_s[sm_idx] = inv_den;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp_id >= n_tr) return;
    uint b = warp_id;
    device const float* q_in = q0_in;
    device float* q_out = q0_out;
    if (b == 1u) { q_in = q1_in; q_out = q1_out; }
    else if (b == 2u) { q_in = q2_in; q_out = q2_out; }
    else if (b == 3u) { q_in = q3_in; q_out = q3_out; }
    else if (b == 4u) { q_in = q4_in; q_out = q4_out; }
    else if (b == 5u) { q_in = q5_in; q_out = q5_out; }
    else if (b == 6u) { q_in = q6_in; q_out = q6_out; }
    else if (b == 7u) { q_in = q7_in; q_out = q7_out; }
    else if (b == 8u) { q_in = q8_in; q_out = q8_out; }
    else if (b == 9u) { q_in = q9_in; q_out = q9_out; }
    else if (b == 10u) { q_in = q10_in; q_out = q10_out; }
    float az[48];
    float r_p[48];
    float r_m[48];
    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));
    ushort l_xp2 = ushort(lane_base + ((ix + 2u) & mask));
    float eps = 1.0e-20f;
    az[0u] = 0.0f;
    float q_km1 = 0.0f;
    float q_k = q_in[tid];
    float q_kp1 = (nz > 1u) ? q_in[M + tid] : q_k;
    float q_kp2 = (nz > 2u) ? q_in[2u * M + tid] : q_kp1;
    float d_prev = 0.0f;
    float fz_dn = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        uint sm_k = k * 32u + lane;
        float q_xp1 = simd_shuffle(q_k, l_xp1);
        float fx_self = fx_s[sm_k];
        float fl_x_self = max(fx_self, 0.0f) * q_k + min(fx_self, 0.0f) * q_xp1;
        float fl_x_xm1 = simd_shuffle(fl_x_self, l_xm1);
        float fz_up = 0.0f;
        if (k + 1u < nz) {
            uint m = k + 1u;
            fz_up = fz_s[m * 32u + lane];
            if (nz >= 4u && m >= 2u && m <= nz - 2u) {
                az[m] = fz_up * ((-q_km1 + 7.0f * q_k + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f));
            } else {
                az[m] = fz_up * (0.5f * (q_k + q_kp1));
            }
        }
        float dz_k = dz_c[k * dz_cols + col_dz];
        float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx;
        float rhs_k = max(rho_old[idx] * dz_k * q_k - dt * dz_k * div_fl_h, 0.0f);
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
        fz_dn = fz_up;
        float inv_den = inv_den_s[sm_k];
        d_prev = (k == 0u) ? (rhs_k * inv_den) : ((rhs_k - a_k * d_prev) * inv_den);
        r_m[k] = d_prev;
        q_km1 = q_k;
        q_k = q_kp1;
        q_kp1 = q_kp2;
        q_kp2 = (k + 3u < nz) ? q_in[(k + 3u) * M + tid] : q_kp1;
    }
    float q_next = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        uint idx = k * M + tid;
        uint sm_k = k * 32u + lane;
        float q_above = q_next;
        float sol = (ki == int(nz) - 1) ? r_m[k] : (r_m[k] - c_star_s[sm_k] * q_next);
        q_next = max(sol, 0.0f);
        if (active) {
            q_out[idx] = q_next;
        }
        if (k + 1u < nz) {
            uint m = k + 1u;
            float fz_m = fz_s[m * 32u + lane];
            az[m] -= (max(fz_m, 0.0f) * q_next + min(fz_m, 0.0f) * q_above);
        }
        float q_orig = q_in[idx];
        r_p[k] = max(q_orig, q_next);
        r_m[k] = min(q_orig, q_next);
    }
    float qhi_prev = r_p[0u];
    float qlo_prev = r_m[0u];
    float rp_prev = 1.0f;
    float rm_prev = 1.0f;
    float ax0_prev = 0.0f;
    float q_td_prev = 0.0f;
    float rho_safe_prev = 1.0f;
    float inv_dz_prev = 1.0f;
    float az_lim_dn = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        uint sm_k = k * 32u + lane;
        float qhi_cur = r_p[k];
        float qlo_cur = r_m[k];
        float qhi_next = (k + 1u < nz) ? r_p[k + 1u] : qhi_cur;
        float qlo_next = (k + 1u < nz) ? r_m[k + 1u] : qlo_cur;
        float qhi_xm1 = simd_shuffle(qhi_cur, l_xm1);
        float qhi_xp1 = simd_shuffle(qhi_cur, l_xp1);
        float qlo_xm1 = simd_shuffle(qlo_cur, l_xm1);
        float qlo_xp1 = simd_shuffle(qlo_cur, l_xp1);
        float q_max = max(qhi_cur, max(max(qhi_prev, qhi_next), max(qhi_xm1, qhi_xp1)));
        float q_min = min(qlo_cur, min(min(qlo_prev, qlo_next), min(qlo_xm1, qlo_xp1)));
        float qo = q_in[idx];
        float qo_xm1 = simd_shuffle(qo, l_xm1);
        float qo_xp1 = simd_shuffle(qo, l_xp1);
        float qo_xp2 = simd_shuffle(qo, l_xp2);
        float fxs = fx_s[sm_k];
        float ax0_cur = fxs * ((-qo_xm1 + 7.0f * qo + 7.0f * qo_xp1 - qo_xp2) * (1.0f / 12.0f)) - (max(fxs, 0.0f) * qo + min(fxs, 0.0f) * qo_xp1);
        float ax_m = simd_shuffle(ax0_cur, l_xm1);
        float az_dn = az[k];
        float az_up = (k + 1u < nz) ? az[k + 1u] : 0.0f;
        float inv_dz_cur = 1.0f / dz_c[k * dz_cols + col_dz];
        float p_plus  = dt * ((max(ax_m, 0.0f) - min(ax0_cur, 0.0f)) * inv_dx + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz_cur);
        float p_minus = dt * ((max(ax0_cur, 0.0f) - min(ax_m, 0.0f)) * inv_dx + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz_cur);
        float rho_safe_cur = rho_safe_s[sm_k];
        float q_td_cur = active ? q_out[idx] : 0.0f;
        float q_plus  = rho_safe_cur * max(q_max - q_td_cur, 0.0f);
        float q_minus = rho_safe_cur * max(q_td_cur - q_min, 0.0f);
        float rp_cur = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f;
        float rm_cur = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;
        if (k >= 1u) {
            float rp_x1 = simd_shuffle(rp_prev, l_xp1);
            float rm_x1 = simd_shuffle(rm_prev, l_xp1);
            float cx = (ax0_prev >= 0.0f) ? min(rm_prev, rp_x1) : min(rp_prev, rm_x1);
            float ax_lim = cx * ax0_prev;
            float ax_lim_m = simd_shuffle(ax_lim, l_xm1);
            float cz = (az_dn >= 0.0f) ? min(rm_prev, rp_cur) : min(rp_prev, rm_cur);
            float az_lim_up = cz * az_dn;
            float div_anti = (ax_lim - ax_lim_m) * inv_dx + (az_lim_up - az_lim_dn) * inv_dz_prev;
            if (active) {
                q_out[(k - 1u) * M + tid] = max(q_td_prev - (dt / rho_safe_prev) * div_anti, 0.0f);
            }
            az_lim_dn = az_lim_up;
        }
        rp_prev = rp_cur;
        rm_prev = rm_cur;
        ax0_prev = ax0_cur;
        q_td_prev = q_td_cur;
        rho_safe_prev = rho_safe_cur;
        inv_dz_prev = inv_dz_cur;
        qhi_prev = qhi_cur;
        qlo_prev = qlo_cur;
    }
    if (nz > 0u) {
        float rp_x1 = simd_shuffle(rp_prev, l_xp1);
        float rm_x1 = simd_shuffle(rm_prev, l_xp1);
        float cx = (ax0_prev >= 0.0f) ? min(rm_prev, rp_x1) : min(rp_prev, rm_x1);
        float ax_lim = cx * ax0_prev;
        float ax_lim_m = simd_shuffle(ax_lim, l_xm1);
        float div_anti = (ax_lim - ax_lim_m) * inv_dx - az_lim_dn * inv_dz_prev;
        if (active) {
            q_out[(nz - 1u) * M + tid] = max(q_td_prev - (dt / rho_safe_prev) * div_anti, 0.0f);
        }
    }
}

kernel void crm_2d_fct_simd_11_smem(
    device const float* q0_in [[buffer(0)]], device const float* q1_in [[buffer(1)]],
    device const float* q2_in [[buffer(2)]], device const float* q3_in [[buffer(3)]],
    device const float* q4_in [[buffer(4)]], device const float* q5_in [[buffer(5)]],
    device const float* q6_in [[buffer(6)]], device const float* q7_in [[buffer(7)]],
    device const float* q8_in [[buffer(8)]], device const float* q9_in [[buffer(9)]],
    device const float* q10_in [[buffer(10)]],
    device const float* rho_old [[buffer(11)]], device const float* rho_new [[buffer(12)]],
    device const float* fx [[buffer(13)]], device const float* fz [[buffer(14)]],
    device const float* dz_c [[buffer(15)]],
    device float* q0_out [[buffer(16)]], device float* q1_out [[buffer(17)]],
    device float* q2_out [[buffer(18)]], device float* q3_out [[buffer(19)]],
    device float* q4_out [[buffer(20)]], device float* q5_out [[buffer(21)]],
    device float* q6_out [[buffer(22)]], device float* q7_out [[buffer(23)]],
    device float* q8_out [[buffer(24)]], device float* q9_out [[buffer(25)]],
    device float* q10_out [[buffer(26)]],
    constant ulong4& u_p0 [[buffer(27)]], constant float4& f_p [[buffer(28)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup float az_s[64u * 32u];
    threadgroup float rp_s[64u * 32u];
    threadgroup float rm_s[64u * 32u];
#define _S11_AZ(k) (az_s[(k) * 32u + lid])
#define _S11_RP(k) (rp_s[(k) * 32u + lid])
#define _S11_RM(k) (rm_s[(k) * 32u + lid])
    AOBA_CRM_2D_FCT_SIMD11_IMPL(tg_id, lid, _S11_AZ, _S11_RP, _S11_RM)
#undef _S11_AZ
#undef _S11_RP
#undef _S11_RM
}

// =========================================================================
// 11. SCVT Mesh Operators (Divergence, Vorticity, Vector/Scalar Laplacian, TRiSK)
// =========================================================================

kernel void scvt_div_cell(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w      [[buffer(1)]],   // [N_cells, 6] pre-scaled s*dv_edge/A_c
    device const float* flux_e     [[buffer(2)]],   // [nz, N_edges]
    device float* div_out          [[buffer(3)]],   // [nz, N_cells]
    device const uint* u_params    [[buffer(4)]],   // [nz, N_cells, N_edges]
    uint gid [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_cells = u_params[1];
    uint n_edges = u_params[2];
    if (gid >= nz * n_cells) return;
    uint k = gid / n_cells;
    uint c = gid - k * n_cells;
    uint c6 = c * 6u;
    uint eb = k * n_edges;
    div_out[gid] = div_w[c6]      * flux_e[eb + uint(eoc[c6])]
                 + div_w[c6 + 1u] * flux_e[eb + uint(eoc[c6 + 1u])]
                 + div_w[c6 + 2u] * flux_e[eb + uint(eoc[c6 + 2u])]
                 + div_w[c6 + 3u] * flux_e[eb + uint(eoc[c6 + 3u])]
                 + div_w[c6 + 4u] * flux_e[eb + uint(eoc[c6 + 4u])]
                 + div_w[c6 + 5u] * flux_e[eb + uint(eoc[c6 + 5u])];
}

kernel void scvt_vorticity_vert(
    device const int* eov          [[buffer(0)]],   // [N_verts, 3]
    device const float* vort_w     [[buffer(1)]],   // [N_verts, 3] pre-scaled s*dc_edge/A_v
    device const float* u_e        [[buffer(2)]],   // [nz, N_edges]
    device float* zeta_out         [[buffer(3)]],   // [nz, N_verts]
    device const uint* u_params    [[buffer(4)]],   // [nz, N_verts, N_edges]
    uint gid [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_verts = u_params[1];
    uint n_edges = u_params[2];
    if (gid >= nz * n_verts) return;
    uint k = gid / n_verts;
    uint v = gid - k * n_verts;
    uint v3 = v * 3u;
    uint eb = k * n_edges;
    zeta_out[gid] = vort_w[v3]      * u_e[eb + uint(eov[v3])]
                  + vort_w[v3 + 1u] * u_e[eb + uint(eov[v3 + 1u])]
                  + vort_w[v3 + 2u] * u_e[eb + uint(eov[v3 + 2u])];
}

kernel void scvt_vec_lap_edge(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const int* v0_arr       [[buffer(2)]],   // [N_edges]
    device const int* v1_arr       [[buffer(3)]],   // [N_edges]
    device const float* inv_dc     [[buffer(4)]],   // [N_edges]
    device const float* inv_dv     [[buffer(5)]],   // [N_edges] (1 / max(dv_edge, 100))
    device const float* div_c      [[buffer(6)]],   // [nz, N_cells]
    device const float* zeta_v     [[buffer(7)]],   // [nz, N_verts]
    device float* lap_out          [[buffer(8)]],   // [nz, N_edges]
    device float* grad_div_out     [[buffer(9)]],   // [nz, N_edges]
    device const uint* u_params    [[buffer(10)]],  // [nz, N_cells, N_verts, N_edges]
    uint gid [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_cells = u_params[1];
    uint n_verts = u_params[2];
    uint n_edges = u_params[3];
    if (gid >= nz * n_edges) return;
    uint k = gid / n_edges;
    uint e = gid - k * n_edges;
    uint cbase = k * n_cells;
    uint vbase = k * n_verts;
    float gd = (div_c[cbase + uint(c1_arr[e])] - div_c[cbase + uint(c0_arr[e])]) * inv_dc[e];
    float rc = -(zeta_v[vbase + uint(v1_arr[e])] - zeta_v[vbase + uint(v0_arr[e])]) * inv_dv[e];
    grad_div_out[gid] = gd;
    lap_out[gid] = gd + rc;
}

kernel void scvt_scalar_grad_edge(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const float* inv_dc     [[buffer(2)]],   // [N_edges]
    device const float* phi_c      [[buffer(3)]],   // [nz, N_cells]
    device float* grad_out         [[buffer(4)]],   // [nz, N_edges]
    device const uint* u_params    [[buffer(5)]],   // [nz, N_cells, N_edges]
    uint gid [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_cells = u_params[1];
    uint n_edges = u_params[2];
    if (gid >= nz * n_edges) return;
    uint k = gid / n_edges;
    uint e = gid - k * n_edges;
    uint cbase = k * n_cells;
    grad_out[gid] = (phi_c[cbase + uint(c1_arr[e])] - phi_c[cbase + uint(c0_arr[e])]) * inv_dc[e];
}

kernel void scvt_biharmonic_visc_edge(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const float* inv_dc     [[buffer(2)]],   // [N_edges]
    device const float* grad_div   [[buffer(3)]],   // [nz, N_edges]
    device const float* lap4_u_nd  [[buffer(4)]],   // [nz, N_edges]
    device const float* lap2_div   [[buffer(5)]],   // [nz, N_cells] (dx2 * del^2 div_u)
    device const float* m0         [[buffer(6)]],   // [nz, N_cells]
    device const float* lap2_th    [[buffer(7)]],   // [nz, N_cells] (dx2 * del^2 theta_m)
    device float* visc_u_out       [[buffer(8)]],   // [nz, N_edges]
    device float* flx_th4_out      [[buffer(9)]],   // [nz, N_edges]
    device const uint* u_params    [[buffer(10)]],  // [nz, N_cells, N_edges]
    constant float4& f_p           [[buffer(11)]],  // [c_div*dx2, c4_u, c4_div*dx2, c4_s*dx2]
    uint gid [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_cells = u_params[1];
    uint n_edges = u_params[2];
    if (gid >= nz * n_edges) return;
    uint k = gid / n_edges;
    uint e = gid - k * n_edges;
    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    uint cb = k * n_cells;
    float idc = inv_dc[e];
    float g_l2div = (lap2_div[cb + c1] - lap2_div[cb + c0]) * idc;
    visc_u_out[gid] = f_p.x * grad_div[gid] - f_p.y * lap4_u_nd[gid] - f_p.z * g_l2div;
    float m0_e = 0.5f * (m0[cb + c0] + m0[cb + c1]);
    float g_l2th = (lap2_th[cb + c1] - lap2_th[cb + c0]) * idc;
    flx_th4_out[gid] = f_p.w * m0_e * g_l2th;
}

kernel void scvt_eta_edge(
    device const int* v0_arr       [[buffer(0)]],   // [N_edges]
    device const int* v1_arr       [[buffer(1)]],   // [N_edges]
    device const float* zeta_v     [[buffer(2)]],   // [nz, N_verts]
    device const float* f_vert     [[buffer(3)]],   // [N_verts]
    device const float* u_e        [[buffer(4)]],   // [nz, N_edges]
    device float2* eta_u           [[buffer(5)]],   // [nz, N_edges]: float2(eta_e, u_e)
    device const uint* u_params    [[buffer(6)]],   // [nz, N_verts, N_edges]
    uint gid [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_verts = u_params[1];
    uint n_edges = u_params[2];
    if (gid >= nz * n_edges) return;
    uint k = gid / n_edges;
    uint e = gid - k * n_edges;
    uint v0e = uint(v0_arr[e]);
    uint v1e = uint(v1_arr[e]);
    uint vbase = k * n_verts;
    float eta = 0.5f * (zeta_v[vbase + v0e] + zeta_v[vbase + v1e] + f_vert[v0e] + f_vert[v1e]);
    eta_u[gid] = float2(eta, u_e[gid]);
}

kernel void scvt_trisk_rot_edge(
    device const int* ep_arr       [[buffer(0)]],   // [N_edges, 10]
    device const float* w_trisk    [[buffer(1)]],   // [N_edges, 10]
    device const float2* eta_u     [[buffer(2)]],   // [nz, N_edges]: float2(eta_e, u_e)
    device float* rot_out          [[buffer(3)]],   // [nz, N_edges]
    device const uint* u_params    [[buffer(4)]],   // [nz, N_verts, N_edges]
    uint e [[thread_position_in_grid]])
{
    uint nz = u_params[0];
    uint n_edges = u_params[2];
    if (e >= n_edges) return;

    uint e10 = e * 10u;
    uint ep[10];
    float wt[10];
    for (uint j = 0u; j < 10u; ++j) {
        ep[j] = uint(ep_arr[e10 + j]);
        wt[j] = 0.5f * w_trisk[e10 + j];
    }
    for (uint k = 0u; k < nz; ++k) {
        uint ebase = k * n_edges;
        float eta_self = eta_u[ebase + e].x;
        float acc = 0.0f;
        for (uint j = 0u; j < 10u; ++j) {
            float2 eu = eta_u[ebase + ep[j]];
            acc = fma(wt[j], (eta_self + eu.x) * eu.y, acc);
        }
        rot_out[ebase + e] = acc;
    }
}

kernel void scvt_storm_smag_edge(
    device const int* c0_arr       [[buffer(0)]],   // [N_edges]
    device const int* c1_arr       [[buffer(1)]],   // [N_edges]
    device const float* dc_arr     [[buffer(2)]],   // [N_edges]
    device const float* inv_dc     [[buffer(3)]],   // [N_edges]
    device const float* div_c      [[buffer(4)]],   // [nz, N_cells]
    device const float* rho_d      [[buffer(5)]],   // [nz, N_cells]
    device const float* dz_c       [[buffer(6)]],   // [nz, N_cells]
    device const float* q_n        [[buffer(7)]],   // [nz, N_cells]
    device const float* theta_m    [[buffer(8)]],   // [nz, N_cells]
    device const float* w_in       [[buffer(9)]],   // [nz+1, N_cells]
    device float* u_edge_io        [[buffer(10)]],  // [nz, N_edges] (in/out)
    device float* flx_qn_out       [[buffer(11)]],  // [nz, N_edges]
    device float* flx_th_out       [[buffer(12)]],  // [nz, N_edges]
    device float* flx_w_out        [[buffer(13)]],  // [nz-1, N_edges]
    constant ulong4& u_dim         [[buffer(14)]],  // [nz, N_cells, N_edges, 0]
    constant float4& f_p           [[buffer(15)]],  // [dt, cs_scalar, cs_div, k_cap]
    constant float4& f_p2          [[buffer(16)]],  // [cs_qn, cs_th, 0, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint c0e = uint(c0_arr[e]);
    uint c1e = uint(c1_arr[e]);
    float dc = dc_arr[e];
    float idc = inv_dc[e];
    float dt = f_p.x;
    float cs_sc2 = (f_p.y * dc) * (f_p.y * dc);
    float cs_dv2 = (f_p.z * dc) * (f_p.z * dc);
    float k_cap = f_p.w;
    float cs_qn2 = (f_p2.x * dc) * (f_p2.x * dc);
    float cs_th2 = (f_p2.y * dc) * (f_p2.y * dc);

    uint base_k = k * nc;
    uint i0 = base_k + c0e;
    uint i1 = base_k + c1e;
    float d0 = div_c[i0];
    float d1 = div_c[i1];
    float conv_k = max(max(-d0, -d1), 0.0f);
    float kh_sc_k = min(cs_sc2 * conv_k, k_cap);

    if (conv_k > 0.0f) {
        float kh_qn_k = min(cs_qn2 * conv_k, k_cap);
        float kh_th_k = min(cs_th2 * conv_k, k_cap);
        float kh_dv_k = min(cs_dv2 * conv_k, k_cap);
        float m_e = 0.5f * (rho_d[i0] * dz_c[i0] + rho_d[i1] * dz_c[i1]);
        flx_qn_out[gid] = -(dt * kh_qn_k) * m_e * idc * (q_n[i1] - q_n[i0]);
        flx_th_out[gid] = -(dt * kh_th_k) * m_e * idc * (theta_m[i1] - theta_m[i0]);
        u_edge_io[gid] = u_edge_io[gid] + (dt * kh_dv_k) * ((d1 - d0) * idc);
    } else {
        flx_qn_out[gid] = 0.0f;
        flx_th_out[gid] = 0.0f;
    }

    if (k + 1u < nz) {
        uint base_p = (k + 1u) * nc;
        float d0p = div_c[base_p + c0e];
        float d1p = div_c[base_p + c1e];
        float conv_p = max(max(-d0p, -d1p), 0.0f);
        if (conv_k > 0.0f || conv_p > 0.0f) {
            float kh_sc_p = min(cs_sc2 * conv_p, k_cap);
            float kh_w = 0.5f * (kh_sc_k + kh_sc_p);
            flx_w_out[gid] = -(dt * kh_w) * ((w_in[base_p + c1e] - w_in[base_p + c0e]) * idc);
        } else {
            flx_w_out[gid] = 0.0f;
        }
    }
}

kernel void scvt_storm_smag_cell(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w      [[buffer(1)]],   // [N_cells, 6]
    device const float* rho_d      [[buffer(2)]],   // [nz, N_cells]
    device const float* dz_c       [[buffer(3)]],   // [nz, N_cells]
    device const float* flx_qn     [[buffer(4)]],   // [nz, N_edges]
    device const float* flx_th     [[buffer(5)]],   // [nz, N_edges]
    device const float* flx_w      [[buffer(6)]],   // [nz-1, N_edges]
    device float* q_n_io           [[buffer(7)]],   // [nz, N_cells]
    device float* theta_m_io       [[buffer(8)]],   // [nz, N_cells]
    device float* w_io             [[buffer(9)]],   // [nz+1, N_cells]
    constant ulong4& u_dim         [[buffer(10)]],  // [nz, N_cells, N_edges, 0]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (c >= nc) return;

    uint c6 = c * 6u;
    uint e0 = uint(eoc[c6]);      float w0 = div_w[c6];
    uint e1 = uint(eoc[c6 + 1u]); float w1 = div_w[c6 + 1u];
    uint e2 = uint(eoc[c6 + 2u]); float w2 = div_w[c6 + 2u];
    uint e3 = uint(eoc[c6 + 3u]); float w3 = div_w[c6 + 3u];
    uint e4 = uint(eoc[c6 + 4u]); float w4 = div_w[c6 + 4u];
    uint e5 = uint(eoc[c6 + 5u]); float w5 = div_w[c6 + 5u];

    for (uint k = 0u; k < nz; ++k) {
        uint eb = k * ne;
        uint idx = k * nc + c;
        float inv_m = 1.0f / max(rho_d[idx] * dz_c[idx], 1.0e-8f);
        float dqn = w0 * flx_qn[eb + e0] + w1 * flx_qn[eb + e1] + w2 * flx_qn[eb + e2]
                  + w3 * flx_qn[eb + e3] + w4 * flx_qn[eb + e4] + w5 * flx_qn[eb + e5];
        float dth = w0 * flx_th[eb + e0] + w1 * flx_th[eb + e1] + w2 * flx_th[eb + e2]
                  + w3 * flx_th[eb + e3] + w4 * flx_th[eb + e4] + w5 * flx_th[eb + e5];
        q_n_io[idx] = max(q_n_io[idx] - dqn * inv_m, 0.0f);
        theta_m_io[idx] = clamp(theta_m_io[idx] - dth * inv_m, 150.0f, 50000.0f);
        if (k + 1u < nz) {
            float dw = w0 * flx_w[eb + e0] + w1 * flx_w[eb + e1] + w2 * flx_w[eb + e2]
                     + w3 * flx_w[eb + e3] + w4 * flx_w[eb + e4] + w5 * flx_w[eb + e5];
            w_io[(k + 1u) * nc + c] -= dw;
        }
    }
}

kernel void scvt_storm_smag_ex_cell(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w      [[buffer(1)]],   // [N_cells, 6]
    device const int* c0_arr       [[buffer(2)]],   // [N_edges]
    device const int* c1_arr       [[buffer(3)]],   // [N_edges]
    device const float* dc_arr     [[buffer(4)]],   // [N_edges]
    device const float* inv_dc     [[buffer(5)]],   // [N_edges]
    device const float* div_c      [[buffer(6)]],   // [nz, N_cells]
    device const float* rho_d      [[buffer(7)]],   // [nz, N_cells]
    device const float* dz_c       [[buffer(8)]],   // [nz, N_cells]
    device const float* q_in       [[buffer(9)]],   // [S, nz, N_cells]
    device float* q_out            [[buffer(10)]],  // [S, nz, N_cells]
    constant ulong4& u_dim         [[buffer(11)]],  // [nz, N_cells, N_edges, S]
    constant float4& f_p           [[buffer(12)]],  // [dt, cs_scalar, k_cap, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint S = uint(u_dim.w);
    if (gid >= S * nc) return;

    uint s = gid / nc;
    uint c = gid - s * nc;
    ulong s_off = ulong(s) * ulong(nz) * ulong(nc);
    float dt = f_p.x;
    float cs_sc = f_p.y;
    float k_cap = f_p.z;

    uint c6 = c * 6u;
    uint c0_n[6];
    uint c1_n[6];
    float w_n[6];
    float cs2_n[6];
    float idc_n[6];
    #pragma unroll
    for (uint j = 0u; j < 6u; ++j) {
        float wj = div_w[c6 + j];
        w_n[j] = wj;
        if (wj != 0.0f) {
            uint e = uint(eoc[c6 + j]);
            c0_n[j] = uint(c0_arr[e]);
            c1_n[j] = uint(c1_arr[e]);
            float dc = dc_arr[e];
            cs2_n[j] = (cs_sc * dc) * (cs_sc * dc);
            idc_n[j] = inv_dc[e];
        } else {
            c0_n[j] = 0u;
            c1_n[j] = 0u;
            cs2_n[j] = 0.0f;
            idc_n[j] = 0.0f;
        }
    }

    for (uint k = 0u; k < nz; ++k) {
        uint kb = k * nc;
        uint idx = kb + c;
        float inv_m = 1.0f / max(rho_d[idx] * dz_c[idx], 1.0e-7f);
        float dq = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 6u; ++j) {
            float wj = w_n[j];
            if (wj != 0.0f) {
                uint i0 = kb + c0_n[j];
                uint i1 = kb + c1_n[j];
                float conv = max(max(-div_c[i0], -div_c[i1]), 0.0f);
                if (conv > 0.0f) {
                    float kh = min(cs2_n[j] * conv, k_cap);
                    float m_e = 0.5f * (rho_d[i0] * dz_c[i0] + rho_d[i1] * dz_c[i1]);
                    float flx = -(dt * kh) * m_e * ((q_in[s_off + ulong(i1)] - q_in[s_off + ulong(i0)]) * idc_n[j]);
                    dq += wj * flx;
                }
            }
        }
        q_out[s_off + ulong(idx)] = max(q_in[s_off + ulong(idx)] - dq * inv_m, 0.0f);
    }
}

// =========================================================================
// Single-Source Metal/CUDA Fused ESM & OSSP Column Kernels (MPS + CUDA)
// =========================================================================

inline float aoba_erfc_f(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
               + t * (-1.453152027f + t * 1.061405429f))));
    float res = poly * exp(-ax * ax);
    return (x >= 0.0f) ? res : (2.0f - res);
}

inline float aoba_expm1_f(float x) {
    return (fabs(x) < 1.0e-4f) ? (x * (1.0f + 0.5f * x + x * x * (1.0f / 6.0f))) : (exp(x) - 1.0f);
}

inline float aoba_log1p_f(float x) {
    if (fabs(x) < 1.0e-2f) {
        return x * (1.0f - x * (0.5f - x * ((1.0f / 3.0f) - x * (0.25f - 0.2f * x))));
    }
    float y = 1.0f + x;
    return (y == 1.0f) ? x : (log(y) * (x / (y - 1.0f)));
}

inline float aoba_dielectric_screen_f(float r_tau) {
    float r_s = clamp(r_tau, 1.0e-6f, 1.0e6f);
    float u = log(r_s);
    float ratio = (fabs(u) < 1.0e-3f)
        ? (1.0f - 0.5f * u + (u * u) * (1.0f / 12.0f))
        : (u / aoba_expm1_f(u));
    return exp(-ratio);
}

// 1. Fused 26-level Mesospheric Red Sprites, Halos, ELVES, Blue/Gigantic Jets & NOx
kernel void red_sprites_col(
    device const float* flash_cg      [[buffer(0)]],   // [nc]
    device const float* cold_cld_km   [[buffer(1)]],   // [nc]
    device const float* mu0_in        [[buffer(2)]],   // [nc]
    device const float* temp_top_in   [[buffer(3)]],   // [nc]
    device const float* z_q_km_in     [[buffer(4)]],   // [nc]
    device const float* f_pos_exp_in  [[buffer(5)]],   // [nc]
    device const float* rho_host      [[buffer(6)]],   // [nz, nc]
    device const float* q_i_host      [[buffer(7)]],   // [nz, nc]
    device const float* q_p_host      [[buffer(8)]],   // [nz, nc]
    device const float* z_c_host      [[buffer(9)]],   // [nz, nc]
    device const float* dz_c_host     [[buffer(10)]],  // [nz, nc]
    device const int* idx_lo_26       [[buffer(11)]],  // [26]
    device float* out15               [[buffer(12)]],  // [15, nc]
    constant ulong4& u_dim            [[buffer(13)]],  // [nz, nc, 0, 0]
    constant float4& f_c0             [[buffer(14)]],  // [rd_over_g_km, e_qe_const, e_emp_base, e_cld_const]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (c >= nc) return;

    float iwp = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float dm = max(rho_host[idx] * dz_c_host[idx], 0.0f);
        iwp += dm * max(q_i_host[idx] + q_p_host[idx], 0.0f);
    }

    float mu0 = mu0_in[c];
    float day_fac = clamp((mu0 + 0.10f) * 5.0f, 0.0f, 1.0f);
    float h_prime = 85.0f * (1.0f - day_fac) + 70.0f * day_fac;
    float beta = 0.50f * (1.0f - day_fac) + 0.30f * day_fac;

    float rho_top = max(rho_host[(nz - 1u) * nc + c], 1.0e-8f);
    float z_top_km = z_c_host[(nz - 1u) * nc + c] * 1.0e-3f;
    float t_top = temp_top_in[c];
    float t_top_c = clamp(t_top, 190.0f, 265.0f);
    float zq_m = z_q_km_in[c] * 1.0e3f;
    float zq2 = zq_m * zq_m;

    float rd_over_g_km = f_c0.x;
    float e_qe_const = f_c0.y;
    float e_emp_base = f_c0.z;
    float e_cld_const = f_c0.w;

    float e_peak_u[26];
    float e_k_a[26];
    float n_air_a[26];

    float cmc_crit_prompt = 1.0e30f;
    float cmc_crit_delay = 1.0e30f;
    float cmc_crit_halo = 1.0e30f;
    uint k_init_delay = 0u;

    for (uint m = 0u; m < 26u; ++m) {
        float zm_km = 38.0f + 2.0f * float(m);
        float n_air;
        if (zm_km <= z_top_km) {
            uint ilo = uint(idx_lo_26[m]);
            uint ihi = ilo + 1u;
            float z_lo = z_c_host[ilo * nc + c] * 1.0e-3f;
            float z_hi = z_c_host[ihi * nc + c] * 1.0e-3f;
            float w = clamp((zm_km - z_lo) / max(z_hi - z_lo, 1.0e-3f), 0.0f, 1.0f);
            float lr = (1.0f - w) * log(max(rho_host[ilo * nc + c], 1.0e-9f))
                     + w * log(max(rho_host[ihi * nc + c], 1.0e-9f));
            n_air = clamp(exp(lr) * (1.0f / 4.810e-26f), 1.0e17f, 2.688e25f);
        } else {
            float t_eff = clamp(t_top - 1.8f * clamp(zm_km - 50.0f, 0.0f, 35.0f), 185.0f, 265.0f);
            float h_sc = 0.5f * (t_top_c + t_eff) * rd_over_g_km;
            float rho_m = rho_top * exp(-(zm_km - z_top_km) / h_sc);
            n_air = clamp(rho_m * (1.0f / 4.810e-26f), 1.0e17f, 2.688e25f);
        }

        float arg_ne = clamp((beta - 0.15f) * (zm_km - h_prime), -40.0f, 25.0f);
        float n_e = clamp(1.43e13f * exp(-0.15f * h_prime + arg_ne), 1.0e3f, 1.0e11f);
        float mu_e = 0.045f * (2.688e25f / n_air);
        float z_ion = min(zm_km, 55.0f) * (1.0f / 6.0f) + max(zm_km - 55.0f, 0.0f) * (1.0f / 16.0f);
        float sigma_tot = 1.602176634e-19f * n_e * mu_e + 5.0e-14f * exp(z_ion);
        float tau_sig = 8.854187817e-12f / max(sigma_tot, 1.0e-16f);

        float n_ratio = n_air * (1.0f / 2.688e25f);
        float e_k = 3.2e6f * n_ratio;
        float z_m = zm_km * 1.0e3f;
        float denom = max(z_m * z_m - zq2, 1.0e6f);
        float e_qe_u = e_qe_const * (z_m / (denom * denom));
        float scr = aoba_dielectric_screen_f(tau_sig * 1.0e3f);
        float ep_u = max(e_qe_u * scr, 1.0e-12f);

        e_peak_u[m] = ep_u;
        e_k_a[m] = e_k;
        n_air_a[m] = n_air;

        float cmc_p = e_k / ep_u;
        float cmc_h = (0.50f * e_k) / ep_u;
        float cmc_d = (tau_sig >= 1.5e-3f) ? ((0.70f * e_k) / ep_u) : cmc_p;
        if (cmc_p < cmc_crit_prompt) cmc_crit_prompt = cmc_p;
        if (cmc_h < cmc_crit_halo) cmc_crit_halo = cmc_h;
        if (cmc_d < cmc_crit_delay) {
            cmc_crit_delay = cmc_d;
            k_init_delay = m;
        }
    }

    float iwp_fac = iwp / (iwp + 0.25f);
    float ccd_fac = clamp((cold_cld_km[c] - 6.0f) * (1.0f / 7.0f), 0.0f, 1.0f);
    float anvil_fac = clamp(0.5f * iwp_fac + 0.5f * ccd_fac, 0.0f, 1.0f);
    float cmc_med = 22.0f + 48.0f * anvil_fac;
    float inv_s2 = 0.61487523f;  // 1 / (1.15 * sqrt(2))

    float f_pos = 0.10f + 0.15f * anvil_fac;
    float f_pos_e = f_pos_exp_in[c];
    if (f_pos_e >= 0.0f) {
        f_pos = 0.5f * f_pos + 0.5f * f_pos_e;
    }

    float p_prompt = 0.5f * aoba_erfc_f(log(max(cmc_crit_prompt / cmc_med, 1.0e-4f)) * inv_s2);
    float p_any = 0.5f * aoba_erfc_f(log(max(cmc_crit_delay / cmc_med, 1.0e-4f)) * inv_s2);
    float p_delay = max(p_any - p_prompt, 0.0f);
    float p_halo = 0.5f * aoba_erfc_f(log(max(cmc_crit_halo / cmc_med, 1.0e-4f)) * inv_s2);

    float eff_pol = f_pos + 0.12f * (1.0f - f_pos);
    float cg_pos = max(flash_cg[c], 0.0f);
    float sp_prompt = cg_pos * eff_pol * p_prompt;
    float sp_delay = cg_pos * eff_pol * p_delay;
    float sp_rate = sp_prompt + sp_delay;
    float halo_rate = cg_pos * p_halo;

    float cmc_99 = cmc_med * 14.515984f;  // exp(2.3263 * 1.15)
    bool has_act = (sp_rate > 1.0e-18f);
    float z_init = has_act ? (38.0f + 2.0f * float(k_init_delay)) : 0.0f;

    float e_over_ek_max = 0.0f;
    float z_stop_min = 100.0f;
    bool any_str = false;
    float red_max = 0.0f;
    float blue_max = 0.0f;

    float e_st_stp_mix = f_pos * 4.4e5f + (1.0f - f_pos) * 1.25e6f;
    for (uint m = 0u; m < 26u; ++m) {
        float zm_km = 38.0f + 2.0f * float(m);
        float ep99 = e_peak_u[m] * cmc_99;
        float e_k = e_k_a[m];
        float n_air = n_air_a[m];
        float eok = ep99 / max(e_k, 1.0e-6f);
        if (eok > e_over_ek_max) e_over_ek_max = eok;

        float e_st = e_st_stp_mix * (n_air * (1.0f / 2.688e25f));
        bool in_str = has_act && (zm_km <= z_init) && (ep99 >= e_st);
        if (in_str) {
            any_str = true;
            if (zm_km < z_stop_min) z_stop_min = zm_km;
        }
        if (has_act) {
            float q1p = 1.7e5f / (1.7e5f + 1.0e-17f * 0.7808f * n_air);
            float q2p = 2.0e7f / (2.0e7f + 3.0e-16f * 0.2095f * n_air);
            float xe = clamp(eok, 0.0f, 4.0f);
            float ex1 = (xe > 0.20f) ? exp(-2.8f / max(xe, 0.20f)) : 0.0f;
            float ex2 = (xe > 0.25f) ? exp(-4.2f / max(xe, 0.25f)) : 0.0f;
            float bst = in_str ? 12.0f : 1.0f;
            float r_v = 4.5e3f * bst * ex1 * q1p;
            float b_v = 1.8e3f * bst * ex2 * q2p;
            if (r_v > red_max) red_max = r_v;
            if (b_v > blue_max) blue_max = b_v;
        }
    }
    float z_stop = any_str ? z_stop_min : z_init;

    // ELVES (Inan et al., 1991)
    float e_emp_th = 0.45f * e_k_a[25];
    float e_emp_pa = max(e_emp_base * exp(-3.2f * day_fac), 1.0e-12f);
    float i_crit_ka = (e_emp_th / e_emp_pa) * 1.0e-3f;
    float i_med_ka = 24.0f + 18.0f * anvil_fac;
    float p_elves = 0.5f * aoba_erfc_f(log(max(i_crit_ka / i_med_ka, 1.0e-4f)) * 0.98209275f);
    float elves_rate = cg_pos * p_elves;

    // Blue Jets & Gigantic Jets (Pasko et al., 2002; Krehbiel et al., 2008)
    float z_cld = clamp(4.8f + clamp(cold_cld_km[c], 0.0f, 14.0f), 4.8f, 18.0f);
    float n_r_cld = exp(-z_cld * (1.0f / 7.2f));
    float ov_gate = (1.0f / (1.0f + exp(-(z_cld - 11.5f) * (1.0f / 1.2f)))) * anvil_fac;
    float e_cld_eff = cmc_med * e_cld_const * ov_gate;
    float bj_ratio = e_cld_eff / max(4.4e5f * n_r_cld, 1.0f);
    float p_bj = 0.008f * ov_gate * 0.5f * aoba_erfc_f(log(max(1.8f / max(bj_ratio, 1.0e-4f), 1.0e-4f)) * inv_s2);
    float bj_rate = cg_pos * p_bj;
    float bj_top = (bj_rate > 1.0e-20f) ? clamp(z_cld + 14.0f + 10.0f * tanh(bj_ratio), 24.0f, 44.0f) : 0.0f;

    float gj_gate = (1.0f / (1.0f + exp(-(z_cld - 14.2f) * (1.0f / 0.85f)))) * (1.0f - 0.85f * day_fac);
    float gj_rate = cg_pos * (p_bj * 0.14f * gj_gate * clamp(p_halo * 20.0f, 0.0f, 1.5f));

    float len_sc = clamp((z_init - z_stop) * 0.04f, 0.3f, 2.0f);
    float sp_nox = sp_rate * 5.0e22f * len_sc + gj_rate * 5.0e23f;

    out15[0u * nc + c] = sp_rate;
    out15[1u * nc + c] = sp_prompt;
    out15[2u * nc + c] = sp_delay;
    out15[3u * nc + c] = halo_rate;
    out15[4u * nc + c] = cmc_med;
    out15[5u * nc + c] = e_over_ek_max;
    out15[6u * nc + c] = red_max;
    out15[7u * nc + c] = blue_max;
    out15[8u * nc + c] = z_init;
    out15[9u * nc + c] = z_stop;
    out15[10u * nc + c] = sp_nox;
    out15[11u * nc + c] = elves_rate;
    out15[12u * nc + c] = bj_rate;
    out15[13u * nc + c] = gj_rate;
    out15[14u * nc + c] = bj_top;
}

// 2. Fused 16-Feature Periodic Subgrid Structure & Organization Invariants (OSSP)
#define AOBA_OSSP_SFC_STRUCT_BODY \
    uint o = c * 16u; \
    uint ny_s = uint(u_p0.z) >> 16u; \
    uint nx_s = uint(u_p0.z) & 0xFFFFu; \
    uint n_s = ny_s * nx_s; \
    float inv_dxs2 = f_p0.z; \
    float inv_dys2 = f_p0.w; \
    float inv_ns = 1.0f / float(max(n_s, 1u)); \
    uint s_base = c * n_s; \
    float m_shf = 0.0f, m_lhf = 0.0f, m_tr = 0.0f, m_al = 0.0f; \
    for (uint i = 0u; i < n_s; ++i) { \
        m_shf += shf_in[s_base + i]; \
        m_lhf += lhf_in[s_base + i]; \
        m_tr  += trad_in[s_base + i]; \
        m_al  += alb_in[s_base + i]; \
    } \
    m_shf *= inv_ns; m_lhf *= inv_ns; m_tr *= inv_ns; m_al *= inv_ns; \
    float v_shf = 0.0f, v_lhf = 0.0f, v_tr = 0.0f, v_al = 0.0f, cov_sl = 0.0f; \
    for (uint i = 0u; i < n_s; ++i) { \
        float ds = shf_in[s_base + i] - m_shf; \
        float dl = lhf_in[s_base + i] - m_lhf; \
        float dt = trad_in[s_base + i] - m_tr; \
        float da = alb_in[s_base + i] - m_al; \
        v_shf += ds * ds; v_lhf += dl * dl; v_tr += dt * dt; v_al += da * da; \
        cov_sl += ds * dl; \
    } \
    v_shf *= inv_ns; v_lhf *= inv_ns; v_tr *= inv_ns; v_al *= inv_ns; cov_sl *= inv_ns; \
    float shf_std = sqrt(max(v_shf, 0.0f)); \
    float lhf_std = sqrt(max(v_lhf, 0.0f)); \
    float tr_std = sqrt(max(v_tr, 0.0f)); \
    float alb_std = sqrt(max(v_al, 0.0f)); \
    float den_sl = shf_std * lhf_std; \
    float rho_sl = (den_sl > 1.0e-4f) ? clamp(cov_sl / max(den_sl, 1.0e-4f), -1.0f, 1.0f) : 0.0f; \
    float cs_shf = 0.0f, gs_shf = 0.0f; \
    float cs_lhf = 0.0f, gs_lhf = 0.0f; \
    float cs_tr = 0.0f, gs_tr = 0.0f; \
    float cs_al = 0.0f; \
    uint n_ax_s = ((nx_s > 1u) ? 1u : 0u) + ((ny_s > 1u) ? 1u : 0u); \
    if (n_ax_s > 0u) { \
        float inv_ax = inv_ns / float(n_ax_s); \
        for (uint iy = 0u; iy < ny_s; ++iy) { \
            uint iyn = (iy + 1u < ny_s) ? (iy + 1u) : 0u; \
            for (uint ix = 0u; ix < nx_s; ++ix) { \
                uint idx = iy * nx_s + ix; \
                float ds0 = shf_in[s_base + idx] - m_shf; \
                float dl0 = lhf_in[s_base + idx] - m_lhf; \
                float dt0 = trad_in[s_base + idx] - m_tr; \
                float da0 = alb_in[s_base + idx] - m_al; \
                if (nx_s > 1u) { \
                    uint ixn = (ix + 1u < nx_s) ? (ix + 1u) : 0u; \
                    uint inx = iy * nx_s + ixn; \
                    float ds1 = shf_in[s_base + inx] - m_shf; \
                    float dl1 = lhf_in[s_base + inx] - m_lhf; \
                    float dt1 = trad_in[s_base + inx] - m_tr; \
                    float da1 = alb_in[s_base + inx] - m_al; \
                    cs_shf += ds0 * ds1; gs_shf += (ds1 - ds0) * (ds1 - ds0) * inv_dxs2; \
                    cs_lhf += dl0 * dl1; gs_lhf += (dl1 - dl0) * (dl1 - dl0) * inv_dxs2; \
                    cs_tr  += dt0 * dt1; gs_tr  += (dt1 - dt0) * (dt1 - dt0) * inv_dxs2; \
                    cs_al  += da0 * da1; \
                } \
                if (ny_s > 1u) { \
                    uint iny = iyn * nx_s + ix; \
                    float ds1 = shf_in[s_base + iny] - m_shf; \
                    float dl1 = lhf_in[s_base + iny] - m_lhf; \
                    float dt1 = trad_in[s_base + iny] - m_tr; \
                    float da1 = alb_in[s_base + iny] - m_al; \
                    cs_shf += ds0 * ds1; gs_shf += (ds1 - ds0) * (ds1 - ds0) * inv_dys2; \
                    cs_lhf += dl0 * dl1; gs_lhf += (dl1 - dl0) * (dl1 - dl0) * inv_dys2; \
                    cs_tr  += dt0 * dt1; gs_tr  += (dt1 - dt0) * (dt1 - dt0) * inv_dys2; \
                    cs_al  += da0 * da1; \
                } \
            } \
        } \
        cs_shf *= inv_ax; gs_shf *= inv_ax; \
        cs_lhf *= inv_ax; gs_lhf *= inv_ax; \
        cs_tr  *= inv_ax; gs_tr  *= inv_ax; \
        cs_al  *= inv_ax; \
    } \
    float shf_mi = (v_shf > 1.0e-12f && n_s > 1u) ? clamp(cs_shf / max(v_shf, 1.0e-12f), -1.0f, 1.0f) : 0.0f; \
    float lhf_mi = (v_lhf > 1.0e-12f && n_s > 1u) ? clamp(cs_lhf / max(v_lhf, 1.0e-12f), -1.0f, 1.0f) : 0.0f; \
    float tr_mi  = (v_tr  > 1.0e-12f && n_s > 1u) ? clamp(cs_tr  / max(v_tr,  1.0e-12f), -1.0f, 1.0f) : 0.0f; \
    float alb_mi = (v_al  > 1.0e-12f && n_s > 1u) ? clamp(cs_al  / max(v_al,  1.0e-12f), -1.0f, 1.0f) : 0.0f; \
    float shf_lp = (v_shf > 1.0e-12f && gs_shf > 1.0e-24f && n_s > 1u) ? (sqrt(max(2.0f * v_shf / gs_shf, 0.0f)) * 1.0e-3f) : 0.0f; \
    float lhf_lp = (v_lhf > 1.0e-12f && gs_lhf > 1.0e-24f && n_s > 1u) ? (sqrt(max(2.0f * v_lhf / gs_lhf, 0.0f)) * 1.0e-3f) : 0.0f; \
    float tr_lp  = (v_tr  > 1.0e-12f && gs_tr  > 1.0e-24f && n_s > 1u) ? (sqrt(max(2.0f * v_tr  / gs_tr,  0.0f)) * 1.0e-3f) : 0.0f; \
    out16[o + 0u]  = clamp(shf_std * 0.01f, 0.0f, 5.0f); \
    out16[o + 1u]  = shf_mi; \
    out16[o + 2u]  = aoba_log1p_f(clamp(shf_lp, 0.0f, 200.0f)); \
    out16[o + 3u]  = clamp(lhf_std * 0.01f, 0.0f, 5.0f); \
    out16[o + 4u]  = lhf_mi; \
    out16[o + 5u]  = aoba_log1p_f(clamp(lhf_lp, 0.0f, 200.0f)); \
    out16[o + 6u]  = rho_sl; \
    out16[o + 7u]  = clamp(tr_std * 0.2f, 0.0f, 5.0f); \
    out16[o + 8u]  = tr_mi; \
    out16[o + 9u]  = aoba_log1p_f(clamp(tr_lp, 0.0f, 200.0f)); \
    out16[o + 10u] = clamp(alb_std * 5.0f, 0.0f, 5.0f); \
    out16[o + 11u] = alb_mi;

kernel void ossp_subgrid_struct_sfc_col(
    device const float* shf_in        [[buffer(0)]],   // [N, n_s]
    device const float* lhf_in        [[buffer(1)]],   // [N, n_s]
    device const float* trad_in       [[buffer(2)]],   // [N, n_s]
    device const float* alb_in        [[buffer(3)]],   // [N, n_s]
    device float* out16               [[buffer(4)]],   // [N, 16]
    constant ulong4& u_p0             [[buffer(5)]],   // [N, 0, nys_nxs_pack, ny_nx_pack]
    constant float4& f_p0             [[buffer(6)]],   // [inv_dx2, inv_dy2, inv_dxs2, inv_dys2]
    uint c [[thread_position_in_grid]])
{
    uint nc = uint(u_p0.x);
    if (c >= nc) return;
    AOBA_OSSP_SFC_STRUCT_BODY
    out16[o + 12u] = 0.0f;
    out16[o + 13u] = 0.0f;
    out16[o + 14u] = 0.0f;
    out16[o + 15u] = 0.0f;
}

kernel void ossp_subgrid_struct_col(
    device const float* shf_in        [[buffer(0)]],   // [N, n_s]
    device const float* lhf_in        [[buffer(1)]],   // [N, n_s]
    device const float* trad_in       [[buffer(2)]],   // [N, n_s]
    device const float* alb_in        [[buffer(3)]],   // [N, n_s]
    device const float* qn_4d         [[buffer(4)]],   // [nz, N, n_c]
    device const float* w_4d          [[buffer(5)]],   // [nz+1, N, n_c]
    device float* out16               [[buffer(6)]],   // [N, 16]
    constant ulong4& u_p0             [[buffer(7)]],   // [N, nz, nys_nxs_pack, ny_nx_pack]
    constant float4& f_p0             [[buffer(8)]],   // [inv_dx2, inv_dy2, inv_dxs2, inv_dys2]
    uint lid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nc = uint(u_p0.x);
    uint c = tg_id * 64u + lid;
    if (c >= nc) return;
    uint nz = uint(u_p0.y);
    uint ny = uint(u_p0.w) >> 16u;
    uint nx = uint(u_p0.w) & 0xFFFFu;
    uint n_c = ny * nx;
    if (n_c > 64u) return;

    float inv_dx2 = f_p0.x;
    float inv_dy2 = f_p0.y;
    AOBA_OSSP_SFC_STRUCT_BODY

    threadgroup float sm_qn[64 * 64];
    uint q_off = lid * 64u;
    float qn_std = 0.0f, qn_mi = 0.0f, qn_lp = 0.0f, w_rms = 0.0f;
    if (nz > 0u) {
        // Column-mean q_n [n_c] and w_rms across [nz+1, n_c]
        for (uint i = 0u; i < n_c; ++i) sm_qn[q_off + i] = 0.0f;
        float w2_sum = 0.0f;
        uint stride_k = nc * n_c;
        uint c_off = c * n_c;
        for (uint k = 0u; k < nz; ++k) {
            uint kb = k * stride_k + c_off;
            for (uint i = 0u; i < n_c; ++i) {
                sm_qn[q_off + i] += qn_4d[kb + i];
                float wv = w_4d[kb + i];
                w2_sum += wv * wv;
            }
        }
        uint kb_top = nz * stride_k + c_off;
        for (uint i = 0u; i < n_c; ++i) {
            float wv = w_4d[kb_top + i];
            w2_sum += wv * wv;
        }
        float inv_nz = 1.0f / float(max(nz, 1u));
        float inv_nc = 1.0f / float(max(n_c, 1u));
        w_rms = sqrt(max(w2_sum / float(max((nz + 1u) * n_c, 1u)), 0.0f));

        float m_qn = 0.0f;
        for (uint i = 0u; i < n_c; ++i) {
            float qm = sm_qn[q_off + i] * inv_nz;
            sm_qn[q_off + i] = qm;
            m_qn += qm;
        }
        m_qn *= inv_nc;
        float v_qn = 0.0f;
        for (uint i = 0u; i < n_c; ++i) {
            float dq = sm_qn[q_off + i] - m_qn;
            sm_qn[q_off + i] = dq;
            v_qn += dq * dq;
        }
        v_qn *= inv_nc;
        qn_std = sqrt(max(v_qn, 0.0f));
        float cs_qn = 0.0f, gs_qn = 0.0f;
        uint n_ax_c = ((nx > 1u) ? 1u : 0u) + ((ny > 1u) ? 1u : 0u);
        if (n_ax_c > 0u) {
            float inv_ax = inv_nc / float(n_ax_c);
            for (uint iy = 0u; iy < ny; ++iy) {
                uint iyn = (iy + 1u < ny) ? (iy + 1u) : 0u;
                for (uint ix = 0u; ix < nx; ++ix) {
                    uint idx = iy * nx + ix;
                    float d0 = sm_qn[q_off + idx];
                    if (nx > 1u) {
                        uint ixn = (ix + 1u < nx) ? (ix + 1u) : 0u;
                        float d1 = sm_qn[q_off + iy * nx + ixn];
                        cs_qn += d0 * d1;
                        gs_qn += (d1 - d0) * (d1 - d0) * inv_dx2;
                    }
                    if (ny > 1u) {
                        float d1 = sm_qn[q_off + iyn * nx + ix];
                        cs_qn += d0 * d1;
                        gs_qn += (d1 - d0) * (d1 - d0) * inv_dy2;
                    }
                }
            }
            cs_qn *= inv_ax;
            gs_qn *= inv_ax;
        }
        qn_mi = (v_qn > 1.0e-12f && n_c > 1u) ? clamp(cs_qn / max(v_qn, 1.0e-12f), -1.0f, 1.0f) : 0.0f;
        qn_lp = (v_qn > 1.0e-12f && gs_qn > 1.0e-24f && n_c > 1u) ? (sqrt(max(2.0f * v_qn / gs_qn, 0.0f)) * 1.0e-3f) : 0.0f;
    }

    out16[o + 12u] = aoba_log1p_f(max(qn_std, 0.0f) * 1.0e3f);
    out16[o + 13u] = qn_mi;
    out16[o + 14u] = aoba_log1p_f(clamp(qn_lp, 0.0f, 200.0f));
    out16[o + 15u] = clamp(w_rms, 0.0f, 10.0f);
}

// 3. Fused 14-Feature Lightning Hurdle Feature Extractor + Riming Gate
kernel void lgt_extract_feat_col(
    device const float* rho_s         [[buffer(0)]],   // [kt, nc]
    device const float* thm_s         [[buffer(1)]],   // [kt, nc]
    device const float* qv_s          [[buffer(2)]],   // [kt, nc]
    device const float* qc_s          [[buffer(3)]],   // [kt, nc]
    device const float* qi_s          [[buffer(4)]],   // [kt, nc]
    device const float* qp_s          [[buffer(5)]],   // [kt, nc]
    device const float* z_s           [[buffer(6)]],   // [kt, nc]
    device const float* dz_s          [[buffer(7)]],   // [kt, nc]
    device const float* rain_3d       [[buffer(8)]],   // [nc, n_t]
    device const float* snow_3d       [[buffer(9)]],   // [nc, n_t]
    device const float* buoy_sfc      [[buffer(10)]],  // [nc]
    device float* feats_out           [[buffer(11)]],  // [nc, 15]
    device float* gate_out            [[buffer(12)]],  // [nc]
    constant ulong4& u_p0             [[buffer(13)]],  // [kt, nc, n_t, (k_mid<<16)|k_hi]
    constant float4& f_c0             [[buffer(14)]],  // [r_d_over_pref, rd_over_cvd, rv_over_rd, t_freeze]
    constant float4& f_c1             [[buffer(15)]],  // [lv0_over_cpd, sec_per_day, 0, 0]
    device const float* ccn_cell      [[buffer(16)]],  // [nc] aerosol CCN concentration [m^-3]
    uint c [[thread_position_in_grid]])
{
    uint kt = uint(u_p0.x);
    uint nc = uint(u_p0.y);
    if (c >= nc) return;
    uint n_t = uint(u_p0.z);
    uint k_mid = uint(u_p0.w) >> 16u;
    uint k_hi = uint(u_p0.w) & 0xFFFFu;

    float rd_over_pref = f_c0.x;
    float rd_over_cvd = f_c0.y;
    float rv_over_rd = f_c0.z;
    float t_frz = f_c0.w;
    float lv_over_cp = f_c1.x;
    float sec_day = f_c1.y;

    float r_sum = 0.0f, s_sum = 0.0f;
    uint t_base = c * n_t;
    for (uint i = 0u; i < n_t; ++i) {
        r_sum += rain_3d[t_base + i];
        s_sum += snow_3d[t_base + i];
    }
    float inv_nt = 1.0f / float(max(n_t, 1u));
    float rain_mm = max(r_sum * inv_nt * sec_day, 0.0f);
    float snow_mm = max(s_sum * inv_nt * sec_day, 0.0f);

    float z0 = z_s[c];
    float dz0 = dz_s[c];
    float cwp = 0.0f, iwp = 0.0f, mix_iwp = 0.0f, mix_lwc = 0.0f;
    float th_mid_sum = 0.0f;
    float z_frz = 0.0f, z_ctop = 0.0f;
    float t_sfc = t_frz, qv_low = 0.0f, thm_low = 300.0f;

    for (uint k = 0u; k < kt; ++k) {
        uint idx = k * nc + c;
        float r_k = rho_s[idx];
        float th_k = thm_s[idx];
        float qv_k = max(qv_s[idx], 0.0f);
        float qc_k = max(qc_s[idx], 0.0f);
        float qi_k = max(qi_s[idx], 0.0f);
        float qp_k = max(qp_s[idx], 0.0f);
        float dm = max(r_k * dz_s[idx], 0.0f);

        float arg = max(rd_over_pref * r_k * th_k, 1.0e-8f);
        float ex = pow(arg, rd_over_cvd);
        float temp = ex * (th_k / (1.0f + rv_over_rd * qv_k));

        if (k == 0u) {
            t_sfc = temp;
            qv_low = qv_k;
            thm_low = th_k;
        }
        if (k >= k_mid && k < k_hi) {
            th_mid_sum += th_k;
        }
        cwp += dm * qc_k;
        float qip = qi_k + qp_k;
        iwp += dm * qip;
        if (temp < t_frz && temp > (t_frz - 40.0f)) {
            mix_iwp += dm * qip;
            mix_lwc += dm * qc_k;
        }
        float z_agl = max((z_s[idx] - z0 + 0.5f * dz0) * 1.0e-3f, 0.0f);
        if (temp >= t_frz && z_agl > z_frz) z_frz = z_agl;
        if (qip >= 1.0e-5f && z_agl > z_ctop) z_ctop = z_agl;
    }

    float th_mid = th_mid_sum / float(max(k_hi - k_mid, 1u));
    float th_e_low = thm_low + lv_over_cp * qv_low;
    float cape_proxy = clamp((th_e_low - th_mid) * (1.0f / 30.0f), 0.0f, 4.0f);
    float ccd_proxy = clamp(z_ctop - z_frz, 0.0f, 16.0f);
    // Surface LCL height [km] & CBL convective velocity proxy (Espy/Bolton formula)
    float p0_pa = max(rho_s[c] * (rd_over_pref * 1.0e5f) * t_sfc * (1.0f + rv_over_rd * qv_low), 1000.0f);
    float es0_pa = 611.2f * exp(clamp(17.67f * (t_sfc - t_frz) / max(t_sfc - 29.65f, 20.0f), -25.0f, 12.0f));
    float e0_pa = p0_pa * qv_low / (0.622f + 0.378f * qv_low);
    float rh0_c = clamp(e0_pa / max(es0_pa, 1.0f), 0.05f, 1.0f);
    float z_lcl_km = clamp(0.125f * (t_sfc * t_sfc / 5420.0f) * (-log(rh0_c)), 0.0f, 6.0f);
    float w_star_cbl = pow(1000.0f * max(buoy_sfc[c], 0.0f), 1.0f / 3.0f);

    float fv[15];
    fv[0]  = aoba_log1p_f(rain_mm);
    fv[1]  = clamp(z_lcl_km * (1.0f / 3.0f), 0.0f, 2.5f);
    fv[2]  = aoba_log1p_f(cwp * 10.0f);
    fv[3]  = aoba_log1p_f(iwp * 10.0f);
    fv[4]  = aoba_log1p_f(mix_iwp * 10.0f);
    fv[5]  = aoba_log1p_f(mix_lwc * 10.0f);
    fv[6]  = clamp((t_sfc - t_frz) * (1.0f / 30.0f), -3.0f, 3.0f);
    fv[7]  = cape_proxy;
    fv[8]  = clamp(qv_low * 50.0f, 0.0f, 3.0f);
    fv[9]  = clamp(z_frz * (1.0f / 6.0f), 0.0f, 3.0f);
    fv[10] = clamp(z_ctop * (1.0f / 16.0f), 0.0f, 2.0f);
    fv[11] = clamp(ccd_proxy * (1.0f / 12.0f), 0.0f, 2.0f);
    fv[12] = clamp(w_star_cbl * (1.0f / 2.5f), 0.0f, 3.0f);
    fv[13] = aoba_log1p_f(max((rain_mm + snow_mm) * mix_iwp * 10.0f, 0.0f));
    fv[14] = aoba_log1p_f(max(ccn_cell[c], 0.0f) * (1.0f / 5.0e7f));

    uint o = c * 15u;
    for (uint j = 0u; j < 15u; ++j) {
        float x = fv[j];
        if (isnan(x)) x = 0.0f;
        else if (isinf(x)) x = (x > 0.0f) ? 5.0f : -5.0f;
        feats_out[o + j] = x;
    }
    // Pure physical non-inductive mixed-phase presence guard; all empirical riming/convective
    // thresholds and weights are learned end-to-end inside LightningSelfDistillNet.compute_riming_gates(x).
    bool has_mixed_ice = (mix_iwp > 1.0e-5f) && (mix_lwc > 1.0e-6f);
    gate_out[c] = has_mixed_ice ? 1.0f : 0.0f;
}

// 4. Fused Post-CRM Lowest-Level Meteorology, Priestley-Taylor PET & Daily Accumulators
kernel void post_crm_accum_elem(
    device const float* rho0          [[buffer(0)]],
    device const float* thm0          [[buffer(1)]],
    device const float* qv0           [[buffer(2)]],
    device const float* dz0           [[buffer(3)]],
    device const float* rain          [[buffer(4)]],
    device const float* snow          [[buffer(5)]],
    device const float* sw1d          [[buffer(6)]],
    device const float* sw1f          [[buffer(7)]],
    device const float* sw2d          [[buffer(8)]],
    device const float* sw2f          [[buffer(9)]],
    device const float* lwd           [[buffer(10)]],
    device const float* albvd         [[buffer(11)]],
    device const float* albvf         [[buffer(12)]],
    device const float* albnd         [[buffer(13)]],
    device const float* albnf         [[buffer(14)]],
    device const float* emiss         [[buffer(15)]],
    device const float* trad          [[buffer(16)]],
    device const float* d_pr_in       [[buffer(17)]],
    device const float* d_pet_in      [[buffer(18)]],
    device const float* d_ppfd_in     [[buffer(19)]],
    device const float* d_t_in        [[buffer(20)]],
    device const float* d_vpd_in      [[buffer(21)]],
    device const float* d_tmin_in     [[buffer(22)]],
    device float* out9                [[buffer(23)]],  // [9, m_sub]
    constant ulong4& u_dim            [[buffer(24)]],  // [m_sub, 0, 0, 0]
    constant float4& f_c0             [[buffer(25)]],  // [dt, r_d_over_pref, rd_over_cvd, rv_over_rd]
    constant float4& f_c1             [[buffer(26)]],  // [p_ref, gravity, t_freeze, eps_water]
    constant float4& f_c2             [[buffer(27)]],  // [sigma_sb, cp_over_eps_lv, inv_lv0, 0]
    uint i [[thread_position_in_grid]])
{
    uint m = uint(u_dim.x);
    if (i >= m) return;

    float dt = f_c0.x;
    float rd_over_pref = f_c0.y;
    float rd_over_cvd = f_c0.z;
    float rv_over_rd = f_c0.w;
    float p_ref = f_c1.x;
    float grav = f_c1.y;
    float t_frz = f_c1.z;
    float eps_w = f_c1.w;
    float sigma_sb = f_c2.x;
    float cp_over_eps_lv = f_c2.y;
    float inv_lv0 = f_c2.z;

    float r0 = rho0[i];
    float th0 = thm0[i];
    float q0 = qv0[i];
    float arg = max(rd_over_pref * r0 * th0, 1.0e-8f);
    float ex = pow(arg, rd_over_cvd);
    float p0 = p_ref * arg * ex;
    float t_air = ex * (th0 / (1.0f + rv_over_rd * max(q0, 0.0f)));
    float p_sfc = p0 + grav * r0 * (1.0f + q0) * dz0[i];

    float t_den = max(t_air - 29.65f, 10.0f);
    float es = 611.2f * exp(17.67f * (t_air - t_frz) / t_den);
    float e_v = q0 * p0 / (eps_w + (1.0f - eps_w) * q0);
    float vpd = max(es - e_v, 0.0f);

    float s1d = sw1d[i], s1f = sw1f[i];
    float sw_net = (1.0f - albvd[i]) * s1d + (1.0f - albvf[i]) * s1f
                 + (1.0f - albnd[i]) * sw2d[i] + (1.0f - albnf[i]) * sw2f[i];
    float tr = trad[i];
    float tr2 = tr * tr;
    float lw_net = emiss[i] * (lwd[i] - sigma_sb * (tr2 * tr2));
    float rn_pos = max(sw_net + lw_net, 0.0f);

    float des_dt = es * (17.67f * 243.5f) / (t_den * t_den);
    float gamma_p = cp_over_eps_lv * p_sfc;
    float pet_pt = 1.26f * (des_dt / (des_dt + gamma_p)) * rn_pos * inv_lv0;

    out9[0u * m + i] = t_air;
    out9[1u * m + i] = p_sfc;
    out9[2u * m + i] = vpd;
    out9[3u * m + i] = d_pr_in[i] + (rain[i] + snow[i]) * dt;
    out9[4u * m + i] = d_pet_in[i] + pet_pt * dt;
    out9[5u * m + i] = d_ppfd_in[i] + (4.57f * s1d + 4.24f * s1f) * 1.0e-6f * dt;
    out9[6u * m + i] = d_t_in[i] + t_air;
    out9[7u * m + i] = d_vpd_in[i] + vpd;
    out9[8u * m + i] = min(d_tmin_in[i], t_air);
}

// =========================================================================
// Round 3: Single-Source Metal/CUDA Fused Surface, Soil & Biosphere Kernels
// =========================================================================

inline float aoba_rg_g_mu_f(float mu_s, float chi_val, bool has_chi, float chi_min, float chi_max) {
    if (!has_chi) return 0.5f;
    float chi = clamp(chi_val, chi_min, chi_max);
    float phi1 = clamp(0.5f - 0.633f * chi - 0.330f * chi * chi, 0.05f, 0.95f);
    float phi2 = 0.877f * (1.0f - 2.0f * phi1);
    return clamp(phi1 + phi2 * mu_s, 0.05f, 1.2f);
}

inline float aoba_rg_mu_bar_f(float chi_val, bool has_chi, float chi_min, float chi_max) {
    if (!has_chi) return 1.0f;
    float chi = clamp(chi_val, chi_min, chi_max);
    float phi1 = clamp(0.5f - 0.633f * chi - 0.330f * chi * chi, 0.05f, 0.95f);
    float phi2 = 0.877f * (1.0f - 2.0f * phi1);
    float u = clamp(phi2 / phi1, -0.95f, 20.0f);
    float res = (fabs(u) < 2.0e-2f)
        ? ((1.0f / phi1) * (0.5f - u * ((1.0f / 3.0f) - u * (0.25f - u * (0.2f - u * (1.0f / 6.0f))))))
        : ((1.0f / phi1) * (u - aoba_log1p_f(u)) / (u * u));
    return clamp(res, 0.4f, 2.5f);
}

inline float aoba_omega_clump_f(float lc, float k0, float mu_proj, float g_proj, float l_crown_min) {
    float mu_p = clamp(mu_proj, 0.15f, 1.0f);
    float lam_c = lc / (l_crown_min * mu_p);
    float f_c = -aoba_expm1_f(-min(lam_c, 40.0f));
    if (lc < 1.0e-3f) {
        float gl0 = max(g_proj * l_crown_min, 1.0e-4f);
        return -aoba_expm1_f(-gl0) / gl0;
    }
    float tau_tot = k0 * lc;
    if (f_c > 0.9999f || tau_tot > 25.0f) return 1.0f;
    float tau_crown = min(tau_tot / max(f_c, 1.0e-6f), 40.0f);
    float abs_frac = clamp(f_c * (-aoba_expm1_f(-tau_crown)), 0.0f, 1.0f - 1.0e-7f);
    float om_raw = (-aoba_log1p_f(-abs_frac)) / max(tau_tot, 1.0e-6f);
    return clamp(om_raw, 0.35f, 1.0f);
}

inline float aoba_sunlit_sw_frac_f(
    float sw_b, float sw_d, float lc, float k_db, float omega_d, float mu_bar,
    float leaf_scat, float kd_par_unscat)
{
    float sqrt_1ms = sqrt(max(1.0f - leaf_scat, 1.0e-4f));
    float k_bp = k_db * sqrt_1ms;
    float k_dp = omega_d * (kd_par_unscat / mu_bar) * sqrt_1ms;
    float rho_h = (1.0f - sqrt_1ms) / (1.0f + sqrt_1ms);
    float rho_cb = 2.0f * rho_h * k_db / (1.0f + k_db);
    float rho_cd = 2.0f * rho_h * (0.78f / 1.78f);

    float ib = max(sw_b, 0.0f);
    float id_ = max(sw_d, 0.0f);
    float k_lc = k_db * lc;

    float q_cb = (1.0f - rho_cb) * ib * (1.0f - exp(-min(k_bp * lc, 50.0f)));
    float q_cd = (1.0f - rho_cd) * id_ * (1.0f - exp(-min(k_dp * lc, 50.0f)));
    float q_c = q_cb + q_cd;

    float q_sun_db = ib * (1.0f - leaf_scat) * (1.0f - exp(-min(k_lc, 50.0f)));
    float q_sun_sb = ib * max(
        (1.0f - rho_cb) * k_bp * (1.0f - exp(-min((k_bp + k_db) * lc, 50.0f))) / (k_bp + k_db)
        - 0.5f * (1.0f - leaf_scat) * (1.0f - exp(-min(2.0f * k_lc, 50.0f))),
        0.0f
    );
    float q_sun_d = id_ * (1.0f - rho_cd) * k_dp
        * (1.0f - exp(-min((k_dp + k_db) * lc, 50.0f))) / (k_dp + k_db);
    float q_sun = min(q_sun_db + q_sun_sb + q_sun_d, q_c);
    float f_sun_area = (k_lc < 1.0e-4f) ? 1.0f : ((1.0f - exp(-min(k_lc, 50.0f))) / max(k_lc, 1.0e-4f));
    return (q_c > 1.0e-4f) ? clamp(q_sun / max(q_c, 1.0e-4f), 0.0f, 1.0f) : f_sun_area;
}

// 5. Fused Two-Leaf Radiative Profile & Sunlit Allocation (`prepare_two_leaf_allocation`)
kernel void bio_prepare_two_leaf_elem(
    device const float* ema_vis_b     [[buffer(0)]],
    device const float* ema_vis_d     [[buffer(1)]],
    device const float* ema_mu0       [[buffer(2)]],
    device const float* vis_b         [[buffer(3)]],
    device const float* vis_d         [[buffer(4)]],
    device const float* mu0_in        [[buffer(5)]],
    device const float* lai_in        [[buffer(6)]],
    device const float* chi_in        [[buffer(7)]],
    device float* out13               [[buffer(8)]],   // [13, N]
    constant ulong4& u_dim            [[buffer(9)]],   // [N, has_chi, 0, 0]
    constant float4& f_c0             [[buffer(10)]],  // [leaf_scat_vis, kd_prime_par, rho_cd_par, crown_lai_min]
    constant float4& f_c1             [[buffer(11)]],  // [chi_min, chi_max, 0, 0]
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;
    bool has_chi = (uint(u_dim.y) != 0u);

    float leaf_scat = f_c0.x;
    float kd_par = f_c0.y;
    float rho_cd = f_c0.z;
    float l_crown_min = f_c0.w;
    float chi_min = f_c1.x;
    float chi_max = f_c1.y;

    float lc = max(lai_in[i], 0.0f);
    bool has_veg = (lc >= 0.01f);
    float chi_v = has_chi ? chi_in[i] : 0.0f;
    float sqrt_1ms = sqrt(max(1.0f - leaf_scat, 1.0e-4f));
    float rho_h = (1.0f - sqrt_1ms) / (1.0f + sqrt_1ms);
    float mu_bar = aoba_rg_mu_bar_f(chi_v, has_chi, chi_min, chi_max);
    float mu_d = clamp(0.55f * mu_bar, 0.25f, 0.90f);
    float k_d0 = 1.0f / mu_bar;
    float g_d = k_d0 * mu_d;
    float omega_d = aoba_omega_clump_f(lc, k_d0, mu_d, g_d, l_crown_min);
    float kd_prime = omega_d * (kd_par / mu_bar);

    // 1. Acclimated midday profile
    float a_ib0 = 4.57f * max(ema_vis_b[i], 0.0f);
    float a_id0 = 4.24f * max(ema_vis_d[i], 0.0f);
    float a_mu = clamp(ema_mu0[i], 0.01f, 1.0f);
    float a_g = aoba_rg_g_mu_f(a_mu, chi_v, has_chi, chi_min, chi_max);
    float a_kdb0 = a_g / a_mu;
    float a_omb = aoba_omega_clump_f(lc, a_kdb0, a_mu, a_g, l_crown_min);
    float a_kdb = a_omb * a_kdb0;
    float a_kbp = a_kdb * sqrt_1ms;
    float a_rhocb = 2.0f * rho_h * a_kdb / (1.0f + a_kdb);
    float a_icb = (1.0f - a_rhocb) * a_ib0 * (1.0f - exp(-min(a_kbp * lc, 50.0f)));
    float a_icd = (1.0f - rho_cd) * a_id0 * (1.0f - exp(-min(kd_prime * lc, 50.0f)));
    float a_ic = has_veg ? (a_icb + a_icd) : 0.0f;

    // 2. Instantaneous profile
    float ib0 = 4.57f * max(vis_b[i], 0.0f);
    float id0 = 4.24f * max(vis_d[i], 0.0f);
    float mu_s = clamp(mu0_in[i], 0.01f, 1.0f);
    float g_mu = aoba_rg_g_mu_f(mu_s, chi_v, has_chi, chi_min, chi_max);
    float kdb0 = g_mu / mu_s;
    float om_b = aoba_omega_clump_f(lc, kdb0, mu_s, g_mu, l_crown_min);
    float k_db = om_b * kdb0;
    float k_bp = k_db * sqrt_1ms;
    float rho_cb = 2.0f * rho_h * k_db / (1.0f + k_db);

    float i_cb = (1.0f - rho_cb) * ib0 * (1.0f - exp(-min(k_bp * lc, 50.0f)));
    float i_cd = (1.0f - rho_cd) * id0 * (1.0f - exp(-min(kd_prime * lc, 50.0f)));
    float i_c = has_veg ? (i_cb + i_cd) : 0.0f;

    float k_lc = k_db * lc;
    float l_sun_raw = (k_lc < 1.0e-4f)
        ? (lc * (1.0f - 0.5f * k_lc))
        : ((1.0f - exp(-min(k_lc, 50.0f))) / max(k_db, 1.0e-4f));
    float l_sun = has_veg ? min(max(l_sun_raw, 0.0f), lc) : 0.0f;
    float l_sh = has_veg ? max(lc - l_sun, 0.0f) : 0.0f;

    float i_sun_db = ib0 * (1.0f - leaf_scat) * (1.0f - exp(-min(k_lc, 50.0f)));
    float i_sun_sb = ib0 * max(
        (1.0f - rho_cb) * k_bp * (1.0f - exp(-min((k_bp + k_db) * lc, 50.0f))) / (k_bp + k_db)
        - 0.5f * (1.0f - leaf_scat) * (1.0f - exp(-min(2.0f * k_lc, 50.0f))),
        0.0f
    );
    float i_sun_d = id0 * (1.0f - rho_cd) * kd_prime
        * (1.0f - exp(-min((kd_prime + k_db) * lc, 50.0f))) / (kd_prime + k_db);
    float i_sun = has_veg ? min(i_sun_db + i_sun_sb + i_sun_d, i_c) : 0.0f;
    float i_sh = has_veg ? max(i_c - i_sun, 0.0f) : 0.0f;

    // 3. Optimal vertical nitrogen / enzyme allocation fraction `sun_frac`
    float term_b = (1.0f - a_rhocb) * a_kbp * a_ib0
        * (1.0f - exp(-min((a_kbp + k_db) * lc, 50.0f))) / (a_kbp + k_db);
    float term_d = (1.0f - rho_cd) * kd_prime * a_id0
        * (1.0f - exp(-min((kd_prime + k_db) * lc, 50.0f))) / (kd_prime + k_db);
    float sun_opt = (term_b + term_d) / max(a_ic, 1.0e-2f);
    float sun_area = l_sun / max(lc, 1.0e-4f);
    float sun_frac = min((a_ic > 1.0e-2f) ? sun_opt : sun_area, 1.0f);

    out13[0u * n + i]  = ib0;
    out13[1u * n + i]  = id0;
    out13[2u * n + i]  = k_db;
    out13[3u * n + i]  = k_bp;
    out13[4u * n + i]  = rho_cb;
    out13[5u * n + i]  = l_sun;
    out13[6u * n + i]  = l_sh;
    out13[7u * n + i]  = i_c;
    out13[8u * n + i]  = i_sun;
    out13[9u * n + i]  = i_sh;
    out13[10u * n + i] = kd_prime;
    out13[11u * n + i] = om_b;
    out13[12u * n + i] = sun_frac;
}

// 6. Fused Terrestrial Pre-Newton Setup (`_surface_land_pre_newton_core` + canopy heat capacity & flags)
kernel void surface_land_pre_newton_elem(
    device const float* sw_alb_8      [[buffer(0)]],   // [8, N]: sw1d, sw1f, sw2d, sw2f, avd, avf, and, anf
    device const float* h_exp_in      [[buffer(1)]],
    device const float* lai_exp_in    [[buffer(2)]],
    device const float* a_sn_in       [[buffer(3)]],
    device const float* temp_1_in     [[buffer(4)]],
    device const float* qv_1_in       [[buffer(5)]],
    device const float* pres_1_in     [[buffer(6)]],
    device const float* pres_sfc_in   [[buffer(7)]],
    device const float* mu0_in        [[buffer(8)]],
    device const float* l_sun_in      [[buffer(9)]],
    device const float* l_sh_in       [[buffer(10)]],
    device const float* k_db_in       [[buffer(11)]],
    device const float* kd_par_in     [[buffer(12)]],
    device const float* chi_in        [[buffer(13)]],
    device const float* snow_age_in   [[buffer(14)]],
    device const float* w_liq0_in     [[buffer(15)]],
    device const float* w_ice0_in     [[buffer(16)]],
    device const float* t_soil0_in    [[buffer(17)]],
    device const float* w_can_in      [[buffer(18)]],
    device const float* swe_in        [[buffer(19)]],
    device const float* is_ice_in     [[buffer(20)]],
    device const float* bc_snow_in    [[buffer(21)]],
    device const float* dust_snow_in  [[buffer(22)]],
    device const float* c_buf         [[buffer(23)]],  // [34] physical constants
    device float* out30               [[buffer(24)]],  // [30, N]
    constant ulong4& u_dim            [[buffer(25)]],  // [N, has_chi, has_imp, has_tex]
    constant float4& f_p0             [[buffer(26)]],  // [inv_dt_s, 0, 0, 0]
    device const float* soil_tex_top  [[buffer(27)]],  // [3, N]: sand0, clay0, f_org0
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;
    bool has_chi = (uint(u_dim.y) != 0u);
    bool has_imp = (uint(u_dim.z) != 0u);
    bool has_tex = (uint(u_dim.w) != 0u);
    float inv_dt_s = f_p0.x;

    float sw1d = sw_alb_8[0u * n + i];
    float sw1f = sw_alb_8[1u * n + i];
    float sw2d = sw_alb_8[2u * n + i];
    float sw2f = sw_alb_8[3u * n + i];
    float avd  = sw_alb_8[4u * n + i];
    float avf  = sw_alb_8[5u * n + i];
    float and_ = sw_alb_8[6u * n + i];
    float anf  = sw_alb_8[7u * n + i];

    float h_exp   = h_exp_in[i];
    float lai_exp = lai_exp_in[i];
    float a_sn    = a_sn_in[i];
    float temp_1  = temp_1_in[i];
    float qv_1    = qv_1_in[i];
    float pres_1  = pres_1_in[i];
    float pres_s  = pres_sfc_in[i];
    float mu0     = mu0_in[i];
    float l_sun   = l_sun_in[i];
    float l_sh    = l_sh_in[i];
    float k_db_i  = k_db_in[i];
    float kd_par  = kd_par_in[i];
    float chi_v   = has_chi ? chi_in[i] : 0.0f;
    float sn_age  = snow_age_in[i];
    float wl0     = w_liq0_in[i];
    float wi0     = w_ice0_in[i];
    float ts0     = t_soil0_in[i];
    float w_can   = w_can_in[i];
    float swe     = swe_in[i];

    float p_ref       = c_buf[0];
    float kappa_d     = c_buf[1];
    float zvir        = c_buf[2];
    float r_d         = c_buf[3];
    float cp_d        = c_buf[4];
    float cp_v        = c_buf[5];
    float von_karman  = c_buf[6];
    float gravity     = c_buf[7];
    float r_v         = c_buf[8];
    float t_frz       = c_buf[9];
    float k_therm_sn  = c_buf[10];
    float alb_sn_vn   = c_buf[11];
    float alb_sn_vo   = c_buf[12];
    float alb_sn_nn   = c_buf[13];
    float alb_sn_no   = c_buf[14];
    float soil_por    = c_buf[15];
    float psi_sat     = c_buf[16];
    float b_clapp     = c_buf[17];
    float leaf_sv     = c_buf[18];
    float leaf_sn     = c_buf[19];
    float wc_max_lai  = c_buf[20];
    float f_wet_max   = c_buf[21];
    float dsl_dmax_m  = c_buf[22];  // DSL_DMAX_MM * 1e-3
    float theta_init  = c_buf[23];
    float inv_dth_dsl = c_buf[24];  // 1 / max(theta_init - theta_air, 1e-3)
    float tau_soil    = c_buf[25];
    float dz_top_half = c_buf[26];
    float kappa_dry   = c_buf[27];
    float rho_snow    = c_buf[28];
    float eps_g       = c_buf[29];
    float kd_unscat   = c_buf[30];  // KD_PRIME_PAR / sqrt(1 - LEAF_SCAT_VIS)
    float l_crown_min = c_buf[31];
    float chi_min     = c_buf[32];
    float chi_max     = c_buf[33];
    float snicar_k_bc = c_buf[34];
    float snicar_k_du = c_buf[35];

    float sw_tot_vis = sw1d * (1.0f - avd) + sw1f * (1.0f - avf);
    float sw_tot_nir = sw2d * (1.0f - and_) + sw2f * (1.0f - anf);
    float sw_abs = sw_tot_vis + sw_tot_nir;

    float exner_1 = pow(pres_1 / p_ref, kappa_d);
    float exner_s = pow(pres_s / p_ref, kappa_d);
    float theta_1 = temp_1 / exner_1;
    float qfac = 1.0f + zvir * qv_1;
    float theta_v1 = theta_1 * qfac;
    float rho_sfc = pres_s / (r_d * temp_1 * qfac);
    float cp_air = cp_d + cp_v * qv_1;

    // Raupach (1994) roughness (clumped frontal area, no double-counted RSL offset)
    float hc = max(h_exp, 0.0f);
    float lai_pos = max(lai_exp, 1.0e-4f);
    float x_r = sqrt(3.75f * lai_pos);
    float one_minus_dh = (1.0f - exp(-x_r)) / x_r;
    float d_land = hc * (1.0f - one_minus_dh);
    float us_uh = min(sqrt(0.003f + 0.075f * lai_pos), 0.24f);
    float z0m_veg = hc * one_minus_dh * exp(-von_karman / us_uh);
    float z0m_land = max(z0m_veg, 0.01f);
    float z0m_terr = (lai_exp < 0.05f) ? ((1.0f - a_sn) * z0m_land + a_sn * 0.002f) : z0m_land;
    bool has_veg = (lai_exp >= 0.01f);
    float f_veg_rad = has_veg ? (1.0f - exp(-lai_exp)) : 0.0f;
    float z0h_terr = 0.135335f * z0m_terr;
    float rsl_depth = max(1.65f * h_exp - d_land, 0.0f);

    bool has_sun = has_veg && (l_sun > 1.0e-4f);
    bool has_sh  = has_veg && (l_sh  > 1.0e-4f);
    float f_sun_area = has_veg ? clamp(l_sun / lai_pos, 0.0f, 1.0f) : 0.0f;
    float f_sh_area  = has_veg ? (1.0f - f_sun_area) : 0.0f;

    bool is_ice_l = (is_ice_in[i] > 0.5f);
    float d_frac_imp = 0.0f;
    if (has_imp) {
        float bc_m = max(bc_snow_in[i], 0.0f);
        float du_m = max(dust_snow_in[i], 0.0f);
        float tau_imp = snicar_k_bc * bc_m + snicar_k_du * du_m;
        d_frac_imp = 0.45f * (tau_imp / (1.0f + tau_imp));
    }

    // Snow + cold polar firn vs warm bare ablation glacier ice + bare soil ground albedos
    float sn_vd, sn_vf, sn_nd, sn_nf;
    if (is_ice_l && (swe <= 1.0e-2f)) {
        float w_abl = clamp((ts0 - (t_frz - 3.0f)) * (1.0f / 3.0f), 0.0f, 1.0f);
        float gv = 0.85f - 0.30f * w_abl;
        float gn = 0.60f - 0.25f * w_abl;
        sn_vd = gv * (1.0f - d_frac_imp);
        sn_vf = sn_vd;
        sn_nd = gn;
        sn_nf = gn;
    } else {
        float f_alb = clamp(sn_age / (1.0f + max(sn_age, 0.0f)), 0.0f, 0.999f);
        float vis0 = alb_sn_vn + f_alb * (alb_sn_vo - alb_sn_vn);
        float nir0 = alb_sn_nn + f_alb * (alb_sn_no - alb_sn_nn);
        float om_mu = 1.0f - clamp(mu0, 0.0f, 1.0f);
        float om2 = om_mu * om_mu;
        float zen_dir = 0.4f * (om2 * om2 * om_mu);
        float zen_dif = 0.002325107f; // 0.4 * (1 - cos(50 deg))^5
        sn_vd = clamp(vis0 + (1.0f - vis0) * zen_dir, 0.05f, 0.98f) * (1.0f - d_frac_imp);
        sn_vf = clamp(vis0 + (1.0f - vis0) * zen_dif, 0.05f, 0.98f) * (1.0f - d_frac_imp);
        sn_nd = clamp(nir0 + (1.0f - nir0) * zen_dir, 0.05f, 0.95f);
        sn_nf = clamp(nir0 + (1.0f - nir0) * zen_dif, 0.05f, 0.95f);
    }

    float por_eff = soil_por;
    float psi_eff = psi_sat;
    float b_eff = b_clapp;
    float kap_dry_eff = kappa_dry;
    float th_init_eff = theta_init;
    float inv_dth_eff = inv_dth_dsl;
    float tau_eff = tau_soil;
    float soil_v, soil_n;
    if (has_tex) {
        float fs0 = clamp(soil_tex_top[i], 0.01f, 0.97f);
        float fc0 = clamp(soil_tex_top[n + i], 0.01f, 0.97f);
        float fo0 = clamp(soil_tex_top[2u * n + i], 0.0f, 0.85f);
        float tot_sc = fs0 + fc0;
        if (tot_sc > 0.98f) {
            float sc_f = 0.98f / tot_sc;
            fs0 *= sc_f;
            fc0 *= sc_f;
        }
        float ln10 = 2.30258509f;
        float por_min = clamp(0.489f - 0.126f * fs0, 0.32f, 0.55f);
        float b_min = clamp(2.91f + 11.5f * fc0, 2.5f, 14.0f);
        float psi_min = -0.01f * exp((1.88f - 1.31f * fs0) * ln10);
        float rho_d = 2700.0f * (1.0f - por_min);
        float f_joh = (0.135f * rho_d + 64.7f) / (2700.0f - 0.947f * rho_d);
        float kap_min = kappa_dry * (f_joh / 0.21298402f) * exp(0.45f * (fs0 - 0.40f));
        por_eff = (1.0f - fo0) * por_min + fo0 * 0.90f;
        b_eff = (1.0f - fo0) * b_min + fo0 * 2.7f;
        psi_eff = psi_min;
        kap_dry_eff = (1.0f - fo0) * kap_min + fo0 * 0.05f;
        float th_air = por_eff * pow(fabs(psi_eff) * 1.0e-4f, 1.0f / b_eff);
        th_init_eff = 0.8f * por_eff;
        inv_dth_eff = 1.0f / max(th_init_eff - th_air, 1.0e-3f);
        float phi_air = max(por_eff - th_air, 1.0e-3f);
        tau_eff = (phi_air * phi_air) * pow(phi_air / por_eff, 3.0f / b_eff);

        float wet = clamp(wl0 / por_eff, 0.0f, 1.0f);
        float dry15 = pow(1.0f - wet, 1.5f);
        float d_qtz = (fs0 - 0.40f) - 0.35f * (fc0 - 0.20f) - 0.60f * fo0;
        float vw = clamp(0.10f + 0.08f * d_qtz, 0.05f, 0.18f);
        float vd = clamp(0.20f + 0.20f * d_qtz, 0.11f, 0.34f);
        float nw = clamp(0.20f + 0.14f * d_qtz, 0.10f, 0.32f);
        float nd = clamp(0.36f + 0.24f * d_qtz, 0.20f, 0.52f);
        soil_v = vw + (vd - vw) * dry15;
        soil_n = nw + (nd - nw) * dry15;
    } else {
        float wet = clamp(wl0 / soil_por, 0.0f, 1.0f);
        float dry15 = pow(1.0f - wet, 1.5f);
        soil_v = 0.10f + 0.10f * dry15;
        soil_n = 0.20f + 0.16f * dry15;
    }
    float ag_vd = (1.0f - a_sn) * soil_v + a_sn * sn_vd;
    float ag_vf = (1.0f - a_sn) * soil_v + a_sn * sn_vf;
    float ag_nd = (1.0f - a_sn) * soil_n + a_sn * sn_nd;
    float ag_nf = (1.0f - a_sn) * soil_n + a_sn * sn_nf;

    float sq_v = sqrt(1.0f - leaf_sv);
    float sq_n = sqrt(1.0f - leaf_sn);
    float kb_vp = k_db_i * sq_v;
    float kd_vp = kd_par;
    float kb_np = k_db_i * sq_n;
    float kd_np = (kd_par / sq_v) * sq_n;

    float tr_vd = exp(-min(kb_vp * lai_exp, 40.0f));
    float tr_vf = exp(-min(kd_vp * lai_exp, 40.0f));
    float tr_nd = exp(-min(kb_np * lai_exp, 40.0f));
    float tr_nf = exp(-min(kd_np * lai_exp, 40.0f));

    float sw_gnd_v = min(sw_tot_vis, tr_vd * sw1d * (1.0f - ag_vd) + tr_vf * sw1f * (1.0f - ag_vf));
    float sw_gnd_n = min(sw_tot_nir, tr_nd * sw2d * (1.0f - ag_nd) + tr_nf * sw2f * (1.0f - ag_nf));
    float sw_can_v = has_veg ? max(sw_tot_vis - sw_gnd_v, 0.0f) : 0.0f;
    float sw_can_n = has_veg ? max(sw_tot_nir - sw_gnd_n, 0.0f) : 0.0f;

    float sw_abs_sun = 0.0f;
    if (has_sun) {
        float lc_p = max(lai_exp, 0.0f);
        float mu_s = clamp(mu0, 0.01f, 1.0f);
        float g_mu = aoba_rg_g_mu_f(mu_s, chi_v, has_chi, chi_min, chi_max);
        float mu_bar = aoba_rg_mu_bar_f(chi_v, has_chi, chi_min, chi_max);
        float kdb0 = g_mu / mu_s;
        float om_b = aoba_omega_clump_f(lc_p, kdb0, mu_s, g_mu, l_crown_min);
        float k_db_c = om_b * kdb0;
        float mu_d = clamp(0.55f * mu_bar, 0.25f, 0.90f);
        float k_d0 = 1.0f / mu_bar;
        float om_d = aoba_omega_clump_f(lc_p, k_d0, mu_d, k_d0 * mu_d, l_crown_min);
        float f_sv = aoba_sunlit_sw_frac_f(sw1d, sw1f, lc_p, k_db_c, om_d, mu_bar, leaf_sv, kd_unscat);
        float f_sn = aoba_sunlit_sw_frac_f(sw2d, sw2f, lc_p, k_db_c, om_d, mu_bar, leaf_sn, kd_unscat);
        sw_abs_sun = f_sv * sw_can_v + f_sn * sw_can_n;
    }
    float sw_abs_sh = has_sh ? ((sw_can_v + sw_can_n) - sw_abs_sun) : 0.0f;
    float sw_abs_gnd = sw_abs - sw_abs_sun - sw_abs_sh;

    float wc_cap = wc_max_lai * lai_exp;
    float f_wet = has_veg
        ? clamp(pow(max(w_can, 0.0f) / max(wc_cap, 1.0e-4f), 2.0f / 3.0f), 0.0f, f_wet_max)
        : 0.0f;

    float sat_top = clamp((wl0 + wi0) / por_eff, 0.01f, 1.0f);
    float psi_top = psi_eff * pow(sat_top, -b_eff);
    float h_soil_base = exp(clamp(psi_top * gravity / (r_v * ts0), -10.0f, 0.0f));

    float th_liq_top = clamp(wl0, 0.0f, por_eff);
    float d_sl = dsl_dmax_m * clamp((th_init_eff - th_liq_top) * inv_dth_eff, 0.0f, 1.0f);
    float d_vap = 2.12e-5f * pow(ts0 / t_frz, 1.75f);
    float r_soil = d_sl / (d_vap * tau_eff);

    float k_top = kap_dry_eff * (1.0f + 5.5f * tanh((wl0 + wi0) * 4.0f)) + 0.8f * wi0;
    float r_sn_th = a_sn * (0.5f * min(swe / rho_snow, 1.0f) / k_therm_sn);
    float g_cond_coeff = 1.0f / (dz_top_half / k_top + r_sn_th);

    float beta_rsl = clamp(sqrt(0.003f + 0.15f * lai_pos), 0.12f, 0.30f);
    float alpha_u_half = 0.5f * clamp(0.20f / (2.0f * beta_rsl * beta_rsl), 0.30f, 1.20f);
    float t_air_sfc = theta_1 * exner_s;
    bool has_snow = (swe > 1.0e-3f);
    float lw_refl_c = 1.0f + (1.0f - f_veg_rad) * (1.0f - eps_g);
    float lw_emit_c = 2.0f - f_veg_rad * (1.0f - eps_g);

    float c_can_tot = has_veg ? (4200.0f * lai_exp + 5500.0f * h_exp) : 0.0f;
    float c_sun_dt = has_sun ? (f_sun_area * c_can_tot * inv_dt_s) : 0.0f;
    float c_sh_dt  = has_sh  ? (f_sh_area  * c_can_tot * inv_dt_s) : 0.0f;
    float flags_pb = (has_veg ? 1.0f : 0.0f) + (has_sun ? 2.0f : 0.0f) + (has_sh ? 4.0f : 0.0f);
    float flags_jc = flags_pb + (has_snow ? 8.0f : 0.0f) + (is_ice_l ? 16.0f : 0.0f);

    out30[0u * n + i]  = sw_abs;
    out30[1u * n + i]  = exner_s;
    out30[2u * n + i]  = theta_1;
    out30[3u * n + i]  = theta_v1;
    out30[4u * n + i]  = rho_sfc;
    out30[5u * n + i]  = cp_air;
    out30[6u * n + i]  = d_land;
    out30[7u * n + i]  = z0m_terr;
    out30[8u * n + i]  = z0h_terr;
    out30[9u * n + i]  = rsl_depth;
    out30[10u * n + i] = f_veg_rad;
    out30[11u * n + i] = f_sun_area;
    out30[12u * n + i] = f_sh_area;
    out30[13u * n + i] = sw_abs_sun;
    out30[14u * n + i] = sw_abs_sh;
    out30[15u * n + i] = sw_abs_gnd;
    out30[16u * n + i] = wc_cap;
    out30[17u * n + i] = f_wet;
    out30[18u * n + i] = h_soil_base;
    out30[19u * n + i] = r_soil;
    out30[20u * n + i] = g_cond_coeff;
    out30[21u * n + i] = beta_rsl;
    out30[22u * n + i] = alpha_u_half;
    out30[23u * n + i] = t_air_sfc;
    out30[24u * n + i] = lw_refl_c;
    out30[25u * n + i] = lw_emit_c;
    out30[26u * n + i] = c_sun_dt;
    out30[27u * n + i] = c_sh_dt;
    out30[28u * n + i] = flags_pb;
    out30[29u * n + i] = flags_jc;
}

// 7. Fused Terrestrial Post-Newton Fluxes, Canopy Interception & Snowpack (`_land_post_newton_core`)
kernel void surface_land_post_newton_elem(
    device const float* pb_out        [[buffer(0)]],   // [13, N]
    device const float* jac_out       [[buffer(1)]],   // [33, N]
    device const float* jac_const     [[buffer(2)]],   // [25, N]
    device const float* t_sun_cur_in  [[buffer(3)]],
    device const float* t_sh_cur_in   [[buffer(4)]],
    device const float* sw_abs_in     [[buffer(5)]],
    device const float* lai_exp_in    [[buffer(6)]],
    device const float* wc_cap_in     [[buffer(7)]],
    device const float* w_avail_in    [[buffer(8)]],
    device const float* s_root_in     [[buffer(9)]],
    device const float* wstress_in    [[buffer(10)]],
    device const float* swe_in        [[buffer(11)]],
    device const float* swe_max_in    [[buffer(12)]],
    device const float* sn_age_in     [[buffer(13)]],
    device const float* w_liq0_in     [[buffer(14)]],
    device const float* pr_in         [[buffer(15)]],
    device const float* precip_snow_in[[buffer(16)]],
    device const float* flags_ti_in   [[buffer(17)]],  // is_terr + 2 * is_ice + 4 * dynamic_icesheet_active
    device const float* c_buf         [[buffer(18)]],  // [12] constants
    device float* out20               [[buffer(19)]],  // [20, N]
    constant ulong4& u_dim            [[buffer(20)]],  // [N, has_sn_can, 0, 0]
    constant float4& f_p0             [[buffer(21)]],  // [dt, 0, 0, 0]
    device const float* w_sn_can_in   [[buffer(22)]],  // [N]
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;
    bool has_sn_can = (u_dim.y != 0u);
    float dt = f_p0.x;
    float inv_dt = 1.0f / dt;

    float eps_g       = c_buf[0];
    float sig         = c_buf[1];
    float t_frz       = c_buf[2];
    float l_v0        = c_buf[3];
    float l_s0        = c_buf[4];
    float l_f0        = c_buf[5];
    float rho_water   = c_buf[6];
    float dz0         = c_buf[7];
    float alpha_int   = c_buf[8];
    float swe_glac    = c_buf[9];
    float tau_sn_age  = c_buf[10];

    // Unpack from existing packed GPU buffers
    float ga_land  = pb_out[0u * n + i];
    float qsat_sun = pb_out[4u * n + i];
    float dq_sun   = pb_out[5u * n + i];
    float qsat_sh  = pb_out[6u * n + i];
    float dq_sh    = pb_out[7u * n + i];
    float qsat_gnd = pb_out[8u * n + i];
    float dq_gnd   = pb_out[9u * n + i];

    float t_sun_new  = jac_out[0u * n + i];
    float t_sh_new   = jac_out[1u * n + i];
    float t_gnd_new  = jac_out[2u * n + i];
    float t_gnd_fin  = jac_out[3u * n + i];
    float dt2_fin    = jac_out[7u * n + i];
    float q_melt_av  = jac_out[8u * n + i];
    float q_af       = jac_out[9u * n + i];
    float wh_0       = jac_out[10u * n + i];
    float wh_1       = jac_out[11u * n + i];
    float wh_2       = jac_out[12u * n + i];
    float ww_0       = jac_out[13u * n + i];
    float ww_1       = jac_out[14u * n + i];
    float ww_2       = jac_out[15u * n + i];
    float gh_0       = jac_out[16u * n + i];
    float gh_1       = jac_out[17u * n + i];
    float gh_2       = jac_out[18u * n + i];
    float rho_cp     = jac_out[19u * n + i];
    float h_0        = jac_out[20u * n + i];
    float h_1        = jac_out[21u * n + i];
    float h_2        = jac_out[22u * n + i];
    float g_tr_sun   = jac_out[23u * n + i];
    float g_tr_sh    = jac_out[24u * n + i];
    float g_in_sun   = jac_out[25u * n + i];
    float g_in_sh    = jac_out[26u * n + i];
    float g_soil_sf  = jac_out[27u * n + i];
    float g_sn_subl  = jac_out[28u * n + i];
    float h_soil     = jac_out[29u * n + i];
    bool dry_cap     = (jac_out[30u * n + i] > 0.5f);
    float dhq_gnd    = jac_out[31u * n + i];
    float j22_s      = jac_out[32u * n + i];

    float t_soil0    = jac_const[0u * n + i];
    float qv_1       = jac_const[2u * n + i];
    float a_sn       = jac_const[5u * n + i];
    float w_can      = jac_const[7u * n + i];
    float rho_sfc    = jac_const[8u * n + i];
    float f_veg_rad  = jac_const[10u * n + i];
    float f_sun_area = jac_const[11u * n + i];
    float f_sh_area  = jac_const[12u * n + i];
    float lw_refl_c  = jac_const[13u * n + i];
    float lw_down    = jac_const[18u * n + i];
    int jflg         = int(jac_const[20u * n + i] + 0.5f);
    float t_sun_t0   = jac_const[21u * n + i];
    float t_sh_t0    = jac_const[22u * n + i];
    float c_sun_dt   = jac_const[23u * n + i];
    float c_sh_dt    = jac_const[24u * n + i];

    bool has_veg  = (jflg & 1) != 0;
    bool has_sun  = (jflg & 2) != 0;
    bool has_sh   = (jflg & 4) != 0;
    bool has_snow = (jflg & 8) != 0;
    int ti_flg    = int(flags_ti_in[i] + 0.5f);
    bool is_terr  = (ti_flg & 1) != 0;
    bool is_ice   = (ti_flg & 2) != 0;
    bool dyn_ice  = (ti_flg & 4) != 0;

    float t_sun_fin = has_sun ? t_sun_new : (has_sh ? t_sh_new : t_gnd_fin);
    float t_sh_fin  = has_sh  ? t_sh_new  : (has_sun ? t_sun_new : t_gnd_fin);
    float dt0_fin = t_sun_fin - t_sun_cur_in[i];
    float dt1_fin = t_sh_fin  - t_sh_cur_in[i];

    float dt_af_fin = wh_0 * dt0_fin + wh_1 * dt1_fin + wh_2 * dt2_fin;
    float dq_af_fin = ww_0 * dq_sun * dt0_fin + ww_1 * dq_sh * dt1_fin + ww_2 * dhq_gnd * dt2_fin;

    float shf_0 = h_0 + rho_cp * gh_0 * (dt0_fin - dt_af_fin);
    float shf_1 = h_1 + rho_cp * gh_1 * (dt1_fin - dt_af_fin);
    float shf_2 = has_veg ? (h_2 + rho_cp * gh_2 * (dt2_fin - dt_af_fin)) : (h_2 + rho_cp * ga_land * dt2_fin);
    float shf_l = shf_0 + shf_1 + shf_2;

    float q_af_fin = q_af + dq_af_fin;
    float dq0_fin = (qsat_sun + dq_sun * dt0_fin) - q_af_fin;
    float dq1_fin = (qsat_sh  + dq_sh  * dt1_fin) - q_af_fin;
    float dq2_soil = dry_cap ? 0.0f : (h_soil * (qsat_gnd + dq_gnd * dt2_fin) - q_af_fin);
    float dq2_snow = (qsat_gnd + dq_gnd * dt2_fin) - q_af_fin;

    float e_tr_raw = rho_sfc * (g_tr_sun * dq0_fin + g_tr_sh * dq1_fin);
    float e_in_raw = rho_sfc * (g_in_sun * dq0_fin + g_in_sh * dq1_fin);
    float e_so_raw = rho_sfc * g_soil_sf * dq2_soil;
    float e_sn_raw = rho_sfc * g_sn_subl * dq2_snow;

    float e_in_pos = max(e_in_raw, 0.0f);
    float e_tr_pos = max(e_tr_raw, 0.0f);
    float e_so_pos = max(e_so_raw, 0.0f);
    float e_sn_pos = max(e_sn_raw, 0.0f);
    float dew_leaf_neg = min(e_in_raw, 0.0f) + min(e_tr_raw, 0.0f);
    float dew_gnd_neg  = min(e_so_raw, 0.0f) + min(e_sn_raw, 0.0f);
    float dew_raw_tot  = dew_leaf_neg + dew_gnd_neg;
    float dew_cap      = -rho_sfc * ga_land * qv_1;
    float dew_scale    = (dew_raw_tot < dew_cap - 1.0e-12f) ? (dew_cap / min(dew_raw_tot, -1.0e-12f)) : 1.0f;
    float dew_leaf_act = dew_leaf_neg * dew_scale;
    float dew_gnd_act  = dew_gnd_neg  * dew_scale;
    float dew_neg      = dew_leaf_act + dew_gnd_act;

    bool is_frost_gnd  = has_snow || (t_gnd_fin <= t_frz) || is_ice;
    float dew_frost_g  = is_frost_gnd ? (-dew_gnd_act) : 0.0f;
    float dew_liq_g    = is_frost_gnd ? 0.0f : (-dew_gnd_act);

    float l_vap_inter = (t_sun_fin < t_frz) ? l_s0 : l_v0;
    float e_inter = is_terr ? min(e_in_pos, w_can * inv_dt) : e_in_pos;
    float w_sn_can = has_sn_can ? max(w_sn_can_in[i], 0.0f) : 0.0f;
    float e_sn_can = (has_sn_can && has_veg && !is_ice) ? min(max(e_in_pos - e_inter, 0.0f), w_sn_can * inv_dt) : 0.0f;

    float f_veg_r_s = has_veg ? f_veg_rad : 0.0f;
    float lai_vasc = -log(max(1.0f - f_veg_r_s, 0.002f));
    float sw_max_rate = (1.05f / 3600.0f) * wstress_in[i] * (0.60f + 0.35f * clamp(lai_vasc, 0.0f, 6.2f));
    float e_trans = min(e_tr_pos, sw_max_rate);
    if (is_terr) e_trans = min(e_trans, w_avail_in[i] * inv_dt);

    float swe_v = swe_in[i];
    float e_snow = is_terr ? min(e_sn_pos, swe_v * inv_dt) : e_sn_pos;
    float max_soil_e = rho_water * dz0 * max(w_liq0_in[i] - 0.02f, 0.0f) * inv_dt;
    float e_soil = is_terr ? min(e_so_pos, max_soil_e) : e_so_pos;

    shf_l += l_vap_inter * (e_in_pos - e_inter)
        - l_s0 * e_sn_can
        + l_v0 * ((e_tr_pos - e_trans) + (e_so_pos - e_soil))
        + l_s0 * (e_sn_pos - e_snow);

    float evap_l = e_inter + e_sn_can + e_trans + e_snow + e_soil + dew_neg;
    float lhf_l = l_vap_inter * (e_inter + dew_leaf_act) + l_s0 * e_sn_can + l_v0 * (e_trans + e_soil - dew_liq_g) + l_s0 * (e_snow - dew_frost_g);

    float tg2 = t_gnd_fin * t_gnd_fin; float tg4 = tg2 * tg2;
    float ts2 = t_sun_fin * t_sun_fin; float ts4 = ts2 * ts2;
    float th2 = t_sh_fin  * t_sh_fin;  float th4 = th2 * th2;
    float lw_emit = (1.0f - f_veg_rad) * eps_g * sig * tg4
        + f_veg_rad * lw_refl_c * sig * (f_sun_area * ts4 + f_sh_area * th4);
    float om_fv = 1.0f - f_veg_rad;
    float emiss_eff = 1.0f - (om_fv * om_fv) * (1.0f - eps_g);
    float lw_up_l = (1.0f - emiss_eff) * lw_down + lw_emit;
    float t_skin_fin = pow(max(lw_emit / (emiss_eff * sig), 1.0e4f), 0.25f);
    float s_can = has_veg ? (c_sun_dt * (t_sun_fin - t_sun_t0) + c_sh_dt * (t_sh_fin - t_sh_t0)) : 0.0f;

    float pr = pr_in[i];
    float ps = precip_snow_in[i];
    float f_int = clamp(alpha_int * tanh(lai_exp_in[i]), 0.0f, 1.0f);
    float wc_mid = w_can + dt * (f_int * pr - e_inter - dew_leaf_act);
    float drip = max(wc_mid - wc_cap_in[i], 0.0f) * inv_dt;
    float wc_next = max(wc_mid - drip * dt, 0.0f);
    float rain_thru = (1.0f - f_int) * pr + drip;

    float w_sn_cap = 4.0f * max(lai_exp_in[i], 0.0f);
    float f_int_sn = has_veg ? f_int : 0.0f;
    float w_sn_mid = max(w_sn_can + dt * (f_int_sn * ps - e_sn_can), 0.0f);
    float w_sn_over = max(w_sn_mid - w_sn_cap, 0.0f);
    float w_sn_rem = w_sn_mid - w_sn_over;
    float tau_unl = (t_sun_fin > (t_frz - 2.0f)) ? (2.0f * 86400.0f) : (14.0f * 86400.0f);
    float x_unl = dt / tau_unl;
    float unl_frac = (x_unl < 1.0e-3f) ? (x_unl * (1.0f - 0.5f * x_unl)) : (1.0f - exp(-x_unl));
    float w_sn_unl = w_sn_rem * unl_frac;
    float w_sn_next = has_sn_can ? max(w_sn_rem - w_sn_unl, 0.0f) : 0.0f;
    float snow_thru = has_sn_can ? ((1.0f - f_int_sn) * ps + (w_sn_over + w_sn_unl) * inv_dt) : ps;

    float swe_mid = max(swe_v + dt * (snow_thru + dew_frost_g - e_snow), 0.0f);
    float melt_rate = min(q_melt_av / l_f0, swe_mid * inv_dt);
    float warm_melt = ((!is_ice) && (t_soil0 > t_frz + 1.0f) && (swe_mid < 2.0f)) ? (swe_mid * inv_dt) : 0.0f;
    float melt_tot = min(melt_rate + warm_melt, swe_mid * inv_dt);
    float q_after_snow_melt = max(q_melt_av - l_f0 * melt_rate, 0.0f);
    float bare_melt_pot = is_ice ? (q_after_snow_melt / l_f0) : 0.0f;
    float g_into_soil = sw_abs_in[i] + lw_down - lw_up_l - shf_l - lhf_l - l_f0 * (melt_tot + bare_melt_pot) - s_can;
    float swe_after = max(swe_mid - melt_tot * dt, 0.0f);

    float x_calv = clamp(dt / (60.0f * 86400.0f), 0.0f, 10.0f);
    float f_calv = (x_calv < 1.0e-3f) ? (x_calv * (1.0f - 0.5f * x_calv)) : (1.0f - exp(-x_calv));
    float glac_runoff = (is_ice && dyn_ice) ? 0.0f : ((max(swe_after - swe_glac, 0.0f) * f_calv) * inv_dt);
    float swe_next = (is_ice && dyn_ice) ? swe_after : (swe_after - glac_runoff * dt);
    float smb_ice = is_terr ? (snow_thru + dew_frost_g - e_snow - melt_tot - bare_melt_pot) : 0.0f;

    float swe_max_next = (swe_next <= 1.0e-2f) ? 0.0f : max(swe_max_in[i], swe_next);
    float t_sn = min(t_skin_fin, t_frz);
    float f_age = exp(5000.0f * (1.0f / t_frz - 1.0f / max(t_sn, 200.0f)));
    float f2 = f_age * f_age; float f4 = f2 * f2; float f10 = f4 * f4 * f2;
    float r_dirt = is_ice ? 0.0f : 0.30f;
    float age_inc = (f_age + f10 + r_dirt) * (dt / tau_sn_age);
    float fresh_ref = clamp(snow_thru * dt * 0.1f, 0.0f, 1.0f);
    float sn_age_next = (swe_next <= 1.0e-3f) ? 0.0f : ((1.0f - fresh_ref) * (sn_age_in[i] + age_inc));
    float dew_ground = dew_liq_g;
    (void)t_gnd_new;
    (void)j22_s;

    out20[0u * n + i]  = t_sun_fin;
    out20[1u * n + i]  = t_sh_fin;
    out20[2u * n + i]  = t_skin_fin;
    out20[3u * n + i]  = shf_l;
    out20[4u * n + i]  = lhf_l;
    out20[5u * n + i]  = evap_l;
    out20[6u * n + i]  = e_soil;
    out20[7u * n + i]  = e_trans;
    out20[8u * n + i]  = g_into_soil;
    out20[9u * n + i]  = wc_next;
    out20[10u * n + i] = rain_thru;
    out20[11u * n + i] = melt_tot;
    out20[12u * n + i] = dew_ground;
    out20[13u * n + i] = glac_runoff;
    out20[14u * n + i] = swe_next;
    out20[15u * n + i] = smb_ice;
    out20[16u * n + i] = swe_max_next;
    out20[17u * n + i] = sn_age_next;
    out20[18u * n + i] = emiss_eff;
    out20[19u * n + i] = w_sn_next;
}

// 8. Fused 5-Layer Root-Zone Plant-Available Water & Uptake Weights (`compute_root_zone_weights_and_water`)
kernel void root_zone_water_5layer_col(
    device const float* w_liq         [[buffer(0)]],   // [5, N]
    device const float* s_root_cap    [[buffer(1)]],   // [N]
    device const float* c_buf         [[buffer(2)]],   // [17]: dz[5], z_top[5], z_tot, theta_wp, dtheta_paw, rho_water, por, b_clapp, abs_psi_sat
    device float* w_avail_out         [[buffer(3)]],   // [N]
    device float* w_up_out            [[buffer(4)]],   // [5, N]
    device float* alpha_out           [[buffer(5)]],   // [5, N]
    constant ulong4& u_dim            [[buffer(6)]],   // [N, flags(1=org,2=tex), 0, 0]
    device const float* f_org_in      [[buffer(7)]],   // [5, N]
    device const float* soil_tex_5l   [[buffer(8)]],   // [10, N]: sand[0..4], clay[0..4]
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;
    bool has_org = ((uint(u_dim.y) & 1u) != 0u);
    bool has_tex = ((uint(u_dim.y) & 2u) != 0u);

    float z_tot = c_buf[10];
    float theta_wp = c_buf[11];
    float dtheta_paw = c_buf[12];
    float rho_w = c_buf[13];
    float theta_wp_k[5];
    float dtheta_paw_eff = dtheta_paw;
    if (has_org || has_tex) {
        float por = c_buf[14];
        float b_cl = c_buf[15];
        float psi_abs = c_buf[16];
        float ln10 = 2.30258509f;
        float paw_num = 0.0f;
        for (uint k = 0u; k < 5u; ++k) {
            float por_m = por;
            float b_m = b_cl;
            float psi_abs_k = psi_abs;
            if (has_tex) {
                float fs = clamp(soil_tex_5l[k * n + i], 0.01f, 0.97f);
                float fc = clamp(soil_tex_5l[(5u + k) * n + i], 0.01f, 0.97f);
                float tot_sc = fs + fc;
                if (tot_sc > 0.98f) {
                    float sc_f = 0.98f / tot_sc;
                    fs *= sc_f;
                    fc *= sc_f;
                }
                por_m = clamp(0.489f - 0.126f * fs, 0.32f, 0.55f);
                b_m = clamp(2.91f + 11.5f * fc, 2.5f, 14.0f);
                psi_abs_k = 0.01f * exp((1.88f - 1.31f * fs) * ln10);
            }
            float fo = has_org ? clamp(f_org_in[k * n + i], 0.0f, 0.85f) : 0.0f;
            float por_k = (1.0f - fo) * por_m + fo * 0.90f;
            float b_k = (1.0f - fo) * b_m + fo * 2.7f;
            float inv_bk = 1.0f / b_k;
            float fc_k = por_k * pow(psi_abs_k / 3.3f, inv_bk);
            float wp_k = por_k * pow(psi_abs_k / 250.0f, inv_bk);
            theta_wp_k[k] = wp_k;
            paw_num += c_buf[k] * (fc_k - wp_k);
        }
        dtheta_paw_eff = max(paw_num / max(z_tot, 1.0e-6f), 0.05f);
    } else {
        for (uint k = 0u; k < 5u; ++k) {
            theta_wp_k[k] = theta_wp;
        }
    }

    float z_root = clamp(max(s_root_cap[i], 20.0f) / (rho_w * dtheta_paw_eff), 0.15f, z_tot);
    float avail[5];
    float alpha[5];
    float rdw[5];
    float w_avail = 0.0f;
    float rdw_sum = 0.0f;
    for (uint k = 0u; k < 5u; ++k) {
        float dzk = c_buf[k];
        float ztk = c_buf[5u + k];
        float ak = clamp((z_root - ztk) / dzk, 0.0f, 1.0f);
        float avk = rho_w * dzk * ak * max(w_liq[k * n + i] - theta_wp_k[k], 0.0f);
        alpha[k] = ak;
        avail[k] = avk;
        rdw[k] = ak * dzk;
        w_avail += avk;
        rdw_sum += ak * dzk;
    }
    w_avail_out[i] = w_avail;
    float inv_av = 1.0f / max(w_avail, 1.0e-6f);
    float inv_rdw = 1.0f / max(rdw_sum, 1.0e-6f);
    bool use_av = (w_avail > 1.0e-6f);
    for (uint k = 0u; k < 5u; ++k) {
        alpha_out[k * n + i] = alpha[k];
        w_up_out[k * n + i] = use_av ? (avail[k] * inv_av) : (rdw[k] * inv_rdw);
    }
}

// 9. Fused 5-Layer Implicit Richards Soil Hydrology (`step_multilayer_soil_hydrology`)
kernel void soil_hydro_5layer_col(
    device const float* w_liq_in      [[buffer(0)]],   // [5, N]
    device const float* w_ice_in      [[buffer(1)]],   // [5, N]
    device const float* rain_thru_in  [[buffer(2)]],   // [N]
    device const float* melt_tot_in   [[buffer(3)]],   // [N]
    device const float* e_soil_in     [[buffer(4)]],   // [N]
    device const float* e_trans_in    [[buffer(5)]],   // [N]
    device const float* dew_gnd_in    [[buffer(6)]],   // [N]
    device const float* s_root_in     [[buffer(7)]],   // [N]
    device const float* is_ice_in     [[buffer(8)]],   // [N]
    device const float* c_buf         [[buffer(9)]],   // [23]: dz[5], z_top[5], dz_int[4], z_tot, por, psi_s, b, k_sat, omega, rho_w, theta_wp, dtheta_paw
    device float* w_liq_out           [[buffer(10)]],  // [5, N]
    device float* sfc_runoff_out      [[buffer(11)]],  // [N]
    device float* sub_runoff_out      [[buffer(12)]],  // [N]
    constant ulong4& u_dim            [[buffer(13)]],  // [N, flags(1=aq,2=org,4=tex), 0, 0]
    constant float4& f_p0             [[buffer(14)]],  // [dt, w_aq_max, tau_bf, f_org_max]
    device const float* w_aq_in       [[buffer(15)]],  // [N]
    device const float* f_org_in      [[buffer(16)]],  // [5, N]
    device float* w_aq_out            [[buffer(17)]],  // [N]
    device const float* soil_tex_5l   [[buffer(18)]],  // [10, N]: sand[0..4], clay[0..4]
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;
    bool has_aq = ((uint(u_dim.y) & 1u) != 0u);
    bool has_org = ((uint(u_dim.y) & 2u) != 0u);
    bool has_tex = ((uint(u_dim.y) & 4u) != 0u);
    float dt = f_p0.x;
    float w_aq_max = f_p0.y;
    float tau_bf = f_p0.z;
    float inv_dt = 1.0f / dt;

    float dz[5];
    float z_top[5];
    float dz_int[4];
    for (uint k = 0u; k < 5u; ++k) {
        dz[k] = c_buf[k];
        z_top[k] = c_buf[5u + k];
    }
    for (uint k = 0u; k < 4u; ++k) {
        dz_int[k] = c_buf[10u + k];
    }
    float z_tot      = c_buf[14];
    float por        = c_buf[15];
    float psi_sat    = c_buf[16];
    float b_clapp    = c_buf[17];
    float k_sat      = c_buf[18];
    float ice_omega  = c_buf[19];
    float rho_w      = c_buf[20];
    float theta_wp   = c_buf[21];
    float dtheta_paw = c_buf[22];

    bool is_ice = (is_ice_in[i] > 0.5f);
    float exp_k = 2.0f * b_clapp + 3.0f;
    float s_min = 0.02f;

    float wl_orig[5];
    float wl[5];
    float wi[5];
    float por_k[5];
    float b_k[5];
    float psi_sat_k[5];
    float ksat_k[5];
    float th_max[5];
    float f_ice[5];
    float s_eff[5];
    float th_safe[5];
    float psi[5];
    float dpsi_dth[5];

    float ln10 = 2.30258509f;
    float log_k_ratio = log(1.0e-4f / max(k_sat, 1.0e-9f));
    for (uint k = 0u; k < 5u; ++k) {
        float por_m = por;
        float b_m = b_clapp;
        float psi_m = psi_sat;
        float ks_m = k_sat;
        if (has_tex) {
            float fs = clamp(soil_tex_5l[k * n + i], 0.01f, 0.97f);
            float fc = clamp(soil_tex_5l[(5u + k) * n + i], 0.01f, 0.97f);
            float tot_sc = fs + fc;
            if (tot_sc > 0.98f) {
                float sc_f = 0.98f / tot_sc;
                fs *= sc_f;
                fc *= sc_f;
            }
            por_m = clamp(0.489f - 0.126f * fs, 0.32f, 0.55f);
            b_m = clamp(2.91f + 11.5f * fc, 2.5f, 14.0f);
            psi_m = -0.01f * exp((1.88f - 1.31f * fs) * ln10);
            ks_m = 7.0556e-6f * exp((-0.884f + 1.53f * fs) * ln10);
        }
        float fo = has_org ? clamp(f_org_in[k * n + i], 0.0f, 0.85f) : 0.0f;
        por_k[k] = (1.0f - fo) * por_m + fo * 0.90f;
        b_k[k] = (1.0f - fo) * b_m + fo * 2.7f;
        psi_sat_k[k] = psi_m;
        ksat_k[k] = has_tex ? (ks_m * exp(fo * log(1.0e-4f / max(ks_m, 1.0e-9f)))) : (k_sat * exp(fo * log_k_ratio));
        float wlo = w_liq_in[k * n + i];
        wl_orig[k] = wlo;
        wl[k] = max(wlo, 0.0f);
        wi[k] = max(w_ice_in[k * n + i], 0.0f);
        th_max[k] = max(por_k[k] - wi[k], 0.0f);
        float ice_frac = clamp(wi[k] / por_k[k], 0.0f, 1.0f);
        f_ice[k] = pow(10.0f, -ice_omega * ice_frac);
        s_eff[k] = clamp(wl[k] / por_k[k], s_min, 1.0f);
        th_safe[k] = max(wl[k], s_min * por_k[k]);
        psi[k] = max(psi_sat_k[k] * pow(s_eff[k], -b_k[k]), -1.0e5f);
        dpsi_dth[k] = min(-b_k[k] * psi[k] / th_safe[k], 1.0e6f);
    }

    // Inline root-zone depth & weights (compute before interface percolation so alpha_rk drives macropores)
    float theta_wp_k[5];
    float s_fc_k[5];
    float dtheta_paw_eff = dtheta_paw;
    float fc_4 = 0.0f;
    if (has_org || has_tex) {
        float paw_num = 0.0f;
        for (uint k = 0u; k < 5u; ++k) {
            float psi_abs_k = fabs(psi_sat_k[k]);
            float inv_bk = 1.0f / b_k[k];
            float s_fck = pow(psi_abs_k / 3.3f, inv_bk);
            s_fc_k[k] = s_fck;
            float fc_k = por_k[k] * s_fck;
            float wp_k = por_k[k] * pow(psi_abs_k / 250.0f, inv_bk);
            theta_wp_k[k] = wp_k;
            paw_num += dz[k] * (fc_k - wp_k);
            fc_4 = fc_k;
        }
        dtheta_paw_eff = max(paw_num / max(z_tot, 1.0e-6f), 0.05f);
    } else {
        float s_fc_const = pow(fabs(psi_sat) / 3.3f, 1.0f / b_clapp);
        fc_4 = por * s_fc_const;
        for (uint k = 0u; k < 5u; ++k) {
            s_fc_k[k] = s_fc_const;
            theta_wp_k[k] = theta_wp;
        }
    }
    float z_root = clamp(max(s_root_in[i], 20.0f) / (rho_w * dtheta_paw_eff), 0.15f, z_tot);
    float alpha_rk[5];
    for (uint k = 0u; k < 5u; ++k) {
        alpha_rk[k] = clamp((z_root - z_top[k]) / dz[k], 0.0f, 1.0f);
    }
    float alpha_root_bot = alpha_rk[4];

    float k_int[4];
    float q_int[4];
    float a_int[4];
    float c_int[4];
    for (uint k = 0u; k < 4u; ++k) {
        float s_up = s_eff[k];
        float s_dn = s_eff[k + 1u];
        float s_mid = (s_up > s_dn) ? (0.75f * s_up + 0.25f * s_dn) : (0.50f * (s_up + s_dn));
        float f_mac_k = 1.0f + 3.5f * alpha_rk[k + 1u] * clamp((s_up - s_fc_k[k]) / max(1.0f - s_fc_k[k], 0.05f), 0.0f, 1.0f);
        float fi_mid = min(f_ice[k], f_ice[k + 1u]);
        float ks_mid = 0.5f * (ksat_k[k] + ksat_k[k + 1u]);
        float exp_mid = 2.0f * 0.5f * (b_k[k] + b_k[k + 1u]) + 3.0f;
        k_int[k] = fi_mid * ks_mid * f_mac_k * pow(s_mid, exp_mid);
        q_int[k] = k_int[k] * (1.0f + (psi[k] - psi[k + 1u]) / dz_int[k]);
        float k_dz = k_int[k] / dz_int[k];
        a_int[k] = k_dz * dpsi_dth[k];
        c_int[k] = k_dz * dpsi_dth[k + 1u];
    }

    float exp_bot = 2.0f * b_k[4] + 3.0f;
    float k_bot = f_ice[4] * ksat_k[4] * pow(s_eff[4], exp_bot);
    float dk_bot_dth = exp_bot * k_bot / th_safe[4];

    // AOBA Formulation Eq. (7.36): column-wetness (0.60 m top 3 layers + water-table) TOPMODEL f_sat
    // and root-channel macropore conductivity enhancement.
    float q_liq_in = max(rain_thru_in[i] + melt_tot_in[i] + dew_gnd_in[i], 0.0f);
    float num_top3 = dz[0] * (wl[0] + wi[0]) + dz[1] * (wl[1] + wi[1]) + dz[2] * (wl[2] + wi[2]);
    float den_top3 = dz[0] * por_k[0] + dz[1] * por_k[1] + dz[2] * por_k[2];
    float s_top3 = clamp(num_top3 / max(den_top3, 1.0e-4f), 0.0f, 1.0f);
    float s2 = s_top3 * s_top3;
    float s4 = s2 * s2;
    float f_aq = has_aq ? clamp(max(w_aq_in[i], 0.0f) / max(w_aq_max, 1.0f), 0.0f, 1.0f) : 0.0f;
    float f_sat_wet = has_aq ? (0.70f * s4 + 0.30f * f_aq * f_aq) : s4;
    float f_imp = 1.0f - f_ice[0];
    float f_sat = f_imp + (1.0f - f_imp) * f_sat_wet;
    float fo_top = has_org ? clamp(f_org_in[i], 0.0f, 0.85f) : 0.0f;
    float f_macro = (1.0f + 3.5f * clamp((z_root - 0.18f) / 1.8f, 0.0f, 1.0f)) * (1.0f + 0.6f * fo_top);
    float q_infil_cap = rho_w * f_ice[0] * (ksat_k[0] * f_macro) * clamp(
        1.0f + (psi_sat_k[0] - psi[0]) / (0.5f * dz[0]), 1.0f, 1.0e4f
    );
    float q_infil = is_ice ? 0.0f : min((1.0f - f_sat) * q_liq_in, q_infil_cap);
    float sfc_runoff_0 = is_ice ? q_liq_in : (q_liq_in - q_infil);

    float e_soil_req_ms = is_ice ? 0.0f : (max(e_soil_in[i], 0.0f) / rho_w);
    float cap_soil_0 = max((wl[0] * dz[0] + q_infil * dt / rho_w) * inv_dt, 0.0f);
    float e_soil_ms = min(e_soil_req_ms, cap_soil_0);

    // Reserve e_soil from layer 0 so soil+root never underflow layer 0
    float avail[5];
    float w_avail = 0.0f;
    for (uint k = 0u; k < 5u; ++k) {
        float av_k = rho_w * dz[k] * alpha_rk[k] * max(wl[k] - theta_wp_k[k], 0.0f);
        if (k == 0u) av_k = max(av_k - e_soil_ms * rho_w * dt, 0.0f);
        avail[k] = av_k;
        w_avail += av_k;
    }
    float e_tr_cap = is_ice ? 0.0f : min(max(e_trans_in[i], 0.0f), w_avail * inv_dt);
    float e_tr_ms = e_tr_cap / rho_w;
    float s_trans[5];
    float inv_av = 1.0f / max(w_avail, 1.0e-6f);
    bool use_av = (w_avail > 1.0e-6f);
    for (uint k = 0u; k < 5u; ++k) {
        float w_up_k = use_av ? (avail[k] * inv_av) : 0.0f;
        s_trans[k] = e_tr_ms * w_up_k;
    }
    float dl[5], diag[5], du[5], rhs[5];
    dl[0] = 0.0f;      du[0] = -c_int[0]; diag[0] = dz[0] * inv_dt + a_int[0];
    dl[1] = -a_int[0]; du[1] = -c_int[1]; diag[1] = dz[1] * inv_dt + a_int[1] + c_int[0];
    dl[2] = -a_int[1]; du[2] = -c_int[2]; diag[2] = dz[2] * inv_dt + a_int[2] + c_int[1];
    dl[3] = -a_int[2]; du[3] = -c_int[3]; diag[3] = dz[3] * inv_dt + a_int[3] + c_int[2];
    dl[4] = -a_int[3]; du[4] = 0.0f;      diag[4] = dz[4] * inv_dt + c_int[3] + dk_bot_dth;

    rhs[0] = (q_infil / rho_w - e_soil_ms) - q_int[0] - s_trans[0];
    rhs[1] = q_int[0] - q_int[1] - s_trans[1];
    rhs[2] = q_int[1] - q_int[2] - s_trans[2];
    rhs[3] = q_int[2] - q_int[3] - s_trans[3];
    rhs[4] = q_int[3] - k_bot    - s_trans[4];

    // 5-layer Thomas solve in registers
    float cs[5], ds[5], dth[5];
    float inv0 = 1.0f / diag[0];
    cs[0] = du[0] * inv0;
    ds[0] = rhs[0] * inv0;
    for (uint k = 1u; k < 5u; ++k) {
        float invk = 1.0f / (diag[k] - dl[k] * cs[k - 1u]);
        cs[k] = (k < 4u) ? (du[k] * invk) : 0.0f;
        ds[k] = (rhs[k] - dl[k] * ds[k - 1u]) * invk;
    }
    dth[4] = ds[4];
    for (int k = 3; k >= 0; --k) {
        dth[k] = ds[k] - cs[k] * dth[k + 1];
    }

    float th[5];
    for (uint k = 0u; k < 5u; ++k) {
        th[k] = wl[k] + dth[k];
    }
    float q_drain_raw = k_bot + dk_bot_dth * dth[4];
    float q_drain_neg = max(-q_drain_raw, 0.0f);
    float q_drain = max(q_drain_raw, 0.0f);
    th[4] -= (dt / dz[4]) * q_drain_neg;

    // Upward saturation-excess cascade
    float excess_mass = 0.0f;
    for (int k = 4; k >= 0; --k) {
        float rdz = rho_w * dz[k];
        float th_k = th[k] + excess_mass / rdz;
        float over = max(th_k - th_max[k], 0.0f);
        th[k] = th_k - over;
        excess_mass = over * rdz;
    }
    sfc_runoff_out[i] = sfc_runoff_0 + excess_mass * inv_dt;

    // Downward non-negativity deficit cascade
    float deficit_mass = 0.0f;
    for (uint k = 0u; k < 5u; ++k) {
        float rdz = rho_w * dz[k];
        float th_k = th[k] - deficit_mass / rdz;
        float under = max(-th_k, 0.0f);
        th[k] = th_k + under;
        deficit_mass = under * rdz;
    }

    float q_drain_mass = rho_w * q_drain * dt;
    float reduce_drain = min(deficit_mass, q_drain_mass);
    q_drain_mass -= reduce_drain;
    float rem_def = max(deficit_mass - reduce_drain, 0.0f);
    for (int k = 4; k >= 0; --k) {
        float rdz = rho_w * dz[k];
        float layer_cap = max(th[k], 0.0f) * rdz;
        float borrow_k = min(rem_def, layer_cap);
        th[k] -= borrow_k / rdz;
        rem_def -= borrow_k;
    }
    sfc_runoff_out[i] = max(sfc_runoff_out[i] - rem_def * inv_dt, 0.0f);
    if (has_aq) {
        float aq0 = clamp(w_aq_in[i], 0.0f, w_aq_max);
        float aq_mid = aq0 + (is_ice ? 0.0f : q_drain_mass);
        float aq_over = max(aq_mid - w_aq_max, 0.0f);
        float aq_cap = aq_mid - aq_over;
        float x_bf = f_ice[4] * (dt / max(tau_bf, 1.0f));
        float bf_frac = (x_bf < 1.0e-3f) ? (x_bf * (1.0f - 0.5f * x_bf)) : (1.0f - exp(-min(x_bf, 20.0f)));
        float bf_mass = aq_cap * bf_frac;
        float aq_after_bf = max(aq_cap - bf_mass, 0.0f);
        float th_tgt_bot = min(fc_4, th_max[4]);
        float m_def_bot = max(th_tgt_bot - th[4], 0.0f) * (rho_w * dz[4]);
        float x_cap = f_ice[4] * (0.15f + 0.85f * alpha_root_bot) * clamp(aq_after_bf / 400.0f, 0.0f, 1.0f) * (dt / 388800.0f);
        float f_cap = (x_cap < 1.0e-3f) ? (x_cap * (1.0f - 0.5f * x_cap)) : (1.0f - exp(-min(x_cap, 20.0f)));
        float m_cap = is_ice ? 0.0f : min(m_def_bot * f_cap, aq_after_bf);
        th[4] += m_cap / (rho_w * dz[4]);
        w_aq_out[i] = is_ice ? 0.0f : max(aq_after_bf - m_cap, 0.0f);
        sub_runoff_out[i] = is_ice ? 0.0f : ((bf_mass + aq_over) * inv_dt);
    } else {
        sub_runoff_out[i] = is_ice ? 0.0f : (q_drain_mass * inv_dt);
    }
    for (uint k = 0u; k < 5u; ++k) {
        w_liq_out[k * n + i] = is_ice ? wl_orig[k] : th[k];
    }
}

// 10. Fused 5-Layer Soil Thermodynamics & Freeze-Thaw Phase Change (`step_multilayer_soil_thermodynamics`)
kernel void soil_thermo_5layer_col(
    device const float* t_soil_in     [[buffer(0)]],   // [5, N]
    device const float* w_liq_in      [[buffer(1)]],   // [5, N]
    device const float* w_ice_in      [[buffer(2)]],   // [5, N]
    device const float* g_gnd_in      [[buffer(3)]],   // [N]
    device const float* c_buf         [[buffer(4)]],   // [13]: dz[5], t_frz, l_f0, rho_w, rho_i, cs_dry, cp_l, cp_i, kappa_dry
    device float* t_final_out         [[buffer(5)]],   // [5, N]
    device float* w_liq_out           [[buffer(6)]],   // [5, N]
    device float* w_ice_out           [[buffer(7)]],   // [5, N]
    constant ulong4& u_dim            [[buffer(8)]],   // [N, flags(1=deep,2=org,4=tex), 0, 0]
    constant float4& f_p0             [[buffer(9)]],   // [dt, dz_deep, c_deep, kappa_deep]
    device const float* t_deep_in     [[buffer(10)]],  // [N]
    device const float* f_org_in      [[buffer(11)]],  // [5, N]
    device float* t_deep_out          [[buffer(12)]],  // [N]
    device const float* soil_tex_5l   [[buffer(13)]],  // [10, N]: sand[0..4], clay[0..4]
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;
    bool has_deep = ((uint(u_dim.y) & 1u) != 0u);
    bool has_org = ((uint(u_dim.y) & 2u) != 0u);
    bool has_tex = ((uint(u_dim.y) & 4u) != 0u);
    float dt = f_p0.x;
    float dz_deep = f_p0.y;
    float c_deep = f_p0.z;
    float kap_deep = f_p0.w;

    float dz[5];
    for (uint k = 0u; k < 5u; ++k) dz[k] = c_buf[k];
    float t0        = c_buf[5];
    float l_f0      = c_buf[6];
    float rho_w     = c_buf[7];
    float rho_i     = c_buf[8];
    float cs_dry    = c_buf[9];
    float cp_l      = c_buf[10];
    float cp_i      = c_buf[11];
    float kappa_dry = c_buf[12];

    float dt_mid[5];
    float kappa[5];
    float cap[5];

    for (uint k = 0u; k < 5u; ++k) {
        float cs_m = cs_dry;
        float kap_m = kappa_dry;
        if (has_tex) {
            float fs = clamp(soil_tex_5l[k * n + i], 0.01f, 0.97f);
            float fc = clamp(soil_tex_5l[(5u + k) * n + i], 0.01f, 0.97f);
            float tot_sc = fs + fc;
            if (tot_sc > 0.98f) {
                float sc_f = 0.98f / tot_sc;
                fs *= sc_f;
                fc *= sc_f;
            }
            float f_silt = max(1.0f - fs - fc, 0.0f);
            float por_m = clamp(0.489f - 0.126f * fs, 0.32f, 0.55f);
            cs_m = (2.128f * fs + 2.385f * fc + 2.25f * f_silt) * 1.0e6f * (1.0f - por_m);
            float rho_d = 2700.0f * (1.0f - por_m);
            float f_joh = (0.135f * rho_d + 64.7f) / (2700.0f - 0.947f * rho_d);
            kap_m = kappa_dry * (f_joh / 0.21298402f) * exp(0.45f * (fs - 0.40f));
        }
        float fo = has_org ? clamp(f_org_in[k * n + i], 0.0f, 0.85f) : 0.0f;
        float cs_dry_k = (1.0f - fo) * cs_m + fo * 0.58e6f;
        float kap_dry_k = (1.0f - fo) * kap_m + fo * 0.05f;
        float mw = rho_w * max(w_liq_in[k * n + i], 0.0f);
        float mi = rho_i * max(w_ice_in[k * n + i], 0.0f);
        float m_tot = mw + mi;
        float c_vol = cs_dry_k + cp_l * mw + cp_i * mi;
        float u_int = c_vol * (t_soil_in[k * n + i] - t0) - l_f0 * mi;
        if (k == 0u) u_int += (dt / dz[0]) * g_gnd_in[i];

        float mi_new = min(max(-u_int / l_f0, 0.0f), m_tot);
        float mw_new = max(m_tot - mi_new, 0.0f);
        float wl_n = mw_new / rho_w;
        float wi_n = mi_new / rho_i;
        w_liq_out[k * n + i] = wl_n;
        w_ice_out[k * n + i] = wi_n;

        float c_vol_new = cs_dry_k + cp_l * mw_new + cp_i * mi_new;
        dt_mid[k] = (u_int + l_f0 * mi_new) / c_vol_new;
        kappa[k] = kap_dry_k * (1.0f + 5.5f * tanh((wl_n + wi_n) * 4.0f)) + 0.8f * wi_n;
        cap[k] = c_vol_new * dz[k];
    }

    float cond_int[4];
    for (uint k = 0u; k < 4u; ++k) {
        float dz_mid = 0.5f * (dz[k + 1u] + dz[k]);
        float k_mid = 0.5f * (kappa[k + 1u] + kappa[k]);
        cond_int[k] = dt * k_mid / dz_mid;
    }

    float dl[5], du[5], diag[5], rhs_th[5];
    for (uint k = 0u; k < 5u; ++k) {
        dl[k] = (k > 0u) ? (-cond_int[k - 1u] / cap[k]) : 0.0f;
        du[k] = (k < 4u) ? (-cond_int[k] / cap[k]) : 0.0f;
        diag[k] = 1.0f - dl[k] - du[k];
        // Increment-form RHS: -L(dt_mid) eliminates ULP stagnation when |cond/cap| << 1
        float f_above = (k > 0u) ? (dl[k] * (dt_mid[k] - dt_mid[k - 1u])) : 0.0f;
        float f_below = (k < 4u) ? (du[k] * (dt_mid[k] - dt_mid[k + 1u])) : 0.0f;
        rhs_th[k] = f_above + f_below;
    }
    float cond_bot_eff = 0.0f;
    float t_deep0 = t0 + dt_mid[4];
    if (has_deep) {
        t_deep0 = t_deep_in[i];
        float k_bot_d = 0.5f * (kappa[4] + kap_deep);
        float cond_bot = dt * k_bot_d / (0.5f * (dz[4] + dz_deep));
        cond_bot_eff = (cond_bot * c_deep) / max(c_deep + cond_bot, 1.0f);
        float du4_deep = -cond_bot_eff / cap[4];
        diag[4] -= du4_deep;
        rhs_th[4] += (-du4_deep) * ((t_deep0 - t0) - dt_mid[4]);
    }

    float cs[5], ds[5], d_dt[5];
    float inv0 = 1.0f / diag[0];
    cs[0] = du[0] * inv0;
    ds[0] = rhs_th[0] * inv0;
    for (uint k = 1u; k < 5u; ++k) {
        float invk = 1.0f / (diag[k] - dl[k] * cs[k - 1u]);
        cs[k] = (k < 4u) ? (du[k] * invk) : 0.0f;
        ds[k] = (rhs_th[k] - dl[k] * ds[k - 1u]) * invk;
    }
    d_dt[4] = ds[4];
    for (int k = 3; k >= 0; --k) {
        d_dt[k] = ds[k] - cs[k] * d_dt[k + 1];
    }
    for (uint k = 0u; k < 5u; ++k) {
        t_final_out[k * n + i] = t0 + dt_mid[k] + d_dt[k];
    }
    if (has_deep) {
        float t4_fin = t0 + dt_mid[4] + d_dt[4];
        t_deep_out[i] = t_deep0 + (cond_bot_eff / max(c_deep, 1.0f)) * (t4_fin - t_deep0);
    }
}

// 11. Fused Ocean/Sea-Ice Pre-Transfer Meteorology & Roughness (`_surface_ocean_pre_transfer_core` + met)
kernel void surface_ocean_pre_transfer_elem(
    device const float* temp_1_in     [[buffer(0)]],
    device const float* qv_1_in       [[buffer(1)]],
    device const float* pres_1_in     [[buffer(2)]],
    device const float* pres_sfc_in   [[buffer(3)]],
    device const float* u_star_in     [[buffer(4)]],
    device const float* f_ice_in      [[buffer(5)]],
    device const float* t_ml_in       [[buffer(6)]],
    device const float* t_si_in       [[buffer(7)]],
    device const float* c_buf         [[buffer(8)]],   // [11]: p_ref, kappa_d, zvir, r_d, cp_d, cp_v, nu_air, gravity, e_triple, t_freeze, eps_water
    device float* out12               [[buffer(9)]],   // [12, N]
    constant ulong4& u_dim            [[buffer(10)]],  // [N, 0, 0, 0]
    uint i [[thread_position_in_grid]])
{
    uint n = uint(u_dim.x);
    if (i >= n) return;

    float p_ref    = c_buf[0];
    float kappa_d  = c_buf[1];
    float zvir     = c_buf[2];
    float r_d      = c_buf[3];
    float cp_d     = c_buf[4];
    float cp_v     = c_buf[5];
    float nu_air   = c_buf[6];
    float gravity  = c_buf[7];
    float e_triple = c_buf[8];
    float t_frz    = c_buf[9];
    float eps_w    = c_buf[10];

    float temp_1 = temp_1_in[i];
    float qv_1   = qv_1_in[i];
    float pres_1 = pres_1_in[i];
    float pres_s = pres_sfc_in[i];
    float us     = max(u_star_in[i], 0.02f);
    float f_ice  = f_ice_in[i];
    float t_ml   = t_ml_in[i];
    float t_si   = t_si_in[i];

    float exner_1 = pow(pres_1 / p_ref, kappa_d);
    float exner_s = pow(pres_s / p_ref, kappa_d);
    float theta_1 = temp_1 / exner_1;
    float qfac = 1.0f + zvir * qv_1;
    float theta_v1 = theta_1 * qfac;
    float rho_sfc = pres_s / (r_d * temp_1 * qfac);
    float cp_air = cp_d + cp_v * qv_1;
    float t_air_sfc = theta_1 * exner_s;

    float alpha_ch = clamp(0.011f + 0.038f * max(us - 0.20f, 0.0f), 0.011f, 0.028f);
    float z0m_o = clamp(0.11f * nu_air / us + alpha_ch * (us * us) / gravity, 1.0e-6f, 0.05f);
    float rr_o = max(us * z0m_o / nu_air, 1.0e-3f);
    float z0s_o = clamp(min(1.1e-4f, 5.5e-5f * pow(rr_o, -0.60f)), 1.0e-7f, 1.1e-4f);
    float z0h_o = z0s_o;
    float z0q_o = z0s_o;
    float z0m_sea = (1.0f - f_ice) * z0m_o + f_ice * 0.001f;
    float z0h_sea = (1.0f - f_ice) * z0h_o + f_ice * 0.0002f;
    float z0q_sea = (1.0f - f_ice) * z0q_o + f_ice * 0.0002f;

    float tc_ow = max(t_ml, 160.0f) - t_frz;
    float esat_ow = e_triple * exp(17.67f * tc_ow / (tc_ow + 243.50f));
    float ts_si = max(t_si, 120.0f);
    float esat_si = e_triple * exp(21.8745584f * (ts_si - t_frz) / (ts_si - 7.66f));
    float qsat_ow = 0.98f * eps_w * esat_ow / max(pres_s - esat_ow, 0.1f * pres_s);
    float qsat_si = eps_w * esat_si / max(pres_s - esat_si, 0.1f * pres_s);
    float t_skin = (1.0f - f_ice) * t_ml + f_ice * t_si;
    float q_skin = (1.0f - f_ice) * qsat_ow + f_ice * qsat_si;
    float theta_vsfc_o = (t_skin / exner_s) * (1.0f + zvir * q_skin);

    out12[0u * n + i]  = exner_s;
    out12[1u * n + i]  = theta_1;
    out12[2u * n + i]  = theta_v1;
    out12[3u * n + i]  = rho_sfc;
    out12[4u * n + i]  = cp_air;
    out12[5u * n + i]  = t_air_sfc;
    out12[6u * n + i]  = z0m_sea;
    out12[7u * n + i]  = z0h_sea;
    out12[8u * n + i]  = z0q_sea;
    out12[9u * n + i]  = qsat_ow;
    out12[10u * n + i] = qsat_si;
    out12[11u * n + i] = theta_vsfc_o;
}

// 12. Fused Unified Isotropic Convective Momentum Transport (Gregory 1997; Wu & Yanai 1994; Boville & Bretherton 2003)
kernel void conv_cmt_col(
    device const float* rho_d      [[buffer(0)]],   // [nz, nc]
    device const float* u_in       [[buffer(1)]],   // [nz, nc]
    device const float* v_in       [[buffer(2)]],   // [nz, nc]
    device const float* theta_m    [[buffer(3)]],   // [nz, nc]
    device const float* q_v        [[buffer(4)]],   // [nz, nc]
    device const float* q_c        [[buffer(5)]],   // [nz, nc]
    device const float* q_i        [[buffer(6)]],   // [nz, nc]
    device const float* q_conv     [[buffer(7)]],   // [nz, nc]
    device const float* precip_tot [[buffer(8)]],   // [nc]
    device const float* z_c        [[buffer(9)]],   // [nz, nc] or [nz]
    device const float* z_w        [[buffer(10)]],  // [nz+1, nc] or [nz+1]
    device const float* dz_c       [[buffer(11)]],  // [nz, nc] or [nz]
    device const float* exner      [[buffer(12)]],  // [nz, nc]
    device float* u_out            [[buffer(13)]],  // [nz, nc]
    device float* v_out            [[buffer(14)]],  // [nz, nc]
    device float* dth_out          [[buffer(15)]],  // [nz, nc]
    device float* km_out           [[buffer(16)]],  // [nz-1, nc] (when flags & 1)
    constant ulong4& u_dim         [[buffer(17)]],  // [nz, nc, flags, 0]
    constant float4& f_p0          [[buffer(18)]],  // [dt, c_pg, l_cmt_max, km_max]
    constant float4& f_p1          [[buffer(19)]],  // [rv_ov_rd, cp_d, 0, 0]
    uint col                       [[thread_position_in_grid]])
{
    uint nz    = uint(u_dim.x);
    uint nc    = uint(u_dim.y);
    uint flags = uint(u_dim.z);
    if (col >= nc || nz < 3u || nz > 128u) return;

    bool write_km = (flags & 1u) != 0u;
    bool z_is_1d  = (flags & 2u) != 0u;
    uint dz_cols  = z_is_1d ? 1u : nc;
    uint col_dz   = z_is_1d ? 0u : col;

    float dt        = f_p0.x;
    float c_pg      = f_p0.y;
    float l_cmt_max = f_p0.z;
    float km_max    = f_p0.w;
    float rv_ov_rd  = f_p1.x;
    float cp_d      = f_p1.y;
    float pg_att    = clamp(1.0f - c_pg, 0.0f, 1.0f);
    uint n_int      = nz - 1u;

    if (dt <= 0.0f) {
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + col;
            u_out[idx] = u_in[idx];
            v_out[idx] = v_in[idx];
            dth_out[idx] = 0.0f;
            if (write_km && k < n_int) km_out[k * nc + col] = 0.0f;
        }
        return;
    }

    float th[128];
    float mc_r[128];
    float fc[128];
    float cp[128];
    float dp_u[128];
    float dp_v[128];
    float inv_mass[128];

    float col_cond = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + col;
        uint zidx = k * dz_cols + col_dz;
        float rd = rho_d[idx];
        float dz = dz_c[zidx];
        inv_mass[k] = 1.0f / max(rd * dz, 1.0e-4f);
        col_cond += rd * dz * max(q_c[idx] + q_i[idx], 0.0f);
        th[k] = theta_m[idx] / (1.0f + rv_ov_rd * q_v[idx]);
    }
    float g_moist = clamp(max(max(precip_tot[col], 0.0f) / 1.0e-5f, col_cond / 0.05f), 0.0f, 1.0f);
    if (g_moist <= 0.0f) {
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + col;
            u_out[idx] = u_in[idx];
            v_out[idx] = v_in[idx];
            dth_out[idx] = 0.0f;
            if (write_km && k < n_int) km_out[k * nc + col] = 0.0f;
        }
        return;
    }

    float max_mc = 0.0f;
    float h_active = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + col;
        uint zidx = k * dz_cols + col_dz;
        float zc_k = z_c[zidx];
        float dz_k = dz_c[zidx];
        float w_alt = clamp((zc_k - 500.0f) / 500.0f, 0.0f, 1.0f) * clamp((18000.0f - zc_k) / 2000.0f, 0.0f, 1.0f);
        float q_free = max(q_conv[idx], 0.0f) * w_alt * g_moist;
        float dth_dz;
        if (k == 0u) {
            dth_dz = (th[1] - th[0]) / max(z_c[dz_cols + col_dz] - zc_k, 1.0f);
        } else if (k == n_int) {
            dth_dz = (th[k] - th[k - 1u]) / max(zc_k - z_c[(k - 1u) * dz_cols + col_dz], 1.0f);
        } else {
            dth_dz = (th[k + 1u] - th[k - 1u]) / max(z_c[(k + 1u) * dz_cols + col_dz] - z_c[(k - 1u) * dz_cols + col_dz], 1.0f);
        }
        float stab = max(exner[idx] * dth_dz, 2.5e-3f);
        float mcr = clamp(rho_d[idx] * q_free / stab, 0.0f, 0.25f);
        mc_r[k] = mcr;
        if (mcr > max_mc) max_mc = mcr;
        if (mcr > 5.0e-4f) h_active += dz_k;
    }
    if (max_mc <= 0.0f) {
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + col;
            u_out[idx] = u_in[idx];
            v_out[idx] = v_in[idx];
            dth_out[idx] = 0.0f;
            if (write_km && k < n_int) km_out[k * nc + col] = 0.0f;
        }
        return;
    }

    float mc_trunk = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float mcs = (k == 0u || k == n_int) ? mc_r[k] : (0.25f * mc_r[k - 1u] + 0.50f * mc_r[k] + 0.25f * mc_r[k + 1u]);
        th[k] = mcs;
        float zc_k = z_c[k * dz_cols + col_dz];
        if (zc_k >= 1000.0f && zc_k <= 4500.0f && mcs > mc_trunk) {
            mc_trunk = mcs;
        }
    }
    float l_cmt = clamp(h_active, 500.0f, l_cmt_max);
    for (uint k = 0u; k < n_int; ++k) {
        float mc_int = 0.5f * (th[k] + th[k + 1u]);
        float z_int = z_w[(k + 1u) * dz_cols + col_dz];
        if (z_int < 2000.0f) {
            float mc_sub = mc_trunk * clamp(z_int / 2000.0f, 0.0f, 1.0f);
            if (mc_sub > mc_int) mc_int = mc_sub;
        }
        float rho_int = 0.5f * (rho_d[k * nc + col] + rho_d[(k + 1u) * nc + col]);
        float km_k = clamp(pg_att * (mc_int / max(rho_int, 0.05f)) * l_cmt, 0.0f, km_max);
        if (write_km) km_out[k * nc + col] = km_k;
        float dz_int = max(z_c[(k + 1u) * dz_cols + col_dz] - z_c[k * dz_cols + col_dz], 1.0f);
        fc[k] = dt * rho_int * km_k / dz_int;
    }

    float cp_prev = 0.0f;
    float dp_u_prev = 0.0f;
    float dp_v_prev = 0.0f;
    float u_dn = u_in[col], u_cur = u_dn;
    float v_dn = v_in[col], v_cur = v_dn;
    float fc_dn = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float imk = inv_mass[k];
        float fc_up = (k < n_int) ? fc[k] : 0.0f;
        float u_up = (k < n_int) ? u_in[(k + 1u) * nc + col] : u_cur;
        float v_up = (k < n_int) ? v_in[(k + 1u) * nc + col] : v_cur;
        float dl_k = -fc_dn * imk;
        float du_k = -fc_up * imk;
        float diag_k = 1.0f - dl_k - du_k;
        float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
        cp_prev = du_k * inv_p;
        cp[k] = cp_prev;
        float rhs_u = (fc_up * (u_up - u_cur) - fc_dn * (u_cur - u_dn)) * imk;
        float rhs_v = (fc_up * (v_up - v_cur) - fc_dn * (v_cur - v_dn)) * imk;
        dp_u_prev = ((k == 0u) ? rhs_u : (rhs_u - dl_k * dp_u_prev)) * inv_p;
        dp_v_prev = ((k == 0u) ? rhs_v : (rhs_v - dl_k * dp_v_prev)) * inv_p;
        dp_u[k] = dp_u_prev;
        dp_v[k] = dp_v_prev;
        fc_dn = fc_up;
        u_dn = u_cur; u_cur = u_up;
        v_dn = v_cur; v_cur = v_up;
    }
    for (int k = int(n_int) - 1; k >= 0; --k) {
        dp_u[k] -= cp[k] * dp_u[k + 1];
        dp_v[k] -= cp[k] * dp_v[k + 1];
    }

    float fu_dn = 0.0f, fv_dn = 0.0f;
    float u_c0 = u_in[col], v_c0 = v_in[col];
    for (uint k = 0u; k < nz; ++k) {
        float imk = inv_mass[k];
        float fu_up = 0.0f, fv_up = 0.0f;
        float u_n0 = u_c0, v_n0 = v_c0;
        if (k < n_int) {
            uint idx_n = (k + 1u) * nc + col;
            u_n0 = u_in[idx_n];
            v_n0 = v_in[idx_n];
            float fk = fc[k];
            fu_up = fk * ((u_n0 - u_c0) + (dp_u[k + 1u] - dp_u[k]));
            fv_up = fk * ((v_n0 - v_c0) + (dp_v[k + 1u] - dp_v[k]));
        }
        float u_nw = u_c0 + (fu_up - fu_dn) * imk;
        float v_nw = v_c0 + (fv_up - fv_dn) * imk;
        mc_r[k] = u_nw;
        th[k]   = v_nw;
        u_out[k * nc + col] = u_nw;
        v_out[k * nc + col] = v_nw;
        fu_dn = fu_up; fv_dn = fv_up;
        u_c0 = u_n0; v_c0 = v_n0;
    }

    float de_dn_half = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + col;
        float du_s = mc_r[k] - u_in[idx];
        float dv_s = th[k]   - v_in[idx];
        float mass_k = 1.0f / inv_mass[k];
        float de_up_half = 0.0f;
        if (k < n_int) {
            float du_int = mc_r[k + 1u] - mc_r[k];
            float dv_int = th[k + 1u]   - th[k];
            de_up_half = 0.5f * fc[k] * (du_int * du_int + dv_int * dv_int);
        }
        float de_fric = 0.5f * mass_k * (du_s * du_s + dv_s * dv_s) + de_dn_half + de_up_half;
        float dt_fric = clamp(de_fric / (cp_d * mass_k), 0.0f, 1.0f);
        dth_out[idx] = (dt_fric / max(exner[idx], 0.005f)) * (1.0f + rv_ov_rd * q_v[idx]);
        de_dn_half = de_up_half;
    }
}

// 128-layer variants for nz in [65, 128] (preserves [64] stack size for <=64-layer runs)
kernel void scvt_fast_cell_hevi_128(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint c [[thread_position_in_grid]])
{
    float m_dag[128];
    float T_dag[128];
#define _HEVI_MD128(k, cidx) (m_dag[(k)])
#define _HEVI_TD128(k, cidx) (T_dag[(k)])
#define _HEVI_DP128_DECL float dp[128]
#define _HEVI_DP128(m, cidx) (dp[(m)])
    AOBA_SCVT_FAST_CELL_HEVI_BODY(128u, _HEVI_MD128, _HEVI_TD128, _HEVI_DP128_DECL, _HEVI_DP128)
#undef _HEVI_MD128
#undef _HEVI_TD128
#undef _HEVI_DP128_DECL
#undef _HEVI_DP128
}

kernel void scvt_fast_cell_hevi_128_l2(
    device const int* eoc          [[buffer(0)]],   // [N_cells, 6]
    device const float* div_w_in   [[buffer(1)]],   // [N_cells, 6]
    device const float* uz_w_in    [[buffer(2)]],   // [N_cells, 6]
    device const float* zw_slope_e [[buffer(3)]],   // [nz-1, N_edges]
    device const float* u_n        [[buffer(4)]],   // [nz, N_edges]
    device const float2* uh_fTh    [[buffer(5)]],   // [nz, N_edges] float2(uh, fTh)
    device const float* m_c        [[buffer(6)]],   // [nz, N_cells]
    device const float* Thm_c      [[buffer(7)]],   // [nz, N_cells]
    device const float* w_c        [[buffer(8)]],   // [nz+1, N_cells]
    device const float* udotz_c    [[buffer(9)]],   // [nz-1, N_cells]
    device const float4* cell_c4   [[buffer(10)]],  // [nz, N_cells]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device const float* tend_Thm   [[buffer(11)]],  // [nz, N_cells]
    device const float4* hevi_a4   [[buffer(12)]],  // [nz-1, N_cells]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device const float4* hevi_b4   [[buffer(13)]],  // [nz-1, N_cells]: (inv_piv, cp, thw, inv_rdw)
    device const float* sponge_w   [[buffer(14)]],  // [nz-1]
    device const float* k_slope_top [[buffer(15)]], // [N_cells]
    device float* m_n              [[buffer(16)]],  // [nz, N_cells]
    device float* Thm_n            [[buffer(17)]],  // [nz, N_cells]
    device float* w_n              [[buffer(18)]],  // [nz+1, N_cells]
    device float* udotz_n          [[buffer(19)]],  // [nz-1, N_cells]
    device float* om_accum         [[buffer(20)]],  // [nz+1, N_cells]
    device float* p_cell_n         [[buffer(21)]],  // [nz, N_cells]
    constant ulong4& u_p           [[buffer(22)]],  // [nz, N_cells, N_edges, (write_p<<1)|accum]
    constant float4& f_p           [[buffer(23)]],  // [dt_ac, beta_hevi, gravity, 0]
    device const float* z0_slope_e [[buffer(24)]],  // [N_edges] dz_topo / dc
    device const float* tend_w_sl  [[buffer(25)]],  // [nz-1, N_cells]
    uint c [[thread_position_in_grid]])
{
#define _HEVI_MD128_L2(k, cidx) (m_n[(cidx)])
#define _HEVI_TD128_L2(k, cidx) (Thm_n[(cidx)])
#define _HEVI_DP128_L2_DECL typedef float _aoba_dp_l2_128_t
#define _HEVI_DP128_L2(m, cidx) (w_n[(cidx)])
    AOBA_SCVT_FAST_CELL_HEVI_BODY(128u, _HEVI_MD128_L2, _HEVI_TD128_L2, _HEVI_DP128_L2_DECL, _HEVI_DP128_L2)
#undef _HEVI_MD128_L2
#undef _HEVI_TD128_L2
#undef _HEVI_DP128_L2_DECL
#undef _HEVI_DP128_L2
}

kernel void crm_mynn_col_128(
    device const float* rho_d      [[buffer(0)]],
    device const float* u_in       [[buffer(1)]],
    device const float* v_in       [[buffer(2)]],
    device const float* thm_in     [[buffer(3)]],
    device const float* qn_in      [[buffer(4)]],
    device const float* qv_in      [[buffer(5)]],
    device const float* qc_in      [[buffer(6)]],
    device const float* qi_in      [[buffer(7)]],
    device const float* qke_in     [[buffer(8)]],
    device const float* z_c        [[buffer(9)]],   // [nz, dz_cols]
    device const float* z_w        [[buffer(10)]],  // [nz+1, dz_cols]
    device const float* dz_c       [[buffer(11)]],  // [nz, dz_cols]
    device const float* sfc6       [[buffer(12)]],  // [6, M]
    device float* u_out            [[buffer(13)]],
    device float* v_out            [[buffer(14)]],
    device float* thm_out          [[buffer(15)]],
    device float* qn_out           [[buffer(16)]],
    device float* qke_out          [[buffer(17)]],
    device float* km_out           [[buffer(18)]],  // [nz-1, M]
    device float* kh_out           [[buffer(19)]],  // [nz-1, M]
    device float* qv_out           [[buffer(20)]],
    device float* qc_out           [[buffer(21)]],
    device float* qi_out           [[buffer(22)]],
    constant ulong4& u_dim         [[buffer(23)]],  // [nz, M, dz_cols, no_sat_adj]
    constant float& dt             [[buffer(24)]],
    device const float* mp         [[buffer(25)]],  // [static constants...]
    uint m [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint M = uint(u_dim.y);
    uint dz_cols = uint(u_dim.z);
    if (m >= M || nz < 2u || nz > 128u) return;
    uint col_dz = (dz_cols == M) ? m : ((dz_cols > 1u) ? (m / max(M / dz_cols, 1u)) : 0u);
    uint n_int = nz - 1u;
    bool no_sat_adj = (u_dim.w != 0u);

    float p_ref    = mp[0];
    float r_d      = mp[1];
    float cp_d     = mp[2];
    float cp_v     = mp[3];
    float gamma_d  = mp[4];
    float kappa_d  = mp[5];
    float rv_ov_rd = mp[6];
    float eps_w    = mp[7];
    float zvir     = mp[8];
    float gravity  = mp[9];
    float kappa_vk = mp[10];
    float lv0      = mp[11];
    float ls0      = mp[12];
    float e_tr     = mp[13];
    float t_frz    = mp[14];
    float t_ice    = mp[15];
    float t_liq    = mp[16];
    float tke_min  = mp[17];
    float B1       = mp[18];
    float B2       = mp[19];
    float C1       = mp[20];
    float C2       = mp[21];
    float C3       = mp[22];
    float C5       = mp[23];
    float A1       = mp[24];
    float A2       = mp[25];
    float GAM1     = mp[26];
    float GAM2     = mp[27];
    float F1       = mp[28];
    float F2       = mp[29];
    float RF1      = mp[30];
    float RF2      = mp[31];
    float RFC      = mp[32];

    float u_star       = sfc6[m];
    float sfc_buoy     = sfc6[M + m];
    float tau_x_sfc    = sfc6[2u * M + m];
    float tau_y_sfc    = sfc6[3u * M + m];
    float shf_sfc      = sfc6[4u * M + m];
    float evap_sfc     = sfc6[5u * M + m];

    float gk = gamma_d * kappa_d;
    float inv_pref_rd = r_d / p_ref;
    float q2_floor = 2.0f * tke_min;
    float q_min_vel = sqrt(q2_floor);
    float zw0 = z_w[col_dz];

    // Pass 1 (zero local arrays, early break at 4 km): turbulent length scale l_t_col + PBL LWP for top-down cooling
    float num_lt = 0.0f;
    float den_lt = 0.0f;
    float lwp_pbl = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint dz_idx = k * dz_cols + col_dz;
        float zrel = z_c[dz_idx] - zw0;
        if (zrel > 4000.0f) break;
        float qvel = sqrt(max(qke_in[k * M + m], q2_floor));
        float q_exc = max(qvel - q_min_vel, 0.0f);
        float dzc = dz_c[dz_idx];
        num_lt += q_exc * zrel * dzc;
        den_lt += q_exc * dzc;
        if (zrel <= 2500.0f) {
            lwp_pbl += rho_d[k * M + m] * max(qc_in[k * M + m], 0.0f) * dzc;
        }
    }

    float l_t_col = clamp(0.23f * num_lt / max(den_lt, 1.0e-4f), 20.0f, 500.0f);
    float u_brad = min(40.0f * lwp_pbl, 40.0f);
    float b_rad = 1.6e-3f * ((u_brad < 1.0e-3f) ? (u_brad * (1.0f - 0.5f * u_brad)) : (1.0f - exp(-u_brad)));
    float b_eff = sfc_buoy + b_rad;
    float us_safe = max(u_star, 0.02f);
    float b_sfc_nz = (fabs(b_eff) < 1.0e-9f) ? 1.0e-9f : b_eff;
    float l_mo = -(us_safe * us_safe * us_safe) / (kappa_vk * b_sfc_nz);
    float q_conv = (b_eff > 0.0f) ? exp2((1.0f / 3.0f) * log2(b_eff * l_t_col)) : 0.0f;
    float af_ratio = (A1 * F1) / (A2 * F2);
    float inv_af_ratio = 1.0f / af_ratio;

    // Compact 6x[128] stack (3,072 B): eliminates register spills!
    float prod_c[128], l_c[128];
    float cp_a[128], invp_a[128], dp0_a[128], dp1_a[128];

    // Pass 2 (streaming 2-scalar sliding window): diagnose Km, Kh, l_c, prod_c
    float u_p = 0.0f, v_p = 0.0f, qn_p = 0.0f, qci_p = 0.0f;
    float pres_p = 0.0f, temp_p = 0.0f, th_p = 0.0f, thl_p = 0.0f, zc_p = 0.0f, qvel_p = 0.0f;
    float exn0 = 1.0f;
    float zc0 = zw0 + 1.0f;
    float qv0 = 0.0f;
    prod_c[0] = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + m;
        uint dz_idx = k * dz_cols + col_dz;
        float rd = rho_d[idx];
        float thm = thm_in[idx];
        float qn = qn_in[idx];
        float qv = max(qv_in[idx], 0.0f);
        float qc = qc_in[idx];
        float qi = qi_in[idx];
        float qvel = sqrt(max(qke_in[idx], q2_floor));
        float arg = max(rd * thm * inv_pref_rd, 1.0e-8f);
        float exner = exp2(gk * log2(arg));
        float pres = p_ref * arg * exner;
        float theta = thm / (1.0f + rv_ov_rd * qv);
        float temp = exner * theta;
        float theta_l = theta - (lv0 * qc + ls0 * qi) / (cp_d * exner);
        float u_c = u_in[idx];
        float v_c = v_in[idx];
        float zc = z_c[dz_idx];
        float qci = qc + qi;

        if (k == 0u) {
            exn0 = exner;
            zc0 = zc;
            qv0 = qv;
        } else {
            uint i = k - 1u;
            float dz_int = max(zc - zc_p, 1.0f);
            float inv_dz_int = 1.0f / dz_int;
            float z_int = z_w[k * dz_cols + col_dz] - zw0;

            float du_dz = (u_c - u_p) * inv_dz_int;
            float dv_dz = (v_c - v_p) * inv_dz_int;
            float dthl_dz = (theta_l - thl_p) * inv_dz_int;
            float dqn_dz = (qn - qn_p) * inv_dz_int;
            float shear2 = du_dz * du_dz + dv_dz * dv_dz + 1.0e-10f;

            float q_int = 0.5f * (qvel + qvel_p);
            float q2_int = q_int * q_int;
            float temp_int = 0.5f * (temp + temp_p);
            float pres_int = 0.5f * (pres + pres_p);
            float theta_int = 0.5f * (theta + th_p);
            float qn_int = 0.5f * (qn + qn_p);
            float qc_int = 0.5f * (qci + qci_p);

            float qsl, dqsl;
            mp_qsat_mix(temp_int, pres_int, e_tr, t_frz, t_ice, t_liq, eps_w, qsl, dqsl);
            float a_cond = 1.0f / (1.0f + (lv0 / cp_d) * dqsl);
            float b_cond = (temp_int / theta_int) * dqsl;
            float c_cond = (1.0f + zvir * qn_int - (1.0f + zvir) * qc_int) * (theta_int * lv0 / (temp_int * cp_d)) - (1.0f + zvir) * theta_int;

            float r_sub = clamp((qn_int - 0.865f * qsl) / max(0.270f * qsl, 1.0e-7f), 0.0f, 1.0f);
            float r_qc = clamp(qc_int / max(0.02f * qsl, 1.0e-5f), 0.0f, 1.0f);
            float r_grid = max(r_qc, r_sub);
            float beta_th0 = 1.0f + zvir * qn_int - (1.0f + zvir) * qc_int - r_grid * a_cond * b_cond * c_cond;
            float beta_q0 = zvir * theta_int + r_grid * a_cond * c_cond;
            float n2_init = (gravity / theta_int) * (beta_th0 * dthl_dz + beta_q0 * dqn_dz);

            float zeta = clamp(z_int / l_mo, -10.0f, 5.0f);
            float l_surf;
            if (zeta < 0.0f) {
                l_surf = kappa_vk * z_int * exp2(0.20f * log2(max(1.0f - 100.0f * zeta, 1.0f)));
            } else if (zeta < 1.0f) {
                l_surf = kappa_vk * z_int / (1.0f + 2.7f * zeta);
            } else {
                l_surf = kappa_vk * z_int / 3.7f;
            }

            float inv_lb = 0.0f;
            if (n2_init > 1.0e-8f) {
                float n_bv = sqrt(n2_init);
                float b_rad_g = b_rad / (1.0f + clamp(n2_init * (1.0f / 1.5e-4f), 0.0f, 10.0f));
                float b_eff_loc = max(sfc_buoy + b_rad_g, 0.0f);
                float q_conv_loc = (b_eff_loc > 0.0f) ? exp2((1.0f / 3.0f) * log2(b_eff_loc * l_t_col)) : 0.0f;
                float lb_base = q_int / n_bv;
                float lb = (zeta < 0.0f) ? ((1.0f + 5.0f * sqrt(q_conv_loc / max(l_t_col * n_bv, 1.0e-6f))) * lb_base) : lb_base;
                inv_lb = 1.0f / max(lb, 1.0f);
            }

            float l_cap = 30.0f + 120.0f * exp(-max((z_int - 1000.0f) / 800.0f, 0.0f));
            float l_master = clamp(1.0f / (1.0f / max(l_surf, 0.5f) + 1.0f / l_t_col + inv_lb), 0.5f, l_cap);
            if (i == 0u) l_c[0] = l_master;
            else         l_c[i] = 0.5f * (l_c[i] + l_master);
            l_c[k] = l_master;

            float beta_th = beta_th0;
            float beta_q = beta_q0;
            float n2 = (gravity / theta_int) * (beta_th * dthl_dz + beta_q * dqn_dz);

            float ri = clamp(n2 / shear2, -10.0f, 5.0f);
            float disc = max(ri * ri + 2.0f * af_ratio * (RF1 - 2.0f * RF2) * ri + (af_ratio * RF1) * (af_ratio * RF1), 0.0f);
            float rf = min(0.5f * inv_af_ratio * (ri + af_ratio * RF1 - sqrt(disc)), RFC - 1.0e-4f);
            float sh2 = max(3.0f * A2 * (GAM1 + GAM2) * (RFC - rf) / (1.0f - rf), 0.0f);
            float sm2 = max(af_ratio * ((RF1 - rf) / max(RF2 - rf, 1.0e-5f)) * sh2, 0.0f);
            float q2_lev2 = max(B1 * (l_master * l_master) * sm2 * (1.0f - rf) * shear2, 0.0f);

            float alpha_c = (q2_lev2 > q2_int) ? (q_int / sqrt(max(q2_lev2, 1.0e-8f))) : 1.0f;
            float ac2 = alpha_c * alpha_c;
            float l2_ov_q2 = (l_master * l_master) / q2_int;
            float g_m = min(l2_ov_q2 * shear2, 1.0e4f);
            float g_h = clamp(-l2_ov_q2 * n2, -4.0f, 0.028f);

            float phi1 = 1.0f - 3.0f * ac2 * A2 * B2 * (1.0f - C3) * g_h;
            float phi2 = 1.0f - 9.0f * ac2 * A1 * A2 * (1.0f - C2) * g_h;
            float phi3 = phi1 + 9.0f * ac2 * (A2 * A2) * (1.0f - C2) * (1.0f - C5) * g_h;
            float phi4 = phi1 - 12.0f * ac2 * A1 * A2 * (1.0f - C2) * g_h;
            float phi5 = 6.0f * ac2 * (A1 * A1) * g_m;
            float denom25 = max(phi2 * phi4 + phi5 * phi3, 1.0e-5f);

            float s_m = clamp(alpha_c * A1 * (phi3 - 3.0f * C1 * phi4) / denom25, 0.0f, 2.5f);
            float s_h = clamp(alpha_c * A2 * (phi2 + 3.0f * C1 * phi5) / denom25, 0.0f, 3.0f);

            float km = clamp(l_master * q_int * s_m, 0.0f, 500.0f);
            float kh = clamp(l_master * q_int * s_h, 0.0f, 500.0f);
            // Vertical-spacing-aware shallow cloud-topped CTEI PBL inversion shield (AOBA Formulation Eq. 8.14c)
            float dthl_inv = theta_l - thl_p;
            float dqn_inv = qn - qn_p;
            float dthvl_inv = dthl_inv + 0.61f * theta_int * dqn_inv;
            if (z_int >= 400.0f && z_int <= 1600.0f && qci_p > 1.0e-5f && (theta - th_p) > 1.0f && dthvl_inv > 2.0f && dqn_inv < -0.15f * max(qn_p, 1.0e-4f)) {
                float dz_excess = max(dz_int * (1.0f / 35.0f) - 1.0f, 0.0f);
                float inv_str = clamp((dthvl_inv - 2.0f) * (1.0f / 4.0f), 0.0f, 1.0f);
                float f_inv = 1.0f / (1.0f + 0.55f * dz_excess * inv_str);
                kh *= f_inv;
                km *= (0.5f + 0.5f * f_inv);
            }
            km_out[i * M + m] = km;
            kh_out[i * M + m] = kh;

            float prod_i = 2.0f * (km * shear2 - kh * n2);
            prod_c[i] += 0.5f * prod_i;
            prod_c[k] = 0.5f * prod_i;
        }
        u_p = u_c; v_p = v_c; qn_p = qn; qci_p = qci;
        pres_p = pres; temp_p = temp; th_p = theta; thl_p = theta_l; zc_p = zc; qvel_p = qvel;
    }

    float zrel0 = max(zc0 - zw0, 1.0f);
    prod_c[0] += 2.0f * max((u_star * u_star * u_star) / (kappa_vk * zrel0) + sfc_buoy, 0.0f);

    // Pass 3: streaming QKE tridiagonal solve (0 matrix arrays!)
    {
        float rd_cur = rho_d[m];
        float zc_cur = z_c[col_dz];
        float fc_dn = 0.0f;
        float cp_prev = 0.0f;
        float dp_prev = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            if (k < n_int) {
                rd_nxt = rho_d[(k + 1u) * M + m];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * 3.0f * (0.5f * (rd_cur + rd_nxt)) * km_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float q2_k = max(qke_in[idx], q2_floor);
            float qvel_k = sqrt(q2_k);
            float pr_k = prod_c[k];
            float prod_pos = max(pr_k, 0.0f);
            float buoy_sink = max(-pr_k, 0.0f) / q2_k;
            float q_eq_arg = 0.5f * B1 * l_c[k] * prod_pos;
            float q_eq = (q_eq_arg > 0.0f) ? exp2((1.0f / 3.0f) * log2(q_eq_arg)) : 0.0f;
            float q_diss = max(qvel_k, q_eq);
            float diag_k = 1.0f - dl_k - du_k + dt * (2.0f * q_diss / (B1 * l_c[k]) + buoy_sink);
            float rhs_k = q2_k + dt * prod_pos;
            float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
            cp_prev = du_k * inv_p;
            dp_prev = ((k == 0u) ? rhs_k : (rhs_k - dl_k * dp_prev)) * inv_p;
            cp_a[k] = cp_prev;
            dp0_a[k] = dp_prev;
            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
        }
        float x_up = dp0_a[n_int];
        qke_out[n_int * M + m] = clamp(x_up, q2_floor, 100.0f);
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            x_up = dp0_a[k] - cp_a[k] * x_up;
            qke_out[k * M + m] = clamp(x_up, q2_floor, 100.0f);
        }
    }

    // Pass 4: fused u & v streaming tridiagonal solve (reads rho_d, z_c, dz_c, km_a ONCE!)
    {
        float rd_cur = rho_d[m];
        float zc_cur = z_c[col_dz];
        float mass0 = rd_cur * dz_c[col_dz];
        float lim0 = 0.5f * mass0 / max(dt, 1.0f);
        float u0 = u_in[m];
        float v0 = v_in[m];
        bool opp_u = (tau_x_sfc * u0) < 0.0f;
        float r_u = opp_u ? (fabs(tau_x_sfc) / max(fabs(u0), 0.10f)) : 0.0f;
        float rem_u = opp_u ? (tau_x_sfc + r_u * u0) : clamp(tau_x_sfc, -lim0, lim0);
        bool opp_v = (tau_y_sfc * v0) < 0.0f;
        float r_v = opp_v ? (fabs(tau_y_sfc) / max(fabs(v0), 0.10f)) : 0.0f;
        float rem_v = opp_v ? (tau_y_sfc + r_v * v0) : clamp(tau_y_sfc, -lim0, lim0);

        float fc_dn = 0.0f;
        float u_dn = u_in[m], v_dn = v_in[m];
        float u_cur = u_dn, v_cur = v_dn;
        float cpu = 0.0f, cpv = 0.0f, dpu = 0.0f, dpv = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            float u_up = u_cur;
            float v_up = v_cur;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_nxt = rho_d[idx_n];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * (0.5f * (rd_cur + rd_nxt)) * km_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
                u_up = u_in[idx_n];
                v_up = v_in[idx_n];
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float diag_base = 1.0f - dl_k - du_k;
            float diag_u = diag_base + ((k == 0u) ? (dt * r_u * inv_mass) : 0.0f);
            float diag_v = diag_base + ((k == 0u) ? (dt * r_v * inv_mass) : 0.0f);
            float rhs_u = (fc_up * (u_up - u_cur) - fc_dn * (u_cur - u_dn) + ((k == 0u) ? (dt * (rem_u - r_u * u_cur)) : 0.0f)) * inv_mass;
            float rhs_v = (fc_up * (v_up - v_cur) - fc_dn * (v_cur - v_dn) + ((k == 0u) ? (dt * (rem_v - r_v * v_cur)) : 0.0f)) * inv_mass;

            float ip_u = 1.0f / max((k == 0u) ? diag_u : (diag_u - dl_k * cpu), 1.0e-12f);
            cpu = du_k * ip_u;
            dpu = ((k == 0u) ? rhs_u : (rhs_u - dl_k * dpu)) * ip_u;
            cp_a[k] = cpu;
            dp0_a[k] = dpu;

            float ip_v = 1.0f / max((k == 0u) ? diag_v : (diag_v - dl_k * cpv), 1.0e-12f);
            cpv = du_k * ip_v;
            dpv = ((k == 0u) ? rhs_v : (rhs_v - dl_k * dpv)) * ip_v;
            prod_c[k] = cpv;
            l_c[k] = dpv;

            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
            u_dn = u_cur;
            v_dn = v_cur;
            u_cur = u_up;
            v_cur = v_up;
        }
        float xu = dp0_a[n_int];
        float xv = l_c[n_int];
        dp0_a[n_int] = xu;
        l_c[n_int] = xv;
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            xu = dp0_a[k] - cp_a[k] * xu;
            xv = l_c[k] - prod_c[k] * xv;
            dp0_a[k] = xu;
            l_c[k] = xv;
        }
        // Pass 4b: telescoping flux reconstruction + exact discrete KE frictional dissipation
        float tx_eff = rem_u - r_u * (u0 + dp0_a[0]);
        float ty_eff = rem_v - r_v * (v0 + l_c[0]);
        float rd_f = rho_d[m];
        float zc_f = z_c[col_dz];
        float u_ic = u0;
        float v_ic = v0;
        float fu_dn = 0.0f;
        float fv_dn = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_f * dz_c[k * dz_cols + col_dz]);
            float rd_n = 0.0f, zc_n = zc_f, u_in_n = u_ic, v_in_n = v_ic;
            float fu_up = 0.0f, fv_up = 0.0f;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_n = rho_d[idx_n];
                zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                u_in_n = u_in[idx_n];
                v_in_n = v_in[idx_n];
                float fc_m = dt * (0.5f * (rd_f + rd_n)) * km_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                fu_up = fc_m * ((u_in_n - u_ic) + (dp0_a[k + 1u] - dp0_a[k]));
                fv_up = fc_m * ((v_in_n - v_ic) + (l_c[k + 1u] - l_c[k]));
            }
            u_out[idx] = u_ic + (fu_up - fu_dn + ((k == 0u) ? (dt * tx_eff) : 0.0f)) * inv_mass;
            v_out[idx] = v_ic + (fv_up - fv_dn + ((k == 0u) ? (dt * ty_eff) : 0.0f)) * inv_mass;
            fu_dn = fu_up;
            fv_dn = fv_up;
            rd_f = rd_n;
            zc_f = zc_n;
            u_ic = u_in_n;
            v_ic = v_in_n;
        }
        rd_f = rho_d[m];
        zc_f = z_c[col_dz];
        float u_f = u_out[m];
        float v_f = v_out[m];
        float de_dn_half = max(-dt * (tx_eff * u_f + ty_eff * v_f), 0.0f);
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float mass_k = rd_f * dz_c[k * dz_cols + col_dz];
            float du_s = u_f - u_in[idx];
            float dv_s = v_f - v_in[idx];
            float de_k = 0.5f * mass_k * (du_s * du_s + dv_s * dv_s) + de_dn_half;
            float de_up_half = 0.0f;
            if (k < n_int) {
                float rd_n = rho_d[(k + 1u) * M + m];
                float zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                float u_n = u_out[(k + 1u) * M + m];
                float v_n = v_out[(k + 1u) * M + m];
                float fc_m = dt * (0.5f * (rd_f + rd_n)) * km_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                float du_i = u_n - u_f;
                float dv_i = v_n - v_f;
                de_up_half = 0.5f * fc_m * (du_i * du_i + dv_i * dv_i);
                de_k += de_up_half;
                rd_f = rd_n;
                zc_f = zc_n;
                u_f = u_n;
                v_f = v_n;
            }
            thm_out[idx] = clamp(de_k / (cp_d * mass_k), 0.0f, 2.0f);
            de_dn_half = de_up_half;
        }
    }

    // Pass 5: single-factorization fused scalar (theta / q) increment-form tridiagonal solve
    // + telescoping flux reconstruction (reuses 4 SMEM arrays + write-only output staging -> 0 extra stack arrays!)
    float cp_eff0 = cp_d + cp_v * qv0;
    float shf_num = dt * (shf_sfc / (cp_eff0 * exn0));
    float evap_num = dt * evap_sfc;

    float rd_cur = rho_d[m];
    float zc_cur = z_c[col_dz];
    float fc_dn = 0.0f;
    float cp_prev = 0.0f;

    if (!no_sat_adj) {
        float thl0 = (thm_in[m] / (1.0f + rv_ov_rd * qv0)) - (lv0 * qc_in[m] + ls0 * qi_in[m]) / (cp_d * exn0);
        float d_thl = 0.0f, d_qn = 0.0f;
        float thl_dn = thl0, thl_cur = thl0;
        float qn_dn = qn_in[m], qn_cur = qn_dn;
        for (uint k = 0u; k < nz; ++k) {
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            float thl_up = thl_cur;
            float qn_up = qn_cur;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_nxt = rho_d[idx_n];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * (0.5f * (rd_cur + rd_nxt)) * kh_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
                float thm_n = thm_in[idx_n];
                float qv_n = max(qv_in[idx_n], 0.0f);
                float qc_n = qc_in[idx_n];
                float qi_n = qi_in[idx_n];
                float arg_n = max(rd_nxt * thm_n * inv_pref_rd, 1.0e-8f);
                float exn_n = exp2(gk * log2(arg_n));
                thl_up = (thm_n / (1.0f + rv_ov_rd * qv_n)) - (lv0 * qc_n + ls0 * qi_n) / (cp_d * exn_n);
                qn_up = qn_in[idx_n];
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float diag_k = 1.0f - dl_k - du_k;
            float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
            cp_prev = du_k * inv_p;
            cp_a[k] = cp_prev;

            float rhs_thl = (fc_up * (thl_up - thl_cur) - fc_dn * (thl_cur - thl_dn) + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float rhs_qn  = (fc_up * (qn_up  - qn_cur)  - fc_dn * (qn_cur  - qn_dn)  + ((k == 0u) ? evap_num : 0.0f)) * inv_mass;
            d_thl = ((k == 0u) ? rhs_thl : (rhs_thl - dl_k * d_thl)) * inv_p;
            d_qn  = ((k == 0u) ? rhs_qn  : (rhs_qn  - dl_k * d_qn))  * inv_p;
            dp0_a[k] = d_thl;
            l_c[k]   = d_qn;

            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
            thl_dn = thl_cur;
            qn_dn = qn_cur;
            thl_cur = thl_up;
            qn_cur = qn_up;
        }
        float x_thl = dp0_a[n_int];
        float x_qn  = l_c[n_int];
        dp0_a[n_int] = x_thl;
        l_c[n_int]   = x_qn;
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            float cpk = cp_a[k];
            x_thl = dp0_a[k] - cpk * x_thl;
            x_qn  = l_c[k]   - cpk * x_qn;
            dp0_a[k] = x_thl;
            l_c[k]   = x_qn;
        }
        float rd_f = rho_d[m];
        float zc_f = z_c[col_dz];
        float f_thl_dn = 0.0f, f_qn_dn = 0.0f;
        float thl_f = thl0, qn_f = qn_in[m];
        float arg_f = max(rd_f * thm_in[m] * inv_pref_rd, 1.0e-8f);
        float exn_k = exn0;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_f * dz_c[k * dz_cols + col_dz]);
            float rd_n = 0.0f, zc_n = zc_f, thl_n = thl_f, qn_n = qn_f;
            float arg_n = arg_f, exn_n = exn_k;
            float f_thl_up = 0.0f, f_qn_up = 0.0f;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_n = rho_d[idx_n];
                zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                float thm_n = thm_in[idx_n];
                float qv_n = max(qv_in[idx_n], 0.0f);
                float qc_n = qc_in[idx_n];
                float qi_n = qi_in[idx_n];
                arg_n = max(rd_n * thm_n * inv_pref_rd, 1.0e-8f);
                exn_n = exp2(gk * log2(arg_n));
                thl_n = (thm_n / (1.0f + rv_ov_rd * qv_n)) - (lv0 * qc_n + ls0 * qi_n) / (cp_d * exn_n);
                qn_n = qn_in[idx_n];
                float fc_k = dt * (0.5f * (rd_f + rd_n)) * kh_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                f_thl_up = fc_k * ((thl_n - thl_f) + (dp0_a[k + 1u] - dp0_a[k]));
                f_qn_up  = fc_k * ((qn_n  - qn_f)  + (l_c[k + 1u]   - l_c[k]));
            }
            float thl_new = thl_f + (f_thl_up - f_thl_dn + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float qn_new  = max(qn_f + (f_qn_up - f_qn_dn + ((k == 0u) ? evap_num : 0.0f)) * inv_mass, 0.0f);
            float pres_k = p_ref * arg_f * exn_k;
            float dT_fric_k = thm_out[idx];
            float thl_f_h = thl_new + dT_fric_k / max(exn_k, 0.005f);
            float t_new, qv_new, qc_new, qi_new, qsat_u;
            mp_sat_adj(thl_f_h * exn_k, pres_k, qn_new, e_tr, t_frz, t_ice, t_liq, eps_w, lv0, ls0, cp_d, t_new, qv_new, qc_new, qi_new, qsat_u);
            qn_out[idx]  = qn_new;
            qv_out[idx]  = qv_new;
            qc_out[idx]  = qc_new;
            qi_out[idx]  = qi_new;
            thm_out[idx] = (t_new / exn_k) * (1.0f + rv_ov_rd * qv_new);
            f_thl_dn = f_thl_up;
            f_qn_dn = f_qn_up;
            rd_f = rd_n;
            zc_f = zc_n;
            thl_f = thl_n;
            qn_f = qn_n;
            arg_f = arg_n;
            exn_k = exn_n;
        }
    } else {
        float th_dn, qv_dn, qc_dn, qi_dn;
        {
            float thm_k = thm_in[m];
            float qv_raw = max(qv_in[m], 0.0f);
            th_dn = thm_k / (1.0f + rv_ov_rd * qv_raw);
            float qn_k = max(qn_in[m], 0.0f);
            qc_dn = max(qc_in[m], 0.0f);
            qi_dn = max(qi_in[m], 0.0f);
            float qci_k = qc_dn + qi_dn;
            if (qci_k > qn_k) {
                float sc = qn_k / max(qci_k, 1.0e-12f);
                qc_dn *= sc;
                qi_dn *= sc;
            }
            qv_dn = max(qn_k - qc_dn - qi_dn, 0.0f);
        }
        float th_cur = th_dn, qv_cur = qv_dn, qc_cur = qc_dn, qi_cur = qi_dn;
        float d_th = 0.0f, d_qv = 0.0f, d_qc = 0.0f, d_qi = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_cur * dz_c[k * dz_cols + col_dz]);
            float rd_nxt = 0.0f;
            float zc_nxt = zc_cur;
            float fc_up = 0.0f;
            float th_up = th_cur, qv_up = qv_cur, qc_up = qc_cur, qi_up = qi_cur;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_nxt = rho_d[idx_n];
                zc_nxt = z_c[(k + 1u) * dz_cols + col_dz];
                fc_up = dt * (0.5f * (rd_cur + rd_nxt)) * kh_out[k * M + m] / max(zc_nxt - zc_cur, 1.0f);
                float thm_u = thm_in[idx_n];
                float qv_ru = max(qv_in[idx_n], 0.0f);
                th_up = thm_u / (1.0f + rv_ov_rd * qv_ru);
                float qn_u = max(qn_in[idx_n], 0.0f);
                qc_up = max(qc_in[idx_n], 0.0f);
                qi_up = max(qi_in[idx_n], 0.0f);
                float qci_u = qc_up + qi_up;
                if (qci_u > qn_u) {
                    float sc = qn_u / max(qci_u, 1.0e-12f);
                    qc_up *= sc;
                    qi_up *= sc;
                }
                qv_up = max(qn_u - qc_up - qi_up, 0.0f);
            }
            float dl_k = -fc_dn * inv_mass;
            float du_k = -fc_up * inv_mass;
            float diag_k = 1.0f - dl_k - du_k;
            float inv_p = 1.0f / max((k == 0u) ? diag_k : (diag_k - dl_k * cp_prev), 1.0e-12f);
            cp_prev = du_k * inv_p;
            cp_a[k] = cp_prev;

            float thm_k = thm_in[idx];
            float arg_k = max(rd_cur * thm_k * inv_pref_rd, 1.0e-8f);
            float exn_k = exp2(gk * log2(arg_k));
            thm_out[idx] = thm_out[idx] / max(exn_k, 0.005f);  // Convert dT_fric [K] -> dtheta_fric [K]

            float rhs_th = (fc_up * (th_up - th_cur) - fc_dn * (th_cur - th_dn) + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float rhs_qv = (fc_up * (qv_up - qv_cur) - fc_dn * (qv_cur - qv_dn) + ((k == 0u) ? evap_num : 0.0f)) * inv_mass;
            float rhs_qc = (fc_up * (qc_up - qc_cur) - fc_dn * (qc_cur - qc_dn)) * inv_mass;
            float rhs_qi = (fc_up * (qi_up - qi_cur) - fc_dn * (qi_cur - qi_dn)) * inv_mass;
            d_th = ((k == 0u) ? rhs_th : (rhs_th - dl_k * d_th)) * inv_p;
            d_qv = ((k == 0u) ? rhs_qv : (rhs_qv - dl_k * d_qv)) * inv_p;
            d_qc = ((k == 0u) ? rhs_qc : (rhs_qc - dl_k * d_qc)) * inv_p;
            d_qi = ((k == 0u) ? rhs_qi : (rhs_qi - dl_k * d_qi)) * inv_p;
            dp0_a[k]   = d_th;
            l_c[k]     = d_qv;
            prod_c[k]  = d_qc;
            qi_out[idx] = d_qi;

            fc_dn = fc_up;
            rd_cur = rd_nxt;
            zc_cur = zc_nxt;
            th_dn = th_cur; qv_dn = qv_cur; qc_dn = qc_cur; qi_dn = qi_cur;
            th_cur = th_up; qv_cur = qv_up; qc_cur = qc_up; qi_cur = qi_up;
        }
        float x_th = dp0_a[n_int], x_qv = l_c[n_int], x_qc = prod_c[n_int], x_qi = qi_out[n_int * M + m];
        dp0_a[n_int] = x_th; l_c[n_int] = x_qv; prod_c[n_int] = x_qc; qi_out[n_int * M + m] = x_qi;
        for (int ki = int(n_int) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            float cpk = cp_a[k];
            x_th = dp0_a[k]        - cpk * x_th;
            x_qv = l_c[k]          - cpk * x_qv;
            x_qc = prod_c[k]       - cpk * x_qc;
            x_qi = qi_out[k * M + m] - cpk * x_qi;
            dp0_a[k] = x_th; l_c[k] = x_qv; prod_c[k] = x_qc; qi_out[k * M + m] = x_qi;
        }
        float rd_f = rho_d[m];
        float zc_f = z_c[col_dz];
        float f_th_dn = 0.0f, f_qv_dn = 0.0f, f_qc_dn = 0.0f, f_qi_dn = 0.0f;
        float th_f, qv_f, qc_f, qi_f;
        {
            float thm_k = thm_in[m];
            float qv_raw = max(qv_in[m], 0.0f);
            th_f = thm_k / (1.0f + rv_ov_rd * qv_raw);
            float qn_k = max(qn_in[m], 0.0f);
            qc_f = max(qc_in[m], 0.0f);
            qi_f = max(qi_in[m], 0.0f);
            float qci_k = qc_f + qi_f;
            if (qci_k > qn_k) {
                float sc = qn_k / max(qci_k, 1.0e-12f);
                qc_f *= sc;
                qi_f *= sc;
            }
            qv_f = max(qn_k - qc_f - qi_f, 0.0f);
        }
        float d_qi_cur = qi_out[m];
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * M + m;
            float inv_mass = 1.0f / (rd_f * dz_c[k * dz_cols + col_dz]);
            float rd_n = 0.0f, zc_n = zc_f;
            float th_n = th_f, qv_n = qv_f, qc_n = qc_f, qi_n = qi_f;
            float d_qi_nxt = d_qi_cur;
            float f_th_up = 0.0f, f_qv_up = 0.0f, f_qc_up = 0.0f, f_qi_up = 0.0f;
            if (k < n_int) {
                uint idx_n = (k + 1u) * M + m;
                rd_n = rho_d[idx_n];
                zc_n = z_c[(k + 1u) * dz_cols + col_dz];
                d_qi_nxt = qi_out[idx_n];
                float thm_u = thm_in[idx_n];
                float qv_ru = max(qv_in[idx_n], 0.0f);
                th_n = thm_u / (1.0f + rv_ov_rd * qv_ru);
                float qn_u = max(qn_in[idx_n], 0.0f);
                qc_n = max(qc_in[idx_n], 0.0f);
                qi_n = max(qi_in[idx_n], 0.0f);
                float qci_u = qc_n + qi_n;
                if (qci_u > qn_u) {
                    float sc = qn_u / max(qci_u, 1.0e-12f);
                    qc_n *= sc;
                    qi_n *= sc;
                }
                qv_n = max(qn_u - qc_n - qi_n, 0.0f);
                float fc_k = dt * (0.5f * (rd_f + rd_n)) * kh_out[k * M + m] / max(zc_n - zc_f, 1.0f);
                f_th_up = fc_k * ((th_n - th_f) + (dp0_a[k + 1u]  - dp0_a[k]));
                f_qv_up = fc_k * ((qv_n - qv_f) + (l_c[k + 1u]    - l_c[k]));
                f_qc_up = fc_k * ((qc_n - qc_f) + (prod_c[k + 1u] - prod_c[k]));
                f_qi_up = fc_k * ((qi_n - qi_f) + (d_qi_nxt       - d_qi_cur));
            }
            float th_new = th_f + (f_th_up - f_th_dn + ((k == 0u) ? shf_num : 0.0f)) * inv_mass;
            float qv_new = max(qv_f + (f_qv_up - f_qv_dn + ((k == 0u) ? evap_num : 0.0f)) * inv_mass, 0.0f);
            float qc_new = max(qc_f + (f_qc_up - f_qc_dn) * inv_mass, 0.0f);
            float qi_new = max(qi_f + (f_qi_up - f_qi_dn) * inv_mass, 0.0f);
            float dth_fric_k = thm_out[idx];
            qv_out[idx]  = qv_new;
            qc_out[idx]  = qc_new;
            qi_out[idx]  = qi_new;
            qn_out[idx]  = qv_new + qc_new + qi_new;
            thm_out[idx] = (th_new + dth_fric_k) * (1.0f + rv_ov_rd * qv_new);
            f_th_dn = f_th_up; f_qv_dn = f_qv_up; f_qc_dn = f_qc_up; f_qi_dn = f_qi_up;
            rd_f = rd_n; zc_f = zc_n;
            th_f = th_n; qv_f = qv_n; qc_f = qc_n; qi_f = qi_n;
            d_qi_cur = d_qi_nxt;
        }
    }
}

// =========================================================================
// 21. Threadgroup-Fused 3D CRM FCT & RK3-HEVI Kernels
//     Supports ny > 1, nx > 1, ny * nx <= 1600, nz <= 64 (4x4 .. 40x40)
// =========================================================================

kernel void crm_3d_fct_cstar_prep(
    device const float* rho_new [[buffer(0)]],
    device const float* fz      [[buffer(1)]],
    device const float* dz_c    [[buffer(2)]],
    device float* c_star_out    [[buffer(3)]], // [nz, M]
    constant ulong4& u_p0       [[buffer(4)]], // [n_col, dz_cols, nz, stride_c]
    constant float4& f_p        [[buffer(5)]], // [dt, 0, 0, 0]
    uint tid                    [[thread_position_in_grid]])
{
    ulong n_col_u = u_p0.x;
    ulong dz_cols_u = u_p0.y;
    uint nz = uint(u_p0.z);
    uint stride_c = uint(u_p0.w);
    ulong M_u = n_col_u * ulong(stride_c);
    ulong tid_u = ulong(tid);
    if (tid_u >= M_u || nz == 0u || stride_c == 0u) return;

    ulong col_u = tid_u / ulong(stride_c);
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;
    float dt = f_p.x;
    float fz_dn = 0.0f;
    float c_prev = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        ulong loc = ulong(k) * M_u + tid_u;
        float fz_up = (k + 1u < nz) ? fz[ulong(k + 1u) * M_u + tid_u] : 0.0f;
        float dz_k = dz_c[ulong(k) * dz_cols_u + col_dz_u];
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
        float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f;
        float b_k = max(rho_new[loc], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));
        fz_dn = fz_up;
        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev);
        c_prev = (k + 1u < nz) ? (c_k / max(den, 1.0e-20f)) : 0.0f;
        c_star_out[loc] = c_prev;
    }
}

kernel void crm_3d_fct_td_prep4(
    device const float* rho_new [[buffer(0)]],
    device const float* fz      [[buffer(1)]],
    device const float* dz_c    [[buffer(2)]],
    device float4* td_p_out     [[buffer(3)]], // [nz, M]: (beta, gamma, inv_den, 0)
    constant ulong4& u_p0       [[buffer(4)]], // [n_col, dz_cols, nz, stride_c]
    constant float4& f_p        [[buffer(5)]], // [dt, 0, 0, 0]
    uint tid                    [[thread_position_in_grid]])
{
    ulong n_col_u = u_p0.x;
    ulong dz_cols_u = u_p0.y;
    uint nz = uint(u_p0.z);
    uint stride_c = uint(u_p0.w);
    ulong M_u = n_col_u * ulong(stride_c);
    ulong tid_u = ulong(tid);
    if (tid_u >= M_u || nz == 0u || stride_c == 0u) return;

    ulong col_u = tid_u / ulong(stride_c);
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;
    float dt = f_p.x;
    float fz_dn = 0.0f;
    float c_prev = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        ulong loc = ulong(k) * M_u + tid_u;
        float fz_up = (k + 1u < nz) ? fz[ulong(k + 1u) * M_u + tid_u] : 0.0f;
        float dz_k = dz_c[ulong(k) * dz_cols_u + col_dz_u];
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
        float c_k = (k + 1u < nz) ? (dt * min(fz_up, 0.0f)) : 0.0f;
        float b_k = max(rho_new[loc], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));
        fz_dn = fz_up;
        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev);
        float inv_den = 1.0f / max(den, 1.0e-20f);
        float beta_k = (k > 0u) ? ((-a_k) * inv_den) : 0.0f;
        c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f;
        float gamma_k = (k + 1u < nz) ? (-c_prev) : 0.0f;
        td_p_out[loc] = float4(beta_k, gamma_k, inv_den, 0.0f);
    }
}

kernel void crm_3d_fct_quad_flux_td_col(
    device const float* q0_in     [[buffer(0)]],
    device const float* q1_in     [[buffer(1)]],
    device const float* q2_in     [[buffer(2)]],
    device const float* q3_in     [[buffer(3)]],
    device const float* rho_old   [[buffer(4)]],
    device const float* rho_new   [[buffer(5)]],
    device const float* fx        [[buffer(6)]],
    device const float* fy        [[buffer(7)]],
    device const float* fz        [[buffer(8)]],
    device const float* dz_c      [[buffer(9)]],
    device const float* c_star_in [[buffer(10)]],
    device float* ax_out          [[buffer(11)]],
    device float* ay_out          [[buffer(12)]],
    device float* az_out          [[buffer(13)]],
    device float* q_td            [[buffer(14)]],
    constant ulong4& u_p0         [[buffer(15)]], // [B, nz, n_col, ny]
    constant ulong4& u_p1         [[buffer(16)]], // [nx, dz_cols, 0, 0]
    constant float4& f_p          [[buffer(17)]], // [dt, dx, dy, 0]
    uint gid [[thread_position_in_grid]])
{
    ulong B_u = u_p0.x;
    ulong nz_u = u_p0.y;
    ulong n_col_u = u_p0.z;
    ulong ny_u = u_p0.w;
    ulong nx_u = u_p1.x;
    ulong dz_cols_u = u_p1.y;
    ulong gid_u = ulong(gid);
    uint nz = uint(nz_u);

    ulong stride_c = ny_u * nx_u;
    ulong M_u = n_col_u * stride_c;
    if (gid_u >= B_u * M_u || nz < 1u || nz > 128u || nx_u < 2u || ny_u < 2u) return;

    ulong b_u = gid_u / M_u;
    ulong tid_u = gid_u - b_u * M_u;
    ulong col_u = tid_u / stride_c;
    ulong rem_u = tid_u - col_u * stride_c;
    ulong iy_u = rem_u / nx_u;
    ulong ix_u = rem_u - iy_u * nx_u;
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;
    uint ny = uint(ny_u);
    uint nx = uint(nx_u);
    uint ix = uint(ix_u);
    uint iy = uint(iy_u);

    device const float* q = q0_in;
    switch (uint(b_u)) {
        case 1u: q = q1_in; break;
        case 2u: q = q2_in; break;
        case 3u: q = q3_in; break;
        default: break;
    }

    ulong ix_m1 = ulong((ix > 0u) ? (ix - 1u) : (nx - 1u));
    ulong ix_p1 = ulong((ix + 1u < nx) ? (ix + 1u) : 0u);
    ulong ix_p2 = ulong((ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx));
    ulong iy_m1 = ulong((iy > 0u) ? (iy - 1u) : (ny - 1u));
    ulong iy_p1 = ulong((iy + 1u < ny) ? (iy + 1u) : 0u);
    ulong iy_p2 = ulong((iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny));

    ulong vol_pts = nz_u * M_u;
    ulong q_b_base = b_u * vol_pts;
    ulong az_base = b_u * (nz_u + 1ul) * M_u;
    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;

    float q_km1 = 0.0f;
    float q0 = q[tid_u];
    float q_kp1 = (nz > 1u) ? q[M_u + tid_u] : q0;
    float q_kp2 = (nz > 2u) ? q[2ul * M_u + tid_u] : q_kp1;
    float fz_dn = 0.0f;
    float d_prev = 0.0f;

    az_out[az_base + tid_u] = 0.0f;
    az_out[az_base + nz_u * M_u + tid_u] = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        ulong loc = ulong(k) * M_u + tid_u;
        ulong qidx = q_b_base + loc;
        ulong f_k_base = ulong(k) * M_u + col_u * stride_c;

        float q_xm1 = q[f_k_base + iy_u * nx_u + ix_m1];
        float q_xp1 = q[f_k_base + iy_u * nx_u + ix_p1];
        float q_xp2 = q[f_k_base + iy_u * nx_u + ix_p2];
        float fx_self = fx[loc];
        float fx_xm1  = fx[f_k_base + iy_u * nx_u + ix_m1];
        float co_self = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, iy, ix, dt, inv_dx, inv_dy);
        float co_xm1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, iy, uint(ix_m1), dt, inv_dx, inv_dy);
        float co_xp1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, iy, uint(ix_p1), dt, inv_dx, inv_dy);
        float fl_x_self = max(fx_self, 0.0f) * (co_self * q0)    + min(fx_self, 0.0f) * (co_xp1 * q_xp1);
        float fl_x_xm1  = max(fx_xm1,  0.0f) * (co_xm1  * q_xm1) + min(fx_xm1,  0.0f) * (co_self * q0);
        float fh_x_self = fx_self * ((-q_xm1 + 7.0f * q0 + 7.0f * q_xp1 - q_xp2) * (1.0f / 12.0f));
        ax_out[qidx] = fh_x_self - fl_x_self;

        float q_ym1 = q[f_k_base + iy_m1 * nx_u + ix_u];
        float q_yp1 = q[f_k_base + iy_p1 * nx_u + ix_u];
        float q_yp2 = q[f_k_base + iy_p2 * nx_u + ix_u];
        float fy_self = fy[loc];
        float fy_ym1  = fy[f_k_base + iy_m1 * nx_u + ix_u];
        float co_ym1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, uint(iy_m1), ix, dt, inv_dx, inv_dy);
        float co_yp1  = aoba_fct_cout_cell(rho_old, fx, fy, f_k_base, ny, nx, uint(iy_p1), ix, dt, inv_dx, inv_dy);
        float fl_y_self = max(fy_self, 0.0f) * (co_self * q0)    + min(fy_self, 0.0f) * (co_yp1 * q_yp1);
        float fl_y_ym1  = max(fy_ym1,  0.0f) * (co_ym1  * q_ym1) + min(fy_ym1,  0.0f) * (co_self * q0);
        float fh_y_self = fy_self * ((-q_ym1 + 7.0f * q0 + 7.0f * q_yp1 - q_yp2) * (1.0f / 12.0f));
        ay_out[qidx] = fh_y_self - fl_y_self;

        float fz_up = 0.0f;
        if (k + 1u < nz) {
            uint m = k + 1u;
            fz_up = fz[ulong(m) * M_u + tid_u];
            float fh_z;
            if (nz >= 4u && m >= 2u && m <= nz - 2u) {
                fh_z = fz_up * ((-q_km1 + 7.0f * q0 + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f));
            } else {
                fh_z = fz_up * (0.5f * (q0 + q_kp1));
            }
            az_out[az_base + ulong(m) * M_u + tid_u] = fh_z;
        }

        float dz_k = dz_c[ulong(k) * dz_cols_u + col_dz_u];
        float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx + (fl_y_self - fl_y_ym1) * inv_dy;
        float rhs_k = max(rho_old[loc] * dz_k * q0 - dt * dz_k * div_fl_h, 0.0f);
        float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
        float b_k = max(rho_new[loc], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));
        float den = (k == 0u) ? b_k : (b_k - a_k * c_star_in[loc - M_u]);
        d_prev = (k == 0u) ? (rhs_k / max(den, 1.0e-20f)) : ((rhs_k - a_k * d_prev) / max(den, 1.0e-20f));
        q_td[qidx] = d_prev;
        fz_dn = fz_up;

        q_km1 = q0;
        q0 = q_kp1;
        q_kp1 = q_kp2;
        q_kp2 = (k + 3u < nz) ? q[ulong(k + 3u) * M_u + tid_u] : q_kp1;
    }

    float q_next = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        float q_above = q_next;
        ulong loc = ulong(k) * M_u + tid_u;
        ulong qidx = q_b_base + loc;
        float d_k = q_td[qidx];
        float sol = (ki == int(nz) - 1) ? d_k : (d_k - c_star_in[loc] * q_next);
        q_next = max(sol, 0.0f);
        q_td[qidx] = q_next;
        if (k + 1u < nz) {
            float fz_m = fz[loc + M_u];
            float fl_z_impl = max(fz_m, 0.0f) * q_next + min(fz_m, 0.0f) * q_above;
            az_out[az_base + ulong(k + 1u) * M_u + tid_u] -= fl_z_impl;
        }
    }
}

kernel void crm_3d_fct_quad_flux_td_tz8(
    device const float* q0_in     [[buffer(0)]],
    device const float* q1_in     [[buffer(1)]],
    device const float* q2_in     [[buffer(2)]],
    device const float* q3_in     [[buffer(3)]],
    device const float* rho_old   [[buffer(4)]],
    device const float* rho_new   [[buffer(5)]],
    device const float* fx        [[buffer(6)]],
    device const float* fy        [[buffer(7)]],
    device const float* fz        [[buffer(8)]],
    device const float* dz_c      [[buffer(9)]],
    device const float4* td_p     [[buffer(10)]],
    device float* ax_out          [[buffer(11)]],
    device float* ay_out          [[buffer(12)]],
    device float* az_out          [[buffer(13)]],
    device float* q_td            [[buffer(14)]],
    constant ulong4& u_p0         [[buffer(15)]], // [B, nz, n_col, ny]
    constant ulong4& u_p1         [[buffer(16)]], // [nx, dz_cols, col_0, cur_b]
    constant float4& f_p          [[buffer(17)]], // [dt, dx, dy, 0]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    (void)rho_new;
    uint B = uint(u_p0.x);
    uint nz = uint(u_p0.y);
    uint n_col = uint(u_p0.z);
    uint ny = uint(u_p0.w);
    uint nx = uint(u_p1.x);
    uint dz_cols = uint(u_p1.y);
    uint col_0 = (u_p1.w > 0ul) ? uint(u_p1.z) : 0u;
    uint b_col = (u_p1.w > 0ul) ? uint(u_p1.w) : n_col;
    if (nz < 1u || nz > 64u || nx < 2u || ny < 2u) return;

    uint tx = ltid & 31u;
    uint lz = ltid >> 5u;
    uint gid_c = tg_id * 32u + tx;
    uint stride_c = ny * nx;
    uint M_full = n_col * stride_c;
    uint M_s = b_col * stride_c;
    bool active = (gid_c < B * M_s);

    uint b_u = active ? (gid_c / M_s) : 0u;
    uint tid_s = active ? (gid_c - b_u * M_s) : 0u;
    uint col_loc = active ? (tid_s / stride_c) : 0u;
    uint rem = tid_s - col_loc * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col = col_0 + col_loc;
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    uint tid_full = col * stride_c + rem;

    device const float* q = q0_in;
    switch (b_u) {
        case 1u: q = q1_in; break;
        case 2u: q = q2_in; break;
        case 3u: q = q3_in; break;
        default: break;
    }

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx);
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny);

    uint vol_s = nz * M_s;
    uint q_b_base = b_u * vol_s;
    uint az_base = b_u * (nz + 1u) * M_s;
    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;

    uint S = (nz + 7u) >> 3u;
    uint k0 = lz * S;
    uint k1 = min(nz, k0 + S);

    float alpha_r[8];
    float beta_r[8];
    float gamma_r[8];
    float rhs_r[8];
    float fh_z_r[8];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        alpha_r[s] = 0.0f;
        beta_r[s] = 1.0f;
        gamma_r[s] = 1.0f;
        rhs_r[s] = 0.0f;
        fh_z_r[s] = 0.0f;
    }

    float q_km1 = 0.0f;
    float q0 = 0.0f;
    float q_kp1 = 0.0f;
    float q_kp2 = 0.0f;
    if (active && k0 < nz) {
        q_km1 = (k0 > 0u) ? q[(k0 - 1u) * M_full + tid_full] : 0.0f;
        q0 = q[k0 * M_full + tid_full];
        q_kp1 = (k0 + 1u < nz) ? q[(k0 + 1u) * M_full + tid_full] : q0;
        q_kp2 = (k0 + 2u < nz) ? q[(k0 + 2u) * M_full + tid_full] : q_kp1;
    }

    uint has_q = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        uint k = k0 + s;
        if (active && k < k1) {
            uint loc_f = k * M_full + tid_full;
            uint qidx_s = q_b_base + k * M_s + tid_s;
            uint f_k_base = k * M_full + col * stride_c;

            float q_xm1 = q[f_k_base + iy * nx + ix_m1];
            float q_xp1 = q[f_k_base + iy * nx + ix_p1];
            float q_xp2 = q[f_k_base + iy * nx + ix_p2];
            float q_ym1 = q[f_k_base + iy_m1 * nx + ix];
            float q_yp1 = q[f_k_base + iy_p1 * nx + ix];
            float q_yp2 = q[f_k_base + iy_p2 * nx + ix];

            if (q0 == 0.0f && q_km1 == 0.0f && q_kp1 == 0.0f && q_kp2 == 0.0f
                && q_xm1 == 0.0f && q_xp1 == 0.0f && q_xp2 == 0.0f
                && q_ym1 == 0.0f && q_yp1 == 0.0f && q_yp2 == 0.0f) {
                ax_out[qidx_s] = 0.0f;
                ay_out[qidx_s] = 0.0f;
                fh_z_r[s] = 0.0f;
                rhs_r[s] = 0.0f;
            } else {
                has_q = 1u;
                float co_self = aoba_fct_cout_cell(rho_old, fx, fy, ulong(f_k_base), ny, nx, iy, ix, dt, inv_dx, inv_dy);
                float co_xm1  = aoba_fct_cout_cell(rho_old, fx, fy, ulong(f_k_base), ny, nx, iy, ix_m1, dt, inv_dx, inv_dy);
                float co_xp1  = aoba_fct_cout_cell(rho_old, fx, fy, ulong(f_k_base), ny, nx, iy, ix_p1, dt, inv_dx, inv_dy);
                float co_ym1  = aoba_fct_cout_cell(rho_old, fx, fy, ulong(f_k_base), ny, nx, iy_m1, ix, dt, inv_dx, inv_dy);
                float co_yp1  = aoba_fct_cout_cell(rho_old, fx, fy, ulong(f_k_base), ny, nx, iy_p1, ix, dt, inv_dx, inv_dy);
                float fx_self = fx[loc_f];
                float fx_xm1  = fx[f_k_base + iy * nx + ix_m1];
                float fl_x_self = max(fx_self, 0.0f) * (co_self * q0)    + min(fx_self, 0.0f) * (co_xp1 * q_xp1);
                float fl_x_xm1  = max(fx_xm1,  0.0f) * (co_xm1  * q_xm1) + min(fx_xm1,  0.0f) * (co_self * q0);
                float fh_x_self = fx_self * ((-q_xm1 + 7.0f * q0 + 7.0f * q_xp1 - q_xp2) * (1.0f / 12.0f));
                ax_out[qidx_s] = fh_x_self - fl_x_self;

                float fy_self = fy[loc_f];
                float fy_ym1  = fy[f_k_base + iy_m1 * nx + ix];
                float fl_y_self = max(fy_self, 0.0f) * (co_self * q0)    + min(fy_self, 0.0f) * (co_yp1 * q_yp1);
                float fl_y_ym1  = max(fy_ym1,  0.0f) * (co_ym1  * q_ym1) + min(fy_ym1,  0.0f) * (co_self * q0);
                float fh_y_self = fy_self * ((-q_ym1 + 7.0f * q0 + 7.0f * q_yp1 - q_yp2) * (1.0f / 12.0f));
                ay_out[qidx_s] = fh_y_self - fl_y_self;

                float fh_z = 0.0f;
                if (k + 1u < nz) {
                    uint m = k + 1u;
                    float fz_up = fz[m * M_full + tid_full];
                    if (nz >= 4u && m >= 2u && m <= nz - 2u) {
                        fh_z = fz_up * ((-q_km1 + 7.0f * q0 + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f));
                    } else {
                        fh_z = fz_up * (0.5f * (q0 + q_kp1));
                    }
                }
                fh_z_r[s] = fh_z;

                float dz_k = dz_c[k * dz_cols + col_dz];
                float div_fl_h = (fl_x_self - fl_x_xm1) * inv_dx + (fl_y_self - fl_y_ym1) * inv_dy;
                rhs_r[s] = max(rho_old[loc_f] * dz_k * q0 - dt * dz_k * div_fl_h, 0.0f);
            }

            q_km1 = q0;
            q0 = q_kp1;
            q_kp1 = q_kp2;
            q_kp2 = (k + 3u < nz) ? q[(k + 3u) * M_full + tid_full] : q_kp1;
        }
    }

    threadgroup float sm_s0[256];
    threadgroup float sm_s1[256];

    sm_s0[ltid] = float(has_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float col_any = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        col_any += sm_s0[p * 32u + tx];
    }
    bool col_wet = (active && col_any > 0.0f);
    if (col_wet) {
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            uint k = k0 + s;
            if (k < k1) {
                float4 td = td_p[k * M_full + tid_full];
                alpha_r[s] = rhs_r[s] * td.z;
                beta_r[s] = td.x;
                gamma_r[s] = td.y;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float A_loc = 1.0f;
    float B_loc = 0.0f;
    if (col_wet) {
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (k0 + s < k1) {
                A_loc = beta_r[s] * A_loc;
                B_loc = fma(beta_r[s], B_loc, alpha_r[s]);
            }
        }
    }
    sm_s0[ltid] = A_loc;
    sm_s1[ltid] = B_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float C_loc = 1.0f;
    float D_loc = 0.0f;
    if (active && k0 < nz && col_wet) {
        float d_run = 0.0f;
        for (uint p = 0u; p < lz; ++p) {
            uint up = p * 32u + tx;
            d_run = fma(sm_s0[up], d_run, sm_s1[up]);
        }
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (k0 + s < k1) {
                d_run = fma(beta_r[s], d_run, alpha_r[s]);
                alpha_r[s] = d_run;
            } else {
                alpha_r[s] = 0.0f;
            }
        }

        #pragma unroll
        for (int si = 7; si >= 0; --si) {
            uint s = uint(si);
            if (k0 + s < k1) {
                C_loc = gamma_r[s] * C_loc;
                D_loc = fma(gamma_r[s], D_loc, alpha_r[s]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm_s0[ltid] = C_loc;
    sm_s1[ltid] = D_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active || k0 >= nz) return;
    if (!col_wet) {
        if (lz == 0u) {
            az_out[az_base + tid_s] = 0.0f;
            az_out[az_base + nz * M_s + tid_s] = 0.0f;
        }
        for (uint s = 0u; s < 8u; ++s) {
            uint k = k0 + s;
            if (k < k1) {
                q_td[q_b_base + k * M_s + tid_s] = 0.0f;
                if (k + 1u < nz) {
                    az_out[az_base + (k + 1u) * M_s + tid_s] = 0.0f;
                }
            }
        }
        return;
    }

    if (lz == 0u) {
        az_out[az_base + tid_s] = 0.0f;
        az_out[az_base + nz * M_s + tid_s] = 0.0f;
    }
    float q_above = 0.0f;
    for (int pi = 7; pi > int(lz); --pi) {
        uint up = uint(pi) * 32u + tx;
        q_above = fma(sm_s0[up], q_above, sm_s1[up]);
    }
    q_above = max(q_above, 0.0f);
    #pragma unroll
    for (int si = 7; si >= 0; --si) {
        uint s = uint(si);
        uint k = k0 + s;
        if (k < k1) {
            uint qidx_s = q_b_base + k * M_s + tid_s;
            float q_cur_sol = max(fma(gamma_r[s], q_above, alpha_r[s]), 0.0f);
            q_td[qidx_s] = q_cur_sol;
            if (k + 1u < nz) {
                float fz_m = fz[(k + 1u) * M_full + tid_full];
                float fl_z_impl = max(fz_m, 0.0f) * q_cur_sol + min(fz_m, 0.0f) * q_above;
                az_out[az_base + (k + 1u) * M_s + tid_s] = fh_z_r[s] - fl_z_impl;
            }
            q_above = q_cur_sol;
        }
    }
}

kernel void crm_3d_fct_rk3_delta(
    device const float* q0_in     [[buffer(0)]],
    device const float* q1_in     [[buffer(1)]],
    device const float* q2_in     [[buffer(2)]],
    device const float* q3_in     [[buffer(3)]],
    device const float* d_in      [[buffer(4)]],
    device const float* rho_old   [[buffer(5)]],
    device const float* rho_new   [[buffer(6)]],
    device const float* fx        [[buffer(7)]],
    device const float* fy        [[buffer(8)]],
    device const float* fz        [[buffer(9)]],
    device const float* dz_c      [[buffer(10)]],
    device float* d_out           [[buffer(11)]],
    constant ulong4& u_p0         [[buffer(12)]], // [B, nz, n_col, ny]
    constant ulong4& u_p1         [[buffer(13)]], // [nx, dz_cols, use_d, 0]
    constant float4& f_p          [[buffer(14)]], // [frac * dt, dx, dy, frac]
    uint gid [[thread_position_in_grid]])
{
    // AOBA Formulation Eq. (8.7j), RK3 predictor stage of the tracer: d_out = q* - q, with q* advanced over frac * dt by the centred fluxes of q + d_in.
    uint nz = uint(u_p0.y);
    uint ny = uint(u_p0.w);
    uint nx = uint(u_p1.x);
    uint dz_cols = uint(u_p1.y);
    bool use_d = (u_p1.z > 0ul);
    uint S = ny * nx;
    uint M = uint(u_p0.z) * S;
    uint vol = nz * M;
    if (gid >= uint(u_p0.x) * vol) return;
    uint b = gid / vol;
    uint loc = gid - b * vol;
    uint k = loc / M;
    uint tid = loc - k * M;
    uint col = tid / S;
    uint rem = tid - col * S;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    device const float* q = q0_in;
    switch (b) {
        case 1u: q = q1_in; break;
        case 2u: q = q2_in; break;
        case 3u: q = q3_in; break;
        default: break;
    }
    uint r0 = k * M + col * S + iy * nx;
    uint c0 = k * M + col * S + ix;
    uint db = b * vol;
    float qx[5];
    float qy[5];
    float qz[5];
    for (uint j = 0u; j < 5u; ++j) {
        uint lx = r0 + (ix + nx + nx + j - 2u) % nx;
        uint ly = c0 + ((iy + ny + ny + j - 2u) % ny) * nx;
        qx[j] = q[lx] + (use_d ? d_in[db + lx] : 0.0f);
        qy[j] = q[ly] + (use_d ? d_in[db + ly] : 0.0f);
        bool in_z = (k + j >= 2u) && (k + j - 2u < nz);
        uint lz = in_z ? (loc + j * M - 2u * M) : loc;
        qz[j] = in_z ? (q[lz] + (use_d ? d_in[db + lz] : 0.0f)) : 0.0f;
    }
    float c12 = 1.0f / 12.0f;
    float gx1 = fx[loc] * ((-qx[1] + 7.0f * qx[2] + 7.0f * qx[3] - qx[4]) * c12);
    float gx0 = fx[r0 + ((ix > 0u) ? (ix - 1u) : (nx - 1u))] * ((-qx[0] + 7.0f * qx[1] + 7.0f * qx[2] - qx[3]) * c12);
    float gy1 = fy[loc] * ((-qy[1] + 7.0f * qy[2] + 7.0f * qy[3] - qy[4]) * c12);
    float gy0 = fy[c0 + ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx] * ((-qy[0] + 7.0f * qy[1] + 7.0f * qy[2] - qy[3]) * c12);
    float gz1 = 0.0f;
    float gz0 = 0.0f;
    if (k + 1u < nz) {
        bool hi = (nz >= 4u && k >= 1u && k + 3u <= nz);
        gz1 = fz[loc + M] * (hi ? ((-qz[1] + 7.0f * qz[2] + 7.0f * qz[3] - qz[4]) * c12) : (0.5f * (qz[2] + qz[3])));
    }
    if (k > 0u) {
        bool hi = (nz >= 4u && k >= 2u && k + 2u <= nz);
        gz0 = fz[loc] * (hi ? ((-qz[0] + 7.0f * qz[1] + 7.0f * qz[2] - qz[3]) * c12) : (0.5f * (qz[1] + qz[2])));
    }
    float dz_k = dz_c[k * dz_cols + ((dz_cols > 1u) ? col : 0u)];
    float div = (gx1 - gx0) / f_p.y + (gy1 - gy0) / f_p.z + (gz1 - gz0) / dz_k;
    float drho = f_p.w * (rho_new[loc] - rho_old[loc]);
    d_out[gid] = -(f_p.x * div + drho * q[loc]) / max(rho_old[loc] + drho, 1.0e-8f);
}

kernel void crm_3d_fct_rk3_flux_add(
    device const float* d_in      [[buffer(0)]],
    device const float* fx        [[buffer(1)]],
    device const float* fy        [[buffer(2)]],
    device const float* fz        [[buffer(3)]],
    device float* ax              [[buffer(4)]],
    device float* ay              [[buffer(5)]],
    device float* az              [[buffer(6)]],
    constant ulong4& u_p0         [[buffer(7)]], // [B, nz, n_col, ny]
    constant ulong4& u_p1         [[buffer(8)]], // [nx, 0, 0, 0]
    uint gid [[thread_position_in_grid]])
{
    // Centred fluxes are linear in q: adding those of d = q* - q turns F_high(q) - F_low into F_high(q*) - F_low.
    uint nz = uint(u_p0.y);
    uint ny = uint(u_p0.w);
    uint nx = uint(u_p1.x);
    uint S = ny * nx;
    uint M = uint(u_p0.z) * S;
    uint vol = nz * M;
    if (gid >= uint(u_p0.x) * vol) return;
    uint b = gid / vol;
    uint loc = gid - b * vol;
    uint k = loc / M;
    uint tid = loc - k * M;
    uint col = tid / S;
    uint rem = tid - col * S;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint r0 = b * vol + k * M + col * S + iy * nx;
    uint c0 = b * vol + k * M + col * S + ix;
    float c12 = 1.0f / 12.0f;
    float d0 = d_in[gid];
    ax[gid] += fx[loc] * ((-d_in[r0 + (ix + nx - 1u) % nx] + 7.0f * d0 + 7.0f * d_in[r0 + (ix + 1u) % nx] - d_in[r0 + (ix + 2u) % nx]) * c12);
    ay[gid] += fy[loc] * ((-d_in[c0 + ((iy + ny - 1u) % ny) * nx] + 7.0f * d0 + 7.0f * d_in[c0 + ((iy + 1u) % ny) * nx] - d_in[c0 + ((iy + 2u) % ny) * nx]) * c12);
    if (k + 1u < nz) {
        float dv = 0.5f * (d0 + d_in[gid + M]);
        if (nz >= 4u && k >= 1u && k + 3u <= nz) {
            dv = (-d_in[gid - M] + 7.0f * d0 + 7.0f * d_in[gid + M] - d_in[gid + 2u * M]) * c12;
        }
        az[b * (nz + 1u) * M + (k + 1u) * M + tid] += fz[loc + M] * dv;
    }
}

kernel void crm_3d_fct_quad_bounds_ratios(
    device const float* q0_in     [[buffer(0)]],
    device const float* q1_in     [[buffer(1)]],
    device const float* q2_in     [[buffer(2)]],
    device const float* q3_in     [[buffer(3)]],
    device const float* q_td      [[buffer(4)]],
    device const float* rho_new   [[buffer(5)]],
    device const float* ax        [[buffer(6)]],
    device const float* ay        [[buffer(7)]],
    device const float* az        [[buffer(8)]],
    device const float* dz_c      [[buffer(9)]],
    device uint* r_pm             [[buffer(10)]],
    constant ulong4& u_p0         [[buffer(11)]],
    constant ulong4& u_p1         [[buffer(12)]], // [nx, dz_cols, col_0, cur_b]
    constant float4& f_p          [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    uint B = uint(u_p0.x);
    uint nz = uint(u_p0.y);
    uint n_col = uint(u_p0.z);
    uint ny = uint(u_p0.w);
    uint nx = uint(u_p1.x);
    uint dz_cols = uint(u_p1.y);
    uint col_0 = (u_p1.w > 0ul) ? uint(u_p1.z) : 0u;
    uint b_col = (u_p1.w > 0ul) ? uint(u_p1.w) : n_col;
    uint gid_u = uint(gid);

    uint stride_c = ny * nx;
    uint M_full = n_col * stride_c;
    uint M_s = b_col * stride_c;
    uint vol_s = nz * M_s;
    if (gid_u >= vol_s) return;

    uint k = gid_u / M_s;
    uint tid_s = gid_u - k * M_s;
    uint col_loc = tid_s / stride_c;
    uint rem = tid_s - col_loc * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col = col_0 + col_loc;
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    uint tid_full = col * stride_c + rem;
    uint loc_full = k * M_full + tid_full;

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint km1 = (k > 0u) ? (k - 1u) : 0u;
    uint kp1 = (k + 1u < nz) ? (k + 1u) : (nz - 1u);

    uint k_loc_f = k * M_full + col * stride_c;
    uint f_xm1 = k_loc_f + iy * nx + ix_m1;
    uint f_xp1 = k_loc_f + iy * nx + ix_p1;
    uint f_ym1 = k_loc_f + iy_m1 * nx + ix;
    uint f_yp1 = k_loc_f + iy_p1 * nx + ix;
    uint f_km1 = km1 * M_full + tid_full;
    uint f_kp1 = kp1 * M_full + tid_full;

    uint k_loc_s0 = k * M_s + col_loc * stride_c;
    uint s_xm1_0 = k_loc_s0 + iy * nx + ix_m1;
    uint s_xp1_0 = k_loc_s0 + iy * nx + ix_p1;
    uint s_ym1_0 = k_loc_s0 + iy_m1 * nx + ix;
    uint s_yp1_0 = k_loc_s0 + iy_p1 * nx + ix;
    uint s_km1_0 = km1 * M_s + tid_s;
    uint s_kp1_0 = kp1 * M_s + tid_s;

    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;
    float inv_dz = 1.0f / dz_c[k * dz_cols + col_dz];
    float rho_safe = max(rho_new[loc_full], 1.0e-8f);
    float eps = 1.0e-20f;
    uint az_stride_s = (nz + 1u) * M_s;
    uint az_k0_s = k * M_s + tid_s;
    uint az_k1_s = (k + 1u) * M_s + tid_s;

    #pragma unroll
    for (uint b_u = 0u; b_u < 4u; ++b_u) {
        if (b_u >= B) break;
        device const float* q = (b_u == 0u) ? q0_in : ((b_u == 1u) ? q1_in : ((b_u == 2u) ? q2_in : q3_in));
        uint q_base_s = b_u * vol_s;
        uint loc_s_b = q_base_s + gid_u;

        float q0 = q[loc_full];
        float qtd0 = q_td[loc_s_b];
        float q_max = max(q0, qtd0);
        float q_min = min(q0, qtd0);

        float q_fxm1 = q[f_xm1]; float t_sxm1 = q_td[q_base_s + s_xm1_0];
        float q_fxp1 = q[f_xp1]; float t_sxp1 = q_td[q_base_s + s_xp1_0];
        float q_fym1 = q[f_ym1]; float t_sym1 = q_td[q_base_s + s_ym1_0];
        float q_fyp1 = q[f_yp1]; float t_syp1 = q_td[q_base_s + s_yp1_0];
        float q_fkm1 = q[f_km1]; float t_skm1 = q_td[q_base_s + s_km1_0];
        float q_fkp1 = q[f_kp1]; float t_skp1 = q_td[q_base_s + s_kp1_0];

        q_max = max(q_max, max(q_fxm1, t_sxm1));
        q_max = max(q_max, max(q_fxp1, t_sxp1));
        q_max = max(q_max, max(q_fym1, t_sym1));
        q_max = max(q_max, max(q_fyp1, t_syp1));
        q_max = max(q_max, max(q_fkm1, t_skm1));
        q_max = max(q_max, max(q_fkp1, t_skp1));

        q_min = min(q_min, min(q_fxm1, t_sxm1));
        q_min = min(q_min, min(q_fxp1, t_sxp1));
        q_min = min(q_min, min(q_fym1, t_sym1));
        q_min = min(q_min, min(q_fyp1, t_syp1));
        q_min = min(q_min, min(q_fkm1, t_skm1));
        q_min = min(q_min, min(q_fkp1, t_skp1));

        if (f_p.w > 0.5f) { // positivity limit only: no upper bound, lower bound zero
            q_max = 1.0e30f;
            q_min = 0.0f;
        }
        if (q_max == 0.0f && q_min == 0.0f) {
            r_pm[loc_s_b] = 0u;
            continue;
        }

        float ax_s = ax[loc_s_b];
        float ax_m = ax[q_base_s + s_xm1_0];
        float ay_s = ay[loc_s_b];
        float ay_m = ay[q_base_s + s_ym1_0];
        uint az_base_s = b_u * az_stride_s;
        float az_dn = az[az_base_s + az_k0_s];
        float az_up = az[az_base_s + az_k1_s];

        float p_plus = dt * (
            (max(ax_m, 0.0f) - min(ax_s, 0.0f)) * inv_dx
            + (max(ay_m, 0.0f) - min(ay_s, 0.0f)) * inv_dy
            + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz
        );
        float p_minus = dt * (
            (max(ax_s, 0.0f) - min(ax_m, 0.0f)) * inv_dx
            + (max(ay_s, 0.0f) - min(ay_m, 0.0f)) * inv_dy
            + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz
        );

        float q_plus = rho_safe * max(q_max - qtd0, 0.0f);
        float q_minus = rho_safe * max(qtd0 - q_min, 0.0f);
        float rp = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f;
        float rm = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;
        r_pm[loc_s_b] = pack_u16_2(rp, rm);
    }
}

kernel void crm_3d_fct_quad_limit_apply(
    device const float* q_td      [[buffer(0)]],
    device const float* rho_new   [[buffer(1)]],
    device const float* ax        [[buffer(2)]],
    device const float* ay        [[buffer(3)]],
    device const float* az        [[buffer(4)]],
    device const uint* r_pm       [[buffer(5)]],
    device const float* dz_c      [[buffer(6)]],
    device float* q0_out          [[buffer(7)]],
    device float* q1_out          [[buffer(8)]],
    device float* q2_out          [[buffer(9)]],
    device float* q3_out          [[buffer(10)]],
    constant ulong4& u_p0         [[buffer(11)]],
    constant ulong4& u_p1         [[buffer(12)]], // [nx, dz_cols, col_0, cur_b]
    constant float4& f_p          [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    uint B = uint(u_p0.x);
    uint nz = uint(u_p0.y);
    uint n_col = uint(u_p0.z);
    uint ny = uint(u_p0.w);
    uint nx = uint(u_p1.x);
    uint dz_cols = uint(u_p1.y);
    uint col_0 = (u_p1.w > 0ul) ? uint(u_p1.z) : 0u;
    uint b_col = (u_p1.w > 0ul) ? uint(u_p1.w) : n_col;
    uint gid_u = uint(gid);

    uint stride_c = ny * nx;
    uint M_full = n_col * stride_c;
    uint M_s = b_col * stride_c;
    uint vol_s = nz * M_s;
    if (gid_u >= vol_s) return;

    uint k = gid_u / M_s;
    uint tid_s = gid_u - k * M_s;
    uint col_loc = tid_s / stride_c;
    uint rem = tid_s - col_loc * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col = col_0 + col_loc;
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    uint loc_full = k * M_full + col * stride_c + rem;

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;

    uint base_k_s0 = k * M_s + col_loc * stride_c;
    uint s_xm1_0 = base_k_s0 + iy * nx + ix_m1;
    uint s_xp1_0 = base_k_s0 + iy * nx + ix_p1;
    uint s_ym1_0 = base_k_s0 + iy_m1 * nx + ix;
    uint s_yp1_0 = base_k_s0 + iy_p1 * nx + ix;

    float dt = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;
    float inv_dz = 1.0f / dz_c[k * dz_cols + col_dz];
    float rho_safe = max(rho_new[loc_full], 1.0e-8f);
    float dt_inv_rho = dt / rho_safe;
    uint az_stride_s = (nz + 1u) * M_s;
    uint az_k0_s = k * M_s + tid_s;
    uint az_k1_s = (k + 1u) * M_s + tid_s;
    bool has_dn = (k > 0u);
    bool has_up = (k + 1u < nz);

    #pragma unroll
    for (uint b_u = 0u; b_u < 4u; ++b_u) {
        if (b_u >= B) break;
        device float* q_out = (b_u == 0u) ? q0_out : ((b_u == 1u) ? q1_out : ((b_u == 2u) ? q2_out : q3_out));
        uint q_base_s = b_u * vol_s;
        uint loc_s_b = q_base_s + gid_u;

        uint rpm0_u = r_pm[loc_s_b];
        if (rpm0_u == 0u) {
            q_out[loc_full] = max(q_td[loc_s_b], 0.0f);
            continue;
        }
        float2 rpm0 = unpack_u16_2(rpm0_u);
        float rp_0 = rpm0.x;
        float rm_0 = rpm0.y;

        uint idx_xm1 = q_base_s + s_xm1_0;
        uint idx_xp1 = q_base_s + s_xp1_0;
        uint idx_ym1 = q_base_s + s_ym1_0;
        uint idx_yp1 = q_base_s + s_yp1_0;

        float ax_s = ax[loc_s_b];
        float ax_m = ax[idx_xm1];
        float2 rpm_xp1 = unpack_u16_2(r_pm[idx_xp1]);
        float2 rpm_xm1 = unpack_u16_2(r_pm[idx_xm1]);
        float cx_s = (ax_s >= 0.0f) ? min(rm_0, rpm_xp1.x) : min(rp_0, rpm_xp1.y);
        float cx_m = (ax_m >= 0.0f) ? min(rpm_xm1.y, rp_0) : min(rpm_xm1.x, rm_0);

        float ay_s = ay[loc_s_b];
        float ay_m = ay[idx_ym1];
        float2 rpm_yp1 = unpack_u16_2(r_pm[idx_yp1]);
        float2 rpm_ym1 = unpack_u16_2(r_pm[idx_ym1]);
        float cy_s = (ay_s >= 0.0f) ? min(rm_0, rpm_yp1.x) : min(rp_0, rpm_yp1.y);
        float cy_m = (ay_m >= 0.0f) ? min(rpm_ym1.y, rp_0) : min(rpm_ym1.x, rm_0);

        uint az_base = b_u * az_stride_s;
        float az_dn_lim = 0.0f;
        float az_up_lim = 0.0f;
        if (has_dn) {
            float az_dn = az[az_base + az_k0_s];
            float2 rpm_km1 = unpack_u16_2(r_pm[loc_s_b - M_s]);
            float cz_dn = (az_dn >= 0.0f) ? min(rpm_km1.y, rp_0) : min(rpm_km1.x, rm_0);
            az_dn_lim = cz_dn * az_dn;
        }
        if (has_up) {
            float az_up = az[az_base + az_k1_s];
            float2 rpm_kp1 = unpack_u16_2(r_pm[loc_s_b + M_s]);
            float cz_up = (az_up >= 0.0f) ? min(rm_0, rpm_kp1.x) : min(rp_0, rpm_kp1.y);
            az_up_lim = cz_up * az_up;
        }

        float div_anti = (cx_s * ax_s - cx_m * ax_m) * inv_dx
                       + (cy_s * ay_s - cy_m * ay_m) * inv_dy
                       + (az_up_lim - az_dn_lim) * inv_dz;
        q_out[loc_full] = max(q_td[loc_s_b] - dt_inv_rho * div_anti, 0.0f);
    }
}

kernel void crm_3d_fct_11_tg(
    device const float* q0_in     [[buffer(0)]],  device const float* q1_in   [[buffer(1)]],
    device const float* q2_in     [[buffer(2)]],  device const float* q3_in   [[buffer(3)]],
    device const float* q4_in     [[buffer(4)]],  device const float* q5_in   [[buffer(5)]],
    device const float* q6_in     [[buffer(6)]],  device const float* q7_in   [[buffer(7)]],
    device const float* q8_in     [[buffer(8)]],  device const float* q9_in   [[buffer(9)]],
    device const float* q10_in    [[buffer(10)]],
    device const float* rho_old   [[buffer(11)]], device const float* rho_new [[buffer(12)]],
    device const float* fx        [[buffer(13)]], device const float* fy      [[buffer(14)]],
    device const float* fz        [[buffer(15)]], device const float* dz_c    [[buffer(16)]],
    device const float* c_star_in [[buffer(17)]],
    device float* q0_out          [[buffer(18)]], device float* q1_out        [[buffer(19)]],
    device float* q2_out          [[buffer(20)]], device float* q3_out        [[buffer(21)]],
    device float* q4_out          [[buffer(22)]], device float* q5_out        [[buffer(23)]],
    device float* q6_out          [[buffer(24)]], device float* q7_out        [[buffer(25)]],
    device float* q8_out          [[buffer(26)]], device float* q9_out        [[buffer(27)]],
    device float* q10_out         [[buffer(28)]],
    constant ulong4& u_p0         [[buffer(29)]], // [(n_col<<32)|dz_cols, (nz<<40)|(n_tr<<32)|(ny<<16)|nx, (dt_bits<<32)|dx_bits, dy_bits]
    uint lid                      [[thread_position_in_threadgroup]],
    uint tg_id                    [[threadgroup_position_in_grid]])
{
    ulong n_col_u = u_p0.x >> 32;
    ulong dz_cols_u = u_p0.x & 0xfffffffful;
    uint nz = uint((u_p0.y >> 40) & 0xfful);
    uint n_tr = uint((u_p0.y >> 32) & 0xfful);
    uint ny = uint((u_p0.y >> 16) & 0xfffful);
    uint nx = uint(u_p0.y & 0xfffful);
    uint stride_c = ny * nx;
    uint bdim = (stride_c <= 256u) ? stride_c : ((stride_c == 576u) ? 192u : ((stride_c <= 1024u) ? 256u : 416u));
    if (lid >= bdim || nz == 0u || nz > 64u || ny < 2u || nx < 2u || stride_c > 1600u) return;

    ulong tg_u = ulong(tg_id);
    ulong col_u = tg_u / ulong(n_tr);
    uint b = uint(tg_u - col_u * ulong(n_tr));
    if (col_u >= n_col_u || b >= n_tr) return;

    device const float* q_in = q0_in;
    device float* q_out = q0_out;
    switch (b) {
        case 1u:  q_in = q1_in;  q_out = q1_out;  break;
        case 2u:  q_in = q2_in;  q_out = q2_out;  break;
        case 3u:  q_in = q3_in;  q_out = q3_out;  break;
        case 4u:  q_in = q4_in;  q_out = q4_out;  break;
        case 5u:  q_in = q5_in;  q_out = q5_out;  break;
        case 6u:  q_in = q6_in;  q_out = q6_out;  break;
        case 7u:  q_in = q7_in;  q_out = q7_out;  break;
        case 8u:  q_in = q8_in;  q_out = q8_out;  break;
        case 9u:  q_in = q9_in;  q_out = q9_out;  break;
        case 10u: q_in = q10_in; q_out = q10_out; break;
        default: break;
    }

    ulong M_u = n_col_u * ulong(stride_c);
    ulong col_base_u = col_u * ulong(stride_c);
    ulong col_dz_u = (dz_cols_u > 1ul) ? col_u : 0ul;

    union { uint u; float f; } c_dt, c_dx, c_dy;
    c_dt.u = uint(u_p0.z >> 32);
    c_dx.u = uint(u_p0.z & 0xfffffffful);
    c_dy.u = uint(u_p0.w & 0xfffffffful);
    float dt = c_dt.f;
    float inv_dx = 1.0f / c_dx.f;
    float inv_dy = 1.0f / c_dy.f;
    float eps = 1.0e-20f;

    threadgroup float sm0[1600];
    threadgroup float sm1[1600];
    threadgroup float sm2[1600];
    threadgroup float sm3[1600];
    threadgroup float sm4[1600];

    if (b >= 1u) {
        uint has_nz = 0u;
        for (uint k = 0u; k < nz; ++k) {
            ulong k_off = ulong(k) * M_u + col_base_u;
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint cp = lid + p * bdim;
                if (cp < stride_c && q_in[k_off + ulong(cp)] != 0.0f) {
                    has_nz = 1u;
                }
            }
        }
        sm0[lid] = float(has_nz);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 256u; st >= 1u; st >>= 1u) {
            if (lid < st && lid + st < bdim) {
                sm0[lid] += sm0[lid + st];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        bool col_zero = (sm0[0] == 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col_zero) {
            for (uint k = 0u; k < nz; ++k) {
                ulong k_off = ulong(k) * M_u + col_base_u;
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {
                    uint cp = lid + p * bdim;
                    if (cp < stride_c) {
                        q_out[k_off + ulong(cp)] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    uint lx_mp[4], lx_p2y[4], ly_p12[4];
    float fz_dn_p[4], d_prev_p[4];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint cp = lid + p * bdim;
        fz_dn_p[p] = 0.0f;
        d_prev_p[p] = 0.0f;
        if (cp < stride_c) {
            uint iy = cp / nx;
            uint ix = cp - iy * nx;
            uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
            uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
            uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx);
            uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
            uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
            uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny);
            lx_mp[p] = ((iy * nx + ix_m1) & 0xFFFFu) | (((iy * nx + ix_p1) & 0xFFFFu) << 16);
            lx_p2y[p] = ((iy * nx + ix_p2) & 0xFFFFu) | (((iy_m1 * nx + ix) & 0xFFFFu) << 16);
            ly_p12[p] = ((iy_p1 * nx + ix) & 0xFFFFu) | (((iy_p2 * nx + ix) & 0xFFFFu) << 16);
        } else {
            lx_mp[p] = 0u; lx_p2y[p] = 0u; ly_p12[p] = 0u;
        }
    }

    // Pass 1: 3D donor-cell horizontal flux + implicit vertical Thomas forward sweep (d_prev stored in q_out)
    for (uint k = 0u; k < nz; ++k) {
        ulong k_off = ulong(k) * M_u + col_base_u;
        float dz_k = dz_c[ulong(k) * dz_cols_u + col_dz_u];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                uint iy_c = cp / nx;
                uint ix_c = cp - iy_c * nx;
                float co_s = aoba_fct_cout_cell(rho_old, fx, fy, k_off, ny, nx, iy_c, ix_c, dt, inv_dx, inv_dy);
                sm0[cp] = q_in[loc];
                sm3[cp] = co_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                uint cp_xp1 = lx_mp[p] >> 16;
                uint cp_yp1 = ly_p12[p] & 0xFFFFu;
                float q_eff_k = sm0[cp] * sm3[cp];
                float fx_s = fx[loc];
                float fy_s = fy[loc];
                sm1[cp] = max(fx_s, 0.0f) * q_eff_k + min(fx_s, 0.0f) * (sm0[cp_xp1] * sm3[cp_xp1]);
                sm2[cp] = max(fy_s, 0.0f) * q_eff_k + min(fy_s, 0.0f) * (sm0[cp_yp1] * sm3[cp_yp1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                float q_k = sm0[cp];
                float div_fl_h = (sm1[cp] - sm1[lx_mp[p] & 0xFFFFu]) * inv_dx
                               + (sm2[cp] - sm2[lx_p2y[p] >> 16]) * inv_dy;
                float fz_dn = fz_dn_p[p];
                float fz_up = (k + 1u < nz) ? fz[loc + M_u] : 0.0f;
                float rhs_k = max(rho_old[loc] * dz_k * q_k - dt * dz_k * div_fl_h, 0.0f);
                float a_k = (k > 0u) ? (-dt * max(fz_dn, 0.0f)) : 0.0f;
                float b_k = max(rho_new[loc], 1.0e-8f) * dz_k + dt * (max(fz_up, 0.0f) - min(fz_dn, 0.0f));
                float den = (k == 0u) ? b_k : (b_k - a_k * c_star_in[loc - M_u]);
                float dp_v = (k == 0u) ? (rhs_k / max(den, 1.0e-20f)) : ((rhs_k - a_k * d_prev_p[p]) / max(den, 1.0e-20f));
                fz_dn_p[p] = fz_up;
                d_prev_p[p] = dp_v;
                q_out[loc] = dp_v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: Column backward Thomas sweep -> q_out stores q_td temporarily
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        d_prev_p[p] = 0.0f; // reuse as q_next
    }
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        ulong k_off = ulong(k) * M_u + col_base_u;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                float sol = (ki == int(nz) - 1) ? q_out[loc] : (q_out[loc] - c_star_in[loc] * d_prev_p[p]);
                float q_td = max(sol, 0.0f);
                d_prev_p[p] = q_td;
                q_out[loc] = q_td;
            }
        }
    }

    // Pass 3: Zero-local-array 1-layer lagged Zalesak 3D bounds/ratios + limited antidiffusive update
    float qhi_prev_p[4], qlo_prev_p[4], rp_prev_p[4], rm_prev_p[4];
    float ax0_prev_p[4], ay0_prev_p[4], q_td_prev_p[4], rho_safe_prev_p[4], inv_dz_prev_p[4];
    float az_dn_p[4], az_lim_dn_p[4];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint cp = lid + p * bdim;
        if (cp < stride_c) {
            ulong loc0 = col_base_u + ulong(cp);
            float qo0 = q_in[loc0];
            float qt0 = q_out[loc0];
            qhi_prev_p[p] = max(qo0, qt0);
            qlo_prev_p[p] = min(qo0, qt0);
        } else {
            qhi_prev_p[p] = 0.0f; qlo_prev_p[p] = 0.0f;
        }
        rp_prev_p[p] = 1.0f; rm_prev_p[p] = 1.0f;
        ax0_prev_p[p] = 0.0f; ay0_prev_p[p] = 0.0f;
        q_td_prev_p[p] = 0.0f; rho_safe_prev_p[p] = 1.0f; inv_dz_prev_p[p] = 1.0f;
        az_dn_p[p] = 0.0f; az_lim_dn_p[p] = 0.0f;
    }

    for (uint k = 0u; k < nz; ++k) {
        ulong k_off = ulong(k) * M_u + col_base_u;
        float inv_dz_cur = 1.0f / dz_c[ulong(k) * dz_cols_u + col_dz_u];
        float qo_p[4], qtd_p[4], az_up_p[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                float qo = q_in[loc];
                float qt = q_out[loc];
                qo_p[p] = qo;
                qtd_p[p] = qt;
                sm0[cp] = max(qo, qt);
                sm1[cp] = min(qo, qt);
                sm2[cp] = qo;
                if (k >= 1u) {
                    sm3[cp] = rp_prev_p[p];
                    sm4[cp] = rm_prev_p[p];
                }
            } else {
                qo_p[p] = 0.0f; qtd_p[p] = 0.0f;
            }
            az_up_p[p] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ax0_p[4], ay0_p[4], ax_lim_p[4], ay_lim_p[4], q_max_p[4], q_min_p[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                uint lxm = lx_mp[p] & 0xFFFFu;
                uint lxp = lx_mp[p] >> 16;
                uint lxp2 = lx_p2y[p] & 0xFFFFu;
                uint lym = lx_p2y[p] >> 16;
                uint lyp = ly_p12[p] & 0xFFFFu;
                uint lyp2 = ly_p12[p] >> 16;

                float qhi_next = sm0[cp];
                float qlo_next = sm1[cp];
                if (k + 1u < nz) {
                    ulong loc1 = loc + M_u;
                    float qo1 = q_in[loc1];
                    float qt1 = q_out[loc1];
                    qhi_next = max(qo1, qt1);
                    qlo_next = min(qo1, qt1);
                    float fzm = fz[loc1];
                    uint m = k + 1u;
                    if (nz >= 4u && m >= 2u && m <= nz - 2u) {
                        float qom1 = q_in[loc - M_u];
                        float qo2 = q_in[loc1 + M_u];
                        az_up_p[p] = fzm * ((-qom1 + 7.0f * qo_p[p] + 7.0f * qo1 - qo2) * (1.0f / 12.0f))
                                   - (max(fzm, 0.0f) * qtd_p[p] + min(fzm, 0.0f) * qt1);
                    } else {
                        az_up_p[p] = fzm * (0.5f * (qo_p[p] + qo1))
                                   - (max(fzm, 0.0f) * qtd_p[p] + min(fzm, 0.0f) * qt1);
                    }
                }
                float qmx = max(sm0[cp], max(qhi_prev_p[p], qhi_next));
                qmx = max(qmx, max(max(sm0[lxm], sm0[lxp]), max(sm0[lym], sm0[lyp])));
                float qmn = min(sm1[cp], min(qlo_prev_p[p], qlo_next));
                qmn = min(qmn, min(min(sm1[lxm], sm1[lxp]), min(sm1[lym], sm1[lyp])));
                q_max_p[p] = qmx;
                q_min_p[p] = qmn;

                float qo = qo_p[p];
                float qo_xm1 = sm2[lxm]; float qo_xp1 = sm2[lxp]; float qo_xp2 = sm2[lxp2];
                float qo_ym1 = sm2[lym]; float qo_yp1 = sm2[lyp]; float qo_yp2 = sm2[lyp2];
                uint iy_c = cp / nx;
                uint ix_c = cp - iy_c * nx;
                uint ix_p1c = (ix_c + 1u < nx) ? (ix_c + 1u) : 0u;
                uint iy_p1c = (iy_c + 1u < ny) ? (iy_c + 1u) : 0u;
                float co_s = aoba_fct_cout_cell(rho_old, fx, fy, k_off, ny, nx, iy_c, ix_c, dt, inv_dx, inv_dy);
                float co_xp1 = aoba_fct_cout_cell(rho_old, fx, fy, k_off, ny, nx, iy_c, ix_p1c, dt, inv_dx, inv_dy);
                float co_yp1 = aoba_fct_cout_cell(rho_old, fx, fy, k_off, ny, nx, iy_p1c, ix_c, dt, inv_dx, inv_dy);
                float fxs = fx[loc];
                float fys = fy[loc];
                ax0_p[p] = fxs * ((-qo_xm1 + 7.0f * qo + 7.0f * qo_xp1 - qo_xp2) * (1.0f / 12.0f))
                         - (max(fxs, 0.0f) * (co_s * qo) + min(fxs, 0.0f) * (co_xp1 * qo_xp1));
                ay0_p[p] = fys * ((-qo_ym1 + 7.0f * qo + 7.0f * qo_yp1 - qo_yp2) * (1.0f / 12.0f))
                         - (max(fys, 0.0f) * (co_s * qo) + min(fys, 0.0f) * (co_yp1 * qo_yp1));

                ax_lim_p[p] = 0.0f;
                ay_lim_p[p] = 0.0f;
                if (k >= 1u) {
                    float cx = (ax0_prev_p[p] >= 0.0f) ? min(rm_prev_p[p], sm3[lxp]) : min(rp_prev_p[p], sm4[lxp]);
                    float cy = (ay0_prev_p[p] >= 0.0f) ? min(rm_prev_p[p], sm3[lyp]) : min(rp_prev_p[p], sm4[lyp]);
                    ax_lim_p[p] = cx * ax0_prev_p[p];
                    ay_lim_p[p] = cy * ay0_prev_p[p];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                sm0[cp] = ax0_p[p];
                sm1[cp] = ay0_p[p];
                if (k >= 1u) {
                    sm2[cp] = ax_lim_p[p];
                    sm3[cp] = ay_lim_p[p];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint cp = lid + p * bdim;
            if (cp < stride_c) {
                ulong loc = k_off + ulong(cp);
                uint lxm = lx_mp[p] & 0xFFFFu;
                uint lym = lx_p2y[p] >> 16;

                float ax_m = sm0[lxm];
                float ay_m = sm1[lym];
                float az_dn = az_dn_p[p];
                float az_up = az_up_p[p];
                float p_plus = dt * (
                    (max(ax_m, 0.0f) - min(ax0_p[p], 0.0f)) * inv_dx
                    + (max(ay_m, 0.0f) - min(ay0_p[p], 0.0f)) * inv_dy
                    + (max(az_dn, 0.0f) - min(az_up, 0.0f)) * inv_dz_cur
                );
                float p_minus = dt * (
                    (max(ax0_p[p], 0.0f) - min(ax_m, 0.0f)) * inv_dx
                    + (max(ay0_p[p], 0.0f) - min(ay_m, 0.0f)) * inv_dy
                    + (max(az_up, 0.0f) - min(az_dn, 0.0f)) * inv_dz_cur
                );
                float rho_safe_cur = max(rho_new[loc], 1.0e-8f);
                float q_td_cur = qtd_p[p];
                float rp_cur = (p_plus > eps) ? clamp((rho_safe_cur * max(q_max_p[p] - q_td_cur, 0.0f)) / (p_plus + eps), 0.0f, 1.0f) : 1.0f;
                float rm_cur = (p_minus > eps) ? clamp((rho_safe_cur * max(q_td_cur - q_min_p[p], 0.0f)) / (p_minus + eps), 0.0f, 1.0f) : 1.0f;

                float qhi_cur = max(qo_p[p], q_td_cur);
                float qlo_cur = min(qo_p[p], q_td_cur);
                if (k >= 1u) {
                    float cz = (az_dn >= 0.0f) ? min(rm_prev_p[p], rp_cur) : min(rp_prev_p[p], rm_cur);
                    float az_lim_up = cz * az_dn;
                    float div_anti = (ax_lim_p[p] - sm2[lxm]) * inv_dx
                                   + (ay_lim_p[p] - sm3[lym]) * inv_dy
                                   + (az_lim_up - az_lim_dn_p[p]) * inv_dz_prev_p[p];
                    q_out[loc - M_u] = max(q_td_prev_p[p] - (dt / rho_safe_prev_p[p]) * div_anti, 0.0f);
                    az_lim_dn_p[p] = az_lim_up;
                }
                qhi_prev_p[p] = qhi_cur;
                qlo_prev_p[p] = qlo_cur;
                rp_prev_p[p] = rp_cur;
                rm_prev_p[p] = rm_cur;
                ax0_prev_p[p] = ax0_p[p];
                ay0_prev_p[p] = ay0_p[p];
                q_td_prev_p[p] = q_td_cur;
                rho_safe_prev_p[p] = rho_safe_cur;
                inv_dz_prev_p[p] = inv_dz_cur;
                az_dn_p[p] = az_up;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final top layer k = nz - 1
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint cp = lid + p * bdim;
        if (cp < stride_c) {
            sm0[cp] = rp_prev_p[p];
            sm1[cp] = rm_prev_p[p];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ax_top_p[4], ay_top_p[4];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint cp = lid + p * bdim;
        if (cp < stride_c) {
            uint lxp = lx_mp[p] >> 16;
            uint lyp = ly_p12[p] & 0xFFFFu;
            float cx_top = (ax0_prev_p[p] >= 0.0f) ? min(rm_prev_p[p], sm0[lxp]) : min(rp_prev_p[p], sm1[lxp]);
            float cy_top = (ay0_prev_p[p] >= 0.0f) ? min(rm_prev_p[p], sm0[lyp]) : min(rp_prev_p[p], sm1[lyp]);
            ax_top_p[p] = cx_top * ax0_prev_p[p];
            ay_top_p[p] = cy_top * ay0_prev_p[p];
            sm2[cp] = ax_top_p[p];
            sm3[cp] = ay_top_p[p];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint cp = lid + p * bdim;
        if (cp < stride_c) {
            uint lxm = lx_mp[p] & 0xFFFFu;
            uint lym = lx_p2y[p] >> 16;
            float div_anti_top = (ax_top_p[p] - sm2[lxm]) * inv_dx
                               + (ay_top_p[p] - sm3[lym]) * inv_dy
                               - az_lim_dn_p[p] * inv_dz_prev_p[p];
            q_out[ulong(nz - 1u) * M_u + col_base_u + ulong(cp)] = max(
                q_td_prev_p[p] - (dt / rho_safe_prev_p[p]) * div_anti_top, 0.0f
            );
        }
    }
}

kernel void crm_3d_stage_prep_tg(
    device const float* rho_s      [[buffer(0)]],
    device const float* Thm_s      [[buffer(1)]],
    device const float* u_s        [[buffer(2)]],
    device const float* v_s        [[buffer(3)]],
    device const float* w_s        [[buffer(4)]],
    device const float* q_load     [[buffer(5)]],
    device const float* du_sgs     [[buffer(6)]],
    device const float* dv_sgs     [[buffer(7)]],
    device const float* dw_sgs     [[buffer(8)]],
    device const float* dz_c       [[buffer(9)]],
    device const float* dz_w_int   [[buffer(10)]],
    device const float* sponge_c   [[buffer(11)]],
    device const float* sponge_w   [[buffer(12)]],
    device const float* f_cor      [[buffer(13)]],
    device float* prep_c0          [[buffer(14)]], // [4, nz, M]: [x, a_p_s, tend_u_slow, tend_v_slow] (fp32)
    device float* prep_scale       [[buffer(15)]], // [2, nz, n_col]: [rho_ref_col, thm_ref_col]
    device half* prep_c1_f16       [[buffer(16)]], // [6, nz, M]: rel anomalies (rho_x, rho_y, rtot_x_inv, rtot_y_inv, thm_x, thm_y)
    device half* prep_w_f16        [[buffer(17)]], // [3, nz-1, M]: drho_dw, dq_w_inv, dthm_w
    device float* prep_w_trid      [[buffer(18)]], // [4, nz-1, M]: tend_w_slow, dl, diag, du (fp32)
    device float* Thm_ref          [[buffer(19)]],
    constant ulong4& u_p0          [[buffer(20)]], // [nz, n_col, ny, nx]
    constant ulong4& u_p1          [[buffer(21)]], // [dz_cols, has_cor, k_sp0, ws3_v]
    constant float4& f_p0          [[buffer(22)]], // [p_ref, r_d, gamma_d, dx]
    constant float4& f_p1          [[buffer(23)]], // [dy, dtau, dt_ac, beta_hevi]
    constant float4& f_p2          [[buffer(24)]], // [gravity, 0, 0, 0]
    uint lid                       [[thread_position_in_threadgroup]],
    uint col                       [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    ulong dz_cols_u = u_p1.x;
    uint has_cor = uint(u_p1.y);
    uint k_sp0 = uint(u_p1.z);
    bool ws3_v = (u_p1.w != 0ul);  // enable_crm_ws3_vertical_momentum
    uint stride_c = ny * nx;
    if (col >= n_col || nz < 2u || stride_c > 1600u) return;

    uint bdim = (stride_c <= 256u) ? stride_c : ((stride_c == 576u) ? 192u : ((stride_c <= 1024u) ? 256u : 416u));
    if (lid >= bdim) return;

    ulong M_u = ulong(n_col) * ulong(stride_c);
    ulong base_tid = ulong(col) * ulong(stride_c);
    ulong col_dz_u = (dz_cols_u > 1ul) ? ulong(col) : 0ul;
    ulong tot_u = ulong(nz) * M_u;
    ulong nint_u = ulong(nz - 1u) * M_u;

    float p_ref = f_p0.x;
    float r_d = f_p0.y;
    float gamma_d = f_p0.z;
    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float dtau = f_p1.y;
    float dt_ac = f_p1.z;
    float beta = f_p1.w;
    float gravity = f_p2.x;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);
    float inv_sc = 1.0f / float(stride_c);
    float fc = (has_cor != 0u) ? f_cor[col] : 0.0f;

    device float* a_p_s           = prep_c0 + tot_u;
    device float* tend_u_slow     = prep_c0 + 2ul * tot_u;
    device float* tend_v_slow     = prep_c0 + 3ul * tot_u;
    device half* rho_x_f16        = prep_c1_f16;
    device half* rho_y_f16        = prep_c1_f16 + tot_u;
    device half* rtot_x_inv_f16   = prep_c1_f16 + 2ul * tot_u;
    device half* rtot_y_inv_f16   = prep_c1_f16 + 3ul * tot_u;
    device half* thm_x_eff_f16    = prep_c1_f16 + 4ul * tot_u;
    device half* thm_y_eff_f16    = prep_c1_f16 + 5ul * tot_u;

    device half* rho_dw_f16       = prep_w_f16;
    device half* rho_tot_w_f16    = prep_w_f16 + nint_u;
    device half* thm_w_f16        = prep_w_f16 + 2ul * nint_u;
    device float* tend_w_slow     = prep_w_trid;
    device float* dl_out          = prep_w_trid + nint_u;
    device float* diag_out        = prep_w_trid + 2ul * nint_u;
    device float* du_out          = prep_w_trid + 3ul * nint_u;

    threadgroup float sm0[1600];
    threadgroup float sm1[1600];
    threadgroup float sm2[1600];
    threadgroup float sm3[1600];

    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            ulong tid_p = base_tid + ulong(loc);
            float T0 = Thm_s[tid_p];
            float p0 = p_ref * pow(max((r_d * T0) / p_ref, 1.0e-7f), gamma_d);
            a_p_s[tid_p] = p0;
            Thm_ref[tid_p] = T0;
        }
    }

    float w_ux_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w_vy_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uwf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vwf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float thw_prev_m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_int = nz - 1u;

    for (uint k = 0u; k < nz; ++k) {
        ulong k_off = ulong(k) * M_u + base_tid;
        ulong kn_off = k_off + M_u;

        // Phase 1: load (rho, rho*q_load, thm) into sm0..sm2 and precompute thermo for k+1
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                float r_c = rho_s[idx];
                float T_c = Thm_s[idx];
                float q_c = q_load[idx];
                sm0[loc] = r_c;
                sm1[loc] = r_c * q_c;
                sm2[loc] = T_c / max(r_c, 1.0e-8f);
                if (k + 1u < nz) {
                    ulong idx_n = kn_off + ulong(loc);
                    float Tn = Thm_s[idx_n];
                    float pn = p_ref * pow(max((r_d * Tn) / p_ref, 1.0e-7f), gamma_d);
                    a_p_s[idx_n] = pn;
                    Thm_ref[idx_n] = Tn;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r_ref_k = max(sm0[0], 1.0e-8f);
        float th_ref_k = max(sm2[0], 1.0f);
        float inv_r_ref = 1.0f / r_ref_k;
        float inv_th_ref = 1.0f / th_ref_k;
        if (lid == 0u) {
            prep_scale[ulong(k) * ulong(n_col) + ulong(col)] = r_ref_k;
            prep_scale[ulong(nz + k) * ulong(n_col) + ulong(col)] = th_ref_k;
        }

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                uint iy = loc / nx;
                uint ix = loc - iy * nx;
                uint l_xm1 = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
                uint l_xp1 = iy * nx + ((ix + 1u < nx) ? (ix + 1u) : 0u);
                uint l_xp2 = iy * nx + ((ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx));
                uint l_ym1 = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;
                uint l_yp1 = ((iy + 1u < ny) ? (iy + 1u) : 0u) * nx + ix;
                uint l_yp2 = ((iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny)) * nx + ix;

                float r_c = sm0[loc];
                float rtot_c = sm1[loc];
                float thm_c = sm2[loc];
                float rx_v = 0.5f * (r_c + sm0[l_xp1]);
                float ry_v = 0.5f * (r_c + sm0[l_yp1]);
                float rtx_inv = 1.0f / max(0.5f * (rtot_c + sm1[l_xp1]), 1.0e-8f);
                float rty_inv = 1.0f / max(0.5f * (rtot_c + sm1[l_yp1]), 1.0e-8f);
                rho_x_f16[idx]      = f2h((rx_v - r_ref_k) * inv_r_ref);
                rho_y_f16[idx]      = f2h((ry_v - r_ref_k) * inv_r_ref);
                rtot_x_inv_f16[idx] = f2h(r_ref_k * rtx_inv - 1.0f);
                rtot_y_inv_f16[idx] = f2h(r_ref_k * rty_inv - 1.0f);

                float u_c = u_s[idx];
                float v_c = v_s[idx];
                float th_xm1 = sm2[l_xm1]; float th_xp1 = sm2[l_xp1]; float th_xp2 = sm2[l_xp2];
                float th_ym1 = sm2[l_ym1]; float th_yp1 = sm2[l_yp1]; float th_yp2 = sm2[l_yp2];
                float sgn_u = (u_c > 0.0f) ? 1.0f : ((u_c < 0.0f) ? -1.0f : 0.0f);
                float sgn_v = (v_c > 0.0f) ? 1.0f : ((v_c < 0.0f) ? -1.0f : 0.0f);
                float tx_e = ((-th_xm1 + 7.0f * thm_c + 7.0f * th_xp1 - th_xp2) + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * thm_c - th_xm1)) / 12.0f;
                float ty_e = ((-th_ym1 + 7.0f * thm_c + 7.0f * th_yp1 - th_yp2) + 0.25f * sgn_v * (th_yp2 - 3.0f * th_yp1 + 3.0f * thm_c - th_ym1)) / 12.0f;
                thm_x_eff_f16[idx] = f2h((tx_e - th_ref_k) * inv_th_ref);
                thm_y_eff_f16[idx] = f2h((ty_e - th_ref_k) * inv_th_ref);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: load (u_cur, v_cur, u_next, v_next) into sm0..sm3
        float u_sum = 0.0f;
        float v_sum = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                float uc = u_s[idx];
                float vc = v_s[idx];
                u_sum += uc;
                v_sum += vc;
                sm0[loc] = uc;
                sm1[loc] = vc;
                if (k + 1u < nz) {
                    ulong idx_n = kn_off + ulong(loc);
                    sm2[loc] = u_s[idx_n];
                    sm3[loc] = v_s[idx_n];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float adv_u_p[4];
        float adv_v_p[4];
        float v_at_u_p[4];
        float u_at_v_p[4];
        float uwl_p[4];
        float vwb_p[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                uint iy = loc / nx;
                uint ix = loc - iy * nx;
                uint ix_m2 = (ix >= 2u) ? (ix - 2u) : (ix + nx - 2u);
                uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
                uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
                uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx);
                uint iy_m2 = (iy >= 2u) ? (iy - 2u) : (iy + ny - 2u);
                uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
                uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
                uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny);

                uint l_xm2 = iy * nx + ix_m2;
                uint l_xm1 = iy * nx + ix_m1;
                uint l_xp1 = iy * nx + ix_p1;
                uint l_xp2 = iy * nx + ix_p2;
                uint l_ym2 = iy_m2 * nx + ix;
                uint l_ym1 = iy_m1 * nx + ix;
                uint l_yp1 = iy_p1 * nx + ix;
                uint l_yp2 = iy_p2 * nx + ix;
                uint l_ym1_xp1 = iy_m1 * nx + ix_p1;
                uint l_yp1_xm1 = iy_p1 * nx + ix_m1;

                float u_c = sm0[loc];
                float u_xm2 = sm0[l_xm2]; float u_xm1 = sm0[l_xm1]; float u_xp1 = sm0[l_xp1]; float u_xp2 = sm0[l_xp2];
                float u_ym2 = sm0[l_ym2]; float u_ym1 = sm0[l_ym1]; float u_yp1 = sm0[l_yp1]; float u_yp2 = sm0[l_yp2];
                float u_yp1_xm1 = sm0[l_yp1_xm1];

                float v_c = sm1[loc];
                float v_xm2 = sm1[l_xm2]; float v_xm1 = sm1[l_xm1]; float v_xp1 = sm1[l_xp1]; float v_xp2 = sm1[l_xp2];
                float v_ym2 = sm1[l_ym2]; float v_ym1 = sm1[l_ym1]; float v_yp1 = sm1[l_yp1]; float v_yp2 = sm1[l_yp2];
                float v_ym1_xp1 = sm1[l_ym1_xp1];

                float u_c_left  = 0.5f * (u_c + u_xm1);
                float u_c_right = 0.5f * (u_c + u_xp1);
                float v_u_bot   = 0.5f * (v_ym1 + v_ym1_xp1);
                float v_u_top   = 0.5f * (v_c + v_xp1);
                float u_v_left  = 0.5f * (u_xm1 + u_yp1_xm1);
                float u_v_right = 0.5f * (u_c + u_yp1);
                float v_c_bot   = 0.5f * (v_c + v_ym1);
                float v_c_top   = 0.5f * (v_c + v_yp1);

                float cu_inv = ws3_cfl_inv(u_c_left, u_c_right, v_u_bot, v_u_top, inv_dx, inv_dy, dtau);
                float cv_inv = ws3_cfl_inv(u_v_left, u_v_right, v_c_bot, v_c_top, inv_dx, inv_dy, dtau);
                adv_u_p[p] = cu_inv * (
                    -(u_c_right * (ws3_face(u_xm1, u_c, u_xp1, u_xp2, u_c_right) - u_c)
                      - u_c_left * (ws3_face(u_xm2, u_xm1, u_c, u_xp1, u_c_left) - u_c)) * inv_dx
                    - (v_u_top * (ws3_face(u_ym1, u_c, u_yp1, u_yp2, v_u_top) - u_c)
                       - v_u_bot * (ws3_face(u_ym2, u_ym1, u_c, u_yp1, v_u_bot) - u_c)) * inv_dy
                );
                adv_v_p[p] = cv_inv * (
                    -(u_v_right * (ws3_face(v_xm1, v_c, v_xp1, v_xp2, u_v_right) - v_c)
                      - u_v_left * (ws3_face(v_xm2, v_xm1, v_c, v_xp1, u_v_left) - v_c)) * inv_dx
                    - (v_c_top * (ws3_face(v_ym1, v_c, v_yp1, v_yp2, v_c_top) - v_c)
                       - v_c_bot * (ws3_face(v_ym2, v_ym1, v_c, v_yp1, v_c_bot) - v_c)) * inv_dy
                );
                v_at_u_p[p] = 0.5f * (v_u_bot + v_u_top);
                u_at_v_p[p] = 0.5f * (u_v_left + u_v_right);

                if (k + 1u < nz) {
                    uwl_p[p] = 0.5f * (u_xm1 + sm2[l_xm1]);
                    vwb_p[p] = 0.5f * (v_ym1 + sm3[l_ym1]);
                } else {
                    uwl_p[p] = 0.0f;
                    vwb_p[p] = 0.0f;
                }
            }
        }

        float sp = sponge_c[k];
        bool need_mean = ((has_cor != 0u || sp > 0.0f) && k >= k_sp0);
        float um_k = 0.0f, vm_k = 0.0f;
        if (need_mean) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sm0[lid] = u_sum;
            sm1[lid] = v_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint red_s = (bdim > 256u) ? 256u : ((bdim > 128u) ? 128u : ((bdim > 64u) ? 64u : ((bdim > 32u) ? 32u : 16u)));
            for (uint s = red_s; s > 0u; s >>= 1u) {
                if (lid < s && (lid + s) < bdim) {
                    sm0[lid] += sm0[lid + s];
                    sm1[lid] += sm1[lid + s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            um_k = sm0[0] * inv_sc;
            vm_k = sm1[0] * inv_sc;
        }

        // Phase 3: w_cur horizontal stencil (if k+1 < nz) + prep_w + tend_u_slow/tend_v_slow
        if (k + 1u < nz) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    sm0[loc] = w_s[kn_off + ulong(loc)];
                }
            }
            if (lid == 0u) {
                float r_n0 = max(rho_s[kn_off], 1.0e-8f);
                float th_n0 = max(Thm_s[kn_off] / r_n0, 1.0f);
                sm1[0] = 0.5f * (r_ref_k + r_n0);
                sm1[1] = 0.5f * (th_ref_k + th_n0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float rw_ref = sm1[0];
            float thw_ref = sm1[1];
            float inv_rw_ref = 1.0f / max(rw_ref, 1.0e-8f);
            float inv_thw_ref = 1.0f / max(thw_ref, 1.0f);
            float dz_cur = dz_c[ulong(k) * dz_cols_u + col_dz_u];
            float dz_next = dz_c[ulong(k + 1u) * dz_cols_u + col_dz_u];
            float dz_wm = dz_w_int[ulong(k) * dz_cols_u + col_dz_u];
            float sp_w = sponge_w[k];

            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong idx = k_off + ulong(loc);
                    ulong idx_n = kn_off + ulong(loc);
                    uint iy = loc / nx;
                    uint ix = loc - iy * nx;
                    uint l_xm2 = iy * nx + ((ix >= 2u) ? (ix - 2u) : (ix + nx - 2u));
                    uint l_xm1 = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
                    uint l_xp1 = iy * nx + ((ix + 1u < nx) ? (ix + 1u) : 0u);
                    uint l_xp2 = iy * nx + ((ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx));
                    uint l_ym2 = ((iy >= 2u) ? (iy - 2u) : (iy + ny - 2u)) * nx + ix;
                    uint l_ym1 = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;
                    uint l_yp1 = ((iy + 1u < ny) ? (iy + 1u) : 0u) * nx + ix;
                    uint l_yp2 = ((iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny)) * nx + ix;

                    float w_c = sm0[loc];
                    float w_xm2 = sm0[l_xm2]; float w_xm1 = sm0[l_xm1]; float w_xp1 = sm0[l_xp1]; float w_xp2 = sm0[l_xp2];
                    float w_ym2 = sm0[l_ym2]; float w_ym1 = sm0[l_ym1]; float w_yp1 = sm0[l_yp1]; float w_yp2 = sm0[l_yp2];
                    float w_ux_up = 0.5f * (w_c + w_xp1);
                    float w_vy_up = 0.5f * (w_c + w_yp1);

                    float u_c = u_s[idx];
                    float v_c = v_s[idx];
                    float u_next = u_s[idx_n];
                    float v_next = v_s[idx_n];
                    float u_w_right = 0.5f * (u_c + u_next);
                    float v_w_top = 0.5f * (v_c + v_next);
                    float u_w_left = uwl_p[p];
                    float v_w_bot = vwb_p[p];
                    float cw_inv = ws3_cfl_inv(u_w_left, u_w_right, v_w_bot, v_w_top, inv_dx, inv_dy, dtau);
                    float adv_w_h = cw_inv * (
                        -(u_w_right * (ws3_face(w_xm1, w_c, w_xp1, w_xp2, u_w_right) - w_c)
                          - u_w_left * (ws3_face(w_xm2, w_xm1, w_c, w_xp1, u_w_left) - w_c)) * inv_dx
                        - (v_w_top * (ws3_face(w_ym1, w_c, w_yp1, w_yp2, v_w_top) - w_c)
                           - v_w_bot * (ws3_face(w_ym2, w_ym1, w_c, w_yp1, v_w_bot) - w_c)) * inv_dy
                    );

                    float w_below = w_s[idx];
                    float w_next = w_s[idx_n + M_u];
                    float dw_dz_dn = (w_c - w_below) / dz_cur;
                    float dw_dz_up = (w_next - w_c) / dz_next;
                    float w_pos = max(w_c, 0.0f);
                    float w_neg = min(w_c, 0.0f);
                    float lim_pos = (dtau > 0.0f) ? max(1.0f, w_pos * (dtau / 0.50f) / dz_cur) : 1.0f;
                    float lim_neg = (dtau > 0.0f) ? max(1.0f, (-w_neg) * (dtau / 0.50f) / dz_next) : 1.0f;
                    float adv_w_v = -((w_pos / lim_pos) * dw_dz_dn + (w_neg / lim_neg) * dw_dz_up);

                    float tw_s = adv_w_h + adv_w_v + dw_sgs[idx_n];
                    tend_w_slow[idx] = tw_s;

                    float r_c = rho_s[idx];
                    float r_n = rho_s[idx_n];
                    float q_c = q_load[idx];
                    float q_n = q_load[idx_n];
                    float thm_c = Thm_s[idx] / max(r_c, 1.0e-8f);
                    float thm_n = Thm_s[idx_n] / max(r_n, 1.0e-8f);
                    float dp_c = gamma_d * a_p_s[idx] / max(Thm_ref[idx], 1.0e-6f);
                    float dp_n = gamma_d * a_p_s[idx_n] / max(Thm_ref[idx_n], 1.0e-6f);
                    float rdw = 0.5f * (r_c + r_n);
                    float rtw = 0.5f * (r_c * q_c + r_n * q_n);
                    float thw = 0.5f * (thm_c + thm_n);
                    rho_dw_f16[idx]    = f2h((rdw - rw_ref) * inv_rw_ref);
                    rho_tot_w_f16[idx] = f2h((rdw / max(rtw, 1.0e-8f)) - 1.0f);
                    thm_w_f16[idx]     = f2h((thw - thw_ref) * inv_thw_ref);

                    float fac_p = bdt2 * (rdw / (rtw * dz_wm));
                    float fac_g = bdt2 * (0.5f * gravity * (rdw / rtw));
                    float c_dn = dp_c / dz_cur;
                    float c_up = dp_n / dz_next;
                    float diag_m = max(1.0f + dt_ac * sp_w + fac_p * thw * (c_up + c_dn) + fac_g * (q_n / dz_next - q_c / dz_cur), 0.5f);
                    float dl_m = (k > 0u) ? (-fac_p * c_dn * thw_prev_m[p] + fac_g * (q_c / dz_cur)) : 0.0f;
                    float du_m = 0.0f;
                    if (k + 1u < n_int) {
                        ulong idx_p2 = idx_n + M_u;
                        float thm_kp2 = Thm_s[idx_p2] / max(rho_s[idx_p2], 1.0e-8f);
                        float thw_next = 0.5f * (thm_n + thm_kp2);
                        du_m = -fac_p * c_up * thw_next - fac_g * (q_n / dz_next);
                    }
                    float inv_den = (k == 0u) ? (1.0f / diag_m) : (1.0f / (diag_m - dl_m * c_prev[p]));
                    c_prev[p] = (k + 1u < n_int) ? (du_m * inv_den) : 0.0f;
                    dl_out[idx] = dl_m;
                    diag_out[idx] = inv_den;
                    du_out[idx] = c_prev[p];
                    thw_prev_m[p] = thw;

                    float vadv_u = 0.0f, vadv_v = 0.0f;
                    if (ws3_v) {
                        float wue = w_ux_up / (((dtau) > 0.0f) ? max(1.0f, fabs(w_ux_up) * (dtau / 0.45f) / dz_wm) : 1.0f);
                        float fu = (k > 0u && k + 2u < nz)
                            ? ws3_face(u_s[idx - M_u], u_c, u_next, u_s[idx + 2ul * M_u], wue)
                            : 0.5f * (u_c + u_next);
                        vadv_u = -(wue * (fu - u_c) - uwf_dn[p] * (uf_dn[p] - u_c)) / dz_c[ulong(k) * dz_cols_u + col_dz_u];
                        uwf_dn[p] = wue;
                        uf_dn[p] = fu;
                        float wve = w_vy_up / (((dtau) > 0.0f) ? max(1.0f, fabs(w_vy_up) * (dtau / 0.45f) / dz_wm) : 1.0f);
                        float fv = (k > 0u && k + 2u < nz)
                            ? ws3_face(v_s[idx - M_u], v_c, v_next, v_s[idx + 2ul * M_u], wve)
                            : 0.5f * (v_c + v_next);
                        vadv_v = -(wve * (fv - v_c) - vwf_dn[p] * (vf_dn[p] - v_c)) / dz_c[ulong(k) * dz_cols_u + col_dz_u];
                        vwf_dn[p] = wve;
                        vf_dn[p] = fv;
                    } else {
                        if (w_ux_up < 0.0f) {
                            float lim = (dtau > 0.0f) ? max(1.0f, (-w_ux_up) * (dtau / 0.45f) / dz_wm) : 1.0f;
                            vadv_u += (-w_ux_up / lim) * (u_next - u_c) / dz_wm;
                        }
                        if (w_vy_up < 0.0f) {
                            float lim = (dtau > 0.0f) ? max(1.0f, (-w_vy_up) * (dtau / 0.45f) / dz_wm) : 1.0f;
                            vadv_v += (-w_vy_up / lim) * (v_next - v_c) / dz_wm;
                        }
                        if (k > 0u) {
                            float dzw_dn = dz_w_int[ulong(k - 1u) * dz_cols_u + col_dz_u];
                            if (w_ux_dn[p] > 0.0f) {
                                float lim = (dtau > 0.0f) ? max(1.0f, w_ux_dn[p] * (dtau / 0.45f) / dzw_dn) : 1.0f;
                                vadv_u += (-w_ux_dn[p] / lim) * (u_c - u_s[idx - M_u]) / dzw_dn;
                            }
                            if (w_vy_dn[p] > 0.0f) {
                                float lim = (dtau > 0.0f) ? max(1.0f, w_vy_dn[p] * (dtau / 0.45f) / dzw_dn) : 1.0f;
                                vadv_v += (-w_vy_dn[p] / lim) * (v_c - v_s[idx - M_u]) / dzw_dn;
                            }
                        }
                    }

                    float damp_u = (sp > 0.0f) ? (sp * (u_c - um_k)) : 0.0f;
                    float damp_v = (sp > 0.0f) ? (sp * (v_c - vm_k)) : 0.0f;
                    float cor_u = (has_cor != 0u) ? (fc * (v_at_u_p[p] - vm_k)) : 0.0f;
                    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v_p[p] - um_k)) : 0.0f;
                    float tu_s = adv_u_p[p] + vadv_u + cor_u + du_sgs[idx] - damp_u;
                    float tv_s = adv_v_p[p] + vadv_v + cor_v + dv_sgs[idx] - damp_v;
                    tend_u_slow[idx] = tu_s;
                    tend_v_slow[idx] = tv_s;
                    w_ux_dn[p] = w_ux_up;
                    w_vy_dn[p] = w_vy_up;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            float dzw_dn = dz_w_int[ulong(k - 1u) * dz_cols_u + col_dz_u];
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong idx = k_off + ulong(loc);
                    float u_c = u_s[idx];
                    float v_c = v_s[idx];
                    float vadv_u = 0.0f, vadv_v = 0.0f;
                    if (ws3_v) {
                        vadv_u = uwf_dn[p] * (uf_dn[p] - u_c) / dz_c[ulong(k) * dz_cols_u + col_dz_u];
                        vadv_v = vwf_dn[p] * (vf_dn[p] - v_c) / dz_c[ulong(k) * dz_cols_u + col_dz_u];
                    } else {
                        if (w_ux_dn[p] > 0.0f) {
                            float lim = (dtau > 0.0f) ? max(1.0f, w_ux_dn[p] * (dtau / 0.45f) / dzw_dn) : 1.0f;
                            vadv_u = (-w_ux_dn[p] / lim) * (u_c - u_s[idx - M_u]) / dzw_dn;
                        }
                        if (w_vy_dn[p] > 0.0f) {
                            float lim = (dtau > 0.0f) ? max(1.0f, w_vy_dn[p] * (dtau / 0.45f) / dzw_dn) : 1.0f;
                            vadv_v = (-w_vy_dn[p] / lim) * (v_c - v_s[idx - M_u]) / dzw_dn;
                        }
                    }
                    float damp_u = (sp > 0.0f) ? (sp * (u_c - um_k)) : 0.0f;
                    float damp_v = (sp > 0.0f) ? (sp * (v_c - vm_k)) : 0.0f;
                    float cor_u = (has_cor != 0u) ? (fc * (v_at_u_p[p] - vm_k)) : 0.0f;
                    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v_p[p] - um_k)) : 0.0f;
                    float tu_s = adv_u_p[p] + vadv_u + cor_u + du_sgs[idx] - damp_u;
                    float tv_s = adv_v_p[p] + vadv_v + cor_v + dv_sgs[idx] - damp_v;
                    tend_u_slow[idx] = tu_s;
                    tend_v_slow[idx] = tv_s;
                }
            }
        }
    }
}

kernel void crm_3d_fast_hevi_tg(
    device const float* rho_in        [[buffer(0)]],
    device const float* Thm_in        [[buffer(1)]],
    device const float* u_in          [[buffer(2)]],
    device const float* v_in          [[buffer(3)]],
    device const float* w_in          [[buffer(4)]],
    device float* rho_out             [[buffer(5)]],
    device float* Thm_out             [[buffer(6)]],
    device float* u_out               [[buffer(7)]],
    device float* v_out               [[buffer(8)]],
    device float* w_out               [[buffer(9)]],
    device float* prep_c0             [[buffer(10)]], // [4, nz, M]: [ds_buf, a_p_s, tend_u_slow, tend_v_slow]
    device const float* prep_scale    [[buffer(11)]], // [2, nz, n_col]: [rho_ref_col, thm_ref_col]
    device const half* prep_c1_f16    [[buffer(12)]], // [6, nz, M]
    device const half* prep_w_f16     [[buffer(13)]], // [3, nz-1, M]
    device const float* prep_w_trid   [[buffer(14)]], // [4, nz-1, M]: [tend_w_slow, dl, diag, du]
    device const float* q_load        [[buffer(15)]],
    device const float* tend_Thm_slow [[buffer(16)]],
    device const float* dz_c          [[buffer(17)]],
    device const float* dz_w_int      [[buffer(18)]],
    device const float* sponge_w      [[buffer(19)]],
    device const float* Thm_ref       [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_pack           [[buffer(24)]], // [nz, n_col, (ny<<16)|nx, (dz_cols<<16)|(n_ac<<2)|accum_mode]
    constant float4& f_p0             [[buffer(25)]], // [dt_ac, beta, gravity, dx]
    constant float4& f_p1             [[buffer(26)]], // [dy, flux_scale, gamma_d, dtau]
    uint lid                          [[thread_position_in_threadgroup]],
    uint col                          [[threadgroup_position_in_grid]])
{
    uint K = uint(u_pack.x);
    uint n_col = uint(u_pack.y);
    uint ny = uint(u_pack.z >> 16);
    uint nx = uint(u_pack.z & 0xFFFFu);
    ulong dz_cols_u = u_pack.w >> 16;
    uint n_ac = uint((u_pack.w >> 2) & 0x3FFFu);
    uint accum_mode = uint(u_pack.w & 3u);
    uint stride_c = ny * nx;
    if (col >= n_col || K < 2u || K > 64u || stride_c > 1600u) return;

    uint bdim = (stride_c <= 256u) ? stride_c : ((stride_c == 576u) ? 192u : ((stride_c <= 1024u) ? 256u : 416u));
    if (lid >= bdim) return;

    ulong M_u = ulong(n_col) * ulong(stride_c);
    ulong base_tid = ulong(col) * ulong(stride_c);
    ulong col_dz_u = (dz_cols_u > 1ul) ? ulong(col) : 0ul;
    ulong tot_u = ulong(K) * M_u;
    ulong nint_u = ulong(K - 1u) * M_u;

    device float* ds_buf                 = prep_c0;
    device const float* a_p_s            = prep_c0 + tot_u;
    device const float* tend_u_slow      = prep_c0 + 2ul * tot_u;
    device const float* tend_v_slow      = prep_c0 + 3ul * tot_u;
    device const half* rho_x_f16         = prep_c1_f16;
    device const half* rho_y_f16         = prep_c1_f16 + tot_u;
    device const half* rtot_x_inv_f16    = prep_c1_f16 + 2ul * tot_u;
    device const half* rtot_y_inv_f16    = prep_c1_f16 + 3ul * tot_u;
    device const half* thm_x_eff_f16     = prep_c1_f16 + 4ul * tot_u;
    device const half* thm_y_eff_f16     = prep_c1_f16 + 5ul * tot_u;

    device const half* rho_dw_f16        = prep_w_f16;
    device const half* rho_tot_w_f16     = prep_w_f16 + nint_u;
    device const half* thm_w_f16         = prep_w_f16 + 2ul * nint_u;
    device const float* tend_w_slow      = prep_w_trid;
    device const float* dl               = prep_w_trid + nint_u;
    device const float* diag             = prep_w_trid + 2ul * nint_u;
    device const float* du               = prep_w_trid + 3ul * nint_u;

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float inv_nac = f_p1.y;
    float gamma_d = f_p1.z;
    float dtau_f = f_p1.w;

    threadgroup float sm0[1600];
    threadgroup float sm1[1600];
    threadgroup float sm2[1600];
    threadgroup float sm3[1600];

    for (uint ac = 0u; ac < n_ac; ++ac) {
        device const float* r_src = (ac == 0u) ? rho_in : rho_out;
        device const float* T_src = (ac == 0u) ? Thm_in : Thm_out;
        device const float* u_src = (ac == 0u) ? u_in   : u_out;
        device const float* v_src = (ac == 0u) ? v_in   : v_out;
        device const float* w_src = (ac == 0u) ? w_in   : w_out;

        float r_cur[4];
        float T_cur[4];
        float thm_km[4];
        float thm_k[4];
        float p_prev[4];
        float rt_prev[4];
        float d_prev[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong tid_p = base_tid + ulong(loc);
                float r0 = r_src[tid_p];
                float T0 = T_src[tid_p];
                r_cur[p] = r0;
                T_cur[p] = T0;
                thm_km[p] = 0.0f;
                thm_k[p] = T0 / max(r0, 1.0e-8f);
                p_prev[p] = 0.0f;
                rt_prev[p] = 0.0f;
                d_prev[p] = 0.0f;
            }
        }

        float r_ref_prev = 0.0f;
        float r_ref_k = prep_scale[ulong(col)];
        float th_ref_k = prep_scale[ulong(K) * ulong(n_col) + ulong(col)];

        for (uint k = 0u; k < K; ++k) {
            ulong k_off = ulong(k) * M_u + base_tid;
            float r_ref_next = (k + 1u < K) ? prep_scale[ulong(k + 1u) * ulong(n_col) + ulong(col)] : 0.0f;
            float th_ref_next = (k + 1u < K) ? prep_scale[ulong(K + k + 1u) * ulong(n_col) + ulong(col)] : 0.0f;
            float inv_r_ref = 1.0f / max(r_ref_k, 1.0e-8f);

            float p_self_p[4];
            float ap_p[4];
            float dp_p[4];
            float Tref_p[4];
            float fx_p[4];
            float fy_p[4];
            float tx_p[4];
            float ty_p[4];

            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong idx = k_off + ulong(loc);
                    float ap_k = a_p_s[idx];
                    float Tref_k = Thm_ref[idx];
                    float dp_k = gamma_d * ap_k / max(Tref_k, 1.0e-6f);
                    float p_self = fma(dp_k, T_cur[p] - Tref_k, ap_k);
                    sm0[loc] = p_self;
                    sm1[loc] = thm_k[p];
                    p_self_p[p] = p_self;
                    ap_p[p] = ap_k;
                    dp_p[p] = dp_k;
                    Tref_p[p] = Tref_k;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong idx = k_off + ulong(loc);
                    uint iy = loc / nx;
                    uint ix = loc - iy * nx;
                    uint l_xp = iy * nx + ((ix + 1u < nx) ? (ix + 1u) : 0u);
                    uint l_yp = ((iy + 1u < ny) ? (iy + 1u) : 0u) * nx + ix;

                    float p_xp = sm0[l_xp];
                    float p_yp = sm0[l_yp];
                    float p_self = p_self_p[p];
                    float rtx_inv_v = (1.0f + h2f(rtot_x_inv_f16[idx])) * inv_r_ref;
                    float rty_inv_v = (1.0f + h2f(rtot_y_inv_f16[idx])) * inv_r_ref;
                    float pgf_u = -(p_xp - p_self) * inv_dx * rtx_inv_v;
                    float pgf_v = -(p_yp - p_self) * inv_dy * rty_inv_v;

                    float u0_v = u_src[idx];
                    float v0_v = v_src[idx];
                    float u1_v = u0_v + dt_ac * (tend_u_slow[idx] + pgf_u);
                    float v1_v = v0_v + dt_ac * (tend_v_slow[idx] + pgf_v);
                    float rx_v = r_ref_k * (1.0f + h2f(rho_x_f16[idx]));
                    float ry_v = r_ref_k * (1.0f + h2f(rho_y_f16[idx]));
                    float fx_v = rx_v * (1.10f * u1_v - 0.10f * u0_v);
                    float fy_v = ry_v * (1.10f * v1_v - 0.10f * v0_v);
                    u_out[idx] = u1_v;
                    v_out[idx] = v1_v;
                    if (accum_mode != 0u) {
                        if (accum_mode == 1u && ac == 0u) {
                            fx_acc[idx] = fx_v * inv_nac;
                            fy_acc[idx] = fy_v * inv_nac;
                        } else {
                            fx_acc[idx] += fx_v * inv_nac;
                            fy_acc[idx] += fy_v * inv_nac;
                        }
                    }
                    fx_p[p] = fx_v;
                    fy_p[p] = fy_v;
                    float th_x_f = th_ref_k * (1.0f + h2f(thm_x_eff_f16[idx]));
                    float th_y_f = th_ref_k * (1.0f + h2f(thm_y_eff_f16[idx]));
                    if (dtau_f > 0.0f) {
                        float c_l1 = (fabs(u0_v) * inv_dx + fabs(v0_v) * inv_dy) * dtau_f;
                        float w_upw = clamp((c_l1 - 0.80f) * 2.5f, 0.0f, 1.0f);
                        float thm_self = sm1[loc];
                        float thm_xp = sm1[l_xp];
                        float thm_yp = sm1[l_yp];
                        float thm_ux = (fx_v >= 0.0f) ? thm_self : thm_xp;
                        float thm_uy = (fy_v >= 0.0f) ? thm_self : thm_yp;
                        th_x_f += w_upw * (thm_ux - th_x_f);
                        th_y_f += w_upw * (thm_uy - th_y_f);
                    }
                    tx_p[p] = th_x_f;
                    ty_p[p] = th_y_f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    sm0[loc] = fx_p[p];
                    sm1[loc] = fy_p[p];
                    sm2[loc] = fx_p[p] * tx_p[p];
                    sm3[loc] = fy_p[p] * ty_p[p];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float dz_val = dz_c[ulong(k) * dz_cols_u + col_dz_u];
            float dz_wd = (k > 0u) ? dz_w_int[ulong(k - 1u) * dz_cols_u + col_dz_u] : 1.0f;
            float dz_wu = (k + 1u < K) ? dz_w_int[ulong(k) * dz_cols_u + col_dz_u] : 1.0f;
            float sp_m = (k > 0u) ? sponge_w[k - 1u] : 0.0f;
            float rw_ref_m = 0.5f * (r_ref_prev + r_ref_k);
            float rw_ref_p = 0.5f * (r_ref_k + r_ref_next);

            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong tid_p = base_tid + ulong(loc);
                    ulong idx = k_off + ulong(loc);
                    uint iy = loc / nx;
                    uint ix = loc - iy * nx;
                    uint l_xm = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
                    uint l_ym = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;

                    float fx_v = fx_p[p];
                    float fy_v = fy_p[p];
                    float div_h_rho = (fx_v - sm0[l_xm]) * inv_dx + (fy_v - sm1[l_ym]) * inv_dy;
                    float div_h_Thm = (fx_v * tx_p[p] - sm2[l_xm]) * inv_dx + (fy_v * ty_p[p] - sm3[l_ym]) * inv_dy;

                    float r_next = 0.0f, T_next = 0.0f, thm_kp = 0.0f;
                    if (k + 1u < K) {
                        ulong idx_p1 = idx + M_u;
                        r_next = r_src[idx_p1];
                        T_next = T_src[idx_p1];
                        thm_kp = T_next / max(r_next, 1.0e-8f);
                    }

                    float fz_old_below = 0.0f, thm_w_below = 0.0f;
                    float rdw_m_v = 0.0f;
                    if (k > 0u) {
                        ulong idx_m_w = ulong(k - 1u) * M_u + tid_p;
                        rdw_m_v = rw_ref_m * (1.0f + h2f(rho_dw_f16[idx_m_w]));
                        float w_dn = w_src[idx];
                        fz_old_below = rdw_m_v * w_dn;
                        float sgn_dn = (w_dn > 0.0f) ? 1.0f : ((w_dn < 0.0f) ? -1.0f : 0.0f);
                        float beta_dn = clamp((fabs(w_dn) * (dt_ac / max(dz_wd, 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                        thm_w_below = 0.5f * (thm_km[p] + thm_k[p]) - 0.5f * beta_dn * sgn_dn * (thm_k[p] - thm_km[p]);
                    }
                    float fz_old_above = 0.0f, thm_w_above = 0.0f;
                    if (k + 1u < K) {
                        float rdw_p_v = rw_ref_p * (1.0f + h2f(rho_dw_f16[idx]));
                        float w_up = w_src[idx + M_u];
                        fz_old_above = rdw_p_v * w_up;
                        float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                        float beta_up = clamp((fabs(w_up) * (dt_ac / max(dz_wu, 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                        thm_w_above = 0.5f * (thm_k[p] + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k[p]);
                    }

                    float r_dag = r_cur[p] - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
                    float T_dag = T_cur[p] + dt_ac * (
                        -div_h_Thm
                        - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                        + tend_Thm_slow[idx]
                    );
                    rho_out[idx] = r_dag;
                    Thm_out[idx] = T_dag;

                    float T_blend = (1.0f - beta) * T_cur[p] + beta * T_dag;
                    float p_blend = fma(dp_p[p], T_blend - Tref_p[p], ap_p[p]);
                    float rt_blend = ((1.0f - beta) * r_cur[p] + beta * r_dag) * q_load[idx];

                    if (k > 0u) {
                        uint um = k - 1u;
                        ulong idx_m = ulong(um) * M_u + tid_p;
                        float nh_imb = (p_blend - p_prev[p]) / dz_wd + 0.5f * (rt_blend + rt_prev[p]) * gravity;
                        float rdw_ov_rtw_m = 1.0f + h2f(rho_tot_w_f16[idx_m]);
                        float rhs_m = dt_ac * (rdw_m_v * tend_w_slow[idx_m] - rdw_ov_rtw_m * nh_imb - sp_m * fz_old_below);
                        float d_val = (um == 0u) ? (rhs_m * diag[idx_m]) : ((rhs_m - dl[idx_m] * d_prev[p]) * diag[idx_m]);
                        d_prev[p] = d_val;
                        ds_buf[idx_m] = d_val;
                    }

                    p_prev[p] = p_blend;
                    rt_prev[p] = rt_blend;
                    thm_km[p] = thm_k[p];
                    thm_k[p] = thm_kp;
                    r_cur[p] = r_next;
                    T_cur[p] = T_next;
                }
            }
            r_ref_prev = r_ref_k;
            r_ref_k = r_ref_next;
            th_ref_k = th_ref_next;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Backward Thomas sweep + implicit vertical flux update (100% column-local)
        float thm_w_above_p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float r_ref_top = prep_scale[ulong(K - 1u) * ulong(n_col) + ulong(col)];
        float th_ref_top = prep_scale[ulong(2u * K - 1u) * ulong(n_col) + ulong(col)];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong tid_p = base_tid + ulong(loc);
                w_out[tid_p] = 0.0f;
                w_out[ulong(K) * M_u + tid_p] = 0.0f;
                if (accum_mode == 1u && ac == 0u) {
                    fz_acc[tid_p] = 0.0f;
                    fz_acc[ulong(K) * M_u + tid_p] = 0.0f;
                }
            }
        }
        float dfz_above_p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ki = int(K) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            float dz_val = dz_c[ulong(k) * dz_cols_u + col_dz_u];
            float r_ref_b = (k > 0u) ? prep_scale[ulong(k - 1u) * ulong(n_col) + ulong(col)] : 0.0f;
            float th_ref_b = (k > 0u) ? prep_scale[ulong(K + k - 1u) * ulong(n_col) + ulong(col)] : 0.0f;
            float rw_ref_m = 0.5f * (r_ref_b + r_ref_top);
            float thw_ref_m = 0.5f * (th_ref_b + th_ref_top);
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc >= stride_c) continue;
                ulong tid_p = base_tid + ulong(loc);
                ulong idx = ulong(k) * M_u + tid_p;
                float dfz_below = 0.0f;
                float thm_w_below = 0.0f;
                if (k > 0u) {
                    uint um = k - 1u;
                    ulong idx_m = ulong(um) * M_u + tid_p;
                    float ds_m = ds_buf[idx_m];
                    dfz_below = (k == K - 1u) ? ds_m : (ds_m - du[idx_m] * dfz_above_p[p]);
                    float rdw_m = rw_ref_m * (1.0f + h2f(rho_dw_f16[idx_m]));
                    thm_w_below = thw_ref_m * (1.0f + h2f(thm_w_f16[idx_m]));
                    float fz_old_m = rdw_m * w_src[idx];
                    w_out[idx] = (fz_old_m + dfz_below) / max(rdw_m, 1.0e-8f);
                    if (accum_mode != 0u) {
                        float fz_bar = (fz_old_m + beta * dfz_below) * inv_nac;
                        if (accum_mode == 1u && ac == 0u) {
                            fz_acc[idx] = fz_bar;
                        } else {
                            fz_acc[idx] += fz_bar;
                        }
                    }
                }
                float thm_w_above = thm_w_above_p[p];
                float dfz_above = dfz_above_p[p];
                rho_out[idx] = max(rho_out[idx] - beta * dt_ac * (dfz_above - dfz_below) / dz_val, 1.0e-8f);
                Thm_out[idx] = Thm_out[idx] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_below * dfz_below) / dz_val;
                dfz_above_p[p] = dfz_below;
                thm_w_above_p[p] = thm_w_below;
            }
            r_ref_top = r_ref_b;
            th_ref_top = th_ref_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void crm_3d_rk3_stage0_nav1_tg(
    device const float* rho0          [[buffer(0)]],
    device const float* Thm0          [[buffer(1)]],
    device const float* u0            [[buffer(2)]],
    device const float* v0            [[buffer(3)]],
    device const float* w0            [[buffer(4)]],
    device float* rho_out             [[buffer(5)]],
    device float* Thm_out             [[buffer(6)]],
    device float* u_out               [[buffer(7)]],
    device float* v_out               [[buffer(8)]],
    device float* w_out               [[buffer(9)]],
    device const float* q_load        [[buffer(10)]],
    device const float* du_sgs        [[buffer(11)]],
    device const float* dv_sgs        [[buffer(12)]],
    device const float* dw_sgs        [[buffer(13)]],
    device const float* tend_Thm_slow [[buffer(14)]],
    device float* prep_c0             [[buffer(15)]], // [4, nz, M]: [ds_buf, c_buf, rdw_buf, thw_buf]
    device const float* dz_c          [[buffer(16)]],
    device const float* dz_w_int      [[buffer(17)]],
    device const float* sponge_c      [[buffer(18)]],
    device const float* sponge_w      [[buffer(19)]],
    device const float* f_cor         [[buffer(20)]],
    constant ulong4& u_p0             [[buffer(21)]], // [nz, n_col, ny, nx]
    constant ulong4& u_p1             [[buffer(22)]], // [dz_cols, has_cor, k_sp0, ws3_v]
    constant float4& f_p0             [[buffer(23)]], // [p_ref, r_d, gamma_d, dx]
    constant float4& f_p1             [[buffer(24)]], // [dy, dt_ac, beta_hevi, gravity]
    uint lid                          [[thread_position_in_threadgroup]],
    uint col                          [[threadgroup_position_in_grid]])
{
    uint K = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    ulong dz_cols_u = u_p1.x;
    uint has_cor = uint(u_p1.y);
    uint k_sp0 = uint(u_p1.z);
    bool ws3_v = (u_p1.w != 0ul);  // enable_crm_ws3_vertical_momentum
    uint stride_c = ny * nx;
    if (col >= n_col || K < 2u || K > 64u || stride_c > 1600u) return;

    uint bdim = (stride_c <= 256u) ? stride_c : ((stride_c == 576u) ? 192u : ((stride_c <= 1024u) ? 256u : 416u));
    if (lid >= bdim) return;

    ulong M_u = ulong(n_col) * ulong(stride_c);
    ulong base_tid = ulong(col) * ulong(stride_c);
    ulong col_dz_u = (dz_cols_u > 1ul) ? ulong(col) : 0ul;
    ulong tot_u = ulong(K) * M_u;
    uint n_int = K - 1u;

    float p_ref = f_p0.x;
    float r_d = f_p0.y;
    float gamma_d = f_p0.z;
    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float dt_ac = f_p1.y;
    float beta = f_p1.z;
    float gravity = f_p1.w;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);
    float inv_sc = 1.0f / float(stride_c);
    float fc = (has_cor != 0u) ? f_cor[col] : 0.0f;

    device float* ds_buf  = prep_c0;
    device float* c_buf   = prep_c0 + tot_u;
    device float* rdw_buf = prep_c0 + 2ul * tot_u;
    device float* thw_buf = prep_c0 + 3ul * tot_u;

    threadgroup float sm0[1600];
    threadgroup float sm1[1600];
    threadgroup float sm2[1600];
    threadgroup float sm3[1600];

    float r_cur[4], T_cur[4], q_cur[4];
    float r_prev[4], q_prev[4], dp_prev[4], p_prev[4], rt_prev[4];
    float thm_km[4], thm_k[4];
    float w_ux_dn[4], w_vy_dn[4], u_prev[4], v_prev[4];
    float uwf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vwf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vf_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float adv_w_h_um[4], thw_prev_m[4], c_prev_tr[4], d_prev_tr[4];

    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            ulong tid_p = base_tid + ulong(loc);
            float r0 = rho0[tid_p];
            float T0 = Thm0[tid_p];
            r_cur[p] = r0;
            T_cur[p] = T0;
            q_cur[p] = q_load[tid_p];
            r_prev[p] = r0;
            q_prev[p] = q_cur[p];
            dp_prev[p] = 0.0f;
            p_prev[p] = 0.0f;
            rt_prev[p] = 0.0f;
            thm_km[p] = 0.0f;
            thm_k[p] = T0 / max(r0, 1.0e-8f);
            w_ux_dn[p] = 0.0f;
            w_vy_dn[p] = 0.0f;
            u_prev[p] = 0.0f;
            v_prev[p] = 0.0f;
            adv_w_h_um[p] = 0.0f;
            thw_prev_m[p] = 0.0f;
            c_prev_tr[p] = 0.0f;
            d_prev_tr[p] = 0.0f;
        }
    }

    for (uint k = 0u; k < K; ++k) {
        ulong k_off = ulong(k) * M_u + base_tid;
        ulong kn_off = k_off + M_u;
        float dz_val = dz_c[ulong(k) * dz_cols_u + col_dz_u];
        float dz_prev = (k > 0u) ? dz_c[ulong(k - 1u) * dz_cols_u + col_dz_u] : dz_val;
        float dz_wd = (k > 0u) ? dz_w_int[ulong(k - 1u) * dz_cols_u + col_dz_u] : 1.0f;
        float dz_wu = (k + 1u < K) ? dz_w_int[ulong(k) * dz_cols_u + col_dz_u] : 1.0f;
        float sp = sponge_c[k];
        float sp_m = (k > 0u) ? sponge_w[k - 1u] : 0.0f;

        // Phase 1: load (rho, rho*q_load, thm, a_p_s) into sm0..sm3
        float ap_p[4], dp_p[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                float r_c = r_cur[p];
                float T_c = T_cur[p];
                float q_c = q_cur[p];
                float ap_k = p_ref * pow(max((r_d * T_c) / p_ref, 1.0e-7f), gamma_d);
                ap_p[p] = ap_k;
                dp_p[p] = gamma_d * ap_k / max(T_c, 1.0e-6f);
                sm0[loc] = r_c;
                sm1[loc] = r_c * q_c;
                sm2[loc] = thm_k[p];
                sm3[loc] = ap_k;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rho_x_p[4], rho_y_p[4], pgf_u_p[4], pgf_v_p[4], tx_p[4], ty_p[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                uint iy = loc / nx;
                uint ix = loc - iy * nx;
                uint l_xm1 = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
                uint l_xp1 = iy * nx + ((ix + 1u < nx) ? (ix + 1u) : 0u);
                uint l_xp2 = iy * nx + ((ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx));
                uint l_ym1 = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;
                uint l_yp1 = ((iy + 1u < ny) ? (iy + 1u) : 0u) * nx + ix;
                uint l_yp2 = ((iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny)) * nx + ix;

                float r_c = sm0[loc];
                float rtot_c = sm1[loc];
                float thm_c = sm2[loc];
                float p_self = sm3[loc];
                rho_x_p[p] = 0.5f * (r_c + sm0[l_xp1]);
                rho_y_p[p] = 0.5f * (r_c + sm0[l_yp1]);
                float rtx_inv = 1.0f / max(0.5f * (rtot_c + sm1[l_xp1]), 1.0e-8f);
                float rty_inv = 1.0f / max(0.5f * (rtot_c + sm1[l_yp1]), 1.0e-8f);
                pgf_u_p[p] = -(sm3[l_xp1] - p_self) * inv_dx * rtx_inv;
                pgf_v_p[p] = -(sm3[l_yp1] - p_self) * inv_dy * rty_inv;

                float u_c = u0[idx];
                float v_c = v0[idx];
                float th_xm1 = sm2[l_xm1]; float th_xp1 = sm2[l_xp1]; float th_xp2 = sm2[l_xp2];
                float th_ym1 = sm2[l_ym1]; float th_yp1 = sm2[l_yp1]; float th_yp2 = sm2[l_yp2];
                float sgn_u = (u_c > 0.0f) ? 1.0f : ((u_c < 0.0f) ? -1.0f : 0.0f);
                float sgn_v = (v_c > 0.0f) ? 1.0f : ((v_c < 0.0f) ? -1.0f : 0.0f);
                tx_p[p] = ((-th_xm1 + 7.0f * thm_c + 7.0f * th_xp1 - th_xp2) + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * thm_c - th_xm1)) / 12.0f;
                ty_p[p] = ((-th_ym1 + 7.0f * thm_c + 7.0f * th_yp1 - th_yp2) + 0.25f * sgn_v * (th_yp2 - 3.0f * th_yp1 + 3.0f * thm_c - th_ym1)) / 12.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: load (u0[k], v0[k], u0[k+1], v0[k+1]) into sm0..sm3
        float u_sum = 0.0f;
        float v_sum = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                float uc = u0[idx];
                float vc = v0[idx];
                u_sum += uc;
                v_sum += vc;
                sm0[loc] = uc;
                sm1[loc] = vc;
                if (k + 1u < K) {
                    ulong idx_n = kn_off + ulong(loc);
                    sm2[loc] = u0[idx_n];
                    sm3[loc] = v0[idx_n];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float adv_u_p[4], adv_v_p[4], v_at_u_p[4], u_at_v_p[4], uwl_p[4], vwb_p[4];
        float uc_p[4], vc_p[4], un_p[4], vn_p[4];
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                uint iy = loc / nx;
                uint ix = loc - iy * nx;
                uint ix_m2 = (ix >= 2u) ? (ix - 2u) : (ix + nx - 2u);
                uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
                uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
                uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx);
                uint iy_m2 = (iy >= 2u) ? (iy - 2u) : (iy + ny - 2u);
                uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
                uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
                uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny);

                uint l_xm2 = iy * nx + ix_m2;
                uint l_xm1 = iy * nx + ix_m1;
                uint l_xp1 = iy * nx + ix_p1;
                uint l_xp2 = iy * nx + ix_p2;
                uint l_ym2 = iy_m2 * nx + ix;
                uint l_ym1 = iy_m1 * nx + ix;
                uint l_yp1 = iy_p1 * nx + ix;
                uint l_yp2 = iy_p2 * nx + ix;
                uint l_ym1_xp1 = iy_m1 * nx + ix_p1;
                uint l_yp1_xm1 = iy_p1 * nx + ix_m1;

                float u_c = sm0[loc];
                float u_xm2 = sm0[l_xm2]; float u_xm1 = sm0[l_xm1]; float u_xp1 = sm0[l_xp1]; float u_xp2 = sm0[l_xp2];
                float u_ym2 = sm0[l_ym2]; float u_ym1 = sm0[l_ym1]; float u_yp1 = sm0[l_yp1]; float u_yp2 = sm0[l_yp2];
                float u_yp1_xm1 = sm0[l_yp1_xm1];

                float v_c = sm1[loc];
                float v_xm2 = sm1[l_xm2]; float v_xm1 = sm1[l_xm1]; float v_xp1 = sm1[l_xp1]; float v_xp2 = sm1[l_xp2];
                float v_ym2 = sm1[l_ym2]; float v_ym1 = sm1[l_ym1]; float v_yp1 = sm1[l_yp1]; float v_yp2 = sm1[l_yp2];
                float v_ym1_xp1 = sm1[l_ym1_xp1];

                float u_c_left  = 0.5f * (u_c + u_xm1);
                float u_c_right = 0.5f * (u_c + u_xp1);
                float v_u_bot   = 0.5f * (v_ym1 + v_ym1_xp1);
                float v_u_top   = 0.5f * (v_c + v_xp1);
                float u_v_left  = 0.5f * (u_xm1 + u_yp1_xm1);
                float u_v_right = 0.5f * (u_c + u_yp1);
                float v_c_bot   = 0.5f * (v_c + v_ym1);
                float v_c_top   = 0.5f * (v_c + v_yp1);

                float cu_inv = ws3_cfl_inv(u_c_left, u_c_right, v_u_bot, v_u_top, inv_dx, inv_dy, dt_ac);
                float cv_inv = ws3_cfl_inv(u_v_left, u_v_right, v_c_bot, v_c_top, inv_dx, inv_dy, dt_ac);
                adv_u_p[p] = cu_inv * (
                    -(u_c_right * (ws3_face(u_xm1, u_c, u_xp1, u_xp2, u_c_right) - u_c)
                      - u_c_left * (ws3_face(u_xm2, u_xm1, u_c, u_xp1, u_c_left) - u_c)) * inv_dx
                    - (v_u_top * (ws3_face(u_ym1, u_c, u_yp1, u_yp2, v_u_top) - u_c)
                       - v_u_bot * (ws3_face(u_ym2, u_ym1, u_c, u_yp1, v_u_bot) - u_c)) * inv_dy
                );
                adv_v_p[p] = cv_inv * (
                    -(u_v_right * (ws3_face(v_xm1, v_c, v_xp1, v_xp2, u_v_right) - v_c)
                      - u_v_left * (ws3_face(v_xm2, v_xm1, v_c, v_xp1, u_v_left) - v_c)) * inv_dx
                    - (v_c_top * (ws3_face(v_ym1, v_c, v_yp1, v_yp2, v_c_top) - v_c)
                       - v_c_bot * (ws3_face(v_ym2, v_ym1, v_c, v_yp1, v_c_bot) - v_c)) * inv_dy
                );
                v_at_u_p[p] = 0.5f * (v_u_bot + v_u_top);
                u_at_v_p[p] = 0.5f * (u_v_left + u_v_right);
                uc_p[p] = u_c;
                vc_p[p] = v_c;
                if (k + 1u < K) {
                    un_p[p] = sm2[loc];
                    vn_p[p] = sm3[loc];
                    uwl_p[p] = 0.5f * (u_xm1 + sm2[l_xm1]);
                    vwb_p[p] = 0.5f * (v_ym1 + sm3[l_ym1]);
                } else {
                    un_p[p] = 0.0f; vn_p[p] = 0.0f;
                    uwl_p[p] = 0.0f; vwb_p[p] = 0.0f;
                }
            }
        }

        bool need_mean = ((has_cor != 0u || sp > 0.0f) && k >= k_sp0);
        float um_k = 0.0f, vm_k = 0.0f;
        if (need_mean) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sm0[lid] = u_sum;
            sm1[lid] = v_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint red_s = (bdim > 256u) ? 256u : ((bdim > 128u) ? 128u : ((bdim > 64u) ? 64u : ((bdim > 32u) ? 32u : 16u)));
            for (uint s = red_s; s > 0u; s >>= 1u) {
                if (lid < s && (lid + s) < bdim) {
                    sm0[lid] += sm0[lid + s];
                    sm1[lid] += sm1[lid + s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            um_k = sm0[0] * inv_sc;
            vm_k = sm1[0] * inv_sc;
        }

        // Phase 3a: load w0[k+1] into sm0 (when k+1 < K), compute w_ux_up/adv_w_h[k] & u1_v/v1_v & fx/fy
        float fx_p[4], fy_p[4], adv_wh_next[4];
        if (k + 1u < K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    sm0[loc] = w0[kn_off + ulong(loc)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong idx = k_off + ulong(loc);
                    uint iy = loc / nx;
                    uint ix = loc - iy * nx;
                    uint l_xm2 = iy * nx + ((ix >= 2u) ? (ix - 2u) : (ix + nx - 2u));
                    uint l_xm1 = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
                    uint l_xp1 = iy * nx + ((ix + 1u < nx) ? (ix + 1u) : 0u);
                    uint l_xp2 = iy * nx + ((ix + 2u < nx) ? (ix + 2u) : (ix + 2u - nx));
                    uint l_ym2 = ((iy >= 2u) ? (iy - 2u) : (iy + ny - 2u)) * nx + ix;
                    uint l_ym1 = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;
                    uint l_yp1 = ((iy + 1u < ny) ? (iy + 1u) : 0u) * nx + ix;
                    uint l_yp2 = ((iy + 2u < ny) ? (iy + 2u) : (iy + 2u - ny)) * nx + ix;

                    float w_c = sm0[loc];
                    float w_xm2 = sm0[l_xm2]; float w_xm1 = sm0[l_xm1]; float w_xp1 = sm0[l_xp1]; float w_xp2 = sm0[l_xp2];
                    float w_ym2 = sm0[l_ym2]; float w_ym1 = sm0[l_ym1]; float w_yp1 = sm0[l_yp1]; float w_yp2 = sm0[l_yp2];
                    float w_ux_up = 0.5f * (w_c + w_xp1);
                    float w_vy_up = 0.5f * (w_c + w_yp1);

                    float u_c = uc_p[p];
                    float v_c = vc_p[p];
                    float u_next = un_p[p];
                    float v_next = vn_p[p];
                    float u_w_right = 0.5f * (u_c + u_next);
                    float v_w_top = 0.5f * (v_c + v_next);
                    float cw_inv = ws3_cfl_inv(uwl_p[p], u_w_right, vwb_p[p], v_w_top, inv_dx, inv_dy, dt_ac);
                    adv_wh_next[p] = cw_inv * (
                        -(u_w_right * (ws3_face(w_xm1, w_c, w_xp1, w_xp2, u_w_right) - w_c)
                          - uwl_p[p] * (ws3_face(w_xm2, w_xm1, w_c, w_xp1, uwl_p[p]) - w_c)) * inv_dx
                        - (v_w_top * (ws3_face(w_ym1, w_c, w_yp1, w_yp2, v_w_top) - w_c)
                           - vwb_p[p] * (ws3_face(w_ym2, w_ym1, w_c, w_yp1, vwb_p[p]) - w_c)) * inv_dy
                    );

                    float vadv_u = 0.0f, vadv_v = 0.0f;
                    if (ws3_v) {
                        float wue = w_ux_up / (((dt_ac) > 0.0f) ? max(1.0f, fabs(w_ux_up) * (dt_ac / 0.45f) / dz_wu) : 1.0f);
                        float fu = (k > 0u && k + 2u < K)
                            ? ws3_face(u0[idx - M_u], u_c, u_next, u0[idx + 2ul * M_u], wue)
                            : 0.5f * (u_c + u_next);
                        vadv_u = -(wue * (fu - u_c) - uwf_dn[p] * (uf_dn[p] - u_c)) / dz_val;
                        uwf_dn[p] = wue;
                        uf_dn[p] = fu;
                        float wve = w_vy_up / (((dt_ac) > 0.0f) ? max(1.0f, fabs(w_vy_up) * (dt_ac / 0.45f) / dz_wu) : 1.0f);
                        float fv = (k > 0u && k + 2u < K)
                            ? ws3_face(v0[idx - M_u], v_c, v_next, v0[idx + 2ul * M_u], wve)
                            : 0.5f * (v_c + v_next);
                        vadv_v = -(wve * (fv - v_c) - vwf_dn[p] * (vf_dn[p] - v_c)) / dz_val;
                        vwf_dn[p] = wve;
                        vf_dn[p] = fv;
                    } else {
                        if (w_ux_up < 0.0f) {
                            float lim = (dt_ac > 0.0f) ? max(1.0f, (-w_ux_up) * (dt_ac / 0.45f) / dz_wu) : 1.0f;
                            vadv_u += (-w_ux_up / lim) * (u_next - u_c) / dz_wu;
                        }
                        if (w_vy_up < 0.0f) {
                            float lim = (dt_ac > 0.0f) ? max(1.0f, (-w_vy_up) * (dt_ac / 0.45f) / dz_wu) : 1.0f;
                            vadv_v += (-w_vy_up / lim) * (v_next - v_c) / dz_wu;
                        }
                        if (k > 0u) {
                            if (w_ux_dn[p] > 0.0f) {
                                float lim = (dt_ac > 0.0f) ? max(1.0f, w_ux_dn[p] * (dt_ac / 0.45f) / dz_wd) : 1.0f;
                                vadv_u += (-w_ux_dn[p] / lim) * (u_c - u_prev[p]) / dz_wd;
                            }
                            if (w_vy_dn[p] > 0.0f) {
                                float lim = (dt_ac > 0.0f) ? max(1.0f, w_vy_dn[p] * (dt_ac / 0.45f) / dz_wd) : 1.0f;
                                vadv_v += (-w_vy_dn[p] / lim) * (v_c - v_prev[p]) / dz_wd;
                            }
                        }
                    }

                    float damp_u = (sp > 0.0f) ? (sp * (u_c - um_k)) : 0.0f;
                    float damp_v = (sp > 0.0f) ? (sp * (v_c - vm_k)) : 0.0f;
                    float cor_u = (has_cor != 0u) ? (fc * (v_at_u_p[p] - vm_k)) : 0.0f;
                    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v_p[p] - um_k)) : 0.0f;
                    float tu_s = adv_u_p[p] + vadv_u + cor_u + du_sgs[idx] - damp_u;
                    float tv_s = adv_v_p[p] + vadv_v + cor_v + dv_sgs[idx] - damp_v;
                    float u1_v = u_c + dt_ac * (tu_s + pgf_u_p[p]);
                    float v1_v = v_c + dt_ac * (tv_s + pgf_v_p[p]);
                    u_out[idx] = u1_v;
                    v_out[idx] = v1_v;
                    fx_p[p] = rho_x_p[p] * (1.10f * u1_v - 0.10f * u_c);
                    fy_p[p] = rho_y_p[p] * (1.10f * v1_v - 0.10f * v_c);
                    w_ux_dn[p] = w_ux_up;
                    w_vy_dn[p] = w_vy_up;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint loc = lid + p * bdim;
                if (loc < stride_c) {
                    ulong idx = k_off + ulong(loc);
                    float u_c = uc_p[p];
                    float v_c = vc_p[p];
                    float vadv_u = 0.0f, vadv_v = 0.0f;
                    if (ws3_v) {
                        vadv_u = uwf_dn[p] * (uf_dn[p] - u_c) / dz_val;
                        vadv_v = vwf_dn[p] * (vf_dn[p] - v_c) / dz_val;
                    } else {
                        if (w_ux_dn[p] > 0.0f) {
                            float lim = (dt_ac > 0.0f) ? max(1.0f, w_ux_dn[p] * (dt_ac / 0.45f) / dz_wd) : 1.0f;
                            vadv_u = (-w_ux_dn[p] / lim) * (u_c - u_prev[p]) / dz_wd;
                        }
                        if (w_vy_dn[p] > 0.0f) {
                            float lim = (dt_ac > 0.0f) ? max(1.0f, w_vy_dn[p] * (dt_ac / 0.45f) / dz_wd) : 1.0f;
                            vadv_v = (-w_vy_dn[p] / lim) * (v_c - v_prev[p]) / dz_wd;
                        }
                    }
                    float damp_u = (sp > 0.0f) ? (sp * (u_c - um_k)) : 0.0f;
                    float damp_v = (sp > 0.0f) ? (sp * (v_c - vm_k)) : 0.0f;
                    float cor_u = (has_cor != 0u) ? (fc * (v_at_u_p[p] - vm_k)) : 0.0f;
                    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v_p[p] - um_k)) : 0.0f;
                    float tu_s = adv_u_p[p] + vadv_u + cor_u + du_sgs[idx] - damp_u;
                    float tv_s = adv_v_p[p] + vadv_v + cor_v + dv_sgs[idx] - damp_v;
                    float u1_v = u_c + dt_ac * (tu_s + pgf_u_p[p]);
                    float v1_v = v_c + dt_ac * (tv_s + pgf_v_p[p]);
                    u_out[idx] = u1_v;
                    v_out[idx] = v1_v;
                    fx_p[p] = rho_x_p[p] * (1.10f * u1_v - 0.10f * u_c);
                    fy_p[p] = rho_y_p[p] * (1.10f * v1_v - 0.10f * v_c);
                    adv_wh_next[p] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 3b: exchange fx, fy, fx*tx, fy*ty via sm0..sm3
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                sm0[loc] = fx_p[p];
                sm1[loc] = fy_p[p];
                sm2[loc] = fx_p[p] * tx_p[p];
                sm3[loc] = fy_p[p] * ty_p[p];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong tid_p = base_tid + ulong(loc);
                ulong idx = k_off + ulong(loc);
                uint iy = loc / nx;
                uint ix = loc - iy * nx;
                uint l_xm = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
                uint l_ym = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;

                float fx_v = fx_p[p];
                float fy_v = fy_p[p];
                float div_h_rho = (fx_v - sm0[l_xm]) * inv_dx + (fy_v - sm1[l_ym]) * inv_dy;
                float div_h_Thm = (fx_v * tx_p[p] - sm2[l_xm]) * inv_dx + (fy_v * ty_p[p] - sm3[l_ym]) * inv_dy;

                float r_c = r_cur[p];
                float T_c = T_cur[p];
                float q_c = q_cur[p];
                float r_next = 0.0f, T_next = 0.0f, q_next = 0.0f, thm_kp = 0.0f;
                if (k + 1u < K) {
                    ulong idx_p1 = idx + M_u;
                    r_next = rho0[idx_p1];
                    T_next = Thm0[idx_p1];
                    q_next = q_load[idx_p1];
                    thm_kp = T_next / max(r_next, 1.0e-8f);
                }

                float rdw_m = 0.0f;
                float thw_m = 0.0f;
                float fz_old_below = 0.0f, thm_w_below = 0.0f;
                float w_c_m = 0.0f;
                if (k > 0u) {
                    w_c_m = w0[idx];
                    rdw_m = 0.5f * (r_prev[p] + r_c);
                    thw_m = 0.5f * (thm_km[p] + thm_k[p]);
                    fz_old_below = rdw_m * w_c_m;
                    float sgn_dn = (w_c_m > 0.0f) ? 1.0f : ((w_c_m < 0.0f) ? -1.0f : 0.0f);
                    float beta_dn = clamp((fabs(w_c_m) * (dt_ac / max(dz_wd, 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                    thm_w_below = thw_m - 0.5f * beta_dn * sgn_dn * (thm_k[p] - thm_km[p]);
                }
                float fz_old_above = 0.0f, thm_w_above = 0.0f;
                float w_up_k = 0.0f;
                if (k + 1u < K) {
                    w_up_k = w0[idx + M_u];
                    float rdw_p = 0.5f * (r_c + r_next);
                    fz_old_above = rdw_p * w_up_k;
                    float sgn_up = (w_up_k > 0.0f) ? 1.0f : ((w_up_k < 0.0f) ? -1.0f : 0.0f);
                    float beta_up = clamp((fabs(w_up_k) * (dt_ac / max(dz_wu, 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                    thm_w_above = 0.5f * (thm_k[p] + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k[p]);
                }

                float r_dag = r_c - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
                float T_dag = T_c + dt_ac * (
                    -div_h_Thm
                    - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                    + tend_Thm_slow[idx]
                );
                rho_out[idx] = r_dag;
                Thm_out[idx] = T_dag;

                float T_blend = (1.0f - beta) * T_c + beta * T_dag;
                float p_blend = fma(dp_p[p], T_blend - T_c, ap_p[p]);
                float rt_blend = ((1.0f - beta) * r_c + beta * r_dag) * q_c;

                if (k > 0u) {
                    uint um = k - 1u;
                    ulong idx_m = ulong(um) * M_u + tid_p;
                    float rtw_m = 0.5f * (r_prev[p] * q_prev[p] + r_c * q_c);
                    float fac_p = bdt2 * (rdw_m / (rtw_m * dz_wd));
                    float fac_g = bdt2 * (0.5f * gravity * (rdw_m / rtw_m));
                    float c_dn = dp_prev[p] / dz_prev;
                    float c_up = dp_p[p] / dz_val;
                    float diag_m = max(1.0f + dt_ac * sp_m + fac_p * thw_m * (c_up + c_dn) + fac_g * (q_c / dz_val - q_prev[p] / dz_prev), 0.5f);
                    float dl_m = (um > 0u) ? (-fac_p * c_dn * thw_prev_m[p] + fac_g * (q_prev[p] / dz_prev)) : 0.0f;
                    float du_m = 0.0f;
                    if (um + 1u < n_int) {
                        float thw_next = 0.5f * (thm_k[p] + thm_kp);
                        du_m = -fac_p * c_up * thw_next - fac_g * (q_c / dz_val);
                    }
                    float inv_den = (um == 0u) ? (1.0f / diag_m) : (1.0f / (diag_m - dl_m * c_prev_tr[p]));
                    float c_m = (um + 1u < n_int) ? (du_m * inv_den) : 0.0f;
                    c_prev_tr[p] = c_m;

                    float w_below_m = w0[idx - M_u];
                    float dw_dz_dn = (w_c_m - w_below_m) / dz_prev;
                    float dw_dz_up = (w_up_k - w_c_m) / dz_val;
                    float w_pos = max(w_c_m, 0.0f);
                    float w_neg = min(w_c_m, 0.0f);
                    float lim_pos = (dt_ac > 0.0f) ? max(1.0f, w_pos * (dt_ac / 0.50f) / dz_prev) : 1.0f;
                    float lim_neg = (dt_ac > 0.0f) ? max(1.0f, (-w_neg) * (dt_ac / 0.50f) / dz_val) : 1.0f;
                    float adv_w_v = -((w_pos / lim_pos) * dw_dz_dn + (w_neg / lim_neg) * dw_dz_up);
                    float tw_s = adv_w_h_um[p] + adv_w_v + dw_sgs[idx];

                    float nh_imb = (p_blend - p_prev[p]) / dz_wd + 0.5f * (rt_blend + rt_prev[p]) * gravity;
                    float rhs_m = dt_ac * (rdw_m * tw_s - (rdw_m / max(rtw_m, 1.0e-8f)) * nh_imb - sp_m * fz_old_below);
                    float d_val = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - dl_m * d_prev_tr[p]) * inv_den);
                    d_prev_tr[p] = d_val;
                    ds_buf[idx_m] = d_val;
                    c_buf[idx_m] = c_m;
                    rdw_buf[idx_m] = rdw_m;
                    thw_buf[idx_m] = thw_m;
                    thw_prev_m[p] = thw_m;
                }

                r_prev[p] = r_c;
                q_prev[p] = q_c;
                dp_prev[p] = dp_p[p];
                p_prev[p] = p_blend;
                rt_prev[p] = rt_blend;
                thm_km[p] = thm_k[p];
                thm_k[p] = thm_kp;
                r_cur[p] = r_next;
                T_cur[p] = T_next;
                q_cur[p] = q_next;
                u_prev[p] = uc_p[p];
                v_prev[p] = vc_p[p];
                adv_w_h_um[p] = adv_wh_next[p];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Backward Thomas sweep + implicit vertical flux update (100% column-local)
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc >= stride_c) continue;
        ulong tid_p = base_tid + ulong(loc);
        w_out[tid_p] = 0.0f;
        w_out[ulong(K) * M_u + tid_p] = 0.0f;
        float dfz_above = 0.0f;
        float thm_w_above = 0.0f;
        for (int ki = int(K) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            ulong idx = ulong(k) * M_u + tid_p;
            float dfz_below = 0.0f;
            float thm_w_below = 0.0f;
            if (k > 0u) {
                uint um = k - 1u;
                ulong idx_m = ulong(um) * M_u + tid_p;
                float ds_m = ds_buf[idx_m];
                dfz_below = (k == K - 1u) ? ds_m : (ds_m - c_buf[idx_m] * dfz_above);
                float rdw_m = rdw_buf[idx_m];
                thm_w_below = thw_buf[idx_m];
                float fz_old_m = rdw_m * w0[idx];
                w_out[idx] = (fz_old_m + dfz_below) / max(rdw_m, 1.0e-8f);
            }
            float dz_val = dz_c[ulong(k) * dz_cols_u + col_dz_u];
            rho_out[idx] = max(rho_out[idx] - beta * dt_ac * (dfz_above - dfz_below) / dz_val, 1.0e-8f);
            Thm_out[idx] = Thm_out[idx] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_below * dfz_below) / dz_val;
            dfz_above = dfz_below;
            thm_w_above = thm_w_below;
        }
    }
}

// =========================================================================
// 22. Fused Shadow-Pool Pre-CRM Reanchor+Mean & Post-CRM Sanitize+Mean
// =========================================================================

inline float aoba_sane(float x, float nan_v, float ninf_v, float pinf_v) {
    if (isnan(x)) return nan_v;
    if (isinf(x)) return (x < 0.0f) ? ninf_v : pinf_v;
    return x;
}

kernel void crm_pool_reanchor_pre_tg(
    device float* rho_d          [[buffer(0)]],
    device float* theta_m        [[buffer(1)]],
    device float* q_v            [[buffer(2)]],
    device float* q_c            [[buffer(3)]],
    device float* q_i            [[buffer(4)]],
    device float* q_n            [[buffer(5)]],
    device float* q_p            [[buffer(6)]],
    device float* u              [[buffer(7)]],
    device float* v              [[buffer(8)]],
    device float* w              [[buffer(9)]],
    device const float* qke      [[buffer(10)]],
    device float* q_r            [[buffer(11)]],
    device float* q_s            [[buffer(12)]],
    device float* q_g            [[buffer(13)]],
    device float* n_c            [[buffer(14)]],
    device float* n_i            [[buffer(15)]],
    device const float* rho_h    [[buffer(16)]],
    device const float* thm_h    [[buffer(17)]],
    device const float* qv_h     [[buffer(18)]],
    device const float* qc_h     [[buffer(19)]],
    device const float* qi_h     [[buffer(20)]],
    device const float* u_h      [[buffer(21)]],
    device const float* v_h      [[buffer(22)]],
    device const float* dthm_ls  [[buffer(23)]],
    device const float* dqn_ls   [[buffer(24)]],
    device float* pre_means_out  [[buffer(25)]], // [8, nz, n_pool]
    constant ulong4& u_p0        [[buffer(26)]], // [nz, n_pool, stride_c, (flags<<16)|k_top_crm]
    constant float4& f_p0        [[buffer(27)]], // [alpha_nudg, dt, 0, 0]
    uint lid                     [[thread_position_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_pool = uint(u_p0.y);
    uint stride_c = uint(u_p0.z);
    uint k_top_crm = uint(u_p0.w & 0xFFFFu);
    uint flags = uint(u_p0.w >> 16);
    uint k = tg_id / n_pool;
    uint slot = tg_id - k * n_pool;
    uint bdim = (stride_c <= 256u) ? stride_c : ((stride_c <= 1024u) ? 256u : 512u);
    if (k >= nz || slot >= n_pool || stride_c == 0u || stride_c > 2048u || lid >= bdim) return;
    uint red_s = (bdim > 256u) ? 256u : 128u;

    ulong M_u = ulong(n_pool) * ulong(stride_c);
    ulong k_off = ulong(k) * M_u + ulong(slot) * ulong(stride_c);
    ulong hk = ulong(k) * ulong(n_pool) + ulong(slot);
    ulong pk_tot = ulong(nz) * ulong(n_pool);
    float inv_sc = 1.0f / float(stride_c);
    float alpha_nudg = f_p0.x;
    float dt = f_p0.y;
    bool has_ktop = (k_top_crm > 0u && k_top_crm < nz);
    bool is_locked = (has_ktop && k >= k_top_crm);

    threadgroup float sm0[512];
    threadgroup float sm1[512];
    threadgroup float sm2[512];
    threadgroup float sm3[512];

    // 1. Shift rho_d mean toward rho_h and sanitize core scalars
    float r_sum_orig = 0.0f;
    float r_v[4], thm_v[4], qv_v[4], qc_v[4], qi_v[4], qp_v[4];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            float rv = rho_d[k_off + ulong(loc)];
            r_v[p] = rv;
            r_sum_orig += rv;
        } else {
            r_v[p] = 0.0f;
        }
    }
    sm0[lid] = r_sum_orig;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = red_s; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) sm0[lid] += sm0[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float drho_t = is_locked ? (rho_h[hk] - sm0[0] * inv_sc) : (alpha_nudg * (rho_h[hk] - sm0[0] * inv_sc));

    float sum_r = 0.0f, sum_rthm = 0.0f, sum_rqci = 0.0f, sum_rqvc = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            ulong idx = k_off + ulong(loc);
            float rv = max(aoba_sane(r_v[p] + drho_t, 1.0f, -3.4e38f, 3.4e38f), 1.0e-8f);
            rho_d[idx] = rv;
            r_v[p] = rv;

            float tv = aoba_sane(theta_m[idx], 300.0f, 50.0f, 1.0e5f);
            float qvv = max(aoba_sane(q_v[idx], 0.0f, 0.0f, 0.95f), 0.0f);
            float qcv = max(aoba_sane(q_c[idx], 0.0f, 0.0f, 0.95f), 0.0f);
            float qiv = max(aoba_sane(q_i[idx], 0.0f, 0.0f, 0.95f), 0.0f);
            thm_v[p] = tv;
            qv_v[p] = qvv;
            qc_v[p] = qcv;
            qi_v[p] = qiv;
            q_c[idx] = qcv;
            q_i[idx] = qiv;

            float qpv;
            if ((flags & 1u) != 0u) {
                float qrv = max(aoba_sane(q_r[idx], 0.0f, -3.4e38f, 3.4e38f), 0.0f);
                float qsv = max(aoba_sane(q_s[idx], 0.0f, -3.4e38f, 3.4e38f), 0.0f);
                float qgv = max(aoba_sane(q_g[idx], 0.0f, -3.4e38f, 3.4e38f), 0.0f);
                q_r[idx] = qrv; q_s[idx] = qsv; q_g[idx] = qgv;
                qpv = qrv + qsv + qgv;
                q_p[idx] = qpv;
            } else {
                qpv = max(aoba_sane(q_p[idx], 0.0f, 0.0f, 0.95f), 0.0f);
                q_p[idx] = qpv;
            }
            qp_v[p] = qpv;

            if ((flags & 2u) != 0u) {
                float ncv = max(aoba_sane(n_c[idx], 0.0f, 0.0f, 1.0e15f), qcv * (1.0f / 4.712389e-11f));
                n_c[idx] = ncv;
            }
            if ((flags & 4u) != 0u) {
                float niv = max(aoba_sane(n_i[idx], 0.0f, 0.0f, 1.0e15f), qiv * (1.0f / 2.379249e-9f));
                n_i[idx] = niv;
            }

            if (has_ktop && k >= k_top_crm + 1u) {
                w[idx] = 0.0f;
            } else {
                w[idx] = clamp(aoba_sane(w[idx], 0.0f, -150.0f, 150.0f), -150.0f, 150.0f);
            }
            if (k == nz - 1u) {
                ulong top_idx = ulong(nz) * M_u + ulong(slot) * ulong(stride_c) + ulong(loc);
                w[top_idx] = has_ktop ? 0.0f : clamp(aoba_sane(w[top_idx], 0.0f, -150.0f, 150.0f), -150.0f, 150.0f);
            }

            sum_r += rv;
            sum_rthm += rv * tv;
            sum_rqci += rv * (qcv + qiv);
            sum_rqvc += rv * qvv;
        } else {
            thm_v[p] = 0.0f; qv_v[p] = 0.0f; qc_v[p] = 0.0f; qi_v[p] = 0.0f; qp_v[p] = 0.0f;
        }
    }

    // 2. Nudge theta_m and q_v (or apply host lock above k_top_crm)
    float qn_v[4];
    if (is_locked) {
        float rl_l = max(rho_h[hk], 1.0e-8f);
        float th_l = thm_h[hk];
        float qv_l = qv_h[hk];
        float qc_l = qc_h[hk];
        float qi_l = qi_h[hk];
        float qn_l = qv_l + qc_l + qi_l;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                rho_d[idx] = rl_l;   r_v[p] = rl_l;
                theta_m[idx] = th_l; thm_v[p] = th_l;
                q_v[idx] = qv_l;     qv_v[p] = qv_l;
                q_c[idx] = qc_l;     qc_v[p] = qc_l;
                q_i[idx] = qi_l;     qi_v[p] = qi_l;
                q_n[idx] = qn_l;     qn_v[p] = qn_l;
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm0[lid] = sum_r;
        sm1[lid] = sum_rthm;
        sm2[lid] = sum_rqci;
        sm3[lid] = sum_rqvc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = red_s; s > 0u; s >>= 1u) {
            if (lid < s && (lid + s) < bdim) {
                sm0[lid] += sm0[lid + s];
                sm1[lid] += sm1[lid + s];
                sm2[lid] += sm2[lid + s];
                sm3[lid] += sm3[lid + s];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r_mean = sm0[0] * inv_sc;
        float inv_rt = 1.0f / max(r_mean, 1.0e-8f);
        float thm_cm = sm1[0] * inv_sc * inv_rt;
        float qv_cm = sm3[0] * inv_sc * inv_rt;

        float thm_an[4], qv_an[4];
        float sum_ran = 0.0f;
        float my_min = 1.0e30f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                float ta = thm_v[p] - thm_cm;
                float qa = max(qv_v[p], 0.0f) - qv_cm;
                thm_an[p] = ta;
                qv_an[p] = qa;
                sum_ran += r_v[p] * ta;
                my_min = min(my_min, qa);
            } else {
                thm_an[p] = 0.0f; qv_an[p] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sm0[lid] = sum_ran;
        sm1[lid] = my_min;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = red_s; s > 0u; s >>= 1u) {
            if (lid < s && (lid + s) < bdim) {
                sm0[lid] += sm0[lid + s];
                sm1[lid] = min(sm1[lid], sm1[lid + s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float thm_tgt = thm_cm + alpha_nudg * (thm_h[hk] - thm_cm);
        float thm_an_mean = sm0[0] * inv_sc * inv_rt;
        // Nudge teacher q_v strictly toward host synoptic vapor qv_h (never qn_h - q_cond_tea),
        // preventing host condensate bias from injecting spurious vapor supersaturation into teacher CRM.
        float qv_tgt_tea = max(qv_h[hk], 0.0f);
        float tb = max(qv_cm + alpha_nudg * (qv_tgt_tea - qv_cm), 0.0f);
        float min_an = sm1[0];
        // Lower-bound-only positivity contraction preserves column water without arbitrary upper clipping.
        float alpha_lo = (min_an < -1.0e-12f) ? clamp(tb / max(-min_an, 1.0e-12f), 0.0f, 1.0f) : 1.0f;

        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint loc = lid + p * bdim;
            if (loc < stride_c) {
                ulong idx = k_off + ulong(loc);
                float th_n = max(thm_tgt + (thm_an[p] - thm_an_mean), 50.0f);
                float qv_n = max(tb + alpha_lo * qv_an[p], 0.0f);
                float qc_n = qc_v[p];
                float qi_n = qi_v[p];
                float qn_n = qv_n + qc_n + qi_n;
                theta_m[idx] = th_n; thm_v[p] = th_n;
                q_v[idx] = qv_n;     qv_v[p] = qv_n;
                q_c[idx] = qc_n;     qc_v[p] = qc_n;
                q_i[idx] = qi_n;     qi_v[p] = qi_n;
                q_n[idx] = qn_n;     qn_v[p] = qn_n;
            }
        }
    }

    // 3. Variance-contracting horizontal wind nudging
    float u_v[4], v_v[4];
    float sum_u = 0.0f, sum_v = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            ulong idx = k_off + ulong(loc);
            float uv = aoba_sane(u[idx], 0.0f, -500.0f, 500.0f);
            float vv = aoba_sane(v[idx], 0.0f, -500.0f, 500.0f);
            u_v[p] = uv; v_v[p] = vv;
            sum_u += uv; sum_v += vv;
        } else {
            u_v[p] = 0.0f; v_v[p] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm0[lid] = sum_u;
    sm1[lid] = sum_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = red_s; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s];
            sm1[lid] += sm1[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float u_cm = sm0[0] * inv_sc;
    float v_cm = sm1[0] * inv_sc;
    float u_an[4], v_an[4];
    float sum_ua = 0.0f, sum_va = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            float ua = u_v[p] - u_cm;
            float va = v_v[p] - v_cm;
            u_an[p] = ua; v_an[p] = va;
            sum_ua += ua; sum_va += va;
        } else {
            u_an[p] = 0.0f; v_an[p] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm0[lid] = sum_ua;
    sm1[lid] = sum_va;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = red_s; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s];
            sm1[lid] += sm1[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float u_an_m = sm0[0] * inv_sc;
    float v_an_m = sm1[0] * inv_sc;
    float u_tgt = u_cm + alpha_nudg * (u_h[hk] - u_cm);
    float v_tgt = v_cm + alpha_nudg * (v_h[hk] - v_cm);
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            ulong idx = k_off + ulong(loc);
            u[idx] = u_tgt + (u_an[p] - u_an_m);
            v[idx] = v_tgt + (v_an[p] - v_an_m);
        }
    }

    // 4. Compute pre-CRM mass-weighted column means [rho_tp, thm_tp, qn_tp, qp_tp, qc_tp, qi_tp, qv_tp, qke_tp]
    float sr = 0.0f, srt = 0.0f, srn = 0.0f, srp = 0.0f, src = 0.0f, sri = 0.0f, sqke = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            float rv = r_v[p];
            sr += rv;
            srt += rv * thm_v[p];
            srn += rv * qn_v[p];
            srp += rv * qp_v[p];
            src += rv * qc_v[p];
            sri += rv * qi_v[p];
            sqke += qke[k_off + ulong(loc)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm0[lid] = sr;
    sm1[lid] = srt;
    sm2[lid] = srn;
    sm3[lid] = srp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = red_s; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s];
            sm1[lid] += sm1[lid + s];
            sm2[lid] += sm2[lid + s];
            sm3[lid] += sm3[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rho_tp = sm0[0] * inv_sc;
    float inv_rtp = 1.0f / max(rho_tp, 1.0e-8f);
    float thm_tp = (sm1[0] * inv_sc) * inv_rtp + (is_locked ? 0.0f : (dt * dthm_ls[hk]));
    float qn_tp = max((sm2[0] * inv_sc) * inv_rtp + (is_locked ? 0.0f : (dt * dqn_ls[hk])), 0.0f);
    float qp_tp = max((sm3[0] * inv_sc) * inv_rtp, 0.0f);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm0[lid] = src;
    sm1[lid] = sri;
    sm2[lid] = sqke;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = red_s; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s];
            sm1[lid] += sm1[lid + s];
            sm2[lid] += sm2[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        float qc_tp = max((sm0[0] * inv_sc) * inv_rtp, 0.0f);
        float qi_tp = max((sm1[0] * inv_sc) * inv_rtp, 0.0f);
        float qci_tp = qc_tp + qi_tp;
        if (qci_tp > qn_tp) {
            float sc = qn_tp / max(qci_tp, 1.0e-12f);
            qc_tp *= sc;
            qi_tp *= sc;
        }
        float qv_tp = max(qn_tp - qc_tp - qi_tp, 0.0f);
        float qke_tp = sm2[0] * inv_sc;
        pre_means_out[hk]                = rho_tp;
        pre_means_out[pk_tot + hk]       = thm_tp;
        pre_means_out[2ul * pk_tot + hk] = qn_tp;
        pre_means_out[3ul * pk_tot + hk] = qp_tp;
        pre_means_out[4ul * pk_tot + hk] = qc_tp;
        pre_means_out[5ul * pk_tot + hk] = qi_tp;
        pre_means_out[6ul * pk_tot + hk] = qv_tp;
        pre_means_out[7ul * pk_tot + hk] = qke_tp;
    }
}

kernel void crm_pool_check_finite_tg(
    device const float* theta_m  [[buffer(0)]],
    device const float* q_n      [[buffer(1)]],
    device const float* q_c      [[buffer(2)]],
    device const float* q_i      [[buffer(3)]],
    device const float* w        [[buffer(4)]],
    device const float* rain_col [[buffer(5)]],
    device const float* snow_col [[buffer(6)]],
    device const float* rain_sub [[buffer(7)]],
    device const float* snow_sub [[buffer(8)]],
    device uchar* ok_out         [[buffer(9)]],
    device float* rain_c_out     [[buffer(10)]],
    device float* snow_c_out     [[buffer(11)]],
    device float* rain_s_out     [[buffer(12)]],
    device float* snow_s_out     [[buffer(13)]],
    constant ulong4& u_p0        [[buffer(14)]], // [nz, n_pool, stride_c, has_sub_pr]
    uint lid                     [[thread_position_in_threadgroup]],
    uint slot                    [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_pool = uint(u_p0.y);
    uint stride_c = uint(u_p0.z);
    uint has_sub = uint(u_p0.w);
    uint bdim = (stride_c <= 256u) ? stride_c : 256u;
    if (slot >= n_pool || stride_c == 0u || lid >= bdim) return;

    ulong M_u = ulong(n_pool) * ulong(stride_c);
    ulong slot_off = ulong(slot) * ulong(stride_c);
    uint ok_loc = 1u;
    if (lid == 0u) {
        float rc = rain_col[slot];
        float sc = snow_col[slot];
        if (isnan(rc) || isinf(rc) || isnan(sc) || isinf(sc)) ok_loc = 0u;
    }
    for (uint k = 0u; k < nz; ++k) {
        ulong k_off = ulong(k) * M_u + slot_off;
        for (uint loc = lid; loc < stride_c; loc += bdim) {
            ulong idx = k_off + ulong(loc);
            float tv = theta_m[idx];
            float qnv = q_n[idx];
            float qcv = q_c[idx];
            float qiv = q_i[idx];
            float wv = w[idx];
            if (isnan(tv) || isinf(tv) || !(tv > 100.0f && tv < 1.0e5f)
                || isnan(qnv) || isinf(qnv) || isnan(qcv) || isinf(qcv)
                || isnan(qiv) || isinf(qiv) || isnan(wv) || isinf(wv)) {
                ok_loc = 0u;
            }
            if (k == nz - 1u) {
                float wtop = w[ulong(nz) * M_u + slot_off + ulong(loc)];
                if (isnan(wtop) || isinf(wtop)) ok_loc = 0u;
            }
        }
    }

    threadgroup uint sm_ok[256];
    sm_ok[lid] = ok_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm_ok[lid] &= sm_ok[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint all_ok = sm_ok[0];
    if (lid == 0u) {
        ok_out[slot] = uchar(all_ok);
        rain_c_out[slot] = all_ok ? rain_col[slot] : 0.0f;
        snow_c_out[slot] = all_ok ? snow_col[slot] : 0.0f;
    }
    if (has_sub != 0u) {
        for (uint loc = lid; loc < stride_c; loc += bdim) {
            ulong idx_s = slot_off + ulong(loc);
            rain_s_out[idx_s] = all_ok ? rain_sub[idx_s] : 0.0f;
            snow_s_out[idx_s] = all_ok ? snow_sub[idx_s] : 0.0f;
        }
    }
}

kernel void crm_pool_check_finite_kz_tg(
    device const float* rho_d    [[buffer(0)]],
    device const float* theta_m  [[buffer(1)]],
    device const float* q_n      [[buffer(2)]],
    device const float* q_p      [[buffer(3)]],
    device const float* q_c      [[buffer(4)]],
    device const float* q_i      [[buffer(5)]],
    device const float* u        [[buffer(6)]],
    device const float* v        [[buffer(7)]],
    device const float* w        [[buffer(8)]],
    device const float* rain_col [[buffer(9)]],
    device const float* snow_col [[buffer(10)]],
    device uchar* ok_kz          [[buffer(11)]], // [nz * n_pool]
    constant ulong4& u_p0        [[buffer(12)]], // [nz, n_pool, stride_c, 0]
    uint lid                     [[thread_position_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_pool = uint(u_p0.y);
    uint stride_c = uint(u_p0.z);
    uint k = tg_id / n_pool;
    uint slot = tg_id - k * n_pool;
    uint bdim = (stride_c <= 256u) ? stride_c : 256u;
    if (k >= nz || slot >= n_pool || stride_c == 0u || lid >= bdim) return;

    ulong M_u = ulong(n_pool) * ulong(stride_c);
    ulong slot_off = ulong(slot) * ulong(stride_c);
    ulong k_off = ulong(k) * M_u + slot_off;
    uint ok_loc = 1u;
    if (k == 0u && lid == 0u) {
        float rc = rain_col[slot];
        float sc = snow_col[slot];
        if (isnan(rc) || isinf(rc) || !(rc >= 0.0f && rc < 0.95f)
            || isnan(sc) || isinf(sc) || !(sc >= 0.0f && sc < 0.95f)) ok_loc = 0u;
    }
    for (uint loc = lid; loc < stride_c; loc += bdim) {
        ulong idx = k_off + ulong(loc);
        float rv = rho_d[idx];
        float tv = theta_m[idx];
        float qnv = q_n[idx];
        float qpv = q_p[idx];
        float qcv = q_c[idx];
        float qiv = q_i[idx];
        float uv = u[idx];
        float vv = v[idx];
        float wv = w[idx];
        if (isnan(rv) || isinf(rv) || !(rv > 1.0e-7f && rv < 100.0f)
            || isnan(tv) || isinf(tv) || !(tv > 50.0f && tv < 1.0e5f)
            || isnan(qnv) || isinf(qnv) || !(qnv >= -1.0e-4f && qnv < 0.95f)
            || isnan(qpv) || isinf(qpv) || !(qpv >= -1.0e-4f && qpv < 0.10f)
            || isnan(qcv) || isinf(qcv) || !(qcv >= -1.0e-4f && qcv < 0.10f)
            || isnan(qiv) || isinf(qiv) || !(qiv >= -1.0e-4f && qiv < 0.10f)
            || isnan(uv) || isinf(uv) || !(fabs(uv) < 500.0f)
            || isnan(vv) || isinf(vv) || !(fabs(vv) < 500.0f)
            || isnan(wv) || isinf(wv) || !(fabs(wv) < 150.0f)) {
            ok_loc = 0u;
        }
        if (k == nz - 1u) {
            float wtop = w[ulong(nz) * M_u + slot_off + ulong(loc)];
            if (isnan(wtop) || isinf(wtop) || !(fabs(wtop) < 150.0f)) ok_loc = 0u;
        }
    }

    threadgroup uint sm_ok[256];
    sm_ok[lid] = ok_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm_ok[lid] &= sm_ok[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        ok_kz[tg_id] = uchar(sm_ok[0]);
    }
}

kernel void crm_pool_finalize_finite_tg(
    device const uchar* ok_kz    [[buffer(0)]], // [nz * n_pool]
    device const float* rain_col [[buffer(1)]],
    device const float* snow_col [[buffer(2)]],
    device const float* rain_sub [[buffer(3)]],
    device const float* snow_sub [[buffer(4)]],
    device uchar* ok_out         [[buffer(5)]],
    device float* rain_c_out     [[buffer(6)]],
    device float* snow_c_out     [[buffer(7)]],
    device float* rain_s_out     [[buffer(8)]],
    device float* snow_s_out     [[buffer(9)]],
    constant ulong4& u_p0        [[buffer(10)]], // [nz, n_pool, stride_c, has_sub_pr]
    uint lid                     [[thread_position_in_threadgroup]],
    uint slot                    [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_pool = uint(u_p0.y);
    uint stride_c = uint(u_p0.z);
    uint has_sub = uint(u_p0.w);
    uint bdim = (stride_c <= 256u) ? stride_c : 256u;
    if (slot >= n_pool || stride_c == 0u || lid >= bdim) return;

    uint ok_loc = 1u;
    for (uint k = lid; k < nz; k += bdim) {
        if (ok_kz[k * n_pool + slot] == 0u) ok_loc = 0u;
    }
    threadgroup uint sm_ok[256];
    sm_ok[lid] = ok_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm_ok[lid] &= sm_ok[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint all_ok = sm_ok[0];
    if (lid == 0u) {
        ok_out[slot] = uchar(all_ok);
        rain_c_out[slot] = all_ok ? rain_col[slot] : 0.0f;
        snow_c_out[slot] = all_ok ? snow_col[slot] : 0.0f;
    }
    if (has_sub != 0u) {
        ulong slot_off = ulong(slot) * ulong(stride_c);
        for (uint loc = lid; loc < stride_c; loc += bdim) {
            ulong idx_s = slot_off + ulong(loc);
            rain_s_out[idx_s] = all_ok ? rain_sub[idx_s] : 0.0f;
            snow_s_out[idx_s] = all_ok ? snow_sub[idx_s] : 0.0f;
        }
    }
}

kernel void crm_pool_post_apply_mean_tg(
    device float* rho_d          [[buffer(0)]],
    device float* theta_m        [[buffer(1)]],
    device float* q_n            [[buffer(2)]],
    device float* q_p            [[buffer(3)]],
    device float* q_v            [[buffer(4)]],
    device float* q_c            [[buffer(5)]],
    device float* q_i            [[buffer(6)]],
    device float* u              [[buffer(7)]],
    device float* v              [[buffer(8)]],
    device float* w              [[buffer(9)]],
    device const float* rho_fb   [[buffer(10)]],
    device const float* thm_fb   [[buffer(11)]],
    device const float* qn_fb    [[buffer(12)]],
    device const float* qp_fb    [[buffer(13)]],
    device const float* qv_fb    [[buffer(14)]],
    device const float* qc_fb    [[buffer(15)]],
    device const float* qi_fb    [[buffer(16)]],
    device const float* u_fb     [[buffer(17)]],
    device const float* v_fb     [[buffer(18)]],
    device const uchar* ok_in    [[buffer(19)]],
    device float* post_means_out [[buffer(20)]], // [10, nz, n_pool]
    constant ulong4& u_p0        [[buffer(21)]], // [nz, n_pool, stride_c, 0]
    uint lid                     [[thread_position_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_pool = uint(u_p0.y);
    uint stride_c = uint(u_p0.z);
    uint k = tg_id / n_pool;
    uint slot = tg_id - k * n_pool;
    uint bdim = (stride_c <= 256u) ? stride_c : 256u;
    if (k >= nz || slot >= n_pool || stride_c == 0u || lid >= bdim) return;

    uint n_pts = (stride_c + bdim - 1u) / bdim;
    ulong M_u = ulong(n_pool) * ulong(stride_c);
    ulong slot_off = ulong(slot) * ulong(stride_c);
    ulong k_off = ulong(k) * M_u + slot_off;
    ulong hk = ulong(k) * ulong(n_pool) + ulong(slot);
    ulong pk_tot = ulong(nz) * ulong(n_pool);
    float inv_sc = 1.0f / float(stride_c);
    bool is_ok = (ok_in[slot] != 0u);

    float sr = 0.0f, srt = 0.0f, srn = 0.0f, srp = 0.0f;
    float srv = 0.0f, src = 0.0f, sri = 0.0f, sfcl = 0.0f;
    float su = 0.0f, sv = 0.0f;
    for (uint p = 0u; p < n_pts; ++p) {
        uint loc = lid + p * bdim;
        if (loc < stride_c) {
            ulong idx = k_off + ulong(loc);
            float rv, tv, qnv, qpv, qvv, qcv, qiv, uv, vv;
            if (is_ok) {
                rv = rho_d[idx];
                tv = theta_m[idx];
                qnv = q_n[idx];
                qpv = q_p[idx];
                qvv = q_v[idx];
                qcv = q_c[idx];
                qiv = q_i[idx];
                uv = u[idx];
                vv = v[idx];
            } else {
                rv = rho_fb[hk]; rho_d[idx] = rv;
                tv = thm_fb[hk]; theta_m[idx] = tv;
                qnv = qn_fb[hk]; q_n[idx] = qnv;
                qpv = qp_fb[hk]; q_p[idx] = qpv;
                qvv = qv_fb[hk]; q_v[idx] = qvv;
                qcv = qc_fb[hk]; q_c[idx] = qcv;
                qiv = qi_fb[hk]; q_i[idx] = qiv;
                uv = u_fb[hk];   u[idx] = uv;
                vv = v_fb[hk];   v[idx] = vv;
                w[idx] = 0.0f;
                if (k == nz - 1u) w[ulong(nz) * M_u + slot_off + ulong(loc)] = 0.0f;
            }
            sr += rv;
            srt += rv * tv;
            srn += rv * qnv;
            srp += rv * qpv;
            srv += rv * qvv;
            src += rv * qcv;
            sri += rv * qiv;
            sfcl += clamp(((qcv + qiv) - 2.0e-7f) / 2.8e-6f, 0.0f, 1.0f);
            su += uv;
            sv += vv;
        }
    }

    threadgroup float sm0[256];
    threadgroup float sm1[256];
    threadgroup float sm2[256];
    threadgroup float sm3[256];

    sm0[lid] = sr; sm1[lid] = srt; sm2[lid] = srn; sm3[lid] = srp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s]; sm1[lid] += sm1[lid + s];
            sm2[lid] += sm2[lid + s]; sm3[lid] += sm3[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rt_m = sm0[0] * inv_sc;
    float irt = 1.0f / max(rt_m, 1.0e-8f);
    float thm_po = (sm1[0] * inv_sc) * irt;
    float qn_po = (sm2[0] * inv_sc) * irt;
    float qp_po = (sm3[0] * inv_sc) * irt;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm0[lid] = srv; sm1[lid] = src; sm2[lid] = sri; sm3[lid] = sfcl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s]; sm1[lid] += sm1[lid + s];
            sm2[lid] += sm2[lid + s]; sm3[lid] += sm3[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float qv_po = (sm0[0] * inv_sc) * irt;
    float qc_po = (sm1[0] * inv_sc) * irt;
    float qi_po = (sm2[0] * inv_sc) * irt;
    float f_cl_t = sm3[0] * inv_sc;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm0[lid] = su; sm1[lid] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && (lid + s) < bdim) {
            sm0[lid] += sm0[lid + s]; sm1[lid] += sm1[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        post_means_out[hk]                = rt_m;
        post_means_out[pk_tot + hk]       = thm_po;
        post_means_out[2ul * pk_tot + hk] = qn_po;
        post_means_out[3ul * pk_tot + hk] = qp_po;
        post_means_out[4ul * pk_tot + hk] = qv_po;
        post_means_out[5ul * pk_tot + hk] = qc_po;
        post_means_out[6ul * pk_tot + hk] = qi_po;
        post_means_out[7ul * pk_tot + hk] = sm0[0] * inv_sc;
        post_means_out[8ul * pk_tot + hk] = sm1[0] * inv_sc;
        post_means_out[9ul * pk_tot + hk] = f_cl_t;
    }
}

kernel void crm_post_dyn_pre_mynn(
    device const float* rho_d     [[buffer(0)]],
    device const float* Thm_cur   [[buffer(1)]],
    device const float* u_stag_in [[buffer(2)]],
    device const float* v_stag_in [[buffer(3)]],
    device const float* q_n       [[buffer(4)]],
    device const float* q_c_in    [[buffer(5)]],
    device const float* q_i_in    [[buffer(6)]],
    device const float* u_gal     [[buffer(7)]],
    device const float* v_gal     [[buffer(8)]],
    device float* theta_m_out     [[buffer(9)]],
    device float* q_c_out         [[buffer(10)]],
    device float* q_i_out         [[buffer(11)]],
    device float* q_v_out         [[buffer(12)]],
    device float* u_stag_out      [[buffer(13)]],
    device float* v_stag_out      [[buffer(14)]],
    device float* u_mynn_out      [[buffer(15)]],
    device float* v_mynn_out      [[buffer(16)]],
    constant ulong4& u_p0         [[buffer(17)]], // [nz, n_col, ny, nx]
    constant ulong4& u_p1         [[buffer(18)]], // [flags, 0, 0, 0]
    uint gid                      [[thread_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint stride_c = ny * nx;
    ulong M_u = ulong(n_col) * ulong(stride_c);
    ulong tot = ulong(nz) * M_u;
    if (ulong(gid) >= tot || stride_c == 0u) return;

    uint flags = uint(u_p1.x);
    bool has_ugal = (flags & 1u) != 0u;
    bool has_vgal = (flags & 2u) != 0u;
    bool want_mynn = (flags & 4u) != 0u;

    ulong k = ulong(gid) / M_u;
    ulong tid = ulong(gid) - k * M_u;
    uint col = uint(tid / ulong(stride_c));
    uint rem = uint(tid - ulong(col) * ulong(stride_c));
    uint iy = rem / nx;
    uint ix = rem - iy * nx;

    float ug = has_ugal ? u_gal[col] : 0.0f;
    float vg = has_vgal ? v_gal[col] : 0.0f;
    float u0 = u_stag_in[gid] + ug;
    float v0 = v_stag_in[gid] + vg;
    u_stag_out[gid] = u0;
    v_stag_out[gid] = v0;

    if (want_mynn) {
        ulong k_col_off = k * M_u + ulong(col) * ulong(stride_c);
        uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
        uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
        float um = (nx > 1u) ? (0.5f * ((u_stag_in[k_col_off + ulong(iy * nx + ix_m1)] + ug) + u0)) : u0;
        float vm = (ny > 1u) ? (0.5f * ((v_stag_in[k_col_off + ulong(iy_m1 * nx + ix)] + vg) + v0)) : v0;
        u_mynn_out[gid] = um;
        v_mynn_out[gid] = vm;
    }

    float rd = rho_d[gid];
    theta_m_out[gid] = Thm_cur[gid] / rd;
    float qnv = q_n[gid];
    float qcv = q_c_in[gid];
    float qiv = q_i_in[gid];
    float qci = qcv + qiv;
    if (qci > qnv) {
        float sc = qnv / max(qci, 1.0e-12f);
        qcv *= sc;
        qiv *= sc;
    }
    q_c_out[gid] = qcv;
    q_i_out[gid] = qiv;
    q_v_out[gid] = max(qnv - qcv - qiv, 0.0f);
}

kernel void crm_post_mynn_pre_mp(
    device const float* u_f       [[buffer(0)]],
    device const float* v_f       [[buffer(1)]],
    device const float* u_mynn_in [[buffer(2)]],
    device const float* v_mynn_in [[buffer(3)]],
    device const float* u_stag_in [[buffer(4)]],
    device const float* v_stag_in [[buffer(5)]],
    device const float* w_stag    [[buffer(6)]],
    device const float* qke       [[buffer(7)]],
    device float* u_stag_out      [[buffer(8)]],
    device float* v_stag_out      [[buffer(9)]],
    device float* w_eff_out       [[buffer(10)]],
    constant ulong4& u_p0         [[buffer(11)]], // [nz, n_col, ny, nx]
    constant ulong4& u_p1         [[buffer(12)]], // [flags, 0, 0, 0]
    uint gid                      [[thread_position_in_grid]])
{
    uint nz = uint(u_p0.x);
    uint n_col = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint stride_c = ny * nx;
    ulong M_u = ulong(n_col) * ulong(stride_c);
    ulong tot = ulong(nz) * M_u;
    if (ulong(gid) >= tot || stride_c == 0u) return;

    uint flags = uint(u_p1.x);
    bool do_uv = (flags & 1u) != 0u;
    bool want_weff = (flags & 2u) != 0u;

    if (do_uv) {
        ulong k = ulong(gid) / M_u;
        ulong tid = ulong(gid) - k * M_u;
        uint col = uint(tid / ulong(stride_c));
        uint rem = uint(tid - ulong(col) * ulong(stride_c));
        uint iy = rem / nx;
        uint ix = rem - iy * nx;
        ulong k_col_off = k * M_u + ulong(col) * ulong(stride_c);
        uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
        uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
        float du0 = u_f[gid] - u_mynn_in[gid];
        float dv0 = v_f[gid] - v_mynn_in[gid];
        float du_adj = (nx > 1u) ? (0.5f * ((u_f[k_col_off + ulong(iy * nx + ix_p1)] - u_mynn_in[k_col_off + ulong(iy * nx + ix_p1)]) + du0)) : du0;
        float dv_adj = (ny > 1u) ? (0.5f * ((v_f[k_col_off + ulong(iy_p1 * nx + ix)] - v_mynn_in[k_col_off + ulong(iy_p1 * nx + ix)]) + dv0)) : dv0;
        u_stag_out[gid] = u_stag_in[gid] + du_adj;
        v_stag_out[gid] = v_stag_in[gid] + dv_adj;
    }
    if (want_weff) {
        w_eff_out[gid] = max(0.5f * (w_stag[gid] + w_stag[ulong(gid) + M_u]), 0.0f) + 0.7f * sqrt(0.5f * max(qke[gid], 0.0f));
    }
}
"""


def _get_const_buf(dev: torch.device, tag: str, vals: list[float]) -> torch.Tensor:
    tvals = tuple(float(v) for v in vals)
    key = (dev.type, resolve_device_index(dev), tag, tvals)
    t = _CONST_BUF_CACHE.get(key)
    if t is None:
        t = torch.tensor(vals, dtype=torch.float32, device=dev)
        _cache_put(_CONST_BUF_CACHE, key, t, limit=_MAX_CONST_BUF_CACHE)
    return t


def _scotti_cs_lam2(dz_2d: torch.Tensor, dx: float, dy: float, c_s: float) -> torch.Tensor:
    """Precompute `(c_s * scotti_aspect * delta_f)^2` over `[nz, dz_cols]`."""
    dh = math.sqrt(dx * dy)
    dz_s = torch.clamp(dz_2d, min=1.0)
    a = torch.clamp(torch.maximum(dh / dz_s, dz_s / dh), min=1.0)
    b1 = torch.atan(1.0 / a)
    b2 = 1.5707963267948966 - b1
    p2 = lambda z: z * (0.98 + z * (0.073 + z * (-0.418 + 0.120 * z)))
    p3 = lambda z: z * (0.976 + z * (0.188 + z * (1.169 + z * (0.755 - 0.151 * z))))
    p1 = lambda z: 2.5 * p2(z) - 1.5 * torch.pow(torch.clamp(torch.cos(z), min=0.0), 2.0 / 3.0) * torch.sin(z)
    bracket = (
        4.0 * p1(b1) * torch.pow(a, 1.0 / 3.0)
        + 0.222 * p2(b1) * torch.pow(a, -5.0 / 3.0)
        + 0.077 * p3(b1) * torch.pow(a, -11.0 / 3.0)
        - 3.0 * b1
        + 4.0 * p1(b2)
        + 0.222 * p2(b2)
        + 0.077 * p3(b2)
        - 3.0 * b2
    )
    asp = 1.736 * torch.pow(a, 1.0 / 3.0) * torch.pow(torch.clamp(bracket, min=0.1), -0.75)
    lam = asp * torch.pow(dx * dy * dz_s, 1.0 / 3.0)
    return ((c_s * lam) ** 2).contiguous()


def run_crm_fct_advect_metal(
    lib: Any,
    q_batch: torch.Tensor,
    rho_old: torch.Tensor,
    rho_new: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    fz: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dt: float,
    *,
    q_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute batched 3D Zalesak FCT across `[B, nz, n_col, ny, nx]` on Metal GPU."""
    B, nz, n_col, ny, nx = q_batch.shape
    if ny > 1 and nx > 1 and crm_rk3_tracer_transport_on():
        raise NotImplementedError("enable_crm_rk3_tracer_transport is not available in the batched 3-D transport kernel")
    M = n_col * ny * nx
    vol_pts = nz * M
    total_q = B * vol_pts
    dev = q_batch.device
    dz_2d = dz_c.view(nz, -1).contiguous()
    dz_cols = dz_2d.shape[1]

    if ny == 1 and 1 < nx <= 32 and 1 <= nz <= 64 and (32 % nx == 0) and B in (1, 2, 3, 4):
        q_out = torch.empty_like(q_batch)
        q0_in = q_batch[0].contiguous()
        q1_in = q_batch[1].contiguous() if B >= 2 else q0_in
        q2_in = q_batch[2].contiguous() if B >= 3 else q0_in
        q3_in = q_batch[3].contiguous() if B >= 4 else q0_in
        q0_out = q_out[0]
        q1_out = q_out[1] if B >= 2 else q0_out
        q2_out = q_out[2] if B >= 3 else q0_out
        q3_out = q_out[3] if B >= 4 else q0_out
        from aoba.autotune import get_tuned_flag

        use_smem = (nz <= 64) and bool(get_tuned_flag("use_crm_fct_smem", dev.type == "cuda", dev))
        tg_sz = 32 if use_smem else 64
        c_tg = tg_sz // nx
        n_tg = (n_col + c_tg - 1) // c_tg
        k_fn = lib.crm_2d_fct_simd_quad_smem if use_smem else lib.crm_2d_fct_simd_quad
        k_fn(
            q0_in, q1_in, q2_in, q3_in,
            rho_old.contiguous(), rho_new.contiguous(),
            fx.contiguous(), fz.contiguous(), dz_2d,
            q0_out, q1_out, q2_out, q3_out,
            [nz, n_col, nx, (int(dz_cols) << 16) | int(B)],
            [float(dt), float(dx), 0.0, 0.0],
            threads=(B * n_tg * tg_sz,), group_size=(tg_sz,),
        )
        return q_out

    key = (dev.type, resolve_device_index(dev), B, nz, n_col, ny, nx)
    ws = _FCT_WS_CACHE.get(key)
    if ws is None:
        ws = {
            "ax": torch.empty((B, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "ay": torch.empty((B, nz, n_col, ny, nx) if ny > 1 else (1,), device=dev, dtype=torch.float32),
            "az": torch.empty((B, nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32),
            "q_td": torch.empty((B, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "r_plus": torch.empty((B, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "r_minus": torch.empty((B, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
        }
        _cache_put(_FCT_WS_CACHE, key, ws)

    q_c = q_batch.contiguous()
    ro_c = rho_old.contiguous()
    rn_c = rho_new.contiguous()
    fx_c = fx.contiguous()
    fy_c = fy.contiguous()
    fz_c = fz.contiguous()
    if q_out is None:
        q_out = torch.empty_like(q_c)
    u_p0 = [B, nz, n_col, ny]
    u_p1 = [nx, dz_cols, 0, 0]
    f_p = [float(dt), float(dx), float(dy), 0.0]

    lib.crm_fct_flux_td(
        q_c, ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d,
        ws["ax"], ws["ay"], ws["az"], ws["q_td"],
        u_p0, u_p1, f_p, threads=B * M,
    )
    lib.crm_fct_bounds_ratios(
        q_c, ws["q_td"], rn_c, ws["ax"], ws["ay"], ws["az"], dz_2d,
        ws["r_plus"], ws["r_minus"],
        u_p0, u_p1, f_p, threads=total_q,
    )
    lib.crm_fct_limit_apply(
        ws["q_td"], rn_c, ws["ax"], ws["ay"], ws["az"], ws["r_plus"], ws["r_minus"], dz_2d,
        q_out, u_p0, u_p1, f_p, threads=total_q,
    )
    return q_out


def run_crm_fct_pair_metal(
    lib: Any,
    q0: torch.Tensor,
    q1: torch.Tensor,
    rho_old: torch.Tensor,
    rho_new: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    fz: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dt: float,
    *,
    clone_out: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-stack L2-coherent 2-tracer Zalesak FCT on GPU for `(q_n, q_p)`."""
    nz, n_col, ny, nx = q0.shape
    if ny == 1 and 1 < nx <= 32 and 1 <= nz <= 64 and (32 % nx == 0):
        dz_2d = dz_c.view(nz, -1).contiguous()
        dz_cols = dz_2d.shape[1]
        q0_c = q0.contiguous()
        q1_c = q1.contiguous()
        q0_out = torch.empty_like(q0)
        q1_out = torch.empty_like(q1)
        from aoba.autotune import get_tuned_flag

        use_smem = (nz <= 64) and bool(get_tuned_flag("use_crm_fct_smem", q0.device.type == "cuda", q0.device))
        tg_sz = 32 if use_smem else 64
        c_tg = tg_sz // nx
        n_tg = (n_col + c_tg - 1) // c_tg
        k_fn = lib.crm_2d_fct_simd_quad_smem if use_smem else lib.crm_2d_fct_simd_quad
        k_fn(
            q0_c, q1_c, q0_c, q1_c,
            rho_old.contiguous(), rho_new.contiguous(),
            fx.contiguous(), fz.contiguous(), dz_2d,
            q0_out, q1_out, q0_out, q1_out,
            [nz, n_col, nx, (int(dz_cols) << 16) | 2],
            [float(dt), float(dx), 0.0, 0.0],
            threads=(2 * n_tg * tg_sz,), group_size=(tg_sz,),
        )
        return q0_out, q1_out
    if ny > 1 and nx > 1 and (ny * nx) <= 1600 and 1 <= nz <= 64:
        return run_crm_fct_multi_metal(lib, (q0, q1), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=clone_out)
    if (ny * nx) > 1600:
        o0 = run_crm_fct_advect_metal(lib, q0.unsqueeze(0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt)[0]
        o1 = run_crm_fct_advect_metal(lib, q1.unsqueeze(0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt)[0]
        return o0, o1
    q_np = run_crm_fct_advect_metal(
        lib, torch.stack([q0, q1], dim=0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt
    )
    return q_np[0], q_np[1]


_FCT_QUAD_WS_CACHE: dict[tuple, tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]] = {}


def run_crm_fct_quad_metal(
    lib: Any,
    q0: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    q3: torch.Tensor,
    rho_old: torch.Tensor,
    rho_new: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    fz: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dt: float,
    *,
    clone_out: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-stack L2-coherent 4-tracer Zalesak FCT on GPU for `(q_n, q_p, n_c, n_i)`."""
    nz, n_col, ny, nx = q0.shape
    if ny == 1 and 1 < nx <= 32 and 1 <= nz <= 64 and (32 % nx == 0):
        dz_2d = dz_c.view(nz, -1).contiguous()
        dz_cols = dz_2d.shape[1]
        if clone_out:
            q0_out = torch.empty_like(q0)
            q1_out = torch.empty_like(q1)
            q2_out = torch.empty_like(q2)
            q3_out = torch.empty_like(q3)
        else:
            dev = q0.device
            ws_k = (dev.type, resolve_device_index(dev), nz, n_col, ny, nx)
            banks = _FCT_QUAD_WS_CACHE.get(ws_k)
            if banks is None:
                b0 = tuple(torch.empty_like(q0) for _ in range(4))
                b1 = tuple(torch.empty_like(q0) for _ in range(4))
                banks = (b0, b1)
                _cache_put(_FCT_QUAD_WS_CACHE, ws_k, banks)
            b0, b1 = banks
            q0_out, q1_out, q2_out, q3_out = b1 if q0.data_ptr() == b0[0].data_ptr() else b0
        from aoba.autotune import get_tuned_flag

        use_smem = (nz <= 64) and bool(get_tuned_flag("use_crm_fct_smem", q0.device.type == "cuda", q0.device))
        tg_sz = 32 if use_smem else 64
        c_tg = tg_sz // nx
        n_tg = (n_col + c_tg - 1) // c_tg
        k_fn = lib.crm_2d_fct_simd_quad_smem if use_smem else lib.crm_2d_fct_simd_quad
        k_fn(
            q0.contiguous(), q1.contiguous(), q2.contiguous(), q3.contiguous(),
            rho_old.contiguous(), rho_new.contiguous(),
            fx.contiguous(), fz.contiguous(), dz_2d,
            q0_out, q1_out, q2_out, q3_out,
            [nz, n_col, nx, (int(dz_cols) << 16) | 4],
            [float(dt), float(dx), 0.0, 0.0],
            threads=(4 * n_tg * tg_sz,), group_size=(tg_sz,),
        )
        return q0_out, q1_out, q2_out, q3_out
    if ny > 1 and nx > 1 and (ny * nx) <= 1600 and 1 <= nz <= 64:
        return run_crm_fct_multi_metal(
            lib, (q0, q1, q2, q3), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=clone_out
        )
    if (ny * nx) > 1600:
        outs = [
            run_crm_fct_advect_metal(lib, qt.unsqueeze(0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt)[0]
            for qt in (q0, q1, q2, q3)
        ]
        return outs[0], outs[1], outs[2], outs[3]
    q_all = run_crm_fct_advect_metal(
        lib, torch.stack([q0, q1, q2, q3], dim=0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt
    )
    return q_all[0], q_all[1], q_all[2], q_all[3]


_FCT_MULTI_WS_CACHE: dict[tuple, tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]] = {}


_CRM_RK3_TRACER_TRANSPORT = False


def set_crm_rk3_tracer_transport(enabled: bool) -> None:
    """Select the 3-D CRM tracer transport (`enable_crm_rk3_tracer_transport`, AOBA Formulation Eq. 8.7j).

    False: high-order fluxes of the field at the start of the step and the monotone Zalesak (1979) limit. One forward
    step with centred fluxes is anti-diffusive (about U^2 dt / 2). True: high-order fluxes of a Wicker & Skamarock (2002)
    RK3 predictor, limited only to stay non-negative.
    """
    global _CRM_RK3_TRACER_TRANSPORT
    _CRM_RK3_TRACER_TRANSPORT = bool(enabled)


def crm_rk3_tracer_transport_on() -> bool:
    """Return whether the 3-D CRM tracers use the RK3 predictor."""
    return _CRM_RK3_TRACER_TRANSPORT


def run_crm_fct_multi_metal(
    lib: Any,
    qs: tuple[torch.Tensor, ...],
    rho_old: torch.Tensor,
    rho_new: torch.Tensor,
    fx: torch.Tensor,
    fy: torch.Tensor,
    fz: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dt: float,
    *,
    clone_out: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Single-launch L2-coherent 1..11-tracer Zalesak FCT on GPU (`crm_2d_fct_simd_11{_48}`)."""
    n_tr = len(qs)
    if n_tr == 0:
        return ()
    if n_tr > 11:
        raise ValueError(f"run_crm_fct_multi_metal supports up to 11 tracers, got {n_tr}")
    q0 = qs[0]
    nz, n_col, ny, nx = q0.shape
    rk3 = ny > 1 and nx > 1 and crm_rk3_tracer_transport_on()
    if rk3 and not ((ny * nx) <= 1600 and nz <= 64):
        raise NotImplementedError("enable_crm_rk3_tracer_transport needs a CRM of at most 1600 columns and 64 levels")
    if ny == 1 and 1 < nx <= 32 and 1 <= nz <= 64 and (32 % nx == 0):
        dz_2d = dz_c.view(nz, -1).contiguous()
        dz_cols = dz_2d.shape[1]
        if clone_out:
            outs = tuple(torch.empty_like(q0) for _ in range(n_tr))
        else:
            dev = q0.device
            ws_k = (dev.type, resolve_device_index(dev), n_tr, nz, n_col, ny, nx)
            banks = _FCT_MULTI_WS_CACHE.get(ws_k)
            if banks is None:
                b0 = tuple(torch.empty_like(q0) for _ in range(n_tr))
                b1 = tuple(torch.empty_like(q0) for _ in range(n_tr))
                banks = (b0, b1)
                _cache_put(_FCT_MULTI_WS_CACHE, ws_k, banks)
            b0, b1 = banks
            b0_ptrs = {t.data_ptr() for t in b0}
            b1_ptrs = {t.data_ptr() for t in b1}
            in_b0 = any(q.data_ptr() in b0_ptrs for q in qs)
            in_b1 = any(q.data_ptr() in b1_ptrs for q in qs)
            if in_b0 and in_b1:
                outs = tuple(torch.empty_like(q0) for _ in range(n_tr))
            else:
                outs = b1 if in_b0 else b0
        qs_c = tuple(q.contiguous() for q in qs)
        in_11 = qs_c + (qs_c[0],) * (11 - n_tr)
        out_11 = outs + (outs[0],) * (11 - n_tr)
        c_tg = 32 // nx
        n_tg = (n_col + c_tg - 1) // c_tg
        from aoba.autotune import get_tuned_block_size, get_tuned_flag

        dev_o = q0.device
        use_shared_11 = (
            dev_o.type == "cuda"
            and nz <= 48
            and n_tr >= 4
            and bool(get_tuned_flag("use_crm_fct_11_48_shared", True, dev_o))
        )
        use_smem = bool(get_tuned_flag("use_crm_fct_11_smem", False, dev_o))
        if use_shared_11:
            k_fn = lib.crm_2d_fct_simd_11_48_shared
            gs = 352
            n_thr = n_tg * 352
        else:
            if nz <= 48:
                k_fn = lib.crm_2d_fct_simd_11_48_smem if use_smem else lib.crm_2d_fct_simd_11_48
            else:
                k_fn = lib.crm_2d_fct_simd_11_smem if use_smem else lib.crm_2d_fct_simd_11
            if use_smem:
                n_thr = n_tr * n_tg * 32
                gs = 32
            else:
                def_gs = 32 if dev_o.type == "mps" else 128
                raw_gs = int(get_tuned_block_size("crm_2d_fct_11", def_gs, dev_o))
                gs = max(32, min(256, (raw_gs // 32) * 32))
                if gs not in (32, 64, 128, 256):
                    gs = def_gs
                n_thr = ((n_tr * n_tg * 32 + gs - 1) // gs) * gs
        k_fn(
            *in_11,
            rho_old.contiguous(),
            rho_new.contiguous(),
            fx.contiguous(),
            fz.contiguous(),
            dz_2d,
            *out_11,
            [nz, n_col, nx, (int(dz_cols) << 16) | n_tr],
            [float(dt), float(dx), 0.0, 0.0],
            threads=(n_thr,),
            group_size=(gs,),
        )
        return outs
    if ny > 1 and nx > 1 and (ny * nx) <= 1600 and 1 <= nz <= 64:
        dev = q0.device
        from aoba.kernels import _cuda_sm_count

        force_sm_fct = os.environ.get("AOBA_FORCE_CRM_3D_FCT_SM") == "1"
        use_sm_fct = rk3 or force_sm_fct or (dev.type == "cuda" and (n_col * n_tr) < 4 * _cuda_sm_count(dev))
        if use_sm_fct:
            dz_2d = dz_c.view(nz, -1).contiguous()
            dz_cols = dz_2d.shape[1]
            stride_c = ny * nx
            m_sub = n_col * stride_c
            ro_c = rho_old.contiguous()
            rn_c = rho_new.contiguous()
            fx_c = fx.contiguous()
            fy_c = fy.contiguous()
            fz_c = fz.contiguous()
            b_ws = min(4, n_tr)
            ws_quad_k = ("fct_quad_sm_u16" if nz <= 64 else "fct_quad_sm_u16_big", dev.type, resolve_device_index(dev), b_ws, nz, n_col, ny, nx)
            ws_q = _FCT_WS_CACHE.get(ws_quad_k)
            if ws_q is None:
                ws_q = {
                    "ax": torch.empty((b_ws, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
                    "ay": torch.empty((b_ws, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
                    "az": torch.empty((b_ws, nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32),
                    "q_td": torch.empty((b_ws, nz, n_col, ny, nx), device=dev, dtype=torch.float32),
                    "r_pm": torch.empty((b_ws, nz, n_col, ny, nx), device=dev, dtype=torch.int32),
                    "c_star": torch.empty((nz, n_col, ny, nx, 4) if nz <= 64 else (nz, n_col, ny, nx), device=dev, dtype=torch.float32),
                }
                _cache_put(_FCT_WS_CACHE, ws_quad_k, ws_q)
            if clone_out:
                outs = tuple(torch.empty_like(q0) for _ in range(n_tr))
            else:
                ws_k = (dev.type, resolve_device_index(dev), n_tr, nz, n_col, ny, nx)
                banks = _FCT_MULTI_WS_CACHE.get(ws_k)
                if banks is None:
                    b0 = tuple(torch.empty_like(q0) for _ in range(n_tr))
                    b1 = tuple(torch.empty_like(q0) for _ in range(n_tr))
                    c_star_ws = ws_q["c_star"]
                    banks = (b0, b1, c_star_ws)  # type: ignore[assignment]
                    _cache_put(_FCT_MULTI_WS_CACHE, ws_k, banks)
                b0, b1, _ = banks  # type: ignore[misc]
                b0_ptrs = {t.data_ptr() for t in b0}
                outs = b1 if any(q.data_ptr() in b0_ptrs for q in qs) else b0
            qs_c = tuple(q.contiguous() for q in qs)
            fct_sm_fn = getattr(lib, "crm_3d_fct_11_sm", None) if dev.type == "cuda" and not rk3 else None
            if fct_sm_fn is not None:
                from aoba.autotune import launch_1d_tuned

                t_p, gs_p = launch_1d_tuned(m_sub, "crm_3d_fct_cstar_prep", 256, dev)
                t_c, gs_c = launch_1d_tuned(b_ws * m_sub, "crm_3d_fct_quad_flux_td_col", 128, dev)
                t_r, gs_r = launch_1d_tuned(nz * m_sub, "crm_3d_fct_quad_bounds_ratios", 256, dev)
                t_l, gs_l = launch_1d_tuned(nz * m_sub, "crm_3d_fct_quad_limit_apply", 256, dev)
                in_11 = qs_c + (qs_c[0],) * (11 - n_tr)
                out_11 = outs + (outs[0],) * (11 - n_tr)
                fct_sm_fn(
                    *in_11,
                    ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d, ws_q["c_star"],
                    ws_q["ax"], ws_q["ay"], ws_q["az"], ws_q["q_td"], ws_q["r_pm"],
                    *out_11,
                    [n_col, dz_cols, int(nz), int(stride_c)],
                    [int(n_tr), int(ny), int(nx), 0],
                    [float(dt), float(dx), float(dy), 0.0],
                    int(t_p[0] if isinstance(t_p, (tuple, list)) else t_p), int(gs_p),
                    int(gs_c), int(gs_r), int(gs_l),
                )
                return outs
            if rk3 and "d0" not in ws_q:
                ws_q["d0"], ws_q["d1"] = torch.empty_like(ws_q["q_td"]), torch.empty_like(ws_q["q_td"])
            fct_sm_rk3_fn = (
                getattr(lib, "crm_3d_fct_11_sm_rk3", None)
                if (dev.type == "cuda" and rk3 and nz <= 64 and os.environ.get("AOBA_DISABLE_FCT_SM_RK3") != "1")
                else None
            )
            if fct_sm_rk3_fn is not None:
                from aoba.autotune import launch_1d_tuned

                t_p, gs_p = launch_1d_tuned(m_sub, "crm_3d_fct_td_prep4", 256, dev)
                _, gs_r = launch_1d_tuned(nz * m_sub, "crm_3d_fct_quad_bounds_ratios", 256, dev)
                _, gs_l = launch_1d_tuned(nz * m_sub, "crm_3d_fct_quad_limit_apply", 256, dev)
                _, gs_rk = launch_1d_tuned(b_ws * nz * m_sub, "crm_3d_fct_rk3_delta", 256, dev)
                in_11 = qs_c + (qs_c[0],) * (11 - n_tr)
                out_11 = outs + (outs[0],) * (11 - n_tr)
                fct_sm_rk3_fn(
                    *in_11,
                    ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d, ws_q["c_star"],
                    ws_q["ax"], ws_q["ay"], ws_q["az"], ws_q["q_td"], ws_q["r_pm"],
                    ws_q["d0"], ws_q["d1"],
                    *out_11,
                    [n_col, dz_cols, int(nz), int(stride_c)],
                    [int(n_tr), int(ny), int(nx), 0],
                    [float(dt), float(dx), float(dy), 1.0],
                    int(t_p[0] if isinstance(t_p, (tuple, list)) else t_p), int(gs_p),
                    int(gs_r), int(gs_l), int(gs_rk),
                )
                return outs
            if nz <= 64:
                lib.crm_3d_fct_td_prep4(
                    rn_c, fz_c, dz_2d, ws_q["c_star"],
                    [n_col, dz_cols, int(nz), int(stride_c)], [float(dt), 0.0, 0.0, 0.0],
                    threads=m_sub,
                )
            else:
                lib.crm_3d_fct_cstar_prep(
                    rn_c, fz_c, dz_2d, ws_q["c_star"],
                    [n_col, dz_cols, int(nz), int(stride_c)], [float(dt), 0.0, 0.0, 0.0],
                    threads=m_sub,
                )
            f_p_sm = [float(dt), float(dx), float(dy), 1.0 if rk3 else 0.0]
            for s in range(0, n_tr, 4):
                b_c = min(4, n_tr - s)
                q_in_4 = tuple(qs_c[s + j] if j < b_c else qs_c[s] for j in range(4))
                q_out_4 = tuple(outs[s + j] if j < b_c else outs[s] for j in range(4))
                u_p0 = [b_c, nz, n_col, ny]
                u_p1 = [nx, dz_cols, 0, 0]
                if nz <= 64:
                    n_cb_tiles = (b_c * m_sub + 31) // 32
                    lib.crm_3d_fct_quad_flux_td_tz8(
                        *q_in_4, ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d, ws_q["c_star"],
                        ws_q["ax"], ws_q["ay"], ws_q["az"], ws_q["q_td"], u_p0, u_p1, f_p_sm,
                        threads=(n_cb_tiles * 256,), group_size=(256,),
                    )
                else:
                    lib.crm_3d_fct_quad_flux_td_col(
                        *q_in_4, ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d, ws_q["c_star"],
                        ws_q["ax"], ws_q["ay"], ws_q["az"], ws_q["q_td"], u_p0, u_p1, f_p_sm,
                        threads=b_c * m_sub,
                    )
                if rk3:
                    for i_s, frac in enumerate((1.0 / 3.0, 0.5)):
                        lib.crm_3d_fct_rk3_delta(
                            *q_in_4, ws_q["d0"], ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d, ws_q["d1" if i_s else "d0"],
                            u_p0, [nx, dz_cols, i_s, 0], [frac * float(dt), float(dx), float(dy), frac],
                            threads=b_c * nz * m_sub,
                        )
                    lib.crm_3d_fct_rk3_flux_add(
                        ws_q["d1"], fx_c, fy_c, fz_c, ws_q["ax"], ws_q["ay"], ws_q["az"], u_p0, [nx, 0, 0, 0],
                        threads=b_c * nz * m_sub,
                    )
                lib.crm_3d_fct_quad_bounds_ratios(
                    *q_in_4, ws_q["q_td"], rn_c, ws_q["ax"], ws_q["ay"], ws_q["az"], dz_2d, ws_q["r_pm"],
                    u_p0, u_p1, f_p_sm, threads=nz * m_sub,
                )
                lib.crm_3d_fct_quad_limit_apply(
                    ws_q["q_td"], rn_c, ws_q["ax"], ws_q["ay"], ws_q["az"], ws_q["r_pm"], dz_2d, *q_out_4,
                    u_p0, u_p1, f_p_sm, threads=nz * m_sub,
                )
            return outs
        dz_2d = dz_c.view(nz, -1).contiguous()
        dz_cols = dz_2d.shape[1]
        stride_c = ny * nx
        grp = stride_c if stride_c <= 256 else (192 if stride_c == 576 else (256 if stride_c <= 1024 else 416))
        ro_c = rho_old.contiguous()
        rn_c = rho_new.contiguous()
        fx_c = fx.contiguous()
        fy_c = fy.contiguous()
        fz_c = fz.contiguous()
        if clone_out:
            outs = tuple(torch.empty_like(q0) for _ in range(n_tr))
            c_star_ws = torch.empty_like(rn_c)
        else:
            dev = q0.device
            ws_k = (dev.type, resolve_device_index(dev), n_tr, nz, n_col, ny, nx)
            banks = _FCT_MULTI_WS_CACHE.get(ws_k)
            if banks is None:
                b0 = tuple(torch.empty_like(q0) for _ in range(n_tr))
                b1 = tuple(torch.empty_like(q0) for _ in range(n_tr))
                c_star_ws = torch.empty_like(rn_c)
                banks = (b0, b1, c_star_ws)  # type: ignore[assignment]
                _cache_put(_FCT_MULTI_WS_CACHE, ws_k, banks)
            b0, b1, c_star_ws = banks  # type: ignore[misc]
            b0_ptrs = {t.data_ptr() for t in b0}
            use_b1 = any(q.data_ptr() in b0_ptrs for q in qs)
            outs = b1 if use_b1 else b0
        qs_c = tuple(q.contiguous() for q in qs)
        in_11 = qs_c + (qs_c[0],) * (11 - n_tr)
        out_11 = outs + (outs[0],) * (11 - n_tr)
        import struct
        from aoba.autotune import launch_1d_tuned

        m_sub = n_col * stride_c
        t_p, gs_p = launch_1d_tuned(m_sub, "crm_3d_fct_cstar_prep", 256, rn_c.device)
        lib.crm_3d_fct_cstar_prep(
            rn_c, fz_c, dz_2d, c_star_ws,
            [n_col, dz_cols, int(nz), int(stride_c)],
            [float(dt), 0.0, 0.0, 0.0],
            threads=t_p, group_size=gs_p,
        )
        dt_b, dx_b, dy_b = struct.unpack("<III", struct.pack("<fff", float(dt), float(dx), float(dy)))
        lib.crm_3d_fct_11_tg(
            *in_11,
            ro_c, rn_c, fx_c, fy_c, fz_c, dz_2d, c_star_ws,
            *out_11,
            [
                (int(n_col) << 32) | int(dz_cols),
                (int(nz) << 40) | (int(n_tr) << 32) | (int(ny) << 16) | int(nx),
                (int(dt_b) << 32) | int(dx_b),
                int(dy_b),
            ],
            threads=(n_col * n_tr * grp,),
            group_size=(grp,),
        )
        return outs
    if (ny * nx) > 1600 or nz > 64:
        ro_c = rho_old.contiguous()
        rn_c = rho_new.contiguous()
        fx_c = fx.contiguous()
        fy_c = fy.contiguous()
        fz_c = fz.contiguous()
        vol_pts = nz * n_col * ny * nx
        max_elems = 160_000_000 if (q0.device.type == "cuda" and n_col == 1) else 45_000_000
        b_chunk = n_tr if (n_tr * vol_pts <= max_elems) else (4 if (4 * vol_pts <= max_elems) else 1)
        if clone_out:
            if b_chunk == n_tr:
                q_all = run_crm_fct_advect_metal(
                    lib, torch.stack(list(qs), dim=0), ro_c, rn_c, fx_c, fy_c, fz_c, dx, dy, dz_c, dt
                )
                return tuple(q_all[i] for i in range(n_tr))
            if b_chunk > 1:
                chunks = [
                    run_crm_fct_advect_metal(
                        lib, torch.stack(list(qs[s : s + b_chunk]), dim=0), ro_c, rn_c, fx_c, fy_c, fz_c, dx, dy, dz_c, dt
                    )
                    for s in range(0, n_tr, b_chunk)
                ]
                return tuple(c[j] for c in chunks for j in range(c.shape[0]))
            outs = tuple(
                run_crm_fct_advect_metal(lib, q.unsqueeze(0), ro_c, rn_c, fx_c, fy_c, fz_c, dx, dy, dz_c, dt)[0]
                for q in qs
            )
            return outs
        dev = q0.device
        ws_k = (dev.type, resolve_device_index(dev), n_tr, nz, n_col, ny, nx, "bank")
        banks = _FCT_MULTI_WS_CACHE.get(ws_k)
        if banks is None:
            bank0 = torch.empty((n_tr, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
            bank1 = torch.empty((n_tr, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
            b0 = tuple(bank0[i] for i in range(n_tr))
            b1 = tuple(bank1[i] for i in range(n_tr))
            banks = (bank0, bank1, b0, b1)  # type: ignore[assignment]
            _cache_put(_FCT_MULTI_WS_CACHE, ws_k, banks)
        bank0, bank1, b0, b1 = banks  # type: ignore[misc]
        b0_ptrs = {t.data_ptr() for t in b0}
        b1_ptrs = {t.data_ptr() for t in b1}
        in_b0_any = any(q.data_ptr() in b0_ptrs for q in qs)
        in_b1_any = any(q.data_ptr() in b1_ptrs for q in qs)
        if in_b0_any and in_b1_any:
            bank_out = torch.empty((n_tr, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
            outs = tuple(bank_out[i] for i in range(n_tr))
        else:
            use_b1 = in_b0_any
            bank_out = bank1 if use_b1 else bank0
            outs = b1 if use_b1 else b0
        if b_chunk == n_tr:
            in_is_b0 = all(qs[i].data_ptr() == b0[i].data_ptr() and qs[i].is_contiguous() for i in range(n_tr))
            in_is_b1 = (not in_is_b0) and all(
                qs[i].data_ptr() == b1[i].data_ptr() and qs[i].is_contiguous() for i in range(n_tr)
            )
            if in_is_b0:
                q_in = bank0
                bank_out = bank1
                outs = b1
            elif in_is_b1:
                q_in = bank1
                bank_out = bank0
                outs = b0
            else:
                q_in_src = bank1 if (bank_out is bank0) else bank0
                if not any(q.data_ptr() == q_in_src[i].data_ptr() for q in qs for i in range(n_tr)):
                    torch.stack(list(qs), dim=0, out=q_in_src)
                    q_in = q_in_src
                else:
                    q_in = torch.stack(list(qs), dim=0)
            run_crm_fct_advect_metal(
                lib, q_in, ro_c, rn_c, fx_c, fy_c, fz_c, dx, dy, dz_c, dt,
                q_out=bank_out,
            )
            return outs
        if b_chunk > 1:
            for s in range(0, n_tr, b_chunk):
                k = min(b_chunk, n_tr - s)
                run_crm_fct_advect_metal(
                    lib, torch.stack(list(qs[s : s + k]), dim=0), ro_c, rn_c, fx_c, fy_c, fz_c, dx, dy, dz_c, dt,
                    q_out=bank_out[s : s + k],
                )
            return outs
        for i, q in enumerate(qs):
            run_crm_fct_advect_metal(
                lib, q.unsqueeze(0), ro_c, rn_c, fx_c, fy_c, fz_c, dx, dy, dz_c, dt,
                q_out=bank_out[i : i + 1],
            )
        return outs
    q_all = run_crm_fct_advect_metal(
        lib, torch.stack(list(qs), dim=0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt
    )
    return tuple(q_all[i] for i in range(n_tr))


def run_crm_sgs_metal(
    lib: Any,
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    theta_m: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    gravity: float | None = None,
    c_s: float = 0.18,
    nu_max: float = 0.0,
    q_n: torch.Tensor | None = None,
    thm_is_coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute 3D Smagorinsky-Lilly SGS tendencies in 2 fused Metal kernels."""
    nz, n_col, ny, nx = rho_d.shape
    M = n_col * ny * nx
    total_pts = nz * M
    dev = rho_d.device
    dz_2d = dz_c.view(nz, -1).contiguous()
    dzw_2d = dz_w_int.view(nz - 1, -1).contiguous()
    dz_cols = dz_2d.shape[1]

    key = (dev.type, resolve_device_index(dev), nz, n_col, ny, nx, dz_cols)
    ws = _SGS_WS_CACHE.get(key)
    if ws is None:
        ws = {
            "nu": torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "d": torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "du": torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "dv": torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "dw": torch.empty((nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32),
            "dThm": torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32),
            "cs_lam2": None,
            "cs_meta": None,
            "dz_ptr": -1,
            "dz_ver": -1,
        }
        _cache_put(_SGS_WS_CACHE, key, ws)

    dz_ptr = int(dz_c.data_ptr())
    dz_ver = int(getattr(dz_c, "_version", 0))
    cs_meta = (float(dx), float(dy), float(c_s), int(dz_cols))
    if dz_cols > 1 or ws["cs_lam2"] is None or ws["cs_meta"] != cs_meta or ws.get("dz_ptr") != dz_ptr or ws["dz_ver"] != dz_ver:
        ws["cs_lam2"] = _scotti_cs_lam2(dz_2d, dx, dy, c_s)
        ws["cs_meta"] = cs_meta
        ws["dz_ptr"] = dz_ptr if dz_cols == 1 else -1
        ws["dz_ver"] = dz_ver if dz_cols == 1 else -1

    grav_eff = float(C.GRAVITY if gravity is None else gravity)
    u_p0 = [nz, n_col, ny, nx]
    f_p = [float(dx), float(dy), grav_eff, float(nu_max)]

    r_c = rho_d.contiguous()
    u_c = u.contiguous()
    v_c = v.contiguous()
    w_c = w.contiguous()
    th_in = theta_m.contiguous()

    if ny == 1 and 1 < nx <= 32 and (32 % nx == 0):
        th_c = (th_in / r_c).contiguous() if thm_is_coupled else th_in
        th_v = (th_c / torch.clamp(1.0 + q_n, min=1.0)).contiguous() if q_n is not None else th_c
        c_tg = 64 // nx
        n_tg = (n_col + c_tg - 1) // c_tg
        lib.crm_2d_sgs_simd(
            r_c, u_c, v_c, w_c, th_c, dz_2d, dzw_2d, ws["cs_lam2"],
            ws["du"], ws["dv"], ws["dw"], ws["dThm"],
            [nz, n_col, nx, int(dz_cols)], f_p, th_v,
            threads=(n_tg * 64,), group_size=(64,),
        )
        return ws["du"], ws["dv"], ws["dw"], ws["dThm"]

    qn_c = q_n.contiguous() if q_n is not None else th_in
    dz_cols_enc = (
        int(dz_cols)
        | (0x10000000 if q_n is not None else 0)
        | (0x20000000 if thm_is_coupled else 0)
    )
    u_p0_hw = [int(nz) | (0x10000 if thm_is_coupled else 0), n_col, ny, nx]
    lib.crm_sgs_eddy_uv(
        u_c, v_c, w_c, th_in, dz_2d, dzw_2d, ws["cs_lam2"],
        ws["nu"], ws["d"],
        u_p0, dz_cols_enc, f_p, r_c, qn_c, threads=total_pts,
    )
    lib.crm_sgs_heat_w(
        r_c, u_c, v_c, w_c, th_in, ws["nu"], ws["d"],
        ws["du"], ws["dv"], ws["dw"], ws["dThm"],
        u_p0_hw, f_p, threads=total_pts,
    )
    return ws["du"], ws["dv"], ws["dw"], ws["dThm"]


def run_crm_microphysics_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m_c: torch.Tensor,
    q_n: torch.Tensor,
    q_p: torch.Tensor,
    q_v_prev: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    mp_consts: list[float],
) -> tuple[torch.Tensor, ...]:
    """Execute column-local mixed-phase microphysics + sedimentation in 1 Metal kernel."""
    orig_shape = rho_d.shape
    nz = orig_shape[0]
    if rho_d.ndim == 4:
        _, n_col, ny, nx = orig_shape
        stride_c = ny * nx
    else:
        n_col = orig_shape[1]
        stride_c = 1
    M = n_col * stride_c
    dev = rho_d.device

    dz_2d = dz_c.view(nz, -1).contiguous()
    dz_cols = dz_2d.shape[1]

    r_c = rho_d.contiguous()
    th_c = theta_m_c.contiguous()
    qn_c = q_n.contiguous()
    qp_c = q_p.contiguous()
    qv_c = q_v_prev.contiguous()

    thm_out = torch.empty_like(r_c)
    qn_out = torch.empty_like(r_c)
    qp_out = torch.empty_like(r_c)
    temp_out = torch.empty_like(r_c)
    qv_out = torch.empty_like(r_c)
    qc_out = torch.empty_like(r_c)
    qi_out = torch.empty_like(r_c)
    sfc_shape = orig_shape[1:]
    rain_out = torch.empty(sfc_shape, device=dev, dtype=torch.float32)
    snow_out = torch.empty(sfc_shape, device=dev, dtype=torch.float32)

    mp_buf = _get_const_buf(dev, "mp", mp_consts)

    lib.crm_microphysics_col(
        r_c, th_c, qn_c, qp_c, qv_c, dz_2d,
        thm_out, qn_out, qp_out, temp_out, qv_out, qc_out, qi_out, rain_out, snow_out,
        [nz, n_col, stride_c, dz_cols], float(dt), mp_buf, threads=M,
    )
    return thm_out, qn_out, qp_out, temp_out, qv_out, qc_out, qi_out, rain_out, snow_out


def run_crm_microphysics_2m_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m_c: torch.Tensor,
    q_n: torch.Tensor,
    q_p: torch.Tensor,
    q_v_prev: torch.Tensor,
    n_c_in: torch.Tensor,
    n_i_in: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    w_eff: torch.Tensor | None,
    is_ocean: torch.Tensor | None,
    u_sfc: torch.Tensor | None,
    q_dust: torch.Tensor | None,
    mp_consts: list[float],
    ccn_aero: torch.Tensor | None = None,
    inp_bc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute fused 2-moment mixed-phase microphysics + sedimentation in 1 Metal kernel."""
    orig_shape = rho_d.shape
    nz = orig_shape[0]
    M = rho_d.numel() // nz
    dev = rho_d.device

    dz_2d = dz_c.view(nz, -1).contiguous()
    dz_cols = dz_2d.shape[1]
    dummy = rho_d.view(-1)

    flags = 0
    if w_eff is not None:
        flags |= 1
        weff_buf = w_eff.reshape(nz, M).contiguous()
    else:
        weff_buf = dummy
    ccn_is_3d = (ccn_aero is not None) and (ccn_aero.ndim == rho_d.ndim)
    if is_ocean is not None or (ccn_aero is not None and not ccn_is_3d):
        if is_ocean is not None:
            flags |= 2
            is_o_f = is_ocean.reshape(M).to(dtype=torch.float32)
            u_s_f = u_sfc.reshape(M).to(dtype=torch.float32) if u_sfc is not None else torch.zeros_like(is_o_f)
        else:
            is_o_f = torch.zeros((M,), dtype=torch.float32, device=dev)
            u_s_f = torch.zeros_like(is_o_f)
        if ccn_aero is not None and not ccn_is_3d:
            flags |= 8
            ccn_a_f = ccn_aero.reshape(M).to(dtype=torch.float32)
        else:
            ccn_a_f = torch.zeros_like(is_o_f)
        sfc_2m = torch.stack([is_o_f, u_s_f, ccn_a_f], dim=0).contiguous()
    else:
        sfc_2m = dummy
    if ccn_is_3d and ccn_aero is not None:
        flags |= 16
        ccn_3d_buf = ccn_aero.reshape(nz, M).to(dtype=torch.float32).contiguous()
    else:
        ccn_3d_buf = dummy
    if inp_bc is not None:
        flags |= 32
        inp_bc_buf = inp_bc.reshape(nz, M).to(dtype=torch.float32).contiguous()
    else:
        inp_bc_buf = dummy
    if q_dust is not None:
        flags |= 4
        dust_buf = q_dust.reshape(nz, M).contiguous()
    else:
        dust_buf = dummy

    r_c = rho_d.reshape(nz, M).contiguous()
    th_c = theta_m_c.reshape(nz, M).contiguous()
    qn_c = q_n.reshape(nz, M).contiguous()
    qp_c = q_p.reshape(nz, M).contiguous()
    qv_c = q_v_prev.reshape(nz, M).contiguous()
    nc_c = n_c_in.reshape(nz, M).contiguous()
    ni_c = n_i_in.reshape(nz, M).contiguous()

    thm_out = torch.empty_like(r_c)
    qn_out = torch.empty_like(r_c)
    qp_out = torch.empty_like(r_c)
    temp_out = torch.empty_like(r_c)
    qv_out = torch.empty_like(r_c)
    qc_out = torch.empty_like(r_c)
    qi_out = torch.empty_like(r_c)
    nc_out = torch.empty_like(r_c)
    ni_out = torch.empty_like(r_c)
    sfc_shape = orig_shape[1:]
    rain_out = torch.empty((M,), device=dev, dtype=torch.float32)
    snow_out = torch.empty((M,), device=dev, dtype=torch.float32)

    from aoba.autotune import get_tuned_block_size

    mp_buf = _get_const_buf(dev, "mp2m", mp_consts)
    gs_mp = get_tuned_block_size("crm_microphysics_2m_col", 0, dev)
    if gs_mp > 0:
        t_mp = ((int(M) + gs_mp - 1) // gs_mp) * gs_mp
        lib.crm_microphysics_2m_col(
            r_c, th_c, qn_c, qp_c, qv_c, nc_c, ni_c, dz_2d, weff_buf, dust_buf, sfc_2m,
            thm_out, qn_out, qp_out, temp_out, qv_out, qc_out, qi_out, nc_out, ni_out, rain_out, snow_out,
            ccn_3d_buf, inp_bc_buf,
            [int(nz), int(M), int(dz_cols), int(flags)], float(dt), mp_buf, threads=t_mp, group_size=gs_mp,
        )
    else:
        lib.crm_microphysics_2m_col(
            r_c, th_c, qn_c, qp_c, qv_c, nc_c, ni_c, dz_2d, weff_buf, dust_buf, sfc_2m,
            thm_out, qn_out, qp_out, temp_out, qv_out, qc_out, qi_out, nc_out, ni_out, rain_out, snow_out,
            ccn_3d_buf, inp_bc_buf,
            [int(nz), int(M), int(dz_cols), int(flags)], float(dt), mp_buf, threads=M,
        )
    return (
        thm_out.view(orig_shape), qn_out.view(orig_shape), qp_out.view(orig_shape),
        temp_out.view(orig_shape), qv_out.view(orig_shape), qc_out.view(orig_shape),
        qi_out.view(orig_shape), nc_out.view(orig_shape), ni_out.view(orig_shape),
        rain_out.view(sfc_shape), snow_out.view(sfc_shape),
    )


def run_scvt_fast_acoustic_metal(
    lib: Any,
    n_ac: int,
    dt_ac: float,
    beta_hevi: float,
    gravity: float,
    accum_fluxes: bool,
    m0: torch.Tensor,
    Thm0: torch.Tensor,
    u0: torch.Tensor,
    w0: torch.Tensor,
    udotz0: torch.Tensor,
    edge_c4: torch.Tensor,
    cell_c4: torch.Tensor,
    hevi_a4: torch.Tensor,
    hevi_b4: torch.Tensor,
    p_cell_init: torch.Tensor,
    k_slope_top: torch.Tensor,
    tend_u_slow: torch.Tensor,
    tend_Thm_slow: torch.Tensor,
    sponge_c: torch.Tensor,
    sponge_w: torch.Tensor,
    area_e: torch.Tensor,
    zw_slope_e: torch.Tensor,
    Thm_ref: torch.Tensor,
    mesh: Any,
    z0_slope_e: torch.Tensor | None = None,
    tend_w_slow: torch.Tensor | None = None,
    clone_out: bool = True,
    enable_fp16_fast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute global SCVT horizontal acoustic + vertical HEVI loop on GPU (float4 edge/cell + float2 flux)."""
    nz, n_cells = m0.shape
    if nz < 2 or nz > 128:
        raise ValueError(f"scvt_fast_cell_hevi requires 2 <= nz <= 128, got {nz}")
    n_edges = u0.shape[1]
    dev = m0.device
    accum_u = 1 if accum_fluxes else 0
    use_fp16_eff = bool(enable_fp16_fast) and (n_ac >= 2) and (dev.type in ("cuda", "mps"))

    key = (dev.type, resolve_device_index(dev), nz, n_cells, n_edges)
    ws = _SCVT_WS_CACHE.get(key)
    if ws is None:
        ws = {
            "m_a": torch.empty_like(m0),
            "m_b": torch.empty_like(m0),
            "m_c": torch.empty_like(m0),
            "Thm_a": torch.empty_like(Thm0),
            "Thm_b": torch.empty_like(Thm0),
            "Thm_c": torch.empty_like(Thm0),
            "u_a": torch.empty_like(u0),
            "u_b": torch.empty_like(u0),
            "u_c": torch.empty_like(u0),
            "w_a": torch.empty_like(w0),
            "w_b": torch.empty_like(w0),
            "w_c": torch.empty_like(w0),
            "udz_a": torch.empty_like(udotz0),
            "udz_b": torch.empty_like(udotz0),
            "udz_c": torch.empty_like(udotz0),
            "uh_fTh": torch.empty((nz, n_edges, 2), device=dev, dtype=u0.dtype),
            "uh_acc": torch.zeros_like(u0),
            "om_acc": torch.zeros_like(w0),
            "edge_h4_buf": torch.empty((nz, n_edges, 2), device=dev, dtype=torch.float32),
            "au0_h_buf": torch.empty(((nz * n_edges + 1) // 2,), device=dev, dtype=torch.float32),
            "dp_h_buf": torch.empty(((nz * n_cells + 1) // 2,), device=dev, dtype=torch.float32),
            "edge_sc_buf": torch.empty((nz * 48,), device=dev, dtype=torch.float32),
        }
        if should_pin_gpu_workspace(dev, nz * n_cells):
            _cache_put(_SCVT_WS_CACHE, key, ws)
    if "edge_h4_buf" not in ws or ws["edge_sc_buf"].numel() < nz * 48:
        ws["edge_h4_buf"] = torch.empty((nz, n_edges, 2), device=dev, dtype=torch.float32)
        ws["au0_h_buf"] = torch.empty(((nz * n_edges + 1) // 2,), device=dev, dtype=torch.float32)
        ws["dp_h_buf"] = torch.empty(((nz * n_cells + 1) // 2,), device=dev, dtype=torch.float32)
        ws["edge_sc_buf"] = torch.empty((nz * 48,), device=dev, dtype=torch.float32)

    if accum_fluxes:
        ws["uh_acc"].zero_()
        ws["om_acc"].zero_()

    mc = _get_scvt_mesh_cache(mesh)
    c0_i32 = mc["c0"]
    c1_i32 = mc["c1"]
    eoc_i32 = mc["eoc"]
    esgn_c = mc["esgn"]
    area_c_c = mc["area_cell"]
    dv_c = mc["dv_edge"]
    ae_c = area_e.view(-1).contiguous()
    spc_c = sponge_c.view(-1).contiguous()
    spw_c = sponge_w.view(-1).contiguous()
    zw_c = zw_slope_e.contiguous()
    z0_c = z0_slope_e.view(-1).contiguous() if z0_slope_e is not None else ws.setdefault("z0_zero", torch.zeros(n_edges, device=dev, dtype=u0.dtype))
    tu_c = tend_u_slow.contiguous()
    tth_c = tend_Thm_slow.contiguous()
    tw_c = tend_w_slow.contiguous() if tend_w_slow is not None else ws.setdefault("tw_zero", torch.zeros((nz - 1, n_cells), device=dev, dtype=u0.dtype))

    f_p = [float(dt_ac), float(beta_hevi), float(gravity), 0.0]
    u_p_edge = [nz, n_cells, n_edges, accum_u]

    # Select 2 scratch banks disjoint from BOTH Thm_ref and w0 (zero pre-loop copy_ and zero RAW hazard!)
    tr_ptr = Thm_ref.data_ptr()
    w0_in = w0.contiguous()
    w0_ptr = w0_in.data_ptr()
    bank_a = (ws["m_a"], ws["Thm_a"], ws["u_a"], ws["w_a"], ws["udz_a"])
    bank_b = (ws["m_b"], ws["Thm_b"], ws["u_b"], ws["w_b"], ws["udz_b"])
    bank_c = (ws["m_c"], ws["Thm_c"], ws["u_c"], ws["w_c"], ws["udz_c"])
    all_banks = (bank_a, bank_b, bank_c)
    free_banks = [
        b for b in all_banks
        if b[1].data_ptr() != tr_ptr and b[3].data_ptr() != w0_ptr
    ]
    if len(free_banks) < 2:
        w0_in = w0_in.clone()
        w0_ptr = w0_in.data_ptr()
        free_banks = [b for b in all_banks if b[1].data_ptr() != tr_ptr]
    pp0, pp1 = free_banks[0], free_banks[1]

    cur = (m0.contiguous(), Thm0.contiguous(), u0.contiguous(), w0_in, udotz0.contiguous())
    nxt = pp0
    alt = pp1
    uh_fTh = ws["uh_fTh"]
    p_cell = p_cell_init

    from aoba.autotune import get_tuned_flag, launch_1d_tuned

    ek4_env = os.environ.get("AOBA_SCVT_EDGE_K4", "").strip().lower()
    use_edge_k8 = (nz >= 32) and (dev.type in ("cuda", "mps")) and (
        ek4_env in ("k8", "8") or (ek4_env == "" and dev.type in ("cuda", "mps"))
    )
    use_edge_k4 = (not use_edge_k8) and (nz >= 4) and (dev.type in ("cuda", "mps")) and (
        ek4_env in ("1", "true", "yes") or (ek4_env == "" and dev.type == "cuda")
    )
    if use_edge_k8:
        n_kz = (nz + 7) // 8
        t_fe, gs_fe = launch_1d_tuned(n_kz * n_edges, "scvt_fast_edge_k8", 128, dev)
    elif use_edge_k4:
        n_kz = (nz + 3) // 4
        t_fe, gs_fe = launch_1d_tuned(n_kz * n_edges, "scvt_fast_edge_k4", 128, dev)
    else:
        t_fe, gs_fe = launch_1d_tuned(nz * n_edges, "scvt_fast_edge", 128, dev)
    t_fh, gs_fh = launch_1d_tuned(n_cells, "scvt_fast_cell_hevi", 128, dev)
    use_tz8_scvt = (2 <= nz <= 64) and (dev.type in ("cuda", "mps")) and (os.environ.get("AOBA_FORCE_SCVT_TZ8", "1") != "0")
    tz_env = os.environ.get("AOBA_SCVT_HEVI_TZ", "").strip()
    use_tz12_scvt = use_tz8_scvt and (nz > 32) and (tz_env == "12")
    use_tz16_scvt = (
        use_tz8_scvt
        and nz > 32
        and ((tz_env == "16") or (tz_env == "" and dev.type in ("cuda", "mps")))
    )
    use_l2 = bool(get_tuned_flag("use_scvt_hevi_l2_stack", dev.type == "cuda", dev))
    hv_base = (
        6
        if use_tz12_scvt
        else (5 if use_tz16_scvt else (4 if use_tz8_scvt else ((2 if nz > 64 else 0) + (1 if use_l2 else 0))))
    )
    hevi_variant = (
        hv_base
        | (0x400 if use_edge_k8 else (0x100 if use_edge_k4 else 0))
        | (0x200 if tz_env == "" else 0)
        | (0x800 if use_fp16_eff else 0)
    )
    if use_fp16_eff:
        n_kz_fp16 = (nz + 7) // 8
        t_fe, gs_fe = launch_1d_tuned(n_kz_fp16 * n_edges, "scvt_fast_edge_k8_fp16", 128, dev)
    if use_tz12_scvt:
        t_fh, gs_fh = ((n_cells + 31) // 32) * 384, 384
    elif use_tz16_scvt:
        t_fh, gs_fh = ((n_cells + 31) // 32) * 512, 512
    elif use_tz8_scvt:
        t_fh, gs_fh = ((n_cells + 31) // 32) * 256, 256
    scvt_loop_fn = getattr(lib, "scvt_fast_acoustic_loop", None) if dev.type == "cuda" else None
    if scvt_loop_fn is not None:
        m0_c, T0_c, u0_c, w0_c, uz0_c = cur
        bank_id = int(scvt_loop_fn(
            c0_i32, c1_i32, eoc_i32, mc["div_w"], mc["uz_w"], zw_c,
            z0_c, spc_c, spw_c, edge_c4, cell_c4, hevi_a4, hevi_b4,
            tu_c, tth_c, tw_c, k_slope_top,
            m0_c, T0_c, u0_c, w0_c, uz0_c,
            pp0[0], pp0[1], pp0[2], pp0[3], pp0[4],
            pp1[0], pp1[1], pp1[2], pp1[3], pp1[4],
            uh_fTh, ws["uh_acc"], ws["om_acc"], p_cell,
            ws["edge_h4_buf"], ws["au0_h_buf"], ws["dp_h_buf"], ws["edge_sc_buf"],
            u_p_edge, f_p, int(n_ac), int(accum_u), int(hevi_variant),
            int(t_fe[0] if isinstance(t_fe, (tuple, list)) else t_fe), int(gs_fe),
            int(t_fh[0] if isinstance(t_fh, (tuple, list)) else t_fh), int(gs_fh),
        ))
        final_cur = cur if bank_id < 0 else (pp1 if bank_id == 1 else pp0)
        mc_s, Tc, uc, wc, _ = final_cur
        if accum_fluxes and clone_out:
            return mc_s.clone(), Tc.clone(), uc.clone(), wc.clone(), ws["uh_acc"].clone(), ws["om_acc"].clone()
        return mc_s, Tc, uc, wc, ws["uh_acc"], ws["om_acc"]

    hevi_fn = (
        lib.scvt_fast_cell_hevi_tz12
        if use_tz12_scvt
        else (
            lib.scvt_fast_cell_hevi_tz16
            if use_tz16_scvt
            else (
                lib.scvt_fast_cell_hevi_tz8
                if use_tz8_scvt
                else (
                    (lib.scvt_fast_cell_hevi_128_l2 if use_l2 else lib.scvt_fast_cell_hevi_128)
                    if nz > 64
                    else (lib.scvt_fast_cell_hevi_l2 if use_l2 else lib.scvt_fast_cell_hevi)
                )
            )
        )
    )
    edge_fn = (
        lib.scvt_fast_edge_k8_fp16
        if use_fp16_eff
        else (lib.scvt_fast_edge_k8 if use_edge_k8 else (lib.scvt_fast_edge_k4 if use_edge_k4 else lib.scvt_fast_edge))
    )
    uh_acc_t = ws["uh_acc"]
    om_acc_t = ws["om_acc"]
    div_w_c = mc["div_w"]
    uz_w_c = mc["uz_w"]
    edge_h4_buf = ws["edge_h4_buf"]
    au0_h_buf = ws["au0_h_buf"]
    dp_h_buf = ws["dp_h_buf"]
    edge_sc_buf = ws["edge_sc_buf"]

    if use_fp16_eff:
        if edge_sc_buf.numel() >= nz * 48 and hasattr(lib, "scvt_pack_fast_edge_fp16_red") and hasattr(lib, "scvt_pack_fast_edge_fp16_pack"):
            lib.scvt_pack_fast_edge_fp16_red(
                c0_i32, c1_i32, edge_c4, cell_c4, tu_c, edge_sc_buf,
                [nz, n_cells, n_edges, 0],
                threads=(nz * 8 * 256,), group_size=(256,),
            )
            lib.scvt_pack_fast_edge_fp16_pack(
                c0_i32, c1_i32, edge_c4, cell_c4, tu_c, p_cell,
                edge_h4_buf, au0_h_buf, dp_h_buf, edge_sc_buf,
                [nz, n_cells, n_edges, 0],
                threads=(nz * 16 * 256,), group_size=(256,),
            )
        else:
            lib.scvt_pack_fast_edge_fp16(
                c0_i32, c1_i32, edge_c4, cell_c4, tu_c, p_cell,
                edge_h4_buf, au0_h_buf, dp_h_buf, edge_sc_buf,
                [nz, n_cells, n_edges, 0],
                threads=(nz * 256,), group_size=(256,),
            )

    for ac_i in range(n_ac):
        mc_s, Tc, uc, wc, uzc = cur
        mn_s, Tn, un, wn, uzn = nxt
        write_p = 1 if (ac_i + 1 < n_ac) else 0
        if use_fp16_eff:
            edge_fn(
                c0_i32, c1_i32, edge_h4_buf, au0_h_buf, spc_c,
                dp_h_buf, uc,
                un, uh_fTh, uh_acc_t, edge_sc_buf,
                u_p_edge, f_p, threads=t_fe, group_size=gs_fe,
            )
            wp_flag = ((1 if use_fp16_eff else 0) << 2) | (write_p << 1) | accum_u
            hevi_fn(
                eoc_i32, div_w_c, uz_w_c, zw_c, un, uh_fTh,
                mc_s, Tc, wc, uzc,
                cell_c4, tth_c, hevi_a4, hevi_b4, spw_c, k_slope_top,
                mn_s, Tn, wn, uzn, om_acc_t, dp_h_buf,
                [nz, n_cells, n_edges, wp_flag], f_p, z0_c, tw_c,
                threads=t_fh, group_size=gs_fh,
            )
        else:
            edge_fn(
                c0_i32, c1_i32, edge_c4, tu_c, spc_c,
                p_cell, uc,
                un, uh_fTh, uh_acc_t,
                u_p_edge, f_p, threads=t_fe, group_size=gs_fe,
            )
            hevi_fn(
                eoc_i32, div_w_c, uz_w_c, zw_c, un, uh_fTh,
                mc_s, Tc, wc, uzc,
                cell_c4, tth_c, hevi_a4, hevi_b4, spw_c, k_slope_top,
                mn_s, Tn, wn, uzn, om_acc_t, p_cell,
                [nz, n_cells, n_edges, (write_p << 1) | accum_u], f_p, z0_c, tw_c,
                threads=t_fh, group_size=gs_fh,
            )
        if ac_i == 0:
            cur, nxt = nxt, alt
        else:
            cur, nxt = nxt, cur

    mc_s, Tc, uc, wc, _ = cur
    if accum_fluxes and clone_out:
        return mc_s.clone(), Tc.clone(), uc.clone(), wc.clone(), ws["uh_acc"].clone(), ws["om_acc"].clone()
    return mc_s, Tc, uc, wc, ws["uh_acc"], ws["om_acc"]


_MYNN_KM_KH_WS: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}


def run_crm_mynn_metal(
    lib: Any,
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    theta_m_c: torch.Tensor,
    q_n: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    qke: torch.Tensor,
    z_c: torch.Tensor,
    z_w: torch.Tensor,
    dz_c: torch.Tensor,
    u_star: torch.Tensor,
    sfc_buoy_flux: torch.Tensor,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    shf_sfc: torch.Tensor,
    evap_sfc: torch.Tensor,
    dt: float,
    mynn_consts: list[float],
    do_sat_adj: bool = True,
    return_km_kh: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Execute column-local MYNN 2.5 PBL turbulence in 1 fused Metal kernel."""
    orig_shape = rho_d.shape
    nz = orig_shape[0]
    M = rho_d[0].numel()
    dev = rho_d.device

    zc_2d = z_c.view(nz, -1).contiguous()
    zw_2d = z_w.view(nz + 1, -1).contiguous()
    dz_2d = dz_c.view(nz, -1).contiguous()
    dz_cols = dz_2d.shape[1]

    r_c = rho_d.contiguous()
    u_c = u.contiguous()
    v_c = v.contiguous()
    th_c = theta_m_c.contiguous()
    qn_c = q_n.contiguous()
    qv_c = q_v.contiguous()
    qc_c = q_c.contiguous()
    qi_c = q_i.contiguous()
    qke_c = qke.contiguous()

    sfc6 = torch.stack([
        u_star.reshape(M),
        sfc_buoy_flux.reshape(M),
        tau_x_sfc.reshape(M),
        tau_y_sfc.reshape(M),
        shf_sfc.reshape(M),
        evap_sfc.reshape(M),
    ], dim=0).contiguous()

    u_out = torch.empty_like(r_c)
    v_out = torch.empty_like(r_c)
    thm_out = torch.empty_like(r_c)
    qn_out = torch.empty_like(r_c)
    qke_out = torch.empty_like(r_c)
    if not return_km_kh:
        km_key = (dev.type, resolve_device_index(dev), nz - 1, M)
        pair = _MYNN_KM_KH_WS.get(km_key)
        if pair is None or tuple(pair[0].shape) != (nz - 1, *orig_shape[1:]):
            pair = (
                torch.empty((nz - 1, *orig_shape[1:]), device=dev, dtype=torch.float32),
                torch.empty((nz - 1, *orig_shape[1:]), device=dev, dtype=torch.float32),
            )
            if not is_in_cuda_graph_capture_or_prep(dev):
                _cache_put(_MYNN_KM_KH_WS, km_key, pair)
        km_out, kh_out = pair
    else:
        km_out = torch.empty((nz - 1, *orig_shape[1:]), device=dev, dtype=torch.float32)
        kh_out = torch.empty_like(km_out)
    qv_out = torch.empty_like(r_c)
    qc_out = torch.empty_like(r_c)
    qi_out = torch.empty_like(r_c)

    mp_buf = _get_const_buf(dev, "mynn", mynn_consts)

    from aoba.autotune import get_tuned_block_size

    if nz < 2 or nz > 128:
        raise ValueError(f"crm_mynn_col requires 2 <= nz <= 128, got {nz}")
    mynn_fn = lib.crm_mynn_col_128 if nz > 64 else lib.crm_mynn_col
    gs_my = get_tuned_block_size("crm_mynn_col", 0, dev)
    if gs_my > 0:
        t_my = ((int(M) + gs_my - 1) // gs_my) * gs_my
        mynn_fn(
            r_c, u_c, v_c, th_c, qn_c, qv_c, qc_c, qi_c, qke_c,
            zc_2d, zw_2d, dz_2d, sfc6,
            u_out, v_out, thm_out, qn_out, qke_out, km_out, kh_out, qv_out, qc_out, qi_out,
            [nz, M, dz_cols, 0 if do_sat_adj else 1], float(dt), mp_buf, threads=t_my, group_size=gs_my,
        )
    else:
        mynn_fn(
            r_c, u_c, v_c, th_c, qn_c, qv_c, qc_c, qi_c, qke_c,
            zc_2d, zw_2d, dz_2d, sfc6,
            u_out, v_out, thm_out, qn_out, qke_out, km_out, kh_out, qv_out, qc_out, qi_out,
            [nz, M, dz_cols, 0 if do_sat_adj else 1], float(dt), mp_buf, threads=M,
        )
    return u_out, v_out, thm_out, qn_out, qke_out, km_out, kh_out, qv_out, qc_out, qi_out


def _get_scvt_mesh_cache(mesh: Any) -> dict[str, Any]:
    mc = getattr(mesh, "_metal_ops_cache", None)
    if mc is None or mc["c0"].device != mesh.area_cell.device:
        c0 = mesh.cells_on_edge[:, 0].to(torch.int32).contiguous()
        c1 = mesh.cells_on_edge[:, 1].to(torch.int32).contiguous()
        v0 = mesh.verts_on_edge[:, 0].to(torch.int32).contiguous()
        v1 = mesh.verts_on_edge[:, 1].to(torch.int32).contiguous()
        eoc = mesh.edges_on_cell.to(torch.int32).contiguous()
        eov = mesh.edges_on_vert.to(torch.int32).contiguous()
        ep = mesh.trisk_edges.to(torch.int32).contiguous()
        # Compute pre-scaled metric operator weights in CPU float64 to avoid double-rounding in float32
        dev = mesh.area_cell.device
        dt_f = mesh.area_cell.dtype
        eoc64 = mesh.edges_on_cell.detach().cpu()
        eov64 = mesh.edges_on_vert.detach().cpu()
        dc64 = mesh.dc_edge.detach().cpu().to(torch.float64)
        dv64 = mesh.dv_edge.detach().cpu().to(torch.float64)
        ac64 = mesh.area_cell.detach().cpu().to(torch.float64)
        av64 = mesh.area_vert.detach().cpu().to(torch.float64)
        area_e64 = mesh.area_edge.detach().cpu().to(torch.float64)
        esgn_c64 = mesh.edge_sign_on_cell.detach().cpu().to(torch.float64)
        esgn_v64 = mesh.edge_sign_on_vert.detach().cpu().to(torch.float64)
        en64 = mesh.east_normal_edge.detach().cpu().to(torch.float64)
        nn64 = mesh.north_normal_edge.detach().cpu().to(torch.float64)
        div_w = (esgn_c64 * dv64[eoc64] / ac64.unsqueeze(-1)).to(device=dev, dtype=dt_f).contiguous()
        active_c64 = (esgn_c64 != 0.0).to(torch.float64)
        uz_w = (active_c64 * (area_e64[eoc64] / ac64.unsqueeze(-1))).to(device=dev, dtype=dt_f).contiguous()
        vort_w = (esgn_v64 * dc64[eov64] / av64.unsqueeze(-1)).to(device=dev, dtype=dt_f).contiguous()
        inv_dc = (1.0 / dc64).to(device=dev, dtype=dt_f).contiguous()
        inv_dv = (1.0 / torch.clamp(dv64, min=100.0)).to(device=dev, dtype=dt_f).contiguous()
        w_edge64 = 0.5 * dc64 * dv64
        inv_ac64 = 1.0 / ac64.unsqueeze(-1)
        rec_ew = ((w_edge64 * en64)[eoc64] * active_c64 * inv_ac64).to(device=dev, dtype=dt_f).contiguous()
        rec_nw = ((w_edge64 * nn64)[eoc64] * active_c64 * inv_ac64).to(device=dev, dtype=dt_f).contiguous()
        mc = {
            "c0": c0, "c1": c1, "v0": v0, "v1": v1,
            "eoc": eoc, "eov": eov, "ep": ep,
            "w_trisk": mesh.trisk_weights.contiguous(),
            "f_vert": mesh.f_vert.contiguous(),
            "div_w": div_w, "uz_w": uz_w, "vort_w": vort_w,
            "inv_dc": inv_dc, "inv_dv": inv_dv,
            "rec_ew": rec_ew, "rec_nw": rec_nw,
            "east_ne": mesh.east_normal_edge.contiguous(),
            "north_ne": mesh.north_normal_edge.contiguous(),
            "esgn": mesh.edge_sign_on_cell.contiguous(),
            "area_cell": mesh.area_cell.contiguous(),
            "dv_edge": mesh.dv_edge.contiguous(),
            "n_cells": int(mesh.n_cells),
            "n_edges": int(mesh.n_edges),
            "n_verts": int(mesh.n_verts),
            "u_cache": {},
        }
        mesh._metal_ops_cache = mc
    return mc


def _scvt_u_param(mc: dict[str, Any], key: tuple[Any, ...], vals: list[int], dev: torch.device) -> torch.Tensor:
    t = mc["u_cache"].get(key)
    if t is None:
        t = torch.tensor(vals, dtype=torch.uint32, device=dev)
        mc["u_cache"][key] = t
    return t


def run_scvt_div_metal(lib: Any, mesh: Any, flux_edge: torch.Tensor) -> torch.Tensor:
    mc = _get_scvt_mesh_cache(mesh)
    nz = flux_edge.shape[0]
    nc = mc["n_cells"]
    out = torch.empty((nz, nc), device=flux_edge.device, dtype=torch.float32)
    up = _scvt_u_param(mc, ("div", nz), [nz, nc, mc["n_edges"]], flux_edge.device)
    lib.scvt_div_cell(mc["eoc"], mc["div_w"], flux_edge.contiguous(), out, up, threads=nz * nc)
    return out


def run_scvt_vorticity_metal(lib: Any, mesh: Any, u_edge: torch.Tensor) -> torch.Tensor:
    mc = _get_scvt_mesh_cache(mesh)
    nz = u_edge.shape[0]
    nv = mc["n_verts"]
    out = torch.empty((nz, nv), device=u_edge.device, dtype=torch.float32)
    up = _scvt_u_param(mc, ("vor", nz), [nz, nv, mc["n_edges"]], u_edge.device)
    lib.scvt_vorticity_vert(mc["eov"], mc["vort_w"], u_edge.contiguous(), out, up, threads=nz * nv)
    return out


def run_scvt_vec_lap_metal(
    lib: Any, mesh: Any, u_edge: torch.Tensor, *, return_div: bool = False,
) -> tuple[torch.Tensor, ...]:
    mc = _get_scvt_mesh_cache(mesh)
    nz = u_edge.shape[0]
    ne = mc["n_edges"]
    div_c = run_scvt_div_metal(lib, mesh, u_edge)
    zeta_v = run_scvt_vorticity_metal(lib, mesh, u_edge)
    lap = torch.empty((nz, ne), device=u_edge.device, dtype=torch.float32)
    gd = torch.empty((nz, ne), device=u_edge.device, dtype=torch.float32)
    up = _scvt_u_param(mc, ("vlap", nz), [nz, mc["n_cells"], mc["n_verts"], ne], u_edge.device)
    lib.scvt_vec_lap_edge(
        mc["c0"], mc["c1"], mc["v0"], mc["v1"], mc["inv_dc"], mc["inv_dv"],
        div_c, zeta_v, lap, gd, up, threads=nz * ne,
    )
    if return_div:
        return lap, gd, div_c
    return lap, gd


def run_scvt_biharmonic_visc_metal(
    lib: Any,
    mesh: Any,
    grad_div_u0: torch.Tensor,
    lap4_u_nd: torch.Tensor,
    lap2_div_nd: torch.Tensor,
    m0: torch.Tensor,
    lap2_th_nd: torch.Tensor,
    c_div_dx2: float,
    c4_u: float,
    c4_div_dx2: float,
    c4_s_dx2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused edge-gather hyperviscosity (`visc_u`, `flx_th4`) eliminating 6 eager `[nz, N_edges]` tensors."""
    mc = _get_scvt_mesh_cache(mesh)
    nz = grad_div_u0.shape[0]
    ne = mc["n_edges"]
    dev = grad_div_u0.device
    visc_u = torch.empty((nz, ne), device=dev, dtype=torch.float32)
    flx_th4 = torch.empty((nz, ne), device=dev, dtype=torch.float32)
    up = _scvt_u_param(mc, ("sgrad", nz), [nz, mc["n_cells"], ne], dev)
    lib.scvt_biharmonic_visc_edge(
        mc["c0"], mc["c1"], mc["inv_dc"],
        grad_div_u0.contiguous(), lap4_u_nd.contiguous(),
        lap2_div_nd.contiguous(), m0.contiguous(), lap2_th_nd.contiguous(),
        visc_u, flx_th4, up, [float(c_div_dx2), float(c4_u), float(c4_div_dx2), float(c4_s_dx2)],
        threads=nz * ne,
    )
    return visc_u, flx_th4


def run_scvt_scalar_lap_metal(lib: Any, mesh: Any, phi_cell: torch.Tensor) -> torch.Tensor:
    mc = _get_scvt_mesh_cache(mesh)
    nz = phi_cell.shape[0]
    ne = mc["n_edges"]
    grad_e = torch.empty((nz, ne), device=phi_cell.device, dtype=torch.float32)
    up = _scvt_u_param(mc, ("sgrad", nz), [nz, mc["n_cells"], ne], phi_cell.device)
    lib.scvt_scalar_grad_edge(mc["c0"], mc["c1"], mc["inv_dc"], phi_cell.contiguous(), grad_e, up, threads=nz * ne)
    return run_scvt_div_metal(lib, mesh, grad_e)


def run_scvt_trisk_rot_metal(lib: Any, mesh: Any, zeta_v: torch.Tensor, u_edge: torch.Tensor) -> torch.Tensor:
    mc = _get_scvt_mesh_cache(mesh)
    nz = u_edge.shape[0]
    ne = mc["n_edges"]
    dev = u_edge.device
    eta_key = ("eta_u", nz, ne)
    eta_u = mc.get(eta_key)
    if eta_u is None or eta_u.device != dev:
        eta_u = torch.empty((nz, ne, 2), device=dev, dtype=torch.float32)
        mc[eta_key] = eta_u
    rot_out = torch.empty((nz, ne), device=dev, dtype=torch.float32)
    up = _scvt_u_param(mc, ("rot", nz), [nz, mc["n_verts"], ne], dev)
    lib.scvt_eta_edge(
        mc["v0"], mc["v1"], zeta_v.contiguous(), mc["f_vert"], u_edge.contiguous(), eta_u, up, threads=nz * ne,
    )
    lib.scvt_trisk_rot_edge(
        mc["ep"], mc["w_trisk"], eta_u, rot_out, up, threads=ne,
    )
    return rot_out


def run_scvt_storm_smag_metal(
    lib: Any,
    mesh: Any,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    q_n: torch.Tensor,
    theta_m: torch.Tensor,
    u_edge: torch.Tensor,
    w: torch.Tensor,
    dt: float,
    cs_scalar: float,
    cs_div: float,
    k_cap: float,
    n_sub: int = 1,
    extra_scalars: list[torch.Tensor] | None = None,
    cs_qn: float | None = None,
    cs_th: float | None = None,
    in_place_qtw: bool = False,
    in_place_u: bool = False,
    scalars_only: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
):
    """Fused GPU convergence-only monotone Smagorinsky mixing (supports multi-substep & extra scalars)."""
    mc = _get_scvt_mesh_cache(mesh)
    nz, nc = rho_d.shape
    ne = mc["n_edges"]
    dev = rho_d.device

    dc_e = mc.get("dc_edge")
    if dc_e is None or dc_e.device != dev:
        dc_e = mesh.dc_edge.contiguous()
        mc["dc_edge"] = dc_e

    has_ex = extra_scalars is not None and len(extra_scalars) > 0
    do_scalars_only = bool(scalars_only and has_ex)
    r_c = rho_d.contiguous()
    dz_cc = dz_c.contiguous()
    u_io = u_edge.contiguous() if (do_scalars_only or (in_place_u and u_edge.is_contiguous())) else u_edge.contiguous().clone()

    if not do_scalars_only:
        ws_key = ("smag_flx", nz, ne)
        flx = mc.get(ws_key)
        if flx is None or flx[0].device != dev:
            flx = (
                torch.empty((nz, ne), device=dev, dtype=torch.float32),
                torch.empty((nz, ne), device=dev, dtype=torch.float32),
                torch.empty((max(nz - 1, 1), ne), device=dev, dtype=torch.float32),
            )
            mc[ws_key] = flx
        flx_qn, flx_th, flx_w = flx
        qn_io = q_n.contiguous() if (in_place_qtw and q_n.is_contiguous()) else q_n.contiguous().clone()
        th_io = theta_m.contiguous() if (in_place_qtw and theta_m.is_contiguous()) else theta_m.contiguous().clone()
        w_io = w.contiguous() if (in_place_qtw and w.is_contiguous()) else w.contiguous().clone()
    else:
        flx_qn = flx_th = flx_w = None
        qn_io, th_io, w_io = q_n, theta_m, w

    if has_ex:
        assert extra_scalars is not None
        q_ex_a = torch.stack([t.contiguous() for t in extra_scalars], dim=0)
        q_ex_b = torch.empty_like(q_ex_a)
        n_ex = len(extra_scalars)
        u_dim_ex = [nz, nc, ne, n_ex]
        f_p_ex = [float(dt), float(cs_scalar), float(k_cap), 0.0]

    u_dim = [nz, nc, ne, 0]
    f_p = [float(dt), float(cs_scalar), float(cs_div), float(k_cap)]
    f_p2 = [
        float(cs_qn if cs_qn is not None else cs_scalar),
        float(cs_th if cs_th is not None else cs_scalar),
        0.0,
        0.0,
    ]
    n_sub_i = max(int(n_sub), 1)
    div_c = run_scvt_div_metal(lib, mesh, u_io) if do_scalars_only else None
    for sub_i in range(n_sub_i):
        if not do_scalars_only:
            div_c = run_scvt_div_metal(lib, mesh, u_io)
            lib.scvt_storm_smag_edge(
                mc["c0"], mc["c1"], dc_e, mc["inv_dc"],
                div_c, r_c, dz_cc, qn_io, th_io, w_io,
                u_io, flx_qn, flx_th, flx_w,
                u_dim, f_p, f_p2, threads=nz * ne,
            )
            lib.scvt_storm_smag_cell(
                mc["eoc"], mc["div_w"], r_c, dz_cc,
                flx_qn, flx_th, flx_w,
                qn_io, th_io, w_io,
                u_dim, threads=nc,
            )
        if has_ex:
            lib.scvt_storm_smag_ex_cell(
                mc["eoc"], mc["div_w"], mc["c0"], mc["c1"], dc_e, mc["inv_dc"],
                div_c, r_c, dz_cc, q_ex_a, q_ex_b,
                u_dim_ex, f_p_ex, threads=n_ex * nc,
            )
            q_ex_a, q_ex_b = q_ex_b, q_ex_a

    if extra_scalars is not None:
        ex_out = list(q_ex_a.unbind(dim=0)) if has_ex else []
        return qn_io, th_io, u_io, w_io, ex_out
    return qn_io, th_io, u_io, w_io


def run_red_sprites_metal(
    lib: Any,
    flash_cg_cell: torch.Tensor,
    cold_cloud_km_cell: torch.Tensor,
    mu0_cell: torch.Tensor,
    temp_top: torch.Tensor,
    z_q_km_in: torch.Tensor,
    f_pos_cg_explicit: torch.Tensor,
    rho_host: torch.Tensor,
    q_i_host: torch.Tensor,
    q_p_host: torch.Tensor,
    z_c_host: torch.Tensor,
    dz_c_host: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Execute 26-level mesospheric Red Sprites, Halos, ELVES & Blue/Gigantic Jets in 1 GPU kernel."""
    from aoba import constants as C

    nz, nc = rho_host.shape
    dev = rho_host.device
    z_meso_km = 38.0 + 2.0 * torch.arange(26, device=dev, dtype=torch.float32)
    z_ref_1d = (z_c_host[:, 0] * 1.0e-3).contiguous()
    idx_hi = torch.clamp(torch.searchsorted(z_ref_1d, z_meso_km), min=1, max=max(nz - 1, 1))
    idx_lo = (idx_hi - 1).to(torch.int32).contiguous()

    out15 = torch.empty((15, nc), device=dev, dtype=torch.float32)
    u_dim = [nz, nc, 0, 0]
    eps0 = 8.854187817e-12
    rd_over_g_km = (C.R_D / C.GRAVITY) * 1.0e-3
    e_qe_const = 1.0e3 / (math.pi * eps0)
    e_emp_base = (4.0e-7 * math.pi * 1.5e8 / (2.0 * math.pi * 1.5e5)) * 0.82
    e_cld_const = 1.0e3 / (2.0 * math.pi * eps0 * (3.5e3 ** 3))
    f_c0 = [float(rd_over_g_km), float(e_qe_const), float(e_emp_base), float(e_cld_const)]

    lib.red_sprites_col(
        flash_cg_cell.contiguous(),
        cold_cloud_km_cell.contiguous(),
        mu0_cell.contiguous(),
        temp_top.contiguous(),
        z_q_km_in.contiguous(),
        f_pos_cg_explicit.contiguous(),
        rho_host.contiguous(),
        q_i_host.contiguous(),
        q_p_host.contiguous(),
        z_c_host.contiguous(),
        dz_c_host.contiguous(),
        idx_lo,
        out15,
        u_dim,
        f_c0,
        threads=nc,
    )
    return out15.unbind(dim=0)


def run_ossp_subgrid_struct_metal(
    lib: Any,
    shf_3d: torch.Tensor,
    lhf_3d: torch.Tensor,
    t_rad_3d: torch.Tensor,
    alb_vis_3d: torch.Tensor,
    qn_4d: torch.Tensor,
    w_4d: torch.Tensor,
    dx: float,
    dy: float | None,
    dxs: float,
    dys: float | None,
    skip_atmo_org: bool = False,
) -> torch.Tensor:
    """Compute all 16 OSSP subgrid structure & periodic organization invariants in 1 GPU kernel."""
    n_col, ny_s, nx_s = shf_3d.shape
    dx_m = max(float(dx), 1.0)
    dy_m = max(float(dx if dy is None else dy), 1.0)
    dxs_m = max(float(dxs), 1.0)
    dys_m = max(float(dxs if dys is None else dys), 1.0)
    out16 = torch.empty((n_col, 16), device=shf_3d.device, dtype=torch.float32)
    f_p0 = [1.0 / (dx_m * dx_m), 1.0 / (dy_m * dy_m), 1.0 / (dxs_m * dxs_m), 1.0 / (dys_m * dys_m)]
    if skip_atmo_org or int(qn_4d.shape[0]) == 0:
        u_p0 = [n_col, 0, (ny_s << 16) | nx_s, (ny_s << 16) | nx_s]
        lib.ossp_subgrid_struct_sfc_col(
            shf_3d.reshape(n_col, ny_s * nx_s).contiguous(),
            lhf_3d.reshape(n_col, ny_s * nx_s).contiguous(),
            t_rad_3d.reshape(n_col, ny_s * nx_s).contiguous(),
            alb_vis_3d.reshape(n_col, ny_s * nx_s).contiguous(),
            out16,
            u_p0,
            f_p0,
            threads=n_col,
        )
        return out16
    nz, _, ny, nx = qn_4d.shape
    u_p0 = [n_col, nz, (ny_s << 16) | nx_s, (ny << 16) | nx]
    lib.ossp_subgrid_struct_col(
        shf_3d.reshape(n_col, ny_s * nx_s).contiguous(),
        lhf_3d.reshape(n_col, ny_s * nx_s).contiguous(),
        t_rad_3d.reshape(n_col, ny_s * nx_s).contiguous(),
        alb_vis_3d.reshape(n_col, ny_s * nx_s).contiguous(),
        qn_4d.reshape(nz, n_col, ny * nx).contiguous(),
        w_4d.reshape(nz + 1, n_col, ny * nx).contiguous(),
        out16,
        u_p0,
        f_p0,
        threads=((n_col + 63) // 64) * 64,
        group_size=64,
    )
    return out16


def run_lgt_extract_feat_metal(
    lib: Any,
    rho_s: torch.Tensor,
    thm_s: torch.Tensor,
    qv_s: torch.Tensor,
    qc_s: torch.Tensor,
    qi_s: torch.Tensor,
    qp_s: torch.Tensor,
    z_s: torch.Tensor,
    dz_s: torch.Tensor,
    rain_3d: torch.Tensor,
    snow_3d: torch.Tensor,
    buoy_sfc: torch.Tensor,
    ccn_cell: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 15 lightning Hurdle features & convective riming gate in 1 GPU kernel."""
    from aoba import constants as C

    kt, nc = rho_s.shape
    n_t = int(rain_3d.numel()) // max(nc, 1)
    k_mid = min(max(kt // 3, 1), kt - 1)
    k_hi = min(max((2 * kt) // 3, k_mid + 1), kt)
    feats_out = torch.empty((nc, 15), device=rho_s.device, dtype=torch.float32)
    gate_out = torch.empty((nc,), device=rho_s.device, dtype=torch.float32)
    ccn_buf = (
        torch.clamp(ccn_cell.reshape(nc).to(device=rho_s.device, dtype=torch.float32), min=0.0).contiguous()
        if ccn_cell is not None
        else torch.full((nc,), 5.0e7, device=rho_s.device, dtype=torch.float32)
    )
    u_p0 = [kt, nc, n_t, (k_mid << 16) | k_hi]
    f_c0 = [float(C.R_D / C.P_REF), float(C.R_D / C.CV_D), float(C.RV_OVER_RD), float(C.T_FREEZE)]
    f_c1 = [float(C.L_V0 / C.CP_D), float(C.SECONDS_PER_DAY), 0.0, 0.0]
    lib.lgt_extract_feat_col(
        rho_s.contiguous(),
        thm_s.contiguous(),
        qv_s.contiguous(),
        qc_s.contiguous(),
        qi_s.contiguous(),
        qp_s.contiguous(),
        z_s.contiguous(),
        dz_s.contiguous(),
        rain_3d.reshape(nc, n_t).contiguous(),
        snow_3d.reshape(nc, n_t).contiguous(),
        buoy_sfc.contiguous(),
        feats_out,
        gate_out,
        u_p0,
        f_c0,
        f_c1,
        ccn_buf,
        threads=nc,
    )
    return feats_out, gate_out


def run_post_crm_accum_metal(
    lib: Any,
    rho_post_0: torch.Tensor,
    thm_post_0: torch.Tensor,
    qv_post_0: torch.Tensor,
    dz0_sub: torch.Tensor,
    rain_new_sub: torch.Tensor,
    snow_new_sub: torch.Tensor,
    sw1_dir_sub: torch.Tensor,
    sw1_dif_sub: torch.Tensor,
    sw2_dir_sub: torch.Tensor,
    sw2_dif_sub: torch.Tensor,
    lw_dn_sub: torch.Tensor,
    alb_vis_dir: torch.Tensor,
    alb_vis_dif: torch.Tensor,
    alb_nir_dir: torch.Tensor,
    alb_nir_dif: torch.Tensor,
    emiss_sfc: torch.Tensor,
    t_rad_sfc: torch.Tensor,
    day_precip_mm: torch.Tensor,
    day_pet_mm: torch.Tensor,
    day_ppfd_mol: torch.Tensor,
    day_temp_sum: torch.Tensor,
    day_vpd_sum: torch.Tensor,
    day_t_min: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, ...]:
    """Execute post-CRM lowest-level meteorology, Priestley-Taylor PET & daily accumulators in 1 GPU kernel."""
    from aoba import constants as C

    m_sub = int(rho_post_0.numel())
    out9 = torch.empty((9, m_sub), device=rho_post_0.device, dtype=torch.float32)
    u_dim = [m_sub, 0, 0, 0]
    f_c0 = [float(dt), float(C.R_D / C.P_REF), float(C.R_D / C.CV_D), float(C.RV_OVER_RD)]
    f_c1 = [float(C.P_REF), float(C.GRAVITY), float(C.T_FREEZE), float(C.EPS_WATER)]
    f_c2 = [float(C.STEFAN_BOLTZMANN), float(C.CP_D / (C.EPS_WATER * C.L_V0)), float(1.0 / C.L_V0), 0.0]
    lib.post_crm_accum_elem(
        rho_post_0.contiguous(), thm_post_0.contiguous(), qv_post_0.contiguous(), dz0_sub.contiguous(),
        rain_new_sub.contiguous(), snow_new_sub.contiguous(),
        sw1_dir_sub.contiguous(), sw1_dif_sub.contiguous(), sw2_dir_sub.contiguous(), sw2_dif_sub.contiguous(),
        lw_dn_sub.contiguous(),
        alb_vis_dir.contiguous(), alb_vis_dif.contiguous(), alb_nir_dir.contiguous(), alb_nir_dif.contiguous(),
        emiss_sfc.contiguous(), t_rad_sfc.contiguous(),
        day_precip_mm.contiguous(), day_pet_mm.contiguous(), day_ppfd_mol.contiguous(),
        day_temp_sum.contiguous(), day_vpd_sum.contiguous(), day_t_min.contiguous(),
        out9, u_dim, f_c0, f_c1, f_c2,
        threads=m_sub,
    )
    return out9.unbind(dim=0)


def run_bio_prepare_two_leaf_metal(
    lib: Any,
    ema_vis_beam: torch.Tensor,
    ema_vis_diff: torch.Tensor,
    ema_mu0_mid: torch.Tensor,
    vis_beam: torch.Tensor,
    vis_diff: torch.Tensor,
    mu0: torch.Tensor,
    lai_exposed: torch.Tensor,
    chi_leaf: torch.Tensor | None,
    leaf_scat_vis: float,
    kd_prime_par: float,
    rho_cd_par: float,
    crown_lai_min: float,
    chi_min: float,
    chi_max: float,
) -> tuple[torch.Tensor, ...]:
    """Compute acclimated + instantaneous two-leaf PAR profile and sunlit allocation in 1 GPU kernel."""
    orig_shape = lai_exposed.shape
    n = int(lai_exposed.numel())
    dev = lai_exposed.device
    has_chi = 1 if chi_leaf is not None else 0
    chi_buf = chi_leaf.reshape(-1).contiguous() if chi_leaf is not None else lai_exposed.reshape(-1).contiguous()
    out13 = torch.empty((13, n), device=dev, dtype=torch.float32)
    lib.bio_prepare_two_leaf_elem(
        ema_vis_beam.reshape(-1).contiguous(),
        ema_vis_diff.reshape(-1).contiguous(),
        ema_mu0_mid.reshape(-1).contiguous(),
        vis_beam.reshape(-1).contiguous(),
        vis_diff.reshape(-1).contiguous(),
        mu0.reshape(-1).contiguous(),
        lai_exposed.reshape(-1).contiguous(),
        chi_buf,
        out13,
        [n, has_chi, 0, 0],
        [float(leaf_scat_vis), float(kd_prime_par), float(rho_cd_par), float(crown_lai_min)],
        [float(chi_min), float(chi_max), 0.0, 0.0],
        threads=n,
    )
    return tuple(t.view(orig_shape) for t in out13.unbind(dim=0))


def run_surface_land_pre_newton_metal(
    lib: Any,
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    alb_vis_dir: torch.Tensor,
    alb_vis_dif: torch.Tensor,
    alb_nir_dir: torch.Tensor,
    alb_nir_dif: torch.Tensor,
    h_exp: torch.Tensor,
    lai_exp: torch.Tensor,
    a_sn: torch.Tensor,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    mu0: torch.Tensor,
    l_sun: torch.Tensor,
    l_sh: torch.Tensor,
    k_db_inst: torch.Tensor,
    kd_par_inst: torch.Tensor,
    chi_leaf: torch.Tensor | None,
    snow_age: torch.Tensor,
    w_liq_soil0: torch.Tensor,
    w_ice_soil0: torch.Tensor,
    t_soil0: torch.Tensor,
    w_canopy: torch.Tensor,
    swe_land: torch.Tensor,
    consts: list[float],
    inv_dt_s: float,
    is_ice: torch.Tensor | None = None,
    bc_snow: torch.Tensor | None = None,
    dust_snow: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
    f_org_top: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute terrestrial pre-Newton meteorology, roughness, 3-source SW, DSL & flags in 1 GPU kernel."""
    n = int(h_exp.numel())
    dev = h_exp.device
    has_chi = 1 if chi_leaf is not None else 0
    chi_buf = chi_leaf.contiguous() if chi_leaf is not None else h_exp.contiguous()
    ice_buf = is_ice.to(torch.float32).contiguous() if is_ice is not None else torch.zeros_like(h_exp)
    has_imp = 1 if (bc_snow is not None or dust_snow is not None) else 0
    z_imp = torch.zeros_like(h_exp) if has_imp else h_exp.contiguous()
    bc_buf = bc_snow.contiguous() if bc_snow is not None else z_imp
    du_buf = dust_snow.contiguous() if dust_snow is not None else z_imp
    has_tex = 1 if (soil_sand_top is not None and soil_clay_top is not None) else 0
    if has_tex:
        assert soil_sand_top is not None and soil_clay_top is not None
        fo0_t = f_org_top.reshape(n).contiguous() if f_org_top is not None else torch.zeros_like(h_exp)
        tex_buf = torch.stack([soil_sand_top.reshape(n).contiguous(), soil_clay_top.reshape(n).contiguous(), fo0_t], dim=0).contiguous()
    else:
        tex_buf = h_exp.contiguous()
    sw_alb_8 = torch.stack([
        sw1_dir_down, sw1_dif_down, sw2_dir_down, sw2_dif_down,
        alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif,
    ], dim=0).contiguous()
    consts_eff = list(consts) if len(consts) >= 36 else (list(consts) + [2.0e5, 2.0e2][: max(36 - len(consts), 0)])
    c_buf = _get_const_buf(dev, "sfc_lpre", consts_eff)
    out30 = torch.empty((30, n), device=dev, dtype=torch.float32)
    lib.surface_land_pre_newton_elem(
        sw_alb_8,
        h_exp.contiguous(), lai_exp.contiguous(), a_sn.contiguous(),
        temp_1.contiguous(), qv_1.contiguous(), pres_1.contiguous(), pres_sfc.contiguous(),
        mu0.contiguous(), l_sun.contiguous(), l_sh.contiguous(), k_db_inst.contiguous(),
        kd_par_inst.contiguous(), chi_buf, snow_age.contiguous(),
        w_liq_soil0.contiguous(), w_ice_soil0.contiguous(), t_soil0.contiguous(),
        w_canopy.contiguous(), swe_land.contiguous(),
        ice_buf, bc_buf, du_buf,
        c_buf, out30, [n, has_chi, has_imp, has_tex], [float(inv_dt_s), 0.0, 0.0, 0.0],
        tex_buf,
        threads=n,
    )
    return out30.unbind(dim=0)


def run_surface_land_post_newton_metal(
    lib: Any,
    pb_out: torch.Tensor,
    jac_out: torch.Tensor,
    jac_const: torch.Tensor,
    t_sun_cur: torch.Tensor,
    t_sh_cur: torch.Tensor,
    sw_abs: torch.Tensor,
    lai_exp: torch.Tensor,
    wc_cap: torch.Tensor,
    w_avail_root: torch.Tensor,
    s_root_cap: torch.Tensor,
    water_stress: torch.Tensor,
    swe_land: torch.Tensor,
    swe_max_season: torch.Tensor,
    snow_age: torch.Tensor,
    w_liq_soil0: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    flags_ti: torch.Tensor,
    consts: list[float],
    dt: float,
    w_snow_canopy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute terrestrial post-Newton fluxes, canopy interception & snowpack in 1 GPU kernel."""
    n = int(t_sun_cur.numel())
    dev = t_sun_cur.device
    c_buf = _get_const_buf(dev, "sfc_lpost", consts)
    has_sn_can = 1 if w_snow_canopy is not None else 0
    w_sn_buf = w_snow_canopy.contiguous() if w_snow_canopy is not None else t_sun_cur.contiguous()
    out20 = torch.empty((20, n), device=dev, dtype=torch.float32)
    lib.surface_land_post_newton_elem(
        pb_out.contiguous(), jac_out.contiguous(), jac_const.contiguous(),
        t_sun_cur.contiguous(), t_sh_cur.contiguous(), sw_abs.contiguous(),
        lai_exp.contiguous(), wc_cap.contiguous(), w_avail_root.contiguous(),
        s_root_cap.contiguous(), water_stress.contiguous(), swe_land.contiguous(),
        swe_max_season.contiguous(), snow_age.contiguous(), w_liq_soil0.contiguous(),
        precip_rain.contiguous(), precip_snow.contiguous(), flags_ti.contiguous(),
        c_buf, out20, [n, has_sn_can, 0, 0], [float(dt), 0.0, 0.0, 0.0],
        w_sn_buf,
        threads=n,
    )
    return out20.unbind(dim=0)


def run_root_zone_water_5layer_metal(
    lib: Any,
    w_liq_soil: torch.Tensor,
    s_root_cap: torch.Tensor,
    consts: list[float],
    f_org_soil: torch.Tensor | None = None,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute 5-layer root-zone plant-available water & layer uptake weights in 1 GPU kernel."""
    col_shape = w_liq_soil.shape[1:]
    n = int(s_root_cap.numel())
    dev = w_liq_soil.device
    c_buf = _get_const_buf(dev, "soil_rz5", consts)
    w_avail = torch.empty((n,), device=dev, dtype=torch.float32)
    w_up = torch.empty((5, n), device=dev, dtype=torch.float32)
    alpha = torch.empty((5, n), device=dev, dtype=torch.float32)
    has_org = 1 if f_org_soil is not None else 0
    has_tex = 2 if (soil_sand is not None and soil_clay is not None) else 0
    w_liq_flat = w_liq_soil.reshape(5, n).contiguous()
    f_org_buf = f_org_soil.reshape(5, n).contiguous() if f_org_soil is not None else w_liq_flat
    if has_tex:
        assert soil_sand is not None and soil_clay is not None
        tex_buf = torch.cat([soil_sand.reshape(5, n).contiguous(), soil_clay.reshape(5, n).contiguous()], dim=0).contiguous()
    else:
        tex_buf = w_liq_flat
    lib.root_zone_water_5layer_col(
        w_liq_flat,
        s_root_cap.reshape(n).contiguous(),
        c_buf, w_avail, w_up, alpha, [n, has_org | has_tex, 0, 0], f_org_buf, tex_buf,
        threads=n,
    )
    return w_avail.view(col_shape), w_up.view((5,) + col_shape), alpha.view((5,) + col_shape)


def run_soil_hydro_5layer_metal(
    lib: Any,
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    rain_thru: torch.Tensor,
    melt_tot: torch.Tensor,
    e_soil: torch.Tensor,
    e_trans: torch.Tensor,
    dew_ground: torch.Tensor,
    s_root_cap: torch.Tensor,
    is_ice: torch.Tensor,
    consts: list[float],
    dt: float,
    w_aquifer_mm: torch.Tensor | None = None,
    f_org_soil: torch.Tensor | None = None,
    return_aquifer: bool = False,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute 5-layer implicit Richards soil hydrology + excess/deficit cascades in 1 GPU kernel."""
    col_shape = w_liq.shape[1:]
    n = int(rain_thru.numel())
    dev = w_liq.device
    c_buf = _get_const_buf(dev, "soil_hyd5", consts)
    w_liq_out = torch.empty((5, n), device=dev, dtype=torch.float32)
    sfc_ro = torch.empty((n,), device=dev, dtype=torch.float32)
    sub_ro = torch.empty((n,), device=dev, dtype=torch.float32)
    has_aq = 1 if w_aquifer_mm is not None else 0
    has_org = 2 if f_org_soil is not None else 0
    has_tex = 4 if (soil_sand is not None and soil_clay is not None) else 0
    w_liq_flat = w_liq.reshape(5, n).contiguous()
    w_aq_buf = w_aquifer_mm.reshape(n).contiguous() if w_aquifer_mm is not None else rain_thru.reshape(n).contiguous()
    f_org_buf = f_org_soil.reshape(5, n).contiguous() if f_org_soil is not None else w_liq_flat
    if has_tex:
        assert soil_sand is not None and soil_clay is not None
        tex_buf = torch.cat([soil_sand.reshape(5, n).contiguous(), soil_clay.reshape(5, n).contiguous()], dim=0).contiguous()
    else:
        tex_buf = w_liq_flat
    w_aq_out = torch.empty((n,), device=dev, dtype=torch.float32) if has_aq else sfc_ro
    from aoba import surface as _sfc

    lib.soil_hydro_5layer_col(
        w_liq_flat,
        w_ice.reshape(5, n).contiguous(),
        rain_thru.reshape(n).contiguous(),
        melt_tot.reshape(n).contiguous(),
        e_soil.reshape(n).contiguous(),
        e_trans.reshape(n).contiguous(),
        dew_ground.reshape(n).contiguous(),
        s_root_cap.reshape(n).contiguous(),
        is_ice.reshape(n).to(torch.float32).contiguous(),
        c_buf, w_liq_out, sfc_ro, sub_ro,
        [n, has_aq | has_org | has_tex, 0, 0], [float(dt), float(_sfc.W_AQUIFER_MAX_MM), float(_sfc.TAU_BASEFLOW_S), 0.85],
        w_aq_buf, f_org_buf, w_aq_out, tex_buf,
        threads=n,
    )
    res = (w_liq_out.view((5,) + col_shape), sfc_ro.view(col_shape), sub_ro.view(col_shape))
    if return_aquifer:
        aq_res = w_aq_out.view(col_shape) if has_aq else torch.zeros(col_shape, device=dev, dtype=torch.float32)
        return res + (aq_res,)
    return res


def run_soil_thermo_5layer_metal(
    lib: Any,
    t_soil: torch.Tensor,
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    g_ground_down: torch.Tensor,
    consts: list[float],
    dt: float,
    t_soil_deep: torch.Tensor | None = None,
    f_org_soil: torch.Tensor | None = None,
    return_deep: bool = False,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute 5-layer enthalpy-conserving freeze-thaw & implicit Fourier soil heat conduction in 1 GPU kernel."""
    col_shape = t_soil.shape[1:]
    n = int(g_ground_down.numel())
    dev = t_soil.device
    c_buf = _get_const_buf(dev, "soil_thm5", consts)
    t_out = torch.empty((5, n), device=dev, dtype=torch.float32)
    wl_out = torch.empty((5, n), device=dev, dtype=torch.float32)
    wi_out = torch.empty((5, n), device=dev, dtype=torch.float32)
    has_deep = 1 if t_soil_deep is not None else 0
    has_org = 2 if f_org_soil is not None else 0
    has_tex = 4 if (soil_sand is not None and soil_clay is not None) else 0
    t_flat = t_soil.reshape(5, n).contiguous()
    t_deep_buf = t_soil_deep.reshape(n).contiguous() if t_soil_deep is not None else g_ground_down.reshape(n).contiguous()
    f_org_buf = f_org_soil.reshape(5, n).contiguous() if f_org_soil is not None else t_flat
    if has_tex:
        assert soil_sand is not None and soil_clay is not None
        tex_buf = torch.cat([soil_sand.reshape(5, n).contiguous(), soil_clay.reshape(5, n).contiguous()], dim=0).contiguous()
    else:
        tex_buf = t_flat
    t_deep_out = torch.empty((n,), device=dev, dtype=torch.float32) if has_deep else t_out[4]
    lib.soil_thermo_5layer_col(
        t_flat,
        w_liq.reshape(5, n).contiguous(),
        w_ice.reshape(5, n).contiguous(),
        g_ground_down.reshape(n).contiguous(),
        c_buf, t_out, wl_out, wi_out,
        [n, has_deep | has_org | has_tex, 0, 0], [float(dt), 5.0, 2.0e6 * 5.0, 2.5],
        t_deep_buf, f_org_buf, t_deep_out, tex_buf,
        threads=n,
    )
    res = (t_out.view((5,) + col_shape), wl_out.view((5,) + col_shape), wi_out.view((5,) + col_shape))
    if return_deep:
        td_res = t_deep_out.view(col_shape) if has_deep else t_out[4].view(col_shape)
        return res + (td_res,)
    return res


def run_surface_ocean_pre_transfer_metal(
    lib: Any,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    u_star_ocean: torch.Tensor,
    f_ice: torch.Tensor,
    t_ocean_ml: torch.Tensor,
    t_seaice: torch.Tensor,
    consts: list[float],
) -> tuple[torch.Tensor, ...]:
    """Execute ocean/sea-ice meteorology, Miller roughness & surface qsat/theta_vsfc in 1 GPU kernel."""
    n = int(temp_1.numel())
    dev = temp_1.device
    c_buf = _get_const_buf(dev, "sfc_opre", consts)
    out12 = torch.empty((12, n), device=dev, dtype=torch.float32)
    lib.surface_ocean_pre_transfer_elem(
        temp_1.contiguous(), qv_1.contiguous(), pres_1.contiguous(), pres_sfc.contiguous(),
        u_star_ocean.contiguous(), f_ice.contiguous(), t_ocean_ml.contiguous(), t_seaice.contiguous(),
        c_buf, out12, [n, 0, 0, 0],
        threads=n,
    )
    return out12.unbind(dim=0)


def run_conv_cmt_metal(
    lib: Any,
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_conv_diag: torch.Tensor,
    precip_tot: torch.Tensor,
    z_c: torch.Tensor,
    z_w: torch.Tensor,
    dz_c: torch.Tensor,
    exner: torch.Tensor,
    dt: float,
    *,
    c_pg: float = 0.55,
    l_cmt_max: float = 3500.0,
    km_max: float = 200.0,
    rv_over_rd: float = 1.607793,
    cp_d: float = 1004.64,
    return_km: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Execute fused isotropic convective momentum transport (`conv_cmt_col`) in 1 GPU kernel."""
    nz, nc = int(rho_d.shape[0]), int(rho_d.shape[1])
    dev = rho_d.device
    z_is_1d = (z_c.ndim == 1) or (int(z_c.shape[1]) == 1 and nc > 1)
    flags = (1 if return_km else 0) | (2 if z_is_1d else 0)
    zc_in = z_c.reshape(nz, 1 if z_is_1d else nc).contiguous()
    zw_in = z_w.reshape(nz + 1, 1 if z_is_1d else nc).contiguous()
    dz_in = dz_c.reshape(nz, 1 if z_is_1d else nc).contiguous()

    u_out = torch.empty((nz, nc), device=dev, dtype=torch.float32)
    v_out = torch.empty((nz, nc), device=dev, dtype=torch.float32)
    dth_out = torch.empty((nz, nc), device=dev, dtype=torch.float32)
    km_out = torch.empty((max(nz - 1, 1), nc), device=dev, dtype=torch.float32) if return_km else dth_out

    from aoba.autotune import launch_1d_tuned

    t_cmt, gs_cmt = launch_1d_tuned(nc, "conv_cmt_col", 128, dev)
    lib.conv_cmt_col(
        rho_d.contiguous(), u.contiguous(), v.contiguous(), theta_m.contiguous(),
        q_v.contiguous(), q_c.contiguous(), q_i.contiguous(), q_conv_diag.contiguous(),
        precip_tot.reshape(nc).contiguous(), zc_in, zw_in, dz_in, exner.contiguous(),
        u_out, v_out, dth_out, km_out,
        [nz, nc, flags, 0],
        [float(dt), float(c_pg), float(l_cmt_max), float(km_max)],
        [float(rv_over_rd), float(cp_d), 0.0, 0.0],
        threads=t_cmt,
        group_size=gs_cmt,
    )
    return u_out, v_out, dth_out, (km_out if return_km else None)


_POOL_DUMMY_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _get_pool_dummy(dev: torch.device) -> torch.Tensor:
    key = (dev.type, resolve_device_index(dev))
    d = _POOL_DUMMY_CACHE.get(key)
    if d is None:
        d = torch.zeros(1, device=dev, dtype=torch.float32)
        _cache_put(_POOL_DUMMY_CACHE, key, d)
    return d


def run_crm_pool_reanchor_pre_metal(
    lib: Any,
    sub_crm: Any,
    rho_h: torch.Tensor,
    thm_h: torch.Tensor,
    qv_h: torch.Tensor,
    qc_h: torch.Tensor,
    qi_h: torch.Tensor,
    u_h: torch.Tensor,
    v_h: torch.Tensor,
    dthm_ls: torch.Tensor,
    dqn_ls: torch.Tensor,
    alpha_nudg: float,
    dt: float,
    k_top_crm: int | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Fused in-place shadow-pool reanchor + host lock + pre-CRM `[8, nz, n_pool]` means."""
    dev = sub_crm.rho_d.device
    if dev.type not in ("mps", "cuda"):
        return None
    nz, n_pool, ny, nx = sub_crm.rho_d.shape
    stride_c = ny * nx
    if stride_c < 2 or stride_c > 2048 or nz < 1 or n_pool < 1:
        return None
    core = (
        sub_crm.rho_d, sub_crm.theta_m, sub_crm.q_v, sub_crm.q_c, sub_crm.q_i,
        sub_crm.q_n, sub_crm.q_p, sub_crm.u, sub_crm.v, sub_crm.w, sub_crm.qke,
    )
    if any((t.dtype != torch.float32 or not t.is_contiguous()) for t in core):
        return None

    flags = 0
    dummy = _get_pool_dummy(dev)
    q_r = getattr(sub_crm, "q_r", None)
    q_s = getattr(sub_crm, "q_s", None)
    q_g = getattr(sub_crm, "q_g", None)
    if q_r is not None and q_s is not None and q_g is not None:
        if any((t.dtype != torch.float32 or not t.is_contiguous()) for t in (q_r, q_s, q_g)):
            return None
        flags |= 1
    else:
        q_r = q_s = q_g = dummy

    n_c = getattr(sub_crm, "n_c", None)
    if n_c is not None:
        if n_c.dtype != torch.float32 or not n_c.is_contiguous():
            return None
        flags |= 2
    else:
        n_c = dummy

    n_i = getattr(sub_crm, "n_i", None)
    if n_i is not None:
        if n_i.dtype != torch.float32 or not n_i.is_contiguous():
            return None
        flags |= 4
    else:
        n_i = dummy

    kt = int(k_top_crm) if (k_top_crm is not None and 0 < int(k_top_crm) < nz) else 0
    pre_means_out = torch.empty((8, nz, n_pool), device=dev, dtype=torch.float32)
    bdim = stride_c if stride_c <= 256 else (256 if stride_c <= 1024 else 512)
    lib.crm_pool_reanchor_pre_tg(
        *core,
        q_r, q_s, q_g, n_c, n_i,
        rho_h.contiguous(), thm_h.contiguous(), qv_h.contiguous(), qc_h.contiguous(), qi_h.contiguous(),
        u_h.contiguous(), v_h.contiguous(), dthm_ls.contiguous(), dqn_ls.contiguous(),
        pre_means_out,
        [nz, n_pool, stride_c, (flags << 16) | kt],
        [float(alpha_nudg), float(dt), 0.0, 0.0],
        threads=(nz * n_pool * bdim,),
        group_size=(bdim,),
    )
    return pre_means_out.unbind(dim=0)


def run_crm_pool_sanitize_post_metal(
    lib: Any,
    sub_crm: Any,
    thm_fb: torch.Tensor,
    qn_fb: torch.Tensor,
    qp_fb: torch.Tensor,
    qv_fb: torch.Tensor,
    qc_fb: torch.Tensor,
    qi_fb: torch.Tensor,
    u_fb: torch.Tensor,
    v_fb: torch.Tensor,
    rain_col: torch.Tensor,
    snow_col: torch.Tensor,
    rain_sub: torch.Tensor | None,
    snow_sub: torch.Tensor | None,
    *,
    rho_fb: torch.Tensor | None = None,
    return_ok: bool = False,
) -> tuple[Any, ...] | None:
    """Fused post-CRM finiteness check, fallback restoration, precip sanitization, and `[10, nz, n_pool]` means."""
    dev = sub_crm.rho_d.device
    if dev.type not in ("mps", "cuda"):
        return None
    nz, n_pool, ny, nx = sub_crm.rho_d.shape
    stride_c = ny * nx
    if stride_c < 2 or nz < 1 or n_pool < 1:
        return None
    state_t = (
        sub_crm.rho_d, sub_crm.theta_m, sub_crm.q_n, sub_crm.q_p, sub_crm.q_v,
        sub_crm.q_c, sub_crm.q_i, sub_crm.u, sub_crm.v, sub_crm.w,
    )
    if any((t.dtype != torch.float32 or not t.is_contiguous()) for t in state_t):
        return None

    dummy = _get_pool_dummy(dev)
    has_sub = (rain_sub is not None and snow_sub is not None)
    rain_in_s = rain_sub.contiguous() if rain_sub is not None else dummy
    snow_in_s = snow_sub.contiguous() if snow_sub is not None else dummy
    ok_kz = torch.empty((nz * n_pool,), device=dev, dtype=torch.uint8)
    ok_buf = torch.empty((n_pool,), device=dev, dtype=torch.uint8)
    rain_c_out = torch.empty((n_pool,), device=dev, dtype=torch.float32)
    snow_c_out = torch.empty((n_pool,), device=dev, dtype=torch.float32)
    rain_s_out = torch.empty((n_pool, ny, nx), device=dev, dtype=torch.float32) if has_sub else dummy
    snow_s_out = torch.empty((n_pool, ny, nx), device=dev, dtype=torch.float32) if has_sub else dummy
    post_means_out = torch.empty((10, nz, n_pool), device=dev, dtype=torch.float32)

    bdim = stride_c if stride_c <= 256 else 256
    rain_col_c = rain_col.contiguous()
    snow_col_c = snow_col.contiguous()
    rho_fb_c = (
        rho_fb.contiguous()
        if rho_fb is not None
        else torch.clamp(torch.nan_to_num(sub_crm.rho_d, nan=1.0, posinf=1.0, neginf=1.0).mean(dim=(-2, -1)), min=1.0e-6).contiguous()
    )
    lib.crm_pool_check_finite_kz_tg(
        sub_crm.rho_d, sub_crm.theta_m, sub_crm.q_n, sub_crm.q_p, sub_crm.q_c, sub_crm.q_i,
        sub_crm.u, sub_crm.v, sub_crm.w,
        rain_col_c, snow_col_c, ok_kz,
        [nz, n_pool, stride_c, 0],
        threads=(nz * n_pool * bdim,),
        group_size=(bdim,),
    )
    lib.crm_pool_finalize_finite_tg(
        ok_kz, rain_col_c, snow_col_c, rain_in_s, snow_in_s,
        ok_buf, rain_c_out, snow_c_out, rain_s_out, snow_s_out,
        [nz, n_pool, stride_c, 1 if has_sub else 0],
        threads=(n_pool * bdim,),
        group_size=(bdim,),
    )
    lib.crm_pool_post_apply_mean_tg(
        sub_crm.rho_d, sub_crm.theta_m, sub_crm.q_n, sub_crm.q_p, sub_crm.q_v,
        sub_crm.q_c, sub_crm.q_i, sub_crm.u, sub_crm.v, sub_crm.w,
        rho_fb_c, thm_fb.contiguous(), qn_fb.contiguous(), qp_fb.contiguous(), qv_fb.contiguous(),
        qc_fb.contiguous(), qi_fb.contiguous(), u_fb.contiguous(), v_fb.contiguous(),
        ok_buf, post_means_out,
        [nz, n_pool, stride_c, 0],
        threads=(nz * n_pool * bdim,),
        group_size=(bdim,),
    )
    ok_1d = ok_buf != 0
    ok_4d = ok_1d.view(1, n_pool, 1, 1)
    qke_t = getattr(sub_crm, "qke", None)
    if isinstance(qke_t, torch.Tensor):
        sub_crm.qke = torch.where(
            ok_4d,
            torch.clamp(torch.nan_to_num(qke_t, nan=0.0, posinf=0.0, neginf=0.0), min=0.0),
            torch.zeros_like(qke_t),
        )
    qr_t = getattr(sub_crm, "q_r", None)
    qs_t = getattr(sub_crm, "q_s", None)
    qg_t = getattr(sub_crm, "q_g", None)
    if isinstance(qr_t, torch.Tensor) and isinstance(qs_t, torch.Tensor) and isinstance(qg_t, torch.Tensor):
        warm_fb = (thm_fb > 273.15).to(qp_fb.dtype).unsqueeze(-1).unsqueeze(-1)
        qp_fb_4d = torch.clamp(qp_fb, min=0.0).unsqueeze(-1).unsqueeze(-1)
        sub_crm.q_r = torch.where(
            ok_4d, torch.clamp(torch.nan_to_num(qr_t, nan=0.0, posinf=0.0, neginf=0.0), min=0.0), qp_fb_4d * warm_fb
        )
        sub_crm.q_s = torch.where(
            ok_4d, torch.clamp(torch.nan_to_num(qs_t, nan=0.0, posinf=0.0, neginf=0.0), min=0.0), qp_fb_4d * (1.0 - warm_fb)
        )
        sub_crm.q_g = torch.where(
            ok_4d, torch.clamp(torch.nan_to_num(qg_t, nan=0.0, posinf=0.0, neginf=0.0), min=0.0), torch.zeros_like(qg_t)
        )
    for _na in ("n_c", "n_i", "n_r", "n_s", "n_g"):
        _nt = getattr(sub_crm, _na, None)
        if isinstance(_nt, torch.Tensor):
            _cap_n = 1.0e10 if _na == "n_c" else 1.0e9
            if _na == "n_c":
                _n_fb = torch.clamp(qc_fb.unsqueeze(-1).unsqueeze(-1) / 4.712389e-11, 0.0, _cap_n)
            elif _na == "n_i":
                _n_fb = torch.clamp(qi_fb.unsqueeze(-1).unsqueeze(-1) / 2.379249e-9, 0.0, _cap_n)
            else:
                _n_fb = torch.zeros_like(_nt)
            setattr(
                sub_crm,
                _na,
                torch.where(
                    ok_4d,
                    torch.clamp(torch.nan_to_num(_nt, nan=0.0, posinf=_cap_n, neginf=0.0), 0.0, _cap_n),
                    _n_fb,
                ),
            )
    if return_ok:
        return (
            rain_c_out,
            snow_c_out,
            (rain_s_out if has_sub else None),
            (snow_s_out if has_sub else None),
            post_means_out.unbind(dim=0),
            ok_1d,
        )
    return (
        rain_c_out,
        snow_c_out,
        (rain_s_out if has_sub else None),
        (snow_s_out if has_sub else None),
        post_means_out.unbind(dim=0),
    )


def run_crm_post_dyn_pre_mynn_metal(
    lib: Any,
    rho_d: torch.Tensor,
    Thm_cur: torch.Tensor,
    u_stag_in: torch.Tensor,
    v_stag_in: torch.Tensor,
    q_n: torch.Tensor,
    q_c_in: torch.Tensor,
    q_i_in: torch.Tensor,
    u_gal_shift: torch.Tensor | None,
    v_gal_shift: torch.Tensor | None,
    *,
    want_mynn: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Fused Galilean de-shift, `theta_m = Thm/rho`, hydrometeor clip, and MYNN wind centering."""
    nz, n_col, ny, nx = rho_d.shape
    dev = rho_d.device
    tot = nz * n_col * ny * nx
    dummy = _get_pool_dummy(dev)
    has_u = u_gal_shift is not None
    has_v = v_gal_shift is not None
    ug_c = u_gal_shift.reshape(n_col).contiguous() if u_gal_shift is not None else dummy
    vg_c = v_gal_shift.reshape(n_col).contiguous() if v_gal_shift is not None else dummy
    flags = (1 if has_u else 0) | (2 if has_v else 0) | (4 if want_mynn else 0)

    out_thm = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    out_qc = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    out_qi = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    out_qv = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    out_u = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    out_v = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    out_um = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32) if want_mynn else out_u
    out_vm = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32) if want_mynn else out_v

    from aoba.autotune import launch_1d_tuned

    thr, gs = launch_1d_tuned(tot, "crm_post_dyn_pre_mynn", 256, dev)
    lib.crm_post_dyn_pre_mynn(
        rho_d.contiguous(), Thm_cur.contiguous(), u_stag_in.contiguous(), v_stag_in.contiguous(),
        q_n.contiguous(), q_c_in.contiguous(), q_i_in.contiguous(), ug_c, vg_c,
        out_thm, out_qc, out_qi, out_qv, out_u, out_v, out_um, out_vm,
        [nz, n_col, ny, nx], [flags, 0, 0, 0],
        threads=thr, group_size=gs,
    )
    return out_thm, out_qc, out_qi, out_qv, out_u, out_v, out_um, out_vm


def run_crm_post_mynn_pre_mp_metal(
    lib: Any,
    u_f: torch.Tensor,
    v_f: torch.Tensor,
    u_mynn_in: torch.Tensor,
    v_mynn_in: torch.Tensor,
    u_stag_in: torch.Tensor,
    v_stag_in: torch.Tensor,
    w_stag: torch.Tensor,
    qke: torch.Tensor,
    *,
    do_uv_upd: bool = True,
    want_weff: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-MYNN staggered wind re-centering and microphysics `w_eff` calculation."""
    nz, n_col, ny, nx = u_stag_in.shape
    dev = u_stag_in.device
    tot = nz * n_col * ny * nx
    flags = (1 if do_uv_upd else 0) | (2 if want_weff else 0)

    out_u = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32) if do_uv_upd else u_stag_in
    out_v = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32) if do_uv_upd else v_stag_in
    out_weff = torch.empty((nz, n_col, ny, nx), device=dev, dtype=torch.float32) if want_weff else out_u

    from aoba.autotune import launch_1d_tuned

    thr, gs = launch_1d_tuned(tot, "crm_post_mynn_pre_mp", 256, dev)
    lib.crm_post_mynn_pre_mp(
        u_f.reshape(nz, n_col, ny, nx).contiguous(),
        v_f.reshape(nz, n_col, ny, nx).contiguous(),
        u_mynn_in.reshape(nz, n_col, ny, nx).contiguous(),
        v_mynn_in.reshape(nz, n_col, ny, nx).contiguous(),
        u_stag_in.contiguous(),
        v_stag_in.contiguous(),
        w_stag.contiguous(),
        qke.contiguous(),
        out_u, out_v, out_weff,
        [nz, n_col, ny, nx], [flags, 0, 0, 0],
        threads=thr, group_size=gs,
    )
    return out_u, out_v, out_weff
