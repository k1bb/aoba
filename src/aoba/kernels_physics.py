"""Extra Metal shaders and wrappers for AOBA host/physics acceleration (SCVT FCT, Dust, GWD, Surface, Radiation)."""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from aoba import constants as C
from aoba.runtime import (
    clear_cuda_graph_cache,
    is_in_cuda_graph_capture_or_prep,
    resolve_device_index,
    should_pin_gpu_workspace,
)


_SCVT_FCT_WS_CACHE: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}


def _cache_put(cache: dict[tuple[Any, ...], Any], key: tuple[Any, ...], val: Any, limit: int = 128) -> None:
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


PHYSICS_METAL_SHADER_SRC: str = r"""
// =========================================================================
// 12. Batched SCVT Voronoi Zalesak FCT Advection Kernels (Zero-Edge-Buffer)
// =========================================================================
// Eliminates O(B*nz*N_edges) fl_h and ah intermediate buffers via exact
// algebraic flux identities on Voronoi edges:
//   div_w[c,d] * fl_h[e] = max(u_out, 0)*q[c] + min(u_out, 0)*q[nb], u_out = div_w*uh
//   div_w[c,d] * ah[e]   = 0.5 * |div_w| * |uh| * (q[nb] - q[c])
// Preserves telescoping edge-pair mass conservation identically while cutting
// DRAM traffic by >2.5x and VRAM by ~880 MB at AG6z64 (B=14).

kernel void scvt_fct_thomas_prep(
    device const float* m_new   [[buffer(0)]],   // [nz, N_cells]
    device const float* om_z    [[buffer(1)]],   // [nz+1, N_cells]
    device float4* td_p         [[buffer(2)]],   // [nz, N_cells]: (a_k, c_star, inv_den, 0)
    constant ulong4& u_dim      [[buffer(3)]],   // [1, nz, N_cells, 0]
    constant float& dt          [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    ulong nz_u = ulong(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    ulong c_u = ulong(gid);
    uint nz = uint(nz_u);
    if (c_u >= nc_u || nz < 1u) return;

    float c_prev = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        ulong loc = ulong(k) * nc_u + c_u;
        float w_dn = (k > 0u) ? om_z[loc] : 0.0f;
        float w_up = (k + 1u < nz) ? om_z[loc + nc_u] : 0.0f;
        float a_k = (k > 0u) ? (-dt * max(w_dn, 0.0f)) : 0.0f;
        float c_k = (k + 1u < nz) ? (dt * min(w_up, 0.0f)) : 0.0f;
        float b_k = max(m_new[loc], 1.0e-5f) + dt * (max(w_up, 0.0f) - min(w_dn, 0.0f));
        float den = (k == 0u) ? b_k : (b_k - a_k * c_prev);
        float inv_den = 1.0f / max(den, 1.0e-20f);
        c_prev = (k + 1u < nz) ? (c_k * inv_den) : 0.0f;
        td_p[loc] = float4(a_k, c_prev, inv_den, 0.0f);
    }
}

#define AOBA_SCVT_FCT_CELL_TD_BODY(MAX_NZ) \
    uint B_i = uint(u_dim.x); \
    uint nz = uint(u_dim.y); \
    uint nc = uint(u_dim.z); \
    uint tid = gid & 127u; \
    uint tb = gid >> 7u; \
    uint c_tile = tb / B_i; \
    uint b_i = tb - c_tile * B_i; \
    uint c_i = (c_tile << 7u) + tid; \
    if (c_i >= nc || b_i >= B_i || nz < 1u || nz > (MAX_NZ)) return; \
    ulong b_u = ulong(b_i); \
    ulong c_u = ulong(c_i); \
    ulong nz_u = ulong(nz); \
    ulong nc_u = ulong(nc); \
    ulong ne_u = ulong(u_dim.w); \
    ulong c6 = c_u * 6ul; \
    ulong vol = nz_u * nc_u; \
    ulong q_b_base = b_u * vol; \
    ulong az_base = b_u * (nz_u + 1ul) * nc_u; \
    uint e_i[6]; \
    uint nb_i[6]; \
    float dw[6]; \
    for (uint d = 0u; d < 6u; ++d) { \
        e_i[d] = uint(eoc[c6 + d]); \
        nb_i[d] = uint(nb_idx[c6 + d]); \
        dw[d] = div_w[c6 + d]; \
    } \
    az_out[az_base + c_u] = 0.0f; \
    az_out[az_base + nz_u * nc_u + c_u] = 0.0f; \
    float q_km1 = 0.0f; \
    float q0 = q[q_b_base + c_u]; \
    float q_kp1 = (nz > 1u) ? q[q_b_base + nc_u + c_u] : q0; \
    float q_kp2 = (nz > 2u) ? q[q_b_base + 2ul * nc_u + c_u] : q_kp1; \
    float d_prev = 0.0f; \
    for (uint k = 0u; k < nz; ++k) { \
        ulong loc = ulong(k) * nc_u + c_u; \
        ulong qbase = q_b_base + ulong(k) * nc_u; \
        ulong ebase = ulong(k) * ne_u; \
        float div_fl_h = 0.0f; \
        for (uint d = 0u; d < 6u; ++d) { \
            float dw_d = dw[d]; \
            if (dw_d != 0.0f) { \
                float u_out = dw_d * uh[ebase + ulong(e_i[d])]; \
                float q_nb = q[qbase + ulong(nb_i[d])]; \
                div_fl_h += max(u_out, 0.0f) * q0 + min(u_out, 0.0f) * q_nb; \
            } \
        } \
        if (k + 1u < nz) { \
            uint m = k + 1u; \
            float w_m = om_z[ulong(m) * nc_u + c_u]; \
            float fh_up; \
            if (nz >= 4u && m >= 2u && m <= nz - 2u) { \
                fh_up = w_m * ((-q_km1 + 7.0f * q0 + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f)); \
            } else { \
                fh_up = w_m * (0.5f * (q0 + q_kp1)); \
            } \
            az_out[az_base + ulong(m) * nc_u + c_u] = fh_up; \
        } \
        float rhs_k = max(m_old[loc] * q0 - dt * div_fl_h, 0.0f); \
        float4 td = td_p[loc]; \
        d_prev = (k == 0u) ? (rhs_k * td.z) : ((rhs_k - td.x * d_prev) * td.z); \
        q_td[q_b_base + loc] = d_prev; \
        q_km1 = q0; \
        q0 = q_kp1; \
        q_kp1 = q_kp2; \
        q_kp2 = (k + 3u < nz) ? q[q_b_base + ulong(k + 3u) * nc_u + c_u] : q_kp1; \
    } \
    float q_next = 0.0f; \
    for (int ki = int(nz) - 1; ki >= 0; --ki) { \
        uint k = uint(ki); \
        float q_above = q_next; \
        ulong loc = ulong(k) * nc_u + c_u; \
        float d_k = q_td[q_b_base + loc]; \
        float sol = (ki == int(nz) - 1) ? d_k : (d_k - td_p[loc].y * q_next); \
        q_next = max(sol, 0.0f); \
        q_td[q_b_base + loc] = q_next; \
        if (k + 1u < nz) { \
            uint m = k + 1u; \
            float w_m = om_z[ulong(m) * nc_u + c_u]; \
            float fl_impl = max(w_m, 0.0f) * q_next + min(w_m, 0.0f) * q_above; \
            az_out[az_base + ulong(m) * nc_u + c_u] -= fl_impl; \
        } \
    }

kernel void scvt_fct_cell_td(
    device const int* eoc       [[buffer(0)]],   // [N_cells, 6]
    device const int* nb_idx    [[buffer(1)]],   // [N_cells, 6]
    device const float* div_w   [[buffer(2)]],   // [N_cells, 6]
    device const float* q       [[buffer(3)]],   // [B, nz, N_cells]
    device const float* m_old   [[buffer(4)]],   // [nz, N_cells]
    device const float4* td_p   [[buffer(5)]],   // [nz, N_cells]: (a_k, c_star, inv_den, 0)
    device const float* uh      [[buffer(6)]],   // [nz, N_edges]
    device const float* om_z    [[buffer(7)]],   // [nz+1, N_cells]
    device float* q_td          [[buffer(8)]],   // [B, nz, N_cells]
    device float* az_out        [[buffer(9)]],   // [B, nz+1, N_cells]
    constant ulong4& u_dim      [[buffer(10)]],  // [B, nz, N_cells, N_edges]
    constant float& dt          [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    AOBA_SCVT_FCT_CELL_TD_BODY(64u)
}

kernel void scvt_fct_cell_td_128(
    device const int* eoc       [[buffer(0)]],   // [N_cells, 6]
    device const int* nb_idx    [[buffer(1)]],   // [N_cells, 6]
    device const float* div_w   [[buffer(2)]],   // [N_cells, 6]
    device const float* q       [[buffer(3)]],   // [B, nz, N_cells]
    device const float* m_old   [[buffer(4)]],   // [nz, N_cells]
    device const float4* td_p   [[buffer(5)]],   // [nz, N_cells]: (a_k, c_star, inv_den, 0)
    device const float* uh      [[buffer(6)]],   // [nz, N_edges]
    device const float* om_z    [[buffer(7)]],   // [nz+1, N_cells]
    device float* q_td          [[buffer(8)]],   // [B, nz, N_cells]
    device float* az_out        [[buffer(9)]],   // [B, nz+1, N_cells]
    constant ulong4& u_dim      [[buffer(10)]],  // [B, nz, N_cells, N_edges]
    constant float& dt          [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    AOBA_SCVT_FCT_CELL_TD_BODY(128u)
}

kernel void scvt_fct_cell_td_tz8(
    device const int* eoc       [[buffer(0)]],   // [N_cells, 6]
    device const int* nb_idx    [[buffer(1)]],   // [N_cells, 6]
    device const float* div_w   [[buffer(2)]],   // [N_cells, 6]
    device const float* q       [[buffer(3)]],   // [B, nz, N_cells]
    device const float* m_old   [[buffer(4)]],   // [nz, N_cells]
    device const float4* td_p   [[buffer(5)]],   // [nz, N_cells]: (a_k, c_star, inv_den, 0)
    device const float* uh      [[buffer(6)]],   // [nz, N_edges]
    device const float* om_z    [[buffer(7)]],   // [nz+1, N_cells]
    device float* q_td          [[buffer(8)]],   // [B, nz, N_cells]
    device float* az_out        [[buffer(9)]],   // [B, nz+1, N_cells]
    constant ulong4& u_dim      [[buffer(10)]],  // [B, nz, N_cells, N_edges]
    constant float& dt          [[buffer(11)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint B_i = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    if (nz < 1u || nz > 64u || B_i == 0u || nc == 0u) return;

    uint tx = ltid & 31u;
    uint lz = ltid >> 5u;
    ulong cb = ulong(tg_id) * 32ul + ulong(tx);
    bool active = (cb < ulong(B_i) * ulong(nc));

    ulong b_u = active ? (cb / ulong(nc)) : 0ul;
    ulong c_u = active ? (cb - b_u * ulong(nc)) : 0ul;
    ulong nz_u = ulong(nz);
    ulong nc_u = ulong(nc);
    ulong ne_u = ulong(u_dim.w);
    ulong c6 = c_u * 6ul;
    ulong vol = nz_u * nc_u;
    ulong q_b_base = b_u * vol;
    ulong az_base = b_u * (nz_u + 1ul) * nc_u;

    uint e_i[6];
    uint nb_i[6];
    float dw[6];
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        if (active) {
            e_i[d] = uint(eoc[c6 + d]);
            nb_i[d] = uint(nb_idx[c6 + d]);
            dw[d] = div_w[c6 + d];
        } else {
            e_i[d] = 0u;
            nb_i[d] = 0u;
            dw[d] = 0.0f;
        }
    }

    uint S = (nz + 7u) >> 3u;
    uint k0 = lz * S;
    uint k1 = min(nz, k0 + S);

    float alpha_r[8];
    float beta_r[8];
    float gamma_r[8];
    float rhs_r[8];
    float fh_up_r[8];
    float om_up_r[8];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        alpha_r[s] = 0.0f;
        beta_r[s] = 1.0f;
        gamma_r[s] = 1.0f;
        rhs_r[s] = 0.0f;
        fh_up_r[s] = 0.0f;
        om_up_r[s] = 0.0f;
    }

    float q_km1 = 0.0f;
    float q0 = 0.0f;
    float q_kp1 = 0.0f;
    float q_kp2 = 0.0f;
    if (active && k0 < nz) {
        q_km1 = (k0 > 0u) ? q[q_b_base + ulong(k0 - 1u) * nc_u + c_u] : 0.0f;
        q0 = q[q_b_base + ulong(k0) * nc_u + c_u];
        q_kp1 = (k0 + 1u < nz) ? q[q_b_base + ulong(k0 + 1u) * nc_u + c_u] : q0;
        q_kp2 = (k0 + 2u < nz) ? q[q_b_base + ulong(k0 + 2u) * nc_u + c_u] : q_kp1;
    }

    uint has_q = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        uint k = k0 + s;
        if (active && k < k1) {
            ulong loc = ulong(k) * nc_u + c_u;
            ulong qbase = q_b_base + ulong(k) * nc_u;
            ulong ebase = ulong(k) * ne_u;
            float div_fl_h = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 6u; ++d) {
                float dw_d = dw[d];
                if (dw_d != 0.0f) {
                    float u_out = dw_d * uh[ebase + ulong(e_i[d])];
                    float q_nb = q[qbase + ulong(nb_i[d])];
                    div_fl_h += max(u_out, 0.0f) * q0 + min(u_out, 0.0f) * q_nb;
                }
            }
            float fh_up = 0.0f;
            float w_m = 0.0f;
            if (k + 1u < nz) {
                uint m = k + 1u;
                w_m = om_z[ulong(m) * nc_u + c_u];
                if (nz >= 4u && m >= 2u && m <= nz - 2u) {
                    fh_up = w_m * ((-q_km1 + 7.0f * q0 + 7.0f * q_kp1 - q_kp2) * (1.0f / 12.0f));
                } else {
                    fh_up = w_m * (0.5f * (q0 + q_kp1));
                }
            }
            fh_up_r[s] = fh_up;
            om_up_r[s] = w_m;

            float rhs_k = max(m_old[loc] * q0 - dt * div_fl_h, 0.0f);
            rhs_r[s] = rhs_k;
            if (q0 != 0.0f || rhs_k != 0.0f || q_km1 != 0.0f || q_kp1 != 0.0f || q_kp2 != 0.0f) {
                has_q = 1u;
            }

            q_km1 = q0;
            q0 = q_kp1;
            q_kp1 = q_kp2;
            q_kp2 = (k + 3u < nz) ? q[q_b_base + ulong(k + 3u) * nc_u + c_u] : q_kp1;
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
                ulong loc = ulong(k) * nc_u + c_u;
                float4 td = td_p[loc];
                alpha_r[s] = rhs_r[s] * td.z;
                beta_r[s] = (k > 0u) ? (-td.x * td.z) : 0.0f;
                gamma_r[s] = (k + 1u < nz) ? (-td.y) : 0.0f;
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
            az_out[az_base + c_u] = 0.0f;
            az_out[az_base + nz_u * nc_u + c_u] = 0.0f;
        }
        for (uint s = 0u; s < 8u; ++s) {
            uint k = k0 + s;
            if (k < k1) {
                q_td[q_b_base + ulong(k) * nc_u + c_u] = 0.0f;
                if (k + 1u < nz) {
                    az_out[az_base + ulong(k + 1u) * nc_u + c_u] = 0.0f;
                }
            }
        }
        return;
    }

    if (lz == 0u) {
        az_out[az_base + c_u] = 0.0f;
        az_out[az_base + nz_u * nc_u + c_u] = 0.0f;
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
            ulong loc = ulong(k) * nc_u + c_u;
            float q_cur_sol = max(fma(gamma_r[s], q_above, alpha_r[s]), 0.0f);
            q_td[q_b_base + loc] = q_cur_sol;
            if (k + 1u < nz) {
                float w_m = om_up_r[s];
                float fl_impl = max(w_m, 0.0f) * q_cur_sol + min(w_m, 0.0f) * q_above;
                az_out[az_base + ulong(k + 1u) * nc_u + c_u] = fh_up_r[s] - fl_impl;
            }
            q_above = q_cur_sol;
        }
    }
}

kernel void scvt_fct_bounds_ratios(
    device const int* eoc       [[buffer(0)]],   // [N_cells, 6]
    device const int* nb_idx    [[buffer(1)]],   // [N_cells, 6]
    device const float* div_w   [[buffer(2)]],   // [N_cells, 6]
    device const float* q       [[buffer(3)]],   // [B, nz, N_cells]
    device const float* q_td    [[buffer(4)]],   // [B, nz, N_cells]
    device const float* m_new   [[buffer(5)]],   // [nz, N_cells]
    device const float* uh      [[buffer(6)]],   // [nz, N_edges]
    device const float* az      [[buffer(7)]],   // [B, nz+1, N_cells]
    device uint* r_pm           [[buffer(8)]],   // [B, nz, N_cells]: packed u16x2 (r_plus, r_minus)
    constant ulong4& u_dim      [[buffer(9)]],   // [B, nz, N_cells, N_edges]
    constant float& dt          [[buffer(10)]],
    uint loc [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    if (loc >= nz * nc) return;

    uint k = loc / nc;
    uint c = loc - k * nc;
    ulong nz_u = ulong(nz);
    ulong nc_u = ulong(nc);
    ulong ne_u = ulong(u_dim.w);
    ulong vol = nz_u * nc_u;
    ulong k_u = ulong(k);
    ulong c_u = ulong(c);
    ulong loc_u = ulong(loc);
    ulong c6 = c_u * 6ul;
    ulong ebase = k_u * ne_u;

    uint nb[6];
    float h_coef[6];
    for (uint d = 0u; d < 6u; ++d) {
        nb[d] = uint(nb_idx[c6 + d]);
        float dw_d = div_w[c6 + d];
        h_coef[d] = (dw_d != 0.0f) ? (0.5f * fabs(dw_d) * fabs(uh[ebase + ulong(eoc[c6 + d])])) : 0.0f;
    }
    float m_safe = max(m_new[loc_u], 1.0e-5f);
    float eps = 1.0e-20f;
    ulong az_stride = (nz_u + 1ul) * nc_u;
    ulong az_loc = loc_u;

    for (ulong b_u = 0ul; b_u < B_u; ++b_u) {
        ulong idx = b_u * vol + loc_u;
        ulong qbase = b_u * vol + k_u * nc_u;

        float q0 = q[idx];
        float qtd0 = q_td[idx];
        float q_max = max(q0, qtd0);
        float q_min = min(q0, qtd0);

        float p_plus_h = 0.0f;
        float p_minus_h = 0.0f;
        for (uint d = 0u; d < 6u; ++d) {
            ulong nidx = qbase + ulong(nb[d]);
            float qn = q[nidx];
            float qtn = q_td[nidx];
            q_max = max(q_max, max(qn, qtn));
            q_min = min(q_min, min(qn, qtn));

            float oe = h_coef[d] * (qn - q0);
            p_plus_h  += max(-oe, 0.0f);
            p_minus_h += max(oe, 0.0f);
        }

        if (k > 0u) {
            q_max = max(q_max, max(q[idx - nc_u], q_td[idx - nc_u]));
            q_min = min(q_min, min(q[idx - nc_u], q_td[idx - nc_u]));
        }
        if (k + 1u < nz) {
            q_max = max(q_max, max(q[idx + nc_u], q_td[idx + nc_u]));
            q_min = min(q_min, min(q[idx + nc_u], q_td[idx + nc_u]));
        }

        ulong az_b = b_u * az_stride + az_loc;
        float az_dn = az[az_b];
        float az_up = az[az_b + nc_u];

        float p_plus = dt * (p_plus_h + max(az_dn, 0.0f) - min(az_up, 0.0f));
        float p_minus = dt * (p_minus_h + max(az_up, 0.0f) - min(az_dn, 0.0f));

        float q_plus = m_safe * max(q_max - qtd0, 0.0f);
        float q_minus = m_safe * max(qtd0 - q_min, 0.0f);

        float rp_v = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f;
        float rm_v = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;
        r_pm[idx] = pack_u16_2(rp_v, rm_v);
    }
}

kernel void scvt_fct_limit_apply(
    device const int* eoc       [[buffer(0)]],   // [N_cells, 6]
    device const int* nb_idx    [[buffer(1)]],   // [N_cells, 6]
    device const float* div_w   [[buffer(2)]],   // [N_cells, 6]
    device const float* q       [[buffer(3)]],   // [B, nz, N_cells]
    device const float* q_td    [[buffer(4)]],   // [B, nz, N_cells]
    device const float* m_new   [[buffer(5)]],   // [nz, N_cells]
    device const float* uh      [[buffer(6)]],   // [nz, N_edges]
    device const float* az      [[buffer(7)]],   // [B, nz+1, N_cells]
    device const uint* r_pm     [[buffer(8)]],   // [B, nz, N_cells]: packed u16x2 (r_plus, r_minus)
    device float* q_out         [[buffer(9)]],   // [B, nz, N_cells]
    constant ulong4& u_dim      [[buffer(10)]],  // [B, nz, N_cells, N_edges]
    constant float& dt          [[buffer(11)]],
    uint loc [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    if (loc >= nz * nc) return;

    uint k = loc / nc;
    uint c = loc - k * nc;
    ulong nz_u = ulong(nz);
    ulong nc_u = ulong(nc);
    ulong ne_u = ulong(u_dim.w);
    ulong vol = nz_u * nc_u;
    ulong k_u = ulong(k);
    ulong c_u = ulong(c);
    ulong loc_u = ulong(loc);
    ulong c6 = c_u * 6ul;
    ulong ebase = k_u * ne_u;

    uint nb[6];
    float h_coef[6];
    for (uint d = 0u; d < 6u; ++d) {
        nb[d] = uint(nb_idx[c6 + d]);
        float dw_d = div_w[c6 + d];
        h_coef[d] = (dw_d != 0.0f) ? (0.5f * fabs(dw_d) * fabs(uh[ebase + ulong(eoc[c6 + d])])) : 0.0f;
    }
    float dt_inv_m = dt / max(m_new[loc_u], 1.0e-5f);
    ulong az_stride = (nz_u + 1ul) * nc_u;
    ulong az_loc = loc_u;

    for (ulong b_u = 0ul; b_u < B_u; ++b_u) {
        ulong idx = b_u * vol + loc_u;
        ulong qbase = b_u * vol + k_u * nc_u;

        float q0 = q[idx];
        float2 rpm0 = unpack_u16_2(r_pm[idx]);

        float div_h_anti = 0.0f;
        for (uint d = 0u; d < 6u; ++d) {
            float hc = h_coef[d];
            if (hc > 0.0f) {
                ulong nidx = qbase + ulong(nb[d]);
                float oe = hc * (q[nidx] - q0);
                float2 rpm_n = unpack_u16_2(r_pm[nidx]);
                float lim = (oe >= 0.0f)
                    ? min(rpm0.y, rpm_n.x)
                    : min(rpm0.x, rpm_n.y);
                div_h_anti += lim * oe;
            }
        }

        ulong az_b = b_u * az_stride + az_loc;
        float az_dn_lim = 0.0f;
        float az_up_lim = 0.0f;
        if (k > 0u) {
            float az_dn = az[az_b];
            float2 rpm_dn = unpack_u16_2(r_pm[idx - nc_u]);
            float cz_dn = (az_dn >= 0.0f) ? min(rpm_dn.y, rpm0.x) : min(rpm_dn.x, rpm0.y);
            az_dn_lim = cz_dn * az_dn;
        }
        if (k + 1u < nz) {
            float az_up = az[az_b + nc_u];
            float2 rpm_up = unpack_u16_2(r_pm[idx + nc_u]);
            float cz_up = (az_up >= 0.0f) ? min(rpm0.y, rpm_up.x) : min(rpm0.x, rpm_up.y);
            az_up_lim = cz_up * az_up;
        }

        q_out[idx] = max(q_td[idx] - dt_inv_m * (div_h_anti + az_up_lim - az_dn_lim), 0.0f);
    }
}

kernel void scvt_fct_limit_apply_k8(
    device const int* eoc       [[buffer(0)]],   // [N_cells, 6]
    device const int* nb_idx    [[buffer(1)]],   // [N_cells, 6]
    device const float* div_w   [[buffer(2)]],   // [N_cells, 6]
    device const float* q       [[buffer(3)]],   // [B, nz, N_cells]
    device const float* q_td    [[buffer(4)]],   // [B, nz, N_cells]
    device const float* m_new   [[buffer(5)]],   // [nz, N_cells]
    device const float* uh      [[buffer(6)]],   // [nz, N_edges]
    device const float* az      [[buffer(7)]],   // [B, nz+1, N_cells]
    device const uint* r_pm     [[buffer(8)]],   // [B, nz, N_cells]: packed u16x2 (r_plus, r_minus)
    device float* q_out         [[buffer(9)]],   // [B, nz, N_cells]
    constant ulong4& u_dim      [[buffer(10)]],  // [B, nz, N_cells, N_edges]
    constant float& dt          [[buffer(11)]],
    uint loc [[thread_position_in_grid]])
{
    uint B_u = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint n_k_grp = (nz + 7u) >> 3u;
    if (loc >= n_k_grp * nc) return;

    uint k_grp = loc / nc;
    uint c = loc - k_grp * nc;
    uint k0 = k_grp * 8u;
    uint k1 = min(nz, k0 + 8u);

    ulong nz_u = ulong(nz);
    ulong nc_u = ulong(nc);
    ulong ne_u = ulong(u_dim.w);
    ulong vol = nz_u * nc_u;
    ulong az_stride = (nz_u + 1ul) * nc_u;
    ulong c_u = ulong(c);
    ulong c6 = c_u * 6ul;

    uint nb[6];
    uint eid[6];
    float dw_abs_half[6];
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        nb[d] = uint(nb_idx[c6 + d]);
        eid[d] = uint(eoc[c6 + d]);
        float dw_d = div_w[c6 + d];
        dw_abs_half[d] = (dw_d != 0.0f) ? (0.5f * fabs(dw_d)) : 0.0f;
    }

    for (uint b0 = 0u; b0 < B_u; b0 += 6u) {
        uint b_cnt = min(6u, B_u - b0);
        float q0_b[6];
        float2 rpm0_b[6];
        float az_dn_b[6];
        ulong loc0_u = ulong(k0) * nc_u + c_u;
        #pragma unroll
        for (uint j = 0u; j < 6u; ++j) {
            if (j < b_cnt) {
                ulong b_u = ulong(b0 + j);
                ulong idx0 = b_u * vol + loc0_u;
                float q0v = q[idx0];
                float2 rpm0v = unpack_u16_2(r_pm[idx0]);
                q0_b[j] = q0v;
                rpm0_b[j] = rpm0v;
                if (k0 > 0u) {
                    float az_dn = az[b_u * az_stride + loc0_u];
                    float2 rpm_dn = unpack_u16_2(r_pm[idx0 - nc_u]);
                    float cz_dn = (az_dn >= 0.0f) ? min(rpm_dn.y, rpm0v.x) : min(rpm_dn.x, rpm0v.y);
                    az_dn_b[j] = cz_dn * az_dn;
                } else {
                    az_dn_b[j] = 0.0f;
                }
            } else {
                q0_b[j] = 0.0f;
                rpm0_b[j] = float2(0.0f, 0.0f);
                az_dn_b[j] = 0.0f;
            }
        }

        for (uint k = k0; k < k1; ++k) {
            ulong k_u = ulong(k);
            ulong loc_u = k_u * nc_u + c_u;
            ulong ebase = k_u * ne_u;
            float h_coef[6];
            #pragma unroll
            for (uint d = 0u; d < 6u; ++d) {
                float dah = dw_abs_half[d];
                h_coef[d] = (dah > 0.0f) ? (dah * fabs(uh[ebase + ulong(eid[d])])) : 0.0f;
            }
            float dt_inv_m = dt / max(m_new[loc_u], 1.0e-5f);
            bool has_up = (k + 1u < nz);

            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                if (j < b_cnt) {
                    ulong b_u = ulong(b0 + j);
                    ulong idx = b_u * vol + loc_u;
                    ulong qbase = b_u * vol + k_u * nc_u;
                    float q0 = q0_b[j];
                    float2 rpm0 = rpm0_b[j];

                    float div_h_anti = 0.0f;
                    #pragma unroll
                    for (uint d = 0u; d < 6u; ++d) {
                        float hc = h_coef[d];
                        if (hc > 0.0f) {
                            ulong nidx = qbase + ulong(nb[d]);
                            float oe = hc * (q[nidx] - q0);
                            float2 rpm_n = unpack_u16_2(r_pm[nidx]);
                            float lim = (oe >= 0.0f)
                                ? min(rpm0.y, rpm_n.x)
                                : min(rpm0.x, rpm_n.y);
                            div_h_anti += lim * oe;
                        }
                    }

                    float az_up_lim = 0.0f;
                    float q_up = 0.0f;
                    float2 rpm_up = float2(0.0f, 0.0f);
                    if (has_up) {
                        ulong az_b = b_u * az_stride + loc_u;
                        float az_up = az[az_b + nc_u];
                        q_up = q[idx + nc_u];
                        rpm_up = unpack_u16_2(r_pm[idx + nc_u]);
                        float cz_up = (az_up >= 0.0f) ? min(rpm0.y, rpm_up.x) : min(rpm0.x, rpm_up.y);
                        az_up_lim = cz_up * az_up;
                    }

                    q_out[idx] = max(q_td[idx] - dt_inv_m * (div_h_anti + az_up_lim - az_dn_b[j]), 0.0f);
                    az_dn_b[j] = az_up_lim;
                    q0_b[j] = q_up;
                    rpm0_b[j] = rpm_up;
                }
            }
        }
    }
}

// =========================================================================
// 13. Column-Local Mineral Dust Mixing, Gravitational Settling & Washout
// =========================================================================

kernel void dust_column_col(
    device const float* q_dust_in   [[buffer(0)]],  // [nz, N_cells]
    device const float* rho_d       [[buffer(1)]],  // [nz, N_cells]
    device const float* dz_c        [[buffer(2)]],  // [nz, N_cells]
    device const float* z_c         [[buffer(3)]],  // [nz, N_cells]
    device const float* f_emit      [[buffer(4)]],  // [N_cells]
    device const float* precip      [[buffer(5)]],  // [N_cells]
    device const float* u_star      [[buffer(6)]],  // [N_cells]
    device float* q_out             [[buffer(7)]],  // [nz, N_cells]
    constant ulong4& u_dim        [[buffer(8)]],  // [nz, N_cells, dz_cols, zc_cols]
    constant float4& f_p0           [[buffer(9)]],  // [dt, v_dep, v_settle, alpha_scav]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint dz_cols = uint(u_dim.z);
    uint zc_cols = uint(u_dim.w);
    if (c >= nc || nz == 0u || nz > 64u) return;
    uint col_dz = (dz_cols > 1u) ? c : 0u;
    uint col_zc = (zc_cols > 1u) ? c : 0u;

    float dt = f_p0.x;
    float v_dep = f_p0.y;
    float v_settle = f_p0.z;
    float alpha_scav = f_p0.w;

    float qc[64];
    float mk[64];
    float rd[64];
    float zc[64];

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float r = rho_d[idx];
        rd[k] = r;
        mk[k] = max(r * dz_c[k * dz_cols + col_dz], 1.0e-3f);
        zc[k] = z_c[k * zc_cols + col_zc];
        qc[k] = max(q_dust_in[idx], 0.0f);
    }

    qc[0] += dt * max(f_emit[c], 0.0f) / mk[0];

    float z0_off = -zc[0] + 0.5f * dz_c[col_dz];
    float us = max(u_star[c], 0.05f);
    float dry_gust = clamp((us - 0.20f) / 0.35f, 0.0f, 1.0f) * (1.0f - clamp(max(precip[c], 0.0f) * 1.0e5f, 0.0f, 1.0f));
    float h_pbl = 1200.0f + 1200.0f * dry_gust;
    float turb_enh = 1.0f + 1.5f * dry_gust;
    // Implicit (tridiagonal) mixing over every interface below h_pbl, so the result does not depend on layer thickness
    float cp_mix[64];
    uint k_top = 0u;
    float ex_r = 0.0f;
    float ex_d = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float ex = 0.0f;
        if (k + 1u < nz) {
            float z_int = 0.5f * (max(zc[k] + z0_off, 10.0f) + max(zc[k + 1u] + z0_off, 10.0f));
            if (z_int < h_pbl) {
                float fac = 1.0f - z_int / h_pbl;
                float kz = 0.4f * us * z_int * (fac * fac) * turb_enh;
                ex = (dt * 0.5f * (rd[k] + rd[k + 1u]) * kz) / max(zc[k + 1u] - zc[k], 10.0f);
            }
        }
        float s_k = mk[k] + ex_r;
        float inv_den = 1.0f / (s_k + ex);
        qc[k] = (mk[k] * qc[k] + ex_d) * inv_den;
        cp_mix[k] = ex * inv_den;
        k_top = k;
        if (ex <= 0.0f) break;
        ex_r = ex * s_k * inv_den;
        ex_d = ex * qc[k];
    }
    for (uint k = k_top; k > 0u; --k) {
        qc[k - 1u] += cp_mix[k - 1u] * qc[k];
    }

    float wash = exp(-alpha_scav * max(precip[c], 0.0f) * dt);
    float flux_above = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        float zr_k = max(zc[k] + z0_off, 10.0f);
        float wash_k = (zr_k < 14000.0f) ? wash : 1.0f;
        float v_fall = (k == 0u) ? (v_settle + v_dep) : v_settle;
        float sink = dt * rd[k] * v_fall;
        float qk = (mk[k] * qc[k] + dt * flux_above) / (mk[k] + sink);
        flux_above = rd[k] * v_fall * qk;
        q_out[k * nc + c] = clamp(qk * wash_k, 0.0f, 1.0e-3f);
    }
}

// =========================================================================
// 14. Subgrid Orographic Drag (Lott & Miller, 1997) Column Kernel
// =========================================================================

kernel void oro_gwd_col(
    device const float* rho_d      [[buffer(0)]],   // [nz, N_cells]
    device const float* u_cell     [[buffer(1)]],   // [nz, N_cells]
    device const float* v_cell     [[buffer(2)]],   // [nz, N_cells]
    device const float* theta_m    [[buffer(3)]],   // [nz, N_cells]
    device const float* z_rel_c    [[buffer(4)]],   // [nz, N_cells]
    device const float* dz_c       [[buffer(5)]],   // [nz, N_cells]
    device const float* sigma_topo [[buffer(6)]],   // [N_cells]
    device const float* slope_topo [[buffer(7)]],   // [N_cells]
    device const float* aniso_topo [[buffer(8)]],   // [N_cells]
    device const float* angle_topo [[buffer(9)]],   // [N_cells]
    device float* du_out           [[buffer(10)]],  // [nz, N_cells]
    device float* dv_out           [[buffer(11)]],  // [nz, N_cells]
    constant ulong4& u_dim         [[buffer(12)]],  // [nz, N_cells, dz_cols, z_cols]
    constant float4& f_p0          [[buffer(13)]],  // [dt, gravity, g_wave, cd_block]
    constant float& hn_crit        [[buffer(14)]],
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint dz_cols = uint(u_dim.z);
    uint z_cols = uint(u_dim.w);
    if (c >= nc || nz < 2u) return;
    uint col_dz = (dz_cols > 1u) ? c : 0u;
    uint col_zc = (z_cols > 1u) ? c : 0u;

    float sig = sigma_topo[c];
    float slp = slope_topo[c];
    if (!(sig > 10.0f && slp > 1.0e-4f)) {
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + c;
            du_out[idx] = 0.0f;
            dv_out[idx] = 0.0f;
        }
        return;
    }

    float dt = f_p0.x;
    float gravity = f_p0.y;
    float g_wave = f_p0.z;
    float cd_block = f_p0.w;

    float mu = max(sig, 1.0f);
    float slope = max(slp, 0.0f);
    float gamma = clamp(aniso_topo[c], 0.0f, 1.0f);
    float psi = angle_topo[c];
    float h_eff_peak = 2.0f * mu;
    float z_env_max = max(h_eff_peak, 250.0f);

    float w_sum = 0.0f;
    float u_low = 0.0f;
    float v_low = 0.0f;
    float n_low = 0.0f;
    float rho_low = 0.0f;

    float n_int_prev = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float th_cur = theta_m[idx];
        float z_cur = z_rel_c[k * z_cols + col_zc];

        float n_int_cur = n_int_prev;
        if (k + 1u < nz) {
            uint idx_p1 = (k + 1u) * nc + c;
            float th_p1 = theta_m[idx_p1];
            float z_p1 = z_rel_c[(k + 1u) * z_cols + col_zc];
            float dz_i = max(z_p1 - z_cur, 10.0f);
            float th_i = max(0.5f * (th_p1 + th_cur), 200.0f);
            float n2 = clamp((gravity / th_i) * (th_p1 - th_cur) / dz_i, 2.5e-5f, 1.0e-3f);
            n_int_cur = sqrt(n2);
        }

        float nk = (k == 0u) ? n_int_cur : ((k + 1u == nz) ? n_int_prev : 0.5f * (n_int_prev + n_int_cur));
        if (k < 2u || z_cur <= z_env_max) {
            float w = rho_d[idx] * dz_c[k * dz_cols + col_dz];
            w_sum += w;
            u_low += w * u_cell[idx];
            v_low += w * v_cell[idx];
            n_low += w * nk;
            rho_low += w * rho_d[idx];
        }
        n_int_prev = n_int_cur;
    }

    w_sum = max(w_sum, 1.0f);
    u_low /= w_sum;
    v_low /= w_sum;
    n_low /= w_sum;
    rho_low /= w_sum;

    float speed_low = sqrt(u_low * u_low + v_low * v_low + 1.0e-4f);
    float ux_hat = u_low / speed_low;
    float uy_hat = v_low / speed_low;

    float phi = atan2(v_low, u_low + 1.0e-12f) - psi;
    float cphi = cos(phi);
    float sphi = sin(phi);
    float cos2 = cphi * cphi;
    float sin2 = sphi * sphi;
    float b_fac = 1.0f - 0.18f * gamma - 0.04f * gamma * gamma;
    float c_fac = 0.48f * gamma + 0.30f * gamma * gamma;
    float t1 = b_fac * cos2 + c_fac * sin2;
    float t2 = (b_fac - c_fac);
    float d_dir = clamp(sqrt(t1 * t1 + (t2 * t2) * sin2 * cos2), 0.05f, 1.5f);

    float hn = n_low * h_eff_peak / max(speed_low, 0.5f);
    float z_block = (hn > hn_crit) ? max(h_eff_peak * (1.0f - hn_crit / max(hn, hn_crit)), 0.0f) : 0.0f;

    float h_wave = max(h_eff_peak - z_block, 0.0f);
    float slp_2mu = slope / (2.0f * mu);
    float k_wave = g_wave * (slope / (4.0f * mu)) * d_dir;
    float tau_cur = rho_low * k_wave * n_low * speed_low * (h_wave * h_wave);
    float inv_dt = 1.0f / max(dt, 1.0f);
    float blk_pref = cd_block * slp_2mu * d_dir;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float uk = u_cell[idx];
        float vk = v_cell[idx];
        float rk = rho_d[idx];
        float zk = z_rel_c[k * z_cols + col_zc];
        float thk = theta_m[idx];

        float geom_wake = (zk < z_block) ? sqrt(max(z_block - zk, 0.0f) / (zk + mu)) : 0.0f;
        float speed_z = sqrt(uk * uk + vk * vk + 1.0e-6f);
        float r_blk = blk_pref * geom_wake * speed_z;
        float eff_blk = r_blk / (1.0f + dt * r_blk);
        float du_blk = -eff_blk * uk;
        float dv_blk = -eff_blk * vk;

        float tau_above = tau_cur;
        if (k + 1u < nz) {
            uint idx_p1 = (k + 1u) * nc + c;
            float uk1 = u_cell[idx_p1];
            float vk1 = v_cell[idx_p1];
            float rk1 = rho_d[idx_p1];
            float zk1 = z_rel_c[(k + 1u) * z_cols + col_zc];
            float thk1 = theta_m[idx_p1];

            float dz_i = max(zk1 - zk, 10.0f);
            float th_i = max(0.5f * (thk1 + thk), 200.0f);
            float n_int_k = sqrt(clamp((gravity / th_i) * (thk1 - thk) / dz_i, 2.5e-5f, 1.0e-3f));

            float zw_app = 0.5f * (zk + zk1);
            if (zw_app <= z_block) {
                tau_above = tau_cur;
            } else {
                float rw = 0.5f * (rk + rk1);
                float uw = 0.5f * (uk + uk1);
                float vw = 0.5f * (vk + vk1);
                float u_proj = max(uw * ux_hat + vw * uy_hat, 0.0f);
                float tau_sat = (hn_crit * hn_crit) * rw * k_wave * (u_proj * u_proj * u_proj) / n_int_k;
                tau_above = min(tau_cur, tau_sat);
            }
        }

        float dtau_dz = (tau_cur - tau_above) / (rk * dz_c[k * dz_cols + col_dz]);
        float u_proj_c = max(uk * ux_hat + vk * uy_hat, 0.0f);
        float decel = min(dtau_dz, 0.8f * u_proj_c * inv_dt);

        du_out[idx] = du_blk - decel * ux_hat;
        dv_out[idx] = dv_blk - decel * uy_hat;
        tau_cur = tau_above;
    }
}

// =========================================================================
// 15. Non-Orographic Spectral Gravity-Wave Propagation Kernel
// =========================================================================

kernel void ngwd_propagate_col(
    device const float* u_proj_b     [[buffer(0)]],   // [A, nz, N_cells]
    device const float* rho_d        [[buffer(1)]],   // [nz, N_cells]
    device const float* dz_c         [[buffer(2)]],   // [nz, N_cells]
    device const float* n_int        [[buffer(3)]],   // [nz-1, N_cells]
    device const float* tau_launch_b [[buffer(4)]],   // [A, M, N_cells]
    device const float* u_src_b      [[buffer(5)]],   // [A, N_cells]
    device const int* k_launch_b     [[buffer(6)]],   // [A, N_cells]
    device const float* effgw_b      [[buffer(7)]],   // [A]
    device const float* c_bins       [[buffer(8)]],   // [M]
    device float* du_out             [[buffer(9)]],   // [A, nz, N_cells]
    constant ulong4& u_dim           [[buffer(10)]],  // [A, nz, N_cells, M]
    constant float4& f_p0            [[buffer(11)]],  // [k_h, dt, tend_max, 0]
    uint tid [[thread_position_in_grid]])
{
    uint n_axes = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint M = uint(u_dim.w);
    if (tid >= n_axes * nc || M > 32u) return;

    uint a = tid / nc;
    uint c = tid - a * nc;

    float eff_a = effgw_b[a];
    float sat_prefac = 0.5f * f_p0.x / float(max(int(M) - 1, 1));
    float inv_cds = 1.0f / 24.0f;
    float inv_2dt = 0.5f / max(f_p0.y, 1.0f);
    float tend_max = f_p0.z;

    float u_src = u_src_b[a * nc + c];
    int k_launch = k_launch_b[a * nc + c];
    float c_min_crit = 2.0f;

    float cb[32];
    float sgn[32];
    float tau_launch[32];
    float tau_prev[32];

    uint tl_base = a * (M * nc);
    for (uint m = 0u; m < M; ++m) {
        float c_val = c_bins[m];
        float c_rel = c_val - u_src;
        cb[m] = c_val;
        sgn[m] = (c_rel >= 0.0f) ? 1.0f : -1.0f;
        tau_launch[m] = (fabs(c_rel) > c_min_crit) ? max(tau_launch_b[tl_base + m * nc + c], 0.0f) : 0.0f;
        tau_prev[m] = 0.0f;
    }

    uint a_base = a * (nz * nc);
    for (uint k = 0u; k < nz; ++k) {
        uint cidx = k * nc + c;
        uint ac_idx = a_base + cidx;

        float rk = rho_d[cidx];
        float inv_mass = 1.0f / max(rk * dz_c[cidx], 1.0e-4f);
        float rw = (k + 1u < nz) ? (0.5f * (rk + rho_d[(k + 1u) * nc + c])) : rk;
        float nw = max((k + 1u < nz) ? n_int[cidx] : n_int[(nz - 2u) * nc + c], 5.0e-3f);
        float sat_base = sat_prefac * (rw / nw);

        float uk = u_proj_b[ac_idx];
        float uw = (k + 1u < nz) ? (0.5f * (uk + u_proj_b[ac_idx + nc])) : uk;

        int ik = int(k);
        float acc = 0.0f;
        if (ik >= k_launch) {
            bool is_l = (ik == k_launch);
            for (uint m = 0u; m < M; ++m) {
                float tin = is_l ? tau_launch[m] : tau_prev[m];
                float c_hat = cb[m] - uw;
                float sg = sgn[m];
                float tout = 0.0f;
                if (c_hat * sg > c_min_crit) {
                    float ac_hat = fabs(c_hat);
                    float c_eff = ac_hat / (1.0f + ac_hat * inv_cds);
                    float tau_sat = sat_base * (c_eff * c_eff * c_eff);
                    tout = min(tin, tau_sat);
                }
                float dtau = max(tin - tout, 0.0f);
                float raw_acc = eff_a * (sg * dtau) * inv_mass;
                float max_acc = inv_2dt * fabs(cb[m] - uk);
                acc += clamp(raw_acc, -max_acc, max_acc);
                tau_prev[m] = tout;
            }
        }
        du_out[ac_idx] = clamp(acc, -tend_max, tend_max);
    }
}

#define RAD_MAX_NZ 64

inline float _rad_neg_expm1_neg(float x) {
    if (x < 1.0e-4f) {
        return x * (1.0f - x * (0.5f - x * (1.0f / 6.0f)));
    }
    return 1.0f - exp(-x);
}

inline float rad_lacis_o3(float x_in) {
    float x = max(x_in, 0.0f);
    float a_vis = (0.02118f * x) / (1.0f + 0.042f * x + 0.000323f * x * x);
    float t1 = 103.6f * x;
    float a_uv = (1.082f * x) / pow(1.0f + 138.6f * x, 0.805f) + (0.0658f * x) / (1.0f + t1 * t1 * t1);
    return a_uv + a_vis;
}

inline float rad_lacis_wv(float y_in) {
    float y = max(y_in, 0.0f);
    return (2.9f * y) / (pow(1.0f + 141.5f * y, 0.635f) + 5.925f * y);
}

kernel void rad_four_band_col(
    device const float* pres_c       [[buffer(0)]],
    device const float* pres_w       [[buffer(1)]],
    device const float* temp_c       [[buffer(2)]],
    device const float* temp_w       [[buffer(3)]],
    device const float* dz_c         [[buffer(4)]],
    device const float* rho_d_c      [[buffer(5)]],
    device const float* qv_c         [[buffer(6)]],
    device const float* qc_c         [[buffer(7)]],
    device const float* qi_c         [[buffer(8)]],
    device const float* q_dust_c     [[buffer(9)]],
    device const float* o3_vmr_c     [[buffer(10)]],
    device const float* t_sfc        [[buffer(11)]],
    device const float* alb_vis      [[buffer(12)]],
    device const float* alb_nir      [[buffer(13)]],
    device const float* alb_vis_dif  [[buffer(14)]],
    device const float* alb_nir_dif  [[buffer(15)]],
    device const float* mu0          [[buffer(16)]],
    device const float* s_toa        [[buffer(17)]],
    device const float* emiss_buf    [[buffer(18)]],
    device float* sw_up_out          [[buffer(19)]],
    device float* sw_dn_out          [[buffer(20)]],
    device float* lw_up_out          [[buffer(21)]],
    device float* lw_dn_out          [[buffer(22)]],
    device float* q_rad_3d           [[buffer(23)]],
    device float* sfc_out            [[buffer(24)]],
    device const float* rad_consts   [[buffer(25)]],
    constant ulong4& u_p             [[buffer(26)]],
    constant float4& f_p0            [[buffer(27)]],
    constant float4& f_p1            [[buffer(28)]],
    device const float* re_2_buf     [[buffer(29)]], // [2, N, M] optional (re_liq, re_ice)
    uint col                         [[thread_position_in_grid]]
) {
    uint N = uint(u_p.x);
    uint M = uint(u_p.y);
    uint dz_cols = uint(u_p.z);
    uint flags = uint(u_p.w);
    if (col >= M || N == 0u || N > RAD_MAX_NZ) return;

    bool has_dust = (flags & 1u) != 0u;
    bool has_o3 = (flags & 2u) != 0u;
    bool o3_lw_cpl = (flags & 4u) != 0u;
    bool has_emiss_buf = (flags & 8u) != 0u;
    bool do_lw = (flags & 64u) == 0u;
    bool has_re_buf = (flags & 128u) != 0u;

    uint dz_col = (dz_cols == 1u) ? 0u : col;

    float SOLAR_FRAC_SW1  = rad_consts[0];
    float SOLAR_FRAC_SW2  = rad_consts[1];
    float LW_NONWIN_FRAC  = rad_consts[2];
    float LW_WINDOW_FRAC  = rad_consts[3];
    float STEFAN_B        = rad_consts[4];
    float O3_G1           = rad_consts[5];
    float O3_G2           = rad_consts[6];
    float O3_G3           = rad_consts[7];
    float CO2_PREIND      = rad_consts[8];
    float PAR_FRAC_SW1    = rad_consts[9];
    float CP_D            = rad_consts[10];
    (void)rad_consts[11]; // CP_V unused (dry-air enthalpy unification)
    float EPS_WATER       = rad_consts[12];
    float P_REF           = rad_consts[13];
    float T_FREEZE        = rad_consts[14];
    float GRAVITY         = rad_consts[15];
    float DUST_K_SW1      = rad_consts[16];
    float DUST_SSA_SW1    = rad_consts[17];
    float DUST_ASYM_SW1   = rad_consts[18];
    float DUST_K_SW2      = rad_consts[19];
    float DUST_SSA_SW2    = rad_consts[20];
    float DUST_ASYM_SW2   = rad_consts[21];
    float DUST_K_LW1      = rad_consts[22];
    float DUST_K_LW2      = rad_consts[23];

    float co2_ppmv = f_p0.x;
    float re_liq_um = f_p0.y;
    float re_ice_um = f_p0.z;
    float chi_sw = f_p0.w;
    float emiss_sfc = clamp(has_emiss_buf ? emiss_buf[col] : f_p1.x, 0.0f, 1.0f);
    float chi_lw = (f_p1.y > 0.0f) ? f_p1.y : 1.0f;

    float c_star[2 * RAD_MAX_NZ];
    float d_star[2 * RAD_MAX_NZ];

    float mu0_in = mu0[col];
    float s_toa_col = s_toa[col];
    float f_toa_1 = SOLAR_FRAC_SW1 * s_toa_col;
    float f_toa_2 = SOLAR_FRAC_SW2 * s_toa_col;
    bool day1 = (mu0_in > 1.0e-4f) && (f_toa_1 > 1.0e-4f);
    bool day2 = (mu0_in > 1.0e-4f) && (f_toa_2 > 1.0e-4f);

    if (!day1 && !day2) {
        for (uint k = 0u; k <= N; ++k) {
            sw_up_out[k * M + col] = 0.0f;
            sw_dn_out[k * M + col] = 0.0f;
        }
        sfc_out[0u * M + col] = 0.0f;
        sfc_out[1u * M + col] = 0.0f;
        sfc_out[2u * M + col] = 0.0f;
        sfc_out[3u * M + col] = 0.0f;
        sfc_out[4u * M + col] = 0.0f;
    } else {
        float mu0_safe = max(mu0_in, 1.0e-3f);
        float mu0_ts = max(mu0_in, 1.0e-4f);
        float inv_mu0 = 1.0f / mu0_ts;
        float sqrt3 = 1.7320508075688772f;
        float mag_o3 = 35.0f * rsqrt(1224.0f * mu0_safe * mu0_safe + 1.0f);

        // Band 0 (SW1) and Band 1 (SW2) sequentially, reusing lw_up, lw_dn, q_rad_3d[0..2]
        // as temporary per-layer buffers S0..S4 of length N (freed before LW runs).
        uint nq1 = N * M;
        uint nq2 = 2u * nq1;

        for (uint band = 0u; band < 2u; ++band) {
            bool is_sw1 = (band == 0u);
            bool active = is_sw1 ? day1 : day2;
            if (!active) {
                if (is_sw1) {
                    for (uint k = 0u; k <= N; ++k) {
                        sw_up_out[k * M + col] = 0.0f;
                        sw_dn_out[k * M + col] = 0.0f;
                    }
                    sfc_out[0u * M + col] = 0.0f;
                    sfc_out[1u * M + col] = 0.0f;
                    sfc_out[4u * M + col] = 0.0f;
                } else {
                    sfc_out[2u * M + col] = 0.0f;
                    sfc_out[3u * M + col] = 0.0f;
                }
                continue;
            }

            float f_beam0 = is_sw1 ? f_toa_1 : f_toa_2;
            float r_dir = clamp(is_sw1 ? alb_vis[col] : alb_nir[col], 0.0f, 1.0f);
            float r_sfc = clamp(is_sw1 ? alb_vis_dif[col] : alb_nir_dif[col], 0.0f, 1.0f);

            float k_ext_liq = is_sw1 ? (chi_sw * (2.817e-2f + 1.305f / re_liq_um))
                                     : (chi_sw * (2.456e-2f + 1.400f / re_liq_um));
            float om_liq = is_sw1 ? min(1.0f - (-5.62e-8f + 1.63e-7f * re_liq_um), 0.999999f)
                                  : clamp(1.0f - (0.01260f + 9.01e-4f * re_liq_um), 0.0f, 0.999999f);
            float g_liq = is_sw1 ? (0.829f + 2.482e-3f * re_liq_um)
                                 : (0.783f + 5.01e-3f * re_liq_um);

            float k_ext_ice = chi_sw * (3.448e-3f + 2.431f / re_ice_um);
            float om_ice = is_sw1 ? min(1.0f - 1.0e-5f, 0.999999f)
                                  : clamp(1.0f - (0.02437f + 2.52e-4f * re_ice_um), 0.0f, 0.999999f);
            float g_ice = is_sw1 ? (0.7661f + 5.851e-4f * re_ice_um)
                                 : (0.7867f + 5.90e-4f * re_ice_um);

            float gas_cum = 0.0f;
            float gas_a_prev = 0.0f;
            if (is_sw1) {
                uint k_toa = N - 1u;
                uint idx_toa = k_toa * M + col;
                float p_toa_c = pres_c[idx_toa];
                float o3_top;
                if (has_o3) {
                    o3_top = max(o3_vmr_c[idx_toa], 0.0f);
                } else {
                    float p_hpa = max(p_toa_c * 0.01f, 1.0e-3f);
                    o3_top = O3_G1 * pow(p_hpa, O3_G2) * exp(-p_hpa / O3_G3) * 1.0e-6f;
                }
                float p_top_w = pres_w[N * M + col];
                float p_top_hpa = max(p_top_w * 0.01f, 0.0f);
                float o3_corr = 1.0f + min(p_top_hpa / (O3_G3 * (O3_G2 + 2.0f)), 0.8f);
                gas_cum = (o3_top * (48.0f / 28.964f) * (p_top_w / GRAVITY) * o3_corr) / ((O3_G2 + 1.0f) * 2.1415e-2f);
                gas_a_prev = min(rad_lacis_o3(gas_cum * mag_o3) / SOLAR_FRAC_SW1, 0.999f);
            }

            float tau_cum = 0.0f;
            float att_prev = 1.0f;
            float e1_p = 1.0f, e2_p = 1.0f, e3_p = 0.0f, e4_p = 0.0f, cp_t_p = 0.0f, cm_t_p = 0.0f;

            for (uint n = 0u; n < N; ++n) {
                uint k = N - 1u - n;
                uint idx = k * M + col;
                float pk = pres_c[idx];
                float tk = temp_c[idx];
                float dzk = dz_c[k * dz_cols + dz_col];
                float rhok = rho_d_c[idx];
                float dm_dry = rhok * dzk;

                float tau_lay = 0.0f;
                float scat_lay = 0.0f;
                float asym_scat_lay = 0.0f;

                if (is_sw1) {
                    float o3_v;
                    if (has_o3) {
                        o3_v = max(o3_vmr_c[idx], 0.0f);
                    } else {
                        float p_hpa = max(pk * 0.01f, 1.0e-3f);
                        o3_v = O3_G1 * pow(p_hpa, O3_G2) * exp(-p_hpa / O3_G3) * 1.0e-6f;
                    }
                    float du_o3 = (o3_v * (48.0f / 28.964f) * dm_dry) / 2.1415e-2f;
                    gas_cum += du_o3;
                    float a1 = min(rad_lacis_o3(gas_cum * mag_o3) / SOLAR_FRAC_SW1, 0.999f);
                    float tr = clamp((1.0f - a1) / max(1.0f - gas_a_prev, 1.0e-5f), 1.0e-5f, 1.0f);
                    float dtau_o3 = -mu0_safe * log(tr);
                    gas_a_prev = a1;

                    float dp_pa = max(pres_w[k * M + col] - pres_w[(k + 1u) * M + col], 1.0f);
                    float dtau_ray = 0.095f * (dp_pa / P_REF);
                    tau_lay += dtau_o3 + dtau_ray;
                    scat_lay += dtau_ray;
                } else {
                    float qvk = max(qv_c[idx], 0.0f);
                    float dy_wv = 0.1f * qvk * dm_dry * (pk / P_REF) * sqrt(T_FREEZE / max(tk, 180.0f));
                    gas_cum += dy_wv;
                    float a1 = min(rad_lacis_wv(gas_cum / mu0_safe) / SOLAR_FRAC_SW2, 0.999f);
                    float tr = clamp((1.0f - a1) / max(1.0f - gas_a_prev, 1.0e-5f), 1.0e-5f, 1.0f);
                    float dtau_wv = -mu0_safe * log(tr);
                    gas_a_prev = a1;
                    tau_lay += dtau_wv;
                }

                float lwp = 1000.0f * max(qc_c[idx], 0.0f) * dm_dry;
                float iwp = 1000.0f * max(qi_c[idx], 0.0f) * dm_dry;
                float k_el = k_ext_liq, om_l_k = om_liq, g_l_k = g_liq;
                float k_ei = k_ext_ice, om_i_k = om_ice, g_i_k = g_ice;
                if (has_re_buf) {
                    float re_lk = max(re_2_buf[idx], 1.0f);
                    float re_ik = max(re_2_buf[N * M + idx], 2.0f);
                    k_el = is_sw1 ? (chi_sw * (2.817e-2f + 1.305f / re_lk))
                                  : (chi_sw * (2.456e-2f + 1.400f / re_lk));
                    om_l_k = is_sw1 ? min(1.0f - (-5.62e-8f + 1.63e-7f * re_lk), 0.999999f)
                                    : clamp(1.0f - (0.01260f + 9.01e-4f * re_lk), 0.0f, 0.999999f);
                    g_l_k = is_sw1 ? (0.829f + 2.482e-3f * re_lk) : (0.783f + 5.01e-3f * re_lk);
                    k_ei = chi_sw * (3.448e-3f + 2.431f / re_ik);
                    om_i_k = is_sw1 ? min(1.0f - 1.0e-5f, 0.999999f)
                                    : clamp(1.0f - (0.02437f + 2.52e-4f * re_ik), 0.0f, 0.999999f);
                    g_i_k = is_sw1 ? (0.7661f + 5.851e-4f * re_ik) : (0.7867f + 5.90e-4f * re_ik);
                }
                float tau_l = lwp * k_el;
                float tau_i = iwp * k_ei;
                float tau_c = tau_l + tau_i;
                float scat_c = tau_l * om_l_k + tau_i * om_i_k;
                float om_c = (tau_c > 1.0e-8f) ? (scat_c / max(tau_c, 1.0e-8f)) : 0.0f;
                float g_c = (scat_c > 1.0e-8f) ? ((tau_l * om_l_k * g_l_k + tau_i * om_i_k * g_i_k) / max(scat_c, 1.0e-8f)) : 0.0f;
                tau_lay += tau_c;
                scat_lay += tau_c * om_c;
                asym_scat_lay += tau_c * om_c * g_c;

                if (has_dust) {
                    float dm_dust = max(q_dust_c[idx], 0.0f) * dm_dry;
                    float td = (is_sw1 ? DUST_K_SW1 : DUST_K_SW2) * dm_dust;
                    float sd = td * (is_sw1 ? DUST_SSA_SW1 : DUST_SSA_SW2);
                    tau_lay += td;
                    scat_lay += sd;
                    asym_scat_lay += sd * (is_sw1 ? DUST_ASYM_SW1 : DUST_ASYM_SW2);
                }

                float om_in = scat_lay / max(tau_lay, 1.0e-8f);
                float g_in = asym_scat_lay / max(scat_lay, 1.0e-8f);
                float w0 = clamp(om_in, 0.0f, 0.999999f);
                float g0 = clamp(g_in, -0.99f, 0.99f);
                float f_del = g0 * g0;
                float denom_del = max(1.0f - w0 * f_del, 1.0e-7f);
                float tau = max(tau_lay * (1.0f - w0 * f_del), 1.0e-7f);
                float w = clamp((w0 * (1.0f - f_del)) / denom_del, 0.0f, 0.999999f);
                float g = (g0 - f_del) / max(1.0f - f_del, 1.0e-7f);

                float gamma1 = 0.5f * sqrt3 * (2.0f - w * (1.0f + g));
                float gamma2 = 0.5f * sqrt3 * w * (1.0f - g);
                float gamma3 = 0.5f * (1.0f - sqrt3 * g * mu0_ts);
                float gamma4 = 1.0f - gamma3;

                float lam_raw = sqrt(max(gamma1 * gamma1 - gamma2 * gamma2, 1.0e-12f));
                float eps_res = 2.0e-3f * max(inv_mu0, 1.0f);
                float diff_res = lam_raw - inv_mu0;
                float lam = (fabs(diff_res) < eps_res)
                    ? (inv_mu0 + ((diff_res >= 0.0f) ? eps_res : -eps_res))
                    : lam_raw;
                float gamma1_s = sqrt(lam * lam + gamma2 * gamma2);
                float big_gamma = gamma2 / (gamma1_s + lam);

                tau_cum += tau;
                float denom_res = (lam - inv_mu0) * (lam + inv_mu0);

                float att_bot = exp(-min(tau_cum * inv_mu0, 60.0f));
                float cp_c = w * f_beam0 * ((gamma1_s - inv_mu0) * gamma3 + gamma4 * gamma2) / denom_res;
                float cm_c = w * f_beam0 * ((gamma1_s + inv_mu0) * gamma4 + gamma2 * gamma3) / denom_res;
                float cp_0 = cp_c * att_prev;
                float cp_t = cp_c * att_bot;
                float cm_0 = cm_c * att_prev;
                float cm_t = cm_c * att_bot;

                float exp_lt = exp(-min(lam * tau, 50.0f));
                float e1 = 1.0f + big_gamma * exp_lt;
                float e2 = 1.0f - big_gamma * exp_lt;
                float e3 = big_gamma + exp_lt;
                float e4 = big_gamma - exp_lt;

                uint nidx = n * M + col;
                lw_up_out[nidx] = big_gamma;
                lw_dn_out[nidx] = exp_lt;
                q_rad_3d[nidx] = att_bot;
                q_rad_3d[nq1 + nidx] = cp_c;
                q_rad_3d[nq2 + nidx] = cm_c;

                if (n == 0u) {
                    float inv_b0 = 1.0f / e1;
                    c_star[0] = (-e2) * inv_b0;
                    d_star[0] = (-cm_0) * inv_b0;
                } else {
                    uint r1 = 2u * n - 1u;
                    float A1 = e1_p * e2 - e3_p * e4;
                    float B1 = e2_p * e2 - e4_p * e4;
                    float D1 = e1 * e4 - e2 * e3;
                    float E1 = (cp_0 - cp_t_p) * e2 + (cm_t_p - cm_0) * e4;
                    float inv1 = 1.0f / (B1 - A1 * c_star[r1 - 1u]);
                    c_star[r1] = D1 * inv1;
                    d_star[r1] = (E1 - A1 * d_star[r1 - 1u]) * inv1;

                    uint r2 = 2u * n;
                    float A2 = e2_p * e3_p - e4_p * e1_p;
                    float B2 = e1_p * e1 - e3_p * e3;
                    float D2 = e3_p * e4 - e1_p * e2;
                    float E2 = e3_p * (cp_0 - cp_t_p) + e1_p * (cm_t_p - cm_0);
                    float inv2 = 1.0f / (B2 - A2 * c_star[r2 - 1u]);
                    c_star[r2] = D2 * inv2;
                    d_star[r2] = (E2 - A2 * d_star[r2 - 1u]) * inv2;
                }

                e1_p = e1; e2_p = e2; e3_p = e3; e4_p = e4;
                cp_t_p = cp_t; cm_t_p = cm_t;
                att_prev = att_bot;
            }

            // Final surface row 2*N - 1
            {
                uint r_last = 2u * N - 1u;
                float direct_sfc = mu0_ts * f_beam0 * att_prev;
                float Al = e1_p - r_sfc * e3_p;
                float Bl = e2_p - r_sfc * e4_p;
                float El = r_dir * direct_sfc - cp_t_p + r_sfc * cm_t_p;
                float inv_l = 1.0f / (Bl - Al * c_star[r_last - 1u]);
                d_star[r_last] = (El - Al * d_star[r_last - 1u]) * inv_l;
            }

            // Backward Thomas sweep + flux accumulation into sw_up_out / sw_dn_out (bottom-up!)
            float y_next = 0.0f;
            for (int in = int(N) - 1; in >= 0; --in) {
                uint n = uint(in);
                float y2 = (n == N - 1u) ? d_star[2u * N - 1u] : (d_star[2u * n + 1u] - c_star[2u * n + 1u] * y_next);
                float y1 = d_star[2u * n] - c_star[2u * n] * y2;
                y_next = y1;

                uint nidx = n * M + col;
                float G = lw_up_out[nidx];
                float E = lw_dn_out[nidx];
                float att_b = q_rad_3d[nidx];
                float cp_c = q_rad_3d[nq1 + nidx];
                float cm_c = q_rad_3d[nq2 + nidx];

                float e1 = 1.0f + G * E;
                float e2 = 1.0f - G * E;
                float e3 = G + E;
                float e4 = G - E;
                float cp_t = cp_c * att_b;
                float cm_t = cm_c * att_b;

                float f_dir = mu0_ts * f_beam0 * att_b;
                float f_up_b = max(y1 * e1 + y2 * e2 + cp_t, 0.0f);
                float f_dn_b = max(y1 * e3 + y2 * e4 + cm_t + f_dir, 0.0f);

                uint k_bot = N - 1u - n;
                uint out_b = k_bot * M + col;
                if (is_sw1) {
                    sw_up_out[out_b] = f_up_b;
                    sw_dn_out[out_b] = f_dn_b;
                    if (n == N - 1u) {
                        float sd = max(f_dir, 0.0f);
                        sfc_out[0u * M + col] = sd;
                        sfc_out[1u * M + col] = max(f_dn_b - sd, 0.0f);
                        sfc_out[4u * M + col] = PAR_FRAC_SW1 * f_dn_b;
                    }
                    if (n == 0u) {
                        uint out_t = N * M + col;
                        sw_up_out[out_t] = max(y1 * e3 - y2 * e4 + cp_c, 0.0f);
                        sw_dn_out[out_t] = mu0_ts * f_beam0;
                    }
                } else {
                    sw_up_out[out_b] += f_up_b;
                    sw_dn_out[out_b] += f_dn_b;
                    if (n == N - 1u) {
                        float sd = max(f_dir, 0.0f);
                        sfc_out[2u * M + col] = sd;
                        sfc_out[3u * M + col] = max(f_dn_b - sd, 0.0f);
                    }
                    if (n == 0u) {
                        uint out_t = N * M + col;
                        sw_up_out[out_t] += max(y1 * e3 - y2 * e4 + cp_c, 0.0f);
                        sw_dn_out[out_t] += mu0_ts * f_beam0;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // B. Longwave Band 1 + Band 2 (Exact decoupled 1-pass exponential)
    // ------------------------------------------------------------------
    if (!do_lw) {
        for (uint k = 0u; k <= N; ++k) {
            lw_up_out[k * M + col] = 0.0f;
            lw_dn_out[k * M + col] = 0.0f;
        }
    } else {
    float has_co2_val = 0.0f;
    bool has_co2 = (co2_ppmv > 0.0f);
    (void)has_co2_val;
    float co2_ratio = max(co2_ppmv, 1.0f) / CO2_PREIND;
    float ln_co2 = log(co2_ratio);
    float co2_w1 = has_co2 ? max(0.02f, 0.85f + 0.22f * ln_co2) : 0.0f;
    float co2_strat = has_co2 ? (0.22f * max(0.20f, 1.0f + 0.35f * ln_co2)) : 0.0f;
    float co2_w2 = has_co2 ? max(0.0f, 0.015f + 0.024f * ln_co2) : 0.0f;
    float p_ref2 = P_REF * P_REF;

    float k_ice_nw = 0.83f * (0.00324f + 1.033f / re_ice_um);
    float k_ice_win = 0.83f * (0.00160f + 1.166f / re_ice_um);
    float k_liq_lw = 0.83f * 0.090f;

    float dn1 = 0.0f;
    float dn2 = 0.0f;
    lw_dn_out[N * M + col] = 0.0f;

    float t_w_top = max(temp_w[N * M + col], 100.0f);
    float t2 = t_w_top * t_w_top;
    float eb_top = STEFAN_B * (t2 * t2);

    for (uint n = 0u; n < N; ++n) {
        uint k = N - 1u - n;
        uint idx = k * M + col;
        float pk = pres_c[idx];
        float tk = temp_c[idx];
        float dzk = dz_c[k * dz_cols + dz_col];
        float rhok = rho_d_c[idx];
        float dm_dry = rhok * dzk;
        float qvk = max(qv_c[idx], 0.0f);

        float p_top_w = pres_w[(k + 1u) * M + col];
        float p_bot_w = pres_w[k * M + col];
        float dp_pa = max(p_bot_w - p_top_w, 1.0f);
        float dp2_norm = max(p_bot_w * p_bot_w - p_top_w * p_top_w, 0.0f) / p_ref2;

        float pr = pk / P_REF;
        float dtau_wv1 = 0.30f * pow(max(pr, 1.0e-4f), 0.55f) * qvk * dm_dry;
        float strat_core = co2_strat * exp(-pk / 10000.0f) * sqrt(max(10000.0f / max(pk, 50.0f), 1.0f));
        float dtau_co2_1 = has_co2 ? (co2_w1 * dp2_norm + (0.020f + strat_core) * (dp_pa / P_REF)) : 0.0f;

        float e_vap = (qvk * pk) / (EPS_WATER + qvk);
        float t_cont = exp(min(1800.0f * (1.0f / max(tk, 190.0f) - 1.0f / 296.0f), 8.0f));
        float dtau_wv2 = (0.45f * (e_vap / P_REF) * t_cont + 0.0025f * pr) * qvk * dm_dry;
        float dtau_co2_2 = co2_w2 * dp2_norm;

        float lwp = 1000.0f * max(qc_c[idx], 0.0f) * dm_dry;
        float iwp = 1000.0f * max(qi_c[idx], 0.0f) * dm_dry;
        float k_inw_k = k_ice_nw;
        float k_iwin_k = k_ice_win;
        if (has_re_buf) {
            float re_ik_lw = max(re_2_buf[N * M + idx], 2.0f);
            k_inw_k = 0.83f * (0.00324f + 1.033f / re_ik_lw);
            k_iwin_k = 0.83f * (0.00160f + 1.166f / re_ik_lw);
        }
        float tau_lw1 = dtau_wv1 + dtau_co2_1 + chi_lw * (k_liq_lw * lwp + k_inw_k * iwp);
        float tau_lw2 = dtau_wv2 + dtau_co2_2 + chi_lw * (k_liq_lw * lwp + k_iwin_k * iwp);

        if (o3_lw_cpl) {
            float o3_v;
            if (has_o3) {
                o3_v = max(o3_vmr_c[idx], 0.0f);
            } else {
                float p_hpa = max(pk * 0.01f, 1.0e-3f);
                o3_v = O3_G1 * pow(p_hpa, O3_G2) * exp(-p_hpa / O3_G3) * 1.0e-6f;
            }
            tau_lw2 += 4.5f * o3_v * (48.0f / 28.964f) * dm_dry;
        }
        if (has_dust) {
            float dm_dust = max(q_dust_c[idx], 0.0f) * dm_dry;
            tau_lw1 += DUST_K_LW1 * dm_dust;
            tau_lw2 += DUST_K_LW2 * dm_dust;
        }

        float t_w_bot = max(temp_w[k * M + col], 100.0f);
        float tb2 = t_w_bot * t_w_bot;
        float eb_bot = STEFAN_B * (tb2 * tb2);

        // Band 1
        float two_t1 = min(2.0f * max(tau_lw1, 0.0f), 50.0f);
        float e1 = exp(-two_t1);
        float om_e1 = _rad_neg_expm1_neg(two_t1);
        float alpha1 = (two_t1 > 1.0e-3f) ? (om_e1 / two_t1) : (1.0f - 0.5f * two_t1 + (1.0f / 6.0f) * two_t1 * two_t1);
        float w1_1 = 1.0f - alpha1;
        float w2_1 = max(alpha1 - e1, 0.0f);
        float f0_1 = LW_NONWIN_FRAC * eb_top;
        float fb_1 = LW_NONWIN_FRAC * eb_bot;
        dn1 = dn1 * e1 + w2_1 * f0_1 + w1_1 * fb_1;

        // Band 2
        float two_t2 = min(2.0f * max(tau_lw2, 0.0f), 50.0f);
        float e2 = exp(-two_t2);
        float om_e2 = _rad_neg_expm1_neg(two_t2);
        float alpha2 = (two_t2 > 1.0e-3f) ? (om_e2 / two_t2) : (1.0f - 0.5f * two_t2 + (1.0f / 6.0f) * two_t2 * two_t2);
        float w1_2 = 1.0f - alpha2;
        float w2_2 = max(alpha2 - e2, 0.0f);
        float f0_2 = LW_WINDOW_FRAC * eb_top;
        float fb_2 = LW_WINDOW_FRAC * eb_bot;
        dn2 = dn2 * e2 + w2_2 * f0_2 + w1_2 * fb_2;

        lw_dn_out[k * M + col] = max(dn1, 0.0f) + max(dn2, 0.0f);

        c_star[n] = e1;
        c_star[RAD_MAX_NZ + n] = e2;
        d_star[n] = w1_1 * f0_1 + w2_1 * fb_1;
        d_star[RAD_MAX_NZ + n] = w1_2 * f0_2 + w2_2 * fb_2;

        eb_top = eb_bot;
    }

    float ts_c = max(t_sfc[col], 100.0f);
    float ts2 = ts_c * ts_c;
    float eb_sfc = STEFAN_B * (ts2 * ts2);
    float r_lw = 1.0f - emiss_sfc;
    float up1 = emiss_sfc * LW_NONWIN_FRAC * eb_sfc + r_lw * dn1;
    float up2 = emiss_sfc * LW_WINDOW_FRAC * eb_sfc + r_lw * dn2;
    lw_up_out[col] = max(up1, 0.0f) + max(up2, 0.0f);

    for (int in = int(N) - 1; in >= 0; --in) {
        uint n = uint(in);
        up1 = up1 * c_star[n] + d_star[n];
        up2 = up2 * c_star[RAD_MAX_NZ + n] + d_star[RAD_MAX_NZ + n];
        uint k_top = N - n;
        lw_up_out[k_top * M + col] = max(up1, 0.0f) + max(up2, 0.0f);
    }
    } // end do_lw

    // ------------------------------------------------------------------
    // C. Bottom-up Radiative Heating Rates [3, nz, M]
    // ------------------------------------------------------------------
    uint plane = N * M;
    uint plane2 = 2u * plane;
    float fnet_sw_prev = sw_up_out[col] - sw_dn_out[col];
    float fnet_lw_prev = lw_up_out[col] - lw_dn_out[col];
    for (uint k = 0u; k < N; ++k) {
        uint idx = k * M + col;
        uint up_idx = (k + 1u) * M + col;
        float fnet_sw_cur = sw_up_out[up_idx] - sw_dn_out[up_idx];
        float fnet_lw_cur = lw_up_out[up_idx] - lw_dn_out[up_idx];
        float dzk = dz_c[k * dz_cols + dz_col];
        float cp_lay = CP_D * max(rho_d_c[idx] * dzk, 1.0e-5f);
        float qsw = -(fnet_sw_cur - fnet_sw_prev) / cp_lay;
        float qlw = -(fnet_lw_cur - fnet_lw_prev) / cp_lay;
        q_rad_3d[idx] = qsw;
        q_rad_3d[plane + idx] = qlw;
        q_rad_3d[plane2 + idx] = qsw + qlw;
        fnet_sw_prev = fnet_sw_cur;
        fnet_lw_prev = fnet_lw_cur;
    }
}

inline float rad_ckd_planck_tail(float nu, float inv_t, float c2, bool is_upper) {
    if (nu <= 0.0f) return is_upper ? 0.0f : 1.0f;
    float x = (c2 * nu) * inv_t;
    float acc = 0.0f;
    constexpr float inv_n4[6] = {1.0f, 0.0625f, 0.012345679f, 0.00390625f, 0.0016f, 0.00077160494f};
    for (uint i = 0u; i < 6u; ++i) {
        float nx = float(i + 1u) * x;
        float e = exp(-min(nx, 60.0f));
        acc += e * inv_n4[i] * (((nx + 3.0f) * nx + 6.0f) * nx + 6.0f);
    }
    return clamp(0.15398973382026505f * acc, 0.0f, 1.0f);
}

inline float rad_ckd_band_frac(float nu1, float nu2, float temp_k, float c2) {
    float inv_t = 1.0f / max(temp_k, 100.0f);
    float f1 = rad_ckd_planck_tail(nu1, inv_t, c2, false);
    float f2 = rad_ckd_planck_tail(nu2, inv_t, c2, true);
    return max(f1 - f2, 0.0f);
}

kernel void rad_ckd_col(
    device const float* pres_c       [[buffer(0)]],
    device const float* pres_w       [[buffer(1)]],
    device const float* temp_c       [[buffer(2)]],
    device const float* temp_w       [[buffer(3)]],
    device const float* dz_c         [[buffer(4)]],
    device const float* rho_d_c      [[buffer(5)]],
    device const float* qv_c         [[buffer(6)]],
    device const float* qc_c         [[buffer(7)]],
    device const float* qi_c         [[buffer(8)]],
    device const float* q_dust_c     [[buffer(9)]],
    device const float* o3_vmr_c     [[buffer(10)]],
    device const float* re_liq_c     [[buffer(11)]],
    device const float* re_ice_c     [[buffer(12)]],
    device const float* sfc_in       [[buffer(13)]],
    device float* sw_up_out          [[buffer(14)]],
    device float* sw_dn_out          [[buffer(15)]],
    device float* lw_up_out          [[buffer(16)]],
    device float* lw_dn_out          [[buffer(17)]],
    device float* q_rad_3d           [[buffer(18)]],
    device float* sfc_out            [[buffer(19)]],
    device const float* tbl          [[buffer(20)]],
    constant ulong4& u_p             [[buffer(21)]],
    constant float4& f_p0            [[buffer(22)]],
    constant float4& f_p1            [[buffer(23)]],
    uint col                         [[thread_position_in_grid]]
) {
    uint N = uint(u_p.x);
    uint M = uint(u_p.y);
    uint dz_cols = uint(u_p.z);
    uint flags = uint(u_p.w);
    if (col >= M || N == 0u || N > RAD_MAX_NZ) return;

    bool has_dust   = (flags & 1u) != 0u;
    bool has_o3     = (flags & 2u) != 0u;
    bool o3_lw_cpl  = (flags & 4u) != 0u;
    bool has_re_l3d = (flags & 8u) != 0u;
    bool has_re_i3d = (flags & 16u) != 0u;

    uint dz_col = (dz_cols == 1u) ? 0u : col;

    // Unpack physical constants from tbl[820..837]
    float STEFAN_B   = tbl[820];
    float O3_G1      = tbl[821];
    float O3_G2      = tbl[822];
    float O3_G3      = tbl[823];
    float CP_D       = tbl[824];
    (void)tbl[825]; // CP_V unused (dry-air enthalpy unification)
    float EPS_WATER  = tbl[826];
    float P_REF      = tbl[827];
    float GRAVITY    = tbl[828];
    float O2_VMR     = tbl[829];
    float C2_PLANCK  = tbl[830];
    float LW_DIFF    = tbl[831];
    float SW1_PAR_F  = tbl[832];
    float R_CO2      = tbl[833];
    float R_O3       = tbl[834];
    float R_CH4      = tbl[835];
    float R_N2O      = tbl[836];
    float R_O2       = tbl[837];

    float co2_ppmv   = max(f_p0.x, 0.0f);
    float ch4_ppmv   = max(f_p0.y, 0.0f);
    float n2o_ppmv   = max(f_p0.z, 0.0f);
    float chi_sw     = f_p0.w;
    float re_l_sc    = clamp(f_p1.x, 3.0f, 40.0f);
    float re_i_sc    = clamp(f_p1.y, 10.0f, 150.0f);
    float chi_lw     = (f_p1.z > 0.0f) ? f_p1.z : 1.0f;

    float co2_mass_f = co2_ppmv * 1.0e-6f * R_CO2;
    float ch4_mass_f = ch4_ppmv * 1.0e-6f * R_CH4;
    float n2o_mass_f = n2o_ppmv * 1.0e-6f * R_N2O;
    float o2_mass_f  = O2_VMR * R_O2;

    float ts_c       = max(sfc_in[0u * M + col], 100.0f);
    float alb_vis_d  = clamp(sfc_in[1u * M + col], 0.0f, 1.0f);
    float alb_nir_d  = clamp(sfc_in[2u * M + col], 0.0f, 1.0f);
    float alb_vis_f  = clamp(sfc_in[3u * M + col], 0.0f, 1.0f);
    float alb_nir_f  = clamp(sfc_in[4u * M + col], 0.0f, 1.0f);
    float mu0_in     = sfc_in[5u * M + col];
    float s_toa_col  = sfc_in[6u * M + col];
    float emiss_sfc  = clamp(sfc_in[7u * M + col], 0.0f, 1.0f);

    float c_star[2 * RAD_MAX_NZ];
    float d_star[2 * RAD_MAX_NZ];

    // Zero SW outputs up front
    for (uint k = 0u; k <= N; ++k) {
        sw_up_out[k * M + col] = 0.0f;
        sw_dn_out[k * M + col] = 0.0f;
    }
    float s_vis_dir = 0.0f, s_vis_dif = 0.0f;
    float s_nir_dir = 0.0f, s_nir_dif = 0.0f;
    float s_par_wm2 = 0.0f;

    // ------------------------------------------------------------------
    // A. Shortwave 6-Band (18 g-point) Delta-Quadrature Two-Stream
    // ------------------------------------------------------------------
    bool is_day = (mu0_in > 1.0e-4f) && (s_toa_col > 1.0e-4f);
    if (is_day) {
        float mu0_safe = max(mu0_in, 1.0e-3f);
        float mu0_ts   = max(mu0_in, 1.0e-4f);
        float inv_mu0  = 1.0f / mu0_ts;
        float sqrt3    = 1.7320508075688772f;
        uint nq1       = N * M;
        uint nq2       = 2u * nq1;

        // Overhead O3 mass above model top
        uint k_toa = N - 1u;
        uint idx_toa = k_toa * M + col;
        float o3_top;
        if (has_o3) {
            o3_top = max(o3_vmr_c[idx_toa], 0.0f);
        } else {
            float ph = max(pres_c[idx_toa] * 0.01f, 1.0e-3f);
            o3_top = O3_G1 * pow(ph, O3_G2) * exp(-ph / O3_G3) * 1.0e-6f;
        }
        float p_top_w = pres_w[N * M + col];
        float p_top_hpa = max(p_top_w * 0.01f, 0.0f);
        float o3_corr = 1.0f + min(p_top_hpa / (O3_G3 * (O3_G2 + 2.0f)), 0.8f);
        float u_o3_above = (o3_top * R_O3 * (p_top_w / GRAVITY) * o3_corr) / (O3_G2 + 1.0f);

        for (uint g_idx = 0u; g_idx < 18u; ++g_idx) {
            uint goff = 640u + 10u * g_idx;
            uint b    = uint(tbl[goff] + 0.5f);
            float w_g = tbl[goff + 1u];
            float ko  = tbl[goff + 2u];
            float kh  = tbl[goff + 3u];
            float gh  = tbl[goff + 4u];
            float kc  = tbl[goff + 5u];
            float gc  = tbl[goff + 6u];
            float km  = tbl[goff + 7u];
            float gm  = tbl[goff + 8u];
            float ko2 = tbl[goff + 9u];

            float f_beam0 = (w_g * tbl[538u + b]) * s_toa_col;
            if (ko > 0.0f) {
                f_beam0 *= exp(-min(ko * u_o3_above / mu0_safe, 40.0f));
            }
            if (f_beam0 <= 1.0e-6f) continue;

            bool is_vis = (b <= 1u);
            float r_dir = is_vis ? alb_vis_d : alb_nir_d;
            float r_sfc = is_vis ? alb_vis_f : alb_nir_f;

            float ray0 = tbl[544u + b];
            float la = tbl[550u + b], lb = tbl[556u + b], lc = tbl[562u + b], ld = tbl[568u + b], le = tbl[574u + b], lf = tbl[580u + b];
            float ia = tbl[586u + b], ib = tbl[592u + b], ic = tbl[598u + b], id = tbl[604u + b], ie = tbl[610u + b], i_f = tbl[616u + b];
            float dk = tbl[622u + b], ds = tbl[628u + b], da = tbl[634u + b];

            float tau_cum = 0.0f;
            float att_prev = 1.0f;
            float e1_p = 1.0f, e2_p = 1.0f, e3_p = 0.0f, e4_p = 0.0f, cp_t_p = 0.0f, cm_t_p = 0.0f;

            for (uint n = 0u; n < N; ++n) {
                uint k = N - 1u - n;
                uint idx = k * M + col;
                float pk = pres_c[idx];
                float dzk = dz_c[k * dz_cols + dz_col];
                float dm_dry = rho_d_c[idx] * dzk;
                float dp_frac = max(pres_w[k * M + col] - pres_w[(k + 1u) * M + col], 1.0f) / P_REF;

                float tau_ray = ray0 * dp_frac;
                float tau_lay = tau_ray;
                float scat_lay = tau_ray;
                float asym_scat_lay = 0.0f;

                float qck = max(qc_c[idx], 0.0f);
                float qik = max(qi_c[idx], 0.0f);
                if (qck > 0.0f) {
                    float rel = has_re_l3d ? clamp(re_liq_c[idx], 3.0f, 40.0f) : re_l_sc;
                    float lwp = 1000.0f * qck * dm_dry;
                    float tl = chi_sw * lwp * (la + lb / rel);
                    float ol = clamp(1.0f - (lc + ld * rel), 0.0f, 0.999999f);
                    float gl = clamp(le + lf * rel, -0.99f, 0.99f);
                    tau_lay += tl;
                    scat_lay += tl * ol;
                    asym_scat_lay += tl * ol * gl;
                }
                if (qik > 0.0f) {
                    float rei = has_re_i3d ? clamp(re_ice_c[idx], 10.0f, 150.0f) : re_i_sc;
                    float iwp = 1000.0f * qik * dm_dry;
                    float ti = chi_sw * iwp * (ia + ib / rei);
                    float oi = clamp(1.0f - (ic + id * rei), 0.0f, 0.999999f);
                    float gi = clamp(ie + i_f * rei, -0.99f, 0.99f);
                    tau_lay += ti;
                    scat_lay += ti * oi;
                    asym_scat_lay += ti * oi * gi;
                }
                if (has_dust) {
                    float qdk = max(q_dust_c[idx], 0.0f);
                    if (qdk > 0.0f) {
                        float td = dk * (qdk * dm_dry);
                        tau_lay += td;
                        scat_lay += td * ds;
                        asym_scat_lay += td * ds * da;
                    }
                }
                if (ko > 0.0f) {
                    float o3v;
                    if (has_o3) {
                        o3v = max(o3_vmr_c[idx], 0.0f);
                    } else {
                        float ph = max(pk * 0.01f, 1.0e-3f);
                        o3v = O3_G1 * pow(ph, O3_G2) * exp(-ph / O3_G3) * 1.0e-6f;
                    }
                    tau_lay += ko * (o3v * R_O3 * dm_dry);
                }
                if (kh > 0.0f) {
                    float qvk = max(qv_c[idx], 0.0f);
                    tau_lay += kh * pow(max((pk + 80.0f) / P_REF, 1.0e-4f), gh) * (qvk * dm_dry);
                }
                if (kc > 0.0f) {
                    tau_lay += kc * pow(max((pk + 150.0f) / P_REF, 1.0e-4f), gc) * (co2_mass_f * dm_dry);
                }
                if (km > 0.0f) {
                    float sf = pow(min(pk / 8000.0f, 1.0f), 0.38f);
                    tau_lay += km * pow(max((pk + 100.0f) / P_REF, 1.0e-4f), gm) * (ch4_mass_f * sf * dm_dry);
                }
                if (ko2 > 0.0f) {
                    tau_lay += ko2 * pow(max(pk / P_REF, 1.0e-4f), 0.85f) * (o2_mass_f * dm_dry);
                }

                float w0 = clamp(scat_lay / max(tau_lay, 1.0e-8f), 0.0f, 0.999999f);
                float g0 = clamp(asym_scat_lay / max(scat_lay, 1.0e-8f), -0.99f, 0.99f);
                float f_del = g0 * g0;
                float denom_del = max(1.0f - w0 * f_del, 1.0e-7f);
                float tau = max(tau_lay * (1.0f - w0 * f_del), 1.0e-7f);
                float w = clamp((w0 * (1.0f - f_del)) / denom_del, 0.0f, 0.999999f);
                float g = (g0 - f_del) / max(1.0f - f_del, 1.0e-7f);

                float gamma1 = 0.5f * sqrt3 * (2.0f - w * (1.0f + g));
                float gamma2 = 0.5f * sqrt3 * w * (1.0f - g);
                float gamma3 = 0.5f * (1.0f - sqrt3 * g * mu0_ts);
                float gamma4 = 1.0f - gamma3;

                float lam_raw = sqrt(max(gamma1 * gamma1 - gamma2 * gamma2, 1.0e-12f));
                float eps_res = 2.0e-3f * max(inv_mu0, 1.0f);
                float diff_res = lam_raw - inv_mu0;
                float lam = (fabs(diff_res) < eps_res)
                    ? (inv_mu0 + ((diff_res >= 0.0f) ? eps_res : -eps_res))
                    : lam_raw;
                float gamma1_s = sqrt(lam * lam + gamma2 * gamma2);
                float big_gamma = gamma2 / (gamma1_s + lam);

                tau_cum += tau;
                float denom_res = (lam - inv_mu0) * (lam + inv_mu0);

                float att_bot = exp(-min(tau_cum * inv_mu0, 60.0f));
                float cp_c = w * f_beam0 * ((gamma1_s - inv_mu0) * gamma3 + gamma4 * gamma2) / denom_res;
                float cm_c = w * f_beam0 * ((gamma1_s + inv_mu0) * gamma4 + gamma2 * gamma3) / denom_res;
                float cp_0 = cp_c * att_prev;
                float cp_t = cp_c * att_bot;
                float cm_0 = cm_c * att_prev;
                float cm_t = cm_c * att_bot;

                float exp_lt = exp(-min(lam * tau, 50.0f));
                float e1 = 1.0f + big_gamma * exp_lt;
                float e2 = 1.0f - big_gamma * exp_lt;
                float e3 = big_gamma + exp_lt;
                float e4 = big_gamma - exp_lt;

                uint nidx = n * M + col;
                lw_up_out[nidx] = big_gamma;
                lw_dn_out[nidx] = exp_lt;
                q_rad_3d[nidx] = att_bot;
                q_rad_3d[nq1 + nidx] = cp_c;
                q_rad_3d[nq2 + nidx] = cm_c;

                if (n == 0u) {
                    float inv_b0 = 1.0f / e1;
                    c_star[0] = (-e2) * inv_b0;
                    d_star[0] = (-cm_0) * inv_b0;
                } else {
                    uint r1 = 2u * n - 1u;
                    float A1 = e1_p * e2 - e3_p * e4;
                    float B1 = e2_p * e2 - e4_p * e4;
                    float D1 = e1 * e4 - e2 * e3;
                    float E1 = (cp_0 - cp_t_p) * e2 + (cm_t_p - cm_0) * e4;
                    float inv1 = 1.0f / (B1 - A1 * c_star[r1 - 1u]);
                    c_star[r1] = D1 * inv1;
                    d_star[r1] = (E1 - A1 * d_star[r1 - 1u]) * inv1;

                    uint r2 = 2u * n;
                    float A2 = e2_p * e3_p - e4_p * e1_p;
                    float B2 = e1_p * e1 - e3_p * e3;
                    float D2 = e3_p * e4 - e1_p * e2;
                    float E2 = e3_p * (cp_0 - cp_t_p) + e1_p * (cm_t_p - cm_0);
                    float inv2 = 1.0f / (B2 - A2 * c_star[r2 - 1u]);
                    c_star[r2] = D2 * inv2;
                    d_star[r2] = (E2 - A2 * d_star[r2 - 1u]) * inv2;
                }

                e1_p = e1; e2_p = e2; e3_p = e3; e4_p = e4;
                cp_t_p = cp_t; cm_t_p = cm_t;
                att_prev = att_bot;
            }

            // Bottom surface row
            {
                uint r_last = 2u * N - 1u;
                float direct_sfc = mu0_ts * f_beam0 * att_prev;
                float Al = e1_p - r_sfc * e3_p;
                float Bl = e2_p - r_sfc * e4_p;
                float El = r_dir * direct_sfc - cp_t_p + r_sfc * cm_t_p;
                float inv_l = 1.0f / (Bl - Al * c_star[r_last - 1u]);
                d_star[r_last] = (El - Al * d_star[r_last - 1u]) * inv_l;
            }

            float y_next = 0.0f;
            for (int in = int(N) - 1; in >= 0; --in) {
                uint n = uint(in);
                float y2 = (n == N - 1u) ? d_star[2u * N - 1u] : (d_star[2u * n + 1u] - c_star[2u * n + 1u] * y_next);
                float y1 = d_star[2u * n] - c_star[2u * n] * y2;
                y_next = y1;

                uint nidx = n * M + col;
                float G = lw_up_out[nidx];
                float E = lw_dn_out[nidx];
                float att_b = q_rad_3d[nidx];
                float cp_c = q_rad_3d[nq1 + nidx];
                float cm_c = q_rad_3d[nq2 + nidx];

                float e1 = 1.0f + G * E;
                float e2 = 1.0f - G * E;
                float e3 = G + E;
                float e4 = G - E;
                float cp_t = cp_c * att_b;
                float cm_t = cm_c * att_b;

                float f_dir = mu0_ts * f_beam0 * att_b;
                float f_up_b = max(y1 * e1 + y2 * e2 + cp_t, 0.0f);
                float f_dn_b = max(y1 * e3 + y2 * e4 + cm_t + f_dir, 0.0f);

                uint k_bot = N - 1u - n;
                uint out_b = k_bot * M + col;
                sw_up_out[out_b] += f_up_b;
                sw_dn_out[out_b] += f_dn_b;
                if (n == N - 1u) {
                    float sd = max(f_dir, 0.0f);
                    float sf_d = max(f_dn_b - sd, 0.0f);
                    if (is_vis) {
                        s_vis_dir += sd;
                        s_vis_dif += sf_d;
                        if (b == 1u) s_par_wm2 += SW1_PAR_F * (sd + sf_d);
                    } else {
                        s_nir_dir += sd;
                        s_nir_dif += sf_d;
                    }
                }
                if (n == 0u) {
                    uint out_t = N * M + col;
                    sw_up_out[out_t] += max(y1 * e3 - y2 * e4 + cp_c, 0.0f);
                    sw_dn_out[out_t] += mu0_ts * f_beam0;
                }
            }
        }
    }
    sfc_out[0u * M + col] = s_vis_dir;
    sfc_out[1u * M + col] = s_vis_dif;
    sfc_out[2u * M + col] = s_nir_dir;
    sfc_out[3u * M + col] = s_nir_dif;
    sfc_out[4u * M + col] = s_par_wm2;

    // ------------------------------------------------------------------
    // B. Longwave 10-Band (32 g-point) Linear-in-tau Absorption Solver
    // ------------------------------------------------------------------
    for (uint k = 0u; k <= N; ++k) {
        lw_up_out[k * M + col] = 0.0f;
        lw_dn_out[k * M + col] = 0.0f;
    }
    if ((flags & 64u) == 0u) {

    float ts2 = ts_c * ts_c;
    float eb_sfc = STEFAN_B * (ts2 * ts2);
    float r_lw = 1.0f - emiss_sfc;

    constexpr uint lw_g_start[10] = {0u, 4u, 7u, 11u, 15u, 19u, 21u, 24u, 26u, 29u};
    constexpr uint lw_g_end[10]   = {4u, 7u, 11u, 15u, 19u, 21u, 24u, 26u, 29u, 32u};

    for (uint b = 0u; b < 10u; ++b) {
        float nu1 = tbl[2u * b];
        float nu2 = tbl[2u * b + 1u];
        float c_self = tbl[20u + b];
        float c_for  = tbl[30u + b];
        float cla = tbl[40u + b], clb = tbl[50u + b];
        float cia = tbl[60u + b], cib = tbl[70u + b];
        float kd_lw = tbl[80u + b];

        float bsfc_b = rad_ckd_band_frac(nu1, nu2, ts_c, C2_PLANCK) * eb_sfc;

        // Precompute band Planck flux at all N+1 interfaces into q_rad_3d[0..N]
        // and band base optical depth (continuum + cloud + dust) into d_star[RAD_MAX_NZ + n]
        for (uint n = 0u; n <= N; ++n) {
            uint kw = N - n;
            float tw = max(temp_w[kw * M + col], 100.0f);
            float tw2 = tw * tw;
            float ebw = STEFAN_B * (tw2 * tw2);
            q_rad_3d[n * M + col] = rad_ckd_band_frac(nu1, nu2, tw, C2_PLANCK) * ebw;
        }
        for (uint n = 0u; n < N; ++n) {
            uint k = N - 1u - n;
            uint idx = k * M + col;
            float pk = pres_c[idx];
            float tk = temp_c[idx];
            float dzk = dz_c[k * dz_cols + dz_col];
            float dm_dry = rho_d_c[idx] * dzk;
            float qvk = max(qv_c[idx], 0.0f);
            float qck = max(qc_c[idx], 0.0f);
            float qik = max(qi_c[idx], 0.0f);

            float p_atm = pk / 101325.0f;
            float e_atm = (qvk * p_atm) / (EPS_WATER + qvk);
            float t_self = exp(clamp(1800.0f * (1.0f / max(tk, 180.0f) - 1.0f / 296.0f), -3.0f, 6.0f));
            float tb = (c_self * e_atm * t_self + c_for * p_atm) * (qvk * dm_dry);
            if (qck > 0.0f) {
                float rel = has_re_l3d ? clamp(re_liq_c[idx], 3.0f, 40.0f) : re_l_sc;
                tb += chi_lw * (cla + clb / rel) * (1000.0f * qck * dm_dry);
            }
            if (qik > 0.0f) {
                float rei = has_re_i3d ? clamp(re_ice_c[idx], 10.0f, 150.0f) : re_i_sc;
                tb += chi_lw * (cia + cib / rei) * (1000.0f * qik * dm_dry);
            }
            if (has_dust) {
                float qdk = max(q_dust_c[idx], 0.0f);
                tb += kd_lw * (qdk * dm_dry);
            }
            d_star[RAD_MAX_NZ + n] = tb;
        }

        // Loop over g-points in band b
        for (uint g_idx = lw_g_start[b]; g_idx < lw_g_end[b]; ++g_idx) {
            uint goff = 90u + 14u * g_idx;
            float w_g = tbl[goff + 1u];
            float kh  = tbl[goff + 2u];
            float gh  = tbl[goff + 3u];
            float kc  = tbl[goff + 4u];
            float gc  = tbl[goff + 5u];
            float pvc = tbl[goff + 6u];
            float btc = tbl[goff + 7u];
            float ko  = tbl[goff + 8u];
            float go  = tbl[goff + 9u];
            float km  = tbl[goff + 10u];
            float gm  = tbl[goff + 11u];
            float kn  = tbl[goff + 12u];
            float gn  = tbl[goff + 13u];

            float cur_dn = 0.0f;
            float fb0 = w_g * q_rad_3d[col];
            for (uint n = 0u; n < N; ++n) {
                uint k = N - 1u - n;
                uint idx = k * M + col;
                float pk = pres_c[idx];
                float tk = temp_c[idx];
                float dzk = dz_c[k * dz_cols + dz_col];
                float dm_dry = rho_d_c[idx] * dzk;

                float tau = d_star[RAD_MAX_NZ + n];
                if (kh > 0.0f) {
                    float qvk = max(qv_c[idx], 0.0f);
                    tau += kh * pow(max((pk + 80.0f) / P_REF, 1.0e-4f), gh) * (qvk * dm_dry);
                }
                if (kc > 0.0f) {
                    float pf = pow(max((pk + pvc) / P_REF, 1.0e-4f), gc);
                    float tf = (btc != 0.0f)
                        ? exp(clamp(btc * ((1.0f / 260.0f) - (1.0f / max(tk, 160.0f))), -4.0f, 4.0f))
                        : 1.0f;
                    tau += (kc * pf * tf) * (co2_mass_f * dm_dry);
                }
                if (ko > 0.0f && o3_lw_cpl) {
                    float o3v;
                    if (has_o3) {
                        o3v = max(o3_vmr_c[idx], 0.0f);
                    } else {
                        float ph = max(pk * 0.01f, 1.0e-3f);
                        o3v = O3_G1 * pow(ph, O3_G2) * exp(-ph / O3_G3) * 1.0e-6f;
                    }
                    tau += ko * pow(max((pk + 120.0f) / P_REF, 1.0e-4f), go) * (o3v * R_O3 * dm_dry);
                }
                if (km > 0.0f || kn > 0.0f) {
                    float sf = pow(min(pk / 8000.0f, 1.0f), 0.38f);
                    float pn = max((pk + 100.0f) / P_REF, 1.0e-4f);
                    if (km > 0.0f) tau += km * pow(pn, gm) * (ch4_mass_f * sf * dm_dry);
                    if (kn > 0.0f) tau += kn * pow(pn, gn) * (n2o_mass_f * sf * dm_dry);
                }

                float dtau = clamp(LW_DIFF * tau, 0.0f, 50.0f);
                float exp_lt = exp(-dtau);
                float om_e = _rad_neg_expm1_neg(dtau);
                float alpha = (dtau > 1.0e-3f) ? (om_e / dtau) : (1.0f - 0.5f * dtau + (1.0f / 6.0f) * dtau * dtau);
                float w1 = 1.0f - alpha;
                float w2 = max(alpha - exp_lt, 0.0f);

                float fb1 = w_g * q_rad_3d[(n + 1u) * M + col];
                cur_dn = cur_dn * exp_lt + (w2 * fb0 + w1 * fb1);
                c_star[n] = exp_lt;
                d_star[n] = w1 * fb0 + w2 * fb1;
                lw_dn_out[k * M + col] += cur_dn;
                fb0 = fb1;
            }

            float cur_up = emiss_sfc * (w_g * bsfc_b) + r_lw * cur_dn;
            lw_up_out[col] += cur_up;
            for (int in = int(N) - 1; in >= 0; --in) {
                uint n = uint(in);
                cur_up = cur_up * c_star[n] + d_star[n];
                uint k_top = N - n;
                lw_up_out[k_top * M + col] += cur_up;
            }
        }
    }
    } // end do_lw

    // ------------------------------------------------------------------
    // C. Bottom-up Radiative Heating Rates [3, nz, M]
    // ------------------------------------------------------------------
    uint plane = N * M;
    uint plane2 = 2u * plane;
    float fnet_sw_prev = sw_up_out[col] - sw_dn_out[col];
    float fnet_lw_prev = lw_up_out[col] - lw_dn_out[col];
    for (uint k = 0u; k < N; ++k) {
        uint idx = k * M + col;
        uint up_idx = (k + 1u) * M + col;
        float fnet_sw_cur = sw_up_out[up_idx] - sw_dn_out[up_idx];
        float fnet_lw_cur = lw_up_out[up_idx] - lw_dn_out[up_idx];
        float dzk = dz_c[k * dz_cols + dz_col];
        float cp_lay = CP_D * max(rho_d_c[idx] * dzk, 1.0e-5f);
        float qsw = -(fnet_sw_cur - fnet_sw_prev) / cp_lay;
        float qlw = -(fnet_lw_cur - fnet_lw_prev) / cp_lay;
        q_rad_3d[idx] = qsw;
        q_rad_3d[plane + idx] = qlw;
        q_rad_3d[plane2 + idx] = qsw + qlw;
        fnet_sw_prev = fnet_sw_cur;
        fnet_lw_prev = fnet_lw_cur;
    }
}

inline float2 sfc_dai_band(
    float lc_dir, float lc_dif, float mu_s, float omega,
    float g_mu, float mu_bar, float phi1, float phi2,
    float alb_g_dir, float alb_g_dif
) {
    float k_opt = g_mu / mu_s;
    float beta = 0.5f;
    float b_ss = max(g_mu + mu_s * phi2, 1.0e-4f);
    float a_ss = max(mu_s * phi1, 1.0e-5f);
    float tmp_as = 0.5f * omega * (g_mu / b_ss) * (1.0f - (a_ss / b_ss) * aoba_log1p_f(b_ss / a_ss));
    float beta_0 = clamp(((1.0f + mu_bar * k_opt) * tmp_as) / max(omega * mu_bar * k_opt, 1.0e-5f), 0.05f, 0.95f);

    float b = 1.0f - (1.0f - beta) * omega;
    float c = omega * beta;
    float h = sqrt(b * b - c * c) / mu_bar;
    float p1 = b + mu_bar * h;
    float p2 = b - mu_bar * h;

    // Diffuse (overflow-free s1-scaled Sellers 1985 / Dai et al. 2004 solution)
    float q1_dif = 1.0f - alb_g_dif * p1 / c;
    float q2_dif = 1.0f - alb_g_dif * p2 / c;
    float s1_d = exp(-min(h * lc_dif, 40.0f));
    float d1_sc = p1 * q2_dif - p2 * q1_dif * (s1_d * s1_d);
    float d1_safe = (fabs(d1_sc) < 1.0e-7f) ? 1.0e-7f : d1_sc;
    float h7 = c * q2_dif / d1_safe;
    float h8_over_s1 = -c * q1_dif * s1_d / d1_safe;
    float alb_dif = clamp(h7 + s1_d * h8_over_s1, 0.0f, 1.0f);

    // Direct (exact 2x2 Cramer solution in overflow-free s1-scaled form)
    float s1 = exp(-min(h * lc_dir, 40.0f));
    float s2 = exp(-min(k_opt * lc_dir, 40.0f));
    float mk = mu_bar * k_opt;
    float sigma_raw = mk * mk - (b * b - c * c);
    float k_reg = (fabs(sigma_raw) < 1.0e-4f) ? (k_opt + 2.0e-4f) : k_opt;
    float mk_reg = mu_bar * k_reg;
    float sigma = mk_reg * mk_reg - (b * b - c * c);
    float d_coef = omega * mk_reg * beta_0;
    float f_coef = omega * mk_reg * (1.0f - beta_0);
    float h1 = -d_coef * (b - mk_reg) - c * f_coef;
    float h4 = -f_coef * (b + mk_reg) - c * d_coef;

    float q1_dir = 1.0f - alb_g_dir * p1 / c;
    float q2_dir = 1.0f - alb_g_dir * p2 / c;
    float d2_sc = p1 * q2_dir - p2 * q1_dir * (s1 * s1);
    float d2_safe = (fabs(d2_sc) < 1.0e-7f) ? 1.0e-7f : d2_sc;
    float r1 = -c * h4 / sigma;
    float r2 = (alb_g_dir * (1.0f + h4 / sigma) - h1 / sigma) * s2;
    float h2 = (r1 * q2_dir - p2 * r2 * s1) / d2_safe;
    float h3_over_s1 = (p1 * r2 - r1 * q1_dir * s1) / d2_safe;
    float alb_dir = clamp(h1 / sigma + h2 + s1 * h3_over_s1, 0.0f, 1.0f);
    return float2(alb_dir, alb_dif);
}

kernel void surface_albedos_col(
    device const int* surf_type      [[buffer(0)]],
    device const float* swe_land     [[buffer(1)]],
    device const float* swe_max      [[buffer(2)]],
    device const float* sigma_topo   [[buffer(3)]],
    device const float* snow_age     [[buffer(4)]],
    device const float* w_liq_top    [[buffer(5)]],
    device const float* h_canopy     [[buffer(6)]],
    device const float* lai          [[buffer(7)]],
    device const float* m_seaice     [[buffer(8)]],
    device const float* swe_seaice   [[buffer(9)]],
    device const float* mu0          [[buffer(10)]],
    device const float* chi_leaf_in  [[buffer(11)]],
    device const float* bc_snow_in   [[buffer(12)]],
    device const float* dust_snow_in [[buffer(13)]],
    device const float* f_crop_in    [[buffer(14)]],
    device const float* f_past_in    [[buffer(15)]],
    device float* out_8              [[buffer(16)]],
    device const float* sfc_consts   [[buffer(17)]],
    constant ulong4& u_dim           [[buffer(18)]],  // [M, flags(has_chi|pond<<1|sn_can<<2|tsi<<3|fice<<4|tex<<5|tgnd<<6), has_imp, has_lulcc]
    device const float* f_pond_in    [[buffer(19)]],
    device const float* w_sn_can_in  [[buffer(20)]],
    device const float* t_seaice_in  [[buffer(21)]],
    device const float* f_ice_prog_in [[buffer(22)]],
    device const float* soil_tex_top [[buffer(23)]],  // [3, M]: sand0, clay0, f_org0
    device const float* t_gnd_in     [[buffer(24)]],
    uint col                         [[thread_position_in_grid]]
) {
    uint M = uint(u_dim.x);
    if (col >= M) return;
    bool has_chi = (uint(u_dim.y) & 1u) != 0u;
    bool has_pond = (uint(u_dim.y) & 2u) != 0u;
    bool has_sn_can = (uint(u_dim.y) & 4u) != 0u;
    bool has_tsi = (uint(u_dim.y) & 8u) != 0u;
    bool has_fice_prog = (uint(u_dim.y) & 16u) != 0u;
    bool has_tex = (uint(u_dim.y) & 32u) != 0u;
    bool has_tgnd = (uint(u_dim.y) & 64u) != 0u;
    bool has_imp = (uint(u_dim.z) != 0u);
    bool has_lulcc = (uint(u_dim.w) != 0u);

    float ALB_SN_VN   = sfc_consts[0];
    float ALB_SN_NN   = sfc_consts[1];
    float ALB_SN_VO   = sfc_consts[2];
    float ALB_SN_NO   = sfc_consts[3];
    float RHO_SNOW    = sfc_consts[4];
    float SOIL_POR    = sfc_consts[5];
    float MC_ICE_CR   = sfc_consts[6];
    float ALB_SI_V    = sfc_consts[7];
    float ALB_SI_N    = sfc_consts[8];
    float L_SCAT_V    = sfc_consts[9];
    float L_SCAT_N    = sfc_consts[10];
    float L_CROWN_MIN = sfc_consts[11];
    float CHI_MIN     = sfc_consts[12];
    float CHI_MAX     = sfc_consts[13];
    float SNICAR_K_BC = sfc_consts[14];
    float SNICAR_K_DU = sfc_consts[15];
    float ALB_SI_CV   = sfc_consts[16];
    float ALB_SI_CN   = sfc_consts[17];

    int st = surf_type[col];
    bool is_ocean = (st == 0);
    bool is_ice = (st == 2);

    float mu_in = mu0[col];
    float sn = max(swe_land[col], 0.0f);
    float sn_max = max(swe_max[col], sn + 1.0e-4f);
    float n_melt = 200.0f / clamp(sigma_topo[col], 10.0f, 1000.0f);
    float ratio = clamp(sn / max(sn_max, 1.0f), 0.0f, 1.0f);
    float f_acc = tanh(sn / 25.0f);
    float theta_acos = acos(clamp(2.0f * ratio - 1.0f, -1.0f + 1.0e-6f, 1.0f - 1.0e-6f)) / 3.141592653589793f;
    float f_abl = 1.0f - pow(clamp(theta_acos, 0.0f, 1.0f), n_melt);
    float a_sn = (sn <= 1.0e-3f) ? 0.0f : clamp(min(f_acc, f_abl), 0.0f, 1.0f);
    if (is_ice) a_sn = 1.0f;

    float snow_depth = swe_land[col] / RHO_SNOW;
    float h0 = h_canopy[col];
    float h_buried = max(h0 - snow_depth, 0.0f);
    float lai_0 = lai[col];
    float lai_buried = lai_0 * (h_buried / max(h0, 0.05f));
    float h_exp = (1.0f - a_sn) * h0 + a_sn * h_buried;
    float lai_exp = (1.0f - a_sn) * lai_0 + a_sn * lai_buried;

    float d_frac = 0.0f;
    if (has_imp) {
        float bc_m = max(bc_snow_in[col], 0.0f);
        float du_m = max(dust_snow_in[col], 0.0f);
        float tau_imp = SNICAR_K_BC * bc_m + SNICAR_K_DU * du_m;
        d_frac = 0.45f * (tau_imp / (1.0f + tau_imp));
    }

    float alb_vd, alb_vf, alb_nd, alb_nf, f_ice;
    if (is_ocean) {
        float m_si_p = max(m_seaice[col], 0.0f);
        float f_ice_lin = clamp(m_si_p / max(MC_ICE_CR, 1.0e-6f), 0.0f, 1.0f);
        f_ice = (has_fice_prog && m_si_p > 1.0e-6f) ? clamp(f_ice_prog_in[col], 0.0f, 1.0f) : f_ice_lin;
        float mu = clamp(mu_in, 0.01f, 1.0f);
        float ocn_dir = clamp(0.026f / (pow(mu, 1.7f) + 0.065f) + 0.15f * (mu - 0.1f) * (mu - 0.5f) * (mu - 1.0f), 0.02f, 0.40f);
        float ocn_dif = 0.06f;
        float swe_on_ice = max(swe_seaice[col], 0.0f) / max(f_ice, 1.0e-3f);
        float f_sn_ice = tanh(swe_on_ice / 15.0f);
        float fp = has_pond ? clamp(f_pond_in[col], 0.0f, 0.12f) : 0.0f;
        float w_melt_si = has_tsi ? clamp((t_seaice_in[col] - (273.15f - 2.0f)) * 0.5f, 0.0f, 1.0f) : 1.0f;
        float fp_eff = fp * w_melt_si;
        float si_v_eff = ALB_SI_CV + w_melt_si * (ALB_SI_V - ALB_SI_CV);
        float si_n_eff = ALB_SI_CN + w_melt_si * (ALB_SI_N - ALB_SI_CN);
        float w_wet_sn = has_tsi ? clamp((t_seaice_in[col] - (273.15f - 1.5f)) / 1.5f, 0.0f, 1.0f) : 0.0f;
        float alb_sn_vi = ALB_SN_VN - 0.12f * w_wet_sn;
        float alb_sn_ni = ALB_SN_NN - 0.15f * w_wet_sn;
        float bare_vis = (1.0f - fp_eff) * si_v_eff + fp_eff * 0.27f;
        float bare_nir = (1.0f - fp_eff) * si_n_eff + fp_eff * 0.08f;
        float ice_vis = ((1.0f - f_sn_ice) * bare_vis + f_sn_ice * alb_sn_vi) * (1.0f - d_frac);
        float ice_nir = (1.0f - f_sn_ice) * bare_nir + f_sn_ice * alb_sn_ni;
        alb_vd = (1.0f - f_ice) * ocn_dir + f_ice * ice_vis;
        alb_vf = (1.0f - f_ice) * ocn_dif + f_ice * ice_vis;
        alb_nd = (1.0f - f_ice) * ocn_dir + f_ice * ice_nir;
        alb_nf = (1.0f - f_ice) * ocn_dif + f_ice * ice_nir;
    } else {
        f_ice = 0.0f;
        float sn_vd, sn_vf, sn_nd, sn_nf;
        if (is_ice && (sn <= 1.0e-2f)) {
            float w_abl = has_tgnd ? clamp((t_gnd_in[col] - (273.15f - 3.0f)) * (1.0f / 3.0f), 0.0f, 1.0f) : 1.0f;
            float gv = 0.85f - 0.30f * w_abl;
            float gn = 0.60f - 0.25f * w_abl;
            sn_vd = gv * (1.0f - d_frac);
            sn_vf = sn_vd;
            sn_nd = gn;
            sn_nf = gn;
        } else {
            float sage = snow_age[col];
            float f_alb = clamp(sage / (1.0f + max(sage, 0.0f)), 0.0f, 0.999f);
            float vis0 = ALB_SN_VN + f_alb * (ALB_SN_VO - ALB_SN_VN);
            float nir0 = ALB_SN_NN + f_alb * (ALB_SN_NO - ALB_SN_NN);
            float mu_c = clamp(mu_in, 0.0f, 1.0f);
            float om_mu = 1.0f - mu_c;
            float om_mu2 = om_mu * om_mu;
            float zen_dir = 0.4f * om_mu2 * om_mu2 * om_mu;
            float zen_dif = 0.4f * 0.0058176653f;  // (1 - cos(50 deg))^5
            sn_vd = clamp(vis0 + (1.0f - vis0) * zen_dir, 0.05f, 0.98f) * (1.0f - d_frac);
            sn_vf = clamp(vis0 + (1.0f - vis0) * zen_dif, 0.05f, 0.98f) * (1.0f - d_frac);
            sn_nd = clamp(nir0 + (1.0f - nir0) * zen_dir, 0.05f, 0.95f);
            sn_nf = clamp(nir0 + (1.0f - nir0) * zen_dif, 0.05f, 0.95f);
        }

        float soil_vis, soil_nir;
        if (has_tex) {
            float fs0 = clamp(soil_tex_top[col], 0.01f, 0.97f);
            float fc0 = clamp(soil_tex_top[M + col], 0.01f, 0.97f);
            float fo0 = clamp(soil_tex_top[2u * M + col], 0.0f, 0.85f);
            float tot_sc = fs0 + fc0;
            if (tot_sc > 0.98f) {
                float sc_f = 0.98f / tot_sc;
                fs0 *= sc_f;
                fc0 *= sc_f;
            }
            float por_min = clamp(0.489f - 0.126f * fs0, 0.32f, 0.55f);
            float por0 = (1.0f - fo0) * por_min + fo0 * 0.90f;
            float wet = clamp(w_liq_top[col] / por0, 0.0f, 1.0f);
            float dry_pow = (1.0f - wet) * sqrt(max(1.0f - wet, 0.0f));
            float d_qtz = (fs0 - 0.40f) - 0.35f * (fc0 - 0.20f) - 0.60f * fo0;
            float vw = clamp(0.10f + 0.08f * d_qtz, 0.05f, 0.18f);
            float vd = clamp(0.20f + 0.20f * d_qtz, 0.11f, 0.34f);
            float nw = clamp(0.20f + 0.14f * d_qtz, 0.10f, 0.32f);
            float nd = clamp(0.36f + 0.24f * d_qtz, 0.20f, 0.52f);
            soil_vis = vw + (vd - vw) * dry_pow;
            soil_nir = nw + (nd - nw) * dry_pow;
        } else {
            float wet = clamp(w_liq_top[col] / SOIL_POR, 0.0f, 1.0f);
            float dry_pow = (1.0f - wet) * sqrt(max(1.0f - wet, 0.0f));
            soil_vis = 0.10f + 0.10f * dry_pow;
            soil_nir = 0.20f + 0.16f * dry_pow;
        }

        float gv_dir = (1.0f - a_sn) * soil_vis + a_sn * sn_vd;
        float gv_dif = (1.0f - a_sn) * soil_vis + a_sn * sn_vf;
        float gn_dir = (1.0f - a_sn) * soil_nir + a_sn * sn_nd;
        float gn_dif = (1.0f - a_sn) * soil_nir + a_sn * sn_nf;

        float lc = max(lai_exp, 0.0f);
        if (lc < 1.0e-3f) {
            alb_vd = gv_dir; alb_vf = gv_dif; alb_nd = gn_dir; alb_nf = gn_dif;
        } else {
            float mu_s = clamp(mu_in, 0.02f, 1.0f);
            float chi_v = has_chi ? clamp(chi_leaf_in[col], CHI_MIN, CHI_MAX) : 0.0f;
            float phi1 = has_chi ? clamp(0.5f - 0.633f * chi_v - 0.330f * chi_v * chi_v, 0.05f, 0.95f) : 0.5f;
            float phi2 = has_chi ? (0.877f * (1.0f - 2.0f * phi1)) : 0.0f;
            float g_mu = aoba_rg_g_mu_f(mu_s, chi_v, has_chi, CHI_MIN, CHI_MAX);
            float mu_bar = aoba_rg_mu_bar_f(chi_v, has_chi, CHI_MIN, CHI_MAX);
            float k_db0 = g_mu / mu_s;
            float om_b = aoba_omega_clump_f(lc, k_db0, mu_s, g_mu, L_CROWN_MIN);
            float mu_d = clamp(0.55f * mu_bar, 0.25f, 0.90f);
            float k_d0 = 1.0f / mu_bar;
            float om_d = aoba_omega_clump_f(lc, k_d0, mu_d, k_d0 * mu_d, L_CROWN_MIN);
            float lc_dir = om_b * lc;
            float lc_dif = om_d * lc;
            float2 v = sfc_dai_band(lc_dir, lc_dif, mu_s, L_SCAT_V, g_mu, mu_bar, phi1, phi2, gv_dir, gv_dif);
            float2 n = sfc_dai_band(lc_dir, lc_dif, mu_s, L_SCAT_N, g_mu, mu_bar, phi1, phi2, gn_dir, gn_dif);
            alb_vd = v.x; alb_vf = v.y; alb_nd = n.x; alb_nf = n.y;
            if (has_lulcc && !is_ice) {
                float fc = clamp(f_crop_in[col], 0.0f, 1.0f);
                float fp = min(clamp(f_past_in[col], 0.0f, 1.0f), max(1.0f - fc, 0.0f));
                float fnat = max(1.0f - fc - fp, 0.0f);
                float fv_m = 1.0f - exp(-lc);
                float c_vd = (1.0f - fv_m) * gv_dir + fv_m * 0.14f;
                float c_vf = (1.0f - fv_m) * gv_dif + fv_m * 0.14f;
                float c_nd = (1.0f - fv_m) * gn_dir + fv_m * 0.42f;
                float c_nf = (1.0f - fv_m) * gn_dif + fv_m * 0.42f;
                float p_vd = (1.0f - fv_m) * gv_dir + fv_m * 0.12f;
                float p_vf = (1.0f - fv_m) * gv_dif + fv_m * 0.12f;
                float p_nd = (1.0f - fv_m) * gn_dir + fv_m * 0.38f;
                float p_nf = (1.0f - fv_m) * gn_dif + fv_m * 0.38f;
                alb_vd = fnat * alb_vd + fc * c_vd + fp * p_vd;
                alb_vf = fnat * alb_vf + fc * c_vf + fp * p_vf;
                alb_nd = fnat * alb_nd + fc * c_nd + fp * p_nd;
                alb_nf = fnat * alb_nf + fc * c_nf + fp * p_nf;
            }
            if (has_sn_can && !is_ice) {
                float w_sn_cap = max(4.0f * max(lc, 1.0e-3f), 0.1f);
                float f_sn_can = clamp(w_sn_can_in[col] / w_sn_cap, 0.0f, 1.0f);
                alb_vd = (1.0f - f_sn_can) * alb_vd + f_sn_can * sn_vd;
                alb_vf = (1.0f - f_sn_can) * alb_vf + f_sn_can * sn_vf;
                alb_nd = (1.0f - f_sn_can) * alb_nd + f_sn_can * sn_nd;
                alb_nf = (1.0f - f_sn_can) * alb_nf + f_sn_can * sn_nf;
            }
        }
    }

    out_8[0u * M + col] = alb_vd;
    out_8[1u * M + col] = alb_vf;
    out_8[2u * M + col] = alb_nd;
    out_8[3u * M + col] = alb_nf;
    out_8[4u * M + col] = h_exp;
    out_8[5u * M + col] = lai_exp;
    out_8[6u * M + col] = a_sn;
    out_8[7u * M + col] = f_ice;
}

inline float turb_dyer_phi_m(float zeta) {
    if (zeta < 0.0f) return pow(1.0f - 16.0f * zeta, -0.25f);
    return 1.0f + 5.0f * min(zeta, 2.0f);
}

inline float turb_dyer_phi_h(float zeta) {
    if (zeta < 0.0f) return rsqrt(1.0f - 16.0f * zeta);
    return 1.0f + 5.0f * min(zeta, 2.0f);
}

inline float turb_psi_m(float zeta) {
    if (zeta < 0.0f) {
        float x = pow(1.0f - 16.0f * zeta, 0.25f);
        return 2.0f * log(0.5f * (1.0f + x)) + log(0.5f * (1.0f + x * x)) - 2.0f * atan(x) + 1.5707963267948966f;
    }
    return -5.0f * min(zeta, 2.0f);
}

inline float turb_psi_h(float zeta) {
    if (zeta < 0.0f) {
        float x2 = sqrt(1.0f - 16.0f * zeta);
        return 2.0f * log(0.5f * (1.0f + x2));
    }
    return -5.0f * min(zeta, 2.0f);
}

kernel void surface_transfer_col(
    device const float* u_1          [[buffer(0)]],
    device const float* v_1          [[buffer(1)]],
    device const float* theta_v1     [[buffer(2)]],
    device const float* theta_vsfc   [[buffer(3)]],
    device const float* z_ref        [[buffer(4)]],
    device const float* z0m          [[buffer(5)]],
    device const float* z0h          [[buffer(6)]],
    device const float* z0q          [[buffer(7)]],
    device const float* rsl_depth    [[buffer(8)]],
    device float* out_6              [[buffer(9)]],
    constant ulong4& u_p             [[buffer(10)]],
    constant float4& f_p0            [[buffer(11)]],
    constant float4& f_p1            [[buffer(12)]],
    uint col                         [[thread_position_in_grid]]
) {
    uint M = uint(u_p.x);
    uint n_iter = uint(u_p.y);
    bool has_rsl = (u_p.z != 0ul);
    if (col >= M) return;

    float GRAVITY    = f_p0.x;
    float VON_KARMAN = f_p0.y;
    float RSL_MU_M   = f_p0.z;
    float RSL_MU_H   = f_p0.w;
    float RSL_NU     = f_p1.x;
    float RSL_LAMBDA = f_p1.y;

    float z_safe = max(z_ref[col], 2.0f);
    float z0m_s = min(max(z0m[col], 1.0e-6f), 0.45f * z_safe);
    float z0h_s = min(max(z0h[col], 1.0e-7f), 0.45f * z_safe);
    float z0q_s = min(max(z0q[col], 1.0e-7f), 0.45f * z_safe);

    float u = u_1[col];
    float v = v_1[col];
    float thv1 = theta_v1[col];
    float thvs = theta_vsfc[col];
    float wind_gust2 = 0.25f + clamp(2.2f * (thvs - thv1), 0.0f, 16.0f);
    float wind = sqrt(u * u + v * v + wind_gust2);
    float theta_bar = 0.5f * (thv1 + thvs);
    float ri_b = clamp(
        GRAVITY * z_safe * (thv1 - thvs) / (max(theta_bar, 200.0f) * wind * wind),
        -5.0f, 1.5f
    );

    float ln_zm = log(z_safe / z0m_s);
    float ln_zh = log(z_safe / z0h_s);
    float ln_zq = log(z_safe / z0q_s);

    bool active_rsl = false;
    float s_zm = 1.0f, s_0m = 1.0f, e_zm = 0.0f, e_0m = 0.0f;
    float s_zh = 1.0f, s_0h = 1.0f, e_zh = 0.0f, e_0h = 0.0f;
    float s_zq = 1.0f, s_0q = 1.0f, e_zq = 0.0f, e_0q = 0.0f;
    if (has_rsl) {
        float zs = max(rsl_depth[col], 0.0f);
        active_rsl = (zs > 0.05f);
        if (active_rsl) {
            float inv_zs = 1.0f / zs;
            float inv_lam = 1.0f / RSL_LAMBDA;
            float mux;

            float chi_z = z_safe * inv_zs;
            mux = max(RSL_MU_M * chi_z, 0.05f);
            s_zm = 1.0f + RSL_NU / mux;
            e_zm = inv_lam * log(1.0f + RSL_LAMBDA / mux) * exp(-min(mux, 40.0f));
            mux = max(RSL_MU_M * min(chi_z, max(z0m_s * inv_zs, 0.40f)), 0.05f);
            s_0m = 1.0f + RSL_NU / mux;
            e_0m = inv_lam * log(1.0f + RSL_LAMBDA / mux) * exp(-min(mux, 40.0f));

            mux = max(RSL_MU_H * chi_z, 0.05f);
            s_zh = 1.0f + RSL_NU / mux;
            e_zh = inv_lam * log(1.0f + RSL_LAMBDA / mux) * exp(-min(mux, 40.0f));
            mux = max(RSL_MU_H * min(chi_z, max(z0h_s * inv_zs, 0.40f)), 0.05f);
            s_0h = 1.0f + RSL_NU / mux;
            e_0h = inv_lam * log(1.0f + RSL_LAMBDA / mux) * exp(-min(mux, 40.0f));

            mux = max(RSL_MU_H * min(chi_z, max(z0q_s * inv_zs, 0.40f)), 0.05f);
            s_zq = s_zh; e_zq = e_zh;
            s_0q = 1.0f + RSL_NU / mux;
            e_0q = inv_lam * log(1.0f + RSL_LAMBDA / mux) * exp(-min(mux, 40.0f));
        }
    }

    float rz_m = z0m_s / z_safe;
    float rz_h = z0h_s / z_safe;
    float rz_q = z0q_s / z_safe;
    float zeta = clamp(ri_b * ln_zm, -5.0f, 2.0f);

    for (uint it = 0u; it < n_iter; ++it) {
        float zeta_0m = zeta * rz_m;
        float zeta_0h = zeta * rz_h;
        float fm = ln_zm - turb_psi_m(zeta) + turb_psi_m(zeta_0m);
        float fh = ln_zh - turb_psi_h(zeta) + turb_psi_h(zeta_0h);
        if (active_rsl) {
            float rsl_m = turb_dyer_phi_m(s_0m * zeta_0m) * e_0m - turb_dyer_phi_m(s_zm * zeta) * e_zm;
            float rsl_h = turb_dyer_phi_h(s_0h * zeta_0h) * e_0h - turb_dyer_phi_h(s_zh * zeta) * e_zh;
            fm -= rsl_m;
            fh -= rsl_h;
        }
        fm = max(fm, 0.8f);
        fh = max(fh, 0.8f);
        zeta = clamp(ri_b * fm * fm / fh, -5.0f, 2.0f);
    }

    float zeta_0m = zeta * rz_m;
    float zeta_0h = zeta * rz_h;
    float zeta_0q = zeta * rz_q;
    float fm = ln_zm - turb_psi_m(zeta) + turb_psi_m(zeta_0m);
    float fh = ln_zh - turb_psi_h(zeta) + turb_psi_h(zeta_0h);
    float fq = ln_zq - turb_psi_h(zeta) + turb_psi_h(zeta_0q);
    if (active_rsl) {
        fm -= (turb_dyer_phi_m(s_0m * zeta_0m) * e_0m - turb_dyer_phi_m(s_zm * zeta) * e_zm);
        fh -= (turb_dyer_phi_h(s_0h * zeta_0h) * e_0h - turb_dyer_phi_h(s_zh * zeta) * e_zh);
        fq -= (turb_dyer_phi_h(s_0q * zeta_0q) * e_0q - turb_dyer_phi_h(s_zq * zeta) * e_zq);
    }
    fm = max(fm, 0.8f);
    fh = max(fh, 0.8f);
    fq = max(fq, 0.8f);

    float vk2 = VON_KARMAN * VON_KARMAN;
    float c_m = vk2 / (fm * fm);
    float c_h = vk2 / (fm * fh);
    float c_q = vk2 / (fm * fq);
    float u_star = sqrt(c_m) * wind;

    out_6[0u * M + col] = c_m;
    out_6[1u * M + col] = c_h;
    out_6[2u * M + col] = c_q;
    out_6[3u * M + col] = u_star;
    out_6[4u * M + col] = zeta;
    out_6[5u * M + col] = wind;
}

inline float bio_arrhenius(float val25, float dha, float t_k, float r_gas) {
    float t_s = clamp(t_k, 240.0f, 335.0f);
    return val25 * exp(dha * (t_s - 298.15f) / (298.15f * r_gas * t_s));
}

inline float bio_peaked_arrh_ds(float t_k, float ha, float ds, float hd, float r_gas) {
    float t0 = 298.15f;
    float t_s = clamp(t_k, 250.0f, 330.0f);
    float num = 1.0f + exp((t0 * ds - hd) / (r_gas * t0));
    float den = 1.0f + exp((t_s * ds - hd) / (r_gas * t_s));
    return exp(ha * (t_s - t0) / (r_gas * t0 * t_s)) * (num / den);
}

kernel void two_leaf_gas_exchange_col(
    device const float* i_sun        [[buffer(0)]],
    device const float* i_sh         [[buffer(1)]],
    device const float* l_sun        [[buffer(2)]],
    device const float* l_sh         [[buffer(3)]],
    device const float* sun_frac     [[buffer(4)]],
    device const float* vc25_c3      [[buffer(5)]],
    device const float* jm25_c3      [[buffer(6)]],
    device const float* r25_c3       [[buffer(7)]],
    device const float* vc25_c4      [[buffer(8)]],
    device const float* jm25_c4      [[buffer(9)]],
    device const float* vp25_c4      [[buffer(10)]],
    device const float* r25_c4       [[buffer(11)]],
    device const float* tg_mid       [[buffer(12)]],
    device const float* t_home       [[buffer(13)]],
    device const float* f_c4         [[buffer(14)]],
    device const float* t_sun        [[buffer(15)]],
    device const float* t_sh         [[buffer(16)]],
    device const float* vpd_sun      [[buffer(17)]],
    device const float* vpd_sh       [[buffer(18)]],
    device const float* pres_sfc     [[buffer(19)]],
    device const float* lai_exp      [[buffer(20)]],
    device const float* ws_beta      [[buffer(21)]],
    device const float* gbw_sun      [[buffer(22)]],
    device const float* gbw_sh       [[buffer(23)]],
    device float* out_5              [[buffer(24)]],
    device const float* gas_consts   [[buffer(25)]],
    device const float* co2_buf      [[buffer(26)]],
    constant ulong4& u_p             [[buffer(27)]],
    constant float4& f_p0            [[buffer(28)]],
    uint col                         [[thread_position_in_grid]]
) {
    uint M = uint(u_p.x);
    uint flags = uint(u_p.y);
    if (col >= M) return;

    float lc = lai_exp[col];
    if (lc < 0.01f) {
        out_5[0u * M + col] = 0.0f;
        out_5[1u * M + col] = 0.0f;
        out_5[2u * M + col] = 0.0f;
        out_5[3u * M + col] = 0.0f;
        out_5[4u * M + col] = 0.0f;
        return;
    }

    float R_GAS          = gas_consts[0];
    float T_FREEZE       = gas_consts[1];
    float O2_RATIO       = gas_consts[2];
    float THETA_NRH      = gas_consts[3];
    float PHI_PSII_REF   = gas_consts[4];
    float BETA_C3        = gas_consts[5];
    float BETA_C4        = gas_consts[6];
    float GAMMA25_C3     = gas_consts[7];
    float KC25_C3        = gas_consts[8];
    float KO25_C3        = gas_consts[9];
    float DHA_GAMMA      = gas_consts[10];
    float DHA_KC_C3      = gas_consts[11];
    float DHA_KO_C3      = gas_consts[12];
    float KP25_UMOL_C4   = gas_consts[13];
    float DHA_KP_C4      = gas_consts[14];
    float PHI_LEAK_C4    = gas_consts[15];
    float HA_VCMAX_BASE  = gas_consts[16];
    float HA_JMAX        = gas_consts[17];
    float HA_VPMAX       = gas_consts[18];
    float HD_ENZYME      = gas_consts[19];
    float HA_VCMAX_SLOPE = gas_consts[20];
    float co2_ppmv       = ((flags & 4u) != 0u) ? co2_buf[0] : f_p0.x;

    float p_s = pres_sfc[col];
    float ca_pa = (co2_ppmv * 1.0e-6f) * p_s;
    float oi_pa = O2_RATIO * p_s;
    float tg = tg_mid[col];
    float th = t_home[col];
    float ws = clamp(ws_beta[col], 0.0f, 1.0f);
    float f4 = f_c4[col];
    float sf = sun_frac[col];

    float ls_sun = l_sun[col];
    float ls_sh = l_sh[col];
    float g0_mol = (ls_sun + ls_sh > 0.01f) ? (0.002f * ws * clamp(lc, 0.0f, 1.0f)) : 0.0f;
    float eta_25 = exp(-3.719f + 580.0f / (298.15f - 138.0f));
    float phi_20 = 0.656f;

    // Acclimated thermal kinetics, quantum yield phi(T_growth), and stomatal sensitivity xi'(T_growth)
    // (Kumarathunge et al., 2019; Schneider et al., 2025, Table 1 & Eqs. 7, 11-12; Gan et al., 2026, Eq. 18)
    float tg_c = clamp(tg - T_FREEZE, 0.0f, 40.0f);
    float th_c = clamp(th - T_FREEZE, 0.0f, 40.0f);
    float ha_v_eff = HA_VCMAX_BASE + HA_VCMAX_SLOPE * tg_c;
    float ds_v = 645.13f - 0.38f * tg_c;
    float ds_j = 658.77f - 0.84f * th_c - 0.52f * (tg_c - th_c);

    float tg_safe = clamp(tg, 253.15f, 333.15f);
    float eta_g = exp(-3.719f + 580.0f / (tg_safe - 138.0f)) / eta_25;
    float tc_pg = clamp(tg - T_FREEZE, -5.0f, 50.0f);
    float phi_g = PHI_PSII_REF * (max(0.352f + 0.022f * tc_pg - 3.4e-4f * tc_pg * tc_pg, 0.02f) / phi_20);
    float gamma3_g = bio_arrhenius(GAMMA25_C3, DHA_GAMMA, tg, R_GAS) * (p_s / 101325.0f);
    float km3_g = bio_arrhenius(KC25_C3, DHA_KC_C3, tg, R_GAS) * (1.0f + oi_pa / bio_arrhenius(KO25_C3, DHA_KO_C3, tg, R_GAS));
    float xi3 = sqrt(BETA_C3 * (km3_g + gamma3_g) / (1.6f * eta_g));
    float kp4_g = bio_arrhenius(KP25_UMOL_C4 * 1.0e-6f * 101325.0f, DHA_KP_C4, tg, R_GAS);
    float xi4 = sqrt(BETA_C4 * kp4_g / (1.6f * eta_g));

    float gpp_tot = 0.0f;
    float rd_tot = 0.0f;
    float gsw_sun_r = 0.0f;
    float gsw_sh_r = 0.0f;

    for (uint side = 0u; side < 2u; ++side) {
        bool is_sun = (side == 0u);
        float i_par = is_sun ? i_sun[col] : i_sh[col];
        float tl = is_sun ? t_sun[col] : t_sh[col];
        float d_af = max(is_sun ? vpd_sun[col] : vpd_sh[col], 20.0f);
        bool has_gbw = is_sun ? ((flags & 1u) != 0u) : ((flags & 2u) != 0u);

        float v3t = vc25_c3[col], v3s = v3t * sf;
        float j3t = jm25_c3[col], j3s = j3t * sf;
        float r3t = r25_c3[col],  r3s = r3t * sf;
        float v4t = vc25_c4[col], v4s = v4t * sf;
        float j4t = jm25_c4[col], j4s = j4t * sf;
        float p4t = vp25_c4[col], p4s = p4t * sf;
        float r4t = r25_c4[col],  r4s = r4t * sf;

        float vc25_3 = is_sun ? v3s : max(v3t - v3s, 1.0e-6f);
        float jm25_3 = is_sun ? j3s : max(j3t - j3s, 1.0e-6f);
        float r25_3  = is_sun ? r3s : max(r3t - r3s, 1.0e-6f);
        float vc25_4 = is_sun ? v4s : max(v4t - v4s, 1.0e-6f);
        float jm25_4 = is_sun ? j4s : max(j4t - j4s, 1.0e-6f);
        float vp25_4 = is_sun ? p4s : max(p4t - p4s, 1.0e-6f);
        float r25_4  = is_sun ? r4s : max(r4t - r4s, 1.0e-6f);

        float fv = bio_peaked_arrh_ds(tl, ha_v_eff, ds_v, HD_ENZYME, R_GAS);
        float fj = bio_peaked_arrh_ds(tl, HA_JMAX,  ds_j, HD_ENZYME, R_GAS);
        float fp = bio_peaked_arrh_ds(tl, HA_VPMAX, ds_v, HD_ENZYME, R_GAS);

        float tc_r = clamp(tl - T_FREEZE, -20.0f, 55.0f);
        float fr = exp((0.1012f * tc_r - 0.0005f * tc_r * tc_r) - 2.2175f);

        float gamma3 = bio_arrhenius(GAMMA25_C3, DHA_GAMMA, tl, R_GAS) * (p_s / 101325.0f);
        float km3 = bio_arrhenius(KC25_C3, DHA_KC_C3, tl, R_GAS) * (1.0f + oi_pa / bio_arrhenius(KO25_C3, DHA_KO_C3, tl, R_GAS));
        float vc3 = ws * vc25_3 * fv;
        float jm3 = ws * jm25_3 * fj;
        float ip3 = phi_g * i_par;
        float b3 = ip3 + jm3;
        // AOBA Formulation Eq. (7.19): Daytime Kok light inhibition & moisture down-regulation of foliar respiration
        float f_kok = 1.0f - 0.35f * clamp(i_par / (i_par + 20.0f), 0.0f, 1.0f);
        float ws_resp = 0.35f + 0.65f * ws;
        float j_3 = (b3 - sqrt(max(b3 * b3 - 4.0f * THETA_NRH * ip3 * jm3, 0.0f))) / (2.0f * THETA_NRH);
        float rd3 = r25_3 * fr * f_kok * ws_resp;

        float kp4 = bio_arrhenius(KP25_UMOL_C4 * 1.0e-6f * 101325.0f, DHA_KP_C4, tl, R_GAS);
        float vc4 = ws * vc25_4 * fv;
        float jm4 = ws * jm25_4 * fj;
        float vp4 = ws * vp25_4 * fp;
        float b4 = ip3 + jm4;
        float j_4 = (b4 - sqrt(max(b4 * b4 - 4.0f * THETA_NRH * ip3 * jm4, 0.0f))) / (2.0f * THETA_NRH);
        float sig4 = 1.0f / (1.0f + exp(-0.35f * ((tl - T_FREEZE) - 12.0f)));
        float al4 = 0.20f * (1.0f - PHI_LEAK_C4) * j_4 * sig4;
        float rd4 = r25_4 * fr * f_kok * ws_resp;

        float molar_vol = R_GAS * tl / p_s;
        float gbw_mol = 0.0f, gbc_mol = 0.0f;
        uint n_bl = 1u;
        if (has_gbw) {
            float g_ms = is_sun ? gbw_sun[col] : gbw_sh[col];
            gbw_mol = max(g_ms / molar_vol, 1.0e-4f);
            gbc_mol = gbw_mol / 1.37f;
            n_bl = 2u;
        }

        float cs_pa = ca_pa;
        float d_s = max(d_af, 50.0f);
        float gpp_mix = 0.0f;
        float rd_mix = (1.0f - f4) * rd3 + f4 * rd4;
        float gsw_mol = g0_mol;

        for (uint bl = 0u; bl < n_bl; ++bl) {
            float cs_mol = max(cs_pa / p_s, 1.0e-5f);
            float sqrt_ds = sqrt(d_s);

            float chi3 = clamp(gamma3 / cs_pa + (1.0f - gamma3 / cs_pa) * (xi3 / (xi3 + sqrt_ds)), 0.05f, 0.95f);
            float ci3 = chi3 * cs_pa;
            float ac3 = vc3 * max((ci3 - gamma3) / (ci3 + km3), 0.0f);
            float aj3 = 0.25f * j_3 * max((ci3 - gamma3) / (ci3 + 2.0f * gamma3), 0.0f);
            float gpp3 = min(ac3, aj3);
            float an3_pos = max(gpp3 - rd3, 0.0f);
            float gsw3_mol = 1.6f * (an3_pos * 1.0e-6f) / max(cs_mol * (1.0f - chi3), 1.0e-6f);

            float chi4 = clamp(xi4 / (xi4 + sqrt_ds), 0.05f, 0.92f);
            float cm4 = chi4 * cs_pa;
            float cbs4 = 10.0f * cm4;
            float gamma4 = 0.1f * gamma3;
            float ac4_lim = vc4 * max((cbs4 - gamma4) / (cbs4 + km3), 0.0f);
            float ap4 = (1.0f - PHI_LEAK_C4) * vp4 * cm4 / max(cm4 + kp4, 0.5f);
            float gpp4 = min(min(ac4_lim, al4), ap4);
            float an4_pos = max(gpp4 - rd4, 0.0f);
            float gsw4_mol = 1.6f * (an4_pos * 1.0e-6f) / max(cs_mol * (1.0f - chi4), 1.0e-6f);

            gpp_mix = (1.0f - f4) * gpp3 + f4 * gpp4;
            gsw_mol = (1.0f - f4) * gsw3_mol + f4 * gsw4_mol + g0_mol;

            if (has_gbw && bl + 1u < n_bl) {
                float an_mix_mol = max(gpp_mix - rd_mix, 0.0f) * 1.0e-6f;
                cs_pa = clamp(ca_pa - (an_mix_mol / gbc_mol) * p_s, 0.35f * ca_pa, ca_pa);
                d_s = max((gbw_mol / (gbw_mol + gsw_mol)) * d_af, 20.0f);
            }
        }

        gpp_tot += gpp_mix;
        rd_tot += rd_mix;
        float gsw_ms = gsw_mol * molar_vol;
        if (is_sun) {
            gsw_sun_r = (ls_sun > 1.0e-4f) ? gsw_ms : 0.0f;
        } else {
            gsw_sh_r = (ls_sh > 1.0e-4f) ? gsw_ms : 0.0f;
        }
    }

    out_5[0u * M + col] = gpp_tot;
    out_5[1u * M + col] = rd_tot;
    out_5[2u * M + col] = gpp_tot - rd_tot;
    out_5[3u * M + col] = gsw_sun_r;
    out_5[4u * M + col] = gsw_sh_r;
}

kernel void scvt_reconstruct_winds(
    device const float* u_edge     [[buffer(0)]],
    device const int* eoc          [[buffer(1)]],
    device const float* rec_ew     [[buffer(2)]],
    device const float* rec_nw     [[buffer(3)]],
    device float* u_zonal          [[buffer(4)]],
    device float* v_merid          [[buffer(5)]],
    constant ulong4& u_p           [[buffer(6)]],
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_p.x);
    uint n_cells = uint(u_p.y);
    uint n_edges = uint(u_p.z);
    if (gid >= nz * n_cells) return;
    uint k = gid / n_cells;
    uint cell = gid - k * n_cells;
    uint cbase = cell * 6u;
    uint kbase = k * n_edges;
    float ue = 0.0f;
    float vn = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        uint e = uint(eoc[cbase + m]);
        float val = u_edge[kbase + e];
        ue = fma(val, rec_ew[cbase + m], ue);
        vn = fma(val, rec_nw[cbase + m], vn);
    }
    u_zonal[gid] = ue;
    v_merid[gid] = vn;
}

kernel void scvt_project_winds(
    device const float* vec_east   [[buffer(0)]],
    device const float* vec_north  [[buffer(1)]],
    device const int* c0           [[buffer(2)]],
    device const int* c1           [[buffer(3)]],
    device const float* east_ne    [[buffer(4)]],
    device const float* north_ne   [[buffer(5)]],
    device float* u_edge_out       [[buffer(6)]],
    constant ulong4& u_p           [[buffer(7)]],
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_p.x);
    uint n_edges = uint(u_p.y);
    uint n_cells = uint(u_p.z);
    if (gid >= nz * n_edges) return;
    uint k = gid / n_edges;
    uint e = gid - k * n_edges;
    uint kbase = k * n_cells;
    uint i0 = kbase + uint(c0[e]);
    uint i1 = kbase + uint(c1[e]);
    float ve = 0.5f * (vec_east[i0] + vec_east[i1]);
    float vn = 0.5f * (vec_north[i0] + vec_north[i1]);
    u_edge_out[gid] = ve * east_ne[e] + vn * north_ne[e];
}

// =========================================================================
// 19. Batched 4-Species Natural Aerosol Column (Settling, Dry/Wet Removal, AOD)
// =========================================================================

inline float _aoba_neg_expm1_neg(float x) {
    // Accurate 1 - exp(-x) for x >= 0 without catastrophic cancellation as x -> 0.
    float xc = clamp(x, 0.0f, 40.0f);
    if (xc < 1.0e-3f) {
        return xc * (1.0f - 0.5f * xc * (1.0f - (1.0f / 3.0f) * xc * (1.0f - 0.25f * xc)));
    }
    return 1.0f - exp(-xc);
}

inline float _aoba_lambert_w0_exp(float y) {
    // Overflow-free principal Lambert W0(exp(y)) solving w + ln(w) = y (Iacono & Boyd, 2017).
    float w;
    if (y > 1.0f) {
        float ly = log(y);
        w = y - ly + ly / y;
    } else {
        float ey = exp(clamp(y, -30.0f, 1.0f));
        w = ey / (1.0f + ey);
    }
    w = max(w, 1.0e-12f);
    for (int it = 0; it < 3; ++it) {
        w = max(w * (1.0f + y - log(w)) / (1.0f + w), 1.0e-12f);
    }
    return w;
}

kernel void natural_aerosol_4sp_col(
    device const float* q_in        [[buffer(0)]],  // [4, nz, nc]
    device const float* rho_d       [[buffer(1)]],  // [nz, nc]
    device const float* dz_c        [[buffer(2)]],  // [nz, dz_cols]
    device const float* emis_4      [[buffer(3)]],  // [4, nc]
    device const float* precip      [[buffer(4)]],  // [nc]
    device const float* u_star_in   [[buffer(5)]],  // [nc]
    device const float* plume_top_in [[buffer(6)]], // [nc] wildfire plume top [m]
    device const float* fire_oc_f_in [[buffer(7)]], // [nc] wildfire fraction of OC emission [-]
    device const float* rh_3d_in    [[buffer(8)]],  // [nz, nc] or [1] when has_rh == 0
    device float* q_out             [[buffer(9)]],  // [4, nz, nc]
    device float* aod_out           [[buffer(10)]], // [4, nc]
    constant ulong4& u_dim          [[buffer(11)]], // [n_sp, nz, nc, dz_cols]
    constant float4& v_settle_4     [[buffer(12)]], // [v_ss, v_so4, v_bc, v_oc]
    constant float4& v_dry_4        [[buffer(13)]], // [vd_ss, vd_so4, vd_bc, vd_oc]
    constant float4& alpha_wet_4    [[buffer(14)]], // [aw_ss, aw_so4, aw_bc, aw_oc]
    constant float4& mee_4          [[buffer(15)]], // [mee_ss, mee_so4, mee_bc, mee_oc]
    constant float4& hygro_gamma_4  [[buffer(16)]], // [g_ss, g_so4, g_bc, g_oc]
    constant float4& hygro_max_4    [[buffer(17)]], // [m_ss, m_so4, m_bc, m_oc]
    constant float4& f_ctrl         [[buffer(18)]], // [dt, has_rh, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_sp = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint dz_cols = uint(u_dim.w);
    if (gid >= n_sp * nc || nz == 0u) return;

    uint s = gid / nc;
    uint c = gid - s * nc;
    uint col_dz = (dz_cols > 1u) ? c : 0u;

    float vs = (s == 0u) ? v_settle_4.x : ((s == 1u) ? v_settle_4.y : ((s == 2u) ? v_settle_4.z : v_settle_4.w));
    float vd = (s == 0u) ? v_dry_4.x    : ((s == 1u) ? v_dry_4.y    : ((s == 2u) ? v_dry_4.z    : v_dry_4.w));
    float aw = (s == 0u) ? alpha_wet_4.x: ((s == 1u) ? alpha_wet_4.y: ((s == 2u) ? alpha_wet_4.z: alpha_wet_4.w));
    float mee = (s == 0u)? mee_4.x      : ((s == 1u) ? mee_4.y      : ((s == 2u) ? mee_4.z      : mee_4.w));
    float hg = (s == 0u) ? hygro_gamma_4.x : ((s == 1u) ? hygro_gamma_4.y : ((s == 2u) ? hygro_gamma_4.z : hygro_gamma_4.w));
    float hm = (s == 0u) ? hygro_max_4.x   : ((s == 1u) ? hygro_max_4.y   : ((s == 2u) ? hygro_max_4.z   : hygro_max_4.w));
    float dt = f_ctrl.x;
    bool has_rh = (f_ctrl.y > 0.5f);

    float pr = max(precip[c], 0.0f);
    if (s == 2u) {
        aw *= (0.35f + 1.30f * clamp(fire_oc_f_in[2u * nc + c], 0.0f, 1.0f));
    }
    float emis = max(emis_4[s * nc + c], 0.0f);
    float u_st = max(u_star_in[c], 0.05f);

    // Wildfire buoyant smoke plume partitioning (BC: fire_bc_frac; OC: fire_oc_frac; SS/SO4: 0%)
    float f_loft = (s == 2u) ? clamp(fire_oc_f_in[c], 0.0f, 1.0f) : ((s == 3u) ? clamp(fire_oc_f_in[nc + c], 0.0f, 1.0f) : 0.0f);
    float zp = (f_loft > 0.0f) ? max(plume_top_in[c], 0.0f) : 0.0f;
    float emis_loft = (zp > 0.0f) ? (emis * f_loft) : 0.0f;
    float emis_grd = emis - emis_loft;

    float z_acc = 0.0f;
    uint k_plume_top = 0u;
    if (zp > 0.0f) {
        for (uint k = 0u; k < nz; ++k) {
            float dzk = dz_c[k * dz_cols + col_dz];
            z_acc += dzk;
            k_plume_top = k;
            if (z_acc >= zp) break;
        }
    }
    float z_cov = max(min(zp, z_acc), 1.0f);

    uint sp_base = s * nz * nc;

    // 1. Emission injection + implicit (tridiagonal) PBL mixing over every interface below 1200 m (k = 0..n_mix).
    //    Forward elimination runs upward here; q_out holds its right-hand side and pass 2 back-substitutes downward.
    //    64 layers below 1200 m would need layers thinner than 19 m.
    const float h_pbl = 1200.0f;
    float cp_mix[64];
    uint n_mix = 0u;
    float dz_k = dz_c[col_dz];
    float rho_k = rho_d[c];
    float z_mid = 0.5f * dz_k;
    float z_bot_up = 0.0f;
    float ex_r = 0.0f;   // exchange through the lower face, reduced by the elimination [kg m^-2]
    float ex_d = 0.0f;   // the same exchange times the eliminated q of the layer below
    for (uint k = 0u; k < nz; ++k) {
        uint idx3 = sp_base + k * nc + c;
        float m_k = max(rho_k * dz_k, 1.0e-5f);
        float q_k = max(q_in[idx3], 0.0f);
        float z_top_up = z_bot_up + dz_k;
        if (zp > 0.0f && emis_loft > 0.0f) {
            float dz_ov = max(min(z_top_up, zp) - z_bot_up, 0.0f);
            q_k += (dt * emis_loft * (dz_ov / z_cov)) / m_k;
        }
        if (k == 0u) q_k += (dt * emis_grd) / m_k;
        float ex = 0.0f;
        float dz_next = 0.0f;
        float rho_next = 0.0f;
        float z_next = 0.0f;
        if (k + 1u < nz && k < 63u) {
            dz_next = dz_c[(k + 1u) * dz_cols + col_dz];
            rho_next = rho_d[(k + 1u) * nc + c];
            z_next = z_mid + 0.5f * (dz_k + dz_next);
            float z_int = 0.5f * (z_mid + z_next);
            if (z_int < h_pbl) {
                float fz = 1.0f - z_int / h_pbl;
                float kz = 0.4f * u_st * z_int * fz * fz;
                ex = (dt * 0.5f * (rho_k + rho_next) * kz) / max(0.5f * (dz_k + dz_next), 10.0f);
            }
        }
        float s_k = m_k + ex_r;
        float inv_den = 1.0f / (s_k + ex);
        float d_k = (m_k * q_k + ex_d) * inv_den;
        q_out[idx3] = d_k;
        cp_mix[k] = ex * inv_den;
        n_mix = k;
        if (ex <= 0.0f) break;
        ex_r = ex * s_k * inv_den;
        ex_d = ex * d_k;
        dz_k = dz_next;
        rho_k = rho_next;
        z_mid = z_next;
        z_bot_up = z_top_up;
    }

    // 2. Top-down implicit gravitational settling + surface dry deposition + wet scavenging + RH-aware AOD
    float z_col_tot = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        z_col_tot += dz_c[k * dz_cols + col_dz];
    }
    float flux_above = 0.0f;
    float col_mass = 0.0f;
    float z_top_dn = z_acc;
    float z_wash_dn = z_col_tot;
    float q_mix_up = 0.0f;

    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        uint idx2 = k * nc + c;
        uint idx3 = sp_base + idx2;
        float rd = rho_d[idx2];
        float dz = dz_c[k * dz_cols + col_dz];
        float z_mid_k = z_wash_dn - 0.5f * dz;
        z_wash_dn -= dz;
        float u_z = clamp(z_mid_k / 14000.0f, 0.0f, 1.0f);
        float w_wash = (z_mid_k < 14000.0f) ? (exp(-4.0f * u_z * u_z) * (1.0f - u_z)) : 0.0f;
        float wash_k = exp(-min(aw * pr * w_wash * dt, 20.0f));
        float mk_raw = rd * dz;
        float mk = max(mk_raw, 1.0e-5f);
        float q_cur;
        if (k <= n_mix) {
            q_cur = q_out[idx3] + cp_mix[k] * q_mix_up;
            q_mix_up = q_cur;
        } else {
            q_cur = max(q_in[idx3], 0.0f);
        }
        if (zp > 0.0f && k <= k_plume_top) {
            float z_bot_dn = z_top_dn - dz;
            if (k > n_mix && emis_loft > 0.0f) {
                float dz_ov = max(min(z_top_dn, zp) - z_bot_dn, 0.0f);
                if (dz_ov > 0.0f) {
                    q_cur += (dt * emis_loft * (dz_ov / z_cov)) / mk;
                }
            }
            z_top_dn = z_bot_dn;
        }
        float v_bot = (k == 0u) ? (vs + vd) : vs;
        float sink = dt * rd * v_bot;
        float q_k = (mk * q_cur + dt * flux_above) / (mk + sink);
        flux_above = rd * v_bot * q_k;
        float q_fin = clamp(q_k * wash_k, 0.0f, 1.0e-3f);
        q_out[idx3] = q_fin;
        float f_rh = 1.0f;
        if (has_rh && hg > 0.0f) {
            float om_rh = max(1.0f - clamp(rh_3d_in[idx2], 0.0f, 0.95f), 0.05f);
            f_rh = clamp(pow(om_rh, -hg), 1.0f, hm);
        }
        col_mass += mk_raw * q_fin * f_rh;
    }
    aod_out[s * nc + c] = mee * col_mass;
}

// =========================================================================
// 20. 5-Category Sea-Ice ITD Sync/Rebinning/Ridging & EVP Subcycle Kernels
// =========================================================================

kernel void seaice_itd_sync_col(
    device const float* a_in        [[buffer(0)]],  // [5, nc]
    device const float* v_in        [[buffer(1)]],  // [5, nc]
    device const float* m_target_in [[buffer(2)]],  // [nc]
    device const float* m_prev_in   [[buffer(3)]],  // [nc]
    device const float* is_ocn_in   [[buffer(4)]],  // [nc]
    device float* a_out             [[buffer(5)]],  // [5, nc]
    device float* v_out             [[buffer(6)]],  // [5, nc]
    constant ulong4& u_dim          [[buffer(7)]],  // [n_cat=5, nc, 0, 0]
    constant float4& f_p0           [[buffer(8)]],  // [inv_rho_seaice, 0, 0, 0]
    uint c                          [[thread_position_in_grid]])
{
    uint nc = uint(u_dim.y);
    if (c >= nc) return;

    float ocn = is_ocn_in[c];
    if (ocn < 0.5f) {
        for (uint n = 0u; n < 5u; ++n) {
            a_out[n * nc + c] = 0.0f;
            v_out[n * nc + c] = 0.0f;
        }
        return;
    }

    float inv_rho = f_p0.x;
    float v_target = max(m_target_in[c] * inv_rho, 0.0f);
    float a_c[5];
    float v_c[5];
    float a_tot = 0.0f;
    float v_cur = 0.0f;
    for (uint n = 0u; n < 5u; ++n) {
        float an = max(a_in[n * nc + c], 0.0f);
        float vn = max(v_in[n * nc + c], 0.0f);
        a_c[n] = an;
        v_c[n] = vn;
        a_tot += an;
        v_cur += vn;
    }

    float dv = v_target - v_cur;
    float a_tot_c = clamp(a_tot, 0.0f, 1.0f);
    bool has_ice = (v_cur > 1.0e-6f);
    float inv_at = 1.0f / max(a_tot_c, 1.0e-6f);
    float inv_vc = 1.0f / max(v_cur, 1.0e-6f);
    float dv_pos = max(dv, 0.0f);
    float dv_neg = min(dv, 0.0f);
    // Hibler (1979) / Maykut (1982) open-lead-weighted lateral frazil growth into Cat 0 (r_lead = 1.65, h0 = 0.24 m)
    // and basal/congelation thickening across existing ice categories
    float f_open = clamp(1.0f - a_tot_c, 0.0f, 1.0f);
    float f_lat = (1.65f * f_open) / max(1.65f * f_open + a_tot_c, 1.0e-6f);
    float dv_lat = has_ice ? (dv_pos * f_lat) : dv_pos;
    float dv_cong = dv_pos - dv_lat;

    float a_n[5];
    float v_n[5];
    for (uint n = 0u; n < 5u; ++n) {
        float wg = has_ice ? (a_c[n] * inv_at) : 0.0f;
        float wm = has_ice ? (v_c[n] * inv_vc) : 0.0f;
        float add_lat = (n == 0u) ? dv_lat : 0.0f;
        float vn = max(v_c[n] + dv_cong * wg + add_lat + dv_neg * wm, 0.0f);
        float an = a_c[n];
        if (n == 0u && dv_lat > 1.0e-9f) {
            float da0 = min(dv_lat / 0.24f, has_ice ? f_open : 1.0f);
            an = clamp(an + da0, 0.0f, 1.0f);
        }
        if (dv < 0.0f) {
            float mr = (v_c[n] > 1.0e-7f) ? clamp(vn / max(v_c[n], 1.0e-7f), 0.0f, 1.0f) : 1.0f;
            an *= (n == 0u) ? pow(mr, 0.74f) : sqrt(mr);
        }
        if (vn <= 1.0e-12f) {
            an = 0.0f;
        } else {
            if (an > 1.0e-8f && (vn / an) < 0.14f) {
                an = min(1.0f, vn / 0.14f);
            }
            if (an <= 1.0e-11f) {
                an = clamp(vn / 0.24f, 1.0e-12f, 1.0f);
            }
        }
        a_n[n] = an;
        v_n[n] = vn;
    }

    // Rebin across ITD_BOUNDS_M = {0.0, 0.60, 1.40, 2.40, 3.60}
    float ao[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vo[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint n = 0u; n < 5u; ++n) {
        if (v_n[n] > 1.0e-12f) {
            float hn = v_n[n] / max(a_n[n], 1.0e-12f);
            uint tgt = 0u;
            if (hn >= 0.60f) tgt = 1u;
            if (hn >= 1.40f) tgt = 2u;
            if (hn >= 2.40f) tgt = 3u;
            if (hn >= 3.60f) tgt = 4u;
            ao[tgt] += a_n[n];
            vo[tgt] += v_n[n];
        }
    }

    // Mechanical ridging enforcing sum(ao) <= 1.0 while conserving volume
    float a_sum = ao[0] + ao[1] + ao[2] + ao[3] + ao[4];
    if (a_sum > 1.000001f) {
        for (uint n = 0u; n < 4u; ++n) {
            float rem = max(ao[0] + ao[1] + ao[2] + ao[3] + ao[4] - 1.0f, 0.0f);
            float take_a = min(ao[n], rem);
            float frac = take_a / max(ao[n], 1.0e-7f);
            float move_v = vo[n] * frac;
            ao[n] -= take_a;
            vo[n] -= move_v;
            ao[n + 1u] += 0.5f * take_a;
            vo[n + 1u] += move_v;
        }
        float a_sum2 = ao[0] + ao[1] + ao[2] + ao[3] + ao[4];
        if (a_sum2 > 1.0f) {
            float inv_s = 1.0f / a_sum2;
            for (uint n = 0u; n < 5u; ++n) ao[n] *= inv_s;
        }
    }

    float v_sum = vo[0] + vo[1] + vo[2] + vo[3] + vo[4];
    float sv = (v_sum > 1.0e-12f) ? (v_target / max(v_sum, 1.0e-12f)) : 1.0f;
    for (uint n = 0u; n < 5u; ++n) {
        a_out[n * nc + c] = clamp(ao[n], 0.0f, 1.0f);
        v_out[n * nc + c] = vo[n] * sv;
    }
}

kernel void seaice_evp_stress_cell(
    device const int* ocn_c_idx     [[buffer(0)]],  // [n_ocn_c] ocean cell indices
    device const float* u_cur       [[buffer(1)]],  // [ne]
    device const float* p_strength  [[buffer(2)]],  // [nc]
    device const int* eoc           [[buffer(3)]],  // [nc, max_eoc]
    device const float* w11         [[buffer(4)]],  // [nc, max_eoc]
    device const float* w22         [[buffer(5)]],  // [nc, max_eoc]
    device const float* w12         [[buffer(6)]],  // [nc, max_eoc]
    device float* s1_io             [[buffer(7)]],  // [nc]
    device float* s2_io             [[buffer(8)]],  // [nc]
    device float* s12_io            [[buffer(9)]],  // [nc]
    device float* ss_io             [[buffer(10)]], // [nc]
    constant ulong4& u_dim          [[buffer(11)]], // [n_ocn_c, max_eoc, 0, 0]
    constant float4& f_p0           [[buffer(12)]], // [alpha_e, inv_1pa, e2_inv, delta_min]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn = uint(u_dim.x);
    uint max_eoc = uint(u_dim.y);
    if (gid >= n_ocn) return;

    uint c = uint(ocn_c_idx[gid]);
    float pstr = p_strength[c];
    float alpha_e = f_p0.x;
    float inv_1pa = f_p0.y;
    if (pstr <= 0.0f) {
        float s1_o = s1_io[c];
        float s2_o = s2_io[c];
        float s12_o = s12_io[c];
        if (s1_o == 0.0f && s2_o == 0.0f && s12_o == 0.0f) {
            ss_io[c] = 0.0f;
            return;
        }
        float s1_raw = s1_o * inv_1pa;
        float s2_raw = s2_o * inv_1pa;
        float s12_raw = s12_o * inv_1pa;
        float ss_mag = sqrt(s2_raw * s2_raw + 4.0f * s12_raw * s12_raw);
        float ss_scale = (ss_mag > 1.0f) ? (1.0f / max(ss_mag, 1.0e-12f)) : 1.0f;
        s1_io[c] = min(max(s1_raw, -1.0f), 0.0f);
        s2_io[c] = s2_raw * ss_scale;
        s12_io[c] = s12_raw * ss_scale;
        ss_io[c] = min(ss_mag, 1.0f);
        return;
    }

    uint base = c * max_eoc;
    float e11 = 0.0f;
    float e22 = 0.0f;
    float e12 = 0.0f;
    uint m_lim = min(max_eoc, 8u);
    for (uint m = 0u; m < m_lim; ++m) {
        uint e = uint(eoc[base + m]);
        float ue = u_cur[e];
        e11 = fma(ue, w11[base + m], e11);
        e22 = fma(ue, w22[base + m], e22);
        e12 = fma(ue, w12[base + m], e12);
    }

    float eps_I = e11 + e22;
    float eps_D = e11 - e22;
    float eps_II = sqrt(eps_D * eps_D + 4.0f * e12 * e12);

    float e2_inv = f_p0.z;
    float dmin = f_p0.w;
    float delta_kin = sqrt(eps_I * eps_I + e2_inv * eps_II * eps_II);
    float delta = delta_kin + dmin;

    float zeta = pstr / (2.0f * delta);
    float eta_v = zeta * e2_inv;
    // Kreyscher (2000) pressure replacement P0 = P * delta_kin / (delta_kin + delta_min)
    float s1_tgt = 2.0f * zeta * (eps_I - delta_kin);
    float s2_tgt = 2.0f * eta_v * eps_D;
    float s12_tgt = 2.0f * eta_v * e12;

    float s1_raw = (s1_io[c] + alpha_e * s1_tgt) * inv_1pa;
    float s2_raw = (s2_io[c] + alpha_e * s2_tgt) * inv_1pa;
    float s12_raw = (s12_io[c] + alpha_e * s12_tgt) * inv_1pa;

    float s1_c = min(max(s1_raw, -2.0f * pstr - 1.0f), 0.0f);
    float ss_mag = sqrt(s2_raw * s2_raw + 4.0f * s12_raw * s12_raw);
    float ss_cap = pstr + 1.0f;
    float ss_scale = (ss_mag > ss_cap) ? (ss_cap / max(ss_mag, 1.0e-12f)) : 1.0f;
    float s2_c = s2_raw * ss_scale;
    float s12_c = s12_raw * ss_scale;

    s1_io[c] = s1_c;
    s2_io[c] = s2_c;
    s12_io[c] = s12_c;
    ss_io[c] = min(ss_mag, ss_cap);
}

kernel void seaice_evp_vel_s1_edge(
    device const int* ocn_e_idx     [[buffer(0)]],  // [n_ocn_e] ocean edge indices
    device const float* u_cur       [[buffer(1)]],  // [ne]
    device const float* s1          [[buffer(2)]],  // [nc]
    device const float* s2          [[buffer(3)]],  // [nc]
    device const float* s12         [[buffer(4)]],  // [nc]
    device const float* m_ice_e     [[buffer(5)]],  // [ne]
    device const float* a_ice_e     [[buffer(6)]],  // [ne]
    device const float* tau_air_e   [[buffer(7)]],  // [ne]
    device const float* u_ocn_e     [[buffer(8)]],  // [ne]
    device const float* grad_eta_e  [[buffer(9)]],  // [ne]
    device const float* has_ice_e   [[buffer(10)]], // [ne]
    device const float* dw_c0       [[buffer(11)]], // [ne, 3]
    device const float* dw_c1       [[buffer(12)]], // [ne, 3]
    device const int* c0            [[buffer(13)]], // [ne]
    device const int* c1            [[buffer(14)]], // [ne]
    device const int* ep_idx        [[buffer(15)]], // [ne, max_trisk]
    device const float* cor_w       [[buffer(16)]], // [ne, max_trisk]
    device float* u_half_out        [[buffer(17)]], // [ne]
    device float* f_ext_out         [[buffer(18)]], // [ne]
    constant ulong4& u_dim          [[buffer(19)]], // [n_ocn_e, max_trisk, 0, 0]
    constant float4& f_p0           [[buffer(20)]], // [dt_e, u_cap, rho_sw_cw, gravity]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn_e = uint(u_dim.x);
    uint max_tr = uint(u_dim.y);
    if (gid >= n_ocn_e) return;

    uint e = uint(ocn_e_idx[gid]);
    float hi = has_ice_e[e];
    if (hi < 0.5f) {
        u_half_out[e] = 0.0f;
        f_ext_out[e] = 0.0f;
        return;
    }

    float dt_e = f_p0.x;
    float u_cap = f_p0.y;
    float rho_cw = f_p0.z;
    float grav = f_p0.w;

    float mi = m_ice_e[e];
    float m_safe = max(mi, 10.0f);
    float ai = a_ice_e[e];
    float uo = u_ocn_e[e];
    float uc = u_cur[e];

    uint ic0 = uint(c0[e]);
    uint ic1 = uint(c1[e]);
    uint b3 = e * 3u;
    float f_int = (
        dw_c0[b3 + 0u] * s1[ic0] + dw_c0[b3 + 1u] * s2[ic0] + dw_c0[b3 + 2u] * s12[ic0]
        + dw_c1[b3 + 0u] * s1[ic1] + dw_c1[b3 + 1u] * s2[ic1] + dw_c1[b3 + 2u] * s12[ic1]
    );
    float f_ext = ai * tau_air_e[e] + f_int - mi * grav * grad_eta_e[e];
    f_ext_out[e] = f_ext;

    float c_drag = ai * rho_cw * (fabs(uc - uo) + 0.05f);
    uint base = e * max_tr;
    float cor_sum = 0.0f;
    #pragma unroll
    for (uint m = 0u; m < max_tr; ++m) {
        cor_sum = fma(cor_w[base + m], u_cur[uint(ep_idx[base + m])], cor_sum);
    }
    float cor_0 = cor_sum * mi;
    float hdt = 0.5f * dt_e;
    float uh = (m_safe * uc + hdt * (f_ext + cor_0 + c_drag * uo)) / (m_safe + hdt * c_drag);
    u_half_out[e] = clamp(uh, -u_cap, u_cap);
}

kernel void seaice_evp_vel_s2_edge(
    device const int* ocn_e_idx     [[buffer(0)]],  // [n_ocn_e] ocean edge indices
    device float* u_cur_io          [[buffer(1)]],  // [ne]
    device const float* u_half      [[buffer(2)]],  // [ne]
    device const float* f_ext_in    [[buffer(3)]],  // [ne]
    device const float* m_ice_e     [[buffer(4)]],  // [ne]
    device const float* a_ice_e     [[buffer(5)]],  // [ne]
    device const float* u_ocn_e     [[buffer(6)]],  // [ne]
    device const float* has_ice_e   [[buffer(7)]],  // [ne]
    device const int* ep_idx        [[buffer(8)]],  // [ne, max_trisk]
    device const float* cor_w       [[buffer(9)]],  // [ne, max_trisk]
    constant ulong4& u_dim          [[buffer(10)]], // [n_ocn_e, max_trisk, 0, 0]
    constant float4& f_p0           [[buffer(11)]], // [dt_e, u_cap, rho_sw_cw, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn_e = uint(u_dim.x);
    uint max_tr = uint(u_dim.y);
    if (gid >= n_ocn_e) return;

    uint e = uint(ocn_e_idx[gid]);
    if (has_ice_e[e] < 0.5f) {
        u_cur_io[e] = 0.0f;
        return;
    }

    float dt_e = f_p0.x;
    float u_cap = f_p0.y;
    float rho_cw = f_p0.z;

    float mi = m_ice_e[e];
    float m_safe = max(mi, 10.0f);
    float ai = a_ice_e[e];
    float uo = u_ocn_e[e];
    float uc = u_cur_io[e];
    float uh = u_half[e];

    float c_drag = ai * rho_cw * (fabs(uh - uo) + 0.05f);
    uint base = e * max_tr;
    float cor_sum = 0.0f;
    #pragma unroll
    for (uint m = 0u; m < max_tr; ++m) {
        cor_sum = fma(cor_w[base + m], u_half[uint(ep_idx[base + m])], cor_sum);
    }
    float cor_h = cor_sum * mi;
    float rhs = m_safe * uc + dt_e * (f_ext_in[e] + cor_h + c_drag * uo);
    u_cur_io[e] = clamp(rhs / (m_safe + dt_e * c_drag), -u_cap, u_cap);
}

// =========================================================================
// 21. OGCM 2D Barotropic RK3 Subcycle Kernels
// =========================================================================

kernel void ogcm_bt_vel_edge(
    device const int* ocn_e_idx     [[buffer(0)]],  // [n_ocn_e]
    device const float* u0_bt       [[buffer(1)]],  // [ne]
    device const float* eta_bt      [[buffer(2)]],  // [nc]
    device const float* f_baro      [[buffer(3)]],  // [ne]
    device const float* g_inv_dc    [[buffer(4)]],  // [ne]
    device const float* h_col_e     [[buffer(5)]],  // [ne]
    device const int* c0            [[buffer(6)]],  // [ne]
    device const int* c1            [[buffer(7)]],  // [ne]
    device float* u_out             [[buffer(8)]],  // [ne]
    device float* flux_out          [[buffer(9)]],  // [ne]
    device float* u_acc             [[buffer(10)]], // [ne]
    constant ulong4& u_dim          [[buffer(11)]], // [n_ocn_e, accum_u, 0, 0]
    constant float4& f_dt           [[buffer(12)]], // [rk_dt, 1 / (1 + rk_dt * r_bt_pert), 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    if (gid >= uint(u_dim.x)) return;
    uint e = uint(ocn_e_idx[gid]);
    float pgf = g_inv_dc[e] * (eta_bt[uint(c1[e])] - eta_bt[uint(c0[e])]);
    float u_st = clamp((u0_bt[e] + f_dt.x * (pgf + f_baro[e])) * f_dt.y, -2.5f, 2.5f);
    u_out[e] = u_st;
    flux_out[e] = h_col_e[e] * u_st;
    if (u_dim.y != 0u) {
        u_acc[e] += u_st;
    }
}

kernel void ogcm_bt_eta_cell(
    device const int* ocn_c_idx     [[buffer(0)]],  // [n_ocn_c]
    device const float* eta0_bt     [[buffer(1)]],  // [nc] eta^m
    device const float* flux_bt     [[buffer(2)]],  // [ne] H * u^m
    device const int* eoc           [[buffer(3)]],  // [nc, max_eoc]
    device const float* div_w       [[buffer(4)]],  // [nc, max_eoc]
    device float* eta_out           [[buffer(5)]],  // [nc] eta^{m+1}
    device float* eta_fb_out        [[buffer(6)]],  // [nc] (1 + gamma_fb)*eta^{m+1} - gamma_fb*eta^m
    constant ulong4& u_dim          [[buffer(7)]],  // [n_ocn_c, max_eoc, 0, 0]
    constant float4& f_eta          [[buffer(8)]],  // [dt_bt, gamma_fb, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn = uint(u_dim.x);
    uint max_eoc = uint(u_dim.y);
    if (gid >= n_ocn) return;
    uint c = uint(ocn_c_idx[gid]);
    uint base = c * max_eoc;
    float div_f = 0.0f;
    for (uint m = 0u; m < max_eoc; ++m) {
        div_f = fma(flux_bt[uint(eoc[base + m])], div_w[base + m], div_f);
    }
    float eta_m = eta0_bt[c];
    float eta_np1 = clamp(eta_m - f_eta.x * div_f, -5.0f, 5.0f);
    eta_out[c] = eta_np1;
    eta_fb_out[c] = (1.0f + f_eta.y) * eta_np1 - f_eta.y * eta_m;
}

// =========================================================================
// 21b. OGCM 3D Batched Zalesak FCT + z* + Full Redi + Kahan Kernels
//      (Wet-Only Vertical-Sweep Edge Redi + Coalesced float2 Cell Stencils)
// =========================================================================

kernel void ogcm_fct_prep_qp(
    device const float* q           [[buffer(0)]],   // [B, nzo, nc]
    device const float* q_ref       [[buffer(1)]],   // [1] or [B] or [B, nzo, nc]
    device const int* wet_c_idx     [[buffer(2)]],   // [n_wet_c] linear k*nc+c wet cell indices
    device float* qp_out            [[buffer(3)]],   // [B, nzo, nc] (dry cells pre-zeroed)
    constant ulong4& u_dim          [[buffer(4)]],   // [B, nzo, nc, qr_mode]
    constant ulong4& u_dim2         [[buffer(5)]],   // [n_wet_c, 0, 0, 0]
    uint gid [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_dim.x);
    ulong nzo_u = ulong(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    uint qr_mode = uint(u_dim.w);
    ulong n_wet_u = ulong(u_dim2.x);
    ulong g_t = ulong(gid);
    if (g_t >= B_u * n_wet_u) return;

    ulong b = g_t / n_wet_u;
    ulong w_idx = g_t - b * n_wet_u;
    ulong loc = ulong(uint(wet_c_idx[w_idx]));
    ulong g = b * (nzo_u * nc_u) + loc;
    float qr = (qr_mode == 2u) ? q_ref[g] : ((qr_mode == 1u) ? q_ref[b] : q_ref[0]);
    qp_out[g] = q[g] - qr;
}

// 1 thread per surface-wet edge e sweeping 5-tracer tiles over k = 0..k_bot:
// - Hoists c0, c1, inv_dc, w_vor_edge ONCE across all nzo layers and all B tracers
// - Shares wet_ef, wet_int_ef, wet_int_cf, dz_c_int, sx_int, h_e loads across tracers in each tile
// - Eliminates B-fold redundant shared-geometry bandwidth while keeping register footprint bounded
kernel void ogcm_fct_edge(
    device const int* wet_e0_idx    [[buffer(0)]],   // [n_wet_e0] surface-wet edge indices
    device const int* c0_arr        [[buffer(1)]],   // [ne]
    device const int* c1_arr        [[buffer(2)]],   // [ne]
    device const float* inv_dc      [[buffer(3)]],   // [ne]
    device const float* w_vor_edge  [[buffer(4)]],   // [ne]
    device const float* dz_c_int    [[buffer(5)]],   // [nzo-1, nc]
    device const float* qp          [[buffer(6)]],   // [B, nzo, nc]
    device const float* h_e         [[buffer(7)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(8)]],   // [nzo, ne]
    device const float* wet_int_cf  [[buffer(9)]],   // [nzo-1, nc]
    device const float* wet_int_ef  [[buffer(10)]],  // [nzo-1, ne]
    device const float* sx_int      [[buffer(11)]],  // [nzo-1, ne]
    device float* f_dif_out         [[buffer(12)]],  // [B, nzo, ne]
    device float* s_dqdx_ew_out     [[buffer(13)]],  // [B, nzo-1, ne]
    constant ulong4& u_dim          [[buffer(14)]],  // [B, nzo, nc, ne]
    constant ulong4& u_dim2         [[buffer(15)]],  // [n_wet_e0, 0, 0, 0]
    constant float4& f_p            [[buffer(16)]],  // [kappa_redi, enable_redi, 0, 0]
    uint gid [[thread_position_in_grid]])
{
    uint B = uint(u_dim.x);
    uint nzo = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint ne = uint(u_dim.w);
    uint n_wet = uint(u_dim2.x);
    if (gid >= n_wet) return;

    uint e = uint(wet_e0_idx[gid]);
    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    float inv_dc_e = inv_dc[e];
    float wve_e = w_vor_edge[e];
    float neg_kappa = -f_p.x;
    bool full_redi = (f_p.y > 0.5f);
    uint q_vol = nzo * nc;
    uint f_vol = nzo * ne;
    uint s_vol = (nzo - 1u) * ne;

    for (uint b0 = 0u; b0 < B; b0 += 5u) {
        uint b_cnt = min(5u, B - b0);
        float q0_cur[5];
        float q1_cur[5];
        float dq_dx_cur[5];
        float sx_dqdz_lo[5];
        for (uint j = 0u; j < b_cnt; ++j) {
            uint q_b = (b0 + j) * q_vol;
            float q0 = qp[q_b + c0];
            float q1 = qp[q_b + c1];
            q0_cur[j] = q0;
            q1_cur[j] = q1;
            dq_dx_cur[j] = (q1 - q0) * inv_dc_e;
            sx_dqdz_lo[j] = 0.0f;
        }
        bool has_int_lo = false;

        for (uint k = 0u; k < nzo; ++k) {
            uint ke = k * ne + e;
            bool has_next = false;
            bool has_int_hi = false;
            float inv_dz0_hi = 0.0f;
            float inv_dz1_hi = 0.0f;
            float sx_hi = 0.0f;
            if (k + 1u < nzo) {
                has_next = (wet_ef[ke + ne] > 0.5f);
                if (full_redi) {
                    has_int_hi = (wet_int_ef[ke] > 0.5f);
                    if (has_int_hi) {
                        uint wc_int = k * nc;
                        inv_dz0_hi = wet_int_cf[wc_int + c0] / dz_c_int[wc_int + c0];
                        inv_dz1_hi = wet_int_cf[wc_int + c1] / dz_c_int[wc_int + c1];
                        sx_hi = sx_int[ke];
                    }
                }
            }
            float neg_kh = neg_kappa * h_e[ke];
            uint kc_n_off = (k + 1u) * nc;
            for (uint j = 0u; j < b_cnt; ++j) {
                uint b = b0 + j;
                uint q_b = b * q_vol;
                uint f_b = b * f_vol;
                uint s_b = b * s_vol;
                float q0_c = q0_cur[j];
                float q1_c = q1_cur[j];
                float dq_dx_c = dq_dx_cur[j];
                float sx_lo = sx_dqdz_lo[j];
                float q0_next = 0.0f;
                float q1_next = 0.0f;
                float dq_dx_next = 0.0f;
                float sx_dqdz_hi = 0.0f;

                if (has_next) {
                    uint kc_n = q_b + kc_n_off;
                    q0_next = qp[kc_n + c0];
                    q1_next = qp[kc_n + c1];
                    dq_dx_next = (q1_next - q0_next) * inv_dc_e;
                }
                if (full_redi && (k + 1u < nzo)) {
                    if (has_int_hi) {
                        float dqdz_e = 0.5f * ((q0_next - q0_c) * inv_dz0_hi + (q1_next - q1_c) * inv_dz1_hi);
                        sx_dqdz_hi = sx_hi * dqdz_e;
                        float dq_dx_int = 0.5f * (dq_dx_c + dq_dx_next);
                        s_dqdx_ew_out[s_b + ke] = (sx_hi * wve_e) * dq_dx_int;
                    } else {
                        s_dqdx_ew_out[s_b + ke] = 0.0f;
                    }
                }
                float sx_lay = (full_redi && has_int_lo && has_int_hi) ? (0.5f * (sx_dqdz_hi + sx_lo)) : 0.0f;
                float lim_sx = 0.85f * fabs(dq_dx_c);
                float sx_eff = clamp(sx_lay, -lim_sx, lim_sx);
                float grad_eff = dq_dx_c + sx_eff;
                f_dif_out[f_b + ke] = neg_kh * grad_eff;

                q0_cur[j] = q0_next;
                q1_cur[j] = q1_next;
                dq_dx_cur[j] = dq_dx_next;
                sx_dqdz_lo[j] = sx_dqdz_hi;
            }
            if (!has_next) break;
            has_int_lo = has_int_hi;
        }
    }
}

kernel void ogcm_fct_cell_td(
    device const int* wet_c_idx     [[buffer(0)]],   // [n_wet_c] linear k*nc+c wet cell indices
    device const int* nb_c          [[buffer(1)]],   // [nc, 6] precomputed neighbor cell indices
    device const int* eoc           [[buffer(2)]],   // [nc, 6]
    device const float* div_w       [[buffer(3)]],   // [nc, 6]
    device const float* qp          [[buffer(4)]],   // [B, nzo, nc]
    device const float* h_old_z     [[buffer(5)]],   // [nzo, nc]
    device const float* h_new_z     [[buffer(6)]],   // [nzo, nc]
    device const float* h_u_edge    [[buffer(7)]],   // [nzo, ne]
    device const float* w_star      [[buffer(8)]],   // [nzo+1, nc]
    device const float* wet_ef      [[buffer(9)]],   // [nzo, ne]
    device const float* wet_int_cf  [[buffer(10)]],  // [nzo-1, nc]
    device float2* qp_td2_out       [[buffer(11)]],  // [B, nzo, nc] float2(qp, qp_td)
    constant ulong4& u_dim          [[buffer(12)]],  // [B, nzo, nc, ne]
    constant ulong4& u_dim2         [[buffer(13)]],  // [n_wet_c, 0, 0, 0]
    constant float& dt              [[buffer(14)]],
    uint gid [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_dim.x);
    ulong nzo_u = ulong(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    ulong ne_u = ulong(u_dim.w);
    ulong n_wet_u = ulong(u_dim2.x);
    if (ulong(gid) >= n_wet_u) return;

    ulong vol = nzo_u * nc_u;
    ulong loc_u = ulong(wet_c_idx[ulong(gid)]);
    ulong k_u = loc_u / nc_u;
    ulong c_u = loc_u - k_u * nc_u;
    uint k = uint(k_u);
    uint c = uint(c_u);
    uint nzo = uint(nzo_u);

    ulong c6 = c_u * 6ul;
    ulong ke_base = k_u * ne_u;
    uint nb[6];
    float u_out[6];
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        ulong e_d = ulong(uint(eoc[c6 + d]));
        float dw_d = div_w[c6 + d];
        if (dw_d != 0.0f && wet_ef[ke_base + e_d] > 0.5f) {
            nb[d] = uint(nb_c[c6 + d]);
            u_out[d] = dw_d * h_u_edge[ke_base + e_d];
        } else {
            nb[d] = c;
            u_out[d] = 0.0f;
        }
    }
    float w_b = (k + 1u < nzo) ? w_star[(k_u + 1ul) * nc_u + c_u] : 0.0f;
    float wic_b = (k + 1u < nzo) ? wet_int_cf[loc_u] : 0.0f;
    float w_a = (k > 0u) ? w_star[k_u * nc_u + c_u] : 0.0f;
    float wic_a = (k > 0u) ? wet_int_cf[loc_u - nc_u] : 0.0f;
    float h_old_s = max(h_old_z[loc_u], 1.0f);
    float inv_h_new = 1.0f / max(h_new_z[loc_u], 1.0f);

    for (ulong b_u = 0ul; b_u < B_u; ++b_u) {
        ulong qidx = b_u * vol + loc_u;
        ulong qbase = b_u * vol + k_u * nc_u;
        float q0 = qp[qidx];
        float q_st_min = q0;
        float q_st_max = q0;

        float div_fl_h = 0.0f;
        for (uint d = 0u; d < 6u; ++d) {
            float uo = u_out[d];
            if (uo != 0.0f) {
                float qnb = qp[qbase + ulong(nb[d])];
                q_st_min = min(q_st_min, qnb);
                q_st_max = max(q_st_max, qnb);
                div_fl_h += (uo >= 0.0f) ? (uo * q0) : (uo * qnb);
            }
        }

        float fl_below = 0.0f;
        float fl_above = 0.0f;
        if (k + 1u < nzo) {
            float q_p1 = qp[qidx + nc_u];
            if (wic_b > 0.5f) {
                q_st_min = min(q_st_min, q_p1);
                q_st_max = max(q_st_max, q_p1);
            }
            fl_below = ((w_b >= 0.0f) ? (w_b * q_p1) : (w_b * q0)) * wic_b;
        }
        if (k > 0u) {
            float q_m1 = qp[qidx - nc_u];
            if (wic_a > 0.5f) {
                q_st_min = min(q_st_min, q_m1);
                q_st_max = max(q_st_max, q_m1);
            }
            fl_above = ((w_a >= 0.0f) ? (w_a * q0) : (w_a * q_m1)) * wic_a;
        }
        float qtd = (h_old_s * q0 + dt * (-div_fl_h + (fl_below - fl_above))) * inv_h_new;
        qtd = clamp(qtd, q_st_min, q_st_max);
        qp_td2_out[qidx] = float2(q0, qtd);
    }
}

kernel void ogcm_fct_bounds_ratios(
    device const int* wet_c_idx     [[buffer(0)]],   // [n_wet_c]
    device const int* nb_c          [[buffer(1)]],   // [nc, 6]
    device const int* eoc           [[buffer(2)]],   // [nc, 6]
    device const float* div_w       [[buffer(3)]],   // [nc, 6]
    device const float2* qp_td2     [[buffer(4)]],   // [B, nzo, nc] float2(qp, qp_td)
    device const float* h_new_z     [[buffer(5)]],   // [nzo, nc]
    device const float* h_u_edge    [[buffer(6)]],   // [nzo, ne]
    device const float* w_star      [[buffer(7)]],   // [nzo+1, nc]
    device const float* wet_ef      [[buffer(8)]],   // [nzo, ne]
    device const float* wet_int_cf  [[buffer(9)]],   // [nzo-1, nc]
    device uint* r_pm2_out          [[buffer(10)]],  // [B, nzo, nc] packed uint16(r_plus, r_minus) in [0, 1]
    constant ulong4& u_dim          [[buffer(11)]],  // [B, nzo, nc, ne]
    constant ulong4& u_dim2         [[buffer(12)]],  // [n_wet_c, 0, 0, 0]
    constant float& dt              [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    ulong B_u = ulong(u_dim.x);
    ulong nzo_u = ulong(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    ulong ne_u = ulong(u_dim.w);
    ulong n_wet_u = ulong(u_dim2.x);
    if (ulong(gid) >= n_wet_u) return;

    ulong vol = nzo_u * nc_u;
    ulong loc_u = ulong(wet_c_idx[ulong(gid)]);
    ulong k_u = loc_u / nc_u;
    ulong c_u = loc_u - k_u * nc_u;
    uint k = uint(k_u);
    uint c = uint(c_u);
    uint nzo = uint(nzo_u);

    ulong c6 = c_u * 6ul;
    uint nb[6];
    float h_coef[6];
    uint wet_nb_mask = 0u;
    ulong ke_base = k_u * ne_u;
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        ulong e_d = ulong(uint(eoc[c6 + d]));
        float dw_d = div_w[c6 + d];
        if (dw_d != 0.0f && wet_ef[ke_base + e_d] > 0.5f) {
            nb[d] = uint(nb_c[c6 + d]);
            h_coef[d] = 0.5f * fabs(dw_d) * fabs(h_u_edge[ke_base + e_d]);
            wet_nb_mask |= (1u << d);
        } else {
            nb[d] = c;
            h_coef[d] = 0.0f;
        }
    }
    bool w_dn = (k + 1u < nzo) && (wet_int_cf[loc_u] > 0.5f);
    bool w_up = (k > 0u) && (wet_int_cf[loc_u - nc_u] > 0.5f);
    float h_abs_wb = w_dn ? (0.5f * fabs(w_star[(k_u + 1ul) * nc_u + c_u])) : 0.0f;
    float h_abs_wa = w_up ? (0.5f * fabs(w_star[loc_u])) : 0.0f;
    float h_new_s = max(h_new_z[loc_u], 1.0f);
    float eps = 1.0e-12f;

    for (ulong b_u = 0ul; b_u < B_u; ++b_u) {
        ulong qidx = b_u * vol + loc_u;
        ulong qbase = b_u * vol + k_u * nc_u;
        float2 q0_2 = qp_td2[qidx];
        float q0 = q0_2.x;
        float qtd0 = q0_2.y;
        float q_max = max(q0, qtd0);
        float q_min = min(q0, qtd0);

        float p_plus_h = 0.0f;
        float p_minus_h = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 6u; ++d) {
            if ((wet_nb_mask & (1u << d)) != 0u) {
                float2 qn_2 = qp_td2[qbase + ulong(nb[d])];
                q_max = max(q_max, max(qn_2.x, qn_2.y));
                q_min = min(q_min, min(qn_2.x, qn_2.y));
                float a_in = h_coef[d] * (q0 - qn_2.x);
                p_plus_h  += max(a_in, 0.0f);
                p_minus_h += max(-a_in, 0.0f);
            }
        }

        float p_plus_v = 0.0f;
        float p_minus_v = 0.0f;
        if (w_dn) {
            float2 qd_2 = qp_td2[qidx + nc_u];
            q_max = max(q_max, max(qd_2.x, qd_2.y));
            q_min = min(q_min, min(qd_2.x, qd_2.y));
            float av_b = h_abs_wb * (q0 - qd_2.x);
            p_plus_v  += max(av_b, 0.0f);
            p_minus_v += max(-av_b, 0.0f);
        }
        if (w_up) {
            float2 qu_2 = qp_td2[qidx - nc_u];
            q_max = max(q_max, max(qu_2.x, qu_2.y));
            q_min = min(q_min, min(qu_2.x, qu_2.y));
            float av_a = h_abs_wa * (qu_2.x - q0);
            p_plus_v  += max(-av_a, 0.0f);
            p_minus_v += max(av_a, 0.0f);
        }

        float p_plus  = dt * (p_plus_h  + p_plus_v);
        float p_minus = dt * (p_minus_h + p_minus_v);
        float q_plus  = h_new_s * max(q_max - qtd0, 0.0f);
        float q_minus = h_new_s * max(qtd0 - q_min, 0.0f);

        float rp = (p_plus  > eps) ? clamp(q_plus  / (p_plus  + eps), 0.0f, 1.0f) : 1.0f;
        float rm = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;
        r_pm2_out[qidx] = pack_u16_2(rp, rm);
    }
}

kernel void ogcm_fct_limit_kahan(
    device const int* wet_c_idx     [[buffer(0)]],   // [n_wet_c]
    device const int* nb_c          [[buffer(1)]],   // [nc, 6]
    device const int* eoc           [[buffer(2)]],   // [nc, 6]
    device const float* div_w       [[buffer(3)]],   // [nc, 6]
    device const float* active_w    [[buffer(4)]],   // [nc, 6] active_eoc * inv_area_c
    device const float* qp          [[buffer(5)]],   // [B, nzo, nc]
    device const float* f_nl_q      [[buffer(6)]],   // [B, nzo-1, nc]
    device const float* h_old_z     [[buffer(7)]],   // [nzo, nc]
    device const float* h_new_z     [[buffer(8)]],   // [nzo, nc]
    device const float* h_u_edge    [[buffer(9)]],   // [nzo, ne]
    device const float* w_star      [[buffer(10)]],  // [nzo+1, nc]
    device const float* f_dif       [[buffer(11)]],  // [B, nzo, ne]
    device const float* s_dqdx_ew   [[buffer(12)]],  // [B, nzo-1, ne]
    device const uint* r_pm2        [[buffer(13)]],  // [B, nzo, nc] packed uint16(r_plus, r_minus)
    device const float* wet_ef      [[buffer(14)]],  // [nzo, ne]
    device const float* wet_int_cf  [[buffer(15)]],  // [nzo-1, nc]
    device float* q_out             [[buffer(16)]],  // [B, nzo, nc]
    device float* q_comp_out        [[buffer(17)]],  // [N_comp, nzo, nc]
    constant ulong4& u_dim          [[buffer(18)]],  // [B, nzo, nc, ne]
    constant ulong4& u_dim2         [[buffer(19)]],  // [n_wet_c, skip_nl_flux, kahan_map, 0]
    constant float4& f_p            [[buffer(20)]],  // [dt, kappa_redi, enable_redi, 0]
    uint gid [[thread_position_in_grid]])
{
    uint B = uint(u_dim.x);
    uint nzo = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint ne = uint(u_dim.w);
    uint n_wet = uint(u_dim2.x);
    bool skip_nl = (uint(u_dim2.y) != 0u);
    ulong kahan_map = ulong(u_dim2.z);
    if (uint(gid) >= n_wet) return;

    uint vol = nzo * nc;
    uint loc_u = uint(wet_c_idx[uint(gid)]);
    uint k = loc_u / nc;
    uint c = loc_u - k * nc;

    uint c6 = c * 6u;
    uint ke_base = k * ne;
    uint eid[6];
    uint nb[6];
    float dw[6];
    float u_out[6];
    uint wet_e_mask = 0u;
    uint active_mask = 0u;
    for (uint d = 0u; d < 6u; ++d) {
        uint e_d = uint(eoc[c6 + d]);
        eid[d] = e_d;
        float dw_d = div_w[c6 + d];
        dw[d] = dw_d;
        if (active_w[c6 + d] != 0.0f) active_mask |= (1u << d);
        if (dw_d != 0.0f && wet_ef[ke_base + e_d] > 0.5f) {
            nb[d] = uint(nb_c[c6 + d]);
            u_out[d] = dw_d * h_u_edge[ke_base + e_d];
            wet_e_mask |= (1u << d);
        } else {
            nb[d] = c;
            u_out[d] = 0.0f;
        }
    }

    float dt = f_p.x;
    float kappa = f_p.y;
    bool full_redi = (f_p.z > 0.5f);
    float inv_dt_safe = 1.0f / max(dt, 1.0f);
    float h_new_0 = max(h_new_z[loc_u], 1.0f);
    float inv_h_new = 1.0f / h_new_0;
    float dh_z = h_new_z[loc_u] - h_old_z[loc_u];
    bool w_dn = (k + 1u < nzo) && (wet_int_cf[loc_u] > 0.5f);
    float w_b = w_dn ? w_star[(k + 1u) * nc + c] : 0.0f;
    float h_min_b = w_dn ? min(h_new_0, max(h_new_z[loc_u + nc], 1.0f)) : 1.0f;
    bool w_up = (k > 0u) && (wet_int_cf[loc_u - nc] > 0.5f);
    float w_a = w_up ? w_star[loc_u] : 0.0f;
    float h_min_a = w_up ? min(max(h_new_z[loc_u - nc], 1.0f), h_new_0) : 1.0f;
    uint slice_e = nzo * ne;
    uint slice_vi = (nzo - 1u) * nc;
    uint slice_se = (nzo - 1u) * ne;

    for (uint b_u = 0u; b_u < B; ++b_u) {
        uint qidx = b_u * vol + loc_u;
        uint qbase = b_u * vol + k * nc;
        uint ebase = b_u * slice_e + ke_base;
        float rp0 = 0.0f;
        float rm0 = 0.0f;
        unpack_u16_2(r_pm2[qidx], rp0, rm0);
        float qp0 = qp[qidx];

        float div_h = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 6u; ++d) {
            if ((wet_e_mask & (1u << d)) != 0u) {
                uint nidx = qbase + nb[d];
                float qn = qp[nidx];
                float uo = u_out[d];
                float df_l = (uo >= 0.0f) ? (uo * qp0) : (uo * qn);
                float oe = (0.5f * fabs(uo)) * (qn - qp0);
                float rp_n = 0.0f;
                float rm_n = 0.0f;
                unpack_u16_2(r_pm2[nidx], rp_n, rm_n);
                float c_lim = (oe >= 0.0f) ? min(rm0, rp_n) : min(rp0, rm_n);
                div_h += df_l + c_lim * oe + dw[d] * f_dif[ebase + eid[d]];
            }
        }

        uint vi_base = b_u * slice_vi;
        uint se_base = b_u * slice_se;

        float fv_below = 0.0f;
        if (w_dn) {
            uint vi = vi_base + loc_u;
            float q_dn = qp[qidx + nc];
            float fa_b = (w_b >= 0.0f) ? (w_b * q_dn) : (w_b * qp0);
            float av_b = 0.5f * fabs(w_b) * (qp0 - q_dn);
            float rp_b = 0.0f;
            float rm_b = 0.0f;
            unpack_u16_2(r_pm2[qidx + nc], rp_b, rm_b);
            float cv_b = (av_b >= 0.0f) ? min(rm_b, rp0) : min(rp_b, rm0);
            float f_adv_v = fa_b + cv_b * av_b;

            float q_span_b = fabs(q_dn - qp0);
            float cap_b = 0.25f * h_min_b * q_span_b * inv_dt_safe;
            float f_redi_b = 0.0f;
            if (full_redi) {
                uint se_k = se_base + ke_base;
                float sdg = 0.0f;
                for (uint d = 0u; d < 6u; ++d) {
                    if ((active_mask & (1u << d)) != 0u) {
                        sdg = fma(active_w[c6 + d], s_dqdx_ew[se_k + eid[d]], sdg);
                    }
                }
                f_redi_b = clamp(kappa * sdg, -cap_b, cap_b);
            }
            float fnl_b = 0.0f;
            if (!skip_nl) {
                fnl_b = clamp(f_nl_q[vi], -cap_b, cap_b);
            }
            fv_below = f_adv_v + f_redi_b + fnl_b;
        }

        float fv_above = 0.0f;
        if (w_up) {
            uint vi = vi_base + loc_u - nc;
            float q_up = qp[qidx - nc];
            float fa_a = (w_a >= 0.0f) ? (w_a * qp0) : (w_a * q_up);
            float av_a = 0.5f * fabs(w_a) * (q_up - qp0);
            float rp_a = 0.0f;
            float rm_a = 0.0f;
            unpack_u16_2(r_pm2[qidx - nc], rp_a, rm_a);
            float cv_a = (av_a >= 0.0f) ? min(rm0, rp_a) : min(rp0, rm_a);
            float f_adv_v = fa_a + cv_a * av_a;

            float q_span_a = fabs(qp0 - q_up);
            float cap_a = 0.25f * h_min_a * q_span_a * inv_dt_safe;
            float f_redi_a = 0.0f;
            if (full_redi) {
                uint se_km1 = se_base + (k - 1u) * ne;
                float sdg = 0.0f;
                for (uint d = 0u; d < 6u; ++d) {
                    if ((active_mask & (1u << d)) != 0u) {
                        sdg = fma(active_w[c6 + d], s_dqdx_ew[se_km1 + eid[d]], sdg);
                    }
                }
                f_redi_a = clamp(kappa * sdg, -cap_a, cap_a);
            }
            float fnl_a = 0.0f;
            if (!skip_nl) {
                fnl_a = clamp(f_nl_q[vi], -cap_a, cap_a);
            }
            fv_above = f_adv_v + f_redi_a + fnl_a;
        }

        float dq_fct = (dt * (-div_h + (fv_below - fv_above)) - dh_z * qp0) * inv_h_new;

        float q_old = q_out[qidx];
        uint c_nib = (kahan_map == 0ul) ? b_u : uint((kahan_map >> (4u * b_u)) & 15ul);
        if (c_nib == 15u) {
            q_out[qidx] = q_old + dq_fct;
        } else {
            uint cidx = c_nib * vol + loc_u;
            float y = dq_fct + q_comp_out[cidx];
            float t = q_old + y;
            float new_comp = (fabs(q_old) >= fabs(y)) ? ((q_old - t) + y) : ((y - t) + q_old);
            q_out[qidx] = t;
            q_comp_out[cidx] = new_comp;
        }
    }
}

kernel void ogcm_fct_limit_kahan_col(
    device const int* wet_c0_idx    [[buffer(0)]],   // [n_wet_c0]
    device const int* k_bot_c       [[buffer(1)]],   // [n_wet_c0]
    device const float* wet_cf      [[buffer(2)]],   // [nzo, nc]
    device const int* nb_c          [[buffer(3)]],   // [nc, 6]
    device const int* eoc           [[buffer(4)]],   // [nc, 6]
    device const float* div_w       [[buffer(5)]],   // [nc, 6]
    device const float* active_w    [[buffer(6)]],   // [nc, 6] active_eoc * inv_area_c
    device const float* qp          [[buffer(7)]],   // [B, nzo, nc]
    device const float* f_nl_q      [[buffer(8)]],   // [B, nzo-1, nc]
    device const float* h_old_z     [[buffer(9)]],   // [nzo, nc]
    device const float* h_new_z     [[buffer(10)]],  // [nzo, nc]
    device const float* h_u_edge    [[buffer(11)]],  // [nzo, ne]
    device const float* w_star      [[buffer(12)]],  // [nzo+1, nc]
    device const float* f_dif       [[buffer(13)]],  // [B, nzo, ne]
    device const float* s_dqdx_ew   [[buffer(14)]],  // [B, nzo-1, ne]
    device const uint* r_pm2        [[buffer(15)]],  // [B, nzo, nc] packed uint16(r_plus, r_minus)
    device const float* wet_ef      [[buffer(16)]],  // [nzo, ne]
    device const float* wet_int_cf  [[buffer(17)]],  // [nzo-1, nc]
    device float* q_out             [[buffer(18)]],  // [B, nzo, nc]
    device float* q_comp_out        [[buffer(19)]],  // [N_comp, nzo, nc]
    constant ulong4& u_dim          [[buffer(20)]],  // [B, nzo, nc, ne]
    constant ulong4& u_dim2         [[buffer(21)]],  // [n_wet_c0, skip_nl_flux, kahan_map, 0]
    constant float4& f_p            [[buffer(22)]],  // [dt, kappa_redi, enable_redi, 0]
    uint gid [[thread_position_in_grid]])
{
    uint B = uint(u_dim.x);
    uint nzo = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint ne = uint(u_dim.w);
    uint n_wet0 = uint(u_dim2.x);
    bool skip_nl = (uint(u_dim2.y) != 0u);
    ulong kahan_map = ulong(u_dim2.z);
    if (uint(gid) >= n_wet0) return;

    uint vol = nzo * nc;
    uint c = uint(wet_c0_idx[uint(gid)]);
    uint k_bot = min(uint(k_bot_c[uint(gid)]), nzo - 1u);
    uint c6 = c * 6u;

    uint eid[6];
    uint nb[6];
    float dw[6];
    float aw[6];
    uint active_mask = 0u;
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        eid[d] = uint(eoc[c6 + d]);
        nb[d] = uint(nb_c[c6 + d]);
        dw[d] = div_w[c6 + d];
        float aw_d = active_w[c6 + d];
        aw[d] = aw_d;
        if (aw_d != 0.0f) active_mask |= (1u << d);
    }

    float dt = f_p.x;
    float kappa = f_p.y;
    bool full_redi = (f_p.z > 0.5f);
    float inv_dt_safe = 1.0f / max(dt, 1.0f);
    uint slice_e = nzo * ne;
    uint slice_vi = (nzo - 1u) * nc;
    uint slice_se = (nzo - 1u) * ne;

    for (uint b_u = 0u; b_u < B; ++b_u) {
        uint c_nib = (kahan_map == 0ul) ? b_u : uint((kahan_map >> (4u * b_u)) & 15ul);
        float fv_above = 0.0f;
        for (uint k = 0u; k <= k_bot; ++k) {
            uint loc_u = k * nc + c;
            if (wet_cf[loc_u] <= 0.5f) {
                fv_above = 0.0f;
                continue;
            }
            uint ke_base = k * ne;
            uint qidx = b_u * vol + loc_u;
            uint qbase = b_u * vol + k * nc;
            uint ebase = b_u * slice_e + ke_base;
            float h_new_0 = max(h_new_z[loc_u], 1.0f);
            float inv_h_new = 1.0f / h_new_0;
            float dh_z = h_new_z[loc_u] - h_old_z[loc_u];

            float rp0 = 0.0f;
            float rm0 = 0.0f;
            unpack_u16_2(r_pm2[qidx], rp0, rm0);
            float qp0 = qp[qidx];

            float div_h = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 6u; ++d) {
                float dw_d = dw[d];
                if (dw_d != 0.0f && wet_ef[ke_base + eid[d]] > 0.5f) {
                    float uo = dw_d * h_u_edge[ke_base + eid[d]];
                    uint nidx = qbase + nb[d];
                    float qn = qp[nidx];
                    float df_l = (uo >= 0.0f) ? (uo * qp0) : (uo * qn);
                    float oe = (0.5f * fabs(uo)) * (qn - qp0);
                    float rp_n = 0.0f;
                    float rm_n = 0.0f;
                    unpack_u16_2(r_pm2[nidx], rp_n, rm_n);
                    float c_lim = (oe >= 0.0f) ? min(rm0, rp_n) : min(rp0, rm_n);
                    div_h += df_l + c_lim * oe + dw_d * f_dif[ebase + eid[d]];
                }
            }

            bool w_dn = (k + 1u < nzo) && (wet_int_cf[loc_u] > 0.5f);
            float fv_below = 0.0f;
            if (w_dn) {
                float w_b = w_star[(k + 1u) * nc + c];
                float h_min_b = min(h_new_0, max(h_new_z[loc_u + nc], 1.0f));
                uint vi = b_u * slice_vi + loc_u;
                float q_dn = qp[qidx + nc];
                float fa_b = (w_b >= 0.0f) ? (w_b * q_dn) : (w_b * qp0);
                float av_b = 0.5f * fabs(w_b) * (qp0 - q_dn);
                float rp_b = 0.0f;
                float rm_b = 0.0f;
                unpack_u16_2(r_pm2[qidx + nc], rp_b, rm_b);
                float cv_b = (av_b >= 0.0f) ? min(rm_b, rp0) : min(rp_b, rm0);
                float f_adv_v = fa_b + cv_b * av_b;

                float q_span_b = fabs(q_dn - qp0);
                float cap_b = 0.25f * h_min_b * q_span_b * inv_dt_safe;
                float f_redi_b = 0.0f;
                if (full_redi) {
                    uint se_k = b_u * slice_se + ke_base;
                    float sdg = 0.0f;
                    #pragma unroll
                    for (uint d = 0u; d < 6u; ++d) {
                        if ((active_mask & (1u << d)) != 0u) {
                            sdg = fma(aw[d], s_dqdx_ew[se_k + eid[d]], sdg);
                        }
                    }
                    f_redi_b = clamp(kappa * sdg, -cap_b, cap_b);
                }
                float fnl_b = skip_nl ? 0.0f : clamp(f_nl_q[vi], -cap_b, cap_b);
                fv_below = f_adv_v + f_redi_b + fnl_b;
            }

            float dq_fct = (dt * (-div_h + (fv_below - fv_above)) - dh_z * qp0) * inv_h_new;
            float q_old = q_out[qidx];
            if (c_nib == 15u) {
                q_out[qidx] = q_old + dq_fct;
            } else {
                uint cidx = c_nib * vol + loc_u;
                float y = dq_fct + q_comp_out[cidx];
                float t = q_old + y;
                float new_comp = (fabs(q_old) >= fabs(y)) ? ((q_old - t) + y) : ((y - t) + q_old);
                q_out[qidx] = t;
                q_comp_out[cidx] = new_comp;
            }
            fv_above = fv_below;
        }
    }
}

kernel void ogcm_fct_limit_kahan_k8(
    device const int* wet_c0_idx    [[buffer(0)]],   // [n_wet_c0]
    device const int* k_bot_c       [[buffer(1)]],   // [n_wet_c0]
    device const float* wet_cf      [[buffer(2)]],   // [nzo, nc]
    device const int* nb_c          [[buffer(3)]],   // [nc, 6]
    device const int* eoc           [[buffer(4)]],   // [nc, 6]
    device const float* div_w       [[buffer(5)]],   // [nc, 6]
    device const float* active_w    [[buffer(6)]],   // [nc, 6] active_eoc * inv_area_c
    device const float* qp          [[buffer(7)]],   // [B, nzo, nc]
    device const float* f_nl_q      [[buffer(8)]],   // [B, nzo-1, nc]
    device const float* h_old_z     [[buffer(9)]],   // [nzo, nc]
    device const float* h_new_z     [[buffer(10)]],  // [nzo, nc]
    device const float* h_u_edge    [[buffer(11)]],  // [nzo, ne]
    device const float* w_star      [[buffer(12)]],  // [nzo+1, nc]
    device const float* f_dif       [[buffer(13)]],  // [B, nzo, ne]
    device const float* s_dqdx_ew   [[buffer(14)]],  // [B, nzo-1, ne]
    device const uint* r_pm2        [[buffer(15)]],  // [B, nzo, nc] packed uint16(r_plus, r_minus)
    device const float* wet_ef      [[buffer(16)]],  // [nzo, ne]
    device const float* wet_int_cf  [[buffer(17)]],  // [nzo-1, nc]
    device float* q_out             [[buffer(18)]],  // [B, nzo, nc]
    device float* q_comp_out        [[buffer(19)]],  // [N_comp, nzo, nc]
    constant ulong4& u_dim          [[buffer(20)]],  // [B, nzo, nc, ne]
    constant ulong4& u_dim2         [[buffer(21)]],  // [n_wet_c0, skip_nl_flux, kahan_map, n_k_grp]
    constant float4& f_p            [[buffer(22)]],  // [dt, kappa_redi, enable_redi, 0]
    uint gid [[thread_position_in_grid]])
{
    uint B = uint(u_dim.x);
    uint nzo = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint ne = uint(u_dim.w);
    uint n_wet0 = uint(u_dim2.x);
    bool skip_nl = (uint(u_dim2.y) != 0u);
    ulong kahan_map = ulong(u_dim2.z);
    uint n_k_grp = uint(u_dim2.w);
    if (uint(gid) >= n_wet0 * n_k_grp) return;

    uint k_grp = uint(gid) / n_wet0;
    uint col_i = uint(gid) - k_grp * n_wet0;
    uint k0 = k_grp * 8u;
    uint k_bot = min(uint(k_bot_c[col_i]), nzo - 1u);
    if (k0 > k_bot) return;
    uint k_end = min(k0 + 7u, k_bot);
    uint c = uint(wet_c0_idx[col_i]);

    uint vol = nzo * nc;
    uint c6 = c * 6u;
    uint eid[6];
    uint nb[6];
    float dw[6];
    float aw[6];
    uint active_mask = 0u;
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        eid[d] = uint(eoc[c6 + d]);
        nb[d] = uint(nb_c[c6 + d]);
        dw[d] = div_w[c6 + d];
        float aw_d = active_w[c6 + d];
        aw[d] = aw_d;
        if (aw_d != 0.0f) active_mask |= (1u << d);
    }

    float dt = f_p.x;
    float kappa = f_p.y;
    bool full_redi = (f_p.z > 0.5f);
    float inv_dt_safe = 1.0f / max(dt, 1.0f);
    uint slice_e = nzo * ne;
    uint slice_vi = (nzo - 1u) * nc;
    uint slice_se = (nzo - 1u) * ne;

    for (uint b0 = 0u; b0 < B; b0 += 5u) {
        uint b_cnt = min(5u, B - b0);
        float fv_above_b[5];
        float qp0_b[5];
        uint rpm0_b[5];
        #pragma unroll
        for (uint j = 0u; j < 5u; ++j) {
            fv_above_b[j] = 0.0f;
            qp0_b[j] = 0.0f;
            rpm0_b[j] = 0u;
        }

        uint loc0 = k0 * nc + c;
        bool have_cur = (wet_cf[loc0] > 0.5f);
        if (have_cur) {
            #pragma unroll
            for (uint j = 0u; j < 5u; ++j) {
                if (j < b_cnt) {
                    uint qidx0 = (b0 + j) * vol + loc0;
                    qp0_b[j] = qp[qidx0];
                    rpm0_b[j] = r_pm2[qidx0];
                }
            }
            if (k0 > 0u && wet_int_cf[loc0 - nc] > 0.5f) {
                float w_a0 = w_star[loc0];
                float h_min_a0 = min(max(h_new_z[loc0 - nc], 1.0f), max(h_new_z[loc0], 1.0f));
                uint se_km1 = (k0 - 1u) * ne;
                uint vi0_a = loc0 - nc;
                #pragma unroll
                for (uint j = 0u; j < 5u; ++j) {
                    if (j < b_cnt) {
                        uint b_u = b0 + j;
                        uint qidx0 = b_u * vol + loc0;
                        float q_up = qp[qidx0 - nc];
                        float qp0 = qp0_b[j];
                        float rp0 = 0.0f;
                        float rm0 = 0.0f;
                        unpack_u16_2(rpm0_b[j], rp0, rm0);
                        float fa_a = (w_a0 >= 0.0f) ? (w_a0 * qp0) : (w_a0 * q_up);
                        float av_a = 0.5f * fabs(w_a0) * (q_up - qp0);
                        float rp_a = 0.0f;
                        float rm_a = 0.0f;
                        unpack_u16_2(r_pm2[qidx0 - nc], rp_a, rm_a);
                        float cv_a = (av_a >= 0.0f) ? min(rm0, rp_a) : min(rp0, rm_a);
                        float f_adv_v = fa_a + cv_a * av_a;
                        float q_span_a = fabs(qp0 - q_up);
                        float cap_a = 0.25f * h_min_a0 * q_span_a * inv_dt_safe;
                        float f_redi_a = 0.0f;
                        if (full_redi) {
                            uint se_b = b_u * slice_se + se_km1;
                            float sdg = 0.0f;
                            #pragma unroll
                            for (uint d = 0u; d < 6u; ++d) {
                                if ((active_mask & (1u << d)) != 0u) {
                                    sdg = fma(aw[d], s_dqdx_ew[se_b + eid[d]], sdg);
                                }
                            }
                            f_redi_a = clamp(kappa * sdg, -cap_a, cap_a);
                        }
                        float fnl_a = skip_nl ? 0.0f : clamp(f_nl_q[b_u * slice_vi + vi0_a], -cap_a, cap_a);
                        fv_above_b[j] = f_adv_v + f_redi_a + fnl_a;
                    }
                }
            }
        }

        for (uint k = k0; k <= k_end; ++k) {
            uint loc_u = k * nc + c;
            if (wet_cf[loc_u] <= 0.5f) {
                #pragma unroll
                for (uint j = 0u; j < 5u; ++j) fv_above_b[j] = 0.0f;
                have_cur = false;
                continue;
            }
            if (!have_cur) {
                #pragma unroll
                for (uint j = 0u; j < 5u; ++j) {
                    if (j < b_cnt) {
                        uint qidx_c = (b0 + j) * vol + loc_u;
                        qp0_b[j] = qp[qidx_c];
                        rpm0_b[j] = r_pm2[qidx_c];
                    }
                }
                have_cur = true;
            }

            uint ke_base = k * ne;
            float u_out[6];
            uint wet_e_mask = 0u;
            #pragma unroll
            for (uint d = 0u; d < 6u; ++d) {
                float dw_d = dw[d];
                if (dw_d != 0.0f && wet_ef[ke_base + eid[d]] > 0.5f) {
                    u_out[d] = dw_d * h_u_edge[ke_base + eid[d]];
                    wet_e_mask |= (1u << d);
                } else {
                    u_out[d] = 0.0f;
                }
            }

            float h_new_0 = max(h_new_z[loc_u], 1.0f);
            float inv_h_new = 1.0f / h_new_0;
            float dh_z = h_new_z[loc_u] - h_old_z[loc_u];
            bool w_dn = (k + 1u < nzo) && (wet_int_cf[loc_u] > 0.5f);
            float w_b = w_dn ? w_star[(k + 1u) * nc + c] : 0.0f;
            float h_min_b = w_dn ? min(h_new_0, max(h_new_z[loc_u + nc], 1.0f)) : 1.0f;

            #pragma unroll
            for (uint j = 0u; j < 5u; ++j) {
                if (j < b_cnt) {
                    uint b_u = b0 + j;
                    uint qidx = b_u * vol + loc_u;
                    uint qbase = b_u * vol + k * nc;
                    uint ebase = b_u * slice_e + ke_base;
                    float qp0 = qp0_b[j];
                    float rp0 = 0.0f;
                    float rm0 = 0.0f;
                    unpack_u16_2(rpm0_b[j], rp0, rm0);

                    float div_h = 0.0f;
                    #pragma unroll
                    for (uint d = 0u; d < 6u; ++d) {
                        if ((wet_e_mask & (1u << d)) != 0u) {
                            uint nidx = qbase + nb[d];
                            float qn = qp[nidx];
                            float uo = u_out[d];
                            float df_l = (uo >= 0.0f) ? (uo * qp0) : (uo * qn);
                            float oe = (0.5f * fabs(uo)) * (qn - qp0);
                            float rp_n = 0.0f;
                            float rm_n = 0.0f;
                            unpack_u16_2(r_pm2[nidx], rp_n, rm_n);
                            float c_lim = (oe >= 0.0f) ? min(rm0, rp_n) : min(rp0, rm_n);
                            div_h += df_l + c_lim * oe + dw[d] * f_dif[ebase + eid[d]];
                        }
                    }

                    float fv_below = 0.0f;
                    float q_dn = 0.0f;
                    uint rpm_b = 0u;
                    if (w_dn) {
                        uint vi = b_u * slice_vi + loc_u;
                        q_dn = qp[qidx + nc];
                        float fa_b = (w_b >= 0.0f) ? (w_b * q_dn) : (w_b * qp0);
                        float av_b = 0.5f * fabs(w_b) * (qp0 - q_dn);
                        rpm_b = r_pm2[qidx + nc];
                        float rp_b = 0.0f;
                        float rm_b = 0.0f;
                        unpack_u16_2(rpm_b, rp_b, rm_b);
                        float cv_b = (av_b >= 0.0f) ? min(rm_b, rp0) : min(rp_b, rm0);
                        float f_adv_v = fa_b + cv_b * av_b;

                        float q_span_b = fabs(q_dn - qp0);
                        float cap_b = 0.25f * h_min_b * q_span_b * inv_dt_safe;
                        float f_redi_b = 0.0f;
                        if (full_redi) {
                            uint se_k = b_u * slice_se + ke_base;
                            float sdg = 0.0f;
                            #pragma unroll
                            for (uint d = 0u; d < 6u; ++d) {
                                if ((active_mask & (1u << d)) != 0u) {
                                    sdg = fma(aw[d], s_dqdx_ew[se_k + eid[d]], sdg);
                                }
                            }
                            f_redi_b = clamp(kappa * sdg, -cap_b, cap_b);
                        }
                        float fnl_b = skip_nl ? 0.0f : clamp(f_nl_q[vi], -cap_b, cap_b);
                        fv_below = f_adv_v + f_redi_b + fnl_b;
                    }

                    float dq_fct = (dt * (-div_h + (fv_below - fv_above_b[j])) - dh_z * qp0) * inv_h_new;
                    float q_old = q_out[qidx];
                    uint c_nib = (kahan_map == 0ul) ? b_u : uint((kahan_map >> (4u * b_u)) & 15ul);
                    if (c_nib == 15u) {
                        q_out[qidx] = q_old + dq_fct;
                    } else {
                        uint cidx = c_nib * vol + loc_u;
                        float y = dq_fct + q_comp_out[cidx];
                        float t = q_old + y;
                        float new_comp = (fabs(q_old) >= fabs(y)) ? ((q_old - t) + y) : ((y - t) + q_old);
                        q_out[qidx] = t;
                        q_comp_out[cidx] = new_comp;
                    }
                    fv_above_b[j] = fv_below;
                    qp0_b[j] = q_dn;
                    rpm0_b[j] = rpm_b;
                }
            }
            if (!w_dn) have_cur = false;
        }
    }
}

// =========================================================================
// 22. Fused FlexPFT Marine BGC Column + Sinking + OMIP/mocsy 2.0 Carbonate
// =========================================================================

kernel void ocean_bgc_column_col(
    device float* no3_io            [[buffer(0)]],  // [nzo, nc]
    device float* phy_io            [[buffer(1)]],  // [nzo, nc]
    device float* zoo_io            [[buffer(2)]],  // [nzo, nc]
    device float* det_n_io          [[buffer(3)]],  // [nzo, nc]
    device float* det_c_io          [[buffer(4)]],  // [nzo, nc]
    device float* dic_io            [[buffer(5)]],  // [nzo, nc]
    device float* alk_io            [[buffer(6)]],  // [nzo, nc]
    device float* no3_comp_io       [[buffer(7)]],  // [nzo, nc]
    device float* dic_comp_io       [[buffer(8)]],  // [nzo, nc]
    device float* alk_comp_io       [[buffer(9)]],  // [nzo, nc]
    device const float* temp_k      [[buffer(10)]], // [nzo, nc]
    device const float* sal_psu     [[buffer(11)]], // [nzo, nc]
    device const float* h_c         [[buffer(12)]], // [nzo, nc]
    device const float* wet_cf      [[buffer(13)]], // [nzo, nc]
    device const float* sfc_in      [[buffer(14)]], // [5, nc]: h0_new, sw_par_sfc, u10_ocn, f_seaice, co2_ppmv
    device float* diag_3d           [[buffer(15)]], // [3, nzo, nc]: chl, npp_c, c_to_n
    device float* diag_2d           [[buffer(16)]], // [10, nc]: fgco2, spco2, ph, intpp, epc100, fgo2, denit, omz_frac, n2fix, omega_calc_bot
    device float* o2_io             [[buffer(17)]], // [nzo, nc] (dummy [1] when has_o2==0)
    device float* o2_comp_io        [[buffer(18)]], // [nzo, nc] (dummy [1] when has_o2==0)
    device float* phy_c_io          [[buffer(19)]], // [nzo, nc] prognostic phytoplankton C
    constant ulong4& u_dim          [[buffer(20)]], // [nzo, nc, flags (bit0=o2, bit1=fe), k_epc100]
    constant float4& f_p0           [[buffer(21)]], // [dt, co2_ppmv, rho_sw, o2_suboxic]
    constant float4& f_p1           [[buffer(22)]], // [mu_max_d, alpha_i, zoo_g_max_d, det_w_sink_m_d]
    constant float4& f_p2           [[buffer(23)]], // [det_remin_d, rain_ratio_caco3, zeta_chl, n2fix_max]
    device float* fe_io             [[buffer(24)]], // [nzo, nc] 3D dissolved Fe (dummy [1] when has_fe==0)
    device float* fe_comp_io        [[buffer(25)]], // [nzo, nc] 3D Fe Kahan comp
    constant float4& f_p3           [[buffer(26)]], // [sec_day, r_fe_to_c, fe_half_sat, fe_ligand]
    constant float4& f_p4           [[buffer(27)]], // [fe_scav_ex_d, fe_scav_bg_d, fe_sed_bg, fe_sed_surf]
    constant float4& f_p5           [[buffer(28)]], // [p_bar_per_m, v0_hat_d, a0_hat, f_det_export_max]
    device const int* wet_c0_idx    [[buffer(29)]], // [n_wet0] surface-wet ocean column indices
    constant ulong4& u_dim2         [[buffer(30)]], // [n_wet0, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint bgc_flags = uint(u_dim.z);
    bool has_o2 = (bgc_flags & 1u) != 0u;
    bool has_fe = (bgc_flags & 2u) != 0u;
    uint k_epc100 = min(uint(u_dim.w), (nzo > 0u) ? (nzo - 1u) : 0u);
    uint n_wet0 = uint(u_dim2.x);
    float theta_max = (u_dim2.y > 0ul) ? (float(u_dim2.y) * 1.0e-4f) : 1.0f;
    float k_graze_sq = (u_dim2.z > 0ul) ? (float(u_dim2.z) * 1.0e-4f) : 0.2916f;
    float det_martin_b = (u_dim2.w > 0ul) ? (float(u_dim2.w) * 1.0e-4f) : 0.858f;
    if (gid >= n_wet0 || nzo == 0u || nzo > 64u) return;

    uint c = uint(wet_c0_idx[gid]);
    if (c >= nc) return;
    float wet0 = wet_cf[c];
    if (wet0 < 0.5f) {
        for (uint k = 0u; k < nzo; ++k) {
            uint idx = k * nc + c;
            diag_3d[idx] = 0.0f;
            diag_3d[nzo * nc + idx] = 0.0f;
            diag_3d[2u * nzo * nc + idx] = 0.0f;
        }
        for (uint d = 0u; d < 10u; ++d) {
            diag_2d[d * nc + c] = 0.0f;
        }
        return;
    }

    float dt = f_p0.x;
    float rho_sw = f_p0.z;
    float o2_suboxic = (f_p0.w > 0.0f) ? f_p0.w : 20.0f;
    float mu_max_d = f_p1.x;
    float alpha_i_p = f_p1.y;
    float zoo_g_max_d = f_p1.z;
    float det_w_sink_m_d = f_p1.w;
    float det_remin_d = f_p2.x;
    float rain_ratio_caco3 = f_p2.y;
    float zeta_chl = f_p2.z;
    float n2fix_max = (f_p2.w > 0.0f) ? f_p2.w : 0.012f;
    float sec_day = (f_p3.x > 0.0f) ? f_p3.x : 86400.0f;
    float r_fe_to_c = (f_p3.y > 0.0f) ? f_p3.y : 0.005f;
    float fe_half_sat = (f_p3.z > 0.0f) ? f_p3.z : 0.15f;
    float fe_ligand = (f_p3.w > 0.0f) ? f_p3.w : 0.60f;
    float fe_scav_ex_d = (f_p4.x > 0.0f) ? f_p4.x : 0.012f;
    float fe_scav_bg_d = max(f_p4.y, 0.0f);
    float fe_sed_bg = f_p4.z;
    float fe_sed_surf = f_p4.w;
    float p_bar_per_m = (f_p5.x > 0.0f) ? f_p5.x : (rho_sw * 9.80665f * 1.0e-5f);
    float v0_hat_d = (f_p5.y > 0.0f) ? f_p5.y : 2.70f;
    float a0_hat = (f_p5.z > 0.0f) ? f_p5.z : 6.2f;
    float f_det_export_max = (f_p5.w > 0.0f) ? f_p5.w : 0.34f;
    float dt_day = dt / sec_day;
    float inv_dt = 1.0f / max(dt, 1.0f);

    float h0_new = sfc_in[c];
    float sw_par = sfc_in[nc + c];
    float u10 = sfc_in[2u * nc + c];
    float f_ice = clamp(sfc_in[3u * nc + c], 0.0f, 1.0f);
    float co2_ppmv = (sfc_in[4u * ulong(nc) + ulong(c)] >= 0.0f) ? sfc_in[4u * ulong(nc) + ulong(c)] : f_p0.y;
    float fe_sfc = 0.60f;
    float i_sfc = max(sw_par, 0.0f) * (1.0f - f_ice);

    float tau_top = 0.0f;
    float f_in_n = 0.0f;
    float f_in_c = 0.0f;
    float intpp_acc = 0.0f;
    float epc_100 = 0.0f;

    float dic0_val = 0.0f;
    float dic0_cmp = 0.0f;
    float alk0_val = 0.0f;
    float alk0_cmp = 0.0f;
    float no30_val = 0.0f;
    float no30_cmp = 0.0f;

    float z_bot_acc = 0.0f;
    float t_bot_k = 275.0f;
    float s_bot_psu = 34.7f;
    float dic_bot_v = 2311.0f;
    float alk_bot_v = 2424.0f;
    float z_bot_m = 100.0f;

    // Optional O2/OMZ column accumulators
    float fgo2_val = 0.0f;
    float do2_sfc_val = 0.0f;
    float denit_acc = 0.0f;
    float omz_h_acc = 0.0f;
    float h_tot_acc = 0.0f;
    float n2fix_val = 0.0f;
    if (has_o2) {
        float tc0 = clamp(temp_k[c] - 273.15f, -2.0f, 40.0f);
        float ts0 = log((298.15f - tc0) / (273.15f + tc0));
        float s0_o2 = clamp(sal_psu[c], 0.0f, 45.0f);
        float ts2 = ts0 * ts0;
        float ts3 = ts2 * ts0;
        float ts4 = ts2 * ts2;
        float ts5 = ts4 * ts0;
        float ln_c = 5.80871f + 3.20291f * ts0 + 4.17887f * ts2 + 5.10006f * ts3
            - 9.86643e-2f * ts4 + 3.80369f * ts5
            + s0_o2 * (-7.01577e-3f - 7.70028e-3f * ts0 - 1.13864e-2f * ts2 - 9.51519e-3f * ts3)
            - 2.75915e-7f * (s0_o2 * s0_o2);
        float o2_sat = clamp(exp(clamp(ln_c, 4.0f, 6.5f)) * (rho_sw * 1.0e-3f), 120.0f, 450.0f);
        float sc_o2 = clamp(1920.4f + tc0 * (-135.6f + tc0 * (5.2122f + tc0 * (-0.10939f + tc0 * 0.00093777f))), 150.0f, 2500.0f);
        float u10_c = clamp(u10, 0.0f, 40.0f);
        float kw_o2 = (0.251f * (0.01f / 3600.0f)) * (u10_c * u10_c) * sqrt(660.0f / sc_o2) * clamp(1.0f - 0.97f * f_ice, 0.03f, 1.0f);
        float h0_s = max(h0_new, 10.0f);
        float f_ex = _aoba_neg_expm1_neg(clamp((kw_o2 / h0_s) * dt, 0.0f, 20.0f));
        do2_sfc_val = (o2_sat - o2_io[c]) * f_ex;
        fgo2_val = (do2_sfc_val * h0_s * 1.0e-3f) * inv_dt;
    }

    // Constants (Sasai et al., 2022; Aumont et al., 2015; Orr et al., 2017; Monteiro et al., 2011)
    const float i_thresh = (zeta_chl * 0.05f) / max(alpha_i_p, 1.0e-6f);
    const float ea_over_r = 3.2e4f / 8.314462618f;
    const float inv_tref = 1.0f / 293.15f;
    const float r_cn_zoo = 106.0f / 16.0f;
    const float r_o2_c = 138.0f / 106.0f;

    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        float wk = wet_cf[idx];
        if (wk < 0.5f) {
            for (uint kk = k; kk < nzo; ++kk) {
                uint kidx = kk * nc + c;
                diag_3d[kidx] = 0.0f;
                diag_3d[nzo * nc + kidx] = 0.0f;
                diag_3d[2u * nzo * nc + kidx] = 0.0f;
            }
            break;
        }
        bool is_bot = (k + 1u >= nzo) || (wet_cf[(k + 1u) * nc + c] < 0.5f);

        float hc_k = h_c[idx];
        float hk = (k == 0u) ? max(h0_new, 1.0f) : max(hc_k, 1.0f);
        z_bot_acc += hk;

        float no3_v = no3_io[idx];
        float phy_v = phy_io[idx];
        float phyc_v = phy_c_io[idx];
        float zoo_v = zoo_io[idx];
        float dn_v  = det_n_io[idx];
        float dc_v  = det_c_io[idx];
        float dic_v = dic_io[idx];
        float alk_v = alk_io[idx];
        float no3_c = no3_comp_io[idx];
        float dic_c = dic_comp_io[idx];
        float alk_c = alk_comp_io[idx];
        float fe_v = has_fe ? fe_io[idx] : 0.60f;
        float fe_c = has_fe ? fe_comp_io[idx] : 0.0f;

        // 1. PAR attenuation with chlorophyll self-shading (skip photic exp/Lambert when aphotic)
        float t_raw = temp_k[idx];
        float t_safe = clamp(t_raw, 270.0f, 315.0f);
        float f_temp = exp(-ea_over_r * (1.0f / t_safe - inv_tref));
        float n_pos = max(no3_v, 0.0f);

        float theta_hat = 0.0f;
        float mu_fl = 0.0f;
        float f_v = 0.0f;
        bool lit_k = false;
        float q_quota = 0.12f;
        float chl_prev = max(diag_3d[idx], 0.0f);
        if (i_sfc > 1.0e-6f && tau_top < 30.0f) {
            float chl_est = clamp((chl_prev > 0.0f) ? chl_prev : (phy_v * 1.59f), 0.0f, 30.0f);
            float kd = 0.04f + 0.03f * chl_est;
            float tau_par = kd * hk;
            float i_top = i_sfc * exp(-min(tau_top, 40.0f));
            tau_top += tau_par;
            float att = (tau_par > 1.0e-4f)
                ? (_aoba_neg_expm1_neg(tau_par) / max(tau_par, 1.0e-4f))
                : (1.0f - 0.5f * tau_par + (1.0f / 6.0f) * tau_par * tau_par);
            float par_k = i_top * att;

            float v0 = mu_max_d * f_temp;
            float v0_chl = mu_max_d * sqrt(max(f_temp, 0.04f));
            if (par_k > i_thresh) {
                lit_k = true;
                float i_safe = max(par_k, i_thresh + 1.0e-6f);
                float x_light = (alpha_i_p * i_safe) / (zeta_chl * v0_chl);
                float r_maint = (0.05f * f_temp) / v0;
                float y_arg = log(1.0f + r_maint) + 1.0f + x_light;
                float w_val = _aoba_lambert_w0_exp(y_arg);
                float th_raw = (1.0f / zeta_chl) + (v0_chl / (alpha_i_p * i_safe)) * (1.0f - w_val);
                theta_hat = clamp(th_raw, 0.0f, theta_max);
            }
            float arg_s = clamp((alpha_i_p * theta_hat * par_k) / v0, 0.0f, 40.0f);
            float v_light = v0 * _aoba_neg_expm1_neg(arg_s);

            float v0_n = v0_hat_d * f_temp;
            float ratio_va = v0_hat_d / max(a0_hat, 1.0e-6f);
            float v_hat_n = (v0_n * n_pos) / (n_pos + ratio_va + 2.0f * sqrt(ratio_va * n_pos + 1.0e-12f) + 1.0e-12f);
            float v_n_safe = max(v_hat_n, 1.0e-9f);
            float b_cost = (v_light / v_n_safe) + 0.60f;
            float gamma_q = max(0.0195f * b_cost, 1.0e-5f);
            q_quota = clamp(0.0195f * (1.0f + sqrt(1.0f + 1.0f / gamma_q)), 0.0195f * 1.05f, 0.25f);
            if (v_light > 1.0e-9f && n_pos > 1.0e-9f) {
                float fv_raw = (1.0f - 0.0195f / q_quota) / (1.0f + (v_hat_n / max(v_light, 1.0e-9f)) * (0.60f + 1.0f / q_quota));
                f_v = clamp(fv_raw, 0.0f, 0.99f);
                mu_fl = (f_v * v_hat_n) / q_quota;
            }
        } else {
            // Exact dark-limit quota (v_light = 0 -> b_cost = 0.60)
            q_quota = clamp(0.0195f * (1.0f + sqrt(1.0f + 1.0f / (0.0195f * 0.60f))), 0.0195f * 1.05f, 0.25f);
        }
        float c_to_n_up = min(1.0f / q_quota, 15.5f);
        float p_pos = max(phy_v, 0.0f);
        float fe_pos = max(fe_v, 0.0f);
        if (has_fe) {
            float fe_k_eff = fe_half_sat * (0.58f + 0.42f * (p_pos / (p_pos + 0.25f)));
            float f_fe_lim = fe_pos / (fe_pos + fe_k_eff);
            mu_fl *= f_fe_lim;
        }

        // 3. Strictly conservative NPZD + prognostic flexible carbon reactions
        float pc_pos = max(phyc_v, 0.0f);
        float c_to_n = (p_pos > 1.0e-6f) ? clamp(pc_pos / max(p_pos, 1.0e-6f), 4.0f, 40.0f) : c_to_n_up;
        float z_pos = max(zoo_v, 0.0f);
        float dn_pos = max(dn_v, 0.0f);
        float dc_pos = max(dc_v, 0.0f);

        float dn_up_bio = min(mu_fl * p_pos * dt_day, 0.5f * n_pos);
        float dn_fe_cap = has_fe ? ((0.5f * fe_pos) / max(r_fe_to_c * c_to_n_up, 1.0e-6f)) : dn_up_bio;
        float dn_up = min(dn_up_bio, dn_fe_cap);
        float dc_up = dn_up * c_to_n_up;

        float p2 = p_pos * p_pos;
        float g_rate = (zoo_g_max_d * f_temp) * (p2 / (p2 + k_graze_sq)) * z_pos;
        float m_p_rate = (0.015f * f_temp) * p_pos + 0.05f * p2;
        float tot_p = (g_rate + m_p_rate) * dt_day;
        float sc_p = (tot_p > 0.8f * p_pos) ? ((0.8f * p_pos) / max(tot_p, 1.0e-12f)) : 1.0f;
        float dn_graze = (g_rate * dt_day) * sc_p;
        float dn_pmort = (m_p_rate * dt_day) * sc_p;

        float z_excr_r = (0.07f * f_temp) * z_pos;
        float z_mort_r = (0.28f * f_temp) * z_pos * z_pos;
        float tot_z = (z_excr_r + z_mort_r) * dt_day;
        float sc_z = (tot_z > 0.8f * z_pos) ? ((0.8f * z_pos) / max(tot_z, 1.0e-12f)) : 1.0f;
        float dn_zexcr = (z_excr_r * dt_day) * sc_z;
        float dn_zmort = (z_mort_r * dt_day) * sc_z;

        float f_remin = _aoba_neg_expm1_neg(min(det_remin_d * f_temp * dt_day, 20.0f));
        float dn_remin = f_remin * dn_pos;
        float dc_remin = f_remin * dc_pos;

        float f_det_exp = 0.13f + max(f_det_export_max - 0.13f, 0.0f) * (p_pos / (p_pos + 0.30f));
        float dn_mort_det = f_det_exp * dn_pmort;
        float dn_fecal_tot = 0.30f * dn_graze;
        float dn_fecal_det = f_det_exp * dn_fecal_tot;
        float dn_dom = (dn_pmort + dn_fecal_tot) - (dn_mort_det + dn_fecal_det);
        float d_no3 = -dn_up + dn_zexcr + dn_remin + dn_dom;
        float phy_new = max(phy_v + (dn_up - dn_graze - dn_pmort), 0.0f);
        float zoo_new = max(zoo_v + (0.70f * dn_graze - dn_zexcr - dn_zmort), 0.0f);
        float dn_mid = max(dn_v + (dn_mort_det + dn_fecal_det + dn_zmort - dn_remin), 0.0f);

        float dc_pmort = dn_pmort * c_to_n;
        float dc_fecal = dn_fecal_tot * c_to_n;
        float dc_pmort_det = f_det_exp * dc_pmort;
        float dc_fecal_det = f_det_exp * dc_fecal;
        float dc_dom = (dc_pmort + dc_fecal) - (dc_pmort_det + dc_fecal_det);
        float dc_zresp = 0.70f * dn_graze * (c_to_n - r_cn_zoo) + dn_zexcr * r_cn_zoo;
        float dc_zmort = dn_zmort * r_cn_zoo;
        float phyc_new = max(phyc_v + (dc_up - dc_pmort - dn_graze * c_to_n), 0.0f);
        float dc_mid = max(dc_v + (dc_pmort_det + dc_fecal_det + dc_zmort - dc_remin), 0.0f);

        float dc_caco3_p = rain_ratio_caco3 * (dc_pmort_det + dc_fecal_det + dc_zmort);
        float dc_caco3_d = rain_ratio_caco3 * dc_remin;
        float d_dic = -dc_up + dc_zresp + dc_remin + dc_dom - dc_caco3_p + dc_caco3_d;
        float d_alk = -d_no3 - 2.0f * (dc_caco3_p - dc_caco3_d);

        // 4. Implicit top-down Martin-curve depth-increasing detritus sinking + benthic remineralization
        float z_mid_k = max(z_bot_acc - 0.5f * hk, 25.0f);
        float w_s_k = clamp(((det_remin_d * f_temp) / max(det_martin_b, 0.1f)) * z_mid_k, det_w_sink_m_d, 200.0f);
        float w_dt_k = (w_s_k / sec_day) * dt;
        float denom_s = hk + w_dt_k;
        float dn_k = (hk * dn_mid + f_in_n) / denom_s;
        float dc_k = (hk * dc_mid + f_in_c) / denom_s;
        float f_out_n = w_dt_k * dn_k;
        float f_out_c = w_dt_k * dc_k;

        if (k == k_epc100) {
            epc_100 = (f_out_c * 1.0e-3f) * inv_dt;
        }
        float bc_raw = 0.0f;
        float bc_o2_step = 0.0f;
        if (is_bot) {
            float bn = f_out_n / hk;
            float bc = f_out_c / hk;
            bc_raw = max(bc, 0.0f);
            float f_aer_sed = 1.0f - (0.25f + 0.45f * exp(-min(z_bot_acc / 600.0f, 20.0f)));
            bc_o2_step = bc_raw * f_aer_sed;
            float b_caco3 = rain_ratio_caco3 * bc;
            d_no3 += bn;
            d_dic += bc + b_caco3;
            d_alk += -bn + 2.0f * b_caco3;
            f_in_n = 0.0f;
            f_in_c = 0.0f;
        } else {
            f_in_n = f_out_n;
            f_in_c = f_out_c;
        }

        // Neumaier-Kahan compensated summation for NO3, DIC, Alk, Fe with physical bounds
        {
            float d_eff = d_no3 + no3_c;
            float t = no3_v + d_eff;
            bool keep_cmp = (t >= 0.0f && t <= 100.0f);
            no3_c = keep_cmp ? ((fabs(no3_v) >= fabs(d_eff)) ? ((no3_v - t) + d_eff) : ((d_eff - t) + no3_v)) : 0.0f;
            no3_v = clamp(t, 0.0f, 100.0f);
        }
        {
            float d_eff = d_dic + dic_c;
            float t = dic_v + d_eff;
            bool keep_cmp = (t >= 200.0f && t <= 3800.0f);
            dic_c = keep_cmp ? ((fabs(dic_v) >= fabs(d_eff)) ? ((dic_v - t) + d_eff) : ((d_eff - t) + dic_v)) : 0.0f;
            dic_v = clamp(t, 200.0f, 3800.0f);
        }
        {
            float d_eff = d_alk + alk_c;
            float t = alk_v + d_eff;
            bool keep_cmp = (t >= 200.0f && t <= 4200.0f);
            alk_c = keep_cmp ? ((fabs(alk_v) >= fabs(d_eff)) ? ((alk_v - t) + d_eff) : ((d_eff - t) + alk_v)) : 0.0f;
            alk_v = clamp(t, 200.0f, 4200.0f);
        }
        if (has_fe) {
            float dfe_bio = r_fe_to_c * (-dc_up + dc_zresp + dc_remin + dc_dom + bc_raw);
            float b_lig = fe_pos - fe_ligand - 0.01f;
            float fe_free = 0.5f * (b_lig + sqrt(b_lig * b_lig + 0.04f * fe_pos));
            float k_scav_eff = fe_scav_ex_d * (0.35f + 0.65f * clamp(dc_pos / 2.0f, 0.0f, 3.0f));
            float dfe_scav = -fe_free * _aoba_neg_expm1_neg(min(k_scav_eff * dt_day, 10.0f))
                             - fe_pos * _aoba_neg_expm1_neg(clamp(fe_scav_bg_d * dt_day, 0.0f, 1.0f));
            float dfe_sed = 0.0f;
            if (is_bot) {
                float fe_sed_flx = fe_sed_bg + fe_sed_surf * exp(-min(z_bot_acc / 600.0f, 20.0f));
                dfe_sed = (fe_sed_flx * dt_day) / hk;
            }
            float dfe_tot = dfe_bio + dfe_scav + dfe_sed;
            float d_eff = dfe_tot + fe_c;
            float t = fe_v + d_eff;
            bool keep_cmp = (t >= 1.0e-4f && t <= 10.0f);
            fe_c = keep_cmp ? ((fabs(fe_v) >= fabs(d_eff)) ? ((fe_v - t) + d_eff) : ((d_eff - t) + fe_v)) : 0.0f;
            fe_v = clamp(t, 1.0e-4f, 10.0f);
            fe_io[idx] = fe_v;
            fe_comp_io[idx] = fe_c;
            if (k == 0u) {
                fe_sfc = fe_v;
            }
        }
        if (is_bot) {
            t_bot_k = t_raw;
            s_bot_psu = sal_psu[idx];
            dic_bot_v = dic_v;
            alk_bot_v = alk_v;
            z_bot_m = z_bot_acc;
        }

        float npp_k = dc_up * inv_dt;

        // 4b. Fused 3D Dissolved O2 / OMZ Denitrification (when enable_ocean_o2_omz is active)
        if (has_o2) {
            float o2_v = o2_io[idx];
            float o2_c = o2_comp_io[idx];
            float o2_cur = max(o2_v, 0.0f);
            float o2_prod = r_o2_c * max(npp_k, 0.0f) * dt;
            float rem_c_k = (max(dc_zresp, 0.0f) + max(dc_remin, 0.0f) + max(dc_dom, 0.0f) + bc_o2_step) * inv_dt;
            float o2_dem_r = r_o2_c * rem_c_k;
            float f_ox = o2_cur / (o2_cur + 5.0f);
            float k_o2_loss = (o2_dem_r * f_ox) / max(o2_cur, 1.0e-4f);
            float do2_cons = o2_cur * _aoba_neg_expm1_neg(clamp(k_o2_loss * dt, 0.0f, 20.0f));
            float do2_tot = o2_prod - do2_cons + ((k == 0u) ? do2_sfc_val : 0.0f);
            {
                float d_eff = do2_tot + o2_c;
                float t = o2_v + d_eff;
                bool keep_cmp = (t >= 0.0f && t <= 500.0f);
                o2_c = keep_cmp ? ((fabs(o2_v) >= fabs(d_eff)) ? ((o2_v - t) + d_eff) : ((d_eff - t) + o2_v)) : 0.0f;
                o2_v = clamp(t, 0.0f, 500.0f);
            }
            o2_io[idx] = o2_v;
            o2_comp_io[idx] = o2_c;

            // OMZ & shallow/eutrophic benthic denitrification (Middelburg et al., 1996): consumes NO3-, returns +1 eq Alk
            float f_shelf_z = exp(-min(z_bot_acc / 350.0f, 20.0f));
            float omz_gate = clamp((o2_suboxic - o2_v) / max(o2_suboxic, 1.0f), 0.0f, 1.0f);
            float no3_p2 = max(no3_v, 0.0f);
            float denit_omz_r = 0.8f * o2_dem_r * (1.0f - f_ox) * omz_gate;
            float denit_sed_r = is_bot
                ? (0.32f * 0.8f * o2_dem_r * (0.25f + 0.75f * f_shelf_z) * (no3_p2 / (no3_p2 + 12.0f)))
                : 0.0f;
            float k_eutro = is_bot ? (3.5e-7f * f_shelf_z * clamp((no3_p2 - 32.0f) / 32.0f, 0.0f, 4.0f)) : 0.0f;
            float k_den = ((denit_omz_r + denit_sed_r) / max(no3_p2, 1.0e-4f)) + k_eutro;
            float dno3_den = no3_p2 * _aoba_neg_expm1_neg(clamp(k_den * dt, 0.0f, 10.0f));
            float dno3_act = 0.0f;
            if (dno3_den > 0.0f) {
                float no3_pre = no3_v;
                {
                    float d_eff = -dno3_den + no3_c;
                    float t = no3_v + d_eff;
                    if (t < 0.0f) {
                        no3_v = 0.0f;
                        no3_c = 0.0f;
                    } else {
                        no3_c = (fabs(no3_v) >= fabs(d_eff)) ? ((no3_v - t) + d_eff) : ((d_eff - t) + no3_v);
                        no3_v = t;
                    }
                }
                dno3_act = max(no3_pre - no3_v, 0.0f);
                if (dno3_act > 0.0f) {
                    float d_eff = dno3_act + alk_c;
                    float t = alk_v + d_eff;
                    alk_c = (fabs(alk_v) >= fabs(d_eff)) ? ((alk_v - t) + d_eff) : ((d_eff - t) + alk_v);
                    alk_v = t;
                }
            }
            float h_o2 = (k == 0u) ? max(h0_new, 10.0f) : hc_k;
            denit_acc += dno3_act * h_o2;
            h_tot_acc += h_o2;
            if (o2_v < o2_suboxic) omz_h_acc += h_o2;
        }

        phy_io[idx] = phy_new;
        phy_c_io[idx] = phyc_new;
        zoo_io[idx] = zoo_new;
        det_n_io[idx] = dn_k;
        det_c_io[idx] = dc_k;

        if (k == 0u) {
            no30_val = no3_v;
            no30_cmp = no3_c;
            dic0_val = dic_v;
            dic0_cmp = dic_c;
            alk0_val = alk_v;
            alk0_cmp = alk_c;
        } else {
            no3_io[idx] = no3_v;
            no3_comp_io[idx] = no3_c;
            dic_io[idx] = dic_v;
            dic_comp_io[idx] = dic_c;
            alk_io[idx] = alk_v;
            alk_comp_io[idx] = alk_c;
        }

        float chln_prev = (p_pos > 1.0e-5f && chl_prev > 0.0f) ? clamp(chl_prev / max(p_pos, 1.0e-5f), 0.03f, 3.0f) : 1.05f;
        float chln_new = chln_prev;
        if (lit_k) {
            float f_c_chl = clamp(1.0f - 0.0195f / q_quota - f_v, 0.08f, 0.95f);
            float chln_tgt = clamp((f_c_chl * theta_hat) / q_quota, 0.03f, 3.0f);
            float a_chl = _aoba_neg_expm1_neg(min(max(mu_fl, 0.35f) * dt_day, 10.0f));
            chln_new = (1.0f - a_chl) * chln_prev + a_chl * chln_tgt;
        } else {
            chln_new = chln_prev * exp(-0.05f * f_temp * dt_day);
        }
        diag_3d[idx] = phy_new * chln_new;
        diag_3d[nzo * nc + idx] = npp_k;
        diag_3d[2u * nzo * nc + idx] = (phy_new > 1.0e-6f) ? clamp(phyc_new / max(phy_new, 1.0e-6f), 4.0f, 40.0f) : c_to_n_up;
        intpp_acc += npp_k * hk;
    }

    // 4c. Surface Marine Diazotrophic N2 Fixation (balances OMZ denitrification over 1000-yr spin-up)
    if (has_o2) {
        float tc0_f = clamp(temp_k[c] - 273.15f, -2.0f, 40.0f);
        float ft_fix = clamp((tc0_f - 18.0f) / 10.0f, 0.0f, 1.0f);
        ft_fix = ft_fix * ft_fix;
        float fn_inh = 1.5f / (1.5f + max(no30_val, 0.0f));
        float f_fe = has_fe ? (fe_sfc / (fe_sfc + 0.08f)) : 0.78f;
        float dno3_fix = (n2fix_max * dt_day) * ft_fix * fn_inh * f_fe * (1.0f - f_ice);
        if (dno3_fix > 0.0f) {
            {
                float d_eff = dno3_fix + no30_cmp;
                float t = no30_val + d_eff;
                no30_cmp = (fabs(no30_val) >= fabs(d_eff)) ? ((no30_val - t) + d_eff) : ((d_eff - t) + no30_val);
                no30_val = t;
            }
            {
                float d_eff = -dno3_fix + alk0_cmp;
                float t = alk0_val + d_eff;
                alk0_cmp = (fabs(alk0_val) >= fabs(d_eff)) ? ((alk0_val - t) + d_eff) : ((d_eff - t) + alk0_val);
                alk0_val = t;
            }
        }
        n2fix_val = (dno3_fix * max(h0_new, 10.0f) * 1.0e-3f) * inv_dt;
    }
    no3_io[c] = no30_val;
    no3_comp_io[c] = no30_cmp;
    alk_io[c] = alk0_val;
    alk_comp_io[c] = alk0_cmp;

    // 5. Surface OMIP / mocsy 2.0 Carbonate Equilibrium & Wanninkhof (2014) Air-Sea CO2 Flux
    float t_k = clamp(temp_k[c], 271.15f, 315.0f);
    float s = clamp(sal_psu[c], 5.0f, 45.0f);
    float inv_t = 1.0f / t_k;
    float ln_t = log(t_k);
    float sqrt_s = sqrt(s);
    float inv_rho_1000 = 1.0f / (1000.0f * rho_sw);
    float ct = clamp(dic0_val * inv_rho_1000, 1.0e-5f, 5.0e-3f);
    float at = clamp(alk0_val * inv_rho_1000, 1.0e-5f, 5.0e-3f);
    float bt = 4.157e-4f * (s / 35.0f);

    float pk1 = 3633.86f * inv_t - 61.2172f + 9.67770f * ln_t - 0.011555f * s + 1.152e-4f * s * s;
    float pk2 = 471.78f * inv_t + 25.9290f - 3.16967f * ln_t - 0.01781f * s + 1.122e-4f * s * s;
    float ln_kb = (-8966.90f - 2890.53f * sqrt_s - 77.942f * s + 1.728f * s * sqrt_s - 0.0996f * s * s) * inv_t
        + (148.0248f + 137.1942f * sqrt_s + 1.62142f * s)
        + (-24.4344f - 25.085f * sqrt_s - 0.2474f * s) * ln_t
        + 0.053105f * sqrt_s * t_k;
    float ln_kw = 148.9652f - 13847.26f * inv_t - 23.6521f * ln_t
        + (-5.977f + 118.67f * inv_t + 1.0495f * ln_t) * sqrt_s
        - 0.01615f * s;

    const float ln10 = 2.302585093f;
    float k1s = exp((8.0f - pk1) * ln10);
    float k2s = exp((8.0f - pk2) * ln10);
    float kbs = exp(ln_kb + 8.0f * ln10);
    float kws = exp(ln_kw + 16.0f * ln10);
    float k12s = k1s * k2s;

    float x = 0.794328f;
    for (int it = 0; it < 12; ++it) {
        float denom_c = x * x + k1s * x + k12s;
        float inv_dc = 1.0f / max(denom_c, 1.0e-12f);
        float carb_alk = ct * (k1s * x + 2.0f * k12s) * inv_dc;
        float bor_alk = bt * kbs / (x + kbs);
        float wat_alk = (kws / x - x) * 1.0e-8f;
        float f_val = carb_alk + bor_alk + wat_alk - at;

        float dcarb = ct * (k1s * denom_c - (k1s * x + 2.0f * k12s) * (2.0f * x + k1s)) * (inv_dc * inv_dc);
        float xkb = x + kbs;
        float dbor = -bt * kbs / (xkb * xkb);
        float dwat = (-kws / (x * x) - 1.0f) * 1.0e-8f;
        float df_dx = min(dcarb + dbor + dwat, -1.0e-12f);

        float st = clamp(f_val / df_dx, -0.75f * x, 0.75f * x);
        x = clamp(x - st, 1.0e-3f, 1.0e4f);
    }

    float denom_f = max(x * x + k1s * x + k12s, 1.0e-12f);
    float co2_star_kg = ct * (x * x) / denom_f;
    float co2_star_m3 = co2_star_kg * rho_sw;

    float t100 = t_k * 0.01f;
    float ln_k0 = -60.2409f + 93.4517f / t100 + 23.3585f * log(t100)
        + s * (0.023517f - 0.023656f * t100 + 0.0047036f * t100 * t100);
    float k0 = max(exp(ln_k0), 1.0e-6f);
    float pco2 = clamp((co2_star_kg / k0) * 1.0e6f, 20.0f, 50000.0f);
    float ph_tot = 8.0f - log(x) * 0.4342944819032518f;

    float ln_phi0 = -160.7333f + 215.4152f / t100 + 89.8920f * log(t100) - 1.47759f * t100 * t100
        + s * (0.029941f - 0.027455f * t100 + 0.0053407f * t100 * t100);
    float co2_sat_m3 = 1000.0f * exp(ln_phi0) * (co2_ppmv * 1.0e-6f);

    float tc_c = clamp(t_k - 273.15f, -2.0f, 40.0f);
    float sc_co2 = 2116.8f + tc_c * (-136.25f + tc_c * (4.7353f + tc_c * (-0.092307f + tc_c * 0.0007555f)));
    float u10_safe = clamp(u10, 0.0f, 50.0f);
    float kw_ms = clamp(1.0f - 0.97f * f_ice, 0.03f, 1.0f) * 6.97e-7f * (u10_safe * u10_safe) * sqrt(660.0f / max(sc_co2, 50.0f));
    float fgco2_raw = kw_ms * (co2_sat_m3 - co2_star_m3);
    float fgco2 = (fgco2_raw >= -5.0e-4f && fgco2_raw <= 5.0e-4f) ? fgco2_raw : ((fgco2_raw == fgco2_raw) ? clamp(fgco2_raw, -5.0e-4f, 5.0e-4f) : 0.0f);

    float ddic_gas = (fgco2 * 1000.0f * dt) / max(h0_new, 1.0f);
    {
        float d_eff = ddic_gas + dic0_cmp;
        float t = dic0_val + d_eff;
        bool keep_cmp = (t >= 200.0f && t <= 3800.0f);
        dic0_cmp = keep_cmp ? ((fabs(dic0_val) >= fabs(d_eff)) ? ((dic0_val - t) + d_eff) : ((d_eff - t) + dic0_val)) : 0.0f;
        dic0_val = clamp(t, 200.0f, 3800.0f);
    }
    dic_io[c] = dic0_val;
    dic_comp_io[c] = dic0_cmp;

    diag_2d[c] = fgco2;
    diag_2d[nc + c] = pco2;
    diag_2d[2u * nc + c] = ph_tot;
    diag_2d[3u * nc + c] = intpp_acc * 1.0e-3f;
    diag_2d[4u * nc + c] = epc_100;
    diag_2d[5u * nc + c] = fgo2_val;
    diag_2d[6u * nc + c] = has_o2 ? ((denit_acc * 1.0e-3f) * inv_dt) : 0.0f;
    diag_2d[7u * nc + c] = has_o2 ? (omz_h_acc / max(h_tot_acc, 1.0f)) : 0.0f;
    diag_2d[8u * nc + c] = n2fix_val;

    // 6. Benthic Calcite Saturation State Omega_calc (Mucci 1983 + Millero 1995)
    {
        float tb_k = clamp(t_bot_k, 271.15f, 315.0f);
        float tb_c = tb_k - 273.15f;
        float sb = clamp(s_bot_psu, 5.0f, 45.0f);
        float inv_tb = 1.0f / tb_k;
        float ln_tb = log(tb_k);
        float sqrt_sb = sqrt(sb);
        float ct_b = clamp(dic_bot_v * inv_rho_1000, 1.0e-5f, 5.0e-3f);
        float at_b = clamp(alk_bot_v * inv_rho_1000, 1.0e-5f, 5.0e-3f);
        float bt_b = 4.157e-4f * (sb / 35.0f);
        float pk1_b = 3633.86f * inv_tb - 61.2172f + 9.67770f * ln_tb - 0.011555f * sb + 1.152e-4f * sb * sb;
        float pk2_b = 471.78f * inv_tb + 25.9290f - 3.16967f * ln_tb - 0.01781f * sb + 1.122e-4f * sb * sb;
        float ln_kb_b = (-8966.90f - 2890.53f * sqrt_sb - 77.942f * sb + 1.728f * sb * sqrt_sb - 0.0996f * sb * sb) * inv_tb
            + (148.0248f + 137.1942f * sqrt_sb + 1.62142f * sb)
            + (-24.4344f - 25.085f * sqrt_sb - 0.2474f * sb) * ln_tb
            + 0.053105f * sqrt_sb * tb_k;
        float ln_kw_b = 148.9652f - 13847.26f * inv_tb - 23.6521f * ln_tb
            + (-5.977f + 118.67f * inv_tb + 1.0495f * ln_tb) * sqrt_sb - 0.01615f * sb;
        float p_bar = clamp(z_bot_m, 0.0f, 12000.0f) * p_bar_per_m;
        float inv_rt_b = p_bar / (83.144626f * tb_k);
        float k1b = exp((8.0f - pk1_b) * ln10 + (-(-25.50f + 0.1271f * tb_c) + 0.5f * (-3.08e-3f + 0.0877e-3f * tb_c) * p_bar) * inv_rt_b);
        float k2b = exp((8.0f - pk2_b) * ln10 + (-(-15.82f - 0.0219f * tb_c) + 0.5f * (1.13e-3f - 0.1475e-3f * tb_c) * p_bar) * inv_rt_b);
        float kbb = exp(ln_kb_b + 8.0f * ln10 + (-(-29.48f + 0.1622f * tb_c - 2.608e-3f * tb_c * tb_c) + 0.5f * (-2.84e-3f) * p_bar) * inv_rt_b);
        float kwb = exp(ln_kw_b + 16.0f * ln10);
        float k12b = k1b * k2b;
        float xb = 1.2589f;
        for (int it = 0; it < 8; ++it) {
            float dc = xb * xb + k1b * xb + k12b;
            float idc = 1.0f / max(dc, 1.0e-12f);
            float fv = ct_b * (k1b * xb + 2.0f * k12b) * idc + bt_b * kbb / (xb + kbb) + (kwb / xb - xb) * 1.0e-8f - at_b;
            float dcb = ct_b * (k1b * dc - (k1b * xb + 2.0f * k12b) * (2.0f * xb + k1b)) * (idc * idc);
            float xk = xb + kbb;
            float df = min(dcb - bt_b * kbb / (xk * xk) + (-kwb / (xb * xb) - 1.0f) * 1.0e-8f, -1.0e-12f);
            xb = clamp(xb - clamp(fv / df, -0.75f * xb, 0.75f * xb), 1.0e-3f, 1.0e4f);
        }
        float co3_kg = ct_b * k12b / max(xb * xb + k1b * xb + k12b, 1.0e-12f);
        float ca_kg = 0.01028f * (sb / 35.0f);
        float log10_ksp0 = -171.9065f - 0.077993f * tb_k + 2839.319f * inv_tb + 71.595f * (ln_tb * 0.4342944819032518f)
            + (-0.77712f + 0.0028426f * tb_k + 178.34f * inv_tb) * sqrt_sb - 0.07711f * sb + 0.0041249f * sb * sqrt_sb;
        float ksp = max(exp(log10_ksp0 * ln10 + (-(-48.76f + 0.5304f * tb_c) + 0.5f * (-11.76e-3f + 0.3692e-3f * tb_c) * p_bar) * inv_rt_b), 1.0e-12f);
        diag_2d[9u * nc + c] = clamp((ca_kg * co3_kg) / ksp, 0.05f, 15.0f);
    }
}

// =========================================================================
// 24. Host SCVT RK3-HEVI Stage Prep (Cell + Edge Fused Kernels)
// =========================================================================

kernel void scvt_rk3_prep_cell(
    device const int* eoc           [[buffer(0)]],   // [nc * 6]
    device const float* esgn        [[buffer(1)]],   // [nc * 6] (non-zero => valid edge)
    device const float* area_e      [[buffer(2)]],   // [ne]
    device const float* area_c      [[buffer(3)]],   // [nc]
    device const float* m_s         [[buffer(4)]],   // [nz, nc]
    device const float* Thm_s       [[buffer(5)]],   // [nz, nc]
    device const float* Thm0        [[buffer(6)]],   // [nz, nc]
    device const float* u_s         [[buffer(7)]],   // [nz, ne]
    device const float* dz_c        [[buffer(8)]],   // [nz, nc]
    device const float* dz_w_int    [[buffer(9)]],   // [nz-1, nc]
    device const float* q_load      [[buffer(10)]],  // [nz, nc]
    device const float* zw_slope_e  [[buffer(11)]],  // [nz-1, ne]
    device const float* sponge_w    [[buffer(12)]],  // [nz-1]
    device const float* k_slope_top [[buffer(13)]],  // [nc]
    device float* pres_s            [[buffer(14)]],  // [nz, nc]
    device float4* cell_c4          [[buffer(15)]],  // [nz, nc]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device float* thm_s             [[buffer(16)]],  // [nz, nc]
    device float* rtot_s            [[buffer(17)]],  // [nz, nc]
    device float* ke_cell           [[buffer(18)]],  // [nz, nc]
    device float* u_dot_gradz_s     [[buffer(19)]],  // [nz-1, nc]
    device float4* hevi_a4          [[buffer(20)]],  // [nz-1, nc]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device float4* hevi_b4          [[buffer(21)]],  // [nz-1, nc]: (inv_piv, cp, thw, inv_rdw)
    device float* p_cell_out        [[buffer(22)]],  // [nz, nc]
    constant ulong4& u_dim          [[buffer(23)]],  // [nz, nc, ne, same_thm0]
    constant float4& f_p0           [[buffer(24)]],  // [p_ref, r_d, gamma_d, gravity]
    constant float4& f_p1           [[buffer(25)]],  // [dt_ac, beta_hevi, 0, 0]
    uint c                          [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    bool same_thm0 = (uint(u_dim.w) != 0u);
    if (c >= nc || nz < 2u) return;

    float p_ref = f_p0.x;
    float r_d = f_p0.y;
    float gamma = f_p0.z;
    float gravity = f_p0.w;
    float inv_pref_rd = r_d / p_ref;
    float dt_ac = f_p1.x;
    float beta = f_p1.y;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);
    float inv_ac = 1.0f / area_c[c];
    uint k_stop = uint(k_slope_top[c] + 0.5f);

    uint c6 = c * 6u;
    int e_idx[6];
    float ae_w[6];
    for (uint s = 0u; s < 6u; ++s) {
        int ei = eoc[c6 + s];
        e_idx[s] = ei;
        ae_w[s] = (esgn[c6 + s] != 0.0f) ? (area_e[uint(ei)] * inv_ac) : 0.0f;
    }

    float rho_prev = 0.0f;
    float thm_prev = 0.0f;
    float rtot_prev = 0.0f;
    float dp_prev = 0.0f;
    float q_over_dz_prev = 0.0f;
    float u_edge_prev[6];

    float thm_w_prev = 0.0f;
    float fac_p_prev = 0.0f;
    float fac_g_prev = 0.0f;
    float c_up_prev = 0.0f;
    float q_odz_up_prev = 0.0f;
    float inv_piv_prev = 1.0f;
    float inv_rdw_prev = 1.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float m_v = m_s[idx];
        float T_v = Thm_s[idx];
        float dz_v = dz_c[idx];
        float q_v = q_load[idx];

        float rho_v = m_v / dz_v;
        float thm_v = T_v / max(m_v, 1.0e-6f);
        float arg = max((T_v / dz_v) * inv_pref_rd, 1.0e-7f);
        float p_v = p_ref * exp2(gamma * log2(arg));
        float dp_v = gamma * p_v / max(T_v, 1.0e-6f);
        float rtot_v = rho_v * q_v;
        float q_odz = q_v / dz_v;

        pres_s[idx] = p_v;
        cell_c4[idx] = float4(p_v, dp_v, T_v, q_odz);
        thm_s[idx] = thm_v;
        rtot_s[idx] = rtot_v;
        p_cell_out[idx] = same_thm0 ? p_v : fma(dp_v, Thm0[idx] - T_v, p_v);

        uint ke_base = k * ne;
        float ke_sum = 0.0f;
        float uz_sum = 0.0f;
        bool do_slope = (k > 0u && (k - 1u) < k_stop);
        uint m_base_e = do_slope ? ((k - 1u) * ne) : 0u;
        for (uint s = 0u; s < 6u; ++s) {
            float w = ae_w[s];
            float u_cur = (w != 0.0f) ? u_s[ke_base + uint(e_idx[s])] : 0.0f;
            ke_sum = fma(w, u_cur * u_cur, ke_sum);
            if (do_slope && w != 0.0f) {
                float u_int = 0.5f * (u_edge_prev[s] + u_cur);
                uz_sum = fma(w, u_int * zw_slope_e[m_base_e + uint(e_idx[s])], uz_sum);
            }
            u_edge_prev[s] = u_cur;
        }
        ke_cell[idx] = 0.5f * ke_sum;

        if (k > 0u) {
            uint m = k - 1u;
            uint midx = m * nc + c;
            u_dot_gradz_s[midx] = uz_sum;

            float rdw = 0.5f * (rho_prev + rho_v);
            float rtw = max(0.5f * (rtot_prev + rtot_v), 1.0e-8f);
            float thw = 0.5f * (thm_prev + thm_v);
            float inv_dz_w = 1.0f / dz_w_int[midx];
            float rdw_ov_rtw = rdw / rtw;
            float inv_rdw = 1.0f / max(rdw, 1.0e-8f);

            float fac_p = bdt2 * (rdw_ov_rtw * inv_dz_w);
            float fac_g = bdt2 * (0.5f * gravity * rdw_ov_rtw);
            float c_dn = dp_prev;
            float c_up = dp_v;

            float diag_m = max(
                1.0f + dt_ac * sponge_w[m] + fac_p * thw * (c_up + c_dn) + fac_g * (q_odz - q_over_dz_prev),
                0.5f
            );
            float dl_m = 0.0f;
            float inv_m = 0.0f;
            if (m == 0u) {
                inv_m = 1.0f / diag_m;
            } else {
                dl_m = -fac_p * c_dn * thm_w_prev + fac_g * q_over_dz_prev;
                float du_prev = -fac_p_prev * c_up_prev * thw - fac_g_prev * q_odz_up_prev;
                float cp_prev = du_prev * inv_piv_prev;
                hevi_b4[(m - 1u) * nc + c] = float4(inv_piv_prev, cp_prev, thm_w_prev, inv_rdw_prev);
                inv_m = 1.0f / max(diag_m - dl_m * cp_prev, 0.1f);
            }
            hevi_a4[midx] = float4(
                rdw,
                dt_ac * rdw_ov_rtw * inv_dz_w,
                dt_ac * 0.5f * gravity * rdw_ov_rtw,
                dl_m
            );
            inv_piv_prev = inv_m;
            inv_rdw_prev = inv_rdw;
            thm_w_prev = thw;
            fac_p_prev = fac_p;
            fac_g_prev = fac_g;
            c_up_prev = c_up;
            q_odz_up_prev = q_odz;
        }
        rho_prev = rho_v;
        thm_prev = thm_v;
        rtot_prev = rtot_v;
        dp_prev = dp_v;
        q_over_dz_prev = q_odz;
    }
    hevi_b4[(nz - 2u) * nc + c] = float4(inv_piv_prev, 0.0f, thm_w_prev, inv_rdw_prev);
}

kernel void scvt_rk3_prep_cell_tz8(
    device const int* eoc           [[buffer(0)]],   // [nc * 6]
    device const float* esgn        [[buffer(1)]],   // [nc * 6]
    device const float* area_e      [[buffer(2)]],   // [ne]
    device const float* area_c      [[buffer(3)]],   // [nc]
    device const float* m_s         [[buffer(4)]],   // [nz, nc]
    device const float* Thm_s       [[buffer(5)]],   // [nz, nc]
    device const float* Thm0        [[buffer(6)]],   // [nz, nc]
    device const float* u_s         [[buffer(7)]],   // [nz, ne]
    device const float* dz_c        [[buffer(8)]],   // [nz, nc]
    device const float* dz_w_int    [[buffer(9)]],   // [nz-1, nc]
    device const float* q_load      [[buffer(10)]],  // [nz, nc]
    device const float* zw_slope_e  [[buffer(11)]],  // [nz-1, ne]
    device const float* sponge_w    [[buffer(12)]],  // [nz-1]
    device const float* k_slope_top [[buffer(13)]],  // [nc]
    device float* pres_s            [[buffer(14)]],  // [nz, nc]
    device float4* cell_c4          [[buffer(15)]],  // [nz, nc]: (pres_s, dp_dThm_s, Thm_s, q_odz)
    device float* thm_s             [[buffer(16)]],  // [nz, nc]
    device float* rtot_s            [[buffer(17)]],  // [nz, nc]
    device float* ke_cell           [[buffer(18)]],  // [nz, nc]
    device float* u_dot_gradz_s     [[buffer(19)]],  // [nz-1, nc]
    device float4* hevi_a4          [[buffer(20)]],  // [nz-1, nc]: (rdw, dt*rr*idw, dt*0.5*g*rr, dl)
    device float4* hevi_b4          [[buffer(21)]],  // [nz-1, nc]: (inv_piv, cp, thw, inv_rdw)
    device float* p_cell_out        [[buffer(22)]],  // [nz, nc]
    constant ulong4& u_dim          [[buffer(23)]],  // [nz, nc, ne, same_thm0]
    constant float4& f_p0           [[buffer(24)]],  // [p_ref, r_d, gamma_d, gravity]
    constant float4& f_p1           [[buffer(25)]],  // [dt_ac, beta_hevi, 0, 0]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    bool same_thm0 = (uint(u_dim.w) != 0u);
    if (nz < 2u || nz > 64u) return;

    uint tx = ltid & 31u;
    uint lz = ltid >> 5u;
    uint c = tg_id * 32u + tx;
    bool active = (c < nc);
    uint S = (nz + 7u) >> 3u;
    uint k0 = lz * S;
    uint k1 = min(nz, k0 + S);
    uint n_int = nz - 1u;

    float p_ref = f_p0.x;
    float r_d = f_p0.y;
    float gamma = f_p0.z;
    float gravity = f_p0.w;
    float inv_pref_rd = r_d / p_ref;
    float dt_ac = f_p1.x;
    float beta = f_p1.y;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);
    float inv_ac = active ? (1.0f / area_c[c]) : 0.0f;
    uint k_stop = active ? uint(k_slope_top[c] + 0.5f) : 0u;

    uint c6 = c * 6u;
    int e_idx[6];
    float ae_w[6];
    AOBA_UNROLL
    for (uint s = 0u; s < 6u; ++s) {
        if (active) {
            int ei = eoc[c6 + s];
            e_idx[s] = ei;
            ae_w[s] = (esgn[c6 + s] != 0.0f) ? (area_e[uint(ei)] * inv_ac) : 0.0f;
        } else {
            e_idx[s] = 0;
            ae_w[s] = 0.0f;
        }
    }

    float rho_prev = 0.0f;
    float thm_prev = 0.0f;
    float rtot_prev = 0.0f;
    float dp_prev = 0.0f;
    float q_over_dz_prev = 0.0f;
    float thm_w_prev = 0.0f;
    float u_edge_prev[6];
    AOBA_UNROLL
    for (uint s = 0u; s < 6u; ++s) u_edge_prev[s] = 0.0f;

    if (active && k0 > 0u && k0 < nz) {
        uint kb = k0 - 1u;
        uint idxb = kb * nc + c;
        float mb = m_s[idxb];
        float Tb = Thm_s[idxb];
        float dzb = dz_c[idxb];
        float qb = q_load[idxb];
        rho_prev = mb / dzb;
        thm_prev = Tb / max(mb, 1.0e-6f);
        rtot_prev = rho_prev * qb;
        q_over_dz_prev = qb / dzb;
        float argb = max((Tb / dzb) * inv_pref_rd, 1.0e-7f);
        float pb = p_ref * exp2(gamma * log2(argb));
        dp_prev = gamma * pb / max(Tb, 1.0e-6f);
        if (k0 >= 2u) {
            uint idxm2 = (k0 - 2u) * nc + c;
            float thm_m2 = Thm_s[idxm2] / max(m_s[idxm2], 1.0e-6f);
            thm_w_prev = 0.5f * (thm_m2 + thm_prev);
        }
        if (kb < k_stop) {
            uint keb = kb * ne;
            AOBA_UNROLL
            for (uint s = 0u; s < 6u; ++s) {
                if (ae_w[s] != 0.0f) u_edge_prev[s] = u_s[keb + uint(e_idx[s])];
            }
        }
    }

    float diag_r[8], dl_r[8], du_r[8], thw_r[8], inv_rdw_r[8];
    AOBA_UNROLL
    for (uint s = 0u; s < 8u; ++s) {
        diag_r[s] = 1.0f;
        dl_r[s] = 0.0f;
        du_r[s] = 0.0f;
        thw_r[s] = 300.0f;
        inv_rdw_r[s] = 1.0f;
    }

    float t00 = 1.0f, t01 = 0.0f, t10 = 0.0f, t11 = 1.0f;
    if (active && k0 < nz) {
        AOBA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {
            uint k = k0 + s;
            if (k < k1) {
                uint idx = k * nc + c;
                float m_v = m_s[idx];
                float T_v = Thm_s[idx];
                float dz_v = dz_c[idx];
                float q_v = q_load[idx];

                float rho_v = m_v / dz_v;
                float thm_v = T_v / max(m_v, 1.0e-6f);
                float arg = max((T_v / dz_v) * inv_pref_rd, 1.0e-7f);
                float p_v = p_ref * exp2(gamma * log2(arg));
                float dp_v = gamma * p_v / max(T_v, 1.0e-6f);
                float rtot_v = rho_v * q_v;
                float q_odz = q_v / dz_v;

                pres_s[idx] = p_v;
                cell_c4[idx] = float4(p_v, dp_v, T_v, q_odz);
                thm_s[idx] = thm_v;
                rtot_s[idx] = rtot_v;
                p_cell_out[idx] = same_thm0 ? p_v : fma(dp_v, Thm0[idx] - T_v, p_v);

                uint ke_base = k * ne;
                float ke_sum = 0.0f;
                float uz_sum = 0.0f;
                bool do_slope = (k > 0u && (k - 1u) < k_stop);
                uint m_base_e = do_slope ? ((k - 1u) * ne) : 0u;
                AOBA_UNROLL
                for (uint d = 0u; d < 6u; ++d) {
                    float w = ae_w[d];
                    float u_cur = (w != 0.0f) ? u_s[ke_base + uint(e_idx[d])] : 0.0f;
                    ke_sum = fma(w, u_cur * u_cur, ke_sum);
                    if (do_slope && w != 0.0f) {
                        float u_int = 0.5f * (u_edge_prev[d] + u_cur);
                        uz_sum = fma(w, u_int * zw_slope_e[m_base_e + uint(e_idx[d])], uz_sum);
                    }
                    u_edge_prev[d] = u_cur;
                }
                ke_cell[idx] = 0.5f * ke_sum;

                if (k > 0u) {
                    uint m = k - 1u;
                    uint midx = m * nc + c;
                    u_dot_gradz_s[midx] = uz_sum;

                    float rdw = 0.5f * (rho_prev + rho_v);
                    float rtw = max(0.5f * (rtot_prev + rtot_v), 1.0e-8f);
                    float thw = 0.5f * (thm_prev + thm_v);
                    float inv_dz_w = 1.0f / dz_w_int[midx];
                    float rdw_ov_rtw = rdw / rtw;
                    float inv_rdw = 1.0f / max(rdw, 1.0e-8f);

                    float fac_p = bdt2 * (rdw_ov_rtw * inv_dz_w);
                    float fac_g = bdt2 * (0.5f * gravity * rdw_ov_rtw);
                    float diag_m = max(
                        1.0f + dt_ac * sponge_w[m] + fac_p * thw * (dp_v + dp_prev) + fac_g * (q_odz - q_over_dz_prev),
                        0.5f
                    );
                    float dl_m = (m > 0u) ? (-fac_p * dp_prev * thm_w_prev + fac_g * q_over_dz_prev) : 0.0f;
                    float du_m = 0.0f;
                    if (m + 1u < n_int) {
                        uint idx_p1 = (k + 1u) * nc + c;
                        float thm_p1 = Thm_s[idx_p1] / max(m_s[idx_p1], 1.0e-6f);
                        float thw_next = 0.5f * (thm_v + thm_p1);
                        du_m = -fac_p * dp_v * thw_next - fac_g * q_odz;
                    }
                    hevi_a4[midx] = float4(
                        rdw,
                        dt_ac * rdw_ov_rtw * inv_dz_w,
                        dt_ac * 0.5f * gravity * rdw_ov_rtw,
                        dl_m
                    );

                    diag_r[s] = diag_m;
                    dl_r[s] = dl_m;
                    du_r[s] = du_m;
                    thw_r[s] = thw;
                    inv_rdw_r[s] = inv_rdw;

                    float inv_b = 1.0f / diag_m;
                    float u_n = (m + 1u < n_int) ? (du_m * inv_b) : 0.0f;
                    float l_n = (m > 0u) ? (-dl_m * inv_b) : 0.0f;
                    float nt00 = u_n * t10;
                    float nt01 = u_n * t11;
                    float nt10 = fma(l_n, t00, t10);
                    float nt11 = fma(l_n, t01, t11);
                    float sc = 1.0f / max(max(fabs(nt00), fabs(nt01)), max(max(fabs(nt10), fabs(nt11)), 1.0e-20f));
                    t00 = nt00 * sc;
                    t01 = nt01 * sc;
                    t10 = nt10 * sc;
                    t11 = nt11 * sc;
                    thm_w_prev = thw;
                }
                rho_prev = rho_v;
                thm_prev = thm_v;
                rtot_prev = rtot_v;
                dp_prev = dp_v;
                q_over_dz_prev = q_odz;
            }
        }
    }

    threadgroup float4 sm_m[256];
    sm_m[ltid] = float4(t00, t01, t10, t11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active || k0 >= nz) return;

    float c_prev = 0.0f;
    for (uint p = 0u; p < lz; ++p) {
        float4 m4 = sm_m[p * 32u + tx];
        float den_m = fma(m4.z, c_prev, m4.w);
        float safe_den = (fabs(den_m) < 1.0e-12f) ? ((den_m >= 0.0f) ? 1.0e-12f : -1.0e-12f) : den_m;
        c_prev = clamp(fma(m4.x, c_prev, m4.y) / safe_den, -1.0e6f, 1.0e6f);
    }

    AOBA_UNROLL
    for (uint s = 0u; s < 8u; ++s) {
        uint k = k0 + s;
        if (k > 0u && k < k1) {
            uint m = k - 1u;
            float dl_v = (m > 0u) ? dl_r[s] : 0.0f;
            float inv_piv = 1.0f / max(diag_r[s] - dl_v * c_prev, 0.1f);
            float cp_m = (m + 1u < n_int) ? (du_r[s] * inv_piv) : 0.0f;
            c_prev = cp_m;
            hevi_b4[m * nc + c] = float4(inv_piv, cp_m, thw_r[s], inv_rdw_r[s]);
        }
    }
}

kernel void scvt_w_adv_cell(
    device const int* eoc           [[buffer(0)]],   // [nc * 6]
    device const float* esgn        [[buffer(1)]],   // [nc * 6]
    device const int* c0_e          [[buffer(2)]],   // [ne]
    device const int* c1_e          [[buffer(3)]],   // [ne]
    device const float* dv_edge     [[buffer(4)]],   // [ne]
    device const float* area_cell   [[buffer(5)]],   // [nc]
    device const float* u_s         [[buffer(6)]],   // [nz, ne]
    device const float* w_s         [[buffer(7)]],   // [nz+1, nc]
    device const float* dz_c        [[buffer(8)]],   // [nz, nc]
    device const float* u_dot_gradz [[buffer(9)]],   // [nz-1, nc]
    device float* tend_w_slow       [[buffer(10)]],  // [nz-1, nc]
    constant ulong4& u_dim          [[buffer(11)]],  // [nz, nc, ne, use_ws3]
    constant float& dtau_v          [[buffer(12)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    bool use_ws3 = (uint(u_dim.w) != 0u);
    uint n_int = nz - 1u;
    if (gid >= n_int * nc) return;
    uint m = gid / nc;
    uint c = gid - m * nc;
    uint c6 = c * 6u;
    float w_c = w_s[(m + 1u) * nc + c];

    float sum_dw = 0.0f;
    for (uint d = 0u; d < 6u; ++d) {
        float sgn = esgn[c6 + d];
        if (sgn == 0.0f) continue;
        uint eid = uint(eoc[c6 + d]);
        uint c0v = uint(c0_e[eid]);
        uint c1v = uint(c1_e[eid]);
        uint nb = (c0v == c) ? c1v : c0v;
        float w_nb = w_s[(m + 1u) * nc + nb];
        float u_int = 0.5f * (u_s[m * ne + eid] + u_s[(m + 1u) * ne + eid]);
        float sgn_u = (u_int > 0.0f) ? 1.0f : ((u_int < 0.0f) ? -1.0f : 0.0f);
        sum_dw += sgn * dv_edge[eid] * u_int * (0.5f - 0.125f * sgn * sgn_u) * (w_nb - w_c);
    }
    float adv_w_h = -sum_dw / area_cell[c];

    float dz_dn = dz_c[m * nc + c];
    float dz_up = dz_c[(m + 1u) * nc + c];
    float wt = w_c - u_dot_gradz[gid];
    float adv_w_v = 0.0f;
    if (use_ws3) {
        // Non-uniform 3-point Lagrange quadratic upwind reconstruction at cell centers z_c[m], z_c[m+1]
        // (AOBA Formulation Eq. 8.7k; Wicker & Skamarock, 2002; Skamarock et al., 2012).
        float w_m = w_s[m * nc + c];
        float w_p2 = w_s[(m + 2u) * nc + c];
        float s_dn = max(dz_dn, 1.0f);
        float s_up = max(dz_up, 1.0f);
        float dz_upw = (wt >= 0.0f) ? s_dn : s_up;
        float cfl_w = fabs(wt) * (dtau_v / dz_upw);
        float wt_eff = wt / max(cfl_w / 0.45f, 1.0f);
        float w_f_up = 0.5f * (w_c + w_p2);
        float w_f_dn = 0.5f * (w_m + w_c);
        if (wt >= 0.0f) {
            float ld_u = (0.5f * s_up + s_dn) / (2.0f * (s_up + s_dn));
            float lu_u = (0.5f * s_up + s_dn) / (2.0f * s_dn);
            float lu2_u = 1.0f - ld_u - lu_u;
            w_f_up = ld_u * w_p2 + lu_u * w_c + lu2_u * w_m;
            if (m >= 1u) {
                float s2_d = max(dz_c[(m - 1u) * nc + c], 1.0f);
                float ld_d = (0.5f * s_dn + s2_d) / (2.0f * (s_dn + s2_d));
                float lu_d = (0.5f * s_dn + s2_d) / (2.0f * s2_d);
                float lu2_d = 1.0f - ld_d - lu_d;
                w_f_dn = ld_d * w_c + lu_d * w_m + lu2_d * w_s[(m - 1u) * nc + c];
            }
        } else {
            if (m + 2u < n_int) {
                float s2_u = max(dz_c[(m + 2u) * nc + c], 1.0f);
                float ld_u = (0.5f * s_up + s2_u) / (2.0f * (s_up + s2_u));
                float lu_u = (0.5f * s_up + s2_u) / (2.0f * s2_u);
                float lu2_u = 1.0f - ld_u - lu_u;
                w_f_up = ld_u * w_c + lu_u * w_p2 + lu2_u * w_s[(m + 3u) * nc + c];
            }
            float ld_d = (0.5f * s_dn + s_up) / (2.0f * (s_dn + s_up));
            float lu_d = (0.5f * s_dn + s_up) / (2.0f * s_up);
            float lu2_d = 1.0f - ld_d - lu_d;
            w_f_dn = ld_d * w_m + lu_d * w_c + lu2_d * w_p2;
        }
        adv_w_v = -wt_eff * (w_f_up - w_f_dn) / (0.5f * (s_dn + s_up));
    } else {
        float dw_dz_dn = (w_c - w_s[m * nc + c]) / dz_dn;
        float dw_dz_up = (w_s[(m + 2u) * nc + c] - w_c) / dz_up;
        float wp = max(wt, 0.0f);
        float wn = min(wt, 0.0f);
        float wp_eff = wp / max(wp * (dtau_v / 0.45f) / dz_dn, 1.0f);
        float wn_eff = wn / max((-wn) * (dtau_v / 0.45f) / dz_up, 1.0f);
        adv_w_v = -(wp_eff * dw_dz_dn + wn_eff * dw_dz_up);
    }
    tend_w_slow[gid] = adv_w_h + adv_w_v;
}

kernel void scvt_rk3_prep_edge(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const float* inv_dc      [[buffer(2)]],   // [ne]
    device const float* m_s         [[buffer(3)]],   // [nz, nc]
    device const float* thm_s       [[buffer(4)]],   // [nz, nc]
    device const float* rtot_s      [[buffer(5)]],   // [nz, nc]
    device const float* pres_s      [[buffer(6)]],   // [nz, nc]
    device const float* z_c         [[buffer(7)]],   // [nz, nc]
    device const float* ke_cell     [[buffer(8)]],   // [nz, nc]
    device const float* u_s         [[buffer(9)]],   // [nz, ne]
    device const float* w_s         [[buffer(10)]],  // [nz+1, nc]
    device const float* u_dot_gradz [[buffer(11)]],  // [nz-1, nc]
    device const float* dz_w_e      [[buffer(12)]],  // [nz-1, ne]
    device const float* rot_acc     [[buffer(13)]],  // [nz, ne]
    device const float* visc_u      [[buffer(14)]],  // [nz, ne]
    device const float* du_ext      [[buffer(15)]],  // [nz, ne]
    device float4* edge_c4          [[buffer(16)]],  // [nz, ne]: (fz0/(rtot*dc), fz1/(rtot*dc), m_edge, thm_e)
    device float* tend_u_slow       [[buffer(17)]],  // [nz, ne]
    constant ulong4& u_dim          [[buffer(18)]],  // [nz, nc, ne, 0]
    constant float4& f_par          [[buffer(19)]],  // [gravity, dtau_stage, use_ws3, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;

    float gravity = f_par.x;
    float dtau_v = f_par.y;
    bool use_ws3 = (f_par.z > 0.5f);

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint cell0 = uint(c0[e]);
    uint cell1 = uint(c1[e]);
    uint i0 = k * nc + cell0;
    uint i1 = k * nc + cell1;

    float u_v = u_s[gid];
    float sgn_u = (u_v > 0.0f) ? 1.0f : ((u_v < 0.0f) ? -1.0f : 0.0f);

    float th0 = thm_s[i0];
    float th1 = thm_s[i1];
    float rt0 = rtot_s[i0];
    float rt1 = rtot_s[i1];
    float p0 = max(pres_s[i0], 1.0e-3f);
    float p1 = max(pres_s[i1], 1.0e-3f);
    float dz10 = z_c[i1] - z_c[i0];
    float idc = inv_dc[e];

    float m_edge_v = 0.5f * (m_s[i0] + m_s[i1]);
    float thm_e_v = 0.5f * (th0 + th1) - 0.15f * sgn_u * (th1 - th0);
    float inv_rtot_dc = idc / max(0.5f * (rt0 + rt1), 1.0e-8f);
    // Exact symmetric-difference + expm1 PGF weights eliminate float32 cancellation on flat/sloped terrain:
    //   p1*exp(a1) - p0*exp(a0) == (1 + 0.5*(e1+e0))*(p1 - p0) + (e1 - e0)*0.5*(p1 + p0)
    float a0 = -0.5f * (rt0 * gravity / p0) * dz10;
    float a1 =  0.5f * (rt1 * gravity / p1) * dz10;
    float e0 = (fabs(a0) < 1.0e-3f) ? (a0 * (1.0f + a0 * (0.5f + a0 * (0.16666667f + a0 * 0.041666668f)))) : (exp(a0) - 1.0f);
    float e1 = (fabs(a1) < 1.0e-3f) ? (a1 * (1.0f + a1 * (0.5f + a1 * (0.16666667f + a1 * 0.041666668f)))) : (exp(a1) - 1.0f);
    float fz_avg_sc = (1.0f + 0.5f * (e1 + e0)) * inv_rtot_dc;
    float fz_dif_sc = (e1 - e0) * inv_rtot_dc;
    edge_c4[gid] = float4(fz_avg_sc, fz_dif_sc, m_edge_v, thm_e_v);

    float grad_ke = (ke_cell[i1] - ke_cell[i0]) * idc;

    float vadv = 0.0f;
    if (use_ws3 && nz >= 2u) {
        // Non-uniform 3-point Lagrange quadratic upwind reconstruction at midpoint faces.
        // Interior levels use cell-centered wte_c to upwind both faces identically so 2*dz
        // growth is non-positive under all dw/dz (AOBA Formulation Eq. 8.7k; Wicker & Skamarock, 2002).
        float wte_u = 0.0f;
        float dz_u = 1.0f;
        if (k + 1u < nz) {
            float wt_u = 0.5f * ((w_s[(k + 1u) * nc + cell0] - u_dot_gradz[k * nc + cell0])
                               + (w_s[(k + 1u) * nc + cell1] - u_dot_gradz[k * nc + cell1]));
            dz_u = max(dz_w_e[k * ne + e], 1.0f);
            float cfl_u = fabs(wt_u) * (dtau_v / dz_u);
            wte_u = wt_u / max(1.0f, cfl_u / 0.40f);
        }
        float wte_d = 0.0f;
        float dz_d = 1.0f;
        if (k > 0u) {
            uint m = k - 1u;
            float wt_d = 0.5f * ((w_s[k * nc + cell0] - u_dot_gradz[m * nc + cell0])
                               + (w_s[k * nc + cell1] - u_dot_gradz[m * nc + cell1]));
            dz_d = max(dz_w_e[m * ne + e], 1.0f);
            float cfl_d = fabs(wt_d) * (dtau_v / dz_d);
            wte_d = wt_d / max(1.0f, cfl_d / 0.40f);
        }
        float w_dir = (k == 0u) ? wte_u : ((k + 1u == nz) ? wte_d : (0.5f * (wte_u + wte_d)));
        bool up_pos = (w_dir >= 0.0f);

        float u_f_up = u_v;
        if (k + 1u < nz) {
            float u_p1 = u_s[(k + 1u) * ne + e];
            u_f_up = 0.5f * (u_v + u_p1);
            if (up_pos) {
                if (k >= 1u) {
                    float s2 = max(dz_w_e[(k - 1u) * ne + e], 1.0f);
                    float ld = (0.5f * dz_u + s2) / (2.0f * (dz_u + s2));
                    float lu = (0.5f * dz_u + s2) / (2.0f * s2);
                    u_f_up = ld * u_p1 + lu * u_v + (1.0f - ld - lu) * u_s[(k - 1u) * ne + e];
                }
            } else if (k + 2u < nz) {
                float s2 = max(dz_w_e[(k + 1u) * ne + e], 1.0f);
                float ld = (0.5f * dz_u + s2) / (2.0f * (dz_u + s2));
                float lu = (0.5f * dz_u + s2) / (2.0f * s2);
                u_f_up = ld * u_v + lu * u_p1 + (1.0f - ld - lu) * u_s[(k + 2u) * ne + e];
            }
        }
        float u_f_dn = u_v;
        if (k > 0u) {
            float u_m1 = u_s[(k - 1u) * ne + e];
            u_f_dn = 0.5f * (u_m1 + u_v);
            if (up_pos) {
                if (k >= 2u) {
                    float s2 = max(dz_w_e[(k - 2u) * ne + e], 1.0f);
                    float ld = (0.5f * dz_d + s2) / (2.0f * (dz_d + s2));
                    float lu = (0.5f * dz_d + s2) / (2.0f * s2);
                    u_f_dn = ld * u_v + lu * u_m1 + (1.0f - ld - lu) * u_s[(k - 2u) * ne + e];
                }
            } else if (k + 1u < nz) {
                float s2 = max(dz_w_e[k * ne + e], 1.0f);
                float ld = (0.5f * dz_d + s2) / (2.0f * (dz_d + s2));
                float lu = (0.5f * dz_d + s2) / (2.0f * s2);
                u_f_dn = ld * u_m1 + lu * u_v + (1.0f - ld - lu) * u_s[(k + 1u) * ne + e];
            }
        }
        if (k == 0u) {
            vadv = -min(wte_u, 0.0f) * (u_f_up - u_v) / (0.5f * dz_u);
        } else if (k + 1u == nz) {
            vadv = -max(wte_d, 0.0f) * (u_v - u_f_dn) / (0.5f * dz_d);
        } else {
            vadv = -w_dir * (u_f_up - u_f_dn) / (0.5f * (dz_u + dz_d));
        }
    } else {
        if (k + 1u < nz) {
            uint midx0 = k * nc + cell0;
            uint midx1 = k * nc + cell1;
            uint widx0 = (k + 1u) * nc + cell0;
            uint widx1 = (k + 1u) * nc + cell1;
            float wt0 = w_s[widx0] - u_dot_gradz[midx0];
            float wt1 = w_s[widx1] - u_dot_gradz[midx1];
            float wt_e = 0.5f * (wt0 + wt1);
            float dz_up = dz_w_e[k * ne + e];
            float cfl_z = fabs(wt_e) * (dtau_v / max(dz_up, 1.0f));
            float wt_eff = wt_e / max(1.0f, cfl_z / 0.40f);
            float beta_upw = min(1.0f, 0.35f + 1.5f * cfl_z);
            float du_dz = (u_s[(k + 1u) * ne + e] - u_v) / dz_up;
            vadv += -0.5f * (wt_eff - beta_upw * fabs(wt_eff)) * du_dz;
        }
        if (k > 0u) {
            uint m = k - 1u;
            uint midx0 = m * nc + cell0;
            uint midx1 = m * nc + cell1;
            uint widx0 = k * nc + cell0;
            uint widx1 = k * nc + cell1;
            float wt0 = w_s[widx0] - u_dot_gradz[midx0];
            float wt1 = w_s[widx1] - u_dot_gradz[midx1];
            float wt_e = 0.5f * (wt0 + wt1);
            float dz_dn = dz_w_e[m * ne + e];
            float cfl_z = fabs(wt_e) * (dtau_v / max(dz_dn, 1.0f));
            float wt_eff = wt_e / max(1.0f, cfl_z / 0.40f);
            float beta_upw = min(1.0f, 0.35f + 1.5f * cfl_z);
            float du_dz = (u_v - u_s[(k - 1u) * ne + e]) / dz_dn;
            vadv += -0.5f * (wt_eff + beta_upw * fabs(wt_eff)) * du_dz;
        }
    }

    tend_u_slow[gid] = rot_acc[gid] - grad_ke + vadv + visc_u[gid] + du_ext[gid];
}

// =========================================================================
// 25. 3D OGCM Fused Baroclinic Momentum, Vertical Diffusion, & KPP Kernels
// =========================================================================

kernel void ogcm_baroclinic_f_fixed(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const float* inv_dc      [[buffer(2)]],   // [ne]
    device const float* p_baroc     [[buffer(3)]],   // [nzo, nc]
    device const float* lap2_u      [[buffer(4)]],   // [nzo, ne]
    device const float* lap4_u      [[buffer(5)]],   // [nzo, ne]
    device const float* tau_n_e     [[buffer(6)]],   // [ne]
    device const float* h_e0_safe   [[buffer(7)]],   // [ne]
    device const float* wet_ef      [[buffer(8)]],   // [nzo, ne]
    device float* f_fixed           [[buffer(9)]],   // [nzo, ne]
    device const float* u_cur       [[buffer(10)]],  // [nzo, ne]
    device const float* w_vel       [[buffer(11)]],  // [nzo+1, nc]
    device const float* dz_int_e    [[buffer(12)]],  // [nzo-1, ne]
    device const float* wet_int_ef  [[buffer(13)]],  // [nzo-1, ne]
    constant ulong4& u_dim          [[buffer(14)]],  // [nzo, nc, ne, has_vadv]
    constant float4& f_p            [[buffer(15)]],  // [inv_rho_sw, a_h, nu_4, dt]
    device const float* tau_woh_e   [[buffer(16)]],  // [nzo, ne] 20m depth-weighted tau_n_e / h_e factor
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    bool has_vadv = (uint(u_dim.w) != 0u);
    if (gid >= nzo * ne) return;
    float w = wet_ef[gid];
    if (w <= 0.0f) {
        f_fixed[gid] = 0.0f;
        return;
    }
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint ic0 = uint(c0[e]);
    uint ic1 = uint(c1[e]);
    float inv_rho = f_p.x;
    float pgf = -inv_rho * (p_baroc[k * nc + ic1] - p_baroc[k * nc + ic0]) * inv_dc[e];
    float visc = f_p.y * lap2_u[gid] - f_p.z * lap4_u[gid];
    float vadv = 0.0f;
    if (has_vadv && nzo > 1u) {
        float dt_s = max(f_p.w, 1.0f);
        float uk = u_cur[gid];
        if (k + 1u < nzo) {
            uint mid = k * ne + e;
            if (wet_int_ef[mid] > 0.5f) {
                float dz_dn = dz_int_e[mid];
                float w_cap = 0.40f * dz_dn / dt_s;
                float w_dn = clamp(0.5f * (w_vel[(k + 1u) * nc + ic0] + w_vel[(k + 1u) * nc + ic1]), -w_cap, w_cap);
                if (w_dn > 0.0f) {
                    vadv += w_dn * ((u_cur[(k + 1u) * ne + e] - uk) / dz_dn);
                }
            }
        }
        if (k > 0u) {
            uint mid = (k - 1u) * ne + e;
            if (wet_int_ef[mid] > 0.5f) {
                float dz_up = dz_int_e[mid];
                float w_cap = 0.40f * dz_up / dt_s;
                float w_up = clamp(0.5f * (w_vel[k * nc + ic0] + w_vel[k * nc + ic1]), -w_cap, w_cap);
                if (w_up < 0.0f) {
                    vadv += w_up * ((uk - u_cur[(k - 1u) * ne + e]) / dz_up);
                }
            }
        }
    }
    float ff = (pgf + visc + vadv + tau_n_e[e] * inv_rho * tau_woh_e[gid]) * w;
    (void)h_e0_safe;
    f_fixed[gid] = ff;
}

// Stage-level 3rd-order non-uniform upwind-biased quadratic vertical momentum advection (C-grid edges)
// AOBA Formulation Eq. (9.8b); Leonard (1979); Wicker & Skamarock (2002)
kernel void ogcm_vadv_ws3_edge(
    device const float* f_base      [[buffer(0)]],   // [nzo, ne]
    device const float* u_s         [[buffer(1)]],   // [nzo, ne]
    device const float* w_vel       [[buffer(2)]],   // [nzo+1, nc]
    device const float* h_e_safe    [[buffer(3)]],   // [nzo, ne]
    device const float* dz_int_e    [[buffer(4)]],   // [nzo-1, ne]
    device const float* wet_ef      [[buffer(5)]],   // [nzo, ne]
    device const float* wet_int_ef  [[buffer(6)]],   // [nzo-1, ne]
    device const int* c0            [[buffer(7)]],   // [ne]
    device const int* c1            [[buffer(8)]],   // [ne]
    device float* f_out             [[buffer(9)]],   // [nzo, ne]
    constant ulong4& u_dim          [[buffer(10)]],  // [nzo, nc, ne, 0]
    constant float4& f_p            [[buffer(11)]],  // [dt, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nzo * ne) return;
    float w_wet = wet_ef[gid];
    if (w_wet <= 0.0f) {
        f_out[gid] = 0.0f;
        return;
    }
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint ic0 = uint(c0[e]);
    uint ic1 = uint(c1[e]);
    float dt_s = max(f_p.x, 1.0f);
    float uk = u_s[gid];
    float hk = max(h_e_safe[gid], 0.5f);
    float vadv = 0.0f;
    bool has_dn = (nzo > 1u && k + 1u < nzo && wet_int_ef[k * ne + e] > 0.5f);
    bool has_up = (nzo > 1u && k > 0u && wet_int_ef[(k - 1u) * ne + e] > 0.5f);
    float w_dn = 0.0f;
    float w_up = 0.0f;
    if (has_dn) {
        uint mid = k * ne + e;
        float dz_dn = max(dz_int_e[mid], 0.5f);
        float w_cap = 0.80f * dz_dn / dt_s;
        w_dn = clamp(0.5f * (w_vel[(k + 1u) * nc + ic0] + w_vel[(k + 1u) * nc + ic1]), -w_cap, w_cap);
    }
    if (has_up) {
        uint mid = (k - 1u) * ne + e;
        float dz_up = max(dz_int_e[mid], 0.5f);
        float w_cap = 0.80f * dz_up / dt_s;
        w_up = clamp(0.5f * (w_vel[k * nc + ic0] + w_vel[k * nc + ic1]), -w_cap, w_cap);
    }
    float w_dir = (has_dn && has_up) ? (0.5f * (w_dn + w_up)) : (has_dn ? w_dn : w_up);
    bool up_pos = (w_dir >= 0.0f);

    float u_dn = uk;
    if (has_dn) {
        float h_d = hk;
        float h_u = max(h_e_safe[(k + 1u) * ne + e], 0.5f);
        u_dn = (h_u * uk + h_d * u_s[(k + 1u) * ne + e]) / (h_d + h_u);
        if (up_pos) {
            if (k + 2u < nzo && wet_int_ef[(k + 1u) * ne + e] > 0.5f) {
                float d1 = 0.5f * h_d;
                float d2 = 0.5f * h_u;
                float d3 = h_u + 0.5f * max(h_e_safe[(k + 2u) * ne + e], 0.5f);
                float ld = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                float lu = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                float lu2 = 1.0f - ld - lu;
                u_dn = ld * uk + lu * u_s[(k + 1u) * ne + e] + lu2 * u_s[(k + 2u) * ne + e];
            }
        } else {
            if (k >= 1u && wet_int_ef[(k - 1u) * ne + e] > 0.5f) {
                float d1 = 0.5f * h_u;
                float d2 = 0.5f * h_d;
                float d3 = h_d + 0.5f * max(h_e_safe[(k - 1u) * ne + e], 0.5f);
                float ld = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                float lu = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                float lu2 = 1.0f - ld - lu;
                u_dn = ld * u_s[(k + 1u) * ne + e] + lu * uk + lu2 * u_s[(k - 1u) * ne + e];
            }
        }
    }
    float u_up = uk;
    if (has_up) {
        float h_m = max(h_e_safe[(k - 1u) * ne + e], 0.5f);
        float h_mp1 = hk;
        u_up = (h_mp1 * u_s[(k - 1u) * ne + e] + h_m * uk) / (h_m + h_mp1);
        if (up_pos) {
            if (k + 1u < nzo && wet_int_ef[k * ne + e] > 0.5f) {
                float d1 = 0.5f * h_m;
                float d2 = 0.5f * h_mp1;
                float d3 = h_mp1 + 0.5f * max(h_e_safe[(k + 1u) * ne + e], 0.5f);
                float ld = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                float lu = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                float lu2 = 1.0f - ld - lu;
                u_up = ld * u_s[(k - 1u) * ne + e] + lu * uk + lu2 * u_s[(k + 1u) * ne + e];
            }
        } else {
            if (k >= 2u && wet_int_ef[(k - 2u) * ne + e] > 0.5f) {
                float d1 = 0.5f * h_mp1;
                float d2 = 0.5f * h_m;
                float d3 = h_m + 0.5f * max(h_e_safe[(k - 2u) * ne + e], 0.5f);
                float ld = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                float lu = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                float lu2 = 1.0f - ld - lu;
                u_up = ld * uk + lu * u_s[(k - 1u) * ne + e] + lu2 * u_s[(k - 2u) * ne + e];
            }
        }
    }
    if (has_dn && has_up) {
        vadv = w_dir * ((u_dn - u_up) / hk);
    } else if (has_dn) {
        vadv = max(w_dn, 0.0f) * ((u_dn - uk) / hk);
    } else if (has_up) {
        vadv = -min(w_up, 0.0f) * ((u_up - uk) / hk);
    }
    f_out[gid] = (f_base[gid] + vadv) * w_wet;
}

kernel void ogcm_baroclinic_rk3_update(
    device const float* u0          [[buffer(0)]],
    device const float* u_s         [[buffer(1)]],
    device const float* cor_3d      [[buffer(2)]],
    device const float* f_fixed     [[buffer(3)]],
    device const float* is_bot_f    [[buffer(4)]],
    device const float* wet_ef      [[buffer(5)]],
    device float* u_out             [[buffer(6)]],
    constant uint& n_tot            [[buffer(7)]],
    constant float4& f_p            [[buffer(8)]],   // [rk_dt, r_rayleigh, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= n_tot) return;
    float w = wet_ef[gid];
    if (w <= 0.0f) {
        u_out[gid] = 0.0f;
        return;
    }
    float rk_dt = f_p.x;
    float r_drag = f_p.y + is_bot_f[gid] * fabs(u_s[gid]);
    float u_new = ((u0[gid] + rk_dt * (cor_3d[gid] + f_fixed[gid])) / (1.0f + rk_dt * r_drag)) * w;
    u_out[gid] = clamp(u_new, -3.0f, 3.0f);
}

kernel void ogcm_mom_vdiff_col(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const float* u_star      [[buffer(2)]],   // [nzo, ne]
    device const float* av_diag     [[buffer(3)]],   // [nzo-1, nc]
    device const float* h_e_safe    [[buffer(4)]],   // [nzo, ne]
    device const float* dz_int_e    [[buffer(5)]],   // [nzo-1, ne]
    device const float* wet_ef      [[buffer(6)]],   // [nzo, ne]
    device const float* wet_int_ef  [[buffer(7)]],   // [nzo-1, ne]
    device float* u_out             [[buffer(8)]],   // [nzo, ne] (pre-zeroed)
    constant ulong4& u_dim          [[buffer(9)]],   // [nzo, nc, ne, n_wet_e0]
    constant float& dt              [[buffer(10)]],
    device const int* wet_e0_idx    [[buffer(11)]],  // [n_wet_e0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    if (gid >= n_wet || nzo == 0u || nzo > 64u) return;
    uint e = uint(wet_e0_idx[gid]);
    if (wet_ef[e] <= 0.0f) return;
    if (nzo == 1u) {
        u_out[e] = u_star[e];
        return;
    }

    uint cell0 = uint(c0[e]);
    uint cell1 = uint(c1[e]);
    float c_st[64];
    float d_st[64];
    float c_mom_prev = 0.0f;
    float c_prev = 0.0f;
    float d_prev = 0.0f;
    uint k_bot = 0u;

    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * ne + e;
        if (k > 0u && wet_ef[idx] <= 0.0f) break;
        k_bot = k;
        float h_k = h_e_safe[idx];
        float a_k = (k > 0u) ? (-c_mom_prev / h_k) : 0.0f;
        float c_mom_k = 0.0f;
        if (k + 1u < nzo) {
            float wie = wet_int_ef[idx];
            if (wie > 0.0f) {
                float av_e = 0.5f * (av_diag[k * nc + cell0] + av_diag[k * nc + cell1]);
                c_mom_k = (dt * av_e / dz_int_e[idx]) * wie;
            }
        }
        float d_k = (k + 1u < nzo) ? (-c_mom_k / h_k) : 0.0f;
        float b_k = 1.0f - a_k - d_k;
        float rhs_k = u_star[idx];

        float inv_den = (k == 0u) ? (1.0f / b_k) : (1.0f / (b_k - a_k * c_prev));
        c_prev = (k + 1u < nzo) ? (d_k * inv_den) : 0.0f;
        d_prev = (k == 0u) ? (rhs_k * inv_den) : ((rhs_k - a_k * d_prev) * inv_den);
        c_st[k] = c_prev;
        d_st[k] = d_prev;
        c_mom_prev = c_mom_k;
    }

    float x_next = d_st[k_bot];
    u_out[k_bot * ne + e] = x_next;
    for (int k = int(k_bot) - 1; k >= 0; --k) {
        uint uk = uint(k);
        x_next = d_st[uk] - c_st[uk] * x_next;
        u_out[uk * ne + e] = x_next;
    }
}

kernel void ogcm_tracer_vdiff_freeze_col(
    device const float* T_in        [[buffer(0)]],   // [nzo, nc]
    device const float* t_comp_in   [[buffer(1)]],   // [nzo, nc]
    device const float* S_in        [[buffer(2)]],   // [nzo, nc]
    device const float* s_comp_in   [[buffer(3)]],   // [nzo, nc]
    device const float* kv_diag     [[buffer(4)]],   // [nzo-1, nc]
    device const float* kv_redi     [[buffer(5)]],   // [nzo-1, nc]
    device const float* z_c         [[buffer(6)]],   // [nzo]
    device const float* dz_c_int    [[buffer(7)]],   // [nzo-1, nc]
    device const float* h_c_safe    [[buffer(8)]],   // [nzo, nc]
    device const float* h0_new      [[buffer(9)]],   // [nc]
    device const float* wet_cf      [[buffer(10)]],  // [nzo, nc]
    device const float* wet_int_cf  [[buffer(11)]],  // [nzo-1, nc]
    device const float* sfc_m_ice   [[buffer(12)]],  // [nc]
    device const float* sfc_t_ml    [[buffer(13)]],  // [nc]
    device float* T_out             [[buffer(14)]],  // [nzo, nc]
    device float* t_comp_out        [[buffer(15)]],  // [nzo, nc]
    device float* S_out             [[buffer(16)]],  // [nzo, nc]
    device float* s_comp_out        [[buffer(17)]],  // [nzo, nc]
    device float* kv_out            [[buffer(18)]],  // [nzo-1, nc]
    device float* t_ml_out          [[buffer(19)]],  // [nc]
    device float* m_ice_out         [[buffer(20)]],  // [nc]
    device const float* h0_frz      [[buffer(21)]],  // [nc] static h_c_safe[0] for freezing
    constant ulong4& u_dim          [[buffer(22)]],  // [nzo, nc, 0, 0]
    constant float4& f_p0           [[buffer(23)]],  // [dt, rho_sw, cp_sw, l_f0]
    constant float4& f_p1           [[buffer(24)]],  // [t_frz_ocn, t_ref_eos, s_ref_psu, s_seaice_psu]
    constant float4& f_p2           [[buffer(25)]],  // [eos_a0, eos_at, eos_az, eos_as]
    constant float4& f_p3           [[buffer(26)]],  // [eos_b0, kappa_v_conv, 0, 0]
    uint c                          [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (c >= nc || nzo < 2u || nzo > 64u) return;

    float dt = f_p0.x;
    float rho_sw = f_p0.y;
    float cp_sw = f_p0.z;
    float l_f0 = f_p0.w;
    float t_frz_ocn = f_p1.x;
    float t_ref_eos = f_p1.y;
    float s_ref_psu = f_p1.z;
    float s_seaice = f_p1.w;
    float eos_a0 = f_p2.x;
    float eos_at = f_p2.y;
    float eos_az = f_p2.z;
    float eos_as = f_p2.w;
    float eos_b0 = f_p3.x;
    float kappa_conv = f_p3.y;
    float t_frz_fresh = (f_p3.z > 200.0f) ? f_p3.z : 273.15f;

    bool is_ocn = (wet_cf[c] > 0.5f);
    if (!is_ocn) {
        for (uint k = 0u; k < nzo; ++k) {
            uint idx = k * nc + c;
            T_out[idx] = T_in[idx];
            t_comp_out[idx] = t_comp_in[idx];
            S_out[idx] = S_in[idx];
            s_comp_out[idx] = s_comp_in[idx];
            if (k + 1u < nzo) kv_out[idx] = 0.0f;
        }
        t_ml_out[c] = sfc_t_ml[c];
        m_ice_out[c] = sfc_m_ice[c];
        return;
    }

    float c_st[64];
    float dt_st[64];
    float ds_st[64];

    // Forward pass: local potential-density convective stability, flux-increment tridiagonal assembly & forward Thomas
    float T_cur = T_in[c];
    float S_cur = S_in[c];

    float c_dif_prev = 0.0f;
    float f_exp_t_prev = 0.0f;
    float f_exp_s_prev = 0.0f;
    float c_prev = 0.0f;
    float dt_prev = 0.0f;
    float ds_prev = 0.0f;

    uint k_bot = 0u;
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        if (k > 0u && wet_cf[idx] <= 0.5f) break;
        k_bot = k;
        float h_k = (k == 0u) ? h0_new[c] : h_c_safe[idx];
        float c_dif_k = 0.0f;
        float f_exp_t_k = 0.0f;
        float f_exp_s_k = 0.0f;

        float T_next = T_cur;
        float S_next = S_cur;
        if (k + 1u < nzo) {
            uint nidx = (k + 1u) * nc + c;
            float wic = wet_int_cf[idx];
            float kv_k = 0.0f;
            if (wic > 0.5f) {
                T_next = T_in[nidx];
                S_next = S_in[nidx];
                float dz_i = dz_c_int[idx];
                float z_mid = 0.5f * (z_c[k] + z_c[k + 1u]);
                float dTc = T_cur - t_ref_eos;
                float dSc = S_cur - s_ref_psu;
                float dTn = T_next - t_ref_eos;
                float dSn = S_next - s_ref_psu;
                float rho_top_mid = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTc) * dTc + eos_az * z_mid + eos_as * dSc) * dTc + eos_b0 * dSc);
                float rho_bot_mid = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTn) * dTn + eos_az * z_mid + eos_as * dSn) * dTn + eos_b0 * dSn);
                float drho_dz = (rho_bot_mid - rho_top_mid) / dz_i;
                kv_k = kv_diag[idx] + kv_redi[idx];
                // Float32 roundoff tolerance (-2e-5 kg/m^4 ~ -1e-3 K/10 m) prevents asymptotic -eps/61 locking
                if (drho_dz < -2.0e-5f) kv_k = max(kv_k, kappa_conv);
                kv_k *= wic;
                c_dif_k = (dt * kv_k / dz_i) * wic;
                f_exp_t_k = c_dif_k * (T_next - T_cur);
                f_exp_s_k = c_dif_k * (S_next - S_cur);
            }
            kv_out[idx] = kv_k;
        }

        float a_k = (k > 0u) ? (-c_dif_prev / h_k) : 0.0f;
        float d_k = (k + 1u < nzo) ? (-c_dif_k / h_k) : 0.0f;
        float b_k = 1.0f - a_k - d_k;
        float rhs_t = (f_exp_t_k - f_exp_t_prev) / h_k;
        float rhs_s = (f_exp_s_k - f_exp_s_prev) / h_k;

        float inv_den = (k == 0u) ? (1.0f / b_k) : (1.0f / (b_k - a_k * c_prev));
        c_prev = (k + 1u < nzo) ? (d_k * inv_den) : 0.0f;
        dt_prev = (k == 0u) ? (rhs_t * inv_den) : ((rhs_t - a_k * dt_prev) * inv_den);
        ds_prev = (k == 0u) ? (rhs_s * inv_den) : ((rhs_s - a_k * ds_prev) * inv_den);
        c_st[k] = c_prev;
        dt_st[k] = dt_prev;
        ds_st[k] = ds_prev;

        c_dif_prev = c_dif_k;
        f_exp_t_prev = f_exp_t_k;
        f_exp_s_prev = f_exp_s_k;
        T_cur = T_next;
        S_cur = S_next;
    }

    // Back-substitution in-place into dt_st[], ds_st[] up to k_bot
    float xt = dt_st[k_bot];
    float xs = ds_st[k_bot];
    for (int k = int(k_bot) - 1; k >= 0; --k) {
        uint uk = uint(k);
        xt = dt_st[uk] - c_st[uk] * xt;
        xs = ds_st[uk] - c_st[uk] * xs;
        dt_st[uk] = xt;
        ds_st[uk] = xs;
    }

    // Telescoping implicit flux update + exact Neumaier/Kahan summation + Layer-0 freezing
    float f_imp_t_prev = 0.0f;
    float f_imp_s_prev = 0.0f;
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        if (k > k_bot) {
            T_out[idx] = T_in[idx];
            t_comp_out[idx] = t_comp_in[idx];
            S_out[idx] = S_in[idx];
            s_comp_out[idx] = s_comp_in[idx];
            if (k + 1u < nzo) kv_out[idx] = 0.0f;
            continue;
        }
        float wcf = wet_cf[idx];
        float h_k = (k == 0u) ? h0_new[c] : h_c_safe[idx];
        float Tk = T_in[idx];
        float Sk = S_in[idx];

        float f_imp_t_k = 0.0f;
        float f_imp_s_k = 0.0f;
        if (k + 1u < nzo) {
            float wic = wet_int_cf[idx];
            if (wic > 0.5f) {
                float c_dif_k = (dt * kv_out[idx] / dz_c_int[idx]) * wic;
                uint nidx = (k + 1u) * nc + c;
                f_imp_t_k = c_dif_k * ((T_in[nidx] - Tk) + (dt_st[k + 1u] - dt_st[k]));
                f_imp_s_k = c_dif_k * ((S_in[nidx] - Sk) + (ds_st[k + 1u] - ds_st[k]));
            }
        }
        float dt_cons = ((f_imp_t_k - f_imp_t_prev) / h_k) * wcf;
        float ds_cons = ((f_imp_s_k - f_imp_s_prev) / h_k) * wcf;

        // Neumaier/Kahan compensated addition for T and S
        float tc_old = t_comp_in[idx];
        float dt_eff = dt_cons + tc_old;
        float T_new = Tk + dt_eff;
        float tc_new = (fabs(Tk) >= fabs(dt_eff)) ? ((Tk - T_new) + dt_eff) : ((dt_eff - T_new) + Tk);

        float sc_old = s_comp_in[idx];
        float ds_eff = ds_cons + sc_old;
        float S_new = Sk + ds_eff;
        float sc_new = (fabs(Sk) >= fabs(ds_eff)) ? ((Sk - S_new) + ds_eff) : ((ds_eff - S_new) + Sk);
        if (wcf > 0.5f && (S_new < 0.0f || S_new > 60.0f)) {
            S_new = clamp(S_new, 0.0f, 60.0f);
            sc_new = 0.0f;
        }

        if (k == 0u) {
            float t_frz_loc = clamp(t_frz_fresh - 0.054f * clamp(S_new, 0.0f, 60.0f), 268.0f, t_frz_fresh);
            float freeze_exc = max(t_frz_loc - T_new, 0.0f);
            float h0_s = h0_frz[c];
            float dm_freeze = (cp_sw * rho_sw * h0_s * freeze_exc) / l_f0;
            T_new = T_new + freeze_exc;
            if (freeze_exc > 0.0f) {
                tc_new = 0.0f;
            }
            float ds_brine = ((s_ref_psu - s_seaice) * dm_freeze) / (rho_sw * h0_s);
            float dsb_eff = ds_brine + sc_new;
            float S_br = S_new + dsb_eff;
            sc_new = (fabs(S_new) >= fabs(dsb_eff)) ? ((S_new - S_br) + dsb_eff) : ((dsb_eff - S_br) + S_new);
            if (S_br < 0.0f || S_br > 60.0f) {
                S_br = clamp(S_br, 0.0f, 60.0f);
                sc_new = 0.0f;
            }
            S_new = S_br;

            float t_frz_post = clamp(t_frz_fresh - 0.054f * clamp(S_new, 0.0f, 60.0f), 268.0f, t_frz_fresh);
            float T0_cl = max(T_new, t_frz_post);
            T_out[c] = T0_cl;
            t_comp_out[c] = tc_new;
            S_out[c] = S_new;
            s_comp_out[c] = sc_new;
            t_ml_out[c] = T0_cl;
            m_ice_out[c] = max(sfc_m_ice[c] + dm_freeze, 0.0f);
        } else {
            float t_frz_sub = clamp(t_frz_fresh - 0.054f * clamp(S_new, 0.0f, 60.0f), 268.0f, t_frz_fresh);
            float sub_exc = (wcf > 0.5f) ? max(t_frz_sub - T_new, 0.0f) : 0.0f;
            if (sub_exc > 0.0f) {
                // Route subsurface supercooling heat deficit to surface frazil & brine rejection (HIGH-S6).
                float h0_s = h0_frz[c];
                float dm_sub_frz = (cp_sw * rho_sw * h_k * sub_exc) / l_f0;
                m_ice_out[c] = max(m_ice_out[c] + dm_sub_frz, 0.0f);
                float ds_sub_br = ((s_ref_psu - s_seaice) * dm_sub_frz) / (rho_sw * h0_s);
                float s0_cur = S_out[c];
                float sc0_cur = s_comp_out[c];
                float dsb_e = ds_sub_br + sc0_cur;
                float s0_n = s0_cur + dsb_e;
                sc0_cur = (fabs(s0_cur) >= fabs(dsb_e)) ? ((s0_cur - s0_n) + dsb_e) : ((dsb_e - s0_n) + s0_cur);
                if (s0_n < 0.0f || s0_n > 60.0f) { s0_n = clamp(s0_n, 0.0f, 60.0f); sc0_cur = 0.0f; }
                S_out[c] = s0_n;
                s_comp_out[c] = sc0_cur;
                T_new = t_frz_sub;
                tc_new = 0.0f;
            }
            T_out[idx] = T_new;
            t_comp_out[idx] = tc_new;
            S_out[idx] = S_new;
            s_comp_out[idx] = sc_new;
        }
        f_imp_t_prev = f_imp_t_k;
        f_imp_s_prev = f_imp_s_k;
    }
}

kernel void ogcm_kpp_vdiff_col(
    device const float* T_in        [[buffer(0)]],   // [nzo, nc]
    device const float* u_cell      [[buffer(1)]],   // [nzo, nc]
    device const float* v_cell      [[buffer(2)]],   // [nzo, nc]
    device const float* u_star_o    [[buffer(3)]],   // [nc]
    device const float* b0_sfc      [[buffer(4)]],   // [nc]
    device const float* wt_sfc      [[buffer(5)]],   // [nc]
    device const float* ws_sfc      [[buffer(6)]],   // [nc]
    device const float* wet_cf      [[buffer(7)]],   // [nzo, nc]
    device const float* wet_int_cf  [[buffer(8)]],   // [nzo-1, nc]
    device const float* h_c         [[buffer(9)]],   // [nzo, nc]
    device const float* dz_c_int    [[buffer(10)]],  // [nzo-1, nc]
    device const float* z_c         [[buffer(11)]],  // [nzo]
    device const float* z_int_m     [[buffer(12)]],  // [nzo-1]
    device const float* h_col_kpp   [[buffer(13)]],  // [nc]
    device const float* h_col_safe  [[buffer(14)]],  // [nc]
    device const float* f_abs       [[buffer(15)]],  // [nc]
    device const float* kv_bg       [[buffer(16)]],  // [nzo-1, nc]
    device const float* kv_tide_num [[buffer(17)]],  // [nzo-1, nc]
    device float* kv_out            [[buffer(18)]],  // [nzo-1, nc]
    device float* av_out            [[buffer(19)]],  // [nzo-1, nc]
    device float* h_bl_out          [[buffer(20)]],  // [nc]
    device float* f_nl_t_out        [[buffer(21)]],  // [nzo-1, nc]
    device float* f_nl_s_out        [[buffer(22)]],  // [nzo-1, nc]
    constant ulong4& u_dim          [[buffer(23)]],  // [nzo, nc, has_s2_edge, 0]
    constant float4& f_p0           [[buffer(24)]],  // [gravity, rho_sw, von_karman, kpp_ri_crit]
    constant float4& f_p1           [[buffer(25)]],  // [kpp_kv_max, kpp_cs_nl, shear_ri_0, shear_nu_0]
    constant float4& f_p2           [[buffer(26)]],  // [tidal_kv_max, kappa_v_conv, a_v_mom, t_ref_eos]
    device const float* S_in        [[buffer(27)]],  // [nzo, nc]
    constant float4& f_p3           [[buffer(28)]],  // [s_ref_psu, eos_a0, eos_at, eos_az]
    constant float4& f_p4           [[buffer(29)]],  // [eos_as, eos_b0, kpp_pp_tail_nu0, 0]
    device const float* s2_edge_in  [[buffer(30)]],  // [nzo-1, nc] optional direct C-grid edge shear^2
    uint c                          [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    bool has_s2_e = (uint(u_dim.z) != 0u);
    if (c >= nc || nzo < 2u || nzo > 64u) return;

    if (wet_cf[c] <= 0.5f) {
        h_bl_out[c] = 0.0f;
        for (uint m = 0u; m < nzo - 1u; ++m) {
            uint midx = m * nc + c;
            kv_out[midx] = 0.0f;
            av_out[midx] = 0.0f;
            f_nl_t_out[midx] = 0.0f;
            f_nl_s_out[midx] = 0.0f;
        }
        return;
    }

    float rho_sw = f_p0.y;
    float g_ov_rho = f_p0.x / rho_sw;
    float vk = f_p0.z;
    float ri_crit = f_p0.w;
    float kv_max = f_p1.x;
    float cs_nl = f_p1.y;
    float sh_ri0 = f_p1.z;
    float sh_nu0 = f_p1.w;
    float tide_max = f_p2.x;
    float kappa_conv = f_p2.y;
    float av_mom = f_p2.z;
    float t_ref_eos = f_p2.w;
    float s_ref_psu = f_p3.x;
    float eos_a0 = f_p3.y;
    float eos_at = f_p3.z;
    float eos_az = f_p3.w;
    float eos_as = f_p4.x;
    float eos_b0 = f_p4.y;

    float ustar = u_star_o[c];
    float b0 = b0_sfc[c];
    float wt0 = wt_sfc[c];
    float ws0 = ws_sfc[c];
    float ustar3 = ustar * ustar * ustar;
    float neg_b0 = max(-b0, 0.0f);

    float T0 = T_in[c];
    float S0 = S_in[c];
    float z0 = z_c[0];
    float dT0 = T0 - t_ref_eos;
    float dS0 = S0 - s_ref_psu;
    float rho0_sfc = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dT0) * dT0 + eos_az * z0 + eos_as * dS0) * dT0 + eos_b0 * dS0);
    float u0 = u_cell[c];
    float v0 = v_cell[c];
    float h0 = h_c[c];

    // Pass 1: Local potential-density N^2 on interfaces + surface-referenced bulk-Ri mixed-layer depth h_bl
    float n2_r[64];
    float s2_r[64];
    float drho_r[64];
    for (uint m = 0u; m < nzo; ++m) {
        n2_r[m] = 0.0f;
        s2_r[m] = 0.0f;
        drho_r[m] = 0.0f;
    }
    float T_prev = T0;
    float S_prev = S0;
    float u_prev = u0;
    float v_prev = v0;
    for (uint m = 0u; m < nzo - 1u; ++m) {
        uint midx = m * nc + c;
        float wic = wet_int_cf[midx];
        if (wic <= 0.5f) break;
        uint nidx = (m + 1u) * nc + c;
        float T_n = T_in[nidx];
        float S_n = S_in[nidx];
        float u_n = u_cell[nidx];
        float v_n = v_cell[nidx];
        float inv_dz = 1.0f / dz_c_int[midx];
        float z_mid = 0.5f * (z_c[m] + z_c[m + 1u]);
        float dTp = T_prev - t_ref_eos;
        float dSp = S_prev - s_ref_psu;
        float dTn = T_n - t_ref_eos;
        float dSn = S_n - s_ref_psu;
        float rho_top_mid = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTp) * dTp + eos_az * z_mid + eos_as * dSp) * dTp + eos_b0 * dSp);
        float rho_bot_mid = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTn) * dTn + eos_az * z_mid + eos_as * dSn) * dTn + eos_b0 * dSn);
        float dr = ((rho_bot_mid - rho_top_mid) * inv_dz) * wic;
        float du = (u_n - u_prev) * inv_dz;
        float dv = (v_n - v_prev) * inv_dz;
        drho_r[m] = dr;
        n2_r[m] = g_ov_rho * max(dr, 0.0f);
        float s2_cell_m = (du * du + dv * dv) * wic;
        s2_r[m] = has_s2_e ? max(s2_edge_in[midx] * wic, s2_cell_m) : s2_cell_m;
        T_prev = T_n;
        S_prev = S_n;
        u_prev = u_n;
        v_prev = v_n;
    }

    float h_bl_ri = h0;
    float ri_prev = 0.0f;
    float h_mld03 = h0;
    float dv_edge_acc = 0.0f;
    bool contig = true;
    bool contig_mld = true;
    float db_thresh03 = g_ov_rho * 0.03f;
    for (uint k = 1u; k < nzo; ++k) {
        if (!contig && !contig_mld) break;
        uint idx = k * nc + c;
        if (wet_cf[idx] <= 0.5f) {
            contig = false;
            contig_mld = false;
            break;
        }
        uint midx_p = (k - 1u) * nc + c;
        dv_edge_acc += sqrt(max(s2_r[k - 1u], 0.0f)) * dz_c_int[midx_p];
        float dTk = T_in[idx] - t_ref_eos;
        float dSk = S_in[idx] - s_ref_psu;
        float rho_k_sfc = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTk) * dTk + eos_az * z0 + eos_as * dSk) * dTk + eos_b0 * dSk);
        float db_k = g_ov_rho * (rho_k_sfc - rho0_sfc);
        if (contig_mld) {
            if (db_k <= db_thresh03) {
                h_mld03 += h_c[idx];
            } else {
                contig_mld = false;
            }
        }
        if (contig) {
            float du_k = u_cell[idx] - u0;
            float dv_k = v_cell[idx] - v0;
            float dv2_k = max(du_k * du_k + dv_k * dv_k, 0.5f * dv_edge_acc * dv_edge_acc);
            float n2_c = (k + 1u < nzo) ? (0.5f * (n2_r[k - 1u] + n2_r[k])) : n2_r[nzo - 2u];
            float w_s0_k = vk * pow(ustar3 + 2.0f * (neg_b0 * z_c[k]) + 1.0e-12f, 1.0f / 3.0f);
            float vt2_k = 2.1f * sqrt(max(n2_c, 0.0f)) * z_c[k] * w_s0_k + 14.0f * ustar * ustar;
            float ri_b = (db_k * z_c[k]) / (dv2_k + vt2_k + 1.0e-6f);
            if (ri_b < ri_crit || db_k <= 0.0f) {
                h_bl_ri += h_c[idx];
                ri_prev = ri_b;
            } else {
                float frac_c = clamp((ri_crit - ri_prev) / max(ri_b - ri_prev, 1.0e-6f), 0.0f, 1.0f);
                h_bl_ri = max(z_c[k - 1u] + frac_c * dz_c_int[midx_p], h0);
                contig = false;
            }
        }
    }

    float h_bl = h_bl_ri;
    bool is_stab_sfc = (b0 > 1.0e-11f);
    if (is_stab_sfc) {
        float h_ek = max(0.7f * ustar / f_abs[c], h_mld03);
        h_bl = min(h_bl_ri, max(h_ek, h0));
    }
    float pos_b0_h = max(b0, 0.0f);
    float zeta_10 = clamp((5.0f * h0 * vk * pos_b0_h) / (ustar3 + 1.0e-12f), 0.0f, 6.0f);
    float n2_top = (nzo >= 3u) ? n2_r[1] : ((nzo >= 2u) ? n2_r[0] : 0.0f);
    float strat_damp = rsqrt(1.0f + 400.0f * max(n2_top, 0.0f));
    float h_wind_floor = h0 + ((ustar > 1.5e-3f) ? clamp((0.50f * ustar / max(f_abs[c], 2.5e-5f)) * rsqrt(1.0f + 1.5f * zeta_10) * strat_damp, 0.0f, 15.0f) : 0.0f);
    h_bl = clamp(max(h_bl, h_wind_floor), h0, h_col_safe[c]);
    h_bl_out[c] = h_bl;

    float inv_hbl = 1.0f / max(h_bl, 1.0f);
    float pos_b0 = pos_b0_h;
    bool is_conv_sfc = (b0 < -1.0e-11f);

    // Pass 2: KPP diffusivity, non-local fluxes, shear, tidal, and convective adjustment
    for (uint m = 0u; m < nzo - 1u; ++m) {
        uint midx = m * nc + c;
        float wic = wet_int_cf[midx];
        if (wic <= 0.5f) {
            kv_out[midx] = 0.0f;
            av_out[midx] = 0.0f;
            f_nl_t_out[midx] = 0.0f;
            f_nl_s_out[midx] = 0.0f;
            continue;
        }
        float sigma = z_int_m[m] * inv_hbl;
        float kv_kpp = 0.0f;
        float fnl_t = 0.0f;
        float fnl_s = 0.0f;
        if (sigma > 0.0f && sigma < 1.0f) {
            float one_m_s = 1.0f - sigma;
            float g_shape = sigma * one_m_s * one_m_s;
            float w_s_int = 0.0f;
            if (is_stab_sfc) {
                float zeta_mo = clamp((5.0f * z_int_m[m] * vk * pos_b0) / (ustar3 + 1.0e-12f), 0.0f, 4.0f);
                w_s_int = (vk * ustar) / (1.0f + zeta_mo);
            } else {
                float conv_scale = 16.0f * vk * sigma * neg_b0 * h_bl;
                w_s_int = vk * pow(ustar3 + conv_scale + 1.0e-12f, 1.0f / 3.0f);
            }
            kv_kpp = clamp(h_bl * w_s_int * g_shape, 0.0f, kv_max);
            if (is_conv_sfc) {
                float nlw = cs_nl * g_shape;
                fnl_t = -nlw * wt0;
                fnl_s = -nlw * ws0;
            }
        }

        float n2_m = n2_r[m];
        float ri_g = n2_m / (s2_r[m] + 1.0e-10f);
        float ri_rat = clamp(ri_g / sh_ri0, 0.0f, 1.0f);
        float omr2 = 1.0f - ri_rat * ri_rat;
        float pp_d = 1.0f + 5.0f * clamp(ri_g, 0.0f, 10.0f);
        float pp_nu0 = f_p4.z;
        float kv_shear = sh_nu0 * (omr2 * omr2 * omr2) + (pp_nu0 / (pp_d * pp_d));

        float kv_tide = clamp(kv_tide_num[midx] / max(n2_m, 1.0e-7f), 0.0f, tide_max);
        float kv_tot = kv_bg[m] + kv_tide + kv_kpp + kv_shear;
        // Float32 roundoff tolerance (-2e-5 kg/m^4 ~ -1e-3 K/10 m) prevents asymptotic -eps/61 locking
        if (drho_r[m] < -2.0e-5f) kv_tot = max(kv_tot, kappa_conv);

        kv_out[midx] = kv_tot;
        av_out[midx] = av_mom + kv_kpp + kv_shear;
        f_nl_t_out[midx] = fnl_t;
        f_nl_s_out[midx] = fnl_s;
    }
}

kernel void ogcm_pre_kpp_col(
    device const float* T_in        [[buffer(0)]],   // [nzo, nc]
    device const float* S_in        [[buffer(1)]],   // [nzo, nc]
    device const float* t_comp_in   [[buffer(2)]],   // [nzo, nc]
    device const float* s_comp_in   [[buffer(3)]],   // [nzo, nc]
    device const float* sfc_t_ml    [[buffer(4)]],   // [nc]
    device const float* sfc_m_ice   [[buffer(5)]],   // [nc]
    device const float* m_ice_prev  [[buffer(6)]],   // [nc]
    device const float* r_coast     [[buffer(7)]],   // [nc]
    device const float* q_calve     [[buffer(8)]],   // [nc]
    device const float* evap_cell   [[buffer(9)]],   // [nc]
    device const float* precip_cell [[buffer(10)]],  // [nc]
    device const float* sw_net_ocn  [[buffer(11)]],  // [nc]
    device const float* wet_cf      [[buffer(12)]],  // [nzo, nc]
    device const float* h_c_safe    [[buffer(13)]],  // [nzo, nc]
    device const float* dz_nom      [[buffer(14)]],  // [nzo]
    device const float* z_c         [[buffer(15)]],  // [nzo]
    device const float* frac_out_0  [[buffer(16)]],  // [nc]
    device const float* frac_sub    [[buffer(17)]],  // [nzo, nc]
    device float* T_out             [[buffer(18)]],  // [nzo, nc]
    device float* S_out             [[buffer(19)]],  // [nzo, nc]
    device float* t_comp_out        [[buffer(20)]],  // [nzo, nc]
    device float* s_comp_out        [[buffer(21)]],  // [nzo, nc]
    device float* rho_anom_out      [[buffer(22)]],  // [nzo, nc]
    device float* p_baroc_out       [[buffer(23)]],  // [nzo, nc]
    device float* sfc_flux3_out     [[buffer(24)]],  // [3, nc]: wt_sfc, ws_sfc, b0_sfc
    constant ulong4& u_dim          [[buffer(25)]],  // [nzo, nc, apply_sw, 0]
    constant float4& f_p0           [[buffer(26)]],  // [dt, rho_sw, cp_sw, gravity]
    constant float4& f_p1           [[buffer(27)]],  // [t_ref_eos, s_ref_psu, s_seaice_psu, eos_b0]
    constant float4& f_p2           [[buffer(28)]],  // [eos_a0, eos_at, eos_az, eos_as]
    device const float* dm_swe_ice  [[buffer(29)]],  // [nc] sfc.swe_seaice - ogcm.swe_seaice_prev
    uint c                          [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint apply_sw = uint(u_dim.z);
    if (c >= nc || nzo == 0u) return;

    float dt = f_p0.x;
    float rho_sw = f_p0.y;
    float cp_sw = f_p0.z;
    float gravity = f_p0.w;
    float t_ref = f_p1.x;
    float s_ref = f_p1.y;
    float s_ice = f_p1.z;
    float eos_b0 = f_p1.w;
    float eos_a0 = f_p2.x;
    float eos_at = f_p2.y;
    float eos_az = f_p2.z;
    float eos_as = f_p2.w;

    if (wet_cf[c] <= 0.5f) {
        for (uint k = 0u; k < nzo; ++k) {
            uint idx = k * nc + c;
            T_out[idx] = T_in[idx];
            S_out[idx] = S_in[idx];
            t_comp_out[idx] = t_comp_in[idx];
            s_comp_out[idx] = s_comp_in[idx];
            rho_anom_out[idx] = 0.0f;
            p_baroc_out[idx] = 0.0f;
        }
        sfc_flux3_out[c] = 0.0f;
        sfc_flux3_out[nc + c] = 0.0f;
        sfc_flux3_out[2u * nc + c] = 0.0f;
        return;
    }

    float t0_prev = T_in[c];
    float s0_prev = S_in[c];
    float h0 = h_c_safe[c];
    float t0_in = sfc_t_ml[c];

    // Distribute coastal river runoff over the upper 0-40 m plume, and dense winter sea-ice
    // brine rejection over the upper 0-50 m plume while keeping buoyant summer meltwater at Layer 0
    // (Nguyen et al., 2009; Duffy et al., 1999)
    float w_riv[64];
    float w_brine[64];
    float z_acc_r = 0.0f;
    float ov_sum_r = 0.0f;
    float ov_sum_b = 0.0f;
    uint kr_lim = 0u;
    for (uint kr = 0u; kr < nzo && kr < 64u; ++kr) {
        if (z_acc_r >= 50.0f) break;
        uint ridx = kr * nc + c;
        float wkr = wet_cf[ridx];
        if (wkr <= 0.5f) break;
        float hkr = h_c_safe[ridx];
        float z_top_kr = z_acc_r;
        z_acc_r += hkr;
        float ov = max(min(z_acc_r, 40.0f) - z_top_kr, 0.0f) * wkr;
        float ovb = max(min(z_acc_r, 50.0f) - z_top_kr, 0.0f) * wkr;
        w_riv[kr] = ov;
        w_brine[kr] = ovb;
        ov_sum_r += ov;
        ov_sum_b += ovb;
        kr_lim = kr + 1u;
    }
    if (ov_sum_r > 1.0e-6f) {
        float inv_ov = 1.0f / ov_sum_r;
        for (uint kr = 0u; kr < kr_lim; ++kr) w_riv[kr] *= inv_ov;
    } else {
        w_riv[0] = 1.0f;
        for (uint kr = 1u; kr < kr_lim; ++kr) w_riv[kr] = 0.0f;
        if (kr_lim == 0u) kr_lim = 1u;
    }
    if (ov_sum_b > 1.0e-6f) {
        float inv_ob = 1.0f / ov_sum_b;
        for (uint kr = 0u; kr < kr_lim; ++kr) w_brine[kr] *= inv_ob;
    } else {
        w_brine[0] = 1.0f;
        for (uint kr = 1u; kr < kr_lim; ++kr) w_brine[kr] = 0.0f;
    }

    float dm_ice = sfc_m_ice[c] - m_ice_prev[c];
    float dm_ice_frz = max(dm_ice, 0.0f);
    float dm_ice_mlt = min(dm_ice, 0.0f);
    float r_co = r_coast[c];
    float q_cv = q_calve[c];
    float q_to_dt = (apply_sw != 0u) ? ((dt / (cp_sw * rho_sw)) * max(sw_net_ocn[c], 0.0f)) : 0.0f;
    float p_cum = 0.0f;

    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        float wcf = wet_cf[idx];
        if (k > 0u && wcf <= 0.5f) {
            T_out[idx] = T_in[idx];
            S_out[idx] = S_in[idx];
            t_comp_out[idx] = t_comp_in[idx];
            s_comp_out[idx] = s_comp_in[idx];
            rho_anom_out[idx] = 0.0f;
            p_baroc_out[idx] = p_cum;
            continue;
        }
        float hk = h_c_safe[idx];
        float wr = (k < kr_lim) ? w_riv[k] : 0.0f;
        float wb = (k < kr_lim) ? w_brine[k] : 0.0f;
        float Tk_base = (k == 0u) ? t0_in : T_in[idx];
        float Sk_base = S_in[idx];
        float tck = t_comp_in[idx];
        float sck = s_comp_in[idx];

        float Tk = Tk_base;
        float Sk = Sk_base;
        if (wcf > 0.5f) {
            float dt_calv = -(dt * q_cv * wr) / (cp_sw * rho_sw * hk);
            float dc_eff = dt_calv + tck;
            Tk = Tk_base + dc_eff;
            tck = (fabs(Tk_base) >= fabs(dc_eff)) ? ((Tk_base - Tk) + dc_eff) : ((dc_eff - Tk) + Tk_base);

            float ds_k;
            if (k == 0u) {
                float fw0 = evap_cell[c] - precip_cell[c] - wr * r_co;
                ds_k = (s_ref * (fw0 * dt + dm_swe_ice[c]) + (s_ref - s_ice) * (wb * dm_ice_frz + dm_ice_mlt)) / (rho_sw * hk);
            } else {
                ds_k = (-s_ref * r_co * wr * dt + (s_ref - s_ice) * (wb * dm_ice_frz)) / (rho_sw * hk);
            }
            float ds_eff = ds_k + sck;
            Sk = Sk_base + ds_eff;
            sck = (fabs(Sk_base) >= fabs(ds_eff)) ? ((Sk_base - Sk) + ds_eff) : ((ds_eff - Sk) + Sk_base);
            if (Sk < 0.0f || Sk > 60.0f) {
                Sk = clamp(Sk, 0.0f, 60.0f);
                sck = 0.0f;
            }
        }

        if (apply_sw != 0u && wcf > 0.5f) {
            float dt_sw = (k == 0u) ? (-(q_to_dt * frac_out_0[c]) / hk) : ((q_to_dt * frac_sub[idx]) / hk);
            float d_eff = dt_sw + tck;
            float Tn = Tk + d_eff;
            tck = (fabs(Tk) >= fabs(d_eff)) ? ((Tk - Tn) + d_eff) : ((d_eff - Tn) + Tk);
            Tk = Tn;
        }

        T_out[idx] = Tk;
        S_out[idx] = Sk;
        t_comp_out[idx] = tck;
        s_comp_out[idx] = sck;

        float dTe = Tk - t_ref;
        float dSe = Sk - s_ref;
        float rho_a = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTe) * dTe + eos_az * z_c[k] + eos_as * dSe) * dTe + eos_b0 * dSe) * wcf;
        rho_anom_out[idx] = rho_a;

        float g_rdz = gravity * rho_a * dz_nom[k];
        p_cum += g_rdz;
        p_baroc_out[idx] = p_cum - 0.5f * g_rdz;

        if (k == 0u) {
            float inv_dt = 1.0f / max(dt, 1.0f);
            float wt = (Tk - t0_prev) * h0 * inv_dt;
            float ws = (Sk - s0_prev) * h0 * inv_dt;
            float dTp = t0_prev - t_ref;
            float dSp = s0_prev - s_ref;
            float rho0_p = rho_sw * (-(eos_a0 + (eos_at - 4.50e-8f * dTp) * dTp + eos_az * z_c[0] + eos_as * dSp) * dTp + eos_b0 * dSp);
            float b0 = -(gravity / rho_sw) * ((rho_a - rho0_p) * h0 * inv_dt);
            sfc_flux3_out[c] = wt;
            sfc_flux3_out[nc + c] = ws;
            sfc_flux3_out[2u * nc + c] = b0;
        }
    }
}

kernel void ogcm_gm_slope_psi_edge(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const float* inv_dc      [[buffer(2)]],   // [ne]
    device const float* w_vor_edge  [[buffer(3)]],   // [ne]
    device const float* rho_anom    [[buffer(4)]],   // [nzo, nc]
    device const float* dz_c_int    [[buffer(5)]],   // [nzo-1, nc]
    device const float* wet_int_cf  [[buffer(6)]],   // [nzo-1, nc]
    device const float* h_bl        [[buffer(7)]],   // [nc]
    device const float* h_e_safe    [[buffer(8)]],   // [nzo, ne]
    device const float* z_int_m     [[buffer(9)]],   // [nzo-1]
    device const float* wet_ef      [[buffer(10)]],  // [nzo, ne]
    device const float* wet_int_ef  [[buffer(11)]],  // [nzo-1, ne]
    device const float* gm_scale_e  [[buffer(12)]],  // [ne]
    device const float* fk_coef_e   [[buffer(13)]],  // [ne]
    device float* sx_int_out        [[buffer(14)]],  // [nzo-1, ne]
    device float* psi_int_out       [[buffer(15)]],  // [nzo-1, ne]
    device float* s2_edge_w_out     [[buffer(16)]],  // [nzo-1, ne] or [1]
    constant ulong4& u_dim          [[buffer(17)]],  // [nzo, nc, ne, flags]
    constant float4& f_p0           [[buffer(18)]],  // [kappa_gm, gm_slope_max, g_ov_rho, gm_slope_taper_c]
    device const float* T_in        [[buffer(19)]],  // [nzo, nc]
    device const float* z_c         [[buffer(20)]],  // [nzo]
    constant float4& f_p1           [[buffer(21)]],  // [rho_sw * eos_az, t_ref_eos, gm_slope_taper_d, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    if (nzo < 2u || gid >= (nzo - 1u) * ne) return;

    bool use_scale_gm = ((flags & 4u) != 0u);
    bool use_submeso  = ((flags & 2u) != 0u);
    bool use_redi     = ((flags & 1u) != 0u);

    float wie = wet_int_ef[gid];
    if (wie <= 0.0f) {
        sx_int_out[gid] = 0.0f;
        psi_int_out[gid] = 0.0f;
        if (use_redi) s2_edge_w_out[gid] = 0.0f;
        return;
    }

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint cell0 = uint(c0[e]);
    uint cell1 = uint(c1[e]);
    float idc = inv_dc[e];

    uint c0_k = k * nc + cell0;
    uint c1_k = k * nc + cell1;
    float rho_c0_k = rho_anom[c0_k];
    float rho_c1_k = rho_anom[c1_k];
    float rho_c0_n = rho_anom[c0_k + nc];
    float rho_c1_n = rho_anom[c1_k + nc];

    float drho_dx_cur  = ((rho_c1_k - rho_c0_k) * idc) * wet_ef[gid];
    float drho_dx_next = ((rho_c1_n - rho_c0_n) * idc) * wet_ef[gid + ne];
    // Local potential density vertical gradient at z_mid = 0.5*(z_c[k]+z_c[k+1])
    float rho_az_dz = f_p1.x * (z_c[k + 1u] - z_c[k]);
    float t_ref = f_p1.y;
    float tb0 = rho_az_dz * (0.5f * (T_in[c0_k] + T_in[c0_k + nc]) - t_ref);
    float tb1 = rho_az_dz * (0.5f * (T_in[c1_k] + T_in[c1_k + nc]) - t_ref);
    float dz0 = ((rho_c0_n - rho_c0_k + tb0) / dz_c_int[c0_k]) * wet_int_cf[c0_k];
    float dz1 = ((rho_c1_n - rho_c1_k + tb1) / dz_c_int[c1_k]) * wet_int_cf[c1_k];
    float drho_dz_e = 0.5f * (dz0 + dz1);
    float drho_dx_int = 0.5f * (drho_dx_cur + drho_dx_next);

    float hbl_e = max(0.5f * (h_bl[cell0] + h_bl[cell1]), 1.0f);
    float zk = z_int_m[k];
    float smax = f_p0.y;
    float s_unc = clamp(-drho_dx_int / max(drho_dz_e, 1.0e-5f), -1.0f, 1.0f) * wie;
    float s_c = f_p0.w;
    float s_d = max(f_p1.z, 1.0e-6f);
    float t_dm95 = 0.5f * (1.0f + tanh(clamp((s_c - fabs(s_unc)) / s_d, -15.0f, 15.0f)));
    float t_bl = clamp(zk / max(hbl_e, 35.0f), 0.0f, 1.0f);
    float t_redi = (t_bl * t_bl) * t_dm95;
    float sx = (t_redi * s_unc) * wie;
    float slope_gm = clamp(t_dm95 * s_unc, -smax, smax) * wie;
    float t_psi = clamp(zk / clamp(0.5f * hbl_e, 30.0f, 75.0f), 0.0f, 1.0f);
    float f_slope_gm = 0.65f + 0.80f * clamp(fabs(slope_gm) * (1.0f / 0.0020f), 0.0f, 1.0f);
    float kgm = (use_scale_gm ? (f_p0.x * gm_scale_e[e]) : f_p0.x) * f_slope_gm;
    float psi_k = kgm * (slope_gm * t_psi);

    if (use_submeso) {
        float inv_hbl_fk = 1.0f / max(hbl_e, 10.0f);
        float z_norm = zk * inv_hbl_fk;
        if (z_norm > 0.0f && z_norm < 1.0f) {
            float drho0 = ((rho_anom[cell1] - rho_anom[cell0]) * idc) * wet_ef[e];
            float db_dx_ml = -f_p0.z * drho0;
            float fk_c = fk_coef_e[e] * hbl_e * hbl_e;
            float xi = 2.0f * z_norm - 1.0f;
            float xi2 = xi * xi;
            float mu_fk = (1.0f - xi2) * (1.0f + (5.0f / 21.0f) * xi2);
            psi_k += clamp(fk_c * db_dx_ml * mu_fk, -2.5f, 2.5f) * wie;
        }
    }
    float psi_cap = 0.15f * min(h_e_safe[gid], h_e_safe[gid + ne]);
    psi_k = clamp(psi_k, -psi_cap, psi_cap) * wie;

    sx_int_out[gid] = sx;
    psi_int_out[gid] = psi_k;
    if (use_redi) s2_edge_w_out[gid] = (t_redi * s_unc * s_unc) * w_vor_edge[e] * wie;
}

kernel void ogcm_gm_apply_edge(
    device const float* u_star      [[buffer(0)]],   // [nzo, ne]
    device const float* u_bt_mean   [[buffer(1)]],   // [ne]
    device const float* u_star_baro [[buffer(2)]],   // [ne]
    device const float* h_e         [[buffer(3)]],   // [nzo, ne]
    device const float* h_e_safe    [[buffer(4)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(5)]],   // [nzo, ne]
    device const float* psi_int     [[buffer(6)]],   // [nzo-1, ne]
    device float* u_new_out         [[buffer(7)]],   // [nzo, ne]
    device float* h_u_edge_out      [[buffer(8)]],   // [nzo, ne]
    constant ulong4& u_dim          [[buffer(9)]],   // [nzo, ne, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint ne = uint(u_dim.y);
    if (gid >= nzo * ne) return;

    float wef = wet_ef[gid];
    if (wef <= 0.0f) {
        u_new_out[gid] = 0.0f;
        h_u_edge_out[gid] = 0.0f;
        return;
    }

    uint k = gid / ne;
    uint e = gid - k * ne;
    float du_bt = u_bt_mean[e] - u_star_baro[e];
    float u_n = clamp((u_star[gid] + du_bt) * wef, -4.0f, 4.0f);
    float psi_k = (k + 1u < nzo) ? psi_int[gid] : 0.0f;
    float psi_prev = (k > 0u) ? psi_int[gid - ne] : 0.0f;
    float u_gm = (-(psi_k - psi_prev) / h_e_safe[gid]) * wef;

    u_new_out[gid] = u_n;
    h_u_edge_out[gid] = h_e[gid] * ((u_n + u_gm) * wef);
}

// =========================================================================
// 23. Fused Student Subgrid Tile Reconstruction + Surface Microclimate + Update
// =========================================================================

kernel void crm_student_tile_update_col(
    device const float* atmos_rho   [[buffer(0)]],   // [nz, nc]
    device const float* stu_thm     [[buffer(1)]],   // [nz, nc]
    device const float* stu_qv      [[buffer(2)]],   // [nz, nc]
    device const float* stu_qc      [[buffer(3)]],   // [nz, nc]
    device const float* stu_qi      [[buffer(4)]],   // [nz, nc]
    device const float* stu_qp      [[buffer(5)]],   // [nz, nc]
    device const float* stu_fcld    [[buffer(6)]],   // [nz, nc]
    device const float* stu_u       [[buffer(7)]],   // [nz, nc]
    device const float* stu_v       [[buffer(8)]],   // [nz, nc]
    device const float* stu_1d      [[buffer(9)]],   // [6, nc]: rain, snow, f_prec, rho_0, dz_0, exner_0
    device const float* score_cld   [[buffer(10)]],  // [nc, n_sub] or [1]
    device const float* score_prec  [[buffer(11)]],  // [nc, n_sub] or [1]
    device const float* shf_tile    [[buffer(12)]],  // [nc, n_sub]
    device const float* evap_tile   [[buffer(13)]],  // [nc, n_sub]
    device const float* dthm_cp     [[buffer(14)]],  // [nc, n_sub] or [1]
    device const float* dqv_cp      [[buffer(15)]],  // [nc, n_sub] or [1]
    device const float* u_gust      [[buffer(16)]],  // [nc, n_sub] or [1]
    device float* crm_rho           [[buffer(17)]],  // [nz, nc, n_sub] (out)
    device float* crm_thm           [[buffer(18)]],  // [nz, nc, n_sub] (in/out)
    device float* crm_qn            [[buffer(19)]],  // [nz, nc, n_sub] (out)
    device float* crm_qp            [[buffer(20)]],  // [nz, nc, n_sub] (out)
    device float* crm_qv            [[buffer(21)]],  // [nz, nc, n_sub] (out)
    device float* crm_qc            [[buffer(22)]],  // [nz, nc, n_sub] (out)
    device float* crm_qi            [[buffer(23)]],  // [nz, nc, n_sub] (out)
    device float* crm_u             [[buffer(24)]],  // [nz, nc, n_sub] (in/out)
    device float* crm_v             [[buffer(25)]],  // [nz, nc, n_sub] (in/out)
    device float* rain_3d           [[buffer(26)]],  // [nc, n_sub] (out)
    // Full-SIMD warp-packed variant (`group_size = 32`, `c_per_tg = 32 / n_sub`) for power-of-2 `n_sub <= 32`
    // eliminates 75% idle SIMD lanes at `n_sub = 8` and replaces all 128 vertical barriers with `simd_shuffle_xor`!
    device float* snow_3d           [[buffer(27)]],  // [nc, n_sub] (out)
    constant ulong4& u_pack         [[buffer(28)]],  // [nz, nc, (ny<<16)|nx, (step_shift<<3)|(has_cp<<2)|(has_sp<<1)|has_sc]
    constant float4& f_p            [[buffer(29)]],  // [dt, cp_d, damp_anom, 0]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lid                        [[thread_position_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_pack.x);
    uint nc = uint(u_pack.y);
    uint ny_t = uint(u_pack.z >> 16u);
    uint nx_t = uint(u_pack.z & 0xFFFFu);
    uint n_sub = ny_t * nx_t;
    uint flags = uint(u_pack.w);
    uint has_sc = flags & 1u;
    uint has_sp = (flags >> 1u) & 1u;
    uint has_cp = (flags >> 2u) & 1u;
    uint step_shift = flags >> 3u;
    if (n_sub <= 1u || n_sub > 64u) return;

    bool use_simd_pack = (n_sub <= 32u) && ((32u % n_sub) == 0u);
    uint c_per_tg = use_simd_pack ? (32u / n_sub) : 1u;
    uint loc_c = use_simd_pack ? (lid / n_sub) : 0u;
    uint s = use_simd_pack ? (lid - loc_c * n_sub) : lid;
    uint c = tg_id * c_per_tg + loc_c;
    if (!use_simd_pack && (c >= nc || s >= n_sub)) return;
    bool active = (c < nc);
    uint c_s = active ? c : 0u;

    threadgroup float sm_a[64];
    threadgroup float sm_b[64];
    threadgroup float sm_c[64];
    threadgroup float sm_d[64];
    threadgroup float sm_red[4];

    float fn_sub = float(n_sub);
    float inv_nsub = 1.0f / fn_sub;
    uint shift = (c_s + step_shift) % n_sub;
    uint base_c = c_s * n_sub;
    float rfb_s = float((s + shift) % n_sub);
    float tb_s = (1.0f - rfb_s * inv_nsub) * 1.0e-4f;
    uint lane_base = simd_lane - s;

    // Parallel cloud rank across all n_sub tiles (warp-shuffle for pow2 <= 32, shared mem otherwise)
    float rank_cld_s = rfb_s;
    if (has_sc != 0u) {
        float ks = score_cld[base_c + s] + tb_s;
        if (use_simd_pack) {
            float r = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = simd_shuffle(ks, ushort(lane_base + j));
                if (kj > ks || (kj == ks && j < s)) r += 1.0f;
            }
            rank_cld_s = r;
        } else {
            sm_a[s] = ks;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = sm_a[j];
                if (kj > ks || (kj == ks && j < s)) r += 1.0f;
            }
            rank_cld_s = r;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Parallel precipitation subcolumn multipliers -> rain_3d, snow_3d (coalesced)
    float rain_c = stu_1d[c_s];
    float snow_c = stu_1d[nc + c_s];
    float f_p_eff = clamp(stu_1d[2u * nc + c_s], inv_nsub, 1.0f);
    float fp_n = f_p_eff * fn_sub;
    float rank_prec_s = rank_cld_s;
    if (has_sp != 0u) {
        float ks = score_prec[base_c + s] + tb_s;
        if (use_simd_pack) {
            float rp = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = simd_shuffle(ks, ushort(lane_base + j));
                if (kj > ks || (kj == ks && j < s)) rp += 1.0f;
            }
            rank_prec_s = rp;
        } else {
            sm_a[s] = ks;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rp = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = sm_a[j];
                if (kj > ks || (kj == ks && j < s)) rp += 1.0f;
            }
            rank_prec_s = rp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    float wp_s = clamp(fp_n - rank_prec_s, 0.0f, 1.0f);
    float inv_wp_mean;
    if (use_simd_pack) {
        float sw = wp_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) sw += simd_shuffle_xor(sw, ushort(off));
        inv_wp_mean = 1.0f / max(sw * inv_nsub, 1.0e-6f);
    } else {
        sm_a[s] = wp_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float sw = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) sw += sm_a[j];
            sm_red[0] = 1.0f / max(sw * inv_nsub, 1.0e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_wp_mean = sm_red[0];
    }
    float m_p_s = wp_s * inv_wp_mean;
    if (active) {
        rain_3d[base_c + s] = rain_c * m_p_s;
        snow_3d[base_c + s] = snow_c * m_p_s;
    }

    // Surface microclimate + cold-pool (k == 0) precomputation
    float dt = f_p.x;
    float cp_d = f_p.y;
    float damp = f_p.z;
    float dm_0 = max(stu_1d[3u * nc + c_s] * stu_1d[4u * nc + c_s], 1.0f);
    float ex_0 = max(stu_1d[5u * nc + c_s], 0.1f);
    float inv_cp_dm_ex = dt / (cp_d * dm_0 * ex_0);
    float inv_dm = dt / dm_0;

    float shf_s = shf_tile[base_c + s];
    float evap_s = evap_tile[base_c + s];
    float shf_mean, evap_mean;
    if (use_simd_pack) {
        float s_shf = shf_s, s_evap = evap_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) {
            s_shf  += simd_shuffle_xor(s_shf, ushort(off));
            s_evap += simd_shuffle_xor(s_evap, ushort(off));
        }
        shf_mean = s_shf * inv_nsub;
        evap_mean = s_evap * inv_nsub;
    } else {
        sm_a[s] = shf_s;
        sm_b[s] = evap_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float s_shf = 0.0f, s_evap = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                s_shf += sm_a[j];
                s_evap += sm_b[j];
            }
            sm_red[0] = s_shf * inv_nsub;
            sm_red[1] = s_evap * inv_nsub;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        shf_mean = sm_red[0];
        evap_mean = sm_red[1];
    }

    float dt_v_s;
    float dq_v_s;
    float dthm_cp_s = 0.0f;
    if (has_cp != 0u) {
        dthm_cp_s = dthm_cp[base_c + s];
        dt_v_s = clamp(dthm_cp_s, -8.0f, 8.0f);
        dq_v_s = clamp(dqv_cp[base_c + s], -6.0e-3f, 6.0e-3f);
    } else {
        dt_v_s = clamp((shf_s - shf_mean) * inv_cp_dm_ex, -3.0f, 3.0f);
        dq_v_s = clamp((evap_s - evap_mean) * inv_dm, -2.0e-3f, 2.0e-3f);
    }
    float dt_v_mean, dq_v_mean;
    if (use_simd_pack) {
        float s_dt = dt_v_s, s_dq = dq_v_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) {
            s_dt += simd_shuffle_xor(s_dt, ushort(off));
            s_dq += simd_shuffle_xor(s_dq, ushort(off));
        }
        dt_v_mean = s_dt * inv_nsub;
        dq_v_mean = s_dq * inv_nsub;
    } else {
        sm_a[s] = dt_v_s;
        sm_b[s] = dq_v_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float s_dt = 0.0f, s_dq = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                s_dt += sm_a[j];
                s_dq += sm_b[j];
            }
            sm_red[0] = s_dt * inv_nsub;
            sm_red[1] = s_dq * inv_nsub;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dt_v_mean = sm_red[0];
        dq_v_mean = sm_red[1];
    }
    float dthm_anom_s = dt_v_s - dt_v_mean;
    float dqv_anom_s = dq_v_s - dq_v_mean;

    float qv_0_c = stu_qv[c_s];
    float qv_cand_s = max(qv_0_c + dqv_anom_s, 0.0f);
    float qv_scale_0;
    if (use_simd_pack) {
        float s_qvc = qv_cand_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) s_qvc += simd_shuffle_xor(s_qvc, ushort(off));
        float qcm = s_qvc * inv_nsub;
        qv_scale_0 = (qcm > 1.0e-10f) ? (qv_0_c / max(qcm, 1.0e-10f)) : -1.0f;
    } else {
        sm_a[s] = qv_cand_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float s_qvc = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) s_qvc += sm_a[j];
            float qcm = s_qvc * inv_nsub;
            sm_red[0] = (qcm > 1.0e-10f) ? (qv_0_c / max(qcm, 1.0e-10f)) : -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qv_scale_0 = sm_red[0];
    }
    float qv_0_mc_s = (qv_scale_0 >= 0.0f) ? (qv_cand_s * qv_scale_0) : qv_0_c;

    // Cold-pool radial density-current outflow at k == 0
    float u_cp_anom_s = 0.0f;
    float v_cp_anom_s = 0.0f;
    if (has_cp != 0u) {
        uint iy = s / nx_t;
        uint ix = s - iy * nx_t;
        float gx = 0.0f;
        float gy = 0.0f;
        if (use_simd_pack) {
            if (nx_t > 1u) {
                uint ixp = (ix + 1u < nx_t) ? (ix + 1u) : 0u;
                uint ixm = (ix > 0u) ? (ix - 1u) : (nx_t - 1u);
                gx = 0.5f * (
                    simd_shuffle(dthm_cp_s, ushort(lane_base + iy * nx_t + ixp))
                    - simd_shuffle(dthm_cp_s, ushort(lane_base + iy * nx_t + ixm))
                );
            }
            if (ny_t > 1u) {
                uint iyp = (iy + 1u < ny_t) ? (iy + 1u) : 0u;
                uint iym = (iy > 0u) ? (iy - 1u) : (ny_t - 1u);
                gy = 0.5f * (
                    simd_shuffle(dthm_cp_s, ushort(lane_base + iyp * nx_t + ix))
                    - simd_shuffle(dthm_cp_s, ushort(lane_base + iym * nx_t + ix))
                );
            }
        } else {
            sm_d[s] = dthm_cp_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (nx_t > 1u) {
                uint ixp = (ix + 1u < nx_t) ? (ix + 1u) : 0u;
                uint ixm = (ix > 0u) ? (ix - 1u) : (nx_t - 1u);
                gx = 0.5f * (sm_d[iy * nx_t + ixp] - sm_d[iy * nx_t + ixm]);
            }
            if (ny_t > 1u) {
                uint iyp = (iy + 1u < ny_t) ? (iy + 1u) : 0u;
                uint iym = (iy > 0u) ? (iy - 1u) : (ny_t - 1u);
                gy = 0.5f * (sm_d[iyp * nx_t + ix] - sm_d[iym * nx_t + ix]);
            }
        }
        float gn = sqrt(gx * gx + gy * gy);
        float ang = (6.28318530718f * inv_nsub) * float(s + shift);
        float ex = (gn > 1.0e-4f) ? (gx / max(gn, 1.0e-4f)) : cos(ang);
        float ey = (gn > 1.0e-4f) ? (gy / max(gn, 1.0e-4f)) : sin(ang);
        float ug = u_gust[base_c + s];
        float ur_s = ug * ex;
        float vr_s = ug * ey;
        float ur_mean, vr_mean, eke_tgt, eke_scale;
        if (use_simd_pack) {
            float s_ur = ur_s, s_vr = vr_s, s_ug2 = ug * ug;
            for (uint off = 1u; off < n_sub; off <<= 1u) {
                s_ur  += simd_shuffle_xor(s_ur, ushort(off));
                s_vr  += simd_shuffle_xor(s_vr, ushort(off));
                s_ug2 += simd_shuffle_xor(s_ug2, ushort(off));
            }
            ur_mean = s_ur * inv_nsub;
            vr_mean = s_vr * inv_nsub;
            eke_tgt = s_ug2 * inv_nsub;
            float up_s = ur_s - ur_mean;
            float vp_s = vr_s - vr_mean;
            float s_eke = up_s * up_s + vp_s * vp_s;
            for (uint off = 1u; off < n_sub; off <<= 1u) s_eke += simd_shuffle_xor(s_eke, ushort(off));
            float eke_cur = s_eke * inv_nsub;
            eke_scale = (eke_cur > 1.0e-8f) ? min(sqrt(eke_tgt / max(eke_cur, 1.0e-8f)), 2.0f) : 0.0f;
            u_cp_anom_s = up_s * eke_scale;
            v_cp_anom_s = vp_s * eke_scale;
        } else {
            sm_a[s] = ur_s;
            sm_b[s] = vr_s;
            sm_c[s] = ug * ug;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0u) {
                float s_ur = 0.0f, s_vr = 0.0f, s_ug2 = 0.0f;
                for (uint j = 0u; j < n_sub; ++j) {
                    s_ur += sm_a[j];
                    s_vr += sm_b[j];
                    s_ug2 += sm_c[j];
                }
                sm_red[0] = s_ur * inv_nsub;
                sm_red[1] = s_vr * inv_nsub;
                sm_red[2] = s_ug2 * inv_nsub;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float up_s = ur_s - sm_red[0];
            float vp_s = vr_s - sm_red[1];
            float eke_tgt_l = sm_red[2];
            sm_a[s] = up_s * up_s + vp_s * vp_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0u) {
                float s_eke = 0.0f;
                for (uint j = 0u; j < n_sub; ++j) s_eke += sm_a[j];
                float eke_cur = s_eke * inv_nsub;
                sm_red[3] = (eke_cur > 1.0e-8f) ? min(sqrt(eke_tgt_l / max(eke_cur, 1.0e-8f)), 2.0f) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            u_cp_anom_s = up_s * sm_red[3];
            v_cp_anom_s = vp_s * sm_red[3];
        }
    }

    // Vertical column update (k = 0..nz-1): 100% coalesced + ZERO barriers for pow2 n_sub <= 32!
    for (uint k = 0u; k < nz; ++k) {
        uint kc = k * nc + c_s;
        uint idx = kc * n_sub + s;
        float rho_c = atmos_rho[kc];
        float thm_c = stu_thm[kc];
        float qv_c  = stu_qv[kc];
        float qc_c  = stu_qc[kc];
        float qi_c  = stu_qi[kc];
        float qp_c  = stu_qp[kc];
        float u_c   = stu_u[kc];
        float v_c   = stu_v[kc];
        float fc_phys = max(stu_fcld[kc], (qc_c + qi_c) / 0.006f);
        float fc_n  = clamp(fc_phys, inv_nsub, 1.0f) * fn_sub;

        float thm_old = crm_thm[idx];
        float u_old   = crm_u[idx];
        float v_old   = crm_v[idx];
        float rt_k = rho_c * thm_c;
        uint band_k = (rt_k > 264.4f) ? 0u : ((rt_k >= 193.8f) ? 1u : 2u);
        uint h_ov = (c_s * 1103515245u) ^ (band_k * 2654435761u) ^ (step_shift * 1013904223u);
        h_ov = (h_ov ^ (h_ov >> 16u)) * 668265263u;
        uint reg_shift = (band_k == 0u) ? 0u : ((h_ov >> 16u) % n_sub);
        float rank_k  = float((uint(rank_cld_s + 0.5f) + reg_shift) % n_sub);
        float wc_s    = clamp(fc_n - rank_k, 0.0f, 1.0f);
        float m_thm, m_u, m_v, inv_wc;
        if (use_simd_pack) {
            float s_thm = thm_old, s_u = u_old, s_v = v_old, s_wc = wc_s;
            for (uint off = 1u; off < n_sub; off <<= 1u) {
                s_thm += simd_shuffle_xor(s_thm, ushort(off));
                s_u   += simd_shuffle_xor(s_u, ushort(off));
                s_v   += simd_shuffle_xor(s_v, ushort(off));
                s_wc  += simd_shuffle_xor(s_wc, ushort(off));
            }
            m_thm = s_thm * inv_nsub;
            m_u   = s_u * inv_nsub;
            m_v   = s_v * inv_nsub;
            inv_wc = 1.0f / max(s_wc * inv_nsub, 1.0e-6f);
        } else {
            sm_a[s] = thm_old;
            sm_b[s] = u_old;
            sm_c[s] = v_old;
            sm_d[s] = wc_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0u) {
                float s_thm = 0.0f, s_u = 0.0f, s_v = 0.0f, s_wc = 0.0f;
                for (uint j = 0u; j < n_sub; ++j) {
                    s_thm += sm_a[j];
                    s_u   += sm_b[j];
                    s_v   += sm_c[j];
                    s_wc  += sm_d[j];
                }
                sm_red[0] = s_thm * inv_nsub;
                sm_red[1] = s_u * inv_nsub;
                sm_red[2] = s_v * inv_nsub;
                sm_red[3] = 1.0f / max(s_wc * inv_nsub, 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            m_thm = sm_red[0];
            m_u   = sm_red[1];
            m_v   = sm_red[2];
            inv_wc = sm_red[3];
        }

        float m_c = (qc_c + qi_c > 6.25e-9f) ? (wc_s * inv_wc) : 1.0f;
        float qc_s = qc_c * m_c;
        float qi_s = qi_c * m_c;
        float qp_s = qp_c * m_p_s;
        float thm_s = thm_c + damp * (thm_old - m_thm);
        float qv_s = qv_c;
        float u_s = u_c + damp * (u_old - m_u);
        float v_s = v_c + damp * (v_old - m_v);
        if (k == 0u) {
            thm_s = thm_c + dthm_anom_s;
            qv_s = qv_0_mc_s;
            if (has_cp != 0u) {
                u_s = u_c + u_cp_anom_s;
                v_s = v_c + v_cp_anom_s;
            }
        }
        if (active) {
            crm_rho[idx] = rho_c;
            crm_thm[idx] = thm_s;
            crm_qv[idx]  = qv_s;
            crm_qc[idx]  = qc_s;
            crm_qi[idx]  = qi_s;
            crm_qp[idx]  = qp_s;
            crm_qn[idx]  = qv_s + qc_s + qi_s;
            crm_u[idx]   = u_s;
            crm_v[idx]   = v_s;
        }
    }
}

kernel void crm_student_tile_fast_nonrad_col(
    device const float* atmos_rho   [[buffer(0)]],   // [nz, nc]
    device const float* stu_thm     [[buffer(1)]],   // [nz, nc]
    device const float* stu_qv      [[buffer(2)]],   // [nz, nc]
    device const float* stu_qc      [[buffer(3)]],   // [nz, nc]
    device const float* stu_qi      [[buffer(4)]],   // [nz, nc]
    device const float* stu_qp      [[buffer(5)]],   // [nz, nc]
    device const float* stu_fcld    [[buffer(6)]],   // [nz, nc]
    device const float* z_c         [[buffer(7)]],   // [nz, nc]
    device const float* stu_1d      [[buffer(8)]],   // [9, nc]: rain, snow, f_prec, rho_0, dz_0, exner_0, buoy, stu_u0, stu_v0
    device const float* score_cld   [[buffer(9)]],   // [nc, n_sub] or [1]
    device const float* score_prec  [[buffer(10)]],  // [nc, n_sub] or [1]
    device const float* shf_tile    [[buffer(11)]],  // [nc, n_sub]
    device const float* evap_tile   [[buffer(12)]],  // [nc, n_sub]
    device const float* cp_tile3    [[buffer(13)]],  // [3, nc, n_sub] (dthm_cp, dqv_cp, u_gust) or [1]
    device float* crm_rho0          [[buffer(14)]],  // [nc, n_sub] (out, k==0)
    device float* crm_thm0          [[buffer(15)]],  // [nc, n_sub] (out, k==0)
    device float* crm_qn0           [[buffer(16)]],  // [nc, n_sub] (out, k==0)
    device float* crm_qp0           [[buffer(17)]],  // [nc, n_sub] (out, k==0)
    device float* crm_qv0           [[buffer(18)]],  // [nc, n_sub] (out, k==0)
    device float* crm_qc0           [[buffer(19)]],  // [nc, n_sub] (out, k==0)
    device float* crm_qi0           [[buffer(20)]],  // [nc, n_sub] (out, k==0)
    device float* crm_u0            [[buffer(21)]],  // [nc, n_sub] (in/out, k==0)
    device float* crm_v0            [[buffer(22)]],  // [nc, n_sub] (in/out, k==0)
    device float* rain_3d           [[buffer(23)]],  // [nc, n_sub] (out when only_means==0)
    device float* snow_3d           [[buffer(24)]],  // [nc, n_sub] (out when only_means==0)
    device float* qn_mean_out       [[buffer(25)]],  // [nc, n_sub] (out: mean over k of q_n)
    device float* w_mean_io         [[buffer(26)]],  // [nc, n_sub] (in/out: mean over k of w AR(1))
    constant ulong4& u_pack         [[buffer(27)]],  // [nz, nc, (ny<<24)|(nx<<16)|nz_w, (step_shift<<4)|(only_means<<3)|(has_cp<<2)|(has_sp<<1)|has_sc]
    constant float4& f_p0           [[buffer(28)]],  // [dt, cp_d, damp_anom, a_w]
    constant float4& f_p1           [[buffer(29)]],  // [float(nz_w), 0, 0, 0]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lid                        [[thread_position_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    uint nz = uint(u_pack.x);
    uint nc = uint(u_pack.y);
    uint ny_t = uint(u_pack.z >> 24u);
    uint nx_t = uint((u_pack.z >> 16u) & 0xFFu);
    uint nz_w = uint(u_pack.z & 0xFFFFu);
    uint n_sub = ny_t * nx_t;
    uint flags = uint(u_pack.w);
    uint has_sc = flags & 1u;
    uint has_sp = (flags >> 1u) & 1u;
    uint has_cp = (flags >> 2u) & 1u;
    uint only_means = (flags >> 3u) & 1u;
    uint step_shift = flags >> 4u;
    if (n_sub <= 1u || n_sub > 64u || nz == 0u || nc == 0u) return;

    bool use_simd_pack = (n_sub <= 32u) && ((32u % n_sub) == 0u);
    uint c_per_tg = use_simd_pack ? (32u / n_sub) : 1u;
    uint loc_c = use_simd_pack ? (lid / n_sub) : 0u;
    uint s = use_simd_pack ? (lid - loc_c * n_sub) : lid;
    uint c = tg_id * c_per_tg + loc_c;
    if (!use_simd_pack && (c >= nc || s >= n_sub)) return;
    bool active = (c < nc);
    uint c_s = active ? c : 0u;

    threadgroup float sm_a[64];
    threadgroup float sm_b[64];
    threadgroup float sm_c[64];
    threadgroup float sm_d[128];
    threadgroup float sm_red[4];

    float fn_sub = float(n_sub);
    float inv_nsub = 1.0f / fn_sub;
    uint shift = (c_s + step_shift) % n_sub;
    uint nc_sub = nc * n_sub;
    uint base_c = c_s * n_sub;
    float rfb_s = float((s + shift) % n_sub);
    float tb_s = (1.0f - rfb_s * inv_nsub) * 1.0e-4f;
    uint lane_base = simd_lane - s;

    float rank_cld_s = rfb_s;
    if (has_sc != 0u) {
        float ks = score_cld[base_c + s] + tb_s;
        if (use_simd_pack) {
            float r = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = simd_shuffle(ks, ushort(lane_base + j));
                if (kj > ks || (kj == ks && j < s)) r += 1.0f;
            }
            rank_cld_s = r;
        } else {
            sm_a[s] = ks;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = sm_a[j];
                if (kj > ks || (kj == ks && j < s)) r += 1.0f;
            }
            rank_cld_s = r;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float rain_c = stu_1d[c_s];
    float snow_c = stu_1d[nc + c_s];
    float f_p_eff = clamp(stu_1d[2u * nc + c_s], inv_nsub, 1.0f);
    float fp_n = f_p_eff * fn_sub;
    float rank_prec_s = rank_cld_s;
    if (has_sp != 0u) {
        float ks = score_prec[base_c + s] + tb_s;
        if (use_simd_pack) {
            float rp = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = simd_shuffle(ks, ushort(lane_base + j));
                if (kj > ks || (kj == ks && j < s)) rp += 1.0f;
            }
            rank_prec_s = rp;
        } else {
            sm_a[s] = ks;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rp = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                float kj = sm_a[j];
                if (kj > ks || (kj == ks && j < s)) rp += 1.0f;
            }
            rank_prec_s = rp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    float wp_s = clamp(fp_n - rank_prec_s, 0.0f, 1.0f);
    float inv_wp_mean;
    if (use_simd_pack) {
        float sw = wp_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) sw += simd_shuffle_xor(sw, ushort(off));
        inv_wp_mean = 1.0f / max(sw * inv_nsub, 1.0e-6f);
    } else {
        sm_a[s] = wp_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float sw = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) sw += sm_a[j];
            sm_red[0] = 1.0f / max(sw * inv_nsub, 1.0e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_wp_mean = sm_red[0];
    }
    float m_p_s = wp_s * inv_wp_mean;
    float rain_s = rain_c * m_p_s;
    float snow_s = snow_c * m_p_s;
    if (active && only_means == 0u) {
        rain_3d[base_c + s] = rain_s;
        snow_3d[base_c + s] = snow_s;
    }

    float dt = f_p0.x;
    float cp_d = f_p0.y;
    float damp = f_p0.z;
    float a_w = f_p0.w;
    float one_m_aw = 1.0f - a_w;
    float dm_0 = max(stu_1d[3u * nc + c_s] * stu_1d[4u * nc + c_s], 1.0f);
    float ex_0 = max(stu_1d[5u * nc + c_s], 0.1f);
    float inv_cp_dm_ex = dt / (cp_d * dm_0 * ex_0);
    float inv_dm = dt / dm_0;

    float shf_s = shf_tile[base_c + s];
    float evap_s = evap_tile[base_c + s];
    float shf_mean, evap_mean;
    if (use_simd_pack) {
        float s_shf = shf_s, s_evap = evap_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) {
            s_shf  += simd_shuffle_xor(s_shf, ushort(off));
            s_evap += simd_shuffle_xor(s_evap, ushort(off));
        }
        shf_mean = s_shf * inv_nsub;
        evap_mean = s_evap * inv_nsub;
    } else {
        sm_a[s] = shf_s;
        sm_b[s] = evap_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float s_shf = 0.0f, s_evap = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                s_shf += sm_a[j];
                s_evap += sm_b[j];
            }
            sm_red[0] = s_shf * inv_nsub;
            sm_red[1] = s_evap * inv_nsub;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        shf_mean = sm_red[0];
        evap_mean = sm_red[1];
    }

    float dt_v_s;
    float dq_v_s;
    float dthm_cp_s = 0.0f;
    if (has_cp != 0u) {
        dthm_cp_s = cp_tile3[base_c + s];
        dt_v_s = clamp(dthm_cp_s, -8.0f, 8.0f);
        dq_v_s = clamp(cp_tile3[nc_sub + base_c + s], -6.0e-3f, 6.0e-3f);
    } else {
        dt_v_s = clamp((shf_s - shf_mean) * inv_cp_dm_ex, -3.0f, 3.0f);
        dq_v_s = clamp((evap_s - evap_mean) * inv_dm, -2.0e-3f, 2.0e-3f);
    }
    float dt_v_mean, dq_v_mean;
    if (use_simd_pack) {
        float s_dt = dt_v_s, s_dq = dq_v_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) {
            s_dt += simd_shuffle_xor(s_dt, ushort(off));
            s_dq += simd_shuffle_xor(s_dq, ushort(off));
        }
        dt_v_mean = s_dt * inv_nsub;
        dq_v_mean = s_dq * inv_nsub;
    } else {
        sm_a[s] = dt_v_s;
        sm_b[s] = dq_v_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float s_dt = 0.0f, s_dq = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                s_dt += sm_a[j];
                s_dq += sm_b[j];
            }
            sm_red[0] = s_dt * inv_nsub;
            sm_red[1] = s_dq * inv_nsub;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dt_v_mean = sm_red[0];
        dq_v_mean = sm_red[1];
    }
    float dthm_anom_s = dt_v_s - dt_v_mean;
    float dqv_anom_s = dq_v_s - dq_v_mean;

    float qv_0_c = stu_qv[c_s];
    float qv_cand_s = max(qv_0_c + dqv_anom_s, 0.0f);
    float qv_scale_0;
    if (use_simd_pack) {
        float s_qvc = qv_cand_s;
        for (uint off = 1u; off < n_sub; off <<= 1u) s_qvc += simd_shuffle_xor(s_qvc, ushort(off));
        float qcm = s_qvc * inv_nsub;
        qv_scale_0 = (qcm > 1.0e-10f) ? (qv_0_c / max(qcm, 1.0e-10f)) : -1.0f;
    } else {
        sm_a[s] = qv_cand_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s == 0u) {
            float s_qvc = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) s_qvc += sm_a[j];
            float qcm = s_qvc * inv_nsub;
            sm_red[0] = (qcm > 1.0e-10f) ? (qv_0_c / max(qcm, 1.0e-10f)) : -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qv_scale_0 = sm_red[0];
    }
    float qv_0_mc_s = (qv_scale_0 >= 0.0f) ? (qv_cand_s * qv_scale_0) : qv_0_c;

    float u_cp_anom_s = 0.0f;
    float v_cp_anom_s = 0.0f;
    if (only_means == 0u && has_cp != 0u) {
        uint iy = s / nx_t;
        uint ix = s - iy * nx_t;
        float gx = 0.0f;
        float gy = 0.0f;
        if (use_simd_pack) {
            if (nx_t > 1u) {
                uint ixp = (ix + 1u < nx_t) ? (ix + 1u) : 0u;
                uint ixm = (ix > 0u) ? (ix - 1u) : (nx_t - 1u);
                gx = 0.5f * (
                    simd_shuffle(dthm_cp_s, ushort(lane_base + iy * nx_t + ixp))
                    - simd_shuffle(dthm_cp_s, ushort(lane_base + iy * nx_t + ixm))
                );
            }
            if (ny_t > 1u) {
                uint iyp = (iy + 1u < ny_t) ? (iy + 1u) : 0u;
                uint iym = (iy > 0u) ? (iy - 1u) : (ny_t - 1u);
                gy = 0.5f * (
                    simd_shuffle(dthm_cp_s, ushort(lane_base + iyp * nx_t + ix))
                    - simd_shuffle(dthm_cp_s, ushort(lane_base + iym * nx_t + ix))
                );
            }
        } else {
            sm_d[s] = dthm_cp_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (nx_t > 1u) {
                uint ixp = (ix + 1u < nx_t) ? (ix + 1u) : 0u;
                uint ixm = (ix > 0u) ? (ix - 1u) : (nx_t - 1u);
                gx = 0.5f * (sm_d[iy * nx_t + ixp] - sm_d[iy * nx_t + ixm]);
            }
            if (ny_t > 1u) {
                uint iyp = (iy + 1u < ny_t) ? (iy + 1u) : 0u;
                uint iym = (iy > 0u) ? (iy - 1u) : (ny_t - 1u);
                gy = 0.5f * (sm_d[iyp * nx_t + ix] - sm_d[iym * nx_t + ix]);
            }
        }
        float gn = sqrt(gx * gx + gy * gy);
        float ang = (6.28318530718f * inv_nsub) * float(s + shift);
        float ex = (gn > 1.0e-4f) ? (gx / max(gn, 1.0e-4f)) : cos(ang);
        float ey = (gn > 1.0e-4f) ? (gy / max(gn, 1.0e-4f)) : sin(ang);
        float ug = cp_tile3[2u * nc_sub + base_c + s];
        float ur_s = ug * ex;
        float vr_s = ug * ey;
        float ur_mean, vr_mean, eke_tgt, eke_scale;
        if (use_simd_pack) {
            float s_ur = ur_s, s_vr = vr_s, s_ug2 = ug * ug;
            for (uint off = 1u; off < n_sub; off <<= 1u) {
                s_ur  += simd_shuffle_xor(s_ur, ushort(off));
                s_vr  += simd_shuffle_xor(s_vr, ushort(off));
                s_ug2 += simd_shuffle_xor(s_ug2, ushort(off));
            }
            ur_mean = s_ur * inv_nsub;
            vr_mean = s_vr * inv_nsub;
            eke_tgt = s_ug2 * inv_nsub;
            float up_s = ur_s - ur_mean;
            float vp_s = vr_s - vr_mean;
            float s_eke = up_s * up_s + vp_s * vp_s;
            for (uint off = 1u; off < n_sub; off <<= 1u) s_eke += simd_shuffle_xor(s_eke, ushort(off));
            float eke_cur = s_eke * inv_nsub;
            eke_scale = (eke_cur > 1.0e-8f) ? min(sqrt(eke_tgt / max(eke_cur, 1.0e-8f)), 2.0f) : 0.0f;
            u_cp_anom_s = up_s * eke_scale;
            v_cp_anom_s = vp_s * eke_scale;
        } else {
            sm_a[s] = ur_s;
            sm_b[s] = vr_s;
            sm_c[s] = ug * ug;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0u) {
                float s_ur = 0.0f, s_vr = 0.0f, s_ug2 = 0.0f;
                for (uint j = 0u; j < n_sub; ++j) {
                    s_ur += sm_a[j];
                    s_vr += sm_b[j];
                    s_ug2 += sm_c[j];
                }
                sm_red[0] = s_ur * inv_nsub;
                sm_red[1] = s_vr * inv_nsub;
                sm_red[2] = s_ug2 * inv_nsub;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float up_s = ur_s - sm_red[0];
            float vp_s = vr_s - sm_red[1];
            float eke_tgt_l = sm_red[2];
            sm_a[s] = up_s * up_s + vp_s * vp_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0u) {
                float s_eke = 0.0f;
                for (uint j = 0u; j < n_sub; ++j) s_eke += sm_a[j];
                float eke_cur = s_eke * inv_nsub;
                sm_red[3] = (eke_cur > 1.0e-8f) ? min(sqrt(eke_tgt_l / max(eke_cur, 1.0e-8f)), 2.0f) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            u_cp_anom_s = up_s * sm_red[3];
            v_cp_anom_s = vp_s * sm_red[3];
        }
    }

    float qn_sum = 0.0f;
    float w_tgt_sum = 0.0f;
    float w_anom_prev = 0.0f;
    float p_mmd = max(rain_s + snow_s, 0.0f) * 86400.0f;
    float buoy_pos = max(stu_1d[6u * nc + c_s], 0.0f);
    float w_star = (buoy_pos > 0.0f) ? pow(1000.0f * buoy_pos, 1.0f / 3.0f) : 0.0f;
    float w_b_fac = 0.40f + 0.88f * clamp(w_star / 1.5f, 0.0f, 1.8f);
    float p_ex = max(p_mmd - 1.8f, 0.0f);
    float w_scale = clamp(1.10f * sqrt(p_ex) * w_b_fac + 3.1f * w_star, 0.0f, 18.0f);
    float z0 = z_c[c_s];

    for (uint k = 0u; k < nz; ++k) {
        uint kc = k * nc + c_s;
        float rho_c = atmos_rho[kc];
        float thm_c = stu_thm[kc];
        float qv_c  = stu_qv[kc];
        float qc_c  = stu_qc[kc];
        float qi_c  = stu_qi[kc];
        float qp_c  = stu_qp[kc];
        float fc_phys = max(stu_fcld[kc], (qc_c + qi_c) / 0.006f);
        float fc_n = clamp(fc_phys, inv_nsub, 1.0f) * fn_sub;

        float rt_k = rho_c * thm_c;
        uint band_k = (rt_k > 264.4f) ? 0u : ((rt_k >= 193.8f) ? 1u : 2u);
        uint h_ov = (c_s * 1103515245u) ^ (band_k * 2654435761u) ^ (step_shift * 1013904223u);
        h_ov = (h_ov ^ (h_ov >> 16u)) * 668265263u;
        uint reg_shift = (band_k == 0u) ? 0u : ((h_ov >> 16u) % n_sub);
        float rank_k = float((uint(rank_cld_s + 0.5f) + reg_shift) % n_sub);
        float wc_s = clamp(fc_n - rank_k, 0.0f, 1.0f);

        float inv_wc;
        if (use_simd_pack) {
            float s_wc = wc_s;
            for (uint off = 1u; off < n_sub; off <<= 1u) s_wc += simd_shuffle_xor(s_wc, ushort(off));
            inv_wc = 1.0f / max(s_wc * inv_nsub, 1.0e-6f);
        } else {
            sm_a[s] = wc_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s_wc = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) s_wc += sm_a[j];
            inv_wc = 1.0f / max(s_wc * inv_nsub, 1.0e-6f);
        }

        float m_c = (qc_c + qi_c > 6.25e-9f) ? (wc_s * inv_wc) : 1.0f;
        float qc_s = qc_c * m_c;
        float qi_s = qi_c * m_c;
        float qp_s = qp_c * m_p_s;
        float qv_s = (k == 0u) ? qv_0_mc_s : qv_c;
        float qn_s = qv_s + qc_s + qi_s;
        qn_sum += qn_s;

        if (k == 0u && only_means == 0u) {
            float u_c = stu_1d[7u * nc + c_s];
            float v_c = stu_1d[8u * nc + c_s];
            float u_s, v_s;
            if (has_cp != 0u) {
                u_s = u_c + u_cp_anom_s;
                v_s = v_c + v_cp_anom_s;
            } else {
                float u_old = crm_u0[base_c + s];
                float v_old = crm_v0[base_c + s];
                float m_u, m_v;
                if (use_simd_pack) {
                    float s_u = u_old, s_v = v_old;
                    for (uint off = 1u; off < n_sub; off <<= 1u) {
                        s_u += simd_shuffle_xor(s_u, ushort(off));
                        s_v += simd_shuffle_xor(s_v, ushort(off));
                    }
                    m_u = s_u * inv_nsub;
                    m_v = s_v * inv_nsub;
                } else {
                    sm_b[s] = u_old;
                    sm_c[s] = v_old;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float s_u = 0.0f, s_v = 0.0f;
                    for (uint j = 0u; j < n_sub; ++j) {
                        s_u += sm_b[j];
                        s_v += sm_c[j];
                    }
                    m_u = s_u * inv_nsub;
                    m_v = s_v * inv_nsub;
                }
                u_s = u_c + damp * (u_old - m_u);
                v_s = v_c + damp * (v_old - m_v);
            }
            if (active) {
                crm_rho0[base_c + s] = rho_c;
                crm_thm0[base_c + s] = thm_c + dthm_anom_s;
                crm_qn0[base_c + s]  = qn_s;
                crm_qp0[base_c + s]  = qp_s;
                crm_qv0[base_c + s]  = qv_s;
                crm_qc0[base_c + s]  = qc_s;
                crm_qi0[base_c + s]  = qi_s;
                crm_u0[base_c + s]   = u_s;
                crm_v0[base_c + s]   = v_s;
            }
        }

        float qc_pos = max(qc_s, 0.0f);
        float qi_pos = max(qi_s, 0.0f);
        float q_tot = qc_pos + qi_pos + 0.5f * max(qp_s, 0.0f);
        float z_agl = max(z_c[kc] - z0, 0.0f);
        float z_prof = clamp((z_agl - 500.0f) / 1500.0f, 0.0f, 1.0f)
                     * clamp((15500.0f - z_agl) / 3000.0f, 0.0f, 1.0f);
        bool act_b = (q_tot > 2.0e-6f) || (p_mmd > 1.5f);
        float w_raw = act_b ? (w_scale * z_prof * (0.25f + 0.75f * clamp(q_tot / 1.5e-4f, 0.0f, 1.0f))) : 0.0f;

        float mean_w;
        if (use_simd_pack) {
            float sw = w_raw;
            for (uint off = 1u; off < n_sub; off <<= 1u) sw += simd_shuffle_xor(sw, ushort(off));
            mean_w = sw * inv_nsub;
        } else {
            uint w_off = (k & 1u) * 64u;
            sm_d[w_off + s] = w_raw;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sw = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) sw += sm_d[w_off + j];
            mean_w = sw * inv_nsub;
        }
        float w_anom = w_raw - mean_w;
        if (nz_w == nz + 1u) {
            if (k >= 1u) {
                w_tgt_sum += 0.5f * (w_anom_prev + w_anom);
            }
        } else if (k < nz_w) {
            w_tgt_sum += w_anom;
        }
        w_anom_prev = w_anom;
    }

    if (active) {
        float inv_nz = 1.0f / float(nz);
        float inv_nzw = 1.0f / f_p1.x;
        qn_mean_out[base_c + s] = qn_sum * inv_nz;
        w_mean_io[base_c + s] = fma(one_m_aw, w_mean_io[base_c + s], a_w * (w_tgt_sum * inv_nzw));
    }
}

kernel void crm_student_w_qke_nc_ni_col(
    device const float* crm_qc      [[buffer(0)]],   // [nz, nc, n_sub]
    device const float* crm_qi      [[buffer(1)]],   // [nz, nc, n_sub]
    device const float* crm_qp      [[buffer(2)]],   // [nz, nc, n_sub]
    device const float* rain_3d     [[buffer(3)]],   // [nc, n_sub]
    device const float* snow_3d     [[buffer(4)]],   // [nc, n_sub]
    device const float* buoy_cell   [[buffer(5)]],   // [nc]
    device const float* z_c         [[buffer(6)]],   // [nz, nc]
    device const float* qke_col     [[buffer(7)]],   // [nz, nc]
    device const float* atmos_rho   [[buffer(8)]],   // [nz, nc] or [1]
    device const float* atmos_thm   [[buffer(9)]],   // [nz, nc] or [1]
    device const float* atmos_qv    [[buffer(10)]],  // [nz, nc] or [1]
    device const float* exner_col   [[buffer(11)]],  // [nz, nc] or [1]
    device const float* u0_host     [[buffer(12)]],  // [nc] or [1]
    device const float* v0_host     [[buffer(13)]],  // [nc] or [1]
    device const float* is_ocn_f    [[buffer(14)]],  // [nc] or [1]
    device const float* q_dust      [[buffer(15)]],  // [nz, nc] or [1]
    device const float* ccn_aero    [[buffer(16)]],  // [nz, nc] or [nc] or [1]
    device const float* inp_bc      [[buffer(17)]],  // [nz, nc] or [nc] or [1]
    device float* crm_w             [[buffer(18)]],  // [nz_w, nc, n_sub] (in/out)
    device float* crm_qke           [[buffer(19)]],  // [nz, nc, n_sub] (out)
    device float* crm_nc            [[buffer(20)]],  // [nz, nc, n_sub] or [1] (in/out)
    device float* crm_ni            [[buffer(21)]],  // [nz, nc, n_sub] or [1] (in/out)
    constant ulong4& u_pack         [[buffer(22)]],  // [nz, nc, (nz_w<<16)|n_sub, flags]
    constant float4& f_p0           [[buffer(23)]],  // [a_w, alpha_n, ccn_ocean_base, ccn_land_or_def]
    constant float4& f_p1           [[buffer(24)]],  // [ccn_dust_scale, inp_dust_enhance, inp_min_het_m3, rv_over_rd]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lid                        [[thread_position_in_threadgroup]])
{
    uint nz = uint(u_pack.x);
    uint nc = uint(u_pack.y);
    uint nz_w = uint(u_pack.z >> 16u);
    uint n_sub = uint(u_pack.z & 0xFFFFu);
    uint flags = uint(u_pack.w);
    uint has_nc_ni = flags & 1u;
    uint has_dust  = (flags >> 1u) & 1u;
    uint has_ccn   = (flags >> 2u) & 1u;
    uint ccn_is_3d = (flags >> 3u) & 1u;
    uint has_inp   = (flags >> 4u) & 1u;
    uint inp_is_3d = (flags >> 5u) & 1u;
    uint has_ocn   = (flags >> 6u) & 1u;
    if (n_sub <= 1u || n_sub > 64u || nz == 0u || nc == 0u) return;

    bool use_simd_pack = (n_sub <= 32u) && ((32u % n_sub) == 0u);
    uint c_per_tg = use_simd_pack ? (32u / n_sub) : 1u;
    uint loc_c = use_simd_pack ? (lid / n_sub) : 0u;
    uint s = use_simd_pack ? (lid - loc_c * n_sub) : lid;
    uint c = tg_id * c_per_tg + loc_c;
    if (!use_simd_pack && (c >= nc || s >= n_sub)) return;
    bool active = (c < nc);
    uint c_s = active ? c : 0u;
    uint nc_sub = nc * n_sub;
    uint base_c = c_s * n_sub;
    float inv_nsub = 1.0f / float(n_sub);

    threadgroup float sm_w[128];

    float a_w = f_p0.x;
    float one_m_aw = 1.0f - a_w;
    float alpha_n = f_p0.y;
    float keep_n = 1.0f - alpha_n;
    float ccn_ocn_base = f_p0.z;
    float ccn_land_base = f_p0.w;
    float ccn_dust_sc = f_p1.x;
    float inp_dust_enh = f_p1.y;
    float inp_min_het = f_p1.z;
    float rv_over_rd = f_p1.w;

    float p_mmd = max(rain_3d[base_c + s] + snow_3d[base_c + s], 0.0f) * 86400.0f;
    float buoy_pos = max(buoy_cell[c_s], 0.0f);
    float w_star = (buoy_pos > 0.0f) ? pow(1000.0f * buoy_pos, 1.0f / 3.0f) : 0.0f;
    float w_b_fac = 0.40f + 0.88f * clamp(w_star / 1.5f, 0.0f, 1.8f);
    float p_ex = max(p_mmd - 1.8f, 0.0f);
    float w_scale = clamp(1.10f * sqrt(p_ex) * w_b_fac + 3.1f * w_star, 0.0f, 18.0f);
    float z0 = z_c[c_s];

    float n_ccn_base_c = ccn_land_base;
    if (has_nc_ni != 0u && has_ccn == 0u && has_ocn != 0u) {
        if (is_ocn_f[c_s] > 0.5f) {
            float u0v = u0_host[c_s];
            float v0v = v0_host[c_s];
            float u10 = clamp(sqrt(u0v * u0v + v0v * v0v), 0.0f, 35.0f);
            n_ccn_base_c = clamp(ccn_ocn_base * exp(0.055f * u10), 30.0f, 140.0f);
        }
    }

    float w_anom_prev = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint kc = k * nc + c_s;
        uint idx = k * nc_sub + base_c + s;
        float qc_raw = crm_qc[idx];
        float qi_raw = crm_qi[idx];
        float qp_raw = crm_qp[idx];
        float qc_pos = max(qc_raw, 0.0f);
        float qi_pos = max(qi_raw, 0.0f);
        float q_tot = qc_pos + qi_pos + 0.5f * max(qp_raw, 0.0f);
        float z_agl = max(z_c[kc] - z0, 0.0f);
        float z_prof = clamp((z_agl - 500.0f) / 1500.0f, 0.0f, 1.0f)
                     * clamp((15500.0f - z_agl) / 3000.0f, 0.0f, 1.0f);
        bool act_b = (q_tot > 2.0e-6f) || (p_mmd > 1.5f);
        float w_raw = act_b ? (w_scale * z_prof * (0.25f + 0.75f * clamp(q_tot / 1.5e-4f, 0.0f, 1.0f))) : 0.0f;

        float mean_w;
        if (use_simd_pack) {
            float sw = w_raw;
            for (uint off = 1u; off < n_sub; off <<= 1u) {
                sw += simd_shuffle_xor(sw, ushort(off));
            }
            mean_w = sw * inv_nsub;
        } else {
            uint w_off = (k & 1u) * 64u;
            sm_w[w_off + s] = w_raw;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sw = 0.0f;
            for (uint j = 0u; j < n_sub; ++j) {
                sw += sm_w[w_off + j];
            }
            mean_w = sw * inv_nsub;
        }
        float w_anom = w_raw - mean_w;

        if (active) {
            if (nz_w == nz + 1u) {
                if (k == 0u) {
                    crm_w[base_c + s] *= one_m_aw;
                } else {
                    float wt = 0.5f * (w_anom_prev + w_anom);
                    crm_w[idx] = fma(one_m_aw, crm_w[idx], a_w * wt);
                }
                if (k + 1u == nz) {
                    crm_w[nz * nc_sub + base_c + s] *= one_m_aw;
                }
            } else if (k < nz_w) {
                crm_w[idx] = fma(one_m_aw, crm_w[idx], a_w * w_anom);
            }
            crm_qke[idx] = qke_col[kc];

            if (has_nc_ni != 0u) {
                float rho_k = atmos_rho[kc];
                float thm_k = atmos_thm[kc];
                float qv_k  = max(atmos_qv[kc], 0.0f);
                float ex_k  = exner_col[kc];
                float dust_ug = (has_dust != 0u) ? max(rho_k * q_dust[kc] * 1.0e9f, 0.0f) : 0.0f;

                float n_act;
                if (has_ccn != 0u) {
                    float ccn_v = (ccn_is_3d != 0u) ? ccn_aero[kc] : ccn_aero[c_s];
                    float ccn_a = clamp(ccn_v * 1.0e-6f, 0.0f, 5000.0f);
                    n_act = clamp(ccn_a, 15.0f, 600.0f) * 1.0e6f;
                } else {
                    float n_ccn = n_ccn_base_c;
                    if (has_dust != 0u) {
                        n_ccn += ccn_dust_sc * sqrt(dust_ug / 10.0f + 1.0e-6f);
                    }
                    n_act = clamp(n_ccn * 0.85f, 15.0f, 450.0f) * 1.0e6f;
                }

                float temp_k = ex_k * thm_k / (1.0f + rv_over_rd * qv_k);
                float dt_super = clamp(273.15f - temp_k, 0.0f, 40.0f);
                float n_cooper = 5.0f * exp(0.304f * dt_super);
                float bc_fac = 0.0f;
                if (has_inp != 0u) {
                    float bv = (inp_is_3d != 0u) ? inp_bc[kc] : inp_bc[c_s];
                    bc_fac = clamp(bv, 0.0f, 2.0f);
                }
                float dust_pow = (has_dust != 0u && dust_ug > 0.0f) ? pow(dust_ug / 10.0f, 0.4f) : 0.0f;
                float dust_inp_fac = 1.0f + inp_dust_enh * dust_pow + bc_fac;
                float n_het = clamp(n_cooper * dust_inp_fac, inp_min_het, 5.0e5f);
                float hom_frac = clamp((238.0f - temp_k) / 6.0f, 0.0f, 1.0f);
                float n_inp = clamp((1.0f - hom_frac) * n_het + hom_frac * 2.0e5f, inp_min_het, 5.0e5f);

                float inv_rho_k = 1.0f / max(rho_k, 0.05f);
                float nc_new = keep_n * crm_nc[idx] + ((qc_raw > 1.0e-7f) ? (alpha_n * n_act * inv_rho_k) : 0.0f);
                crm_nc[idx] = clamp(max(nc_new, qc_raw * (1.0f / 4.712389e-11f)), 0.0f, 1.0e10f);

                float ni_new = keep_n * crm_ni[idx] + ((qi_raw > 1.0e-8f) ? (alpha_n * n_inp * inv_rho_k) : 0.0f);
                crm_ni[idx] = clamp(max(ni_new, qi_raw * (1.0f / 2.379249e-9f)), 0.0f, 1.0e9f);
            }
        }
        w_anom_prev = w_anom;
    }
}

// =========================================================================
// 24. Fused Surface 3-Source Land Newton & Ocean/Sea-Ice Post Kernels
// =========================================================================

inline void aoba_qsat_mixed_d(
    float temp, float pres, float eps_w, float e_triple,
    float t_frz, float t_ice_all, float t_liq_all,
    thread float& qsat_out, thread float& dq_out)
{
    float omega = clamp((temp - t_ice_all) / (t_liq_all - t_ice_all), 0.0f, 1.0f);
    float tw = max(temp, 160.0f);
    float ti = max(temp, 120.0f);
    float tc = tw - t_frz;
    float ew = e_triple * exp(17.67f * tc / (tc + 243.50f));
    float ei = e_triple * exp(21.8745584f * (ti - t_frz) / (ti - 7.66f));
    float dw = max(pres - ew, 0.05f * pres);
    float di = max(pres - ei, 0.05f * pres);
    float qsw = eps_w * ew / dw;
    float qsi = eps_w * ei / di;
    qsat_out = omega * qsw + (1.0f - omega) * qsi;

    float d_tw = tc + 243.50f;
    float d_ti = ti - 7.66f;
    float dew_dT = ew * (17.67f * 243.50f) / (d_tw * d_tw);
    float dei_dT = ei * (21.8745584f * (t_frz - 7.66f)) / (d_ti * d_ti);
    float dqsw = eps_w * pres * dew_dT / (dw * dw);
    float dqsi = eps_w * pres * dei_dT / (di * di);
    float domega = (temp > t_ice_all && temp < t_liq_all) ? (1.0f / (t_liq_all - t_ice_all)) : 0.0f;
    dq_out = omega * dqsw + (1.0f - omega) * dqsi + domega * (qsw - qsi);
}

kernel void surface_land_pre_bio_col(
    device const float* t_sun_cur     [[buffer(0)]],
    device const float* t_sh_cur      [[buffer(1)]],
    device const float* t_gnd_cur     [[buffer(2)]],
    device const float* q_af_in       [[buffer(3)]],
    device const float* c_h_land      [[buffer(4)]],
    device const float* wind_eff_land [[buffer(5)]],
    device const float* u_star_land   [[buffer(6)]],
    device const float* pb_const      [[buffer(7)]],   // [11, N]
    device float* pb_out              [[buffer(8)]],   // [13, N]
    constant uint& n_tot              [[buffer(9)]],
    constant float4& f_c0             [[buffer(10)]],  // [gravity, von_karman, eps_water, e_triple]
    constant float4& f_c1             [[buffer(11)]],  // [t_freeze, t_ice_all, t_liq_all, 0]
    uint i                            [[thread_position_in_grid]])
{
    if (i >= n_tot) return;
    uint N = n_tot;
    float pres_sfc     = pb_const[i];
    float beta_rsl     = pb_const[N + i];
    float alpha_u_half = pb_const[2u * N + i];
    float lai_exp      = pb_const[3u * N + i];
    float k_db_inst    = pb_const[4u * N + i];
    float h_exp        = pb_const[5u * N + i];
    float z0m_terr     = pb_const[6u * N + i];
    float f_veg_rad    = pb_const[7u * N + i];
    float f_sun_area   = pb_const[8u * N + i];
    float f_sh_area    = pb_const[9u * N + i];
    uint flags         = uint(pb_const[10u * N + i] + 0.5f);
    bool has_veg = (flags & 1u) != 0u;
    bool has_sun = (flags & 2u) != 0u;
    bool has_sh  = (flags & 4u) != 0u;

    float ts = t_sun_cur[i];
    float tsh = t_sh_cur[i];
    float tg = t_gnd_cur[i];
    float ch = c_h_land[i];
    float weff = wind_eff_land[i];
    float ust = u_star_land[i];

    float ga_land = ch * weff;
    float u_can_top = min(max(ust / beta_rsl, 0.10f), weff);
    float gb_top = 0.01f * sqrt(u_can_top / 0.04f);
    float gb_tot_can = gb_top * (1.0f - exp(-min(alpha_u_half * lai_exp, 30.0f))) / alpha_u_half;
    float k_sum = k_db_inst + alpha_u_half;
    float gb_sun = has_sun ? max(gb_top * (1.0f - exp(-min(k_sum * lai_exp, 30.0f))) / k_sum, 1.0e-4f) : 0.0f;
    float gb_sh = has_sh ? max(gb_tot_can - gb_sun, 1.0e-4f) : 0.0f;

    float t_fol_avg = has_veg ? (f_sun_area * ts + f_sh_area * tsh) : tg;
    float stab_uc = f_c0.x * h_exp * (t_fol_avg - tg) / (max(tg, 180.0f) * (ust * ust + 1.0e-3f));
    float c_dense = (stab_uc > 0.0f) ? (0.004f / (1.0f + 0.5f * min(stab_uc, 10.0f))) : 0.004f;
    float c_bare = f_c0.y / (0.13f * pow(max(ust * z0m_terr / 1.5e-5f, 1.0f), 0.45f));
    float c_uv = (1.0f - f_veg_rad) * c_bare + f_veg_rad * c_dense;
    float r_d_uc = 1.0f / max(c_uv * ust, 1.0e-3f);

    float qs_sun, dq_sun, qs_sh, dq_sh, qs_gnd, dq_gnd;
    aoba_qsat_mixed_d(ts,  pres_sfc, f_c0.z, f_c0.w, f_c1.x, f_c1.y, f_c1.z, qs_sun, dq_sun);
    aoba_qsat_mixed_d(tsh, pres_sfc, f_c0.z, f_c0.w, f_c1.x, f_c1.y, f_c1.z, qs_sh,  dq_sh);
    aoba_qsat_mixed_d(tg,  pres_sfc, f_c0.z, f_c0.w, f_c1.x, f_c1.y, f_c1.z, qs_gnd, dq_gnd);

    float q_af_vpd = max(q_af_in[i], 1.0e-7f);
    float e_af_pa = q_af_vpd * pres_sfc / (f_c0.z + (1.0f - f_c0.z) * q_af_vpd);
    float tc_sun = max(ts, 160.0f) - f_c1.x;
    float tc_sh  = max(tsh, 160.0f) - f_c1.x;
    float es_sun = f_c0.w * exp(17.67f * tc_sun / (tc_sun + 243.50f));
    float es_sh  = f_c0.w * exp(17.67f * tc_sh / (tc_sh + 243.50f));
    float vpd_sun_af = max(es_sun - e_af_pa, 20.0f);
    float vpd_sh_af  = max(es_sh  - e_af_pa, 20.0f);

    pb_out[i]           = ga_land;
    pb_out[N + i]       = gb_sun;
    pb_out[2u * N + i]  = gb_sh;
    pb_out[3u * N + i]  = r_d_uc;
    pb_out[4u * N + i]  = qs_sun;
    pb_out[5u * N + i]  = dq_sun;
    pb_out[6u * N + i]  = qs_sh;
    pb_out[7u * N + i]  = dq_sh;
    pb_out[8u * N + i]  = qs_gnd;
    pb_out[9u * N + i]  = dq_gnd;
    pb_out[10u * N + i] = q_af_vpd;
    pb_out[11u * N + i] = vpd_sun_af;
    pb_out[12u * N + i] = vpd_sh_af;
}

kernel void surface_land_newton_jac_col(
    device const float* jac_const   [[buffer(0)]],   // [21, N]
    device const float* pb_out      [[buffer(1)]],   // [13, N]
    device const float* t_sun_cur   [[buffer(2)]],
    device const float* t_sh_cur    [[buffer(3)]],
    device const float* t_gnd_cur   [[buffer(4)]],
    device const float* gsw_sun_in  [[buffer(5)]],
    device const float* gsw_sh_in   [[buffer(6)]],
    device const float* prev_dt_sun [[buffer(7)]],
    device const float* prev_dt_sh  [[buffer(8)]],
    device const float* prev_dt_gnd [[buffer(9)]],
    device float* jac_out           [[buffer(10)]],  // [33, N]
    constant ulong4& u_pack         [[buffer(11)]],  // [N, apply_damping, write_full_diag, 0]
    constant float4& f_p0           [[buffer(12)]],  // [dt, eps_g, sig, t_freeze]
    constant float4& f_p1           [[buffer(13)]],  // [l_v0, l_s0, 0, 0]
    uint i                          [[thread_position_in_grid]])
{
    uint N = uint(u_pack.x);
    if (i >= N) return;
    bool apply_damping = (u_pack.y != 0u);
    bool write_full = (u_pack.z != 0u);

    float dt       = f_p0.x;
    float eps_g    = f_p0.y;
    float sig      = f_p0.z;
    float t_freeze = f_p0.w;
    float l_v0     = f_p1.x;
    float l_s0     = f_p1.y;

    float t_soil0        = jac_const[i];
    float t_air_sfc      = jac_const[N + i];
    float qv_1           = jac_const[2u * N + i];
    float r_soil         = jac_const[3u * N + i];
    float h_soil_base    = jac_const[4u * N + i];
    float a_sn           = jac_const[5u * N + i];
    float f_wet          = jac_const[6u * N + i];
    float w_canopy       = jac_const[7u * N + i];
    float rho_sfc        = jac_const[8u * N + i];
    float cp_air         = jac_const[9u * N + i];
    float f_veg_rad      = jac_const[10u * N + i];
    float f_sun_area     = jac_const[11u * N + i];
    float f_sh_area      = jac_const[12u * N + i];
    float lw_refl_c      = jac_const[13u * N + i];
    float lw_emit_c_coef = jac_const[14u * N + i];
    float sw_abs_sun     = jac_const[15u * N + i];
    float sw_abs_sh      = jac_const[16u * N + i];
    float sw_abs_gnd     = jac_const[17u * N + i];
    float lw_down        = jac_const[18u * N + i];
    float g_cond_coeff   = jac_const[19u * N + i];
    uint flags           = uint(jac_const[20u * N + i] + 0.5f);
    float t_sun_t0       = jac_const[21u * N + i];
    float t_sh_t0        = jac_const[22u * N + i];
    float c_sun_dt       = jac_const[23u * N + i];
    float c_sh_dt        = jac_const[24u * N + i];
    bool has_veg  = (flags & 1u) != 0u;
    bool has_sun  = (flags & 2u) != 0u;
    bool has_sh   = (flags & 4u) != 0u;
    bool has_snow = (flags & 8u) != 0u;
    bool is_ice   = (flags & 16u) != 0u;

    float ga_land  = pb_out[i];
    float gb_sun   = pb_out[N + i];
    float gb_sh    = pb_out[2u * N + i];
    float r_d_uc   = pb_out[3u * N + i];
    float qsat_sun = pb_out[4u * N + i];
    float dq_sun   = pb_out[5u * N + i];
    float qsat_sh  = pb_out[6u * N + i];
    float dq_sh    = pb_out[7u * N + i];
    float qsat_gnd = pb_out[8u * N + i];
    float dq_gnd   = pb_out[9u * N + i];
    float q_af_vpd = pb_out[10u * N + i];

    float t_sun = t_sun_cur[i];
    float t_sh  = t_sh_cur[i];
    float t_gnd = t_gnd_cur[i];
    float gsw_sun = gsw_sun_in[i];
    float gsw_sh  = gsw_sh_in[i];

    float e_pot_wet = rho_sfc * (gb_sun * (qsat_sun - q_af_vpd) + gb_sh * (qsat_sh - q_af_vpd));
    bool dew_on_leaf = (e_pot_wet <= 0.0f) && has_veg;
    float f_wet_eff = (e_pot_wet > 1.0e-12f) ? min(f_wet, max(w_canopy, 0.0f) / (dt * max(e_pot_wet, 1.0e-12f))) : f_wet;
    if (dew_on_leaf) f_wet_eff = 1.0f;

    float g_trans_sun = (dew_on_leaf || !has_sun) ? 0.0f : ((1.0f - f_wet) * (gb_sun * gsw_sun) / max(gb_sun + gsw_sun, 1.0e-6f));
    float g_trans_sh  = (dew_on_leaf || !has_sh)  ? 0.0f : ((1.0f - f_wet) * (gb_sh * gsw_sh)   / max(gb_sh + gsw_sh,   1.0e-6f));
    float g_inter_sun = has_sun ? (f_wet_eff * gb_sun) : 0.0f;
    float g_inter_sh  = has_sh  ? (f_wet_eff * gb_sh)  : 0.0f;
    float gw_0 = g_trans_sun + g_inter_sun;
    float gw_1 = g_trans_sh + g_inter_sh;

    float q_soil_ref = has_veg ? q_af_vpd : qv_1;
    bool dry_soil_cap = (qsat_gnd > q_soil_ref) && (q_soil_ref > h_soil_base * qsat_gnd);
    float h_soil = dry_soil_cap ? (q_soil_ref / max(qsat_gnd, 1.0e-8f)) : h_soil_base;
    float g_soil_sf = (1.0f - a_sn) / max(r_d_uc + r_soil, 1.0e-4f);
    float g_snow_sb = a_sn / max(r_d_uc, 1.0e-4f);
    float gw_2 = g_soil_sf + g_snow_sb;
    float h_gnd = (gw_2 > 1.0e-8f) ? ((g_snow_sb + g_soil_sf * h_soil) / max(gw_2, 1.0e-8f)) : h_soil;
    float dhq_num = g_snow_sb + (dry_soil_cap ? 0.0f : (g_soil_sf * h_soil));
    float dhq_gnd_dT = ((gw_2 > 1.0e-8f) ? (dhq_num / max(gw_2, 1.0e-8f)) : (dry_soil_cap ? 0.0f : h_soil)) * dq_gnd;

    float gh_0 = 2.0f * gb_sun;
    float gh_1 = 2.0f * gb_sh;
    float gh_2 = 1.0f / r_d_uc;
    float gh_sum = ga_land + gh_0 + gh_1 + gh_2;
    float t_af = has_veg ? ((ga_land * t_air_sfc + gh_0 * t_sun + gh_1 * t_sh + gh_2 * t_gnd) / gh_sum) : t_gnd;
    float gw_sum = ga_land + gw_0 + gw_1 + gw_2;
    float q_af = (ga_land * qv_1 + gw_0 * qsat_sun + gw_1 * qsat_sh + gw_2 * h_gnd * qsat_gnd) / gw_sum;

    float wh_0 = has_veg ? (gh_0 / gh_sum) : 0.0f;
    float wh_1 = has_veg ? (gh_1 / gh_sum) : 0.0f;
    float wh_2 = has_veg ? (gh_2 / gh_sum) : 1.0f;
    float ww_0 = gw_0 / gw_sum;
    float ww_1 = gw_1 / gw_sum;
    float ww_2 = gw_2 / gw_sum;

    float l_vap_sun = (t_sun < t_freeze) ? l_s0 : l_v0;
    float l_vap_sh  = (t_sh  < t_freeze) ? l_s0 : l_v0;
    float l_vap_gnd = (a_sn > 0.5f || t_gnd < t_freeze) ? l_s0 : l_v0;

    float t0_3 = t_sun * t_sun * t_sun;
    float t1_3 = t_sh  * t_sh  * t_sh;
    float t2_3 = t_gnd * t_gnd * t_gnd;
    float t0_4 = t0_3 * t_sun;
    float t1_4 = t1_3 * t_sh;
    float t2_4 = t2_3 * t_gnd;

    float dc_sun = f_veg_rad * f_sun_area;
    float dc_sh  = f_veg_rad * f_sh_area;
    float r_lw_0 = dc_sun * (lw_refl_c * lw_down + eps_g * sig * t2_4 - lw_emit_c_coef * sig * t0_4);
    float r_lw_1 = dc_sh  * (lw_refl_c * lw_down + eps_g * sig * t2_4 - lw_emit_c_coef * sig * t1_4);
    float r_lw_2 = eps_g * (1.0f - f_veg_rad) * lw_down + eps_g * sig * (dc_sun * t0_4 + dc_sh * t1_4) - eps_g * sig * t2_4;

    float rho_cp = rho_sfc * cp_air;
    float h_0 = rho_cp * gh_0 * (t_sun - t_af);
    float h_1 = rho_cp * gh_1 * (t_sh  - t_af);
    float h_2 = has_veg ? (rho_cp * gh_2 * (t_gnd - t_af)) : (rho_cp * ga_land * (t_gnd - t_air_sfc));

    float e_0 = rho_sfc * gw_0 * (qsat_sun - q_af);
    float e_1 = rho_sfc * gw_1 * (qsat_sh  - q_af);
    float e_2 = max(rho_sfc * gw_2 * (h_gnd * qsat_gnd - q_af), -rho_sfc * ga_land * qv_1);

    float g0_down = g_cond_coeff * (t_gnd - t_soil0);
    float b0 = sw_abs_sun + r_lw_0 - h_0 - l_vap_sun * e_0 - c_sun_dt * (t_sun - t_sun_t0);
    float b1 = sw_abs_sh  + r_lw_1 - h_1 - l_vap_sh  * e_1 - c_sh_dt  * (t_sh  - t_sh_t0);
    float b2 = sw_abs_gnd + r_lw_2 - h_2 - l_vap_gnd * e_2 - g0_down;

    float k_lw_0 = 4.0f * dc_sun * sig;
    float k_lw_1 = 4.0f * dc_sh  * sig;
    float lw_g_3 = 4.0f * eps_g * sig * t2_3;

    float j00 = rho_cp * gh_0 * (1.0f - wh_0) + l_vap_sun * rho_sfc * gw_0 * dq_sun * (1.0f - ww_0) + k_lw_0 * lw_emit_c_coef * t0_3 + c_sun_dt;
    float j01 = -rho_cp * gh_0 * wh_1 - l_vap_sun * rho_sfc * gw_0 * ww_1 * dq_sh;
    float j02 = -rho_cp * gh_0 * wh_2 - l_vap_sun * rho_sfc * gw_0 * ww_2 * dhq_gnd_dT - dc_sun * lw_g_3;

    float j10 = -rho_cp * gh_1 * wh_0 - l_vap_sh * rho_sfc * gw_1 * ww_0 * dq_sun;
    float j11 = rho_cp * gh_1 * (1.0f - wh_1) + l_vap_sh * rho_sfc * gw_1 * dq_sh * (1.0f - ww_1) + k_lw_1 * lw_emit_c_coef * t1_3 + c_sh_dt;
    float j12 = -rho_cp * gh_1 * wh_2 - l_vap_sh * rho_sfc * gw_1 * ww_2 * dhq_gnd_dT - dc_sh * lw_g_3;

    float dh2_dt2 = has_veg ? (rho_cp * gh_2 * (1.0f - wh_2)) : (rho_cp * ga_land);
    float j20 = has_veg ? (-rho_cp * gh_2 * wh_0 - l_vap_gnd * rho_sfc * gw_2 * ww_0 * dq_sun - eps_g * k_lw_0 * t0_3) : 0.0f;
    float j21 = has_veg ? (-rho_cp * gh_2 * wh_1 - l_vap_gnd * rho_sfc * gw_2 * ww_1 * dq_sh  - eps_g * k_lw_1 * t1_3) : 0.0f;
    float j22 = dh2_dt2 + l_vap_gnd * rho_sfc * gw_2 * dhq_gnd_dT * (1.0f - ww_2) + g_cond_coeff + lw_g_3;

    float t_pin_sun = has_sh  ? t_sh  : t_gnd;
    float t_pin_sh  = has_sun ? t_sun : t_gnd;

    float a00 = has_sun ? max(j00, 1.0f) : 1.0f;
    float a01 = has_sun ? j01 : 0.0f;
    float a02 = has_sun ? j02 : 0.0f;
    float b0s = has_sun ? b0  : (t_pin_sun - t_sun);

    float a10 = has_sh ? j10 : 0.0f;
    float a11 = has_sh ? max(j11, 1.0f) : 1.0f;
    float a12 = has_sh ? j12 : 0.0f;
    float b1s = has_sh ? b1  : (t_pin_sh - t_sh);

    float a22 = max(j22, 1.0f);

    float c00 = a11 * a22 - a12 * j21;
    float c01 = a12 * j20 - a10 * a22;
    float c02 = a10 * j21 - a11 * j20;
    float det = a00 * c00 + a01 * c01 + a02 * c02;
    float inv_det = 1.0f / ((fabs(det) < 1.0e-12f) ? 1.0e-12f : det);

    float c10 = a02 * j21 - a01 * a22;
    float c11 = a00 * a22 - a02 * j20;
    float c12 = a01 * j20 - a00 * j21;
    float c20 = a01 * a12 - a02 * a11;
    float c21 = a02 * a10 - a00 * a12;
    float c22 = a00 * a11 - a01 * a10;

    float dt0 = clamp((c00 * b0s + c10 * b1s + c20 * b2) * inv_det, -10.0f, 10.0f);
    float dt1 = clamp((c01 * b0s + c11 * b1s + c21 * b2) * inv_det, -10.0f, 10.0f);
    float dt2 = clamp((c02 * b0s + c12 * b1s + c22 * b2) * inv_det, -10.0f, 10.0f);
    if (apply_damping) {
        if (dt0 * prev_dt_sun[i] < 0.0f) dt0 *= 0.5f;
        if (dt1 * prev_dt_sh[i]  < 0.0f) dt1 *= 0.5f;
        if (dt2 * prev_dt_gnd[i] < 0.0f) dt2 *= 0.5f;
    }

    float t_sun_new = clamp(t_sun + dt0, 150.0f, 370.0f);
    float t_sh_new  = clamp(t_sh  + dt1, 150.0f, 370.0f);
    float t_gnd_new = clamp(t_gnd + dt2, 150.0f, 370.0f);

    float melt_excess_t = ((has_snow || is_ice) && t_gnd_new > t_freeze) ? (t_gnd_new - t_freeze) : 0.0f;
    float t_gnd_final = t_gnd_new - melt_excess_t;

    jac_out[i]           = t_sun_new;
    jac_out[N + i]       = t_sh_new;
    jac_out[2u * N + i]  = t_gnd_new;
    jac_out[3u * N + i]  = t_gnd_final;
    jac_out[4u * N + i]  = dt0;
    jac_out[5u * N + i]  = dt1;
    jac_out[6u * N + i]  = dt2;
    jac_out[7u * N + i]  = t_gnd_final - t_gnd;
    jac_out[8u * N + i]  = melt_excess_t * a22;
    jac_out[9u * N + i]  = q_af;
    if (write_full) {
        jac_out[10u * N + i] = wh_0;
        jac_out[11u * N + i] = wh_1;
        jac_out[12u * N + i] = wh_2;
        jac_out[13u * N + i] = ww_0;
        jac_out[14u * N + i] = ww_1;
        jac_out[15u * N + i] = ww_2;
        jac_out[16u * N + i] = gh_0;
        jac_out[17u * N + i] = gh_1;
        jac_out[18u * N + i] = gh_2;
        jac_out[19u * N + i] = rho_cp;
        jac_out[20u * N + i] = h_0;
        jac_out[21u * N + i] = h_1;
        jac_out[22u * N + i] = h_2;
        jac_out[23u * N + i] = g_trans_sun;
        jac_out[24u * N + i] = g_trans_sh;
        jac_out[25u * N + i] = g_inter_sun;
        jac_out[26u * N + i] = g_inter_sh;
        jac_out[27u * N + i] = g_soil_sf;
        jac_out[28u * N + i] = g_snow_sb;
        jac_out[29u * N + i] = h_soil;
        jac_out[30u * N + i] = dry_soil_cap ? 1.0f : 0.0f;
        jac_out[31u * N + i] = dhq_gnd_dT;
        jac_out[32u * N + i] = a22;
    }
}

kernel void surface_ocean_seaice_post_col(
    device const float* t_ocean_ml      [[buffer(0)]],
    device const float* t_ocean_ml_comp [[buffer(1)]],
    device const float* h_ocean_ml      [[buffer(2)]],
    device const float* m_seaice        [[buffer(3)]],
    device const float* t_seaice        [[buffer(4)]],
    device const float* swe_seaice      [[buffer(5)]],
    device const float* f_ice_in        [[buffer(6)]],
    device const float* qsat_ow_in      [[buffer(7)]],
    device const float* qsat_si_in      [[buffer(8)]],
    device const float* ga_h_o_in       [[buffer(9)]],
    device const float* ga_q_o_in       [[buffer(10)]],
    device const float* rho_sfc_in      [[buffer(11)]],
    device const float* cp_air_in       [[buffer(12)]],
    device const float* t_air_sfc_in    [[buffer(13)]],
    device const float* qv_1_in         [[buffer(14)]],
    device const float* rad_5_in        [[buffer(15)]],  // [5, N]: sw1d, sw1f, sw2d, sw2f, lw_dn
    device const float* precip_snow_in  [[buffer(16)]],
    device const float* mu0_in          [[buffer(17)]],
    device const float* bc_snow_in      [[buffer(18)]],
    device const float* dust_snow_in    [[buffer(19)]],
    device const float* t_si_layers_in  [[buffer(20)]],  // [3, N] sea-ice interior layer T
    device float* ocn_out               [[buffer(21)]],  // [14, N]
    constant ulong4& u_dim              [[buffer(22)]],  // [n_tot, has_imp, has_layers, aux_flags]
    constant float4& f_p0               [[buffer(23)]],  // [dt, emiss_ocn, sig, t_freeze]
    constant float4& f_p1               [[buffer(24)]],  // [t_freeze_ocn, l_v0, l_s0, l_f0]
    constant float4& f_p2               [[buffer(25)]],  // [rho_sw, cp_sw, rho_si, k_si]
    constant float4& f_p3               [[buffer(26)]],  // [rho_snow, k_snow, alb_si_v, alb_si_n]
    constant float4& f_p4               [[buffer(27)]],  // [alb_sn_v, alb_sn_n, cp_ice, c_h_ice_ocn]
    device const float* aux_2_in        [[buffer(28)]],  // [3, N]: [s_ocean_ml, f_pond, u_star_ocean_atm]
    constant float4& f_p5               [[buffer(29)]],  // [grav, cool_skin_max_k, snicar_bc_abs, snicar_dust_abs]
    constant float4& f_p6               [[buffer(30)]],  // [alb_si_cold_v, alb_si_cold_n, 0, 0]
    uint i                              [[thread_position_in_grid]])
{
    uint n_tot = uint(u_dim.x);
    if (i >= n_tot) return;
    bool has_imp = (uint(u_dim.y) != 0u);
    bool has_layers = (uint(u_dim.z) != 0u);
    uint aux_f = uint(u_dim.w);
    bool has_sal = (aux_f & 1u) != 0u;
    bool has_pond = (aux_f & 2u) != 0u;
    bool has_ustar = (aux_f & 4u) != 0u;
    uint N = n_tot;
    float dt        = f_p0.x;
    float emiss_ocn = f_p0.y;
    float sig       = f_p0.z;
    float t_frz     = f_p0.w;
    float t_frz_ocn = has_sal ? clamp(t_frz - 0.054f * clamp(aux_2_in[i], 0.0f, 60.0f), 268.0f, t_frz) : f_p1.x;
    float l_v0      = f_p1.y;
    float l_s0      = f_p1.z;
    float l_f0      = f_p1.w;
    float rho_sw    = f_p2.x;
    float cp_sw     = f_p2.y;
    float rho_si    = f_p2.z;
    float k_si      = f_p2.w;
    float rho_snow  = f_p3.x;
    float k_snow    = f_p3.y;
    float alb_si_v  = f_p3.z;
    float alb_si_n  = f_p3.w;
    float alb_sn_v  = f_p4.x;
    float alb_sn_n  = f_p4.y;
    float cp_ice    = (f_p4.z > 100.0f) ? f_p4.z : 2106.0f;
    float c_h_oi    = (f_p4.w > 0.0f) ? f_p4.w : 0.0055f;

    float t_ml    = t_ocean_ml[i];
    float comp0   = t_ocean_ml_comp[i];
    float h_ml    = h_ocean_ml[i];
    float m_si    = m_seaice[i];
    float t_si    = t_seaice[i];
    float swe_si  = swe_seaice[i];
    float f_ice   = f_ice_in[i];
    float pond_cap = 0.12f * (0.15f + 0.85f * clamp((f_ice - 0.35f) / 0.50f, 0.0f, 1.0f));
    float fp0     = has_pond ? clamp(aux_2_in[N + i], 0.0f, pond_cap) : 0.0f;
    float qsat_ow = qsat_ow_in[i];
    float qsat_si = qsat_si_in[i];
    float ga_h    = ga_h_o_in[i];
    float ga_q    = ga_q_o_in[i];
    float rho_sfc = rho_sfc_in[i];
    float cp_air  = cp_air_in[i];
    float t_air   = t_air_sfc_in[i];
    float qv_1    = qv_1_in[i];
    float sw1_d   = rad_5_in[i];
    float sw1_f   = rad_5_in[N + i];
    float sw2_d   = rad_5_in[2u * N + i];
    float sw2_f   = rad_5_in[3u * N + i];
    float lw_dn   = rad_5_in[4u * N + i];
    float p_sn    = precip_snow_in[i];
    float mu      = clamp(mu0_in[i], 0.01f, 1.0f);

    float tl0 = has_layers ? t_si_layers_in[i] : t_si;
    float tl1 = has_layers ? t_si_layers_in[N + i] : t_si;
    float tl2 = has_layers ? t_si_layers_in[2u * N + i] : t_si;

    float grav      = (f_p5.x > 0.0f) ? f_p5.x : 9.80665f;

    float rho_cp_ga = rho_sfc * cp_air * ga_h;
    float shf_ow_bulk = rho_cp_ga * (t_ml - t_air);
    float evap_ow_bulk = rho_sfc * ga_q * (qsat_ow - qv_1);
    float lhf_ow_bulk = l_v0 * evap_ow_bulk;
    float t_ml_2 = t_ml * t_ml;
    float t_ml_3 = t_ml_2 * t_ml;
    float t_ml_4 = t_ml_2 * t_ml_2;
    float lw_emit_ow_bulk = emiss_ocn * sig * t_ml_4;
    float alb_ocn_dir = clamp(
        0.026f / (pow(mu, 1.7f) + 0.065f) + 0.15f * (mu - 0.1f) * (mu - 0.5f) * (mu - 1.0f),
        0.02f, 0.40f
    );
    float sw_abs_ow = (sw1_d + sw2_d) * (1.0f - alb_ocn_dir) + (sw1_f + sw2_f) * 0.94f;
    // AOBA Formulation Eq. (9.1b): Bolton (1980, Eq. 10) open-water flux sensitivity [W m^-2 K^-1]
    float d_to = max(t_ml, 250.0f) - 29.65f;
    float dqow_dT = qsat_ow * 4302.645f / (d_to * d_to);
    float devap_dT = rho_sfc * ga_q * dqow_dT;
    float dlw_dT = 4.0f * emiss_ocn * sig * t_ml_3;
    float lambda_ow = rho_cp_ga + l_v0 * devap_dT + dlw_dT;
    // AOBA Formulation Eq. (9.1c): Fairall et al. (1996) / Zeng & Beljaars (2005) molecular cool-skin
    float dt_cool = 0.0f;
    if (has_ustar) {
        float q_ns = (lw_emit_ow_bulk - emiss_ocn * lw_dn) + shf_ow_bulk + lhf_ow_bulk + l_f0 * p_sn;
        float alpha_w = max(1.67e-4f + 1.0e-5f * (t_ml - 283.15f), 2.0e-5f);
        float u_star_w = max(aux_2_in[2u * N + i], 0.0f) * sqrt(max(rho_sfc, 0.1f) / rho_sw);
        float u_star_w2 = u_star_w * u_star_w;
        float b_conv = ((16.0f * grav * 1.0e-18f) / (0.36f * rho_sw * cp_sw)) * alpha_w * max(q_ns, 0.0f);
        float delta_cs = 6.0e-6f * pow(u_star_w2 * u_star_w2 + b_conv + 1.0e-16f, -0.25f);
        float delta_safe = max(delta_cs, 1.0e-5f);
        float f_sw_cs = clamp(
            0.065f + 11.0f * delta_cs - (6.6e-5f / delta_safe) * (1.0f - exp(-delta_cs / 8.0e-4f)),
            0.02f, 0.20f
        );
        float q_cool = max(q_ns - f_sw_cs * sw_abs_ow, 0.0f);
        float cs_max = (f_p5.y > 0.0f) ? f_p5.y : 0.60f;
        dt_cool = min(clamp(q_cool * delta_cs / 0.60f, 0.0f, cs_max), max(t_ml - t_frz_ocn, 0.0f));
    }
    float shf_ow0 = shf_ow_bulk - rho_cp_ga * dt_cool;
    float evap_ow0 = evap_ow_bulk - devap_dT * dt_cool;
    float lhf_ow0 = l_v0 * evap_ow0;
    float lw_emit_ow0 = max(lw_emit_ow_bulk - dlw_dT * dt_cool, 0.0f);
    float lw_up_ow0 = lw_emit_ow0 + (1.0f - emiss_ocn) * lw_dn;
    float g_down_ow0 = sw_abs_ow + lw_dn - lw_up_ow0 - shf_ow0 - lhf_ow0 - l_f0 * p_sn;

    // 3-layer Bitz & Lipscomb (1999) brine-enthalpy sea ice
    float h_ice_eff = max(m_si / (rho_si * max(f_ice, 0.05f)), 0.05f);
    float h_lay = h_ice_eff / 3.0f;
    float swe_on_ice = max(swe_si, 0.0f) / max(f_ice, 1.0e-3f);
    float h_sn_ice = swe_on_ice / rho_snow;
    float k_top = 1.0f / (0.5f * h_lay / k_si + h_sn_ice / k_snow);
    float k_int = k_si / h_lay;
    float k_bot = k_si / (0.5f * h_lay);

    float shf_si0 = rho_cp_ga * (t_si - t_air);
    float subl_si0 = rho_sfc * ga_q * (qsat_si - qv_1);
    float t_si_3 = t_si * t_si * t_si;
    float lw_up_si0 = emiss_ocn * sig * (t_si_3 * t_si) + (1.0f - emiss_ocn) * lw_dn;
    float d_ti = max(t_si, 180.0f) - 7.66f;
    float dqsi_dT = qsat_si * (21.8745584f * (t_frz - 7.66f)) / (d_ti * d_ti);
    float lambda_atm = max(rho_cp_ga + l_s0 * rho_sfc * ga_q * dqsi_dT + 4.0f * emiss_ocn * sig * t_si_3, 1.0e-3f);
    float denom_si = lambda_atm + k_top;

    float d_frac_imp = 0.0f;
    if (has_imp) {
        float bc_m = max(bc_snow_in[i], 0.0f);
        float du_m = max(dust_snow_in[i], 0.0f);
        float k_bc_sn = (f_p5.z > 0.0f) ? f_p5.z : 2.0e5f;
        float k_du_sn = (f_p5.w > 0.0f) ? f_p5.w : 2.0e2f;
        float tau_imp = k_bc_sn * bc_m + k_du_sn * du_m;
        d_frac_imp = 0.45f * (tau_imp / (1.0f + tau_imp));
    }
    float f_sn_ice = tanh(swe_on_ice / 15.0f);
    float w_wet_sn = clamp((t_si - (t_frz - 1.5f)) / 1.5f, 0.0f, 1.0f);
    float alb_sn_v_eff = alb_sn_v - 0.12f * w_wet_sn;
    float alb_sn_n_eff = alb_sn_n - 0.15f * w_wet_sn;
    float w_melt_si = clamp((t_si - (t_frz - 2.0f)) * 0.5f, 0.0f, 1.0f);
    float fp_eff = fp0 * w_melt_si;
    float alb_si_cv = (f_p6.x > 0.0f) ? f_p6.x : alb_si_v;
    float alb_si_cn = (f_p6.y > 0.0f) ? f_p6.y : alb_si_n;
    float si_v_eff = alb_si_cv + w_melt_si * (alb_si_v - alb_si_cv);
    float si_n_eff = alb_si_cn + w_melt_si * (alb_si_n - alb_si_cn);
    float bare_vis = (1.0f - fp_eff) * si_v_eff + fp_eff * 0.27f;
    float bare_nir = (1.0f - fp_eff) * si_n_eff + fp_eff * 0.08f;
    float ice_vis = ((1.0f - f_sn_ice) * bare_vis + f_sn_ice * alb_sn_v_eff) * (1.0f - d_frac_imp);
    float ice_nir = (1.0f - f_sn_ice) * bare_nir + f_sn_ice * alb_sn_n_eff;
    float sw_abs_si = (sw1_d + sw1_f) * (1.0f - ice_vis) + (sw2_d + sw2_f) * (1.0f - ice_nir);

    float res_atm = sw_abs_si + lw_dn - lw_up_si0 - shf_si0 - l_s0 * subl_si0;
    float k_sfc0 = (lambda_atm * k_top) / denom_si;
    float t_eq0 = clamp(t_si + clamp(res_atm / lambda_atm, -30.0f, 30.0f), 140.0f, 320.0f);

    float inv_dt = 1.0f / max(dt, 1.0f);
    float mu_s_lf = 0.054f * 4.0f * l_f0;
    float db0 = max(t_frz - min(tl0, t_frz - 0.5f), 0.5f);
    float db1 = max(t_frz - min(tl1, t_frz - 0.5f), 0.5f);
    float db2 = max(t_frz - min(tl2, t_frz - 0.5f), 0.5f);
    float c0_e = (h_lay * inv_dt) * rho_si * (cp_ice + mu_s_lf / (db0 * db0));
    float c1_e = (h_lay * inv_dt) * rho_si * (cp_ice + mu_s_lf / (db1 * db1));
    float c2_e = (h_lay * inv_dt) * rho_si * (cp_ice + mu_s_lf / (db2 * db2));

    float a0 = c0_e + k_sfc0 + k_int;
    float b0 = -k_int;
    float r0 = c0_e * tl0 + k_sfc0 * t_eq0;
    float a1 = c1_e + 2.0f * k_int;
    float r1 = c1_e * tl1;
    float a2 = c2_e + k_int + k_bot;
    float r2 = c2_e * tl2 + k_bot * t_frz_ocn;

    float w1 = (-k_int) / a0;
    float a1p = a1 - w1 * b0;
    float r1p = r1 - w1 * r0;
    float w2 = (-k_int) / a1p;
    float a2p = a2 - w2 * (-k_int);
    float r2p = r2 - w2 * r1p;

    float tl2_raw = r2p / a2p;
    float tl1_raw = (r1p - (-k_int) * tl2_raw) / a1p;
    float tl0_raw = (r0 - b0 * tl1_raw) / a0;

    float t_si_raw = clamp((res_atm + lambda_atm * t_si + k_top * tl0_raw) / denom_si, 170.0f, 310.0f);
    float si_melt_ex = max(t_si_raw - t_frz, 0.0f);
    bool has_ice_mask = (f_ice > 1.0e-4f);
    float t_si_new = has_ice_mask ? (t_si_raw - si_melt_ex) : t_frz_ocn;
    // Route clamped internal 3-layer sea-ice heat above t_frz into melt energy (HIGH-S7).
    float q_int_melt = has_ice_mask
        ? (f_ice * cp_ice * (m_si * (1.0f / 3.0f)) * (max(tl0_raw - t_frz, 0.0f) + max(tl1_raw - t_frz, 0.0f) + max(tl2_raw - t_frz, 0.0f)))
        : 0.0f;
    float tl0_new = has_ice_mask ? clamp(tl0_raw, 170.0f, t_frz) : t_frz_ocn;
    float tl1_new = has_ice_mask ? clamp(tl1_raw, 170.0f, t_frz) : t_frz_ocn;
    float tl2_new = has_ice_mask ? clamp(tl2_raw, 170.0f, t_frz) : t_frz_ocn;
    float dt_si = t_si_new - t_si;

    float shf_si = shf_si0 + rho_cp_ga * dt_si;
    float subl_si_raw = subl_si0 + rho_sfc * ga_q * dqsi_dT * dt_si;
    float subl_si_cap = (swe_si + m_si) / max(f_ice * dt, 1.0f) + p_sn;
    float subl_si = has_ice_mask ? min(subl_si_raw, subl_si_cap) : subl_si_raw;
    float lhf_si = l_s0 * subl_si;
    float g_oi_up = has_ice_mask ? (k_bot * (t_frz_ocn - tl2_new)) : 0.0f;

    float swe_si_raw = swe_si + f_ice * dt * (p_sn - subl_si);
    float dm_si_subl_ex = max(-swe_si_raw, 0.0f);
    float swe_si_mid = max(swe_si_raw, 0.0f);
    float m_si_avail = max(m_si - dm_si_subl_ex, 0.0f);
    float q_top_melt = f_ice * si_melt_ex * denom_si;
    float q_melt_tot = q_top_melt * dt + q_int_melt;
    float sn_si_melt = min(q_melt_tot / l_f0, swe_si_mid);
    float swe_si_next = swe_si_mid - sn_si_melt;
    float q_rem_melt = max(q_melt_tot - l_f0 * sn_si_melt, 0.0f);

    float cw_ml = rho_sw * cp_sw * h_ml;
    float dt_ml_flux = (dt * ((1.0f - f_ice) * g_down_ow0 - f_ice * g_oi_up))
        / (cw_ml + dt * (1.0f - f_ice) * lambda_ow);
    // Neumaier compensated summation #1
    float y1 = dt_ml_flux + comp0;
    float t_ml_prov = t_ml + y1;
    float comp1 = (fabs(t_ml) >= fabs(y1)) ? ((t_ml - t_ml_prov) + y1) : ((y1 - t_ml_prov) + t_ml);

    // Strict thermodynamic supercooling freezing only (no above-freezing frazil nucleation).
    float e_freeze = cw_ml * max(t_frz_ocn - t_ml_prov, 0.0f);
    float dt_ml_pos = max(t_ml_prov - t_frz_ocn, 0.0f);
    // McPhee (1992) turbulent ocean-ice basal heat exchange without ad-hoc shielding or salinity cliff.
    float u_star_ocn = has_ustar ? clamp(aux_2_in[2u * N + i] * sqrt(max(rho_sfc, 0.1f) / rho_sw), 0.003f, 0.030f) : 0.004f;
    float e_basal_cap = dt * f_ice * rho_sw * cp_sw * c_h_oi * u_star_ocn * dt_ml_pos;
    float e_basal_melt = min(cw_ml * dt_ml_pos, e_basal_cap);
    float m_freeze = e_freeze / l_f0;
    float m_melt = min((e_basal_melt + q_rem_melt) / l_f0, m_si_avail + m_freeze);
    float m_si_next = max(m_si_avail + m_freeze - m_melt, 0.0f);

    // Archimedes snow-ice flooding (Leppäranta, 1983; Bitz & Lipscomb, 1999)
    float rho_sn_fl = 330.0f;
    float excess_sn = has_ice_mask ? max(swe_si_next - ((rho_sw - rho_si) / rho_si) * m_si_next, 0.0f) : 0.0f;
    float dm_sn_fl = min(swe_si_next, (rho_sn_fl / (rho_sw - rho_si + rho_sn_fl)) * excess_sn);
    float dm_sw_fl = ((rho_si - rho_sn_fl) / rho_sn_fl) * dm_sn_fl;
    swe_si_next = max(swe_si_next - dm_sn_fl, 0.0f);
    m_si_next = m_si_next + dm_sn_fl + dm_sw_fl;
    bool need_swe_ow = (m_si_next <= 1.0e-6f) && (swe_si_next > 0.0f);
    float swe_melt_ow = need_swe_ow ? swe_si_next : 0.0f;
    swe_si_next = need_swe_ow ? 0.0f : swe_si_next;

    // Exact water+ice enthalpy closure: cw_ml * dt_ml_lat - l_f0 * (m_si_next + swe_si_next - m_si - swe_si) == q_rem_melt
    float dt_ml_lat = (q_rem_melt + l_f0 * (m_freeze + dm_sw_fl - m_melt - swe_melt_ow)) / cw_ml;
    // Neumaier compensated summation #2
    float y2 = dt_ml_lat + comp1;
    float t_ml_next = t_ml_prov + y2;
    float comp2 = (fabs(t_ml_prov) >= fabs(y2)) ? ((t_ml_prov - t_ml_next) + y2) : ((y2 - t_ml_next) + t_ml_prov);
    float comp_final = (t_ml_prov <= t_frz_ocn || t_ml_next <= t_frz_ocn) ? 0.0f : comp2;

    float shf_ow = shf_ow0 + rho_cp_ga * dt_ml_flux;
    float evap_ow = evap_ow0 + devap_dT * dt_ml_flux;
    float lhf_ow = l_v0 * evap_ow;
    float lw_emit_ow = max(lw_emit_ow0 + dlw_dT * dt_ml_flux, 0.0f);

    float shf_o = (1.0f - f_ice) * shf_ow + f_ice * shf_si;
    float evap_o = (1.0f - f_ice) * evap_ow + f_ice * subl_si;
    float lhf_o = (1.0f - f_ice) * lhf_ow + f_ice * lhf_si;
    float t_si_2 = t_si_new * t_si_new;
    float lw_emit_o = (1.0f - f_ice) * lw_emit_ow + f_ice * (emiss_ocn * sig * (t_si_2 * t_si_2));

    ocn_out[i]           = t_ml_next;
    ocn_out[N + i]       = comp_final;
    ocn_out[2u * N + i]  = m_si_next;
    ocn_out[3u * N + i]  = t_si_new;
    ocn_out[4u * N + i]  = swe_si_next;
    ocn_out[5u * N + i]  = shf_o;
    ocn_out[6u * N + i]  = evap_o;
    ocn_out[7u * N + i]  = lhf_o;
    ocn_out[8u * N + i]  = lw_emit_o;
    ocn_out[9u * N + i]  = tl0_new;
    ocn_out[10u * N + i] = tl1_new;
    ocn_out[11u * N + i] = tl2_new;
    float melt_ice_kg = (sn_si_melt + q_rem_melt / max(l_f0, 1.0f)) / max(f_ice, 1.0e-3f);
    float df_melt = melt_ice_kg / 600.0f;
    float tau_drain = (t_si_new < (t_frz - 1.5f)) ? (3.0f * 86400.0f) : (6.0f * 86400.0f);
    float drain_fac = exp(-max(dt, 1.0f) / tau_drain);
    float fp_next = (m_si_next > 1.0e-6f) ? clamp(fp0 * drain_fac + df_melt, 0.0f, pond_cap) : 0.0f;
    ocn_out[12u * N + i] = fp_next;
    ocn_out[13u * N + i] = f_ice * subl_si;  // sublimation (frost if negative) on the ice share of the cell
}

// =========================================================================
// 25. Fused ML Feature Extraction & Exact Conservation Closure Kernels
// =========================================================================

inline float aoba_log1p(float x) {
    float u = 1.0f + x;
    return (u == 1.0f) ? x : (log(u) * (x / (u - 1.0f)));
}

inline float aoba_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float aoba_softplus(float x) {
    return (x > 20.0f) ? x : aoba_log1p(exp(x));
}

inline float aoba_th_l_from_post_ls(
    float thm, float ex, float qn_raw, float qc_raw, float qi_raw,
    float rv_rd, float l_v0, float l_f0, float cp_d
) {
    float qn0 = max(qn_raw, 0.0f);
    float qc0 = max(qc_raw, 0.0f);
    float qi0 = max(qi_raw, 0.0f);
    float qci0 = qc0 + qi0;
    if (qci0 > qn0) {
        float sc = qn0 / max(qci0, 1.0e-12f);
        qc0 *= sc;
        qi0 *= sc;
    }
    float qv0 = max(qn0 - qc0 - qi0, 0.0f);
    float t_post = (thm * ex) / (1.0f + rv_rd * qv0);
    float t_li0 = t_post - (l_v0 * (qc0 + qi0) + l_f0 * qi0) / cp_d;
    return t_li0 / max(ex, 0.005f);
}

kernel void crm_distill_extract_col(
    device const float* rho_d     [[buffer(0)]],   // [nz, N]
    device const float* theta_m   [[buffer(1)]],   // [nz, N]
    device const float* q_v       [[buffer(2)]],   // [nz, N]
    device const float* q_c       [[buffer(3)]],   // [nz, N]
    device const float* q_i       [[buffer(4)]],   // [nz, N]
    device const float* q_p       [[buffer(5)]],   // [nz, N]
    device const float* u_in      [[buffer(6)]],   // [nz, N]
    device const float* v_in      [[buffer(7)]],   // [nz, N]
    device const float* dz_c      [[buffer(8)]],   // [nz, N]
    device const float* dthm_ls   [[buffer(9)]],   // [nz, N]
    device const float* dqn_ls    [[buffer(10)]],  // [nz, N]
    device const float* q_rad     [[buffer(11)]],  // [nz, N]
    device const float* sfc_7     [[buffer(12)]],  // [7, N]: shf, lhf, u_star, tau_x, tau_y, is_ocean, f_cor
    device const float* struct_m  [[buffer(13)]],  // [N, 16]
    device float* x_out           [[buffer(14)]],  // [N, 17*nz + 23]
    device float* exner_out       [[buffer(15)]],  // [nz, N]
    device float* temp_out        [[buffer(16)]],  // [nz, N]
    constant ulong4& u_pack       [[buffer(17)]],  // [nz, N, d_in, (ccn_1d<<3)|(has_inp_bc<<2)|(has_dust<<1)|has_ccn]
    constant float4& f_c0         [[buffer(18)]],  // [dt, p_ref, r_d, gamma_d]
    constant float4& f_c1         [[buffer(19)]],  // [kappa_d, rv_over_rd, eps_water, e_triple]
    constant float4& f_c2         [[buffer(20)]],  // [t_freeze, t_ice_all, t_liq_all, 0]
    constant float4& f_c3         [[buffer(21)]],  // [l_v0/cp_d, l_s0/cp_d, 0, 0]
    device const float* ccn_aero  [[buffer(22)]],  // [nz, N] or [N] or [1]
    device const float* q_dust_in [[buffer(23)]],  // [nz, N] or [1]
    device const float* inp_bc_in [[buffer(24)]],  // [nz, N] or [1]
    uint grp                      [[threadgroup_position_in_grid]],
    uint lane                     [[thread_position_in_threadgroup]])
{
    uint nz = uint(u_pack.x);
    uint N = uint(u_pack.y);
    uint d_in = uint(u_pack.z);
    uint flags = uint(u_pack.w);
    bool has_ccn = (flags & 1u) != 0u;
    bool has_dust = (flags & 2u) != 0u;
    bool has_inp_bc = (flags & 4u) != 0u;
    bool ccn_is_1d = (flags & 8u) != 0u;
    ulong nz_u = ulong(nz);
    ulong N_u = ulong(N);
    ulong d_in_u = ulong(d_in);
    ulong c0_u = ulong(grp) * 32ul;
    if (c0_u >= N_u) return;
    uint n_valid = (c0_u + 32ul <= N_u) ? 32u : uint(N_u - c0_u);
    ulong c_u = c0_u + ulong(lane);
    bool active = (lane < n_valid);

    float dt = f_c0.x;
    float p_ref = f_c0.y;
    float r_d = f_c0.z;
    float gamma_d = f_c0.w;
    float kappa_d = f_c1.x;
    float rv_rd = f_c1.y;
    float eps_w = f_c1.z;
    float e_tr = f_c1.w;
    float t_frz = f_c2.x;
    float t_ice = f_c2.y;
    float t_liq = f_c2.z;
    float lv_cp = f_c3.x;
    float ls_cp = f_c3.y;
    float gk = gamma_d * kappa_d;
    float inv_pref_rd = r_d / p_ref;
    float inv_t_span = 1.0f / (t_liq - t_ice);

    // 5 x 32x33 bank-conflict-free shared-memory transpose slab (21.1 KB):
    // 100% coalesced reads from [nz, N] and 100% coalesced writes to [N, d_in].
    threadgroup float sm_t[5u * 32u * 33u];
    const uint s_str = 32u * 33u;

    for (uint k0 = 0u; k0 < nz; k0 += 32u) {
        uint klen = (k0 + 32u <= nz) ? 32u : (nz - k0);

        // Group A (5 thermo features: 0=t_li, 1=log_p, 2=th_l, 3=qn_tot, 7=rh)
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                ulong idx = ulong(k0 + dk) * N_u + c_u;
                float r = rho_d[idx];
                float thm = theta_m[idx];
                float qv = q_v[idx];
                float arg = max(r * thm * inv_pref_rd, 1.0e-7f);
                float log2_arg = log2(arg);
                float pres = p_ref * exp2(gamma_d * log2_arg);
                float ex = exp2(gk * log2_arg);
                float temp = ex * thm / (1.0f + rv_rd * qv);
                exner_out[idx] = ex;
                temp_out[idx] = temp;

                float qc_p = max(q_c[idx], 0.0f);
                float qi_p = max(q_i[idx], 0.0f);
                float qn_tot = max(max(qv, 0.0f) + qc_p + qi_p, 0.0f);
                float t_li = clamp(temp - (lv_cp * qc_p + ls_cp * qi_p), 150.0f, 400.0f);
                float th_l = t_li / max(ex, 0.005f);

                float omega = clamp((t_li - t_ice) * inv_t_span, 0.0f, 1.0f);
                float tc = max(t_li, 160.0f) - t_frz;
                float ti = max(t_li, 120.0f);
                float ew = e_tr * exp(17.67f * tc / (tc + 243.50f));
                float ei = e_tr * exp(21.8745584f * (ti - t_frz) / (ti - 7.66f));
                float qsw = eps_w * ew / max(pres - ew, 0.05f * pres);
                float qsi = eps_w * ei / max(pres - ei, 0.05f * pres);
                float qs = clamp(omega * qsw + (1.0f - omega) * qsi, 1.0e-7f, 0.2f);
                float rh = aoba_log1p(clamp(qn_tot / qs, 0.0f, 50.0f));

                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = (t_li - 250.0f) * 0.02f;
                sm_t[1u * s_str + s_off] = (log(max(pres, 1.0f)) - 10.0f) * 0.4f;
                sm_t[2u * s_str + s_off] = (th_l - 320.0f) * 0.0125f;
                sm_t[3u * s_str + s_off] = aoba_log1p(qn_tot * 1.0e3f);
                sm_t[4u * s_str + s_off] = rh;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 0ul * nz_u] = sm_t[0u * s_str + rs];
                x_out[xb + 1ul * nz_u] = sm_t[1u * s_str + rs];
                x_out[xb + 2ul * nz_u] = sm_t[2u * s_str + rs];
                x_out[xb + 3ul * nz_u] = sm_t[3u * s_str + rs];
                x_out[xb + 6ul * nz_u] = 0.0f;
                x_out[xb + 7ul * nz_u] = sm_t[4u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Group B (5 kinematics/forcing features: 8=u, 9=v, 10=dthm_ls, 11=dqn_ls, 6=log1p(q_p*1e3))
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                ulong idx = ulong(k0 + dk) * N_u + c_u;
                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = clamp(u_in[idx] * (1.0f / 30.0f), -4.0f, 4.0f);
                sm_t[1u * s_str + s_off] = clamp(v_in[idx] * (1.0f / 30.0f), -4.0f, 4.0f);
                sm_t[2u * s_str + s_off] = clamp(dthm_ls[idx] * dt, -10.0f, 10.0f);
                sm_t[3u * s_str + s_off] = clamp(dqn_ls[idx] * dt * 1.0e3f, -10.0f, 10.0f);
                sm_t[4u * s_str + s_off] = aoba_log1p(max(q_p[idx], 0.0f) * 1.0e3f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 6ul * nz_u]  = sm_t[4u * s_str + rs];
                x_out[xb + 8ul * nz_u]  = sm_t[0u * s_str + rs];
                x_out[xb + 9ul * nz_u]  = sm_t[1u * s_str + rs];
                x_out[xb + 10ul * nz_u] = sm_t[2u * s_str + rs];
                x_out[xb + 11ul * nz_u] = sm_t[3u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Group C (4 features: 4=log1p(max(qn-qs,0)*1e3), 5=omega_liq(t_li), 12=q_rad scaled, 13=log(dz_c))
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                ulong idx = ulong(k0 + dk) * N_u + c_u;
                float r = rho_d[idx];
                float thm = theta_m[idx];
                float qv = q_v[idx];
                float arg = max(r * thm * inv_pref_rd, 1.0e-7f);
                float log2_arg = log2(arg);
                float pres = p_ref * exp2(gamma_d * log2_arg);
                float ex = exp2(gk * log2_arg);
                float temp = ex * thm / (1.0f + rv_rd * qv);
                float qc_p = max(q_c[idx], 0.0f);
                float qi_p = max(q_i[idx], 0.0f);
                float qn_tot = max(max(qv, 0.0f) + qc_p + qi_p, 0.0f);
                float t_li = clamp(temp - (lv_cp * qc_p + ls_cp * qi_p), 150.0f, 400.0f);
                float omega = clamp((t_li - t_ice) * inv_t_span, 0.0f, 1.0f);
                float tc = max(t_li, 160.0f) - t_frz;
                float ti = max(t_li, 120.0f);
                float ew = e_tr * exp(17.67f * tc / (tc + 243.50f));
                float ei = e_tr * exp(21.8745584f * (ti - t_frz) / (ti - 7.66f));
                float qsw = eps_w * ew / max(pres - ew, 0.05f * pres);
                float qsi = eps_w * ei / max(pres - ei, 0.05f * pres);
                float qs = clamp(omega * qsw + (1.0f - omega) * qsi, 1.0e-7f, 0.2f);
                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = log(max(dz_c[idx], 10.0f) * 2.0e-3f);
                sm_t[1u * s_str + s_off] = clamp(q_rad[idx] * 86400.0f, -30.0f, 30.0f) * 0.1f;
                sm_t[2u * s_str + s_off] = aoba_log1p(max(qn_tot - qs, 0.0f) * 1.0e3f);
                sm_t[3u * s_str + s_off] = omega;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 4ul * nz_u]  = sm_t[2u * s_str + rs];
                x_out[xb + 5ul * nz_u]  = sm_t[3u * s_str + rs];
                x_out[xb + 12ul * nz_u] = sm_t[1u * s_str + rs];
                x_out[xb + 13ul * nz_u] = sm_t[0u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Group D (3 aerosol/INP features: 14=ccn_aero, 15=q_dust, 16=inp_bc)
        if (has_ccn || has_dust || has_inp_bc) {
            if (active) {
                float ccn_1d_val = (has_ccn && ccn_is_1d)
                    ? aoba_log1p(clamp(ccn_aero[c_u] * 1.0e-6f, 0.0f, 5000.0f) * 0.01f)
                    : 0.0f;
                for (uint dk = 0u; dk < klen; ++dk) {
                    ulong idx = ulong(k0 + dk) * N_u + c_u;
                    uint s_off = lane * 33u + dk;
                    sm_t[0u * s_str + s_off] = has_ccn
                        ? (ccn_is_1d ? ccn_1d_val : aoba_log1p(clamp(ccn_aero[idx] * 1.0e-6f, 0.0f, 5000.0f) * 0.01f))
                        : 0.0f;
                    sm_t[1u * s_str + s_off] = has_dust
                        ? aoba_log1p(max(q_dust_in[idx], 0.0f) * 1.0e6f)
                        : 0.0f;
                    sm_t[2u * s_str + s_off] = has_inp_bc
                        ? clamp(inp_bc_in[idx], 0.0f, 2.0f)
                        : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < klen) {
                ulong k_col = ulong(k0 + lane);
                for (uint r = 0u; r < n_valid; ++r) {
                    ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                    uint rs = r * 33u + lane;
                    x_out[xb + 14ul * nz_u] = sm_t[0u * s_str + rs];
                    x_out[xb + 15ul * nz_u] = sm_t[1u * s_str + rs];
                    x_out[xb + 16ul * nz_u] = sm_t[2u * s_str + rs];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                x_out[xb + 14ul * nz_u] = 0.0f;
                x_out[xb + 15ul * nz_u] = 0.0f;
                x_out[xb + 16ul * nz_u] = 0.0f;
            }
        }
    }

    // Surface scalars (7) -> transposed via sm_t for coalesced writes
    if (active) {
        uint s_off = lane * 33u;
        sm_t[s_off + 0u] = clamp(sfc_7[0ul * N_u + c_u] * 5.0e-3f, -5.0f, 5.0f);
        sm_t[s_off + 1u] = clamp(sfc_7[1ul * N_u + c_u] * 5.0e-3f, -5.0f, 5.0f);
        sm_t[s_off + 2u] = clamp(sfc_7[2ul * N_u + c_u] * 2.0f, 0.0f, 5.0f);
        sm_t[s_off + 3u] = clamp(sfc_7[3ul * N_u + c_u] * 5.0f, -5.0f, 5.0f);
        sm_t[s_off + 4u] = clamp(sfc_7[4ul * N_u + c_u] * 5.0f, -5.0f, 5.0f);
        sm_t[s_off + 5u] = sfc_7[5ul * N_u + c_u];
        sm_t[s_off + 6u] = clamp(fabs(sfc_7[6ul * N_u + c_u]) * 1.0e4f, 0.0f, 5.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 7u) {
        ulong fcol = 17ul * nz_u + ulong(lane);
        for (uint r = 0u; r < n_valid; ++r) {
            x_out[(c0_u + ulong(r)) * d_in_u + fcol] = sm_t[r * 33u + lane];
        }
    }
    // Structural memory [N, 16]: copy coalesced across lanes 0..15 for each row r
    if (lane < 16u) {
        ulong fcol = 17ul * nz_u + 7ul + ulong(lane);
        for (uint r = 0u; r < n_valid; ++r) {
            x_out[(c0_u + ulong(r)) * d_in_u + fcol] = struct_m[(c0_u + ulong(r)) * 16ul + ulong(lane)];
        }
    }
}

inline void aoba_qsat_cc_step(
    float t_in,
    float p_ref_v,
    float l_v0,
    float l_f0,
    float cp_d,
    float t_frz,
    float eps_w,
    float e_tr,
    float t_ice_all,
    float inv_t_span_m,
    float r_v_g,
    thread float& qs_out,
    thread float& om_out,
    thread float& leff_out,
    thread float& gam_out
) {
    float tc = clamp(t_in, 180.0f, 340.0f);
    float esw = e_tr * exp(clamp(17.67f * (tc - t_frz) / max(tc - 29.65f, 20.0f), -25.0f, 12.0f));
    float esi = e_tr * exp(clamp(21.875f * (tc - t_frz) / max(tc - 7.66f, 20.0f), -25.0f, 12.0f));
    float om = clamp((tc - t_ice_all) * inv_t_span_m, 0.0f, 1.0f);
    float es = om * esw + (1.0f - om) * esi;
    float qs = clamp(eps_w * es / max(p_ref_v - es, 100.0f), 1.0e-7f, 0.10f);
    float leff = l_v0 + (1.0f - om) * l_f0;
    float gam = 1.0f + (leff / cp_d) * ((leff * qs) / (r_v_g * tc * tc));
    qs_out = qs;
    om_out = om;
    leff_out = leff;
    gam_out = gam;
}

static inline void aoba_qsat_hom_step(
    float t_in,
    float p_ref_v,
    float l_v0,
    float l_f0,
    float cp_d,
    float t_frz,
    float eps_w,
    float e_tr,
    float t_ice_all,
    float r_v_g,
    thread float& qs_out,
    thread float& om_out,
    thread float& leff_out,
    thread float& gam_out,
    thread float& qsi_out,
    thread float& gami_out
) {
    // 4 K homogeneous-freezing transition matching microphysics_6class.py:865 (pure es_w for T >= T_ICE_ALL + 4 K)
    float tc = clamp(t_in, 180.0f, 340.0f);
    float esw = e_tr * exp(clamp(17.67f * (tc - t_frz) / max(tc - 29.65f, 20.0f), -25.0f, 12.0f));
    float esi = e_tr * exp(clamp(21.875f * (tc - t_frz) / max(tc - 7.66f, 20.0f), -25.0f, 12.0f));
    float om = clamp((tc - t_ice_all) * 0.25f, 0.0f, 1.0f);
    float es = om * esw + (1.0f - om) * esi;
    float qs = clamp(eps_w * es / max(p_ref_v - es, 100.0f), 1.0e-7f, 0.10f);
    float leff = l_v0 + (1.0f - om) * l_f0;
    float gam = 1.0f + (leff / cp_d) * ((leff * qs) / (r_v_g * tc * tc));
    float qsi = clamp(eps_w * esi / max(p_ref_v - esi, 100.0f), 1.0e-7f, 0.10f);
    float ls0 = l_v0 + l_f0;
    float gami = 1.0f + (ls0 / cp_d) * ((ls0 * qsi) / (r_v_g * tc * tc));
    qs_out = qs;
    om_out = om;
    leff_out = leff;
    gam_out = gam;
    qsi_out = qsi;
    gami_out = gami;
}

kernel void crm_distill_closure_col(
    device const float* raw_prof     [[buffer(0)]],  // [N, 11, nz] or [11, nz, N] (10-ch legacy safe)
    device const float* raw_scal     [[buffer(1)]],  // [N, 3]
    device const float* rho_d        [[buffer(2)]],  // [nz, N]
    device const float* dz_c         [[buffer(3)]],  // [nz, N]
    device const float* exner        [[buffer(4)]],  // [nz, N]
    device const float* thm_post_ls  [[buffer(5)]],  // [nz, N]
    device const float* qn_post_ls   [[buffer(6)]],  // [nz, N]
    device const float* qp_pre       [[buffer(7)]],  // [nz, N]
    device const float* qc_pre       [[buffer(8)]],  // [nz, N]
    device const float* qi_pre       [[buffer(9)]],  // [nz, N]
    device const float* u_pre        [[buffer(10)]], // [nz, N]
    device const float* v_pre        [[buffer(11)]], // [nz, N]
    device const float* sfc_7        [[buffer(12)]], // [7, N]: [temp_sfc, shf, evap, tau_x, tau_y, buoy_flux_sfc, m_org]
    device float* out_prof           [[buffer(13)]], // [11, nz, N]: 0..8 outputs, 9=p_fall_ice scratch, 10=w_evap scratch
    device float* out_scal           [[buffer(14)]], // [3, N]: [p_rain, p_snow, f_prec]
    constant ulong4& u_dim           [[buffer(15)]], // [nz, N, is_soa | (kl_flag << 8), write out_flux]
    constant float4& f_p0            [[buffer(16)]], // [dt, cp_d, l_v0, l_f0]
    constant float4& f_p1            [[buffer(17)]], // [rv_rd, p_ref, t_frz, eps_w]
    constant float4& f_p2            [[buffer(18)]], // [r_v_gas, e_tr, t_ice_all, t_span_mixed]
    device float* out_flux           [[buffer(19)]], // [15, nz, N] internal water fluxes (WATER_FLUX_PLANES) or dummy
    uint c                           [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint N = uint(u_dim.y);
    bool is_soa = (u_dim.z & 1ul) != 0ul;
    uint kl_raw = uint((u_dim.z >> 8ul) & 0xFFul);
    uint kl = (kl_raw > 0u && kl_raw < nz) ? kl_raw : nz;
    uint n_prof_u = uint((u_dim.z >> 16ul) & 0xFFul);
    if (n_prof_u == 0u) n_prof_u = 11u;
    bool has_flux = (u_dim.w != 0ul);
    if (c >= N || nz == 0u) return;

    float dt = f_p0.x;
    float cp_d = f_p0.y;
    float l_v0 = f_p0.z;
    float l_f0 = f_p0.w;
    float rv_rd = f_p1.x;
    float p_ref = f_p1.y;
    float t_frz = f_p1.z;
    float eps_w = f_p1.w;
    float r_v_g = f_p2.x;
    float e_tr = f_p2.y;
    float t_ice_all = f_p2.z;
    float inv_t_span_m = 1.0f / max(f_p2.w, 1.0f);

    ulong N_u = ulong(N);
    ulong nz_u = ulong(nz);
    ulong c_u = ulong(c);
    ulong rp_base = c_u * ulong(n_prof_u) * nz_u;
    ulong rs_base = c_u * 3ul;
    ulong plane = nz_u * N_u;
    // Hoist SoA/AoS layout strides once per column (avoids per-load ternary branches
    // and avoids CUDA 13.0.2 ptxas 64-bit uniform-register negative-stride miscompilation).
    ulong rp_col_base = is_soa ? c_u : rp_base;
    ulong rp_f_stride = is_soa ? plane : nz_u;
    ulong rp_k_stride = is_soa ? N_u : 1ul;
#define RP_LOAD(f_idx, k_idx) (raw_prof[rp_col_base + ulong(f_idx) * rp_f_stride + ulong(k_idx) * rp_k_stride])

    float shf   = sfc_7[N_u + c_u];
    float evap  = sfc_7[2ul * N_u + c_u];
    float tau_x = sfc_7[3ul * N_u + c_u];
    float tau_y = sfc_7[4ul * N_u + c_u];
    float f_sed_base_logit = raw_scal[rs_base + 0u];
    float sp_p_col = max(aoba_softplus(f_sed_base_logit), 1.0e-4f);
    float v_col_p = sp_p_col * sp_p_col;
    float f_sed = aoba_sigmoid(f_sed_base_logit);
    float f_snw_sig = aoba_sigmoid(raw_scal[rs_base + 1u]);
    float f_prc_sig = aoba_sigmoid(raw_scal[rs_base + 2u]);
    float eta_evap = aoba_sigmoid(RP_LOAD(0u, kl - 1u));

    // Pass 1 (bottom-up over active CRM domain 0..kl-1): conserved streamtube,
    // Galilean-invariant convex eddy exchange, CC + logistic subgrid condensation.
    float m_prev = 0.0f;
    float q_u = 0.0f;
    float th_u = 0.0f;
    float u_u = 0.0f;
    float v_u = 0.0f;
    float fq_below = 0.0f;
    float hf_below = shf * dt;
    float fu_below = tau_x * dt;
    float fv_below = tau_y * dt;
    float q_out_pl_cur = 0.0f;
    float q_ice_pl_cur = 0.0f;
    float dq_det_pl_cur = 0.0f;
    float the_cmax = 0.0f;
    float log_s_acc = 0.0f;

    for (uint k = 0u; k < kl; ++k) {
        ulong idx = ulong(k) * N_u + c_u;
        float s_prev_k = (k == 0u) ? 1.0f : exp(max(log_s_acc, -80.0f));
        if (has_flux) out_flux[13u * plane + idx] = s_prev_k;
        float rp10_k = (n_prof_u >= 11u) ? RP_LOAD(10u, k) : 0.0f;
        float c_sed_p_k = (v_col_p * exp(tanh(rp10_k))) * (dt / max(dz_c[idx], 1.0f));
        log_s_acc += log(max(c_sed_p_k, 1.0e-12f)) - log(1.0f + c_sed_p_k);
        float s_p_k = exp(max(log_s_acc, -80.0f));
        float dm_k = max(rho_d[idx] * dz_c[idx], 1.0e-6f);
        float ex_k = max(exner[idx], 0.005f);
        float ex2_k = ex_k * ex_k;
        float p_env_k = p_ref * ex2_k * ex_k * sqrt(ex_k);

        float qn0 = max(qn_post_ls[idx], 0.0f);
        float qp0 = max(qp_pre[idx], 0.0f);
        float qc0 = max(qc_pre[idx], 0.0f);
        float qi0 = max(qi_pre[idx], 0.0f);
        float qci0 = qc0 + qi0;
        if (qci0 > qn0) {
            float sc = qn0 / max(qci0, 1.0e-12f);
            qc0 *= sc;
            qi0 *= sc;
        }
        float qv0 = max(qn0 - qc0 - qi0, 0.0f);
        float t_pre = (thm_post_ls[idx] * ex_k) / (1.0f + rv_rd * qv0);
        float t_li0 = t_pre - (l_v0 * (qc0 + qi0) + l_f0 * qi0) / cp_d;
        float th_l0 = t_li0 / ex_k;
        float q_tot_k = (k == 0u) ? max(qn0 + (evap * dt) / dm_k, 0.0f) : qn0;
        float om_pre = clamp((t_pre - t_ice_all) * inv_t_span_m, 0.0f, 1.0f);
        float l_eff_pre = l_v0 + (1.0f - om_pre) * l_f0;
        float the_exp_k = th_l0 * exp(min((l_eff_pre * q_tot_k) / max(cp_d * t_pre, 100.0f), 4.0f));
        float the_lin_k = (t_li0 + (l_eff_pre * q_tot_k) / cp_d) / ex_k;
        float the_k = max(the_exp_k, the_lin_k);
        the_cmax = max(the_cmax, the_k);

        float fq_dn_k = 0.0f;
        float fq_up_k = 0.0f;
        float h_int_k = 0.0f;
        float fu_int_k = 0.0f;
        float fv_int_k = 0.0f;
        float q_out_pl_next = 0.0f;
        float q_ice_pl_next = 0.0f;
        float dq_det_pl_next = 0.0f;
        float m_in_k = m_prev;
        float m_out_k = 0.0f;

        if (k + 1u < kl) {
            ulong idx1 = ulong(k + 1u) * N_u + c_u;
            float dm_k1 = max(rho_d[idx1] * dz_c[idx1], 1.0e-6f);
            float ex_k1 = max(exner[idx1], 0.005f);
            float ex2_k1 = ex_k1 * ex_k1;
            float p_env_k1 = p_ref * ex2_k1 * ex_k1 * sqrt(ex_k1);
            float ex_int_k = 0.5f * (ex_k + ex_k1);
            float qn1 = max(qn_post_ls[idx1], 0.0f);
            float qc1 = max(qc_pre[idx1], 0.0f);
            float qi1 = max(qi_pre[idx1], 0.0f);
            if (qc1 + qi1 > qn1) {
                float sc1 = qn1 / max(qc1 + qi1, 1.0e-12f);
                qc1 *= sc1;
                qi1 *= sc1;
            }
            float qv1 = max(qn1 - qc1 - qi1, 0.0f);
            float t_pre1 = (thm_post_ls[idx1] * ex_k1) / (1.0f + rv_rd * qv1);
            float th_l1 = (t_pre1 - (l_v0 * (qc1 + qi1) + l_f0 * qi1) / cp_d) / ex_k1;

            // Parameter-free thermodynamic ascent ceiling (exact ice-liquid theta_e conservation)
            bool can_asc_k = (the_cmax > th_l1);
            float m_max_k = 0.49f * min(dm_k, dm_k1);
            float m_up_k = can_asc_k ? (m_max_k * aoba_sigmoid(RP_LOAD(1u, k))) : 0.0f;
            float m_rem_k = can_asc_k ? max(m_max_k - m_up_k, 0.0f) : 0.0f;
            float m_ret_k = min(m_prev, m_up_k);
            float w_keep_k = (m_up_k > 1.0e-12f) ? clamp(m_ret_k / max(m_up_k, 1.0e-12f), 0.0f, 1.0f) : 0.0f;

            float q_u_mix = w_keep_k * q_u + (1.0f - w_keep_k) * q_tot_k;
            float th_u_mix = w_keep_k * th_u + (1.0f - w_keep_k) * th_l0;
            float u_u_mix = w_keep_k * u_u + (1.0f - w_keep_k) * u_pre[idx];
            float v_u_mix = w_keep_k * v_u + (1.0f - w_keep_k) * v_pre[idx];
            float t_u_dry = clamp(th_u_mix * ex_k1, 180.0f, 340.0f);
            float qs_u0, om_u0, le_u0, gam_u0;
            aoba_qsat_cc_step(t_u_dry, p_env_k1, l_v0, l_f0, cp_d, t_frz, eps_w, e_tr, t_ice_all, inv_t_span_m, r_v_g,
                              qs_u0, om_u0, le_u0, gam_u0);
            float dq_cond1 = clamp((q_u_mix - qs_u0) / gam_u0, 0.0f, q_u_mix);
            float t_u1 = clamp(t_u_dry + (le_u0 / cp_d) * dq_cond1, 180.0f, 340.0f);
            float qs_u1, om_u1, le_u1, gam_u1;
            aoba_qsat_cc_step(t_u1, p_env_k1, l_v0, l_f0, cp_d, t_frz, eps_w, e_tr, t_ice_all, inv_t_span_m, r_v_g,
                              qs_u1, om_u1, le_u1, gam_u1);
            float dq_cond_u = clamp(dq_cond1 + ((q_u_mix - dq_cond1) - qs_u1) / gam_u1, 0.0f, q_u_mix);

            float f_out_u = aoba_sigmoid(RP_LOAD(9u, k + 1u));
            float dq_out_u = f_out_u * dq_cond_u;
            float dq_det_u = (1.0f - f_out_u) * dq_cond_u;
            float q_u_next = max(q_u_mix - dq_out_u, 0.0f);
            float l_out_u = l_v0 + f_sed * (1.0f - om_u1) * l_f0;
            float th_u_next = th_u_mix + (l_out_u / (cp_d * ex_k1)) * dq_out_u;

            fq_dn_k = m_up_k * (q_u_mix - qn1);
            fq_up_k = m_up_k * (q_u_next - qn1);
            float h_pl_k = m_up_k * cp_d * (th_u_mix - th_l1) * ex_int_k;
            float h_eddy_k = m_rem_k * aoba_sigmoid(RP_LOAD(0u, k)) * cp_d * max(th_l0 - th_l1, 0.0f) * ex_int_k;
            h_int_k = h_pl_k + h_eddy_k;
            fu_int_k = m_up_k * (u_u_mix - u_pre[idx1]);
            fv_int_k = m_up_k * (v_u_mix - v_pre[idx1]);

            float inv_dm1 = 1.0f / dm_k1;
            q_out_pl_next = (m_up_k * dq_out_u) * inv_dm1;
            q_ice_pl_next = (m_up_k * dq_out_u * (1.0f - om_u1)) * inv_dm1;
            dq_det_pl_next = dq_det_u;
            m_out_k = m_up_k;

            if (has_flux) {
                out_flux[1u * plane + idx] = m_up_k;
                out_flux[2u * plane + idx] = w_keep_k;
                out_flux[3u * plane + idx] = dq_cond_u;
                out_flux[4u * plane + idx] = dq_out_u;
                out_flux[5u * plane + idx] = t_u1;
            }
            m_prev = m_up_k;
            q_u = q_u_next;
            th_u = th_u_next;
            u_u = u_u_mix;
            v_u = v_u_mix;
        } else if (has_flux) {
            for (ulong f = 1ul; f < 6ul; ++f) out_flux[f * plane + idx] = 0.0f;
        }

        float inv_dm_k = 1.0f / dm_k;
        float inv_cp_dm_k = 1.0f / (cp_d * dm_k);
        float qn_tr = max(q_tot_k + (fq_below - fq_dn_k) * inv_dm_k, 0.0f);
        float d_temp_tr = (hf_below - h_int_k) * inv_cp_dm_k;
        out_prof[6u * plane + idx] = u_pre[idx] + (fu_below - fu_int_k) * inv_dm_k;
        out_prof[7u * plane + idx] = v_pre[idx] + (fv_below - fv_int_k) * inv_dm_k;

        float t_li_star = t_li0 + d_temp_tr + (l_v0 * q_out_pl_cur + l_f0 * s_p_k * q_ice_pl_cur) / cp_d;
        float t_g0 = clamp(t_pre + d_temp_tr, 180.0f, 340.0f);
        float qs_g0, om_g0, le_g0, gam_g0, qsi_tmp, gami_tmp;
        aoba_qsat_hom_step(t_g0, p_env_k, l_v0, l_f0, cp_d, t_frz, eps_w, e_tr, t_ice_all, r_v_g,
                           qs_g0, om_g0, le_g0, gam_g0, qsi_tmp, gami_tmp);
        float q_g0 = clamp((t_g0 - t_li_star) * (cp_d / le_g0), 0.0f, qn_tr);
        float q_eq1 = clamp(q_g0 + ((qn_tr - q_g0) - qs_g0) / gam_g0, 0.0f, qn_tr);
        float t_1 = clamp(t_li_star + (le_g0 / cp_d) * q_eq1, 180.0f, 340.0f);
        float qs1, om1, le1, gam1;
        aoba_qsat_hom_step(t_1, p_env_k, l_v0, l_f0, cp_d, t_frz, eps_w, e_tr, t_ice_all, r_v_g,
                           qs1, om1, le1, gam1, qsi_tmp, gami_tmp);
        float q_eq2 = clamp(q_eq1 + ((qn_tr - q_eq1) - qs1) / gam1, 0.0f, qn_tr);
        float t_2 = clamp(t_li_star + (le1 / cp_d) * q_eq2, 180.0f, 340.0f);
        float qs2, om2, le2, gam2;
        aoba_qsat_hom_step(t_2, p_env_k, l_v0, l_f0, cp_d, t_frz, eps_w, e_tr, t_ice_all, r_v_g,
                           qs2, om2, le2, gam2, qsi_tmp, gami_tmp);
        float q_eq = clamp(q_eq2 + ((qn_tr - q_eq2) - qs2) / gam2, 0.0f, qn_tr);
        float t_eq = clamp(t_li_star + (le2 / cp_d) * q_eq, 180.0f, 340.0f);
        float qs_eq, om_eq, le_eq, gam_eq, qs_i_eq, gam_i_eq;
        aoba_qsat_hom_step(t_eq, p_env_k, l_v0, l_f0, cp_d, t_frz, eps_w, e_tr, t_ice_all, r_v_g,
                           qs_eq, om_eq, le_eq, gam_eq, qs_i_eq, gam_i_eq);

        // Exact convex-hull feasible subgrid condensate interval [q_eq, q_cap] (RH <= 50% -> q_eq)
        // with Smith (1990) cubic small-cloud scaling alpha = sigmoid(rp[3])^3 (zero exp(-1/x) gradient death).
        float q_cap_sub = min(qn_tr, max(q_eq, max(qn_tr - 0.5f * qs_eq, 0.0f) / gam_eq));
        float sig_sub = aoba_sigmoid(RP_LOAD(3u, k));
        float alpha_sub = sig_sub * sig_sub * sig_sub;
        float q_cond_tot = q_eq + alpha_sub * max(q_cap_sub - q_eq, 0.0f);
        if (q_cond_tot <= 1.0e-9f) q_cond_tot = 0.0f;
        float qv_pre_ev = max(qn_tr - q_cond_tot, 0.0f);

        float f_ice_nn = aoba_sigmoid(RP_LOAD(4u, k));
        float f_ice = (t_eq <= t_ice_all) ? 1.0f : ((t_eq >= t_frz) ? 0.0f : f_ice_nn);
        float f_fall = aoba_sigmoid(RP_LOAD(2u, k));
        float q_out_strat = f_fall * q_cond_tot;
        float q_cld = max(q_cond_tot - q_out_strat, 0.0f);
        float qc_n = q_cld * (1.0f - f_ice);
        float qi_n = q_cld * f_ice;
        float f_cld_cap = (q_cld > (2.0e-7f / 32.0f)) ? clamp(q_cld / 3.0e-6f, 0.0f, 1.0f) : 0.0f;
        float f_cld_k = f_cld_cap * aoba_sigmoid(RP_LOAD(7u, k));

        float qp_avail = qp0 + q_out_strat + q_out_pl_cur;
        float m_p_loc_k = dm_k * qp_avail;
        float p_fall_k = s_p_k * m_p_loc_k;
        float p_fall_ice_k = dm_k * s_p_k * (q_out_strat * f_ice + q_ice_pl_cur);

        float d_temp_lat_pre = (l_v0 * ((qc_n + qi_n - qc0 - qi0) + q_out_strat + q_out_pl_cur)
                              + l_f0 * ((qi_n - qi0) + p_fall_ice_k * inv_dm_k)) / cp_d;
        float t_base_k = t_pre + d_temp_tr + d_temp_lat_pre;
        float w_wb_rain_k = dm_k * (max(qs_eq - qv_pre_ev, 0.0f) / gam_eq);
        float w_wb_ice_k = dm_k * (max(qs_i_eq - qv_pre_ev, 0.0f) / gam_i_eq);

        out_prof[0u * plane + idx] = t_base_k;
        out_prof[1u * plane + idx] = p_fall_k;
        out_prof[2u * plane + idx] = m_p_loc_k;
        out_prof[3u * plane + idx] = qv_pre_ev;
        out_prof[4u * plane + idx] = qc_n;
        out_prof[5u * plane + idx] = qi_n;
        out_prof[8u * plane + idx] = f_cld_k;
        out_prof[9u * plane + idx] = p_fall_ice_k;
        out_prof[10u * plane + idx] = w_wb_rain_k;
        out_prof[11u * plane + idx] = w_wb_ice_k;

        if (has_flux) {
            out_flux[0u * plane + idx] = q_tot_k;
            out_flux[6u * plane + idx] = q_cond_tot;
            out_flux[7u * plane + idx] = q_out_strat;
            out_flux[8u * plane + idx] = p_fall_k;
            out_flux[10u * plane + idx] = t_eq;
        }

        fq_below = fq_up_k;
        hf_below = h_int_k;
        fu_below = fu_int_k;
        fv_below = fv_int_k;
        q_out_pl_cur = q_out_pl_next;
        q_ice_pl_cur = q_ice_pl_next;
        dq_det_pl_cur = dq_det_pl_next;
    }

    // Pass 1b: Unconstrained implicit down-gradient momentum diffusion (conservation-only,
    // zero can_ascend gate, zero 0.49 CFL cap) using increment-form Thomas solve + exact
    // telescoping flux reconstruction for float32 horizontal-momentum conservation.
    if (kl >= 2u && kl <= 128u) {
        float c_tri[128];
        float d_tri[128];
        float u_tmp_m[128];
        for (uint comp = 0u; comp < 2u; ++comp) {
            uint plane_uv = (comp == 0u) ? 6u : 7u;
            uint rp_ch = (comp == 0u) ? 5u : 6u;
            float dm_cur = max(rho_d[c_u] * dz_c[c_u], 1.0e-6f);
            float u_cur = out_prof[plane_uv * plane + c_u];
            float g_prev = 0.0f;
            float u_prev_m = u_cur;
            float c_prev = 0.0f;
            float d_prev = 0.0f;
            for (uint k = 0u; k < kl; ++k) {
                ulong idx_k = ulong(k) * N_u + c_u;
                float dm_nxt = 0.0f;
                float u_nxt = u_cur;
                float g_next = 0.0f;
                if (k + 1u < kl) {
                    ulong idx_n = ulong(k + 1u) * N_u + c_u;
                    dm_nxt = max(rho_d[idx_n] * dz_c[idx_n], 1.0e-6f);
                    u_nxt = out_prof[plane_uv * plane + idx_n];
                    float sp_g = aoba_softplus(RP_LOAD(rp_ch, k));
                    g_next = min(dm_cur, dm_nxt) * (sp_g * sp_g);
                }
                float inv_dm_k = 1.0f / dm_cur;
                float a_k = (k > 0u) ? (-g_prev * inv_dm_k) : 0.0f;
                float c_k = (k + 1u < kl) ? (-g_next * inv_dm_k) : 0.0f;
                float b_k = 1.0f - a_k - c_k;
                float rhs_k = (g_next * (u_nxt - u_cur) - g_prev * (u_cur - u_prev_m)) * inv_dm_k;
                if (k == 0u) {
                    float inv_b = 1.0f / b_k;
                    c_prev = c_k * inv_b;
                    d_prev = rhs_k * inv_b;
                } else {
                    float inv_den = 1.0f / (b_k - a_k * c_prev);
                    c_prev = (k + 1u < kl) ? (c_k * inv_den) : 0.0f;
                    d_prev = (rhs_k - a_k * d_prev) * inv_den;
                }
                c_tri[k] = c_prev;
                d_tri[k] = d_prev;
                g_prev = g_next;
                u_prev_m = u_cur;
                dm_cur = dm_nxt;
                u_cur = u_nxt;
            }
            float du_sol = d_tri[kl - 1u];
            u_tmp_m[kl - 1u] = du_sol;
            for (int ki = int(kl) - 2; ki >= 0; --ki) {
                uint k = uint(ki);
                du_sol = d_tri[k] - c_tri[k] * du_sol;
                u_tmp_m[k] = du_sol;
            }
            float f_tel_prev = 0.0f;
            float dm_t_cur = max(rho_d[c_u] * dz_c[c_u], 1.0e-6f);
            float u_orig_cur = out_prof[plane_uv * plane + c_u];
            for (uint k = 0u; k < kl; ++k) {
                ulong idx_k = ulong(k) * N_u + c_u;
                float dm_t_nxt = 0.0f;
                float u_orig_nxt = u_orig_cur;
                float f_tel_cur = 0.0f;
                if (k + 1u < kl) {
                    ulong idx_n = ulong(k + 1u) * N_u + c_u;
                    dm_t_nxt = max(rho_d[idx_n] * dz_c[idx_n], 1.0e-6f);
                    u_orig_nxt = out_prof[plane_uv * plane + idx_n];
                    float sp_gk = aoba_softplus(RP_LOAD(rp_ch, k));
                    float g_k = min(dm_t_cur, dm_t_nxt) * (sp_gk * sp_gk);
                    f_tel_cur = g_k * ((u_orig_cur - u_orig_nxt) + (u_tmp_m[k] - u_tmp_m[k + 1u]));
                }
                out_prof[plane_uv * plane + idx_k] = u_orig_cur + (f_tel_prev - f_tel_cur) / dm_t_cur;
                f_tel_prev = f_tel_cur;
                dm_t_cur = dm_t_nxt;
                u_orig_cur = u_orig_nxt;
            }
        }
    }

    float r8_sum = 0.0f;
    for (uint k8 = 0u; k8 < kl; ++k8) { r8_sum += RP_LOAD(8u, k8); }
    float r8_mean = r8_sum / float(kl);
    float sp_i_col = max(aoba_softplus(r8_mean), 1.0e-4f);
    float v_col_i = sp_i_col * sp_i_col;

    // Pass 2 (top-down over 0..kl-1): implicit cloud-ice sedimentation + clear-sky sublimation + Stefan melting,
    // followed by wet-bulb precipitation evaporation, Stefan melting, exact enthalpy & theta_m update
    float p_down = 0.0f;
    float pi_down = 0.0f;
    float f_sed_i_down = 0.0f;
    float f_sed_p_down = 0.0f;
    for (int ki = int(kl) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        ulong idx = ulong(k) * N_u + c_u;
        float dm_k = max(rho_d[idx] * dz_c[idx], 1.0e-6f);
        float inv_dm_k = 1.0f / dm_k;
        float inv_cp_dm_k = 1.0f / (cp_d * dm_k);
        float ex_k = max(exner[idx], 0.005f);

        float rp10_k = (n_prof_u >= 11u) ? RP_LOAD(10u, k) : 0.0f;
        float c_sed_p_k = (v_col_p * exp(tanh(rp10_k))) * (dt / max(dz_c[idx], 1.0f));
        float m_p_avail_k = out_prof[2u * plane + idx] + f_sed_p_down;
        float m_p_stay_k = m_p_avail_k / (1.0f + c_sed_p_k);
        float f_sed_p_out = m_p_avail_k - m_p_stay_k;
        f_sed_p_down = f_sed_p_out;
        out_prof[2u * plane + idx] = m_p_stay_k * inv_dm_k;

        float t_base_k = out_prof[0u * plane + idx];
        float p_fall_k = out_prof[1u * plane + idx];
        float pib = pi_down + out_prof[9u * plane + idx];
        float w_wb_rain_k = out_prof[10u * plane + idx];
        float w_wb_ice_k = out_prof[11u * plane + idx];
        float qv_pre_ev = out_prof[3u * plane + idx];
        float qc_pre_sed = out_prof[4u * plane + idx];
        float qi_pre_sed = out_prof[5u * plane + idx];

        float m_i_local = dm_k * qi_pre_sed;
        float m_i_avail = m_i_local + f_sed_i_down;
        float c_sed_k = (v_col_i * exp(tanh(RP_LOAD(8u, k) - r8_mean))) * (dt / max(dz_c[idx], 1.0f));
        float m_i_stay = m_i_avail / (1.0f + c_sed_k);
        float f_sed_i_out = m_i_avail - m_i_stay;
        f_sed_i_down = f_sed_i_out;
        float m_i_gain = max(m_i_stay - m_i_local, 0.0f);
        // Grid-mean max(q_sat,i - q_v, 0) already embeds clear-sky fraction (1 - f_cld).
        float w_sub_i = w_wb_ice_k;
        float dm_sub_i = (m_i_gain > 1.0e-12f && w_sub_i > 1.0e-12f)
            ? ((m_i_gain * w_sub_i) / max(m_i_gain + w_sub_i, 1.0e-12f)) : 0.0f;
        float m_i_after_sub = max(m_i_stay - dm_sub_i, 0.0f);
        float t_after_sub = t_base_k - ((l_v0 + l_f0) * dm_sub_i) * inv_cp_dm_k;
        float m_melt_i_cap = (l_f0 > 1.0e-6f) ? ((cp_d * dm_k / l_f0) * max(t_after_sub - t_frz, 0.0f)) : 0.0f;
        float dm_melt_i = min(m_i_after_sub, m_melt_i_cap);
        float qi_n = max(m_i_after_sub - dm_melt_i, 0.0f) * inv_dm_k;
        float qc_n = qc_pre_sed;
        float qv_after_sed = qv_pre_ev + dm_sub_i * inv_dm_k;
        float t_base_sed = t_after_sub - (l_f0 * dm_melt_i) * inv_cp_dm_k;
        float q_cld_fin = qc_n + qi_n;
        float f_cld_cap_fin = (q_cld_fin > (2.0e-7f / 32.0f)) ? clamp(q_cld_fin / 3.0e-6f, 0.0f, 1.0f) : 0.0f;
        float f_cld_fin = f_cld_cap_fin * aoba_sigmoid(RP_LOAD(7u, k));
        float w_wb_rem = max(w_wb_rain_k - dm_sub_i, 0.0f);
        // Grid-mean (q_sat,eq - q_v) already embeds clear-sky fraction (1 - f_cld).
        float w_evap_k = eta_evap * w_wb_rem;

        // Melted falling cloud ice enters liquid precipitation before subcloud evaporation
        float pb = p_down + p_fall_k + dm_melt_i;
        float dm_evap = (pb > 1.0e-12f && w_evap_k > 1.0e-12f) ? ((pb * w_evap_k) / max(pb + w_evap_k, 1.0e-12f)) : 0.0f;
        float f_ice_p = (pb > 1.0e-12f) ? clamp(pib / max(pb, 1.0e-12f), 0.0f, 1.0f) : 0.0f;
        float dm_sub_ice = dm_evap * f_ice_p;
        float p_after = max(pb - dm_evap, 0.0f);
        float pi_after = max(pib - dm_sub_ice, 0.0f);
        float t_after = t_base_sed - (l_v0 * dm_evap + l_f0 * dm_sub_ice) * inv_cp_dm_k;
        float m_melt_cap = (l_f0 > 1.0e-6f) ? ((cp_d * dm_k / l_f0) * max(t_after - t_frz, 0.0f)) : 0.0f;
        float dm_melt = min(pi_after, m_melt_cap);
        float dq_evap_k = dm_evap * inv_dm_k;
        float dt_em_k = -(l_v0 * dm_evap + l_f0 * (dm_sub_ice + dm_melt)) * inv_cp_dm_k;
        p_down = p_after;
        pi_down = max(pi_after - dm_melt, 0.0f);

        float qv_new = qv_after_sed + dq_evap_k;
        float qn_new = qv_new + qc_n + qi_n;
        float qn0 = max(qn_post_ls[idx], 0.0f);
        float qc0 = max(qc_pre[idx], 0.0f);
        float qi0 = max(qi_pre[idx], 0.0f);
        if (qc0 + qi0 > qn0) {
            float sc = qn0 / max(qc0 + qi0, 1.0e-12f);
            qc0 *= sc;
            qi0 *= sc;
        }
        float qv0 = max(qn0 - qc0 - qi0, 0.0f);
        float t_pre = (thm_post_ls[idx] * ex_k) / (1.0f + rv_rd * qv0);

        if (k == 0u) {
            float t_0_pre_i0 = t_base_sed + dt_em_k;
            float m_melt_i0_cap = (l_f0 > 1.0e-6f) ? ((cp_d * dm_k / l_f0) * max(t_0_pre_i0 - t_frz, 0.0f)) : 0.0f;
            float dm_melt_i0 = min(f_sed_i_out, m_melt_i0_cap);
            p_down += f_sed_i_out;
            pi_down += max(f_sed_i_out - dm_melt_i0, 0.0f);
            dt_em_k -= (l_f0 * dm_melt_i0) * inv_cp_dm_k;

            float ex2_0 = ex_k * ex_k;
            float p_env_0 = p_ref * ex2_0 * ex_k * sqrt(ex_k);
            float qs_frz_0 = eps_w * e_tr / max(p_env_0 - e_tr, 100.0f);
            float tw_0 = (t_base_sed + dt_em_k - t_frz) - (l_v0 / cp_d) * max(qs_frz_0 - qv_new, 0.0f);
            float dm_frz_0 = (tw_0 <= 0.0f) ? (f_snw_sig * max(p_down - pi_down, 0.0f)) : 0.0f;
            float p_snow_mass = pi_down + dm_frz_0;
            float p_rain_mass = max(p_down - p_snow_mass, 0.0f);
            out_scal[c_u]             = p_rain_mass / dt;
            out_scal[N_u + c_u]       = p_snow_mass / dt;
            out_scal[2ul * N_u + c_u] = (p_down > 1.0e-12f) ? f_prc_sig : 0.0f;
            dt_em_k += (l_f0 * dm_frz_0) * inv_cp_dm_k;
        }
        float d_temp_tot = (t_base_sed - t_pre) + dt_em_k;

        float d_thm_exact = (d_temp_tot * (1.0f + rv_rd * qv_new) + t_pre * rv_rd * (qv_new - qv0)) / ex_k;
        out_prof[0u * plane + idx] = clamp(thm_post_ls[idx] + d_thm_exact, 150.0f, 50000.0f);
        out_prof[1u * plane + idx] = qn_new;
        out_prof[3u * plane + idx] = qv_new;
        out_prof[4u * plane + idx] = qc_n;
        out_prof[5u * plane + idx] = qi_n;
        out_prof[8u * plane + idx] = f_cld_fin;
        if (has_flux) {
            float spv = out_flux[13u * plane + idx];
            out_flux[9u * plane + idx] = dq_evap_k;
            out_flux[11u * plane + idx] = f_cld_fin;
            out_flux[12u * plane + idx] = f_sed_i_out;
            out_flux[13u * plane + idx] = (1.0f - spv) * f_sed_p_out;
            out_flux[14u * plane + idx] = dm_melt_i;
        }
    }

    // Above the Teacher 3D CRM rigid lid (kl..nz-1): exact identity matching _advance_quiescent_crm_lid_pure
    for (uint k = kl; k < nz; ++k) {
        ulong idx = ulong(k) * N_u + c_u;
        float qn0 = max(qn_post_ls[idx], 0.0f);
        float qp0 = max(qp_pre[idx], 0.0f);
        float qc0 = max(qc_pre[idx], 0.0f);
        float qi0 = max(qi_pre[idx], 0.0f);
        float qci0 = qc0 + qi0;
        if (qci0 > qn0) {
            float sc = qn0 / max(qci0, 1.0e-12f);
            qc0 *= sc;
            qi0 *= sc;
        }
        float qv0 = max(qn0 - qc0 - qi0, 0.0f);
        out_prof[0u * plane + idx] = thm_post_ls[idx];
        out_prof[1u * plane + idx] = qn0;
        out_prof[2u * plane + idx] = qp0;
        out_prof[3u * plane + idx] = qv0;
        out_prof[4u * plane + idx] = qc0;
        out_prof[5u * plane + idx] = qi0;
        out_prof[6u * plane + idx] = u_pre[idx];
        out_prof[7u * plane + idx] = v_pre[idx];
        out_prof[8u * plane + idx] = 0.0f;
        out_prof[9u * plane + idx] = 0.0f;
        out_prof[10u * plane + idx] = 0.0f;
        out_prof[11u * plane + idx] = 0.0f;
        if (has_flux) {
            // No water moves here, but its amount and temperature are still needed (isotope ratios)
            float t_lid = thm_post_ls[idx] * max(exner[idx], 0.005f) / (1.0f + rv_rd * qv0);
            for (ulong f = 1ul; f < 15ul; ++f) out_flux[f * plane + idx] = 0.0f;
            out_flux[0u * plane + idx] = qn0;
            out_flux[5u * plane + idx] = t_lid;
            out_flux[10u * plane + idx] = t_lid;
        }
    }
#undef RP_LOAD
}
kernel void rad_distill_extract_col(
    device const float* pres_c     [[buffer(0)]],   // [nz, M]
    device const float* temp_c     [[buffer(1)]],   // [nz, M]
    device const float* dz_c       [[buffer(2)]],   // [nz, M] or [nz, M/cell_sub]
    device const float* rho_d_c    [[buffer(3)]],   // [nz, M]
    device const float* qv_c       [[buffer(4)]],   // [nz, M]
    device const float* qc_c       [[buffer(5)]],   // [nz, M]
    device const float* qi_c       [[buffer(6)]],   // [nz, M]
    device const float* o3_c       [[buffer(7)]],   // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* q_dust_c   [[buffer(8)]],   // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* tau_aero_c [[buffer(9)]],   // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* sfc_8      [[buffer(10)]],  // [8, M]: t_sfc, alb_vd, alb_vf, alb_nd, alb_nf, emiss, mu0, s_toa
    device float* x_out            [[buffer(11)]],  // [M, 14*nz + 16]
    device float* cp_layer_out     [[buffer(12)]],  // [nz, M]
    device float* s_inc_out        [[buffer(13)]],  // [M]
    constant ulong4& u_pack        [[buffer(14)]],  // [nz, M, d_in, flags (cell_sub<<20)]
    constant float4& f_p0          [[buffer(15)]],  // [cp_d, cp_v, co2_f, ch4_f]
    constant float4& f_p1          [[buffer(16)]],  // [n2o_f, cfc12_f, log_re_l_scal, log_re_i_scal]
    device const float* tau_abs_c  [[buffer(17)]],  // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* asym_sw_c  [[buffer(18)]],  // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* tau_lw_c   [[buffer(19)]],  // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* re_liq_c   [[buffer(20)]],  // [nz, M] or [nz, M/cell_sub] or [1]
    device const float* re_ice_c   [[buffer(21)]],  // [nz, M] or [nz, M/cell_sub] or [1]
    uint grp                       [[threadgroup_position_in_grid]],
    uint lane                      [[thread_position_in_threadgroup]])
{
    uint nz = uint(u_pack.x);
    uint M = uint(u_pack.y);
    uint d_in = uint(u_pack.z);
    uint flags = uint(u_pack.w);
    bool has_o3      = (flags & 1u) != 0u;
    bool has_dust    = (flags & 2u) != 0u;
    bool has_aero    = (flags & 4u) != 0u;
    bool dz_cell     = (flags & 8u) != 0u;
    bool o3_cell     = (flags & 16u) != 0u;
    bool dust_cell   = (flags & 32u) != 0u;
    bool aero_cell   = (flags & 64u) != 0u;
    bool has_abs_sw  = (flags & 128u) != 0u;
    bool has_asym_sw = (flags & 256u) != 0u;
    bool has_aero_lw = (flags & 512u) != 0u;
    bool has_rel_arr = (flags & 1024u) != 0u;
    bool has_rei_arr = (flags & 2048u) != 0u;
    bool abs_cell    = (flags & 4096u) != 0u;
    bool asym_cell   = (flags & 8192u) != 0u;
    bool alw_cell    = (flags & 16384u) != 0u;
    bool rel_cell    = (flags & 32768u) != 0u;
    bool rei_cell    = (flags & 65536u) != 0u;
    uint cell_sub    = max(flags >> 20u, 1u);
    float log_re_l_s = f_p1.z;
    float log_re_i_s = f_p1.w;
    uint M_cell     = M / cell_sub;
    uint c0 = grp * 32u;
    if (c0 >= M) return;
    uint n_valid = (c0 + 32u <= M) ? 32u : (M - c0);
    uint c = c0 + lane;
    uint c_cell = c / cell_sub;
    bool active = (lane < n_valid);

    // 2 x 32x33 bank-conflict-free shared-memory transpose slab (8.4 KB):
    // triples GPU core occupancy on Apple Silicon vs 21.1 KB while staying 100% coalesced.
    threadgroup float sm_t[2u * 32u * 33u];
    const uint s_str = 32u * 33u;

    float cp_d = f_p0.x;
    (void)f_p0.y; // cp_v unused (dry-air enthalpy unification)
    float cwp_tot = 0.0f;

    ulong nz_u = ulong(nz);
    ulong M_u = ulong(M);
    ulong d_in_u = ulong(d_in);
    ulong c0_u = ulong(c0);
    // Low-register threadgroup transpose...
    for (uint k0 = 0u; k0 < nz; k0 += 32u) {
        uint klen = (k0 + 32u <= nz) ? 32u : (nz - k0);

        // Pair 0: T, log(p)
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                ulong idx = ulong(k0 + dk) * M_u + ulong(c);
                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = clamp((temp_c[idx] - 250.0f) * 0.02f, -5.0f, 5.0f);
                sm_t[1u * s_str + s_off] = clamp((log(max(pres_c[idx], 1.0f)) - 10.0f) * 0.4f, -5.0f, 5.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 0ul * nz_u] = sm_t[0u * s_str + rs];
                x_out[xb + 1ul * nz_u] = sm_t[1u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pair 1: qv, dm + cp_layer_out
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                uint k = k0 + dk;
                ulong idx = ulong(k) * M_u + ulong(c);
                ulong dz_idx = dz_cell ? (ulong(k) * ulong(M_cell) + ulong(c_cell)) : idx;
                float qv = max(qv_c[idx], 0.0f);
                float dm = max(rho_d_c[idx] * dz_c[dz_idx], 1.0e-6f);
                cp_layer_out[idx] = cp_d * dm;
                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = aoba_log1p(qv * 1.0e3f);
                sm_t[1u * s_str + s_off] = aoba_log1p(dm * 1.0e-3f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 2ul * nz_u] = sm_t[0u * s_str + rs];
                x_out[xb + 5ul * nz_u] = sm_t[1u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pair 2: qc, qi + cwp_tot
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                uint k = k0 + dk;
                ulong idx = ulong(k) * M_u + ulong(c);
                ulong dz_idx = dz_cell ? (ulong(k) * ulong(M_cell) + ulong(c_cell)) : idx;
                float qc = max(qc_c[idx], 0.0f);
                float qi = max(qi_c[idx], 0.0f);
                float dm = max(rho_d_c[idx] * dz_c[dz_idx], 1.0e-6f);
                cwp_tot += (qc + qi) * dm;
                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = aoba_log1p(qc * 1.0e4f);
                sm_t[1u * s_str + s_off] = aoba_log1p(qi * 1.0e4f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 3ul * nz_u] = sm_t[0u * s_str + rs];
                x_out[xb + 4ul * nz_u] = sm_t[1u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pair 3: o3, dust
        if (active) {
            for (uint dk = 0u; dk < klen; ++dk) {
                uint k = k0 + dk;
                ulong idx = ulong(k) * M_u + ulong(c);
                ulong cidx = ulong(k) * ulong(M_cell) + ulong(c_cell);
                uint s_off = lane * 33u + dk;
                sm_t[0u * s_str + s_off] = has_o3   ? aoba_log1p(max(o3_c[o3_cell ? cidx : idx], 0.0f) * 1.0e6f) : 0.0f;
                sm_t[1u * s_str + s_off] = has_dust ? aoba_log1p(max(q_dust_c[dust_cell ? cidx : idx], 0.0f) * 1.0e6f) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                uint rs = r * 33u + lane;
                x_out[xb + 6ul * nz_u] = sm_t[0u * s_str + rs];
                x_out[xb + 7ul * nz_u] = sm_t[1u * s_str + rs];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Feature 8: aerosol optical depth (skip shared-memory round-trip when absent)
        if (has_aero) {
            if (active) {
                for (uint dk = 0u; dk < klen; ++dk) {
                    uint k = k0 + dk;
                    ulong aidx = aero_cell ? (ulong(k) * ulong(M_cell) + ulong(c_cell)) : (ulong(k) * M_u + ulong(c));
                    sm_t[lane * 33u + dk] = aoba_log1p(max(tau_aero_c[aidx], 0.0f) * 10.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < klen) {
                ulong k_col = ulong(k0 + lane);
                for (uint r = 0u; r < n_valid; ++r) {
                    x_out[(c0_u + ulong(r)) * d_in_u + k_col + 8ul * nz_u] = sm_t[r * 33u + lane];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                x_out[(c0_u + ulong(r)) * d_in_u + k_col + 8ul * nz_u] = 0.0f;
            }
        }

        // Pair 4: 9=tau_aero_abs_sw, 10=asym_aero_sw (gated on tau_aero_sw > 1e-9)
        if (has_abs_sw || (has_asym_sw && has_aero)) {
            if (active) {
                for (uint dk = 0u; dk < klen; ++dk) {
                    uint k = k0 + dk;
                    ulong idx = ulong(k) * M_u + ulong(c);
                    ulong cidx = ulong(k) * ulong(M_cell) + ulong(c_cell);
                    uint s_off = lane * 33u + dk;
                    sm_t[0u * s_str + s_off] = has_abs_sw
                        ? aoba_log1p(max(tau_abs_c[abs_cell ? cidx : idx], 0.0f) * 100.0f)
                        : 0.0f;
                    float asym_v = 0.0f;
                    if (has_asym_sw && has_aero) {
                        float tsw = tau_aero_c[aero_cell ? cidx : idx];
                        if (tsw > 1.0e-9f) {
                            asym_v = clamp(asym_sw_c[asym_cell ? cidx : idx], 0.0f, 1.0f);
                        }
                    }
                    sm_t[1u * s_str + s_off] = asym_v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < klen) {
                ulong k_col = ulong(k0 + lane);
                for (uint r = 0u; r < n_valid; ++r) {
                    ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                    uint rs = r * 33u + lane;
                    x_out[xb + 9ul * nz_u]  = sm_t[0u * s_str + rs];
                    x_out[xb + 10ul * nz_u] = sm_t[1u * s_str + rs];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                x_out[xb + 9ul * nz_u]  = 0.0f;
                x_out[xb + 10ul * nz_u] = 0.0f;
            }
        }

        // Pair 5: 11=tau_aero_lw, 12=log(re_liq / 10) zero-masked where q_c <= 1e-7
        bool has_rel_any = has_rel_arr || (log_re_l_s != 0.0f);
        if (has_aero_lw || has_rel_any) {
            if (active) {
                for (uint dk = 0u; dk < klen; ++dk) {
                    uint k = k0 + dk;
                    ulong idx = ulong(k) * M_u + ulong(c);
                    ulong cidx = ulong(k) * ulong(M_cell) + ulong(c_cell);
                    uint s_off = lane * 33u + dk;
                    sm_t[0u * s_str + s_off] = has_aero_lw
                        ? aoba_log1p(max(tau_lw_c[alw_cell ? cidx : idx], 0.0f) * 100.0f)
                        : 0.0f;
                    float rel_v = 0.0f;
                    if (has_rel_any && qc_c[idx] > 1.0e-7f) {
                        rel_v = has_rel_arr
                            ? log(clamp(re_liq_c[rel_cell ? cidx : idx], 2.0f, 60.0f) / 10.0f)
                            : log_re_l_s;
                    }
                    sm_t[1u * s_str + s_off] = rel_v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < klen) {
                ulong k_col = ulong(k0 + lane);
                for (uint r = 0u; r < n_valid; ++r) {
                    ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                    uint rs = r * 33u + lane;
                    x_out[xb + 11ul * nz_u] = sm_t[0u * s_str + rs];
                    x_out[xb + 12ul * nz_u] = sm_t[1u * s_str + rs];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                ulong xb = (c0_u + ulong(r)) * d_in_u + k_col;
                x_out[xb + 11ul * nz_u] = 0.0f;
                x_out[xb + 12ul * nz_u] = 0.0f;
            }
        }

        // Feature 13: log(re_ice / 30) zero-masked where q_i <= 1e-8
        bool has_rei_any = has_rei_arr || (log_re_i_s != 0.0f);
        if (has_rei_any) {
            if (active) {
                for (uint dk = 0u; dk < klen; ++dk) {
                    uint k = k0 + dk;
                    ulong idx = ulong(k) * M_u + ulong(c);
                    ulong cidx = ulong(k) * ulong(M_cell) + ulong(c_cell);
                    float rei_v = 0.0f;
                    if (qi_c[idx] > 1.0e-8f) {
                        rei_v = has_rei_arr
                            ? log(clamp(re_ice_c[rei_cell ? cidx : idx], 5.0f, 200.0f) / 30.0f)
                            : log_re_i_s;
                    }
                    sm_t[lane * 33u + dk] = rei_v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < klen) {
                ulong k_col = ulong(k0 + lane);
                for (uint r = 0u; r < n_valid; ++r) {
                    x_out[(c0_u + ulong(r)) * d_in_u + k_col + 13ul * nz_u] = sm_t[r * 33u + lane];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (lane < klen) {
            ulong k_col = ulong(k0 + lane);
            for (uint r = 0u; r < n_valid; ++r) {
                x_out[(c0_u + ulong(r)) * d_in_u + k_col + 13ul * nz_u] = 0.0f;
            }
        }
    }

    // 14 trailing surface & greenhouse-gas scalars (transposed via sm_t)
    if (active) {
        float t_sfc = sfc_8[0ul * M_u + ulong(c)];
        float mu0   = sfc_8[6ul * M_u + ulong(c)];
        float s_toa = sfc_8[7ul * M_u + ulong(c)];
        float mu_c  = clamp(mu0, 0.0f, 1.0f);
        float s_inc = mu_c * max(s_toa, 0.0f);
        s_inc_out[c] = s_inc;
        uint row_s = lane * 33u;
        sm_t[row_s + 0u]  = mu_c;
        sm_t[row_s + 1u]  = clamp(s_inc * (1.0f / 1361.0f), 0.0f, 4.0f);
        sm_t[row_s + 2u]  = (mu0 > 1.0e-4f) ? 1.0f : 0.0f;
        sm_t[row_s + 3u]  = clamp(sfc_8[1ul * M_u + ulong(c)], 0.0f, 1.0f);
        sm_t[row_s + 4u]  = clamp(sfc_8[2ul * M_u + ulong(c)], 0.0f, 1.0f);
        sm_t[row_s + 5u]  = clamp(sfc_8[3ul * M_u + ulong(c)], 0.0f, 1.0f);
        sm_t[row_s + 6u]  = clamp(sfc_8[4ul * M_u + ulong(c)], 0.0f, 1.0f);
        sm_t[row_s + 7u]  = clamp(sfc_8[5ul * M_u + ulong(c)], 0.0f, 1.0f);
        sm_t[row_s + 8u]  = clamp((t_sfc - 280.0f) * 0.03f, -6.0f, 6.0f);
        sm_t[row_s + 9u]  = f_p0.z;
        sm_t[row_s + 10u] = f_p0.w;
        sm_t[row_s + 11u] = f_p1.x;
        float inv_mu = (mu0 > 1.0e-4f) ? clamp(1.0f / max(mu0, 0.05f), 0.0f, 20.0f) : 0.0f;
        sm_t[row_s + 12u] = aoba_log1p(max(cwp_tot, 0.0f) * 10.0f);
        sm_t[row_s + 13u] = f_p1.y;
        sm_t[row_s + 14u] = inv_mu * 0.1f;
        sm_t[row_s + 15u] = aoba_log1p(max(cwp_tot, 0.0f) * inv_mu * 10.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16u) {
        ulong fcol = 14ul * nz_u + ulong(lane);
        for (uint r = 0u; r < n_valid; ++r) x_out[(c0_u + ulong(r)) * d_in_u + fcol] = sm_t[r * 33u + lane];
    }
}

inline float _rad_fin_val(float v) {
    return (isnan(v) || isinf(v)) ? 0.0f : v;
}

kernel void rad_distill_closure_col(
    device const float* raw_qrad  [[buffer(0)]],   // [M, nz]
    device const float* raw_scal  [[buffer(1)]],   // [M, 7]
    device const float* cp_layer  [[buffer(2)]],   // [nz, M]
    device const float* ctx_8     [[buffer(3)]],   // [8, M]: s_inc, alb_vd, alb_vf, alb_nd, alb_nf, emiss, t_sfc, mu0
    device const float* raw_qb    [[buffer(4)]],   // [M, nz] (or [1] when !has_ens)
    device const float* raw_sb    [[buffer(5)]],   // [M, 7] (or [1] when !has_ens)
    device float* q_rad_out       [[buffer(6)]],   // [nz, M]
    device float* scal_out        [[buffer(7)]],   // [7, M]: sw1_dir, sw1_dif, sw2_dir, sw2_dif, lw_dn, olr, asr
    device float* unc_out         [[buffer(8)]],   // [M] (or [1] when !has_ens)
    constant ulong4& u_pack       [[buffer(9)]],   // [nz, M, has_ens, 0]
    constant float4& f_p          [[buffer(10)]],  // [sig, 1.0 / sec_per_day, 0, 0]
    uint c                        [[thread_position_in_grid]])
{
    uint nz = uint(u_pack.x);
    uint M = uint(u_pack.y);
    bool has_ens = (u_pack.z != 0ul);
    if (c >= M) return;

    float sig = f_p.x;
    float inv_day = f_p.y;
    ulong M_u = ulong(M);
    ulong c_u = ulong(c);
    ulong rs = c_u * 7ul;
    ulong rq = c_u * ulong(nz);

    float rsc[7];
    float u_scal = 0.0f;
    for (uint j = 0u; j < 7u; ++j) {
        float sa_v = _rad_fin_val(raw_scal[rs + ulong(j)]);
        if (has_ens) {
            float sb_v = _rad_fin_val(raw_sb[rs + ulong(j)]);
            // Exact train-inference parity: evaluate nonlinear closure on head_a while keeping
            // |head_a - head_b| for epistemic uncertainty (avoiding Jensen logit-averaging bias).
            rsc[j] = sa_v;
            u_scal += fabs(sa_v - sb_v);
        } else {
            rsc[j] = sa_v;
        }
    }

    float s_inc   = max(ctx_8[0ul * M_u + c_u], 0.0f);
    float alb_vd  = ctx_8[1ul * M_u + c_u];
    float alb_vf  = ctx_8[2ul * M_u + c_u];
    float alb_nd  = ctx_8[3ul * M_u + c_u];
    float alb_nf  = ctx_8[4ul * M_u + c_u];
    float emiss   = ctx_8[5ul * M_u + c_u];
    float t_sfc   = ctx_8[6ul * M_u + c_u];
    float t_max_c = max(max(ctx_8[7ul * M_u + c_u], t_sfc), 1.0e-3f);

    float sw_max = 0.0f;
    for (uint j = 0u; j < 5u; ++j) sw_max = max(sw_max, rsc[j]);
    float ew0 = exp(rsc[0] - sw_max);
    float ew1 = exp(rsc[1] - sw_max);
    float ew2 = exp(rsc[2] - sw_max);
    float ew3 = exp(rsc[3] - sw_max);
    float ew4 = exp(rsc[4] - sw_max);
    float ew5 = exp(-sw_max);
    float inv_sw_sum = 1.0f / max(ew0 + ew1 + ew2 + ew3 + ew4 + ew5, 1.0e-12f);
    float sw1_dir = (ew0 * inv_sw_sum) * s_inc;
    float sw1_dif = (ew1 * inv_sw_sum) * s_inc;
    float sw2_dir = (ew2 * inv_sw_sum) * s_inc;
    float sw2_dif = (ew3 * inv_sw_sum) * s_inc;
    float f_sw_sfc_net =
        (1.0f - alb_vd) * sw1_dir + (1.0f - alb_vf) * sw1_dif
        + (1.0f - alb_nd) * sw2_dir + (1.0f - alb_nf) * sw2_dif;
    float sw_atm_abs = (ew4 * inv_sw_sum) * s_inc;
    float asr = f_sw_sfc_net + sw_atm_abs;

    float ts = max(t_sfc, 1.0e-3f);
    float ts2 = ts * ts;
    float eb_sfc = sig * (ts2 * ts2);
    float tm2 = t_max_c * t_max_c;
    float eb_max = sig * (tm2 * tm2);
    float lw_dn = aoba_sigmoid(rsc[5]) * eb_max;
    float olr   = aoba_sigmoid(rsc[6]) * eb_max;
    float f_lw_sfc_net = emiss * (lw_dn - eb_sfc);
    float f_rad_max = s_inc + 2.0f * eb_max;

    scal_out[0ul * M_u + c_u] = sw1_dir;
    scal_out[1ul * M_u + c_u] = sw1_dif;
    scal_out[2ul * M_u + c_u] = sw2_dir;
    scal_out[3ul * M_u + c_u] = sw2_dif;
    scal_out[4ul * M_u + c_u] = lw_dn;
    scal_out[5ul * M_u + c_u] = olr;
    scal_out[6ul * M_u + c_u] = asr;

    float f_atm_raw = 0.0f;
    float cp_tot = 0.0f;
    float u_qr = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        ulong idx = ulong(k) * M_u + c_u;
        float cp_k = cp_layer[idx];
        float qa_v = _rad_fin_val(raw_qrad[rq + ulong(k)]);
        float q_m;
        if (has_ens) {
            float qb_v = _rad_fin_val(raw_qb[rq + ulong(k)]);
            q_m = qa_v;
            u_qr += fabs(qa_v - qb_v);
        } else {
            q_m = qa_v;
        }
        float q_bnd_k = max(f_rad_max / max(cp_k, 1.0f), 1.0e-6f);
        float qr_k = q_bnd_k * tanh((q_m * inv_day) / q_bnd_k);
        f_atm_raw += cp_k * qr_k;
        cp_tot += cp_k;
        q_rad_out[idx] = qr_k;
    }
    if (has_ens) {
        unc_out[c_u] = u_qr / max(float(nz), 1.0f) + u_scal * (1.0f / 7.0f);
    }
    float f_atm_exact = (asr - olr) - (f_sw_sfc_net + f_lw_sfc_net);
    float corr = (f_atm_exact - f_atm_raw) / max(cp_tot, 1.0f);
    for (uint k = 0u; k < nz; ++k) {
        q_rad_out[ulong(k) * M_u + c_u] += corr;
    }
}

// =========================================================================
// 26. Fused Thermodynamics (p, Pi, T) + OGCM Wet-Skip Coalesced Mesh Ops
// =========================================================================

kernel void elem_diagnose_p_T(
    device const float* rho_d       [[buffer(0)]],
    device const float* theta_m     [[buffer(1)]],
    device const float* q_v         [[buffer(2)]],
    device float* pres_out          [[buffer(3)]],
    device float* exner_out         [[buffer(4)]],
    device float* temp_out          [[buffer(5)]],
    constant ulong& n_tot           [[buffer(6)]],
    constant float4& f_p            [[buffer(7)]],   // [r_d/p_ref, r_d/cv_d, p_ref, rv_over_rd]
    uint gid                        [[thread_position_in_grid]])
{
    if (ulong(gid) >= n_tot) return;
    float thm = theta_m[gid];
    float arg = max(f_p.x * rho_d[gid] * thm, 1.0e-8f);
    float exn = exp2(f_p.y * log2(arg));
    pres_out[gid] = f_p.z * arg * exn;
    exner_out[gid] = exn;
    temp_out[gid] = exn * (thm / (1.0f + f_p.w * max(q_v[gid], 0.0f)));
}

kernel void elem_diagnose_p_T_rh(
    device const float* rho_d       [[buffer(0)]],
    device const float* theta_m     [[buffer(1)]],
    device const float* q_v         [[buffer(2)]],
    device float* pres_out          [[buffer(3)]],
    device float* temp_out          [[buffer(4)]],
    device float* rh_out            [[buffer(5)]],
    constant ulong& n_tot           [[buffer(6)]],
    constant float4& f_p0           [[buffer(7)]],   // [r_d/p_ref, r_d/cv_d, p_ref, rv_over_rd]
    constant float4& f_p1           [[buffer(8)]],   // [t_ice_all, inv_t_span, t_freeze, e_triple]
    constant float4& f_p2           [[buffer(9)]],   // [eps_water, rh_max, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    if (ulong(gid) >= n_tot) return;
    float thm = theta_m[gid];
    float qv = max(q_v[gid], 0.0f);
    float arg = max(f_p0.x * rho_d[gid] * thm, 1.0e-8f);
    float exn = exp2(f_p0.y * log2(arg));
    float pres = f_p0.z * arg * exn;
    float temp = exn * (thm / (1.0f + f_p0.w * qv));
    float omega = clamp((temp - f_p1.x) * f_p1.y, 0.0f, 1.0f);
    float tc = max(temp, 160.0f) - f_p1.z;
    float ew = f_p1.w * exp(17.67f * tc / (tc + 243.50f));
    float ts = max(temp, 120.0f);
    float ei = f_p1.w * exp(21.8745584f * (ts - f_p1.z) / (ts - 7.66f));
    float dw = max(pres - ew, 0.05f * pres);
    float di = max(pres - ei, 0.05f * pres);
    float qsat = omega * (f_p2.x * ew / dw) + (1.0f - omega) * (f_p2.x * ei / di);
    pres_out[gid] = pres;
    temp_out[gid] = temp;
    rh_out[gid] = clamp(qv / max(qsat, 1.0e-7f), 0.0f, f_p2.y);
}

kernel void elem_diagnose_p_ex_tv(
    device const float* rho_d       [[buffer(0)]],
    device const float* theta_m     [[buffer(1)]],
    device const float* q_v         [[buffer(2)]],
    device const float* q_c         [[buffer(3)]],
    device const float* q_i         [[buffer(4)]],
    device float* pres_out          [[buffer(5)]],
    device float* exner_out         [[buffer(6)]],
    device float* tv_out            [[buffer(7)]],
    constant ulong4& u_p            [[buffer(8)]],   // [n_tot, has_qc, has_qi, 0]
    constant float4& f_p            [[buffer(9)]],   // [r_d/p_ref, r_d/cv_d, p_ref, rv_over_rd]
    constant float& zvir            [[buffer(10)]],
    uint gid                        [[thread_position_in_grid]])
{
    if (ulong(gid) >= u_p.x) return;
    float thm = theta_m[gid];
    float qv = q_v[gid];
    float qci = ((u_p.y != 0ul) ? q_c[gid] : 0.0f) + ((u_p.z != 0ul) ? q_i[gid] : 0.0f);
    float arg = max(f_p.x * rho_d[gid] * max(thm, 0.0f), 1.0e-8f);
    // Match diagnose_pressure_temperature exact arg=max(R_D*rho_d*thm/P_REF, 1e-8)
    arg = max(f_p.x * rho_d[gid] * thm, 1.0e-8f);
    float exn = exp2(f_p.y * log2(arg));
    pres_out[gid] = f_p.z * arg * exn;
    exner_out[gid] = exn;
    tv_out[gid] = thm * (1.0f + zvir * qv - qci) / max(1.0f + f_p.w * qv, 1.0f);
}

kernel void elem_scvt_pre_m_thm_qload(
    device const float* rho_d       [[buffer(0)]],
    device const float* dz_c        [[buffer(1)]],
    device const float* theta_m     [[buffer(2)]],
    device const float* q_n         [[buffer(3)]],
    device const float* q_p         [[buffer(4)]],
    device float* m0_out            [[buffer(5)]],
    device float* Thm0_out          [[buffer(6)]],
    device float* qload_out         [[buffer(7)]],
    constant ulong& n_tot           [[buffer(8)]],
    uint gid                        [[thread_position_in_grid]])
{
    if (ulong(gid) >= n_tot) return;
    float m = rho_d[gid] * dz_c[gid];
    m0_out[gid] = m;
    Thm0_out[gid] = m * theta_m[gid];
    qload_out[gid] = 1.0f + q_n[gid] + q_p[gid];
}

kernel void elem_scvt_post_rho_thm(
    device const float* m_s         [[buffer(0)]],
    device const float* dz_c        [[buffer(1)]],
    device const float* Thm_s       [[buffer(2)]],
    device float* rho_out           [[buffer(3)]],
    device float* thm_out           [[buffer(4)]],
    constant ulong& n_tot           [[buffer(5)]],
    uint gid                        [[thread_position_in_grid]])
{
    if (ulong(gid) >= n_tot) return;
    float ms = m_s[gid];
    rho_out[gid] = ms / dz_c[gid];
    thm_out[gid] = Thm_s[gid] / ms;
}

kernel void elem_q_conv_diag(
    device const float* rho_d       [[buffer(0)]],   // [nz, nc]
    device const float* theta_m     [[buffer(1)]],   // [nz, nc]
    device const float* thm_before  [[buffer(2)]],   // [nz, nc]
    device const float* q_rad_sub   [[buffer(3)]],   // [nz, nc * n_crm]
    device float* q_conv_out        [[buffer(4)]],   // [nz, nc]
    constant ulong4& u_dim          [[buffer(5)]],   // [n_tot, n_crm, 0, 0]
    constant float4& f_p            [[buffer(6)]],   // [r_d/p_ref, r_d/cv_d, inv_dt, inv_ncrm]
    uint gid                        [[thread_position_in_grid]])
{
    if (ulong(gid) >= u_dim.x) return;
    float arg = max(f_p.x * rho_d[gid] * theta_m[gid], 1.0e-8f);
    float exn = exp2(f_p.y * log2(arg));
    uint n_crm = uint(u_dim.y);
    float q_rad_c = 0.0f;
    if (n_crm <= 1u) {
        q_rad_c = q_rad_sub[gid];
    } else {
        ulong base = ulong(gid) * ulong(n_crm);
        for (uint s = 0u; s < n_crm; ++s) {
            q_rad_c += q_rad_sub[base + ulong(s)];
        }
        q_rad_c *= f_p.w;
    }
    float dthm_dt = (theta_m[gid] - thm_before[gid]) * f_p.z;
    q_conv_out[gid] = max(dthm_dt * exn - q_rad_c, 0.0f);
}

kernel void ogcm_div_cell_wet(
    device const int* eoc           [[buffer(0)]],   // [nc, 6]
    device const float* div_w       [[buffer(1)]],   // [nc, 6]
    device const float* flux_e      [[buffer(2)]],   // [nzo, ne]
    device const float* wet_cf      [[buffer(3)]],   // [nzo, nc]
    device float* div_out           [[buffer(4)]],   // [nzo, nc]
    constant ulong4& u_dim          [[buffer(5)]],   // [nzo, nc, ne, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nzo * nc) return;
    float wc = wet_cf[gid];
    if (wc < 0.5f) {
        div_out[gid] = 0.0f;
        return;
    }
    uint k = gid / nc;
    uint c = gid - k * nc;
    uint c6 = c * 6u;
    uint eb = k * ne;
    float acc = 0.0f;
    for (uint s = 0u; s < 6u; ++s) {
        float w = div_w[c6 + s];
        if (w != 0.0f) {
            acc = fma(w, flux_e[eb + uint(eoc[c6 + s])], acc);
        }
    }
    div_out[gid] = acc;
}

kernel void ogcm_vorticity_vert_wet(
    device const int* eov           [[buffer(0)]],   // [nv, 3]
    device const float* vort_w      [[buffer(1)]],   // [nv, 3]
    device const float* u_e         [[buffer(2)]],   // [nzo, ne]
    device const float* wet_vf      [[buffer(3)]],   // [nzo, nv]
    device float* zeta_out          [[buffer(4)]],   // [nzo, nv]
    constant ulong4& u_dim          [[buffer(5)]],   // [nzo, nv, ne, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nzo * nv) return;
    if (wet_vf[gid] < 0.5f) {
        zeta_out[gid] = 0.0f;
        return;
    }
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint eb = k * ne;
    float acc = vort_w[v3] * u_e[eb + uint(eov[v3])];
    acc = fma(vort_w[v3 + 1u], u_e[eb + uint(eov[v3 + 1u])], acc);
    acc = fma(vort_w[v3 + 2u], u_e[eb + uint(eov[v3 + 2u])], acc);
    zeta_out[gid] = acc;
}

kernel void ogcm_vec_lap_edge_wet(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const int* v0            [[buffer(2)]],   // [ne]
    device const int* v1            [[buffer(3)]],   // [ne]
    device const float* inv_dc      [[buffer(4)]],   // [ne]
    device const float* inv_dv      [[buffer(5)]],   // [ne]
    device const float* div_c       [[buffer(6)]],   // [nzo, nc]
    device const float* zeta_v      [[buffer(7)]],   // [nzo, nv]
    device const float* wet_ef      [[buffer(8)]],   // [nzo, ne]
    device float* lap_out           [[buffer(9)]],   // [nzo, ne]
    constant ulong4& u_dim          [[buffer(10)]],  // [nzo, nc, nv, ne]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint nv = uint(u_dim.z);
    uint ne = uint(u_dim.w);
    if (gid >= nzo * ne) return;
    if (wet_ef[gid] < 0.5f) {
        lap_out[gid] = 0.0f;
        return;
    }
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint cb = k * nc;
    uint vb = k * nv;
    float gd = (div_c[cb + uint(c1[e])] - div_c[cb + uint(c0[e])]) * inv_dc[e];
    float cz = (zeta_v[vb + uint(v1[e])] - zeta_v[vb + uint(v0[e])]) * inv_dv[e];
    lap_out[gid] = gd - cz;
}

kernel void ogcm_vec_lap_edge_dyn_nu4_wet(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const int* v0            [[buffer(2)]],   // [ne]
    device const int* v1            [[buffer(3)]],   // [ne]
    device const float* inv_dc      [[buffer(4)]],   // [ne]
    device const float* inv_dv      [[buffer(5)]],   // [ne]
    device const float* div_c       [[buffer(6)]],   // [nzo, nc]
    device const float* zeta_v      [[buffer(7)]],   // [nzo, nv]
    device const float* wet_ef      [[buffer(8)]],   // [nzo, ne]
    device float* lap2_nd_out       [[buffer(9)]],   // [nzo, ne]
    device float* lap2_nu4_out      [[buffer(10)]],  // [nzo, ne]
    constant ulong4& u_dim          [[buffer(11)]],  // [nzo, nc, nv, ne]
    constant float4& f_p0           [[buffer(12)]],  // [dc2, nu4_munk_nd, nu4_max_nd, 0]
    constant float4& f_p1           [[buffer(13)]],  // [c_smag, c_leith, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint nv = uint(u_dim.z);
    uint ne = uint(u_dim.w);
    if (gid >= nzo * ne) return;
    if (wet_ef[gid] < 0.5f) {
        lap2_nd_out[gid] = 0.0f;
        lap2_nu4_out[gid] = 0.0f;
        return;
    }
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint cb = k * nc;
    uint vb = k * nv;
    uint ic0 = uint(c0[e]);
    uint ic1 = uint(c1[e]);
    uint iv0 = uint(v0[e]);
    uint iv1 = uint(v1[e]);
    float inv_dc_e = inv_dc[e];
    float d0 = div_c[cb + ic0];
    float d1 = div_c[cb + ic1];
    float z0 = zeta_v[vb + iv0];
    float z1 = zeta_v[vb + iv1];
    float gd = (d1 - d0) * inv_dc_e;
    float cz = (z1 - z0) * inv_dv[e];
    float dc2 = f_p0.x;
    float l2_nd = dc2 * (gd - cz);
    float dc_loc = 1.0f / max(inv_dc_e, 1.0e-9f);
    float r_dc2 = min((dc_loc * dc_loc) / max(dc2, 1.0f), 4.0f);
    float r_dc4 = r_dc2 * r_dc2;
    float s_vd = sqrt(max(0.5f * (z0 * z0 + z1 * z1 + d0 * d0 + d1 * d1), 0.0f));
    float s_leith = dc_loc * sqrt(max(cz * cz + gd * gd, 0.0f));
    float nu4_dyn = (f_p1.x * s_vd + f_p1.y * s_leith) * r_dc4;
    float nu4_eff_nd = clamp(max(f_p0.y, nu4_dyn), 0.0f, f_p0.z);
    lap2_nd_out[gid] = l2_nd;
    lap2_nu4_out[gid] = nu4_eff_nd * l2_nd;
}

kernel void ogcm_eta_edge_wet(
    device const int* v0            [[buffer(0)]],   // [ne]
    device const int* v1            [[buffer(1)]],   // [ne]
    device const float* zeta_v      [[buffer(2)]],   // [nzo, nv]
    device const float* f_vert      [[buffer(3)]],   // [nv]
    device const float* u_e         [[buffer(4)]],   // [nzo, ne]
    device const float* h_e_safe    [[buffer(5)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(6)]],   // [nzo, ne]
    device float2* eta_u            [[buffer(7)]],   // [nzo, ne]: float2(eta_e, h_e * u_e)
    constant ulong4& u_dim          [[buffer(8)]],   // [nzo, nv, ne, packed_flags]
    uint e                          [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    bool pre_zeroed = ((uint(u_dim.w) & 1u) != 0u);
    bool use_h_wt = ((uint(u_dim.w) & 2u) != 0u);
    if (e >= ne) return;
    if (wet_ef[e] < 0.5f) {
        if (!pre_zeroed) {
            for (uint k = 0u; k < nzo; ++k) eta_u[k * ne + e] = float2(0.0f, 0.0f);
        }
        return;
    }
    uint i0 = uint(v0[e]);
    uint i1 = uint(v1[e]);
    float f_sum = f_vert[i0] + f_vert[i1];
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * ne + e;
        if (wet_ef[idx] < 0.5f) {
            if (pre_zeroed) break;
            eta_u[idx] = float2(0.0f, 0.0f);
            continue;
        }
        uint vb = k * nv;
        float eta = 0.5f * (zeta_v[vb + i0] + zeta_v[vb + i1] + f_sum);
        float hu = use_h_wt ? (h_e_safe[idx] * u_e[idx]) : u_e[idx];
        eta_u[idx] = float2(eta, hu);
    }
}

kernel void ogcm_trisk_rot_edge_wet(
    device const int* ep            [[buffer(0)]],   // [ne, 10]
    device const float* w_trisk     [[buffer(1)]],   // [ne, 10]
    device const float2* eta_u      [[buffer(2)]],   // [nzo, ne]: float2(eta_e, h_e * u_e)
    device const float* h_e_safe    [[buffer(3)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(4)]],   // [nzo, ne]
    device float* rot_out           [[buffer(5)]],   // [nzo, ne]
    constant ulong4& u_dim          [[buffer(6)]],   // [nzo, nv, ne, packed_flags]
    uint e                          [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint ne = uint(u_dim.z);
    bool pre_zeroed = ((uint(u_dim.w) & 1u) != 0u);
    bool use_h_wt = ((uint(u_dim.w) & 2u) != 0u);
    if (e >= ne) return;
    if (wet_ef[e] < 0.5f) {
        if (!pre_zeroed) {
            for (uint k = 0u; k < nzo; ++k) rot_out[k * ne + e] = 0.0f;
        }
        return;
    }
    uint e10 = e * 10u;
    uint ep_l[10];
    float wt_l[10];
    for (uint s = 0u; s < 10u; ++s) {
        ep_l[s] = uint(ep[e10 + s]);
        wt_l[s] = 0.5f * w_trisk[e10 + s];
    }
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * ne + e;
        if (wet_ef[idx] < 0.5f) {
            if (pre_zeroed) break;
            rot_out[idx] = 0.0f;
            continue;
        }
        uint eb = k * ne;
        float ee = eta_u[idx].x;
        float acc = 0.0f;
        for (uint s = 0u; s < 10u; ++s) {
            float w = wt_l[s];
            if (w != 0.0f) {
                float2 eu = eta_u[eb + ep_l[s]];
                if (eu.y != 0.0f) {
                    acc = fma(w * (ee + eu.x), eu.y, acc);
                }
            }
        }
        rot_out[idx] = use_h_wt ? (acc / max(h_e_safe[idx], 0.5f)) : acc;
    }
}

// =========================================================================
// 27. Fused Non-Orographic GWD (Frontal + Convective) & OSSP Spatial/Ensemble Kernels
// =========================================================================

kernel void sp_lid_gw_deposit_col(
    device const float* rho_d       [[buffer(0)]],   // [nz, nc]
    device const float* theta_v     [[buffer(1)]],   // [nz, nc]
    device const float* u_cell      [[buffer(2)]],   // [nz, nc]
    device const float* v_cell      [[buffer(3)]],   // [nz, nc]
    device const float* z_rel_c     [[buffer(4)]],   // [nz, nc]
    device const float* dz_c        [[buffer(5)]],   // [nz, nc]
    device const float* sp_tau_x    [[buffer(6)]],   // [nc]
    device const float* sp_tau_y    [[buffer(7)]],   // [nc]
    device float* du_io             [[buffer(8)]],   // [nz, nc]
    device float* dv_io             [[buffer(9)]],   // [nz, nc]
    constant ulong4& u_dim          [[buffer(10)]],  // [nz, nc, k_lid, clamp_sum]
    constant float4& f_p0           [[buffer(11)]],  // [gravity, k_h, conv_eff, tend_max]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint kl = uint(u_dim.z);
    if (c >= nc || kl < 2u || kl + 1u >= nz) return;

    float tx = sp_tau_x[c];
    float ty = sp_tau_y[c];
    if (isnan(tx) || isinf(tx) || isnan(ty) || isinf(ty)) return;
    float tau0 = clamp(sqrt(tx * tx + ty * ty), 0.0f, 0.30f);
    if (tau0 <= 1.0e-12f) return;

    float inv_tau0 = 1.0f / tau0;
    float ex = tx * inv_tau0;
    float ey = ty * inv_tau0;
    float grav = f_p0.x;
    float kh_half = 0.5f * max(f_p0.y, 1.0e-6f);
    float conv_eff = f_p0.z;
    float tend_max = f_p0.w;

    uint kl_idx = kl * nc + c;
    float u_lid = u_cell[kl_idx] * ex + v_cell[kl_idx] * ey;
    uint n_up = nz - kl;
    uint n_spg = min(3u, n_up);

    // Pass 1: track monotonic minimum saturation envelope from k_lid to model top (0 stack)
    float tau_run = tau0;
    float thv_dn = theta_v[(kl - 1u) * nc + c];
    float z_dn = z_rel_c[(kl - 1u) * nc + c];
    for (uint j = 0u; j < n_up; ++j) {
        uint idx = (kl + j) * nc + c;
        float thv_c = theta_v[idx];
        float z_c = z_rel_c[idx];
        float dz_i = max(z_c - z_dn, 10.0f);
        float thv_i = max(0.5f * (thv_dn + thv_c), 180.0f);
        float n2 = clamp((grav / thv_i) * (thv_c - thv_dn) / dz_i, 2.5e-5f, 1.6e-3f);
        float n_val = sqrt(n2);
        float u_p = u_cell[idx] * ex + v_cell[idx] * ey;
        float c_rel = max(24.0f - (u_p - u_lid), 0.0f);
        float tau_sat = kh_half * rho_d[idx] * (c_rel * c_rel * c_rel) / n_val;
        tau_run = min(tau_run, tau_sat);
        thv_dn = thv_c;
        z_dn = z_c;
    }
    float tau_top_share = (n_spg > 0u) ? (tau_run / float(n_spg)) : 0.0f;

    // Pass 2: deposit stress divergence into sponge and interior layers
    float tau_prev = tau0;
    thv_dn = theta_v[(kl - 1u) * nc + c];
    z_dn = z_rel_c[(kl - 1u) * nc + c];
    for (uint j = 0u; j < n_up; ++j) {
        uint idx = (kl + j) * nc + c;
        float thv_c = theta_v[idx];
        float z_c = z_rel_c[idx];
        float dz_i = max(z_c - z_dn, 10.0f);
        float thv_i = max(0.5f * (thv_dn + thv_c), 180.0f);
        float n2 = clamp((grav / thv_i) * (thv_c - thv_dn) / dz_i, 2.5e-5f, 1.6e-3f);
        float n_val = sqrt(n2);
        float rho_v = rho_d[idx];
        float u_p = u_cell[idx] * ex + v_cell[idx] * ey;
        float c_rel = max(24.0f - (u_p - u_lid), 0.0f);
        float tau_sat = kh_half * rho_v * (c_rel * c_rel * c_rel) / n_val;
        float tau_cur = min(tau_prev, tau_sat);
        float d_tau = max(tau_prev - tau_cur, 0.0f);
        if (j + n_spg >= n_up) d_tau += tau_top_share;
        float mass_up = max(rho_v * dz_c[idx], 1.0e-4f);
        float acc_mag = min(conv_eff * (d_tau / mass_up), tend_max);
        du_io[idx] = clamp(du_io[idx] + acc_mag * ex, -tend_max, tend_max);
        dv_io[idx] = clamp(dv_io[idx] + acc_mag * ey, -tend_max, tend_max);
        tau_prev = tau_cur;
        thv_dn = thv_c;
        z_dn = z_c;
    }
}

kernel void ngwd_front_extract_col(
    device const float* pres_c      [[buffer(0)]],   // [nz, nc]
    device const float* theta_m     [[buffer(1)]],   // [nz, nc]
    device const float* u_cell      [[buffer(2)]],   // [nz, nc]
    device const float* v_cell      [[buffer(3)]],   // [nz, nc]
    device float* k_fr_out          [[buffer(4)]],   // [nc]
    device float* th_fr_out         [[buffer(5)]],   // [nc]
    device float* u_fr_out          [[buffer(6)]],   // [nc]
    device float* v_fr_out          [[buffer(7)]],   // [nc]
    constant ulong4& u_dim          [[buffer(8)]],   // [nz, nc, 0, 0]
    constant float& p_target        [[buffer(9)]],
    uint c                          [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (c >= nc || nz < 3u) return;
    float best_d = 1.0e30f;
    uint best_k = 1u;
    for (uint k = 0u; k < nz; ++k) {
        float d = fabs(pres_c[k * nc + c] - p_target);
        if (d < best_d) {
            best_d = d;
            best_k = k;
        }
    }
    uint kc = clamp(best_k, 1u, nz - 2u);
    uint idx = kc * nc + c;
    k_fr_out[c] = float(kc);
    th_fr_out[c] = theta_m[idx];
    u_fr_out[c] = u_cell[idx];
    v_fr_out[c] = v_cell[idx];
}

inline float aoba_ngwd_bv(
    device const float* theta_m,
    device const float* z_rel_c,
    float gravity,
    uint k,
    uint nz,
    uint nc,
    uint c)
{
    uint mk = (k + 1u < nz) ? k : (nz - 2u);
    uint idx0 = mk * nc + c;
    uint idx1 = idx0 + nc;
    float th_0 = theta_m[idx0];
    float th_1 = theta_m[idx1];
    float dz_i = max(z_rel_c[idx1] - z_rel_c[idx0], 10.0f);
    float th_i = max(0.5f * (th_1 + th_0), 180.0f);
    float n2_i = clamp((gravity / th_i) * (th_1 - th_0) / dz_i, 2.5e-5f, 1.6e-3f);
    return sqrt(n2_i);
}

kernel void ngwd_full_col(
    device const float* rho_d       [[buffer(0)]],   // [nz, nc]
    device const float* pres_c      [[buffer(1)]],   // [nz, nc]
    device const float* u_cell      [[buffer(2)]],   // [nz, nc]
    device const float* v_cell      [[buffer(3)]],   // [nz, nc]
    device const float* theta_m     [[buffer(4)]],   // [nz, nc]
    device const float* z_rel_c     [[buffer(5)]],   // [nz, nc]
    device const float* dz_c        [[buffer(6)]],   // [nz, nc]
    device const float* q_conv_c    [[buffer(7)]],   // [nz, nc] or [1]
    device const float* fr_active   [[buffer(8)]],   // [nc] or [1]
    device const float* k_fr_idx    [[buffer(9)]],   // [nc] or [1]
    device const float* u_fr_in     [[buffer(10)]],  // [nc] or [1]
    device const float* v_fr_in     [[buffer(11)]],  // [nc] or [1]
    device const float* c_bins      [[buffer(12)]],  // [M]
    device float* du_out            [[buffer(13)]],  // [nz, nc]
    device float* dv_out            [[buffer(14)]],  // [nz, nc]
    constant ulong4& u_dim          [[buffer(15)]],  // [nz, nc, M, (use_conv<<1)|use_front]
    constant float4& f_p0           [[buffer(16)]],  // [gravity, k_h, dt, tend_max]
    constant float4& f_p1           [[buffer(17)]],  // [front_tau0, front_cw, front_eff, dc]
    constant float4& f_p2           [[buffer(18)]],  // [conv_tau0, conv_qref, conv_eff, 0]
    constant float4& f_p3           [[buffer(19)]],  // [bg_eff_factor, doppler_spread_ms, conv_depth_scale, 0]
    uint lid                        [[thread_position_in_threadgroup]],
    uint tg_id                      [[threadgroup_position_in_grid]])
{
    threadgroup float sm_cb[32];
    threadgroup float sm_g_fr[32];
    threadgroup float sm_tau[1536];

    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint M = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    float inv_cw_pre = 1.0f / max(f_p1.y, 5.0f);
    if (lid < M && M <= 32u) {
        float cb_l = c_bins[lid];
        sm_cb[lid] = cb_l;
        float x_l = cb_l * inv_cw_pre;
        sm_g_fr[lid] = exp(-x_l * x_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = tg_id * 32u + lid;
    bool use_front = ((flags & 1u) != 0u);
    bool use_conv = ((flags & 2u) != 0u);
    if (c >= nc || nz < 4u || nz > 64u || M > 32u) return;

    float gravity = f_p0.x;
    float k_h = f_p0.y;
    float inv_2dt = 0.5f / max(f_p0.z, 1.0f);
    float tend_max = f_p0.w;
    float c_min_crit = 2.0f;

    float fr_act = use_front ? fr_active[c] : 0.0f;
    bool do_front = use_front && (fr_act > 0.0f);
    bool do_bg = use_front;

    // Quick convective scan & early-out if column has no active wave source
    float q_max = 0.0f;
    if (use_conv) {
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + c;
            if (pres_c[idx] > 8000.0f) {
                q_max = max(q_max, q_conv_c[idx]);
            }
        }
    }
    bool do_conv = use_conv && (q_max > 0.05f * f_p2.y);

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        du_out[idx] = 0.0f;
        dv_out[idx] = 0.0f;
    }
    if (!do_front && !do_bg && !do_conv) return;

    // 1. Frontal / jet-exit wave axis (only when fr_act > 0)
    if (do_front) {
        float u_f = u_fr_in[c];
        float v_f = v_fr_in[c];
        float spd_fr = sqrt(u_f * u_f + v_f * v_f + 1.0e-4f);
        float ux_fr = u_f / spd_fr;
        float uy_fr = v_f / spd_fr;
        int kl = int(k_fr_idx[c] + 0.5f);
        float norm_g = 0.0f;
        uint sgn_mask = 0u;
        for (uint m = 0u; m < M; ++m) {
            float cb_m = sm_cb[m];
            float cr = cb_m - spd_fr;
            if (cr >= 0.0f) sgn_mask |= (1u << m);
            float g_v = (fabs(cr) > c_min_crit) ? exp(-(cr * inv_cw_pre) * (cr * inv_cw_pre)) : 0.0f;
            sm_tau[m * 32u + lid] = g_v;
            norm_g += g_v;
        }
        float t_scale = (f_p1.x * fr_act) / max(norm_g, 1.0e-6f);
        for (uint m = 0u; m < M; ++m) sm_tau[m * 32u + lid] *= t_scale;

        float sat_prefac = 0.5f * k_h / float(max(int(M) - 1, 1));
        float eff_fr = f_p1.z;
        float inv_cds = 1.0f / 24.0f;
        float u_cur = u_cell[uint(kl) * nc + c] * ux_fr + v_cell[uint(kl) * nc + c] * uy_fr;
        float r_cur = rho_d[uint(kl) * nc + c];
        for (uint k = uint(kl); k < nz; ++k) {
            uint cidx = k * nc + c;
            float inv_mass = 1.0f / max(r_cur * dz_c[cidx], 1.0e-4f);
            float r_nxt = (k + 1u < nz) ? rho_d[cidx + nc] : r_cur;
            float u_nxt = (k + 1u < nz) ? (u_cell[cidx + nc] * ux_fr + v_cell[cidx + nc] * uy_fr) : u_cur;
            float rw = 0.5f * (r_cur + r_nxt);
            float uw = 0.5f * (u_cur + u_nxt);
            float bv_k = aoba_ngwd_bv(theta_m, z_rel_c, gravity, k, nz, nc, c);
            float sat_base = sat_prefac * (rw / max(bv_k, 5.0e-3f));
            float acc = 0.0f;
            for (uint m = 0u; m < M; ++m) {
                float cb_m = sm_cb[m];
                float tin = sm_tau[m * 32u + lid];
                float c_hat = cb_m - uw;
                float sg = (((sgn_mask >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                float tout = 0.0f;
                if (c_hat * sg > c_min_crit) {
                    float ac = fabs(c_hat);
                    float c_eff = ac / (1.0f + ac * inv_cds);
                    tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                }
                float dtau = max(tin - tout, 0.0f);
                float max_acc = inv_2dt * fabs(cb_m - u_cur);
                acc += clamp(eff_fr * (sg * dtau) * inv_mass, -max_acc, max_acc);
                sm_tau[m * 32u + lid] = tout;
            }
            float acc_c = clamp(acc, -tend_max, tend_max);
            du_out[cidx] += acc_c * ux_fr;
            dv_out[cidx] += acc_c * uy_fr;
            r_cur = r_nxt;
            u_cur = u_nxt;
        }
    }

    // 1b. Spatially uniform, map-free isotropic 4-azimuth background gravity-wave spectrum
    if (do_bg) {
        int kl_b = int(k_fr_idx[c] + 0.5f);
        float sat_prefac = 0.5f * k_h / float(max(int(M) - 1, 1));
        float inv_cds = 1.0f / 24.0f;
        if (M <= 24u) {
            float u_src0 = u_fr_in[c];
            float u_src1 = v_fr_in[c];
            float norm0 = 0.0f;
            float norm1 = 0.0f;
            uint smask0 = 0u;
            uint smask1 = 0u;
            for (uint m = 0u; m < M; ++m) {
                float cb_m = sm_cb[m];
                float cr0 = cb_m - u_src0;
                float cr1 = cb_m - u_src1;
                if (cr0 >= 0.0f) smask0 |= (1u << m);
                if (cr1 >= 0.0f) smask1 |= (1u << m);
                float g0 = (fabs(cr0) > c_min_crit) ? exp(-(cr0 * inv_cw_pre) * (cr0 * inv_cw_pre)) : 0.0f;
                float g1 = (fabs(cr1) > c_min_crit) ? exp(-(cr1 * inv_cw_pre) * (cr1 * inv_cw_pre)) : 0.0f;
                sm_tau[m * 32u + lid] = g0;
                sm_tau[(24u + m) * 32u + lid] = g1;
                norm0 += g0;
                norm1 += g1;
            }
            float tsc0 = f_p1.x / max(norm0, 1.0e-6f);
            float tsc1 = f_p1.x / max(norm1, 1.0e-6f);
            for (uint m = 0u; m < M; ++m) {
                sm_tau[m * 32u + lid] *= tsc0;
                sm_tau[(24u + m) * 32u + lid] *= tsc1;
            }
            uint k0_idx = uint(kl_b) * nc + c;
            float u0_cur = u_cell[k0_idx];
            float u1_cur = v_cell[k0_idx];
            float r_cur = rho_d[k0_idx];
            float bg_eff = ((f_p3.x > 0.0f) ? f_p3.x : 0.22f) * f_p1.z;
            for (uint k = uint(kl_b); k < nz; ++k) {
                uint cidx = k * nc + c;
                float inv_mass = 1.0f / max(r_cur * dz_c[cidx], 1.0e-4f);
                float r_nxt = (k + 1u < nz) ? rho_d[cidx + nc] : r_cur;
                float u0_nxt = (k + 1u < nz) ? u_cell[cidx + nc] : u0_cur;
                float u1_nxt = (k + 1u < nz) ? v_cell[cidx + nc] : u1_cur;
                float rw = 0.5f * (r_cur + r_nxt);
                float uw0 = 0.5f * (u0_cur + u0_nxt);
                float uw1 = 0.5f * (u1_cur + u1_nxt);
                float bv_k = aoba_ngwd_bv(theta_m, z_rel_c, gravity, k, nz, nc, c);
                float sat_base = sat_prefac * (rw / max(bv_k, 5.0e-3f));
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (uint m = 0u; m < M; ++m) {
                    float cb_m = sm_cb[m];
                    {
                        float tin = sm_tau[m * 32u + lid];
                        float c_hat = cb_m - uw0;
                        float sg = (((smask0 >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                        float tout = 0.0f;
                        if (c_hat * sg > c_min_crit) {
                            float ac = fabs(c_hat);
                            float c_eff = ac / (1.0f + ac * inv_cds);
                            tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                        }
                        float dtau = max(tin - tout, 0.0f);
                        float max_acc = inv_2dt * fabs(cb_m - u0_cur);
                        acc0 += clamp(bg_eff * (sg * dtau) * inv_mass, -max_acc, max_acc);
                        sm_tau[m * 32u + lid] = tout;
                    }
                    {
                        float tin = sm_tau[(24u + m) * 32u + lid];
                        float c_hat = cb_m - uw1;
                        float sg = (((smask1 >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                        float tout = 0.0f;
                        if (c_hat * sg > c_min_crit) {
                            float ac = fabs(c_hat);
                            float c_eff = ac / (1.0f + ac * inv_cds);
                            tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                        }
                        float dtau = max(tin - tout, 0.0f);
                        float max_acc = inv_2dt * fabs(cb_m - u1_cur);
                        acc1 += clamp(bg_eff * (sg * dtau) * inv_mass, -max_acc, max_acc);
                        sm_tau[(24u + m) * 32u + lid] = tout;
                    }
                }
                du_out[cidx] += clamp(acc0, -tend_max, tend_max);
                dv_out[cidx] += clamp(acc1, -tend_max, tend_max);
                r_cur = r_nxt;
                u0_cur = u0_nxt;
                u1_cur = u1_nxt;
            }
        } else {
            for (uint ax = 0u; ax < 2u; ++ax) {
                float u_src = (ax == 0u) ? u_fr_in[c] : v_fr_in[c];
                device const float* vel = (ax == 0u) ? u_cell : v_cell;
                float norm_g = 0.0f;
                uint sgn_mask = 0u;
                for (uint m = 0u; m < M; ++m) {
                    float cb_m = sm_cb[m];
                    float cr = cb_m - u_src;
                    if (cr >= 0.0f) sgn_mask |= (1u << m);
                    float g_v = (fabs(cr) > c_min_crit) ? exp(-(cr * inv_cw_pre) * (cr * inv_cw_pre)) : 0.0f;
                    sm_tau[m * 32u + lid] = g_v;
                    norm_g += g_v;
                }
                float t_sc = f_p1.x / max(norm_g, 1.0e-6f);
                for (uint m = 0u; m < M; ++m) sm_tau[m * 32u + lid] *= t_sc;

                float u_cur = vel[uint(kl_b) * nc + c];
                float r_cur = rho_d[uint(kl_b) * nc + c];
                for (uint k = uint(kl_b); k < nz; ++k) {
                    uint cidx = k * nc + c;
                    float inv_mass = 1.0f / max(r_cur * dz_c[cidx], 1.0e-4f);
                    float r_nxt = (k + 1u < nz) ? rho_d[cidx + nc] : r_cur;
                    float u_nxt = (k + 1u < nz) ? vel[cidx + nc] : u_cur;
                    float rw = 0.5f * (r_cur + r_nxt);
                    float uw = 0.5f * (u_cur + u_nxt);
                    float bv_k = aoba_ngwd_bv(theta_m, z_rel_c, gravity, k, nz, nc, c);
                    float sat_base = sat_prefac * (rw / max(bv_k, 5.0e-3f));
                    float acc = 0.0f;
                    for (uint m = 0u; m < M; ++m) {
                        float cb_m = sm_cb[m];
                        float tin = sm_tau[m * 32u + lid];
                        float c_hat = cb_m - uw;
                        float sg = (((sgn_mask >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                        float tout = 0.0f;
                        if (c_hat * sg > c_min_crit) {
                            float ac = fabs(c_hat);
                            float c_eff = ac / (1.0f + ac * inv_cds);
                            tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                        }
                        float dtau = max(tin - tout, 0.0f);
                        float max_acc = inv_2dt * fabs(cb_m - u_cur);
                        acc += clamp((((f_p3.x > 0.0f) ? f_p3.x : 0.22f) * f_p1.z) * (sg * dtau) * inv_mass, -max_acc, max_acc);
                        sm_tau[m * 32u + lid] = tout;
                    }
                    float acc_c = clamp(acc, -tend_max, tend_max);
                    if (ax == 0u) du_out[cidx] += acc_c;
                    else          dv_out[cidx] += acc_c;
                    r_cur = r_nxt;
                    u_cur = u_nxt;
                }
            }
        }
    }

    // 2. Convective wave axes (zonal + meridional, only when has_conv)
    if (do_conv) {
        float q_thr = 0.10f * q_max;
        float h_depth = 0.0f;
        uint k_top = 1u;
        float wq_sum = 0.0f, u_h_num = 0.0f, v_h_num = 0.0f, n_h_num = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + c;
            float qt = (pres_c[idx] > 8000.0f) ? max(q_conv_c[idx], 0.0f) : 0.0f;
            float dz_k = dz_c[idx];
            if (qt > q_thr) {
                h_depth += dz_k;
                k_top = k;
            }
            float wq = qt * dz_k;
            wq_sum += wq;
            u_h_num += wq * u_cell[idx];
            v_h_num += wq * v_cell[idx];
            n_h_num += wq * aoba_ngwd_bv(theta_m, z_rel_c, gravity, k, nz, nc, c);
        }
        h_depth = clamp(h_depth, 1000.0f, 16000.0f);
        uint kl_c = clamp(k_top, 1u, nz - 2u);
        float inv_wq = 1.0f / max(wq_sum, 1.0e-12f);
        float u_h = u_h_num * inv_wq;
        float v_h = v_h_num * inv_wq;
        float n_h = clamp(n_h_num * inv_wq, 8.0e-3f, 2.5e-2f);
        float sigma_c = clamp(((f_p3.z > 0.0f) ? f_p3.z : 0.60f) * n_h * h_depth * (1.0f / 3.14159265359f), 10.0f, 36.0f);
        float inv_sig = 1.0f / sigma_c;
        float q_amp = min(q_max / max(f_p2.y, 1.0e-8f), 4.0f);
        float tau_scale = 0.5f * f_p2.x * (q_amp * q_amp);
        float sat_prefac = 0.5f * k_h / float(max(int(M) - 1, 1));
        float eff_cv = f_p2.z;
        float inv_cds = 1.0f / max((f_p3.y > 0.0f) ? f_p3.y : 24.0f, 1.0f);

        if (M <= 24u) {
            float norm0 = 0.0f;
            float norm1 = 0.0f;
            uint smask0 = 0u;
            uint smask1 = 0u;
            for (uint m = 0u; m < M; ++m) {
                float cb_m = sm_cb[m];
                float cr0 = cb_m - u_h;
                float cr1 = cb_m - v_h;
                if (cr0 >= 0.0f) smask0 |= (1u << m);
                if (cr1 >= 0.0f) smask1 |= (1u << m);
                float xm0 = fabs(cr0) * inv_sig;
                float xm1 = fabs(cr1) * inv_sig;
                float sp0 = (fabs(cr0) > c_min_crit) ? (xm0 * exp(-0.5f * xm0 * xm0)) : 0.0f;
                float sp1 = (fabs(cr1) > c_min_crit) ? (xm1 * exp(-0.5f * xm1 * xm1)) : 0.0f;
                sm_tau[m * 32u + lid] = sp0;
                sm_tau[(24u + m) * 32u + lid] = sp1;
                norm0 += sp0;
                norm1 += sp1;
            }
            float tsc0 = tau_scale / max(norm0, 1.0e-6f);
            float tsc1 = tau_scale / max(norm1, 1.0e-6f);
            for (uint m = 0u; m < M; ++m) {
                sm_tau[m * 32u + lid] *= tsc0;
                sm_tau[(24u + m) * 32u + lid] *= tsc1;
            }
            uint kc0 = kl_c * nc + c;
            float u0_cur = u_cell[kc0];
            float u1_cur = v_cell[kc0];
            float r_cur = rho_d[kc0];
            for (uint k = kl_c; k < nz; ++k) {
                uint cidx = k * nc + c;
                float inv_mass = 1.0f / max(r_cur * dz_c[cidx], 1.0e-4f);
                float r_nxt = (k + 1u < nz) ? rho_d[cidx + nc] : r_cur;
                float u0_nxt = (k + 1u < nz) ? u_cell[cidx + nc] : u0_cur;
                float u1_nxt = (k + 1u < nz) ? v_cell[cidx + nc] : u1_cur;
                float rw = 0.5f * (r_cur + r_nxt);
                float uw0 = 0.5f * (u0_cur + u0_nxt);
                float uw1 = 0.5f * (u1_cur + u1_nxt);
                float bv_k = aoba_ngwd_bv(theta_m, z_rel_c, gravity, k, nz, nc, c);
                float sat_base = sat_prefac * (rw / max(bv_k, 5.0e-3f));
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (uint m = 0u; m < M; ++m) {
                    float cb_m = sm_cb[m];
                    {
                        float tin = sm_tau[m * 32u + lid];
                        float c_hat = cb_m - uw0;
                        float sg = (((smask0 >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                        float tout = 0.0f;
                        if (c_hat * sg > c_min_crit) {
                            float ac = fabs(c_hat);
                            float c_eff = ac / (1.0f + ac * inv_cds);
                            tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                        }
                        float dtau = max(tin - tout, 0.0f);
                        float max_acc = inv_2dt * fabs(cb_m - u0_cur);
                        acc0 += clamp(eff_cv * (sg * dtau) * inv_mass, -max_acc, max_acc);
                        sm_tau[m * 32u + lid] = tout;
                    }
                    {
                        float tin = sm_tau[(24u + m) * 32u + lid];
                        float c_hat = cb_m - uw1;
                        float sg = (((smask1 >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                        float tout = 0.0f;
                        if (c_hat * sg > c_min_crit) {
                            float ac = fabs(c_hat);
                            float c_eff = ac / (1.0f + ac * inv_cds);
                            tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                        }
                        float dtau = max(tin - tout, 0.0f);
                        float max_acc = inv_2dt * fabs(cb_m - u1_cur);
                        acc1 += clamp(eff_cv * (sg * dtau) * inv_mass, -max_acc, max_acc);
                        sm_tau[(24u + m) * 32u + lid] = tout;
                    }
                }
                du_out[cidx] += clamp(acc0, -tend_max, tend_max);
                dv_out[cidx] += clamp(acc1, -tend_max, tend_max);
                r_cur = r_nxt;
                u0_cur = u0_nxt;
                u1_cur = u1_nxt;
            }
        } else {
            for (uint ax = 0u; ax < 2u; ++ax) {
                float u_src = (ax == 0u) ? u_h : v_h;
                device const float* vel = (ax == 0u) ? u_cell : v_cell;
                float norm_s = 0.0f;
                uint sgn_mask = 0u;
                for (uint m = 0u; m < M; ++m) {
                    float cb_m = sm_cb[m];
                    float cr = cb_m - u_src;
                    if (cr >= 0.0f) sgn_mask |= (1u << m);
                    float xm = fabs(cr) * inv_sig;
                    float sp = (fabs(cr) > c_min_crit) ? (xm * exp(-0.5f * xm * xm)) : 0.0f;
                    sm_tau[m * 32u + lid] = sp;
                    norm_s += sp;
                }
                float t_sc = tau_scale / max(norm_s, 1.0e-6f);
                for (uint m = 0u; m < M; ++m) sm_tau[m * 32u + lid] *= t_sc;

                float u_cur = vel[kl_c * nc + c];
                float r_cur = rho_d[kl_c * nc + c];
                for (uint k = kl_c; k < nz; ++k) {
                    uint cidx = k * nc + c;
                    float inv_mass = 1.0f / max(r_cur * dz_c[cidx], 1.0e-4f);
                    float r_nxt = (k + 1u < nz) ? rho_d[cidx + nc] : r_cur;
                    float u_nxt = (k + 1u < nz) ? vel[cidx + nc] : u_cur;
                    float rw = 0.5f * (r_cur + r_nxt);
                    float uw = 0.5f * (u_cur + u_nxt);
                    float bv_k = aoba_ngwd_bv(theta_m, z_rel_c, gravity, k, nz, nc, c);
                    float sat_base = sat_prefac * (rw / max(bv_k, 5.0e-3f));
                    float acc = 0.0f;
                    for (uint m = 0u; m < M; ++m) {
                        float cb_m = sm_cb[m];
                        float tin = sm_tau[m * 32u + lid];
                        float c_hat = cb_m - uw;
                        float sg = (((sgn_mask >> m) & 1u) != 0u) ? 1.0f : -1.0f;
                        float tout = 0.0f;
                        if (c_hat * sg > c_min_crit) {
                            float ac = fabs(c_hat);
                            float c_eff = ac / (1.0f + ac * inv_cds);
                            tout = min(tin, sat_base * (c_eff * c_eff * c_eff));
                        }
                        float dtau = max(tin - tout, 0.0f);
                        float max_acc = inv_2dt * fabs(cb_m - u_cur);
                        acc += clamp(eff_cv * (sg * dtau) * inv_mass, -max_acc, max_acc);
                        sm_tau[m * 32u + lid] = tout;
                    }
                    float acc_c = clamp(acc, -tend_max, tend_max);
                    if (ax == 0u) du_out[cidx] += acc_c;
                    else          dv_out[cidx] += acc_c;
                    r_cur = r_nxt;
                    u_cur = u_nxt;
                }
            }
        }
    }
}

kernel void crm_spatial_head_eval(
    device const float* sub_maps    [[buffer(0)]],   // [B, c_in, ny, nx]
    device const float* gb          [[buffer(1)]],   // [B, 32]
    device const float* w1          [[buffer(2)]],   // [16, c_in, kh, 3] (kh=1 if ny==1 else 3, c_in<=8)
    device const float* b1          [[buffer(3)]],   // [16]
    device const float* w2          [[buffer(4)]],   // [16, 16, kh, 3]
    device const float* b2          [[buffer(5)]],   // [16]
    device const float* wo          [[buffer(6)]],   // [5, 16]
    device const float* bo          [[buffer(7)]],   // [5]
    device float* score_cld         [[buffer(8)]],   // [B, ny, nx]
    device float* score_prec        [[buffer(9)]],   // [B, ny, nx]
    device float* dthm_cp           [[buffer(10)]],  // [B, ny, nx]
    device float* dqv_cp            [[buffer(11)]],  // [B, ny, nx]
    device float* u_gust            [[buffer(12)]],  // [B, ny, nx]
    constant ulong4& u_dim          [[buffer(13)]],  // [B, c_in, ny, nx]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lid                        [[thread_position_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    uint B = uint(u_dim.x);
    uint c_in = uint(u_dim.y);
    uint c_loop = min(c_in, 8u);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint n_sub = ny * nx;
    uint b_per_tg = 32u / n_sub;
    uint loc_b = lid / n_sub;
    uint s = lid - loc_b * n_sub;
    uint b = tg_id * b_per_tg + loc_b;
    bool active = (b < B);
    uint b_s = active ? b : 0u;
    uint iy = s / nx;
    uint ix = s - iy * nx;
    uint lane_base = simd_lane - s;
    uint ixm = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ixp = (ix + 1u < nx) ? (ix + 1u) : 0u;

    float x_in[8];
    for (uint ci = 0u; ci < 8u; ++ci) {
        x_in[ci] = (ci < c_loop) ? sub_maps[((b_s * c_in + ci) * ny + iy) * nx + ix] : 0.0f;
    }

    float s_act[16];
    for (uint co = 0u; co < 16u; ++co) s_act[co] = b1[co];

    if (ny == 1u) {
        ushort lx0 = ushort(lane_base + ixm);
        ushort lx2 = ushort(lane_base + ixp);
        for (uint ci = 0u; ci < c_loop; ++ci) {
            float xv = x_in[ci];
            float v0 = simd_shuffle(xv, lx0);
            float v1 = xv;
            float v2 = simd_shuffle(xv, lx2);
            for (uint co = 0u; co < 16u; ++co) {
                uint wb = (co * c_loop + ci) * 3u;
                s_act[co] = fma(w1[wb], v0, fma(w1[wb + 1u], v1, fma(w1[wb + 2u], v2, s_act[co])));
            }
        }
    } else {
        uint iym = (iy > 0u) ? (iy - 1u) : (ny - 1u);
        uint iyp = (iy + 1u < ny) ? (iy + 1u) : 0u;
        uint ys[3] = {iym, iy, iyp};
        uint xs[3] = {ixm, ix, ixp};
        for (uint ci = 0u; ci < c_loop; ++ci) {
            float xv = x_in[ci];
            for (uint dy = 0u; dy < 3u; ++dy) {
                uint ynb = ys[dy] * nx;
                for (uint dx = 0u; dx < 3u; ++dx) {
                    float vn = simd_shuffle(xv, ushort(lane_base + ynb + xs[dx]));
                    uint tap = dy * 3u + dx;
                    for (uint co = 0u; co < 16u; ++co) {
                        s_act[co] = fma(w1[(co * c_loop + ci) * 9u + tap], vn, s_act[co]);
                    }
                }
            }
        }
    }

    // SiLU -> FiLM modulation -> SiLU
    uint gb_base = b_s * 32u;
    for (uint co = 0u; co < 16u; ++co) {
        float h = s_act[co] * aoba_sigmoid(s_act[co]);
        float g = gb[gb_base + co];
        float bt = gb[gb_base + 16u + co];
        float f = h * (1.0f + 0.25f * tanh(g)) + 0.25f * bt;
        s_act[co] = f * aoba_sigmoid(f);
    }

    // Conv2 + residual
    float s2[16];
    for (uint co = 0u; co < 16u; ++co) s2[co] = b2[co];
    if (ny == 1u) {
        ushort lx0 = ushort(lane_base + ixm);
        ushort lx2 = ushort(lane_base + ixp);
        for (uint ci = 0u; ci < 16u; ++ci) {
            float sv = s_act[ci];
            float v0 = simd_shuffle(sv, lx0);
            float v1 = sv;
            float v2 = simd_shuffle(sv, lx2);
            for (uint co = 0u; co < 16u; ++co) {
                uint wb = (co * 16u + ci) * 3u;
                s2[co] = fma(w2[wb], v0, fma(w2[wb + 1u], v1, fma(w2[wb + 2u], v2, s2[co])));
            }
        }
    } else {
        uint iym = (iy > 0u) ? (iy - 1u) : (ny - 1u);
        uint iyp = (iy + 1u < ny) ? (iy + 1u) : 0u;
        uint ys[3] = {iym, iy, iyp};
        uint xs[3] = {ixm, ix, ixp};
        for (uint ci = 0u; ci < 16u; ++ci) {
            float sv = s_act[ci];
            for (uint dy = 0u; dy < 3u; ++dy) {
                uint ynb = ys[dy] * nx;
                for (uint dx = 0u; dx < 3u; ++dx) {
                    float vn = simd_shuffle(sv, ushort(lane_base + ynb + xs[dx]));
                    uint tap = dy * 3u + dx;
                    for (uint co = 0u; co < 16u; ++co) {
                        s2[co] = fma(w2[(co * 16u + ci) * 9u + tap], vn, s2[co]);
                    }
                }
            }
        }
    }
    for (uint co = 0u; co < 16u; ++co) {
        s_act[co] += s2[co] * aoba_sigmoid(s2[co]);
    }

    // 1x1 conv_out -> 5 spatial maps + zero-mean cold-pool reductions via simd_shuffle_xor
    float lg[5];
    for (uint o = 0u; o < 5u; ++o) {
        float acc = bo[o];
        uint ob = o * 16u;
        for (uint ci = 0u; ci < 16u; ++ci) {
            acc = fma(wo[ob + ci], s_act[ci], acc);
        }
        lg[o] = acc;
    }
    float dt_raw = 8.0f * tanh(lg[2] * 0.25f);
    float dq_raw = 6.0e-3f * tanh(lg[3] * 0.25f);
    float dt_sum = dt_raw;
    float dq_sum = dq_raw;
    for (uint off = 1u; off < n_sub; off <<= 1u) {
        dt_sum += simd_shuffle_xor(dt_sum, ushort(off));
        dq_sum += simd_shuffle_xor(dq_sum, ushort(off));
    }
    float inv_nsub = 1.0f / float(n_sub);
    float ug_v = clamp(aoba_softplus(lg[4] - 2.0f) * 2.0f, 0.0f, 15.0f);

    if (active) {
        uint out_i = b_s * n_sub + s;
        score_cld[out_i]  = lg[0];
        score_prec[out_i] = lg[1];
        dthm_cp[out_i]    = dt_raw - dt_sum * inv_nsub;
        dqv_cp[out_i]     = dq_raw - dq_sum * inv_nsub;
        u_gust[out_i]     = ug_v;
    }
}

kernel void crm_ens_mean_unc_transpose(
    device const float* pa          [[buffer(0)]],   // [B_c, 10, nz]
    device const float* sa          [[buffer(1)]],   // [B_c, 3]
    device const float* pb          [[buffer(2)]],   // [B_c, 10, nz]
    device const float* sb          [[buffer(3)]],   // [B_c, 3]
    device float* p_mean_soa        [[buffer(4)]],   // [10, nz, N_tot]
    device float* s_mean            [[buffer(5)]],   // [N_tot, 3]
    device float* unc_out           [[buffer(6)]],   // [N_tot]
    constant ulong4& u_dim          [[buffer(7)]],   // [B_c, nz, N_tot, col_off]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lid                        [[thread_position_in_threadgroup]])
{
    uint B_c = uint(u_dim.x);
    uint nz = uint(u_dim.y & 0xFFFFul);
    uint n_prof = uint(u_dim.y >> 16ul);
    if (n_prof == 0u) n_prof = 11u;
    uint N_tot = uint(u_dim.z);
    uint col_off = uint(u_dim.w);

    uint b_base = tg_id * 32u;
    uint b_rows = (b_base < B_c) ? min(32u, B_c - b_base) : 0u;
    if (b_rows == 0u) return;

    // 4-warp TG (`group_size = 128`): each warp owns 2 of the 8 profile features -> 4x parallelism!
    uint w = lid >> 5u;
    uint l = lid & 31u;
    threadgroup float sm_m[4 * 32 * 33];
    threadgroup float sm_u[4 * 32];
    threadgroup float* wm = sm_m + w * (32u * 33u);

    if (l < b_rows) sm_u[w * 32u + l] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint col_g = col_off + b_base + l;
    bool col_ok = (l < b_rows);

    for (uint fi = 0u; fi < 3u; ++fi) {
        uint f = w + fi * 4u;
        if (f >= n_prof) continue;
        for (uint k0 = 0u; k0 < nz; k0 += 32u) {
            uint k_len = min(32u, nz - k0);
            uint k_r = k0 + l;
            bool k_ok = (l < k_len);
            for (uint r = 0u; r < b_rows; ++r) {
                float mv = 0.0f;
                float dv = 0.0f;
                if (k_ok) {
                    uint src_i = ((b_base + r) * n_prof + f) * nz + k_r;
                    float a = pa[src_i];
                    float b = pb[src_i];
                    a = (isnan(a) || isinf(a)) ? 0.0f : a;
                    b = (isnan(b) || isinf(b)) ? 0.0f : b;
                    // Exact train-inference parity: pass head_a into the nonlinear closure to avoid
                    // convex Jensen contraction from raw logit averaging before sigmoid/softplus.
                    mv = a;
                    dv = fabs(a - b);
                }
                wm[r * 33u + l] = mv;
                // Warp-wide sum of |a - b| across k_r in 5 register shuffles (0 extra TG mem!)
                for (uint off = 1u; off < 32u; off <<= 1u) dv += simd_shuffle_xor(dv, ushort(off));
                if (l == 0u) sm_u[w * 32u + r] += dv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (col_ok) {
                for (uint j = 0u; j < k_len; ++j) {
                    p_mean_soa[(f * nz + k0 + j) * N_tot + col_g] = wm[l * 33u + j];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w == 0u && col_ok) {
        float u_prof_sum = sm_u[l] + sm_u[32u + l] + sm_u[64u + l] + sm_u[96u + l];
        uint src_s = (b_base + l) * 3u;
        uint dst_s = col_g * 3u;
        float u_scal = 0.0f;
        for (uint j = 0u; j < 3u; ++j) {
            float a = sa[src_s + j];
            float b = sb[src_s + j];
            a = (isnan(a) || isinf(a)) ? 0.0f : a;
            b = (isnan(b) || isinf(b)) ? 0.0f : b;
            s_mean[dst_s + j] = a;
            u_scal += fabs(a - b);
        }
        unc_out[col_g] = u_prof_sum / (float(n_prof) * float(nz)) + u_scal * (1.0f / 3.0f);
    }
}

// =========================================================================
// 35. Fused Multi-Tracer OGCM Flux-Increment Implicit Vertical Diffusion
//     Factors tridiagonal matrix ONCE per ocean column across all B tracers
//     with exact telescoping flux + Neumaier/Kahan summation (zero temp 3D)
// =========================================================================
kernel void ogcm_multi_vdiff_col(
    device const int* wet_c0_idx    [[buffer(0)]],  // [n_wet_c0] surface-wet columns
    device float* q_io              [[buffer(1)]],  // [B, nzo, nc] in-place
    device float* q_comp_io         [[buffer(2)]],  // [B, nzo, nc] in-place
    device const float* c_dif       [[buffer(3)]],  // [nzo-1, nc]
    device const float* h_eff       [[buffer(4)]],  // [nzo, nc]
    device const float* wet_cf      [[buffer(5)]],  // [nzo, nc]
    constant ulong4& u_dim          [[buffer(6)]],  // [B, nzo, nc, clamp_nonneg_mask]
    constant ulong4& u_dim2         [[buffer(7)]],  // [n_wet_c0, 0, kahan_map, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint B = uint(u_dim.x);
    uint nzo = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint clamp_mask = uint(u_dim.w);
    uint n_wet = uint(u_dim2.x);
    ulong kahan_map = ulong(u_dim2.z);
    if (gid >= n_wet || nzo < 2u || nzo > 64u || B == 0u) return;
    uint c = uint(wet_c0_idx[gid]);

    float c_st[64];
    float inv_den[64];
    float dq_st[64];
    float cd_loc[64];
    float h_inv_loc[64];

    // Factor shared tridiagonal operator (I + L) ONCE per column across all B tracers
    uint k_bot = 0u;
    float cd_prev = 0.0f;
    float cp_prev = 0.0f;
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        if (wet_cf[idx] < 0.5f) break;
        k_bot = k;
        float h_inv = 1.0f / h_eff[idx];
        float cd_k = (k + 1u < nzo && wet_cf[(k + 1u) * nc + c] > 0.5f) ? c_dif[idx] : 0.0f;
        cd_loc[k] = cd_k;
        h_inv_loc[k] = h_inv;
        float a_k = (k > 0u) ? (-cd_prev * h_inv) : 0.0f;
        float d_k = (k + 1u < nzo) ? (-cd_k * h_inv) : 0.0f;
        float b_k = 1.0f - a_k - d_k;
        float inv_d = (k == 0u) ? (1.0f / b_k) : (1.0f / (b_k - a_k * cp_prev));
        cp_prev = d_k * inv_d;
        c_st[k] = cp_prev;
        inv_den[k] = inv_d;
        cd_prev = cd_k;
    }

    uint stride_b = nzo * nc;
    for (uint b = 0u; b < B; ++b) {
        uint base = b * stride_b;
        bool do_clamp = ((clamp_mask & (1u << b)) != 0u);
        uint c_nib = (kahan_map == 0ul) ? b : uint((kahan_map >> (4u * b)) & 15ul);
        uint c_base = c_nib * stride_b;

        // Forward Thomas sweep for increment dq
        float q_cur = q_io[base + c];
        float cd_p = 0.0f;
        float f_p = 0.0f;
        float x_prev = 0.0f;
        for (uint k = 0u; k <= k_bot; ++k) {
            float h_inv = h_inv_loc[k];
            float cd_k = (k < k_bot) ? cd_loc[k] : 0.0f;
            float q_next = (k < k_bot) ? q_io[base + (k + 1u) * nc + c] : q_cur;
            float f_k = cd_k * (q_next - q_cur);
            float rhs = (f_k - f_p) * h_inv;
            float a_k = (k > 0u) ? (-cd_p * h_inv) : 0.0f;
            x_prev = (k == 0u) ? (rhs * inv_den[0]) : ((rhs - a_k * x_prev) * inv_den[k]);
            dq_st[k] = x_prev;
            cd_p = cd_k;
            f_p = f_k;
            q_cur = q_next;
        }
        // Back-substitution
        float x_next = dq_st[k_bot];
        for (int k = int(k_bot) - 1; k >= 0; --k) {
            uint uk = uint(k);
            x_next = dq_st[uk] - c_st[uk] * x_next;
            dq_st[uk] = x_next;
        }
        // Telescoping flux reconstruction + optional mapped Neumaier/Kahan update
        float f_imp_p = 0.0f;
        float qk = q_io[base + c];
        for (uint k = 0u; k <= k_bot; ++k) {
            uint idx = k * nc + c;
            float h_inv = h_inv_loc[k];
            float q_n = (k < k_bot) ? q_io[base + (k + 1u) * nc + c] : qk;
            float f_imp_k = (k < k_bot) ? (cd_loc[k] * ((q_n - qk) + (dq_st[k + 1u] - dq_st[k]))) : 0.0f;
            float dq_cons = (f_imp_k - f_imp_p) * h_inv;
            if (c_nib == 15u) {
                float q_new = qk + dq_cons;
                q_io[base + idx] = do_clamp ? max(q_new, 0.0f) : q_new;
            } else {
                float qc_old = q_comp_io[c_base + idx];
                float d_eff = dq_cons + qc_old;
                float q_new = qk + d_eff;
                float qc_new = (fabs(qk) >= fabs(d_eff)) ? ((qk - q_new) + d_eff) : ((d_eff - q_new) + qk);
                q_io[base + idx] = do_clamp ? max(q_new, 0.0f) : q_new;
                q_comp_io[c_base + idx] = qc_new;
            }
            f_imp_p = f_imp_k;
            qk = q_n;
        }
    }
}

// =========================================================================
// 36. Fused CRM Non-Inductive Charging Lightning & Cold-Cloud Depth Kernel
//     1 thread per subcolumn (c, s): zero 4D intermediate allocations
// =========================================================================
kernel void crm_lightning_col(
    device const float* rho_d       [[buffer(0)]],  // [nz, M]
    device const float* theta_m     [[buffer(1)]],  // [nz, M]
    device const float* q_v         [[buffer(2)]],  // [nz, M]
    device const float* q_i         [[buffer(3)]],  // [nz, M]
    device const float* q_p         [[buffer(4)]],  // [nz, M]
    device const float* w_stag      [[buffer(5)]],  // [nz+1, M]
    device const float* z_c         [[buffer(6)]],  // [nz, nc] or [nz]
    device const float* dz_c        [[buffer(7)]],  // [nz, nc] or [nz]
    device const float* q_g_prog    [[buffer(8)]],  // [nz, M] (dummy [1] if has_qg==0)
    device const float* q_s_prog    [[buffer(9)]],  // [nz, M] (dummy [1] if has_qs==0)
    device float* out_4             [[buffer(10)]], // [4, M]: flash_tot, flash_cg, f_cg, ccd_km
    constant ulong4& u_dim          [[buffer(11)]], // [nz, nc, n_sub, flags]
    constant float4& f_p0           [[buffer(12)]], // [cal_factor, p_ref, r_d, cp_d]
    constant float4& f_p1           [[buffer(13)]], // [rv_over_rd, t0_p, t00_p, t0_g]
    constant float4& f_p2           [[buffer(14)]], // [t00_g, t_freeze, t_charge_k, t_sigma_k]
    uint tid                        [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint n_sub = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    uint M = nc * n_sub;
    if (tid >= M || nz == 0u) return;

    uint c = tid / n_sub;
    bool has_qg = ((flags & 1u) != 0u);
    bool has_qs = ((flags & 2u) != 0u);
    bool z_is_2d = ((flags & 4u) != 0u);

    float c_scale = f_p0.x;
    float p_ref = f_p0.y;
    float r_d = f_p0.z;
    float cp_d = f_p0.w;
    float cv_d = cp_d - r_d;
    float gamma_d = cp_d / cv_d;
    float kappa_d = r_d / cp_d;
    float rv_over_rd = f_p1.x;
    float t0_p = f_p1.y;
    float t00_p = f_p1.z;
    float t0_g = f_p1.w;
    float t00_g = f_p2.x;
    float t_freeze = f_p2.y;
    float t_charge_k = (f_p2.z > 100.0f) ? f_p2.z : 258.15f;
    float inv_t_sigma = 1.0f / max((f_p2.w > 0.5f) ? f_p2.w : 7.0f, 0.5f);
    float inv_dt_p = 1.0f / max(t0_p - t00_p, 1.0f);
    float inv_dt_g = 1.0f / max(t0_g - t00_g, 1.0f);

    float gfx_max = 0.0f;
    float gfx_chg = 0.0f;
    float iwp_tot = 0.0f;
    float z_freeze = 0.0f;
    float z_ice_top = 0.0f;

    float w_prev = w_stag[tid];
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * M + tid;
        uint zidx = z_is_2d ? (k * nc + c) : k;
        float rd = rho_d[idx];
        float thm = theta_m[idx];
        float qv = q_v[idx];
        float qi_pos = max(q_i[idx], 0.0f);
        float w_next = w_stag[(k + 1u) * M + tid];
        float w_up = max(0.5f * (w_prev + w_next), 0.0f);
        w_prev = w_next;

        // Exact thermodynamic diagnosis T(rho_d, theta_m, q_v)
        float arg_p = max((rd * r_d * thm) / p_ref, 1.0e-12f);
        float pres = p_ref * pow(arg_p, gamma_d);
        float pi_ex = pow(max(pres / p_ref, 1.0e-12f), kappa_d);
        float temp = (thm * pi_ex) / max(1.0f + rv_over_rd * qv, 0.5f);

        float q_g = 0.0f;
        float q_p_ice = 0.0f;
        if (has_qg) {
            q_g = max(q_g_prog[idx], 0.0f);
            float q_s = has_qs ? max(q_s_prog[idx], 0.0f) : 0.0f;
            q_p_ice = q_g + q_s;
        } else {
            float f_ice_p = clamp((t0_p - temp) * inv_dt_p, 0.0f, 1.0f);
            float f_graup = 0.25f * clamp((temp - t00_g) * inv_dt_g, 0.0f, 1.0f);
            q_p_ice = f_ice_p * max(q_p[idx], 0.0f);
            q_g = q_p_ice * f_graup;
        }

        float dz_k = dz_c[zidx];
        float zc_k = z_c[zidx];
        float q_ice_tot = qi_pos + q_p_ice;
        iwp_tot += rd * dz_k * q_ice_tot;

        if (w_up > 0.0f && q_g > 0.0f) {
            float dt_c = (temp - t_charge_k) * inv_t_sigma;
            float t_wt = exp(-(dt_c * dt_c));
            float base_g = t_wt * rd * (1000.0f * q_g);
            float g_lin = base_g * w_up;
            if (g_lin > gfx_max) gfx_max = g_lin;
            float g_chg = base_g * pow(w_up, 1.65f);
            if (g_chg > gfx_chg) gfx_chg = g_chg;
        }
        if (temp >= t_freeze && zc_k < 12000.0f && zc_k > z_freeze) z_freeze = zc_k;
        if (q_ice_tot >= 1.0e-5f && zc_k < 22000.0f && zc_k > z_ice_top) z_ice_top = zc_k;
    }

    float f1 = 0.042f * gfx_chg;
    float core_r = gfx_max / (gfx_max + 1.8f);
    float f2 = 0.20f * iwp_tot * (core_r * core_r);
    float inv_5min_km2 = 1.0f / (300.0f * 1.0e6f);
    float flash_tot = max(c_scale * (0.95f * f1 + 0.05f * f2) * inv_5min_km2, 0.0f);

    float ccd_km = max((z_ice_top - z_freeze) * 1.0e-3f, 0.0f);
    float h_p = clamp(ccd_km, 5.5f, 14.0f);
    float h2 = h_p * h_p;
    float h3 = h2 * h_p;
    float h4 = h2 * h2;
    float z_ic_cg = clamp(0.021f * h4 - 0.648f * h3 + 7.493f * h2 - 36.54f * h_p + 63.09f, 1.0f, 19.0f);
    float f_cg = 1.0f / (1.0f + z_ic_cg);
    float flash_cg = flash_tot * f_cg;

    out_4[tid] = flash_tot;
    out_4[M + tid] = flash_cg;
    out_4[2u * M + tid] = f_cg;
    out_4[3u * M + tid] = ccd_km;
}

// =========================================================================
// 37. Fused Land Carbon + Nitrogen + 5-Layer Permafrost + SPITFIRE Wildfire
//     Early-skips ~70% ocean tiles immediately; 5-layer soil in registers
// =========================================================================
kernel void land_carbon_cn_fire_prep_tile(
    device const int* surf_type     [[buffer(0)]],  // [M] (1 = SURF_LAND)
    device const float* f_in        [[buffer(1)]],  // [14, M]
    device const float* t_soil      [[buffer(2)]],  // [5, M]
    device const float* w_liq       [[buffer(3)]],  // [5, M]
    device const float* w_ice       [[buffer(4)]],  // [5, M]
    device float* c_1d_io           [[buffer(5)]],  // [10, M]: cl, cr, cw, clf, cls, comp_l, comp_r, comp_w, comp_lf, comp_ls
    device float* c_soil_io         [[buffer(6)]],  // [5, M]
    device float* c_soil_comp_io    [[buffer(7)]],  // [5, M]
    device float* n_1d_io           [[buffer(8)]],  // [12, M]: nl, nr, nw, nlf, nls, nmin + 6 comps
    device float* n_soil_io         [[buffer(9)]],  // [5, M]
    device float* n_soil_comp_io    [[buffer(10)]], // [5, M]
    device float* aux_io            [[buffer(11)]], // [4, M]: phi_n, fire_di, fire_accum, f_root_alloc
    device float* fire_out          [[buffer(12)]], // [10, M]: can_sust, fdi, d_major, i_byram, sh_m, p_mort, p_burn_cont, gpp, ra_eff, rh_kg
    device float* n_diag_out        [[buffer(13)]], // [5, M]: bnf, u_soil, n_dep_in, n_leach, n_denit
    constant ulong4& u_dim          [[buffer(14)]], // [M, enable_n, use_maml, 0]
    constant float4& f_p0           [[buffer(15)]], // [dt, sec_per_yr, crm_dx_m, soil_porosity]
    constant float4& f_p1           [[buffer(16)]], // [tau_leaf_yr, tau_root_yr, tau_wood_yr, tau_soil_base_yr]
    constant float4& f_p2           [[buffer(17)]], // [soil_q10, fire_ignit_eff, fire_max_rate_yr, soil_frozen_suppress]
    constant float4& f_p3           [[buffer(18)]], // [fire_max_duration_min, fire_ros_base_m_min, n_leach_rate_yr, n_denit_rate_yr]
    uint i                          [[thread_position_in_grid]])
{
    uint M = uint(u_dim.x);
    bool enable_n = (uint(u_dim.y) != 0u);
    if (i >= M) return;

    if (surf_type[i] != 1) {
        aux_io[i] = 1.0f;
        aux_io[M + i] = 0.0f;
        aux_io[2u * M + i] = 0.0f;
        aux_io[3u * M + i] = 0.35f;
        for (uint k = 0u; k < 10u; ++k) fire_out[k * M + i] = 0.0f;
        for (uint k = 0u; k < 5u; ++k) n_diag_out[k * M + i] = 0.0f;
        return;
    }

    float dt = f_p0.x;
    float sec_yr = f_p0.y;
    float crm_dx = f_p0.z;
    float soil_por = f_p0.w;
    float tau_leaf_yr = f_p1.x;
    float tau_root_yr = f_p1.y;
    float tau_wood_yr = f_p1.z;
    float tau_soil_base_yr = f_p1.w;
    float soil_q10 = f_p2.x;
    float fire_ignit_eff = f_p2.y;
    float fire_max_rate_yr = f_p2.z;
    float soil_frz_sup = f_p2.w;
    float fire_max_dur_min = (f_p3.x > 0.0f) ? f_p3.x : 241.0f;
    float fire_ros_base = (f_p3.y > 0.0f) ? f_p3.y : 3.5f;
    float n_leach_rate = (f_p3.z > 0.0f) ? f_p3.z : 0.22f;
    float n_denit_rate = (f_p3.w > 0.0f) ? f_p3.w : 0.28f;
    float dt_yr = dt / sec_yr;
    float slow_acc = (u_dim.w > 0ul) ? (float(u_dim.w) * 0.001f) : 1.0f;
    float dt_yr_slow = dt_yr * slow_acc;
    float inv_dt = 1.0f / max(dt, 1.0f);

    // Unpack forcing [17, M]
    float gpp_umol_raw = f_in[i];
    float rleaf_umol_raw = f_in[M + i];
    float gpp_umol = (gpp_umol_raw >= 0.0f && gpp_umol_raw <= 500.0f) ? gpp_umol_raw : ((gpp_umol_raw == gpp_umol_raw) ? clamp(gpp_umol_raw, 0.0f, 500.0f) : 0.0f);
    float rleaf_umol = (rleaf_umol_raw >= 0.0f && rleaf_umol_raw <= 500.0f) ? rleaf_umol_raw : ((rleaf_umol_raw == rleaf_umol_raw) ? clamp(rleaf_umol_raw, 0.0f, 500.0f) : 0.0f);
    float h_canopy = max(f_in[2u * M + i], 0.0f);
    float f_snow = f_in[3u * M + i];
    float t_sfc_k = f_in[4u * M + i];
    float vpd_pa = f_in[5u * M + i];
    float u10_ms = f_in[6u * M + i];
    float precip_s = f_in[7u * M + i];
    float vc25_in = f_in[8u * M + i];
    float fevg_in = f_in[9u * M + i];
    float transp_s = max(f_in[10u * M + i], 0.0f);
    float n_dep_s = max(f_in[11u * M + i], 0.0f);
    float cg_rate = max(f_in[12u * M + i], 0.0f);
    float fc4_in = clamp(f_in[13u * M + i], 0.0f, 1.0f);
    float slope_tan = clamp(f_in[14u * M + i], 0.0f, 0.75f);
    float lai_in = max(f_in[15u * M + i], 0.25f);
    float f_crop_in = clamp(f_in[16u * M + i], 0.0f, 1.0f);

    float c_leaf_r = c_1d_io[i];
    float c_root_r = c_1d_io[M + i];
    float c_wood_r = c_1d_io[2u * M + i];
    float c_lf_r   = c_1d_io[3u * M + i];
    float c_ls_r   = c_1d_io[4u * M + i];
    float c_leaf = (c_leaf_r >= 0.0f && c_leaf_r <= 150.0f) ? c_leaf_r : ((c_leaf_r == c_leaf_r) ? clamp(c_leaf_r, 0.0f, 150.0f) : 0.0f);
    float c_root = (c_root_r >= 0.0f && c_root_r <= 150.0f) ? c_root_r : ((c_root_r == c_root_r) ? clamp(c_root_r, 0.0f, 150.0f) : 0.0f);
    float c_wood = (c_wood_r >= 0.0f && c_wood_r <= 250.0f) ? c_wood_r : ((c_wood_r == c_wood_r) ? clamp(c_wood_r, 0.0f, 250.0f) : 0.0f);
    float c_lf   = (c_lf_r   >= 0.0f && c_lf_r   <= 150.0f) ? c_lf_r   : ((c_lf_r   == c_lf_r)   ? clamp(c_lf_r,   0.0f, 150.0f) : 0.0f);
    float c_ls   = (c_ls_r   >= 0.0f && c_ls_r   <= 150.0f) ? c_ls_r   : ((c_ls_r   == c_ls_r)   ? clamp(c_ls_r,   0.0f, 150.0f) : 0.0f);
    float cl_cmp_r = c_1d_io[5u * M + i];
    float cr_cmp_r = c_1d_io[6u * M + i];
    float cw_cmp_r = c_1d_io[7u * M + i];
    float clf_cmp_r = c_1d_io[8u * M + i];
    float cls_cmp_r = c_1d_io[9u * M + i];
    float cl_cmp = (cl_cmp_r >= -1.0f && cl_cmp_r <= 1.0f) ? cl_cmp_r : 0.0f;
    float cr_cmp = (cr_cmp_r >= -1.0f && cr_cmp_r <= 1.0f) ? cr_cmp_r : 0.0f;
    float cw_cmp = (cw_cmp_r >= -1.0f && cw_cmp_r <= 1.0f) ? cw_cmp_r : 0.0f;
    float clf_cmp = (clf_cmp_r >= -1.0f && clf_cmp_r <= 1.0f) ? clf_cmp_r : 0.0f;
    float cls_cmp = (cls_cmp_r >= -1.0f && cls_cmp_r <= 1.0f) ? cls_cmp_r : 0.0f;

    float gpp = max(gpp_umol, 0.0f) * 12.011e-9f;
    float r_leaf = max(rleaf_umol, 0.0f) * 12.011e-9f;
    float t0_c = clamp(t_soil[i] - 273.15f, -40.0f, 50.0f);
    float q10_veg = pow(soil_q10, 0.1f * (t0_c - 25.0f));
    float cw_pos = max(c_wood, 0.0f);
    float c_sap_tgt = (0.045f * lai_in + 0.015f) * max(h_canopy, 0.5f);
    float c_sap = min(cw_pos, min(c_sap_tgt, 0.35f * cw_pos + 0.60f));
    float r_maint = r_leaf + c_sap * (0.022f / sec_yr) * q10_veg + max(c_root, 0.0f) * (0.14f / sec_yr) * q10_veg;
    float surplus = max(gpp - r_maint, 0.0f);
    float ra = r_maint + 0.20f * surplus;
    float npp = gpp - ra;

    // 5-layer soil environment (depths: 0.05, 0.15, 0.40, 0.80, 3.10 m = 4.50 m total)
    const float dz[5] = {0.05f, 0.15f, 0.40f, 0.80f, 3.10f};
    const float z_mid[5] = {0.025f, 0.125f, 0.40f, 1.00f, 2.95f};
    float f_t_s[5], f_frz[5], f_mst[5], env_s[5], sat_0 = 0.0f, sat_sub = 0.0f;
    float w_root_col = 0.0f;
    for (uint k = 0u; k < 5u; ++k) {
        uint idx = k * M + i;
        float tsc = clamp(t_soil[idx] - 273.15f, -45.0f, 50.0f);
        float ft = pow(soil_q10, 0.1f * (tsc - 25.0f));
        float wl = w_liq[idx];
        float wi = w_ice[idx];
        float fi = clamp(wi / max(wl + wi, 1.0e-6f), 0.0f, 1.0f);
        float ff = (1.0f - fi) + soil_frz_sup * fi;
        float sf = clamp(wl / soil_por, 0.0f, 1.0f);
        float fm = clamp(0.15f + 0.85f * sin(3.14159265359f * clamp(sf, 0.0f, 0.95f)), 0.10f, 1.0f);
        f_t_s[k] = ft;
        f_frz[k] = ff;
        f_mst[k] = fm;
        env_s[k] = ft * ff * fm;
        if (k == 0u) sat_0 = sf;
        else if (k == 1u) sat_sub += 0.40f * sf;
        else if (k == 2u) sat_sub += 0.35f * sf;
        else if (k == 3u) sat_sub += 0.25f * sf;
        if (k < 3u) w_root_col += wl * dz[k] * 1000.0f;
    }
    w_root_col = max(w_root_col, 15.0f);
    float f_mst_root = 0.5f * (f_mst[0] + f_mst[1]);

    float hc_pos = max(h_canopy, 0.0f);
    float f_xylo_w = 1.0f / (1.0f + exp(-(t0_c - 5.0f) * 0.5f));
    float f_wood_base = f_xylo_w * (0.08f + 0.30f * (hc_pos / (hc_pos + 3.5f)));
    float f_root_base = 0.45f * (1.0f - f_wood_base);
    float phi_prev = enable_n ? clamp(aux_io[i], 0.15f, 1.0f) : 1.0f;
    float d_mst_shift = 0.24f * (1.0f - f_mst_root);
    float f_root, f_wood, f_leaf;
    if (enable_n) {
        f_root = clamp(f_root_base + 0.35f * (1.0f - phi_prev) + d_mst_shift, 0.15f, 0.72f);
        float rem_abg = 1.0f - f_root;
        f_wood = rem_abg * (f_wood_base / max(1.0f - f_root_base, 0.10f));
        f_leaf = rem_abg - f_wood;
    } else {
        f_wood = f_wood_base;
        f_root = clamp(f_root_base + d_mst_shift, 0.15f, 0.72f);
        f_leaf = max(1.0f - f_wood - f_root, 0.05f);
    }
    aux_io[3u * M + i] = f_root;

    float d_npp = npp * dt;
    float live_tot = max(c_leaf + c_wood + c_root, 1.0e-8f);
    float neg_draw = max(-d_npp, 0.0f);
    float neg_cap = min(neg_draw, 0.5f * live_tot);
    float ra_eff = ra - (neg_draw - neg_cap) * inv_dt;
    float pos_in = max(d_npp, 0.0f);

    float tau_leaf_eff = tau_leaf_yr * (1.0f + 0.80f * (1.0f - phi_prev));
    float tau_wood_eff = tau_wood_yr * (0.55f + 0.45f * f_mst_root);
    float f_turn_l = _aoba_neg_expm1_neg(dt_yr / tau_leaf_eff);
    float f_turn_r = _aoba_neg_expm1_neg(dt_yr / tau_root_yr);
    float f_turn_w = _aoba_neg_expm1_neg(dt_yr_slow / tau_wood_eff);

    // Optional Stocker CN-Model Nitrogen Demand, Uptake & FUN BNF
    float nturn_l_tot = 0.0f, nturn_r_tot = 0.0f, nturn_w_tot = 0.0f;
    float nturn_l_lit = 0.0f, nturn_r_lit = 0.0f;
    float n_in_l = 0.0f, n_in_r = 0.0f, n_in_w = 0.0f;
    float n_minz_l = 0.0f, n_minz_r = 0.0f, n_minz_w = 0.0f, n_minz_tot = 0.0f;
    float u_soil = 0.0f, u_don = 0.0f, bnf_sym = 0.0f, bnf_asym = 0.0f;
    float in_l_pos = f_leaf * pos_in, in_r_pos = f_root * pos_in, in_w_pos = f_wood * pos_in;
    if (enable_n) {
        float nl_r = n_1d_io[i];
        float nr_r = n_1d_io[M + i];
        float nw_r = n_1d_io[2u * M + i];
        float nmin_r = n_1d_io[5u * M + i];
        float nl = (nl_r >= 0.0f && nl_r <= 50.0f) ? nl_r : ((nl_r == nl_r) ? clamp(nl_r, 0.0f, 50.0f) : 0.0f);
        float nr = (nr_r >= 0.0f && nr_r <= 50.0f) ? nr_r : ((nr_r == nr_r) ? clamp(nr_r, 0.0f, 50.0f) : 0.0f);
        float nw = (nw_r >= 0.0f && nw_r <= 50.0f) ? nw_r : ((nw_r == nw_r) ? clamp(nw_r, 0.0f, 50.0f) : 0.0f);
        float nmin = (nmin_r >= 0.0f && nmin_r <= 50.0f) ? nmin_r : ((nmin_r == nmin_r) ? clamp(nmin_r, 0.0f, 50.0f) : 0.0f);

        float f_cold_n = 1.0f / (1.0f + exp(t0_c * 0.2f));
        float lma_kgc = 0.045f + 0.055f * clamp(fevg_in, 0.0f, 1.0f) + 0.025f * f_cold_n + 0.035f * (1.0f - phi_prev) + 0.018f * fc4_in * (1.0f - f_mst_root);
        float vc25 = clamp(vc25_in / lai_in, 5.0f, 200.0f);
        float n_area_opt = 1.76e-5f * vc25 + 0.016f * lma_kgc;
        float cn_leaf_opt = clamp(lma_kgc / max(n_area_opt, 1.0e-4f), 15.0f, 65.0f);

        nturn_l_tot = f_turn_l * max(nl, 0.0f);
        nturn_r_tot = f_turn_r * max(nr, 0.0f);
        nturn_w_tot = f_turn_w * max(nw, 0.0f);
        float n_retrans = 0.50f * nturn_l_tot + 0.25f * nturn_r_tot;
        nturn_l_lit = 0.50f * nturn_l_tot;
        nturn_r_lit = 0.75f * nturn_r_tot;

        float f_upt = _aoba_neg_expm1_neg(dt / (60.0f * 86400.0f));
        float d_nl_def = max(max(c_leaf, 0.0f) / cn_leaf_opt - max(nl, 0.0f), 0.0f) * f_upt;
        float d_nr_def = max(max(c_root, 0.0f) / 45.0f - max(nr, 0.0f), 0.0f) * f_upt;
        float d_nw_def = max(max(c_wood, 0.0f) / 250.0f - max(nw, 0.0f), 0.0f) * f_upt;
        float w_nl = pos_in * (f_leaf / cn_leaf_opt) + d_nl_def;
        float w_nr = pos_in * (f_root / 45.0f) + d_nr_def;
        float w_nw = pos_in * (f_wood / 250.0f) + d_nw_def;
        float d_n_gross = w_nl + w_nr + w_nw;
        float d_n_new = pos_in * (f_leaf / cn_leaf_opt + f_root / 45.0f + f_wood / 250.0f);
        float d_n_net = max(d_n_gross - n_retrans, 0.0f);

        float nmin_av = max(nmin, 0.0f);
        float f_mass = _aoba_neg_expm1_neg(min((transp_s * dt) / w_root_col, 0.5f));
        float u_mass = f_mass * nmin_av;
        float cr_pos = max(c_root, 0.0f);
        float root_eff = cr_pos / (cr_pos + 0.25f);
        float k_diff = 180.0f * (0.5f * (f_mst[0] * f_frz[0] + f_mst[1] * f_frz[1])) * root_eff;
        float f_diff = _aoba_neg_expm1_neg(min(k_diff * dt_yr, 20.0f));
        float u_diff = f_diff * max(nmin_av - u_mass, 0.0f);
        u_soil = min(d_n_net, u_mass + u_diff);

        float d_n_rem = max(d_n_net - u_soil, 0.0f);
        float tc_bnf = clamp(t0_c, -20.0f, 50.0f);
        float ex_b = clamp(-3.62f + 0.27f * tc_bnf * (1.0f - 0.5f * tc_bnf / 25.15f), -10.0f, 2.0f);
        float cost_fix = clamp(10.0f / max(exp(ex_b), 1.0e-3f), 6.2f, 5000.0f);
        float f_nmin_inhib = 1.0f / (1.0f + nmin_av / 0.005f);
        float c_bnf_cap = (0.085f * pos_in) * f_nmin_inhib;
        float bnf_rate_cap = (0.0018f * dt_yr) * f_mst[0] * f_frz[0];
        bnf_sym = min(min(d_n_rem, c_bnf_cap / cost_fix), bnf_rate_cap);
        float c_bnf_spent = bnf_sym * cost_fix;
        float f_t_bnf = clamp(10.0f / cost_fix, 0.0f, 1.0f);
        float f_moss_t = 1.0f / (1.0f + exp(-(t0_c + 1.0f) * 0.4f));
        bnf_asym = ((4.5e-4f * f_t_bnf + 2.0e-4f * f_moss_t) * dt_yr) * f_mst[0] * f_frz[0];

        float nlf_avail_don = max(n_1d_io[3u * M + i] + nturn_l_lit + nturn_r_lit, 0.0f);
        float dec_nlf_avail = _aoba_neg_expm1_neg(min((dt_yr / 0.7f) * env_s[0], 20.0f)) * nlf_avail_don;
        u_don = min(max(d_n_rem - bnf_sym, 0.0f), 0.15f * dec_nlf_avail);

        float n_sup = n_retrans + u_soil + bnf_sym + u_don;
        float c_l_pos = max(c_leaf, 0.0f);
        float n_l_pos = max(nl, 0.0f);
        float cn_ratio_fac = (c_l_pos > 1.0e-3f)
            ? clamp(cn_leaf_opt / max(c_l_pos / max(n_l_pos, 1.0e-6f), 15.0f), 0.20f, 1.0f)
            : 1.0f;
        bool has_day_dem = (pos_in > 1.0e-8f && d_n_new > 1.0e-12f);
        if (has_day_dem) {
            float phi_sup = clamp(n_sup / max(d_n_new, 1.0e-12f), 0.0f, 1.0f);
            float phi_inst = clamp(0.70f * phi_sup + 0.30f * cn_ratio_fac, 0.15f, 1.0f);
            float a_phi = _aoba_neg_expm1_neg(dt / (15.0f * 86400.0f));
            aux_io[i] = clamp((1.0f - a_phi) * phi_prev + a_phi * phi_inst, 0.15f, 1.0f);
        } else {
            aux_io[i] = clamp(phi_prev, 0.15f, 1.0f);
        }

        float w_nsum = max(w_nl + w_nr + w_nw, 1.0e-16f);
        n_in_l = n_sup * (w_nl / w_nsum);
        n_in_r = n_sup * (w_nr / w_nsum);
        n_in_w = n_sup - n_in_l - n_in_r;

        pos_in = max(pos_in - c_bnf_spent, 0.0f);
        ra_eff += c_bnf_spent * inv_dt;

        // Enforce maximum physiological tissue C:N stoichiometry against per-organ post-uptake live N pools
        in_l_pos = f_leaf * pos_in;
        in_r_pos = f_root * pos_in;
        in_w_pos = f_wood * pos_in;
        float c_cap_l = max(max(nl + n_in_l, 0.0f) * 75.0f - c_leaf, 0.0f);
        float c_cap_r = max(max(nr + n_in_r, 0.0f) * 80.0f - c_root, 0.0f);
        float c_cap_w = max(max(nw + n_in_w, 0.0f) * 375.0f - c_wood, 0.0f);
        float ex_l = max(in_l_pos - c_cap_l, 0.0f);
        float ex_r = max(in_r_pos - c_cap_r, 0.0f);
        float ex_w = max(in_w_pos - c_cap_w, 0.0f);
        float r_excess = ex_l + ex_r + ex_w;
        in_l_pos -= ex_l;
        in_r_pos -= ex_r;
        in_w_pos -= ex_w;
        ra_eff += r_excess * inv_dt;

        if (neg_cap > 0.0f) {
            float draw_l = min(neg_cap * (c_leaf / live_tot) / max(c_leaf, 1.0e-8f), 1.0f);
            float draw_r = min(neg_cap * (c_root / live_tot) / max(c_root, 1.0e-8f), 1.0f);
            float draw_w = min(neg_cap * (c_wood / live_tot) / max(c_wood, 1.0e-8f), 1.0f);
            n_minz_l = max(nl, 0.0f) * draw_l;
            n_minz_r = max(nr, 0.0f) * draw_r;
            n_minz_w = max(nw, 0.0f) * draw_w;
            n_minz_tot = n_minz_l + n_minz_r + n_minz_w;
        }
    }

    // Carbon growth + turnover (Neumaier/Kahan)
    float in_l = in_l_pos - neg_cap * (c_leaf / live_tot);
    float in_w = in_w_pos * slow_acc - neg_cap * (c_wood / live_tot);
    float in_r = in_r_pos - neg_cap * (c_root / live_tot);
    { float d=in_l+cl_cmp; float t=c_leaf+d; cl_cmp=(fabs(c_leaf)>=fabs(d))?((c_leaf-t)+d):((d-t)+c_leaf); c_leaf=t; }
    { float d=in_r+cr_cmp; float t=c_root+d; cr_cmp=(fabs(c_root)>=fabs(d))?((c_root-t)+d):((d-t)+c_root); c_root=t; }
    { float d=in_w+cw_cmp; float t=c_wood+d; cw_cmp=(fabs(c_wood)>=fabs(d))?((c_wood-t)+d):((d-t)+c_wood); c_wood=t; }

    float turn_l = f_turn_l * max(c_leaf, 0.0f);
    float turn_r = f_turn_r * max(c_root, 0.0f);
    float turn_w = f_turn_w * max(c_wood, 0.0f);
    { float d=-turn_l+cl_cmp; float t=c_leaf+d; cl_cmp=(fabs(c_leaf)>=fabs(d))?((c_leaf-t)+d):((d-t)+c_leaf); c_leaf=t; }
    { float d=-turn_r+cr_cmp; float t=c_root+d; cr_cmp=(fabs(c_root)>=fabs(d))?((c_root-t)+d):((d-t)+c_root); c_root=t; }
    { float d=-turn_w+cw_cmp; float t=c_wood+d; cw_cmp=(fabs(c_wood)>=fabs(d))?((c_wood-t)+d):((d-t)+c_wood); c_wood=t; }
    { float d=(turn_l+turn_r)+clf_cmp; float t=c_lf+d; clf_cmp=(fabs(c_lf)>=fabs(d))?((c_lf-t)+d):((d-t)+c_lf); c_lf=t; }
    { float d=turn_w+cls_cmp; float t=c_ls+d; cls_cmp=(fabs(c_ls)>=fabs(d))?((c_ls-t)+d):((d-t)+c_ls); c_ls=t; }

    // Litter + 5-layer soil C decomposition & cryoturbation
    float k_lf = _aoba_neg_expm1_neg(min((dt_yr / 0.7f) * env_s[0], 20.0f));
    float k_ls = _aoba_neg_expm1_neg(min((dt_yr_slow / 4.0f) * env_s[0], 20.0f));
    float dec_lf = k_lf * max(c_lf, 0.0f);
    float dec_ls = k_ls * max(c_ls, 0.0f);
    float dec_ls_1x = dec_ls / slow_acc;
    { float d=-dec_lf+clf_cmp; float t=c_lf+d; clf_cmp=(fabs(c_lf)>=fabs(d))?((c_lf-t)+d):((d-t)+c_lf); c_lf=t; }
    { float d=-dec_ls+cls_cmp; float t=c_ls+d; cls_cmp=(fabs(c_ls)>=fabs(d))?((c_ls-t)+d):((d-t)+c_ls); c_ls=t; }

    float rh_lit_kg = 0.86f * dec_lf + 0.82f * dec_ls_1x;
    float humif_in = 0.14f * dec_lf + 0.18f * dec_ls_1x;
    float humif_soil = humif_in * slow_acc;

    float cs[5], csc[5], ks_arr[5];
    float rh_soil_kg = 0.0f;
    for (uint k = 0u; k < 5u; ++k) {
        uint idx = k * M + i;
        float vr = c_soil_io[idx];
        float vcr = c_soil_comp_io[idx];
        float v = (vr >= 0.0f && vr <= 500.0f) ? vr : ((vr == vr) ? clamp(vr, 0.0f, 500.0f) : 0.0f);
        float vc = (vcr >= -1.0f && vcr <= 1.0f) ? vcr : 0.0f;
        float din = (k == 0u) ? (0.70f * humif_soil) : ((k == 1u) ? (0.30f * humif_soil) : 0.0f);
        if (din != 0.0f) { float d=din+vc; float t=v+d; vc=(fabs(v)>=fabs(d))?((v-t)+d):((d-t)+v); v=t; }
        float ks = _aoba_neg_expm1_neg(min((dt_yr_slow / tau_soil_base_yr) * exp(-z_mid[k] * 2.0f) * env_s[k], 20.0f));
        ks_arr[k] = ks;
        float dec = ks * max(v, 0.0f);
        rh_soil_kg += dec;
        { float d=-dec+vc; float t=v+d; vc=(fabs(v)>=fabs(d))?((v-t)+d):((d-t)+v); v=t; }
        cs[k] = v;
        csc[k] = vc;
    }
    float rh_soil_1x = rh_soil_kg / slow_acc;
    float f_cmix[4];
    for (uint k = 0u; k < 4u; ++k) {
        float c0 = max(cs[k], 0.0f) / dz[k];
        float c1 = max(cs[k + 1u], 0.0f) / dz[k + 1u];
        float dz_i = 0.5f * (dz[k] + dz[k + 1u]);
        float fm = -(5.0e-4f * dt_yr_slow) * (c1 - c0) / dz_i;
        float fc = 0.25f * min(max(cs[k], 0.0f), max(cs[k + 1u], 0.0f));
        f_cmix[k] = clamp(fm, -fc, fc);
    }
    for (uint k = 0u; k < 5u; ++k) {
        float dm = ((k > 0u) ? f_cmix[k - 1u] : 0.0f) - ((k < 4u) ? f_cmix[k] : 0.0f);
        float d = dm + csc[k];
        float tw = cs[k] + d;
        float cw_new = (fabs(cs[k]) >= fabs(d)) ? ((cs[k] - tw) + d) : ((d - tw) + cs[k]);
        c_soil_io[k * M + i] = (tw >= 0.0f && tw <= 500.0f) ? tw : ((tw == tw) ? clamp(tw, 0.0f, 500.0f) : 0.0f);
        c_soil_comp_io[k * M + i] = (cw_new >= -1.0f && cw_new <= 1.0f) ? cw_new : 0.0f;
    }

    // Store pre-fire 1D carbon pools
    c_1d_io[i] = (c_leaf >= 0.0f && c_leaf <= 150.0f) ? c_leaf : ((c_leaf == c_leaf) ? clamp(c_leaf, 0.0f, 150.0f) : 0.0f);
    c_1d_io[M + i] = (c_root >= 0.0f && c_root <= 150.0f) ? c_root : ((c_root == c_root) ? clamp(c_root, 0.0f, 150.0f) : 0.0f);
    c_1d_io[2u * M + i] = (c_wood >= 0.0f && c_wood <= 250.0f) ? c_wood : ((c_wood == c_wood) ? clamp(c_wood, 0.0f, 250.0f) : 0.0f);
    c_1d_io[3u * M + i] = (c_lf >= 0.0f && c_lf <= 150.0f) ? c_lf : ((c_lf == c_lf) ? clamp(c_lf, 0.0f, 150.0f) : 0.0f);
    c_1d_io[4u * M + i] = (c_ls >= 0.0f && c_ls <= 150.0f) ? c_ls : ((c_ls == c_ls) ? clamp(c_ls, 0.0f, 150.0f) : 0.0f);
    c_1d_io[5u * M + i] = (cl_cmp >= -1.0f && cl_cmp <= 1.0f) ? cl_cmp : 0.0f;
    c_1d_io[6u * M + i] = (cr_cmp >= -1.0f && cr_cmp <= 1.0f) ? cr_cmp : 0.0f;
    c_1d_io[7u * M + i] = (cw_cmp >= -1.0f && cw_cmp <= 1.0f) ? cw_cmp : 0.0f;
    c_1d_io[8u * M + i] = (clf_cmp >= -1.0f && clf_cmp <= 1.0f) ? clf_cmp : 0.0f;
    c_1d_io[9u * M + i] = (cls_cmp >= -1.0f && cls_cmp <= 1.0f) ? cls_cmp : 0.0f;

    // Nitrogen 1D + 5-layer soil pools + leaching/denitrification
    if (enable_n) {
        float nl_r2 = n_1d_io[i], nr_r2 = n_1d_io[M + i], nw_r2 = n_1d_io[2u * M + i];
        float nlf_r2 = n_1d_io[3u * M + i], nls_r2 = n_1d_io[4u * M + i], nmin_r2 = n_1d_io[5u * M + i];
        float nl = (nl_r2 >= 0.0f && nl_r2 <= 50.0f) ? nl_r2 : ((nl_r2 == nl_r2) ? clamp(nl_r2, 0.0f, 50.0f) : 0.0f);
        float nr = (nr_r2 >= 0.0f && nr_r2 <= 50.0f) ? nr_r2 : ((nr_r2 == nr_r2) ? clamp(nr_r2, 0.0f, 50.0f) : 0.0f);
        float nw = (nw_r2 >= 0.0f && nw_r2 <= 50.0f) ? nw_r2 : ((nw_r2 == nw_r2) ? clamp(nw_r2, 0.0f, 50.0f) : 0.0f);
        float nlf = (nlf_r2 >= 0.0f && nlf_r2 <= 50.0f) ? nlf_r2 : ((nlf_r2 == nlf_r2) ? clamp(nlf_r2, 0.0f, 50.0f) : 0.0f);
        float nls = (nls_r2 >= 0.0f && nls_r2 <= 50.0f) ? nls_r2 : ((nls_r2 == nls_r2) ? clamp(nls_r2, 0.0f, 50.0f) : 0.0f);
        float nmin = (nmin_r2 >= 0.0f && nmin_r2 <= 50.0f) ? nmin_r2 : ((nmin_r2 == nmin_r2) ? clamp(nmin_r2, 0.0f, 50.0f) : 0.0f);
        float nlc_r = n_1d_io[6u * M + i], nrc_r = n_1d_io[7u * M + i], nwc_r = n_1d_io[8u * M + i];
        float nlfc_r = n_1d_io[9u * M + i], nlsc_r = n_1d_io[10u * M + i], nminc_r = n_1d_io[11u * M + i];
        float nlc = (nlc_r >= -1.0f && nlc_r <= 1.0f) ? nlc_r : 0.0f;
        float nrc = (nrc_r >= -1.0f && nrc_r <= 1.0f) ? nrc_r : 0.0f;
        float nwc = (nwc_r >= -1.0f && nwc_r <= 1.0f) ? nwc_r : 0.0f;
        float nlfc = (nlfc_r >= -1.0f && nlfc_r <= 1.0f) ? nlfc_r : 0.0f;
        float nlsc = (nlsc_r >= -1.0f && nlsc_r <= 1.0f) ? nlsc_r : 0.0f;
        float nminc = (nminc_r >= -1.0f && nminc_r <= 1.0f) ? nminc_r : 0.0f;

        { float d=(n_in_l-nturn_l_tot-n_minz_l)+nlc; float t=nl+d; nlc=(fabs(nl)>=fabs(d))?((nl-t)+d):((d-t)+nl); nl=t; }
        { float d=(n_in_r-nturn_r_tot-n_minz_r)+nrc; float t=nr+d; nrc=(fabs(nr)>=fabs(d))?((nr-t)+d):((d-t)+nr); nr=t; }
        { float d=((n_in_w-n_minz_w)*slow_acc-nturn_w_tot)+nwc; float t=nw+d; nwc=(fabs(nw)>=fabs(d))?((nw-t)+d):((d-t)+nw); nw=t; }
        { float d=(nturn_l_lit+nturn_r_lit)+nlfc; float t=nlf+d; nlfc=(fabs(nlf)>=fabs(d))?((nlf-t)+d):((d-t)+nlf); nlf=t; }
        { float d=nturn_w_tot+nlsc; float t=nls+d; nlsc=(fabs(nls)>=fabs(d))?((nls-t)+d):((d-t)+nls); nls=t; }

        float dec_nlf = k_lf * max(nlf, 0.0f);
        float dec_nls = k_ls * max(nls, 0.0f);
        float dec_nls_1x = dec_nls / slow_acc;
        { float d=-dec_nlf+nlfc; float t=nlf+d; nlfc=(fabs(nlf)>=fabs(d))?((nlf-t)+d):((d-t)+nlf); nlf=t; }
        { float d=-dec_nls+nlsc; float t=nls+d; nlsc=(fabs(nls)>=fabs(d))?((nls-t)+d):((d-t)+nls); nls=t; }

        float n_lit_rel = max(dec_nlf - u_don, 0.0f) + dec_nls_1x;
        float n_hum_tgt = humif_in / 15.0f;
        float n_immob = min(max(n_hum_tgt - n_lit_rel, 0.0f), 0.5f * max(nmin - u_soil, 0.0f));
        float n_hum_act = (n_lit_rel >= n_hum_tgt) ? n_hum_tgt : (n_lit_rel + n_immob);
        float n_min_lit = n_lit_rel - n_hum_act;
        float n_hum_soil = n_hum_act * slow_acc;

        float ns[5], nsc[5];
        float n_min_soil = 0.0f;
        for (uint k = 0u; k < 5u; ++k) {
            uint idx = k * M + i;
            float vr = n_soil_io[idx];
            float vcr = n_soil_comp_io[idx];
            float v = (vr >= 0.0f && vr <= 50.0f) ? vr : ((vr == vr) ? clamp(vr, 0.0f, 50.0f) : 0.0f);
            float vc = (vcr >= -1.0f && vcr <= 1.0f) ? vcr : 0.0f;
            float din = (k == 0u) ? (0.70f * n_hum_soil) : ((k == 1u) ? (0.30f * n_hum_soil) : 0.0f);
            if (din != 0.0f) { float d=din+vc; float t=v+d; vc=(fabs(v)>=fabs(d))?((v-t)+d):((d-t)+v); v=t; }
            float dec = ks_arr[k] * max(v, 0.0f);
            n_min_soil += dec;
            { float d=-dec+vc; float t=v+d; vc=(fabs(v)>=fabs(d))?((v-t)+d):((d-t)+v); v=t; }
            ns[k] = v; nsc[k] = vc;
        }
        float n_min_soil_1x = n_min_soil / slow_acc;
        float f_nmix[4];
        for (uint k = 0u; k < 4u; ++k) {
            float c0 = max(ns[k], 0.0f) / dz[k];
            float c1 = max(ns[k + 1u], 0.0f) / dz[k + 1u];
            float dz_i = 0.5f * (dz[k] + dz[k + 1u]);
            float fm = -(5.0e-4f * dt_yr_slow) * (c1 - c0) / dz_i;
            float fc = 0.25f * min(max(ns[k], 0.0f), max(ns[k + 1u], 0.0f));
            f_nmix[k] = clamp(fm, -fc, fc);
        }
        for (uint k = 0u; k < 5u; ++k) {
            float dm = ((k > 0u) ? f_nmix[k - 1u] : 0.0f) - ((k < 4u) ? f_nmix[k] : 0.0f);
            float d = dm + nsc[k];
            float tw_n = ns[k] + d;
            float nw_cmp = (fabs(ns[k]) >= fabs(d)) ? ((ns[k] - tw_n) + d) : ((d - tw_n) + ns[k]);
            n_soil_io[k * M + i] = (tw_n >= 0.0f && tw_n <= 50.0f) ? tw_n : ((tw_n == tw_n) ? clamp(tw_n, 0.0f, 50.0f) : 0.0f);
            n_soil_comp_io[k * M + i] = (nw_cmp >= -1.0f && nw_cmp <= 1.0f) ? nw_cmp : 0.0f;
        }

        float n_dep_in = n_dep_s * dt;
        float dn_bio = n_dep_in + bnf_asym + n_min_lit + n_min_soil_1x + n_minz_tot - u_soil;
        { float d=dn_bio+nminc; float t=nmin+d; nminc=(fabs(nmin)>=fabs(d))?((nmin-t)+d):((d-t)+nmin); nmin=t; }

        float nmin_pos = max(nmin, 0.0f);
        float k_leach = n_leach_rate * clamp((sat_0 - 0.35f) / 0.65f, 0.0f, 1.0f) * f_frz[0];
        float k_denit = n_denit_rate * clamp((sat_0 - 0.65f) / 0.35f, 0.0f, 1.0f) * f_t_s[0] * f_frz[0];
        float k_ltot = k_leach + k_denit;
        float n_loss = _aoba_neg_expm1_neg(min(k_ltot * dt_yr, 20.0f)) * nmin_pos;
        float n_leach = (k_ltot > 1.0e-12f) ? (n_loss * (k_leach / max(k_ltot, 1.0e-12f))) : 0.0f;
        float n_denit = n_loss - n_leach;
        { float d=-n_loss+nminc; float t=nmin+d; nminc=(fabs(nmin)>=fabs(d))?((nmin-t)+d):((d-t)+nmin); nmin=t; }

        n_1d_io[i] = nl; n_1d_io[M + i] = nr; n_1d_io[2u * M + i] = nw;
        n_1d_io[3u * M + i] = nlf; n_1d_io[4u * M + i] = nls; n_1d_io[5u * M + i] = nmin;
        n_1d_io[6u * M + i] = nlc; n_1d_io[7u * M + i] = nrc; n_1d_io[8u * M + i] = nwc;
        n_1d_io[9u * M + i] = nlfc; n_1d_io[10u * M + i] = nlsc; n_1d_io[11u * M + i] = nminc;

        n_diag_out[i] = (bnf_sym + bnf_asym) * inv_dt;
        n_diag_out[M + i] = (u_soil + u_don) * inv_dt;
        n_diag_out[2u * M + i] = n_dep_in * inv_dt;
        n_diag_out[3u * M + i] = n_leach * inv_dt;
        n_diag_out[4u * M + i] = n_denit * inv_dt;
    }

    // 5. SPITFIRE Fire Risk, Rothermel Spread, Byram Intensity, Scorch & Mortality
    float t_air_c = clamp(t_sfc_k - 273.15f, -40.0f, 55.0f);
    float dp_dep = clamp(vpd_pa / 160.0f, 0.0f, 35.0f);
    float di_inc = max(t_air_c, 0.0f) * dp_dep * (dt / 86400.0f);
    float p_step_mm = max(precip_s, 0.0f) * dt;
    float di_inc_eff = (precip_s * 86400.0f > 3.0f) ? 0.0f : di_inc;
    float di_damped = aux_io[M + i] * exp(-p_step_mm * (1.0f / 1.5f));
    float di_new = (f_snow > 0.20f) ? 0.0f : clamp(di_damped + di_inc_eff, 0.0f, 5000.0f);
    aux_io[M + i] = di_new;

    float fdi = _aoba_neg_expm1_neg(3.0e-4f * di_new);
    // Multi-class fuel bed (1h fine litter + cured C4 grass vs. 100h coarse woody litter; Thonicke et al., 2010)
    float f_cure = clamp(0.25f + 0.75f * fdi, 0.25f, 1.0f);
    float c_fuel_1h = max(c_lf, 0.0f) + f_cure * fc4_in * max(c_leaf, 0.0f);
    float c_fuel_100h = max(c_ls, 0.0f);
    float w_1h = c_fuel_1h / max(c_fuel_1h + c_fuel_100h, 1.0e-6f);
    float fuel_surf = c_fuel_1h + 0.65f * c_fuel_100h;
    float f_fuel = clamp((fuel_surf - 0.12f) / 0.38f, 0.0f, 1.0f);
    float f_can_hum = clamp(fevg_in, 0.0f, 1.0f) * clamp(1.0f - clamp(fc4_in, 0.0f, 1.0f), 0.0f, 1.0f) * clamp((h_canopy - 9.0f) * (1.0f / 9.0f), 0.0f, 1.0f);
    float sat_eff_1h = clamp(0.30f * sat_0 + 0.55f * sat_sub * f_can_hum, 0.0f, 0.95f);
    float sat_eff_100h = clamp(0.55f * sat_0 + 0.40f * sat_sub * f_can_hum, 0.0f, 0.95f);
    float r_m_1h = clamp(1.0f - fdi * (1.0f - sat_eff_1h), 0.04f, 1.0f);
    float r_m_100h = clamp(1.0f - 0.72f * fdi * (1.0f - sat_eff_100h), 0.08f, 1.0f);
    float r_m = w_1h * r_m_1h + (1.0f - w_1h) * r_m_100h;
    float eta_m = clamp(1.0f + r_m * (-2.59f + r_m * (5.11f - 3.52f * r_m)), 0.0f, 1.0f);
    float eta_m_100h = clamp(1.0f + r_m_100h * (-2.59f + r_m_100h * (5.11f - 3.52f * r_m_100h)), 0.0f, 1.0f);
    float grass_ros_w = clamp(0.65f * fc4_in + 0.35f * w_1h * (1.0f - tanh(h_canopy * 0.25f)), 0.0f, 1.0f);
    float ros_base = fire_ros_base + 5.0f * grass_ros_w;
    float u_fwd = max(u10_ms, 0.0f) * (1.0f - 0.45f * tanh(h_canopy * 0.125f));
    float u_fwd_mmin = u_fwd * 60.0f;
    float u_fwd_cap = min(u_fwd_mmin, 1200.0f);
    float phi_w = (u_fwd_cap > 0.0f) ? (0.05f * pow(u_fwd_cap, 0.85f)) : 0.0f;
    float phi_s = 3.5f * (slope_tan * slope_tan);
    float crop_fire_sup = 1.0f - 0.80f * f_crop_in;
    float ros_f = clamp(ros_base * eta_m * (1.0f + phi_w + phi_s) * f_fuel * crop_fire_sup, 0.0f, 60.0f);
    float ros_b = ros_f * exp(-0.012f * min(u_fwd_mmin, 500.0f));
    float e_u = 1.0f - exp(-0.03f * min(u_fwd, 30.0f));
    float l_b = (e_u > 0.0f) ? (1.0f + 8.729f * pow(e_u, 2.155f)) : 1.0f;
    float t_fire_min = fire_max_dur_min / (1.0f + 240.0f * exp(-11.06f * fdi));
    float d_major = (ros_f + ros_b) * t_fire_min;
    float a_fire = min((0.25f * 3.14159265359f / l_b) * (d_major * d_major), max(crm_dx * crm_dx, 5.0e7f));

    float fc_dm = 2.0f * (0.80f * c_fuel_1h + 0.35f * eta_m_100h * c_fuel_100h);
    float i_byram = 18000.0f * fc_dm * (ros_f / 60.0f);
    float can_s = (i_byram >= 50.0f) ? 1.0f : 0.0f;
    float sh_m = (can_s > 0.5f) ? (0.11f * pow(max(i_byram, 0.0f), 2.0f / 3.0f)) : 0.0f;
    float f_ck = clamp((sh_m - 0.35f * h_canopy) / max(0.65f * h_canopy, 0.5f), 0.0f, 1.0f);
    float p_crown = 0.85f * (f_ck * f_ck * f_ck);
    float d_bark = 0.8f + ((h_canopy > 0.0f) ? (1.8f * pow(h_canopy * 0.1f, 0.6f)) : 0.0f);
    float tau_l = 1.5f + 0.002f * min(i_byram, 5000.0f);
    float tau_c = max(2.9f * d_bark * d_bark, 0.5f);
    float p_camb = clamp((tau_l / tau_c - 0.22f) / 1.78f, 0.0f, 1.0f);
    float p_mort = clamp(1.0f - (1.0f - p_crown) * (1.0f - p_camb), 0.0f, 1.0f) * can_s;

    float n_ig = fire_ignit_eff * cg_rate * fdi * dt;
    float rate_s = min(n_ig * a_fire * inv_dt * crop_fire_sup, fire_max_rate_yr / sec_yr) * can_s;
    float p_burn_cont = _aoba_neg_expm1_neg(clamp(rate_s * dt, 0.0f, 0.25f));

    fire_out[i] = can_s;
    fire_out[M + i] = fdi;
    fire_out[2u * M + i] = d_major;
    fire_out[3u * M + i] = i_byram * can_s;
    fire_out[4u * M + i] = sh_m;
    fire_out[5u * M + i] = p_mort;
    fire_out[6u * M + i] = p_burn_cont;
    fire_out[7u * M + i] = gpp;
    fire_out[8u * M + i] = ra_eff;
    fire_out[9u * M + i] = (rh_lit_kg + rh_soil_1x) * inv_dt;
}

kernel void land_carbon_fire_commit_tile(
    device const int* surf_type     [[buffer(0)]],  // [M]
    device const float* f_burn_in   [[buffer(1)]],  // [M]
    device const float* p_mort_in   [[buffer(2)]],  // [M]
    device float* c_1d_io           [[buffer(3)]],  // [10, M]
    device float* n_1d_io           [[buffer(4)]],  // [12, M]
    device float* fire_c_n_out      [[buffer(5)]],  // [2, M]: fire_c_flux, fire_n_vol_flux
    constant ulong4& u_dim          [[buffer(6)]],  // [M, enable_n, 0, 0]
    constant float4& f_p0           [[buffer(7)]],  // [inv_dt, 0, 0, 0]
    constant float4& f_p1           [[buffer(8)]],  // [fire_combust_wood, fire_combust_leaf, fire_n_vol_frac, 0]
    uint i                          [[thread_position_in_grid]])
{
    uint M = uint(u_dim.x);
    bool enable_n = (uint(u_dim.y) != 0u);
    if (i >= M) return;
    if (surf_type[i] != 1) {
        fire_c_n_out[i] = 0.0f;
        fire_c_n_out[M + i] = 0.0f;
        return;
    }
    float fb = f_burn_in[i];
    if (fb <= 0.0f) {
        fire_c_n_out[i] = 0.0f;
        fire_c_n_out[M + i] = 0.0f;
        return;
    }
    float inv_dt = f_p0.x;
    float pm = p_mort_in[i];
    float w_eff = f_p1.x * (0.25f + 0.75f * pm);
    float l_eff = f_p1.y * (0.30f + 0.70f * pm);
    float f_n_vol = f_p1.z;

    float f_comb_lit = f_p1.w;
    float cl = c_1d_io[i], cw = c_1d_io[2u * M + i], clf = c_1d_io[3u * M + i], cls = c_1d_io[4u * M + i];
    float clc = c_1d_io[5u * M + i], cwc = c_1d_io[7u * M + i], clfc = c_1d_io[8u * M + i], clsc = c_1d_io[9u * M + i];
    float b_lf = (fb * f_comb_lit) * max(clf, 0.0f);
    float b_ls = (fb * 0.57f * f_comb_lit) * max(cls, 0.0f);
    float b_l  = (fb * l_eff) * max(cl, 0.0f);
    float b_w  = (fb * w_eff) * max(cw, 0.0f);
    { float d=-b_l+clc; float t=cl+d; clc=(fabs(cl)>=fabs(d))?((cl-t)+d):((d-t)+cl); cl=t; }
    { float d=-b_w+cwc; float t=cw+d; cwc=(fabs(cw)>=fabs(d))?((cw-t)+d):((d-t)+cw); cw=t; }
    { float d=-b_lf+clfc; float t=clf+d; clfc=(fabs(clf)>=fabs(d))?((clf-t)+d):((d-t)+clf); clf=t; }
    { float d=-b_ls+clsc; float t=cls+d; clsc=(fabs(cls)>=fabs(d))?((cls-t)+d):((d-t)+cls); cls=t; }
    c_1d_io[i] = cl; c_1d_io[2u * M + i] = cw; c_1d_io[3u * M + i] = clf; c_1d_io[4u * M + i] = cls;
    c_1d_io[5u * M + i] = clc; c_1d_io[7u * M + i] = cwc; c_1d_io[8u * M + i] = clfc; c_1d_io[9u * M + i] = clsc;
    fire_c_n_out[i] = (b_lf + b_ls + b_l + b_w) * inv_dt;

    if (enable_n) {
        float nl = n_1d_io[i], nw = n_1d_io[2u * M + i], nlf = n_1d_io[3u * M + i], nls = n_1d_io[4u * M + i], nmin = n_1d_io[5u * M + i];
        float nlc = n_1d_io[6u * M + i], nwc = n_1d_io[8u * M + i], nlfc = n_1d_io[9u * M + i], nlsc = n_1d_io[10u * M + i], nminc = n_1d_io[11u * M + i];
        float bn_lf = (fb * f_comb_lit) * max(nlf, 0.0f);
        float bn_ls = (fb * 0.57f * f_comb_lit) * max(nls, 0.0f);
        float bn_l  = (fb * l_eff) * max(nl, 0.0f);
        float bn_w  = (fb * w_eff) * max(nw, 0.0f);
        { float d=-bn_l+nlc; float t=nl+d; nlc=(fabs(nl)>=fabs(d))?((nl-t)+d):((d-t)+nl); nl=t; }
        { float d=-bn_w+nwc; float t=nw+d; nwc=(fabs(nw)>=fabs(d))?((nw-t)+d):((d-t)+nw); nw=t; }
        { float d=-bn_lf+nlfc; float t=nlf+d; nlfc=(fabs(nlf)>=fabs(d))?((nlf-t)+d):((d-t)+nlf); nlf=t; }
        { float d=-bn_ls+nlsc; float t=nls+d; nlsc=(fabs(nls)>=fabs(d))?((nls-t)+d):((d-t)+nls); nls=t; }
        float bn_tot = bn_lf + bn_ls + bn_l + bn_w;
        float n_vol = f_n_vol * bn_tot;
        float n_ash = bn_tot - n_vol;
        { float d=n_ash+nminc; float t=nmin+d; nminc=(fabs(nmin)>=fabs(d))?((nmin-t)+d):((d-t)+nmin); nmin=t; }
        n_1d_io[i] = nl; n_1d_io[2u * M + i] = nw; n_1d_io[3u * M + i] = nlf; n_1d_io[4u * M + i] = nls; n_1d_io[5u * M + i] = nmin;
        n_1d_io[6u * M + i] = nlc; n_1d_io[8u * M + i] = nwc; n_1d_io[9u * M + i] = nlfc; n_1d_io[10u * M + i] = nlsc; n_1d_io[11u * M + i] = nminc;
        fire_c_n_out[M + i] = n_vol * inv_dt;
    } else {
        fire_c_n_out[M + i] = 0.0f;
    }
}

// =========================================================================
// 29. Fused Column Kernels: Ozone Perturbations, Mesosphere NOx+NLC,
//     Mesospheric Molecular Diffusion (Cell/Edge), and Water Isotopes
// =========================================================================

kernel void ozone_pert_col(
    device float* o3_io            [[buffer(0)]],   // [nz, nc] in/out
    device const float* pres_c     [[buffer(1)]],   // [nz, nc]
    device const float* temp_c     [[buffer(2)]],   // [nz, nc]
    device const float* rho_d      [[buffer(3)]],   // [nz, nc]
    device const float* dz_c       [[buffer(4)]],   // [nz, nc]
    device const float* mu0        [[buffer(5)]],   // [nc]
    device const float* volc_sad   [[buffer(6)]],   // [nz, nc] (or dummy)
    device const float* nox_3d     [[buffer(7)]],   // [nz, nc] (or dummy)
    device const float* z_c        [[buffer(8)]],   // [nz, nc] (or dummy)
    device float* tco_du_out       [[buffer(9)]],   // [nc]
    device float* o3_sfc_out       [[buffer(10)]],  // [nc]
    constant ulong4& u_dim         [[buffer(11)]],  // [nz, nc, flags (bit0=volc, bit1=uv, bit2=nox, bit3=zc, bit4=f4), 0]
    constant float4& f_p0          [[buffer(12)]],  // [dt, ecl_fac, uv_scale_m1, n2o_fac]
    constant float4& f_p1          [[buffer(13)]],  // [o2_vmr, k_boltz, m_air_molec, du_conv]
    device const float* forcing_4  [[buffer(14)]],  // optional [4]: [n2o_ppmv, ch4_ppmv, ecl_ppbv, uv_j_o2_scale]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint flags = uint(u_dim.z);
    if (c >= nc) return;

    bool has_volc = (flags & 1u) != 0u;
    bool has_nox  = (flags & 4u) != 0u;
    bool has_zc   = (flags & 8u) != 0u;
    bool has_f4   = (flags & 16u) != 0u;

    float dt = f_p0.x;
    float ecl_fac_v = has_f4 ? (max(forcing_4[2], 0.1f) / 3.5f) : f_p0.y;
    float ecl_fac2 = ecl_fac_v * ecl_fac_v;
    float n2o_fac = has_f4 ? (max(forcing_4[0], 0.01f) / 0.273f) : f_p0.w;
    float o2_vmr = f_p1.x;
    float k_boltz = f_p1.y;
    float m_air_molec = f_p1.z;
    float du_conv = f_p1.w;
    float is_day = (mu0[c] > 1.0e-4f) ? 1.0f : 0.0f;

    float inv_60d = 1.0f / (60.0f * 86400.0f);
    float inv_m_air_e4 = 1.0e-4f / m_air_molec;
    float inv_du = 1.0f / du_conv;
    float tco_acc = 0.0f;
    float chi_sfc = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float chi = o3_io[idx];
        float p_pa = max(pres_c[idx], 0.05f);
        float p_hpa = p_pa * 0.01f;
        float t_k = clamp(temp_c[idx], 115.0f, 350.0f);

        if (has_volc) {
            float p_win = aoba_sigmoid((180.0f - p_hpa) * 0.05f) * aoba_sigmoid((p_hpa - 8.0f) * (1.0f / 3.0f));
            float t_cold = aoba_sigmoid((215.0f - t_k) * (1.0f / 6.0f));
            float sad_sc = clamp(volc_sad[idx] * 0.05f, 0.0f, 6.0f);
            float k_volc = inv_60d * ecl_fac2 * sad_sc * is_day * p_win * t_cold;
            chi *= exp(-clamp(k_volc * dt, 0.0f, 5.0f));
        }
        float nox_k = has_nox ? nox_3d[idx] : 0.0f;
        if (has_nox) {
            float f_strat_n = aoba_sigmoid((130.0f - p_hpa) * 0.04f);
            float lp = log(max(p_hpa, 0.05f) * (1.0f / 6.0f)) * (1.0f / 1.65f);
            float nox_bg = 5.4e-9f * n2o_fac * exp(-(lp * lp)) * f_strat_n
                         + 6.0e-10f * aoba_sigmoid((0.5f - p_hpa) * 4.0f);
            float nox_ex = clamp(nox_k - nox_bg, 0.0f, 5.0e-7f);
            if (nox_ex > 0.0f && f_strat_n > 1.0e-6f) {
                float m_cm3 = (p_pa / (k_boltz * t_k)) * 1.0e-6f;
                float k2 = 6.0e-34f * pow(300.0f / t_k, 2.4f);
                float k_no2_o = 5.1e-12f * exp(210.0f / t_k);
                float j_o3_eff = is_day * (8.5e-3f * exp(-min(p_hpa * 0.4f, 20.0f)) + 4.5e-4f);
                // Grouped (k2*m_cm3)*(O2*m_cm3) avoids float32 overflow at surface m_cm3^2 ~ 6e38
                float denom_o = max((k2 * m_cm3) * (o2_vmr * m_cm3), 1.0e-30f);
                float o_over_o3_n = min(j_o3_eff / denom_o, 50.0f);
                float k_no_o3_night = 3.0e-12f * exp(-1500.0f / t_k) * (1.0f - is_day) * aoba_sigmoid((0.6f - p_hpa) * 5.0f);
                float nm = nox_ex * m_cm3;
                float l_nox_cat = f_strat_n * (2.0f * k_no2_o * (0.45f * nm) * o_over_o3_n + k_no_o3_night * nm);
                chi *= exp(-clamp(l_nox_cat * dt, 0.0f, 3.0f));
            }
        }
        if (has_zc) {
            float z_km = z_c[idx] * 1.0e-3f;
            float w_sec = aoba_sigmoid((z_km - 72.0f) * (1.0f / 3.0f)) * aoba_sigmoid((90.0f - z_km) * (1.0f / 3.0f));
            if (w_sec > 1.0e-7f) {
                float nox_mod = has_nox ? (1.0f / (1.0f + clamp(nox_k * 1.0e9f * 0.04f, 0.0f, 4.0f))) : 1.0f;
                float o2_meso = max(o2_vmr / 0.20946f, 0.0f);
                float chi_tgt = (0.25e-6f * is_day + 3.5e-6f * (1.0f - is_day) * nox_mod) * o2_meso;
                float tau_s = 1200.0f * is_day + 2400.0f * (1.0f - is_day);
                float rel_m = _aoba_neg_expm1_neg(clamp(w_sec * dt / tau_s, 0.0f, 10.0f));
                chi = chi + (chi_tgt - chi) * rel_m;
            }
        }
        chi = clamp(chi, 1.0e-10f, 4.0e-5f);
        o3_io[idx] = chi;
        if (k == 0u) chi_sfc = chi * 1.0e9f;
        float dm = max(rho_d[idx] * dz_c[idx], 1.0e-5f);
        tco_acc += chi * (dm * inv_m_air_e4);
    }
    tco_du_out[c] = tco_acc * inv_du;
    o3_sfc_out[c] = chi_sfc;
}

kernel void meso_nox_nlc_col(
    device float* q_nox_io         [[buffer(0)]],   // [nz, nc] in/out
    device const float* pres_c     [[buffer(1)]],   // [nz, nc]
    device const float* temp_c     [[buffer(2)]],   // [nz, nc]
    device const float* rho_d      [[buffer(3)]],   // [nz, nc]
    device const float* z_c        [[buffer(4)]],   // [nz, nc]
    device const float* dz_c       [[buffer(5)]],   // [nz, nc]
    device const float* q_v        [[buffer(6)]],   // [nz, nc]
    device const float* mu0        [[buffer(7)]],   // [nc]
    device const float* lat_cell   [[buffer(8)]],   // [nc]
    device const float* precip     [[buffer(9)]],   // [nc]
    device const float* lnox_cell  [[buffer(10)]],  // [nc] (or dummy)
    device const float* sp_nox     [[buffer(11)]],  // [nc] (or dummy)
    device const float* sp_zhi     [[buffer(12)]],  // [nc] (or dummy)
    device const float* sp_zlo     [[buffer(13)]],  // [nc] (or dummy)
    device float* diag_out         [[buffer(14)]],  // [4, nc]: nox_meso_ppbv, nlc_frac, nlc_iwc, t_mesopause
    constant ulong4& u_dim         [[buffer(15)]],  // [nz, nc, k_meso_start, flags (bit0=lnox, bit1=sp, bit2=zhi, bit3=zlo, bit4=f4)]
    constant float4& f_p0          [[buffer(16)]],  // [dt, n2o_fac, solar_uv_scale, 0]
    device const float* forcing_4  [[buffer(17)]],  // optional [4]: [n2o_ppmv, ch4_ppmv, ecl_ppbv, uv_j_o2_scale]
    constant float4& f_p1          [[buffer(18)]],  // [j_no_phot_max_s, epp_nox_polar_mol_m2s, nlc_s_ice_crit, 0]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint k_ms = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    if (c >= nc) return;

    bool has_lnox = (flags & 1u) != 0u;
    bool has_sp   = (flags & 2u) != 0u;
    bool has_zhi  = (flags & 4u) != 0u;
    bool has_zlo  = (flags & 8u) != 0u;
    bool has_f4   = (flags & 16u) != 0u;

    float dt = f_p0.x;
    float n2o_fac = has_f4 ? (max(forcing_4[0], 0.01f) / 0.273f) : f_p0.y;
    float uv_scale = has_f4 ? forcing_4[3] : f_p0.z;
    float inv_m_air = 1.0f / 28.9647e-3f;
    float inv_avo = 1.0f / 6.02214076e23f;
    float inv_m_n = 1.0f / 14.007e-3f;
    float inv_20d = 1.0f / (20.0f * 86400.0f);
    float inv_2p5d = 1.0f / (2.5f * 86400.0f);

    float mu_c = mu0[c];
    float is_day = (mu_c > 1.0e-4f) ? 1.0f : 0.0f;
    float sqrt_mu = sqrt(clamp(mu_c, 0.0f, 1.0f) + 1.0e-6f);
    float p_sink_rate = inv_2p5d + 2.5e-4f * clamp(precip[c] * 1.0e3f, 0.0f, 5.0f);

    float z_top_km = z_c[(nz - 1u) * nc + c] * 1.0e-3f;
    float has_upper = (z_top_km > 70.0f) ? 1.0f : 0.0f;
    float s_lat = fabs(sin(lat_cell[c]));
    float polar_cap = (s_lat * s_lat) * (s_lat * s_lat);
    float j_no_phot_max = (f_p1.x > 0.0f) ? f_p1.x : 4.5e-6f;
    float epp_nox_polar = (f_p1.y >= 0.0f) ? f_p1.y : 1.2e12f;
    float nlc_s_crit = (f_p1.z > 0.0f) ? f_p1.z : 1.15f;
    float mol_epp = (epp_nox_polar * inv_avo) * uv_scale * (0.05f + 0.95f * polar_cap);

    float mol_ln = has_lnox ? (max(lnox_cell[c], 0.0f) * inv_m_n) : 0.0f;
    float mol_sp = has_sp ? (max(sp_nox[c], 0.0f) * inv_avo) : 0.0f;
    float z_hi_eff = 78.0f;
    float z_lo_eff = 48.0f;
    if (has_sp) {
        float zh = (has_zhi && sp_zhi[c] > 10.0f) ? sp_zhi[c] : 78.0f;
        float zl = (has_zlo && sp_zlo[c] > 10.0f) ? sp_zlo[c] : 48.0f;
        z_hi_eff = min(zh, z_top_km + 1.0f);
        z_lo_eff = min(zl, z_hi_eff - 6.0f);
    }

    // Pass 1: column normalization integrals for sprite, LNOx, and EPP weights
    float w_sp_sum = 0.0f;
    float w_ln_sum = 0.0f;
    float w_epp_sum = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float p_hpa = max(pres_c[idx], 0.05f) * 0.01f;
        float z_km = z_c[idx] * 1.0e-3f;
        float mol_air = max(rho_d[idx] * dz_c[idx], 1.0e-7f) * inv_m_air;
        float f_strat = aoba_sigmoid((130.0f - p_hpa) * 0.04f);
        float f_trop = 1.0f - f_strat;
        if (has_sp) {
            float w_sp = aoba_sigmoid((z_km - z_lo_eff) * 0.4f) * aoba_sigmoid((z_hi_eff - z_km) * 0.4f);
            w_sp_sum += w_sp * mol_air;
        }
        if (has_lnox) {
            float dp = (p_hpa - 350.0f) * (1.0f / 180.0f);
            w_ln_sum += exp(-(dp * dp)) * f_trop * mol_air;
        }
        if (has_upper > 0.5f) {
            w_epp_sum += aoba_sigmoid((z_km - 74.0f) * (1.0f / 3.0f)) * mol_air;
        }
    }
    float inv_wsp = 1.0f / max(w_sp_sum, 1.0e-6f);
    float inv_wln = 1.0f / max(w_ln_sum, 1.0e-6f);
    float inv_wepp = has_upper / max(w_epp_sum, 1.0e-6f);

    // Pass 2: exact exponential NOx update + mesospheric NOx & Murphy-Koop NLC diagnostics
    float meso_num = 0.0f;
    float meso_den = 0.0f;
    float q_last = 1.0e-12f;
    bool any_meso_t = false;
    float t_min_meso = 350.0f;
    bool any_nlc = false;
    float nlc_iwc_peak = 0.0f;
    float s_ice_peak = 0.0f;
    float t_top = temp_c[(nz - 1u) * nc + c];

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float p_pa = max(pres_c[idx], 0.05f);
        float p_hpa = p_pa * 0.01f;
        float z_km = z_c[idx] * 1.0e-3f;
        float rho_k = rho_d[idx];
        float mol_air = max(rho_k * dz_c[idx], 1.0e-7f) * inv_m_air;
        float inv_mol_safe = 1.0f / max(mol_air, 1.0e-6f);

        float q0 = clamp(q_nox_io[idx], 1.0e-12f, 2.0e-6f);
        float f_strat = aoba_sigmoid((130.0f - p_hpa) * 0.04f);
        float f_trop = 1.0f - f_strat;
        float f_meso = aoba_sigmoid((z_km - 52.0f) * 0.2f);

        float p_hpa_bg = max(pres_c[idx] * 0.01f, 1.0e-4f);
        float f_strat_bg = aoba_sigmoid((130.0f - p_hpa_bg) * 0.04f);
        float lp = log(max(p_hpa_bg, 0.05f) * (1.0f / 6.0f)) * (1.0f / 1.65f);
        float nox_bg = clamp(
            5.4e-9f * n2o_fac * exp(-(lp * lp)) * f_strat_bg
            + 5.0e-11f * (1.0f - f_strat_bg)
            + 6.0e-10f * aoba_sigmoid((0.5f - p_hpa_bg) * 4.0f),
            1.0e-12f, 2.0e-6f
        );
        float k_strat_relax = inv_20d * f_strat * (1.0f - f_meso);
        float p_nox = k_strat_relax * nox_bg;

        if (has_sp && mol_sp > 0.0f) {
            float w_sp = aoba_sigmoid((z_km - z_lo_eff) * 0.4f) * aoba_sigmoid((z_hi_eff - z_km) * 0.4f);
            p_nox += (mol_sp * (w_sp * mol_air * inv_wsp)) * inv_mol_safe;
        }
        if (has_lnox && mol_ln > 0.0f) {
            float dp = (p_hpa - 350.0f) * (1.0f / 180.0f);
            float w_ln = exp(-(dp * dp)) * f_trop;
            p_nox += (mol_ln * (w_ln * mol_air * inv_wln)) * inv_mol_safe;
        }
        if (has_upper > 0.5f) {
            float w_epp = aoba_sigmoid((z_km - 74.0f) * (1.0f / 3.0f));
            p_nox += (mol_epp * (w_epp * mol_air * inv_wepp)) * inv_mol_safe;
        }

        float k_phot = j_no_phot_max * is_day * sqrt_mu * aoba_sigmoid((z_km - 60.0f) * 0.2f);
        float k_trop = f_trop * p_sink_rate;
        float l_tot = k_strat_relax + k_phot + k_trop;
        float l_safe = max(l_tot, 1.0e-12f);
        float q_new;
        if (l_tot > 1.0e-11f) {
            float q_eq = p_nox / l_safe;
            float relax = _aoba_neg_expm1_neg(clamp(l_safe * dt, 0.0f, 40.0f));
            q_new = q0 + (q_eq - q0) * relax;
        } else {
            q_new = q0 + p_nox * dt;
        }
        q_new = clamp(q_new, 1.0e-12f, 2.0e-6f);
        q_nox_io[idx] = q_new;
        q_last = q_new;

        if (z_km >= 55.0f) {
            meso_num += q_new * mol_air;
            meso_den += mol_air;
        }
        if (k >= k_ms) {
            float t_s = temp_c[idx];
            if (z_km >= 62.0f) {
                any_meso_t = true;
                t_min_meso = min(t_min_meso, t_s);
            }
            if (z_km >= 72.0f && z_km <= 92.0f) {
                any_nlc = true;
                float t_k = clamp(t_s, 110.0f, 273.15f);
                float ln_es = 9.550426f - 5723.265f / t_k + 3.53068f * log(t_k) - 0.00728332f * t_k;
                float es_pa = exp(clamp(ln_es, -45.0f, 10.0f));
                float h2o_vmr = clamp(q_v[idx] * (28.9647f / 18.01528f), 0.0f, 1.0e-4f);
                float s_ice = (h2o_vmr * p_pa) / max(es_pa, 1.0e-20f);
                float q_ex = max(h2o_vmr * (1.0f - 1.0f / max(s_ice, 1.0f)), 0.0f) * (18.01528f / 28.9647f);
                nlc_iwc_peak = max(nlc_iwc_peak, q_ex * rho_k * 1.0e6f);
                s_ice_peak = max(s_ice_peak, s_ice);
            }
        }
    }

    diag_out[c]          = (meso_den > 1.0e-6f) ? ((meso_num / meso_den) * 1.0e9f) : (q_last * 1.0e9f);
    diag_out[nc + c]     = (any_nlc && s_ice_peak > 1.0f) ? aoba_sigmoid((s_ice_peak - nlc_s_crit) * 4.0f) : 0.0f;
    diag_out[2u * nc + c]= nlc_iwc_peak;
    diag_out[3u * nc + c]= any_meso_t ? t_min_meso : t_top;
}

kernel void meso_mol_diff_cell_col(
    device const float* rho_d      [[buffer(0)]],   // [nz, nc]
    device float* theta_m_io       [[buffer(1)]],   // [nz, nc] in/out
    device const float* z_c        [[buffer(2)]],   // [nz, nc]
    device const float* dz_c       [[buffer(3)]],   // [nz, nc]
    device const float* temp_c     [[buffer(4)]],   // [nz, nc] or [nz_s, nc]
    device float* nu_c_out         [[buffer(5)]],   // [nz_s, nc]
    constant ulong4& u_dim         [[buffer(6)]],   // [nz, nc, ks, nz_s | (t_is_slice<<16)]
    constant float4& f_p0          [[buffer(7)]],   // [dt, inv_pr, 0, 0]
    uint c [[thread_position_in_grid]])
{
    uint nc = uint(u_dim.y);
    uint ks = uint(u_dim.z);
    uint nz_s = uint(u_dim.w) & 0xffffu;
    uint t_ks = ((uint(u_dim.w) >> 16u) != 0u) ? 0u : ks;
    if (c >= nc || nz_s < 3u || nz_s > 64u) return;

    float dt = f_p0.x;
    float inv_pr = f_p0.y;
    float cp[64];
    float dp[64];

    float c_dn = 0.0f;
    float fl_dn = 0.0f;
    float c_prev = 0.0f;
    float d_prev = 0.0f;

    uint idx0 = ks * nc + c;
    float r_cur = rho_d[idx0];
    float dz_cur = dz_c[idx0];
    float t_cur = clamp(temp_c[t_ks * nc + c], 110.0f, 350.0f);
    float mu0 = 1.458e-6f * (t_cur * sqrt(t_cur)) / (t_cur + 110.4f);
    float w0 = aoba_sigmoid((z_c[idx0] * 1.0e-3f - 62.0f) * 0.25f);
    float nu_cur = min(mu0 / max(r_cur, 1.0e-7f), 40.0f) * w0;
    float kap_cur = nu_cur * inv_pr;
    nu_c_out[c] = nu_cur;

    for (uint j = 0u; j < nz_s; ++j) {
        float c_up = 0.0f;
        float fl_up = 0.0f;
        float r_nxt = 0.0f;
        float dz_nxt = 0.0f;
        float t_nxt = 0.0f;
        float kap_nxt = 0.0f;
        if (j + 1u < nz_s) {
            uint idx_n = (ks + j + 1u) * nc + c;
            r_nxt = rho_d[idx_n];
            dz_nxt = dz_c[idx_n];
            t_nxt = clamp(temp_c[(t_ks + j + 1u) * nc + c], 110.0f, 350.0f);
            float mun = 1.458e-6f * (t_nxt * sqrt(t_nxt)) / (t_nxt + 110.4f);
            float wn = aoba_sigmoid((z_c[idx_n] * 1.0e-3f - 62.0f) * 0.25f);
            float nun = min(mun / max(r_nxt, 1.0e-7f), 40.0f) * wn;
            nu_c_out[(j + 1u) * nc + c] = nun;
            kap_nxt = nun * inv_pr;
            float r_i = 0.5f * (r_cur + r_nxt);
            float k_i = 0.5f * (kap_cur + kap_nxt);
            float dz_i = max(0.5f * (dz_cur + dz_nxt), 10.0f);
            c_up = dt * (r_i * k_i / dz_i);
            fl_up = c_up * (t_nxt - t_cur);
        }
        float inv_dm = 1.0f / max(r_cur * dz_cur, 1.0e-7f);
        float dl = -c_dn * inv_dm;
        float du = -c_up * inv_dm;
        float dg = 1.0f + (c_dn + c_up) * inv_dm;
        float rhs = (fl_up - fl_dn) * inv_dm;
        float inv_den = 1.0f / max((j == 0u) ? dg : (dg - dl * c_prev), 1.0e-20f);
        c_prev = (j + 1u < nz_s) ? (du * inv_den) : 0.0f;
        d_prev = (j == 0u) ? (rhs * inv_den) : ((rhs - dl * d_prev) * inv_den);
        cp[j] = c_prev;
        dp[j] = d_prev;
        c_dn = c_up;
        fl_dn = fl_up;
        r_cur = r_nxt;
        dz_cur = dz_nxt;
        t_cur = t_nxt;
        kap_cur = kap_nxt;
    }

    float dq_next = 0.0f;
    for (int ji = int(nz_s) - 1; ji >= 0; --ji) {
        uint j = uint(ji);
        float dq = (ji == int(nz_s) - 1) ? dp[j] : (dp[j] - cp[j] * dq_next);
        dq_next = dq;
        uint idx = (ks + j) * nc + c;
        float thm_s = theta_m_io[idx];
        float t_j = clamp(temp_c[(t_ks + j) * nc + c], 110.0f, 350.0f);
        theta_m_io[idx] = clamp(thm_s + dq * (thm_s / t_j), 150.0f, 50000.0f);
    }
}

kernel void meso_mol_diff_edge_col(
    device const int* c0_arr       [[buffer(0)]],   // [ne]
    device const int* c1_arr       [[buffer(1)]],   // [ne]
    device const float* rho_d      [[buffer(2)]],   // [nz, nc]
    device const float* dz_c       [[buffer(3)]],   // [nz, nc]
    device const float* nu_c       [[buffer(4)]],   // [nz_s, nc]
    device float* u_edge_io        [[buffer(5)]],   // [nz, ne] in/out
    device float* du2_e_out        [[buffer(6)]],   // [nz_s, ne] dm*(u_old^2 - u_new^2)
    constant ulong4& u_dim         [[buffer(7)]],   // [nc, ne, ks, nz_s | (write_du2<<16)]
    constant float& dt             [[buffer(8)]],
    uint e [[thread_position_in_grid]])
{
    uint nc = uint(u_dim.x);
    uint ne = uint(u_dim.y);
    uint ks = uint(u_dim.z);
    uint nz_s = uint(u_dim.w) & 0xffffu;
    bool write_du2 = ((uint(u_dim.w) >> 16u) != 0u);
    if (e >= ne || nz_s < 3u || nz_s > 64u) return;

    uint c0 = uint(c0_arr[e]);
    uint c1 = uint(c1_arr[e]);
    float cp[64];
    float dp[64];

    float c_dn = 0.0f;
    float fl_dn = 0.0f;
    float c_prev = 0.0f;
    float d_prev = 0.0f;

    uint cbase0 = ks * nc;
    float u_cur = u_edge_io[ks * ne + e];
    float r_cur = 0.5f * (rho_d[cbase0 + c0] + rho_d[cbase0 + c1]);
    float dz_cur = 0.5f * (dz_c[cbase0 + c0] + dz_c[cbase0 + c1]);
    float nu_cur = 0.5f * (nu_c[c0] + nu_c[c1]);

    for (uint j = 0u; j < nz_s; ++j) {
        float c_up = 0.0f;
        float fl_up = 0.0f;
        float u_nxt = 0.0f;
        float r_nxt = 0.0f;
        float dz_nxt = 0.0f;
        float nu_nxt = 0.0f;
        if (j + 1u < nz_s) {
            uint jn = j + 1u;
            uint cbasen = (ks + jn) * nc;
            u_nxt = u_edge_io[(ks + jn) * ne + e];
            r_nxt = 0.5f * (rho_d[cbasen + c0] + rho_d[cbasen + c1]);
            dz_nxt = 0.5f * (dz_c[cbasen + c0] + dz_c[cbasen + c1]);
            nu_nxt = 0.5f * (nu_c[jn * nc + c0] + nu_c[jn * nc + c1]);
            float r_i = 0.5f * (r_cur + r_nxt);
            float k_i = 0.5f * (nu_cur + nu_nxt);
            float dz_i = max(0.5f * (dz_cur + dz_nxt), 10.0f);
            c_up = dt * (r_i * k_i / dz_i);
            fl_up = c_up * (u_nxt - u_cur);
        }
        float inv_dm = 1.0f / max(r_cur * dz_cur, 1.0e-7f);
        float dl = -c_dn * inv_dm;
        float du = -c_up * inv_dm;
        float dg = 1.0f + (c_dn + c_up) * inv_dm;
        float rhs = (fl_up - fl_dn) * inv_dm;
        float inv_den = 1.0f / max((j == 0u) ? dg : (dg - dl * c_prev), 1.0e-20f);
        c_prev = (j + 1u < nz_s) ? (du * inv_den) : 0.0f;
        d_prev = (j == 0u) ? (rhs * inv_den) : ((rhs - dl * d_prev) * inv_den);
        cp[j] = c_prev;
        dp[j] = d_prev;
        c_dn = c_up;
        fl_dn = fl_up;
        u_cur = u_nxt;
        r_cur = r_nxt;
        dz_cur = dz_nxt;
        nu_cur = nu_nxt;
    }

    float dq_next = 0.0f;
    for (int ji = int(nz_s) - 1; ji >= 0; --ji) {
        uint j = uint(ji);
        float dq = (ji == int(nz_s) - 1) ? dp[j] : (dp[j] - cp[j] * dq_next);
        dq_next = dq;
        uint eidx = (ks + j) * ne + e;
        float u_old = u_edge_io[eidx];
        float u_new = u_old + dq;
        u_edge_io[eidx] = u_new;
        if (write_du2) {
            uint cbase = (ks + j) * nc;
            float r_e = 0.5f * (rho_d[cbase + c0] + rho_d[cbase + c1]);
            float dz_e = 0.5f * (dz_c[cbase + c0] + dz_c[cbase + c1]);
            du2_e_out[j * ne + e] = (r_e * dz_e) * (dq * dq);
        }
    }
    if (write_du2) {
        uint cb0 = ks * nc;
        float r_c0 = 0.5f * (rho_d[cb0 + c0] + rho_d[cb0 + c1]);
        float dz_c0 = 0.5f * (dz_c[cb0 + c0] + dz_c[cb0 + c1]);
        float nu_c0 = 0.5f * (nu_c[c0] + nu_c[c1]);
        float u_c0 = u_edge_io[ks * ne + e];
        for (uint j = 0u; j + 1u < nz_s; ++j) {
            uint jn = j + 1u;
            uint cbn = (ks + jn) * nc;
            float r_c1 = 0.5f * (rho_d[cbn + c0] + rho_d[cbn + c1]);
            float dz_c1 = 0.5f * (dz_c[cbn + c0] + dz_c[cbn + c1]);
            float nu_c1 = 0.5f * (nu_c[jn * nc + c0] + nu_c[jn * nc + c1]);
            float u_c1 = u_edge_io[(ks + jn) * ne + e];
            float r_i = 0.5f * (r_c0 + r_c1);
            float k_i = 0.5f * (nu_c0 + nu_c1);
            float dz_i = max(0.5f * (dz_c0 + dz_c1), 10.0f);
            float c_i = dt * (r_i * k_i / dz_i);
            float du_new = u_c1 - u_c0;
            float eps_i = c_i * (du_new * du_new);
            du2_e_out[j * ne + e] += eps_i;
            du2_e_out[jn * ne + e] += eps_i;
            r_c0 = r_c1;
            dz_c0 = dz_c1;
            nu_c0 = nu_c1;
            u_c0 = u_c1;
        }
    }
}

kernel void meso_mol_ke_heat_cell(
    device const int* eoc          [[buffer(0)]],   // [nc, 6]
    device const float* esgn       [[buffer(1)]],   // [nc, 6] (ignored if !has_esgn)
    device const float* area_e     [[buffer(2)]],   // [ne]
    device const float* area_c     [[buffer(3)]],   // [nc]
    device const float* du2_e      [[buffer(4)]],   // [nz_s, ne]
    device const float* rho_d      [[buffer(5)]],   // [nz, nc]
    device const float* dz_c       [[buffer(6)]],   // [nz, nc]
    device const float* temp_c     [[buffer(7)]],   // [nz, nc] or [nz_s, nc]
    device const float* thm_orig   [[buffer(8)]],   // [nz, nc] or [nz_s, nc]
    device float* thm_io           [[buffer(9)]],   // [nz, nc] in/out
    constant ulong4& u_dim         [[buffer(10)]],  // [nc, ne, ks, nz_s | (has_esgn<<16) | (t_is_slice<<17)]
    constant float& inv_cp_d       [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint nc = uint(u_dim.x);
    uint ne = uint(u_dim.y);
    uint ks = uint(u_dim.z);
    uint flg = uint(u_dim.w);
    uint nz_s = flg & 0xffffu;
    bool has_esgn = (((flg >> 16u) & 1u) != 0u);
    uint t_ks = (((flg >> 17u) & 1u) != 0u) ? 0u : ks;
    if (gid >= nz_s * nc) return;

    uint j = gid / nc;
    uint c = gid - j * nc;
    uint c6 = c * 6u;
    float inv_ac = 1.0f / max(area_c[c], 1.0f);
    uint ebase = j * ne;

    float dke = 0.0f;
    AOBA_UNROLL
    for (uint d = 0u; d < 6u; ++d) {
        int ei = eoc[c6 + d];
        bool valid = has_esgn ? (esgn[c6 + d] != 0.0f) : (d < 5u || ei != 0);
        if (valid) {
            float w = 0.50f * (area_e[uint(ei)] * inv_ac);
            dke = fma(w, du2_e[ebase + uint(ei)], dke);
        }
    }
    if (dke <= 0.0f) return;

    uint idx = (ks + j) * nc + c;
    uint tidx = (t_ks + j) * nc + c;
    float dm_c = max(rho_d[idx] * dz_c[idx], 1.0e-7f);
    float dt_ke = (dke / dm_c) * inv_cp_d;
    float t_s = clamp(temp_c[tidx], 110.0f, 350.0f);
    thm_io[idx] = clamp(thm_io[idx] + dt_ke * (thm_orig[tidx] / t_s), 150.0f, 50000.0f);
}

inline void _iso_eq_factors(
    float temp_k, float t_ice_all,
    float diff_ratio_18, float diff_ratio_d, float s_ice_slope,
    thread float& a18_eff, thread float& ad_eff, thread float& a18_l, thread float& ad_l
) {
    float t = clamp(temp_k, 190.0f, 330.0f);
    float inv_t = 1.0f / t;
    float inv_t2 = inv_t * inv_t;
    a18_l = exp(1137.0f * inv_t2 - 0.4156f * inv_t - 0.0020667f);
    ad_l  = exp(24844.0f * inv_t2 - 76.248f * inv_t + 0.052612f);
    float a_i18_eq = exp(11.839f * inv_t - 0.028224f);
    float a_id_eq  = exp(16288.0f * inv_t2 - 0.0934f);
    float s_ice = 1.0f + s_ice_slope * clamp(273.15f - t, 0.0f, 60.0f);
    float a_i18 = a_i18_eq * (s_ice / (1.0f + a_i18_eq * (s_ice - 1.0f) * diff_ratio_18));
    float a_id  = a_id_eq  * (s_ice / (1.0f + a_id_eq  * (s_ice - 1.0f) * diff_ratio_d));
    float f_liq = clamp((t - t_ice_all) / max(273.15f - t_ice_all, 1.0f), 0.0f, 1.0f);
    a18_eff = f_liq * a18_l + (1.0f - f_liq) * a_i18;
    ad_eff  = f_liq * ad_l  + (1.0f - f_liq) * a_id;
}

// Twin of `evaporating_drop_surface` (aoba/water_isotopes.py): drop surface temperature and 1 - h at that temperature
inline void _iso_drop_surface(float temp_k, float rho_v, float rho_dry, thread float& t_s, thread float& one_m_h) {
    float t = max(temp_k, 160.0f);
    float rs = 611.2f * exp(17.67f * (t - 273.15f) / (t - 273.15f + 243.50f)) / (461.5f * t);
    float rv = min(max(rho_v, 0.0f), rs);
    float pres = (max(rho_dry, 1.0e-6f) * 287.04f + rv * 461.5f) * t;
    float diff_v = 2.11e-5f * pow(t / 273.15f, 1.94f) * (101325.0f / pres);
    float b = max(0.024f + 7.5e-5f * (t - 273.15f), 0.010f) / (2.501e6f * diff_v);
    float ts = t;
    for (uint it = 0u; it < 4u; ++it) {
        ts = ts - (rs - rv - b * (t - ts)) / (rs * (2.501e6f / (461.5f * ts * ts) - 1.0f / ts) + b);
        rs = 611.2f * exp(17.67f * (ts - 273.15f) / (ts - 273.15f + 243.50f)) / (461.5f * ts);
    }
    t_s = ts;
    one_m_h = clamp((rs - rv) / rs, 1.0e-3f, 0.75f);
}

kernel void water_isotopes_col(
    device float* q18_io           [[buffer(0)]],   // [nz, nc] in/out
    device float* qd_io            [[buffer(1)]],   // [nz, nc] in/out
    device float* sfc_io           [[buffer(2)]],   // [8, nc]: d18p, ddp, dex, d18s, dds, snow_w, out x0_18, x0_d
    device const float* q_v        [[buffer(3)]],   // [nz, nc]
    device const float* temp_c     [[buffer(4)]],   // [nz, nc]
    device const float* rho_d      [[buffer(5)]],   // [nz, nc]
    device const float* dz_c       [[buffer(6)]],   // [nz, nc]
    device const float* sfc_in     [[buffer(7)]],   // [13, nc]: is_ocn, t_sfc, evap, rain, snow, rh_sfc, u10, lai, h_ocn, land s18, b18, sd, bd
    device const float* qv_old_in  [[buffer(8)]],   // [nz, nc] or dummy
    constant ulong4& u_dim         [[buffer(9)]],   // [nz, nc, flags (bit0=rh, bit1=u10, bit2=lai, bit3=qv_old, bit4=h_ocn, bit5=mix, bit6=land), 0]
    constant float4& f_p0          [[buffer(10)]],  // [dt, kappa_drop_18, kappa_drop_d, t_ice_all]
    device const float* mix_in     [[buffer(11)]],  // [nz-1, nc] two-way turbulent exchange [kg m^-2] or dummy
    constant float4& f_p1          [[buffer(12)]],  // [k_kin_18o_smooth, k_kin_hdo, u10_rough_switch_ms, k_kin_18o_soil]
    constant float4& f_p2          [[buffer(13)]],  // [diff_ratio_18o, diff_ratio_hdo, iso_ice_supersat_slope, iso_rain_reevap_kgm2s]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint flags = uint(u_dim.z);
    if (c >= nc) return;

    bool has_rh     = (flags & 1u) != 0u;
    bool has_u10    = (flags & 2u) != 0u;
    bool has_lai    = (flags & 4u) != 0u;
    bool has_qv_old = (flags & 8u) != 0u;
    bool has_h_ocn  = (flags & 16u) != 0u;
    bool has_mix    = (flags & 32u) != 0u;
    bool has_land   = (flags & 64u) != 0u;
    float dt = f_p0.x;
    float k_drop18  = f_p0.y;
    float k_dropd   = f_p0.z;
    float t_ice_all = f_p0.w;
    float k_kin18_sm = (f_p1.x > 0.0f) ? f_p1.x : 0.0060f;
    float k_kind_sm  = (f_p1.y > 0.0f) ? f_p1.y : 0.00528f;
    float k_d_over_18 = k_kind_sm / max(k_kin18_sm, 1.0e-6f);
    float u10_rough  = (f_p1.z > 0.0f) ? f_p1.z : 7.0f;
    float k_kin18_sl = (f_p1.w > 0.0f) ? f_p1.w : 0.0120f;
    float dr_18      = (f_p2.x > 0.5f) ? f_p2.x : 1.0285f;
    float dr_d       = (f_p2.y > 0.5f) ? f_p2.y : 1.0251f;
    float s_ice_sl   = f_p2.z;
    float r_reevap_p = (f_p2.w > 0.0f) ? f_p2.w : 1.5e-4f;

    float is_ocn   = sfc_in[c];
    float t_sfc    = sfc_in[nc + c];
    float evap_c   = sfc_in[2u * nc + c];
    float rain_pos = max(sfc_in[3u * nc + c], 0.0f);
    float snow_pos = max(sfc_in[4u * nc + c], 0.0f);
    float rh_raw   = has_rh ? sfc_in[5u * nc + c] : 0.78f;
    float u10_raw  = has_u10 ? sfc_in[6u * nc + c] : 0.0f;
    float lai_raw  = has_lai ? sfc_in[7u * nc + c] : 0.0f;

    float d18_p_old = sfc_io[c];
    float dd_p_old  = sfc_io[nc + c];
    float d18_s_old = sfc_io[3u * nc + c];
    float dd_s_old  = sfc_io[4u * nc + c];
    float sw_old    = sfc_io[5u * nc + c];

    // Twin of `_step_water_isotopes_core` (aoba/water_isotopes.py): conservative flux-form column update.
    // 1. Column water budget [kg m^-2 per step] and net-condensation weights
    float a18_e_s, ad_e_s, a18_sfc, ad_sfc;
    _iso_eq_factors(t_sfc, t_ice_all, dr_18, dr_d, s_ice_sl, a18_e_s, ad_e_s, a18_sfc, ad_sfc);
    float evap_m = evap_c * dt;
    float e_pos = max(evap_m, 0.0f);
    float dew = max(-evap_m, 0.0f);
    float rain_m = rain_pos * dt;
    float precip_m = rain_m + snow_pos * dt;

    float m0[64];
    float m1[64];
    float dmk[64];
    float wk[64];
    float a18k[64];
    float adk[64];
    float w_sum = 0.0f;
    float dv_sum = 0.0f;
    float m_sub = 0.0f;
    uint n_sub = 1u;
    float z_acc = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        float dzk = dz_c[idx];
        float z_mid = z_acc + 0.5f * dzk;
        z_acc += dzk;
        dmk[k] = max(rho_d[idx] * dzk, 1.0e-12f);
        m1[k] = max(q_v[idx], 0.0f) * dmk[k];
        m0[k] = has_qv_old ? (max(qv_old_in[idx], 0.0f) * dmk[k]) : m1[k];
        dv_sum += m1[k] - m0[k];
        float a18_l, ad_l;
        _iso_eq_factors(temp_c[idx], t_ice_all, dr_18, dr_d, s_ice_sl, a18k[k], adk[k], a18_l, ad_l);
        wk[k] = (z_mid < 14000.0f) ? (m1[k] * clamp(z_mid / 1500.0f, 0.2f, 1.0f) * exp(-z_mid / 6000.0f)) : 0.0f;
        if (k == 0u) wk[k] += 1.0e-12f;
        w_sum += wk[k];
        if (k == 0u || z_mid < 1500.0f) { m_sub += m1[k]; n_sub = k + 1u; }
    }
    m_sub = max(m_sub, 1.0e-9f);
    float c_tot = has_qv_old ? (evap_m - dv_sum) : precip_m;

    // Net upward vapor mass through the lower face of each layer (accumulated downward from F_top = 0)
    float f_lo[65];
    f_lo[nz] = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        wk[k] = wk[k] / w_sum;
        if (has_qv_old) {
            f_lo[k] = f_lo[k + 1u] + ((m1[k] - m0[k]) + c_tot * wk[k]);
        } else {
            f_lo[k] = 0.0f;
            m0[k] = m1[k] + c_tot * wk[k];
            if (k == 0u) m0[k] = max(m0[k] - evap_m, 0.0f);
        }
    }
    f_lo[0] = 0.0f;

    // 2. Craig-Gordon surface evaporation factors: R_evap = A - B * R_0
    float h_rel = clamp(rh_raw, 0.25f, 0.94f);
    float k18_ocn = k_kin18_sm;
    if (has_u10) {
        float u10_p = clamp(u10_raw, 0.0f, 50.0f);
        k18_ocn = (u10_p < u10_rough) ? k_kin18_sm : clamp(0.000285f * u10_p + 0.00082f, 0.0028f, 0.012f);
    }
    float one_m_h = max(1.0f - h_rel, 0.06f);
    // Ocean: humidity relative to saturation at the SST (the ratio that drives the bulk evaporation)
    float h_o = has_h_ocn ? clamp(sfc_in[8u * nc + c], 0.05f, 0.94f) : h_rel;
    float f_bare = has_lai ? exp(-0.5f * max(lai_raw, 0.0f)) : 0.0f;

    // 3. Below-cloud raindrop factors (Stewart, 1975; Risi et al., 2008)
    float h_sub = clamp(rh_raw, 0.25f, 0.98f);
    float one_m_hs = max(1.0f - h_sub, 0.02f);
    // Fractionation sees the humidity and temperature at the drop surface; f_reevap and f_eq keep h_sub
    float t_0 = max(temp_c[c], 160.0f);
    float rv_0 = (has_rh ? rh_raw : h_sub) * 611.2f * exp(17.67f * (t_0 - 273.15f) / (t_0 - 273.15f + 243.50f)) / (461.5f * t_0);
    float t_drop, one_m_hd, a18_e_d, ad_e_d, a18_l0, ad_l0;
    _iso_drop_surface(t_0, rv_0, rho_d[c], t_drop, one_m_hd);
    _iso_eq_factors(t_drop, t_ice_all, dr_18, dr_d, s_ice_sl, a18_e_d, ad_e_d, a18_l0, ad_l0);
    float f_rain_share = (precip_m > 1.0e-12f) ? (rain_m / precip_m) : 0.0f;
    float f_reevap = f_rain_share * clamp(0.35f * one_m_hs / (1.0f + rain_pos / r_reevap_p), 0.0f, 0.45f);
    float ln_fdrop = log(1.0f - f_reevap);
    float f_eq = f_rain_share * clamp(rain_pos / (rain_pos + r_reevap_p), 0.0f, 0.85f) * h_sub;

    float r_cond_x[2];
    float r_prec_x[2];
    float cp[64];
    float xr[64];
    for (uint s = 0u; s < 2u; ++s) {
        bool is_d = (s == 1u);
        device float* q_io = is_d ? qd_io : q18_io;
        float a_sfc = is_d ? ad_sfc : a18_sfc;
        float a_l0  = is_d ? ad_l0 : a18_l0;
        float k_ocn = is_d ? (k_d_over_18 * k18_ocn) : k18_ocn;
        float k_soil = is_d ? (k_d_over_18 * k_kin18_sl) : k_kin18_sl;
        float kappa = is_d ? k_dropd : k_drop18;
        float r_soil = is_d ? clamp(1.0f + 0.85f * dd_p_old * 1.0e-3f, 0.72f, 1.05f)
                            : clamp(1.0f + 0.85f * d18_p_old * 1.0e-3f, 0.965f, 1.01f);
        float cg_ocn = (1.0f - k_ocn) / max(1.0f - h_o, 0.06f);
        float cg_soil = f_bare * (1.0f - k_soil) / one_m_h;
        float ev_a = is_ocn * cg_ocn / a_sfc + (1.0f - is_ocn) * ((1.0f - f_bare) * r_soil + cg_soil * r_soil / a_sfc);
        float ev_b = is_ocn * cg_ocn * h_o + (1.0f - is_ocn) * cg_soil * h_rel;

        float r_src = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + c;
            float i0 = has_qv_old ? (q_io[idx] * dmk[k]) : ((q_io[idx] / max(q_v[idx], 1.0e-12f)) * m0[k]);
            xr[k] = i0;
            float eps = 1.0e-15f * dmk[k];
            // When c_tot < 0 (c_neg > 0), moisture returns to vapor without condensation fractionation
            // so cold columns cannot amplify heavy isotopologues as alpha^N.
            r_src += wk[k] * ((i0 + eps) / (m0[k] + eps));
        }

        // Implicit upwind transport + condensation for X = R - 1 (diagonally dominant Thomas sweep)
        float c_prev = 0.0f;
        float d_prev = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            float am1 = (is_d ? adk[k] : a18k[k]) - 1.0f;
            float in_up = max(f_lo[k], 0.0f);
            float in_dn = max(-f_lo[k + 1u], 0.0f);
            if (has_mix) {
                if (k > 0u) in_up += mix_in[(k - 1u) * nc + c];
                if (k + 1u < nz) in_dn += mix_in[k * nc + c];
            }
            float ck = c_tot * wk[k];
            float c_pos = max(ck, 0.0f);
            float c_neg = max(-ck, 0.0f);
            float dg = m0[k] + in_up + in_dn + c_neg + am1 * c_pos + 1.0e-15f * dmk[k];
            float rhs = (xr[k] - m0[k]) + c_neg * (r_src - 1.0f) - am1 * c_pos;
            if (k == 0u && has_land && is_ocn < 0.5f) {
                // Land evaporation and dew: anomaly flux s - b X_0 of `_land_isotope_sources`
                dg += evap_m + sfc_in[(10u + 2u * s) * nc + c];
                rhs += sfc_in[(9u + 2u * s) * nc + c];
            } else if (k == 0u) {
                dg += e_pos * (1.0f + ev_b) + (a_sfc - 1.0f) * dew;
                rhs += e_pos * (ev_a - ev_b - 1.0f) - (a_sfc - 1.0f) * dew;
            }
            float inv_den = 1.0f / (dg - in_up * c_prev);
            c_prev = in_dn * inv_den;
            d_prev = (rhs + in_up * d_prev) * inv_den;
            cp[k] = c_prev;
            xr[k] = d_prev;
        }
        float r_cnd = 0.0f;
        float i_sub = 0.0f;
        for (int ki = int(nz) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            if (k + 1u < nz) xr[k] = xr[k] + cp[k] * xr[k + 1u];
            r_cnd += wk[k] * (is_d ? adk[k] : a18k[k]) * (1.0f + xr[k]);
            if (k < n_sub) i_sub += m1[k] * (1.0f + xr[k]);
        }
        if (c_tot <= 0.0f) r_cnd = r_src;
        sfc_io[(6u + s) * nc + c] = xr[0];

        // Raindrop <-> sub-cloud vapor exchange (implicit, exactly compensating)
        float ak = a_l0 * kappa;
        float den_s = max(1.0f - ak * one_m_hd, 0.10f);
        float gam = a_l0 * (1.0f - one_m_hd) / den_s;
        float pw = exp(clamp(den_s / (ak * one_m_hd) * ln_fdrop, -40.0f, 0.0f));
        float ex_a = (1.0f - f_eq) * gam * (1.0f - pw) + f_eq * a_l0;
        float ex_b = (1.0f - f_eq) * pw;
        float r_sub = i_sub / m_sub;
        float d_r = rain_m * ((1.0f - ex_b) * r_cnd - ex_a * r_sub) / (m_sub + rain_m * ex_a);
        float r_drop = ex_a * (r_sub + d_r) + ex_b * r_cnd;
        for (uint k = 0u; k < nz; ++k) {
            uint idx = k * nc + c;
            float r_k = 1.0f + xr[k];
            // Uniform gain, or loss in proportion to each layer's ratio (a depleted layer cannot turn negative)
            if (k < n_sub) r_k += (d_r < 0.0f) ? (d_r / r_sub * r_k) : d_r;
            q_io[idx] = r_k * max(q_v[idx], 0.0f);
        }
        r_cond_x[s] = r_cnd;
        r_prec_x[s] = f_rain_share * r_drop + (1.0f - f_rain_share) * r_cnd;
    }

    bool has_p = (rain_pos + snow_pos) > 1.0e-8f;
    float d18_p_new = has_p ? ((r_prec_x[0] - 1.0f) * 1000.0f) : d18_p_old;
    float dd_p_new  = has_p ? ((r_prec_x[1] - 1.0f) * 1000.0f) : dd_p_old;
    float dex_new   = dd_p_new - 8.0f * d18_p_new;

    float dsnow = snow_pos * dt;
    float w_old = clamp(sw_old, 0.0f, 1000.0f);
    float w_new = w_old + dsnow;
    float a_sn = (w_new > 1.0e-9f) ? (dsnow / w_new) : 0.0f;
    float d18_s_new = d18_s_old + (((r_cond_x[0] - 1.0f) * 1000.0f) - d18_s_old) * a_sn;
    float dd_s_new  = dd_s_old  + (((r_cond_x[1] - 1.0f) * 1000.0f) - dd_s_old)  * a_sn;

    sfc_io[c]          = d18_p_new;
    sfc_io[nc + c]     = dd_p_new;
    sfc_io[2u * nc + c]= dex_new;
    sfc_io[3u * nc + c]= d18_s_new;
    sfc_io[4u * nc + c]= dd_s_new;
    sfc_io[5u * nc + c]= min(w_new, 1000.0f);
}

// Twin of `_step_convective_isotopes_core` (aoba/water_isotopes.py): isotopes follow the host closure's own updraft,
// compensating subsidence, layer condensation and falling precipitation. Sums are anomalies mass * (R - 1).
kernel void water_isotopes_conv_col(
    device float* q18_io           [[buffer(0)]],   // [nz, nc] in/out
    device float* qd_io            [[buffer(1)]],   // [nz, nc] in/out
    device float* sfc_io           [[buffer(2)]],   // [6, nc]: d18p, ddp, dex, d18s, dds, snow_w
    device const float* q_n        [[buffer(3)]],   // [nz, nc] total water after the closure
    device const float* rho_d      [[buffer(4)]],   // [nz, nc]
    device const float* dz_c       [[buffer(5)]],   // [nz, nc]
    device const float* sfc_in     [[buffer(6)]],   // [2, nc]: rain, snow [kg m^-2 s^-1]
    device const float* flux       [[buffer(7)]],   // [15, nz, nc] WATER_FLUX_PLANES (11/12/13/14-plane legacy safe)
    device const float* qp_host    [[buffer(8)]],   // [2, nz, nc] suspended precipitation before / after the closure
    device float* qp_iso           [[buffer(9)]],   // [2, nz, nc] in/out: its H2-18O and HDO
    constant ulong4& u_dim         [[buffer(10)]],  // [nz, nc, max_substeps, has_qp | (has_sed << 1) | (has_sed_p << 2) | (has_melt_i << 3)]
    constant float4& f_p0          [[buffer(11)]],  // [dt, kappa_drop_18, kappa_drop_d, t_ice_all]
    constant float4& f_p1          [[buffer(12)]],  // [r_v_gas, e_triple, melt_half_width, z_subcloud]
    constant float4& f_p2          [[buffer(13)]],  // [dr_18, dr_d, s_ice_sl, rain_reevap_pref]
    uint c [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (c >= nc || nz == 0u || nz > 64u) return;
    float dt = f_p0.x;
    float t_ice_all = f_p0.w;
    float dr_18 = f_p2.x;
    float dr_d = f_p2.y;
    bool has_qp = (u_dim.w & 1ul) != 0ul;
    bool has_sed = (u_dim.w & 2ul) != 0ul;
    bool has_sed_p = (u_dim.w & 4ul) != 0ul;
    bool has_melt_i = (u_dim.w & 8ul) != 0ul;
    float s_ice_sl = f_p2.z;
    float rain_pref = f_p2.w;
    ulong plane = ulong(nz) * ulong(nc);
#define WF(f_idx, k_idx) flux[ulong(f_idx) * plane + ulong(k_idx) * ulong(nc) + ulong(c)]

    float dmk[64];
    float qt[64];
    float dw[64];
    float lo[64];

    // 1. Water moved by the updraft in one step, and the sub-steps that keep every layer positive
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        dmk[k] = max(rho_d[idx] * dz_c[idx], 1.0e-12f);
        qt[k] = WF(0u, k);
        dw[k] = 0.0f;
        lo[k] = 0.0f;
    }
    float q_u = 0.0f;
    for (uint k = 0u; k + 1u < nz; ++k) {
        float m = WF(1u, k);
        if (m <= 0.0f) { q_u = 0.0f; continue; }
        float wkp = WF(2u, k);
        float q_mix = wkp * q_u + (1.0f - wkp) * qt[k];
        float dqc = min(WF(3u, k), q_mix);
        float dqo = min(WF(4u, k), dqc);
        q_u = max(q_mix - dqo, 0.0f);
        dw[k] -= m * (q_mix - qt[k + 1u]);
        dw[k + 1u] += m * (q_u - qt[k + 1u]);
        lo[k] += m * (1.0f - wkp) * qt[k];
        lo[k + 1u] += m * qt[k + 1u];
    }
    float rmax = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float w0 = qt[k] * dmk[k];
        rmax = max(rmax, lo[k] / max(min(w0, w0 + dw[k]), 1.0e-12f * dmk[k]));
    }
    float n_sub = clamp(ceil(rmax / 0.9f), 1.0f, float(uint(u_dim.z)));
    float act = 1.0f / n_sub;
    uint n_it = uint(n_sub);

    float x_prec[2];
    float a_tot[64];
    float a_pl[64];
    float xk[64];
    float xc_out[64];
    for (uint s = 0u; s < 2u; ++s) {
        bool is_d = (s == 1u);
        device float* q_io = is_d ? qd_io : q18_io;
        float kappa = is_d ? f_p0.z : f_p0.y;

        for (uint k = 0u; k < nz; ++k) {
            a_tot[k] = (q_io[k * nc + c] - qt[k]) * dmk[k];
            a_pl[k] = 0.0f;
        }

        // 2. Updraft in closed-system equilibrium with its condensate, and compensating subsidence
        for (uint j = 0u; j < n_it; ++j) {
            for (uint k = 0u; k < nz; ++k) {
                xk[k] = a_tot[k] / max(qt[k] * dmk[k] + float(j) * act * dw[k], 1.0e-15f * dmk[k]);
            }
            float qu = 0.0f;
            float au = 0.0f;
            for (uint k = 0u; k + 1u < nz; ++k) {
                float m = WF(1u, k) * act;
                if (m <= 0.0f) { qu = 0.0f; au = 0.0f; continue; }
                float wkp = WF(2u, k);
                float dqc = WF(3u, k);
                float dqo = WF(4u, k);
                float a18, ad, a18_l, ad_l;
                _iso_eq_factors(WF(5u, k), t_ice_all, dr_18, dr_d, s_ice_sl, a18, ad, a18_l, ad_l);
                float am1 = (is_d ? ad : a18) - 1.0f;
                float q_mix = wkp * qu + (1.0f - wkp) * qt[k];
                float a_mix = wkp * au + (1.0f - wkp) * qt[k] * xk[k];
                float dqc_c = min(dqc, q_mix);
                float dqo_c = min(dqo, dqc_c);
                float x_vu = (a_mix - am1 * dqc_c) / max(q_mix + am1 * dqc_c, 1.0e-15f);
                float a_o = dqo_c * ((1.0f + am1) * x_vu + am1);
                qu = max(q_mix - dqo_c, 0.0f);
                au = a_mix - a_o;
                float down = qt[k + 1u] * xk[k + 1u];
                a_tot[k] -= m * (a_mix - down);
                a_tot[k + 1u] += m * (au - down);
                a_pl[k + 1u] += m * a_o;
            }
        }

        // 3. Condensation of each layer in equilibrium with the remaining vapor, 4. falling precipitation
        for (uint k = 0u; k < nz; ++k) {
            float a18, ad, a18_l, ad_l;
            _iso_eq_factors(WF(10u, k), t_ice_all, dr_18, dr_d, s_ice_sl, a18, ad, a18_l, ad_l);
            float am1 = (is_d ? ad : a18) - 1.0f;
            float w_c = WF(6u, k) * dmk[k];
            float m_sed_in_k = (has_sed && k + 1u < nz) ? WF(12u, k + 1u) : 0.0f;
            float m_sed_out_k = has_sed ? WF(12u, k) : 0.0f;
            float dm_melt_i_k = has_melt_i ? WF(14u, k) : 0.0f;
            float w_cld_pre_k = max(WF(6u, k) - WF(7u, k), 0.0f) * dmk[k];
            float w_cld_stay_k = max(w_cld_pre_k + m_sed_in_k - m_sed_out_k - dm_melt_i_k, 0.0f);
            float w_vn_k = max(q_n[k * nc + c] * dmk[k] - w_cld_stay_k, 0.0f);
            float w_v = max(w_vn_k - WF(9u, k) * dmk[k], 0.0f);
            float den_c = w_v + (1.0f + am1) * w_c;
            xk[k] = (den_c > 1.0e-13f * dmk[k]) ? max((a_tot[k] - am1 * w_c) / den_c, -1.0f) : 0.0f;
            xc_out[k] = (1.0f + am1) * xk[k] + am1;
        }
        float p = 0.0f;
        float ap = 0.0f;
        float a_sed_in = 0.0f;
        float a_sed_p_in = 0.0f;
        float w_pl_k[64];
        {
            float qu_pl = 0.0f;
            w_pl_k[0] = 0.0f;
            for (uint k = 0u; k + 1u < nz; ++k) {
                float m = WF(1u, k);
                if (m <= 0.0f) { qu_pl = 0.0f; w_pl_k[k + 1u] = 0.0f; continue; }
                float wkp = WF(2u, k);
                float qm_pl = wkp * qu_pl + (1.0f - wkp) * qt[k];
                float dqo_pl = min(WF(4u, k), min(WF(3u, k), qm_pl));
                qu_pl = max(qm_pl - dqo_pl, 0.0f);
                w_pl_k[k + 1u] = m * dqo_pl;
            }
        }
        for (int ki = int(nz) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            uint idx = k * nc + c;
            float w_s = WF(7u, k) * dmk[k];
            float w_o = w_s + w_pl_k[k];
            float pf = WF(8u, k);
            // Fresh fallout mixes with the precipitation already suspended in the layer; what falls and what stays
            // share the ratio of the mixture. Without q_p, the excess of p_fall over w_o has the vapor ratio xk[k].
            float w_susp = max(pf - w_o, 0.0f);
            float a_susp = w_susp * xk[k];
            ulong i_qp = ulong(s) * plane + ulong(idx);
            if (has_qp) {
                float qp0 = max(qp_host[idx], 0.0f);
                w_susp = qp0 * dmk[k];
                a_susp = (qp_iso[i_qp] - qp0) * dmk[k];
            }
            float w_a = w_o + w_susp;
            float x_p = (w_a > 1.0e-12f) ? ((w_s * xc_out[k] + a_pl[k] + a_susp) / w_a) : xk[k];
            if (has_qp) {
                float m_sed_p_in_k = (has_sed_p && k + 1u < nz) ? WF(13u, k + 1u) : 0.0f;
                float m_sed_p_out_k = has_sed_p ? WF(13u, k) : 0.0f;
                float w_p_stay_loc = max(w_a - pf, 0.0f);
                float w_p_avail = w_p_stay_loc + m_sed_p_in_k;
                float x_p_mix = (w_p_avail > 1.0e-15f * dmk[k])
                    ? ((w_p_stay_loc * x_p + a_sed_p_in) / w_p_avail) : x_p;
                a_sed_p_in = m_sed_p_out_k * x_p_mix;
                qp_iso[i_qp] = max(qp_host[plane + ulong(idx)], 0.0f) * max(1.0f + x_p_mix, 0.0f);
            }
            float m_sed_in_k = (has_sed && k + 1u < nz) ? WF(12u, k + 1u) : 0.0f;
            float m_sed_out_k = has_sed ? WF(12u, k) : 0.0f;
            float dm_melt_i_k = has_melt_i ? WF(14u, k) : 0.0f;
            float w_cld_pre_k = max(WF(6u, k) - WF(7u, k), 0.0f) * dmk[k];
            float w_cld_stay_k = max(w_cld_pre_k + m_sed_in_k - m_sed_out_k - dm_melt_i_k, 0.0f);
            float w_vn_k = max(q_n[idx] * dmk[k] - w_cld_stay_k, 0.0f);
            // Cloud-ice sedimentation carries condensate anomaly conservatively top-down (k -> k-1)
            float w_cld_avail = w_cld_pre_k + m_sed_in_k;
            float x_cld_mix = (w_cld_avail > 1.0e-15f * dmk[k])
                ? ((w_cld_pre_k * xc_out[k] + a_sed_in) / w_cld_avail) : xc_out[k];
            a_sed_in = m_sed_out_k * x_cld_mix;
            // Melted falling cloud ice enters precipitation before subcloud evaporation
            p += pf + dm_melt_i_k;
            ap += pf * x_p + dm_melt_i_k * x_cld_mix;
            float x_n = xk[k];
            if (p > 1.0e-12f) {
                float t = WF(10u, k);
                float dqe = WF(9u, k);
                float w_v = max(w_vn_k - dqe * dmk[k], 0.0f);
                float qv_pre = w_v / dmk[k];
                float tc = max(t, 160.0f) - 273.15f;
                float es = f_p1.y * exp(17.67f * tc / (tc + 243.50f));
                float h_air = clamp(rho_d[idx] * qv_pre * f_p1.x * t / es, 0.25f, 0.98f);  // only for f_eq
                float ts, one_m_h;
                _iso_drop_surface(t, rho_d[idx] * qv_pre, rho_d[idx], ts, one_m_h);
                float f_liq = clamp(0.5f + 0.5f * (t - 273.15f) / f_p1.z, 0.0f, 1.0f);
                float a18, ad, a18_l, ad_l;
                _iso_eq_factors(ts, t_ice_all, dr_18, dr_d, s_ice_sl, a18, ad, a18_l, ad_l);
                float al = is_d ? ad_l : a18_l;
                float e = min(dqe * dmk[k], p);
                float pr = p - e;
                float rate = p / dt;
                float ak = al * kappa;
                float den_s = max(1.0f - ak * one_m_h, 0.10f);
                float ln_f = log(clamp(pr / p, 1.0e-6f, 1.0f));
                float pw = exp(max(den_s / (ak * one_m_h) * ln_f, -40.0f));
                float f_tot = min(rate / (rate + rain_pref), 0.85f) * h_air;
                float f_eq = 1.0f - exp(log(1.0f - f_tot) * dz_c[idx] / f_p1.w);
                float ex_a = f_liq * ((1.0f - f_eq) * (al * (1.0f - one_m_h) / den_s) * (1.0f - pw) + f_eq * al);
                float ex_b = f_liq * (1.0f - f_eq) * pw + (1.0f - f_liq);
                float xl = ap / p;
                x_n = (w_v * xk[k] + xl * (p - pr * ex_b) + pr * (1.0f - ex_a - ex_b))
                      / max(w_v + e + pr * ex_a, 1.0e-15f * dmk[k]);
                ap = pr * (ex_a * x_n + ex_b * xl + (ex_a + ex_b - 1.0f));
                p = pr;
            }
            if (k == 0u && m_sed_out_k > 0.0f) {
                p += m_sed_out_k;
                ap += m_sed_out_k * x_cld_mix;
            }
            x_n = (w_vn_k * x_n + w_cld_stay_k * x_cld_mix) / max(w_vn_k + w_cld_stay_k, 1.0e-15f * dmk[k]);
            q_io[idx] = max(1.0f + x_n, 0.0f) * max(q_n[idx], 0.0f);
        }
        x_prec[s] = ap / max(p, 1.0e-12f);
    }
#undef WF

    float rain = max(sfc_in[c], 0.0f);
    float snow = max(sfc_in[nc + c], 0.0f);
    if (rain + snow > 1.0e-8f) {
        float d18 = x_prec[0] * 1000.0f;
        float dd = x_prec[1] * 1000.0f;
        float dsnow = snow * dt;
        float w_new = clamp(sfc_io[5u * nc + c], 0.0f, 1000.0f) + dsnow;
        float a_sn = (w_new > 1.0e-9f) ? (dsnow / w_new) : 0.0f;
        sfc_io[c] = d18;
        sfc_io[nc + c] = dd;
        sfc_io[3u * nc + c] += (d18 - sfc_io[3u * nc + c]) * a_sn;
        sfc_io[4u * nc + c] += (dd - sfc_io[4u * nc + c]) * a_sn;
        sfc_io[5u * nc + c] = min(w_new, 1000.0f);
    }
    sfc_io[2u * nc + c] = sfc_io[nc + c] - 8.0f * sfc_io[c];
}

// Aerosol tracers carried by the host closure's convective plume (`WATER_FLUX_PLANES`): updraft, compensating
// subsidence, in-plume scavenging dC = R * E * C (Stier et al., 2005, ACP 5, 1125, Eq. 6-7; E = share of the
// updraft condensate that turns into precipitation), and release from evaporating precipitation in proportion to the
// evaporated share (Stier et al., 2005, Eq. 11-12). PyTorch twin: aerosols._aerosol_plume_transport_core.
kernel void aerosol_plume_col(
    device float* q_io             [[buffer(0)]],   // [n_tr, nz, nc] tracer mixing ratios, in/out
    device float* wet_out          [[buffer(1)]],   // [n_tr, nc] tracer reaching the ground in precipitation per step
    device const float* rho_d      [[buffer(2)]],   // [nz, nc]
    device const float* dz_c       [[buffer(3)]],   // [nz, nc]
    device const float* flux       [[buffer(4)]],   // [11-15, nz, nc] WATER_FLUX_PLANES
    device const float* r_scav     [[buffer(5)]],   // [n_tr, nc] in-plume scavenging ratio R
    constant ulong4& u_dim         [[buffer(6)]],   // [n_tr, nz, nc, max_substeps]
    constant float4& f_par         [[buffer(7)]],   // [T_freeze, T_ice, R_ice, suspended/melt planes: 0 none, 1 m_sed_p, 2 and dm_melt_i]
    uint c [[thread_position_in_grid]])
{
    uint n_tr = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    if (c >= nc || nz == 0u || nz > 64u || n_tr == 0u || n_tr > 8u) return;
    ulong plane = ulong(nz) * ulong(nc);
#define PF(f_idx, k_idx) flux[ulong(f_idx) * plane + ulong(k_idx) * ulong(nc) + ulong(c)]
#define QI(t_idx, k_idx) q_io[ulong(t_idx) * plane + ulong(k_idx) * ulong(nc) + ulong(c)]

    float dmk[64];
    float fp[64];
    float f_ice_u[64];
    float chi[8 * 64];
    float dlt[8 * 64];
    float sc[8 * 64];
    float inv_t_span = 1.0f / max(f_par.x - f_par.y, 1.0e-3f);

    // Air leaving each layer per step (entrained into the updraft or sinking to the layer below): sub-steps
    float rmax = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + c;
        dmk[k] = max(rho_d[idx] * dz_c[idx], 1.0e-12f);
        float dqc = PF(3u, k);
        fp[k] = (dqc > 1.0e-6f) ? clamp(PF(4u, k) / dqc, 0.0f, 1.0f) : 0.0f;
        float t_up = PF(5u, k);
        f_ice_u[k] = (t_up > 100.0f) ? clamp((f_par.x - t_up) * inv_t_span, 0.0f, 1.0f) : 0.0f;
        for (uint t = 0u; t < n_tr; ++t) {
            chi[t * 64u + k] = max(QI(t, k), 0.0f);
            sc[t * 64u + k] = 0.0f;
        }
    }
    for (uint k = 0u; k < nz; ++k) {
        float lo = 0.0f;
        if (k + 1u < nz) lo += max(PF(1u, k), 0.0f) * (1.0f - PF(2u, k));
        if (k > 0u) lo += max(PF(1u, k - 1u), 0.0f);
        rmax = max(rmax, lo / dmk[k]);
    }
    float n_sub = clamp(ceil(rmax / 0.9f), 1.0f, float(uint(u_dim.w)));
    float act = 1.0f / n_sub;
    uint n_it = uint(n_sub);

    for (uint j = 0u; j < n_it; ++j) {
        for (uint t = 0u; t < n_tr; ++t) {
            float r_t = r_scav[t * nc + c];
            float r_ice_t = min(r_t, f_par.z);
            float chi_u = 0.0f;
            for (uint k = 0u; k < nz; ++k) dlt[t * 64u + k] = 0.0f;
            for (uint k = 0u; k + 1u < nz; ++k) {
                float m = PF(1u, k);
                if (m <= 0.0f) { chi_u = 0.0f; continue; }
                float wkp = PF(2u, k);
                float c_mix = wkp * chi_u + (1.0f - wkp) * chi[t * 64u + k];
                float fi_k = f_ice_u[k];
                float r_eff = (1.0f - fi_k) * r_t + fi_k * r_ice_t;
                float s = r_eff * fp[k] * c_mix;
                chi_u = max(c_mix - s, 0.0f);
                float ma = m * act;
                float down = chi[t * 64u + k + 1u];
                dlt[t * 64u + k] -= ma * (c_mix - down);
                dlt[t * 64u + k + 1u] += ma * (chi_u - down);
                sc[t * 64u + k + 1u] += ma * s;
            }
            for (uint k = 0u; k < nz; ++k) {
                chi[t * 64u + k] = max(chi[t * 64u + k] + dlt[t * 64u + k] / dmk[k], 0.0f);
            }
        }
    }

    // Scavenged tracer falls with the precipitation (through-falling and settling); evaporation releases its share
    for (uint t = 0u; t < n_tr; ++t) {
        float p = 0.0f;
        float a = 0.0f;
        for (int k = int(nz) - 1; k >= 0; --k) {
            p += max(PF(8u, k), 0.0f) + (f_par.w > 1.5f ? max(PF(14u, k), 0.0f) : 0.0f);
            float p_car = p + (f_par.w > 0.5f ? max(PF(13u, k), 0.0f) : 0.0f);
            a += sc[t * 64u + uint(k)];
            float e_raw = max(PF(9u, k), 0.0f) * dmk[k];
            float e = min(e_raw, p);
            if (e_raw > 0.0f && a > 0.0f) {
                float rel = (p_car <= 1.0e-12f || (p_car - e) <= 1.0e-12f) ? a : (a * (e / p_car));
                chi[t * 64u + uint(k)] += rel / dmk[k];
                a -= rel;
            }
            p -= e;
        }
        wet_out[t * nc + c] = max(a, 0.0f);
        for (uint k = 0u; k < nz; ++k) QI(t, k) = chi[t * 64u + k];
    }
#undef PF
#undef QI
}

// In-cloud (rainout) and below-cloud (washout) scavenging of aerosol tracers by the host closure's layer precipitation
// (`WATER_FLUX_PLANES`), with release from evaporating precipitation. PyTorch twin: aerosols._aerosol_rainout_core.
kernel void aerosol_rainout_col(
    device float* q_io             [[buffer(0)]],   // [n_tr, nz, nc] tracer mixing ratios, in/out
    device float* wet_out          [[buffer(1)]],   // [n_tr, nc] tracer reaching the ground in precipitation per step
    device const float* rho_d      [[buffer(2)]],   // [nz, nc]
    device const float* dz_c       [[buffer(3)]],   // [nz, nc]
    device const float* flux       [[buffer(4)]],   // [11-15, nz, nc] WATER_FLUX_PLANES
    device const float* r_phase    [[buffer(5)]],   // [3, n_tr, nc] scavenged share in liquid, mixed-phase, ice cloud
    device const float* c_wash     [[buffer(6)]],   // [2, n_tr] below-cloud coefficients for rain, snow [m^2 kg^-1]
    constant ulong4& u_dim         [[buffer(7)]],   // [n_tr, nz, nc, flags: 1 f_cld used, 2 m_sed_p, 4 dm_melt_i]
    constant float4& f_par         [[buffer(8)]],   // [dt, k_min, L_cloud at 0 C, T_ice]
    constant float4& f_par2        [[buffer(9)]],   // [T_freeze, b1, b2, T_min (C)]: L = L_cloud (1 + b1 T + b2 T^2)
    constant float4& f_par3        [[buffer(10)]],  // [L_min, L_max, f_cld_min, 0]
    uint c [[thread_position_in_grid]])
{
    uint n_tr = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    bool has_fcld = (flags & 1u) != 0u;
    bool has_sed_p = (flags & 2u) != 0u;
    bool has_melt_i = (flags & 4u) != 0u;
    if (c >= nc || nz == 0u || n_tr == 0u || n_tr > 8u) return;
    ulong plane = ulong(nz) * ulong(nc);
    float dt = f_par.x;
    float inv_t_span = 1.0f / max(f_par2.x - f_par.w, 1.0e-3f);
    float a[8];
    for (uint t = 0u; t < n_tr; ++t) a[t] = 0.0f;
    float p = 0.0f;
    float sed_in = 0.0f;  // Suspended precipitation settling in from above
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        ulong idx = ulong(ki) * ulong(nc) + ulong(c);
        float dm = max(rho_d[idx] * dz_c[idx], 1.0e-12f);
        float t_c = flux[10u * plane + idx];
        float q_cond = flux[6u * plane + idx];
        float f_cld = has_fcld ? flux[11u * plane + idx] : 0.0f;
        float t_l = clamp(t_c - f_par2.x, f_par2.w, 0.0f);
        float l_fit = f_par.z * (1.0f + t_l * (f_par2.y + f_par2.z * t_l));
        bool has_prog_cld = has_fcld && (q_cond > 1.0e-12f);
        bool use_l_prog = has_prog_cld && (f_cld > 1.0e-4f);
        float l_prog = clamp((rho_d[idx] * q_cond) / max(f_cld, f_par3.z), f_par3.x, f_par3.y);
        float l_cloud = use_l_prog ? l_prog : l_fit;
        float f_prec_cap = has_prog_cld ? clamp(f_cld, 0.0f, 1.0f) : 1.0f;
        float q_l = max(flux[7u * plane + idx], 0.0f) * rho_d[idx] / dt / l_cloud;
        float k_r = f_par.y + q_l;
        float f_in = min(q_l / k_r, f_prec_cap) * _aoba_neg_expm1_neg(k_r * dt);
        float p_in = p + max(flux[8u * plane + idx], 0.0f) + (has_melt_i ? max(flux[14u * plane + idx], 0.0f) : 0.0f);
        float sed_out = has_sed_p ? max(flux[13u * plane + idx], 0.0f) : 0.0f;
        float p_car = p_in + sed_out;  // All the precipitation that carries the tracer through this layer
        float e_raw = max(flux[9u * plane + idx], 0.0f) * dm;
        float e = min(e_raw, p_in);
        float p_mean = 0.5f * (p + p_in - e + sed_out + sed_in);
        bool liq = t_c > f_par2.x;
        float f_ice = clamp((f_par2.x - t_c) * inv_t_span, 0.0f, 1.0f);
        for (uint t = 0u; t < n_tr; ++t) {
            float chi = max(q_io[ulong(t) * plane + idx], 0.0f);
            float r_liq = r_phase[t * nc + c];
            float r_ice = r_phase[(2u * n_tr + t) * nc + c];
            float r = (1.0f - f_ice) * r_liq + f_ice * r_ice;
            float cw = c_wash[(liq ? 0u : n_tr) + t];
            float cp_arg = cw * p_mean;
            float ew = exp(-cp_arg);
            float om_ew = _aoba_neg_expm1_neg(cp_arg);
            float lost = chi * (r * f_in * ew + om_ew);
            a[t] += lost * dm;
            float rel = (e_raw > 0.0f && a[t] > 0.0f)
                ? ((p_car <= 1.0e-12f || (p_car - e) <= 1.0e-12f) ? a[t] : (a[t] * (e / p_car)))
                : 0.0f;
            q_io[ulong(t) * plane + idx] = chi - lost + rel / dm;
            a[t] -= rel;
        }
        p = p_in - e;
        sed_in = sed_out;
    }
    for (uint t = 0u; t < n_tr; ++t) wet_out[t * nc + c] = max(a[t], 0.0f);
}

// Conservative SCVT Voronoi ocean swell energy & period diffusion step on open-ocean cells
kernel void ocean_wave_swell_step(
    device const int* ocn_c_idx     [[buffer(0)]],  // [n_ocn_c] ocean cell indices
    device const int* eoc           [[buffer(1)]],  // [nc, max_eoc]
    device const int* nb_c          [[buffer(2)]],  // [nc, max_eoc]
    device const float* active_eoc  [[buffer(3)]],  // [nc, max_eoc]
    device const float* inv_area_c  [[buffer(4)]],  // [nc]
    device const float* coeff_e     [[buffer(5)]],  // [ne]
    device const float* open_f      [[buffer(6)]],  // [nc]
    device const float* e_in        [[buffer(7)]],  // [nc]
    device const float* p_in        [[buffer(8)]],  // [nc]
    device float* e_out             [[buffer(9)]],  // [nc]
    device float* p_out             [[buffer(10)]], // [nc]
    constant ulong4& u_dim          [[buffer(11)]], // [n_ocn_c, max_eoc, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn = uint(u_dim.x);
    uint max_eoc = uint(u_dim.y);
    if (gid >= n_ocn) return;

    uint c = uint(ocn_c_idx[gid]);
    float of = open_f[c];
    if (of <= 0.0f) {
        e_out[c] = 0.0f;
        p_out[c] = 0.0f;
        return;
    }
    float ec = e_in[c];
    float pc = p_in[c];
    float de = 0.0f;
    float dp = 0.0f;
    uint base = c * max_eoc;
    for (uint d = 0u; d < max_eoc; ++d) {
        if (active_eoc[base + d] > 0.5f) {
            uint e = uint(eoc[base + d]);
            uint nb = uint(nb_c[base + d]);
            float ce = coeff_e[e];
            de -= ce * (ec - e_in[nb]);
            dp -= ce * (pc - p_in[nb]);
        }
    }
    float inv_a = inv_area_c[c];
    e_out[c] = (ec + de * inv_a) * of;
    p_out[c] = (pc + dp * inv_a) * of;
}

// Fused multi-field SCVT Voronoi sea-ice ITD + snow advection tendency over ocean cells
kernel void seaice_itd_advect_tend(
    device const int* ocn_c_idx     [[buffer(0)]],  // [n_ocn_c] ocean cell indices
    device const int* eoc           [[buffer(1)]],  // [nc, max_eoc]
    device const int* nb_c          [[buffer(2)]],  // [nc, max_eoc]
    device const float* div_w       [[buffer(3)]],  // [nc, max_eoc]
    device const float* u_ice_e     [[buffer(4)]],  // [ne]
    device const float* diff_w      [[buffer(5)]],  // [ne]
    device const float* q_in        [[buffer(6)]],  // [nf, nc]
    device float* tend_out          [[buffer(7)]],  // [nf, nc]
    constant ulong4& u_dim          [[buffer(8)]],  // [n_ocn_c, nf, nc, max_eoc]
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn = uint(u_dim.x);
    uint nf = uint(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    uint max_eoc = uint(u_dim.w);
    if (gid >= n_ocn) return;

    uint c = uint(ocn_c_idx[gid]);
    uint base = c * max_eoc;
    uint nb_loc[8];
    float c_self[8];
    float c_nbr[8];
    uint n_act = 0u;
    uint lim = min(max_eoc, 8u);
    for (uint d = 0u; d < lim; ++d) {
        float dw = div_w[base + d];
        if (dw != 0.0f) {
            uint e = uint(eoc[base + d]);
            float ue = u_ice_e[e];
            float df = diff_w[e];
            if (ue != 0.0f || df != 0.0f) {
                float u_out = (dw > 0.0f) ? ue : (-ue);
                float adw = fabs(dw);
                nb_loc[n_act] = uint(nb_c[base + d]);
                c_self[n_act] = -adw * (max(u_out, 0.0f) + df);
                c_nbr[n_act] = adw * (df - min(u_out, 0.0f));
                n_act += 1u;
            }
        }
    }
    if (n_act == 0u) {
        for (uint f = 0u; f < nf; ++f) {
            tend_out[ulong(f) * nc_u + ulong(c)] = 0.0f;
        }
        return;
    }
    for (uint f = 0u; f < nf; ++f) {
        ulong f_off = ulong(f) * nc_u;
        float qc = q_in[f_off + ulong(c)];
        float t = 0.0f;
        for (uint a = 0u; a < n_act; ++a) {
            t = fma(c_self[a], qc, t);
            t = fma(c_nbr[a], q_in[f_off + ulong(nb_loc[a])], t);
        }
        tend_out[f_off + ulong(c)] = t;
    }
}

// Midpoint 2nd-order Zalesak (1979) Voronoi FCT limiter ratios R+/R- over ocean-only stencils
// AOBA Formulation Eq. (9.12b); Zalesak (1979)
kernel void seaice_itd_fct_r_bounds(
    device const int* ocn_c_idx     [[buffer(0)]],
    device const int* eoc           [[buffer(1)]],
    device const int* nb_c          [[buffer(2)]],
    device const float* div_w       [[buffer(3)]],
    device const float* mask_e      [[buffer(4)]],
    device const float* u_ice_e     [[buffer(5)]],
    device const float* diff_w      [[buffer(6)]],
    device const float* q_in        [[buffer(7)]],
    device const float* q_td        [[buffer(8)]],
    device const float* q_half      [[buffer(9)]],
    device float* r_plus_out        [[buffer(10)]],
    device float* r_minus_out       [[buffer(11)]],
    constant ulong4& u_dim          [[buffer(12)]],  // [n_ocn_c, nf, nc, max_eoc]
    constant float& dt              [[buffer(13)]],
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn = uint(u_dim.x);
    uint nf = uint(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    uint max_eoc = uint(u_dim.w);
    if (gid >= n_ocn) return;

    uint c = uint(ocn_c_idx[gid]);
    uint base = c * max_eoc;
    uint nb_loc[8];
    float adw_loc[8];
    float uo_loc[8];
    float df_loc[8];
    uint n_act = 0u;
    uint lim = min(max_eoc, 8u);
    for (uint d = 0u; d < lim; ++d) {
        float dw = div_w[base + d];
        if (dw != 0.0f) {
            uint e = uint(eoc[base + d]);
            if (mask_e[e] > 0.5f) {
                nb_loc[n_act] = uint(nb_c[base + d]);
                adw_loc[n_act] = fabs(dw);
                uo_loc[n_act] = (dw > 0.0f) ? u_ice_e[e] : (-u_ice_e[e]);
                df_loc[n_act] = diff_w[e];
                n_act += 1u;
            }
        }
    }
    const float eps = 1.0e-12f;
    for (uint f = 0u; f < nf; ++f) {
        ulong f_off = ulong(f) * nc_u;
        float qc = q_in[f_off + ulong(c)];
        float qtdc = q_td[f_off + ulong(c)];
        float qhc = q_half[f_off + ulong(c)];
        float q_hi = max(qc, qtdc);
        float q_lo = min(qc, qtdc);
        float p_plus = 0.0f;
        float p_minus = 0.0f;
        for (uint a = 0u; a < n_act; ++a) {
            uint nb = nb_loc[a];
            float qn = q_in[f_off + ulong(nb)];
            float qtdn = q_td[f_off + ulong(nb)];
            float qhn = q_half[f_off + ulong(nb)];
            q_hi = max(q_hi, max(qn, qtdn));
            q_lo = min(q_lo, min(qn, qtdn));
            float uo = uo_loc[a];
            float df = df_loc[a];
            float f_lo = max(uo, 0.0f) * qc + min(uo, 0.0f) * qn - df * (qn - qc);
            float f_hi = 0.5f * uo * (qhc + qhn) - df * (qhn - qhc);
            float a_in = -adw_loc[a] * (f_hi - f_lo);
            p_plus += max(a_in, 0.0f);
            p_minus += max(-a_in, 0.0f);
        }
        p_plus *= dt;
        p_minus *= dt;
        float q_plus = max(q_hi - qtdc, 0.0f);
        float q_minus = max(qtdc - q_lo, 0.0f);
        float rp = (p_plus > eps) ? clamp(q_plus / (p_plus + eps), 0.0f, 1.0f) : 1.0f;
        float rm = (p_minus > eps) ? clamp(q_minus / (p_minus + eps), 0.0f, 1.0f) : 1.0f;
        r_plus_out[f_off + ulong(c)] = rp;
        r_minus_out[f_off + ulong(c)] = rm;
    }
}

// Midpoint 2nd-order Zalesak (1979) Voronoi FCT conservative flux application (zero [nf, ne] buffer)
// AOBA Formulation Eq. (9.12b); Zalesak (1979)
kernel void seaice_itd_fct_apply(
    device const int* ocn_c_idx     [[buffer(0)]],
    device const int* eoc           [[buffer(1)]],
    device const int* nb_c          [[buffer(2)]],
    device const float* div_w       [[buffer(3)]],
    device const float* mask_e      [[buffer(4)]],
    device const float* u_ice_e     [[buffer(5)]],
    device const float* diff_w      [[buffer(6)]],
    device const float* q_in        [[buffer(7)]],
    device const float* q_half      [[buffer(8)]],
    device const float* t_lo        [[buffer(9)]],
    device const float* r_plus      [[buffer(10)]],
    device const float* r_minus     [[buffer(11)]],
    device float* dq_out            [[buffer(12)]],
    constant ulong4& u_dim          [[buffer(13)]],  // [n_ocn_c, nf, nc, max_eoc]
    constant float& dt              [[buffer(14)]],
    uint gid                        [[thread_position_in_grid]])
{
    uint n_ocn = uint(u_dim.x);
    uint nf = uint(u_dim.y);
    ulong nc_u = ulong(u_dim.z);
    uint max_eoc = uint(u_dim.w);
    if (gid >= n_ocn) return;

    uint c = uint(ocn_c_idx[gid]);
    uint base = c * max_eoc;
    uint nb_loc[8];
    float adw_loc[8];
    float uo_loc[8];
    float df_loc[8];
    uint n_act = 0u;
    uint lim = min(max_eoc, 8u);
    for (uint d = 0u; d < lim; ++d) {
        float dw = div_w[base + d];
        if (dw != 0.0f) {
            uint e = uint(eoc[base + d]);
            if (mask_e[e] > 0.5f) {
                nb_loc[n_act] = uint(nb_c[base + d]);
                adw_loc[n_act] = fabs(dw);
                uo_loc[n_act] = (dw > 0.0f) ? u_ice_e[e] : (-u_ice_e[e]);
                df_loc[n_act] = diff_w[e];
                n_act += 1u;
            }
        }
    }
    for (uint f = 0u; f < nf; ++f) {
        ulong f_off = ulong(f) * nc_u;
        float qc = q_in[f_off + ulong(c)];
        float qhc = q_half[f_off + ulong(c)];
        float rpc = r_plus[f_off + ulong(c)];
        float rmc = r_minus[f_off + ulong(c)];
        float div_a = 0.0f;
        for (uint a = 0u; a < n_act; ++a) {
            uint nb = nb_loc[a];
            float qn = q_in[f_off + ulong(nb)];
            float qhn = q_half[f_off + ulong(nb)];
            float uo = uo_loc[a];
            float df = df_loc[a];
            float f_lo = max(uo, 0.0f) * qc + min(uo, 0.0f) * qn - df * (qn - qc);
            float f_hi = 0.5f * uo * (qhc + qhn) - df * (qhn - qhc);
            float a_out = f_hi - f_lo;
            float c_lim = (a_out >= 0.0f)
                ? min(rmc, r_plus[f_off + ulong(nb)])
                : min(rpc, r_minus[f_off + ulong(nb)]);
            div_a = fma(adw_loc[a] * c_lim, a_out, div_a);
        }
        dq_out[f_off + ulong(c)] = dt * (t_lo[f_off + ulong(c)] - div_a);
    }
}

kernel void kahan_add_elem(
    device const float* val       [[buffer(0)]],
    device const float* delta     [[buffer(1)]],
    device const float* comp      [[buffer(2)]],
    device float* out_val         [[buffer(3)]],
    device float* out_comp        [[buffer(4)]],
    constant ulong& n_elem        [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]])
{
    ulong i = ulong(gid);
    if (i >= n_elem) return;
    float v = val[i];
    float y = delta[i] + comp[i];
    float t = v + y;
    out_val[i] = t;
    out_comp[i] = (fabs(v) >= fabs(y)) ? ((v - t) + y) : ((y - t) + v);
}

// =========================================================================
// 36. OGCM Helper & BGC Margin Kernels (Zero Eager 3D Allocations)
// =========================================================================

kernel void ogcm_pack_ts3(
    device const float* t_in        [[buffer(0)]],   // [nzo, nc]
    device const float* s_in        [[buffer(1)]],   // [nzo, nc]
    device const float* tc_in       [[buffer(2)]],   // [nzo, nc]
    device const float* sc_in       [[buffer(3)]],   // [nzo, nc]
    device const float* ft_in       [[buffer(4)]],   // [nzo-1, nc]
    device const float* fs_in       [[buffer(5)]],   // [nzo-1, nc]
    device float* ts_q_out          [[buffer(6)]],   // [2, nzo, nc]
    device float* ts_c_out          [[buffer(7)]],   // [2, nzo, nc]
    device float* ts_f_out          [[buffer(8)]],   // [2, nzo-1, nc]
    constant ulong4& u_dim          [[buffer(9)]],   // [nzo, nc, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint vol = nzo * nc;
    if (gid >= vol) return;
    ts_q_out[gid] = t_in[gid];
    ts_q_out[vol + gid] = s_in[gid];
    ts_c_out[gid] = tc_in[gid];
    ts_c_out[vol + gid] = sc_in[gid];
    if (nzo > 1u) {
        uint vol_m1 = (nzo - 1u) * nc;
        if (gid < vol_m1) {
            ts_f_out[gid] = ft_in[gid];
            ts_f_out[vol_m1 + gid] = fs_in[gid];
        }
    }
}

kernel void ogcm_chl_sw_atten_col(
    device const float* chl_0_1d    [[buffer(0)]],   // [nc]
    device const float* z_w_col     [[buffer(1)]],   // [nzo+1]
    device const float* wet_cf      [[buffer(2)]],   // [nzo, nc]
    device float* frac_sub_out      [[buffer(3)]],   // [nzo, nc]
    device float* frac_out_0        [[buffer(4)]],   // [nc]
    constant ulong4& u_dim          [[buffer(5)]],   // [nzo, nc, 0, 0]
    constant float4& f_p            [[buffer(6)]],   // [sw_pen_r, sw_pen_zeta1, sw_pen_zeta2, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (gid >= nc || nzo == 0u) return;
    uint c = uint(gid);
    frac_sub_out[c] = 0.0f;
    if (nzo == 1u || wet_cf[c] <= 0.5f) {
        for (uint k = 1u; k < nzo; ++k) frac_sub_out[k * nc + c] = 0.0f;
        frac_out_0[c] = 0.0f;
        return;
    }
    float chl_0 = clamp(chl_0_1d[c], 0.01f, 10.0f);
    float k_vis = (1.0f / f_p.z) + 0.052f * pow(chl_0, 0.658f);
    float sw_r = f_p.x;
    float onem_r = 1.0f - sw_r;
    float inv_z1 = 1.0f / f_p.y;
    float zw_1 = max(z_w_col[1], 0.0f);
    float t_k = sw_r * exp(-zw_1 * inv_z1) + onem_r * exp(-zw_1 * k_vis);
    float sum_sub = 0.0f;
    uint k = 1u;
    for (; k < nzo; ++k) {
        uint idx = k * nc + c;
        float w_cur = wet_cf[idx];
        if (w_cur <= 0.5f) {
            frac_sub_out[idx] = 0.0f;
            ++k;
            break;
        }
        float zw_next = max(z_w_col[k + 1u], 0.0f);
        float t_next = sw_r * exp(-zw_next * inv_z1) + onem_r * exp(-zw_next * k_vis);
        bool is_deep = ((k + 1u == nzo) || (wet_cf[(k + 1u) * nc + c] <= 0.5f));
        float f_raw = is_deep ? t_k : (t_k - t_next);
        float val = f_raw * w_cur;
        frac_sub_out[idx] = val;
        sum_sub += val;
        t_k = t_next;
    }
    for (; k < nzo; ++k) {
        frac_sub_out[k * nc + c] = 0.0f;
    }
    frac_out_0[c] = sum_sub;
}

kernel void ogcm_s2_edge_cell(
    device const float* u           [[buffer(0)]],   // [nzo, ne]
    device const int* eoc_i32       [[buffer(1)]],   // [nc, 6]
    device const float* active_w_c  [[buffer(2)]],   // [nc, 6]
    device const float* w_vor_edge  [[buffer(3)]],   // [ne]
    device const float* dz_int_e    [[buffer(4)]],   // [nzo-1, ne]
    device const float* wet_int_ef  [[buffer(5)]],   // [nzo-1, ne]
    device const float* wet_int_cf  [[buffer(6)]],   // [nzo-1, nc]
    device float* s2_out            [[buffer(7)]],   // [nzo-1, nc]
    constant ulong4& u_dim          [[buffer(8)]],   // [nzo, nc, ne, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (nzo < 2u || gid >= (nzo - 1u) * nc) return;
    float wic = wet_int_cf[gid];
    if (wic <= 0.5f) {
        s2_out[gid] = 0.0f;
        return;
    }
    uint m = gid / nc;
    uint c = gid - m * nc;
    uint c6 = c * 6u;
    uint eb0 = m * ne;
    uint eb1 = (m + 1u) * ne;
    float acc = 0.0f;
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        float aw = active_w_c[c6 + d];
        if (aw != 0.0f) {
            uint e = uint(eoc_i32[c6 + d]);
            if (wet_int_ef[eb0 + e] > 0.5f) {
                float du = (u[eb1 + e] - u[eb0 + e]) / dz_int_e[eb0 + e];
                acc = fma(aw * w_vor_edge[e], du * du, acc);
            }
        }
    }
    s2_out[gid] = acc * wic;
}

kernel void ogcm_ke_pbern_cell(
    device const float* u           [[buffer(0)]],   // [nzo, ne]
    device const float* p_baroc     [[buffer(1)]],   // [nzo, nc]
    device const float* eta_old     [[buffer(2)]],   // [nc]
    device const float* div_u       [[buffer(3)]],   // [nzo, nc] (or [1] when a_div == 0)
    device const int* eoc_i32       [[buffer(4)]],   // [nc, 6]
    device const float* active_w_c  [[buffer(5)]],   // [nc, 6]
    device const float* w_vor_edge  [[buffer(6)]],   // [ne]
    device const float* wet_cf      [[buffer(7)]],   // [nzo, nc]
    device float* p_bern_out        [[buffer(8)]],   // [nzo, nc]
    constant ulong4& u_dim          [[buffer(9)]],   // [nzo, nc, ne, 0]
    constant float4& f_p            [[buffer(10)]],  // [rho_sw, rho_g, a_div, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nzo * nc) return;
    float wcf = wet_cf[gid];
    if (wcf <= 0.5f) {
        p_bern_out[gid] = 0.0f;
        return;
    }
    uint k = gid / nc;
    uint c = gid - k * nc;
    uint c6 = c * 6u;
    uint eb = k * ne;
    float ke_sum = 0.0f;
    #pragma unroll
    for (uint d = 0u; d < 6u; ++d) {
        float aw = active_w_c[c6 + d];
        if (aw != 0.0f) {
            uint e = uint(eoc_i32[c6 + d]);
            float uv = u[eb + e];
            ke_sum = fma(aw * w_vor_edge[e], uv * uv, ke_sum);
        }
    }
    float ke_c = 0.5f * ke_sum;
    float div_term = (f_p.z != 0.0f) ? (f_p.z * div_u[gid]) : 0.0f;
    p_bern_out[gid] = (p_baroc[gid] + f_p.y * eta_old[c] + f_p.x * (ke_c - div_term)) * wcf;
}

kernel void ogcm_baro_vsum_edge(
    device const float* u           [[buffer(0)]],   // [nzo, ne]
    device const float* h_e         [[buffer(1)]],   // [nzo, ne]
    device const float* h_col_safe  [[buffer(2)]],   // [ne]
    device const float* ocn_e0f     [[buffer(3)]],   // [ne]
    device float* u_baro_out        [[buffer(4)]],   // [ne]
    constant ulong4& u_dim          [[buffer(5)]],   // [nzo, ne, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint ne = uint(u_dim.y);
    if (gid >= ne) return;
    float oef = ocn_e0f[gid];
    if (oef <= 0.5f) {
        u_baro_out[gid] = 0.0f;
        return;
    }
    float acc = 0.0f;
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * ne + gid;
        acc = fma(u[idx], h_e[idx], acc);
    }
    u_baro_out[gid] = (acc / h_col_safe[gid]) * oef;
}

kernel void ogcm_w_continuity_col(
    device const float* div_hu      [[buffer(0)]],   // [nzo, nc]
    device const float* wet_cf      [[buffer(1)]],   // [nzo, nc]
    device float* w_vel_out         [[buffer(2)]],   // [nzo+1, nc]
    device float* w_up0_out         [[buffer(3)]],   // [nc]
    constant ulong4& u_dim          [[buffer(4)]],   // [nzo, nc, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (gid >= nc || nzo == 0u) return;
    uint c = uint(gid);
    w_vel_out[nzo * nc + c] = 0.0f;
    float acc = 0.0f;
    for (int ki = int(nzo) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        uint idx = k * nc + c;
        float wc = wet_cf[idx];
        acc += (wc > 0.5f) ? div_hu[idx] : 0.0f;
        float w_k = (-acc) * wc;
        if (k > 0u) {
            w_vel_out[idx] = w_k;
        } else {
            w_vel_out[c] = 0.0f;
            w_up0_out[c] = w_k;
        }
    }
}

kernel void ogcm_zstar_h_w_col(
    device const float* h_c         [[buffer(0)]],   // [nzo, nc]
    device const float* scale_old   [[buffer(1)]],   // [nc]
    device const float* scale_new   [[buffer(2)]],   // [nc]
    device const float* deta_dt_eff [[buffer(3)]],   // [nc]
    device const float* frac_below  [[buffer(4)]],   // [nzo-1, nc]
    device const float* wet_int_cf  [[buffer(5)]],   // [nzo-1, nc]
    device const float* w_vel       [[buffer(6)]],   // [nzo+1, nc]
    device float* h_old_out         [[buffer(7)]],   // [nzo, nc]
    device float* h_new_out         [[buffer(8)]],   // [nzo, nc]
    device float* w_star_out        [[buffer(9)]],   // [nzo+1, nc]
    constant ulong4& u_dim          [[buffer(10)]],  // [nzo, nc, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    if (gid >= nc || nzo == 0u) return;
    uint c = uint(gid);
    float so = scale_old[c];
    float sn = scale_new[c];
    float de = deta_dt_eff[c];
    w_star_out[c] = 0.0f;
    w_star_out[nzo * nc + c] = 0.0f;
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        float hc = h_c[idx];
        h_old_out[idx] = hc * so;
        h_new_out[idx] = hc * sn;
        if (k + 1u < nzo) {
            uint wp = (k + 1u) * nc + c;
            w_star_out[wp] = (w_vel[wp] - frac_below[idx] * de) * wet_int_cf[idx];
        }
    }
}

kernel void ocean_bgc_margin_fe_col(
    device const int* wet_c0_idx    [[buffer(0)]],   // [n_wet0]
    device const float* f_margin    [[buffer(1)]],   // [nzo, nc]
    device const float* h_eff       [[buffer(2)]],   // [nzo, nc]
    device const float* wet_cf      [[buffer(3)]],   // [nzo, nc]
    device float* fe_io             [[buffer(4)]],   // [nzo, nc]
    device float* fe_comp_io        [[buffer(5)]],   // [nzo, nc]
    constant ulong4& u_dim          [[buffer(6)]],   // [nzo, nc, n_wet0, 0]
    constant float4& f_p            [[buffer(7)]],   // [fe_sed_surf * dt / sec_day, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]])
{
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint n_wet0 = uint(u_dim.z);
    if (gid >= n_wet0) return;
    uint c = uint(wet_c0_idx[gid]);
    float fac = f_p.x;
    for (uint k = 0u; k < nzo; ++k) {
        uint idx = k * nc + c;
        if (wet_cf[idx] <= 0.5f) {
            fe_io[idx] = 0.0f;
            fe_comp_io[idx] = 0.0f;
            continue;
        }
        float fm = f_margin[idx];
        float fe_v = fe_io[idx];
        float fe_c = fe_comp_io[idx];
        if (fm > 0.0f) {
            float df = (fac / max(h_eff[idx], 1.0f)) * fm;
            float y = df + fe_c;
            float t = fe_v + y;
            bool keep_c = (t >= 1.0e-4f && t <= 10.0f);
            fe_c = keep_c ? ((fabs(fe_v) >= fabs(y)) ? ((fe_v - t) + y) : ((y - t) + fe_v)) : 0.0f;
            fe_v = clamp(t, 1.0e-4f, 10.0f);
        } else {
            bool keep_c = (fe_v >= 1.0e-4f && fe_v <= 10.0f);
            fe_v = clamp(fe_v, 1.0e-4f, 10.0f);
            fe_c = keep_c ? fe_c : 0.0f;
        }
        fe_io[idx] = fe_v;
        fe_comp_io[idx] = fe_c;
    }
}
"""


def run_scvt_reconstruct_winds_metal(
    lib: Any,
    mc: dict[str, Any],
    u_edge: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_1d = u_edge.ndim == 1
    u_2d = u_edge.unsqueeze(0) if is_1d else u_edge
    nz = u_2d.shape[0]
    nc = mc["n_cells"]
    ne = mc["n_edges"]
    u_zonal = torch.empty((nz, nc), dtype=torch.float32, device=u_edge.device)
    v_merid = torch.empty((nz, nc), dtype=torch.float32, device=u_edge.device)
    lib.scvt_reconstruct_winds(
        u_2d.contiguous(),
        mc["eoc"],
        mc["rec_ew"],
        mc["rec_nw"],
        u_zonal,
        v_merid,
        [int(nz), int(nc), int(ne), 0],
        threads=nz * nc,
    )
    if is_1d:
        return u_zonal[0], v_merid[0]
    return u_zonal, v_merid


def run_scvt_project_winds_metal(
    lib: Any,
    mc: dict[str, Any],
    vec_east_cell: torch.Tensor,
    vec_north_cell: torch.Tensor,
) -> torch.Tensor:
    is_1d = vec_east_cell.ndim == 1
    ve_2d = vec_east_cell.unsqueeze(0) if is_1d else vec_east_cell
    vn_2d = vec_north_cell.unsqueeze(0) if is_1d else vec_north_cell
    nz = ve_2d.shape[0]
    nc = mc["n_cells"]
    ne = mc["n_edges"]
    out = torch.empty((nz, ne), dtype=torch.float32, device=vec_east_cell.device)
    lib.scvt_project_winds(
        ve_2d.contiguous(),
        vn_2d.contiguous(),
        mc["c0"],
        mc["c1"],
        mc["east_ne"],
        mc["north_ne"],
        out,
        [int(nz), int(ne), int(nc), 0],
        threads=nz * ne,
    )
    return out[0] if is_1d else out


_SFC_CONST_CACHE: dict[tuple[str, int, tuple[float, ...]], torch.Tensor] = {}
_GAS_CONST_CACHE: dict[tuple[str, int, tuple[float, ...]], torch.Tensor] = {}


def run_surface_albedos_metal(
    lib: Any,
    surf_type_i32: torch.Tensor,
    swe_land: torch.Tensor,
    swe_max: torch.Tensor,
    sigma_topo: torch.Tensor,
    snow_age: torch.Tensor,
    w_liq_top: torch.Tensor,
    h_canopy: torch.Tensor,
    lai: torch.Tensor,
    m_seaice: torch.Tensor,
    swe_seaice: torch.Tensor,
    mu0: torch.Tensor,
    consts: tuple[float, ...],
    chi_leaf: torch.Tensor | None = None,
    bc_snow: torch.Tensor | None = None,
    dust_snow: torch.Tensor | None = None,
    f_crop: torch.Tensor | None = None,
    f_pasture: torch.Tensor | None = None,
    f_pond: torch.Tensor | None = None,
    w_snow_canopy: torch.Tensor | None = None,
    t_seaice: torch.Tensor | None = None,
    f_ice_prog: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
    f_org_top: torch.Tensor | None = None,
    t_soil_top: torch.Tensor | None = None,
) -> torch.Tensor:
    shape = mu0.shape
    M = mu0.numel()
    dev = mu0.device
    if len(consts) < 16:
        consts_eff = tuple(consts) + (2.0e5, 2.0e2)[: max(16 - len(consts), 0)]
    else:
        consts_eff = tuple(consts)
    if len(consts_eff) < 18:
        consts_eff = consts_eff + (consts_eff[7], consts_eff[8])[: max(18 - len(consts_eff), 0)]
    c_key = (dev.type, resolve_device_index(dev), consts_eff)
    c_buf = _SFC_CONST_CACHE.get(c_key)
    if c_buf is None:
        c_buf = torch.tensor(consts_eff, dtype=torch.float32, device=dev)
        _SFC_CONST_CACHE[c_key] = c_buf
    mu_flat = mu0.view(M).contiguous()
    has_chi = 1 if chi_leaf is not None else 0
    has_pond = 1 if f_pond is not None else 0
    has_sn_can = 1 if w_snow_canopy is not None else 0
    has_tsi = 1 if t_seaice is not None else 0
    has_fice_prog = 1 if f_ice_prog is not None else 0
    pond_buf = f_pond.view(M).contiguous() if f_pond is not None else mu_flat
    sn_can_buf = w_snow_canopy.view(M).contiguous() if w_snow_canopy is not None else mu_flat
    tsi_buf = t_seaice.view(M).contiguous() if t_seaice is not None else mu_flat
    fice_prog_buf = f_ice_prog.view(M).contiguous() if f_ice_prog is not None else mu_flat
    chi_buf = chi_leaf.view(M).contiguous() if chi_leaf is not None else mu_flat
    has_imp = 1 if (bc_snow is not None or dust_snow is not None) else 0
    z_imp = torch.zeros_like(mu_flat) if has_imp else mu_flat
    bc_buf = bc_snow.view(M).contiguous() if bc_snow is not None else z_imp
    du_buf = dust_snow.view(M).contiguous() if dust_snow is not None else z_imp
    has_lulcc = 1 if (f_crop is not None or f_pasture is not None) else 0
    z_lu = torch.zeros_like(mu_flat) if has_lulcc else mu_flat
    fc_buf = f_crop.view(M).contiguous() if f_crop is not None else z_lu
    fp_buf = f_pasture.view(M).contiguous() if f_pasture is not None else z_lu
    has_tex = 1 if (soil_sand_top is not None and soil_clay_top is not None) else 0
    has_tgnd = 1 if t_soil_top is not None else 0
    if has_tex:
        assert soil_sand_top is not None and soil_clay_top is not None
        fo0_t = f_org_top.view(M).contiguous() if f_org_top is not None else torch.zeros_like(mu_flat)
        tex_buf = torch.stack([soil_sand_top.view(M).contiguous(), soil_clay_top.view(M).contiguous(), fo0_t], dim=0).contiguous()
    else:
        tex_buf = mu_flat
    tgnd_buf = t_soil_top.view(M).contiguous() if t_soil_top is not None else mu_flat
    out_8 = torch.empty((8, M), dtype=torch.float32, device=dev)
    lib.surface_albedos_col(
        surf_type_i32.view(M).contiguous(),
        swe_land.view(M).contiguous(),
        swe_max.view(M).contiguous(),
        sigma_topo.view(M).contiguous(),
        snow_age.view(M).contiguous(),
        w_liq_top.view(M).contiguous(),
        h_canopy.view(M).contiguous(),
        lai.view(M).contiguous(),
        m_seaice.view(M).contiguous(),
        swe_seaice.view(M).contiguous(),
        mu_flat,
        chi_buf,
        bc_buf,
        du_buf,
        fc_buf,
        fp_buf,
        out_8,
        c_buf,
        [int(M), int(has_chi | (has_pond << 1) | (has_sn_can << 2) | (has_tsi << 3) | (has_fice_prog << 4) | (has_tex << 5) | (has_tgnd << 6)), int(has_imp), int(has_lulcc)],
        pond_buf,
        sn_can_buf,
        tsi_buf,
        fice_prog_buf,
        tex_buf,
        tgnd_buf,
        threads=M,
    )
    return out_8.view((8,) + shape)


def run_surface_transfer_metal(
    lib: Any,
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    theta_v1: torch.Tensor,
    theta_vsfc: torch.Tensor,
    z_ref: torch.Tensor,
    z0m: torch.Tensor,
    z0h: torch.Tensor,
    z0q: torch.Tensor,
    rsl_depth: torch.Tensor | None,
    n_iter: int,
    consts: tuple[float, ...],
) -> torch.Tensor:
    shape = u_1.shape
    M = u_1.numel()
    dev = u_1.device
    out_6 = torch.empty((6, M), dtype=torch.float32, device=dev)
    has_rsl = 1 if rsl_depth is not None else 0
    rsl_buf = rsl_depth.view(M).contiguous() if rsl_depth is not None else u_1.view(M)
    lib.surface_transfer_col(
        u_1.view(M).contiguous(),
        v_1.view(M).contiguous(),
        theta_v1.view(M).contiguous(),
        theta_vsfc.view(M).contiguous(),
        z_ref.view(M).contiguous(),
        z0m.view(M).contiguous(),
        z0h.view(M).contiguous(),
        z0q.view(M).contiguous(),
        rsl_buf,
        out_6,
        [int(M), int(n_iter), has_rsl, 0],
        [float(consts[0]), float(consts[1]), float(consts[2]), float(consts[3])],
        [float(consts[4]), float(consts[5]), 0.0, 0.0],
        threads=M,
    )
    return out_6.view((6,) + shape)


def run_two_leaf_gas_exchange_metal(
    lib: Any,
    i_sun: torch.Tensor,
    i_sh: torch.Tensor,
    l_sun: torch.Tensor,
    l_sh: torch.Tensor,
    sun_frac: torch.Tensor,
    vc25_c3: torch.Tensor,
    jm25_c3: torch.Tensor,
    r25_c3: torch.Tensor,
    vc25_c4: torch.Tensor,
    jm25_c4: torch.Tensor,
    vp25_c4: torch.Tensor,
    r25_c4: torch.Tensor,
    tg_mid: torch.Tensor,
    t_home: torch.Tensor,
    f_c4: torch.Tensor,
    t_sun: torch.Tensor,
    t_sh: torch.Tensor,
    vpd_sun: torch.Tensor,
    vpd_sh: torch.Tensor,
    pres_sfc: torch.Tensor,
    lai_exp: torch.Tensor,
    ws_beta: torch.Tensor,
    gbw_sun: torch.Tensor | None,
    gbw_sh: torch.Tensor | None,
    co2_ppmv: float | torch.Tensor,
    consts: tuple[float, ...],
) -> torch.Tensor:
    shape = lai_exp.shape
    M = lai_exp.numel()
    dev = lai_exp.device
    c_key = (dev.type, resolve_device_index(dev), consts)
    c_buf = _GAS_CONST_CACHE.get(c_key)
    if c_buf is None:
        c_buf = torch.tensor(consts, dtype=torch.float32, device=dev)
        _GAS_CONST_CACHE[c_key] = c_buf
    dummy = lai_exp.view(M)
    flags = 0
    if gbw_sun is not None:
        flags |= 1
        gbw_sun_b = gbw_sun.view(M).contiguous()
    else:
        gbw_sun_b = dummy
    if gbw_sh is not None:
        flags |= 2
        gbw_sh_b = gbw_sh.view(M).contiguous()
    else:
        gbw_sh_b = dummy
    if isinstance(co2_ppmv, torch.Tensor):
        flags |= 4
        co2_b = co2_ppmv.reshape(1).to(device=dev, dtype=torch.float32).contiguous()
        co2_sc = 0.0
    else:
        co2_b = dummy
        co2_sc = float(co2_ppmv)

    out_5 = torch.empty((5, M), dtype=torch.float32, device=dev)
    lib.two_leaf_gas_exchange_col(
        i_sun.view(M).contiguous(),
        i_sh.view(M).contiguous(),
        l_sun.view(M).contiguous(),
        l_sh.view(M).contiguous(),
        sun_frac.view(M).contiguous(),
        vc25_c3.view(M).contiguous(),
        jm25_c3.view(M).contiguous(),
        r25_c3.view(M).contiguous(),
        vc25_c4.view(M).contiguous(),
        jm25_c4.view(M).contiguous(),
        vp25_c4.view(M).contiguous(),
        r25_c4.view(M).contiguous(),
        tg_mid.view(M).contiguous(),
        t_home.view(M).contiguous(),
        f_c4.view(M).contiguous(),
        t_sun.view(M).contiguous(),
        t_sh.view(M).contiguous(),
        vpd_sun.view(M).contiguous(),
        vpd_sh.view(M).contiguous(),
        pres_sfc.view(M).contiguous(),
        lai_exp.view(M).contiguous(),
        ws_beta.view(M).contiguous(),
        gbw_sun_b,
        gbw_sh_b,
        out_5,
        c_buf,
        co2_b,
        [int(M), int(flags), 0, 0],
        [co2_sc, 0.0, 0.0, 0.0],
        threads=M,
    )
    return out_5.view((5,) + shape)


_RAD_CONST_CACHE: dict[tuple[str, int, tuple[float, ...]], torch.Tensor] = {}


def _re_to_nz_m(
    val: torch.Tensor | float,
    nz: int,
    m_cols: int,
    col_shape: tuple[int, ...],
    dev: torch.device,
) -> torch.Tensor:
    """Broadcast scalar, 1D vertical/column, or multi-D effective-radius input to (nz, m_cols)."""
    if not isinstance(val, torch.Tensor):
        return torch.full((nz, m_cols), float(val), dtype=torch.float32, device=dev)
    t = val.to(device=dev, dtype=torch.float32)
    if t.numel() == 1:
        return t.reshape(1, 1).expand(nz, m_cols)
    if t.shape == (nz, *col_shape) or t.numel() == nz * m_cols:
        return t.reshape(nz, m_cols)
    if t.shape == col_shape or t.numel() == m_cols:
        return t.reshape(1, m_cols).expand(nz, m_cols)
    if t.ndim == 1 and t.numel() == nz:
        return t.reshape(nz, 1).expand(nz, m_cols)
    return t.expand(nz, *col_shape).reshape(nz, m_cols)


def run_rad_four_band_metal(
    lib: Any,
    pres_c: torch.Tensor,
    pres_w: torch.Tensor,
    temp_c: torch.Tensor,
    temp_w: torch.Tensor,
    dz_c: torch.Tensor,
    rho_d_c: torch.Tensor,
    qv_c: torch.Tensor,
    qc_c: torch.Tensor,
    qi_c: torch.Tensor,
    t_sfc: torch.Tensor,
    albedo_vis: torch.Tensor,
    albedo_nir: torch.Tensor,
    mu0: torch.Tensor,
    s_toa: torch.Tensor,
    co2_ppmv: float,
    emiss_sfc: float | torch.Tensor,
    re_liq_um: float | torch.Tensor,
    re_ice_um: float | torch.Tensor,
    cloud_sw_inhomog: float,
    albedo_vis_dif: torch.Tensor | None,
    albedo_nir_dif: torch.Tensor | None,
    q_dust_c: torch.Tensor | None,
    o3_vmr_c: torch.Tensor | None,
    o3_lw_coupling: bool,
    consts: tuple[float, ...],
    do_lw: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = pres_c.shape[0]
    col_shape = t_sfc.shape
    M = t_sfc.numel()
    dev = pres_c.device

    rc_key = (dev.type, resolve_device_index(dev), consts)
    rc_buf = _RAD_CONST_CACHE.get(rc_key)
    if rc_buf is None:
        rc_buf = torch.tensor(consts, dtype=torch.float32, device=dev)
        _RAD_CONST_CACHE[rc_key] = rc_buf

    dummy = t_sfc.view(-1)
    dz_2d = dz_c.view(nz, -1).contiguous()

    flags = 0
    if q_dust_c is not None:
        flags |= 1
        dust_buf = q_dust_c.view(nz, M).contiguous()
    else:
        dust_buf = dummy
    if o3_vmr_c is not None:
        flags |= 2
        o3_buf = o3_vmr_c.view(nz, M).contiguous()
    else:
        o3_buf = dummy
    if o3_lw_coupling:
        flags |= 4
    if not do_lw:
        flags |= 64
    if isinstance(emiss_sfc, torch.Tensor):
        flags |= 8
        em_t = emiss_sfc.to(device=dev, dtype=torch.float32)
        emiss_buf = (em_t.reshape(1).expand(M) if em_t.numel() == 1 else em_t.reshape(M)).contiguous()
        emiss_scalar = 0.0
    else:
        emiss_buf = dummy
        emiss_scalar = float(emiss_sfc)

    if isinstance(re_liq_um, torch.Tensor) or isinstance(re_ice_um, torch.Tensor):
        flags |= 128
        rl_3d = _re_to_nz_m(re_liq_um, nz, M, col_shape, dev)
        ri_3d = _re_to_nz_m(re_ice_um, nz, M, col_shape, dev)
        re_2_buf = torch.stack([rl_3d, ri_3d], dim=0).contiguous()
        re_liq_s = 10.0
        re_ice_s = 48.0
    else:
        re_2_buf = dummy
        re_liq_s = float(re_liq_um)
        re_ice_s = float(re_ice_um)

    vis_dif = albedo_vis_dif if albedo_vis_dif is not None else albedo_vis
    nir_dif = albedo_nir_dif if albedo_nir_dif is not None else albedo_nir

    sw_up = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    sw_dn = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    lw_up = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    lw_dn = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    q_rad_3d = torch.empty((3, nz, M), dtype=torch.float32, device=dev)
    sfc_out = torch.empty((5, M), dtype=torch.float32, device=dev)

    lib.rad_four_band_col(
        pres_c.view(nz, M).contiguous(),
        pres_w.view(nz + 1, M).contiguous(),
        temp_c.view(nz, M).contiguous(),
        temp_w.view(nz + 1, M).contiguous(),
        dz_2d,
        rho_d_c.view(nz, M).contiguous(),
        qv_c.view(nz, M).contiguous(),
        qc_c.view(nz, M).contiguous(),
        qi_c.view(nz, M).contiguous(),
        dust_buf,
        o3_buf,
        t_sfc.view(M).contiguous(),
        albedo_vis.view(M).contiguous(),
        albedo_nir.view(M).contiguous(),
        vis_dif.view(M).contiguous(),
        nir_dif.view(M).contiguous(),
        mu0.view(M).contiguous(),
        s_toa.view(M).contiguous(),
        emiss_buf,
        sw_up,
        sw_dn,
        lw_up,
        lw_dn,
        q_rad_3d,
        sfc_out,
        rc_buf,
        [int(nz), int(M), int(dz_2d.shape[1]), int(flags)],
        [float(co2_ppmv), re_liq_s, re_ice_s, float(cloud_sw_inhomog)],
        [emiss_scalar, float(C.CLOUD_LW_INHOMOG_RATIO) * min(max(float(cloud_sw_inhomog), 0.1), 1.0), 0.0, 0.0],
        re_2_buf,
        threads=M,
    )
    return (
        sw_up.view((nz + 1,) + col_shape),
        sw_dn.view((nz + 1,) + col_shape),
        lw_up.view((nz + 1,) + col_shape),
        lw_dn.view((nz + 1,) + col_shape),
        q_rad_3d.view((3, nz) + col_shape),
        sfc_out.view((5,) + col_shape),
    )


def run_rad_ckd_metal(
    lib: Any,
    pres_c: torch.Tensor,
    pres_w: torch.Tensor,
    temp_c: torch.Tensor,
    temp_w: torch.Tensor,
    dz_c: torch.Tensor,
    rho_d_c: torch.Tensor,
    qv_c: torch.Tensor,
    qc_c: torch.Tensor,
    qi_c: torch.Tensor,
    t_sfc: torch.Tensor,
    albedo_vis: torch.Tensor,
    albedo_nir: torch.Tensor,
    mu0: torch.Tensor,
    s_toa: torch.Tensor,
    co2_ppmv: float,
    ch4_ppmv: float,
    n2o_ppmv: float,
    emiss_sfc: float | torch.Tensor,
    re_liq_um: float | torch.Tensor,
    re_ice_um: float | torch.Tensor,
    cloud_sw_inhomog: float,
    albedo_vis_dif: torch.Tensor | None,
    albedo_nir_dif: torch.Tensor | None,
    q_dust_c: torch.Tensor | None,
    o3_vmr_c: torch.Tensor | None,
    o3_lw_coupling: bool,
    ckd_tables: tuple[float, ...],
    do_lw: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = pres_c.shape[0]
    col_shape = t_sfc.shape
    M = t_sfc.numel()
    dev = pres_c.device

    tbl_key = (dev.type, resolve_device_index(dev), ckd_tables)
    tbl_buf = _RAD_CONST_CACHE.get(tbl_key)
    if tbl_buf is None:
        tbl_buf = torch.tensor(ckd_tables, dtype=torch.float32, device=dev)
        _RAD_CONST_CACHE[tbl_key] = tbl_buf

    dummy = t_sfc.view(-1)
    dz_2d = dz_c.view(nz, -1).contiguous()

    flags = 0
    if q_dust_c is not None:
        flags |= 1
        dust_buf = q_dust_c.view(nz, M).contiguous()
    else:
        dust_buf = dummy
    if o3_vmr_c is not None:
        flags |= 2
        o3_buf = o3_vmr_c.view(nz, M).contiguous()
    else:
        o3_buf = dummy
    if o3_lw_coupling:
        flags |= 4
    if not do_lw:
        flags |= 64
    if isinstance(re_liq_um, torch.Tensor):
        flags |= 8
        re_l_buf = _re_to_nz_m(re_liq_um, nz, M, col_shape, dev).contiguous()
        re_l_scalar = 10.0
    else:
        re_l_buf = dummy
        re_l_scalar = float(re_liq_um)
    if isinstance(re_ice_um, torch.Tensor):
        flags |= 16
        re_i_buf = _re_to_nz_m(re_ice_um, nz, M, col_shape, dev).contiguous()
        re_i_scalar = 48.0
    else:
        re_i_buf = dummy
        re_i_scalar = float(re_ice_um)

    vis_dif = albedo_vis_dif if albedo_vis_dif is not None else albedo_vis
    nir_dif = albedo_nir_dif if albedo_nir_dif is not None else albedo_nir
    if isinstance(emiss_sfc, torch.Tensor):
        em_t = emiss_sfc.to(device=dev, dtype=torch.float32)
        emiss_vec = (em_t.reshape(1).expand(M) if em_t.numel() == 1 else em_t.reshape(M)).contiguous()
    else:
        emiss_vec = torch.full((M,), float(emiss_sfc), dtype=torch.float32, device=dev)
    sfc_in = torch.stack(
        [
            t_sfc.view(M),
            albedo_vis.view(M),
            albedo_nir.view(M),
            vis_dif.view(M),
            nir_dif.view(M),
            mu0.view(M),
            s_toa.view(M),
            emiss_vec,
        ],
        dim=0,
    ).contiguous()

    sw_up = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    sw_dn = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    lw_up = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    lw_dn = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
    q_rad_3d = torch.empty((3, nz, M), dtype=torch.float32, device=dev)
    sfc_out = torch.empty((5, M), dtype=torch.float32, device=dev)

    from aoba.autotune import get_tuned_block_size

    gs_rad = get_tuned_block_size("rad_ckd_col", 0, dev)
    if gs_rad > 0:
        t_rad = ((int(M) + gs_rad - 1) // gs_rad) * gs_rad
        rad_launch_kw: dict[str, Any] = {"threads": t_rad, "group_size": gs_rad}
    else:
        rad_launch_kw = {"threads": M}

    lib.rad_ckd_col(
        pres_c.view(nz, M).contiguous(),
        pres_w.view(nz + 1, M).contiguous(),
        temp_c.view(nz, M).contiguous(),
        temp_w.view(nz + 1, M).contiguous(),
        dz_2d,
        rho_d_c.view(nz, M).contiguous(),
        qv_c.view(nz, M).contiguous(),
        qc_c.view(nz, M).contiguous(),
        qi_c.view(nz, M).contiguous(),
        dust_buf,
        o3_buf,
        re_l_buf,
        re_i_buf,
        sfc_in,
        sw_up,
        sw_dn,
        lw_up,
        lw_dn,
        q_rad_3d,
        sfc_out,
        tbl_buf,
        [int(nz), int(M), int(dz_2d.shape[1]), int(flags)],
        [float(co2_ppmv), float(ch4_ppmv), float(n2o_ppmv), float(cloud_sw_inhomog)],
        [re_l_scalar, re_i_scalar, float(C.CLOUD_LW_INHOMOG_RATIO) * min(max(float(cloud_sw_inhomog), 0.1), 1.0), 0.0],
        **rad_launch_kw,
    )
    return (
        sw_up.view((nz + 1,) + col_shape),
        sw_dn.view((nz + 1,) + col_shape),
        lw_up.view((nz + 1,) + col_shape),
        lw_dn.view((nz + 1,) + col_shape),
        q_rad_3d.view((3, nz) + col_shape),
        sfc_out.view((5,) + col_shape),
    )


def run_scvt_fct_advect_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    q_batch: torch.Tensor,
    mass_old: torch.Tensor,
    mass_new: torch.Tensor,
    uh_edge: torch.Tensor,
    omega_z: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Execute batched SCVT Voronoi Zalesak FCT over `[B, nz, N_cells]` in 3 zero-edge-buffer kernels."""
    B, nz, nc = q_batch.shape
    ne = mc["n_edges"]
    dev = q_batch.device

    nb_idx = mc.get("nb_idx")
    if nb_idx is None:
        e_cell = mesh.edges_on_cell
        nb_c0 = mesh.cells_on_edge[e_cell, 0]
        nb_c1 = mesh.cells_on_edge[e_cell, 1]
        cell_id = torch.arange(nc, device=dev).unsqueeze(1)
        raw_nb = torch.where(nb_c0 == cell_id, nb_c1, nb_c0)
        valid_nb = mesh.edge_sign_on_cell != 0.0
        nb_idx = torch.where(valid_nb, raw_nb, cell_id.expand_as(raw_nb)).to(torch.int32).contiguous()
        mc["nb_idx"] = nb_idx

    key = (
        (dev.type, resolve_device_index(dev), nz, nc)
        if dev.type == "mps"
        else (dev.type, resolve_device_index(dev), B, nz, nc)
    )
    ws = _SCVT_FCT_WS_CACHE.get(key)
    if (
        ws is None
        or int(ws.get("max_B", 0)) < B
        or ws.get("r_pm") is None
        or ws["r_pm"].dtype != torch.int32
    ):
        ws = {
            "max_B": B,
            "td_p": torch.empty((nz, nc, 4), device=dev, dtype=torch.float32),
            "az": torch.empty((B, nz + 1, nc), device=dev, dtype=torch.float32),
            "q_td": torch.empty((B, nz, nc), device=dev, dtype=torch.float32),
            "r_pm": torch.empty((B, nz, nc), device=dev, dtype=torch.int32),
        }
        if should_pin_gpu_workspace(dev, nz * nc):
            _cache_put(_SCVT_FCT_WS_CACHE, key, ws)
    az_w = ws["az"][:B]
    q_td_w = ws["q_td"][:B]
    r_pm_w = ws["r_pm"][:B]

    q_c = q_batch.contiguous()
    mo_c = mass_old.contiguous()
    mn_c = mass_new.contiguous()
    uh_c = uh_edge.contiguous()
    om_c = omega_z.contiguous()
    q_out = torch.empty_like(q_c)
    u_dim = [B, nz, nc, ne]
    dt_f = float(dt)

    from aoba.autotune import launch_1d_tuned

    n_c_tiles = (nc + 127) // 128
    t_tp, gs_tp = launch_1d_tuned(nc, "scvt_fct_thomas_prep", 128, dev)
    use_tz8_fct = (1 <= nz <= 64) and (dev.type == "cuda" or os.environ.get("AOBA_FORCE_SCVT_TZ8") == "1")
    if use_tz8_fct:
        t_td, gs_td = ((B * nc + 31) // 32) * 256, 256
    else:
        t_td, gs_td = launch_1d_tuned(B * n_c_tiles * 128, "scvt_fct_cell_td", 128, dev)
    t_br, gs_br = launch_1d_tuned(nz * nc, "scvt_fct_bounds_ratios", 128, dev)
    use_k8_la = (os.environ.get("AOBA_SCVT_FCT_K8", "0") == "1")
    if use_k8_la:
        n_k_grp_la = (nz + 7) // 8
        t_la, gs_la = launch_1d_tuned(n_k_grp_la * nc, "scvt_fct_limit_apply_k8", 128, dev)
    else:
        t_la, gs_la = launch_1d_tuned(nz * nc, "scvt_fct_limit_apply", 128, dev)

    lib.scvt_fct_thomas_prep(
        mn_c, om_c, ws["td_p"], [1, nz, nc, 0], dt_f,
        threads=t_tp, group_size=gs_tp,
    )
    td_kernel = lib.scvt_fct_cell_td_tz8 if use_tz8_fct else (lib.scvt_fct_cell_td if nz <= 64 else lib.scvt_fct_cell_td_128)
    td_kernel(
        mc["eoc"], nb_idx, mc["div_w"], q_c, mo_c, ws["td_p"], uh_c, om_c,
        q_td_w, az_w, u_dim, dt_f,
        threads=t_td, group_size=gs_td,
    )
    lib.scvt_fct_bounds_ratios(
        mc["eoc"], nb_idx, mc["div_w"], q_c, q_td_w, mn_c, uh_c, az_w,
        r_pm_w, u_dim, dt_f,
        threads=t_br, group_size=gs_br,
    )
    la_kernel = lib.scvt_fct_limit_apply_k8 if use_k8_la else lib.scvt_fct_limit_apply
    la_kernel(
        mc["eoc"], nb_idx, mc["div_w"], q_c, q_td_w, mn_c,
        uh_c, az_w, r_pm_w, q_out, u_dim, dt_f,
        threads=t_la, group_size=gs_la,
    )
    return q_out


def run_dust_column_metal(
    lib: Any,
    q_dust: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    z_c: torch.Tensor,
    f_dust_emit: torch.Tensor,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    dt: float,
    v_dep: float,
    v_settle: float,
    alpha_scav: float,
) -> torch.Tensor:
    nz, nc = q_dust.shape
    dz_2d = dz_c.view(nz, -1).contiguous()
    zc_2d = z_c.view(nz, -1).contiguous()
    q_out = torch.empty_like(q_dust)
    lib.dust_column_col(
        q_dust.contiguous(), rho_d.contiguous(), dz_2d, zc_2d,
        f_dust_emit.contiguous(), precip_rate.contiguous(), u_star_cell.contiguous(),
        q_out, [nz, nc, dz_2d.shape[1], zc_2d.shape[1]], [float(dt), float(v_dep), float(v_settle), float(alpha_scav)],
        threads=nc,
    )
    return q_out


def run_oro_gwd_metal(
    lib: Any,
    rho_d: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    theta_m: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    sigma_topo: torch.Tensor,
    slope_topo: torch.Tensor,
    aniso_topo: torch.Tensor,
    angle_topo: torch.Tensor,
    dt: float,
    gravity: float,
    g_wave: float,
    cd_block: float,
    hn_crit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz, nc = rho_d.shape
    dz_2d = dz_c.view(nz, -1).contiguous()
    zc_2d = z_rel_c.view(nz, -1).contiguous()
    du_out = torch.empty_like(u_cell)
    dv_out = torch.empty_like(v_cell)
    lib.oro_gwd_col(
        rho_d.contiguous(), u_cell.contiguous(), v_cell.contiguous(),
        theta_m.contiguous(), zc_2d, dz_2d,
        sigma_topo.contiguous(), slope_topo.contiguous(),
        aniso_topo.contiguous(), angle_topo.contiguous(),
        du_out, dv_out, [nz, nc, dz_2d.shape[1], zc_2d.shape[1]],
        [float(dt), float(gravity), float(g_wave), float(cd_block)],
        float(hn_crit),
        threads=nc,
    )
    return du_out, dv_out


def run_ngwd_propagate_metal(
    lib: Any,
    u_proj_b: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    n_int: torch.Tensor,
    tau_launch_b: torch.Tensor,
    u_src_b: torch.Tensor,
    k_launch_b: torch.Tensor,
    effgw_b: torch.Tensor,
    c_bins: torch.Tensor,
    k_h: float,
    dt: float,
    tend_max: float,
) -> torch.Tensor:
    n_axes, nz, nc = u_proj_b.shape
    n_bins = c_bins.numel()
    du_out = torch.empty_like(u_proj_b)
    lib.ngwd_propagate_col(
        u_proj_b.contiguous(), rho_d.contiguous(), dz_c.contiguous(), n_int.contiguous(),
        tau_launch_b.contiguous(), u_src_b.contiguous(),
        k_launch_b.to(torch.int32).contiguous(),
        effgw_b.contiguous(), c_bins.contiguous(),
        du_out, [n_axes, nz, nc, n_bins],
        [float(k_h), float(dt), float(tend_max), 0.0],
        threads=n_axes * nc,
    )
    return du_out


_EVP_WS_CACHE: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_BT_WS_CACHE: dict[tuple[str, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def run_natural_aerosol_4sp_metal(
    lib: Any,
    q_in: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    emis_4: torch.Tensor,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    v_settle_4: tuple[float, float, float, float],
    v_dry_4: tuple[float, float, float, float],
    alpha_wet_4: tuple[float, float, float, float],
    mee_4: tuple[float, float, float, float],
    dt: float,
    plume_top_m: torch.Tensor | None = None,
    fire_oc_frac: torch.Tensor | None = None,
    rh_3d: torch.Tensor | None = None,
    hygro_gamma_4: tuple[float, float, float, float] = (0.52, 0.40, 0.0, 0.20),
    hygro_max_4: tuple[float, float, float, float] = (4.5, 3.2, 1.0, 1.9),
) -> tuple[torch.Tensor, torch.Tensor]:
    n_sp, nz, nc = q_in.shape
    dz_2d = dz_c.view(nz, -1).contiguous()
    q_out = torch.empty_like(q_in)
    aod_out = torch.empty((n_sp, nc), dtype=q_in.dtype, device=q_in.device)
    plume_buf = plume_top_m.contiguous() if plume_top_m is not None else torch.zeros(nc, dtype=q_in.dtype, device=q_in.device)
    if fire_oc_frac is not None and fire_oc_frac.ndim == 2 and fire_oc_frac.shape[0] >= 3:
        foc_buf = fire_oc_frac[:3].contiguous()
    elif fire_oc_frac is not None and fire_oc_frac.ndim == 2 and fire_oc_frac.shape[0] >= 2:
        foc_buf = torch.cat([fire_oc_frac[:2], torch.full((1, nc), 0.5, dtype=q_in.dtype, device=q_in.device)], dim=0).contiguous()
    elif fire_oc_frac is not None:
        foc_1d = fire_oc_frac.reshape(nc).contiguous()
        foc_buf = torch.stack([torch.ones_like(foc_1d), foc_1d, torch.full_like(foc_1d, 0.5)], dim=0)
    else:
        foc_buf = torch.stack([
            torch.ones(nc, dtype=q_in.dtype, device=q_in.device),
            torch.zeros(nc, dtype=q_in.dtype, device=q_in.device),
            torch.full((nc,), 0.5, dtype=q_in.dtype, device=q_in.device),
        ], dim=0)
    has_rh = 1.0 if rh_3d is not None else 0.0
    rh_buf = rh_3d.contiguous() if rh_3d is not None else torch.zeros(1, dtype=q_in.dtype, device=q_in.device)
    lib.natural_aerosol_4sp_col(
        q_in.contiguous(),
        rho_d.contiguous(),
        dz_2d,
        emis_4.contiguous(),
        precip_rate.contiguous(),
        u_star_cell.contiguous(),
        plume_buf,
        foc_buf,
        rh_buf,
        q_out,
        aod_out,
        [n_sp, nz, nc, dz_2d.shape[1]],
        [float(x) for x in v_settle_4],
        [float(x) for x in v_dry_4],
        [float(x) for x in alpha_wet_4],
        [float(x) for x in mee_4],
        [float(x) for x in hygro_gamma_4],
        [float(x) for x in hygro_max_4],
        [float(dt), has_rh, 0.0, 0.0],
        threads=n_sp * nc,
    )
    return q_out, aod_out


def run_seaice_itd_sync_metal(
    lib: Any,
    a_cat: torch.Tensor,
    v_cat: torch.Tensor,
    m_target: torch.Tensor,
    m_prev: torch.Tensor,
    is_ocn_f: torch.Tensor,
    inv_rho_seaice: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_cat, nc = a_cat.shape
    a_out = torch.empty_like(a_cat)
    v_out = torch.empty_like(v_cat)
    lib.seaice_itd_sync_col(
        a_cat.contiguous(),
        v_cat.contiguous(),
        m_target.contiguous(),
        m_prev.contiguous(),
        is_ocn_f.contiguous(),
        a_out,
        v_out,
        [n_cat, nc, 0, 0],
        [float(inv_rho_seaice), 0.0, 0.0, 0.0],
        threads=nc,
    )
    return a_out, v_out


_OCN_CELL_IDX_CACHE: dict[tuple, tuple[torch.Tensor, int]] = {}
_OCN_EDGE_IDX_CACHE: dict[tuple, tuple[torch.Tensor, int]] = {}


def _get_ocn_cell_idx(is_ocn_f: torch.Tensor) -> tuple[torch.Tensor, int]:
    dev = is_ocn_f.device
    m_c = is_ocn_f.contiguous()
    key = (dev.type, resolve_device_index(dev), int(m_c.numel()), int(m_c.data_ptr()), int(getattr(m_c, "_version", 0)))
    hit = _OCN_CELL_IDX_CACHE.get(key)
    if hit is None:
        idx = torch.nonzero(m_c > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        hit = (idx, int(idx.numel()))
        _cache_put(_OCN_CELL_IDX_CACHE, key, hit)
    return hit


def _get_ocn_edge_idx(ocn_e0f: torch.Tensor) -> tuple[torch.Tensor, int]:
    dev = ocn_e0f.device
    m_c = ocn_e0f.contiguous()
    key = (dev.type, resolve_device_index(dev), int(m_c.numel()), int(m_c.data_ptr()), int(getattr(m_c, "_version", 0)))
    hit = _OCN_EDGE_IDX_CACHE.get(key)
    if hit is None:
        idx = torch.nonzero(m_c > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        hit = (idx, int(idx.numel()))
        _cache_put(_OCN_EDGE_IDX_CACHE, key, hit)
    return hit


def run_seaice_evp_subcycle_metal(
    lib: Any,
    u_ice_e: torch.Tensor,
    sigma_1: torch.Tensor,
    sigma_2: torch.Tensor,
    sigma_12: torch.Tensor,
    sigma_s: torch.Tensor,
    p_strength: torch.Tensor,
    m_ice_e: torch.Tensor,
    a_ice_e: torch.Tensor,
    tau_air_e: torch.Tensor,
    u_ocn_e: torch.Tensor,
    grad_eta_e: torch.Tensor,
    cor_w: torch.Tensor,
    ep_idx_i32: torch.Tensor,
    c0_i32: torch.Tensor,
    c1_i32: torch.Tensor,
    eoc_i32: torch.Tensor,
    w11: torch.Tensor,
    w22: torch.Tensor,
    w12: torch.Tensor,
    dw_c0: torch.Tensor,
    dw_c1: torch.Tensor,
    has_ice_e: torch.Tensor,
    is_ocn_f: torch.Tensor,
    alpha_e: float,
    inv_1pa: float,
    e2_inv: float,
    delta_min: float,
    dt_e: float,
    u_cap: float,
    rho_sw_cw: float,
    gravity: float,
    n_sub: int,
    pre_compact: tuple[torch.Tensor, int, torch.Tensor, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = u_ice_e.device
    nc = sigma_1.shape[0]
    ne = u_ice_e.shape[0]
    max_eoc = eoc_i32.shape[1]
    max_tr = ep_idx_i32.shape[1]

    u_cur = (u_ice_e * has_ice_e).contiguous()
    is_ocn_c = is_ocn_f.contiguous()
    s1 = (sigma_1 * is_ocn_c).contiguous()
    s2 = (sigma_2 * is_ocn_c).contiguous()
    s12 = (sigma_12 * is_ocn_c).contiguous()
    ss = (sigma_s * is_ocn_c).contiguous()

    p_str_c = p_strength.contiguous()
    hi_c = has_ice_e.contiguous()
    w11_c = w11.contiguous()
    w22_c = w22.contiguous()
    w12_c = w12.contiguous()
    dw0_c = dw_c0.contiguous()
    dw1_c = dw_c1.contiguous()
    m_e_c = m_ice_e.contiguous()
    a_e_c = a_ice_e.contiguous()
    tau_c = tau_air_e.contiguous()
    uo_c = u_ocn_e.contiguous()
    geta_c = grad_eta_e.contiguous()
    cor_c = cor_w.contiguous()

    raw_capturing = (dev.type == "cuda") and torch.cuda.is_current_stream_capturing()
    in_cg_mode = is_in_cuda_graph_capture_or_prep(dev)
    evp_e_key = (
        dev.type,
        resolve_device_index(dev),
        ne,
        int(is_ocn_c.data_ptr()),
        int(getattr(is_ocn_c, "_version", 0)),
        int(c0_i32.data_ptr()),
    )
    if (dev.type == "cuda") and (not raw_capturing):
        _get_ocn_cell_idx(is_ocn_c)
        if _OCN_EDGE_IDX_CACHE.get(evp_e_key) is None:
            evp_e_mask = (is_ocn_c.index_select(0, c0_i32.long()) > 0.5) & (is_ocn_c.index_select(0, c1_i32.long()) > 0.5)
            evp_e_idx = torch.nonzero(evp_e_mask, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
            _cache_put(_OCN_EDGE_IDX_CACHE, evp_e_key, (evp_e_idx, int(evp_e_idx.numel())))

    if not in_cg_mode:
        # Active sea-ice domain compaction: cells with ice strength or residual stress, edges with ice.
        # Mathematically bit-identical because `p_strength` and `has_ice_e` are invariant across EVP subcycles.
        act_c_mask = (is_ocn_c > 0.5) & ((p_str_c > 0.0) | (s1 != 0.0) | (s2 != 0.0) | (s12 != 0.0))
        ss = torch.where(act_c_mask, ss, torch.zeros_like(ss)).contiguous()
        if pre_compact is not None:
            ocn_c_idx, n_ocn_c, ocn_e_idx, n_ocn_e = pre_compact
        else:
            ocn_c_idx = torch.nonzero(act_c_mask, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
            n_ocn_c = int(ocn_c_idx.numel())
            ocn_e_idx = torch.nonzero(hi_c > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
            n_ocn_e = int(ocn_e_idx.numel())
        if n_ocn_c == 0 and n_ocn_e == 0:
            return u_cur, s1, s2, s12, ss
    else:
        ocn_c_idx, n_ocn_c = _get_ocn_cell_idx(is_ocn_c)
        evp_e_hit = _OCN_EDGE_IDX_CACHE.get(evp_e_key)
        if evp_e_hit is None:
            evp_e_mask = (is_ocn_c.index_select(0, c0_i32.long()) > 0.5) & (is_ocn_c.index_select(0, c1_i32.long()) > 0.5)
            evp_e_idx = torch.nonzero(evp_e_mask, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
            evp_e_hit = (evp_e_idx, int(evp_e_idx.numel()))
            _cache_put(_OCN_EDGE_IDX_CACHE, evp_e_key, evp_e_hit)
        ocn_e_idx, n_ocn_e = evp_e_hit

    key = (dev.type, resolve_device_index(dev), ne)
    ws = _EVP_WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.zeros(ne, dtype=u_cur.dtype, device=dev),
            torch.zeros(ne, dtype=u_cur.dtype, device=dev),
        )
        _cache_put(_EVP_WS_CACHE, key, ws)
    u_half, f_ext = ws
    # Ensure inactive edges read 0.0f from u_half in TRiSK Coriolis gathers (`cudaMemsetAsync` is stream-capturable)
    u_half.zero_()

    from aoba.autotune import launch_1d_tuned

    u_cell_dim = [n_ocn_c, max_eoc, 0, 0]
    f_cell_p = [float(alpha_e), float(inv_1pa), float(e2_inv), float(delta_min)]
    u_edge_dim = [n_ocn_e, max_tr, 0, 0]
    f_s1_p = [float(dt_e), float(u_cap), float(rho_sw_cw), float(gravity)]
    f_s2_p = [float(dt_e), float(u_cap), float(rho_sw_cw), 0.0]

    tc_t, tc_gs = launch_1d_tuned(max(n_ocn_c, 1), "seaice_evp_stress_cell", 256, dev)
    te_t, te_gs = launch_1d_tuned(max(n_ocn_e, 1), "seaice_evp_vel_s1_edge", 256, dev)

    evp_loop_fn = getattr(lib, "seaice_evp_subcycle_loop", None) if dev.type == "cuda" else None
    if evp_loop_fn is not None:
        evp_loop_fn(
            ocn_c_idx, ocn_e_idx,
            u_cur, p_str_c, eoc_i32, w11_c, w22_c, w12_c, s1, s2, s12, ss,
            m_e_c, a_e_c, tau_c, uo_c, geta_c, hi_c, dw0_c, dw1_c,
            c0_i32, c1_i32, ep_idx_i32, cor_c, u_half, f_ext,
            u_cell_dim, f_cell_p, u_edge_dim, f_s1_p, f_s2_p,
            int(n_sub), int(n_ocn_c), int(n_ocn_e),
            int(tc_t[0] if isinstance(tc_t, (tuple, list)) else tc_t), int(tc_gs),
            int(te_t[0] if isinstance(te_t, (tuple, list)) else te_t), int(te_gs),
        )
        return u_cur, s1, s2, s12, ss

    k_stress = lib.seaice_evp_stress_cell
    k_s1 = lib.seaice_evp_vel_s1_edge
    k_s2 = lib.seaice_evp_vel_s2_edge
    for _ in range(n_sub):
        if n_ocn_c > 0:
            k_stress(
                ocn_c_idx, u_cur, p_str_c, eoc_i32, w11_c, w22_c, w12_c,
                s1, s2, s12, ss, u_cell_dim, f_cell_p, threads=tc_t, group_size=tc_gs,
            )
        if n_ocn_e > 0:
            k_s1(
                ocn_e_idx, u_cur, s1, s2, s12, m_e_c, a_e_c, tau_c, uo_c, geta_c, hi_c,
                dw0_c, dw1_c, c0_i32, c1_i32, ep_idx_i32, cor_c, u_half, f_ext,
                u_edge_dim, f_s1_p, threads=te_t, group_size=te_gs,
            )
            k_s2(
                ocn_e_idx, u_cur, u_half, f_ext, m_e_c, a_e_c, uo_c, hi_c,
                ep_idx_i32, cor_c, u_edge_dim, f_s2_p, threads=te_t, group_size=te_gs,
            )
    return u_cur, s1, s2, s12, ss


def run_ogcm_barotropic_rk3_metal(
    lib: Any,
    u_bt_init: torch.Tensor,
    eta_init: torch.Tensor,
    f_baro: torch.Tensor,
    g_inv_dc: torch.Tensor,
    h_col_e: torch.Tensor,
    ocn_e0f: torch.Tensor,
    is_ocn_f: torch.Tensor,
    c0_i32: torch.Tensor,
    c1_i32: torch.Tensor,
    eoc_i32: torch.Tensor,
    div_w: torch.Tensor,
    n_bt: int,
    dt_bt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = u_bt_init.device
    ne = u_bt_init.shape[0]
    nc = eta_init.shape[0]
    max_eoc = eoc_i32.shape[1]

    oe = ocn_e0f.contiguous()
    io = is_ocn_f.contiguous()
    ocn_e_idx, n_ocn_e = _get_ocn_edge_idx(oe)
    ocn_c_idx, n_ocn_c = _get_ocn_cell_idx(io)

    key = (dev.type, resolve_device_index(dev), ne, nc)
    ws = _BT_WS_CACHE.get(key)
    if ws is None or len(ws) != 6:
        ws = (
            torch.zeros(ne, dtype=u_bt_init.dtype, device=dev),
            torch.zeros(ne, dtype=u_bt_init.dtype, device=dev),
            torch.zeros(ne, dtype=u_bt_init.dtype, device=dev),
            torch.zeros(nc, dtype=eta_init.dtype, device=dev),
            torch.zeros(nc, dtype=eta_init.dtype, device=dev),
            torch.zeros(nc, dtype=eta_init.dtype, device=dev),
        )
        _cache_put(_BT_WS_CACHE, key, ws)
    u_bt_a, u_bt_b, flux_bt, eta_a, eta_b, eta_fb = ws
    f_b = f_baro.contiguous()
    g_i = g_inv_dc.contiguous()
    hc_e = h_col_e.contiguous()
    dw = div_w.contiguous()

    u_bt_a.copy_(u_bt_init * oe)
    eta_a.copy_(eta_init * io)
    u_bt_b.zero_()
    flux_bt.copy_(hc_e * u_bt_a)
    eta_b.zero_()
    eta_fb.zero_()
    u_bt_acc = torch.zeros_like(u_bt_a)

    if n_ocn_e == 0 or n_ocn_c == 0:
        return u_bt_a.clone(), u_bt_acc

    u_cell_dim = [n_ocn_c, max_eoc, 0, 0]
    u_vel_acc = [n_ocn_e, 1, 0, 0]

    dt_total = max(float(n_bt) * float(dt_bt), 1.0)
    r_bt_pert = 1.0 / dt_total
    dt_f = float(dt_bt)
    gamma_fb = 0.10
    p_eta = [dt_f, gamma_fb, 0.0, 0.0]
    p_vel = [dt_f, 1.0 / (1.0 + dt_f * r_bt_pert), 0.0, 0.0]

    from aoba.autotune import launch_1d_tuned

    u_cur, u_nxt = u_bt_a, u_bt_b
    eta_cur, eta_nxt = eta_a, eta_b
    te256, gse = launch_1d_tuned(n_ocn_e, "ogcm_bt_vel_edge", 256, dev)
    tc256, gsc = launch_1d_tuned(n_ocn_c, "ogcm_bt_eta_cell", 256, dev)
    bt_loop_fn = getattr(lib, "ogcm_bt_subcycle_loop", None) if dev.type == "cuda" else None
    if bt_loop_fn is not None:
        final_bank = bt_loop_fn(
            ocn_c_idx, ocn_e_idx,
            eta_a, eta_b, eta_fb, u_bt_a, u_bt_b, flux_bt, u_bt_acc,
            eoc_i32, dw, f_b, g_i, hc_e, c0_i32, c1_i32,
            u_cell_dim, p_eta, u_vel_acc, p_vel,
            int(n_bt),
            int(tc256[0] if isinstance(tc256, (tuple, list)) else tc256), int(gsc),
            int(te256[0] if isinstance(te256, (tuple, list)) else te256), int(gse),
        )
        u_cur = u_bt_b if int(final_bank) == 1 else u_bt_a
        return u_cur.clone(), u_bt_acc * (1.0 / float(n_bt))

    k_eta = lib.ogcm_bt_eta_cell
    k_vel = lib.ogcm_bt_vel_edge
    for _ in range(n_bt):
        # Generalized Forward-Backward (2 launches/substep): eta^{m+1} + eta_fb -> u^{m+1} + flux_bt + u_bt_acc
        k_eta(ocn_c_idx, eta_cur, flux_bt, eoc_i32, dw, eta_nxt, eta_fb, u_cell_dim, p_eta, threads=tc256, group_size=gsc)
        k_vel(ocn_e_idx, u_cur, eta_fb, f_b, g_i, hc_e, c0_i32, c1_i32, u_nxt, flux_bt, u_bt_acc, u_vel_acc, p_vel, threads=te256, group_size=gse)
        u_cur, u_nxt = u_nxt, u_cur
        eta_cur, eta_nxt = eta_nxt, eta_cur

    return u_cur.clone(), u_bt_acc * (1.0 / float(n_bt))


def _launch_1d_256(n: int) -> tuple[int, int]:
    """Return padded 1D `(threads, group_size)` aligned to 256-thread workgroups."""
    return ((int(n) + 255) // 256) * 256, 256


def _launch_1d_128(n: int) -> tuple[int, int]:
    """Return padded 1D `(threads, group_size)` aligned to 128-thread workgroups for heavy column kernels."""
    return ((int(n) + 127) // 128) * 128, 128


_OGCM_FCT_WS_CACHE: dict[tuple, dict[str, Any]] = {}
_OGCM_FCT_TOPO_CACHE: dict[tuple, dict[str, Any]] = {}
_OGCM_DC_MIN_CACHE: dict[tuple, float] = {}


def resolve_ogcm_fct_dt_max(
    dc_min_m: float,
    kappa_redi: float,
    u_max_cap: float = 3.0,
) -> float:
    """Return scale-aware max stable timestep [s] for 3D ocean FCT+z*+Redi subcycling."""
    dc_s = max(float(dc_min_m), 100.0)
    dt_adv = 0.55 * dc_s / max(float(u_max_cap), 0.1)
    dt_redi = (0.12 * dc_s * dc_s / (1.85 * float(kappa_redi))) if float(kappa_redi) > 0.0 else 1.0e9
    return max(min(dt_adv, dt_redi), 60.0)


def _get_ogcm_dc_min_m(inv_dc_edge: torch.Tensor) -> float:
    dev = inv_dc_edge.device
    key = (dev.type, resolve_device_index(dev), int(inv_dc_edge.data_ptr()), int(inv_dc_edge.numel()))
    hit = _OGCM_DC_MIN_CACHE.get(key)
    if hit is None:
        inv_max = max(float(inv_dc_edge.detach().amax().item()), 1.0e-12)
        hit = 1.0 / inv_max
        _cache_put(_OGCM_DC_MIN_CACHE, key, hit)
    return hit


def run_ogcm_fct_zstar_metal(
    lib: Any,
    q: torch.Tensor,
    q_comp: torch.Tensor,
    f_nl_q: torch.Tensor | None,
    h_u_edge: torch.Tensor,
    sx_int: torch.Tensor,
    w_star: torch.Tensor,
    h_e: torch.Tensor,
    h_old_z: torch.Tensor,
    h_new_z: torch.Tensor,
    dz_c_int: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
    wet_int_ef: torch.Tensor,
    c0_i32: torch.Tensor,
    c1_i32: torch.Tensor,
    eoc_i32: torch.Tensor,
    div_w: torch.Tensor,
    w_vor_edge: torch.Tensor,
    active_w: torch.Tensor,
    q_ref: torch.Tensor,
    dt: float,
    kappa_redi: float,
    enable_full_redi: bool,
    in_place: bool = False,
    max_batch: int | None = None,
    kahan_map: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute batched `[B, nzo, nc]` OGCM Zalesak FCT + z* + Redi + Kahan on GPU (Metal/CUDA)."""
    dt_f_tot = float(dt)
    dc_min_m = _get_ogcm_dc_min_m(inv_dc_edge)
    dt_max = resolve_ogcm_fct_dt_max(dc_min_m, kappa_redi)
    n_sub = max(1, int(math.ceil(abs(dt_f_tot) / dt_max))) if dt_max > 0.0 else 1
    if n_sub > 1:
        dt_sub = dt_f_tot / float(n_sub)
        dh_tot = h_new_z - h_old_z
        inv_n = 1.0 / float(n_sub)
        q_cur = q
        qc_cur = q_comp
        for s_i in range(n_sub):
            h0_s = h_old_z if s_i == 0 else (h_old_z + (float(s_i) * inv_n) * dh_tot)
            h1_s = h_new_z if (s_i == n_sub - 1) else (h_old_z + (float(s_i + 1) * inv_n) * dh_tot)
            q_cur, qc_cur = run_ogcm_fct_zstar_metal(
                lib,
                q=q_cur,
                q_comp=qc_cur,
                f_nl_q=f_nl_q,
                h_u_edge=h_u_edge,
                sx_int=sx_int,
                w_star=w_star,
                h_e=h_e,
                h_old_z=h0_s,
                h_new_z=h1_s,
                dz_c_int=dz_c_int,
                inv_dc_edge=inv_dc_edge,
                wet_cf=wet_cf,
                wet_ef=wet_ef,
                wet_int_cf=wet_int_cf,
                wet_int_ef=wet_int_ef,
                c0_i32=c0_i32,
                c1_i32=c1_i32,
                eoc_i32=eoc_i32,
                div_w=div_w,
                w_vor_edge=w_vor_edge,
                active_w=active_w,
                q_ref=q_ref,
                dt=dt_sub,
                kappa_redi=kappa_redi,
                enable_full_redi=enable_full_redi,
                in_place=(in_place or s_i > 0),
                max_batch=max_batch,
                kahan_map=kahan_map,
            )
        return q_cur, qc_cur
    B, nzo, nc = q.shape
    ne = int(h_u_edge.shape[-1])
    dev = q.device
    dtype = q.dtype

    # Slice along batch dimension B at ocean_glevel >= 7 so FCT edge workspaces fit L2/SLC (~0.9 GB at B=2).
    _chunk_thresh = B > 2 and (B * nzo * ne > 60_000_000)
    if (B > 1 and max_batch is not None and B > max_batch) or _chunk_thresh:
        b_step = int(max_batch) if (max_batch is not None and max_batch >= 1) else 2
        if _chunk_thresh and b_step > 2:
            b_step = 2
        qr_numel = int(q_ref.numel())
        outs_q: list[torch.Tensor] = []
        outs_qc: list[torch.Tensor] = []
        can_in_place = bool(in_place and q.is_contiguous() and q_comp.is_contiguous())
        if int(kahan_map) != 0 and not can_in_place:
            q_comp = q_comp.clone()
            q = q.clone()
            can_in_place = True
        for b0 in range(0, B, b_step):
            b1 = min(b0 + b_step, B)
            if qr_numel == B * nzo * nc:
                qref_b = q_ref.reshape(B, nzo, nc)[b0:b1]
            elif qr_numel == B:
                qref_b = q_ref.reshape(B)[b0:b1]
            else:
                qref_b = q_ref
            if int(kahan_map) == 0:
                qcb_in = q_comp[b0:b1]
                kmap_b = 0
            else:
                qcb_in = q_comp
                kmap_b = 0
                for j, bj in enumerate(range(b0, b1)):
                    nib_b = (int(kahan_map) >> (4 * bj)) & 0xF
                    kmap_b |= nib_b << (4 * j)
            qb_out, qcb_out = run_ogcm_fct_zstar_metal(
                lib,
                q=q[b0:b1],
                q_comp=qcb_in,
                f_nl_q=(f_nl_q[b0:b1] if f_nl_q is not None else None),
                h_u_edge=h_u_edge,
                sx_int=sx_int,
                w_star=w_star,
                h_e=h_e,
                h_old_z=h_old_z,
                h_new_z=h_new_z,
                dz_c_int=dz_c_int,
                inv_dc_edge=inv_dc_edge,
                wet_cf=wet_cf,
                wet_ef=wet_ef,
                wet_int_cf=wet_int_cf,
                wet_int_ef=wet_int_ef,
                c0_i32=c0_i32,
                c1_i32=c1_i32,
                eoc_i32=eoc_i32,
                div_w=div_w,
                w_vor_edge=w_vor_edge,
                active_w=active_w,
                q_ref=qref_b,
                dt=dt,
                kappa_redi=kappa_redi,
                enable_full_redi=enable_full_redi,
                in_place=can_in_place,
                max_batch=max_batch,
                kahan_map=kmap_b,
            )
            if not can_in_place:
                outs_q.append(qb_out)
                outs_qc.append(qcb_out)
        if can_in_place:
            return q, q_comp
        return torch.cat(outs_q, dim=0), torch.cat(outs_qc, dim=0)

    # Cache static wet-cell/surface-wet-edge index lists and [nc, 6] neighbor cell IDs per mesh/mask
    wcf_c = wet_cf.contiguous()
    wef_c = wet_ef.contiguous()
    tkey = (
        dev.type, resolve_device_index(dev), nzo, nc, ne,
        wcf_c.data_ptr(), getattr(wcf_c, "_version", 0),
        wef_c.data_ptr(), getattr(wef_c, "_version", 0),
        eoc_i32.data_ptr(), c0_i32.data_ptr(),
    )
    topo = _OGCM_FCT_TOPO_CACHE.get(tkey)
    if topo is None:
        wcf_b = wcf_c > 0.5
        wet_c_idx = torch.nonzero(wcf_b.reshape(-1), as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        col_any_wet = wcf_b.any(dim=0)
        wet_c0_idx = torch.nonzero(col_any_wet, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        if int(wet_c0_idx.numel()) > 0:
            w_sub = wcf_b[:, wet_c0_idx.to(torch.long)]
            k_bot_c = ((nzo - 1) - torch.argmax(w_sub.flip(0).to(torch.int32), dim=0)).to(torch.int32).contiguous()
        else:
            k_bot_c = torch.empty((0,), device=dev, dtype=torch.int32)
        wet_e0_idx = torch.nonzero(wef_c[0] > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        eoc_l = eoc_i32.to(torch.long)
        c0_e = c0_i32.to(torch.long)[eoc_l]
        c1_e = c1_i32.to(torch.long)[eoc_l]
        c_self = torch.arange(nc, device=dev, dtype=torch.long).unsqueeze(1)
        nb_c = torch.where(c0_e == c_self, c1_e, c0_e).to(torch.int32).contiguous()
        topo = {
            "wet_c_idx": wet_c_idx,
            "n_wet_c": int(wet_c_idx.numel()),
            "wet_c0_idx": wet_c0_idx,
            "k_bot_c": k_bot_c,
            "n_wet_c0": int(wet_c0_idx.numel()),
            "wet_e0_idx": wet_e0_idx,
            "n_wet_e0": int(wet_e0_idx.numel()),
            "nb_c": nb_c,
        }
        _cache_put(_OGCM_FCT_TOPO_CACHE, tkey, topo)
    wet_c_idx = topo["wet_c_idx"]
    n_wet_c = topo["n_wet_c"]
    wet_c0_idx = topo["wet_c0_idx"]
    k_bot_c = topo["k_bot_c"]
    n_wet_c0 = topo["n_wet_c0"]
    wet_e0_idx = topo["wet_e0_idx"]
    n_wet_e0 = topo["n_wet_e0"]
    nb_c = topo["nb_c"]

    key = (dev.type, resolve_device_index(dev), B, nzo, nc, ne, dtype)
    ws = _OGCM_FCT_WS_CACHE.get(key)
    if ws is None:
        ws = {
            "f_dif": torch.empty((B, nzo, ne), device=dev, dtype=dtype),
            "s_dqdx_ew": torch.zeros((B, max(nzo - 1, 1), ne), device=dev, dtype=dtype),
            "qp_td2": torch.empty((B, nzo, nc, 2), device=dev, dtype=dtype),
            "r_pm2": torch.empty((B, nzo, nc), device=dev, dtype=torch.int32),
            "qp": torch.zeros((B, nzo, nc), device=dev, dtype=dtype),
            "topo_key": tkey,
        }
        if should_pin_gpu_workspace(dev, B * nzo * nc):
            _cache_put(_OGCM_FCT_WS_CACHE, key, ws)
    elif ws["topo_key"] != tkey:
        # Mask changed (e.g. different test case with same shape): re-zero dry s_dqdx_ew / qp once
        ws["s_dqdx_ew"].zero_()
        ws["qp"].zero_()
        ws["topo_key"] = tkey

    f_dif = ws["f_dif"]
    s_dqdx_ew = ws["s_dqdx_ew"]
    qp_td2 = ws["qp_td2"]
    r_pm2 = ws["r_pm2"]
    qp = ws["qp"]

    q_c = q.contiguous()
    qc_c = q_comp.contiguous()
    q_out = q_c if in_place else q_c.clone()
    q_comp_out = qc_c if in_place else qc_c.clone()
    if n_wet_c == 0 or n_wet_c0 == 0:
        return q_out, q_comp_out

    qr_flat = q_ref.reshape(-1).contiguous()
    qr_n = int(qr_flat.numel())
    qr_mode = 2 if qr_n == B * nzo * nc else (1 if qr_n == B else 0)
    t_prep, gs_prep = _launch_1d_256(B * n_wet_c)
    lib.ogcm_fct_prep_qp(
        q_c, qr_flat, wet_c_idx, qp,
        [B, nzo, nc, qr_mode], [n_wet_c, 0, 0, 0],
        threads=t_prep, group_size=gs_prep,
    )
    if f_nl_q is None:
        skip_nl = 1
        if "dummy_fnl" not in ws:
            ws["dummy_fnl"] = torch.zeros(1, device=dev, dtype=dtype)
        fnl_c = ws["dummy_fnl"]
    else:
        skip_nl = 0
        fnl_c = f_nl_q.contiguous()
    hu_c = h_u_edge.contiguous()
    he_c = h_e.contiguous()
    ho_c = h_old_z.contiguous()
    hn_c = h_new_z.contiguous()
    ws_c = w_star.contiguous()
    wic_c = wet_int_cf.contiguous()
    wie_c = wet_int_ef.contiguous()
    sx_c = sx_int.contiguous()
    dz_c = dz_c_int.contiguous()
    idc_c = inv_dc_edge.contiguous()
    wve_c = w_vor_edge.contiguous()
    dw_c = div_w.contiguous()
    aw_c = active_w.contiguous()
    nb_c_i32 = nb_c.contiguous()

    u_dim = [B, nzo, nc, ne]
    redi_f = 1.0 if enable_full_redi else 0.0

    if n_wet_e0 > 0:
        te256, gs256 = _launch_1d_256(n_wet_e0)
        lib.ogcm_fct_edge(
            wet_e0_idx, c0_i32, c1_i32, idc_c, wve_c, dz_c, qp, he_c, wef_c, wic_c, wie_c, sx_c,
            f_dif, s_dqdx_ew,
            u_dim, [n_wet_e0, 0, 0, 0], [float(kappa_redi), redi_f, 0.0, 0.0],
            threads=te256, group_size=gs256,
        )
    tc256, gs256 = _launch_1d_256(n_wet_c)
    lib.ogcm_fct_cell_td(
        wet_c_idx, nb_c_i32, eoc_i32, dw_c, qp, ho_c, hn_c, hu_c, ws_c, wef_c, wic_c,
        qp_td2,
        u_dim, [n_wet_c, 0, 0, 0], float(dt),
        threads=tc256, group_size=gs256,
    )
    lib.ogcm_fct_bounds_ratios(
        wet_c_idx, nb_c_i32, eoc_i32, dw_c, qp_td2, hn_c, hu_c, ws_c, wef_c, wic_c,
        r_pm2,
        u_dim, [n_wet_c, 0, 0, 0], float(dt),
        threads=tc256, group_size=gs256,
    )
    if os.environ.get("AOBA_OGCM_FCT_K8", "1") == "1":
        n_k_grp = (nzo + 7) // 8
        tk8, gsk8 = _launch_1d_256(n_wet_c0 * n_k_grp)
        lib.ogcm_fct_limit_kahan_k8(
            wet_c0_idx, k_bot_c, wcf_c, nb_c_i32, eoc_i32, dw_c, aw_c,
            qp, fnl_c, ho_c, hn_c, hu_c, ws_c, f_dif, s_dqdx_ew,
            r_pm2, wef_c, wic_c,
            q_out, q_comp_out,
            u_dim, [n_wet_c0, skip_nl, int(kahan_map), n_k_grp], [float(dt), float(kappa_redi), redi_f, 0.0],
            threads=tk8, group_size=gsk8,
        )
    else:
        lib.ogcm_fct_limit_kahan(
            wet_c_idx, nb_c_i32, eoc_i32, dw_c, aw_c,
            qp, fnl_c, ho_c, hn_c, hu_c, ws_c, f_dif, s_dqdx_ew,
            r_pm2, wef_c, wic_c,
            q_out, q_comp_out,
            u_dim, [n_wet_c, skip_nl, int(kahan_map), 0], [float(dt), float(kappa_redi), redi_f, 0.0],
            threads=tc256, group_size=gs256,
        )
    return q_out, q_comp_out


def run_ocean_bgc_column_metal(
    lib: Any,
    no3: torch.Tensor,
    phy: torch.Tensor,
    phy_c: torch.Tensor,
    zoo: torch.Tensor,
    det_n: torch.Tensor,
    det_c: torch.Tensor,
    dic: torch.Tensor,
    alk: torch.Tensor,
    fe: torch.Tensor,
    no3_comp: torch.Tensor,
    dic_comp: torch.Tensor,
    alk_comp: torch.Tensor,
    fe_comp: torch.Tensor,
    temp_k: torch.Tensor,
    sal_psu: torch.Tensor,
    h_c: torch.Tensor,
    wet_cf: torch.Tensor,
    h0_new: torch.Tensor,
    sw_par_sfc: torch.Tensor,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    rho_sw: float,
    *,
    o2: torch.Tensor | None = None,
    o2_comp: torch.Tensor | None = None,
    k_epc100: int = 1,
    in_place: bool = True,
    chl: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    from aoba import constants as C
    from aoba import ocean_bgc as _bgc

    nzo, nc = no3.shape
    dev = no3.device
    dtype = no3.dtype

    def _prep(t: torch.Tensor) -> torch.Tensor:
        tc = t.contiguous()
        return tc if in_place else tc.clone()

    no3_io = _prep(no3)
    phy_io = _prep(phy)
    phy_c_io = _prep(phy_c)
    zoo_io = _prep(zoo)
    dn_io = _prep(det_n)
    dc_io = _prep(det_c)
    dic_io = _prep(dic)
    alk_io = _prep(alk)
    fe_io = _prep(fe)
    no3_c = _prep(no3_comp)
    dic_c = _prep(dic_comp)
    alk_c = _prep(alk_comp)
    fe_c = _prep(fe_comp)

    has_o2 = 1 if (o2 is not None and o2_comp is not None) else 0
    has_fe = 1
    bgc_flags = has_o2 | (has_fe << 1)
    o2_io = _prep(o2) if has_o2 else torch.empty((1,), dtype=dtype, device=dev)
    o2_c = _prep(o2_comp) if has_o2 else torch.empty((1,), dtype=dtype, device=dev)
    if isinstance(co2_ppmv, torch.Tensor):
        co2_t = co2_ppmv.to(device=dev, dtype=dtype)
        co2_row = co2_t.reshape(1).expand(nc) if co2_t.numel() == 1 else co2_t.reshape(nc)
        co2_scalar = 280.0
    else:
        co2_scalar = float(co2_ppmv)
        co2_row = torch.full((nc,), co2_scalar, dtype=dtype, device=dev)

    sfc_in = torch.stack([h0_new, sw_par_sfc, u10_ocn, f_seaice, co2_row], dim=0).contiguous()
    wcf_c = wet_cf.contiguous()
    wet_c0_idx, n_wet_c0 = _get_ocn_cell_idx(wcf_c[0])
    diag_3d = torch.zeros((3, nzo, nc), dtype=dtype, device=dev)
    if chl is not None and chl.shape == (nzo, nc):
        diag_3d[0].copy_(chl * wcf_c)
    diag_2d = torch.zeros((10, nc), dtype=dtype, device=dev)

    if n_wet_c0 > 0:
        from aoba.autotune import launch_1d_tuned

        t128, gs128 = launch_1d_tuned(n_wet_c0, "ocean_bgc_column_col", 128, dev)
        lib.ocean_bgc_column_col(
            no3_io, phy_io, zoo_io, dn_io, dc_io, dic_io, alk_io,
            no3_c, dic_c, alk_c,
            temp_k.contiguous(), sal_psu.contiguous(), h_c.contiguous(), wcf_c,
            sfc_in, diag_3d, diag_2d, o2_io, o2_c, phy_c_io,
            [nzo, nc, bgc_flags, int(k_epc100)],
            [float(dt), co2_scalar, float(rho_sw), float(_bgc.O2_SUBOXIC_MMOL)],
            [
                float(_bgc.FLEXPFT_MU_MAX_D),
                float(_bgc.FLEXPFT_ALPHA_I),
                float(_bgc.ZOO_G_MAX_D),
                float(_bgc.DET_W_SINK_M_D),
            ],
            [
                float(_bgc.DET_REMIN_D),
                float(_bgc.RAIN_RATIO_CACO3),
                float(_bgc.FLEXPFT_ZETA_CHL),
                float(_bgc.N2FIX_MAX_MMOL_M3_D),
            ],
            fe_io, fe_c,
            [
                float(C.SECONDS_PER_DAY),
                float(_bgc.R_FE_TO_C),
                float(_bgc.FE_HALF_SAT_NM),
                float(_bgc.FE_LIGAND_NM),
            ],
            [
                float(_bgc.FE_SCAV_EXCESS_D),
                float(_bgc.FE_SCAV_BG_D),
                float(_bgc.FE_SED_FLUX_BG),
                float(_bgc.FE_SED_FLUX_SURF),
            ],
            [
                float(rho_sw) * float(C.GRAVITY) * 1.0e-5,
                float(_bgc.FLEXPFT_V0_HAT_D),
                float(_bgc.FLEXPFT_A0_HAT),
                float(_bgc.F_DET_EXPORT),
            ],
            wet_c0_idx,
            [
                n_wet_c0,
                int(round(float(_bgc.FLEXPFT_THETA_MAX) * 10000.0)),
                int(round(float(_bgc.ZOO_K_GRAZE) * float(_bgc.ZOO_K_GRAZE) * 10000.0)),
                int(round(float(_bgc.DET_MARTIN_B) * 10000.0)),
            ],
            threads=t128,
            group_size=gs128,
        )
    return (
        no3_io, phy_io, phy_c_io, zoo_io, dn_io, dc_io, dic_io, alk_io, fe_io,
        no3_c, dic_c, alk_c, fe_c,
        diag_3d[0], diag_3d[1], diag_3d[2],
        diag_2d[0], diag_2d[1], diag_2d[2], diag_2d[3], diag_2d[4],
        o2_io if has_o2 else None,
        o2_c if has_o2 else None,
        diag_2d[5], diag_2d[6], diag_2d[7], diag_2d[8], diag_2d[9],
    )


def run_ogcm_multi_vdiff_metal(
    lib: Any,
    q: torch.Tensor,        # [B, nzo, nc]
    q_comp: torch.Tensor,   # [N_comp, nzo, nc]
    c_dif: torch.Tensor,    # [nzo-1, nc]
    h_eff: torch.Tensor,    # [nzo, nc]
    wet_cf: torch.Tensor,   # [nzo, nc]
    clamp_nonneg_mask: int = 0,
    kahan_map: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU multi-tracer OGCM flux-increment vertical diffusion (shared Thomas factorization)."""
    B, nzo, nc = q.shape
    q_io = q.contiguous()
    qc_io = q_comp.contiguous()
    wcf_c = wet_cf.contiguous()
    wet_c0_idx, n_wet_c0 = _get_ocn_cell_idx(wcf_c[0])
    if n_wet_c0 == 0:
        return q_io, qc_io
    from aoba.autotune import launch_1d_tuned

    t128, gs128 = launch_1d_tuned(n_wet_c0, "ogcm_multi_vdiff_col", 128, q_io.device)
    lib.ogcm_multi_vdiff_col(
        wet_c0_idx, q_io, qc_io,
        c_dif.contiguous(), h_eff.contiguous(), wcf_c,
        [B, nzo, nc, int(clamp_nonneg_mask)], [n_wet_c0, 0, int(kahan_map), 0],
        threads=t128, group_size=gs128,
    )
    return q_io, qc_io


def run_crm_lightning_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_i: torch.Tensor,
    q_p: torch.Tensor,
    w_stag: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    cal_factor: float,
    q_g_prog: torch.Tensor | None = None,
    q_s_prog: torch.Tensor | None = None,
    t0_precip: float = 283.16,
    t00_precip: float = 268.16,
    t0_graupel: float = 283.16,
    t00_graupel: float = 223.16,
    t_charge_k: float = 258.15,
    t_sigma_k: float = 7.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GPU CRM non-inductive charging lightning & cold-cloud depth diagnosis."""
    nz, nc, ny, nx = rho_d.shape
    n_sub = ny * nx
    M = nc * n_sub
    dev = rho_d.device
    dtype = rho_d.dtype
    has_qg = 1 if q_g_prog is not None else 0
    has_qs = 2 if q_s_prog is not None else 0
    z_2d = 4 if z_c.ndim == 2 else 0
    flags = has_qg | has_qs | z_2d
    dummy = torch.empty((1,), device=dev, dtype=dtype)
    out_4 = torch.empty((4, M), device=dev, dtype=dtype)
    lib.crm_lightning_col(
        rho_d.reshape(nz, M).contiguous(),
        theta_m.reshape(nz, M).contiguous(),
        q_v.reshape(nz, M).contiguous(),
        q_i.reshape(nz, M).contiguous(),
        q_p.reshape(nz, M).contiguous(),
        w_stag.reshape(nz + 1, M).contiguous(),
        z_c.contiguous(),
        dz_c.contiguous(),
        q_g_prog.reshape(nz, M).contiguous() if q_g_prog is not None else dummy,
        q_s_prog.reshape(nz, M).contiguous() if q_s_prog is not None else dummy,
        out_4,
        [nz, nc, n_sub, flags],
        [float(cal_factor), float(C.P_REF), float(C.R_D), float(C.CP_D)],
        [float(C.RV_OVER_RD), float(t0_precip), float(t00_precip), float(t0_graupel)],
        [float(t00_graupel), float(C.T_FREEZE), float(t_charge_k), float(t_sigma_k)],
        threads=M,
    )
    sh3 = (nc, ny, nx)
    return out_4[0].view(sh3), out_4[1].view(sh3), out_4[2].view(sh3), out_4[3].view(sh3)


def run_land_carbon_cn_fire_metal(
    lib: Any,
    surf_type_i32: torch.Tensor,
    f_in: torch.Tensor,
    t_soil: torch.Tensor,
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    c_1d_io: torch.Tensor,
    c_soil_io: torch.Tensor,
    c_soil_comp_io: torch.Tensor,
    n_1d_io: torch.Tensor,
    n_soil_io: torch.Tensor,
    n_soil_comp_io: torch.Tensor,
    aux_io: torch.Tensor,
    *,
    enable_n: bool,
    use_maml: bool,
    maml_shape: tuple[int, int, int] | None,
    dt: float,
    sec_per_yr: float,
    crm_dx_m: float,
    soil_porosity: float,
    fire_accum_comp_io: torch.Tensor | None = None,
    slow_carbon_accel: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GPU terrestrial C/N + 5-layer permafrost + MAML SPITFIRE wildfire step."""
    from aoba import land_carbon as _lc

    M = int(surf_type_i32.shape[0])
    dev = f_in.device
    dtype = f_in.dtype
    fire_out = torch.empty((10, M), device=dev, dtype=dtype)
    n_diag_out = torch.empty((5, M), device=dev, dtype=dtype)
    lib.land_carbon_cn_fire_prep_tile(
        surf_type_i32, f_in, t_soil, w_liq, w_ice,
        c_1d_io, c_soil_io, c_soil_comp_io,
        n_1d_io, n_soil_io, n_soil_comp_io,
        aux_io, fire_out, n_diag_out,
        [M, 1 if enable_n else 0, 1 if use_maml else 0, int(round(max(float(slow_carbon_accel), 1.0) * 1000.0))],
        [float(dt), float(sec_per_yr), float(crm_dx_m), float(soil_porosity)],
        [
            float(_lc.TAU_LEAF_YR),
            float(_lc.TAU_ROOT_YR),
            float(_lc.TAU_WOOD_YR),
            float(_lc.TAU_SOIL_BASE_YR),
        ],
        [
            float(_lc.SOIL_Q10),
            float(_lc.FIRE_IGNIT_EFF),
            float(_lc.FIRE_MAX_RATE_YR),
            float(_lc.SOIL_FROZEN_SUPPRESS),
        ],
        [
            float(_lc.FIRE_MAX_DURATION_MIN),
            float(_lc.FIRE_ROS_BASE_M_MIN),
            float(_lc.N_LEACH_RATE_YR),
            float(_lc.N_DENIT_RATE_YR),
        ],
        threads=M,
    )
    can_s = fire_out[0]
    fdi = fire_out[1]
    d_major = fire_out[2]
    p_mort = fire_out[5]
    p_burn_cont = fire_out[6]
    is_land_b = (surf_type_i32 == 1)

    if use_maml and maml_shape is not None:
        nc_m, ny_m, nx_m = maml_shape
        if fire_accum_comp_io is not None:
            # Neumaier/Kahan compensated accumulation eliminates float32 ULP stagnation on small burn rates
            fa_prev = aux_io[2]
            d_fa = p_burn_cont + fire_accum_comp_io
            acc_raw = fa_prev + d_fa
            comp_raw = torch.where(
                fa_prev.abs() >= d_fa.abs(),
                (fa_prev - acc_raw) + d_fa,
                (d_fa - acc_raw) + fa_prev,
            )
            acc_new = torch.where(is_land_b, acc_raw, torch.zeros_like(p_burn_cont))
        else:
            acc_new = torch.where(is_land_b, aux_io[2] + p_burn_cont, torch.zeros_like(p_burn_cont))
            comp_raw = None
        did_burn = (acc_new >= 1.0) & (can_s > 0.5)
        spread_reach = (d_major >= 0.40 * float(crm_dx_m)) & did_burn
        if ny_m > 1 or nx_m > 1:
            sr_3d = spread_reach.view(nc_m, ny_m, nx_m)
            nb_fire = (torch.roll(sr_3d, 1, dims=-1) | torch.roll(sr_3d, -1, dims=-1)) if nx_m > 1 else torch.zeros_like(sr_3d)
            if ny_m > 1:
                nb_fire = nb_fire | torch.roll(sr_3d, 1, dims=-2) | torch.roll(sr_3d, -1, dims=-2)
            ember_boost = torch.where(
                nb_fire.reshape(-1) & (~did_burn) & (can_s > 0.5) & (fdi > 0.25),
                torch.full_like(acc_new, 0.25),
                torch.zeros_like(acc_new),
            )
            acc_new = torch.where(is_land_b, acc_new + ember_boost, acc_new)
            did_burn = did_burn | ((acc_new >= 1.0) & (can_s > 0.5))
        aux_io[2] = torch.where(did_burn, torch.clamp(acc_new - 1.0, 0.0, 0.99), torch.clamp(acc_new, 0.0, 1.0))
        if fire_accum_comp_io is not None and comp_raw is not None:
            fire_accum_comp_io.copy_(torch.where(did_burn | (~is_land_b), torch.zeros_like(comp_raw), comp_raw))
        f_burn = did_burn.to(dtype)
    else:
        f_burn = p_burn_cont

    fire_cn = torch.empty((2, M), device=dev, dtype=dtype)
    inv_dt = 1.0 / max(float(dt), 1.0)
    lib.land_carbon_fire_commit_tile(
        surf_type_i32, f_burn.contiguous(), p_mort.contiguous(),
        c_1d_io, n_1d_io, fire_cn,
        [M, 1 if enable_n else 0, 0, 0],
        [float(inv_dt), 0.0, 0.0, 0.0],
        [float(_lc.FIRE_COMBUST_WOOD), float(_lc.FIRE_COMBUST_LEAF), float(_lc.FIRE_N_VOL_FRAC), float(_lc.FIRE_COMBUST_LIT)],
        threads=M,
    )
    return fire_out, n_diag_out, f_burn, fire_cn


_SCVT_PREP_WS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def run_scvt_rk3_prep_metal(
    lib: Any,
    mc: dict[str, Any],
    m_s: torch.Tensor,
    Thm_s: torch.Tensor,
    Thm0: torch.Tensor,
    u_s: torch.Tensor,
    w_s: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    dz_w_e: torch.Tensor,
    z_c: torch.Tensor,
    q_load: torch.Tensor,
    area_e: torch.Tensor,
    zw_slope_e: torch.Tensor,
    rot_acc: torch.Tensor,
    visc_u: torch.Tensor,
    du_ext: torch.Tensor,
    sponge_w: torch.Tensor,
    dt_ac: float,
    beta_hevi: float,
    dtau_stage: float = 0.0,
    use_ws3_vadv: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Fused GPU SCVT RK3 stage prep (`scvt_rk3_prep_cell` float4 + `scvt_rk3_prep_edge` float4)."""
    nz, nc = m_s.shape
    ne = int(u_s.shape[1])
    dev = m_s.device
    dtype = m_s.dtype

    ws_key = (dev.type, resolve_device_index(dev), nz, nc, ne, dtype)
    ws = _SCVT_PREP_WS_CACHE.get(ws_key)
    if ws is None:
        ws = {
            "pres_s": torch.empty((nz, nc), device=dev, dtype=dtype),
            "cell_c4": torch.empty((nz, nc, 4), device=dev, dtype=dtype),
            "thm_s": torch.empty((nz, nc), device=dev, dtype=dtype),
            "rtot_s": torch.empty((nz, nc), device=dev, dtype=dtype),
            "ke_cell": torch.empty((nz, nc), device=dev, dtype=dtype),
            "u_dot_gradz_s": torch.empty((nz - 1, nc), device=dev, dtype=dtype),
            "hevi_a4": torch.empty((nz - 1, nc, 4), device=dev, dtype=dtype),
            "hevi_b4": torch.empty((nz - 1, nc, 4), device=dev, dtype=dtype),
            "p_cell": torch.empty((nz, nc), device=dev, dtype=dtype),
            "k_slope_top": torch.empty((nc,), device=dev, dtype=torch.float32),
            "k_slope_ptr": -1,
            "edge_c4": torch.empty((nz, ne, 4), device=dev, dtype=dtype),
            "tend_u_slow": torch.empty((nz, ne), device=dev, dtype=dtype),
            "tend_w_slow": torch.empty((nz - 1, nc), device=dev, dtype=dtype),
        }
        if should_pin_gpu_workspace(dev, nz * nc):
            _cache_put(_SCVT_PREP_WS_CACHE, ws_key, ws)

    zw_c = zw_slope_e.contiguous()
    zw_ptr = zw_c.data_ptr()
    if ws["k_slope_ptr"] != zw_ptr:
        lib.scvt_slope_top_cell(
            mc["eoc"], mc["esgn"], zw_c, ws["k_slope_top"], [nz, nc, ne, 0], threads=nc,
        )
        ws["k_slope_ptr"] = zw_ptr
    k_slope_top = ws["k_slope_top"]

    pres_s = ws["pres_s"]
    cell_c4 = ws["cell_c4"]
    thm_s = ws["thm_s"]
    rtot_s = ws["rtot_s"]
    ke_cell = ws["ke_cell"]
    u_dot_gradz_s = ws["u_dot_gradz_s"]
    hevi_a4 = ws["hevi_a4"]
    hevi_b4 = ws["hevi_b4"]
    p_cell = ws["p_cell"]

    Thm_s_c = Thm_s.contiguous()
    Thm0_c = Thm0.contiguous()
    same_thm0 = 1 if (Thm0_c.data_ptr() == Thm_s_c.data_ptr()) else 0
    u_dim = [nz, nc, ne, same_thm0]
    if (2 <= nz <= 64) and os.environ.get("AOBA_SCVT_PREP_TZ8", "1") != "0":
        lib.scvt_rk3_prep_cell_tz8(
            mc["eoc"], mc["esgn"], area_e.reshape(-1).contiguous(), mc["area_cell"],
            m_s.contiguous(), Thm_s_c, Thm0_c, u_s.contiguous(),
            dz_c.contiguous(), dz_w_int.contiguous(), q_load.contiguous(),
            zw_c, sponge_w.reshape(-1).contiguous(), k_slope_top,
            pres_s, cell_c4, thm_s, rtot_s, ke_cell, u_dot_gradz_s,
            hevi_a4, hevi_b4, p_cell,
            u_dim,
            [float(C.P_REF), float(C.R_D), float(C.GAMMA_D), float(C.GRAVITY)],
            [float(dt_ac), float(beta_hevi), 0.0, 0.0],
            threads=((nc + 31) // 32) * 256,
            group_size=256,
        )
    else:
        lib.scvt_rk3_prep_cell(
            mc["eoc"], mc["esgn"], area_e.reshape(-1).contiguous(), mc["area_cell"],
            m_s.contiguous(), Thm_s_c, Thm0_c, u_s.contiguous(),
            dz_c.contiguous(), dz_w_int.contiguous(), q_load.contiguous(),
            zw_c, sponge_w.reshape(-1).contiguous(), k_slope_top,
            pres_s, cell_c4, thm_s, rtot_s, ke_cell, u_dot_gradz_s,
            hevi_a4, hevi_b4, p_cell,
            u_dim,
            [float(C.P_REF), float(C.R_D), float(C.GAMMA_D), float(C.GRAVITY)],
            [float(dt_ac), float(beta_hevi), 0.0, 0.0],
            threads=nc,
        )

    edge_c4 = ws["edge_c4"]
    tend_u_slow = ws["tend_u_slow"]
    tend_w_slow = ws["tend_w_slow"]

    dtau_v = float(dtau_stage) if float(dtau_stage) > 0.0 else float(dt_ac)
    ws3_flag = 1 if use_ws3_vadv else 0
    lib.scvt_rk3_prep_edge(
        mc["c0"], mc["c1"], mc["inv_dc"],
        m_s.contiguous(), thm_s, rtot_s, pres_s, z_c.contiguous(), ke_cell,
        u_s.contiguous(), w_s.contiguous(), u_dot_gradz_s, dz_w_e.contiguous(),
        rot_acc.contiguous(), visc_u.contiguous(), du_ext.contiguous(),
        edge_c4, tend_u_slow,
        u_dim, [float(C.GRAVITY), dtau_v, float(ws3_flag), 0.0],
        threads=nz * ne,
    )
    lib.scvt_w_adv_cell(
        mc["eoc"], mc["esgn"], mc["c0"], mc["c1"], mc["dv_edge"], mc["area_cell"],
        u_s.contiguous(), w_s.contiguous(), dz_c.contiguous(), u_dot_gradz_s,
        tend_w_slow, [nz, nc, ne, ws3_flag], float(dtau_v), threads=(nz - 1) * nc,
    )
    return (
        edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top, u_dot_gradz_s, tend_u_slow, tend_w_slow,
    )


def run_ogcm_baroclinic_f_fixed_metal(
    lib: Any,
    mc: dict[str, Any],
    p_baroc: torch.Tensor,
    lap2_u: torch.Tensor,
    lap4_u: torch.Tensor,
    tau_n_e: torch.Tensor,
    h_e0_safe: torch.Tensor,
    wet_ef: torch.Tensor,
    a_h: float,
    nu_4: float = 0.0,
    out: torch.Tensor | None = None,
    u_cur: torch.Tensor | None = None,
    w_vel: torch.Tensor | None = None,
    dz_int_e: torch.Tensor | None = None,
    wet_int_ef: torch.Tensor | None = None,
    dt: float = 0.0,
    tau_w_over_h_e: torch.Tensor | None = None,
) -> torch.Tensor:
    nzo, ne = lap2_u.shape
    nc = int(p_baroc.shape[1])
    f_fixed = out if out is not None else torch.empty_like(lap2_u)
    has_vadv = int(u_cur is not None and w_vel is not None and dz_int_e is not None and wet_int_ef is not None and dt > 0.0 and nzo > 1)
    u_in = u_cur.contiguous() if u_cur is not None else lap2_u.contiguous()
    w_in = w_vel.contiguous() if w_vel is not None else p_baroc.contiguous()
    dzi_in = dz_int_e.contiguous() if dz_int_e is not None else lap2_u.contiguous()
    wie_in = wet_int_ef.contiguous() if wet_int_ef is not None else wet_ef.contiguous()
    if tau_w_over_h_e is not None:
        twoh_in = tau_w_over_h_e.contiguous()
    else:
        twoh_in = torch.zeros_like(lap2_u)
        twoh_in[0] = (1.0 / torch.clamp(h_e0_safe, min=1.0e-3)) * wet_ef[0]
    t_ne, gs256 = _launch_1d_256(nzo * ne)
    lib.ogcm_baroclinic_f_fixed(
        mc["c0"], mc["c1"], mc["inv_dc"],
        p_baroc.contiguous(), lap2_u.contiguous(), lap4_u.contiguous(),
        tau_n_e.contiguous(), h_e0_safe.contiguous(), wet_ef.contiguous(),
        f_fixed, u_in, w_in, dzi_in, wie_in,
        [nzo, nc, ne, has_vadv],
        [float(1.0 / C.RHO_SEAWATER), float(a_h), float(nu_4), float(dt)],
        twoh_in,
        threads=t_ne, group_size=gs256,
    )
    return f_fixed


def run_ogcm_baroclinic_rk3_update_metal(
    lib: Any,
    u0: torch.Tensor,
    u_s: torch.Tensor,
    cor_3d: torch.Tensor,
    f_fixed: torch.Tensor,
    is_bot_f: torch.Tensor,
    wet_ef: torch.Tensor,
    rk_dt: float,
    r_rayleigh: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    u_out = out if out is not None else torch.empty_like(u0)
    n_tot = int(u0.numel())
    t256, gs256 = _launch_1d_256(n_tot)
    lib.ogcm_baroclinic_rk3_update(
        u0.contiguous(), u_s.contiguous(), cor_3d.contiguous(), f_fixed.contiguous(),
        is_bot_f.contiguous(), wet_ef.contiguous(), u_out,
        n_tot, [float(rk_dt), float(r_rayleigh), 0.0, 0.0],
        threads=t256, group_size=gs256,
    )
    return u_out


def run_ogcm_vadv_ws3_edge_metal(
    lib: Any,
    mc: dict[str, Any],
    f_base: torch.Tensor,
    u_s: torch.Tensor,
    w_vel: torch.Tensor,
    h_e_safe: torch.Tensor,
    dz_int_e: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    dt: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    nzo, ne = int(u_s.shape[0]), int(u_s.shape[1])
    nc = int(w_vel.shape[1])
    f_out = out if out is not None else torch.empty_like(f_base)
    t256, gs256 = _launch_1d_256(nzo * ne)
    lib.ogcm_vadv_ws3_edge(
        f_base.contiguous(), u_s.contiguous(), w_vel.contiguous(),
        h_e_safe.contiguous(), dz_int_e.contiguous(),
        wet_ef.contiguous(), wet_int_ef.contiguous(),
        mc["c0"], mc["c1"], f_out,
        [nzo, nc, ne, 0], [float(dt), 0.0, 0.0, 0.0],
        threads=t256, group_size=gs256,
    )
    return f_out


def run_ogcm_vec_lap_wet_metal(
    lib: Any,
    mc: dict[str, Any],
    u_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_vf: torch.Tensor,
    wet_ef: torch.Tensor,
    div_buf: torch.Tensor | None = None,
    zeta_buf: torch.Tensor | None = None,
    lap_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced wet-skipping 3D OGCM vector Laplacian `wet_ef * (grad(div u) - curl(zeta))`."""
    nzo, ne = u_edge.shape
    nc = int(mc["n_cells"])
    nv = int(mc["n_verts"])
    dev = u_edge.device
    div_c = div_buf if div_buf is not None else torch.empty((nzo, nc), device=dev, dtype=torch.float32)
    zeta_v = zeta_buf if zeta_buf is not None else torch.empty((nzo, nv), device=dev, dtype=torch.float32)
    lap = lap_out if lap_out is not None else torch.empty((nzo, ne), device=dev, dtype=torch.float32)
    u_c = u_edge.contiguous()
    tc256, gs256 = _launch_1d_256(nzo * nc)
    tv256, _ = _launch_1d_256(nzo * nv)
    te256, _ = _launch_1d_256(nzo * ne)
    lib.ogcm_div_cell_wet(mc["eoc"], mc["div_w"], u_c, wet_cf.contiguous(), div_c, [nzo, nc, ne, 0], threads=tc256, group_size=gs256)
    lib.ogcm_vorticity_vert_wet(mc["eov"], mc["vort_w"], u_c, wet_vf.contiguous(), zeta_v, [nzo, nv, ne, 0], threads=tv256, group_size=gs256)
    lib.ogcm_vec_lap_edge_wet(
        mc["c0"], mc["c1"], mc["v0"], mc["v1"], mc["inv_dc"], mc["inv_dv"],
        div_c, zeta_v, wet_ef.contiguous(), lap, [nzo, nc, nv, ne], threads=te256, group_size=gs256,
    )
    return lap


def run_ogcm_vec_lap_dyn_nu4_wet_metal(
    lib: Any,
    mc: dict[str, Any],
    u_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_vf_int: torch.Tensor,
    wet_ef: torch.Tensor,
    dc2: float,
    nu4_munk_nd: float,
    nu4_max_nd: float,
    c_smag: float,
    c_leith: float,
    div_buf: torch.Tensor | None = None,
    zeta_buf: torch.Tensor | None = None,
    lap_out: torch.Tensor | None = None,
    lap_nu4_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coalesced wet-skipping free-slip 3D OGCM vector Laplacian with dynamic Smagorinsky+Leith nu4."""
    nzo, ne = u_edge.shape
    nc = int(mc["n_cells"])
    nv = int(mc["n_verts"])
    dev = u_edge.device
    div_c = div_buf if div_buf is not None else torch.empty((nzo, nc), device=dev, dtype=torch.float32)
    zeta_v = zeta_buf if zeta_buf is not None else torch.empty((nzo, nv), device=dev, dtype=torch.float32)
    lap = lap_out if lap_out is not None else torch.empty((nzo, ne), device=dev, dtype=torch.float32)
    lap_nu4 = lap_nu4_out if lap_nu4_out is not None else torch.empty((nzo, ne), device=dev, dtype=torch.float32)
    u_c = u_edge.contiguous()
    tc256, gs256 = _launch_1d_256(nzo * nc)
    tv256, _ = _launch_1d_256(nzo * nv)
    te256, _ = _launch_1d_256(nzo * ne)
    lib.ogcm_div_cell_wet(mc["eoc"], mc["div_w"], u_c, wet_cf.contiguous(), div_c, [nzo, nc, ne, 0], threads=tc256, group_size=gs256)
    lib.ogcm_vorticity_vert_wet(mc["eov"], mc["vort_w"], u_c, wet_vf_int.contiguous(), zeta_v, [nzo, nv, ne, 0], threads=tv256, group_size=gs256)
    lib.ogcm_vec_lap_edge_dyn_nu4_wet(
        mc["c0"], mc["c1"], mc["v0"], mc["v1"], mc["inv_dc"], mc["inv_dv"],
        div_c, zeta_v, wet_ef.contiguous(), lap, lap_nu4,
        [nzo, nc, nv, ne],
        [float(dc2), float(nu4_munk_nd), float(nu4_max_nd), 0.0],
        [float(c_smag), float(c_leith), 0.0, 0.0],
        threads=te256, group_size=gs256,
    )
    return lap, lap_nu4


def run_ogcm_trisk_coriolis_wet_metal(
    lib: Any,
    mc: dict[str, Any],
    u_edge: torch.Tensor,
    wet_vf: torch.Tensor,
    wet_ef: torch.Tensor,
    zeta_buf: torch.Tensor | None = None,
    eta_buf: torch.Tensor | None = None,
    rot_out: torch.Tensor | None = None,
    pre_zeroed: bool = False,
    h_e_safe: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced wet-skipping vorticity/eta + hoisted seafloor-skipping TRiSK Coriolis."""
    nzo, ne = u_edge.shape
    nv = int(mc["n_verts"])
    dev = u_edge.device
    zeta_v = zeta_buf if zeta_buf is not None else torch.empty((nzo, nv), device=dev, dtype=torch.float32)
    eta_u = (
        eta_buf
        if (eta_buf is not None and eta_buf.ndim == 3 and eta_buf.shape[-1] == 2)
        else torch.zeros((nzo, ne, 2), device=dev, dtype=torch.float32)
    )
    rot = rot_out if rot_out is not None else torch.empty((nzo, ne), device=dev, dtype=torch.float32)
    u_c = u_edge.contiguous()
    we_c = wet_ef.contiguous()
    pz = 1 if (pre_zeroed and eta_buf is not None and eta_buf.ndim == 3 and eta_buf.shape[-1] == 2 and rot_out is not None) else 0
    use_h = 1 if h_e_safe is not None else 0
    he_c = h_e_safe.contiguous() if h_e_safe is not None else we_c
    flags = pz | (use_h << 1)
    tv256, gs256 = _launch_1d_256(nzo * nv)
    te256, _ = _launch_1d_256(ne)
    lib.ogcm_vorticity_vert_wet(mc["eov"], mc["vort_w"], u_c, wet_vf.contiguous(), zeta_v, [nzo, nv, ne, 0], threads=tv256, group_size=gs256)
    lib.ogcm_eta_edge_wet(mc["v0"], mc["v1"], zeta_v, mc["f_vert"], u_c, he_c, we_c, eta_u, [nzo, nv, ne, flags], threads=te256, group_size=gs256)
    lib.ogcm_trisk_rot_edge_wet(mc["ep"], mc["w_trisk"], eta_u, he_c, we_c, rot, [nzo, nv, ne, flags], threads=te256, group_size=gs256)
    return rot


def run_ngwd_front_extract_metal(
    lib: Any,
    pres_c: torch.Tensor,
    theta_m: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    p_target_pa: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz, nc = pres_c.shape
    dev = pres_c.device
    dtype = pres_c.dtype
    k_fr = torch.empty((nc,), device=dev, dtype=dtype)
    th_fr = torch.empty((nc,), device=dev, dtype=dtype)
    u_fr = torch.empty((nc,), device=dev, dtype=dtype)
    v_fr = torch.empty((nc,), device=dev, dtype=dtype)
    lib.ngwd_front_extract_col(
        pres_c.contiguous(), theta_m.contiguous(), u_cell.contiguous(), v_cell.contiguous(),
        k_fr, th_fr, u_fr, v_fr,
        [nz, nc, 0, 0], float(p_target_pa), threads=nc,
    )
    return k_fr, th_fr, u_fr, v_fr


def run_sp_lid_gw_deposit_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_v: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    sp_gw_tau_x: torch.Tensor,
    sp_gw_tau_y: torch.Tensor,
    k_lid: int,
    k_h: float,
    gravity: float,
    conv_eff: float,
    tend_max: float,
    *,
    du_io: torch.Tensor | None = None,
    dv_io: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz, nc = rho_d.shape
    dev = rho_d.device
    dtype = rho_d.dtype
    du = du_io.contiguous() if du_io is not None else torch.zeros_like(u_cell)
    dv = dv_io.contiguous() if dv_io is not None else torch.zeros_like(v_cell)
    kl = int(k_lid)
    if 2 <= kl < nz - 1:
        th, gs = _launch_1d_256(nc)
        lib.sp_lid_gw_deposit_col(
            rho_d.contiguous(), theta_v.contiguous(),
            u_cell.contiguous(), v_cell.contiguous(),
            z_rel_c.contiguous(), dz_c.contiguous(),
            sp_gw_tau_x.to(device=dev, dtype=dtype).contiguous(),
            sp_gw_tau_y.to(device=dev, dtype=dtype).contiguous(),
            du, dv,
            [nz, nc, kl, 0],
            [float(gravity), float(k_h), float(conv_eff), float(tend_max)],
            threads=th, group_size=gs,
        )
    return du, dv


def run_ngwd_full_metal(
    lib: Any,
    rho_d: torch.Tensor,
    pres_c: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    theta_m: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    q_conv_c: torch.Tensor | None,
    fr_active: torch.Tensor | None,
    k_fr_idx: torch.Tensor | None,
    u_fr: torch.Tensor | None,
    v_fr: torch.Tensor | None,
    c_bins: torch.Tensor,
    use_front: bool,
    use_conv: bool,
    k_h: float,
    dt: float,
    tend_max: float,
    front_tau0: float,
    front_cw: float,
    front_eff: float,
    dc: float,
    conv_tau0: float,
    conv_qref: float,
    conv_eff: float,
    bg_eff_factor: float = 0.22,
    doppler_spread_ms: float = 24.0,
    conv_depth_scale: float = 0.60,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz, nc = rho_d.shape
    dev = rho_d.device
    dtype = rho_d.dtype
    dummy_f = rho_d.view(-1)
    du_out = torch.empty_like(u_cell)
    dv_out = torch.empty_like(v_cell)
    flags = (2 if use_conv else 0) | (1 if use_front else 0)
    lib.ngwd_full_col(
        rho_d.contiguous(), pres_c.contiguous(), u_cell.contiguous(), v_cell.contiguous(),
        theta_m.contiguous(), z_rel_c.contiguous(), dz_c.contiguous(),
        q_conv_c.contiguous() if q_conv_c is not None else dummy_f,
        fr_active.contiguous() if fr_active is not None else dummy_f,
        k_fr_idx.contiguous() if k_fr_idx is not None else dummy_f,
        u_fr.contiguous() if u_fr is not None else dummy_f,
        v_fr.contiguous() if v_fr is not None else dummy_f,
        c_bins.contiguous(), du_out, dv_out,
        [nz, nc, int(c_bins.numel()), flags],
        [float(C.GRAVITY), float(k_h), float(dt), float(tend_max)],
        [float(front_tau0), float(front_cw), float(front_eff), float(dc)],
        [float(conv_tau0), float(conv_qref), float(conv_eff), 0.0],
        [float(bg_eff_factor), float(doppler_spread_ms), float(conv_depth_scale), 0.0],
        threads=((nc + 31) // 32) * 32, group_size=32,
    )
    return du_out, dv_out


def run_crm_spatial_head_metal(
    lib: Any,
    sub_maps: torch.Tensor,
    gb: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    wo: torch.Tensor,
    bo: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, c_in, ny, nx = sub_maps.shape
    c_eff = min(int(c_in), int(w1.shape[1]), 8)
    n_sub = int(ny * nx)
    dev = sub_maps.device
    w1_slice = w1[:, :c_eff] if c_eff != int(w1.shape[1]) else w1
    w1_use = w1_slice.sum(dim=2).contiguous() if ny == 1 else w1_slice.contiguous()
    w2_use = w2.sum(dim=2).contiguous() if ny == 1 else w2.contiguous()
    sc = torch.empty((B, ny, nx), device=dev, dtype=torch.float32)
    sp = torch.empty((B, ny, nx), device=dev, dtype=torch.float32)
    dt_cp = torch.empty((B, ny, nx), device=dev, dtype=torch.float32)
    dq_cp = torch.empty((B, ny, nx), device=dev, dtype=torch.float32)
    ug = torch.empty((B, ny, nx), device=dev, dtype=torch.float32)
    b_per_tg = 32 // n_sub
    n_tg = (B + b_per_tg - 1) // b_per_tg
    lib.crm_spatial_head_eval(
        sub_maps.float().contiguous(), gb.float().contiguous(),
        w1_use.float(), b1.float().contiguous(),
        w2_use.float(), b2.float().contiguous(),
        wo.float().contiguous(), bo.float().contiguous(),
        sc, sp, dt_cp, dq_cp, ug,
        [B, c_in, ny, nx],
        threads=(n_tg * 32,), group_size=(32,),
    )
    return sc, sp, dt_cp, dq_cp, ug


def run_crm_ens_mean_unc_transpose_metal(
    lib: Any,
    pa: torch.Tensor,
    sa: torch.Tensor,
    pb: torch.Tensor,
    sb: torch.Tensor,
    p_mean_soa: torch.Tensor,
    s_mean: torch.Tensor,
    unc_out: torch.Tensor,
    col_off: int,
) -> None:
    B_c, n_prof, nz = pa.shape
    N_tot = int(unc_out.shape[0])
    n_tg = (B_c + 31) // 32
    lib.crm_ens_mean_unc_transpose(
        pa.float().contiguous(), sa.float().contiguous(),
        pb.float().contiguous(), sb.float().contiguous(),
        p_mean_soa, s_mean, unc_out,
        [B_c, nz | ((n_prof & 0xFFFF) << 16), N_tot, int(col_off)],
        threads=(n_tg * 128,), group_size=(128,),
    )


def run_diagnose_p_T_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GPU thermodynamic diagnosis `(p, Pi, T)` from `(rho_d, theta_m, q_v)`."""
    r_c = rho_d.contiguous()
    t_c = theta_m.contiguous()
    q_c = q_v.contiguous()
    pres = torch.empty_like(r_c)
    exner = torch.empty_like(r_c)
    temp = torch.empty_like(r_c)
    n_tot = int(r_c.numel())
    lib.elem_diagnose_p_T(
        r_c, t_c, q_c, pres, exner, temp,
        n_tot,
        [float(C.R_D / C.P_REF), float(C.R_D / C.CV_D), float(C.P_REF), float(C.RV_OVER_RD)],
        threads=n_tot,
    )
    return pres, exner, temp


def run_diagnose_p_T_rh_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    *,
    rh_max: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GPU diagnosis of `(p, T, RH)` from `(rho_d, theta_m, q_v)` in 1 kernel."""
    r_c = rho_d.contiguous()
    t_c = theta_m.contiguous()
    q_c = q_v.contiguous()
    pres = torch.empty_like(r_c)
    temp = torch.empty_like(r_c)
    rh = torch.empty_like(r_c)
    n_tot = int(r_c.numel())
    lib.elem_diagnose_p_T_rh(
        r_c, t_c, q_c, pres, temp, rh,
        n_tot,
        [float(C.R_D / C.P_REF), float(C.R_D / C.CV_D), float(C.P_REF), float(C.RV_OVER_RD)],
        [float(C.T_ICE_ALL), float(1.0 / (C.T_LIQ_ALL - C.T_ICE_ALL)), float(C.T_FREEZE), float(C.E_TRIPLE)],
        [float(C.EPS_WATER), float(rh_max), 0.0, 0.0],
        threads=n_tot,
    )
    return pres, temp, rh


def run_diagnose_p_ex_tv_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor | None = None,
    q_i: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GPU diagnosis of `(p, Pi, theta_v)` for GWD & KE heating in 1 kernel."""
    r_c = rho_d.contiguous()
    t_c = theta_m.contiguous()
    qv_c = q_v.contiguous()
    has_qc = 1 if q_c is not None else 0
    has_qi = 1 if q_i is not None else 0
    qc_buf = q_c.contiguous() if q_c is not None else qv_c
    qi_buf = q_i.contiguous() if q_i is not None else qv_c
    pres = torch.empty_like(r_c)
    exner = torch.empty_like(r_c)
    theta_v = torch.empty_like(r_c)
    n_tot = int(r_c.numel())
    lib.elem_diagnose_p_ex_tv(
        r_c, t_c, qv_c, qc_buf, qi_buf, pres, exner, theta_v,
        [n_tot, has_qc, has_qi, 0],
        [float(C.R_D / C.P_REF), float(C.R_D / C.CV_D), float(C.P_REF), float(C.RV_OVER_RD)],
        float(C.ZVIR),
        threads=n_tot,
    )
    return pres, exner, theta_v


def run_scvt_pre_m_thm_qload_metal(
    lib: Any,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    theta_m: torch.Tensor,
    q_n: torch.Tensor,
    q_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(m0, Thm0, q_load)` for SCVT RK3-HEVI in 1 fused kernel."""
    r_c = rho_d.contiguous()
    dz_c_c = dz_c.contiguous()
    th_c = theta_m.contiguous()
    qn_c = q_n.contiguous()
    qp_c = q_p.contiguous()
    m0 = torch.empty_like(r_c)
    Thm0 = torch.empty_like(r_c)
    q_load = torch.empty_like(r_c)
    n_tot = int(r_c.numel())
    lib.elem_scvt_pre_m_thm_qload(
        r_c, dz_c_c, th_c, qn_c, qp_c, m0, Thm0, q_load, n_tot, threads=n_tot,
    )
    return m0, Thm0, q_load


def run_scvt_post_rho_thm_metal(
    lib: Any,
    m_s: torch.Tensor,
    dz_c: torch.Tensor,
    Thm_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(rho_d, theta_m)` from `(m_s, dz_c, Thm_s)` in 1 fused kernel."""
    m_c = m_s.contiguous()
    dz_c_c = dz_c.contiguous()
    T_c = Thm_s.contiguous()
    rho_out = torch.empty_like(m_c)
    thm_out = torch.empty_like(m_c)
    n_tot = int(m_c.numel())
    lib.elem_scvt_post_rho_thm(m_c, dz_c_c, T_c, rho_out, thm_out, n_tot, threads=n_tot)
    return rho_out, thm_out


def run_q_conv_diag_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    thm_before: torch.Tensor,
    q_rad_sub: torch.Tensor,
    dt: float,
    n_crm: int,
) -> torch.Tensor:
    """Compute convective heating diagnostic `q_conv_diag` [K s^-1] in 1 fused kernel."""
    r_c = rho_d.contiguous()
    t_c = theta_m.contiguous()
    tb_c = thm_before.contiguous()
    qr_c = q_rad_sub.contiguous()
    q_conv_out = torch.empty_like(r_c)
    n_tot = int(r_c.numel())
    n_crm_i = max(int(n_crm), 1)
    inv_dt = 1.0 / max(float(dt), 1.0e-6)
    inv_ncrm = 1.0 / float(n_crm_i)
    lib.elem_q_conv_diag(
        r_c, t_c, tb_c, qr_c, q_conv_out,
        [n_tot, n_crm_i, 0, 0],
        [float(C.R_D / C.P_REF), float(C.R_D / C.CV_D), inv_dt, inv_ncrm],
        threads=n_tot,
    )
    return q_conv_out


def run_ogcm_mom_vdiff_metal(
    lib: Any,
    mc: dict[str, Any],
    u_star: torch.Tensor,
    av_diag: torch.Tensor,
    h_e_safe: torch.Tensor,
    dz_int_e: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    from aoba.autotune import launch_1d_tuned

    nzo, ne = u_star.shape
    nc = int(av_diag.shape[1])
    wef_c = wet_ef.contiguous()
    wet_e0_idx, n_wet_e0 = _get_ocn_edge_idx(wef_c[0])
    u_out = torch.zeros_like(u_star)
    if n_wet_e0 == 0:
        return u_out
    te128, gs128 = launch_1d_tuned(n_wet_e0, "ogcm_mom_vdiff_col", 128, u_star.device)
    lib.ogcm_mom_vdiff_col(
        mc["c0"], mc["c1"],
        u_star.contiguous(), av_diag.contiguous(), h_e_safe.contiguous(),
        dz_int_e.contiguous(), wef_c, wet_int_ef.contiguous(),
        u_out,
        [nzo, nc, ne, n_wet_e0], float(dt),
        wet_e0_idx,
        threads=te128, group_size=gs128,
    )
    return u_out


def run_ogcm_tracer_vdiff_freeze_metal(
    lib: Any,
    T: torch.Tensor,
    t_comp: torch.Tensor,
    S: torch.Tensor,
    s_comp: torch.Tensor,
    kv_diag: torch.Tensor,
    kv_redi: torch.Tensor,
    z_c: torch.Tensor,
    dz_c_int: torch.Tensor,
    h_c_safe: torch.Tensor,
    h0_new: torch.Tensor,
    h0_frz: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_int_cf: torch.Tensor,
    sfc_m_seaice: torch.Tensor,
    sfc_t_ocean_ml: torch.Tensor,
    dt: float,
    t_ref_eos: float,
    s_ref_psu: float,
    s_seaice_psu: float,
    eos_a0: float,
    eos_at: float,
    eos_az: float,
    eos_as: float,
    eos_b0: float,
    kappa_v_conv: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nzo, nc = T.shape
    dev = T.device
    dtype = T.dtype
    T_out = torch.empty_like(T)
    t_comp_out = torch.empty_like(t_comp)
    S_out = torch.empty_like(S)
    s_comp_out = torch.empty_like(s_comp)
    kv_out = torch.empty((nzo - 1, nc), device=dev, dtype=dtype)
    t_ml_out = torch.empty_like(sfc_t_ocean_ml)
    m_ice_out = torch.empty_like(sfc_m_seaice)

    lib.ogcm_tracer_vdiff_freeze_col(
        T.contiguous(), t_comp.contiguous(), S.contiguous(), s_comp.contiguous(),
        kv_diag.contiguous(), kv_redi.contiguous(), z_c.reshape(-1).contiguous(),
        dz_c_int.contiguous(), h_c_safe.contiguous(), h0_new.contiguous(),
        wet_cf.contiguous(), wet_int_cf.contiguous(),
        sfc_m_seaice.contiguous(), sfc_t_ocean_ml.contiguous(),
        T_out, t_comp_out, S_out, s_comp_out, kv_out, t_ml_out, m_ice_out,
        h0_frz.contiguous(),
        [nzo, nc, 0, 0],
        [float(dt), float(C.RHO_SEAWATER), float(C.CP_SEAWATER), float(C.L_F0)],
        [float(C.T_FREEZE_OCEAN), float(t_ref_eos), float(s_ref_psu), float(s_seaice_psu)],
        [float(eos_a0), float(eos_at), float(eos_az), float(eos_as)],
        [float(eos_b0), float(kappa_v_conv), float(C.T_FREEZE), 0.0],
        threads=_launch_1d_128(nc)[0], group_size=_launch_1d_128(nc)[1],
    )
    return T_out, t_comp_out, S_out, s_comp_out, kv_out, t_ml_out, m_ice_out


def run_ogcm_kpp_vdiff_metal(
    lib: Any,
    T: torch.Tensor,
    S: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    u_star_o: torch.Tensor,
    b0_sfc: torch.Tensor,
    wt_sfc: torch.Tensor,
    ws_sfc: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_int_cf: torch.Tensor,
    h_c: torch.Tensor,
    dz_c_int: torch.Tensor,
    z_c: torch.Tensor,
    z_int_m: torch.Tensor,
    h_col_kpp: torch.Tensor,
    h_col_safe: torch.Tensor,
    f_abs: torch.Tensor,
    kv_bg: torch.Tensor,
    kv_tide_num: torch.Tensor,
    kpp_ri_crit: float,
    kpp_kv_max: float,
    kpp_cs_nl: float,
    shear_ri_0: float,
    shear_nu_0: float,
    tidal_kv_max: float,
    kappa_v_conv: float,
    a_v_mom: float,
    t_ref_eos: float,
    s_ref_psu: float,
    eos_a0: float,
    eos_at: float,
    eos_az: float,
    eos_as: float,
    eos_b0: float,
    kpp_pp_tail_nu0: float = 0.0,
    s2_edge_c: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nzo, nc = T.shape
    dev = T.device
    dtype = T.dtype
    kv_out = torch.empty((nzo - 1, nc), device=dev, dtype=dtype)
    av_out = torch.empty((nzo - 1, nc), device=dev, dtype=dtype)
    h_bl_out = torch.empty(nc, device=dev, dtype=dtype)
    f_nl_t = torch.empty((nzo - 1, nc), device=dev, dtype=dtype)
    f_nl_s = torch.empty((nzo - 1, nc), device=dev, dtype=dtype)
    has_s2_e = 1 if s2_edge_c is not None else 0
    s2_buf = s2_edge_c.contiguous() if s2_edge_c is not None else wet_int_cf.contiguous()

    lib.ogcm_kpp_vdiff_col(
        T.contiguous(), u_cell.contiguous(), v_cell.contiguous(),
        u_star_o.contiguous(), b0_sfc.contiguous(), wt_sfc.contiguous(), ws_sfc.contiguous(),
        wet_cf.contiguous(), wet_int_cf.contiguous(), h_c.contiguous(), dz_c_int.contiguous(),
        z_c.reshape(-1).contiguous(), z_int_m.reshape(-1).contiguous(),
        h_col_kpp.contiguous(), h_col_safe.contiguous(), f_abs.contiguous(),
        kv_bg.reshape(-1).contiguous(), kv_tide_num.contiguous(),
        kv_out, av_out, h_bl_out, f_nl_t, f_nl_s,
        [nzo, nc, has_s2_e, 0],
        [float(C.GRAVITY), float(C.RHO_SEAWATER), float(C.VON_KARMAN), float(kpp_ri_crit)],
        [float(kpp_kv_max), float(kpp_cs_nl), float(shear_ri_0), float(shear_nu_0)],
        [float(tidal_kv_max), float(kappa_v_conv), float(a_v_mom), float(t_ref_eos)],
        S.contiguous(),
        [float(s_ref_psu), float(eos_a0), float(eos_at), float(eos_az)],
        [float(eos_as), float(eos_b0), float(kpp_pp_tail_nu0), 0.0],
        s2_buf,
        threads=_launch_1d_128(nc)[0], group_size=128,
    )
    return kv_out, av_out, h_bl_out, f_nl_t, f_nl_s


def run_ogcm_pre_kpp_metal(
    lib: Any,
    T: torch.Tensor,
    S: torch.Tensor,
    t_comp: torch.Tensor,
    s_comp: torch.Tensor,
    sfc_t_ocean_ml: torch.Tensor,
    sfc_m_seaice: torch.Tensor,
    m_seaice_prev: torch.Tensor,
    r_coast: torch.Tensor,
    q_calve: torch.Tensor,
    evap_cell: torch.Tensor,
    precip_cell: torch.Tensor,
    sw_net_ocn: torch.Tensor,
    wet_cf: torch.Tensor,
    h_c_safe: torch.Tensor,
    dz_nom: torch.Tensor,
    z_c: torch.Tensor,
    frac_out_0: torch.Tensor,
    frac_sub: torch.Tensor,
    dt: float,
    apply_sw: bool,
    t_ref_eos: float,
    s_ref_psu: float,
    s_seaice_psu: float,
    eos_a0: float,
    eos_at: float,
    eos_az: float,
    eos_as: float,
    eos_b0: float,
    dm_swe_ice: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    nzo, nc = T.shape
    dev = T.device
    dtype = T.dtype
    T_out = torch.empty_like(T)
    S_out = torch.empty_like(S)
    t_comp_out = torch.empty_like(t_comp)
    s_comp_out = torch.empty_like(s_comp)
    rho_anom = torch.empty_like(T)
    p_baroc = torch.empty_like(T)
    sfc_flux3 = torch.empty((3, nc), device=dev, dtype=dtype)
    dm_swe_c = dm_swe_ice.contiguous() if dm_swe_ice is not None else torch.zeros_like(sfc_m_seaice)

    lib.ogcm_pre_kpp_col(
        T.contiguous(), S.contiguous(), t_comp.contiguous(), s_comp.contiguous(),
        sfc_t_ocean_ml.contiguous(), sfc_m_seaice.contiguous(), m_seaice_prev.contiguous(),
        r_coast.contiguous(), q_calve.contiguous(), evap_cell.contiguous(),
        precip_cell.contiguous(), sw_net_ocn.contiguous(),
        wet_cf.contiguous(), h_c_safe.contiguous(), dz_nom.reshape(-1).contiguous(),
        z_c.reshape(-1).contiguous(), frac_out_0.contiguous(), frac_sub.contiguous(),
        T_out, S_out, t_comp_out, s_comp_out, rho_anom, p_baroc, sfc_flux3,
        [nzo, nc, 1 if apply_sw else 0, 0],
        [float(dt), float(C.RHO_SEAWATER), float(C.CP_SEAWATER), float(C.GRAVITY)],
        [float(t_ref_eos), float(s_ref_psu), float(s_seaice_psu), float(eos_b0)],
        [float(eos_a0), float(eos_at), float(eos_az), float(eos_as)],
        dm_swe_c,
        threads=_launch_1d_128(nc)[0], group_size=128,
    )
    return T_out, S_out, t_comp_out, s_comp_out, sfc_flux3[0], sfc_flux3[1], sfc_flux3[2], rho_anom, p_baroc


_OGCM_GM_WS_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def run_ogcm_gm_bolus_edge_metal(
    lib: Any,
    mc: dict[str, Any],
    w_vor_edge: torch.Tensor,
    u_star: torch.Tensor,
    u_bt_mean: torch.Tensor,
    u_star_baro: torch.Tensor,
    rho_anom: torch.Tensor,
    T: torch.Tensor,
    z_c: torch.Tensor,
    dz_c_int: torch.Tensor,
    wet_int_cf: torch.Tensor,
    h_bl: torch.Tensor,
    h_e: torch.Tensor,
    h_e_safe: torch.Tensor,
    z_int_m: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    gm_scale_e: torch.Tensor | None,
    fk_coef_e: torch.Tensor | None,
    kappa_gm: float,
    gm_slope_max: float,
    eos_az: float,
    t_ref_eos: float,
    enable_scale_aware_gm: bool,
    enable_submeso: bool,
    enable_full_redi: bool,
    gm_slope_taper_c: float = 4.0e-3,
    gm_slope_taper_d: float = 1.0e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nzo, ne = u_star.shape
    nc = int(rho_anom.shape[1])
    dev = u_star.device
    dtype = u_star.dtype
    u_new = torch.empty_like(u_star)
    sx_int = torch.empty((max(nzo - 1, 1), ne), device=dev, dtype=dtype)
    h_u_edge = torch.empty_like(u_star)
    s2_edge_w = torch.empty((max(nzo - 1, 1), ne), device=dev, dtype=dtype) if enable_full_redi else torch.empty(1, device=dev, dtype=dtype)
    psi_key = (dev.type, resolve_device_index(dev), max(nzo - 1, 1), ne, dtype)
    psi_int = _OGCM_GM_WS_CACHE.get(psi_key)
    if psi_int is None:
        psi_int = torch.empty((max(nzo - 1, 1), ne), device=dev, dtype=dtype)
        if should_pin_gpu_workspace(dev, max(nzo - 1, 1) * nc):
            _cache_put(_OGCM_GM_WS_CACHE, psi_key, psi_int)
    dummy1 = torch.zeros(1, device=dev, dtype=dtype)
    gm_s = gm_scale_e.contiguous() if (enable_scale_aware_gm and gm_scale_e is not None) else dummy1
    fk_c = fk_coef_e.contiguous() if (enable_submeso and fk_coef_e is not None) else dummy1
    flags = ((1 if (enable_scale_aware_gm and gm_scale_e is not None) else 0) << 2) | (
        (1 if (enable_submeso and fk_coef_e is not None) else 0) << 1
    ) | (1 if enable_full_redi else 0)

    hes_c = h_e_safe.contiguous()
    wef_c = wet_ef.contiguous()
    t_gm1, gs256 = _launch_1d_256((nzo - 1) * ne)
    t_gm2, _ = _launch_1d_256(nzo * ne)
    if nzo >= 2:
        lib.ogcm_gm_slope_psi_edge(
            mc["c0"], mc["c1"], mc["inv_dc"], w_vor_edge.contiguous(),
            rho_anom.contiguous(), dz_c_int.contiguous(), wet_int_cf.contiguous(),
            h_bl.contiguous(), hes_c, z_int_m.reshape(-1).contiguous(),
            wef_c, wet_int_ef.contiguous(), gm_s, fk_c,
            sx_int, psi_int, s2_edge_w,
            [nzo, nc, ne, flags],
            [float(kappa_gm), float(gm_slope_max), float(C.GRAVITY / C.RHO_SEAWATER), float(gm_slope_taper_c)],
            T.contiguous(), z_c.reshape(-1).contiguous(),
            [float(C.RHO_SEAWATER * eos_az), float(t_ref_eos), float(gm_slope_taper_d), 0.0],
            threads=t_gm1, group_size=gs256,
        )
    lib.ogcm_gm_apply_edge(
        u_star.contiguous(), u_bt_mean.contiguous(), u_star_baro.contiguous(),
        h_e.contiguous(), hes_c, wef_c, psi_int,
        u_new, h_u_edge,
        [nzo, ne, 0, 0],
        threads=t_gm2, group_size=gs256,
    )
    return u_new, sx_int, h_u_edge, s2_edge_w


def run_crm_student_tile_update_metal(
    lib: Any,
    atmos_rho: torch.Tensor,
    stu_thm: torch.Tensor,
    stu_qv: torch.Tensor,
    stu_qc: torch.Tensor,
    stu_qi: torch.Tensor,
    stu_qp: torch.Tensor,
    stu_fcld: torch.Tensor,
    stu_u: torch.Tensor,
    stu_v: torch.Tensor,
    stu_rain: torch.Tensor,
    stu_snow: torch.Tensor,
    stu_fprec: torch.Tensor,
    score_cld: torch.Tensor | None,
    score_prec: torch.Tensor | None,
    rho_pre_0: torch.Tensor,
    dz_0: torch.Tensor,
    exner_0: torch.Tensor,
    shf_tile: torch.Tensor,
    evap_tile: torch.Tensor,
    dthm_cp: torch.Tensor | None,
    dqv_cp: torch.Tensor | None,
    u_gust: torch.Tensor | None,
    crm_rho: torch.Tensor,
    crm_thm: torch.Tensor,
    crm_qn: torch.Tensor,
    crm_qp: torch.Tensor,
    crm_qv: torch.Tensor,
    crm_qc: torch.Tensor,
    crm_qi: torch.Tensor,
    crm_u: torch.Tensor,
    crm_v: torch.Tensor,
    rain_3d: torch.Tensor,
    snow_3d: torch.Tensor,
    ny_t: int,
    nx_t: int,
    step_count: int,
    dt: float,
) -> None:
    nz, nc = atmos_rho.shape
    n_sub = int(ny_t * nx_t)
    dev = atmos_rho.device
    dtype = atmos_rho.dtype
    stu_1d = torch.stack([stu_rain, stu_snow, stu_fprec, rho_pre_0, dz_0, exner_0], dim=0).contiguous()
    dummy1 = torch.zeros(1, device=dev, dtype=dtype)
    has_sc = 1 if score_cld is not None else 0
    has_sp = 1 if score_prec is not None else 0
    has_cp = 1 if (dthm_cp is not None and dqv_cp is not None and u_gust is not None) else 0
    sc_buf = score_cld.reshape(nc, n_sub).contiguous() if score_cld is not None else dummy1
    sp_buf = score_prec.reshape(nc, n_sub).contiguous() if score_prec is not None else dummy1
    dt_cp_buf = dthm_cp.reshape(nc, n_sub).contiguous() if has_cp else dummy1
    dq_cp_buf = dqv_cp.reshape(nc, n_sub).contiguous() if has_cp else dummy1
    ug_buf = u_gust.reshape(nc, n_sub).contiguous() if has_cp else dummy1
    step_shift = int(step_count) // 12
    flags = (step_shift << 3) | (has_cp << 2) | (has_sp << 1) | has_sc
    use_simd_pack = (n_sub <= 32) and ((32 % n_sub) == 0)
    if use_simd_pack:
        c_per_tg = 32 // n_sub
        n_tg = (nc + c_per_tg - 1) // c_per_tg
        thr = (n_tg * 32,)
        grp = (32,)
    else:
        thr = (nc * n_sub,)
        grp = (n_sub,)
    lib.crm_student_tile_update_col(
        atmos_rho.contiguous(), stu_thm.contiguous(), stu_qv.contiguous(),
        stu_qc.contiguous(), stu_qi.contiguous(), stu_qp.contiguous(),
        stu_fcld.contiguous(), stu_u.contiguous(), stu_v.contiguous(),
        stu_1d, sc_buf, sp_buf,
        shf_tile.reshape(nc, n_sub).contiguous(),
        evap_tile.reshape(nc, n_sub).contiguous(),
        dt_cp_buf, dq_cp_buf, ug_buf,
        crm_rho, crm_thm, crm_qn, crm_qp, crm_qv, crm_qc, crm_qi, crm_u, crm_v,
        rain_3d, snow_3d,
        [nz, nc, (int(ny_t) << 16) | int(nx_t), flags],
        [float(dt), float(C.CP_D), 0.85, 0.0],
        threads=thr,
        group_size=grp,
    )


def run_crm_student_tile_fast_nonrad_metal(
    lib: Any,
    atmos_rho: torch.Tensor,
    stu_thm: torch.Tensor,
    stu_qv: torch.Tensor,
    stu_qc: torch.Tensor,
    stu_qi: torch.Tensor,
    stu_qp: torch.Tensor,
    stu_fcld: torch.Tensor,
    stu_u0: torch.Tensor,
    stu_v0: torch.Tensor,
    stu_rain: torch.Tensor,
    stu_snow: torch.Tensor,
    stu_fprec: torch.Tensor,
    score_cld: torch.Tensor | None,
    score_prec: torch.Tensor | None,
    rho_pre_0: torch.Tensor,
    dz_0: torch.Tensor,
    exner_0: torch.Tensor,
    buoy_cell: torch.Tensor,
    z_c: torch.Tensor,
    shf_tile: torch.Tensor,
    evap_tile: torch.Tensor,
    dthm_cp: torch.Tensor | None,
    dqv_cp: torch.Tensor | None,
    u_gust: torch.Tensor | None,
    crm_rho0: torch.Tensor,
    crm_thm0: torch.Tensor,
    crm_qn0: torch.Tensor,
    crm_qp0: torch.Tensor,
    crm_qv0: torch.Tensor,
    crm_qc0: torch.Tensor,
    crm_qi0: torch.Tensor,
    crm_u0: torch.Tensor,
    crm_v0: torch.Tensor,
    rain_3d: torch.Tensor,
    snow_3d: torch.Tensor,
    qn_mean_out: torch.Tensor,
    w_mean_io: torch.Tensor,
    ny_t: int,
    nx_t: int,
    nz_w: int,
    step_count: int,
    dt: float,
    *,
    only_means: bool = False,
) -> None:
    """Fused non-radiation student update: writes `k=0` tiles + exact column-mean `qn_mean` & AR(1) `w_mean`."""
    nz, nc = atmos_rho.shape
    n_sub = int(ny_t * nx_t)
    dev = atmos_rho.device
    dtype = atmos_rho.dtype
    stu_1d = torch.stack(
        [stu_rain, stu_snow, stu_fprec, rho_pre_0, dz_0, exner_0, buoy_cell, stu_u0, stu_v0],
        dim=0,
    ).contiguous()
    dummy1 = torch.zeros(1, device=dev, dtype=dtype)
    has_sc = 1 if score_cld is not None else 0
    has_sp = 1 if score_prec is not None else 0
    has_cp = 1 if (dthm_cp is not None and dqv_cp is not None and u_gust is not None) else 0
    only_m_i = 1 if only_means else 0
    sc_buf = score_cld.reshape(nc, n_sub).contiguous() if score_cld is not None else dummy1
    sp_buf = score_prec.reshape(nc, n_sub).contiguous() if score_prec is not None else dummy1
    cp_buf = (
        torch.stack(
            [dthm_cp.reshape(nc, n_sub), dqv_cp.reshape(nc, n_sub), u_gust.reshape(nc, n_sub)],
            dim=0,
        ).contiguous()
        if (has_cp and dthm_cp is not None and dqv_cp is not None and u_gust is not None)
        else dummy1
    )
    step_shift = int(step_count) // 12
    flags = (step_shift << 4) | (only_m_i << 3) | (has_cp << 2) | (has_sp << 1) | has_sc
    use_simd_pack = (n_sub <= 32) and ((32 % n_sub) == 0)
    if use_simd_pack:
        c_per_tg = 32 // n_sub
        n_tg = (nc + c_per_tg - 1) // c_per_tg
        thr = (n_tg * 32,)
        grp = (32,)
    else:
        thr = (nc * n_sub,)
        grp = (n_sub,)
    a_w = float(-math.expm1(-max(float(dt), 0.0) / 900.0))
    lib.crm_student_tile_fast_nonrad_col(
        atmos_rho.contiguous(),
        stu_thm.contiguous(),
        stu_qv.contiguous(),
        stu_qc.contiguous(),
        stu_qi.contiguous(),
        stu_qp.contiguous(),
        stu_fcld.contiguous(),
        z_c.contiguous(),
        stu_1d,
        sc_buf,
        sp_buf,
        shf_tile.reshape(nc, n_sub).contiguous(),
        evap_tile.reshape(nc, n_sub).contiguous(),
        cp_buf,
        crm_rho0,
        crm_thm0,
        crm_qn0,
        crm_qp0,
        crm_qv0,
        crm_qc0,
        crm_qi0,
        crm_u0,
        crm_v0,
        rain_3d,
        snow_3d,
        qn_mean_out,
        w_mean_io,
        [nz, nc, (int(ny_t) << 24) | (int(nx_t) << 16) | int(nz_w), flags],
        [float(dt), float(C.CP_D), 0.85, a_w],
        [float(max(int(nz_w), 1)), 0.0, 0.0, 0.0],
        threads=thr,
        group_size=grp,
    )


def run_crm_student_w_qke_nc_ni_metal(
    lib: Any,
    crm_qc: torch.Tensor,
    crm_qi: torch.Tensor,
    crm_qp: torch.Tensor,
    rain_3d: torch.Tensor,
    snow_3d: torch.Tensor,
    buoy_cell: torch.Tensor,
    z_c: torch.Tensor,
    qke_col: torch.Tensor,
    crm_w: torch.Tensor,
    crm_qke: torch.Tensor,
    dt: float,
    *,
    crm_nc: torch.Tensor | None = None,
    crm_ni: torch.Tensor | None = None,
    atmos_rho: torch.Tensor | None = None,
    atmos_thm: torch.Tensor | None = None,
    atmos_qv: torch.Tensor | None = None,
    exner_col: torch.Tensor | None = None,
    u0_host: torch.Tensor | None = None,
    v0_host: torch.Tensor | None = None,
    is_ocean: torch.Tensor | None = None,
    q_dust: torch.Tensor | None = None,
    ccn_aero: torch.Tensor | None = None,
    inp_bc: torch.Tensor | None = None,
) -> None:
    """Update student `crm.w`, `crm.qke`, and optional `crm.n_c`/`crm.n_i` in one fused pass."""
    from aoba.microphysics import (
        CCN_DUST_SCALE_CM3,
        CCN_LAND_BASE_CM3,
        CCN_OCEAN_BASE_CM3,
        CLOUD_DROPLET_CONC_CM3,
        INP_DUST_ENHANCE,
        INP_MIN_HET_M3,
    )

    nz, nc, ny_w, nx_w = crm_qc.shape
    nz_w = int(crm_w.shape[0])
    n_sub = int(ny_w * nx_w)
    dev = crm_qc.device
    dtype = crm_qc.dtype
    dummy1 = torch.zeros(1, device=dev, dtype=dtype)

    has_nc_ni = 1 if (
        crm_nc is not None
        and crm_ni is not None
        and atmos_rho is not None
        and atmos_thm is not None
        and atmos_qv is not None
        and exner_col is not None
    ) else 0
    has_dust = 1 if (has_nc_ni and q_dust is not None) else 0
    has_ccn = 1 if (has_nc_ni and ccn_aero is not None) else 0
    ccn_is_3d = 1 if (has_ccn and ccn_aero is not None and ccn_aero.ndim >= 2) else 0
    has_inp = 1 if (has_nc_ni and inp_bc is not None) else 0
    inp_is_3d = 1 if (has_inp and inp_bc is not None and inp_bc.ndim >= 2) else 0
    has_ocn = 1 if (has_nc_ni and has_ccn == 0 and is_ocean is not None) else 0

    rho_buf = atmos_rho.expand(nz, nc).contiguous() if has_nc_ni else dummy1
    thm_buf = atmos_thm.expand(nz, nc).contiguous() if has_nc_ni else dummy1
    qv_buf = atmos_qv.expand(nz, nc).contiguous() if has_nc_ni else dummy1
    ex_buf = exner_col.expand(nz, nc).contiguous() if has_nc_ni else dummy1
    u0_buf = u0_host.expand(nc).contiguous() if (has_ocn and u0_host is not None) else dummy1
    v0_buf = v0_host.expand(nc).contiguous() if (has_ocn and v0_host is not None) else dummy1
    if has_ocn and is_ocean is not None:
        ocn_buf = (is_ocean.to(dtype) if is_ocean.dtype != dtype else is_ocean).contiguous()
    else:
        ocn_buf = dummy1
    dust_buf = q_dust.contiguous() if (has_dust and q_dust is not None) else dummy1
    ccn_buf = ccn_aero.contiguous() if (has_ccn and ccn_aero is not None) else dummy1
    inp_buf = inp_bc.contiguous() if (has_inp and inp_bc is not None) else dummy1
    nc_buf = crm_nc if (has_nc_ni and crm_nc is not None) else dummy1
    ni_buf = crm_ni if (has_nc_ni and crm_ni is not None) else dummy1

    flags = (
        has_nc_ni
        | (has_dust << 1)
        | (has_ccn << 2)
        | (ccn_is_3d << 3)
        | (has_inp << 4)
        | (inp_is_3d << 5)
        | (has_ocn << 6)
    )
    use_simd_pack = (n_sub <= 32) and ((32 % n_sub) == 0)
    if use_simd_pack:
        c_per_tg = 32 // n_sub
        n_tg = (nc + c_per_tg - 1) // c_per_tg
        thr = (n_tg * 32,)
        grp = (32,)
    else:
        thr = (nc * n_sub,)
        grp = (n_sub,)

    a_w = float(-math.expm1(-max(float(dt), 0.0) / 900.0))
    alpha_n = float(-math.expm1(-max(float(dt), 0.0) / 1800.0))
    land_or_def = float(CCN_LAND_BASE_CM3 if has_ocn else CLOUD_DROPLET_CONC_CM3)

    lib.crm_student_w_qke_nc_ni_col(
        crm_qc.contiguous(),
        crm_qi.contiguous(),
        crm_qp.contiguous(),
        rain_3d.reshape(nc, n_sub).contiguous(),
        snow_3d.reshape(nc, n_sub).contiguous(),
        buoy_cell.contiguous(),
        z_c.contiguous(),
        qke_col.contiguous(),
        rho_buf,
        thm_buf,
        qv_buf,
        ex_buf,
        u0_buf,
        v0_buf,
        ocn_buf,
        dust_buf,
        ccn_buf,
        inp_buf,
        crm_w,
        crm_qke,
        nc_buf,
        ni_buf,
        [nz, nc, (nz_w << 16) | n_sub, flags],
        [a_w, alpha_n, float(CCN_OCEAN_BASE_CM3), land_or_def],
        [float(CCN_DUST_SCALE_CM3), float(INP_DUST_ENHANCE), float(INP_MIN_HET_M3), float(C.RV_OVER_RD)],
        threads=thr,
        group_size=grp,
    )


def run_surface_land_pre_bio_metal(
    lib: Any,
    t_sun_cur: torch.Tensor,
    t_sh_cur: torch.Tensor,
    t_gnd_cur: torch.Tensor,
    q_af_in: torch.Tensor,
    c_h_land: torch.Tensor,
    wind_eff_land: torch.Tensor,
    u_star_land: torch.Tensor,
    pb_const: torch.Tensor,
    pb_out: torch.Tensor,
) -> None:
    n_tot = int(t_sun_cur.numel())
    lib.surface_land_pre_bio_col(
        t_sun_cur.contiguous(), t_sh_cur.contiguous(), t_gnd_cur.contiguous(),
        q_af_in.contiguous(), c_h_land.contiguous(), wind_eff_land.contiguous(),
        u_star_land.contiguous(), pb_const, pb_out,
        n_tot,
        [float(C.GRAVITY), float(C.VON_KARMAN), float(C.EPS_WATER), float(C.E_TRIPLE)],
        [float(C.T_FREEZE), float(C.T_ICE_ALL), float(C.T_LIQ_ALL), 0.0],
        threads=n_tot,
    )


def run_surface_land_newton_jac_metal(
    lib: Any,
    jac_const: torch.Tensor,
    pb_out: torch.Tensor,
    t_sun_cur: torch.Tensor,
    t_sh_cur: torch.Tensor,
    t_gnd_cur: torch.Tensor,
    gsw_sun: torch.Tensor,
    gsw_sh: torch.Tensor,
    prev_dt_sun: torch.Tensor,
    prev_dt_sh: torch.Tensor,
    prev_dt_gnd: torch.Tensor,
    jac_out: torch.Tensor,
    dt: float,
    eps_g: float,
    apply_damping: bool,
    write_full_diag: bool,
) -> None:
    n_tot = int(t_sun_cur.numel())
    lib.surface_land_newton_jac_col(
        jac_const, pb_out,
        t_sun_cur.contiguous(), t_sh_cur.contiguous(), t_gnd_cur.contiguous(),
        gsw_sun.contiguous(), gsw_sh.contiguous(),
        prev_dt_sun.contiguous(), prev_dt_sh.contiguous(), prev_dt_gnd.contiguous(),
        jac_out,
        [n_tot, 1 if apply_damping else 0, 1 if write_full_diag else 0, 0],
        [float(dt), float(eps_g), float(C.STEFAN_BOLTZMANN), float(C.T_FREEZE)],
        [float(C.L_V0), float(C.L_S0), 0.0, 0.0],
        threads=n_tot,
    )


def run_surface_ocean_seaice_post_metal(
    lib: Any,
    t_ocean_ml: torch.Tensor,
    t_ocean_ml_comp: torch.Tensor,
    h_ocean_ml: torch.Tensor,
    m_seaice: torch.Tensor,
    t_seaice: torch.Tensor,
    swe_seaice: torch.Tensor,
    f_ice: torch.Tensor,
    qsat_ow: torch.Tensor,
    qsat_si: torch.Tensor,
    ga_h_o: torch.Tensor,
    ga_q_o: torch.Tensor,
    rho_sfc: torch.Tensor,
    cp_air: torch.Tensor,
    t_air_sfc: torch.Tensor,
    qv_1: torch.Tensor,
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    lw_down: torch.Tensor,
    precip_snow: torch.Tensor,
    mu0: torch.Tensor,
    dt: float,
    emiss_ocn: float,
    rho_snow: float,
    alb_si_v: float,
    alb_si_n: float,
    alb_sn_v: float,
    alb_sn_n: float,
    bc_snow: torch.Tensor | None = None,
    dust_snow: torch.Tensor | None = None,
    t_seaice_layers: torch.Tensor | None = None,
    s_ocean_ml: torch.Tensor | None = None,
    f_pond: torch.Tensor | None = None,
    return_f_pond: bool = False,
    u_star_ocean: torch.Tensor | None = None,
    c_h_ice_ocn: float = 0.0012,
    cool_skin_max_k: float = 0.60,
    return_subl: bool = False,
    snicar_bc_abs: float = 2.0e5,
    snicar_dust_abs: float = 2.0e2,
    alb_si_cold_v: float | None = None,
    alb_si_cold_n: float | None = None,
) -> tuple[torch.Tensor, ...]:
    orig_shape = t_ocean_ml.shape
    n_tot = int(t_ocean_ml.numel())
    ocn_out = torch.empty((14, n_tot), device=t_ocean_ml.device, dtype=t_ocean_ml.dtype)
    has_imp = 1 if (bc_snow is not None or dust_snow is not None) else 0
    z_imp = torch.zeros_like(t_ocean_ml.view(n_tot)) if has_imp else t_ocean_ml.view(n_tot)
    bc_buf = bc_snow.contiguous() if bc_snow is not None else z_imp
    du_buf = dust_snow.contiguous() if dust_snow is not None else z_imp
    has_layers = 1 if t_seaice_layers is not None else 0
    layers_buf = t_seaice_layers.reshape(3, n_tot).contiguous() if t_seaice_layers is not None else t_ocean_ml.view(n_tot)
    aux_flags = (1 if s_ocean_ml is not None else 0) | (2 if f_pond is not None else 0) | (4 if u_star_ocean is not None else 0)
    sal_row = s_ocean_ml.reshape(n_tot) if s_ocean_ml is not None else torch.full((n_tot,), 34.7, device=t_ocean_ml.device, dtype=t_ocean_ml.dtype)
    pond_row = f_pond.reshape(n_tot) if f_pond is not None else torch.zeros((n_tot,), device=t_ocean_ml.device, dtype=t_ocean_ml.dtype)
    ustar_row = u_star_ocean.reshape(n_tot) if u_star_ocean is not None else torch.zeros((n_tot,), device=t_ocean_ml.device, dtype=t_ocean_ml.dtype)
    aux_2_buf = torch.stack([sal_row, pond_row, ustar_row], dim=0).contiguous()
    rad_5 = torch.stack(
        [
            sw1_dir_down.reshape(n_tot),
            sw1_dif_down.reshape(n_tot),
            sw2_dir_down.reshape(n_tot),
            sw2_dif_down.reshape(n_tot),
            lw_down.reshape(n_tot),
        ],
        dim=0,
    ).contiguous()
    lib.surface_ocean_seaice_post_col(
        t_ocean_ml.contiguous(), t_ocean_ml_comp.contiguous(), h_ocean_ml.contiguous(),
        m_seaice.contiguous(), t_seaice.contiguous(), swe_seaice.contiguous(),
        f_ice.contiguous(), qsat_ow.contiguous(), qsat_si.contiguous(),
        ga_h_o.contiguous(), ga_q_o.contiguous(), rho_sfc.contiguous(),
        cp_air.contiguous(), t_air_sfc.contiguous(), qv_1.contiguous(),
        rad_5, precip_snow.contiguous(), mu0.contiguous(),
        bc_buf, du_buf, layers_buf,
        ocn_out, [n_tot, has_imp, has_layers, aux_flags],
        [float(dt), float(emiss_ocn), float(C.STEFAN_BOLTZMANN), float(C.T_FREEZE)],
        [float(C.T_FREEZE_OCEAN), float(C.L_V0), float(C.L_S0), float(C.L_F0)],
        [float(C.RHO_SEAWATER), float(C.CP_SEAWATER), float(C.RHO_SEAICE), float(C.K_THERM_SEAICE)],
        [float(rho_snow), float(C.K_THERM_SNOW), float(alb_si_v), float(alb_si_n)],
        [float(alb_sn_v), float(alb_sn_n), 2106.0, float(c_h_ice_ocn)],
        aux_2_buf,
        [float(C.GRAVITY), float(cool_skin_max_k), float(snicar_bc_abs), float(snicar_dust_abs)],
        [float(alb_si_v if alb_si_cold_v is None else alb_si_cold_v), float(alb_si_n if alb_si_cold_n is None else alb_si_cold_n), 0.0, 0.0],
        threads=n_tot,
    )
    res_9 = tuple(ocn_out[k].view(orig_shape) for k in range(9))
    layers_out = ocn_out[9:12].view((3,) + orig_shape)
    res = res_9 + (layers_out,)
    if return_f_pond:
        res = res + (ocn_out[12].view(orig_shape),)
    if return_subl:
        res = res + (ocn_out[13].view(orig_shape),)
    return res


def run_crm_distill_extract_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_p: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dz_c: torch.Tensor,
    dthm_ls: torch.Tensor,
    dqn_ls: torch.Tensor,
    q_rad: torch.Tensor,
    shf: torch.Tensor,
    lhf: torch.Tensor,
    u_star: torch.Tensor,
    tau_x: torch.Tensor,
    tau_y: torch.Tensor,
    is_ocean: torch.Tensor,
    f_cor: torch.Tensor,
    struct_mat: torch.Tensor,
    dt: float,
    ccn_aero_m3: torch.Tensor | None = None,
    q_dust: torch.Tensor | None = None,
    inp_bc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz, n_col = rho_d.shape
    dev = rho_d.device
    dtype = rho_d.dtype
    d_in = 17 * nz + 23
    dummy1 = torch.zeros(1, device=dev, dtype=dtype)
    has_ccn = 1 if ccn_aero_m3 is not None else 0
    has_dust = 1 if q_dust is not None else 0
    has_inp_bc = 1 if inp_bc is not None else 0
    ccn_is_1d = 1 if (ccn_aero_m3 is not None and ccn_aero_m3.ndim == 1) else 0
    flags = has_ccn | (has_dust << 1) | (has_inp_bc << 2) | (ccn_is_1d << 3)
    sfc_7 = torch.stack([shf, lhf, u_star, tau_x, tau_y, is_ocean.to(dtype), f_cor], dim=0).contiguous()
    x_out = torch.empty((n_col, d_in), device=dev, dtype=dtype)
    exner_out = torch.empty((nz, n_col), device=dev, dtype=dtype)
    temp_out = torch.empty((nz, n_col), device=dev, dtype=dtype)
    n_grp = (n_col + 31) // 32
    lib.crm_distill_extract_col(
        rho_d.contiguous(), theta_m.contiguous(), q_v.contiguous(),
        q_c.contiguous(), q_i.contiguous(), q_p.contiguous(),
        u.contiguous(), v.contiguous(), dz_c.contiguous(),
        dthm_ls.contiguous(), dqn_ls.contiguous(), q_rad.contiguous(),
        sfc_7, struct_mat.contiguous(),
        x_out, exner_out, temp_out,
        [nz, n_col, d_in, flags],
        [float(dt), float(C.P_REF), float(C.R_D), float(C.GAMMA_D)],
        [float(C.KAPPA_D), float(C.RV_OVER_RD), float(C.EPS_WATER), float(C.E_TRIPLE)],
        [float(C.T_FREEZE), float(C.T_ICE_ALL), float(C.T_LIQ_ALL), 0.0],
        [float(C.L_V0 / C.CP_D), float(C.L_S0 / C.CP_D), 0.0, 0.0],
        ccn_aero_m3.to(device=dev, dtype=dtype).contiguous() if ccn_aero_m3 is not None else dummy1,
        q_dust.to(device=dev, dtype=dtype).contiguous() if q_dust is not None else dummy1,
        inp_bc.to(device=dev, dtype=dtype).contiguous() if inp_bc is not None else dummy1,
        threads=(n_grp * 32,),
        group_size=(32,),
    )
    return x_out, exner_out, temp_out


def run_crm_distill_closure_metal(
    lib: Any,
    raw_prof: torch.Tensor,
    raw_scal: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    exner: torch.Tensor,
    temp_sfc: torch.Tensor,
    thm_post_ls: torch.Tensor,
    qn_post_ls: torch.Tensor,
    qp_pre: torch.Tensor,
    qc_pre: torch.Tensor,
    qi_pre: torch.Tensor,
    u_pre: torch.Tensor,
    v_pre: torch.Tensor,
    shf: torch.Tensor,
    evap: torch.Tensor,
    tau_x: torch.Tensor,
    tau_y: torch.Tensor,
    dt: float,
    is_soa: bool = False,
    buoy_flux_sfc: torch.Tensor | None = None,
    m_org: torch.Tensor | None = None,
    want_flux: bool = False,
    k_top_crm: int | None = None,
    clos_params: torch.Tensor | None = None,
    clos_mod: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    nz, n_col = rho_d.shape
    dev = rho_d.device
    dtype = rho_d.dtype
    kl = nz if k_top_crm is None else max(1, min(int(k_top_crm), nz))
    kl_flag = 0 if kl >= nz else kl
    n_prof = int(raw_prof.shape[0] if is_soa else raw_prof.shape[1])
    flags_z = (1 if is_soa else 0) | (kl_flag << 8) | ((n_prof & 0xFF) << 16)
    buoy_in = buoy_flux_sfc if buoy_flux_sfc is not None else torch.zeros_like(shf)
    morg_in = m_org if m_org is not None else torch.zeros_like(shf)
    sfc_7 = torch.stack([temp_sfc, shf, evap, tau_x, tau_y, buoy_in, morg_in], dim=0).contiguous()
    out_prof = torch.empty((12, nz, n_col), device=dev, dtype=dtype)
    out_scal = torch.empty((3, n_col), device=dev, dtype=dtype)
    out_flux = torch.empty((15, nz, n_col) if want_flux else (1,), device=dev, dtype=dtype)
    lib.crm_distill_closure_col(
        raw_prof.contiguous(), raw_scal.contiguous(),
        rho_d.contiguous(), dz_c.contiguous(), exner.contiguous(),
        thm_post_ls.contiguous(), qn_post_ls.contiguous(),
        qp_pre.contiguous(), qc_pre.contiguous(), qi_pre.contiguous(),
        u_pre.contiguous(), v_pre.contiguous(), sfc_7,
        out_prof, out_scal,
        [nz, n_col, flags_z, 1 if want_flux else 0],
        [float(dt), float(C.CP_D), float(C.L_V0), float(C.L_F0)],
        [float(C.RV_OVER_RD), float(C.P_REF), float(C.T_FREEZE), float(C.EPS_WATER)],
        [float(C.R_V), float(C.E_TRIPLE), float(C.T_ICE_ALL), float(C.T_FREEZE - C.T_ICE_ALL)],
        out_flux,
        threads=n_col,
    )
    out = {
        "theta_m": out_prof[0],
        "q_n": out_prof[1],
        "q_p": out_prof[2],
        "q_v": out_prof[3],
        "q_c": out_prof[4],
        "q_i": out_prof[5],
        "u": out_prof[6],
        "v": out_prof[7],
        "precip_rain": out_scal[0],
        "precip_snow": out_scal[1],
        "f_cld": out_prof[8],
        "f_prec": out_scal[2],
    }
    if want_flux:
        out["water_flux"] = out_flux
    return out


def run_rad_distill_extract_metal(
    lib: Any,
    pres_c: torch.Tensor,
    temp_c: torch.Tensor,
    dz_c: torch.Tensor,
    rho_d_c: torch.Tensor,
    qv_c: torch.Tensor,
    qc_c: torch.Tensor,
    qi_c: torch.Tensor,
    t_sfc: torch.Tensor,
    alb_vd: torch.Tensor,
    alb_vf: torch.Tensor,
    alb_nd: torch.Tensor,
    alb_nf: torch.Tensor,
    emiss_sfc: torch.Tensor,
    mu0: torch.Tensor,
    s_toa: torch.Tensor,
    co2_f: float,
    ch4_f: float,
    n2o_f: float,
    cfc12_f: float = 0.0,
    o3_vmr_c: torch.Tensor | None = None,
    q_dust_c: torch.Tensor | None = None,
    tau_aero_sw_c: torch.Tensor | None = None,
    tau_aero_abs_sw_c: torch.Tensor | None = None,
    asym_aero_sw_c: torch.Tensor | None = None,
    tau_aero_lw_c: torch.Tensor | None = None,
    re_liq_c: float | torch.Tensor | None = None,
    re_ice_c: float | torch.Tensor | None = None,
    cell_sub: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz, m_col = pres_c.shape
    dev = pres_c.device
    dtype = pres_c.dtype
    d_in = 14 * nz + 16
    dummy1 = torch.zeros(1, device=dev, dtype=dtype)
    cs = max(int(cell_sub), 1)
    has_o3 = 1 if o3_vmr_c is not None else 0
    has_dust = 1 if q_dust_c is not None else 0
    has_aero = 1 if tau_aero_sw_c is not None else 0
    has_abs_sw = 1 if tau_aero_abs_sw_c is not None else 0
    has_asym_sw = 1 if asym_aero_sw_c is not None else 0
    has_aero_lw = 1 if tau_aero_lw_c is not None else 0
    has_rel_arr = 1 if isinstance(re_liq_c, torch.Tensor) else 0
    has_rei_arr = 1 if isinstance(re_ice_c, torch.Tensor) else 0
    log_re_l_s = (
        0.0
        if (re_liq_c is None or isinstance(re_liq_c, torch.Tensor))
        else math.log(min(max(float(re_liq_c), 2.0), 60.0) / 10.0)
    )
    log_re_i_s = (
        0.0
        if (re_ice_c is None or isinstance(re_ice_c, torch.Tensor))
        else math.log(min(max(float(re_ice_c), 5.0), 200.0) / 30.0)
    )
    dz_cell = 1 if (cs > 1 and int(dz_c.shape[1]) * cs == m_col) else 0
    o3_cell = 1 if (o3_vmr_c is not None and cs > 1 and int(o3_vmr_c.shape[1]) * cs == m_col) else 0
    dust_cell = 1 if (q_dust_c is not None and cs > 1 and int(q_dust_c.shape[1]) * cs == m_col) else 0
    aero_cell = 1 if (tau_aero_sw_c is not None and cs > 1 and int(tau_aero_sw_c.shape[1]) * cs == m_col) else 0
    abs_cell = 1 if (tau_aero_abs_sw_c is not None and cs > 1 and int(tau_aero_abs_sw_c.shape[1]) * cs == m_col) else 0
    asym_cell = 1 if (asym_aero_sw_c is not None and cs > 1 and int(asym_aero_sw_c.shape[1]) * cs == m_col) else 0
    alw_cell = 1 if (tau_aero_lw_c is not None and cs > 1 and int(tau_aero_lw_c.shape[1]) * cs == m_col) else 0
    rel_cell = 1 if (isinstance(re_liq_c, torch.Tensor) and cs > 1 and int(re_liq_c.shape[1]) * cs == m_col) else 0
    rei_cell = 1 if (isinstance(re_ice_c, torch.Tensor) and cs > 1 and int(re_ice_c.shape[1]) * cs == m_col) else 0
    flags = (
        (cs << 20)
        | (rei_cell << 16)
        | (rel_cell << 15)
        | (alw_cell << 14)
        | (asym_cell << 13)
        | (abs_cell << 12)
        | (has_rei_arr << 11)
        | (has_rel_arr << 10)
        | (has_aero_lw << 9)
        | (has_asym_sw << 8)
        | (has_abs_sw << 7)
        | (aero_cell << 6)
        | (dust_cell << 5)
        | (o3_cell << 4)
        | (dz_cell << 3)
        | (has_aero << 2)
        | (has_dust << 1)
        | has_o3
    )
    sfc_8 = torch.stack([t_sfc, alb_vd, alb_vf, alb_nd, alb_nf, emiss_sfc, mu0, s_toa], dim=0).contiguous()
    x_out = torch.empty((m_col, d_in), device=dev, dtype=dtype)
    cp_layer = torch.empty((nz, m_col), device=dev, dtype=dtype)
    s_inc = torch.empty((m_col,), device=dev, dtype=dtype)
    n_thr = ((m_col + 31) // 32) * 32
    lib.rad_distill_extract_col(
        pres_c.contiguous(), temp_c.contiguous(), dz_c.contiguous(),
        rho_d_c.contiguous(), qv_c.contiguous(), qc_c.contiguous(), qi_c.contiguous(),
        o3_vmr_c.contiguous() if o3_vmr_c is not None else dummy1,
        q_dust_c.contiguous() if q_dust_c is not None else dummy1,
        tau_aero_sw_c.contiguous() if tau_aero_sw_c is not None else dummy1,
        sfc_8, x_out, cp_layer, s_inc,
        [nz, m_col, d_in, flags],
        [float(C.CP_D), float(C.CP_V), float(co2_f), float(ch4_f)],
        [float(n2o_f), float(cfc12_f), float(log_re_l_s), float(log_re_i_s)],
        tau_aero_abs_sw_c.contiguous() if tau_aero_abs_sw_c is not None else dummy1,
        asym_aero_sw_c.contiguous() if asym_aero_sw_c is not None else dummy1,
        tau_aero_lw_c.contiguous() if tau_aero_lw_c is not None else dummy1,
        re_liq_c.to(device=dev, dtype=dtype).contiguous() if isinstance(re_liq_c, torch.Tensor) else dummy1,
        re_ice_c.to(device=dev, dtype=dtype).contiguous() if isinstance(re_ice_c, torch.Tensor) else dummy1,
        threads=(n_thr,),
        group_size=(32,),
    )
    return x_out, cp_layer, s_inc


def run_rad_distill_closure_metal(
    lib: Any,
    raw_qrad: torch.Tensor,
    raw_scal: torch.Tensor,
    cp_layer: torch.Tensor,
    s_inc: torch.Tensor,
    alb_vd: torch.Tensor,
    alb_vf: torch.Tensor,
    alb_nd: torch.Tensor,
    alb_nf: torch.Tensor,
    emiss_sfc: torch.Tensor,
    t_sfc: torch.Tensor,
    mu0: torch.Tensor | None = None,
    *,
    raw_qb: torch.Tensor | None = None,
    raw_sb: torch.Tensor | None = None,
    unc_out: torch.Tensor | None = None,
    clos_params: torch.Tensor | None = None,
    t_col_max: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    nz, m_col = cp_layer.shape
    dev = cp_layer.device
    dtype = cp_layer.dtype
    t_max_eff = torch.maximum(t_sfc, t_col_max) if t_col_max is not None else t_sfc
    ctx_8 = torch.stack([s_inc, alb_vd, alb_vf, alb_nd, alb_nf, emiss_sfc, t_sfc, t_max_eff], dim=0).contiguous()
    q_rad_out = torch.empty((nz, m_col), device=dev, dtype=dtype)
    scal_out = torch.empty((7, m_col), device=dev, dtype=dtype)
    has_ens = (raw_qb is not None) and (raw_sb is not None)
    qb_in = raw_qb.contiguous() if raw_qb is not None else s_inc
    sb_in = raw_sb.contiguous() if raw_sb is not None else s_inc
    unc_buf = unc_out if unc_out is not None else (torch.empty((m_col,), device=dev, dtype=dtype) if has_ens else s_inc)
    th, gs = _launch_1d_256(m_col)
    lib.rad_distill_closure_col(
        raw_qrad.contiguous(), raw_scal.contiguous(), cp_layer.contiguous(), ctx_8,
        qb_in, sb_in,
        q_rad_out, scal_out, unc_buf,
        [nz, m_col, 1 if has_ens else 0, 0],
        [float(C.STEFAN_BOLTZMANN), float(1.0 / C.SECONDS_PER_DAY), 0.0, 0.0],
        threads=th, group_size=gs,
    )
    out = {
        "q_rad": q_rad_out,
        "sw1_dir": scal_out[0],
        "sw1_dif": scal_out[1],
        "sw2_dir": scal_out[2],
        "sw2_dif": scal_out[3],
        "lw_dn": scal_out[4],
        "olr": scal_out[5],
        "asr": scal_out[6],
    }
    if has_ens:
        out["unc"] = unc_buf
    return out


def run_ozone_pert_metal(
    lib: Any,
    o3_vmr: torch.Tensor,
    pres_c: torch.Tensor,
    temp_c: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    mu0: torch.Tensor,
    dt: float,
    ecl_ppbv: float,
    uv_j_o2_scale: float,
    volc_sad_um2_cm3: torch.Tensor | None,
    n2o_ppmv: float,
    nox_vmr_3d: torch.Tensor | None,
    z_c: torch.Tensor | None,
    forcing_4: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz, nc = pres_c.shape
    dev = pres_c.device
    o3_io = o3_vmr.contiguous().clone()
    dummy = pres_c
    flags = 0
    if volc_sad_um2_cm3 is not None:
        flags |= 1
    if nox_vmr_3d is not None:
        flags |= 4
    if z_c is not None:
        flags |= 8
    if forcing_4 is not None:
        flags |= 16
        f4_b = forcing_4.to(device=dev, dtype=torch.float32).reshape(4).contiguous()
    else:
        f4_b = dummy
    tco_out = torch.empty((nc,), device=dev, dtype=torch.float32)
    sfc_out = torch.empty((nc,), device=dev, dtype=torch.float32)
    from aoba import ozone_chemistry as _oz

    lib.ozone_pert_col(
        o3_io, pres_c.contiguous(), temp_c.contiguous(), rho_d.contiguous(), dz_c.contiguous(),
        mu0.contiguous(),
        volc_sad_um2_cm3.contiguous() if volc_sad_um2_cm3 is not None else dummy,
        nox_vmr_3d.contiguous() if nox_vmr_3d is not None else dummy,
        z_c.contiguous() if z_c is not None else dummy,
        tco_out, sfc_out,
        [nz, nc, flags, 0],
        [float(dt), max(float(ecl_ppbv), 0.1) / 3.5, float(uv_j_o2_scale) - 1.0, max(float(n2o_ppmv), 0.01) / 0.273],
        [float(C.O2_MIXING_RATIO), float(_oz.K_BOLTZMANN), float(_oz.M_AIR_KG_MOLEC), float(_oz.DU_MOLEC_CM2)],
        f4_b,
        threads=nc,
    )
    return o3_io, tco_out, sfc_out


def run_meso_nox_nlc_metal(
    lib: Any,
    q_nox: torch.Tensor,
    pres_c: torch.Tensor,
    temp_c: torch.Tensor,
    rho_d: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    q_v: torch.Tensor,
    mu0: torch.Tensor,
    lat_cell: torch.Tensor,
    precip_cell: torch.Tensor,
    dt: float,
    n2o_ppmv: float,
    lnox_cell_kgn_m2s: torch.Tensor | None,
    sprite_nox_mol_m2s: torch.Tensor | None,
    sprite_z_init_km: torch.Tensor | None,
    sprite_z_stop_km: torch.Tensor | None,
    solar_uv_scale: float,
    k_meso_start: int,
    forcing_4: torch.Tensor | None = None,
    j_no_phot_max_s: float = 4.5e-6,
    epp_nox_polar_mol_m2s: float = 1.2e12,
    nlc_s_ice_crit: float = 1.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz, nc = pres_c.shape
    dev = pres_c.device
    ks = max(0, min(int(k_meso_start), max(nz - 1, 0)))
    q_io = q_nox.contiguous().clone()
    d1 = mu0.contiguous()
    flags = 0
    if lnox_cell_kgn_m2s is not None:
        flags |= 1
    if sprite_nox_mol_m2s is not None:
        flags |= 2
    if sprite_z_init_km is not None:
        flags |= 4
    if sprite_z_stop_km is not None:
        flags |= 8
    if forcing_4 is not None:
        flags |= 16
        f4_b = forcing_4.to(device=dev, dtype=torch.float32).reshape(4).contiguous()
    else:
        f4_b = d1
    diag_out = torch.empty((4, nc), device=dev, dtype=torch.float32)
    lib.meso_nox_nlc_col(
        q_io, pres_c.contiguous(), temp_c.contiguous(), rho_d.contiguous(),
        z_c.contiguous(), dz_c.contiguous(), q_v.contiguous(),
        d1, lat_cell.contiguous(), precip_cell.contiguous(),
        lnox_cell_kgn_m2s.contiguous() if lnox_cell_kgn_m2s is not None else d1,
        sprite_nox_mol_m2s.contiguous() if sprite_nox_mol_m2s is not None else d1,
        sprite_z_init_km.contiguous() if sprite_z_init_km is not None else d1,
        sprite_z_stop_km.contiguous() if sprite_z_stop_km is not None else d1,
        diag_out,
        [nz, nc, ks, flags],
        [float(dt), max(float(n2o_ppmv), 0.01) / 0.273, float(solar_uv_scale), 0.0],
        f4_b,
        [float(j_no_phot_max_s), float(epp_nox_polar_mol_m2s), float(nlc_s_ice_crit), 0.0],
        threads=nc,
    )
    return q_io, diag_out[0], diag_out[1], diag_out[2], diag_out[3]


_MESO_TOPO_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}


def run_meso_mol_diff_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    u_edge: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    temp_c: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    dt: float,
    k_start: int,
    prandtl_mol: float,
    edges_on_cell: torch.Tensor | None = None,
    area_e: torch.Tensor | None = None,
    area_c: torch.Tensor | None = None,
    edge_sign_on_cell: torch.Tensor | None = None,
    cp_d: float = 1004.64,
    *,
    in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz, nc = rho_d.shape
    ne = u_edge.shape[1]
    ks = max(0, min(int(k_start), nz - 3))
    nz_s = nz - ks
    if nz_s < 3 or nz_s > 64:
        raise ValueError(f"meso_mol_diff supports 3 <= nz - k_start <= 64, got {nz_s}")
    dev = rho_d.device
    t_is_slice = 1 if int(temp_c.shape[0]) == nz_s and nz_s != nz else 0
    if in_place and theta_m.is_contiguous() and u_edge.is_contiguous():
        thm_io = theta_m
        ue_io = u_edge
    else:
        thm_io = theta_m.contiguous().clone()
        ue_io = u_edge.contiguous().clone()
    nu_c = torch.empty((nz_s, nc), device=dev, dtype=torch.float32)
    rho_c = rho_d.contiguous()
    dz_cc = dz_c.contiguous()
    temp_cc = temp_c.contiguous()
    want_ke = (edges_on_cell is not None) and (area_e is not None) and (area_c is not None)
    thm_orig_for_ke = (
        (thm_io[ks:].contiguous().clone() if (t_is_slice or in_place) else thm_io.clone())
        if want_ke
        else thm_io
    )
    thm_ke_slice = 1 if (want_ke and (t_is_slice or in_place)) else 0
    du2_e = torch.empty((nz_s if want_ke else 1, ne), device=dev, dtype=torch.float32)

    topo_key = (
        dev.type,
        resolve_device_index(dev),
        int(c0.data_ptr()),
        int(c0.numel()),
        int(edges_on_cell.data_ptr()) if edges_on_cell is not None else 0,
        bool(want_ke),
    )
    topo = _MESO_TOPO_CACHE.get(topo_key)
    if topo is None or topo[0].device != dev:
        c0_i32 = c0.to(torch.int32).contiguous()
        c1_i32 = c1.to(torch.int32).contiguous()
        if want_ke:
            assert edges_on_cell is not None and area_e is not None and area_c is not None
            eoc_i32 = edges_on_cell.to(torch.int32).contiguous()
            esgn_f = (
                edge_sign_on_cell.to(torch.float32).contiguous()
                if edge_sign_on_cell is not None
                else torch.empty((1,), device=dev, dtype=torch.float32)
            )
            ae_f = area_e.to(torch.float32).contiguous()
            ac_f = area_c.to(torch.float32).contiguous()
        else:
            eoc_i32 = esgn_f = ae_f = ac_f = c0_i32
        topo = (c0_i32, c1_i32, eoc_i32, esgn_f, ae_f, ac_f)
        _cache_put(_MESO_TOPO_CACHE, topo_key, topo, limit=128)
    c0_i32, c1_i32, eoc_i32, esgn_f, ae_f, ac_f = topo

    th_c, gs_c = _launch_1d_256(nc)
    th_e, gs_e = _launch_1d_256(ne)
    lib.meso_mol_diff_cell_col(
        rho_c, thm_io, z_c.contiguous(), dz_cc, temp_cc, nu_c,
        [nz, nc, ks, nz_s | (t_is_slice << 16)], [float(dt), 1.0 / float(prandtl_mol), 0.0, 0.0],
        threads=th_c, group_size=gs_c,
    )
    lib.meso_mol_diff_edge_col(
        c0_i32, c1_i32,
        rho_c, dz_cc, nu_c, ue_io, du2_e,
        [nc, ne, ks, nz_s | ((1 << 16) if want_ke else 0)], float(dt),
        threads=th_e, group_size=gs_e,
    )
    if want_ke:
        has_esgn = 1 if edge_sign_on_cell is not None else 0
        # Wait: when t_is_slice==0 and in_place==1, temp_c has [nz, nc] while thm_orig_for_ke has [nz_s, nc]!
        # Pass temp_ke = temp_cc[ks:].contiguous() when thm_ke_slice==1 and t_is_slice==0 so both match [nz_s, nc]!
        temp_ke = temp_cc[ks:].contiguous() if (thm_ke_slice == 1 and t_is_slice == 0) else temp_cc
        th_k, gs_k = _launch_1d_256(nz_s * nc)
        lib.meso_mol_ke_heat_cell(
            eoc_i32,
            esgn_f if has_esgn else du2_e,
            ae_f,
            ac_f,
            du2_e,
            rho_c,
            dz_cc,
            temp_ke,
            thm_orig_for_ke,
            thm_io,
            [nc, ne, ks, nz_s | (has_esgn << 16) | (thm_ke_slice << 17)],
            1.0 / float(cp_d),
            threads=th_k, group_size=gs_k,
        )
    return thm_io, ue_io


def run_water_isotopes_metal(
    lib: Any,
    q_n_18o: torch.Tensor,
    q_n_hdo: torch.Tensor,
    d18o_precip: torch.Tensor,
    dd_precip: torch.Tensor,
    d18o_snow: torch.Tensor,
    dd_snow: torch.Tensor,
    snow_iso_weight: torch.Tensor,
    q_n: torch.Tensor,
    temp_c: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    t_sfc: torch.Tensor,
    evap_cell: torch.Tensor,
    rain_cell: torch.Tensor,
    snow_cell: torch.Tensor,
    dt: float,
    rh_sfc: torch.Tensor | None,
    u10_cell: torch.Tensor | None,
    lai_cell: torch.Tensor | None,
    surf_ocean_id: int,
    kappa_drop_18o: float,
    kappa_drop_hdo: float,
    k_kin_18o_smooth: float = 0.0060,
    k_kin_hdo: float = 0.00528,
    u10_rough_switch_ms: float = 7.0,
    k_kin_18o_soil: float = 0.0120,
    diff_ratio_18o: float = 1.0285,
    diff_ratio_hdo: float = 1.0251,
    iso_ice_supersat_slope: float = 0.0042,
    iso_rain_reevap_kgm2s: float = 1.5e-4,
    qn_old: torch.Tensor | None = None,
    h_ocn: torch.Tensor | None = None,
    mix_m: torch.Tensor | None = None,
    land_src: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    nz, nc = q_n.shape
    dev = q_n.device
    q18_io = q_n_18o.contiguous().clone()
    qd_io = q_n_hdo.contiguous().clone()
    z0 = torch.zeros((nc,), device=dev, dtype=torch.float32)
    sfc_io = torch.stack([d18o_precip, dd_precip, z0, d18o_snow, dd_snow, snow_iso_weight, z0, z0], dim=0).contiguous()
    is_ocn = (surf_type == surf_ocean_id).to(torch.float32)
    flags = 0
    if rh_sfc is not None:
        flags |= 1
    if u10_cell is not None:
        flags |= 2
    if lai_cell is not None:
        flags |= 4
    if qn_old is not None:
        flags |= 8
    if h_ocn is not None:
        flags |= 16
    if mix_m is not None:
        flags |= 32
    if land_src is not None:
        flags |= 64
    qn_old_b = qn_old.contiguous() if qn_old is not None else q_n.contiguous()
    sfc_in = torch.stack([
        is_ocn, t_sfc, evap_cell, rain_cell, snow_cell,
        rh_sfc if rh_sfc is not None else z0,
        u10_cell if u10_cell is not None else z0,
        lai_cell if lai_cell is not None else z0,
        h_ocn if h_ocn is not None else z0,
        *(land_src.unbind(0) if land_src is not None else (z0,) * 4),
    ], dim=0).contiguous()
    lib.water_isotopes_col(
        q18_io, qd_io, sfc_io,
        q_n.contiguous(), temp_c.contiguous(), rho_d.contiguous(), dz_c.contiguous(),
        sfc_in, qn_old_b,
        [nz, nc, flags, 0],
        [float(dt), float(kappa_drop_18o), float(kappa_drop_hdo), float(C.T_ICE_ALL)],
        mix_m.contiguous() if mix_m is not None else z0,
        [float(k_kin_18o_smooth), float(k_kin_hdo), float(u10_rough_switch_ms), float(k_kin_18o_soil)],
        [float(diff_ratio_18o), float(diff_ratio_hdo), float(iso_ice_supersat_slope), float(iso_rain_reevap_kgm2s)],
        threads=nc,
    )
    return (q18_io, qd_io, *sfc_io.unbind(0))


def run_water_isotopes_conv_metal(
    lib: Any,
    q_n_18o: torch.Tensor,
    q_n_hdo: torch.Tensor,
    d18o_precip: torch.Tensor,
    dd_precip: torch.Tensor,
    d18o_snow: torch.Tensor,
    dd_snow: torch.Tensor,
    snow_iso_weight: torch.Tensor,
    q_n: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    rain_cell: torch.Tensor,
    snow_cell: torch.Tensor,
    water_flux: torch.Tensor,
    dt: float,
    q_p_old: torch.Tensor | None = None,
    q_p_new: torch.Tensor | None = None,
    q_p_18o: torch.Tensor | None = None,
    q_p_hdo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    from aoba.water_isotopes import (
        DIFF_RATIO_18O, DIFF_RATIO_HDO, ISO_ICE_SUPERSAT_SLOPE, ISO_RAIN_REEVAP_KGM2S,
        KAPPA_DROP_18O, KAPPA_DROP_HDO, MAX_PLUME_SUBSTEPS, MELT_HALF_WIDTH_K, Z_SUBCLOUD_M,
    )

    nz, nc = q_n.shape
    q18_io, qd_io = q_n_18o.contiguous().clone(), q_n_hdo.contiguous().clone()
    sfc_io = torch.stack(
        [d18o_precip, dd_precip, torch.zeros_like(d18o_precip), d18o_snow, dd_snow, snow_iso_weight], dim=0
    ).contiguous()
    has_qp = q_p_old is not None and q_p_new is not None and q_p_18o is not None and q_p_hdo is not None
    has_sed = int(water_flux.shape[0]) >= 13
    has_sed_p = int(water_flux.shape[0]) >= 14
    has_melt_i = int(water_flux.shape[0]) >= 15
    flags_w = int(has_qp) | (int(has_sed) << 1) | (int(has_sed_p) << 2) | (int(has_melt_i) << 3)
    if has_qp:
        qp_host = torch.stack([q_p_old, q_p_new], dim=0).contiguous()
        qp_iso = torch.stack([q_p_18o, q_p_hdo], dim=0).contiguous()
    else:
        qp_host, qp_iso = q_n.new_zeros(1), q_n.new_zeros(1)
    lib.water_isotopes_conv_col(
        q18_io, qd_io, sfc_io, q_n.contiguous(), rho_d.contiguous(), dz_c.contiguous(),
        torch.stack([rain_cell, snow_cell], dim=0).contiguous(), water_flux.contiguous(),
        qp_host, qp_iso,
        [nz, nc, MAX_PLUME_SUBSTEPS, flags_w],
        [float(dt), float(KAPPA_DROP_18O), float(KAPPA_DROP_HDO), float(C.T_ICE_ALL)],
        [float(C.R_V), float(C.E_TRIPLE), float(MELT_HALF_WIDTH_K), float(Z_SUBCLOUD_M)],
        [float(DIFF_RATIO_18O), float(DIFF_RATIO_HDO), float(ISO_ICE_SUPERSAT_SLOPE), float(ISO_RAIN_REEVAP_KGM2S)],
        threads=nc,
    )
    return (
        q18_io, qd_io, sfc_io[0], sfc_io[1], sfc_io[2], sfc_io[3], sfc_io[4], sfc_io[5],
        *((qp_iso[0], qp_iso[1]) if has_qp else ()),
    )


def run_aerosol_plume_metal(
    lib: Any,
    q: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    water_flux: torch.Tensor,
    r_scav: torch.Tensor,
    max_substeps: int,
    par_wbf: tuple[float, float, float, float] = (float(C.T_FREEZE), 238.15, 0.10, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tr, nz, nc = q.shape
    q_io = q.contiguous().clone()
    wet = torch.empty((n_tr, nc), dtype=q.dtype, device=q.device)
    lib.aerosol_plume_col(
        q_io, wet, rho_d.contiguous(), dz_c.contiguous(), water_flux.contiguous(), r_scav.contiguous(),
        [n_tr, nz, nc, int(max_substeps)], [*(float(x) for x in par_wbf[:3]), float(min(max(int(water_flux.shape[0]) - 13, 0), 2))],
        threads=nc,
    )
    return q_io, wet


def run_aerosol_rainout_metal(
    lib: Any,
    q: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    water_flux: torch.Tensor,
    r_phase: torch.Tensor,
    c_wash: torch.Tensor,
    par: tuple[float, float, float, float],
    par_l: tuple[float, float, float, float],
    par_prog: tuple[float, float, float, float] = (5.0e-5, 2.0e-3, 0.05, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tr, nz, nc = q.shape
    n_pl = int(water_flux.shape[0])
    flags = (1 if (n_pl >= 12 and float(par_prog[3]) < 0.5) else 0) + (2 if n_pl >= 14 else 0) + (4 if n_pl >= 15 else 0)
    q_io = q.contiguous().clone()
    wet = torch.empty((n_tr, nc), dtype=q.dtype, device=q.device)
    lib.aerosol_rainout_col(
        q_io, wet, rho_d.contiguous(), dz_c.contiguous(), water_flux.contiguous(), r_phase.contiguous(), c_wash.contiguous(),
        [n_tr, nz, nc, flags], [float(x) for x in par], [float(x) for x in par_l], [float(x) for x in par_prog],
        threads=nc,
    )
    return q_io, wet


_WAVE_SWELL_WS_CACHE: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def run_ocean_wave_swell_metal(
    lib: Any,
    e_init: torch.Tensor,
    p_init: torch.Tensor,
    open_f: torch.Tensor,
    coeff_e: torch.Tensor,
    is_ocn_f: torch.Tensor,
    eoc_i32: torch.Tensor,
    nb_c_i32: torch.Tensor,
    active_eoc: torch.Tensor,
    inv_area_c: torch.Tensor,
    n_sub: int,
    ocn_c_idx: torch.Tensor | None = None,
    n_ocn_c: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run conservative VORONOI swell energy & period subcycles on GPU (Metal/CUDA)."""
    dev = e_init.device
    dtype = e_init.dtype
    nc = int(e_init.shape[0])
    max_eoc = int(eoc_i32.shape[1])

    if ocn_c_idx is None or int(n_ocn_c) < 0:
        ocn_c_idx, n_ocn_c = _get_ocn_cell_idx(is_ocn_f)
    n_ocn_c = int(n_ocn_c)
    key = (dev.type, resolve_device_index(dev), nc)
    ws = _WAVE_SWELL_WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.zeros(nc, device=dev, dtype=dtype),
            torch.zeros(nc, device=dev, dtype=dtype),
            torch.zeros(nc, device=dev, dtype=dtype),
            torch.zeros(nc, device=dev, dtype=dtype),
        )
        _cache_put(_WAVE_SWELL_WS_CACHE, key, ws)
    e_a, e_b, p_a, p_b = ws
    e_a.copy_(e_init)
    p_a.copy_(p_init)
    if n_ocn_c == 0 or int(n_sub) <= 0:
        return e_a.clone(), p_a.clone()

    eoc_c = eoc_i32.contiguous()
    nb_c = nb_c_i32.contiguous()
    act_c = active_eoc.contiguous()
    inv_a = inv_area_c.contiguous()
    ce_c = coeff_e.contiguous()
    of_c = open_f.contiguous()
    u_dim = [n_ocn_c, max_eoc, 0, 0]

    from aoba.autotune import launch_1d_tuned

    t256, gs256 = launch_1d_tuned(n_ocn_c, "ocean_wave_swell_step", 256, dev)
    swell_loop_fn = getattr(lib, "ocean_wave_swell_loop", None) if dev.type == "cuda" else None
    if swell_loop_fn is not None:
        final_b = swell_loop_fn(
            ocn_c_idx, eoc_c, nb_c, act_c, inv_a, ce_c, of_c,
            e_a, p_a, e_b, p_b, u_dim, int(n_sub),
            int(t256[0] if isinstance(t256, (tuple, list)) else t256), int(gs256),
        )
        e_cur, p_cur = (e_b, p_b) if int(final_b) == 1 else (e_a, p_a)
        return e_cur.clone(), p_cur.clone()

    e_cur, e_nxt = e_a, e_b
    p_cur, p_nxt = p_a, p_b
    k_sw = lib.ocean_wave_swell_step
    for _ in range(int(n_sub)):
        k_sw(
            ocn_c_idx, eoc_c, nb_c, act_c, inv_a, ce_c, of_c,
            e_cur, p_cur, e_nxt, p_nxt, u_dim,
            threads=t256, group_size=gs256,
        )
        e_cur, e_nxt = e_nxt, e_cur
        p_cur, p_nxt = p_nxt, p_cur
    return e_cur.clone(), p_cur.clone()


_ITD_ADV_WS_CACHE: dict[tuple[str, int, int, int], torch.Tensor] = {}


def run_seaice_itd_advect_tend_metal(
    lib: Any,
    q_in: torch.Tensor,      # [nf, nc]
    is_ocn_f: torch.Tensor,
    eoc_i32: torch.Tensor,
    nb_c_i32: torch.Tensor,
    div_w: torch.Tensor,
    u_ice_e: torch.Tensor,
    diff_w: torch.Tensor,
    ocn_c_idx: torch.Tensor | None = None,
    n_ocn_c: int = -1,
) -> torch.Tensor:
    """Compute fused upwind + harmonic-diffusive sea-ice ITD Voronoi flux tendency on GPU."""
    dev = q_in.device
    dtype = q_in.dtype
    nf, nc = int(q_in.shape[0]), int(q_in.shape[1])
    max_eoc = int(eoc_i32.shape[1])

    if ocn_c_idx is None or int(n_ocn_c) < 0:
        ocn_c_idx, n_ocn_c = _get_ocn_cell_idx(is_ocn_f)
    n_ocn_c = int(n_ocn_c)
    key = (dev.type, resolve_device_index(dev), nf, nc)
    tend_out = _ITD_ADV_WS_CACHE.get(key)
    if tend_out is None:
        tend_out = torch.zeros((nf, nc), device=dev, dtype=dtype)
        _cache_put(_ITD_ADV_WS_CACHE, key, tend_out)
    else:
        tend_out.zero_()
    if n_ocn_c == 0:
        return tend_out.clone()

    from aoba.autotune import launch_1d_tuned

    t256, gs256 = launch_1d_tuned(n_ocn_c, "seaice_itd_advect_tend", 256, dev)
    lib.seaice_itd_advect_tend(
        ocn_c_idx,
        eoc_i32.contiguous(),
        nb_c_i32.contiguous(),
        div_w.contiguous(),
        u_ice_e.contiguous(),
        diff_w.contiguous(),
        q_in.contiguous(),
        tend_out,
        [n_ocn_c, nf, nc, max_eoc],
        threads=t256,
        group_size=gs256,
    )
    return tend_out.clone()


_ITD_FCT_WS_CACHE: dict[tuple[str, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def run_seaice_itd_fct_metal(
    lib: Any,
    q_in: torch.Tensor,      # [nf, nc]
    q_td: torch.Tensor,      # [nf, nc]
    q_half: torch.Tensor,    # [nf, nc]
    t_lo: torch.Tensor,      # [nf, nc]
    is_ocn_f: torch.Tensor,
    mask_e: torch.Tensor,
    eoc_i32: torch.Tensor,
    nb_c_i32: torch.Tensor,
    div_w: torch.Tensor,
    u_ice_e: torch.Tensor,
    diff_w: torch.Tensor,
    dt: float,
    ocn_c_idx: torch.Tensor | None = None,
    n_ocn_c: int = -1,
) -> torch.Tensor:
    """Compute fused midpoint 2nd-order Zalesak (1979) Voronoi FCT increment dq_fct on GPU."""
    dev = q_in.device
    dtype = q_in.dtype
    nf, nc = int(q_in.shape[0]), int(q_in.shape[1])
    max_eoc = int(eoc_i32.shape[1])

    if ocn_c_idx is None or int(n_ocn_c) < 0:
        ocn_c_idx, n_ocn_c = _get_ocn_cell_idx(is_ocn_f)
    n_ocn_c = int(n_ocn_c)
    key = (dev.type, resolve_device_index(dev), nf, nc)
    ws = _ITD_FCT_WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.ones((nf, nc), device=dev, dtype=dtype),
            torch.ones((nf, nc), device=dev, dtype=dtype),
            torch.zeros((nf, nc), device=dev, dtype=dtype),
        )
        _cache_put(_ITD_FCT_WS_CACHE, key, ws)
    r_plus, r_minus, dq_out = ws
    r_plus.fill_(1.0)
    r_minus.fill_(1.0)
    dq_out.zero_()
    if n_ocn_c == 0:
        return dq_out.clone()

    from aoba.autotune import launch_1d_tuned

    t256, gs256 = launch_1d_tuned(n_ocn_c, "seaice_itd_advect_tend", 256, dev)
    eoc_c = eoc_i32.contiguous()
    nb_c = nb_c_i32.contiguous()
    dw_c = div_w.contiguous()
    me_c = mask_e.contiguous()
    u_c = u_ice_e.contiguous()
    df_c = diff_w.contiguous()
    qi_c = q_in.contiguous()
    qh_c = q_half.contiguous()
    lib.seaice_itd_fct_r_bounds(
        ocn_c_idx, eoc_c, nb_c, dw_c, me_c, u_c, df_c,
        qi_c, q_td.contiguous(), qh_c,
        r_plus, r_minus,
        [n_ocn_c, nf, nc, max_eoc], float(dt),
        threads=t256, group_size=gs256,
    )
    lib.seaice_itd_fct_apply(
        ocn_c_idx, eoc_c, nb_c, dw_c, me_c, u_c, df_c,
        qi_c, qh_c, t_lo.contiguous(),
        r_plus, r_minus, dq_out,
        [n_ocn_c, nf, nc, max_eoc], float(dt),
        threads=t256, group_size=gs256,
    )
    return dq_out.clone()


def run_kahan_add_metal(
    lib: Any,
    val: torch.Tensor,
    delta: torch.Tensor,
    comp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute Neumaier compensated float32 addition `val + delta` on GPU in a single kernel launch."""
    val_c = val.contiguous()
    del_c = delta.contiguous()
    cmp_c = comp.contiguous()
    out_val = torch.empty_like(val_c)
    out_comp = torch.empty_like(val_c)
    n_elem = int(val_c.numel())
    if n_elem == 0:
        return out_val, out_comp
    from aoba.autotune import launch_1d_tuned

    threads, gs = launch_1d_tuned(n_elem, "kahan_add_elem", 256, val_c.device)
    lib.kahan_add_elem(
        val_c, del_c, cmp_c, out_val, out_comp, n_elem,
        threads=threads, group_size=gs,
    )
    return out_val, out_comp


def run_ogcm_pack_ts3_metal(
    lib: Any,
    t_in: torch.Tensor,
    s_in: torch.Tensor,
    tc_in: torch.Tensor,
    sc_in: torch.Tensor,
    ft_in: torch.Tensor,
    fs_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `(T, S)`, Kahan comps, and non-local fluxes into contiguous `[2, nzo, nc]` slabs in 1 pass."""
    nzo, nc = t_in.shape
    dev = t_in.device
    dtype = t_in.dtype
    ts_q = torch.empty((2, nzo, nc), device=dev, dtype=dtype)
    ts_c = torch.empty((2, nzo, nc), device=dev, dtype=dtype)
    ts_f = torch.empty((2, max(nzo - 1, 1), nc), device=dev, dtype=dtype)
    th, gs = _launch_1d_256(nzo * nc)
    lib.ogcm_pack_ts3(
        t_in.contiguous(), s_in.contiguous(), tc_in.contiguous(), sc_in.contiguous(),
        ft_in.contiguous(), fs_in.contiguous(), ts_q, ts_c, ts_f, [nzo, nc, 0, 0],
        threads=th, group_size=gs,
    )
    return ts_q, ts_c, ts_f


def run_ogcm_chl_sw_atten_metal(
    lib: Any,
    chl_0_1d: torch.Tensor,
    z_w_col: torch.Tensor,
    wet_cf: torch.Tensor,
    sw_pen_r: float,
    sw_pen_zeta1: float,
    sw_pen_zeta2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    nzo, nc = wet_cf.shape
    dev = wet_cf.device
    dtype = wet_cf.dtype
    frac_sub = torch.empty((nzo, nc), device=dev, dtype=dtype)
    frac_out_0 = torch.empty((nc,), device=dev, dtype=dtype)
    th, gs = _launch_1d_256(nc)
    lib.ogcm_chl_sw_atten_col(
        chl_0_1d.to(device=dev, dtype=dtype).contiguous(),
        z_w_col.reshape(-1).to(device=dev, dtype=dtype).contiguous(),
        wet_cf.contiguous(),
        frac_sub, frac_out_0,
        [nzo, nc, 0, 0],
        [float(sw_pen_r), float(sw_pen_zeta1), float(sw_pen_zeta2), 0.0],
        threads=th, group_size=gs,
    )
    return frac_sub, frac_out_0


def run_ogcm_s2_edge_cell_metal(
    lib: Any,
    u: torch.Tensor,
    eoc_i32: torch.Tensor,
    active_w_c: torch.Tensor,
    w_vor_edge: torch.Tensor,
    dz_int_e: torch.Tensor,
    wet_int_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
) -> torch.Tensor:
    nzo, ne = u.shape
    nc = int(eoc_i32.shape[0])
    s2_out = torch.empty((max(nzo - 1, 1), nc), device=u.device, dtype=u.dtype)
    if nzo < 2:
        s2_out.zero_()
        return s2_out
    th, gs = _launch_1d_256((nzo - 1) * nc)
    lib.ogcm_s2_edge_cell(
        u.contiguous(), eoc_i32.contiguous(), active_w_c.contiguous(), w_vor_edge.contiguous(),
        dz_int_e.contiguous(), wet_int_ef.contiguous(), wet_int_cf.contiguous(),
        s2_out, [nzo, nc, ne, 0], threads=th, group_size=gs,
    )
    return s2_out


def run_ogcm_ke_pbern_cell_metal(
    lib: Any,
    u: torch.Tensor,
    p_baroc: torch.Tensor,
    eta_old: torch.Tensor,
    eoc_i32: torch.Tensor,
    active_w_c: torch.Tensor,
    w_vor_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    rho_sw: float,
    gravity: float,
    a_div: float = 0.0,
    div_u: torch.Tensor | None = None,
) -> torch.Tensor:
    nzo, ne = u.shape
    nc = int(eoc_i32.shape[0])
    p_out = torch.empty((nzo, nc), device=u.device, dtype=u.dtype)
    div_buf = div_u.contiguous() if (div_u is not None and a_div != 0.0) else torch.empty((1,), device=u.device, dtype=u.dtype)
    th, gs = _launch_1d_256(nzo * nc)
    lib.ogcm_ke_pbern_cell(
        u.contiguous(), p_baroc.contiguous(), eta_old.contiguous(), div_buf,
        eoc_i32.contiguous(), active_w_c.contiguous(), w_vor_edge.contiguous(), wet_cf.contiguous(),
        p_out, [nzo, nc, ne, 0], [float(rho_sw), float(rho_sw * gravity), float(a_div), 0.0],
        threads=th, group_size=gs,
    )
    return p_out


def run_ogcm_baro_vsum_edge_metal(
    lib: Any,
    u: torch.Tensor,
    h_e: torch.Tensor,
    h_col_e_safe: torch.Tensor,
    ocn_e0f: torch.Tensor,
) -> torch.Tensor:
    nzo, ne = u.shape
    out = torch.empty((ne,), device=u.device, dtype=u.dtype)
    th, gs = _launch_1d_256(ne)
    lib.ogcm_baro_vsum_edge(
        u.contiguous(), h_e.contiguous(), h_col_e_safe.contiguous(), ocn_e0f.contiguous(),
        out, [nzo, ne, 0, 0], threads=th, group_size=gs,
    )
    return out


def run_ogcm_w_continuity_metal(
    lib: Any,
    div_hu: torch.Tensor,
    wet_cf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    nzo, nc = div_hu.shape
    w_vel = torch.empty((nzo + 1, nc), device=div_hu.device, dtype=div_hu.dtype)
    w_up0 = torch.empty((nc,), device=div_hu.device, dtype=div_hu.dtype)
    th, gs = _launch_1d_256(nc)
    lib.ogcm_w_continuity_col(
        div_hu.contiguous(), wet_cf.contiguous(), w_vel, w_up0, [nzo, nc, 0, 0],
        threads=th, group_size=gs,
    )
    return w_vel, w_up0


def run_ogcm_zstar_h_w_metal(
    lib: Any,
    h_c: torch.Tensor,
    scale_old: torch.Tensor,
    scale_new: torch.Tensor,
    deta_dt_eff: torch.Tensor,
    frac_below: torch.Tensor,
    wet_int_cf: torch.Tensor,
    w_vel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nzo, nc = h_c.shape
    dev = h_c.device
    dtype = h_c.dtype
    h_old_z = torch.empty((nzo, nc), device=dev, dtype=dtype)
    h_new_z = torch.empty((nzo, nc), device=dev, dtype=dtype)
    w_star = torch.empty((nzo + 1, nc), device=dev, dtype=dtype)
    th, gs = _launch_1d_256(nc)
    lib.ogcm_zstar_h_w_col(
        h_c.contiguous(), scale_old.contiguous(), scale_new.contiguous(), deta_dt_eff.contiguous(),
        frac_below.contiguous(), wet_int_cf.contiguous(), w_vel.contiguous(),
        h_old_z, h_new_z, w_star, [nzo, nc, 0, 0], threads=th, group_size=gs,
    )
    return h_old_z, h_new_z, w_star


def run_ocean_bgc_margin_fe_metal(
    lib: Any,
    fe: torch.Tensor,
    fe_comp: torch.Tensor,
    f_margin_wall: torch.Tensor,
    h_eff: torch.Tensor,
    wet_cf: torch.Tensor,
    fe_sed_surf_dt: float,
    *,
    in_place: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    nzo, nc = fe.shape
    fe_io = fe.contiguous() if in_place else fe.contiguous().clone()
    fc_io = fe_comp.contiguous() if in_place else fe_comp.contiguous().clone()
    wcf_c = wet_cf.contiguous()
    wet_c0_idx, n_wet0 = _get_ocn_cell_idx(wcf_c[0])
    if n_wet0 > 0:
        th, gs = _launch_1d_256(n_wet0)
        lib.ocean_bgc_margin_fe_col(
            wet_c0_idx, f_margin_wall.contiguous(), h_eff.contiguous(), wcf_c,
            fe_io, fc_io, [nzo, nc, n_wet0, 0], [float(fe_sed_surf_dt), 0.0, 0.0, 0.0],
            threads=th, group_size=gs,
        )
    return fe_io, fc_io
