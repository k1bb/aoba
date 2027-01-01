"""Single-source Metal (MPS) & CUDA fused GPU kernels for SCVT Atmospheric A/A-C & Ocean B/B-C Grids.

Compiles identically on Apple Silicon (`torch.mps.compile_shader`) and NVIDIA GPUs
(`kernels_cuda.py` automatic C++17/CUDA transpiler + CUDA Graph capture) from a single
Metal Shading Language source string `AC_GRID_METAL_SHADER_SRC`.
"""

from __future__ import annotations

import os
from typing import Any
import torch

from aoba import constants as C
from aoba.runtime import clear_cuda_graph_cache, resolve_device_index, should_pin_gpu_workspace


AC_GRID_METAL_SHADER_SRC = """
// ============================================================================
// SCVT 3D Tangent A-Grid & Helmholtz-Coupled A-C Grid Fused GPU Kernels
// ============================================================================

kernel void scvt_project_xyz_edge(
    device const float* u_xyz      [[buffer(0)]],   // [3, nz, nc]
    device const int* c0           [[buffer(1)]],   // [ne]
    device const int* c1           [[buffer(2)]],   // [ne]
    device const float* n_xyz_e    [[buffer(3)]],   // [3, ne]
    device float* u_edge_out       [[buffer(4)]],   // [nz, ne]
    constant ulong4& u_dim         [[buffer(5)]],   // [nz, nc, ne, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint vol = nz * nc;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);

    float ux = 0.5f * (u_xyz[i0] + u_xyz[i1]);
    float uy = 0.5f * (u_xyz[vol + i0] + u_xyz[vol + i1]);
    float uz = 0.5f * (u_xyz[2u * vol + i0] + u_xyz[2u * vol + i1]);
    u_edge_out[gid] = fma(ux, n_xyz_e[e], fma(uy, n_xyz_e[ne + e], uz * n_xyz_e[2u * ne + e]));
}

kernel void scvt_reconstruct_xyz_cell(
    device const float* u_edge     [[buffer(0)]],   // [nz, ne]
    device const int* eoc          [[buffer(1)]],   // [nc, 6]
    device const float* esgn       [[buffer(2)]],   // [nc, 6]
    device const float* recon_w    [[buffer(3)]],   // [3, nc, 6]
    device float* u_xyz_out        [[buffer(4)]],   // [3, nz, nc]
    constant ulong4& u_dim         [[buffer(5)]],   // [nz, nc, ne, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * nc) return;

    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint nc6 = nc * 6u;
    uint kbase = k * ne;
    uint vol = nz * nc;

    float ux = 0.0f;
    float uy = 0.0f;
    float uz = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        if (esgn[c6 + m] != 0.0f) {
            uint e = uint(eoc[c6 + m]);
            float val = u_edge[kbase + e];
            ux = fma(val, recon_w[c6 + m], ux);
            uy = fma(val, recon_w[nc6 + c6 + m], uy);
            uz = fma(val, recon_w[2u * nc6 + c6 + m], uz);
        }
    }
    u_xyz_out[gid] = ux;
    u_xyz_out[vol + gid] = uy;
    u_xyz_out[2u * vol + gid] = uz;
}

kernel void scvt_agrid_tan_lap2_cell(
    device const float* v_in       [[buffer(0)]],   // [3, nz, nc]
    device const int* nb_c         [[buffer(1)]],   // [nc, 6]
    device const float* lap_w      [[buffer(2)]],   // [nc, 6]: |esgn| * dv / (area_c * dc)
    device const float* r_cell     [[buffer(3)]],   // [3, nc]
    device float* v_out            [[buffer(4)]],   // [3, nz, nc]
    constant ulong4& u_dim         [[buffer(5)]],   // [nz, nc, 0, 0]
    constant float4& f_par         [[buffer(6)]],   // [dx2, out_scale, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint kbase = k * nc;

    float vx0 = v_in[gid];
    float vy0 = v_in[vol + gid];
    float vz0 = v_in[2u * vol + gid];

    float lx = 0.0f;
    float ly = 0.0f;
    float lz = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        float w = lap_w[c6 + m];
        if (w > 0.0f) {
            uint inb = kbase + uint(nb_c[c6 + m]);
            lx = fma(w, v_in[inb] - vx0, lx);
            ly = fma(w, v_in[vol + inb] - vy0, ly);
            lz = fma(w, v_in[2u * vol + inb] - vz0, lz);
        }
    }
    float dx2 = f_par.x;
    float sc = f_par.y;
    lx *= dx2;
    ly *= dx2;
    lz *= dx2;

    float rx = r_cell[cell];
    float ry = r_cell[nc + cell];
    float rz = r_cell[2u * nc + cell];
    float rad = fma(lx, rx, fma(ly, ry, lz * rz));
    v_out[gid] = sc * (lx - rad * rx);
    v_out[vol + gid] = sc * (ly - rad * ry);
    v_out[2u * vol + gid] = sc * (lz - rad * rz);
}

kernel void scvt_en_to_xyz_tangent_cell(
    device const float* u_east     [[buffer(0)]],   // [nz, nc]
    device const float* v_north    [[buffer(1)]],   // [nz, nc]
    device const float* e_east     [[buffer(2)]],   // [3, nc]
    device const float* e_north    [[buffer(3)]],   // [3, nc]
    device float* u_xyz_out        [[buffer(4)]],   // [3, nz, nc]
    constant ulong4& u_dim         [[buffer(5)]],   // [nz, nc, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint cell = gid % nc;
    float ue = u_east[gid];
    float vn = v_north[gid];
    u_xyz_out[gid]            = fma(ue, e_east[cell],            vn * e_north[cell]);
    u_xyz_out[vol + gid]      = fma(ue, e_east[nc + cell],       vn * e_north[nc + cell]);
    u_xyz_out[2u * vol + gid] = fma(ue, e_east[2u * nc + cell],  vn * e_north[2u * nc + cell]);
}

kernel void scvt_xyz_to_en_cell(
    device const float* u_xyz      [[buffer(0)]],   // [3, nz, nc]
    device const float* e_east     [[buffer(1)]],   // [3, nc]
    device const float* e_north    [[buffer(2)]],   // [3, nc]
    device float* u_east_out       [[buffer(3)]],   // [nz, nc]
    device float* v_north_out      [[buffer(4)]],   // [nz, nc]
    constant ulong4& u_dim         [[buffer(5)]],   // [nz, nc, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint cell = gid % nc;
    float ux = u_xyz[gid];
    float uy = u_xyz[vol + gid];
    float uz = u_xyz[2u * vol + gid];
    u_east_out[gid]  = fma(ux, e_east[cell],  fma(uy, e_east[nc + cell],  uz * e_east[2u * nc + cell]));
    v_north_out[gid] = fma(ux, e_north[cell], fma(uy, e_north[nc + cell], uz * e_north[2u * nc + cell]));
}

kernel void scvt_project_xyz_edge_pair(
    device const float* u_xyz      [[buffer(0)]],   // [3, nz, nc]
    device const float* u_edge_c   [[buffer(1)]],   // [nz, ne]
    device const int* c0           [[buffer(2)]],   // [ne]
    device const int* c1           [[buffer(3)]],   // [ne]
    device const float* n_xyz_e    [[buffer(4)]],   // [3, ne]
    device float* u_a_edge_out     [[buffer(5)]],   // [nz, ne]
    device float* u_diff_out       [[buffer(6)]],   // [nz, ne]: u_edge_c - u_a_edge
    constant ulong4& u_dim         [[buffer(7)]],   // [nz, nc, ne, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint vol = nz * nc;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);

    float ux = 0.5f * (u_xyz[i0] + u_xyz[i1]);
    float uy = 0.5f * (u_xyz[vol + i0] + u_xyz[vol + i1]);
    float uz = 0.5f * (u_xyz[2u * vol + i0] + u_xyz[2u * vol + i1]);
    float ua = fma(ux, n_xyz_e[e], fma(uy, n_xyz_e[ne + e], uz * n_xyz_e[2u * ne + e]));
    u_a_edge_out[gid] = ua;
    u_diff_out[gid] = u_edge_c[gid] - ua;
}

kernel void meso_mol_diff_xyz_col(
    device const float* rho_d      [[buffer(0)]],   // [nz, nc]
    device const float* z_c        [[buffer(1)]],   // [nz, nc]
    device const float* dz_c       [[buffer(2)]],   // [nz, nc]
    device const float* temp_c     [[buffer(3)]],   // [nz, nc] or [nz_s, nc]
    device const float* r_cell     [[buffer(4)]],   // [3, nc]
    device float* u_xyz_io         [[buffer(5)]],   // [3, nz, nc] in/out
    constant ulong4& u_dim         [[buffer(6)]],   // [nz, nc, ks, nz_s | (t_is_slice<<16)]
    constant float4& f_par         [[buffer(7)]],   // [dt, 0, 0, 0]
    uint c                         [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ks = uint(u_dim.z);
    uint nz_s = uint(u_dim.w) & 0xffffu;
    uint t_ks = ((uint(u_dim.w) >> 16u) != 0u) ? 0u : ks;
    if (c >= nc || nz_s < 3u || nz_s > 64u) return;

    uint vol = nz * nc;
    float dt = f_par.x;
    float cp[64];
    float dx_arr[64];
    float dy_arr[64];
    float dz_arr[64];

    float c_dn = 0.0f;
    float flx_dn = 0.0f;
    float fly_dn = 0.0f;
    float flz_dn = 0.0f;
    float c_prev = 0.0f;
    float dx_prev = 0.0f;
    float dy_prev = 0.0f;
    float dz_prev = 0.0f;

    uint idx0 = ks * nc + c;
    float r_cur = rho_d[idx0];
    float dz_cur = dz_c[idx0];
    float t0 = clamp(temp_c[t_ks * nc + c], 110.0f, 350.0f);
    float mu0 = 1.458e-6f * t0 * sqrt(t0) / (t0 + 110.4f);
    float w0 = 1.0f / (1.0f + exp(-clamp((z_c[idx0] * 1.0e-3f - 62.0f) * 0.25f, -20.0f, 20.0f)));
    float nu_cur = min(mu0 / max(r_cur, 1.0e-7f), 40.0f) * w0;
    float ux_cur = u_xyz_io[idx0];
    float uy_cur = u_xyz_io[vol + idx0];
    float uz_cur = u_xyz_io[2u * vol + idx0];

    for (uint j = 0u; j < nz_s; ++j) {
        float c_up = 0.0f;
        float flx_up = 0.0f;
        float fly_up = 0.0f;
        float flz_up = 0.0f;
        float r_nxt = 0.0f;
        float dz_nxt = 0.0f;
        float nu_nxt = 0.0f;
        float ux_nxt = 0.0f;
        float uy_nxt = 0.0f;
        float uz_nxt = 0.0f;
        if (j + 1u < nz_s) {
            uint idx_n = (ks + j + 1u) * nc + c;
            r_nxt = rho_d[idx_n];
            dz_nxt = dz_c[idx_n];
            float tn = clamp(temp_c[(t_ks + j + 1u) * nc + c], 110.0f, 350.0f);
            float mun = 1.458e-6f * tn * sqrt(tn) / (tn + 110.4f);
            float wn = 1.0f / (1.0f + exp(-clamp((z_c[idx_n] * 1.0e-3f - 62.0f) * 0.25f, -20.0f, 20.0f)));
            nu_nxt = min(mun / max(r_nxt, 1.0e-7f), 40.0f) * wn;
            ux_nxt = u_xyz_io[idx_n];
            uy_nxt = u_xyz_io[vol + idx_n];
            uz_nxt = u_xyz_io[2u * vol + idx_n];
            float r_i = 0.5f * (r_cur + r_nxt);
            float k_i = 0.5f * (nu_cur + nu_nxt);
            float dz_i = max(0.5f * (dz_cur + dz_nxt), 10.0f);
            c_up = dt * (r_i * k_i / dz_i);
            flx_up = c_up * (ux_nxt - ux_cur);
            fly_up = c_up * (uy_nxt - uy_cur);
            flz_up = c_up * (uz_nxt - uz_cur);
        }
        float inv_dm = 1.0f / max(r_cur * dz_cur, 1.0e-7f);
        float dl = -c_dn * inv_dm;
        float du = -c_up * inv_dm;
        float dg = 1.0f + (c_dn + c_up) * inv_dm;
        float rx_rhs = (flx_up - flx_dn) * inv_dm;
        float ry_rhs = (fly_up - fly_dn) * inv_dm;
        float rz_rhs = (flz_up - flz_dn) * inv_dm;
        float inv_den = 1.0f / max((j == 0u) ? dg : (dg - dl * c_prev), 1.0e-20f);
        c_prev = (j + 1u < nz_s) ? (du * inv_den) : 0.0f;
        dx_prev = (j == 0u) ? (rx_rhs * inv_den) : ((rx_rhs - dl * dx_prev) * inv_den);
        dy_prev = (j == 0u) ? (ry_rhs * inv_den) : ((ry_rhs - dl * dy_prev) * inv_den);
        dz_prev = (j == 0u) ? (rz_rhs * inv_den) : ((rz_rhs - dl * dz_prev) * inv_den);
        cp[j] = c_prev;
        dx_arr[j] = dx_prev;
        dy_arr[j] = dy_prev;
        dz_arr[j] = dz_prev;
        c_dn = c_up;
        flx_dn = flx_up;
        fly_dn = fly_up;
        flz_dn = flz_up;
        r_cur = r_nxt;
        dz_cur = dz_nxt;
        nu_cur = nu_nxt;
        ux_cur = ux_nxt;
        uy_cur = uy_nxt;
        uz_cur = uz_nxt;
    }

    float rx = r_cell[c];
    float ry = r_cell[nc + c];
    float rz = r_cell[2u * nc + c];
    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    for (int ji = int(nz_s) - 1; ji >= 0; --ji) {
        uint j = uint(ji);
        if (j + 1u == nz_s) {
            sx = dx_arr[j];
            sy = dy_arr[j];
            sz = dz_arr[j];
        } else {
            sx = dx_arr[j] - cp[j] * sx;
            sy = dy_arr[j] - cp[j] * sy;
            sz = dz_arr[j] - cp[j] * sz;
        }
        uint idx = (ks + j) * nc + c;
        float uxn = u_xyz_io[idx] + sx;
        float uyn = u_xyz_io[vol + idx] + sy;
        float uzn = u_xyz_io[2u * vol + idx] + sz;
        float rad = fma(uxn, rx, fma(uyn, ry, uzn * rz));
        u_xyz_io[idx] = uxn - rad * rx;
        u_xyz_io[vol + idx] = uyn - rad * ry;
        u_xyz_io[2u * vol + idx] = uzn - rad * rz;
    }
}

kernel void scvt_agrid_slow_tend_cell(
    device const float* u_xyz       [[buffer(0)]],   // [3, nz, nc]
    device const float* u_face      [[buffer(1)]],   // [nz, ne]
    device const float* w_s         [[buffer(2)]],   // [nz+1, nc]
    device const float* u_dot_gradz [[buffer(3)]],   // [nz-1, nc]
    device const float* dz_w_int    [[buffer(4)]],   // [nz-1, nc]
    device const float* visc_xyz    [[buffer(5)]],   // [3, nz, nc]
    device const float* du_ext_xyz  [[buffer(6)]],   // [3, nz, nc]
    device const int* eoc           [[buffer(7)]],   // [nc, 6]
    device const int* c0            [[buffer(8)]],   // [ne]
    device const int* c1            [[buffer(9)]],   // [ne]
    device const float* inv_dc      [[buffer(10)]],  // [ne]
    device const float* div_w       [[buffer(11)]],  // [nc, 6]: esgn * dv / area_c
    device const float* r_cell      [[buffer(12)]],  // [3, nc]
    device const float* f_cell      [[buffer(13)]],  // [nc]
    device float* tend_invisc_out   [[buffer(14)]],  // [3, nz, nc]
    device float* tend_tot_out      [[buffer(15)]],  // [3, nz, nc]
    constant ulong4& u_dim          [[buffer(16)]],  // [nz, nc, ne, write_invisc]
    constant float4& f_par          [[buffer(17)]],  // [dtau, upwind_wt, use_ws3, 0]
    device float* cor_out           [[buffer(18)]],  // [3, nz, nc]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint write_inv = uint(u_dim.w);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint k_c = k * nc;
    uint k_e = k * ne;
    uint c6 = cell * 6u;

    float dtau = f_par.x;
    float upw_wt = f_par.y;
    bool use_ws3 = (f_par.z > 0.5f);

    float ux0 = u_xyz[gid];
    float uy0 = u_xyz[vol + gid];
    float uz0 = u_xyz[2u * vol + gid];

    float div_uux = 0.0f;
    float div_uuy = 0.0f;
    float div_uuz = 0.0f;
    float div_uf = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        float dw = div_w[c6 + m];
        if (dw != 0.0f) {
            uint e = uint(eoc[c6 + m]);
            float uf_raw = u_face[k_e + e];
            float cfl_h = fabs(uf_raw) * inv_dc[e] * dtau;
            float uf = uf_raw / max(cfl_h / 0.60f, 1.0f);
            float upw_eff = min(0.50f, max(upw_wt, 0.50f * max(cfl_h - 0.35f, 0.0f)));
            float sgn = (uf > 0.0f) ? 1.0f : ((uf < 0.0f) ? -1.0f : 0.0f);
            uint i0 = k_c + uint(c0[e]);
            uint i1 = k_c + uint(c1[e]);
            float ux_0 = u_xyz[i0], ux_1 = u_xyz[i1];
            float uy_0 = u_xyz[vol + i0], uy_1 = u_xyz[vol + i1];
            float uz_0 = u_xyz[2u * vol + i0], uz_1 = u_xyz[2u * vol + i1];
            float uex = 0.5f * (ux_0 + ux_1) - upw_eff * sgn * (ux_1 - ux_0);
            float uey = 0.5f * (uy_0 + uy_1) - upw_eff * sgn * (uy_1 - uy_0);
            float uez = 0.5f * (uz_0 + uz_1) - upw_eff * sgn * (uz_1 - uz_0);
            float w_uf = dw * uf;
            div_uux = fma(w_uf, uex, div_uux);
            div_uuy = fma(w_uf, uey, div_uuy);
            div_uuz = fma(w_uf, uez, div_uuz);
            div_uf = fma(dw, uf, div_uf);
        }
    }
    float adv_hx = -(div_uux - ux0 * div_uf);
    float adv_hy = -(div_uuy - uy0 * div_uf);
    float adv_hz = -(div_uuz - uz0 * div_uf);

    float vadv_x = 0.0f;
    float vadv_y = 0.0f;
    float vadv_z = 0.0f;
    if (use_ws3 && nz >= 2u) {
        // Non-uniform 3-point Lagrange quadratic upwind reconstruction at midpoint faces.
        // Interior levels use cell-centered wte_c to upwind both faces identically so 2*dz
        // growth is non-positive under all dw/dz (AOBA Formulation Eq. 8.7k; Wicker & Skamarock, 2002).
        float wte_u = 0.0f;
        float dz_u = 1.0f;
        if (k + 1u < nz) {
            uint int_up = k * nc + cell;
            float wt_u = w_s[(k + 1u) * nc + cell] - u_dot_gradz[int_up];
            dz_u = max(dz_w_int[int_up], 1.0f);
            float cfl_u = fabs(wt_u) * (dtau / dz_u);
            wte_u = wt_u / max(cfl_u / 0.40f, 1.0f);
        }
        float wte_d = 0.0f;
        float dz_d = 1.0f;
        if (k > 0u) {
            uint int_dn = (k - 1u) * nc + cell;
            float wt_d = w_s[k * nc + cell] - u_dot_gradz[int_dn];
            dz_d = max(dz_w_int[int_dn], 1.0f);
            float cfl_d = fabs(wt_d) * (dtau / dz_d);
            wte_d = wt_d / max(cfl_d / 0.40f, 1.0f);
        }
        float w_dir = (k == 0u) ? wte_u : ((k + 1u == nz) ? wte_d : (0.5f * (wte_u + wte_d)));
        bool up_pos = (w_dir >= 0.0f);

        float ux_up = ux0, uy_up = uy0, uz_up = uz0;
        if (k + 1u < nz) {
            uint ikp1 = gid + nc;
            float ux_p1 = u_xyz[ikp1], uy_p1 = u_xyz[vol + ikp1], uz_p1 = u_xyz[2u * vol + ikp1];
            ux_up = 0.5f * (ux0 + ux_p1);
            uy_up = 0.5f * (uy0 + uy_p1);
            uz_up = 0.5f * (uz0 + uz_p1);
            if (up_pos) {
                if (k >= 1u) {
                    float s2 = max(dz_w_int[(k - 1u) * nc + cell], 1.0f);
                    float ld = (0.5f * dz_u + s2) / (2.0f * (dz_u + s2));
                    float lu = (0.5f * dz_u + s2) / (2.0f * s2);
                    float lu2 = 1.0f - ld - lu;
                    uint ikm1 = gid - nc;
                    ux_up = ld * ux_p1 + lu * ux0 + lu2 * u_xyz[ikm1];
                    uy_up = ld * uy_p1 + lu * uy0 + lu2 * u_xyz[vol + ikm1];
                    uz_up = ld * uz_p1 + lu * uz0 + lu2 * u_xyz[2u * vol + ikm1];
                }
            } else if (k + 2u < nz) {
                float s2 = max(dz_w_int[(k + 1u) * nc + cell], 1.0f);
                float ld = (0.5f * dz_u + s2) / (2.0f * (dz_u + s2));
                float lu = (0.5f * dz_u + s2) / (2.0f * s2);
                float lu2 = 1.0f - ld - lu;
                uint ikp2 = gid + 2u * nc;
                ux_up = ld * ux0 + lu * ux_p1 + lu2 * u_xyz[ikp2];
                uy_up = ld * uy0 + lu * uy_p1 + lu2 * u_xyz[vol + ikp2];
                uz_up = ld * uz0 + lu * uz_p1 + lu2 * u_xyz[2u * vol + ikp2];
            }
        }
        float ux_dn = ux0, uy_dn = uy0, uz_dn = uz0;
        if (k > 0u) {
            uint ikm1 = gid - nc;
            float ux_m1 = u_xyz[ikm1], uy_m1 = u_xyz[vol + ikm1], uz_m1 = u_xyz[2u * vol + ikm1];
            ux_dn = 0.5f * (ux_m1 + ux0);
            uy_dn = 0.5f * (uy_m1 + uy0);
            uz_dn = 0.5f * (uz_m1 + uz0);
            if (up_pos) {
                if (k >= 2u) {
                    float s2 = max(dz_w_int[(k - 2u) * nc + cell], 1.0f);
                    float ld = (0.5f * dz_d + s2) / (2.0f * (dz_d + s2));
                    float lu = (0.5f * dz_d + s2) / (2.0f * s2);
                    float lu2 = 1.0f - ld - lu;
                    uint ikm2 = gid - 2u * nc;
                    ux_dn = ld * ux0 + lu * ux_m1 + lu2 * u_xyz[ikm2];
                    uy_dn = ld * uy0 + lu * uy_m1 + lu2 * u_xyz[vol + ikm2];
                    uz_dn = ld * uz0 + lu * uz_m1 + lu2 * u_xyz[2u * vol + ikm2];
                }
            } else if (k + 1u < nz) {
                float s2 = max(dz_w_int[k * nc + cell], 1.0f);
                float ld = (0.5f * dz_d + s2) / (2.0f * (dz_d + s2));
                float lu = (0.5f * dz_d + s2) / (2.0f * s2);
                float lu2 = 1.0f - ld - lu;
                uint ikp1 = gid + nc;
                ux_dn = ld * ux_m1 + lu * ux0 + lu2 * u_xyz[ikp1];
                uy_dn = ld * uy_m1 + lu * uy0 + lu2 * u_xyz[vol + ikp1];
                uz_dn = ld * uz_m1 + lu * uz0 + lu2 * u_xyz[2u * vol + ikp1];
            }
        }
        if (k == 0u) {
            float fac = -min(wte_u, 0.0f) / (0.5f * dz_u);
            vadv_x = fac * (ux_up - ux0);
            vadv_y = fac * (uy_up - uy0);
            vadv_z = fac * (uz_up - uz0);
        } else if (k + 1u == nz) {
            float fac = -max(wte_d, 0.0f) / (0.5f * dz_d);
            vadv_x = fac * (ux0 - ux_dn);
            vadv_y = fac * (uy0 - uy_dn);
            vadv_z = fac * (uz0 - uz_dn);
        } else {
            float fac = -w_dir / (0.5f * (dz_u + dz_d));
            vadv_x = fac * (ux_up - ux_dn);
            vadv_y = fac * (uy_up - uy_dn);
            vadv_z = fac * (uz_up - uz_dn);
        }
    } else {
        if (k + 1u < nz) {
            uint int_up = k * nc + cell;
            float wt_u = w_s[(k + 1u) * nc + cell] - u_dot_gradz[int_up];
            float dz_u = max(dz_w_int[int_up], 1.0f);
            float cfl_u = fabs(wt_u) * (dtau / dz_u);
            float wte_u = wt_u / max(cfl_u * 2.5f, 1.0f);
            float bu_u = min(0.35f + 1.5f * cfl_u, 1.0f);
            float coef_u = -0.5f * (wte_u - bu_u * fabs(wte_u)) / dz_u;
            uint ikp1 = gid + nc;
            vadv_x += coef_u * (u_xyz[ikp1] - ux0);
            vadv_y += coef_u * (u_xyz[vol + ikp1] - uy0);
            vadv_z += coef_u * (u_xyz[2u * vol + ikp1] - uz0);
        }
        if (k > 0u) {
            uint int_dn = (k - 1u) * nc + cell;
            float wt_d = w_s[k * nc + cell] - u_dot_gradz[int_dn];
            float dz_d = max(dz_w_int[int_dn], 1.0f);
            float cfl_d = fabs(wt_d) * (dtau / dz_d);
            float wte_d = wt_d / max(cfl_d * 2.5f, 1.0f);
            float bu_d = min(0.35f + 1.5f * cfl_d, 1.0f);
            float coef_d = -0.5f * (wte_d + bu_d * fabs(wte_d)) / dz_d;
            uint ikm1 = gid - nc;
            vadv_x += coef_d * (ux0 - u_xyz[ikm1]);
            vadv_y += coef_d * (uy0 - u_xyz[vol + ikm1]);
            vadv_z += coef_d * (uz0 - u_xyz[2u * vol + ikm1]);
        }
    }

    float rx = r_cell[cell];
    float ry = r_cell[nc + cell];
    float rz = r_cell[2u * nc + cell];
    float fc = f_cell[cell];
    float cor_x = -fc * (ry * uz0 - rz * uy0);
    float cor_y = -fc * (rz * ux0 - rx * uz0);
    float cor_z = -fc * (rx * uy0 - ry * ux0);

    float tx = adv_hx + vadv_x + cor_x;
    float ty = adv_hy + vadv_y + cor_y;
    float tz = adv_hz + vadv_z + cor_z;
    float r_inv = fma(tx, rx, fma(ty, ry, tz * rz));
    tx -= r_inv * rx;
    ty -= r_inv * ry;
    tz -= r_inv * rz;

    if (write_inv != 0u) {
        tend_invisc_out[gid] = tx;
        tend_invisc_out[vol + gid] = ty;
        tend_invisc_out[2u * vol + gid] = tz;
        float r_cor = fma(cor_x, rx, fma(cor_y, ry, cor_z * rz));
        cor_out[gid] = cor_x - r_cor * rx;
        cor_out[vol + gid] = cor_y - r_cor * ry;
        cor_out[2u * vol + gid] = cor_z - r_cor * rz;
    }

    float sx = tx + visc_xyz[gid] + du_ext_xyz[gid];
    float sy = ty + visc_xyz[vol + gid] + du_ext_xyz[vol + gid];
    float sz = tz + visc_xyz[2u * vol + gid] + du_ext_xyz[2u * vol + gid];
    float r_tot = fma(sx, rx, fma(sy, ry, sz * rz));
    tend_tot_out[gid] = sx - r_tot * rx;
    tend_tot_out[vol + gid] = sy - r_tot * ry;
    tend_tot_out[2u * vol + gid] = sz - r_tot * rz;
}

kernel void scvt_ac_prep_edge(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const float* inv_dc      [[buffer(2)]],   // [ne]
    device const float* m_s         [[buffer(3)]],   // [nz, nc]
    device const float* thm_s       [[buffer(4)]],   // [nz, nc]
    device const float* rtot_s      [[buffer(5)]],   // [nz, nc]
    device const float* pres_s      [[buffer(6)]],   // [nz, nc]
    device const float* z_c         [[buffer(7)]],   // [nz, nc]
    device const float* u_ref_e     [[buffer(8)]],   // [nz, ne]
    device const float* tend_a_inv  [[buffer(9)]],   // [3, nz, nc]
    device const float* n_xyz_e     [[buffer(10)]],  // [3, ne]
    device const float* visc_u_c    [[buffer(11)]],  // [nz, ne]
    device const float* du_ext_c    [[buffer(12)]],  // [nz, ne]
    device float4* edge_c4          [[buffer(13)]],  // [nz, ne]
    device float* tend_u_c_out      [[buffer(14)]],  // [nz, ne]
    device const float* p_cell      [[buffer(15)]],  // [nz, nc]
    device float* pgf_s_out         [[buffer(16)]],  // [nz, ne]
    constant ulong4& u_dim          [[buffer(17)]],  // [nz, nc, ne, compute_tend_c]
    constant float4& f_par          [[buffer(18)]],  // [gravity, 0, 0, 0]
    device const float* cor_a       [[buffer(19)]],  // [3, nz, nc]
    device const float* w_lid       [[buffer(20)]],  // [nz]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint do_tend = uint(u_dim.w);
    if (gid >= nz * ne) return;

    float gravity = f_par.x;
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);

    float u_v = u_ref_e[gid];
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
    float a0 = -0.5f * (rt0 * gravity / p0) * dz10;
    float a1 =  0.5f * (rt1 * gravity / p1) * dz10;
    float e0 = (fabs(a0) < 1.0e-3f) ? (a0 * (1.0f + a0 * (0.5f + a0 * (0.16666667f + a0 * 0.041666668f)))) : (exp(a0) - 1.0f);
    float e1 = (fabs(a1) < 1.0e-3f) ? (a1 * (1.0f + a1 * (0.5f + a1 * (0.16666667f + a1 * 0.041666668f)))) : (exp(a1) - 1.0f);
    float fz_avg_sc = (1.0f + 0.5f * (e1 + e0)) * inv_rtot_dc;
    float fz_dif_sc = (e1 - e0) * inv_rtot_dc;
    edge_c4[gid] = float4(fz_avg_sc, fz_dif_sc, m_edge_v, thm_e_v);

    if (do_tend != 0u) {
        uint vol = nz * nc;
        float nx_e = n_xyz_e[e];
        float ny_e = n_xyz_e[ne + e];
        float nz_e = n_xyz_e[2u * ne + e];
        float ax = 0.5f * (tend_a_inv[i0] + tend_a_inv[i1]);
        float ay = 0.5f * (tend_a_inv[vol + i0] + tend_a_inv[vol + i1]);
        float az = 0.5f * (tend_a_inv[2u * vol + i0] + tend_a_inv[2u * vol + i1]);
        float proj_inv = fma(ax, nx_e, fma(ay, ny_e, az * nz_e));
        tend_u_c_out[gid] = proj_inv + visc_u_c[gid] + du_ext_c[gid];

        float cx = 0.5f * (cor_a[i0] + cor_a[i1]);
        float cy = 0.5f * (cor_a[vol + i0] + cor_a[vol + i1]);
        float cz = 0.5f * (cor_a[2u * vol + i0] + cor_a[2u * vol + i1]);
        float proj_cor = fma(cx, nx_e, fma(cy, ny_e, cz * nz_e));
        float wl = w_lid[k];
        float pgf_s = 0.0f;
        if (wl > 0.0f) {
            float pc0 = p_cell[i0];
            float pc1 = p_cell[i1];
            pgf_s = -(fz_avg_sc * (pc1 - pc0) + fz_dif_sc * (0.5f * (pc1 + pc0)));
        }
        // Exact geostrophic-preserving blend: net ker(R) residual == (1 - w_lid) * n2(pgf_s) (Eq. 8.7a).
        pgf_s_out[gid] = (1.0f - wl) * proj_cor - wl * pgf_s;
    }
}

kernel void scvt_ac_geo_pgf_edge(
    device const float* src_e       [[buffer(0)]],   // [nz, ne]
    device const float* xyz_c       [[buffer(1)]],   // [3, nz, nc]
    device const int* c0            [[buffer(2)]],   // [ne]
    device const int* c1            [[buffer(3)]],   // [ne]
    device const float* n_xyz_e     [[buffer(4)]],   // [3, ne]
    device float* out_e             [[buffer(5)]],   // [nz, ne]
    constant ulong4& u_dim          [[buffer(6)]],   // [nz, nc, ne, mode]
    constant float4& f_par          [[buffer(7)]],   // [eps_cb4, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint mode = uint(u_dim.w);
    if (gid >= nz * ne) return;
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint vol = nz * nc;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);
    float ax = 0.5f * (xyz_c[i0] + xyz_c[i1]);
    float ay = 0.5f * (xyz_c[vol + i0] + xyz_c[vol + i1]);
    float az = 0.5f * (xyz_c[2u * vol + i0] + xyz_c[2u * vol + i1]);
    float proj = fma(ax, n_xyz_e[e], fma(ay, n_xyz_e[ne + e], az * n_xyz_e[2u * ne + e]));
    float s = src_e[gid];
    if (mode == 0u) {
        out_e[gid] = s - proj;
    } else if (mode == 2u) {
        // 4th-order deconvolved slow-tendency update: (proj + visc + du_ext) + (proj - P(R(proj)))
        out_e[gid] += (s - proj);
    } else {
        float eps = f_par.x;
        out_e[gid] -= fma(1.0f - eps, s, eps * proj);
    }
}

kernel void scvt_ac_stage_u_xyz_update(
    device const float* u0_a          [[buffer(0)]],   // [3, nz, nc]
    device const float* tend_a_slow   [[buffer(1)]],   // [3, nz, nc]
    device const float* u0_c          [[buffer(2)]],   // [nz, ne]
    device const float* u_c_new       [[buffer(3)]],   // [nz, ne]
    device const float* tend_c_slow   [[buffer(4)]],   // [nz, ne]
    device const float* sponge_c      [[buffer(5)]],   // [nz]
    device const int* eoc             [[buffer(6)]],   // [nc, 6]
    device const float* esgn          [[buffer(7)]],   // [nc, 6]
    device const float* recon_w       [[buffer(8)]],   // [3, nc, 6]
    device const float* r_cell        [[buffer(9)]],   // [3, nc]
    device float* u_a_out             [[buffer(10)]],  // [3, nz, nc]
    constant ulong4& u_dim            [[buffer(11)]],  // [nz, nc, ne, n_ac]
    constant float4& f_par            [[buffer(12)]],  // [dt_ac, 0, 0, 0]
    uint gid                          [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_ac = uint(u_dim.w);
    uint vol = nz * nc;
    if (gid >= vol) return;

    float dt_ac = f_par.x;
    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint nc6 = nc * 6u;
    uint k_e = k * ne;

    float alpha = 1.0f / (1.0f + dt_ac * sponge_c[k]);
    float pow_a = 1.0f;
    float sum_a = 0.0f;
    for (uint m = 0u; m < n_ac; ++m) {
        pow_a *= alpha;
        sum_a += pow_a;
    }
    float s_dt = dt_ac * sum_a;

    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;
    for (uint s = 0u; s < 6u; ++s) {
        if (esgn[c6 + s] != 0.0f) {
            uint e = uint(eoc[c6 + s]);
            uint ge = k_e + e;
            float imp_e = u_c_new[ge] - pow_a * u0_c[ge] - s_dt * tend_c_slow[ge];
            px = fma(imp_e, recon_w[c6 + s], px);
            py = fma(imp_e, recon_w[nc6 + c6 + s], py);
            pz = fma(imp_e, recon_w[2u * nc6 + c6 + s], pz);
        }
    }

    float ux = pow_a * u0_a[gid] + s_dt * tend_a_slow[gid] + px;
    float uy = pow_a * u0_a[vol + gid] + s_dt * tend_a_slow[vol + gid] + py;
    float uz = pow_a * u0_a[2u * vol + gid] + s_dt * tend_a_slow[2u * vol + gid] + pz;

    float rx = r_cell[cell];
    float ry = r_cell[nc + cell];
    float rz = r_cell[2u * nc + cell];
    float rad = fma(ux, rx, fma(uy, ry, uz * rz));
    u_a_out[gid] = ux - rad * rx;
    u_a_out[vol + gid] = uy - rad * ry;
    u_a_out[2u * vol + gid] = uz - rad * rz;
}

kernel void scvt_ac_rot_couple_edge(
    device const float* u_edge_c   [[buffer(0)]],   // [nz, ne]
    device const float* u_a_edge   [[buffer(1)]],   // [nz, ne]
    device const float* d_zeta     [[buffer(2)]],   // [nz, nv]
    device const int* v0           [[buffer(3)]],   // [ne]
    device const int* v1           [[buffer(4)]],   // [ne]
    device const float* dv_edge    [[buffer(5)]],   // [ne]
    device float* u_c_out          [[buffer(6)]],   // [nz, ne]
    device float* u_diff_out       [[buffer(7)]],   // [nz, ne]
    constant ulong4& u_dim         [[buffer(8)]],   // [nz, nv, ne, 0]
    constant float4& f_par         [[buffer(9)]],   // [gamma_rot*dx2, 0, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint kv = k * nv;
    float dv = max(dv_edge[e], 100.0f);
    float du = -f_par.x * ((d_zeta[kv + uint(v1[e])] - d_zeta[kv + uint(v0[e])]) / dv);
    float uco = u_edge_c[gid] + du;
    u_c_out[gid] = uco;
    u_diff_out[gid] = u_a_edge[gid] - uco;
}

kernel void scvt_ac_div_couple_cell(
    device const float* u_a_in     [[buffer(0)]],   // [3, nz, nc]
    device const float* d_div      [[buffer(1)]],   // [nz, nc]
    device const int* eoc          [[buffer(2)]],   // [nc, 6]
    device const float* esgn       [[buffer(3)]],   // [nc, 6]
    device const int* c0           [[buffer(4)]],   // [ne]
    device const int* c1           [[buffer(5)]],   // [ne]
    device const float* inv_dc     [[buffer(6)]],   // [ne]
    device const float* recon_w    [[buffer(7)]],   // [3, nc, 6]
    device const float* r_cell     [[buffer(8)]],   // [3, nc]
    device float* u_a_out          [[buffer(9)]],   // [3, nz, nc]
    constant ulong4& u_dim         [[buffer(10)]],  // [nz, nc, ne, 0]
    constant float4& f_par         [[buffer(11)]],  // [gamma_div*dx2, 0, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint nc6 = nc * 6u;
    uint kc = k * nc;

    float dx = 0.0f;
    float dy = 0.0f;
    float dz = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        if (esgn[c6 + m] != 0.0f) {
            uint e = uint(eoc[c6 + m]);
            float g_e = (d_div[kc + uint(c1[e])] - d_div[kc + uint(c0[e])]) * inv_dc[e];
            dx = fma(g_e, recon_w[c6 + m], dx);
            dy = fma(g_e, recon_w[nc6 + c6 + m], dy);
            dz = fma(g_e, recon_w[2u * nc6 + c6 + m], dz);
        }
    }
    float sc = f_par.x;
    float ux = fma(sc, dx, u_a_in[gid]);
    float uy = fma(sc, dy, u_a_in[vol + gid]);
    float uz = fma(sc, dz, u_a_in[2u * vol + gid]);

    float rx = r_cell[cell];
    float ry = r_cell[nc + cell];
    float rz = r_cell[2u * nc + cell];
    float rad = fma(ux, rx, fma(uy, ry, uz * rz));
    u_a_out[gid] = ux - rad * rx;
    u_a_out[vol + gid] = uy - rad * ry;
    u_a_out[2u * vol + gid] = uz - rad * rz;
}

kernel void scvt_ac_reconstruct_comb_cell(
    device const float* a_xyz      [[buffer(0)]],   // [3, nz, nc]
    device const float* u_edge     [[buffer(1)]],   // [nz, ne]
    device const int* eoc          [[buffer(2)]],   // [nc, 6]
    device const float* esgn       [[buffer(3)]],   // [nc, 6]
    device const float* recon_w    [[buffer(4)]],   // [3, nc, 6]
    device const float* r_cell     [[buffer(5)]],   // [3, nc]
    device float* out_xyz          [[buffer(6)]],   // [3, nz, nc]
    constant ulong4& u_dim         [[buffer(7)]],   // [nz, nc, ne, do_tan]
    constant float4& f_par         [[buffer(8)]],   // [scale_e, 0, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint do_tan = uint(u_dim.w);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint nc6 = nc * 6u;
    uint ke = k * ne;

    float ux = 0.0f;
    float uy = 0.0f;
    float uz = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        if (esgn[c6 + m] != 0.0f) {
            float val = u_edge[ke + uint(eoc[c6 + m])];
            ux = fma(val, recon_w[c6 + m], ux);
            uy = fma(val, recon_w[nc6 + c6 + m], uy);
            uz = fma(val, recon_w[2u * nc6 + c6 + m], uz);
        }
    }
    float sc = f_par.x;
    float ox = fma(sc, ux, a_xyz[gid]);
    float oy = fma(sc, uy, a_xyz[vol + gid]);
    float oz = fma(sc, uz, a_xyz[2u * vol + gid]);
    if (do_tan != 0u) {
        float rx = r_cell[cell];
        float ry = r_cell[nc + cell];
        float rz = r_cell[2u * nc + cell];
        float rad = fma(ox, rx, fma(oy, ry, oz * rz));
        ox -= rad * rx;
        oy -= rad * ry;
        oz -= rad * rz;
    }
    out_xyz[gid] = ox;
    out_xyz[vol + gid] = oy;
    out_xyz[2u * vol + gid] = oz;
}

kernel void scvt_ac_nullspace_finish_cell(
    device const float* u_base     [[buffer(0)]],   // [3, nz, nc]
    device const float* n1_xyz     [[buffer(1)]],   // [3, nz, nc]
    device const float* u_n1_edge  [[buffer(2)]],   // [nz, ne]
    device const int* eoc          [[buffer(3)]],   // [nc, 6]
    device const float* esgn       [[buffer(4)]],   // [nc, 6]
    device const float* recon_w    [[buffer(5)]],   // [3, nc, 6]
    device const float* r_cell     [[buffer(6)]],   // [3, nc]
    device float* u_out            [[buffer(7)]],   // [3, nz, nc]
    constant ulong4& u_dim         [[buffer(8)]],   // [nz, nc, ne, 0]
    constant float4& f_par         [[buffer(9)]],   // [alpha, 0, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint vol = nz * nc;
    if (gid >= vol) return;

    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint nc6 = nc * 6u;
    uint ke = k * ne;

    float rx_e = 0.0f;
    float ry_e = 0.0f;
    float rz_e = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        if (esgn[c6 + m] != 0.0f) {
            float val = u_n1_edge[ke + uint(eoc[c6 + m])];
            rx_e = fma(val, recon_w[c6 + m], rx_e);
            ry_e = fma(val, recon_w[nc6 + c6 + m], ry_e);
            rz_e = fma(val, recon_w[2u * nc6 + c6 + m], rz_e);
        }
    }
    float alpha = f_par.x;
    float n2x = n1_xyz[gid] - rx_e;
    float n2y = n1_xyz[vol + gid] - ry_e;
    float n2z = n1_xyz[2u * vol + gid] - rz_e;
    float ox = u_base[gid] - alpha * n2x;
    float oy = u_base[vol + gid] - alpha * n2y;
    float oz = u_base[2u * vol + gid] - alpha * n2z;

    float rc_x = r_cell[cell];
    float rc_y = r_cell[nc + cell];
    float rc_z = r_cell[2u * nc + cell];
    float rad = fma(ox, rc_x, fma(oy, rc_y, oz * rc_z));
    u_out[gid] = ox - rad * rc_x;
    u_out[vol + gid] = oy - rad * rc_y;
    u_out[2u * vol + gid] = oz - rad * rc_z;
}

kernel void scvt_ac_pre_rk3_edge_visc(
    device const int* c0           [[buffer(0)]],   // [ne]
    device const int* c1           [[buffer(1)]],   // [ne]
    device const float* inv_dc     [[buffer(2)]],   // [ne]
    device const float* grad_div   [[buffer(3)]],   // [nz, ne]
    device const float* lap4_u     [[buffer(4)]],   // [nz, ne]
    device const float* lap2_div   [[buffer(5)]],   // [nz, nc]
    device const float* m0         [[buffer(6)]],   // [nz, nc]
    device const float* lap2_th    [[buffer(7)]],   // [nz, nc]
    device float* visc_div_out     [[buffer(8)]],   // [nz, ne]
    device float* visc_u_out       [[buffer(9)]],   // [nz, ne]
    device float* flx_th4_out      [[buffer(10)]],  // [nz, ne]
    constant ulong4& u_dim         [[buffer(11)]],  // [nz, nc, ne, 0]
    constant float4& f_par         [[buffer(12)]],  // [c_div*dx2, c4_div*dx2^2, c4_u*dx2, c4_s*dx2^2]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);
    float idc = inv_dc[e];

    float g_lap2_div = (lap2_div[i1] - lap2_div[i0]) * idc;
    float vd = fma(f_par.x, grad_div[gid], -f_par.y * g_lap2_div);
    visc_div_out[gid] = vd;
    visc_u_out[gid] = fma(-f_par.z, lap4_u[gid], vd);

    float m_e = 0.5f * (m0[i0] + m0[i1]);
    flx_th4_out[gid] = f_par.w * m_e * ((lap2_th[i1] - lap2_th[i0]) * idc);
}

kernel void scvt_caas_ratio_limit(
    device const float* q_iso      [[buffer(0)]],   // [S, nz, nc]
    device const float* q_ref      [[buffer(1)]],   // [nz, nc]
    device const float* q_iso_prev [[buffer(2)]],   // [S, nz, nc]
    device const float* q_ref_prev [[buffer(3)]],   // [nz, nc]
    device const float* mass       [[buffer(4)]],   // [nz, nc]
    device const int* nbr_cells    [[buffer(5)]],   // [nc, 6]
    device const float* r_fill     [[buffer(6)]],   // [S, nz, nc] (unused when has_r_fill == 0)
    device float* q_iso_out        [[buffer(7)]],   // [S, nz, nc]
    device float* leftover         [[buffer(8)]],   // [S, nc]
    constant ulong4& u_dim         [[buffer(9)]],   // [S, nz, nc, has_r_fill]
    uint gid                       [[thread_position_in_grid]]
) {
    // AOBA Formulation Eq. (8.8); Bradley et al. (2019), SIAM J. Sci. Comput., 41(3), C161-C193.
    uint n_s = uint(u_dim.x);
    uint nz = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint has_r_fill = uint(u_dim.w);
    if (gid >= n_s * nc || nz == 0u || nz > 64u) return;
    uint s = gid / nc;
    uint c = gid - s * nc;
    uint c6 = c * 6u;
    uint nb0 = uint(nbr_cells[c6 + 0u]);
    uint nb1 = uint(nbr_cells[c6 + 1u]);
    uint nb2 = uint(nbr_cells[c6 + 2u]);
    uint nb3 = uint(nbr_cells[c6 + 3u]);
    uint nb4 = uint(nbr_cells[c6 + 4u]);
    uint nb5 = uint(nbr_cells[c6 + 5u]);
    uint s_off = s * nz * nc;

    float r_lo_a[64];
    float r_hi_a[64];
    for (uint k = 0u; k < nz; ++k) {
        uint kc = k * nc;
        float rlo = 1.0e6f;
        float rhi = -1.0e6f;
        float qr; uint ir; float rv;
        ir = kc + c;   qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        ir = kc + nb0; qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        ir = kc + nb1; qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        ir = kc + nb2; qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        ir = kc + nb3; qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        ir = kc + nb4; qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        ir = kc + nb5; qr = q_ref_prev[ir]; if (qr > 1.0e-12f) { rv = q_iso_prev[s_off + ir] / max(qr, 1.0e-12f); rlo = min(rlo, rv); rhi = max(rhi, rv); }
        r_lo_a[k] = rlo;
        r_hi_a[k] = rhi;
    }

    float ex_sum = 0.0f;
    float ex_comp = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float lo = r_lo_a[k];
        float hi = r_hi_a[k];
        if (k > 0u)       { lo = min(lo, r_lo_a[k - 1u]); hi = max(hi, r_hi_a[k - 1u]); }
        if (k + 1u < nz)  { lo = min(lo, r_lo_a[k + 1u]); hi = max(hi, r_hi_a[k + 1u]); }
        uint ir = k * nc + c;
        uint is = s_off + ir;
        float mk = mass[ir];
        float m_ref = q_ref[ir] * mk;
        float i_raw = q_iso[is] * mk;
        float imin = i_raw;
        float imax = i_raw;
        if (hi >= lo) {
            imin = lo * m_ref;
            imax = hi * m_ref;
        } else if (has_r_fill != 0u) {
            float rf = r_fill[is] * m_ref;
            imin = rf;
            imax = rf;
        }
        float iclip = min(max(i_raw, imin), imax);
        float d_ex = i_raw - iclip;
        float t_ex = ex_sum + d_ex;
        ex_comp += (fabs(ex_sum) >= fabs(d_ex)) ? ((ex_sum - t_ex) + d_ex) : ((d_ex - t_ex) + ex_sum);
        ex_sum = t_ex;
    }
    float excess = ex_sum + ex_comp;

    float rm_sum = 0.0f;
    float rm_comp = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float lo = r_lo_a[k];
        float hi = r_hi_a[k];
        if (k > 0u)       { lo = min(lo, r_lo_a[k - 1u]); hi = max(hi, r_hi_a[k - 1u]); }
        if (k + 1u < nz)  { lo = min(lo, r_lo_a[k + 1u]); hi = max(hi, r_hi_a[k + 1u]); }
        uint ir = k * nc + c;
        uint is = s_off + ir;
        float mk = mass[ir];
        float m_ref = q_ref[ir] * mk;
        float i_raw = q_iso[is] * mk;
        float imin = i_raw;
        float imax = i_raw;
        if (hi >= lo) {
            imin = lo * m_ref;
            imax = hi * m_ref;
        } else if (has_r_fill != 0u) {
            float rf = r_fill[is] * m_ref;
            imin = rf;
            imax = rf;
        }
        float iclip = min(max(i_raw, imin), imax);
        float rm = (excess > 0.0f) ? (imax - iclip) : (iclip - imin);
        float t_rm = rm_sum + rm;
        rm_comp += (fabs(rm_sum) >= fabs(rm)) ? ((rm_sum - t_rm) + rm) : ((rm - t_rm) + rm_sum);
        rm_sum = t_rm;
    }
    float room_sum = rm_sum + rm_comp;
    float sgn = (excess > 0.0f) ? 1.0f : ((excess < 0.0f) ? -1.0f : 0.0f);
    float frac = min(fabs(excess) / max(room_sum, 1.0e-30f), 1.0f);
    float moved = sgn * frac * room_sum;

    if (has_r_fill != 0u) {
        for (uint k = 0u; k < nz; ++k) {
            float lo = r_lo_a[k];
            float hi = r_hi_a[k];
            if (k > 0u)       { lo = min(lo, r_lo_a[k - 1u]); hi = max(hi, r_hi_a[k - 1u]); }
            if (k + 1u < nz)  { lo = min(lo, r_lo_a[k + 1u]); hi = max(hi, r_hi_a[k + 1u]); }
            uint ir = k * nc + c;
            uint is = s_off + ir;
            float mk = mass[ir];
            float m_ref = q_ref[ir] * mk;
            float i_raw = q_iso[is] * mk;
            float imin = i_raw;
            float imax = i_raw;
            if (hi >= lo) {
                imin = lo * m_ref;
                imax = hi * m_ref;
            } else {
                float rf = r_fill[is] * m_ref;
                imin = rf;
                imax = rf;
            }
            float iclip = min(max(i_raw, imin), imax);
            float rm = (excess > 0.0f) ? (imax - iclip) : (iclip - imin);
            float i_new = iclip + sgn * frac * rm;
            q_iso_out[is] = max(i_new / max(mk, 1.0e-30f), 0.0f);
        }
        leftover[gid] = excess - moved;
    } else {
        float in_sum = 0.0f;
        float in_comp = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            float lo = r_lo_a[k];
            float hi = r_hi_a[k];
            if (k > 0u)       { lo = min(lo, r_lo_a[k - 1u]); hi = max(hi, r_hi_a[k - 1u]); }
            if (k + 1u < nz)  { lo = min(lo, r_lo_a[k + 1u]); hi = max(hi, r_hi_a[k + 1u]); }
            uint ir = k * nc + c;
            uint is = s_off + ir;
            float mk = mass[ir];
            float m_ref = q_ref[ir] * mk;
            float i_raw = q_iso[is] * mk;
            float imin = i_raw;
            float imax = i_raw;
            if (hi >= lo) {
                imin = lo * m_ref;
                imax = hi * m_ref;
            }
            float iclip = min(max(i_raw, imin), imax);
            float rm = (excess > 0.0f) ? (imax - iclip) : (iclip - imin);
            float i_new = iclip + sgn * frac * rm;
            q_iso_out[is] = i_new;
            float t_in = in_sum + i_new;
            in_comp += (fabs(in_sum) >= fabs(i_new)) ? ((in_sum - t_in) + i_new) : ((i_new - t_in) + in_sum);
            in_sum = t_in;
        }
        float scale = 1.0f + (excess - moved) / max(in_sum + in_comp, 1.0e-30f);
        for (uint k = 0u; k < nz; ++k) {
            uint ir = k * nc + c;
            uint is = s_off + ir;
            q_iso_out[is] = max((q_iso_out[is] * scale) / max(mass[ir], 1.0e-30f), 0.0f);
        }
        leftover[gid] = 0.0f;
    }
}

kernel void scvt_monotone_hyper6_q_edge(
    device const float* q          [[buffer(0)]],   // [nz, nc]
    device const float* l1         [[buffer(1)]],   // [nz, nc]: dx2 * lap2(q)
    device const float* l2         [[buffer(2)]],   // [nz, nc]: dx2 * lap2(l1)
    device const float* m          [[buffer(3)]],   // [nz, nc]
    device const int* c0           [[buffer(4)]],   // [ne]
    device const int* c1           [[buffer(5)]],   // [ne]
    device const float* dc_edge    [[buffer(6)]],   // [ne]
    device const float* inv_dc     [[buffer(7)]],   // [ne]
    device float* out_flx          [[buffer(8)]],   // [nz, ne]
    constant ulong4& u_dim         [[buffer(9)]],   // [nz, nc, ne, 0]
    constant float4& f_par         [[buffer(10)]],  // [c6_dx2_dt, cap_fac, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * ne) return;
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);
    float dq = q[i1] - q[i0];
    float c1_0 = l1[i0];
    float c1_1 = l1[i1];
    float flx = 0.0f;
    if (c1_0 * c1_1 < 0.0f && dq != 0.0f) {
        float m0 = m[i0];
        float m1 = m[i1];
        float m_e = 0.5f * (m0 + m1);
        float flx_raw = -f_par.x * m_e * ((l2[i1] - l2[i0]) * inv_dc[e]);
        if (flx_raw * dq < 0.0f) {
            float cap = f_par.y * min(m0, m1) * dc_edge[e] * fabs(dq);
            float sgn = (dq > 0.0f) ? -1.0f : 1.0f;
            flx = sgn * min(fabs(flx_raw), cap);
        }
    }
    out_flx[gid] = flx;
}

kernel void scvt_monotone_hyper6_q_cell(
    device const int* eoc          [[buffer(0)]],   // [nc, 6]
    device const float* div_w      [[buffer(1)]],   // [nc, 6]
    device const float* flx        [[buffer(2)]],   // [nz, ne]
    device const float* m          [[buffer(3)]],   // [nz, nc]
    device const float* q_in       [[buffer(4)]],   // [nz, nc]
    device float* q_out            [[buffer(5)]],   // [nz, nc]
    constant ulong4& u_dim         [[buffer(6)]],   // [nz, nc, ne, 0]
    constant float4& f_par         [[buffer(7)]],   // [dt, 0, 0, 0]
    uint gid                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nz * nc) return;
    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint k_e = k * ne;
    float acc = 0.0f;
    for (uint s = 0u; s < 6u; ++s) {
        float dw = div_w[c6 + s];
        if (dw != 0.0f) {
            acc = fma(dw, flx[k_e + uint(eoc[c6 + s])], acc);
        }
    }
    float inv_m = 1.0f / max(m[gid], 1.0e-7f);
    q_out[gid] = max(0.0f, q_in[gid] - f_par.x * acc * inv_m);
}

kernel void scvt_agrid_fast_cell_u(
    device const int* eoc           [[buffer(0)]],   // [nc, 6]
    device const float* esgn        [[buffer(1)]],   // [nc, 6]
    device const int* c0            [[buffer(2)]],   // [ne]
    device const int* c1            [[buffer(3)]],   // [ne]
    device const float4* edge_c4    [[buffer(4)]],   // [nz, ne]
    device const float* p_cell      [[buffer(5)]],   // [nz, nc]
    device const float* recon_w     [[buffer(6)]],   // [3, nc, 6]
    device const float* r_cell      [[buffer(7)]],   // [3, nc]
    device const float* sponge_c    [[buffer(8)]],   // [nz]
    device const float* tend_a_slow [[buffer(9)]],   // [3, nz, nc]
    device const float* u_xyz_cur   [[buffer(10)]],  // [3, nz, nc]
    device float* pgf_xyz_out       [[buffer(11)]],  // [3, nz, nc]
    device float* u_xyz_next        [[buffer(12)]],  // [3, nz, nc]
    constant ulong4& u_dim          [[buffer(13)]],  // [nz, nc, ne, 0]
    constant float4& f_par          [[buffer(14)]],  // [dt_ac, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint vol = nz * nc;
    if (gid >= vol) return;

    float dt_ac = f_par.x;
    uint k = gid / nc;
    uint cell = gid - k * nc;
    uint c6 = cell * 6u;
    uint nc6 = nc * 6u;
    uint k_c = k * nc;
    uint k_e = k * ne;

    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        if (esgn[c6 + m] != 0.0f) {
            uint e = uint(eoc[c6 + m]);
            uint ge = k_e + e;
            float4 ec = edge_c4[ge];
            float p0 = p_cell[k_c + uint(c0[e])];
            float p1 = p_cell[k_c + uint(c1[e])];
            float pgf = -fma(ec.x, (p1 - p0), ec.y * (0.5f * (p1 + p0)));
            px = fma(pgf, recon_w[c6 + m], px);
            py = fma(pgf, recon_w[nc6 + c6 + m], py);
            pz = fma(pgf, recon_w[2u * nc6 + c6 + m], pz);
        }
    }
    pgf_xyz_out[gid] = px;
    pgf_xyz_out[vol + gid] = py;
    pgf_xyz_out[2u * vol + gid] = pz;

    float inv_sp = 1.0f / (1.0f + dt_ac * sponge_c[k]);
    float ux = (u_xyz_cur[gid] + dt_ac * (tend_a_slow[gid] + px)) * inv_sp;
    float uy = (u_xyz_cur[vol + gid] + dt_ac * (tend_a_slow[vol + gid] + py)) * inv_sp;
    float uz = (u_xyz_cur[2u * vol + gid] + dt_ac * (tend_a_slow[2u * vol + gid] + pz)) * inv_sp;

    float rx = r_cell[cell];
    float ry = r_cell[nc + cell];
    float rz = r_cell[2u * nc + cell];
    float rad = fma(ux, rx, fma(uy, ry, uz * rz));
    u_xyz_next[gid] = ux - rad * rx;
    u_xyz_next[vol + gid] = uy - rad * ry;
    u_xyz_next[2u * vol + gid] = uz - rad * rz;
}

kernel void scvt_agrid_fast_edge_rc(
    device const int* c0            [[buffer(0)]],   // [ne]
    device const int* c1            [[buffer(1)]],   // [ne]
    device const float4* edge_c4    [[buffer(2)]],   // [nz, ne]
    device const float* sponge_c    [[buffer(3)]],   // [nz]
    device const float* p_cell      [[buffer(4)]],   // [nz, nc]
    device const float* u_xyz_next  [[buffer(5)]],   // [3, nz, nc]
    device const float* pgf_xyz     [[buffer(6)]],   // [3, nz, nc]
    device const float* n_xyz_e     [[buffer(7)]],   // [3, ne]
    device const float* u_rc_cur    [[buffer(8)]],   // [nz, ne]
    device float* u_rc_next         [[buffer(9)]],   // [nz, ne]
    device float2* uh_fTh           [[buffer(10)]],  // [nz, ne]
    device float* uh_accum          [[buffer(11)]],  // [nz, ne]
    constant ulong4& u_dim          [[buffer(12)]],  // [nz, nc, ne, accum]
    constant float4& f_par          [[buffer(13)]],  // [dt_ac, alpha_rc, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint accum = uint(u_dim.w);
    if (gid >= nz * ne) return;

    uint k = gid / ne;
    uint e = gid - k * ne;
    uint vol = nz * nc;
    uint i0 = k * nc + uint(c0[e]);
    uint i1 = k * nc + uint(c1[e]);

    float4 ec = edge_c4[gid];
    float p0 = p_cell[i0];
    float p1 = p_cell[i1];
    float pgf_e = -fma(ec.x, (p1 - p0), ec.y * (0.5f * (p1 + p0)));

    float nx = n_xyz_e[e];
    float ny = n_xyz_e[ne + e];
    float nz_e = n_xyz_e[2u * ne + e];

    float ubx = 0.5f * (u_xyz_next[i0] + u_xyz_next[i1]);
    float uby = 0.5f * (u_xyz_next[vol + i0] + u_xyz_next[vol + i1]);
    float ubz = 0.5f * (u_xyz_next[2u * vol + i0] + u_xyz_next[2u * vol + i1]);
    float u_bar = fma(ubx, nx, fma(uby, ny, ubz * nz_e));

    float pbx = 0.5f * (pgf_xyz[i0] + pgf_xyz[i1]);
    float pby = 0.5f * (pgf_xyz[vol + i0] + pgf_xyz[vol + i1]);
    float pbz = 0.5f * (pgf_xyz[2u * vol + i0] + pgf_xyz[2u * vol + i1]);
    float pgf_bar = fma(pbx, nx, fma(pby, ny, pbz * nz_e));

    float dt_ac = f_par.x;
    float alpha_rc = f_par.y;
    float inv_sp = 1.0f / (1.0f + dt_ac * sponge_c[k]);
    float urc_n = u_bar + (alpha_rc * dt_ac * inv_sp) * (pgf_e - pgf_bar);
    float uh = ec.z * (1.10f * urc_n - 0.10f * u_rc_cur[gid]);

    u_rc_next[gid] = urc_n;
    uh_fTh[gid] = float2(uh, uh * ec.w);
    if (accum != 0u) {
        uh_accum[gid] += uh;
    }
}

// ============================================================================
// Ocean 3D OGCM Dual-Vertex B-Grid & Helmholtz-Coupled B-C Grid GPU Kernels
// ============================================================================

kernel void ogcm_project_vert_edge(
    device const int* wet_e_idx     [[buffer(0)]],   // [n_wet_e]
    device const float* u_vert_xyz  [[buffer(1)]],   // [3, nzo, nv]
    device const int* v0            [[buffer(2)]],   // [ne]
    device const int* v1            [[buffer(3)]],   // [ne]
    device const float* n_xyz_e     [[buffer(4)]],   // [3, ne]
    device const float* wet_ef      [[buffer(5)]],   // [nzo, ne]
    device float* u_edge_out        [[buffer(6)]],   // [nzo, ne]
    constant ulong4& u_dim          [[buffer(7)]],   // [nzo, nv, ne, n_wet_e]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    if (tid >= n_wet) return;

    uint gid = uint(wet_e_idx[tid]);
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint vol = nzo * nv;
    uint i0 = k * nv + uint(v0[e]);
    uint i1 = k * nv + uint(v1[e]);

    float ux = 0.5f * (u_vert_xyz[i0] + u_vert_xyz[i1]);
    float uy = 0.5f * (u_vert_xyz[vol + i0] + u_vert_xyz[vol + i1]);
    float uz = 0.5f * (u_vert_xyz[2u * vol + i0] + u_vert_xyz[2u * vol + i1]);
    u_edge_out[gid] = wet_ef[gid] * fma(ux, n_xyz_e[e], fma(uy, n_xyz_e[ne + e], uz * n_xyz_e[2u * ne + e]));
}

kernel void ogcm_bc_build_vert_wet_cache(
    device const float* wet_ef      [[buffer(0)]],   // [nzo, ne]
    device const int* eov           [[buffer(1)]],   // [nv, 3]
    device const float* n_tan_ve    [[buffer(2)]],   // [3, nv, 3]
    device uchar* vert_kind_out     [[buffer(3)]],   // [nzo, nv] (0=dry, 1=coast, 2=interior)
    device float* t_coast_unit_out  [[buffer(4)]],   // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(5)]],   // [nzo, nv, ne, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint vol = nzo * nv;
    if (gid >= vol) return;

    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    float n_wet = 0.0f;
    float tcx = 0.0f, tcy = 0.0f, tcz = 0.0f;
    for (uint m = 0u; m < 3u; ++m) {
        uint e = uint(eov[v3 + m]);
        float w = wet_ef[k_e + e];
        n_wet += w;
        tcx = fma(w, n_tan_ve[v3 + m], tcx);
        tcy = fma(w, n_tan_ve[nv3 + v3 + m], tcy);
        tcz = fma(w, n_tan_ve[2u * nv3 + v3 + m], tcz);
    }

    uchar kind = 0u;
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (n_wet > 2.5f) {
        kind = 2u;
    } else if (n_wet > 0.5f) {
        kind = 1u;
        float tn2 = fma(tcx, tcx, fma(tcy, tcy, tcz * tcz));
        float inv_tn = (tn2 > 1.0e-12f) ? rsqrt(max(tn2, 1.0e-12f)) : 0.0f;
        ox = tcx * inv_tn;
        oy = tcy * inv_tn;
        oz = tcz * inv_tn;
    }
    vert_kind_out[gid] = kind;
    t_coast_unit_out[gid] = ox;
    t_coast_unit_out[vol + gid] = oy;
    t_coast_unit_out[2u * vol + gid] = oz;
}

kernel void ogcm_reconstruct_vert_xyz(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_edge      [[buffer(1)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(2)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(3)]],   // [nzo, nv]
    device const float* u_base      [[buffer(4)]],   // [3, nzo, nv] (optional add base when (u_dim.w & 1) != 0)
    device const int* eov           [[buffer(5)]],   // [nv, 3]
    device const float* vert_recon  [[buffer(6)]],   // [3, nv, 3]
    device const float* n_tan_ve    [[buffer(7)]],   // [3, nv, 3]
    device float* u_vert_out        [[buffer(8)]],   // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(9)]],   // [nzo, nv, ne, add_base | (n_wet_v << 1)]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint add_base = uint(u_dim.w) & 1u;
    uint n_wet = uint(u_dim.w) >> 1u;
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    if (kind == 2u) {
        float ue0 = u_edge[k_e + uint(eov[v3])];
        float ue1 = u_edge[k_e + uint(eov[v3 + 1u])];
        float ue2 = u_edge[k_e + uint(eov[v3 + 2u])];
        ux = fma(ue0, vert_recon[v3], fma(ue1, vert_recon[v3 + 1u], ue2 * vert_recon[v3 + 2u]));
        uy = fma(ue0, vert_recon[nv3 + v3], fma(ue1, vert_recon[nv3 + v3 + 1u], ue2 * vert_recon[nv3 + v3 + 2u]));
        uz = fma(ue0, vert_recon[2u * nv3 + v3], fma(ue1, vert_recon[2u * nv3 + v3 + 1u], ue2 * vert_recon[2u * nv3 + v3 + 2u]));
    } else {
        uint e0 = uint(eov[v3]);
        uint e1 = uint(eov[v3 + 1u]);
        uint e2 = uint(eov[v3 + 2u]);
        float ue0 = u_edge[k_e + e0] * wet_ef[k_e + e0];
        float ue1 = u_edge[k_e + e1] * wet_ef[k_e + e1];
        float ue2 = u_edge[k_e + e2] * wet_ef[k_e + e2];
        ux = fma(ue0, n_tan_ve[v3], fma(ue1, n_tan_ve[v3 + 1u], ue2 * n_tan_ve[v3 + 2u]));
        uy = fma(ue0, n_tan_ve[nv3 + v3], fma(ue1, n_tan_ve[nv3 + v3 + 1u], ue2 * n_tan_ve[nv3 + v3 + 2u]));
        uz = fma(ue0, n_tan_ve[2u * nv3 + v3], fma(ue1, n_tan_ve[2u * nv3 + v3 + 1u], ue2 * n_tan_ve[2u * nv3 + v3 + 2u]));
    }
    if (add_base != 0u) {
        ux += u_base[gid];
        uy += u_base[vol + gid];
        uz += u_base[2u * vol + gid];
    }
    u_vert_out[gid] = ux;
    u_vert_out[vol + gid] = uy;
    u_vert_out[2u * vol + gid] = uz;
}

kernel void ogcm_bgrid_tan_lap2_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* v_in        [[buffer(1)]],   // [3, nzo, nv]
    device const float* wet_ef      [[buffer(2)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(3)]],   // [nzo, nv]
    device const float* t_coast_u   [[buffer(4)]],   // [3, nzo, nv]
    device const int* eov           [[buffer(5)]],   // [nv, 3]
    device const int* nb_v          [[buffer(6)]],   // [nv, 3]
    device const float* lap_v_w     [[buffer(7)]],   // [nv, 3]
    device const float* r_vert      [[buffer(8)]],   // [3, nv]
    device const float* lap2_base   [[buffer(9)]],   // [3, nzo, nv]
    device float* v_out             [[buffer(10)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(11)]],  // [nzo, nv, ne, combine | (n_wet_v << 1)]
    constant float4& f_par          [[buffer(12)]],  // [dc2, a_h_b_nd, nu_4_b_nd, 0]
    device float* lap2_nu4_out      [[buffer(13)]],  // [3, nzo, nv] (Pass 1 dynamic nu4 * lap2)
    constant float4& f_par2         [[buffer(14)]],  // [c_smag_b, nu4_b_max_nd, dyn_flag, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint combine = uint(u_dim.w) & 1u;
    uint n_wet = uint(u_dim.w) >> 1u;
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];
    float dc2 = f_par.x;
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint k_e = k * ne;
    uint k_v = k * nv;

    float v0x = v_in[gid];
    float v0y = v_in[vol + gid];
    float v0z = v_in[2u * vol + gid];

    float lx = 0.0f, ly = 0.0f, lz = 0.0f;
    float s_sq = 0.0f;
    if (kind == 2u) {
        #pragma unroll
        for (uint m = 0u; m < 3u; ++m) {
            uint j = k_v + uint(nb_v[v3 + m]);
            float w = lap_v_w[v3 + m];
            float dux = v_in[j] - v0x;
            float duy = v_in[vol + j] - v0y;
            float duz = v_in[2u * vol + j] - v0z;
            lx = fma(w, dux, lx);
            ly = fma(w, duy, ly);
            lz = fma(w, duz, lz);
            s_sq = fma(dux, dux, fma(duy, duy, fma(duz, duz, s_sq)));
        }
    } else {
        #pragma unroll
        for (uint m = 0u; m < 3u; ++m) {
            uint e = uint(eov[v3 + m]);
            float w_e = wet_ef[k_e + e];
            if (w_e > 0.0f) {
                uint j = k_v + uint(nb_v[v3 + m]);
                float w = lap_v_w[v3 + m] * w_e;
                float dux = v_in[j] - v0x;
                float duy = v_in[vol + j] - v0y;
                float duz = v_in[2u * vol + j] - v0z;
                lx = fma(w, dux, lx);
                ly = fma(w, duy, ly);
                lz = fma(w, duz, lz);
                s_sq = fma(w_e, fma(dux, dux, fma(duy, duy, duz * duz)), s_sq);
            }
        }
    }
    lx *= dc2;
    ly *= dc2;
    lz *= dc2;

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(lx, rx, fma(ly, ry, lz * rz));
        ox = lx - rad * rx;
        oy = ly - rad * ry;
        oz = lz - rad * rz;
    } else {
        float tcx = t_coast_u[gid];
        float tcy = t_coast_u[vol + gid];
        float tcz = t_coast_u[2u * vol + gid];
        float par = fma(lx, tcx, fma(ly, tcy, lz * tcz));
        ox = par * tcx;
        oy = par * tcy;
        oz = par * tcz;
    }
    if (combine != 0u) {
        float ah = f_par.y;
        float nu4 = f_par.z;
        ox = ah * lap2_base[gid] - nu4 * ox;
        oy = ah * lap2_base[vol + gid] - nu4 * oy;
        oz = ah * lap2_base[2u * vol + gid] - nu4 * oz;
    } else if (f_par2.z > 0.5f) {
        float s_b = sqrt(max(s_sq / max(dc2, 1.0f), 0.0f));
        float nu4_b_eff = clamp(max(f_par.z, f_par2.x * s_b), 0.0f, f_par2.y);
        lap2_nu4_out[gid] = nu4_b_eff * ox;
        lap2_nu4_out[vol + gid] = nu4_b_eff * oy;
        lap2_nu4_out[2u * vol + gid] = nu4_b_eff * oz;
    }
    v_out[gid] = ox;
    v_out[vol + gid] = oy;
    v_out[2u * vol + gid] = oz;
}

kernel void ogcm_bgrid_biharm_combine(
    device const float* lap2        [[buffer(0)]],   // [3 * nzo * nv]
    device const float* lap4        [[buffer(1)]],   // [3 * nzo * nv]
    device float* visc_out          [[buffer(2)]],   // [3 * nzo * nv]
    constant ulong4& u_dim          [[buffer(3)]],   // [3 * nzo * nv, 0, 0, 0]
    constant float4& f_par          [[buffer(4)]],   // [a_h_b_nd, nu_4_b_nd, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint n_tot = uint(u_dim.x);
    if (gid >= n_tot) return;
    visc_out[gid] = f_par.x * lap2[gid] - f_par.y * lap4[gid];
}

kernel void ogcm_bgrid_pgf_force_edge(
    device const float* p_bern      [[buffer(0)]],   // [nzo, nc]
    device const float* tau_n_e     [[buffer(1)]],   // [ne]
    device const float* tau_w_h_e   [[buffer(2)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(3)]],   // [nzo, ne]
    device const int* c0            [[buffer(4)]],   // [ne]
    device const int* c1            [[buffer(5)]],   // [ne]
    device const float* inv_dc_e    [[buffer(6)]],   // [ne]
    device float* pgf_e_out         [[buffer(7)]],   // [nzo, ne]
    device float* force_e_out       [[buffer(8)]],   // [nzo, ne]
    constant ulong4& u_dim          [[buffer(9)]],   // [nzo, nc, ne, 0]
    constant float4& f_par          [[buffer(10)]],  // [inv_rho, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    if (gid >= nzo * ne) return;

    float w_e = wet_ef[gid];
    if (w_e <= 0.0f) {
        pgf_e_out[gid] = 0.0f;
        force_e_out[gid] = 0.0f;
        return;
    }
    float inv_rho = f_par.x;
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint k_c = k * nc;
    float dp = p_bern[k_c + uint(c1[e])] - p_bern[k_c + uint(c0[e])];
    float pgf = (-inv_rho * dp * inv_dc_e[e]) * w_e;
    pgf_e_out[gid] = pgf;
    force_e_out[gid] = pgf + (inv_rho * tau_n_e[e] * tau_w_h_e[gid]) * w_e;
}

kernel void ogcm_bgrid_f_fixed_vert(
    device const float* u_vert_0    [[buffer(0)]],   // [3, nzo, nv]
    device const float* force_e     [[buffer(1)]],   // [nzo, ne]
    device const float* visc_v      [[buffer(2)]],   // [3, nzo, nv]
    device const float* w_vel       [[buffer(3)]],   // [nzo + 1, nc]
    device const float* h_v_safe    [[buffer(4)]],   // [nzo, nv]
    device const float* wet_ef      [[buffer(5)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(6)]],   // [nzo, nv]
    device const float* t_coast_u   [[buffer(7)]],   // [3, nzo, nv]
    device const float* wet_int_vf  [[buffer(8)]],   // [nzo - 1, nv]
    device const int* eov           [[buffer(9)]],   // [nv, 3]
    device const int* cov           [[buffer(10)]],  // [nv, 3]
    device const float* vert_recon  [[buffer(11)]],  // [3, nv, 3]
    device const float* n_tan_ve    [[buffer(12)]],  // [3, nv, 3]
    device const float* r_vert      [[buffer(13)]],  // [3, nv]
    device float* f_fixed_out       [[buffer(14)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(15)]],  // [nzo, nv, ne, nc]
    constant float4& f_par          [[buffer(16)]],  // [dt, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint nc = uint(u_dim.w);
    uint vol = nzo * nv;
    if (gid >= vol) return;

    uchar kind = vert_kind[gid];
    if (kind == 0u) {
        f_fixed_out[gid] = 0.0f;
        f_fixed_out[vol + gid] = 0.0f;
        f_fixed_out[2u * vol + gid] = 0.0f;
        return;
    }

    float dt = f_par.x;
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (kind == 2u) {
        float fe0 = force_e[k_e + uint(eov[v3])];
        float fe1 = force_e[k_e + uint(eov[v3 + 1u])];
        float fe2 = force_e[k_e + uint(eov[v3 + 2u])];
        fx = fma(fe0, vert_recon[v3], fma(fe1, vert_recon[v3 + 1u], fe2 * vert_recon[v3 + 2u]));
        fy = fma(fe0, vert_recon[nv3 + v3], fma(fe1, vert_recon[nv3 + v3 + 1u], fe2 * vert_recon[nv3 + v3 + 2u]));
        fz = fma(fe0, vert_recon[2u * nv3 + v3], fma(fe1, vert_recon[2u * nv3 + v3 + 1u], fe2 * vert_recon[2u * nv3 + v3 + 2u]));
    } else {
        uint e0 = uint(eov[v3]);
        uint e1 = uint(eov[v3 + 1u]);
        uint e2 = uint(eov[v3 + 2u]);
        float fe0 = force_e[k_e + e0] * wet_ef[k_e + e0];
        float fe1 = force_e[k_e + e1] * wet_ef[k_e + e1];
        float fe2 = force_e[k_e + e2] * wet_ef[k_e + e2];
        fx = fma(fe0, n_tan_ve[v3], fma(fe1, n_tan_ve[v3 + 1u], fe2 * n_tan_ve[v3 + 2u]));
        fy = fma(fe0, n_tan_ve[nv3 + v3], fma(fe1, n_tan_ve[nv3 + v3 + 1u], fe2 * n_tan_ve[nv3 + v3 + 2u]));
        fz = fma(fe0, n_tan_ve[2u * nv3 + v3], fma(fe1, n_tan_ve[2u * nv3 + v3 + 1u], fe2 * n_tan_ve[2u * nv3 + v3 + 2u]));
    }
    fx += visc_v[gid];
    fy += visc_v[vol + gid];
    fz += visc_v[2u * vol + gid];

    float cfl_lim = 0.45f / max(dt, 1.0f);
    bool do_vadv = (f_par.z < 0.5f);
    float hv = h_v_safe[gid];
    uint c_a = uint(cov[v3]);
    uint c_b = uint(cov[v3 + 1u]);
    uint c_c = uint(cov[v3 + 2u]);
    float u0x = u_vert_0[gid];
    float u0y = u_vert_0[vol + gid];
    float u0z = u_vert_0[2u * vol + gid];

    if (do_vadv && k + 1u < nzo) {
        float wi_b = wet_int_vf[gid];
        if (wi_b > 0.0f) {
            uint wb_off = (k + 1u) * nc;
            float w_bel = ((w_vel[wb_off + c_a] + w_vel[wb_off + c_b] + w_vel[wb_off + c_c]) / 3.0f) * wi_b;
            if (w_bel > 0.0f) {
                float fac = min(w_bel / hv, cfl_lim) * wi_b;
                uint g_dn = gid + nv;
                fx -= fac * (u0x - u_vert_0[g_dn]);
                fy -= fac * (u0y - u_vert_0[vol + g_dn]);
                fz -= fac * (u0z - u_vert_0[2u * vol + g_dn]);
            }
        }
    }
    if (do_vadv && k > 0u) {
        float wi_a = wet_int_vf[gid - nv];
        if (wi_a > 0.0f) {
            uint wa_off = k * nc;
            float w_abv = ((w_vel[wa_off + c_a] + w_vel[wa_off + c_b] + w_vel[wa_off + c_c]) / 3.0f) * wi_a;
            if (w_abv < 0.0f) {
                float fac = min((-w_abv) / hv, cfl_lim) * wi_a;
                uint g_up = gid - nv;
                fx += fac * (u_vert_0[g_up] - u0x);
                fy += fac * (u_vert_0[vol + g_up] - u0y);
                fz += fac * (u_vert_0[2u * vol + g_up] - u0z);
            }
        }
    }

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(fx, rx, fma(fy, ry, fz * rz));
        ox = fx - rad * rx;
        oy = fy - rad * ry;
        oz = fz - rad * rz;
    } else {
        float tcx = t_coast_u[gid];
        float tcy = t_coast_u[vol + gid];
        float tcz = t_coast_u[2u * vol + gid];
        float par = fma(fx, tcx, fma(fy, tcy, fz * tcz));
        ox = par * tcx;
        oy = par * tcy;
        oz = par * tcz;
    }
    f_fixed_out[gid] = ox;
    f_fixed_out[vol + gid] = oy;
    f_fixed_out[2u * vol + gid] = oz;
}

kernel void ogcm_bc_pv_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_edge_s    [[buffer(1)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(2)]],   // [nzo, nv]
    device const int* eov           [[buffer(3)]],   // [nv, 3]
    device const float* esv_dc      [[buffer(4)]],   // [nv, 3]
    device const float* inv_area_v  [[buffer(5)]],   // [nv]
    device const float* f_vert      [[buffer(6)]],   // [nv]
    device float* q_out             [[buffer(7)]],   // [nzo, nv]
    constant ulong4& u_dim          [[buffer(8)]],   // [nzo, nv, ne, n_wet_v]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    if (tid >= n_wet) return;
    uint gid = uint(wet_v_idx[tid]);
    if (vert_kind[gid] != 2u) {
        q_out[gid] = 0.0f;
        return;
    }
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint k_e = k * ne;
    float ue0 = u_edge_s[k_e + uint(eov[v3])];
    float ue1 = u_edge_s[k_e + uint(eov[v3 + 1u])];
    float ue2 = u_edge_s[k_e + uint(eov[v3 + 2u])];
    float circ = fma(esv_dc[v3], ue0, fma(esv_dc[v3 + 1u], ue1, esv_dc[v3 + 2u] * ue2));
    q_out[gid] = circ * inv_area_v[v] + f_vert[v];
}

kernel void ogcm_bgrid_rk3_stage_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_vert_0    [[buffer(1)]],   // [3, nzo, nv]
    device const float* u_vert_s    [[buffer(2)]],   // [3, nzo, nv]
    device const float* u_edge_s    [[buffer(3)]],   // [nzo, ne]
    device const float* f_fixed_v   [[buffer(4)]],   // [3, nzo, nv]
    device const float* is_bot_vf   [[buffer(5)]],   // [nzo, nv]
    device const float* wet_ef      [[buffer(6)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(7)]],   // [nzo, nv]
    device const float* t_coast_u   [[buffer(8)]],   // [3, nzo, nv]
    device const int* eov           [[buffer(9)]],   // [nv, 3]
    device const float* esv_dc      [[buffer(10)]],  // [nv, 3]
    device const float* inv_area_v  [[buffer(11)]],  // [nv]
    device const float* f_vert      [[buffer(12)]],  // [nv]
    device const float* r_vert      [[buffer(13)]],  // [3, nv]
    device const float* n_tan_ve    [[buffer(14)]],  // [3, nv, 3]
    device const float* vert_recon  [[buffer(15)]],  // [3, nv, 3]
    device const float* n_xyz_e     [[buffer(16)]],  // [3, ne]
    device const float* w_e_skew    [[buffer(17)]],  // [nzo, ne]
    device const float* inv_skew_v  [[buffer(18)]],  // [nzo, nv]
    device float* u_vert_out        [[buffer(19)]],  // [3, nzo, nv]
    device float* lamb_v_out        [[buffer(20)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(21)]],  // [nzo, nv, ne, write_lamb | (n_wet_v << 1)]
    constant float4& f_par          [[buffer(22)]],  // [rk_dt, r_rayleigh, u_max, c_apvm_dt]
    device const float* q_buf       [[buffer(23)]],  // [nzo, nv] (APVM potential vorticity)
    device const int* nb_v          [[buffer(24)]],  // [nv, 3]
    device const float* grad_q_w    [[buffer(25)]],  // [3, nv, 3]
    device const float* dv_min_v    [[buffer(26)]],  // [nv]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint write_lamb = uint(u_dim.w) & 1u;
    uint n_wet = uint(u_dim.w) >> 1u;
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];

    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    float circ = 0.0f;
    float ucx = 0.0f, ucy = 0.0f, ucz = 0.0f;
    float fvx = 0.0f, fvy = 0.0f, fvz = 0.0f;
    if (kind == 2u) {
        uint e0 = uint(eov[v3]);
        uint e1 = uint(eov[v3 + 1u]);
        uint e2 = uint(eov[v3 + 2u]);
        float ue0 = u_edge_s[k_e + e0];
        float ue1 = u_edge_s[k_e + e1];
        float ue2 = u_edge_s[k_e + e2];
        circ = fma(esv_dc[v3], ue0, fma(esv_dc[v3 + 1u], ue1, esv_dc[v3 + 2u] * ue2));
        if (write_lamb != 0u) {
            float fw0 = w_e_skew[k_e + e0] * ue0;
            float fw1 = w_e_skew[k_e + e1] * ue1;
            float fw2 = w_e_skew[k_e + e2] * ue2;
            fvx = fma(fw0, n_xyz_e[e0], fma(fw1, n_xyz_e[e1], fw2 * n_xyz_e[e2]));
            fvy = fma(fw0, n_xyz_e[ne + e0], fma(fw1, n_xyz_e[ne + e1], fw2 * n_xyz_e[ne + e2]));
            fvz = fma(fw0, n_xyz_e[2u * ne + e0], fma(fw1, n_xyz_e[2u * ne + e1], fw2 * n_xyz_e[2u * ne + e2]));
        }
    } else {
        uint e0 = uint(eov[v3]);
        uint e1 = uint(eov[v3 + 1u]);
        uint e2 = uint(eov[v3 + 2u]);
        float ue0 = u_edge_s[k_e + e0] * wet_ef[k_e + e0];
        float ue1 = u_edge_s[k_e + e1] * wet_ef[k_e + e1];
        float ue2 = u_edge_s[k_e + e2] * wet_ef[k_e + e2];
        ucx = fma(ue0, n_tan_ve[v3], fma(ue1, n_tan_ve[v3 + 1u], ue2 * n_tan_ve[v3 + 2u]));
        ucy = fma(ue0, n_tan_ve[nv3 + v3], fma(ue1, n_tan_ve[nv3 + v3 + 1u], ue2 * n_tan_ve[nv3 + v3 + 2u]));
        ucz = fma(ue0, n_tan_ve[2u * nv3 + v3], fma(ue1, n_tan_ve[2u * nv3 + v3 + 1u], ue2 * n_tan_ve[2u * nv3 + v3 + 2u]));
    }

    float zeta_v = (kind == 2u) ? (circ * inv_area_v[v]) : 0.0f;
    float om = zeta_v + f_vert[v];
    float rx = r_vert[v];
    float ry = r_vert[nv + v];
    float rz = r_vert[2u * nv + v];

    float u_max = max(f_par.z, 0.5f);
    if (write_lamb != 0u && kind == 1u) {
        float ox = ucx, oy = ucy, oz = ucz;
        float spd2 = fma(ox, ox, fma(oy, oy, oz * oz));
        if (spd2 > u_max * u_max) {
            float sc = u_max * rsqrt(max(spd2, 1.0e-12f));
            ox *= sc; oy *= sc; oz *= sc;
        }
        // Planetary Coriolis vector at coastal vertex for coastal-strait edges (n_int == 0)
        float fv = f_vert[v];
        lamb_v_out[gid] = -fv * (ry * oz - rz * oy);
        lamb_v_out[vol + gid] = -fv * (rz * ox - rx * oz);
        lamb_v_out[2u * vol + gid] = -fv * (rx * oy - ry * ox);
        u_vert_out[gid] = ox;
        u_vert_out[vol + gid] = oy;
        u_vert_out[2u * vol + gid] = oz;
        return;
    }

    float usx = clamp(u_vert_s[gid], -u_max, u_max);
    float usy = clamp(u_vert_s[vol + gid], -u_max, u_max);
    float usz = clamp(u_vert_s[2u * vol + gid], -u_max, u_max);

    float u_mag = sqrt(max(fma(usx, usx, fma(usy, usy, usz * usz)), 0.0f));
    float c_apvm_dt = f_par.w;
    if (kind == 2u && c_apvm_dt > 0.0f) {
        float q0 = q_buf[gid];
        float tau_a = min(c_apvm_dt, 0.25f * dv_min_v[v] / max(u_mag, 0.05f));
        float adv_q = 0.0f;
        uint k_v = k * nv;
        #pragma unroll
        for (uint m = 0u; m < 3u; ++m) {
            uint j = k_v + uint(nb_v[v3 + m]);
            if (vert_kind[j] == 2u) {
                float ug = fma(usx, grad_q_w[v3 + m], fma(usy, grad_q_w[nv3 + v3 + m], usz * grad_q_w[2u * nv3 + v3 + m]));
                adv_q = fma(ug, q_buf[j] - q0, adv_q);
            }
        }
        om = q0 - tau_a * adv_q;
    }

    if (write_lamb != 0u) {
        float sc_l = -om * inv_skew_v[gid];
        lamb_v_out[gid] = sc_l * (ry * fvz - rz * fvy);
        lamb_v_out[vol + gid] = sc_l * (rz * fvx - rx * fvz);
        lamb_v_out[2u * vol + gid] = sc_l * (rx * fvy - ry * fvx);
    }

    float lx = -om * (ry * usz - rz * usy);
    float ly = -om * (rz * usx - rx * usz);
    float lz = -om * (rx * usy - ry * usx);

    float rk_dt = f_par.x;
    float r_ray = f_par.y;
    float r_coast = (write_lamb == 0u && kind == 1u) ? (2.5e-2f * sqrt(max(inv_area_v[v], 0.0f)) * max(u_mag, 0.10f)) : 0.0f;
    float r_tot = r_ray + r_coast + is_bot_vf[gid] * max(u_mag, 0.05f);
    float inv_d = 1.0f / (1.0f + rk_dt * r_tot);

    float urx = (u_vert_0[gid] + rk_dt * (f_fixed_v[gid] + lx)) * inv_d;
    float ury = (u_vert_0[vol + gid] + rk_dt * (f_fixed_v[vol + gid] + ly)) * inv_d;
    float urz = (u_vert_0[2u * vol + gid] + rk_dt * (f_fixed_v[2u * vol + gid] + lz)) * inv_d;

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float rad = fma(urx, rx, fma(ury, ry, urz * rz));
        ox = urx - rad * rx;
        oy = ury - rad * ry;
        oz = urz - rad * rz;
    } else {
        float tcx = t_coast_u[gid];
        float tcy = t_coast_u[vol + gid];
        float tcz = t_coast_u[2u * vol + gid];
        float par = fma(urx, tcx, fma(ury, tcy, urz * tcz));
        ox = par * tcx;
        oy = par * tcy;
        oz = par * tcz;
    }

    float spd2 = fma(ox, ox, fma(oy, oy, oz * oz));
    if (spd2 > u_max * u_max) {
        float sc = u_max * rsqrt(max(spd2, 1.0e-12f));
        ox *= sc;
        oy *= sc;
        oz *= sc;
    }
    u_vert_out[gid] = ox;
    u_vert_out[vol + gid] = oy;
    u_vert_out[2u * vol + gid] = oz;
}

kernel void ogcm_bgrid_mom_vdiff_vert(
    device const float* u_vert_in   [[buffer(0)]],   // [3, nzo, nv]
    device const float* av_diag     [[buffer(1)]],   // [nzo - 1, nc]
    device const float* h_v_safe    [[buffer(2)]],   // [nzo, nv]
    device const float* dz_int_v    [[buffer(3)]],   // [nzo - 1, nv]
    device const uchar* vert_kind   [[buffer(4)]],   // [nzo, nv]
    device const float* t_coast_u   [[buffer(5)]],   // [3, nzo, nv]
    device const float* wet_int_vf  [[buffer(6)]],   // [nzo - 1, nv]
    device const int* cov           [[buffer(7)]],   // [nv, 3]
    device const float* r_vert      [[buffer(8)]],   // [3, nv]
    device float* u_vert_out        [[buffer(9)]],   // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(10)]],  // [nzo, nv, ne, nc]
    constant float4& f_par          [[buffer(11)]],  // [dt, u_max, 0, 0]
    device const int* wet_v0_idx    [[buffer(12)]],  // [n_wet_v0] surface-wet vertices
    constant ulong4& u_dim2         [[buffer(13)]],  // [n_wet_v0, 0, 0, 0]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint nc = uint(u_dim.w);
    uint n_wet_v0 = uint(u_dim2.x);
    if (gid >= n_wet_v0 || nzo > 64u) return;

    uint v = uint(wet_v0_idx[gid]);
    uint vol = nzo * nv;

    float dt = f_par.x;
    float u_max = max(f_par.y, 0.5f);
    uint v3 = v * 3u;
    uint c_a = uint(cov[v3]);
    uint c_b = uint(cov[v3 + 1u]);
    uint c_c = uint(cov[v3 + 2u]);

    float cp_arr[64];
    float dx_arr[64];
    float dy_arr[64];
    float dz_arr[64];

    float c_m_prev = 0.0f;
    for (uint k = 0u; k < nzo; ++k) {
        uint g_k = k * nv + v;
        float hv = max(h_v_safe[g_k], 0.1f);
        float a_k = (k == 0u) ? 0.0f : (-c_m_prev / hv);
        float c_m_cur = 0.0f;
        if (k + 1u < nzo) {
            float wiv = wet_int_vf[g_k];
            if (wiv > 0.0f) {
                uint av_off = k * nc;
                float av_v = (
                    max(av_diag[av_off + c_a], 0.0f)
                    + max(av_diag[av_off + c_b], 0.0f)
                    + max(av_diag[av_off + c_c], 0.0f)
                ) / 3.0f;
                c_m_cur = (dt * av_v / max(dz_int_v[g_k], 0.1f)) * wiv;
            }
        }
        float d_k = (k + 1u < nzo) ? (-c_m_cur / hv) : 0.0f;
        float b_k = 1.0f - a_k - d_k;
        c_m_prev = c_m_cur;

        float rx_k = clamp(u_vert_in[g_k], -u_max, u_max);
        float ry_k = clamp(u_vert_in[vol + g_k], -u_max, u_max);
        float rz_k = clamp(u_vert_in[2u * vol + g_k], -u_max, u_max);

        if (k == 0u) {
            float inv_b = 1.0f / max(b_k, 1.0e-6f);
            cp_arr[0] = (nzo > 1u) ? (d_k * inv_b) : 0.0f;
            dx_arr[0] = rx_k * inv_b;
            dy_arr[0] = ry_k * inv_b;
            dz_arr[0] = rz_k * inv_b;
        } else {
            float inv_den = 1.0f / max(b_k - a_k * cp_arr[k - 1u], 1.0e-6f);
            cp_arr[k] = (k + 1u < nzo) ? (d_k * inv_den) : 0.0f;
            dx_arr[k] = (rx_k - a_k * dx_arr[k - 1u]) * inv_den;
            dy_arr[k] = (ry_k - a_k * dy_arr[k - 1u]) * inv_den;
            dz_arr[k] = (rz_k - a_k * dz_arr[k - 1u]) * inv_den;
        }
    }

    float rx_v = r_vert[v];
    float ry_v = r_vert[nv + v];
    float rz_v = r_vert[2u * nv + v];

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int ki = int(nzo) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        if (k + 1u == nzo) {
            sx = dx_arr[k];
            sy = dy_arr[k];
            sz = dz_arr[k];
        } else {
            sx = dx_arr[k] - cp_arr[k] * sx;
            sy = dy_arr[k] - cp_arr[k] * sy;
            sz = dz_arr[k] - cp_arr[k] * sz;
        }
        uint g_k = k * nv + v;
        uchar kind = vert_kind[g_k];
        float ox = 0.0f, oy = 0.0f, oz = 0.0f;
        if (kind == 2u) {
            float rad = fma(sx, rx_v, fma(sy, ry_v, sz * rz_v));
            ox = sx - rad * rx_v;
            oy = sy - rad * ry_v;
            oz = sz - rad * rz_v;
        } else if (kind == 1u) {
            float tcx = t_coast_u[g_k];
            float tcy = t_coast_u[vol + g_k];
            float tcz = t_coast_u[2u * vol + g_k];
            float par = fma(sx, tcx, fma(sy, tcy, sz * tcz));
            ox = par * tcx;
            oy = par * tcy;
            oz = par * tcz;
        }
        if (kind != 0u) {
            float spd2 = fma(ox, ox, fma(oy, oy, oz * oz));
            if (spd2 > u_max * u_max) {
                float sc = u_max * rsqrt(max(spd2, 1.0e-12f));
                ox *= sc;
                oy *= sc;
                oz *= sc;
            }
        }
        u_vert_out[g_k] = ox;
        u_vert_out[vol + g_k] = oy;
        u_vert_out[2u * vol + g_k] = oz;
    }
}

kernel void ogcm_bc_helmholtz_psi_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_c_star    [[buffer(1)]],   // [nzo, ne]
    device const float* u_b2c       [[buffer(2)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(3)]],   // [nzo, nv]
    device const int* eov           [[buffer(4)]],   // [nv, 3]
    device const float* esv_dc      [[buffer(5)]],   // [nv, 3]
    device const float* psi_scale_v [[buffer(6)]],   // [nv]
    device float* psi_v_out         [[buffer(7)]],   // [nzo, nv]
    constant ulong4& u_dim          [[buffer(8)]],   // [nzo, nv, ne, n_wet_v]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    if (vert_kind[gid] != 2u) {
        psi_v_out[gid] = 0.0f;
        return;
    }

    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint k_e = k * ne;

    float circ = 0.0f;
    for (uint m = 0u; m < 3u; ++m) {
        uint idx_e = k_e + uint(eov[v3 + m]);
        float du = u_c_star[idx_e] - u_b2c[idx_e];
        circ = fma(esv_dc[v3 + m], du, circ);
    }
    psi_v_out[gid] = circ * psi_scale_v[v];
}

kernel void ogcm_bc_helmholtz_edge(
    device const int* wet_e_idx     [[buffer(0)]],   // [n_wet_e]
    device const float* u_c_star    [[buffer(1)]],   // [nzo, ne]
    device const float* psi_v       [[buffer(2)]],   // [nzo, nv]
    device const float* d_div_c     [[buffer(3)]],   // [nzo, nc]
    device const float* area_c      [[buffer(4)]],   // [nc]
    device const float* wet_cf      [[buffer(5)]],   // [nzo, nc]
    device const int* v0            [[buffer(6)]],   // [ne]
    device const int* v1            [[buffer(7)]],   // [ne]
    device const int* c0            [[buffer(8)]],   // [ne]
    device const int* c1            [[buffer(9)]],   // [ne]
    device const float* inv_dv_e    [[buffer(10)]],  // [ne]
    device const float* inv_dc_e    [[buffer(11)]],  // [ne]
    device float* u_c_out           [[buffer(12)]],  // [nzo, ne]
    device float* du_b_div_e_out    [[buffer(13)]],  // [nzo, ne]
    constant ulong4& u_dim          [[buffer(14)]],  // [nzo, nv, ne, nc]
    constant ulong4& u_dim2         [[buffer(15)]],  // [n_wet_e, 0, 0, 0]
    constant float4& f_par          [[buffer(16)]],  // [gamma_rot, gamma_div, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint nc = uint(u_dim.w);
    uint n_wet = uint(u_dim2.x);
    if (tid >= n_wet) return;

    uint gid = uint(wet_e_idx[tid]);
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint k_v = k * nv;
    uint k_c = k * nc;

    float p0 = psi_v[k_v + uint(v0[e])];
    float p1 = psi_v[k_v + uint(v1[e])];
    float du_rot = -f_par.x * (p1 - p0) * inv_dv_e[e];
    u_c_out[gid] = u_c_star[gid] + du_rot;

    uint ic0 = uint(c0[e]);
    uint ic1 = uint(c1[e]);
    float wc0 = wet_cf[k_c + ic0];
    float wc1 = wet_cf[k_c + ic1];
    float d0 = d_div_c[k_c + ic0] * wc0;
    float d1 = d_div_c[k_c + ic1] * wc1;
    float a_edge = 0.5f * (area_c[ic0] + area_c[ic1]);
    float w_pair = (wc0 > 0.5f && wc1 > 0.5f) ? 1.0f : 0.0f;
    // 0.125 <= 1/(4*sqrt(3)) = 0.1443 guarantees 1-step Jacobi contraction on SCVT hexagons/pentagons
    du_b_div_e_out[gid] = (-f_par.y * 0.125f * a_edge * (d1 - d0) * inv_dc_e[e]) * w_pair;
}

kernel void ogcm_bc_div_cell_wet(
    device const int* eoc           [[buffer(0)]],   // [nc, 6] (-1 on pentagon slot 5)
    device const float* div_w       [[buffer(1)]],   // [nc, 6]
    device const float* u_c_star    [[buffer(2)]],   // [nzo, ne]
    device const float* u_b2c       [[buffer(3)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(4)]],   // [nzo, ne]
    device const float* wet_cf      [[buffer(5)]],   // [nzo, nc]
    device float* div_out           [[buffer(6)]],   // [nzo, nc]
    constant ulong4& u_dim          [[buffer(7)]],   // [nzo, nc, ne, n_wet_c]
    device const int* wet_c_idx     [[buffer(8)]],   // [n_wet_c]
    uint gid                        [[thread_position_in_grid]]
) {
    uint nc = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet_c = uint(u_dim.w);
    if (gid >= n_wet_c) return;
    uint cell_g = uint(wet_c_idx[gid]);
    uint k = cell_g / nc;
    uint c = cell_g - k * nc;
    uint c6 = c * 6u;
    uint eb = k * ne;
    float acc = 0.0f;
    for (uint m = 0u; m < 6u; ++m) {
        int e_raw = eoc[c6 + m];
        if (e_raw >= 0) {
            uint ei = eb + uint(e_raw);
            float du = (u_c_star[ei] - u_b2c[ei]) * wet_ef[ei];
            acc = fma(div_w[c6 + m], du, acc);
        }
    }
    div_out[cell_g] = acc;
}

kernel void ogcm_project_vert_tangent_xyz(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_vert_in   [[buffer(1)]],   // [3, nzo, nv]
    device const uchar* vert_kind   [[buffer(2)]],   // [nzo, nv]
    device const float* t_coast_u   [[buffer(3)]],   // [3, nzo, nv]
    device const float* r_vert      [[buffer(4)]],   // [3, nv]
    device float* u_vert_out        [[buffer(5)]],   // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(6)]],   // [nzo, nv, ne, n_wet_v]
    constant float4& f_par          [[buffer(7)]],   // [u_max, 0, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint n_wet = uint(u_dim.w);
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];
    uint k = gid / nv;
    uint v = gid - k * nv;
    float u_max = max(f_par.x, 0.5f);
    float ux = clamp(u_vert_in[gid], -u_max, u_max);
    float uy = clamp(u_vert_in[vol + gid], -u_max, u_max);
    float uz = clamp(u_vert_in[2u * vol + gid], -u_max, u_max);

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(ux, rx, fma(uy, ry, uz * rz));
        ox = ux - rad * rx;
        oy = uy - rad * ry;
        oz = uz - rad * rz;
    } else {
        float tcx = t_coast_u[gid];
        float tcy = t_coast_u[vol + gid];
        float tcz = t_coast_u[2u * vol + gid];
        float par = fma(ux, tcx, fma(uy, tcy, uz * tcz));
        ox = par * tcx;
        oy = par * tcy;
        oz = par * tcz;
    }
    float spd2 = fma(ox, ox, fma(oy, oy, oz * oz));
    if (spd2 > u_max * u_max) {
        float sc = u_max * rsqrt(max(spd2, 1.0e-12f));
        ox *= sc;
        oy *= sc;
        oz *= sc;
    }
    u_vert_out[gid] = ox;
    u_vert_out[vol + gid] = oy;
    u_vert_out[2u * vol + gid] = oz;
}

kernel void ogcm_bc_null_n1_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_v_cand    [[buffer(1)]],   // [3, nzo, nv]
    device const float* u_cand_e    [[buffer(2)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(3)]],   // [nzo, nv]
    device const int* eov           [[buffer(4)]],   // [nv, 3]
    device const float* vert_recon  [[buffer(5)]],   // [3, nv, 3]
    device const float* r_vert      [[buffer(6)]],   // [3, nv]
    device float* n1_v_out          [[buffer(7)]],   // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(8)]],   // [nzo, nv, ne, n_wet_v]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    if (vert_kind[gid] != 2u) {
        n1_v_out[gid] = 0.0f;
        n1_v_out[vol + gid] = 0.0f;
        n1_v_out[2u * vol + gid] = 0.0f;
        return;
    }
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    float be0 = u_cand_e[k_e + uint(eov[v3])];
    float be1 = u_cand_e[k_e + uint(eov[v3 + 1u])];
    float be2 = u_cand_e[k_e + uint(eov[v3 + 2u])];
    float rbx = fma(be0, vert_recon[v3], fma(be1, vert_recon[v3 + 1u], be2 * vert_recon[v3 + 2u]));
    float rby = fma(be0, vert_recon[nv3 + v3], fma(be1, vert_recon[nv3 + v3 + 1u], be2 * vert_recon[nv3 + v3 + 2u]));
    float rbz = fma(be0, vert_recon[2u * nv3 + v3], fma(be1, vert_recon[2u * nv3 + v3 + 1u], be2 * vert_recon[2u * nv3 + v3 + 2u]));

    float nx = u_v_cand[gid] - rbx;
    float ny = u_v_cand[vol + gid] - rby;
    float nz_v = u_v_cand[2u * vol + gid] - rbz;

    float rx = r_vert[v];
    float ry = r_vert[nv + v];
    float rz = r_vert[2u * nv + v];
    float rad = fma(nx, rx, fma(ny, ry, nz_v * rz));
    n1_v_out[gid] = nx - rad * rx;
    n1_v_out[vol + gid] = ny - rad * ry;
    n1_v_out[2u * vol + gid] = nz_v - rad * rz;
}

kernel void ogcm_bc_finalize_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_v_cand    [[buffer(1)]],   // [3, nzo, nv]
    device const float* n1_v        [[buffer(2)]],   // [3, nzo, nv]
    device const float* u_c_out     [[buffer(3)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(4)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(5)]],   // [nzo, nv]
    device const int* eov           [[buffer(6)]],   // [nv, 3]
    device const float* vert_recon  [[buffer(7)]],   // [3, nv, 3]
    device const float* n_tan_ve    [[buffer(8)]],   // [3, nv, 3]
    device const float* r_vert      [[buffer(9)]],   // [3, nv]
    device float* u_v_out           [[buffer(10)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(11)]],  // [nzo, nv, ne, n_wet_v]
    constant float4& f_par          [[buffer(12)]],  // [alpha_null, u_max, 0, 0]
    device const float* n1_e        [[buffer(13)]],  // [nzo, ne]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];

    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        // 4th-order dual-vertex ker(P_v) nullspace damping: n2 = n1 - R_v(P_v(n1))
        float ne0 = n1_e[k_e + uint(eov[v3])];
        float ne1 = n1_e[k_e + uint(eov[v3 + 1u])];
        float ne2 = n1_e[k_e + uint(eov[v3 + 2u])];
        float rnx = fma(ne0, vert_recon[v3], fma(ne1, vert_recon[v3 + 1u], ne2 * vert_recon[v3 + 2u]));
        float rny = fma(ne0, vert_recon[nv3 + v3], fma(ne1, vert_recon[nv3 + v3 + 1u], ne2 * vert_recon[nv3 + v3 + 2u]));
        float rnz = fma(ne0, vert_recon[2u * nv3 + v3], fma(ne1, vert_recon[2u * nv3 + v3 + 1u], ne2 * vert_recon[2u * nv3 + v3 + 2u]));

        float alpha_null = f_par.x;
        float n2x = n1_v[gid] - rnx;
        float n2y = n1_v[vol + gid] - rny;
        float n2z = n1_v[2u * vol + gid] - rnz;
        float ux = u_v_cand[gid] - alpha_null * n2x;
        float uy = u_v_cand[vol + gid] - alpha_null * n2y;
        float uz = u_v_cand[2u * vol + gid] - alpha_null * n2z;

        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(ux, rx, fma(uy, ry, uz * rz));
        ox = ux - rad * rx;
        oy = uy - rad * ry;
        oz = uz - rad * rz;
    } else {
        uint e0 = uint(eov[v3]);
        uint e1 = uint(eov[v3 + 1u]);
        uint e2 = uint(eov[v3 + 2u]);
        float ce0 = u_c_out[k_e + e0] * wet_ef[k_e + e0];
        float ce1 = u_c_out[k_e + e1] * wet_ef[k_e + e1];
        float ce2 = u_c_out[k_e + e2] * wet_ef[k_e + e2];
        ox = fma(ce0, n_tan_ve[v3], fma(ce1, n_tan_ve[v3 + 1u], ce2 * n_tan_ve[v3 + 2u]));
        oy = fma(ce0, n_tan_ve[nv3 + v3], fma(ce1, n_tan_ve[nv3 + v3 + 1u], ce2 * n_tan_ve[nv3 + v3 + 2u]));
        oz = fma(ce0, n_tan_ve[2u * nv3 + v3], fma(ce1, n_tan_ve[2u * nv3 + v3 + 1u], ce2 * n_tan_ve[2u * nv3 + v3 + 2u]));
    }

    float u_max = max(f_par.y, 0.5f);
    float spd2 = fma(ox, ox, fma(oy, oy, oz * oz));
    if (spd2 > u_max * u_max) {
        float sc = u_max * rsqrt(max(spd2, 1.0e-12f));
        ox *= sc;
        oy *= sc;
        oz *= sc;
    }
    u_v_out[gid] = ox;
    u_v_out[vol + gid] = oy;
    u_v_out[2u * vol + gid] = oz;
}

kernel void ogcm_bc_f_fixed_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_vert_0    [[buffer(1)]],   // [3, nzo, nv]
    device const float* p_bern      [[buffer(2)]],   // [nzo, nc]
    device const float* tau_n_e     [[buffer(3)]],   // [ne]
    device const float* tau_w_h_e   [[buffer(4)]],   // [nzo, ne]
    device const int* c0            [[buffer(5)]],   // [ne]
    device const int* c1            [[buffer(6)]],   // [ne]
    device const float* inv_dc_e    [[buffer(7)]],   // [ne]
    device const float* visc_v      [[buffer(8)]],   // [3, nzo, nv]
    device const float* w_vel       [[buffer(9)]],   // [nzo + 1, nc]
    device const float* h_v_safe    [[buffer(10)]],  // [nzo, nv]
    device const float* wet_ef      [[buffer(11)]],  // [nzo, ne]
    device const uchar* vert_kind   [[buffer(12)]],  // [nzo, nv]
    device const float* t_coast_u   [[buffer(13)]],  // [3, nzo, nv]
    device const float* wet_int_vf  [[buffer(14)]],  // [nzo - 1, nv]
    device const int* eov           [[buffer(15)]],  // [nv, 3]
    device const int* cov           [[buffer(16)]],  // [nv, 3]
    device const float* vert_recon  [[buffer(17)]],  // [3, nv, 3]
    device const float* n_tan_ve    [[buffer(18)]],  // [3, nv, 3]
    device const float* r_vert      [[buffer(19)]],  // [3, nv]
    device float* f_fixed_out       [[buffer(20)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(21)]],  // [nzo, nv, ne, nc]
    constant ulong4& u_dim2         [[buffer(22)]],  // [n_wet_v, 0, 0, 0]
    constant float4& f_par          [[buffer(23)]],  // [dt, inv_rho, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint nc = uint(u_dim.w);
    uint n_wet = uint(u_dim2.x);
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];

    float dt = f_par.x;
    float inv_rho = f_par.y;
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;
    uint k_c = k * nc;

    float fe_arr[3];
    for (uint m = 0u; m < 3u; ++m) {
        uint e = uint(eov[v3 + m]);
        uint ge = k_e + e;
        float w_e = wet_ef[ge];
        if (w_e > 0.0f) {
            float dp = p_bern[k_c + uint(c1[e])] - p_bern[k_c + uint(c0[e])];
            float pgf = (-inv_rho * dp * inv_dc_e[e]) * w_e;
            fe_arr[m] = pgf + (inv_rho * tau_n_e[e] * tau_w_h_e[ge]) * w_e;
        } else {
            fe_arr[m] = 0.0f;
        }
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (kind == 2u) {
        fx = fma(fe_arr[0], vert_recon[v3], fma(fe_arr[1], vert_recon[v3 + 1u], fe_arr[2] * vert_recon[v3 + 2u]));
        fy = fma(fe_arr[0], vert_recon[nv3 + v3], fma(fe_arr[1], vert_recon[nv3 + v3 + 1u], fe_arr[2] * vert_recon[nv3 + v3 + 2u]));
        fz = fma(fe_arr[0], vert_recon[2u * nv3 + v3], fma(fe_arr[1], vert_recon[2u * nv3 + v3 + 1u], fe_arr[2] * vert_recon[2u * nv3 + v3 + 2u]));
    } else {
        fx = fma(fe_arr[0], n_tan_ve[v3], fma(fe_arr[1], n_tan_ve[v3 + 1u], fe_arr[2] * n_tan_ve[v3 + 2u]));
        fy = fma(fe_arr[0], n_tan_ve[nv3 + v3], fma(fe_arr[1], n_tan_ve[nv3 + v3 + 1u], fe_arr[2] * n_tan_ve[nv3 + v3 + 2u]));
        fz = fma(fe_arr[0], n_tan_ve[2u * nv3 + v3], fma(fe_arr[1], n_tan_ve[2u * nv3 + v3 + 1u], fe_arr[2] * n_tan_ve[2u * nv3 + v3 + 2u]));
    }
    fx += visc_v[gid];
    fy += visc_v[vol + gid];
    fz += visc_v[2u * vol + gid];

    float cfl_lim = 0.45f / max(dt, 1.0f);
    bool do_vadv = (f_par.z < 0.5f);
    float hv = h_v_safe[gid];
    uint c_a = uint(cov[v3]);
    uint c_b = uint(cov[v3 + 1u]);
    uint c_c = uint(cov[v3 + 2u]);
    float u0x = u_vert_0[gid];
    float u0y = u_vert_0[vol + gid];
    float u0z = u_vert_0[2u * vol + gid];

    if (do_vadv && k + 1u < nzo) {
        float wi_b = wet_int_vf[gid];
        if (wi_b > 0.0f) {
            uint wb_off = (k + 1u) * nc;
            float w_bel = ((w_vel[wb_off + c_a] + w_vel[wb_off + c_b] + w_vel[wb_off + c_c]) / 3.0f) * wi_b;
            if (w_bel > 0.0f) {
                float fac = min(w_bel / hv, cfl_lim) * wi_b;
                uint g_dn = gid + nv;
                fx -= fac * (u0x - u_vert_0[g_dn]);
                fy -= fac * (u0y - u_vert_0[vol + g_dn]);
                fz -= fac * (u0z - u_vert_0[2u * vol + g_dn]);
            }
        }
    }
    if (do_vadv && k > 0u) {
        float wi_a = wet_int_vf[gid - nv];
        if (wi_a > 0.0f) {
            uint wa_off = k * nc;
            float w_abv = ((w_vel[wa_off + c_a] + w_vel[wa_off + c_b] + w_vel[wa_off + c_c]) / 3.0f) * wi_a;
            if (w_abv < 0.0f) {
                float fac = min((-w_abv) / hv, cfl_lim) * wi_a;
                uint g_up = gid - nv;
                fx += fac * (u_vert_0[g_up] - u0x);
                fy += fac * (u_vert_0[vol + g_up] - u0y);
                fz += fac * (u_vert_0[2u * vol + g_up] - u0z);
            }
        }
    }

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(fx, rx, fma(fy, ry, fz * rz));
        ox = fx - rad * rx;
        oy = fy - rad * ry;
        oz = fz - rad * rz;
    } else {
        float tcx = t_coast_u[gid];
        float tcy = t_coast_u[vol + gid];
        float tcz = t_coast_u[2u * vol + gid];
        float par = fma(fx, tcx, fma(fy, tcy, fz * tcz));
        ox = par * tcx;
        oy = par * tcy;
        oz = par * tcz;
    }
    f_fixed_out[gid] = ox;
    f_fixed_out[vol + gid] = oy;
    f_fixed_out[2u * vol + gid] = oz;
}

// Stage-level 3rd-order non-uniform upwind-biased quadratic vertical momentum advection (B-grid vertices)
// AOBA Formulation Eq. (9.8b); Leonard (1979); Wicker & Skamarock (2002)
kernel void ogcm_vadv_ws3_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* f_base_v    [[buffer(1)]],   // [3, nzo, nv]
    device const float* u_vert_s    [[buffer(2)]],   // [3, nzo, nv]
    device const float* w_vel       [[buffer(3)]],   // [nzo+1, nc]
    device const float* h_v_safe    [[buffer(4)]],   // [nzo, nv]
    device const float* wet_int_vf  [[buffer(5)]],   // [nzo-1, nv]
    device const uchar* vert_kind   [[buffer(6)]],   // [nzo, nv]
    device const int* cov           [[buffer(7)]],   // [nv, 3]
    device const float* r_vert      [[buffer(8)]],   // [3, nv]
    device const float* t_coast_u   [[buffer(9)]],   // [3, nzo, nv]
    device float* f_out_v           [[buffer(10)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(11)]],  // [nzo, nv, nc, n_wet_v]
    constant float4& f_p            [[buffer(12)]],  // [dt, 0, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint nc = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uint vol = nzo * nv;
    uchar kind = vert_kind[gid];
    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint c_a = uint(cov[v3]);
    uint c_b = uint(cov[v3 + 1u]);
    uint c_c = uint(cov[v3 + 2u]);
    float dt_s = max(f_p.x, 1.0f);
    float hk = max(h_v_safe[gid], 0.5f);
    float u0x = u_vert_s[gid];
    float u0y = u_vert_s[vol + gid];
    float u0z = u_vert_s[2u * vol + gid];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    bool has_dn = (nzo > 1u && k + 1u < nzo && wet_int_vf[gid] > 0.5f);
    bool has_up = (nzo > 1u && k > 0u && wet_int_vf[gid - nv] > 0.5f);
    float w_dn = 0.0f;
    float w_up = 0.0f;
    if (has_dn) {
        uint wb_off = (k + 1u) * nc;
        float h_u = max(h_v_safe[gid + nv], 0.5f);
        float w_cap = 0.80f * 0.5f * (hk + h_u) / dt_s;
        w_dn = clamp((w_vel[wb_off + c_a] + w_vel[wb_off + c_b] + w_vel[wb_off + c_c]) / 3.0f, -w_cap, w_cap);
    }
    if (has_up) {
        uint wa_off = k * nc;
        float h_m = max(h_v_safe[gid - nv], 0.5f);
        float w_cap = 0.80f * 0.5f * (h_m + hk) / dt_s;
        w_up = clamp((w_vel[wa_off + c_a] + w_vel[wa_off + c_b] + w_vel[wa_off + c_c]) / 3.0f, -w_cap, w_cap);
    }
    float w_dir = (has_dn && has_up) ? (0.5f * (w_dn + w_up)) : (has_dn ? w_dn : w_up);
    bool up_pos = (w_dir >= 0.0f);

    float udx = u0x, udy = u0y, udz = u0z;
    if (has_dn) {
        float h_d = hk;
        float h_u = max(h_v_safe[gid + nv], 0.5f);
        float w0 = h_u / (h_d + h_u);
        float w1 = h_d / (h_d + h_u);
        float w2 = 0.0f;
        uint idx0 = gid;
        uint idx1 = gid + nv;
        uint idx2 = gid + nv;
        if (up_pos) {
            if (k + 2u < nzo && wet_int_vf[gid + nv] > 0.5f) {
                float d1 = 0.5f * h_d;
                float d2 = 0.5f * h_u;
                float d3 = h_u + 0.5f * max(h_v_safe[gid + 2u * nv], 0.5f);
                w0 = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                w1 = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                w2 = 1.0f - w0 - w1;
                idx2 = gid + 2u * nv;
            }
        } else {
            if (k >= 1u && wet_int_vf[gid - nv] > 0.5f) {
                float d1 = 0.5f * h_u;
                float d2 = 0.5f * h_d;
                float d3 = h_d + 0.5f * max(h_v_safe[gid - nv], 0.5f);
                w0 = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                w1 = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                w2 = 1.0f - w0 - w1;
                idx0 = gid + nv;
                idx1 = gid;
                idx2 = gid - nv;
            }
        }
        udx = w0 * u_vert_s[idx0] + w1 * u_vert_s[idx1] + w2 * u_vert_s[idx2];
        udy = w0 * u_vert_s[vol + idx0] + w1 * u_vert_s[vol + idx1] + w2 * u_vert_s[vol + idx2];
        udz = w0 * u_vert_s[2u * vol + idx0] + w1 * u_vert_s[2u * vol + idx1] + w2 * u_vert_s[2u * vol + idx2];
    }
    float uux = u0x, uuy = u0y, uuz = u0z;
    if (has_up) {
        float h_m = max(h_v_safe[gid - nv], 0.5f);
        float h_mp1 = hk;
        float w0 = h_mp1 / (h_m + h_mp1);
        float w1 = h_m / (h_m + h_mp1);
        float w2 = 0.0f;
        uint idx0 = gid - nv;
        uint idx1 = gid;
        uint idx2 = gid;
        if (up_pos) {
            if (k + 1u < nzo && wet_int_vf[gid] > 0.5f) {
                float d1 = 0.5f * h_m;
                float d2 = 0.5f * h_mp1;
                float d3 = h_mp1 + 0.5f * max(h_v_safe[gid + nv], 0.5f);
                w0 = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                w1 = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                w2 = 1.0f - w0 - w1;
                idx2 = gid + nv;
            }
        } else {
            if (k >= 2u && wet_int_vf[gid - 2u * nv] > 0.5f) {
                float d1 = 0.5f * h_mp1;
                float d2 = 0.5f * h_m;
                float d3 = h_m + 0.5f * max(h_v_safe[gid - 2u * nv], 0.5f);
                w0 = (d2 * d3) / ((d1 + d2) * (d1 + d3));
                w1 = (d1 * d3) / ((d1 + d2) * (d3 - d2));
                w2 = 1.0f - w0 - w1;
                idx0 = gid;
                idx1 = gid - nv;
                idx2 = gid - 2u * nv;
            }
        }
        uux = w0 * u_vert_s[idx0] + w1 * u_vert_s[idx1] + w2 * u_vert_s[idx2];
        uuy = w0 * u_vert_s[vol + idx0] + w1 * u_vert_s[vol + idx1] + w2 * u_vert_s[vol + idx2];
        uuz = w0 * u_vert_s[2u * vol + idx0] + w1 * u_vert_s[2u * vol + idx1] + w2 * u_vert_s[2u * vol + idx2];
    }
    if (has_dn && has_up) {
        float sc = w_dir / hk;
        ax = sc * (udx - uux);
        ay = sc * (udy - uuy);
        az = sc * (udz - uuz);
    } else if (has_dn) {
        float sc = max(w_dn, 0.0f) / hk;
        ax = sc * (udx - u0x);
        ay = sc * (udy - u0y);
        az = sc * (udz - u0z);
    } else if (has_up) {
        float sc = -min(w_up, 0.0f) / hk;
        ax = sc * (uux - u0x);
        ay = sc * (uuy - u0y);
        az = sc * (uuz - u0z);
    }

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(ax, rx, fma(ay, ry, az * rz));
        ox = ax - rad * rx;
        oy = ay - rad * ry;
        oz = az - rad * rz;
    } else {
        float tcx = t_coast_u[gid];
        float tcy = t_coast_u[vol + gid];
        float tcz = t_coast_u[2u * vol + gid];
        float par = fma(ax, tcx, fma(ay, tcy, az * tcz));
        ox = par * tcx;
        oy = par * tcy;
        oz = par * tcz;
    }
    f_out_v[gid] = f_base_v[gid] + ox;
    f_out_v[vol + gid] = f_base_v[vol + gid] + oy;
    f_out_v[2u * vol + gid] = f_base_v[2u * vol + gid] + oz;
}

kernel void ogcm_bc_rk3_edge_from_lamb(
    device const int* wet_e_idx     [[buffer(0)]],   // [n_wet_e]
    device const float* u0          [[buffer(1)]],   // [nzo, ne]
    device const float* u_s         [[buffer(2)]],   // [nzo, ne]
    device const float* lamb_v      [[buffer(3)]],   // [3, nzo, nv]
    device const float* f_fixed     [[buffer(4)]],   // [nzo, ne]
    device const float* is_bot_f    [[buffer(5)]],   // [nzo, ne]
    device const int* v0            [[buffer(6)]],   // [ne]
    device const int* v1            [[buffer(7)]],   // [ne]
    device const float* n_xyz_e     [[buffer(8)]],   // [3, ne]
    device const uchar* vert_kind   [[buffer(9)]],   // [nzo, nv]
    device float* u_out             [[buffer(10)]],  // [nzo, ne] (dry pre-zeroed)
    constant ulong4& u_dim          [[buffer(11)]],  // [nzo, nv, ne, n_wet_e]
    constant float4& f_par          [[buffer(12)]],  // [rk_dt, r_rayleigh, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    if (tid >= n_wet) return;

    uint gid = uint(wet_e_idx[tid]);
    uint k = gid / ne;
    uint e = gid - k * ne;
    uint vol = nzo * nv;
    uint i0 = k * nv + uint(v0[e]);
    uint i1 = k * nv + uint(v1[e]);

    int n_int = int(vert_kind[i0] == 2u) + int(vert_kind[i1] == 2u);
    float cor_3d = 0.0f;
    if (n_int > 0) {
        float alpha_e = (n_int == 2) ? 0.5f : 1.0f;
        float w0 = (vert_kind[i0] == 2u) ? alpha_e : 0.0f;
        float w1 = (vert_kind[i1] == 2u) ? alpha_e : 0.0f;
        float lx = w0 * lamb_v[i0] + w1 * lamb_v[i1];
        float ly = w0 * lamb_v[vol + i0] + w1 * lamb_v[vol + i1];
        float lz = w0 * lamb_v[2u * vol + i0] + w1 * lamb_v[2u * vol + i1];
        cor_3d = fma(lx, n_xyz_e[e], fma(ly, n_xyz_e[ne + e], lz * n_xyz_e[2u * ne + e]));
    } else if (vert_kind[i0] == 1u && vert_kind[i1] == 1u) {
        float lx = 0.5f * (lamb_v[i0] + lamb_v[i1]);
        float ly = 0.5f * (lamb_v[vol + i0] + lamb_v[vol + i1]);
        float lz = 0.5f * (lamb_v[2u * vol + i0] + lamb_v[2u * vol + i1]);
        cor_3d = fma(lx, n_xyz_e[e], fma(ly, n_xyz_e[ne + e], lz * n_xyz_e[2u * ne + e]));
    }

    float rk_dt = f_par.x;
    float r_drag = f_par.y + is_bot_f[gid] * fabs(u_s[gid]);
    float u_new = (u0[gid] + rk_dt * (cor_3d + f_fixed[gid])) / (1.0f + rk_dt * r_drag);
    u_out[gid] = clamp(u_new, -3.0f, 3.0f);
}

kernel void ogcm_bc_sync_post_barotropic_vert(
    device const int* wet_v_idx     [[buffer(0)]],   // [n_wet_v]
    device const float* u_vert_star [[buffer(1)]],   // [3, nzo, nv]
    device const float* u_new       [[buffer(2)]],   // [nzo, ne]
    device const float* u_star      [[buffer(3)]],   // [nzo, ne]
    device const float* wet_ef      [[buffer(4)]],   // [nzo, ne]
    device const uchar* vert_kind   [[buffer(5)]],   // [nzo, nv]
    device const int* eov           [[buffer(6)]],   // [nv, 3]
    device const float* vert_recon  [[buffer(7)]],   // [3, nv, 3]
    device const float* n_tan_ve    [[buffer(8)]],   // [3, nv, 3]
    device const float* r_vert      [[buffer(9)]],   // [3, nv]
    device float* u_v_out           [[buffer(10)]],  // [3, nzo, nv]
    constant ulong4& u_dim          [[buffer(11)]],  // [nzo, nv, ne, n_wet_v]
    constant float4& f_par          [[buffer(12)]],  // [u_max, 0, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
    uint nzo = uint(u_dim.x);
    uint nv = uint(u_dim.y);
    uint ne = uint(u_dim.z);
    uint n_wet = uint(u_dim.w);
    uint vol = nzo * nv;
    if (tid >= n_wet) return;

    uint gid = uint(wet_v_idx[tid]);
    uchar kind = vert_kind[gid];

    uint k = gid / nv;
    uint v = gid - k * nv;
    uint v3 = v * 3u;
    uint nv3 = nv * 3u;
    uint k_e = k * ne;

    uint e0 = uint(eov[v3]);
    uint e1 = uint(eov[v3 + 1u]);
    uint e2 = uint(eov[v3 + 2u]);

    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    if (kind == 2u) {
        float d0 = (u_new[k_e + e0] - u_star[k_e + e0]) * wet_ef[k_e + e0];
        float d1 = (u_new[k_e + e1] - u_star[k_e + e1]) * wet_ef[k_e + e1];
        float d2 = (u_new[k_e + e2] - u_star[k_e + e2]) * wet_ef[k_e + e2];
        float ux = u_vert_star[gid] + fma(d0, vert_recon[v3], fma(d1, vert_recon[v3 + 1u], d2 * vert_recon[v3 + 2u]));
        float uy = u_vert_star[vol + gid] + fma(d0, vert_recon[nv3 + v3], fma(d1, vert_recon[nv3 + v3 + 1u], d2 * vert_recon[nv3 + v3 + 2u]));
        float uz = u_vert_star[2u * vol + gid] + fma(d0, vert_recon[2u * nv3 + v3], fma(d1, vert_recon[2u * nv3 + v3 + 1u], d2 * vert_recon[2u * nv3 + v3 + 2u]));

        float rx = r_vert[v];
        float ry = r_vert[nv + v];
        float rz = r_vert[2u * nv + v];
        float rad = fma(ux, rx, fma(uy, ry, uz * rz));
        ox = ux - rad * rx;
        oy = uy - rad * ry;
        oz = uz - rad * rz;
    } else {
        float c0 = u_new[k_e + e0] * wet_ef[k_e + e0];
        float c1 = u_new[k_e + e1] * wet_ef[k_e + e1];
        float c2 = u_new[k_e + e2] * wet_ef[k_e + e2];
        ox = fma(c0, n_tan_ve[v3], fma(c1, n_tan_ve[v3 + 1u], c2 * n_tan_ve[v3 + 2u]));
        oy = fma(c0, n_tan_ve[nv3 + v3], fma(c1, n_tan_ve[nv3 + v3 + 1u], c2 * n_tan_ve[nv3 + v3 + 2u]));
        oz = fma(c0, n_tan_ve[2u * nv3 + v3], fma(c1, n_tan_ve[2u * nv3 + v3 + 1u], c2 * n_tan_ve[2u * nv3 + v3 + 2u]));
    }

    float u_max = max(f_par.x, 0.5f);
    float spd2 = fma(ox, ox, fma(oy, oy, oz * oz));
    if (spd2 > u_max * u_max) {
        float sc = u_max * rsqrt(max(spd2, 1.0e-12f));
        ox *= sc;
        oy *= sc;
        oz *= sc;
    }
    u_v_out[gid] = ox;
    u_v_out[vol + gid] = oy;
    u_v_out[2u * vol + gid] = oz;
}
"""


_AC_PREP_WS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_AGRID_ACOUSTIC_WS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_OGCM_BC_WS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _launch_1d_256(n: int) -> tuple[int, int]:
    """Return padded 1D `(threads, group_size)` aligned to 256-thread workgroups."""
    return ((int(n) + 255) // 256) * 256, 256


def get_ac_gpu_mesh_ext(mesh: Any, mc: dict[str, Any]) -> dict[str, Any]:
    """Attach cached float32 3D basis, `recon_w_xyz`, `nb_c`, and `lap_w` tensors onto `mc`."""
    ext = mc.get("ac_ext")
    if ext is not None and ext["r_cell"].device == mesh.area_cell.device:
        return ext

    from aoba.scvt_ac_grid import _ensure_scvt_agrid_cpu64

    dev = mesh.area_cell.device
    ee64, en64, r_c64, n_e64, rw64 = _ensure_scvt_agrid_cpu64(mesh)

    eoc_cpu = mesh.edges_on_cell.detach().cpu()
    coe_cpu = mesh.cells_on_edge.detach().cpu()
    nc = int(mesh.n_cells)
    c_idx = torch.arange(nc, dtype=torch.int64).unsqueeze(1).expand(nc, 6)
    c0_ce = coe_cpu[eoc_cpu, 0]
    c1_ce = coe_cpu[eoc_cpu, 1]
    nb_cpu = torch.where(c0_ce == c_idx, c1_ce, c0_ce)
    esgn64 = mesh.edge_sign_on_cell.detach().cpu().to(torch.float64)
    active_b = esgn64 != 0.0
    nb_cpu = torch.where(active_b, nb_cpu, c_idx)

    dv64 = mesh.dv_edge.detach().cpu().to(torch.float64)
    dc64 = torch.clamp(mesh.dc_edge.detach().cpu().to(torch.float64), min=1.0)
    ac64 = torch.clamp(mesh.area_cell.detach().cpu().to(torch.float64), min=1.0).unsqueeze(-1)
    lap_w64 = active_b.to(torch.float64) * (dv64[eoc_cpu] / (ac64 * dc64[eoc_cpu]))

    ext = {
        "e_east": ee64.to(device=dev, dtype=torch.float32).contiguous(),
        "e_north": en64.to(device=dev, dtype=torch.float32).contiguous(),
        "r_cell": r_c64.to(device=dev, dtype=torch.float32).contiguous(),
        "n_xyz_e": n_e64.to(device=dev, dtype=torch.float32).contiguous(),
        "recon_w": rw64.to(device=dev, dtype=torch.float32).contiguous(),
        "nb_c": nb_cpu.to(device=dev, dtype=torch.int32).contiguous(),
        "lap_w": lap_w64.to(device=dev, dtype=torch.float32).contiguous(),
        "f_cell": mesh.f_cell.detach().cpu().to(torch.float32).to(device=dev).contiguous(),
    }
    mc["ac_ext"] = ext
    return ext


def run_scvt_project_xyz_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_xyz: torch.Tensor,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    lead = u_xyz.shape[1:-1]
    nz = int(u_xyz[0].numel() // int(mc["n_cells"]))
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    u_3d = u_xyz.reshape(3, nz, nc).contiguous()
    out = torch.empty((nz, ne), device=u_xyz.device, dtype=torch.float32)
    t256, gs = _launch_1d_256(nz * ne)
    lib.scvt_project_xyz_edge(
        u_3d, mc["c0"], mc["c1"], ext["n_xyz_e"], out,
        [nz, nc, ne, 0],
        threads=t256, group_size=gs,
    )
    return out.reshape(*lead, ne)


def run_scvt_en_to_xyz_cell_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_east: torch.Tensor,
    v_north: torch.Tensor,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    lead = u_east.shape[:-1]
    nc = int(mc["n_cells"])
    nz = int(u_east.numel() // max(nc, 1))
    out = torch.empty((3, nz, nc), device=u_east.device, dtype=torch.float32)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_en_to_xyz_tangent_cell(
        u_east.reshape(nz, nc).contiguous(),
        v_north.reshape(nz, nc).contiguous(),
        ext["e_east"],
        ext["e_north"],
        out,
        [nz, nc, 0, 0],
        threads=t256,
        group_size=gs,
    )
    return out.reshape(3, *lead, nc)


def run_scvt_xyz_to_en_cell_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    lead = u_xyz.shape[1:-1]
    nc = int(mc["n_cells"])
    nz = int(u_xyz[0].numel() // max(nc, 1))
    u_e = torch.empty((nz, nc), device=u_xyz.device, dtype=torch.float32)
    v_n = torch.empty((nz, nc), device=u_xyz.device, dtype=torch.float32)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_xyz_to_en_cell(
        u_xyz.reshape(3, nz, nc).contiguous(),
        ext["e_east"],
        ext["e_north"],
        u_e,
        v_n,
        [nz, nc, 0, 0],
        threads=t256,
        group_size=gs,
    )
    return u_e.reshape(*lead, nc), v_n.reshape(*lead, nc)


def run_scvt_project_xyz_pair_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_xyz: torch.Tensor,
    u_edge_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz = int(u_xyz.shape[1])
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    u_a_edge = torch.empty((nz, ne), device=u_xyz.device, dtype=torch.float32)
    u_diff = torch.empty((nz, ne), device=u_xyz.device, dtype=torch.float32)
    t256, gs = _launch_1d_256(nz * ne)
    lib.scvt_project_xyz_edge_pair(
        u_xyz.contiguous(),
        u_edge_c.contiguous(),
        mc["c0"],
        mc["c1"],
        ext["n_xyz_e"],
        u_a_edge,
        u_diff,
        [nz, nc, ne, 0],
        threads=t256,
        group_size=gs,
    )
    return u_a_edge, u_diff


def run_scvt_reconstruct_xyz_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_edge: torch.Tensor,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    lead = u_edge.shape[:-1]
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    nz = int(u_edge.numel() // ne)
    ue_2d = u_edge.reshape(nz, ne).contiguous()
    out = torch.empty((3, nz, nc), device=u_edge.device, dtype=torch.float32)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_reconstruct_xyz_cell(
        ue_2d, mc["eoc"], mc["esgn"], ext["recon_w"], out,
        [nz, nc, ne, 0],
        threads=t256, group_size=gs,
    )
    return out.reshape(3, *lead, nc)


def run_scvt_agrid_biharm_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u0_xyz: torch.Tensor,
    dx2: float,
    c4_u: float,
    c6_u: float = 0.0,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz = int(u0_xyz.shape[1])
    nc = int(mc["n_cells"])
    tmp = torch.empty_like(u0_xyz)
    out = torch.empty_like(u0_xyz)
    t256, gs = _launch_1d_256(nz * nc)
    if float(c6_u) > 0.0:
        lib.scvt_agrid_tan_lap2_cell(
            u0_xyz.contiguous(), ext["nb_c"], ext["lap_w"], ext["r_cell"], out,
            [nz, nc, 0, 0], [float(dx2), 1.0, 0.0, 0.0],
            threads=t256, group_size=gs,
        )
        lib.scvt_agrid_tan_lap2_cell(
            out, ext["nb_c"], ext["lap_w"], ext["r_cell"], tmp,
            [nz, nc, 0, 0], [float(dx2), 1.0, 0.0, 0.0],
            threads=t256, group_size=gs,
        )
        lib.scvt_agrid_tan_lap2_cell(
            tmp, ext["nb_c"], ext["lap_w"], ext["r_cell"], out,
            [nz, nc, 0, 0], [float(dx2), float(c6_u), 0.0, 0.0],
            threads=t256, group_size=gs,
        )
        return out
    lib.scvt_agrid_tan_lap2_cell(
        u0_xyz.contiguous(), ext["nb_c"], ext["lap_w"], ext["r_cell"], tmp,
        [nz, nc, 0, 0], [float(dx2), 1.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    lib.scvt_agrid_tan_lap2_cell(
        tmp, ext["nb_c"], ext["lap_w"], ext["r_cell"], out,
        [nz, nc, 0, 0], [float(dx2), -float(c4_u), 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return out


def run_scvt_monotone_hyper6_q_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    q: torch.Tensor,
    l1: torch.Tensor,
    l2: torch.Tensor,
    m: torch.Tensor,
    dx2: float,
    dt: float,
    c6_q_nd: float,
    in_place: bool = True,
    tracers: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    nz, nc = q.shape
    ne = int(mc["n_edges"])
    flx = torch.empty((nz, ne), device=q.device, dtype=torch.float32)
    t_e256, gs = _launch_1d_256(nz * ne)
    t_c256, _ = _launch_1d_256(nz * nc)
    c6_dx2_dt = float(c6_q_nd) * float(dx2) / max(float(dt), 1.0e-12)
    cap_fac = 0.08 / (6.0 * max(float(dt), 1.0e-12))
    q_c = q.contiguous()
    m_c = m.contiguous()
    dc_e_c = mesh.dc_edge.contiguous()
    lib.scvt_monotone_hyper6_q_edge(
        q_c, l1.contiguous(), l2.contiguous(), m_c,
        mc["c0"], mc["c1"], dc_e_c, mc["inv_dc"],
        flx,
        [nz, nc, ne, 0], [c6_dx2_dt, cap_fac, 0.0, 0.0],
        threads=t_e256, group_size=gs,
    )
    q_out = torch.empty_like(q_c)
    lib.scvt_monotone_hyper6_q_cell(
        mc["eoc"], mc["div_w"], flx, m_c, q_c, q_out,
        [nz, nc, ne, 0], [float(dt), 0.0, 0.0, 0.0],
        threads=t_c256, group_size=gs,
    )
    if tracers:  # carried by the same water flux at the ratio of the donor cell (`flx` > 0 runs from c0 to c1)
        donor = torch.where(flx > 0.0, mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1])
        for tr in tracers:
            tr_c = tr.contiguous()
            tr_out = torch.empty_like(tr_c)
            lib.scvt_monotone_hyper6_q_cell(
                mc["eoc"], mc["div_w"], flx * torch.gather(tr_c / torch.clamp(q_c, min=1.0e-12), 1, donor), m_c, tr_c, tr_out,
                [nz, nc, ne, 0], [float(dt), 0.0, 0.0, 0.0],
                threads=t_c256, group_size=gs,
            )
            tr.copy_(tr_out)
    if in_place:
        q.copy_(q_out)
        return q
    return q_out


def run_scvt_caas_ratio_limit_metal(
    lib: Any,
    q_iso: torch.Tensor,
    q_ref: torch.Tensor,
    q_iso_prev: torch.Tensor,
    q_ref_prev: torch.Tensor,
    mass: torch.Tensor,
    nbr_cells: torch.Tensor,
    r_fill: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused GPU CAAS ratio limiter (`scvt_caas_ratio_limit`, Eq. 8.8)."""
    n_s, nz, nc = q_iso.shape
    qi_c = q_iso.contiguous()
    qr_c = q_ref.contiguous()
    qip_c = q_iso_prev.contiguous()
    qrp_c = q_ref_prev.contiguous()
    m_c = mass.contiguous()
    nbr_i32 = nbr_cells.to(dtype=torch.int32).contiguous()
    has_rf = 1 if r_fill is not None else 0
    rf_c = r_fill.contiguous() if r_fill is not None else qi_c
    q_out = torch.empty_like(qi_c)
    leftover = torch.empty((n_s, nc), device=qi_c.device, dtype=qi_c.dtype)
    t_s, gs = _launch_1d_256(n_s * nc)
    lib.scvt_caas_ratio_limit(
        qi_c, qr_c, qip_c, qrp_c, m_c, nbr_i32, rf_c, q_out, leftover,
        [int(n_s), int(nz), int(nc), int(has_rf)],
        threads=t_s, group_size=gs,
    )
    return q_out, leftover


def run_meso_mol_diff_xyz_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_xyz: torch.Tensor,
    rho_d: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    temp_c: torch.Tensor,
    dt: float,
    k_start: int = 0,
    *,
    in_place: bool = False,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz, nc = rho_d.shape
    ks = max(0, min(int(k_start), nz - 3))
    nz_s = nz - ks
    if nz_s < 3 or nz_s > 64:
        raise ValueError(f"meso_mol_diff_xyz_col supports 3 <= nz - k_start <= 64, got {nz_s}")
    t_is_slice = 1 if int(temp_c.shape[0]) == nz_s and nz_s != nz else 0
    u_io = u_xyz.contiguous() if in_place else u_xyz.contiguous().clone()
    t256, gs = _launch_1d_256(nc)
    lib.meso_mol_diff_xyz_col(
        rho_d.contiguous(),
        z_c.contiguous(),
        dz_c.contiguous(),
        temp_c.contiguous(),
        ext["r_cell"],
        u_io,
        [nz, nc, ks, nz_s | (t_is_slice << 16)],
        [float(dt), 0.0, 0.0, 0.0],
        threads=t256,
        group_size=gs,
    )
    return u_io


def run_scvt_ac_rk3_stage_prep_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    m_s: torch.Tensor,
    Thm_s: torch.Tensor,
    Thm0: torch.Tensor,
    u_face_s: torch.Tensor,
    u_xyz_s: torch.Tensor,
    w_s: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    z_c: torch.Tensor,
    q_load: torch.Tensor,
    area_e: torch.Tensor,
    zw_slope_e: torch.Tensor,
    visc_xyz: torch.Tensor,
    du_ext_xyz: torch.Tensor,
    visc_u_c: torch.Tensor | None,
    du_ext_c: torch.Tensor | None,
    sponge_w: torch.Tensor,
    dt_ac: float,
    beta_hevi: float,
    dtau_stage: float,
    upwind_wt: float,
    compute_tend_c: bool,
    eps_cb4: float = 0.0,
    w_lid: torch.Tensor | None = None,
    use_ws3_vadv: bool = False,
) -> tuple[torch.Tensor, ...]:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz, nc = m_s.shape
    ne = int(u_face_s.shape[1])
    dev = m_s.device
    ws_key = (dev.type, dev.index or 0, nz, nc, ne)
    ws = _AC_PREP_WS_CACHE.get(ws_key)
    if ws is None:
        ws = {
            "pres_s": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "cell_c4": torch.empty((nz, nc, 4), device=dev, dtype=torch.float32),
            "thm_s": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "rtot_s": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "ke_dummy": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "u_dot_gradz_s": torch.zeros((nz - 1, nc), device=dev, dtype=torch.float32),
            "hevi_a4": torch.empty((nz - 1, nc, 4), device=dev, dtype=torch.float32),
            "hevi_b4": torch.empty((nz - 1, nc, 4), device=dev, dtype=torch.float32),
            "p_cell": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "k_slope_top": torch.zeros((nc,), device=dev, dtype=torch.float32),
            "k_slope_ptr": -1,
            "edge_c4": torch.empty((nz, ne, 4), device=dev, dtype=torch.float32),
            "tend_a_inv": torch.zeros((3, nz, nc), device=dev, dtype=torch.float32),
            "tend_a_tot": torch.zeros((3, nz, nc), device=dev, dtype=torch.float32),
            "tend_u_c": torch.zeros((nz, ne), device=dev, dtype=torch.float32),
            "tend_w_slow": torch.zeros((nz - 1, nc), device=dev, dtype=torch.float32),
            "pgf_s": torch.empty((nz, ne), device=dev, dtype=torch.float32),
            "pgf_n1": torch.empty((nz, ne), device=dev, dtype=torch.float32),
            "pgf_a": torch.empty((3, nz, nc), device=dev, dtype=torch.float32),
            "zero_e": torch.zeros((1,), device=dev, dtype=torch.float32),
            "zero_w_lid": torch.zeros((nz,), device=dev, dtype=torch.float32),
        }
        if should_pin_gpu_workspace(dev, nz * nc):
            _AC_PREP_WS_CACHE[ws_key] = ws

    zw_c = zw_slope_e.contiguous()
    if ws["k_slope_ptr"] != zw_c.data_ptr():
        lib.scvt_slope_top_cell(
            mc["eoc"], mc["esgn"], zw_c, ws["k_slope_top"], [nz, nc, ne, 0], threads=nc,
        )
        ws["k_slope_ptr"] = zw_c.data_ptr()

    Thm_s_c = Thm_s.contiguous()
    Thm0_c = Thm0.contiguous()
    same_thm0 = 1 if (Thm0_c.data_ptr() == Thm_s_c.data_ptr()) else 0
    u_dim = [nz, nc, ne, same_thm0]
    uf_c = u_face_s.contiguous()

    if (2 <= nz <= 64) and os.environ.get("AOBA_SCVT_PREP_TZ8", "1") != "0":
        lib.scvt_rk3_prep_cell_tz8(
            mc["eoc"], mc["esgn"], area_e.reshape(-1).contiguous(), mc["area_cell"],
            m_s.contiguous(), Thm_s_c, Thm0_c, uf_c,
            dz_c.contiguous(), dz_w_int.contiguous(), q_load.contiguous(),
            zw_c, sponge_w.reshape(-1).contiguous(), ws["k_slope_top"],
            ws["pres_s"], ws["cell_c4"], ws["thm_s"], ws["rtot_s"], ws["ke_dummy"], ws["u_dot_gradz_s"],
            ws["hevi_a4"], ws["hevi_b4"], ws["p_cell"],
            u_dim,
            [float(C.P_REF), float(C.R_D), float(C.GAMMA_D), float(C.GRAVITY)],
            [float(dt_ac), float(beta_hevi), 0.0, 0.0],
            threads=((nc + 31) // 32) * 256,
            group_size=256,
        )
    else:
        lib.scvt_rk3_prep_cell(
            mc["eoc"], mc["esgn"], area_e.reshape(-1).contiguous(), mc["area_cell"],
            m_s.contiguous(), Thm_s_c, Thm0_c, uf_c,
            dz_c.contiguous(), dz_w_int.contiguous(), q_load.contiguous(),
            zw_c, sponge_w.reshape(-1).contiguous(), ws["k_slope_top"],
            ws["pres_s"], ws["cell_c4"], ws["thm_s"], ws["rtot_s"], ws["ke_dummy"], ws["u_dot_gradz_s"],
            ws["hevi_a4"], ws["hevi_b4"], ws["p_cell"],
            u_dim,
            [float(C.P_REF), float(C.R_D), float(C.GAMMA_D), float(C.GRAVITY)],
            [float(dt_ac), float(beta_hevi), 0.0, 0.0],
            threads=nc,
        )

    write_inv = 1 if compute_tend_c else 0
    t_cell256, gs = _launch_1d_256(nz * nc)
    t_edge256, _ = _launch_1d_256(nz * ne)
    t_w256, _ = _launch_1d_256((nz - 1) * nc)
    ws3_flag = 1 if use_ws3_vadv else 0
    lib.scvt_agrid_slow_tend_cell(
        u_xyz_s.contiguous(), uf_c, w_s.contiguous(), ws["u_dot_gradz_s"], dz_w_int.contiguous(),
        visc_xyz.contiguous(), du_ext_xyz.contiguous(),
        mc["eoc"], mc["c0"], mc["c1"], mc["inv_dc"], mc["div_w"], ext["r_cell"], ext["f_cell"],
        ws["tend_a_inv"], ws["tend_a_tot"],
        [nz, nc, ne, write_inv],
        [float(dtau_stage), float(upwind_wt), float(ws3_flag), 0.0],
        ws["pgf_a"],
        threads=t_cell256, group_size=gs,
    )

    visc_c_buf = visc_u_c.contiguous() if (compute_tend_c and visc_u_c is not None) else ws["zero_e"]
    du_c_buf = du_ext_c.contiguous() if (compute_tend_c and du_ext_c is not None) else ws["zero_e"]
    w_lid_buf = w_lid.reshape(-1).contiguous() if (compute_tend_c and w_lid is not None) else ws["zero_w_lid"]
    lib.scvt_ac_prep_edge(
        mc["c0"], mc["c1"], mc["inv_dc"],
        m_s.contiguous(), ws["thm_s"], ws["rtot_s"], ws["pres_s"], z_c.contiguous(),
        uf_c, ws["tend_a_inv"], ext["n_xyz_e"], visc_c_buf, du_c_buf,
        ws["edge_c4"], ws["tend_u_c"], ws["p_cell"], ws["pgf_s"],
        [nz, nc, ne, 1 if compute_tend_c else 0],
        [float(C.GRAVITY), 0.0, 0.0, 0.0],
        ws["pgf_a"],
        w_lid_buf,
        threads=t_edge256, group_size=gs,
    )
    if compute_tend_c:
        # Combined 4th-order Coriolis deconvolution + asymmetric sponge-lid ker(R_exact) stabilization (Eq. 8.7a)
        lib.scvt_reconstruct_xyz_cell(
            ws["pgf_s"], mc["eoc"], mc["esgn"], ext["recon_w"], ws["pgf_a"],
            [nz, nc, ne, 0], threads=t_cell256, group_size=gs,
        )
        lib.scvt_ac_geo_pgf_edge(
            ws["pgf_s"], ws["pgf_a"], mc["c0"], mc["c1"], ext["n_xyz_e"], ws["tend_u_c"],
            [nz, nc, ne, 2], [0.0, 0.0, 0.0, 0.0],
            threads=t_edge256, group_size=gs,
        )

    lib.scvt_w_adv_cell(
        mc["eoc"], mc["esgn"], mc["c0"], mc["c1"], mc["dv_edge"], mc["area_cell"],
        uf_c, w_s.contiguous(), dz_c.contiguous(), ws["u_dot_gradz_s"],
        ws["tend_w_slow"], [nz, nc, ne, ws3_flag], float(dtau_stage),
        threads=t_w256, group_size=gs,
    )
    return (
        ws["edge_c4"],
        ws["cell_c4"],
        ws["hevi_a4"],
        ws["hevi_b4"],
        ws["p_cell"],
        ws["k_slope_top"],
        ws["u_dot_gradz_s"],
        ws["tend_a_tot"],
        ws["tend_u_c"],
        ws["tend_w_slow"],
    )


def run_scvt_ac_stage_u_xyz_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u0_a: torch.Tensor,
    tend_a_slow: torch.Tensor,
    u0_c: torch.Tensor,
    u_c_new: torch.Tensor,
    tend_c_slow: torch.Tensor,
    sponge_c: torch.Tensor,
    dt_ac: float,
    n_ac: int,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz = int(u0_a.shape[1])
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    out = torch.empty_like(u0_a)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_ac_stage_u_xyz_update(
        u0_a.contiguous(), tend_a_slow.contiguous(),
        u0_c.contiguous(), u_c_new.contiguous(), tend_c_slow.contiguous(),
        sponge_c.reshape(-1).contiguous(),
        mc["eoc"], mc["esgn"], ext["recon_w"], ext["r_cell"],
        out,
        [nz, nc, ne, int(n_ac)],
        [float(dt_ac), 0.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return out


def run_scvt_ac_rot_couple_edge_metal(
    lib: Any,
    mc: dict[str, Any],
    u_edge_c: torch.Tensor,
    u_a_edge: torch.Tensor,
    d_zeta: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz, ne = u_edge_c.shape
    nv = int(mc["n_verts"])
    u_c_out = torch.empty_like(u_edge_c)
    u_diff_out = torch.empty_like(u_edge_c)
    t256, gs = _launch_1d_256(nz * ne)
    lib.scvt_ac_rot_couple_edge(
        u_edge_c.contiguous(), u_a_edge.contiguous(), d_zeta.contiguous(),
        mc["v0"], mc["v1"], mc["dv_edge"],
        u_c_out, u_diff_out,
        [nz, nv, ne, 0], [float(scale), 0.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return u_c_out, u_diff_out


def run_scvt_ac_div_couple_cell_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_a_in: torch.Tensor,
    d_div: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz = int(u_a_in.shape[1])
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    out = torch.empty_like(u_a_in)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_ac_div_couple_cell(
        u_a_in.contiguous(), d_div.contiguous(),
        mc["eoc"], mc["esgn"], mc["c0"], mc["c1"], mc["inv_dc"],
        ext["recon_w"], ext["r_cell"], out,
        [nz, nc, ne, 0], [float(scale), 0.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return out


def run_scvt_ac_reconstruct_comb_cell_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    a_xyz: torch.Tensor,
    u_edge: torch.Tensor,
    scale_e: float,
    project_tangent: bool = True,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz = int(a_xyz.shape[1])
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    out = torch.empty_like(a_xyz)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_ac_reconstruct_comb_cell(
        a_xyz.contiguous(), u_edge.contiguous(),
        mc["eoc"], mc["esgn"], ext["recon_w"], ext["r_cell"], out,
        [nz, nc, ne, 1 if project_tangent else 0], [float(scale_e), 0.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return out


def run_scvt_ac_nullspace_finish_cell_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_base: torch.Tensor,
    n1_xyz: torch.Tensor,
    u_n1_edge: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz = int(u_base.shape[1])
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    out = torch.empty_like(u_base)
    t256, gs = _launch_1d_256(nz * nc)
    lib.scvt_ac_nullspace_finish_cell(
        u_base.contiguous(), n1_xyz.contiguous(), u_n1_edge.contiguous(),
        mc["eoc"], mc["esgn"], ext["recon_w"], ext["r_cell"], out,
        [nz, nc, ne, 0], [float(alpha), 0.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return out


def run_scvt_ac_pre_rk3_edge_visc_metal(
    lib: Any,
    mc: dict[str, Any],
    grad_div_u0: torch.Tensor,
    lap4_u_raw: torch.Tensor,
    lap2_div_raw: torch.Tensor,
    m0: torch.Tensor,
    lap2_th_raw: torch.Tensor,
    c_div_dx2: float,
    c4_div_dx4: float,
    c4_u_dx2: float,
    c4_s_dx4: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz, ne = grad_div_u0.shape
    nc = int(mc["n_cells"])
    visc_div = torch.empty_like(grad_div_u0)
    visc_u = torch.empty_like(grad_div_u0)
    flx_th4 = torch.empty_like(grad_div_u0)
    t256, gs = _launch_1d_256(nz * ne)
    lib.scvt_ac_pre_rk3_edge_visc(
        mc["c0"], mc["c1"], mc["inv_dc"],
        grad_div_u0.contiguous(), lap4_u_raw.contiguous(),
        lap2_div_raw.contiguous(), m0.contiguous(), lap2_th_raw.contiguous(),
        visc_div, visc_u, flx_th4,
        [nz, nc, ne, 0],
        [float(c_div_dx2), float(c4_div_dx4), float(c4_u_dx2), float(c4_s_dx4)],
        threads=t256, group_size=gs,
    )
    return visc_div, visc_u, flx_th4


def run_scvt_agrid_fast_acoustic_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    n_ac: int,
    dt_ac: float,
    beta_hevi: float,
    gravity: float,
    alpha_rc: float,
    accum_fluxes: bool,
    m0: torch.Tensor,
    Thm0: torch.Tensor,
    u0_xyz: torch.Tensor,
    u0_rc: torch.Tensor,
    w0: torch.Tensor,
    udotz0: torch.Tensor,
    edge_c4: torch.Tensor,
    cell_c4: torch.Tensor,
    hevi_a4: torch.Tensor,
    hevi_b4: torch.Tensor,
    p_cell_init: torch.Tensor,
    k_slope_top: torch.Tensor,
    tend_a_slow: torch.Tensor,
    tend_Thm_slow: torch.Tensor,
    sponge_c: torch.Tensor,
    sponge_w: torch.Tensor,
    area_e: torch.Tensor,
    zw_slope_e: torch.Tensor,
    Thm_ref: torch.Tensor,
    z0_slope_e: torch.Tensor,
    tend_w_slow: torch.Tensor,
    clone_out: bool = True,
) -> tuple[torch.Tensor, ...]:
    ext = get_ac_gpu_mesh_ext(mesh, mc)
    nz, nc = m0.shape
    ne = int(u0_rc.shape[1])
    dev = m0.device
    ws_key = (dev.type, dev.index or 0, nz, nc, ne)
    ws = _AGRID_ACOUSTIC_WS_CACHE.get(ws_key)
    if ws is None:
        ws = {
            "m_a": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "Thm_a": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "ux_a": torch.empty((3, nz, nc), device=dev, dtype=torch.float32),
            "urc_a": torch.empty((nz, ne), device=dev, dtype=torch.float32),
            "w_a": torch.zeros((nz + 1, nc), device=dev, dtype=torch.float32),
            "udz_a": torch.zeros((nz - 1, nc), device=dev, dtype=torch.float32),
            "m_b": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "Thm_b": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "ux_b": torch.empty((3, nz, nc), device=dev, dtype=torch.float32),
            "urc_b": torch.empty((nz, ne), device=dev, dtype=torch.float32),
            "w_b": torch.zeros((nz + 1, nc), device=dev, dtype=torch.float32),
            "udz_b": torch.zeros((nz - 1, nc), device=dev, dtype=torch.float32),
            "m_c": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "Thm_c": torch.empty((nz, nc), device=dev, dtype=torch.float32),
            "ux_c": torch.empty((3, nz, nc), device=dev, dtype=torch.float32),
            "urc_c": torch.empty((nz, ne), device=dev, dtype=torch.float32),
            "w_c": torch.zeros((nz + 1, nc), device=dev, dtype=torch.float32),
            "udz_c": torch.zeros((nz - 1, nc), device=dev, dtype=torch.float32),
            "pgf_xyz": torch.empty((3, nz, nc), device=dev, dtype=torch.float32),
            "uh_fTh": torch.empty((nz, ne, 2), device=dev, dtype=torch.float32),
            "uh_acc": torch.zeros((nz, ne), device=dev, dtype=torch.float32),
            "om_acc": torch.zeros((nz + 1, nc), device=dev, dtype=torch.float32),
        }
        if should_pin_gpu_workspace(dev, nz * nc):
            _AGRID_ACOUSTIC_WS_CACHE[ws_key] = ws

    accum_u = 1 if accum_fluxes else 0
    if accum_fluxes:
        ws["uh_acc"].zero_()
        ws["om_acc"].zero_()

    ae_c = area_e.reshape(-1).contiguous()
    spc_c = sponge_c.reshape(-1).contiguous()
    spw_c = sponge_w.reshape(-1).contiguous()
    zw_c = zw_slope_e.contiguous()
    z0_c = z0_slope_e.reshape(-1).contiguous()
    ta_c = tend_a_slow.contiguous()
    tth_c = tend_Thm_slow.contiguous()
    tw_c = tend_w_slow.contiguous()

    tr_ptr = Thm_ref.data_ptr()
    w0_in = w0.contiguous()
    w0_ptr = w0_in.data_ptr()
    bank_a = (ws["m_a"], ws["Thm_a"], ws["ux_a"], ws["urc_a"], ws["w_a"], ws["udz_a"])
    bank_b = (ws["m_b"], ws["Thm_b"], ws["ux_b"], ws["urc_b"], ws["w_b"], ws["udz_b"])
    bank_c = (ws["m_c"], ws["Thm_c"], ws["ux_c"], ws["urc_c"], ws["w_c"], ws["udz_c"])
    all_banks = (bank_a, bank_b, bank_c)
    free_banks = [
        b for b in all_banks
        if b[1].data_ptr() != tr_ptr and b[4].data_ptr() != w0_ptr
    ]
    if len(free_banks) < 2:
        w0_in = w0_in.clone()
        w0_ptr = w0_in.data_ptr()
        free_banks = [b for b in all_banks if b[1].data_ptr() != tr_ptr]
    pp0, pp1 = free_banks[0], free_banks[1]

    cur = (
        m0.contiguous(),
        Thm0.contiguous(),
        u0_xyz.contiguous(),
        u0_rc.contiguous(),
        w0_in,
        udotz0.contiguous(),
    )
    nxt = pp0
    alt = pp1
    from aoba.autotune import get_tuned_flag

    p_cell = p_cell_init
    f_hevi = [float(dt_ac), float(beta_hevi), float(gravity), 0.0]
    use_tz8_scvt = (2 <= nz <= 64) and (dev.type == "cuda" or os.environ.get("AOBA_FORCE_SCVT_TZ8") == "1")
    tz_env = os.environ.get("AOBA_SCVT_HEVI_TZ", "").strip()
    use_tz12_scvt = use_tz8_scvt and (nz > 32) and (tz_env == "12")
    use_l2 = bool(get_tuned_flag("use_scvt_hevi_l2_stack", dev.type == "cuda", dev))
    hevi_fn = (
        lib.scvt_fast_cell_hevi_tz12
        if use_tz12_scvt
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
    if use_tz12_scvt:
        hevi_thr, hevi_grp = (((nc + 31) // 32) * 384), 384
    elif use_tz8_scvt:
        hevi_thr, hevi_grp = (((nc + 31) // 32) * 256), 256
    else:
        hevi_thr, hevi_grp = nc, None

    for ac_i in range(n_ac):
        mc_s, Tc, uxc, urcc, wc, uzc = cur
        mn_s, Tn, uxn, urcn, wn, uzn = nxt
        write_p = 1 if (ac_i + 1 < n_ac) else 0

        lib.scvt_agrid_fast_cell_u(
            mc["eoc"], mc["esgn"], mc["c0"], mc["c1"], edge_c4, p_cell,
            ext["recon_w"], ext["r_cell"], spc_c, ta_c, uxc,
            ws["pgf_xyz"], uxn,
            [nz, nc, ne, 0], [float(dt_ac), 0.0, 0.0, 0.0],
            threads=nz * nc,
        )
        lib.scvt_agrid_fast_edge_rc(
            mc["c0"], mc["c1"], edge_c4, spc_c, p_cell,
            uxn, ws["pgf_xyz"], ext["n_xyz_e"], urcc,
            urcn, ws["uh_fTh"], ws["uh_acc"],
            [nz, nc, ne, accum_u], [float(dt_ac), float(alpha_rc), 0.0, 0.0],
            threads=nz * ne,
        )
        hevi_fn(
            mc["eoc"], mc["div_w"], mc["uz_w"], zw_c, urcn, ws["uh_fTh"],
            mc_s, Tc, wc, uzc,
            cell_c4, tth_c, hevi_a4, hevi_b4, spw_c, k_slope_top,
            mn_s, Tn, wn, uzn, ws["om_acc"], p_cell,
            [nz, nc, ne, (write_p << 1) | accum_u], f_hevi, z0_c, tw_c,
            threads=hevi_thr,
            **({"group_size": hevi_grp} if hevi_grp is not None else {}),
        )
        if ac_i == 0:
            cur, nxt = nxt, alt
        else:
            cur, nxt = nxt, cur

    mc_s, Tc, uxc, urcc, wc, _ = cur
    if accum_fluxes and clone_out:
        return (
            mc_s.clone(),
            Tc.clone(),
            uxc.clone(),
            urcc.clone(),
            wc.clone(),
            ws["uh_acc"].clone(),
            ws["om_acc"].clone(),
        )
    return mc_s, Tc, uxc, urcc, wc, ws["uh_acc"], ws["om_acc"]


def get_ogcm_bc_gpu_mesh_ext(mesh: Any, mc: dict[str, Any]) -> dict[str, Any]:
    """Attach cached float32/int32 dual-vertex B/BC geometry tensors onto `mc`."""
    ext = mc.get("ogcm_bc_ext")
    if ext is not None and ext["r_vert"].device == mesh.area_cell.device:
        return ext

    from aoba.ocean_bc_grid import _ensure_scvt_bgrid_vert_cache

    dev = mesh.area_cell.device
    vc32 = _ensure_scvt_bgrid_vert_cache(mesh, device=dev, dtype=torch.float32)
    voe = mesh.verts_on_edge.detach().cpu()
    eov = mesh.edges_on_vert.detach().cpu()
    coe = mesh.cells_on_edge.detach().cpu()
    f_v32 = mesh.f_vert.detach().cpu().to(torch.float32).to(device=dev).contiguous()
    av64 = torch.clamp(mesh.area_vert.detach().cpu().to(torch.float64), min=1.0)
    dv64 = torch.clamp(mesh.dv_edge.detach().cpu().to(torch.float64), min=1.0)
    dc64 = torch.clamp(mesh.dc_edge.detach().cpu().to(torch.float64), min=1.0)
    ac64 = torch.clamp(mesh.area_cell.detach().cpu().to(torch.float64), min=1.0)
    esgn_c64 = mesh.edge_sign_on_cell.detach().cpu().to(torch.float64)
    eoc_cpu = mesh.edges_on_cell.detach().cpu()
    div_w64 = esgn_c64 * dv64[eoc_cpu] / ac64.unsqueeze(-1)

    ext = {
        "nv": int(mesh.n_verts),
        "v0": voe[:, 0].to(dtype=torch.int32).to(device=dev).contiguous(),
        "v1": voe[:, 1].to(dtype=torch.int32).to(device=dev).contiguous(),
        "c0": coe[:, 0].to(dtype=torch.int32).to(device=dev).contiguous(),
        "c1": coe[:, 1].to(dtype=torch.int32).to(device=dev).contiguous(),
        "eov": eov.to(dtype=torch.int32).to(device=dev).contiguous(),
        "nb_v": vc32["nb_v"].detach().cpu().to(dtype=torch.int32).to(device=dev).contiguous(),
        "cov": vc32["cells_on_vert"].detach().cpu().to(dtype=torch.int32).to(device=dev).contiguous(),
        "r_vert": vc32["r_vert"].contiguous(),
        "n_xyz_e": vc32["n_xyz_e"].contiguous(),
        "n_tan_ve": vc32["n_tan_ve"].contiguous(),
        "vert_recon": vc32["vert_recon_w_xyz"].contiguous(),
        "lap_v_w": vc32["lap_v_w"].contiguous(),
        "esv_dc": vc32["esv_dc"].contiguous(),
        "psi_scale_v": vc32["psi_scale_v"].contiguous(),
        "grad_q_w": vc32["grad_q_w_xyz"].contiguous(),
        "dv_min_v": vc32["dv_min_v"].contiguous(),
        "f_vert": f_v32,
        "inv_area_v": (1.0 / av64).to(dtype=torch.float32).to(device=dev).contiguous(),
        "inv_dv_e": (1.0 / dv64).to(dtype=torch.float32).to(device=dev).contiguous(),
        "inv_dc_e": (1.0 / dc64).to(dtype=torch.float32).to(device=dev).contiguous(),
        "area_c": ac64.to(dtype=torch.float32).to(device=dev).contiguous(),
        "div_w": div_w64.to(dtype=torch.float32).to(device=dev).contiguous(),
    }
    mc["ogcm_bc_ext"] = ext
    return ext


def get_ogcm_bc_gpu_vert_wet_cache(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    ext: dict[str, Any],
    wet_ef: torch.Tensor,
) -> dict[str, Any]:
    """Build & cache address-stable `vert_kind` (uint8) and `t_coast_unit` per device/shape."""
    wet_c = wet_ef.contiguous()
    nzo = int(wet_c.shape[0])
    ne = int(wet_c.shape[1])
    nv = int(ext["nv"])
    dev = wet_c.device
    w_ptr = int(wet_c.data_ptr())
    w_ver = int(getattr(wet_c, "_version", 0))
    cached = mc.get("ogcm_bc_vert_wet")
    if (
        cached is not None
        and cached["device"] == dev
        and cached["shape"] == (nzo, nv, ne)
    ):
        if cached["wet_ptr"] == w_ptr and cached["wet_ver"] == w_ver:
            return cached
        # Mask changed (rare, e.g., test harness): reset ws zeros and rebuild static wet indices
        _OGCM_BC_WS_CACHE.pop((dev.type, resolve_device_index(dev), nzo, int(mc["n_cells"]), ne, nv), None)
        t256, gs = _launch_1d_256(nzo * nv)
        lib.ogcm_bc_build_vert_wet_cache(
            wet_c, ext["eov"], ext["n_tan_ve"],
            cached["vert_kind"], cached["t_coast_unit"],
            [nzo, nv, ne, 0],
            threads=t256, group_size=gs,
        )
        vk = cached["vert_kind"]
        cached["wet_v_idx"] = torch.nonzero(vk.reshape(-1) > 0, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        cached["n_wet_v"] = int(cached["wet_v_idx"].numel())
        cached["wet_v0_idx"] = torch.nonzero(vk[0] > 0, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        cached["n_wet_v0"] = int(cached["wet_v0_idx"].numel())
        cached["wet_e_idx"] = torch.nonzero(wet_c.reshape(-1) > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        cached["n_wet_e"] = int(cached["wet_e_idx"].numel())
        cached["wet_ptr"] = w_ptr
        cached["wet_ver"] = w_ver
        return cached
    if cached is not None and dev.type == "cuda":
        clear_cuda_graph_cache(resolve_device_index(dev))
    vert_kind = torch.empty((nzo, nv), device=dev, dtype=torch.uint8)
    t_coast_u = torch.empty((3, nzo, nv), device=dev, dtype=torch.float32)
    t256, gs = _launch_1d_256(nzo * nv)
    lib.ogcm_bc_build_vert_wet_cache(
        wet_c, ext["eov"], ext["n_tan_ve"],
        vert_kind, t_coast_u,
        [nzo, nv, ne, 0],
        threads=t256, group_size=gs,
    )
    wet_v_idx = torch.nonzero(vert_kind.reshape(-1) > 0, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
    wet_v0_idx = torch.nonzero(vert_kind[0] > 0, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
    wet_e_idx = torch.nonzero(wet_c.reshape(-1) > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
    cached = {
        "device": dev,
        "wet_ptr": w_ptr,
        "wet_ver": w_ver,
        "shape": (nzo, nv, ne),
        "vert_kind": vert_kind,
        "t_coast_unit": t_coast_u,
        "wet_v_idx": wet_v_idx,
        "n_wet_v": int(wet_v_idx.numel()),
        "wet_v0_idx": wet_v0_idx,
        "n_wet_v0": int(wet_v0_idx.numel()),
        "wet_e_idx": wet_e_idx,
        "n_wet_e": int(wet_e_idx.numel()),
    }
    mc["ogcm_bc_vert_wet"] = cached
    return cached


def _pick_buf(cands: tuple[torch.Tensor, ...], *avoid: torch.Tensor | None) -> torch.Tensor:
    """Return the first candidate buffer whose storage pointer does not alias any live tensor."""
    avoid_ptrs = {int(t.data_ptr()) for t in avoid if t is not None}
    for c in cands:
        if int(c.data_ptr()) not in avoid_ptrs:
            return c
    return cands[0]


class _LazyOGCMBCWorkspace(dict):
    """On-demand GPU buffer bank for high-resolution OGCM B/BC runs (allocates only used keys)."""

    def __init__(self, dev: torch.device, nzo: int, nc: int, ne: int, nv: int) -> None:
        super().__init__()
        self._dev = dev
        self._nzo = nzo
        self._nc = nc
        self._ne = ne
        self._nv = nv

    def __missing__(self, key: str) -> Any:
        if key in ("v0", "v1", "v2", "v3", "v4", "v5"):
            val: Any = torch.zeros((3, self._nzo, self._nv), device=self._dev, dtype=torch.float32)
        elif key in ("e0", "e1", "e2", "e3", "pgf_e", "force_e"):
            val = torch.zeros((self._nzo, self._ne), device=self._dev, dtype=torch.float32)
        elif key == "lamb_dummy":
            val = torch.zeros((1,), device=self._dev, dtype=torch.float32)
        elif key == "psi_v":
            val = torch.zeros((self._nzo, self._nv), device=self._dev, dtype=torch.float32)
        elif key == "d_div_c":
            val = torch.zeros((self._nzo, self._nc), device=self._dev, dtype=torch.float32)
        else:
            raise KeyError(key)
        self[key] = val
        return val


def _pick_bc_buf(ws: dict[str, Any], keys: tuple[str, ...], *avoid: torch.Tensor | None) -> torch.Tensor:
    """Select an unaliased buffer from `ws`, reusing allocated lazy keys before creating a new one."""
    if not isinstance(ws, _LazyOGCMBCWorkspace):
        return _pick_buf(tuple(ws[k] for k in keys), *avoid)
    avoid_ptrs = {int(t.data_ptr()) for t in avoid if t is not None}
    for k in keys:
        if k in ws and int(ws[k].data_ptr()) not in avoid_ptrs:
            return ws[k]
    for k in keys:
        if k not in ws:
            return ws[k]
    return ws[keys[0]]


def _get_ogcm_bc_ws(dev: torch.device, nzo: int, nc: int, ne: int, nv: int) -> dict[str, Any]:
    if not should_pin_gpu_workspace(dev, nzo * nc):
        return _LazyOGCMBCWorkspace(dev, nzo, nc, ne, nv)
    key = (dev.type, resolve_device_index(dev), nzo, nc, ne, nv)
    ws = _OGCM_BC_WS_CACHE.get(key)
    if ws is None:
        # 6 non-overlapping vertex banks (`v5` reserved for persistent post-barotropic `u_vert_xyz`)
        # + 4 edge banks (`pgf_e`/`force_e` allocated lazily only when `"b"` mode needs them).
        ws = {
            "v0": torch.zeros((3, nzo, nv), device=dev, dtype=torch.float32),
            "v1": torch.zeros((3, nzo, nv), device=dev, dtype=torch.float32),
            "v2": torch.zeros((3, nzo, nv), device=dev, dtype=torch.float32),
            "v3": torch.zeros((3, nzo, nv), device=dev, dtype=torch.float32),
            "v4": torch.zeros((3, nzo, nv), device=dev, dtype=torch.float32),
            "v5": torch.zeros((3, nzo, nv), device=dev, dtype=torch.float32),
            "e0": torch.zeros((nzo, ne), device=dev, dtype=torch.float32),
            "e1": torch.zeros((nzo, ne), device=dev, dtype=torch.float32),
            "e2": torch.zeros((nzo, ne), device=dev, dtype=torch.float32),
            "e3": torch.zeros((nzo, ne), device=dev, dtype=torch.float32),
            "lamb_dummy": torch.zeros((1,), device=dev, dtype=torch.float32),
            "psi_v": torch.zeros((nzo, nv), device=dev, dtype=torch.float32),
            "d_div_c": torch.zeros((nzo, nc), device=dev, dtype=torch.float32),
        }
        _OGCM_BC_WS_CACHE[key] = ws
    return ws


def run_ogcm_project_vert_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_xyz: torch.Tensor,
    wet_ef: torch.Tensor,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_xyz.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_xyz.device, nzo, nc, ne, nv)
    # Alternate edge projection banks across sequential calls
    if ws.get("_proj_flip", False):
        out = ws["e1"]
        ws["_proj_flip"] = False
    else:
        out = ws["e0"]
        ws["_proj_flip"] = True
    n_wet_e = vw["n_wet_e"]
    if n_wet_e > 0:
        t256, gs = _launch_1d_256(n_wet_e)
        lib.ogcm_project_vert_edge(
            vw["wet_e_idx"],
            u_vert_xyz.contiguous(),
            ext["v0"],
            ext["v1"],
            ext["n_xyz_e"],
            wet_ef.contiguous(),
            out,
            [nzo, nv, ne, n_wet_e],
            threads=t256, group_size=gs,
        )
    return out


def run_ogcm_reconstruct_vert_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_edge: torch.Tensor,
    wet_ef: torch.Tensor,
    u_base: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_edge.shape[0])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_edge.device, nzo, nc, ne, nv)
    has_base = u_base is not None
    if has_base:
        assert u_base is not None
        base_c = u_base.contiguous()
        out = _pick_bc_buf(ws, ("v4", "v2", "v1"), base_c)
    else:
        base_c = ws["lamb_dummy"]
        if ws.get("_rec_flip", False):
            out = ws["v4"]
            ws["_rec_flip"] = False
        else:
            out = ws["v2"]
            ws["_rec_flip"] = True
    n_wet_v = vw["n_wet_v"]
    if n_wet_v > 0:
        from aoba.autotune import launch_1d_tuned

        t256, gs = launch_1d_tuned(n_wet_v, "ogcm_bgrid_rk3_stage_vert", 256, wet_ef.device)
        lib.ogcm_reconstruct_vert_xyz(
            vw["wet_v_idx"],
            u_edge.contiguous(),
            wet_ef.contiguous(),
            vw["vert_kind"],
            base_c,
            ext["eov"],
            ext["vert_recon"],
            ext["n_tan_ve"],
            out,
            [nzo, nv, ne, (1 if has_base else 0) | (n_wet_v << 1)],
            threads=t256, group_size=gs,
        )
    return out


def run_ogcm_bgrid_biharm_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_xyz: torch.Tensor,
    wet_ef: torch.Tensor,
    dc2: float,
    a_h_b_nd: float,
    nu_4_b_nd: float,
    c_smag_b: float = 0.0,
    nu4_b_max_nd: float = 0.0,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_xyz.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_xyz.device, nzo, nc, ne, nv)
    u_v_in = u_vert_xyz.contiguous()
    use_dyn = (float(c_smag_b) > 0.0 and float(nu4_b_max_nd) > 0.0)
    lap2 = _pick_bc_buf(ws, ("v1", "v4"), u_v_in)
    lap2_nu4 = _pick_bc_buf(ws, ("v3", "v4", "v1"), u_v_in, lap2) if use_dyn else ws["lamb_dummy"]
    visc = _pick_bc_buf(ws, ("v2", "v4", "v1", "v3"), u_v_in, lap2, lap2_nu4 if use_dyn else None)
    n_wet_v = vw["n_wet_v"]
    if n_wet_v == 0:
        return visc
    wet_e_c = wet_ef.contiguous()
    t256, gs = _launch_1d_256(n_wet_v)
    lib.ogcm_bgrid_tan_lap2_vert(
        vw["wet_v_idx"],
        u_v_in, wet_e_c, vw["vert_kind"], vw["t_coast_unit"],
        ext["eov"], ext["nb_v"], ext["lap_v_w"], ext["r_vert"], ws["lamb_dummy"], lap2,
        [nzo, nv, ne, (n_wet_v << 1)], [float(dc2), 0.0, float(nu_4_b_nd), 0.0],
        lap2_nu4, [float(c_smag_b), float(nu4_b_max_nd), 1.0 if use_dyn else 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    lib.ogcm_bgrid_tan_lap2_vert(
        vw["wet_v_idx"],
        lap2_nu4 if use_dyn else lap2, wet_e_c, vw["vert_kind"], vw["t_coast_unit"],
        ext["eov"], ext["nb_v"], ext["lap_v_w"], ext["r_vert"], lap2, visc,
        [nzo, nv, ne, 1 | (n_wet_v << 1)], [float(dc2), float(a_h_b_nd), 1.0 if use_dyn else float(nu_4_b_nd), 0.0],
        ws["lamb_dummy"], [0.0, 0.0, 0.0, 0.0],
        threads=t256, group_size=gs,
    )
    return visc


def run_ogcm_project_vert_tangent_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_xyz: torch.Tensor,
    wet_ef: torch.Tensor,
    u_max: float = 3.0,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_xyz.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_xyz.device, nzo, nc, ne, nv)
    u_in = u_vert_xyz.contiguous()
    out = _pick_bc_buf(ws, ("v0", "v1", "v4"), u_in)
    n_wet_v = vw["n_wet_v"]
    if n_wet_v > 0:
        from aoba.autotune import launch_1d_tuned

        t256, gs = launch_1d_tuned(n_wet_v, "ogcm_bgrid_rk3_stage_vert", 256, wet_ef.device)
        lib.ogcm_project_vert_tangent_xyz(
            vw["wet_v_idx"],
            u_in,
            vw["vert_kind"],
            vw["t_coast_unit"],
            ext["r_vert"],
            out,
            [nzo, nv, ne, n_wet_v],
            [float(u_max), 0.0, 0.0, 0.0],
            threads=t256, group_size=gs,
        )
    return out


def run_ogcm_bgrid_f_fixed_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_0: torch.Tensor,
    p_bern: torch.Tensor,
    visc_v: torch.Tensor,
    tau_n_e: torch.Tensor,
    tau_w_over_h_e: torch.Tensor,
    w_vel: torch.Tensor,
    h_v_safe: torch.Tensor,
    dz_int_v: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_vf: torch.Tensor,
    cells_on_vert: torch.Tensor,
    dt: float,
    need_pgf_e: bool = True,
    include_vadv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _ = (dz_int_v, cells_on_vert)
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_0.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_0.device, nzo, nc, ne, nv)
    u0_c = u_vert_0.contiguous()
    visc_c = visc_v.contiguous()
    f_fixed_v = _pick_bc_buf(ws, ("v3", "v4"), u0_c, visc_c)
    wet_e_c = wet_ef.contiguous()
    inv_rho = float(1.0 / C.RHO_SEAWATER)
    skip_vadv = 0.0 if include_vadv else 1.0
    n_wet_v = vw["n_wet_v"]
    if not need_pgf_e:
        if n_wet_v > 0:
            tv256, gs = _launch_1d_256(n_wet_v)
            lib.ogcm_bc_f_fixed_vert(
                vw["wet_v_idx"],
                u0_c, p_bern.contiguous(), tau_n_e.contiguous(), tau_w_over_h_e.contiguous(),
                ext["c0"], ext["c1"], ext["inv_dc_e"], visc_c, w_vel.contiguous(),
                h_v_safe.contiguous(), wet_e_c, vw["vert_kind"], vw["t_coast_unit"],
                wet_int_vf.contiguous(), ext["eov"], ext["cov"], ext["vert_recon"], ext["n_tan_ve"], ext["r_vert"],
                f_fixed_v,
                [nzo, nv, ne, nc], [n_wet_v, 0, 0, 0], [float(dt), inv_rho, skip_vadv, 0.0],
                threads=tv256, group_size=gs,
            )
        return f_fixed_v, None
    # Lazy-allocate `pgf_e` / `force_e` only when `"b"` mode invokes `need_pgf_e=True`
    if "pgf_e" not in ws:
        ws["pgf_e"] = torch.zeros((nzo, ne), device=u_vert_0.device, dtype=torch.float32)
    if "force_e" not in ws:
        ws["force_e"] = torch.zeros((nzo, ne), device=u_vert_0.device, dtype=torch.float32)
    tv256, gs = _launch_1d_256(nzo * nv)
    te256, _ = _launch_1d_256(nzo * ne)
    lib.ogcm_bgrid_pgf_force_edge(
        p_bern.contiguous(), tau_n_e.contiguous(), tau_w_over_h_e.contiguous(), wet_e_c,
        ext["c0"], ext["c1"], ext["inv_dc_e"],
        ws["pgf_e"], ws["force_e"],
        [nzo, nc, ne, 0], [inv_rho, 0.0, 0.0, 0.0],
        threads=te256, group_size=gs,
    )
    lib.ogcm_bgrid_f_fixed_vert(
        u0_c, ws["force_e"], visc_c, w_vel.contiguous(),
        h_v_safe.contiguous(), wet_e_c, vw["vert_kind"], vw["t_coast_unit"],
        wet_int_vf.contiguous(), ext["eov"], ext["cov"], ext["vert_recon"], ext["n_tan_ve"], ext["r_vert"],
        f_fixed_v,
        [nzo, nv, ne, nc], [float(dt), 0.0, skip_vadv, 0.0],
        threads=tv256, group_size=gs,
    )
    return f_fixed_v, ws["pgf_e"]


def run_ogcm_vadv_ws3_vert_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    f_base_v: torch.Tensor,
    u_vert_s: torch.Tensor,
    w_vel: torch.Tensor,
    h_v_safe: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_vf: torch.Tensor,
    dt: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_s.shape[1])
    nv = int(ext["nv"])
    nc = int(mc["n_cells"])
    n_wet_v = vw["n_wet_v"]
    f_out = out if out is not None else torch.zeros_like(f_base_v)
    if n_wet_v > 0:
        tv256, gs = _launch_1d_256(n_wet_v)
        lib.ogcm_vadv_ws3_vert(
            vw["wet_v_idx"],
            f_base_v.contiguous(), u_vert_s.contiguous(), w_vel.contiguous(),
            h_v_safe.contiguous(), wet_int_vf.contiguous(),
            vw["vert_kind"], ext["cov"], ext["r_vert"], vw["t_coast_unit"],
            f_out,
            [nzo, nv, nc, n_wet_v], [float(dt), 0.0, 0.0, 0.0],
            threads=tv256, group_size=gs,
        )
    return f_out


def run_ogcm_bc_rk3_edge_from_lamb_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u0: torch.Tensor,
    u_s: torch.Tensor,
    lamb_v: torch.Tensor,
    f_fixed: torch.Tensor,
    is_bot_f: torch.Tensor,
    wet_ef: torch.Tensor,
    rk_dt: float,
    r_rayleigh: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo, ne = u0.shape
    nv = int(ext["nv"])
    out_t = out if out is not None else torch.zeros_like(u0)
    n_wet_e = vw["n_wet_e"]
    if n_wet_e > 0:
        t256, gs = _launch_1d_256(n_wet_e)
        lib.ogcm_bc_rk3_edge_from_lamb(
            vw["wet_e_idx"],
            u0.contiguous(), u_s.contiguous(), lamb_v.contiguous(), f_fixed.contiguous(),
            is_bot_f.contiguous(), ext["v0"], ext["v1"], ext["n_xyz_e"], vw["vert_kind"],
            out_t, [nzo, nv, ne, n_wet_e], [float(rk_dt), float(r_rayleigh), 0.0, 0.0],
            threads=t256, group_size=gs,
        )
    return out_t


def run_ogcm_bc_sync_post_barotropic_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_star: torch.Tensor,
    u_new: torch.Tensor,
    u_star: torch.Tensor,
    wet_ef: torch.Tensor,
    u_max: float = 3.0,
) -> torch.Tensor:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_star.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_star.device, nzo, nc, ne, nv)
    uv_c = u_vert_star.contiguous()
    # Keep persistent output in `v5` (never overwritten by transient RK3/Helmholtz scratch `v0..v4`)
    u_v_out = _pick_bc_buf(ws, ("v5", "v4"), uv_c)
    n_wet_v = vw["n_wet_v"]
    if n_wet_v > 0:
        from aoba.autotune import launch_1d_tuned

        t256, gs = launch_1d_tuned(n_wet_v, "ogcm_bgrid_rk3_stage_vert", 256, wet_ef.device)
        lib.ogcm_bc_sync_post_barotropic_vert(
            vw["wet_v_idx"],
            uv_c, u_new.contiguous(), u_star.contiguous(), wet_ef.contiguous(),
            vw["vert_kind"], ext["eov"], ext["vert_recon"], ext["n_tan_ve"], ext["r_vert"],
            u_v_out, [nzo, nv, ne, n_wet_v], [float(u_max), 0.0, 0.0, 0.0],
            threads=t256, group_size=gs,
        )
    return u_v_out


def run_ogcm_bgrid_rk3_stage_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_0: torch.Tensor,
    u_vert_s: torch.Tensor,
    u_edge_s: torch.Tensor,
    f_fixed_v: torch.Tensor,
    is_bot_vf: torch.Tensor,
    wet_ef: torch.Tensor,
    rk_dt: float,
    r_rayleigh: float,
    w_e_skew: torch.Tensor | None = None,
    inv_skew_v: torch.Tensor | None = None,
    need_lamb: bool = False,
    c_apvm_dt: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_0.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_0.device, nzo, nc, ne, nv)
    u0_c = u_vert_0.contiguous()
    u_s_c = u_vert_s.contiguous()
    u_e_c = u_edge_s.contiguous()
    f_c = f_fixed_v.contiguous()
    u_out = _pick_bc_buf(ws, ("v1", "v2", "v4"), u0_c, u_s_c, f_c)
    lamb_buf = _pick_bc_buf(ws, ("v4", "v2", "v1"), u0_c, u_s_c, f_c, u_out) if need_lamb else ws["lamb_dummy"]
    if need_lamb:
        assert w_e_skew is not None and inv_skew_v is not None
    w_skew_buf = w_e_skew.contiguous() if w_e_skew is not None else ws["lamb_dummy"]
    inv_skew_buf = inv_skew_v.contiguous() if inv_skew_v is not None else ws["lamb_dummy"]
    use_apvm = float(c_apvm_dt) > 0.0
    q_buf = ws["psi_v"] if use_apvm else ws["lamb_dummy"]
    n_wet_v = vw["n_wet_v"]
    if n_wet_v > 0:
        from aoba.autotune import launch_1d_tuned

        t256, gs = launch_1d_tuned(n_wet_v, "ogcm_bgrid_rk3_stage_vert", 256, wet_ef.device)
        if use_apvm:
            lib.ogcm_bc_pv_vert(
                vw["wet_v_idx"],
                u_e_c, vw["vert_kind"], ext["eov"], ext["esv_dc"], ext["inv_area_v"], ext["f_vert"],
                q_buf, [nzo, nv, ne, n_wet_v],
                threads=t256, group_size=gs,
            )
        lib.ogcm_bgrid_rk3_stage_vert(
            vw["wet_v_idx"],
            u0_c, u_s_c, u_e_c,
            f_c, is_bot_vf.contiguous(), wet_ef.contiguous(),
            vw["vert_kind"], vw["t_coast_unit"],
            ext["eov"], ext["esv_dc"], ext["inv_area_v"], ext["f_vert"],
            ext["r_vert"], ext["n_tan_ve"], ext["vert_recon"],
            ext["n_xyz_e"], w_skew_buf, inv_skew_buf,
            u_out, lamb_buf,
            [nzo, nv, ne, (1 if need_lamb else 0) | (n_wet_v << 1)],
            [float(rk_dt), float(r_rayleigh), 3.0, float(c_apvm_dt) if use_apvm else 0.0],
            q_buf, ext["nb_v"], ext["grad_q_w"], ext["dv_min_v"],
            threads=t256, group_size=gs,
        )
    if use_apvm and isinstance(ws, _LazyOGCMBCWorkspace):
        ws.pop("psi_v", None)
    return u_out, (lamb_buf if need_lamb else None)


def run_ogcm_bgrid_mom_vdiff_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_vert_star: torch.Tensor,
    av_diag: torch.Tensor,
    h_v_safe: torch.Tensor,
    dz_int_v: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_vf: torch.Tensor,
    cells_on_vert: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    _ = cells_on_vert
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_vert_star.shape[1])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_vert_star.device, nzo, nc, ne, nv)
    uv_in = u_vert_star.contiguous()
    u_out = _pick_bc_buf(ws, ("v0", "v2", "v4"), uv_in)
    n_wet_v0 = int(vw["n_wet_v0"])
    if n_wet_v0 > 0:
        t256, gs = _launch_1d_256(n_wet_v0)
        lib.ogcm_bgrid_mom_vdiff_vert(
            uv_in, av_diag.contiguous(), h_v_safe.contiguous(), dz_int_v.contiguous(),
            vw["vert_kind"], vw["t_coast_unit"], wet_int_vf.contiguous(), ext["cov"], ext["r_vert"],
            u_out,
            [nzo, nv, ne, nc], [float(dt), 3.0, 0.0, 0.0],
            vw["wet_v0_idx"], [n_wet_v0, 0, 0, 0],
            threads=t256, group_size=gs,
        )
    return u_out


def run_ogcm_bc_helmholtz_metal(
    lib: Any,
    mesh: Any,
    mc: dict[str, Any],
    u_c_star: torch.Tensor,
    u_v_star: torch.Tensor,
    u_b2c: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    psi_scale_v: torch.Tensor,
    gamma_rot: float,
    gamma_div: float,
    alpha_null: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_ogcm_bc_gpu_mesh_ext(mesh, mc)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh, mc, ext, wet_ef)
    nzo = int(u_c_star.shape[0])
    nv = int(ext["nv"])
    ne = int(mc["n_edges"])
    nc = int(mc["n_cells"])
    ws = _get_ogcm_bc_ws(u_c_star.device, nzo, nc, ne, nv)
    wet_e_c = wet_ef.contiguous()
    wet_c_c = wet_cf.contiguous()
    uc_c = u_c_star.contiguous()
    ub_c = u_b2c.contiguous()

    n_wet_v = vw["n_wet_v"]
    n_wet_e = vw["n_wet_e"]
    cw_key = (wet_c_c.device, int(wet_c_c.data_ptr()), int(getattr(wet_c_c, "_version", 0)), nzo, nc)
    cw_cache = mc.get("ogcm_bc_cell_wet")
    if cw_cache is None or cw_cache["key"] != cw_key:
        if cw_cache is not None and isinstance(ws, dict):
            d_div_ws = ws.get("d_div_c")
            if d_div_ws is not None:
                d_div_ws.zero_()
        wet_c_idx = torch.nonzero(wet_c_c.reshape(-1) > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
        cw_cache = {"key": cw_key, "wet_c_idx": wet_c_idx, "n_wet_c": int(wet_c_idx.numel())}
        mc["ogcm_bc_cell_wet"] = cw_cache
    wet_c_idx = cw_cache["wet_c_idx"]
    n_wet_c = int(cw_cache["n_wet_c"])
    tv256, gs = _launch_1d_256(max(n_wet_v, 1))
    tc256, _ = _launch_1d_256(max(n_wet_c, 1))
    te256, _ = _launch_1d_256(max(n_wet_e, 1))

    if n_wet_v > 0:
        lib.ogcm_bc_helmholtz_psi_vert(
            vw["wet_v_idx"],
            uc_c, ub_c, vw["vert_kind"], ext["eov"], ext["esv_dc"], psi_scale_v.contiguous(),
            ws["psi_v"],
            [nzo, nv, ne, n_wet_v],
            threads=tv256, group_size=gs,
        )
    if n_wet_c > 0:
        lib.ogcm_bc_div_cell_wet(
            mc["eoc"], ext["div_w"], uc_c, ub_c, wet_e_c, wet_c_c, ws["d_div_c"],
            [nzo, nc, ne, n_wet_c], wet_c_idx,
            threads=tc256, group_size=gs,
        )

    u_c_out = _pick_bc_buf(ws, ("e0", "e1", "e2", "e3"), uc_c, ub_c)
    du_b_div_e = _pick_bc_buf(ws, ("e2", "e3", "e1", "e0"), uc_c, ub_c, u_c_out)
    if n_wet_e > 0:
        lib.ogcm_bc_helmholtz_edge(
            vw["wet_e_idx"],
            uc_c, ws["psi_v"], ws["d_div_c"], ext["area_c"], wet_c_c,
            ext["v0"], ext["v1"], ext["c0"], ext["c1"], ext["inv_dv_e"], ext["inv_dc_e"],
            u_c_out, du_b_div_e,
            [nzo, nv, ne, nc], [n_wet_e, 0, 0, 0], [float(gamma_rot), float(gamma_div), 0.0, 0.0],
            threads=te256, group_size=gs,
        )
    if isinstance(ws, _LazyOGCMBCWorkspace):
        ws.pop("psi_v", None)
        ws.pop("d_div_c", None)

    uv_c = u_v_star.contiguous()
    u_cand_v = _pick_bc_buf(ws, ("v1", "v2", "v4"), uv_c)
    if n_wet_v > 0:
        lib.ogcm_reconstruct_vert_xyz(
            vw["wet_v_idx"],
            du_b_div_e, wet_e_c, vw["vert_kind"], uv_c, ext["eov"], ext["vert_recon"], ext["n_tan_ve"],
            u_cand_v, [nzo, nv, ne, 1 | (n_wet_v << 1)], threads=tv256, group_size=gs,
        )
    if isinstance(ws, _LazyOGCMBCWorkspace):
        for ek in ("e0", "e1", "e2", "e3"):
            if ek in ws and ws[ek] is du_b_div_e:
                ws.pop(ek)
                break
        du_b_div_e = None  # type: ignore[assignment]
        u_cand_e = _pick_bc_buf(ws, ("e3", "e2", "e1", "e0"), u_c_out)
    else:
        u_cand_e = _pick_bc_buf(ws, ("e3", "e2", "e1", "e0"), u_c_out, du_b_div_e)
    n1_v = _pick_bc_buf(ws, ("v0", "v2", "v4"), uv_c, u_cand_v)
    n1_e = _pick_bc_buf(ws, ("e0", "e1", "e2", "e3"), u_c_out, u_cand_e)
    u_v_out = _pick_bc_buf(ws, ("v3", "v4", "v2"), uv_c, u_cand_v, n1_v)
    if n_wet_e > 0:
        lib.ogcm_project_vert_edge(
            vw["wet_e_idx"],
            u_cand_v, ext["v0"], ext["v1"], ext["n_xyz_e"], wet_e_c,
            u_cand_e, [nzo, nv, ne, n_wet_e], threads=te256, group_size=gs,
        )
    if n_wet_v > 0:
        lib.ogcm_bc_null_n1_vert(
            vw["wet_v_idx"],
            u_cand_v, u_cand_e, vw["vert_kind"], ext["eov"], ext["vert_recon"], ext["r_vert"],
            n1_v, [nzo, nv, ne, n_wet_v], threads=tv256, group_size=gs,
        )
    if n_wet_e > 0:
        lib.ogcm_project_vert_edge(
            vw["wet_e_idx"],
            n1_v, ext["v0"], ext["v1"], ext["n_xyz_e"], wet_e_c,
            n1_e, [nzo, nv, ne, n_wet_e], threads=te256, group_size=gs,
        )
    if n_wet_v > 0:
        lib.ogcm_bc_finalize_vert(
            vw["wet_v_idx"],
            u_cand_v, n1_v, u_c_out, wet_e_c,
            vw["vert_kind"], ext["eov"], ext["vert_recon"], ext["n_tan_ve"], ext["r_vert"],
            u_v_out, [nzo, nv, ne, n_wet_v], [float(alpha_null), 3.0, 0.0, 0.0],
            n1_e,
            threads=tv256, group_size=gs,
        )
    return u_c_out, u_v_out
