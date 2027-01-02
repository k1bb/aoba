"""Single-source Metal/CUDA fused compute kernels for AOBA's universal ESM modules.

Accelerates AOBA's newly added high-complexity ESM physics modules on both Apple Silicon (`mps`)
and NVIDIA GPUs (`cuda`, via automatic transpilation in `aoba.kernels_cuda`), eliminating
GPU-starving Python vertical/g-point loops and mid-step CPU-GPU synchronizations:

1. **`rad_rrtmgp_lw_grp` & `rad_rrtmgp_sw_grp`** (`rad_scheme = "rrtmgp"`):
   Official BSD-3 HITRAN + MT_CKD 4.1 RRTMGP radiative transfer (128 LW + 112 SW = 240 g-points).
   Dispatches one 128-thread threadgroup per atmospheric column (`g = 0..127` LW / `0..111` SW)
   with CSR-indexed minor/continuum gases, exact Pincus et al. (2019) trilinear `(T, ln p, eta)`
   interpolation, exact Toon (1989) delta-Eddington SW 2-stream, zero-divergence nighttime early
   exit, and single-barrier SIMD-warp reductions.
2. **`rad_ckd_hd_col`** (`rad_scheme = "ckd_hd"`):
   29-band / 111-g-point MSTRN11-class correlated-k radiation (72 LW + 39 SW) with Chou et al.
   (1999) LW cloud scattering and 5-species aerosol optics.
3. **`microphysics_6class_col`** (`microphysics_scheme = "six_class_2m"`):
   Single-pass top-down fused 6-class 2-moment Morrison (2005) / KK00 microphysics with coupled
   3-species implicit upwind sedimentation (`q_r/n_r, q_s/n_s, q_g/n_g`) in registers.
4. **`ozone_chem_col`** (`o3_mode = "prognostic"`):
   Fused 3D prognostic ozone photochemistry (Chapman + NOx + HOx + PSC + tropospheric CH4/LNOx/
   wildfire + exact Riccati-exponential + Wesely dry deposition + 6-layer PBL mixing).
"""

from __future__ import annotations

import math
from typing import Any
import torch

from aoba import constants as C


_ESM_TABLE_CACHE: dict[tuple[Any, ...], Any] = {}


ESM_METAL_SHADER_SRC: str = r"""
// =========================================================================
// 20. Universal ESM Fused Kernels (RRTMGP 240g, CKD-HD 111g, 6-Class 2M, O3)
// =========================================================================

inline float esm_expm1(float x) {
    if (fabs(x) < 1.0e-4f) {
        return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f)));
    }
    return exp(x) - 1.0f;
}

inline float esm_erfc(float x) {
    float z = min(fabs(x), 12.0f);
    float t = 1.0f / (1.0f + 0.5f * z);
    float poly = t * exp(
        -z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f
        + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f
        + t * (-0.82215223f + t * 0.17087277f))))))))
    );
    return (x >= 0.0f) ? poly : (2.0f - poly);
}

inline float esm_warp_sum(float v) {
    v += simd_shuffle_xor(v, ushort(16));
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

inline float esm_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -40.0f, 40.0f)));
}

inline float esm_totplnk(device const float* totplnk, uint b, float tk, float pi_val) {
    float t_c = max(tk, 100.0f);
    float t_pos = clamp(t_c - 160.0f, 0.0f, 194.999f);
    uint i0 = uint(floor(t_pos));
    float w = t_pos - float(i0);
    uint base = b * 196u + i0;
    float cold_s = min(t_c / 160.0f, 1.0f);
    float c2 = cold_s * cold_s;
    return pi_val * ((1.0f - w) * totplnk[base] + w * totplnk[base + 1u]) * (c2 * c2);
}

// -------------------------------------------------------------------------
// 20a. Official HITRAN / MT_CKD 4.1 RRTMGP Longwave (16 bands / 128 g-pts)
//      1 Threadgroup (128 threads = 128 g-points) per column
// -------------------------------------------------------------------------
kernel void rad_rrtmgp_lw_grp(
    device const float* pres_c      [[buffer(0)]],
    device const float* temp_c      [[buffer(1)]],
    device const float* temp_w      [[buffer(2)]],
    device const float* dz_c        [[buffer(3)]],
    device const float* rho_d_c     [[buffer(4)]],
    device const float* qv_c        [[buffer(5)]],
    device const float* qc_c        [[buffer(6)]],
    device const float* qi_c        [[buffer(7)]],
    device const float* o3_vmr_c    [[buffer(8)]],
    device const float* q_dust_c    [[buffer(9)]],
    device const float* re_liq_c    [[buffer(10)]],
    device const float* re_ice_c    [[buffer(11)]],
    device const float* aero_lw_c   [[buffer(12)]],
    device const float* sfc_in      [[buffer(13)]],
    device float* lw_up_out         [[buffer(14)]],
    device float* lw_dn_out         [[buffer(15)]],
    device float* q_lw_out          [[buffer(16)]],
    device const float* kmajor      [[buffer(17)]],
    device const float* plank_frac  [[buffer(18)]],
    device const float* kminor_all  [[buffer(19)]],
    device const float* tbl_f       [[buffer(20)]],
    device const int* tbl_i         [[buffer(21)]],
    constant ulong4& u_p0           [[buffer(22)]], // [N, M, dz_cols, flags]
    constant ulong4& u_p1           [[buffer(23)]], // [n_temp, n_press, n_eta, n_contrib_tot]
    constant float4& f_p0           [[buffer(24)]], // [co2_vmr, ch4_vmr, n2o_vmr, o2_vmr]
    constant float4& f_p1           [[buffer(25)]], // [re_l_sc, re_i_sc, co_vmr, n2_vmr]
    constant float4& f_p2           [[buffer(26)]], // [cfc12_vmr, 0, 0, 0]
    uint g                          [[thread_position_in_threadgroup]],
    uint col                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint N = uint(u_p0.x);
    uint M = uint(u_p0.y);
    uint dz_cols = uint(u_p0.z);
    uint flags = uint(u_p0.w);
    if (col >= M || N == 0u || N > RAD_MAX_NZ) return;

    uint n_temp = uint(u_p1.x);
    uint n_press = uint(u_p1.y);
    uint n_eta = uint(u_p1.z);
    uint n_ctot = uint(u_p1.w);
    uint n_p1 = n_press + 1u;

    bool has_dust   = (flags & 1u) != 0u;
    bool has_o3     = (flags & 2u) != 0u;
    bool o3_lw_cpl  = (flags & 4u) != 0u;
    bool has_re_l3d = (flags & 8u) != 0u;
    bool has_re_i3d = (flags & 16u) != 0u;
    bool has_aero   = (flags & 32u) != 0u;
    uint dz_col = (dz_cols == 1u) ? 0u : col;

    float pr_ln0  = tbl_f[0];
    float pr_dln  = tbl_f[1];
    float pr_trop = tbl_f[2];
    float tr_0    = tbl_f[3];
    float tr_d    = tbl_f[4];
    float ref_p   = tbl_f[5];
    float ref_t   = tbl_f[6];
    float m_air_m = tbl_f[7];
    float cp_d    = tbl_f[8];
    float o3_g1   = tbl_f[9];
    float o3_g2   = tbl_f[10];
    float o3_g3   = tbl_f[11];
    float pi_val  = tbl_f[12];

    uint b = uint(tbl_i[g]); // 0..15
    float diff_b   = tbl_f[16u + b];
    float k_dust_b = tbl_f[96u + b];
    device const float* totplnk = tbl_f + 112u;
    device const float* vmr_ref = tbl_f + 3248u; // [n_temp, 20, 2]
    uint cld_lw_base = 3248u + n_temp * 40u;
    device const float* kabs_liq_lw_b = tbl_f + cld_lw_base + b * 20u;
    device const float* kabs_ice_lw_b = tbl_f + cld_lw_base + 320u + b * 18u;

    uint ks_base = 128u + b * 4u;
    uint s1_l = uint(tbl_i[ks_base + 0u]);
    uint s2_l = uint(tbl_i[ks_base + 1u]);
    uint s1_u = uint(tbl_i[ks_base + 2u]);
    uint s2_u = uint(tbl_i[ks_base + 3u]);

    uint moff_l0 = uint(tbl_i[192u + g]);
    uint moff_l1 = uint(tbl_i[192u + g + 1u]);
    uint moff_u0 = uint(tbl_i[321u + g]);
    uint moff_u1 = uint(tbl_i[321u + g + 1u]);
    device const int* ment = tbl_i + 450u;

    float co2_vmr = f_p0.x;
    float ch4_vmr = f_p0.y;
    float n2o_vmr = f_p0.z;
    float o2_vmr  = f_p0.w;
    float re_l_sc = f_p1.x;
    float re_i_sc = f_p1.y;
    float co_vmr    = f_p1.z;
    float n2_vmr    = f_p1.w;
    float cfc12_vmr = f_p2.x;
    float chi_lw    = (f_p2.y > 0.0f) ? f_p2.y : 1.0f;

    float ts_c      = max(sfc_in[0u * M + col], 100.0f);
    float emiss_sfc = clamp(sfc_in[7u * M + col], 0.0f, 1.0f);

    uint warp = g >> 5u;
    threadgroup float sh_warp[4];

    float tr_arr[RAD_MAX_NZ];
    float sup_arr[RAD_MAX_NZ];

    if (g == 0u) {
        lw_dn_out[N * M + col] = 0.0f;
    }

    float f_dn = 0.0f;
    float pfrac_bot = 0.0f;
    float b_lev_prev = esm_totplnk(totplnk, b, max(temp_w[N * M + col], 100.0f), pi_val);

    uint km_stride_e = 128u;
    uint km_stride_p = n_eta * 128u;
    uint km_stride_t = n_p1 * km_stride_p;
    uint mn_stride_e = n_ctot;
    uint mn_stride_t = n_eta * n_ctot;
    float eta_max = float(n_eta - 1u);

    for (uint n = 0u; n < N; ++n) {
        uint k = N - 1u - n;
        uint idx = k * M + col;

        float pk = pres_c[idx];
        float tk = temp_c[idx];
        float dzk = dz_c[k * dz_cols + dz_col];
        float dm_dry = max(rho_d_c[idx] * dzk, 1.0e-5f);
        float col_dry_e20 = (dm_dry / m_air_m) * 1.0e-24f;
        float qvk = max(qv_c[idx], 0.0f);
        float qck = max(qc_c[idx], 0.0f);
        float qik = max(qi_c[idx], 0.0f);

        float o3v;
        if (has_o3) {
            o3v = max(o3_vmr_c[idx], 0.0f);
        } else {
            float ph = max(pk * 0.01f, 1.0e-3f);
            o3v = o3_g1 * pow(ph, o3_g2) * exp(-ph / o3_g3) * 1.0e-6f;
        }
        float strat_fall = pow(min(pk / 8000.0f, 1.0f), 0.38f);
        float cfc12_fall = pow(min(pk / 8000.0f, 1.0f), 0.65f);
        float vmr[12];
        vmr[0] = 1.0f;
        vmr[1] = max(qvk * (28.9647f / 18.01528f), 1.0e-7f);
        vmr[2] = co2_vmr;
        vmr[3] = o3_lw_cpl ? o3v : 0.0f;
        vmr[4] = n2o_vmr * strat_fall;
        vmr[5] = co_vmr;
        vmr[6] = ch4_vmr * strat_fall;
        vmr[7] = o2_vmr;
        vmr[8] = n2_vmr;
        vmr[9] = 0.0f;
        vmr[10] = 0.0f;
        vmr[11] = cfc12_vmr * cfc12_fall;

        float t_pos = (tk - tr_0) / tr_d;
        int jt0_i = clamp(int(floor(t_pos)), 0, int(n_temp) - 2);
        uint jt0 = uint(jt0_i);
        uint jt1 = jt0 + 1u;
        float ft = clamp(t_pos - float(jt0_i), 0.0f, 1.0f);

        float ln_p = log(max(pk, 0.5f));
        float p_pos = (ln_p - pr_ln0) / pr_dln;
        bool is_upper = (pk <= pr_trop);
        uint tropo = is_upper ? 1u : 0u;
        uint jp0_km;
        float fp;
        if (is_upper) {
            int jp_u = clamp(int(floor(p_pos)), 12, int(n_press) - 2);
            jp0_km = uint(jp_u + 1);
            fp = clamp(p_pos - float(jp_u), 0.0f, 1.0f);
        } else {
            int jp_l = clamp(int(floor(p_pos)), 0, 11);
            jp0_km = uint(jp_l);
            fp = clamp(p_pos - float(jp_l), 0.0f, 1.0f);
        }
        uint jp1_km = jp0_km + 1u;

        uint s1 = is_upper ? s1_u : s1_l;
        uint s2 = is_upper ? s2_u : s2_l;
        bool has_key = (s1 > 0u) || (s2 > 0u);
        float v1 = vmr[s1];
        float v2 = vmr[s2];

        float vr1_0 = vmr_ref[(jt0 * 20u + s1) * 2u + tropo];
        float vr2_0 = vmr_ref[(jt0 * 20u + s2) * 2u + tropo];
        float vmix0 = v1 + (vr1_0 / max(vr2_0, 1.0e-30f)) * v2;
        float eta0 = (has_key && vmix0 > 1.0e-30f) ? (v1 / max(vmix0, 1.0e-30f)) : 0.0f;
        float es0 = clamp(eta0 * eta_max, 0.0f, eta_max - 1.0e-5f);
        uint je0_0 = uint(clamp(int(floor(es0)), 0, int(n_eta) - 2));
        float fe_0 = clamp(es0 - float(je0_0), 0.0f, 1.0f);
        float cmix0 = has_key ? (col_dry_e20 * vmix0) : 0.0f;

        float vr1_1 = vmr_ref[(jt1 * 20u + s1) * 2u + tropo];
        float vr2_1 = vmr_ref[(jt1 * 20u + s2) * 2u + tropo];
        float vmix1 = v1 + (vr1_1 / max(vr2_1, 1.0e-30f)) * v2;
        float eta1 = (has_key && vmix1 > 1.0e-30f) ? (v1 / max(vmix1, 1.0e-30f)) : 0.0f;
        float es1 = clamp(eta1 * eta_max, 0.0f, eta_max - 1.0e-5f);
        uint je0_1 = uint(clamp(int(floor(es1)), 0, int(n_eta) - 2));
        float fe_1 = clamp(es1 - float(je0_1), 0.0f, 1.0f);
        float cmix1 = has_key ? (col_dry_e20 * vmix1) : 0.0f;

        uint idx00 = jt0 * km_stride_t + jp0_km * km_stride_p + je0_0 * km_stride_e + g;
        uint idx01 = jt0 * km_stride_t + jp1_km * km_stride_p + je0_0 * km_stride_e + g;
        uint idx10 = jt1 * km_stride_t + jp0_km * km_stride_p + je0_1 * km_stride_e + g;
        uint idx11 = jt1 * km_stride_t + jp1_km * km_stride_p + je0_1 * km_stride_e + g;

        float k_t0 = (1.0f - fp) * ((1.0f - fe_0) * kmajor[idx00] + fe_0 * kmajor[idx00 + km_stride_e])
                   + fp          * ((1.0f - fe_0) * kmajor[idx01] + fe_0 * kmajor[idx01 + km_stride_e]);
        float k_t1 = (1.0f - fp) * ((1.0f - fe_1) * kmajor[idx10] + fe_1 * kmajor[idx10 + km_stride_e])
                   + fp          * ((1.0f - fe_1) * kmajor[idx11] + fe_1 * kmajor[idx11 + km_stride_e]);
        float tau_gas = max((1.0f - ft) * (k_t0 * cmix0) + ft * (k_t1 * cmix1), 0.0f);

        float pf0 = (1.0f - fp) * ((1.0f - fe_0) * plank_frac[idx00] + fe_0 * plank_frac[idx00 + km_stride_e])
                  + fp          * ((1.0f - fe_0) * plank_frac[idx01] + fe_0 * plank_frac[idx01 + km_stride_e]);
        float pf1 = (1.0f - fp) * ((1.0f - fe_1) * plank_frac[idx10] + fe_1 * plank_frac[idx10 + km_stride_e])
                  + fp          * ((1.0f - fe_1) * plank_frac[idx11] + fe_1 * plank_frac[idx11 + km_stride_e]);
        float pfrac = max((1.0f - ft) * pf0 + ft * pf1, 0.0f);
        if (n == N - 1u) {
            pfrac_bot = pfrac;
        }

        uint m0 = is_upper ? moff_u0 : moff_l0;
        uint m1 = is_upper ? moff_u1 : moff_l1;
        if (m0 < m1) {
            float dens_fac = (0.01f * pk) / max(tk, 100.0f);
            float inv_1ph2o = 1.0f / (1.0f + vmr[1]);
            for (uint me = m0; me < m1; ++me) {
                uint e4 = me * 4u;
                uint g_idx = uint(ment[e4 + 0u]);
                uint s_idx = uint(ment[e4 + 1u]);
                uint mflg  = uint(ment[e4 + 2u]);
                uint k_col = uint(ment[e4 + 3u]);

                float g_col = col_dry_e20 * vmr[g_idx];
                if ((mflg & 2u) != 0u) g_col *= dens_fac;
                if (s_idx > 0u) {
                    float vs = vmr[s_idx];
                    g_col *= ((mflg & 1u) != 0u) ? (1.0f - vs * inv_1ph2o) : (vs * inv_1ph2o);
                }
                uint mi0 = jt0 * mn_stride_t + je0_0 * mn_stride_e + k_col;
                uint mi1 = jt1 * mn_stride_t + je0_1 * mn_stride_e + k_col;
                float km0 = (1.0f - fe_0) * kminor_all[mi0] + fe_0 * kminor_all[mi0 + mn_stride_e];
                float km1 = (1.0f - fe_1) * kminor_all[mi1] + fe_1 * kminor_all[mi1 + mn_stride_e];
                tau_gas += max(((1.0f - ft) * km0 + ft * km1) * g_col, 0.0f);
            }
        }

        float tau_cld = 0.0f;
        if (qck > 0.0f) {
            float rel = has_re_l3d ? clamp(re_liq_c[idx], 2.5f, 40.0f) : clamp(re_l_sc, 2.5f, 40.0f);
            float pos = clamp(rel - 2.5f, 0.0f, 18.9999f);
            uint j = uint(floor(pos));
            float f = pos - float(j);
            float kl = (1.0f - f) * kabs_liq_lw_b[j] + f * kabs_liq_lw_b[j + 1u];
            tau_cld += chi_lw * kl * (1000.0f * qck * dm_dry);
        }
        if (qik > 0.0f) {
            float rei = has_re_i3d ? clamp(re_ice_c[idx], 5.0f, 150.0f) : clamp(re_i_sc, 5.0f, 150.0f);
            float pos = clamp((2.0f * rei - 10.0f) * 0.1f, 0.0f, 16.9999f);
            uint j = uint(floor(pos));
            float f = pos - float(j);
            float ki = (1.0f - f) * kabs_ice_lw_b[j] + f * kabs_ice_lw_b[j + 1u];
            tau_cld += chi_lw * ki * (1000.0f * qik * dm_dry);
        }
        if (has_dust) {
            tau_cld += k_dust_b * (max(q_dust_c[idx], 0.0f) * dm_dry);
        }
        if (has_aero) {
            tau_cld += max(aero_lw_c[idx], 0.0f);
        }

        float dtau = clamp(diff_b * (tau_gas + tau_cld), 0.0f, 50.0f);
        float trans = exp(-dtau);
        float em_l = -esm_expm1(-dtau);

        float b_lev_bot = esm_totplnk(totplnk, b, max(temp_w[k * M + col], 100.0f), pi_val);
        float b_top_g = b_lev_prev * pfrac;
        float b_bot_g = b_lev_bot * pfrac;
        b_lev_prev = b_lev_bot;

        float w_lin = (dtau > 1.0e-3f)
            ? ((1.0f / max(dtau, 1.0e-3f)) - trans / max(em_l, 1.0e-6f))
            : (0.5f - dtau * (1.0f / 12.0f));
        float s_dn = em_l * ((1.0f - w_lin) * b_bot_g + w_lin * b_top_g);
        float s_up = em_l * ((1.0f - w_lin) * b_top_g + w_lin * b_bot_g);

        f_dn = f_dn * trans + s_dn;
        tr_arr[n] = trans;
        sup_arr[n] = s_up;

        float wsum = esm_warp_sum(f_dn);
        if (lane == 0u) sh_warp[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) {
            lw_dn_out[k * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float b_sfc_g = esm_totplnk(totplnk, b, ts_c, pi_val) * pfrac_bot;
    float f_up = emiss_sfc * b_sfc_g + (1.0f - emiss_sfc) * f_dn;
    {
        float wsum = esm_warp_sum(f_up);
        if (lane == 0u) sh_warp[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) {
            lw_up_out[col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int in = int(N) - 1; in >= 0; --in) {
        uint n = uint(in);
        f_up = f_up * tr_arr[n] + sup_arr[n];
        float wsum = esm_warp_sum(f_up);
        if (lane == 0u) sh_warp[warp] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) {
            lw_up_out[(N - n) * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    if (g < N) {
        uint idx = g * M + col;
        uint up_idx = (g + 1u) * M + col;
        float net_bot = lw_dn_out[idx] - lw_up_out[idx];
        float net_top = lw_dn_out[up_idx] - lw_up_out[up_idx];
        float dm_bu = max(rho_d_c[idx] * dz_c[g * dz_cols + dz_col], 1.0e-5f);
        q_lw_out[idx] = (net_top - net_bot) / (cp_d * dm_bu);
    }
}

// -------------------------------------------------------------------------
// 20b. Official HITRAN / MT_CKD 4.1 RRTMGP Shortwave (14 bands / 112 g-pts)
//      1 Threadgroup (128 threads; g=0..111 active) per column
// -------------------------------------------------------------------------
kernel void rad_rrtmgp_sw_grp(
    device const float* pres_c      [[buffer(0)]],
    device const float* temp_c      [[buffer(1)]],
    device const float* dz_c        [[buffer(2)]],
    device const float* rho_d_c     [[buffer(3)]],
    device const float* qv_c        [[buffer(4)]],
    device const float* qc_c        [[buffer(5)]],
    device const float* qi_c        [[buffer(6)]],
    device const float* o3_vmr_c    [[buffer(7)]],
    device const float* q_dust_c    [[buffer(8)]],
    device const float* re_liq_c    [[buffer(9)]],
    device const float* re_ice_c    [[buffer(10)]],
    device const float* aero_tau_sw [[buffer(11)]],
    device const float* aero_sct_sw [[buffer(12)]],
    device const float* aero_asy_sw [[buffer(13)]],
    device const float* sfc_in      [[buffer(14)]],
    device float* sw_up_out         [[buffer(15)]],
    device float* sw_dn_out         [[buffer(16)]],
    device float* q_sw_out          [[buffer(17)]],
    device float* sfc_out           [[buffer(18)]],
    device const float* kmajor      [[buffer(19)]],
    device const float* kminor_all  [[buffer(20)]],
    device const float* rayl_all    [[buffer(21)]],
    device const float* tbl_f       [[buffer(22)]],
    device const int* tbl_i         [[buffer(23)]],
    constant ulong4& u_p0           [[buffer(24)]], // [N, M, dz_cols, flags]
    constant ulong4& u_p1           [[buffer(25)]], // [n_temp, n_press, n_eta, n_contrib_tot]
    constant float4& f_p0           [[buffer(26)]], // [co2_vmr, ch4_vmr, n2o_vmr, o2_vmr]
    constant float4& f_p1           [[buffer(27)]], // [re_l_sc, re_i_sc, co_vmr, n2_vmr]
    constant float4& f_p2           [[buffer(28)]], // [chi_sw, 0, 0, 0]
    uint g                          [[thread_position_in_threadgroup]],
    uint col                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint N = uint(u_p0.x);
    uint M = uint(u_p0.y);
    uint dz_cols = uint(u_p0.z);
    uint flags = uint(u_p0.w);
    if (col >= M || N == 0u || N > RAD_MAX_NZ) return;

    float mu0_in    = sfc_in[5u * M + col];
    float s_toa_col = sfc_in[6u * M + col];
    if (mu0_in <= 1.0e-4f || s_toa_col <= 1.0e-4f) {
        if (g <= N) {
            sw_up_out[g * M + col] = 0.0f;
            sw_dn_out[g * M + col] = 0.0f;
        }
        if (g < N) {
            q_sw_out[g * M + col] = 0.0f;
        }
        if (g < 5u) {
            sfc_out[g * M + col] = 0.0f;
        }
        return;
    }

    uint n_temp = uint(u_p1.x);
    uint n_press = uint(u_p1.y);
    uint n_eta = uint(u_p1.z);
    uint n_ctot = uint(u_p1.w);
    uint n_p1 = n_press + 1u;

    bool has_dust   = (flags & 1u) != 0u;
    bool has_o3     = (flags & 2u) != 0u;
    bool has_re_l3d = (flags & 8u) != 0u;
    bool has_re_i3d = (flags & 16u) != 0u;
    bool has_aero   = (flags & 32u) != 0u;
    uint dz_col = (dz_cols == 1u) ? 0u : col;

    float pr_ln0  = tbl_f[0];
    float pr_dln  = tbl_f[1];
    float pr_trop = tbl_f[2];
    float tr_0    = tbl_f[3];
    float tr_d    = tbl_f[4];
    float ref_p   = tbl_f[5];
    float ref_t   = tbl_f[6];
    float m_air_m = tbl_f[7];
    float cp_d    = tbl_f[8];
    float o3_g1   = tbl_f[9];
    float o3_g2   = tbl_f[10];
    float o3_g3   = tbl_f[11];
    float r_d     = tbl_f[13];
    float grav    = tbl_f[14];

    float co2_vmr = f_p0.x;
    float ch4_vmr = f_p0.y;
    float n2o_vmr = f_p0.z;
    float o2_vmr  = f_p0.w;
    float re_l_sc = f_p1.x;
    float re_i_sc = f_p1.y;
    float co_vmr    = f_p1.z;
    float n2_vmr    = f_p1.w;
    float chi_sw    = f_p2.x;

    float alb_vis_d = clamp(sfc_in[1u * M + col], 0.0f, 1.0f);
    float alb_nir_d = clamp(sfc_in[2u * M + col], 0.0f, 1.0f);
    float alb_vis_f = clamp(sfc_in[3u * M + col], 0.0f, 1.0f);
    float alb_nir_f = clamp(sfc_in[4u * M + col], 0.0f, 1.0f);

    uint warp = g >> 5u;
    threadgroup float sh_warp[4];

    float c_star[2 * RAD_MAX_NZ];
    float d_star[2 * RAD_MAX_NZ];
    float bg_a[RAD_MAX_NZ];
    float el_a[RAD_MAX_NZ];
    float att_a[RAD_MAX_NZ];
    float cp_a[RAD_MAX_NZ];
    float cm_a[RAD_MAX_NZ];

    float mu0_ts = max(mu0_in, 1.0e-4f);
    float mu0_safe = max(mu0_in, 1.0e-3f);
    float inv_mu0 = 1.0f / mu0_ts;
    float sqrt3 = 1.73205081f;

    bool active = (g < 112u);
    float vis_f = 0.0f;
    float par_f = 0.0f;
    float f_beam0 = 0.0f;
    float cp_c0 = 0.0f;

    if (active) {
        uint b = uint(tbl_i[g]); // 0..13
        vis_f = tbl_f[198u + n_temp * 40u + g];
        par_f = tbl_f[310u + n_temp * 40u + g];

        float solar_f = tbl_f[16u + g];
        float aero_sc = tbl_f[128u + b];
        float dust_ke = tbl_f[142u + b];
        float dust_ss = tbl_f[156u + b];
        device const float* vmr_ref = tbl_f + 198u;
        uint cld_sw_base = 422u + n_temp * 40u;
        device const float* ext_liq_sw_b = tbl_f + cld_sw_base + 0u    + b * 20u;
        device const float* ssa_liq_sw_b = tbl_f + cld_sw_base + 280u  + b * 20u;
        device const float* asy_liq_sw_b = tbl_f + cld_sw_base + 560u  + b * 20u;
        device const float* ext_ice_sw_b = tbl_f + cld_sw_base + 840u  + b * 18u;
        device const float* ssa_ice_sw_b = tbl_f + cld_sw_base + 1092u + b * 18u;
        device const float* asy_ice_sw_b = tbl_f + cld_sw_base + 1344u + b * 18u;

        uint ks_base = 336u + b * 4u;
        uint s1_l = uint(tbl_i[ks_base + 0u]);
        uint s2_l = uint(tbl_i[ks_base + 1u]);
        uint s1_u = uint(tbl_i[ks_base + 2u]);
        uint s2_u = uint(tbl_i[ks_base + 3u]);

        uint moff_l0 = uint(tbl_i[392u + g]);
        uint moff_l1 = uint(tbl_i[392u + g + 1u]);
        uint moff_u0 = uint(tbl_i[505u + g]);
        uint moff_u1 = uint(tbl_i[505u + g + 1u]);
        device const int* ment = tbl_i + 618u;

        f_beam0 = s_toa_col * solar_f;
        float r_dir = vis_f * alb_vis_d + (1.0f - vis_f) * alb_nir_d;
        float r_sfc = vis_f * alb_vis_f + (1.0f - vis_f) * alb_nir_f;

        uint km_stride_e = 112u;
        uint km_stride_p = n_eta * 112u;
        uint km_stride_t = n_p1 * km_stride_p;
        uint mn_stride_e = n_ctot;
        uint mn_stride_t = n_eta * n_ctot;
        uint ry_stride_e = 112u;
        uint ry_stride_t = n_eta * 112u;
        uint ry_half = n_temp * ry_stride_t;
        float eta_max = float(n_eta - 1u);

        float tau_cum = 0.0f;
        float att_prev = 1.0f;
        float e1_p = 0.0f, e2_p = 0.0f, e3_p = 0.0f, e4_p = 0.0f;
        float cp_t_p = 0.0f, cm_t_p = 0.0f;

        // Pass n_it == -1 evaluates overhead O3/O2 attenuation above top interface; n_it >= 0 steps layer by layer
        for (int n_it = -1; n_it < int(N); ++n_it) {
            bool is_ovh = (n_it < 0);
            uint n = is_ovh ? 0u : uint(n_it);
            uint k = N - 1u - n;
            uint idx = k * M + col;

            float dzk = dz_c[k * dz_cols + dz_col];
            float tk = temp_c[idx];
            float pk = pres_c[idx];
            float dm_dry = max(rho_d_c[idx] * dzk, 1.0e-5f);
            float qvk = max(qv_c[idx], 0.0f);
            float qck = max(qc_c[idx], 0.0f);
            float qik = max(qi_c[idx], 0.0f);

            float o3v;
            if (has_o3) {
                o3v = max(o3_vmr_c[idx], 0.0f);
            } else {
                float ph = max(pk * 0.01f, 1.0e-3f);
                o3v = o3_g1 * pow(ph, o3_g2) * exp(-ph / o3_g3) * 1.0e-6f;
            }
            if (is_ovh) {
                float p_top_w = max(sfc_in[8u * M + col], 0.0f);
                pk = max(0.5f * p_top_w, 0.5f);
                dm_dry = max(p_top_w / grav, 0.0f);
                float p_top_hpa = max(p_top_w * 0.01f, 0.0f);
                float o3_corr = 1.0f + min(p_top_hpa / (o3_g3 * (o3_g2 + 2.0f)), 0.8f);
                o3v *= o3_corr / (o3_g2 + 1.0f);
            }
            float col_dry_e20 = (dm_dry / m_air_m) * 1.0e-24f;
            float strat_fall = pow(min(pk / 8000.0f, 1.0f), 0.38f);
            float vmr[9];
            vmr[0] = 1.0f;
            vmr[1] = max(qvk * (28.9647f / 18.01528f), 1.0e-7f);
            vmr[2] = co2_vmr;
            vmr[3] = o3v;
            vmr[4] = n2o_vmr * strat_fall;
            vmr[5] = co_vmr;
            vmr[6] = ch4_vmr * strat_fall;
            vmr[7] = o2_vmr;
            vmr[8] = n2_vmr;

            float t_pos = (tk - tr_0) / tr_d;
            int jt0_i = clamp(int(floor(t_pos)), 0, int(n_temp) - 2);
            uint jt0 = uint(jt0_i);
            uint jt1 = jt0 + 1u;
            float ft = clamp(t_pos - float(jt0_i), 0.0f, 1.0f);

            float ln_p = log(max(pk, 0.5f));
            float p_pos = (ln_p - pr_ln0) / pr_dln;
            bool is_upper = (pk <= pr_trop);
            uint tropo = is_upper ? 1u : 0u;
            uint jp0_km;
            float fp;
            if (is_upper) {
                int jp_u = clamp(int(floor(p_pos)), 12, int(n_press) - 2);
                jp0_km = uint(jp_u + 1);
                fp = clamp(p_pos - float(jp_u), 0.0f, 1.0f);
            } else {
                int jp_l = clamp(int(floor(p_pos)), 0, 11);
                jp0_km = uint(jp_l);
                fp = clamp(p_pos - float(jp_l), 0.0f, 1.0f);
            }
            uint jp1_km = jp0_km + 1u;

            uint s1 = is_upper ? s1_u : s1_l;
            uint s2 = is_upper ? s2_u : s2_l;
            bool has_key = (s1 > 0u) || (s2 > 0u);
            float v1 = vmr[s1];
            float v2 = vmr[s2];

            float vr1_0 = vmr_ref[(jt0 * 20u + s1) * 2u + tropo];
            float vr2_0 = vmr_ref[(jt0 * 20u + s2) * 2u + tropo];
            float vmix0 = v1 + (vr1_0 / max(vr2_0, 1.0e-30f)) * v2;
            float eta0 = (has_key && vmix0 > 1.0e-30f) ? (v1 / max(vmix0, 1.0e-30f)) : 0.0f;
            float es0 = clamp(eta0 * eta_max, 0.0f, eta_max - 1.0e-5f);
            uint je0_0 = uint(clamp(int(floor(es0)), 0, int(n_eta) - 2));
            float fe_0 = clamp(es0 - float(je0_0), 0.0f, 1.0f);
            float cmix0 = has_key ? (col_dry_e20 * vmix0) : 0.0f;

            float vr1_1 = vmr_ref[(jt1 * 20u + s1) * 2u + tropo];
            float vr2_1 = vmr_ref[(jt1 * 20u + s2) * 2u + tropo];
            float vmix1 = v1 + (vr1_1 / max(vr2_1, 1.0e-30f)) * v2;
            float eta1 = (has_key && vmix1 > 1.0e-30f) ? (v1 / max(vmix1, 1.0e-30f)) : 0.0f;
            float es1 = clamp(eta1 * eta_max, 0.0f, eta_max - 1.0e-5f);
            uint je0_1 = uint(clamp(int(floor(es1)), 0, int(n_eta) - 2));
            float fe_1 = clamp(es1 - float(je0_1), 0.0f, 1.0f);
            float cmix1 = has_key ? (col_dry_e20 * vmix1) : 0.0f;

            uint idx00 = jt0 * km_stride_t + jp0_km * km_stride_p + je0_0 * km_stride_e + g;
            uint idx01 = jt0 * km_stride_t + jp1_km * km_stride_p + je0_0 * km_stride_e + g;
            uint idx10 = jt1 * km_stride_t + jp0_km * km_stride_p + je0_1 * km_stride_e + g;
            uint idx11 = jt1 * km_stride_t + jp1_km * km_stride_p + je0_1 * km_stride_e + g;

            float k_t0 = (1.0f - fp) * ((1.0f - fe_0) * kmajor[idx00] + fe_0 * kmajor[idx00 + km_stride_e])
                       + fp          * ((1.0f - fe_0) * kmajor[idx01] + fe_0 * kmajor[idx01 + km_stride_e]);
            float k_t1 = (1.0f - fp) * ((1.0f - fe_1) * kmajor[idx10] + fe_1 * kmajor[idx10 + km_stride_e])
                       + fp          * ((1.0f - fe_1) * kmajor[idx11] + fe_1 * kmajor[idx11 + km_stride_e]);
            float tau_gas = max((1.0f - ft) * (k_t0 * cmix0) + ft * (k_t1 * cmix1), 0.0f);

            uint m0 = is_upper ? moff_u0 : moff_l0;
            uint m1 = is_upper ? moff_u1 : moff_l1;
            if (m0 < m1) {
                float dens_fac = (0.01f * pk) / max(tk, 100.0f);
                float inv_1ph2o = 1.0f / (1.0f + vmr[1]);
                for (uint me = m0; me < m1; ++me) {
                    uint e4 = me * 4u;
                    uint g_idx = uint(ment[e4 + 0u]);
                    uint s_idx = uint(ment[e4 + 1u]);
                    uint mflg  = uint(ment[e4 + 2u]);
                    uint k_col = uint(ment[e4 + 3u]);

                    float g_col = col_dry_e20 * vmr[g_idx];
                    if ((mflg & 2u) != 0u) g_col *= dens_fac;
                    if (s_idx > 0u) {
                        float vs = vmr[s_idx];
                        g_col *= ((mflg & 1u) != 0u) ? (1.0f - vs * inv_1ph2o) : (vs * inv_1ph2o);
                    }
                    uint mi0 = jt0 * mn_stride_t + je0_0 * mn_stride_e + k_col;
                    uint mi1 = jt1 * mn_stride_t + je0_1 * mn_stride_e + k_col;
                    float km0 = (1.0f - fe_0) * kminor_all[mi0] + fe_0 * kminor_all[mi0 + mn_stride_e];
                    float km1 = (1.0f - fe_1) * kminor_all[mi1] + fe_1 * kminor_all[mi1 + mn_stride_e];
                    tau_gas += max(((1.0f - ft) * km0 + ft * km1) * g_col, 0.0f);
                }
            }

            if (is_ovh) {
                f_beam0 *= exp(-min(tau_gas / mu0_safe, 40.0f));
                continue;
            }

            uint r_off = is_upper ? ry_half : 0u;
            uint ri0 = r_off + jt0 * ry_stride_t + je0_0 * ry_stride_e + g;
            uint ri1 = r_off + jt1 * ry_stride_t + je0_1 * ry_stride_e + g;
            float r0 = (1.0f - fe_0) * rayl_all[ri0] + fe_0 * rayl_all[ri0 + ry_stride_e];
            float r1 = (1.0f - fe_1) * rayl_all[ri1] + fe_1 * rayl_all[ri1 + ry_stride_e];
            float tau_rayl = max(((1.0f - ft) * r0 + ft * r1) * col_dry_e20 * (1.0f + vmr[1]), 0.0f);

            float tau_ext = 0.0f;
            float scat_ext = 0.0f;
            float asym_ext = 0.0f;
            if (qck > 0.0f) {
                float rel = has_re_l3d ? clamp(re_liq_c[idx], 2.5f, 40.0f) : clamp(re_l_sc, 2.5f, 40.0f);
                float pos = clamp(rel - 2.5f, 0.0f, 18.9999f);
                uint j = uint(floor(pos));
                float f = pos - float(j);
                float el = (1.0f - f) * ext_liq_sw_b[j] + f * ext_liq_sw_b[j + 1u];
                float sl = (1.0f - f) * ssa_liq_sw_b[j] + f * ssa_liq_sw_b[j + 1u];
                float gl = (1.0f - f) * asy_liq_sw_b[j] + f * asy_liq_sw_b[j + 1u];
                float tl = chi_sw * (1000.0f * qck * dm_dry) * el;
                tau_ext += tl;
                scat_ext += tl * sl;
                asym_ext += tl * sl * gl;
            }
            if (qik > 0.0f) {
                float rei = has_re_i3d ? clamp(re_ice_c[idx], 5.0f, 150.0f) : clamp(re_i_sc, 5.0f, 150.0f);
                float pos = clamp((2.0f * rei - 10.0f) * 0.1f, 0.0f, 16.9999f);
                uint j = uint(floor(pos));
                float f = pos - float(j);
                float ei = (1.0f - f) * ext_ice_sw_b[j] + f * ext_ice_sw_b[j + 1u];
                float si = (1.0f - f) * ssa_ice_sw_b[j] + f * ssa_ice_sw_b[j + 1u];
                float gi = (1.0f - f) * asy_ice_sw_b[j] + f * asy_ice_sw_b[j + 1u];
                float ti = chi_sw * (1000.0f * qik * dm_dry) * ei;
                tau_ext += ti;
                scat_ext += ti * si;
                asym_ext += ti * si * gi;
            }
            if (has_dust) {
                float qdk = max(q_dust_c[idx], 0.0f);
                if (qdk > 0.0f) {
                    float td = dust_ke * (qdk * dm_dry);
                    tau_ext += td;
                    scat_ext += td * dust_ss;
                    asym_ext += td * dust_ss * 0.72f;
                }
            }
            if (has_aero) {
                tau_ext  += aero_sc * max(aero_tau_sw[idx], 0.0f);
                scat_ext += aero_sc * max(aero_sct_sw[idx], 0.0f);
                asym_ext += aero_sc * aero_asy_sw[idx];
            }

            float tau_lay = tau_gas + tau_rayl + tau_ext;
            float scat_lay = tau_rayl + scat_ext;
            float w0 = clamp(scat_lay / max(tau_lay, 1.0e-8f), 0.0f, 0.999999f);
            float g0 = clamp(asym_ext / max(scat_lay, 1.0e-8f), -0.95f, 0.95f);

            float f_del = g0 * g0;
            float denom_del = max(1.0f - w0 * f_del, 1.0e-7f);
            float tau = max(tau_lay * (1.0f - w0 * f_del), 1.0e-7f);
            float w = clamp((w0 * (1.0f - f_del)) / denom_del, 0.0f, 0.999999f);
            float gg = (g0 - f_del) / max(1.0f - f_del, 1.0e-7f);

            float gamma1 = 0.5f * sqrt3 * (2.0f - w * (1.0f + gg));
            float gamma2 = 0.5f * sqrt3 * w * (1.0f - gg);
            float gamma3 = 0.5f * (1.0f - sqrt3 * gg * mu0_ts);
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
            if (n == 0u) cp_c0 = cp_c;

            float exp_lt = exp(-min(lam * tau, 50.0f));
            float e1 = 1.0f + big_gamma * exp_lt;
            float e2 = 1.0f - big_gamma * exp_lt;
            float e3 = big_gamma + exp_lt;
            float e4 = big_gamma - exp_lt;

            bg_a[n]  = big_gamma;
            el_a[n]  = exp_lt;
            att_a[n] = att_bot;
            cp_a[n]  = cp_t;
            cm_a[n]  = cm_t;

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

        {
            uint r_last = 2u * N - 1u;
            float direct_sfc = mu0_ts * f_beam0 * att_prev;
            float Al = e1_p - r_sfc * e3_p;
            float Bl = e2_p - r_sfc * e4_p;
            float El = r_dir * direct_sfc - cp_t_p + r_sfc * cm_t_p;
            float inv_l = 1.0f / (Bl - Al * c_star[r_last - 1u]);
            d_star[r_last] = (El - Al * d_star[r_last - 1u]) * inv_l;
        }
    }

    float y_next = 0.0f;
    float s1_dir_g = 0.0f, s1_dif_g = 0.0f, s2_dir_g = 0.0f, s2_dif_g = 0.0f, par_g = 0.0f;
    float toa_up_g = 0.0f, toa_dn_g = 0.0f;

    for (int in = int(N) - 1; in >= 0; --in) {
        uint n = uint(in);
        float f_up_b = 0.0f;
        float f_dn_b = 0.0f;
        if (active) {
            float y2 = (n == N - 1u) ? d_star[2u * N - 1u] : (d_star[2u * n + 1u] - c_star[2u * n + 1u] * y_next);
            float y1 = d_star[2u * n] - c_star[2u * n] * y2;
            y_next = y1;

            float G = bg_a[n];
            float E = el_a[n];
            float att_b = att_a[n];
            float e1 = 1.0f + G * E;
            float e2 = 1.0f - G * E;
            float e3 = G + E;
            float e4 = G - E;

            float f_dir = mu0_ts * f_beam0 * att_b;
            f_up_b = max(y1 * e1 + y2 * e2 + cp_a[n], 0.0f);
            f_dn_b = max(y1 * e3 + y2 * e4 + cm_a[n] + f_dir, 0.0f);

            if (n == N - 1u) {
                float sd = max(f_dir, 0.0f);
                float sf_d = max(f_dn_b - sd, 0.0f);
                s1_dir_g = vis_f * sd;
                s1_dif_g = vis_f * sf_d;
                s2_dir_g = (1.0f - vis_f) * sd;
                s2_dif_g = (1.0f - vis_f) * sf_d;
                par_g = par_f * (sd + sf_d);
            }
            if (n == 0u) {
                toa_up_g = max(y1 * e3 - y2 * e4 + cp_c0, 0.0f);
                toa_dn_g = mu0_ts * f_beam0;
            }
        }

        uint k_bot = N - 1u - n;
        float w_up = esm_warp_sum(f_up_b);
        if (lane == 0u) sh_warp[warp] = w_up;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sw_up_out[k_bot * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w_dn = esm_warp_sum(f_dn_b);
        if (lane == 0u) sh_warp[warp] = w_dn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sw_dn_out[k_bot * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        float w = esm_warp_sum(toa_up_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sw_up_out[N * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w = esm_warp_sum(toa_dn_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sw_dn_out[N * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w = esm_warp_sum(s1_dir_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sfc_out[0u * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w = esm_warp_sum(s1_dif_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sfc_out[1u * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w = esm_warp_sum(s2_dir_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sfc_out[2u * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w = esm_warp_sum(s2_dif_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sfc_out[3u * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w = esm_warp_sum(par_g);
        if (lane == 0u) sh_warp[warp] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0u) sfc_out[4u * M + col] = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }

    if (g < N) {
        uint idx = g * M + col;
        uint up_idx = (g + 1u) * M + col;
        float net_bot = sw_dn_out[idx] - sw_up_out[idx];
        float net_top = sw_dn_out[up_idx] - sw_up_out[up_idx];
        float dm_bu = max(rho_d_c[idx] * dz_c[g * dz_cols + dz_col], 1.0e-5f);
        q_sw_out[idx] = (net_top - net_bot) / (cp_d * dm_bu);
    }
}

// -------------------------------------------------------------------------
// 20c. MSTRN11-Class 29-Band (111 g-point) CKD-HD with Chou LW Scattering
//      & 5-Species Aerosol Optics (1 thread per column)
// -------------------------------------------------------------------------
kernel void rad_ckd_hd_col(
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
    device const float* aero_tau_sw  [[buffer(13)]],
    device const float* aero_sct_sw  [[buffer(14)]],
    device const float* aero_asy_sw  [[buffer(15)]],
    device const float* aero_tau_lw  [[buffer(16)]],
    device const float* sfc_in       [[buffer(17)]],
    device float* sw_up_out          [[buffer(18)]],
    device float* sw_dn_out          [[buffer(19)]],
    device float* lw_up_out          [[buffer(20)]],
    device float* lw_dn_out          [[buffer(21)]],
    device float* q_rad_3d           [[buffer(22)]],
    device float* sfc_out            [[buffer(23)]],
    device const float* tbl          [[buffer(24)]],
    constant ulong4& u_p             [[buffer(25)]], // [N, M, dz_cols, flags]
    constant float4& f_p0            [[buffer(26)]], // [co2_ppmv, ch4_ppmv, n2o_ppmv, chi_sw]
    constant float4& f_p1            [[buffer(27)]], // [re_l_sc, re_i_sc, 0, 0]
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
    bool has_aero   = (flags & 32u) != 0u;
    uint dz_col = (dz_cols == 1u) ? 0u : col;

    float STEFAN_B   = tbl[1602];
    float O3_G1      = tbl[1603];
    float O3_G2      = tbl[1604];
    float O3_G3      = tbl[1605];
    float CP_D       = tbl[1606];
    float EPS_WATER  = tbl[1608];
    float P_REF      = tbl[1609];
    float GRAVITY    = tbl[1610];
    float O2_VMR     = tbl[1611];
    float C2_PLANCK  = tbl[1612];
    float LW_DIFF    = tbl[1613];
    float SW1_PAR_F  = tbl[1614];
    float R_CO2      = tbl[1615];
    float R_O3       = tbl[1616];
    float R_CH4      = tbl[1617];
    float R_N2O      = tbl[1618];
    float R_O2       = tbl[1619];

    float co2_mass_f = max(f_p0.x, 0.0f) * 1.0e-6f * R_CO2;
    float ch4_mass_f = max(f_p0.y, 0.0f) * 1.0e-6f * R_CH4;
    float n2o_mass_f = max(f_p0.z, 0.0f) * 1.0e-6f * R_N2O;
    float o2_mass_f  = O2_VMR * R_O2;
    float chi_sw     = f_p0.w;
    float re_l_sc    = clamp(f_p1.x, 3.0f, 40.0f);
    float re_i_sc    = clamp(f_p1.y, 10.0f, 150.0f);
    float chi_lw     = (f_p1.z > 0.0f) ? f_p1.z : 1.0f;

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

    for (uint k = 0u; k <= N; ++k) {
        sw_up_out[k * M + col] = 0.0f;
        sw_dn_out[k * M + col] = 0.0f;
    }
    float s_vis_dir = 0.0f, s_vis_dif = 0.0f;
    float s_nir_dir = 0.0f, s_nir_dif = 0.0f;
    float s_par_wm2 = 0.0f;

    // A. Shortwave 39-g-point Delta-Quadrature Two-Stream with 5-species aerosols
    if ((mu0_in > 1.0e-4f) && (s_toa_col > 1.0e-4f)) {
        float mu0_safe = max(mu0_in, 1.0e-3f);
        float mu0_ts = max(mu0_in, 1.0e-4f);
        float inv_mu0 = 1.0f / mu0_ts;
        float sqrt3 = 1.73205081f;

        uint k_top = N - 1u;
        float p_top_w = pres_w[N * M + col];
        float o3_top;
        if (has_o3) {
            o3_top = max(o3_vmr_c[k_top * M + col], 0.0f);
        } else {
            float ph_top = max(pres_c[k_top * M + col] * 0.01f, 1.0e-3f);
            o3_top = O3_G1 * pow(ph_top, O3_G2) * exp(-ph_top / O3_G3) * 1.0e-6f;
        }
        float p_top_hpa = max(p_top_w * 0.01f, 0.0f);
        float o3_corr = 1.0f + min(p_top_hpa / (O3_G3 * (O3_G2 + 2.0f)), 0.8f);
        float u_o3_above = (o3_top * R_O3 * (p_top_w / GRAVITY) * o3_corr) / (O3_G2 + 1.0f);

        uint nq1 = N * M;
        uint nq2 = 2u * N * M;

        for (uint g_idx = 0u; g_idx < 39u; ++g_idx) {
            uint goff = 1212u + 10u * g_idx;
            uint b = uint(tbl[goff] + 0.5f);
            float w_g = tbl[goff + 1u];
            float ko  = tbl[goff + 2u];
            float kh  = tbl[goff + 3u];
            float gh  = tbl[goff + 4u];
            float kc  = tbl[goff + 5u];
            float gc  = tbl[goff + 6u];
            float km  = tbl[goff + 7u];
            float gm  = tbl[goff + 8u];
            float ko2 = tbl[goff + 9u];

            float s_frac = tbl[1098u + b];
            float ray_t0 = tbl[1104u + b];
            bool is_vis  = (tbl[1110u + b] > 0.5f);
            float la = tbl[1116u + b], lb = tbl[1122u + b], lc = tbl[1128u + b];
            float ld = tbl[1134u + b], le = tbl[1140u + b], lf = tbl[1146u + b];
            float ia = tbl[1152u + b], ib = tbl[1158u + b], ic = tbl[1164u + b];
            float id = tbl[1170u + b], ie = tbl[1176u + b], i_f = tbl[1182u + b];
            float dk = tbl[1188u + b], ds = tbl[1194u + b], da = tbl[1200u + b];
            float asc = tbl[1206u + b];

            float f_beam0 = (w_g * s_frac) * s_toa_col;
            if (ko > 0.0f) {
                f_beam0 *= exp(-min(ko * u_o3_above / mu0_safe, 40.0f));
            }
            float r_dir = is_vis ? alb_vis_d : alb_nir_d;
            float r_sfc = is_vis ? alb_vis_f : alb_nir_f;

            float tau_cum = 0.0f;
            float att_prev = 1.0f;
            float e1_p = 0.0f, e2_p = 0.0f, e3_p = 0.0f, e4_p = 0.0f;
            float cp_t_p = 0.0f, cm_t_p = 0.0f;

            for (uint n = 0u; n < N; ++n) {
                uint k = N - 1u - n;
                uint idx = k * M + col;
                float pk = pres_c[idx];
                float dzk = dz_c[k * dz_cols + dz_col];
                float dm_dry = rho_d_c[idx] * dzk;
                float dp_frac = max(pres_w[k * M + col] - pres_w[(k + 1u) * M + col], 1.0f) / P_REF;

                float tau_lay = ray_t0 * dp_frac;
                float scat_lay = tau_lay;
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
                if (has_aero) {
                    tau_lay += asc * max(aero_tau_sw[idx], 0.0f);
                    scat_lay += asc * max(aero_sct_sw[idx], 0.0f);
                    asym_scat_lay += asc * aero_asy_sw[idx];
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
                    tau_lay += kh * pow(max((pk + 80.0f) / P_REF, 1.0e-4f), gh) * (max(qv_c[idx], 0.0f) * dm_dry);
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
                float gg = (g0 - f_del) / max(1.0f - f_del, 1.0e-7f);

                float gamma1 = 0.5f * sqrt3 * (2.0f - w * (1.0f + gg));
                float gamma2 = 0.5f * sqrt3 * w * (1.0f - gg);
                float gamma3 = 0.5f * (1.0f - sqrt3 * gg * mu0_ts);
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

    // B. Longwave 72-g-point with Chou (1999) LW Cloud Scattering & Aerosols
    for (uint k = 0u; k <= N; ++k) {
        lw_up_out[k * M + col] = 0.0f;
        lw_dn_out[k * M + col] = 0.0f;
    }

    if ((flags & 64u) == 0u) {
    float ts2 = ts_c * ts_c;
    float eb_sfc = STEFAN_B * (ts2 * ts2);
    float r_lw = 1.0f - emiss_sfc;

    for (uint b = 0u; b < 10u; ++b) {
        float nu1 = tbl[2u * b];
        float nu2 = tbl[2u * b + 1u];
        float c_self = tbl[20u + b];
        float c_for  = tbl[30u + b];
        float cla = tbl[40u + b], clb = tbl[50u + b];
        float cia = tbl[60u + b], cib = tbl[70u + b];
        float kd_lw = tbl[80u + b];

        float bsfc_b = rad_ckd_band_frac(nu1, nu2, ts_c, C2_PLANCK) * eb_sfc;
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
                tb += kd_lw * (max(q_dust_c[idx], 0.0f) * dm_dry);
            }
            if (has_aero) {
                tb += max(aero_tau_lw[idx], 0.0f);
            }
            d_star[RAD_MAX_NZ + n] = tb;
        }

        uint g0_b = uint(tbl[1620u + b]);
        uint g1_b = uint(tbl[1620u + b + 1u]);
        for (uint g_idx = g0_b; g_idx < g1_b; ++g_idx) {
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
            float fb0 = q_rad_3d[col];
            for (uint n = 0u; n < N; ++n) {
                uint k = N - 1u - n;
                uint idx = k * M + col;
                float pk = pres_c[idx];
                float tk = temp_c[idx];
                float dzk = dz_c[k * dz_cols + dz_col];
                float dm_dry = rho_d_c[idx] * dzk;

                float tau = d_star[RAD_MAX_NZ + n];
                if (kh > 0.0f) {
                    tau += kh * pow(max((pk + 80.0f) / P_REF, 1.0e-4f), gh) * (max(qv_c[idx], 0.0f) * dm_dry);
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
                float trans = exp(-dtau);
                float em_l = -esm_expm1(-dtau);
                float w_lin = (dtau > 1.0e-3f)
                    ? ((1.0f / max(dtau, 1.0e-3f)) - trans / max(em_l, 1.0e-6f))
                    : (0.5f - dtau * (1.0f / 12.0f));
                float fb1 = q_rad_3d[(n + 1u) * M + col];
                float s_dn = em_l * ((1.0f - w_lin) * fb1 + w_lin * fb0);
                float s_up = em_l * ((1.0f - w_lin) * fb0 + w_lin * fb1);

                cur_dn = cur_dn * trans + s_dn;
                c_star[n] = trans;
                d_star[n] = s_up;
                lw_dn_out[k * M + col] += w_g * cur_dn;
                fb0 = fb1;
            }

            float cur_up = emiss_sfc * bsfc_b + r_lw * cur_dn;
            lw_up_out[col] += w_g * cur_up;
            for (int in = int(N) - 1; in >= 0; --in) {
                uint n = uint(in);
                cur_up = cur_up * c_star[n] + d_star[n];
                lw_up_out[(N - n) * M + col] += w_g * cur_up;
            }
        }
    }
    } // end do_lw

    // C. Bottom-up Radiative Heating Rates [3, nz, M]
    uint plane = N * M;
    uint plane2 = 2u * plane;
    float fnet_sw_prev = sw_dn_out[col] - sw_up_out[col];
    float fnet_lw_prev = lw_dn_out[col] - lw_up_out[col];
    for (uint k = 0u; k < N; ++k) {
        uint idx = k * M + col;
        uint up_idx = (k + 1u) * M + col;
        float fnet_sw_cur = sw_dn_out[up_idx] - sw_up_out[up_idx];
        float fnet_lw_cur = lw_dn_out[up_idx] - lw_up_out[up_idx];
        float dm_bu = max(rho_d_c[idx] * dz_c[k * dz_cols + dz_col], 1.0e-5f);
        float qsw = (fnet_sw_cur - fnet_sw_prev) / (CP_D * dm_bu);
        float qlw = (fnet_lw_cur - fnet_lw_prev) / (CP_D * dm_bu);
        q_rad_3d[idx] = qsw;
        q_rad_3d[plane + idx] = qlw;
        q_rad_3d[plane2 + idx] = qsw + qlw;
        fnet_sw_prev = fnet_sw_cur;
        fnet_lw_prev = fnet_lw_cur;
    }
}

// -------------------------------------------------------------------------
// 20d. Single-Pass Top-Down Fused 6-Class 2-Moment Cloud Microphysics
//      (Morrison 2005 / KK00 / Coupled 3-Species Implicit Sedimentation)
// -------------------------------------------------------------------------
inline void esm_qsat_mix(
    float T, float pres, float t_frz, float t_ice, float eps_w,
    thread float& qsat_out, thread float& dqsat_out
) {
    float t_liq = t_frz + 0.01f;
    float ew = 611.2f * exp(clamp(17.67f * (T - t_frz) / max(T - 29.65f, 20.0f), -30.0f, 15.0f));
    float ei = 611.2f * exp(clamp(21.8745584f * (T - t_frz) / max(T - 7.66f, 20.0f), -35.0f, 15.0f));
    float den_w = max(pres - ew, 0.05f * pres);
    float den_i = max(pres - ei, 0.05f * pres);
    float qsw = eps_w * ew / den_w;
    float qsi = eps_w * ei / den_i;
    float om = clamp((T - t_ice) / max(t_liq - t_ice, 1.0f), 0.0f, 1.0f);
    qsat_out = om * qsw + (1.0f - om) * qsi;
    float t_w = max(T, 160.0f);
    float t_i = max(T, 120.0f);
    float dew = ew * (17.67f * 243.50f) / ((t_w - t_frz + 243.50f) * (t_w - t_frz + 243.50f));
    float dei = ei * (21.8745584f * (t_frz - 7.66f)) / ((t_i - 7.66f) * (t_i - 7.66f));
    float dqsw = eps_w * pres * dew / (den_w * den_w);
    float dqsi = eps_w * pres * dei / (den_i * den_i);
    float dom = (T > t_ice && T < t_liq) ? (1.0f / max(t_liq - t_ice, 1.0f)) : 0.0f;
    dqsat_out = om * dqsw + (1.0f - om) * dqsi + dom * (qsw - qsi);
}

inline void esm_sat_adj(
    float t_li, float pres, float qn, float t_frz, float t_ice, float eps_w, float lv0, float ls0, float cpd,
    thread float& T_out, thread float& qv_out, thread float& qc_out, thread float& qi_out
) {
    float qsat0, dq0;
    esm_qsat_mix(t_li, pres, t_frz, t_ice, eps_w, qsat0, dq0);
    if (qn <= qsat0) {
        T_out = t_li;
        qv_out = qn;
        qc_out = 0.0f;
        qi_out = 0.0f;
        return;
    }
    float t_liq = t_frz + 0.01f;
    float T = t_li;
    float t_hi = t_li + (ls0 / cpd) * qn;
    for (int it = 0; it < 4; ++it) {
        float qsat, dqsat;
        esm_qsat_mix(T, pres, t_frz, t_ice, eps_w, qsat, dqsat);
        bool sat_it = qn > qsat;
        float qc_tmp = sat_it ? (qn - qsat) : 0.0f;
        float om = clamp((T - t_ice) / max(t_liq - t_ice, 1.0f), 0.0f, 1.0f);
        float leff = om * lv0 + (1.0f - om) * ls0;
        float res = T - t_li - (leff / cpd) * qc_tmp;
        float dl = (T > t_ice && T < t_liq) ? ((lv0 - ls0) / max(t_liq - t_ice, 1.0f)) : 0.0f;
        float df = sat_it ? max(1.0f + (leff / cpd) * dqsat - (dl / cpd) * qc_tmp, 1.0f) : 1.0f;
        T = clamp(T - clamp(res / df, -40.0f, 40.0f), t_li, t_hi);
    }
    float qsat_f, dqf;
    esm_qsat_mix(T, pres, t_frz, t_ice, eps_w, qsat_f, dqf);
    float qcond = max(qn - qsat_f, 0.0f);
    float om_f = clamp((T - t_ice) / max(t_liq - t_ice, 1.0f), 0.0f, 1.0f);
    T_out = T;
    qv_out = qn - qcond;
    qc_out = om_f * qcond;
    qi_out = (1.0f - om_f) * qcond;
}

inline void esm_sat_adj_subgrid(
    float t_li, float pres, float qn, float delta_rh, float t_frz, float t_ice, float eps_w, float lv0, float ls0, float cpd,
    bool liquid_only,
    thread float& T_out, thread float& qv_out, thread float& qc_out, thread float& qi_out
) {
    float t_liq = t_frz + 0.01f;
    float qsat0, dq0;
    if (liquid_only) {
        float ew0 = 611.2f * exp(clamp(17.67f * (t_li - t_frz) / max(t_li - 29.65f, 20.0f), -30.0f, 15.0f));
        qsat0 = eps_w * ew0 / max(pres - ew0, 0.05f * pres);
    } else {
        esm_qsat_mix(t_li, pres, t_frz, t_ice, eps_w, qsat0, dq0);
    }
    if (qn <= (1.0f - delta_rh) * qsat0) {
        T_out = t_li;
        qv_out = qn;
        qc_out = 0.0f;
        qi_out = 0.0f;
        return;
    }
    bool has_pdf = delta_rh > 1.0e-6f;
    float T = t_li;
    float t_hi = t_li + ((liquid_only ? lv0 : ls0) / cpd) * qn;
    for (int it = 0; it < 4; ++it) {
        float qsat, dqsat;
        if (liquid_only) {
            float ew = 611.2f * exp(clamp(17.67f * (T - t_frz) / max(T - 29.65f, 20.0f), -30.0f, 15.0f));
            float den_w = max(pres - ew, 0.05f * pres);
            qsat = eps_w * ew / den_w;
            float t_w = max(T, 160.0f);
            float dew = ew * (17.67f * 243.50f) / ((t_w - t_frz + 243.50f) * (t_w - t_frz + 243.50f));
            dqsat = eps_w * pres * dew / (den_w * den_w);
        } else {
            esm_qsat_mix(T, pres, t_frz, t_ice, eps_w, qsat, dqsat);
        }
        float s = qn - qsat;
        float q_cond = 0.0f;
        float dq_dqs = 0.0f;
        if (has_pdf) {
            float ds = max(delta_rh * qsat, 1.0e-12f);
            float u = s / ds;
            if (u <= -1.0f) {
                q_cond = 0.0f;
                dq_dqs = 0.0f;
            } else if (u <= 0.0f) {
                float a = 1.0f + u;
                float a2 = a * a;
                float a3 = a2 * a;
                q_cond = (ds / 6.0f) * a3;
                dq_dqs = (delta_rh / 6.0f) * a3 - 0.5f * a2 * (1.0f + delta_rh * u);
            } else if (u < 1.0f) {
                float b = 1.0f - u;
                float b2 = b * b;
                float b3 = b2 * b;
                q_cond = s + (ds / 6.0f) * b3;
                dq_dqs = -1.0f + (delta_rh / 6.0f) * b3 + 0.5f * b2 * (1.0f + delta_rh * u);
            } else {
                q_cond = s;
                dq_dqs = -1.0f;
            }
            q_cond = clamp(q_cond, 0.0f, qn);
        } else {
            q_cond = max(s, 0.0f);
            dq_dqs = (s > 0.0f) ? -1.0f : 0.0f;
        }
        float om = liquid_only ? 1.0f : clamp((T - t_ice) / max(t_liq - t_ice, 1.0f), 0.0f, 1.0f);
        float leff = om * lv0 + (1.0f - om) * ls0;
        float res = T - t_li - (leff / cpd) * q_cond;
        float dl = (!liquid_only && T > t_ice && T < t_liq) ? ((lv0 - ls0) / max(t_liq - t_ice, 1.0f)) : 0.0f;
        float df = max(1.0f - (leff / cpd) * dq_dqs * dqsat - (dl / cpd) * q_cond, 1.0f);
        T = clamp(T - clamp(res / df, -40.0f, 40.0f), t_li, t_hi);
    }
    float qsat_f, dqf;
    if (liquid_only) {
        float ewf = 611.2f * exp(clamp(17.67f * (T - t_frz) / max(T - 29.65f, 20.0f), -30.0f, 15.0f));
        qsat_f = eps_w * ewf / max(pres - ewf, 0.05f * pres);
    } else {
        esm_qsat_mix(T, pres, t_frz, t_ice, eps_w, qsat_f, dqf);
    }
    float s_f = qn - qsat_f;
    float qcond = 0.0f;
    if (has_pdf) {
        float ds_f = max(delta_rh * qsat_f, 1.0e-12f);
        float u_f = s_f / ds_f;
        if (u_f <= -1.0f) {
            qcond = 0.0f;
        } else if (u_f <= 0.0f) {
            float a = 1.0f + u_f;
            qcond = (ds_f / 6.0f) * a * a * a;
        } else if (u_f < 1.0f) {
            float b = 1.0f - u_f;
            qcond = s_f + (ds_f / 6.0f) * b * b * b;
        } else {
            qcond = s_f;
        }
        qcond = clamp(qcond, 0.0f, qn);
    } else {
        qcond = max(s_f, 0.0f);
    }
    float om_f = liquid_only ? 1.0f : clamp((T - t_ice) / max(t_liq - t_ice, 1.0f), 0.0f, 1.0f);
    T_out = T;
    qv_out = qn - qcond;
    qc_out = om_f * qcond;
    qi_out = (1.0f - om_f) * qcond;
}

kernel void microphysics_6class_col(
    device float* theta_m        [[buffer(0)]],
    device float* q_v            [[buffer(1)]],
    device float* q_c            [[buffer(2)]],
    device float* q_i            [[buffer(3)]],
    device float* q_r            [[buffer(4)]],
    device float* q_s            [[buffer(5)]],
    device float* q_g            [[buffer(6)]],
    device float* n_c            [[buffer(7)]],
    device float* n_i            [[buffer(8)]],
    device float* n_r            [[buffer(9)]],
    device float* n_s            [[buffer(10)]],
    device float* n_g            [[buffer(11)]],
    device const float* rho_d    [[buffer(12)]],
    device const float* dz_c     [[buffer(13)]],
    device const float* is_ocn_s [[buffer(14)]],
    device const float* u_sfc_s  [[buffer(15)]],
    device const float* q_dust_s [[buffer(16)]],
    device const float* ccn_a_s  [[buffer(17)]],
    device float* pr_out         [[buffer(18)]], // [2, M]: row 0 = rain, row 1 = snow+graupel+ice
    device const float* inp_bc_s [[buffer(19)]],
    constant ulong4& u_dim       [[buffer(20)]], // [nz, M, sub_per_cell, flags]
    constant float4& f_p0        [[buffer(21)]], // [dt, R_D, IMM_FREEZE_RATE, P_REF]
    constant float4& f_p1        [[buffer(22)]], // [RV_OVER_RD, T_FREEZE, L_F0, L_V0]
    constant float4& f_p2        [[buffer(23)]], // [CP_D, EPS_WATER, CCN_OCN, CCN_LND]
    constant float4& f_p3        [[buffer(24)]], // [CCN_DUST_SC, INP_DUST_ENH, KK00_AUTO, T_ICE_ALL]
    constant float4& f_p4        [[buffer(25)]], // [QI_AGGREG_THRESH, RATE_ICE_AGGREG, E_RC, E_SC]
    constant float4& f_p5        [[buffer(26)]], // [E_GC, VT_CLOUD_ICE, IMM_FREEZE_SLOPE, T00_PRECIP]
    constant float4& f_p6        [[buffer(27)]], // [vr_scale, vs_scale, vg_scale, SUBGRID_DRH]
    device const float* w_eff_s  [[buffer(28)]],
    constant float4& f_p7        [[buffer(29)]], // [KK00_AUTO_LES, F_SCALE_MP_IN, INP_MIN_HET, K_WBF_COEF]
    constant float4& f_p8        [[buffer(30)]], // [E_SI, E_GI, KK00_NC_EXP, 0]
    uint col                     [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint M  = uint(u_dim.y);
    uint sub_per_cell = uint(u_dim.z);
    uint flags = uint(u_dim.w);
    if (col >= M || nz == 0u) return;

    bool has_ocn  = (flags & 1u) != 0u;
    bool has_usfc = (flags & 2u) != 0u;
    bool has_dust = (flags & 4u) != 0u;
    bool has_ccn  = (flags & 8u) != 0u;
    bool dz_is_2d = (flags & 16u) != 0u;
    bool ccn_is_3d = (flags & 32u) != 0u;
    bool has_inp_bc = (flags & 64u) != 0u;
    bool has_weff = (flags & 128u) != 0u;
    bool want_qprod = (flags & 256u) != 0u;
    bool want_qevap = (flags & 512u) != 0u;

    uint dz_stride = dz_is_2d ? (M / max(sub_per_cell, 1u)) : 1u;
    uint dz_col    = dz_is_2d ? (col / max(sub_per_cell, 1u)) : 0u;

    float dt = f_p0.x;
    float R_D = f_p0.y;
    float IMM_FREEZE_RATE = (f_p0.z > 0.0f) ? f_p0.z : 2.0e-6f;
    float P_REF = f_p0.w;
    float RV_OVER_RD = f_p1.x;
    float T_FREEZE = f_p1.y;
    float L_F0 = f_p1.z;
    float L_V0 = f_p1.w;
    float CP_D = f_p2.x;
    float R_OVER_CV = R_D / max(CP_D - R_D, 1.0f);
    float EPS_W = f_p2.y;
    float CCN_OCN = f_p2.z;
    float CCN_LND = f_p2.w;
    float CCN_DUST = f_p3.x;
    float INP_DUST = f_p3.y;
    float KK00_AUTO = (f_p3.z > 0.0f) ? f_p3.z : 13500.0f;
    float KK00_AUTO_LES = (f_p7.x > 0.0f) ? f_p7.x : 900.0f;
    float F_SCALE_MP_IN = f_p7.y;
    float INP_MIN_HET   = (f_p7.z > 0.0f) ? f_p7.z : 3000.0f;
    float K_WBF_COEF    = (f_p7.w > 0.0f) ? f_p7.w : 2.2e-5f;
    float T_ICE_ALL = (f_p3.w > 100.0f) ? f_p3.w : 240.15f;
    float QI_AGG_TH = f_p4.x;
    float RATE_AGG  = f_p4.y;
    float E_RC_VAL  = f_p4.z;
    float E_SC_VAL  = f_p4.w;
    float E_GC_VAL  = f_p5.x;
    float E_SI_VAL  = f_p8.x;
    float E_GI_VAL  = f_p8.y;
    float KK00_NC_EXP = (f_p8.z < -0.01f) ? f_p8.z : -1.79f;
    float VI_SCALE  = max(f_p5.y / 0.35f, 0.20f);
    float E_TRIPLE  = 611.2f;
    float IMM_FREEZE_SLOPE = (f_p5.z > 0.0f) ? f_p5.z : 0.45f;
    float T00_PREC  = (f_p5.w > 100.0f) ? f_p5.w : 268.16f;
    float VR_SCALE  = (f_p6.x > 0.0f) ? f_p6.x : 1.0f;
    float VS_SCALE  = (f_p6.y > 0.0f) ? f_p6.y : 1.0f;
    float VG_SCALE  = (f_p6.z > 0.0f) ? f_p6.z : 1.0f;
    float SUBGRID_DRH = clamp(f_p6.w, 0.0f, 0.35f);
    float R_V = R_D / EPS_W;
    float L_S0 = L_V0 + L_F0;

    float is_ocn = has_ocn ? is_ocn_s[col] : 0.7f;
    float ccn_col_base = is_ocn * CCN_OCN + (1.0f - is_ocn) * CCN_LND;
    if (has_usfc) {
        ccn_col_base += is_ocn * 18.0f * clamp(u_sfc_s[col] / 10.0f, 0.0f, 2.5f);
    }
    if (has_ccn && !ccn_is_3d) {
        ccn_col_base = clamp(ccn_a_s[col] * 1.0e-6f, 0.0f, 5000.0f);
    }

    // Running top-down implicit upwind sedimentation fluxes (zero register arrays!)
    float fq_i = 0.0f, fn_i = 0.0f;
    float fq_r = 0.0f, fn_r = 0.0f;
    float fq_s = 0.0f, fn_s = 0.0f;
    float fq_g = 0.0f, fn_g = 0.0f;
    float th_li_above = 0.0f;
    float dz_above = 0.0f;
    float arg0 = max(R_D * rho_d[col] * theta_m[col] / P_REF, 1.0e-8f);
    float pi_ex0 = max(pow(arg0, R_OVER_CV), 0.005f);
    float qv0_mp = max(q_v[col], 0.0f);
    float qc0_mp = max(q_c[col], 0.0f);
    float qi0_mp = max(q_i[col], 0.0f);
    float qn0_mp = qv0_mp + qc0_mp + qi0_mp;
    float temp0_mp = pi_ex0 * (theta_m[col] / (1.0f + RV_OVER_RD * qv0_mp));
    float th_li0_mp = (temp0_mp - (L_V0 * qc0_mp + L_S0 * qi0_mp) / CP_D) / pi_ex0;
    float p0_mp = P_REF * arg0 * pi_ex0;
    float es0_mp = 611.2f * exp(clamp(17.67f * (temp0_mp - T_FREEZE) / max(temp0_mp - 29.65f, 20.0f), -30.0f, 15.0f));
    float qs0_mp = max(EPS_W * es0_mp / max(p0_mp - es0_mp, 0.05f * p0_mp), 1.0e-7f);
    float rh0_mp = clamp((qv0_mp + qc0_mp + qi0_mp) / qs0_mp, 0.05f, 1.0f);
    float grad_pbl0_mp = 0.0055f;
    float w_coupled_mp = 1.0f;
    if (nz >= 2u) {
        uint idx1_mp = M + col;
        float arg1_mp = max(R_D * rho_d[idx1_mp] * theta_m[idx1_mp] / P_REF, 1.0e-8f);
        float pi_ex1_mp = max(pow(arg1_mp, R_OVER_CV), 0.005f);
        float qv1_mp = max(q_v[idx1_mp], 0.0f);
        float qc1_mp = max(q_c[idx1_mp], 0.0f);
        float qi1_mp = max(q_i[idx1_mp], 0.0f);
        float temp1_mp = pi_ex1_mp * (theta_m[idx1_mp] / (1.0f + RV_OVER_RD * qv1_mp));
        float th_li1_mp = (temp1_mp - (L_V0 * qc1_mp + L_S0 * qi1_mp) / CP_D) / pi_ex1_mp;
        float dz01_mp = max(0.5f * (dz_c[dz_col] + dz_c[dz_stride + dz_col]), 20.0f);
        float dth01_dz_mp = (th_li1_mp - th_li0_mp) / dz01_mp;
        grad_pbl0_mp = max(dth01_dz_mp, 0.0055f);
        w_coupled_mp = clamp((0.025f - dth01_dz_mp) / 0.015f, 0.0f, 1.0f);
    }
    float z_rem_mp = 0.0f;
    for (uint kp = 0u; kp < nz; ++kp) {
        z_rem_mp += dz_c[kp * dz_stride + dz_col];
    }
    float mft_num_mp = 0.0f, mft_den_mp = 0.0f;
    float th700_num_mp = 0.0f, th700_den_mp = 0.0f;
    float q700_num_mp = 0.0f;
    float t700_num_mp = 0.0f, z700_num_mp = 0.0f;
    float mft_pre_num = 0.0f, mft_pre_den = 0.0f;
    float th700_pre_num = 0.0f, th700_pre_den = 0.0f;
    float q700_pre_num = 0.0f, t700_pre_num = 0.0f, z700_pre_num = 0.0f;
    float cap_mp = 0.0f;
    float f_scale_mp = (F_SCALE_MP_IN > 0.0f) ? clamp(F_SCALE_MP_IN, 0.0f, 1.5f) : clamp(SUBGRID_DRH / 0.034f, 0.0f, 1.5f);

    for (int ik = int(nz) - 1; ik >= 0; --ik) {
        uint k = uint(ik);
        uint idx = k * M + col;

        float rd = rho_d[idx];
        float rd_safe = max(rd, 0.05f);
        float dzk = dz_c[k * dz_stride + dz_col];
        z_rem_mp -= dzk;
        float z_rel_k = z_rem_mp + 0.5f * dzk;
        float mk = max(rd * dzk, 1.0e-4f);

        float thm = theta_m[idx];
        float qv_in = max(q_v[idx], 0.0f);
        float qv = qv_in;
        float qc = max(q_c[idx], 0.0f);
        float qi = max(q_i[idx], 0.0f);
        float qr = max(q_r[idx], 0.0f);
        float qs = max(q_s[idx], 0.0f);
        float qg = max(q_g[idx], 0.0f);

        // Compressible EOS: diagnose_pressure_temperature
        float arg = max(R_D * rd * thm / P_REF, 1.0e-8f);
        float pi_ex = pow(arg, R_OVER_CV);
        float pres = P_REF * arg * pi_ex;
        float temp = pi_ex * (thm / (1.0f + RV_OVER_RD * qv_in));

        if (nz >= 3u && f_scale_mp > 0.0f && pi_ex <= 0.915f * pi_ex0 && pi_ex >= 0.815f * pi_ex0) {
            float qn_pre_k = qv_in + qc + qi;
            float t_li_pre_k = temp - (L_V0 * qc + L_S0 * qi) / CP_D;
            float th_li_pre_k = t_li_pre_k / max(pi_ex, 0.005f);
            if (pi_ex <= 0.905f * pi_ex0) {
                float ew_pre_k = 611.2f * exp(clamp(17.67f * (temp - T_FREEZE) / max(temp - 29.65f, 20.0f), -25.0f, 12.0f));
                float qsl_pre_k = clamp(EPS_W * ew_pre_k / max(pres - ew_pre_k, 0.05f * pres), 1.0e-9f, 0.5f);
                float rh_pre_k = clamp(qn_pre_k / max(qsl_pre_k, 1.0e-7f), 0.0f, 1.5f);
                mft_pre_num += mk * rh_pre_k;
                mft_pre_den += mk;
            }
            if (pi_ex >= 0.885f * pi_ex0) {
                th700_pre_num += mk * th_li_pre_k;
                q700_pre_num += mk * qn_pre_k;
                t700_pre_num += mk * t_li_pre_k;
                z700_pre_num += mk * z_rel_k;
                th700_pre_den += mk;
            }
        }

        // 1. Aerosol-aware droplet & ice activation (no double-counting when ARG00 CCN is active)
        float dust_fac = has_dust ? clamp(q_dust_s[idx] * 1.0e7f, 0.0f, 5.0f) : 0.0f;
        float ccn_cm3 = ccn_col_base;
        if (has_ccn) {
            float p_rat = clamp(pres * (1.0f / 101325.0f), 0.05f, 1.05f);
            float ccn_bg_cm3 = 0.65f * (is_ocn * 42.0f + (1.0f - is_ocn) * 105.0f) * pow(p_rat, 1.8f);
            if (has_dust) ccn_bg_cm3 += 0.35f * CCN_DUST * dust_fac;
            float ccn_in_cm3 = ccn_is_3d ? clamp(ccn_a_s[idx] * 1.0e-6f, 0.0f, 5000.0f) : ccn_col_base;
            ccn_cm3 = max(ccn_in_cm3, ccn_bg_cm3);
        } else if (!has_ccn && has_dust) {
            ccn_cm3 += CCN_DUST * dust_fac;
        }
        float w_mod = has_weff ? clamp(pow(clamp(w_eff_s[idx], 0.05f, 20.0f) / 0.4f, 0.25f), 0.5f, 2.0f) : 1.0f;
        float ccn_m3 = clamp(ccn_cm3 * w_mod * 1.0e6f, 1.5e7f, 6.0e8f);
        float inv_rd_safe = 1.0f / rd_safe;
        float nc_min = 5.0e6f * inv_rd_safe;
        float nc_max = 1.0e9f * inv_rd_safe;
        float ni_min = 1.0e2f * inv_rd_safe;
        float ni_max = 5.0e6f * inv_rd_safe;
        float nc_tgt = ccn_m3 * inv_rd_safe;
        float a_num_relax = -esm_expm1(-min(dt / 1040.0f, 10.0f));
        float nc_cur = 0.0f;
        if (qc > 1.0e-7f) {
            nc_cur = clamp((1.0f - a_num_relax) * max(n_c[idx], 0.0f) + a_num_relax * nc_tgt, nc_min, nc_max);
        }
        float inp_fac = 1.0f + (has_dust ? (INP_DUST * dust_fac) : 0.0f) + (has_inp_bc ? clamp(inp_bc_s[idx], 0.0f, 2.0f) : 0.0f);
        float t_sub = clamp(T_FREEZE - temp, 0.0f, 40.0f);
        float f_hom_k = 1.0f / (1.0f + exp(clamp((temp - 235.15f) / 3.0f, -20.0f, 20.0f)));
        float w_hom_k = has_weff ? clamp(w_eff_s[idx], 0.05f, 20.0f) : 0.35f;
        float f_w_hom_k = has_weff ? (1.0f / (1.0f + exp(clamp((0.65f - w_hom_k) / 0.20f, -20.0f, 20.0f)))) : 0.15f;
        float ni_hom_k = 3.0e4f * f_hom_k * f_w_hom_k * w_mod;
        float ni_het_k = clamp(5.0f * exp(0.304f * t_sub) * inp_fac, INP_MIN_HET, 5.0e5f);
        float ni_tgt = clamp((ni_het_k + ni_hom_k) * inv_rd_safe, ni_min, ni_max);
        float ni_cur = 0.0f;
        if (qi > 1.0e-8f) {
            ni_cur = clamp((1.0f - a_num_relax) * max(n_i[idx], 0.0f) + a_num_relax * ni_tgt, ni_min, ni_max);
        }
        float nr_cur = max(n_r[idx], 0.0f);
        float ns_cur = max(n_s[idx], 0.0f);
        float ng_cur = max(n_g[idx], 0.0f);

        // 2. Warm-rain KK00 autoconversion & accretion (Liu-Daum droplet radius threshold + weak-updraft stratiform guard)
        // AOBA Formulation Eq. (8.14f); Siebesma & Cuijpers (1995): accumulate cloud-to-precip conversion q_prod
        float dq_prod_k = 0.0f;
        if (qc > 1.0e-6f) {
            float nc_cm3 = clamp(nc_cur * rd * 1.0e-6f, 10.0f, 800.0f);
            float rv_um = 620.35f * pow(max(rd * qc, 1.0e-12f) / nc_cm3, 1.0f / 3.0f);
            float w_warm_sfc = clamp((temp0_mp - 284.15f) * (1.0f / 6.0f), 0.0f, 1.0f);
            float w_cold_sfc = clamp((284.15f - temp0_mp) * (1.0f / 6.0f), 0.0f, 1.0f);
            float w_warm_kk = max(
                clamp((temp - 274.15f) * (1.0f / 10.0f), 0.0f, 1.0f),
                0.70f * w_warm_sfc * clamp((temp - 258.15f) * (1.0f / 15.0f), 0.0f, 1.0f)
            );
            float w_cold_kk = w_cold_sfc * clamp((276.15f - temp) * (1.0f / 6.0f), 0.0f, 1.0f);
            // Liu & Daum (2004, JAS) droplet-radius collision threshold & Boutle et al. (2014) weak-updraft gate (overcast Sc PBL only)
            float w_pbl_k = clamp((pi_ex - 0.920f * pi_ex0) / (0.020f * pi_ex0), 0.0f, 1.0f);
            float w_sc_pbl = 0.0f;
            if (nz >= 3u && f_scale_mp > 0.0f && w_pbl_k > 0.0f && is_ocn > 0.0f && th700_pre_den > 1.0e-5f) {
                float w_dry_pre = (mft_pre_den > 1.0e-5f) ? clamp((0.58f - (mft_pre_num / max(mft_pre_den, 1.0e-6f))) / 0.24f, 0.0f, 1.0f) : 0.0f;
                float inv_d700_pre = 1.0f / max(th700_pre_den, 1.0e-6f);
                float lts_pre = (th700_pre_num * inv_d700_pre) - th_li0_mp;
                float t_700_pre = clamp(t700_pre_num * inv_d700_pre, 180.0f, 320.0f);
                float z_700_pre = z700_pre_num * inv_d700_pre;
                float t_0_pre = clamp(th_li0_mp * pi_ex0, 200.0f, 330.0f);
                float t_850_pre = 0.5f * (t_0_pre + t_700_pre);
                float p_850_pre = 0.85f * p0_mp;
                float es_850_pre = 611.2f * exp(clamp(17.67f * (t_850_pre - T_FREEZE) / max(t_850_pre - 29.65f, 20.0f), -25.0f, 12.0f));
                float qs_850_pre = clamp(EPS_W * es_850_pre / max(p_850_pre - es_850_pre, 100.0f), 1.0e-7f, 0.10f);
                float gamma_m_850_pre = (9.80665f / CP_D) * (1.0f - (1.0f + (L_V0 * qs_850_pre) / (R_D * t_850_pre)) / (1.0f + (EPS_W * L_V0 * L_V0 * qs_850_pre) / (CP_D * R_D * t_850_pre * t_850_pre)));
                float z_lcl_pre = 125.0f * clamp((t_0_pre * t_0_pre / 5420.0f) * (-log(rh0_mp)), 0.0f, 4000.0f);
                float q_700_pre = q700_pre_num * inv_d700_pre;
                float eis_pre = lts_pre - gamma_m_850_pre * max(z_700_pre - z_lcl_pre, 0.0f);
                float ectei_pre = eis_pre - 0.23f * (L_V0 / CP_D) * max(qn0_mp - q_700_pre, 0.0f);
                float w_ectei_pre = clamp((ectei_pre + 4.5f) * (1.0f / 5.2f), 0.0f, 1.0f)
                                  * clamp((eis_pre - 0.8f) * (1.0f / 2.4f), 0.0f, 1.0f)
                                  * clamp((t_0_pre - 267.15f) * (1.0f / 3.5f), 0.0f, 1.0f);
                float w_dry_sc_pre = w_dry_pre * sqrt(max(w_dry_pre, 0.0f));
                float w_sc_pre = is_ocn * f_scale_mp * w_dry_sc_pre * w_ectei_pre * w_coupled_mp;
                w_sc_pbl = clamp(w_sc_pre * w_pbl_k, 0.0f, 1.0f);
            }
            float r6_thr = (5.5f - 1.2f * w_warm_kk) + 3.5f * w_sc_pbl;
            float s_r6 = 1.0f + 0.2f * w_sc_pbl;
            float f_r6_min = 0.50f - 0.38f * w_sc_pbl;
            float f_r6_gate = f_r6_min + (1.0f - f_r6_min) / (1.0f + exp(clamp((r6_thr - rv_um) / s_r6, -20.0f, 20.0f)));
            float w0_up = 0.35f + 0.07f * w_sc_pbl;
            float f_up_min = 0.42f - 0.34f * w_sc_pbl;
            float w_val = has_weff ? clamp(w_eff_s[idx], 0.05f, 20.0f) : w0_up;
            float f_up_kk = has_weff ? (f_up_min + (1.0f - f_up_min) / (1.0f + exp(clamp((w0_up - w_val) / 0.15f, -20.0f, 20.0f)))) : (0.75f - 0.15f * w_sc_pbl);
            float kk_eff = KK00_AUTO_LES + (KK00_AUTO - KK00_AUTO_LES) * f_up_kk;
            // Scale-aware Khairoutdinov & Kogan (2000, Eq. 29) CDNC exponent (LES -1.79 -> entrainment-buffered CRM)
            float k_auto = kk_eff * f_r6_gate * pow(max(qc, 1.0e-9f), 1.47f) * (4.9906e-4f * pow(nc_cm3 * (1.0f / 70.0f), KK00_NC_EXP));
            float k_accr = (E_RC_VAL * 67.0f) * pow(qr, 1.15f) * pow(max(qc, 1.0e-9f), 0.15f);
            float dq_c2r = (-esm_expm1(-min((k_auto + k_accr) * dt, 10.0f))) * qc;
            float dq_auto_only = dq_c2r * (k_auto / max(k_auto + k_accr, 1.0e-12f));
            nc_cur *= clamp(1.0f - dq_c2r / max(qc, 1.0e-12f), 0.0f, 1.0f);
            qc -= dq_c2r;
            qr += dq_c2r;
            nr_cur += dq_auto_only / 2.5e-7f;
            dq_prod_k += dq_c2r;
        }

        // 3a. Ice crystal aggregation (q_i -> q_s) & snow/graupel accretion of cloud ice (AOBA Eq. 5.13c; Morrison et al., 2005; KR03 Eq. A29)
        float ice_temp_fac = exp(clamp(0.025f * (temp - T_FREEZE), -3.0f, 0.0f));
        float qi_agg_eff = max(QI_AGG_TH, 1.0e-6f);
        if (qi > qi_agg_eff) {
            float k_agg = RATE_AGG * ice_temp_fac;
            float dq_i2s = (-esm_expm1(-min(k_agg * dt, 5.0f))) * (qi - qi_agg_eff);
            ni_cur *= clamp(1.0f - dq_i2s / max(qi, 1.0e-12f), 0.0f, 1.0f);
            qi -= dq_i2s;
            qs += dq_i2s;
            ns_cur += dq_i2s / 4.0e-8f;
            dq_prod_k += dq_i2s;
        }
        if (temp < T_FREEZE && qi > 1.0e-8f && (qs + qg) > 1.0e-6f) {
            float k_ai_s = (E_SI_VAL * 1.0f) * ice_temp_fac * pow(max(qs, 0.0f), 0.80f);
            float k_ai_g = (E_GI_VAL * 1.2f) * ice_temp_fac * pow(max(qg, 0.0f), 0.80f);
            float k_ai_tot = k_ai_s + k_ai_g;
            float dq_ai = (-esm_expm1(-min(k_ai_tot * dt, 8.0f))) * qi;
            float dq_i2s_a = dq_ai * (k_ai_s / max(k_ai_tot, 1.0e-12f));
            float dq_i2g_a = dq_ai - dq_i2s_a;
            ni_cur *= clamp(1.0f - dq_ai / max(qi, 1.0e-12f), 0.0f, 1.0f);
            qi -= dq_ai;
            qs += dq_i2s_a;
            qg += dq_i2g_a;
            dq_prod_k += dq_ai;
        }

        // 3b. Riming onto snow/graupel -> graupel
        float dq_c2g = 0.0f;
        if (temp < T_FREEZE) {
            float qc_pre = qc;
            if (qc > 1.0e-5f && (qs + qg) > 1.0e-6f) {
                float k_rm = (E_SC_VAL * 1.0f) * pow(qs, 0.80f) + (E_GC_VAL * 1.2f) * pow(qg, 0.80f);
                dq_c2g = (-esm_expm1(-min(k_rm * dt, 8.0f))) * qc;
                nc_cur *= clamp(1.0f - dq_c2g / max(qc, 1.0e-12f), 0.0f, 1.0f);
                qc -= dq_c2g;
            }
            float dq_s2g = 0.0f;
            if (qc_pre > 2.0e-4f && qs > 1.0e-5f) {
                dq_s2g = (-esm_expm1(-min(2.5f * qc_pre * dt * 100.0f, 5.0f))) * qs;
                ns_cur *= clamp(1.0f - dq_s2g / max(qs, 1.0e-12f), 0.0f, 1.0f);
                qs -= dq_s2g;
            }
            qg += dq_c2g + dq_s2g;
            ng_cur += (dq_c2g + dq_s2g) / 2.0e-7f;
            dq_prod_k += dq_c2g;
        }

        // 3c. Freezing of supercooled rain -> graupel
        float dq_r2g = 0.0f;
        if (temp < T00_PREC && qr > 0.0f) {
            float f_frz = 0.015f * exp(min(0.25f * (T00_PREC - temp), 6.0f));
            dq_r2g = (-esm_expm1(-min(f_frz * dt, 10.0f))) * qr;
            nr_cur *= clamp(1.0f - dq_r2g / max(qr, 1.0e-12f), 0.0f, 1.0f);
            qr -= dq_r2g;
            qg += dq_r2g;
            ng_cur += dq_r2g / 2.5e-7f;
        }
        float dtemp_lat = (L_F0 / CP_D) * (dq_c2g + dq_r2g);

        // 3d. Local melting of snow & graupel -> rain
        if (temp > T_FREEZE) {
            float t_abv = temp - T_FREEZE;
            float dq_s2r = (-esm_expm1(-min(0.008f * t_abv * dt, 10.0f))) * qs;
            float dq_g2r = (-esm_expm1(-min(0.004f * t_abv * dt, 10.0f))) * qg;
            float ns_loss = (qs > 1.0e-9f) ? ns_cur * clamp(dq_s2r / max(qs, 1.0e-12f), 0.0f, 1.0f) : 0.0f;
            float ng_loss = (qg > 1.0e-9f) ? ng_cur * clamp(dq_g2r / max(qg, 1.0e-12f), 0.0f, 1.0f) : 0.0f;
            ns_cur = max(ns_cur - ns_loss, 0.0f);
            ng_cur = max(ng_cur - ng_loss, 0.0f);
            qs -= dq_s2r;
            qg -= dq_g2r;
            qr += dq_s2r + dq_g2r;
            nr_cur += ns_loss + ng_loss;
            dtemp_lat -= (L_F0 / CP_D) * (dq_s2r + dq_g2r);
        }

        // 3e. Ice saturation parameters for Step 3f (WBF) and Step 5b (in-sedimentation sublimation)
        float rho_cgs = 1.0e-3f * rd_safe;
        float t_wb = max(temp, 150.0f);
        float e_sat_i = E_TRIPLE * exp(clamp(21.875f * (temp - T_FREEZE) / max(temp - 7.66f, 20.0f), -35.0f, 15.0f));
        float q_sat_i = clamp(EPS_W * e_sat_i / max(pres - e_sat_i, 100.0f), 1.0e-6f, 0.15f);
        float wb_den_i = 1.0f + (L_S0 * L_S0 * q_sat_i) / (CP_D * R_V * t_wb * t_wb);

        // 3e-imm. INP-aware Bigg (1953) / DeMott et al. (2010) heterogeneous immersion freezing (qc -> qi)
        if (temp < 268.15f && qc > 1.0e-6f) {
            float t_imm = clamp(268.15f - temp, 0.0f, 33.0f);
            float k_imm = IMM_FREEZE_RATE * clamp(inp_fac, 0.05f, 5.0f) * esm_expm1(IMM_FREEZE_SLOPE * t_imm);
            float dq_imm = (-esm_expm1(-min(k_imm * dt, 10.0f))) * qc;
            nc_cur *= clamp(1.0f - dq_imm / max(qc, 1.0e-12f), 0.0f, 1.0f);
            qc -= dq_imm;
            qi += dq_imm;
            float ni_inp_cap = clamp(5.0f * exp(0.304f * t_sub) * inp_fac * inv_rd_safe, ni_min, ni_max);
            ni_cur = clamp(min(ni_cur + dq_imm * 1.0e10f, max(ni_cur, ni_inp_cap)), ni_min, ni_max);
            dtemp_lat += (L_F0 / CP_D) * dq_imm;
        }

        // 3f. Capacitance-aware 2-moment WBF ice vapor deposition (linear in ice supersaturation)
        if (temp < T_FREEZE && qi > 1.0e-8f && qv > q_sat_i) {
            float sup_i = qv - q_sat_i;
            float ni_m3 = clamp(ni_cur * rd, 10.0f, 2.0e6f);
            float k_wbf = K_WBF_COEF * pow(ni_m3, 0.66666667f) * pow(max(qi * rd, 1.0e-9f), 0.33333334f);
            float dq_wbf = (-esm_expm1(-min(k_wbf * dt, 5.0f))) * (sup_i / wb_den_i);
            qv -= dq_wbf;
            qi += dq_wbf;
            dtemp_lat += (L_S0 / CP_D) * dq_wbf;
        }

        float temp_mid = clamp(temp + dtemp_lat, 120.0f, 500.0f);

        // 4. Class-specific terminal velocities (using local + incoming flux) & warm-layer melting
        float qi_eff = max(qi, fq_i / (rd_safe * 0.2f));
        float qr_eff = max(qr, fq_r / (rd_safe * 3.0f));
        float qs_eff = max(qs, fq_s / (rd_safe * 1.0f));
        float qg_eff = max(qg, fq_g / (rd_safe * 3.0f));

        float rho_fac = sqrt(clamp(1.2f / rd_safe, 0.5f, 6.0f));
        float f_habit = 0.75f + 0.25f / (1.0f + exp(clamp((243.15f - temp_mid) / 7.0f, -20.0f, 20.0f)));
        float vi_sc_eff = VI_SCALE * f_habit;
        float vi = clamp((0.08f + 0.24f * pow(max(qi_eff / 1.0e-4f, 0.0f), 0.25f)) * vi_sc_eff, 0.06f * vi_sc_eff, 0.45f * vi_sc_eff);
        float vr = clamp(6.5f * VR_SCALE * pow(max(rd * qr_eff * 1.0e3f, 1.0e-6f), 0.14f) * rho_fac, 1.0f * VR_SCALE, 9.5f * VR_SCALE);
        float vs = clamp(1.1f * VS_SCALE * pow(max(rd * qs_eff * 1.0e3f, 1.0e-6f), 0.10f) * rho_fac, 0.3f * VS_SCALE, 2.2f * VS_SCALE);
        float vg = clamp(4.2f * VG_SCALE * pow(max(rd * qg_eff * 1.0e3f, 1.0e-6f), 0.18f) * rho_fac, 0.8f * VG_SCALE, 8.5f * VG_SCALE);

        float qr_in_k = qr, nr_in_k = nr_cur;
        float qi_in_k = qi, ni_in_k = ni_cur;
        float qs_in_k = qs, ns_in_k = ns_cur;
        float qg_in_k = qg, ng_in_k = ng_cur;
        float fq_r_in = fq_r, fn_r_in = fn_r;
        float fq_i_in = fq_i, fn_i_in = fn_i;
        float fq_s_in = fq_s, fn_s_in = fn_s;
        float fq_g_in = fq_g, fn_g_in = fn_g;

        float dt_mk = dt / mk;
        if (temp_mid > T_FREEZE) {
            float t_abv_k = temp_mid - T_FREEZE;
            float f_ms = -esm_expm1(-min(0.025f * t_abv_k * max(dt, dzk / vs), 10.0f));
            float f_mg = -esm_expm1(-min(0.012f * t_abv_k * max(dt, dzk / vg), 10.0f));
            float f_mi = -esm_expm1(-min(0.050f * t_abv_k * max(dt, dzk / vi), 10.0f));
            float dq_raw = f_ms * (qs + dt_mk * fq_s) + f_mg * (qg + dt_mk * fq_g) + f_mi * (qi + dt_mk * fq_i);
            float dq_cap = max((temp_mid - T_FREEZE) * (CP_D / L_F0), 0.0f);
            float mscl = min(dq_cap / max(dq_raw, 1.0e-18f), 1.0f);
            f_ms *= mscl; f_mg *= mscl; f_mi *= mscl;
            float dq_real = f_ms * (qs + dt_mk * fq_s) + f_mg * (qg + dt_mk * fq_g) + f_mi * (qi + dt_mk * fq_i);
            temp_mid -= (L_F0 / CP_D) * dq_real;

            qr_in_k += f_ms * qs + f_mg * qg + f_mi * qi;
            nr_in_k += f_ms * ns_cur + f_mg * ng_cur + f_mi * ni_cur;
            qi_in_k = qi * (1.0f - f_mi); ni_in_k = ni_cur * (1.0f - f_mi);
            qs_in_k = qs * (1.0f - f_ms); ns_in_k = ns_cur * (1.0f - f_ms);
            qg_in_k = qg * (1.0f - f_mg); ng_in_k = ng_cur * (1.0f - f_mg);
            fq_r_in += f_ms * fq_s + f_mg * fq_g + f_mi * fq_i;
            fn_r_in += f_ms * fn_s + f_mg * fn_g + f_mi * fn_i;
            fq_i_in = fq_i * (1.0f - f_mi); fn_i_in = fn_i * (1.0f - f_mi);
            fq_s_in = fq_s * (1.0f - f_ms); fn_s_in = fn_s * (1.0f - f_ms);
            fq_g_in = fq_g * (1.0f - f_mg); fn_g_in = fn_g * (1.0f - f_mg);
        }

        // 5. Top-down implicit sedimentation & flux-aware sub-cloud evaporation/sublimation
        // AOBA Formulation Eq. (5.15a); Klemp & Wilhelmson (1978, Eq. 2.14a); Morrison et al. (2005)
        float denom_i = mk + dt * rd * vi;
        float qi_new = (mk * qi_in_k + dt * fq_i_in) / denom_i;
        float ni_new = (mk * ni_in_k + dt * fn_i_in) / denom_i;
        fq_i = rd * vi * qi_new;
        fn_i = rd * vi * ni_new;

        float denom_r = mk + dt * rd * vr;
        float qr_new = (mk * qr_in_k + dt * fq_r_in) / denom_r;
        float nr_new = (mk * nr_in_k + dt * fn_r_in) / denom_r;
        fq_r = rd * vr * qr_new;
        fn_r = rd * vr * nr_new;

        float denom_s = mk + dt * rd * vs;
        float qs_new = (mk * qs_in_k + dt * fq_s_in) / denom_s;
        float ns_new = (mk * ns_in_k + dt * fn_s_in) / denom_s;
        fq_s = rd * vs * qs_new;
        fn_s = rd * vs * ns_new;

        float denom_g = mk + dt * rd * vg;
        float qg_new = (mk * qg_in_k + dt * fq_g_in) / denom_g;
        float ng_new = (mk * ng_in_k + dt * fn_g_in) / denom_g;
        fq_g = rd * vg * qg_new;
        fn_g = rd * vg * ng_new;

        // 5b. Flux-aware rain evaporation & snow/graupel sublimation conserving (m_k q + dt F)
        float dq_evap_k = 0.0f;
        float qr_avail = qr_in_k + dt_mk * fq_r_in;
        if (qr_avail > 0.0f) {
            float t_wb_wk = max(temp_mid, 150.0f);
            float e_sat_wk = E_TRIPLE * exp(clamp(17.67f * (temp_mid - T_FREEZE) / max(temp_mid - 29.65f, 20.0f), -30.0f, 15.0f));
            float q_sat_wk = clamp(EPS_W * e_sat_wk / max(pres - e_sat_wk, 100.0f), 1.0e-6f, 0.15f);
            float subsat_wk = max(q_sat_wk - qv, 0.0f);
            if (subsat_wk > 0.0f) {
                float sub_frac_wk = subsat_wk / max(q_sat_wk, 1.0e-6f);
                float dq_wb_wk = subsat_wk / (1.0f + (L_V0 * L_V0 * q_sat_wk) / (CP_D * R_V * t_wb_wk * t_wb_wk));
                float rho_qr_cgs = max(qr_new * (1.0e-3f * rd), 0.0f);
                float c_vent_r = 1.6f + 124.9f * pow(rho_qr_cgs, 0.2046f);
                float d_kw_wk = 5.4e5f + 2.55e8f / max(pres * q_sat_wk, 100.0f);
                float k_evap_k = (sub_frac_wk * c_vent_r * pow(rho_qr_cgs, 0.525f)) / (rho_cgs * d_kw_wk * max(qr_avail, 1.0e-12f));
                float dq_ev = min((-esm_expm1(-min(k_evap_k * dt, 5.0f))) * qr_avail, dq_wb_wk);
                dq_evap_k += dq_ev;
                float f_keep_r = (qr_avail > 1.0e-12f) ? clamp(1.0f - dq_ev / max(qr_avail, 1.0e-12f), 0.0f, 1.0f) : 1.0f;
                qr_new *= f_keep_r;
                nr_new *= f_keep_r;
                fq_r *= f_keep_r;
                fn_r *= f_keep_r;
                qv += dq_ev;
                temp_mid = clamp(temp_mid - (L_V0 / CP_D) * dq_ev, 120.0f, 500.0f);
            }
        }
        float qs_avail = qs_in_k + dt_mk * fq_s_in;
        float qg_avail = qg_in_k + dt_mk * fq_g_in;
        if (qs_avail > 0.0f || qg_avail > 0.0f) {
            float t_wb_ik = max(temp_mid, 150.0f);
            float e_sat_ik = E_TRIPLE * exp(clamp(21.875f * (temp_mid - T_FREEZE) / max(temp_mid - 7.66f, 20.0f), -35.0f, 15.0f));
            float q_sat_ik = clamp(EPS_W * e_sat_ik / max(pres - e_sat_ik, 100.0f), 1.0e-6f, 0.15f);
            float subsat_ik = max(q_sat_ik - qv, 0.0f);
            float wb_den_ik = 1.0f + (L_S0 * L_S0 * q_sat_ik) / (CP_D * R_V * t_wb_ik * t_wb_ik);
            float sub_rem_ik = subsat_ik / wb_den_ik;
            if (sub_rem_ik > 0.0f) {
                float sub_frac_ik = subsat_ik / max(q_sat_ik, 1.0e-6f);
                float d_kw_ik = 5.4e5f + 2.55e8f / max(pres * q_sat_ik, 100.0f);
                if (qs_avail > 0.0f) {
                    float rho_qs_cgs = max(qs_new * (1.0e-3f * rd), 0.0f);
                    float c_vent_s = 1.6f + 124.9f * pow(rho_qs_cgs, 0.2046f);
                    float k_sub_sk = (0.65f * sub_frac_ik * c_vent_s * pow(rho_qs_cgs, 0.525f)) / (rho_cgs * d_kw_ik * max(qs_avail, 1.0e-12f));
                    float dq_ss = min((-esm_expm1(-min(k_sub_sk * dt, 5.0f))) * qs_avail, sub_rem_ik);
                    dq_evap_k += dq_ss;
                    float f_keep_s = (qs_avail > 1.0e-12f) ? clamp(1.0f - dq_ss / max(qs_avail, 1.0e-12f), 0.0f, 1.0f) : 1.0f;
                    qs_new *= f_keep_s;
                    ns_new *= f_keep_s;
                    fq_s *= f_keep_s;
                    fn_s *= f_keep_s;
                    qv += dq_ss;
                    temp_mid = clamp(temp_mid - (L_S0 / CP_D) * dq_ss, 120.0f, 500.0f);
                    sub_rem_ik = max(sub_rem_ik - dq_ss, 0.0f);
                }
                if (qg_avail > 0.0f && sub_rem_ik > 0.0f) {
                    float rho_qg_cgs = max(qg_new * (1.0e-3f * rd), 0.0f);
                    float c_vent_g = 1.6f + 124.9f * pow(rho_qg_cgs, 0.2046f);
                    float k_sub_gk = (0.45f * sub_frac_ik * c_vent_g * pow(rho_qg_cgs, 0.525f)) / (rho_cgs * d_kw_ik * max(qg_avail, 1.0e-12f));
                    float dq_sg = min((-esm_expm1(-min(k_sub_gk * dt, 5.0f))) * qg_avail, sub_rem_ik);
                    dq_evap_k += dq_sg;
                    float f_keep_g = (qg_avail > 1.0e-12f) ? clamp(1.0f - dq_sg / max(qg_avail, 1.0e-12f), 0.0f, 1.0f) : 1.0f;
                    qg_new *= f_keep_g;
                    ng_new *= f_keep_g;
                    fq_g *= f_keep_g;
                    fn_g *= f_keep_g;
                    qv += dq_sg;
                    temp_mid = clamp(temp_mid - (L_S0 / CP_D) * dq_sg, 120.0f, 500.0f);
                }
            }
        }

        // 6. Final saturation adjustment: smooth C^0 homogeneous-freezing transition over [233.15, 237.15] K
        // preserving 100% prognostic supercooled liquid for T >= 237.15 K (no 235.15 K cliff).
        float t_li_f = temp_mid - (L_V0 * qc + L_S0 * qi_new) / CP_D;
        float th_li_f = t_li_f / max(pi_ex, 0.005f);
        float dz_mid_abv = max(0.5f * (dz_above + dzk), 20.0f);
        float grad_th_abv = (k + 1u < nz) ? (max(th_li_above - th_li_f, 0.0f) / dz_mid_abv) : 0.0f;
        th_li_above = th_li_f;
        dz_above = dzk;
        float w_liq_sa = clamp((temp_mid - 233.15f) * 0.25f, 0.0f, 1.0f);
        float qsat_liq_c, dql_c, qsat_mix_c, dqm_c;
        float e_w_chk = 611.2f * exp(clamp(17.67f * (temp_mid - T_FREEZE) / max(temp_mid - 29.65f, 20.0f), -25.0f, 12.0f));
        qsat_liq_c = clamp(EPS_W * e_w_chk / max(pres - e_w_chk, 0.05f * pres), 1.0e-9f, 0.5f);
        (void)dql_c;
        esm_qsat_mix(temp_mid, pres, T_FREEZE, T_ICE_ALL, EPS_W, qsat_mix_c, dqm_c);
        float qsat_chk = w_liq_sa * qsat_liq_c + (1.0f - w_liq_sa) * qsat_mix_c;
        float f_inv_sub = 1.0f + 10.0f * clamp(grad_th_abv - 0.015f, 0.0f, 0.030f);
        float f_p_sub = clamp((pres - 55000.0f) / 25000.0f, 0.0f, 1.0f);
        float f_cold_sub = clamp((t_li_f - 250.15f) / 20.0f, 0.30f, 1.0f);
        float f_th_sub = clamp((300.0f - th_li_f) * (1.0f / 12.0f), 0.04f, 1.00f) * f_cold_sub;
        float dex_mp = max(pi_ex0 - pi_ex, 0.0f);
        float f_lcl_mp = (k > 0u) ? clamp((dex_mp - 0.0025f * pi_ex0) / (0.0055f * pi_ex0), 0.0f, 1.0f) : 0.0f;
        float drh_k = min(SUBGRID_DRH * f_lcl_mp * f_p_sub * f_th_sub * f_inv_sub, 0.20f);
        if (nz >= 3u && f_scale_mp > 0.0f) {
            float qn_chk_k = max(qv + qc + qi_new, 0.0f);
            float rh_chk_k = clamp(qn_chk_k / max(qsat_chk, 1.0e-7f), 0.0f, 1.5f);
            if (pi_ex <= 0.905f * pi_ex0 && pi_ex >= 0.815f * pi_ex0) {
                mft_num_mp += mk * rh_chk_k;
                mft_den_mp += mk;
            }
            if (pi_ex <= 0.915f * pi_ex0 && pi_ex >= 0.885f * pi_ex0) {
                th700_num_mp += mk * th_li_f;
                q700_num_mp += mk * qn_chk_k;
                t700_num_mp += mk * t_li_f;
                z700_num_mp += mk * z_rel_k;
                th700_den_mp += mk;
            }
            float wz_mp = (k > 0u && k + 1u < nz)
                        ? (clamp((dex_mp - 0.0035f * pi_ex0) / (0.0045f * pi_ex0), 0.0f, 1.0f)
                         * clamp((0.070f * pi_ex0 - dex_mp) / (0.016f * pi_ex0), 0.0f, 1.0f))
                        : 0.0f;
            float dz_cap_mp = (dex_mp <= 0.074f * pi_ex0) ? clamp(dzk, 0.0f, 2000.0f) : 0.0f;
            float stab_abv_mp = max(grad_th_abv - grad_pbl0_mp, 0.0f);
            cap_mp = max(wz_mp * stab_abv_mp, cap_mp * exp(-dz_cap_mp / 450.0f));
            if (wz_mp > 0.0f) {
                float w_dry_mp = (mft_den_mp > 1.0e-5f) ? clamp((0.58f - (mft_num_mp / max(mft_den_mp, 1.0e-6f))) / 0.24f, 0.0f, 1.0f) : 0.0f;
                float inv_d700 = 1.0f / max(th700_den_mp, 1.0e-6f);
                float lts_mp = (th700_num_mp * inv_d700) - th_li0_mp;
                float t_700_mp = clamp(t700_num_mp * inv_d700, 180.0f, 320.0f);
                float z_700_mp = z700_num_mp * inv_d700;
                float t_0_mp = clamp(th_li0_mp * pi_ex0, 200.0f, 330.0f);
                float t_850_mp = 0.5f * (t_0_mp + t_700_mp);
                float p_850_mp = 0.85f * p0_mp;
                float es_850_mp = 611.2f * exp(clamp(17.67f * (t_850_mp - T_FREEZE) / max(t_850_mp - 29.65f, 20.0f), -25.0f, 12.0f));
                float qs_850_mp = clamp(EPS_W * es_850_mp / max(p_850_mp - es_850_mp, 100.0f), 1.0e-7f, 0.10f);
                float gamma_m_850_mp = (9.80665f / CP_D) * (1.0f - (1.0f + (L_V0 * qs_850_mp) / (R_D * t_850_mp)) / (1.0f + (EPS_W * L_V0 * L_V0 * qs_850_mp) / (CP_D * R_D * t_850_mp * t_850_mp)));
                float z_lcl_mp = 125.0f * clamp((t_0_mp * t_0_mp / 5420.0f) * (-log(rh0_mp)), 0.0f, 4000.0f);
                float q_700_mp = q700_num_mp * inv_d700;
                float eis_mp = lts_mp - gamma_m_850_mp * max(z_700_mp - z_lcl_mp, 0.0f);
                // Kawai, Koshiro & Webb (2017, J. Climate, 30, 9119-9131, Eq. 3 & Fig. 2b): ECTEI
                float ectei_mp = eis_mp - 0.23f * (L_V0 / CP_D) * max(qn0_mp - q_700_mp, 0.0f);
                float w_eis_mp = (th700_den_mp > 1.0e-5f)
                    ? (clamp((ectei_mp + 4.5f) * (1.0f / 5.2f), 0.0f, 1.0f)
                     * clamp((eis_mp - 0.8f) * (1.0f / 2.4f), 0.0f, 1.0f)
                     * clamp((t_0_mp - 267.15f) * (1.0f / 3.5f), 0.0f, 1.0f))
                    : 0.0f;
                float w_dry_sc_mp = w_dry_mp * sqrt(max(w_dry_mp, 0.0f));
                float w_sc_mp = is_ocn * f_scale_mp * w_dry_sc_mp * w_eis_mp * w_coupled_mp;
                float w_liq_top_mp = clamp((t_li_f - 248.15f) / 12.0f, 0.0f, 1.0f);
                float drh_sc_k = wz_mp * w_liq_top_mp * w_sc_mp * min(0.30f, 68.0f * max(cap_mp - 0.0018f, 0.0f));
                drh_k = min(drh_k + drh_sc_k, 0.34f);
            }
        }
        bool need_adj = (qc > 0.0f) || (qi_new > 0.0f) || (qv > (1.0f - drh_k) * qsat_chk)
                     || (fabs(temp_mid - temp) > 0.0f) || (fabs(qv - qv_in) > 1.0e-12f);
        float qv_out_v = qv, qc_out_v = qc, qi_out_v = qi_new;
        if (need_adj) {
            float qn_f = max(qv + qc + qi_new, 0.0f);
            float t_sa;
            if (w_liq_sa >= 1.0f) {
                float t_l_f = temp_mid - (L_V0 * qc) / CP_D;
                float qn_liq = max(qv + qc, 0.0f);
                float qi_dummy;
                esm_sat_adj_subgrid(t_l_f, pres, qn_liq, drh_k, T_FREEZE, T_ICE_ALL, EPS_W, L_V0, L_S0, CP_D, true, t_sa, qv_out_v, qc_out_v, qi_dummy);
                qi_out_v = qi_new;
                if (qc_out_v <= 1.0e-12f && qi_out_v > 0.0f) {
                    float t_wb_sa = max(t_sa, 150.0f);
                    float e_sat_i_sa = E_TRIPLE * exp(clamp(21.875f * (t_sa - T_FREEZE) / max(t_sa - 7.66f, 20.0f), -35.0f, 15.0f));
                    float q_sat_i_sa = clamp(EPS_W * e_sat_i_sa / max(pres - e_sat_i_sa, 100.0f), 1.0e-6f, 0.15f);
                    float q_sub_tgt = (1.0f - drh_k) * q_sat_i_sa;
                    if (qv_out_v < q_sub_tgt) {
                        float wb_den_sa = 1.0f + (L_S0 * L_S0 * q_sat_i_sa) / (CP_D * R_V * t_wb_sa * t_wb_sa);
                        float dq_sub_i = min(qi_out_v, max((q_sub_tgt - qv_out_v) / wb_den_sa, 0.0f));
                        qi_out_v -= dq_sub_i;
                        qv_out_v += dq_sub_i;
                        t_sa -= (L_S0 / CP_D) * dq_sub_i;
                    }
                }
            } else if (w_liq_sa <= 0.0f) {
                esm_sat_adj_subgrid(t_li_f, pres, qn_f, drh_k, T_FREEZE, T_ICE_ALL, EPS_W, L_V0, L_S0, CP_D, false, t_sa, qv_out_v, qc_out_v, qi_out_v);
            } else {
                float t_l_f = temp_mid - (L_V0 * qc) / CP_D;
                float qn_liq = max(qv + qc, 0.0f);
                float t_sa_l, qv_l, qc_l, qi_dummy;
                esm_sat_adj_subgrid(t_l_f, pres, qn_liq, drh_k, T_FREEZE, T_ICE_ALL, EPS_W, L_V0, L_S0, CP_D, true, t_sa_l, qv_l, qc_l, qi_dummy);
                float qi_l = qi_new;
                if (qc_l <= 1.0e-12f && qi_l > 0.0f) {
                    float t_wb_sa = max(t_sa_l, 150.0f);
                    float e_sat_i_sa = E_TRIPLE * exp(clamp(21.875f * (t_sa_l - T_FREEZE) / max(t_sa_l - 7.66f, 20.0f), -35.0f, 15.0f));
                    float q_sat_i_sa = clamp(EPS_W * e_sat_i_sa / max(pres - e_sat_i_sa, 100.0f), 1.0e-6f, 0.15f);
                    float q_sub_tgt = (1.0f - drh_k) * q_sat_i_sa;
                    if (qv_l < q_sub_tgt) {
                        float wb_den_sa = 1.0f + (L_S0 * L_S0 * q_sat_i_sa) / (CP_D * R_V * t_wb_sa * t_wb_sa);
                        float dq_sub_i = min(qi_l, max((q_sub_tgt - qv_l) / wb_den_sa, 0.0f));
                        qi_l -= dq_sub_i;
                        qv_l += dq_sub_i;
                        t_sa_l -= (L_S0 / CP_D) * dq_sub_i;
                    }
                }
                float t_sa_m, qv_m, qc_m, qi_m;
                esm_sat_adj_subgrid(t_li_f, pres, qn_f, drh_k, T_FREEZE, T_ICE_ALL, EPS_W, L_V0, L_S0, CP_D, false, t_sa_m, qv_m, qc_m, qi_m);
                qv_out_v = w_liq_sa * qv_l + (1.0f - w_liq_sa) * qv_m;
                qc_out_v = w_liq_sa * qc_l + (1.0f - w_liq_sa) * qc_m;
                qi_out_v = w_liq_sa * qi_l + (1.0f - w_liq_sa) * qi_m;
                t_sa = t_li_f + (L_V0 * qc_out_v + L_S0 * qi_out_v) / CP_D;
            }
            float temp_new = clamp(t_sa, 120.0f, 500.0f);
            theta_m[idx] = clamp((temp_new / max(pi_ex, 0.005f)) * (1.0f + RV_OVER_RD * qv_out_v), 150.0f, 50000.0f);
        }

        // Activate newly condensed cloud droplets and ice crystals proportionally onto n_c, n_i (AOBA Eq. 5.15a)
        if (qc_out_v > 1.0e-7f) {
            if (qc_out_v > qc + 1.0e-9f) {
                float f_new_c = clamp((qc_out_v - qc) / max(qc_out_v, 1.0e-12f), 0.0f, 1.0f);
                nc_cur += f_new_c * max(nc_tgt - nc_cur, 0.0f);
            }
            nc_cur = clamp(nc_cur, nc_min, nc_max);
        } else {
            nc_cur = 0.0f;
        }
        if (qi_out_v > 1.0e-10f) {
            if (qi_out_v > qi_new + 1.0e-9f) {
                float f_new_i = clamp((qi_out_v - qi_new) / max(qi_out_v, 1.0e-12f), 0.0f, 1.0f);
                ni_new += f_new_i * max(ni_tgt - ni_new, 0.0f);
            }
            ni_new = clamp(ni_new, ni_min, ni_max);
        } else {
            ni_new = 0.0f;
        }
        nr_new = (qr_new > 1.0e-10f) ? clamp(nr_new, 1.0f, 1.0e6f) : 0.0f;
        ns_new = (qs_new > 1.0e-10f) ? clamp(ns_new, 1.0f, 1.0e6f) : 0.0f;
        ng_new = (qg_new > 1.0e-10f) ? clamp(ng_new, 1.0f, 1.0e5f) : 0.0f;

        q_v[idx] = qv_out_v;
        q_c[idx] = qc_out_v;
        q_i[idx] = qi_out_v;
        q_r[idx] = qr_new;
        q_s[idx] = qs_new;
        q_g[idx] = qg_new;
        n_c[idx] = nc_cur;
        n_i[idx] = ni_new;
        n_r[idx] = nr_new;
        n_s[idx] = ns_new;
        n_g[idx] = ng_new;
        if (want_qprod) {
            pr_out[ulong(2u + k) * ulong(M) + ulong(col)] = dq_prod_k;
        }
        if (want_qevap) {
            uint ev_base = want_qprod ? (2u + nz) : 2u;
            pr_out[ulong(ev_base + k) * ulong(M) + ulong(col)] = dq_evap_k;
        }
    }

    pr_out[col] = fq_r;
    pr_out[ulong(M) + ulong(col)] = fq_s + fq_g + fq_i;
}

// -------------------------------------------------------------------------
// 20e. Fused 3D Prognostic Ozone Photochemistry + Dry Deposition + PBL Mix
// -------------------------------------------------------------------------
kernel void ozone_chem_col(
    device float* o3_vmr           [[buffer(0)]],  // [nz, nc] in-place
    device const float* pres_c     [[buffer(1)]],
    device const float* temp_c     [[buffer(2)]],
    device const float* rho_d      [[buffer(3)]],
    device const float* dz_c       [[buffer(4)]],
    device const float* q_v        [[buffer(5)]],
    device const float* mu0_arr    [[buffer(6)]],
    device const int* surf_type    [[buffer(7)]],
    device const float* lai_arr    [[buffer(8)]],
    device const float* fsnow_arr  [[buffer(9)]],
    device const float* lnox_arr   [[buffer(10)]],
    device const float* fire_arr   [[buffer(11)]],
    device const float* lat_arr    [[buffer(12)]],
    device float* diag_out         [[buffer(13)]], // [4, nc]: tco_du, sfc_ppbv, drydep, chem_net
    constant ulong4& u_dim         [[buffer(14)]], // [nz, nc, flags, surf_land]
    constant float4& f_p0          [[buffer(15)]], // [dt, n2o_ppmv, ch4_ppmv, ecl_ppbv]
    constant float4& f_p1          [[buffer(16)]], // [gravity, surf_ocean_f, vd_o3_canopy_stom, uv_j_o2_scale]
    constant float4& f_p2          [[buffer(17)]], // [o2_vmr, psc_temp_k, trop_bg_prod_s, lnox_o3_prod_eff]
    constant float4& f_p3          [[buffer(18)]], // [fire_o3_prod_eff, vd_o3_ocean, vd_o3_bare_snow, vd_o3_canopy_cutic]
    device const float* forcing_4  [[buffer(19)]], // optional [4]: [n2o_ppmv, ch4_ppmv, ecl_ppbv, uv_j_o2_scale]
    constant float4& f_p4          [[buffer(20)]], // [trop_ho2_sink_s, n2o_pi_ppmv, ch4_pi_ppmv, ecl_ref_ppbv]
    constant float4& f_p5          [[buffer(21)]], // [psc_loss_rate_s, 0, 0, 0]
    uint col                       [[thread_position_in_grid]]
) {
    uint nz = uint(u_dim.x);
    uint nc = uint(u_dim.y);
    uint flags = uint(u_dim.z);
    int SURF_LAND_ID = int(u_dim.w);
    if (col >= nc || nz == 0u || nz > RAD_MAX_NZ) return;

    bool has_lnox = (flags & 1u) != 0u;
    bool has_fire = (flags & 2u) != 0u;
    bool has_lat  = (flags & 4u) != 0u;
    bool dz_is_2d = (flags & 8u) != 0u;
    bool has_f4   = (flags & 16u) != 0u;
    uint dz_stride = dz_is_2d ? nc : 1u;
    uint dz_col    = dz_is_2d ? col : 0u;
    int SURF_OCEAN_ID = int(f_p1.y + 0.5f);

    float dt = f_p0.x;
    float n2o_ppmv = has_f4 ? forcing_4[0] : f_p0.y;
    float ch4_ppmv = has_f4 ? forcing_4[1] : f_p0.z;
    float ecl_ppbv = has_f4 ? forcing_4[2] : f_p0.w;
    float GRAVITY  = f_p1.x;
    float VD_STOM  = f_p1.z;
    float UV_SCALE = has_f4 ? forcing_4[3] : f_p1.w;
    float psc_lat_win = has_lat ? esm_sigmoid((fabs(lat_arr[col] * 57.2957795f) - 48.0f) / 4.0f) : 1.0f;

    // Physical constants matching src/aoba/ozone_chemistry.py
    float K_BOLTZ = 1.380649e-23f;
    float M_AIR_M = 28.9647e-3f / 6.02214076e23f;
    float M_O3_AIR = 48.0f / 28.9647f;
    float O2_VMR = f_p2.x;
    float PSC_T_K = f_p2.y;
    float TROP_PROD = f_p2.z;
    float LNOX_EFF = f_p2.w;
    float FIRE_EFF = f_p3.x;
    float VD_OCN = f_p3.y;
    float VD_BARE = f_p3.z;
    float VD_CUTIC = f_p3.w;
    float TROP_HO2 = (f_p4.x >= 0.0f) ? f_p4.x : 3.5e-7f;
    float N2O_PI   = (f_p4.y > 0.0f) ? f_p4.y : 0.273f;
    float CH4_PI   = (f_p4.z > 0.0f) ? f_p4.z : 0.808f;
    float ECL_REF  = (f_p4.w > 0.0f) ? f_p4.w : 3.5f;
    float PSC_RATE = (f_p5.x > 0.0f) ? f_p5.x : (1.0f / (12.0f * 86400.0f));
    float DU_CONV = 2.6867e16f;

    float mu0 = clamp(mu0_arr[col], 0.0f, 1.0f);
    float is_day = (mu0 > 1.0e-4f) ? 1.0f : 0.0f;
    float amf = 35.0f / sqrt(1224.0f * mu0 * mu0 + 1.0f);

    // Surface dry deposition rate in k=0 (Wesely, 1989)
    int st = surf_type[col];
    float is_land = (st == SURF_LAND_ID) ? 1.0f : 0.0f;
    float is_ocn  = (st == SURF_OCEAN_ID) ? 1.0f : 0.0f;
    float f_veg = 1.0f - exp(-0.5f * max(lai_arr[col], 0.0f));
    float f_snw = clamp(fsnow_arr[col], 0.0f, 1.0f);
    float vd_land = f_snw * VD_BARE + (1.0f - f_snw) * (
        (1.0f - f_veg) * VD_BARE + f_veg * (VD_CUTIC + VD_STOM * mu0)
    );
    float vd_sfc = is_land * vd_land + is_ocn * VD_OCN + (1.0f - is_land - is_ocn) * VD_BARE;
    float k_dep_0 = vd_sfc / max(dz_c[dz_col], 10.0f);

    float n2o_fac = max(n2o_ppmv, 0.01f) / N2O_PI;
    float ch4_fac = sqrt(max(ch4_ppmv, 0.05f) / CH4_PI);
    float ecl_rat = max(ecl_ppbv, 0.0f) / ECL_REF;
    float psc_coef = PSC_RATE * (ecl_rat * ecl_rat) * is_day;

    float lnox_val = has_lnox ? max(lnox_arr[col], 0.0f) : 0.0f;
    float fire_val = has_fire ? max(fire_arr[col], 0.0f) : 0.0f;

    float chi0_arr[RAD_MAX_NZ];
    float chi_arr[RAD_MAX_NZ];
    float dm_arr[RAD_MAX_NZ];
    float dn_air_arr[RAD_MAX_NZ];
    float n_o3_abv[RAD_MAX_NZ];

    // Pass 1 (top-down): overhead O3 column & LNOx/fire profile normalizers
    float w_lnox_sum = 0.0f;
    float w_fire_sum = 0.0f;
    float o3_cum = 0.0f;
    for (int ik = int(nz) - 1; ik >= 0; --ik) {
        uint k = uint(ik);
        uint idx = k * nc + col;
        float c0 = clamp(o3_vmr[idx], 1.0e-10f, 4.0e-5f);
        float pk = max(pres_c[idx], 1.0f);
        float dm = max(rho_d[idx] * dz_c[k * dz_stride + dz_col], 1.0e-5f);
        float dna = (dm / M_AIR_M) * 1.0e-4f;
        float dno3 = c0 * dna;
        if (k == nz - 1u) {
            o3_cum = c0 * (pk / (M_AIR_M * GRAVITY)) * 1.0e-4f * 0.5f;
        }
        n_o3_abv[k] = o3_cum + 0.5f * dno3;
        o3_cum += dno3;

        chi0_arr[k] = c0;
        dm_arr[k] = dm;
        dn_air_arr[k] = dna;

        float ph = pk * 0.01f;
        float f_trop = 1.0f - esm_sigmoid((130.0f - ph) / 25.0f);
        if (has_lnox) {
            float d = (ph - 350.0f) / 180.0f;
            w_lnox_sum += exp(-d * d) * f_trop * dm;
        }
        if (has_fire) {
            w_fire_sum += esm_sigmoid((ph - 650.0f) / 80.0f) * f_trop * dm;
        }
    }
    float inv_lnox_sum = 1.0f / max(w_lnox_sum, 1.0f);
    float inv_fire_sum = 1.0f / max(w_fire_sum, 1.0f);

    // Pass 2: exact Riccati-exponential chemistry at every level k
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + col;
        float c0 = chi0_arr[k];
        float dm = dm_arr[k];
        float pk = max(pres_c[idx], 1.0f);
        float ph = pk * 0.01f;
        float tk = clamp(temp_c[idx], 140.0f, 350.0f);
        float m_cm3 = (pk / (K_BOLTZ * tk)) * 1.0e-6f;

        float n_o2_above = O2_VMR * (pk / (M_AIR_M * GRAVITY)) * 1.0e-4f;
        float s_o2 = n_o2_above * amf;
        float s_o3 = n_o3_abv[k] * amf;

        float j_o2 = UV_SCALE * is_day * (
            8.2e-10f * exp(-min(6.2e-24f * s_o2 + 9.0e-19f * s_o3, 60.0f))
          + 4.2e-10f * exp(-min(2.5e-22f * s_o2 + 4.5e-19f * s_o3, 60.0f))
        );
        float j_o3 = is_day * (
            8.5e-3f * exp(-min(2.6e-18f * s_o3, 60.0f))
          + 4.5e-4f * exp(-min(1.0e-20f * s_o3, 60.0f))
        );
        float j_o1d_ht = is_day * 3.0e-4f * exp(-min(1.8e-18f * s_o3, 60.0f));
        float j_o1d_uvb = is_day * 4.5e-5f * exp(-min(2.8e-19f * s_o3, 60.0f)) * sqrt(mu0 + 1.0e-6f);
        float j_o1d = j_o1d_ht + j_o1d_uvb;

        float k2 = 6.0e-34f * pow(300.0f / tk, 2.4f);
        float k3 = 8.0e-12f * exp(-2060.0f / tk);
        float o_over_o3 = j_o3 / max(k2 * (O2_VMR * m_cm3) * m_cm3, 1.0e-30f);
        float p_chap = 2.0f * j_o2 * O2_VMR;
        float l2_tot = 2.0f * k3 * o_over_o3 * m_cm3;

        float f_strat = esm_sigmoid((130.0f - ph) / 25.0f);
        float f_trop = 1.0f - f_strat;

        float lp = log(max(ph, 0.3f) / 6.0f) / 1.65f;
        float noy_vmr = 10.2e-9f * n2o_fac * exp(-lp * lp) * f_strat;
        float k_no_o3 = 3.0e-12f * exp(-1500.0f / tk);
        float j_no2 = is_day * 8.5e-3f * exp(-min(0.06f * amf, 20.0f));
        float r_leighton = (k_no_o3 * c0 * m_cm3) / (k_no_o3 * c0 * m_cm3 + j_no2 + 1.0e-12f);
        float f_no2 = 0.55f * clamp(r_leighton, 0.08f, 0.65f);
        float l1_nox = 2.0f * (5.1e-12f * exp(210.0f / tk)) * (f_no2 * noy_vmr * m_cm3) * o_over_o3;

        float h2o_vmr = max(q_v[idx] * (28.9647f / 18.015f), 1.0e-6f);
        float h2o_st = max(h2o_vmr, 4.5e-6f);
        float ho2_vmr = 2.5e-10f * sqrt(
            max((h2o_st / 5.0e-6f) * (j_o1d_ht / 1.0e-4f), 0.0f)
            * clamp(2.0f / ph, 0.01f, 4.0f)
            * clamp(c0 / 5.0e-6f, 0.02f, 2.0f)
        ) * f_strat;
        float l1_hox = (2.0f * (3.0e-11f * exp(200.0f / tk)) * o_over_o3 + 2.0f * (1.1e-14f * exp(-490.0f / tk))) * (ho2_vmr * m_cm3);

        float psc_p = esm_sigmoid((90.0f - ph) / 10.0f) * esm_sigmoid((ph - 8.0f) / 3.0f);
        float psc_t = esm_sigmoid((PSC_T_K - tk) / 2.0f);
        float l1_psc = psc_coef * psc_p * psc_t * psc_lat_win;

        float p_trop = f_trop * TROP_PROD * ch4_fac * mu0;
        float mol_air = max(dm / 0.0289647f, 1.0e-3f);
        if (has_lnox && lnox_val > 0.0f) {
            float d = (ph - 350.0f) / 180.0f;
            float wn = (exp(-d * d) * f_trop * dm) * inv_lnox_sum;
            p_trop += (LNOX_EFF * ((lnox_val / 0.014007f) * wn) / mol_air) * (0.25f + 0.75f * is_day);
        }
        if (has_fire && fire_val > 0.0f) {
            float wn = (esm_sigmoid((ph - 650.0f) / 80.0f) * f_trop * dm) * inv_fire_sum;
            p_trop += (FIRE_EFF * ((fire_val / 0.012011f) * wn) / mol_air) * is_day;
        }

        float f_o1d = (7.0f * h2o_vmr) / (1.0f + 7.0f * h2o_vmr);
        float f_ho2_t = exp(-600.0f * (1.0f / tk - 1.0f / 298.15f));
        float l1_trop = f_trop * (j_o1d * f_o1d + TROP_HO2 * f_ho2_t * (0.3f + 0.7f * mu0));

        float p_tot = p_chap + p_trop;
        float l1_tot = l1_nox + l1_hox + l1_psc + l1_trop + ((k == 0u) ? k_dep_0 : 0.0f);

        float disc = sqrt(max(l1_tot * l1_tot + 4.0f * p_tot * l2_tot, 0.0f));
        float denom = l1_tot + disc;
        float chi_eq = (denom > 1.0e-30f) ? ((2.0f * p_tot) / denom) : c0;
        float l_eff = l1_tot + l2_tot * (c0 + chi_eq);
        float relax = -esm_expm1(-clamp(l_eff * dt, 0.0f, 50.0f));
        chi_arr[k] = clamp(c0 + (chi_eq - c0) * relax, 1.0e-10f, 4.0e-5f);
    }
    float chi_post_chem_0 = chi_arr[0];

    // Pass 3: 6-layer mass-conserving PBL vertical turbulent mixing
    uint n_mix = (nz > 1u) ? min(6u, nz - 1u) : 0u;
    if (n_mix > 0u) {
        float z_rel[8];
        float dz_loc[8];
        for (uint k = 0u; k <= n_mix; ++k) {
            dz_loc[k] = dz_c[k * dz_stride + dz_col];
        }
        z_rel[0] = 0.5f * dz_loc[0];
        for (uint k = 1u; k <= n_mix; ++k) {
            z_rel[k] = z_rel[k - 1u] + 0.5f * (dz_loc[k - 1u] + dz_loc[k]);
        }
        float h_pbl = 1500.0f;
        for (uint k = 0u; k < n_mix; ++k) {
            float z_int = 0.5f * (z_rel[k] + z_rel[k + 1u]);
            float kz = (z_int < h_pbl)
                ? (12.0f * (z_int / h_pbl) * ((1.0f - z_int / h_pbl) * (1.0f - z_int / h_pbl)) + 2.0f)
                : 0.5f;
            float dz_int = max(0.5f * (dz_loc[k] + dz_loc[k + 1u]), 10.0f);
            float rho_int = 0.5f * (rho_d[k * nc + col] + rho_d[(k + 1u) * nc + col]);
            float exch = (dt * rho_int * kz) / dz_int;
            float frac = exch / (1.0f + exch * (1.0f / dm_arr[k] + 1.0f / dm_arr[k + 1u]));
            float dflux = frac * (chi_arr[k] - chi_arr[k + 1u]);
            chi_arr[k]     -= dflux / dm_arr[k];
            chi_arr[k + 1u] += dflux / dm_arr[k + 1u];
        }
    }

    // Pass 4: clamp, write out o3_vmr & accumulate diagnostics
    // Compute surface drydep scalar inside Pass 4 at k==0 to avoid an Apple Metal register-spill miscompilation
    // when indexing chi0_arr[0]/dm_arr[0] after the full-column loop.
    float tco_sum = 0.0f;
    float chem_sum = 0.0f;
    float chi_new_0 = 0.0f;
    float drydep_0 = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        float cn = clamp(chi_arr[k], 1.0e-10f, 4.0e-5f);
        o3_vmr[k * nc + col] = cn;
        tco_sum += cn * dn_air_arr[k];
        chem_sum += (cn - chi0_arr[k]) * M_O3_AIR * dm_arr[k];
        if (k == 0u) {
            chi_new_0 = cn;
            float chi_mid_0 = 0.5f * (chi0_arr[0] + chi_post_chem_0);
            drydep_0 = (chi_mid_0 * M_O3_AIR * dm_arr[0]) * k_dep_0;
        }
    }
    diag_out[0u * nc + col] = tco_sum / DU_CONV;
    diag_out[1u * nc + col] = chi_new_0 * 1.0e9f;
    diag_out[2u * nc + col] = drydep_0;
    diag_out[3u * nc + col] = chem_sum / max(dt, 1.0f);
}

// -------------------------------------------------------------------------
// 20e. Map-Free Autonomous Dynamic Lake 2-Layer FLake + Ice + Kahan Kernel
// -------------------------------------------------------------------------
inline void esm_qsat_lake(float temp_k, float pres_pa, bool over_ice, float t_freeze, float eps_w, float l_val, float rv, thread float& qs_out, thread float& dqs_out) {
    float tc = clamp(temp_k - t_freeze, -90.0f, 60.0f);
    float a = over_ice ? 21.875f : 17.269f;
    float b = over_ice ? 265.5f : 237.3f;
    float es = 610.94f * exp(a * tc / (tc + b));
    float p_eff = max(pres_pa - (1.0f - eps_w) * es, 100.0f);
    float qs = clamp(eps_w * es / p_eff, 1.0e-8f, 0.5f);
    float tk = max(temp_k, 180.0f);
    qs_out = qs;
    dqs_out = qs * l_val / (rv * tk * tk);
}

kernel void dynamic_lake_step_col(
    device const float* geom_in     [[buffer(0)]], // [3, nc]: f_cap, h_cap, v_cap_m3
    device const float* force_in    [[buffer(1)]], // [17, nc]
    device float* state_io          [[buffer(2)]], // [8, nc]: v_lake, v_comp, t_ml, t_bot, h_ml, h_ice, swe_ice, t_ice
    device float* diag_out          [[buffer(3)]], // [13, nc]: f_lake, h_lake, f_ice, t_rad, alb4, shf, lhf, evap, taux, tauy
    constant ulong4& u_p0           [[buffer(4)]], // [nc, 0, 0, 0]
    constant float4& f_p0           [[buffer(5)]], // [dt, k_ext_m1, T_FREEZE, SIGMA_SB]
    constant float4& f_p1           [[buffer(6)]], // [CP_D, L_V0, L_S0, L_F0]
    constant float4& f_p2           [[buffer(7)]], // [GRAVITY, KAPPA, EPS_WATER, R_V]
    constant float4& f_p3           [[buffer(8)]], // [EMISS_LAKE, Z0_LAKE_OPEN, Z0_LAKE_ICE, H_ML_MIN]
    constant float4& f_p4           [[buffer(9)]], // [KZ_THERMOCLINE, GAMMA_W_ICE, 0, 0]
    uint col                        [[thread_position_in_grid]]
) {
    const uint nc = uint(u_p0.x);
    if (col >= nc) return;

    const float dt = f_p0.x;
    const float k_ext = f_p0.y;
    const float T_FREEZE = f_p0.z;
    const float SIGMA_SB = f_p0.w;
    const float CP_D = f_p1.x;
    const float L_V0 = f_p1.y;
    const float L_S0 = f_p1.z;
    const float L_F0 = f_p1.w;
    const float GRAVITY = f_p2.x;
    const float KAPPA = f_p2.y;
    const float EPS_W = f_p2.z;
    const float R_V = f_p2.w;

    const float RHO_W = 1000.0f;
    const float CP_W = 4186.0f;
    const float RHO_ICE = 917.0f;
    const float CP_ICE = 2100.0f;
    const float K_ICE = 2.2f;
    const float K_SNOW = 0.25f;
    const float RHO_SNOW = 300.0f;
    const float EMISS = f_p3.x;
    const float T_MD = 277.13f;
    const float ALPHA_RHO = 6.8e-6f;
    const float H_MIN_ACT = 0.05f;
    const float Z0_OPEN = f_p3.y;
    const float Z0_ICE = f_p3.z;
    const float H_ML_MIN = f_p3.w;
    const float KZ_TH = f_p4.x;
    const float GAMMA_W = f_p4.y;

    float f_cap = geom_in[0u * nc + col];
    float h_cap = geom_in[1u * nc + col];
    float v_cap = geom_in[2u * nc + col];
    bool is_basin = (v_cap > 0.0f) && (f_cap > 1.0e-4f);

    float u1 = force_in[0u * nc + col];
    float v1 = force_in[1u * nc + col];
    float temp1 = force_in[2u * nc + col];
    float qv1 = force_in[3u * nc + col];
    float pres_sfc = force_in[4u * nc + col];
    float rho1 = force_in[5u * nc + col];
    float z_ref = force_in[6u * nc + col];
    float sw1_dir = force_in[7u * nc + col];
    float sw1_dif = force_in[8u * nc + col];
    float sw2_dir = force_in[9u * nc + col];
    float sw2_dif = force_in[10u * nc + col];
    float lw_dn = force_in[11u * nc + col];
    float pr_rain = max(force_in[12u * nc + col], 0.0f);
    float pr_snow = max(force_in[13u * nc + col], 0.0f);
    float mu0 = force_in[14u * nc + col];
    float area_c = force_in[15u * nc + col];
    float f_cor = force_in[16u * nc + col];

    float v_lake = state_io[0u * nc + col];
    float v_comp = state_io[1u * nc + col];
    float t_ml = state_io[2u * nc + col];
    float t_bot = state_io[3u * nc + col];
    float h_ml = state_io[4u * nc + col];
    float h_ice = state_io[5u * nc + col];
    float swe_ice = state_io[6u * nc + col];
    float t_ice = state_io[7u * nc + col];

    // 1. Hypsometry before step
    float phi = is_basin ? clamp(v_lake / max(v_cap, 1.0f), 0.0f, 1.0f) : 0.0f;
    float phi13 = (phi > 0.0f) ? pow(phi, 1.0f / 3.0f) : 0.0f;
    float f_raw = f_cap * phi13 * phi13;
    float h_raw = h_cap * phi13;
    bool active = is_basin && (h_raw >= H_MIN_ACT) && (f_raw > 1.0e-6f);
    float f_lake = active ? f_raw : 0.0f;
    float h_lake = active ? h_raw : 0.0f;

    // 2. Surface albedos
    float mu_s = clamp(mu0, 0.03f, 1.0f);
    float alb_open_dir = clamp(0.026f / (pow(mu_s, 1.7f) + 0.065f) + 0.15f * (mu_s - 0.1f) * (mu_s - 0.5f) * (mu_s - 1.0f), 0.04f, 0.45f);
    float alb_open_dif = 0.06f;
    float f_sn_i = swe_ice / (swe_ice + 20.0f);
    float alb_ice_v = 0.55f + (0.82f - 0.55f) * f_sn_i;
    float alb_ice_n = 0.30f + (0.52f - 0.30f) * f_sn_i;
    bool is_frozen = active && (h_ice > 1.0e-4f);

    float alb_vd = is_frozen ? alb_ice_v : alb_open_dir;
    float alb_vf = is_frozen ? alb_ice_v : alb_open_dif;
    float alb_nd = is_frozen ? alb_ice_n : alb_open_dir;
    float alb_nf = is_frozen ? alb_ice_n : alb_open_dif;

    if (!active) {
        float t_dry = clamp(temp1, T_FREEZE, 320.0f);
        state_io[0u * nc + col] = is_basin ? max(v_lake, 0.0f) : 0.0f;
        state_io[1u * nc + col] = is_basin ? v_comp : 0.0f;
        state_io[2u * nc + col] = t_dry;
        state_io[3u * nc + col] = t_dry;
        state_io[4u * nc + col] = 0.0f;
        state_io[5u * nc + col] = 0.0f;
        state_io[6u * nc + col] = 0.0f;
        state_io[7u * nc + col] = clamp(temp1, 180.0f, T_FREEZE);

        diag_out[0u * nc + col] = 0.0f;
        diag_out[1u * nc + col] = 0.0f;
        diag_out[2u * nc + col] = 0.0f;
        diag_out[3u * nc + col] = t_dry;
        diag_out[4u * nc + col] = alb_vd;
        diag_out[5u * nc + col] = alb_vf;
        diag_out[6u * nc + col] = alb_nd;
        diag_out[7u * nc + col] = alb_nf;
        diag_out[8u * nc + col] = 0.0f;
        diag_out[9u * nc + col] = 0.0f;
        diag_out[10u * nc + col] = 0.0f;
        diag_out[11u * nc + col] = 0.0f;
        diag_out[12u * nc + col] = 0.0f;
        return;
    }

    float area_lake = max(f_lake * area_c, 1.0f);
    float sw_abs = max(
        sw1_dir * (1.0f - alb_vd) + sw1_dif * (1.0f - alb_vf) +
        sw2_dir * (1.0f - alb_nd) + sw2_dif * (1.0f - alb_nf),
        0.0f
    );

    // 3. Bulk aerodynamic transfer
    float z0 = is_frozen ? Z0_ICE : Z0_OPEN;
    float zr = max(z_ref, 2.0f);
    float ln_z = log(zr / z0);
    float cd_neut = (KAPPA / ln_z) * (KAPPA / ln_z);
    float u_eff = sqrt(u1 * u1 + v1 * v1 + 0.25f);
    float t_air_sfc = temp1 + (GRAVITY / CP_D) * zr;
    float t_skin0 = is_frozen ? t_ice : t_ml;
    float ri_b = GRAVITY * zr * (t_air_sfc - t_skin0) / (max(t_air_sfc, 180.0f) * u_eff * u_eff);
    float stab = (ri_b >= 0.0f) ? (1.0f / (1.0f + 5.0f * min(ri_b, 2.0f))) : min(1.0f - 2.0f * max(ri_b, -2.0f), 2.0f);
    float cd = clamp(cd_neut * stab, 2.0e-4f, 5.0e-3f);
    float ga = max(rho1, 0.1f) * cd * u_eff;
    float tau_x = -ga * u1;
    float tau_y = -ga * v1;

    float h_liq = max(h_lake - (RHO_ICE / RHO_W) * h_ice, 0.0f);
    float h_ml_c = clamp(h_ml, min(H_ML_MIN, h_liq), max(h_liq, 0.05f));
    float h_bot_c = max(h_liq - h_ml_c, 0.0f);
    float c_ml = RHO_W * CP_W * max(h_ml_c, H_MIN_ACT);

    float shf_out = 0.0f, lhf_out = 0.0f, evap_out = 0.0f, dv_m3 = 0.0f;
    float t_ml_n = t_ml, t_bot_n = t_bot, h_ice_n = h_ice, swe_n = swe_ice, t_ice_n = t_ice;

    if (!is_frozen) {
        float qs_w, dqs_w;
        esm_qsat_lake(t_ml, pres_sfc, false, T_FREEZE, EPS_W, L_V0, R_V, qs_w, dqs_w);
        float f_sw_ml = (h_bot_c > 1.0e-3f) ? (-esm_expm1(-k_ext * h_ml_c)) : 1.0f;
        float sw_ml = f_sw_ml * sw_abs;
        float sw_bot = (1.0f - f_sw_ml) * sw_abs;

        float t0 = t_ml;
        float t03 = t0 * t0 * t0;
        float f_net0 = sw_ml + EMISS * lw_dn - EMISS * SIGMA_SB * t03 * t0 - CP_D * ga * (t0 - t_air_sfc) - L_V0 * ga * (qs_w - qv1) - L_F0 * pr_snow;
        float df_dt = 4.0f * EMISS * SIGMA_SB * t03 + CP_D * ga + L_V0 * ga * dqs_w;
        float dt_ml = (f_net0 * dt) / (c_ml + dt * df_dt);
        float t_ml_star = t0 + dt_ml;

        shf_out = CP_D * ga * (t_ml_star - t_air_sfc);
        float evap_raw = ga * (qs_w + dqs_w * dt_ml - qv1);
        float evap_max = (RHO_W * h_lake) / max(dt, 1.0f) + pr_rain + pr_snow;
        evap_out = min(evap_raw, evap_max);
        lhf_out = L_V0 * evap_out;
        dv_m3 = ((pr_rain + pr_snow - evap_out) * area_lake * dt) / RHO_W;

        t_bot_n = (h_bot_c > 1.0e-3f) ? (t_bot + (sw_bot * dt) / (RHO_W * CP_W * h_bot_c)) : t_ml_star;
        float freeze_def = max(T_FREEZE - t_ml_star, 0.0f);
        h_ice_n = min((c_ml * freeze_def) / (RHO_ICE * L_F0), (RHO_W / RHO_ICE) * h_lake);
        t_ml_n = clamp(t_ml_star, T_FREEZE, 330.0f);
        t_bot_n = clamp(t_bot_n, T_FREEZE, 330.0f);
        swe_n = 0.0f;
        t_ice_n = T_FREEZE;
    } else {
        swe_n = swe_ice + pr_snow * dt;
        h_ice_n = h_ice;
        float k_eff = 1.0f / (max(h_ice_n, 1.0e-3f) / K_ICE + (swe_n / RHO_SNOW) / K_SNOW);
        float t0 = clamp(t_ice, 180.0f, T_FREEZE);
        float qs_i, dqs_i;
        esm_qsat_lake(t0, pres_sfc, true, T_FREEZE, EPS_W, L_S0, R_V, qs_i, dqs_i);
        float t03 = t0 * t0 * t0;
        float f_net0 = sw_abs + EMISS * lw_dn - EMISS * SIGMA_SB * t03 * t0 - CP_D * ga * (t0 - t_air_sfc) - L_S0 * ga * (qs_i - qv1) + k_eff * (T_FREEZE - t0);
        float df_dt = 4.0f * EMISS * SIGMA_SB * t03 + CP_D * ga + L_S0 * ga * dqs_i + k_eff;
        float c_skin = RHO_ICE * CP_ICE * clamp(h_ice_n, 0.01f, 0.10f);
        float t_star = t0 + (f_net0 * dt) / (c_skin + dt * df_dt);

        float e_melt = max(t_star - T_FREEZE, 0.0f) * (c_skin + dt * df_dt);
        t_ice_n = clamp(t_star, 180.0f, T_FREEZE);
        shf_out = CP_D * ga * (t_ice_n - t_air_sfc);
        float evap_raw = ga * (qs_i + dqs_i * (t_ice_n - t0) - qv1);
        float avail_si = swe_n + RHO_ICE * h_ice_n;
        evap_out = min(evap_raw, avail_si / max(dt, 1.0f));
        lhf_out = L_S0 * evap_out;

        float sub_m = evap_out * dt;
        float dm_sn_sub = (sub_m >= 0.0f) ? min(swe_n, sub_m) : sub_m;
        swe_n = max(swe_n - dm_sn_sub, 0.0f);
        float dm_ic_sub = max(sub_m - dm_sn_sub, 0.0f);
        float dh_ic_sub = min(h_ice_n, dm_ic_sub / RHO_ICE);
        h_ice_n = max(h_ice_n - dh_ic_sub, 0.0f);

        float dm_sn_mlt = min(swe_n, e_melt / L_F0);
        swe_n = max(swe_n - dm_sn_mlt, 0.0f);
        float e_rem = max(e_melt - dm_sn_mlt * L_F0, 0.0f);
        float dh_ic_mlt = min(h_ice_n, e_rem / (RHO_ICE * L_F0));
        float e_excess_ml = max(e_rem - dh_ic_mlt * RHO_ICE * L_F0, 0.0f);
        h_ice_n = max(h_ice_n - dh_ic_mlt, 0.0f);

        float f_cond_b = k_eff * (T_FREEZE - t_ice_n);
        float r_und = (GAMMA_W / max(h_ml_c, H_MIN_ACT)) * dt;
        float fac_u = -esm_expm1(-min(max(r_und, 0.0f), 40.0f));
        float dt_ml_u = max(t_ml - T_FREEZE, 0.0f) * fac_u;
        float e_und = c_ml * dt_ml_u;
        t_ml_n = max(t_ml - dt_ml_u, T_FREEZE);
        t_bot_n = t_bot;
        float dh_base = (f_cond_b * dt - e_und) / (RHO_ICE * L_F0);
        h_ice_n = clamp(h_ice_n + dh_base, 0.0f, (RHO_W / RHO_ICE) * h_lake);

        float dm_sn_dump = 0.0f;
        if (h_ice_n <= 1.0e-4f) {
            dm_sn_dump = swe_n;
            swe_n = 0.0f;
            h_ice_n = 0.0f;
            t_ml_n = max(t_ml_n + (e_excess_ml - L_F0 * dm_sn_dump) / c_ml, T_FREEZE);
        }
        dv_m3 = ((pr_rain * dt + dm_sn_mlt + dm_sn_dump - dh_ic_sub * RHO_ICE) * area_lake) / RHO_W;
    }

    // Neumaier/Kahan compensated volume addition
    float y_k = dv_m3 + v_comp;
    float t_k = v_lake + y_k;
    float c_k = (fabs(v_lake) >= fabs(y_k)) ? ((v_lake - t_k) + y_k) : ((y_k - t_k) + v_lake);
    float v_new = max(t_k, 0.0f);

    // 5. Post-step hypsometry & 2-layer vertical mixing
    float phi2 = clamp(v_new / max(v_cap, 1.0f), 0.0f, 1.0f);
    float phi2_13 = (phi2 > 0.0f) ? pow(phi2, 1.0f / 3.0f) : 0.0f;
    float f_raw2 = f_cap * phi2_13 * phi2_13;
    float h_raw2 = h_cap * phi2_13;
    bool act2 = (h_raw2 >= H_MIN_ACT) && (f_raw2 > 1.0e-6f);
    float f_lake2 = act2 ? f_raw2 : 0.0f;
    float h_lake2 = act2 ? h_raw2 : 0.0f;

    if (!act2) {
        if (active && swe_n > 0.0f) {
            // Preserve snow-on-ice water mass inside basin storage when lake shrinks below active threshold
            float dv_ds = (swe_n * area_lake) / RHO_W;
            float y_k2 = dv_ds + c_k;
            float t_k2 = v_new + y_k2;
            c_k = (fabs(v_new) >= fabs(y_k2)) ? ((v_new - t_k2) + y_k2) : ((y_k2 - t_k2) + v_new);
            v_new = max(t_k2, 0.0f);
            phi2 = clamp(v_new / max(v_cap, 1.0f), 0.0f, 1.0f);
            phi2_13 = (phi2 > 0.0f) ? pow(phi2, 1.0f / 3.0f) : 0.0f;
            f_raw2 = f_cap * phi2_13 * phi2_13;
            h_raw2 = h_cap * phi2_13;
            act2 = (h_raw2 >= H_MIN_ACT) && (f_raw2 > 1.0e-6f);
            f_lake2 = act2 ? f_raw2 : 0.0f;
            h_lake2 = act2 ? h_raw2 : 0.0f;
        }
        h_ice_n = 0.0f;
        swe_n = 0.0f;
    } else {
        float scale_a = (f_lake > 1.0e-6f) ? (f_lake / max(f_lake2, 1.0e-6f)) : 1.0f;
        h_ice_n = min(h_ice_n * scale_a, (RHO_W / RHO_ICE) * h_lake2);
        swe_n = swe_n * scale_a;
    }

    float h_liq2 = max(h_lake2 - (RHO_ICE / RHO_W) * h_ice_n, 0.0f);
    float h_ml_min2 = min(H_ML_MIN, h_liq2);
    float h_ml2 = clamp(h_ml_c, h_ml_min2, h_liq2);
    float h_bot2 = max(h_liq2 - h_ml2, 0.0f);

    float dm1 = t_ml_n - T_MD;
    float dm2 = t_bot_n - T_MD;
    float rho_ml = RHO_W * (1.0f - ALPHA_RHO * dm1 * dm1);
    float rho_bot = RHO_W * (1.0f - ALPHA_RHO * dm2 * dm2);

    float t_ml2 = t_ml_n;
    float t_bot2 = t_bot_n;
    bool overturn = act2 && (h_bot2 > 1.0e-3f) && (rho_ml >= rho_bot);
    if (overturn) {
        float t_mix = (h_ml2 * t_ml2 + h_bot2 * t_bot2) / max(h_liq2, 1.0e-3f);
        t_ml2 = t_mix;
        t_bot2 = t_mix;
        h_ml2 = h_liq2;
        h_bot2 = 0.0f;
    } else if (act2 && (h_liq2 > H_ML_MIN + 1.0e-3f) && (h_ice_n <= 1.0e-4f)) {
        float drho = max(rho_bot - rho_ml, 0.0f);
        float n_bv = sqrt((GRAVITY / RHO_W) * drho / max(h_liq2, 1.0f));
        float u_star_w = sqrt(max(rho1, 0.1f) / RHO_W) * sqrt(cd) * u_eff;
        float h_eq = clamp((0.25f * u_star_w) / (fabs(f_cor) + 0.15f * n_bv + 1.0e-4f), h_ml_min2, h_liq2);
        float rel_m = -esm_expm1(-dt / 86400.0f);
        float h_ml_new = clamp(h_ml2 + (h_eq - h_ml2) * rel_m, h_ml_min2, h_liq2);
        float dh = h_ml_new - h_ml2;
        float h_bot_new = max(h_liq2 - h_ml_new, 0.0f);
        if (dh > 0.0f) {
            t_ml2 = (h_ml2 * t_ml2 + dh * t_bot2) / max(h_ml_new, 1.0e-3f);
        } else if (dh < 0.0f && h_bot_new > 1.0e-3f) {
            t_bot2 = (h_bot2 * t_bot2 + (-dh) * t_ml2) / max(h_bot_new, 1.0e-3f);
        }
        h_ml2 = h_ml_new;
        h_bot2 = h_bot_new;
    }

    if (act2 && (h_ml2 > 1.0e-3f) && (h_bot2 > 1.0e-3f)) {
        float h_harm = (h_ml2 * h_bot2) / max(h_liq2, 1.0e-3f);
        float r_dif = KZ_TH / max(h_harm * 0.5f * h_liq2, 1.0e-2f);
        float f_dif = -esm_expm1(-min(max(r_dif * dt, 0.0f), 40.0f));
        float d_t = t_ml2 - t_bot2;
        t_ml2 = t_ml2 - d_t * f_dif * (h_bot2 / max(h_liq2, 1.0e-3f));
        t_bot2 = t_bot2 + d_t * f_dif * (h_ml2 / max(h_liq2, 1.0e-3f));
    } else if (act2) {
        t_bot2 = t_ml2;
    }

    t_ml2 = clamp(t_ml2, T_FREEZE, 330.0f);
    t_bot2 = clamp(t_bot2, T_FREEZE, 330.0f);
    float f_ice2 = (act2 && (h_ice_n > 1.0e-4f)) ? 1.0f : 0.0f;
    float t_rad2 = (f_ice2 > 0.5f) ? t_ice_n : t_ml2;

    state_io[0u * nc + col] = v_new;
    state_io[1u * nc + col] = c_k;
    state_io[2u * nc + col] = t_ml2;
    state_io[3u * nc + col] = t_bot2;
    state_io[4u * nc + col] = h_ml2;
    state_io[5u * nc + col] = h_ice_n;
    state_io[6u * nc + col] = swe_n;
    state_io[7u * nc + col] = t_ice_n;

    diag_out[0u * nc + col] = f_lake2;
    diag_out[1u * nc + col] = h_lake2;
    diag_out[2u * nc + col] = f_ice2;
    diag_out[3u * nc + col] = t_rad2;
    diag_out[4u * nc + col] = alb_vd;
    diag_out[5u * nc + col] = alb_vf;
    diag_out[6u * nc + col] = alb_nd;
    diag_out[7u * nc + col] = alb_nf;
    diag_out[8u * nc + col] = shf_out;
    diag_out[9u * nc + col] = lhf_out;
    diag_out[10u * nc + col] = evap_out;
    diag_out[11u * nc + col] = tau_x;
    diag_out[12u * nc + col] = tau_y;
}

// -------------------------------------------------------------------------
// 20e-0. SCALE-LT Explicit Bulk Lightning: CFL-Subcycled Periodic Horizontal
//        Donor-Cell Advection Step (1 thread per (species, k, c, iy, ix))
// -------------------------------------------------------------------------
kernel void explicit_lightning_hadv_step(
    device const float* q_chg_in  [[buffer(0)]], // [5, nz, nc, ny, nx]
    device float* q_chg_out       [[buffer(1)]], // [5, nz, nc, ny, nx]
    device const float* u_opt     [[buffer(2)]], // [nz, nc, ny, nx] or dummy
    device const float* v_opt     [[buffer(3)]], // [nz, nc, ny, nx] or dummy
    constant ulong4& u_p0         [[buffer(4)]], // [nz, nc, ny, nx]
    constant ulong4& u_p1         [[buffer(5)]], // [flags, 0, 0, 0]
    constant float4& f_p0         [[buffer(6)]], // [dt_sub, c_max_x, c_max_y, inv_dx]
    constant float4& f_p1         [[buffer(7)]], // [inv_dy, 0, 0, 0]
    uint tid                      [[thread_position_in_grid]]
) {
    ulong nz = ulong(u_p0.x);
    ulong nc = ulong(u_p0.y);
    ulong ny = ulong(u_p0.z);
    ulong nx = ulong(u_p0.w);
    ulong tid_u = ulong(tid);
    ulong M = nc * ny * nx;
    ulong nz_M = nz * M;
    ulong tot = 5ul * nz_M;
    if (tid_u >= tot || nz == 0ul || M == 0ul) return;

    uint flags = uint(u_p1.x);
    bool has_u = ((flags & 1u) != 0u) && (nx > 1ul);
    bool has_v = ((flags & 2u) != 0u) && (ny > 1ul);

    ulong rem0 = tid_u % nz_M;
    ulong s = tid_u / nz_M;
    ulong k = rem0 / M;
    ulong col = rem0 % M;

    ulong ix = col % nx;
    ulong rem = col / nx;
    ulong iy = rem % ny;
    ulong c = rem / ny;

    ulong ix_p = (ix + 1ul < nx) ? (ix + 1ul) : 0ul;
    ulong ix_m = (ix > 0ul) ? (ix - 1ul) : (nx - 1ul);
    ulong iy_p = (iy + 1ul < ny) ? (iy + 1ul) : 0ul;
    ulong iy_m = (iy > 0ul) ? (iy - 1ul) : (ny - 1ul);

    ulong col_xp = (c * ny + iy) * nx + ix_p;
    ulong col_xm = (c * ny + iy) * nx + ix_m;
    ulong col_yp = (c * ny + iy_p) * nx + ix;
    ulong col_ym = (c * ny + iy_m) * nx + ix;

    ulong k_off = k * M;
    ulong s_k_off = s * nz_M + k_off;
    float q_orig = q_chg_in[tid_u];
    float q_val = q_orig;

    float dt_sub = f_p0.x;
    float c_max_x = f_p0.y;
    float c_max_y = f_p0.z;
    float inv_dx = f_p0.w;
    float inv_dy = f_p1.x;

    if (has_u) {
        float u_r = clamp(u_opt[k_off + col], -c_max_x, c_max_x);
        float u_l = clamp(u_opt[k_off + col_xm], -c_max_x, c_max_x);
        float q_xp = q_chg_in[s_k_off + col_xp];
        float q_xm = q_chg_in[s_k_off + col_xm];
        float fx_r = max(u_r, 0.0f) * q_orig + min(u_r, 0.0f) * q_xp;
        float fx_l = max(u_l, 0.0f) * q_xm + min(u_l, 0.0f) * q_orig;
        q_val -= (dt_sub * inv_dx) * (fx_r - fx_l);
    }
    if (has_v) {
        float v_u = clamp(v_opt[k_off + col], -c_max_y, c_max_y);
        float v_d = clamp(v_opt[k_off + col_ym], -c_max_y, c_max_y);
        float q_yp = q_chg_in[s_k_off + col_yp];
        float q_ym = q_chg_in[s_k_off + col_ym];
        float fy_u = max(v_u, 0.0f) * q_orig + min(v_u, 0.0f) * q_yp;
        float fy_d = max(v_d, 0.0f) * q_ym + min(v_d, 0.0f) * q_orig;
        q_val -= (dt_sub * inv_dy) * (fy_u - fy_d);
    }
    q_chg_out[tid_u] = q_val;
}

// Register/simd_shuffle fused 2D CRM lightning horizontal donor-cell advection across all n_sub substeps.
// Launches 1 kernel instead of n_sub ping-pong kernels when ny == 1 and 1 < nx <= 32 (32 % nx == 0).
kernel void explicit_lightning_hadv_simd_2d(
    device const float* q_chg_in  [[buffer(0)]], // [5, nz, nc, 1, nx]
    device float* q_chg_out       [[buffer(1)]], // [5, nz, nc, 1, nx]
    device const float* u_opt     [[buffer(2)]], // [nz, nc, 1, nx]
    constant ulong4& u_p0         [[buffer(3)]], // [nz, nc, nx, n_sub]
    constant float4& f_p0         [[buffer(4)]], // [dt_sub*inv_dx, c_max_x, 0, 0]
    uint lid                      [[thread_position_in_threadgroup]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]]
) {
    ulong nz = ulong(u_p0.x);
    ulong nc = ulong(u_p0.y);
    uint nx = uint(u_p0.z);
    uint n_sub = uint(u_p0.w);
    if (nz == 0ul || nc == 0ul || nx <= 1u) return;

    uint rows_per_tg = 32u / nx;
    uint r_loc = lid / nx;
    uint ix = lid & (nx - 1u);
    ulong row_id = ulong(tg_id) * ulong(rows_per_tg) + ulong(r_loc);
    ulong n_rows = 5ul * nz * nc;
    bool active = (r_loc < rows_per_tg) && (row_id < n_rows);
    ulong row_s = active ? row_id : 0ul;
    ulong k_c = row_s % (nz * nc);

    uint mask = nx - 1u;
    uint lane_base = simd_lane & (~mask);
    ushort l_xm1 = ushort(lane_base + ((ix + nx - 1u) & mask));
    ushort l_xp1 = ushort(lane_base + ((ix + 1u) & mask));

    float dt_inv_dx = f_p0.x;
    float c_max_x = f_p0.y;
    float q = q_chg_in[row_s * ulong(nx) + ulong(ix)];
    float u_r = clamp(u_opt[k_c * ulong(nx) + ulong(ix)], -c_max_x, c_max_x);

    for (uint sub = 0u; sub < n_sub; ++sub) {
        float q_xp = simd_shuffle(q, l_xp1);
        float fx_r = max(u_r, 0.0f) * q + min(u_r, 0.0f) * q_xp;
        float fx_l = simd_shuffle(fx_r, l_xm1);
        q -= dt_inv_dx * (fx_r - fx_l);
    }
    if (active) {
        q_chg_out[row_s * ulong(nx) + ulong(ix)] = q;
    }
}

// Shared-memory fused 3D CRM lightning horizontal donor-cell advection across all n_sub substeps.
// Uses Y-folded multi-point mapping (1..4 cols/thread) so 8x8..40x40 (ny*nx <= 1600) run in 1 kernel with <=19.2 KB SMEM.
kernel void explicit_lightning_hadv_tg_3d(
    device const float* q_chg_in  [[buffer(0)]], // [5, nz, nc, ny, nx]
    device float* q_chg_out       [[buffer(1)]], // [5, nz, nc, ny, nx]
    device const float* u_opt     [[buffer(2)]], // [nz, nc, ny, nx]
    device const float* v_opt     [[buffer(3)]], // [nz, nc, ny, nx]
    constant ulong4& u_p0         [[buffer(4)]], // [nz, nc, (ny<<16)|nx, n_sub]
    constant float4& f_p0         [[buffer(5)]], // [dt_sub*inv_dx, dt_sub*inv_dy, c_max_x, c_max_y]
    uint lid                      [[thread_position_in_threadgroup]],
    uint row_id                   [[threadgroup_position_in_grid]]
) {
    ulong nz = ulong(u_p0.x);
    ulong nc = ulong(u_p0.y);
    uint ny = uint(u_p0.z >> 16);
    uint nx = uint(u_p0.z & 0xFFFFul);
    uint n_sub = uint(u_p0.w);
    uint stride_c = ny * nx;
    uint bdim = (stride_c <= 256u) ? stride_c : ((stride_c == 576u) ? 192u : ((stride_c <= 1024u) ? 256u : 416u));
    if (nz == 0ul || nc == 0ul || ny <= 1u || nx <= 1u || stride_c > 1600u || lid >= bdim) return;

    ulong n_rows = 5ul * nz * nc;
    ulong row_u = ulong(row_id);
    if (row_u >= n_rows) return;
    ulong k_c = row_u % (nz * nc);
    ulong row_base = row_u * ulong(stride_c);
    ulong kc_base = k_c * ulong(stride_c);

    uint n_pts = (stride_c + bdim - 1u) / bdim;
    float dt_inv_dx = f_p0.x;
    float dt_inv_dy = f_p0.y;
    float c_max_x = f_p0.z;
    float c_max_y = f_p0.w;

    uint c_p[4];
    uint l_xp1[4], l_xm1[4], l_yp1[4], l_ym1[4];
    float q_p[4], ur_p[4], vu_p[4];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        c_p[p] = lid + p * bdim;
        if (p < n_pts && c_p[p] < stride_c) {
            uint cp = c_p[p];
            uint iy = cp / nx;
            uint ix = cp - iy * nx;
            l_xp1[p] = iy * nx + ((ix + 1u < nx) ? (ix + 1u) : 0u);
            l_xm1[p] = iy * nx + ((ix > 0u) ? (ix - 1u) : (nx - 1u));
            l_yp1[p] = ((iy + 1u < ny) ? (iy + 1u) : 0u) * nx + ix;
            l_ym1[p] = ((iy > 0u) ? (iy - 1u) : (ny - 1u)) * nx + ix;
            q_p[p] = q_chg_in[row_base + ulong(cp)];
            ur_p[p] = clamp(u_opt[kc_base + ulong(cp)], -c_max_x, c_max_x);
            vu_p[p] = clamp(v_opt[kc_base + ulong(cp)], -c_max_y, c_max_y);
        } else {
            l_xp1[p] = 0u; l_xm1[p] = 0u; l_yp1[p] = 0u; l_ym1[p] = 0u;
            q_p[p] = 0.0f; ur_p[p] = 0.0f; vu_p[p] = 0.0f;
        }
    }

    threadgroup float sm_q[1600];
    threadgroup float sm_fx[1600];
    threadgroup float sm_fy[1600];

    for (uint sub = 0u; sub < n_sub; ++sub) {
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            if (p < n_pts && c_p[p] < stride_c) {
                sm_q[c_p[p]] = q_p[p];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            if (p < n_pts && c_p[p] < stride_c) {
                uint cp = c_p[p];
                sm_fx[cp] = max(ur_p[p], 0.0f) * q_p[p] + min(ur_p[p], 0.0f) * sm_q[l_xp1[p]];
                sm_fy[cp] = max(vu_p[p], 0.0f) * q_p[p] + min(vu_p[p], 0.0f) * sm_q[l_yp1[p]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            if (p < n_pts && c_p[p] < stride_c) {
                uint cp = c_p[p];
                q_p[p] -= dt_inv_dx * (sm_fx[cp] - sm_fx[l_xm1[p]]) + dt_inv_dy * (sm_fy[cp] - sm_fy[l_ym1[p]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        if (p < n_pts && c_p[p] < stride_c) {
            q_chg_out[row_base + ulong(c_p[p])] = q_p[p];
        }
    }
}

// -------------------------------------------------------------------------
// 20e. SCALE-LT Explicit Bulk Lightning: Fused Charging, Implicit
//      Sedimentation, Melting, Ionic Relaxation, & Poisson RHS (1 thread / subcol)
//      AOBA Formulation Eqs. (5.19)-(5.20)
// -------------------------------------------------------------------------
kernel void explicit_lightning_charge_col(
    device const float* q_chg_in    [[buffer(0)]],  // [5, nz, nc, ny, nx] (post-hadv)
    device float* q_chg_out         [[buffer(1)]],  // [5, nz, nc, ny, nx]
    device float* rhs_phys_out      [[buffer(2)]],  // [nz, nc, ny, nx] = rho_q_tot * dz / eps0
    device float* ccd_km_out        [[buffer(3)]],  // [nc, ny, nx]
    device const float* rho_d       [[buffer(4)]],  // [nz, nc, ny, nx]
    device const float* theta_m     [[buffer(5)]],  // [nz, nc, ny, nx]
    device const float* q_v         [[buffer(6)]],  // [nz, nc, ny, nx]
    device const float* q_c         [[buffer(7)]],  // [nz, nc, ny, nx]
    device const float* q_i         [[buffer(8)]],  // [nz, nc, ny, nx]
    device const float* q_p         [[buffer(9)]],  // [nz, nc, ny, nx]
    device const float* q_r_opt     [[buffer(10)]], // [nz, nc, ny, nx] or dummy
    device const float* q_s_opt     [[buffer(11)]], // [nz, nc, ny, nx] or dummy
    device const float* q_g_opt     [[buffer(12)]], // [nz, nc, ny, nx] or dummy
    device const float* n_i_opt     [[buffer(13)]], // [nz, nc, ny, nx] or dummy
    device const float* n_s_opt     [[buffer(14)]], // [nz, nc, ny, nx] or dummy
    device const float* n_g_opt     [[buffer(15)]], // [nz, nc, ny, nx] or dummy
    device const float* w_stag      [[buffer(16)]], // [nz+1, nc, ny, nx]
    device const float* z_c         [[buffer(17)]], // [nz, z_cols]
    device const float* dz_c        [[buffer(18)]], // [nz, z_cols]
    constant ulong4& u_p0           [[buffer(19)]], // [nz, nc, ny, nx]
    constant ulong4& u_p1           [[buffer(20)]], // [flags, z_cols, 0, 0]
    constant float4& f_p0           [[buffer(21)]], // [dx, dy, dt, rd_over_cv]
    constant float4& f_p1           [[buffer(22)]], // [p_ref, r_d, rv_over_rd, t_freeze]
    constant float4& f_p2           [[buffer(23)]], // [rho_rain, rho_snow, rho_graupel, t0_precip]
    constant float4& f_p3           [[buffer(24)]], // [t00_precip, t0_graupel, t00_graupel, inv_eps0]
    device const float* n_c_opt     [[buffer(25)]], // [nz, nc, ny, nx] or dummy
    device float* n_cyc_out         [[buffer(26)]], // [nc, ny, nx] multi-flash recycling multiplier
    constant float4& f_p4           [[buffer(27)]], // [rar_half, w_charge_half_ref, nc_charge_half, dq_max_c]
    constant float4& f_p5           [[buffer(28)]], // [rebound_frac, tau_ion_s, q_break_c_m3, q_safety_clamp]
    uint col                        [[thread_position_in_grid]]
) {
    uint nz = uint(u_p0.x);
    uint nc = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    ulong M_u = ulong(nc) * ulong(ny) * ulong(nx);
    if (ulong(col) >= M_u || nz == 0u || nz > RAD_MAX_NZ) return;

    uint flags = uint(u_p1.x);
    uint z_cols = uint(u_p1.y);
    bool has_6q  = (flags & 1u) != 0u;
    bool has_qr  = (flags & 2u) != 0u;
    bool has_qs  = (flags & 4u) != 0u;
    bool has_ni  = (flags & 8u) != 0u;
    bool has_ns  = (flags & 16u) != 0u;
    bool has_ng  = (flags & 32u) != 0u;
    bool has_nc  = (flags & 64u) != 0u;

    float dx = f_p0.x;
    float dy = f_p0.y;
    float dt = f_p0.z;
    float rd_over_cv = f_p0.w;
    float p_ref = f_p1.x;
    float r_d = f_p1.y;
    float rv_over_rd = f_p1.z;
    float t_freeze = f_p1.w;
    float rho_rain = f_p2.x;
    float rho_snow = f_p2.y;
    float rho_graupel = f_p2.z;
    float t0_precip = f_p2.w;
    float t00_precip = f_p3.x;
    float t0_graupel = f_p3.y;
    float t00_graupel = f_p3.z;
    float inv_eps0 = f_p3.w;

    uint rem = col / nx;
    uint c = rem / ny;
    uint zc_col = (z_cols > 1u) ? c : 0u;

    const float PI_F = 3.141592653589793f;
    const float RHO_AIR_REF = 1.225f;
    const float RHO_CLOUD_ICE = 500.0f;
    const float DQ_MAX = f_p4.w;
    const float REBOUND_GI = f_p5.x;
    const float TAU_ION = max(f_p5.y, 1.0f);
    const float Q_BREAK = max(f_p5.z, 1.0e-12f);
    const float Q_SAFETY = max(f_p5.w, 1.0e-6f);
    bool is_3d = (ny > 1u) && (nx > 1u);
    const float DX_CORE_REF = 500.0f;
    float dx_eff = max(sqrt(dx * dy), DX_CORE_REF);
    float lwc_scale = sqrt(dx_eff / DX_CORE_REF);
    float c_clump = dx_eff / DX_CORE_REF;
    float w_half_3d = is_3d ? 0.62f : 1.0f;
    float rar_half = f_p4.x;
    float rar_half2 = rar_half * rar_half;
    float w_half = clamp(f_p4.y * pow(2000.0f / dx_eff, 0.35f) * w_half_3d, 0.1f, 6.5f);
    float w_half2 = w_half * w_half;
    float nc_half = max(f_p4.z, 1.0f);
    float decay_ion = exp(-dt / TAU_ION);
    float dt_chg = TAU_ION * (-esm_expm1(-dt / TAU_ION));
    float decay_dry = exp(-dt / 300.0f);
    float melt_time_fac = 1.0f - exp(-dt / 180.0f);

#ifdef __CUDACC__
    const uint _sm_str = blockDim.x;
    const uint _sm_off = threadIdx.x;
    const _AobaSmemColArr temp_arr  {(0u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr dq_i_arr  {(1u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr dq_s_arr  {(2u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr melt_to_r {(3u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr rho_sum   {(4u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr vt_k      {(5u * nz) * _sm_str + _sm_off, _sm_str};
    const _AobaSmemColArr d_p       {(6u * nz) * _sm_str + _sm_off, _sm_str};
#define c_p vt_k
#else
    float temp_arr[RAD_MAX_NZ];
    float dq_i_arr[RAD_MAX_NZ];
    float dq_s_arr[RAD_MAX_NZ];
    float melt_to_r[RAD_MAX_NZ];
    float rho_sum[RAD_MAX_NZ];
    float vt_k[RAD_MAX_NZ];
    float d_p[RAD_MAX_NZ];
#define c_p vt_k
#endif

    float z_freeze = 0.0f;
    float z_ice_top = 0.0f;
    float max_peak_q_raw = 0.0f;
    bool has_new_chg = false;

    // Pass 0: Thermodynamics, hydrometeor properties, Takahashi charging, cold-cloud depth
    for (uint k = 0u; k < nz; ++k) {
        ulong idx = ulong(k) * M_u + ulong(col);
        float rd = rho_d[idx];
        float th = theta_m[idx];
        float qv = max(q_v[idx], 0.0f);
        float arg = max(r_d * rd * th / p_ref, 1.0e-8f);
        float exner = pow(arg, rd_over_cv);
        float temp = exner * (th / (1.0f + rv_over_rd * qv));
        temp_arr[k] = temp;
        melt_to_r[k] = 0.0f;
        rho_sum[k] = 0.0f;

        float rho_pos = max(rd, 1.0e-4f);
        float qc_p = max(q_c[idx], 0.0f);
        float qi_p = max(q_i[idx], 0.0f);
        float qs_v, qg_v;
        if (has_6q) {
            qs_v = has_qs ? max(q_s_opt[idx], 0.0f) : 0.0f;
            qg_v = max(q_g_opt[idx], 0.0f);
        } else {
            float f_ice_p = clamp((t0_precip - temp) / max(t0_precip - t00_precip, 1.0f), 0.0f, 1.0f);
            float f_graup = 0.25f * clamp((temp - t00_graupel) / max(t0_graupel - t00_graupel, 1.0f), 0.0f, 1.0f);
            float qp_p = max(q_p[idx], 0.0f);
            float qp_ice = f_ice_p * qp_p;
            qg_v = qp_ice * f_graup;
            qs_v = qp_ice * (1.0f - f_graup);
        }

        float z_val = z_c[ulong(k) * ulong(z_cols) + ulong(zc_col)];
        if (temp >= t_freeze && z_val < 12000.0f && z_val > z_freeze) z_freeze = z_val;
        if ((qi_p + qs_v + qg_v) >= 1.0e-5f && z_val < 22000.0f && z_val > z_ice_top) z_ice_top = z_val;

        float rho_fac = sqrt(RHO_AIR_REF / rho_pos);
        float vtg = 0.0f;
        float dg = 2.0e-4f;
        float ng_v = 1.0f;
        if (qg_v > 1.0e-7f) {
            float mg = rho_pos * qg_v;
            float ng_mp = max(4.0e6f * sqrt(sqrt(max(mg / (PI_F * rho_graupel * 4.0e6f) + 1.0e-24f, 1.0e-24f))), 1.0f);
            ng_v = has_ng ? max(max(rho_pos * n_g_opt[idx], 1.0f), 0.65f * ng_mp) : ng_mp;
            dg = clamp(pow(6.0f * mg / (PI_F * rho_graupel * ng_v) + 1.0e-20f, 1.0f / 3.0f), 2.0e-4f, 1.5e-2f);
            vtg = clamp(94.5f * sqrt(dg) * rho_fac, 0.5f, 12.0f);
        }
        vt_k[k] = vtg;

        // Takahashi (1978) / Sato et al. (2019) polarity-reversal charging (Eq. 5.19)
        // Compute cloud-ice and snow sizes/fall-speeds strictly inside active mixed-phase riming zones
        float t_c = temp - t_freeze;
        float dq_i = 0.0f;
        float dq_s = 0.0f;
        if (t_c < 0.0f && qg_v > 1.0e-6f && qc_p > 0.0f && (qi_p > 1.0e-7f || qs_v > 1.0e-6f)) {
            float lwc = 1.0e3f * rho_pos * qc_p * lwc_scale;
            float t_rev = -10.0f - 10.0f * tanh(0.65f * (lwc - 0.55f));
            float pol = tanh((t_c - t_rev) * 0.25f);
            float lwc_f = lwc / (lwc + 0.15f);
            float t_gate = esm_sigmoid((t_c + 40.0f) / 3.0f) * esm_sigmoid(-t_c / 1.5f);
            float rar = lwc * vtg;
            float rar_g = (rar * rar) / (rar * rar + rar_half2);
            float w_up = max(0.5f * (w_stag[idx] + w_stag[idx + M_u]), 0.0f);
            float w_up2 = w_up * w_up;
            float w_g = w_up2 / (w_up2 + w_half2);
            float f_drop = 1.0f;
            if (has_nc) {
                float nc_stp = max(RHO_AIR_REF * n_c_opt[idx], 0.0f);
                float x_nc = nc_stp / nc_half;
                float x_nc3 = x_nc * x_nc * x_nc;
                f_drop = clamp(0.003f + (3.347f * x_nc3) / (1.0f + x_nc3), 0.0f, 3.35f);
            }
            float dq_i_raw = 0.0f;
            float dq_s_raw = 0.0f;
            float dq_coll = DQ_MAX * pol * lwc_f * t_gate * rar_g * w_g * f_drop;
            if (qi_p > 1.0e-7f) {
                float mi = rho_pos * qi_p;
                float ni_mp = max(1.0e5f * sqrt(max(mi * 1.0e3f, 0.0f)), 1.0f);
                float ni_v = has_ni ? max(max(rho_pos * n_i_opt[idx], 1.0f), 0.65f * ni_mp) : ni_mp;
                // Hallett-Mossop secondary rime-splintering ice multiplication (-9..-2 C; Mossop, 1976)
                float w_hm = max(1.0f - fabs(t_c + 5.5f) / 3.5f, 0.0f);
                float ni_hm = 4.0e4f * w_hm * (lwc / (lwc + 0.10f));
                ni_v = max(ni_v, ni_hm);
                float di = clamp(pow(6.0f * mi / (PI_F * RHO_CLOUD_ICE * ni_v) + 1.0e-20f, 1.0f / 3.0f), 2.0e-5f, 5.0e-4f);
                float vti = clamp(0.45f * rho_fac, 0.05f, 1.5f);
                float dgi = dg + di;
                float r_gi = c_clump * REBOUND_GI * (0.25f * PI_F) * (dgi * dgi) * fabs(vtg - vti) * ng_v * ni_v;
                dq_i_raw = -dt_chg * r_gi * dq_coll;
            }
            if (qs_v > 1.0e-6f) {
                float ms = rho_pos * qs_v;
                float ns_mp = max(3.0e6f * sqrt(sqrt(max(ms / (PI_F * rho_snow * 3.0e6f) + 1.0e-24f, 1.0e-24f))), 1.0f);
                float ns_v = has_ns ? max(max(rho_pos * n_s_opt[idx], 1.0f), 0.65f * ns_mp) : ns_mp;
                float ds = clamp(pow(6.0f * ms / (PI_F * rho_snow * ns_v) + 1.0e-20f, 1.0f / 3.0f), 1.0e-4f, 6.0e-3f);
                float vts = clamp(4.84f * sqrt(sqrt(ds)) * rho_fac, 0.2f, 3.0f);
                float dgs = dg + ds;
                float r_gs = c_clump * REBOUND_GI * (0.25f * PI_F) * (dgs * dgs) * fabs(vtg - vts) * ng_v * ns_v;
                dq_s_raw = -dt_chg * r_gs * dq_coll;
            }
            float dq_g_raw = -(dq_i_raw + dq_s_raw);
            float peak_q = max(fabs(dq_i_raw), max(fabs(dq_s_raw), fabs(dq_g_raw)));
            if (peak_q > max_peak_q_raw) max_peak_q_raw = peak_q;
            dq_i = dq_i_raw;
            dq_s = dq_s_raw;
            if (dq_i != 0.0f || dq_s != 0.0f) has_new_chg = true;
        }
        dq_i_arr[k] = dq_i;
        dq_s_arr[k] = dq_s;
    }
    // Exact multi-flash breakdown cycle scaling preserves dipole profile & unclamped charging rate
    float m_cyc = max(1.0f, max_peak_q_raw / Q_BREAK);
    if (has_new_chg && m_cyc > 1.0f) {
        float inv_m_cyc = 1.0f / m_cyc;
        for (uint k = 0u; k < nz; ++k) {
            dq_i_arr[k] *= inv_m_cyc;
            dq_s_arr[k] *= inv_m_cyc;
        }
    }
    ccd_km_out[col] = max((z_ice_top - z_freeze) * 1.0e-3f, 0.0f);
    n_cyc_out[col] = m_cyc;

    bool has_melt = false;
    // Process 5 species in order s = 4 (g), 3 (s), 2 (i), 1 (r), 0 (c) so melting flows g,s -> r in 1 pass
    for (int si = 4; si >= 0; --si) {
        uint s = uint(si);
        ulong s_off = ulong(s) * ulong(nz) * M_u;

        bool need_sep_s = (s >= 2u) && has_new_chg;
        bool need_melt_s = (s == 1u) && has_melt;
        if (!need_sep_s && !need_melt_s) {
            bool any_q_s = false;
            for (uint k = 0u; k < nz; ++k) {
                if (q_chg_in[s_off + ulong(k) * M_u + ulong(col)] != 0.0f) {
                    any_q_s = true;
                    break;
                }
            }
            if (!any_q_s) {
                for (uint k = 0u; k < nz; ++k) {
                    q_chg_out[s_off + ulong(k) * M_u + ulong(col)] = 0.0f;
                }
                continue;
            }
        }

        // Compute fall speed vt_k[k] for species s (s=4 already populated in Pass 0)
        if (s != 4u) {
            for (uint k = 0u; k < nz; ++k) {
                ulong idx = ulong(k) * M_u + ulong(col);
                if (s == 0u) {
                    vt_k[k] = 0.0f;
                } else {
                    float rho_pos = max(rho_d[idx], 1.0e-4f);
                    float rho_fac = sqrt(RHO_AIR_REF / rho_pos);
                    float temp = temp_arr[k];
                    if (s == 2u) {
                        float qi_p = max(q_i[idx], 0.0f);
                        vt_k[k] = (qi_p > 1.0e-7f) ? clamp(0.45f * rho_fac, 0.05f, 1.5f) : 0.0f;
                    } else if (s == 3u) {
                        float qs_v;
                        if (has_6q) {
                            qs_v = has_qs ? max(q_s_opt[idx], 0.0f) : 0.0f;
                        } else {
                            float f_ice_p = clamp((t0_precip - temp) / max(t0_precip - t00_precip, 1.0f), 0.0f, 1.0f);
                            float f_graup = 0.25f * clamp((temp - t00_graupel) / max(t0_graupel - t00_graupel, 1.0f), 0.0f, 1.0f);
                            qs_v = f_ice_p * max(q_p[idx], 0.0f) * (1.0f - f_graup);
                        }
                        if (qs_v > 1.0e-7f) {
                            float ms = rho_pos * qs_v;
                            float ns_mp = max(3.0e6f * sqrt(sqrt(max(ms / (PI_F * rho_snow * 3.0e6f) + 1.0e-24f, 1.0e-24f))), 1.0f);
                            float ns_v = has_ns ? max(max(rho_pos * n_s_opt[idx], 1.0f), 0.65f * ns_mp) : ns_mp;
                            float ds = clamp(pow(6.0f * ms / (PI_F * rho_snow * ns_v) + 1.0e-20f, 1.0f / 3.0f), 1.0e-4f, 6.0e-3f);
                            vt_k[k] = clamp(4.84f * sqrt(sqrt(ds)) * rho_fac, 0.2f, 3.0f);
                        } else {
                            vt_k[k] = 0.0f;
                        }
                    } else { // s == 1u (rain)
                        float qr_v;
                        if (has_6q) {
                            qr_v = has_qr ? max(q_r_opt[idx], 0.0f) : 0.0f;
                        } else {
                            float f_ice_p = clamp((t0_precip - temp) / max(t0_precip - t00_precip, 1.0f), 0.0f, 1.0f);
                            qr_v = (1.0f - f_ice_p) * max(q_p[idx], 0.0f);
                        }
                        if (qr_v > 1.0e-7f) {
                            float mr = rho_pos * qr_v;
                            float dr = clamp(sqrt(sqrt(mr / (PI_F * rho_rain * 8.0e6f) + 1.0e-24f)), 1.0e-4f, 5.0e-3f);
                            vt_k[k] = clamp(842.0f * 2.9888f * pow(dr, 0.8f) * rho_fac, 0.5f, 10.0f);
                        } else {
                            vt_k[k] = 0.0f;
                        }
                    }
                }
            }
        }

        // Forward Thomas sweep combining non-inductive sep & vertical implicit transport
        float w_pos_prev = 0.0f;
        float w_neg_prev = 0.0f;
        float vt_cur = vt_k[0];
        float v_bot = max(vt_cur, 0.0f);

        for (uint k = 0u; k < nz; ++k) {
            ulong k_off = ulong(k) * M_u;
            ulong q_idx = s_off + k_off + ulong(col);
            float q_val = q_chg_in[q_idx];

            // Exact exponential decay on pre-existing charge + continuous integrated non-inductive separation
            q_val *= decay_ion;
            if (s == 2u) q_val += dq_i_arr[k];
            else if (s == 3u) q_val += dq_s_arr[k];
            else if (s == 4u) q_val -= (dq_i_arr[k] + dq_s_arr[k]);

            float dz_k = max(dz_c[ulong(k) * ulong(z_cols) + ulong(zc_col)], 1.0f);
            float vt_nxt = 0.0f;
            float w_pos_cur = 0.0f;
            float w_neg_cur = 0.0f;
            if (k + 1u < nz) {
                vt_nxt = vt_k[k + 1u];
                float w_int = w_stag[ulong(k + 1u) * M_u + ulong(col)] - 0.5f * (vt_cur + vt_nxt);
                w_pos_cur = max(w_int, 0.0f);
                w_neg_cur = min(w_int, 0.0f);
            }
            vt_cur = vt_nxt;

            float dl = (k == 0u) ? 0.0f : (-dt * w_pos_prev);
            float du = (k + 1u < nz) ? (dt * w_neg_cur) : 0.0f;
            float out_up = dt * w_pos_cur;
            float out_dn = (k == 0u) ? (dt * v_bot) : (-dt * w_neg_prev);
            float diag = dz_k + out_up + out_dn;
            float rhs = dz_k * q_val;

            if (k == 0u) {
                float inv_d = 1.0f / diag;
                c_p[0] = du * inv_d;
                d_p[0] = rhs * inv_d;
            } else {
                float inv_d = 1.0f / (diag - dl * c_p[k - 1u]);
                c_p[k] = du * inv_d;
                d_p[k] = (rhs - dl * d_p[k - 1u]) * inv_d;
            }

            w_pos_prev = w_pos_cur;
            w_neg_prev = w_neg_cur;
        }

        // Backward Thomas substitution + melting transfer + ionic relaxation + total charge accumulation
        float q_above = 0.0f;
        for (int ki = int(nz) - 1; ki >= 0; --ki) {
            uint k = uint(ki);
            float q_new = (k == nz - 1u) ? d_p[k] : (d_p[k] - c_p[k] * q_above);
            q_above = q_new;

            float temp = temp_arr[k];
            if (s == 3u || s == 4u) {
                float mf = clamp((temp - t_freeze) / 3.0f, 0.0f, 1.0f) * melt_time_fac;
                float dm_melt = mf * q_new;
                if (dm_melt != 0.0f) has_melt = true;
                melt_to_r[k] += dm_melt;
                q_new *= (1.0f - mf);
            } else if (s == 1u) {
                q_new += melt_to_r[k];
            }

            ulong idx = ulong(k) * M_u + ulong(col);
            float qm = 0.0f;
            if (s == 0u) qm = max(q_c[idx], 0.0f);
            else if (s == 2u) qm = max(q_i[idx], 0.0f);
            else if (has_6q) {
                if (s == 1u) qm = has_qr ? max(q_r_opt[idx], 0.0f) : 0.0f;
                else if (s == 3u) qm = has_qs ? max(q_s_opt[idx], 0.0f) : 0.0f;
                else qm = max(q_g_opt[idx], 0.0f);
            } else {
                float f_ice_p = clamp((t0_precip - temp) / max(t0_precip - t00_precip, 1.0f), 0.0f, 1.0f);
                float qp_p = max(q_p[idx], 0.0f);
                if (s == 1u) qm = (1.0f - f_ice_p) * qp_p;
                else {
                    float f_graup = 0.25f * clamp((temp - t00_graupel) / max(t0_graupel - t00_graupel, 1.0f), 0.0f, 1.0f);
                    qm = (s == 4u) ? (f_ice_p * qp_p * f_graup) : (f_ice_p * qp_p * (1.0f - f_graup));
                }
            }
            float decay = (qm > 1.0e-8f) ? 1.0f : decay_dry;
            q_new = clamp(q_new * decay, -Q_SAFETY, Q_SAFETY);
            q_chg_out[s_off + ulong(k) * M_u + ulong(col)] = q_new;
            rho_sum[k] += q_new;
        }
    }

    // Write pre-scaled Poisson RHS = rho_q_tot * dz / eps0 directly for rfft2
    for (uint k = 0u; k < nz; ++k) {
        float dz_k = max(dz_c[ulong(k) * ulong(z_cols) + ulong(zc_col)], 1.0f);
        rhs_phys_out[ulong(k) * M_u + ulong(col)] = rho_sum[k] * dz_k * inv_eps0;
    }
#undef c_p
}

// -------------------------------------------------------------------------
// 20f. SCALE-LT Explicit Bulk Lightning: Exact Batched Complex Thomas Solver
//      in Fourier Space (1 thread per (c, ky, kx) mode; zero matrix allocs)
//      AOBA Formulation Eq. (5.21)
// -------------------------------------------------------------------------
kernel void explicit_lightning_poisson_thomas(
    device const float* rhs_hat_ri  [[buffer(0)]], // [nz, nc, ny, n_kx, 2]
    device float* phi_hat_ri        [[buffer(1)]], // [nz, nc, ny, n_kx, 2]
    device const float* dz_c        [[buffer(2)]], // [nz, z_cols]
    constant ulong4& u_p0           [[buffer(3)]], // [nz, nc, ny, nx]
    constant ulong4& u_p1           [[buffer(4)]], // [n_kx, z_cols, 0, 0]
    constant float4& f_p0           [[buffer(5)]], // [dx, dy, 0, 0]
    uint tid                        [[thread_position_in_grid]]
) {
#ifndef LIGHTNING_POISSON_MAX_NZ
#define LIGHTNING_POISSON_MAX_NZ 128u
#endif
    uint nz = uint(u_p0.x);
    uint nc = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint n_kx = uint(u_p1.x);
    uint z_cols = uint(u_p1.y);
    ulong m_tot = ulong(nc) * ulong(ny) * ulong(n_kx);
    if (ulong(tid) >= m_tot || nz == 0u || nz > LIGHTNING_POISSON_MAX_NZ) return;

    ulong tid_u = ulong(tid);
    ulong rem = tid_u / ulong(n_kx);
    uint ix_k = uint(tid_u % ulong(n_kx));
    uint iy = uint(rem % ulong(ny));
    uint c = uint(rem / ulong(ny));
    uint zc_col = (z_cols > 1u) ? c : 0u;

    const float PI_F = 3.141592653589793f;
    float dx = f_p0.x;
    float dy = f_p0.y;
    float sx = sin(PI_F * float(ix_k) / float(max(nx, 1u)));
    float lam_x = (4.0f / (dx * dx)) * sx * sx;
    float lam_y = 0.0f;
    if (ny > 1u) {
        float sy = sin(PI_F * float(iy) / float(ny));
        lam_y = (4.0f / (dy * dy)) * sy * sy;
    }
    float lam_h = lam_x + lam_y;

    float c_star[128];
    float d_re[128];
    float d_im[128];

    float dz_cur = max(dz_c[0u * z_cols + zc_col], 1.0f);
    float dz_prev = dz_cur;
    for (uint k = 0u; k < nz; ++k) {
        float dz_next = (k + 1u < nz) ? max(dz_c[ulong(k + 1u) * ulong(z_cols) + ulong(zc_col)], 1.0f) : dz_cur;
        float dz_dn = (k == 0u) ? (0.5f * dz_cur) : (0.5f * (dz_prev + dz_cur));
        float dz_up = (k + 1u == nz) ? (0.5f * dz_cur) : (0.5f * (dz_cur + dz_next));
        float c_dn = 1.0f / dz_dn;
        float c_up = 1.0f / dz_up;

        float a = (k == 0u) ? 0.0f : -c_dn;
        float d = (k + 1u == nz) ? 0.0f : -c_up;
        float b = c_dn + c_up + dz_cur * lam_h;

        ulong idx = (ulong(k) * m_tot + ulong(tid)) * 2ul;
        float r_re = rhs_hat_ri[idx];
        float r_im = rhs_hat_ri[idx + 1ul];

        if (k == 0u) {
            float inv_b = 1.0f / b;
            c_star[0] = d * inv_b;
            d_re[0] = r_re * inv_b;
            d_im[0] = r_im * inv_b;
        } else {
            float inv_b = 1.0f / (b - a * c_star[k - 1u]);
            c_star[k] = d * inv_b;
            d_re[k] = (r_re - a * d_re[k - 1u]) * inv_b;
            d_im[k] = (r_im - a * d_im[k - 1u]) * inv_b;
        }
        dz_prev = dz_cur;
        dz_cur = dz_next;
    }

    float p_re_ab = 0.0f;
    float p_im_ab = 0.0f;
    for (int ki = int(nz) - 1; ki >= 0; --ki) {
        uint k = uint(ki);
        float p_re = (k == nz - 1u) ? d_re[k] : (d_re[k] - c_star[k] * p_re_ab);
        float p_im = (k == nz - 1u) ? d_im[k] : (d_im[k] - c_star[k] * p_im_ab);
        p_re_ab = p_re;
        p_im_ab = p_im;
        ulong idx = (ulong(k) * m_tot + ulong(tid)) * 2ul;
        phi_hat_ri[idx] = p_re;
        phi_hat_ri[idx + 1ul] = p_im;
    }
}

// -------------------------------------------------------------------------
// 20g. SCALE-LT Explicit Bulk Lightning: Full-GPU Column E-Field + 256-Thread
//      Breakdown Reduction, Zero-Sum IC/CG Discharge & Flash Rate
//      AOBA Formulation Eqs. (5.22)-(5.23)
// -------------------------------------------------------------------------
kernel void explicit_lightning_efield_col(
    device const float* phi_e       [[buffer(0)]], // [nz, nc, ny, nx]
    device const float* rho_d       [[buffer(1)]], // [nz, nc, ny, nx]
    device const float* dz_c        [[buffer(2)]], // [nz, z_cols]
    device float* e_mag_out         [[buffer(3)]], // [nz, nc, ny, nx]
    device float* e_z_out           [[buffer(4)]], // [nz, nc, ny, nx]
    device float* max_ratio_sub     [[buffer(5)]], // [nc * ny * nx]
    constant ulong4& u_p0           [[buffer(6)]], // [nz, nc, ny, nx]
    constant ulong4& u_p1           [[buffer(7)]], // [z_cols, 0, 0, 0]
    constant float4& f_p0           [[buffer(8)]], // [dx, dy, e_crit_sl, 0.0f]
    uint col_g                      [[thread_position_in_grid]]
) {
    uint nz = uint(u_p0.x);
    uint nc = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint n_sub = ny * nx;
    ulong M = ulong(nc) * ulong(n_sub);
    if (ulong(col_g) >= M || nz == 0u) return;

    uint z_cols = uint(u_p1.x);
    uint c = col_g / n_sub;
    uint sub = col_g - c * n_sub;
    uint iy = sub / nx;
    uint ix = sub - iy * nx;
    uint ix_p = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint ix_m = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint iy_p = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint iy_m = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint zc_col = (z_cols > 1u) ? c : 0u;

    float inv_2dx = 0.5f / f_p0.x;
    float inv_2dy = 0.5f / f_p0.y;
    float e_crit_sl = f_p0.z;
    const float RHO_AIR_REF = 1.225f;

    ulong col = ulong(col_g);
    ulong col_xp = (ulong(c) * ulong(ny) + ulong(iy)) * ulong(nx) + ulong(ix_p);
    ulong col_xm = (ulong(c) * ulong(ny) + ulong(iy)) * ulong(nx) + ulong(ix_m);
    ulong col_yp = (ulong(c) * ulong(ny) + ulong(iy_p)) * ulong(nx) + ulong(ix);
    ulong col_ym = (ulong(c) * ulong(ny) + ulong(iy_m)) * ulong(nx) + ulong(ix);

    float dz_cur = max(dz_c[0u * z_cols + zc_col], 1.0f);
    float dz_prev = dz_cur;
    float phi_cur = phi_e[col];
    float phi_prev = 0.0f;
    float loc_max_ratio = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        ulong k_off = ulong(k) * M;
        ulong idx = k_off + col;
        float dz_next = (k + 1u < nz) ? max(dz_c[(k + 1u) * z_cols + zc_col], 1.0f) : dz_cur;
        float phi_next = (k + 1u < nz) ? phi_e[ulong(k + 1u) * M + col] : 0.0f;

        float ex = (nx > 1u) ? (-(phi_e[k_off + col_xp] - phi_e[k_off + col_xm]) * inv_2dx) : 0.0f;
        float ey = (ny > 1u) ? (-(phi_e[k_off + col_yp] - phi_e[k_off + col_ym]) * inv_2dy) : 0.0f;
        float ez = 0.0f;
        if (nz > 1u) {
            float f_dn = (k == 0u) ? (phi_cur / (0.5f * dz_cur))
                                   : ((phi_cur - phi_prev) / (0.5f * (dz_prev + dz_cur)));
            float f_up = (k + 1u == nz) ? (-phi_cur / (0.5f * dz_cur))
                                        : ((phi_next - phi_cur) / (0.5f * (dz_cur + dz_next)));
            ez = -0.5f * (f_dn + f_up);
        }
        float emag = sqrt(ex * ex + ey * ey + ez * ez + 1.0e-12f);
        e_mag_out[idx] = emag;
        e_z_out[idx] = ez;

        float rho_pos = max(rho_d[idx], 1.0e-4f);
        float e_crit = e_crit_sl * max(rho_pos / RHO_AIR_REF, 0.05f);
        float er = emag / e_crit;
        if (er > loc_max_ratio) loc_max_ratio = er;

        phi_prev = phi_cur;
        phi_cur = phi_next;
        dz_prev = dz_cur;
        dz_cur = dz_next;
    }
    max_ratio_sub[col] = loc_max_ratio;
}

kernel void explicit_lightning_discharge_grp(
    device float* q_chg             [[buffer(0)]], // [5, nz, nc, ny, nx] updated in-place
    device const float* max_rat_sub [[buffer(1)]], // [nc, ny, nx] from explicit_lightning_efield_col
    device const float* rho_d       [[buffer(2)]], // [nz, nc, ny, nx]
    device const float* z_c         [[buffer(3)]], // [nz, z_cols]
    device const float* dz_c        [[buffer(4)]], // [nz, z_cols]
    device const float* e_mag_out   [[buffer(5)]], // [nz, nc, ny, nx]
    device const float* e_z_out     [[buffer(6)]], // [nz, nc, ny, nx]
    device float* flash_tot_out     [[buffer(7)]], // [nc, ny, nx]
    device float* flash_cg_out      [[buffer(8)]], // [nc, ny, nx]
    device float* f_cg_out          [[buffer(9)]], // [nc, ny, nx]
    constant ulong4& u_p0           [[buffer(10)]], // [nz, nc, ny, nx]
    constant ulong4& u_p1           [[buffer(11)]], // [z_cols, 0, 0, 0]
    constant float4& f_p0           [[buffer(12)]], // [dx, dy, dt, e_crit_sl]
    constant float4& f_p1           [[buffer(13)]], // [extent_frac, neut_frac, q_per_flash, z_cg_max]
    device const float* n_cyc_in    [[buffer(14)]], // [nc, ny, nx]
    uint ltid                       [[thread_position_in_threadgroup]],
    uint c                          [[threadgroup_position_in_grid]]
) {
    uint nz = uint(u_p0.x);
    uint nc = uint(u_p0.y);
    uint ny = uint(u_p0.z);
    uint nx = uint(u_p0.w);
    uint z_cols = uint(u_p1.x);
    if (c >= nc || nz == 0u || nz > RAD_MAX_NZ) return;

    uint n_sub = ny * nx;
    ulong n_sub_u = ulong(n_sub);
    ulong M = ulong(nc) * n_sub_u;
    uint zc_col = (z_cols > 1u) ? c : 0u;

    float dx = f_p0.x;
    float dy = f_p0.y;
    float dt = f_p0.z;
    float e_crit_sl = f_p0.w;
    float ext_frac = f_p1.x;
    float neut_frac = f_p1.y;
    float q_per_flash = f_p1.z;
    float z_cg_max = f_p1.w;
    const float RHO_AIR_REF = 1.225f;

    threadgroup float sh_a[256];
    threadgroup float sh_b[256];

    // Pass 1: 256-thread domain max reduction over precomputed max_rat_sub
    float loc_max_ratio = 0.0f;
    for (uint sub = ltid; sub < n_sub; sub += 256u) {
        float mr = max_rat_sub[ulong(c) * n_sub_u + ulong(sub)];
        if (mr > loc_max_ratio) loc_max_ratio = mr;
    }

    sh_a[ltid] = loc_max_ratio;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) sh_a[ltid] = max(sh_a[ltid], sh_a[ltid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float dom_max_ratio = sh_a[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fast uniform early exit: non-thunderstorm cells skip touching q_chg completely!
    if (dom_max_ratio < 1.0f) {
        for (uint sub = ltid; sub < n_sub; sub += 256u) {
            ulong col = ulong(c) * n_sub_u + ulong(sub);
            flash_tot_out[col] = 0.0f;
            flash_cg_out[col] = 0.0f;
            f_cg_out[col] = 0.0f;
        }
        return;
    }

    // Pass 2a (triggered domains): detect CG connection and symmetric bipolar IC charge integrals
    float neut_eff = min(neut_frac * clamp(dom_max_ratio, 1.0f, 6.0f), 0.85f);
    float z0 = z_c[0u * z_cols + zc_col];
    float dz0 = max(dz_c[0u * z_cols + zc_col], 1.0f);
    float area_sub = dx * dy;

    float loc_any_cg = 0.0f;
    float loc_q_pos = 0.0f;
    float loc_q_neg = 0.0f;

    for (uint sub = ltid; sub < n_sub; sub += 256u) {
        ulong col = ulong(c) * n_sub_u + ulong(sub);
        float rho0 = max(rho_d[col], 1.0e-4f);
        float ec0 = max(e_crit_sl * max(rho0 / RHO_AIR_REF, 0.05f), 1.0f);
        if (fabs(e_z_out[col]) / ec0 >= 0.08f) loc_any_cg = 1.0f;

        for (uint k = 0u; k < nz; ++k) {
            ulong idx = ulong(k) * M + col;
            float rho_pos = max(rho_d[idx], 1.0e-4f);
            float e_crit = e_crit_sl * max(rho_pos / RHO_AIR_REF, 0.05f);
            if (e_mag_out[idx] >= ext_frac * e_crit) {
                float dz_k = max(dz_c[k * z_cols + zc_col], 1.0f);
                float z_agl = z_c[k * z_cols + zc_col] - z0 + 0.5f * dz0;
                if (z_agl <= z_cg_max) loc_any_cg = 1.0f;

                float qsum = 0.0f;
                for (uint s = 0u; s < 5u; ++s) {
                    qsum += q_chg[(ulong(s) * ulong(nz) + ulong(k)) * M + col];
                }
                float cvol = dz_k * area_sub;
                if (qsum > 0.0f) loc_q_pos += qsum * cvol;
                else if (qsum < 0.0f) loc_q_neg += (-qsum) * cvol;
            }
        }
    }

    sh_a[ltid] = loc_any_cg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) sh_a[ltid] = max(sh_a[ltid], sh_a[ltid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool is_cg_dom = (sh_a[0] > 0.5f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sh_a[ltid] = loc_q_pos;
    sh_b[ltid] = loc_q_neg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) {
            sh_a[ltid] += sh_a[ltid + off];
            sh_b[ltid] += sh_b[ltid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool ic_only = (!is_cg_dom);
    float q_pos_chan = sh_a[0];
    float q_neg_chan = sh_b[0];
    float q_pair = min(q_pos_chan, q_neg_chan);
    float f_pos_ic = (q_pos_chan > 1.0e-30f) ? (neut_eff * q_pair / q_pos_chan) : 0.0f;
    float f_neg_ic = (q_neg_chan > 1.0e-30f) ? (neut_eff * q_pair / q_neg_chan) : 0.0f;

    // Pass 2b: Apply in-place charge neutralization (+ exact symmetric bipolar IC) and compute flash rates
    for (uint sub = ltid; sub < n_sub; sub += 256u) {
        ulong col = ulong(c) * n_sub_u + ulong(sub);
        float rho0 = max(rho_d[col], 1.0e-4f);
        float ec0 = max(e_crit_sl * max(rho0 / RHO_AIR_REF, 0.05f), 1.0f);
        bool is_cg_sub = (fabs(e_z_out[col]) / ec0 >= 0.08f);
        float dq_abs_col_dz = 0.0f;
        float w_cg_e = 0.0f;
        float w_tot_e = 0.0f;

        for (uint k = 0u; k < nz; ++k) {
            ulong idx = ulong(k) * M + col;
            float rho_pos = max(rho_d[idx], 1.0e-4f);
            float e_crit = e_crit_sl * max(rho_pos / RHO_AIR_REF, 0.05f);
            float dz_k = max(dz_c[k * z_cols + zc_col], 1.0f);
            float z_agl = z_c[k * z_cols + zc_col] - z0 + 0.5f * dz0;
            float er_k = e_mag_out[idx] / max(e_crit, 1.0f);
            float e2_dz = (er_k * er_k) * dz_k;
            w_tot_e += e2_dz;
            if (z_agl <= z_cg_max) w_cg_e += e2_dz;
            if (e_mag_out[idx] >= ext_frac * e_crit) {
                if (z_agl <= z_cg_max) is_cg_sub = true;

                float qv5[5];
                float qsum = 0.0f;
                for (uint s = 0u; s < 5u; ++s) {
                    float qv = q_chg[(ulong(s) * ulong(nz) + ulong(k)) * M + col];
                    qv5[s] = qv;
                    qsum += qv;
                }
                float f_vox = ic_only
                    ? ((qsum > 0.0f) ? f_pos_ic : ((qsum < 0.0f) ? f_neg_ic : 0.0f))
                    : neut_eff;
                float dq_tot = 0.0f;
                for (uint s = 0u; s < 5u; ++s) {
                    float dq = -f_vox * qv5[s];
                    q_chg[(ulong(s) * ulong(nz) + ulong(k)) * M + col] = qv5[s] + dq;
                    dq_tot += dq;
                }
                dq_abs_col_dz += fabs(dq_tot) * dz_k;
            }
        }

        float flash_tot = ((0.5f * dq_abs_col_dz) / (q_per_flash * dt)) * max(n_cyc_in[col], 1.0f);
        float f_cg = (flash_tot > 0.0f && is_cg_sub)
            ? clamp(w_cg_e / max(w_tot_e, 1.0e-12f), 0.05f, 0.80f)
            : 0.0f;
        flash_tot_out[col] = flash_tot;
        f_cg_out[col] = f_cg;
        flash_cg_out[col] = flash_tot * f_cg;
    }
}

// -------------------------------------------------------------------------
// Kernel ESM-10..13: Entraining Plume & Sub-Cloud Evaporation Vertical Scans
// Forward + exact reverse-mode adjoint kernels for OSSP exact closure training
// -------------------------------------------------------------------------
inline void esm_qsat_cc_val_d(
    float t_in,
    float p_ref,
    float lv0,
    float lf0,
    float cp_d,
    float t_frz,
    float eps_w,
    float t_ice_all,
    float inv_t_span,
    float r_v_g,
    thread float& qs_out,
    thread float& om_out,
    thread float& leff_out,
    thread float& gam_out,
    thread float& dqs_dt,
    thread float& dom_dt,
    thread float& dleff_dt,
    thread float& dgam_dt
) {
    float tc = clamp(t_in, 180.0f, 340.0f);
    float dtc = (t_in > 180.0f && t_in < 340.0f) ? 1.0f : 0.0f;

    float den_w = max(tc - 29.65f, 20.0f);
    float arg_w_raw = 17.67f * (tc - t_frz) / den_w;
    float arg_w = clamp(arg_w_raw, -25.0f, 12.0f);
    float es_w = 611.2f * exp(arg_w);
    float desw_dtc = (arg_w_raw > -25.0f && arg_w_raw < 12.0f && (tc - 29.65f) > 20.0f)
        ? (es_w * 17.67f * (t_frz - 29.65f) / (den_w * den_w)) : 0.0f;

    float den_i = max(tc - 7.66f, 20.0f);
    float arg_i_raw = 21.875f * (tc - t_frz) / den_i;
    float arg_i = clamp(arg_i_raw, -25.0f, 12.0f);
    float es_i = 611.2f * exp(arg_i);
    float desi_dtc = (arg_i_raw > -25.0f && arg_i_raw < 12.0f && (tc - 7.66f) > 20.0f)
        ? (es_i * 21.875f * (t_frz - 7.66f) / (den_i * den_i)) : 0.0f;

    float om_raw = (tc - t_ice_all) * inv_t_span;
    float om = clamp(om_raw, 0.0f, 1.0f);
    float dom_dtc = (om_raw > 0.0f && om_raw < 1.0f) ? inv_t_span : 0.0f;

    float es = om * es_w + (1.0f - om) * es_i;
    float des_dtc = om * desw_dtc + (1.0f - om) * desi_dtc + dom_dtc * (es_w - es_i);

    float p_den = max(p_ref - es, 100.0f);
    float qs_raw = eps_w * es / p_den;
    float qs = clamp(qs_raw, 1.0e-7f, 0.10f);
    float dqs_des = ((p_ref - es) > 100.0f)
        ? (eps_w * p_ref / (p_den * p_den)) : (eps_w / p_den);
    float dqs_dtc = (qs_raw > 1.0e-7f && qs_raw < 0.10f) ? (dqs_des * des_dtc) : 0.0f;

    float l_eff = lv0 + (1.0f - om) * lf0;
    float dleff_dtc = -lf0 * dom_dtc;
    float rvt2 = r_v_g * tc * tc;
    float gam = 1.0f + (l_eff / cp_d) * ((l_eff * qs) / rvt2);
    float dgam_dtc = (2.0f * l_eff * dleff_dtc * qs + l_eff * l_eff * dqs_dtc) / (cp_d * rvt2)
                   - (2.0f * l_eff * l_eff * qs) / (cp_d * r_v_g * tc * tc * tc);

    qs_out = qs;
    om_out = om;
    leff_out = l_eff;
    gam_out = gam;
    dqs_dt = dtc * dqs_dtc;
    dom_dt = dtc * dom_dtc;
    dleff_dt = dtc * dleff_dtc;
    dgam_dt = dtc * dgam_dtc;
}

kernel void crm_plume_scan_fwd(
    device const float* m_up_all    [[buffer(0)]], // [K, B] non-negative upward streamtube mass flux [kg m^-2]
    device const float* f_out_all   [[buffer(1)]], // [K, B] NN fallout fraction in (0, 1)
    device const float* f_sed_col   [[buffer(2)]], // [B] sedimenting fraction of precipitation in (0, 1)
    device const float* qn_base     [[buffer(3)]], // [nz, B] post-evap pre-transport q_n [kg kg^-1]
    device const float* th_l        [[buffer(4)]], // [nz, B] liquid-ice potential temperature [K]
    device const float* ex_safe     [[buffer(5)]], // [nz, B] Exner function [-]
    device const float* ex_int      [[buffer(6)]], // [K, B] interface Exner function [-]
    device const float* p_env       [[buffer(7)]], // [nz, B] pressure [Pa]
    device const float* dm          [[buffer(8)]], // [nz, B] layer dry air mass [kg m^-2]
    device const float* u_pre       [[buffer(9)]], // [nz, B] zonal wind [m s^-1]
    device const float* v_pre       [[buffer(10)]], // [nz, B] meridional wind [m s^-1]
    device float* fq_dn_out         [[buffer(11)]], // [K, B]
    device float* fq_up_out         [[buffer(12)]], // [K, B]
    device float* h_plume_out       [[buffer(13)]], // [K, B]
    device float* fu_pl_out         [[buffer(14)]], // [K, B]
    device float* fv_pl_out         [[buffer(15)]], // [K, B]
    device float* q_out_pl_out      [[buffer(16)]], // [K, B]
    device float* q_ice_pl_out      [[buffer(17)]], // [K, B]
    device float* dq_det_out        [[buffer(18)]], // [K, B]
    device float* q_u_save          [[buffer(19)]], // [K, B]
    device float* th_u_save         [[buffer(20)]], // [K, B]
    device float* u_u_save          [[buffer(21)]], // [K, B]
    device float* v_u_save          [[buffer(22)]], // [K, B]
    constant ulong4& u_p0           [[buffer(23)]], // [K, B, 0, 0]
    constant float4& f_p0           [[buffer(24)]], // [CP_D, L_V0, L_F0, T_FREEZE]
    constant float4& f_p1           [[buffer(25)]], // [EPS_WATER, T_ICE_ALL, inv_t_span, R_V]
    uint gid                        [[thread_position_in_grid]]
) {
    ulong K = u_p0.x;
    ulong B = u_p0.y;
    if (ulong(gid) >= B) return;

    float cp_d = f_p0.x;
    float lv0 = f_p0.y;
    float lf0 = f_p0.z;
    float t_frz = f_p0.w;
    float eps_w = f_p1.x;
    float t_ice_all = f_p1.y;
    float inv_t_span = f_p1.z;
    float r_v_g = f_p1.w;

    float m_prev = 0.0f;
    float q_u = 0.0f;
    float th_u = 0.0f;
    float u_u = 0.0f;
    float v_u = 0.0f;
    ulong col = ulong(gid);
    float fsed = clamp(f_sed_col[col], 0.0f, 1.0f);

    for (ulong k = 0ul; k < K; ++k) {
        ulong idx = k * B + col;
        ulong idx_n = (k + 1ul) * B + col;
        float m_up = max(m_up_all[idx], 0.0f);
        float f_out_u = clamp(f_out_all[idx], 0.0f, 1.0f);
        float m_ret = min(m_prev, m_up);
        float w_keep = (m_up > 1.0e-12f) ? clamp(m_ret / max(m_up, 1.0e-12f), 0.0f, 1.0f) : 0.0f;

        float q_u_mix = w_keep * q_u + (1.0f - w_keep) * qn_base[idx];
        float th_u_mix = w_keep * th_u + (1.0f - w_keep) * th_l[idx];
        float u_u_mix = w_keep * u_u + (1.0f - w_keep) * u_pre[idx];
        float v_u_mix = w_keep * v_u + (1.0f - w_keep) * v_pre[idx];
        float ex_k1 = ex_safe[idx_n];
        float p_k1 = p_env[idx_n];
        float t_u_dry = clamp(th_u_mix * ex_k1, 180.0f, 340.0f);

        float qs0, om0, le0, gam0, dq0t, do0t, dl0t, dg0t;
        esm_qsat_cc_val_d(t_u_dry, p_k1, lv0, lf0, cp_d, t_frz, eps_w, t_ice_all, inv_t_span, r_v_g,
                          qs0, om0, le0, gam0, dq0t, do0t, dl0t, dg0t);
        float dq_cond1 = clamp((q_u_mix - qs0) / gam0, 0.0f, q_u_mix);
        float t_u1 = clamp(t_u_dry + (le0 / cp_d) * dq_cond1, 180.0f, 340.0f);

        float qs1, om1, le1, gam1, dq1t, do1t, dl1t, dg1t;
        esm_qsat_cc_val_d(t_u1, p_k1, lv0, lf0, cp_d, t_frz, eps_w, t_ice_all, inv_t_span, r_v_g,
                          qs1, om1, le1, gam1, dq1t, do1t, dl1t, dg1t);
        float dq_cond_u = clamp(dq_cond1 + ((q_u_mix - dq_cond1) - qs1) / gam1, 0.0f, q_u_mix);

        float dq_out_u = f_out_u * dq_cond_u;
        float dq_det_u = (1.0f - f_out_u) * dq_cond_u;
        float q_u_next = max(q_u_mix - dq_out_u, 0.0f);
        float l_out_u = lv0 + fsed * (1.0f - om1) * lf0;
        float th_u_next = th_u_mix + (l_out_u / (cp_d * ex_k1)) * dq_out_u;

        float qnb1 = qn_base[idx_n];
        fq_dn_out[idx] = m_up * (q_u_mix - qnb1);
        fq_up_out[idx] = m_up * (q_u_next - qnb1);
        float inv_dmn = 1.0f / dm[idx_n];
        q_out_pl_out[idx] = (m_up * dq_out_u) * inv_dmn;
        q_ice_pl_out[idx] = (m_up * dq_out_u * (1.0f - om1)) * inv_dmn;
        dq_det_out[idx] = dq_det_u;
        h_plume_out[idx] = m_up * cp_d * (th_u_mix - th_l[idx_n]) * ex_int[idx];
        fu_pl_out[idx] = m_up * (u_u_mix - u_pre[idx_n]);
        fv_pl_out[idx] = m_up * (v_u_mix - v_pre[idx_n]);

        q_u_save[idx] = q_u_next;
        th_u_save[idx] = th_u_next;
        u_u_save[idx] = u_u_mix;
        v_u_save[idx] = v_u_mix;

        m_prev = m_up;
        q_u = q_u_next;
        th_u = th_u_next;
        u_u = u_u_mix;
        v_u = v_u_mix;
    }
}

kernel void crm_plume_scan_bwd(
    device const float* gfq_dn      [[buffer(0)]], // [K, B]
    device const float* gfq_up      [[buffer(1)]], // [K, B]
    device const float* gh_plume    [[buffer(2)]], // [K, B]
    device const float* gfu_pl      [[buffer(3)]], // [K, B]
    device const float* gfv_pl      [[buffer(4)]], // [K, B]
    device const float* gq_out_pl   [[buffer(5)]], // [K, B]
    device const float* gq_ice_pl   [[buffer(6)]], // [K, B]
    device const float* gdq_det     [[buffer(7)]], // [K, B]
    device const float* m_up_all    [[buffer(8)]], // [K, B]
    device const float* f_out_all   [[buffer(9)]], // [K, B]
    device const float* f_sed_col   [[buffer(10)]], // [B]
    device const float* qn_base     [[buffer(11)]], // [nz, B]
    device const float* th_l        [[buffer(12)]], // [nz, B]
    device const float* ex_safe     [[buffer(13)]], // [nz, B]
    device const float* ex_int      [[buffer(14)]], // [K, B]
    device const float* p_env       [[buffer(15)]], // [nz, B]
    device const float* dm          [[buffer(16)]], // [nz, B]
    device const float* u_pre       [[buffer(17)]], // [nz, B]
    device const float* v_pre       [[buffer(18)]], // [nz, B]
    device const float* q_u_save    [[buffer(19)]], // [K, B]
    device const float* th_u_save   [[buffer(20)]], // [K, B]
    device const float* u_u_save    [[buffer(21)]], // [K, B]
    device const float* v_u_save    [[buffer(22)]], // [K, B]
    device float* grad_m_up         [[buffer(23)]], // [K, B]
    device float* grad_f_out        [[buffer(24)]], // [K, B]
    device float* grad_f_sed        [[buffer(25)]], // [B]
    constant ulong4& u_p0           [[buffer(26)]], // [K, B, 0, 0]
    constant float4& f_p0           [[buffer(27)]], // [CP_D, L_V0, L_F0, T_FREEZE]
    constant float4& f_p1           [[buffer(28)]], // [EPS_WATER, T_ICE_ALL, inv_t_span, R_V]
    uint gid                        [[thread_position_in_grid]]
) {
    ulong K = u_p0.x;
    ulong B = u_p0.y;
    if (ulong(gid) >= B || K == 0ul) return;

    float cp_d = f_p0.x;
    float lv0 = f_p0.y;
    float lf0 = f_p0.z;
    float t_frz = f_p0.w;
    float eps_w = f_p1.x;
    float t_ice_all = f_p1.y;
    float inv_t_span = f_p1.z;
    float r_v_g = f_p1.w;

    float adj_m_prev = 0.0f;
    float adj_q_u = 0.0f;
    float adj_th_u = 0.0f;
    float adj_u_u = 0.0f;
    float adj_v_u = 0.0f;
    float g_fsed_acc = 0.0f;
    ulong col = ulong(gid);
    float fs_raw = f_sed_col[col];
    float fsed = clamp(fs_raw, 0.0f, 1.0f);

    for (long ks = long(K) - 1L; ks >= 0L; --ks) {
        ulong k = ulong(ks);
        ulong idx = k * B + col;
        ulong idx_n = (k + 1ul) * B + col;

        float m_prev = (k > 0ul) ? max(m_up_all[(k - 1ul) * B + col], 0.0f) : 0.0f;
        float q_u_old = (k > 0ul) ? q_u_save[(k - 1ul) * B + col] : 0.0f;
        float th_u_old = (k > 0ul) ? th_u_save[(k - 1ul) * B + col] : 0.0f;
        float u_u_old = (k > 0ul) ? u_u_save[(k - 1ul) * B + col] : 0.0f;
        float v_u_old = (k > 0ul) ? v_u_save[(k - 1ul) * B + col] : 0.0f;

        float m_up_raw = m_up_all[idx];
        float m_up = max(m_up_raw, 0.0f);
        float f_raw = f_out_all[idx];
        float f_out_u = clamp(f_raw, 0.0f, 1.0f);

        float w_keep = 0.0f;
        float m_ret = 0.0f;
        float r_raw = 0.0f;
        if (m_up > 1.0e-12f) {
            m_ret = min(m_prev, m_up);
            r_raw = m_ret / m_up;
            w_keep = clamp(r_raw, 0.0f, 1.0f);
        }
        float q_u_mix = w_keep * q_u_old + (1.0f - w_keep) * qn_base[idx];
        float th_u_mix = w_keep * th_u_old + (1.0f - w_keep) * th_l[idx];
        float u_u_mix = w_keep * u_u_old + (1.0f - w_keep) * u_pre[idx];
        float v_u_mix = w_keep * v_u_old + (1.0f - w_keep) * v_pre[idx];

        float ex_k1 = ex_safe[idx_n];
        float p_k1 = p_env[idx_n];
        float tud_raw = th_u_mix * ex_k1;
        float t_u_dry = clamp(tud_raw, 180.0f, 340.0f);
        float qs0, om0, le0, gam0, dq0t, do0t, dl0t, dg0t;
        esm_qsat_cc_val_d(t_u_dry, p_k1, lv0, lf0, cp_d, t_frz, eps_w, t_ice_all, inv_t_span, r_v_g,
                          qs0, om0, le0, gam0, dq0t, do0t, dl0t, dg0t);
        float dq1_raw = (q_u_mix - qs0) / gam0;
        float dq_cond1 = clamp(dq1_raw, 0.0f, q_u_mix);
        float tu1_raw = t_u_dry + (le0 / cp_d) * dq_cond1;
        float t_u1 = clamp(tu1_raw, 180.0f, 340.0f);
        float qs1, om1, le1, gam1, dq1t, do1t, dl1t, dg1t;
        esm_qsat_cc_val_d(t_u1, p_k1, lv0, lf0, cp_d, t_frz, eps_w, t_ice_all, inv_t_span, r_v_g,
                          qs1, om1, le1, gam1, dq1t, do1t, dl1t, dg1t);
        float dq2_raw = dq_cond1 + ((q_u_mix - dq_cond1) - qs1) / gam1;
        float dq_cond_u = clamp(dq2_raw, 0.0f, q_u_mix);

        float dq_out_u = f_out_u * dq_cond_u;
        float qun_raw = q_u_mix - dq_out_u;
        float q_u_next = max(qun_raw, 0.0f);
        float l_out_u = lv0 + fsed * (1.0f - om1) * lf0;

        float gf_dn = gfq_dn[idx];
        float gf_up = gfq_up[idx];
        float gfu = gfu_pl[idx];
        float gfv = gfv_pl[idx];
        float gqo = gq_out_pl[idx];
        float gqi = gq_ice_pl[idx];
        float gqd = gdq_det[idx];
        float gh = gh_plume[idx];
        float exi = ex_int[idx];
        float qnb1 = qn_base[idx_n];
        float inv_dmn = 1.0f / dm[idx_n];

        float g_m_up = adj_m_prev
                     + gf_dn * (q_u_mix - qnb1)
                     + gf_up * (q_u_next - qnb1)
                     + gqo * (dq_out_u * inv_dmn)
                     + gqi * (dq_out_u * (1.0f - om1) * inv_dmn)
                     + gh * (cp_d * (th_u_mix - th_l[idx_n]) * exi)
                     + gfu * (u_u_mix - u_pre[idx_n])
                     + gfv * (v_u_mix - v_pre[idx_n]);

        float g_qn_gate = (qun_raw > 0.0f) ? (adj_q_u + gf_up * m_up) : 0.0f;
        float g_q_u_mix = gf_dn * m_up + g_qn_gate;
        float adj_th_un = adj_th_u;
        float g_th_u_mix = adj_th_un + gh * m_up * cp_d * exi;
        float g_u_u_mix = adj_u_u + gfu * m_up;
        float g_v_u_mix = adj_v_u + gfv * m_up;
        float inv_cp_ex1 = 1.0f / (cp_d * ex_k1);

        float g_dq_out_u = gqo * (m_up * inv_dmn)
                         + gqi * (m_up * (1.0f - om1) * inv_dmn)
                         - g_qn_gate
                         + adj_th_un * (l_out_u * inv_cp_ex1);
        float g_dq_det_u = gqd;
        float g_l_out = (adj_th_un * dq_out_u) * inv_cp_ex1;
        if (fs_raw > 0.0f && fs_raw < 1.0f) {
            g_fsed_acc += g_l_out * (1.0f - om1) * lf0;
        }
        float g_om1 = -gqi * (m_up * dq_out_u * inv_dmn) - g_l_out * (fsed * lf0);

        float g_dq_cond_u = g_dq_out_u * f_out_u + g_dq_det_u * (1.0f - f_out_u);
        float g_f_raw = (f_raw > 0.0f && f_raw < 1.0f) ? ((g_dq_out_u - g_dq_det_u) * dq_cond_u) : 0.0f;
        grad_f_out[idx] = g_f_raw;

        float g_dq2_raw = 0.0f;
        if (dq2_raw >= q_u_mix) {
            g_q_u_mix += g_dq_cond_u;
        } else if (dq2_raw > 0.0f) {
            g_dq2_raw = g_dq_cond_u;
        }
        float g_dq_cond1 = g_dq2_raw * (1.0f - 1.0f / gam1);
        g_q_u_mix += g_dq2_raw / gam1;
        float g_qs1 = -g_dq2_raw / gam1;
        float g_gam1 = -g_dq2_raw * (((q_u_mix - dq_cond1) - qs1) / (gam1 * gam1));

        float g_tu1 = g_qs1 * dq1t + g_om1 * do1t + g_gam1 * dg1t;
        float g_tu1_in = (tu1_raw > 180.0f && tu1_raw < 340.0f) ? g_tu1 : 0.0f;
        float g_tu_dry = g_tu1_in;
        float g_le0 = g_tu1_in * (dq_cond1 / cp_d);
        g_dq_cond1 += g_tu1_in * (le0 / cp_d);

        float g_dq1_raw = 0.0f;
        if (dq1_raw >= q_u_mix) {
            g_q_u_mix += g_dq_cond1;
        } else if (dq1_raw > 0.0f) {
            g_dq1_raw = g_dq_cond1;
        }
        g_q_u_mix += g_dq1_raw / gam0;
        float g_qs0 = -g_dq1_raw / gam0;
        float g_gam0 = -g_dq1_raw * ((q_u_mix - qs0) / (gam0 * gam0));

        g_tu_dry += g_qs0 * dq0t + g_le0 * dl0t + g_gam0 * dg0t;
        if (tud_raw > 180.0f && tud_raw < 340.0f) {
            g_th_u_mix += g_tu_dry * ex_k1;
        }

        float g_mp = 0.0f;
        if (m_up > 1.0e-12f) {
            float g_w_keep = g_q_u_mix * (q_u_old - qn_base[idx])
                           + g_th_u_mix * (th_u_old - th_l[idx])
                           + g_u_u_mix * (u_u_old - u_pre[idx])
                           + g_v_u_mix * (v_u_old - v_pre[idx]);
            if (m_prev < m_up) {
                g_mp += g_w_keep / m_up;
                g_m_up -= g_w_keep * (m_prev / (m_up * m_up));
            } else if (m_prev == m_up) {
                float half_g = 0.5f * g_w_keep / m_up;
                g_mp += half_g;
                g_m_up -= half_g;
            }
        }
        adj_q_u = w_keep * g_q_u_mix;
        adj_th_u = w_keep * g_th_u_mix;
        adj_u_u = w_keep * g_u_u_mix;
        adj_v_u = w_keep * g_v_u_mix;
        grad_m_up[idx] = (m_up_raw > 0.0f) ? g_m_up : 0.0f;
        adj_m_prev = (k > 0ul && m_up_all[(k - 1ul) * B + col] > 0.0f) ? g_mp : 0.0f;
    }
    grad_f_sed[col] = g_fsed_acc;
}
kernel void crm_evap_scan_fwd(
    device const float* p_fall       [[buffer(0)]], // [nz, B]
    device const float* p_fall_ice   [[buffer(1)]], // [nz, B]
    device const float* w_evap       [[buffer(2)]], // [nz, B]
    device const float* t_base       [[buffer(3)]], // [nz, B]
    device const float* dm           [[buffer(4)]], // [nz, B]
    device float* dq_evap_out        [[buffer(5)]], // [nz, B]
    device float* dt_evap_melt_out   [[buffer(6)]], // [nz, B]
    device float* p_tot_out          [[buffer(7)]], // [B]
    device float* m_ice_rem_out      [[buffer(8)]], // [B]
    device float* pb_save            [[buffer(9)]], // [nz, B]
    device float* pib_save           [[buffer(10)]], // [nz, B]
    constant ulong4& u_p0            [[buffer(11)]], // [nz, B, 0, 0]
    constant float4& f_p0            [[buffer(12)]], // [CP_D, L_V0, L_F0, T_FREEZE]
    uint gid                         [[thread_position_in_grid]]
) {
    ulong nz = u_p0.x;
    ulong B = u_p0.y;
    if (ulong(gid) >= B || nz == 0ul) return;

    float cp_d = f_p0.x;
    float lv0 = f_p0.y;
    float lf0 = f_p0.z;
    float t_frz = f_p0.w;

    float p_down = 0.0f;
    float pi_down = 0.0f;
    ulong col = ulong(gid);

    for (long ks = long(nz) - 1L; ks >= 0L; --ks) {
        ulong k = ulong(ks);
        ulong idx = k * B + col;
        float pb = p_down + p_fall[idx];
        float pib = pi_down + p_fall_ice[idx];
        pb_save[idx] = pb;
        pib_save[idx] = pib;

        float we = w_evap[idx];
        float dmk = dm[idx];
        float inv_dm = 1.0f / dmk;
        float inv_cp_dm = 1.0f / (cp_d * dmk);

        float dm_evap = (pb > 1.0e-12f && we > 1.0e-12f) ? ((pb * we) / max(pb + we, 1.0e-12f)) : 0.0f;
        float f_ice_p = (pb > 1.0e-12f) ? clamp(pib / max(pb, 1.0e-12f), 0.0f, 1.0f) : 0.0f;
        float dm_sub_ice = dm_evap * f_ice_p;
        float p_after = max(pb - dm_evap, 0.0f);
        float pi_after = max(pib - dm_sub_ice, 0.0f);
        float t_after = t_base[idx] - (lv0 * dm_evap + lf0 * dm_sub_ice) * inv_cp_dm;
        float m_melt_cap = (lf0 > 1.0e-6f) ? ((cp_d * dmk / lf0) * max(t_after - t_frz, 0.0f)) : 0.0f;
        float dm_melt = min(pi_after, m_melt_cap);

        dq_evap_out[idx] = dm_evap * inv_dm;
        dt_evap_melt_out[idx] = -(lv0 * dm_evap + lf0 * (dm_sub_ice + dm_melt)) * inv_cp_dm;
        p_down = p_after;
        pi_down = max(pi_after - dm_melt, 0.0f);
    }
    p_tot_out[col] = p_down;
    m_ice_rem_out[col] = pi_down;
}

kernel void crm_evap_scan_bwd(
    device const float* gdq_evap     [[buffer(0)]], // [nz, B]
    device const float* gdt_em       [[buffer(1)]], // [nz, B]
    device const float* gp_tot       [[buffer(2)]], // [B]
    device const float* gm_ice_rem   [[buffer(3)]], // [B]
    device const float* pb_save      [[buffer(4)]], // [nz, B]
    device const float* pib_save     [[buffer(5)]], // [nz, B]
    device const float* w_evap       [[buffer(6)]], // [nz, B]
    device const float* t_base       [[buffer(7)]], // [nz, B]
    device const float* dm           [[buffer(8)]], // [nz, B]
    device float* g_p_fall           [[buffer(9)]], // [nz, B]
    device float* g_p_fall_ice       [[buffer(10)]], // [nz, B]
    device float* g_w_evap           [[buffer(11)]], // [nz, B]
    device float* g_t_base           [[buffer(12)]], // [nz, B]
    constant ulong4& u_p0            [[buffer(13)]], // [nz, B, 0, 0]
    constant float4& f_p0            [[buffer(14)]], // [CP_D, L_V0, L_F0, T_FREEZE]
    uint gid                         [[thread_position_in_grid]]
) {
    ulong nz = u_p0.x;
    ulong B = u_p0.y;
    if (ulong(gid) >= B || nz == 0ul) return;

    float cp_d = f_p0.x;
    float lv0 = f_p0.y;
    float lf0 = f_p0.z;
    float t_frz = f_p0.w;

    ulong col = ulong(gid);
    float adj_p_down = gp_tot[col];
    float adj_pi_down = gm_ice_rem[col];

    for (ulong k = 0ul; k < nz; ++k) {
        ulong idx = k * B + col;
        float pb = pb_save[idx];
        float pib = pib_save[idx];
        float we = w_evap[idx];
        float tb = t_base[idx];
        float dmk = dm[idx];
        float inv_dm = 1.0f / dmk;
        float inv_cp_dm = 1.0f / (cp_d * dmk);

        bool ev_act = (pb > 1.0e-12f && we > 1.0e-12f);
        float denom_ev = max(pb + we, 1.0e-12f);
        float dm_evap = ev_act ? ((pb * we) / denom_ev) : 0.0f;
        float f_raw = (pb > 1.0e-12f) ? (pib / max(pb, 1.0e-12f)) : 0.0f;
        float f_ice_p = clamp(f_raw, 0.0f, 1.0f);
        float dm_sub_ice = dm_evap * f_ice_p;
        float p_after_raw = pb - dm_evap;
        float pi_after_raw = pib - dm_sub_ice;
        float pi_after = max(pi_after_raw, 0.0f);
        float t_after = tb - (lv0 * dm_evap + lf0 * dm_sub_ice) * inv_cp_dm;
        float t_exc = t_after - t_frz;
        float m_melt_cap = (lf0 > 1.0e-6f) ? ((cp_d * dmk / lf0) * max(t_exc, 0.0f)) : 0.0f;
        float dm_melt = min(pi_after, m_melt_cap);
        float pi_next_raw = pi_after - dm_melt;

        float g_p_after = (p_after_raw > 0.0f) ? adj_p_down : 0.0f;
        float g_pi_next = (pi_next_raw > 0.0f) ? adj_pi_down : 0.0f;
        float g_dq = gdq_evap[idx];
        float g_dt = gdt_em[idx];

        float g_dm_melt = -g_pi_next - g_dt * lf0 * inv_cp_dm;
        float g_pi_after = g_pi_next;
        float g_m_cap = 0.0f;
        if (pi_after < m_melt_cap) {
            g_pi_after += g_dm_melt;
        } else if (m_melt_cap < pi_after) {
            g_m_cap = g_dm_melt;
        } else {
            g_pi_after += 0.5f * g_dm_melt;
            g_m_cap = 0.5f * g_dm_melt;
        }
        float g_t_after = (lf0 > 1.0e-6f && t_exc > 0.0f) ? (g_m_cap * (cp_d * dmk / lf0)) : 0.0f;
        g_t_base[idx] = g_t_after;

        float g_dm_evap = g_dq * inv_dm - g_p_after - (g_dt + g_t_after) * (lv0 * inv_cp_dm);
        float g_dm_sub = -(g_dt + g_t_after) * (lf0 * inv_cp_dm);
        if (pi_after_raw > 0.0f) {
            g_dm_sub -= g_pi_after;
        }
        float g_pib = (pi_after_raw > 0.0f) ? g_pi_after : 0.0f;
        float g_pb = g_p_after;

        g_dm_evap += g_dm_sub * f_ice_p;
        if (pb > 1.0e-12f && f_raw > 0.0f && f_raw < 1.0f) {
            float g_fr = g_dm_sub * dm_evap;
            g_pib += g_fr / pb;
            g_pb -= g_fr * (pib / (pb * pb));
        }
        if (ev_act && (pb + we) > 1.0e-12f) {
            float inv_d2 = 1.0f / (denom_ev * denom_ev);
            g_pb += g_dm_evap * (we * we * inv_d2);
            g_w_evap[idx] = g_dm_evap * (pb * pb * inv_d2);
        } else {
            g_w_evap[idx] = 0.0f;
        }
        g_p_fall[idx] = g_pb;
        g_p_fall_ice[idx] = g_pib;
        adj_p_down = g_pb;
        adj_pi_down = g_pib;
    }
}

// -------------------------------------------------------------------------
// 20b. Fused Hydrophobic->Hydrophilic BC Aging, BC Deposition & 5/6-Mode ARG00 CCN
//      1 thread per atmospheric column (zero [6, 40, nc] temporary allocations)
// -------------------------------------------------------------------------
kernel void aerosol_bc_aging_arg00_ccn_col(
    device const float* rho_d         [[buffer(0)]],   // [nz, nc]
    device const float* dz_c          [[buffer(1)]],   // [nz, dz_cols]
    device const float* q_ss          [[buffer(2)]],   // [nz, nc]
    device const float* q_so4         [[buffer(3)]],   // [nz, nc]
    device const float* q_bc          [[buffer(4)]],   // [nz, nc] (post-step)
    device const float* q_oc          [[buffer(5)]],   // [nz, nc]
    device const float* q_dust        [[buffer(6)]],   // [nz, nc] or dummy[1]
    device const float* temp_3d       [[buffer(7)]],   // [nz, nc] or dummy[1]
    device const float* pres_3d       [[buffer(8)]],   // [nz, nc] or dummy[1]
    device const float* w_eff         [[buffer(9)]],   // [nz, nc], [nc], or dummy[1]
    device const float* q_bc_pre      [[buffer(10)]],  // [nz, nc]
    device const float* f_phil_in     [[buffer(11)]],  // [nz, nc]
    device const float* emis_bc       [[buffer(12)]],  // [nc]
    device const float* emis_bc_fire  [[buffer(13)]],  // [nc]
    device const float* plume_top_m   [[buffer(14)]],  // [nc]
    device float* f_phil_out          [[buffer(15)]],  // [nz, nc]
    device float* ccn_3d_out          [[buffer(16)]],  // [nz, nc]
    device float* ccn_0_out           [[buffer(17)]],  // [nc]
    device float* inp_bc_out          [[buffer(18)]],  // [nz, nc]
    device float* dep_bc_out          [[buffer(19)]],  // [nc]
    constant ulong4& u_p0             [[buffer(20)]],  // [nz, nc, dz_cols, flags]
    constant float4& f_p0             [[buffer(21)]],  // [dt, alpha_age_bc, bc_fire_phil_init, bc_anthro_phil_init]
    constant float4& f_p1             [[buffer(22)]],  // [T_FREEZE, R_D, EPS_WATER, L_V0]
    constant float4& f_p2             [[buffer(23)]],  // [GRAVITY, CP_D, w_scalar, max_ccn_m3]
    constant float4& f_p3             [[buffer(24)]],  // [bc_inp_scale, 0, 0, 0]
    uint col                          [[thread_position_in_grid]])
{
    const uint nz = uint(u_p0.x);
    const uint nc = uint(u_p0.y);
    if (col >= nc || nz == 0u) return;

    const uint dz_cols = max(uint(u_p0.z), 1u);
    const uint dz_col = (dz_cols > 1u) ? col : 0u;
    const uint flags = uint(u_p0.w);
    const bool has_dust = (flags & 1u) != 0u;
    const bool has_temp = (flags & 2u) != 0u;
    const bool has_pres = (flags & 4u) != 0u;
    const uint w_mode = (flags >> 3u) & 3u;

    const float dt = f_p0.x;
    const float alpha_age = f_p0.y;
    const float f_fire_init = f_p0.z;
    const float f_anthro_init = f_p0.w;
    const float T_FREEZE = f_p1.x;
    const float R_D = f_p1.y;
    const float EPS_WATER = f_p1.z;
    const float L_V0 = f_p1.w;
    const float GRAVITY = f_p2.x;
    const float CP_D = f_p2.y;
    const float w_scalar = f_p2.z;
    const float max_ccn_m3 = f_p2.w;
    const float bc_inp_scale = f_p3.x;

    const float r_v = R_D / EPS_WATER;
    const float rho_w = 1000.0f;
    const uint n_modes = has_dust ? 6u : 5u;

    const float c_m_part_inv[6] = {4.75954653e+16f, 3.00821091e+13f, 4.63954469e+16f, 5.86571007e+16f, 4.37776986e+17f, 2.41824315e+14f};
    const float c_sm_coef[6] = {1.25333268e+10f, 5.65014868e+08f, 1.92647353e+10f, 4.91156307e+10f, 1.52145155e+11f, 1.07321175e+10f};
    const float c_f1[6] = {8.68586022e-01f, 1.66193960e+00f, 1.18599932e+00f, 1.18599932e+00f, 1.18599932e+00f, 1.66193960e+00f};
    const float c_f2[6] = {1.11750091e+00f, 1.17328680e+00f, 1.14694667e+00f, 1.14694667e+00f, 1.14694667e+00f, 1.17328680e+00f};
    const float c_inv_sig_den[6] = {1.00298060e+00f, 6.80092964e-01f, 8.01999346e-01f, 8.01999346e-01f, 8.01999346e-01f, 6.80092964e-01f};

    const float e_bc = emis_bc[col];
    const float e_fire = emis_bc_fire[col];
    const float e_anthro = max(e_bc - e_fire, 0.0f);
    const float zp_raw = plume_top_m[col];
    const float zp = (zp_raw > 0.0f) ? zp_raw : 0.0f;
    const float fire_loft = (zp > 0.0f) ? e_fire : 0.0f;
    const float e_grd = e_anthro + (e_fire - fire_loft);
    const float f_grd_src = (e_grd > 1.0e-30f)
        ? ((f_fire_init * (e_fire - fire_loft) + f_anthro_init * e_anthro) / max(e_grd, 1.0e-30f))
        : 0.0f;

    float z_cov = 1.0f;
    if (zp > 0.0f && fire_loft > 0.0f) {
        float z_sum = 0.0f;
        float zb = 0.0f;
        for (uint k = 0u; k < nz; ++k) {
            float dz_k = dz_c[k * dz_cols + dz_col];
            float zt = zb + dz_k;
            z_sum += max(min(zt, zp) - zb, 0.0f);
            zb = zt;
        }
        z_cov = max(z_sum, 1.0f);
    }

    float bc_loss_sum = 0.0f;  // summed per layer: the difference of two column sums loses the flux to round-off
    float pbl_sum = 0.0f;
    float pbl_cnt = 0.0f;
    float z_bot = 0.0f;

    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + col;
        float dz_k = dz_c[k * dz_cols + dz_col];
        float z_top = z_bot + dz_k;
        float z_rel = z_top - 0.5f * dz_k;

        float rho_k = rho_d[idx];
        float mass_k = max(rho_k * dz_k, 0.0f);
        float qbc_pre_k = max(q_bc_pre[idx], 0.0f);
        float qbc_post_k = max(q_bc[idx], 0.0f);
        bc_loss_sum += mass_k * (qbc_pre_k - qbc_post_k);

        float mass_safe = max(mass_k, 1.0e-5f);
        float dq_grd = (k == 0u) ? ((dt * e_grd) / mass_safe) : 0.0f;
        float dz_ov = (zp > 0.0f) ? max(min(z_top, zp) - z_bot, 0.0f) : 0.0f;
        float dq_pl = (zp > 0.0f && dz_ov > 0.0f) ? ((dt * fire_loft * (dz_ov / z_cov)) / mass_safe) : 0.0f;
        float q_tot_src = qbc_pre_k + dq_pl + dq_grd;
        float f_num = qbc_pre_k * clamp(f_phil_in[idx], 0.0f, 1.0f) + dq_pl * f_fire_init + dq_grd * f_grd_src;
        float f_dil = (q_tot_src > 1.0e-20f) ? (f_num / max(q_tot_src, 1.0e-20f)) : 0.0f;
        float f_phil_new = clamp(f_dil + alpha_age * (1.0f - f_dil), 0.0f, 1.0f);
        f_phil_out[idx] = f_phil_new;
        inp_bc_out[idx] = clamp(q_bc[idx] * bc_inp_scale, 0.0f, 2.0f);

        if (z_bot < 22000.0f) {
            float t_c = has_temp ? clamp(temp_3d[idx], 200.0f, 340.0f) : 285.0f;
            float p_c = has_pres ? clamp(pres_3d[idx], 5000.0f, 120000.0f) : clamp(rho_k * R_D * t_c, 5000.0f, 120000.0f);
            float w_k = (w_mode == 2u) ? max(w_eff[idx], 0.05f) : ((w_mode == 1u) ? max(w_eff[col], 0.05f) : max(w_scalar, 0.05f));
            w_k = min(w_k, 20.0f);

            float rho_a = max(rho_k, 0.02f);
            float tc_c = t_c - T_FREEZE;
            float es = 611.2f * exp(clamp(17.67f * tc_c / max(t_c - 29.65f, 20.0f), -30.0f, 10.0f));
            float a_kel = (2.0f * 0.075f) / (rho_w * r_v * t_c);
            float dv = 2.11e-5f * pow(t_c / T_FREEZE, 1.94f) * (101325.0f / p_c);
            float ka = 2.4e-2f + 7.5e-5f * tc_c;
            float g_grow = 1.0f / (
                (rho_w * r_v * t_c) / max(es * dv, 1.0e-12f)
                + (L_V0 * rho_w / (ka * t_c)) * ((L_V0 / (r_v * t_c)) - 1.0f)
            );
            float alpha_w = max(
                (GRAVITY * L_V0 / (CP_D * r_v * t_c * t_c) - GRAVITY / (R_D * t_c)) * w_k,
                1.0e-8f
            );
            float gamma_arg = ((p_c / max(EPS_WATER * es, 1.0e-6f)) + (L_V0 * L_V0) / (CP_D * r_v * t_c * t_c)) / rho_a;
            float aw_over_g = alpha_w / max(g_grow, 1.0e-15f);
            float zeta = (2.0f / 3.0f) * a_kel * sqrt(aw_over_g);
            float eta_num = (aw_over_g * sqrt(aw_over_g)) / (2.0f * 3.14159265f * rho_w * gamma_arg);
            float a_kel_32 = a_kel * sqrt(a_kel);

            float qss_p = max(q_ss[idx], 0.0f);
            float qm[6];
            qm[0] = 0.0010f * qss_p;
            qm[1] = 0.9990f * qss_p;
            qm[2] = max(q_so4[idx], 0.0f);
            qm[3] = max(q_oc[idx], 0.0f);
            qm[4] = qbc_post_k * f_phil_new;
            qm[5] = has_dust ? max(q_dust[idx], 0.0f) : 0.0f;

            float n_i_arr[6];
            float sm_i_arr[6];
            float inv_smax2 = 0.0f;
            #pragma unroll
            for (uint m = 0u; m < 6u; ++m) {
                float ni = ((m < n_modes) ? ((rho_k * qm[m]) * c_m_part_inv[m]) : 0.0f);
                n_i_arr[m] = ni;
                float smi = c_sm_coef[m] * a_kel_32;
                sm_i_arr[m] = smi;
                if (ni > 1.0f) {
                    float sm_sq = max(smi * smi, 1.0e-12f);
                    float eta_i = eta_num / max(ni, 1.0e-3f);
                    float z_over_eta = zeta / eta_i;
                    float term_1 = c_f1[m] * (z_over_eta * sqrt(z_over_eta));
                    float r_s = sm_sq / (eta_i + 3.0f * zeta);
                    float term_2 = c_f2[m] * sqrt(r_s * sqrt(r_s));
                    inv_smax2 += (term_1 + term_2) / sm_sq;
                }
            }

            float ccn_raw = 0.0f;
            if (inv_smax2 > 1.0e-6f) {
                float s_max = rsqrt(max(inv_smax2, 1.0e-6f));
                float s_max_safe = max(s_max, 1.0e-8f);
                float n_act = 0.0f;
                #pragma unroll
                for (uint m = 0u; m < 6u; ++m) {
                    float ni = n_i_arr[m];
                    if (ni > 1.0f) {
                        float u_i = log(clamp(sm_i_arr[m] / s_max_safe, 1.0e-4f, 1.0e4f)) * c_inv_sig_den[m];
                        float frac_i = 0.5f * esm_erfc(u_i);
                        n_act += ni * frac_i;
                    }
                }
                ccn_raw = clamp(n_act, 0.0f, max_ccn_m3);
            }
            ccn_3d_out[idx] = ccn_raw;
            if (z_rel <= 1200.0f) {
                pbl_sum += ccn_raw;
                pbl_cnt += 1.0f;
            }
        } else {
            ccn_3d_out[idx] = 0.0f;
        }
        z_bot = z_top;
    }

    dep_bc_out[col] = max((bc_loss_sum + dt * e_bc) / max(dt, 1.0f), 0.0f);
    float ccn_pbl = pbl_sum / max(pbl_cnt, 1.0f);

    z_bot = 0.0f;
    for (uint k = 0u; k < nz; ++k) {
        uint idx = k * nc + col;
        float dz_k = dz_c[k * dz_cols + dz_col];
        float z_top = z_bot + dz_k;
        float z_rel = z_top - 0.5f * dz_k;
        float ccn_loft = ccn_pbl * exp(-clamp(z_rel / 6500.0f, 0.0f, 20.0f));
        bool use_loft = ((flags & 32u) == 0u);
        float ccn_base = use_loft
            ? ((z_bot < 22000.0f) ? max(ccn_3d_out[idx], ccn_loft) : ccn_loft)
            : ((z_bot < 22000.0f) ? ccn_3d_out[idx] : 0.0f);
        float ccn_eff = clamp(ccn_base + 6.0e6f, 1.2e7f, 5.0e9f);
        ccn_3d_out[idx] = ccn_eff;
        if (k == 0u) {
            ccn_0_out[col] = ccn_eff;
        }
        z_bot = z_top;
    }
}
"""


def _pack_rrtmgp_gpu_tables(tabs: Any, device: torch.device) -> dict[str, Any]:
    """Pre-pack official RRTMGP LW & SW tables into flat contiguous GPU buffers with CSR minors."""
    c_sig = (
        float(C.CP_D), float(C.O3_G1), float(C.O3_G2), float(C.O3_G3),
        float(C.O2_MIXING_RATIO), float(C.R_D), float(C.GRAVITY),
    )
    key = ("rrtmgp_gpu", str(device), id(tabs), c_sig)
    cached = _ESM_TABLE_CACHE.get(key)
    if cached is not None:
        return cached

    def _build_csr_minors(specs_l: list[Any], specs_u: list[Any], n_gpt: int, n_contrib_l: int):
        per_g_l: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n_gpt)]
        for sp in specs_l:
            flg = (1 if sp.scale_by_comp else 0) | (2 if sp.scale_by_dens else 0)
            for g in range(sp.gpt_start, sp.gpt_end):
                per_g_l[g].append((sp.gas_idx, sp.scaling_gas_idx, flg, sp.k_start + (g - sp.gpt_start)))
        per_g_u: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n_gpt)]
        for sp in specs_u:
            flg = (1 if sp.scale_by_comp else 0) | (2 if sp.scale_by_dens else 0)
            for g in range(sp.gpt_start, sp.gpt_end):
                per_g_u[g].append((sp.gas_idx, sp.scaling_gas_idx, flg, n_contrib_l + sp.k_start + (g - sp.gpt_start)))

        off_l = [0]
        entries: list[int] = []
        for g in range(n_gpt):
            for e in per_g_l[g]:
                entries.extend(e)
            off_l.append(len(entries) // 4)
        off_u = [len(entries) // 4]
        for g in range(n_gpt):
            for e in per_g_u[g]:
                entries.extend(e)
            off_u.append(len(entries) // 4)
        if not entries:
            entries = [0, 0, 0, 0]
        return off_l, off_u, entries

    # --- LW packing (16 bands / 128 g-points) ---
    lw = tabs.lw
    n_cl_lw = int(lw.kminor_lower.shape[2])
    kminor_lw = torch.cat([lw.kminor_lower, lw.kminor_upper], dim=2).contiguous()
    off_l_lw, off_u_lw, ent_lw = _build_csr_minors(lw.minor_lower, lw.minor_upper, lw.n_gpt, n_cl_lw)

    lw_wn = lw.bnd_wavenum_mid.detach().cpu()
    k_liq_lw_b = (0.065 + 0.020 * torch.exp(-((lw_wn - 650.0) / 350.0) ** 2)).tolist()
    k_liq_lw_r = (0.28 + 0.10 * torch.exp(-((lw_wn - 950.0) / 250.0) ** 2)).tolist()
    k_ice_lw_b = (0.0025 + 0.0025 * torch.exp(-lw_wn / 600.0)).tolist()
    k_ice_lw_r = (1.05 + 0.12 * torch.exp(-((lw_wn - 900.0) / 300.0) ** 2)).tolist()
    k_dust_lw_b = (95.0 + 115.0 * torch.exp(-((lw_wn - 1030.0) / 160.0) ** 2)).tolist()

    m_air_kg_molec = 28.9647e-3 / 6.02214076e23
    scalars_lw = [
        lw.press_ref_ln0, lw.press_ref_dln, lw.press_ref_trop,
        lw.temp_ref_0, lw.temp_ref_d, lw.ref_p, lw.ref_t,
        m_air_kg_molec, C.CP_D, C.O3_G1, C.O3_G2, C.O3_G3, math.pi,
        0.0, 0.0, 0.0,
    ]
    from aoba.rrtmgp_cloud_lut import (
        ASY_ICE_SW,
        ASY_LIQ_SW,
        EXT_ICE_SW,
        EXT_LIQ_SW,
        KABS_ICE_LW,
        KABS_LIQ_LW,
        SSA_ICE_SW,
        SSA_LIQ_SW,
    )

    kabs_liq_lw_flat = [v for row in KABS_LIQ_LW for v in row]
    kabs_ice_lw_flat = [v for row in KABS_ICE_LW for v in row]

    tbl_f_lw = torch.tensor(
        scalars_lw
        + lw.diff_angle_bnd.detach().cpu().tolist()
        + k_liq_lw_b + k_liq_lw_r + k_ice_lw_b + k_ice_lw_r + k_dust_lw_b
        + lw.totplnk.detach().cpu().reshape(-1).tolist()
        + lw.vmr_ref.detach().cpu().reshape(-1).tolist()
        + kabs_liq_lw_flat
        + kabs_ice_lw_flat,
        dtype=torch.float32,
        device=device,
    ).contiguous()

    tbl_i_lw = torch.tensor(
        lw.gpt_to_bnd.detach().cpu().tolist()
        + lw.key_species.detach().cpu().reshape(-1).tolist()
        + off_l_lw
        + off_u_lw
        + ent_lw,
        dtype=torch.int32,
        device=device,
    ).contiguous()

    # --- SW packing (14 bands / 112 g-points) ---
    sw = tabs.sw
    n_cl_sw = int(sw.kminor_lower.shape[2])
    kminor_sw = torch.cat([sw.kminor_lower, sw.kminor_upper], dim=2).contiguous()
    rayl_sw = torch.cat([sw.rayl_lower.unsqueeze(0), sw.rayl_upper.unsqueeze(0)], dim=0).contiguous()
    off_l_sw, off_u_sw, ent_sw = _build_csr_minors(sw.minor_lower, sw.minor_upper, sw.n_gpt, n_cl_sw)

    sw_lam = 1.0e4 / torch.clamp(sw.bnd_wavenum_mid.detach().cpu(), min=500.0)
    sw_aero_sc = torch.clamp((0.55 / sw_lam) ** 1.05, 0.15, 2.0).tolist()
    sw_dust_ke = (600.0 * torch.clamp((0.55 / sw_lam) ** 0.8, 0.25, 1.8)).tolist()
    sw_dust_ss = torch.clamp(0.92 - 0.12 * torch.exp(-((sw_lam - 0.40) / 0.18) ** 2), 0.78, 0.96).tolist()
    sw_nir_col = torch.where(sw_lam > 0.70, 0.0015 * (sw_lam ** 2.2), torch.full_like(sw_lam, 1.0e-5)).tolist()
    sw_nir_coi = torch.where(sw_lam > 0.70, 0.0025 * (sw_lam ** 2.1), torch.full_like(sw_lam, 1.0e-5)).tolist()

    scalars_sw = [
        sw.press_ref_ln0, sw.press_ref_dln, sw.press_ref_trop,
        sw.temp_ref_0, sw.temp_ref_d, sw.ref_p, sw.ref_t,
        m_air_kg_molec, C.CP_D, C.O3_G1, C.O3_G2, C.O3_G3, math.pi,
        float(C.R_D), float(C.GRAVITY), 0.0,
    ]
    cld_sw_flat = (
        [v for row in EXT_LIQ_SW for v in row]
        + [v for row in SSA_LIQ_SW for v in row]
        + [v for row in ASY_LIQ_SW for v in row]
        + [v for row in EXT_ICE_SW for v in row]
        + [v for row in SSA_ICE_SW for v in row]
        + [v for row in ASY_ICE_SW for v in row]
    )

    tbl_f_sw = torch.tensor(
        scalars_sw
        + sw.solar_frac_gpt.detach().cpu().tolist()
        + sw_aero_sc + sw_dust_ke + sw_dust_ss + sw_nir_col + sw_nir_coi
        + sw.vmr_ref.detach().cpu().reshape(-1).tolist()
        + sw.vis_frac_gpt.detach().cpu().tolist()
        + sw.par_frac_gpt.detach().cpu().tolist()
        + cld_sw_flat,
        dtype=torch.float32,
        device=device,
    ).contiguous()

    tbl_i_sw = torch.tensor(
        sw.gpt_to_bnd.detach().cpu().tolist()
        + sw.is_vis_gpt.detach().cpu().to(torch.int32).tolist()
        + sw.is_par_gpt.detach().cpu().to(torch.int32).tolist()
        + sw.key_species.detach().cpu().reshape(-1).tolist()
        + off_l_sw
        + off_u_sw
        + ent_sw,
        dtype=torch.int32,
        device=device,
    ).contiguous()

    packed = {
        "kmajor_lw": lw.kmajor.contiguous(),
        "plank_lw": lw.plank_fraction.contiguous(),
        "kminor_lw": kminor_lw,
        "tbl_f_lw": tbl_f_lw,
        "tbl_i_lw": tbl_i_lw,
        "lw_dims": (lw.n_temp, lw.n_press, lw.n_eta, int(kminor_lw.shape[2])),
        "kmajor_sw": sw.kmajor.contiguous(),
        "kminor_sw": kminor_sw,
        "rayl_sw": rayl_sw,
        "tbl_f_sw": tbl_f_sw,
        "tbl_i_sw": tbl_i_sw,
        "sw_dims": (sw.n_temp, sw.n_press, sw.n_eta, int(kminor_sw.shape[2])),
    }
    _ESM_TABLE_CACHE[key] = packed
    return packed


def run_rad_rrtmgp_metal(
    lib: Any,
    tabs: Any,
    pres_c: torch.Tensor,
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
    aero_opt: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    do_sw: bool = True,
    do_lw: bool = True,
    pres_w: torch.Tensor | None = None,
    cfc12eq_ppbv: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused Metal/CUDA RRTMGP (128 LW + 112 SW g-points) kernels."""
    nz = pres_c.shape[0]
    col_shape = t_sfc.shape
    M = t_sfc.numel()
    dev = pres_c.device

    pk = _pack_rrtmgp_gpu_tables(tabs, dev)
    dummy = t_sfc.reshape(-1).contiguous()
    dz_2d = dz_c.reshape(nz, -1).contiguous()

    flags = 0
    if q_dust_c is not None:
        flags |= 1
        dust_buf = q_dust_c.reshape(nz, M).contiguous()
    else:
        dust_buf = dummy
    if o3_vmr_c is not None:
        flags |= 2
        o3_buf = o3_vmr_c.reshape(nz, M).contiguous()
    else:
        o3_buf = dummy
    if o3_lw_coupling:
        flags |= 4
    if not do_lw:
        flags |= 64
    if isinstance(re_liq_um, torch.Tensor):
        flags |= 8
        re_l_buf = re_liq_um.reshape(nz, M).contiguous()
        re_l_sc = 10.0
    else:
        re_l_buf = dummy
        re_l_sc = max(min(float(re_liq_um), 40.0), 3.0)
    if isinstance(re_ice_um, torch.Tensor):
        flags |= 16
        re_i_buf = re_ice_um.reshape(nz, M).contiguous()
        re_i_sc = 48.0
    else:
        re_i_buf = dummy
        re_i_sc = max(min(float(re_ice_um), 150.0), 10.0)
    if aero_opt is not None:
        flags |= 32
        a_tsw = aero_opt[0].reshape(nz, M).contiguous()
        a_ssw = aero_opt[1].reshape(nz, M).contiguous()
        a_asw = aero_opt[2].reshape(nz, M).contiguous()
        a_tlw = aero_opt[3].reshape(nz, M).contiguous()
    else:
        a_tsw = a_ssw = a_asw = a_tlw = dummy

    vis_dif = albedo_vis_dif if albedo_vis_dif is not None else albedo_vis
    nir_dif = albedo_nir_dif if albedo_nir_dif is not None else albedo_nir
    emiss_vec = (
        emiss_sfc.reshape(M).contiguous()
        if isinstance(emiss_sfc, torch.Tensor)
        else torch.full((M,), float(emiss_sfc), dtype=torch.float32, device=dev)
    )
    pc_f = pres_c.reshape(nz, M).contiguous()
    tc_f = temp_c.reshape(nz, M).contiguous()
    tw_f = temp_w.reshape(nz + 1, M).contiguous()
    rd_f = rho_d_c.reshape(nz, M).contiguous()
    qv_f = qv_c.reshape(nz, M).contiguous()
    qc_f = qc_c.reshape(nz, M).contiguous()
    qi_f = qi_c.reshape(nz, M).contiguous()

    if pres_w is not None:
        p_top_w = pres_w.reshape(nz + 1, M)[-1]
    else:
        p_top_w = pc_f[-1] * torch.exp(
            -0.5 * float(C.GRAVITY) * dz_2d[-1] / (float(C.R_D) * torch.clamp(tc_f[-1], min=120.0))
        )

    sfc_in = torch.stack(
        [
            t_sfc.reshape(M),
            albedo_vis.reshape(M),
            albedo_nir.reshape(M),
            vis_dif.reshape(M),
            nir_dif.reshape(M),
            mu0.reshape(M),
            s_toa.reshape(M),
            emiss_vec,
            p_top_w.reshape(M),
        ],
        dim=0,
    ).contiguous()

    u_p0 = [int(nz), int(M), int(dz_2d.shape[1]), int(flags)]
    f_p0 = [
        max(float(co2_ppmv), 0.0) * 1.0e-6,
        max(float(ch4_ppmv), 0.0) * 1.0e-6,
        max(float(n2o_ppmv), 0.0) * 1.0e-6,
        float(C.O2_MIXING_RATIO),
    ]
    f_p1 = [float(re_l_sc), float(re_i_sc), 1.0e-7, 0.78084]
    chi_lw_val = float(C.CLOUD_LW_INHOMOG_RATIO) * min(max(float(cloud_sw_inhomog), 0.1), 1.0)
    f_p2 = [max(float(cfc12eq_ppbv), 0.0) * 1.0e-9, float(chi_lw_val), 0.0, 0.0]

    z0 = None if (do_lw and do_sw) else torch.zeros((1,), dtype=torch.float32, device=dev)
    if do_lw:
        lw_up = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
        lw_dn = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
        q_lw = torch.empty((nz, M), dtype=torch.float32, device=dev)
        lib.rad_rrtmgp_lw_grp(
            pc_f, tc_f, tw_f, dz_2d, rd_f, qv_f, qc_f, qi_f,
            o3_buf, dust_buf, re_l_buf, re_i_buf, a_tlw, sfc_in,
            lw_up, lw_dn, q_lw,
            pk["kmajor_lw"], pk["plank_lw"], pk["kminor_lw"],
            pk["tbl_f_lw"], pk["tbl_i_lw"],
            u_p0, list(pk["lw_dims"]), f_p0, f_p1, f_p2,
            threads=(M * 128,),
            group_size=(128,),
        )
        lw_up_out = lw_up.reshape((nz + 1,) + col_shape)
        lw_dn_out = lw_dn.reshape((nz + 1,) + col_shape)
        q_lw_out = q_lw.reshape((nz,) + col_shape)
    else:
        assert z0 is not None
        lw_up_out = z0.view((1,) * (1 + len(col_shape))).expand((nz + 1,) + col_shape)
        lw_dn_out = lw_up_out
        q_lw_out = z0.view((1,) * (1 + len(col_shape))).expand((nz,) + col_shape)

    if do_sw:
        sw_up = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
        sw_dn = torch.empty((nz + 1, M), dtype=torch.float32, device=dev)
        q_sw = torch.empty((nz, M), dtype=torch.float32, device=dev)
        sfc_out = torch.empty((5, M), dtype=torch.float32, device=dev)
        lib.rad_rrtmgp_sw_grp(
            pc_f, tc_f, dz_2d, rd_f, qv_f, qc_f, qi_f,
            o3_buf, dust_buf, re_l_buf, re_i_buf, a_tsw, a_ssw, a_asw, sfc_in,
            sw_up, sw_dn, q_sw, sfc_out,
            pk["kmajor_sw"], pk["kminor_sw"], pk["rayl_sw"],
            pk["tbl_f_sw"], pk["tbl_i_sw"],
            u_p0, list(pk["sw_dims"]), f_p0, f_p1, [float(cloud_sw_inhomog), 0.0, 0.0, 0.0],
            threads=(M * 128,),
            group_size=(128,),
        )
        sw_up_out = sw_up.reshape((nz + 1,) + col_shape)
        sw_dn_out = sw_dn.reshape((nz + 1,) + col_shape)
        q_sw_out = q_sw.reshape((nz,) + col_shape)
        sfc_out_res = sfc_out.reshape((5,) + col_shape)
    else:
        assert z0 is not None
        sw_up_out = z0.view((1,) * (1 + len(col_shape))).expand((nz + 1,) + col_shape)
        sw_dn_out = sw_up_out
        q_sw_out = z0.view((1,) * (1 + len(col_shape))).expand((nz,) + col_shape)
        sfc_out_res = z0.view((1,) * (1 + len(col_shape))).expand((5,) + col_shape)

    return (
        sw_up_out,
        sw_dn_out,
        lw_up_out,
        lw_dn_out,
        q_sw_out,
        q_lw_out,
        sfc_out_res,
    )


def _pack_ckd_hd_table(device: torch.device) -> torch.Tensor:
    """Pack 111-g-point CKD-HD (72 LW + 39 SW) constants + Chou scattering into 1631 floats."""
    c_sig = (
        float(C.STEFAN_BOLTZMANN), float(C.O3_G1), float(C.O3_G2), float(C.O3_G3),
        float(C.CP_D), float(C.CP_V), float(C.EPS_WATER), float(C.P_REF),
        float(C.GRAVITY), float(C.O2_MIXING_RATIO),
    )
    key = ("ckd_hd_tbl", str(device), c_sig)
    cached = _ESM_TABLE_CACHE.get(key)
    if cached is not None:
        return cached

    from aoba.radiation_ckd import (
        C2_PLANCK_CM_K,
        LW_BAND_EDGES_CM,
        LW_C_FOR,
        LW_C_SELF,
        LW_CLD_ICE_A,
        LW_CLD_ICE_B,
        LW_CLD_LIQ_A,
        LW_CLD_LIQ_B,
        LW_DIFFUSIVITY,
        LW_DUST_K_ABS,
        M_AIR_G,
        M_CH4_G,
        M_CO2_G,
        M_N2O_G,
        M_O2_G,
        M_O3_G,
        SW_DUST_ASYM,
        SW_DUST_KEXT,
        SW_DUST_SSA,
        SW_ICE_A,
        SW_ICE_B,
        SW_ICE_C,
        SW_ICE_D,
        SW_ICE_E,
        SW_ICE_F,
        SW_IS_VIS_BAND,
        SW_LIQ_A,
        SW_LIQ_B,
        SW_LIQ_C,
        SW_LIQ_D,
        SW_LIQ_E,
        SW_LIQ_F,
        SW_RAY_TAU0,
        SW_SOLAR_FRAC,
        SW1_PAR_FRAC,
    )
    from aoba.radiation_hd import LW_GPTS_HD, SW_GPTS_HD

    lw_scat = (1.03, 1.04, 1.05, 1.05, 1.06, 1.08, 1.08, 1.07, 1.05, 1.04)
    aero_sw_sc = (1.35, 1.00, 0.72, 0.48, 0.30, 0.18)

    # Sort LW_GPTS_HD by band index (preserve exact ordering within each band)
    lw_sorted = sorted(LW_GPTS_HD, key=lambda r: int(r[0]))
    lw_starts = [0]
    for b in range(10):
        cnt = sum(1 for r in lw_sorted if int(r[0]) == b)
        lw_starts.append(lw_starts[-1] + cnt)

    vals: list[float] = []
    for nu1, nu2 in LW_BAND_EDGES_CM:
        vals.extend([float(nu1), float(nu2)])
    vals.extend(float(x) for x in LW_C_SELF)
    vals.extend(float(x) for x in LW_C_FOR)
    vals.extend(float(LW_CLD_LIQ_A[b] * lw_scat[b]) for b in range(10))
    vals.extend(float(LW_CLD_LIQ_B[b] * lw_scat[b]) for b in range(10))
    vals.extend(float(LW_CLD_ICE_A[b] * lw_scat[b]) for b in range(10))
    vals.extend(float(LW_CLD_ICE_B[b] * lw_scat[b]) for b in range(10))
    vals.extend(float(x) for x in LW_DUST_K_ABS)
    assert len(vals) == 90
    for row in lw_sorted:
        vals.extend(float(x) for x in row)
    assert len(vals) == 1098
    vals.extend(float(x) for x in SW_SOLAR_FRAC)
    vals.extend(float(x) for x in SW_RAY_TAU0)
    vals.extend(float(x) for x in SW_IS_VIS_BAND)
    for arr in (SW_LIQ_A, SW_LIQ_B, SW_LIQ_C, SW_LIQ_D, SW_LIQ_E, SW_LIQ_F,
                SW_ICE_A, SW_ICE_B, SW_ICE_C, SW_ICE_D, SW_ICE_E, SW_ICE_F,
                SW_DUST_KEXT, SW_DUST_SSA, SW_DUST_ASYM, aero_sw_sc):
        vals.extend(float(x) for x in arr)
    assert len(vals) == 1212
    for row in SW_GPTS_HD:
        vals.extend(float(x) for x in row)
    assert len(vals) == 1602
    vals.extend([
        float(C.STEFAN_BOLTZMANN), float(C.O3_G1), float(C.O3_G2), float(C.O3_G3),
        float(C.CP_D), float(C.CP_V), float(C.EPS_WATER), float(C.P_REF),
        float(C.GRAVITY), float(C.O2_MIXING_RATIO), float(C2_PLANCK_CM_K),
        float(LW_DIFFUSIVITY), float(SW1_PAR_FRAC),
        float(M_CO2_G / M_AIR_G), float(M_O3_G / M_AIR_G), float(M_CH4_G / M_AIR_G),
        float(M_N2O_G / M_AIR_G), float(M_O2_G / M_AIR_G),
    ])
    assert len(vals) == 1620
    vals.extend(float(x) for x in lw_starts)
    assert len(vals) == 1631

    t = torch.tensor(vals, dtype=torch.float32, device=device).contiguous()
    _ESM_TABLE_CACHE[key] = t
    return t


def run_rad_ckd_hd_metal(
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
    aero_opt: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    do_lw: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused Metal/CUDA 111-g-point CKD-HD radiation kernel."""
    nz = pres_c.shape[0]
    col_shape = t_sfc.shape
    M = t_sfc.numel()
    dev = pres_c.device

    tbl_buf = _pack_ckd_hd_table(dev)
    dummy = t_sfc.reshape(-1).contiguous()
    dz_2d = dz_c.reshape(nz, -1).contiguous()

    flags = 0
    if q_dust_c is not None:
        flags |= 1
        dust_buf = q_dust_c.reshape(nz, M).contiguous()
    else:
        dust_buf = dummy
    if o3_vmr_c is not None:
        flags |= 2
        o3_buf = o3_vmr_c.reshape(nz, M).contiguous()
    else:
        o3_buf = dummy
    if o3_lw_coupling:
        flags |= 4
    if not do_lw:
        flags |= 64
    if isinstance(re_liq_um, torch.Tensor):
        flags |= 8
        re_l_buf = re_liq_um.reshape(nz, M).contiguous()
        re_l_sc = 10.0
    else:
        re_l_buf = dummy
        re_l_sc = float(re_liq_um)
    if isinstance(re_ice_um, torch.Tensor):
        flags |= 16
        re_i_buf = re_ice_um.reshape(nz, M).contiguous()
        re_i_sc = 48.0
    else:
        re_i_buf = dummy
        re_i_sc = float(re_ice_um)
    if aero_opt is not None:
        flags |= 32
        a_tsw = aero_opt[0].reshape(nz, M).contiguous()
        a_ssw = aero_opt[1].reshape(nz, M).contiguous()
        a_asw = aero_opt[2].reshape(nz, M).contiguous()
        a_tlw = aero_opt[3].reshape(nz, M).contiguous()
    else:
        a_tsw = a_ssw = a_asw = a_tlw = dummy

    vis_dif = albedo_vis_dif if albedo_vis_dif is not None else albedo_vis
    nir_dif = albedo_nir_dif if albedo_nir_dif is not None else albedo_nir
    emiss_vec = (
        emiss_sfc.reshape(M).contiguous()
        if isinstance(emiss_sfc, torch.Tensor)
        else torch.full((M,), float(emiss_sfc), dtype=torch.float32, device=dev)
    )
    sfc_in = torch.stack(
        [
            t_sfc.reshape(M),
            albedo_vis.reshape(M),
            albedo_nir.reshape(M),
            vis_dif.reshape(M),
            nir_dif.reshape(M),
            mu0.reshape(M),
            s_toa.reshape(M),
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

    from aoba.autotune import launch_1d_tuned

    t_hd, gs_hd = launch_1d_tuned(M, "rad_ckd_hd_col", 128, dev)
    lib.rad_ckd_hd_col(
        pres_c.reshape(nz, M).contiguous(),
        pres_w.reshape(nz + 1, M).contiguous(),
        temp_c.reshape(nz, M).contiguous(),
        temp_w.reshape(nz + 1, M).contiguous(),
        dz_2d,
        rho_d_c.reshape(nz, M).contiguous(),
        qv_c.reshape(nz, M).contiguous(),
        qc_c.reshape(nz, M).contiguous(),
        qi_c.reshape(nz, M).contiguous(),
        dust_buf,
        o3_buf,
        re_l_buf,
        re_i_buf,
        a_tsw,
        a_ssw,
        a_asw,
        a_tlw,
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
        [re_l_sc, re_i_sc, float(C.CLOUD_LW_INHOMOG_RATIO) * min(max(float(cloud_sw_inhomog), 0.1), 1.0), 0.0],
        threads=t_hd,
        group_size=gs_hd,
    )
    return (
        sw_up.reshape((nz + 1,) + col_shape),
        sw_dn.reshape((nz + 1,) + col_shape),
        lw_up.reshape((nz + 1,) + col_shape),
        lw_dn.reshape((nz + 1,) + col_shape),
        q_rad_3d.reshape((3, nz) + col_shape),
        sfc_out.reshape((5,) + col_shape),
    )


def run_microphysics_6class_metal(
    lib: Any,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_r: torch.Tensor,
    q_s: torch.Tensor,
    q_g: torch.Tensor,
    n_c: torch.Tensor,
    n_i: torch.Tensor,
    n_r: torch.Tensor,
    n_s: torch.Tensor,
    n_g: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    *,
    is_ocean_sub: torch.Tensor | None = None,
    u_sfc_sub: torch.Tensor | None = None,
    q_dust_sub: torch.Tensor | None = None,
    ccn_aero_sub: torch.Tensor | None = None,
    inp_bc_sub: torch.Tensor | None = None,
    w_eff: torch.Tensor | None = None,
    ccn_ocean_cm3: float = 45.0,
    ccn_land_cm3: float = 160.0,
    ccn_dust_scale_cm3: float = 20.0,
    inp_dust_enhance: float = 2.0,
    kk00_auto_coef: float = 13500.0,
    accr_enhance: float = 1.0,
    kk00_nc_exp: float = -1.79,
    subgrid_rh_halfwidth: float = 0.0,
    f_scale_mp: float = -1.0,
    inp_min_het_m3: float = 2000.0,
    k_wbf_coef: float = 2.2e-5,
    imm_freeze_rate: float = 2.0e-6,
    imm_freeze_slope: float = 0.45,
    inplace: bool = False,
    return_q_prod: bool = False,
    return_q_evap: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Execute single-pass top-down fused 6-class 2-moment microphysics kernel."""
    nz, nc, ny, nx = rho_d.shape
    sub_per_cell = ny * nx
    M = nc * sub_per_cell
    dev = rho_d.device

    def _prep_io(t: torch.Tensor) -> torch.Tensor:
        if inplace and t.is_contiguous() and t.dtype == torch.float32:
            return t.reshape(nz, M)
        return t.reshape(nz, M).contiguous().clone()

    th_o = _prep_io(theta_m)
    qv_o = _prep_io(q_v)
    qc_o = _prep_io(q_c)
    qi_o = _prep_io(q_i)
    qr_o = _prep_io(q_r)
    qs_o = _prep_io(q_s)
    qg_o = _prep_io(q_g)
    nc_o = _prep_io(n_c)
    ni_o = _prep_io(n_i)
    nr_o = _prep_io(n_r)
    ns_o = _prep_io(n_s)
    ng_o = _prep_io(n_g)

    rd_f = rho_d.reshape(nz, M).contiguous()
    dummy = rd_f[0]
    flags = 0
    if is_ocean_sub is not None:
        flags |= 1
        ocn_b = is_ocean_sub.to(dtype=torch.float32).reshape(M).contiguous()
    else:
        ocn_b = dummy
    if u_sfc_sub is not None:
        flags |= 2
        usfc_b = u_sfc_sub.reshape(M).contiguous()
    else:
        usfc_b = dummy
    if q_dust_sub is not None:
        flags |= 4
        dust_b = q_dust_sub.reshape(nz, M).contiguous()
    else:
        dust_b = dummy
    if ccn_aero_sub is not None:
        flags |= 8
        if ccn_aero_sub.ndim == 4 or (ccn_aero_sub.ndim == 2 and ccn_aero_sub.shape[0] == nz and ccn_aero_sub.numel() == nz * M):
            flags |= 32
            ccn_b = ccn_aero_sub.reshape(nz, M).contiguous()
        else:
            ccn_b = ccn_aero_sub.reshape(M).contiguous()
    else:
        ccn_b = dummy
    if inp_bc_sub is not None:
        flags |= 64
        inp_b = inp_bc_sub.reshape(nz, M).contiguous()
    else:
        inp_b = dummy
    if w_eff is not None:
        flags |= 128
        w_t = w_eff.to(dtype=torch.float32)
        if w_t.ndim == 0:
            w_b = w_t.reshape(1, 1).expand(nz, M).contiguous()
        elif w_t.shape == (nz, M):
            w_b = w_t.contiguous()
        else:
            w_b = w_t.reshape(nz, nc, ny, nx).reshape(nz, M).contiguous()
    else:
        w_b = rd_f
    if dz_c.ndim == 2:
        flags |= 16
        dz_b = dz_c.reshape(nz, nc).contiguous()
    else:
        dz_b = dz_c.reshape(nz, 1).contiguous()

    from aoba import microphysics as _mp

    if return_q_prod:
        flags |= 256
    if return_q_evap:
        flags |= 512
    n_pr_rows = 2 + (nz if return_q_prod else 0) + (nz if return_q_evap else 0)
    pr_out = torch.empty((n_pr_rows, M), dtype=torch.float32, device=dev)

    from aoba.autotune import launch_1d_tuned

    t_mp6, gs_mp6 = launch_1d_tuned(M, "microphysics_6class_col", 128, dev)
    lib.microphysics_6class_col(
        th_o, qv_o, qc_o, qi_o, qr_o, qs_o, qg_o,
        nc_o, ni_o, nr_o, ns_o, ng_o,
        rd_f, dz_b, ocn_b, usfc_b, dust_b, ccn_b,
        pr_out, inp_b,
        [int(nz), int(M), int(sub_per_cell), int(flags)],
        [float(dt), float(C.R_D), float(imm_freeze_rate), float(C.P_REF)],
        [float(C.RV_OVER_RD), float(C.T_FREEZE), float(C.L_F0), float(C.L_V0)],
        [float(C.CP_D), float(C.EPS_WATER), float(ccn_ocean_cm3), float(ccn_land_cm3)],
        [float(ccn_dust_scale_cm3), float(inp_dust_enhance), float(kk00_auto_coef), float(C.T_ICE_ALL)],
        [float(_mp.QI_AGGREG_THRESH), float(_mp.RATE_ICE_AGGREG), float(_mp.E_RC * accr_enhance), float(_mp.E_SC)],
        [float(_mp.E_GC), float(_mp.VT_CLOUD_ICE), float(imm_freeze_slope), float(_mp.T00_PRECIP)],
        [
            float((_mp.A_FALL_RAIN / 842.0) * ((1000.0 / max(_mp.RHO_RAIN, 100.0)) ** 0.14)),
            float((_mp.A_FALL_SNOW / 4.84) * ((100.0 / max(_mp.RHO_SNOW, 20.0)) ** 0.10)),
            float((_mp.A_FALL_GRAUPEL / 94.5) * ((400.0 / max(_mp.RHO_GRAUPEL, 50.0)) ** 0.18)),
            float(subgrid_rh_halfwidth),
        ],
        w_b,
        [float(_mp.KK00_AUTO_COEF_LES), float(f_scale_mp), float(inp_min_het_m3), float(k_wbf_coef)],
        [float(_mp.E_SI), float(_mp.E_GI), float(kk00_nc_exp), 0.0],
        threads=t_mp6,
        group_size=gs_mp6,
    )
    sh4 = (nz, nc, ny, nx)
    sh3 = (nc, ny, nx)
    out_mp6: tuple[torch.Tensor, ...] = (
        th_o.reshape(sh4), qv_o.reshape(sh4), qc_o.reshape(sh4), qi_o.reshape(sh4),
        qr_o.reshape(sh4), qs_o.reshape(sh4), qg_o.reshape(sh4),
        nc_o.reshape(sh4), ni_o.reshape(sh4), nr_o.reshape(sh4), ns_o.reshape(sh4), ng_o.reshape(sh4),
        pr_out[0].reshape(sh3), pr_out[1].reshape(sh3),
    )
    if return_q_prod:
        out_mp6 = out_mp6 + (pr_out[2 : 2 + nz].reshape(sh4).to(dtype=rho_d.dtype),)
    if return_q_evap:
        ev_base = (2 + nz) if return_q_prod else 2
        out_mp6 = out_mp6 + (pr_out[ev_base : ev_base + nz].reshape(sh4).to(dtype=rho_d.dtype),)
    return out_mp6


def run_ozone_chem_metal(
    lib: Any,
    o3_vmr: torch.Tensor,
    pres_c: torch.Tensor,
    temp_c: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    q_v: torch.Tensor,
    mu0: torch.Tensor,
    surf_type: torch.Tensor,
    lai_cell: torch.Tensor,
    f_snow_cell: torch.Tensor,
    dt: float,
    *,
    n2o_ppmv: float,
    ch4_ppmv: float,
    ecl_ppbv: float,
    lnox_cell_kgn_m2s: torch.Tensor | None,
    fire_c_cell_kgc_m2s: torch.Tensor | None,
    surf_land_id: int,
    surf_ocean_id: int,
    uv_j_o2_scale: float = 1.0,
    lat_cell: torch.Tensor | None = None,
    forcing_4: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused 3D prognostic ozone photochemistry, dry deposition, and PBL mixing kernel."""
    nz, nc = pres_c.shape
    dev = pres_c.device

    o3_out = o3_vmr.contiguous() if o3_vmr.is_contiguous() else o3_vmr.contiguous()
    dummy = mu0.reshape(nc).contiguous()
    flags = 0
    if lnox_cell_kgn_m2s is not None:
        flags |= 1
        lnox_b = lnox_cell_kgn_m2s.reshape(nc).contiguous()
    else:
        lnox_b = dummy
    if fire_c_cell_kgc_m2s is not None:
        flags |= 2
        fire_b = fire_c_cell_kgc_m2s.reshape(nc).contiguous()
    else:
        fire_b = dummy
    if lat_cell is not None:
        flags |= 4
        lat_b = lat_cell.reshape(nc).contiguous()
    else:
        lat_b = dummy
    if dz_c.ndim == 2 and int(dz_c.shape[1]) == nc:
        flags |= 8
        dz_b = dz_c.reshape(nz, nc).contiguous()
    else:
        dz_b = dz_c.reshape(nz, 1).contiguous()
    if forcing_4 is not None:
        flags |= 16
        f4_b = forcing_4.to(device=dev, dtype=torch.float32).reshape(4).contiguous()
    else:
        f4_b = dummy

    from aoba import ozone_chemistry as _oz

    diag_out = torch.empty((4, nc), dtype=torch.float32, device=dev)
    lib.ozone_chem_col(
        o3_out,
        pres_c.contiguous(),
        temp_c.contiguous(),
        rho_d.contiguous(),
        dz_b,
        q_v.contiguous(),
        mu0.reshape(nc).contiguous(),
        surf_type.to(dtype=torch.int32).reshape(nc).contiguous(),
        lai_cell.reshape(nc).contiguous(),
        f_snow_cell.reshape(nc).contiguous(),
        lnox_b,
        fire_b,
        lat_b,
        diag_out,
        [int(nz), int(nc), int(flags), int(surf_land_id)],
        [float(dt), float(n2o_ppmv), float(ch4_ppmv), float(ecl_ppbv)],
        [float(C.GRAVITY), float(surf_ocean_id), float(_oz.VD_O3_CANOPY_STOM), float(uv_j_o2_scale)],
        [
            float(C.O2_MIXING_RATIO),
            float(_oz.PSC_TEMP_K),
            float(_oz.TROP_BG_PROD_S),
            float(_oz.LNOX_O3_PROD_EFF),
        ],
        [
            float(_oz.FIRE_O3_PROD_EFF),
            float(_oz.VD_O3_OCEAN),
            float(_oz.VD_O3_BARE_SNOW),
            float(_oz.VD_O3_CANOPY_CUTIC),
        ],
        f4_b,
        [float(_oz.TROP_HO2_SINK_S), float(_oz.N2O_PI_PPMV), float(_oz.CH4_PI_PPMV), float(_oz.ECL_REF_PPBV)],
        [float(_oz.PSC_LOSS_RATE_S), 0.0, 0.0, 0.0],
        threads=nc,
    )
    return o3_out, diag_out[0], diag_out[1], diag_out[2], diag_out[3]


def run_dynamic_lake_step_metal(
    lib: Any,
    lake: Any,
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    rho_1: torch.Tensor,
    z_ref_rel: torch.Tensor,
    sw1_dir_dn: torch.Tensor,
    sw1_dif_dn: torch.Tensor,
    sw2_dir_dn: torch.Tensor,
    sw2_dif_dn: torch.Tensor,
    lw_dn: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    mu0_cell: torch.Tensor,
    area_cell: torch.Tensor,
    f_cor_cell: torch.Tensor,
    dt: float,
    *,
    k_ext_m1: float = 0.5,
) -> None:
    """Execute single-launch fused Metal/CUDA 2-layer dynamic lake + ice + Kahan volume kernel."""
    nc = int(temp_1.numel())
    dev = temp_1.device
    geom_in = torch.stack([lake.f_cap, lake.h_cap, lake.v_cap_m3], dim=0).contiguous()
    force_in = torch.stack(
        [
            u_1, v_1, temp_1, qv_1, pres_sfc, rho_1, z_ref_rel,
            sw1_dir_dn, sw1_dif_dn, sw2_dir_dn, sw2_dif_dn, lw_dn,
            precip_rain, precip_snow, mu0_cell, area_cell, f_cor_cell,
        ],
        dim=0,
    ).contiguous()
    state_io = torch.stack(
        [
            lake.v_lake_m3, lake.v_lake_comp, lake.t_ml, lake.t_bot,
            lake.h_ml, lake.h_ice, lake.swe_ice, lake.t_ice,
        ],
        dim=0,
    ).contiguous()
    diag_out = torch.empty((13, nc), dtype=torch.float32, device=dev)

    from aoba import lakes as _lk

    lib.dynamic_lake_step_col(
        geom_in,
        force_in,
        state_io,
        diag_out,
        [int(nc), 0, 0, 0],
        [float(dt), float(k_ext_m1), float(C.T_FREEZE), float(C.STEFAN_BOLTZMANN)],
        [float(C.CP_D), float(C.L_V0), float(C.L_S0), float(C.L_F0)],
        [float(C.GRAVITY), float(C.VON_KARMAN), float(C.EPS_WATER), float(C.R_V)],
        [float(_lk.EMISS_LAKE), float(_lk.Z0_LAKE_OPEN), float(_lk.Z0_LAKE_ICE), float(_lk.H_ML_MIN)],
        [float(_lk.KZ_THERMOCLINE), float(_lk.GAMMA_W_ICE), 0.0, 0.0],
        threads=nc,
    )

    lake.v_lake_m3 = state_io[0].contiguous()
    lake.v_lake_comp = state_io[1].contiguous()
    lake.t_ml = state_io[2].contiguous()
    lake.t_bot = state_io[3].contiguous()
    lake.h_ml = state_io[4].contiguous()
    lake.h_ice = state_io[5].contiguous()
    lake.swe_ice = state_io[6].contiguous()
    lake.t_ice = state_io[7].contiguous()

    lake.f_lake = diag_out[0].contiguous()
    lake.h_lake = diag_out[1].contiguous()
    lake.f_ice = diag_out[2].contiguous()
    lake.t_rad = diag_out[3].contiguous()
    lake.alb_vis_dir = diag_out[4].contiguous()
    lake.alb_vis_dif = diag_out[5].contiguous()
    lake.alb_nir_dir = diag_out[6].contiguous()
    lake.alb_nir_dif = diag_out[7].contiguous()
    lake.shf = diag_out[8].contiguous()
    lake.lhf = diag_out[9].contiguous()
    lake.evap = diag_out[10].contiguous()
    lake.tau_x = diag_out[11].contiguous()
    lake.tau_y = diag_out[12].contiguous()


def run_explicit_lightning_poisson_metal(
    lib: Any,
    rhs_phys: torch.Tensor,
    dz_c: torch.Tensor,
    dx: float,
    dy: float,
) -> torch.Tensor:
    """Solve 2D/3D periodic-horizontal Dirichlet-vertical Poisson via rfft(2) + fused Thomas + irfft(2)."""
    nz, nc, ny, nx = rhs_phys.shape
    if nz <= 0 or nz > 128:
        raise ValueError(f"explicit_lightning_poisson_thomas requires 1 <= nz <= 128, got nz={nz}")
    dev = rhs_phys.device
    if ny == 1:
        rhs_hat = torch.fft.rfft(rhs_phys, dim=-1)
    else:
        rhs_hat = torch.fft.rfft2(rhs_phys, dim=(-2, -1))
    n_kx = int(rhs_hat.shape[-1])
    rhs_ri = torch.view_as_real(rhs_hat).contiguous()
    phi_ri = torch.empty_like(rhs_ri)

    if dz_c.ndim == 2:
        dz_b = dz_c.to(device=dev, dtype=torch.float32).contiguous()
        z_cols = int(dz_b.shape[1])
    else:
        dz_b = dz_c.to(device=dev, dtype=torch.float32).view(nz, 1).contiguous()
        z_cols = 1

    m_tot = nc * ny * n_kx
    lib.explicit_lightning_poisson_thomas(
        rhs_ri,
        phi_ri,
        dz_b,
        [int(nz), int(nc), int(ny), int(nx)],
        [int(n_kx), int(z_cols), 0, 0],
        [float(dx), float(dy), 0.0, 0.0],
        threads=m_tot,
    )
    phi_hat = torch.view_as_complex(phi_ri)
    if ny == 1:
        return torch.fft.irfft(phi_hat, n=nx, dim=-1).to(torch.float32).contiguous()
    return torch.fft.irfft2(phi_hat, s=(ny, nx), dim=(-2, -1)).to(torch.float32).contiguous()


def run_explicit_bulk_lightning_metal(
    lib: Any,
    q_chg: torch.Tensor,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_p: torch.Tensor,
    w_stag: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    *,
    dx: float,
    dy: float,
    dt: float,
    u_stag: torch.Tensor | None = None,
    v_stag: torch.Tensor | None = None,
    q_r_prog: torch.Tensor | None = None,
    q_s_prog: torch.Tensor | None = None,
    q_g_prog: torch.Tensor | None = None,
    n_c_prog: torch.Tensor | None = None,
    n_i_prog: torch.Tensor | None = None,
    n_s_prog: torch.Tensor | None = None,
    n_g_prog: torch.Tensor | None = None,
    rho_rain: float,
    rho_snow: float,
    rho_graupel: float,
    t0_precip: float,
    t00_precip: float,
    t0_graupel: float,
    t00_graupel: float,
    eps0: float,
    e_crit_sl: float,
    extent_frac: float,
    neut_frac: float,
    q_per_flash: float,
    z_cg_max: float,
    rar_half: float = 1.6,
    w_charge_half_ref: float = 1.2,
    nc_charge_half: float = 1.25e8,
    dq_max_c: float = 5.0e-13,
    rebound_frac: float = 0.90,
    tau_ion_s: float = 600.0,
    q_break_c_m3: float = 3.0e-9,
    q_safety_clamp: float = 1.0e-3,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Execute 3-kernel fused Metal/CUDA SCALE-LT explicit bulk lightning & discharge step."""
    nz, nc, ny, nx = rho_d.shape
    if nz <= 0 or nz > 64:
        raise ValueError(f"explicit_bulk_lightning_col requires 1 <= nz <= 64, got {nz}")
    dev = rho_d.device
    m_sub = nc * ny * nx

    q_in = q_chg.contiguous()
    q_out = torch.empty_like(q_in)
    rhs_phys = torch.empty((nz, nc, ny, nx), dtype=torch.float32, device=dev)
    ccd_km = torch.empty((nc, ny, nx), dtype=torch.float32, device=dev)
    n_cyc_sub = torch.empty((nc, ny, nx), dtype=torch.float32, device=dev)

    rho_b = rho_d.contiguous()
    th_b = theta_m.contiguous()
    qv_b = q_v.contiguous()
    qc_b = q_c.contiguous()
    qi_b = q_i.contiguous()
    qp_b = q_p.contiguous()
    w_b = w_stag.contiguous()

    flags = 0
    if q_g_prog is not None:
        flags |= 1
        qg_b = q_g_prog.contiguous()
        if q_r_prog is not None:
            flags |= 2
            qr_b = q_r_prog.contiguous()
        else:
            qr_b = qc_b
        if q_s_prog is not None:
            flags |= 4
            qs_b = q_s_prog.contiguous()
        else:
            qs_b = qc_b
    else:
        qr_b = qc_b
        qs_b = qc_b
        qg_b = qc_b

    if n_i_prog is not None:
        flags |= 8
        ni_b = n_i_prog.contiguous()
    else:
        ni_b = qc_b
    if n_s_prog is not None:
        flags |= 16
        ns_b = n_s_prog.contiguous()
    else:
        ns_b = qc_b
    if n_g_prog is not None:
        flags |= 32
        ng_b = n_g_prog.contiguous()
    else:
        ng_b = qc_b
    if n_c_prog is not None:
        flags |= 64
        nc_b = n_c_prog.contiguous()
    else:
        nc_b = qc_b

    hadv_flags = 0
    if u_stag is not None and nx > 1:
        hadv_flags |= 1
        u_b = u_stag.contiguous()
    else:
        u_b = qc_b
    if v_stag is not None and ny > 1:
        hadv_flags |= 2
        v_b = v_stag.contiguous()
    else:
        v_b = qc_b

    if z_c.ndim == 2:
        zc_b = z_c.to(device=dev, dtype=torch.float32).contiguous()
        dz_b = dz_c.to(device=dev, dtype=torch.float32).contiguous()
        z_cols = int(zc_b.shape[1])
    else:
        zc_b = z_c.to(device=dev, dtype=torch.float32).view(nz, 1).contiguous()
        dz_b = dz_c.to(device=dev, dtype=torch.float32).view(nz, 1).contiguous()
        z_cols = 1

    # Kernel 0: CFL-subcycled periodic horizontal donor-cell advection (no velocity clipping at typical winds)
    q_charge_in = q_in
    if hadv_flags != 0:
        cfl_lim = 0.225 if hadv_flags == 3 else 0.45
        dx_min = min(dx, dy) if hadv_flags == 3 else (dx if (hadv_flags & 1) else dy)
        n_sub = max(1, min(32, math.ceil(dt * 45.0 / max(cfl_lim * dx_min, 1.0))))
        dt_sub = dt / float(n_sub)
        c_max_x = cfl_lim * dx / max(dt_sub, 1.0e-3)
        c_max_y = cfl_lim * dy / max(dt_sub, 1.0e-3)
        q_pong = torch.empty_like(q_in)
        if hadv_flags == 1 and ny == 1 and 1 < nx <= 32 and (32 % nx == 0):
            rows_per_tg = 32 // nx
            n_rows = 5 * nz * nc
            n_tg = (n_rows + rows_per_tg - 1) // rows_per_tg
            lib.explicit_lightning_hadv_simd_2d(
                q_in,
                q_pong,
                u_b,
                [int(nz), int(nc), int(nx), int(n_sub)],
                [float(dt_sub / max(dx, 1.0)), float(c_max_x), 0.0, 0.0],
                threads=(n_tg * 32,),
                group_size=(32,),
            )
            q_charge_in = q_pong
        elif hadv_flags == 3 and ny > 1 and nx > 1 and (ny * nx) <= 1600:
            n_rows = 5 * nz * nc
            stride_c = ny * nx
            grp = stride_c if stride_c <= 256 else (192 if stride_c == 576 else (256 if stride_c <= 1024 else 416))
            lib.explicit_lightning_hadv_tg_3d(
                q_in,
                q_pong,
                u_b,
                v_b,
                [int(nz), int(nc), (int(ny) << 16) | int(nx), int(n_sub)],
                [float(dt_sub / max(dx, 1.0)), float(dt_sub / max(dy, 1.0)), float(c_max_x), float(c_max_y)],
                threads=(n_rows * grp,),
                group_size=(grp,),
            )
            q_charge_in = q_pong
        else:
            q_ping = q_in
            tot_h = 5 * nz * m_sub
            for _ in range(n_sub):
                lib.explicit_lightning_hadv_step(
                    q_ping,
                    q_pong,
                    u_b,
                    v_b,
                    [int(nz), int(nc), int(ny), int(nx)],
                    [int(hadv_flags), 0, 0, 0],
                    [float(dt_sub), float(c_max_x), float(c_max_y), 1.0 / max(dx, 1.0)],
                    [1.0 / max(dy, 1.0), 0.0, 0.0, 0.0],
                    threads=tot_h,
                )
                q_ping, q_pong = q_pong, q_ping
            q_charge_in = q_ping

    # Kernel 1: Takahashi charging + vertical implicit Thomas + melting + decay + Poisson RHS
    lib.explicit_lightning_charge_col(
        q_charge_in,
        q_out,
        rhs_phys,
        ccd_km,
        rho_b,
        th_b,
        qv_b,
        qc_b,
        qi_b,
        qp_b,
        qr_b,
        qs_b,
        qg_b,
        ni_b,
        ns_b,
        ng_b,
        w_b,
        zc_b,
        dz_b,
        [int(nz), int(nc), int(ny), int(nx)],
        [int(flags), int(z_cols), 0, 0],
        [float(dx), float(dy), float(dt), float(C.R_D / C.CV_D)],
        [float(C.P_REF), float(C.R_D), float(C.RV_OVER_RD), float(C.T_FREEZE)],
        [float(rho_rain), float(rho_snow), float(rho_graupel), float(t0_precip)],
        [float(t00_precip), float(t0_graupel), float(t00_graupel), float(1.0 / eps0)],
        nc_b,
        n_cyc_sub,
        [float(rar_half), float(w_charge_half_ref), float(nc_charge_half), float(dq_max_c)],
        [float(rebound_frac), float(tau_ion_s), float(q_break_c_m3), float(q_safety_clamp)],
        threads=m_sub,
    )

    # Kernel 2: Exact 2D/3D periodic-horizontal / Dirichlet-vertical Poisson (rfft2 + fused Thomas + irfft2)
    phi_e = run_explicit_lightning_poisson_metal(lib, rhs_phys, dz_b, dx, dy)

    # Kernel 3: Full-GPU E-field gradient across all m_sub + 256-thread domain breakdown & discharge
    e_mag = torch.empty((nz, nc, ny, nx), dtype=torch.float32, device=dev)
    e_z = torch.empty((nz, nc, ny, nx), dtype=torch.float32, device=dev)
    max_rat_sub = torch.empty((m_sub,), dtype=torch.float32, device=dev)
    flash_tot_sub = torch.empty((nc, ny, nx), dtype=torch.float32, device=dev)
    flash_cg_sub = torch.empty((nc, ny, nx), dtype=torch.float32, device=dev)
    f_cg_sub = torch.empty((nc, ny, nx), dtype=torch.float32, device=dev)

    th_ef = m_sub
    gs_ef = min(256, ((m_sub + 31) // 32) * 32) if m_sub > 0 else 32
    lib.explicit_lightning_efield_col(
        phi_e,
        rho_b,
        dz_b,
        e_mag,
        e_z,
        max_rat_sub,
        [int(nz), int(nc), int(ny), int(nx)],
        [int(z_cols), 0, 0, 0],
        [float(dx), float(dy), float(e_crit_sl), 0.0],
        threads=th_ef,
        group_size=(gs_ef,),
    )
    lib.explicit_lightning_discharge_grp(
        q_out,
        max_rat_sub,
        rho_b,
        zc_b,
        dz_b,
        e_mag,
        e_z,
        flash_tot_sub,
        flash_cg_sub,
        f_cg_sub,
        [int(nz), int(nc), int(ny), int(nx)],
        [int(z_cols), 0, 0, 0],
        [float(dx), float(dy), float(dt), float(e_crit_sl)],
        [float(extent_frac), float(neut_frac), float(q_per_flash), float(z_cg_max)],
        n_cyc_sub,
        threads=(nc * 256,),
        group_size=(256,),
    )

    return q_out, phi_e, e_mag, e_z, flash_tot_sub, flash_cg_sub, f_cg_sub, ccd_km


def run_crm_plume_scan_fwd_metal(
    lib: Any,
    m_up_all: torch.Tensor,
    f_out_all: torch.Tensor,
    f_sed_col: torch.Tensor,
    qn_base: torch.Tensor,
    th_l: torch.Tensor,
    ex_safe: torch.Tensor,
    ex_int: torch.Tensor,
    p_env: torch.Tensor,
    dm: torch.Tensor,
    u_pre: torch.Tensor,
    v_pre: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Execute fused parameter-free conserved upward streamtube scan on Metal/CUDA."""
    k_cnt, b_cnt = int(m_up_all.shape[0]), int(m_up_all.shape[1])
    dev, dtype = m_up_all.device, m_up_all.dtype
    fq_dn = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    fq_up = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    h_plume = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    fu_pl = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    fv_pl = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    q_out_pl = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    q_ice_pl = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    dq_det_u = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    q_u_save = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    th_u_save = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    u_u_save = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    v_u_save = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    inv_t_span = 1.0 / max(float(C.T_FREEZE - C.T_ICE_ALL), 1.0)
    lib.crm_plume_scan_fwd(
        m_up_all.contiguous(), f_out_all.contiguous(), f_sed_col.contiguous(),
        qn_base.contiguous(), th_l.contiguous(),
        ex_safe.contiguous(), ex_int.contiguous(), p_env.contiguous(), dm.contiguous(),
        u_pre.contiguous(), v_pre.contiguous(),
        fq_dn, fq_up, h_plume, fu_pl, fv_pl, q_out_pl, q_ice_pl, dq_det_u,
        q_u_save, th_u_save, u_u_save, v_u_save,
        [k_cnt, b_cnt, 0, 0],
        [float(C.CP_D), float(C.L_V0), float(C.L_F0), float(C.T_FREEZE)],
        [float(C.EPS_WATER), float(C.T_ICE_ALL), float(inv_t_span), float(C.R_V)],
        threads=b_cnt,
    )
    return fq_dn, fq_up, h_plume, fu_pl, fv_pl, q_out_pl, q_ice_pl, dq_det_u, q_u_save, th_u_save, u_u_save, v_u_save


def run_crm_plume_scan_bwd_metal(
    lib: Any,
    gfq_dn: torch.Tensor,
    gfq_up: torch.Tensor,
    gh_plume: torch.Tensor,
    gfu_pl: torch.Tensor,
    gfv_pl: torch.Tensor,
    gq_out_pl: torch.Tensor,
    gq_ice_pl: torch.Tensor,
    gdq_det: torch.Tensor,
    m_up_all: torch.Tensor,
    f_out_all: torch.Tensor,
    f_sed_col: torch.Tensor,
    qn_base: torch.Tensor,
    th_l: torch.Tensor,
    ex_safe: torch.Tensor,
    ex_int: torch.Tensor,
    p_env: torch.Tensor,
    dm: torch.Tensor,
    u_pre: torch.Tensor,
    v_pre: torch.Tensor,
    q_u_save: torch.Tensor,
    th_u_save: torch.Tensor,
    u_u_save: torch.Tensor,
    v_u_save: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute exact reverse-mode adjoint of the parameter-free upward streamtube scan on Metal/CUDA."""
    k_cnt, b_cnt = int(m_up_all.shape[0]), int(m_up_all.shape[1])
    dev, dtype = m_up_all.device, m_up_all.dtype
    grad_m_up = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    grad_f_out = torch.empty((k_cnt, b_cnt), device=dev, dtype=dtype)
    grad_f_sed = torch.empty((b_cnt,), device=dev, dtype=dtype)
    inv_t_span = 1.0 / max(float(C.T_FREEZE - C.T_ICE_ALL), 1.0)
    lib.crm_plume_scan_bwd(
        gfq_dn.contiguous(), gfq_up.contiguous(), gh_plume.contiguous(),
        gfu_pl.contiguous(), gfv_pl.contiguous(),
        gq_out_pl.contiguous(), gq_ice_pl.contiguous(), gdq_det.contiguous(),
        m_up_all.contiguous(), f_out_all.contiguous(), f_sed_col.contiguous(),
        qn_base.contiguous(), th_l.contiguous(),
        ex_safe.contiguous(), ex_int.contiguous(), p_env.contiguous(), dm.contiguous(),
        u_pre.contiguous(), v_pre.contiguous(),
        q_u_save.contiguous(), th_u_save.contiguous(), u_u_save.contiguous(), v_u_save.contiguous(),
        grad_m_up, grad_f_out, grad_f_sed,
        [k_cnt, b_cnt, 0, 0],
        [float(C.CP_D), float(C.L_V0), float(C.L_F0), float(C.T_FREEZE)],
        [float(C.EPS_WATER), float(C.T_ICE_ALL), float(inv_t_span), float(C.R_V)],
        threads=b_cnt,
    )
    return grad_m_up, grad_f_out, grad_f_sed


def run_crm_evap_scan_fwd_metal(
    lib: Any,
    p_fall: torch.Tensor,
    p_fall_ice: torch.Tensor,
    w_evap: torch.Tensor,
    t_base: torch.Tensor,
    dm: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Execute fused top-down wet-bulb evaporation & Stefan melting scan on Metal/CUDA."""
    nz, b_cnt = int(p_fall.shape[0]), int(p_fall.shape[1])
    dev, dtype = p_fall.device, p_fall.dtype
    dq_evap = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    dt_evap_melt = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    p_tot_mass = torch.empty((b_cnt,), device=dev, dtype=dtype)
    m_ice_rem = torch.empty((b_cnt,), device=dev, dtype=dtype)
    pb_save = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    pib_save = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    lib.crm_evap_scan_fwd(
        p_fall.contiguous(), p_fall_ice.contiguous(), w_evap.contiguous(),
        t_base.contiguous(), dm.contiguous(),
        dq_evap, dt_evap_melt, p_tot_mass, m_ice_rem, pb_save, pib_save,
        [nz, b_cnt, 0, 0],
        [float(C.CP_D), float(C.L_V0), float(C.L_F0), float(C.T_FREEZE)],
        threads=b_cnt,
    )
    return dq_evap, dt_evap_melt, p_tot_mass, m_ice_rem, pb_save, pib_save


def run_crm_evap_scan_bwd_metal(
    lib: Any,
    gdq_evap: torch.Tensor,
    gdt_em: torch.Tensor,
    gp_tot: torch.Tensor,
    gm_ice_rem: torch.Tensor,
    pb_save: torch.Tensor,
    pib_save: torch.Tensor,
    w_evap: torch.Tensor,
    t_base: torch.Tensor,
    dm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute exact reverse-mode adjoint of wet-bulb evaporation & Stefan melting scan on Metal/CUDA."""
    nz, b_cnt = int(pb_save.shape[0]), int(pb_save.shape[1])
    dev, dtype = pb_save.device, pb_save.dtype
    g_p_fall = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    g_p_fall_ice = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    g_w_evap = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    g_t_base = torch.empty((nz, b_cnt), device=dev, dtype=dtype)
    lib.crm_evap_scan_bwd(
        gdq_evap.contiguous(), gdt_em.contiguous(), gp_tot.contiguous(), gm_ice_rem.contiguous(),
        pb_save.contiguous(), pib_save.contiguous(), w_evap.contiguous(), t_base.contiguous(), dm.contiguous(),
        g_p_fall, g_p_fall_ice, g_w_evap, g_t_base,
        [nz, b_cnt, 0, 0],
        [float(C.CP_D), float(C.L_V0), float(C.L_F0), float(C.T_FREEZE)],
        threads=b_cnt,
    )
    return g_p_fall, g_p_fall_ice, g_w_evap, g_t_base


def run_aerosol_bc_aging_arg00_ccn_metal(
    lib: Any,
    *,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    q_ss: torch.Tensor,
    q_so4: torch.Tensor,
    q_bc: torch.Tensor,
    q_oc: torch.Tensor,
    q_bc_pre: torch.Tensor,
    f_bc_phil: torch.Tensor,
    emis_bc: torch.Tensor,
    emis_bc_fire: torch.Tensor,
    plume_top_m: torch.Tensor,
    dt: float,
    alpha_age_bc: float,
    bc_fire_phil_init: float,
    bc_anthro_phil_init: float,
    q_dust_3d: torch.Tensor | None = None,
    temp_3d: torch.Tensor | None = None,
    pres_3d: torch.Tensor | None = None,
    w_eff: float | torch.Tensor = 0.4,
    max_ccn_m3: float = 5.0e9,
    use_ccn_loft: bool = True,
    bc_inp_scale: float = 5.0e6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused BC hydrophilic aging, BC deposition, and 5/6-mode ARG00 CCN activation on Metal/CUDA."""
    nz, nc = int(rho_d.shape[0]), int(rho_d.shape[1])
    dev = rho_d.device
    dz_2d = dz_c.view(nz, -1).contiguous()
    dz_cols = int(dz_2d.shape[1])
    dummy = torch.zeros((1,), dtype=torch.float32, device=dev)

    has_dust = q_dust_3d is not None
    has_temp = temp_3d is not None
    has_pres = pres_3d is not None
    if isinstance(w_eff, torch.Tensor):
        if w_eff.shape == rho_d.shape:
            w_mode = 2
            w_buf = w_eff.to(dtype=torch.float32, device=dev).contiguous()
        elif w_eff.ndim == 1 and int(w_eff.shape[0]) == nc:
            w_mode = 1
            w_buf = w_eff.to(dtype=torch.float32, device=dev).contiguous()
        elif w_eff.ndim == 2 and w_eff.shape == (1, nc):
            w_mode = 1
            w_buf = w_eff.to(dtype=torch.float32, device=dev).reshape(nc).contiguous()
        else:
            w_mode = 2
            w_buf = w_eff.to(dtype=torch.float32, device=dev).expand(nz, nc).contiguous()
        w_scalar = 0.4
    else:
        w_mode = 0
        w_buf = dummy
        w_scalar = float(w_eff)

    flags = (1 if has_dust else 0) | (2 if has_temp else 0) | (4 if has_pres else 0) | (w_mode << 3) | (0 if use_ccn_loft else 32)
    f_phil_out = torch.empty_like(rho_d)
    ccn_3d_out = torch.empty_like(rho_d)
    ccn_0_out = torch.empty((nc,), dtype=rho_d.dtype, device=dev)
    inp_bc_out = torch.empty_like(rho_d)
    dep_bc_out = torch.empty((nc,), dtype=rho_d.dtype, device=dev)

    lib.aerosol_bc_aging_arg00_ccn_col(
        rho_d.contiguous(),
        dz_2d,
        q_ss.contiguous(),
        q_so4.contiguous(),
        q_bc.contiguous(),
        q_oc.contiguous(),
        q_dust_3d.contiguous() if q_dust_3d is not None else dummy,
        temp_3d.contiguous() if temp_3d is not None else dummy,
        pres_3d.contiguous() if pres_3d is not None else dummy,
        w_buf,
        q_bc_pre.contiguous(),
        f_bc_phil.contiguous(),
        emis_bc.reshape(nc).contiguous(),
        emis_bc_fire.reshape(nc).contiguous(),
        plume_top_m.reshape(nc).contiguous(),
        f_phil_out,
        ccn_3d_out,
        ccn_0_out,
        inp_bc_out,
        dep_bc_out,
        [nz, nc, dz_cols, flags],
        [float(dt), float(alpha_age_bc), float(bc_fire_phil_init), float(bc_anthro_phil_init)],
        [float(C.T_FREEZE), float(C.R_D), float(C.EPS_WATER), float(C.L_V0)],
        [float(C.GRAVITY), float(C.CP_D), w_scalar, float(max_ccn_m3)],
        [float(bc_inp_scale), 0.0, 0.0, 0.0],
        threads=nc,
    )
    return f_phil_out, ccn_3d_out, ccn_0_out, inp_bc_out, dep_bc_out
