"""Hardware-portable fused batched tridiagonal Thomas solver (Metal / CUDA / CPU).

Solves M independent K x K tridiagonal linear systems simultaneously:
    dl[k, m] * x[k - 1, m] + d[k, m] * x[k, m] + du[k, m] * x[k + 1, m] = rhs[k, m]
for k = 0, ..., K - 1 and m = 0, ..., M - 1, with dl[0, m] = 0 and du[K - 1, m] = 0.

Used identically by:
1. Vertically implicit acoustic/gravity HEVI dynamics (Skamarock et al., 2012, Sec. 3;
   Nishizawa et al., 2025, SCALE-RM Sec. 6; K = N_z or N_z + 1).
2. Generalized multi-layer two-stream radiative transfer (Toon et al., 1989, Eqs. 39-47;
   K = 2 * N_z).

On Apple Silicon GPUs (`mps`), compiles fused Metal compute shaders (1 GPU thread per
column m or 32-lane SIMD warp). On NVIDIA GPUs (`cuda`), automatically transpiles the
identical single-source shaders into native CUDA C++17 kernels via `aoba.kernels_cuda`
and PyTorch's JIT extension compiler, while retaining an identical pure-PyTorch fallback
for CPU backends.
"""

from __future__ import annotations

import os
from typing import Any
import torch

from aoba.runtime import clear_cuda_graph_cache, is_in_cuda_graph_capture_or_prep, resolve_device_index


def mean_2d(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """Fast 1D reduction over the trailing `(ny, nx)` dimensions."""
    m = x.reshape(*x.shape[:-2], -1).mean(dim=-1)
    return m.unsqueeze(-1).unsqueeze(-1) if keepdim else m


def sum_2d(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """Fast 1D sum over the trailing `(ny, nx)` dimensions."""
    s = x.reshape(*x.shape[:-2], -1).sum(dim=-1)
    return s.unsqueeze(-1).unsqueeze(-1) if keepdim else s

from aoba.kernels_cuda import get_cuda_lib
from aoba.kernels_extra import (
    EXTRA_METAL_SHADER_SRC,
    _get_scvt_mesh_cache,
    run_bio_prepare_two_leaf_metal,
    run_conv_cmt_metal,
    run_crm_fct_advect_metal,
    run_crm_fct_multi_metal,
    run_crm_fct_pair_metal,
    run_crm_fct_quad_metal,
    run_crm_microphysics_2m_metal,
    run_crm_microphysics_metal,
    run_crm_mynn_metal,
    run_crm_pool_reanchor_pre_metal,
    run_crm_pool_sanitize_post_metal,
    run_crm_post_dyn_pre_mynn_metal,
    run_crm_post_mynn_pre_mp_metal,
    run_crm_sgs_metal,
    run_lgt_extract_feat_metal,
    run_ossp_subgrid_struct_metal,
    run_post_crm_accum_metal,
    run_red_sprites_metal,
    run_root_zone_water_5layer_metal,
    run_scvt_biharmonic_visc_metal,
    run_scvt_div_metal,
    run_scvt_fast_acoustic_metal,
    run_scvt_scalar_lap_metal,
    run_scvt_storm_smag_metal,
    run_scvt_trisk_rot_metal,
    run_scvt_vec_lap_metal,
    run_scvt_vorticity_metal,
    run_soil_hydro_5layer_metal,
    run_soil_thermo_5layer_metal,
    run_surface_land_post_newton_metal,
    run_surface_land_pre_newton_metal,
    run_surface_ocean_pre_transfer_metal,
)
from aoba.kernels_physics import (
    PHYSICS_METAL_SHADER_SRC,
    run_crm_distill_closure_metal,
    run_crm_distill_extract_metal,
    run_crm_ens_mean_unc_transpose_metal,
    run_crm_lightning_metal,
    run_crm_spatial_head_metal,
    run_crm_student_tile_fast_nonrad_metal,
    run_crm_student_tile_update_metal,
    run_crm_student_w_qke_nc_ni_metal,
    run_diagnose_p_T_metal,
    run_diagnose_p_T_rh_metal,
    run_diagnose_p_ex_tv_metal,
    run_dust_column_metal,
    run_kahan_add_metal,
    run_land_carbon_cn_fire_metal,
    run_meso_mol_diff_metal,
    run_meso_nox_nlc_metal,
    run_natural_aerosol_4sp_metal,
    run_ngwd_front_extract_metal,
    run_ngwd_full_metal,
    run_ngwd_propagate_metal,
    run_sp_lid_gw_deposit_metal,
    run_ocean_bgc_column_metal,
    run_ocean_bgc_margin_fe_metal,
    run_ocean_wave_swell_metal,
    run_ogcm_baroclinic_f_fixed_metal,
    run_ogcm_baroclinic_rk3_update_metal,
    run_ogcm_vadv_ws3_edge_metal,
    run_ogcm_barotropic_rk3_metal,
    run_ogcm_baro_vsum_edge_metal,
    run_ogcm_chl_sw_atten_metal,
    run_ogcm_fct_zstar_metal,
    run_ogcm_gm_bolus_edge_metal,
    run_ogcm_ke_pbern_cell_metal,
    run_ogcm_kpp_vdiff_metal,
    run_ogcm_mom_vdiff_metal,
    run_ogcm_multi_vdiff_metal,
    run_ogcm_pack_ts3_metal,
    run_ogcm_pre_kpp_metal,
    run_ogcm_s2_edge_cell_metal,
    run_ogcm_tracer_vdiff_freeze_metal,
    run_ogcm_trisk_coriolis_wet_metal,
    run_ogcm_vec_lap_dyn_nu4_wet_metal,
    run_ogcm_vec_lap_wet_metal,
    run_ogcm_w_continuity_metal,
    run_ogcm_zstar_h_w_metal,
    run_oro_gwd_metal,
    run_ozone_pert_metal,
    run_q_conv_diag_metal,
    run_rad_ckd_metal,
    run_rad_distill_closure_metal,
    run_rad_distill_extract_metal,
    run_rad_four_band_metal,
    run_scvt_fct_advect_metal,
    run_scvt_post_rho_thm_metal,
    run_scvt_pre_m_thm_qload_metal,
    run_scvt_project_winds_metal,
    run_scvt_reconstruct_winds_metal,
    run_scvt_rk3_prep_metal,
    run_seaice_evp_subcycle_metal,
    run_seaice_itd_advect_tend_metal,
    run_seaice_itd_fct_metal,
    run_seaice_itd_sync_metal,
    run_surface_albedos_metal,
    run_surface_land_newton_jac_metal,
    run_surface_land_pre_bio_metal,
    run_surface_ocean_seaice_post_metal,
    run_surface_transfer_metal,
    run_two_leaf_gas_exchange_metal,
    run_aerosol_plume_metal,
    run_aerosol_rainout_metal,
    run_water_isotopes_conv_metal,
    run_water_isotopes_metal,
)
from aoba.kernels_ac_grid import (
    AC_GRID_METAL_SHADER_SRC,
    run_meso_mol_diff_xyz_metal,
    run_ogcm_bc_helmholtz_metal,
    run_ogcm_bc_rk3_edge_from_lamb_metal,
    run_ogcm_bc_sync_post_barotropic_metal,
    run_ogcm_bgrid_biharm_metal,
    run_ogcm_bgrid_f_fixed_metal,
    run_ogcm_vadv_ws3_vert_metal,
    run_ogcm_bgrid_mom_vdiff_metal,
    run_ogcm_bgrid_rk3_stage_metal,
    run_ogcm_project_vert_metal,
    run_ogcm_project_vert_tangent_metal,
    run_ogcm_reconstruct_vert_metal,
    run_scvt_ac_div_couple_cell_metal,
    run_scvt_ac_nullspace_finish_cell_metal,
    run_scvt_ac_pre_rk3_edge_visc_metal,
    run_scvt_ac_reconstruct_comb_cell_metal,
    run_scvt_ac_rk3_stage_prep_metal,
    run_scvt_ac_rot_couple_edge_metal,
    run_scvt_ac_stage_u_xyz_metal,
    run_scvt_agrid_biharm_metal,
    run_scvt_agrid_fast_acoustic_metal,
    run_scvt_en_to_xyz_cell_metal,
    run_scvt_caas_ratio_limit_metal,
    run_scvt_monotone_hyper6_q_metal,
    run_scvt_project_xyz_metal,
    run_scvt_project_xyz_pair_metal,
    run_scvt_reconstruct_xyz_metal,
    run_scvt_xyz_to_en_cell_metal,
)
from aoba.kernels_esm import (
    ESM_METAL_SHADER_SRC,
    run_aerosol_bc_aging_arg00_ccn_metal,
    run_crm_evap_scan_bwd_metal,
    run_crm_evap_scan_fwd_metal,
    run_crm_plume_scan_bwd_metal,
    run_crm_plume_scan_fwd_metal,
    run_dynamic_lake_step_metal,
    run_microphysics_6class_metal,
    run_ozone_chem_metal,
    run_rad_ckd_hd_metal,
    run_rad_rrtmgp_metal,
)

_MAX_METAL_K: int = 128
_MAX_COL_METAL_K: int = 64
_METAL_SHADER_LIB = None
_CRM_WS_CACHE: dict[tuple[str, int, int, int, int, int, int], dict[str, torch.Tensor]] = {}
_ENABLE_FP16_FAST_DYNAMICS: bool = True


def set_fp16_fast_dynamics_default(enabled: bool) -> None:
    """Set module-level default for perturbation-form FP16 fast acoustic dynamics."""
    global _ENABLE_FP16_FAST_DYNAMICS
    _ENABLE_FP16_FAST_DYNAMICS = bool(enabled)


def get_fp16_fast_dynamics_default() -> bool:
    """Return module-level default for perturbation-form FP16 fast acoustic dynamics."""
    return bool(_ENABLE_FP16_FAST_DYNAMICS)


_CRM_WS3_VERTICAL_MOMENTUM: bool = False


def set_crm_ws3_vertical_momentum(enabled: bool) -> None:
    """Select the vertical advection of CRM `u`, `v`: third-order Wicker-Skamarock (True) or first-order upwind (False)."""
    global _CRM_WS3_VERTICAL_MOMENTUM
    _CRM_WS3_VERTICAL_MOMENTUM = bool(enabled)


def get_crm_ws3_vertical_momentum() -> bool:
    """Return whether the CRM advects `u`, `v` vertically with the third-order scheme."""
    return _CRM_WS3_VERTICAL_MOMENTUM


_SCVT_WS3_VERTICAL_MOMENTUM: bool = False


def set_scvt_ws3_vertical_momentum(enabled: bool) -> None:
    """Select host SCVT vertical momentum advection: non-uniform 3-pt quadratic upwind (True) or baseline upwind-biased (False)."""
    global _SCVT_WS3_VERTICAL_MOMENTUM
    _SCVT_WS3_VERTICAL_MOMENTUM = bool(enabled)


def get_scvt_ws3_vertical_momentum() -> bool:
    """Return whether host SCVT advects `u_xyz`, `u_edge`, and `w` vertically with the 3-pt quadratic upwind scheme."""
    return _SCVT_WS3_VERTICAL_MOMENTUM


_METAL_THOMAS_SRC = """
#include <metal_stdlib>
using namespace metal;

#ifdef __METAL_VERSION__
inline float h2f(half h) { return float(h); }
inline half f2h(float f) { return half(clamp(f, -65500.0f, 65500.0f)); }
inline uint pack_h2(float a, float b) { return as_type<uint>(half2(f2h(a), f2h(b))); }
inline float2 unpack_h2(uint u) {
    half2 h = as_type<half2>(u);
    return float2(float(h.x), float(h.y));
}
inline void unpack_h2(uint u, thread float &a, thread float &b) {
    half2 h = as_type<half2>(u);
    a = float(h.x);
    b = float(h.y);
}
inline uint2 pack_h4(float a, float b, float c, float d) {
    return as_type<uint2>(half4(f2h(a), f2h(b), f2h(c), f2h(d)));
}
inline float4 unpack_h4(uint2 u) {
    half4 h = as_type<half4>(u);
    return float4(float(h.x), float(h.y), float(h.z), float(h.w));
}
inline void unpack_h4(uint2 u, thread float &a, thread float &b, thread float &c, thread float &d) {
    half4 h = as_type<half4>(u);
    a = float(h.x);
    b = float(h.y);
    c = float(h.z);
    d = float(h.w);
}
inline uint pack_u16_2(float a, float b) {
    uint ia = min(uint(max(a, 0.0f) * 65535.0f + 0.5f), 65535u);
    uint ib = min(uint(max(b, 0.0f) * 65535.0f + 0.5f), 65535u);
    return ia | (ib << 16u);
}
inline float2 unpack_u16_2(uint u) {
    return float2(float(u & 0xFFFFu) * (1.0f / 65535.0f), float(u >> 16u) * (1.0f / 65535.0f));
}
inline void unpack_u16_2(uint u, thread float &a, thread float &b) {
    a = float(u & 0xFFFFu) * (1.0f / 65535.0f);
    b = float(u >> 16u) * (1.0f / 65535.0f);
}
inline uint2 pack_u2(uint a, uint b) { return uint2(a, b); }
inline uint f32_to_u32(float v) { return as_type<uint>(v); }
inline float u32_to_f32(uint u) { return as_type<float>(u); }
#define AOBA_UNROLL _Pragma("unroll")
#define AOBA_WARP_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)
#endif

kernel void batched_thomas(
    device const float* dl  [[buffer(0)]],
    device const float* d   [[buffer(1)]],
    device const float* du  [[buffer(2)]],
    device const float* rhs [[buffer(3)]],
    device float* out       [[buffer(4)]],
    constant uint& K        [[buffer(5)]],
    constant uint& M        [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= M) return;

    float c_star[128];
    float d_star[128];

    float inv_d0 = 1.0f / d[tid];
    c_star[0] = du[tid] * inv_d0;
    d_star[0] = rhs[tid] * inv_d0;

    for (uint k = 1; k < K; ++k) {
        uint idx = k * M + tid;
        float denom = 1.0f / (d[idx] - dl[idx] * c_star[k - 1]);
        c_star[k] = du[idx] * denom;
        d_star[k] = (rhs[idx] - dl[idx] * d_star[k - 1]) * denom;
    }

    uint last_idx = (K - 1) * M + tid;
    float x_next = d_star[K - 1];
    out[last_idx] = x_next;

    for (int k = int(K) - 2; k >= 0; --k) {
        uint idx = uint(k) * M + tid;
        x_next = d_star[k] - c_star[k] * x_next;
        out[idx] = x_next;
    }
}

kernel void crm_fast_uv_flux(
    device const float* rho_x        [[buffer(0)]],
    device const float* rho_y        [[buffer(1)]],
    device const float* rtot_x_inv   [[buffer(2)]],
    device const float* rtot_y_inv   [[buffer(3)]],
    device const float* a_p_s        [[buffer(4)]],   // stage pressure p_s
    device const float* dp_dThm_s    [[buffer(5)]],
    device const float* tend_u_slow  [[buffer(6)]],
    device const float* tend_v_slow  [[buffer(7)]],
    device const float* Thm_cur      [[buffer(8)]],
    device const float* u_cur        [[buffer(9)]],
    device const float* v_cur        [[buffer(10)]],
    device float* u_nxt              [[buffer(11)]],
    device float* v_nxt              [[buffer(12)]],
    device float* fx_buf             [[buffer(13)]],
    device float* fy_buf             [[buffer(14)]],
    device float* fx_acc             [[buffer(15)]],
    device float* fy_acc             [[buffer(16)]],
    constant ulong4& u_dim           [[buffer(17)]],  // [nz, n_col, ny, nx]
    constant uint& accum             [[buffer(18)]],
    constant float4& f_p             [[buffer(19)]],  // [dt_ac, dx, dy, 0]
    device const float* Thm_ref      [[buffer(20)]],  // stage linearization Thm_s
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (gid >= nz * M) return;

    uint k = gid / M;
    uint tid = gid - k * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;

    uint ix_p1 = (ix + 1 < nx) ? (ix + 1) : 0;
    uint iy_p1 = (iy + 1 < ny) ? (iy + 1) : 0;
    uint idx_xp = k * M + col * stride_c + iy * nx + ix_p1;
    uint idx_yp = k * M + col * stride_c + iy_p1 * nx + ix;

    float p_self = fma(dp_dThm_s[gid],    Thm_cur[gid]    - Thm_ref[gid],    a_p_s[gid]);
    float p_xp   = fma(dp_dThm_s[idx_xp], Thm_cur[idx_xp] - Thm_ref[idx_xp], a_p_s[idx_xp]);
    float p_yp   = fma(dp_dThm_s[idx_yp], Thm_cur[idx_yp] - Thm_ref[idx_yp], a_p_s[idx_yp]);

    float dt_ac = f_p.x;
    float inv_dx = 1.0f / f_p.y;
    float inv_dy = 1.0f / f_p.z;

    float pgf_u = -(p_xp - p_self) * inv_dx * rtot_x_inv[gid];
    float pgf_v = -(p_yp - p_self) * inv_dy * rtot_y_inv[gid];

    float u0_v = u_cur[gid];
    float v0_v = v_cur[gid];
    float u1_v = u0_v + dt_ac * (tend_u_slow[gid] + pgf_u);
    float v1_v = v0_v + dt_ac * (tend_v_slow[gid] + pgf_v);

    float fx_v = rho_x[gid] * (1.10f * u1_v - 0.10f * u0_v);
    float fy_v = rho_y[gid] * (1.10f * v1_v - 0.10f * v0_v);

    u_nxt[gid] = u1_v;
    v_nxt[gid] = v1_v;
    fx_buf[gid] = fx_v;
    fy_buf[gid] = fy_v;
    if (accum == 1u) {
        float w_acc = f_p.w;
        fx_acc[gid] = fx_v * w_acc;
        fy_acc[gid] = fy_v * w_acc;
    } else if (accum == 2u) {
        float w_acc = f_p.w;
        fx_acc[gid] += fx_v * w_acc;
        fy_acc[gid] += fy_v * w_acc;
    }
}

kernel void crm_fast_hevi_col(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* w_cur         [[buffer(2)]],
    device const float* fx_buf        [[buffer(3)]],
    device const float* fy_buf        [[buffer(4)]],
    device const float* thm_x_eff     [[buffer(5)]],
    device const float* thm_y_eff     [[buffer(6)]],
    device const float* a_p_s         [[buffer(7)]],
    device const float* dp_dThm_s     [[buffer(8)]],
    device const float* q_load        [[buffer(9)]],
    device const float* tend_w_slow   [[buffer(10)]],
    device const float* tend_Thm_slow [[buffer(11)]],
    device const float* rho_dw        [[buffer(12)]],
    device const float* rho_tot_w     [[buffer(13)]],
    device const float* thm_w         [[buffer(14)]],
    device const float* dl            [[buffer(15)]],
    device const float* inv_den_buf   [[buffer(16)]],  // pre-factored inv_den in diag
    device const float* c_star_buf    [[buffer(17)]],  // pre-factored c_star in du
    device const float* dz_c          [[buffer(18)]],
    device const float* dz_w_int      [[buffer(19)]],
    device const float* sponge_w      [[buffer(20)]],
    device float* rho_nxt             [[buffer(21)]],
    device float* Thm_nxt             [[buffer(22)]],
    device float* w_nxt               [[buffer(23)]],
    device float* fz_acc              [[buffer(24)]],
    constant ulong4& u_dim            [[buffer(25)]],  // [nz, n_col, ny, nx]
    constant ulong4& u_flg            [[buffer(26)]],  // [dz_cols, accum (0=off,1=init,2=add), 0, 0]
    constant float4& f_p0             [[buffer(27)]],  // [dt_ac, beta, gravity, dx]
    constant float4& f_p1             [[buffer(28)]],  // [dy, inv_nac, 0, 0]
    device const float* Thm_ref       [[buffer(29)]],  // stage linearization Thm_s
    uint tid [[thread_position_in_grid]])
{
    uint K = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint dz_cols = uint(u_flg.x);
    uint accum = uint(u_flg.y);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (tid >= M || K < 2u || K > 128u) return;

    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col_dz = (dz_cols > 1u) ? col : 0u;

    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint tid_xm = col * stride_c + iy * nx + ix_m1;
    uint tid_ym = col * stride_c + iy_m1 * nx + ix;

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float inv_nac = f_p1.y;

    float p_blend_prev = 0.0f;
    float rtot_blend_prev = 0.0f;
    float fz_old_below = 0.0f;
    float thm_w_below = 0.0f;
    float d_prev = 0.0f;

    for (uint k = 0u; k < K; ++k) {
        uint idx = k * M + tid;
        uint idx_xm = k * M + tid_xm;
        uint idx_ym = k * M + tid_ym;

        float fx_0 = fx_buf[idx];
        float fx_m = fx_buf[idx_xm];
        float fy_0 = fy_buf[idx];
        float fy_m = fy_buf[idx_ym];

        float div_h_rho = (fx_0 - fx_m) * inv_dx + (fy_0 - fy_m) * inv_dy;
        float fTh_x0 = fx_0 * thm_x_eff[idx];
        float fTh_xm = fx_m * thm_x_eff[idx_xm];
        float fTh_y0 = fy_0 * thm_y_eff[idx];
        float fTh_ym = fy_m * thm_y_eff[idx_ym];
        float div_h_Thm = (fTh_x0 - fTh_xm) * inv_dx + (fTh_y0 - fTh_ym) * inv_dy;

        float fz_old_above = 0.0f;
        float thm_w_above = 0.0f;
        float r_cur = rho_cur[idx];
        float T_cur = Thm_cur[idx];
        float thm_k = T_cur / max(r_cur, 1.0e-8f);
        if (k < K - 1u) {
            float w_up = w_cur[(k + 1u) * M + tid];
            fz_old_above = rho_dw[idx] * w_up;
            uint idx_p = (k + 1u) * M + tid;
            float thm_kp = Thm_cur[idx_p] / max(rho_cur[idx_p], 1.0e-8f);
            float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
            float dz_wu = dz_w_int[k * dz_cols + col_dz];
            float cfl_up = fabs(w_up) * (dt_ac / max(dz_wu, 1.0f));
            float beta_up = min(1.0f, max(0.0f, (cfl_up - 0.15f) * 4.0f));
            thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
        }

        float dz_val = dz_c[k * dz_cols + col_dz];
        float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
        float T_dag = T_cur + dt_ac * (
            -div_h_Thm
            - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
            + tend_Thm_slow[idx]
        );
        rho_nxt[idx] = r_dag;
        Thm_nxt[idx] = T_dag;

        float ap = a_p_s[idx];
        float dp = dp_dThm_s[idx];
        float T_blend = (1.0f - beta) * T_cur + beta * T_dag;
        float p_blend = fma(dp, T_blend - Thm_ref[idx], ap);
        float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load[idx];

        if (k >= 1u) {
            uint um = k - 1u;
            uint idx_m = um * M + tid;
            float dz_w_val = dz_w_int[um * dz_cols + col_dz];
            float nh_imb = (p_blend - p_blend_prev) / dz_w_val + 0.5f * (rtot_blend + rtot_blend_prev) * gravity;
            float rdw_m = rho_dw[idx_m];
            float rtw_m = max(rho_tot_w[idx_m], 1.0e-8f);
            float rhs_m = dt_ac * (
                rdw_m * tend_w_slow[idx_m]
                - (rdw_m / rtw_m) * nh_imb
                - sponge_w[um] * fz_old_below
            );
            float inv_den = inv_den_buf[idx_m];
            d_prev = (um == 0u) ? (rhs_m * inv_den) : ((rhs_m - dl[idx_m] * d_prev) * inv_den);
            w_nxt[(um + 1u) * M + tid] = d_prev;
        }
        p_blend_prev = p_blend;
        rtot_blend_prev = rtot_blend;
        fz_old_below = fz_old_above;
        thm_w_below = thm_w_above;
    }

    w_nxt[tid] = 0.0f;
    w_nxt[K * M + tid] = 0.0f;
    if (accum == 1u) {
        fz_acc[tid] = 0.0f;
        fz_acc[K * M + tid] = 0.0f;
    }

    float dfz_above = 0.0f;
    float thm_w_above = 0.0f;
    for (int m = int(K) - 2; m >= 0; --m) {
        uint um = uint(m);
        uint idx_m = um * M + tid;
        float d_um = w_nxt[(um + 1u) * M + tid];
        float dfz_cur = (m == int(K) - 2) ? d_um : (d_um - c_star_buf[idx_m] * dfz_above);
        float rdw_m = rho_dw[idx_m];
        float fz_old_m = rdw_m * w_cur[(um + 1u) * M + tid];
        float fz_new_m = fz_old_m + dfz_cur;
        w_nxt[(um + 1u) * M + tid] = fz_new_m / max(rdw_m, 1.0e-8f);
        if (accum == 1u) {
            fz_acc[(um + 1u) * M + tid] = (fz_old_m + beta * dfz_cur) * inv_nac;
        } else if (accum == 2u) {
            fz_acc[(um + 1u) * M + tid] += (fz_old_m + beta * dfz_cur) * inv_nac;
        }

        uint k_layer = um + 1u;
        uint idx_l = k_layer * M + tid;
        float thm_w_m = thm_w[idx_m];
        float dz_val = dz_c[k_layer * dz_cols + col_dz];
        rho_nxt[idx_l] = max(rho_nxt[idx_l] - beta * dt_ac * (dfz_above - dfz_cur) / dz_val, 1.0e-8f);
        Thm_nxt[idx_l] = Thm_nxt[idx_l] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) / dz_val;

        dfz_above = dfz_cur;
        thm_w_above = thm_w_m;
    }

    float dz_0 = dz_c[col_dz];
    rho_nxt[tid] = max(rho_nxt[tid] - beta * dt_ac * dfz_above / dz_0, 1.0e-8f);
    Thm_nxt[tid] = Thm_nxt[tid] - beta * dt_ac * (thm_w_above * dfz_above) / dz_0;
}

inline float ws3_face(float qm2, float qm1, float q0, float qp1, float vel) {
    float sgn = (vel > 0.0f) ? 1.0f : ((vel < 0.0f) ? -1.0f : 0.0f);
    return ((-qm2 + 7.0f * qm1 + 7.0f * q0 - qp1)
            + sgn * (qp1 - 3.0f * q0 + 3.0f * qm1 - qm2)) * (1.0f / 12.0f);
}

inline float ws3_cfl_inv(float u_l, float u_r, float v_b, float v_t, float inv_dx, float inv_dy, float dtau) {
    if (dtau <= 0.0f) return 1.0f;
    float u_max = max(max(u_l, -u_l), max(u_r, -u_r));
    float v_max = max(max(v_b, -v_b), max(v_t, -v_t));
    float cfl_h = (u_max * inv_dx + v_max * inv_dy) * (dtau / 0.85f);
    return (cfl_h > 1.0f) ? (1.0f / cfl_h) : 1.0f;
}

kernel void crm_3d_fast_hevi_loop(
    device float* st4_a               [[buffer(0)]],   // [4, nz, M]: rho, Thm, u, v (in/out)
    device float* w_a                 [[buffer(1)]],   // [nz+1, M] (in/out)
    device float* fxy_buf             [[buffer(2)]],   // [2, nz, M]: fx, fy scratch
    device float* prep_c0             [[buffer(3)]],   // [4, nz, M]: [p_blend_scratch, a_p_s, dp_dThm_s, rtot_blend_scratch]
    device const float* prep_c1       [[buffer(4)]],   // [8, nz, M]
    device const float* prep_w        [[buffer(5)]],   // [7, nz-1, M]
    device const float* q_load        [[buffer(6)]],
    device const float* tend_Thm_slow [[buffer(7)]],
    device const float* dz_c          [[buffer(8)]],
    device const float* dz_w_int      [[buffer(9)]],
    device const float* sponge_w      [[buffer(10)]],
    device float* fxy_acc             [[buffer(11)]],  // [2, nz, M]: fx_acc, fy_acc
    device float* fz_acc              [[buffer(12)]],  // [nz+1, M]
    constant ulong4& u_pack           [[buffer(13)]],  // [nz, n_col, (ny<<16)|nx, (dz_cols<<16)|(n_ac<<1)|accum]
    constant float4& f_p0             [[buffer(14)]],  // [dt_ac, beta, gravity, dx]
    constant float4& f_p1             [[buffer(15)]],  // [dy, inv_nac, 0, 0]
    device const float* Thm_ref       [[buffer(16)]],  // stage linearization Thm_s
    uint col [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]])
{
    uint K = uint(u_pack.x);
    uint n_col = uint(u_pack.y);
    uint ny = uint(u_pack.z >> 16u);
    uint nx = uint(u_pack.z & 0xFFFFu);
    uint dz_cols = uint(u_pack.w >> 16u);
    uint n_ac = uint((u_pack.w >> 1u) & 0x7FFFu);
    uint accum = uint(u_pack.w & 1u);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (col >= n_col || K < 2u || K > 64u || stride_c > 64u) return;

    uint kz = ltid / stride_c;
    uint rem = ltid - kz * stride_c;
    if (kz >= 4u) return;
    uint tid = col * stride_c + rem;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col_dz = (dz_cols > 1u) ? col : 0u;

    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint base_col = col * stride_c;
    uint tid_xp = base_col + iy * nx + ix_p1;
    uint tid_yp = base_col + iy_p1 * nx + ix;
    uint tid_xm = base_col + iy * nx + ix_m1;
    uint tid_ym = base_col + iy_m1 * nx + ix;

    uint total = K * M;
    uint n_int_pts = (K - 1u) * M;
    device float* rho_a = st4_a;
    device float* Thm_a = st4_a + total;
    device float* u_a   = st4_a + 2u * total;
    device float* v_a   = st4_a + 3u * total;
    device float* fx_buf = fxy_buf;
    device float* fy_buf = fxy_buf + total;
    device float* fx_acc = fxy_acc;
    device float* fy_acc = fxy_acc + total;

    device float* p_blend_buf       = prep_c0;
    device const float* a_p_s       = prep_c0 + total;
    device const float* dp_dThm_s   = prep_c0 + 2u * total;
    device float* rtot_blend_buf    = prep_c0 + 3u * total;
    device const float* rho_x       = prep_c1;
    device const float* rho_y       = prep_c1 + total;
    device const float* rtot_x_inv  = prep_c1 + 2u * total;
    device const float* rtot_y_inv  = prep_c1 + 3u * total;
    device const float* thm_x_eff   = prep_c1 + 4u * total;
    device const float* thm_y_eff   = prep_c1 + 5u * total;
    device const float* tend_u_slow = prep_c1 + 6u * total;
    device const float* tend_v_slow = prep_c1 + 7u * total;

    device const float* tend_w_slow = prep_w;
    device const float* rho_dw      = prep_w + n_int_pts;
    device const float* rho_tot_w   = prep_w + 2u * n_int_pts;
    device const float* thm_w       = prep_w + 3u * n_int_pts;
    device const float* dl          = prep_w + 4u * n_int_pts;
    device const float* diag        = prep_w + 5u * n_int_pts;
    device const float* du          = prep_w + 6u * n_int_pts;

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float inv_nac = f_p1.y;

    threadgroup float sm_dstar[64u * 64u];

    for (uint ac = 0u; ac < n_ac; ++ac) {
        // Step A (4x k-parallel, 256 threads/block): Horizontal acoustic PGF + u/v + mass flux
        for (uint k = kz; k < K; k += 4u) {
            uint kM = k * M;
            uint idx = kM + tid;
            uint idx_xp = kM + tid_xp;
            uint idx_yp = kM + tid_yp;

            float p_self = fma(dp_dThm_s[idx],    Thm_a[idx]    - Thm_ref[idx],    a_p_s[idx]);
            float p_xp   = fma(dp_dThm_s[idx_xp], Thm_a[idx_xp] - Thm_ref[idx_xp], a_p_s[idx_xp]);
            float p_yp   = fma(dp_dThm_s[idx_yp], Thm_a[idx_yp] - Thm_ref[idx_yp], a_p_s[idx_yp]);

            float pgf_u = -(p_xp - p_self) * inv_dx * rtot_x_inv[idx];
            float pgf_v = -(p_yp - p_self) * inv_dy * rtot_y_inv[idx];

            float u0_v = u_a[idx];
            float v0_v = v_a[idx];
            float u1_v = u0_v + dt_ac * (tend_u_slow[idx] + pgf_u);
            float v1_v = v0_v + dt_ac * (tend_v_slow[idx] + pgf_v);

            float fx_v = rho_x[idx] * (1.10f * u1_v - 0.10f * u0_v);
            float fy_v = rho_y[idx] * (1.10f * v1_v - 0.10f * v0_v);

            u_a[idx] = u1_v;
            v_a[idx] = v1_v;
            fx_buf[idx] = fx_v;
            fy_buf[idx] = fy_v;
            if (accum != 0u) {
                if (ac == 0u) {
                    fx_acc[idx] = fx_v * inv_nac;
                    fy_acc[idx] = fy_v * inv_nac;
                } else {
                    fx_acc[idx] += fx_v * inv_nac;
                    fy_acc[idx] += fy_v * inv_nac;
                }
            }
            // Cache live theta_m in idle sm_dstar for race-free conservative upwind vertical Thm flux in Step B-1
            sm_dstar[k * stride_c + rem] = Thm_a[idx] / max(rho_a[idx], 1.0e-8f);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Step B-1 (4x k-parallel): Explicit horizontal + live upwind vertical-old divergence -> r_dag, T_dag
        for (uint k = kz; k < K; k += 4u) {
            uint kM = k * M;
            uint idx = kM + tid;
            uint idx_xm = kM + tid_xm;
            uint idx_ym = kM + tid_ym;

            float fx_0 = fx_buf[idx];
            float fx_m = fx_buf[idx_xm];
            float fy_0 = fy_buf[idx];
            float fy_m = fy_buf[idx_ym];

            float div_h_rho = (fx_0 - fx_m) * inv_dx + (fy_0 - fy_m) * inv_dy;
            float div_h_Thm =
                (fx_0 * thm_x_eff[idx] - fx_m * thm_x_eff[idx_xm]) * inv_dx
                + (fy_0 * thm_y_eff[idx] - fy_m * thm_y_eff[idx_ym]) * inv_dy;

            float thm_k = sm_dstar[k * stride_c + rem];
            float fz_old_below = 0.0f;
            float thm_w_below = 0.0f;
            if (k > 0u) {
                float w_dn = w_a[idx];
                fz_old_below = rho_dw[(k - 1u) * M + tid] * w_dn;
                float thm_km = sm_dstar[(k - 1u) * stride_c + rem];
                float sgn_dn = (w_dn > 0.0f) ? 1.0f : ((w_dn < 0.0f) ? -1.0f : 0.0f);
                float dz_wd = dz_w_int[(k - 1u) * dz_cols + col_dz];
                float beta_dn = clamp((fabs(w_dn) * (dt_ac / max(dz_wd, 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                thm_w_below = 0.5f * (thm_km + thm_k) - 0.5f * beta_dn * sgn_dn * (thm_k - thm_km);
            }
            float fz_old_above = 0.0f;
            float thm_w_above = 0.0f;
            if (k < K - 1u) {
                float w_up = w_a[(k + 1u) * M + tid];
                fz_old_above = rho_dw[idx] * w_up;
                float thm_kp = sm_dstar[(k + 1u) * stride_c + rem];
                float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                float dz_wu = dz_w_int[k * dz_cols + col_dz];
                float beta_up = clamp((fabs(w_up) * (dt_ac / max(dz_wu, 1.0f)) - 0.15f) * 4.0f, 0.0f, 1.0f);
                thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
            }

            float dz_val = dz_c[k * dz_cols + col_dz];
            float r_cur = rho_a[idx];
            float T_cur = Thm_a[idx];
            float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
            float T_dag = T_cur + dt_ac * (
                -div_h_Thm
                - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                + tend_Thm_slow[idx]
            );
            rho_a[idx] = r_dag;
            Thm_a[idx] = T_dag;

            float T_blend = (1.0f - beta) * T_cur + beta * T_dag;
            p_blend_buf[idx]    = fma(dp_dThm_s[idx], T_blend - Thm_ref[idx], a_p_s[idx]);
            rtot_blend_buf[idx] = ((1.0f - beta) * r_cur + beta * r_dag) * q_load[idx];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Step B-2 (4x k-parallel): Assemble vertical HEVI Helmholtz RHS directly into shared memory
        for (uint um = kz; um < K - 1u; um += 4u) {
            uint idx_m = um * M + tid;
            uint idx_p = (um + 1u) * M + tid;
            float p_prev  = p_blend_buf[idx_m];
            float p_cur   = p_blend_buf[idx_p];
            float rt_prev = rtot_blend_buf[idx_m];
            float rt_cur  = rtot_blend_buf[idx_p];
            float dz_w_val = dz_w_int[um * dz_cols + col_dz];
            float nh_imb = (p_cur - p_prev) / dz_w_val + 0.5f * (rt_cur + rt_prev) * gravity;
            float rdw_m = rho_dw[idx_m];
            float rtw_m = max(rho_tot_w[idx_m], 1.0e-8f);
            float fz_old_m = rdw_m * w_a[idx_p];
            sm_dstar[um * stride_c + rem] = dt_ac * (
                rdw_m * tend_w_slow[idx_m]
                - (rdw_m / rtw_m) * nh_imb
                - sponge_w[um] * fz_old_m
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B-3: Lean register-only Thomas forward + backward sweep in shared memory
        if (kz == 0u) {
            float d_prev = 0.0f;
            for (uint um = 0u; um < K - 1u; ++um) {
                uint idx_m = um * M + tid;
                float rhs_m = sm_dstar[um * stride_c + rem];
                float id = diag[idx_m];
                d_prev = (um == 0u) ? (rhs_m * id) : ((rhs_m - dl[idx_m] * d_prev) * id);
                sm_dstar[um * stride_c + rem] = d_prev;
            }
            float dfz_above = 0.0f;
            for (int m = int(K) - 2; m >= 0; --m) {
                uint um = uint(m);
                uint idx_m = um * M + tid;
                float ds_val = sm_dstar[um * stride_c + rem];
                float dfz_cur = (m == int(K) - 2) ? ds_val : (ds_val - du[idx_m] * dfz_above);
                sm_dstar[um * stride_c + rem] = dfz_cur;
                dfz_above = dfz_cur;
            }
            w_a[tid] = 0.0f;
            w_a[K * M + tid] = 0.0f;
            if (accum != 0u && ac == 0u) {
                fz_acc[tid] = 0.0f;
                fz_acc[K * M + tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B-4 (4x k-parallel): Apply implicit vertical flux increments to (rho, Thm, w, fz_acc)
        for (uint k = kz; k < K; k += 4u) {
            uint idx = k * M + tid;
            float dfz_below = (k > 0u) ? sm_dstar[(k - 1u) * stride_c + rem] : 0.0f;
            float dfz_above = (k < K - 1u) ? sm_dstar[k * stride_c + rem] : 0.0f;
            float thm_w_below = (k > 0u) ? thm_w[(k - 1u) * M + tid] : 0.0f;
            float thm_w_above = (k < K - 1u) ? thm_w[k * M + tid] : 0.0f;
            float dz_val = dz_c[k * dz_cols + col_dz];
            rho_a[idx] = max(rho_a[idx] - beta * dt_ac * (dfz_above - dfz_below) / dz_val, 1.0e-8f);
            Thm_a[idx] = Thm_a[idx] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_below * dfz_below) / dz_val;
            if (k > 0u) {
                uint um = k - 1u;
                uint idx_m = um * M + tid;
                float rdw_m = rho_dw[idx_m];
                float fz_old_m = rdw_m * w_a[idx];
                w_a[idx] = (fz_old_m + dfz_below) / max(rdw_m, 1.0e-8f);
                if (accum != 0u) {
                    float fz_bar = (fz_old_m + beta * dfz_below) * inv_nac;
                    if (ac == 0u) {
                        fz_acc[idx] = fz_bar;
                    } else {
                        fz_acc[idx] += fz_bar;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void crm_copy_state5(
    device const float* rho0 [[buffer(0)]],
    device const float* Thm0 [[buffer(1)]],
    device const float* u0   [[buffer(2)]],
    device const float* v0   [[buffer(3)]],
    device const float* w0   [[buffer(4)]],
    device float* rho_a      [[buffer(5)]],
    device float* Thm_a      [[buffer(6)]],
    device float* u_a        [[buffer(7)]],
    device float* v_a        [[buffer(8)]],
    device float* w_a        [[buffer(9)]],
    constant uint& n_c       [[buffer(10)]],
    constant uint& n_w       [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n_c) {
        rho_a[gid] = rho0[gid];
        Thm_a[gid] = Thm0[gid];
        u_a[gid]   = u0[gid];
        v_a[gid]   = v0[gid];
    }
    if (gid < n_w) {
        w_a[gid] = w0[gid];
    }
}

kernel void crm_stage_hevi_factor(
    device const float* dl      [[buffer(0)]],
    device float* diag_inv      [[buffer(1)]],
    device float* du_cstar      [[buffer(2)]],
    constant uint& n_int        [[buffer(3)]],
    constant uint& M            [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= M || n_int == 0u) return;
    float inv_b0 = 1.0f / diag_inv[tid];
    float c_prev = (n_int > 1u) ? (du_cstar[tid] * inv_b0) : 0.0f;
    diag_inv[tid] = inv_b0;
    du_cstar[tid] = c_prev;
    for (uint um = 1u; um < n_int; ++um) {
        uint idx = um * M + tid;
        float inv_den = 1.0f / (diag_inv[idx] - dl[idx] * c_prev);
        c_prev = (um + 1u < n_int) ? (du_cstar[idx] * inv_den) : 0.0f;
        diag_inv[idx] = inv_den;
        du_cstar[idx] = c_prev;
    }
}

kernel void crm_stage_thermo(
    device const float* rho_s     [[buffer(0)]],
    device const float* Thm_s     [[buffer(1)]],
    device const float* q_load    [[buffer(2)]],
    device float* thm_s           [[buffer(3)]],
    device float* a_p_s           [[buffer(4)]],   // stage pressure p_s
    device float* dp_dThm_s       [[buffer(5)]],
    device float* rho_tot_s       [[buffer(6)]],
    constant uint& total_pts      [[buffer(7)]],
    constant float4& f_p          [[buffer(8)]],   // [p_ref, r_d, gamma_d, 0]
    device float* Thm_ref         [[buffer(9)]],   // stage linearization Thm_s
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total_pts) return;
    float p_ref = f_p.x;
    float r_d = f_p.y;
    float gamma_d = f_p.z;

    float r = rho_s[gid];
    float T = Thm_s[gid];
    thm_s[gid] = T / max(r, 1.0e-8f);
    float arg = max((r_d * T) / p_ref, 1.0e-7f);
    float p = p_ref * pow(arg, gamma_d);
    float dp = gamma_d * p / max(T, 1.0e-6f);
    dp_dThm_s[gid] = dp;
    a_p_s[gid] = p;
    Thm_ref[gid] = T;
    rho_tot_s[gid] = r * q_load[gid];
}

kernel void crm_stage_uv_flux(
    device const float* rho_s      [[buffer(0)]],
    device const float* rho_tot_s  [[buffer(1)]],
    device const float* thm_s      [[buffer(2)]],
    device const float* u_s        [[buffer(3)]],
    device const float* v_s        [[buffer(4)]],
    device const float* w_s        [[buffer(5)]],
    device const float* du_sgs     [[buffer(6)]],
    device const float* dv_sgs     [[buffer(7)]],
    device const float* u_mean     [[buffer(8)]],   // [nz, n_col]
    device const float* v_mean     [[buffer(9)]],   // [nz, n_col]
    device const float* dz_w_int   [[buffer(10)]],  // [nz-1, dz_cols]
    device const float* sponge_c   [[buffer(11)]],  // [nz]
    device const float* f_cor      [[buffer(12)]],  // [n_col] or [1]
    device float* rho_x            [[buffer(13)]],
    device float* rho_y            [[buffer(14)]],
    device float* rtot_x_inv       [[buffer(15)]],
    device float* rtot_y_inv       [[buffer(16)]],
    device float* thm_x_eff        [[buffer(17)]],
    device float* thm_y_eff        [[buffer(18)]],
    device float* tend_u_slow      [[buffer(19)]],
    device float* tend_v_slow      [[buffer(20)]],
    constant ulong4& u_dim         [[buffer(21)]],  // [nz, n_col, ny, nx]
    constant ulong4& u_flg         [[buffer(22)]],  // [dz_cols, has_cor, k_sp0, 0]
    constant float4& f_p           [[buffer(23)]],  // [dx, dy, dtau, ws3_v]
    device const float* dz_c          [[buffer(24)]],  // [nz, dz_cols]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint dz_cols = uint(u_flg.x);
    uint has_cor = uint(u_flg.y);
    uint k_sp0 = uint(u_flg.z);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (gid >= nz * M) return;

    uint k = gid / M;
    uint tid = gid - k * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col_dz = (dz_cols > 1u) ? col : 0u;

    uint ix_m2 = (ix >= 2u) ? (ix - 2u) : ((nx == 1u) ? 0u : (ix + nx - 2u));
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : ((nx == 1u) ? 0u : (ix + 2u - nx));

    uint iy_m2 = (iy >= 2u) ? (iy - 2u) : ((ny == 1u) ? 0u : (iy + ny - 2u));
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : ((ny == 1u) ? 0u : (iy + 2u - ny));

    uint base_k = k * M + col * stride_c;
    uint idx_xm2 = base_k + iy * nx + ix_m2;
    uint idx_xm1 = base_k + iy * nx + ix_m1;
    uint idx_xp1 = base_k + iy * nx + ix_p1;
    uint idx_xp2 = base_k + iy * nx + ix_p2;
    uint idx_ym2 = base_k + iy_m2 * nx + ix;
    uint idx_ym1 = base_k + iy_m1 * nx + ix;
    uint idx_yp1 = base_k + iy_p1 * nx + ix;
    uint idx_yp2 = base_k + iy_p2 * nx + ix;
    uint idx_yp1_xm1 = base_k + iy_p1 * nx + ix_m1;
    uint idx_ym1_xp1 = base_k + iy_m1 * nx + ix_p1;

    float inv_dx = 1.0f / f_p.x;
    float inv_dy = 1.0f / f_p.y;

    rho_x[gid] = 0.5f * (rho_s[gid] + rho_s[idx_xp1]);
    rho_y[gid] = 0.5f * (rho_s[gid] + rho_s[idx_yp1]);
    rtot_x_inv[gid] = 1.0f / max(0.5f * (rho_tot_s[gid] + rho_tot_s[idx_xp1]), 1.0e-8f);
    rtot_y_inv[gid] = 1.0f / max(0.5f * (rho_tot_s[gid] + rho_tot_s[idx_yp1]), 1.0e-8f);

    float th0 = thm_s[gid];
    float th_xm1 = thm_s[idx_xm1];
    float th_xp1 = thm_s[idx_xp1];
    float th_xp2 = thm_s[idx_xp2];
    float th_ym1 = thm_s[idx_ym1];
    float th_yp1 = thm_s[idx_yp1];
    float th_yp2 = thm_s[idx_yp2];

    float u0 = u_s[gid];
    float v0 = v_s[gid];
    float sgn_u = (u0 > 0.0f) ? 1.0f : ((u0 < 0.0f) ? -1.0f : 0.0f);
    float sgn_v = (v0 > 0.0f) ? 1.0f : ((v0 < 0.0f) ? -1.0f : 0.0f);

    thm_x_eff[gid] = (
        (-th_xm1 + 7.0f * th0 + 7.0f * th_xp1 - th_xp2)
        + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * th0 - th_xm1)
    ) / 12.0f;
    thm_y_eff[gid] = (
        (-th_ym1 + 7.0f * th0 + 7.0f * th_yp1 - th_yp2)
        + 0.25f * sgn_v * (th_yp2 - 3.0f * th_yp1 + 3.0f * th0 - th_ym1)
    ) / 12.0f;

    float u_xm2 = u_s[idx_xm2];
    float u_xm1 = u_s[idx_xm1];
    float u_xp1 = u_s[idx_xp1];
    float u_xp2 = u_s[idx_xp2];
    float u_ym2 = u_s[idx_ym2];
    float u_ym1 = u_s[idx_ym1];
    float u_yp1 = u_s[idx_yp1];
    float u_yp2 = u_s[idx_yp2];

    float v_xm2 = v_s[idx_xm2];
    float v_xm1 = v_s[idx_xm1];
    float v_xp1 = v_s[idx_xp1];
    float v_xp2 = v_s[idx_xp2];
    float v_ym2 = v_s[idx_ym2];
    float v_ym1 = v_s[idx_ym1];
    float v_yp1 = v_s[idx_yp1];
    float v_yp2 = v_s[idx_yp2];

    float u_c_left  = 0.5f * (u0 + u_xm1);
    float u_c_right = 0.5f * (u0 + u_xp1);
    float v_u_bot   = 0.5f * (v_ym1 + v_s[idx_ym1_xp1]);
    float v_u_top   = 0.5f * (v0 + v_xp1);

    float u_v_left  = 0.5f * (u_xm1 + u_s[idx_yp1_xm1]);
    float u_v_right = 0.5f * (u0 + u_yp1);
    float v_c_bot   = 0.5f * (v0 + v_ym1);
    float v_c_top   = 0.5f * (v0 + v_yp1);

    float adv_u =
        -(u_c_right * (ws3_face(u_xm1, u0, u_xp1, u_xp2, u_c_right) - u0)
          - u_c_left * (ws3_face(u_xm2, u_xm1, u0, u_xp1, u_c_left) - u0)) * inv_dx
        - (v_u_top * (ws3_face(u_ym1, u0, u_yp1, u_yp2, v_u_top) - u0)
           - v_u_bot * (ws3_face(u_ym2, u_ym1, u0, u_yp1, v_u_bot) - u0)) * inv_dy;

    float adv_v =
        -(u_v_right * (ws3_face(v_xm1, v0, v_xp1, v_xp2, u_v_right) - v0)
          - u_v_left * (ws3_face(v_xm2, v_xm1, v0, v_xp1, u_v_left) - v0)) * inv_dx
        - (v_c_top * (ws3_face(v_ym1, v0, v_yp1, v_yp2, v_c_top) - v0)
           - v_c_bot * (ws3_face(v_ym2, v_ym1, v0, v_yp1, v_c_bot) - v0)) * inv_dy;

    float v_at_u = 0.5f * (v_u_bot + v_u_top);
    float u_at_v = 0.5f * (u_v_left + u_v_right);

    float vadv_u = 0.0f;
    float dzc_k = dz_c[k * dz_cols + col_dz];
    float vadv_v = 0.0f;
    float dtau_v = f_p.z;
    if (f_p.w > 0.5f) {  // third-order Wicker-Skamarock faces (enable_crm_ws3_vertical_momentum)
        if (k < nz - 1u) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            uint kp1 = (k + 1u) * M;
            float w_ux = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy_p1 * nx + ix]);
            uint kp2 = min(k + 2u, nz - 1u) * M;
            uint km1 = ((k > 0u) ? (k - 1u) : 0u) * M;
            bool wide = (k > 0u) && (k + 2u < nz);
            w_ux /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
            w_vy /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
            float u_n = u_s[kp1 + tid];
            float v_n = v_s[kp1 + tid];
            float u_f = wide ? ws3_face(u_s[km1 + tid], u0, u_n, u_s[kp2 + tid], w_ux) : 0.5f * (u0 + u_n);
            float v_f = wide ? ws3_face(v_s[km1 + tid], v0, v_n, v_s[kp2 + tid], w_vy) : 0.5f * (v0 + v_n);
            vadv_u -= w_ux * (u_f - u0) / dzc_k;
            vadv_v -= w_vy * (v_f - v0) / dzc_k;
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            uint km1 = (k - 1u) * M;
            float w_ux = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy_p1 * nx + ix]);
            uint km2 = ((k > 1u) ? (k - 2u) : 0u) * M;
            uint kp1 = min(k + 1u, nz - 1u) * M;
            bool wide = (k > 1u) && (k + 1u < nz);
            w_ux /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
            w_vy /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
            float u_p = u_s[km1 + tid];
            float v_p = v_s[km1 + tid];
            float u_f = wide ? ws3_face(u_s[km2 + tid], u_p, u0, u_s[kp1 + tid], w_ux) : 0.5f * (u_p + u0);
            float v_f = wide ? ws3_face(v_s[km2 + tid], v_p, v0, v_s[kp1 + tid], w_vy) : 0.5f * (v_p + v0);
            vadv_u += w_ux * (u_f - u0) / dzc_k;
            vadv_v += w_vy * (v_f - v0) / dzc_k;
        }
    } else {
        if (k < nz - 1u) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            uint kp1 = (k + 1u) * M;
            float w_ux = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy_p1 * nx + ix]);
            if (w_ux < 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, (-w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_u += (-w_ux / lim) * (u_s[kp1 + tid] - u0) / dzw;
            }
            if (w_vy < 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, (-w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_v += (-w_vy / lim) * (v_s[kp1 + tid] - v0) / dzw;
            }
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            uint km1 = (k - 1u) * M;
            float w_ux = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy_p1 * nx + ix]);
            if (w_ux > 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, w_ux * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_u += (-w_ux / lim) * (u0 - u_s[km1 + tid]) / dzw;
            }
            if (w_vy > 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, w_vy * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_v += (-w_vy / lim) * (v0 - v_s[km1 + tid]) / dzw;
            }
        }
    }

    float fc = (has_cor != 0u) ? f_cor[col] : 0.0f;
    float sp = sponge_c[k];
    float um_k = 0.0f;
    float vm_k = 0.0f;
    if ((has_cor != 0u || sp > 0.0f) && k >= k_sp0) {
        uint sp_idx = (k - k_sp0) * n_col + col;
        um_k = u_mean[sp_idx];
        vm_k = v_mean[sp_idx];
    }
    float damp_u = (sp > 0.0f) ? (sp * (u0 - um_k)) : 0.0f;
    float damp_v = (sp > 0.0f) ? (sp * (v0 - vm_k)) : 0.0f;
    float cor_u = (has_cor != 0u) ? (fc * (v_at_u - vm_k)) : 0.0f;
    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v - um_k)) : 0.0f;

    tend_u_slow[gid] = adv_u + vadv_u + cor_u + du_sgs[gid] - damp_u;
    tend_v_slow[gid] = adv_v + vadv_v + cor_v + dv_sgs[gid] - damp_v;
}

kernel void crm_stage_w_hevi(
    device const float* rho_s      [[buffer(0)]],
    device const float* rho_tot_s  [[buffer(1)]],
    device const float* thm_s      [[buffer(2)]],
    device const float* dp_dThm_s  [[buffer(3)]],
    device const float* q_load     [[buffer(4)]],
    device const float* u_s        [[buffer(5)]],
    device const float* v_s        [[buffer(6)]],
    device const float* w_s        [[buffer(7)]],
    device const float* dw_sgs     [[buffer(8)]],
    device const float* dz_c       [[buffer(9)]],   // [nz, dz_cols]
    device const float* dz_w_int   [[buffer(10)]],  // [nz-1, dz_cols]
    device const float* sponge_w   [[buffer(11)]],  // [nz-1]
    device float* tend_w_slow      [[buffer(12)]],
    device float* rho_dw           [[buffer(13)]],
    device float* rho_tot_w        [[buffer(14)]],
    device float* thm_w            [[buffer(15)]],
    device float* dl               [[buffer(16)]],
    device float* diag             [[buffer(17)]],
    device float* du               [[buffer(18)]],
    constant ulong4& u_dim         [[buffer(19)]],  // [nz, n_col, ny, nx]
    constant uint& dz_cols         [[buffer(20)]],
    constant float4& f_p0          [[buffer(21)]],  // [dt_ac, beta_hevi, gravity, dx]
    constant float4& f_p1          [[buffer(22)]],  // [dy, dtau, 0, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    uint n_int = nz - 1u;
    if (gid >= n_int * M) return;

    uint m = gid / M;
    uint tid = gid - m * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col_dz = (dz_cols > 1u) ? col : 0u;

    uint ix_m2 = (ix >= 2u) ? (ix - 2u) : ((nx == 1u) ? 0u : (ix + nx - 2u));
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : ((nx == 1u) ? 0u : (ix + 2u - nx));
    uint iy_m2 = (iy >= 2u) ? (iy - 2u) : ((ny == 1u) ? 0u : (iy + ny - 2u));
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : ((ny == 1u) ? 0u : (iy + 2u - ny));

    uint tid_xm2 = col * stride_c + iy * nx + ix_m2;
    uint tid_xm1 = col * stride_c + iy * nx + ix_m1;
    uint tid_xp1 = col * stride_c + iy * nx + ix_p1;
    uint tid_xp2 = col * stride_c + iy * nx + ix_p2;
    uint tid_ym2 = col * stride_c + iy_m2 * nx + ix;
    uint tid_ym1 = col * stride_c + iy_m1 * nx + ix;
    uint tid_yp1 = col * stride_c + iy_p1 * nx + ix;
    uint tid_yp2 = col * stride_c + iy_p2 * nx + ix;

    uint idx_m = m * M + tid;
    uint idx_mp1 = (m + 1u) * M + tid;
    uint idx_mp2 = (m + 2u) * M + tid;

    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float dtau_w = f_p1.y;

    float u_w_left  = 0.5f * (u_s[m * M + tid_xm1] + u_s[(m + 1u) * M + tid_xm1]);
    float u_w_right = 0.5f * (u_s[idx_m]           + u_s[idx_mp1]);
    float v_w_bot   = 0.5f * (v_s[m * M + tid_ym1] + v_s[(m + 1u) * M + tid_ym1]);
    float v_w_top   = 0.5f * (v_s[idx_m]           + v_s[idx_mp1]);

    float w_int = w_s[idx_mp1];
    uint wm1_base = (m + 1u) * M;
    float w_xm2 = w_s[wm1_base + tid_xm2];
    float w_xm1 = w_s[wm1_base + tid_xm1];
    float w_xp1 = w_s[wm1_base + tid_xp1];
    float w_xp2 = w_s[wm1_base + tid_xp2];
    float w_ym2 = w_s[wm1_base + tid_ym2];
    float w_ym1 = w_s[wm1_base + tid_ym1];
    float w_yp1 = w_s[wm1_base + tid_yp1];
    float w_yp2 = w_s[wm1_base + tid_yp2];

    float cw_inv = ws3_cfl_inv(u_w_left, u_w_right, v_w_bot, v_w_top, inv_dx, inv_dy, dtau_w);
    float adv_w_h = cw_inv * (
        -(u_w_right * (ws3_face(w_xm1, w_int, w_xp1, w_xp2, u_w_right) - w_int)
          - u_w_left * (ws3_face(w_xm2, w_xm1, w_int, w_xp1, u_w_left) - w_int)) * inv_dx
        - (v_w_top * (ws3_face(w_ym1, w_int, w_yp1, w_yp2, v_w_top) - w_int)
           - v_w_bot * (ws3_face(w_ym2, w_ym1, w_int, w_yp1, v_w_bot) - w_int)) * inv_dy
    );

    float dz_m = dz_c[m * dz_cols + col_dz];
    float dz_mp1 = dz_c[(m + 1u) * dz_cols + col_dz];
    float dz_wm = dz_w_int[m * dz_cols + col_dz];

    float dw_dz_dn = (w_int - w_s[idx_m]) / dz_m;
    float dw_dz_up = (w_s[idx_mp2] - w_int) / dz_mp1;
    float w_pos = max(w_int, 0.0f);
    float w_neg = min(w_int, 0.0f);
    float lim_pos = (dtau_w > 0.0f) ? max(1.0f, w_pos * (dtau_w / 0.50f) / dz_m) : 1.0f;
    float lim_neg = (dtau_w > 0.0f) ? max(1.0f, (-w_neg) * (dtau_w / 0.50f) / dz_mp1) : 1.0f;
    float adv_w_v = -((w_pos / lim_pos) * dw_dz_dn + (w_neg / lim_neg) * dw_dz_up);
    tend_w_slow[gid] = adv_w_h + adv_w_v + dw_sgs[idx_mp1];

    float rdw = 0.5f * (rho_s[idx_m] + rho_s[idx_mp1]);
    float rtw = 0.5f * (rho_tot_s[idx_m] + rho_tot_s[idx_mp1]);
    float thw = 0.5f * (thm_s[idx_m] + thm_s[idx_mp1]);
    rho_dw[gid] = rdw;
    rho_tot_w[gid] = rtw;
    thm_w[gid] = thw;

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);

    float fac_p = bdt2 * (rdw / (rtw * dz_wm));
    float fac_g = bdt2 * (0.5f * gravity * (rdw / rtw));
    float c_dn = dp_dThm_s[idx_m] / dz_m;
    float c_up = dp_dThm_s[idx_mp1] / dz_mp1;
    float q_m = q_load[idx_m];
    float q_mp1 = q_load[idx_mp1];

    diag[gid] = max(
        1.0f + dt_ac * sponge_w[m] + fac_p * thw * (c_up + c_dn) + fac_g * (q_mp1 / dz_mp1 - q_m / dz_m),
        0.5f
    );
    if (m > 0u) {
        float thw_prev = 0.5f * (thm_s[(m - 1u) * M + tid] + thm_s[idx_m]);
        dl[gid] = -fac_p * c_dn * thw_prev + fac_g * (q_m / dz_m);
    } else {
        dl[gid] = 0.0f;
    }
    if (m + 1u < n_int) {
        float thw_next = 0.5f * (thm_s[idx_mp1] + thm_s[idx_mp2]);
        du[gid] = -fac_p * c_up * thw_next - fac_g * (q_mp1 / dz_mp1);
    } else {
        du[gid] = 0.0f;
    }
}

kernel void crm_uv_col_mean_tg(
    device const float* u_s  [[buffer(0)]],
    device const float* v_s  [[buffer(1)]],
    device float* u_mean     [[buffer(2)]],
    device float* v_mean     [[buffer(3)]],
    constant ulong4& u_dim   [[buffer(4)]], // [k_sp0, n_k_sp, n_col, stride_c]
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint k_sp0 = uint(u_dim.x);
    uint n_k_sp = uint(u_dim.y);
    uint n_col = uint(u_dim.z);
    uint stride_c = uint(u_dim.w);
    if (tg_id >= n_k_sp * n_col || lid >= 256u) return;

    uint dk = tg_id / n_col;
    uint col = tg_id - dk * n_col;
    uint k = k_sp0 + dk;
    ulong k_off = (ulong(k) * ulong(n_col) + ulong(col)) * ulong(stride_c);

    float su = 0.0f;
    float sv = 0.0f;
    for (uint loc = lid; loc < stride_c; loc += 256u) {
        ulong idx = k_off + ulong(loc);
        su += u_s[idx];
        sv += v_s[idx];
    }
    threadgroup float sm_u[256];
    threadgroup float sm_v[256];
    sm_u[lid] = su;
    sm_v[lid] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sm_u[lid] += sm_u[lid + s];
            sm_v[lid] += sm_v[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        float inv_sc = 1.0f / float(max(stride_c, 1u));
        u_mean[tg_id] = sm_u[0] * inv_sc;
        v_mean[tg_id] = sm_v[0] * inv_sc;
    }
}

kernel void crm_stage_thermo_pack(
    device const float* rho_s  [[buffer(0)]],
    device const float* Thm_s  [[buffer(1)]],
    device const float* q_load [[buffer(2)]],
    device float* thm_s        [[buffer(3)]],
    device float* a_p_s        [[buffer(4)]],
    device float* rho_tot_s    [[buffer(5)]],
    device float2* th_lin2     [[buffer(6)]], // [dp_dThm_s, Thm_ref]
    device float* prep_scale   [[buffer(7)]], // [2, nz, n_col]: [r_ref, th_ref]
    constant ulong4& u_dim     [[buffer(8)]], // [nz, n_col, stride_c, 0]
    constant float4& f_p       [[buffer(9)]], // [p_ref, r_d, gamma_d, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint stride_c = uint(u_dim.z);
    uint M = n_col * stride_c;
    if (gid >= nz * M) return;
    float p_ref = f_p.x;
    float r_d = f_p.y;
    float gamma_d = f_p.z;

    float r = rho_s[gid];
    float T = Thm_s[gid];
    float thm_v = T / max(r, 1.0e-8f);
    thm_s[gid] = thm_v;
    float arg = max((r_d * T) / p_ref, 1.0e-7f);
    float p = p_ref * pow(arg, gamma_d);
    float dp = gamma_d * p / max(T, 1.0e-6f);
    a_p_s[gid] = p;
    rho_tot_s[gid] = r * q_load[gid];
    th_lin2[gid] = float2(dp, T);
    if ((gid % stride_c) == 0u) {
        uint kc = gid / stride_c;
        prep_scale[kc] = max(r, 1.0e-8f);
        prep_scale[nz * n_col + kc] = max(thm_v, 1.0f);
    }
}

kernel void crm_stage_uv_pack(
    device const float* rho_s         [[buffer(0)]],
    device const float* rho_tot_s     [[buffer(1)]],
    device const float* thm_s         [[buffer(2)]],
    device const float* a_p_s         [[buffer(3)]],
    device const float* q_load        [[buffer(4)]],
    device const float* u_s           [[buffer(5)]],
    device const float* v_s           [[buffer(6)]],
    device const float* w_s           [[buffer(7)]],
    device const float* du_sgs        [[buffer(8)]],
    device const float* dv_sgs        [[buffer(9)]],
    device const float* tend_Thm_slow [[buffer(10)]],
    device const float* u_mean        [[buffer(11)]],
    device const float* v_mean        [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_c      [[buffer(14)]],
    device const float* f_cor         [[buffer(15)]],
    device float2* uv_tot2            [[buffer(16)]], // [tu_slow + base_pgf_u, tv_slow + base_pgf_v]
    device uint2* c_anom_h4           [[buffer(17)]], // pack_h4[(rx-r0)/r0, (ry-r0)/r0, r0*rtot_x_i-1, r0*rtot_y_i-1]
    device uint2* th_slow_h4          [[buffer(18)]], // pack_u2(pack_h2((thx-th0)/th0, (thy-th0)/th0), f32_to_u32(tTh))
    device float* prep_scale          [[buffer(19)]], // [4, nz, n_col]: [r_ref, th_ref, u_ref, v_ref]
    constant ulong4& u_dim            [[buffer(20)]],
    constant ulong4& u_flg            [[buffer(21)]],
    constant float4& f_p              [[buffer(22)]],
    device const float* dz_c          [[buffer(23)]],  // [nz, dz_cols]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint dz_cols = uint(u_flg.x);
    uint has_cor = uint(u_flg.y);
    uint k_sp0 = uint(u_flg.z);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (gid >= nz * M) return;

    uint k = gid / M;
    uint tid = gid - k * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col_dz = (dz_cols > 1u) ? col : 0u;

    uint ix_m2 = (ix >= 2u) ? (ix - 2u) : ((nx == 1u) ? 0u : (ix + nx - 2u));
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : ((nx == 1u) ? 0u : (ix + 2u - nx));

    uint iy_m2 = (iy >= 2u) ? (iy - 2u) : ((ny == 1u) ? 0u : (iy + ny - 2u));
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : ((ny == 1u) ? 0u : (iy + 2u - ny));

    uint base_k = k * M + col * stride_c;
    uint idx_xm2 = base_k + iy * nx + ix_m2;
    uint idx_xm1 = base_k + iy * nx + ix_m1;
    uint idx_xp1 = base_k + iy * nx + ix_p1;
    uint idx_xp2 = base_k + iy * nx + ix_p2;
    uint idx_ym2 = base_k + iy_m2 * nx + ix;
    uint idx_ym1 = base_k + iy_m1 * nx + ix;
    uint idx_yp1 = base_k + iy_p1 * nx + ix;
    uint idx_yp2 = base_k + iy_p2 * nx + ix;
    uint idx_yp1_xm1 = base_k + iy_p1 * nx + ix_m1;
    uint idx_ym1_xp1 = base_k + iy_m1 * nx + ix_p1;

    float inv_dx = 1.0f / f_p.x;
    float inv_dy = 1.0f / f_p.y;

    float rx_v = 0.5f * (rho_s[gid] + rho_s[idx_xp1]);
    float ry_v = 0.5f * (rho_s[gid] + rho_s[idx_yp1]);
    float rtot_x_i = 1.0f / max(0.5f * (rho_tot_s[gid] + rho_tot_s[idx_xp1]), 1.0e-8f);
    float rtot_y_i = 1.0f / max(0.5f * (rho_tot_s[gid] + rho_tot_s[idx_yp1]), 1.0e-8f);

    float th0 = thm_s[gid];
    float th_xm1 = thm_s[idx_xm1];
    float th_xp1 = thm_s[idx_xp1];
    float th_xp2 = thm_s[idx_xp2];
    float th_ym1 = thm_s[idx_ym1];
    float th_yp1 = thm_s[idx_yp1];
    float th_yp2 = thm_s[idx_yp2];

    float u0 = u_s[gid];
    float v0 = v_s[gid];
    float sgn_u = (u0 > 0.0f) ? 1.0f : ((u0 < 0.0f) ? -1.0f : 0.0f);
    float sgn_v = (v0 > 0.0f) ? 1.0f : ((v0 < 0.0f) ? -1.0f : 0.0f);

    float thm_x_v = (
        (-th_xm1 + 7.0f * th0 + 7.0f * th_xp1 - th_xp2)
        + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * th0 - th_xm1)
    ) / 12.0f;
    float thm_y_v = (
        (-th_ym1 + 7.0f * th0 + 7.0f * th_yp1 - th_yp2)
        + 0.25f * sgn_v * (th_yp2 - 3.0f * th_yp1 + 3.0f * th0 - th_ym1)
    ) / 12.0f;

    float u_xm2 = u_s[idx_xm2];
    float u_xm1 = u_s[idx_xm1];
    float u_xp1 = u_s[idx_xp1];
    float u_xp2 = u_s[idx_xp2];
    float u_ym2 = u_s[idx_ym2];
    float u_ym1 = u_s[idx_ym1];
    float u_yp1 = u_s[idx_yp1];
    float u_yp2 = u_s[idx_yp2];

    float v_xm2 = v_s[idx_xm2];
    float v_xm1 = v_s[idx_xm1];
    float v_xp1 = v_s[idx_xp1];
    float v_xp2 = v_s[idx_xp2];
    float v_ym2 = v_s[idx_ym2];
    float v_ym1 = v_s[idx_ym1];
    float v_yp1 = v_s[idx_yp1];
    float v_yp2 = v_s[idx_yp2];

    float u_c_left  = 0.5f * (u0 + u_xm1);
    float u_c_right = 0.5f * (u0 + u_xp1);
    float v_u_bot   = 0.5f * (v_ym1 + v_s[idx_ym1_xp1]);
    float v_u_top   = 0.5f * (v0 + v_xp1);

    float u_v_left  = 0.5f * (u_xm1 + u_s[idx_yp1_xm1]);
    float u_v_right = 0.5f * (u0 + u_yp1);
    float v_c_bot   = 0.5f * (v0 + v_ym1);
    float v_c_top   = 0.5f * (v0 + v_yp1);

    float adv_u =
        -(u_c_right * (ws3_face(u_xm1, u0, u_xp1, u_xp2, u_c_right) - u0)
          - u_c_left * (ws3_face(u_xm2, u_xm1, u0, u_xp1, u_c_left) - u0)) * inv_dx
        - (v_u_top * (ws3_face(u_ym1, u0, u_yp1, u_yp2, v_u_top) - u0)
           - v_u_bot * (ws3_face(u_ym2, u_ym1, u0, u_yp1, v_u_bot) - u0)) * inv_dy;

    float adv_v =
        -(u_v_right * (ws3_face(v_xm1, v0, v_xp1, v_xp2, u_v_right) - v0)
          - u_v_left * (ws3_face(v_xm2, v_xm1, v0, v_xp1, u_v_left) - v0)) * inv_dx
        - (v_c_top * (ws3_face(v_ym1, v0, v_yp1, v_yp2, v_c_top) - v0)
           - v_c_bot * (ws3_face(v_ym2, v_ym1, v0, v_yp1, v_c_bot) - v0)) * inv_dy;

    float v_at_u = 0.5f * (v_u_bot + v_u_top);
    float u_at_v = 0.5f * (u_v_left + u_v_right);

    float vadv_u = 0.0f;
    float dzc_k = dz_c[k * dz_cols + col_dz];
    float vadv_v = 0.0f;
    float dtau_v = f_p.z;
    if (f_p.w > 0.5f) {  // third-order Wicker-Skamarock faces (enable_crm_ws3_vertical_momentum)
        if (k < nz - 1u) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            uint kp1 = (k + 1u) * M;
            float w_ux = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy_p1 * nx + ix]);
            uint kp2 = min(k + 2u, nz - 1u) * M;
            uint km1 = ((k > 0u) ? (k - 1u) : 0u) * M;
            bool wide = (k > 0u) && (k + 2u < nz);
            w_ux /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
            w_vy /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
            float u_n = u_s[kp1 + tid];
            float v_n = v_s[kp1 + tid];
            float u_f = wide ? ws3_face(u_s[km1 + tid], u0, u_n, u_s[kp2 + tid], w_ux) : 0.5f * (u0 + u_n);
            float v_f = wide ? ws3_face(v_s[km1 + tid], v0, v_n, v_s[kp2 + tid], w_vy) : 0.5f * (v0 + v_n);
            vadv_u -= w_ux * (u_f - u0) / dzc_k;
            vadv_v -= w_vy * (v_f - v0) / dzc_k;
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            uint km1 = (k - 1u) * M;
            float w_ux = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy_p1 * nx + ix]);
            uint km2 = ((k > 1u) ? (k - 2u) : 0u) * M;
            uint kp1 = min(k + 1u, nz - 1u) * M;
            bool wide = (k > 1u) && (k + 1u < nz);
            w_ux /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
            w_vy /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
            float u_p = u_s[km1 + tid];
            float v_p = v_s[km1 + tid];
            float u_f = wide ? ws3_face(u_s[km2 + tid], u_p, u0, u_s[kp1 + tid], w_ux) : 0.5f * (u_p + u0);
            float v_f = wide ? ws3_face(v_s[km2 + tid], v_p, v0, v_s[kp1 + tid], w_vy) : 0.5f * (v_p + v0);
            vadv_u += w_ux * (u_f - u0) / dzc_k;
            vadv_v += w_vy * (v_f - v0) / dzc_k;
        }
    } else {
        if (k < nz - 1u) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            uint kp1 = (k + 1u) * M;
            float w_ux = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + col * stride_c + iy_p1 * nx + ix]);
            if (w_ux < 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, (-w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_u += (-w_ux / lim) * (u_s[kp1 + tid] - u0) / dzw;
            }
            if (w_vy < 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, (-w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_v += (-w_vy / lim) * (v_s[kp1 + tid] - v0) / dzw;
            }
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            uint km1 = (k - 1u) * M;
            float w_ux = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy * nx + ix_p1]);
            float w_vy = 0.5f * (w_s[k * M + tid] + w_s[k * M + col * stride_c + iy_p1 * nx + ix]);
            if (w_ux > 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, w_ux * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_u += (-w_ux / lim) * (u0 - u_s[km1 + tid]) / dzw;
            }
            if (w_vy > 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, w_vy * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_v += (-w_vy / lim) * (v0 - v_s[km1 + tid]) / dzw;
            }
        }
    }

    float fc = (has_cor != 0u) ? f_cor[col] : 0.0f;
    float sp = sponge_c[k];
    float um_k = 0.0f;
    float vm_k = 0.0f;
    if ((has_cor != 0u || sp > 0.0f) && k >= k_sp0) {
        uint sp_idx = (k - k_sp0) * n_col + col;
        um_k = u_mean[sp_idx];
        vm_k = v_mean[sp_idx];
    }
    float damp_u = (sp > 0.0f) ? (sp * (u0 - um_k)) : 0.0f;
    float damp_v = (sp > 0.0f) ? (sp * (v0 - vm_k)) : 0.0f;
    float cor_u = (has_cor != 0u) ? (fc * (v_at_u - vm_k)) : 0.0f;
    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v - um_k)) : 0.0f;

    float tu_slow = adv_u + vadv_u + cor_u + du_sgs[gid] - damp_u;
    float tv_slow = adv_v + vadv_v + cor_v + dv_sgs[gid] - damp_v;
    float p_self = a_p_s[gid];
    float inv_dx_r = inv_dx * rtot_x_i;
    float inv_dy_r = inv_dy * rtot_y_i;
    float base_pgf_u = -(a_p_s[idx_xp1] - p_self) * inv_dx_r;
    float base_pgf_v = -(a_p_s[idx_yp1] - p_self) * inv_dy_r;

    float r_ref = prep_scale[k * n_col + col];
    float th_ref = prep_scale[(nz + k) * n_col + col];
    if (rem == 0u) {
        prep_scale[(2u * nz + k) * n_col + col] = (k >= k_sp0) ? u_mean[(k - k_sp0) * n_col + col] : u0;
        prep_scale[(3u * nz + k) * n_col + col] = (k >= k_sp0) ? v_mean[(k - k_sp0) * n_col + col] : v0;
    }
    uv_tot2[gid] = float2(tu_slow + base_pgf_u, tv_slow + base_pgf_v);
    c_anom_h4[gid] = pack_h4(
        (rx_v - r_ref) / r_ref,
        (ry_v - r_ref) / r_ref,
        r_ref * rtot_x_i - 1.0f,
        r_ref * rtot_y_i - 1.0f
    );
    th_slow_h4[gid] = pack_u2(
        pack_h2((thm_x_v - th_ref) / th_ref, (thm_y_v - th_ref) / th_ref),
        f32_to_u32(tend_Thm_slow[gid])
    );
}

kernel void crm_stage_w_hevi_pack(
    device const float* rho_s       [[buffer(0)]],
    device const float* rho_tot_s   [[buffer(1)]],
    device const float* thm_s       [[buffer(2)]],
    device const float* a_p_s       [[buffer(3)]],
    device const float2* th_lin2    [[buffer(4)]], // [dp_dThm_s, Thm_ref]
    device const float* q_load      [[buffer(5)]],
    device const float* u_s         [[buffer(6)]],
    device const float* v_s         [[buffer(7)]],
    device const float* w_s         [[buffer(8)]],
    device const float* dw_sgs      [[buffer(9)]],
    device const float* dz_c        [[buffer(10)]],
    device const float* dz_w_int    [[buffer(11)]],
    device const float* sponge_w    [[buffer(12)]],
    device float4* hevi_w_f4        [[buffer(13)]], // [rhs_base, dl, du, diag]
    device uint2* hevi_w_h4         [[buffer(14)]], // pack_u2(pack_h2((rdw-rw0)/rw0, (thw-thw0)/thw0), f32_to_u32(rdw/rtw))
    device const float* prep_scale  [[buffer(15)]], // [2, nz, n_col]
    constant ulong4& u_dim          [[buffer(16)]],
    constant uint& dz_cols          [[buffer(17)]],
    constant float4& f_p0           [[buffer(18)]],
    constant float4& f_p1           [[buffer(19)]],
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    uint n_int = nz - 1u;
    if (gid >= n_int * M) return;

    uint m = gid / M;
    uint tid = gid - m * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint col_dz = (dz_cols > 1u) ? col : 0u;

    uint ix_m2 = (ix >= 2u) ? (ix - 2u) : ((nx == 1u) ? 0u : (ix + nx - 2u));
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint ix_p2 = (ix + 2u < nx) ? (ix + 2u) : ((nx == 1u) ? 0u : (ix + 2u - nx));
    uint iy_m2 = (iy >= 2u) ? (iy - 2u) : ((ny == 1u) ? 0u : (iy + ny - 2u));
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint iy_p2 = (iy + 2u < ny) ? (iy + 2u) : ((ny == 1u) ? 0u : (iy + 2u - ny));

    uint tid_xm2 = col * stride_c + iy * nx + ix_m2;
    uint tid_xm1 = col * stride_c + iy * nx + ix_m1;
    uint tid_xp1 = col * stride_c + iy * nx + ix_p1;
    uint tid_xp2 = col * stride_c + iy * nx + ix_p2;
    uint tid_ym2 = col * stride_c + iy_m2 * nx + ix;
    uint tid_ym1 = col * stride_c + iy_m1 * nx + ix;
    uint tid_yp1 = col * stride_c + iy_p1 * nx + ix;
    uint tid_yp2 = col * stride_c + iy_p2 * nx + ix;

    uint idx_m = m * M + tid;
    uint idx_mp1 = (m + 1u) * M + tid;
    uint idx_mp2 = (m + 2u) * M + tid;

    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float dtau_w = f_p1.y;

    float u_w_left  = 0.5f * (u_s[m * M + tid_xm1] + u_s[(m + 1u) * M + tid_xm1]);
    float u_w_right = 0.5f * (u_s[idx_m]           + u_s[idx_mp1]);
    float v_w_bot   = 0.5f * (v_s[m * M + tid_ym1] + v_s[(m + 1u) * M + tid_ym1]);
    float v_w_top   = 0.5f * (v_s[idx_m]           + v_s[idx_mp1]);

    float w_int = w_s[idx_mp1];
    uint wm1_base = (m + 1u) * M;
    float w_xm2 = w_s[wm1_base + tid_xm2];
    float w_xm1 = w_s[wm1_base + tid_xm1];
    float w_xp1 = w_s[wm1_base + tid_xp1];
    float w_xp2 = w_s[wm1_base + tid_xp2];
    float w_ym2 = w_s[wm1_base + tid_ym2];
    float w_ym1 = w_s[wm1_base + tid_ym1];
    float w_yp1 = w_s[wm1_base + tid_yp1];
    float w_yp2 = w_s[wm1_base + tid_yp2];

    float cw_inv = ws3_cfl_inv(u_w_left, u_w_right, v_w_bot, v_w_top, inv_dx, inv_dy, dtau_w);
    float adv_w_h = cw_inv * (
        -(u_w_right * (ws3_face(w_xm1, w_int, w_xp1, w_xp2, u_w_right) - w_int)
          - u_w_left * (ws3_face(w_xm2, w_xm1, w_int, w_xp1, u_w_left) - w_int)) * inv_dx
        - (v_w_top * (ws3_face(w_ym1, w_int, w_yp1, w_yp2, v_w_top) - w_int)
           - v_w_bot * (ws3_face(w_ym2, w_ym1, w_int, w_yp1, v_w_bot) - w_int)) * inv_dy
    );

    float dz_m = dz_c[m * dz_cols + col_dz];
    float dz_mp1 = dz_c[(m + 1u) * dz_cols + col_dz];
    float dz_wm = dz_w_int[m * dz_cols + col_dz];

    float dw_dz_dn = (w_int - w_s[idx_m]) / dz_m;
    float dw_dz_up = (w_s[idx_mp2] - w_int) / dz_mp1;
    float w_pos = max(w_int, 0.0f);
    float w_neg = min(w_int, 0.0f);
    float lim_pos = (dtau_w > 0.0f) ? max(1.0f, w_pos * (dtau_w / 0.50f) / dz_m) : 1.0f;
    float lim_neg = (dtau_w > 0.0f) ? max(1.0f, (-w_neg) * (dtau_w / 0.50f) / dz_mp1) : 1.0f;
    float adv_w_v = -((w_pos / lim_pos) * dw_dz_dn + (w_neg / lim_neg) * dw_dz_up);
    float tw_s = adv_w_h + adv_w_v + dw_sgs[idx_mp1];

    float rdw = 0.5f * (rho_s[idx_m] + rho_s[idx_mp1]);
    float rtw = max(0.5f * (rho_tot_s[idx_m] + rho_tot_s[idx_mp1]), 1.0e-8f);
    float thw = 0.5f * (thm_s[idx_m] + thm_s[idx_mp1]);

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);

    float c_p = (rdw / rtw) / dz_wm;
    float c_g = 0.5f * gravity * (rdw / rtw);
    float base_imb = (a_p_s[idx_mp1] - a_p_s[idx_m]) / dz_wm;
    float rhs_base = dt_ac * (rdw * tw_s - (rdw / rtw) * base_imb);

    float fac_p = bdt2 * c_p;
    float fac_g = bdt2 * c_g;
    float c_dn = th_lin2[idx_m].x / dz_m;
    float c_up = th_lin2[idx_mp1].x / dz_mp1;
    float q_m = q_load[idx_m];
    float q_mp1 = q_load[idx_mp1];

    float diag_v = max(
        1.0f + dt_ac * sponge_w[m] + fac_p * thw * (c_up + c_dn) + fac_g * (q_mp1 / dz_mp1 - q_m / dz_m),
        0.5f
    );
    float dl_v = 0.0f;
    if (m > 0u) {
        float thw_prev = 0.5f * (thm_s[(m - 1u) * M + tid] + thm_s[idx_m]);
        dl_v = -fac_p * c_dn * thw_prev + fac_g * (q_m / dz_m);
    }
    float du_v = 0.0f;
    if (m + 1u < n_int) {
        float thw_next = 0.5f * (thm_s[idx_mp1] + thm_s[idx_mp2]);
        du_v = -fac_p * c_up * thw_next - fac_g * (q_mp1 / dz_mp1);
    }
    float rw_ref = 0.5f * (prep_scale[m * n_col + col] + prep_scale[(m + 1u) * n_col + col]);
    float thw_ref = 0.5f * (prep_scale[(nz + m) * n_col + col] + prep_scale[(nz + m + 1u) * n_col + col]);
    hevi_w_f4[gid] = float4(rhs_base, dl_v, du_v, diag_v);
    hevi_w_h4[gid] = pack_u2(
        pack_h2((rdw - rw_ref) / rw_ref, (thw - thw_ref) / thw_ref),
        f32_to_u32(rdw / rtw)
    );
}

kernel void crm_stage_hevi_factor_pack(
    device float4* hevi_w_f4 [[buffer(0)]], // in/out: [rhs_base, dl, du, diag] -> [rhs_base, -dl*inv_den, -c_star, inv_den]
    constant uint& n_int     [[buffer(1)]],
    constant uint& M         [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= M || n_int == 0u) return;
    float4 h0 = hevi_w_f4[tid];
    float inv_b0 = 1.0f / h0.w;
    float c_prev = (n_int > 1u) ? (h0.z * inv_b0) : 0.0f;
    hevi_w_f4[tid] = float4(h0.x, 0.0f, -c_prev, inv_b0);
    for (uint um = 1u; um < n_int; ++um) {
        uint idx = um * M + tid;
        float4 hm = hevi_w_f4[idx];
        float inv_den = 1.0f / (hm.w - hm.y * c_prev);
        c_prev = (um + 1u < n_int) ? (hm.z * inv_den) : 0.0f;
        hevi_w_f4[idx] = float4(hm.x, -hm.y * inv_den, -c_prev, inv_den);
    }
}

kernel void crm_stage_hevi_factor_pack_tz8(
    device float4* hevi_w_f4 [[buffer(0)]], // in/out: [rhs_base, dl, du, diag] -> [rhs_base, -dl*inv_den, -c_star, inv_den]
    constant uint& n_int     [[buffer(1)]],
    constant uint& M         [[buffer(2)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (n_int == 0u || n_int > 64u) return;
    uint lx = ltid & 31u;
    uint lz = ltid >> 5u;
    uint col_id = tg_id * 32u + lx;
    bool active = (col_id < M);

    uint S = (n_int + 7u) >> 3u;
    uint k0 = lz * S;
    uint k1 = min(n_int, k0 + S);

    float4 hm[8];
    float t00 = 1.0f;
    float t01 = 0.0f;
    float t10 = 0.0f;
    float t11 = 1.0f;
    if (active) {
        AOBA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {
            uint um = k0 + s;
            if (um < k1) {
                float4 h = hevi_w_f4[um * M + col_id];
                hm[s] = h;
                float inv_b = 1.0f / h.w;
                float u_n = (um + 1u < n_int) ? (h.z * inv_b) : 0.0f;
                float l_n = (um > 0u) ? (-h.y * inv_b) : 0.0f;
                float nt00 = u_n * t10;
                float nt01 = u_n * t11;
                float nt10 = fma(l_n, t00, t10);
                float nt11 = fma(l_n, t01, t11);
                float sc = 1.0f / max(max(fabs(nt00), fabs(nt01)), max(max(fabs(nt10), fabs(nt11)), 1.0e-20f));
                t00 = nt00 * sc;
                t01 = nt01 * sc;
                t10 = nt10 * sc;
                t11 = nt11 * sc;
            }
        }
    }

    threadgroup float4 sm_m[256];
    sm_m[ltid] = float4(t00, t01, t10, t11);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active || k0 >= n_int) return;

    float c_prev = 0.0f;
    for (uint p = 0u; p < lz; ++p) {
        float4 m4 = sm_m[p * 32u + lx];
        c_prev = fma(m4.x, c_prev, m4.y) / fma(m4.z, c_prev, m4.w);
    }

    AOBA_UNROLL
    for (uint s = 0u; s < 8u; ++s) {
        uint um = k0 + s;
        if (um < k1) {
            float4 h = hm[s];
            float dl_v = (um > 0u) ? h.y : 0.0f;
            float inv_den = 1.0f / (h.w - dl_v * c_prev);
            c_prev = (um + 1u < n_int) ? (h.z * inv_den) : 0.0f;
            hevi_w_f4[um * M + col_id] = float4(h.x, -dl_v * inv_den, -c_prev, inv_den);
        }
    }
}

kernel void crm_uv_col_mean_chunk(
    device const float* u_s  [[buffer(0)]],
    device const float* v_s  [[buffer(1)]],
    device float* u_mean     [[buffer(2)]],
    device float* v_mean     [[buffer(3)]],
    constant ulong4& u_dim   [[buffer(4)]], // [k_sp0, n_k_sp, n_col, stride_c]
    constant ulong4& u_chunk [[buffer(5)]], // [col_0, cur_b, 0, 0]
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint k_sp0 = uint(u_dim.x);
    uint n_k_sp = uint(u_dim.y);
    uint n_col = uint(u_dim.z);
    uint stride_c = uint(u_dim.w);
    uint col_0 = (u_chunk.y > 0ul) ? uint(u_chunk.x) : 0u;
    uint b_col = (u_chunk.y > 0ul) ? uint(u_chunk.y) : n_col;
    if (tg_id >= n_k_sp * b_col || lid >= 256u) return;

    uint dk = tg_id / b_col;
    uint col_loc = tg_id - dk * b_col;
    uint col = col_0 + col_loc;
    if (col >= n_col) return;
    uint k = k_sp0 + dk;
    ulong k_off = (ulong(k) * ulong(n_col) + ulong(col)) * ulong(stride_c);

    float su = 0.0f;
    float sv = 0.0f;
    for (uint loc = lid; loc < stride_c; loc += 256u) {
        ulong idx = k_off + ulong(loc);
        su += u_s[idx];
        sv += v_s[idx];
    }
    threadgroup float sm_u[256];
    threadgroup float sm_v[256];
    sm_u[lid] = su;
    sm_v[lid] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            sm_u[lid] += sm_u[lid + s];
            sm_v[lid] += sm_v[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        float inv_sc = 1.0f / float(max(stride_c, 1u));
        uint out_idx = dk * n_col + col;
        u_mean[out_idx] = sm_u[0] * inv_sc;
        v_mean[out_idx] = sm_v[0] * inv_sc;
    }
}

kernel void crm_stage_thermo_chunk(
    device const float* rho_s  [[buffer(0)]],
    device const float* Thm_s  [[buffer(1)]],
    device const float* q_load [[buffer(2)]],
    device float* thm_s        [[buffer(3)]],
    device float* a_p_s        [[buffer(4)]],
    device float* rho_tot_s    [[buffer(5)]],
    device float2* th_lin2     [[buffer(6)]],
    device float* prep_scale   [[buffer(7)]], // [2, nz, n_col]
    constant ulong4& u_dim     [[buffer(8)]], // [nz, n_col, stride_c, col_0]
    constant uint& cur_b       [[buffer(9)]],
    constant float4& f_p       [[buffer(10)]], // [p_ref, r_d, gamma_d, 0]
    uint gid [[thread_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint stride_c = uint(u_dim.z);
    uint col_0 = (cur_b > 0u) ? uint(u_dim.w) : 0u;
    uint b_col = (cur_b > 0u) ? cur_b : n_col;
    uint M_s = b_col * stride_c;
    uint gid_u = uint(gid);
    if (gid_u >= nz * M_s) return;

    uint k = gid_u / M_s;
    uint tid_s = gid_u - k * M_s;
    uint f_idx = (k * n_col + col_0) * stride_c + tid_s;

    float p_ref = f_p.x;
    float r_d = f_p.y;
    float gamma_d = f_p.z;

    float r = rho_s[f_idx];
    float T = Thm_s[f_idx];
    float thm_v = T / max(r, 1.0e-8f);
    thm_s[gid_u] = thm_v;
    float arg = max((r_d * T) / p_ref, 1.0e-7f);
    float p = p_ref * pow(arg, gamma_d);
    float dp = gamma_d * p / max(T, 1.0e-6f);
    a_p_s[gid_u] = p;
    rho_tot_s[gid_u] = r * q_load[f_idx];
    th_lin2[gid_u] = float2(dp, T);
    if ((tid_s % stride_c) == 0u) {
        uint col = col_0 + tid_s / stride_c;
        uint kc = k * n_col + col;
        prep_scale[kc] = max(r, 1.0e-8f);
        prep_scale[nz * n_col + kc] = max(thm_v, 1.0f);
    }
}

kernel void crm_stage_uv_tile16x8(
    device const float* rho_s         [[buffer(0)]],
    device const float* rho_tot_s     [[buffer(1)]],
    device const float* thm_s         [[buffer(2)]],
    device const float* a_p_s         [[buffer(3)]],
    device const float* q_load        [[buffer(4)]],
    device const float* u_s           [[buffer(5)]],
    device const float* v_s           [[buffer(6)]],
    device const float* w_s           [[buffer(7)]],
    device const float* du_sgs        [[buffer(8)]],
    device const float* dv_sgs        [[buffer(9)]],
    device const float* tend_Thm_slow [[buffer(10)]],
    device const float* u_mean        [[buffer(11)]],
    device const float* v_mean        [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_c      [[buffer(14)]],
    device const float* f_cor         [[buffer(15)]],
    device float2* uv_tot2            [[buffer(16)]],
    device uint2* c_anom_h4           [[buffer(17)]],
    device uint2* th_slow_h4          [[buffer(18)]],
    device float* prep_scale          [[buffer(19)]], // [4, nz, n_col]
    constant ulong4& u_dim            [[buffer(20)]], // [nz, n_col, ny, nx]
    constant ulong4& u_flg            [[buffer(21)]], // [dz_cols, has_cor, k_sp0, (col_0<<16)|cur_b]
    constant float4& f_p              [[buffer(22)]], // [dx, dy, dtau, ws3_v]
    device const float* dz_c          [[buffer(23)]],  // [nz, dz_cols]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint dz_cols = uint(u_flg.x);
    uint has_cor = uint(u_flg.y);
    uint k_sp0 = uint(u_flg.z);
    ulong cb_pack = u_flg.w;
    uint b_col = uint(cb_pack & 0xFFFFul);
    uint col_0 = (b_col > 0u) ? uint(cb_pack >> 16ul) : 0u;
    if (b_col == 0u) b_col = n_col;
    if (nx < 2u || ny < 2u) return;

    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    uint M_s = b_col * stride_c;
    uint tiles_x = (nx + 15u) >> 4u;
    uint tiles_y = (ny + 7u) >> 3u;
    uint tiles_per_col = tiles_x * tiles_y;
    uint col_t = tg_id / tiles_per_col;
    uint k = col_t / b_col;
    uint col_loc = col_t - k * b_col;
    uint col = col_0 + col_loc;
    if (k >= nz || col >= n_col) return;

    uint t_rem = tg_id - col_t * tiles_per_col;
    uint ty = t_rem / tiles_x;
    uint tx = t_rem - ty * tiles_x;
    uint tx0 = tx * 16u;
    uint ty0 = ty * 8u;
    uint k_base_f = k * M + col * stride_c;
    uint k_base_s = k * M_s + col_loc * stride_c;

    threadgroup float sm_u[240];
    threadgroup float sm_v[240];
    threadgroup float sm_th[240];
    threadgroup float sm_r[240];
    threadgroup float sm_rt[240];
    threadgroup float sm_ap[240];

    int nx_i = int(nx);
    int ny_i = int(ny);
    for (uint i = ltid; i < 240u; i += 128u) {
        uint hy = i / 20u;
        uint hx = i - hy * 20u;
        int gx_r = (int(tx0) + int(hx) - 2) % nx_i;
        int gy_r = (int(ty0) + int(hy) - 2) % ny_i;
        uint gx = uint((gx_r < 0) ? (gx_r + nx_i) : gx_r);
        uint gy = uint((gy_r < 0) ? (gy_r + ny_i) : gy_r);
        uint loc_xy = gy * nx + gx;
        uint f_i = k_base_f + loc_xy;
        uint s_i = k_base_s + loc_xy;
        sm_u[i] = u_s[f_i];
        sm_v[i] = v_s[f_i];
        sm_r[i] = rho_s[f_i];
        sm_th[i] = thm_s[s_i];
        sm_rt[i] = rho_tot_s[s_i];
        sm_ap[i] = a_p_s[s_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = ltid & 15u;
    uint ly = ltid >> 4u;
    uint ix = tx0 + lx;
    uint iy = ty0 + ly;
    if (ix >= nx || iy >= ny) return;

    uint tid = col * stride_c + iy * nx + ix;
    uint gid_f = k * M + tid;
    uint gid_s = k_base_s + iy * nx + ix;
    uint sc = (ly + 2u) * 20u + (lx + 2u);
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    float inv_dx = 1.0f / f_p.x;
    float inv_dy = 1.0f / f_p.y;

    float rx_v = 0.5f * (sm_r[sc] + sm_r[sc + 1u]);
    float ry_v = 0.5f * (sm_r[sc] + sm_r[sc + 20u]);
    float rtot_x_i = 1.0f / max(0.5f * (sm_rt[sc] + sm_rt[sc + 1u]), 1.0e-8f);
    float rtot_y_i = 1.0f / max(0.5f * (sm_rt[sc] + sm_rt[sc + 20u]), 1.0e-8f);

    float th0 = sm_th[sc];
    float th_xm1 = sm_th[sc - 1u];
    float th_xp1 = sm_th[sc + 1u];
    float th_xp2 = sm_th[sc + 2u];
    float th_ym1 = sm_th[sc - 20u];
    float th_yp1 = sm_th[sc + 20u];
    float th_yp2 = sm_th[sc + 40u];

    float u0 = sm_u[sc];
    float v0 = sm_v[sc];
    float sgn_u = (u0 > 0.0f) ? 1.0f : ((u0 < 0.0f) ? -1.0f : 0.0f);
    float sgn_v = (v0 > 0.0f) ? 1.0f : ((v0 < 0.0f) ? -1.0f : 0.0f);

    float thm_x_v = (
        (-th_xm1 + 7.0f * th0 + 7.0f * th_xp1 - th_xp2)
        + 0.25f * sgn_u * (th_xp2 - 3.0f * th_xp1 + 3.0f * th0 - th_xm1)
    ) / 12.0f;
    float thm_y_v = (
        (-th_ym1 + 7.0f * th0 + 7.0f * th_yp1 - th_yp2)
        + 0.25f * sgn_v * (th_yp2 - 3.0f * th_yp1 + 3.0f * th0 - th_ym1)
    ) / 12.0f;

    float u_xm2 = sm_u[sc - 2u];
    float u_xm1 = sm_u[sc - 1u];
    float u_xp1 = sm_u[sc + 1u];
    float u_xp2 = sm_u[sc + 2u];
    float u_ym2 = sm_u[sc - 40u];
    float u_ym1 = sm_u[sc - 20u];
    float u_yp1 = sm_u[sc + 20u];
    float u_yp2 = sm_u[sc + 40u];

    float v_xm2 = sm_v[sc - 2u];
    float v_xm1 = sm_v[sc - 1u];
    float v_xp1 = sm_v[sc + 1u];
    float v_xp2 = sm_v[sc + 2u];
    float v_ym2 = sm_v[sc - 40u];
    float v_ym1 = sm_v[sc - 20u];
    float v_yp1 = sm_v[sc + 20u];
    float v_yp2 = sm_v[sc + 40u];

    float u_c_left  = 0.5f * (u0 + u_xm1);
    float u_c_right = 0.5f * (u0 + u_xp1);
    float v_u_bot   = 0.5f * (v_ym1 + sm_v[sc - 19u]);
    float v_u_top   = 0.5f * (v0 + v_xp1);

    float dtau_v = f_p.z;
    float u_v_left  = 0.5f * (u_xm1 + sm_u[sc + 19u]);
    float u_v_right = 0.5f * (u0 + u_yp1);
    float v_c_bot   = 0.5f * (v0 + v_ym1);
    float v_c_top   = 0.5f * (v0 + v_yp1);

    float cu_inv = ws3_cfl_inv(u_c_left, u_c_right, v_u_bot, v_u_top, inv_dx, inv_dy, dtau_v);
    float cv_inv = ws3_cfl_inv(u_v_left, u_v_right, v_c_bot, v_c_top, inv_dx, inv_dy, dtau_v);
    float adv_u = cu_inv * (
        -(u_c_right * (ws3_face(u_xm1, u0, u_xp1, u_xp2, u_c_right) - u0)
          - u_c_left * (ws3_face(u_xm2, u_xm1, u0, u_xp1, u_c_left) - u0)) * inv_dx
        - (v_u_top * (ws3_face(u_ym1, u0, u_yp1, u_yp2, v_u_top) - u0)
           - v_u_bot * (ws3_face(u_ym2, u_ym1, u0, u_yp1, v_u_bot) - u0)) * inv_dy
    );

    float adv_v = cv_inv * (
        -(u_v_right * (ws3_face(v_xm1, v0, v_xp1, v_xp2, u_v_right) - v0)
          - u_v_left * (ws3_face(v_xm2, v_xm1, v0, v_xp1, u_v_left) - v0)) * inv_dx
        - (v_c_top * (ws3_face(v_ym1, v0, v_yp1, v_yp2, v_c_top) - v0)
           - v_c_bot * (ws3_face(v_ym2, v_ym1, v0, v_yp1, v_c_bot) - v0)) * inv_dy
    );

    float v_at_u = 0.5f * (v_u_bot + v_u_top);
    float u_at_v = 0.5f * (u_v_left + u_v_right);

    uint ix_p1 = (ix + 1u < nx) ? (ix + 1u) : 0u;
    uint iy_p1 = (iy + 1u < ny) ? (iy + 1u) : 0u;
    uint tid_xp1 = col * stride_c + iy * nx + ix_p1;
    uint tid_yp1 = col * stride_c + iy_p1 * nx + ix;

    float vadv_u = 0.0f;
    float dzc_k = dz_c[k * dz_cols + col_dz];
    float vadv_v = 0.0f;
    if (f_p.w > 0.5f) {  // third-order Wicker-Skamarock faces (enable_crm_ws3_vertical_momentum)
        if (k < nz - 1u) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            uint kp1 = (k + 1u) * M;
            float w_ux = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + tid_xp1]);
            float w_vy = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + tid_yp1]);
            uint kp2 = min(k + 2u, nz - 1u) * M;
            uint km1 = ((k > 0u) ? (k - 1u) : 0u) * M;
            bool wide = (k > 0u) && (k + 2u < nz);
            w_ux /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
            w_vy /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
            float u_n = u_s[kp1 + tid];
            float v_n = v_s[kp1 + tid];
            float u_f = wide ? ws3_face(u_s[km1 + tid], u0, u_n, u_s[kp2 + tid], w_ux) : 0.5f * (u0 + u_n);
            float v_f = wide ? ws3_face(v_s[km1 + tid], v0, v_n, v_s[kp2 + tid], w_vy) : 0.5f * (v0 + v_n);
            vadv_u -= w_ux * (u_f - u0) / dzc_k;
            vadv_v -= w_vy * (v_f - v0) / dzc_k;
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            uint km1 = (k - 1u) * M;
            float w_ux = 0.5f * (w_s[k * M + tid] + w_s[k * M + tid_xp1]);
            float w_vy = 0.5f * (w_s[k * M + tid] + w_s[k * M + tid_yp1]);
            uint km2 = ((k > 1u) ? (k - 2u) : 0u) * M;
            uint kp1 = min(k + 1u, nz - 1u) * M;
            bool wide = (k > 1u) && (k + 1u < nz);
            w_ux /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
            w_vy /= (dtau_v > 0.0f) ? max(1.0f, fabs(w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
            float u_p = u_s[km1 + tid];
            float v_p = v_s[km1 + tid];
            float u_f = wide ? ws3_face(u_s[km2 + tid], u_p, u0, u_s[kp1 + tid], w_ux) : 0.5f * (u_p + u0);
            float v_f = wide ? ws3_face(v_s[km2 + tid], v_p, v0, v_s[kp1 + tid], w_vy) : 0.5f * (v_p + v0);
            vadv_u += w_ux * (u_f - u0) / dzc_k;
            vadv_v += w_vy * (v_f - v0) / dzc_k;
        }
    } else {
        if (k < nz - 1u) {
            float dzw = dz_w_int[k * dz_cols + col_dz];
            uint kp1 = (k + 1u) * M;
            float w_ux = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + tid_xp1]);
            float w_vy = 0.5f * (w_s[kp1 + tid] + w_s[kp1 + tid_yp1]);
            if (w_ux < 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, (-w_ux) * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_u += (-w_ux / lim) * (u_s[kp1 + tid] - u0) / dzw;
            }
            if (w_vy < 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, (-w_vy) * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_v += (-w_vy / lim) * (v_s[kp1 + tid] - v0) / dzw;
            }
        }
        if (k > 0u) {
            float dzw = dz_w_int[(k - 1u) * dz_cols + col_dz];
            uint km1 = (k - 1u) * M;
            float w_ux = 0.5f * (w_s[k * M + tid] + w_s[k * M + tid_xp1]);
            float w_vy = 0.5f * (w_s[k * M + tid] + w_s[k * M + tid_yp1]);
            if (w_ux > 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, w_ux * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_u += (-w_ux / lim) * (u0 - u_s[km1 + tid]) / dzw;
            }
            if (w_vy > 0.0f) {
                float lim = (dtau_v > 0.0f) ? max(1.0f, w_vy * (dtau_v / 0.45f) / dzw) : 1.0f;
                vadv_v += (-w_vy / lim) * (v0 - v_s[km1 + tid]) / dzw;
            }
        }
    }

    float fc = (has_cor != 0u) ? f_cor[col] : 0.0f;
    float sp = sponge_c[k];
    float um_k = 0.0f;
    float vm_k = 0.0f;
    if ((has_cor != 0u || sp > 0.0f) && k >= k_sp0) {
        uint sp_idx = (k - k_sp0) * n_col + col;
        um_k = u_mean[sp_idx];
        vm_k = v_mean[sp_idx];
    }
    float damp_u = (sp > 0.0f) ? (sp * (u0 - um_k)) : 0.0f;
    float damp_v = (sp > 0.0f) ? (sp * (v0 - vm_k)) : 0.0f;
    float cor_u = (has_cor != 0u) ? (fc * (v_at_u - vm_k)) : 0.0f;
    float cor_v = (has_cor != 0u) ? (-fc * (u_at_v - um_k)) : 0.0f;

    float tu_slow = adv_u + vadv_u + cor_u + du_sgs[gid_f] - damp_u;
    float tv_slow = adv_v + vadv_v + cor_v + dv_sgs[gid_f] - damp_v;
    float p_self = sm_ap[sc];
    float inv_dx_r = inv_dx * rtot_x_i;
    float inv_dy_r = inv_dy * rtot_y_i;
    float base_pgf_u = -(sm_ap[sc + 1u] - p_self) * inv_dx_r;
    float base_pgf_v = -(sm_ap[sc + 20u] - p_self) * inv_dy_r;

    float r_ref = prep_scale[k * n_col + col];
    float th_ref = prep_scale[(nz + k) * n_col + col];
    if (ix == 0u && iy == 0u) {
        prep_scale[(2u * nz + k) * n_col + col] = (k >= k_sp0) ? u_mean[(k - k_sp0) * n_col + col] : u0;
        prep_scale[(3u * nz + k) * n_col + col] = (k >= k_sp0) ? v_mean[(k - k_sp0) * n_col + col] : v0;
    }
    uv_tot2[gid_s] = float2(tu_slow + base_pgf_u, tv_slow + base_pgf_v);
    c_anom_h4[gid_s] = pack_h4(
        (rx_v - r_ref) / r_ref,
        (ry_v - r_ref) / r_ref,
        r_ref * rtot_x_i - 1.0f,
        r_ref * rtot_y_i - 1.0f
    );
    th_slow_h4[gid_s] = pack_u2(
        pack_h2((thm_x_v - th_ref) / th_ref, (thm_y_v - th_ref) / th_ref),
        f32_to_u32(tend_Thm_slow[gid_f])
    );
}

kernel void crm_stage_w_hevi_tile16x8(
    device const float* rho_s       [[buffer(0)]],
    device const float* rho_tot_s   [[buffer(1)]],
    device const float* thm_s       [[buffer(2)]],
    device const float* a_p_s       [[buffer(3)]],
    device const float2* th_lin2    [[buffer(4)]],
    device const float* q_load      [[buffer(5)]],
    device const float* u_s         [[buffer(6)]],
    device const float* v_s         [[buffer(7)]],
    device const float* w_s         [[buffer(8)]],
    device const float* dw_sgs      [[buffer(9)]],
    device const float* dz_c        [[buffer(10)]],
    device const float* dz_w_int    [[buffer(11)]],
    device const float* sponge_w    [[buffer(12)]],
    device float4* hevi_w_f4        [[buffer(13)]],
    device uint2* hevi_w_h4         [[buffer(14)]],
    device const float* prep_scale  [[buffer(15)]],
    constant ulong4& u_dim          [[buffer(16)]], // [nz, n_col, ny, nx]
    constant ulong4& u_flg          [[buffer(17)]], // [dz_cols, col_0, cur_b, 0]
    constant float4& f_p0           [[buffer(18)]], // [dt_ac, beta_hevi, gravity, dx]
    constant float4& f_p1           [[buffer(19)]], // [dy, dtau, 0, 0]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint nz = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint dz_cols = uint(u_flg.x);
    uint b_col = uint(u_flg.z);
    uint col_0 = (b_col > 0u) ? uint(u_flg.y) : 0u;
    if (b_col == 0u) b_col = n_col;
    uint n_int = nz - 1u;
    if (n_int == 0u || nx < 2u || ny < 2u) return;

    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    uint M_s = b_col * stride_c;
    uint tiles_x = (nx + 15u) >> 4u;
    uint tiles_y = (ny + 7u) >> 3u;
    uint tiles_per_col = tiles_x * tiles_y;
    uint col_t = tg_id / tiles_per_col;
    uint m = col_t / b_col;
    uint col_loc = col_t - m * b_col;
    uint col = col_0 + col_loc;
    if (m >= n_int || col >= n_col) return;

    uint t_rem = tg_id - col_t * tiles_per_col;
    uint ty = t_rem / tiles_x;
    uint tx = t_rem - ty * tiles_x;
    uint tx0 = tx * 16u;
    uint ty0 = ty * 8u;
    uint wm1_base = (m + 1u) * M + col * stride_c;

    threadgroup float sm_w[240];
    int nx_i = int(nx);
    int ny_i = int(ny);
    for (uint i = ltid; i < 240u; i += 128u) {
        uint hy = i / 20u;
        uint hx = i - hy * 20u;
        int gx_r = (int(tx0) + int(hx) - 2) % nx_i;
        int gy_r = (int(ty0) + int(hy) - 2) % ny_i;
        uint gx = uint((gx_r < 0) ? (gx_r + nx_i) : gx_r);
        uint gy = uint((gy_r < 0) ? (gy_r + ny_i) : gy_r);
        sm_w[i] = w_s[wm1_base + gy * nx + gx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = ltid & 15u;
    uint ly = ltid >> 4u;
    uint ix = tx0 + lx;
    uint iy = ty0 + ly;
    if (ix >= nx || iy >= ny) return;

    uint tid = col * stride_c + iy * nx + ix;
    uint tid_s = col_loc * stride_c + iy * nx + ix;
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint tid_xm1 = col * stride_c + iy * nx + ix_m1;
    uint tid_ym1 = col * stride_c + iy_m1 * nx + ix;

    uint idx_m = m * M + tid;
    uint idx_mp1 = (m + 1u) * M + tid;
    uint idx_mp2 = (m + 2u) * M + tid;

    uint idx_ms = m * M_s + tid_s;
    uint idx_mp1_s = (m + 1u) * M_s + tid_s;
    uint idx_mp2_s = (m + 2u) * M_s + tid_s;

    float inv_dx = 1.0f / f_p0.w;
    float inv_dy = 1.0f / f_p1.x;
    float dtau_w = f_p1.y;

    float u_w_left  = 0.5f * (u_s[m * M + tid_xm1] + u_s[(m + 1u) * M + tid_xm1]);
    float u_w_right = 0.5f * (u_s[idx_m]           + u_s[idx_mp1]);
    float v_w_bot   = 0.5f * (v_s[m * M + tid_ym1] + v_s[(m + 1u) * M + tid_ym1]);
    float v_w_top   = 0.5f * (v_s[idx_m]           + v_s[idx_mp1]);

    uint sc = (ly + 2u) * 20u + (lx + 2u);
    float w_int = sm_w[sc];
    float w_xm2 = sm_w[sc - 2u];
    float w_xm1 = sm_w[sc - 1u];
    float w_xp1 = sm_w[sc + 1u];
    float w_xp2 = sm_w[sc + 2u];
    float w_ym2 = sm_w[sc - 40u];
    float w_ym1 = sm_w[sc - 20u];
    float w_yp1 = sm_w[sc + 20u];
    float w_yp2 = sm_w[sc + 40u];

    float cw_inv = ws3_cfl_inv(u_w_left, u_w_right, v_w_bot, v_w_top, inv_dx, inv_dy, dtau_w);
    float adv_w_h = cw_inv * (
        -(u_w_right * (ws3_face(w_xm1, w_int, w_xp1, w_xp2, u_w_right) - w_int)
          - u_w_left * (ws3_face(w_xm2, w_xm1, w_int, w_xp1, u_w_left) - w_int)) * inv_dx
        - (v_w_top * (ws3_face(w_ym1, w_int, w_yp1, w_yp2, v_w_top) - w_int)
           - v_w_bot * (ws3_face(w_ym2, w_ym1, w_int, w_yp1, v_w_bot) - w_int)) * inv_dy
    );

    float dz_m = dz_c[m * dz_cols + col_dz];
    float dz_mp1 = dz_c[(m + 1u) * dz_cols + col_dz];
    float dz_wm = dz_w_int[m * dz_cols + col_dz];

    float dw_dz_dn = (w_int - w_s[idx_m]) / dz_m;
    float dw_dz_up = (w_s[idx_mp2] - w_int) / dz_mp1;
    float w_pos = max(w_int, 0.0f);
    float w_neg = min(w_int, 0.0f);
    float lim_pos = (dtau_w > 0.0f) ? max(1.0f, w_pos * (dtau_w / 0.50f) / dz_m) : 1.0f;
    float lim_neg = (dtau_w > 0.0f) ? max(1.0f, (-w_neg) * (dtau_w / 0.50f) / dz_mp1) : 1.0f;
    float adv_w_v = -((w_pos / lim_pos) * dw_dz_dn + (w_neg / lim_neg) * dw_dz_up);
    float tw_s = adv_w_h + adv_w_v + dw_sgs[idx_mp1];

    float rdw = 0.5f * (rho_s[idx_m] + rho_s[idx_mp1]);
    float rtw = max(0.5f * (rho_tot_s[idx_ms] + rho_tot_s[idx_mp1_s]), 1.0e-8f);
    float thw = 0.5f * (thm_s[idx_ms] + thm_s[idx_mp1_s]);

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float bdt2 = (beta * dt_ac) * (beta * dt_ac);

    float c_p = (rdw / rtw) / dz_wm;
    float c_g = 0.5f * gravity * (rdw / rtw);
    float base_imb = (a_p_s[idx_mp1_s] - a_p_s[idx_ms]) / dz_wm;
    float rhs_base = dt_ac * (rdw * tw_s - (rdw / rtw) * base_imb);

    float fac_p = bdt2 * c_p;
    float fac_g = bdt2 * c_g;
    float c_dn = th_lin2[idx_ms].x / dz_m;
    float c_up = th_lin2[idx_mp1_s].x / dz_mp1;
    float q_m = q_load[idx_m];
    float q_mp1 = q_load[idx_mp1];

    float diag_v = max(
        1.0f + dt_ac * sponge_w[m] + fac_p * thw * (c_up + c_dn) + fac_g * (q_mp1 / dz_mp1 - q_m / dz_m),
        0.5f
    );
    float dl_v = 0.0f;
    if (m > 0u) {
        float thw_prev = 0.5f * (thm_s[(m - 1u) * M_s + tid_s] + thm_s[idx_ms]);
        dl_v = -fac_p * c_dn * thw_prev + fac_g * (q_m / dz_m);
    }
    float du_v = 0.0f;
    if (m + 1u < n_int) {
        float thw_next = 0.5f * (thm_s[idx_mp1_s] + thm_s[idx_mp2_s]);
        du_v = -fac_p * c_up * thw_next - fac_g * (q_mp1 / dz_mp1);
    }
    float rw_ref = 0.5f * (prep_scale[m * n_col + col] + prep_scale[(m + 1u) * n_col + col]);
    float thw_ref = 0.5f * (prep_scale[(nz + m) * n_col + col] + prep_scale[(nz + m + 1u) * n_col + col]);
    hevi_w_f4[idx_ms] = float4(rhs_base, dl_v, du_v, diag_v);
    hevi_w_h4[idx_ms] = pack_u2(
        pack_h2((rdw - rw_ref) / rw_ref, (thw - thw_ref) / thw_ref),
        f32_to_u32(rdw / rtw)
    );
}

kernel void crm_fast_uv_hevi_tile8x8(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],  // [tu_slow + base_pgf_u, tv_slow + base_pgf_v]
    device const uint2* c_anom_h4     [[buffer(6)]],  // pack_h4[(rx-r0)/r0, (ry-r0)/r0, r0*rtot_x_i-1, r0*rtot_y_i-1]
    device const uint2* th_slow_h4    [[buffer(7)]],  // pack_u2(pack_h2((thx-th0)/th0, (thy-th0)/th0), f32_to_u32(tTh))
    device const float2* th_lin2      [[buffer(8)]],  // [dp_dThm_s, Thm_ref]
    device const float4* hevi_w_f4    [[buffer(9)]],  // [rhs_base, beta, gamma, inv_den]
    device const uint2* hevi_w_h4     [[buffer(10)]], // pack_u2(pack_h2((rdw-rw0)/rw0, (thw-thw0)/thw0), f32_to_u32(rdw/rtw))
    device const float* prep_scale    [[buffer(11)]], // [2, nz, n_col]
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]], // [nz, n_col, ny, nx]
    constant ulong4& u_flg            [[buffer(25)]], // [dz_cols, accum (0=off,1=init,2=add), col_0, cur_b]
    constant float4& f_p0             [[buffer(26)]], // [dt_ac, beta, gravity, 0]
    constant float4& f_p1             [[buffer(27)]], // [inv_dx, inv_dy, flux_scale, 0]
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    uint K = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint dz_cols = uint(u_flg.x);
    uint acc_raw = uint(u_flg.y);
    uint accum = acc_raw & 3u;
    bool fp16_in = (acc_raw & 4u) != 0u;
    bool fp16_out = (acc_raw & 8u) != 0u;
    uint col_0 = (u_flg.w > 0ul) ? uint(u_flg.z) : 0u;
    uint cur_b = (u_flg.w > 0ul) ? uint(u_flg.w) : n_col;
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    uint M_s = cur_b * stride_c;
    if (K < 2u || K > 128u || nx < 2u || ny < 2u) return;

    uint tiles_x = (nx + 7u) >> 3u;
    uint tiles_y = (ny + 7u) >> 3u;
    uint tiles_per_col = tiles_x * tiles_y;
    uint col_loc = tg_id / tiles_per_col;
    if (col_loc >= cur_b) return;
    uint col = col_0 + col_loc;
    if (col >= n_col) return;

    uint t_rem = tg_id - col_loc * tiles_per_col;
    uint ty = t_rem / tiles_x;
    uint tx = t_rem - ty * tiles_x;
    uint tx0 = tx * 8u;
    uint ty0 = ty * 8u;
    uint tw = min(8u, nx - tx0);
    uint th = min(8u, ny - ty0);
    uint lx = ltid & 7u;
    uint ly = ltid >> 3u;
    bool active = (lx < tw) && (ly < th);

    uint base_col = col * stride_c;
    uint base_col_s = col_loc * stride_c;
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    uint tid_loc = active ? ((ty0 + ly) * nx + (tx0 + lx)) : 0u;
    uint tid = base_col + tid_loc;
    uint tid_s = base_col_s + tid_loc;

    uint ix_l = (tx0 > 0u) ? (tx0 - 1u) : (nx - 1u);
    uint ix_r = (tx0 + tw < nx) ? (tx0 + tw) : 0u;
    uint iy_b = (ty0 > 0u) ? (ty0 - 1u) : (ny - 1u);
    uint iy_t = (ty0 + th < ny) ? (ty0 + th) : 0u;

    uint tid_l_loc = (ltid < th) ? ((ty0 + ltid) * nx + ix_l) : 0u;
    uint tid_r_loc = (ltid >= 8u && (ltid - 8u) < th) ? ((ty0 + (ltid - 8u)) * nx + ix_r) : 0u;
    uint tid_b_loc = (ltid >= 16u && (ltid - 16u) < tw) ? (iy_b * nx + (tx0 + (ltid - 16u))) : 0u;
    uint tid_t_loc = (ltid >= 24u && (ltid - 24u) < tw) ? (iy_t * nx + (tx0 + (ltid - 24u))) : 0u;

    bool h_p_valid = false;
    uint h_p_loc = 0u;
    uint h_p_sm = 0u;
    if (ltid < 8u) {
        h_p_valid = (ltid < th);
        h_p_loc = tid_l_loc;
        h_p_sm = (ltid + 1u) * 10u;
    } else if (ltid < 16u) {
        uint hs = ltid - 8u;
        h_p_valid = (hs < th);
        h_p_loc = tid_r_loc;
        h_p_sm = (hs + 1u) * 10u + (tw + 1u);
    } else if (ltid < 24u) {
        uint hs = ltid - 16u;
        h_p_valid = (hs < tw);
        h_p_loc = tid_b_loc;
        h_p_sm = hs + 1u;
    } else if (ltid < 32u) {
        uint hs = ltid - 24u;
        h_p_valid = (hs < tw);
        h_p_loc = tid_t_loc;
        h_p_sm = (th + 1u) * 10u + hs + 1u;
    }

    bool h_f_valid = false;
    bool h_f_is_y = false;
    uint h_f_loc = 0u;
    uint h_f_dph = 0u;
    uint h_f_dp0 = 0u;
    uint h_f_sm = 0u;
    if (ltid < 8u) {
        h_f_valid = (ltid < th);
        h_f_loc = tid_l_loc;
        h_f_dph = (ltid + 1u) * 10u;
        h_f_dp0 = h_f_dph + 1u;
        h_f_sm = ltid * 9u;
    } else if (ltid < 16u) {
        uint hs = ltid - 8u;
        h_f_valid = (hs < tw);
        h_f_is_y = true;
        h_f_loc = (hs < tw) ? (iy_b * nx + (tx0 + hs)) : 0u;
        h_f_dph = hs + 1u;
        h_f_dp0 = 10u + hs + 1u;
        h_f_sm = hs;
    }

    float dt_ac = f_p0.x;
    float beta = f_p0.y;
    float gravity = f_p0.z;
    float inv_dx = f_p1.x;
    float inv_dy = f_p1.y;
    float flux_scale = f_p1.z;
    float dtau_f = f_p1.w;

    threadgroup float sm_p[200];
    threadgroup float sm_thm[200];
    threadgroup float sm_fx[72];
    threadgroup float sm_fThx[72];
    threadgroup float sm_fy[72];
    threadgroup float sm_fThy[72];

    float dp_blend_prev = 0.0f;
    float rtot_blend_prev = 0.0f;
    float fz_old_below = 0.0f;
    float thm_w_below = 0.0f;
    float rr_below = 1.0f;
    float d_prev = 0.0f;

    float2 tl_cur = active ? th_lin2[tid_s] : float2(0.0f, 0.0f);
    float r_cur = 1.0f;
    float T_cur = 300.0f;
    if (active) {
        if (fp16_in) {
            float r_sc0 = prep_scale[col];
            float th_sc0 = prep_scale[K * n_col + col];
            float2 rT0 = unpack_h2(((device const uint*)rho_cur)[tid]);
            r_cur = r_sc0 * (1.0f + rT0.x);
            T_cur = fma(rT0.y, r_sc0 * th_sc0, tl_cur.y);
        } else {
            r_cur = rho_cur[tid];
            T_cur = Thm_cur[tid];
        }
    }
    float thm_k = T_cur / max(r_cur, 1.0e-8f);

    for (uint k = 0u; k < K; ++k) {
        uint kM = k * M;
        uint kMs = k * M_s;
        uint idx = kM + tid;
        uint idx_s = kMs + tid_s;
        uint p_off = (k & 1u) * 100u;
        float r_ref = prep_scale[k * n_col + col];
        float th_ref = prep_scale[(K + k) * n_col + col];
        float u_ref = prep_scale[(2u * K + k) * n_col + col];
        float v_ref = prep_scale[(3u * K + k) * n_col + col];
        if (active) {
            sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)] = tl_cur.x * (T_cur - tl_cur.y);
            sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)] = thm_k;
        }
        if (h_p_valid) {
            uint idx_hp = kM + base_col + h_p_loc;
            float2 tl = th_lin2[kMs + base_col_s + h_p_loc];
            float r_hp = 1.0f;
            float Thm_hp = 300.0f;
            if (fp16_in) {
                float2 rT_hp = unpack_h2(((device const uint*)rho_cur)[idx_hp]);
                r_hp = r_ref * (1.0f + rT_hp.x);
                Thm_hp = fma(rT_hp.y, r_ref * th_ref, tl.y);
            } else {
                r_hp = rho_cur[idx_hp];
                Thm_hp = Thm_cur[idx_hp];
            }
            sm_p[p_off + h_p_sm] = tl.x * (Thm_hp - tl.y);
            sm_thm[p_off + h_p_sm] = Thm_hp / max(r_hp, 1.0e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_load_v = 1.0f;
        float tTh_v = 0.0f;
        if (active) {
            float dp_self = sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)];
            float dp_xp   = sm_p[p_off + (ly + 1u) * 10u + (lx + 2u)];
            float dp_yp   = sm_p[p_off + (ly + 2u) * 10u + (lx + 1u)];

            float2 uv2 = uv_tot2[idx_s];
            float4 ca = unpack_h4(c_anom_h4[idx_s]);
            uint2 ts_u2 = th_slow_h4[idx_s];
            float2 ts_th = unpack_h2(ts_u2.x);
            q_load_v = q_load[idx];
            tTh_v = u32_to_f32(ts_u2.y);

            float inv_dx_r = inv_dx * ((1.0f + ca.z) / r_ref);
            float inv_dy_r = inv_dy * ((1.0f + ca.w) / r_ref);

            float u0_v = 0.0f;
            float v0_v = 0.0f;
            if (fp16_in) {
                float2 uv_d = unpack_h2(((device const uint*)u_cur)[idx]);
                u0_v = uv_d.x + u_ref;
                v0_v = uv_d.y + v_ref;
            } else {
                u0_v = u_cur[idx];
                v0_v = v_cur[idx];
            }
            float u1_v = u0_v + dt_ac * (uv2.x - (dp_xp - dp_self) * inv_dx_r);
            float v1_v = v0_v + dt_ac * (uv2.y - (dp_yp - dp_self) * inv_dy_r);

            float fx_v = (r_ref * (1.0f + ca.x)) * (1.10f * u1_v - 0.10f * u0_v);
            float fy_v = (r_ref * (1.0f + ca.y)) * (1.10f * v1_v - 0.10f * v0_v);

            if (fp16_out) {
                ((device uint*)u_nxt)[idx] = pack_h2(u1_v - u_ref, v1_v - v_ref);
            } else {
                u_nxt[idx] = u1_v;
                v_nxt[idx] = v1_v;
            }
            float th_x_ws3 = th_ref * (1.0f + ts_th.x);
            float th_y_ws3 = th_ref * (1.0f + ts_th.y);
            if (dtau_f > 0.0f) {
                float c_l1 = (fabs(u0_v) * inv_dx + fabs(v0_v) * inv_dy) * dtau_f;
                float w_upw = min(1.0f, max(0.0f, (c_l1 - 0.80f) * 2.5f));
                float thm_self = sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)];
                float thm_xp = sm_thm[p_off + (ly + 1u) * 10u + (lx + 2u)];
                float thm_yp = sm_thm[p_off + (ly + 2u) * 10u + (lx + 1u)];
                float thm_ux = (fx_v >= 0.0f) ? thm_self : thm_xp;
                float thm_uy = (fy_v >= 0.0f) ? thm_self : thm_yp;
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
        if (h_f_valid) {
            uint ih = kM + base_col + h_f_loc;
            uint ih_s = kMs + base_col_s + h_f_loc;
            float dp_h = sm_p[p_off + h_f_dph];
            float dp_0 = sm_p[p_off + h_f_dp0];
            float2 uv2_h = uv_tot2[ih_s];
            float4 ca_h = unpack_h4(c_anom_h4[ih_s]);
            float2 ts_th_h = unpack_h2(th_slow_h4[ih_s].x);
            float uv_adv = h_f_is_y ? uv2_h.y : uv2_h.x;
            float ca_inv = h_f_is_y ? ca_h.w : ca_h.z;
            float ca_r = h_f_is_y ? ca_h.y : ca_h.x;
            float th_s = h_f_is_y ? ts_th_h.y : ts_th_h.x;
            float inv_d_h = h_f_is_y ? inv_dy : inv_dx;
            float u_ih = 0.0f;
            float v_ih = 0.0f;
            if (fp16_in) {
                float2 uv_dh = unpack_h2(((device const uint*)u_cur)[ih]);
                u_ih = uv_dh.x + u_ref;
                v_ih = uv_dh.y + v_ref;
            } else {
                u_ih = u_cur[ih];
                v_ih = v_cur[ih];
            }
            float u0_h = h_f_is_y ? v_ih : u_ih;
            float u1_h = u0_h + dt_ac * (uv_adv - (dp_0 - dp_h) * (inv_d_h * ((1.0f + ca_inv) / r_ref)));
            float f_h = (r_ref * (1.0f + ca_r)) * (1.10f * u1_h - 0.10f * u0_h);
            float th_face_h = th_ref * (1.0f + th_s);
            if (dtau_f > 0.0f) {
                float c_l1_h = (fabs(u_ih) * inv_dx + fabs(v_ih) * inv_dy) * dtau_f;
                float w_upw_h = min(1.0f, max(0.0f, (c_l1_h - 0.80f) * 2.5f));
                float thm_h_l = sm_thm[p_off + h_f_dph];
                float thm_0_r = sm_thm[p_off + h_f_dp0];
                float thm_up_h = (f_h >= 0.0f) ? thm_h_l : thm_0_r;
                th_face_h += w_upw_h * (thm_up_h - th_face_h);
            }
            if (h_f_is_y) {
                sm_fy[h_f_sm] = f_h;
                sm_fThy[h_f_sm] = f_h * th_face_h;
            } else {
                sm_fx[h_f_sm] = f_h;
                sm_fThx[h_f_sm] = f_h * th_face_h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float r_next = 1.0f;
        float T_next = 300.0f;
        float thm_kp = 300.0f;
        float2 tl_next = float2(0.0f, 0.0f);
        if (active) {
            float fx_0 = sm_fx[ly * 9u + (lx + 1u)];
            float fx_m = sm_fx[ly * 9u + lx];
            float fy_0 = sm_fy[(ly + 1u) * 8u + lx];
            float fy_m = sm_fy[ly * 8u + lx];
            float div_h_rho = (fx_0 - fx_m) * inv_dx + (fy_0 - fy_m) * inv_dy;

            float fThx_0 = sm_fThx[ly * 9u + (lx + 1u)];
            float fThx_m = sm_fThx[ly * 9u + lx];
            float fThy_0 = sm_fThy[(ly + 1u) * 8u + lx];
            float fThy_m = sm_fThy[ly * 8u + lx];
            float div_h_Thm = (fThx_0 - fThx_m) * inv_dx + (fThy_0 - fThy_m) * inv_dy;

            float fz_old_above = 0.0f;
            float thm_w_above = 0.0f;
            float rr_above = 1.0f;
            if (k + 1u < K) {
                uint idx_p = (k + 1u) * M + tid;
                uint idx_p_s = (k + 1u) * M_s + tid_s;
                tl_next = th_lin2[idx_p_s];
                float r_sc_kp = prep_scale[(k + 1u) * n_col + col];
                float th_sc_kp = prep_scale[(K + k + 1u) * n_col + col];
                if (fp16_in) {
                    float2 rT_kp = unpack_h2(((device const uint*)rho_cur)[idx_p]);
                    r_next = r_sc_kp * (1.0f + rT_kp.x);
                    T_next = fma(rT_kp.y, r_sc_kp * th_sc_kp, tl_next.y);
                } else {
                    r_next = rho_cur[idx_p];
                    T_next = Thm_cur[idx_p];
                }
                thm_kp = T_next / max(r_next, 1.0e-8f);
                float w_up = fp16_in ? h2f(((device const half*)w_cur)[idx_p]) : w_cur[idx_p];
                float rw_ref_k = 0.5f * (r_ref + r_sc_kp);
                uint2 hh_u2 = hevi_w_h4[idx_s];
                float2 hh_up = unpack_h2(hh_u2.x);
                fz_old_above = (rw_ref_k * (1.0f + hh_up.x)) * w_up;
                rr_above = u32_to_f32(hh_u2.y);
                float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f);
                float dz_wu = dz_w_int[k * dz_cols + col_dz];
                float cfl_up = fabs(w_up) * (dt_ac / max(dz_wu, 1.0f));
                float beta_up = min(1.0f, max(0.0f, (cfl_up - 0.15f) * 4.0f));
                thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k);
            }

            float dz_val = dz_c[k * dz_cols + col_dz];
            float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val);
            float T_dag = T_cur + dt_ac * (
                -div_h_Thm
                - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val
                + tTh_v
            );
            rho_nxt[idx] = r_dag;
            Thm_nxt[idx] = T_dag;

            float T_blend = (1.0f - beta) * T_cur + beta * T_dag;
            float dp_blend = tl_cur.x * (T_blend - tl_cur.y);
            float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load_v;

            if (k >= 1u) {
                uint um = k - 1u;
                uint idx_ms = um * M_s + tid_s;
                float4 hf = hevi_w_f4[idx_ms];
                float dz_wm = dz_w_int[um * dz_cols + col_dz];
                float dt_ac_cp = (dt_ac / dz_wm) * rr_below;
                float dt_ac_cg = (0.5f * dt_ac * gravity) * rr_below;
                float rhs_m = hf.x
                            - dt_ac_cp * (dp_blend - dp_blend_prev)
                            - dt_ac_cg * (rtot_blend + rtot_blend_prev)
                            - (dt_ac * sponge_w[um]) * fz_old_below;
                d_prev = (um == 0u) ? (rhs_m * hf.w) : fma(hf.y, d_prev, rhs_m * hf.w);
                if (fp16_out) {
                    v_nxt[idx] = d_prev;
                } else {
                    w_nxt[idx] = d_prev;
                }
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

    if (!active) return;

    if (fp16_out) {
        ((device half*)w_nxt)[tid] = f2h(0.0f);
        ((device half*)w_nxt)[K * M + tid] = f2h(0.0f);
    } else {
        w_nxt[tid] = 0.0f;
        w_nxt[K * M + tid] = 0.0f;
    }
    if (accum == 1u) {
        fz_acc[tid] = 0.0f;
        fz_acc[K * M + tid] = 0.0f;
    }

    float dfz_above = 0.0f;
    float thm_w_above = 0.0f;
    for (int m = int(K) - 2; m >= 0; --m) {
        uint um = uint(m);
        uint idx_ms = um * M_s + tid_s;
        uint w_idx = (um + 1u) * M + tid;
        float4 hf = hevi_w_f4[idx_ms];
        float2 hh = unpack_h2(hevi_w_h4[idx_ms].x);
        float rw_ref_m = 0.5f * (prep_scale[um * n_col + col] + prep_scale[(um + 1u) * n_col + col]);
        float thw_ref_m = 0.5f * (prep_scale[(K + um) * n_col + col] + prep_scale[(K + um + 1u) * n_col + col]);
        float d_um = fp16_out ? v_nxt[w_idx] : w_nxt[w_idx];
        float dfz_cur = (m == int(K) - 2) ? d_um : fma(hf.z, dfz_above, d_um);
        float rdw_m = rw_ref_m * (1.0f + hh.x);
        float w_old_m = fp16_in ? h2f(((device const half*)w_cur)[w_idx]) : w_cur[w_idx];
        float fz_old_m = rdw_m * w_old_m;
        float fz_new_m = fz_old_m + dfz_cur;
        float w_fin_m = fz_new_m / max(rdw_m, 1.0e-8f);
        if (fp16_out) {
            ((device half*)w_nxt)[w_idx] = f2h(w_fin_m);
        } else {
            w_nxt[w_idx] = w_fin_m;
        }
        if (accum == 1u) {
            fz_acc[w_idx] = (fz_old_m + beta * dfz_cur) * flux_scale;
        } else if (accum == 2u) {
            fz_acc[w_idx] += (fz_old_m + beta * dfz_cur) * flux_scale;
        }

        uint k_layer = um + 1u;
        uint idx_l = k_layer * M + tid;
        float thm_w_m = thw_ref_m * (1.0f + hh.y);
        float dz_val = dz_c[k_layer * dz_cols + col_dz];
        float r_fin = max(rho_nxt[idx_l] - beta * dt_ac * (dfz_above - dfz_cur) / dz_val, 1.0e-8f);
        float T_fin = Thm_nxt[idx_l] - beta * dt_ac * (thm_w_above * dfz_above - thm_w_m * dfz_cur) / dz_val;
        if (fp16_out) {
            float r_sc_l = prep_scale[k_layer * n_col + col];
            float th_sc_l = prep_scale[(K + k_layer) * n_col + col];
            float T_ref_l = th_lin2[k_layer * M_s + tid_s].y;
            ((device uint*)rho_nxt)[idx_l] = pack_h2((r_fin - r_sc_l) / r_sc_l, (T_fin - T_ref_l) / (r_sc_l * th_sc_l));
        } else {
            rho_nxt[idx_l] = r_fin;
            Thm_nxt[idx_l] = T_fin;
        }

        dfz_above = dfz_cur;
        thm_w_above = thm_w_m;
    }

    float dz_0 = dz_c[col_dz];
    float r_fin_0 = max(rho_nxt[tid] - beta * dt_ac * dfz_above / dz_0, 1.0e-8f);
    float T_fin_0 = Thm_nxt[tid] - beta * dt_ac * (thm_w_above * dfz_above) / dz_0;
    if (fp16_out) {
        float r_sc_0 = prep_scale[col];
        float th_sc_0 = prep_scale[K * n_col + col];
        float T_ref_0 = th_lin2[tid_s].y;
        ((device uint*)rho_nxt)[tid] = pack_h2((r_fin_0 - r_sc_0) / r_sc_0, (T_fin_0 - T_ref_0) / (r_sc_0 * th_sc_0));
    } else {
        rho_nxt[tid] = r_fin_0;
        Thm_nxt[tid] = T_fin_0;
    }
}

#define AOBA_CRM_FAST_UV_HEVI_TILE8X4_BODY(N_WZ, S_MAX, USE_SMEM_DAG, USE_SMEM_ALPHA) \
    uint K = uint(u_dim.x); \
    uint n_col = uint(u_dim.y); \
    uint ny = uint(u_dim.z); \
    uint nx = uint(u_dim.w); \
    uint dz_cols = uint(u_flg.x); \
    uint acc_raw = uint(u_flg.y); \
    uint accum = acc_raw & 3u; \
    bool fp16_in = (acc_raw & 4u) != 0u; \
    bool fp16_out = (acc_raw & 8u) != 0u; \
    uint col_0 = (u_flg.w > 0ul) ? uint(u_flg.z) : 0u; \
    uint cur_b = (u_flg.w > 0ul) ? uint(u_flg.w) : n_col; \
    uint stride_c = ny * nx; \
    uint M = n_col * stride_c; \
    uint M_s = cur_b * stride_c; \
    if (K < 2u || K > (N_WZ) * (S_MAX) || nx < 2u || ny < 2u) return; \
    uint h_id = ltid & 31u; \
    uint lz = ltid >> 5u; \
    uint lx = h_id & 7u; \
    uint ly = h_id >> 3u; \
    uint col = 0u; \
    uint col_loc = 0u; \
    uint tx0 = 0u; \
    uint ty0 = 0u; \
    uint tw = 0u; \
    uint th = 0u; \
    { \
        uint tiles_x = (nx + 7u) >> 3u; \
        uint tiles_y = (ny + 3u) >> 2u; \
        uint tiles_per_col = tiles_x * tiles_y; \
        col_loc = tg_id / tiles_per_col; \
        if (col_loc >= cur_b) return; \
        col = col_0 + col_loc; \
        if (col >= n_col) return; \
        uint t_rem = tg_id - col_loc * tiles_per_col; \
        uint ty = t_rem / tiles_x; \
        uint tx = t_rem - ty * tiles_x; \
        tx0 = tx * 8u; \
        ty0 = ty * 4u; \
        tw = min(8u, nx - tx0); \
        th = min(4u, ny - ty0); \
    } \
    bool active = (lx < tw) && (ly < th); \
    uint base_col = col * stride_c; \
    uint base_col_s = col_loc * stride_c; \
    uint col_dz = (dz_cols > 1u) ? col : 0u; \
    uint tid_loc = active ? ((ty0 + ly) * nx + (tx0 + lx)) : 0u; \
    uint tid = base_col + tid_loc; \
    uint tid_s = base_col_s + tid_loc; \
    uint h_p_pk = 0u; \
    uint h_f_pk = 0u; \
    uint h_f_loc = 0u; \
    { \
        uint ix_l = (tx0 > 0u) ? (tx0 - 1u) : (nx - 1u); \
        uint ix_r = (tx0 + tw < nx) ? (tx0 + tw) : 0u; \
        uint iy_b = (ty0 > 0u) ? (ty0 - 1u) : (ny - 1u); \
        uint iy_t = (ty0 + th < ny) ? (ty0 + th) : 0u; \
        uint tid_l_loc = (h_id < th) ? ((ty0 + h_id) * nx + ix_l) : 0u; \
        uint tid_r_loc = (h_id >= 4u && (h_id - 4u) < th) ? ((ty0 + (h_id - 4u)) * nx + ix_r) : 0u; \
        uint tid_b_loc = (h_id >= 8u && (h_id - 8u) < tw) ? (iy_b * nx + (tx0 + (h_id - 8u))) : 0u; \
        uint tid_t_loc = (h_id >= 16u && (h_id - 16u) < tw) ? (iy_t * nx + (tx0 + (h_id - 16u))) : 0u; \
        if (h_id < 4u && h_id < th) { \
            h_p_pk = 0x80000000u | (((h_id + 1u) * 10u) << 25u) | tid_l_loc; \
        } else if (h_id >= 4u && h_id < 8u && (h_id - 4u) < th) { \
            uint hs = h_id - 4u; \
            h_p_pk = 0x80000000u | (((hs + 1u) * 10u + (tw + 1u)) << 25u) | tid_r_loc; \
        } else if (h_id >= 8u && h_id < 16u && (h_id - 8u) < tw) { \
            uint hs = h_id - 8u; \
            h_p_pk = 0x80000000u | ((hs + 1u) << 25u) | tid_b_loc; \
        } else if (h_id >= 16u && h_id < 24u && (h_id - 16u) < tw) { \
            uint hs = h_id - 16u; \
            h_p_pk = 0x80000000u | (((th + 1u) * 10u + hs + 1u) << 25u) | tid_t_loc; \
        } \
        if (h_id < 4u && h_id < th) { \
            uint dph = (h_id + 1u) * 10u; \
            h_f_loc = tid_l_loc; \
            h_f_pk = 0x80000000u | (dph << 18u) | ((dph + 1u) << 12u) | (h_id * 9u); \
        } else if (h_id >= 4u && h_id < 12u && (h_id - 4u) < tw) { \
            uint hs = h_id - 4u; \
            h_f_loc = iy_b * nx + (tx0 + hs); \
            h_f_pk = 0x80000000u | 0x40000000u | ((hs + 1u) << 18u) | ((10u + hs + 1u) << 12u) | hs; \
        } \
    } \
    float dt_ac = f_p0.x; \
    float beta = f_p0.y; \
    float gravity = f_p0.z; \
    float inv_dx = f_p1.x; \
    float inv_dy = f_p1.y; \
    float flux_scale = f_p1.z; \
    float dtau_f = f_p1.w; \
    uint S = (K + (N_WZ) - 1u) / (N_WZ); \
    uint k0 = lz * S; \
    uint k1 = min(K, k0 + S); \
    uint p_off = lz * 60u; \
    uint fx_off = lz * 36u; \
    uint fy_off = lz * 40u; \
    float r_dag_r[(USE_SMEM_DAG) ? 1 : (S_MAX)]; \
    float T_dag_r[(USE_SMEM_DAG) ? 1 : (S_MAX)]; \
    float alpha_r[(USE_SMEM_ALPHA) ? 1 : (S_MAX)]; \
    float beta_r[(USE_SMEM_ALPHA) ? 1 : (S_MAX)]; \
    float gamma_r[(USE_SMEM_ALPHA) ? 1 : (S_MAX)]; \
    if (!(USE_SMEM_DAG)) { \
        AOBA_UNROLL \
        for (uint s = 0u; s < (S_MAX); ++s) { \
            uint sr = (USE_SMEM_DAG) ? 0u : s; \
            r_dag_r[sr] = 1.0f; \
            T_dag_r[sr] = 300.0f; \
        } \
    } \
    if (!(USE_SMEM_ALPHA)) { \
        AOBA_UNROLL \
        for (uint s = 0u; s < (S_MAX); ++s) { \
            uint sr = (USE_SMEM_ALPHA) ? 0u : s; \
            alpha_r[sr] = 0.0f; \
            beta_r[sr] = 1.0f; \
            gamma_r[sr] = 1.0f; \
        } \
    } else { \
        AOBA_UNROLL \
        for (uint s = 0u; s < (S_MAX); ++s) { \
            sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] = 0.0f; \
        } \
    } \
    float dp_blend_prev = 0.0f; \
    float rtot_blend_prev = 0.0f; \
    float fz_old_below = 0.0f; \
    float thm_w_below = 0.0f; \
    float rr_below = 1.0f; \
    float rr_k0_below = 1.0f; \
    float thm_w_k0_below = 0.0f; \
    float r_cur = 1.0f; \
    float T_cur = 300.0f; \
    float thm_k = 300.0f; \
    float2 tl_cur = float2(0.0f, 0.0f); \
    if (active && k0 < K) { \
        uint idx0 = k0 * M + tid; \
        tl_cur = th_lin2[k0 * M_s + tid_s]; \
        if (fp16_in) { \
            float r_sc0 = prep_scale[k0 * n_col + col]; \
            float th_sc0 = prep_scale[(K + k0) * n_col + col]; \
            float2 rT0 = unpack_h2(((device const uint*)rho_cur)[idx0]); \
            r_cur = r_sc0 * (1.0f + rT0.x); \
            T_cur = fma(rT0.y, r_sc0 * th_sc0, tl_cur.y); \
        } else { \
            r_cur = rho_cur[idx0]; \
            T_cur = Thm_cur[idx0]; \
        } \
        thm_k = T_cur / max(r_cur, 1.0e-8f); \
        if (k0 > 0u) { \
            uint idx_m1 = (k0 - 1u) * M + tid; \
            uint idx_m1_s = (k0 - 1u) * M_s + tid_s; \
            float r_m1 = 1.0f; \
            float T_m1 = 300.0f; \
            float r_sc_m1 = prep_scale[(k0 - 1u) * n_col + col]; \
            float th_sc_m1 = prep_scale[(K + k0 - 1u) * n_col + col]; \
            if (fp16_in) { \
                float2 tl_m1 = th_lin2[idx_m1_s]; \
                float2 rT_m1 = unpack_h2(((device const uint*)rho_cur)[idx_m1]); \
                r_m1 = r_sc_m1 * (1.0f + rT_m1.x); \
                T_m1 = fma(rT_m1.y, r_sc_m1 * th_sc_m1, tl_m1.y); \
            } else { \
                r_m1 = rho_cur[idx_m1]; \
                T_m1 = Thm_cur[idx_m1]; \
            } \
            float thm_m1 = T_m1 / max(r_m1, 1.0e-8f); \
            float w_k0 = fp16_in ? h2f(((device const half*)w_cur)[idx0]) : w_cur[idx0]; \
            uint2 hh_m1_u = hevi_w_h4[idx_m1_s]; \
            float2 hh_m1 = unpack_h2(hh_m1_u.x); \
            float rw_ref_m1 = 0.5f * (r_sc_m1 + prep_scale[k0 * n_col + col]); \
            float thw_ref_m1 = 0.5f * (th_sc_m1 + prep_scale[(K + k0) * n_col + col]); \
            fz_old_below = (rw_ref_m1 * (1.0f + hh_m1.x)) * w_k0; \
            rr_k0_below = u32_to_f32(hh_m1_u.y); \
            thm_w_k0_below = thw_ref_m1 * (1.0f + hh_m1.y); \
            float sgn_dn = (w_k0 > 0.0f) ? 1.0f : ((w_k0 < 0.0f) ? -1.0f : 0.0f); \
            float dz_wd = dz_w_int[(k0 - 1u) * dz_cols + col_dz]; \
            float cfl_dn = fabs(w_k0) * (dt_ac / max(dz_wd, 1.0f)); \
            float beta_dn = min(1.0f, max(0.0f, (cfl_dn - 0.15f) * 4.0f)); \
            thm_w_below = 0.5f * (thm_m1 + thm_k) - 0.5f * beta_dn * sgn_dn * (thm_k - thm_m1); \
        } \
    } \
    float fz_old_k0_below = fz_old_below; \
    float dp_blend_0 = 0.0f; \
    float rtot_blend_0 = 0.0f; \
    AOBA_UNROLL \
    for (uint s = 0u; s < (S_MAX); ++s) { \
        uint k = k0 + s; \
        bool in_part = (k < k1); \
        uint kM = k * M; \
        uint kMs = k * M_s; \
        uint idx = kM + tid; \
        uint idx_s = kMs + tid_s; \
        float r_ref = in_part ? prep_scale[k * n_col + col] : 1.0f; \
        float th_ref = in_part ? prep_scale[(K + k) * n_col + col] : 300.0f; \
        float u_ref = in_part ? prep_scale[(2u * K + k) * n_col + col] : 0.0f; \
        float v_ref = in_part ? prep_scale[(3u * K + k) * n_col + col] : 0.0f; \
        if (in_part) { \
            if (active) { \
                sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)] = tl_cur.x * (T_cur - tl_cur.y); \
                sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)] = thm_k; \
            } \
            if ((h_p_pk & 0x80000000u) != 0u) { \
                uint h_p_loc = h_p_pk & 0x1FFFFFFu; \
                uint h_p_sm = (h_p_pk >> 25u) & 0x3Fu; \
                uint idx_hp = kM + base_col + h_p_loc; \
                float2 tl = th_lin2[kMs + base_col_s + h_p_loc]; \
                float r_hp = 1.0f; \
                float Thm_hp = 300.0f; \
                if (fp16_in) { \
                    float2 rT_hp = unpack_h2(((device const uint*)rho_cur)[idx_hp]); \
                    r_hp = r_ref * (1.0f + rT_hp.x); \
                    Thm_hp = fma(rT_hp.y, r_ref * th_ref, tl.y); \
                } else { \
                    r_hp = rho_cur[idx_hp]; \
                    Thm_hp = Thm_cur[idx_hp]; \
                } \
                sm_p[p_off + h_p_sm] = tl.x * (Thm_hp - tl.y); \
                sm_thm[p_off + h_p_sm] = Thm_hp / max(r_hp, 1.0e-8f); \
            } \
        } \
        AOBA_WARP_SYNC(); \
        float q_load_v = 1.0f; \
        float tTh_v = 0.0f; \
        if (in_part) { \
            if (active) { \
                float dp_self = sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)]; \
                float dp_xp   = sm_p[p_off + (ly + 1u) * 10u + (lx + 2u)]; \
                float dp_yp   = sm_p[p_off + (ly + 2u) * 10u + (lx + 1u)]; \
                float2 uv2 = uv_tot2[idx_s]; \
                float4 ca = unpack_h4(c_anom_h4[idx_s]); \
                uint2 ts_u2 = th_slow_h4[idx_s]; \
                float2 ts_th = unpack_h2(ts_u2.x); \
                q_load_v = q_load[idx]; \
                tTh_v = u32_to_f32(ts_u2.y); \
                float u0_v = 0.0f; \
                float v0_v = 0.0f; \
                if (fp16_in) { \
                    float2 uv_d = unpack_h2(((device const uint*)u_cur)[idx]); \
                    u0_v = uv_d.x + u_ref; \
                    v0_v = uv_d.y + v_ref; \
                } else { \
                    u0_v = u_cur[idx]; \
                    v0_v = v_cur[idx]; \
                } \
                float u1_v = u0_v + dt_ac * (uv2.x - (dp_xp - dp_self) * (inv_dx * ((1.0f + ca.z) / r_ref))); \
                float v1_v = v0_v + dt_ac * (uv2.y - (dp_yp - dp_self) * (inv_dy * ((1.0f + ca.w) / r_ref))); \
                float fx_v = (r_ref * (1.0f + ca.x)) * (1.10f * u1_v - 0.10f * u0_v); \
                float fy_v = (r_ref * (1.0f + ca.y)) * (1.10f * v1_v - 0.10f * v0_v); \
                if (fp16_out) { \
                    ((device uint*)u_nxt)[idx] = pack_h2(u1_v - u_ref, v1_v - v_ref); \
                } else { \
                    u_nxt[idx] = u1_v; \
                    v_nxt[idx] = v1_v; \
                } \
                float th_x_ws3 = th_ref * (1.0f + ts_th.x); \
                float th_y_ws3 = th_ref * (1.0f + ts_th.y); \
                if (dtau_f > 0.0f) { \
                    float c_l1 = (fabs(u0_v) * inv_dx + fabs(v0_v) * inv_dy) * dtau_f; \
                    float w_upw = min(1.0f, max(0.0f, (c_l1 - 0.80f) * 2.5f)); \
                    float thm_self = sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)]; \
                    float thm_xp = sm_thm[p_off + (ly + 1u) * 10u + (lx + 2u)]; \
                    float thm_yp = sm_thm[p_off + (ly + 2u) * 10u + (lx + 1u)]; \
                    float thm_ux = (fx_v >= 0.0f) ? thm_self : thm_xp; \
                    float thm_uy = (fy_v >= 0.0f) ? thm_self : thm_yp; \
                    th_x_ws3 += w_upw * (thm_ux - th_x_ws3); \
                    th_y_ws3 += w_upw * (thm_uy - th_y_ws3); \
                } \
                sm_fx[fx_off + ly * 9u + (lx + 1u)] = fx_v; \
                sm_fThx[fx_off + ly * 9u + (lx + 1u)] = fx_v * th_x_ws3; \
                sm_fy[fy_off + (ly + 1u) * 8u + lx] = fy_v; \
                sm_fThy[fy_off + (ly + 1u) * 8u + lx] = fy_v * th_y_ws3; \
                if (accum == 1u) { \
                    fx_acc[idx] = fx_v * flux_scale; \
                    fy_acc[idx] = fy_v * flux_scale; \
                } else if (accum == 2u) { \
                    fx_acc[idx] += fx_v * flux_scale; \
                    fy_acc[idx] += fy_v * flux_scale; \
                } \
            } \
            if ((h_f_pk & 0x80000000u) != 0u) { \
                bool h_f_is_y = (h_f_pk & 0x40000000u) != 0u; \
                uint h_f_dph = (h_f_pk >> 18u) & 0x3Fu; \
                uint h_f_dp0 = (h_f_pk >> 12u) & 0x3Fu; \
                uint h_f_sm = h_f_pk & 0xFFFu; \
                uint ih = kM + base_col + h_f_loc; \
                uint ih_s = kMs + base_col_s + h_f_loc; \
                float dp_h = sm_p[p_off + h_f_dph]; \
                float dp_0 = sm_p[p_off + h_f_dp0]; \
                float2 uv2_h = uv_tot2[ih_s]; \
                float4 ca_h = unpack_h4(c_anom_h4[ih_s]); \
                float2 ts_th_h = unpack_h2(th_slow_h4[ih_s].x); \
                float uv_adv = h_f_is_y ? uv2_h.y : uv2_h.x; \
                float ca_inv = h_f_is_y ? ca_h.w : ca_h.z; \
                float ca_r = h_f_is_y ? ca_h.y : ca_h.x; \
                float th_s = h_f_is_y ? ts_th_h.y : ts_th_h.x; \
                float inv_d_h = h_f_is_y ? inv_dy : inv_dx; \
                float u_ih = 0.0f; \
                float v_ih = 0.0f; \
                if (fp16_in) { \
                    float2 uv_dh = unpack_h2(((device const uint*)u_cur)[ih]); \
                    u_ih = uv_dh.x + u_ref; \
                    v_ih = uv_dh.y + v_ref; \
                } else { \
                    u_ih = u_cur[ih]; \
                    v_ih = v_cur[ih]; \
                } \
                float u0_h = h_f_is_y ? v_ih : u_ih; \
                float u1_h = u0_h + dt_ac * (uv_adv - (dp_0 - dp_h) * (inv_d_h * ((1.0f + ca_inv) / r_ref))); \
                float f_h = (r_ref * (1.0f + ca_r)) * (1.10f * u1_h - 0.10f * u0_h); \
                float th_face_h = th_ref * (1.0f + th_s); \
                if (dtau_f > 0.0f) { \
                    float c_l1_h = (fabs(u_ih) * inv_dx + fabs(v_ih) * inv_dy) * dtau_f; \
                    float w_upw_h = min(1.0f, max(0.0f, (c_l1_h - 0.80f) * 2.5f)); \
                    float thm_h_l = sm_thm[p_off + h_f_dph]; \
                    float thm_0_r = sm_thm[p_off + h_f_dp0]; \
                    float thm_up_h = (f_h >= 0.0f) ? thm_h_l : thm_0_r; \
                    th_face_h += w_upw_h * (thm_up_h - th_face_h); \
                } \
                if (h_f_is_y) { \
                    sm_fy[fy_off + h_f_sm] = f_h; \
                    sm_fThy[fy_off + h_f_sm] = f_h * th_face_h; \
                } else { \
                    sm_fx[fx_off + h_f_sm] = f_h; \
                    sm_fThx[fx_off + h_f_sm] = f_h * th_face_h; \
                } \
            } \
        } \
        AOBA_WARP_SYNC(); \
        if (in_part && active) { \
            float fx_0 = sm_fx[fx_off + ly * 9u + (lx + 1u)]; \
            float fx_m = sm_fx[fx_off + ly * 9u + lx]; \
            float fy_0 = sm_fy[fy_off + (ly + 1u) * 8u + lx]; \
            float fy_m = sm_fy[fy_off + ly * 8u + lx]; \
            float div_h_rho = (fx_0 - fx_m) * inv_dx + (fy_0 - fy_m) * inv_dy; \
            float fThx_0 = sm_fThx[fx_off + ly * 9u + (lx + 1u)]; \
            float fThx_m = sm_fThx[fx_off + ly * 9u + lx]; \
            float fThy_0 = sm_fThy[fy_off + (ly + 1u) * 8u + lx]; \
            float fThy_m = sm_fThy[fy_off + ly * 8u + lx]; \
            float div_h_Thm = (fThx_0 - fThx_m) * inv_dx + (fThy_0 - fThy_m) * inv_dy; \
            float r_next = 1.0f; \
            float T_next = 300.0f; \
            float thm_kp = 300.0f; \
            float2 tl_next = float2(0.0f, 0.0f); \
            float fz_old_above = 0.0f; \
            float thm_w_above = 0.0f; \
            float rr_above = 1.0f; \
            if (k + 1u < K) { \
                uint idx_p = (k + 1u) * M + tid; \
                uint idx_p_s = (k + 1u) * M_s + tid_s; \
                tl_next = th_lin2[idx_p_s]; \
                float r_sc_kp = prep_scale[(k + 1u) * n_col + col]; \
                float th_sc_kp = prep_scale[(K + k + 1u) * n_col + col]; \
                if (fp16_in) { \
                    float2 rT_kp = unpack_h2(((device const uint*)rho_cur)[idx_p]); \
                    r_next = r_sc_kp * (1.0f + rT_kp.x); \
                    T_next = fma(rT_kp.y, r_sc_kp * th_sc_kp, tl_next.y); \
                } else { \
                    r_next = rho_cur[idx_p]; \
                    T_next = Thm_cur[idx_p]; \
                } \
                thm_kp = T_next / max(r_next, 1.0e-8f); \
                float w_up = fp16_in ? h2f(((device const half*)w_cur)[idx_p]) : w_cur[idx_p]; \
                float rw_ref_k = 0.5f * (r_ref + r_sc_kp); \
                uint2 hh_up_u = hevi_w_h4[idx_s]; \
                float2 hh_up = unpack_h2(hh_up_u.x); \
                fz_old_above = (rw_ref_k * (1.0f + hh_up.x)) * w_up; \
                rr_above = u32_to_f32(hh_up_u.y); \
                float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f); \
                float dz_wu = dz_w_int[k * dz_cols + col_dz]; \
                float cfl_up = fabs(w_up) * (dt_ac / max(dz_wu, 1.0f)); \
                float beta_up = min(1.0f, max(0.0f, (cfl_up - 0.15f) * 4.0f)); \
                thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k); \
            } \
            float dz_val = dz_c[k * dz_cols + col_dz]; \
            float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val); \
            float T_dag = T_cur + dt_ac * (-div_h_Thm - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val + tTh_v); \
            uint sr_d = (USE_SMEM_DAG) ? 0u : s; \
            uint sr_a = (USE_SMEM_ALPHA) ? 0u : s; \
            if (USE_SMEM_DAG) { \
                sm_work[(USE_SMEM_DAG) ? (s * ((N_WZ) * 32u) + ltid) : 0u] = r_dag; \
                sm_work[(USE_SMEM_DAG) ? (((S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] = T_dag; \
            } else { \
                r_dag_r[sr_d] = r_dag; \
                T_dag_r[sr_d] = T_dag; \
            } \
            float T_blend = (1.0f - beta) * T_cur + beta * T_dag; \
            float dp_blend = tl_cur.x * (T_blend - tl_cur.y); \
            float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load_v; \
            if (s == 0u) { \
                dp_blend_0 = dp_blend; \
                rtot_blend_0 = rtot_blend; \
            } else { \
                uint um = k - 1u; \
                uint idx_ms = um * M_s + tid_s; \
                float4 hb = hevi_w_f4[idx_ms]; \
                float dz_wm = dz_w_int[um * dz_cols + col_dz]; \
                float dt_ac_cp = (dt_ac / dz_wm) * rr_below; \
                float dt_ac_cg = (0.5f * dt_ac * gravity) * rr_below; \
                float rhs_m = hb.x \
                            - dt_ac_cp * (dp_blend - dp_blend_prev) \
                            - dt_ac_cg * (rtot_blend + rtot_blend_prev) \
                            - (dt_ac * sponge_w[um]) * fz_old_below; \
                if (USE_SMEM_ALPHA) { \
                    sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] = rhs_m * hb.w; \
                } else { \
                    alpha_r[sr_a] = rhs_m * hb.w; \
                    beta_r[sr_a] = hb.y; \
                    gamma_r[sr_a] = hb.z; \
                } \
            } \
            dp_blend_prev = dp_blend; \
            rtot_blend_prev = rtot_blend; \
            fz_old_below = fz_old_above; \
            thm_w_below = thm_w_above; \
            rr_below = rr_above; \
            r_cur = r_next; \
            T_cur = T_next; \
            thm_k = thm_kp; \
            tl_cur = tl_next; \
        } \
        AOBA_WARP_SYNC(); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    sm_p[ltid] = dp_blend_prev; \
    sm_fx[ltid] = rtot_blend_prev; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (active && lz > 0u && k0 < K) { \
        uint prev_u = (lz - 1u) * 32u + h_id; \
        float dp_p = sm_p[prev_u]; \
        float rt_p = sm_fx[prev_u]; \
        uint um0 = k0 - 1u; \
        uint idx_ms0 = um0 * M_s + tid_s; \
        float4 hf = hevi_w_f4[idx_ms0]; \
        float dz_wm0 = dz_w_int[um0 * dz_cols + col_dz]; \
        float dt_ac_cp0 = (dt_ac / dz_wm0) * rr_k0_below; \
        float dt_ac_cg0 = (0.5f * dt_ac * gravity) * rr_k0_below; \
        float rhs_m0 = hf.x \
                     - dt_ac_cp0 * (dp_blend_0 - dp_p) \
                     - dt_ac_cg0 * (rtot_blend_0 + rt_p) \
                     - (dt_ac * sponge_w[um0]) * fz_old_k0_below; \
        if (USE_SMEM_ALPHA) { \
            sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX)) * ((N_WZ) * 32u) + ltid) : 0u] = rhs_m0 * hf.w; \
        } else { \
            alpha_r[0] = rhs_m0 * hf.w; \
            beta_r[0] = hf.y; \
            gamma_r[0] = hf.z; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float A_loc = 1.0f; \
    float B_loc = 0.0f; \
    AOBA_UNROLL \
    for (uint s = 0u; s < (S_MAX); ++s) { \
        uint k = k0 + s; \
        uint sr = (USE_SMEM_ALPHA) ? 0u : s; \
        if (active && k >= 1u && k < k1) { \
            float b_s = (USE_SMEM_ALPHA) ? hevi_w_f4[(k - 1u) * M_s + tid_s].y : beta_r[sr]; \
            float a_s = (USE_SMEM_ALPHA) ? sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] : alpha_r[sr]; \
            A_loc = b_s * A_loc; \
            B_loc = fma(b_s, B_loc, a_s); \
        } \
    } \
    sm_p[ltid] = A_loc; \
    sm_fx[ltid] = B_loc; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float d_run = 0.0f; \
    for (uint p = 0u; p < lz; ++p) { \
        uint up = p * 32u + h_id; \
        d_run = fma(sm_p[up], d_run, sm_fx[up]); \
    } \
    AOBA_UNROLL \
    for (uint s = 0u; s < (S_MAX); ++s) { \
        uint k = k0 + s; \
        uint sr = (USE_SMEM_ALPHA) ? 0u : s; \
        if (active && k >= 1u && k < k1) { \
            float b_s = (USE_SMEM_ALPHA) ? hevi_w_f4[(k - 1u) * M_s + tid_s].y : beta_r[sr]; \
            float a_s = (USE_SMEM_ALPHA) ? sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] : alpha_r[sr]; \
            d_run = fma(b_s, d_run, a_s); \
            if (USE_SMEM_ALPHA) { \
                sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] = d_run; \
            } else { \
                alpha_r[sr] = d_run; \
            } \
        } else if (!(USE_SMEM_ALPHA)) { \
            alpha_r[sr] = 0.0f; \
        } \
    } \
    float C_loc = 1.0f; \
    float D_loc = 0.0f; \
    AOBA_UNROLL \
    for (int si = int(S_MAX) - 1; si >= 0; --si) { \
        uint s = uint(si); \
        uint sr = (USE_SMEM_ALPHA) ? 0u : s; \
        uint k = k0 + s; \
        if (active && k >= 1u && k < k1) { \
            float g_s = (USE_SMEM_ALPHA) ? hevi_w_f4[(k - 1u) * M_s + tid_s].z : gamma_r[sr]; \
            float a_s = (USE_SMEM_ALPHA) ? sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] : alpha_r[sr]; \
            C_loc = g_s * C_loc; \
            D_loc = fma(g_s, D_loc, a_s); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    sm_p[ltid] = C_loc; \
    sm_fx[ltid] = D_loc; \
    sm_fy[ltid] = (active && lz > 0u && k0 < K) ? thm_w_k0_below : 0.0f; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (active && k0 < K) { \
        if (lz == 0u) { \
            if (fp16_out) { \
                ((device half*)w_nxt)[tid] = f2h(0.0f); \
                ((device half*)w_nxt)[K * M + tid] = f2h(0.0f); \
            } else { \
                w_nxt[tid] = 0.0f; \
                w_nxt[K * M + tid] = 0.0f; \
            } \
            if (accum == 1u) { \
                fz_acc[tid] = 0.0f; \
                fz_acc[K * M + tid] = 0.0f; \
            } \
        } \
        float dfz_above = 0.0f; \
        for (int pi = int(N_WZ) - 1; pi > int(lz); --pi) { \
            uint up = uint(pi) * 32u + h_id; \
            dfz_above = fma(sm_p[up], dfz_above, sm_fx[up]); \
        } \
        float thm_w_above = (k1 < K && lz + 1u < (N_WZ)) ? sm_fy[(lz + 1u) * 32u + h_id] : 0.0f; \
        AOBA_UNROLL \
        for (int si = int(S_MAX) - 1; si >= 0; --si) { \
            uint s = uint(si); \
            uint sr_d = (USE_SMEM_DAG) ? 0u : s; \
            uint sr_a = (USE_SMEM_ALPHA) ? 0u : s; \
            uint k = k0 + s; \
            if (k < k1) { \
                uint idx_l = k * M + tid; \
                float dfz_below = 0.0f; \
                float thm_w_below_v = 0.0f; \
                if (k >= 1u) { \
                    float2 hh_m = unpack_h2(hevi_w_h4[(k - 1u) * M_s + tid_s].x); \
                    float rw_ref_m = 0.5f * (prep_scale[(k - 1u) * n_col + col] + prep_scale[k * n_col + col]); \
                    float thw_ref_m = 0.5f * (prep_scale[(K + k - 1u) * n_col + col] + prep_scale[(K + k) * n_col + col]); \
                    float rdw_m = rw_ref_m * (1.0f + hh_m.x); \
                    thm_w_below_v = thw_ref_m * (1.0f + hh_m.y); \
                    float g_s = (USE_SMEM_ALPHA) ? hevi_w_f4[(k - 1u) * M_s + tid_s].z : gamma_r[sr_a]; \
                    float a_s = (USE_SMEM_ALPHA) ? sm_work[(USE_SMEM_ALPHA) ? ((2u * (S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] : alpha_r[sr_a]; \
                    dfz_below = fma(g_s, dfz_above, a_s); \
                    float w_old_m = fp16_in ? h2f(((device const half*)w_cur)[idx_l]) : w_cur[idx_l]; \
                    float fz_old_m = rdw_m * w_old_m; \
                    float w_fin_m = (fz_old_m + dfz_below) / max(rdw_m, 1.0e-8f); \
                    if (fp16_out) { \
                        ((device half*)w_nxt)[idx_l] = f2h(w_fin_m); \
                    } else { \
                        w_nxt[idx_l] = w_fin_m; \
                    } \
                    if (accum == 1u) { \
                        fz_acc[idx_l] = (fz_old_m + beta * dfz_below) * flux_scale; \
                    } else if (accum == 2u) { \
                        fz_acc[idx_l] += (fz_old_m + beta * dfz_below) * flux_scale; \
                    } \
                } \
                float dz_val = dz_c[k * dz_cols + col_dz]; \
                float r_dv = (USE_SMEM_DAG) ? sm_work[(USE_SMEM_DAG) ? (s * ((N_WZ) * 32u) + ltid) : 0u] : r_dag_r[sr_d]; \
                float T_dv = (USE_SMEM_DAG) ? sm_work[(USE_SMEM_DAG) ? (((S_MAX) + s) * ((N_WZ) * 32u) + ltid) : 0u] : T_dag_r[sr_d]; \
                float r_fin = max(r_dv - beta * dt_ac * (dfz_above - dfz_below) / dz_val, 1.0e-8f); \
                float T_fin = T_dv - beta * dt_ac * (thm_w_above * dfz_above - thm_w_below_v * dfz_below) / dz_val; \
                if (fp16_out) { \
                    float r_sc_l = prep_scale[k * n_col + col]; \
                    float th_sc_l = prep_scale[(K + k) * n_col + col]; \
                    float T_ref_l = th_lin2[k * M_s + tid_s].y; \
                    ((device uint*)rho_nxt)[idx_l] = pack_h2((r_fin - r_sc_l) / r_sc_l, (T_fin - T_ref_l) / (r_sc_l * th_sc_l)); \
                } else { \
                    rho_nxt[idx_l] = r_fin; \
                    Thm_nxt[idx_l] = T_fin; \
                } \
                dfz_above = dfz_below; \
                thm_w_above = thm_w_below_v; \
            } \
        } \
    }

#define AOBA_CRM_FAST_UV_HEVI_TILE8X4X8_BODY(S_MAX) AOBA_CRM_FAST_UV_HEVI_TILE8X4_BODY(8u, S_MAX, 0, 0)

kernel void crm_fast_uv_hevi_tile8x4x8(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[480];
    threadgroup float sm_thm[480];
    threadgroup float sm_fx[288];
    threadgroup float sm_fThx[288];
    threadgroup float sm_fy[320];
    threadgroup float sm_fThy[320];
    threadgroup float sm_work[1];
    AOBA_CRM_FAST_UV_HEVI_TILE8X4X8_BODY(6u)
}

kernel void crm_fast_uv_hevi_tile8x4x8_64(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[480];
    threadgroup float sm_thm[480];
    threadgroup float sm_fx[288];
    threadgroup float sm_fThx[288];
    threadgroup float sm_fy[320];
    threadgroup float sm_fThy[320];
    threadgroup float sm_work[1];
    AOBA_CRM_FAST_UV_HEVI_TILE8X4_BODY(8u, 8u, 0, 0)
}

kernel void crm_fast_uv_hevi_tile8x4x12(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[720];
    threadgroup float sm_thm[720];
    threadgroup float sm_fx[432];
    threadgroup float sm_fThx[432];
    threadgroup float sm_fy[480];
    threadgroup float sm_fThy[480];
    threadgroup float sm_work[1];
    AOBA_CRM_FAST_UV_HEVI_TILE8X4_BODY(12u, 4u, 0, 0)
}

kernel void crm_fast_uv_hevi_tile8x4x16(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[960];
    threadgroup float sm_thm[960];
    threadgroup float sm_fx[576];
    threadgroup float sm_fThx[576];
    threadgroup float sm_fy[640];
    threadgroup float sm_fThy[640];
    threadgroup float sm_work[2 * 3 * 512];
    AOBA_CRM_FAST_UV_HEVI_TILE8X4_BODY(16u, 3u, 1, 0)
}

#define AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(N_WZ, S_MAX, USE_SMEM_DAG, USE_SMEM_ALPHA) \
    uint K = uint(u_dim.x); \
    uint n_col = uint(u_dim.y); \
    uint ny = uint(u_dim.z); \
    uint nx = uint(u_dim.w); \
    uint dz_cols = uint(u_flg.x); \
    uint acc_raw = uint(u_flg.y); \
    uint accum = acc_raw & 3u; \
    bool fp16_in = (acc_raw & 4u) != 0u; \
    bool fp16_out = (acc_raw & 8u) != 0u; \
    uint col_0 = (u_flg.w > 0ul) ? uint(u_flg.z) : 0u; \
    uint cur_b = (u_flg.w > 0ul) ? uint(u_flg.w) : n_col; \
    uint stride_c = ny * nx; \
    uint M = n_col * stride_c; \
    uint M_s = cur_b * stride_c; \
    if (K < 2u || K > (N_WZ) * (S_MAX) || nx < 2u || ny < 2u) return; \
    uint tiles_x = (nx + 7u) >> 3u; \
    uint tiles_y = (ny + 7u) >> 3u; \
    uint tiles_per_col = tiles_x * tiles_y; \
    uint col_loc = tg_id / tiles_per_col; \
    if (col_loc >= cur_b) return; \
    uint col = col_0 + col_loc; \
    if (col >= n_col) return; \
    uint t_rem = tg_id - col_loc * tiles_per_col; \
    uint ty = t_rem / tiles_x; \
    uint tx = t_rem - ty * tiles_x; \
    uint tx0 = tx * 8u; \
    uint ty0 = ty * 8u; \
    uint tw = min(8u, nx - tx0); \
    uint th = min(8u, ny - ty0); \
    uint h_id = ltid & 63u; \
    uint lz = ltid >> 6u; \
    uint lx = h_id & 7u; \
    uint ly = h_id >> 3u; \
    bool active = (lx < tw) && (ly < th); \
    uint base_col = col * stride_c; \
    uint base_col_s = col_loc * stride_c; \
    uint col_dz = (dz_cols > 1u) ? col : 0u; \
    uint tid_loc = active ? ((ty0 + ly) * nx + (tx0 + lx)) : 0u; \
    uint tid = base_col + tid_loc; \
    uint tid_s = base_col_s + tid_loc; \
    uint ix_l = (tx0 > 0u) ? (tx0 - 1u) : (nx - 1u); \
    uint ix_r = (tx0 + tw < nx) ? (tx0 + tw) : 0u; \
    uint iy_b = (ty0 > 0u) ? (ty0 - 1u) : (ny - 1u); \
    uint iy_t = (ty0 + th < ny) ? (ty0 + th) : 0u; \
    uint tid_l_loc = (h_id < th) ? ((ty0 + h_id) * nx + ix_l) : 0u; \
    uint tid_r_loc = (h_id >= 8u && (h_id - 8u) < th) ? ((ty0 + (h_id - 8u)) * nx + ix_r) : 0u; \
    uint tid_b_loc = (h_id >= 16u && (h_id - 16u) < tw) ? (iy_b * nx + (tx0 + (h_id - 16u))) : 0u; \
    uint tid_t_loc = (h_id >= 24u && (h_id - 24u) < tw) ? (iy_t * nx + (tx0 + (h_id - 24u))) : 0u; \
    uint h_p_pk = 0u; \
    if (h_id < 8u && h_id < th) { \
        h_p_pk = 0x80000000u | (((h_id + 1u) * 10u) << 24u) | tid_l_loc; \
    } else if (h_id >= 8u && h_id < 16u && (h_id - 8u) < th) { \
        uint hs = h_id - 8u; \
        h_p_pk = 0x80000000u | (((hs + 1u) * 10u + (tw + 1u)) << 24u) | tid_r_loc; \
    } else if (h_id >= 16u && h_id < 24u && (h_id - 16u) < tw) { \
        uint hs = h_id - 16u; \
        h_p_pk = 0x80000000u | ((hs + 1u) << 24u) | tid_b_loc; \
    } else if (h_id >= 24u && h_id < 32u && (h_id - 24u) < tw) { \
        uint hs = h_id - 24u; \
        h_p_pk = 0x80000000u | (((th + 1u) * 10u + hs + 1u) << 24u) | tid_t_loc; \
    } \
    uint h_f_pk = 0u; \
    uint h_f_loc = 0u; \
    if (h_id < 8u && h_id < th) { \
        uint dph = (h_id + 1u) * 10u; \
        h_f_loc = tid_l_loc; \
        h_f_pk = 0x80000000u | (dph << 21u) | ((dph + 1u) << 14u) | (h_id * 9u); \
    } else if (h_id >= 8u && h_id < 16u && (h_id - 8u) < tw) { \
        uint hs = h_id - 8u; \
        h_f_loc = iy_b * nx + (tx0 + hs); \
        h_f_pk = 0x80000000u | 0x40000000u | ((hs + 1u) << 21u) | ((10u + hs + 1u) << 14u) | hs; \
    } \
    float dt_ac = f_p0.x; \
    float beta = f_p0.y; \
    float gravity = f_p0.z; \
    float inv_dx = f_p1.x; \
    float inv_dy = f_p1.y; \
    float flux_scale = f_p1.z; \
    float dtau_f = f_p1.w; \
    uint S = (K + (N_WZ) - 1u) / (N_WZ); \
    uint k0 = lz * S; \
    uint k1 = min(K, k0 + S); \
    uint p_off = lz * 100u; \
    uint f_off = lz * 72u; \
    float alpha_r[(USE_SMEM_ALPHA) ? 1 : (S_MAX)]; \
    if (!(USE_SMEM_ALPHA)) { \
        AOBA_UNROLL \
        for (uint s = 0u; s < (S_MAX); ++s) { \
            alpha_r[s] = 0.0f; \
        } \
    } \
    float r_dag_r[(USE_SMEM_DAG) ? 1 : (S_MAX)]; \
    float T_dag_r[(USE_SMEM_DAG) ? 1 : (S_MAX)]; \
    float beta_r[(USE_SMEM_DAG) ? 1 : (S_MAX)]; \
    float gamma_r[(USE_SMEM_DAG) ? 1 : (S_MAX)]; \
    if (!(USE_SMEM_DAG)) { \
        AOBA_UNROLL \
        for (uint s = 0u; s < (S_MAX); ++s) { \
            r_dag_r[s] = 1.0f; \
            T_dag_r[s] = 300.0f; \
            beta_r[s] = 1.0f; \
            gamma_r[s] = 1.0f; \
        } \
    } \
    float dp_blend_prev = 0.0f; \
    float rtot_blend_prev = 0.0f; \
    float fz_old_below = 0.0f; \
    float thm_w_below = 0.0f; \
    float rr_below = 1.0f; \
    float r_cur = 1.0f; \
    float T_cur = 300.0f; \
    float thm_k = 300.0f; \
    if (active && k0 < K) { \
        uint idx0 = k0 * M + tid; \
        float2 tl0 = th_lin2[k0 * M_s + tid_s]; \
        if (fp16_in) { \
            float r_sc0 = prep_scale[k0 * n_col + col]; \
            float th_sc0 = prep_scale[(K + k0) * n_col + col]; \
            float2 rT0 = unpack_h2(((device const uint*)rho_cur)[idx0]); \
            r_cur = r_sc0 * (1.0f + rT0.x); \
            T_cur = fma(rT0.y, r_sc0 * th_sc0, tl0.y); \
        } else { \
            r_cur = rho_cur[idx0]; \
            T_cur = Thm_cur[idx0]; \
        } \
        thm_k = T_cur / max(r_cur, 1.0e-8f); \
        if (k0 > 0u) { \
            uint idx_m1 = (k0 - 1u) * M + tid; \
            uint idx_m1_s = (k0 - 1u) * M_s + tid_s; \
            float r_m1 = 1.0f; \
            float T_m1 = 300.0f; \
            float r_sc_m1 = prep_scale[(k0 - 1u) * n_col + col]; \
            float th_sc_m1 = prep_scale[(K + k0 - 1u) * n_col + col]; \
            if (fp16_in) { \
                float2 tl_m1 = th_lin2[idx_m1_s]; \
                float2 rT_m1 = unpack_h2(((device const uint*)rho_cur)[idx_m1]); \
                r_m1 = r_sc_m1 * (1.0f + rT_m1.x); \
                T_m1 = fma(rT_m1.y, r_sc_m1 * th_sc_m1, tl_m1.y); \
            } else { \
                r_m1 = rho_cur[idx_m1]; \
                T_m1 = Thm_cur[idx_m1]; \
            } \
            float thm_m1 = T_m1 / max(r_m1, 1.0e-8f); \
            float w_k0 = fp16_in ? h2f(((device const half*)w_cur)[idx0]) : w_cur[idx0]; \
            uint2 hh_m1_u = hevi_w_h4[idx_m1_s]; \
            float2 hh_m1 = unpack_h2(hh_m1_u.x); \
            float rw_ref_m1 = 0.5f * (r_sc_m1 + prep_scale[k0 * n_col + col]); \
            fz_old_below = (rw_ref_m1 * (1.0f + hh_m1.x)) * w_k0; \
            rr_below = u32_to_f32(hh_m1_u.y); \
            float sgn_dn = (w_k0 > 0.0f) ? 1.0f : ((w_k0 < 0.0f) ? -1.0f : 0.0f); \
            float dz_wd = dz_w_int[(k0 - 1u) * dz_cols + col_dz]; \
            float cfl_dn = fabs(w_k0) * (dt_ac / max(dz_wd, 1.0f)); \
            float beta_dn = min(1.0f, max(0.0f, (cfl_dn - 0.15f) * 4.0f)); \
            thm_w_below = 0.5f * (thm_m1 + thm_k) - 0.5f * beta_dn * sgn_dn * (thm_k - thm_m1); \
        } \
    } \
    float dp_blend_0 = 0.0f; \
    float rtot_blend_0 = 0.0f; \
    AOBA_UNROLL \
    for (uint s = 0u; s < (S_MAX); ++s) { \
        uint k = k0 + s; \
        bool in_part = (k < k1); \
        uint kM = k * M; \
        uint kMs = k * M_s; \
        uint idx = kM + tid; \
        uint idx_s = kMs + tid_s; \
        float2 tl_cur = (in_part && active) ? th_lin2[idx_s] : float2(0.0f, 0.0f); \
        float r_ref = in_part ? prep_scale[k * n_col + col] : 1.0f; \
        float th_ref = in_part ? prep_scale[(K + k) * n_col + col] : 300.0f; \
        float u_ref = in_part ? prep_scale[(2u * K + k) * n_col + col] : 0.0f; \
        float v_ref = in_part ? prep_scale[(3u * K + k) * n_col + col] : 0.0f; \
        if (in_part) { \
            if (active) { \
                sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)] = tl_cur.x * (T_cur - tl_cur.y); \
                sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)] = thm_k; \
            } \
            if ((h_p_pk & 0x80000000u) != 0u) { \
                uint h_p_loc = h_p_pk & 0x00FFFFFFu; \
                uint h_p_sm = (h_p_pk >> 24u) & 0x7Fu; \
                uint idx_hp = kM + base_col + h_p_loc; \
                float2 tl = th_lin2[kMs + base_col_s + h_p_loc]; \
                float r_hp = 1.0f; \
                float Thm_hp = 300.0f; \
                if (fp16_in) { \
                    float2 rT_hp = unpack_h2(((device const uint*)rho_cur)[idx_hp]); \
                    r_hp = r_ref * (1.0f + rT_hp.x); \
                    Thm_hp = fma(rT_hp.y, r_ref * th_ref, tl.y); \
                } else { \
                    r_hp = rho_cur[idx_hp]; \
                    Thm_hp = Thm_cur[idx_hp]; \
                } \
                sm_p[p_off + h_p_sm] = tl.x * (Thm_hp - tl.y); \
                sm_thm[p_off + h_p_sm] = Thm_hp / max(r_hp, 1.0e-8f); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (in_part) { \
            if (active) { \
                float dp_self = sm_p[p_off + (ly + 1u) * 10u + (lx + 1u)]; \
                float dp_xp   = sm_p[p_off + (ly + 1u) * 10u + (lx + 2u)]; \
                float dp_yp   = sm_p[p_off + (ly + 2u) * 10u + (lx + 1u)]; \
                float2 uv2 = uv_tot2[idx_s]; \
                float4 ca = unpack_h4(c_anom_h4[idx_s]); \
                float2 ts_th = unpack_h2(th_slow_h4[idx_s].x); \
                float u0_v = 0.0f; \
                float v0_v = 0.0f; \
                if (fp16_in) { \
                    float2 uv_d = unpack_h2(((device const uint*)u_cur)[idx]); \
                    u0_v = uv_d.x + u_ref; \
                    v0_v = uv_d.y + v_ref; \
                } else { \
                    u0_v = u_cur[idx]; \
                    v0_v = v_cur[idx]; \
                } \
                float u1_v = u0_v + dt_ac * (uv2.x - (dp_xp - dp_self) * (inv_dx * ((1.0f + ca.z) / r_ref))); \
                float v1_v = v0_v + dt_ac * (uv2.y - (dp_yp - dp_self) * (inv_dy * ((1.0f + ca.w) / r_ref))); \
                float fx_v = (r_ref * (1.0f + ca.x)) * (1.10f * u1_v - 0.10f * u0_v); \
                float fy_v = (r_ref * (1.0f + ca.y)) * (1.10f * v1_v - 0.10f * v0_v); \
                if (fp16_out) { \
                    ((device uint*)u_nxt)[idx] = pack_h2(u1_v - u_ref, v1_v - v_ref); \
                } else { \
                    u_nxt[idx] = u1_v; \
                    v_nxt[idx] = v1_v; \
                } \
                float th_x_ws3 = th_ref * (1.0f + ts_th.x); \
                float th_y_ws3 = th_ref * (1.0f + ts_th.y); \
                if (dtau_f > 0.0f) { \
                    float c_l1 = (fabs(u0_v) * inv_dx + fabs(v0_v) * inv_dy) * dtau_f; \
                    float w_upw = min(1.0f, max(0.0f, (c_l1 - 0.80f) * 2.5f)); \
                    float thm_self = sm_thm[p_off + (ly + 1u) * 10u + (lx + 1u)]; \
                    float thm_xp = sm_thm[p_off + (ly + 1u) * 10u + (lx + 2u)]; \
                    float thm_yp = sm_thm[p_off + (ly + 2u) * 10u + (lx + 1u)]; \
                    float thm_ux = (fx_v >= 0.0f) ? thm_self : thm_xp; \
                    float thm_uy = (fy_v >= 0.0f) ? thm_self : thm_yp; \
                    th_x_ws3 += w_upw * (thm_ux - th_x_ws3); \
                    th_y_ws3 += w_upw * (thm_uy - th_y_ws3); \
                } \
                sm_fx[f_off + ly * 9u + (lx + 1u)] = fx_v; \
                sm_fThx[f_off + ly * 9u + (lx + 1u)] = fx_v * th_x_ws3; \
                sm_fy[f_off + (ly + 1u) * 8u + lx] = fy_v; \
                sm_fThy[f_off + (ly + 1u) * 8u + lx] = fy_v * th_y_ws3; \
                if (accum == 1u) { \
                    fx_acc[idx] = fx_v * flux_scale; \
                    fy_acc[idx] = fy_v * flux_scale; \
                } else if (accum == 2u) { \
                    fx_acc[idx] += fx_v * flux_scale; \
                    fy_acc[idx] += fy_v * flux_scale; \
                } \
            } \
            if ((h_f_pk & 0x80000000u) != 0u) { \
                bool h_f_is_y = (h_f_pk & 0x40000000u) != 0u; \
                uint h_f_dph = (h_f_pk >> 21u) & 0x7Fu; \
                uint h_f_dp0 = (h_f_pk >> 14u) & 0x7Fu; \
                uint h_f_sm = h_f_pk & 0x3FFFu; \
                uint ih = kM + base_col + h_f_loc; \
                uint ih_s = kMs + base_col_s + h_f_loc; \
                float dp_h = sm_p[p_off + h_f_dph]; \
                float dp_0 = sm_p[p_off + h_f_dp0]; \
                float2 uv2_h = uv_tot2[ih_s]; \
                float4 ca_h = unpack_h4(c_anom_h4[ih_s]); \
                float2 ts_th_h = unpack_h2(th_slow_h4[ih_s].x); \
                float uv_adv = h_f_is_y ? uv2_h.y : uv2_h.x; \
                float ca_inv = h_f_is_y ? ca_h.w : ca_h.z; \
                float ca_r = h_f_is_y ? ca_h.y : ca_h.x; \
                float th_s = h_f_is_y ? ts_th_h.y : ts_th_h.x; \
                float inv_d_h = h_f_is_y ? inv_dy : inv_dx; \
                float u_ih = 0.0f; \
                float v_ih = 0.0f; \
                if (fp16_in) { \
                    float2 uv_dh = unpack_h2(((device const uint*)u_cur)[ih]); \
                    u_ih = uv_dh.x + u_ref; \
                    v_ih = uv_dh.y + v_ref; \
                } else { \
                    u_ih = u_cur[ih]; \
                    v_ih = v_cur[ih]; \
                } \
                float u0_h = h_f_is_y ? v_ih : u_ih; \
                float u1_h = u0_h + dt_ac * (uv_adv - (dp_0 - dp_h) * (inv_d_h * ((1.0f + ca_inv) / r_ref))); \
                float f_h = (r_ref * (1.0f + ca_r)) * (1.10f * u1_h - 0.10f * u0_h); \
                float th_face_h = th_ref * (1.0f + th_s); \
                if (dtau_f > 0.0f) { \
                    float c_l1_h = (fabs(u_ih) * inv_dx + fabs(v_ih) * inv_dy) * dtau_f; \
                    float w_upw_h = min(1.0f, max(0.0f, (c_l1_h - 0.80f) * 2.5f)); \
                    float thm_h_l = sm_thm[p_off + h_f_dph]; \
                    float thm_0_r = sm_thm[p_off + h_f_dp0]; \
                    float thm_up_h = (f_h >= 0.0f) ? thm_h_l : thm_0_r; \
                    th_face_h += w_upw_h * (thm_up_h - th_face_h); \
                } \
                if (h_f_is_y) { \
                    sm_fy[f_off + h_f_sm] = f_h; \
                    sm_fThy[f_off + h_f_sm] = f_h * th_face_h; \
                } else { \
                    sm_fx[f_off + h_f_sm] = f_h; \
                    sm_fThx[f_off + h_f_sm] = f_h * th_face_h; \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (in_part && active) { \
            float fx_0 = sm_fx[f_off + ly * 9u + (lx + 1u)]; \
            float fx_m = sm_fx[f_off + ly * 9u + lx]; \
            float fy_0 = sm_fy[f_off + (ly + 1u) * 8u + lx]; \
            float fy_m = sm_fy[f_off + ly * 8u + lx]; \
            float div_h_rho = (fx_0 - fx_m) * inv_dx + (fy_0 - fy_m) * inv_dy; \
            float fThx_0 = sm_fThx[f_off + ly * 9u + (lx + 1u)]; \
            float fThx_m = sm_fThx[f_off + ly * 9u + lx]; \
            float fThy_0 = sm_fThy[f_off + (ly + 1u) * 8u + lx]; \
            float fThy_m = sm_fThy[f_off + ly * 8u + lx]; \
            float div_h_Thm = (fThx_0 - fThx_m) * inv_dx + (fThy_0 - fThy_m) * inv_dy; \
            float r_next = 1.0f; \
            float T_next = 300.0f; \
            float thm_kp = 300.0f; \
            float fz_old_above = 0.0f; \
            float thm_w_above = 0.0f; \
            float rr_above = 1.0f; \
            if (k + 1u < K) { \
                uint idx_p = (k + 1u) * M + tid; \
                uint idx_p_s = (k + 1u) * M_s + tid_s; \
                r_next = rho_cur[idx_p]; \
                T_next = Thm_cur[idx_p]; \
                thm_kp = T_next / max(r_next, 1.0e-8f); \
                float w_up = w_cur[idx_p]; \
                float rw_ref_k = 0.5f * (r_ref + prep_scale[(k + 1u) * n_col + col]); \
                uint2 hh_up_u = hevi_w_h4[idx_s]; \
                float2 hh_up = unpack_h2(hh_up_u.x); \
                fz_old_above = (rw_ref_k * (1.0f + hh_up.x)) * w_up; \
                rr_above = u32_to_f32(hh_up_u.y); \
                float sgn_up = (w_up > 0.0f) ? 1.0f : ((w_up < 0.0f) ? -1.0f : 0.0f); \
                float dz_wu = dz_w_int[k * dz_cols + col_dz]; \
                float cfl_up = fabs(w_up) * (dt_ac / max(dz_wu, 1.0f)); \
                float beta_up = min(1.0f, max(0.0f, (cfl_up - 0.15f) * 4.0f)); \
                thm_w_above = 0.5f * (thm_k + thm_kp) - 0.5f * beta_up * sgn_up * (thm_kp - thm_k); \
            } \
            float dz_val = dz_c[k * dz_cols + col_dz]; \
            float tTh_v = u32_to_f32(th_slow_h4[idx_s].y); \
            float q_load_v = q_load[idx]; \
            float r_dag = r_cur - dt_ac * (div_h_rho + (fz_old_above - fz_old_below) / dz_val); \
            float T_dag = T_cur + dt_ac * (-div_h_Thm - (thm_w_above * fz_old_above - thm_w_below * fz_old_below) / dz_val + tTh_v); \
            if (USE_SMEM_DAG) { \
                uint dag_i = s * ((N_WZ) * 64u) + ltid; \
                sm_rdag[dag_i] = r_dag; \
                sm_Tdag[dag_i] = T_dag; \
            } else { \
                r_dag_r[s] = r_dag; \
                T_dag_r[s] = T_dag; \
            } \
            float T_blend = (1.0f - beta) * T_cur + beta * T_dag; \
            float dp_blend = tl_cur.x * (T_blend - tl_cur.y); \
            float rtot_blend = ((1.0f - beta) * r_cur + beta * r_dag) * q_load_v; \
            if (s == 0u) { \
                dp_blend_0 = dp_blend; \
                rtot_blend_0 = rtot_blend; \
            } else { \
                uint um = k - 1u; \
                uint idx_ms = um * M_s + tid_s; \
                float4 hb = hevi_w_f4[idx_ms]; \
                float dz_wm = dz_w_int[um * dz_cols + col_dz]; \
                float dt_ac_cp = (dt_ac / dz_wm) * rr_below; \
                float dt_ac_cg = (0.5f * dt_ac * gravity) * rr_below; \
                float rhs_m = hb.x \
                            - dt_ac_cp * (dp_blend - dp_blend_prev) \
                            - dt_ac_cg * (rtot_blend + rtot_blend_prev) \
                            - (dt_ac * sponge_w[um]) * fz_old_below; \
                if (USE_SMEM_ALPHA) { \
                    sm_alpha[s * ((N_WZ) * 64u) + ltid] = rhs_m * hb.w; \
                } else { \
                    alpha_r[s] = rhs_m * hb.w; \
                } \
                if (!(USE_SMEM_DAG)) { \
                    beta_r[s] = hb.y; \
                    gamma_r[s] = hb.z; \
                } \
            } \
            dp_blend_prev = dp_blend; \
            rtot_blend_prev = rtot_blend; \
            fz_old_below = fz_old_above; \
            thm_w_below = thm_w_above; \
            rr_below = rr_above; \
            r_cur = r_next; \
            T_cur = T_next; \
            thm_k = thm_kp; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    threadgroup float* sm_scan0 = sm_fx; \
    threadgroup float* sm_scan1 = sm_fThx; \
    threadgroup float* sm_scan2 = sm_fy; \
    sm_scan0[ltid] = dp_blend_prev; \
    sm_scan1[ltid] = rtot_blend_prev; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (active && lz > 0u && k0 < K) { \
        uint prev_u = (lz - 1u) * 64u + h_id; \
        float dp_p = sm_scan0[prev_u]; \
        float rt_p = sm_scan1[prev_u]; \
        uint um0 = k0 - 1u; \
        uint idx_ms0 = um0 * M_s + tid_s; \
        float4 hf = hevi_w_f4[idx_ms0]; \
        uint2 hh0_u = hevi_w_h4[idx_ms0]; \
        float2 hh0 = unpack_h2(hh0_u.x); \
        float rr0 = u32_to_f32(hh0_u.y); \
        float rw_ref0 = 0.5f * (prep_scale[um0 * n_col + col] + prep_scale[k0 * n_col + col]); \
        float w_k0_b = fp16_in ? h2f(((device const half*)w_cur)[k0 * M + tid]) : w_cur[k0 * M + tid]; \
        float fz0_b = (rw_ref0 * (1.0f + hh0.x)) * w_k0_b; \
        float dz_wm0 = dz_w_int[um0 * dz_cols + col_dz]; \
        float dt_ac_cp0 = (dt_ac / dz_wm0) * rr0; \
        float dt_ac_cg0 = (0.5f * dt_ac * gravity) * rr0; \
        float rhs_m0 = hf.x \
                     - dt_ac_cp0 * (dp_blend_0 - dp_p) \
                     - dt_ac_cg0 * (rtot_blend_0 + rt_p) \
                     - (dt_ac * sponge_w[um0]) * fz0_b; \
        if (USE_SMEM_ALPHA) { \
            sm_alpha[ltid] = rhs_m0 * hf.w; \
        } else { \
            alpha_r[0] = rhs_m0 * hf.w; \
        } \
        if (!(USE_SMEM_DAG)) { \
            beta_r[0] = hf.y; \
            gamma_r[0] = hf.z; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float A_loc = 1.0f; \
    float B_loc = 0.0f; \
    AOBA_UNROLL \
    for (uint s = 0u; s < (S_MAX); ++s) { \
        uint k = k0 + s; \
        if (k >= 1u && k < k1) { \
            float bv = (USE_SMEM_DAG) ? (active ? hevi_w_f4[(k - 1u) * M_s + tid_s].y : 1.0f) : beta_r[s]; \
            float av = (USE_SMEM_ALPHA) ? sm_alpha[s * ((N_WZ) * 64u) + ltid] : alpha_r[s]; \
            A_loc = bv * A_loc; \
            B_loc = fma(bv, B_loc, av); \
        } \
    } \
    sm_scan0[ltid] = A_loc; \
    sm_scan1[ltid] = B_loc; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float d_run = 0.0f; \
    for (uint p = 0u; p < lz; ++p) { \
        uint up = p * 64u + h_id; \
        d_run = fma(sm_scan0[up], d_run, sm_scan1[up]); \
    } \
    AOBA_UNROLL \
    for (uint s = 0u; s < (S_MAX); ++s) { \
        uint k = k0 + s; \
        if (k >= 1u && k < k1) { \
            float bv = (USE_SMEM_DAG) ? (active ? hevi_w_f4[(k - 1u) * M_s + tid_s].y : 1.0f) : beta_r[s]; \
            float av = (USE_SMEM_ALPHA) ? sm_alpha[s * ((N_WZ) * 64u) + ltid] : alpha_r[s]; \
            d_run = fma(bv, d_run, av); \
            if (USE_SMEM_ALPHA) { \
                sm_alpha[s * ((N_WZ) * 64u) + ltid] = d_run; \
            } else { \
                alpha_r[s] = d_run; \
            } \
        } else { \
            if (USE_SMEM_ALPHA) { \
                sm_alpha[s * ((N_WZ) * 64u) + ltid] = 0.0f; \
            } else { \
                alpha_r[s] = 0.0f; \
            } \
        } \
    } \
    float C_loc = 1.0f; \
    float D_loc = 0.0f; \
    AOBA_UNROLL \
    for (int si = int(S_MAX) - 1; si >= 0; --si) { \
        uint s = uint(si); \
        uint k = k0 + s; \
        if (k >= 1u && k < k1) { \
            float gv = (USE_SMEM_DAG) ? (active ? hevi_w_f4[(k - 1u) * M_s + tid_s].z : 1.0f) : gamma_r[s]; \
            float av = (USE_SMEM_ALPHA) ? sm_alpha[s * ((N_WZ) * 64u) + ltid] : alpha_r[s]; \
            C_loc = gv * C_loc; \
            D_loc = fma(gv, D_loc, av); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    sm_scan0[ltid] = C_loc; \
    sm_scan1[ltid] = D_loc; \
    float thm_w_k0_b = 0.0f; \
    if (active && lz > 0u && k0 < K) { \
        float2 hh_k0 = unpack_h2(hevi_w_h4[(k0 - 1u) * M_s + tid_s].x); \
        float thw_ref_k0 = 0.5f * (prep_scale[(K + k0 - 1u) * n_col + col] + prep_scale[(K + k0) * n_col + col]); \
        thm_w_k0_b = thw_ref_k0 * (1.0f + hh_k0.y); \
    } \
    sm_scan2[ltid] = thm_w_k0_b; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (active && k0 < K) { \
        if (lz == 0u) { \
            if (fp16_out) { \
                ((device half*)w_nxt)[tid] = f2h(0.0f); \
                ((device half*)w_nxt)[K * M + tid] = f2h(0.0f); \
            } else { \
                w_nxt[tid] = 0.0f; \
                w_nxt[K * M + tid] = 0.0f; \
            } \
            if (accum == 1u) { \
                fz_acc[tid] = 0.0f; \
                fz_acc[K * M + tid] = 0.0f; \
            } \
        } \
        float dfz_above = 0.0f; \
        for (int pi = int(N_WZ) - 1; pi > int(lz); --pi) { \
            uint up = uint(pi) * 64u + h_id; \
            dfz_above = fma(sm_scan0[up], dfz_above, sm_scan1[up]); \
        } \
        float thm_w_above = (k1 < K && lz + 1u < (N_WZ)) ? sm_scan2[(lz + 1u) * 64u + h_id] : 0.0f; \
        AOBA_UNROLL \
        for (int si = int(S_MAX) - 1; si >= 0; --si) { \
            uint s = uint(si); \
            uint k = k0 + s; \
            if (k < k1) { \
                uint idx_l = k * M + tid; \
                float dfz_below = 0.0f; \
                float thm_w_below_v = 0.0f; \
                if (k >= 1u) { \
                    uint um_b = k - 1u; \
                    float gv = (USE_SMEM_DAG) ? hevi_w_f4[um_b * M_s + tid_s].z : gamma_r[s]; \
                    float2 hh_m = unpack_h2(hevi_w_h4[um_b * M_s + tid_s].x); \
                    float rw_ref_m = 0.5f * (prep_scale[um_b * n_col + col] + prep_scale[k * n_col + col]); \
                    float thw_ref_m = 0.5f * (prep_scale[(K + um_b) * n_col + col] + prep_scale[(K + k) * n_col + col]); \
                    float rdw_m = rw_ref_m * (1.0f + hh_m.x); \
                    thm_w_below_v = thw_ref_m * (1.0f + hh_m.y); \
                    float av_b = (USE_SMEM_ALPHA) ? sm_alpha[s * ((N_WZ) * 64u) + ltid] : alpha_r[s]; \
                    dfz_below = fma(gv, dfz_above, av_b); \
                    float w_old_m = fp16_in ? h2f(((device const half*)w_cur)[idx_l]) : w_cur[idx_l]; \
                    float fz_old_m = rdw_m * w_old_m; \
                    float w_fin_m = (fz_old_m + dfz_below) / max(rdw_m, 1.0e-8f); \
                    if (fp16_out) { \
                        ((device half*)w_nxt)[idx_l] = f2h(w_fin_m); \
                    } else { \
                        w_nxt[idx_l] = w_fin_m; \
                    } \
                    if (accum == 1u) { \
                        fz_acc[idx_l] = (fz_old_m + beta * dfz_below) * flux_scale; \
                    } else if (accum == 2u) { \
                        fz_acc[idx_l] += (fz_old_m + beta * dfz_below) * flux_scale; \
                    } \
                } \
                float dz_val = dz_c[k * dz_cols + col_dz]; \
                float rd_v = (USE_SMEM_DAG) ? sm_rdag[s * ((N_WZ) * 64u) + ltid] : r_dag_r[s]; \
                float Td_v = (USE_SMEM_DAG) ? sm_Tdag[s * ((N_WZ) * 64u) + ltid] : T_dag_r[s]; \
                float r_fin = max(rd_v - beta * dt_ac * (dfz_above - dfz_below) / dz_val, 1.0e-8f); \
                float T_fin = Td_v - beta * dt_ac * (thm_w_above * dfz_above - thm_w_below_v * dfz_below) / dz_val; \
                if (fp16_out) { \
                    float r_sc_l = prep_scale[k * n_col + col]; \
                    float th_sc_l = prep_scale[(K + k) * n_col + col]; \
                    float T_ref_l = th_lin2[k * M_s + tid_s].y; \
                    ((device uint*)rho_nxt)[idx_l] = pack_h2((r_fin - r_sc_l) / r_sc_l, (T_fin - T_ref_l) / (r_sc_l * th_sc_l)); \
                } else { \
                    rho_nxt[idx_l] = r_fin; \
                    Thm_nxt[idx_l] = T_fin; \
                } \
                dfz_above = dfz_below; \
                thm_w_above = thm_w_below_v; \
            } \
        } \
    }

kernel void crm_fast_uv_hevi_tile8x8x4(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[400];
    threadgroup float sm_thm[400];
    threadgroup float sm_fx[288];
    threadgroup float sm_fThx[288];
    threadgroup float sm_fy[288];
    threadgroup float sm_fThy[288];
#ifdef __CUDACC__
    threadgroup float sm_rdag[3072];
    threadgroup float sm_Tdag[3072];
    threadgroup float sm_alpha[3072];
    AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(4u, 12u, 1, 1)
#else
    float sm_rdag[1];
    float sm_Tdag[1];
    float sm_alpha[1];
    (void)sm_rdag;
    (void)sm_Tdag;
    (void)sm_alpha;
    AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(4u, 12u, 0, 0)
#endif
}

kernel void crm_fast_uv_hevi_tile8x8x6(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[600];
    threadgroup float sm_thm[600];
    threadgroup float sm_fx[432];
    threadgroup float sm_fThx[432];
    threadgroup float sm_fy[432];
    threadgroup float sm_fThy[432];
#ifdef __CUDACC__
    threadgroup float sm_rdag[3072];
    threadgroup float sm_Tdag[3072];
    threadgroup float sm_alpha[3072];
    AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(6u, 8u, 1, 1)
#else
    float sm_rdag[1];
    float sm_Tdag[1];
    float sm_alpha[1];
    (void)sm_rdag;
    (void)sm_Tdag;
    (void)sm_alpha;
    AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(6u, 8u, 0, 0)
#endif
}

kernel void crm_fast_uv_hevi_tile8x8x8(
    device const float* rho_cur       [[buffer(0)]],
    device const float* Thm_cur       [[buffer(1)]],
    device const float* u_cur         [[buffer(2)]],
    device const float* v_cur         [[buffer(3)]],
    device const float* w_cur         [[buffer(4)]],
    device const float2* uv_tot2      [[buffer(5)]],
    device const uint2* c_anom_h4     [[buffer(6)]],
    device const uint2* th_slow_h4    [[buffer(7)]],
    device const float2* th_lin2      [[buffer(8)]],
    device const float4* hevi_w_f4    [[buffer(9)]],
    device const uint2* hevi_w_h4     [[buffer(10)]],
    device const float* prep_scale    [[buffer(11)]],
    device const float* dz_c          [[buffer(12)]],
    device const float* dz_w_int      [[buffer(13)]],
    device const float* sponge_w      [[buffer(14)]],
    device const float* q_load        [[buffer(15)]],
    device float* rho_nxt             [[buffer(16)]],
    device float* Thm_nxt             [[buffer(17)]],
    device float* u_nxt               [[buffer(18)]],
    device float* v_nxt               [[buffer(19)]],
    device float* w_nxt               [[buffer(20)]],
    device float* fx_acc              [[buffer(21)]],
    device float* fy_acc              [[buffer(22)]],
    device float* fz_acc              [[buffer(23)]],
    constant ulong4& u_dim            [[buffer(24)]],
    constant ulong4& u_flg            [[buffer(25)]],
    constant float4& f_p0             [[buffer(26)]],
    constant float4& f_p1             [[buffer(27)]],
    uint ltid  [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sm_p[800];
    threadgroup float sm_thm[800];
    threadgroup float sm_fx[576];
    threadgroup float sm_fThx[576];
    threadgroup float sm_fy[576];
    threadgroup float sm_fThy[576];
#ifdef __CUDACC__
    threadgroup float sm_rdag[3072];
    threadgroup float sm_Tdag[3072];
    float sm_alpha[1];
    (void)sm_alpha;
    AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(8u, 6u, 1, 0)
#else
    float sm_rdag[1];
    float sm_Tdag[1];
    float sm_alpha[1];
    (void)sm_rdag;
    (void)sm_Tdag;
    (void)sm_alpha;
    AOBA_CRM_FAST_UV_HEVI_TILE8X8_TZ_BODY(8u, 6u, 0, 0)
#endif
}

kernel void crm_reconstruct_rho_from_flux(
    device const float* rho_init [[buffer(0)]],
    device const float* fx_acc   [[buffer(1)]],
    device const float* fy_acc   [[buffer(2)]],
    device const float* fz_acc   [[buffer(3)]],
    device const float* dz_c     [[buffer(4)]],
    device float* rho_out        [[buffer(5)]],
    constant ulong4& u_dim       [[buffer(6)]],
    constant uint& dz_cols       [[buffer(7)]],
    constant float4& f_p         [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint K = uint(u_dim.x);
    uint n_col = uint(u_dim.y);
    uint ny = uint(u_dim.z);
    uint nx = uint(u_dim.w);
    uint stride_c = ny * nx;
    uint M = n_col * stride_c;
    if (gid >= K * M) return;
    uint k = gid / M;
    uint tid = gid - k * M;
    uint col = tid / stride_c;
    uint rem = tid - col * stride_c;
    uint iy = rem / nx;
    uint ix = rem - iy * nx;
    uint ix_m1 = (ix > 0u) ? (ix - 1u) : (nx - 1u);
    uint iy_m1 = (iy > 0u) ? (iy - 1u) : (ny - 1u);
    uint base_k = k * M + col * stride_c;
    float fx_r = fx_acc[gid];
    float fx_l = fx_acc[base_k + iy * nx + ix_m1];
    float fy_t = fy_acc[gid];
    float fy_b = fy_acc[base_k + iy_m1 * nx + ix];
    float fz_dn = (k > 0u) ? fz_acc[gid] : 0.0f;
    float fz_up = (k + 1u < K) ? fz_acc[(k + 1u) * M + tid] : 0.0f;
    uint col_dz = (dz_cols > 1u) ? col : 0u;
    float dz_v = dz_c[k * dz_cols + col_dz];
    float div_tot = (fx_r - fx_l) * f_p.y + (fy_t - fy_b) * f_p.z + (fz_up - fz_dn) / dz_v;
    rho_out[gid] = max(rho_init[gid] - f_p.x * div_tot, 1.0e-8f);
}
"""


_ALL_SHADER_SRC_CACHE: str | None = None
_CUDA_DEV_LIB_CACHE: dict[tuple[int, bool], Any] = {}


def _all_shader_src() -> str:
    global _ALL_SHADER_SRC_CACHE
    if _ALL_SHADER_SRC_CACHE is None:
        _ALL_SHADER_SRC_CACHE = (
            _METAL_THOMAS_SRC
            + EXTRA_METAL_SHADER_SRC
            + PHYSICS_METAL_SHADER_SRC
            + ESM_METAL_SHADER_SRC
            + AC_GRID_METAL_SHADER_SRC
        )
    return _ALL_SHADER_SRC_CACHE


def _get_metal_lib():
    global _METAL_SHADER_LIB
    if _METAL_SHADER_LIB is None and hasattr(torch.mps, "compile_shader"):
        _METAL_SHADER_LIB = torch.mps.compile_shader(_all_shader_src())
    return _METAL_SHADER_LIB


def _get_gpu_lib(device: torch.device | str | None = None):
    """Return the active fused GPU kernel library for `device` (`mps` Metal or `cuda` CUDA) in O(1)."""
    if isinstance(device, torch.device):
        dev = device
    elif device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            return None
    else:
        dev = torch.device(device)

    if dev.type == "mps":
        return _METAL_SHADER_LIB if _METAL_SHADER_LIB is not None else _get_metal_lib()
    if dev.type == "cuda":
        if os.environ.get("AOBA_DISABLE_CUDA_KERNELS") == "1":
            return None
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        fast_math = os.environ.get("AOBA_CUDA_FAST_MATH") == "1"
        ckey = (int(dev_idx), fast_math)
        cached = _CUDA_DEV_LIB_CACHE.get(ckey)
        if cached is not None:
            return cached
        lib = get_cuda_lib(_all_shader_src(), dev)
        if lib is not None:
            _CUDA_DEV_LIB_CACHE[ckey] = lib
        return lib
    return None


def _first_tensor_device(*args: Any, **kwargs: Any) -> torch.device | None:
    for a in args:
        if isinstance(a, torch.Tensor):
            return a.device
    for v in kwargs.values():
        if isinstance(v, torch.Tensor):
            return v.device
    return None


def get_active_gpu_backend(device: torch.device | str | None = None) -> str:
    """Return active fused kernel backend name: `'cuda'`, `'mps'`, or `'pytorch'`."""
    dev = torch.device(device) if device is not None else None
    if dev is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            return "pytorch"
    if dev.type == "cuda" and _get_gpu_lib(dev) is not None:
        return "cuda"
    if dev.type == "mps" and _get_gpu_lib(dev) is not None:
        return "mps"
    return "pytorch"


def solve_tridiagonal_pytorch(
    dl: torch.Tensor,
    d: torch.Tensor,
    du: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch JIT-compiled batched Thomas algorithm along dim=0 for shape [K, ...].

    Reference: Toon et al. (1989, J. Geophys. Res., 94, Eqs. 45-47).
    """
    K = d.shape[0]
    c_list: list[torch.Tensor] = []
    d_list: list[torch.Tensor] = []

    inv_b0 = 1.0 / d[0]
    c_prev = du[0] * inv_b0
    d_prev = rhs[0] * inv_b0
    c_list.append(c_prev)
    d_list.append(d_prev)

    for k in range(1, K):
        inv_denom = 1.0 / (d[k] - dl[k] * c_prev)
        c_prev = du[k] * inv_denom if k < K - 1 else torch.zeros_like(d_prev)
        d_prev = (rhs[k] - dl[k] * d_prev) * inv_denom
        c_list.append(c_prev)
        d_list.append(d_prev)

    x_list: list[torch.Tensor] = [d_prev] * K
    x_next = d_list[K - 1]
    x_list[K - 1] = x_next
    for k in range(K - 2, -1, -1):
        x_next = d_list[k] - c_list[k] * x_next
        x_list[k] = x_next

    return torch.stack(x_list, dim=0)


def solve_tridiagonal_batched(
    dl: torch.Tensor,
    d: torch.Tensor,
    du: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve batched tridiagonal systems of shape [K, ...] along leading dimension K.

    Automatically dispatches to the fused Metal compute shader when running in Float32
    on Apple Silicon (`mps`) with K <= 128 and no autograd tracking; otherwise uses
    the identical pure-PyTorch Thomas sweep.
    """
    orig_shape = rhs.shape
    K = orig_shape[0]
    if K == 1:
        return rhs / d

    use_gpu = (
        rhs.device.type in ("mps", "cuda")
        and rhs.dtype == torch.float32
        and K <= _MAX_METAL_K
        and not (
            dl.requires_grad or d.requires_grad or du.requires_grad or rhs.requires_grad
        )
    )
    if use_gpu:
        lib = _get_gpu_lib(rhs.device)
        if lib is not None:
            M = rhs[0].numel()
            if M > 0:
                dl_c = dl.contiguous().view(K, M)
                d_c = d.contiguous().view(K, M)
                du_c = du.contiguous().view(K, M)
                rhs_c = rhs.contiguous().view(K, M)
                out = torch.empty_like(rhs_c)
                lib.batched_thomas(dl_c, d_c, du_c, rhs_c, out, int(K), int(M), threads=M)
                return out.view(orig_shape)

    return solve_tridiagonal_pytorch(dl, d, du, rhs)


def can_use_crm_metal(rho0: torch.Tensor, max_nz: int = _MAX_COL_METAL_K) -> bool:
    """Return True when fused CRM/SCVT GPU kernels (Metal on MPS or CUDA on NVIDIA) can run."""
    nz = rho0.shape[0]
    return (
        rho0.device.type in ("mps", "cuda")
        and rho0.dtype == torch.float32
        and 2 <= nz <= int(max_nz)
        and not rho0.requires_grad
        and _get_gpu_lib(rho0.device) is not None
    )


def can_use_elem_metal(t: torch.Tensor) -> bool:
    """Return True when single-level/elementwise GPU kernels (Metal or CUDA) can run."""
    return (
        t.device.type in ("mps", "cuda")
        and t.dtype == torch.float32
        and t.numel() > 0
        and not t.requires_grad
        and _get_gpu_lib(t.device) is not None
    )


def can_use_autograd_metal(t: torch.Tensor) -> bool:
    """Return True when custom autograd Metal/CUDA kernels (with analytical backward) can run."""
    return (
        t.device.type in ("mps", "cuda")
        and t.dtype == torch.float32
        and t.numel() > 0
        and _get_gpu_lib(t.device) is not None
    )


can_use_crm_gpu = can_use_crm_metal
can_use_elem_gpu = can_use_elem_metal


def dispatch_crm_fct_advect_metal(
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
) -> torch.Tensor:
    lib = _get_gpu_lib(q_batch.device)
    assert lib is not None
    return run_crm_fct_advect_metal(lib, q_batch, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt)


def dispatch_crm_fct_pair_metal(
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
    lib = _get_gpu_lib(q0.device)
    assert lib is not None
    return run_crm_fct_pair_metal(
        lib, q0, q1, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=clone_out
    )


def dispatch_crm_fct_quad_metal(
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
    lib = _get_gpu_lib(q0.device)
    assert lib is not None
    return run_crm_fct_quad_metal(
        lib, q0, q1, q2, q3, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=clone_out
    )


def dispatch_crm_fct_multi_metal(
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
    lib = _get_gpu_lib(qs[0].device)
    assert lib is not None
    return run_crm_fct_multi_metal(
        lib, qs, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=clone_out
    )


def dispatch_crm_sgs_metal(
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    theta_m: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    gravity: float,
    c_s: float = 0.18,
    nu_max: float = 0.0,
    q_n: torch.Tensor | None = None,
    thm_is_coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_crm_sgs_metal(
        lib, rho_d, u, v, w, theta_m, dx, dy, dz_c, dz_w_int, gravity, c_s,
        nu_max=nu_max, q_n=q_n, thm_is_coupled=thm_is_coupled,
    )


def dispatch_crm_microphysics_metal(
    rho_d: torch.Tensor,
    theta_m_c: torch.Tensor,
    q_n: torch.Tensor,
    q_p: torch.Tensor,
    q_v_prev: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    mp_consts: list[float],
) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_crm_microphysics_metal(lib, rho_d, theta_m_c, q_n, q_p, q_v_prev, dz_c, dt, mp_consts)


def dispatch_crm_microphysics_2m_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_microphysics_2m_metal(lib, **kwargs)


def dispatch_rad_rrtmgp_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_rad_rrtmgp_metal(lib, **kwargs)


def dispatch_rad_ckd_hd_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_rad_ckd_hd_metal(lib, **kwargs)


def dispatch_microphysics_6class_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_microphysics_6class_metal(lib, **kwargs)


def dispatch_ozone_chem_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ozone_chem_metal(lib, **kwargs)


def dispatch_ozone_pert_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ozone_pert_metal(lib, **kwargs)


def dispatch_meso_nox_nlc_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_meso_nox_nlc_metal(lib, **kwargs)


def dispatch_meso_mol_diff_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_meso_mol_diff_metal(lib, **kwargs)


def dispatch_water_isotopes_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_water_isotopes_metal(lib, **kwargs)


def dispatch_aerosol_plume_metal(q: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(q.device)
    assert lib is not None
    return run_aerosol_plume_metal(lib, q, *args)


def dispatch_aerosol_rainout_metal(q: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(q.device)
    assert lib is not None
    return run_aerosol_rainout_metal(lib, q, *args)


def dispatch_water_isotopes_conv_metal(q_n_18o: torch.Tensor, *args: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(q_n_18o.device)
    assert lib is not None
    return run_water_isotopes_conv_metal(lib, q_n_18o, *args)


def dispatch_dynamic_lake_step_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_dynamic_lake_step_metal(lib, **kwargs)


def dispatch_scvt_fast_acoustic_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    if kwargs.get("enable_fp16_fast") is None:
        kwargs["enable_fp16_fast"] = _ENABLE_FP16_FAST_DYNAMICS
    return run_scvt_fast_acoustic_metal(lib, **kwargs)


def dispatch_crm_mynn_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_mynn_metal(lib, **kwargs)


def dispatch_scvt_div_metal(mesh: Any, flux_edge: torch.Tensor) -> torch.Tensor:
    lib = _get_gpu_lib(flux_edge.device)
    assert lib is not None
    return run_scvt_div_metal(lib, mesh, flux_edge)


def dispatch_scvt_vorticity_metal(mesh: Any, u_edge: torch.Tensor) -> torch.Tensor:
    lib = _get_gpu_lib(u_edge.device)
    assert lib is not None
    return run_scvt_vorticity_metal(lib, mesh, u_edge)


def dispatch_scvt_vec_lap_metal(
    mesh: Any, u_edge: torch.Tensor, *, return_div: bool = False,
) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(u_edge.device)
    assert lib is not None
    return run_scvt_vec_lap_metal(lib, mesh, u_edge, return_div=return_div)


def dispatch_scvt_biharmonic_visc_metal(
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
    lib = _get_gpu_lib(grad_div_u0.device)
    assert lib is not None
    return run_scvt_biharmonic_visc_metal(
        lib, mesh, grad_div_u0, lap4_u_nd, lap2_div_nd, m0, lap2_th_nd,
        c_div_dx2, c4_u, c4_div_dx2, c4_s_dx2,
    )


def dispatch_scvt_scalar_lap_metal(mesh: Any, phi_cell: torch.Tensor) -> torch.Tensor:
    lib = _get_gpu_lib(phi_cell.device)
    assert lib is not None
    return run_scvt_scalar_lap_metal(lib, mesh, phi_cell)


def dispatch_scvt_trisk_rot_metal(mesh: Any, zeta_v: torch.Tensor, u_edge: torch.Tensor) -> torch.Tensor:
    lib = _get_gpu_lib(u_edge.device)
    assert lib is not None
    return run_scvt_trisk_rot_metal(lib, mesh, zeta_v, u_edge)


def dispatch_scvt_storm_smag_metal(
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
    lib = _get_gpu_lib(u_edge.device)
    assert lib is not None
    return run_scvt_storm_smag_metal(
        lib, mesh, rho_d, dz_c, q_n, theta_m, u_edge, w, dt, cs_scalar, cs_div, k_cap,
        n_sub=n_sub, extra_scalars=extra_scalars, cs_qn=cs_qn, cs_th=cs_th,
        in_place_qtw=in_place_qtw, in_place_u=in_place_u, scalars_only=scalars_only,
    )


def dispatch_scvt_fct_advect_metal(
    mesh: Any,
    q_batch: torch.Tensor,
    mass_old: torch.Tensor,
    mass_new: torch.Tensor,
    uh_edge: torch.Tensor,
    omega_z: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    lib = _get_gpu_lib(q_batch.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_fct_advect_metal(lib, mesh, mc, q_batch, mass_old, mass_new, uh_edge, omega_z, dt)


_DYNAMO_DISABLE = getattr(getattr(torch, "_dynamo", None), "disable", None)
if _DYNAMO_DISABLE is None:
    def _dynamo_disable(fn):  # type: ignore[misc]
        return fn
else:
    _dynamo_disable = _DYNAMO_DISABLE


@_dynamo_disable
def dispatch_kahan_add_metal(
    val: torch.Tensor,
    delta: torch.Tensor,
    comp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(val.device)
    assert lib is not None
    return run_kahan_add_metal(lib, val, delta, comp)


def dispatch_dust_column_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_dust_column_metal(lib, **kwargs)


def dispatch_oro_gwd_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_oro_gwd_metal(lib, **kwargs)


def dispatch_ngwd_propagate_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ngwd_propagate_metal(lib, **kwargs)


def dispatch_rad_four_band_metal(
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_rad_four_band_metal(lib, **kwargs)


def dispatch_rad_ckd_metal(
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_rad_ckd_metal(lib, **kwargs)


def dispatch_surface_albedos_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_surface_albedos_metal(lib, **kwargs)


def dispatch_surface_transfer_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_surface_transfer_metal(lib, **kwargs)


def dispatch_two_leaf_gas_exchange_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_two_leaf_gas_exchange_metal(lib, **kwargs)


def dispatch_aerosol_bc_aging_arg00_ccn_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_aerosol_bc_aging_arg00_ccn_metal(lib, **kwargs)


def dispatch_natural_aerosol_4sp_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_natural_aerosol_4sp_metal(lib, **kwargs)


def dispatch_seaice_itd_sync_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_seaice_itd_sync_metal(lib, **kwargs)


def dispatch_seaice_evp_subcycle_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_seaice_evp_subcycle_metal(lib, **kwargs)


def dispatch_seaice_itd_advect_tend_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_seaice_itd_advect_tend_metal(lib, **kwargs)


def dispatch_seaice_itd_fct_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_seaice_itd_fct_metal(lib, **kwargs)


def dispatch_ocean_wave_swell_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ocean_wave_swell_metal(lib, **kwargs)


def dispatch_ogcm_barotropic_rk3_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_barotropic_rk3_metal(lib, **kwargs)


def dispatch_ogcm_fct_zstar_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_fct_zstar_metal(lib, **kwargs)


def dispatch_scvt_rk3_prep_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    kwargs.setdefault("use_ws3_vadv", _SCVT_WS3_VERTICAL_MOMENTUM)
    return run_scvt_rk3_prep_metal(lib, mc, **kwargs)


def dispatch_ogcm_baroclinic_f_fixed_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_baroclinic_f_fixed_metal(lib, mc, **kwargs)


def dispatch_ogcm_baroclinic_rk3_update_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_baroclinic_rk3_update_metal(lib, **kwargs)


def dispatch_ogcm_vadv_ws3_edge_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_vadv_ws3_edge_metal(lib, mc, **kwargs)


def dispatch_ogcm_vec_lap_wet_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_vec_lap_wet_metal(lib, mc, **kwargs)


def dispatch_ogcm_vec_lap_dyn_nu4_wet_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_vec_lap_dyn_nu4_wet_metal(lib, mc, **kwargs)


def dispatch_ogcm_trisk_coriolis_wet_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_trisk_coriolis_wet_metal(lib, mc, **kwargs)


def dispatch_diagnose_p_T_metal(
    rho_d: torch.Tensor, theta_m: torch.Tensor, q_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_diagnose_p_T_metal(lib, rho_d, theta_m, q_v)


def dispatch_diagnose_p_T_rh_metal(
    rho_d: torch.Tensor, theta_m: torch.Tensor, q_v: torch.Tensor, *, rh_max: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_diagnose_p_T_rh_metal(lib, rho_d, theta_m, q_v, rh_max=rh_max)


def dispatch_diagnose_p_ex_tv_metal(
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor | None = None,
    q_i: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_diagnose_p_ex_tv_metal(lib, rho_d, theta_m, q_v, q_c=q_c, q_i=q_i)


def dispatch_scvt_pre_m_thm_qload_metal(
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    theta_m: torch.Tensor,
    q_n: torch.Tensor,
    q_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_scvt_pre_m_thm_qload_metal(lib, rho_d, dz_c, theta_m, q_n, q_p)


def dispatch_scvt_post_rho_thm_metal(
    m_s: torch.Tensor,
    dz_c: torch.Tensor,
    Thm_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(m_s.device)
    assert lib is not None
    return run_scvt_post_rho_thm_metal(lib, m_s, dz_c, Thm_s)


def dispatch_q_conv_diag_metal(
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    thm_before: torch.Tensor,
    q_rad_sub: torch.Tensor,
    dt: float,
    n_crm: int,
) -> torch.Tensor:
    lib = _get_gpu_lib(rho_d.device)
    assert lib is not None
    return run_q_conv_diag_metal(lib, rho_d, theta_m, thm_before, q_rad_sub, dt, n_crm)


def dispatch_ngwd_front_extract_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ngwd_front_extract_metal(lib, **kwargs)


def dispatch_sp_lid_gw_deposit_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_sp_lid_gw_deposit_metal(lib, **kwargs)


def dispatch_ngwd_full_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ngwd_full_metal(lib, **kwargs)


def dispatch_crm_spatial_head_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_spatial_head_metal(lib, **kwargs)


def dispatch_crm_ens_mean_unc_transpose_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_crm_ens_mean_unc_transpose_metal(lib, **kwargs)


def dispatch_ogcm_mom_vdiff_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_mom_vdiff_metal(lib, mc, **kwargs)


def dispatch_ogcm_tracer_vdiff_freeze_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_tracer_vdiff_freeze_metal(lib, **kwargs)


def dispatch_ogcm_kpp_vdiff_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_kpp_vdiff_metal(lib, **kwargs)


def dispatch_ogcm_pre_kpp_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_pre_kpp_metal(lib, **kwargs)


def dispatch_ogcm_gm_bolus_edge_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_gm_bolus_edge_metal(lib, mc, **kwargs)


def dispatch_crm_student_tile_update_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_crm_student_tile_update_metal(lib, **kwargs)


def dispatch_crm_student_tile_fast_nonrad_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_crm_student_tile_fast_nonrad_metal(lib, **kwargs)


def dispatch_crm_student_w_qke_nc_ni_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_crm_student_w_qke_nc_ni_metal(lib, **kwargs)


def dispatch_surface_land_pre_bio_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_surface_land_pre_bio_metal(lib, **kwargs)


def dispatch_surface_land_newton_jac_metal(**kwargs: Any) -> None:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    run_surface_land_newton_jac_metal(lib, **kwargs)


def dispatch_surface_ocean_seaice_post_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_surface_ocean_seaice_post_metal(lib, **kwargs)


def dispatch_crm_distill_extract_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_distill_extract_metal(lib, **kwargs)


def dispatch_crm_distill_closure_metal(**kwargs: Any) -> dict[str, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_distill_closure_metal(lib, **kwargs)


def dispatch_rad_distill_extract_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_rad_distill_extract_metal(lib, **kwargs)


def dispatch_rad_distill_closure_metal(**kwargs: Any) -> dict[str, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_rad_distill_closure_metal(lib, **kwargs)


def dispatch_crm_plume_scan_fwd_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_plume_scan_fwd_metal(lib, **kwargs)


def dispatch_crm_plume_scan_bwd_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_plume_scan_bwd_metal(lib, **kwargs)


def dispatch_crm_evap_scan_fwd_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_evap_scan_fwd_metal(lib, **kwargs)


def dispatch_crm_evap_scan_bwd_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_evap_scan_bwd_metal(lib, **kwargs)


def dispatch_red_sprites_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_red_sprites_metal(lib, **kwargs)


def dispatch_ossp_subgrid_struct_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ossp_subgrid_struct_metal(lib, **kwargs)


def dispatch_lgt_extract_feat_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_lgt_extract_feat_metal(lib, **kwargs)


def dispatch_post_crm_accum_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_post_crm_accum_metal(lib, **kwargs)


def dispatch_bio_prepare_two_leaf_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_bio_prepare_two_leaf_metal(lib, **kwargs)


def dispatch_surface_land_pre_newton_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_surface_land_pre_newton_metal(lib, **kwargs)


def dispatch_surface_land_post_newton_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_surface_land_post_newton_metal(lib, **kwargs)


def dispatch_root_zone_water_5layer_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_root_zone_water_5layer_metal(lib, **kwargs)


def dispatch_soil_hydro_5layer_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_soil_hydro_5layer_metal(lib, **kwargs)


def dispatch_soil_thermo_5layer_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_soil_thermo_5layer_metal(lib, **kwargs)


def dispatch_surface_ocean_pre_transfer_metal(**kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_surface_ocean_pre_transfer_metal(lib, **kwargs)


def dispatch_conv_cmt_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_conv_cmt_metal(lib, **kwargs)


def dispatch_crm_pool_reanchor_pre_metal(sub_crm: Any, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...] | None:
    lib = _get_gpu_lib(sub_crm.rho_d.device)
    if lib is None:
        return None
    return run_crm_pool_reanchor_pre_metal(lib, sub_crm, *args, **kwargs)


def dispatch_crm_pool_sanitize_post_metal(sub_crm: Any, *args: Any, **kwargs: Any) -> tuple[Any, ...] | None:
    lib = _get_gpu_lib(sub_crm.rho_d.device)
    if lib is None:
        return None
    return run_crm_pool_sanitize_post_metal(lib, sub_crm, *args, **kwargs)


def dispatch_crm_post_dyn_pre_mynn_metal(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(args[0].device)
    assert lib is not None
    return run_crm_post_dyn_pre_mynn_metal(lib, *args, **kwargs)


def dispatch_crm_post_mynn_pre_mp_metal(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(args[0].device)
    assert lib is not None
    return run_crm_post_mynn_pre_mp_metal(lib, *args, **kwargs)


_WEIGHTED_EDGE_SUM_UP_CACHE: dict[tuple[str, int, int, int, int], torch.Tensor] = {}


def dispatch_scvt_weighted_edge_sum_metal(
    mesh: Any,
    edge_field: torch.Tensor,
    weights_cell: torch.Tensor,
) -> torch.Tensor:
    """Compute `(edge_field[:, eoc] * weights_cell).sum(dim=-1)` via fused `scvt_div_cell`."""
    lib = _get_gpu_lib(edge_field.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    nz = int(edge_field.shape[0])
    nc = int(mc["n_cells"])
    ne = int(mc["n_edges"])
    out = torch.empty((nz, nc), device=edge_field.device, dtype=edge_field.dtype)
    up_key = (edge_field.device.type, resolve_device_index(edge_field.device), nz, nc, ne)
    up = _WEIGHTED_EDGE_SUM_UP_CACHE.get(up_key)
    if up is None:
        up = torch.tensor([nz, nc, ne], device=edge_field.device, dtype=torch.uint32)
        _WEIGHTED_EDGE_SUM_UP_CACHE[up_key] = up
    lib.scvt_div_cell(mc["eoc"], weights_cell.contiguous(), edge_field.contiguous(), out, up, threads=nz * nc)
    return out


def dispatch_ocean_bgc_column_metal(**kwargs: Any):
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ocean_bgc_column_metal(lib, **kwargs)


def dispatch_ocean_bgc_margin_fe_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ocean_bgc_margin_fe_metal(lib, **kwargs)


def dispatch_ogcm_pack_ts3_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_pack_ts3_metal(lib, **kwargs)


def dispatch_ogcm_chl_sw_atten_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_chl_sw_atten_metal(lib, **kwargs)


def dispatch_ogcm_s2_edge_cell_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_s2_edge_cell_metal(lib, **kwargs)


def dispatch_ogcm_ke_pbern_cell_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_ke_pbern_cell_metal(lib, **kwargs)


def dispatch_ogcm_baro_vsum_edge_metal(**kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_baro_vsum_edge_metal(lib, **kwargs)


def dispatch_ogcm_w_continuity_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_w_continuity_metal(lib, **kwargs)


def dispatch_ogcm_zstar_h_w_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_zstar_h_w_metal(lib, **kwargs)


def dispatch_ogcm_multi_vdiff_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_ogcm_multi_vdiff_metal(lib, **kwargs)


def dispatch_crm_lightning_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_crm_lightning_metal(lib, **kwargs)


def dispatch_land_carbon_cn_fire_metal(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    return run_land_carbon_cn_fire_metal(lib, **kwargs)


def dispatch_scvt_reconstruct_winds_metal(mesh: Any, u_edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(u_edge.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_reconstruct_winds_metal(lib, mc, u_edge)


def dispatch_scvt_project_winds_metal(
    mesh: Any,
    vec_east_cell: torch.Tensor,
    vec_north_cell: torch.Tensor,
) -> torch.Tensor:
    lib = _get_gpu_lib(vec_east_cell.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_project_winds_metal(lib, mc, vec_east_cell, vec_north_cell)


def dispatch_scvt_project_xyz_metal(mesh: Any, u_xyz: torch.Tensor) -> torch.Tensor:
    lib = _get_gpu_lib(u_xyz.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_project_xyz_metal(lib, mesh, mc, u_xyz)


def dispatch_scvt_en_to_xyz_cell_metal(
    mesh: Any,
    u_east: torch.Tensor,
    v_north: torch.Tensor,
) -> torch.Tensor:
    lib = _get_gpu_lib(u_east.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_en_to_xyz_cell_metal(lib, mesh, mc, u_east, v_north)


def dispatch_scvt_xyz_to_en_cell_metal(mesh: Any, u_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(u_xyz.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_xyz_to_en_cell_metal(lib, mesh, mc, u_xyz)


def dispatch_scvt_project_xyz_pair_metal(
    mesh: Any,
    u_xyz: torch.Tensor,
    u_edge_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(u_xyz.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_project_xyz_pair_metal(lib, mesh, mc, u_xyz, u_edge_c)


def dispatch_scvt_reconstruct_xyz_metal(mesh: Any, u_edge: torch.Tensor) -> torch.Tensor:
    lib = _get_gpu_lib(u_edge.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_reconstruct_xyz_metal(lib, mesh, mc, u_edge)


def dispatch_scvt_agrid_biharm_metal(
    mesh: Any,
    u0_xyz: torch.Tensor,
    dx2: float,
    c4_u: float,
    c6_u: float = 0.0,
) -> torch.Tensor:
    lib = _get_gpu_lib(u0_xyz.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_agrid_biharm_metal(lib, mesh, mc, u0_xyz, dx2, c4_u, c6_u=c6_u)


def dispatch_scvt_caas_ratio_limit_metal(
    q_iso: torch.Tensor,
    q_ref: torch.Tensor,
    q_iso_prev: torch.Tensor,
    q_ref_prev: torch.Tensor,
    mass: torch.Tensor,
    nbr_cells: torch.Tensor,
    r_fill: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(q_iso.device)
    assert lib is not None
    return run_scvt_caas_ratio_limit_metal(
        lib, q_iso, q_ref, q_iso_prev, q_ref_prev, mass, nbr_cells, r_fill=r_fill,
    )


def dispatch_scvt_monotone_hyper6_q_metal(
    mesh: Any,
    q: torch.Tensor,
    m: torch.Tensor,
    dx2: float,
    dt: float,
    c6_q_nd: float,
    in_place: bool = True,
    tracers: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    lib = _get_gpu_lib(q.device)
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    l1 = float(dx2) * run_scvt_scalar_lap_metal(lib, mesh, q)
    l2 = float(dx2) * run_scvt_scalar_lap_metal(lib, mesh, l1)
    return run_scvt_monotone_hyper6_q_metal(lib, mesh, mc, q, l1, l2, m, dx2, dt, c6_q_nd, in_place=in_place, tracers=tracers)


def dispatch_meso_mol_diff_xyz_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_meso_mol_diff_xyz_metal(lib, mesh, mc, **kwargs)


def dispatch_scvt_ac_rk3_stage_prep_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    kwargs.setdefault("use_ws3_vadv", _SCVT_WS3_VERTICAL_MOMENTUM)
    return run_scvt_ac_rk3_stage_prep_metal(lib, mesh, mc, **kwargs)


def dispatch_scvt_ac_stage_u_xyz_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_ac_stage_u_xyz_metal(lib, mesh, mc, **kwargs)


def dispatch_scvt_ac_rot_couple_edge_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_ac_rot_couple_edge_metal(lib, mc, **kwargs)


def dispatch_scvt_ac_div_couple_cell_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_ac_div_couple_cell_metal(lib, mesh, mc, **kwargs)


def dispatch_scvt_ac_reconstruct_comb_cell_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_ac_reconstruct_comb_cell_metal(lib, mesh, mc, **kwargs)


def dispatch_scvt_ac_nullspace_finish_cell_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_ac_nullspace_finish_cell_metal(lib, mesh, mc, **kwargs)


def dispatch_scvt_ac_pre_rk3_edge_visc_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_ac_pre_rk3_edge_visc_metal(lib, mc, **kwargs)


def dispatch_scvt_agrid_fast_acoustic_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_scvt_agrid_fast_acoustic_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_project_vert_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_project_vert_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_project_vert_tangent_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_project_vert_tangent_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_reconstruct_vert_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_reconstruct_vert_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bgrid_biharm_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bgrid_biharm_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bgrid_f_fixed_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bgrid_f_fixed_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_vadv_ws3_vert_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_vadv_ws3_vert_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bc_rk3_edge_from_lamb_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bc_rk3_edge_from_lamb_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bc_sync_post_barotropic_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bc_sync_post_barotropic_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bgrid_rk3_stage_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bgrid_rk3_stage_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bgrid_mom_vdiff_metal(mesh: Any, **kwargs: Any) -> torch.Tensor:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bgrid_mom_vdiff_metal(lib, mesh, mc, **kwargs)


def dispatch_ogcm_bc_helmholtz_metal(mesh: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_gpu_lib(_first_tensor_device(**kwargs))
    assert lib is not None
    mc = _get_scvt_mesh_cache(mesh)
    return run_ogcm_bc_helmholtz_metal(lib, mesh, mc, **kwargs)


_CUDA_SM_COUNT_CACHE: dict[int, int] = {}


def _cuda_sm_count(dev: torch.device) -> int:
    """Return cached streaming-multiprocessor count for CUDA device `dev`."""
    idx = resolve_device_index(dev)
    cached = _CUDA_SM_COUNT_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        cnt = max(int(torch.cuda.get_device_properties(idx).multi_processor_count), 1)
    except Exception:
        cnt = 1
    _CUDA_SM_COUNT_CACHE[idx] = cnt
    return cnt


def run_crm_rk3_hevi_metal(
    dt_dyn: float,
    beta_hevi: float,
    dt_ac_max: float,
    p_ref: float,
    r_d: float,
    gamma_d: float,
    gravity: float,
    dx: float,
    dy: float,
    rho0: torch.Tensor,
    Thm0: torch.Tensor,
    u0: torch.Tensor,
    v0: torch.Tensor,
    w0: torch.Tensor,
    q_load: torch.Tensor | None,
    du_sgs: torch.Tensor,
    dv_sgs: torch.Tensor,
    dw_sgs: torch.Tensor,
    dThm_sgs: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    sponge_c: torch.Tensor,
    sponge_w: torch.Tensor,
    f_cor: torch.Tensor | None,
    q_n: torch.Tensor | None = None,
    q_p: torch.Tensor | None = None,
    clone_out: bool = True,
    n_sub_grp: int = 1,
    enable_fp16_fast: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute the full 3-stage Split-Explicit Wicker-Skamarock RK3-HEVI step on GPU (Metal or CUDA)."""
    use_fp16_fast = _ENABLE_FP16_FAST_DYNAMICS if enable_fp16_fast is None else bool(enable_fp16_fast)
    ws3_v = int(_CRM_WS3_VERTICAL_MOMENTUM)
    lib = _get_gpu_lib(rho0.device)
    assert lib is not None

    nz, n_col, ny, nx = rho0.shape
    M = n_col * ny * nx
    total_pts = nz * M
    n_int_pts = (nz - 1) * M
    dev = rho0.device
    dz_cols = dz_c.shape[1]

    rho0_c = rho0.contiguous()
    Thm0_c = Thm0.contiguous()
    u0_c = u0.contiguous()
    v0_c = v0.contiguous()
    w0_c = w0.contiguous()
    du_s_c = du_sgs.contiguous()
    dv_s_c = dv_sgs.contiguous()
    dw_s_c = dw_sgs.contiguous()
    tTh_c = dThm_sgs.contiguous()
    dzc_c = dz_c.view(nz, dz_cols).contiguous()
    dzw_c = dz_w_int.view(nz - 1, dz_cols).contiguous()
    spc_c = sponge_c.view(nz).contiguous()
    spw_c = sponge_w.view(nz - 1).contiguous()

    has_cor = 1 if f_cor is not None else 0

    ws_key = (dev.type, resolve_device_index(dev), nz, n_col, ny, nx, dz_cols)
    ws = _CRM_WS_CACHE.get(ws_key)
    sp_ptr = int(spc_c.data_ptr())
    sp_ver = int(getattr(spc_c, "_version", 0))
    if ws is None:
        if len(_CRM_WS_CACHE) >= 32:
            evict_key = next(iter(_CRM_WS_CACHE))
            _CRM_WS_CACHE.pop(evict_key)
            if isinstance(evict_key, tuple) and len(evict_key) >= 2 and evict_key[0] == "cuda":
                clear_cuda_graph_cache(int(evict_key[1]))
        shape_w = (nz - 1, n_col, ny, nx)
        sp_nz = (spc_c > 0.0).nonzero(as_tuple=False)
        k_sp0 = int(sp_nz[0].item()) if sp_nz.numel() > 0 else nz
        st4_a = torch.empty((4, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        st4_b = torch.empty((4, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        st4_c = torch.empty((4, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        fxy_buf = torch.empty((2, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        fxy_acc = torch.empty((2, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        prep_c0 = torch.empty((4, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        prep_c1 = torch.empty((8, nz, n_col, ny, nx), device=dev, dtype=torch.float32)
        prep_w = torch.empty((7, nz - 1, n_col, ny, nx), device=dev, dtype=torch.float32)
        ws = {
            "st4_a": st4_a,
            "st4_b": st4_b,
            "st4_c": st4_c,
            "fxy_buf": fxy_buf,
            "fxy_acc": fxy_acc,
            "prep_c0": prep_c0,
            "prep_c1": prep_c1,
            "prep_w": prep_w,
            "rho_a": st4_a[0],
            "Thm_a": st4_a[1],
            "u_a": st4_a[2],
            "v_a": st4_a[3],
            "w_a": torch.empty_like(w0_c),
            "rho_b": st4_b[0],
            "Thm_b": st4_b[1],
            "u_b": st4_b[2],
            "v_b": st4_b[3],
            "w_b": torch.empty_like(w0_c),
            "rho_c": st4_c[0],
            "Thm_c": st4_c[1],
            "u_c": st4_c[2],
            "v_c": st4_c[3],
            "w_c": torch.empty_like(w0_c),
            "fx_buf": fxy_buf[0],
            "fy_buf": fxy_buf[1],
            "fx_acc": fxy_acc[0],
            "fy_acc": fxy_acc[1],
            "fz_acc": torch.empty_like(w0_c),
            "dummy": torch.zeros(1, device=dev, dtype=torch.float32),
            "thm_s": prep_c0[0],
            "a_p_s": prep_c0[1],
            "dp_dThm_s": prep_c0[2],
            "rho_tot_s": prep_c0[3],
            "rho_x": prep_c1[0],
            "rho_y": prep_c1[1],
            "rtot_x_inv": prep_c1[2],
            "rtot_y_inv": prep_c1[3],
            "thm_x_eff": prep_c1[4],
            "thm_y_eff": prep_c1[5],
            "tend_u_slow": prep_c1[6],
            "tend_v_slow": prep_c1[7],
            "tend_w_slow": prep_w[0],
            "rho_dw": prep_w[1],
            "rho_tot_w": prep_w[2],
            "thm_w": prep_w[3],
            "dl": prep_w[4],
            "diag": prep_w[5],
            "du": prep_w[6],
            "k_sp0": k_sp0,
            "sp_ptr": sp_ptr,
            "sp_ver": sp_ver,
        }
        _CRM_WS_CACHE[ws_key] = ws
    elif ws.get("sp_ptr") != sp_ptr or ws.get("sp_ver") != sp_ver:
        sp_nz = (spc_c > 0.0).nonzero(as_tuple=False)
        ws["k_sp0"] = int(sp_nz[0].item()) if sp_nz.numel() > 0 else nz
        ws["sp_ptr"] = sp_ptr
        ws["sp_ver"] = sp_ver
        ws.pop("sponge_cw", None)

    rho_a, Thm_a, u_a, v_a, w_a = ws["rho_a"], ws["Thm_a"], ws["u_a"], ws["v_a"], ws["w_a"]
    rho_b, Thm_b, u_b, v_b, w_b = ws["rho_b"], ws["Thm_b"], ws["u_b"], ws["v_b"], ws["w_b"]
    rho_c_ws, Thm_c_ws, u_c_ws, v_c_ws, w_c_ws = ws["rho_c"], ws["Thm_c"], ws["u_c"], ws["v_c"], ws["w_c"]
    fx_buf, fy_buf = ws["fx_buf"], ws["fy_buf"]
    fx_acc, fy_acc, fz_acc = ws["fx_acc"], ws["fy_acc"], ws["fz_acc"]
    dummy = ws["dummy"]
    fcor_c = f_cor.view(n_col).contiguous() if f_cor is not None else dummy

    use_simd_2d = (ny == 1 and 1 < nx <= 32 and nz <= 64 and (32 % nx == 0))
    if use_simd_2d:
        c_tg = 64 // nx
        n_tg = (n_col + c_tg - 1) // c_tg
        grid_64 = (n_tg * 64,)
        # Ping-pong 3 banks so rho0_c..w0_c, scratch bank2, and rho_out..w_out never alias
        ptr0 = rho0_c.data_ptr()
        if ptr0 == rho_a.data_ptr():
            rho_out, Thm_out, u_out, v_out, w_out = rho_b, Thm_b, u_b, v_b, w_b
            rho_b2, Thm_b2, u_b2, v_b2, w_b2 = rho_c_ws, Thm_c_ws, u_c_ws, v_c_ws, w_c_ws
        elif ptr0 == rho_b.data_ptr():
            rho_out, Thm_out, u_out, v_out, w_out = rho_a, Thm_a, u_a, v_a, w_a
            rho_b2, Thm_b2, u_b2, v_b2, w_b2 = rho_c_ws, Thm_c_ws, u_c_ws, v_c_ws, w_c_ws
        else:
            rho_out, Thm_out, u_out, v_out, w_out = rho_a, Thm_a, u_a, v_a, w_a
            rho_b2, Thm_b2, u_b2, v_b2, w_b2 = rho_b, Thm_b, u_b, v_b, w_b

        qn_c = q_n.contiguous() if q_n is not None else (q_load - 1.0).contiguous()
        qp_c = q_p.contiguous() if q_p is not None else ws.setdefault("fy_zero", torch.zeros_like(rho0_c))
        if "fy_zero" not in ws:
            ws["fy_zero"] = torch.zeros_like(rho0_c)
        f_prep0 = [float(p_ref), float(r_d), float(gamma_d), float(dx)]

        import math as _math
        rk_taus = (dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)

        n_ac0 = max(1, int(_math.ceil(rk_taus[0] / max(dt_ac_max, 0.1))))
        n_ac1 = max(1, int(_math.ceil(rk_taus[1] / max(dt_ac_max, 0.1))))
        n_ac2 = max(1, int(_math.ceil(rk_taus[2] / max(dt_ac_max, 0.1))))
        # Use 24 KB SMEM kernel on CUDA (fits 6 CTAs/SM inside A100/H100 164 KB carveout -> 1 wave),
        # while keeping 0 B threadgroup `stage_fused_simd` on Apple Silicon MPS (where 24 KB threadgroup
        # SRAM caps occupancy to 1 TG/core inside Metal's 32 KB limit -> 2.3x slower than stack/L1).
        from aoba.autotune import get_tuned_flag

        use_smem_48 = (
            nz <= 48
            and n_ac0 <= 63 and n_ac1 <= 63 and n_ac2 <= 63
            and bool(get_tuned_flag("use_crm_rk3_smem_48", dev.type == "cuda", dev))
        )
        use_smem_64 = (
            48 < nz <= 64
            and n_ac0 <= 63 and n_ac1 <= 63 and n_ac2 <= 63
            and bool(get_tuned_flag("use_crm_rk3_smem_64", dev.type == "cuda", dev))
        )
        use_fused_rk3 = (
            ((dev.type == "mps") or (dev.type == "cuda" and nz <= 64))
            and n_ac0 <= 63 and n_ac1 <= 63 and n_ac2 <= 63
        )
        if use_fused_rk3:
            # Fused single-launch 3-stage WS-RK3 + HEVI kernel:
            # On Apple Silicon MPS, launching all SIMD threadgroups directly (`n_workers = n_tg32`)
            # saturates ALUs and hides latency (~28% faster than throttled persistent workers); on CUDA,
            # cap at 1024 CTAs while `crm_2d_rk3_smem_simd` (`nz <= 48`) and `crm_2d_rk3_smem_simd_64`
            # (`48 < nz <= 64`) place dynamic state in on-chip shared memory.
            c_tg32 = 32 // nx
            n_tg32 = (n_col + c_tg32 - 1) // c_tg32
            if dev.type == "cuda":
                if bool(get_tuned_flag("crm_rk3_l2_cap_cuda", False, dev)):
                    max_w_cuda = max(128, int(32_000_000 // max(nz * 128 * 16, 1)))
                    n_workers = min(n_tg32, max_w_cuda)
                else:
                    # Launch all warps in a single full-GPU wave on A100/H100 (e.g. 641 warps across 108 SMs
                    # = 5.9 warps/SM -> 1.9x faster than 2 serial waves!)
                    n_workers = min(n_tg32, 1024)
            else:
                if bool(get_tuned_flag("crm_rk3_unthrottled_mps", True, dev)):
                    max_w_mps = max(512, int(256_000_000 // max(nz * 128 * 16, 1)))
                else:
                    max_w_mps = max(64, int(20_000_000 // max(nz * 128 * 16, 1)))
                n_workers = min(n_tg32, max_w_mps)
            # Snap n_workers to a balanced wave divisor when n_tg32 > n_workers (e.g. 640 -> 320 or 214)
            if n_tg32 > n_workers:
                n_waves = (n_tg32 + n_workers - 1) // n_workers
                n_workers = (n_tg32 + n_waves - 1) // n_waves
            grid_32 = (n_workers * 32,)
            if (
                "stage_buf_bc32" not in ws
                or ws["stage_buf_bc32"].shape[0] != n_workers
                or ws["stage_buf_bc32"].shape[2] != 4
            ):
                ws["stage_buf_bc32"] = torch.empty((n_workers, nz, 4, 32, 4), device=dev, dtype=torch.float32)
            stage_buf = ws["stage_buf_bc32"]
            dz_ptr = dzc_c.data_ptr()
            dz_ver = getattr(dzc_c, "_version", 0)
            if dz_cols > 1 or ws.get("inv_dz_ptr") != dz_ptr or ws.get("inv_dz_ver") != dz_ver:
                ws["inv_dz_c"] = (1.0 / dzc_c).contiguous()
                ws["inv_dz_w"] = (1.0 / dzw_c).contiguous()
                ws["inv_dz_ptr"] = dz_ptr if dz_cols == 1 else -1
                ws["inv_dz_ver"] = dz_ver if dz_cols == 1 else -1
            if "sponge_cw" not in ws:
                ws["sponge_cw"] = torch.cat([spc_c, spw_c], dim=0).contiguous()
            u_fused0 = [nz, n_col, (ws3_v << 31) | (int(has_cor) << 30) | (int(n_workers) << 16) | int(nx), (int(dz_cols) << 18) | (n_ac0 << 12) | (n_ac1 << 6) | n_ac2]
            f_fused1 = [float(dt_dyn), float(beta_hevi), float(gravity), float(max(int(n_sub_grp), 1))]
            k_fn = (
                lib.crm_2d_rk3_smem_simd
                if use_smem_48
                else (lib.crm_2d_rk3_smem_simd_64 if use_smem_64 else lib.crm_2d_rk3_stage_fused_simd)
            )
            k_fn(
                rho0_c, Thm0_c, u0_c, v0_c, w0_c,
                rho_out, Thm_out, u_out, v_out, w_out,
                rho_b2, Thm_b2, u_b2, v_b2, w_b2,
                qn_c, qp_c, du_s_c, dv_s_c, dw_s_c, tTh_c,
                ws["inv_dz_c"], ws["inv_dz_w"], ws["sponge_cw"], fcor_c,
                stage_buf, fx_acc, fz_acc,
                u_fused0, f_prep0, f_fused1,
                threads=grid_32, group_size=(32,),
            )
            if clone_out:
                return (
                    rho_out.clone(), Thm_out.clone(), u_out.clone(), v_out.clone(), w_out.clone(),
                    fx_acc.clone(), ws["fy_zero"], fz_acc.clone(),
                )
            return rho_out, Thm_out, u_out, v_out, w_out, fx_acc, ws["fy_zero"], fz_acc

        # NVIDIA CUDA (A100/H100) achieves higher SM occupancy with the low-register 2-kernel
        # split (`d_star[64]` only, avoiding per-thread local-memory spill of 6x[64] arrays).
        if "stage_c0" not in ws:
            ws["stage_c0"] = torch.empty((nz, M, 4), device=dev, dtype=torch.float32)
            ws["stage_c1"] = torch.empty((nz, M, 4), device=dev, dtype=torch.float32)
            ws["stage_w0"] = torch.empty((nz - 1, M, 4), device=dev, dtype=torch.float32)
            ws["stage_w1"] = torch.empty((nz - 1, M, 4), device=dev, dtype=torch.float32)
        stage_c0, stage_c1, stage_w0, stage_w1 = (
            ws["stage_c0"], ws["stage_c1"], ws["stage_w0"], ws["stage_w1"]
        )
        Thm_ref_simd = ws.setdefault("Thm_ref", torch.empty_like(rho0_c))
        u_prep = [nz, n_col, nx, (ws3_v << 16) | dz_cols]
        n_grp = max(int(n_sub_grp), 1)
        cur_in = (rho0_c, Thm0_c, u0_c, v0_c, w0_c)
        dst_a = (rho_out, Thm_out, u_out, v_out, w_out)
        dst_b = (rho_b2, Thm_b2, u_b2, v_b2, w_b2)
        use_grp_sum = n_grp > 1
        if use_grp_sum:
            fx_grp = ws.setdefault("fx_grp_sum", torch.empty_like(fx_acc))
            fz_grp = ws.setdefault("fz_grp_sum", torch.empty_like(fz_acc))
        for sub_i in range(n_grp):
            dst = dst_a if (sub_i % 2 == 0) else dst_b
            rho_in_sub, Thm_in_sub, u_in_sub, v_in_sub, w_in_sub = cur_in
            rho_dst, Thm_dst, u_dst, v_dst, w_dst = dst
            rho_s, Thm_s, u_s, v_s, w_s = rho_in_sub, Thm_in_sub, u_in_sub, v_in_sub, w_in_sub
            for stage_idx, dtau in enumerate(rk_taus):
                n_ac = max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
                dt_ac = dtau / float(n_ac)
                f_prep1 = [float(dt_ac), float(beta_hevi), float(gravity), float(dtau)]
                lib.crm_2d_stage_prep_simd(
                    rho_s, Thm_s, u_s, v_s, w_s,
                    qn_c, qp_c, du_s_c, dv_s_c, dw_s_c, dzc_c, dzw_c, spc_c, spw_c,
                    stage_c0, stage_c1, stage_w0, stage_w1,
                    u_prep, f_prep0, f_prep1, Thm_ref_simd,
                    threads=grid_64, group_size=(64,),
                )
                accum_i = 1 if stage_idx == 2 else 0
                u_fast = [nz, n_col, nx, (int(dz_cols) << 16) | (int(n_ac) << 1) | accum_i]
                f_fast = [float(dt_ac), float(beta_hevi), float(gravity), float(dx)]
                lib.crm_2d_fast_hevi_simd(
                    rho_in_sub, Thm_in_sub, u_in_sub, v_in_sub, w_in_sub,
                    rho_dst, Thm_dst, u_dst, v_dst, w_dst,
                    stage_c0, stage_c1, stage_w0, stage_w1,
                    tTh_c, dzc_c, dzw_c, spw_c,
                    fx_acc, fz_acc, u_fast, f_fast, Thm_ref_simd,
                    threads=grid_64, group_size=(64,),
                )
                rho_s, Thm_s, u_s, v_s, w_s = dst
            if use_grp_sum:
                if sub_i == 0:
                    fx_grp.copy_(fx_acc)
                    fz_grp.copy_(fz_acc)
                else:
                    fx_grp.add_(fx_acc)
                    fz_grp.add_(fz_acc)
            cur_in = dst
        if use_grp_sum:
            inv_grp = 1.0 / float(n_grp)
            fx_grp.mul_(inv_grp)
            fz_grp.mul_(inv_grp)
            if clone_out:
                return (
                    cur_in[0].clone(), cur_in[1].clone(), cur_in[2].clone(), cur_in[3].clone(), cur_in[4].clone(),
                    fx_grp.clone(), ws["fy_zero"], fz_grp.clone(),
                )
            return cur_in[0], cur_in[1], cur_in[2], cur_in[3], cur_in[4], fx_grp, ws["fy_zero"], fz_grp
        if clone_out:
            return (
                cur_in[0].clone(), cur_in[1].clone(), cur_in[2].clone(), cur_in[3].clone(), cur_in[4].clone(),
                fx_acc.clone(), ws["fy_zero"], fz_acc.clone(),
            )
        return cur_in[0], cur_in[1], cur_in[2], cur_in[3], cur_in[4], fx_acc, ws["fy_zero"], fz_acc

    if q_load is not None:
        ql_c = q_load.contiguous()
    elif q_n is not None and q_p is not None:
        ql_ws = ws.get("ql_ws")
        if ql_ws is None or tuple(ql_ws.shape) != tuple(rho0_c.shape):
            ql_ws = torch.empty_like(rho0_c)
            if not is_in_cuda_graph_capture_or_prep(dev):
                ws["ql_ws"] = ql_ws
        torch.add(q_n, q_p, out=ql_ws)
        ql_ws.add_(1.0)
        ql_c = ql_ws
    else:
        ql_c = torch.ones_like(rho0_c)

    # Select two scratch state banks disjoint from rho0_c (so ac==0 reads rho0_c directly with zero copy
    # and the final output is also disjoint from rho0_c, enabling clone_out=False across RK3 substeps).
    ptr0 = rho0_c.data_ptr()
    bank_a = (rho_a, Thm_a, u_a, v_a, w_a)
    bank_b = (rho_b, Thm_b, u_b, v_b, w_b)
    bank_c = (rho_c_ws, Thm_c_ws, u_c_ws, v_c_ws, w_c_ws)
    if ptr0 == rho_a.data_ptr():
        pp0, pp1 = bank_b, bank_c
        st4_pp0 = ws["st4_b"]
    elif ptr0 == rho_b.data_ptr():
        pp0, pp1 = bank_a, bank_c
        st4_pp0 = ws["st4_a"]
    else:
        pp0, pp1 = bank_a, bank_b
        st4_pp0 = ws["st4_a"]

    thm_s, a_p_s, dp_dThm_s, rho_tot_s = (
        ws["thm_s"], ws["a_p_s"], ws["dp_dThm_s"], ws["rho_tot_s"]
    )
    Thm_ref = ws.setdefault("Thm_ref", torch.empty_like(rho0_c))
    rho_x, rho_y, rtot_x_inv, rtot_y_inv = ws["rho_x"], ws["rho_y"], ws["rtot_x_inv"], ws["rtot_y_inv"]
    thm_x_eff, thm_y_eff, tend_u_slow, tend_v_slow = (
        ws["thm_x_eff"], ws["thm_y_eff"], ws["tend_u_slow"], ws["tend_v_slow"]
    )
    tend_w_slow, rho_dw, rho_tot_w, thm_w, dl, diag, du = (
        ws["tend_w_slow"], ws["rho_dw"], ws["rho_tot_w"], ws["thm_w"], ws["dl"], ws["diag"], ws["du"]
    )
    is_3d_grid = (ny > 1 and nx > 1)
    k_sp0 = 0 if (has_cor or (use_fp16_fast and is_3d_grid)) else int(ws["k_sp0"])
    u_dim4 = [nz, n_col, ny, nx]
    f_th4 = [float(p_ref), float(r_d), float(gamma_d), 0.0]
    u_suv_flg = [dz_cols, has_cor, k_sp0, 0]
    f_suv4 = [float(dx), float(dy), 0.0, 0.0]
    n_w_pts = (nz + 1) * M
    n_int = nz - 1

    use_2d_tg_loop = (ny == 1 and 1 < nx <= 128 and nz <= 64 and (128 % nx == 0))
    force_tile8x8 = os.environ.get("AOBA_FORCE_CRM_3D_TILE8X8") == "1"
    use_3d_fused_tg = (
        is_3d_grid
        and (not force_tile8x8)
        and (ny * nx) <= 1600
        and 2 <= nz <= 64
        and (
            (dev.type == "mps" and n_col >= 1)
            or (dev.type == "cuda" and n_col >= 2 * _cuda_sm_count(dev))
        )
    )
    use_3d_tg_loop = False
    if use_2d_tg_loop:
        fx_acc.zero_()
        fy_acc.zero_()
        fz_acc.zero_()

    import math as _math
    rk_taus = (dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)
    if use_3d_fused_tg:
        stride_c = ny * nx
        grp = stride_c if stride_c <= 256 else (192 if stride_c == 576 else (256 if stride_c <= 1024 else 416))
        n_grp = max(int(n_sub_grp), 1)
        inv_ngrp = 1.0 / float(n_grp)
        if "prep_c1_f16" not in ws:
            if "prep_scale" not in ws or tuple(ws["prep_scale"].shape) != (4, nz, n_col):
                ws["prep_scale"] = torch.empty((4, nz, n_col), device=dev, dtype=torch.float32)
            ws["prep_c1_f16"] = torch.empty((6, nz, n_col, ny, nx), device=dev, dtype=torch.float16)
            ws["prep_w_f16"] = torch.empty((3, nz - 1, n_col, ny, nx), device=dev, dtype=torch.float16)
            ws["prep_w_trid"] = torch.empty((4, nz - 1, n_col, ny, nx), device=dev, dtype=torch.float32)
        prep_c0 = ws["prep_c0"]
        prep_scale = ws["prep_scale"]
        prep_c1_f16 = ws["prep_c1_f16"]
        prep_w_f16 = ws["prep_w_f16"]
        prep_w_trid = ws["prep_w_trid"]
        k_s0 = lib.crm_3d_rk3_stage0_nav1_tg
        k_prep = lib.crm_3d_stage_prep_tg
        k_hevi = lib.crm_3d_fast_hevi_tg
        n_thr = (n_col * grp,)
        g_sz = (grp,)
        f_th4_3d = [float(p_ref), float(r_d), float(gamma_d), float(dx)]
        f_s0_1 = [float(dy), float(dt_dyn / 3.0), float(beta_hevi), float(gravity)]
        u_tg_flg = [dz_cols, has_cor, k_sp0, ws3_v]
        f_prep_2 = [float(gravity), 0.0, 0.0, 0.0]
        ptr_a = rho_a.data_ptr()
        ptr_b = rho_b.data_ptr()
        cur_in = (rho0_c, Thm0_c, u0_c, v0_c, w0_c)
        n_ac_stages = [
            max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
            for dtau in rk_taus
        ]

        for sub_i in range(n_grp):
            ptr_s = cur_in[0].data_ptr()
            if ptr_s == ptr_a:
                s_b0, s_b1 = bank_b, bank_c
            elif ptr_s == ptr_b:
                s_b0, s_b1 = bank_a, bank_c
            else:
                s_b0, s_b1 = bank_a, bank_b
            rho_in_s, Thm_in_s, u_in_s, v_in_s, w_in_s = cur_in
            rho_s, Thm_s, u_s, v_s, w_s = cur_in
            for stage_idx, dtau in enumerate(rk_taus):
                n_ac = n_ac_stages[stage_idx]
                dt_ac = dtau / float(n_ac)
                inv_nac = 1.0 / float(n_ac)
                dst = s_b0 if (stage_idx != 1) else s_b1
                accum_mode = (1 if sub_i == 0 else 2) if (stage_idx == 2) else 0
                if stage_idx == 0 and n_ac == 1:
                    k_s0(
                        rho_in_s, Thm_in_s, u_in_s, v_in_s, w_in_s,
                        dst[0], dst[1], dst[2], dst[3], dst[4],
                        ql_c, du_s_c, dv_s_c, dw_s_c, tTh_c, prep_c0,
                        dzc_c, dzw_c, spc_c, spw_c, fcor_c,
                        u_dim4, u_tg_flg,
                        f_th4_3d, f_s0_1,
                        threads=n_thr, group_size=g_sz,
                    )
                else:
                    f_hevi4 = [float(dt_ac), float(beta_hevi), float(gravity), float(dx)]
                    k_prep(
                        rho_s, Thm_s, u_s, v_s, w_s, ql_c, du_s_c, dv_s_c, dw_s_c,
                        dzc_c, dzw_c, spc_c, spw_c, fcor_c,
                        prep_c0, prep_scale, prep_c1_f16, prep_w_f16, prep_w_trid, Thm_ref,
                        u_dim4, u_tg_flg,
                        f_th4_3d,
                        [float(dy), float(dt_dyn), float(dt_ac), float(beta_hevi)],
                        f_prep_2,
                        threads=n_thr, group_size=g_sz,
                    )
                    flux_scale = inv_nac * inv_ngrp
                    k_hevi(
                        rho_in_s, Thm_in_s, u_in_s, v_in_s, w_in_s,
                        dst[0], dst[1], dst[2], dst[3], dst[4],
                        prep_c0, prep_scale, prep_c1_f16, prep_w_f16, prep_w_trid,
                        ql_c, tTh_c, dzc_c, dzw_c, spw_c, Thm_ref,
                        fx_acc, fy_acc, fz_acc,
                        [nz, n_col, (ny << 16) | nx, (int(dz_cols) << 16) | (int(n_ac) << 2) | accum_mode],
                        f_hevi4, [float(dy), float(flux_scale), float(gamma_d), float(dt_dyn)],
                        threads=n_thr, group_size=g_sz,
                    )
                rho_s, Thm_s, u_s, v_s, w_s = dst
            cur_in = dst
        if clone_out:
            return (
                cur_in[0].clone(), cur_in[1].clone(), cur_in[2].clone(), cur_in[3].clone(), cur_in[4].clone(),
                fx_acc.clone(), fy_acc.clone(), fz_acc.clone(),
            )
        return cur_in[0], cur_in[1], cur_in[2], cur_in[3], cur_in[4], fx_acc, fy_acc, fz_acc

    if use_3d_tg_loop or use_2d_tg_loop:
        n_grp = max(int(n_sub_grp), 1)
        inv_ngrp = 1.0 / float(n_grp)
        cur_in = (rho0_c, Thm0_c, u0_c, v0_c, w0_c)
        fx_final = dummy
        fy_final = dummy
        fz_final = dummy
        last_inv_nac = 1.0

        for sub_i in range(n_grp):
            rho_in_sub, Thm_in_sub, u_in_sub, v_in_sub, w_in_sub = cur_in
            rho_s, Thm_s, u_s, v_s, w_s = cur_in
            dst_sub = pp0 if (sub_i % 2 == 0) else pp1

            for stage_idx, dtau in enumerate(rk_taus):
                n_ac = max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
                dt_ac = dtau / float(n_ac)
                inv_nac = 1.0 / float(n_ac)
                if stage_idx == 2:
                    last_inv_nac = inv_nac

                lib.crm_stage_thermo(rho_s, Thm_s, ql_c, thm_s, a_p_s, dp_dThm_s, rho_tot_s, total_pts, f_th4, Thm_ref, threads=total_pts)
                if k_sp0 < nz:
                    n_k_sp = nz - k_sp0
                    u_mean = ws.get("uv_mean_u")
                    v_mean = ws.get("uv_mean_v")
                    if u_mean is None or v_mean is None or tuple(u_mean.shape) != (n_k_sp, n_col):
                        u_mean = torch.empty((n_k_sp, n_col), device=dev, dtype=torch.float32)
                        v_mean = torch.empty((n_k_sp, n_col), device=dev, dtype=torch.float32)
                        ws["uv_mean_u"] = u_mean
                        ws["uv_mean_v"] = v_mean
                    lib.crm_uv_col_mean_tg(
                        u_s, v_s, u_mean, v_mean, [k_sp0, n_k_sp, n_col, ny * nx],
                        threads=(n_k_sp * n_col * 256,), group_size=(256,),
                    )
                else:
                    u_mean = dummy
                    v_mean = dummy
                f_suv4_s = [float(dx), float(dy), float(dt_dyn), float(ws3_v)]
                lib.crm_stage_uv_flux(
                    rho_s, rho_tot_s, thm_s, u_s, v_s, w_s, du_s_c, dv_s_c, u_mean, v_mean,
                    dzw_c, spc_c, fcor_c,
                    rho_x, rho_y, rtot_x_inv, rtot_y_inv, thm_x_eff, thm_y_eff, tend_u_slow, tend_v_slow,
                    u_dim4, u_suv_flg, f_suv4_s, dzc_c, threads=total_pts,
                )
                f_hevi4 = [float(dt_ac), float(beta_hevi), float(gravity), float(dx)]
                f_w_p1 = [float(dy), float(dt_dyn), 0.0, 0.0]
                lib.crm_stage_w_hevi(
                    rho_s, rho_tot_s, thm_s, dp_dThm_s, ql_c, u_s, v_s, w_s, dw_s_c,
                    dzc_c, dzw_c, spw_c,
                    tend_w_slow, rho_dw, rho_tot_w, thm_w, dl, diag, du,
                    u_dim4, int(dz_cols), f_hevi4, f_w_p1, threads=n_int_pts,
                )

                accum = stage_idx == 2
                lib.crm_stage_hevi_factor(dl, diag, du, int(n_int), int(M), threads=M)
                if use_3d_tg_loop:
                    lib.crm_copy_state5(
                        rho_in_sub, Thm_in_sub, u_in_sub, v_in_sub, w_in_sub,
                        dst_sub[0], dst_sub[1], dst_sub[2], dst_sub[3], dst_sub[4],
                        total_pts, n_w_pts, threads=n_w_pts,
                    )
                    accum_i = 1 if accum else 0
                    u_pack = [nz, n_col, (ny << 16) | nx, (int(dz_cols) << 16) | (int(n_ac) << 1) | accum_i]
                    f_p1 = [float(dy), float(inv_nac * inv_ngrp), 0.0, 0.0]
                    grp = ny * nx
                    lib.crm_3d_fast_hevi_loop(
                        st4_pp0, dst_sub[4], ws["fxy_buf"],
                        ws["prep_c0"], ws["prep_c1"], ws["prep_w"],
                        ql_c, tTh_c, dzc_c, dzw_c, spw_c,
                        ws["fxy_acc"], fz_acc, u_pack, f_hevi4, f_p1, Thm_ref,
                        threads=(n_col * grp * 4,), group_size=(grp * 4,),
                    )
                    rho_s, Thm_s, u_s, v_s, w_s = dst_sub
                else:
                    accum_i = 1 if accum else 0
                    lib.crm_copy_state5(
                        rho_in_sub, Thm_in_sub, u_in_sub, v_in_sub, w_in_sub,
                        dst_sub[0], dst_sub[1], dst_sub[2], dst_sub[3], dst_sub[4],
                        total_pts, n_w_pts, threads=n_w_pts,
                    )
                    u_2d4 = [nz, n_col, nx, (int(dz_cols) << 16) | (int(n_ac) << 1) | accum_i]
                    f_2d4 = [float(dt_ac), float(beta_hevi), float(gravity), float(dx)]
                    if nx <= 64 and nz <= 48 and (64 % nx == 0):
                        c_tg = 64 // nx
                        n_tg = (n_col + c_tg - 1) // c_tg
                        kern_2d = lib.crm_2d_fast_hevi_loop if nz <= 32 else lib.crm_2d_fast_hevi_loop_64
                        grp = 64
                    else:
                        c_tg = 128 // nx
                        n_tg = (n_col + c_tg - 1) // c_tg
                        kern_2d = lib.crm_2d_fast_hevi_loop_tg128
                        grp = 128
                    kern_2d(
                        dst_sub[0], dst_sub[1], dst_sub[2], dst_sub[3], dst_sub[4],
                        rho_x, rtot_x_inv, thm_x_eff, a_p_s, dp_dThm_s, ql_c,
                        tend_u_slow, tend_v_slow, tend_w_slow, tTh_c,
                        rho_dw, rho_tot_w, thm_w, dl, diag, du, dzc_c, dzw_c, spw_c,
                        fx_acc, fy_acc, fz_acc, u_2d4, f_2d4, Thm_ref,
                        threads=(n_tg * grp,), group_size=(grp,),
                    )
                    rho_s, Thm_s, u_s, v_s, w_s = dst_sub
            cur_in = dst_sub
        if use_3d_tg_loop:
            fx_final, fy_final, fz_final = fx_acc, fy_acc, fz_acc
        else:
            fscale_2d = last_inv_nac * inv_ngrp
            fx_final = fx_acc * fscale_2d
            fy_final = fy_acc * fscale_2d
            fz_final = fz_acc * fscale_2d
    elif is_3d_grid:
        sm_loop_fn = (
            getattr(lib, "crm_rk3_hevi_sm_loop", None)
            if (dev.type == "cuda" and os.environ.get("AOBA_FORCE_PY_CRM_LOOP") != "1")
            else None
        )
        if sm_loop_fn is None and dev.type == "mps":
            _mps_b_env = int(os.environ.get("AOBA_MPS_CRM_BCOL", "0") or 0)
            if _mps_b_env > 0:
                b_col_py = min(n_col, _mps_b_env)
            else:
                _col_slc_bytes = 64 * max(nz, 1) * max(ny * nx, 1)
                _cap_b = max(1, (72 * 1024 * 1024) // max(_col_slc_bytes, 1))
                _n_chk = (n_col + _cap_b - 1) // _cap_b
                b_col_py = (n_col + _n_chk - 1) // _n_chk
        else:
            b_col_py = n_col

        _pack_key = ("pack56_bcol", int(b_col_py))
        if ws.get("_crm_pack56_key") != _pack_key:
            ws["_crm_pack56_key"] = _pack_key
            ws["th_lin2"] = torch.empty((nz, b_col_py, ny, nx, 2), device=dev, dtype=torch.float32)
            ws["uv_tot2"] = torch.empty((nz, b_col_py, ny, nx, 2), device=dev, dtype=torch.float32)
            ws["c_anom_h4"] = torch.empty((nz, b_col_py, ny, nx, 2), device=dev, dtype=torch.int32)
            ws["th_slow_h4"] = torch.empty((nz, b_col_py, ny, nx, 2), device=dev, dtype=torch.int32)
            ws["hevi_w_f4"] = torch.empty((nz - 1, b_col_py, ny, nx, 4), device=dev, dtype=torch.float32)
            ws["hevi_w_h4"] = torch.empty((nz - 1, b_col_py, ny, nx, 2), device=dev, dtype=torch.int32)
        prep_scale = ws.get("prep_scale")
        if prep_scale is None or tuple(prep_scale.shape) != (4, nz, n_col):
            prep_scale = torch.empty((4, nz, n_col), device=dev, dtype=torch.float32)
            ws["prep_scale"] = prep_scale
        n_k_sp = max(nz - k_sp0, 1)
        u_mean_ws = ws.get("uv_mean_u")
        v_mean_ws = ws.get("uv_mean_v")
        if u_mean_ws is None or v_mean_ws is None or tuple(u_mean_ws.shape) != (n_k_sp, n_col):
            u_mean_ws = torch.empty((n_k_sp, n_col), device=dev, dtype=torch.float32)
            v_mean_ws = torch.empty((n_k_sp, n_col), device=dev, dtype=torch.float32)
            ws["uv_mean_u"] = u_mean_ws
            ws["uv_mean_v"] = v_mean_ws
        th_lin2 = ws["th_lin2"]
        uv_tot2 = ws["uv_tot2"]
        c_anom_h4 = ws["c_anom_h4"]
        th_slow_h4 = ws["th_slow_h4"]
        hevi_w_f4 = ws["hevi_w_f4"]
        hevi_w_h4 = ws["hevi_w_h4"]

        n_grp = max(int(n_sub_grp), 1)
        _tmode_env = os.environ.get("AOBA_CRM_HEVI_TILE_MODE", "").strip().lower()
        if not _tmode_env and os.environ.get("AOBA_FORCE_CRM_TZ8", "").strip() == "1":
            _tmode_env = "8x4"
        if _tmode_env in ("8x8x4", "8x8x6", "8x8x8", "8x4", "8x8") and (2 <= nz <= 64) and ny >= 2 and nx >= 2:
            tile_mode = _tmode_env
        elif (2 <= nz <= 64) and ny >= 2 and nx >= 2 and dev.type == "mps":
            tile_mode = "8x8"
        elif (2 <= nz <= 64) and ny >= 2 and nx >= 2 and dev.type == "cuda":
            tile_mode = "8x4"
        else:
            tile_mode = "8x8"
        _wz_env = os.environ.get("AOBA_CRM_HEVI_WARPS_Z", "").strip()
        _wz_def = 12 if nz <= 48 else 8
        hevi_warps_z = int(_wz_env) if (_wz_env in ("8", "12", "16") and nz <= 48) else _wz_def
        if tile_mode == "8x8x4" and nz <= 48:
            tiles_per_col = ((nx + 7) // 8) * ((ny + 7) // 8)
            gs_tile = 256
        elif tile_mode == "8x8x6" and nz <= 48:
            tiles_per_col = ((nx + 7) // 8) * ((ny + 7) // 8)
            gs_tile = 384
        elif tile_mode == "8x8x8" and nz <= 48:
            tiles_per_col = ((nx + 7) // 8) * ((ny + 7) // 8)
            gs_tile = 512
        elif tile_mode == "8x4":
            tiles_per_col = ((nx + 7) // 8) * ((ny + 3) // 4)
            gs_tile = hevi_warps_z * 32
        else:
            tile_mode = "8x8"
            tiles_per_col = ((nx + 7) // 8) * ((ny + 7) // 8)
            gs_tile = 64
        n_tile_thr = n_col * tiles_per_col * gs_tile
        n_ac_stages = [
            max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
            for dtau in rk_taus
        ]
        banks = (bank_a, bank_b, bank_c)
        ptr_cur = rho0_c.data_ptr()
        if ptr_cur == rho_a.data_ptr():
            init_slot = 0
        elif ptr_cur == rho_b.data_ptr():
            init_slot = 1
        elif ptr_cur == rho_c_ws.data_ptr():
            init_slot = 2
        else:
            init_slot = 3
        if init_slot < 3 and sm_loop_fn is not None:
            # The native loop reads all five fields from the bank that holds `rho_d`. Fields updated since the last call
            # (physics between two moist subcycles) live elsewhere: bring them into that bank first.
            for bank_f, cur_f in zip(banks[init_slot][1:], (Thm0_c, u0_c, v0_c, w0_c)):
                if cur_f.data_ptr() != bank_f.data_ptr():
                    bank_f.copy_(cur_f)

        if sm_loop_fn is not None:
            from aoba.autotune import launch_1d_tuned

            t_th, gs_th = launch_1d_tuned(total_pts, "crm_stage_thermo_pack", 256, dev)
            t_uv, gs_uv = launch_1d_tuned(total_pts, "crm_stage_uv_pack", 256, dev)
            t_wh, gs_wh = launch_1d_tuned(n_int_pts, "crm_stage_w_hevi_pack", 256, dev)
            t_hf, gs_hf = launch_1d_tuned(M, "crm_stage_hevi_factor_pack", 64, dev)
            final_slot = int(sm_loop_fn(
                rho0_c, Thm0_c, u0_c, v0_c, w0_c,
                rho_a, Thm_a, u_a, v_a, w_a,
                rho_b, Thm_b, u_b, v_b, w_b,
                rho_c_ws, Thm_c_ws, u_c_ws, v_c_ws, w_c_ws,
                ql_c, du_s_c, dv_s_c, dw_s_c, tTh_c,
                dzc_c, dzw_c, spc_c, spw_c, fcor_c,
                thm_s, a_p_s, rho_tot_s, th_lin2, prep_scale, u_mean_ws, v_mean_ws,
                uv_tot2, c_anom_h4, th_slow_h4, hevi_w_f4, hevi_w_h4,
                fx_acc, fy_acc, fz_acc,
                u_dim4, u_suv_flg,
                [float(p_ref), float(r_d), float(gamma_d), float(dx)],
                [float(dy), float(dt_dyn), float(beta_hevi), float(gravity)],
                [int(n_ac_stages[0]), int(n_ac_stages[1]), int(n_ac_stages[2]), int(n_grp)],
                int(init_slot) | (0x100 if use_fp16_fast else 0) | (0x200 if ws3_v else 0),
                int(t_th[0] if isinstance(t_th, (tuple, list)) else t_th), int(gs_th),
                int(t_uv[0] if isinstance(t_uv, (tuple, list)) else t_uv), int(gs_uv),
                int(t_wh[0] if isinstance(t_wh, (tuple, list)) else t_wh), int(gs_wh),
                int(t_hf[0] if isinstance(t_hf, (tuple, list)) else t_hf), int(gs_hf),
                int(n_tile_thr), int(gs_tile),
            ))
            rho_s, Thm_s, u_s, v_s, w_s = banks[final_slot]
            fx_final, fy_final, fz_final = fx_acc, fy_acc, fz_acc
        else:
            inv_dx = 1.0 / float(dx)
            inv_dy = 1.0 / float(dy)
            inv_ngrp = 1.0 / float(n_grp)
            stride_c = ny * nx
            tiles_uv = ((nx + 15) // 16) * ((ny + 7) // 8)
            # Dense half-precision `w` intermediates of a later column block would overwrite finished float32 `w`
            use_fp16_py = bool(use_fp16_fast and b_col_py >= n_col and (n_grp == 1 or init_slot == 3))
            out_slot = init_slot
            for col_0 in range(0, n_col, b_col_py):
                cur_b = min(b_col_py, n_col - col_0)
                M_s = cur_b * stride_c
                n_tile_thr_c = cur_b * tiles_per_col * gs_tile
                cur_slot = init_slot
                cur_in = (rho0_c, Thm0_c, u0_c, v0_c, w0_c)
                for sub_i in range(n_grp):
                    if cur_slot == 0:
                        b0_i, b1_i = 1, 2
                    elif cur_slot == 1:
                        b0_i, b1_i = 0, 2
                    else:
                        b0_i, b1_i = 0, 1
                    s_in = cur_in
                    s_stage = cur_in
                    for stage_idx, dtau in enumerate(rk_taus):
                        n_ac = n_ac_stages[stage_idx]
                        dt_ac = dtau / float(n_ac)
                        flux_scale = (1.0 / float(n_ac)) * inv_ngrp
                        rho_st, Thm_st, u_st, v_st, w_st = s_stage
                        lib.crm_stage_thermo_chunk(
                            rho_st, Thm_st, ql_c, thm_s, a_p_s, rho_tot_s, th_lin2, prep_scale,
                            [nz, n_col, stride_c, col_0], int(cur_b), f_th4,
                            threads=nz * M_s,
                        )
                        if k_sp0 < nz:
                            n_k_sp_run = nz - k_sp0
                            lib.crm_uv_col_mean_chunk(
                                u_st, v_st, u_mean_ws, v_mean_ws,
                                [k_sp0, n_k_sp_run, n_col, stride_c], [col_0, cur_b, 0, 0],
                                threads=(n_k_sp_run * cur_b * 256,), group_size=(256,),
                            )
                        lib.crm_stage_uv_tile16x8(
                            rho_st, rho_tot_s, thm_s, a_p_s, ql_c, u_st, v_st, w_st, du_s_c, dv_s_c, tTh_c,
                            u_mean_ws, v_mean_ws, dzw_c, spc_c, fcor_c,
                            uv_tot2, c_anom_h4, th_slow_h4, prep_scale,
                            u_dim4, [int(u_suv_flg[0]), int(u_suv_flg[1]), int(u_suv_flg[2]), (col_0 << 16) | cur_b],
                            [float(dx), float(dy), float(dt_dyn), float(ws3_v)], dzc_c,
                            threads=(nz * cur_b * tiles_uv * 128,), group_size=(128,),
                        )
                        lib.crm_stage_w_hevi_tile16x8(
                            rho_st, rho_tot_s, thm_s, a_p_s, th_lin2, ql_c, u_st, v_st, w_st, dw_s_c,
                            dzc_c, dzw_c, spw_c, hevi_w_f4, hevi_w_h4, prep_scale,
                            u_dim4, [int(dz_cols), col_0, cur_b, 0],
                            [float(dt_ac), float(beta_hevi), float(gravity), float(dx)],
                            [float(dy), float(dt_dyn), 0.0, 0.0],
                            threads=(n_int * cur_b * tiles_uv * 128,), group_size=(128,),
                        )
                        if n_int <= 64:
                            lib.crm_stage_hevi_factor_pack_tz8(
                                hevi_w_f4, int(n_int), int(M_s),
                                threads=(((int(M_s) + 31) // 32) * 256,), group_size=(256,),
                            )
                        else:
                            gs_hf_m = 32 if int(M_s) <= 32768 else 64
                            lib.crm_stage_hevi_factor_pack(
                                hevi_w_f4, int(n_int), int(M_s),
                                threads=(((int(M_s) + gs_hf_m - 1) // gs_hf_m) * gs_hf_m,), group_size=(gs_hf_m,),
                            )

                        cur_ac = s_in
                        cur_ac_idx = cur_slot
                        nxt_ac_idx = b0_i
                        nxt_ac = banks[b0_i]
                        accum_st = (stage_idx == 2)
                        stage_fp16 = bool(use_fp16_py and n_ac >= 2)
                        f_t0 = [float(dt_ac), float(beta_hevi), float(gravity), 0.0]
                        f_t1 = [float(inv_dx), float(inv_dy), float(flux_scale), float(dt_dyn)]
                        for ac_i in range(n_ac):
                            acc_mode = 0 if not accum_st else (1 if (sub_i == 0 and ac_i == 0) else 2)
                            if stage_fp16:
                                fp16_bits = (4 if ac_i > 0 else 0) | (8 if (ac_i + 1 < n_ac) else 0)
                                acc_mode |= fp16_bits
                            rho_c, Thm_c, u_c, v_c, w_c = cur_ac
                            rho_n, Thm_n, u_n, v_n, w_n = nxt_ac
                            if tile_mode == "8x8x4" and nz <= 48:
                                tile_fn = lib.crm_fast_uv_hevi_tile8x8x4
                            elif tile_mode == "8x8x6" and nz <= 48:
                                tile_fn = lib.crm_fast_uv_hevi_tile8x8x6
                            elif tile_mode == "8x8x8" and nz <= 48:
                                tile_fn = lib.crm_fast_uv_hevi_tile8x8x8
                            elif tile_mode == "8x4":
                                if nz <= 48:
                                    tile_fn = (
                                        lib.crm_fast_uv_hevi_tile8x4x16
                                        if hevi_warps_z == 16
                                        else (lib.crm_fast_uv_hevi_tile8x4x12 if hevi_warps_z == 12 else lib.crm_fast_uv_hevi_tile8x4x8)
                                    )
                                else:
                                    tile_fn = lib.crm_fast_uv_hevi_tile8x4x8_64
                            else:
                                tile_fn = lib.crm_fast_uv_hevi_tile8x8
                            tile_fn(
                                rho_c, Thm_c, u_c, v_c, w_c,
                                uv_tot2, c_anom_h4, th_slow_h4, th_lin2, hevi_w_f4, hevi_w_h4, prep_scale,
                                dzc_c, dzw_c, spw_c, ql_c,
                                rho_n, Thm_n, u_n, v_n, w_n, fx_acc, fy_acc, fz_acc,
                                u_dim4, [int(dz_cols), acc_mode, col_0, cur_b], f_t0, f_t1,
                                threads=(n_tile_thr_c,), group_size=(gs_tile,),
                            )
                            cur_ac = nxt_ac
                            cur_ac_idx = nxt_ac_idx
                            nxt_ac_idx = b1_i if cur_ac_idx == b0_i else b0_i
                            nxt_ac = banks[nxt_ac_idx]
                        s_stage = cur_ac
                        s_stage_idx = cur_ac_idx
                    cur_in = s_stage
                    cur_slot = s_stage_idx
                out_slot = cur_slot
            if use_fp16_py and n_ac_stages[2] >= 2:
                lib.crm_reconstruct_rho_from_flux(
                    rho0_c, fx_acc, fy_acc, fz_acc, dzc_c, banks[out_slot][0],
                    u_dim4, int(dz_cols), [float(n_grp) * float(dt_dyn), float(inv_dx), float(inv_dy), 0.0],
                    threads=total_pts,
                )
            rho_s, Thm_s, u_s, v_s, w_s = banks[out_slot]
            fx_final, fy_final, fz_final = fx_acc, fy_acc, fz_acc
    else:
        n_grp = max(int(n_sub_grp), 1)
        inv_ngrp = 1.0 / float(n_grp)
        cur_in = (rho0_c, Thm0_c, u0_c, v0_c, w0_c)
        banks = (bank_a, bank_b, bank_c)
        ptr_cur = rho0_c.data_ptr()
        cur_slot = 0 if ptr_cur == rho_a.data_ptr() else (1 if ptr_cur == rho_b.data_ptr() else (2 if ptr_cur == rho_c_ws.data_ptr() else 3))
        for sub_i in range(n_grp):
            if cur_slot == 0:
                b0_i, b1_i = 1, 2
            elif cur_slot == 1:
                b0_i, b1_i = 0, 2
            else:
                b0_i, b1_i = 0, 1
            s_in = cur_in
            s_stage = cur_in
            s_stage_idx = cur_slot
            for stage_idx, dtau in enumerate(rk_taus):
                n_ac = max(1, int(_math.ceil(dtau / max(dt_ac_max, 0.1))))
                dt_ac = dtau / float(n_ac)
                inv_nac = 1.0 / float(n_ac)
                rho_st, Thm_st, u_st, v_st, w_st = s_stage
                lib.crm_stage_thermo(rho_st, Thm_st, ql_c, thm_s, a_p_s, dp_dThm_s, rho_tot_s, total_pts, f_th4, Thm_ref, threads=total_pts)
                if k_sp0 < nz:
                    u_mean = mean_2d(u_st[k_sp0:]).contiguous()
                    v_mean = mean_2d(v_st[k_sp0:]).contiguous()
                else:
                    u_mean = dummy
                    v_mean = dummy
                f_suv4_s = [float(dx), float(dy), float(dtau), float(ws3_v)]
                lib.crm_stage_uv_flux(
                    rho_st, rho_tot_s, thm_s, u_st, v_st, w_st, du_s_c, dv_s_c, u_mean, v_mean,
                    dzw_c, spc_c, fcor_c,
                    rho_x, rho_y, rtot_x_inv, rtot_y_inv, thm_x_eff, thm_y_eff, tend_u_slow, tend_v_slow,
                    u_dim4, u_suv_flg, f_suv4_s, dzc_c, threads=total_pts,
                )
                f_hevi4 = [float(dt_ac), float(beta_hevi), float(gravity), float(dx)]
                f_w_p1 = [float(dy), float(dtau), 0.0, 0.0]
                lib.crm_stage_w_hevi(
                    rho_st, rho_tot_s, thm_s, dp_dThm_s, ql_c, u_st, v_st, w_st, dw_s_c,
                    dzc_c, dzw_c, spw_c,
                    tend_w_slow, rho_dw, rho_tot_w, thm_w, dl, diag, du,
                    u_dim4, int(dz_cols), f_hevi4, f_w_p1, threads=n_int_pts,
                )
                lib.crm_stage_hevi_factor(dl, diag, du, int(n_int), int(M), threads=M)

                accum = stage_idx == 2
                flux_scale = inv_nac * inv_ngrp
                f_uv4 = [float(dt_ac), float(dx), float(dy), float(flux_scale)]
                f_hevi_p1 = [float(dy), float(flux_scale), 0.0, 0.0]
                cur = s_in
                cur_idx_a = cur_slot
                nxt_idx_a = b0_i
                nxt = banks[b0_i]
                for ac_i in range(n_ac):
                    acc_mode = 0 if not accum else (1 if (sub_i == 0 and ac_i == 0) else 2)
                    u_flg4 = [int(dz_cols), acc_mode, 0, 0]
                    rho_c, Thm_c, u_c, v_c, w_c = cur
                    rho_n, Thm_n, u_n, v_n, w_n = nxt
                    lib.crm_fast_uv_flux(
                        rho_x, rho_y, rtot_x_inv, rtot_y_inv, a_p_s, dp_dThm_s,
                        tend_u_slow, tend_v_slow, Thm_c, u_c, v_c,
                        u_n, v_n, fx_buf, fy_buf, fx_acc, fy_acc,
                        u_dim4, acc_mode, f_uv4, Thm_ref, threads=total_pts,
                    )
                    lib.crm_fast_hevi_col(
                        rho_c, Thm_c, w_c, fx_buf, fy_buf, thm_x_eff, thm_y_eff,
                        a_p_s, dp_dThm_s, ql_c, tend_w_slow, tTh_c,
                        rho_dw, rho_tot_w, thm_w, dl, diag, du, dzc_c, dzw_c, spw_c,
                        rho_n, Thm_n, w_n, fz_acc,
                        u_dim4, u_flg4, f_hevi4, f_hevi_p1, Thm_ref, threads=M,
                    )
                    cur = nxt
                    cur_idx_a = nxt_idx_a
                    nxt_idx_a = b1_i if cur_idx_a == b0_i else b0_i
                    nxt = banks[nxt_idx_a]
                s_stage = cur
                s_stage_idx = cur_idx_a
            cur_in = s_stage
            cur_slot = s_stage_idx
        rho_s, Thm_s, u_s, v_s, w_s = cur_in
        fx_final, fy_final, fz_final = fx_acc, fy_acc, fz_acc

    if clone_out:
        return rho_s.clone(), Thm_s.clone(), u_s.clone(), v_s.clone(), w_s.clone(), fx_final, fy_final, fz_final
    return rho_s, Thm_s, u_s, v_s, w_s, fx_final, fy_final, fz_final
