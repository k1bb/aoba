"""Online Active-Learning & Self-Distilling 2D CRM Acceleration Module for AOBA.

Accelerates Superparameterized (SP) integrations on both Apple Silicon (MPS) and NVIDIA
(CUDA) GPUs by running AOBA's genuine nonhydrostatic 2D CRM on a rotating spatially
stratified teacher subset (`1 / stride` columns per step, default `1 / 13` with continuous
convective-memory dwell + epistemic uncertainty-guided active fallback) while a lightweight,
architecture-constrained 1D-ResNet student emulator predicts subgrid convective, turbulent,
and microphysical tendencies on the remaining columns via dense GPU matrix operations.

Key Scientific & Numerical Guarantees
-------------------------------------
1. **Map-Free Universal Input Features**: Uses strictly local thermodynamic, dynamical,
   radiative, and surface-flux profiles (zero geographic `lat`/`lon` or lookup-table inputs)
   so online adaptation generalizes across present-day, $4\\times\\mathrm{CO}_2$, paleoclimate,
   and exoplanet regimes.
2. **Exact Algebraic Column Conservation (Beucler et al., 2021)**:
   - Total column water mass ($\\sum_k \\Delta m_k (q_n + q_p) + P_{\\mathrm{tot}} = W_{\\mathrm{pre}} + E\\Delta t$)
     is closed analytically to float32 machine precision with strict non-negativity of
     $q_v, q_c, q_i, q_p, P_{\\mathrm{rain}}, P_{\\mathrm{snow}}$.
   - Column moist enthalpy change ($c_p \\sum_k \\Delta m_k \\Pi_k \\Delta\\theta_{m,k}$) matches
     exact surface sensible heat flux plus net latent heating from phase changes and
     precipitation to machine precision.
   - Column horizontal momentum change ($\\sum_k \\Delta m_k \\Delta u_k, \\Delta v_k$) matches
     exact surface wind-stress impulse $(\\tau_x \\Delta t, \\tau_y \\Delta t)$ to machine precision.
3. **Unbroken Convective Memory & Zero Catastrophic Forgetting**:
   - Each rotating teacher cohort remains on the genuine 2D CRM for a continuous dwell window
     (`dwell_steps = 12`) so embedded cloud/cold-pool memory stays intact.
   - A GPU-resident dual-zone replay buffer (recency ring + long-horizon reservoir) prevents
     seasonal/latitudinal forgetting without CPU–GPU stalls.
   - A 2-head epistemic ensemble routes high-uncertainty / out-of-distribution columns to the
     genuine 2D CRM teacher automatically.

References
----------
- Beucler, T., Pritchard, M., Rasp, S., Ott, J., Baldi, P., & Gentine, P. (2021).
  Enforcing analytic constraints in neural networks emulating physical systems.
  *Physical Review Letters*, 126(9), 098302.
- Yu, S., Hannah, W., Peng, L., et al. (2023/2025). ClimSim / ClimSim-Online: A large
  multi-scale dataset and framework for hybrid ML-physics climate emulation.
  *NeurIPS 2023* / *JMLR 2025*.
- Kochkov, D., Yuval, J., Langmore, I., et al. (2024). Neural general circulation models
  for weather and climate. *Nature*, 632, 1060-1066.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from aoba import constants as C
from aoba.kernels import (
    can_use_autograd_metal,
    can_use_elem_metal,
    dispatch_crm_distill_closure_metal,
    dispatch_crm_distill_extract_metal,
    dispatch_crm_ens_mean_unc_transpose_metal,
    dispatch_crm_evap_scan_bwd_metal,
    dispatch_crm_evap_scan_fwd_metal,
    dispatch_crm_plume_scan_bwd_metal,
    dispatch_crm_plume_scan_fwd_metal,
    dispatch_crm_spatial_head_metal,
    dispatch_rad_distill_closure_metal,
    dispatch_rad_distill_extract_metal,
    mean_2d,
    sum_2d,
)
from aoba.runtime import (
    can_use_cuda_graph,
    get_obj_cuda_graph_uid,
    resolve_device_index,
    run_cuda_graph_cached,
    run_cuda_graph_train_step,
    step_optimizer_zero_sync,
)
from aoba.thermodynamics import diagnose_pressure_temperature, qsat_mixed_val


def _pick_coprime_stride(mod_n: int) -> int:
    """Return an odd prime stride strictly coprime to `mod_n` for duplicate-free reservoir indexing."""
    m = max(int(mod_n), 1)
    if m <= 1:
        return 1
    for p in (2654435761, 1000003, 999983, 65537, 131, 97, 31, 13, 3):
        if math.gcd(p, m) == 1:
            return p
    return 1


_BF16_AMP_CACHE: dict[tuple[str, int], bool] = {}


def _can_use_bf16_amp(dev: torch.device) -> bool:
    """Return whether `torch.amp.autocast(dev.type, bfloat16)` runs cleanly on `dev` (CUDA & MPS)."""
    key = (dev.type, resolve_device_index(dev))
    cached = _BF16_AMP_CACHE.get(key)
    if cached is not None:
        return cached
    ok = False
    if dev.type == "cuda":
        ok = bool(torch.cuda.is_bf16_supported())
    elif dev.type == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            with torch.no_grad(), torch.amp.autocast("mps", dtype=torch.bfloat16):
                _a = torch.ones((2, 4), device=dev, dtype=torch.float32)
                _w = torch.ones((4, 4), device=dev, dtype=torch.float32)
                _y = torch.nn.functional.linear(_a, _w)
                ok = (_y.dtype == torch.bfloat16)
        except Exception:
            ok = False
    _BF16_AMP_CACHE[key] = ok
    return ok


def _get_ossp_amp_dtype(dev: torch.device, *, for_training: bool = False) -> torch.dtype | None:
    """Return optimal autocast dtype for OSSP ML layers (`bf16` on supported CUDA/MPS, or `None` for fp32)."""
    mode = "auto"
    try:
        from aoba.autotune import get_tuned_flag

        mode = str(get_tuned_flag("ossp_amp_dtype", "auto", dev)).lower()
    except Exception:
        mode = "auto"
    if mode in ("fp32", "float32", "off", "none"):
        return None
    if mode in ("fp16", "float16"):
        # IEEE fp16 is disallowed for physical ESM ML emulators; keep bf16 strictly on CUDA for legacy fp16 flags.
        return torch.bfloat16 if (dev.type == "cuda" and _can_use_bf16_amp(dev)) else None
    if mode in ("bf16", "bfloat16", "auto"):
        return torch.bfloat16 if _can_use_bf16_amp(dev) else None
    return None


def _replay_stride_indices(ptr: int, stride: int, count: int, mod_n: int, device: torch.device) -> torch.Tensor:
    """Generate `count <= mod_n` strictly unique modulo-`mod_n` slot indices on `device`."""
    return (int(ptr) + torch.arange(int(count), device=device, dtype=torch.int64) * int(stride)) % max(int(mod_n), 1)


def _reservoir_blend(buf: torch.Tensor, idx: torch.Tensor, cand: torch.Tensor, accept: torch.Tensor) -> None:
    """Blend candidate rows into strictly unique reservoir slots without CPU-GPU sync."""
    view_shape = (int(accept.shape[0]),) + (1,) * (buf.ndim - 1)
    old = buf.index_select(0, idx)
    buf.index_copy_(0, idx, torch.where(accept.view(view_shape), cand, old))


# ---------------------------------------------------------------------------
# 1. Universal Map-Free Feature Extraction & Exact Physical Conservation
# ---------------------------------------------------------------------------
CRM_DISTILL_CLOSURE_VERSION: int = 83  # Bump whenever closure parameterization/semantics change
_N_PROF_IN = 17      # 17 vertical profile channels per level (+ccn_aero, q_dust, inp_bc)
_N_STRUCT_IN = 16    # 2D/3D periodic surface heterogeneity + atmospheric organization invariants
_N_SCAL_IN = 7 + _N_STRUCT_IN  # 7 cell-mean boundary forcings + 16 spatial-clustering invariants = 23
_N_PROF_OUT = 11     # (0:d_temp_raw, 1:d_qn_raw, 2:d_qp_raw, 3:logit_fc, 4:logit_fi, 5:d_u_raw, 6:d_v_raw, 7:logit_fcld, 8:raw_c_sed_i, 9:logit_fout_plume, 10:raw_c_sed_p)
_N_SCAL_OUT = 3      # (raw_ptot_frac, logit_fsnow, logit_fprec)


def compute_periodic_spatial_stats(
    field_3d: torch.Tensor,  # [N, ny, nx]
    dx: float,
    dy: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute translation/rotation-invariant 2D/3D periodic spatial clustering descriptors.

    Works seamlessly for both 2D (`ny == 1, nx >= 2`) and 3D (`ny >= 2, nx >= 2`) periodic
    CRM domains, capturing:
      1. `std`: subgrid fluctuation amplitude $\\sigma_\\phi = \\sqrt{\\mathrm{Var}(\\phi)}$.
      2. `moran_i`: periodic nearest-neighbor Moran's $I \\in [-1, +1]$ ($+1$ for coherent
         contiguous patches/clusters; $-1$ for fine scattered/checkerboard patches; $0$ for
         horizontally uniform fields).
      3. `l_patch_km`: characteristic physical patch length scale [km]
         $L_{\\mathrm{patch}} = \\sqrt{2\\,\\mathrm{Var}(\\phi) / (\\langle|\\nabla \\phi'|^2\\rangle_{\\mathrm{iso}} + \\epsilon)}$
         (Patton et al., 2005 control length for thermally driven mesoscale land breezes).
    """
    n_col, ny, nx = field_3d.shape
    dev = field_3d.device
    dtype = field_3d.dtype
    if ny * nx <= 1:
        z = torch.zeros(n_col, device=dev, dtype=dtype)
        return z, z, z

    dx_m = max(float(dx), 1.0)
    dy_m = max(float(dx if dy is None else dy), 1.0)
    anom = field_3d - mean_2d(field_3d, keepdim=True)
    var = mean_2d(anom * anom)
    std = torch.sqrt(torch.clamp(var, min=0.0))
    active = var > 1.0e-12

    cov_acc = torch.zeros_like(var)
    grad_acc = torch.zeros_like(var)
    n_axes = 0
    if nx > 1:
        ax_next = torch.roll(anom, shifts=-1, dims=-1)
        cov_acc = cov_acc + mean_2d(anom * ax_next)
        diff_x = ax_next - anom
        grad_acc = grad_acc + mean_2d(diff_x * diff_x) * (1.0 / (dx_m * dx_m))
        n_axes += 1
    if ny > 1:
        ay_next = torch.roll(anom, shifts=-1, dims=-2)
        cov_acc = cov_acc + mean_2d(anom * ay_next)
        diff_y = ay_next - anom
        grad_acc = grad_acc + mean_2d(diff_y * diff_y) * (1.0 / (dy_m * dy_m))
        n_axes += 1

    inv_axes = 1.0 / float(max(n_axes, 1))
    cov_nn = cov_acc * inv_axes
    grad_iso = grad_acc * inv_axes

    moran_i = torch.where(
        active,
        torch.clamp(cov_nn / torch.clamp(var, min=1.0e-12), min=-1.0, max=1.0),
        torch.zeros_like(var),
    )
    l_patch_m = torch.where(
        active & (grad_iso > 1.0e-24),
        torch.sqrt(torch.clamp(2.0 * var / torch.clamp(grad_iso, min=1.0e-24), min=0.0)),
        torch.zeros_like(var),
    )
    l_patch_km = l_patch_m * 1.0e-3
    return std, moran_i, l_patch_km


def _compute_subgrid_structure_core(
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
    n_col = int(shf_3d.shape[0])
    sfc_stack = torch.cat([shf_3d, lhf_3d, t_rad_3d, alb_vis_3d], dim=0)
    s_std, s_mi, s_lp = compute_periodic_spatial_stats(sfc_stack, dxs, dys)
    shf_std, lhf_std, tr_std, alb_std = s_std.split(n_col, dim=0)
    shf_mi, lhf_mi, tr_mi, alb_mi = s_mi.split(n_col, dim=0)
    shf_lp, lhf_lp, tr_lp, _ = s_lp.split(n_col, dim=0)

    a_shf = shf_3d - mean_2d(shf_3d, keepdim=True)
    a_lhf = lhf_3d - mean_2d(lhf_3d, keepdim=True)
    cov_sl = mean_2d(a_shf * a_lhf)
    denom_sl = shf_std * lhf_std
    rho_shf_lhf = torch.where(
        denom_sl > 1.0e-4,
        torch.clamp(cov_sl / torch.clamp(denom_sl, min=1.0e-4), min=-1.0, max=1.0),
        torch.zeros_like(cov_sl),
    )

    if skip_atmo_org:
        z_org = torch.zeros_like(shf_std)
        qn_std_f = z_org
        qn_mi = z_org
        qn_lp_f = z_org
        w_rms_f = z_org
    else:
        qn_col_3d = qn_4d.mean(dim=0)
        qn_std, qn_mi, qn_lp = compute_periodic_spatial_stats(qn_col_3d, dx, dy)
        w_rms = torch.sqrt(torch.clamp(mean_2d(w_4d * w_4d).mean(dim=0), min=0.0))
        qn_std_f = torch.log1p(torch.clamp(qn_std, min=0.0) * 1.0e3)
        qn_lp_f = torch.log1p(torch.clamp(qn_lp, 0.0, 200.0))
        w_rms_f = torch.clamp(w_rms, 0.0, 10.0)

    return torch.stack([
        torch.clamp(shf_std * 0.01, 0.0, 5.0),
        shf_mi,
        torch.log1p(torch.clamp(shf_lp, 0.0, 200.0)),
        torch.clamp(lhf_std * 0.01, 0.0, 5.0),
        lhf_mi,
        torch.log1p(torch.clamp(lhf_lp, 0.0, 200.0)),
        rho_shf_lhf,
        torch.clamp(tr_std * 0.2, 0.0, 5.0),
        tr_mi,
        torch.log1p(torch.clamp(tr_lp, 0.0, 200.0)),
        torch.clamp(alb_std * 5.0, 0.0, 5.0),
        alb_mi,
        qn_std_f,
        qn_mi,
        qn_lp_f,
        w_rms_f,
    ], dim=1).contiguous()


def compute_subgrid_structure_features(
    shf_3d: torch.Tensor,       # [N, ny_s, nx_s] sensible heat flux [W m^-2]
    lhf_3d: torch.Tensor,       # [N, ny_s, nx_s] latent heat flux [W m^-2]
    t_rad_3d: torch.Tensor,     # [N, ny_s, nx_s] radiative surface temperature [K]
    alb_vis_3d: torch.Tensor,   # [N, ny_s, nx_s] visible direct albedo [-]
    qn_4d: torch.Tensor,        # [nz, N, ny, nx] total non-precipitating water [kg kg^-1]
    w_4d: torch.Tensor,         # [nz+1, N, ny, nx] vertical velocity [m s^-1]
    dx: float,
    dy: float | None = None,
    *,
    dx_sfc: float | None = None,
    dy_sfc: float | None = None,
    skip_atmo_org: bool = False,
) -> torch.Tensor:
    """Build universal `[N, 16]` dimensionless 2D/3D surface-heterogeneity & organization features."""
    from aoba.kernels import dispatch_ossp_subgrid_struct_metal
    from aoba.runtime import maybe_cuda_compile

    dxs = dx if dx_sfc is None else dx_sfc
    dys = dy if dy_sfc is None else dy_sfc
    if (
        can_use_elem_metal(shf_3d)
        and int(shf_3d.shape[1] * shf_3d.shape[2]) <= 64
        and int(qn_4d.shape[2] * qn_4d.shape[3]) <= 64
    ):
        return dispatch_ossp_subgrid_struct_metal(
            shf_3d=shf_3d, lhf_3d=lhf_3d, t_rad_3d=t_rad_3d, alb_vis_3d=alb_vis_3d,
            qn_4d=qn_4d, w_4d=w_4d, dx=dx, dy=dy, dxs=dxs, dys=dys,
            skip_atmo_org=skip_atmo_org,
        )
    fn = maybe_cuda_compile(_compute_subgrid_structure_core, device=shf_3d.device)
    return fn(shf_3d, lhf_3d, t_rad_3d, alb_vis_3d, qn_4d, w_4d, dx, dy, dxs, dys, skip_atmo_org)


def extract_crm_distill_features(
    rho_d: torch.Tensor,         # [nz, N]
    theta_m: torch.Tensor,       # [nz, N]
    q_v: torch.Tensor,           # [nz, N]
    q_c: torch.Tensor,           # [nz, N]
    q_i: torch.Tensor,           # [nz, N]
    q_p: torch.Tensor,           # [nz, N]
    u: torch.Tensor,             # [nz, N]
    v: torch.Tensor,             # [nz, N]
    dz_c: torch.Tensor,          # [nz, N]
    dthm_ls: torch.Tensor,       # [nz, N]
    dqn_ls: torch.Tensor,        # [nz, N]
    q_rad: torch.Tensor,         # [nz, N]
    shf: torch.Tensor,           # [N]
    lhf: torch.Tensor,           # [N]
    u_star: torch.Tensor,        # [N]
    tau_x: torch.Tensor,         # [N]
    tau_y: torch.Tensor,         # [N]
    is_ocean: torch.Tensor,      # [N]
    f_cor: torch.Tensor,         # [N]
    dt: float,
    *,
    subgrid_struct: torch.Tensor | None = None,  # [N, 16] 2D/3D surface heterogeneity & org invariants
    sub_org_qn_std: torch.Tensor | None = None,  # legacy fallback when subgrid_struct is omitted
    sub_org_w_rms: torch.Tensor | None = None,   # legacy fallback when subgrid_struct is omitted
    conv_memory: torch.Tensor | None = None,     # [N, 4] train-test-invariant prognostic lifecycle memory
    ccn_aero_m3: torch.Tensor | None = None,     # [nz, N] or [N] activated aerosol CCN [m^-3]
    q_dust: torch.Tensor | None = None,          # [nz, N] mineral dust mixing ratio [kg kg^-1]
    inp_bc: torch.Tensor | None = None,          # [nz, N] black-carbon INP enhancement factor [-]
    k_top_crm: int | None = None,                # CRM rigid-lid level index (zeros LS forcing above)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build flat dimensionless map-free input `[N, 17*nz + 23]` plus `(exner, temp)` `[nz, N]`."""
    nz, n_col = rho_d.shape
    # Enforce exact train/inference feature parity above the CRM rigid lid:
    # teachers zero dthm_ls/dqn_ls for k >= k_top_crm, so students must see the exact same zeros.
    if k_top_crm is not None and 0 < int(k_top_crm) < nz:
        _k_mask_ls = (torch.arange(nz, device=dthm_ls.device, dtype=torch.int64) < int(k_top_crm)).to(dthm_ls.dtype).unsqueeze(1)
        dthm_ls = dthm_ls * _k_mask_ls
        dqn_ls = dqn_ls * _k_mask_ls
    if subgrid_struct is None:
        struct_mat = torch.zeros((n_col, _N_STRUCT_IN), device=rho_d.device, dtype=rho_d.dtype)
        if sub_org_qn_std is not None:
            struct_mat[:, 12] = torch.log1p(torch.clamp(sub_org_qn_std, min=0.0) * 1.0e3)
        if sub_org_w_rms is not None:
            struct_mat[:, 15] = torch.clamp(sub_org_w_rms, 0.0, 10.0)
    else:
        struct_mat = subgrid_struct.to(device=rho_d.device, dtype=rho_d.dtype)

    # Retain surface-tile heterogeneity invariants (cols 0..11) and fill cols 12..15 strictly with
    # train-test-invariant prognostic convective lifecycle memory (or zero if absent), guaranteeing
    # zero covariate shift between teacher and student columns across CPU, Metal, and CUDA.
    struct_clean = struct_mat.clone()
    if conv_memory is not None:
        struct_clean[:, 12:16] = conv_memory.to(device=rho_d.device, dtype=rho_d.dtype)
    else:
        struct_clean[:, 12:16] = 0.0

    if can_use_elem_metal(rho_d):
        return dispatch_crm_distill_extract_metal(
            rho_d=rho_d, theta_m=theta_m, q_v=q_v, q_c=q_c, q_i=q_i, q_p=q_p,
            u=u, v=v, dz_c=dz_c, dthm_ls=dthm_ls, dqn_ls=dqn_ls, q_rad=q_rad,
            shf=shf, lhf=lhf, u_star=u_star, tau_x=tau_x, tau_y=tau_y,
            is_ocean=is_ocean, f_cor=f_cor, struct_mat=struct_clean.contiguous(), dt=dt,
            ccn_aero_m3=ccn_aero_m3, q_dust=q_dust, inp_bc=inp_bc,
        )

    pres, exner, temp = diagnose_pressure_temperature(rho_d, theta_m, q_v)
    qc_p = torch.clamp(q_c, min=0.0)
    qi_p = torch.clamp(q_i, min=0.0)
    qn_tot = torch.clamp(torch.clamp(q_v, min=0.0) + qc_p + qi_p, min=0.0)
    # Conserved thermodynamic invariants only: zero (q_c, q_i) shortcut dependence at fixed (T_li, q_n).
    t_li = torch.clamp(temp - (C.L_V0 * qc_p + C.L_S0 * qi_p) / C.CP_D, min=150.0, max=400.0)
    th_l = t_li / torch.clamp(exner, min=0.005)
    qs = torch.clamp(qsat_mixed_val(t_li, pres), min=1.0e-7, max=0.2)
    rh_tot = torch.log1p(torch.clamp(qn_tot / qs, min=0.0, max=50.0))
    q_excess = torch.log1p(torch.clamp(qn_tot - qs, min=0.0) * 1.0e3)
    omega_liq = torch.clamp((t_li - C.T_ICE_ALL) / max(float(C.T_LIQ_ALL - C.T_ICE_ALL), 1.0), min=0.0, max=1.0)

    if ccn_aero_m3 is not None:
        ccn_t = ccn_aero_m3.to(device=rho_d.device, dtype=rho_d.dtype)
        if ccn_t.ndim == 1:
            ccn_t = ccn_t.unsqueeze(0).expand(nz, n_col)
        ccn_ch = torch.log1p(torch.clamp(ccn_t * 1.0e-6, min=0.0, max=5000.0) * 0.01)
    else:
        ccn_ch = torch.zeros_like(rho_d)
    dust_ch = (
        torch.log1p(torch.clamp(q_dust.to(device=rho_d.device, dtype=rho_d.dtype), min=0.0) * 1.0e6)
        if q_dust is not None
        else torch.zeros_like(rho_d)
    )
    inp_bc_ch = (
        torch.clamp(inp_bc.to(device=rho_d.device, dtype=rho_d.dtype), min=0.0, max=2.0)
        if inp_bc is not None
        else torch.zeros_like(rho_d)
    )

    prof = torch.stack([
        (t_li - 250.0) * 0.02,
        (torch.log(torch.clamp(pres, min=1.0)) - 10.0) * 0.4,
        (th_l - 320.0) * 0.0125,
        torch.log1p(qn_tot * 1.0e3),
        q_excess,
        omega_liq,
        torch.log1p(torch.clamp(q_p, min=0.0) * 1.0e3),
        rh_tot,
        torch.clamp(u * (1.0 / 30.0), -4.0, 4.0),
        torch.clamp(v * (1.0 / 30.0), -4.0, 4.0),
        torch.clamp(dthm_ls * dt, -10.0, 10.0),
        torch.clamp(dqn_ls * dt * 1.0e3, -10.0, 10.0),
        torch.clamp(q_rad * 86400.0, -30.0, 30.0) * 0.1,
        torch.log(torch.clamp(dz_c, min=10.0) * 2.0e-3),
        ccn_ch,
        dust_ch,
        inp_bc_ch,
    ], dim=0)  # [17, nz, N]

    sfc_base = torch.stack([
        torch.clamp(shf * 5.0e-3, -5.0, 5.0),
        torch.clamp(lhf * 5.0e-3, -5.0, 5.0),
        torch.clamp(u_star * 2.0, 0.0, 5.0),
        torch.clamp(tau_x * 5.0, -5.0, 5.0),
        torch.clamp(tau_y * 5.0, -5.0, 5.0),
        is_ocean.to(rho_d.dtype),
        torch.clamp(f_cor.abs() * 1.0e4, 0.0, 5.0),
    ], dim=1)  # [N, 7]

    # Flatten to [N, 17*nz + 23] for 100% dense BLAS GEMM / Tensor-Core execution
    prof_flat = prof.permute(2, 0, 1).reshape(n_col, _N_PROF_IN * nz)
    x = torch.cat([prof_flat, sfc_base, struct_clean], dim=1).contiguous()
    return x, exner, temp


class _EntrainingPlumeScanFn(torch.autograd.Function):
    """Differentiable Metal/CUDA scan for the parameter-free conserved upward streamtube."""

    @staticmethod
    def forward(
        ctx: Any,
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
        m_up_c = m_up_all.contiguous()
        fout_c = f_out_all.contiguous()
        fsed_c = f_sed_col.contiguous()
        qn_c = qn_base.contiguous()
        th_c = th_l.contiguous()
        exs_c = ex_safe.contiguous()
        exi_c = ex_int.contiguous()
        penv_c = p_env.contiguous()
        dm_c = dm.contiguous()
        u_c = u_pre.contiguous()
        v_c = v_pre.contiguous()
        (
            fq_dn, fq_up, h_plume, fu_pl, fv_pl,
            q_out_pl, q_ice_pl, dq_det_u,
            q_u_save, th_u_save, u_u_save, v_u_save,
        ) = dispatch_crm_plume_scan_fwd_metal(
            m_up_all=m_up_c, f_out_all=fout_c, f_sed_col=fsed_c, qn_base=qn_c, th_l=th_c,
            ex_safe=exs_c, ex_int=exi_c, p_env=penv_c, dm=dm_c, u_pre=u_c, v_pre=v_c,
        )
        ctx.save_for_backward(
            m_up_c, fout_c, fsed_c, qn_c, th_c, exs_c, exi_c, penv_c, dm_c, u_c, v_c,
            q_u_save, th_u_save, u_u_save, v_u_save,
        )
        return fq_dn, fq_up, h_plume, fu_pl, fv_pl, q_out_pl, q_ice_pl, dq_det_u

    @staticmethod
    def backward(
        ctx: Any,
        gfq_dn: torch.Tensor | None,
        gfq_up: torch.Tensor | None,
        gh_plume: torch.Tensor | None,
        gfu_pl: torch.Tensor | None,
        gfv_pl: torch.Tensor | None,
        gq_out_pl: torch.Tensor | None,
        gq_ice_pl: torch.Tensor | None,
        gdq_det: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        if not any(ctx.needs_input_grad):
            return (None,) * 11
        (
            m_up_c, fout_c, fsed_c, qn_c, th_c, exs_c, exi_c, penv_c, dm_c, u_c, v_c,
            q_u_save, th_u_save, u_u_save, v_u_save,
        ) = ctx.saved_tensors
        gdn_c = gfq_dn.contiguous() if gfq_dn is not None else torch.zeros_like(m_up_c)
        gup_c = gfq_up.contiguous() if gfq_up is not None else torch.zeros_like(m_up_c)
        gh_c = gh_plume.contiguous() if gh_plume is not None else torch.zeros_like(m_up_c)
        gfu_c = gfu_pl.contiguous() if gfu_pl is not None else torch.zeros_like(m_up_c)
        gfv_c = gfv_pl.contiguous() if gfv_pl is not None else torch.zeros_like(m_up_c)
        gqo_c = gq_out_pl.contiguous() if gq_out_pl is not None else torch.zeros_like(m_up_c)
        gqi_c = gq_ice_pl.contiguous() if gq_ice_pl is not None else torch.zeros_like(m_up_c)
        gqd_c = gdq_det.contiguous() if gdq_det is not None else torch.zeros_like(m_up_c)
        g_m_up, g_f_out, g_f_sed = dispatch_crm_plume_scan_bwd_metal(
            gfq_dn=gdn_c, gfq_up=gup_c, gh_plume=gh_c, gfu_pl=gfu_c, gfv_pl=gfv_c,
            gq_out_pl=gqo_c, gq_ice_pl=gqi_c, gdq_det=gqd_c,
            m_up_all=m_up_c, f_out_all=fout_c, f_sed_col=fsed_c, qn_base=qn_c, th_l=th_c,
            ex_safe=exs_c, ex_int=exi_c, p_env=penv_c, dm=dm_c, u_pre=u_c, v_pre=v_c,
            q_u_save=q_u_save, th_u_save=th_u_save, u_u_save=u_u_save, v_u_save=v_u_save,
        )
        return (
            g_m_up if ctx.needs_input_grad[0] else None,
            g_f_out if ctx.needs_input_grad[1] else None,
            g_f_sed if ctx.needs_input_grad[2] else None,
            None, None, None, None, None, None, None, None,
        )


class _SubcloudEvapScanFn(torch.autograd.Function):
    """Differentiable Metal/CUDA scan for top-down wet-bulb evaporation & Stefan melting."""

    @staticmethod
    def forward(
        ctx: Any,
        p_fall: torch.Tensor,
        p_fall_ice: torch.Tensor,
        w_evap: torch.Tensor,
        t_base: torch.Tensor,
        dm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pf_c = p_fall.contiguous()
        pfi_c = p_fall_ice.contiguous()
        we_c = w_evap.contiguous()
        tb_c = t_base.contiguous()
        dm_c = dm.contiguous()
        dq_evap, dt_em, p_tot_mass, m_ice_rem, pb_save, pib_save = dispatch_crm_evap_scan_fwd_metal(
            p_fall=pf_c, p_fall_ice=pfi_c, w_evap=we_c, t_base=tb_c, dm=dm_c,
        )
        ctx.save_for_backward(pb_save, pib_save, we_c, tb_c, dm_c)
        return dq_evap, dt_em, p_tot_mass, m_ice_rem

    @staticmethod
    def backward(
        ctx: Any,
        gdq_evap: torch.Tensor | None,
        gdt_em: torch.Tensor | None,
        gp_tot: torch.Tensor | None,
        gm_ice_rem: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        if not any(ctx.needs_input_grad):
            return (None, None, None, None, None)
        pb_save, pib_save, we_c, tb_c, dm_c = ctx.saved_tensors
        z_col = torch.zeros((pb_save.shape[1],), device=pb_save.device, dtype=pb_save.dtype)
        gdq_c = gdq_evap.contiguous() if gdq_evap is not None else torch.zeros_like(pb_save)
        gdt_c = gdt_em.contiguous() if gdt_em is not None else torch.zeros_like(pb_save)
        gpt_c = gp_tot.contiguous() if gp_tot is not None else z_col
        gmi_c = gm_ice_rem.contiguous() if gm_ice_rem is not None else z_col
        g_pf, g_pfi, g_we, g_tb = dispatch_crm_evap_scan_bwd_metal(
            gdq_evap=gdq_c, gdt_em=gdt_c, gp_tot=gpt_c, gm_ice_rem=gmi_c,
            pb_save=pb_save, pib_save=pib_save, w_evap=we_c, t_base=tb_c, dm=dm_c,
        )
        return (
            g_pf if ctx.needs_input_grad[0] else None,
            g_pfi if ctx.needs_input_grad[1] else None,
            g_we if ctx.needs_input_grad[2] else None,
            g_tb if ctx.needs_input_grad[3] else None,
            None,
        )


def _solve_ice_sedimentation_blelloch(
    dm: torch.Tensor,
    qi_pre_sed: torch.Tensor,
    qc_pre_sed: torch.Tensor,
    qv_pre_evap: torch.Tensor,
    t_base: torch.Tensor,
    f_cld_pre: torch.Tensor,
    w_wb: torch.Tensor,
    c_sed_i: torch.Tensor,
    *,
    l_v0: float,
    l_f0: float,
    cp_d: float,
    t_freeze: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(log Nz) Blelloch affine prefix scan for implicit top-down ice sedimentation."""
    nz_c = int(dm.shape[0])
    m_i_local = dm * qi_pre_sed
    a_raw = c_sed_i / (1.0 + c_sed_i)
    if nz_c <= 1:
        m_sed_i = a_raw * m_i_local
        m_i_stay = m_i_local / (1.0 + c_sed_i)
    else:
        a_s = a_raw
        b_s = a_s * m_i_local
        d = 1
        while d < nz_c:
            b_head = b_s[:-d] + a_s[:-d] * b_s[d:]
            a_head = a_s[:-d] * a_s[d:]
            b_s = torch.cat([b_head, b_s[-d:]], dim=0)
            a_s = torch.cat([a_head, a_s[-d:]], dim=0)
            d <<= 1
        m_sed_i = b_s
        f_sed_i_down = torch.cat([m_sed_i[1:], torch.zeros_like(m_sed_i[:1])], dim=0)
        m_i_avail = m_i_local + f_sed_i_down
        m_i_stay = m_i_avail / (1.0 + c_sed_i)

    del f_cld_pre
    m_i_gain = torch.clamp(m_i_stay - m_i_local, min=0.0)
    # Grid-mean max(q_sat,i - q_v, 0) already embeds clear-sky fraction (1 - f_cld) since q_v,cld >= q_sat,i.
    w_sub_i = w_wb
    dm_sub_i = torch.where(
        (m_i_gain > 1.0e-12) & (w_sub_i > 1.0e-12),
        (m_i_gain * w_sub_i) / torch.clamp(m_i_gain + w_sub_i, min=1.0e-12),
        torch.zeros_like(m_i_gain),
    )
    m_i_after_sub = torch.clamp(m_i_stay - dm_sub_i, min=0.0)
    inv_cp_dm_s = 1.0 / (cp_d * dm)
    t_after_sub = t_base - ((l_v0 + l_f0) * dm_sub_i) * inv_cp_dm_s
    if l_f0 > 1.0e-6:
        m_melt_i_cap = (cp_d * dm / l_f0) * torch.clamp(t_after_sub - t_freeze, min=0.0)
        dm_melt_i = torch.minimum(m_i_after_sub, m_melt_i_cap)
    else:
        dm_melt_i = torch.zeros_like(m_i_after_sub)
    qi_new = torch.clamp(m_i_after_sub - dm_melt_i, min=0.0) / dm
    qc_new = qc_pre_sed
    qv_after_sed = qv_pre_evap + dm_sub_i / dm
    t_base_sed = t_after_sub - (l_f0 * dm_melt_i) * inv_cp_dm_s
    w_wb_rem = torch.clamp(w_wb - dm_sub_i, min=0.0)
    return qi_new, qc_new, qv_after_sed, t_base_sed, w_wb_rem, m_sed_i, dm_melt_i


def _solve_qp_sedimentation_blelloch(
    dm: torch.Tensor,
    qp_avail: torch.Tensor,
    c_sed_p: torch.Tensor,
    a_p: torch.Tensor,
    s_p: torch.Tensor,
    s_prev: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(log Nz) Blelloch affine prefix scan for implicit top-down precipitation sedimentation."""
    nz_c = int(dm.shape[0])
    m_p_local = dm * qp_avail
    if nz_c <= 1:
        m_sed_p = a_p * m_p_local
        m_p_stay = m_p_local / (1.0 + c_sed_p)
    else:
        a_s = a_p
        b_s = a_s * m_p_local
        d = 1
        while d < nz_c:
            b_head = b_s[:-d] + a_s[:-d] * b_s[d:]
            a_head = a_s[:-d] * a_s[d:]
            b_s = torch.cat([b_head, b_s[-d:]], dim=0)
            a_s = torch.cat([a_head, a_s[-d:]], dim=0)
            d <<= 1
        m_sed_p = b_s
        f_sed_p_down = torch.cat([m_sed_p[1:], torch.zeros_like(m_sed_p[:1])], dim=0)
        m_p_avail = m_p_local + f_sed_p_down
        m_p_stay = m_p_avail / (1.0 + c_sed_p)
    qp_new = m_p_stay / dm
    p_fall = s_p * m_p_local
    m_sed_p_susp = (1.0 - s_prev) * m_sed_p
    return qp_new, p_fall, m_sed_p_susp


def apply_exact_conservation_closure(
    raw_prof: torch.Tensor,      # [N, 11, nz] (10-ch legacy accepted)
    raw_scal: torch.Tensor,      # [N, 3]
    rho_d: torch.Tensor,         # [nz, N]
    dz_c: torch.Tensor,          # [nz, N]
    exner: torch.Tensor,         # [nz, N]
    temp_sfc: torch.Tensor,      # [N] lowest-layer temperature [K]
    thm_post_ls: torch.Tensor,   # [nz, N] theta_m AFTER exact large-scale + radiative forcing
    qn_post_ls: torch.Tensor,    # [nz, N] q_n AFTER exact large-scale forcing
    qp_pre: torch.Tensor,        # [nz, N]
    qc_pre: torch.Tensor,        # [nz, N]
    qi_pre: torch.Tensor,        # [nz, N]
    u_pre: torch.Tensor,         # [nz, N]
    v_pre: torch.Tensor,         # [nz, N]
    shf: torch.Tensor,           # [N] surface sensible heat flux [W m^-2]
    evap: torch.Tensor,          # [N] surface evaporation flux [kg m^-2 s^-1]
    tau_x: torch.Tensor,         # [N] surface zonal stress [N m^-2]
    tau_y: torch.Tensor,         # [N] surface meridional stress [N m^-2]
    dt: float,
    buoy_flux_sfc: torch.Tensor | None = None,  # [N] optional surface kinematic buoyancy flux [m^2 s^-3]
    m_org: torch.Tensor | None = None,          # [N] optional organization index [0, 1]
    want_flux: bool = False,
    k_top_crm: int | None = None,
    clos_params: torch.Tensor | None = None,    # ignored legacy argument
    clos_mod: torch.Tensor | None = None,       # ignored legacy argument
) -> dict[str, torch.Tensor]:
    """Project raw NN outputs onto exact column water, moist-enthalpy, and momentum manifolds.

    Parameter-free conservation-only closure: enforces exact non-negativity, Clausius-Clapeyron
    saturation feasibility, smooth logistic subgrid condensation, Galilean-invariant convex
    telescoping transport, wet-bulb evaporation, Stefan melting, exact rigid-lid identity above
    `k_top_crm`, and exact column water/moist-enthalpy/momentum conservation without arbitrary
    tuning parameters.

    `want_flux` adds `out["water_flux"]` `[15, nz, N]` (planes listed in
    `aoba.water_isotopes.WATER_FLUX_PLANES`). It changes no other output.
    """
    del clos_params, clos_mod
    b_out = int(raw_prof.shape[0])
    b_ctx = int(rho_d.shape[1])
    if b_out != b_ctx:
        if b_ctx <= 0 or (b_out % b_ctx) != 0:
            raise ValueError(f"Incompatible raw_prof batch {b_out} vs context batch {b_ctx}")
        n_heads = b_out // b_ctx
    else:
        n_heads = 1

    if n_heads > 1:
        rho_d = rho_d.repeat(1, n_heads)
        dz_c = dz_c.repeat(1, n_heads)
        exner = exner.repeat(1, n_heads)
        thm_post_ls = thm_post_ls.repeat(1, n_heads)
        qn_post_ls = qn_post_ls.repeat(1, n_heads)
        qp_pre = qp_pre.repeat(1, n_heads)
        qc_pre = qc_pre.repeat(1, n_heads)
        qi_pre = qi_pre.repeat(1, n_heads)
        u_pre = u_pre.repeat(1, n_heads)
        v_pre = v_pre.repeat(1, n_heads)
        temp_sfc = temp_sfc.repeat(n_heads)
        shf = shf.repeat(n_heads)
        evap = evap.repeat(n_heads)
        tau_x = tau_x.repeat(n_heads)
        tau_y = tau_y.repeat(n_heads)
        if buoy_flux_sfc is not None:
            buoy_flux_sfc = buoy_flux_sfc.repeat(n_heads)
        if m_org is not None:
            m_org = m_org.repeat(n_heads)

    if (
        not raw_prof.requires_grad
        and not raw_scal.requires_grad
        and can_use_elem_metal(raw_prof)
    ):
        return dispatch_crm_distill_closure_metal(
            raw_prof=raw_prof, raw_scal=raw_scal,
            rho_d=rho_d, dz_c=dz_c, exner=exner, temp_sfc=temp_sfc,
            thm_post_ls=thm_post_ls, qn_post_ls=qn_post_ls,
            qp_pre=qp_pre, qc_pre=qc_pre, qi_pre=qi_pre,
            u_pre=u_pre, v_pre=v_pre, shf=shf, evap=evap,
            tau_x=tau_x, tau_y=tau_y, dt=dt, want_flux=want_flux,
            k_top_crm=k_top_crm,
            buoy_flux_sfc=buoy_flux_sfc, m_org=m_org,
        )

    nz_full = int(rho_d.shape[0])
    kl = nz_full if k_top_crm is None else max(1, min(int(k_top_crm), nz_full))
    has_lid = kl < nz_full
    if has_lid:
        thm_lid = thm_post_ls[kl:]
        qn_lid = torch.clamp(qn_post_ls[kl:], min=0.0)
        qp_lid = torch.clamp(qp_pre[kl:], min=0.0)
        qc_lid_r = torch.clamp(qc_pre[kl:], min=0.0)
        qi_lid_r = torch.clamp(qi_pre[kl:], min=0.0)
        qci_lid = qc_lid_r + qi_lid_r
        sc_lid = torch.where(qci_lid > qn_lid, qn_lid / torch.clamp(qci_lid, min=1.0e-12), torch.ones_like(qn_lid))
        qc_lid = qc_lid_r * sc_lid
        qi_lid = qi_lid_r * sc_lid
        qv_lid = torch.clamp(qn_lid - qc_lid - qi_lid, min=0.0)
        u_lid = u_pre[kl:]
        v_lid = v_pre[kl:]
        t_lid = thm_lid * exner[kl:] / (1.0 + C.RV_OVER_RD * qv_lid)
        rho_d = rho_d[:kl]
        dz_c = dz_c[:kl]
        exner = exner[:kl]
        thm_post_ls = thm_post_ls[:kl]
        qn_post_ls = qn_post_ls[:kl]
        qp_pre = qp_pre[:kl]
        qc_pre = qc_pre[:kl]
        qi_pre = qi_pre[:kl]
        u_pre = u_pre[:kl]
        v_pre = v_pre[:kl]
        raw_prof_act = raw_prof[:, :, :kl]
    else:
        raw_prof_act = raw_prof

    rp = raw_prof_act.permute(1, 2, 0).contiguous()  # [10, kl, N_out]
    nz_c = kl
    dm = torch.clamp(rho_d * dz_c, min=1.0e-6)
    ex_safe = torch.clamp(exner, min=0.005)
    p_env = C.P_REF * torch.pow(ex_safe, 3.5)

    qn0 = torch.clamp(qn_post_ls, min=0.0)
    qp0 = torch.clamp(qp_pre, min=0.0)
    qc0_raw = torch.clamp(qc_pre, min=0.0)
    qi0_raw = torch.clamp(qi_pre, min=0.0)
    qci0 = qc0_raw + qi0_raw
    sc_ci = torch.where(qci0 > qn0, qn0 / torch.clamp(qci0, min=1.0e-12), torch.ones_like(qn0))
    qc0 = qc0_raw * sc_ci
    qi0 = qi0_raw * sc_ci
    qv0 = torch.clamp(qn0 - qc0 - qi0, min=0.0)

    t_pre = (thm_post_ls * ex_safe) / (1.0 + C.RV_OVER_RD * qv0)
    t_li0 = t_pre - (C.L_V0 * (qc0 + qi0) + C.L_F0 * qi0) / C.CP_D
    th_l0 = t_li0 / ex_safe
    inv_t_span = 1.0 / max(float(C.T_FREEZE - C.T_ICE_ALL), 1.0)

    def _qsat_cc(t_in: torch.Tensor, p_ref_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_c = torch.clamp(t_in, min=180.0, max=340.0)
        es_w = C.E_TRIPLE * torch.exp(torch.clamp(17.67 * (t_c - C.T_FREEZE) / torch.clamp(t_c - 29.65, min=20.0), -25.0, 12.0))
        es_i = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (t_c - C.T_FREEZE) / torch.clamp(t_c - 7.66, min=20.0), -25.0, 12.0))
        om = torch.clamp((t_c - C.T_ICE_ALL) * inv_t_span, min=0.0, max=1.0)
        es = om * es_w + (1.0 - om) * es_i
        qs = torch.clamp(C.EPS_WATER * es / torch.clamp(p_ref_t - es, min=100.0), min=1.0e-7, max=0.10)
        l_eff = C.L_V0 + (1.0 - om) * C.L_F0
        gamma = 1.0 + (l_eff / C.CP_D) * ((l_eff * qs) / (C.R_V * t_c * t_c))
        return qs, om, l_eff, gamma

    def _qsat_hom(t_in: torch.Tensor, p_ref_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 4 K homogeneous-freezing transition matching microphysics_6class.py:865 (pure es_w for T >= T_ICE_ALL + 4 K)
        t_c = torch.clamp(t_in, min=180.0, max=340.0)
        es_w = C.E_TRIPLE * torch.exp(torch.clamp(17.67 * (t_c - C.T_FREEZE) / torch.clamp(t_c - 29.65, min=20.0), -25.0, 12.0))
        es_i = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (t_c - C.T_FREEZE) / torch.clamp(t_c - 7.66, min=20.0), -25.0, 12.0))
        om_h = torch.clamp((t_c - C.T_ICE_ALL) * 0.25, min=0.0, max=1.0)
        es = om_h * es_w + (1.0 - om_h) * es_i
        qs = torch.clamp(C.EPS_WATER * es / torch.clamp(p_ref_t - es, min=100.0), min=1.0e-7, max=0.10)
        l_eff = C.L_V0 + (1.0 - om_h) * C.L_F0
        gamma = 1.0 + (l_eff / C.CP_D) * ((l_eff * qs) / (C.R_V * t_c * t_c))
        qs_i = torch.clamp(C.EPS_WATER * es_i / torch.clamp(p_ref_t - es_i, min=100.0), min=1.0e-7, max=0.10)
        l_s0 = C.L_V0 + C.L_F0
        gamma_i = 1.0 + (l_s0 / C.CP_D) * ((l_s0 * qs_i) / (C.R_V * t_c * t_c))
        return qs, om_h, l_eff, gamma, qs_i, gamma_i

    f_sed_col = torch.sigmoid(raw_scal[:, 0])
    # Column-base terminal fall speed with bounded vertical log-ratio modulation
    # (prevents interior v_fall -> 0 gradient-death traffic jams while preserving rain/snow contrast).
    sp_p_col = torch.clamp(F.softplus(raw_scal[:, 0]), min=1.0e-4)
    v_col_p = sp_p_col * sp_p_col
    if int(rp.shape[0]) >= 11:
        v_fall_p = v_col_p.unsqueeze(0) * torch.exp(torch.tanh(rp[10]))
    else:
        v_fall_p = v_col_p.unsqueeze(0).expand(nz_c, -1)
    c_sed_p = v_fall_p * (float(dt) / torch.clamp(dz_c, min=1.0))
    a_p = c_sed_p / (1.0 + c_sed_p)
    log_a_p = torch.log(torch.clamp(c_sed_p, min=1.0e-12)) - torch.log1p(c_sed_p)
    s_p = torch.exp(torch.clamp(torch.cumsum(log_a_p, dim=0), min=-80.0))
    s_prev = torch.cat([torch.ones_like(s_p[:1]), s_p[:-1]], dim=0) if nz_c > 1 else torch.ones_like(s_p)
    q_tot_0 = torch.clamp(qn0[0:1] + (evap * dt).unsqueeze(0) / torch.clamp(dm[0:1], min=1.0e-6), min=0.0)
    q_tot = torch.cat([q_tot_0, qn0[1:]], dim=0) if nz_c > 1 else q_tot_0

    plume_l: list[torch.Tensor] = []
    if nz_c >= 2:
        dm_min = torch.minimum(dm[:-1], dm[1:])
        m_max = 0.49 * dm_min
        ex_int = 0.5 * (ex_safe[:-1] + ex_safe[1:])
        # Parameter-free thermodynamic ascent ceiling using mixed-phase latent heat L_eff(T_pre)
        # (max of exponential theta_e and linear moist energy form so dense cloud/fog never depresses it).
        om_pre = torch.clamp((t_pre - C.T_ICE_ALL) * inv_t_span, min=0.0, max=1.0)
        l_eff_pre = C.L_V0 + (1.0 - om_pre) * C.L_F0
        the_exp = th_l0 * torch.exp(
            torch.clamp((l_eff_pre * q_tot) / torch.clamp(C.CP_D * t_pre, min=100.0), max=4.0)
        )
        the_lin = (t_li0 + (l_eff_pre * q_tot) / C.CP_D) / ex_safe
        the_ceil = torch.maximum(the_exp, the_lin)
        can_ascend = torch.cummax(the_ceil, dim=0).values[:-1] > th_l0[1:]
        m_up = torch.where(can_ascend, m_max * torch.sigmoid(rp[1, :-1]), torch.zeros_like(m_max))
        m_rem = torch.where(can_ascend, torch.clamp(m_max - m_up, min=0.0), torch.zeros_like(m_max))
        f_out_u = torch.sigmoid(rp[9, 1:])

        if can_use_autograd_metal(m_up) and not dm.requires_grad and not want_flux:
            fq_dn, fq_up, h_pl, fu_pl, fv_pl, q_out_pl_i, q_ice_pl_i, dq_det_u = _EntrainingPlumeScanFn.apply(
                m_up, f_out_u, f_sed_col, q_tot, th_l0, ex_safe, ex_int, p_env, dm, u_pre, v_pre,
            )
        else:
            m_prev = torch.zeros_like(q_tot[0])
            q_u = torch.zeros_like(q_tot[0])
            th_u = torch.zeros_like(th_l0[0])
            u_u = torch.zeros_like(u_pre[0])
            v_u = torch.zeros_like(v_pre[0])
            fq_dn_l: list[torch.Tensor] = []
            fq_up_l: list[torch.Tensor] = []
            h_pl_l: list[torch.Tensor] = []
            fu_pl_l: list[torch.Tensor] = []
            fv_pl_l: list[torch.Tensor] = []
            qout_pl_l: list[torch.Tensor] = []
            qice_pl_l: list[torch.Tensor] = []
            dqdet_l: list[torch.Tensor] = []
            for k_pl in range(nz_c - 1):
                m_cur = m_up[k_pl]
                m_ret = torch.minimum(m_prev, m_cur)
                w_keep = torch.where(
                    m_cur > 1.0e-12,
                    torch.clamp(m_ret / torch.clamp(m_cur, min=1.0e-12), min=0.0, max=1.0),
                    torch.zeros_like(m_cur),
                )
                q_u_mix = w_keep * q_u + (1.0 - w_keep) * q_tot[k_pl]
                th_u_mix = w_keep * th_u + (1.0 - w_keep) * th_l0[k_pl]
                u_u_mix = w_keep * u_u + (1.0 - w_keep) * u_pre[k_pl]
                v_u_mix = w_keep * v_u + (1.0 - w_keep) * v_pre[k_pl]

                t_u_dry = torch.clamp(th_u_mix * ex_safe[k_pl + 1], min=180.0, max=340.0)
                qs_u0, _, leff_u0, gam_u0 = _qsat_cc(t_u_dry, p_env[k_pl + 1])
                dq_cond1 = torch.clamp((q_u_mix - qs_u0) / gam_u0, min=torch.zeros_like(q_u_mix), max=q_u_mix)
                t_u1 = torch.clamp(t_u_dry + (leff_u0 / C.CP_D) * dq_cond1, min=180.0, max=340.0)
                qs_u1, om_u1, leff_u1, gam_u1 = _qsat_cc(t_u1, p_env[k_pl + 1])
                dq_cond_u = torch.clamp(
                    dq_cond1 + ((q_u_mix - dq_cond1) - qs_u1) / gam_u1,
                    min=torch.zeros_like(q_u_mix), max=q_u_mix,
                )

                dq_out_u = f_out_u[k_pl] * dq_cond_u
                dq_det_u_k = (1.0 - f_out_u[k_pl]) * dq_cond_u
                q_u_next = torch.clamp(q_u_mix - dq_out_u, min=0.0)
                l_out_u = C.L_V0 + f_sed_col * (1.0 - om_u1) * C.L_F0
                th_u_next = th_u_mix + (l_out_u / (C.CP_D * ex_safe[k_pl + 1])) * dq_out_u

                fq_dn_l.append(m_cur * (q_u_mix - q_tot[k_pl + 1]))
                fq_up_l.append(m_cur * (q_u_next - q_tot[k_pl + 1]))
                h_pl_l.append(m_cur * C.CP_D * (th_u_mix - th_l0[k_pl + 1]) * ex_int[k_pl])
                fu_pl_l.append(m_cur * (u_u_mix - u_pre[k_pl + 1]))
                fv_pl_l.append(m_cur * (v_u_mix - v_pre[k_pl + 1]))
                qout_pl_l.append((m_cur * dq_out_u) / dm[k_pl + 1])
                qice_pl_l.append((m_cur * dq_out_u * (1.0 - om_u1)) / dm[k_pl + 1])
                dqdet_l.append(dq_det_u_k)
                if want_flux:
                    plume_l.append(torch.stack([m_cur, w_keep, dq_cond_u, dq_out_u, t_u1], dim=0))
                m_prev = m_cur
                q_u = q_u_next
                th_u = th_u_next
                u_u = u_u_mix
                v_u = v_u_mix

            fq_dn = torch.stack(fq_dn_l, dim=0)
            fq_up = torch.stack(fq_up_l, dim=0)
            h_pl = torch.stack(h_pl_l, dim=0)
            fu_pl = torch.stack(fu_pl_l, dim=0)
            fv_pl = torch.stack(fv_pl_l, dim=0)
            q_out_pl_i = torch.stack(qout_pl_l, dim=0)
            q_ice_pl_i = torch.stack(qice_pl_l, dim=0)
            dq_det_u = torch.stack(dqdet_l, dim=0)

        m_next_pad = torch.cat([m_up[1:], torch.zeros_like(m_up[:1])], dim=0)
        z_row = torch.zeros_like(q_tot[:1])
        q_out_plume = torch.cat([z_row, q_out_pl_i], dim=0)
        q_ice_plume = torch.cat([z_row, q_ice_pl_i], dim=0)
        q_cld_det_i = (torch.clamp(m_up - m_next_pad, min=0.0) * dq_det_u) / dm[1:]
        q_cld_det = torch.cat([z_row, q_cld_det_i], dim=0)

        dqn_flux = torch.cat([-fq_dn / dm[:-1], z_row], dim=0) + torch.cat([z_row, fq_up / dm[1:]], dim=0)
        qn_trans = torch.clamp(q_tot + dqn_flux, min=0.0)

        # Galilean-invariant convex down-gradient eddy exchange strictly on statically unstable interfaces
        h_eddy = m_rem * torch.sigmoid(rp[0, :-1]) * C.CP_D * torch.clamp(th_l0[:-1] - th_l0[1:], min=0.0) * ex_int
        h_int = h_pl + h_eddy
        d_temp_sfc = torch.cat([((shf * dt) / (C.CP_D * dm[0])).unsqueeze(0), torch.zeros((nz_c - 1, b_out), device=dm.device, dtype=dm.dtype)], dim=0)
        d_temp_trans = d_temp_sfc + torch.cat([-h_int / (C.CP_D * dm[:-1]), z_row], dim=0) + torch.cat([z_row, h_int / (C.CP_D * dm[1:])], dim=0)

        # Unconstrained implicit down-gradient momentum diffusion (conservation-only, zero can_ascend gate,
        # zero 0.49 CFL cap) using increment-form tridiagonal solve + exact telescoping flux reconstruction.
        du_sfc = torch.cat([((tau_x * dt) / dm[0]).unsqueeze(0), torch.zeros((nz_c - 1, b_out), device=dm.device, dtype=dm.dtype)], dim=0)
        dv_sfc = torch.cat([((tau_y * dt) / dm[0]).unsqueeze(0), torch.zeros((nz_c - 1, b_out), device=dm.device, dtype=dm.dtype)], dim=0)
        u_star_mom = u_pre + du_sfc + torch.cat([-fu_pl / dm[:-1], z_row], dim=0) + torch.cat([z_row, fu_pl / dm[1:]], dim=0)
        v_star_mom = v_pre + dv_sfc + torch.cat([-fv_pl / dm[:-1], z_row], dim=0) + torch.cat([z_row, fv_pl / dm[1:]], dim=0)
        sp_u = F.softplus(rp[5, :-1])
        sp_v = F.softplus(rp[6, :-1])
        g_u = dm_min * (sp_u * sp_u)
        g_v = dm_min * (sp_v * sp_v)

        from aoba.kernels import solve_tridiagonal_pytorch

        def _implicit_momentum_mix(u_s: torch.Tensor, g_int: torch.Tensor) -> torch.Tensor:
            g_lo = torch.cat([z_row, g_int], dim=0)
            g_hi = torch.cat([g_int, z_row], dim=0)
            inv_dm_l = 1.0 / dm
            dl_t = -g_lo * inv_dm_l
            du_t = -g_hi * inv_dm_l
            d_t = 1.0 - dl_t - du_t
            du_dn = torch.cat([u_s[1:] - u_s[:-1], z_row], dim=0)
            du_up = torch.cat([z_row, u_s[1:] - u_s[:-1]], dim=0)
            rhs_t = (g_hi * du_dn - g_lo * du_up) * inv_dm_l
            du_inc = solve_tridiagonal_pytorch(dl_t, d_t, du_t, rhs_t)
            f_tel = g_int * ((u_s[:-1] - u_s[1:]) + (du_inc[:-1] - du_inc[1:]))
            return u_s + torch.cat([-f_tel / dm[:-1], z_row], dim=0) + torch.cat([z_row, f_tel / dm[1:]], dim=0)

        u_new = _implicit_momentum_mix(u_star_mom, g_u)
        v_new = _implicit_momentum_mix(v_star_mom, g_v)
    else:
        qn_trans = q_tot
        d_temp_trans = ((shf * dt) / (C.CP_D * dm[0])).unsqueeze(0)
        u_new = u_pre + ((tau_x * dt) / dm[0]).unsqueeze(0)
        v_new = v_pre + ((tau_y * dt) / dm[0]).unsqueeze(0)
        q_out_plume = torch.zeros_like(q_tot)
        q_ice_plume = torch.zeros_like(q_tot)
        q_cld_det = torch.zeros_like(q_tot)

    # Clausius-Clapeyron grid-mean saturation adjustment over the 4 K homogeneous-freezing transition
    # (pure liquid saturation for T >= T_ICE_ALL + 4 K, matching Teacher 6-class-2M) + residual-vapor
    # logistic subgrid condensation gated by exact symmetric non-negativity feasibility (zero for RH <= 50%).
    t_li_star = t_li0 + d_temp_trans + (C.L_V0 * q_out_plume + C.L_F0 * s_p * q_ice_plume) / C.CP_D
    t_g0 = torch.clamp(t_pre + d_temp_trans, min=180.0, max=340.0)
    qs_g0, _, l_eff_g0, gam_g0, _, _ = _qsat_hom(t_g0, p_env)
    q_g0 = torch.clamp((t_g0 - t_li_star) * (C.CP_D / l_eff_g0), min=torch.zeros_like(qn_trans), max=qn_trans)
    q_eq1 = torch.clamp(q_g0 + ((qn_trans - q_g0) - qs_g0) / gam_g0, min=torch.zeros_like(qn_trans), max=qn_trans)
    t_1 = torch.clamp(t_li_star + (l_eff_g0 / C.CP_D) * q_eq1, min=180.0, max=340.0)
    qs1, _, l_eff1, gam1, _, _ = _qsat_hom(t_1, p_env)
    q_eq2 = torch.clamp(q_eq1 + ((qn_trans - q_eq1) - qs1) / gam1, min=torch.zeros_like(qn_trans), max=qn_trans)
    t_2 = torch.clamp(t_li_star + (l_eff1 / C.CP_D) * q_eq2, min=180.0, max=340.0)
    qs2, _, l_eff2, gam2, _, _ = _qsat_hom(t_2, p_env)
    q_eq = torch.clamp(q_eq2 + ((qn_trans - q_eq2) - qs2) / gam2, min=torch.zeros_like(qn_trans), max=qn_trans)
    t_eq = torch.clamp(t_li_star + (l_eff2 / C.CP_D) * q_eq, min=180.0, max=340.0)
    qs_eq, _, _, gamma_eq, qs_i_eq, gamma_i_eq = _qsat_hom(t_eq, p_env)

    # Exact convex-hull feasible subgrid condensate interval [q_eq, q_cap] for any non-negative
    # symmetric PDF on [0, 2*q_n] (identically zero for RH <= 50%, C^0 at RH = 50%, Smith 1990
    # cubic small-cloud scaling alpha = sigmoid(rp[3])^3, zero exp(-1/x) gradient-death zone).
    q_cap_sub = torch.minimum(
        qn_trans,
        torch.maximum(q_eq, torch.clamp(qn_trans - 0.5 * qs_eq, min=0.0) / gamma_eq),
    )
    sig_sub = torch.sigmoid(rp[3])
    alpha_sub = sig_sub * sig_sub * sig_sub
    q_cond_raw = q_eq + alpha_sub * torch.clamp(q_cap_sub - q_eq, min=0.0)
    q_cond_clean = torch.where(q_cond_raw > 1.0e-9, q_cond_raw, torch.zeros_like(q_cond_raw))
    # Straight-through sub-ULP cutoff: exact zero trace condensate in forward pass, non-zero gradient in backward pass
    q_cond_tot = q_cond_raw + (q_cond_clean - q_cond_raw).detach()
    qv_pre_evap = torch.clamp(qn_trans - q_cond_tot, min=0.0)

    # Exact thermodynamic phase bounds [T_ICE_ALL, T_FREEZE]
    f_ice_nn = torch.sigmoid(rp[4])
    f_ice = torch.where(
        t_eq <= C.T_ICE_ALL,
        torch.ones_like(f_ice_nn),
        torch.where(t_eq >= C.T_FREEZE, torch.zeros_like(f_ice_nn), f_ice_nn),
    )

    f_fall = torch.sigmoid(rp[2])
    q_out_strat = f_fall * q_cond_tot
    q_cld = (1.0 - f_fall) * q_cond_tot
    qc_pre_sed = q_cld * (1.0 - f_ice)
    qi_pre_sed = q_cld * f_ice

    # Exact Markov upper bound of Teacher's clamp((q_sub - 2e-7)/2.8e-6, 0, 1) ramp with
    # straight-through gradient flow so thin clouds supervise disp_k without relaxing forward zero guard.
    f_cap_soft_pre = torch.clamp(q_cld / 3.0e-6, min=0.0, max=1.0)
    f_cap_hard_pre = torch.where(q_cld > (2.0e-7 / 32.0), f_cap_soft_pre, torch.zeros_like(f_cap_soft_pre))
    f_cld_cap_pre = f_cap_soft_pre + (f_cap_hard_pre - f_cap_soft_pre).detach()
    f_cld_pre = f_cld_cap_pre * torch.sigmoid(rp[7])

    qp_avail = qp0 + q_out_strat + q_out_plume
    qp_new, p_fall, m_sed_p_susp = _solve_qp_sedimentation_blelloch(dm, qp_avail, c_sed_p, a_p, s_p, s_prev)
    p_fall_ice = dm * s_p * (q_out_strat * f_ice + q_ice_plume)

    # Exact enthalpy conservation for untagged single-scalar q_p: credit L_F0 strictly on falling ice.
    d_temp_lat_pre = (
        C.L_V0 * ((qc_pre_sed + qi_pre_sed - qc0 - qi0) + q_out_strat + q_out_plume)
        + C.L_F0 * ((qi_pre_sed - qi0) + p_fall_ice / dm)
    ) / C.CP_D
    t_base = t_pre + d_temp_trans + d_temp_lat_pre

    # Implicit top-down cloud-ice sedimentation (open at k=0 for surface ice fallout) with column-base
    # fall speed times bounded vertical log-ratio modulation and resolution-aware (dt / dz_c) scaling,
    # clear-sky ice-saturation wet-bulb sublimation (vs qs_i), and Stefan melting into liquid precipitation
    # (matches Teacher 6-class-2M).
    w_wb_rain = dm * (torch.clamp(qs_eq - qv_pre_evap, min=0.0) / gamma_eq)
    w_wb_ice = dm * (torch.clamp(qs_i_eq - qv_pre_evap, min=0.0) / gamma_i_eq)
    r8_mean = rp[8].mean(dim=0, keepdim=True)
    r8_dev = rp[8] - r8_mean
    sp_i_col = torch.clamp(F.softplus(r8_mean), min=1.0e-4)
    v_col_i = sp_i_col * sp_i_col
    v_fall_i = v_col_i * torch.exp(torch.tanh(r8_dev))
    c_sed_i = v_fall_i * (float(dt) / torch.clamp(dz_c, min=1.0))
    qi_new, qc_new, qv_after_sed, t_base_sed, _, m_sed_i, dm_melt_i = _solve_ice_sedimentation_blelloch(
        dm, qi_pre_sed, qc_pre_sed, qv_pre_evap, t_base, f_cld_pre, w_wb_ice, c_sed_i,
        l_v0=float(C.L_V0), l_f0=float(C.L_F0), cp_d=float(C.CP_D), t_freeze=float(C.T_FREEZE),
    )
    w_wb_rem = torch.clamp(w_wb_rain - (qv_after_sed - qv_pre_evap) * dm, min=0.0)

    q_cld_fin = qc_new + qi_new
    f_cap_soft_fin = torch.clamp(q_cld_fin / 3.0e-6, min=0.0, max=1.0)
    f_cap_hard_fin = torch.where(q_cld_fin > (2.0e-7 / 32.0), f_cap_soft_fin, torch.zeros_like(f_cap_soft_fin))
    f_cld_cap_fin = f_cap_soft_fin + (f_cap_hard_fin - f_cap_soft_fin).detach()
    f_cld_pred = f_cld_cap_fin * torch.sigmoid(rp[7])

    # Top-down wet-bulb evaporation & Stefan melting; melted falling cloud ice enters liquid p_fall_eff
    # (already cooled t_base_sed by L_F0, so p_fall_ice is unchanged).
    eta_evap = torch.sigmoid(rp[0, kl - 1]).unsqueeze(0)
    # Grid-mean (q_sat,eq - q_v) = (1 - f_cld) * (q_sat,eq - q_v,clr) already embeds clear-sky fraction;
    # dm_evap < w_evap <= w_wb_rem preserves exact wet-bulb saturation feasibility.
    w_evap = eta_evap * w_wb_rem
    p_fall_eff = p_fall + dm_melt_i

    if can_use_autograd_metal(p_fall_eff) and not dm.requires_grad:
        dq_evap, dt_evap_melt, p_tot_mass, m_ice_rem = _SubcloudEvapScanFn.apply(
            p_fall_eff, p_fall_ice, w_evap, t_base_sed, dm,
        )
    else:
        p_down = torch.zeros_like(q_tot[0])
        pi_down = torch.zeros_like(q_tot[0])
        dq_evap_list: list[torch.Tensor] = []
        dt_em_list: list[torch.Tensor] = []
        for k_ev in range(nz_c - 1, -1, -1):
            pb = p_down + p_fall_eff[k_ev]
            pib = pi_down + p_fall_ice[k_ev]
            we = w_evap[k_ev]
            dm_evap = torch.where(
                (pb > 1.0e-12) & (we > 1.0e-12),
                (pb * we) / torch.clamp(pb + we, min=1.0e-12),
                torch.zeros_like(pb),
            )
            f_ice_p = torch.where(pb > 1.0e-12, torch.clamp(pib / torch.clamp(pb, min=1.0e-12), 0.0, 1.0), torch.zeros_like(pb))
            dm_sub_ice = dm_evap * f_ice_p
            p_after = torch.clamp(pb - dm_evap, min=0.0)
            pi_after = torch.clamp(pib - dm_sub_ice, min=0.0)
            inv_cp_dm = 1.0 / (C.CP_D * dm[k_ev])
            t_after = t_base_sed[k_ev] - (C.L_V0 * dm_evap + C.L_F0 * dm_sub_ice) * inv_cp_dm
            if float(C.L_F0) > 1.0e-6:
                m_melt_cap = (C.CP_D * dm[k_ev] / C.L_F0) * torch.clamp(t_after - C.T_FREEZE, min=0.0)
                dm_melt = torch.minimum(pi_after, m_melt_cap)
            else:
                dm_melt = torch.zeros_like(pi_after)
            dq_evap_list.append(dm_evap / dm[k_ev])
            dt_em_list.append(-(C.L_V0 * dm_evap + C.L_F0 * (dm_sub_ice + dm_melt)) * inv_cp_dm)
            p_down = p_after
            pi_down = torch.clamp(pi_after - dm_melt, min=0.0)
        dq_evap = torch.stack(dq_evap_list[::-1], dim=0)
        dt_evap_melt = torch.stack(dt_em_list[::-1], dim=0)
        p_tot_mass = p_down
        m_ice_rem = pi_down

    # Route surface cloud-ice fallout exiting k=0 into snow (or Stefan-melted rain if T_0 > T_FREEZE)
    m_sed_i0 = m_sed_i[0]
    t_0_pre_i0 = t_base_sed[0] + dt_evap_melt[0]
    if float(C.L_F0) > 1.0e-6:
        m_melt_i0_cap = (C.CP_D * dm[0] / C.L_F0) * torch.clamp(t_0_pre_i0 - C.T_FREEZE, min=0.0)
        dm_melt_i0 = torch.minimum(m_sed_i0, m_melt_i0_cap)
    else:
        dm_melt_i0 = torch.zeros_like(m_sed_i0)
    p_tot_mass = p_tot_mass + m_sed_i0
    m_ice_rem = m_ice_rem + torch.clamp(m_sed_i0 - dm_melt_i0, min=0.0)
    dt_melt_i0 = -(C.L_F0 * dm_melt_i0) / (C.CP_D * dm[0])

    qv_new = qv_after_sed + dq_evap
    qn_new = qv_new + qc_new + qi_new

    t_0_post = t_0_pre_i0 + dt_melt_i0
    qs_frz_0 = C.EPS_WATER * C.E_TRIPLE / torch.clamp(p_env[0] - C.E_TRIPLE, min=100.0)
    tw_subfrz_0 = ((t_0_post - C.T_FREEZE) - (C.L_V0 / C.CP_D) * torch.clamp(qs_frz_0 - qv_new[0], min=0.0)) <= 0.0
    dm_frz_0 = torch.where(
        tw_subfrz_0,
        torch.sigmoid(raw_scal[:, 1]) * torch.clamp(p_tot_mass - m_ice_rem, min=0.0),
        torch.zeros_like(p_tot_mass),
    )
    p_snow_mass = m_ice_rem + dm_frz_0
    p_rain_mass = torch.clamp(p_tot_mass - p_snow_mass, min=0.0)
    p_snow_rate = p_snow_mass / dt
    p_rain_rate = p_rain_mass / dt
    f_prec_pred = torch.where(p_tot_mass > 1.0e-12, torch.sigmoid(raw_scal[:, 2]), torch.zeros_like(p_tot_mass))

    d_temp_total = (t_base_sed - t_pre) + dt_evap_melt
    dt_sfc_i = (dt_melt_i0 + (C.L_F0 * dm_frz_0) / (C.CP_D * dm[0])).unsqueeze(0)
    d_temp_total = torch.cat([d_temp_total[:1] + dt_sfc_i, d_temp_total[1:]], dim=0) if nz_c > 1 else (d_temp_total + dt_sfc_i)
    d_thm_exact = (
        d_temp_total * (1.0 + C.RV_OVER_RD * qv_new)
        + t_pre * C.RV_OVER_RD * (qv_new - qv0)
    ) / ex_safe
    thm_new = torch.clamp(thm_post_ls + d_thm_exact, min=150.0, max=50000.0)

    if has_lid:
        thm_new = torch.cat([thm_new, thm_lid], dim=0)
        qn_new = torch.cat([qn_new, qn_lid], dim=0)
        qp_new = torch.cat([qp_new, qp_lid], dim=0)
        qv_new = torch.cat([qv_new, qv_lid], dim=0)
        qc_new = torch.cat([qc_new, qc_lid], dim=0)
        qi_new = torch.cat([qi_new, qi_lid], dim=0)
        u_new = torch.cat([u_new, u_lid], dim=0)
        v_new = torch.cat([v_new, v_lid], dim=0)
        f_cld_pred = torch.cat([f_cld_pred, torch.zeros_like(qn_lid)], dim=0)
        q_out_plume_out = torch.cat([q_out_plume, torch.zeros_like(qn_lid)], dim=0)
        q_out_strat_out = torch.cat([q_out_strat, torch.zeros_like(qn_lid)], dim=0)
        m_up_full = (
            torch.cat([m_up, torch.zeros_like(q_tot[:1])], dim=0)
            if nz_c >= 2
            else torch.zeros_like(q_tot)
        )
        m_up_out = torch.cat([m_up_full, torch.zeros_like(qn_lid)], dim=0)
        dq_evap_out = torch.cat([dq_evap, torch.zeros_like(qn_lid)], dim=0)
    else:
        q_out_plume_out = q_out_plume
        q_out_strat_out = q_out_strat
        m_up_out = (
            torch.cat([m_up, torch.zeros_like(q_tot[:1])], dim=0)
            if nz_c >= 2
            else torch.zeros_like(q_tot)
        )
        dq_evap_out = dq_evap

    out = {
        "theta_m": thm_new,
        "q_n": qn_new,
        "q_p": qp_new,
        "q_v": qv_new,
        "q_c": qc_new,
        "q_i": qi_new,
        "u": u_new,
        "v": v_new,
        "precip_rain": p_rain_rate,
        "precip_snow": p_snow_rate,
        "f_cld": f_cld_pred,
        "f_prec": f_prec_pred,
        "q_out_plume": q_out_plume_out,
        "q_out_strat": q_out_strat_out,
        "m_up": m_up_out,
        "dq_evap": dq_evap_out,
    }
    if want_flux:
        plume = torch.zeros((5, *qn0.shape), device=qn0.device, dtype=qn0.dtype)
        if nz_c >= 2:
            plume[:, :-1] = torch.stack(plume_l, dim=1)
        wf_act = torch.stack([
            q_tot, *plume.unbind(0),
            q_cond_tot, q_out_strat, p_fall, dq_evap, t_eq, f_cld_pred[:kl], m_sed_i, m_sed_p_susp, dm_melt_i,
        ], dim=0)
        if has_lid:
            # No water moves above `k_top_crm`, but its amount and temperature are still needed (isotope ratios)
            z_lid = torch.zeros_like(qn_lid)
            wf_lid = torch.stack([qn_lid, *[z_lid] * 4, t_lid, *[z_lid] * 4, t_lid, z_lid, z_lid, z_lid, z_lid], dim=0)
            out["water_flux"] = torch.cat([wf_act, wf_lid], dim=1)
        else:
            out["water_flux"] = wf_act
    return out

def _extract_subgrid_spatial_maps_core(
    shf_3d: torch.Tensor,
    lhf_3d: torch.Tensor,
    t_rad_3d: torch.Tensor,
    alb_vis_3d: torch.Tensor,
    qn_4d: torch.Tensor,
    w_4d: torch.Tensor,
    thm0_3d: torch.Tensor,
    qv0_3d: torch.Tensor,
) -> torch.Tensor:
    shf_a = torch.clamp((shf_3d - mean_2d(shf_3d, keepdim=True)) * 0.01, -5.0, 5.0)
    lhf_a = torch.clamp((lhf_3d - mean_2d(lhf_3d, keepdim=True)) * 0.01, -5.0, 5.0)
    tr_a = torch.clamp((t_rad_3d - mean_2d(t_rad_3d, keepdim=True)) * 0.2, -5.0, 5.0)
    alb_a = torch.clamp((alb_vis_3d - mean_2d(alb_vis_3d, keepdim=True)) * 5.0, -5.0, 5.0)
    qn_col = qn_4d.mean(dim=0)
    qn_a = torch.clamp((qn_col - mean_2d(qn_col, keepdim=True)) * 1.0e3, -5.0, 5.0)
    w_col = torch.clamp(w_4d.mean(dim=0), -5.0, 5.0)
    thm0_a = torch.clamp((thm0_3d - mean_2d(thm0_3d, keepdim=True)) * 0.5, -5.0, 5.0)
    qv0_a = torch.clamp((qv0_3d - mean_2d(qv0_3d, keepdim=True)) * 500.0, -5.0, 5.0)
    return torch.stack([shf_a, lhf_a, tr_a, alb_a, qn_a, w_col, thm0_a, qv0_a], dim=1).contiguous()


def extract_subgrid_spatial_maps(
    shf_3d: torch.Tensor,       # [N, ny, nx] sensible heat flux [W m^-2]
    lhf_3d: torch.Tensor,       # [N, ny, nx] latent heat flux [W m^-2]
    t_rad_3d: torch.Tensor,     # [N, ny, nx] radiative surface temperature [K]
    alb_vis_3d: torch.Tensor,   # [N, ny, nx] visible direct albedo [-]
    qn_4d: torch.Tensor,        # [nz, N, ny, nx] total non-precipitating water [kg kg^-1]
    w_4d: torch.Tensor,         # [nz+1, N, ny, nx] vertical velocity [m s^-1]
    thm0_3d: torch.Tensor | None = None,  # [N, ny, nx] lowest-layer theta_m [K] (cold-pool memory)
    qv0_3d: torch.Tensor | None = None,   # [N, ny, nx] lowest-layer q_v [kg kg^-1] (downdraft memory)
) -> torch.Tensor:
    """Build `[N, 8, ny, nx]` dimensionless periodic spatial anomaly maps for `SubgridSpatialHead`."""
    from aoba.runtime import maybe_cuda_compile

    t0 = thm0_3d if thm0_3d is not None else torch.zeros_like(shf_3d)
    q0 = qv0_3d if qv0_3d is not None else torch.zeros_like(shf_3d)
    fn = maybe_cuda_compile(_extract_subgrid_spatial_maps_core, device=shf_3d.device)
    return fn(shf_3d, lhf_3d, t_rad_3d, alb_vis_3d, qn_4d, w_4d, t0, q0)


def _periodic_pad2d(x: torch.Tensor, pad: int = 1) -> torch.Tensor:
    """Manual MPS/CUDA/CPU-safe periodic 2D padding on `[B, C, ny, nx]` (supports `ny == 1`)."""
    if pad <= 0:
        return x
    ny, nx = int(x.shape[-2]), int(x.shape[-1])
    if nx >= pad:
        x = torch.cat([x[..., -pad:], x, x[..., :pad]], dim=-1)
    else:
        idx_x = (torch.arange(-pad, nx + pad, device=x.device) % nx)
        x = x.index_select(-1, idx_x)
    if ny >= pad:
        x = torch.cat([x[..., -pad:, :], x, x[..., :pad, :]], dim=-2)
    else:
        idx_y = (torch.arange(-pad, ny + pad, device=x.device) % ny)
        x = x.index_select(-2, idx_y)
    return x


def _scores_to_ranks(
    scores_flat: torch.Tensor,   # [N_s, n_sub]
    tie_break: torch.Tensor,     # [N_s, n_sub] small deterministic tie-breaker in [0, 1e-4]
) -> torch.Tensor:
    """Convert `[N_s, n_sub]` spatial preference scores to descending rank `0 .. n_sub-1`."""
    n_s, n_sub = scores_flat.shape
    order = torch.argsort(scores_flat + tie_break, dim=-1, descending=True)
    ranks = torch.empty_like(scores_flat)
    src = torch.arange(n_sub, device=scores_flat.device, dtype=scores_flat.dtype).unsqueeze(0).expand(n_s, n_sub)
    ranks.scatter_(1, order, src)
    return ranks


def reconstruct_subgrid_heterogeneity(
    q_v_col: torch.Tensor,       # [nz, N_s]
    q_c_col: torch.Tensor,       # [nz, N_s]
    q_i_col: torch.Tensor,       # [nz, N_s]
    q_p_col: torch.Tensor,       # [nz, N_s]
    f_cld: torch.Tensor,         # [nz, N_s] predicted subgrid cloud fraction in [0, 1]
    rain_col: torch.Tensor,      # [N_s]
    snow_col: torch.Tensor,      # [N_s]
    f_prec: torch.Tensor,        # [N_s] predicted subgrid precipitating area fraction in [0, 1]
    cell_ids: torch.Tensor,      # [N_s] int64 cell indices for uniform-surface tie-breaking
    ny: int,
    nx: int,
    step_count: int = 0,
    *,
    score_cld: torch.Tensor | None = None,   # [N_s, ny, nx] learned cloud spatial preference
    score_prec: torch.Tensor | None = None,  # [N_s, ny, nx] learned precip spatial preference
    rho_thm_col: torch.Tensor | None = None,  # [nz, N_s] dry density * theta_m for ISCCP pressure regimes
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct exact mass-conserving clear/cloudy & dry/rainy subcolumns `[nz, N_s, ny, nx]`.

    Uses the learned periodic spatial scores (`score_cld`, `score_prec`) predicted by
    `SubgridSpatialHead` directly from the `(ny, nx)` surface & moisture anomaly maps so
    convection and rain lock onto moist forests, forest-grassland vegetation-breeze fronts,
    warm patches, or pre-existing moist clusters exactly as learned from the genuine CRM
    teacher, while maintaining exact cell-mean mass conservation and genuine clear-sky zeros.
    """
    n_sub = max(int(ny * nx), 1)
    nz, n_s = q_c_col.shape
    dev = q_c_col.device
    dtype = q_c_col.dtype

    if n_sub == 1:
        q_v_4 = q_v_col.view(nz, n_s, 1, 1)
        q_c_4 = q_c_col.view(nz, n_s, 1, 1)
        q_i_4 = q_i_col.view(nz, n_s, 1, 1)
        q_p_4 = q_p_col.view(nz, n_s, 1, 1)
        q_n_4 = q_v_4 + q_c_4 + q_i_4
        return q_n_4, q_p_4, q_v_4, q_c_4, q_i_4, rain_col.view(n_s, 1, 1), snow_col.view(n_s, 1, 1)

    sub_idx = torch.arange(n_sub, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, n_sub]
    shift = ((cell_ids + (int(step_count) // 12)) % n_sub).unsqueeze(1)        # [N_s, 1]
    rank_fallback = ((sub_idx + shift) % n_sub).to(dtype)                      # [N_s, n_sub]
    tie_break = (1.0 - rank_fallback / float(n_sub)) * 1.0e-4

    if score_cld is not None:
        rank_cld = _scores_to_ranks(score_cld.reshape(n_s, n_sub).to(dtype), tie_break)
    else:
        rank_cld = rank_fallback

    if score_prec is not None:
        rank_prec = _scores_to_ranks(score_prec.reshape(n_s, n_sub).to(dtype), tie_break)
    else:
        rank_prec = rank_cld

    # Cloud subcolumn multipliers m_cld [nz, N_s, n_sub] with exact mean == 1.0
    # Decorrelate across low/mid/high cloud altitude bands (Hogan & Illingworth, 2000; Barker, 2008)
    # while enforcing the physical in-cloud condensate ceiling (<= 6 g/kg).
    f_min = 1.0 / float(n_sub)
    f_c_phys = torch.maximum(f_cld, (q_c_col + q_i_col) / 0.006)
    f_c_eff = torch.clamp(f_c_phys, min=f_min, max=1.0)                        # [nz, N_s]
    # AOBA Formulation Sec. 8.7: ISCCP 3-regime vertical overlap (Barker, 2008): coherent low clouds.
    if rho_thm_col is not None:
        band_k = torch.where(
            rho_thm_col > 264.4,
            0,
            torch.where(rho_thm_col >= 193.8, 1, 2),
        ).to(dtype=torch.int64) & 0xFFFFFFFF
    else:
        band_k = ((torch.arange(nz, device=dev, dtype=torch.int64) * 3) // max(nz, 1)).view(nz, 1) & 0xFFFFFFFF
    cid_i = (cell_ids.to(device=dev, dtype=torch.int64).view(1, n_s) & 0xFFFFFFFF)
    st_i = (int(step_count) // 12) & 0xFFFFFFFF
    h_ov = ((cid_i * 1103515245) & 0xFFFFFFFF) ^ ((band_k * 2654435761) & 0xFFFFFFFF) ^ ((st_i * 1013904223) & 0xFFFFFFFF)
    h_ov = ((h_ov ^ (h_ov >> 16)) * 668265263) & 0xFFFFFFFF
    reg_shift_raw = ((h_ov >> 16) % n_sub).to(dtype).unsqueeze(-1)
    reg_shift_k = torch.where((band_k == 0).unsqueeze(-1), torch.zeros_like(reg_shift_raw), reg_shift_raw)
    rank_cld_3 = (torch.round(rank_cld).unsqueeze(0) + reg_shift_k) % float(n_sub)
    w_cld = torch.clamp(f_c_eff.unsqueeze(-1) * float(n_sub) - rank_cld_3, min=0.0, max=1.0)
    has_qc_col = (q_c_col + q_i_col) > (2.0e-7 / 32.0)
    m_cld = torch.where(
        has_qc_col.unsqueeze(-1),
        w_cld / torch.clamp(w_cld.mean(dim=-1, keepdim=True), min=1.0e-6),
        torch.ones_like(w_cld),
    )

    # Precipitation subcolumn multipliers with exact mean == 1.0
    f_p_eff = torch.clamp(f_prec, min=f_min, max=1.0)                          # [N_s]
    w_pr = torch.clamp(f_p_eff.unsqueeze(-1) * float(n_sub) - rank_prec, min=0.0, max=1.0)
    m_pr = w_pr / torch.clamp(w_pr.mean(dim=-1, keepdim=True), min=1.0e-6)     # exact mean == 1.0

    q_c_4 = (q_c_col.unsqueeze(-1) * m_cld).view(nz, n_s, ny, nx)
    q_i_4 = (q_i_col.unsqueeze(-1) * m_cld).view(nz, n_s, ny, nx)
    q_p_4 = (q_p_col.unsqueeze(-1) * m_pr.unsqueeze(0)).view(nz, n_s, ny, nx)
    q_v_4 = q_v_col.unsqueeze(-1).expand(nz, n_s, n_sub).reshape(nz, n_s, ny, nx).contiguous()
    q_n_4 = q_v_4 + q_c_4 + q_i_4

    rain_3 = (rain_col.unsqueeze(-1) * m_pr).view(n_s, ny, nx)
    snow_3 = (snow_col.unsqueeze(-1) * m_pr).view(n_s, ny, nx)
    return q_n_4, q_p_4, q_v_4, q_c_4, q_i_4, rain_3, snow_3


def apply_subgrid_surface_microclimate(
    crm_thm_0: torch.Tensor,   # [N_s, ny, nx] lowest-layer theta_m (cell mean preserved)
    crm_qv_0: torch.Tensor,    # [N_s, ny, nx] lowest-layer q_v (cell mean preserved)
    rho_0: torch.Tensor,       # [N_s] lowest-layer dry air density [kg m^-3]
    dz_0: torch.Tensor,        # [N_s] lowest-layer thickness [m]
    exner_0: torch.Tensor,     # [N_s] lowest-layer Exner function [-]
    shf_3d: torch.Tensor,      # [N_s, ny, nx] subgrid sensible heat flux [W m^-2]
    evap_3d: torch.Tensor,     # [N_s, ny, nx] subgrid evaporation [kg m^-2 s^-1]
    dt: float,
    *,
    dthm_cp: torch.Tensor | None = None,  # [N_s, ny, nx] optional teacher-distilled total theta_m' [K]
    dqv_cp: torch.Tensor | None = None,   # [N_s, ny, nx] optional teacher-distilled total q_v' [kg kg^-1]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct exact zero-mean near-surface `(theta_m', q_v')` microclimate & cold-pool anomalies.

    When teacher-distilled `(dthm_cp, dqv_cp)` state anomalies are supplied by
    `SubgridSpatialHead`, they directly replace the lowest-layer anomaly around the
    cell mean (preventing recursive `0.85 * old + dthm_cp` amplification). Otherwise,
    pure surface-flux anomalies `(SHF', evap')` drive the lowest-layer microclimate
    while preserving exact cell-mean enthalpy and non-negative water vapor mass.
    """
    if int(shf_3d.shape[-2] * shf_3d.shape[-1]) <= 1:
        return crm_thm_0, crm_qv_0
    thm_mean = mean_2d(crm_thm_0, keepdim=True)
    qv_mean = mean_2d(crm_qv_0, keepdim=True)
    if dthm_cp is not None:
        d_thm = torch.clamp(dthm_cp, -8.0, 8.0)
    else:
        dm_0 = torch.clamp(rho_0 * dz_0, min=1.0).unsqueeze(-1).unsqueeze(-1)
        ex_0 = torch.clamp(exner_0, min=0.1).unsqueeze(-1).unsqueeze(-1)
        shf_a = shf_3d - mean_2d(shf_3d, keepdim=True)
        d_thm = torch.clamp((shf_a * dt) / (C.CP_D * dm_0 * ex_0), -3.0, 3.0)
    d_thm = d_thm - mean_2d(d_thm, keepdim=True)
    thm_out = thm_mean + d_thm

    if dqv_cp is not None:
        d_qv = torch.clamp(dqv_cp, -6.0e-3, 6.0e-3)
    else:
        dm_0 = torch.clamp(rho_0 * dz_0, min=1.0).unsqueeze(-1).unsqueeze(-1)
        evap_a = evap_3d - mean_2d(evap_3d, keepdim=True)
        d_qv = torch.clamp((evap_a * dt) / dm_0, -2.0e-3, 2.0e-3)
    d_qv = d_qv - mean_2d(d_qv, keepdim=True)
    qv_cand = torch.clamp(qv_mean + d_qv, min=0.0)
    qv_cand_mean = mean_2d(qv_cand, keepdim=True)
    qv_out = torch.where(
        qv_cand_mean > 1.0e-10,
        qv_cand * (qv_mean / torch.clamp(qv_cand_mean, min=1.0e-10)),
        qv_mean.expand_as(crm_qv_0),
    )
    return thm_out, qv_out


def apply_subgrid_coldpool_outflow(
    u_mean_0: torch.Tensor,    # [N_s] cell-mean lowest-layer zonal wind [m s^-1]
    v_mean_0: torch.Tensor,    # [N_s] cell-mean lowest-layer meridional wind [m s^-1]
    dthm_cp: torch.Tensor,     # [N_s, ny, nx] zero-mean cold-pool theta_m anomaly [K]
    u_gust: torch.Tensor,      # [N_s, ny, nx] non-negative downdraft outflow gust speed [m s^-1]
    cell_ids: torch.Tensor,    # [N_s] int64 cell indices for uniform-temperature fallback angle
    step_count: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert `(dthm_cp, u_gust)` into exact zero-mean radial density-current outflow `(u_0, v_0)`.

    Outflow accelerates away from cold-pool cores down the hydrostatic pressure gradient
    (`+grad_h(dthm_cp)`), with exact zero cell-mean anomaly (`mean(u') == mean(v') == 0`)
    and variance rescaling matching `mean(u_gust^2)` so surface fluxes, wind stress, and
    dust uplift experience teacher-faithful gustiness with exact momentum conservation.
    """
    n_s, ny, nx = dthm_cp.shape
    n_sub = max(int(ny * nx), 1)
    if n_sub <= 1:
        return u_mean_0.view(n_s, 1, 1), v_mean_0.view(n_s, 1, 1)

    if nx > 1:
        gx = 0.5 * (torch.roll(dthm_cp, shifts=-1, dims=-1) - torch.roll(dthm_cp, shifts=1, dims=-1))
    else:
        gx = torch.zeros_like(dthm_cp)
    if ny > 1:
        gy = 0.5 * (torch.roll(dthm_cp, shifts=-1, dims=-2) - torch.roll(dthm_cp, shifts=1, dims=-2))
    else:
        gy = torch.zeros_like(dthm_cp)

    gnorm = torch.sqrt(gx * gx + gy * gy)
    sub_idx = torch.arange(n_sub, device=dthm_cp.device, dtype=dthm_cp.dtype).view(1, ny, nx)
    shift = ((cell_ids + (int(step_count) // 12)) % n_sub).to(dthm_cp.dtype).view(n_s, 1, 1)
    ang = (2.0 * math.pi / float(n_sub)) * (sub_idx + shift)
    ex = torch.where(gnorm > 1.0e-4, gx / torch.clamp(gnorm, min=1.0e-4), torch.cos(ang))
    ey = torch.where(gnorm > 1.0e-4, gy / torch.clamp(gnorm, min=1.0e-4), torch.sin(ang))

    u_raw = u_gust * ex
    v_raw = u_gust * ey
    u_p = u_raw - mean_2d(u_raw, keepdim=True)
    v_p = v_raw - mean_2d(v_raw, keepdim=True)
    eke_tgt = mean_2d(u_gust * u_gust, keepdim=True)
    eke_cur = mean_2d(u_p * u_p + v_p * v_p, keepdim=True)
    scale = torch.where(
        eke_cur > 1.0e-8,
        torch.clamp(torch.sqrt(eke_tgt / torch.clamp(eke_cur, min=1.0e-8)), max=2.0),
        torch.zeros_like(eke_cur),
    )
    u_out = u_mean_0.view(n_s, 1, 1) + u_p * scale
    v_out = v_mean_0.view(n_s, 1, 1) + v_p * scale
    return u_out, v_out


def resample_tile_2d(x: torch.Tensor, ny: int, nx: int) -> torch.Tensor:
    """Resize `[..., ny_in, nx_in]` to `[..., ny, nx]` without triggering non-divisible MPS adaptive-pool errors."""
    ny_in, nx_in = int(x.shape[-2]), int(x.shape[-1])
    if ny_in == ny and nx_in == nx:
        return x
    if ny >= ny_in and nx >= nx_in and (ny % ny_in == 0) and (nx % nx_in == 0):
        out = x.repeat_interleave(ny // ny_in, dim=-2) if ny != ny_in else x
        return out.repeat_interleave(nx // nx_in, dim=-1) if nx != nx_in else out
    if ny_in >= ny and nx_in >= nx and (ny_in % ny == 0) and (nx_in % nx == 0):
        prefix = x.shape[:-2]
        return x.reshape(*prefix, ny, ny_in // ny, nx, nx_in // nx).mean(dim=(-3, -1))
    x_4d = x.reshape(-1, 1, ny_in, nx_in) if x.ndim != 4 else x
    out_4d = F.interpolate(x_4d.float(), size=(ny, nx), mode="bilinear", align_corners=False).to(x.dtype)
    if x.ndim == 4:
        return out_4d
    return out_4d.reshape(*x.shape[:-2], ny, nx)


def reconstruct_student_crm_w(
    w_cur: torch.Tensor,         # [nz or nz+1, N_s, ny_w, nx_w]
    qc: torch.Tensor,            # [nz, N_s, ny_q, nx_q]
    qi: torch.Tensor,            # [nz, N_s, ny_q, nx_q]
    qp: torch.Tensor,            # [nz, N_s, ny_q, nx_q]
    rain_tile: torch.Tensor,     # [N_s, ny_t, nx_t] [kg m^-2 s^-1]
    snow_tile: torch.Tensor,     # [N_s, ny_t, nx_t] [kg m^-2 s^-1]
    buoy_cell: torch.Tensor,     # [N_s] [m^2 s^-3]
    z_c: torch.Tensor,           # [nz, N_s] [m]
    dt: float,
) -> torch.Tensor:
    """Reconstruct zero-tile-mean convective updraft/subsidence velocity for student CRM tiles."""
    nz_w, n_s, ny_w, nx_w = w_cur.shape
    if (ny_w * nx_w) <= 1 or nz_w <= 0:
        return torch.zeros_like(w_cur)
    nz_c = int(qc.shape[0])
    z_agl = torch.clamp(z_c - z_c[0:1], min=0.0).unsqueeze(-1).unsqueeze(-1)
    z_prof = (
        torch.clamp((z_agl - 500.0) / 1500.0, min=0.0, max=1.0)
        * torch.clamp((15500.0 - z_agl) / 3000.0, min=0.0, max=1.0)
    )
    p_mmd = torch.clamp(rain_tile + snow_tile, min=0.0) * 86400.0
    if p_mmd.shape[1] != ny_w or p_mmd.shape[2] != nx_w:
        p_mmd = resample_tile_2d(p_mmd, ny_w, nx_w)
    w_star = torch.pow(1000.0 * torch.clamp(buoy_cell, min=0.0), 1.0 / 3.0).view(n_s, 1, 1)
    w_b_fac = 0.40 + 0.88 * torch.clamp(w_star / 1.5, min=0.0, max=1.8)
    w_scale = torch.clamp(
        1.10 * torch.sqrt(torch.clamp(p_mmd - 1.8, min=0.0)) * w_b_fac + 3.1 * w_star,
        min=0.0, max=18.0,
    )
    q_tot = torch.clamp(qc, min=0.0) + torch.clamp(qi, min=0.0) + 0.5 * torch.clamp(qp, min=0.0)
    if q_tot.shape[2] != ny_w or q_tot.shape[3] != nx_w:
        q_tot = resample_tile_2d(q_tot, ny_w, nx_w)
    active = ((q_tot > 2.0e-6) | (p_mmd.unsqueeze(0) > 1.5)).to(w_cur.dtype)
    w_raw = w_scale.unsqueeze(0) * z_prof * (0.25 + 0.75 * torch.clamp(q_tot / 1.5e-4, min=0.0, max=1.0)) * active
    w_anom = w_raw - mean_2d(w_raw, keepdim=True)
    if nz_w == nz_c + 1:
        w_zero = torch.zeros_like(w_anom[:1])
        w_target = torch.cat([w_zero, 0.5 * (w_anom[:-1] + w_anom[1:]), w_zero], dim=0)
    else:
        w_target = w_anom[:nz_w]
    a_w = -math.expm1(-max(float(dt), 0.0) / 900.0)
    return w_cur * (1.0 - a_w) + a_w * w_target


# ---------------------------------------------------------------------------
# 2. Pure-GEMM Residual Column MLP + FiLM-Modulated Periodic 2D Spatial Head
# ---------------------------------------------------------------------------
_N_SPATIAL_IN = 8   # (shf', lhf', t_rad', alb', qn_col', w_col, thm0', qv0')
_N_SPATIAL_TGT = 5  # (p_cld, p_prec, dthm_cp [K], dqv_cp [g kg^-1], u_gust [m s^-1])


class SubgridSpatialHead(nn.Module):
    """Size-invariant FiLM-modulated periodic 2D ConvNet predicting subgrid cloud, rain, and cold-pool maps.

    Conditioned on the column MLP latent state `h_col`, this head predicts 5 periodic maps on
    `(ny, nx)`: `(score_cld, score_prec, dthm_cp, dqv_cp, u_gust)` directly distilled from the
    genuine 2D/3D CRM teacher.
    """

    def __init__(self, col_hidden_dim: int, c_hid: int = 16) -> None:
        super().__init__()
        self.c_hid = int(c_hid)
        self.film = nn.Linear(int(col_hidden_dim), 2 * self.c_hid)
        self.conv1 = nn.Conv2d(_N_SPATIAL_IN, self.c_hid, kernel_size=3, padding=0)
        self.conv2 = nn.Conv2d(self.c_hid, self.c_hid, kernel_size=3, padding=0)
        self.conv_out = nn.Conv2d(self.c_hid, _N_SPATIAL_TGT, kernel_size=1, padding=0)
        nn.init.normal_(self.conv_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv_out.bias)

    def forward(
        self, h_col: torch.Tensor, sub_maps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(score_cld, score_prec, dthm_cp [K], dqv_cp [kg kg^-1], u_gust [m s^-1])`."""
        ny_m, nx_m = int(sub_maps.shape[2]), int(sub_maps.shape[3])
        n_sub_m = ny_m * nx_m
        if (
            not torch.is_grad_enabled()
            and self.c_hid == 16
            and 1 < n_sub_m <= 32
            and (32 % n_sub_m == 0)
            and int(sub_maps.shape[1]) <= _N_SPATIAL_IN
            and sub_maps.device.type in ("mps", "cuda")
            and can_use_elem_metal(sub_maps)
            and can_use_elem_metal(self.conv1.weight)
        ):
            gb = self.film(h_col)
            return dispatch_crm_spatial_head_metal(
                sub_maps=sub_maps, gb=gb,
                w1=self.conv1.weight, b1=self.conv1.bias,
                w2=self.conv2.weight, b2=self.conv2.bias,
                wo=self.conv_out.weight.view(5, 16), bo=self.conv_out.bias,
            )
        if int(sub_maps.shape[1]) < _N_SPATIAL_IN:
            pad_c = _N_SPATIAL_IN - int(sub_maps.shape[1])
            z_pad = torch.zeros(
                (sub_maps.shape[0], pad_c, sub_maps.shape[2], sub_maps.shape[3]),
                device=sub_maps.device,
                dtype=sub_maps.dtype,
            )
            sub_maps = torch.cat([sub_maps, z_pad], dim=1)
        gb = self.film(h_col)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        s = F.silu(self.conv1(_periodic_pad2d(sub_maps, 1)))
        s = F.silu(s * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta)
        s = s + F.silu(self.conv2(_periodic_pad2d(s, 1)))
        logits = self.conv_out(s)  # [B, 5, ny, nx]
        score_cld = logits[:, 0]
        score_prec = logits[:, 1]
        dthm_raw = 8.0 * torch.tanh(logits[:, 2] * 0.25)
        dthm_cp = dthm_raw - mean_2d(dthm_raw, keepdim=True)
        dqv_raw = 6.0e-3 * torch.tanh(logits[:, 3] * 0.25)
        dqv_cp = dqv_raw - mean_2d(dqv_raw, keepdim=True)
        u_gust = torch.clamp(F.softplus(logits[:, 4] - 2.0) * 2.0, min=0.0, max=15.0)
        return score_cld, score_prec, dthm_cp, dqv_cp, u_gust


class CRMSelfDistillNet(nn.Module):
    """100% dense-GEMM residual column emulator + FiLM-modulated periodic 2D spatial head.

    Directly couples every vertical level from surface boundary layer (`k = 0`) to
    stratopause (`k = nz - 1`) in a single dense linear projection while exposing
    2 independent output heads for epistemic uncertainty-guided active learning and a
    periodic 2D spatial head for subgrid cloud & precipitation placement.
    """

    def __init__(self, nz: int, hidden_dim: int = 192) -> None:
        super().__init__()
        self.nz = int(nz)
        h = max(int(hidden_dim), 32)
        self.hidden_dim = h
        self.d_in = _N_PROF_IN * self.nz + _N_SCAL_IN
        self.d_out = _N_PROF_OUT * self.nz + _N_SCAL_OUT

        self.in_proj = nn.Linear(self.d_in, h)
        self.norm1 = nn.LayerNorm(h)
        self.fc1 = nn.Linear(h, h)
        self.fc2 = nn.Linear(h, h)
        self.norm2 = nn.LayerNorm(h)
        self.fc3 = nn.Linear(h, h)
        self.fc4 = nn.Linear(h, h)
        self.head_a = nn.Linear(h, self.d_out)
        self.head_b = nn.Linear(h, self.d_out)
        self.spatial_head = SubgridSpatialHead(col_hidden_dim=h, c_hid=16)

        # Responsive initial NN biases (inside the network, never in the closure):
        # avoid sigmoid saturation so deep convection and anvil clouds adapt within days.
        for head in (self.head_a, self.head_b):
            nn.init.normal_(head.weight, mean=0.0, std=0.001)
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.bias[0 * self.nz : 1 * self.nz].fill_(-2.5)
                head.bias[1 * self.nz : 2 * self.nz].fill_(-3.0)
                head.bias[3 * self.nz : 4 * self.nz].fill_(-1.5)
                head.bias[5 * self.nz : 7 * self.nz].fill_(-5.0)
                head.bias[7 * self.nz : 8 * self.nz].fill_(-1.0)
                head.bias[8 * self.nz : 9 * self.nz].fill_(0.0)
                head.bias[_N_PROF_OUT * self.nz + 0].fill_(1.5)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        h = h + self.fc2(F.silu(self.fc1(self.norm1(h))))
        h = h + self.fc4(F.silu(self.fc3(self.norm2(h))))
        return h

    def forward_with_latent(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(prof_a, scal_a, prof_b, scal_b, h_latent)`."""
        b = int(x.shape[0])
        h = self.encode(x)
        ya = self.head_a(h)
        yb = self.head_b(h)
        n_p = _N_PROF_OUT * self.nz
        return (
            ya[:, :n_p].reshape(b, _N_PROF_OUT, self.nz),
            ya[:, n_p:],
            yb[:, :n_p].reshape(b, _N_PROF_OUT, self.nz),
            yb[:, n_p:],
            h,
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(prof_a [B,11,nz], scal_a [B,3], prof_b [B,11,nz], scal_b [B,3])`."""
        pa, sa, pb, sb, _ = self.forward_with_latent(x)
        return pa, sa, pb, sb


# ---------------------------------------------------------------------------
# 3. GPU-Resident Dual-Zone Replay Buffer (Recency Ring + Long-Horizon Reservoir)
# ---------------------------------------------------------------------------
def _extract_spatial_targets_core(
    qc_4d: torch.Tensor,
    qi_4d: torch.Tensor,
    rain_3d: torch.Tensor,
    snow_3d: torch.Tensor,
    dm_col: torch.Tensor,
    thm0_3d: torch.Tensor,
    qv0_3d: torch.Tensor,
    u0_3d: torch.Tensor,
    v0_3d: torch.Tensor,
    has_cp_flag: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, ny, nx = rain_3d.shape
    n_sub = max(int(ny * nx), 1)
    unif = 1.0 / float(n_sub)

    cwp = ((qc_4d + qi_4d) * dm_col.unsqueeze(-1).unsqueeze(-1)).sum(dim=0)
    cwp_sum = sum_2d(cwp, keepdim=True)
    has_cld = (cwp_sum.squeeze(-1).squeeze(-1) > 1.0e-4).to(cwp.dtype)
    p_cld = torch.where(
        cwp_sum > 1.0e-4,
        cwp / torch.clamp(cwp_sum, min=1.0e-8),
        torch.full_like(cwp, unif),
    )

    pr_tot = torch.clamp(rain_3d + snow_3d, min=0.0)
    pr_sum = sum_2d(pr_tot, keepdim=True)
    has_pr = (pr_sum.squeeze(-1).squeeze(-1) > 1.0e-7).to(pr_tot.dtype)
    p_pr = torch.where(
        pr_sum > 1.0e-7,
        pr_tot / torch.clamp(pr_sum, min=1.0e-10),
        torch.full_like(pr_tot, unif),
    )

    if has_cp_flag:
        dthm_cp = torch.clamp(thm0_3d - mean_2d(thm0_3d, keepdim=True), -8.0, 8.0)
        dqv_cp_gkg = torch.clamp((qv0_3d - mean_2d(qv0_3d, keepdim=True)) * 1000.0, -6.0, 6.0)
        u_a = u0_3d - mean_2d(u0_3d, keepdim=True)
        v_a = v0_3d - mean_2d(v0_3d, keepdim=True)
        u_gust = torch.clamp(torch.sqrt(u_a * u_a + v_a * v_a + 1.0e-8), 0.0, 15.0)
        has_cp = torch.ones_like(has_cld)
    else:
        dthm_cp = torch.zeros_like(p_cld)
        dqv_cp_gkg = torch.zeros_like(p_cld)
        u_gust = torch.zeros_like(p_cld)
        has_cp = torch.zeros_like(has_cld)

    tgt_maps = torch.stack([p_cld, p_pr, dthm_cp, dqv_cp_gkg, u_gust], dim=1).contiguous()
    has_map = torch.stack([has_cld, has_pr, has_cp], dim=1).contiguous()
    return tgt_maps, has_map


def extract_spatial_targets(
    qc_4d: torch.Tensor,      # [nz, B, ny, nx] post-CRM liquid cloud mixing ratio
    qi_4d: torch.Tensor,      # [nz, B, ny, nx] post-CRM ice cloud mixing ratio
    rain_3d: torch.Tensor,    # [B, ny, nx] post-CRM rain rate [kg m^-2 s^-1]
    snow_3d: torch.Tensor,    # [B, ny, nx] post-CRM snow rate [kg m^-2 s^-1]
    dm_col: torch.Tensor,     # [nz, B] dry air mass per layer [kg m^-2]
    *,
    thm0_3d: torch.Tensor | None = None,  # [B, ny, nx] post-CRM lowest-layer theta_m [K]
    qv0_3d: torch.Tensor | None = None,   # [B, ny, nx] post-CRM lowest-layer q_v [kg kg^-1]
    u0_3d: torch.Tensor | None = None,    # [B, ny, nx] post-CRM lowest-layer u [m s^-1]
    v0_3d: torch.Tensor | None = None,    # [B, ny, nx] post-CRM lowest-layer v [m s^-1]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `[B, 5, ny, nx]` teacher cloud/precip probability + cold-pool maps and `[B, 3]` active masks."""
    from aoba.runtime import maybe_cuda_compile

    has_cp_flag = (thm0_3d is not None and qv0_3d is not None and u0_3d is not None and v0_3d is not None)
    z = rain_3d
    fn = maybe_cuda_compile(_extract_spatial_targets_core, device=rain_3d.device)
    return fn(
        qc_4d, qi_4d, rain_3d, snow_3d, dm_col,
        thm0_3d if has_cp_flag else z,
        qv0_3d if has_cp_flag else z,
        u0_3d if has_cp_flag else z,
        v0_3d if has_cp_flag else z,
        has_cp_flag,
    )


def _resize_spatial_for_buffer(t: torch.Tensor, ny_b: int, nx_b: int, *, is_prob: bool = False) -> torch.Tensor:
    """Optionally resize large 3D CRM maps (`ny > 32` or `nx > 32`) to keep replay VRAM bounded."""
    if int(t.shape[-2]) == ny_b and int(t.shape[-1]) == nx_b:
        return t
    out = resample_tile_2d(t.float(), ny_b, nx_b)
    if is_prob:
        n_prob = min(2, int(out.shape[1]))
        out[:, :n_prob] = out[:, :n_prob] / torch.clamp(sum_2d(out[:, :n_prob], keepdim=True), min=1.0e-8)
    return out


@torch.no_grad()
def _compute_replay_valid_col(
    x: torch.Tensor,          # [B, d_in]
    ctx_p: torch.Tensor,      # [B, 10, nz]
    ctx_s: torch.Tensor,      # [B, 7]
    tgt_p: torch.Tensor,      # [B, 8, nz]
    tgt_s: torch.Tensor,      # [B, 3]
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync physical validity, rollback, and column water-budget guard for replay ingestion."""
    valid_col = (
        torch.isfinite(x).all(dim=1)
        & torch.isfinite(ctx_p).all(dim=(1, 2))
        & torch.isfinite(ctx_s).all(dim=1)
        & torch.isfinite(tgt_p).all(dim=(1, 2))
        & torch.isfinite(tgt_s).all(dim=1)
        & (tgt_p[:, 1].amin(dim=1) >= -1.0e-4)
        & (tgt_p[:, 1].amax(dim=1) < 0.95)
        & (tgt_p[:, 2].amin(dim=1) >= -1.0e-4)
        & (tgt_p[:, 2].amax(dim=1) < 0.10)
        & ((tgt_s[:, 0] + tgt_s[:, 1]) >= 0.0)
        & ((tgt_s[:, 0] + tgt_s[:, 1]) < 0.95)
    )
    if int(tgt_p.shape[1]) >= 5:
        valid_col = (
            valid_col
            & (tgt_p[:, 3].amin(dim=1) >= -1.0e-4)
            & (tgt_p[:, 3].amax(dim=1) < 0.10)
            & (tgt_p[:, 4].amin(dim=1) >= -1.0e-4)
            & (tgt_p[:, 4].amax(dim=1) < 0.10)
        )
    if int(tgt_p.shape[1]) >= 11:
        valid_col = (
            valid_col
            & (tgt_p[:, 8:11].amin(dim=(1, 2)) >= -1.0e-6)
            & (tgt_p[:, 8:10].amax(dim=(1, 2)) < 0.25)
        )
    if int(tgt_p.shape[1]) >= 12:
        # Channel 11 (s_net = Q_prod - Q_evap) is signed: check magnitude, never non-negativity
        valid_col = valid_col & (tgt_p[:, 11].abs().amax(dim=1) < 0.25)
    if int(ctx_p.shape[1]) >= 8:
        valid_col = (
            valid_col
            & (ctx_p[:, 6].amax(dim=1) < 0.10)
            & (ctx_p[:, 7].amax(dim=1) < 0.10)
        )
    if int(ctx_p.shape[1]) >= 6 and int(tgt_p.shape[1]) >= 3:
        dm_c = torch.clamp(ctx_p[:, 0] * ctx_p[:, 1], min=0.0)
        has_dm = dm_c.sum(dim=1) > 1.0
        w_pre = (dm_c * (torch.clamp(ctx_p[:, 4], min=0.0) + torch.clamp(ctx_p[:, 5], min=0.0))).sum(dim=1)
        w_post = (dm_c * (torch.clamp(tgt_p[:, 1], min=0.0) + torch.clamp(tgt_p[:, 2], min=0.0))).sum(dim=1)
        # Conservation-scaled catastrophe filter independent of climate moisture regime.
        w_tol = torch.clamp(0.5 * w_pre, min=5.0)
        valid_col = valid_col & ((~has_dm) | ((w_post - w_pre).abs() < w_tol))
    if valid_mask is not None:
        valid_col = valid_col & valid_mask.to(device=x.device, dtype=torch.bool).reshape(-1)
    return valid_col


class GPUReplayBuffer:
    """Zero-CPU-sync GPU ring + reservoir replay buffer preventing seasonal forgetting."""

    def __init__(
        self,
        capacity: int,
        nz: int,
        device: torch.device,
        *,
        ny: int = 1,
        nx: int = 1,
        ring_cap: int | None = None,
    ) -> None:
        self.capacity = max(int(capacity), 1024)
        self.nz = int(nz)
        self.d_in = _N_PROF_IN * self.nz + _N_SCAL_IN
        self.device = device
        self.ny_b = min(max(int(ny), 1), 32)
        self.nx_b = min(max(int(nx), 1), 32)
        self.has_spatial = (self.ny_b * self.nx_b) > 1
        half_cap = self.capacity // 2
        if ring_cap is None:
            self.ring_cap = half_cap
        else:
            self.ring_cap = max(min(int(ring_cap), half_cap), min(1024, half_cap))
        self.res_cap = self.capacity - self.ring_cap
        self.ring_size = 0
        self.res_size = 0
        self.write_ptr = 0
        self.res_ptr = 0
        self.res_stride = _pick_coprime_stride(self.res_cap)
        self.res_seen = 0
        self.total_seen = 0

        # Compact float16 flat features + float32 conservation budgets/targets (~1.3 KB/col)
        self.x = torch.zeros((self.capacity, self.d_in), device=device, dtype=torch.float16)
        # Physics context needed to run exact conservation layer during training:
        # [rho_d, dz_c, exner, thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre, u_pre, v_pre] -> 10 profiles
        self.ctx_p = torch.zeros((self.capacity, 10, self.nz), device=device, dtype=torch.float32)
        # Scalar context: [temp_sfc, shf, evap, tau_x, tau_y, buoy_flux_sfc, m_org] -> 7 scalars
        self.ctx_s = torch.zeros((self.capacity, 7), device=device, dtype=torch.float32)
        # Teacher targets: [thm, qn, qp, qc, qi, u, v, f_cld, q_out_plume, q_out_tot, m_up, q_precip_net] -> 12 profiles
        self.tgt_p = torch.zeros((self.capacity, 12, self.nz), device=device, dtype=torch.float32)
        # Teacher scalar targets: [precip_rain, precip_snow, f_prec_tgt] -> 3 scalars
        self.tgt_s = torch.zeros((self.capacity, 3), device=device, dtype=torch.float32)
        # Spatially stratified flag (True for unbiased base-cohort columns, False for OOD active-learning outliers)
        self.is_strat = torch.ones((self.capacity,), device=device, dtype=torch.bool)
        # Valid buoyant-updraft plume supervision flag (True for >=11-ch targets, False for legacy 8-ch targets)
        self.has_plume_tgt = torch.zeros((self.capacity,), device=device, dtype=torch.bool)
        # Valid signed layer-net precip source (formation - evap) flag (True for 12-ch targets)
        self.has_net_evap_tgt = torch.zeros((self.capacity,), device=device, dtype=torch.bool)
        # Optional 2D/3D spatial maps for SubgridSpatialHead (~16 MB for 65536 x 4 x 4)
        if self.has_spatial:
            self.sub_maps = torch.zeros(
                (self.capacity, _N_SPATIAL_IN, self.ny_b, self.nx_b), device=device, dtype=torch.float16
            )
            self.tgt_maps = torch.zeros(
                (self.capacity, _N_SPATIAL_TGT, self.ny_b, self.nx_b), device=device, dtype=torch.float16
            )
            self.tgt_has_map = torch.zeros((self.capacity, 3), device=device, dtype=torch.float32)
        else:
            self.sub_maps = None
            self.tgt_maps = None
            self.tgt_has_map = None

    @property
    def size(self) -> int:
        return self.ring_size + self.res_size

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """Serialize populated ring + reservoir slices to CPU for exact restart persistence."""
        r0, r1 = int(self.ring_size), int(self.res_size)
        rc = int(self.ring_cap)
        out: dict[str, Any] = {
            "capacity": int(self.capacity),
            "ring_cap": int(self.ring_cap),
            "nz": int(self.nz),
            "d_in": int(self.d_in),
            "ny_b": int(self.ny_b),
            "nx_b": int(self.nx_b),
            "has_spatial": bool(self.has_spatial),
            "ring_size": r0,
            "res_size": r1,
            "write_ptr": int(self.write_ptr),
            "res_ptr": int(self.res_ptr),
            "res_seen": int(self.res_seen),
            "total_seen": int(self.total_seen),
            "x_ring": self.x[:r0].detach().cpu(),
            "x_res": self.x[rc : rc + r1].detach().cpu(),
            "ctx_p_ring": self.ctx_p[:r0].detach().cpu(),
            "ctx_p_res": self.ctx_p[rc : rc + r1].detach().cpu(),
            "ctx_s_ring": self.ctx_s[:r0].detach().cpu(),
            "ctx_s_res": self.ctx_s[rc : rc + r1].detach().cpu(),
            "tgt_p_ring": self.tgt_p[:r0].detach().cpu(),
            "tgt_p_res": self.tgt_p[rc : rc + r1].detach().cpu(),
            "tgt_s_ring": self.tgt_s[:r0].detach().cpu(),
            "tgt_s_res": self.tgt_s[rc : rc + r1].detach().cpu(),
            "is_strat_ring": self.is_strat[:r0].detach().cpu(),
            "is_strat_res": self.is_strat[rc : rc + r1].detach().cpu(),
            "has_plume_tgt_ring": self.has_plume_tgt[:r0].detach().cpu(),
            "has_plume_tgt_res": self.has_plume_tgt[rc : rc + r1].detach().cpu(),
            "has_net_evap_tgt_ring": self.has_net_evap_tgt[:r0].detach().cpu(),
            "has_net_evap_tgt_res": self.has_net_evap_tgt[rc : rc + r1].detach().cpu(),
        }
        if self.has_spatial and self.sub_maps is not None and self.tgt_maps is not None and self.tgt_has_map is not None:
            out["sub_maps_ring"] = self.sub_maps[:r0].detach().cpu()
            out["sub_maps_res"] = self.sub_maps[rc : rc + r1].detach().cpu()
            out["tgt_maps_ring"] = self.tgt_maps[:r0].detach().cpu()
            out["tgt_maps_res"] = self.tgt_maps[rc : rc + r1].detach().cpu()
            out["tgt_has_map_ring"] = self.tgt_has_map[:r0].detach().cpu()
            out["tgt_has_map_res"] = self.tgt_has_map[rc : rc + r1].detach().cpu()
        return out

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, Any] | None) -> bool:
        """Restore ring + reservoir slices if shapes match; return True on success."""
        if not isinstance(sd, dict):
            return False
        if int(sd.get("nz", -1)) != self.nz or int(sd.get("d_in", -1)) != self.d_in:
            return False
        if bool(sd.get("has_spatial", False)) != self.has_spatial:
            return False
        if self.has_spatial and (int(sd.get("ny_b", -1)) != self.ny_b or int(sd.get("nx_b", -1)) != self.nx_b):
            return False
        if "ctx_s_ring" in sd and sd["ctx_s_ring"].ndim == 2 and int(sd["ctx_s_ring"].shape[1]) != int(self.ctx_s.shape[1]):
            return False
        if "tgt_p_ring" in sd and sd["tgt_p_ring"].ndim == 3 and int(sd["tgt_p_ring"].shape[1]) != int(self.tgt_p.shape[1]):
            return False
        r0 = min(int(sd.get("ring_size", 0)), self.ring_cap, int(sd["x_ring"].shape[0]))
        r1 = min(int(sd.get("res_size", 0)), self.res_cap, int(sd["x_res"].shape[0]))
        rc = self.ring_cap
        if r0 > 0:
            self.x[:r0].copy_(sd["x_ring"][:r0].to(device=self.device, dtype=self.x.dtype))
            self.ctx_p[:r0].copy_(sd["ctx_p_ring"][:r0].to(device=self.device, dtype=self.ctx_p.dtype))
            self.ctx_s[:r0].copy_(sd["ctx_s_ring"][:r0].to(device=self.device, dtype=self.ctx_s.dtype))
            self.tgt_p[:r0].copy_(sd["tgt_p_ring"][:r0].to(device=self.device, dtype=self.tgt_p.dtype))
            self.tgt_s[:r0].copy_(sd["tgt_s_ring"][:r0].to(device=self.device, dtype=self.tgt_s.dtype))
            if "is_strat_ring" in sd:
                self.is_strat[:r0].copy_(sd["is_strat_ring"][:r0].to(device=self.device, dtype=torch.bool))
            else:
                self.is_strat[:r0].fill_(True)
            if "has_plume_tgt_ring" in sd:
                self.has_plume_tgt[:r0].copy_(sd["has_plume_tgt_ring"][:r0].to(device=self.device, dtype=torch.bool))
            else:
                self.has_plume_tgt[:r0].fill_(False)
            if "has_net_evap_tgt_ring" in sd:
                self.has_net_evap_tgt[:r0].copy_(sd["has_net_evap_tgt_ring"][:r0].to(device=self.device, dtype=torch.bool))
            else:
                self.has_net_evap_tgt[:r0].fill_(False)
            if self.has_spatial and self.sub_maps is not None and self.tgt_maps is not None and self.tgt_has_map is not None:
                self.sub_maps[:r0].copy_(sd["sub_maps_ring"][:r0].to(device=self.device, dtype=self.sub_maps.dtype))
                self.tgt_maps[:r0].copy_(sd["tgt_maps_ring"][:r0].to(device=self.device, dtype=self.tgt_maps.dtype))
                self.tgt_has_map[:r0].copy_(sd["tgt_has_map_ring"][:r0].to(device=self.device, dtype=self.tgt_has_map.dtype))
        if r1 > 0:
            self.x[rc : rc + r1].copy_(sd["x_res"][:r1].to(device=self.device, dtype=self.x.dtype))
            self.ctx_p[rc : rc + r1].copy_(sd["ctx_p_res"][:r1].to(device=self.device, dtype=self.ctx_p.dtype))
            self.ctx_s[rc : rc + r1].copy_(sd["ctx_s_res"][:r1].to(device=self.device, dtype=self.ctx_s.dtype))
            self.tgt_p[rc : rc + r1].copy_(sd["tgt_p_res"][:r1].to(device=self.device, dtype=self.tgt_p.dtype))
            self.tgt_s[rc : rc + r1].copy_(sd["tgt_s_res"][:r1].to(device=self.device, dtype=self.tgt_s.dtype))
            if "is_strat_res" in sd:
                self.is_strat[rc : rc + r1].copy_(sd["is_strat_res"][:r1].to(device=self.device, dtype=torch.bool))
            else:
                self.is_strat[rc : rc + r1].fill_(True)
            if "has_plume_tgt_res" in sd:
                self.has_plume_tgt[rc : rc + r1].copy_(sd["has_plume_tgt_res"][:r1].to(device=self.device, dtype=torch.bool))
            else:
                self.has_plume_tgt[rc : rc + r1].fill_(False)
            if "has_net_evap_tgt_res" in sd:
                self.has_net_evap_tgt[rc : rc + r1].copy_(sd["has_net_evap_tgt_res"][:r1].to(device=self.device, dtype=torch.bool))
            else:
                self.has_net_evap_tgt[rc : rc + r1].fill_(False)
            if self.has_spatial and self.sub_maps is not None and self.tgt_maps is not None and self.tgt_has_map is not None:
                self.sub_maps[rc : rc + r1].copy_(sd["sub_maps_res"][:r1].to(device=self.device, dtype=self.sub_maps.dtype))
                self.tgt_maps[rc : rc + r1].copy_(sd["tgt_maps_res"][:r1].to(device=self.device, dtype=self.tgt_maps.dtype))
                self.tgt_has_map[rc : rc + r1].copy_(sd["tgt_has_map_res"][:r1].to(device=self.device, dtype=self.tgt_has_map.dtype))
        self.ring_size = r0
        self.res_size = r1
        self.write_ptr = int(sd.get("write_ptr", r0)) % max(self.ring_cap, 1)
        self.res_ptr = int(sd.get("res_ptr", r1)) % max(self.res_cap, 1)
        self.res_seen = int(sd.get("res_seen", max(r1, int(sd.get("total_seen", r0 + r1)) // 4)))
        self.total_seen = int(sd.get("total_seen", r0 + r1))
        return True

    @torch.no_grad()
    def push(
        self,
        x: torch.Tensor,          # [B, d_in]
        ctx_p: torch.Tensor,      # [B, 10, nz]
        ctx_s: torch.Tensor,      # [B, 7]
        tgt_p: torch.Tensor,      # [B, 8, nz]
        tgt_s: torch.Tensor,      # [B, 3]
        sub_maps: torch.Tensor | None = None,     # [B, 6, ny, nx]
        tgt_maps: torch.Tensor | None = None,     # [B, 2, ny, nx]
        tgt_has_map: torch.Tensor | None = None,  # [B, 2]
        valid_mask: torch.Tensor | None = None,   # [B] bool mask excluding rolled-back/corrupted teachers
        strat_mask: torch.Tensor | None = None,   # [B] bool mask (True=spatially stratified, False=OOD outlier)
        allow_reservoir: bool = True,             # False during cold-start so untrained transients stay in FIFO ring
    ) -> None:
        b = int(x.shape[0])
        if b == 0:
            return
        # Zero-sync physical validity, rollback, & column water-budget filter guarding replay against outliers
        valid_col = _compute_replay_valid_col(x, ctx_p, ctx_s, tgt_p, tgt_s, valid_mask=valid_mask)
        n_tgt_ch = int(tgt_p.shape[1])
        if n_tgt_ch < 12:
            tgt_p = torch.cat(
                [tgt_p, torch.zeros((b, 12 - n_tgt_ch, int(tgt_p.shape[2])), device=tgt_p.device, dtype=tgt_p.dtype)],
                dim=1,
            )
        pl_flags = torch.full((b,), n_tgt_ch >= 11, device=x.device, dtype=torch.bool)
        ne_flags = torch.full((b,), n_tgt_ch >= 12, device=x.device, dtype=torch.bool)
        is_strat_b = (
            strat_mask.to(device=x.device, dtype=torch.bool).reshape(-1)
            if strat_mask is not None
            else torch.ones((b,), device=x.device, dtype=torch.bool)
        )
        # Uniform random shuffle BEFORE splitting ring vs reservoir so OOD active-learning columns
        # placed at the tail of teacher_idx never concentrate in the long-horizon reservoir.
        perm = torch.randperm(b, device=x.device)
        x = x.index_select(0, perm)
        ctx_p = ctx_p.index_select(0, perm)
        ctx_s = ctx_s.index_select(0, perm)
        tgt_p = tgt_p.index_select(0, perm)
        tgt_s = tgt_s.index_select(0, perm)
        valid_col = valid_col.index_select(0, perm)
        is_strat_b = is_strat_b.index_select(0, perm)
        pl_flags = pl_flags.index_select(0, perm)
        ne_flags = ne_flags.index_select(0, perm)
        if sub_maps is not None:
            sub_maps = sub_maps.index_select(0, perm)
        if tgt_maps is not None:
            tgt_maps = tgt_maps.index_select(0, perm)
        if tgt_has_map is not None:
            tgt_has_map = tgt_has_map.index_select(0, perm)

        # Resolution-invariant steady-state replay horizon: once the ring is warmed up (>= 4096),
        # cap single-step push to 128 randomly subsampled teacher columns so Glevel-5/6 (160-640
        # teachers/step) retain a multi-day recency ring (~4+ days across 8+ cohort rotations)
        # instead of overwriting the ring every ~20 hours.
        if b > 128 and self.ring_size >= 4096:
            x = x[:128]
            ctx_p = ctx_p[:128]
            ctx_s = ctx_s[:128]
            tgt_p = tgt_p[:128]
            tgt_s = tgt_s[:128]
            valid_col = valid_col[:128]
            is_strat_b = is_strat_b[:128]
            pl_flags = pl_flags[:128]
            ne_flags = ne_flags[:128]
            if sub_maps is not None:
                sub_maps = sub_maps[:128]
            if tgt_maps is not None:
                tgt_maps = tgt_maps[:128]
            if tgt_has_map is not None:
                tgt_has_map = tgt_has_map[:128]
            b = 128
        if b > self.ring_cap:
            x = x[: self.ring_cap]
            ctx_p = ctx_p[: self.ring_cap]
            ctx_s = ctx_s[: self.ring_cap]
            tgt_p = tgt_p[: self.ring_cap]
            tgt_s = tgt_s[: self.ring_cap]
            valid_col = valid_col[: self.ring_cap]
            is_strat_b = is_strat_b[: self.ring_cap]
            pl_flags = pl_flags[: self.ring_cap]
            ne_flags = ne_flags[: self.ring_cap]
            if sub_maps is not None:
                sub_maps = sub_maps[: self.ring_cap]
            if tgt_maps is not None:
                tgt_maps = tgt_maps[: self.ring_cap]
            if tgt_has_map is not None:
                tgt_has_map = tgt_has_map[: self.ring_cap]
            b = int(x.shape[0])

        has_any = valid_col.any()
        good_i = torch.argmax(valid_col.to(torch.int32)).unsqueeze(0)
        res_ok = valid_col & is_strat_b
        has_res_ok = res_ok.any()
        good_res_i = torch.argmax(res_ok.to(torch.int32)).unsqueeze(0)
        fill_fb_i = torch.where(has_res_ok, good_res_i, good_i)

        x_ring_src = torch.where(valid_col.unsqueeze(1), x, x.index_select(0, good_i))
        ctx_p_ring_src = torch.where(valid_col.view(-1, 1, 1), ctx_p, ctx_p.index_select(0, good_i))
        ctx_s_ring_src = torch.where(valid_col.unsqueeze(1), ctx_s, ctx_s.index_select(0, good_i))
        tgt_p_ring_src = torch.where(valid_col.view(-1, 1, 1), tgt_p, tgt_p.index_select(0, good_i))
        tgt_s_ring_src = torch.where(valid_col.unsqueeze(1), tgt_s, tgt_s.index_select(0, good_i))
        is_strat_ring_src = torch.where(valid_col, is_strat_b, is_strat_b.index_select(0, good_i))
        pl_ring_src = torch.where(valid_col, pl_flags, pl_flags.index_select(0, good_i))
        ne_ring_src = torch.where(valid_col, ne_flags, ne_flags.index_select(0, good_i))
        if sub_maps is not None:
            sm_ring_src = torch.where(valid_col.view(-1, 1, 1, 1), sub_maps, sub_maps.index_select(0, good_i))
        else:
            sm_ring_src = None
        if tgt_maps is not None:
            tm_ring_src = torch.where(valid_col.view(-1, 1, 1, 1), tgt_maps, tgt_maps.index_select(0, good_i))
        else:
            tm_ring_src = None
        if tgt_has_map is not None:
            hm_ring_src = torch.where(valid_col.unsqueeze(1), tgt_has_map, tgt_has_map.index_select(0, good_i))
        else:
            hm_ring_src = None

        # Clamp float16 features safely away from FP16 overflow (max 65504)
        x_f16 = torch.clamp(x_ring_src, -100.0, 100.0).to(torch.float16)
        use_sp = (
            self.has_spatial
            and self.sub_maps is not None
            and self.tgt_maps is not None
            and self.tgt_has_map is not None
            and sm_ring_src is not None
            and tm_ring_src is not None
            and hm_ring_src is not None
        )
        if use_sp:
            assert sm_ring_src is not None and tm_ring_src is not None and hm_ring_src is not None
            sm_f16 = torch.clamp(
                _resize_spatial_for_buffer(sm_ring_src, self.ny_b, self.nx_b, is_prob=False), -10.0, 10.0
            ).to(torch.float16)
            tm_res = _resize_spatial_for_buffer(tm_ring_src, self.ny_b, self.nx_b, is_prob=True)
            tm_res = torch.cat([
                torch.clamp(tm_res[:, :2], 0.0, 1.0),
                torch.clamp(tm_res[:, 2:], -15.0, 15.0),
            ], dim=1) if int(tm_res.shape[1]) > 2 else torch.clamp(tm_res, 0.0, 1.0)
            tm_f16 = tm_res.to(torch.float16)

        # 1. Insert 75% into rolling recency ring [0, ring_cap) via contiguous slices
        #    During cold-start (allow_reservoir=False), route 100% to the FIFO ring so
        #    untrained transient states never pollute the long-horizon reservoir.
        if allow_reservoir:
            n_ring = max(1, (3 * b) // 4)
        else:
            n_ring = b
        w0 = int(self.write_ptr)
        first_chunk = min(n_ring, self.ring_cap - w0)
        rem_chunk = n_ring - first_chunk
        w1 = w0 + first_chunk
        self.x[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(x_f16[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.x[w0:w1]))
        self.ctx_p[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(ctx_p_ring_src[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.ctx_p[w0:w1]))
        self.ctx_s[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(ctx_s_ring_src[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.ctx_s[w0:w1]))
        self.tgt_p[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(tgt_p_ring_src[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_p[w0:w1]))
        self.tgt_s[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(tgt_s_ring_src[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_s[w0:w1]))
        self.is_strat[w0:w1].copy_(torch.where(has_any, is_strat_ring_src[:first_chunk], self.is_strat[w0:w1]))
        self.has_plume_tgt[w0:w1].copy_(torch.where(has_any, pl_ring_src[:first_chunk], self.has_plume_tgt[w0:w1]))
        self.has_net_evap_tgt[w0:w1].copy_(torch.where(has_any, ne_ring_src[:first_chunk], self.has_net_evap_tgt[w0:w1]))
        if use_sp:
            assert hm_ring_src is not None
            self.sub_maps[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(sm_f16[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.sub_maps[w0:w1]))
            self.tgt_maps[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(tm_f16[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_maps[w0:w1]))
            self.tgt_has_map[w0:w1].copy_(torch.where(has_any, torch.nan_to_num(hm_ring_src[:first_chunk], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_has_map[w0:w1]))
        if rem_chunk > 0:
            self.x[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(x_f16[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.x[0:rem_chunk]))
            self.ctx_p[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(ctx_p_ring_src[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.ctx_p[0:rem_chunk]))
            self.ctx_s[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(ctx_s_ring_src[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.ctx_s[0:rem_chunk]))
            self.tgt_p[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(tgt_p_ring_src[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_p[0:rem_chunk]))
            self.tgt_s[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(tgt_s_ring_src[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_s[0:rem_chunk]))
            self.is_strat[0:rem_chunk].copy_(torch.where(has_any, is_strat_ring_src[first_chunk:n_ring], self.is_strat[0:rem_chunk]))
            self.has_plume_tgt[0:rem_chunk].copy_(torch.where(has_any, pl_ring_src[first_chunk:n_ring], self.has_plume_tgt[0:rem_chunk]))
            self.has_net_evap_tgt[0:rem_chunk].copy_(torch.where(has_any, ne_ring_src[first_chunk:n_ring], self.has_net_evap_tgt[0:rem_chunk]))
            if use_sp:
                assert hm_ring_src is not None
                self.sub_maps[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(sm_f16[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.sub_maps[0:rem_chunk]))
                self.tgt_maps[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(tm_f16[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_maps[0:rem_chunk]))
                self.tgt_has_map[0:rem_chunk].copy_(torch.where(has_any, torch.nan_to_num(hm_ring_src[first_chunk:n_ring], nan=0.0, posinf=0.0, neginf=0.0), self.tgt_has_map[0:rem_chunk]))
        self.write_ptr = (w0 + n_ring) % self.ring_cap
        self.ring_size = min(self.ring_cap, self.ring_size + n_ring)

        # 2. Insert 25% into long-horizon uniform reservoir [ring_cap, capacity)
        #    Strictly admit valid, spatially stratified columns so the long-term memory remains unbiased.
        n_res = min(b - n_ring, self.res_cap) if allow_reservoir else 0
        if n_res > 0 and self.res_cap > 0:
            if self.res_size < self.res_cap:
                take = min(n_res, self.res_cap - self.res_size)
                sl_r = slice(n_ring, n_ring + take)
                rok_s = res_ok[sl_r]
                x_res_f16 = torch.clamp(torch.where(rok_s.unsqueeze(1), x[sl_r], x.index_select(0, fill_fb_i)), -100.0, 100.0).to(torch.float16)
                cp_res_src = torch.where(rok_s.view(-1, 1, 1), ctx_p[sl_r], ctx_p.index_select(0, fill_fb_i))
                cs_res_src = torch.where(rok_s.unsqueeze(1), ctx_s[sl_r], ctx_s.index_select(0, fill_fb_i))
                tp_res_src = torch.where(rok_s.view(-1, 1, 1), tgt_p[sl_r], tgt_p.index_select(0, fill_fb_i))
                ts_res_src = torch.where(rok_s.unsqueeze(1), tgt_s[sl_r], tgt_s.index_select(0, fill_fb_i))
                st_res_src = torch.where(rok_s, is_strat_b[sl_r], is_strat_b.index_select(0, fill_fb_i))
                pl_res_src = torch.where(rok_s, pl_flags[sl_r], pl_flags.index_select(0, fill_fb_i))
                ne_res_src = torch.where(rok_s, ne_flags[sl_r], ne_flags.index_select(0, fill_fb_i))
                r0 = self.ring_cap + self.res_size
                r1 = r0 + take
                self.x[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(x_res_f16, nan=0.0, posinf=0.0, neginf=0.0), self.x[r0:r1]))
                self.ctx_p[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(cp_res_src, nan=0.0, posinf=0.0, neginf=0.0), self.ctx_p[r0:r1]))
                self.ctx_s[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(cs_res_src, nan=0.0, posinf=0.0, neginf=0.0), self.ctx_s[r0:r1]))
                self.tgt_p[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(tp_res_src, nan=0.0, posinf=0.0, neginf=0.0), self.tgt_p[r0:r1]))
                self.tgt_s[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(ts_res_src, nan=0.0, posinf=0.0, neginf=0.0), self.tgt_s[r0:r1]))
                self.is_strat[r0:r1].copy_(torch.where(has_any, st_res_src, self.is_strat[r0:r1]))
                self.has_plume_tgt[r0:r1].copy_(torch.where(has_any, pl_res_src, self.has_plume_tgt[r0:r1]))
                self.has_net_evap_tgt[r0:r1].copy_(torch.where(has_any, ne_res_src, self.has_net_evap_tgt[r0:r1]))
                if use_sp:
                    assert sub_maps is not None and tgt_maps is not None and tgt_has_map is not None
                    sm_r_raw = torch.where(rok_s.view(-1, 1, 1, 1), sub_maps[sl_r], sub_maps.index_select(0, fill_fb_i))
                    tm_r_raw = torch.where(rok_s.view(-1, 1, 1, 1), tgt_maps[sl_r], tgt_maps.index_select(0, fill_fb_i))
                    hm_r_raw = torch.where(rok_s.unsqueeze(1), tgt_has_map[sl_r], tgt_has_map.index_select(0, fill_fb_i))
                    sm_r_f16 = torch.clamp(
                        _resize_spatial_for_buffer(sm_r_raw, self.ny_b, self.nx_b, is_prob=False), -10.0, 10.0
                    ).to(torch.float16)
                    tm_r_res = _resize_spatial_for_buffer(tm_r_raw, self.ny_b, self.nx_b, is_prob=True)
                    tm_r_res = torch.cat([
                        torch.clamp(tm_r_res[:, :2], 0.0, 1.0),
                        torch.clamp(tm_r_res[:, 2:], -15.0, 15.0),
                    ], dim=1) if int(tm_r_res.shape[1]) > 2 else torch.clamp(tm_r_res, 0.0, 1.0)
                    tm_r_f16 = tm_r_res.to(torch.float16)
                    self.sub_maps[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(sm_r_f16, nan=0.0, posinf=0.0, neginf=0.0), self.sub_maps[r0:r1]))
                    self.tgt_maps[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(tm_r_f16, nan=0.0, posinf=0.0, neginf=0.0), self.tgt_maps[r0:r1]))
                    self.tgt_has_map[r0:r1].copy_(torch.where(has_any, torch.nan_to_num(hm_r_raw, nan=0.0, posinf=0.0, neginf=0.0), self.tgt_has_map[r0:r1]))
                self.res_size += take
            else:
                # Duplicate-free coprime modulo sweep + exact Vitter acceptance on res_seen (0.02 rolling floor)
                idx_r = self.ring_cap + _replay_stride_indices(
                    self.res_ptr, self.res_stride, n_res, self.res_cap, self.device
                )
                self.res_ptr = (self.res_ptr + n_res * self.res_stride) % self.res_cap
                p_acc = max(min(1.0, float(self.res_cap) / float(max(self.res_seen + n_res, 1))), 0.02)
                accept = (torch.rand((n_res,), device=self.device) < p_acc) & res_ok[n_ring : n_ring + n_res]
                _reservoir_blend(self.x, idx_r, x_f16[n_ring : n_ring + n_res], accept)
                _reservoir_blend(self.ctx_p, idx_r, ctx_p_ring_src[n_ring : n_ring + n_res], accept)
                _reservoir_blend(self.ctx_s, idx_r, ctx_s_ring_src[n_ring : n_ring + n_res], accept)
                _reservoir_blend(self.tgt_p, idx_r, tgt_p_ring_src[n_ring : n_ring + n_res], accept)
                _reservoir_blend(self.tgt_s, idx_r, tgt_s_ring_src[n_ring : n_ring + n_res], accept)
                self.is_strat[idx_r] = torch.where(accept, torch.ones_like(accept), self.is_strat[idx_r])
                self.has_plume_tgt[idx_r] = torch.where(accept, pl_ring_src[n_ring : n_ring + n_res], self.has_plume_tgt[idx_r])
                self.has_net_evap_tgt[idx_r] = torch.where(accept, ne_ring_src[n_ring : n_ring + n_res], self.has_net_evap_tgt[idx_r])
                if use_sp:
                    assert hm_ring_src is not None
                    _reservoir_blend(self.sub_maps, idx_r, sm_f16[n_ring : n_ring + n_res], accept)
                    _reservoir_blend(self.tgt_maps, idx_r, tm_f16[n_ring : n_ring + n_res], accept)
                    _reservoir_blend(self.tgt_has_map, idx_r, hm_ring_src[n_ring : n_ring + n_res], accept)
            self.res_seen += n_res

        self.total_seen += b

    def sample(
        self,
        batch_size: int,
        *,
        return_strat: bool = False,
        return_plume_mask: bool = False,
        return_net_evap_mask: bool = False,
    ) -> tuple[Any, ...]:
        # Always sample exact `batch_size` (with replacement when buffer is still filling)
        # so tensor shapes stay static across warmup steps, preventing MPSGraph/CUDA recompilations.
        n = max(int(batch_size), 1)
        if self.res_size > 0 and self.ring_size > 0:
            # Smoothly ramp reservoir sampling fraction from 0 -> 0.5 as res_size grows to 4096
            # so a small freshly populated reservoir is never oversampled at 50%.
            res_frac = min(0.5, float(self.res_size) / 8192.0)
            n_res_target = min(int(round(n * res_frac)), self.res_size)
            if self.res_size >= 64 and n >= 4:
                n_res_target = max(n_res_target, 1)
            if self.ring_size < (n - n_res_target):
                n_ring_s = self.ring_size
                n_res_s = n - n_ring_s
            else:
                n_res_s = n_res_target
                n_ring_s = n - n_res_s
            if n_res_s > 0 and n_ring_s > 0:
                i1 = torch.randint(0, self.ring_size, (n_ring_s,), device=self.device)
                i2 = torch.randint(self.ring_cap, self.ring_cap + self.res_size, (n_res_s,), device=self.device)
                idx = torch.cat([i1, i2], dim=0)
            elif n_ring_s > 0:
                idx = torch.randint(0, self.ring_size, (n,), device=self.device)
            else:
                idx = torch.randint(self.ring_cap, self.ring_cap + self.res_size, (n,), device=self.device)
        elif self.ring_size > 0:
            idx = torch.randint(0, self.ring_size, (n,), device=self.device)
        else:
            idx = torch.randint(self.ring_cap, self.ring_cap + self.res_size, (n,), device=self.device)
        sm = self.sub_maps.index_select(0, idx).to(torch.float32) if self.sub_maps is not None else None
        tm = self.tgt_maps.index_select(0, idx).to(torch.float32) if self.tgt_maps is not None else None
        hm = self.tgt_has_map.index_select(0, idx) if self.tgt_has_map is not None else None
        out = (
            self.x.index_select(0, idx).to(torch.float32),
            self.ctx_p.index_select(0, idx),
            self.ctx_s.index_select(0, idx),
            self.tgt_p.index_select(0, idx),
            self.tgt_s.index_select(0, idx),
            sm,
            tm,
            hm,
        )
        if return_strat:
            out = (*out, self.is_strat.index_select(0, idx))
        if return_plume_mask:
            out = (*out, self.has_plume_tgt.index_select(0, idx))
        if return_net_evap_mask:
            out = (*out, self.has_net_evap_tgt.index_select(0, idx))
        return out


# ---------------------------------------------------------------------------
# 4. Self-Distillation Controller State & Online Training / Inference Step
# ---------------------------------------------------------------------------
@dataclass
class CRMSelfDistillState:
    """Prognostic state for online active-learning 2D/3D CRM self-distillation."""

    net: CRMSelfDistillNet
    optimizer: torch.optim.Optimizer
    replay: GPUReplayBuffer
    stride: int
    warmup_steps: int
    dwell_steps: int
    n_cells: int
    cohort_id: torch.Tensor             # [n_cells] int64 spatially stratified cohort in 0..stride-1
    last_uncertainty: torch.Tensor      # [n_cells] float32 epistemic spread from previous step
    steps_seen: int = 0
    grad_updates: int = 0
    ema_loss: float = 1.0
    ema_val_rmse_thm: float = 1.0
    ema_val_rmse_qn: float = 1.0e-3
    teacher_frac_last: float = 1.0
    # Prognostic convective lifecycle memory updated identically across teacher & student columns
    # via exact exponential integration (Mapes & Neale, 2011; Colin et al., 2019; AOBA Eq. 8.15b)
    mem_prec_fast: torch.Tensor | None = None   # [n_cells] 3.0 h convective precipitation EMA [mm/d]
    mem_prec_slow: torch.Tensor | None = None   # [n_cells] 10.0 h convective/cold-pool memory [mm/d]
    mem_buoy_slow: torch.Tensor | None = None   # [n_cells] 3.0 h positive surface buoyancy EMA [m^2 s^-3]
    # Pre-update shadow evaluation on teacher columns (Host Atmosphere + Land-Tile coupling fidelity)
    shadow_metrics_gpu: torch.Tensor | None = None
    shadow_step: int = -1
    # Per-cell spatial shadow divergence accumulators (reset monthly for Zarr maps, zero CPU sync)
    shadow_map_sum: torch.Tensor | None = None   # [5, n_cells]: atm_dthm, atm_dprec, atm_unc, land_dthm0, land_dprec
    shadow_map_cnt: torch.Tensor | None = None   # [2, n_cells]: atm_visits, land_visits
    base_lr: float = 1.5e-3
    _last_lr: float = 1.5e-3
    ema_net: CRMSelfDistillNet | None = None
    ema_decay: float = 0.988
    min_replay_override: int = 0
    pinned_teacher_ids: torch.Tensor | None = None
    k_top_crm: int | None = None
    _scvt_adv_cache: dict[tuple[int, int, str], tuple[torch.Tensor, ...]] | None = None


@torch.no_grad()
def _update_ema_weights(ema_net: nn.Module | None, live_net: nn.Module, decay: float) -> None:
    """Update inference EMA (Polyak) weights in-place (`decay <= 0` performs an exact hard copy)."""
    if ema_net is None:
        return
    d = float(decay)
    e_params = list(ema_net.parameters())
    l_params = list(live_net.parameters())
    if e_params:
        if d <= 0.0:
            torch._foreach_copy_(e_params, l_params)
        else:
            torch._foreach_lerp_(e_params, l_params, 1.0 - d)
    e_bufs = list(ema_net.buffers())
    l_bufs = list(live_net.buffers())
    if e_bufs:
        torch._foreach_copy_(e_bufs, l_bufs)


def _build_continual_adamw(
    net: nn.Module,
    lr: float,
    device: torch.device,
    *,
    weight_decay: float = 1.0e-2,
    betas: tuple[float, float] = (0.5, 0.99),
) -> torch.optim.AdamW:
    """Construct continual-learning AdamW with selective 2D weight decay and CUDA-Graph-safe LR.

    Strong decoupled weight decay on matrix weights (`ndim >= 2`, zero on biases and LayerNorm)
    prevents unbounded weight-norm growth and plasticity loss over multi-year online training
    (Lyle et al., 2023; Dohare et al., 2024). Lower first-moment momentum (`beta1 = 0.5`)
    eliminates multi-hour global-mean overshoot ringing under online mini-batch updates.
    On CUDA (`capturable=True`), storing `lr` as a 0-D device tensor allows in-place adaptive
    LR updates without invalidating captured graphs.
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for _, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    def _make_lr(val: float) -> float | torch.Tensor:
        return (
            torch.tensor(float(val), device=device, dtype=torch.float32)
            if device.type == "cuda"
            else float(val)
        )

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append(
            {"params": decay_params, "weight_decay": float(weight_decay), "lr_scale": 1.0, "lr": _make_lr(float(lr))}
        )
    if no_decay_params:
        param_groups.append(
            {"params": no_decay_params, "weight_decay": 0.0, "lr_scale": 1.0, "lr": _make_lr(float(lr))}
        )
    return torch.optim.AdamW(
        param_groups,
        lr=float(lr),
        betas=betas,
        fused=(device.type == "cuda"),
        capturable=(device.type == "cuda"),
        foreach=(device.type == "mps"),
    )


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, target_lr: float, last_lr: float) -> float:
    """Update optimizer learning rate in-place only on regime transitions (zero CUDA-Graph churn)."""
    t_lr = float(target_lr)
    if abs(t_lr - float(last_lr)) <= 1.0e-12:
        return float(last_lr)
    for pg in optimizer.param_groups:
        scaled_lr = t_lr * float(pg.get("lr_scale", 1.0))
        cur_lr = pg.get("lr")
        if isinstance(cur_lr, torch.Tensor):
            cur_lr.fill_(scaled_lr)
        else:
            pg["lr"] = scaled_lr
    return t_lr


def _ensure_convective_memory(state: CRMSelfDistillState, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, dt_t = ref.device, ref.dtype
    if state.mem_prec_fast is None or state.mem_prec_fast.shape != (state.n_cells,):
        state.mem_prec_fast = torch.zeros((state.n_cells,), device=dev, dtype=dt_t)
    elif state.mem_prec_fast.device != dev:
        state.mem_prec_fast = state.mem_prec_fast.to(device=dev, dtype=dt_t)
    if state.mem_prec_slow is None or state.mem_prec_slow.shape != (state.n_cells,):
        state.mem_prec_slow = torch.zeros((state.n_cells,), device=dev, dtype=dt_t)
    elif state.mem_prec_slow.device != dev:
        state.mem_prec_slow = state.mem_prec_slow.to(device=dev, dtype=dt_t)
    if state.mem_buoy_slow is None or state.mem_buoy_slow.shape != (state.n_cells,):
        state.mem_buoy_slow = torch.zeros((state.n_cells,), device=dev, dtype=dt_t)
    elif state.mem_buoy_slow.device != dev:
        state.mem_buoy_slow = state.mem_buoy_slow.to(device=dev, dtype=dt_t)
    return state.mem_prec_fast, state.mem_prec_slow, state.mem_buoy_slow


def get_convective_memory_features(
    state: CRMSelfDistillState,
    buoy_flux_cell: torch.Tensor,
) -> torch.Tensor:
    """Return `[n_cells, 4]` SCVT-advected convective organization & diurnal surface-buoyancy memory.

    Cols 0–1 supply the horizontal-wind-advected convective organization scalars `M_org`
    (`tau = 3 h` cold-pool/gust memory and `tau = 10 h` MCS/moisture-mode memory, thresholded
    above light trade drizzle so only organized precipitation systems are transported downwind
    across Voronoi cells without Eulerian cell-locking). Cols 2–3 carry diurnal surface buoyancy.
    """
    mp_f, mp_s, mb_s = _ensure_convective_memory(state, buoy_flux_cell)
    b_pos = torch.clamp(buoy_flux_cell, min=0.0)
    return torch.stack([
        torch.clamp(mp_f * 0.15, 0.0, 5.0),
        torch.clamp(mp_s * 0.15, 0.0, 5.0),
        torch.clamp(mb_s * 200.0, 0.0, 5.0),
        torch.clamp((b_pos - mb_s) * 200.0, -5.0, 5.0),
    ], dim=1).contiguous()


def advect_convective_memory_scvt(
    state: CRMSelfDistillState,
    mesh: Any,
    u_edge: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
) -> None:
    """Advect scalar convective organization memory across SCVT Voronoi cells by lower-mid steering wind."""
    dt_f = max(float(dt), 0.0)
    if dt_f <= 0.0:
        return
    mp_f, mp_s, _ = _ensure_convective_memory(state, u_edge)
    nz = int(u_edge.shape[0])
    nc = int(state.n_cells)
    dev_key = (nz, nc, str(u_edge.device))
    cache = getattr(state, "_scvt_adv_cache", None)
    if cache is None:
        cache = {}
        setattr(state, "_scvt_adv_cache", cache)
    entry = cache.get(dev_key)
    if entry is None:
        e_idx = mesh.edges_on_cell.to(device=u_edge.device, dtype=torch.int64)
        sgn = mesh.edge_sign_on_cell.to(device=u_edge.device, dtype=u_edge.dtype)
        cells_e = mesh.cells_on_edge.to(device=u_edge.device, dtype=torch.int64)
        nb_cells = torch.where(sgn > 0.0, cells_e[:, 1][e_idx], cells_e[:, 0][e_idx])
        valid_e = (sgn != 0.0).to(u_edge.dtype)
        dv_over_a = (
            mesh.dv_edge.to(device=u_edge.device, dtype=u_edge.dtype)[e_idx] * valid_e
        ) / torch.clamp(mesh.area_cell.to(device=u_edge.device, dtype=u_edge.dtype).unsqueeze(-1), min=1.0)
        z_agl_0 = z_c[:, 0] - z_c[0, 0]
        w_raw = dz_c[:, 0] * ((z_agl_0 >= 800.0) & (z_agl_0 <= 5200.0)).to(z_c.dtype)
        w_fb = torch.zeros((nz,), device=z_c.device, dtype=z_c.dtype)
        k_fb = min(nz, 4)
        w_fb[:k_fb] = torch.clamp(dz_c[:k_fb, 0], min=1.0)
        w_sel = torch.where(w_raw.sum() > 1.0e-6, w_raw, w_fb)
        w_k_steer = (w_sel / torch.clamp(w_sel.sum(), min=1.0e-6)).to(u_edge.dtype).unsqueeze(-1)
        entry = (e_idx, sgn, nb_cells, dv_over_a, w_k_steer)
        cache[dev_key] = entry

    e_idx, sgn, nb_cells, dv_over_a, w_k_steer = entry
    u_e_steer = (w_k_steer * u_edge).sum(dim=0)
    r_in = torch.clamp(-sgn * u_e_steer[e_idx], min=0.0) * dv_over_a
    cfl = dt_f * r_in.sum(dim=-1, keepdim=True)
    w_nb = (dt_f * torch.clamp(0.85 / torch.clamp(cfl, min=1.0e-6), max=1.0)) * r_in
    # Increment/anomaly form preserves uniform fields to 0 ULP and guarantees min-max monotonicity
    mp_f.add_((w_nb * (mp_f[nb_cells] - mp_f.unsqueeze(-1))).sum(dim=-1))
    mp_s.add_((w_nb * (mp_s[nb_cells] - mp_s.unsqueeze(-1))).sum(dim=-1))


def update_convective_memory(
    state: CRMSelfDistillState,
    precip_mm_day_cell: torch.Tensor,
    buoy_flux_cell: torch.Tensor,
    dt: float,
    *,
    mesh: Any = None,
    u_edge: torch.Tensor | None = None,
    z_c: torch.Tensor | None = None,
    dz_c: torch.Tensor | None = None,
) -> None:
    """Advect organization memory with steering wind and advance lifecycle via exact exponential integration."""
    if mesh is not None and u_edge is not None and z_c is not None and dz_c is not None:
        advect_convective_memory_scvt(state, mesh, u_edge, z_c, dz_c, dt)
    mp_f, mp_s, mb_s = _ensure_convective_memory(state, buoy_flux_cell)
    p_cur = torch.clamp(precip_mm_day_cell, min=0.0, max=500.0)
    # Threshold light trade-wind drizzle (<= 2.5 mm/d) so only organized systems accumulate memory
    p_org_src = torch.clamp(p_cur - 2.5, min=0.0, max=500.0)
    b_pos = torch.clamp(buoy_flux_cell, min=0.0)
    a_pf = -math.expm1(-max(float(dt), 0.0) / 10800.0)
    a_ps = -math.expm1(-max(float(dt), 0.0) / 36000.0)
    a_bs = -math.expm1(-max(float(dt), 0.0) / 10800.0)
    mp_f.add_(a_pf * (p_org_src - mp_f))
    mp_s.add_(a_ps * (p_org_src - mp_s))
    mb_s.add_(a_bs * (b_pos - mb_s))


def init_crm_self_distill_state(
    n_cells: int,
    nz: int,
    device: torch.device,
    *,
    stride: int = 13,
    warmup_steps: int = 24,
    dwell_steps: int = 12,
    hidden_dim: int = 192,
    replay_size: int = 65536,
    lr: float = 1.5e-3,
    ny: int = 1,
    nx: int = 8,
    global_cell_ids: torch.Tensor | None = None,
    k_top_crm: int | None = None,
    dt_host: float = 720.0,
    async_teacher_stride: int = 1,
    ring_cap: int | None = None,
) -> CRMSelfDistillState:
    """Initialize online self-distilling 2D/3D CRM student network, optimizer, and GPU replay buffer."""
    st = max(int(stride), 2)
    net = CRMSelfDistillNet(nz=nz, hidden_dim=hidden_dim).to(device=device, dtype=torch.float32)
    ema_net = copy.deepcopy(net).to(device=device, dtype=torch.float32)
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_net.eval()
    opt = _build_continual_adamw(net, lr=lr, device=device, weight_decay=1.0e-4, betas=(0.5, 0.99))
    cap_eff = max(int(replay_size), 1024)
    if ring_cap is None:
        # Derive recency ring capacity from teacher push rate for a ~14-day FIFO horizon
        # across arbitrary glevel, teacher stride, async cadence, and host timestep.
        n_teach_est = max(1, (int(n_cells) + st - 1) // st)
        ring_per_step = min(max(1, (3 * n_teach_est) // 4), 96)
        steps_per_day = max(86400.0 / max(float(dt_host), 1.0), 1.0)
        pushes_per_day = ring_per_step * (steps_per_day / float(max(int(async_teacher_stride), 1)))
        ring_cap_eff = max(
            min(int(round(14.0 * pushes_per_day)), cap_eff // 2),
            min(2048, cap_eff // 2),
        )
    else:
        ring_cap_eff = int(ring_cap)
    replay = GPUReplayBuffer(
        capacity=replay_size, nz=nz, device=device, ny=ny, nx=nx, ring_cap=ring_cap_eff
    )
    # Quasi-uniform spatial cohort hash across all latitudes/longitudes (coprime Knuth multiplier)
    if global_cell_ids is not None:
        cell_ids = global_cell_ids.to(device=device, dtype=torch.int64).reshape(-1)
    else:
        cell_ids = torch.arange(n_cells, device=device, dtype=torch.int64)
    cohort_id = ((cell_ids * _pick_coprime_stride(st)) % st).to(torch.int64)
    return CRMSelfDistillState(
        net=net,
        optimizer=opt,
        replay=replay,
        stride=st,
        warmup_steps=max(int(warmup_steps), 1),
        dwell_steps=max(int(dwell_steps), 1),
        n_cells=int(n_cells),
        cohort_id=cohort_id,
        last_uncertainty=torch.zeros(n_cells, device=device, dtype=torch.float32),
        base_lr=float(lr),
        _last_lr=float(lr),
        ema_net=ema_net,
        ema_decay=0.988,
        k_top_crm=k_top_crm,
    )


def _get_cohort_members(
    cohort_id: torch.Tensor,
    stride: int,
    cache_owner: object | None = None,
) -> list[torch.Tensor]:
    """Return cached list of per-cohort cell-index tensors (eliminates repeated `torch.nonzero` GPU syncs)."""
    st = max(int(stride), 1)
    cached = getattr(cache_owner, "_cohort_members_cache", None) if cache_owner is not None else None
    if cached is not None and cached[0] is cohort_id and cached[1] == st:
        return cached[2]
    cid_cpu = cohort_id.detach().cpu().to(dtype=torch.int64)
    dev = cohort_id.device
    n_cells = int(cid_cpu.numel())
    expected_unique = min(st, n_cells)
    valid_cohorts = n_cells == 0 or (
        int(cid_cpu.min().item()) >= 0
        and int(cid_cpu.max().item()) < st
        and int((torch.bincount(cid_cpu, minlength=st) > 0).sum().item()) == expected_unique
    )
    cache_key_tensor = cohort_id
    if not valid_cohorts:
        rebuilt_cpu = ((torch.arange(n_cells, dtype=torch.int64) * _pick_coprime_stride(st)) % st).to(torch.int64)
        cid_cpu = rebuilt_cpu
        rebuilt_dev = rebuilt_cpu.to(device=dev)
        cache_key_tensor = rebuilt_dev
        if cache_owner is not None and hasattr(cache_owner, "cohort_id"):
            setattr(cache_owner, "cohort_id", rebuilt_dev)
            setattr(cache_owner, "_sel_cache", None)
    members: list[torch.Tensor] = []
    for c in range(st):
        idx_c = torch.nonzero(cid_cpu == c, as_tuple=False).squeeze(-1)
        if int(idx_c.numel()) > 1:
            # Deterministic per-cohort shuffle so prefix slices (`anchor_all[:n_anchor]`)
            # sample uniformly across all latitudes/longitudes instead of low SCVT cell IDs.
            gen = torch.Generator(device="cpu").manual_seed(104729 + c * 7919)
            idx_c = idx_c[torch.randperm(int(idx_c.numel()), generator=gen)]
        members.append(idx_c.to(dev))
    if cache_owner is not None:
        setattr(cache_owner, "_cohort_members_cache", (cache_key_tensor, st, members))
    return members


def _select_hybrid_teacher_indices(
    cohort_id: torch.Tensor,
    unc_vec: torch.Tensor,
    n_cells: int,
    stride: int,
    steps_seen: int,
    warmup_steps: int,
    dwell_steps: int,
    *,
    allow_sparse_warmup: bool = False,
    cohort_members: list[torch.Tensor] | None = None,
    pinned_teacher_ids: torch.Tensor | None = None,
    state_ood_score: torch.Tensor | None = None,
    enable_anchor: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Select `(teacher_idx, student_idx)` with optional persistent RCEMIP self-aggregation anchor.

    Uses pre-bucketed `cohort_members` and fixed-shape `topk` student extraction for zero
    CPU–GPU synchronization (`torch.nonzero`) on teacher rotation steps.
    """
    in_warmup = steps_seen < warmup_steps
    if in_warmup and not allow_sparse_warmup:
        return None
    n_teach = max(1, (n_cells + stride - 1) // stride)
    if n_teach >= n_cells:
        return None

    def _coh(c_id: int) -> torch.Tensor:
        if cohort_members is not None and 0 <= c_id < len(cohort_members):
            return cohort_members[c_id]
        return torch.nonzero(cohort_id == c_id, as_tuple=False).squeeze(-1)

    n_pin = 0
    pin_ids: torch.Tensor | None = None
    if pinned_teacher_ids is not None and int(pinned_teacher_ids.numel()) > 0:
        pin_ids = pinned_teacher_ids.to(device=cohort_id.device, dtype=torch.int64).reshape(-1)
        if int(pin_ids.numel()) >= n_teach:
            pin_ids = pin_ids[:n_teach]
        n_pin = int(pin_ids.numel())

    def _filter_unpinned(idx_t: torch.Tensor) -> torch.Tensor:
        if pin_ids is None or int(idx_t.numel()) == 0:
            return idx_t
        return idx_t[~torch.isin(idx_t, pin_ids)]

    n_free = max(n_teach - n_pin, 0)
    n_ood = max(1, n_free // 6) if (not in_warmup and n_free >= 4) else 0
    use_anchor = (dwell_steps >= 48) if enable_anchor is None else bool(enable_anchor)
    if n_free == 0 and pin_ids is not None:
        base_sel = pin_ids
    elif in_warmup:
        # Fast stratified global sweep during sparse warmup while preserving persistent anchor slots
        dwell_w = max(warmup_steps // 4, 1)
        if use_anchor and stride >= 3 and n_free >= 8:
            anchor_all = _filter_unpinned(_coh(0))
            n_anchor = min(int(anchor_all.numel()), max(n_free // 2, 1))
            anchor_sel = anchor_all[:n_anchor]
            rot_cohort = 1 + ((steps_seen // dwell_w) % (stride - 1))
            rot_all = _filter_unpinned(_coh(rot_cohort))
            n_rot_keep = min(int(rot_all.numel()), max(n_free - n_anchor, 0))
            dyn_sel = torch.cat([anchor_sel, rot_all[:n_rot_keep]], dim=0) if n_rot_keep > 0 else anchor_sel
        else:
            active_cohort = (steps_seen // dwell_w) % stride
            rot_idx = _filter_unpinned(_coh(active_cohort))
            dyn_sel = rot_idx[:min(int(rot_idx.numel()), n_free)]
        base_sel = torch.cat([pin_ids, dyn_sel], dim=0) if (pin_ids is not None and int(dyn_sel.numel()) > 0) else (pin_ids if pin_ids is not None else dyn_sel)
    elif use_anchor and stride >= 3 and n_free >= 8:
        # Slowly rotating multi-day anchor backbone (8 * dwell_steps >= 480 steps = 4 days at dt=720 s)
        # preserves multi-day convective self-aggregation memory while rotating uniformly across all
        # cohorts so zero ocean/land/sea-ice cells ever suffer permanent surface-flux imprinting.
        dwell_anchor = max(8 * dwell_steps, 480)
        post_steps = steps_seen - warmup_steps
        anchor_cohort = (post_steps // dwell_anchor) % stride
        anchor_all = _filter_unpinned(_coh(anchor_cohort))
        n_anchor = min(int(anchor_all.numel()), max(n_free // 2, 1))
        anchor_sel = anchor_all[:n_anchor]

        rot_offset = 1 + ((post_steps // dwell_steps) % (stride - 1))
        rot_cohort = (anchor_cohort + rot_offset) % stride
        rot_all = _filter_unpinned(_coh(rot_cohort))
        n_rot_keep = min(int(rot_all.numel()), max(n_free - n_anchor - n_ood, 0))
        dyn_sel = torch.cat([anchor_sel, rot_all[:n_rot_keep]], dim=0) if n_rot_keep > 0 else anchor_sel
        base_sel = torch.cat([pin_ids, dyn_sel], dim=0) if (pin_ids is not None and int(dyn_sel.numel()) > 0) else (pin_ids if pin_ids is not None else dyn_sel)
    else:
        active_cohort = ((steps_seen - warmup_steps) // dwell_steps) % stride
        rot_idx = _filter_unpinned(_coh(active_cohort))
        n_rot_keep = min(int(rot_idx.numel()), max(n_free - n_ood, 1 if n_pin == 0 else 0))
        dyn_sel = rot_idx[:n_rot_keep]
        base_sel = torch.cat([pin_ids, dyn_sel], dim=0) if (pin_ids is not None and int(dyn_sel.numel()) > 0) else (pin_ids if pin_ids is not None else dyn_sel)

    n_rem = n_teach - int(base_sel.numel())
    if n_rem > 0:
        if state_ood_score is not None and n_rem >= 2:
            n_unc = (n_rem + 1) // 2
            n_st = n_rem - n_unc
            unc = unc_vec.clone()
            unc[base_sel] = -1.0e9
            _, unc_sel = torch.topk(unc, k=n_unc, largest=True, sorted=False)
            st_sc = state_ood_score.to(device=cohort_id.device, dtype=torch.float32).clone()
            st_sc[base_sel] = -1.0e9
            st_sc[unc_sel] = -1.0e9
            _, st_sel = torch.topk(st_sc, k=n_st, largest=True, sorted=False)
            ood_sel = torch.cat([unc_sel, st_sel], dim=0)
        else:
            unc = unc_vec.clone()
            unc[base_sel] = -1.0e9
            _, ood_sel = torch.topk(unc, k=n_rem, largest=True, sorted=False)
        teacher_idx = torch.cat([base_sel, ood_sel], dim=0)
    else:
        teacher_idx = base_sel

    teach_mask = torch.zeros(n_cells, device=teacher_idx.device, dtype=torch.bool)
    teach_mask[teacher_idx] = True
    n_stud = n_cells - int(teacher_idx.numel())
    if n_stud > 0:
        # Radix sort avoids slow topk(k=n_cells-n_teach) and dynamic-shape torch.nonzero CPU-GPU sync
        _, _ord = torch.sort(teach_mask.to(torch.uint8), stable=False)
        student_idx = _ord[:n_stud]
    else:
        student_idx = torch.empty((0,), device=teacher_idx.device, dtype=torch.int64)
    return teacher_idx, student_idx


def select_teacher_indices(
    state: CRMSelfDistillState,
    *,
    allow_sparse_warmup: bool = False,
    state_ood_score: torch.Tensor | None = None,
    teacher_stride: int = 1,
    dwell_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return `(teacher_idx, student_idx)` or `None` during dense warmup (100% genuine 2D/3D CRM).

    Caches the selected `(teacher_idx, student_idx)` across OOD/DAgger dwell windows (`min(dwell_steps, 6)`)
    so active OOD teachers sample the live on-policy relaxation window (`age = 0..5`) while stratified
    base-cohort slots retain full multi-day 3D convective memory and avoid per-step CPU-GPU sync.
    """
    in_warmup = state.steps_seen < state.warmup_steps
    if in_warmup and not allow_sparse_warmup:
        return None
    if (not in_warmup) and (not allow_sparse_warmup) and state.ema_val_rmse_thm > 1.5:
        return None
    ts_eff = max(int(teacher_stride), 1)
    base_dwell = max(int(dwell_override), 1) if dwell_override is not None else state.dwell_steps
    eff_dwell = base_dwell * ts_eff
    eff_ood_dwell = max(min(eff_dwell, 6 * ts_eff), 1)
    # Gate 50% persistent anchor on base configured dwell_steps (never async stride multiplication
    # or temporary cold-start dwell sweeps).
    use_anchor = (state.dwell_steps >= 48) and (dwell_override is None)
    pin_t = getattr(state, "pinned_teacher_ids", None)
    pin_key = (int(pin_t.data_ptr()), int(pin_t.numel())) if pin_t is not None else None
    if in_warmup:
        dwell_w = max(state.warmup_steps // 4, 1)
        bucket = ("w", state.steps_seen // dwell_w, allow_sparse_warmup, pin_key, use_anchor)
        dwell_for_sel = base_dwell
    else:
        coh_bucket = (state.steps_seen - state.warmup_steps) // eff_dwell
        ood_bucket = (state.steps_seen - state.warmup_steps) // eff_ood_dwell
        bucket = ("s", coh_bucket, ood_bucket, allow_sparse_warmup, pin_key, ts_eff, base_dwell)
        dwell_for_sel = eff_dwell
    cached = getattr(state, "_sel_cache", None)
    if cached is not None and cached[0] == bucket:
        return cached[1]
    members = _get_cohort_members(state.cohort_id, state.stride, state)
    res = _select_hybrid_teacher_indices(
        state.cohort_id, state.last_uncertainty,
        state.n_cells, state.stride, state.steps_seen, state.warmup_steps, dwell_for_sel,
        allow_sparse_warmup=allow_sparse_warmup,
        cohort_members=members,
        pinned_teacher_ids=pin_t,
        state_ood_score=state_ood_score,
        enable_anchor=use_anchor,
    )
    if res is not None:
        n_t_sel = int(res[0].numel())
        n_pin_eff = min(int(pin_t.numel()), n_t_sel) if pin_t is not None else 0
        n_free_eff = max(n_t_sel - n_pin_eff, 0)
        n_ood_sel = max(1, n_free_eff // 6) if (not in_warmup and n_free_eff >= 4) else 0
        state.last_n_base = max(n_t_sel - n_ood_sel, 1)  # type: ignore[attr-defined]
    state._sel_cache = (bucket, res)  # type: ignore[attr-defined]
    return res


_DISTILL_LOSS_W_CACHE: dict[tuple[str, str, int, torch.dtype], torch.Tensor] = {}


def _cached_loss_weights(
    tag: str,
    vals: tuple[float, ...],
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (tag, device.type, resolve_device_index(device), dtype)
    w = _DISTILL_LOSS_W_CACHE.get(key)
    if w is None:
        w = torch.tensor(vals, device=device, dtype=dtype).view(shape)
        _DISTILL_LOSS_W_CACHE[key] = w
    return w


def _compute_distill_loss(
    pred_a: dict[str, torch.Tensor] | None,
    pred_b: dict[str, torch.Tensor] | None,
    tgt_p: torch.Tensor,   # [B, 8, nz]
    tgt_s: torch.Tensor,   # [B, 3]
    exner: torch.Tensor,   # [nz, B]
    dt: float,
    dm: torch.Tensor | None = None,        # [nz, B] layer air mass [kg m^-2] for LWP/IWP path loss
    qn_in: torch.Tensor | None = None,     # [nz, B] pre-surrogate q_n [kg kg^-1] for sharp tendency supervision
    t_in: torch.Tensor | None = None,      # [nz, B] pre-surrogate T [K] for sharp tendency supervision
    qsat_in: torch.Tensor | None = None,   # [nz, B] saturation q_sat [kg kg^-1] for RH-normalized upper-trop loss
    pred_both: dict[str, torch.Tensor] | None = None,
    k_top_crm: int | None = None,
    strat_mask: torch.Tensor | None = None,  # [B] bool/float unbiased spatially stratified mask
    f_ice_logit_both: torch.Tensor | None = None,  # [nz, 2*B] raw phase-fraction logit rp[4] for proper BCE loss
    qi_in: torch.Tensor | None = None,             # [nz, B] pre-step q_i [kg kg^-1] for input-conditioned regime bias
    qp_in: torch.Tensor | None = None,             # [nz, B] pre-step q_p [kg kg^-1] for input-conditioned regime bias
    qc_in: torch.Tensor | None = None,             # [nz, B] pre-step q_c [kg kg^-1] for input-conditioned regime bias
    m_up_logit_both: torch.Tensor | None = None,   # [nz, 2*B] raw plume mass-flux logit rp[1] for smoothness
    f_fall_logit_both: torch.Tensor | None = None,  # [nz, 2*B] raw fallout fraction logit rp[2] for smoothness
    alpha_sub_logit_both: torch.Tensor | None = None,  # [nz, 2*B] raw subgrid condensation logit rp[3] for smoothness
    sed_i_logit_both: torch.Tensor | None = None,  # [nz, 2*B] raw cloud-ice settling logit rp[8] for smoothness
    sed_p_logit_both: torch.Tensor | None = None,  # [nz, 2*B] raw precip settling logit rp[10] + s[0] for smoothness
    plume_mask: torch.Tensor | None = None,        # [B] bool/float mask for valid >=11-ch Teacher plume targets
    f_out_u_logit_both: torch.Tensor | None = None,  # [nz, 2*B] raw plume fallout logit rp[9] for smoothness
    net_evap_mask: torch.Tensor | None = None,     # [B] bool/float mask for valid 12-ch layer-net precip targets
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly proper MSE conditional-mean loss across both epistemic heads (no log1p/Huber Jensen bias)."""
    if pred_both is None:
        assert pred_a is not None and pred_b is not None
        pb = {
            k: (torch.cat([pred_a[k], pred_b[k]], dim=1) if pred_a[k].ndim == 2 else torch.cat([pred_a[k], pred_b[k]], dim=0))
            for k in pred_a
        }
    else:
        pb = pred_both

    nz_full = int(exner.shape[0])
    kl = nz_full if k_top_crm is None else max(1, min(int(k_top_crm), nz_full))
    if kl < nz_full:
        tp = tgt_p[:, :, :kl].permute(1, 2, 0).contiguous()
        ex_loc = exner[:kl]
        pb_loc = {k: (v[:kl] if v.ndim == 2 else v) for k, v in pb.items()}
        dm_loc = dm[:kl] if dm is not None else None
        qn_in_loc = qn_in[:kl] if qn_in is not None else None
        t_in_loc = t_in[:kl] if t_in is not None else None
        qsat_in_loc = qsat_in[:kl] if qsat_in is not None else None
        f_ice_logit_loc = f_ice_logit_both[:kl] if f_ice_logit_both is not None else None
        qi_in_loc = qi_in[:kl] if qi_in is not None else None
        qp_in_loc = qp_in[:kl] if qp_in is not None else None
        qc_in_loc = qc_in[:kl] if qc_in is not None else None
        m_up_logit_loc = m_up_logit_both[:kl] if m_up_logit_both is not None else None
        f_fall_logit_loc = f_fall_logit_both[:kl] if f_fall_logit_both is not None else None
        alpha_sub_logit_loc = alpha_sub_logit_both[:kl] if alpha_sub_logit_both is not None else None
        sed_i_logit_loc = sed_i_logit_both[:kl] if sed_i_logit_both is not None else None
        sed_p_logit_loc = sed_p_logit_both[:kl] if sed_p_logit_both is not None else None
        f_out_u_logit_loc = f_out_u_logit_both[:kl] if f_out_u_logit_both is not None else None
    else:
        tp = tgt_p.permute(1, 2, 0).contiguous()  # [8 or 11, nz, B]
        ex_loc = exner
        pb_loc = pb
        dm_loc = dm
        qn_in_loc = qn_in
        t_in_loc = t_in
        qsat_in_loc = qsat_in
        f_ice_logit_loc = f_ice_logit_both
        qi_in_loc = qi_in
        qp_in_loc = qp_in
        qc_in_loc = qc_in
        m_up_logit_loc = m_up_logit_both
        f_fall_logit_loc = f_fall_logit_both
        alpha_sub_logit_loc = alpha_sub_logit_both
        sed_i_logit_loc = sed_i_logit_both
        sed_p_logit_loc = sed_p_logit_both
        f_out_u_logit_loc = f_out_u_logit_both

    qv_tgt = torch.clamp(tp[1] - tp[3] - tp[4], min=0.0)
    t_tgt = (tp[0] * ex_loc) / (1.0 + C.RV_OVER_RD * qv_tgt)
    prof_t = torch.stack(
        [t_tgt, tp[1] * 1.0e3, tp[2] * 2.0e3, tp[3] * 5.0e3, tp[4] * 5.0e3, tp[5] * 0.2, tp[6] * 0.2, tp[7] * 5.0],
        dim=0,
    )
    prof_t2 = torch.cat([prof_t, prof_t], dim=2)
    ex2 = torch.cat([ex_loc, ex_loc], dim=1)
    qv_p2 = pb_loc["q_v"]
    qn_p2 = pb_loc["q_n"]
    qn_t2 = torch.cat([tp[1], tp[1]], dim=1)
    t_p2 = (pb_loc["theta_m"] * ex2) / (1.0 + C.RV_OVER_RD * qv_p2)
    t_t2 = torch.cat([t_tgt, t_tgt], dim=1)
    prof_p2 = torch.stack(
        [t_p2, qn_p2 * 1.0e3, pb_loc["q_p"] * 2.0e3, pb_loc["q_c"] * 5.0e3, pb_loc["q_i"] * 5.0e3, pb_loc["u"] * 0.2, pb_loc["v"] * 0.2, pb_loc["f_cld"] * 5.0],
        dim=0,
    )
    b_h = int(t_tgt.shape[1])
    if strat_mask is not None:
        w_s1 = strat_mask.to(device=tp.device, dtype=tp.dtype)
        w_sum1 = w_s1.sum()
        use_w1 = w_sum1 >= 1.0
        inv_w1 = 1.0 / torch.clamp(w_sum1, min=1.0)
        w_s = torch.cat([w_s1, w_s1], dim=0)
        # Weight OOD active-learning slots in pointwise MSE without swamping stratified clouds
        # while keeping global mean-bias terms (`_smean_*`) strictly on stratified samples (OSSP Invariant 1).
        w_pt = 0.70 + 0.30 * w_s
        inv_wpt = 1.0 / torch.clamp(w_pt.sum(), min=1.0)
        # Per-head mean-squared-bias helpers prevent head_a and head_b from anti-correlating.
        def _smean_1d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            va, vb = v[:b_h], v[b_h:]
            ma = torch.where(use_w1, (va * w_s1).sum() * inv_w1, va.mean())
            mb = torch.where(use_w1, (vb * w_s1).sum() * inv_w1, vb.mean())
            return 0.5 * ((ma * scale).square() + (mb * scale).square())
        def _smean_2d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            va, vb = v[:, :b_h], v[:, b_h:]
            w_row = w_s1.unsqueeze(0)
            ma = torch.where(use_w1, (va * w_row).sum(dim=1) * inv_w1, va.mean(dim=1))
            mb = torch.where(use_w1, (vb * w_row).sum(dim=1) * inv_w1, vb.mean(dim=1))
            return 0.5 * ((ma * scale).square() + (mb * scale).square())
        def _ptmean_1d(v: torch.Tensor) -> torch.Tensor:
            return (v * w_pt).sum() * inv_wpt
        def _ptmean_2d(v: torch.Tensor) -> torch.Tensor:
            return (v * w_pt.unsqueeze(0)).sum(dim=1).mean() * inv_wpt
        def _ptmean_3d(v: torch.Tensor) -> torch.Tensor:
            return (v * w_pt.view(1, 1, -1)).sum(dim=(1, 2)) * (inv_wpt / float(max(int(v.shape[1]), 1)))
    else:
        def _smean_1d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            return 0.5 * ((v[:b_h].mean() * scale).square() + (v[b_h:].mean() * scale).square())
        def _smean_2d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            return 0.5 * ((v[:, :b_h].mean(dim=1) * scale).square() + (v[:, b_h:].mean(dim=1) * scale).square())
        def _ptmean_1d(v: torch.Tensor) -> torch.Tensor:
            return v.mean()
        def _ptmean_2d(v: torch.Tensor) -> torch.Tensor:
            return v.mean()
        def _ptmean_3d(v: torch.Tensor) -> torch.Tensor:
            return v.mean(dim=(1, 2))

    w_prof = _cached_loss_weights(
        "crm_prof", (2.0, 2.5, 0.8, 1.5, 1.5, 2.0, 2.0, 1.8), (8, 1, 1), tp.device, tp.dtype
    )
    l_prof = (_ptmean_3d((prof_p2 - prof_t2).square()) * w_prof.view(8)).sum()

    nz_loc = int(t_tgt.shape[0])
    pbl_vals = tuple(3.0 if k < 6 else 1.0 for k in range(nz_loc))
    w_pbl = _cached_loss_weights(f"crm_pbl_{nz_loc}", pbl_vals, (nz_loc, 1), tp.device, tp.dtype)
    l_t_pbl = _ptmean_2d(w_pbl * (t_p2 - t_t2).square())
    z_sc = torch.zeros((), device=t_p2.device, dtype=t_p2.dtype)
    u_t2 = torch.cat([tp[5], tp[5]], dim=1)
    v_t2 = torch.cat([tp[6], tp[6]], dim=1)
    l_uv_pbl = _ptmean_2d(w_pbl * ((pb_loc["u"] - u_t2).square() + (pb_loc["v"] - v_t2).square()) * 0.04)
    l_uv_grad = (
        _ptmean_2d(
            (
                ((pb_loc["u"][1:] - pb_loc["u"][:-1]) - (u_t2[1:] - u_t2[:-1])).square()
                + ((pb_loc["v"][1:] - pb_loc["v"][:-1]) - (v_t2[1:] - v_t2[:-1])).square()
            ) * 0.16
        )
        if nz_loc >= 2
        else z_sc
    )
    l_uv_mean = (
        _smean_2d_sq(pb_loc["u"] - u_t2, 0.2).mean()
        + _smean_2d_sq(pb_loc["v"] - v_t2, 0.2).mean()
    ) * 4.0
    l_t_grad = _ptmean_2d(((t_p2[1:] - t_p2[:-1]) - (t_t2[1:] - t_t2[:-1])).square()) if nz_loc >= 2 else z_sc
    l_q_grad = (
        1.0 * _ptmean_2d((((qn_p2[1:] - qn_p2[:-1]) - (qn_t2[1:] - qn_t2[:-1])) * 1.0e3).square())
        + 1.5 * _ptmean_2d(((pb_loc["q_c"][1:] - pb_loc["q_c"][:-1]) * 5.0e3 - (prof_t2[3, 1:] - prof_t2[3, :-1])).square())
        + 1.5 * _ptmean_2d(((pb_loc["q_i"][1:] - pb_loc["q_i"][:-1]) * 5.0e3 - (prof_t2[4, 1:] - prof_t2[4, :-1])).square())
        + 1.5 * _ptmean_2d(((pb_loc["f_cld"][1:] - pb_loc["f_cld"][:-1]) * 5.0 - (prof_t2[7, 1:] - prof_t2[7, :-1])).square())
    ) if nz_loc >= 2 else z_sc

    scal_t = torch.stack(
        [
            torch.clamp(tgt_s[:, 0] * 86400.0, min=0.0) * 0.25,
            torch.clamp(tgt_s[:, 1] * 86400.0, min=0.0) * 0.25,
            tgt_s[:, 2],
        ],
        dim=0,
    )
    scal_t2 = torch.cat([scal_t, scal_t], dim=1)
    scal_p2 = torch.stack(
        [
            torch.clamp(pb_loc["precip_rain"] * 86400.0, min=0.0) * 0.25,
            torch.clamp(pb_loc["precip_snow"] * 86400.0, min=0.0) * 0.25,
            pb_loc["f_prec"],
        ],
        dim=0,
    )
    w_scal = _cached_loss_weights("crm_scal", (1.2, 1.2, 0.8), (3, 1), tp.device, tp.dtype)
    l_scal = (
        w_scal[0, 0] * _ptmean_1d((scal_p2[0] - scal_t2[0]).square())
        + w_scal[1, 0] * _ptmean_1d((scal_p2[1] - scal_t2[1]).square())
        + w_scal[2, 0] * _ptmean_1d((scal_p2[2] - scal_t2[2]).square())
    )
    loss = l_prof + l_scal + 2.0 * l_t_pbl + 1.2 * l_t_grad + l_q_grad + 1.5 * l_uv_pbl + 1.5 * l_uv_grad + l_uv_mean

    p_tot_t_mmd = torch.clamp((tgt_s[:, 0] + tgt_s[:, 1]) * 86400.0, min=0.0)
    p_tot_t2 = torch.cat([p_tot_t_mmd, p_tot_t_mmd], dim=0)
    p_tot_p2 = torch.clamp((pb_loc["precip_rain"] + pb_loc["precip_snow"]) * 86400.0, min=0.0)

    l_p_mean = _smean_1d_sq(p_tot_p2 - p_tot_t2, 0.5) * 24.0
    loss = loss + 1.20 * _ptmean_1d(((p_tot_p2 - p_tot_t2) * 0.1).square()) + l_p_mean

    f_cld_t2 = torch.cat([tp[7], tp[7]], dim=1)
    l_t_mean = _smean_2d_sq(t_p2 - t_t2).mean() * 6.0
    l_qn_mean = _smean_2d_sq(qn_p2 - qn_t2, 1.0e3).mean() * 6.0
    l_fcld_mean = _smean_2d_sq(pb_loc["f_cld"] - f_cld_t2, 5.0).mean() * 4.0
    # Physical ISCCP/CALIPSO pressure bands (p >= 680 hPa low, 440-680 hPa mid, < 440 hPa high)
    p_band2 = C.P_REF * torch.pow(torch.clamp(ex2, min=0.005), 3.5)
    m_lo_p = (p_band2 >= 68000.0).to(tp.dtype)
    m_md_p = ((p_band2 >= 44000.0) & (p_band2 < 68000.0)).to(tp.dtype)
    m_hi_p = (p_band2 < 44000.0).to(tp.dtype)
    p_sub_bands = (
        (p_band2 >= 90000.0).to(tp.dtype),
        ((p_band2 >= 80000.0) & (p_band2 < 90000.0)).to(tp.dtype),
        ((p_band2 >= 68000.0) & (p_band2 < 80000.0)).to(tp.dtype),
        ((p_band2 >= 56000.0) & (p_band2 < 68000.0)).to(tp.dtype),
        ((p_band2 >= 44000.0) & (p_band2 < 56000.0)).to(tp.dtype),
        (p_band2 < 44000.0).to(tp.dtype),
    )
    l_fcld_band = 3.5 * (
        _smean_1d_sq(
            ((pb_loc["f_cld"] - f_cld_t2) * m_lo_p).sum(dim=0) / torch.clamp(m_lo_p.sum(dim=0), min=1.0), 5.0
        )
        + _smean_1d_sq(
            ((pb_loc["f_cld"] - f_cld_t2) * m_md_p).sum(dim=0) / torch.clamp(m_md_p.sum(dim=0), min=1.0), 5.0
        )
        + _smean_1d_sq(
            ((pb_loc["f_cld"] - f_cld_t2) * m_hi_p).sum(dim=0) / torch.clamp(m_hi_p.sum(dim=0), min=1.0), 5.0
        )
    )
    loss = loss + l_t_mean + l_qn_mean + l_fcld_mean + l_fcld_band

    if qn_in_loc is not None:
        qn_in2 = torch.cat([qn_in_loc, qn_in_loc], dim=1)
        l_dqn = _ptmean_2d(((qn_p2 - qn_t2) * 1.0e3).square())
        loss = loss + 3.0 * l_dqn
    if t_in_loc is not None:
        t_in2 = torch.cat([t_in_loc, t_in_loc], dim=1)
        l_dt = _ptmean_2d((t_p2 - t_t2).square())
        loss = loss + 2.0 * l_dt
    rh_err_ttl: torch.Tensor | None = None
    if qsat_in_loc is not None:
        qsat2 = torch.clamp(torch.cat([qsat_in_loc, qsat_in_loc], dim=1), min=1.0e-5)
        s_conv2 = torch.clamp((ex2 - 0.50) / 0.14, min=0.0, max=1.0).square()
        rh_err = (qn_p2 - qn_t2) / qsat2
        l_rh = _ptmean_2d(s_conv2 * rh_err.square())
        l_rh_mean = _smean_2d_sq(s_conv2 * rh_err).mean() * 20.0
        # Full-depth (including TTL 12-19 km, no exner=0.50 cutoff) RH-normalized moisture supervision
        qsat2_ttl = torch.clamp(torch.cat([qsat_in_loc, qsat_in_loc], dim=1), min=2.0e-5)
        rh_err_ttl = (qn_p2 - qn_t2) / qsat2_ttl
        l_rh_ttl = _ptmean_2d(rh_err_ttl.square())
        l_rh_ttl_mean = (
            0.10 * _smean_2d_sq(rh_err_ttl, 1.0 / 0.005).sum()
            + 4.0 * _smean_1d_sq(
                (rh_err_ttl * m_hi_p).sum(dim=0) / torch.clamp(m_hi_p.sum(dim=0), min=1.0), 1.0 / 0.005
            )
        )
        loss = loss + 6.0 * l_rh + l_rh_mean + 0.8 * l_rh_ttl + l_rh_ttl_mean

    if dm_loc is not None:
        dm2 = torch.cat([dm_loc, dm_loc], dim=1)
        lwp_lin_t = torch.clamp((dm_loc * tp[3]).sum(dim=0) * 1.0e3, min=0.0)
        iwp_lin_t = torch.clamp((dm_loc * tp[4]).sum(dim=0) * 1.0e3, min=0.0)
        rwp_lin_t = torch.clamp((dm_loc * tp[2]).sum(dim=0) * 1.0e3, min=0.0)
        lwp_lin_t2 = torch.cat([lwp_lin_t, lwp_lin_t], dim=0)
        iwp_lin_t2 = torch.cat([iwp_lin_t, iwp_lin_t], dim=0)
        rwp_lin_t2 = torch.cat([rwp_lin_t, rwp_lin_t], dim=0)
        lwp_lin_p2 = torch.clamp((dm2 * pb_loc["q_c"]).sum(dim=0) * 1.0e3, min=0.0)
        iwp_lin_p2 = torch.clamp((dm2 * pb_loc["q_i"]).sum(dim=0) * 1.0e3, min=0.0)
        rwp_lin_p2 = torch.clamp((dm2 * pb_loc["q_p"]).sum(dim=0) * 1.0e3, min=0.0)
        l_path_lin = (
            _ptmean_1d(((lwp_lin_p2 - lwp_lin_t2) / 30.0).square())
            + _ptmean_1d(((iwp_lin_p2 - iwp_lin_t2) / 20.0).square())
        )
        l_rwp_lin = (
            _ptmean_1d(((rwp_lin_p2 - rwp_lin_t2) / 100.0).square())
            + 6.0 * _smean_1d_sq(rwp_lin_p2 - rwp_lin_t2, 1.0 / 12.0)
        )
        l_lwp_mean = _smean_1d_sq(lwp_lin_p2 - lwp_lin_t2, 1.0 / 8.0) * 6.0
        l_iwp_mean = _smean_1d_sq(iwp_lin_p2 - iwp_lin_t2, 1.0 / 6.0) * 6.0
        qc_t2_lev = torch.cat([tp[3], tp[3]], dim=1)
        qi_t2_lev = torch.cat([tp[4], tp[4]], dim=1)
        # Pointwise mass-integrated per-layer water and ice losses (g/m^2) across all active CRM layers
        l_dqn_mass = _ptmean_2d(((dm2 * (qn_p2 - qn_t2) * 1.0e3) / 15.0).square())
        l_dqi_mass = _ptmean_2d(((dm2 * (pb_loc["q_i"] - qi_t2_lev) * 1.0e3) / 4.0).square())
        l_qc_lev_mean = _smean_2d_sq(dm2 * (pb_loc["q_c"] - qc_t2_lev), 1.0e3 / 2.5).sum() * 0.15
        l_qi_lev_mean = _smean_2d_sq(dm2 * (pb_loc["q_i"] - qi_t2_lev), 1.0e3 / 1.5).sum() * 0.15
        l_lwp_band = 1.5 * (
            _smean_1d_sq((dm2 * m_lo_p * (pb_loc["q_c"] - qc_t2_lev)).sum(dim=0), 1.0e3 / 6.0)
            + _smean_1d_sq((dm2 * m_md_p * (pb_loc["q_c"] - qc_t2_lev)).sum(dim=0), 1.0e3 / 6.0)
            + _smean_1d_sq((dm2 * m_hi_p * (pb_loc["q_c"] - qc_t2_lev)).sum(dim=0), 1.0e3 / 3.0)
        )
        l_iwp_band = 1.5 * (
            _smean_1d_sq((dm2 * m_lo_p * (pb_loc["q_i"] - qi_t2_lev)).sum(dim=0), 1.0e3 / 5.0)
            + _smean_1d_sq((dm2 * m_md_p * (pb_loc["q_i"] - qi_t2_lev)).sum(dim=0), 1.0e3 / 5.0)
            + _smean_1d_sq((dm2 * m_hi_p * (pb_loc["q_i"] - qi_t2_lev)).sum(dim=0), 1.0e3 / 5.0)
        )
        # Mass-integrated per-level and 4-band zero-sum vertical dQn redistribution bias
        # (orthogonal to column integral / l_p_mean) plus band dT bias suppresses moisture pumping.
        dm_col2_q = torch.clamp(dm2.sum(dim=0, keepdim=True), min=1.0)
        dqn_m2_raw = dm2 * (qn_p2 - qn_t2) * 1.0e3
        dqn_m2 = dqn_m2_raw - (dm2 / dm_col2_q) * dqn_m2_raw.sum(dim=0, keepdim=True)
        l_dqn_lev = _smean_2d_sq(dqn_m2, 1.0).sum() * 0.06
        if nz_loc >= 4:
            q0 = max(nz_loc // 7, 1)
            q1 = max((3 * nz_loc) // 10, q0 + 1)
            q2 = min(max(nz_loc // 2, q1 + 1), nz_loc - 1)
            qn_bands = (slice(0, q0), slice(q0, q1), slice(q1, q2), slice(q2, nz_loc))
            l_dqn_band = 1.0 * sum(
                _smean_1d_sq(dqn_m2[sl].sum(dim=0), 1.0 / 4.0) for sl in qn_bands
            )
            dt_m2 = dm2 * (t_p2 - t_t2)
            l_dt_band = 0.5 * sum(
                _smean_1d_sq(
                    dt_m2[sl].sum(dim=0),
                    1.0 / (torch.clamp(dm_loc[sl].sum(dim=0).mean(), min=1.0) * 0.02),
                )
                for sl in qn_bands
            )
        else:
            l_dqn_band = z_sc
            l_dt_band = z_sc
        loss = (
            loss + 1.5 * l_path_lin + 0.5 * l_rwp_lin + l_lwp_mean + l_iwp_mean
            + 1.0 * l_dqn_mass + 1.0 * l_dqi_mass
            + l_qc_lev_mean + l_qi_lev_mean + l_lwp_band + l_iwp_band
            + l_dqn_lev + l_dqn_band + l_dt_band
        )
        if t_in_loc is not None:
            t_in2_c = torch.cat([t_in_loc, t_in_loc], dim=1)
            dm_col2 = torch.clamp(dm2.sum(dim=0), min=1.0)
            cdT_t = ((dm2 * (t_t2 - t_in2_c)).sum(dim=0) / dm_col2) * (86400.0 / dt)
            cdT_p = ((dm2 * (t_p2 - t_in2_c)).sum(dim=0) / dm_col2) * (86400.0 / dt)
            loss = loss + 0.5 * _ptmean_1d((cdT_p - cdT_t).square()) + 0.8 * _smean_1d_sq(cdT_p - cdT_t)

    # Strictly proper mixed-phase ice-fraction BCE loss + per-temperature-bin mean bias
    # (prevents vanishing q_cld^2 * f_ice * (1 - f_ice) gradients in thin supercooled clouds)
    if f_ice_logit_loc is not None:
        dm_ph = torch.cat([dm_loc, dm_loc], dim=1) if dm_loc is not None else torch.ones_like(f_ice_logit_loc)
        qc_t2_ph = torch.cat([tp[3], tp[3]], dim=1)
        qi_t2_ph = torch.cat([tp[4], tp[4]], dim=1)
        qcld_t2 = qc_t2_ph + qi_t2_ph
        m_mp = (qcld_t2 > 1.0e-7) & (t_t2 > C.T_ICE_ALL) & (t_t2 < C.T_FREEZE)
        fi_tgt = torch.where(m_mp, qi_t2_ph / torch.clamp(qcld_t2, min=1.0e-12), torch.zeros_like(qcld_t2))
        w_mp_base = torch.where(m_mp, dm_ph * qcld_t2, torch.zeros_like(qcld_t2))
        if strat_mask is not None:
            w_mp_pt = w_mp_base * w_pt.unsqueeze(0)
            w_mp_s1_a = w_mp_base[:, :b_h] * w_s1.unsqueeze(0)
            w_mp_s1_b = w_mp_base[:, b_h:] * w_s1.unsqueeze(0)
        else:
            w_mp_pt = w_mp_base
            w_mp_s1_a = w_mp_base[:, :b_h]
            w_mp_s1_b = w_mp_base[:, b_h:]
        bce_mp = F.binary_cross_entropy_with_logits(f_ice_logit_loc, fi_tgt, reduction="none")
        w_mp_sum = w_mp_pt.sum()
        has_mp = (w_mp_sum > 1.0e-10).to(tp.dtype)
        l_phase_bce = has_mp * ((w_mp_pt * bce_mp).sum() / torch.clamp(w_mp_sum, min=1.0e-10))

        fi_pred = torch.sigmoid(f_ice_logit_loc)
        fi_err_a = fi_pred[:, :b_h] - fi_tgt[:, :b_h]
        fi_err_b = fi_pred[:, b_h:] - fi_tgt[:, b_h:]
        t_a = t_t2[:, :b_h]
        t_b = t_t2[:, b_h:]
        l_phase_bin = z_sc
        for lo_c, hi_c in ((-10.0, 0.0), (-20.0, -10.0), (-30.0, -20.0), (-40.0, -30.0)):
            mb_a = ((t_a >= C.T_FREEZE + lo_c) & (t_a < C.T_FREEZE + hi_c)).to(tp.dtype)
            mb_b = ((t_b >= C.T_FREEZE + lo_c) & (t_b < C.T_FREEZE + hi_c)).to(tp.dtype)
            wa_bin = w_mp_s1_a * mb_a
            wb_bin = w_mp_s1_b * mb_b
            sa_bin = wa_bin.sum()
            sb_bin = wb_bin.sum()
            ba_err = ((wa_bin * fi_err_a).sum() / torch.clamp(sa_bin, min=1.0e-10)) * (sa_bin > 1.0e-10).to(tp.dtype)
            bb_err = ((wb_bin * fi_err_b).sum() / torch.clamp(sb_bin, min=1.0e-10)) * (sb_bin > 1.0e-10).to(tp.dtype)
            l_phase_bin = l_phase_bin + 0.5 * (ba_err.square() + bb_err.square())
        loss = loss + 2.5 * l_phase_bce + 4.0 * l_phase_bin

    # Input-conditioned regime mean-bias losses (strictly conditioned on pre-step ctx_p, never targets)
    if dm_loc is not None and (qi_in_loc is not None or qp_in_loc is not None or qc_in_loc is not None):
        dm2_reg = torch.cat([dm_loc, dm_loc], dim=1)
        def _reg_bias_1d_sq(v: torch.Tensor, mask_b: torch.Tensor, scale: float, *, allow_dagger_hi: bool = False) -> torch.Tensor:
            va, vb = v[:b_h], v[b_h:]
            if strat_mask is not None:
                w_base = torch.ones_like(w_s1) if allow_dagger_hi else w_s1
                w_r = w_base * mask_b
            else:
                w_r = mask_b
            w_sum = w_r.sum()
            has_r = (w_sum >= 1.0).to(v.dtype)
            inv_w = 1.0 / torch.clamp(w_sum, min=1.0)
            ma = (va * w_r).sum() * inv_w
            mb = (vb * w_r).sum() * inv_w
            return has_r * 0.5 * ((ma * scale).square() + (mb * scale).square())
        def _reg_bias_2d_sq(v: torch.Tensor, mask_b: torch.Tensor, scale: float, *, allow_dagger_hi: bool = False) -> torch.Tensor:
            va, vb = v[:, :b_h], v[:, b_h:]
            if strat_mask is not None:
                w_base = torch.ones_like(w_s1) if allow_dagger_hi else w_s1
                w_r = w_base * mask_b
            else:
                w_r = mask_b
            w_sum = w_r.sum()
            has_r = (w_sum >= 1.0).to(v.dtype)
            inv_w = 1.0 / torch.clamp(w_sum, min=1.0)
            w_row = w_r.unsqueeze(0)
            ma = (va * w_row).sum(dim=1) * inv_w
            mb = (vb * w_row).sum(dim=1) * inv_w
            return has_r * 0.5 * ((ma * scale).square() + (mb * scale).square())
        p_diff_reg = p_tot_p2 - p_tot_t2
        iwp_in_b: torch.Tensor | None = None
        lwp_in_b: torch.Tensor | None = None
        lwp_diff_reg: torch.Tensor | None = None
        rwp_diff_reg: torch.Tensor | None = None
        if qi_in_loc is not None:
            iwp_in_b = torch.clamp((dm_loc * qi_in_loc).sum(dim=0) * 1.0e3, min=0.0)
            m_i_lo = (iwp_in_b < 10.0).to(tp.dtype)
            m_i_md = ((iwp_in_b >= 10.0) & (iwp_in_b < 100.0)).to(tp.dtype)
            m_i_hi = (iwp_in_b >= 100.0).to(tp.dtype)
            qi_t2_reg = torch.cat([tp[4], tp[4]], dim=1)
            iwp_diff_reg = torch.clamp((dm2_reg * pb_loc["q_i"]).sum(dim=0) * 1.0e3, min=0.0) - torch.clamp(
                (dm2_reg * qi_t2_reg).sum(dim=0) * 1.0e3, min=0.0
            )
            loss = loss + 2.0 * (
                _reg_bias_1d_sq(iwp_diff_reg, m_i_lo, 1.0 / 5.0)
                + _reg_bias_1d_sq(iwp_diff_reg, m_i_md, 1.0 / 8.0)
                + _reg_bias_1d_sq(iwp_diff_reg, m_i_hi, 1.0 / 10.0, allow_dagger_hi=True)
                + _reg_bias_1d_sq(p_diff_reg, m_i_lo, 1.0 / 0.4)
                + _reg_bias_1d_sq(p_diff_reg, m_i_md, 1.0 / 0.8)
                + _reg_bias_1d_sq(p_diff_reg, m_i_hi, 1.0 / 1.0, allow_dagger_hi=True)
            ) + 0.15 * _reg_bias_2d_sq(dm2_reg * (pb_loc["q_i"] - qi_t2_reg), m_i_hi, 1.0e3 / 4.0, allow_dagger_hi=True).sum()
        if qp_in_loc is not None:
            rwp_in_b = torch.clamp((dm_loc * qp_in_loc).sum(dim=0) * 1.0e3, min=0.0)
            m_r_lo = (rwp_in_b < 20.0).to(tp.dtype)
            m_r_hi = (rwp_in_b >= 20.0).to(tp.dtype)
            qp_t2_reg = torch.cat([tp[2], tp[2]], dim=1)
            rwp_diff_reg = torch.clamp((dm2_reg * pb_loc["q_p"]).sum(dim=0) * 1.0e3, min=0.0) - torch.clamp(
                (dm2_reg * qp_t2_reg).sum(dim=0) * 1.0e3, min=0.0
            )
            l_r_reg = 1.5 * (
                _reg_bias_1d_sq(p_diff_reg, m_r_lo, 1.0 / 0.4)
                + _reg_bias_1d_sq(p_diff_reg, m_r_hi, 1.0 / 1.2, allow_dagger_hi=True)
                + _reg_bias_1d_sq(rwp_diff_reg, m_r_lo, 1.0 / 10.0)
                + _reg_bias_1d_sq(rwp_diff_reg, m_r_hi, 1.0 / 20.0, allow_dagger_hi=True)
            ) + 0.15 * _reg_bias_2d_sq(dm2_reg * (pb_loc["q_p"] - qp_t2_reg), m_r_hi, 1.0e3 / 6.0, allow_dagger_hi=True).sum()
            if rh_err_ttl is not None:
                l_r_reg = l_r_reg + 0.10 * _reg_bias_2d_sq(rh_err_ttl, m_r_hi, 1.0 / 0.02, allow_dagger_hi=True).sum()
            loss = loss + l_r_reg

        if qc_in_loc is not None:
            lwp_in_b = torch.clamp((dm_loc * qc_in_loc).sum(dim=0) * 1.0e3, min=0.0)
            m_l_lo = (lwp_in_b < 10.0).to(tp.dtype)
            m_l_md = ((lwp_in_b >= 10.0) & (lwp_in_b < 100.0)).to(tp.dtype)
            m_l_hi = (lwp_in_b >= 100.0).to(tp.dtype)
            qc_t2_reg = torch.cat([tp[3], tp[3]], dim=1)
            lwp_diff_reg = torch.clamp((dm2_reg * pb_loc["q_c"]).sum(dim=0) * 1.0e3, min=0.0) - torch.clamp(
                (dm2_reg * qc_t2_reg).sum(dim=0) * 1.0e3, min=0.0
            )
            k_pbl = min(10, nz_loc)
            dm_pbl2 = torch.clamp(dm2_reg[:k_pbl].sum(dim=0), min=1.0)
            pbl_dt_reg = (dm2_reg[:k_pbl] * (t_p2[:k_pbl] - t_t2[:k_pbl])).sum(dim=0) / dm_pbl2
            loss = loss + 1.5 * (
                _reg_bias_1d_sq(lwp_diff_reg, m_l_lo, 1.0 / 3.0)
                + _reg_bias_1d_sq(lwp_diff_reg, m_l_md, 1.0 / 8.0)
                + _reg_bias_1d_sq(lwp_diff_reg, m_l_hi, 1.0 / 15.0, allow_dagger_hi=True)
                + _reg_bias_1d_sq(pbl_dt_reg, m_l_lo, 1.0 / 0.015)
                + _reg_bias_1d_sq(pbl_dt_reg, m_l_md, 1.0 / 0.025)
            ) + 0.15 * _reg_bias_2d_sq(dm2_reg * (pb_loc["q_c"] - qc_t2_reg), m_l_hi, 1.0e3 / 5.0, allow_dagger_hi=True).sum() + 0.10 * _reg_bias_2d_sq(dqn_m2, m_l_lo, 1.0).sum()

        if lwp_in_b is not None and iwp_in_b is not None and lwp_diff_reg is not None:
            m_lowcld = ((lwp_in_b >= 10.0) & (iwp_in_b < 10.0)).to(tp.dtype)
            l_lowcld = (
                _reg_bias_1d_sq(p_diff_reg, m_lowcld, 1.0 / 0.4)
                + _reg_bias_1d_sq(lwp_diff_reg, m_lowcld, 1.0 / 6.0)
                + _reg_bias_1d_sq(
                    ((pb_loc["f_cld"] - f_cld_t2) * m_lo_p).sum(dim=0) / torch.clamp(m_lo_p.sum(dim=0), min=1.0),
                    m_lowcld,
                    5.0,
                )
            )
            if rwp_diff_reg is not None:
                l_lowcld = l_lowcld + _reg_bias_1d_sq(rwp_diff_reg, m_lowcld, 1.0 / 6.0)
            loss = loss + 2.0 * l_lowcld + 0.10 * _reg_bias_2d_sq(dqn_m2, m_lowcld, 1.0).sum()

    # Option A (CRM v81; Siebesma & Cuijpers, 1995): direct supervision of buoyant-updraft
    # precipitation production (rp[9]), layer-cloud fallout (rp[2]), and updraft mass flux (rp[1]).
    if (
        int(tp.shape[0]) >= 11
        and "q_out_plume" in pb_loc
        and "q_out_strat" in pb_loc
        and "m_up" in pb_loc
        and dm_loc is not None
        and nz_loc >= 2
    ):
        w_pl1 = (
            plume_mask.to(device=tp.device, dtype=tp.dtype)
            if plume_mask is not None
            else torch.ones((b_h,), device=tp.device, dtype=tp.dtype)
        )
        w_pl2 = torch.cat([w_pl1, w_pl1], dim=0)
        w_pl_pt = (w_pt * w_pl2) if strat_mask is not None else w_pl2
        has_pl_any = w_pl_pt.sum() >= 1.0
        inv_wpl_pt = 1.0 / torch.clamp(w_pl_pt.sum(), min=1.0)
        w_pl_s1 = (w_s1 * w_pl1) if strat_mask is not None else w_pl1
        has_pl_s1 = w_pl_s1.sum() >= 1.0
        inv_wpl_s1 = 1.0 / torch.clamp(w_pl_s1.sum(), min=1.0)

        def _pl_ptmean_1d(v: torch.Tensor) -> torch.Tensor:
            return torch.where(has_pl_any, (v * w_pl_pt).sum() * inv_wpl_pt, z_sc)

        def _pl_ptmean_2d(v: torch.Tensor) -> torch.Tensor:
            return torch.where(has_pl_any, (v * w_pl_pt.unsqueeze(0)).sum(dim=1).mean() * inv_wpl_pt, z_sc)

        def _pl_smean_1d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            va, vb = v[:b_h], v[b_h:]
            ma = (va * w_pl_s1).sum() * inv_wpl_s1
            mb = (vb * w_pl_s1).sum() * inv_wpl_s1
            return torch.where(has_pl_s1, 0.5 * ((ma * scale).square() + (mb * scale).square()), z_sc)

        def _pl_smean_2d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            va, vb = v[:, :b_h], v[:, b_h:]
            w_row = w_pl_s1.unsqueeze(0)
            ma = (va * w_row).sum(dim=1) * inv_wpl_s1
            mb = (vb * w_row).sum(dim=1) * inv_wpl_s1
            return torch.where(has_pl_s1, 0.5 * ((ma * scale).square() + (mb * scale).square()), torch.zeros_like(ma))

        q_pl_t = torch.clamp(tp[8], min=0.0)
        q_tot_t = torch.maximum(torch.clamp(tp[9], min=0.0), q_pl_t)
        q_st_t = torch.clamp(q_tot_t - q_pl_t, min=0.0)
        q_pl_t2 = torch.cat([q_pl_t, q_pl_t], dim=1)
        q_st_t2 = torch.cat([q_st_t, q_st_t], dim=1)
        q_pl_p2 = pb_loc["q_out_plume"]
        q_st_p2 = pb_loc["q_out_strat"]
        dm2_pl = torch.cat([dm_loc, dm_loc], dim=1)
        mmd_fac_pl = 86400.0 / max(float(dt), 1.0)
        nz_scale = float(nz_loc) / 44.0
        r_pl_p2 = dm2_pl * q_pl_p2 * mmd_fac_pl
        r_pl_t2 = dm2_pl * q_pl_t2 * mmd_fac_pl
        r_st_p2 = dm2_pl * q_st_p2 * mmd_fac_pl
        r_st_t2 = dm2_pl * q_st_t2 * mmd_fac_pl
        l_qout_pl = 1.5 * _pl_ptmean_2d(((r_pl_p2[1:] - r_pl_t2[1:]) * nz_scale).square()) + 0.5 * _pl_smean_2d_sq(r_pl_p2[1:] - r_pl_t2[1:], nz_scale / 0.15).sum()
        l_qout_st = 1.5 * _pl_ptmean_2d(((r_st_p2[1:] - r_st_t2[1:]) * nz_scale).square()) + 0.5 * _pl_smean_2d_sq(r_st_p2[1:] - r_st_t2[1:], nz_scale / 0.15).sum()
        p_pl_p2 = r_pl_p2[1:].sum(dim=0)
        p_pl_t2 = r_pl_t2[1:].sum(dim=0)
        p_st_p2 = r_st_p2[1:].sum(dim=0)
        p_st_t2 = r_st_t2[1:].sum(dim=0)
        l_ppl_col = 1.0 * _pl_ptmean_1d(((p_pl_p2 - p_pl_t2) * 0.25).square()) + 8.0 * _pl_smean_1d_sq(p_pl_p2 - p_pl_t2, 0.5)
        l_pst_col = 1.0 * _pl_ptmean_1d(((p_st_p2 - p_st_t2) * 0.25).square()) + 8.0 * _pl_smean_1d_sq(p_st_p2 - p_st_t2, 0.5)
        l_qout_band = sum(
            0.4 * _pl_ptmean_1d((((r_pl_p2[1:] - r_pl_t2[1:]) * m_b[1:]).sum(dim=0) * 0.5).square())
            + 4.0 * _pl_smean_1d_sq(((r_pl_p2[1:] - r_pl_t2[1:]) * m_b[1:]).sum(dim=0), 1.0)
            + 0.4 * _pl_ptmean_1d((((r_st_p2[1:] - r_st_t2[1:]) * m_b[1:]).sum(dim=0) * 0.5).square())
            + 4.0 * _pl_smean_1d_sq(((r_st_p2[1:] - r_st_t2[1:]) * m_b[1:]).sum(dim=0), 1.0)
            for m_b in p_sub_bands
        )
        m_max_safe = torch.clamp(0.49 * torch.minimum(dm_loc[:-1], dm_loc[1:]), min=1.0e-4)
        m_up_t_feas = torch.minimum(torch.clamp(tp[10, :-1], min=0.0), m_max_safe)
        m_up_t2 = torch.cat([m_up_t_feas, m_up_t_feas], dim=1)
        m_up_p2 = pb_loc["m_up"][:-1]
        dt_sc = max(float(dt) / 720.0, 1.0e-3)
        # Undiluted closure plume mass flux is bounded above by the resolved entraining CRM buoyant
        # updraft mass flux (0 <= m_up_undil <= M_up^T); a two-sided equality forces an undiluted
        # moisture chimney in clear/shallow-eddy columns where M_up^T includes strongly diluted eddies.
        m_up_excess = torch.clamp(m_up_p2 - m_up_t2, min=0.0)
        l_mup = 1.5 * _pl_ptmean_2d((m_up_excess / (20.0 * dt_sc)).square()) + 12.0 * _pl_smean_2d_sq(m_up_excess, 1.0 / (5.0 * dt_sc)).mean()
        loss = loss + l_qout_pl + l_qout_st + l_ppl_col + l_pst_col + l_qout_band + l_mup

    # Closure v82 (Issue #16): supervise signed layer-net precipitation source s_net = Q_prod - Q_evap
    # via its positive part (net formation) and negative part (net evaporation) per level and integrated.
    if (
        int(tp.shape[0]) >= 12
        and "dq_evap" in pb_loc
        and "q_out_plume" in pb_loc
        and "q_out_strat" in pb_loc
        and dm_loc is not None
    ):
        w_ev1 = (
            net_evap_mask.to(device=tp.device, dtype=tp.dtype)
            if net_evap_mask is not None
            else torch.ones((b_h,), device=tp.device, dtype=tp.dtype)
        )
        w_ev2 = torch.cat([w_ev1, w_ev1], dim=0)
        w_ev_pt = (w_pt * w_ev2) if strat_mask is not None else w_ev2
        has_ev_any = w_ev_pt.sum() >= 1.0
        inv_wev_pt = 1.0 / torch.clamp(w_ev_pt.sum(), min=1.0)
        w_ev_s1 = (w_s1 * w_ev1) if strat_mask is not None else w_ev1
        has_ev_s1 = w_ev_s1.sum() >= 1.0
        inv_wev_s1 = 1.0 / torch.clamp(w_ev_s1.sum(), min=1.0)

        def _ev_ptmean_1d(v: torch.Tensor) -> torch.Tensor:
            return torch.where(has_ev_any, (v * w_ev_pt).sum() * inv_wev_pt, z_sc)

        def _ev_ptmean_2d(v: torch.Tensor) -> torch.Tensor:
            return torch.where(has_ev_any, (v * w_ev_pt.unsqueeze(0)).sum(dim=1).mean() * inv_wev_pt, z_sc)

        def _ev_smean_1d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            va, vb = v[:b_h], v[b_h:]
            ma = (va * w_ev_s1).sum() * inv_wev_s1
            mb = (vb * w_ev_s1).sum() * inv_wev_s1
            return torch.where(has_ev_s1, 0.5 * ((ma * scale).square() + (mb * scale).square()), z_sc)

        def _ev_smean_2d_sq(v: torch.Tensor, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
            va, vb = v[:, :b_h], v[:, b_h:]
            w_row = w_ev_s1.unsqueeze(0)
            ma = (va * w_row).sum(dim=1) * inv_wev_s1
            mb = (vb * w_row).sum(dim=1) * inv_wev_s1
            return torch.where(has_ev_s1, 0.5 * ((ma * scale).square() + (mb * scale).square()), torch.zeros_like(ma))

        s_net_t = tp[11]
        s_net_p2 = (pb_loc["q_out_plume"] + pb_loc["q_out_strat"]) - pb_loc["dq_evap"]
        s_form_t2 = torch.cat([torch.clamp(s_net_t, min=0.0), torch.clamp(s_net_t, min=0.0)], dim=1)
        s_evap_t2 = torch.cat([torch.clamp(-s_net_t, min=0.0), torch.clamp(-s_net_t, min=0.0)], dim=1)
        s_form_p2 = torch.clamp(s_net_p2, min=0.0)
        s_evap_p2 = torch.clamp(-s_net_p2, min=0.0)

        dm2_ev = torch.cat([dm_loc, dm_loc], dim=1)
        mmd_fac = 86400.0 / max(float(dt), 1.0)
        nz_scale_ev = float(nz_loc) / 44.0
        r_sf_p2 = dm2_ev * s_form_p2 * mmd_fac
        r_sf_t2 = dm2_ev * s_form_t2 * mmd_fac
        r_se_p2 = dm2_ev * s_evap_p2 * mmd_fac
        r_se_t2 = dm2_ev * s_evap_t2 * mmd_fac
        l_sform_lev = 1.5 * _ev_ptmean_2d(((r_sf_p2 - r_sf_t2) * nz_scale_ev).square()) + 0.5 * _ev_smean_2d_sq(r_sf_p2 - r_sf_t2, nz_scale_ev / 0.15).sum()
        l_sevap_lev = 2.0 * _ev_ptmean_2d(((r_se_p2 - r_se_t2) * nz_scale_ev).square()) + 0.8 * _ev_smean_2d_sq(r_se_p2 - r_se_t2, nz_scale_ev / 0.10).sum()
        ev_col_p = r_se_p2.sum(dim=0)
        ev_col_t = r_se_t2.sum(dim=0)
        ev_lo_p = (r_se_p2 * m_lo_p).sum(dim=0)
        ev_lo_t = (r_se_t2 * m_lo_p).sum(dim=0)
        fm_col_p = r_sf_p2.sum(dim=0)
        fm_col_t = r_sf_t2.sum(dim=0)
        l_ev_col = 1.2 * _ev_ptmean_1d(((ev_col_p - ev_col_t) * 0.25).square()) + 16.0 * _ev_smean_1d_sq(ev_col_p - ev_col_t, 0.5)
        l_ev_lo = 1.0 * _ev_ptmean_1d(((ev_lo_p - ev_lo_t) * 0.25).square()) + 12.0 * _ev_smean_1d_sq(ev_lo_p - ev_lo_t, 0.5)
        l_fm_col = 0.8 * _ev_ptmean_1d(((fm_col_p - fm_col_t) * 0.25).square()) + 8.0 * _ev_smean_1d_sq(fm_col_p - fm_col_t, 0.5)
        l_snet_band = sum(
            0.4 * _ev_ptmean_1d((((r_sf_p2 - r_sf_t2) * m_b).sum(dim=0) * 0.5).square())
            + 4.0 * _ev_smean_1d_sq(((r_sf_p2 - r_sf_t2) * m_b).sum(dim=0), 1.0)
            + 0.5 * _ev_ptmean_1d((((r_se_p2 - r_se_t2) * m_b).sum(dim=0) * 0.5).square())
            + 6.0 * _ev_smean_1d_sq(((r_se_p2 - r_se_t2) * m_b).sum(dim=0), 1.5)
            for m_b in p_sub_bands
        )
        loss = loss + l_sform_lev + l_sevap_lev + l_ev_col + l_ev_lo + l_fm_col + l_snet_band

    # Vertical 2nd-difference smoothness penalty on plume mass-flux gate to suppress 2-dz checkerboards
    if m_up_logit_loc is not None and nz_loc >= 4:
        s_up_m = torch.sigmoid(m_up_logit_loc[: max(nz_loc - 1, 1)])
        if int(s_up_m.shape[0]) >= 3:
            loss = loss + 1.5 * _ptmean_2d((s_up_m[2:] - 2.0 * s_up_m[1:-1] + s_up_m[:-2]).square())
    # Vertical 2nd-difference curvature smoothness on fallout fraction, subgrid condensation, and plume fallout gates
    if f_fall_logit_loc is not None and nz_loc >= 4:
        s_ff = torch.sigmoid(f_fall_logit_loc)
        loss = loss + 1.0 * _ptmean_2d((s_ff[2:] - 2.0 * s_ff[1:-1] + s_ff[:-2]).square())
    if alpha_sub_logit_loc is not None and nz_loc >= 4:
        s_as = torch.sigmoid(alpha_sub_logit_loc)
        loss = loss + 1.5 * _ptmean_2d((s_as[2:] - 2.0 * s_as[1:-1] + s_as[:-2]).square())
    if f_out_u_logit_loc is not None and nz_loc >= 4:
        s_fo = torch.sigmoid(f_out_u_logit_loc[1:])
        if int(s_fo.shape[0]) >= 3:
            loss = loss + 1.0 * _ptmean_2d((s_fo[2:] - 2.0 * s_fo[1:-1] + s_fo[:-2]).square())
    # Vertical 1st- and 2nd-difference smoothness penalty on bounded log-ratio cloud-ice fall-speed modulation
    if sed_i_logit_loc is not None and nz_loc >= 4:
        r8_s = sed_i_logit_loc
        u_sed_i = torch.tanh(r8_s - r8_s.mean(dim=0, keepdim=True))
        loss = loss + 0.5 * _ptmean_2d((u_sed_i[1:] - u_sed_i[:-1]).square())
        if int(u_sed_i.shape[0]) >= 3:
            loss = loss + 1.0 * _ptmean_2d((u_sed_i[2:] - 2.0 * u_sed_i[1:-1] + u_sed_i[:-2]).square())
    # Vertical 1st- and 2nd-difference smoothness penalty on bounded log-ratio precipitation fall-speed modulation
    if sed_p_logit_loc is not None and nz_loc >= 4:
        u_sed_p = torch.tanh(sed_p_logit_loc)
        loss = loss + 0.5 * _ptmean_2d((u_sed_p[1:] - u_sed_p[:-1]).square())
        if int(u_sed_p.shape[0]) >= 3:
            loss = loss + 1.0 * _ptmean_2d((u_sed_p[2:] - 2.0 * u_sed_p[1:-1] + u_sed_p[:-2]).square())

    with torch.no_grad():
        rmse_t = torch.sqrt(F.mse_loss(t_p2[:, :b_h], t_tgt))
        rmse_qn = torch.sqrt(F.mse_loss(qn_p2[:, :b_h], tp[1]))
    return loss, rmse_t, rmse_qn

def _compute_spatial_placement_loss(
    score_cld: torch.Tensor,   # [B, ny, nx]
    score_prec: torch.Tensor,  # [B, ny, nx]
    tgt_maps: torch.Tensor,    # [B, 5, ny, nx] cloud/precip prob + (dthm_cp, dqv_cp_gkg, u_gust)
    has_map: torch.Tensor,     # [B, 3] active masks (has_cld, has_prec, has_cp)
    *,
    dthm_cp: torch.Tensor | None = None,  # [B, ny, nx] [K]
    dqv_cp: torch.Tensor | None = None,   # [B, ny, nx] [kg kg^-1]
    u_gust: torch.Tensor | None = None,   # [B, ny, nx] [m s^-1]
) -> torch.Tensor:
    """Combined cross-entropy cloud/rain placement loss and Smooth-L1 cold-pool/downdraft loss."""
    b = int(score_cld.shape[0])
    sc_flat = score_cld.reshape(b, -1)
    sp_flat = score_prec.reshape(b, -1)
    tc_flat = tgt_maps[:, 0].reshape(b, -1)
    tp_flat = tgt_maps[:, 1].reshape(b, -1)

    ce_cld = -(tc_flat * F.log_softmax(sc_flat, dim=-1)).sum(dim=-1)
    ce_pr = -(tp_flat * F.log_softmax(sp_flat, dim=-1)).sum(dim=-1)

    m_cld = has_map[:, 0]
    m_pr = has_map[:, 1]
    loss_cld = (ce_cld * m_cld).sum() / torch.clamp(m_cld.sum(), min=1.0)
    loss_pr = (ce_pr * m_pr).sum() / torch.clamp(m_pr.sum(), min=1.0)
    loss = 0.5 * (loss_cld + loss_pr)

    if (
        dthm_cp is not None
        and dqv_cp is not None
        and u_gust is not None
        and int(tgt_maps.shape[1]) >= 5
    ):
        m_cp = has_map[:, 2] if int(has_map.shape[1]) >= 3 else torch.ones_like(m_cld)
        m_cp_sum = torch.clamp(m_cp.sum(), min=1.0)
        l_t = (mean_2d(F.smooth_l1_loss(dthm_cp, tgt_maps[:, 2], reduction="none")) * m_cp).sum() / m_cp_sum
        l_q = (mean_2d(F.smooth_l1_loss(dqv_cp * 1000.0, tgt_maps[:, 3], reduction="none")) * m_cp).sum() / m_cp_sum
        l_u = (mean_2d(F.smooth_l1_loss(u_gust, tgt_maps[:, 4], reduction="none")) * m_cp).sum() / m_cp_sum
        loss = loss + 0.5 * (l_t + l_q + 0.6 * l_u)
    return loss


def train_student_online(
    state: CRMSelfDistillState,
    x_fresh: torch.Tensor,       # [B_t, d_in]
    ctx_p_fresh: torch.Tensor,   # [B_t, 10, nz]
    ctx_s_fresh: torch.Tensor,   # [B_t, 7]
    tgt_p_fresh: torch.Tensor,   # [B_t, 8, nz]
    tgt_s_fresh: torch.Tensor,   # [B_t, 3]
    dt: float,
    *,
    sub_maps_fresh: torch.Tensor | None = None,     # [B_t, 6, ny, nx]
    tgt_maps_fresh: torch.Tensor | None = None,     # [B_t, 2, ny, nx]
    tgt_has_map_fresh: torch.Tensor | None = None,  # [B_t, 2]
    n_grad_steps: int = 2,
    batch_size: int = 512,
    valid_mask: torch.Tensor | None = None,
    strat_mask: torch.Tensor | None = None,
    allow_reservoir: bool = True,
) -> None:
    """Push fresh teacher CRM pairs to GPU replay buffer and execute online AdamW updates."""
    b_fresh = int(x_fresh.shape[0])
    valid_f = _compute_replay_valid_col(
        x_fresh, ctx_p_fresh, ctx_s_fresh, tgt_p_fresh, tgt_s_fresh, valid_mask=valid_mask
    )
    strat_f = (
        strat_mask.to(device=x_fresh.device, dtype=torch.bool).reshape(-1)
        if strat_mask is not None
        else torch.ones((b_fresh,), device=x_fresh.device, dtype=torch.bool)
    )
    n_tgt_f = int(tgt_p_fresh.shape[1])
    if n_tgt_f < 12:
        tgt_p_fresh_12 = torch.cat(
            [
                tgt_p_fresh,
                torch.zeros(
                    (b_fresh, 12 - n_tgt_f, int(tgt_p_fresh.shape[2])),
                    device=tgt_p_fresh.device,
                    dtype=tgt_p_fresh.dtype,
                ),
            ],
            dim=1,
        )
    else:
        tgt_p_fresh_12 = tgt_p_fresh
    pl_f = torch.full((b_fresh,), n_tgt_f >= 11, device=x_fresh.device, dtype=torch.bool)
    ne_f = torch.full((b_fresh,), n_tgt_f >= 12, device=x_fresh.device, dtype=torch.bool)
    state.replay.push(
        x_fresh, ctx_p_fresh, ctx_s_fresh, tgt_p_fresh, tgt_s_fresh,
        sub_maps=sub_maps_fresh, tgt_maps=tgt_maps_fresh, tgt_has_map=tgt_has_map_fresh,
        valid_mask=valid_f, strat_mask=strat_f, allow_reservoir=allow_reservoir,
    )
    # On restart resume (pretrained weights well past warmup), refill the empty GPU replay buffer
    # with globally diverse teacher samples before running AdamW updates. During cold start
    # (within the first 3 days of warmup/cold-start, or grad_updates == 0), start training promptly
    # once a modest initial batch is collected so the untrained student never runs uncalibrated for days.
    if (
        state.steps_seen >= state.warmup_steps + 360
        and state.grad_updates > 0
        and state.replay.capacity >= 4096
    ):
        min_replay = 1024 if b_fresh <= 8 else 2048
    else:
        min_replay = 64
    if (
        state.steps_seen < state.warmup_steps + 360
        and state.replay.capacity >= 16384
        and state.n_cells >= 10240
        and b_fresh <= 64
    ):
        min_replay = max(min_replay, 192 if state.grad_updates == 0 else 64)
    ovr = int(getattr(state, "min_replay_override", 0))
    if ovr > 0:
        min_replay = min(max(ovr, 64), max(int(state.replay.capacity) // 2, 64))
    if state.replay.size < min_replay:
        return
    if ovr > 0:
        state.min_replay_override = 0

    n_steps = int(n_grad_steps)
    # Use extra gradient steps during warmup or when OOD surge raises validation RMSE
    # (post-warmup bursts require a populated post-shift recency ring >= 512 to avoid overfitting tiny rings)
    allow_ood_burst = (state.steps_seen < state.warmup_steps) or (state.replay.ring_size >= 512)
    if state.steps_seen < state.warmup_steps or (allow_ood_burst and state.ema_val_rmse_thm > 0.65):
        n_steps = max(n_steps, 4)
    if n_steps <= 0:
        return

    # Adaptive continual-learning LR gated on optimizer updates (grad_updates), not wall steps_seen,
    # so sparse-pool cold starts never decay LR prematurely before learning condensate balance.
    if state.grad_updates < 1200 or (allow_ood_burst and state.ema_val_rmse_thm > 0.65):
        target_lr = state.base_lr
    elif state.grad_updates < 3600 or state.ema_val_rmse_thm > 0.35:
        target_lr = 0.5 * state.base_lr
    else:
        target_lr = 0.25 * state.base_lr
    state._last_lr = _set_optimizer_lr(state.optimizer, target_lr, state._last_lr)

    state.net.train()
    if (
        n_steps == 1
        and state.steps_seen >= max(state.warmup_steps + 120, 120)
        and state.ema_val_rmse_thm < 1.2
        and b_fresh <= 128
    ):
        batch_size = min(int(batch_size), 256)
    fresh_cap = (batch_size // 2) if (state.steps_seen < state.warmup_steps + 24) else (batch_size // 4)
    half_b = min(fresh_cap, b_fresh)
    # Zero-sync substitution of rolled-back/invalid fresh rows with a uniformly random valid fresh row
    has_vf = valid_f.any()
    f_perm = torch.randperm(b_fresh, device=x_fresh.device)
    good_f = f_perm[torch.argmax(valid_f[f_perm].to(torch.int32))].unsqueeze(0)
    x_f_clean = torch.where(valid_f.unsqueeze(1), x_fresh, x_fresh.index_select(0, good_f))
    cp_f_clean = torch.where(valid_f.view(-1, 1, 1), ctx_p_fresh, ctx_p_fresh.index_select(0, good_f))
    cs_f_clean = torch.where(valid_f.unsqueeze(1), ctx_s_fresh, ctx_s_fresh.index_select(0, good_f))
    tp_f_clean = torch.where(valid_f.view(-1, 1, 1), tgt_p_fresh_12, tgt_p_fresh_12.index_select(0, good_f))
    ts_f_clean = torch.where(valid_f.unsqueeze(1), tgt_s_fresh, tgt_s_fresh.index_select(0, good_f))
    st_f_clean = torch.where(valid_f, strat_f, strat_f.index_select(0, good_f))
    pl_f_clean = torch.where(valid_f, pl_f, pl_f.index_select(0, good_f))
    ne_f_clean = torch.where(valid_f, ne_f, ne_f.index_select(0, good_f))
    use_sp = (
        state.replay.has_spatial
        and sub_maps_fresh is not None
        and tgt_maps_fresh is not None
        and tgt_has_map_fresh is not None
    )
    if use_sp:
        assert sub_maps_fresh is not None and tgt_maps_fresh is not None and tgt_has_map_fresh is not None
        sm_f_c = torch.where(valid_f.view(-1, 1, 1, 1), sub_maps_fresh, sub_maps_fresh.index_select(0, good_f))
        tm_f_c = torch.where(valid_f.view(-1, 1, 1, 1), tgt_maps_fresh, tgt_maps_fresh.index_select(0, good_f))
        hm_f_clean = torch.where(valid_f.unsqueeze(1), tgt_has_map_fresh, tgt_has_map_fresh.index_select(0, good_f))
        sm_fresh_b = _resize_spatial_for_buffer(sm_f_c, state.replay.ny_b, state.replay.nx_b, is_prob=False)
        tm_fresh_b = _resize_spatial_for_buffer(tm_f_c, state.replay.ny_b, state.replay.nx_b, is_prob=True)
    else:
        sm_fresh_b = None
        tm_fresh_b = None
        hm_f_clean = None

    amp_dtype = _get_ossp_amp_dtype(x_fresh.device, for_training=True)

    def _one_grad_step(inp: list[torch.Tensor]) -> list[torch.Tensor]:
        xb_i, cpb_i, csb_i, tpb_i, tsb_i, strat_i, pl_i, ne_i = inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6], inp[7]
        if amp_dtype is not None:
            with torch.amp.autocast(xb_i.device.type, dtype=amp_dtype):
                pa_raw, sa_raw, pb_raw, sb_raw, h_lat = state.net.forward_with_latent(xb_i)
            pa_raw = pa_raw.float()
            sa_raw = sa_raw.float()
            pb_raw = pb_raw.float()
            sb_raw = sb_raw.float()
        else:
            pa_raw, sa_raw, pb_raw, sb_raw, h_lat = state.net.forward_with_latent(xb_i)
        # Unpack physics context [B, 10, nz] -> [nz, B]
        cp_t = cpb_i.permute(1, 2, 0).contiguous()
        rho_b, dz_b, ex_b = cp_t[0], cp_t[1], cp_t[2]
        thm_ls_b, qn_ls_b = cp_t[3], cp_t[4]
        qp_b, qc_b, qi_b, u_b, v_b = cp_t[5], cp_t[6], cp_t[7], cp_t[8], cp_t[9]
        tsfc_b, shf_b, evap_b, tx_b, ty_b = csb_i[:, 0], csb_i[:, 1], csb_i[:, 2], csb_i[:, 3], csb_i[:, 4]
        buoy_b = csb_i[:, 5] if int(csb_i.shape[1]) > 5 else torch.zeros_like(tsfc_b)
        morg_b = csb_i[:, 6] if int(csb_i.shape[1]) > 6 else torch.zeros_like(tsfc_b)

        # Single batched exact conservation closure for both ensemble heads [2*B] sharing [nz, B] context
        p_both = torch.cat([pa_raw, pb_raw], dim=0)
        s_both = torch.cat([sa_raw, sb_raw], dim=0)
        pred_both = apply_exact_conservation_closure(
            p_both, s_both,
            rho_b, dz_b, ex_b, tsfc_b, thm_ls_b, qn_ls_b, qp_b, qc_b, qi_b, u_b, v_b,
            shf_b, evap_b, tx_b, ty_b, dt,
            k_top_crm=state.k_top_crm,
            buoy_flux_sfc=buoy_b, m_org=morg_b,
        )
        dm_b = torch.clamp(rho_b * dz_b, min=1.0e-6)
        with torch.no_grad():
            qv_in_b = torch.clamp(qn_ls_b - qc_b - qi_b, min=0.0)
            t_in_b = (thm_ls_b * ex_b) / (1.0 + C.RV_OVER_RD * qv_in_b)
            p_in_b = C.P_REF * torch.pow(torch.clamp(ex_b, min=0.005), 3.5)
            qsat_in_b = torch.clamp(qsat_mixed_val(torch.clamp(t_in_b, 180.0, 340.0), p_in_b), min=1.0e-7, max=0.10)
        loss_i, r_thm_i, r_qn_i = _compute_distill_loss(
            None, None, tpb_i, tsb_i, ex_b, dt,
            dm=dm_b, qn_in=qn_ls_b, t_in=t_in_b, qsat_in=qsat_in_b, pred_both=pred_both,
            k_top_crm=state.k_top_crm,
            strat_mask=strat_i,
            f_ice_logit_both=p_both[:, 4, :].transpose(0, 1).contiguous(),
            qi_in=qi_b,
            qp_in=qp_b,
            qc_in=qc_b,
            m_up_logit_both=p_both[:, 1, :].transpose(0, 1).contiguous(),
            f_fall_logit_both=p_both[:, 2, :].transpose(0, 1).contiguous(),
            alpha_sub_logit_both=p_both[:, 3, :].transpose(0, 1).contiguous(),
            sed_i_logit_both=p_both[:, 8, :].transpose(0, 1).contiguous(),
            sed_p_logit_both=p_both[:, 10, :].transpose(0, 1).contiguous(),
            plume_mask=pl_i,
            f_out_u_logit_both=p_both[:, 9, :].transpose(0, 1).contiguous(),
            net_evap_mask=ne_i,
        )

        # Dead-zone range regularizer (zero pull toward sigmoid(0)=0.5; only bounds extreme logits)
        loss_i = loss_i + 1.0e-4 * (
            F.relu(p_both.abs() - 10.0).square().mean()
            + F.relu(s_both.abs() - 10.0).square().mean()
        )

        if len(inp) == 11:
            if amp_dtype is not None:
                with torch.amp.autocast(xb_i.device.type, dtype=amp_dtype):
                    sc_pred, sp_pred, dt_cp_pred, dq_cp_pred, ug_pred = state.net.spatial_head(h_lat, inp[8])
                sc_pred = sc_pred.float()
                sp_pred = sp_pred.float()
                dt_cp_pred = dt_cp_pred.float()
                dq_cp_pred = dq_cp_pred.float()
                ug_pred = ug_pred.float()
            else:
                sc_pred, sp_pred, dt_cp_pred, dq_cp_pred, ug_pred = state.net.spatial_head(h_lat, inp[8])
            loss_sp = _compute_spatial_placement_loss(
                sc_pred, sp_pred, inp[9], inp[10],
                dthm_cp=dt_cp_pred, dqv_cp=dq_cp_pred, u_gust=ug_pred,
            )
            loss_i = loss_i + 0.6 * loss_sp

        state.optimizer.zero_grad(set_to_none=False)
        loss_i.backward()
        _grads = [p_g.grad for p_g in state.net.parameters() if p_g.grad is not None]
        if _grads:
            for _g in _grads:
                torch.nan_to_num_(_g, nan=0.0, posinf=0.0, neginf=0.0)
        torch.nn.utils.clip_grad_norm_(state.net.parameters(), max_norm=2.0)
        step_optimizer_zero_sync(state.optimizer)
        return [loss_i.detach(), r_thm_i.detach(), r_qn_i.detach()]

    use_cg_train = can_use_cuda_graph(x_fresh.device)
    last_loss = None
    last_rthm = None
    last_rqn = None
    _prev_grad_updates = int(state.grad_updates)
    for _ in range(n_steps):
        # Mix 50% fresh teacher columns + 50% long-horizon replay columns
        f_idx = torch.randint(0, b_fresh, (half_b,), device=x_fresh.device)
        n_rep = batch_size - half_b
        xr, cpr, csr, tpr, tsr, smr, tmr, hmr, str_r, pl_r, ne_r = state.replay.sample(
            n_rep, return_strat=True, return_plume_mask=True, return_net_evap_mask=True
        )
        # If every fresh column was rolled back/invalid, substitute the fresh slice from replay (zero sync).
        fb_r_idx = torch.arange(half_b, device=x_fresh.device) % max(n_rep, 1)
        x_f_sel = torch.where(has_vf, x_f_clean.index_select(0, f_idx), xr.index_select(0, fb_r_idx))
        cp_f_sel = torch.where(has_vf, cp_f_clean.index_select(0, f_idx), cpr.index_select(0, fb_r_idx))
        cs_f_sel = torch.where(has_vf, cs_f_clean.index_select(0, f_idx), csr.index_select(0, fb_r_idx))
        tp_f_sel = torch.where(has_vf, tp_f_clean.index_select(0, f_idx), tpr.index_select(0, fb_r_idx))
        ts_f_sel = torch.where(has_vf, ts_f_clean.index_select(0, f_idx), tsr.index_select(0, fb_r_idx))
        st_f_sel = torch.where(has_vf, st_f_clean.index_select(0, f_idx), str_r.index_select(0, fb_r_idx))
        pl_f_sel = torch.where(has_vf, pl_f_clean.index_select(0, f_idx), pl_r.index_select(0, fb_r_idx))
        ne_f_sel = torch.where(has_vf, ne_f_clean.index_select(0, f_idx), ne_r.index_select(0, fb_r_idx))

        xb = torch.cat([x_f_sel, xr], dim=0)
        cpb = torch.cat([cp_f_sel, cpr], dim=0)
        csb = torch.cat([cs_f_sel, csr], dim=0)
        tpb = torch.cat([tp_f_sel, tpr], dim=0)
        tsb = torch.cat([ts_f_sel, tsr], dim=0)
        strat_b = torch.cat([st_f_sel, str_r], dim=0).to(torch.float32)
        pl_b = torch.cat([pl_f_sel, pl_r], dim=0).to(torch.float32)
        ne_b = torch.cat([ne_f_sel, ne_r], dim=0).to(torch.float32)

        has_sp_batch = (
            use_sp
            and sm_fresh_b is not None
            and tm_fresh_b is not None
            and hm_f_clean is not None
            and smr is not None
            and tmr is not None
            and hmr is not None
        )
        if has_sp_batch:
            assert sm_fresh_b is not None and tm_fresh_b is not None and hm_f_clean is not None
            assert smr is not None and tmr is not None and hmr is not None
            smb = torch.cat([torch.where(has_vf, sm_fresh_b.index_select(0, f_idx), smr.index_select(0, fb_r_idx)), smr], dim=0)
            tmb = torch.cat([torch.where(has_vf, tm_fresh_b.index_select(0, f_idx), tmr.index_select(0, fb_r_idx)), tmr], dim=0)
            hmb = torch.cat([torch.where(has_vf, hm_f_clean.index_select(0, f_idx), hmr.index_select(0, fb_r_idx)), hmr], dim=0)
            step_in = [xb, cpb, csb, tpb, tsb, strat_b, pl_b, ne_b, smb, tmb, hmb]
        else:
            step_in = [xb, cpb, csb, tpb, tsb, strat_b, pl_b, ne_b]

        if use_cg_train:
            g_key = (
                "crm_ml_train",
                get_obj_cuda_graph_uid(state.net),
                int(xb.shape[0]),
                int(xb.shape[1]),
                bool(has_sp_batch),
                tuple(step_in[8].shape) if has_sp_batch else (),
                round(float(dt), 6),
                int(state.k_top_crm) if state.k_top_crm is not None else -1,
            )
            loss, r_thm, r_qn = run_cuda_graph_train_step(
                g_key, step_in, _one_grad_step, warmup_calls=0, optimizer=state.optimizer,
            )
        else:
            loss, r_thm, r_qn = _one_grad_step(step_in)
        state.grad_updates += 1
        last_loss, last_rthm, last_rqn = loss, r_thm, r_qn

    if last_loss is not None and state.ema_net is not None:
        if state.steps_seen < state.warmup_steps or state.grad_updates <= n_steps:
            ema_d = 0.0
        elif state.grad_updates < 5000:
            ema_d = 0.94
        elif state.ema_val_rmse_thm > 0.60:
            ema_d = 0.5
        elif state.ema_val_rmse_thm > 0.40:
            ema_d = 0.85
        else:
            ema_d = float(state.ema_decay)
        _update_ema_weights(state.ema_net, state.net, ema_d)

    # Sync scalar telemetry on `grad_updates` cadence (immune to async `step_count % 4` parity deadlock)
    # and read prequential out-of-sample `shadow_metrics_gpu` when available for responsive OOD gating.
    _crm_sync_every_g = 16 if state.steps_seen >= max(state.warmup_steps + 32, 64) else 4
    if last_loss is not None and (
        ((state.grad_updates // _crm_sync_every_g) > (_prev_grad_updates // _crm_sync_every_g))
        or state.steps_seen == state.warmup_steps - 1
    ):
        use_shadow_eval = (
            state.shadow_metrics_gpu is not None
            and int(state.shadow_metrics_gpu.numel()) >= 3
            and state.steps_seen >= state.warmup_steps
        )
        rt_src = state.shadow_metrics_gpu[0].detach() if use_shadow_eval else last_rthm.detach()
        rq_src = state.shadow_metrics_gpu[2].detach() if use_shadow_eval else (last_rqn.detach() * 1.0e3)
        lv, rt, rq = torch.stack([last_loss.detach(), rt_src, rq_src]).cpu().tolist()
        if math.isfinite(lv) and math.isfinite(rt) and math.isfinite(rq):
            alpha = 0.2
            state.ema_loss = (1.0 - alpha) * state.ema_loss + alpha * lv
            state.ema_val_rmse_thm = (1.0 - alpha) * state.ema_val_rmse_thm + alpha * rt
            state.ema_val_rmse_qn = (1.0 - alpha) * state.ema_val_rmse_qn + alpha * rq


@torch.no_grad()
def predict_student_columns(
    state: CRMSelfDistillState,
    x_stu: torch.Tensor,         # [N_s, d_in]
    rho_d: torch.Tensor,         # [nz, N_s]
    dz_c: torch.Tensor,          # [nz, N_s]
    exner: torch.Tensor,         # [nz, N_s]
    temp_sfc: torch.Tensor,      # [N_s]
    thm_post_ls: torch.Tensor,   # [nz, N_s]
    qn_post_ls: torch.Tensor,    # [nz, N_s]
    qp_pre: torch.Tensor,        # [nz, N_s]
    qc_pre: torch.Tensor,        # [nz, N_s]
    qi_pre: torch.Tensor,        # [nz, N_s]
    u_pre: torch.Tensor,         # [nz, N_s]
    v_pre: torch.Tensor,         # [nz, N_s]
    shf: torch.Tensor,           # [N_s]
    evap: torch.Tensor,          # [N_s]
    tau_x: torch.Tensor,         # [N_s]
    tau_y: torch.Tensor,         # [N_s]
    dt: float,
    *,
    sub_maps_stu: torch.Tensor | None = None,  # [N_s, 6, ny, nx] optional spatial maps for placement
    chunk_size: int = 196608,
    use_cuda_graph: bool = True,
    buoy_flux_sfc: torch.Tensor | None = None,  # [N_s] surface kinematic buoyancy flux [m^2 s^-3]
    m_org: torch.Tensor | None = None,          # [N_s] SCVT-advected organization index [0, 1]
    want_flux: bool = False,  # also return out["water_flux"], the closure's internal water fluxes
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Run batched student inference with exact conservation closure, spatial scores, and epistemic uncertainty."""
    infer_net = state.ema_net if (state.ema_net is not None and state.steps_seen >= state.warmup_steps and state.grad_updates > 0) else state.net
    infer_net.eval()
    n_s = int(x_stu.shape[0])
    nz = int(rho_d.shape[0])
    dev = x_stu.device
    want_sp = sub_maps_stu is not None and int(sub_maps_stu.shape[-2] * sub_maps_stu.shape[-1]) > 1
    buoy_in = buoy_flux_sfc if buoy_flux_sfc is not None else torch.zeros_like(temp_sfc)
    morg_in = m_org if m_org is not None else torch.zeros_like(temp_sfc)

    def _pred_core(inp: list[torch.Tensor]) -> list[torch.Tensor]:
        (
            x_i, rho_i, dz_i, ex_i, ts_i, thm_i, qn_i, qp_i, qc_i, qi_i,
            u_i, v_i, shf_i, evap_i, tx_i, ty_i, buoy_i, morg_i,
        ) = inp[0:18]
        sm_i = inp[18] if len(inp) > 18 else None
        use_fused_ens = can_use_elem_metal(rho_i)
        if use_fused_ens:
            p_mean_soa = torch.empty((_N_PROF_OUT, nz, n_s), device=dev, dtype=torch.float32)
            s_mean_all = torch.empty((n_s, _N_SCAL_OUT), device=dev, dtype=torch.float32)
            unc_v = torch.empty((n_s,), device=dev, dtype=torch.float32)
            pa_all = sa_all = pb_all = sb_all = None
        else:
            p_mean_soa = s_mean_all = unc_v = None
            pa_all = torch.empty((n_s, _N_PROF_OUT, nz), device=dev, dtype=torch.float32)
            sa_all = torch.empty((n_s, _N_SCAL_OUT), device=dev, dtype=torch.float32)
            pb_all = torch.empty((n_s, _N_PROF_OUT, nz), device=dev, dtype=torch.float32)
            sb_all = torch.empty((n_s, _N_SCAL_OUT), device=dev, dtype=torch.float32)
        amp_dtype = _get_ossp_amp_dtype(dev, for_training=False)
        single_chunk = n_s <= chunk_size
        if want_sp and sm_i is not None and not single_chunk:
            ny_s, nx_s = int(sm_i.shape[-2]), int(sm_i.shape[-1])
            sc_all = torch.empty((n_s, ny_s, nx_s), device=dev, dtype=torch.float32)
            sp_all = torch.empty((n_s, ny_s, nx_s), device=dev, dtype=torch.float32)
            dt_cp_all = torch.empty((n_s, ny_s, nx_s), device=dev, dtype=torch.float32)
            dq_cp_all = torch.empty((n_s, ny_s, nx_s), device=dev, dtype=torch.float32)
            ug_all = torch.empty((n_s, ny_s, nx_s), device=dev, dtype=torch.float32)
        else:
            sc_all = sp_all = dt_cp_all = dq_cp_all = ug_all = None

        if single_chunk:
            x_c = x_i
            sm_c = sm_i
            if amp_dtype is not None:
                with torch.amp.autocast(dev.type, dtype=amp_dtype):
                    pa, sa, pb, sb, h_lat = infer_net.forward_with_latent(x_c)
                    if want_sp and sm_c is not None:
                        sc_c, sp_c, dtc_c, dqc_c, ugc_c = infer_net.spatial_head(h_lat, sm_c)
                pa, sa = pa.float(), sa.float()
                pb, sb = pb.float(), sb.float()
            else:
                pa, sa, pb, sb, h_lat = infer_net.forward_with_latent(x_c)
                if want_sp and sm_c is not None:
                    sc_c, sp_c, dtc_c, dqc_c, ugc_c = infer_net.spatial_head(h_lat, sm_c)
            if not use_fused_ens:
                torch.nan_to_num_(pa, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(sa, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(pb, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(sb, nan=0.0, posinf=0.0, neginf=0.0)
            if want_sp and sm_c is not None:
                sc_all = torch.nan_to_num(sc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                sp_all = torch.nan_to_num(sp_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                dt_cp_all = torch.nan_to_num(dtc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                dq_cp_all = torch.nan_to_num(dqc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                ug_all = torch.nan_to_num(ugc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if use_fused_ens:
                assert p_mean_soa is not None and s_mean_all is not None and unc_v is not None
                dispatch_crm_ens_mean_unc_transpose_metal(
                    pa=pa, sa=sa, pb=pb, sb=sb,
                    p_mean_soa=p_mean_soa, s_mean=s_mean_all, unc_out=unc_v, col_off=0,
                )
            else:
                pa_all, sa_all, pb_all, sb_all = pa, sa, pb, sb
        else:
            for i0 in range(0, n_s, chunk_size):
                i1 = min(i0 + chunk_size, n_s)
                if i1 < n_s and (n_s - i0) <= (chunk_size + chunk_size // 4):
                    i1 = n_s
                if amp_dtype is not None:
                    with torch.amp.autocast(dev.type, dtype=amp_dtype):
                        pa, sa, pb, sb, h_lat = infer_net.forward_with_latent(x_i[i0:i1])
                        if want_sp and sm_i is not None:
                            sc_c, sp_c, dtc_c, dqc_c, ugc_c = infer_net.spatial_head(h_lat, sm_i[i0:i1])
                    pa, sa = pa.float(), sa.float()
                    pb, sb = pb.float(), sb.float()
                else:
                    pa, sa, pb, sb, h_lat = infer_net.forward_with_latent(x_i[i0:i1])
                    if want_sp and sm_i is not None:
                        sc_c, sp_c, dtc_c, dqc_c, ugc_c = infer_net.spatial_head(h_lat, sm_i[i0:i1])
                if not use_fused_ens:
                    torch.nan_to_num_(pa, nan=0.0, posinf=0.0, neginf=0.0)
                    torch.nan_to_num_(sa, nan=0.0, posinf=0.0, neginf=0.0)
                    torch.nan_to_num_(pb, nan=0.0, posinf=0.0, neginf=0.0)
                    torch.nan_to_num_(sb, nan=0.0, posinf=0.0, neginf=0.0)
                if want_sp and sc_all is not None and sp_all is not None and dt_cp_all is not None and dq_cp_all is not None and ug_all is not None:
                    sc_all[i0:i1] = torch.nan_to_num(sc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    sp_all[i0:i1] = torch.nan_to_num(sp_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    dt_cp_all[i0:i1] = torch.nan_to_num(dtc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    dq_cp_all[i0:i1] = torch.nan_to_num(dqc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                    ug_all[i0:i1] = torch.nan_to_num(ugc_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                if use_fused_ens:
                    assert p_mean_soa is not None and s_mean_all is not None and unc_v is not None
                    dispatch_crm_ens_mean_unc_transpose_metal(
                        pa=pa, sa=sa, pb=pb, sb=sb,
                        p_mean_soa=p_mean_soa, s_mean=s_mean_all, unc_out=unc_v, col_off=i0,
                    )
                else:
                    assert pa_all is not None and sa_all is not None and pb_all is not None and sb_all is not None
                    pa_all[i0:i1] = pa
                    sa_all[i0:i1] = sa
                    pb_all[i0:i1] = pb
                    sb_all[i0:i1] = sb
                if i1 >= n_s:
                    break

        if use_fused_ens:
            assert p_mean_soa is not None and s_mean_all is not None and unc_v is not None
            out_d = dispatch_crm_distill_closure_metal(
                raw_prof=p_mean_soa, raw_scal=s_mean_all,
                rho_d=rho_i, dz_c=dz_i, exner=ex_i, temp_sfc=ts_i,
                thm_post_ls=thm_i, qn_post_ls=qn_i,
                qp_pre=qp_i, qc_pre=qc_i, qi_pre=qi_i,
                u_pre=u_i, v_pre=v_i, shf=shf_i, evap=evap_i,
                tau_x=tx_i, tau_y=ty_i, dt=dt, is_soa=True, want_flux=want_flux,
                k_top_crm=state.k_top_crm,
                buoy_flux_sfc=buoy_i, m_org=morg_i,
            )
        else:
            assert pa_all is not None and sa_all is not None and pb_all is not None and sb_all is not None
            # Exact train-inference parity: evaluate nonlinear closure on head_a while keeping
            # |head_a - head_b| for epistemic uncertainty (avoiding Jensen logit-averaging bias).
            out_d = apply_exact_conservation_closure(
                pa_all, sa_all, rho_i, dz_i, ex_i, ts_i, thm_i, qn_i,
                qp_i, qc_i, qi_i, u_i, v_i, shf_i, evap_i, tx_i, ty_i, dt, want_flux=want_flux,
                k_top_crm=state.k_top_crm,
                buoy_flux_sfc=buoy_i, m_org=morg_i,
            )
            unc_v = (pa_all - pb_all).abs().reshape(n_s, -1).mean(dim=-1) + (sa_all - sb_all).abs().mean(dim=1)
        res = [
            out_d["theta_m"], out_d["q_n"], out_d["q_p"], out_d["q_v"], out_d["q_c"], out_d["q_i"],
            out_d["u"], out_d["v"], out_d["f_cld"],
            out_d["precip_rain"], out_d["precip_snow"], out_d["f_prec"],
            unc_v,
        ]
        if sc_all is not None and sp_all is not None and dt_cp_all is not None and dq_cp_all is not None and ug_all is not None:
            res.extend([sc_all, sp_all, dt_cp_all, dq_cp_all, ug_all])
        if want_flux:
            res.append(out_d["water_flux"])
        return res

    live_in = [
        x_stu, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
        qp_pre, qc_pre, qi_pre, u_pre, v_pre, shf, evap, tau_x, tau_y,
        buoy_in, morg_in,
    ]
    if want_sp and sub_maps_stu is not None:
        live_in.append(sub_maps_stu)

    if use_cuda_graph and can_use_cuda_graph(dev):
        g_key = (
            "crm_ml_predict",
            get_obj_cuda_graph_uid(infer_net),
            n_s,
            nz,
            int(x_stu.shape[1]),
            bool(want_sp),
            tuple(sub_maps_stu.shape) if (want_sp and sub_maps_stu is not None) else (),
            round(float(dt), 6),
            int(chunk_size),
            bool(want_flux),
            int(state.k_top_crm) if state.k_top_crm is not None else -1,
        )
        res_t = run_cuda_graph_cached(g_key, live_in, _pred_core, warmup_calls=0, clone_outputs=False, pool_tag="crm_ml_predict")
    else:
        res_t = _pred_core(live_in)

    n_res = len(res_t) - int(want_flux)
    out = {
        "theta_m": res_t[0],
        "q_n": res_t[1],
        "q_p": res_t[2],
        "q_v": res_t[3],
        "q_c": res_t[4],
        "q_i": res_t[5],
        "u": res_t[6],
        "v": res_t[7],
        "f_cld": res_t[8],
        "precip_rain": res_t[9],
        "precip_snow": res_t[10],
        "f_prec": res_t[11],
    }
    if n_res > 13:
        out["score_cld"] = res_t[13]
        out["score_prec"] = res_t[14]
        out["dthm_cp"] = res_t[15]
        out["dqv_cp"] = res_t[16]
        out["u_gust"] = res_t[17]
    if want_flux:
        out["water_flux"] = res_t[-1]
    return out, res_t[12]


def pack_teacher_context_and_targets(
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
    thm_post: torch.Tensor,
    qn_post: torch.Tensor,
    qp_post: torch.Tensor,
    qc_post: torch.Tensor,
    qi_post: torch.Tensor,
    u_post: torch.Tensor,
    v_post: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    f_cld_tgt: torch.Tensor,
    f_prec_tgt: torch.Tensor,
    buoy_flux_sfc: torch.Tensor | None = None,
    m_org: torch.Tensor | None = None,
    rho_post: torch.Tensor | None = None,
    q_out_plume_tgt: torch.Tensor | None = None,
    q_out_tot_tgt: torch.Tensor | None = None,
    m_up_tgt: torch.Tensor | None = None,
    q_precip_net_tgt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack teacher CRM physics context and post-CRM targets (including subgrid `f_cld`, `f_prec`).

    When `rho_post` is provided, rescale water-mass targets onto static `rho_d` (`rho_pre`) via
    `rho_post / rho_d` so `sum(rho_d * dz * (q_n + q_p)) + P * dt` conserves total column water
    identically against the static-density Student closure (preserving `q_c + q_i <= q_n`).
    When `q_out_plume_tgt`, `q_out_tot_tgt`, and `m_up_tgt` are all supplied, packs 11 profile
    target channels (`[B, 11, nz]`), or 12 channels (`[B, 12, nz]`) when `q_precip_net_tgt` is
    also provided; otherwise packs 8 channels (`[B, 8, nz]`).
    """
    ctx_p = torch.stack([
        rho_d, dz_c, exner, thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre, u_pre, v_pre,
    ], dim=0).permute(2, 0, 1).contiguous()
    buoy_c = buoy_flux_sfc if buoy_flux_sfc is not None else torch.zeros_like(temp_sfc)
    morg_c = torch.clamp(m_org, min=0.0, max=1.0) if m_org is not None else torch.zeros_like(temp_sfc)
    ctx_s = torch.stack([temp_sfc, shf, evap, tau_x, tau_y, buoy_c, morg_c], dim=1).contiguous()
    qn_tgt, qp_tgt, qc_tgt, qi_tgt = qn_post, qp_post, qc_post, qi_post
    r_sc = None
    if rho_post is not None:
        r_sc = torch.clamp(rho_post, min=1.0e-8) / torch.clamp(rho_d, min=1.0e-8)
        qn_tgt = qn_tgt * r_sc
        qp_tgt = qp_tgt * r_sc
        qc_tgt = qc_tgt * r_sc
        qi_tgt = qi_tgt * r_sc
    tgt_list = [thm_post, qn_tgt, qp_tgt, qc_tgt, qi_tgt, u_post, v_post, f_cld_tgt]
    if q_out_plume_tgt is not None and q_out_tot_tgt is not None and m_up_tgt is not None:
        qp_pl_t = q_out_plume_tgt * r_sc if r_sc is not None else q_out_plume_tgt
        qp_tot_t = q_out_tot_tgt * r_sc if r_sc is not None else q_out_tot_tgt
        tgt_list.extend([qp_pl_t, qp_tot_t, m_up_tgt])
        if q_precip_net_tgt is not None:
            qp_net_t = q_precip_net_tgt * r_sc if r_sc is not None else q_precip_net_tgt
            tgt_list.append(qp_net_t)
    tgt_p = torch.stack(tgt_list, dim=0).permute(2, 0, 1).contiguous()
    tgt_s = torch.stack([precip_rain, precip_snow, f_prec_tgt], dim=1).contiguous()
    return ctx_p, ctx_s, tgt_p, tgt_s


# ---------------------------------------------------------------------------
# 4b. Pre-Update Shadow Student-on-Teacher Divergence Diagnostics (Host + Land)
# ---------------------------------------------------------------------------
CRM_SHADOW_KEYS: tuple[str, ...] = (
    "atm_rmse_thm_k",
    "atm_bias_thm_k",
    "atm_rmse_qn_gkg",
    "atm_bias_qn_gkg",
    "atm_rmse_qci_gkg",
    "atm_rmse_fcld",
    "atm_rmse_uv_ms",
    "atm_rmse_prec_mmd",
    "atm_bias_prec_mmd",
    "atm_corr_prec",
    "atm_unc_mean",
    "sfc_rmse_thm0_k",
    "sfc_bias_thm0_k",
    "sfc_rmse_qv0_gkg",
    "sfc_bias_qv0_gkg",
    "sfc_rmse_wind0_ms",
    "sfc_bias_wind0_ms",
    "sfc_rmse_prec_mmd",
    "sfc_bias_prec_mmd",
    "sfc_corr_prec_anom",
    "sfc_n_land_tiles",
)

RAD_SHADOW_KEYS: tuple[str, ...] = (
    "rad_rmse_olr_wm2",
    "rad_bias_olr_wm2",
    "rad_rmse_asr_wm2",
    "rad_bias_asr_wm2",
    "rad_rmse_qrad_kd",
    "rad_bias_qrad_kd",
    "rad_unc_mean",
    "sfc_rad_rmse_swdn_wm2",
    "sfc_rad_bias_swdn_wm2",
    "sfc_rad_rmse_par_wm2",
    "sfc_rad_rmse_lwd_wm2",
    "sfc_rad_bias_lwd_wm2",
    "sfc_rad_n_land",
)


@torch.no_grad()
def _pearson_corr_1d(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-sync Pearson correlation on GPU with safe zero-variance guard."""
    if mask is not None:
        w = mask.to(dtype=a.dtype)
        cnt = torch.clamp(w.sum(), min=1.0)
        ma = (a * w).sum() / cnt
        mb = (b * w).sum() / cnt
        da = (a - ma) * w
        db = (b - mb) * w
    else:
        da = a - a.mean()
        db = b - b.mean()
    va = (da * da).sum()
    vb = (db * db).sum()
    denom = torch.sqrt(torch.clamp(va * vb, min=1.0e-12))
    return torch.where((va > 1.0e-12) & (vb > 1.0e-12), torch.clamp((da * db).sum() / denom, -1.0, 1.0), torch.zeros_like(va))


@torch.no_grad()
def evaluate_crm_shadow_on_teachers(
    state: CRMSelfDistillState,
    x_t: torch.Tensor,               # [N_t, d_in]
    rho_d: torch.Tensor,             # [nz, N_t]
    dz_c: torch.Tensor,              # [nz, N_t]
    exner: torch.Tensor,             # [nz, N_t]
    temp_sfc: torch.Tensor,          # [N_t]
    thm_post_ls: torch.Tensor,       # [nz, N_t]
    qn_post_ls: torch.Tensor,        # [nz, N_t]
    qp_pre: torch.Tensor,            # [nz, N_t]
    qc_pre: torch.Tensor,            # [nz, N_t]
    qi_pre: torch.Tensor,            # [nz, N_t]
    u_pre: torch.Tensor,             # [nz, N_t]
    v_pre: torch.Tensor,             # [nz, N_t]
    shf: torch.Tensor,               # [N_t]
    evap: torch.Tensor,              # [N_t]
    tau_x: torch.Tensor,             # [N_t]
    tau_y: torch.Tensor,             # [N_t]
    dt: float,
    *,
    thm_t_post: torch.Tensor,        # [nz, N_t] teacher host-mean post-CRM theta_m
    qn_t_post: torch.Tensor,         # [nz, N_t]
    qc_t_post: torch.Tensor,         # [nz, N_t]
    qi_t_post: torch.Tensor,         # [nz, N_t]
    u_t_post: torch.Tensor,          # [nz, N_t]
    v_t_post: torch.Tensor,          # [nz, N_t]
    rain_t_cell: torch.Tensor,       # [N_t] [kg m^-2 s^-1]
    snow_t_cell: torch.Tensor,       # [N_t] [kg m^-2 s^-1]
    f_cld_t: torch.Tensor,           # [nz, N_t]
    sub_maps_t: torch.Tensor | None = None,      # [N_t, 8, ny_t, nx_t]
    rain_t_tile: torch.Tensor | None = None,     # [N_t, ny_t, nx_t] [kg m^-2 s^-1]
    snow_t_tile: torch.Tensor | None = None,     # [N_t, ny_t, nx_t] [kg m^-2 s^-1]
    thm0_t_tile: torch.Tensor | None = None,     # [N_t, ny_t, nx_t] [K]
    qv0_t_tile: torch.Tensor | None = None,      # [N_t, ny_t, nx_t] [kg kg^-1]
    wind0_t_tile: torch.Tensor | None = None,    # [N_t, ny_t, nx_t] [m s^-1]
    land_mask_tile: torch.Tensor | None = None,  # [N_t, ny_t, nx_t] float/bool (1=land)
    shf_tile: torch.Tensor | None = None,        # [N_t, ny_t, nx_t]
    evap_tile: torch.Tensor | None = None,       # [N_t, ny_t, nx_t]
    t_cell_idx: torch.Tensor | None = None,      # [N_t] int64 host cell indices for spatial map accumulation
    step_count: int = 0,
    max_eval_cols: int = 512,
    buoy_flux_sfc: torch.Tensor | None = None,   # [N_t] surface kinematic buoyancy flux [m^2 s^-3]
    m_org: torch.Tensor | None = None,           # [N_t] SCVT-advected convective organization index [0, 1]
    valid_mask: torch.Tensor | None = None,      # [N_t] bool mask excluding rolled-back teacher slots
) -> None:
    """Evaluate the pre-update CRM student in shadow mode on active teacher columns (zero CPU-GPU sync).

    Computes both Host-Atmosphere coupling divergence (`atm_*`) and Land-Surface tile coupling
    divergence (`sfc_*`) strictly BEFORE `train_student_online`, giving an unbiased prequential
    out-of-sample measure of ML-vs-physical CRM agreement (AOBA Formulation Eqs. 8.17-8.18).
    """
    n_t = int(x_t.shape[0])
    if n_t == 0:
        return
    if n_t > max_eval_cols:
        step_s = max(n_t // max_eval_cols, 1)
        sl = slice(0, n_t, step_s)
        x_t = x_t[sl]
        rho_d = rho_d[:, sl]
        dz_c = dz_c[:, sl]
        exner = exner[:, sl]
        temp_sfc = temp_sfc[sl]
        thm_post_ls = thm_post_ls[:, sl]
        qn_post_ls = qn_post_ls[:, sl]
        qp_pre = qp_pre[:, sl]
        qc_pre = qc_pre[:, sl]
        qi_pre = qi_pre[:, sl]
        u_pre = u_pre[:, sl]
        v_pre = v_pre[:, sl]
        shf = shf[sl]
        evap = evap[sl]
        tau_x = tau_x[sl]
        tau_y = tau_y[sl]
        thm_t_post = thm_t_post[:, sl]
        qn_t_post = qn_t_post[:, sl]
        qc_t_post = qc_t_post[:, sl]
        qi_t_post = qi_t_post[:, sl]
        u_t_post = u_t_post[:, sl]
        v_t_post = v_t_post[:, sl]
        rain_t_cell = rain_t_cell[sl]
        snow_t_cell = snow_t_cell[sl]
        f_cld_t = f_cld_t[:, sl]
        if sub_maps_t is not None:
            sub_maps_t = sub_maps_t[sl]
        if rain_t_tile is not None:
            rain_t_tile = rain_t_tile[sl]
        if snow_t_tile is not None:
            snow_t_tile = snow_t_tile[sl]
        if thm0_t_tile is not None:
            thm0_t_tile = thm0_t_tile[sl]
        if qv0_t_tile is not None:
            qv0_t_tile = qv0_t_tile[sl]
        if wind0_t_tile is not None:
            wind0_t_tile = wind0_t_tile[sl]
        if land_mask_tile is not None:
            land_mask_tile = land_mask_tile[sl]
        if shf_tile is not None:
            shf_tile = shf_tile[sl]
        if evap_tile is not None:
            evap_tile = evap_tile[sl]
        if t_cell_idx is not None:
            t_cell_idx = t_cell_idx[sl]
        if buoy_flux_sfc is not None:
            buoy_flux_sfc = buoy_flux_sfc[sl]
        if m_org is not None:
            m_org = m_org[sl]
        if valid_mask is not None:
            valid_mask = valid_mask[sl]
        n_t = int(x_t.shape[0])

    _do_map = (t_cell_idx is not None and int(t_cell_idx.numel()) == n_t)
    if _do_map:
        dev_m = x_t.device
        if state.shadow_map_sum is None or state.shadow_map_sum.shape != (5, state.n_cells):
            state.shadow_map_sum = torch.zeros((5, state.n_cells), device=dev_m, dtype=torch.float32)
            state.shadow_map_cnt = torch.zeros((2, state.n_cells), device=dev_m, dtype=torch.float32)
        assert state.shadow_map_sum is not None and state.shadow_map_cnt is not None

    def _shadow_eval_core(
        x_t_i: torch.Tensor,
        rho_d_i: torch.Tensor,
        dz_c_i: torch.Tensor,
        exner_i: torch.Tensor,
        temp_sfc_i: torch.Tensor,
        thm_post_ls_i: torch.Tensor,
        qn_post_ls_i: torch.Tensor,
        qp_pre_i: torch.Tensor,
        qc_pre_i: torch.Tensor,
        qi_pre_i: torch.Tensor,
        u_pre_i: torch.Tensor,
        v_pre_i: torch.Tensor,
        shf_i: torch.Tensor,
        evap_i: torch.Tensor,
        tau_x_i: torch.Tensor,
        tau_y_i: torch.Tensor,
        thm_t_post_i: torch.Tensor,
        qn_t_post_i: torch.Tensor,
        qc_t_post_i: torch.Tensor,
        qi_t_post_i: torch.Tensor,
        u_t_post_i: torch.Tensor,
        v_t_post_i: torch.Tensor,
        rain_t_cell_i: torch.Tensor,
        snow_t_cell_i: torch.Tensor,
        f_cld_t_i: torch.Tensor,
        sub_maps_t_i: torch.Tensor | None,
        rain_t_tile_i: torch.Tensor | None,
        snow_t_tile_i: torch.Tensor | None,
        thm0_t_tile_i: torch.Tensor | None,
        qv0_t_tile_i: torch.Tensor | None,
        wind0_t_tile_i: torch.Tensor | None,
        land_mask_tile_i: torch.Tensor | None,
        shf_tile_i: torch.Tensor | None,
        evap_tile_i: torch.Tensor | None,
        t_cell_idx_i: torch.Tensor | None,
        buoy_flux_sfc_i: torch.Tensor | None,
        m_org_i: torch.Tensor | None,
        valid_mask_i: torch.Tensor | None,
        smap_sum_in: torch.Tensor | None,
        smap_cnt_in: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        stu_out, stu_unc = predict_student_columns(
            state, x_t_i, rho_d_i, dz_c_i, exner_i, temp_sfc_i,
            thm_post_ls_i, qn_post_ls_i, qp_pre_i, qc_pre_i, qi_pre_i, u_pre_i, v_pre_i,
            shf_i, evap_i, tau_x_i, tau_y_i, dt,
            sub_maps_stu=sub_maps_t_i,
            use_cuda_graph=False,
            buoy_flux_sfc=buoy_flux_sfc_i,
            m_org=m_org_i,
        )

        # --- 1. Host Atmosphere coupling fidelity (mass-weighted column metrics) ---
        dm = torch.clamp(rho_d_i * dz_c_i, min=1.0e-6)
        if valid_mask_i is not None:
            vm_1d = valid_mask_i.to(device=dm.device, dtype=dm.dtype).reshape(-1)
            vm_sum = vm_1d.sum()
            has_vm = vm_sum >= 0.5
            vm_eff = torch.where(has_vm, vm_1d, torch.ones_like(vm_1d))
            inv_vm = 1.0 / torch.clamp(vm_eff.sum(), min=1.0)
        else:
            vm_1d = torch.ones((n_t,), device=dm.device, dtype=dm.dtype)
            has_vm = torch.ones((), device=dm.device, dtype=torch.bool)
            vm_eff = vm_1d
            inv_vm = 1.0 / max(float(n_t), 1.0)
        dm_v = dm * vm_eff.unsqueeze(0)
        w_m = dm_v / torch.clamp(dm_v.sum(), min=1.0e-6)

        d_thm = stu_out["theta_m"] - thm_t_post_i
        atm_rmse_thm = torch.sqrt(torch.clamp((w_m * d_thm * d_thm).sum(), min=0.0))
        atm_bias_thm = (w_m * d_thm).sum()

        d_qn = (stu_out["q_n"] - qn_t_post_i) * 1.0e3
        atm_rmse_qn = torch.sqrt(torch.clamp((w_m * d_qn * d_qn).sum(), min=0.0))
        atm_bias_qn = (w_m * d_qn).sum()

        d_qci = ((stu_out["q_c"] + stu_out["q_i"]) - (qc_t_post_i + qi_t_post_i)) * 1.0e3
        atm_rmse_qci = torch.sqrt(torch.clamp((w_m * d_qci * d_qci).sum(), min=0.0))

        d_fcld = stu_out["f_cld"] - f_cld_t_i
        atm_rmse_fcld = torch.sqrt(torch.clamp(((d_fcld * d_fcld).mean(dim=0) * vm_eff).sum() * inv_vm, min=0.0))

        d_u = stu_out["u"] - u_t_post_i
        d_v = stu_out["v"] - v_t_post_i
        atm_rmse_uv = torch.sqrt(torch.clamp(0.5 * (w_m * (d_u * d_u + d_v * d_v)).sum(), min=0.0))

        p_stu_c = (stu_out["precip_rain"] + stu_out["precip_snow"]) * C.SECONDS_PER_DAY
        p_tea_c = (rain_t_cell_i + snow_t_cell_i) * C.SECONDS_PER_DAY
        d_pc = p_stu_c - p_tea_c
        atm_rmse_prec = torch.sqrt(torch.clamp((d_pc * d_pc * vm_eff).sum() * inv_vm, min=0.0))
        atm_bias_prec = (d_pc * vm_eff).sum() * inv_vm
        atm_corr_prec = _pearson_corr_1d(p_stu_c, p_tea_c, mask=(vm_eff if valid_mask_i is not None else None))
        atm_unc_mean = (stu_unc * vm_eff).sum() * inv_vm

        # --- 2. Land-Surface tile coupling fidelity (reconstructing exact MAML tile forcing) ---
        if rain_t_tile_i is not None and snow_t_tile_i is not None and thm0_t_tile_i is not None and qv0_t_tile_i is not None:
            ny_t, nx_t = int(rain_t_tile_i.shape[-2]), int(rain_t_tile_i.shape[-1])
            n_sub = ny_t * nx_t
            p_tea_tile = (rain_t_tile_i + snow_t_tile_i) * C.SECONDS_PER_DAY  # [N_t, ny_t, nx_t]

            if n_sub > 1:
                f_p_eff = torch.clamp(stu_out["f_prec"], min=1.0 / float(n_sub), max=1.0)
                fp_n = (f_p_eff * float(n_sub)).view(n_t, 1)
                sc_p = stu_out.get("score_prec", stu_out.get("score_cld"))
                if sc_p is not None:
                    ks = sc_p.reshape(n_t, n_sub)
                    order = torch.argsort(ks, dim=-1, descending=True)
                    ranks = torch.empty_like(ks)
                    ranks.scatter_(1, order, torch.arange(n_sub, device=ks.device, dtype=ks.dtype).unsqueeze(0).expand(n_t, -1))
                else:
                    ranks = torch.arange(n_sub, device=p_stu_c.device, dtype=p_stu_c.dtype).unsqueeze(0).expand(n_t, -1)
                wp = torch.clamp(fp_n - ranks, 0.0, 1.0)
                m_p = wp / torch.clamp(wp.mean(dim=-1, keepdim=True), min=1.0e-6)
                p_stu_tile = (p_stu_c.unsqueeze(1) * m_p).reshape(n_t, ny_t, nx_t)

                dthm_cp = stu_out.get("dthm_cp")
                dqv_cp = stu_out.get("dqv_cp")
                if dthm_cp is not None and dqv_cp is not None:
                    dt_v = torch.clamp(dthm_cp, -8.0, 8.0)
                    dq_v = torch.clamp(dqv_cp, -6.0e-3, 6.0e-3)
                elif shf_tile_i is not None and evap_tile_i is not None:
                    dm0 = torch.clamp(rho_d_i[0] * dz_c_i[0], min=1.0).view(n_t, 1, 1)
                    ex0 = torch.clamp(exner_i[0], min=0.1).view(n_t, 1, 1)
                    dt_v = torch.clamp((shf_tile_i - shf_tile_i.mean(dim=(-2, -1), keepdim=True)) * (dt / (C.CP_D * dm0 * ex0)), -3.0, 3.0)
                    dq_v = torch.clamp((evap_tile_i - evap_tile_i.mean(dim=(-2, -1), keepdim=True)) * (dt / dm0), -2.0e-3, 2.0e-3)
                else:
                    dt_v = torch.zeros_like(thm0_t_tile_i)
                    dq_v = torch.zeros_like(qv0_t_tile_i)
                dthm_anom = dt_v - dt_v.mean(dim=(-2, -1), keepdim=True)
                dqv_anom = dq_v - dq_v.mean(dim=(-2, -1), keepdim=True)
                thm0_stu_tile = stu_out["theta_m"][0].view(n_t, 1, 1) + dthm_anom
                qv0_base = stu_out["q_v"][0].view(n_t, 1, 1)
                qv_cand = torch.clamp(qv0_base + dqv_anom, min=0.0)
                qcm = qv_cand.mean(dim=(-2, -1), keepdim=True)
                qv0_stu_tile = torch.where(qcm > 1.0e-10, qv_cand * (qv0_base / torch.clamp(qcm, min=1.0e-10)), qv0_base.expand_as(qv_cand))
                u_gust = stu_out.get("u_gust")
                w0_base = torch.hypot(stu_out["u"][0], stu_out["v"][0]).view(n_t, 1, 1)
                wind0_stu_tile = torch.hypot(w0_base, torch.clamp(u_gust, min=0.0)) if u_gust is not None else w0_base
            else:
                p_stu_tile = p_stu_c.view(n_t, 1, 1)
                thm0_stu_tile = stu_out["theta_m"][0].view(n_t, 1, 1)
                qv0_stu_tile = stu_out["q_v"][0].view(n_t, 1, 1)
                wind0_stu_tile = torch.hypot(stu_out["u"][0], stu_out["v"][0]).view(n_t, 1, 1)

            if land_mask_tile_i is not None:
                lm_raw = (land_mask_tile_i > 0.5).to(dtype=thm0_stu_tile.dtype) * vm_eff.view(n_t, 1, 1)
                n_land = lm_raw.sum()
                lm = torch.where(n_land > 0.5, lm_raw, vm_eff.view(n_t, 1, 1).expand_as(thm0_stu_tile))
            else:
                lm = vm_eff.view(n_t, 1, 1).expand_as(thm0_stu_tile)
                n_land = lm.sum()
            w_l = lm / torch.clamp(lm.sum(), min=1.0)

            d_th0 = thm0_stu_tile - thm0_t_tile_i
            sfc_rmse_thm0 = torch.sqrt(torch.clamp((w_l * d_th0 * d_th0).sum(), min=0.0))
            sfc_bias_thm0 = (w_l * d_th0).sum()

            d_qv0 = (qv0_stu_tile - qv0_t_tile_i) * 1.0e3
            sfc_rmse_qv0 = torch.sqrt(torch.clamp((w_l * d_qv0 * d_qv0).sum(), min=0.0))
            sfc_bias_qv0 = (w_l * d_qv0).sum()

            if wind0_t_tile_i is not None:
                d_w0 = wind0_stu_tile - wind0_t_tile_i
                sfc_rmse_wind0 = torch.sqrt(torch.clamp((w_l * d_w0 * d_w0).sum(), min=0.0))
                sfc_bias_wind0 = (w_l * d_w0).sum()
            else:
                sfc_rmse_wind0 = torch.zeros_like(sfc_rmse_thm0)
                sfc_bias_wind0 = torch.zeros_like(sfc_bias_thm0)

            d_pt = p_stu_tile - p_tea_tile
            sfc_rmse_prec = torch.sqrt(torch.clamp((w_l * d_pt * d_pt).sum(), min=0.0))
            sfc_bias_prec = (w_l * d_pt).sum()

            if n_sub > 1:
                ps_an = (p_stu_tile - p_stu_tile.mean(dim=(-2, -1), keepdim=True)).reshape(-1)
                pt_an = (p_tea_tile - p_tea_tile.mean(dim=(-2, -1), keepdim=True)).reshape(-1)
                sfc_corr_prec_anom = _pearson_corr_1d(ps_an, pt_an, mask=lm.reshape(-1))
            else:
                sfc_corr_prec_anom = atm_corr_prec
        else:
            z0 = torch.zeros_like(atm_rmse_thm)
            sfc_rmse_thm0 = sfc_bias_thm0 = z0
            sfc_rmse_qv0 = sfc_bias_qv0 = z0
            sfc_rmse_wind0 = sfc_bias_wind0 = z0
            sfc_rmse_prec = atm_rmse_prec
            sfc_bias_prec = atm_bias_prec
            sfc_corr_prec_anom = atm_corr_prec
            n_land = torch.zeros_like(atm_rmse_thm)
            d_th0 = d_pt = None

        metrics_gpu = torch.stack([
            atm_rmse_thm, atm_bias_thm,
            atm_rmse_qn, atm_bias_qn,
            atm_rmse_qci, atm_rmse_fcld,
            atm_rmse_uv,
            atm_rmse_prec, atm_bias_prec, atm_corr_prec,
            atm_unc_mean,
            sfc_rmse_thm0, sfc_bias_thm0,
            sfc_rmse_qv0, sfc_bias_qv0,
            sfc_rmse_wind0, sfc_bias_wind0,
            sfc_rmse_prec, sfc_bias_prec, sfc_corr_prec_anom,
            n_land,
        ])

        if _do_map:
            assert smap_sum_in is not None and smap_cnt_in is not None and t_cell_idx_i is not None
            dev_loc = d_thm.device
            smap_sum = smap_sum_in.clone()
            smap_cnt = smap_cnt_in.clone()
            dm_col = dm / torch.clamp(dm.sum(dim=0, keepdim=True), min=1.0e-6)
            col_dthm = torch.sqrt(torch.clamp((dm_col * d_thm * d_thm).sum(dim=0), min=0.0)).float()
            col_dprec = d_pc.abs().float()
            col_unc = stu_unc.float()
            idx_l = t_cell_idx_i.to(device=dev_loc, dtype=torch.int64)
            ones_c = vm_1d.to(dtype=torch.float32) if valid_mask_i is not None else torch.ones((n_t,), device=dev_loc, dtype=torch.float32)
            smap_sum[0].index_add_(0, idx_l, col_dthm * ones_c)
            smap_sum[1].index_add_(0, idx_l, col_dprec * ones_c)
            smap_sum[2].index_add_(0, idx_l, col_unc * ones_c)
            smap_cnt[0].index_add_(0, idx_l, ones_c)
            if (
                rain_t_tile_i is not None
                and snow_t_tile_i is not None
                and thm0_t_tile_i is not None
                and qv0_t_tile_i is not None
                and d_th0 is not None
                and d_pt is not None
            ):
                lm_cell = (land_mask_tile_i > 0.5).to(torch.float32) if land_mask_tile_i is not None else torch.ones_like(thm0_t_tile_i, dtype=torch.float32)
                lcnt_c = lm_cell.sum(dim=(-2, -1))
                has_l = (lcnt_c > 0.5).to(torch.float32) * ones_c
                wl_c = lm_cell / torch.clamp(lcnt_c.view(n_t, 1, 1), min=1.0)
                col_lth0 = torch.sqrt(torch.clamp((wl_c * d_th0 * d_th0).sum(dim=(-2, -1)), min=0.0)).float() * has_l
                col_lp = torch.sqrt(torch.clamp((wl_c * d_pt * d_pt).sum(dim=(-2, -1)), min=0.0)).float() * has_l
                smap_sum[3].index_add_(0, idx_l, col_lth0)
                smap_sum[4].index_add_(0, idx_l, col_lp)
                smap_cnt[1].index_add_(0, idx_l, has_l)
            return [metrics_gpu, smap_sum, smap_cnt]
        return [metrics_gpu]

    if can_use_cuda_graph(x_t.device) and n_t <= 64:
        live_in: list[torch.Tensor] = [
            x_t, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre,
            u_pre, v_pre, shf, evap, tau_x, tau_y,
            thm_t_post, qn_t_post, qc_t_post, qi_t_post, u_t_post, v_t_post,
            rain_t_cell, snow_t_cell, f_cld_t,
        ]
        opt_pairs: list[tuple[str, torch.Tensor | None]] = [
            ("sub_maps_t", sub_maps_t),
            ("rain_t_tile", rain_t_tile),
            ("snow_t_tile", snow_t_tile),
            ("thm0_t_tile", thm0_t_tile),
            ("qv0_t_tile", qv0_t_tile),
            ("wind0_t_tile", wind0_t_tile),
            ("land_mask_tile", land_mask_tile),
            ("shf_tile", shf_tile),
            ("evap_tile", evap_tile),
            ("t_cell_idx", t_cell_idx if _do_map else None),
            ("buoy_flux_sfc", buoy_flux_sfc),
            ("m_org", m_org),
            ("valid_mask", valid_mask),
            ("smap_sum", state.shadow_map_sum if _do_map else None),
            ("smap_cnt", state.shadow_map_cnt if _do_map else None),
        ]
        for _, tv in opt_pairs:
            if tv is not None:
                live_in.append(tv)

        use_ema_sh = (state.ema_net is not None) and (int(state.steps_seen) >= int(state.warmup_steps))
        infer_net = state.ema_net if use_ema_sh else state.net
        g_key = (
            "crm_shadow_eval",
            get_obj_cuda_graph_uid(state),
            get_obj_cuda_graph_uid(infer_net),
            bool(use_ema_sh),
            n_t,
            int(x_t.shape[1]),
            int(rho_d.shape[0]),
            int(dz_c.shape[1]),
            round(float(dt), 6),
            tuple(sub_maps_t.shape) if sub_maps_t is not None else None,
            tuple(rain_t_tile.shape) if rain_t_tile is not None else None,
            snow_t_tile is not None,
            thm0_t_tile is not None,
            qv0_t_tile is not None,
            wind0_t_tile is not None,
            land_mask_tile is not None,
            shf_tile is not None,
            evap_tile is not None,
            _do_map,
            buoy_flux_sfc is not None,
            m_org is not None,
            valid_mask is not None,
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            p = 25
            opt_out: dict[str, torch.Tensor | None] = {}
            for name, tv in opt_pairs:
                if tv is not None:
                    opt_out[name] = inp[p]
                    p += 1
                else:
                    opt_out[name] = None
            return _shadow_eval_core(
                inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6], inp[7], inp[8], inp[9],
                inp[10], inp[11], inp[12], inp[13], inp[14], inp[15],
                inp[16], inp[17], inp[18], inp[19], inp[20], inp[21],
                inp[22], inp[23], inp[24],
                opt_out["sub_maps_t"], opt_out["rain_t_tile"], opt_out["snow_t_tile"],
                opt_out["thm0_t_tile"], opt_out["qv0_t_tile"], opt_out["wind0_t_tile"],
                opt_out["land_mask_tile"], opt_out["shf_tile"], opt_out["evap_tile"],
                opt_out["t_cell_idx"], opt_out["buoy_flux_sfc"], opt_out["m_org"],
                opt_out["valid_mask"],
                opt_out["smap_sum"], opt_out["smap_cnt"],
            )

        res_sh = run_cuda_graph_cached(
            g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=False,
            suppress_inner_graphs=True, pool_tag="crm_shadow_eval",
        )
    else:
        res_sh = _shadow_eval_core(
            x_t, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls, qp_pre, qc_pre, qi_pre,
            u_pre, v_pre, shf, evap, tau_x, tau_y,
            thm_t_post, qn_t_post, qc_t_post, qi_t_post, u_t_post, v_t_post,
            rain_t_cell, snow_t_cell, f_cld_t,
            sub_maps_t, rain_t_tile, snow_t_tile, thm0_t_tile, qv0_t_tile, wind0_t_tile,
            land_mask_tile, shf_tile, evap_tile,
            t_cell_idx if _do_map else None, buoy_flux_sfc, m_org,
            valid_mask,
            state.shadow_map_sum if _do_map else None,
            state.shadow_map_cnt if _do_map else None,
        )

    if valid_mask is not None and state.shadow_metrics_gpu is not None:
        _has_vm_any = valid_mask.to(device=res_sh[0].device, dtype=torch.bool).any()
        state.shadow_metrics_gpu = torch.where(_has_vm_any, res_sh[0], state.shadow_metrics_gpu).clone()
    else:
        state.shadow_metrics_gpu = res_sh[0].clone()
    state.shadow_step = int(step_count)
    if _do_map:
        state.shadow_map_sum = res_sh[1]
        state.shadow_map_cnt = res_sh[2]


@torch.no_grad()
def evaluate_rad_shadow_on_teachers(
    state: RadSelfDistillState,
    x_rt: torch.Tensor,              # [M_t, d_in]
    cp_rt: torch.Tensor,             # [nz, M_t]
    s_inc_rt: torch.Tensor,          # [M_t]
    alb_vd: torch.Tensor,            # [M_t]
    alb_vf: torch.Tensor,            # [M_t]
    alb_nd: torch.Tensor,            # [M_t]
    alb_nf: torch.Tensor,            # [M_t]
    emiss_sfc: torch.Tensor,         # [M_t]
    t_sfc: torch.Tensor,             # [M_t]
    *,
    q_rad_t: torch.Tensor,           # [nz, M_t] [K s^-1]
    sw1d_t: torch.Tensor,            # [M_t] [W m^-2]
    sw1f_t: torch.Tensor,            # [M_t] [W m^-2]
    sw2d_t: torch.Tensor,            # [M_t] [W m^-2]
    sw2f_t: torch.Tensor,            # [M_t] [W m^-2]
    lwd_t: torch.Tensor,             # [M_t] [W m^-2]
    olr_t: torch.Tensor,             # [M_t] [W m^-2]
    asr_t: torch.Tensor,             # [M_t] [W m^-2]
    land_mask_sub: torch.Tensor | None = None,  # [M_t] float/bool (1=land)
    t_cell_idx_sub: torch.Tensor | None = None, # [M_t] int64 host cell indices for spatial map accumulation
    step_count: int = 0,
    max_eval_cols: int = 2048,
    mu0: torch.Tensor | None = None,
    is_strat: torch.Tensor | None = None,  # [M_t] bool/float spatially stratified mask (excludes OOD tails)
) -> None:
    """Evaluate the pre-update radiation student in shadow mode on teacher RRTMGP/CKD subcolumns.

    Measures both Host-Atmosphere radiative fidelity (`rad_*`: OLR, ASR, column heating `Q_rad`)
    and Land-Surface radiative forcing fidelity (`sfc_rad_*`: downward SW, PAR, downward LW)
    strictly BEFORE `train_rad_student_online` (zero CPU-GPU sync).
    """
    m_t = int(x_rt.shape[0])
    if m_t == 0:
        return
    if m_t > max_eval_cols:
        step_s = max(m_t // max_eval_cols, 1)
        sl = slice(0, m_t, step_s)
        x_rt = x_rt[sl]
        cp_rt = cp_rt[:, sl]
        s_inc_rt = s_inc_rt[sl]
        alb_vd, alb_vf, alb_nd, alb_nf = alb_vd[sl], alb_vf[sl], alb_nd[sl], alb_nf[sl]
        emiss_sfc, t_sfc = emiss_sfc[sl], t_sfc[sl]
        q_rad_t = q_rad_t[:, sl]
        sw1d_t, sw1f_t, sw2d_t, sw2f_t = sw1d_t[sl], sw1f_t[sl], sw2d_t[sl], sw2f_t[sl]
        lwd_t, olr_t, asr_t = lwd_t[sl], olr_t[sl], asr_t[sl]
        if land_mask_sub is not None:
            land_mask_sub = land_mask_sub[sl]
        if t_cell_idx_sub is not None:
            t_cell_idx_sub = t_cell_idx_sub[sl]
        if mu0 is not None:
            mu0 = mu0[sl]
        if is_strat is not None:
            is_strat = is_strat[sl]

    # Skip CUDA Graph capture because radiation shadow evaluation runs on varying mature subcolumn counts (<= 2048)
    out_s, unc_s = predict_rad_student_columns(
        state, x_rt, cp_rt, s_inc_rt, alb_vd, alb_vf, alb_nd, alb_nf, emiss_sfc, t_sfc,
        mu0=mu0, use_cuda_graph=False,
    )

    # --- 1. Host Atmosphere radiative fidelity (TOA + cp-weighted column heating) ---
    d_olr = out_s["olr"] - olr_t
    d_asr = out_s["asr"] - asr_t
    if is_strat is not None:
        _sm_raw = (is_strat.to(device=d_olr.device, dtype=torch.bool)).to(d_olr.dtype)
        _sm_cnt = _sm_raw.sum()
        _w_st = torch.where(_sm_cnt > 0.5, _sm_raw / torch.clamp(_sm_cnt, min=1.0), torch.full_like(d_olr, 1.0 / max(int(d_olr.numel()), 1)))
    else:
        _w_st = torch.full_like(d_olr, 1.0 / max(int(d_olr.numel()), 1))
    rad_rmse_olr = torch.sqrt(torch.clamp((_w_st * d_olr * d_olr).sum(), min=0.0))
    rad_bias_olr = (_w_st * d_olr).sum()

    rad_rmse_asr = torch.sqrt(torch.clamp((_w_st * d_asr * d_asr).sum(), min=0.0))
    rad_bias_asr = (_w_st * d_asr).sum()

    w_cp = cp_rt / torch.clamp(cp_rt.sum(), min=1.0)
    d_qr = (out_s["q_rad"] - q_rad_t) * C.SECONDS_PER_DAY
    rad_rmse_qr = torch.sqrt(torch.clamp((w_cp * d_qr * d_qr).sum(), min=0.0))
    rad_bias_qr = (w_cp * d_qr).sum()
    rad_unc_mean = unc_s.mean()

    # --- 2. Land-Surface radiative forcing fidelity (SW_dn, PAR, LW_dn on land tiles) ---
    if land_mask_sub is not None:
        lm_raw = (land_mask_sub > 0.5).to(dtype=d_olr.dtype)
        n_land = lm_raw.sum()
        lm = torch.where(n_land > 0.5, lm_raw, torch.ones_like(lm_raw))
    else:
        lm = torch.ones_like(d_olr)
        n_land = lm.sum()
    w_l = lm / torch.clamp(lm.sum(), min=1.0)

    swdn_s = out_s["sw1_dir"] + out_s["sw1_dif"] + out_s["sw2_dir"] + out_s["sw2_dif"]
    swdn_t = sw1d_t + sw1f_t + sw2d_t + sw2f_t
    d_swdn = swdn_s - swdn_t
    sfc_rad_rmse_swdn = torch.sqrt(torch.clamp((w_l * d_swdn * d_swdn).sum(), min=0.0))
    sfc_rad_bias_swdn = (w_l * d_swdn).sum()

    d_par = C.PAR_FRAC_OF_SW1 * ((out_s["sw1_dir"] + out_s["sw1_dif"]) - (sw1d_t + sw1f_t))
    sfc_rad_rmse_par = torch.sqrt(torch.clamp((w_l * d_par * d_par).sum(), min=0.0))

    d_lwd = out_s["lw_dn"] - lwd_t
    sfc_rad_rmse_lwd = torch.sqrt(torch.clamp((w_l * d_lwd * d_lwd).sum(), min=0.0))
    sfc_rad_bias_lwd = (w_l * d_lwd).sum()

    state.shadow_metrics_gpu = torch.stack([
        rad_rmse_olr, rad_bias_olr,
        rad_rmse_asr, rad_bias_asr,
        rad_rmse_qr, rad_bias_qr,
        rad_unc_mean,
        sfc_rad_rmse_swdn, sfc_rad_bias_swdn,
        sfc_rad_rmse_par,
        sfc_rad_rmse_lwd, sfc_rad_bias_lwd,
        n_land,
    ])
    state.shadow_step = int(step_count)

    # Zero-sync GPU per-cell spatial radiation shadow divergence accumulation
    if t_cell_idx_sub is not None and int(t_cell_idx_sub.numel()) == int(d_olr.numel()):
        dev_r = d_olr.device
        if state.shadow_map_sum is None or state.shadow_map_sum.shape != (4, state.n_cells):
            state.shadow_map_sum = torch.zeros((4, state.n_cells), device=dev_r, dtype=torch.float32)
            state.shadow_map_cnt = torch.zeros((2, state.n_cells), device=dev_r, dtype=torch.float32)
        assert state.shadow_map_cnt is not None
        idx_r = t_cell_idx_sub.to(device=dev_r, dtype=torch.int64)
        ones_r = torch.ones_like(d_olr, dtype=torch.float32)
        lm_f = (land_mask_sub > 0.5).to(torch.float32) if land_mask_sub is not None else ones_r
        state.shadow_map_sum[0].index_add_(0, idx_r, d_olr.abs().float())
        state.shadow_map_sum[1].index_add_(0, idx_r, d_olr.float())
        state.shadow_map_sum[2].index_add_(0, idx_r, (d_lwd.abs().float() * lm_f))
        state.shadow_map_sum[3].index_add_(0, idx_r, (d_swdn.abs().float() * lm_f))
        state.shadow_map_cnt[0].index_add_(0, idx_r, ones_r)
        state.shadow_map_cnt[1].index_add_(0, idx_r, lm_f)


@torch.no_grad()
def consume_distill_shadow_maps(
    crm_state: CRMSelfDistillState | None,
    rad_state: RadSelfDistillState | None,
    *,
    reset: bool = True,
) -> dict[str, torch.Tensor]:
    """Finalize per-cell spatial Teacher-Student shadow divergence maps `[n_cells]` and optionally reset."""
    out: dict[str, torch.Tensor] = {}
    if crm_state is not None and crm_state.shadow_map_sum is not None and crm_state.shadow_map_cnt is not None:
        c_atm = crm_state.shadow_map_cnt[0]
        c_lnd = crm_state.shadow_map_cnt[1]
        nan_t = torch.full_like(c_atm, float("nan"))
        out["shadow_atm_dthm_k"] = torch.where(c_atm > 0.5, crm_state.shadow_map_sum[0] / torch.clamp(c_atm, min=1.0), nan_t)
        out["shadow_atm_dprec_mmd"] = torch.where(c_atm > 0.5, crm_state.shadow_map_sum[1] / torch.clamp(c_atm, min=1.0), nan_t)
        out["shadow_atm_unc"] = torch.where(c_atm > 0.5, crm_state.shadow_map_sum[2] / torch.clamp(c_atm, min=1.0), nan_t)
        out["shadow_land_dthm0_k"] = torch.where(c_lnd > 0.5, crm_state.shadow_map_sum[3] / torch.clamp(c_lnd, min=1.0), nan_t)
        out["shadow_land_dprec_mmd"] = torch.where(c_lnd > 0.5, crm_state.shadow_map_sum[4] / torch.clamp(c_lnd, min=1.0), nan_t)
        out["shadow_teacher_visits"] = c_atm.clone()
        if reset:
            crm_state.shadow_map_sum.zero_()
            crm_state.shadow_map_cnt.zero_()
    if rad_state is not None and rad_state.shadow_map_sum is not None and rad_state.shadow_map_cnt is not None:
        c_rad = rad_state.shadow_map_cnt[0]
        c_lnd = rad_state.shadow_map_cnt[1]
        nan_r = torch.full_like(c_rad, float("nan"))
        out["shadow_rad_dolr_wm2"] = torch.where(c_rad > 0.5, rad_state.shadow_map_sum[0] / torch.clamp(c_rad, min=1.0), nan_r)
        out["shadow_rad_bias_olr_wm2"] = torch.where(c_rad > 0.5, rad_state.shadow_map_sum[1] / torch.clamp(c_rad, min=1.0), nan_r)
        out["shadow_land_dlwd_wm2"] = torch.where(c_lnd > 0.5, rad_state.shadow_map_sum[2] / torch.clamp(c_lnd, min=1.0), nan_r)
        out["shadow_land_dswd_wm2"] = torch.where(c_lnd > 0.5, rad_state.shadow_map_sum[3] / torch.clamp(c_lnd, min=1.0), nan_r)
        if reset:
            rad_state.shadow_map_sum.zero_()
            rad_state.shadow_map_cnt.zero_()
    return out


def read_distill_shadow_metrics(
    crm_state: CRMSelfDistillState | None,
    rad_state: RadSelfDistillState | None,
) -> dict[str, float]:
    """Read the latest GPU shadow divergence metrics in one batched CPU transfer."""
    out: dict[str, float] = {}
    crm_g = crm_state.shadow_metrics_gpu if (crm_state is not None and crm_state.shadow_metrics_gpu is not None) else None
    rad_g = rad_state.shadow_metrics_gpu if (rad_state is not None and rad_state.shadow_metrics_gpu is not None) else None
    if crm_g is not None and rad_g is not None and crm_g.device == rad_g.device:
        nc = int(crm_g.numel())
        vals = torch.cat([crm_g.reshape(-1), rad_g.reshape(-1)], dim=0).detach().cpu().tolist()
        for k, v in zip(CRM_SHADOW_KEYS, vals[:nc]):
            out[k] = float(v)
        out["crm_teacher_frac"] = float(crm_state.teacher_frac_last)
        out["crm_shadow_step"] = float(crm_state.shadow_step)
        for k, v in zip(RAD_SHADOW_KEYS, vals[nc:]):
            out[k] = float(v)
        out["rad_teacher_frac"] = float(rad_state.teacher_frac_last)
        out["rad_shadow_step"] = float(rad_state.shadow_step)
        return out
    if crm_g is not None:
        vals = crm_g.detach().cpu().tolist()
        for k, v in zip(CRM_SHADOW_KEYS, vals):
            out[k] = float(v)
        out["crm_teacher_frac"] = float(crm_state.teacher_frac_last)
        out["crm_shadow_step"] = float(crm_state.shadow_step)
    if rad_g is not None:
        vals = rad_g.detach().cpu().tolist()
        for k, v in zip(RAD_SHADOW_KEYS, vals):
            out[k] = float(v)
        out["rad_teacher_frac"] = float(rad_state.teacher_frac_last)
        out["rad_shadow_step"] = float(rad_state.shadow_step)
    return out


# ---------------------------------------------------------------------------
# 5. Paired Online Per-Subcolumn ICA Radiation Self-Distillation
# ---------------------------------------------------------------------------
_N_RAD_PROF_IN = 14   # (temp, ln_p, qv, qc, qi, dm_dry, o3, q_dust, tau_aero_sw, tau_abs_sw, asym_sw, tau_lw, log_re_l, log_re_i)
_N_RAD_SCAL_IN = 16   # (mu0, s_inc, day_mask, alb_vd, alb_vf, alb_nd, alb_nf, emiss, t_sfc, co2, ch4, n2o, cwp_tot, cfc12, inv_mu, log_cwp_slant)
_N_RAD_SCAL_OUT = 7   # (tau_1d, sw1_dif_f, tau_2d, sw2_dif_f, sw_atm_f, lw_dn_raw, olr_raw)
RAD_FEATURE_VERSION: int = 4
RAD_CLOSURE_VERSION: int = 6
RAD_READY_RMSE_OLR: float = 10.0
RAD_READY_RMSE_ASR: float = 15.0


def extract_rad_distill_features(
    pres_c: torch.Tensor,       # [nz, M]
    temp_c: torch.Tensor,       # [nz, M]
    dz_c: torch.Tensor,         # [nz, M]
    rho_d_c: torch.Tensor,      # [nz, M]
    qv_c: torch.Tensor,         # [nz, M]
    qc_c: torch.Tensor,         # [nz, M]
    qi_c: torch.Tensor,         # [nz, M]
    t_sfc: torch.Tensor,        # [M]
    alb_vd: torch.Tensor,       # [M]
    alb_vf: torch.Tensor,       # [M]
    alb_nd: torch.Tensor,       # [M]
    alb_nf: torch.Tensor,       # [M]
    emiss_sfc: torch.Tensor,    # [M]
    mu0: torch.Tensor,          # [M]
    s_toa: torch.Tensor,        # [M]
    co2_ppmv: float,
    ch4_ppmv: float = 0.80825,
    n2o_ppmv: float = 0.27302,
    *,
    cfc12eq_ppbv: float = 0.0,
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
    """Build flat dimensionless per-subcolumn ICA radiation features `[M, 14*nz + 16]` plus `(cp_layer, s_inc)`."""
    co2_f = math.log(max(float(co2_ppmv), 1.0) / 284.317)
    ch4_f = math.log(max(float(ch4_ppmv), 0.01) / 0.80825)
    n2o_f = math.log(max(float(n2o_ppmv), 0.01) / 0.27302)
    cfc12_f = math.log1p(max(float(cfc12eq_ppbv), 0.0) / 0.5)
    if can_use_elem_metal(pres_c):
        return dispatch_rad_distill_extract_metal(
            pres_c=pres_c, temp_c=temp_c, dz_c=dz_c, rho_d_c=rho_d_c,
            qv_c=qv_c, qc_c=qc_c, qi_c=qi_c, t_sfc=t_sfc,
            alb_vd=alb_vd, alb_vf=alb_vf, alb_nd=alb_nd, alb_nf=alb_nf,
            emiss_sfc=emiss_sfc, mu0=mu0, s_toa=s_toa,
            co2_f=co2_f, ch4_f=ch4_f, n2o_f=n2o_f, cfc12_f=cfc12_f,
            o3_vmr_c=o3_vmr_c, q_dust_c=q_dust_c, tau_aero_sw_c=tau_aero_sw_c,
            tau_aero_abs_sw_c=tau_aero_abs_sw_c, asym_aero_sw_c=asym_aero_sw_c,
            tau_aero_lw_c=tau_aero_lw_c, re_liq_c=re_liq_c, re_ice_c=re_ice_c,
            cell_sub=cell_sub,
        )

    nz, m_col = pres_c.shape
    dev = pres_c.device
    dtype = pres_c.dtype
    cs = max(int(cell_sub), 1)
    if cs > 1:
        def _maybe_exp(arr: torch.Tensor | None) -> torch.Tensor | None:
            if arr is not None and arr.ndim == 2 and int(arr.shape[1]) * cs == m_col:
                return arr.unsqueeze(-1).expand(nz, -1, cs).reshape(nz, m_col)
            return arr
        dz_c = _maybe_exp(dz_c)  # type: ignore[assignment]
        o3_vmr_c = _maybe_exp(o3_vmr_c)
        q_dust_c = _maybe_exp(q_dust_c)
        tau_aero_sw_c = _maybe_exp(tau_aero_sw_c)
        tau_aero_abs_sw_c = _maybe_exp(tau_aero_abs_sw_c)
        asym_aero_sw_c = _maybe_exp(asym_aero_sw_c)
        tau_aero_lw_c = _maybe_exp(tau_aero_lw_c)
        if isinstance(re_liq_c, torch.Tensor):
            re_liq_c = _maybe_exp(re_liq_c)
        if isinstance(re_ice_c, torch.Tensor):
            re_ice_c = _maybe_exp(re_ice_c)

    dm_dry = torch.clamp(rho_d_c * dz_c, min=1.0e-6)
    cp_layer = C.CP_D * dm_dry  # [nz, M] J m^-2 K^-1
    s_inc = torch.clamp(mu0, min=0.0, max=1.0) * torch.clamp(s_toa, min=0.0)  # [M] W m^-2
    cwp_tot = ((torch.clamp(qc_c, min=0.0) + torch.clamp(qi_c, min=0.0)) * dm_dry).sum(dim=0)  # [M] kg m^-2

    o3_ch = torch.log1p(torch.clamp(o3_vmr_c, min=0.0) * 1.0e6) if o3_vmr_c is not None else torch.zeros_like(pres_c)
    dust_ch = torch.log1p(torch.clamp(q_dust_c, min=0.0) * 1.0e6) if q_dust_c is not None else torch.zeros_like(pres_c)
    aero_ch = torch.log1p(torch.clamp(tau_aero_sw_c, min=0.0) * 10.0) if tau_aero_sw_c is not None else torch.zeros_like(pres_c)
    abs_sw_ch = torch.log1p(torch.clamp(tau_aero_abs_sw_c, min=0.0) * 100.0) if tau_aero_abs_sw_c is not None else torch.zeros_like(pres_c)
    if asym_aero_sw_c is not None and tau_aero_sw_c is not None:
        asym_sw_ch = torch.where(
            tau_aero_sw_c > 1.0e-9,
            torch.clamp(asym_aero_sw_c, 0.0, 1.0),
            torch.zeros_like(pres_c),
        )
    else:
        asym_sw_ch = torch.zeros_like(pres_c)
    aero_lw_ch = torch.log1p(torch.clamp(tau_aero_lw_c, min=0.0) * 100.0) if tau_aero_lw_c is not None else torch.zeros_like(pres_c)
    # Zero-mask effective radii in clear air (matches microphysics activation masks) so the MLP
    # cannot exploit constant unmasked r_e values across clear-sky layers.
    has_qc_r = qc_c > 1.0e-7
    if re_liq_c is None:
        rel_ch = torch.zeros_like(pres_c)
    elif isinstance(re_liq_c, torch.Tensor):
        rel_raw = torch.log(torch.clamp(re_liq_c.to(device=dev, dtype=dtype), min=2.0, max=60.0) / 10.0)
        rel_ch = torch.where(has_qc_r, rel_raw, torch.zeros_like(pres_c))
    else:
        rel_ch = torch.where(
            has_qc_r,
            torch.full_like(pres_c, math.log(min(max(float(re_liq_c), 2.0), 60.0) / 10.0)),
            torch.zeros_like(pres_c),
        )
    has_qi_r = qi_c > 1.0e-8
    if re_ice_c is None:
        rei_ch = torch.zeros_like(pres_c)
    elif isinstance(re_ice_c, torch.Tensor):
        rei_raw = torch.log(torch.clamp(re_ice_c.to(device=dev, dtype=dtype), min=5.0, max=200.0) / 30.0)
        rei_ch = torch.where(has_qi_r, rei_raw, torch.zeros_like(pres_c))
    else:
        rei_ch = torch.where(
            has_qi_r,
            torch.full_like(pres_c, math.log(min(max(float(re_ice_c), 5.0), 200.0) / 30.0)),
            torch.zeros_like(pres_c),
        )

    prof = torch.stack([
        torch.clamp((temp_c - 250.0) * 0.02, -5.0, 5.0),
        torch.clamp((torch.log(torch.clamp(pres_c, min=1.0)) - 10.0) * 0.4, -5.0, 5.0),
        torch.log1p(torch.clamp(qv_c, min=0.0) * 1.0e3),
        torch.log1p(torch.clamp(qc_c, min=0.0) * 1.0e4),
        torch.log1p(torch.clamp(qi_c, min=0.0) * 1.0e4),
        torch.log1p(dm_dry * 1.0e-3),
        o3_ch,
        dust_ch,
        aero_ch,
        abs_sw_ch,
        asym_sw_ch,
        aero_lw_ch,
        rel_ch,
        rei_ch,
    ], dim=0)  # [14, nz, M]

    day_mask = (mu0 > 1.0e-4).to(dtype)
    inv_mu = torch.where(
        mu0 > 1.0e-4,
        torch.clamp(1.0 / torch.clamp(mu0, min=0.05), max=20.0),
        torch.zeros_like(mu0),
    )

    scal = torch.stack([
        torch.clamp(mu0, 0.0, 1.0),
        torch.clamp(s_inc * (1.0 / 1361.0), 0.0, 4.0),
        day_mask,
        torch.clamp(alb_vd, 0.0, 1.0),
        torch.clamp(alb_vf, 0.0, 1.0),
        torch.clamp(alb_nd, 0.0, 1.0),
        torch.clamp(alb_nf, 0.0, 1.0),
        torch.clamp(emiss_sfc, 0.0, 1.0),
        torch.clamp((t_sfc - 280.0) * 0.03, -6.0, 6.0),
        torch.full((m_col,), co2_f, device=dev, dtype=dtype),
        torch.full((m_col,), ch4_f, device=dev, dtype=dtype),
        torch.full((m_col,), n2o_f, device=dev, dtype=dtype),
        torch.log1p(torch.clamp(cwp_tot, min=0.0) * 10.0),
        torch.full((m_col,), cfc12_f, device=dev, dtype=dtype),
        inv_mu * 0.1,
        torch.log1p(torch.clamp(cwp_tot, min=0.0) * inv_mu * 10.0),
    ], dim=1)  # [M, 16]

    prof_flat = prof.permute(2, 0, 1).reshape(m_col, _N_RAD_PROF_IN * nz)
    x = torch.cat([prof_flat, scal], dim=1).contiguous()
    return x, cp_layer, s_inc


def apply_exact_rad_conservation_closure(
    raw_qrad: torch.Tensor,    # [M, nz]
    raw_scal: torch.Tensor,    # [M, 7]
    cp_layer: torch.Tensor,    # [nz, M] moist layer heat capacity [J m^-2 K^-1]
    s_inc: torch.Tensor,       # [M] incident TOA solar flux mu0 * s_toa [W m^-2]
    alb_vd: torch.Tensor,      # [M]
    alb_vf: torch.Tensor,      # [M]
    alb_nd: torch.Tensor,      # [M]
    alb_nf: torch.Tensor,      # [M]
    emiss_sfc: torch.Tensor,   # [M]
    t_sfc: torch.Tensor,       # [M]
    mu0: torch.Tensor | None = None,  # [M] solar zenith cosine (unused; kept for signature compatibility)
    clos_params: torch.Tensor | None = None,  # unused; conservation closure carries zero tunable parameters
    t_col_max: torch.Tensor | None = None,  # [M] optional column maximum temperature [K] for Second-Law LW bound
) -> dict[str, torch.Tensor]:
    """Project raw radiation NN outputs onto the exact per-subcolumn radiative energy manifold.

    Enforces strictly conservation and Second-Law physical feasibility bounds with zero analytical
    RT parameterizations or arbitrary tunable parameters:
      1. Exact zero shortwave fluxes (`sw1_dir, sw1_dif, sw2_dir, sw2_dif, asr == 0`) on night side.
      2. Bounded non-negative SW fluxes (`0 <= f_sw_sfc_net <= asr <= s_inc`).
      3. Second-Law Schwarzschild LW bounds (`0 <= lw_dn, olr <= sigma * T_col_max^4`) and exact
         Kirchhoff surface LW balance.
      4. Bounded per-layer radiative heating (`|q_rad_raw_k| <= (s_inc + 2 * sigma * T_col_max^4) / cp_k`)
         and exact TOA-atmosphere-surface column radiative energy closure to float32 precision:
         `sum_k cp_layer_k * q_rad_k == (asr - olr) - (f_sw_sfc_net + f_lw_sfc_net)`.
    """
    mu0_eff = mu0 if mu0 is not None else torch.ones_like(s_inc)
    t_max_eff = torch.maximum(t_sfc, t_col_max) if t_col_max is not None else t_sfc
    if (
        not raw_qrad.requires_grad
        and not raw_scal.requires_grad
        and can_use_elem_metal(raw_qrad)
    ):
        return dispatch_rad_distill_closure_metal(
            raw_qrad=raw_qrad, raw_scal=raw_scal, cp_layer=cp_layer,
            s_inc=s_inc, alb_vd=alb_vd, alb_vf=alb_vf, alb_nd=alb_nd,
            alb_nf=alb_nf, emiss_sfc=emiss_sfc, t_sfc=t_sfc, mu0=mu0_eff,
            t_col_max=t_max_eff,
        )

    # Exact energy-conservation simplex on [0, s_inc] (zero clamps, zero dead gradients, zero params):
    # p_sw[0..3] = downward SW bands, p_sw[4] = atmospheric SW absorption, implicit ref 0 = TOA reflection.
    # Guarantees 0 <= f_sw_sfc_net <= asr <= s_inc and 0 <= sw_dn_tot <= s_inc algebraically everywhere.
    s_inc_pos = torch.clamp(s_inc, min=0.0)
    sw_logits = torch.cat([raw_scal[:, :5], torch.zeros_like(raw_scal[:, :1])], dim=1)
    p_sw = F.softmax(sw_logits, dim=1)
    sw1_dir = p_sw[:, 0] * s_inc_pos
    sw1_dif = p_sw[:, 1] * s_inc_pos
    sw2_dir = p_sw[:, 2] * s_inc_pos
    sw2_dif = p_sw[:, 3] * s_inc_pos
    f_sw_sfc_net = (
        (1.0 - alb_vd) * sw1_dir
        + (1.0 - alb_vf) * sw1_dif
        + (1.0 - alb_nd) * sw2_dir
        + (1.0 - alb_nf) * sw2_dif
    )
    sw_atm_abs = p_sw[:, 4] * s_inc_pos
    asr = f_sw_sfc_net + sw_atm_abs

    # Second-Law blackbody LW bounds (0 <= lw_dn, olr <= sigma * T_col_max^4) & Kirchhoff surface LW balance
    eb_sfc = C.STEFAN_BOLTZMANN * (torch.clamp(t_sfc, min=1.0e-3) ** 4)
    eb_max = C.STEFAN_BOLTZMANN * (torch.clamp(t_max_eff, min=1.0e-3) ** 4)
    lw_dn = torch.sigmoid(raw_scal[:, 5]) * eb_max
    olr = torch.sigmoid(raw_scal[:, 6]) * eb_max
    f_lw_sfc_net = emiss_sfc * (lw_dn - eb_sfc)

    # Atmospheric radiative heating rate [nz, M] [K s^-1] with slab flux-divergence bound & exact closure
    f_rad_max = s_inc_pos + 2.0 * eb_max
    q_bound = torch.clamp(f_rad_max.unsqueeze(0) / torch.clamp(cp_layer, min=1.0), min=1.0e-6)
    q_rad_unb = raw_qrad.transpose(0, 1).contiguous() * (1.0 / C.SECONDS_PER_DAY)
    q_rad_raw = q_bound * torch.tanh(q_rad_unb / q_bound)
    f_atm_exact = (asr - olr) - (f_sw_sfc_net + f_lw_sfc_net)
    f_atm_raw = (cp_layer * q_rad_raw).sum(dim=0)
    cp_tot = torch.clamp(cp_layer.sum(dim=0), min=1.0)
    q_rad_cons = q_rad_raw + ((f_atm_exact - f_atm_raw) / cp_tot).unsqueeze(0)

    return {
        "q_rad": q_rad_cons,
        "sw1_dir": sw1_dir,
        "sw1_dif": sw1_dif,
        "sw2_dir": sw2_dir,
        "sw2_dif": sw2_dif,
        "lw_dn": lw_dn,
        "olr": olr,
        "asr": asr,
    }


class RadSelfDistillNet(nn.Module):
    """Pure-GEMM 2-head epistemic residual column MLP for online ICA radiation self-distillation."""

    def __init__(self, nz: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.nz = int(nz)
        h = max(int(hidden_dim), 32)
        self.hidden_dim = h
        self.d_in = _N_RAD_PROF_IN * self.nz + _N_RAD_SCAL_IN
        self.d_out = self.nz + _N_RAD_SCAL_OUT

        self.in_proj = nn.Linear(self.d_in, h)
        self.norm1 = nn.LayerNorm(h)
        self.fc1 = nn.Linear(h, h)
        self.fc2 = nn.Linear(h, h)
        self.norm2 = nn.LayerNorm(h)
        self.fc3 = nn.Linear(h, h)
        self.fc4 = nn.Linear(h, h)
        self.head_a = nn.Linear(h, self.d_out)
        self.head_b = nn.Linear(h, self.d_out)

        for head in (self.head_a, self.head_b):
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(qrad_a [B, nz], scal_a [B, 7], qrad_b [B, nz], scal_b [B, 7])`."""
        h = F.silu(self.in_proj(x))
        h = h + self.fc2(F.silu(self.fc1(self.norm1(h))))
        h = h + self.fc4(F.silu(self.fc3(self.norm2(h))))
        ya = self.head_a(h)
        yb = self.head_b(h)
        return ya[:, : self.nz], ya[:, self.nz :], yb[:, : self.nz], yb[:, self.nz :]


class GPURadReplayBuffer:
    """Zero-CPU-sync GPU ring + reservoir replay buffer for online radiation self-distillation."""

    def __init__(self, capacity: int, nz: int, device: torch.device) -> None:
        self.capacity = max(int(capacity), 1024)
        self.nz = int(nz)
        self.d_in = _N_RAD_PROF_IN * self.nz + _N_RAD_SCAL_IN
        self.device = device
        self.ring_cap = self.capacity // 2
        self.res_cap = self.capacity - self.ring_cap
        self.ring_size = 0
        self.res_size = 0
        self.write_ptr = 0
        self.res_ptr = 0
        self.res_stride = _pick_coprime_stride(self.res_cap)
        self.res_seen = 0
        self.total_seen = 0

        self.x = torch.zeros((self.capacity, self.d_in), device=device, dtype=torch.float16)
        self.cp_layer = torch.zeros((self.capacity, self.nz), device=device, dtype=torch.float32)
        # Scalar context: [s_inc, alb_vd, alb_vf, alb_nd, alb_nf, emiss_sfc, t_sfc, mu0]
        self.ctx_s = torch.zeros((self.capacity, 8), device=device, dtype=torch.float32)
        self.tgt_qrad = torch.zeros((self.capacity, self.nz), device=device, dtype=torch.float32)
        # Scalar flux targets: [sw1_dir, sw1_dif, sw2_dir, sw2_dif, lw_dn, olr, asr]
        self.tgt_s = torch.zeros((self.capacity, 7), device=device, dtype=torch.float32)
        self.is_strat = torch.ones((self.capacity,), device=device, dtype=torch.bool)

    @property
    def size(self) -> int:
        return self.ring_size + self.res_size

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """Serialize populated ring + reservoir slices to CPU for exact restart persistence."""
        r0, r1 = int(self.ring_size), int(self.res_size)
        rc = int(self.ring_cap)
        return {
            "capacity": int(self.capacity),
            "ring_cap": int(self.ring_cap),
            "nz": int(self.nz),
            "d_in": int(self.d_in),
            "ring_size": r0,
            "res_size": r1,
            "write_ptr": int(self.write_ptr),
            "res_ptr": int(self.res_ptr),
            "res_seen": int(self.res_seen),
            "total_seen": int(self.total_seen),
            "x_ring": self.x[:r0].detach().cpu(),
            "x_res": self.x[rc : rc + r1].detach().cpu(),
            "cp_ring": self.cp_layer[:r0].detach().cpu(),
            "cp_res": self.cp_layer[rc : rc + r1].detach().cpu(),
            "ctx_s_ring": self.ctx_s[:r0].detach().cpu(),
            "ctx_s_res": self.ctx_s[rc : rc + r1].detach().cpu(),
            "tgt_qrad_ring": self.tgt_qrad[:r0].detach().cpu(),
            "tgt_qrad_res": self.tgt_qrad[rc : rc + r1].detach().cpu(),
            "tgt_s_ring": self.tgt_s[:r0].detach().cpu(),
            "tgt_s_res": self.tgt_s[rc : rc + r1].detach().cpu(),
            "is_strat_ring": self.is_strat[:r0].detach().cpu(),
            "is_strat_res": self.is_strat[rc : rc + r1].detach().cpu(),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, Any] | None) -> bool:
        """Restore ring + reservoir slices if shapes match; return True on success."""
        if not isinstance(sd, dict):
            return False
        if int(sd.get("nz", -1)) != self.nz or int(sd.get("d_in", -1)) != self.d_in:
            return False
        r0 = min(int(sd.get("ring_size", 0)), self.ring_cap, int(sd["x_ring"].shape[0]))
        r1 = min(int(sd.get("res_size", 0)), self.res_cap, int(sd["x_res"].shape[0]))
        rc = self.ring_cap
        if r0 > 0:
            self.x[:r0].copy_(sd["x_ring"][:r0].to(device=self.device, dtype=self.x.dtype))
            self.cp_layer[:r0].copy_(sd["cp_ring"][:r0].to(device=self.device, dtype=self.cp_layer.dtype))
            self.ctx_s[:r0].copy_(sd["ctx_s_ring"][:r0].to(device=self.device, dtype=self.ctx_s.dtype))
            self.tgt_qrad[:r0].copy_(sd["tgt_qrad_ring"][:r0].to(device=self.device, dtype=self.tgt_qrad.dtype))
            self.tgt_s[:r0].copy_(sd["tgt_s_ring"][:r0].to(device=self.device, dtype=self.tgt_s.dtype))
            if "is_strat_ring" in sd and isinstance(sd["is_strat_ring"], torch.Tensor):
                self.is_strat[:r0].copy_(sd["is_strat_ring"][:r0].to(device=self.device, dtype=torch.bool))
            else:
                self.is_strat[:r0].fill_(True)
        if r1 > 0:
            self.x[rc : rc + r1].copy_(sd["x_res"][:r1].to(device=self.device, dtype=self.x.dtype))
            self.cp_layer[rc : rc + r1].copy_(sd["cp_res"][:r1].to(device=self.device, dtype=self.cp_layer.dtype))
            self.ctx_s[rc : rc + r1].copy_(sd["ctx_s_res"][:r1].to(device=self.device, dtype=self.ctx_s.dtype))
            self.tgt_qrad[rc : rc + r1].copy_(sd["tgt_qrad_res"][:r1].to(device=self.device, dtype=self.tgt_qrad.dtype))
            self.tgt_s[rc : rc + r1].copy_(sd["tgt_s_res"][:r1].to(device=self.device, dtype=self.tgt_s.dtype))
            if "is_strat_res" in sd and isinstance(sd["is_strat_res"], torch.Tensor):
                self.is_strat[rc : rc + r1].copy_(sd["is_strat_res"][:r1].to(device=self.device, dtype=torch.bool))
            else:
                self.is_strat[rc : rc + r1].fill_(True)
        self.ring_size = r0
        self.res_size = r1
        self.write_ptr = int(sd.get("write_ptr", r0)) % max(self.ring_cap, 1)
        self.res_ptr = int(sd.get("res_ptr", r1)) % max(self.res_cap, 1)
        self.res_seen = int(sd.get("res_seen", max(r1, int(sd.get("total_seen", r0 + r1)) // 4)))
        self.total_seen = int(sd.get("total_seen", r0 + r1))
        return True

    @torch.no_grad()
    def push(
        self,
        x: torch.Tensor,          # [B, d_in]
        cp_layer: torch.Tensor,   # [B, nz]
        ctx_s: torch.Tensor,      # [B, 8]
        tgt_qrad: torch.Tensor,   # [B, nz]
        tgt_s: torch.Tensor,      # [B, 7]
        is_strat: torch.Tensor | None = None,  # [B] bool mask (True=spatially stratified, False=OOD tail)
    ) -> None:
        b = int(x.shape[0])
        if b == 0:
            return
        # Guard permanent reservoir & ring against any non-finite subcolumns (NaN/Inf).
        fin = (
            torch.isfinite(x).all(dim=1)
            & torch.isfinite(cp_layer).all(dim=1)
            & torch.isfinite(ctx_s).all(dim=1)
            & torch.isfinite(tgt_qrad).all(dim=1)
            & torch.isfinite(tgt_s).all(dim=1)
        )
        if not bool(fin.any().item()):
            return
        is_strat_b = (
            is_strat.to(device=x.device, dtype=torch.bool).reshape(-1)
            if is_strat is not None
            else torch.ones((b,), device=x.device, dtype=torch.bool)
        )
        if not bool(fin.all().item()):
            x = x[fin]
            cp_layer = cp_layer[fin]
            ctx_s = ctx_s[fin]
            tgt_qrad = tgt_qrad[fin]
            tgt_s = tgt_s[fin]
            is_strat_b = is_strat_b[fin]
            b = int(x.shape[0])
        # Uniform random shuffle BEFORE splitting ring vs reservoir so OOD tail columns
        # never concentrate in the long-horizon reservoir.
        perm = torch.randperm(b, device=self.device)
        x = x.index_select(0, perm)
        cp_layer = cp_layer.index_select(0, perm)
        ctx_s = ctx_s.index_select(0, perm)
        tgt_qrad = tgt_qrad.index_select(0, perm)
        tgt_s = tgt_s.index_select(0, perm)
        is_strat_b = is_strat_b.index_select(0, perm)
        # Resolution-invariant steady-state replay horizon: once the ring is warmed up (>= 4096),
        # cap single-step push to 128 randomly subsampled teacher columns so Glevel-5/6 (160-640
        # teachers/step) retain a multi-day recency ring (~4+ days across 8+ cohort rotations)
        # instead of overwriting the ring every ~20 hours.
        if b > 128 and self.ring_size >= 4096:
            x = x[:128]
            cp_layer = cp_layer[:128]
            ctx_s = ctx_s[:128]
            tgt_qrad = tgt_qrad[:128]
            tgt_s = tgt_s[:128]
            is_strat_b = is_strat_b[:128]
            b = 128
        if b > self.ring_cap:
            x = x[: self.ring_cap]
            cp_layer = cp_layer[: self.ring_cap]
            ctx_s = ctx_s[: self.ring_cap]
            tgt_qrad = tgt_qrad[: self.ring_cap]
            tgt_s = tgt_s[: self.ring_cap]
            is_strat_b = is_strat_b[: self.ring_cap]
            b = int(x.shape[0])

        x_f16 = torch.clamp(x, -100.0, 100.0).to(torch.float16)
        n_ring = max(1, (3 * b) // 4)
        idx_ring = (torch.arange(n_ring, device=self.device) + self.write_ptr) % self.ring_cap
        self.x[idx_ring] = x_f16[:n_ring]
        self.cp_layer[idx_ring] = cp_layer[:n_ring]
        self.ctx_s[idx_ring] = ctx_s[:n_ring]
        self.tgt_qrad[idx_ring] = tgt_qrad[:n_ring]
        self.tgt_s[idx_ring] = tgt_s[:n_ring]
        self.is_strat[idx_ring] = is_strat_b[:n_ring]
        self.write_ptr = (self.write_ptr + n_ring) % self.ring_cap
        self.ring_size = min(self.ring_cap, self.ring_size + n_ring)

        # Restrict long-horizon reservoir strictly to spatially stratified (non-OOD) rows
        res_cand_mask = is_strat_b[n_ring:]
        n_res_cand = int(res_cand_mask.sum().item()) if int(res_cand_mask.numel()) > 0 else 0
        n_res = min(n_res_cand, self.res_cap)
        if n_res > 0 and self.res_cap > 0:
            x_rc = x_f16[n_ring:][res_cand_mask]
            cp_rc = cp_layer[n_ring:][res_cand_mask]
            cs_rc = ctx_s[n_ring:][res_cand_mask]
            tqr_rc = tgt_qrad[n_ring:][res_cand_mask]
            ts_rc = tgt_s[n_ring:][res_cand_mask]
            if self.res_size < self.res_cap:
                take = min(n_res, self.res_cap - self.res_size)
                idx_r = torch.arange(self.res_size, self.res_size + take, device=self.device) + self.ring_cap
                self.x[idx_r] = x_rc[:take]
                self.cp_layer[idx_r] = cp_rc[:take]
                self.ctx_s[idx_r] = cs_rc[:take]
                self.tgt_qrad[idx_r] = tqr_rc[:take]
                self.tgt_s[idx_r] = ts_rc[:take]
                self.is_strat[idx_r] = True
                self.res_size += take
            else:
                idx_r = self.ring_cap + _replay_stride_indices(
                    self.res_ptr, self.res_stride, n_res, self.res_cap, self.device
                )
                self.res_ptr = (self.res_ptr + n_res * self.res_stride) % self.res_cap
                p_acc = max(min(1.0, float(self.res_cap) / float(max(self.res_seen + n_res, 1))), 0.02)
                accept = torch.rand((n_res,), device=self.device) < p_acc
                _reservoir_blend(self.x, idx_r, x_rc[:n_res], accept)
                _reservoir_blend(self.cp_layer, idx_r, cp_rc[:n_res], accept)
                _reservoir_blend(self.ctx_s, idx_r, cs_rc[:n_res], accept)
                _reservoir_blend(self.tgt_qrad, idx_r, tqr_rc[:n_res], accept)
                _reservoir_blend(self.tgt_s, idx_r, ts_rc[:n_res], accept)
                self.is_strat[idx_r] = True
            self.res_seen += n_res

        self.total_seen += b

    def sample(
        self,
        batch_size: int,
        *,
        return_strat: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        # Always sample exact `batch_size` (with replacement when buffer is still filling)
        # so tensor shapes stay static across warmup steps, preventing MPSGraph/CUDA recompilations.
        n = max(int(batch_size), 1)
        if self.res_size > 0 and self.ring_size > 0:
            # Smoothly ramp reservoir sampling fraction from 0 -> 0.5 as res_size grows to 4096
            # so a small freshly populated reservoir is never oversampled at 50%.
            res_frac = min(0.5, float(self.res_size) / 8192.0)
            n_res_target = min(int(round(n * res_frac)), self.res_size)
            if self.res_size >= 64 and n >= 4:
                n_res_target = max(n_res_target, 1)
            if self.ring_size < (n - n_res_target):
                n_ring_s = self.ring_size
                n_res_s = n - n_ring_s
            else:
                n_res_s = n_res_target
                n_ring_s = n - n_res_s
            if n_res_s > 0 and n_ring_s > 0:
                i1 = torch.randint(0, self.ring_size, (n_ring_s,), device=self.device)
                i2 = torch.randint(self.ring_cap, self.ring_cap + self.res_size, (n_res_s,), device=self.device)
                idx = torch.cat([i1, i2], dim=0)
            elif n_ring_s > 0:
                idx = torch.randint(0, self.ring_size, (n,), device=self.device)
            else:
                idx = torch.randint(self.ring_cap, self.ring_cap + self.res_size, (n,), device=self.device)
        elif self.ring_size > 0:
            idx = torch.randint(0, self.ring_size, (n,), device=self.device)
        else:
            idx = torch.randint(self.ring_cap, self.ring_cap + self.res_size, (n,), device=self.device)
        out = (
            self.x.index_select(0, idx).to(torch.float32),
            self.cp_layer.index_select(0, idx),
            self.ctx_s.index_select(0, idx),
            self.tgt_qrad.index_select(0, idx),
            self.tgt_s.index_select(0, idx),
        )
        if return_strat:
            return (*out, self.is_strat.index_select(0, idx))
        return out


@dataclass
class RadSelfDistillState:
    """Prognostic state for online per-subcolumn ICA radiation self-distillation."""

    net: RadSelfDistillNet
    optimizer: torch.optim.Optimizer
    replay: GPURadReplayBuffer
    stride: int
    warmup_steps: int
    dwell_steps: int
    n_cells: int
    cohort_id: torch.Tensor             # [n_cells] int64 spatially stratified cohort in 0..stride-1
    last_uncertainty: torch.Tensor      # [n_cells] float32 epistemic spread per host cell
    steps_seen: int = 0
    grad_updates: int = 0
    ema_loss: float = 1.0
    ema_val_rmse_olr: float = 99.0
    ema_val_rmse_asr: float = 99.0
    teacher_frac_last: float = 1.0
    # Pre-update shadow evaluation on teacher radiation subcolumns (Host Atmosphere + Land Surface)
    shadow_metrics_gpu: torch.Tensor | None = None
    shadow_step: int = -1
    # Per-cell spatial shadow divergence accumulators (reset monthly for Zarr maps, zero CPU sync)
    shadow_map_sum: torch.Tensor | None = None   # [4, n_cells]: rad_dolr_abs, rad_dolr_bias, land_dlwd_abs, land_dswd_abs
    shadow_map_cnt: torch.Tensor | None = None   # [2, n_cells]: rad_visits, land_visits
    base_lr: float = 2.0e-3
    _last_lr: float = 2.0e-3
    ema_net: RadSelfDistillNet | None = None
    ema_decay: float = 0.990
    feature_version: int = RAD_FEATURE_VERSION


def init_rad_self_distill_state(
    n_cells: int,
    nz: int,
    device: torch.device,
    *,
    stride: int = 13,
    warmup_steps: int = 12,
    dwell_steps: int = 6,
    hidden_dim: int = 128,
    replay_size: int = 65536,
    lr: float = 2.0e-3,
    global_cell_ids: torch.Tensor | None = None,
) -> RadSelfDistillState:
    """Initialize online ICA radiation student network, optimizer, and GPU replay buffer."""
    st = max(int(stride), 2)
    net = RadSelfDistillNet(nz=nz, hidden_dim=hidden_dim).to(device=device, dtype=torch.float32)
    ema_net = copy.deepcopy(net).to(device=device, dtype=torch.float32)
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_net.eval()
    opt = _build_continual_adamw(net, lr=lr, device=device, weight_decay=1.0e-4, betas=(0.5, 0.99))
    replay = GPURadReplayBuffer(capacity=replay_size, nz=nz, device=device)
    if global_cell_ids is not None:
        cell_ids = global_cell_ids.to(device=device, dtype=torch.int64).reshape(-1)
    else:
        cell_ids = torch.arange(n_cells, device=device, dtype=torch.int64)
    cohort_id = ((cell_ids * _pick_coprime_stride(st)) % st).to(torch.int64)
    return RadSelfDistillState(
        net=net,
        optimizer=opt,
        replay=replay,
        stride=st,
        warmup_steps=max(int(warmup_steps), 1),
        dwell_steps=max(int(dwell_steps), 1),
        n_cells=int(n_cells),
        cohort_id=cohort_id,
        last_uncertainty=torch.zeros(n_cells, device=device, dtype=torch.float32),
        base_lr=float(lr),
        _last_lr=float(lr),
        ema_net=ema_net,
        ema_decay=0.990,
    )


def select_rad_teacher_indices(
    state: RadSelfDistillState,
    *,
    crm_state: CRMSelfDistillState | None = None,
    allow_sparse_warmup: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Select host-cell `(teacher_idx, student_idx)` for ICA radiation, synced with CRM when active.

    Caches the selected `(teacher_idx, student_idx)` across dwell windows to eliminate per-rad-step
    GPU->CPU `torch.nonzero` synchronization stalls.
    """
    rad_ready = (
        state.steps_seen >= state.warmup_steps
        and state.ema_val_rmse_asr < RAD_READY_RMSE_ASR
        and state.ema_val_rmse_olr < RAD_READY_RMSE_OLR
    )
    if not rad_ready and not allow_sparse_warmup:
        return None
    if crm_state is not None and crm_state.stride == state.stride and (
        allow_sparse_warmup or crm_state.steps_seen >= crm_state.warmup_steps
    ):
        in_w = crm_state.steps_seen < crm_state.warmup_steps
        if in_w:
            dwell_w = max(crm_state.warmup_steps // 4, 1)
            bucket = ("cw", crm_state.steps_seen // dwell_w, allow_sparse_warmup)
        else:
            coh_b = (crm_state.steps_seen - crm_state.warmup_steps) // crm_state.dwell_steps
            ood_d = min(crm_state.dwell_steps, 12)
            ood_b = (crm_state.steps_seen - crm_state.warmup_steps) // max(ood_d, 1)
            bucket = ("cs", coh_b, ood_b, allow_sparse_warmup)
        cached = getattr(state, "_sel_cache", None)
        if cached is not None and cached[0] == bucket:
            return cached[1]
        members = _get_cohort_members(crm_state.cohort_id, crm_state.stride, crm_state)
        res = _select_hybrid_teacher_indices(
            crm_state.cohort_id,
            state.last_uncertainty + 0.5 * crm_state.last_uncertainty,
            state.n_cells, crm_state.stride, crm_state.steps_seen, crm_state.warmup_steps, crm_state.dwell_steps,
            allow_sparse_warmup=allow_sparse_warmup,
            cohort_members=members,
        )
        state._sel_cache = (bucket, res)  # type: ignore[attr-defined]
        return res
    in_w = state.steps_seen < state.warmup_steps
    if in_w:
        dwell_w = max(state.warmup_steps // 4, 1)
        bucket = ("rw", state.steps_seen // dwell_w, allow_sparse_warmup)
    else:
        coh_b = (state.steps_seen - state.warmup_steps) // state.dwell_steps
        ood_d = min(state.dwell_steps, 6)
        ood_b = (state.steps_seen - state.warmup_steps) // max(ood_d, 1)
        bucket = ("rs", coh_b, ood_b, allow_sparse_warmup)
    cached = getattr(state, "_sel_cache", None)
    if cached is not None and cached[0] == bucket:
        return cached[1]
    members = _get_cohort_members(state.cohort_id, state.stride, state)
    res = _select_hybrid_teacher_indices(
        state.cohort_id, state.last_uncertainty,
        state.n_cells, state.stride, state.steps_seen, state.warmup_steps, state.dwell_steps,
        allow_sparse_warmup=allow_sparse_warmup,
        cohort_members=members,
    )
    state._sel_cache = (bucket, res)  # type: ignore[attr-defined]
    return res


def _compute_rad_distill_loss(
    pred_a: dict[str, torch.Tensor] | None,
    pred_b: dict[str, torch.Tensor] | None,
    tgt_qrad: torch.Tensor,   # [nz, B] [K s^-1]
    tgt_s: torch.Tensor,      # [B, 7] [W m^-2]
    cp_layer: torch.Tensor,   # [nz, B]
    pred_both: dict[str, torch.Tensor] | None = None,
    strat_mask: torch.Tensor | None = None,  # [B] bool/float unbiased stratified mask
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-scale heating-rate + TOA/surface flux loss across both epistemic heads (batched)."""
    if pred_both is None:
        assert pred_a is not None and pred_b is not None
        pb = {
            k: (torch.cat([pred_a[k], pred_b[k]], dim=1) if pred_a[k].ndim == 2 else torch.cat([pred_a[k], pred_b[k]], dim=0))
            for k in pred_a
        }
    else:
        pb = pred_both
    qr_t_kd = tgt_qrad * C.SECONDS_PER_DAY
    cp_w = cp_layer / torch.clamp(cp_layer.sum(dim=0, keepdim=True), min=1.0)
    s_scale = 0.01  # 100 W m^-2 -> 1.0

    qr_p2 = pb["q_rad"] * C.SECONDS_PER_DAY
    qr_t2 = torch.cat([qr_t_kd, qr_t_kd], dim=1)
    cp_w2 = torch.cat([cp_w, cp_w], dim=1)
    # Strictly proper MSE scoring (eliminates Huber conditional-median bias on extreme clouds/heating)
    # balanced between mass-weighted column heating and TOA/surface fluxes.
    b_loc = int(tgt_s.shape[0])
    if strat_mask is not None:
        _sm_r = (strat_mask.to(device=tgt_s.device, dtype=torch.bool).reshape(-1)).to(tgt_s.dtype)
        _sm_s = _sm_r.sum()
        _use_sm = _sm_s >= 4.0
        _w_sm = torch.where(_use_sm, _sm_r / torch.clamp(_sm_s, min=1.0), torch.full_like(_sm_r, 1.0 / max(b_loc, 1)))
    else:
        _w_sm = torch.full((b_loc,), 1.0 / max(b_loc, 1), device=tgt_s.device, dtype=tgt_s.dtype)
    qr_err = qr_p2 - qr_t2
    l_qr_unif = F.mse_loss(qr_p2, qr_t2)
    l_qr_mass = (cp_w2 * qr_err.square()).sum(dim=0).mean()
    # Per-head mean-squared-bias terms (restricted to stratified non-OOD rows) prevent head_a/b anti-correlation.
    l_qr_mean = (
        0.5 * (
            ((cp_w2[:, :b_loc] * qr_err[:, :b_loc]).sum(dim=0) * _w_sm).sum().square()
            + ((cp_w2[:, b_loc:] * qr_err[:, b_loc:]).sum(dim=0) * _w_sm).sum().square()
        ) * 4.0
        + 0.5 * (
            (qr_err[:, :b_loc] * _w_sm.unsqueeze(0)).sum(dim=1).square().mean()
            + (qr_err[:, b_loc:] * _w_sm.unsqueeze(0)).sum(dim=1).square().mean()
        ) * 0.2
    )

    sp2 = torch.stack(
        [pb["sw1_dir"], pb["sw1_dif"], pb["sw2_dir"], pb["sw2_dif"], pb["lw_dn"], pb["olr"], pb["asr"]],
        dim=1,
    ) * s_scale
    st2 = torch.cat([tgt_s, tgt_s], dim=0) * s_scale
    w_s = _cached_loss_weights("rad_scal_v7", (2.0, 2.0, 2.0, 2.0, 16.0, 6.0, 6.0), (1, 7), tgt_s.device, tgt_s.dtype)
    sp_err = sp2 - st2
    l_scal = (sp_err.square() * w_s).mean(dim=0).sum() * 100.0
    _w_sm2 = _w_sm.unsqueeze(1)
    l_scal_mean = (
        0.5 * (
            ((sp_err[:b_loc] * _w_sm2).sum(dim=0).square() + (sp_err[b_loc:] * _w_sm2).sum(dim=0).square())
            * w_s.squeeze(0)
        ).sum() * 200.0
    )

    loss = 0.05 * l_qr_unif + 2.0 * l_qr_mass + l_qr_mean + l_scal + l_scal_mean
    with torch.no_grad():
        rmse_olr = torch.sqrt(F.mse_loss(pb["olr"][:b_loc], tgt_s[:, 5]))
        rmse_asr = torch.sqrt(F.mse_loss(pb["asr"][:b_loc], tgt_s[:, 6]))
    return loss, rmse_olr, rmse_asr


def pack_rad_teacher_context_and_targets(
    cp_layer: torch.Tensor,    # [nz, B]
    s_inc: torch.Tensor,       # [B]
    alb_vd: torch.Tensor,      # [B]
    alb_vf: torch.Tensor,      # [B]
    alb_nd: torch.Tensor,      # [B]
    alb_nf: torch.Tensor,      # [B]
    emiss_sfc: torch.Tensor,   # [B]
    t_sfc: torch.Tensor,       # [B]
    q_rad: torch.Tensor,       # [nz, B]
    sw1_dir: torch.Tensor,     # [B]
    sw1_dif: torch.Tensor,     # [B]
    sw2_dir: torch.Tensor,     # [B]
    sw2_dif: torch.Tensor,     # [B]
    lw_dn: torch.Tensor,       # [B]
    olr: torch.Tensor,         # [B]
    asr: torch.Tensor,         # [B]
    mu0: torch.Tensor | None = None,  # [B]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack teacher ICA radiation closure context and ground-truth targets for GPU replay."""
    cp_b = cp_layer.transpose(0, 1).contiguous()
    mu0_eff = mu0 if mu0 is not None else torch.ones_like(s_inc)
    ctx_s = torch.stack([s_inc, alb_vd, alb_vf, alb_nd, alb_nf, emiss_sfc, t_sfc, mu0_eff], dim=1).contiguous()
    tgt_qr = q_rad.transpose(0, 1).contiguous()
    tgt_s = torch.stack([sw1_dir, sw1_dif, sw2_dir, sw2_dif, lw_dn, olr, asr], dim=1).contiguous()
    return cp_b, ctx_s, tgt_qr, tgt_s


def train_rad_student_online(
    state: RadSelfDistillState,
    x_fresh: torch.Tensor,        # [B_t, d_in]
    cp_fresh: torch.Tensor,       # [B_t, nz]
    ctx_s_fresh: torch.Tensor,    # [B_t, 8]
    tgt_qr_fresh: torch.Tensor,   # [B_t, nz]
    tgt_s_fresh: torch.Tensor,    # [B_t, 7]
    *,
    n_grad_steps: int = 3,
    batch_size: int = 512,
    is_strat_fresh: torch.Tensor | None = None,
) -> None:
    """Push fresh teacher ICA radiation pairs to GPU replay buffer and run online AdamW updates."""
    _sf = (
        is_strat_fresh.to(device=x_fresh.device, dtype=torch.bool).reshape(-1)
        if is_strat_fresh is not None
        else torch.ones((int(x_fresh.shape[0]),), device=x_fresh.device, dtype=torch.bool)
    )
    state.replay.push(x_fresh, cp_fresh, ctx_s_fresh, tgt_qr_fresh, tgt_s_fresh, is_strat=_sf)
    # On restart resume (`steps_seen >= warmup_steps`), refill the empty GPU replay buffer with
    # globally diverse teacher samples before running AdamW updates on pretrained weights.
    min_replay = 2048 if (state.steps_seen >= state.warmup_steps and state.replay.capacity >= 4096) else 64
    if state.replay.size < min_replay:
        return

    state.net.train()
    n_steps = max(int(n_grad_steps), 1)
    eff_batch = int(batch_size)
    is_rad_ready = (
        state.steps_seen >= state.warmup_steps
        and state.ema_val_rmse_olr < RAD_READY_RMSE_OLR
        and state.ema_val_rmse_asr < RAD_READY_RMSE_ASR
    )
    is_rad_steady = (
        state.steps_seen >= max(state.warmup_steps + 40, 40)
        and state.grad_updates >= 2400
        and state.ema_val_rmse_olr < 6.0
        and state.ema_val_rmse_asr < 8.0
    )
    high_err = (state.ema_val_rmse_olr > 12.0 or state.ema_val_rmse_asr > 18.0)
    allow_ood_burst = (state.steps_seen < state.warmup_steps) or (state.replay.ring_size >= 512)

    # Adaptive continual-learning schedule gated by `grad_updates`: keep 25% fresh / 75% replay
    # in all phases so single-cohort batches do not yank global OLR bias, while sustaining
    # enough updates and LR before `is_rad_ready` activates.
    fresh_target = max(eff_batch // 4, 1)
    if state.steps_seen < state.warmup_steps or (state.grad_updates < 1200 and not is_rad_ready):
        n_steps = max(n_steps, 12)
        target_lr = state.base_lr
        rad_ema_d = 0.0 if state.grad_updates < 600 else 0.85
    elif state.grad_updates < 2400 and not is_rad_ready:
        n_steps = 8
        target_lr = 0.50 * state.base_lr
        rad_ema_d = 0.88
    elif state.grad_updates < 2400 and not is_rad_steady:
        n_steps = 2
        target_lr = (0.50 if (high_err and allow_ood_burst) else 0.35) * state.base_lr
        rad_ema_d = 0.90
    elif high_err and allow_ood_burst:
        n_steps = 8
        target_lr = 0.75 * state.base_lr
        rad_ema_d = 0.85
    elif high_err:
        n_steps = 2
        target_lr = 0.35 * state.base_lr
        rad_ema_d = 0.90
    elif is_rad_steady:
        n_steps = min(max(n_steps, 2), 2)
        eff_batch = int(batch_size)
        fresh_target = max(eff_batch // 4, 1)
        target_lr = 0.10 * state.base_lr
        rad_ema_d = float(state.ema_decay)
    else:
        n_steps = 4
        target_lr = 0.35 * state.base_lr
        rad_ema_d = 0.88

    state._last_lr = _set_optimizer_lr(state.optimizer, target_lr, state._last_lr)

    b_fresh = int(x_fresh.shape[0])
    half_b = min(fresh_target, b_fresh)
    amp_dtype = None

    def _one_rad_grad_step(inp: list[torch.Tensor]) -> list[torch.Tensor]:
        xb_i, cpb_i, csb_i, tqb_i, tsb_i, smb_i = inp[0], inp[1], inp[2], inp[3], inp[4], inp[5]
        if amp_dtype is not None:
            with torch.amp.autocast(xb_i.device.type, dtype=amp_dtype):
                qa_raw, sa_raw, qb_raw, sb_raw = state.net(xb_i)
            qa_raw, sa_raw = qa_raw.float(), sa_raw.float()
            qb_raw, sb_raw = qb_raw.float(), sb_raw.float()
        else:
            qa_raw, sa_raw, qb_raw, sb_raw = state.net(xb_i)
        nz_r = int(cpb_i.shape[0])
        t_max_b = torch.maximum(csb_i[:, 6], 250.0 + 50.0 * xb_i[:, :nz_r].float().amax(dim=1))
        pred_both = apply_exact_rad_conservation_closure(
            torch.cat([qa_raw, qb_raw], dim=0),
            torch.cat([sa_raw, sb_raw], dim=0),
            cpb_i.repeat(1, 2),
            csb_i[:, 0].repeat(2), csb_i[:, 1].repeat(2), csb_i[:, 2].repeat(2),
            csb_i[:, 3].repeat(2), csb_i[:, 4].repeat(2), csb_i[:, 5].repeat(2), csb_i[:, 6].repeat(2),
            mu0=csb_i[:, 7].repeat(2),
            t_col_max=t_max_b.repeat(2),
        )
        loss_i, r_olr_i, r_asr_i = _compute_rad_distill_loss(
            None, None, tqb_i, tsb_i, cpb_i, pred_both=pred_both, strat_mask=smb_i,
        )
        # Gauge-fix the constant-shift nullspace of column radiative flux-divergence closure
        loss_i = loss_i + 0.005 * (qa_raw.mean(dim=-1).square().mean() + qb_raw.mean(dim=-1).square().mean())
        # Dead-zone logit regularizer (zero pull toward sigmoid(0)=0.5; only bounds extreme logits)
        loss_i = loss_i + 1.0e-4 * (
            F.relu(qa_raw.abs() - 25.0).square().mean()
            + F.relu(qb_raw.abs() - 25.0).square().mean()
            + F.relu(sa_raw.abs() - 12.0).square().mean()
            + F.relu(sb_raw.abs() - 12.0).square().mean()
        )

        state.optimizer.zero_grad(set_to_none=False)
        loss_i.backward()
        _grads = [p_g.grad for p_g in state.net.parameters() if p_g.grad is not None]
        if _grads:
            for _g in _grads:
                torch.nan_to_num_(_g, nan=0.0, posinf=0.0, neginf=0.0)
        torch.nn.utils.clip_grad_norm_(state.net.parameters(), max_norm=2.0)
        step_optimizer_zero_sync(state.optimizer)
        return [loss_i.detach(), r_olr_i.detach(), r_asr_i.detach()]

    use_cg_rad = can_use_cuda_graph(x_fresh.device)
    last_loss = None
    last_olr = None
    last_asr = None
    _prev_grad_updates = int(state.grad_updates)
    for _ in range(n_steps):
        f_idx = torch.randint(0, b_fresh, (half_b,), device=x_fresh.device)
        xr, cpr, csr, tqr, tsr, smr = state.replay.sample(eff_batch - half_b, return_strat=True)
        xb = torch.cat([x_fresh[f_idx], xr], dim=0)
        cpb = torch.cat([cp_fresh[f_idx], cpr], dim=0).transpose(0, 1).contiguous()  # [nz, B]
        csb = torch.cat([ctx_s_fresh[f_idx], csr], dim=0)
        tqb = torch.cat([tgt_qr_fresh[f_idx], tqr], dim=0).transpose(0, 1).contiguous()  # [nz, B]
        tsb = torch.cat([tgt_s_fresh[f_idx], tsr], dim=0)
        smb = torch.cat([_sf[f_idx], smr], dim=0)

        step_in = [xb, cpb, csb, tqb, tsb, smb]
        if use_cg_rad:
            g_key = ("rad_ml_train", get_obj_cuda_graph_uid(state.net), int(xb.shape[0]), int(xb.shape[1]), int(cpb.shape[0]))
            loss, r_olr, r_asr = run_cuda_graph_train_step(
                g_key, step_in, _one_rad_grad_step, warmup_calls=0, optimizer=state.optimizer,
            )
        else:
            loss, r_olr, r_asr = _one_rad_grad_step(step_in)
        state.grad_updates += 1
        last_loss, last_olr, last_asr = loss, r_olr, r_asr

    if last_loss is not None and state.ema_net is not None:
        _update_ema_weights(state.ema_net, state.net, rad_ema_d)

    sync_every_g = 4 if not is_rad_ready else (16 if state.steps_seen >= max(state.warmup_steps + 32, 64) else 8)
    need_rmse_sync = (
        state.steps_seen == state.warmup_steps - 1
        or (state.ema_val_rmse_olr >= 98.0 and state.ema_val_rmse_asr >= 98.0)
        or ((state.grad_updates // sync_every_g) > (_prev_grad_updates // sync_every_g))
    )
    if last_loss is not None and need_rmse_sync:
        use_shadow_eval = (
            state.shadow_metrics_gpu is not None
            and int(state.shadow_metrics_gpu.numel()) >= 3
            and state.steps_seen >= state.warmup_steps
        )
        ro_src = state.shadow_metrics_gpu[0].detach() if use_shadow_eval else last_olr.detach()
        ra_src = state.shadow_metrics_gpu[2].detach() if use_shadow_eval else last_asr.detach()
        lv, ro, ra = torch.stack([last_loss.detach(), ro_src, ra_src]).cpu().tolist()
        if math.isfinite(lv) and math.isfinite(ro) and math.isfinite(ra):
            uninit_sentinel = (state.ema_val_rmse_olr >= 98.0 and state.ema_val_rmse_asr >= 98.0)
            if uninit_sentinel:
                state.ema_loss = lv
                state.ema_val_rmse_olr = ro
                state.ema_val_rmse_asr = ra
            else:
                alpha = 0.35 if not is_rad_ready else 0.2
                state.ema_loss = (1.0 - alpha) * state.ema_loss + alpha * lv
                state.ema_val_rmse_olr = (1.0 - alpha) * state.ema_val_rmse_olr + alpha * ro
                state.ema_val_rmse_asr = (1.0 - alpha) * state.ema_val_rmse_asr + alpha * ra


@torch.no_grad()
def predict_rad_student_columns(
    state: RadSelfDistillState,
    x_stu: torch.Tensor,        # [M_s, d_in]
    cp_layer: torch.Tensor,     # [nz, M_s]
    s_inc: torch.Tensor,        # [M_s]
    alb_vd: torch.Tensor,       # [M_s]
    alb_vf: torch.Tensor,       # [M_s]
    alb_nd: torch.Tensor,       # [M_s]
    alb_nf: torch.Tensor,       # [M_s]
    emiss_sfc: torch.Tensor,    # [M_s]
    t_sfc: torch.Tensor,        # [M_s]
    chunk_size: int = 196608,
    mu0: torch.Tensor | None = None,  # [M_s]
    use_cuda_graph: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Run batched FP16/BF16 radiation student inference with exact per-subcolumn energy closure."""
    infer_net = state.ema_net if (state.ema_net is not None and state.steps_seen >= state.warmup_steps and state.grad_updates > 0) else state.net
    infer_net.eval()
    m_s = int(x_stu.shape[0])
    nz = int(cp_layer.shape[0])
    dev = x_stu.device
    mu0_eff = mu0 if mu0 is not None else torch.ones_like(s_inc)

    def _rad_pred_core(inp: list[torch.Tensor]) -> list[torch.Tensor]:
        x_i, cp_i, si_i, avd_i, avf_i, and_i, anf_i, em_i, ts_i, mu0_i = inp
        amp_dtype = _get_ossp_amp_dtype(dev, for_training=False)
        use_fused_rad = can_use_elem_metal(cp_i)
        t_max_i = torch.maximum(ts_i, 250.0 + 50.0 * x_i[:, :nz].float().amax(dim=1))
        if m_s <= chunk_size:
            if amp_dtype is not None:
                with torch.amp.autocast(dev.type, dtype=amp_dtype):
                    qa, sa, qb, sb = infer_net(x_i)
            else:
                qa, sa, qb, sb = infer_net(x_i)
            qa_f, sa_f = qa.float(), sa.float()
            qb_f, sb_f = qb.float(), sb.float()
            if use_fused_rad:
                out_c = dispatch_rad_distill_closure_metal(
                    raw_qrad=qa_f, raw_scal=sa_f, cp_layer=cp_i,
                    s_inc=si_i, alb_vd=avd_i, alb_vf=avf_i, alb_nd=and_i,
                    alb_nf=anf_i, emiss_sfc=em_i, t_sfc=ts_i, mu0=mu0_i,
                    raw_qb=qb_f, raw_sb=sb_f, t_col_max=t_max_i,
                )
                unc_v = out_c["unc"]
            else:
                torch.nan_to_num_(qa_f, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(sa_f, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(qb_f, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(sb_f, nan=0.0, posinf=0.0, neginf=0.0)
                # Exact train-inference parity: evaluate nonlinear closure on head_a while keeping
                # |head_a - head_b| for epistemic uncertainty.
                out_c = apply_exact_rad_conservation_closure(
                    qa_f, sa_f,
                    cp_i, si_i, avd_i, avf_i, and_i, anf_i, em_i, ts_i, mu0=mu0_i,
                    t_col_max=t_max_i,
                )
                unc_v = (qa_f - qb_f).abs().mean(dim=1) + (sa_f - sb_f).abs().mean(dim=1)
            return [
                out_c["q_rad"], out_c["sw1_dir"], out_c["sw1_dif"], out_c["sw2_dir"],
                out_c["sw2_dif"], out_c["lw_dn"], out_c["olr"], out_c["asr"], unc_v,
            ]

        q_rad_out = torch.empty((nz, m_s), device=dev, dtype=torch.float32)
        sw1d_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        sw1f_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        sw2d_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        sw2f_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        lwd_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        olr_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        asr_out = torch.empty((m_s,), device=dev, dtype=torch.float32)
        unc_v = torch.empty((m_s,), device=dev, dtype=torch.float32)

        for i0 in range(0, m_s, chunk_size):
            i1 = min(i0 + chunk_size, m_s)
            if amp_dtype is not None:
                with torch.amp.autocast(dev.type, dtype=amp_dtype):
                    qa, sa, qb, sb = infer_net(x_i[i0:i1])
            else:
                qa, sa, qb, sb = infer_net(x_i[i0:i1])
            qa_f, sa_f = qa.float(), sa.float()
            qb_f, sb_f = qb.float(), sb.float()
            if use_fused_rad:
                out_c = dispatch_rad_distill_closure_metal(
                    raw_qrad=qa_f, raw_scal=sa_f, cp_layer=cp_i[:, i0:i1],
                    s_inc=si_i[i0:i1], alb_vd=avd_i[i0:i1], alb_vf=avf_i[i0:i1],
                    alb_nd=and_i[i0:i1], alb_nf=anf_i[i0:i1],
                    emiss_sfc=em_i[i0:i1], t_sfc=ts_i[i0:i1], mu0=mu0_i[i0:i1],
                    raw_qb=qb_f, raw_sb=sb_f, unc_out=unc_v[i0:i1],
                    t_col_max=t_max_i[i0:i1],
                )
            else:
                torch.nan_to_num_(qa_f, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(sa_f, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(qb_f, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nan_to_num_(sb_f, nan=0.0, posinf=0.0, neginf=0.0)
                out_c = apply_exact_rad_conservation_closure(
                    qa_f, sa_f,
                    cp_i[:, i0:i1], si_i[i0:i1],
                    avd_i[i0:i1], avf_i[i0:i1], and_i[i0:i1], anf_i[i0:i1],
                    em_i[i0:i1], ts_i[i0:i1], mu0=mu0_i[i0:i1],
                    t_col_max=t_max_i[i0:i1],
                )
                unc_v[i0:i1] = (qa_f - qb_f).abs().mean(dim=1) + (sa_f - sb_f).abs().mean(dim=1)
            q_rad_out[:, i0:i1] = out_c["q_rad"]
            sw1d_out[i0:i1] = out_c["sw1_dir"]
            sw1f_out[i0:i1] = out_c["sw1_dif"]
            sw2d_out[i0:i1] = out_c["sw2_dir"]
            sw2f_out[i0:i1] = out_c["sw2_dif"]
            lwd_out[i0:i1] = out_c["lw_dn"]
            olr_out[i0:i1] = out_c["olr"]
            asr_out[i0:i1] = out_c["asr"]

        return [
            q_rad_out, sw1d_out, sw1f_out, sw2d_out,
            sw2f_out, lwd_out, olr_out, asr_out, unc_v,
        ]

    live_in = [x_stu, cp_layer, s_inc, alb_vd, alb_vf, alb_nd, alb_nf, emiss_sfc, t_sfc, mu0_eff]
    if use_cuda_graph and can_use_cuda_graph(dev):
        g_key = ("rad_ml_predict", get_obj_cuda_graph_uid(infer_net), m_s, nz, int(x_stu.shape[1]))
        res_t = run_cuda_graph_cached(g_key, live_in, _rad_pred_core, warmup_calls=0, clone_outputs=False, pool_tag="rad_ml_predict")
    else:
        res_t = _rad_pred_core(live_in)

    out = {
        "q_rad": res_t[0],
        "sw1_dir": res_t[1],
        "sw1_dif": res_t[2],
        "sw2_dir": res_t[3],
        "sw2_dif": res_t[4],
        "lw_dn": res_t[5],
        "olr": res_t[6],
        "asr": res_t[7],
    }
    return out, res_t[8]


# ---------------------------------------------------------------------------
# 6. General 2D Kronecker Block Helpers & Teacher-Only Sparse 3D CRM Pool
# ---------------------------------------------------------------------------
def block_avg_2d(
    x: torch.Tensor,
    ny: int,
    nx: int,
    ny_t: int,
    nx_t: int,
) -> torch.Tensor:
    """2D Kronecker block average `[..., ny, nx] -> [..., ny_t, nx_t]` for exact divisors."""
    if ny == ny_t and nx == nx_t:
        return x
    by = ny // ny_t
    bx = nx // nx_t
    lead = x.shape[:-2]
    return x.reshape(*lead, ny_t, by, nx_t, bx).mean(dim=-1).mean(dim=-2)


def block_expand_2d(
    x: torch.Tensor,
    ny_t: int,
    nx_t: int,
    ny: int,
    nx: int,
) -> torch.Tensor:
    """2D Kronecker block expansion `[..., ny_t, nx_t] -> [..., ny, nx]` for exact divisors."""
    if ny == ny_t and nx == nx_t:
        return x
    by = ny // ny_t
    bx = nx // nx_t
    lead = x.shape[:-2]
    return (
        x.reshape(*lead, ny_t, 1, nx_t, 1)
        .expand(*lead, ny_t, by, nx_t, bx)
        .reshape(*lead, ny, nx)
    )


@dataclass
class SparseCRMPool:
    """Teacher-only full-resolution 3D CRM pool with slot-preserving multi-day memory.

    Allocates full `(ny_full, nx_full)` 3D CRM dynamics & ICA/TICA radiation state strictly for
    the `n_pool = ceil(n_cells / stride)` active teachers while all `n_cells` host columns store
    lightweight tile-resolution `(ny_tile, nx_tile)` state in `model.crm`. Works identically for
    arbitrary `(ny_full, nx_full)` and arbitrary `crm_dx`.
    """

    crm: object                      # CRMState on `[nz, n_pool, ny_full, nx_full]`
    q_rad: torch.Tensor              # `[nz, n_pool, ny_full, nx_full]` full-3D radiative heating [K s^-1]
    slot_cell_ids: torch.Tensor      # `[n_pool]` int64 host cell ID per pool slot (`-1` = empty)
    ny_full: int
    nx_full: int
    ny_tile: int
    nx_tile: int
    n_pool: int
    q_rad_valid: bool = False
    slot_age_cpu: list[int] = field(default_factory=list)
    slot_is_strat_cpu: list[bool] = field(default_factory=list)


def init_sparse_crm_pool(
    n_pool: int,
    nz: int,
    ny_full: int,
    nx_full: int,
    ny_tile: int,
    nx_tile: int,
    dx: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    microphysics_scheme: str = "one_moment",
) -> SparseCRMPool:
    """Allocate an empty teacher-only full-3D CRM pool (`~0.15 GB` for 65 x 16x64 @ nz=44)."""
    from aoba.crm import CRMState
    from aoba.turbulence import TKE_MIN

    np_eff = max(int(n_pool), 1)
    sh4 = (int(nz), np_eff, int(ny_full), int(nx_full))
    shw = (int(nz) + 1, np_eff, int(ny_full), int(nx_full))
    mp_s = str(microphysics_scheme)
    use_2m = mp_s in ("two_moment", "six_class_2m")
    use_6c = mp_s == "six_class_2m"
    crm_p = CRMState(
        rho_d=torch.ones(sh4, device=device, dtype=dtype),
        u=torch.zeros(sh4, device=device, dtype=dtype),
        v=torch.zeros(sh4, device=device, dtype=dtype),
        w=torch.zeros(shw, device=device, dtype=dtype),
        theta_m=torch.full(sh4, 300.0, device=device, dtype=dtype),
        q_n=torch.zeros(sh4, device=device, dtype=dtype),
        q_p=torch.zeros(sh4, device=device, dtype=dtype),
        q_v=torch.zeros(sh4, device=device, dtype=dtype),
        q_c=torch.zeros(sh4, device=device, dtype=dtype),
        q_i=torch.zeros(sh4, device=device, dtype=dtype),
        qke=torch.full(sh4, 2.0 * TKE_MIN, device=device, dtype=dtype),
        dx=float(dx),
        dy=float(dx),
        f_coriolis=torch.zeros(np_eff, device=device, dtype=dtype),
        n_c=torch.zeros(sh4, device=device, dtype=dtype) if use_2m else None,
        n_i=torch.zeros(sh4, device=device, dtype=dtype) if use_2m else None,
        q_r=torch.zeros(sh4, device=device, dtype=dtype) if use_6c else None,
        q_s=torch.zeros(sh4, device=device, dtype=dtype) if use_6c else None,
        q_g=torch.zeros(sh4, device=device, dtype=dtype) if use_6c else None,
        n_r=torch.zeros(sh4, device=device, dtype=dtype) if use_6c else None,
        n_s=torch.zeros(sh4, device=device, dtype=dtype) if use_6c else None,
        n_g=torch.zeros(sh4, device=device, dtype=dtype) if use_6c else None,
    )
    return SparseCRMPool(
        crm=crm_p,
        q_rad=torch.zeros(sh4, device=device, dtype=dtype),
        slot_cell_ids=torch.full((np_eff,), -1, device=device, dtype=torch.int64),
        ny_full=int(ny_full),
        nx_full=int(nx_full),
        ny_tile=int(ny_tile),
        nx_tile=int(nx_tile),
        n_pool=np_eff,
        q_rad_valid=False,
        slot_age_cpu=[0] * np_eff,
        slot_is_strat_cpu=[True] * np_eff,
    )


@torch.no_grad()
def sync_sparse_crm_pool(
    pool: SparseCRMPool,
    t_idx: torch.Tensor,            # `[n_t]` int64 desired teacher host cell IDs (`n_t <= pool.n_pool`)
    tile_crm: object,               # `model.crm` at tile resolution `[nz, nc, ny_tile, nx_tile]`
    atmos_rho: torch.Tensor,        # `[nz, nc]` current host dry density
    f_cell: torch.Tensor,           # `[nc]` Coriolis parameter
    *,
    tile_q_rad_4d: torch.Tensor | None = None,  # optional `[nz, nc, ny_tile, nx_tile]` cached rad heating
    step_seed: int = 0,
    n_base: int | None = None,                  # leading count of spatially stratified teachers (excluding OOD)
) -> tuple[torch.Tensor, int]:
    """Synchronize teacher slots in-place without disturbing staying cells' 3D convective memory.

    Returns `(t_idx_ordered, n_active)` where `t_idx_ordered = pool.slot_cell_ids[:n_active]`
    gives the host cell ID corresponding to each contiguous pool slot `0..n_active-1`. Cells
    remaining in `t_idx` (persistent RCEMIP anchors and active multi-day cohorts) keep their
    exact slot and unbroken full-3D state with zero tensor copies. Newly entering cells claim
    vacated slots initialized in one vectorized GPU batch from 2D-expanded tile state plus a
    tiny zero-mean `+-0.10 K` lowest-2 km thermal perturbation to break block symmetry.
    """
    dev = pool.slot_cell_ids.device
    if len(pool.slot_age_cpu) != pool.n_pool:
        pool.slot_age_cpu = [0] * pool.n_pool
    # Zero-CPU-sync fast path when the exact cached `t_idx` tensor object has not rotated
    if (
        getattr(pool, "_sync_cache_ref", None) is t_idx
        and getattr(pool, "_sync_cache_slots_ptr", None) == int(pool.slot_cell_ids.data_ptr())
    ):
        n_act = int(getattr(pool, "_sync_cache_n", min(int(t_idx.numel()), pool.n_pool)))
        for s in range(n_act):
            pool.slot_age_cpu[s] += 1
        pool._rotated_last_sync = False  # type: ignore[attr-defined]
        return pool.slot_cell_ids[:n_act], n_act

    req_list = [int(c) for c in t_idx.detach().cpu().tolist()]
    n_t = min(len(req_list), pool.n_pool)
    req_list = req_list[:n_t]
    req_set = set(req_list)

    cur_cached = getattr(pool, "_cur_ids_cpu", None)
    if cur_cached is not None and getattr(pool, "_cur_ids_ptr", None) == int(pool.slot_cell_ids.data_ptr()):
        cur_list = list(cur_cached)
    else:
        cur_list = [int(c) for c in pool.slot_cell_ids.detach().cpu().tolist()]
    kept_set: set[int] = set()
    vacated_slots: list[int] = []
    for s in range(n_t):
        cid = cur_list[s]
        if cid >= 0 and cid in req_set and cid not in kept_set:
            kept_set.add(cid)
        else:
            vacated_slots.append(s)

    entering_cells = [c for c in req_list if c not in kept_set]
    assert len(entering_cells) == len(vacated_slots), (
        f"SparseCRMPool slot mismatch: {len(entering_cells)} entering vs {len(vacated_slots)} vacated"
    )

    if entering_cells:
        new_slots = torch.tensor(vacated_slots, device=dev, dtype=torch.int64)
        new_cells = torch.tensor(entering_cells, device=dev, dtype=torch.int64)
        ny_f, nx_f = pool.ny_full, pool.nx_full
        ny_t, nx_t = pool.ny_tile, pool.nx_tile
        nz = int(tile_crm.rho_d.shape[0])

        def _exp4(field: torch.Tensor) -> torch.Tensor:
            return block_expand_2d(
                field[:, new_cells], int(field.shape[-2]), int(field.shape[-1]), ny_f, nx_f
            )

        rho_exp = _exp4(tile_crm.rho_d)
        drho = (atmos_rho[:, new_cells] - mean_2d(rho_exp)).unsqueeze(-1).unsqueeze(-1)
        pool.crm.rho_d[:, new_slots] = torch.clamp(rho_exp + drho, min=1.0e-5)
        pool.crm.u[:, new_slots] = _exp4(tile_crm.u)
        pool.crm.v[:, new_slots] = _exp4(tile_crm.v)
        pool.crm.w.index_fill_(1, new_slots, 0.0)

        thm_exp = _exp4(tile_crm.theta_m).contiguous()
        k_pbl = min(nz, max(nz // 5, 4))
        cell_hash = sum(int(c) * 7919 for c in entering_cells) % 1000003
        gen = torch.Generator(device="cpu").manual_seed(104729 + int(step_seed) * 97 + cell_hash)
        noise = (torch.rand((k_pbl, len(entering_cells), ny_f, nx_f), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * 0.10
        noise = (noise - mean_2d(noise, keepdim=True)).to(device=dev, dtype=thm_exp.dtype)
        thm_exp[:k_pbl] = thm_exp[:k_pbl] + noise
        pool.crm.theta_m[:, new_slots] = thm_exp

        pool.crm.q_n[:, new_slots] = _exp4(tile_crm.q_n)
        pool.crm.q_p[:, new_slots] = _exp4(tile_crm.q_p)
        pool.crm.q_v[:, new_slots] = _exp4(tile_crm.q_v)
        pool.crm.q_c[:, new_slots] = _exp4(tile_crm.q_c)
        pool.crm.q_i[:, new_slots] = _exp4(tile_crm.q_i)
        pool.crm.qke[:, new_slots] = _exp4(tile_crm.qke)

        # Optional 2-moment / 6-class 2-moment hydrometeor fields; keep n_c/n_i physically consistent
        # with cloud mass so newly entering student cells never suffer stale-zero n_i snow fallout.
        for opt_attr in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
            src_f = getattr(tile_crm, opt_attr, None)
            if src_f is not None:
                dst_f = getattr(pool.crm, opt_attr, None)
                if dst_f is None:
                    dst_f = torch.zeros_like(pool.crm.q_c)
                    setattr(pool.crm, opt_attr, dst_f)
                exp_v = _exp4(src_f)
                if opt_attr == "n_c":
                    from aoba.microphysics import M_MAX_DROP_KG
                    exp_v = torch.maximum(exp_v, pool.crm.q_c[:, new_slots] / M_MAX_DROP_KG)
                elif opt_attr == "n_i":
                    from aoba.microphysics import M_MAX_ICE_KG
                    exp_v = torch.maximum(exp_v, pool.crm.q_i[:, new_slots] / M_MAX_ICE_KG)
                dst_f[:, new_slots] = exp_v

        # When entering from student tile_crm where q_r/q_s/q_g are zero while q_p > 0, partition
        # q_p at T_FREEZE into q_r/q_s (with consistent n_r/n_s) so reanchor does not wipe q_p.
        if (
            getattr(pool.crm, "q_r", None) is not None
            and getattr(pool.crm, "q_s", None) is not None
            and getattr(pool.crm, "q_g", None) is not None
        ):
            qp_new = torch.clamp(pool.crm.q_p[:, new_slots], min=0.0)
            qr_cur = pool.crm.q_r[:, new_slots]
            qs_cur = pool.crm.q_s[:, new_slots]
            qg_cur = pool.crm.q_g[:, new_slots]
            need_part = ((qr_cur + qs_cur + qg_cur) <= 1.0e-12) & (qp_new > 1.0e-12)
            _, _, t_new = diagnose_pressure_temperature(
                pool.crm.rho_d[:, new_slots],
                pool.crm.theta_m[:, new_slots],
                pool.crm.q_v[:, new_slots],
            )
            is_warm = t_new >= C.T_FREEZE
            qr_new = torch.where(need_part, torch.where(is_warm, qp_new, torch.zeros_like(qp_new)), qr_cur)
            qs_new = torch.where(need_part, torch.where(is_warm, torch.zeros_like(qp_new), qp_new), qs_cur)
            qg_new = torch.where(need_part, torch.zeros_like(qp_new), qg_cur)
            pool.crm.q_r[:, new_slots] = qr_new
            pool.crm.q_s[:, new_slots] = qs_new
            pool.crm.q_g[:, new_slots] = qg_new
            if getattr(pool.crm, "n_r", None) is not None:
                nr_cur = pool.crm.n_r[:, new_slots]
                nr_part = torch.where(qr_new > 1.0e-9, qr_new / 4.0e-7, torch.zeros_like(qr_new))
                pool.crm.n_r[:, new_slots] = torch.where(need_part, nr_part, nr_cur)
            if getattr(pool.crm, "n_s", None) is not None:
                ns_cur = pool.crm.n_s[:, new_slots]
                ns_part = torch.where(qs_new > 1.0e-9, qs_new / 5.0e-8, torch.zeros_like(qs_new))
                pool.crm.n_s[:, new_slots] = torch.where(need_part, ns_part, ns_cur)
            if getattr(pool.crm, "n_g", None) is not None:
                pool.crm.n_g[:, new_slots] = torch.where(
                    need_part, torch.zeros_like(qp_new), pool.crm.n_g[:, new_slots]
                )

        if tile_q_rad_4d is not None:
            pool.q_rad[:, new_slots] = _exp4(tile_q_rad_4d)

        vac_set = set(vacated_slots)
        for s in range(n_t):
            if s in vac_set:
                pool.slot_age_cpu[s] = 0
            else:
                pool.slot_age_cpu[s] += 1
        for s, cid in zip(vacated_slots, entering_cells):
            cur_list[s] = cid
        if n_t < pool.n_pool:
            for s in range(n_t, pool.n_pool):
                cur_list[s] = -1
                pool.slot_age_cpu[s] = 0
        pool.slot_cell_ids.copy_(torch.tensor(cur_list, device=dev, dtype=torch.int64))
        f_new = f_cell[torch.clamp(pool.slot_cell_ids, min=0)]
        if getattr(pool.crm, "f_coriolis", None) is not None and pool.crm.f_coriolis.shape == f_new.shape:
            pool.crm.f_coriolis.copy_(f_new)
        else:
            pool.crm.f_coriolis = f_new
    else:
        for s in range(n_t):
            pool.slot_age_cpu[s] += 1

    base_set = set(req_list[:n_base]) if (n_base is not None and 0 < int(n_base) < n_t) else req_set
    pool.slot_is_strat_cpu = [(cur_list[s] in base_set) for s in range(n_t)] + [False] * (pool.n_pool - n_t)
    pool._cur_ids_cpu = cur_list  # type: ignore[attr-defined]
    pool._cur_ids_ptr = int(pool.slot_cell_ids.data_ptr())  # type: ignore[attr-defined]
    pool._sync_cache_ref = t_idx  # type: ignore[attr-defined]
    pool._sync_cache_slots_ptr = int(pool.slot_cell_ids.data_ptr())  # type: ignore[attr-defined]
    pool._sync_cache_n = n_t  # type: ignore[attr-defined]
    pool._rotated_last_sync = bool(entering_cells)  # type: ignore[attr-defined]
    return pool.slot_cell_ids[:n_t], n_t


@torch.no_grad()
def compute_pool_org_invariants(
    qn_4d: torch.Tensor,    # `[nz, n_t, ny_full, nx_full]`
    w_4d: torch.Tensor,     # `[nz+1, n_t, ny_full, nx_full]`
    dx: float,
    dy: float,
) -> torch.Tensor:
    """Compute the 4 full-3D atmospheric organization invariants `[n_t, 4]` for `subgrid_struct[:, 12:16]`."""
    qn_col_3d = qn_4d.mean(dim=0)
    qn_std, qn_mi, qn_lp = compute_periodic_spatial_stats(qn_col_3d, dx, dy)
    w_rms = torch.sqrt(torch.clamp(mean_2d(w_4d * w_4d).mean(dim=0), min=0.0))
    return torch.stack([
        torch.log1p(torch.clamp(qn_std, min=0.0) * 1.0e3),
        qn_mi,
        torch.log1p(torch.clamp(qn_lp, 0.0, 200.0)),
        torch.clamp(w_rms, 0.0, 10.0),
    ], dim=1).contiguous()
