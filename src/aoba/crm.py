"""3D Compressible Nonhydrostatic HEVI Cloud-Resolving Model (CRM), Zalesak FCT, & RCE Driver.

Implements the embedded doubly periodic 3D Arakawa C-grid / Charney-Phillips nonhydrostatic
CRM (`N_x x N_y = 8 x 8`, `dx = dy = 4 km` default) batched across `N_col` host columns for
both standalone Radiative-Convective Equilibrium (RCE) and 1:1 Superparameterization (SP).

References
----------
- Skamarock et al. (2012, Mon. Wea. Rev., 140, 3090-3105, Sec. 2-3):
  Compressible flux-form moist Euler equations using `(rho_d, Theta_m = rho_d * theta_m)`
  and 3-stage Wicker & Skamarock (2002) RK3 + Horizontally Explicit / Vertically Implicit
  (HEVI) acoustic-gravity integration.
- Klemp, Skamarock, & Dudhia (2007, Mon. Wea. Rev., 135, 2897-2913) &
  Nishizawa et al. (2025, SCALE-RM v5.5.5, Ch. 3 Eqs. 3.1-3.105):
  Off-centered implicit vertical Helmholtz tridiagonal solver on `F_z = rho_d * w`
  guaranteeing exact discrete mass and moist-potential-temperature conservation, plus
  upper-tropospheric/stratospheric Rayleigh sponge damping.
- Zalesak (1979, J. Comput. Phys., 31, 335-362, Eqs. 1-17) &
  SCALE-RM (Nishizawa et al., 2025, App. A.2 Eqs. A.20-A.35):
  Multidimensional positive-definite Flux-Corrected Transport (FCT) combining 1st-order
  monotone donor-cell upwind fluxes with 4th-order centered fluxes.
- Khairoutdinov & Randall (2003, J. Atmos. Sci., 60, 607-623),
  Khairoutdinov, Randall, & DeMott (2005, J. Atmos. Sci., 62, 2136-2154), &
  Yamazaki & Miura (2024, J. Adv. Model. Earth Syst., 16, e2023MS004133):
  3D CRM formulation and large-scale Superparameterization tendency coupling.

AOBA Formulation Reference: Sec. 8.1 & 8.3, Eqs. (8.1)-(8.3) (Embedded Nonhydrostatic RK3-HEVI CRM & Standalone RCE).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import os
import torch

from types import SimpleNamespace

from aoba import constants as C
from aoba.runtime import can_use_cuda_graph, maybe_cuda_compile, resolve_device_index, run_cuda_graph_cached

_CRM_PBL_WZ_CACHE: dict[tuple[int, str, int, torch.dtype], torch.Tensor] = {}
from aoba.biosphere import (
    compute_optimal_soil_water_beta,
    update_daily_acclimation_smith,
    update_daily_lai_root_height,
)
from aoba.kernels import (
    can_use_crm_metal,
    dispatch_crm_fct_advect_metal,
    dispatch_crm_fct_multi_metal,
    dispatch_crm_fct_pair_metal,
    dispatch_crm_post_dyn_pre_mynn_metal,
    dispatch_crm_post_mynn_pre_mp_metal,
    get_crm_ws3_vertical_momentum,
    mean_2d,
    dispatch_crm_fct_quad_metal,
    dispatch_crm_sgs_metal,
    get_fp16_fast_dynamics_default,
    run_crm_rk3_hevi_metal,
    solve_tridiagonal_batched,
)
from aoba.kernels_extra import crm_rk3_tracer_transport_on
from aoba.microphysics import step_microphysics, step_microphysics_two_moment
from aoba.radiation import compute_four_band_radiation
from aoba.surface import SurfaceFluxDiagnostics, SurfaceState, compute_surface_albedos, step_surface
from aoba.thermodynamics import (
    diagnose_pressure_temperature,
    rcemip_analytic_sounding,
    saturation_adjustment,
)
from aoba.turbulence import TKE_MIN, compute_smagorinsky_lilly_3d, step_mynn_level25
from aoba.vertical_grid import VerticalGrid


@dataclass
class CRMState:
    """Batched 3D nonhydrostatic CRM state on `[Nz, N_col, Ny, Nx]` Arakawa C-grid."""

    rho_d: torch.Tensor    # Dry air density [kg m^-3], shape [Nz, N_col, Ny, Nx]
    u: torch.Tensor        # Zonal velocity at x-edges (i+1/2) [m s^-1], shape [Nz, N_col, Ny, Nx]
    v: torch.Tensor        # Meridional velocity at y-edges (j+1/2) [m s^-1], shape [Nz, N_col, Ny, Nx]
    w: torch.Tensor        # Vertical velocity at z-interfaces [m s^-1], shape [Nz+1, N_col, Ny, Nx]
    theta_m: torch.Tensor  # Modified moist potential temperature [K], shape [Nz, N_col, Ny, Nx]
    q_n: torch.Tensor      # Non-precipitating water q_v + q_c + q_i [kg kg^-1], shape [Nz, N_col, Ny, Nx]
    q_p: torch.Tensor      # Precipitating water q_r + q_s + q_g [kg kg^-1], shape [Nz, N_col, Ny, Nx]
    q_v: torch.Tensor      # Diagnosed water vapor mixing ratio [kg kg^-1], shape [Nz, N_col, Ny, Nx]
    q_c: torch.Tensor      # Diagnosed cloud liquid mixing ratio [kg kg^-1], shape [Nz, N_col, Ny, Nx]
    q_i: torch.Tensor      # Diagnosed cloud ice mixing ratio [kg kg^-1], shape [Nz, N_col, Ny, Nx]
    qke: torch.Tensor      # Doubled MYNN subgrid TKE 2*e [m^2 s^-2], shape [Nz, N_col, Ny, Nx]
    dx: float = 4000.0     # Horizontal x-spacing [m]
    dy: float = 4000.0     # Horizontal y-spacing [m]
    f_coriolis: torch.Tensor | None = None  # Column Coriolis parameter [s^-1], shape [N_col]
    n_c: torch.Tensor | None = None  # 2-moment cloud droplet number mixing ratio [kg^-1], [Nz, N_col, Ny, Nx]
    n_i: torch.Tensor | None = None  # 2-moment cloud ice crystal number mixing ratio [kg^-1], [Nz, N_col, Ny, Nx]
    # Optional 6-class 2-moment precipitation hydrometeors (microphysics_scheme == "six_class_2m")
    q_r: torch.Tensor | None = None  # Prognostic rain mass mixing ratio [kg kg^-1]
    q_s: torch.Tensor | None = None  # Prognostic snow mass mixing ratio [kg kg^-1]
    q_g: torch.Tensor | None = None  # Prognostic graupel mass mixing ratio [kg kg^-1]
    n_r: torch.Tensor | None = None  # Prognostic rain number mixing ratio [kg^-1]
    n_s: torch.Tensor | None = None  # Prognostic snow number mixing ratio [kg^-1]
    n_g: torch.Tensor | None = None  # Prognostic graupel number mixing ratio [kg^-1]


@dataclass
class SPTendencies:
    """Horizontal-mean CRM physics/convective tendencies returned to host SCVT columns."""

    dtheta_m_dt: torch.Tensor   # [Nz, N_col] [K s^-1]
    dq_n_dt: torch.Tensor       # [Nz, N_col] [kg kg^-1 s^-1]
    dq_p_dt: torch.Tensor       # [Nz, N_col] [kg kg^-1 s^-1]
    du_dt: torch.Tensor         # [Nz, N_col] [m s^-2]
    dv_dt: torch.Tensor         # [Nz, N_col] [m s^-2]
    precip_rain: torch.Tensor   # Mean surface rain rate [N_col] [kg m^-2 s^-1]
    precip_snow: torch.Tensor   # Mean surface snow/ice rate [N_col] [kg m^-2 s^-1]
    precip_rain_sub: torch.Tensor | None = None  # Subcolumn rain rate [N_col, Ny, Nx] [kg m^-2 s^-1]
    precip_snow_sub: torch.Tensor | None = None  # Subcolumn snow/ice rate [N_col, Ny, Nx] [kg m^-2 s^-1]
    gw_tau_x: torch.Tensor | None = None         # Resolved SP-CRM lid zonal momentum flux [N_col] [Pa]
    gw_tau_y: torch.Tensor | None = None         # Resolved SP-CRM lid meridional momentum flux [N_col] [Pa]
    q_out_plume_diag: torch.Tensor | None = None  # Buoyant-updraft cloud->precip [Nz, N_col] [kg kg^-1 per host step]
    q_out_tot_diag: torch.Tensor | None = None    # Total cloud->precip [Nz, N_col] [kg kg^-1 per host step]
    m_up_diag: torch.Tensor | None = None         # Buoyant-updraft mass flux [Nz, N_col] [kg m^-2 per host step]
    q_precip_net_diag: torch.Tensor | None = None # Layer-net precip source (formation - evap) [Nz, N_col] [kg kg^-1 per host step]


# ---------------------------------------------------------------------------
# 1. Exact Discrete Hydrostatic Initialization
# ---------------------------------------------------------------------------
def build_discrete_hydrostatic_rcemip_crm(
    vgrid: VerticalGrid,
    n_col: int = 1,
    ny: int = 8,
    nx: int = 8,
    dx: float = 4000.0,
    dy: float = 4000.0,
    t_sfc: float = 300.0,
    p_sfc: float = 101480.0,
    f_coriolis: float = 0.0,
    pert_amplitude_k: float = 0.05,
    seed: int = 42,
    microphysics_scheme: str = "one_moment",
) -> CRMState:
    """Initialize a discretely hydrostatic RCEMIP 3D CRM state on `vgrid.device`.

    Iteratively refines dry density `rho_d[k]` from the analytic Wing et al. (2018) sounding
    in `float64` so that discrete vertical pressure differences satisfy:

        (p[k] - p[k-1]) / dz_w[k] + 0.5 * (rho_tot[k] + rho_tot[k-1]) * g == 0

    to machine precision before casting to `vgrid.dtype`, preventing spurious startup acoustic
    waves on `float32` GPU.
    """
    dev = vgrid.zeta_c.device
    dtype = vgrid.zeta_c.dtype
    nz = vgrid.nz

    z_c64 = vgrid.zeta_c.cpu().to(dtype=torch.float64)
    z_w64 = vgrid.zeta_w.cpu().to(dtype=torch.float64)
    prof = rcemip_analytic_sounding(z_c64, z_w64, sst=t_sfc, p_sfc=p_sfc)

    temp = prof["temp_c"].clone()     # [Nz]
    qv = prof["qv_c"].clone()         # [Nz]
    gamma = C.GAMMA_D

    # Integrate discrete hydrostatic pressure from p_sfc upward
    dz_0 = float(z_c64[0] - z_w64[0])
    tv_0 = temp[0] * (1.0 + C.RV_OVER_RD * qv[0]) / (1.0 + qv[0])
    p_col = torch.empty(nz, dtype=torch.float64)
    p_col[0] = p_sfc * torch.exp(-C.GRAVITY * dz_0 / (C.R_D * tv_0))

    rho_d_col = p_col.clone()
    rho_d_col[0] = p_col[0] / (C.R_D * temp[0] * (1.0 + C.RV_OVER_RD * qv[0]))

    for k in range(1, nz):
        dz_wk = float(z_c64[k] - z_c64[k - 1])
        rho_tot_below = rho_d_col[k - 1] * (1.0 + qv[k - 1])
        # Solve p_k - p_{k-1} + 0.5 * dz_wk * g * (rho_tot_below + p_k * (1 + qv_k) / (R_d * T_k * (1 + rv/rd * qv_k))) = 0
        fac_k = (1.0 + qv[k]) / (C.R_D * temp[k] * (1.0 + C.RV_OVER_RD * qv[k]))
        p_col[k] = (p_col[k - 1] - 0.5 * dz_wk * C.GRAVITY * rho_tot_below) / (
            1.0 + 0.5 * dz_wk * C.GRAVITY * fac_k
        )
        rho_d_col[k] = p_col[k] / (C.R_D * temp[k] * (1.0 + C.RV_OVER_RD * qv[k]))

    # Exact theta_m consistent with full compressible EOS p = p_0 * (R_d * rho_d * theta_m / p_0)^gamma
    theta_m_col = (C.P_REF / (C.R_D * rho_d_col)) * torch.pow(p_col / C.P_REF, 1.0 / gamma)

    shape4 = (nz, n_col, ny, nx)
    rho_d = rho_d_col.to(device=dev, dtype=dtype).view(nz, 1, 1, 1).expand(shape4).clone()
    theta_m = theta_m_col.to(device=dev, dtype=dtype).view(nz, 1, 1, 1).expand(shape4).clone()
    q_v = qv.to(device=dev, dtype=dtype).view(nz, 1, 1, 1).expand(shape4).clone()

    if pert_amplitude_k > 0.0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        # Zero-mean random boundary-layer thermal noise in lowest 4 levels (Wing et al., 2018)
        noise = (torch.rand((4, n_col, ny, nx), generator=gen, dtype=torch.float32) - 0.5) * 2.0 * pert_amplitude_k
        noise = noise - mean_2d(noise, keepdim=True)
        theta_m[:4] = theta_m[:4] + noise.to(device=dev, dtype=dtype)

    zeros = torch.zeros(shape4, device=dev, dtype=dtype)
    w = torch.zeros((nz + 1, n_col, ny, nx), device=dev, dtype=dtype)
    qke = torch.full(shape4, 2.0 * TKE_MIN, device=dev, dtype=dtype)
    f_cor = None if abs(float(f_coriolis)) <= 1.0e-12 else torch.full((n_col,), f_coriolis, device=dev, dtype=dtype)
    mp_key = str(microphysics_scheme).strip().lower()
    use_2m = mp_key in ("two_moment", "six_class_2m")
    use_6c = mp_key == "six_class_2m"

    return CRMState(
        rho_d=rho_d,
        u=zeros.clone(),
        v=zeros.clone(),
        w=w,
        theta_m=theta_m,
        q_n=q_v.clone(),
        q_p=zeros.clone(),
        q_v=q_v,
        q_c=zeros.clone(),
        q_i=zeros.clone(),
        qke=qke,
        dx=dx,
        dy=dy,
        f_coriolis=f_cor,
        n_c=zeros.clone() if use_2m else None,
        n_i=zeros.clone() if use_2m else None,
        q_r=zeros.clone() if use_6c else None,
        q_s=zeros.clone() if use_6c else None,
        q_g=zeros.clone() if use_6c else None,
        n_r=zeros.clone() if use_6c else None,
        n_s=zeros.clone() if use_6c else None,
        n_g=zeros.clone() if use_6c else None,
    )


# ---------------------------------------------------------------------------
# 2. Zalesak (1979) 3D Positive-Definite Flux-Corrected Transport (FCT)
# ---------------------------------------------------------------------------
def fct_advect_3d(
    q: torch.Tensor,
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
    """Advect non-negative tracer `q` over `dt` with exact conservation & positivity.

    Parameters
    ----------
    q : torch.Tensor
        Tracer mixing ratio `[Nz, N_col, Ny, Nx]`, `q >= 0`.
    rho_old, rho_new : torch.Tensor
        Dry air density before and after mass continuity step `[Nz, N_col, Ny, Nx]`, satisfying
        `rho_new == rho_old - dt * (div_x(fx) + div_y(fy) + div_z(fz))`.
    fx, fy : torch.Tensor
        Horizontal mass fluxes `[Nz, N_col, Ny, Nx]` at `(i+1/2, j)` and `(i, j+1/2)` [kg m^-2 s^-1].
    fz : torch.Tensor
        Vertical mass flux `[Nz+1, N_col, Ny, Nx]` at interfaces `k-1/2` (`fz[0] == fz[Nz] == 0`).
    dz_c : torch.Tensor
        Layer thickness `[Nz]` or `[Nz, 1, 1, 1]` [m].

    References
    ----------
    - Zalesak (1979, J. Comput. Phys., 31, Eqs. 1-17).
    - Nishizawa et al. (2025, SCALE-RM v5.5.5, App. A.2 Eqs. A.20-A.35).
    """
    nz = q.shape[0]
    if can_use_crm_metal(rho_old) and can_use_crm_metal(q):
        return dispatch_crm_fct_advect_metal(
            q.unsqueeze(0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt
        )[0]
    dz = dz_c.view(nz, -1, 1, 1)
    eps = 1.0e-20

    # Implicit-vertical, explicit-horizontal low-order donor-cell predictor:
    # Exact conservative Courant emptying factor c_out in (0, 1] prevents negative donor undershoots
    # (and resulting max(..., 0) mass creation) whenever horizontal 2D CFL exceeds 1.0 under extreme
    # vertical wind shear; c_out == 1.0 identically for all CFL_h <= 1.0.
    out_rate = (
        (torch.clamp(fx, min=0.0) - torch.roll(torch.clamp(fx, max=0.0), shifts=1, dims=-1)) / dx
    )
    if q.shape[-2] > 1:
        out_rate = out_rate + (
            (torch.clamp(fy, min=0.0) - torch.roll(torch.clamp(fy, max=0.0), shifts=1, dims=-2)) / dy
        )
    c_out = torch.clamp(torch.clamp(rho_old, min=1.0e-8) / torch.clamp(dt * out_rate, min=1.0e-30), max=1.0)
    q_eff = q * c_out
    q_eff_xp1 = torch.roll(q_eff, shifts=-1, dims=-1)
    fl_x = torch.clamp(fx, min=0.0) * q_eff + torch.clamp(fx, max=0.0) * q_eff_xp1

    # fy[j] sits at face (j + 1/2) between cell j and cell (j + 1) mod Ny
    q_yp1 = torch.roll(q, shifts=-1, dims=-2)
    q_ym1 = torch.roll(q, shifts=1, dims=-2)
    q_yp2 = torch.roll(q, shifts=-2, dims=-2)
    q_eff_yp1 = torch.roll(q_eff, shifts=-1, dims=-2)
    fl_y = torch.clamp(fy, min=0.0) * q_eff + torch.clamp(fy, max=0.0) * q_eff_yp1

    # Strictly mass-conserving, constant-preserving, and unconditionally monotone for any |w|*dt/dz.
    div_fl_h = (
        (fl_x - torch.roll(fl_x, shifts=1, dims=-1)) / dx
        + (fl_y - torch.roll(fl_y, shifts=1, dims=-2)) / dy
    )
    rhs_m = torch.clamp(rho_old * dz * q - dt * dz * div_fl_h, min=0.0)
    rho_safe = torch.clamp(rho_new, min=1.0e-8)
    fz_int = fz[1:-1]
    fz_pos = torch.clamp(fz_int, min=0.0)
    fz_neg = torch.clamp(fz_int, max=0.0)
    z0 = torch.zeros_like(q[0:1])
    dl_v = torch.cat([z0, -dt * fz_pos], dim=0)
    du_v = torch.cat([dt * fz_neg, z0], dim=0)
    diag_v = rho_safe * dz + torch.cat([dt * fz_pos, z0], dim=0) - torch.cat([z0, dt * fz_neg], dim=0)
    q_td = torch.clamp(solve_tridiagonal_batched(dl_v, diag_v, du_v, rhs_m), min=0.0)

    fl_z = torch.zeros_like(fz)
    fl_z[1:-1] = fz_pos * q_td[:-1] + fz_neg * q_td[1:]

    # --- 2. High-order 4th-order centered horizontal & 2nd/4th-order vertical fluxes ---
    def high_order(qh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fh_x = fx * ((-torch.roll(qh, 1, -1) + 7.0 * qh + 7.0 * torch.roll(qh, -1, -1) - torch.roll(qh, -2, -1)) / 12.0)
        fh_y = fy * ((-torch.roll(qh, 1, -2) + 7.0 * qh + 7.0 * torch.roll(qh, -1, -2) - torch.roll(qh, -2, -2)) / 12.0)
        fh_z = torch.zeros_like(fz)
        fh_z[1:-1] = fz_int * (0.5 * (qh[:-1] + qh[1:]))
        if nz >= 4:
            fh_z[2:-2] = fz[2:-2] * ((-qh[:-3] + 7.0 * qh[1:-2] + 7.0 * qh[2:-1] - qh[3:]) / 12.0)
        return fh_x, fh_y, fh_z

    fh_x, fh_y, fh_z = high_order(q)
    # AOBA Formulation Eq. (8.7j): fluxes of the third Wicker & Skamarock (2002) RK3 stage
    rk3 = q.shape[-1] > 1 and q.shape[-2] > 1 and crm_rk3_tracer_transport_on()
    if rk3:
        for frac in (1.0 / 3.0, 0.5):
            div = (
                (fh_x - torch.roll(fh_x, 1, -1)) / dx + (fh_y - torch.roll(fh_y, 1, -2)) / dy + (fh_z[1:] - fh_z[:-1]) / dz
            )
            fh_x, fh_y, fh_z = high_order((rho_old * q - frac * dt * div) / (rho_old + frac * (rho_new - rho_old)))

    # Anti-diffusive fluxes A = F^H - F^L
    ax = fh_x - fl_x
    ay = fh_y - fl_y
    az = fh_z - fl_z

    # --- 3. Local neighborhood bounds q_max, q_min from (q, q_td) ---
    q_hi0 = torch.maximum(q, q_td)
    q_lo0 = torch.minimum(q, q_td)

    q_max = torch.maximum(
        q_hi0,
        torch.maximum(
            torch.maximum(torch.roll(q_hi0, 1, -1), torch.roll(q_hi0, -1, -1)),
            torch.maximum(torch.roll(q_hi0, 1, -2), torch.roll(q_hi0, -1, -2)),
        ),
    )
    q_min = torch.minimum(
        q_lo0,
        torch.minimum(
            torch.minimum(torch.roll(q_lo0, 1, -1), torch.roll(q_lo0, -1, -1)),
            torch.minimum(torch.roll(q_lo0, 1, -2), torch.roll(q_lo0, -1, -2)),
        ),
    )
    # Include vertical neighbors
    q_z_up = torch.cat([q_hi0[1:], q_hi0[-1:]], dim=0)
    q_z_dn = torch.cat([q_hi0[:1], q_hi0[:-1]], dim=0)
    q_max = torch.maximum(q_max, torch.maximum(q_z_up, q_z_dn))

    q_zlo_up = torch.cat([q_lo0[1:], q_lo0[-1:]], dim=0)
    q_zlo_dn = torch.cat([q_lo0[:1], q_lo0[:-1]], dim=0)
    q_min = torch.minimum(q_min, torch.minimum(q_zlo_up, q_zlo_dn))

    # --- 4. Zalesak P^+, P^-, Q^+, Q^-, R^+, R^- (SCALE-RM Eqs. A.27-A.34) ---
    ax_im1 = torch.roll(ax, shifts=1, dims=-1)
    ay_jm1 = torch.roll(ay, shifts=1, dims=-2)

    # Net incoming anti-diffusive mass per unit volume * dt
    p_plus = dt * (
        (torch.clamp(ax_im1, min=0.0) - torch.clamp(ax, max=0.0)) / dx
        + (torch.clamp(ay_jm1, min=0.0) - torch.clamp(ay, max=0.0)) / dy
        + (torch.clamp(az[:-1], min=0.0) - torch.clamp(az[1:], max=0.0)) / dz
    )
    # Net outgoing anti-diffusive mass per unit volume * dt
    p_minus = dt * (
        (torch.clamp(ax, min=0.0) - torch.clamp(ax_im1, max=0.0)) / dx
        + (torch.clamp(ay, min=0.0) - torch.clamp(ay_jm1, max=0.0)) / dy
        + (torch.clamp(az[1:], min=0.0) - torch.clamp(az[:-1], max=0.0)) / dz
    )

    if rk3:  # positivity limit only: no upper bound, lower bound zero
        q_max, q_min = torch.full_like(q_max, 1.0e30), torch.zeros_like(q_min)
    q_plus = rho_safe * torch.clamp(q_max - q_td, min=0.0)
    q_minus = rho_safe * torch.clamp(q_td - q_min, min=0.0)

    r_plus = torch.where(p_plus > eps, torch.clamp(q_plus / (p_plus + eps), 0.0, 1.0), torch.ones_like(q_td))
    r_minus = torch.where(p_minus > eps, torch.clamp(q_minus / (p_minus + eps), 0.0, 1.0), torch.ones_like(q_td))

    # Face limiters C_x, C_y, C_z in [0, 1]
    rp_xp1 = torch.roll(r_plus, shifts=-1, dims=-1)
    rm_xp1 = torch.roll(r_minus, shifts=-1, dims=-1)
    cx = torch.where(ax >= 0.0, torch.minimum(r_minus, rp_xp1), torch.minimum(r_plus, rm_xp1))

    rp_yp1 = torch.roll(r_plus, shifts=-1, dims=-2)
    rm_yp1 = torch.roll(r_minus, shifts=-1, dims=-2)
    cy = torch.where(ay >= 0.0, torch.minimum(r_minus, rp_yp1), torch.minimum(r_plus, rm_yp1))

    cz = torch.zeros_like(az)
    cz[1:-1] = torch.where(
        az[1:-1] >= 0.0,
        torch.minimum(r_minus[:-1], r_plus[1:]),
        torch.minimum(r_plus[:-1], r_minus[1:]),
    )

    ax_lim = cx * ax
    ay_lim = cy * ay
    az_lim = cz * az

    div_anti = (
        (ax_lim - torch.roll(ax_lim, shifts=1, dims=-1)) / dx
        + (ay_lim - torch.roll(ay_lim, shifts=1, dims=-2)) / dy
        + (az_lim[1:] - az_lim[:-1]) / dz
    )
    q_final = torch.clamp(q_td - (dt / rho_safe) * div_anti, min=0.0)
    return q_final


# ---------------------------------------------------------------------------
# 3. 3D Compressible Nonhydrostatic RK3-HEVI Dynamical Step
# ---------------------------------------------------------------------------
def _compute_3d_sgs_tendencies(
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    theta_m: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    dz_w: torch.Tensor,
    dt_sub: float = 0.0,
    q_n: torch.Tensor | None = None,
    thm_is_coupled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute anisotropic 3D Smagorinsky-Lilly SGS momentum & heat tendencies (SCALE-RM Sec. 8.1.2)."""
    nz, _, ny, _ = rho_d.shape
    inv_h2 = (1.0 / (dx * dx)) + ((1.0 / (dy * dy)) if ny > 1 else 0.0)
    nu_max = (0.12 / (max(dt_sub, 1.0) * inv_h2)) if dt_sub > 0.0 else 0.0
    if can_use_crm_metal(rho_d):
        dz_w_int = dz_w if dz_w.shape[0] == nz - 1 else dz_w[1:-1]
        return dispatch_crm_sgs_metal(
            rho_d, u, v, w, theta_m, dx, dy, dz_c, dz_w_int, C.GRAVITY, 0.18,
            nu_max=nu_max, q_n=q_n, thm_is_coupled=thm_is_coupled,
        )
    if thm_is_coupled:
        theta_m = theta_m / torch.clamp(rho_d, min=1.0e-8)
    dz = dz_c.view(nz, -1, 1, 1)
    dz_int = dz_w.view(nz - 1, -1, 1, 1) if dz_w.shape[0] == nz - 1 else dz_w[1:-1].view(nz - 1, -1, 1, 1)

    # Velocity gradients at cell centers for strain-rate magnitude |S|
    du_dx = (u - torch.roll(u, 1, -1)) / dx
    dv_dy = (v - torch.roll(v, 1, -2)) / dy
    dw_dz = (w[1:] - w[:-1]) / dz

    u_c = 0.5 * (u + torch.roll(u, 1, -1))
    v_c = 0.5 * (v + torch.roll(v, 1, -2))
    du_dy = 0.5 * (torch.roll(u_c, -1, -2) - torch.roll(u_c, 1, -2)) / dy
    dv_dx = 0.5 * (torch.roll(v_c, -1, -1) - torch.roll(v_c, 1, -1)) / dx

    du_dz_int = (u_c[1:] - u_c[:-1]) / dz_int
    dv_dz_int = (v_c[1:] - v_c[:-1]) / dz_int
    du_dz = torch.zeros_like(u_c)
    dv_dz = torch.zeros_like(v_c)
    du_dz[:-1] += 0.5 * du_dz_int
    du_dz[1:] += 0.5 * du_dz_int
    dv_dz[:-1] += 0.5 * dv_dz_int
    dv_dz[1:] += 0.5 * dv_dz_int

    s2 = (
        2.0 * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz)
        + (du_dy + dv_dx) ** 2
        + du_dz * du_dz
        + dv_dz * dv_dz
    )
    strain_mag = torch.sqrt(torch.clamp(s2, min=1.0e-12))

    theta_v = theta_m / torch.clamp(1.0 + q_n, min=1.0) if q_n is not None else theta_m
    dth_dz_int = (theta_v[1:] - theta_v[:-1]) / dz_int
    n2_int = (C.GRAVITY / torch.clamp(0.5 * (theta_v[1:] + theta_v[:-1]), min=200.0)) * dth_dz_int
    n2 = torch.zeros_like(theta_m)
    n2[:-1] += 0.5 * n2_int
    n2[1:] += 0.5 * n2_int

    nu_sgs, d_sgs = compute_smagorinsky_lilly_3d(strain_mag, n2, dx, dy, dz)
    nu_bg = 0.001 * (dx * dy) / 10.0  # light background horizontal numerical filter (preserves nascent 2-km thermals)
    if nu_max > 0.0:
        nu_sgs = torch.clamp(nu_sgs, max=max(nu_max - nu_bg, 0.0))
        d_sgs = torch.clamp(d_sgs, max=nu_max)

    # Conservative C-grid eddy stress divergences (vertical PBL turbulence is handled implicitly by MYNN 2.5)
    nu_tot = nu_sgs + nu_bg
    nu_xp1 = torch.roll(nu_tot, -1, -1)
    nu_yp1 = torch.roll(nu_tot, -1, -2) if ny > 1 else nu_tot
    nu_xy = 0.25 * (nu_tot + nu_xp1 + nu_yp1 + (torch.roll(nu_xp1, -1, -2) if ny > 1 else nu_xp1))

    du_sgs = (
        nu_xp1 * (torch.roll(u, -1, -1) - u)
        - nu_tot * (u - torch.roll(u, 1, -1))
    ) / (dx * dx)
    if ny > 1:
        du_sgs = du_sgs + (
            nu_xy * (torch.roll(u, -1, -2) - u)
            - torch.roll(nu_xy, 1, -2) * (u - torch.roll(u, 1, -2))
        ) / (dy * dy)

    dv_sgs = (
        nu_xy * (torch.roll(v, -1, -1) - v)
        - torch.roll(nu_xy, 1, -1) * (v - torch.roll(v, 1, -1))
    ) / (dx * dx)
    if ny > 1:
        dv_sgs = dv_sgs + (
            nu_yp1 * (torch.roll(v, -1, -2) - v)
            - nu_tot * (v - torch.roll(v, 1, -2))
        ) / (dy * dy)

    nu_w_int = 0.5 * (nu_sgs[:-1] + nu_sgs[1:]) + nu_bg
    nu_wx = 0.5 * (nu_w_int + torch.roll(nu_w_int, -1, -1))
    w_int = w[1:-1]
    dw_int = (
        nu_wx * (torch.roll(w_int, -1, -1) - w_int)
        - torch.roll(nu_wx, 1, -1) * (w_int - torch.roll(w_int, 1, -1))
    ) / (dx * dx)
    if ny > 1:
        nu_wy = 0.5 * (nu_w_int + torch.roll(nu_w_int, -1, -2))
        dw_int = dw_int + (
            nu_wy * (torch.roll(w_int, -1, -2) - w_int)
            - torch.roll(nu_wy, 1, -2) * (w_int - torch.roll(w_int, 1, -2))
        ) / (dy * dy)

    # Conservative horizontal scalar SGS flux for Theta_m
    d_x = 0.5 * (d_sgs + torch.roll(d_sgs, -1, -1))
    d_y = 0.5 * (d_sgs + torch.roll(d_sgs, -1, -2))
    rho_x = 0.5 * (rho_d + torch.roll(rho_d, -1, -1))
    rho_y = 0.5 * (rho_d + torch.roll(rho_d, -1, -2))
    fth_x = -rho_x * d_x * (torch.roll(theta_m, -1, -1) - theta_m) / dx
    fth_y = -rho_y * d_y * (torch.roll(theta_m, -1, -2) - theta_m) / dy
    d_Thm_sgs = -(fth_x - torch.roll(fth_x, 1, -1)) / dx - (fth_y - torch.roll(fth_y, 1, -2)) / dy

    dw_sgs = torch.zeros_like(w)
    dw_sgs[1:-1] = dw_int

    return du_sgs, dv_sgs, dw_sgs, d_Thm_sgs


def _ws3_horizontal_advect(
    q: torch.Tensor,
    u_left: torch.Tensor,
    v_bot: torch.Tensor,
    dx: float,
    dy: float,
    dtau: float = 0.0,
) -> torch.Tensor:
    """3rd-order Wicker-Skamarock (2002) upwind-biased horizontal momentum advection.

    Evaluated in cancellation-free flux-difference form on the control-volume faces
    surrounding `q` (`u_left` on the `-x` face and `v_bot` on the `-y` face), avoiding
    finite-time shock blowup of non-conservative 2nd-order centered `-u du/dx`.
    """
    qx_m2 = torch.roll(q, 2, -1)
    qx_m1 = torch.roll(q, 1, -1)
    qx_p1 = torch.roll(q, -1, -1)
    q_x_left = (
        (-qx_m2 + 7.0 * qx_m1 + 7.0 * q - qx_p1)
        + torch.sign(u_left) * (qx_p1 - 3.0 * q + 3.0 * qx_m1 - qx_m2)
    ) / 12.0
    q_x_right = torch.roll(q_x_left, -1, -1)
    u_right = torch.roll(u_left, -1, -1)

    qy_m2 = torch.roll(q, 2, -2)
    qy_m1 = torch.roll(q, 1, -2)
    qy_p1 = torch.roll(q, -1, -2)
    q_y_bot = (
        (-qy_m2 + 7.0 * qy_m1 + 7.0 * q - qy_p1)
        + torch.sign(v_bot) * (qy_p1 - 3.0 * q + 3.0 * qy_m1 - qy_m2)
    ) / 12.0
    q_y_top = torch.roll(q_y_bot, -1, -2)
    v_top = torch.roll(v_bot, -1, -2)

    adv_raw = (
        -(u_right * (q_x_right - q) - u_left * (q_x_left - q)) / dx
        - (v_top * (q_y_top - q) - v_bot * (q_y_bot - q)) / dy
    )
    if dtau > 0.0:
        u_max = torch.maximum(torch.abs(u_left), torch.abs(u_right))
        v_max = torch.maximum(torch.abs(v_bot), torch.abs(v_top))
        cfl_h = torch.clamp((u_max / dx + v_max / dy) * (dtau / 0.85), min=1.0)
        return adv_raw / cfl_h
    return adv_raw


def _upwind_vertical_advect(
    q: torch.Tensor,
    w_int: torch.Tensor,
    dz_w_int: torch.Tensor,
    dtau: float = 0.0,
) -> torch.Tensor:
    """First-order upwind vertical advection tendency `-w * dq/dz` with semi-implicit CFL bound."""
    dq_dz_int = (q[1:] - q[:-1]) / dz_w_int
    if dtau > 0.0:
        w_eff = w_int / torch.clamp(torch.abs(w_int) * (dtau / 0.45) / dz_w_int, min=1.0)
    else:
        w_eff = w_int
    out = torch.zeros_like(q)
    out[1:] += -torch.clamp(w_eff, min=0.0) * dq_dz_int
    out[:-1] += -torch.clamp(w_eff, max=0.0) * dq_dz_int
    return out


def _ws3_vertical_advect(
    q: torch.Tensor,
    w_int: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    dtau: float = 0.0,
) -> torch.Tensor:
    """3rd-order Wicker-Skamarock (2002) upwind-biased vertical momentum advection.

    Same flux-difference (advective) form as `_ws3_horizontal_advect`: a uniform `q` has zero tendency.
    A first-order upwind `-w dq/dz` would mix the horizontal-mean wind with a numerical diffusivity of
    `<|w|> dz / 2`, even where the mean `w` is zero.
    The lowest and highest interior interfaces use the 2nd-order centered face value.
    """
    if dtau > 0.0:
        w_eff = w_int / torch.clamp(torch.abs(w_int) * (dtau / 0.45) / dz_w_int, min=1.0)
    else:
        w_eff = w_int
    q_f = 0.5 * (q[1:] + q[:-1])
    if q.shape[0] >= 4:
        qm, q0, q1, q2 = q[:-3], q[1:-2], q[2:-1], q[3:]
        q_f[1:-1] = (
            (-qm + 7.0 * q0 + 7.0 * q1 - q2)
            + torch.sign(w_eff[1:-1]) * (q2 - 3.0 * q1 + 3.0 * q0 - qm)
        ) / 12.0
    out = torch.zeros_like(q)
    out[:-1] -= w_eff * (q_f - q[:-1])
    out[1:] += w_eff * (q_f - q[1:])
    return out / dz_c


def _crm_fast_acoustic_hevi_torch(
    n_ac: int,
    dt_ac: float,
    beta_hevi: float,
    gravity: float,
    dx: float,
    dy: float,
    accum_fluxes: bool,
    dtau: float,
    rho0: torch.Tensor,
    Thm0: torch.Tensor,
    u0: torch.Tensor,
    v0: torch.Tensor,
    w0: torch.Tensor,
    rho_x: torch.Tensor,
    rho_y: torch.Tensor,
    rtot_x_inv: torch.Tensor,
    rtot_y_inv: torch.Tensor,
    thm_x_eff: torch.Tensor,
    thm_y_eff: torch.Tensor,
    pres_s: torch.Tensor,
    dp_dThm_s: torch.Tensor,
    Thm_s: torch.Tensor,
    q_load: torch.Tensor,
    tend_u_slow: torch.Tensor,
    tend_v_slow: torch.Tensor,
    tend_w_slow: torch.Tensor,
    tend_Thm_slow: torch.Tensor,
    rho_dw: torch.Tensor,
    rho_tot_w: torch.Tensor,
    thm_w: torch.Tensor,
    dl: torch.Tensor,
    diag: torch.Tensor,
    du: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    sponge_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """JIT-compiled split-explicit CRM horizontal acoustic + vertical HEVI inner loop."""
    rho_k = rho0
    Thm_k = Thm0
    u_k = u0
    v_k = v0
    w_k = w0

    fx_acc = torch.zeros_like(rho0)
    fy_acc = torch.zeros_like(rho0)
    fz_acc = torch.zeros_like(w0)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    rho_dw_safe = torch.clamp(rho_dw, min=1.0e-8)
    rho_tot_w_safe = torch.clamp(rho_tot_w, min=1.0e-8)
    K_tri = diag.shape[0]

    for _ in range(n_ac):
        p_k = pres_s + dp_dThm_s * (Thm_k - Thm_s)
        pgf_u = -(torch.roll(p_k, -1, -1) - p_k) * inv_dx * rtot_x_inv
        pgf_v = -(torch.roll(p_k, -1, -2) - p_k) * inv_dy * rtot_y_inv

        u_next = u_k + dt_ac * (tend_u_slow + pgf_u)
        v_next = v_k + dt_ac * (tend_v_slow + pgf_v)

        fx_k = rho_x * (1.10 * u_next - 0.10 * u_k)
        fy_k = rho_y * (1.10 * v_next - 0.10 * v_k)
        thm_live = Thm_k / torch.clamp(rho_k, min=1.0e-8)
        if dtau > 0.0:
            c_l1 = (torch.abs(u_k) * inv_dx + torch.abs(v_k) * inv_dy) * dtau
            w_upw = torch.clamp((c_l1 - 0.80) * 2.5, min=0.0, max=1.0)
            thm_upw_x = torch.where(fx_k >= 0.0, thm_live, torch.roll(thm_live, -1, -1))
            thm_upw_y = torch.where(fy_k >= 0.0, thm_live, torch.roll(thm_live, -1, -2))
            thm_fx = thm_x_eff + w_upw * (thm_upw_x - thm_x_eff)
            thm_fy = thm_y_eff + w_upw * (thm_upw_y - thm_y_eff)
        else:
            thm_fx = thm_x_eff
            thm_fy = thm_y_eff
        fTh_x = fx_k * thm_fx
        fTh_y = fy_k * thm_fy

        div_h_rho = (fx_k - torch.roll(fx_k, 1, -1)) * inv_dx + (fy_k - torch.roll(fy_k, 1, -2)) * inv_dy
        div_h_Thm = (fTh_x - torch.roll(fTh_x, 1, -1)) * inv_dx + (fTh_y - torch.roll(fTh_y, 1, -2)) * inv_dy

        fz_old = torch.zeros_like(w_k)
        fz_old[1:-1] = rho_dw * w_k[1:-1]
        w_int_live = w_k[1:-1]
        # Centered live vertical theta_m transport for all acoustic/gravity waves (CFL <= 0.25)
        # to eliminate spurious downward thermal diffusion across the sharp stratospheric d(theta)/dz,
        # ramping smoothly to upwind only inside extreme convective cores approaching vertical CFL.
        cfl_th = torch.abs(w_int_live) * (dt_ac / torch.clamp(dz_w_int, min=1.0))
        beta_th = torch.clamp((cfl_th - 0.15) * 4.0, min=0.0, max=1.0)
        thm_w_live = (
            0.5 * (thm_live[:-1] + thm_live[1:])
            - 0.5 * beta_th * torch.sign(w_int_live) * (thm_live[1:] - thm_live[:-1])
        )
        fTh_z_old = torch.zeros_like(w_k)
        fTh_z_old[1:-1] = thm_w_live * fz_old[1:-1]

        rho_dag = rho_k - dt_ac * (div_h_rho + (fz_old[1:] - fz_old[:-1]) / dz_c)
        Thm_dag = Thm_k + dt_ac * (-div_h_Thm - (fTh_z_old[1:] - fTh_z_old[:-1]) / dz_c + tend_Thm_slow)

        p_dag = pres_s + dp_dThm_s * (Thm_dag - Thm_s)
        p_blend = (1.0 - beta_hevi) * p_k + beta_hevi * p_dag
        rho_blend_w_t = 0.5 * (
            ((1.0 - beta_hevi) * rho_k[:-1] + beta_hevi * rho_dag[:-1]) * q_load[:-1]
            + ((1.0 - beta_hevi) * rho_k[1:] + beta_hevi * rho_dag[1:]) * q_load[1:]
        )
        nh_imb = (p_blend[1:] - p_blend[:-1]) / dz_w_int + rho_blend_w_t * gravity

        rhs_fz = dt_ac * (
            rho_dw * tend_w_slow
            - (rho_dw / rho_tot_w_safe) * nh_imb
            - sponge_w * fz_old[1:-1]
        )

        # Inlined batched Thomas solve along dim=0
        c_list: list[torch.Tensor] = []
        d_list: list[torch.Tensor] = []
        inv_b0 = 1.0 / diag[0]
        c_prev = du[0] * inv_b0
        d_prev = rhs_fz[0] * inv_b0
        c_list.append(c_prev)
        d_list.append(d_prev)
        for kk in range(1, K_tri):
            inv_den = 1.0 / (diag[kk] - dl[kk] * c_prev)
            c_prev = du[kk] * inv_den if kk < K_tri - 1 else torch.zeros_like(d_prev)
            d_prev = (rhs_fz[kk] - dl[kk] * d_prev) * inv_den
            c_list.append(c_prev)
            d_list.append(d_prev)
        x_list: list[torch.Tensor] = [d_prev] * K_tri
        x_nx = d_list[K_tri - 1]
        x_list[K_tri - 1] = x_nx
        for kk in range(K_tri - 2, -1, -1):
            x_nx = d_list[kk] - c_list[kk] * x_nx
            x_list[kk] = x_nx
        dfz = torch.stack(x_list, dim=0)

        fz_new = fz_old.clone()
        fz_new[1:-1] = fz_old[1:-1] + dfz

        rho_next = torch.clamp(
            rho_dag - beta_hevi * dt_ac * (fz_new[1:] - fz_old[1:] - (fz_new[:-1] - fz_old[:-1])) / dz_c,
            min=1.0e-8,
        )
        dfTh_z = torch.zeros_like(w_k)
        dfTh_z[1:-1] = thm_w * dfz
        Thm_next = Thm_dag - beta_hevi * dt_ac * (dfTh_z[1:] - dfTh_z[:-1]) / dz_c

        w_next = torch.zeros_like(w_k)
        w_next[1:-1] = fz_new[1:-1] / rho_dw_safe

        if accum_fluxes:
            fx_acc = fx_acc + fx_k
            fy_acc = fy_acc + fy_k
            fz_acc = fz_acc + ((1.0 - beta_hevi) * fz_old + beta_hevi * fz_new)

        rho_k = rho_next
        Thm_k = Thm_next
        u_k = u_next
        v_k = v_next
        w_k = w_next

    return rho_k, Thm_k, u_k, v_k, w_k, fx_acc, fy_acc, fz_acc


def step_crm_rk3_hevi(
    crm: CRMState,
    vgrid: VerticalGrid,
    dt_dyn: float,
    beta_hevi: float = 0.60,
    z_c_col: torch.Tensor | None = None,
    dz_c_col: torch.Tensor | None = None,
    *,
    Thm_in: torch.Tensor | None = None,
    sgs_in: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    update_theta_m: bool = True,
    thm_out: list[torch.Tensor] | None = None,
    clone_out: bool = True,
    n_sub_grp: int = 1,
    dz_w_int_in: torch.Tensor | None = None,
    enable_fp16_fast: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance `(rho_d, u, v, w, theta_m)` over one Split-Explicit RK3-HEVI step `dt_dyn` [s].

    Slow advection, Coriolis, and 3D Smagorinsky-Lilly SGS tendencies are evaluated once per
    RK3 stage (`dt_dyn`), while horizontal sound waves and implicit vertical HEVI oscillations are
    sub-stepped at the acoustic Courant limit (`0.85 * dx / 350` for 2D C-grid where the von Neumann
    limit is `1.0`, `0.45 * min(dx, dy) / 350` for 3D; Skamarock & Klemp, 1992). On Apple Silicon
    (`mps`), the entire fast acoustic+HEVI loop dispatches to fused Metal compute kernels.

    Returns the stage-averaged mass fluxes `(fx_avg, fy_avg, fz_avg)` matching the
    continuity change `(crm.rho_d_new - crm.rho_d_old)` to machine precision for
    subsequent Zalesak 3D FCT tracer advection (`Skamarock et al., 2012`, Sec. 3c).
    """
    nz, _, ny, nx = crm.rho_d.shape
    dx = crm.dx
    dy = crm.dy
    dz_c = dz_c_col.view(nz, -1, 1, 1) if dz_c_col is not None else vgrid.dzeta_c.view(nz, 1, 1, 1)
    if dz_w_int_in is not None:
        dz_w_int = dz_w_int_in
    else:
        dz_w_int = (
            (z_c_col[1:] - z_c_col[:-1]).view(nz - 1, -1, 1, 1)
            if z_c_col is not None
            else (vgrid.zeta_c[1:] - vgrid.zeta_c[:-1]).view(nz - 1, 1, 1, 1)
        )
    sponge_w = vgrid.crm_sponge_w[1:-1].view(nz - 1, 1, 1, 1)
    sponge_c = vgrid.crm_sponge_c.view(nz, 1, 1, 1)

    rho0 = crm.rho_d
    u0 = crm.u
    v0 = crm.v
    w0 = crm.w
    Thm0 = Thm_in if Thm_in is not None else (rho0 * crm.theta_m)

    # Compute SGS tendencies once at start of RK3 step (or reuse caller-cached tendencies)
    if sgs_in is not None:
        du_sgs, dv_sgs, dw_sgs, dThm_sgs = sgs_in
    else:
        thm_for_sgs = (Thm0 / torch.clamp(rho0, min=1.0e-8)) if (Thm_in is not None and not update_theta_m) else crm.theta_m
        du_sgs, dv_sgs, dw_sgs, dThm_sgs = _compute_3d_sgs_tendencies(
            rho0, u0, v0, w0, thm_for_sgs, dx, dy, dz_c, dz_w_int, q_n=crm.q_n
        )

    # Dimension-aware Coriolis handling for embedded periodic CRMs (Khairoutdinov et al., 2005; Yamazaki & Miura, 2024):
    # - 1D (1x1) & 2D (nx==1 or ny==1): disable CRM Coriolis (no cross-plane background PGF; host handles rotation).
    # - 3D (nx>1 and ny>1): perturbation-only Coriolis on u' = u - u_mean evaluated inside each RK3 stage.
    use_3d_pert_cor = (nx > 1) and (ny > 1) and (crm.f_coriolis is not None)
    f_col_3d = crm.f_coriolis.view(1, -1, 1, 1) if use_3d_pert_cor else None

    inv_h_ac = math.hypot(1.0 / dx, 1.0 / dy) if (nx > 1 and ny > 1) else (1.0 / dx if nx > 1 else (1.0 / dy if ny > 1 else 0.0))
    dt_ac_max = 0.85 / max(350.0 * inv_h_ac, 1.0e-12) if inv_h_ac > 0.0 else dt_dyn
    if can_use_crm_metal(rho0):
        rho_s, Thm_s, u_s, v_s, w_s, fx_final, fy_final, fz_final = run_crm_rk3_hevi_metal(
            dt_dyn, beta_hevi, dt_ac_max,
            C.P_REF, C.R_D, C.GAMMA_D, C.GRAVITY, dx, dy,
            rho0, Thm0, u0, v0, w0, None,
            du_sgs, dv_sgs, dw_sgs, dThm_sgs,
            dz_c, dz_w_int, sponge_c, sponge_w,
            f_col_3d.view(-1) if f_col_3d is not None else None,
            q_n=crm.q_n, q_p=crm.q_p,
            clone_out=clone_out,
            n_sub_grp=n_sub_grp,
            enable_fp16_fast=enable_fp16_fast,
        )
        crm.rho_d = rho_s
        crm.u = u_s
        crm.v = v_s
        crm.w = w_s
        if thm_out is not None:
            thm_out.clear()
            thm_out.append(Thm_s)
        if update_theta_m:
            crm.theta_m = Thm_s / crm.rho_d
        return fx_final, fy_final, fz_final

    q_load = 1.0 + crm.q_n + crm.q_p  # Exact moist mass loading rho_tot / rho_d

    rho_s = rho0
    u_s = u0
    v_s = v0
    w_s = w0
    Thm_s = Thm0

    # Wicker & Skamarock (2002) 3-stage RK3 sub-steps: dtau = (dt/3, dt/2, dt)
    rk_taus = (dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)
    n_grp = max(int(n_sub_grp), 1)
    fx_grp = torch.zeros_like(rho0)
    fy_grp = torch.zeros_like(rho0)
    fz_grp = torch.zeros_like(w0)

    gamma = C.GAMMA_D
    f_cor = None  # Handled above via dimension-aware 1D/2D=0 or 3D perturbation-only Coriolis

    for _sub_i in range(n_grp):
        rho0 = rho_s
        u0 = u_s
        v0 = v_s
        w0 = w_s
        Thm0 = Thm_s
        for stage_idx, dtau in enumerate(rk_taus):
            thm_s = Thm_s / torch.clamp(rho_s, min=1.0e-8)
            pres_s = C.P_REF * torch.pow(
                torch.clamp(C.R_D * Thm_s / C.P_REF, min=1.0e-7),
                gamma,
            )
            dp_dThm_s = gamma * pres_s / torch.clamp(Thm_s, min=1.0e-3)
            rho_tot_s = rho_s * q_load

            # Stage-frozen edge densities & effective flux-form potential temperatures
            rho_x = 0.5 * (rho_s + torch.roll(rho_s, -1, -1))
            rho_y = 0.5 * (rho_s + torch.roll(rho_s, -1, -2))
            rtot_x_inv = 1.0 / torch.clamp(0.5 * (rho_tot_s + torch.roll(rho_tot_s, -1, -1)), min=1.0e-8)
            rtot_y_inv = 1.0 / torch.clamp(0.5 * (rho_tot_s + torch.roll(rho_tot_s, -1, -2)), min=1.0e-8)

            thm_xm1 = torch.roll(thm_s, 1, -1)
            thm_xp1 = torch.roll(thm_s, -1, -1)
            thm_xp2 = torch.roll(thm_s, -2, -1)
            thm_x_eff = (
                (-thm_xm1 + 7.0 * thm_s + 7.0 * thm_xp1 - thm_xp2)
                + 0.25 * torch.sign(u_s) * (thm_xp2 - 3.0 * thm_xp1 + 3.0 * thm_s - thm_xm1)
            ) / 12.0

            thm_ym1 = torch.roll(thm_s, 1, -2)
            thm_yp1 = torch.roll(thm_s, -1, -2)
            thm_yp2 = torch.roll(thm_s, -2, -2)
            thm_y_eff = (
                (-thm_ym1 + 7.0 * thm_s + 7.0 * thm_yp1 - thm_yp2)
                + 0.25 * torch.sign(v_s) * (thm_yp2 - 3.0 * thm_yp1 + 3.0 * thm_s - thm_ym1)
            ) / 12.0

            # Stage-frozen Slow Tendencies (WS3 horizontal + upwind or WS3 vertical momentum advection, Coriolis, SGS, Rayleigh sponge)
            u_s_im1 = torch.roll(u_s, 1, -1)
            v_s_jm1 = torch.roll(v_s, 1, -2)
            u_c = 0.5 * (u_s + u_s_im1)
            v_c = 0.5 * (v_s + v_s_jm1)
            v_u_bot = 0.5 * (v_s_jm1 + torch.roll(v_s_jm1, -1, -1))
            u_v_left = 0.5 * (u_s_im1 + torch.roll(u_s_im1, -1, -2))

            adv_u = _ws3_horizontal_advect(u_s, u_c, v_u_bot, dx, dy, dtau=dt_dyn)
            adv_v = _ws3_horizontal_advect(v_s, u_v_left, v_c, dx, dy, dtau=dt_dyn)

            w_ux = 0.5 * (w_s[1:-1] + torch.roll(w_s[1:-1], -1, -1))
            w_vy = 0.5 * (w_s[1:-1] + torch.roll(w_s[1:-1], -1, -2))
            if get_crm_ws3_vertical_momentum():
                vadv_u = _ws3_vertical_advect(u_s, w_ux, dz_c, dz_w_int, dtau=dt_dyn)
                vadv_v = _ws3_vertical_advect(v_s, w_vy, dz_c, dz_w_int, dtau=dt_dyn)
            else:
                vadv_u = _upwind_vertical_advect(u_s, w_ux, dz_w_int, dtau=dt_dyn)
                vadv_v = _upwind_vertical_advect(v_s, w_vy, dz_w_int, dtau=dt_dyn)

            if use_3d_pert_cor and f_col_3d is not None:
                v_c_pert = v_c - mean_2d(v_c, keepdim=True)
                u_c_pert = u_c - mean_2d(u_c, keepdim=True)
                cor_u = f_col_3d * 0.5 * (v_c_pert + torch.roll(v_c_pert, -1, -1))
                cor_v = -f_col_3d * 0.5 * (u_c_pert + torch.roll(u_c_pert, -1, -2))
            else:
                cor_u = 0.0
                cor_v = 0.0

            u_anom = u_s - mean_2d(u_s, keepdim=True)
            v_anom = v_s - mean_2d(v_s, keepdim=True)

            tend_u_slow = adv_u + vadv_u + cor_u + du_sgs - sponge_c * u_anom
            tend_v_slow = adv_v + vadv_v + cor_v + dv_sgs - sponge_c * v_anom

            w_int = w_s[1:-1]
            u_w_left = 0.5 * (u_s_im1[:-1] + u_s_im1[1:])
            v_w_bot = 0.5 * (v_s_jm1[:-1] + v_s_jm1[1:])
            adv_w_h = _ws3_horizontal_advect(w_int, u_w_left, v_w_bot, dx, dy, dtau=dt_dyn)
            dw_dz_dn = (w_int - w_s[:-2]) / dz_c[:-1]
            dw_dz_up = (w_s[2:] - w_int) / dz_c[1:]
            w_pos = torch.clamp(w_int, min=0.0)
            w_neg = torch.clamp(w_int, max=0.0)
            w_pos_eff = w_pos / torch.clamp(w_pos * (dt_dyn / 0.50) / dz_c[:-1], min=1.0)
            w_neg_eff = w_neg / torch.clamp((-w_neg) * (dt_dyn / 0.50) / dz_c[1:], min=1.0)
            adv_w_v = -(w_pos_eff * dw_dz_dn + w_neg_eff * dw_dz_up)
            tend_w_slow = adv_w_h + adv_w_v + dw_sgs[1:-1]
            tend_Thm_slow = dThm_sgs

            # Acoustic substep count & stage-frozen Vertical HEVI Helmholtz tridiagonal matrix
            n_ac = max(1, int(math.ceil(dtau / max(dt_ac_max, 0.1))))
            dt_ac = dtau / float(n_ac)

            rho_dw = 0.5 * (rho_s[:-1] + rho_s[1:])
            rho_tot_w = 0.5 * (rho_tot_s[:-1] + rho_tot_s[1:])
            thm_w = 0.5 * (thm_s[:-1] + thm_s[1:])

            fac_p = ((beta_hevi * dt_ac) ** 2) * (rho_dw / (rho_tot_w * dz_w_int))
            fac_g = ((beta_hevi * dt_ac) ** 2) * (0.5 * C.GRAVITY * (rho_dw / rho_tot_w))
            c_dn = dp_dThm_s[:-1] / dz_c[:-1]
            c_up = dp_dThm_s[1:] / dz_c[1:]

            diag = torch.clamp(
                1.0
                + dt_ac * sponge_w
                + fac_p * thm_w * (c_up + c_dn)
                + fac_g * (q_load[1:] / dz_c[1:] - q_load[:-1] / dz_c[:-1]),
                min=0.5,
            )
            dl = torch.zeros_like(diag)
            du = torch.zeros_like(diag)
            dl[1:] = -fac_p[1:] * c_dn[1:] * thm_w[:-1] + fac_g[1:] * (q_load[1:-1] / dz_c[1:-1])
            du[:-1] = -fac_p[:-1] * c_up[:-1] * thm_w[1:] - fac_g[:-1] * (q_load[1:-1] / dz_c[1:-1])

            accum_stage = stage_idx == 2
            rho_s, Thm_s, u_s, v_s, w_s, fx_acc, fy_acc, fz_acc = _crm_fast_acoustic_hevi_torch(
                n_ac, dt_ac, beta_hevi, C.GRAVITY, dx, dy, accum_stage, dt_dyn,
                rho0, Thm0, u0, v0, w0,
                rho_x, rho_y, rtot_x_inv, rtot_y_inv, thm_x_eff, thm_y_eff,
                pres_s, dp_dThm_s, Thm_s, q_load,
                tend_u_slow, tend_v_slow, tend_w_slow, tend_Thm_slow,
                rho_dw, rho_tot_w, thm_w, dl, diag, du,
                dz_c, dz_w_int, sponge_w,
            )

            if accum_stage:
                inv_nac = 1.0 / float(n_ac)
                fx_grp = fx_grp + fx_acc * inv_nac
                fy_grp = fy_grp + fy_acc * inv_nac
                fz_grp = fz_grp + fz_acc * inv_nac

    if n_grp > 1:
        inv_ngrp = 1.0 / float(n_grp)
        fx_final = fx_grp * inv_ngrp
        fy_final = fy_grp * inv_ngrp
        fz_final = fz_grp * inv_ngrp
    else:
        fx_final, fy_final, fz_final = fx_grp, fy_grp, fz_grp

    crm.rho_d = rho_s
    crm.u = u_s
    crm.v = v_s
    crm.w = w_s
    if thm_out is not None:
        thm_out.clear()
        thm_out.append(Thm_s)
    if update_theta_m:
        crm.theta_m = Thm_s / crm.rho_d

    return fx_final, fy_final, fz_final


_CRM_LID_VGRID_CACHE: dict[tuple[int, int, str, int], VerticalGrid] = {}


def _get_crm_lid_vgrid(vgrid: VerticalGrid, k_lid: int) -> VerticalGrid:
    """Build and cache a lower-atmosphere VerticalGrid `[0 : k_lid]` with smooth upper sponge."""
    dev = vgrid.zeta_c.device
    key = (id(vgrid), int(k_lid), dev.type, resolve_device_index(dev))
    cached = _CRM_LID_VGRID_CACHE.get(key)
    if cached is not None:
        return cached
    import dataclasses
    zc = vgrid.zeta_c[:k_lid].contiguous()
    zw = vgrid.zeta_w[: k_lid + 1].contiguous()
    dzc = vgrid.dzeta_c[:k_lid].contiguous()
    dzw = vgrid.dzeta_w[: k_lid + 1].contiguous()
    tatt = vgrid.terrain_atten_w[: k_lid + 1].contiguous()
    z_lid = float(zw[-1].item())
    # Smooth 7 km upper Rayleigh sponge below the CRM lid (e.g. 21-28 km for a 28 km lid)
    z_sb = max(z_lid - 7000.0, 0.72 * z_lid)
    inv_d = 1.0 / max(z_lid - z_sb, 1000.0)
    tau_lid = 600.0
    sc_lid = torch.clamp((zc - z_sb) * inv_d, min=0.0, max=1.0).square() / tau_lid
    sw_lid = torch.clamp((zw - z_sb) * inv_d, min=0.0, max=1.0).square() / tau_lid
    sc = torch.maximum(sc_lid, vgrid.sponge_c[:k_lid]).contiguous()
    sw = torch.maximum(sw_lid, vgrid.sponge_w[: k_lid + 1]).contiguous()
    csc = torch.maximum(sc_lid, vgrid.crm_sponge_c[:k_lid]).contiguous()
    csw = torch.maximum(sw_lid, vgrid.crm_sponge_w[: k_lid + 1]).contiguous()
    vg_lid = dataclasses.replace(
        vgrid,
        nz=int(k_lid),
        z_top=z_lid,
        zeta_c=zc,
        zeta_w=zw,
        dzeta_c=dzc,
        dzeta_w=dzw,
        terrain_atten_w=tatt,
        sponge_c=sc,
        sponge_w=sw,
        crm_sponge_c=csc,
        crm_sponge_w=csw,
    )
    if len(_CRM_LID_VGRID_CACHE) >= 16:
        _CRM_LID_VGRID_CACHE.pop(next(iter(_CRM_LID_VGRID_CACHE)))
    _CRM_LID_VGRID_CACHE[key] = vg_lid
    return vg_lid


def compute_crm_curtain_azimuth(
    cell_ids: torch.Tensor,
    u_host: torch.Tensor,
    v_host: torch.Tensor,
    z_c: torch.Tensor,
    mode: str = "random",
) -> torch.Tensor | None:
    """Compute per-column 2D CRM curtain azimuth angle `phi` [rad] counterclockwise from East.

    Supported modes (`AOBA Formulation Sec. 8.6 Eq. 8.13b`):
    - `"fixed"`: Traditional fixed East–West curtain (`phi = 0`, returns `None`).
    - `"random"`: Deterministic spatially uniform quasi-random per-cell angle in `[0, pi)`
      via golden-ratio sequence `(cell_id + 1) * phi_gold mod 1` (Hannah et al., 2020),
      eliminating fixed directional anisotropy across host grid cells without temporal rotation.
    - `"shear"`: Align each 2D curtain dynamically with the local deep tropospheric wind-shear
      vector `u_mean(8-12 km) - u_mean(0.5-2.0 km)` (Grabowski, 2004; Tulich, 2015), using
      the deterministic random angle as a weak tie-breaker in near-zero-shear columns.
    """
    mode_key = str(mode).strip().lower()
    if mode_key == "fixed":
        return None
    dtype = u_host.dtype
    phi_rand = math.pi * torch.remainder((cell_ids.to(dtype) + 1.0) * 0.6180339887498949, 1.0)
    if mode_key == "random":
        return phi_rand
    if mode_key != "shear":
        raise ValueError(f"Unsupported crm_orientation_mode={mode!r}; expected 'fixed', 'random', or 'shear'.")

    zc_2d = z_c.unsqueeze(1) if z_c.ndim == 1 else z_c
    lo_mask = ((zc_2d >= 500.0) & (zc_2d <= 2000.0)).to(dtype)
    hi_mask = ((zc_2d >= 8000.0) & (zc_2d <= 12000.0)).to(dtype)
    nz = int(u_host.shape[0])
    lo_cnt = lo_mask.sum(dim=0)
    hi_cnt = hi_mask.sum(dim=0)
    k_lo_fb = min(1, nz - 1)
    k_hi_fb = max(min(nz // 2, nz - 1), k_lo_fb)
    u_lo = torch.where(lo_cnt > 0.0, (u_host * lo_mask).sum(dim=0) / torch.clamp(lo_cnt, min=1.0), u_host[k_lo_fb])
    v_lo = torch.where(lo_cnt > 0.0, (v_host * lo_mask).sum(dim=0) / torch.clamp(lo_cnt, min=1.0), v_host[k_lo_fb])
    u_up = torch.where(hi_cnt > 0.0, (u_host * hi_mask).sum(dim=0) / torch.clamp(hi_cnt, min=1.0), u_host[k_hi_fb])
    v_up = torch.where(hi_cnt > 0.0, (v_host * hi_mask).sum(dim=0) / torch.clamp(hi_cnt, min=1.0), v_host[k_hi_fb])
    su = (u_up - u_lo) + 0.5 * torch.cos(phi_rand)
    sv = (v_up - v_lo) + 0.5 * torch.sin(phi_rand)
    return torch.atan2(sv, su)


def _rotate_col_vectors(
    ux: torch.Tensor,
    uy: torch.Tensor,
    cos_a: torch.Tensor,
    sin_a: torch.Tensor,
    n_col: int,
    *,
    inverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate 2D horizontal vector `(ux, uy)` by per-column angle (+phi forward, -phi inverse)."""
    if ux.ndim == 4:
        c = cos_a.view(1, n_col, 1, 1)
        s = sin_a.view(1, n_col, 1, 1)
    elif ux.ndim == 3:
        c = cos_a.view(n_col, 1, 1)
        s = sin_a.view(n_col, 1, 1)
    elif ux.ndim == 2:
        c = cos_a.view(1, n_col)
        s = sin_a.view(1, n_col)
    elif ux.ndim == 1 and int(ux.numel()) == n_col:
        c = cos_a.view(n_col)
        s = sin_a.view(n_col)
    else:
        ux_r = ux.reshape(n_col, -1)
        uy_r = uy.reshape(n_col, -1)
        c = cos_a.view(n_col, 1)
        s = sin_a.view(n_col, 1)
        if inverse:
            return (ux_r * c - uy_r * s).reshape_as(ux), (ux_r * s + uy_r * c).reshape_as(uy)
        return (ux_r * c + uy_r * s).reshape_as(ux), (-ux_r * s + uy_r * c).reshape_as(uy)
    if inverse:
        return ux * c - uy * s, ux * s + uy * c
    return ux * c + uy * s, -ux * s + uy * c


def _advance_quiescent_crm_lid_pure(
    rho_up: torch.Tensor,
    thm_up: torch.Tensor,
    qn_up: torch.Tensor,
    qp_up: torch.Tensor,
    qv_up: torch.Tensor,
    qc_up: torch.Tensor,
    qi_up: torch.Tensor,
    u_up: torch.Tensor,
    v_up: torch.Tensor,
    dthm_ls_up: torch.Tensor | None,
    dqn_ls_up: torch.Tensor | None,
    dqp_ls_up: torch.Tensor | None,
    rad_up: torch.Tensor | None,
    u_tgt_up: torch.Tensor | None,
    v_tgt_up: torch.Tensor | None,
    dt_crm: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if dthm_ls_up is not None:
        thm_up = thm_up + dt_crm * dthm_ls_up
    if dqn_ls_up is not None:
        dq_u = dt_crm * dqn_ls_up
        qn_tgt = torch.clamp(mean_2d(qn_up, keepdim=True) + dq_u, min=0.0)
        qn_raw = torch.clamp(qn_up + dq_u, min=0.0)
        qn_pos = mean_2d(qn_raw, keepdim=True)
        sc_qn = torch.where(qn_pos > 1.0e-12, qn_tgt / torch.clamp(qn_pos, min=1.0e-12), torch.zeros_like(qn_pos))
        qn_up = torch.where(qn_pos > 1.0e-12, qn_raw * sc_qn, qn_tgt.expand_as(qn_raw))
        qci_u = qc_up + qi_up
        sc_ci = torch.where(qci_u > qn_up, qn_up / torch.clamp(qci_u, min=1.0e-12), torch.ones_like(qci_u))
        qc_up = qc_up * sc_ci
        qi_up = qi_up * sc_ci
        qv_up = torch.clamp(qn_up - qc_up - qi_up, min=0.0)
    if dqp_ls_up is not None:
        qp_up = torch.clamp(qp_up + dt_crm * dqp_ls_up, min=0.0)
    if rad_up is not None:
        arg_up = torch.clamp(C.R_D * rho_up * thm_up / C.P_REF, min=1.0e-8)
        exner_up = torch.pow(arg_up, C.R_D / C.CV_D)
        thm_up = thm_up + dt_crm * rad_up * (1.0 + C.RV_OVER_RD * qv_up) / exner_up
    if u_tgt_up is not None and v_tgt_up is not None:
        u_up = u_tgt_up.expand_as(u_up)
        v_up = v_tgt_up.expand_as(v_up)
    return thm_up, qn_up, qp_up, qv_up, qc_up, qi_up, u_up, v_up  # type: ignore[return-value]


def step_crm_physics_and_dynamics(
    crm: CRMState,
    vgrid: VerticalGrid,
    dt_crm: float,
    n_dyn_substeps: int = 1,
    u_host_target: torch.Tensor | None = None,
    v_host_target: torch.Tensor | None = None,
    tau_sp_mom: float = 600.0,
    dtheta_m_ls_dt: torch.Tensor | None = None,
    dq_n_ls_dt: torch.Tensor | None = None,
    sfc_fluxes: SurfaceFluxDiagnostics | None = None,
    rad_heating_k_s: torch.Tensor | None = None,
    z_c_col: torch.Tensor | None = None,
    z_w_col: torch.Tensor | None = None,
    dz_c_col: torch.Tensor | None = None,
    microphysics_scheme: str = "one_moment",
    is_ocean_sub: torch.Tensor | None = None,
    u_sfc_sub: torch.Tensor | None = None,
    q_dust_sub: torch.Tensor | None = None,
    k_top_crm: int | None = None,
    dq_p_ls_dt: torch.Tensor | None = None,
    ccn_aero_sub: torch.Tensor | None = None,
    inp_bc_sub: torch.Tensor | None = None,
    enable_2d_crm_cmt: bool = False,
    crm_azimuth_rad: torch.Tensor | None = None,
    _detach_ws_out: bool = True,
    return_updraft_diag: bool = False,
) -> SPTendencies:
    """Advance 3D CRM by `dt_crm` [s] (RK3-HEVI + Zalesak FCT + MYNN 2.5 + SAM Microphysics).

    Returns horizontal-mean Superparameterization convective/microphysical/turbulent tendencies
    for the host SCVT grid (`Khairoutdinov et al., 2005`; `Yamazaki & Miura, 2024`).
    """
    nz, n_col, ny, nx = crm.rho_d.shape
    if crm_azimuth_rad is not None and ny == 1 and nx > 1:
        cos_a = torch.cos(crm_azimuth_rad)
        sin_a = torch.sin(crm_azimuth_rad)
        crm.u, crm.v = _rotate_col_vectors(crm.u, crm.v, cos_a, sin_a, n_col, inverse=False)
        u_tgt_rot = v_tgt_rot = None
        if u_host_target is not None and v_host_target is not None:
            u_tgt_rot, v_tgt_rot = _rotate_col_vectors(u_host_target, v_host_target, cos_a, sin_a, n_col, inverse=False)
        else:
            u_tgt_rot, v_tgt_rot = u_host_target, v_host_target
        sfc_rot = sfc_fluxes
        if sfc_fluxes is not None:
            sfc_rot = copy.copy(sfc_fluxes)
            sfc_rot.tau_x, sfc_rot.tau_y = _rotate_col_vectors(
                sfc_fluxes.tau_x, sfc_fluxes.tau_y, cos_a, sin_a, n_col, inverse=False
            )
        sp_rot = step_crm_physics_and_dynamics(
            crm=crm,
            vgrid=vgrid,
            dt_crm=dt_crm,
            n_dyn_substeps=n_dyn_substeps,
            u_host_target=u_tgt_rot,
            v_host_target=v_tgt_rot,
            tau_sp_mom=tau_sp_mom,
            dtheta_m_ls_dt=dtheta_m_ls_dt,
            dq_n_ls_dt=dq_n_ls_dt,
            sfc_fluxes=sfc_rot,
            rad_heating_k_s=rad_heating_k_s,
            z_c_col=z_c_col,
            z_w_col=z_w_col,
            dz_c_col=dz_c_col,
            microphysics_scheme=microphysics_scheme,
            is_ocean_sub=is_ocean_sub,
            u_sfc_sub=u_sfc_sub,
            q_dust_sub=q_dust_sub,
            k_top_crm=k_top_crm,
            dq_p_ls_dt=dq_p_ls_dt,
            ccn_aero_sub=ccn_aero_sub,
            inp_bc_sub=inp_bc_sub,
            enable_2d_crm_cmt=enable_2d_crm_cmt,
            crm_azimuth_rad=None,
            _detach_ws_out=_detach_ws_out,
            return_updraft_diag=return_updraft_diag,
        )
        crm.u, crm.v = _rotate_col_vectors(crm.u, crm.v, cos_a, sin_a, n_col, inverse=True)
        du_geo, dv_geo = _rotate_col_vectors(sp_rot.du_dt, sp_rot.dv_dt, cos_a, sin_a, n_col, inverse=True)
        gw_tx_geo, gw_ty_geo = (
            _rotate_col_vectors(sp_rot.gw_tau_x, sp_rot.gw_tau_y, cos_a, sin_a, n_col, inverse=True)
            if (sp_rot.gw_tau_x is not None and sp_rot.gw_tau_y is not None)
            else (sp_rot.gw_tau_x, sp_rot.gw_tau_y)
        )
        return SPTendencies(
            dtheta_m_dt=sp_rot.dtheta_m_dt,
            dq_n_dt=sp_rot.dq_n_dt,
            dq_p_dt=sp_rot.dq_p_dt,
            du_dt=du_geo,
            dv_dt=dv_geo,
            precip_rain=sp_rot.precip_rain,
            precip_snow=sp_rot.precip_snow,
            precip_rain_sub=sp_rot.precip_rain_sub,
            precip_snow_sub=sp_rot.precip_snow_sub,
            gw_tau_x=gw_tx_geo,
            gw_tau_y=gw_ty_geo,
            q_out_plume_diag=sp_rot.q_out_plume_diag,
            q_out_tot_diag=sp_rot.q_out_tot_diag,
            m_up_diag=sp_rot.m_up_diag,
            q_precip_net_diag=sp_rot.q_precip_net_diag,
        )
    # High-top Superparameterization CRM lid (SP-CAM / SP-E3SM standard): when the host model
    # extends into the upper stratosphere/mesosphere (z_top > 36 km), restrict explicit 2 km CRM
    # dynamics & microphysics to the active troposphere + lower stratosphere (0..k_top_crm, ~28 km)
    # while advancing quiescent upper levels (k_top_crm..nz) via exact radiative + host forcing.
    if k_top_crm is not None and 24 <= int(k_top_crm) < nz:
        kl = int(k_top_crm)
        vg_lid = _get_crm_lid_vgrid(vgrid, kl)
        thm_up0 = mean_2d(crm.theta_m[kl:])
        qn_up0 = mean_2d(crm.q_n[kl:])
        qp_up0 = mean_2d(crm.q_p[kl:])
        u_up0 = mean_2d(crm.u[kl:])
        v_up0 = mean_2d(crm.v[kl:])

        w_low = crm.w[: kl + 1].clone()
        w_low[-1].zero_()
        sub_crm = CRMState(
            rho_d=crm.rho_d[:kl].contiguous(),
            u=crm.u[:kl].contiguous(),
            v=crm.v[:kl].contiguous(),
            w=w_low,
            theta_m=crm.theta_m[:kl].contiguous(),
            q_n=crm.q_n[:kl].contiguous(),
            q_p=crm.q_p[:kl].contiguous(),
            q_v=crm.q_v[:kl].contiguous(),
            q_c=crm.q_c[:kl].contiguous(),
            q_i=crm.q_i[:kl].contiguous(),
            qke=crm.qke[:kl].contiguous(),
            dx=crm.dx,
            dy=crm.dy,
            f_coriolis=crm.f_coriolis,
            n_c=crm.n_c[:kl].contiguous() if crm.n_c is not None else None,
            n_i=crm.n_i[:kl].contiguous() if crm.n_i is not None else None,
            q_r=crm.q_r[:kl].contiguous() if crm.q_r is not None else None,
            q_s=crm.q_s[:kl].contiguous() if crm.q_s is not None else None,
            q_g=crm.q_g[:kl].contiguous() if crm.q_g is not None else None,
            n_r=crm.n_r[:kl].contiguous() if crm.n_r is not None else None,
            n_s=crm.n_s[:kl].contiguous() if crm.n_s is not None else None,
            n_g=crm.n_g[:kl].contiguous() if crm.n_g is not None else None,
        )
        sp_low = step_crm_physics_and_dynamics(
            crm=sub_crm,
            vgrid=vg_lid,
            dt_crm=dt_crm,
            n_dyn_substeps=n_dyn_substeps,
            u_host_target=u_host_target[:kl].contiguous() if u_host_target is not None else None,
            v_host_target=v_host_target[:kl].contiguous() if v_host_target is not None else None,
            tau_sp_mom=tau_sp_mom,
            dtheta_m_ls_dt=dtheta_m_ls_dt[:kl].contiguous() if dtheta_m_ls_dt is not None else None,
            dq_n_ls_dt=dq_n_ls_dt[:kl].contiguous() if dq_n_ls_dt is not None else None,
            sfc_fluxes=sfc_fluxes,
            rad_heating_k_s=rad_heating_k_s[:kl].contiguous() if rad_heating_k_s is not None else None,
            z_c_col=z_c_col[:kl].contiguous() if z_c_col is not None else None,
            z_w_col=z_w_col[: kl + 1].contiguous() if z_w_col is not None else None,
            dz_c_col=dz_c_col[:kl].contiguous() if dz_c_col is not None else None,
            microphysics_scheme=microphysics_scheme,
            is_ocean_sub=is_ocean_sub,
            u_sfc_sub=u_sfc_sub,
            q_dust_sub=q_dust_sub[:kl].contiguous() if q_dust_sub is not None else None,
            k_top_crm=None,
            dq_p_ls_dt=dq_p_ls_dt[:kl].contiguous() if dq_p_ls_dt is not None else None,
            ccn_aero_sub=(
                ccn_aero_sub[:kl].contiguous()
                if (ccn_aero_sub is not None and ccn_aero_sub.ndim >= 4)
                else ccn_aero_sub
            ),
            inp_bc_sub=(
                inp_bc_sub[:kl].contiguous()
                if (inp_bc_sub is not None and inp_bc_sub.ndim >= 4)
                else inp_bc_sub
            ),
            enable_2d_crm_cmt=enable_2d_crm_cmt,
            _detach_ws_out=False,
            return_updraft_diag=return_updraft_diag,
        )
        # Advance quiescent upper stratosphere/mesosphere [kl:nz] with exact radiative & host forcing
        _lid_fn = maybe_cuda_compile(_advance_quiescent_crm_lid_pure, device=crm.rho_d.device)
        thm_up, qn_up, qp_up, qv_up, qc_up, qi_up, u_up, v_up = _lid_fn(
            crm.rho_d[kl:],
            crm.theta_m[kl:],
            crm.q_n[kl:],
            crm.q_p[kl:],
            crm.q_v[kl:],
            crm.q_c[kl:],
            crm.q_i[kl:],
            crm.u[kl:],
            crm.v[kl:],
            dtheta_m_ls_dt[kl:].view(nz - kl, n_col, 1, 1) if dtheta_m_ls_dt is not None else None,
            dq_n_ls_dt[kl:].view(nz - kl, n_col, 1, 1) if dq_n_ls_dt is not None else None,
            dq_p_ls_dt[kl:].view(nz - kl, n_col, 1, 1) if dq_p_ls_dt is not None else None,
            (rad_heating_k_s[kl:].view(nz - kl, n_col, 1, 1) if rad_heating_k_s.ndim == 2 else rad_heating_k_s[kl:]) if rad_heating_k_s is not None else None,
            u_host_target[kl:].view(nz - kl, n_col, 1, 1) if (u_host_target is not None and v_host_target is not None) else None,
            v_host_target[kl:].view(nz - kl, n_col, 1, 1) if (u_host_target is not None and v_host_target is not None) else None,
            dt_crm,
        )

        # Write updated lower CRM + upper quiescent lid back onto crm in-place via batched foreach_copy_
        crm.w[kl + 1 :].zero_()
        _copy_dsts: list[torch.Tensor] = []
        _copy_srcs: list[torch.Tensor] = []
        for _dst_t, _src_t in (
            (crm.rho_d[:kl], sub_crm.rho_d),
            (crm.u[:kl], sub_crm.u),
            (crm.u[kl:], u_up),
            (crm.v[:kl], sub_crm.v),
            (crm.v[kl:], v_up),
            (crm.w[: kl + 1], sub_crm.w),
            (crm.theta_m[:kl], sub_crm.theta_m),
            (crm.theta_m[kl:], thm_up),
            (crm.q_n[:kl], sub_crm.q_n),
            (crm.q_n[kl:], qn_up),
            (crm.q_p[:kl], sub_crm.q_p),
            (crm.q_p[kl:], qp_up),
            (crm.q_v[:kl], sub_crm.q_v),
            (crm.q_v[kl:], qv_up),
            (crm.q_c[:kl], sub_crm.q_c),
            (crm.q_c[kl:], qc_up),
            (crm.q_i[:kl], sub_crm.q_i),
            (crm.q_i[kl:], qi_up),
            (crm.qke[:kl], sub_crm.qke),
        ):
            if _dst_t.data_ptr() != _src_t.data_ptr():
                _copy_dsts.append(_dst_t)
                _copy_srcs.append(_src_t)
        for _oa in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
            _sf = getattr(sub_crm, _oa, None)
            if _sf is not None:
                _df = getattr(crm, _oa, None)
                if _df is None:
                    _df = torch.zeros_like(crm.q_c)
                    setattr(crm, _oa, _df)
                _df_kl = _df[:kl]
                if _df_kl.data_ptr() != _sf.data_ptr():
                    _copy_dsts.append(_df_kl)
                    _copy_srcs.append(_sf)
        if _copy_dsts:
            torch._foreach_copy_(_copy_dsts, _copy_srcs)
        if (
            str(microphysics_scheme).strip().lower() == "six_class_2m"
            and crm.q_r is not None
            and crm.q_s is not None
            and crm.q_g is not None
        ):
            qp_up_tgt = torch.clamp(qp_up, min=0.0)
            qp_up_sum = torch.clamp(crm.q_r[kl:], min=0.0) + torch.clamp(crm.q_s[kl:], min=0.0) + torch.clamp(crm.q_g[kl:], min=0.0)
            need_up_sync = torch.abs(qp_up_tgt - qp_up_sum) > 1.0e-9
            has_up_p = qp_up_sum > 1.0e-10
            sc_up_p = torch.where(has_up_p, qp_up_tgt / torch.clamp(qp_up_sum, min=1.0e-10), torch.zeros_like(qp_up_tgt))
            _, _, t_up_s = diagnose_pressure_temperature(crm.rho_d[kl:], thm_up, qv_up)
            warm_up_p = (t_up_s > C.T_FREEZE).to(qp_up_tgt.dtype)
            crm.q_r[kl:].copy_(torch.where(need_up_sync, torch.where(has_up_p, torch.clamp(crm.q_r[kl:], min=0.0) * sc_up_p, qp_up_tgt * warm_up_p), crm.q_r[kl:]))
            crm.q_s[kl:].copy_(torch.where(need_up_sync, torch.where(has_up_p, torch.clamp(crm.q_s[kl:], min=0.0) * sc_up_p, qp_up_tgt * (1.0 - warm_up_p)), crm.q_s[kl:]))
            crm.q_g[kl:].copy_(torch.where(need_up_sync, torch.where(has_up_p, torch.clamp(crm.q_g[kl:], min=0.0) * sc_up_p, torch.zeros_like(qp_up_tgt)), crm.q_g[kl:]))

        # Resolved internal gravity-wave upward pseudomomentum flux (+rho u'w', +rho v'w') below the SP lid
        # (AOBA Formulation Eq. 8.7i; Alexander & Dunkerton, 1999: d_t u_bar = -1/rho * d_z(rho u'w'))
        gw_tx = gw_ty = None
        if (nx * ny) > 1 and kl >= 6:
            k0_gw = max(kl - 4, 1)
            k1_gw = max(kl - 1, k0_gw + 1)
            u_gs = sub_crm.u[k0_gw:k1_gw]
            v_gs = sub_crm.v[k0_gw:k1_gw]
            if nx > 1:
                u_gs = 0.5 * (u_gs + torch.roll(u_gs, 1, dims=-1))
            if ny > 1:
                v_gs = 0.5 * (v_gs + torch.roll(v_gs, 1, dims=-2))
            w_gs = 0.5 * (sub_crm.w[k0_gw:k1_gw] + sub_crm.w[k0_gw + 1 : k1_gw + 1])
            rho_gs = sub_crm.rho_d[k0_gw:k1_gw]
            u_gp = u_gs - mean_2d(u_gs, keepdim=True)
            v_gp = v_gs - mean_2d(v_gs, keepdim=True)
            w_gp = w_gs - mean_2d(w_gs, keepdim=True)
            gw_tx = torch.clamp(torch.nan_to_num(mean_2d(rho_gs * u_gp * w_gp).mean(dim=0), nan=0.0, posinf=0.0, neginf=0.0), min=-0.25, max=0.25)
            gw_ty = torch.clamp(torch.nan_to_num(mean_2d(rho_gs * v_gp * w_gp).mean(dim=0), nan=0.0, posinf=0.0, neginf=0.0), min=-0.25, max=0.25)

        inv_dt = 1.0 / max(dt_crm, 1.0e-6)
        dthm_up = (mean_2d(thm_up) - thm_up0) * inv_dt
        dqn_up = (mean_2d(qn_up) - qn_up0) * inv_dt
        dqp_up = (mean_2d(crm.q_p[kl:]) - qp_up0) * inv_dt
        if dtheta_m_ls_dt is not None:
            dthm_up = dthm_up - dtheta_m_ls_dt[kl:]
        if dq_n_ls_dt is not None:
            dqn_up = dqn_up - dq_n_ls_dt[kl:]
        if dq_p_ls_dt is not None:
            dqp_up = dqp_up - dq_p_ls_dt[kl:]
        return SPTendencies(
            dtheta_m_dt=torch.cat([sp_low.dtheta_m_dt, dthm_up], dim=0),
            dq_n_dt=torch.cat([sp_low.dq_n_dt, dqn_up], dim=0),
            dq_p_dt=torch.cat([sp_low.dq_p_dt, dqp_up], dim=0),
            du_dt=torch.cat([sp_low.du_dt, torch.zeros_like(u_up0)], dim=0),
            dv_dt=torch.cat([sp_low.dv_dt, torch.zeros_like(v_up0)], dim=0),
            precip_rain=sp_low.precip_rain,
            precip_snow=sp_low.precip_snow,
            precip_rain_sub=sp_low.precip_rain_sub,
            precip_snow_sub=sp_low.precip_snow_sub,
            gw_tau_x=gw_tx,
            gw_tau_y=gw_ty,
            q_out_plume_diag=(
                torch.cat([sp_low.q_out_plume_diag, torch.zeros_like(u_up0)], dim=0)
                if sp_low.q_out_plume_diag is not None
                else None
            ),
            q_out_tot_diag=(
                torch.cat([sp_low.q_out_tot_diag, torch.zeros_like(u_up0)], dim=0)
                if sp_low.q_out_tot_diag is not None
                else None
            ),
            m_up_diag=(
                torch.cat([sp_low.m_up_diag, torch.zeros_like(u_up0)], dim=0)
                if sp_low.m_up_diag is not None
                else None
            ),
            q_precip_net_diag=(
                torch.cat([sp_low.q_precip_net_diag, torch.zeros_like(u_up0)], dim=0)
                if sp_low.q_precip_net_diag is not None
                else None
            ),
        )
    m_sub = n_col * ny * nx
    mp_key = str(microphysics_scheme).strip().lower()
    use_6c_mp = mp_key == "six_class_2m"
    use_2m_mp = mp_key == "two_moment"
    if use_6c_mp:
        from aoba.microphysics_6class import init_six_class_hydrometeors

        init_six_class_hydrometeors(crm)
    if use_2m_mp:
        if crm.n_c is None:
            crm.n_c = torch.zeros_like(crm.q_c)
        if crm.n_i is None:
            crm.n_i = torch.zeros_like(crm.q_i)

    # Self-extinguishing Deardorff (1970) buoyancy-driven subgrid PBL thermal seeding
    # (AOBA Formulation Eq. 8.7b; Deardorff, 1970; Wyngaard & Coté, 1974):
    # Supplies only the gray-zone deficit below target thermal variance when surface buoyancy
    # flux B_sfc > 0 (strictly zero at night / stable PBL and automatically vanishing at LES
    # spacing dx -> 50 m or once resolved CRM thermals exceed target_std), with exact
    # mass-weighted zero-mean perturbation conserving column enthalpy.
    if (nx > 1 or ny > 1) and sfc_fluxes is not None:
        b_sfc = sfc_fluxes.buoy_flux
        if b_sfc.ndim == 1 and int(b_sfc.numel()) == n_col:
            b_pos = torch.clamp(b_sfc, min=0.0).view(1, n_col, 1, 1)
        else:
            b_pos = torch.clamp(b_sfc.reshape(n_col, ny, nx), min=0.0).mean(dim=(-2, -1), keepdim=True).unsqueeze(0)
        dx_eff = max(float(crm.dx), float(crm.dy) if ny > 1 else float(crm.dx))
        f_gz = min(max((dx_eff * dx_eff) / (dx_eff * dx_eff + 1.0e6), 0.0), 1.0)
        if f_gz > 0.0:
            w_star = torch.pow(b_pos * 1000.0, 1.0 / 3.0)
            th_star = (b_pos * (300.0 / C.GRAVITY)) / torch.clamp(w_star, min=0.10)
            ev_p = (
                torch.clamp(sfc_fluxes.evap, min=0.0).view(1, n_col, 1, 1)
                if sfc_fluxes.evap.ndim == 1 and int(sfc_fluxes.evap.numel()) == n_col
                else torch.clamp(sfc_fluxes.evap.reshape(n_col, ny, nx), min=0.0).mean(dim=(-2, -1), keepdim=True).unsqueeze(0)
            )
            qv_star = (ev_p / torch.clamp(crm.rho_d[0:1], min=0.1)) / torch.clamp(w_star, min=0.10)
            def _local_2x2_std(x: torch.Tensor) -> torch.Tensor:
                xa = x - x.mean(dim=(-2, -1), keepdim=True)
                if ny >= 2 and nx >= 2:
                    xb = 0.25 * (
                        xa
                        + torch.roll(xa, 1, dims=-1)
                        + torch.roll(xa, 1, dims=-2)
                        + torch.roll(torch.roll(xa, 1, dims=-1), 1, dims=-2)
                    )
                    return xb.std(dim=(-2, -1), keepdim=True, unbiased=False)
                return xa.std(dim=(-2, -1), keepdim=True, unbiased=False)

            target_std = torch.clamp(1.6 * f_gz * th_star, max=1.10)
            cur_std = _local_2x2_std(crm.theta_m[0:1])
            sigma_th = torch.clamp(target_std - cur_std, min=0.0)
            target_qv_std = torch.clamp(1.2 * f_gz * qv_star, max=2.0e-3)
            cur_qv_std = _local_2x2_std(crm.q_v[0:1])
            sigma_qv = torch.clamp(target_qv_std - cur_qv_std, min=0.0)
            k_pbl = min(8, nz)
            wz_key = (k_pbl, crm.theta_m.device.type, resolve_device_index(crm.theta_m.device), crm.theta_m.dtype)
            w_z = _CRM_PBL_WZ_CACHE.get(wz_key)
            if w_z is None:
                w_z_vals = (1.0, 0.90, 0.80, 0.68, 0.55, 0.42, 0.30, 0.18)[:k_pbl]
                w_z = torch.tensor(w_z_vals, device=crm.theta_m.device, dtype=crm.theta_m.dtype).view(k_pbl, 1, 1, 1)
                _CRM_PBL_WZ_CACHE[wz_key] = w_z
            eta = torch.randn((k_pbl, n_col, ny, nx), device=crm.theta_m.device, dtype=crm.theta_m.dtype)
            # Periodic 3x3 box filter seeds coherent sub-mesoscale thermal updrafts rather than grid-scale noise
            if nx >= 3:
                eta = (torch.roll(eta, 1, dims=-1) + eta + torch.roll(eta, -1, dims=-1)) * (1.0 / 3.0)
            if ny >= 3:
                eta = (torch.roll(eta, 1, dims=-2) + eta + torch.roll(eta, -1, dims=-2)) * (1.0 / 3.0)
            rho_p = crm.rho_d[:k_pbl]
            rho_eta_mean = (rho_p * eta).mean(dim=(-2, -1), keepdim=True) / torch.clamp(
                rho_p.mean(dim=(-2, -1), keepdim=True), min=1.0e-8
            )
            eta_zm = eta - rho_eta_mean
            eta_std = torch.clamp(eta_zm.std(dim=(-2, -1), keepdim=True, unbiased=False), min=1.0e-4)
            eta_unit = eta_zm / eta_std
            crm.theta_m[:k_pbl].add_((sigma_th * w_z) * eta_unit)
            dqv_seed = (sigma_qv * w_z) * eta_unit
            qv_cand = torch.clamp(crm.q_v[:k_pbl] + dqv_seed, min=0.0)
            dqv_act = qv_cand - crm.q_v[:k_pbl]
            dqv_act = dqv_act - (rho_p * dqv_act).mean(dim=(-2, -1), keepdim=True) / torch.clamp(
                rho_p.mean(dim=(-2, -1), keepdim=True), min=1.0e-8
            )
            crm.q_v[:k_pbl] = torch.clamp(crm.q_v[:k_pbl] + dqv_act, min=0.0)
            crm.q_n[:k_pbl] = torch.clamp(crm.q_v[:k_pbl] + crm.q_c[:k_pbl] + crm.q_i[:k_pbl], min=0.0)
            k_w_hi = min(5, k_pbl)
            if k_w_hi > 1:
                w_cur_std = crm.w[1:k_w_hi].std(dim=(-2, -1), keepdim=True, unbiased=False)
                sigma_w = torch.clamp(0.35 * f_gz * w_star - w_cur_std, min=0.0)
                w_pert = sigma_w * eta_unit[1:k_w_hi]
                w_pert = w_pert - w_pert.mean(dim=(-2, -1), keepdim=True)
                crm.w[1:k_w_hi].add_(w_pert)

    if can_use_cuda_graph(crm.rho_d.device) and can_use_crm_metal(crm.rho_d):
        _opt_crm_names = ("f_coriolis", "n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g")
        _core_crm_names = ("rho_d", "u", "v", "w", "theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "qke")
        _opt_crm_present = tuple(k for k in _opt_crm_names if getattr(crm, k, None) is not None)
        _opt_arg_pairs = (
            ("u_host_target", u_host_target),
            ("v_host_target", v_host_target),
            ("dtheta_m_ls_dt", dtheta_m_ls_dt),
            ("dq_n_ls_dt", dq_n_ls_dt),
            ("dq_p_ls_dt", dq_p_ls_dt),
            ("rad_heating_k_s", rad_heating_k_s),
            ("z_c_col", z_c_col),
            ("z_w_col", z_w_col),
            ("dz_c_col", dz_c_col),
            ("is_ocean_sub", is_ocean_sub),
            ("u_sfc_sub", u_sfc_sub),
            ("q_dust_sub", q_dust_sub),
            ("ccn_aero_sub", ccn_aero_sub),
            ("inp_bc_sub", inp_bc_sub),
        )
        _opt_arg_present = tuple(k for k, v in _opt_arg_pairs if v is not None)
        has_sfc = sfc_fluxes is not None

        live_in: list[torch.Tensor] = [getattr(crm, k) for k in _core_crm_names]
        live_in.extend(getattr(crm, k) for k in _opt_crm_present)
        live_in.extend(v for _, v in _opt_arg_pairs if v is not None)
        if has_sfc:
            assert sfc_fluxes is not None
            live_in.extend([
                sfc_fluxes.u_star, sfc_fluxes.buoy_flux, sfc_fluxes.tau_x,
                sfc_fluxes.tau_y, sfc_fluxes.shf, sfc_fluxes.evap,
            ])

        key = (
            "crm_step_3d",
            id(vgrid),
            tuple(tuple(t.shape) for t in live_in),
            tuple(t.dtype for t in live_in),
            _opt_crm_present,
            _opt_arg_present,
            has_sfc,
            float(dt_crm), int(n_dyn_substeps), float(tau_sp_mom), mp_key,
            float(crm.dx), float(crm.dy), bool(enable_2d_crm_cmt), crm_rk3_tracer_transport_on(),
            int(os.environ.get("AOBA_CRM_MOIST_SUBCYCLES", "0") or 0),
            bool(get_fp16_fast_dynamics_default()),
            bool(return_updraft_diag),
        )
        n_core = len(_core_crm_names)
        n_opt_c = len(_opt_crm_present)

        def _crm_body(ins: list[torch.Tensor]) -> list[torch.Tensor]:
            pos = 0
            c_kwargs: dict[str, object] = {}
            for k in _core_crm_names:
                c_kwargs[k] = ins[pos]
                pos += 1
            for k in _opt_crm_present:
                c_kwargs[k] = ins[pos]
                pos += 1
            tmp_crm = CRMState(dx=crm.dx, dy=crm.dy, **c_kwargs)  # type: ignore[arg-type]
            a_map: dict[str, torch.Tensor | None] = {k: None for k, _ in _opt_arg_pairs}
            for k in _opt_arg_present:
                a_map[k] = ins[pos]
                pos += 1
            sfc_in = (
                SimpleNamespace(
                    u_star=ins[pos], buoy_flux=ins[pos + 1], tau_x=ins[pos + 2],
                    tau_y=ins[pos + 3], shf=ins[pos + 4], evap=ins[pos + 5],
                )
                if has_sfc
                else None
            )
            sp_res = _step_crm_physics_and_dynamics_impl(
                crm=tmp_crm, vgrid=vgrid, dt_crm=dt_crm, n_dyn_substeps=n_dyn_substeps,
                u_host_target=a_map["u_host_target"], v_host_target=a_map["v_host_target"],
                tau_sp_mom=tau_sp_mom,
                dtheta_m_ls_dt=a_map["dtheta_m_ls_dt"], dq_n_ls_dt=a_map["dq_n_ls_dt"],
                sfc_fluxes=sfc_in,  # type: ignore[arg-type]
                rad_heating_k_s=a_map["rad_heating_k_s"],
                z_c_col=a_map["z_c_col"], z_w_col=a_map["z_w_col"], dz_c_col=a_map["dz_c_col"],
                microphysics_scheme=microphysics_scheme,
                is_ocean_sub=a_map["is_ocean_sub"], u_sfc_sub=a_map["u_sfc_sub"],
                q_dust_sub=a_map["q_dust_sub"],
                dq_p_ls_dt=a_map["dq_p_ls_dt"],
                ccn_aero_sub=a_map["ccn_aero_sub"],
                inp_bc_sub=a_map["inp_bc_sub"],
                enable_2d_crm_cmt=enable_2d_crm_cmt,
                _detach_ws_out=_detach_ws_out,
                return_updraft_diag=return_updraft_diag,
            )
            out_list: list[torch.Tensor] = [getattr(tmp_crm, k) for k in _core_crm_names]
            out_list.extend(getattr(tmp_crm, k) for k in _opt_crm_present if k != "f_coriolis")
            out_list.extend([
                sp_res.dtheta_m_dt, sp_res.dq_n_dt, sp_res.dq_p_dt,
                sp_res.du_dt, sp_res.dv_dt, sp_res.precip_rain, sp_res.precip_snow,
            ])
            if sp_res.precip_rain_sub is not None and sp_res.precip_snow_sub is not None:
                out_list.extend([sp_res.precip_rain_sub, sp_res.precip_snow_sub])
            if return_updraft_diag and sp_res.q_out_plume_diag is not None and sp_res.q_out_tot_diag is not None and sp_res.m_up_diag is not None and sp_res.q_precip_net_diag is not None:
                out_list.extend([sp_res.q_out_plume_diag, sp_res.q_out_tot_diag, sp_res.m_up_diag, sp_res.q_precip_net_diag])
            return out_list

        outs = run_cuda_graph_cached(key, live_in, _crm_body, warmup_calls=0, clone_outputs=True)
        pos = 0
        for k in _core_crm_names:
            setattr(crm, k, outs[pos])
            pos += 1
        for k in _opt_crm_present:
            if k != "f_coriolis":
                setattr(crm, k, outs[pos])
                pos += 1
        n_extra = len(outs) - pos - 7
        has_sub_pr = n_extra in (2, 6)
        has_up_diag = bool(return_updraft_diag) and (n_extra in (4, 6))
        up_off = pos + (9 if has_sub_pr else 7)
        return SPTendencies(
            dtheta_m_dt=outs[pos],
            dq_n_dt=outs[pos + 1],
            dq_p_dt=outs[pos + 2],
            du_dt=outs[pos + 3],
            dv_dt=outs[pos + 4],
            precip_rain=outs[pos + 5],
            precip_snow=outs[pos + 6],
            precip_rain_sub=(outs[pos + 7] if has_sub_pr else None),
            precip_snow_sub=(outs[pos + 8] if has_sub_pr else None),
            q_out_plume_diag=(outs[up_off] if has_up_diag else None),
            q_out_tot_diag=(outs[up_off + 1] if has_up_diag else None),
            m_up_diag=(outs[up_off + 2] if has_up_diag else None),
            q_precip_net_diag=(outs[up_off + 3] if has_up_diag else None),
        )

    return _step_crm_physics_and_dynamics_impl(
        crm=crm, vgrid=vgrid, dt_crm=dt_crm, n_dyn_substeps=n_dyn_substeps,
        u_host_target=u_host_target, v_host_target=v_host_target, tau_sp_mom=tau_sp_mom,
        dtheta_m_ls_dt=dtheta_m_ls_dt, dq_n_ls_dt=dq_n_ls_dt, sfc_fluxes=sfc_fluxes,
        rad_heating_k_s=rad_heating_k_s, z_c_col=z_c_col, z_w_col=z_w_col, dz_c_col=dz_c_col,
        microphysics_scheme=microphysics_scheme, is_ocean_sub=is_ocean_sub,
        u_sfc_sub=u_sfc_sub, q_dust_sub=q_dust_sub, dq_p_ls_dt=dq_p_ls_dt,
        ccn_aero_sub=ccn_aero_sub, inp_bc_sub=inp_bc_sub, enable_2d_crm_cmt=enable_2d_crm_cmt,
        _detach_ws_out=_detach_ws_out, return_updraft_diag=return_updraft_diag,
    )


_ZETA_W_CPU_CACHE: dict[tuple[int, int], list[float]] = {}


def _resolve_crm_adv_dt_cap(is_2d_crm: bool, z_crm_top: float, dx_min: float) -> float:
    """Return advective substep cap [s] tiered by CRM lid height above jet regions."""
    is_meso_top = z_crm_top >= 68000.0
    is_trop_lid = z_crm_top <= 35000.0
    if is_2d_crm:
        dt_cap_base = 17.5 if is_meso_top else (24.0 if is_trop_lid else 25.0)
        u_ref_cfl = 110.0 if is_meso_top else (70.0 if is_trop_lid else 90.0)
        return min(dt_cap_base, 0.85 * dx_min / u_ref_cfl)
    # Per-column Galilean midpoint shift halves the jet velocity span inside the tropospheric SP lid
    # (<= 35 km), so u_l1_3d = 58.0 m/s covers up to 116 m/s jet spans while matching dt_fct_cap_3d = 18.0 s.
    dt_cap_3d = 17.5 if is_meso_top else 24.0
    u_l1_3d = 110.0 if is_meso_top else (58.0 if is_trop_lid else 95.0)
    return min(dt_cap_3d, 0.85 * dx_min / u_l1_3d)


def _step_crm_physics_and_dynamics_impl(
    crm: CRMState,
    vgrid: VerticalGrid,
    dt_crm: float,
    n_dyn_substeps: int = 1,
    u_host_target: torch.Tensor | None = None,
    v_host_target: torch.Tensor | None = None,
    tau_sp_mom: float = 600.0,
    dtheta_m_ls_dt: torch.Tensor | None = None,
    dq_n_ls_dt: torch.Tensor | None = None,
    sfc_fluxes: SurfaceFluxDiagnostics | None = None,
    rad_heating_k_s: torch.Tensor | None = None,
    z_c_col: torch.Tensor | None = None,
    z_w_col: torch.Tensor | None = None,
    dz_c_col: torch.Tensor | None = None,
    microphysics_scheme: str = "one_moment",
    is_ocean_sub: torch.Tensor | None = None,
    u_sfc_sub: torch.Tensor | None = None,
    q_dust_sub: torch.Tensor | None = None,
    dq_p_ls_dt: torch.Tensor | None = None,
    ccn_aero_sub: torch.Tensor | None = None,
    inp_bc_sub: torch.Tensor | None = None,
    enable_2d_crm_cmt: bool = False,
    _in_moist_subcycle: bool = False,
    _detach_ws_out: bool = True,
    _skip_qp_sync: bool = False,
    return_updraft_diag: bool = False,
) -> SPTendencies:
    nz, n_col, ny, nx = crm.rho_d.shape
    m_sub = n_col * ny * nx
    mp_key = str(microphysics_scheme).strip().lower()
    use_6c_mp = mp_key == "six_class_2m"
    use_2m_mp = mp_key == "two_moment"

    _moist_env = os.environ.get("AOBA_CRM_MOIST_SUBCYCLES", "").strip()
    if _moist_env:
        _n_moist = int(_moist_env)
        _dt_moist_thr = 150.0
    elif ny > 1 and nx > 1:
        _n_moist = max(1, int(math.ceil(float(dt_crm) / 360.0)))
        _dt_moist_thr = 360.0
    else:
        _n_moist = max(1, int(round(float(dt_crm) / 120.0)))
        _dt_moist_thr = 150.0
    if _n_moist > 1 and not _in_moist_subcycle and (nx > 1 or ny > 1) and float(dt_crm) > _dt_moist_thr:
        dt_m = float(dt_crm) / float(_n_moist)
        n_dyn_m = max(1, int(round(float(n_dyn_substeps) / float(_n_moist))))
        thm_mean_0 = mean_2d(crm.theta_m)
        qn_mean_0 = mean_2d(crm.q_n)
        qp_mean_0 = mean_2d(crm.q_p)
        u_mean_0 = mean_2d(crm.u)
        v_mean_0 = mean_2d(crm.v)
        du_relax_tot = torch.zeros_like(u_mean_0)
        dv_relax_tot = torch.zeros_like(v_mean_0)
        pr_r_acc = None
        pr_s_acc = None
        pr_rs_acc = None
        pr_ss_acc = None
        qpl_acc = None
        qtot_acc = None
        mup_acc = None
        qpnet_acc = None
        for m_i in range(_n_moist):
            u_t_i = u_host_target
            v_t_i = v_host_target
            tau_i = float(tau_sp_mom)
            if u_t_i is not None and v_t_i is not None:
                alpha_m_i = -math.expm1(-dt_m / max(tau_i, 1.0e-6))
                du_step = alpha_m_i * (u_t_i - mean_2d(crm.u))
                dv_step = alpha_m_i * (v_t_i - mean_2d(crm.v))
                du_relax_tot = du_relax_tot + du_step
                dv_relax_tot = dv_relax_tot + dv_step
            sp_i = _step_crm_physics_and_dynamics_impl(
                crm=crm,
                vgrid=vgrid,
                dt_crm=dt_m,
                n_dyn_substeps=n_dyn_m,
                u_host_target=u_t_i,
                v_host_target=v_t_i,
                tau_sp_mom=tau_i,
                dtheta_m_ls_dt=dtheta_m_ls_dt,
                dq_n_ls_dt=dq_n_ls_dt,
                sfc_fluxes=sfc_fluxes,
                rad_heating_k_s=rad_heating_k_s,
                z_c_col=z_c_col,
                z_w_col=z_w_col,
                dz_c_col=dz_c_col,
                microphysics_scheme=microphysics_scheme,
                is_ocean_sub=is_ocean_sub,
                u_sfc_sub=u_sfc_sub,
                q_dust_sub=q_dust_sub,
                dq_p_ls_dt=dq_p_ls_dt,
                ccn_aero_sub=ccn_aero_sub,
                inp_bc_sub=inp_bc_sub,
                enable_2d_crm_cmt=enable_2d_crm_cmt,
                _in_moist_subcycle=True,
                _detach_ws_out=(_detach_ws_out and (m_i == _n_moist - 1)),
                _skip_qp_sync=(m_i > 0 and dq_p_ls_dt is None),
                return_updraft_diag=return_updraft_diag,
            )
            pr_r_acc = sp_i.precip_rain if pr_r_acc is None else (pr_r_acc + sp_i.precip_rain)
            pr_s_acc = sp_i.precip_snow if pr_s_acc is None else (pr_s_acc + sp_i.precip_snow)
            if sp_i.precip_rain_sub is not None:
                pr_rs_acc = sp_i.precip_rain_sub if pr_rs_acc is None else (pr_rs_acc + sp_i.precip_rain_sub)
            if sp_i.precip_snow_sub is not None:
                pr_ss_acc = sp_i.precip_snow_sub if pr_ss_acc is None else (pr_ss_acc + sp_i.precip_snow_sub)
            if sp_i.q_out_plume_diag is not None:
                qpl_acc = sp_i.q_out_plume_diag if qpl_acc is None else (qpl_acc + sp_i.q_out_plume_diag)
            if sp_i.q_out_tot_diag is not None:
                qtot_acc = sp_i.q_out_tot_diag if qtot_acc is None else (qtot_acc + sp_i.q_out_tot_diag)
            if sp_i.m_up_diag is not None:
                mup_acc = sp_i.m_up_diag if mup_acc is None else (mup_acc + sp_i.m_up_diag)
            if sp_i.q_precip_net_diag is not None:
                # Signed sum across moist subcycles so 2x360 s nets identically to 720 s
                qpnet_acc = sp_i.q_precip_net_diag if qpnet_acc is None else (qpnet_acc + sp_i.q_precip_net_diag)

        thm_ls = dtheta_m_ls_dt if dtheta_m_ls_dt is not None else torch.zeros_like(thm_mean_0)
        qn_ls = dq_n_ls_dt if dq_n_ls_dt is not None else torch.zeros_like(qn_mean_0)
        qp_ls = dq_p_ls_dt if dq_p_ls_dt is not None else torch.zeros_like(qp_mean_0)
        inv_n = 1.0 / float(_n_moist)
        return SPTendencies(
            dtheta_m_dt=(mean_2d(crm.theta_m) - thm_mean_0) / dt_crm - thm_ls,
            dq_n_dt=(mean_2d(crm.q_n) - qn_mean_0) / dt_crm - qn_ls,
            dq_p_dt=(mean_2d(crm.q_p) - qp_mean_0) / dt_crm - qp_ls,
            du_dt=(mean_2d(crm.u) - u_mean_0 - du_relax_tot) / dt_crm,
            dv_dt=(mean_2d(crm.v) - v_mean_0 - dv_relax_tot) / dt_crm,
            precip_rain=pr_r_acc * inv_n,
            precip_snow=pr_s_acc * inv_n,
            precip_rain_sub=(pr_rs_acc * inv_n if pr_rs_acc is not None else None),
            precip_snow_sub=(pr_ss_acc * inv_n if pr_ss_acc is not None else None),
            q_out_plume_diag=qpl_acc,
            q_out_tot_diag=qtot_acc,
            m_up_diag=mup_acc,
            q_precip_net_diag=qpnet_acc,
        )

    # Record initial horizontal-mean profiles before CRM physics + subgrid transport
    _skip_subcycle_means = bool(_in_moist_subcycle and not (ny == 1 and nx > 1 and not enable_2d_crm_cmt))
    if _skip_subcycle_means:
        thm_mean_0 = qn_mean_0 = qp_mean_0 = u_mean_0 = v_mean_0 = crm.rho_d.new_empty((nz, n_col))
    else:
        thm_mean_0 = mean_2d(crm.theta_m)
        qn_mean_0 = mean_2d(crm.q_n)
        qp_mean_0 = mean_2d(crm.q_p)
        u_mean_0 = mean_2d(crm.u)
        v_mean_0 = mean_2d(crm.v)

    # 1. Apply optional large-scale host forcing & radiative heating
    if dtheta_m_ls_dt is not None:
        crm.theta_m = crm.theta_m + dt_crm * dtheta_m_ls_dt.view(nz, n_col, 1, 1)
    if dq_n_ls_dt is not None:
        dq_n_v = dt_crm * dq_n_ls_dt.view(nz, n_col, 1, 1)
        qn_tgt = torch.clamp(mean_2d(crm.q_n, keepdim=True) + dq_n_v, min=0.0)
        qn_raw = torch.clamp(crm.q_n + dq_n_v, min=0.0)
        qn_pos = mean_2d(qn_raw, keepdim=True)
        sc_qn = torch.where(qn_pos > 1.0e-12, qn_tgt / torch.clamp(qn_pos, min=1.0e-12), torch.zeros_like(qn_pos))
        crm.q_n = torch.where(qn_pos > 1.0e-12, qn_raw * sc_qn, qn_tgt.expand_as(qn_raw))
        q_ci = crm.q_c + crm.q_i
        sc_ci = torch.where(q_ci > crm.q_n, crm.q_n / torch.clamp(q_ci, min=1.0e-12), torch.ones_like(q_ci))
        crm.q_c = crm.q_c * sc_ci
        crm.q_i = crm.q_i * sc_ci
        crm.q_v = torch.clamp(crm.q_n - crm.q_c - crm.q_i, min=0.0)
    if dq_p_ls_dt is not None:
        crm.q_p = torch.clamp(crm.q_p + dt_crm * dq_p_ls_dt.view(nz, n_col, 1, 1), min=0.0)
    _exner_rad_pre: torch.Tensor | None = None
    if (
        not _skip_qp_sync
        and str(microphysics_scheme).strip().lower() == "six_class_2m"
        and crm.q_r is not None
        and crm.q_s is not None
        and crm.q_g is not None
    ):
        qp_tgt0 = torch.clamp(crm.q_p, min=0.0)
        qp_sum0 = torch.clamp(crm.q_r, min=0.0) + torch.clamp(crm.q_s, min=0.0) + torch.clamp(crm.q_g, min=0.0)
        need_sync0 = torch.abs(qp_tgt0 - qp_sum0) > 1.0e-9
        has_p0 = qp_sum0 > 1.0e-10
        sc_p0 = torch.where(has_p0, qp_tgt0 / torch.clamp(qp_sum0, min=1.0e-10), torch.zeros_like(qp_tgt0))
        _, _exner_rad_pre, t_sync0 = diagnose_pressure_temperature(crm.rho_d, crm.theta_m, crm.q_v)
        warm_p0 = (t_sync0 > C.T_FREEZE).to(qp_tgt0.dtype)
        qr_sync0 = torch.where(has_p0, torch.clamp(crm.q_r, min=0.0) * sc_p0, qp_tgt0 * warm_p0)
        qs_sync0 = torch.where(has_p0, torch.clamp(crm.q_s, min=0.0) * sc_p0, qp_tgt0 * (1.0 - warm_p0))
        qg_sync0 = torch.where(has_p0, torch.clamp(crm.q_g, min=0.0) * sc_p0, torch.zeros_like(qp_tgt0))
        crm.q_r = torch.where(need_sync0, qr_sync0, crm.q_r)
        crm.q_s = torch.where(need_sync0, qs_sync0, crm.q_s)
        crm.q_g = torch.where(need_sync0, qg_sync0, crm.q_g)
    if rad_heating_k_s is not None:
        # Convert dT/dt [K s^-1] to d(theta_m)/dt via (1 + RV_OVER_RD * q_v) / Exner
        if _exner_rad_pre is not None:
            exner_rad = _exner_rad_pre
        else:
            _, exner_rad, _ = diagnose_pressure_temperature(crm.rho_d, crm.theta_m, crm.q_v)
        q_fac = 1.0 + C.RV_OVER_RD * crm.q_v
        rad_3d = rad_heating_k_s.view(nz, n_col, 1, 1) if rad_heating_k_s.ndim == 2 else rad_heating_k_s
        crm.theta_m = crm.theta_m + dt_crm * rad_3d * q_fac / exner_rad

    # Relax horizontal-mean CRM momentum toward host velocity if coupled in SP mode
    du_relax_col = torch.zeros((nz, n_col), device=crm.rho_d.device, dtype=crm.rho_d.dtype)
    dv_relax_col = torch.zeros((nz, n_col), device=crm.rho_d.device, dtype=crm.rho_d.dtype)
    if u_host_target is not None and v_host_target is not None:
        alpha_m = -math.expm1(-float(dt_crm) / max(float(tau_sp_mom), 1.0e-6))
        du_relax = alpha_m * (u_host_target.view(nz, n_col, 1, 1) - mean_2d(crm.u, keepdim=True))
        dv_relax = alpha_m * (v_host_target.view(nz, n_col, 1, 1) - mean_2d(crm.v, keepdim=True))
        crm.u = crm.u + du_relax
        crm.v = crm.v + dv_relax
        if not _skip_subcycle_means:
            du_relax_col = mean_2d(du_relax)
            dv_relax_col = mean_2d(dv_relax)

    # 2. Acoustic/nonhydrostatic RK3-HEVI + Flux-Averaged Zalesak 3D FCT (Skamarock et al., 2012, Sec. 3c)
    # Note: When ny == 1 and nx == 1 (1D column spinup mode), horizontal acoustic waves vanish identically!
    # Split-explicit outer RK3-WS3 & donor-cell FCT obey the half-span jet + convective CFL
    # (after Galilean midpoint shift, high-top mesospheric jets span >160 m/s so z_top >= 68 km
    # uses u_ref_cfl = 110 m/s; tropospheric/lower-stratospheric lids <= 35 km have ~45-54 m/s
    # half-span so u_ref_cfl = 70 m/s and dt_cap = 24 s remain well within FCT <= 1.0).
    is_2d_crm = (ny == 1) ^ (nx == 1)
    _zw_key = (id(vgrid.zeta_w), int(vgrid.zeta_w.numel()))
    _zw_cpu = _ZETA_W_CPU_CACHE.get(_zw_key)
    if _zw_cpu is None:
        _zw_cpu = vgrid.zeta_w.detach().cpu().tolist()
        _ZETA_W_CPU_CACHE[_zw_key] = _zw_cpu
    z_crm_top = float(_zw_cpu[nz]) if nz < len(_zw_cpu) else float(vgrid.z_top)
    dt_cfl_max = _resolve_crm_adv_dt_cap(is_2d_crm, z_crm_top, min(crm.dx, crm.dy))

    if ny == 1 and nx == 1:
        n_sub = max(n_dyn_substeps, 0)
    else:
        n_sub_min = max(n_dyn_substeps, int(math.ceil(dt_crm / max(dt_cfl_max, 0.1))))
        # Universal acoustic-aligned substep snapping: searching a small window n >= n_sub_min
        # (strictly smaller/more stable dt_sub) eliminates fractional ceil(dtau / dt_ac_max)
        # acoustic-substep jumps across all resolutions and host timesteps.
        inv_h_ac = math.hypot(1.0 / crm.dx, 1.0 / crm.dy) if (nx > 1 and ny > 1) else (1.0 / crm.dx if nx > 1 else 1.0 / crm.dy)
        dt_ac_snap = 0.85 / max(350.0 * inv_h_ac, 1.0e-12)
        best_n = n_sub_min
        best_cost = float("inf")
        ovh_sub = 1.5 if is_2d_crm else 5.0
        for n_cand in range(n_sub_min, n_sub_min + 8):
            dt_cand = dt_crm / float(n_cand)
            na0 = max(1, int(math.ceil((dt_cand / 3.0) / max(dt_ac_snap, 0.1))))
            na1 = max(1, int(math.ceil((0.5 * dt_cand) / max(dt_ac_snap, 0.1))))
            na2 = max(1, int(math.ceil(dt_cand / max(dt_ac_snap, 0.1))))
            cost_cand = float(n_cand) * (float(na0 + na1 + na2) + ovh_sub)
            if cost_cand < best_cost - 1.0e-6:
                best_cost = cost_cand
                best_n = n_cand
        n_sub = best_n
    dt_sub = dt_crm / float(max(n_sub, 1))
    dz_fct = dz_c_col if dz_c_col is not None else vgrid.dzeta_c

    # Group acoustic substeps into advective super-steps so explicit donor-cell FCT obeys CFL <= 1.
    has_horiz_crm = (nx > 1) or (ny > 1)
    adv_group = max(1, min(n_sub, int(math.floor(dt_cfl_max / max(dt_sub, 1.0e-3))))) if has_horiz_crm else 1
    sgs_stride = max(1, int(math.floor(120.0 / max(dt_sub, 1.0e-3)))) if has_horiz_crm else 1
    if has_horiz_crm and adv_group > 1 and sgs_stride >= adv_group:
        # Align SGS stride to an integer multiple of adv_group so fused substep groups never split
        sgs_stride = (sgs_stride // adv_group) * adv_group
    use_metal_crm = can_use_crm_metal(crm.rho_d)
    _use_fused_post_metal = bool(use_metal_crm and ny > 1 and nx > 1)
    # Prepare 2D `[Nz, n_col]` (Metal) or 4D `[Nz, m_sub]` vertical metrics before MYNN & microphysics
    if use_metal_crm:
        zc_flat = z_c_col if z_c_col is not None else vgrid.zeta_c.view(nz, 1)
        zw_flat = z_w_col if z_w_col is not None else vgrid.zeta_w.view(nz + 1, 1)
        dz_flat = dz_c_col if dz_c_col is not None else vgrid.dzeta_c.view(nz, 1)
    else:
        zc_flat = (
            z_c_col.unsqueeze(-1).unsqueeze(-1).expand(nz, n_col, ny, nx).reshape(nz, m_sub)
            if z_c_col is not None
            else vgrid.zeta_c.view(nz, 1)
        )
        zw_flat = (
            z_w_col.unsqueeze(-1).unsqueeze(-1).expand(nz + 1, n_col, ny, nx).reshape(nz + 1, m_sub)
            if z_w_col is not None
            else vgrid.zeta_w.view(nz + 1, 1)
        )
        dz_flat = (
            dz_c_col.unsqueeze(-1).unsqueeze(-1).expand(nz, n_col, ny, nx).reshape(nz, m_sub)
            if dz_c_col is not None
            else vgrid.dzeta_c.view(nz, 1)
        )

    # 2. Implicit MYNN Level 2.5 vertical boundary-layer turbulence BEFORE explicit CRM RK3-HEVI
    # so daytime surface heat/moisture fluxes enter the PBL immediately and spin up thermals in phase with LST.
    _w_eff_cached: torch.Tensor | None = None
    _u_post_mynn_2d: torch.Tensor | None = None
    _v_post_mynn_2d: torch.Tensor | None = None
    if sfc_fluxes is not None:
        def _bcast_sfc(arr: torch.Tensor) -> torch.Tensor:
            if arr.ndim == 1 and int(arr.numel()) == n_col and m_sub != n_col:
                return arr.view(n_col, 1, 1).expand(n_col, ny, nx).reshape(m_sub)
            return arr.reshape(m_sub)

        u_mynn_in = torch.roll(crm.u, 1, dims=-1).add_(crm.u).mul_(0.5) if nx > 1 else crm.u
        v_mynn_in = torch.roll(crm.v, 1, dims=-2).add_(crm.v).mul_(0.5) if ny > 1 else crm.v
        u_f, v_f, thm_f, qn_f, qke_f, _, _, qv_f, qc_f, qi_f = step_mynn_level25(
            rho_d=crm.rho_d.reshape(nz, m_sub),
            u=u_mynn_in.reshape(nz, m_sub),
            v=v_mynn_in.reshape(nz, m_sub),
            theta_m_c=crm.theta_m.reshape(nz, m_sub),
            q_n=crm.q_n.reshape(nz, m_sub),
            q_v=crm.q_v.reshape(nz, m_sub),
            q_c=crm.q_c.reshape(nz, m_sub),
            q_i=crm.q_i.reshape(nz, m_sub),
            qke=crm.qke.reshape(nz, m_sub),
            z_c=zc_flat,
            z_w=zw_flat,
            dz_c=dz_flat,
            u_star=_bcast_sfc(sfc_fluxes.u_star),
            sfc_buoy_flux=_bcast_sfc(sfc_fluxes.buoy_flux),
            tau_x_sfc=_bcast_sfc(sfc_fluxes.tau_x),
            tau_y_sfc=_bcast_sfc(sfc_fluxes.tau_y),
            shf_sfc=_bcast_sfc(sfc_fluxes.shf),
            evap_sfc=_bcast_sfc(sfc_fluxes.evap),
            dt=dt_crm,
            return_hydrometeors=True,
            do_sat_adj=False,
            return_km_kh=False,
        )
        if _use_fused_post_metal:
            crm.u, crm.v, _ = dispatch_crm_post_mynn_pre_mp_metal(
                u_f, v_f, u_mynn_in, v_mynn_in, crm.u, crm.v, crm.w, qke_f,
                do_uv_upd=True, want_weff=False,
            )
        else:
            du_mynn_c = u_f.reshape(nz, n_col, ny, nx).sub_(u_mynn_in)
            dv_mynn_c = v_f.reshape(nz, n_col, ny, nx).sub_(v_mynn_in)
            crm.u = torch.roll(du_mynn_c, -1, dims=-1).add_(du_mynn_c).mul_(0.5).add_(crm.u) if nx > 1 else crm.u + du_mynn_c
            crm.v = torch.roll(dv_mynn_c, -1, dims=-2).add_(dv_mynn_c).mul_(0.5).add_(crm.v) if ny > 1 else crm.v + dv_mynn_c
        crm.theta_m = thm_f.reshape(nz, n_col, ny, nx)
        crm.q_n = qn_f.reshape(nz, n_col, ny, nx)
        crm.qke = qke_f.reshape(nz, n_col, ny, nx)
        crm.q_v = qv_f.reshape(nz, n_col, ny, nx)
        crm.q_c = qc_f.reshape(nz, n_col, ny, nx)
        crm.q_i = qi_f.reshape(nz, n_col, ny, nx)
    if ny == 1 and nx > 1 and not enable_2d_crm_cmt:
        _u_post_mynn_2d = mean_2d(crm.u, keepdim=True)
        _v_post_mynn_2d = mean_2d(crm.v, keepdim=True)

    # 3. Acoustic/nonhydrostatic RK3-HEVI + Flux-Averaged Zalesak 3D FCT
    if n_sub > 0:
        # Exact Galilean co-moving frame shift per column (Grabowski, 2001; Khairoutdinov et al., 2005):
        # Periodic compressible Euler + Smagorinsky SGS + FCT + perturbation Rayleigh sponge are strictly
        # invariant under a column-uniform horizontal velocity shift (U_shift, V_shift). Choosing the column
        # midpoint 0.5*(u_max + u_min) cuts peak stratospheric polar-night jet advection speed in half
        # (e.g. 87 m/s -> +-46 m/s, keeping Wicker-Skamarock RK3 CFL << 1.25) with zero extra substeps
        # and zero CPU-GPU synchronizations.
        use_galilean = (nx > 1) or (ny > 1)
        u_gal_shift: torch.Tensor | None = None
        v_gal_shift: torch.Tensor | None = None
        if use_galilean:
            if nx > 1:
                u_gal_shift = 0.5 * (
                    crm.u.amax(dim=(0, 2, 3), keepdim=True) + crm.u.amin(dim=(0, 2, 3), keepdim=True)
                )
                crm.u = crm.u - u_gal_shift
            if ny > 1:
                v_gal_shift = 0.5 * (
                    crm.v.amax(dim=(0, 2, 3), keepdim=True) + crm.v.amin(dim=(0, 2, 3), keepdim=True)
                )
                crm.v = crm.v - v_gal_shift
        dz_c_sgs = dz_c_col.view(nz, -1, 1, 1) if dz_c_col is not None else vgrid.dzeta_c.view(nz, 1, 1, 1)
        dz_w_sgs = (
            (z_c_col[1:] - z_c_col[:-1]).view(nz - 1, -1, 1, 1)
            if z_c_col is not None
            else (vgrid.zeta_c[1:] - vgrid.zeta_c[:-1]).view(nz - 1, 1, 1, 1)
        )
        Thm_cur = crm.rho_d * crm.theta_m
        thm_box: list[torch.Tensor] = []
        sgs_cached: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        qp_ws = torch.empty_like(crm.q_r) if (use_6c_mp and crm.q_r is not None) else None
        s_idx = 0
        no_clone_pp = use_metal_crm
        while s_idx < n_sub:
            k_cnt = min(adv_group, n_sub - s_idx)
            can_fuse_sub = (
                k_cnt > 1
                and no_clone_pp
                and crm.rho_d.device.type in ("mps", "cuda")
                and nz <= 64
                and (
                    (ny == 1 and 1 < nx <= 32 and (32 % nx == 0))
                    or (ny > 1 and nx > 1 and (ny * nx) <= 1600)
                )
                and ((s_idx // sgs_stride) == ((s_idx + k_cnt - 1) // sgs_stride))
            )
            rho_start = crm.rho_d if ((k_cnt == 1 or can_fuse_sub) and no_clone_pp) else crm.rho_d.clone()
            if k_cnt == 1 or can_fuse_sub:
                if sgs_cached is None or (s_idx % sgs_stride == 0):
                    if use_metal_crm and ny > 1 and nx > 1:
                        sgs_cached = _compute_3d_sgs_tendencies(
                            crm.rho_d, crm.u, crm.v, crm.w,
                            (crm.theta_m if s_idx == 0 else Thm_cur),
                            crm.dx, crm.dy, dz_c_sgs, dz_w_sgs,
                            dt_sub=dt_sub, q_n=crm.q_n, thm_is_coupled=(s_idx > 0),
                        )
                    else:
                        thm_sgs = crm.theta_m if s_idx == 0 else (Thm_cur / torch.clamp(crm.rho_d, min=1.0e-8))
                        sgs_cached = _compute_3d_sgs_tendencies(
                            crm.rho_d, crm.u, crm.v, crm.w, thm_sgs, crm.dx, crm.dy, dz_c_sgs, dz_w_sgs,
                            dt_sub=dt_sub, q_n=crm.q_n,
                        )
                fx_mean, fy_mean, fz_mean = step_crm_rk3_hevi(
                    crm, vgrid, dt_sub, z_c_col=z_c_col, dz_c_col=dz_c_col,
                    Thm_in=Thm_cur, sgs_in=sgs_cached, update_theta_m=False, thm_out=thm_box,
                    clone_out=not no_clone_pp,
                    n_sub_grp=k_cnt if can_fuse_sub else 1,
                    dz_w_int_in=dz_w_sgs,
                )
                Thm_cur = thm_box[0]
            else:
                fx_acc: torch.Tensor | None = None
                fy_acc: torch.Tensor | None = None
                fz_acc: torch.Tensor | None = None
                for sub_i in range(k_cnt):
                    cur_s = s_idx + sub_i
                    if sgs_cached is None or (cur_s % sgs_stride == 0):
                        if use_metal_crm and ny > 1 and nx > 1:
                            sgs_cached = _compute_3d_sgs_tendencies(
                                crm.rho_d, crm.u, crm.v, crm.w,
                                (crm.theta_m if cur_s == 0 else Thm_cur),
                                crm.dx, crm.dy, dz_c_sgs, dz_w_sgs,
                                dt_sub=dt_sub, q_n=crm.q_n, thm_is_coupled=(cur_s > 0),
                            )
                        else:
                            thm_sgs = crm.theta_m if cur_s == 0 else (Thm_cur / torch.clamp(crm.rho_d, min=1.0e-8))
                            sgs_cached = _compute_3d_sgs_tendencies(
                                crm.rho_d, crm.u, crm.v, crm.w, thm_sgs, crm.dx, crm.dy, dz_c_sgs, dz_w_sgs,
                                dt_sub=dt_sub, q_n=crm.q_n,
                            )
                    fx, fy, fz = step_crm_rk3_hevi(
                        crm, vgrid, dt_sub, z_c_col=z_c_col, dz_c_col=dz_c_col,
                        Thm_in=Thm_cur, sgs_in=sgs_cached, update_theta_m=False, thm_out=thm_box,
                        clone_out=not no_clone_pp,
                        dz_w_int_in=dz_w_sgs,
                    )
                    Thm_cur = thm_box[0]
                    if sub_i == 0:
                        fx_acc = fx.clone()
                        fz_acc = fz.clone()
                        if ny > 1:
                            fy_acc = fy.clone()
                    else:
                        assert fx_acc is not None and fz_acc is not None
                        fx_acc.add_(fx)
                        fz_acc.add_(fz)
                        if ny > 1 and fy_acc is not None:
                            fy_acc.add_(fy)
                inv_k = 1.0 / float(k_cnt)
                assert fx_acc is not None and fz_acc is not None
                fx_acc.mul_(inv_k)
                fz_acc.mul_(inv_k)
                fx_mean = fx_acc
                fz_mean = fz_acc
                if ny > 1 and fy_acc is not None:
                    fy_acc.mul_(inv_k)
                    fy_mean = fy_acc
                else:
                    fy_mean = fx_mean
            dt_adv = dt_sub * float(k_cnt)
            dt_fct_cap_3d = min(18.0, 0.85 * min(crm.dx, crm.dy) / 58.0) if (nx > 1 and ny > 1) else dt_adv
            n_fct = max(1, int(math.ceil(dt_adv / max(dt_fct_cap_3d, 0.1)))) if (nx > 1 and ny > 1) else 1
            dt_fct = dt_adv / float(n_fct)
            drho_fct = (crm.rho_d - rho_start) if n_fct > 1 else None
            for fct_i in range(n_fct):
                if n_fct == 1:
                    ro_f, rn_f = rho_start, crm.rho_d
                else:
                    assert drho_fct is not None
                    ro_f = rho_start if fct_i == 0 else (rho_start + (float(fct_i) / float(n_fct)) * drho_fct)
                    rn_f = crm.rho_d if (fct_i == n_fct - 1) else (rho_start + (float(fct_i + 1) / float(n_fct)) * drho_fct)
                if use_2m_mp and crm.n_c is not None and crm.n_i is not None:
                    if use_metal_crm:
                        crm.q_n, crm.q_p, crm.n_c, crm.n_i = dispatch_crm_fct_quad_metal(
                            crm.q_n, crm.q_p, crm.n_c, crm.n_i, ro_f, rn_f,
                            fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct,
                            clone_out=not no_clone_pp,
                        )
                    else:
                        crm.q_n = fct_advect_3d(crm.q_n, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        crm.q_p = fct_advect_3d(crm.q_p, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        crm.n_c = fct_advect_3d(crm.n_c, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        crm.n_i = fct_advect_3d(crm.n_i, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                elif use_6c_mp:
                    if use_metal_crm:
                        has_rsg_q = (crm.q_r is not None and crm.q_s is not None and crm.q_g is not None)
                        has_ci_n = (crm.n_c is not None and crm.n_i is not None)
                        has_rsg_n = (crm.n_r is not None and crm.n_s is not None and crm.n_g is not None)
                        if has_rsg_q:
                            assert crm.q_r is not None and crm.q_s is not None and crm.q_g is not None
                            qs_in: list[torch.Tensor] = [crm.q_n, crm.q_c, crm.q_i, crm.q_r, crm.q_s, crm.q_g]
                            if has_ci_n:
                                assert crm.n_c is not None and crm.n_i is not None
                                qs_in.extend([crm.n_c, crm.n_i])
                            if has_rsg_n:
                                assert crm.n_r is not None and crm.n_s is not None and crm.n_g is not None
                                qs_in.extend([crm.n_r, crm.n_s, crm.n_g])
                            qs_out = dispatch_crm_fct_multi_metal(
                                tuple(qs_in), ro_f, rn_f,
                                fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct,
                                clone_out=not no_clone_pp,
                            )
                            crm.q_n, crm.q_c, crm.q_i, crm.q_r, crm.q_s, crm.q_g = qs_out[:6]
                            idx_next = 6
                            if has_ci_n:
                                crm.n_c, crm.n_i = qs_out[idx_next], qs_out[idx_next + 1]
                                idx_next += 2
                            if has_rsg_n:
                                crm.n_r, crm.n_s, crm.n_g = qs_out[idx_next], qs_out[idx_next + 1], qs_out[idx_next + 2]
                            if fct_i == n_fct - 1:
                                if qp_ws is not None:
                                    torch.add(crm.q_r, crm.q_s, out=qp_ws)
                                    qp_ws.add_(crm.q_g)
                                    crm.q_p = qp_ws
                                else:
                                    crm.q_p = crm.q_r + crm.q_s + crm.q_g
                        else:
                            qs_in_46: list[torch.Tensor] = [crm.q_n, crm.q_p, crm.q_c, crm.q_i]
                            if has_ci_n:
                                assert crm.n_c is not None and crm.n_i is not None
                                qs_in_46.extend([crm.n_c, crm.n_i])
                            qs_out_46 = dispatch_crm_fct_multi_metal(
                                tuple(qs_in_46), ro_f, rn_f,
                                fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct,
                                clone_out=not no_clone_pp,
                            )
                            crm.q_n, crm.q_p, crm.q_c, crm.q_i = qs_out_46[:4]
                            if has_ci_n:
                                crm.n_c, crm.n_i = qs_out_46[4], qs_out_46[5]
                    else:
                        crm.q_n = fct_advect_3d(crm.q_n, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        crm.q_c = fct_advect_3d(crm.q_c, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        crm.q_i = fct_advect_3d(crm.q_i, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        if crm.q_r is not None and crm.q_s is not None and crm.q_g is not None:
                            crm.q_r = fct_advect_3d(crm.q_r, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                            crm.q_s = fct_advect_3d(crm.q_s, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                            crm.q_g = fct_advect_3d(crm.q_g, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                            if fct_i == n_fct - 1:
                                crm.q_p = crm.q_r + crm.q_s + crm.q_g
                        else:
                            crm.q_p = fct_advect_3d(crm.q_p, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                        for _na in ("n_c", "n_i", "n_r", "n_s", "n_g"):
                            _nv = getattr(crm, _na, None)
                            if _nv is not None:
                                setattr(crm, _na, fct_advect_3d(_nv, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct))
                elif use_metal_crm:
                    crm.q_n, crm.q_p = dispatch_crm_fct_pair_metal(
                        crm.q_n, crm.q_p, ro_f, rn_f,
                        fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct,
                        clone_out=not no_clone_pp,
                    )
                else:
                    crm.q_n = fct_advect_3d(crm.q_n, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
                    crm.q_p = fct_advect_3d(crm.q_p, ro_f, rn_f, fx_mean, fy_mean, fz_mean, crm.dx, crm.dy, dz_fct, dt_fct)
            s_idx += k_cnt
        if no_clone_pp and _detach_ws_out:
            # Detach CRM tensors from shared RK3-HEVI & FCT workspace buffers once after all substeps finish
            crm.rho_d = crm.rho_d.clone()
            crm.w = crm.w.clone()
            if not _use_fused_post_metal:
                if u_gal_shift is None:
                    crm.u = crm.u.clone()
                if v_gal_shift is None:
                    crm.v = crm.v.clone()
            if use_2m_mp and crm.n_c is not None and crm.n_i is not None:
                crm.q_n = crm.q_n.clone()
                crm.q_p = crm.q_p.clone()
                crm.n_c = crm.n_c.clone()
                crm.n_i = crm.n_i.clone()
            elif use_6c_mp:
                crm.q_n = crm.q_n.clone()
                crm.q_p = crm.q_p.clone()
                if not _use_fused_post_metal:
                    crm.q_c = crm.q_c.clone()
                    crm.q_i = crm.q_i.clone()
                for _c6_attr in ("q_r", "q_s", "q_g", "n_c", "n_i", "n_r", "n_s", "n_g"):
                    _c6_v = getattr(crm, _c6_attr, None)
                    if _c6_v is not None:
                        setattr(crm, _c6_attr, _c6_v.clone())
        if _use_fused_post_metal:
            (
                crm.theta_m, crm.q_c, crm.q_i, crm.q_v,
                crm.u, crm.v, _um_tmp, _vm_tmp,
            ) = dispatch_crm_post_dyn_pre_mynn_metal(
                crm.rho_d, Thm_cur, crm.u, crm.v, crm.q_n, crm.q_c, crm.q_i,
                u_gal_shift, v_gal_shift,
                want_mynn=False,
            )
        else:
            if u_gal_shift is not None:
                crm.u = crm.u + u_gal_shift
            if v_gal_shift is not None:
                crm.v = crm.v + v_gal_shift
            if ny == 1 and nx > 1 and not enable_2d_crm_cmt:
                u_pre_pbl = _u_post_mynn_2d if _u_post_mynn_2d is not None else (u_mean_0 + du_relax_col).unsqueeze(-1).unsqueeze(-1)
                v_pre_pbl = _v_post_mynn_2d if _v_post_mynn_2d is not None else (v_mean_0 + dv_relax_col).unsqueeze(-1).unsqueeze(-1)
                crm.u = crm.u + (u_pre_pbl - mean_2d(crm.u, keepdim=True))
                crm.v = crm.v + (v_pre_pbl - mean_2d(crm.v, keepdim=True))
            crm.theta_m = Thm_cur / crm.rho_d
            q_ci_sum = crm.q_c + crm.q_i
            scale_ci = torch.where(q_ci_sum > crm.q_n, crm.q_n / torch.clamp(q_ci_sum, min=1.0e-12), torch.ones_like(q_ci_sum))
            crm.q_c = crm.q_c * scale_ci
            crm.q_i = crm.q_i * scale_ci
            crm.q_v = torch.clamp(crm.q_n - crm.q_c - crm.q_i, min=0.0)

    if _use_fused_post_metal and (use_6c_mp or use_2m_mp):
        _, _, _w_eff_cached = dispatch_crm_post_mynn_pre_mp_metal(
            crm.u, crm.v, crm.u, crm.v, crm.u, crm.v, crm.w, crm.qke,
            do_uv_upd=False, want_weff=True,
        )

    # 4. Mixed-phase microphysics (6-class 2M Morrison, 2-moment KK00, or 1-moment SAM KR03) & sedimentation
    q_out_plume_diag_out: torch.Tensor | None = None
    q_out_tot_diag_out: torch.Tensor | None = None
    m_up_diag_out: torch.Tensor | None = None
    q_precip_net_diag_out: torch.Tensor | None = None
    if use_6c_mp and crm.q_r is not None and crm.q_s is not None and crm.q_g is not None:
        from aoba.microphysics_6class import step_microphysics_six_class_2m

        _w_eff_arg = (
            _w_eff_cached
            if _w_eff_cached is not None
            else (torch.clamp(0.5 * (crm.w[:-1] + crm.w[1:]), min=0.0) + 0.7 * torch.sqrt(0.5 * torch.clamp(crm.qke, min=0.0)))
        )
        if return_updraft_diag:
            # AOBA Formulation Eq. (8.14f); Siebesma & Cuijpers (1995): buoyant-updraft core (w > 0 & theta_m' > 0)
            _w_cell_d = 0.5 * (crm.w[:-1] + crm.w[1:])
            _thm_anom_d = crm.theta_m - mean_2d(crm.theta_m, keepdim=True)
            _up_mask_d = ((_w_cell_d > 0.0) & (_thm_anom_d > 0.0)).to(crm.rho_d.dtype)
            _rho_pre_d = crm.rho_d
            if nz >= 2:
                _rho_int_d = 0.5 * (crm.rho_d[:-1] + crm.rho_d[1:])
                _thm_int_d = 0.5 * (crm.theta_m[:-1] + crm.theta_m[1:])
                _thm_int_anom_d = _thm_int_d - mean_2d(_thm_int_d, keepdim=True)
                _m_up_int_d = mean_2d(
                    _rho_int_d * torch.clamp(crm.w[1:-1], min=0.0) * (_thm_int_anom_d > 0.0).to(crm.rho_d.dtype)
                ) * float(dt_crm)
                m_up_diag_out = torch.cat([_m_up_int_d, torch.zeros_like(_m_up_int_d[:1])], dim=0)
            else:
                m_up_diag_out = torch.zeros((nz, n_col), device=crm.rho_d.device, dtype=crm.rho_d.dtype)
            (
                crm.theta_m, crm.q_v, crm.q_c, crm.q_i,
                crm.q_r, crm.q_s, crm.q_g,
                crm.n_c, crm.n_i, crm.n_r, crm.n_s, crm.n_g,
                rain_sub, snow_sub, _q_prod_4d, _q_evap_4d,
            ) = step_microphysics_six_class_2m(
                rho_d=crm.rho_d,
                theta_m=crm.theta_m,
                q_v=crm.q_v,
                q_c=crm.q_c,
                q_i=crm.q_i,
                q_r=crm.q_r,
                q_s=crm.q_s,
                q_g=crm.q_g,
                n_c=crm.n_c,
                n_i=crm.n_i,
                n_r=crm.n_r,
                n_s=crm.n_s,
                n_g=crm.n_g,
                dz_c=dz_c_col if dz_c_col is not None else vgrid.dzeta_c,
                dt=dt_crm,
                is_ocean_sub=is_ocean_sub,
                u_sfc_sub=u_sfc_sub,
                q_dust_sub=q_dust_sub,
                ccn_aero_sub=ccn_aero_sub,
                inp_bc_sub=inp_bc_sub,
                w_eff=_w_eff_arg,
                dx_m=float(crm.dx),
                inplace=True,
                return_q_prod=True,
                return_q_evap=True,
            )
            _rho_mean_d = torch.clamp(mean_2d(_rho_pre_d), min=1.0e-8)
            q_out_tot_diag_out = mean_2d(_rho_pre_d * _q_prod_4d) / _rho_mean_d
            q_out_plume_diag_out = mean_2d(_rho_pre_d * _q_prod_4d * _up_mask_d) / _rho_mean_d
            q_precip_net_diag_out = mean_2d(_rho_pre_d * (_q_prod_4d - _q_evap_4d)) / _rho_mean_d
        else:
            (
                crm.theta_m, crm.q_v, crm.q_c, crm.q_i,
                crm.q_r, crm.q_s, crm.q_g,
                crm.n_c, crm.n_i, crm.n_r, crm.n_s, crm.n_g,
                rain_sub, snow_sub,
            ) = step_microphysics_six_class_2m(
                rho_d=crm.rho_d,
                theta_m=crm.theta_m,
                q_v=crm.q_v,
                q_c=crm.q_c,
                q_i=crm.q_i,
                q_r=crm.q_r,
                q_s=crm.q_s,
                q_g=crm.q_g,
                n_c=crm.n_c,
                n_i=crm.n_i,
                n_r=crm.n_r,
                n_s=crm.n_s,
                n_g=crm.n_g,
                dz_c=dz_c_col if dz_c_col is not None else vgrid.dzeta_c,
                dt=dt_crm,
                is_ocean_sub=is_ocean_sub,
                u_sfc_sub=u_sfc_sub,
                q_dust_sub=q_dust_sub,
                ccn_aero_sub=ccn_aero_sub,
                inp_bc_sub=inp_bc_sub,
                w_eff=_w_eff_arg,
                dx_m=float(crm.dx),
                inplace=True,
            )
        crm.q_n = crm.q_v + crm.q_c + crm.q_i
        crm.q_p = crm.q_r + crm.q_s + crm.q_g
        rain_col = mean_2d(rain_sub)
        snow_col = mean_2d(snow_sub)
    else:
        if use_2m_mp and crm.n_c is not None and crm.n_i is not None:
            if _w_eff_cached is not None:
                w_eff = _w_eff_cached.reshape(nz, m_sub)
            else:
                w_center = 0.5 * (crm.w[:-1] + crm.w[1:])
                w_eff = (torch.clamp(w_center, min=0.0) + 0.7 * torch.sqrt(0.5 * torch.clamp(crm.qke, min=0.0))).reshape(nz, m_sub)
            mp = step_microphysics_two_moment(
                rho_d=crm.rho_d.reshape(nz, m_sub),
                theta_m_c=crm.theta_m.reshape(nz, m_sub),
                q_n=crm.q_n.reshape(nz, m_sub),
                q_p=crm.q_p.reshape(nz, m_sub),
                q_v_prev=crm.q_v.reshape(nz, m_sub),
                n_c_in=crm.n_c.reshape(nz, m_sub),
                n_i_in=crm.n_i.reshape(nz, m_sub),
                dz_c=dz_flat,
                dt=dt_crm,
                w_eff=w_eff,
                is_ocean=is_ocean_sub.reshape(m_sub) if is_ocean_sub is not None else None,
                u_sfc=u_sfc_sub.reshape(m_sub) if u_sfc_sub is not None else None,
                q_dust=q_dust_sub.reshape(nz, m_sub) if q_dust_sub is not None else None,
                dx_m=float(crm.dx),
                ccn_aero=(
                    ccn_aero_sub.reshape(nz, m_sub)
                    if (ccn_aero_sub is not None and ccn_aero_sub.ndim >= 4)
                    else (ccn_aero_sub.reshape(m_sub) if ccn_aero_sub is not None else None)
                ),
                inp_bc=inp_bc_sub.reshape(nz, m_sub) if inp_bc_sub is not None else None,
            )
            if mp.n_c is not None:
                crm.n_c = mp.n_c.reshape(nz, n_col, ny, nx)
            if mp.n_i is not None:
                crm.n_i = mp.n_i.reshape(nz, n_col, ny, nx)
        else:
            mp = step_microphysics(
                rho_d=crm.rho_d.reshape(nz, m_sub),
                theta_m_c=crm.theta_m.reshape(nz, m_sub),
                q_n=crm.q_n.reshape(nz, m_sub),
                q_p=crm.q_p.reshape(nz, m_sub),
                q_v_prev=crm.q_v.reshape(nz, m_sub),
                dz_c=dz_flat,
                dt=dt_crm,
            )
        crm.theta_m = mp.theta_m_c.reshape(nz, n_col, ny, nx)
        crm.q_n = mp.q_n.reshape(nz, n_col, ny, nx)
        crm.q_p = mp.q_p.reshape(nz, n_col, ny, nx)
        crm.q_v = mp.q_v.reshape(nz, n_col, ny, nx)
        crm.q_c = mp.q_c.reshape(nz, n_col, ny, nx)
        crm.q_i = mp.q_i.reshape(nz, n_col, ny, nx)

        rain_sub = mp.precip_rain.reshape(n_col, ny, nx)
        snow_sub = mp.precip_snow.reshape(n_col, ny, nx)
        rain_col = mean_2d(rain_sub)
        snow_col = mean_2d(snow_sub)

    # Diagnose net CRM physics/convective tendencies relative to pre-step + LS forcing
    if _skip_subcycle_means:
        dthm_crm = dqn_crm = dqp_crm = du_crm = dv_crm = thm_mean_0
    else:
        thm_ls = dtheta_m_ls_dt if dtheta_m_ls_dt is not None else torch.zeros_like(thm_mean_0)
        qn_ls = dq_n_ls_dt if dq_n_ls_dt is not None else torch.zeros_like(qn_mean_0)
        qp_ls = dq_p_ls_dt if dq_p_ls_dt is not None else torch.zeros_like(qp_mean_0)

        dthm_crm = (mean_2d(crm.theta_m) - thm_mean_0) / dt_crm - thm_ls
        dqn_crm = (mean_2d(crm.q_n) - qn_mean_0) / dt_crm - qn_ls
        dqp_crm = (mean_2d(crm.q_p) - qp_mean_0) / dt_crm - qp_ls
        du_crm = (mean_2d(crm.u) - u_mean_0 - du_relax_col) / dt_crm
        dv_crm = (mean_2d(crm.v) - v_mean_0 - dv_relax_col) / dt_crm

    return SPTendencies(
        dtheta_m_dt=dthm_crm,
        dq_n_dt=dqn_crm,
        dq_p_dt=dqp_crm,
        du_dt=du_crm,
        dv_dt=dv_crm,
        precip_rain=rain_col,
        precip_snow=snow_col,
        precip_rain_sub=rain_sub,
        precip_snow_sub=snow_sub,
        q_out_plume_diag=q_out_plume_diag_out,
        q_out_tot_diag=q_out_tot_diag_out,
        m_up_diag=m_up_diag_out,
        q_precip_net_diag=q_precip_net_diag_out,
    )


# ---------------------------------------------------------------------------
# 4. Coupled Single-Column / 3D CRM Radiative-Convective Equilibrium Driver
# ---------------------------------------------------------------------------
@dataclass
class RCEDiagnostics:
    """Instantaneous column-mean diagnostics from `step_coupled_crm_rce`."""

    olr: torch.Tensor          # Outgoing longwave radiation at TOA [N_col] [W m^-2]
    asr: torch.Tensor          # Absorbed shortwave radiation at TOA [N_col] [W m^-2]
    precip_tot: torch.Tensor   # Total surface precipitation [N_col] [kg m^-2 s^-1]
    shf: torch.Tensor          # Surface sensible heat flux [N_col] [W m^-2]
    lhf: torch.Tensor          # Surface latent heat flux [N_col] [W m^-2]
    gpp: torch.Tensor          # Canopy GPP (over land) [N_col] [umol CO2 m^-2 s^-1]
    max_w: float               # Peak 3D vertical velocity magnitude [m s^-1]


def step_coupled_crm_rce(
    crm: CRMState,
    sfc: SurfaceState,
    vgrid: VerticalGrid,
    dt_crm: float,
    step_idx: int,
    cos_zenith: torch.Tensor,
    solar_constant: float = 551.58,
    co2_ppmv: float = 400.0,
    n_dyn_substeps: int = 2,
    rad_stride: int = 1,
    cached_rad_cache: dict[str, torch.Tensor] | None = None,
    rad_scheme: str = "four_band",
    microphysics_scheme: str = "one_moment",
    fixed_sst_k: float | None = None,
    compute_max_w: bool = True,
    re_ice_um: float = 44.0,
    cloud_sw_inhomog: float = 0.72,
) -> RCEDiagnostics:
    """Advance coupled 3D CRM + Radiation + Surface + Two-Leaf Biosphere by `dt_crm` [s].

    Follows RCEMIP (`Wing et al., 2018`: `S_0 = 551.58 W m^-2`, `cos_zenith = cos(42.05 deg) = 0.7426`
    for insolation `409.6 W m^-2` over ocean or diurnal/constant forcing over land).
    """
    nz, n_col, ny, nx = crm.rho_d.shape
    m_sub = n_col * ny * nx
    is_subgrid_sfc = sfc.surf_type.numel() == m_sub and m_sub != n_col

    def _expand_col(t: torch.Tensor) -> torch.Tensor:
        return t.view(n_col, 1, 1).expand(n_col, ny, nx).reshape(m_sub)

    def _mean_sub(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(n_col, ny * nx).mean(dim=-1)

    # 1. Subcolumn thermodynamic & centered lowest-layer wind profiles [Nz, m_sub]
    rho_sub = crm.rho_d.reshape(nz, m_sub)
    thm_sub = crm.theta_m.reshape(nz, m_sub)
    qv_sub = crm.q_v.reshape(nz, m_sub)
    qc_sub = crm.q_c.reshape(nz, m_sub)
    qi_sub = crm.q_i.reshape(nz, m_sub)
    u0_sub = (0.5 * (crm.u[0] + torch.roll(crm.u[0], 1, dims=-1))).reshape(m_sub)
    v0_sub = (0.5 * (crm.v[0] + torch.roll(crm.v[0], 1, dims=-2))).reshape(m_sub)

    pres_sub, _, temp_sub = diagnose_pressure_temperature(rho_sub, thm_sub, qv_sub)
    dz_0 = (vgrid.zeta_c[0] - vgrid.zeta_w[0]).to(dtype=rho_sub.dtype)
    pres_sfc_sub = pres_sub[0] + C.GRAVITY * rho_sub[0] * (1.0 + qv_sub[0]) * dz_0
    mu0_sub = _expand_col(cos_zenith)
    mu0_sfc = mu0_sub if is_subgrid_sfc else cos_zenith
    pres_sfc_in = pres_sfc_sub if is_subgrid_sfc else _mean_sub(pres_sfc_sub)
    temp1_in = temp_sub[0] if is_subgrid_sfc else _mean_sub(temp_sub[0])
    qv1_in = qv_sub[0] if is_subgrid_sfc else _mean_sub(qv_sub[0])
    pres1_in = pres_sub[0] if is_subgrid_sfc else _mean_sub(pres_sub[0])
    u1_in = u0_sub if is_subgrid_sfc else _mean_sub(u0_sub)
    v1_in = v0_sub if is_subgrid_sfc else _mean_sub(v0_sub)
    z_ref_rel = torch.clamp(vgrid.zeta_c[0] - sfc.bio.h_canopy.reshape(-1) * 0.65, min=5.0)

    if fixed_sst_k is not None:
        sfc.t_ocean_ml.fill_(float(fixed_sst_k))
        sfc.m_seaice.zero_()

    # 2. Subcolumn surface albedos & ICA radiative transfer across all [Nz, m_sub]
    alb_vd, alb_vf, alb_nd, alb_nf, _, lai_exp, _, _ = compute_surface_albedos(
        sfc, mu0_sfc.reshape(sfc.surf_type.shape)
    )
    need_rad = (cached_rad_cache is None) or (step_idx % max(rad_stride, 1) == 0)
    if need_rad:
        t_rad_raw = torch.where(sfc.surf_type == 0, sfc.t_ocean_ml, sfc.t_canopy).reshape(-1)
        t_rad_in = t_rad_raw if is_subgrid_sfc else _expand_col(t_rad_raw)
        alb_vd_sub = alb_vd.reshape(-1) if is_subgrid_sfc else _expand_col(alb_vd)
        alb_vf_sub = alb_vf.reshape(-1) if is_subgrid_sfc else _expand_col(alb_vf)
        alb_nd_sub = alb_nd.reshape(-1) if is_subgrid_sfc else _expand_col(alb_nd)
        alb_nf_sub = alb_nf.reshape(-1) if is_subgrid_sfc else _expand_col(alb_nf)

        pres_w = torch.empty((nz + 1, m_sub), device=rho_sub.device, dtype=rho_sub.dtype)
        pres_w[0] = pres_sfc_sub
        pres_w[1:-1] = torch.sqrt(torch.clamp(pres_sub[:-1] * pres_sub[1:], min=1.0e-6))
        pres_w[-1] = torch.clamp(0.5 * pres_sub[-1], min=1.0e-3)

        temp_w = torch.empty((nz + 1, m_sub), device=rho_sub.device, dtype=rho_sub.dtype)
        temp_w[0] = temp_sub[0]
        temp_w[1:-1] = 0.5 * (temp_sub[:-1] + temp_sub[1:])
        temp_w[-1] = temp_sub[-1]

        s_toa = torch.full_like(mu0_sub, solar_constant)
        rkey = str(rad_scheme).strip().lower()
        if rkey == "four_band":
            rad = compute_four_band_radiation(
                pres_c=pres_sub,
                pres_w=pres_w,
                temp_c=temp_sub,
                temp_w=temp_w,
                dz_c=vgrid.dzeta_c.view(nz, 1).expand(nz, m_sub),
                rho_d_c=rho_sub,
                qv_c=qv_sub,
                qc_c=qc_sub,
                qi_c=qi_sub,
                t_sfc=t_rad_in,
                albedo_vis=alb_vd_sub,
                albedo_nir=alb_nd_sub,
                mu0=mu0_sub,
                s_toa=s_toa,
                co2_ppmv=co2_ppmv,
                albedo_vis_dif=alb_vf_sub,
                albedo_nir_dif=alb_nf_sub,
            )
        else:
            from aoba.microphysics import diagnose_cloud_effective_radii
            from aoba.ozone_forcing import resolve_ozone_provider
            from aoba.surface import EMISSIVITY_OCEAN

            re_l_3d, re_i_3d = diagnose_cloud_effective_radii(
                rho_sub,
                qc_sub,
                qi_sub,
                crm.n_c.reshape(nz, m_sub) if crm.n_c is not None else None,
                crm.n_i.reshape(nz, m_sub) if crm.n_i is not None else None,
                re_liq_fallback=10.8,
                re_ice_fallback=float(re_ice_um),
            )
            if crm.q_s is not None:
                qi_pos = torch.clamp(qi_sub, min=0.0)
                qs_pos = float(C.RAD_SNOW_OPT_FRAC) * torch.clamp(crm.q_s.reshape(nz, m_sub), min=0.0)
                re_snow = max(float(C.RAD_RE_SNOW_UM), 10.0)
                qi_rad = qi_pos + qs_pos
                inv_re = (qi_pos / torch.clamp(re_i_3d, min=10.0) + qs_pos / re_snow) / torch.clamp(qi_rad, min=1.0e-12)
                rei_rad = torch.where(
                    qi_rad > 1.0e-9,
                    torch.clamp(1.0 / torch.clamp(inv_re, min=1.0 / re_snow), min=10.0, max=re_snow),
                    re_i_3d,
                )
            else:
                qi_rad = qi_sub
                rei_rad = re_i_3d

            _chi0 = min(max(float(cloud_sw_inhomog), 0.1), 1.0)
            chi_sw = min(0.96, _chi0 + (1.0 - _chi0) * math.exp(-max(float(crm.dx) * 1.0e-3, 0.05) / 0.50))
            o3_prov = cached_rad_cache.get("_o3_prov") if cached_rad_cache is not None else None
            if o3_prov is None:
                o3_prov = resolve_ozone_provider("rcemip")
                if cached_rad_cache is not None:
                    cached_rad_cache["_o3_prov"] = o3_prov  # type: ignore[assignment]
            o3_vmr = o3_prov.compute_vmr(pres_sub)
            dz_rad = vgrid.dzeta_c.view(nz, 1).expand(nz, m_sub)
            if rkey == "rrtmgp":
                from aoba.radiation_rrtmgp import compute_rrtmgp_radiation

                rad = compute_rrtmgp_radiation(
                    pres_c=pres_sub, pres_w=pres_w, temp_c=temp_sub, temp_w=temp_w,
                    dz_c=dz_rad, rho_d_c=rho_sub, qv_c=qv_sub, qc_c=qc_sub, qi_c=qi_rad,
                    t_sfc=t_rad_in, albedo_vis=alb_vd_sub, albedo_nir=alb_nd_sub,
                    mu0=mu0_sub, s_toa=s_toa, co2_ppmv=co2_ppmv, emiss_sfc=EMISSIVITY_OCEAN,
                    re_liq_um=re_l_3d, re_ice_um=rei_rad, cloud_sw_inhomog=chi_sw,
                    albedo_vis_dif=alb_vf_sub, albedo_nir_dif=alb_nf_sub,
                    o3_vmr_c=o3_vmr, o3_lw_coupling=True,
                )
            elif rkey == "ckd_hd":
                from aoba.radiation_hd import compute_ckd_hd_radiation

                rad = compute_ckd_hd_radiation(
                    pres_c=pres_sub, pres_w=pres_w, temp_c=temp_sub, temp_w=temp_w,
                    dz_c=dz_rad, rho_d_c=rho_sub, qv_c=qv_sub, qc_c=qc_sub, qi_c=qi_rad,
                    t_sfc=t_rad_in, albedo_vis=alb_vd_sub, albedo_nir=alb_nd_sub,
                    mu0=mu0_sub, s_toa=s_toa, co2_ppmv=co2_ppmv, emiss_sfc=EMISSIVITY_OCEAN,
                    re_liq_um=re_l_3d, re_ice_um=rei_rad, cloud_sw_inhomog=chi_sw,
                    albedo_vis_dif=alb_vf_sub, albedo_nir_dif=alb_nf_sub,
                    o3_vmr_c=o3_vmr, o3_lw_coupling=True,
                )
            else:
                from aoba.radiation_ckd import compute_ckd_radiation

                rad = compute_ckd_radiation(
                    pres_c=pres_sub, pres_w=pres_w, temp_c=temp_sub, temp_w=temp_w,
                    dz_c=dz_rad, rho_d_c=rho_sub, qv_c=qv_sub, qc_c=qc_sub, qi_c=qi_rad,
                    t_sfc=t_rad_in, albedo_vis=alb_vd_sub, albedo_nir=alb_nd_sub,
                    mu0=mu0_sub, s_toa=s_toa, co2_ppmv=co2_ppmv, emiss_sfc=EMISSIVITY_OCEAN,
                    re_liq_um=re_l_3d, re_ice_um=rei_rad, cloud_sw_inhomog=chi_sw,
                    albedo_vis_dif=alb_vf_sub, albedo_nir_dif=alb_nf_sub,
                    o3_vmr_c=o3_vmr, o3_lw_coupling=True,
                )
        dt_rad = rad.q_rad_net.reshape(nz, n_col, ny, nx)
        sw1_dir_sub, sw1_dif_sub = rad.sfc_sw1_dir_dn, rad.sfc_sw1_dif_dn
        sw2_dir_sub, sw2_dif_sub = rad.sfc_sw2_dir_dn, rad.sfc_sw2_dif_dn
        lw_dn_sub = rad.lw_flux_dn[0]
        olr_sub, asr_sub = rad.toa_olr, rad.toa_asr
        if cached_rad_cache is not None:
            cached_rad_cache["dt_rad"] = dt_rad
            cached_rad_cache["sw1_dir"] = sw1_dir_sub
            cached_rad_cache["sw1_dif"] = sw1_dif_sub
            cached_rad_cache["sw2_dir"] = sw2_dir_sub
            cached_rad_cache["sw2_dif"] = sw2_dif_sub
            cached_rad_cache["lw_dn"] = lw_dn_sub
            cached_rad_cache["olr"] = olr_sub
            cached_rad_cache["asr"] = asr_sub
    else:
        dt_rad = cached_rad_cache["dt_rad"]
        sw1_dir_sub, sw1_dif_sub = cached_rad_cache["sw1_dir"], cached_rad_cache["sw1_dif"]
        sw2_dir_sub, sw2_dif_sub = cached_rad_cache["sw2_dir"], cached_rad_cache["sw2_dif"]
        lw_dn_sub = cached_rad_cache["lw_dn"]
        olr_sub, asr_sub = cached_rad_cache["olr"], cached_rad_cache["asr"]

    sw1_dir = sw1_dir_sub if is_subgrid_sfc else _mean_sub(sw1_dir_sub)
    sw1_dif = sw1_dif_sub if is_subgrid_sfc else _mean_sub(sw1_dif_sub)
    sw2_dir = sw2_dir_sub if is_subgrid_sfc else _mean_sub(sw2_dir_sub)
    sw2_dif = sw2_dif_sub if is_subgrid_sfc else _mean_sub(sw2_dif_sub)
    lw_dn = lw_dn_sub if is_subgrid_sfc else _mean_sub(lw_dn_sub)
    olr = _mean_sub(olr_sub)
    asr = _mean_sub(asr_sub)

    rain_prev = cached_rad_cache.get("rain", torch.zeros_like(pres_sfc_in)) if cached_rad_cache is not None else torch.zeros_like(pres_sfc_in)
    snow_prev = cached_rad_cache.get("snow", torch.zeros_like(pres_sfc_in)) if cached_rad_cache is not None else torch.zeros_like(pres_sfc_in)

    # 3. Surface energy/water balance & Two-Leaf gas exchange (subgrid MAML or host mean)
    sfc_diag = step_surface(
        sfc=sfc,
        u_1=u1_in,
        v_1=v1_in,
        temp_1=temp1_in,
        qv_1=qv1_in,
        pres_1=pres1_in,
        pres_sfc=pres_sfc_in,
        z_ref_rel=z_ref_rel,
        sw1_dir_down=sw1_dir,
        sw1_dif_down=sw1_dif,
        sw2_dir_down=sw2_dir,
        sw2_dif_down=sw2_dif,
        lw_down=lw_dn,
        precip_rain=rain_prev,
        precip_snow=snow_prev,
        mu0=mu0_sfc,
        co2_ppmv=co2_ppmv,
        dt=dt_crm,
    )

    if fixed_sst_k is not None:
        sfc.t_ocean_ml.fill_(float(fixed_sst_k))
        sfc.m_seaice.zero_()

    is_ocean_sub = cached_rad_cache.get("_is_ocn_sub") if cached_rad_cache is not None else None
    if is_ocean_sub is None:
        st_flat = sfc.surf_type.reshape(-1) == 0
        is_ocean_sub = (
            st_flat.reshape(n_col, ny, nx)
            if is_subgrid_sfc
            else st_flat.view(n_col, 1, 1).expand(n_col, ny, nx)
        )
        if cached_rad_cache is not None:
            cached_rad_cache["_is_ocn_sub"] = is_ocean_sub

    # 4. 3D CRM Dynamics + Zalesak FCT + MYNN 2.5 + Microphysics
    sp_out = step_crm_physics_and_dynamics(
        crm=crm,
        vgrid=vgrid,
        dt_crm=dt_crm,
        n_dyn_substeps=n_dyn_substeps,
        sfc_fluxes=sfc_diag,
        rad_heating_k_s=dt_rad,
        microphysics_scheme=microphysics_scheme,
        is_ocean_sub=is_ocean_sub,
        u_sfc_sub=torch.hypot(u0_sub, v0_sub).reshape(n_col, ny, nx),
    )
    rain_next_in = sp_out.precip_rain_sub.reshape(m_sub) if (is_subgrid_sfc and sp_out.precip_rain_sub is not None) else sp_out.precip_rain
    snow_next_in = sp_out.precip_snow_sub.reshape(m_sub) if (is_subgrid_sfc and sp_out.precip_snow_sub is not None) else sp_out.precip_snow
    if cached_rad_cache is not None:
        cached_rad_cache["rain"] = rain_next_in
        cached_rad_cache["snow"] = snow_next_in

    # 5. Daily EEO acclimation & LAI update once per simulated solar day
    if fixed_sst_k is None:
        steps_per_day = max(int(round(C.SECONDS_PER_DAY / dt_crm)), 1)
        has_veg_rce = cached_rad_cache.get("_has_veg_bool") if cached_rad_cache is not None else None
        if has_veg_rce is None:
            has_veg_rce = bool((sfc.surf_type == 1).any().item())
            if cached_rad_cache is not None:
                cached_rad_cache["_has_veg_bool"] = has_veg_rce  # type: ignore[assignment]
        if (step_idx + 1) % steps_per_day == 0 and has_veg_rce:
            is_veg = sfc.surf_type == 1
            es_1 = 611.2 * torch.exp(17.67 * (temp1_in - C.T_FREEZE) / torch.clamp(temp1_in - 29.65, min=10.0))
            e_1 = qv1_in * pres1_in / (C.EPS_WATER + (1.0 - C.EPS_WATER) * qv1_in)
            vpd_1 = torch.clamp(es_1 - e_1, min=50.0)
            update_daily_acclimation_smith(
                bio=sfc.bio,
                midday_vis_beam=sw1_dir,
                midday_vis_diff=sw1_dif,
                midday_mu0=torch.clamp(mu0_sfc, min=0.1),
                midday_temp=temp1_in + 1.5,
                midday_vpd=vpd_1,
                night_temp=temp1_in - 3.0,
                pres_sfc=pres_sfc_in,
                co2_ppmv=co2_ppmv,
                lai_exposed=lai_exp,
                is_vegetated_land=is_veg,
            )
            precip_mm_day = (rain_next_in + snow_next_in) * C.SECONDS_PER_DAY
            pet_mm_day = torch.clamp((sw1_dir + sw1_dif + sw2_dir + sw2_dif) * C.SECONDS_PER_DAY / C.L_V0, min=0.1)
            ppfd_mol_day = (4.57 * sw1_dir + 4.24 * sw1_dif) * 1.0e-6 * C.SECONDS_PER_DAY
            ws_beta = compute_optimal_soil_water_beta(sfc.w_root, sfc.bio)
            update_daily_lai_root_height(
                bio=sfc.bio,
                daily_precip_mm=precip_mm_day,
                daily_pet_mm=pet_mm_day,
                daily_ppfd_mol_m2=ppfd_mol_day,
                daily_temp_k=temp1_in,
                daily_vpd_pa=vpd_1,
                pres_sfc=pres_sfc_in,
                co2_ppmv=co2_ppmv,
                water_stress_beta=ws_beta,
                is_vegetated_land=is_veg,
            )

    shf_out = _mean_sub(sfc_diag.shf) if is_subgrid_sfc else sfc_diag.shf
    lhf_out = _mean_sub(sfc_diag.lhf) if is_subgrid_sfc else sfc_diag.lhf
    gpp_out = _mean_sub(sfc_diag.gpp) if is_subgrid_sfc else sfc_diag.gpp

    return RCEDiagnostics(
        olr=olr,
        asr=asr,
        precip_tot=sp_out.precip_rain + sp_out.precip_snow,
        shf=shf_out,
        lhf=lhf_out,
        gpp=gpp_out,
        max_w=float(crm.w.abs().max().item()) if compute_max_w else 0.0,
    )
