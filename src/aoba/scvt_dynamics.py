"""Global SCVT Voronoi C-Grid + Charney-Phillips Nonhydrostatic RK3-HEVI Dynamical Core.

Solves the fully compressible flux-form moist nonhydrostatic Euler equations on the global
icosahedral SCVT orthogonal C-grid with Klemp (2011) terrain-following coordinates, exact
energy-conserving TRiSK rotational/Coriolis operators, Zalesak positive-definite Voronoi FCT
tracer transport, and Held & Suarez (1994) benchmark forcing.

References
----------
- Ringler, Thuburn, Klemp, & Skamarock (2010, J. Comput. Phys., 229, 3065-3090, Eqs. 17-26):
  Vector-invariant kinetic energy, dual-triangle vorticity, and energy-conserving nonlinear
  TRiSK Coriolis/vorticity flux on arbitrary spherical Voronoi C-grids.
- Skamarock, Klemp, Duda, Fowler, Park, & Ringler (2012, Mon. Wea. Rev., 140, 3090-3105):
  MPAS-Atmosphere nonhydrostatic RK3-HEVI formulation in `(rho_d, Theta_m)` variables with
  divergence damping and 4th-order horizontal hyperdiffusion.
- Gassmann (2013, Q. J. R. Meteorol. Soc., 139, 152-175):
  ICON-IAP moist nonhydrostatic Voronoi C-grid energetics and condensate loading.
- Klemp (2011, Mon. Wea. Rev., 139, 2163-2177):
  Smoothed terrain-following (STF) vertical coordinate and horizontal pressure-gradient metric.
- Held & Suarez (1994, Bull. Amer. Meteor. Soc., 75, 1825-1830, Eqs. 1-4):
  Dry global dynamical-core benchmark Newtonian relaxation and boundary-layer Rayleigh drag.

AOBA Formulation Reference: Sec. 8.1-8.2, Eqs. (8.1)-(8.7) (Unified Compressible Euler, SCVT RK3-HEVI & Batched Zalesak FCT).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_crm_metal,
    can_use_elem_metal,
    dispatch_scvt_biharmonic_visc_metal,
    dispatch_scvt_div_metal,
    dispatch_scvt_fast_acoustic_metal,
    dispatch_scvt_fct_advect_metal,
    dispatch_scvt_post_rho_thm_metal,
    dispatch_scvt_pre_m_thm_qload_metal,
    dispatch_scvt_rk3_prep_metal,
    dispatch_scvt_scalar_lap_metal,
    dispatch_scvt_storm_smag_metal,
    dispatch_scvt_trisk_rot_metal,
    dispatch_scvt_vec_lap_metal,
    dispatch_scvt_vorticity_metal,
    get_scvt_ws3_vertical_momentum,
    solve_tridiagonal_batched,
)
from aoba.runtime import can_use_cuda_graph, get_obj_cuda_graph_uid, maybe_cuda_compile, run_cuda_graph_cached
from aoba.scvt_mesh import SCVTMesh, project_cell_vectors_to_edges, reconstruct_cell_winds
from aoba.thermodynamics import diagnose_pressure_temperature, qsat_mixed, rcemip_analytic_sounding
from aoba.vertical_grid import VerticalGrid, compute_stf_heights


@dataclass
class GlobalAtmosState:
    """Prognostic 3D atmospheric state on the global SCVT Voronoi mesh (`c`, `a`, or `ac`)."""

    rho_d: torch.Tensor      # Dry air density [Nz, N_cells] [kg m^-3]
    u_edge: torch.Tensor     # Normal horizontal velocity at Voronoi edges [Nz, N_edges] [m s^-1]
    w: torch.Tensor          # Physical vertical velocity at interfaces [Nz+1, N_cells] [m s^-1]
    theta_m: torch.Tensor    # Modified moist potential temperature [Nz, N_cells] [K]
    q_n: torch.Tensor        # Non-precipitating water [Nz, N_cells] [kg kg^-1]
    q_p: torch.Tensor        # Precipitating water [Nz, N_cells] [kg kg^-1]
    q_v: torch.Tensor        # Diagnosed water vapor [Nz, N_cells] [kg kg^-1]
    q_c: torch.Tensor        # Diagnosed cloud liquid [Nz, N_cells] [kg kg^-1]
    q_i: torch.Tensor        # Diagnosed cloud ice [Nz, N_cells] [kg kg^-1]
    z_w: torch.Tensor        # Physical interface heights [Nz+1, N_cells] [m]
    z_c: torch.Tensor        # Physical layer-center heights [Nz, N_cells] [m]
    dz_c: torch.Tensor       # Physical layer thicknesses [Nz, N_cells] [m]
    q_dust: torch.Tensor | None = None         # Total mineral dust (fine + coarse) [Nz, N_cells] [kg kg^-1]
    q_dust_fine: torch.Tensor | None = None    # Fine mineral dust (0.1-2.5 um) [Nz, N_cells] [kg kg^-1]
    q_dust_coarse: torch.Tensor | None = None  # Coarse mineral dust (2.5-10 um) [Nz, N_cells] [kg kg^-1]
    grid_mode: str = "c"                       # Horizontal velocity staggering: "c" (C-grid, default), "a" (A-grid), or "ac" (A-C grid)
    u_xyz: torch.Tensor | None = None          # 3D Cartesian tangent cell velocity [3, Nz, N_cells] [m s^-1] ("a" / "ac")
    ac_diff_rms_t: torch.Tensor | None = None  # Latest A-C velocity difference RMS [m s^-1] (0-D tensor in "ac" mode)


# ---------------------------------------------------------------------------
# 1. Discrete Hydrostatic Global Initialization Over Arbitrary Earth2014 Terrain
# ---------------------------------------------------------------------------
def init_global_hydrostatic_atmosphere(
    mesh: SCVTMesh,
    vgrid: VerticalGrid,
    t_eq_sfc: float = 300.0,
    dt_pole: float = 35.0,
    p_sl: float = 101325.0,
    moist: bool = True,
    baroclinic_pert: bool = True,
    grid_mode: str = "c",
) -> GlobalAtmosState:
    """Initialize a discretely hydrostatic global atmosphere over `mesh.z_topo_smooth`.

    Integrates hydrostatic pressure upward from terrain `z_w[0] = z_topo_smooth` in `float64`
    so `(p[k] - p[k-1]) / dz_w[k] + 0.5 * (rho_tot[k] + rho_tot[k-1]) * g == 0` holds in every
    column before casting to target `dtype`/`device`.
    """
    dev = mesh.lat_cell.device
    dtype = mesh.lat_cell.dtype
    nz = vgrid.nz
    n_cells = mesh.n_cells
    n_edges = mesh.n_edges

    z_w, z_c, dz_c = compute_stf_heights(vgrid, mesh.z_topo_smooth)

    zc64 = z_c.cpu().to(torch.float64)
    zw64 = z_w.cpu().to(torch.float64)
    lat64 = mesh.lat_cell.cpu().to(torch.float64)
    lon64 = mesh.lon_cell.cpu().to(torch.float64)

    # Smooth meridional surface temperature & moisture profile
    sin2_lat = torch.sin(lat64) ** 2
    t_sl = t_eq_sfc - dt_pole * sin2_lat  # [N_cells] at z = 0
    lapse = 0.0065
    t_strat = 208.0

    temp64 = torch.maximum(
        t_sl.unsqueeze(0) - lapse * zc64,
        torch.full_like(zc64, t_strat),
    )
    # U.S. Standard Atmosphere (1976) stratospheric inversion & mesospheric lapse above 20 km
    # Keeps z <= 20 km identical while giving realistic static stability N^2 & stratopause (~262 K) up to 48-80 km
    strat_dt = torch.where(
        zc64 <= 20000.0,
        torch.zeros_like(zc64),
        torch.where(
            zc64 <= 32000.0,
            0.0010 * (zc64 - 20000.0),
            torch.where(
                zc64 <= 47000.0,
                12.0 + 0.0028 * (zc64 - 32000.0),
                torch.where(
                    zc64 <= 51000.0,
                    torch.full_like(zc64, 54.0),
                    torch.clamp(54.0 - 0.0024 * (zc64 - 51000.0), min=-28.0),
                ),
            ),
        ),
    )
    temp64 = temp64 + strat_dt
    if baroclinic_pert:
        # Small localized synoptic temperature wave in midlatitudes to seed baroclinic eddies
        wave = 1.0 * torch.sin(3.0 * lon64) * (torch.sin(2.0 * lat64) ** 2)
        env_z = torch.exp(-((zc64 - 4000.0) / 3500.0) ** 2)
        temp64 = temp64 + env_z * wave.unsqueeze(0)

    # Exact barometric surface pressure for piecewise-linear lapse rate
    p_sfc64 = p_sl * torch.pow(torch.clamp(1.0 - lapse * zw64[0] / t_sl, min=0.2), C.GRAVITY / (C.R_D * lapse))

    if moist:
        # Sub-saturated mixed-phase relative humidity profile (65% at surface -> 15% aloft; zero startup ice flash!)
        p_approx = p_sl * torch.pow(torch.clamp(1.0 - lapse * zc64 / t_sl.unsqueeze(0), min=0.05), C.GRAVITY / (C.R_D * lapse))
        rh_prof = 0.65 * torch.exp(-((zc64 - zw64[0:1]) / 4500.0) ** 1.5)
        qv64 = torch.clamp(rh_prof * qsat_mixed(temp64, p_approx)[0], min=1.0e-7)
    else:
        qv64 = torch.zeros_like(zc64)

    p64 = torch.empty_like(zc64)
    rho64 = torch.empty_like(zc64)

    dz0 = zc64[0] - zw64[0]
    tv0 = temp64[0] * (1.0 + C.RV_OVER_RD * qv64[0]) / (1.0 + qv64[0])
    p64[0] = p_sfc64 * torch.exp(-C.GRAVITY * dz0 / (C.R_D * tv0))
    rho64[0] = p64[0] / (C.R_D * temp64[0] * (1.0 + C.RV_OVER_RD * qv64[0]))

    for k in range(1, nz):
        dz_wk = zc64[k] - zc64[k - 1]
        rtot_below = rho64[k - 1] * (1.0 + qv64[k - 1])
        fac_k = (1.0 + qv64[k]) / (C.R_D * temp64[k] * (1.0 + C.RV_OVER_RD * qv64[k]))
        p_lin = (p64[k - 1] - 0.5 * dz_wk * C.GRAVITY * rtot_below) / (1.0 + 0.5 * dz_wk * C.GRAVITY * fac_k)
        tv_mid = 0.5 * (
            temp64[k - 1] * (1.0 + C.RV_OVER_RD * qv64[k - 1]) / (1.0 + qv64[k - 1])
            + temp64[k] * (1.0 + C.RV_OVER_RD * qv64[k]) / (1.0 + qv64[k])
        )
        p_exp = p64[k - 1] * torch.exp(-C.GRAVITY * dz_wk / (C.R_D * tv_mid))
        p64[k] = torch.where(p_lin > 0.05 * p64[k - 1], p_lin, p_exp)
        rho64[k] = p64[k] / (C.R_D * temp64[k] * (1.0 + C.RV_OVER_RD * qv64[k]))

    if abs(p_sl - 101325.0) < 500.0 and float(zw64[0].abs().max()) > 1.0:
        # Trenberth & Smith (2005, J. Climate, 18, 864-875) global-mean dry-air surface pressure = 983.05 hPa
        area64 = mesh.area_cell.cpu().to(torch.float64)
        dzc64 = dz_c.cpu().to(torch.float64)
        pd_mean = float(C.GRAVITY * ((rho64 * dzc64).sum(dim=0) * area64).sum() / area64.sum())
        if pd_mean > 1.0e4:
            alpha_dm = 98305.0 / pd_mean
            rho64 = rho64 * alpha_dm
            p64 = p64 * alpha_dm

    thm64 = (C.P_REF / (C.R_D * rho64)) * torch.pow(p64 / C.P_REF, 1.0 / C.GAMMA_D)

    rho_d = rho64.to(device=dev, dtype=dtype)
    theta_m = thm64.to(device=dev, dtype=dtype)
    qv = qv64.to(device=dev, dtype=dtype)

    from aoba.scvt_ac_grid import normalize_atmos_grid_mode

    eff_mode = normalize_atmos_grid_mode(grid_mode)
    u_xyz = (
        torch.zeros((3, nz, n_cells), device=dev, dtype=dtype)
        if eff_mode in ("a", "ac")
        else None
    )
    return GlobalAtmosState(
        rho_d=rho_d,
        u_edge=torch.zeros((nz, n_edges), device=dev, dtype=dtype),
        w=torch.zeros((nz + 1, n_cells), device=dev, dtype=dtype),
        theta_m=theta_m,
        q_n=qv.clone(),
        q_p=torch.zeros_like(qv),
        q_v=qv,
        q_c=torch.zeros_like(qv),
        q_i=torch.zeros_like(qv),
        z_w=z_w,
        z_c=z_c,
        dz_c=dz_c,
        grid_mode=eff_mode,
        u_xyz=u_xyz,
    )


# ---------------------------------------------------------------------------
# 2. Horizontal Discrete Calculus Operators on SCVT Voronoi C-Grid
# ---------------------------------------------------------------------------
def _can_use_scvt_metal(x: torch.Tensor) -> bool:
    """Return True for 1D `[N]` or 2D `[Nz<=64, N]` float32 GPU (Metal/CUDA) tensors."""
    if x.device.type not in ("mps", "cuda") or x.dtype != torch.float32 or x.requires_grad:
        return False
    if x.ndim == 1:
        return can_use_elem_metal(x)
    return x.ndim == 2 and can_use_crm_metal(x)


def compute_scvt_divergence(
    mesh: SCVTMesh,
    flux_edge: torch.Tensor,
) -> torch.Tensor:
    """Discrete Gauss divergence `(1 / A_i) * sum_{e in cell i} s_{i,e} * l_e * flux_edge[..., e]`.

    Satisfies exact spherical integral conservation: `sum_i A_i * div_i == 0`.
    """
    if _can_use_scvt_metal(flux_edge):
        if flux_edge.ndim == 1:
            return dispatch_scvt_div_metal(mesh, flux_edge.unsqueeze(0)).squeeze(0)
        return dispatch_scvt_div_metal(mesh, flux_edge)
    le_flux = flux_edge * mesh.dv_edge  # [..., n_edges]
    gathered = le_flux[..., mesh.edges_on_cell]  # [..., n_cells, 6]
    return (gathered * mesh.edge_sign_on_cell).sum(dim=-1) / mesh.area_cell


def compute_scvt_vorticity(
    mesh: SCVTMesh,
    u_edge: torch.Tensor,
) -> torch.Tensor:
    """Discrete Stokes curl `(1 / A_v) * sum_{e in vert v} s_{v,e} * dc_e * u_edge[..., e]`."""
    if _can_use_scvt_metal(u_edge):
        if u_edge.ndim == 1:
            return dispatch_scvt_vorticity_metal(mesh, u_edge.unsqueeze(0)).squeeze(0)
        return dispatch_scvt_vorticity_metal(mesh, u_edge)
    dc_u = u_edge * mesh.dc_edge  # [..., n_edges]
    ev = mesh.edges_on_vert       # [n_verts, 3]
    return (dc_u[..., ev] * mesh.edge_sign_on_vert).sum(dim=-1) / mesh.area_vert


def compute_vector_laplacian_edge(
    mesh: SCVTMesh,
    u_edge: torch.Tensor,
    *,
    return_div: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute vector Laplacian `grad(div u) - curl(zeta)` and pure grad-div on edges `[..., n_edges]`."""
    if _can_use_scvt_metal(u_edge):
        if u_edge.ndim == 1:
            res = dispatch_scvt_vec_lap_metal(mesh, u_edge.unsqueeze(0), return_div=return_div)
            return tuple(t.squeeze(0) for t in res)
        return dispatch_scvt_vec_lap_metal(mesh, u_edge, return_div=return_div)
    div_c = compute_scvt_divergence(mesh, u_edge)      # [..., n_cells]
    zeta_v = compute_scvt_vorticity(mesh, u_edge)      # [..., n_verts]

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    grad_div = (div_c[..., c1] - div_c[..., c0]) / mesh.dc_edge

    # Along edge e, tangential vector t_e goes v0 -> v1, with n_e x t_e = +r_e:
    # vector identity del^2 u = grad(div u) - r x grad(zeta) => n_e . (r x grad(zeta)) = -t_e . grad(zeta)!
    #Wait: n_e . (-r x grad(zeta)) = +(n_e x r) . grad(zeta) = -t_e . grad(zeta) = -(zeta[v1] - zeta[v0]) / dv_edge!
    v0 = mesh.verts_on_edge[:, 0]
    v1 = mesh.verts_on_edge[:, 1]
    rot_curl = -(zeta_v[..., v1] - zeta_v[..., v0]) / torch.clamp(mesh.dv_edge, min=100.0)

    if return_div:
        return grad_div + rot_curl, grad_div, div_c
    return grad_div + rot_curl, grad_div


def compute_scalar_laplacian_cell(
    mesh: SCVTMesh,
    phi_cell: torch.Tensor,
) -> torch.Tensor:
    """Compute conservative cell-centered scalar Laplacian `div(grad(phi))` `[..., n_cells]`."""
    if _can_use_scvt_metal(phi_cell):
        if phi_cell.ndim == 1:
            return dispatch_scvt_scalar_lap_metal(mesh, phi_cell.unsqueeze(0)).squeeze(0)
        return dispatch_scvt_scalar_lap_metal(mesh, phi_cell)
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    grad_e = (phi_cell[..., c1] - phi_cell[..., c0]) / mesh.dc_edge
    return compute_scvt_divergence(mesh, grad_e)


def resolve_c_div_coeff(dx2: float, inv_dt: float, nu_div_floor: float = 0.0) -> float:
    """Compute horizontal divergence damping coefficient `c_div` [s^-1] with optional physical floor.

    Note: `visc_div_c` is evaluated at stage-0 velocity and held fixed across RK3 stages.
    Discrete divergence-damping eigenvalues are larger on spherical pentagons (`lam2 ≈ 4.71`,
    `lam4 ≈ 23.60`) than hexagons (`lam2 ≈ 3.45`, `lam4 ≈ 12.69`), so keeping the stage-0 frozen
    cap at `0.015 * inv_dt` (paired with `c4_div <= 0.0028 * inv_dt`) keeps pentagon frozen
    damping `<= 0.137` and prevents `2*dt_dyn` acoustic/divergence flipping across all `glevel`s.
    """
    c_div = 0.002 * inv_dt
    if nu_div_floor > 0.0:
        c_div = min(0.015 * inv_dt, max(c_div, float(nu_div_floor) / max(dx2, 1.0)))
    return c_div


def apply_scvt_storm_smagorinsky(
    state: GlobalAtmosState,
    mesh: SCVTMesh,
    dt: float,
    cs_scalar: float = 0.25,
    cs_div: float = 0.35,
    extra_scalars: list[torch.Tensor] | None = None,
    sp_div_len_m: float = 0.0,
    sp_qv_len_m: float = 0.0,
    sp_th_len_m: float = 0.0,
    cs_qn_override: float | None = None,
    cs_th_override: float | None = None,
    in_place_state: bool = False,
    scalars_only: bool = False,
) -> list[torch.Tensor] | None:
    """Apply threshold-free, convergence-only, strictly monotone 2D Smagorinsky eddy mixing on SCVT host fields.

    Activates purely on horizontally converging storm columns `conv_e = max(-div_c[c0], -div_c[c1], 0)`
    (AOBA Formulation Eq. 8.5; Smagorinsky, 1963; Skamarock et al., 2012, Sec. 3d; Zängl et al., 2015, Sec. 2.5),
    leaving upper-tropospheric divergent anvils (`div_c >= 0`) and rotational flow completely undamped (`K_h == 0`)
    while damping grid-scale moist-convective inflow, moisture, enthalpy, and vertical velocity without
    any non-monotone biharmonic Gibbs ringing or resolution-dependent cutoff threshold.
    When `sp_div_len_m > 0` (Superparameterized GCM host), enforces the scale-aware gravity-wave divergent
    inflow damping length (`ell_div = sp_div_len_m`) strictly on the divergent momentum mode (`cs_div`) with
    automatic monotone sub-stepping across fine host meshes, while keeping scalar/thermodynamic mixing
    (`cs_scalar`) at the native mesh spacing so clouds and fronts remain crisp. Optional `extra_scalars`
    (`[Nz, N_cells]`) receive the exact same monotone scalar mixing.
    """
    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    mode = getattr(state, "grid_mode", "c")
    used_metal = _can_use_scvt_metal(state.u_edge)
    n_sub = 1
    dt_sub = float(dt)
    cs_qn = float(cs_qn_override if cs_qn_override is not None else cs_scalar)
    cs_th = float(cs_th_override if cs_th_override is not None else cs_scalar)
    if sp_div_len_m > 0.0 or sp_qv_len_m > 0.0 or sp_th_len_m > 0.0:
        dx_mean = getattr(mesh, "_dc_edge_mean_m", None)
        if dx_mean is None:
            dx_mean = float(mesh.dc_edge.mean().item())
            setattr(mesh, "_dc_edge_mean_m", dx_mean)
        inv_dxm = 1.0 / max(dx_mean, 1.0)
        cs_dv_eff = math.hypot(cs_div, float(sp_div_len_m) * inv_dxm) if sp_div_len_m > 0.0 else cs_div
        cs_qn = math.hypot(cs_qn, float(sp_qv_len_m) * inv_dxm) if sp_qv_len_m > 0.0 else cs_qn
        cs_th = math.hypot(cs_th, float(sp_th_len_m) * inv_dxm) if sp_th_len_m > 0.0 else cs_th
        ell_cfl = max(0.7 * float(sp_div_len_m), float(sp_qv_len_m), float(sp_th_len_m))
        n_sub = max(1, min(6, int(math.ceil(ell_cfl / max(0.75 * dx_min, 1.0)))))
        if n_sub > 1 and (not used_metal or mode == "a"):
            dt_sub = float(dt) / float(n_sub)
            cur = extra_scalars
            for _ in range(n_sub):
                cur = apply_scvt_storm_smagorinsky(
                    state, mesh, dt_sub, cs_scalar=cs_scalar, cs_div=cs_dv_eff,
                    extra_scalars=cur, cs_qn_override=cs_qn, cs_th_override=cs_th,
                )
            return cur
        cs_div = cs_dv_eff
        dt_sub = float(dt) / float(n_sub)
    k_cap = 0.12 * (dx_min ** 2) / max(dt_sub, 1.0)
    if mode == "a" and getattr(state, "u_xyz", None) is not None:
        from aoba.scvt_ac_grid import project_xyz_to_edges

        state.u_edge = project_xyz_to_edges(mesh, state.u_xyz)
    if used_metal:
        u_old = state.u_edge
        need_u_diff = getattr(state, "u_xyz", None) is not None and mode in ("a", "ac")
        do_sc_only = bool(scalars_only and extra_scalars and n_sub == 1)
        if extra_scalars:
            state.q_n, state.theta_m, u_new, state.w, ex_out = dispatch_scvt_storm_smag_metal(
                mesh, state.rho_d, state.dz_c, state.q_n, state.theta_m, u_old, state.w,
                dt_sub, cs_scalar, cs_div, k_cap, n_sub=n_sub, extra_scalars=extra_scalars,
                cs_qn=cs_qn, cs_th=cs_th,
                in_place_qtw=in_place_state,
                in_place_u=(in_place_state and not need_u_diff),
                scalars_only=do_sc_only,
            )
            if do_sc_only:
                return ex_out
        else:
            state.q_n, state.theta_m, u_new, state.w = dispatch_scvt_storm_smag_metal(
                mesh, state.rho_d, state.dz_c, state.q_n, state.theta_m, u_old, state.w,
                dt_sub, cs_scalar, cs_div, k_cap, n_sub=n_sub, cs_qn=cs_qn, cs_th=cs_th,
                in_place_qtw=in_place_state,
                in_place_u=(in_place_state and not need_u_diff),
            )
            ex_out = None if extra_scalars is None else []
        state.u_edge = u_new
        if getattr(state, "u_xyz", None) is not None and mode in ("a", "ac"):
            from aoba.scvt_ac_grid import _can_use_xyz_gpu, project_tangent_xyz, project_xyz_to_edges, reconstruct_xyz_from_edges

            if _can_use_xyz_gpu(state.u_xyz) and state.u_xyz.ndim == 3:
                from aoba.kernels import dispatch_scvt_ac_reconstruct_comb_cell_metal

                state.u_xyz = dispatch_scvt_ac_reconstruct_comb_cell_metal(
                    mesh, a_xyz=state.u_xyz, u_edge=(u_new - u_old), scale_e=1.0, project_tangent=True,
                )
            else:
                state.u_xyz = project_tangent_xyz(mesh, state.u_xyz + reconstruct_xyz_from_edges(mesh, u_new - u_old))
            if mode == "a":
                state.u_edge = project_xyz_to_edges(mesh, state.u_xyz)
        return ex_out

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    div_c = compute_scvt_divergence(mesh, state.u_edge)
    conv_e = torch.clamp(torch.maximum(-div_c[:, c0], -div_c[:, c1]), min=0.0)

    kh_sc = torch.clamp(((cs_scalar * dc_e) ** 2) * conv_e, max=k_cap)
    kh_qn = torch.clamp(((cs_qn * dc_e) ** 2) * conv_e, max=k_cap)
    kh_th = torch.clamp(((cs_th * dc_e) ** 2) * conv_e, max=k_cap)
    kh_dv = torch.clamp(((cs_div * dc_e) ** 2) * conv_e, max=k_cap)

    m = state.rho_d * state.dz_c
    m_e = 0.5 * (m[:, c0] + m[:, c1])
    inv_m = 1.0 / torch.clamp(m, min=1.0e-7)

    if not used_metal:
        # 1. Monotone mass-conserving moisture mixing (preserves discrete maximum principle & q_n >= 0)
        flx_qn = -(dt * kh_qn) * m_e * ((state.q_n[:, c1] - state.q_n[:, c0]) / dc_e)
        state.q_n = torch.clamp(state.q_n - compute_scvt_divergence(mesh, flx_qn) * inv_m, min=0.0)

        # 2. Monotone enthalpy-conserving Theta_m mixing
        flx_th = -(dt * kh_th) * m_e * ((state.theta_m[:, c1] - state.theta_m[:, c0]) / dc_e)
        state.theta_m = torch.clamp(
            state.theta_m - compute_scvt_divergence(mesh, flx_th) * inv_m, min=150.0, max=50000.0
        )

        # 3. Nonlinear purely-divergent momentum damping: du/dt = +K_h,div * grad(div u)
        du_div_e = (dt * kh_dv) * ((div_c[:, c1] - div_c[:, c0]) / dc_e)
        state.u_edge = state.u_edge + du_div_e
        if getattr(state, "u_xyz", None) is not None and mode in ("a", "ac"):
            from aoba.scvt_ac_grid import project_tangent_xyz, project_xyz_to_edges, reconstruct_xyz_from_edges

            state.u_xyz = project_tangent_xyz(mesh, state.u_xyz + reconstruct_xyz_from_edges(mesh, du_div_e))
            if mode == "a":
                state.u_edge = project_xyz_to_edges(mesh, state.u_xyz)

        # 4. Monotone horizontal mixing on interior vertical velocity w
        kh_w = 0.5 * (kh_sc[:-1] + kh_sc[1:])
        flx_w = -(dt * kh_w) * ((state.w[1:-1, c1] - state.w[1:-1, c0]) / dc_e)
        state.w = torch.cat(
            [state.w[:1], state.w[1:-1] - compute_scvt_divergence(mesh, flx_w), state.w[-1:]],
            dim=0,
        )

    if extra_scalars is None:
        return None
    if len(extra_scalars) == 0:
        return []
    q_ex = torch.stack(extra_scalars, dim=0)  # [S, Nz, Nc]
    flx_ex = -(dt * kh_sc).unsqueeze(0) * m_e.unsqueeze(0) * ((q_ex[:, :, c1] - q_ex[:, :, c0]) / dc_e.unsqueeze(0))
    # Compute Voronoi divergence vectorized over S*Nz without looping
    s_n, nz_e, ne = flx_ex.shape
    flx_2d = flx_ex.reshape(s_n * nz_e, ne)
    div_ex = compute_scvt_divergence(mesh, flx_2d).reshape(s_n, nz_e, -1)
    q_ex_out = torch.clamp(q_ex - div_ex * inv_m.unsqueeze(0), min=0.0)
    return list(q_ex_out.unbind(dim=0))


def apply_scvt_monotone_qn_hyper6(
    state: GlobalAtmosState,
    mesh: SCVTMesh,
    dt: float,
    c6_q_nd: float = 0.00075,
    in_place: bool = True,
    tracers: list[torch.Tensor] | None = None,  # [Nz, N_cells] each, updated in place
) -> torch.Tensor:
    """Apply monotone, mass-conserving, curvature-gated 6th-order de-zigzag filter on total water `q_n`.

    Follows Xue (2000) flux-limited 6th-order filtering gated strictly to edges where the discrete
    scalar Laplacian reverses sign (`l1[c0] * l1[c1] < 0`), so monotone fronts, cloud edges, and
    uniform-curvature peaks remain untouched (`flux == 0`) while `2*dx` moisture stripes in divergent
    or subsiding regions decay cleanly with exact dry-mass conservation and guaranteed positivity.

    `tracers` that are carried by `q_n` (water isotopes and their companion water) move with the water flux of the
    filter, at the ratio of the cell the water leaves. Without this, water would change cells without its isotopes.
    """
    if float(c6_q_nd) <= 0.0 or float(dt) <= 0.0:
        return state.q_n
    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    dx2 = dx_min * dx_min
    m = state.rho_d * state.dz_c
    q = state.q_n
    if _can_use_scvt_metal(q):
        from aoba.kernels import dispatch_scvt_monotone_hyper6_q_metal

        q_out = dispatch_scvt_monotone_hyper6_q_metal(
            mesh, q=q, m=m, dx2=dx2, dt=float(dt), c6_q_nd=float(c6_q_nd), in_place=in_place, tracers=tracers,
        )
        state.q_n = q_out
        return q_out

    l1 = dx2 * compute_scalar_laplacian_cell(mesh, q)
    l2 = dx2 * compute_scalar_laplacian_cell(mesh, l1)
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    dq = q[:, c1] - q[:, c0]
    m0 = m[:, c0]
    m1 = m[:, c1]
    m_e = 0.5 * (m0 + m1)
    flx_raw = -(float(c6_q_nd) * dx2 / float(dt)) * m_e * ((l2[:, c1] - l2[:, c0]) / dc_e)
    gate = ((l1[:, c0] * l1[:, c1]) < 0.0) & ((flx_raw * dq) < 0.0)
    flx_cap = (0.08 / (6.0 * float(dt))) * torch.minimum(m0, m1) * dc_e * dq.abs()
    flx = torch.where(gate, -torch.sign(dq) * torch.minimum(flx_raw.abs(), flx_cap), torch.zeros_like(flx_raw))
    inv_m = 1.0 / torch.clamp(m, min=1.0e-7)
    q_new = torch.clamp(q - float(dt) * compute_scvt_divergence(mesh, flx) * inv_m, min=0.0)
    for tr in tracers or []:
        r = tr / torch.clamp(q, min=1.0e-12)
        flx_t = flx * torch.where(flx > 0.0, r[:, c0], r[:, c1])
        tr.copy_(torch.clamp(tr - float(dt) * compute_scvt_divergence(mesh, flx_t) * inv_m, min=0.0))
    if in_place:
        q.copy_(q_new)
        return q
    state.q_n = q_new
    return q_new


def mix_scalars_like_qn(
    state: GlobalAtmosState,
    mesh: SCVTMesh,
    dt: float,
    scalars: list[torch.Tensor],
    cs_scalar: float = 0.25,
    sp_div_len_m: float = 0.0,
    sp_qv_len_m: float = 0.0,
    sp_th_len_m: float = 0.0,
) -> list[torch.Tensor]:
    """Return `scalars` mixed with the moisture (`q_n`) eddy diffusivity of `apply_scvt_storm_smagorinsky`.

    Call it with the state *before* that function is applied; `state` itself is left unchanged. Tracers whose
    ratio to vapor matters (water isotopes) need this: `extra_scalars` only receive the weaker `cs_scalar` mixing.
    """
    cs_eff = float(cs_scalar)
    if sp_qv_len_m > 0.0:
        dx_mean = getattr(mesh, "_dc_edge_mean_m", None)
        if dx_mean is None:
            dx_mean = float(mesh.dc_edge.mean().item())
            setattr(mesh, "_dc_edge_mean_m", dx_mean)
        cs_eff = math.hypot(cs_eff, float(sp_qv_len_m) / max(dx_mean, 1.0))
    out = apply_scvt_storm_smagorinsky(
        copy.copy(state), mesh, dt, cs_scalar=cs_eff, extra_scalars=list(scalars),
        sp_div_len_m=sp_div_len_m, sp_qv_len_m=sp_qv_len_m, sp_th_len_m=sp_th_len_m,
        scalars_only=True,
    )
    assert out is not None
    return out


def _neighbor_cells(mesh: SCVTMesh) -> torch.Tensor:
    """Return cached `[n_cells, 6]` neighbor indices (pentagon padding points to the cell itself)."""
    nbr = getattr(mesh, "_nbr_cells_self_padded", None)
    if nbr is None or nbr.device != mesh.cells_on_edge.device:
        eoc = mesh.edges_on_cell.long()
        self_c = torch.arange(eoc.shape[0], device=eoc.device).unsqueeze(-1).expand_as(eoc)
        coe = mesh.cells_on_edge.long()[eoc.clamp(min=0)]
        nbr = torch.where(mesh.edge_sign_on_cell != 0, coe.sum(dim=-1) - self_c, self_c)
        setattr(mesh, "_nbr_cells_self_padded", nbr)
    return nbr


def limit_tracer_ratio_caas(
    mesh: SCVTMesh,
    q_iso: torch.Tensor,       # [S, Nz, N_cells] transported tracers
    q_ref: torch.Tensor,       # [Nz, N_cells] carrier transported with the identical scheme
    q_iso_prev: torch.Tensor,  # [S, Nz, N_cells] tracers before transport
    q_ref_prev: torch.Tensor,  # [Nz, N_cells] carrier before transport
    mass: torch.Tensor,        # [Nz, N_cells] layer dry mass after transport [kg m^-2]
    r_fill: torch.Tensor | None = None,  # [S, Nz, N_cells] ratio where the carrier had no value nearby
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Bound `R = q_iso / q_ref` by its pre-transport local range while conserving every column's tracer mass.

    Independent FCT limiters on `q_iso` and `q_ref` generate spurious ratio extrema next to sharp humidity
    contrasts. Ratios are clipped to the range over the cell, its horizontal neighbors and the layers directly
    above/below, and the clipped mass is returned to the same column within the remaining local capacity
    (clip-and-assured-sum, CAAS; Bradley et al., 2019, SIAM J. Sci. Comput., 41(3), C161-C193, doi:10.1137/18M1165414).

    What a column cannot take up is put back by scaling the column, which may exceed the bounds slightly. That is
    harmless for water vapor but builds up in a sparse carrier such as precipitation. With `r_fill` the bounds are
    therefore strict, and the mass left over `[S, N_cells]` [kg m^-2] is returned for the caller to place.
    """
    if _can_use_scvt_metal(q_iso) and 1 <= int(q_iso.shape[1]) <= 64 and q_iso.dtype == torch.float32:
        from aoba.kernels import dispatch_scvt_caas_ratio_limit_metal

        nbr_i32 = getattr(mesh, "_nbr_cells_self_padded_i32", None)
        if nbr_i32 is None or nbr_i32.device != q_iso.device:
            nbr_i32 = _neighbor_cells(mesh).to(dtype=torch.int32).contiguous()
            setattr(mesh, "_nbr_cells_self_padded_i32", nbr_i32)
        q_out, left = dispatch_scvt_caas_ratio_limit_metal(
            q_iso, q_ref, q_iso_prev, q_ref_prev, mass, nbr_i32, r_fill=r_fill,
        )
        return (q_out, left) if r_fill is not None else q_out

    valid = q_ref_prev > 1.0e-12
    r_prev = q_iso_prev / torch.clamp(q_ref_prev, min=1.0e-12)
    big = 1.0e6
    r_lo = torch.where(valid, r_prev, big)
    r_hi = torch.where(valid, r_prev, -big)
    nbr = _neighbor_cells(mesh)
    r_lo = torch.minimum(r_lo, r_lo[..., nbr].amin(dim=-1))
    r_hi = torch.maximum(r_hi, r_hi[..., nbr].amax(dim=-1))
    lo, hi = r_lo.clone(), r_hi.clone()
    lo[:, 1:] = torch.minimum(lo[:, 1:], r_lo[:, :-1])
    lo[:, :-1] = torch.minimum(lo[:, :-1], r_lo[:, 1:])
    hi[:, 1:] = torch.maximum(hi[:, 1:], r_hi[:, :-1])
    hi[:, :-1] = torch.maximum(hi[:, :-1], r_hi[:, 1:])

    m_ref = q_ref * mass
    i_raw = q_iso * mass
    has_rng = hi >= lo
    i_min = torch.where(has_rng, lo * m_ref, i_raw)
    i_max = torch.where(has_rng, hi * m_ref, i_raw)
    if r_fill is not None:
        i_min, i_max = torch.where(has_rng, i_min, r_fill * m_ref), torch.where(has_rng, i_max, r_fill * m_ref)
    i_clip = torch.minimum(torch.maximum(i_raw, i_min), i_max)
    excess = (i_raw - i_clip).sum(dim=1, keepdim=True)
    room = torch.where(excess > 0.0, i_max - i_clip, i_clip - i_min)
    room_sum = room.sum(dim=1, keepdim=True)
    frac = torch.clamp(excess.abs() / torch.clamp(room_sum, min=1.0e-30), max=1.0)
    moved = torch.sign(excess) * frac * room_sum
    i_new = i_clip + torch.sign(excess) * frac * room
    if r_fill is not None:
        return torch.clamp(i_new / torch.clamp(mass, min=1.0e-30), min=0.0), (excess - moved).squeeze(1)
    # Columns without enough capacity keep exact conservation by scaling the whole column, which stays positive
    i_new = i_new * (1.0 + (excess - moved) / torch.clamp(i_new.sum(dim=1, keepdim=True), min=1.0e-30))
    return torch.clamp(i_new / torch.clamp(mass, min=1.0e-30), min=0.0)


# ---------------------------------------------------------------------------
# 3. Positive-Definite Zalesak FCT Tracer Advection on SCVT Voronoi Grid
# ---------------------------------------------------------------------------
def _compute_fct_horiz_nsub(
    mesh: SCVTMesh,
    uh_edge: torch.Tensor,
    mass_old: torch.Tensor,
    dt: float,
) -> int:
    """Return minimum stable horizontal FCT substep count from actual cell-outflow Courant number.

    Vertical FCT predictor is unconditionally monotone via implicit Thomas sweep on both CPU and GPU,
    so only horizontal explicit donor-cell outflow Courant `C_h <= 0.85` constrains `n_sub`.
    Falls back to a static upper bound during CUDA Graph capture / torch.compile.
    """
    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    dt_abs = abs(float(dt))
    if dt_abs <= 0.0:
        return 1
    is_capturing = (
        (uh_edge.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    )
    if is_capturing:
        return max(1, int(math.ceil(dt_abs * 150.0 / (0.85 * max(dx_min, 1.0)))))

    # Sample horizontal outflow Courant periodically (every 12 calls with 1.15x safety margin) on GPU
    # to eliminate 2x/step Metal/CUDA `.item()` pipeline flushes and 6-neighbor edge gathers.
    on_gpu = uh_edge.device.type in ("mps", "cuda")
    if on_gpu:
        nsub_cache = getattr(mesh, "_fct_nsub_gpu_cache", None)
        if (
            nsub_cache is not None
            and nsub_cache[0] == round(dt_abs, 3)
            and nsub_cache[1] > 0
        ):
            setattr(mesh, "_fct_nsub_gpu_cache", (nsub_cache[0], nsub_cache[1] - 1, nsub_cache[2]))
            return int(nsub_cache[2])

    ow_cache = getattr(mesh, "_fct_outflow_w", None)
    if ow_cache is None or ow_cache.device != uh_edge.device or ow_cache.dtype != uh_edge.dtype:
        ow_cache = (
            (mesh.dv_edge[mesh.edges_on_cell] * mesh.edge_sign_on_cell)
            / torch.clamp(mesh.area_cell.unsqueeze(-1), min=1.0)
        ).to(device=uh_edge.device, dtype=uh_edge.dtype).contiguous()
        setattr(mesh, "_fct_outflow_w", ow_cache)
    out_fl = torch.clamp(uh_edge[:, mesh.edges_on_cell] * ow_cache.unsqueeze(0), min=0.0).sum(dim=-1)
    cfl_h_max = float((dt_abs * out_fl / torch.clamp(mass_old, min=1.0e-4)).max().item())
    if not math.isfinite(cfl_h_max):
        n_sub_ret = max(1, int(math.ceil(dt_abs * 150.0 / (0.85 * max(dx_min, 1.0)))))
    else:
        safety = 1.15 if on_gpu else 1.0
        n_sub_ret = max(1, int(math.ceil((safety * cfl_h_max) / 0.85)))
    if on_gpu:
        setattr(mesh, "_fct_nsub_gpu_cache", (round(dt_abs, 3), 11, n_sub_ret))
    return n_sub_ret


def resolve_scvt_dt_ac_max(mesh: SCVTMesh, z_w: torch.Tensor) -> float:
    """Return universal terrain-slope-aware acoustic substep limit [s] for SCVT C/A/AC dycores."""
    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    slope_key = (int(z_w.data_ptr()), int(z_w.shape[0]), str(z_w.device))
    cached = getattr(mesh, "_scvt_max_slope_cache", None)
    if cached is not None and cached[0] == slope_key:
        max_slope = float(cached[1])
    elif z_w.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        max_slope = 0.05
    else:
        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        z_s = z_w[0]
        max_slope = float(((z_s[c1] - z_s[c0]).abs() / torch.clamp(mesh.dc_edge, min=1.0)).max().item())
        if not math.isfinite(max_slope):
            max_slope = 0.15
        setattr(mesh, "_scvt_max_slope_cache", (slope_key, max_slope))
    # 2D Voronoi C-grid Forward-Backward stability ceiling is ~0.745 * dx_min / c_s;
    # scale factor smoothly contracts over steep Earth2014 / paleoclimate topographic slopes.
    c_ac = 0.50 / math.sqrt(1.0 + (3.0 * max_slope) ** 2)
    return min(max(c_ac * dx_min / 350.0, 1.0), 300.0)


def _compute_fct_horiz_nsub_from_u(
    mesh: SCVTMesh,
    u_edge: torch.Tensor,
    dt: float,
    *,
    cache_dict: dict | None = None,
    cache_key: str = "_nsub_fct_u_cache",
    cadence: int = 12,
) -> int:
    """Sample horizontal SCVT FCT outflow Courant outside CUDA Graph capture on GPU."""
    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    dt_abs = abs(float(dt))
    if dt_abs <= 0.0:
        return 1
    is_capturing = (
        (u_edge.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    )
    if is_capturing:
        return max(1, int(math.ceil(dt_abs * 150.0 / (0.85 * max(dx_min, 1.0)))))
    nz_u = int(u_edge.shape[0])
    if cache_dict is not None:
        hit = cache_dict.get(cache_key)
        if hit is not None and hit[0] == round(dt_abs, 3) and hit[1] == nz_u and hit[2] > 0:
            cache_dict[cache_key] = (hit[0], hit[1], int(hit[2]) - 1, int(hit[3]))
            return int(hit[3])
    eoc = mesh.edges_on_cell
    ow_signed = getattr(mesh, "_fct_signed_outflow_w", None)
    if ow_signed is None or ow_signed.device != u_edge.device or ow_signed.dtype != u_edge.dtype:
        ow_signed = (
            (
                mesh.dv_edge[eoc].to(device=u_edge.device, dtype=u_edge.dtype)
                * mesh.edge_sign_on_cell.to(device=u_edge.device, dtype=u_edge.dtype)
            )
            / torch.clamp(mesh.area_cell.to(device=u_edge.device, dtype=u_edge.dtype).unsqueeze(-1), min=1.0)
        ).contiguous()
        setattr(mesh, "_fct_signed_outflow_w", ow_signed)
    # Exact signed positive outflow Courant number (Zalesak FCT positivity limit <= 1.0)
    cfl_out = float(
        (dt_abs * torch.clamp(u_edge[:, eoc] * ow_signed.unsqueeze(0), min=0.0).sum(dim=-1)).max().item()
    )
    if not math.isfinite(cfl_out):
        n_sub_ret = max(1, int(math.ceil(dt_abs * 150.0 / (0.85 * max(dx_min, 1.0)))))
    else:
        n_sub_ret = max(1, int(math.ceil((1.15 * cfl_out) / 0.85)))
    if cache_dict is not None:
        cache_dict[cache_key] = (round(dt_abs, 3), nz_u, max(int(cadence) - 1, 0), n_sub_ret)
    return n_sub_ret


def resolve_rk3_stage_n_ac(stage_idx: int, dtau: float, dt_ac_max: float) -> int:
    """MPAS/Klemp-Skamarock asymmetric RK3 acoustic substep count.

    Predictor Stages 0 (`dt/3`) and 1 (`dt/2`) start fresh from `U^0` and only supply slow tendencies
    to the next stage, allowing mild acoustic Courant relaxation while final Stage 2 (`dt`) enforces
    the full terrain-following `dt_ac_max` limit for exact time-averaged mass-flux conservation.
    """
    dt_ac_lim = max(float(dt_ac_max), 0.1)
    if stage_idx == 0:
        fac = 1.18
    elif stage_idx == 1:
        fac = 1.24
    else:
        fac = 1.00
    return max(1, int(math.ceil(abs(float(dtau)) / (fac * dt_ac_lim))))


def fct_advect_scvt_batch(
    mesh: SCVTMesh,
    q_batch: torch.Tensor,
    mass_old: torch.Tensor,
    mass_new: torch.Tensor,
    uh_edge: torch.Tensor,
    omega_z: torch.Tensor,
    dt: float,
    *,
    max_batch: int | None = None,
    _n_sub: int | None = None,
) -> torch.Tensor:
    """Batched positive-definite SCVT Zalesak FCT over `[B, Nz, N_cells]`."""
    n_sub = _n_sub if _n_sub is not None else _compute_fct_horiz_nsub(mesh, uh_edge, mass_old, dt)
    if q_batch.ndim == 3:
        b_tot = int(q_batch.shape[0])
        b_max = (
            max(1, int(max_batch))
            if max_batch is not None
            else max(2, 160_000_000 // max(int(q_batch.shape[1]) * int(q_batch.shape[2]), 1))
        )
        if b_tot > b_max:
            return torch.cat(
                [
                    fct_advect_scvt_batch(
                        mesh, q_batch[b0 : min(b0 + b_max, b_tot)], mass_old, mass_new, uh_edge, omega_z, dt,
                        max_batch=b_max, _n_sub=n_sub,
                    )
                    for b0 in range(0, b_tot, b_max)
                ],
                dim=0,
            )
    if q_batch.ndim == 3 and can_use_crm_metal(q_batch[0], max_nz=128):
        if n_sub == 1:
            return dispatch_scvt_fct_advect_metal(
                mesh=mesh,
                q_batch=q_batch,
                mass_old=mass_old,
                mass_new=mass_new,
                uh_edge=uh_edge,
                omega_z=omega_z,
                dt=dt,
            )
        cur = q_batch
        dm = mass_new - mass_old
        dt_sub = dt / float(n_sub)
        m0_s = torch.empty_like(mass_old)
        m1_s = torch.empty_like(mass_old)
        inv_ns = 1.0 / float(n_sub)
        for s in range(n_sub):
            torch.add(mass_old, dm, alpha=float(s) * inv_ns, out=m0_s)
            torch.add(mass_old, dm, alpha=float(s + 1) * inv_ns, out=m1_s)
            cur = dispatch_scvt_fct_advect_metal(
                mesh=mesh,
                q_batch=cur,
                mass_old=m0_s,
                mass_new=m1_s,
                uh_edge=uh_edge,
                omega_z=omega_z,
                dt=dt_sub,
            )
        return cur
    return torch.stack(
        [
            fct_advect_scvt(mesh, q_batch[b], mass_old, mass_new, uh_edge, omega_z, dt, _n_sub=n_sub)
            for b in range(q_batch.shape[0])
        ],
        dim=0,
    )


def _fct_advect_scvt_single(
    mesh: SCVTMesh,
    q: torch.Tensor,
    mass_old: torch.Tensor,
    mass_new: torch.Tensor,
    uh_edge: torch.Tensor,
    omega_z: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    nz, n_cells = q.shape
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    eps = 1.0e-20

    q_c0 = q[:, c0]
    q_c1 = q[:, c1]

    # 1. Implicit-vertical, explicit-horizontal 1st-order donor-cell predictor (monotone for any C_z)
    fl_h = torch.clamp(uh_edge, min=0.0) * q_c0 + torch.clamp(uh_edge, max=0.0) * q_c1
    div_fl_h = compute_scvt_divergence(mesh, fl_h)
    rhs_m = torch.clamp(mass_old * q - dt * div_fl_h, min=0.0)
    m_safe = torch.clamp(mass_new, min=1.0e-5)
    om_int = omega_z[1:-1]
    om_pos = torch.clamp(om_int, min=0.0)
    om_neg = torch.clamp(om_int, max=0.0)
    z0 = torch.zeros_like(q[0:1])
    dl_v = torch.cat([z0, -dt * om_pos], dim=0)
    du_v = torch.cat([dt * om_neg, z0], dim=0)
    diag_v = m_safe + torch.cat([dt * om_pos, z0], dim=0) - torch.cat([z0, dt * om_neg], dim=0)
    q_td = torch.clamp(solve_tridiagonal_batched(dl_v, diag_v, du_v, rhs_m), min=0.0)

    fl_z = torch.zeros_like(omega_z)
    fl_z[1:-1] = om_pos * q_td[:-1] + om_neg * q_td[1:]

    # 2. Centered high-order fluxes & anti-diffusive fluxes A = F^H - F^L
    fh_h = uh_edge * (0.5 * (q_c0 + q_c1))
    fh_z = torch.zeros_like(omega_z)
    fh_z[1:-1] = om_int * (0.5 * (q[:-1] + q[1:]))
    if nz >= 4:
        fh_z[2:-2] = omega_z[2:-2] * ((-q[:-3] + 7.0 * q[1:-2] + 7.0 * q[2:-1] - q[3:]) / 12.0)

    ah = fh_h - fl_h
    az = fh_z - fl_z

    # 3. Local neighborhood extrema across cell + Voronoi edge neighbors + vertical neighbors
    q_hi0 = torch.maximum(q, q_td)
    q_lo0 = torch.minimum(q, q_td)

    # Neighbor cell indices across each cell's 6 edges
    e_cell = mesh.edges_on_cell  # [N_cells, 6]
    nb_c0 = mesh.cells_on_edge[e_cell, 0]
    nb_c1 = mesh.cells_on_edge[e_cell, 1]
    cell_id = torch.arange(n_cells, device=q.device).unsqueeze(1)
    nb_idx = torch.where(nb_c0 == cell_id, nb_c1, nb_c0)
    valid_nb = mesh.edge_sign_on_cell != 0.0  # [N_cells, 6]
    nb_idx_safe = torch.where(valid_nb, nb_idx, cell_id.expand_as(nb_idx))

    q_max_h = q_hi0[:, nb_idx_safe].max(dim=-1).values
    q_min_h = q_lo0[:, nb_idx_safe].min(dim=-1).values

    q_z_up = torch.cat([q_hi0[1:], q_hi0[-1:]], dim=0)
    q_z_dn = torch.cat([q_hi0[:1], q_hi0[:-1]], dim=0)
    q_max = torch.maximum(torch.maximum(q_hi0, q_max_h), torch.maximum(q_z_up, q_z_dn))

    q_zlo_up = torch.cat([q_lo0[1:], q_lo0[-1:]], dim=0)
    q_zlo_dn = torch.cat([q_lo0[:1], q_lo0[:-1]], dim=0)
    q_min = torch.minimum(torch.minimum(q_lo0, q_min_h), torch.minimum(q_zlo_up, q_zlo_dn))

    # 4. Zalesak incoming/outgoing anti-diffusive sums
    # For cell i and edge a with outward sign s_{i,a}: flux OUT of cell i is s_{i,a} * l_e * ah_e
    le_ah = ah * mesh.dv_edge  # [Nz, N_edges]
    out_edge = le_ah[:, e_cell] * mesh.edge_sign_on_cell  # [Nz, N_cells, 6]: >0 outgoing, <0 incoming

    p_plus_h = (-torch.clamp(out_edge, max=0.0)).sum(dim=-1) / mesh.area_cell
    p_minus_h = torch.clamp(out_edge, min=0.0).sum(dim=-1) / mesh.area_cell

    p_plus = dt * (p_plus_h + torch.clamp(az[:-1], min=0.0) - torch.clamp(az[1:], max=0.0))
    p_minus = dt * (p_minus_h + torch.clamp(az[1:], min=0.0) - torch.clamp(az[:-1], max=0.0))

    q_plus = m_safe * torch.clamp(q_max - q_td, min=0.0)
    q_minus = m_safe * torch.clamp(q_td - q_min, min=0.0)

    r_plus = torch.where(p_plus > eps, torch.clamp(q_plus / (p_plus + eps), 0.0, 1.0), torch.ones_like(q_td))
    r_minus = torch.where(p_minus > eps, torch.clamp(q_minus / (p_minus + eps), 0.0, 1.0), torch.ones_like(q_td))

    ch = torch.where(
        ah >= 0.0,
        torch.minimum(r_minus[:, c0], r_plus[:, c1]),
        torch.minimum(r_plus[:, c0], r_minus[:, c1]),
    )
    cz = torch.zeros_like(az)
    cz[1:-1] = torch.where(
        az[1:-1] >= 0.0,
        torch.minimum(r_minus[:-1], r_plus[1:]),
        torch.minimum(r_plus[:-1], r_minus[1:]),
    )

    ah_lim = ch * ah
    az_lim = cz * az
    div_anti = compute_scvt_divergence(mesh, ah_lim) + (az_lim[1:] - az_lim[:-1])
    return torch.clamp(q_td - (dt / m_safe) * div_anti, min=0.0)


def fct_advect_scvt(
    mesh: SCVTMesh,
    q: torch.Tensor,
    mass_old: torch.Tensor,
    mass_new: torch.Tensor,
    uh_edge: torch.Tensor,
    omega_z: torch.Tensor,
    dt: float,
    *,
    _n_sub: int | None = None,
) -> torch.Tensor:
    """Advect non-negative scalar `q` `[Nz, N_cells]` with exact mass conservation & positivity.

    Parameters
    ----------
    mass_old, mass_new : torch.Tensor
        Coupled dry-air layer mass `rho_d * dz_c` `[Nz, N_cells]` [kg m^-2], satisfying
        `mass_new == mass_old - dt * (div_scvt(uh_edge) + (omega_z[1:] - omega_z[:-1]))`.
    uh_edge : torch.Tensor
        Horizontal layer dry-mass flux `[Nz, N_edges]` [kg m^-1 s^-1] (normal `c0 -> c1`).
    omega_z : torch.Tensor
        Contravariant vertical dry-mass flux `[Nz+1, N_cells]` [kg m^-2 s^-1].
    """
    if q.ndim == 2 and can_use_crm_metal(q):
        return fct_advect_scvt_batch(
            mesh=mesh,
            q_batch=q.unsqueeze(0),
            mass_old=mass_old,
            mass_new=mass_new,
            uh_edge=uh_edge,
            omega_z=omega_z,
            dt=dt,
            _n_sub=_n_sub,
        ).squeeze(0)
    n_sub = _n_sub if _n_sub is not None else _compute_fct_horiz_nsub(mesh, uh_edge, mass_old, dt)
    if n_sub == 1:
        return _fct_advect_scvt_single(mesh, q, mass_old, mass_new, uh_edge, omega_z, dt)
    cur = q
    dm = mass_new - mass_old
    dt_sub = dt / float(n_sub)
    for s in range(n_sub):
        m0_s = mass_old + (float(s) / float(n_sub)) * dm
        m1_s = mass_old + (float(s + 1) / float(n_sub)) * dm
        cur = _fct_advect_scvt_single(mesh, cur, m0_s, m1_s, uh_edge, omega_z, dt_sub)
    return cur


# ---------------------------------------------------------------------------
# 4. Global Nonhydrostatic RK3-HEVI Step on SCVT Voronoi C-Grid
# ---------------------------------------------------------------------------
def _scvt_fast_acoustic_hevi_cpu_gpu(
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
    pres_s: torch.Tensor,
    dp_dThm_s: torch.Tensor,
    Thm_s: torch.Tensor,
    fac_z0: torch.Tensor,
    fac_z1: torch.Tensor,
    rtot_e: torch.Tensor,
    dc_e: torch.Tensor,
    tend_u_slow: torch.Tensor,
    tend_Thm_slow: torch.Tensor,
    tend_w_slow: torch.Tensor,
    sponge_c: torch.Tensor,
    sponge_w: torch.Tensor,
    area_e: torch.Tensor,
    zw_slope_e: torch.Tensor,
    z0_slope_e: torch.Tensor,
    valid_ce: torch.Tensor,
    area_c: torch.Tensor,
    m_edge: torch.Tensor,
    thm_e: torch.Tensor,
    rho_dw: torch.Tensor,
    rtot_w: torch.Tensor,
    thm_w: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    q_load: torch.Tensor,
    dl: torch.Tensor,
    diag: torch.Tensor,
    du: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    dv_edge: torch.Tensor,
    edges_on_cell: torch.Tensor,
    edge_sign_on_cell: torch.Tensor,
    area_cell: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """JIT-compiled MPAS split-explicit horizontal acoustic + vertical HEVI loop."""
    m_k = m0
    Thm_k = Thm0
    u_k = u0
    w_k = w0
    udotz_k = udotz0

    uh_accum = torch.zeros_like(u0)
    om_accum = torch.zeros_like(w0)
    rho_dw_safe = torch.clamp(rho_dw, min=1.0e-8)

    for _ in range(n_ac):
        p_k = pres_s + dp_dThm_s * (Thm_k - Thm_s)
        # Symmetric-difference PGF: fac_z0 holds fz_avg = 1 + 0.5*(e1+e0), fac_z1 holds fz_dif = e1 - e0
        pgf_e = -(fac_z0 * (p_k[:, c1] - p_k[:, c0]) + fac_z1 * (0.5 * (p_k[:, c1] + p_k[:, c0]))) / (rtot_e * dc_e)

        u_next = (u_k + dt_ac * (tend_u_slow + pgf_e)) / (1.0 + dt_ac * sponge_c)
        u_int_next = 0.5 * (u_next[:-1] + u_next[1:])
        uz_next = area_e * u_int_next * zw_slope_e
        udotz_next = (uz_next[:, edges_on_cell] * valid_ce).sum(dim=-1) / area_c

        uh_k = m_edge * (1.10 * u_next - 0.10 * u_k)
        fTh_h_k = uh_k * thm_e
        div_h_m = (((uh_k * dv_edge)[:, edges_on_cell]) * edge_sign_on_cell).sum(dim=-1) / area_cell
        div_h_Thm = (((fTh_h_k * dv_edge)[:, edges_on_cell]) * edge_sign_on_cell).sum(dim=-1) / area_cell

        om_old = torch.zeros_like(w_k)
        om_old[1:-1] = rho_dw * (w_k[1:-1] - udotz_k)

        m_dag = m_k - dt_ac * (div_h_m + (om_old[1:] - om_old[:-1]))
        # Flux-form MPAS-A 3rd-order upwind-biased vertical theta_m advection (Skamarock & Gassmann, 2011,
        # Eq. 5; Skamarock et al., 2012, Eq. 20; beta_v = 0.25) damps Lorenz 2*dz modes without static diffusion.
        # th_lw is the Lax-Wendroff second-order time correction for the forward step over dt_ac: without it,
        # waves of about 4 layers grow in strong updrafts.
        th_k = Thm_k / torch.clamp(m_k, min=1.0e-5)
        thw_adv = 0.5 * (th_k[:-1] + th_k[1:])
        if int(th_k.shape[0]) >= 4:
            om_mid = om_old[2:-2]
            sgn_om = torch.where(om_mid > 0.0, 1.0, torch.where(om_mid < 0.0, -1.0, 0.0))
            th_c4 = (7.0 * (th_k[1:-2] + th_k[2:-1]) - (th_k[:-3] + th_k[3:])) * (1.0 / 12.0)
            th_d3 = (3.0 * (th_k[2:-1] - th_k[1:-2]) - (th_k[3:] - th_k[:-3])) * (1.0 / 12.0)
            thw_adv = thw_adv.clone()
            th_lw = (dt_ac * om_mid / torch.clamp(m_k[1:-2] + m_k[2:-1], min=2.0e-5)) * (th_k[2:-1] - th_k[1:-2])
            thw_adv[1:-1] = th_c4 - 0.25 * sgn_om * th_d3 - th_lw
        fTh_z_old = torch.zeros_like(w_k)
        fTh_z_old[1:-1] = thw_adv * om_old[1:-1]
        Thm_dag = Thm_k + dt_ac * (-div_h_Thm - (fTh_z_old[1:] - fTh_z_old[:-1]) + tend_Thm_slow)

        p_dag = pres_s + dp_dThm_s * (Thm_dag - Thm_s)
        rho_k = m_k / dz_c
        rho_dag = m_dag / dz_c
        rtot_k_w = 0.5 * (rho_k[:-1] * q_load[:-1] + rho_k[1:] * q_load[1:])
        rtot_dag_w = 0.5 * (rho_dag[:-1] * q_load[:-1] + rho_dag[1:] * q_load[1:])

        p_blend = (1.0 - beta_hevi) * p_k + beta_hevi * p_dag
        rtot_blend_w = (1.0 - beta_hevi) * rtot_k_w + beta_hevi * rtot_dag_w
        nh_imbal = (p_blend[1:] - p_blend[:-1]) / dz_w_int + rtot_blend_w * gravity

        fz_phys_k = rho_dw * w_k[1:-1]
        rhs_om = (
            -rho_dw * (udotz_next - udotz_k)
            + dt_ac * (rho_dw * tend_w_slow - (rho_dw / rtot_w) * nh_imbal - sponge_w * fz_phys_k)
        )
        # Inlined batched Thomas tridiagonal solve along dim=0
        K_tri = diag.shape[0]
        c_list: list[torch.Tensor] = []
        d_list: list[torch.Tensor] = []
        inv_b0 = 1.0 / diag[0]
        c_prev = du[0] * inv_b0
        d_prev = rhs_om[0] * inv_b0
        c_list.append(c_prev)
        d_list.append(d_prev)
        for kk in range(1, K_tri):
            inv_den = 1.0 / (diag[kk] - dl[kk] * c_prev)
            c_prev = du[kk] * inv_den if kk < K_tri - 1 else torch.zeros_like(d_prev)
            d_prev = (rhs_om[kk] - dl[kk] * d_prev) * inv_den
            c_list.append(c_prev)
            d_list.append(d_prev)
        x_list: list[torch.Tensor] = [d_prev] * K_tri
        x_nx = d_list[K_tri - 1]
        x_list[K_tri - 1] = x_nx
        for kk in range(K_tri - 2, -1, -1):
            x_nx = d_list[kk] - c_list[kk] * x_nx
            x_list[kk] = x_nx
        dom = torch.stack(x_list, dim=0)

        om_new = om_old.clone()
        om_new[1:-1] = om_old[1:-1] + dom

        m_raw = m_dag - beta_hevi * dt_ac * (om_new[1:] - om_old[1:] - (om_new[:-1] - om_old[:-1]))
        low_m = m_raw < 1.0e-5
        m_next = torch.clamp(m_raw, min=1.0e-5)
        dfTh_z = torch.zeros_like(w_k)
        dfTh_z[1:-1] = thm_w * dom
        Thm_raw = Thm_dag - beta_hevi * dt_ac * (dfTh_z[1:] - dfTh_z[:-1])
        th_safe = torch.clamp(Thm_k / torch.clamp(m_k, min=1.0e-5), min=100.0, max=50000.0)
        Thm_next = torch.where(low_m, th_safe * 1.0e-5, torch.clamp(Thm_raw, min=100.0 * m_next, max=50000.0 * m_next))

        w_next = torch.zeros_like(w_k)
        w0_edge = area_e * u_next[0:1] * z0_slope_e
        w_next[0] = ((w0_edge[:, edges_on_cell] * valid_ce).sum(dim=-1) / area_c)[0]
        w_next[1:-1] = torch.clamp(udotz_next + om_new[1:-1] / rho_dw_safe, min=-120.0, max=120.0)

        if accum_fluxes:
            uh_accum = uh_accum + uh_k
            om_accum = om_accum + ((1.0 - beta_hevi) * om_old + beta_hevi * om_new)

        m_k = m_next
        Thm_k = Thm_next
        u_k = u_next
        w_k = w_next
        udotz_k = udotz_next

    return m_k, Thm_k, u_k, w_k, uh_accum, om_accum


def _compute_scvt_cell_vadv_ws3(
    q: torch.Tensor,
    w_tilde_s: torch.Tensor,
    dz_w: torch.Tensor,
    dtau_v: float,
) -> torch.Tensor:
    """Non-uniform 3-point Lagrange quadratic upwind vertical advection for cell/edge velocity.

    Supports ``q`` with shape ``[nz, n]`` (C-grid ``u_edge``) or ``[3, nz, nc]`` (A/AC-grid ``u_xyz``).
    Falls back to 2-point linear midpoint interpolation at boundary faces lacking a second upwind level.
    AOBA Formulation Eq. (8.7k); Wicker & Skamarock (2002); Skamarock et al. (2012).
    """
    is_vec = q.ndim == 3
    nz = int(q.shape[-2])
    if nz < 2:
        return torch.zeros_like(q)
    dz_s = torch.clamp(dz_w, min=1.0)
    cfl_f = torch.abs(w_tilde_s) * (float(dtau_v) / dz_s)
    wte_f = w_tilde_s / torch.clamp(cfl_f / 0.40, min=1.0)
    q_lin = 0.5 * (q[..., 1:, :] + q[..., :-1, :])

    # Positive (upward) branch at interface k+1/2 (k = 0..nz-2): upwind k, 2nd upwind k-1 (k >= 1).
    q_face_p = q_lin.clone()
    if nz >= 3:
        s1_p = dz_s[1:]
        s2_p = dz_s[:-1]
        ld_p = (0.5 * s1_p + s2_p) / (2.0 * (s1_p + s2_p))
        lu_p = (0.5 * s1_p + s2_p) / (2.0 * s2_p)
        lu2_p = 1.0 - ld_p - lu_p
        if is_vec:
            ld_p, lu_p, lu2_p = ld_p.unsqueeze(0), lu_p.unsqueeze(0), lu2_p.unsqueeze(0)
        q_face_p[..., 1:, :] = ld_p * q[..., 2:, :] + lu_p * q[..., 1:-1, :] + lu2_p * q[..., :-2, :]

    # Negative (downward) branch at interface k+1/2 (k = 0..nz-2): upwind k+1, 2nd upwind k+2 (k <= nz-3).
    q_face_n = q_lin.clone()
    if nz >= 3:
        s1_n = dz_s[:-1]
        s2_n = dz_s[1:]
        ld_n = (0.5 * s1_n + s2_n) / (2.0 * (s1_n + s2_n))
        lu_n = (0.5 * s1_n + s2_n) / (2.0 * s2_n)
        lu2_n = 1.0 - ld_n - lu_n
        if is_vec:
            ld_n, lu_n, lu2_n = ld_n.unsqueeze(0), lu_n.unsqueeze(0), lu2_n.unsqueeze(0)
        q_face_n[..., :-1, :] = ld_n * q[..., :-2, :] + lu_n * q[..., 1:-1, :] + lu2_n * q[..., 2:, :]

    wt_cmp = wte_f.unsqueeze(0) if is_vec else wte_f
    out = torch.zeros_like(q)
    dz0 = dz_s[0:1].unsqueeze(0) if is_vec else dz_s[0:1]
    dzn = dz_s[-1:].unsqueeze(0) if is_vec else dz_s[-1:]
    # Boundary cells (one-sided inflow only, strictly damping on 2*dz modes).
    qf_0 = torch.where(wt_cmp[..., 0, :] >= 0.0, q_face_p[..., 0, :], q_face_n[..., 0, :])
    qf_n = torch.where(wt_cmp[..., -1, :] >= 0.0, q_face_p[..., -1, :], q_face_n[..., -1, :])
    out[..., 0, :] = -torch.clamp(wt_cmp[..., 0, :], max=0.0) * (qf_0 - q[..., 0, :]) / (0.5 * dz0.squeeze(-2))
    out[..., -1, :] = -torch.clamp(wt_cmp[..., -1, :], min=0.0) * (q[..., -1, :] - qf_n) / (0.5 * dzn.squeeze(-2))
    if nz > 2:
        # Cell-centered velocity upwinds BOTH faces identically so 2*dz growth is <= 0 for all dw/dz.
        wte_c = 0.5 * (wt_cmp[..., 1:, :] + wt_cmp[..., :-1, :])
        q_f_up = torch.where(wte_c >= 0.0, q_face_p[..., 1:, :], q_face_n[..., 1:, :])
        q_f_dn = torch.where(wte_c >= 0.0, q_face_p[..., :-1, :], q_face_n[..., :-1, :])
        dz_cv = 0.5 * (dz_s[1:] + dz_s[:-1])
        if is_vec:
            dz_cv = dz_cv.unsqueeze(0)
        out[..., 1:-1, :] = -wte_c * (q_f_up - q_f_dn) / dz_cv
    return out


def _compute_scvt_w_vadv_ws3(
    w_s: torch.Tensor,
    w_tilde_s: torch.Tensor,
    dz_c: torch.Tensor,
    dtau_v: float,
) -> torch.Tensor:
    """Non-uniform 3-point Lagrange quadratic upwind vertical advection for interface ``w``.

    Reconstructs ``w`` at cell centers ``z_c[m]`` and ``z_c[m+1]`` around interior interface ``m+1``.
    AOBA Formulation Eq. (8.7k); Wicker & Skamarock (2002); Skamarock et al. (2012).
    """
    n_int = int(w_tilde_s.shape[0])
    s_dn = torch.clamp(dz_c[:-1], min=1.0)
    s_up = torch.clamp(dz_c[1:], min=1.0)
    dz_upw = torch.where(w_tilde_s >= 0.0, s_dn, s_up)
    cfl_w = torch.abs(w_tilde_s) * (float(dtau_v) / dz_upw)
    wt_eff = w_tilde_s / torch.clamp(cfl_w / 0.45, min=1.0)

    w_m = w_s[:-2]
    w_c = w_s[1:-1]
    w_p2 = w_s[2:]

    # Positive (upward) branch: upper face always has m >= 0 -> 2nd upwind w_m exists.
    ld_up_p = (0.5 * s_up + s_dn) / (2.0 * (s_up + s_dn))
    lu_up_p = (0.5 * s_up + s_dn) / (2.0 * s_dn)
    w_f_up_p = ld_up_p * w_p2 + lu_up_p * w_c + (1.0 - ld_up_p - lu_up_p) * w_m
    w_f_dn_p = 0.5 * (w_m + w_c)
    if n_int >= 2:
        s1_dp = s_dn[1:]
        s2_dp = torch.clamp(dz_c[:-2], min=1.0)
        ld_dp = (0.5 * s1_dp + s2_dp) / (2.0 * (s1_dp + s2_dp))
        lu_dp = (0.5 * s1_dp + s2_dp) / (2.0 * s2_dp)
        w_f_dn_p = w_f_dn_p.clone()
        w_f_dn_p[1:] = ld_dp * w_c[1:] + lu_dp * w_m[1:] + (1.0 - ld_dp - lu_dp) * w_s[:-3]

    # Negative (downward) branch: lower face always has m <= n_int-1 -> 2nd upwind w_p2 exists.
    w_f_up_n = 0.5 * (w_c + w_p2)
    if n_int >= 2:
        s1_un = s_up[:-1]
        s2_un = torch.clamp(dz_c[2:], min=1.0)
        ld_un = (0.5 * s1_un + s2_un) / (2.0 * (s1_un + s2_un))
        lu_un = (0.5 * s1_un + s2_un) / (2.0 * s2_un)
        w_f_up_n = w_f_up_n.clone()
        w_f_up_n[:-1] = ld_un * w_c[:-1] + lu_un * w_p2[:-1] + (1.0 - ld_un - lu_un) * w_s[3:]
    ld_dn_n = (0.5 * s_dn + s_up) / (2.0 * (s_dn + s_up))
    lu_dn_n = (0.5 * s_dn + s_up) / (2.0 * s_up)
    w_f_dn_n = ld_dn_n * w_m + lu_dn_n * w_c + (1.0 - ld_dn_n - lu_dn_n) * w_p2

    w_f_up = torch.where(w_tilde_s >= 0.0, w_f_up_p, w_f_up_n)
    w_f_dn = torch.where(w_tilde_s >= 0.0, w_f_dn_p, w_f_dn_n)
    return -wt_eff * (w_f_up - w_f_dn) / (0.5 * (s_dn + s_up))


def _scvt_rk3_stage_prep_core(
    m_s: torch.Tensor,
    Thm_s: torch.Tensor,
    u_s: torch.Tensor,
    w_s: torch.Tensor,
    dz_c: torch.Tensor,
    dz_w_int: torch.Tensor,
    dz_w_e: torch.Tensor,
    z_c: torch.Tensor,
    q_load: torch.Tensor,
    dc_e: torch.Tensor,
    area_e: torch.Tensor,
    area_c: torch.Tensor,
    zw_slope_e: torch.Tensor,
    valid_ce: torch.Tensor,
    edges_on_cell: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    dv_edge: torch.Tensor,
    edge_sign_on_cell: torch.Tensor,
    area_cell: torch.Tensor,
    rot_acc: torch.Tensor,
    visc_u: torch.Tensor,
    du_ext: torch.Tensor,
    sponge_w: torch.Tensor,
    dt_ac: float,
    beta_hevi: float,
    dtau_stage: float = 0.0,
):
    """Pure-tensor SCVT RK3 stage preparation (EOS, PGF factors, KE, vertical adv, HEVI tridiag)."""
    gamma = C.GAMMA_D
    rho_s = m_s / dz_c
    thm_s = Thm_s / torch.clamp(m_s, min=1.0e-6)
    rho_thm_vol = Thm_s / dz_c
    pres_s = C.P_REF * torch.pow(torch.clamp(C.R_D * rho_thm_vol / C.P_REF, min=1.0e-7), gamma)
    dp_dThm_s = gamma * pres_s / torch.clamp(Thm_s, min=1.0e-6)
    rtot_s = rho_s * q_load

    m_edge = 0.5 * (m_s[:, c0] + m_s[:, c1])
    thm_e = 0.5 * (thm_s[:, c0] + thm_s[:, c1]) - 0.15 * torch.sign(u_s) * (thm_s[:, c1] - thm_s[:, c0])
    rtot_e = torch.clamp(0.5 * (rtot_s[:, c0] + rtot_s[:, c1]), min=1.0e-8)
    dz_10 = z_c[:, c1] - z_c[:, c0]
    a0 = -0.5 * (rtot_s[:, c0] * C.GRAVITY / torch.clamp(pres_s[:, c0], min=1.0e-3)) * dz_10
    a1 = +0.5 * (rtot_s[:, c1] * C.GRAVITY / torch.clamp(pres_s[:, c1], min=1.0e-3)) * dz_10
    e0 = torch.expm1(a0)
    e1 = torch.expm1(a1)
    # Symmetric-difference PGF coefficients (fac_z0 = fz_avg, fac_z1 = fz_dif) eliminate cancellation
    fac_z0 = 1.0 + 0.5 * (e1 + e0)
    fac_z1 = e1 - e0

    ke_edge = area_e * (u_s * u_s)
    ke_cell = 0.5 * (ke_edge[:, edges_on_cell] * valid_ce).sum(dim=-1) / area_c
    grad_ke = (ke_cell[:, c1] - ke_cell[:, c0]) / dc_e

    u_int_e = 0.5 * (u_s[:-1] + u_s[1:])
    uz_edge = area_e * u_int_e * zw_slope_e
    u_dot_gradz_s = (uz_edge[:, edges_on_cell] * valid_ce).sum(dim=-1) / area_c

    # Upwind-biased, CFL-bounded vertical momentum advection (Skamarock et al., 2012, Sec. 3b).
    # Pure centered differencing has positive 2*dz growth (+dw/dz) in deep convective updrafts
    # and violates the RK3 vertical CFL on stretched high-top grids when |w_tilde|*dtau/dz > 0.5.
    w_tilde_s = w_s[1:-1] - u_dot_gradz_s
    wt_e = 0.5 * (w_tilde_s[:, c0] + w_tilde_s[:, c1])
    dtau_v = dtau_stage if dtau_stage > 0.0 else dt_ac
    use_ws3_vadv = get_scvt_ws3_vertical_momentum()
    if use_ws3_vadv:
        vadv_u = _compute_scvt_cell_vadv_ws3(u_s, wt_e, dz_w_e, dtau_v)
    else:
        cfl_z = torch.abs(wt_e) * (dtau_v / torch.clamp(dz_w_e, min=1.0))
        wt_eff = wt_e / torch.clamp(cfl_z / 0.40, min=1.0)
        beta_upw = torch.clamp(0.35 + 1.5 * cfl_z, max=1.0)
        du_dz_int = (u_s[1:] - u_s[:-1]) / dz_w_e
        vadv_up = -0.5 * (wt_eff - beta_upw * torch.abs(wt_eff)) * du_dz_int
        vadv_dn = -0.5 * (wt_eff + beta_upw * torch.abs(wt_eff)) * du_dz_int
        z_row_u = torch.zeros_like(u_s[0:1])
        vadv_u = torch.cat([vadv_up, z_row_u], dim=0) + torch.cat([z_row_u, vadv_dn], dim=0)

    tend_u_slow = rot_acc - grad_ke + vadv_u + visc_u + du_ext

    # Horizontal & vertical w-momentum advection (MPAS-A Skamarock et al., 2012, Eq. 9)
    w_int_s = w_s[1:-1]
    w_c0 = w_int_s[:, c0]
    w_c1 = w_int_s[:, c1]
    w_e = 0.5 * (w_c0 + w_c1) - 0.125 * torch.sign(u_int_e) * (w_c1 - w_c0)
    div_uw = (((u_int_e * w_e * dv_edge)[:, edges_on_cell]) * edge_sign_on_cell).sum(dim=-1) / area_cell
    div_u_w = (((u_int_e * dv_edge)[:, edges_on_cell]) * edge_sign_on_cell).sum(dim=-1) / area_cell
    adv_w_h = -div_uw + w_int_s * div_u_w
    if use_ws3_vadv:
        adv_w_v = _compute_scvt_w_vadv_ws3(w_s, w_tilde_s, dz_c, dtau_v)
    else:
        dw_dz_dn = (w_int_s - w_s[:-2]) / dz_c[:-1]
        dw_dz_up = (w_s[2:] - w_int_s) / dz_c[1:]
        wp_w = torch.clamp(w_tilde_s, min=0.0)
        wn_w = torch.clamp(w_tilde_s, max=0.0)
        wp_w_eff = wp_w / torch.clamp(wp_w * (dtau_v / 0.45) / dz_c[:-1], min=1.0)
        wn_w_eff = wn_w / torch.clamp((-wn_w) * (dtau_v / 0.45) / dz_c[1:], min=1.0)
        adv_w_v = -(wp_w_eff * dw_dz_dn + wn_w_eff * dw_dz_up)
    tend_w_slow = adv_w_h + adv_w_v

    rho_dw = 0.5 * (rho_s[:-1] + rho_s[1:])
    rtot_w = torch.clamp(0.5 * (rtot_s[:-1] + rtot_s[1:]), min=1.0e-8)
    thm_w = 0.5 * (thm_s[:-1] + thm_s[1:])

    fac_p = ((beta_hevi * dt_ac) ** 2) * (rho_dw / (rtot_w * dz_w_int))
    fac_g = ((beta_hevi * dt_ac) ** 2) * (0.5 * C.GRAVITY * (rho_dw / rtot_w))
    c_dn = dp_dThm_s[:-1]
    c_up = dp_dThm_s[1:]

    diag = torch.clamp(
        1.0
        + dt_ac * sponge_w
        + fac_p * thm_w * (c_up + c_dn)
        + fac_g * (q_load[1:] / dz_c[1:] - q_load[:-1] / dz_c[:-1]),
        min=0.5,
    )
    z_row_w = torch.zeros_like(diag[0:1])
    dl = torch.cat([z_row_w, -fac_p[1:] * c_dn[1:] * thm_w[:-1] + fac_g[1:] * (q_load[1:-1] / dz_c[1:-1])], dim=0)
    du = torch.cat([-fac_p[:-1] * c_up[:-1] * thm_w[1:] - fac_g[:-1] * (q_load[1:-1] / dz_c[1:-1]), z_row_w], dim=0)
    return (
        pres_s, dp_dThm_s, m_edge, thm_e, rtot_e, fac_z0, fac_z1,
        u_dot_gradz_s, tend_u_slow, tend_w_slow, rho_dw, rtot_w, thm_w, dl, diag, du,
    )


def step_scvt_rk3_hevi(
    state: GlobalAtmosState,
    mesh: SCVTMesh,
    vgrid: VerticalGrid,
    dt_dyn: float,
    beta_hevi: float = 0.60,
    du_phys_edge: torch.Tensor | None = None,
    dtheta_m_phys: torch.Tensor | None = None,
    du_phys_xyz: torch.Tensor | None = None,
    grid_mode: str | None = None,
    nu_div_floor: float = 0.0,
    du_phys_xyz_is_tangent: bool = False,
    compute_rms: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance global SCVT nonhydrostatic state over `dt_dyn` [s] in mode `'c'`, `'a'`, or `'ac'`.

    Returns `(uh_final, omega_z_final)` matching `(mass_new - mass_old)` for Zalesak FCT.
    """
    raw_mode = grid_mode if grid_mode is not None else getattr(state, "grid_mode", "c")
    if raw_mode != "c" or du_phys_xyz is not None:
        from aoba.scvt_ac_grid import (
            normalize_atmos_grid_mode,
            project_xyz_to_edges,
            step_scvt_ac_rk3_hevi,
            step_scvt_agrid_rk3_hevi,
        )

        eff_mode = normalize_atmos_grid_mode(raw_mode)
        if eff_mode == "a":
            return step_scvt_agrid_rk3_hevi(
                state,
                mesh,
                vgrid,
                dt_dyn,
                beta_hevi=beta_hevi,
                du_phys_edge=du_phys_edge,
                dtheta_m_phys=dtheta_m_phys,
                du_phys_xyz=du_phys_xyz,
                nu_div_floor=nu_div_floor,
            )
        if eff_mode == "ac":
            return step_scvt_ac_rk3_hevi(
                state,
                mesh,
                vgrid,
                dt_dyn,
                beta_hevi=beta_hevi,
                du_phys_edge=du_phys_edge,
                dtheta_m_phys=dtheta_m_phys,
                du_phys_xyz=du_phys_xyz,
                nu_div_floor=nu_div_floor,
                du_phys_xyz_is_tangent=du_phys_xyz_is_tangent,
                compute_rms=compute_rms,
            )
        if du_phys_edge is None and du_phys_xyz is not None:
            du_phys_edge = project_xyz_to_edges(mesh, du_phys_xyz)

    if can_use_cuda_graph(state.u_edge.device) and can_use_crm_metal(state.u_edge, max_nz=128):
        resolve_scvt_dt_ac_max(mesh, state.z_w)
        has_du = du_phys_edge is not None
        has_dth = dtheta_m_phys is not None
        has_qv = state.q_v is not None
        has_qc = state.q_c is not None
        has_qi = state.q_i is not None
        live_in: list[torch.Tensor] = [
            state.rho_d, state.u_edge, state.w, state.theta_m, state.q_n, state.q_p,
        ]
        if has_du:
            assert du_phys_edge is not None
            live_in.append(du_phys_edge)
        if has_dth:
            assert dtheta_m_phys is not None
            live_in.append(dtheta_m_phys)
        if has_qv:
            assert state.q_v is not None
            live_in.append(state.q_v)
        if has_qc:
            assert state.q_c is not None
            live_in.append(state.q_c)
        if has_qi:
            assert state.q_i is not None
            live_in.append(state.q_i)
        key = (
            "scvt_rk3_hevi",
            get_obj_cuda_graph_uid(mesh), get_obj_cuda_graph_uid(vgrid), int(state.z_c.data_ptr()),
            tuple(tuple(t.shape) for t in live_in),
            tuple(t.dtype for t in live_in),
            float(dt_dyn), float(beta_hevi), round(float(nu_div_floor), 1),
            has_du, has_dth, has_qv, has_qc, has_qi, bool(get_scvt_ws3_vertical_momentum()),
        )

        def _body(ins: list[torch.Tensor]) -> list[torch.Tensor]:
            idx = 6
            du_in = ins[idx] if has_du else None
            if has_du:
                idx += 1
            dth_in = ins[idx] if has_dth else None
            if has_dth:
                idx += 1
            qv_in = ins[idx] if has_qv else None
            if has_qv:
                idx += 1
            qc_in = ins[idx] if has_qc else None
            if has_qc:
                idx += 1
            qi_in = ins[idx] if has_qi else None
            tmp_state = GlobalAtmosState(
                rho_d=ins[0], u_edge=ins[1], w=ins[2], theta_m=ins[3],
                q_n=ins[4], q_p=ins[5], q_v=qv_in, q_c=qc_in, q_i=qi_in,
                z_c=state.z_c, z_w=state.z_w, dz_c=state.dz_c,
            )
            uh_f, om_f = _step_scvt_rk3_hevi_impl(
                tmp_state, mesh, vgrid, dt_dyn, beta_hevi, du_in, dth_in, nu_div_floor=nu_div_floor,
            )
            return [tmp_state.rho_d, tmp_state.u_edge, tmp_state.w, tmp_state.theta_m, uh_f, om_f]

        outs = run_cuda_graph_cached(key, live_in, _body, warmup_calls=0, clone_outputs=True)
        state.rho_d, state.u_edge, state.w, state.theta_m = outs[0], outs[1], outs[2], outs[3]
        return outs[4], outs[5]

    return _step_scvt_rk3_hevi_impl(state, mesh, vgrid, dt_dyn, beta_hevi, du_phys_edge, dtheta_m_phys, nu_div_floor=nu_div_floor)


def _step_scvt_rk3_hevi_impl(
    state: GlobalAtmosState,
    mesh: SCVTMesh,
    vgrid: VerticalGrid,
    dt_dyn: float,
    beta_hevi: float = 0.60,
    du_phys_edge: torch.Tensor | None = None,
    dtheta_m_phys: torch.Tensor | None = None,
    nu_div_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz = vgrid.nz
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)          # [1, N_edges]
    area_e = mesh.area_edge.unsqueeze(0)      # [1, N_edges]
    area_c = mesh.area_cell.unsqueeze(0)      # [1, N_cells]

    dz_c = state.dz_c                         # [Nz, N_cells]
    # Cache static terrain-following edge metrics on mesh (eliminates ~350 MB/step of repeated gathers,
    # and persists across CUDA-Graph wrapper GlobalAtmosState instances!)
    _st_key = (state.z_c.data_ptr(), state.z_w.data_ptr(), mesh.cells_on_edge.data_ptr(), u0_dtype := state.u_edge.dtype)
    _st_cache = getattr(mesh, "_scvt_metric_cache", None)
    if _st_cache is None or _st_cache[0] != _st_key:
        _dz_w_int = (state.z_c[1:] - state.z_c[:-1]).contiguous()
        _dz_w_e = (0.5 * (_dz_w_int[:, c0] + _dz_w_int[:, c1])).contiguous()
        _zw_slope_e = ((state.z_w[1:-1, c1] - state.z_w[1:-1, c0]) / dc_e).contiguous()
        _z0_slope_e = ((state.z_w[0:1, c1] - state.z_w[0:1, c0]) / dc_e).contiguous()
        _valid_ce = (mesh.edge_sign_on_cell != 0.0).to(u0_dtype).contiguous()
        _st_cache = (_st_key, _dz_w_int, _dz_w_e, _zw_slope_e, _z0_slope_e, _valid_ce)
        setattr(mesh, "_scvt_metric_cache", _st_cache)
    _, dz_w_int, dz_w_e, zw_slope_e, z0_slope_e, valid_ce = _st_cache

    sponge_w = vgrid.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vgrid.sponge_c.unsqueeze(1)

    # Scale-aware horizontal divergence damping & del^4 hyperviscosity (AOBA Formulation Eq. 8.5;
    # Skamarock et al., 2012, Sec. 3d). On Voronoi C-grids max(|lambda(lap4_vec)|) ~ 410 / dc_min^4
    # while max(|lambda(lap4_scalar)|) ~ 30.5 / dc_min^4 (13.4x smaller), so vector momentum uses
    # nu_4 whereas purely divergent flow (grad(lap2(div u))) and scalar Theta_m / w use eigenvalue-
    # matched coefficients (nu_4_div, nu_4_s) in conservative flux-divergence form to damp single-cell
    # gridpoint-storm CISK modes without affecting synoptic Rossby waves or jets.
    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    inv_dt = 1.0 / max(dt_dyn, 1.0)
    dx2 = dx_min * dx_min
    # Low-order 2nd-order divergence damping preserves ITCZ convergence and Kelvin waves,
    # while scale-selective 4th-order `c4_div` filters 2-dx acoustic/gravity-wave grid noise.
    c_div = resolve_c_div_coeff(dx2, inv_dt, nu_div_floor)
    c4_u = 0.0002 * inv_dt
    c4_div = (0.0028 * inv_dt) if nu_div_floor > 0.0 else (0.0022 * inv_dt)
    c4_s = 0.0010 * inv_dt

    # Scale-normalized O(1) biharmonic operators (dx2 * del^2) prevent float32 underflow/overflow
    # across arbitrary planetary radii and mesh resolutions (Glevel-2 .. Glevel-11).
    if can_use_elem_metal(state.rho_d) and state.rho_d.shape == dz_c.shape == state.theta_m.shape == state.q_n.shape == state.q_p.shape:
        m0, Thm0, q_load = dispatch_scvt_pre_m_thm_qload_metal(
            state.rho_d, dz_c, state.theta_m, state.q_n, state.q_p,
        )
    else:
        m0 = state.rho_d * dz_c                   # Coupled dry mass [Nz, N_cells] [kg m^-2]
        Thm0 = m0 * state.theta_m                 # Coupled Theta_m [Nz, N_cells] [kg K m^-2]
        q_load = 1.0 + state.q_n + state.q_p
    if _can_use_scvt_metal(state.u_edge):
        lap2_u0, grad_div_u0, div_u0 = dispatch_scvt_vec_lap_metal(mesh, state.u_edge, return_div=True)
        lap2_u_nd = dx2 * lap2_u0
        lap4_u_nd = dx2 * dispatch_scvt_vec_lap_metal(mesh, lap2_u_nd)[0]
        lap2_div_nd = dx2 * dispatch_scvt_scalar_lap_metal(mesh, div_u0)
        lap2_th_nd = dx2 * dispatch_scvt_scalar_lap_metal(mesh, state.theta_m)
        visc_u, flx_th4 = dispatch_scvt_biharmonic_visc_metal(
            mesh, grad_div_u0, lap4_u_nd, lap2_div_nd, m0, lap2_th_nd,
            c_div * dx2, c4_u, c4_div * dx2, c4_s * dx2,
        )
        visc_Thm = -dispatch_scvt_div_metal(mesh, flx_th4)
    else:
        lap2_u0, grad_div_u0 = compute_vector_laplacian_edge(mesh, state.u_edge)
        lap2_u_nd = dx2 * lap2_u0
        lap4_u_nd = dx2 * compute_vector_laplacian_edge(mesh, lap2_u_nd)[0]
        div_u0 = compute_scvt_divergence(mesh, state.u_edge)
        lap2_div_nd = dx2 * compute_scalar_laplacian_cell(mesh, div_u0)
        grad_lap2_div_nd = dx2 * ((lap2_div_nd[:, c1] - lap2_div_nd[:, c0]) / dc_e)
        visc_u = (c_div * dx2) * grad_div_u0 - c4_u * lap4_u_nd - c4_div * grad_lap2_div_nd
        m0_e = 0.5 * (m0[:, c0] + m0[:, c1])
        lap2_th_nd = dx2 * compute_scalar_laplacian_cell(mesh, state.theta_m)
        flx_th4 = (c4_s * dx2) * m0_e * ((lap2_th_nd[:, c1] - lap2_th_nd[:, c0]) / dc_e)
        visc_Thm = -compute_scvt_divergence(mesh, flx_th4)

    u0 = state.u_edge
    w0 = state.w

    m_s = m0
    Thm_s = Thm0
    u_s = u0
    w_s = w0

    uh_final = u0
    om_final = w0
    gamma = C.GAMMA_D

    du_ext = du_phys_edge if du_phys_edge is not None else torch.zeros_like(u0)
    dThm_ext = (m0 * dtheta_m_phys) if dtheta_m_phys is not None else torch.zeros_like(Thm0)

    # Precompute stage-invariant edge/cell stencil views
    v0_e = mesh.verts_on_edge[:, 0]
    v1_e = mesh.verts_on_edge[:, 1]
    ep_idx = mesh.trisk_edges
    w_trisk = mesh.trisk_weights.unsqueeze(0)
    # Terrain-following acoustic Courant limit (resolved from static mesh slope & spacing)
    dt_ac_max = resolve_scvt_dt_ac_max(mesh, state.z_w)

    rk_taus = (dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)
    prep_fn = maybe_cuda_compile(_scvt_rk3_stage_prep_core, device=u0.device)
    tend_Thm_slow = visc_Thm + dThm_ext
    for stage_idx, dtau in enumerate(rk_taus):
        # --- Slow Vector-Invariant Momentum RHS Evaluated Once per RK3 Stage ---
        zeta_v = compute_scvt_vorticity(mesh, u_s)
        if can_use_crm_metal(u_s, max_nz=128):
            rot_acc = dispatch_scvt_trisk_rot_metal(mesh, zeta_v, u_s)
        else:
            eta_v = zeta_v + mesh.f_vert.unsqueeze(0)
            eta_e = 0.5 * (eta_v[:, v0_e] + eta_v[:, v1_e])
            eta_pair = 0.5 * (eta_e.unsqueeze(-1) + eta_e[:, ep_idx])
            rot_acc = (w_trisk * eta_pair * u_s[:, ep_idx]).sum(dim=-1)

        n_ac = resolve_rk3_stage_n_ac(stage_idx, dtau, dt_ac_max)
        dt_ac = dtau / float(n_ac)
        edge_c4 = cell_c4 = hevi_a4 = hevi_b4 = p_cell_pre = k_slope_top_pre = tend_w_slow = None
        pres_s = dp_dThm_s = m_edge = thm_e = rtot_e = fac_z0 = fac_z1 = None
        rho_dw = rtot_w = thm_w = dl = diag = du = None
        if can_use_crm_metal(m_s, max_nz=128):
            (
                edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell_pre, k_slope_top_pre,
                u_dot_gradz_s, tend_u_slow, tend_w_slow,
            ) = dispatch_scvt_rk3_prep_metal(
                mesh,
                m_s=m_s, Thm_s=Thm_s, Thm0=Thm0, u_s=u_s, w_s=w_s,
                dz_c=dz_c, dz_w_int=dz_w_int, dz_w_e=dz_w_e, z_c=state.z_c,
                q_load=q_load, area_e=area_e, zw_slope_e=zw_slope_e,
                rot_acc=rot_acc, visc_u=visc_u, du_ext=du_ext,
                sponge_w=sponge_w, dt_ac=dt_ac, beta_hevi=beta_hevi,
                dtau_stage=dtau,
            )
        else:
            (
                pres_s, dp_dThm_s, m_edge, thm_e, rtot_e, fac_z0, fac_z1,
                u_dot_gradz_s, tend_u_slow, tend_w_slow, rho_dw, rtot_w, thm_w, dl, diag, du,
            ) = prep_fn(
                m_s, Thm_s, u_s, w_s, dz_c, dz_w_int, dz_w_e, state.z_c,
                q_load, dc_e, area_e, area_c, zw_slope_e, valid_ce,
                mesh.edges_on_cell, c0, c1, mesh.dv_edge, mesh.edge_sign_on_cell, mesh.area_cell,
                rot_acc, visc_u, du_ext,
                sponge_w, dt_ac, beta_hevi, dtau,
            )

        # --- Fast Horizontal Acoustic + Vertical Implicit HEVI Loop from U^0 over n_ac steps of dt_ac ---
        if stage_idx == 0:
            udotz0 = u_dot_gradz_s.clone() if can_use_crm_metal(m_s, max_nz=128) else u_dot_gradz_s

        if not can_use_crm_metal(u0, max_nz=128):
            m_s, Thm_s, u_s, w_s, uh_accum, om_accum = _scvt_fast_acoustic_hevi_cpu_gpu(
                n_ac=n_ac,
                dt_ac=dt_ac,
                beta_hevi=beta_hevi,
                gravity=C.GRAVITY,
                accum_fluxes=(stage_idx == 2),
                m0=m0,
                Thm0=Thm0,
                u0=u0,
                w0=w0,
                udotz0=udotz0,
                pres_s=pres_s,
                dp_dThm_s=dp_dThm_s,
                Thm_s=Thm_s,
                fac_z0=fac_z0,
                fac_z1=fac_z1,
                rtot_e=rtot_e,
                dc_e=dc_e,
                tend_u_slow=tend_u_slow,
                tend_Thm_slow=tend_Thm_slow,
                tend_w_slow=tend_w_slow,
                sponge_c=sponge_c,
                sponge_w=sponge_w,
                area_e=area_e,
                zw_slope_e=zw_slope_e,
                z0_slope_e=z0_slope_e,
                valid_ce=valid_ce,
                area_c=area_c,
                m_edge=m_edge,
                thm_e=thm_e,
                rho_dw=rho_dw,
                rtot_w=rtot_w,
                thm_w=thm_w,
                dz_c=dz_c,
                dz_w_int=dz_w_int,
                q_load=q_load,
                dl=dl,
                diag=diag,
                du=du,
                c0=c0,
                c1=c1,
                dv_edge=mesh.dv_edge,
                edges_on_cell=mesh.edges_on_cell,
                edge_sign_on_cell=mesh.edge_sign_on_cell,
                area_cell=mesh.area_cell,
            )
        elif can_use_crm_metal(m0, max_nz=128):
            m_s, Thm_s, u_s, w_s, uh_accum, om_accum = dispatch_scvt_fast_acoustic_metal(
                n_ac=n_ac,
                dt_ac=dt_ac,
                beta_hevi=beta_hevi,
                gravity=C.GRAVITY,
                accum_fluxes=(stage_idx == 2),
                m0=m0,
                Thm0=Thm0,
                u0=u0,
                w0=w0,
                udotz0=udotz0,
                edge_c4=edge_c4,
                cell_c4=cell_c4,
                hevi_a4=hevi_a4,
                hevi_b4=hevi_b4,
                p_cell_init=p_cell_pre,
                k_slope_top=k_slope_top_pre,
                tend_u_slow=tend_u_slow,
                tend_Thm_slow=tend_Thm_slow,
                sponge_c=sponge_c,
                sponge_w=sponge_w,
                area_e=area_e,
                zw_slope_e=zw_slope_e,
                Thm_ref=Thm_s,
                mesh=mesh,
                z0_slope_e=z0_slope_e,
                tend_w_slow=tend_w_slow,
                clone_out=False,
            )
            if stage_idx == 2:
                u_s = u_s.clone()
                w_s = w_s.clone()
        else:
            m_k = m0
            Thm_k = Thm0
            u_k = u0
            w_k = w0
            udotz_k = udotz0
            uh_accum = torch.zeros_like(u0)
            om_accum = torch.zeros_like(w0)

            for _ in range(n_ac):
                p_k = pres_s + dp_dThm_s * (Thm_k - Thm_s)
                pgf_e = -(fac_z0 * (p_k[:, c1] - p_k[:, c0]) + fac_z1 * (0.5 * (p_k[:, c1] + p_k[:, c0]))) / (rtot_e * dc_e)

                u_next = (u_k + dt_ac * (tend_u_slow + pgf_e)) / (1.0 + dt_ac * sponge_c)
                u_int_next = 0.5 * (u_next[:-1] + u_next[1:])
                uz_next = area_e * u_int_next * zw_slope_e
                udotz_next = (uz_next[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c

                uh_k = m_edge * (1.10 * u_next - 0.10 * u_k)
                fTh_h_k = uh_k * thm_e
                div_h_m = compute_scvt_divergence(mesh, uh_k)
                div_h_Thm = compute_scvt_divergence(mesh, fTh_h_k)

                om_old = torch.zeros_like(w_k)
                om_old[1:-1] = rho_dw * (w_k[1:-1] - udotz_k)

                m_dag = m_k - dt_ac * (div_h_m + (om_old[1:] - om_old[:-1]))
                th_k = Thm_k / torch.clamp(m_k, min=1.0e-5)
                thw_adv = 0.5 * (th_k[:-1] + th_k[1:])
                if int(th_k.shape[0]) >= 4:
                    om_mid = om_old[2:-2]
                    sgn_om = torch.where(om_mid > 0.0, 1.0, torch.where(om_mid < 0.0, -1.0, 0.0))
                    th_c4 = (7.0 * (th_k[1:-2] + th_k[2:-1]) - (th_k[:-3] + th_k[3:])) * (1.0 / 12.0)
                    th_d3 = (3.0 * (th_k[2:-1] - th_k[1:-2]) - (th_k[3:] - th_k[:-3])) * (1.0 / 12.0)
                    thw_adv = thw_adv.clone()
                    th_lw = (dt_ac * om_mid / torch.clamp(m_k[1:-2] + m_k[2:-1], min=2.0e-5)) * (th_k[2:-1] - th_k[1:-2])
                    thw_adv[1:-1] = th_c4 - 0.25 * sgn_om * th_d3 - th_lw
                fTh_z_old = torch.zeros_like(w_k)
                fTh_z_old[1:-1] = thw_adv * om_old[1:-1]
                Thm_dag = Thm_k + dt_ac * (-div_h_Thm - (fTh_z_old[1:] - fTh_z_old[:-1]) + tend_Thm_slow)

                p_dag = pres_s + dp_dThm_s * (Thm_dag - Thm_s)
                rho_k = m_k / dz_c
                rho_dag = m_dag / dz_c
                rtot_k_w = 0.5 * (rho_k[:-1] * q_load[:-1] + rho_k[1:] * q_load[1:])
                rtot_dag_w = 0.5 * (rho_dag[:-1] * q_load[:-1] + rho_dag[1:] * q_load[1:])

                p_blend = (1.0 - beta_hevi) * p_k + beta_hevi * p_dag
                rtot_blend_w = (1.0 - beta_hevi) * rtot_k_w + beta_hevi * rtot_dag_w
                nh_imbal = (p_blend[1:] - p_blend[:-1]) / dz_w_int + rtot_blend_w * C.GRAVITY

                fz_phys_k = rho_dw * w_k[1:-1]
                rhs_om = (
                    -rho_dw * (udotz_next - udotz_k)
                    + dt_ac * (rho_dw * tend_w_slow - (rho_dw / rtot_w) * nh_imbal - sponge_w * fz_phys_k)
                )
                dom = solve_tridiagonal_batched(dl, diag, du, rhs_om)

                om_new = om_old.clone()
                om_new[1:-1] = om_old[1:-1] + dom

                m_raw = m_dag - beta_hevi * dt_ac * (om_new[1:] - om_old[1:] - (om_new[:-1] - om_old[:-1]))
                dfTh_z = torch.zeros_like(w_k)
                dfTh_z[1:-1] = thm_w * dom
                Thm_raw = Thm_dag - beta_hevi * dt_ac * (dfTh_z[1:] - dfTh_z[:-1])
                low_m = m_raw < 1.0e-5
                m_next = torch.clamp(m_raw, min=1.0e-5)
                th_safe = torch.clamp(Thm_k / torch.clamp(m_k, min=1.0e-5), min=100.0, max=50000.0)
                Thm_next = torch.where(low_m, th_safe * 1.0e-5, torch.clamp(Thm_raw, min=100.0 * m_next, max=50000.0 * m_next))

                w_next = torch.zeros_like(w_k)
                w_next[0] = (((area_e * u_next[0:1] * z0_slope_e)[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c)[0]
                w_next[1:-1] = torch.clamp(udotz_next + om_new[1:-1] / torch.clamp(rho_dw, min=1.0e-8), min=-120.0, max=120.0)

                if stage_idx == 2:
                    uh_accum = uh_accum + uh_k
                    om_accum = om_accum + ((1.0 - beta_hevi) * om_old + beta_hevi * om_new)

                m_k = m_next
                Thm_k = Thm_next
                u_k = u_next
                w_k = w_next
                udotz_k = udotz_next

            m_s = m_k
            Thm_s = Thm_k
            u_s = u_k
            w_s = w_k

        if stage_idx == 2:
            inv_nac = 1.0 / float(n_ac)
            uh_final = uh_accum * inv_nac
            om_final = om_accum * inv_nac

    # Scale-selective O(1)-normalized horizontal 4th-order hyperdiffusion on interior vertical velocity w
    lap2_w_nd = dx2 * compute_scalar_laplacian_cell(mesh, w_s[1:-1])
    lap4_w_raw = compute_scalar_laplacian_cell(mesh, lap2_w_nd)
    if w_s.data_ptr() != state.w.data_ptr():
        w_s[1:-1].add_(lap4_w_raw, alpha=-float(c4_s * dt_dyn * dx2))
    else:
        w_s = torch.cat([w_s[:1], w_s[1:-1] - (c4_s * dt_dyn * dx2) * lap4_w_raw, w_s[-1:]], dim=0)

    if can_use_elem_metal(m_s) and m_s.shape == dz_c.shape == Thm_s.shape:
        state.rho_d, state.theta_m = dispatch_scvt_post_rho_thm_metal(m_s, dz_c, Thm_s)
    else:
        state.rho_d = m_s / dz_c
        state.theta_m = Thm_s / m_s
    state.u_edge = u_s
    state.w = w_s

    return uh_final, om_final


# ---------------------------------------------------------------------------
# 5. Held & Suarez (1994) Global Benchmark Forcing
# ---------------------------------------------------------------------------
def compute_held_suarez_forcing(
    state: GlobalAtmosState,
    mesh: SCVTMesh,
    return_xyz: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Held & Suarez (1994, BAMS, 75, Eqs. 1-4) `(du_dt, dtheta_m_dt)`.

    When `return_xyz=False` (default), returns `(du_edge_dt [Nz, N_edges], dtheta_m_dt)`.
    When `return_xyz=True`, returns `(du_xyz_dt [3, Nz, N_cells], dtheta_m_dt)`.
    """
    pres, exner, temp = diagnose_pressure_temperature(state.rho_d, state.theta_m, state.q_v)
    dz0 = state.z_c[0] - state.z_w[0]
    p_sfc = pres[0] + C.GRAVITY * state.rho_d[0] * (1.0 + state.q_v[0]) * dz0
    sigma = torch.clamp(pres / p_sfc.unsqueeze(0), 0.0, 1.0)

    # Boundary-layer Rayleigh drag below sigma_b = 0.7 (k_f = 1 day^-1)
    kf = 1.0 / C.SECONDS_PER_DAY
    kv_cell = kf * torch.clamp((sigma - 0.7) / (1.0 - 0.7), min=0.0)
    if return_xyz:
        if getattr(state, "u_xyz", None) is not None:
            u_xyz_cur = state.u_xyz
        else:
            from aoba.scvt_ac_grid import reconstruct_xyz_from_edges

            u_xyz_cur = reconstruct_xyz_from_edges(mesh, state.u_edge)
        du_hs = -kv_cell.unsqueeze(0) * u_xyz_cur
    else:
        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        kv_edge = 0.5 * (kv_cell[:, c0] + kv_cell[:, c1])
        du_hs = -kv_edge * state.u_edge

    # Newtonian thermal relaxation toward T_eq(lat, p) (k_a = 1/40 d^-1, k_s = 1/4 d^-1)
    lat = mesh.lat_cell.unsqueeze(0)
    sin2 = torch.sin(lat) ** 2
    cos2 = torch.cos(lat) ** 2
    cos4 = cos2 * cos2

    ka = 1.0 / (40.0 * C.SECONDS_PER_DAY)
    ks = 1.0 / (4.0 * C.SECONDS_PER_DAY)
    kt = ka + (ks - ka) * torch.clamp((sigma - 0.7) / (1.0 - 0.7), min=0.0) * cos4

    p_norm = torch.clamp(pres / C.P_REF, min=1.0e-8)
    theta_eq_raw = 315.0 - 60.0 * sin2 - 10.0 * torch.log(p_norm) * cos2
    t_eq = torch.clamp(theta_eq_raw * exner, min=200.0)
    theta_eq = (t_eq / exner) * (1.0 + C.RV_OVER_RD * state.q_v)

    dtheta_hs = -kt * (state.theta_m - theta_eq)
    return du_hs, dtheta_hs
