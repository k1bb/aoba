"""SCVT Voronoi 3D-Cartesian A-Grid & Helmholtz-Coupled A-C Grid Dynamical Cores.

Extends AOBA's global nonhydrostatic SCVT atmospheric host dynamical core (`scvt_dynamics.py`)
with three selectable horizontal velocity staggerings sharing the same conservative Voronoi
thermodynamic/tracer finite volumes (`rho_d`, `theta_m`, `w`, `q_*`) and Zalesak FCT transport:

1. ``"c"`` — Standard MPAS/ICON-IAP Voronoi C-grid with skew-symmetric TRiSK Coriolis/vorticity
   (`Arakawa & Lamb, 1977`; `Ringler et al., 2010`; `Skamarock et al., 2012`). Bit-for-bit
   identical to baseline AOBA.
2. ``"a"`` — Collocated cell-centered 3D Earth-centered tangent Cartesian A-grid velocity
   ``u_xyz [3, Nz, N_cells]`` (`u_xyz . r_cell == 0`, pole-singularity-free `Tomita & Satoh, 2004`)
   coupled with compact Rhie & Chow (1983) / Ullrich et al. (2017) edge pressure-gradient damping
   in the acoustic mass flux to suppress hexagonal/Voronoi 2-dx pressure checkerboard modes while
   eliminating cell-to-edge interpolation loss on CRM/MYNN/surface-flux momentum tendencies.
3. ``"ac"`` — **Helmholtz-Coupled A–C Grid Scheme**, the unstructured Voronoi + column-physics
   counterpart to the auxiliary dual-velocity C–D grid of `Lin & Rood (1997)` and `Adcroft, Hill,
   & Marshall (1999)` (see also `Randall, 1994`; `McGregor, 2005`; `Thuburn & Cotter, 2012`;
   `Weller et al., 2012`; `Eldred et al., 2018`):
   - **C-grid (`u_edge`, N_edges DOFs)** governs the irrotational/divergent acoustic-gravity &
     equatorial Kelvin-wave subspace and supplies the exact conservative face dry-mass flux
     ``uh_edge`` for Zalesak FCT with zero pressure checkerboard.
   - **A-grid (`u_xyz`, 2*N_cells DOFs)** governs point-local spherical Coriolis ``-f (r x u_xyz)``,
     pentagon-free covariant advection, and lossless direct co-located coupling to column physics
     (`CRM`, `OSSP`, `MYNN`, `surface_flux`, `GWD`).
   - **Discrete Hodge-Consistent Helmholtz Coupling** avoids `McGregor (2005)`'s linear-averaging
     dispersion degeneracy and controls `Weller et al. (2012)`'s dual-triangle spurious Rossby
     branch without disturbing continuity:
     * A -> C rotational coupling ``du_C = -gamma_rot * dx^2 * (d_zeta[v1] - d_zeta[v0]) / dv_edge``
       is an exact discrete curl on Voronoi edges (`div_scvt(du_C) == 0` identically around every
       hexagon and pentagon), relaxing C-grid dual-vertex vorticity onto A-grid vorticity.
     * C -> A divergent coupling ``dU_A = +gamma_div * dx^2 * R_xyz(grad_e(div_A - div_C))`` is a
       discrete gradient relaxing A-grid divergence onto C-grid's checkerboard-free divergence.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
import torch

from aoba import constants as C
from aoba.kernels import solve_tridiagonal_batched
from aoba.scvt_mesh import (
    SCVTMesh,
    project_cell_vectors_to_edges,
    reconstruct_cell_winds,
)

if TYPE_CHECKING:
    from aoba.scvt_dynamics import GlobalAtmosState
    from aoba.vertical_grid import VerticalGrid


VALID_ATMOS_GRID_MODES: tuple[str, ...] = ("c", "a", "ac")


def normalize_atmos_grid_mode(mode: str | None) -> str:
    """Normalize user/TOML atmospheric horizontal grid mode string to ``'c'``, ``'a'``, or ``'ac'``."""
    if mode is None:
        return "c"
    key = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("c", "c_grid", "cgrid", "trisk"):
        return "c"
    if key in ("a", "a_grid", "agrid"):
        return "a"
    if key in (
        "ac",
        "a_c",
        "a+c",
        "ac_grid",
        "a_c_grid",
        "a+c_grid",
        "ac_dual",
        "ac_helmholtz",
        "ac_sm",
        "a+c_sm",
    ):
        return "ac"
    raise ValueError(
        f"Invalid atmos_grid_mode={mode!r}; expected one of 'c' (C-grid), 'a' (A-grid), or 'ac' (Helmholtz-coupled A-C grid)."
    )


# ---------------------------------------------------------------------------
# 1. Singularity-Free 3D Spherical Tangent Basis & Cell <-> Edge Operators
# ---------------------------------------------------------------------------
def get_scvt_agrid_basis(
    mesh: SCVTMesh,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(e_east_cell, e_north_cell, r_cell, n_xyz_edge)` on `mesh` device/dtype.

    Shapes
    ------
    - ``e_east_cell``  : ``[3, n_cells]`` unit local eastward tangent vector
    - ``e_north_cell`` : ``[3, n_cells]`` unit local northward tangent vector
    - ``r_cell``       : ``[3, n_cells]`` unit outward radial vector (`xyz_cell.T`)
    - ``n_xyz_edge``   : ``[3, n_edges]`` unit 3D edge normal at edge midpoint (`c0 -> c1`)
    """
    dev = mesh.xyz_cell.device
    dtype = mesh.xyz_cell.dtype
    cache_key = (dev, dtype, int(mesh.xyz_cell.data_ptr()))
    cached = getattr(mesh, "_agrid_basis_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2], cached[3], cached[4]

    r_cell = mesh.xyz_cell.transpose(0, 1).to(device=dev, dtype=dtype).contiguous()
    r_norm = torch.clamp(torch.sqrt((r_cell * r_cell).sum(dim=0, keepdim=True)), min=1.0e-12)
    r_cell = (r_cell / r_norm).contiguous()

    lon_c = mesh.lon_cell.to(device=dev, dtype=dtype)
    lat_c = mesh.lat_cell.to(device=dev, dtype=dtype)
    sin_lon_c, cos_lon_c = torch.sin(lon_c), torch.cos(lon_c)
    sin_lat_c, cos_lat_c = torch.sin(lat_c), torch.cos(lat_c)

    e_east_cell = torch.stack(
        [-sin_lon_c, cos_lon_c, torch.zeros_like(lon_c)],
        dim=0,
    ).contiguous()
    e_north_cell = torch.stack(
        [-sin_lat_c * cos_lon_c, -sin_lat_c * sin_lon_c, cos_lat_c],
        dim=0,
    ).contiguous()

    lon_e = mesh.lon_edge.to(device=dev, dtype=dtype)
    lat_e = mesh.lat_edge.to(device=dev, dtype=dtype)
    sin_lon_e, cos_lon_e = torch.sin(lon_e), torch.cos(lon_e)
    sin_lat_e, cos_lat_e = torch.sin(lat_e), torch.cos(lat_e)
    e_east_e = torch.stack([-sin_lon_e, cos_lon_e, torch.zeros_like(lon_e)], dim=0)
    e_north_e = torch.stack([-sin_lat_e * cos_lon_e, -sin_lat_e * sin_lon_e, cos_lat_e], dim=0)

    en_e = mesh.east_normal_edge.to(device=dev, dtype=dtype).unsqueeze(0)
    nn_e = mesh.north_normal_edge.to(device=dev, dtype=dtype).unsqueeze(0)
    n_raw = en_e * e_east_e + nn_e * e_north_e
    n_norm = torch.clamp(torch.sqrt((n_raw * n_raw).sum(dim=0, keepdim=True)), min=1.0e-12)
    n_xyz_edge = (n_raw / n_norm).contiguous()

    setattr(mesh, "_agrid_basis_cache", (cache_key, e_east_cell, e_north_cell, r_cell, n_xyz_edge))
    return e_east_cell, e_north_cell, r_cell, n_xyz_edge


def _expand_cell_basis(basis_3n: torch.Tensor, target_ndim: int) -> torch.Tensor:
    """Broadcast `[3, n_cells]` basis tensor to `[3, 1, ..., n_cells]` matching `target_ndim`."""
    out = basis_3n
    while out.ndim < target_ndim:
        out = out.unsqueeze(1)
    return out


def project_tangent_xyz(mesh: SCVTMesh, v_xyz: torch.Tensor) -> torch.Tensor:
    """Project 3D Cartesian vector `v_xyz [3, ..., n_cells]` onto spherical tangent plane `v . r == 0`."""
    _, _, r_cell, _ = get_scvt_agrid_basis(mesh)
    r_v = _expand_cell_basis(r_cell, v_xyz.ndim)
    v_rad = (v_xyz * r_v).sum(dim=0, keepdim=True)
    return v_xyz - v_rad * r_v


def cell_winds_to_xyz(
    mesh: SCVTMesh,
    u_east: torch.Tensor,
    v_north: torch.Tensor,
) -> torch.Tensor:
    """Isometrically map cell-centered `(u_east, v_north) [..., n_cells]` to `u_xyz [3, ..., n_cells]`."""
    e_east, e_north, _, _ = get_scvt_agrid_basis(mesh)
    target_ndim = u_east.ndim + 1
    ee = _expand_cell_basis(e_east, target_ndim)
    en = _expand_cell_basis(e_north, target_ndim)
    return u_east.unsqueeze(0) * ee + v_north.unsqueeze(0) * en


def xyz_to_cell_winds(
    mesh: SCVTMesh,
    u_xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Isometrically map `u_xyz [3, ..., n_cells]` back to `(u_east, v_north) [..., n_cells]`."""
    e_east, e_north, _, _ = get_scvt_agrid_basis(mesh)
    ee = _expand_cell_basis(e_east, u_xyz.ndim)
    en = _expand_cell_basis(e_north, u_xyz.ndim)
    u_east = (u_xyz * ee).sum(dim=0)
    v_north = (u_xyz * en).sum(dim=0)
    return u_east, v_north


def project_xyz_to_edges(mesh: SCVTMesh, u_xyz: torch.Tensor) -> torch.Tensor:
    """Project cell-centered 3D tangent vectors `u_xyz [3, ..., n_cells]` onto edge normals `[..., n_edges]`."""
    _, _, _, n_xyz_edge = get_scvt_agrid_basis(mesh)
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    u_mid = 0.5 * (u_xyz[..., c0] + u_xyz[..., c1])
    ne_v = _expand_cell_basis(n_xyz_edge, u_mid.ndim)
    return (u_mid * ne_v).sum(dim=0)


def reconstruct_xyz_from_edges(mesh: SCVTMesh, u_edge: torch.Tensor) -> torch.Tensor:
    """Perot (2000) / Green-Gauss vector reconstruction from `u_edge [..., n_edges]` to `u_xyz [3, ..., n_cells]`."""
    _, _, _, n_xyz_edge = get_scvt_agrid_basis(mesh)
    w_n = mesh.area_edge.unsqueeze(0) * n_xyz_edge  # [3, n_edges]
    wn_v = _expand_cell_basis(w_n, u_edge.ndim + 1)
    ue_vec = u_edge.unsqueeze(0) * wn_v             # [3, ..., n_edges]
    idx = mesh.edges_on_cell                        # [n_cells, 6]
    active = (mesh.edge_sign_on_cell != 0.0).to(u_edge.dtype)
    raw_xyz = (ue_vec[..., idx] * active).sum(dim=-1) / mesh.area_cell
    return project_tangent_xyz(mesh, raw_xyz)


def coriolis_xyz_cell(mesh: SCVTMesh, u_xyz: torch.Tensor) -> torch.Tensor:
    """Exact point-local spherical Coriolis acceleration `-f_cell * (r_cell x u_xyz)` `[3, ..., n_cells]`.

    Satisfies `u_xyz . coriolis == 0` (exact zero kinetic energy generation) and
    `r_cell . coriolis == 0` (strictly tangent to sphere, free of polar singularities).
    """
    _, _, r_cell, _ = get_scvt_agrid_basis(mesh)
    r_v = _expand_cell_basis(r_cell, u_xyz.ndim)
    rx, ry, rz = r_v[0], r_v[1], r_v[2]
    ux, uy, uz = u_xyz[0], u_xyz[1], u_xyz[2]
    r_cross_u = torch.stack(
        [ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux],
        dim=0,
    )
    f_v = mesh.f_cell
    while f_v.ndim < u_xyz.ndim - 1:
        f_v = f_v.unsqueeze(0)
    return -(f_v.unsqueeze(0) * r_cross_u)


# ---------------------------------------------------------------------------
# 2. Mode-Aware GlobalAtmosState Wind Accessors & State Initializers
# ---------------------------------------------------------------------------
def ensure_atmos_grid_state(mesh: SCVTMesh, atmos: "GlobalAtmosState", mode: str | None = None) -> str:
    """Ensure `atmos.grid_mode` and `atmos.u_xyz` match the requested mode (`'c'`, `'a'`, `'ac'`)."""
    eff_mode = normalize_atmos_grid_mode(mode if mode is not None else getattr(atmos, "grid_mode", "c"))
    atmos.grid_mode = eff_mode
    if eff_mode in ("a", "ac"):
        if getattr(atmos, "u_xyz", None) is None:
            atmos.u_xyz = reconstruct_xyz_from_edges(mesh, atmos.u_edge)
    else:
        atmos.u_xyz = None
    return eff_mode


def get_atmos_cell_winds(
    mesh: SCVTMesh,
    atmos: "GlobalAtmosState",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cell-center `(u_east, v_north) [Nz, N_cells]` losslessly in `'a'`/`'ac'` or via Perot in `'c'`."""
    mode = normalize_atmos_grid_mode(getattr(atmos, "grid_mode", "c"))
    if mode in ("a", "ac") and getattr(atmos, "u_xyz", None) is not None:
        return xyz_to_cell_winds(mesh, atmos.u_xyz)
    return reconstruct_cell_winds(mesh, atmos.u_edge)


def add_atmos_cell_wind_increment(
    mesh: SCVTMesh,
    atmos: "GlobalAtmosState",
    du_east: torch.Tensor,
    dv_north: torch.Tensor,
    dt: float = 1.0,
) -> None:
    """Apply cell-centered physics wind tendency `(du_east, dv_north)` over `dt` respecting `atmos.grid_mode`."""
    mode = normalize_atmos_grid_mode(getattr(atmos, "grid_mode", "c"))
    if mode == "c":
        du_e = project_cell_vectors_to_edges(mesh, du_east, dv_north)
        atmos.u_edge = atmos.u_edge + float(dt) * du_e
        return

    ensure_atmos_grid_state(mesh, atmos, mode)
    assert atmos.u_xyz is not None
    d_xyz = cell_winds_to_xyz(mesh, du_east, dv_north)
    atmos.u_xyz = project_tangent_xyz(mesh, atmos.u_xyz + float(dt) * d_xyz)
    if mode == "a":
        atmos.u_edge = project_xyz_to_edges(mesh, atmos.u_xyz)
    else:
        # In the Helmholtz-coupled A-C grid ("ac"), apply the lossless increment directly to A-grid `u_xyz`
        # and add the projected tendency increment to C-grid `u_edge` without overwriting C-grid divergence.
        atmos.u_edge = atmos.u_edge + float(dt) * project_xyz_to_edges(mesh, d_xyz)


# ---------------------------------------------------------------------------
# 3. Shared A-Grid Covariant Operators & Vertical Molecular Viscosity Helper
# ---------------------------------------------------------------------------
def apply_molecular_viscosity_u_xyz(
    u_xyz: torch.Tensor,
    rho_d: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    temp_c: torch.Tensor,
    dt: float,
    mesh: SCVTMesh,
    k_start: int = 0,
) -> torch.Tensor:
    """Implicit conservation-preserving upper-mesosphere molecular viscosity on cell-centered `u_xyz`."""
    nz, nc = rho_d.shape
    if nz < 3:
        return u_xyz
    ks = max(0, min(int(k_start), nz - 3))
    rho_s = rho_d[ks:]
    dz_s = dz_c[ks:]
    z_s = z_c[ks:]
    t_safe = torch.clamp(temp_c[ks:], min=110.0, max=350.0)
    mu_dyn = 1.458e-6 * torch.pow(t_safe, 1.5) / (t_safe + 110.4)
    w_mol_c = torch.sigmoid((z_s * 1.0e-3 - 62.0) / 4.0)
    nu_c = torch.clamp(mu_dyn / torch.clamp(rho_s, min=1.0e-7), max=40.0) * w_mol_c

    dm = torch.clamp(rho_s * dz_s, min=1.0e-7)
    rho_int = 0.5 * (rho_s[:-1] + rho_s[1:])
    k_int = 0.5 * (nu_c[:-1] + nu_c[1:])
    dz_int = torch.clamp(0.5 * (dz_s[:-1] + dz_s[1:]), min=10.0)
    c_int = float(dt) * (rho_int * k_int / dz_int)  # [nz_s-1, nc]
    inv_dm = 1.0 / dm

    nz_s = int(rho_s.shape[0])
    q = u_xyz[:, ks:, :].permute(1, 0, 2).reshape(nz_s, 3 * nc)
    c_rep = c_int.repeat(1, 3)
    idm_rep = inv_dm.repeat(1, 3)

    dl = torch.zeros_like(q)
    du = torch.zeros_like(q)
    diag = torch.ones_like(q)
    rhs = torch.zeros_like(q)
    flux0 = c_rep * (q[1:] - q[:-1])
    dl[1:] = -c_rep * idm_rep[1:]
    du[:-1] = -c_rep * idm_rep[:-1]
    diag[:-1] = diag[:-1] + c_rep * idm_rep[:-1]
    diag[1:] = diag[1:] + c_rep * idm_rep[1:]
    rhs[:-1] = rhs[:-1] + flux0 * idm_rep[:-1]
    rhs[1:] = rhs[1:] - flux0 * idm_rep[1:]

    dq = solve_tridiagonal_batched(dl, diag, du, rhs)
    u_top = project_tangent_xyz(mesh, (q + dq).reshape(nz_s, 3, nc).permute(1, 0, 2).contiguous())
    if ks == 0:
        return u_top
    return torch.cat([u_xyz[:, :ks, :], u_top], dim=1)


def _compute_agrid_slow_tendencies(
    mesh: SCVTMesh,
    u_xyz_s: torch.Tensor,
    u_face_s: torch.Tensor,
    w_tilde_s: torch.Tensor,
    dz_w_int: torch.Tensor,
    visc_u_xyz: torch.Tensor,
    du_ext_xyz: torch.Tensor,
    dtau: float,
) -> torch.Tensor:
    """Compute covariant 3D spherical A-grid horizontal + vertical advection, Coriolis, & viscosity."""
    from aoba.scvt_dynamics import compute_scvt_divergence

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]

    # 1. Upwind-biased flux-difference covariant 3D horizontal advection (Tomita & Satoh, 2004, Eq. 19)
    sgn_uf = torch.sign(u_face_s).unsqueeze(0)
    u_xyz_e = 0.5 * (u_xyz_s[:, :, c0] + u_xyz_s[:, :, c1]) - 0.125 * sgn_uf * (
        u_xyz_s[:, :, c1] - u_xyz_s[:, :, c0]
    )
    nz = int(u_face_s.shape[0])
    ne = int(u_face_s.shape[1])
    nc = int(u_xyz_s.shape[2])
    flx_3nz = (u_face_s.unsqueeze(0) * u_xyz_e).reshape(3 * nz, ne)
    div_u_u = compute_scvt_divergence(mesh, flx_3nz).reshape(3, nz, nc)
    div_uf = compute_scvt_divergence(mesh, u_face_s).unsqueeze(0)
    adv_h_xyz = -project_tangent_xyz(mesh, div_u_u - u_xyz_s * div_uf)

    # 2. Upwind-biased CFL-bounded vertical momentum advection at cell centers
    cfl_z = torch.abs(w_tilde_s) * (dtau / torch.clamp(dz_w_int, min=1.0))
    wt_eff = w_tilde_s / torch.clamp(cfl_z / 0.40, min=1.0)
    beta_upw = torch.clamp(0.35 + 1.5 * cfl_z, max=1.0)
    du_dz_int = (u_xyz_s[:, 1:, :] - u_xyz_s[:, :-1, :]) / dz_w_int.unsqueeze(0)
    wt_3 = wt_eff.unsqueeze(0)
    bu_3 = beta_upw.unsqueeze(0)
    vadv_up = -0.5 * (wt_3 - bu_3 * torch.abs(wt_3)) * du_dz_int
    vadv_dn = -0.5 * (wt_3 + bu_3 * torch.abs(wt_3)) * du_dz_int
    z_row = torch.zeros_like(u_xyz_s[:, 0:1, :])
    vadv_xyz = torch.cat([vadv_up, z_row], dim=1) + torch.cat([z_row, vadv_dn], dim=1)

    # 3. Exact point-local spherical Coriolis acceleration `-f_cell * (r_cell x u_xyz)`
    cor_xyz = coriolis_xyz_cell(mesh, u_xyz_s)

    return project_tangent_xyz(mesh, adv_h_xyz + vadv_xyz + cor_xyz + visc_u_xyz + du_ext_xyz)


def _compute_agrid_viscosity_xyz(
    mesh: SCVTMesh,
    u0_xyz: torch.Tensor,
    dx2: float,
    c_div: float,
    c4_u: float,
    c4_div: float,
) -> torch.Tensor:
    """Scale-selective 4th-order biharmonic & divergent damping on `u0_xyz [3, Nz, N_cells]`."""
    from aoba.scvt_dynamics import compute_scalar_laplacian_cell, compute_scvt_divergence

    nz = int(u0_xyz.shape[1])
    nc = int(u0_xyz.shape[2])
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)

    lap2_raw = dx2 * compute_scalar_laplacian_cell(mesh, u0_xyz.reshape(3 * nz, nc)).reshape(3, nz, nc)
    lap2_tan = project_tangent_xyz(mesh, lap2_raw)
    lap4_raw = dx2 * compute_scalar_laplacian_cell(mesh, lap2_tan.reshape(3 * nz, nc)).reshape(3, nz, nc)
    lap4_tan = project_tangent_xyz(mesh, lap4_raw)

    u0_edge_proj = project_xyz_to_edges(mesh, u0_xyz)
    div_u0 = compute_scvt_divergence(mesh, u0_edge_proj)
    grad_div_e = (div_u0[:, c1] - div_u0[:, c0]) / dc_e
    lap2_div_nd = dx2 * compute_scalar_laplacian_cell(mesh, div_u0)
    grad_lap2_div_e = dx2 * ((lap2_div_nd[:, c1] - lap2_div_nd[:, c0]) / dc_e)
    visc_div_xyz = reconstruct_xyz_from_edges(mesh, (c_div * dx2) * grad_div_e - c4_div * grad_lap2_div_e)
    return project_tangent_xyz(mesh, visc_div_xyz - c4_u * lap4_tan)


# ---------------------------------------------------------------------------
# 4. Pure SCVT Voronoi A-Grid RK3-HEVI Dynamical Step ("a")
# ---------------------------------------------------------------------------
def step_scvt_agrid_rk3_hevi(
    state: "GlobalAtmosState",
    mesh: SCVTMesh,
    vgrid: "VerticalGrid",
    dt_dyn: float,
    beta_hevi: float = 0.60,
    du_phys_edge: torch.Tensor | None = None,
    dtheta_m_phys: torch.Tensor | None = None,
    du_phys_xyz: torch.Tensor | None = None,
    alpha_rc: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance global SCVT A-grid state `(rho_d, u_xyz, w, theta_m)` with Rhie-Chow acoustic fluxes."""
    from aoba.scvt_dynamics import compute_scalar_laplacian_cell, compute_scvt_divergence

    ensure_atmos_grid_state(mesh, state, "a")
    assert state.u_xyz is not None

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    area_e = mesh.area_edge.unsqueeze(0)
    area_c = mesh.area_cell.unsqueeze(0)
    dz_c = state.dz_c
    dz_w_int = state.z_c[1:] - state.z_c[:-1]
    zw_slope_e = (state.z_w[1:-1, c1] - state.z_w[1:-1, c0]) / dc_e
    z0_slope_e = (state.z_w[0:1, c1] - state.z_w[0:1, c0]) / dc_e
    valid_ce = (mesh.edge_sign_on_cell != 0.0).to(state.rho_d.dtype)

    sponge_w = vgrid.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vgrid.sponge_c.unsqueeze(1)

    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    inv_dt = 1.0 / max(dt_dyn, 1.0)
    dx2 = dx_min * dx_min
    c_div = 0.002 * inv_dt
    c4_u = 0.0002 * inv_dt
    c4_div = 0.0018 * inv_dt
    c4_s = 0.0010 * inv_dt

    m0 = state.rho_d * dz_c
    Thm0 = m0 * state.theta_m
    u0_xyz = project_tangent_xyz(mesh, state.u_xyz)
    u0_rc = project_xyz_to_edges(mesh, u0_xyz)
    w0 = state.w
    q_load = 1.0 + state.q_n + state.q_p

    visc_u_xyz = _compute_agrid_viscosity_xyz(mesh, u0_xyz, dx2, c_div, c4_u, c4_div)
    m0_e = 0.5 * (m0[:, c0] + m0[:, c1])
    lap2_th_nd = dx2 * compute_scalar_laplacian_cell(mesh, state.theta_m)
    flx_th4 = (c4_s * dx2) * m0_e * ((lap2_th_nd[:, c1] - lap2_th_nd[:, c0]) / dc_e)
    visc_Thm = -compute_scvt_divergence(mesh, flx_th4)

    if du_phys_xyz is not None:
        du_ext_xyz = project_tangent_xyz(mesh, du_phys_xyz)
    elif du_phys_edge is not None:
        du_ext_xyz = reconstruct_xyz_from_edges(mesh, du_phys_edge)
    else:
        du_ext_xyz = torch.zeros_like(u0_xyz)
    dThm_ext = (m0 * dtheta_m_phys) if dtheta_m_phys is not None else torch.zeros_like(Thm0)
    tend_Thm_slow = visc_Thm + dThm_ext

    m_s = m0
    Thm_s = Thm0
    u_xyz_s = u0_xyz
    u_rc_s = u0_rc
    w_s = w0
    uh_final = u0_rc
    om_final = w0
    gamma = C.GAMMA_D
    dt_ac_max = min(max(0.16 * dx_min / 350.0, 1.0), 300.0)
    udotz0 = torch.zeros_like(w0[1:-1])

    for stage_idx, dtau in enumerate((dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)):
        rho_s = m_s / dz_c
        thm_s = Thm_s / torch.clamp(m_s, min=1.0e-6)
        pres_s = C.P_REF * torch.pow(torch.clamp(C.R_D * (Thm_s / dz_c) / C.P_REF, min=1.0e-7), gamma)
        dp_dThm_s = gamma * pres_s / torch.clamp(Thm_s, min=1.0e-6)
        rtot_s = rho_s * q_load

        u_face_s = project_xyz_to_edges(mesh, u_xyz_s)
        m_edge = 0.5 * (m_s[:, c0] + m_s[:, c1])
        thm_e = 0.5 * (thm_s[:, c0] + thm_s[:, c1]) - 0.15 * torch.sign(u_rc_s) * (thm_s[:, c1] - thm_s[:, c0])
        rtot_e = torch.clamp(0.5 * (rtot_s[:, c0] + rtot_s[:, c1]), min=1.0e-8)
        dz_10 = state.z_c[:, c1] - state.z_c[:, c0]
        a0 = -0.5 * (rtot_s[:, c0] * C.GRAVITY / torch.clamp(pres_s[:, c0], min=1.0e-3)) * dz_10
        a1 = +0.5 * (rtot_s[:, c1] * C.GRAVITY / torch.clamp(pres_s[:, c1], min=1.0e-3)) * dz_10
        e0 = torch.expm1(a0)
        e1 = torch.expm1(a1)
        fac_z0 = 1.0 + 0.5 * (e1 + e0)
        fac_z1 = e1 - e0

        u_int_e = 0.5 * (u_rc_s[:-1] + u_rc_s[1:])
        uz_edge = area_e * u_int_e * zw_slope_e
        u_dot_gradz_s = (uz_edge[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c
        if stage_idx == 0:
            udotz0 = u_dot_gradz_s

        w_tilde_s = w_s[1:-1] - u_dot_gradz_s
        tend_u_xyz_slow = _compute_agrid_slow_tendencies(
            mesh, u_xyz_s, u_face_s, w_tilde_s, dz_w_int, visc_u_xyz, du_ext_xyz, dtau,
        )

        w_int_s = w_s[1:-1]
        w_c0 = w_int_s[:, c0]
        w_c1 = w_int_s[:, c1]
        w_e = 0.5 * (w_c0 + w_c1) - 0.125 * torch.sign(u_int_e) * (w_c1 - w_c0)
        div_uw = compute_scvt_divergence(mesh, u_int_e * w_e)
        div_u_w = compute_scvt_divergence(mesh, u_int_e)
        adv_w_h = -div_uw + w_int_s * div_u_w
        dw_dz_dn = (w_int_s - w_s[:-2]) / dz_c[:-1]
        dw_dz_up = (w_s[2:] - w_int_s) / dz_c[1:]
        wp_w = torch.clamp(w_tilde_s, min=0.0)
        wn_w = torch.clamp(w_tilde_s, max=0.0)
        wp_w_eff = wp_w / torch.clamp(wp_w * (dtau / 0.45) / dz_c[:-1], min=1.0)
        wn_w_eff = wn_w / torch.clamp((-wn_w) * (dtau / 0.45) / dz_c[1:], min=1.0)
        tend_w_slow = adv_w_h - (wp_w_eff * dw_dz_dn + wn_w_eff * dw_dz_up)

        n_ac = max(1, int(math.ceil(dtau / dt_ac_max)))
        dt_ac = dtau / float(n_ac)

        rho_dw = 0.5 * (rho_s[:-1] + rho_s[1:])
        rtot_w = torch.clamp(0.5 * (rtot_s[:-1] + rtot_s[1:]), min=1.0e-8)
        thm_w = 0.5 * (thm_s[:-1] + thm_s[1:])
        fac_p = ((beta_hevi * dt_ac) ** 2) * (rho_dw / (rtot_w * dz_w_int))
        fac_g = ((beta_hevi * dt_ac) ** 2) * (0.5 * C.GRAVITY * (rho_dw / rtot_w))
        c_dn = dp_dThm_s[:-1]
        c_up = dp_dThm_s[1:]
        diag = torch.clamp(
            1.0 + dt_ac * sponge_w + fac_p * thm_w * (c_up + c_dn)
            + fac_g * (q_load[1:] / dz_c[1:] - q_load[:-1] / dz_c[:-1]),
            min=0.5,
        )
        z_row_w = torch.zeros_like(diag[0:1])
        dl = torch.cat([z_row_w, -fac_p[1:] * c_dn[1:] * thm_w[:-1] + fac_g[1:] * (q_load[1:-1] / dz_c[1:-1])], dim=0)
        du = torch.cat([-fac_p[:-1] * c_up[:-1] * thm_w[1:] - fac_g[:-1] * (q_load[1:-1] / dz_c[1:-1]), z_row_w], dim=0)

        m_k = m0
        Thm_k = Thm0
        u_xyz_k = u0_xyz
        u_rc_k = u0_rc
        w_k = w0
        udotz_k = udotz0
        uh_accum = torch.zeros_like(u0_rc)
        om_accum = torch.zeros_like(w0)
        inv_sp_c = 1.0 / (1.0 + dt_ac * sponge_c)

        for _ in range(n_ac):
            p_k = pres_s + dp_dThm_s * (Thm_k - Thm_s)
            pgf_e = -(fac_z0 * (p_k[:, c1] - p_k[:, c0]) + fac_z1 * (0.5 * (p_k[:, c1] + p_k[:, c0]))) / (rtot_e * dc_e)
            pgf_xyz = reconstruct_xyz_from_edges(mesh, pgf_e)

            u_xyz_next = project_tangent_xyz(
                mesh,
                (u_xyz_k + dt_ac * (tend_u_xyz_slow + pgf_xyz)) * inv_sp_c.unsqueeze(0),
            )
            # Rhie & Chow (1983) / Ullrich et al. (2017) compact pressure-damped face velocity
            u_bar_next = project_xyz_to_edges(mesh, u_xyz_next)
            pgf_bar_e = project_xyz_to_edges(mesh, pgf_xyz)
            u_rc_next = u_bar_next + (float(alpha_rc) * dt_ac * inv_sp_c) * (pgf_e - pgf_bar_e)

            u_int_next = 0.5 * (u_rc_next[:-1] + u_rc_next[1:])
            uz_next = area_e * u_int_next * zw_slope_e
            udotz_next = (uz_next[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c

            uh_k = m_edge * (1.10 * u_rc_next - 0.10 * u_rc_k)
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
                thw_adv[1:-1] = th_c4 - 0.25 * sgn_om * th_d3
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
            m_next = torch.clamp(
                m_dag - beta_hevi * dt_ac * (om_new[1:] - om_old[1:] - (om_new[:-1] - om_old[:-1])),
                min=1.0e-5,
            )
            dfTh_z = torch.zeros_like(w_k)
            dfTh_z[1:-1] = thm_w * dom
            Thm_next = Thm_dag - beta_hevi * dt_ac * (dfTh_z[1:] - dfTh_z[:-1])

            w_next = torch.zeros_like(w_k)
            w_next[0] = (((area_e * u_rc_next[0:1] * z0_slope_e)[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c)[0]
            w_next[1:-1] = udotz_next + om_new[1:-1] / torch.clamp(rho_dw, min=1.0e-8)

            if stage_idx == 2:
                uh_accum = uh_accum + uh_k
                om_accum = om_accum + ((1.0 - beta_hevi) * om_old + beta_hevi * om_new)

            m_k = m_next
            Thm_k = Thm_next
            u_xyz_k = u_xyz_next
            u_rc_k = u_rc_next
            w_k = w_next
            udotz_k = udotz_next

        m_s = m_k
        Thm_s = Thm_k
        u_xyz_s = u_xyz_k
        u_rc_s = u_rc_k
        w_s = w_k
        if stage_idx == 2:
            inv_nac = 1.0 / float(n_ac)
            uh_final = uh_accum * inv_nac
            om_final = om_accum * inv_nac

    lap2_w_nd = dx2 * compute_scalar_laplacian_cell(mesh, w_s[1:-1])
    lap4_w_nd = dx2 * compute_scalar_laplacian_cell(mesh, lap2_w_nd)
    w_s = torch.cat([w_s[:1], w_s[1:-1] - (c4_s * dt_dyn) * lap4_w_nd, w_s[-1:]], dim=0)

    state.rho_d = m_s / dz_c
    state.u_xyz = project_tangent_xyz(mesh, u_xyz_s)
    state.u_edge = u_rc_s
    state.w = w_s
    state.theta_m = Thm_s / m_s
    return uh_final, om_final


# ---------------------------------------------------------------------------
# 5. Helmholtz-Coupled A-C Grid Scheme RK3-HEVI Step ("ac")
# ---------------------------------------------------------------------------
def couple_ac_helmholtz(
    mesh: SCVTMesh,
    u_edge_c: torch.Tensor,
    u_xyz_a: torch.Tensor,
    dt_dyn: float,
    gamma_rot_a_to_c: float = 0.08,
    gamma_div_c_to_a: float = 0.10,
    tau_synoptic_s: float = 21600.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discrete Hodge-consistent Helmholtz coupling between prognostic C-grid and A-grid winds.

    Follows the dual-prognostic-staggering paradigm of `Adcroft, Hill, & Marshall (1999)` while
    replacing uniform velocity relaxation with orthogonal Helmholtz projection (`Thuburn & Cotter, 2012`):

    1. **A -> C Rotational Filter (`du_C_rot`)**:
       Applies the exact discrete edge curl `-(gamma_rot * dx_min^2) * (d_zeta[v1] - d_zeta[v0]) / dv_edge`
       where `d_zeta = zeta(u_C) - zeta(P(u_A))`. By telescoping around every Voronoi polygon boundary
       (`sum_{e in cell i} s_{i,e} * dv_e * (d_zeta[v1] - d_zeta[v0]) / dv_e == 0`), `div_scvt(du_C_rot) == 0`
       identically on every hexagonal and pentagonal cell while damping C-grid's spurious computational
       Rossby modes (`Weller et al., 2012`) toward A-grid's physical `2*N_cells` rotational subspace.
    2. **C -> A Divergent Filter (`dU_A_div`)**:
       Applies the discrete Green-Gauss gradient `+(gamma_div * dx_min^2) * R_xyz(grad_e(div_A - div_C))`,
       relaxing A-grid's divergence toward C-grid's checkerboard-free divergence without modifying curl.
    3. **Long-Wave Synoptic Relaxation**:
       Relaxes synoptic-scale drift over `tau_synoptic_s` using a `2*dx`-filtered Laplacian-smoothed
       increment `(I + 0.08 * dx_min^2 * lap2)(R_xyz(u_C) - u_A)`.
    """
    from aoba.scvt_dynamics import (
        compute_scalar_laplacian_cell,
        compute_scvt_divergence,
        compute_scvt_vorticity,
    )

    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    dx2 = dx_min * dx_min
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    v0 = mesh.verts_on_edge[:, 0]
    v1 = mesh.verts_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    dv_safe = torch.clamp(mesh.dv_edge, min=100.0).unsqueeze(0)

    u_a_tan = project_tangent_xyz(mesh, u_xyz_a)
    u_a_edge = project_xyz_to_edges(mesh, u_a_tan)

    # 1. Exact divergence-free A -> C vorticity coupling
    zeta_c = compute_scvt_vorticity(mesh, u_edge_c)
    zeta_a = compute_scvt_vorticity(mesh, u_a_edge)
    d_zeta = zeta_c - zeta_a
    du_c_rot = -(float(gamma_rot_a_to_c) * dx2) * ((d_zeta[:, v1] - d_zeta[:, v0]) / dv_safe)
    u_c_out = u_edge_c + du_c_rot

    # 2. Curl-free C -> A divergence coupling
    div_c = compute_scvt_divergence(mesh, u_c_out)
    div_a = compute_scvt_divergence(mesh, u_a_edge)
    d_div = div_a - div_c
    grad_ddiv_e = (d_div[:, c1] - d_div[:, c0]) / dc_e
    du_a_div = (float(gamma_div_c_to_a) * dx2) * reconstruct_xyz_from_edges(mesh, grad_ddiv_e)
    u_a_mid = project_tangent_xyz(mesh, u_a_tan + du_a_div)

    # 3. Low-pass synoptic relaxation (2-dx filtered so A-grid shear is preserved)
    u_c_rec = reconstruct_xyz_from_edges(mesh, u_c_out)
    diff_xyz = project_tangent_xyz(mesh, u_c_rec - u_a_mid)
    nz = int(u_a_mid.shape[1])
    nc = int(u_a_mid.shape[2])
    lap_diff = dx2 * compute_scalar_laplacian_cell(mesh, diff_xyz.reshape(3 * nz, nc)).reshape(3, nz, nc)
    diff_smooth = project_tangent_xyz(mesh, diff_xyz + 0.08 * lap_diff)
    alpha_syn = float(dt_dyn) / (max(float(tau_synoptic_s), float(dt_dyn)) + float(dt_dyn))
    u_a_out = project_tangent_xyz(mesh, u_a_mid + alpha_syn * diff_smooth)

    # On-device 0-D RMS velocity difference between C-grid and A-grid [m s^-1] (zero host sync!)
    ac_rms_t = torch.sqrt(torch.mean((u_c_rec - u_a_out) ** 2) + 1.0e-12).detach()
    return u_c_out, u_a_out, ac_rms_t


def step_scvt_ac_rk3_hevi(
    state: "GlobalAtmosState",
    mesh: SCVTMesh,
    vgrid: "VerticalGrid",
    dt_dyn: float,
    beta_hevi: float = 0.60,
    du_phys_edge: torch.Tensor | None = None,
    dtheta_m_phys: torch.Tensor | None = None,
    du_phys_xyz: torch.Tensor | None = None,
    ac_coriolis_blend: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance Helmholtz-coupled A-C grid state (`u_edge`, `u_xyz`) over shared `(rho_d, theta_m, w)`."""
    from aoba.scvt_dynamics import (
        compute_scalar_laplacian_cell,
        compute_scvt_divergence,
        compute_scvt_vorticity,
        compute_vector_laplacian_edge,
    )

    ensure_atmos_grid_state(mesh, state, "ac")
    assert state.u_xyz is not None

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    v0_e = mesh.verts_on_edge[:, 0]
    v1_e = mesh.verts_on_edge[:, 1]
    ep_idx = mesh.trisk_edges
    w_trisk = mesh.trisk_weights.unsqueeze(0)
    dc_e = mesh.dc_edge.unsqueeze(0)
    area_e = mesh.area_edge.unsqueeze(0)
    area_c = mesh.area_cell.unsqueeze(0)

    dz_c = state.dz_c
    dz_w_int = state.z_c[1:] - state.z_c[:-1]
    dz_w_e = 0.5 * (dz_w_int[:, c0] + dz_w_int[:, c1])
    zw_slope_e = (state.z_w[1:-1, c1] - state.z_w[1:-1, c0]) / dc_e
    z0_slope_e = (state.z_w[0:1, c1] - state.z_w[0:1, c0]) / dc_e
    valid_ce = (mesh.edge_sign_on_cell != 0.0).to(state.rho_d.dtype)

    sponge_w = vgrid.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vgrid.sponge_c.unsqueeze(1)

    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    inv_dt = 1.0 / max(dt_dyn, 1.0)
    dx2 = dx_min * dx_min
    c_div = 0.002 * inv_dt
    c4_u = 0.0002 * inv_dt
    c4_div = 0.0018 * inv_dt
    c4_s = 0.0010 * inv_dt

    m0 = state.rho_d * dz_c
    Thm0 = m0 * state.theta_m
    u0_c = state.u_edge
    u0_a = project_tangent_xyz(mesh, state.u_xyz)
    w0 = state.w
    q_load = 1.0 + state.q_n + state.q_p

    lap2_u0, grad_div_u0 = compute_vector_laplacian_edge(mesh, u0_c)
    lap2_u_nd = dx2 * lap2_u0
    lap4_u_nd = dx2 * compute_vector_laplacian_edge(mesh, lap2_u_nd)[0]
    div_u0 = compute_scvt_divergence(mesh, u0_c)
    lap2_div_nd = dx2 * compute_scalar_laplacian_cell(mesh, div_u0)
    grad_lap2_div_nd = dx2 * ((lap2_div_nd[:, c1] - lap2_div_nd[:, c0]) / dc_e)
    visc_u_c = (c_div * dx2) * grad_div_u0 - c4_u * lap4_u_nd - c4_div * grad_lap2_div_nd

    visc_u_a = _compute_agrid_viscosity_xyz(mesh, u0_a, dx2, c_div, c4_u, c4_div)

    m0_e = 0.5 * (m0[:, c0] + m0[:, c1])
    lap2_th_nd = dx2 * compute_scalar_laplacian_cell(mesh, state.theta_m)
    flx_th4 = (c4_s * dx2) * m0_e * ((lap2_th_nd[:, c1] - lap2_th_nd[:, c0]) / dc_e)
    visc_Thm = -compute_scvt_divergence(mesh, flx_th4)

    if du_phys_xyz is not None:
        du_ext_a = project_tangent_xyz(mesh, du_phys_xyz)
        du_ext_c = du_phys_edge if du_phys_edge is not None else project_xyz_to_edges(mesh, du_ext_a)
    elif du_phys_edge is not None:
        du_ext_c = du_phys_edge
        du_ext_a = reconstruct_xyz_from_edges(mesh, du_phys_edge)
    else:
        du_ext_c = torch.zeros_like(u0_c)
        du_ext_a = torch.zeros_like(u0_a)

    dThm_ext = (m0 * dtheta_m_phys) if dtheta_m_phys is not None else torch.zeros_like(Thm0)
    tend_Thm_slow = visc_Thm + dThm_ext

    m_s = m0
    Thm_s = Thm0
    u_c_s = u0_c
    u_a_s = u0_a
    w_s = w0
    uh_final = u0_c
    om_final = w0
    gamma = C.GAMMA_D
    dt_ac_max = min(max(0.16 * dx_min / 350.0, 1.0), 300.0)
    udotz0 = torch.zeros_like(w0[1:-1])
    w_cor_blend = max(0.0, min(float(ac_coriolis_blend), 1.0))

    for stage_idx, dtau in enumerate((dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)):
        rho_s = m_s / dz_c
        thm_s = Thm_s / torch.clamp(m_s, min=1.0e-6)
        pres_s = C.P_REF * torch.pow(torch.clamp(C.R_D * (Thm_s / dz_c) / C.P_REF, min=1.0e-7), gamma)
        dp_dThm_s = gamma * pres_s / torch.clamp(Thm_s, min=1.0e-6)
        rtot_s = rho_s * q_load

        m_edge = 0.5 * (m_s[:, c0] + m_s[:, c1])
        thm_e = 0.5 * (thm_s[:, c0] + thm_s[:, c1]) - 0.15 * torch.sign(u_c_s) * (thm_s[:, c1] - thm_s[:, c0])
        rtot_e = torch.clamp(0.5 * (rtot_s[:, c0] + rtot_s[:, c1]), min=1.0e-8)
        dz_10 = state.z_c[:, c1] - state.z_c[:, c0]
        a0 = -0.5 * (rtot_s[:, c0] * C.GRAVITY / torch.clamp(pres_s[:, c0], min=1.0e-3)) * dz_10
        a1 = +0.5 * (rtot_s[:, c1] * C.GRAVITY / torch.clamp(pres_s[:, c1], min=1.0e-3)) * dz_10
        e0 = torch.expm1(a0)
        e1 = torch.expm1(a1)
        fac_z0 = 1.0 + 0.5 * (e1 + e0)
        fac_z1 = e1 - e0

        u_int_e = 0.5 * (u_c_s[:-1] + u_c_s[1:])
        uz_edge = area_e * u_int_e * zw_slope_e
        u_dot_gradz_s = (uz_edge[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c
        if stage_idx == 0:
            udotz0 = u_dot_gradz_s
        w_tilde_s = w_s[1:-1] - u_dot_gradz_s

        # 1. A-grid velocity slow tendencies (point-local Coriolis + covariant 3D advection + physics)
        u_a_face = project_xyz_to_edges(mesh, u_a_s)
        tend_u_a_slow = _compute_agrid_slow_tendencies(
            mesh, u_a_s, u_a_face, w_tilde_s, dz_w_int, visc_u_a, du_ext_a, dtau,
        )

        # 2. C-grid velocity slow tendencies blended with A-grid's pentagon-free Coriolis/rotational tendency
        zeta_v = compute_scvt_vorticity(mesh, u_c_s)
        eta_v = zeta_v + mesh.f_vert.unsqueeze(0)
        eta_e = 0.5 * (eta_v[:, v0_e] + eta_v[:, v1_e])
        eta_pair = 0.5 * (eta_e.unsqueeze(-1) + eta_e[:, ep_idx])
        rot_acc_c = (w_trisk * eta_pair * u_c_s[:, ep_idx]).sum(dim=-1)
        ke_edge = area_e * (u_c_s * u_c_s)
        ke_cell = 0.5 * (ke_edge[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c
        grad_ke_c = (ke_cell[:, c1] - ke_cell[:, c0]) / dc_e

        wt_e = 0.5 * (w_tilde_s[:, c0] + w_tilde_s[:, c1])
        cfl_z_e = torch.abs(wt_e) * (dtau / torch.clamp(dz_w_e, min=1.0))
        wt_eff_e = wt_e / torch.clamp(cfl_z_e / 0.40, min=1.0)
        beta_upw_e = torch.clamp(0.35 + 1.5 * cfl_z_e, max=1.0)
        du_dz_int = (u_c_s[1:] - u_c_s[:-1]) / dz_w_e
        vadv_up = -0.5 * (wt_eff_e - beta_upw_e * torch.abs(wt_eff_e)) * du_dz_int
        vadv_dn = -0.5 * (wt_eff_e + beta_upw_e * torch.abs(wt_eff_e)) * du_dz_int
        z_row_u = torch.zeros_like(u_c_s[0:1])
        vadv_c = torch.cat([vadv_up, z_row_u], dim=0) + torch.cat([z_row_u, vadv_dn], dim=0)

        tend_a_invisc_edge = project_xyz_to_edges(mesh, tend_u_a_slow - visc_u_a - du_ext_a)
        tend_c_invisc_edge = rot_acc_c - grad_ke_c + vadv_c
        tend_u_c_slow = (
            (1.0 - w_cor_blend) * tend_c_invisc_edge
            + w_cor_blend * tend_a_invisc_edge
            + visc_u_c
            + du_ext_c
        )

        # 3. Shared vertical velocity slow tendency
        w_int_s = w_s[1:-1]
        w_c0 = w_int_s[:, c0]
        w_c1 = w_int_s[:, c1]
        w_e = 0.5 * (w_c0 + w_c1) - 0.125 * torch.sign(u_int_e) * (w_c1 - w_c0)
        div_uw = compute_scvt_divergence(mesh, u_int_e * w_e)
        div_u_w = compute_scvt_divergence(mesh, u_int_e)
        adv_w_h = -div_uw + w_int_s * div_u_w
        dw_dz_dn = (w_int_s - w_s[:-2]) / dz_c[:-1]
        dw_dz_up = (w_s[2:] - w_int_s) / dz_c[1:]
        wp_w = torch.clamp(w_tilde_s, min=0.0)
        wn_w = torch.clamp(w_tilde_s, max=0.0)
        wp_w_eff = wp_w / torch.clamp(wp_w * (dtau / 0.45) / dz_c[:-1], min=1.0)
        wn_w_eff = wn_w / torch.clamp((-wn_w) * (dtau / 0.45) / dz_c[1:], min=1.0)
        tend_w_slow = adv_w_h - (wp_w_eff * dw_dz_dn + wn_w_eff * dw_dz_up)

        n_ac = max(1, int(math.ceil(dtau / dt_ac_max)))
        dt_ac = dtau / float(n_ac)

        rho_dw = 0.5 * (rho_s[:-1] + rho_s[1:])
        rtot_w = torch.clamp(0.5 * (rtot_s[:-1] + rtot_s[1:]), min=1.0e-8)
        thm_w = 0.5 * (thm_s[:-1] + thm_s[1:])
        fac_p = ((beta_hevi * dt_ac) ** 2) * (rho_dw / (rtot_w * dz_w_int))
        fac_g = ((beta_hevi * dt_ac) ** 2) * (0.5 * C.GRAVITY * (rho_dw / rtot_w))
        c_dn = dp_dThm_s[:-1]
        c_up = dp_dThm_s[1:]
        diag = torch.clamp(
            1.0 + dt_ac * sponge_w + fac_p * thm_w * (c_up + c_dn)
            + fac_g * (q_load[1:] / dz_c[1:] - q_load[:-1] / dz_c[:-1]),
            min=0.5,
        )
        z_row_w = torch.zeros_like(diag[0:1])
        dl = torch.cat([z_row_w, -fac_p[1:] * c_dn[1:] * thm_w[:-1] + fac_g[1:] * (q_load[1:-1] / dz_c[1:-1])], dim=0)
        du = torch.cat([-fac_p[:-1] * c_up[:-1] * thm_w[1:] - fac_g[:-1] * (q_load[1:-1] / dz_c[1:-1]), z_row_w], dim=0)

        m_k = m0
        Thm_k = Thm0
        u_c_k = u0_c
        u_a_k = u0_a
        w_k = w0
        udotz_k = udotz0
        uh_accum = torch.zeros_like(u0_c)
        om_accum = torch.zeros_like(w0)
        inv_sp_c = 1.0 / (1.0 + dt_ac * sponge_c)

        for _ in range(n_ac):
            p_k = pres_s + dp_dThm_s * (Thm_k - Thm_s)
            pgf_e = -(fac_z0 * (p_k[:, c1] - p_k[:, c0]) + fac_z1 * (0.5 * (p_k[:, c1] + p_k[:, c0]))) / (rtot_e * dc_e)
            pgf_xyz = reconstruct_xyz_from_edges(mesh, pgf_e)

            u_c_next = (u_c_k + dt_ac * (tend_u_c_slow + pgf_e)) * inv_sp_c
            u_a_next = project_tangent_xyz(
                mesh,
                (u_a_k + dt_ac * (tend_u_a_slow + pgf_xyz)) * inv_sp_c.unsqueeze(0),
            )

            u_int_next = 0.5 * (u_c_next[:-1] + u_c_next[1:])
            uz_next = area_e * u_int_next * zw_slope_e
            udotz_next = (uz_next[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c

            uh_k = m_edge * (1.10 * u_c_next - 0.10 * u_c_k)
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
                thw_adv[1:-1] = th_c4 - 0.25 * sgn_om * th_d3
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
            m_next = torch.clamp(
                m_dag - beta_hevi * dt_ac * (om_new[1:] - om_old[1:] - (om_new[:-1] - om_old[:-1])),
                min=1.0e-5,
            )
            dfTh_z = torch.zeros_like(w_k)
            dfTh_z[1:-1] = thm_w * dom
            Thm_next = Thm_dag - beta_hevi * dt_ac * (dfTh_z[1:] - dfTh_z[:-1])

            w_next = torch.zeros_like(w_k)
            w_next[0] = (((area_e * u_c_next[0:1] * z0_slope_e)[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c)[0]
            w_next[1:-1] = udotz_next + om_new[1:-1] / torch.clamp(rho_dw, min=1.0e-8)

            if stage_idx == 2:
                uh_accum = uh_accum + uh_k
                om_accum = om_accum + ((1.0 - beta_hevi) * om_old + beta_hevi * om_new)

            m_k = m_next
            Thm_k = Thm_next
            u_c_k = u_c_next
            u_a_k = u_a_next
            w_k = w_next
            udotz_k = udotz_next

        m_s = m_k
        Thm_s = Thm_k
        u_c_s = u_c_k
        u_a_s = u_a_k
        w_s = w_k
        if stage_idx == 2:
            inv_nac = 1.0 / float(n_ac)
            uh_final = uh_accum * inv_nac
            om_final = om_accum * inv_nac

    u_c_out, u_a_out, ac_rms_t = couple_ac_helmholtz(mesh, u_c_s, u_a_s, dt_dyn=dt_dyn)

    lap2_w_nd = dx2 * compute_scalar_laplacian_cell(mesh, w_s[1:-1])
    lap4_w_nd = dx2 * compute_scalar_laplacian_cell(mesh, lap2_w_nd)
    w_s = torch.cat([w_s[:1], w_s[1:-1] - (c4_s * dt_dyn) * lap4_w_nd, w_s[-1:]], dim=0)

    state.rho_d = m_s / dz_c
    state.u_edge = u_c_out
    state.u_xyz = u_a_out
    state.w = w_s
    state.theta_m = Thm_s / m_s
    state.ac_diff_rms_t = ac_rms_t
    return uh_final, om_final
