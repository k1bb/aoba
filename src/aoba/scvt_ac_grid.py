"""SCVT Voronoi 3D-Cartesian A-Grid & Helmholtz-Coupled A-C Grid Dynamical Cores.

Extends AOBA's global nonhydrostatic SCVT atmospheric host dynamical core (`scvt_dynamics.py`)
with three selectable horizontal velocity staggerings sharing the same conservative Voronoi
thermodynamic/tracer finite volumes (`rho_d`, `theta_m`, `w`, `q_*`) and Zalesak FCT transport,
with full single-source Metal (`mps`) and CUDA (`cuda` + CUDA Graphs) GPU acceleration:

1. ``"c"`` — Standard MPAS/ICON-IAP Voronoi C-grid with skew-symmetric TRiSK Coriolis/vorticity
   (`Arakawa & Lamb, 1977`; `Ringler et al., 2010`; `Skamarock et al., 2012`). Bit-for-bit
   identical to baseline AOBA.
2. ``"a"`` — Collocated cell-centered 3D Earth-centered tangent Cartesian A-grid velocity
   ``u_xyz [3, Nz, N_cells]`` (`u_xyz . r_cell == 0`, pole-singularity-free `Tomita & Satoh, 2004`)
   with `Peixoto & Barros (2013)` metric-exact `2x2` least-squares edge-to-cell vector
   reconstruction (`recon_w_xyz`, eliminating pentagon grid imprinting to machine precision),
   compact `Rhie & Chow (1983)` / `Ullrich et al. (2017)` edge pressure-gradient damping, and
   metric-exact `ker(P)` checkerboard filtering.
3. ``"ac"`` — **Helmholtz-Coupled A–C Grid Scheme** (`Lin & Rood, 1997`; `Adcroft, Hill, &
   Marshall, 1999`; `Randall, 1994`; `McGregor, 2005`; `Thuburn & Cotter, 2012`; `Weller et al.,
   2012`; `Eldred et al., 2018`) with all single-grid workarounds stripped away:
   - **Zero TRiSK on C-grid**: The 10-edge TRiSK Coriolis/vorticity stencil and C-grid kinetic-energy
     gradient are completely eliminated in ``"ac"`` mode. Point-local spherical Coriolis
     ``-f_cell * (r_cell x u_xyz)`` and covariant 3D momentum advection (transported across cell
     faces by C-grid's mass-consistent normal velocity ``u_edge``) are evaluated cleanly at cell
     centers on ``u_xyz`` alongside lossless co-located column physics (`CRM`, `OSSP`, `MYNN`,
     `surface_flux`, `GWD`), and projected onto edges for fast acoustic-gravity integration.
   - **Closed-Form Acoustic `u_xyz` Advance**: Exploiting exact linearity of `recon_w_xyz` and
     sponge attenuation `alpha_k = 1 / (1 + dt_ac * sponge_c[k])`, ``"ac"`` runs the identical
     register-resident C-grid `scvt_fast_acoustic_metal` loop for `(m, Thm, u_edge, w)` and
     advances `u_xyz` across all `n_ac` acoustic substeps in a single fused GPU kernel launch.
   - **Scale-Selective Dissipation**: C-grid carries divergent damping (`grad_div`, `grad_lap2_div`)
     plus 4th-order TRiSK-free vector hyperviscosity (`lap4_u`), while A-grid carries 4th-order
     tangent biharmonic damping plus reconstructed divergence viscosity and `ker(P)` filtering.
   - **Two-Term Eigenvalue-Matched Hodge-Helmholtz Coupling**:
     * A -> C rotational filter ``du_C = -gamma_rot * dx_min^2 * (d_zeta[v1] - d_zeta[v0]) / dv_e``
       (`gamma_rot = 0.04`) satisfies ``div_scvt(du_C) == 0`` identically around every pentagon and
       hexagon, eliminating `Weller et al. (2012)`'s dual-triangle computational Rossby branch.
     * C -> A divergent filter ``dU_A = +gamma_div * dx_min^2 * R_exact(grad_e(div_A - div_C))``
       (`gamma_div = 0.12`) locks A-grid divergence to C-grid's checkerboard-free divergence.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_crm_metal,
    can_use_elem_metal,
    dispatch_meso_mol_diff_xyz_metal,
    dispatch_scvt_ac_div_couple_cell_metal,
    dispatch_scvt_ac_nullspace_finish_cell_metal,
    dispatch_scvt_ac_pre_rk3_edge_visc_metal,
    dispatch_scvt_ac_reconstruct_comb_cell_metal,
    dispatch_scvt_ac_rk3_stage_prep_metal,
    dispatch_scvt_ac_rot_couple_edge_metal,
    dispatch_scvt_ac_stage_u_xyz_metal,
    dispatch_scvt_agrid_biharm_metal,
    dispatch_scvt_agrid_fast_acoustic_metal,
    get_scvt_ws3_vertical_momentum,
    dispatch_scvt_en_to_xyz_cell_metal,
    dispatch_scvt_fast_acoustic_metal,
    dispatch_scvt_post_rho_thm_metal,
    dispatch_scvt_pre_m_thm_qload_metal,
    dispatch_scvt_project_xyz_metal,
    dispatch_scvt_project_xyz_pair_metal,
    dispatch_scvt_reconstruct_xyz_metal,
    dispatch_scvt_xyz_to_en_cell_metal,
    solve_tridiagonal_batched,
)
from aoba.runtime import can_use_cuda_graph, get_obj_cuda_graph_uid, run_cuda_graph_cached
from aoba.scvt_mesh import (
    SCVTMesh,
    project_cell_vectors_to_edges,
    reconstruct_cell_winds,
)

if TYPE_CHECKING:
    from aoba.scvt_dynamics import GlobalAtmosState
    from aoba.vertical_grid import VerticalGrid


VALID_ATMOS_GRID_MODES: tuple[str, ...] = ("c", "a", "ac")
ALPHA_NULLSPACE_AGRID: float = 0.06
C6_U_AGRID: float = 0.00075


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


def _can_use_xyz_gpu(t: torch.Tensor) -> bool:
    return can_use_elem_metal(t)


def _can_use_hevi_gpu(t: torch.Tensor) -> bool:
    return can_use_crm_metal(t, max_nz=128)


# ---------------------------------------------------------------------------
# 1. Singularity-Free 3D Tangent Basis & Metric-Exact Least-Squares Operators
# ---------------------------------------------------------------------------
def _ensure_scvt_agrid_cpu64(
    mesh: SCVTMesh,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build & cache exact CPU float64 `(e_east_cell, e_north_cell, r_cell, n_xyz_edge, recon_w_xyz)`.

    Always transfers `.detach().cpu()` BEFORE `.to(torch.float64)` so Apple Silicon MPS backends
    (which lack native `float64`) never perform cross-dtype MPS->CPU DMA casts.
    """
    sig = (int(mesh.n_cells), int(mesh.n_edges))
    cached64 = getattr(mesh, "_agrid_basis_cpu64", None)
    if cached64 is not None and cached64[0] == sig and len(cached64) == 6:
        return cached64[1], cached64[2], cached64[3], cached64[4], cached64[5]

    xyz_c64 = mesh.xyz_cell.detach().cpu().to(torch.float64)
    r_cell = xyz_c64.transpose(0, 1).contiguous()
    r_norm = torch.clamp(torch.sqrt((r_cell * r_cell).sum(dim=0, keepdim=True)), min=1.0e-15)
    r_cell = (r_cell / r_norm).contiguous()

    lon_c = mesh.lon_cell.detach().cpu().to(torch.float64)
    lat_c = mesh.lat_cell.detach().cpu().to(torch.float64)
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

    lon_e = mesh.lon_edge.detach().cpu().to(torch.float64)
    lat_e = mesh.lat_edge.detach().cpu().to(torch.float64)
    sin_lon_e, cos_lon_e = torch.sin(lon_e), torch.cos(lon_e)
    sin_lat_e, cos_lat_e = torch.sin(lat_e), torch.cos(lat_e)
    e_east_e = torch.stack([-sin_lon_e, cos_lon_e, torch.zeros_like(lon_e)], dim=0)
    e_north_e = torch.stack([-sin_lat_e * cos_lon_e, -sin_lat_e * sin_lon_e, cos_lat_e], dim=0)

    en_e = mesh.east_normal_edge.detach().cpu().to(torch.float64).unsqueeze(0)
    nn_e = mesh.north_normal_edge.detach().cpu().to(torch.float64).unsqueeze(0)
    n_raw = en_e * e_east_e + nn_e * e_north_e
    n_norm = torch.clamp(torch.sqrt((n_raw * n_raw).sum(dim=0, keepdim=True)), min=1.0e-15)
    n_xyz_edge = (n_raw / n_norm).contiguous()

    idx = mesh.edges_on_cell.detach().cpu().to(torch.int64)
    esgn64 = mesh.edge_sign_on_cell.detach().cpu().to(torch.float64)
    active = (esgn64 != 0.0).to(torch.float64)
    area_e_ce = mesh.area_edge.detach().cpu().to(torch.float64)[idx]
    area_c_col = torch.clamp(mesh.area_cell.detach().cpu().to(torch.float64).unsqueeze(-1), min=1.0)
    w_raw = active * (area_e_ce / area_c_col)

    n_ce = n_xyz_edge[:, idx]
    alpha = (n_ce * e_east_cell.unsqueeze(-1)).sum(dim=0)
    beta = (n_ce * e_north_cell.unsqueeze(-1)).sum(dim=0)

    m11 = (w_raw * alpha * alpha).sum(dim=-1)
    m12 = (w_raw * alpha * beta).sum(dim=-1)
    m22 = (w_raw * beta * beta).sum(dim=-1)
    det = torch.clamp(m11 * m22 - m12 * m12, min=1.0e-15)
    inv11 = (m22 / det).unsqueeze(-1)
    inv12 = (-m12 / det).unsqueeze(-1)
    inv22 = (m11 / det).unsqueeze(-1)

    c_east = w_raw * (inv11 * alpha + inv12 * beta)
    c_north = w_raw * (inv12 * alpha + inv22 * beta)
    recon_w_xyz = (
        c_east.unsqueeze(0) * e_east_cell.unsqueeze(-1)
        + c_north.unsqueeze(0) * e_north_cell.unsqueeze(-1)
    ).contiguous()

    setattr(
        mesh,
        "_agrid_basis_cpu64",
        (sig, e_east_cell, e_north_cell, r_cell, n_xyz_edge, recon_w_xyz),
    )
    return e_east_cell, e_north_cell, r_cell, n_xyz_edge, recon_w_xyz


def _ensure_scvt_agrid_cache(
    mesh: SCVTMesh,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build & cache `(e_east_cell, e_north_cell, r_cell, n_xyz_edge, recon_w_xyz)` on `mesh`."""
    dev = mesh.xyz_cell.device
    dtype = mesh.xyz_cell.dtype
    cache_key = (dev.type, dev.index or 0, dtype, int(mesh.n_cells), int(mesh.n_edges))
    cached = getattr(mesh, "_agrid_basis_cache", None)
    if cached is not None and cached[0] == cache_key and len(cached) == 6:
        return cached[1], cached[2], cached[3], cached[4], cached[5]

    ee64, en64, rc64, ne64, rw64 = _ensure_scvt_agrid_cpu64(mesh)
    e_east_cell = ee64.to(dtype=dtype).to(device=dev).contiguous()
    e_north_cell = en64.to(dtype=dtype).to(device=dev).contiguous()
    r_cell = rc64.to(dtype=dtype).to(device=dev).contiguous()
    n_xyz_edge = ne64.to(dtype=dtype).to(device=dev).contiguous()
    recon_w_xyz = rw64.to(dtype=dtype).to(device=dev).contiguous()

    setattr(
        mesh,
        "_agrid_basis_cache",
        (cache_key, e_east_cell, e_north_cell, r_cell, n_xyz_edge, recon_w_xyz),
    )
    return e_east_cell, e_north_cell, r_cell, n_xyz_edge, recon_w_xyz


def get_scvt_agrid_basis(
    mesh: SCVTMesh,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(e_east_cell, e_north_cell, r_cell, n_xyz_edge)` on `mesh` device/dtype."""
    e_east_cell, e_north_cell, r_cell, n_xyz_edge, _ = _ensure_scvt_agrid_cache(mesh)
    return e_east_cell, e_north_cell, r_cell, n_xyz_edge


def _expand_cell_basis(basis_3n: torch.Tensor, target_ndim: int) -> torch.Tensor:
    out = basis_3n
    while out.ndim < target_ndim:
        out = out.unsqueeze(1)
    return out


def project_tangent_xyz(mesh: SCVTMesh, v_xyz: torch.Tensor) -> torch.Tensor:
    """Project 3D Cartesian vector `v_xyz [3, ..., n_cells]` onto spherical tangent plane `v . r == 0`."""
    _, _, r_cell, _, _ = _ensure_scvt_agrid_cache(mesh)
    r_v = _expand_cell_basis(r_cell, v_xyz.ndim)
    v_rad = (v_xyz * r_v).sum(dim=0, keepdim=True)
    return v_xyz - v_rad * r_v


def cell_winds_to_xyz(
    mesh: SCVTMesh,
    u_east: torch.Tensor,
    v_north: torch.Tensor,
) -> torch.Tensor:
    """Isometrically map cell-centered `(u_east, v_north) [..., n_cells]` to `u_xyz [3, ..., n_cells]`."""
    if _can_use_xyz_gpu(u_east) and v_north.dtype == torch.float32 and v_north.device == u_east.device and u_east.shape[-1] == mesh.n_cells and u_east.ndim in (1, 2):
        return dispatch_scvt_en_to_xyz_cell_metal(mesh, u_east, v_north)
    e_east, e_north, _, _, _ = _ensure_scvt_agrid_cache(mesh)
    target_ndim = u_east.ndim + 1
    ee = _expand_cell_basis(e_east, target_ndim)
    en = _expand_cell_basis(e_north, target_ndim)
    return u_east.unsqueeze(0) * ee + v_north.unsqueeze(0) * en


def xyz_to_cell_winds(
    mesh: SCVTMesh,
    u_xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Isometrically map `u_xyz [3, ..., n_cells]` back to `(u_east, v_north) [..., n_cells]`."""
    if _can_use_xyz_gpu(u_xyz) and u_xyz.shape[0] == 3 and u_xyz.shape[-1] == mesh.n_cells and u_xyz.ndim in (2, 3):
        return dispatch_scvt_xyz_to_en_cell_metal(mesh, u_xyz)
    e_east, e_north, _, _, _ = _ensure_scvt_agrid_cache(mesh)
    ee = _expand_cell_basis(e_east, u_xyz.ndim)
    en = _expand_cell_basis(e_north, u_xyz.ndim)
    u_east = (u_xyz * ee).sum(dim=0)
    v_north = (u_xyz * en).sum(dim=0)
    return u_east, v_north


def project_xyz_to_edges(mesh: SCVTMesh, u_xyz: torch.Tensor) -> torch.Tensor:
    """Project cell-centered 3D tangent vectors `u_xyz [3, ..., n_cells]` onto edge normals `[..., n_edges]`."""
    if _can_use_xyz_gpu(u_xyz) and u_xyz.shape[0] == 3 and u_xyz.shape[-1] == mesh.n_cells:
        return dispatch_scvt_project_xyz_metal(mesh, u_xyz)
    _, _, _, n_xyz_edge, _ = _ensure_scvt_agrid_cache(mesh)
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    u_mid = 0.5 * (u_xyz[..., c0] + u_xyz[..., c1])
    ne_v = _expand_cell_basis(n_xyz_edge, u_mid.ndim)
    return (u_mid * ne_v).sum(dim=0)


def reconstruct_xyz_from_edges(mesh: SCVTMesh, u_edge: torch.Tensor) -> torch.Tensor:
    """Metric-exact (`M_i^{-1}`) least-squares vector reconstruction `u_edge [..., n_edges] -> u_xyz [3, ..., n_cells]`."""
    if _can_use_xyz_gpu(u_edge) and u_edge.shape[-1] == mesh.n_edges:
        return dispatch_scvt_reconstruct_xyz_metal(mesh, u_edge)
    _, _, _, _, recon_w_xyz = _ensure_scvt_agrid_cache(mesh)
    u_ce = u_edge[..., mesh.edges_on_cell]
    rw = recon_w_xyz
    while rw.ndim < u_ce.ndim + 1:
        rw = rw.unsqueeze(1)
    return (u_ce.unsqueeze(0) * rw).sum(dim=-1)


def _damp_agrid_checkerboard_nullspace(
    mesh: SCVTMesh,
    u_xyz: torch.Tensor,
    alpha: float = ALPHA_NULLSPACE_AGRID,
) -> torch.Tensor:
    """Apply 4th-order biharmonic damping to the cell-centered `ker(P)` checkerboard nullspace `N^2(u_xyz)`.

    Because `R_exact(P(U)) == U` to machine precision (`< 1e-13`) on solid-body and smooth
    synoptic winds (`Peixoto & Barros, 2013`), applying `N(u) = u - R_exact(P(u))` twice removes
    true `2*dx` checkerboard nullspace modes while suppressing synoptic-scale damping by an order of magnitude.
    """
    if alpha <= 0.0:
        return project_tangent_xyz(mesh, u_xyz)
    if _can_use_xyz_gpu(u_xyz) and u_xyz.ndim == 3 and u_xyz.shape[0] == 3 and u_xyz.shape[-1] == mesh.n_cells:
        u_e0 = project_xyz_to_edges(mesh, u_xyz)
        n1 = dispatch_scvt_ac_reconstruct_comb_cell_metal(
            mesh, a_xyz=u_xyz, u_edge=u_e0, scale_e=-1.0, project_tangent=False,
        )
        u_n1_e = project_xyz_to_edges(mesh, n1)
        return dispatch_scvt_ac_nullspace_finish_cell_metal(
            mesh, u_base=u_xyz, n1_xyz=n1, u_n1_edge=u_n1_e, alpha=float(alpha),
        )
    n1 = u_xyz - reconstruct_xyz_from_edges(mesh, project_xyz_to_edges(mesh, u_xyz))
    n2 = n1 - reconstruct_xyz_from_edges(mesh, project_xyz_to_edges(mesh, n1))
    return project_tangent_xyz(mesh, u_xyz - float(alpha) * n2)


def coriolis_xyz_cell(mesh: SCVTMesh, u_xyz: torch.Tensor) -> torch.Tensor:
    """Exact point-local spherical Coriolis acceleration `-f_cell * (r_cell x u_xyz)` `[3, ..., n_cells]`."""
    _, _, r_cell, _, _ = _ensure_scvt_agrid_cache(mesh)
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
        atmos.u_edge = atmos.u_edge + float(dt) * project_xyz_to_edges(mesh, d_xyz)


# ---------------------------------------------------------------------------
# 3. Shared Covariant Operators & Vertical Molecular Viscosity Helper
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
    in_place: bool = False,
) -> torch.Tensor:
    """Implicit conservation-preserving upper-mesosphere molecular viscosity on cell-centered `u_xyz`."""
    nz, nc = rho_d.shape
    if nz < 3:
        return u_xyz
    ks = max(0, min(int(k_start), nz - 3))
    nz_s = nz - ks
    if _can_use_xyz_gpu(u_xyz) and 3 <= nz_s <= 64:
        return dispatch_meso_mol_diff_xyz_metal(
            mesh,
            u_xyz=u_xyz,
            rho_d=rho_d,
            z_c=z_c,
            dz_c=dz_c,
            temp_c=temp_c,
            dt=dt,
            k_start=ks,
            in_place=in_place,
        )

    rho_s = rho_d[ks:]
    dz_s = dz_c[ks:]
    z_s = z_c[ks:]
    t_s_in = temp_c if (int(temp_c.shape[0]) == nz_s and nz_s != nz) else temp_c[ks:]
    t_safe = torch.clamp(t_s_in, min=110.0, max=350.0)
    mu_dyn = 1.458e-6 * torch.pow(t_safe, 1.5) / (t_safe + 110.4)
    w_mol_c = torch.sigmoid((z_s * 1.0e-3 - 62.0) / 4.0)
    nu_c = torch.clamp(mu_dyn / torch.clamp(rho_s, min=1.0e-7), max=40.0) * w_mol_c

    dm = torch.clamp(rho_s * dz_s, min=1.0e-7)
    rho_int = 0.5 * (rho_s[:-1] + rho_s[1:])
    k_int = 0.5 * (nu_c[:-1] + nu_c[1:])
    dz_int = torch.clamp(0.5 * (dz_s[:-1] + dz_s[1:]), min=10.0)
    c_int = float(dt) * (rho_int * k_int / dz_int)
    inv_dm = 1.0 / dm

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


def _compute_agrid_inviscid_slow_tendencies(
    mesh: SCVTMesh,
    u_xyz_s: torch.Tensor,
    u_face_s: torch.Tensor,
    w_tilde_s: torch.Tensor,
    dz_w_int: torch.Tensor,
    dtau: float,
    upwind_wt: float = 0.0,
) -> torch.Tensor:
    """Compute inviscid covariant 3D spherical horizontal + vertical advection & point-local Coriolis."""
    from aoba.scvt_dynamics import compute_scvt_divergence

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    inv_dc = (1.0 / torch.clamp(mesh.dc_edge, min=1.0)).unsqueeze(0)

    cfl_h = torch.abs(u_face_s) * inv_dc * float(dtau)
    uf_eff = u_face_s / torch.clamp(cfl_h / 0.60, min=1.0)
    upw_eff = torch.clamp(torch.clamp(0.50 * torch.clamp(cfl_h - 0.35, min=0.0), min=float(upwind_wt)), max=0.50).unsqueeze(0)
    sgn_uf = torch.sign(uf_eff).unsqueeze(0)
    u_xyz_e = 0.5 * (u_xyz_s[:, :, c0] + u_xyz_s[:, :, c1]) - upw_eff * sgn_uf * (
        u_xyz_s[:, :, c1] - u_xyz_s[:, :, c0]
    )
    nz = int(u_face_s.shape[0])
    ne = int(u_face_s.shape[1])
    nc = int(u_xyz_s.shape[2])
    flx_3nz = (uf_eff.unsqueeze(0) * u_xyz_e).reshape(3 * nz, ne)
    div_u_u = compute_scvt_divergence(mesh, flx_3nz).reshape(3, nz, nc)
    div_uf = compute_scvt_divergence(mesh, uf_eff).unsqueeze(0)
    adv_h_xyz = -project_tangent_xyz(mesh, div_u_u - u_xyz_s * div_uf)

    if get_scvt_ws3_vertical_momentum():
        from aoba.scvt_dynamics import _compute_scvt_cell_vadv_ws3

        vadv_xyz = _compute_scvt_cell_vadv_ws3(u_xyz_s, w_tilde_s, dz_w_int, dtau)
    else:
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

    cor_xyz = coriolis_xyz_cell(mesh, u_xyz_s)
    return project_tangent_xyz(mesh, adv_h_xyz + vadv_xyz + cor_xyz)


def _compute_agrid_biharmonic_xyz(
    mesh: SCVTMesh,
    u0_xyz: torch.Tensor,
    dx2: float,
    c4_u: float,
    c6_u: float = 0.0,
) -> torch.Tensor:
    """Tangent hyperviscosity on A-grid velocity: 4th-order `-c4_u * L_A^2` or 6th-order `+c6_u * L_A^3`."""
    if _can_use_xyz_gpu(u0_xyz) and u0_xyz.ndim == 3:
        return dispatch_scvt_agrid_biharm_metal(mesh, u0_xyz, dx2, c4_u, c6_u=c6_u)

    from aoba.scvt_dynamics import compute_scalar_laplacian_cell

    nz = int(u0_xyz.shape[1])
    nc = int(u0_xyz.shape[2])
    lap2_raw = dx2 * compute_scalar_laplacian_cell(mesh, u0_xyz.reshape(3 * nz, nc)).reshape(3, nz, nc)
    lap2_tan = project_tangent_xyz(mesh, lap2_raw)
    lap4_raw = dx2 * compute_scalar_laplacian_cell(mesh, lap2_tan.reshape(3 * nz, nc)).reshape(3, nz, nc)
    lap4_tan = project_tangent_xyz(mesh, lap4_raw)
    if float(c6_u) > 0.0:
        lap6_raw = dx2 * compute_scalar_laplacian_cell(mesh, lap4_tan.reshape(3 * nz, nc)).reshape(3, nz, nc)
        lap6_tan = project_tangent_xyz(mesh, lap6_raw)
        return float(c6_u) * lap6_tan
    return -float(c4_u) * lap4_tan


def _compute_agrid_viscosity_xyz(
    mesh: SCVTMesh,
    u0_xyz: torch.Tensor,
    dx2: float,
    c_div: float,
    c4_u: float,
    c4_div: float,
) -> torch.Tensor:
    """Standalone A-grid (`'a'`) 4th-order biharmonic + divergent damping on `u0_xyz [3, Nz, N_cells]`."""
    from aoba.scvt_dynamics import compute_scalar_laplacian_cell, compute_scvt_divergence

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)

    biharm_xyz = _compute_agrid_biharmonic_xyz(mesh, u0_xyz, dx2, c4_u)
    u0_edge_proj = project_xyz_to_edges(mesh, u0_xyz)
    div_u0 = compute_scvt_divergence(mesh, u0_edge_proj)
    grad_div_e = (div_u0[:, c1] - div_u0[:, c0]) / dc_e
    lap2_div_nd = dx2 * compute_scalar_laplacian_cell(mesh, div_u0)
    grad_lap2_div_e = dx2 * ((lap2_div_nd[:, c1] - lap2_div_nd[:, c0]) / dc_e)
    visc_div_xyz = reconstruct_xyz_from_edges(mesh, (c_div * dx2) * grad_div_e - c4_div * grad_lap2_div_e)
    return project_tangent_xyz(mesh, visc_div_xyz + biharm_xyz)


def _get_scvt_terrain_metrics(
    mesh: SCVTMesh,
    state: "GlobalAtmosState",
) -> dict[str, torch.Tensor]:
    """Cache static terrain-following slope tensors on `mesh` keyed by `(dev, dtype, z_w_ptr)`."""
    key = (state.z_w.device, state.z_w.dtype, int(state.z_w.data_ptr()))
    cached: dict[str, Any] | None = getattr(mesh, "_ac_terrain_cache", None)
    if cached is not None and cached.get("key") == key:
        return cached

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    zw_slope_e = ((state.z_w[1:-1, c1] - state.z_w[1:-1, c0]) / dc_e).contiguous()
    z0_slope_e = ((state.z_w[0:1, c1] - state.z_w[0:1, c0]) / dc_e).contiguous()
    dz_w_int = (state.z_c[1:] - state.z_c[:-1]).contiguous()
    valid_ce = (mesh.edge_sign_on_cell != 0.0).to(state.rho_d.dtype).contiguous()
    out = {
        "key": key,
        "zw_slope_e": zw_slope_e,
        "z0_slope_e": z0_slope_e,
        "dz_w_int": dz_w_int,
        "valid_ce": valid_ce,
    }
    setattr(mesh, "_ac_terrain_cache", out)
    return out


def _closed_form_ac_stage_u_xyz(
    mesh: SCVTMesh,
    u0_a: torch.Tensor,
    tend_u_a_slow: torch.Tensor,
    u0_c: torch.Tensor,
    u_c_new: torch.Tensor,
    tend_u_c_slow: torch.Tensor,
    sponge_c: torch.Tensor,
    dt_ac: float,
    n_ac: int,
) -> torch.Tensor:
    """Exact closed-form `u_xyz` advance across `n_ac` acoustic substeps using linear telescoping."""
    if _can_use_xyz_gpu(u0_a):
        return dispatch_scvt_ac_stage_u_xyz_metal(
            mesh,
            u0_a=u0_a,
            tend_a_slow=tend_u_a_slow,
            u0_c=u0_c,
            u_c_new=u_c_new,
            tend_c_slow=tend_u_c_slow,
            sponge_c=sponge_c,
            dt_ac=dt_ac,
            n_ac=n_ac,
        )
    sp_2d = sponge_c.reshape(-1, 1)
    alpha = 1.0 / (1.0 + float(dt_ac) * sp_2d)  # [nz, 1]
    pow_a = torch.ones_like(alpha)
    sum_a = torch.zeros_like(alpha)
    for _ in range(int(n_ac)):
        pow_a = pow_a * alpha
        sum_a = sum_a + pow_a
    s_dt = float(dt_ac) * sum_a
    imp_edge = u_c_new - pow_a * u0_c - s_dt * tend_u_c_slow
    imp_xyz = reconstruct_xyz_from_edges(mesh, imp_edge)
    return project_tangent_xyz(
        mesh,
        pow_a.unsqueeze(0) * u0_a + s_dt.unsqueeze(0) * tend_u_a_slow + imp_xyz,
    )


def _compute_sponge_lid_weight(
    vgrid: "VerticalGrid",
    dtype: torch.dtype,
    device: torch.device,
    dt: float = 720.0,
) -> torch.Tensor:
    """Compute dimensionless upper-atmosphere `ker(R_exact)` stabilization weight `w_lid [nz]` (Eq. 8.7a).

    Equals 0 identically throughout the troposphere (`z <= 30 km`) on high-top grids and at
    all levels of symmetric low-top grids (`z_top <= 32 km`). On high-top domains (`z_top > 32 km`),
    takes the maximum of the asymmetric vertical-sponge rate saturation `w_sp` and a smooth
    middle-atmosphere rarefaction ramp `w_hi` rising quadratically from 0 at 30 km to 0.98 at 45 km
    to suppress `1/sqrt(rho)` amplification of `ker(R_exact)` modes on spherical pentagons.
    """
    sw_int = vgrid.sponge_w[1:-1].to(device=device, dtype=dtype)
    sc = vgrid.sponge_c.to(device=device, dtype=dtype)
    nz = int(sc.shape[0])
    if sw_int.numel() == 0 or nz < 2:
        return torch.zeros_like(sc)
    zero_1 = torch.zeros((1,), device=device, dtype=dtype)
    sw_dn = torch.cat([zero_1, sw_int], dim=0)
    sw_up = torch.cat([sw_int, sw_int[-1:]], dim=0)
    sp_wk = 0.5 * (sw_dn + sw_up)
    sc_up = torch.cat([sc[1:], sc[-1:]], dim=0)
    sp_asym = torch.clamp(sp_wk - 1.25 * torch.maximum(sc, sc_up), min=0.0)
    dt_eff = max(float(dt), 1.0)
    beta_asym = 2.0 * dt_eff * sp_asym
    w_sp = torch.where(
        sp_asym > 0.0,
        0.98 * (-torch.expm1(-beta_asym)),
        torch.zeros_like(sp_asym),
    )
    if float(vgrid.z_top) > 32000.0:
        z_c = vgrid.zeta_c.to(device=device, dtype=dtype)
        xi_hi = torch.clamp((z_c - 30000.0) / 15000.0, min=0.0, max=1.0)
        w_hi = 0.98 * xi_hi * xi_hi
        return torch.maximum(w_sp, w_hi).contiguous()
    return w_sp.contiguous()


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
    nu_div_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance global SCVT A-grid state `(rho_d, u_xyz, w, theta_m)` with Rhie-Chow acoustic fluxes."""
    ensure_atmos_grid_state(mesh, state, "a")
    assert state.u_xyz is not None

    if can_use_cuda_graph(state.u_edge.device) and _can_use_hevi_gpu(state.u_edge):
        has_du_e = du_phys_edge is not None
        has_du_x = du_phys_xyz is not None
        has_dth = dtheta_m_phys is not None
        has_qv = state.q_v is not None
        has_qc = state.q_c is not None
        has_qi = state.q_i is not None
        live_in: list[torch.Tensor] = [
            state.rho_d, state.u_edge, state.u_xyz, state.w, state.theta_m, state.q_n, state.q_p,
        ]
        if has_du_e:
            assert du_phys_edge is not None
            live_in.append(du_phys_edge)
        if has_du_x:
            assert du_phys_xyz is not None
            live_in.append(du_phys_xyz)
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

        g_key = (
            "scvt_rk3_hevi_agrid",
            get_obj_cuda_graph_uid(mesh),
            get_obj_cuda_graph_uid(vgrid),
            int(state.z_c.data_ptr()),
            int(state.rho_d.shape[0]),
            int(mesh.n_cells),
            int(mesh.n_edges),
            int(mesh.cells_on_edge.data_ptr()),
            str(state.u_edge.device),
            str(state.u_edge.dtype),
            round(float(dt_dyn), 6),
            round(float(beta_hevi), 6),
            round(float(alpha_rc), 6),
            round(float(nu_div_floor), 1),
            has_du_e,
            has_du_x,
            has_dth,
            has_qv,
            has_qc,
            has_qi,
            bool(get_scvt_ws3_vertical_momentum()),
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            from aoba.scvt_dynamics import GlobalAtmosState

            idx = 7
            du_e_i = inp[idx] if has_du_e else None
            idx += int(has_du_e)
            du_x_i = inp[idx] if has_du_x else None
            idx += int(has_du_x)
            dth_i = inp[idx] if has_dth else None
            idx += int(has_dth)
            qv_i = inp[idx] if has_qv else None
            idx += int(has_qv)
            qc_i = inp[idx] if has_qc else None
            idx += int(has_qc)
            qi_i = inp[idx] if has_qi else None
            st_v = GlobalAtmosState(
                rho_d=inp[0], u_edge=inp[1], w=inp[3], theta_m=inp[4],
                q_n=inp[5], q_p=inp[6], q_v=qv_i, q_c=qc_i, q_i=qi_i,
                z_w=state.z_w, z_c=state.z_c, dz_c=state.dz_c,
                grid_mode="a", u_xyz=inp[2],
            )
            uh_f, om_f = _step_scvt_agrid_rk3_hevi_impl(
                st_v, mesh, vgrid, dt_dyn, beta_hevi, du_e_i, dth_i, du_x_i, alpha_rc,
                nu_div_floor=nu_div_floor,
            )
            assert st_v.u_xyz is not None
            return [st_v.rho_d, st_v.u_edge, st_v.u_xyz, st_v.w, st_v.theta_m, uh_f, om_f]

        out = run_cuda_graph_cached(g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=False)
        state.rho_d.copy_(out[0])
        state.u_edge.copy_(out[1])
        state.u_xyz.copy_(out[2])
        state.w.copy_(out[3])
        state.theta_m.copy_(out[4])
        return out[5].clone(), out[6].clone()

    return _step_scvt_agrid_rk3_hevi_impl(
        state, mesh, vgrid, dt_dyn, beta_hevi, du_phys_edge, dtheta_m_phys, du_phys_xyz, alpha_rc,
        nu_div_floor=nu_div_floor,
    )


def _step_scvt_agrid_rk3_hevi_impl(
    state: "GlobalAtmosState",
    mesh: SCVTMesh,
    vgrid: "VerticalGrid",
    dt_dyn: float,
    beta_hevi: float = 0.60,
    du_phys_edge: torch.Tensor | None = None,
    dtheta_m_phys: torch.Tensor | None = None,
    du_phys_xyz: torch.Tensor | None = None,
    alpha_rc: float = 1.0,
    nu_div_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    from aoba.scvt_dynamics import compute_scalar_laplacian_cell, compute_scvt_divergence, resolve_c_div_coeff, resolve_rk3_stage_n_ac, resolve_scvt_dt_ac_max

    assert state.u_xyz is not None
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    area_e = mesh.area_edge.unsqueeze(0)
    area_c = mesh.area_cell.unsqueeze(0)
    dz_c = state.dz_c
    tm = _get_scvt_terrain_metrics(mesh, state)
    dz_w_int = tm["dz_w_int"]
    zw_slope_e = tm["zw_slope_e"]
    z0_slope_e = tm["z0_slope_e"]
    valid_ce = tm["valid_ce"]

    sponge_w = vgrid.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vgrid.sponge_c.unsqueeze(1)
    w_lid = _compute_sponge_lid_weight(vgrid, state.rho_d.dtype, state.rho_d.device, dt=dt_dyn)

    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    inv_dt = 1.0 / max(dt_dyn, 1.0)
    dx2 = dx_min * dx_min
    c_div = resolve_c_div_coeff(dx2, inv_dt, nu_div_floor)
    c4_u = 0.0002 * inv_dt
    c6_u_a = float(C6_U_AGRID) * inv_dt
    c4_div = (0.0028 * inv_dt) if nu_div_floor > 0.0 else (0.0022 * inv_dt)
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
    dt_ac_max = resolve_scvt_dt_ac_max(mesh, state.z_w)
    udotz0 = torch.zeros_like(w0[1:-1])

    if _can_use_hevi_gpu(u0_rc):
        for stage_idx, dtau in enumerate((dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)):
            n_ac = resolve_rk3_stage_n_ac(stage_idx, dtau, dt_ac_max)
            dt_ac = dtau / float(n_ac)
            (
                edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top,
                u_dot_gradz_s, tend_a_tot, _, tend_w_slow,
            ) = dispatch_scvt_ac_rk3_stage_prep_metal(
                mesh,
                m_s=m_s, Thm_s=Thm_s, Thm0=Thm0, u_face_s=u_rc_s, u_xyz_s=u_xyz_s, w_s=w_s,
                dz_c=dz_c, dz_w_int=dz_w_int, z_c=state.z_c, q_load=q_load,
                area_e=area_e, zw_slope_e=zw_slope_e,
                visc_xyz=visc_u_xyz, du_ext_xyz=du_ext_xyz, visc_u_c=None, du_ext_c=None,
                sponge_w=sponge_w, dt_ac=dt_ac, beta_hevi=beta_hevi, dtau_stage=dtau,
                upwind_wt=0.0, compute_tend_c=False,
            )
            if stage_idx == 0:
                udotz0 = u_dot_gradz_s.clone()
            is_last = stage_idx == 2
            m_s, Thm_s, u_xyz_s, u_rc_s, w_s, uh_acc, om_acc = dispatch_scvt_agrid_fast_acoustic_metal(
                mesh,
                n_ac=n_ac, dt_ac=dt_ac, beta_hevi=beta_hevi, gravity=C.GRAVITY, alpha_rc=alpha_rc,
                accum_fluxes=is_last,
                m0=m0, Thm0=Thm0, u0_xyz=u0_xyz, u0_rc=u0_rc, w0=w0, udotz0=udotz0,
                edge_c4=edge_c4, cell_c4=cell_c4, hevi_a4=hevi_a4, hevi_b4=hevi_b4,
                p_cell_init=p_cell, k_slope_top=k_slope_top,
                tend_a_slow=tend_a_tot, tend_Thm_slow=tend_Thm_slow,
                sponge_c=sponge_c, sponge_w=sponge_w, area_e=area_e, zw_slope_e=zw_slope_e,
                Thm_ref=Thm_s, z0_slope_e=z0_slope_e, tend_w_slow=tend_w_slow,
                clone_out=False,
            )
            if is_last:
                u_rc_s = u_rc_s.clone()
                w_s = w_s.clone()
                inv_nac = 1.0 / float(n_ac)
                uh_final = uh_acc * inv_nac
                om_final = om_acc * inv_nac
            del edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top, u_dot_gradz_s, tend_a_tot, tend_w_slow, uh_acc, om_acc
    else:
        udotz0 = torch.zeros_like(w0[1:-1])
        gamma = C.GAMMA_D
        for stage_idx, dtau in enumerate((dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)):
            rho_s = m_s / dz_c
            thm_s = Thm_s / torch.clamp(m_s, min=1.0e-6)
            pres_s = C.P_REF * torch.pow(torch.clamp(C.R_D * (Thm_s / dz_c) / C.P_REF, min=1.0e-7), gamma)
            dp_dThm_s = gamma * pres_s / torch.clamp(Thm_s, min=1.0e-6)
            rtot_s = rho_s * q_load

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
            tend_u_invisc = _compute_agrid_inviscid_slow_tendencies(
                mesh, u_xyz_s, u_rc_s, w_tilde_s, dz_w_int, dtau, upwind_wt=0.0,
            )
            tend_u_xyz_slow = project_tangent_xyz(mesh, tend_u_invisc + visc_u_xyz + du_ext_xyz)

            w_int_s = w_s[1:-1]
            w_c0 = w_int_s[:, c0]
            w_c1 = w_int_s[:, c1]
            w_e = 0.5 * (w_c0 + w_c1) - 0.125 * torch.sign(u_int_e) * (w_c1 - w_c0)
            div_uw = compute_scvt_divergence(mesh, u_int_e * w_e)
            div_u_w = compute_scvt_divergence(mesh, u_int_e)
            adv_w_h = -div_uw + w_int_s * div_u_w
            if get_scvt_ws3_vertical_momentum():
                from aoba.scvt_dynamics import _compute_scvt_w_vadv_ws3

                tend_w_slow = adv_w_h + _compute_scvt_w_vadv_ws3(w_s, w_tilde_s, dz_c, dtau)
            else:
                dw_dz_dn = (w_int_s - w_s[:-2]) / dz_c[:-1]
                dw_dz_up = (w_s[2:] - w_int_s) / dz_c[1:]
                wp_w = torch.clamp(w_tilde_s, min=0.0)
                wn_w = torch.clamp(w_tilde_s, max=0.0)
                wp_w_eff = wp_w / torch.clamp(wp_w * (dtau / 0.45) / dz_c[:-1], min=1.0)
                wn_w_eff = wn_w / torch.clamp((-wn_w) * (dtau / 0.45) / dz_c[1:], min=1.0)
                tend_w_slow = adv_w_h - (wp_w_eff * dw_dz_dn + wn_w_eff * dw_dz_up)

            n_ac = resolve_rk3_stage_n_ac(stage_idx, dtau, dt_ac_max)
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
                u_bar_e = project_xyz_to_edges(mesh, u_xyz_next)
                pgf_bar_e = project_xyz_to_edges(mesh, pgf_xyz)
                u_rc_next = u_bar_e + (float(alpha_rc) * dt_ac * inv_sp_c) * (pgf_e - pgf_bar_e)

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
                    th_lw = (dt_ac * om_mid / torch.clamp(m_k[1:-2] + m_k[2:-1], min=2.0e-5)) * (th_k[2:-1] - th_k[1:-2])
                    thw_adv = torch.cat([thw_adv[:1], th_c4 - 0.25 * sgn_om * th_d3 - th_lw, thw_adv[-1:]], dim=0)
                fTh_z_exp = torch.zeros_like(w_k)
                fTh_z_exp[1:-1] = om_old[1:-1] * thw_adv
                Thm_dag = Thm_k + dt_ac * (tend_Thm_slow - div_h_Thm - (fTh_z_exp[1:] - fTh_z_exp[:-1]))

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
                w_next[0] = (((area_e * u_rc_next[0:1] * z0_slope_e)[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c)[0]
                w_next[1:-1] = torch.clamp(udotz_next + om_new[1:-1] / torch.clamp(rho_dw, min=1.0e-8), min=-120.0, max=120.0)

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
    lap4_w_raw = compute_scalar_laplacian_cell(mesh, lap2_w_nd)
    if w_s.data_ptr() != state.w.data_ptr():
        w_s[1:-1].add_(lap4_w_raw, alpha=-float(c4_s * dt_dyn * dx2))
    else:
        w_s = torch.cat([w_s[:1], w_s[1:-1] - (c4_s * dt_dyn * dx2) * lap4_w_raw, w_s[-1:]], dim=0)

    state.rho_d = m_s / dz_c
    state.u_xyz = _damp_agrid_checkerboard_nullspace(mesh, u_xyz_s)
    state.u_edge = u_rc_s
    state.w = w_s
    state.theta_m = Thm_s / m_s
    return uh_final, om_final


# ---------------------------------------------------------------------------
# 5. Pure TRiSK-Free Helmholtz-Coupled A-C Grid Scheme ("ac")
# ---------------------------------------------------------------------------
def couple_ac_helmholtz(
    mesh: SCVTMesh,
    u_edge_c: torch.Tensor,
    u_xyz_a: torch.Tensor,
    gamma_rot_a_to_c: float = 0.04,
    gamma_div_c_to_a: float = 0.12,
    assume_tangent: bool = False,
    compute_rms: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-term discrete Hodge-orthogonal Helmholtz coupling between `u_edge_c` and `u_xyz_a`."""
    from aoba.scvt_dynamics import compute_scvt_divergence, compute_scvt_vorticity

    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    dx2 = dx_min * dx_min

    u_a_tan = u_xyz_a if assume_tangent else project_tangent_xyz(mesh, u_xyz_a)

    if _can_use_xyz_gpu(u_edge_c) and u_edge_c.ndim == 2 and u_a_tan.ndim == 3:
        u_a_edge, u_diff_in = dispatch_scvt_project_xyz_pair_metal(mesh, u_a_tan, u_edge_c)
        d_zeta = compute_scvt_vorticity(mesh, u_diff_in)
        u_diff_in = None  # type: ignore[assignment]
        u_c_out, u_diff_e = dispatch_scvt_ac_rot_couple_edge_metal(
            mesh,
            u_edge_c=u_edge_c,
            u_a_edge=u_a_edge,
            d_zeta=d_zeta,
            scale=float(gamma_rot_a_to_c) * dx2,
        )
        d_div = compute_scvt_divergence(mesh, u_diff_e)
        u_a_div = dispatch_scvt_ac_div_couple_cell_metal(
            mesh,
            u_a_in=u_a_tan,
            d_div=d_div,
            scale=float(gamma_div_c_to_a) * dx2,
        )
    else:
        u_a_edge = project_xyz_to_edges(mesh, u_a_tan)
        d_zeta = compute_scvt_vorticity(mesh, u_edge_c - u_a_edge)
        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        v0 = mesh.verts_on_edge[:, 0]
        v1 = mesh.verts_on_edge[:, 1]
        dc_e = mesh.dc_edge.unsqueeze(0)
        dv_safe = torch.clamp(mesh.dv_edge, min=100.0).unsqueeze(0)
        du_c_rot = -(float(gamma_rot_a_to_c) * dx2) * ((d_zeta[:, v1] - d_zeta[:, v0]) / dv_safe)
        u_c_out = u_edge_c + du_c_rot
        d_div = compute_scvt_divergence(mesh, u_a_edge - u_c_out)
        grad_ddiv_e = (d_div[:, c1] - d_div[:, c0]) / dc_e
        du_a_div = (float(gamma_div_c_to_a) * dx2) * reconstruct_xyz_from_edges(mesh, grad_ddiv_e)
        u_a_div = project_tangent_xyz(mesh, u_a_tan + du_a_div)

    u_a_out = _damp_agrid_checkerboard_nullspace(mesh, u_a_div)
    if compute_rms:
        u_c_rec = reconstruct_xyz_from_edges(mesh, u_c_out)
        ac_rms_t = torch.sqrt(torch.mean((u_c_rec - u_a_out) ** 2) + 1.0e-12).detach()
    else:
        ac_rms_t = getattr(mesh, "_zero_scalar_f32", None)
        if ac_rms_t is None or ac_rms_t.device != u_c_out.device or ac_rms_t.dtype != u_c_out.dtype:
            ac_rms_t = torch.zeros((), device=u_c_out.device, dtype=u_c_out.dtype)
            setattr(mesh, "_zero_scalar_f32", ac_rms_t)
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
    gamma_rot_a_to_c: float = 0.04,
    gamma_div_c_to_a: float = 0.12,
    nu_div_floor: float = 0.0,
    du_phys_xyz_is_tangent: bool = False,
    compute_rms: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance TRiSK-free Helmholtz-coupled A-C grid (`u_edge`, `u_xyz`) over `(rho_d, theta_m, w)`."""
    ensure_atmos_grid_state(mesh, state, "ac")
    assert state.u_xyz is not None

    if can_use_cuda_graph(state.u_edge.device) and _can_use_hevi_gpu(state.u_edge):
        from aoba.scvt_dynamics import resolve_scvt_dt_ac_max

        resolve_scvt_dt_ac_max(mesh, state.z_w)
        has_du_e = du_phys_edge is not None
        has_du_x = du_phys_xyz is not None
        has_dth = dtheta_m_phys is not None
        has_qv = state.q_v is not None
        has_qc = state.q_c is not None
        has_qi = state.q_i is not None
        live_in: list[torch.Tensor] = [
            state.rho_d, state.u_edge, state.u_xyz, state.w, state.theta_m, state.q_n, state.q_p,
        ]
        if has_du_e:
            assert du_phys_edge is not None
            live_in.append(du_phys_edge)
        if has_du_x:
            assert du_phys_xyz is not None
            live_in.append(du_phys_xyz)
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

        g_key = (
            "scvt_rk3_hevi_ac",
            get_obj_cuda_graph_uid(mesh),
            get_obj_cuda_graph_uid(vgrid),
            int(state.z_c.data_ptr()),
            int(state.rho_d.shape[0]),
            int(mesh.n_cells),
            int(mesh.n_edges),
            int(mesh.cells_on_edge.data_ptr()),
            str(state.u_edge.device),
            str(state.u_edge.dtype),
            round(float(dt_dyn), 6),
            round(float(beta_hevi), 6),
            round(float(gamma_rot_a_to_c), 6),
            round(float(gamma_div_c_to_a), 6),
            round(float(nu_div_floor), 1),
            has_du_e,
            has_du_x,
            has_dth,
            has_qv,
            has_qc,
            has_qi,
            bool(get_scvt_ws3_vertical_momentum()),
            bool(du_phys_xyz_is_tangent),
            bool(compute_rms),
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            from aoba.scvt_dynamics import GlobalAtmosState

            idx = 7
            du_e_i = inp[idx] if has_du_e else None
            idx += int(has_du_e)
            du_x_i = inp[idx] if has_du_x else None
            idx += int(has_du_x)
            dth_i = inp[idx] if has_dth else None
            idx += int(has_dth)
            qv_i = inp[idx] if has_qv else None
            idx += int(has_qv)
            qc_i = inp[idx] if has_qc else None
            idx += int(has_qc)
            qi_i = inp[idx] if has_qi else None
            st_v = GlobalAtmosState(
                rho_d=inp[0], u_edge=inp[1], w=inp[3], theta_m=inp[4],
                q_n=inp[5], q_p=inp[6], q_v=qv_i, q_c=qc_i, q_i=qi_i,
                z_w=state.z_w, z_c=state.z_c, dz_c=state.dz_c,
                grid_mode="ac", u_xyz=inp[2],
            )
            uh_f, om_f = _step_scvt_ac_rk3_hevi_impl(
                st_v, mesh, vgrid, dt_dyn, beta_hevi, du_e_i, dth_i, du_x_i,
                gamma_rot_a_to_c, gamma_div_c_to_a, nu_div_floor=nu_div_floor,
                du_phys_xyz_is_tangent=du_phys_xyz_is_tangent, compute_rms=compute_rms,
            )
            assert st_v.u_xyz is not None
            ac_rms = st_v.ac_diff_rms_t
            if ac_rms is None:
                ac_rms = torch.zeros((), device=inp[0].device, dtype=inp[0].dtype)
            return [st_v.rho_d, st_v.u_edge, st_v.u_xyz, st_v.w, st_v.theta_m, uh_f, om_f, ac_rms]

        out = run_cuda_graph_cached(g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=False)
        state.rho_d.copy_(out[0])
        state.u_edge.copy_(out[1])
        state.u_xyz.copy_(out[2])
        state.w.copy_(out[3])
        state.theta_m.copy_(out[4])
        rms_c = out[7].clone()
        state.ac_diff_rms_t = rms_c
        setattr(state, "_ac_diff_rms_ms", rms_c)
        return out[5].clone(), out[6].clone()

    return _step_scvt_ac_rk3_hevi_impl(
        state, mesh, vgrid, dt_dyn, beta_hevi, du_phys_edge, dtheta_m_phys, du_phys_xyz,
        gamma_rot_a_to_c, gamma_div_c_to_a, nu_div_floor=nu_div_floor,
        du_phys_xyz_is_tangent=du_phys_xyz_is_tangent, compute_rms=compute_rms,
    )


def _step_scvt_ac_rk3_hevi_impl(
    state: "GlobalAtmosState",
    mesh: SCVTMesh,
    vgrid: "VerticalGrid",
    dt_dyn: float,
    beta_hevi: float = 0.60,
    du_phys_edge: torch.Tensor | None = None,
    dtheta_m_phys: torch.Tensor | None = None,
    du_phys_xyz: torch.Tensor | None = None,
    gamma_rot_a_to_c: float = 0.04,
    gamma_div_c_to_a: float = 0.12,
    nu_div_floor: float = 0.0,
    du_phys_xyz_is_tangent: bool = False,
    compute_rms: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    from aoba.scvt_dynamics import (
        compute_scalar_laplacian_cell,
        compute_scvt_divergence,
        compute_vector_laplacian_edge,
        resolve_c_div_coeff,
        resolve_rk3_stage_n_ac,
        resolve_scvt_dt_ac_max,
    )

    assert state.u_xyz is not None
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dc_e = mesh.dc_edge.unsqueeze(0)
    area_e = mesh.area_edge.unsqueeze(0)
    area_c = mesh.area_cell.unsqueeze(0)

    dz_c = state.dz_c
    tm = _get_scvt_terrain_metrics(mesh, state)
    dz_w_int = tm["dz_w_int"]
    zw_slope_e = tm["zw_slope_e"]
    z0_slope_e = tm["z0_slope_e"]
    valid_ce = tm["valid_ce"]

    sponge_w = vgrid.sponge_w[1:-1].unsqueeze(1)
    sponge_c = vgrid.sponge_c.unsqueeze(1)
    w_lid = _compute_sponge_lid_weight(vgrid, state.rho_d.dtype, state.rho_d.device, dt=dt_dyn)

    dx_min = getattr(mesh, "_dc_edge_min_m", None)
    if dx_min is None:
        dx_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dx_min)
    inv_dt = 1.0 / max(dt_dyn, 1.0)
    dx2 = dx_min * dx_min
    c_div = resolve_c_div_coeff(dx2, inv_dt, nu_div_floor)
    c4_u = 0.0002 * inv_dt
    c6_u_a = float(C6_U_AGRID) * inv_dt
    c4_div = (0.0028 * inv_dt) if nu_div_floor > 0.0 else (0.0022 * inv_dt)
    c4_s = 0.0010 * inv_dt

    u0_c = state.u_edge
    u0_a = project_tangent_xyz(mesh, state.u_xyz)
    w0 = state.w
    if can_use_elem_metal(state.rho_d) and state.rho_d.shape == dz_c.shape == state.theta_m.shape == state.q_n.shape == state.q_p.shape:
        m0, Thm0, q_load = dispatch_scvt_pre_m_thm_qload_metal(
            state.rho_d, dz_c, state.theta_m, state.q_n, state.q_p,
        )
    else:
        m0 = state.rho_d * dz_c
        Thm0 = m0 * state.theta_m
        q_load = 1.0 + state.q_n + state.q_p

    lap2_u0, grad_div_u0, div_u0 = compute_vector_laplacian_edge(mesh, u0_c, return_div=True)
    if _can_use_xyz_gpu(u0_c) and u0_c.ndim == 2:
        lap4_u_raw = compute_vector_laplacian_edge(mesh, dx2 * lap2_u0)[0]
        lap2_div_raw = compute_scalar_laplacian_cell(mesh, div_u0)
        lap2_th_raw = compute_scalar_laplacian_cell(mesh, state.theta_m)
        visc_div_c, visc_u_c, flx_th4 = dispatch_scvt_ac_pre_rk3_edge_visc_metal(
            mesh,
            grad_div_u0=grad_div_u0,
            lap4_u_raw=lap4_u_raw,
            lap2_div_raw=lap2_div_raw,
            m0=m0,
            lap2_th_raw=lap2_th_raw,
            c_div_dx2=float(c_div) * dx2,
            c4_div_dx4=float(c4_div) * dx2 * dx2,
            c4_u_dx2=float(c4_u) * dx2,
            c4_s_dx4=float(c4_s) * dx2 * dx2,
        )
        visc_Thm = -compute_scvt_divergence(mesh, flx_th4)
        biharm_a = _compute_agrid_biharmonic_xyz(mesh, u0_a, dx2, c4_u, c6_u=c6_u_a)
        visc_u_a = dispatch_scvt_ac_reconstruct_comb_cell_metal(
            mesh, a_xyz=biharm_a, u_edge=visc_div_c, scale_e=1.0, project_tangent=True,
        )
        del lap2_u0, grad_div_u0, div_u0, lap4_u_raw, lap2_div_raw, lap2_th_raw, visc_div_c, flx_th4, biharm_a
    else:
        lap4_u_nd = dx2 * compute_vector_laplacian_edge(mesh, dx2 * lap2_u0)[0]
        lap2_div_nd = dx2 * compute_scalar_laplacian_cell(mesh, div_u0)
        grad_lap2_div_nd = dx2 * ((lap2_div_nd[:, c1] - lap2_div_nd[:, c0]) / dc_e)
        visc_div_c = (c_div * dx2) * grad_div_u0 - c4_div * grad_lap2_div_nd
        visc_u_c = visc_div_c - c4_u * lap4_u_nd

        visc_u_a = project_tangent_xyz(
            mesh,
            _compute_agrid_biharmonic_xyz(mesh, u0_a, dx2, c4_u, c6_u=c6_u_a)
            + reconstruct_xyz_from_edges(mesh, visc_div_c),
        )

        m0_e = 0.5 * (m0[:, c0] + m0[:, c1])
        lap2_th_nd = dx2 * compute_scalar_laplacian_cell(mesh, state.theta_m)
        flx_th4 = (c4_s * dx2) * m0_e * ((lap2_th_nd[:, c1] - lap2_th_nd[:, c0]) / dc_e)
        visc_Thm = -compute_scvt_divergence(mesh, flx_th4)

    if du_phys_xyz is not None:
        du_ext_a = du_phys_xyz if du_phys_xyz_is_tangent else project_tangent_xyz(mesh, du_phys_xyz)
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
    dt_ac_max = resolve_scvt_dt_ac_max(mesh, state.z_w)

    if _can_use_hevi_gpu(u0_c):
        for stage_idx, dtau in enumerate((dt_dyn / 3.0, 0.5 * dt_dyn, dt_dyn)):
            n_ac = resolve_rk3_stage_n_ac(stage_idx, dtau, dt_ac_max)
            dt_ac = dtau / float(n_ac)
            (
                edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top,
                u_dot_gradz_s, tend_u_a_slow, tend_u_c_slow, tend_w_slow,
            ) = dispatch_scvt_ac_rk3_stage_prep_metal(
                mesh,
                m_s=m_s, Thm_s=Thm_s, Thm0=Thm0, u_face_s=u_c_s, u_xyz_s=u_a_s, w_s=w_s,
                dz_c=dz_c, dz_w_int=dz_w_int, z_c=state.z_c, q_load=q_load,
                area_e=area_e, zw_slope_e=zw_slope_e,
                visc_xyz=visc_u_a, du_ext_xyz=du_ext_a, visc_u_c=visc_u_c, du_ext_c=du_ext_c,
                sponge_w=sponge_w, dt_ac=dt_ac, beta_hevi=beta_hevi, dtau_stage=dtau,
                upwind_wt=0.0, compute_tend_c=True, eps_cb4=0.0, w_lid=w_lid,
            )
            if stage_idx == 0:
                udotz0 = u_dot_gradz_s.clone()
            is_last = stage_idx == 2
            m_s, Thm_s, u_c_new, w_s, uh_acc, om_acc = dispatch_scvt_fast_acoustic_metal(
                n_ac=n_ac, dt_ac=dt_ac, beta_hevi=beta_hevi, gravity=C.GRAVITY, accum_fluxes=is_last,
                m0=m0, Thm0=Thm0, u0=u0_c, w0=w0, udotz0=udotz0,
                edge_c4=edge_c4, cell_c4=cell_c4, hevi_a4=hevi_a4, hevi_b4=hevi_b4,
                p_cell_init=p_cell, k_slope_top=k_slope_top,
                tend_u_slow=tend_u_c_slow, tend_Thm_slow=tend_Thm_slow,
                sponge_c=sponge_c, sponge_w=sponge_w, area_e=area_e, zw_slope_e=zw_slope_e,
                Thm_ref=Thm_s, mesh=mesh, z0_slope_e=z0_slope_e, tend_w_slow=tend_w_slow,
                clone_out=False,
            )
            u_a_s = _closed_form_ac_stage_u_xyz(
                mesh, u0_a, tend_u_a_slow, u0_c, u_c_new, tend_u_c_slow, sponge_c, dt_ac, n_ac
            )
            u_c_s = u_c_new.clone() if is_last else u_c_new
            if is_last:
                w_s = w_s.clone()
                inv_nac = 1.0 / float(n_ac)
                uh_final = uh_acc * inv_nac
                om_final = om_acc * inv_nac
            del edge_c4, cell_c4, hevi_a4, hevi_b4, p_cell, k_slope_top, u_dot_gradz_s, tend_u_a_slow, tend_u_c_slow, tend_w_slow, uh_acc, om_acc
    else:
        udotz0 = torch.zeros_like(w0[1:-1])
        gamma = C.GAMMA_D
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

            tend_a_invisc = _compute_agrid_inviscid_slow_tendencies(
                mesh, u_a_s, u_c_s, w_tilde_s, dz_w_int, dtau, upwind_wt=0.0,
            )
            tend_u_a_slow = project_tangent_xyz(mesh, tend_a_invisc + visc_u_a + du_ext_a)
            # AOBA Formulation Eq. (8.7a): Blend 4th-order Coriolis deconvolution `(1 - w_lid) * P(cor_a)`
            # with upper-atmosphere `ker(R_exact)` PGF stabilization `-w_lid * pgf_s` so exact A-grid
            # geostrophic balance (`cor_a = -R_exact(pgf_s)`) reduces identically to `(1 - w_lid) * n2(pgf_s)`.
            cor_a = coriolis_xyz_cell(mesh, u_a_s)
            p_cell0 = pres_s + dp_dThm_s * (Thm0 - Thm_s)
            pgf_s = -(fac_z0 * (p_cell0[:, c1] - p_cell0[:, c0]) + fac_z1 * (0.5 * (p_cell0[:, c1] + p_cell0[:, c0]))) / (rtot_e * dc_e)
            w_lid_col = w_lid.unsqueeze(1)
            src_c = (1.0 - w_lid_col) * project_xyz_to_edges(mesh, cor_a) - w_lid_col * pgf_s
            delta_c = src_c - project_xyz_to_edges(mesh, reconstruct_xyz_from_edges(mesh, src_c))
            tend_u_c_slow = project_xyz_to_edges(mesh, tend_a_invisc) + visc_u_c + du_ext_c + delta_c

            w_int_s = w_s[1:-1]
            w_c0 = w_int_s[:, c0]
            w_c1 = w_int_s[:, c1]
            w_e = 0.5 * (w_c0 + w_c1) - 0.125 * torch.sign(u_int_e) * (w_c1 - w_c0)
            div_uw = compute_scvt_divergence(mesh, u_int_e * w_e)
            div_u_w = compute_scvt_divergence(mesh, u_int_e)
            adv_w_h = -div_uw + w_int_s * div_u_w
            if get_scvt_ws3_vertical_momentum():
                from aoba.scvt_dynamics import _compute_scvt_w_vadv_ws3

                tend_w_slow = adv_w_h + _compute_scvt_w_vadv_ws3(w_s, w_tilde_s, dz_c, dtau)
            else:
                dw_dz_dn = (w_int_s - w_s[:-2]) / dz_c[:-1]
                dw_dz_up = (w_s[2:] - w_int_s) / dz_c[1:]
                wp_w = torch.clamp(w_tilde_s, min=0.0)
                wn_w = torch.clamp(w_tilde_s, max=0.0)
                wp_w_eff = wp_w / torch.clamp(wp_w * (dtau / 0.45) / dz_c[:-1], min=1.0)
                wn_w_eff = wn_w / torch.clamp((-wn_w) * (dtau / 0.45) / dz_c[1:], min=1.0)
                tend_w_slow = adv_w_h - (wp_w_eff * dw_dz_dn + wn_w_eff * dw_dz_up)

            n_ac = resolve_rk3_stage_n_ac(stage_idx, dtau, dt_ac_max)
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
            w_k = w0
            udotz_k = udotz0
            uh_accum = torch.zeros_like(u0_c)
            om_accum = torch.zeros_like(w0)
            inv_sp_c = 1.0 / (1.0 + dt_ac * sponge_c)

            for _ in range(n_ac):
                p_k = pres_s + dp_dThm_s * (Thm_k - Thm_s)
                pgf_e = -(fac_z0 * (p_k[:, c1] - p_k[:, c0]) + fac_z1 * (0.5 * (p_k[:, c1] + p_k[:, c0]))) / (rtot_e * dc_e)
                u_c_next = (u_c_k + dt_ac * (tend_u_c_slow + pgf_e)) * inv_sp_c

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
                    th_lw = (dt_ac * om_mid / torch.clamp(m_k[1:-2] + m_k[2:-1], min=2.0e-5)) * (th_k[2:-1] - th_k[1:-2])
                    thw_adv = torch.cat([thw_adv[:1], th_c4 - 0.25 * sgn_om * th_d3 - th_lw, thw_adv[-1:]], dim=0)
                fTh_z_exp = torch.zeros_like(w_k)
                fTh_z_exp[1:-1] = om_old[1:-1] * thw_adv
                Thm_dag = Thm_k + dt_ac * (tend_Thm_slow - div_h_Thm - (fTh_z_exp[1:] - fTh_z_exp[:-1]))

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
                w_next[0] = (((area_e * u_c_next[0:1] * z0_slope_e)[:, mesh.edges_on_cell] * valid_ce).sum(dim=-1) / area_c)[0]
                w_next[1:-1] = torch.clamp(udotz_next + om_new[1:-1] / torch.clamp(rho_dw, min=1.0e-8), min=-120.0, max=120.0)

                if stage_idx == 2:
                    uh_accum = uh_accum + uh_k
                    om_accum = om_accum + ((1.0 - beta_hevi) * om_old + beta_hevi * om_new)

                m_k = m_next
                Thm_k = Thm_next
                u_c_k = u_c_next
                w_k = w_next
                udotz_k = udotz_next

            u_a_s = _closed_form_ac_stage_u_xyz(
                mesh, u0_a, tend_u_a_slow, u0_c, u_c_k, tend_u_c_slow, sponge_c, dt_ac, n_ac
            )
            m_s = m_k
            Thm_s = Thm_k
            u_c_s = u_c_k
            w_s = w_k
            if stage_idx == 2:
                inv_nac = 1.0 / float(n_ac)
                uh_final = uh_accum * inv_nac
                om_final = om_accum * inv_nac

    u_c_coupled, u_a_coupled, ac_rms_t = couple_ac_helmholtz(
        mesh,
        u_c_s,
        u_a_s,
        gamma_rot_a_to_c=gamma_rot_a_to_c,
        gamma_div_c_to_a=gamma_div_c_to_a,
        assume_tangent=True,
        compute_rms=compute_rms,
    )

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
    state.u_edge = u_c_coupled
    state.u_xyz = u_a_coupled
    state.w = w_s
    state.ac_diff_rms_t = ac_rms_t
    setattr(state, "_ac_diff_rms_ms", ac_rms_t)
    return uh_final, om_final
