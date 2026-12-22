"""Spherical Centroidal Voronoi Tessellation (SCVT) C-Grid Mesh, TRiSK Weights, & Earth2014 Builder.

Constructs the global quasi-uniform icosahedral hexagonal/pentagonal SCVT Voronoi mesh
(`N_cells = 10 * 4^glevel + 2`), computes exact spherical geometric quantities and skew-symmetric
TRiSK tangential reconstruction weights (`Thuburn et al., 2009`; `Ringler et al., 2010`), and
aggregates 5-arc-min `Earth2014` (`Hirt & Rexer, 2015`) into cell-mean elevation, subgrid
orographic tensor statistics for `Lott & Miller (1997)`, land/ocean/ice-sheet masks, and
coastal runoff routing tables.

References
----------
- Ringler, Ju, & Gunzburger (2008, Ocean Modelling, 22, 104-115):
  Spherical Centroidal Voronoi Tessellations via Lloyd relaxation.
- Thuburn, Ringler, Skamarock, & Klemp (2009, J. Comput. Phys., 228, 8321-8335, Eqs. 33-38) &
  Ringler, Thuburn, Klemp, & Skamarock (2010, J. Comput. Phys., 229, 3065-3090, Eqs. 21-26):
  Orthogonal C-grid operators and energy-conserving skew-symmetric TRiSK Coriolis weights
  `w_{e,e'} = R_{e,e'} * (A_{v1} / A_e +/- ...)`.
- Klemp (2011, Mon. Wea. Rev., 139, 2163-2177):
  Smoothed terrain-following (STF) coordinate surface smoothing.
- Hirt & Rexer (2015, Int. J. Appl. Earth Obs. Geoinf., 39, 103-112):
  5-arc-min `Earth2014` global topography, bathymetry, and ice-sheet thickness (`SUR2014`,
  `ICE2014`, `TBI2014`).
- Lott & Miller (1997, Q. J. R. Meteorol. Soc., 123, 101-127, Appendix A):
  Subgrid orographic standard deviation `mu`, RMS slope `sigma`, anisotropy `gamma`, and
  principal ridge angle `psi`.

AOBA Formulation Reference: Sec. 2.1-2.3, Eqs. (2.1)-(2.8) (SCVT Voronoi C-Grid, TRiSK Weights & Earth2014 Tensor).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_elem_metal,
    dispatch_scvt_project_winds_metal,
    dispatch_scvt_reconstruct_winds_metal,
)
from aoba.runtime import ensure_earth2014_data


@dataclass
class SCVTMesh:
    """Global SCVT orthogonal Voronoi C-grid mesh and Earth2014 boundary tensors."""

    glevel: int
    n_cells: int
    n_edges: int
    n_verts: int

    # Cell centers [n_cells]
    lat_cell: torch.Tensor          # Latitude [rad] in [-pi/2, pi/2]
    lon_cell: torch.Tensor          # Longitude [rad] in [-pi, pi]
    xyz_cell: torch.Tensor          # Unit-sphere Cartesian coordinates [n_cells, 3]
    area_cell: torch.Tensor         # Exact spherical Voronoi area A_i [m^2]
    f_cell: torch.Tensor            # Cell Coriolis parameter 2 * Omega * sin(lat) [s^-1]

    # Edges [n_edges]: normal vector points from cell_e[0] -> cell_e[1]
    lat_edge: torch.Tensor          # Edge midpoint latitude [rad]
    lon_edge: torch.Tensor          # Edge midpoint longitude [rad]
    f_edge: torch.Tensor            # Edge Coriolis parameter [s^-1]
    dc_edge: torch.Tensor           # Geodesic distance between cell_e[0] and cell_e[1] [m]
    dv_edge: torch.Tensor           # Voronoi primal edge length between vert_e[0] and vert_e[1] [m]
    area_edge: torch.Tensor         # Edge diamond area 0.5 * dc_edge * dv_edge [m^2]
    cells_on_edge: torch.Tensor     # [n_edges, 2] int64: (cell_0, cell_1)
    verts_on_edge: torch.Tensor     # [n_edges, 2] int64: (vert_0, vert_1) oriented so t_e = n_e x r_e -> v0->v1
    east_normal_edge: torch.Tensor  # Zonal component of unit normal n_e . e_east [n_edges]
    north_normal_edge: torch.Tensor # Meridional component of unit normal n_e . e_north [n_edges]

    # Cell-to-edge stencil [n_cells, max_deg=6] (padded with -1 / 0.0 for the 12 pentagons)
    edges_on_cell: torch.Tensor     # [n_cells, 6] int64 (valid edge index or 0 when sign == 0)
    edge_sign_on_cell: torch.Tensor # [n_cells, 6] float: +1 if outward from cell, -1 if inward, 0 if pad
    n_edges_on_cell: torch.Tensor   # [n_cells] int64 (5 or 6)

    # Vertex (dual triangle) quantities [n_verts, 3]
    area_vert: torch.Tensor         # Dual spherical triangle area A_v [n_verts] [m^2]
    f_vert: torch.Tensor            # Vertex Coriolis parameter [n_verts] [s^-1]
    edges_on_vert: torch.Tensor     # [n_verts, 3] int64
    edge_sign_on_vert: torch.Tensor # [n_verts, 3] float (+1/-1 for Stokes circulation curl)

    # Exact skew-symmetric TRiSK tangential velocity weights [n_edges, 10]
    trisk_edges: torch.Tensor       # [n_edges, 10] int64 neighbor edge indices e'
    trisk_weights: torch.Tensor     # [n_edges, 10] float weights w_{e,e'} (Ringler et al., 2010, Eq. 23)

    # Earth2014 surface & subgrid orographic boundary fields [n_cells]
    surf_type: torch.Tensor         # [n_cells] int64: 0=Ocean, 1=Land, 2=IceSheet
    ocean_frac: torch.Tensor        # [n_cells] float in [0, 1]
    icesheet_frac: torch.Tensor     # [n_cells] float in [0, 1]
    z_topo: torch.Tensor            # Cell-mean surface elevation [m]
    z_topo_smooth: torch.Tensor     # Laplacian-smoothed elevation for Klemp STF coordinate [m]
    sigma_topo: torch.Tensor        # Subgrid elevation std-dev mu [m] (Lott & Miller, 1997)
    slope_topo: torch.Tensor        # Subgrid RMS terrain slope sigma [-] (Lott & Miller, 1997)
    aniso_topo: torch.Tensor        # Subgrid anisotropy gamma in [0, 1] [-] (Lott & Miller, 1997)
    angle_topo: torch.Tensor        # Subgrid ridge orientation psi [rad] (Lott & Miller, 1997)
    coastal_ocean_idx: torch.Tensor # [n_cells] int64 nearest ocean cell index for river/glacier runoff
    z_bed: torch.Tensor | None = None       # Cell-mean subglacial bedrock/bathymetry elevation [m] (Earth2014 BED2014)
    h_ice_init: torch.Tensor | None = None  # Cell-mean initial ice-sheet thickness [m] (Earth2014 ICE2014)
    z_min_land: torch.Tensor | None = None  # Minimum non-ocean surface elevation in cell [m] (Earth2014 SUR2014 valley floor)
    lake_basin_frac_bed: torch.Tensor | None = None  # Solid-Earth bedrock depression area fraction (SUR > BED, non-ocean/ice) [-]
    lake_basin_vol_bed: torch.Tensor | None = None   # Cell-mean bedrock depression depth (volume / area_cell) [m]

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "SCVTMesh":
        """Move all mesh tensors to target compute device (`cpu` or `mps`) and float `dtype`."""
        dev = torch.device(device)
        fields = {}
        for name in self.__dataclass_fields__:
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                if val.is_floating_point():
                    fields[name] = val.to(device=dev, dtype=dtype)
                else:
                    fields[name] = val.to(device=dev)
            else:
                fields[name] = val
        out = SCVTMesh(**fields)
        for attr in ("is_planar", "planar_nx", "planar_ny", "planar_dx_m", "_dc_edge_min_m", "_dc_edge_mean_m", "_planet_radius_m", "_agrid_basis_cpu64"):
            if hasattr(self, attr):
                setattr(out, attr, getattr(self, attr))
        for tattr in ("planar_x_m", "planar_y_m", "planar_hex_verts_m", "planar_outer_hex_m"):
            if hasattr(self, tattr):
                tv = getattr(self, tattr)
                setattr(out, tattr, tv.to(device=dev, dtype=dtype) if isinstance(tv, torch.Tensor) else tv)
        return out


# ---------------------------------------------------------------------------
# 1. Icosahedral Subdivision & Spherical Lloyd SCVT Relaxation
# ---------------------------------------------------------------------------
def _icosahedron_generators(glevel: int) -> np.ndarray:
    """Generate `N = 10 * 4^glevel + 2` points on unit sphere by midpoint subdivision."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(glevel):
        n_v_prev = verts.shape[0]
        e_pairs = np.sort(
            np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2),
            axis=1,
        )
        uniq_edges, inv = np.unique(e_pairs, axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)

        mids = verts[uniq_edges[:, 0]] + verts[uniq_edges[:, 1]]
        mids /= np.maximum(np.linalg.norm(mids, axis=1, keepdims=True), 1.0e-15)
        verts = np.vstack([verts, mids])

        i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
        m01 = n_v_prev + inv[:, 0]
        m12 = n_v_prev + inv[:, 1]
        m20 = n_v_prev + inv[:, 2]
        faces = np.concatenate(
            [
                np.column_stack([i0, m01, m20]),
                np.column_stack([i1, m12, m01]),
                np.column_stack([i2, m20, m12]),
                np.column_stack([m01, m12, m20]),
            ],
            axis=0,
        )

    verts /= np.maximum(np.linalg.norm(verts, axis=1, keepdims=True), 1.0e-15)
    return verts


def _spherical_triangle_area_unit(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact spherical excess area of triangles `(a, b, c)` on unit sphere via Eriksson's formula."""
    det = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    denom = (
        1.0
        + np.einsum("ij,ij->i", a, b)
        + np.einsum("ij,ij->i", b, c)
        + np.einsum("ij,ij->i", c, a)
    )
    return 2.0 * np.arctan2(det, np.maximum(denom, 1.0e-15))


def _circumcenters_on_sphere(pts: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Compute outward unit-sphere circumcenters of spherical Delaunay triangles `simplices`."""
    p0 = pts[simplices[:, 0]]
    p1 = pts[simplices[:, 1]]
    p2 = pts[simplices[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    # Ensure outward orientation (dot with triangle centroid > 0)
    cent = (p0 + p1 + p2) / 3.0
    flip = np.einsum("ij,ij->i", n, cent) < 0.0
    n[flip] *= -1.0
    norm = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-15)
    return n / norm


def _lloyd_relax_scvt(pts: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Relax points toward a Spherical Centroidal Voronoi Tessellation (Ringler et al., 2008)."""
    cur = pts.copy()
    n_cells = cur.shape[0]
    for _ in range(n_iter):
        hull = ConvexHull(cur)
        tris = hull.simplices.copy()
        v_xyz = _circumcenters_on_sphere(cur, tris)
        # Orient each Delaunay triangle CCW around outward normal
        p0, p1, p2 = cur[tris[:, 0]], cur[tris[:, 1]], cur[tris[:, 2]]
        neg = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), v_xyz) < 0.0
        tris[neg, 1], tris[neg, 2] = tris[neg, 2].copy(), tris[neg, 1].copy()

        # Accumulate area-weighted centroids around each generator using edge midpoints
        new_cent = np.zeros_like(cur)
        for loc in range(3):
            ia = tris[:, loc]
            ib = tris[:, (loc + 1) % 3]
            mid = cur[ia] + cur[ib]
            mid /= np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1.0e-15)
            # Sub-triangle (cur[ia], mid, v_xyz) belongs to cell ia; (mid, cur[ib], v_xyz) to ib
            w_a = _spherical_triangle_area_unit(cur[ia], mid, v_xyz)
            c_a = cur[ia] + mid + v_xyz
            c_a /= np.maximum(np.linalg.norm(c_a, axis=1, keepdims=True), 1.0e-15)
            np.add.at(new_cent, ia, w_a[:, None] * c_a)

            w_b = _spherical_triangle_area_unit(mid, cur[ib], v_xyz)
            c_b = mid + cur[ib] + v_xyz
            c_b /= np.maximum(np.linalg.norm(c_b, axis=1, keepdims=True), 1.0e-15)
            np.add.at(new_cent, ib, w_b[:, None] * c_b)

        cur = new_cent / np.maximum(np.linalg.norm(new_cent, axis=1, keepdims=True), 1.0e-15)
    return cur


# ---------------------------------------------------------------------------
# 2. Complete Topology, Spherical Areas, & Skew-Symmetric TRiSK Weights
# ---------------------------------------------------------------------------
def _spherical_hilbert_order(xyz: np.ndarray) -> np.ndarray:
    """Return deterministic 64-bit cubed-sphere Hilbert space-filling curve permutation for `[N, 3]` points.

    Co-locates Voronoi cells, dual vertices, and edges in GPU L1/L2 cache lines across Glevel 0..9.
    """
    n = int(xyz.shape[0])
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    ax = np.abs(x)
    ay = np.abs(y)
    az = np.abs(z)
    dom_x = (ax >= ay) & (ax >= az)
    dom_y = (~dom_x) & (ay >= az)

    # Hamiltonian face cycle: 0:+X, 1:+Y, 2:-X, 3:-Y, 4:+Z, 5:-Z
    face = np.empty(n, dtype=np.uint64)
    u = np.empty(n, dtype=np.float64)
    v = np.empty(n, dtype=np.float64)

    px = dom_x & (x >= 0.0)
    nx = dom_x & (~px)
    py = dom_y & (y >= 0.0)
    ny = dom_y & (~py)
    dom_z = ~(dom_x | dom_y)
    pz = dom_z & (z >= 0.0)
    nz_m = dom_z & (~pz)

    face[px] = 0
    u[px] = y[px] / np.maximum(ax[px], 1.0e-15)
    v[px] = z[px] / np.maximum(ax[px], 1.0e-15)

    face[py] = 1
    u[py] = -x[py] / np.maximum(ay[py], 1.0e-15)
    v[py] = z[py] / np.maximum(ay[py], 1.0e-15)

    face[nx] = 2
    u[nx] = -y[nx] / np.maximum(ax[nx], 1.0e-15)
    v[nx] = z[nx] / np.maximum(ax[nx], 1.0e-15)

    face[ny] = 3
    u[ny] = x[ny] / np.maximum(ay[ny], 1.0e-15)
    v[ny] = z[ny] / np.maximum(ay[ny], 1.0e-15)

    face[pz] = 4
    u[pz] = y[pz] / np.maximum(az[pz], 1.0e-15)
    v[pz] = -x[pz] / np.maximum(az[pz], 1.0e-15)

    face[nz_m] = 5
    u[nz_m] = y[nz_m] / np.maximum(az[nz_m], 1.0e-15)
    v[nz_m] = x[nz_m] / np.maximum(az[nz_m], 1.0e-15)

    # Equiangular projection -> 16-bit integer grid [0, 65535]
    inv_pi4 = 4.0 / np.pi
    xi = np.clip(0.5 * (1.0 + np.arctan(u) * inv_pi4), 0.0, 1.0 - 1.0e-12)
    yi = np.clip(0.5 * (1.0 + np.arctan(v) * inv_pi4), 0.0, 1.0 - 1.0e-12)
    ix = (xi * 65536.0).astype(np.uint64)
    iy = (yi * 65536.0).astype(np.uint64)

    # Vectorized 16-bit 2D Hilbert curve index h32 in [0, 2^32 - 1]
    h32 = np.zeros(n, dtype=np.uint64)
    for bit in range(15, -1, -1):
        s = np.uint64(1 << bit)
        rx = (ix >> np.uint64(bit)) & np.uint64(1)
        ry = (iy >> np.uint64(bit)) & np.uint64(1)
        h32 += (s * s) * ((np.uint64(3) * rx) ^ ry)
        rot = ry == 0
        flip = rot & (rx == 1)
        ix = np.where(flip, (s - np.uint64(1)) - ix, ix)
        iy = np.where(flip, (s - np.uint64(1)) - iy, iy)
        ix_sw = np.where(rot, iy, ix)
        iy_sw = np.where(rot, ix, iy)
        ix, iy = ix_sw, iy_sw

    key64 = (face << np.uint64(32)) | h32
    return np.argsort(key64, kind="mergesort").astype(np.int64)


def _build_voronoi_cgrid_topology(
    xyz_cell: np.ndarray,
    radius: float,
) -> dict[str, np.ndarray]:
    """Build exact Voronoi C-grid topology and Ringler et al. (2010, Eq. 23) TRiSK weights."""
    n_cells = xyz_cell.shape[0]
    hull = ConvexHull(xyz_cell)
    tris = hull.simplices.copy()
    n_verts = tris.shape[0]

    xyz_vert = _circumcenters_on_sphere(xyz_cell, tris)
    # Order dual vertices along the Spherical Hilbert curve for L1/L2 cache locality
    ord_v = _spherical_hilbert_order(xyz_vert)
    tris = tris[ord_v].copy()
    xyz_vert = xyz_vert[ord_v].copy()
    # Orient every Delaunay triangle CCW around outward `xyz_vert`
    p0, p1, p2 = xyz_cell[tris[:, 0]], xyz_cell[tris[:, 1]], xyz_cell[tris[:, 2]]
    neg = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), xyz_vert) < 0.0
    tris[neg, 1], tris[neg, 2] = tris[neg, 2].copy(), tris[neg, 1].copy()

    # Dual spherical triangle areas A_v [m^2]
    area_vert_unit = _spherical_triangle_area_unit(
        xyz_cell[tris[:, 0]], xyz_cell[tris[:, 1]], xyz_cell[tris[:, 2]]
    )
    area_vert = area_vert_unit * (radius * radius)

    # Vectorized Delaunay edge -> two incident dual vertices (v_left, v_right)
    raw_a = tris[:, [0, 1, 2]].ravel()
    raw_b = tris[:, [1, 2, 0]].ravel()
    raw_v = np.repeat(np.arange(n_verts, dtype=np.int64), 3)
    c_lo = np.minimum(raw_a, raw_b)
    c_hi = np.maximum(raw_a, raw_b)
    ord_e = np.lexsort((raw_v, c_hi, c_lo))

    n_edges = (3 * n_verts) // 2
    c0 = c_lo[ord_e].reshape(n_edges, 2)[:, 0].copy()
    c1 = c_hi[ord_e].reshape(n_edges, 2)[:, 0].copy()
    v_pair = raw_v[ord_e].reshape(n_edges, 2)
    v0 = v_pair[:, 0].copy()
    v1 = v_pair[:, 1].copy()

    # Edge midpoint on Voronoi segment, sorted along the Spherical Hilbert curve
    re = xyz_vert[v0] + xyz_vert[v1]
    re /= np.maximum(np.linalg.norm(re, axis=1, keepdims=True), 1.0e-15)
    ord_eh = _spherical_hilbert_order(re)
    c0 = c0[ord_eh].copy()
    c1 = c1[ord_eh].copy()
    v0 = v0[ord_eh].copy()
    v1 = v1[ord_eh].copy()
    re = re[ord_eh].copy()
    xyz_edge = re

    # Unit normal n_e tangent to sphere at re pointing from c0 -> c1
    r0 = xyz_cell[c0]
    r1 = xyz_cell[c1]
    n_raw = r1 - r0
    n_raw = n_raw - np.einsum("ij,ij->i", n_raw, re)[:, None] * re
    n_e = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1.0e-15)

    # Right-handed tangential unit vector t_e = r_e x n_e (so n_e x t_e = +r_e outward)
    t_e = np.cross(re, n_e)
    swap = np.einsum("ij,ij->i", xyz_vert[v1] - xyz_vert[v0], t_e) < 0.0
    v0_sw = v0[swap]
    v0[swap] = v1[swap]
    v1[swap] = v0_sw

    cells_on_edge = np.column_stack([c0, c1])
    verts_on_edge = np.column_stack([v0, v1])

    # Great-circle lengths dc_edge and dv_edge [m]
    dc_edge = radius * np.arccos(np.clip(np.einsum("ij,ij->i", r0, r1), -1.0, 1.0))
    dv_edge = radius * np.arccos(np.clip(np.einsum("ij,ij->i", xyz_vert[v0], xyz_vert[v1]), -1.0, 1.0))

    # Local eastward & northward unit vectors at edge midpoint
    lon_e = np.arctan2(re[:, 1], re[:, 0])
    lat_e = np.arcsin(np.clip(re[:, 2], -1.0, 1.0))
    sin_lon_e = np.sin(lon_e)
    cos_lon_e = np.cos(lon_e)
    sin_lat_e = np.sin(lat_e)
    cos_lat_e = np.cos(lat_e)
    east_normal = n_e[:, 0] * (-sin_lon_e) + n_e[:, 1] * cos_lon_e
    north_normal = (
        n_e[:, 0] * (-sin_lat_e * cos_lon_e)
        + n_e[:, 1] * (-sin_lat_e * sin_lon_e)
        + n_e[:, 2] * cos_lat_e
    )

    # Vectorized CCW edge ordering around each cell (+1 outward for c0, -1 inward for c1)
    e_arange = np.arange(n_edges, dtype=np.int64)
    he_cell = np.concatenate([c0, c1])
    he_edge = np.concatenate([e_arange, e_arange])
    he_sgn = np.concatenate([np.ones(n_edges, dtype=np.float64), -np.ones(n_edges, dtype=np.float64)])
    he_side = np.concatenate([np.zeros(n_edges, dtype=np.int64), np.ones(n_edges, dtype=np.int64)])

    lon_c = np.arctan2(xyz_cell[:, 1], xyz_cell[:, 0])
    lat_c = np.arcsin(np.clip(xyz_cell[:, 2], -1.0, 1.0))
    sin_lon_c = np.sin(lon_c)
    cos_lon_c = np.cos(lon_c)
    sin_lat_c = np.sin(lat_c)
    cos_lat_c = np.cos(lat_c)
    ex_c = np.column_stack([-sin_lon_c, cos_lon_c, np.zeros(n_cells, dtype=np.float64)])
    ey_c = np.column_stack([-sin_lat_c * cos_lon_c, -sin_lat_c * sin_lon_c, cos_lat_c])

    diff_he = xyz_edge[he_edge] - xyz_cell[he_cell]
    ang_he = np.arctan2(
        np.einsum("ij,ij->i", diff_he, ey_c[he_cell]),
        np.einsum("ij,ij->i", diff_he, ex_c[he_cell]),
    )
    he_ord = np.lexsort((ang_he, he_cell))
    he_cell_s = he_cell[he_ord]
    he_edge_s = he_edge[he_ord]
    he_sgn_s = he_sgn[he_ord]
    he_side_s = he_side[he_ord]

    n_edges_on_cell = np.bincount(he_cell_s, minlength=n_cells).astype(np.int64)
    cell_starts = np.cumsum(n_edges_on_cell) - n_edges_on_cell
    slot_k = np.arange(2 * n_edges, dtype=np.int64) - np.repeat(cell_starts, n_edges_on_cell)
    valid_k = slot_k < 6

    edges_on_cell = np.zeros((n_cells, 6), dtype=np.int64)
    edge_sign_on_cell = np.zeros((n_cells, 6), dtype=np.float64)
    edges_on_cell[he_cell_s[valid_k], slot_k[valid_k]] = he_edge_s[valid_k]
    edge_sign_on_cell[he_cell_s[valid_k], slot_k[valid_k]] = he_sgn_s[valid_k]

    pos_in_c0 = np.zeros(n_edges, dtype=np.int64)
    pos_in_c1 = np.zeros(n_edges, dtype=np.int64)
    is_s0 = he_side_s == 0
    is_s1 = he_side_s == 1
    pos_in_c0[he_edge_s[is_s0]] = slot_k[is_s0]
    pos_in_c1[he_edge_s[is_s1]] = slot_k[is_s1]

    # Exact spherical Voronoi cell area & per-corner kite sub-sector areas R_{i, v}
    active_slot = np.arange(6, dtype=np.int64)[None, :] < n_edges_on_cell[:, None]
    v_start_arr = np.where(edge_sign_on_cell > 0.0, v0[edges_on_cell], v1[edges_on_cell])
    v_end_arr = np.where(edge_sign_on_cell > 0.0, v1[edges_on_cell], v0[edges_on_cell])
    a1_arr = np.zeros((n_cells, 6), dtype=np.float64)
    a2_arr = np.zeros((n_cells, 6), dtype=np.float64)
    for k in range(6):
        act = active_slot[:, k]
        if not np.any(act):
            continue
        rc_k = xyz_cell[act]
        re_k = xyz_edge[edges_on_cell[act, k]]
        vs_k = xyz_vert[v_start_arr[act, k]]
        ve_k = xyz_vert[v_end_arr[act, k]]
        a1_arr[act, k] = _spherical_triangle_area_unit(rc_k, vs_k, re_k) * (radius * radius)
        a2_arr[act, k] = _spherical_triangle_area_unit(rc_k, re_k, ve_k) * (radius * radius)

    area_cell = (a1_arr + a2_arr).sum(axis=1)
    kite_at_vend = np.zeros((n_cells, 6), dtype=np.float64)
    for m in range(6):
        act_m = active_slot[:, m : m + 1]
        kite_at_vend += np.where(act_m & (v_start_arr[:, m : m + 1] == v_end_arr), a1_arr[:, m : m + 1], 0.0)
        kite_at_vend += np.where(act_m & (v_end_arr[:, m : m + 1] == v_end_arr), a2_arr[:, m : m + 1], 0.0)

    # Dual vertex incident edge connectivity & CCW curl orientation
    ve_seq = np.concatenate([2 * e_arange, 2 * e_arange + 1])
    ve_v = np.concatenate([v0, v1])
    ve_e = np.concatenate([e_arange, e_arange])
    tau_ccw = np.cross(xyz_vert[ve_v], xyz_edge[ve_e] - xyz_vert[ve_v])
    ve_sgn = np.where(np.einsum("ij,ij->i", n_e[ve_e], tau_ccw) > 0.0, 1.0, -1.0)
    ve_ord = np.lexsort((ve_seq, ve_v))
    edges_on_vert = ve_e[ve_ord].reshape(n_verts, 3)
    edge_sign_on_vert = ve_sgn[ve_ord].reshape(n_verts, 3)

    # --- Exact TRiSK Tangential Reconstruction Weights w_{e, e'} (Thuburn et al., 2009, Eqs. 33-38;
    #     Ringler et al., 2010, Eq. 23) ---
    trisk_edges = np.zeros((n_edges, 10), dtype=np.int64)
    trisk_weights = np.zeros((n_edges, 10), dtype=np.float64)
    slot_cur = np.zeros(n_edges, dtype=np.int64)
    de_safe = np.maximum(dc_edge, 1.0)
    dv_safe = np.maximum(dv_edge, 1.0)

    for c_arr, pos_arr, sgn_e_val in ((c0, pos_in_c0, 1.0), (c1, pos_in_c1, -1.0)):
        deg_c = np.minimum(n_edges_on_cell[c_arr], 6)
        area_c = np.maximum(area_cell[c_arr], 1.0e-15)
        running_t = np.full(n_edges, 0.5, dtype=np.float64)
        for step in range(1, 6):
            act = step < deg_c
            prev_k = (pos_arr + step - 1) % deg_c
            curr_k = (pos_arr + step) % deg_c
            running_t = np.where(act, running_t - kite_at_vend[c_arr, prev_k] / area_c, running_t)
            ep = edges_on_cell[c_arr, curr_k]
            sgn_ep = edge_sign_on_cell[c_arr, curr_k]
            w_raw = sgn_e_val * sgn_ep * running_t * (dv_safe[ep] / de_safe)
            put = act & (slot_cur < 10)
            idx_put = np.flatnonzero(put)
            trisk_edges[idx_put, slot_cur[idx_put]] = ep[idx_put]
            trisk_weights[idx_put, slot_cur[idx_put]] = w_raw[idx_put]
            slot_cur[idx_put] += 1

    # Symmetrize pair weights (w_{e,e'}*de*le - w_{e',e}*de'*le') / 2 to eliminate 1e-15 FP asymmetry
    mask_s = np.arange(10, dtype=np.int64)[None, :] < slot_cur[:, None]
    e1_f = np.broadcast_to(e_arange[:, None], (n_edges, 10))[mask_s]
    s1_f = np.broadcast_to(np.arange(10, dtype=np.int64)[None, :], (n_edges, 10))[mask_s]
    e2_f = trisk_edges[mask_s]
    w1_f = trisk_weights[mask_s]
    key_fwd = e1_f * n_edges + e2_f
    ord_f = np.argsort(key_fwd)
    keys_sorted = key_fwd[ord_f]
    upper = np.flatnonzero(e1_f < e2_f)
    if upper.size > 0 and keys_sorted.size > 0:
        key_rev_u = e2_f[upper] * n_edges + e1_f[upper]
        pos_u = np.minimum(np.searchsorted(keys_sorted, key_rev_u), keys_sorted.size - 1)
        hit = keys_sorted[pos_u] == key_rev_u
        matched = upper[hit]
        peer = ord_f[pos_u[hit]]
        e1_m = e1_f[matched]
        e2_m = e2_f[matched]
        g1 = dv_edge[e1_m] * dc_edge[e1_m]
        g2 = dv_edge[e2_m] * dc_edge[e2_m]
        anti = 0.5 * (g1 * w1_f[matched] - g2 * w1_f[peer])
        trisk_weights[e1_m, s1_f[matched]] = anti / np.maximum(g1, 1.0)
        trisk_weights[e2_m, s1_f[peer]] = -anti / np.maximum(g2, 1.0)

    area_edge = 0.5 * dc_edge * dv_edge
    lat_cell = np.arcsin(np.clip(xyz_cell[:, 2], -1.0, 1.0))
    lon_cell = np.arctan2(xyz_cell[:, 1], xyz_cell[:, 0])
    lat_edge = np.arcsin(np.clip(xyz_edge[:, 2], -1.0, 1.0))
    lon_edge = np.arctan2(xyz_edge[:, 1], xyz_edge[:, 0])
    lat_vert = np.arcsin(np.clip(xyz_vert[:, 2], -1.0, 1.0))

    return {
        "lat_cell": lat_cell,
        "lon_cell": lon_cell,
        "xyz_cell": xyz_cell,
        "area_cell": area_cell,
        "lat_edge": lat_edge,
        "lon_edge": lon_edge,
        "dc_edge": dc_edge,
        "dv_edge": dv_edge,
        "area_edge": area_edge,
        "cells_on_edge": cells_on_edge,
        "verts_on_edge": verts_on_edge,
        "east_normal_edge": east_normal,
        "north_normal_edge": north_normal,
        "edges_on_cell": edges_on_cell,
        "edge_sign_on_cell": edge_sign_on_cell,
        "n_edges_on_cell": n_edges_on_cell,
        "area_vert": area_vert,
        "lat_vert": lat_vert,
        "edges_on_vert": edges_on_vert,
        "edge_sign_on_vert": edge_sign_on_vert,
        "trisk_edges": trisk_edges,
        "trisk_weights": trisk_weights,
    }


# ---------------------------------------------------------------------------
# 3. 5-arc-min Earth2014 Aggregation & Subgrid Orographic Tensor (Lott & Miller, 1997)
# ---------------------------------------------------------------------------
def _aggregate_earth2014_to_scvt(
    xyz_cell: np.ndarray,
    edges_on_cell: np.ndarray,
    n_edges_on_cell: np.ndarray,
    cells_on_edge: np.ndarray,
    earth2014_dir: Path,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """Aggregate 5-arc-min `Earth2014` (`SUR2014`, `ICE2014`, `TBI2014`) onto SCVT Voronoi cells.

    Computes exact cosine-latitude area-weighted cell means, surface types, coastal runoff targets,
    and Lott & Miller (1997, Appendix A) subgrid elevation standard deviation `mu`, RMS slope
    `sigma`, anisotropy `gamma`, and ridge orientation `psi`.
    """
    n_cells = xyz_cell.shape[0]
    sur_path = earth2014_dir / "Earth2014.SUR2014.5min.geod.bin"
    ice_path = earth2014_dir / "Earth2014.ICE2014.5min.geod.bin"
    tbi_path = earth2014_dir / "Earth2014.TBI2014.5min.geod.bin"
    bed_path = earth2014_dir / "Earth2014.BED2014.5min.geod.bin"

    sur_full = np.fromfile(sur_path, dtype=">i2").reshape(2160, 4320)[::stride, ::stride].astype(np.float32)
    ice_full = np.fromfile(ice_path, dtype=">i2").reshape(2160, 4320)[::stride, ::stride].astype(np.float32)
    tbi_full = np.fromfile(tbi_path, dtype=">i2").reshape(2160, 4320)[::stride, ::stride].astype(np.float32)
    if bed_path.exists():
        bed_full = np.fromfile(bed_path, dtype=">i2").reshape(2160, 4320)[::stride, ::stride].astype(np.float32)
    else:
        bed_full = sur_full - np.maximum(ice_full, 0.0)

    ny, nx = sur_full.shape
    dlat_rad = math.pi / ny
    dlon_rad = 2.0 * math.pi / nx
    lats = -0.5 * math.pi + (np.arange(ny, dtype=np.float32) + 0.5) * dlat_rad
    lons = -math.pi + (np.arange(nx, dtype=np.float32) + 0.5) * dlon_rad

    cos_lat = np.maximum(np.cos(lats), 1.0e-5)
    dy_m = C.EARTH_RADIUS * dlat_rad
    dx_m = C.EARTH_RADIUS * dlon_rad * cos_lat[:, None]

    # Central-difference subgrid terrain gradients dh/dx, dh/dy [m m^-1] for Lott & Miller (1997, App. A)
    dh_dx = (np.roll(sur_full, -1, axis=1) - np.roll(sur_full, 1, axis=1)) / (2.0 * dx_m)
    dh_dy = np.zeros_like(sur_full)
    dh_dy[1:-1] = (sur_full[2:] - sur_full[:-2]) / (2.0 * dy_m)

    is_ocean_px = ((sur_full == 0.0) & ((tbi_full < 0.0) | (bed_full < 0.0)) & (ice_full == 0.0)).astype(np.float32)
    is_ice_px = ((ice_full > 0.0) & (sur_full > 0.0)).astype(np.float32)
    # Pure solid-Earth bedrock depression depth (SUR > BED on non-ocean, non-ice pixels; zero prescribed lake masks)
    d_bath_px = np.where((is_ocean_px == 0.0) & (is_ice_px == 0.0) & (sur_full != 0.0), np.maximum(sur_full - bed_full, 0.0), 0.0).astype(np.float32)

    # Assign every 5-arc-min pixel to its nearest Voronoi generator on the unit sphere (exact Voronoi definition!)
    tree = cKDTree(xyz_cell)
    w_tot = np.zeros(n_cells, dtype=np.float64)
    sum_ocn = np.zeros(n_cells, dtype=np.float64)
    sum_ice = np.zeros(n_cells, dtype=np.float64)
    sum_ice_h = np.zeros(n_cells, dtype=np.float64)
    sum_bed = np.zeros(n_cells, dtype=np.float64)
    sum_h = np.zeros(n_cells, dtype=np.float64)
    sum_h2 = np.zeros(n_cells, dtype=np.float64)
    sum_hx2 = np.zeros(n_cells, dtype=np.float64)
    sum_hy2 = np.zeros(n_cells, dtype=np.float64)
    sum_hxy = np.zeros(n_cells, dtype=np.float64)
    sum_bath_frac = np.zeros(n_cells, dtype=np.float64)
    sum_bath_vol = np.zeros(n_cells, dtype=np.float64)
    z_min_land = np.full(n_cells, 1.0e9, dtype=np.float64)

    cos_lons = np.cos(lons)
    sin_lons = np.sin(lons)
    # Process in latitude chunks of 180 rows to keep peak RAM tiny (< 40 MB) and fast (~0.4 s)
    chunk = 180
    for j0 in range(0, ny, chunk):
        j1 = min(j0 + chunk, ny)
        clat = np.cos(lats[j0:j1])[:, None]
        slat = np.sin(lats[j0:j1])[:, None]
        px_x = (clat * cos_lons[None, :]).ravel()
        px_y = (clat * sin_lons[None, :]).ravel()
        px_z = np.broadcast_to(slat, (j1 - j0, nx)).ravel()
        px_xyz = np.column_stack([px_x, px_y, px_z])

        _, cid = tree.query(px_xyz, workers=-1)
        w_px = np.broadcast_to(cos_lat[j0:j1, None], (j1 - j0, nx)).ravel().astype(np.float64)

        h_c = sur_full[j0:j1].ravel().astype(np.float64)
        hx_c = dh_dx[j0:j1].ravel().astype(np.float64)
        hy_c = dh_dy[j0:j1].ravel().astype(np.float64)
        ocn_c = is_ocean_px[j0:j1].ravel()
        db_c = d_bath_px[j0:j1].ravel().astype(np.float64)

        np.add.at(w_tot, cid, w_px)
        np.add.at(sum_ocn, cid, w_px * ocn_c)
        np.add.at(sum_ice, cid, w_px * is_ice_px[j0:j1].ravel())
        np.add.at(sum_ice_h, cid, w_px * (is_ice_px[j0:j1] * np.maximum(ice_full[j0:j1], 0.0)).ravel())
        np.add.at(sum_bed, cid, w_px * bed_full[j0:j1].ravel())
        np.add.at(sum_h, cid, w_px * h_c)
        np.add.at(sum_h2, cid, w_px * h_c * h_c)
        np.add.at(sum_hx2, cid, w_px * hx_c * hx_c)
        np.add.at(sum_hy2, cid, w_px * hy_c * hy_c)
        np.add.at(sum_hxy, cid, w_px * hx_c * hy_c)
        np.add.at(sum_bath_frac, cid, w_px * (db_c > 0.5))
        np.add.at(sum_bath_vol, cid, w_px * db_c)
        non_ocn = ocn_c == 0.0
        if np.any(non_ocn):
            np.minimum.at(z_min_land, cid[non_ocn], h_c[non_ocn])

    # Guard high-resolution meshes (e.g. Glevel >= 9) where an SCVT cell receives zero Earth2014 pixels:
    # directly sample the nearest pixel by (lat, lon) so no empty cell defaults to 0 m land.
    empty = w_tot <= 0.0
    if np.any(empty):
        e_idx = np.flatnonzero(empty)
        lat_e = np.arcsin(np.clip(xyz_cell[e_idx, 2], -1.0, 1.0))
        lon_e = np.arctan2(xyz_cell[e_idx, 1], xyz_cell[e_idx, 0])
        j_e = np.clip(np.rint((lat_e + 0.5 * math.pi) / dlat_rad - 0.5).astype(np.int64), 0, ny - 1)
        i_e = np.mod(np.rint((lon_e + math.pi) / dlon_rad - 0.5).astype(np.int64), nx)
        h_e = sur_full[j_e, i_e].astype(np.float64)
        hx_e = dh_dx[j_e, i_e].astype(np.float64)
        hy_e = dh_dy[j_e, i_e].astype(np.float64)
        ocn_e = is_ocean_px[j_e, i_e].astype(np.float64)
        ice_e = is_ice_px[j_e, i_e].astype(np.float64)
        ice_h_e = ice_e * np.maximum(ice_full[j_e, i_e].astype(np.float64), 0.0)
        bed_e = bed_full[j_e, i_e].astype(np.float64)
        db_e = d_bath_px[j_e, i_e].astype(np.float64)
        w_tot[e_idx] = 1.0
        sum_ocn[e_idx] = ocn_e
        sum_ice[e_idx] = ice_e
        sum_ice_h[e_idx] = ice_h_e
        sum_bed[e_idx] = bed_e
        sum_h[e_idx] = h_e
        sum_h2[e_idx] = h_e * h_e
        sum_hx2[e_idx] = hx_e * hx_e
        sum_hy2[e_idx] = hy_e * hy_e
        sum_hxy[e_idx] = hx_e * hy_e
        sum_bath_frac[e_idx] = (db_e > 0.5).astype(np.float64)
        sum_bath_vol[e_idx] = db_e
        z_min_land[e_idx] = np.where(ocn_e == 0.0, h_e, z_min_land[e_idx])

    w_safe = np.maximum(w_tot, 1.0e-12)
    ocean_frac = np.clip(sum_ocn / w_safe, 0.0, 1.0)
    icesheet_frac = np.clip(sum_ice / w_safe, 0.0, 1.0)
    land_frac = np.clip(1.0 - ocean_frac - icesheet_frac, 0.0, 1.0)

    # Dominant surface type: 0 = Ocean (ocean_frac >= 0.5), else 2 = IceSheet if ice >= land, else 1 = Land
    surf_type = np.where(ocean_frac >= 0.5, 0, np.where(icesheet_frac >= land_frac, 2, 1)).astype(np.int64)

    z_topo = sum_h / w_safe
    # Zero mean surface elevation over open-ocean cells
    z_topo = np.where(surf_type == 0, 0.0, z_topo)
    h_ice_init = np.where(surf_type == 0, 0.0, np.maximum(sum_ice_h / w_safe, 0.0))
    z_bed = sum_bed / w_safe
    z_min_land = np.where((surf_type == 0) | (z_min_land > 1.0e8), z_topo, z_min_land)
    lake_basin_frac_bed = np.where(surf_type == 1, np.clip(sum_bath_frac / w_safe, 0.0, 1.0), 0.0)
    lake_basin_vol_bed = np.where(surf_type == 1, np.maximum(sum_bath_vol / w_safe, 0.0), 0.0)

    var_h = np.maximum(sum_h2 / w_safe - (sum_h / w_safe) ** 2, 0.0)
    sigma_topo = np.where(surf_type == 0, 0.0, np.sqrt(var_h))

    # Lott & Miller (1997, Appendix A, Eqs. A1-A5): gradient tensor K, M, L -> psi, gamma, sigma
    hx2 = sum_hx2 / w_safe
    hy2 = sum_hy2 / w_safe
    hxy = sum_hxy / w_safe

    k_lm = 0.5 * (hx2 + hy2)
    m_lm = 0.5 * (hx2 - hy2)
    l_lm = hxy
    amp_lm = np.sqrt(m_lm * m_lm + l_lm * l_lm)

    angle_topo = 0.5 * np.arctan2(l_lm, m_lm)
    # Principal variances along & across ridge: lambda_1 = K + amp, lambda_2 = K - amp
    lam1 = np.maximum(k_lm + amp_lm, 1.0e-12)
    lam2 = np.maximum(k_lm - amp_lm, 0.0)
    aniso_topo = np.where(surf_type == 0, 1.0, np.sqrt(lam2 / lam1))
    slope_topo = np.where(surf_type == 0, 0.0, np.sqrt(hx2 + hy2))

    # Klemp (2011) 2-pass conservative Laplacian terrain smoothing for numerical metric smoothness
    z_smooth = z_topo.copy()
    cell_ids = np.arange(n_cells, dtype=np.int64)
    deg_safe = np.maximum(n_edges_on_cell, 1).astype(np.float64)
    for _ in range(2):
        nb_sum = np.zeros(n_cells, dtype=np.float64)
        for k in range(6):
            act_k = k < n_edges_on_cell
            e_k = edges_on_cell[:, k]
            c0_k, c1_k = cells_on_edge[e_k, 0], cells_on_edge[e_k, 1]
            nb_k = np.where(c0_k == cell_ids, c1_k, c0_k)
            nb_sum += np.where(act_k, z_smooth[nb_k], 0.0)
        z_next = 0.75 * z_smooth + 0.25 * (nb_sum / deg_safe)
        z_smooth = np.where(surf_type == 0, 0.0, z_next)

    # Nearest ocean cell index on unit sphere for conservative river & glacial runoff routing
    ocn_indices = np.where(surf_type == 0)[0]
    if len(ocn_indices) > 0:
        ocn_tree = cKDTree(xyz_cell[ocn_indices])
        _, nearest_loc = ocn_tree.query(xyz_cell)
        coastal_ocean_idx = ocn_indices[nearest_loc].astype(np.int64)
    else:
        coastal_ocean_idx = np.arange(n_cells, dtype=np.int64)

    return {
        "surf_type": surf_type,
        "ocean_frac": ocean_frac,
        "icesheet_frac": icesheet_frac,
        "z_topo": z_topo,
        "z_topo_smooth": z_smooth,
        "sigma_topo": sigma_topo,
        "slope_topo": slope_topo,
        "aniso_topo": aniso_topo,
        "angle_topo": angle_topo,
        "coastal_ocean_idx": coastal_ocean_idx,
        "z_bed": z_bed,
        "h_ice_init": h_ice_init,
        "z_min_land": z_min_land,
        "lake_basin_frac_bed": lake_basin_frac_bed,
        "lake_basin_vol_bed": lake_basin_vol_bed,
    }


_SCVT_CACHE_SCHEMA_VERSION = 4

_SCVT_TOPO_KEYS: tuple[str, ...] = (
    "lat_cell", "lon_cell", "xyz_cell", "area_cell",
    "lat_edge", "lon_edge", "dc_edge", "dv_edge", "area_edge",
    "cells_on_edge", "verts_on_edge", "east_normal_edge", "north_normal_edge",
    "edges_on_cell", "edge_sign_on_cell", "n_edges_on_cell",
    "lat_vert", "area_vert", "edges_on_vert", "edge_sign_on_vert",
    "trisk_edges", "trisk_weights",
)

_SCVT_BNDRY_KEYS: tuple[str, ...] = (
    "surf_type", "ocean_frac", "icesheet_frac",
    "z_topo", "z_topo_smooth", "sigma_topo", "slope_topo", "aniso_topo", "angle_topo",
    "coastal_ocean_idx", "z_bed", "h_ice_init", "z_min_land",
    "lake_basin_frac_bed", "lake_basin_vol_bed",
)


def _scvt_mesh_cache_path(
    glevel: int,
    n_lloyd_iter: int,
    radius: float,
    has_earth2014: bool,
    stride: int,
    planet_preset: str = "earth",
) -> Path:
    """Return deterministic CF/UGRID Zarr v3 cache path under `aoba.get_output_dir()/_mesh_cache`."""
    import aoba

    cache_dir = aoba.get_output_dir() / "_mesh_cache"
    p_key = str(planet_preset or "earth").strip().lower()
    if p_key == "pangaea":
        e14_tag = f"scotese250ma_s{max(int(stride), 1)}"
    else:
        e14_tag = f"e14s{max(int(stride), 1)}" if has_earth2014 else "aqua"
    name = f"scvt_g{int(glevel)}_l{int(n_lloyd_iter)}_r{int(round(radius))}_{e14_tag}_v{_SCVT_CACHE_SCHEMA_VERSION}.zarr"
    return cache_dir / name


def _load_scvt_mesh_cache_zarr(cache_path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """Load cached SCVT topology & boundary arrays from a CF/UGRID Zarr v3 store, or return None."""
    if not cache_path.is_dir():
        return None
    try:
        import zarr

        grp = zarr.open_group(str(cache_path), mode="r")
        if int(grp.attrs.get("schema_version", -1)) != _SCVT_CACHE_SCHEMA_VERSION:
            return None
        topo = {k: np.asarray(grp[k][:]) for k in _SCVT_TOPO_KEYS}
        bndry = {k: np.asarray(grp[k][:]) for k in _SCVT_BNDRY_KEYS}
        return topo, bndry
    except Exception:
        return None


def _save_scvt_mesh_cache_zarr(
    cache_path: Path,
    glevel: int,
    radius: float,
    topo: dict[str, np.ndarray],
    bndry: dict[str, np.ndarray],
) -> None:
    """Atomically write SCVT topology & boundary arrays to a CF/UGRID Zarr v3 store."""
    import os
    import shutil
    import uuid
    import zarr

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.parent / f".{cache_path.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)
        grp = zarr.open_group(str(tmp_path), mode="w", zarr_format=3)
        grp.attrs.update({
            "cf_role": "mesh_topology",
            "topology_dimension": 2,
            "glevel": int(glevel),
            "n_cells": int(topo["lat_cell"].shape[0]),
            "n_edges": int(topo["dc_edge"].shape[0]),
            "n_verts": int(topo["area_vert"].shape[0]),
            "radius_m": float(radius),
            "schema_version": _SCVT_CACHE_SCHEMA_VERSION,
        })
        def _zarr_chunks(shape: tuple[int, ...]) -> tuple[int, ...]:
            return (min(shape[0], 1_048_576), *shape[1:]) if len(shape) >= 1 and shape[0] > 0 else shape

        for k in _SCVT_TOPO_KEYS:
            arr = topo[k]
            arr_store = arr.astype(np.float64) if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.int64)
            grp.create_array(k, data=arr_store, chunks=_zarr_chunks(arr_store.shape))
        for k in _SCVT_BNDRY_KEYS:
            arr = bndry[k]
            arr_store = arr.astype(np.float64) if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.int64)
            grp.create_array(k, data=arr_store, chunks=_zarr_chunks(arr_store.shape))
        if not cache_path.exists():
            try:
                os.replace(tmp_path, cache_path)
            except OSError:
                shutil.rmtree(tmp_path, ignore_errors=True)
        else:
            shutil.rmtree(tmp_path, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp_path, ignore_errors=True)


def build_scvt_mesh(
    glevel: int = 3,
    n_lloyd_iter: int = 12,
    use_earth2014: bool = True,
    earth2014_dir: str | Path = "data/boundary/earth2014_5min",
    earth2014_stride: int = 2,
    omega: float | None = None,
    radius: float | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    use_cache: bool | None = None,
    planet_preset: str = "earth",
) -> SCVTMesh:
    """Build complete SCVT Voronoi C-grid mesh (`glevel = 0..9`) on `device` with Zarr v3 disk cache."""
    import os

    omega = float(C.OMEGA_EARTH if omega is None else omega)
    radius = float(C.EARTH_RADIUS if radius is None else radius)
    p_key = str(planet_preset or "earth").strip().lower()
    use_e14_eff = bool(use_earth2014 and p_key != "pangaea")
    if use_e14_eff:
        try:
            e_dir = ensure_earth2014_data(earth2014_dir, auto_download=True)
        except Exception as exc:
            print(f"[AOBA Warning] Failed to auto-download Earth2014 ({exc}); falling back if cached.", flush=True)
            e_dir = Path(earth2014_dir)
    else:
        e_dir = Path(earth2014_dir)
    has_e14 = bool(use_e14_eff and (e_dir / "Earth2014.SUR2014.5min.geod.bin").exists())

    n_cells_est = 10 * (4 ** int(glevel)) + 2
    mean_dx_est = math.sqrt(4.0 * math.pi * (radius ** 2) / max(n_cells_est, 1))
    stride_eff = max(int(earth2014_stride), 1)
    if has_e14 and stride_eff > 1 and mean_dx_est < 2.5 * float(stride_eff) * 9260.0:
        stride_eff = 1

    enable_cache = (glevel >= 4) if use_cache is None else bool(use_cache)
    if os.environ.get("AOBA_DISABLE_MESH_CACHE", "0") == "1":
        enable_cache = False

    cache_path = (
        _scvt_mesh_cache_path(glevel, n_lloyd_iter, radius, has_e14, stride_eff, planet_preset=p_key)
        if enable_cache
        else None
    )
    cached = _load_scvt_mesh_cache_zarr(cache_path) if cache_path is not None else None
    if cached is not None:
        topo, bndry = cached
        n_cells = int(topo["lat_cell"].shape[0])
        n_edges = int(topo["dc_edge"].shape[0])
        n_verts = int(topo["area_vert"].shape[0])
    else:
        pts0 = _icosahedron_generators(glevel)
        xyz_raw = _lloyd_relax_scvt(pts0, n_iter=n_lloyd_iter) if n_lloyd_iter > 0 else pts0
        xyz_cell = xyz_raw[_spherical_hilbert_order(xyz_raw)].copy()
        topo = _build_voronoi_cgrid_topology(xyz_cell, radius=radius)

        n_cells = xyz_cell.shape[0]
        n_edges = topo["dc_edge"].shape[0]
        n_verts = topo["area_vert"].shape[0]

        if p_key == "pangaea":
            from aoba.planetary_presets import build_pangaea_boundary_fields

            bndry = build_pangaea_boundary_fields(
                xyz_cell=xyz_cell,
                lat_cell=topo["lat_cell"],
                lon_cell=topo["lon_cell"],
                edges_on_cell=topo["edges_on_cell"],
                n_edges_on_cell=topo["n_edges_on_cell"],
                cells_on_edge=topo["cells_on_edge"],
                stride=max(earth2014_stride, 1),
            )
        elif has_e14:
            bndry = _aggregate_earth2014_to_scvt(
                xyz_cell,
                topo["edges_on_cell"],
                topo["n_edges_on_cell"],
                topo["cells_on_edge"],
                e_dir,
                stride=stride_eff,
            )
        else:
            # Idealized aquaplanet / Held-Suarez flat boundary fallback
            bndry = {
                "surf_type": np.zeros(n_cells, dtype=np.int64),
                "ocean_frac": np.ones(n_cells, dtype=np.float64),
                "icesheet_frac": np.zeros(n_cells, dtype=np.float64),
                "z_topo": np.zeros(n_cells, dtype=np.float64),
                "z_topo_smooth": np.zeros(n_cells, dtype=np.float64),
                "sigma_topo": np.zeros(n_cells, dtype=np.float64),
                "slope_topo": np.zeros(n_cells, dtype=np.float64),
                "aniso_topo": np.ones(n_cells, dtype=np.float64),
                "angle_topo": np.zeros(n_cells, dtype=np.float64),
                "coastal_ocean_idx": np.arange(n_cells, dtype=np.int64),
                "z_bed": np.full(n_cells, -4000.0, dtype=np.float64),
                "h_ice_init": np.zeros(n_cells, dtype=np.float64),
                "z_min_land": np.zeros(n_cells, dtype=np.float64),
                "lake_basin_frac_bed": np.zeros(n_cells, dtype=np.float64),
                "lake_basin_vol_bed": np.zeros(n_cells, dtype=np.float64),
            }
        if cache_path is not None:
            _save_scvt_mesh_cache_zarr(cache_path, glevel, radius, topo, bndry)

    dev = torch.device(device)
    def _tf(arr: np.ndarray) -> torch.Tensor:
        np_dt = np.float64 if dtype == torch.float64 else np.float32
        return torch.from_numpy(arr.astype(np_dt)).to(device=dev, dtype=dtype)

    def _ti(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr.astype(np.int64)).to(device=dev)

    lat_cell_t = _tf(topo["lat_cell"])
    lat_edge_t = _tf(topo["lat_edge"])
    lat_vert_t = _tf(topo["lat_vert"])

    mesh_out = SCVTMesh(
        glevel=glevel,
        n_cells=n_cells,
        n_edges=n_edges,
        n_verts=n_verts,
        lat_cell=lat_cell_t,
        lon_cell=_tf(topo["lon_cell"]),
        xyz_cell=_tf(topo["xyz_cell"]),
        area_cell=_tf(topo["area_cell"]),
        f_cell=2.0 * omega * torch.sin(lat_cell_t),
        lat_edge=lat_edge_t,
        lon_edge=_tf(topo["lon_edge"]),
        f_edge=2.0 * omega * torch.sin(lat_edge_t),
        dc_edge=_tf(topo["dc_edge"]),
        dv_edge=_tf(topo["dv_edge"]),
        area_edge=_tf(topo["area_edge"]),
        cells_on_edge=_ti(topo["cells_on_edge"]),
        verts_on_edge=_ti(topo["verts_on_edge"]),
        east_normal_edge=_tf(topo["east_normal_edge"]),
        north_normal_edge=_tf(topo["north_normal_edge"]),
        edges_on_cell=_ti(topo["edges_on_cell"]),
        edge_sign_on_cell=_tf(topo["edge_sign_on_cell"]),
        n_edges_on_cell=_ti(topo["n_edges_on_cell"]),
        area_vert=_tf(topo["area_vert"]),
        f_vert=2.0 * omega * torch.sin(lat_vert_t),
        edges_on_vert=_ti(topo["edges_on_vert"]),
        edge_sign_on_vert=_tf(topo["edge_sign_on_vert"]),
        trisk_edges=_ti(topo["trisk_edges"]),
        trisk_weights=_tf(topo["trisk_weights"]),
        surf_type=_ti(bndry["surf_type"]),
        ocean_frac=_tf(bndry["ocean_frac"]),
        icesheet_frac=_tf(bndry["icesheet_frac"]),
        z_topo=_tf(bndry["z_topo"]),
        z_topo_smooth=_tf(bndry["z_topo_smooth"]),
        sigma_topo=_tf(bndry["sigma_topo"]),
        slope_topo=_tf(bndry["slope_topo"]),
        aniso_topo=_tf(bndry["aniso_topo"]),
        angle_topo=_tf(bndry["angle_topo"]),
        coastal_ocean_idx=_ti(bndry["coastal_ocean_idx"]),
        z_bed=_tf(bndry["z_bed"]),
        h_ice_init=_tf(bndry["h_ice_init"]),
        z_min_land=_tf(bndry["z_min_land"]),
        lake_basin_frac_bed=_tf(bndry["lake_basin_frac_bed"]),
        lake_basin_vol_bed=_tf(bndry["lake_basin_vol_bed"]),
    )
    mesh_out._dc_edge_min_m = float(topo["dc_edge"].min())
    mesh_out._dc_edge_mean_m = float(topo["dc_edge"].mean())
    return mesh_out


def resolve_planar_hex_dx(
    glevel: int,
    planar_dx: float = 0.0,
    earth_radius: float = C.EARTH_RADIUS,
) -> float:
    """Return regular-hexagon center-to-center spacing [m] matching global SCVT `glevel` cell area."""
    if float(planar_dx) > 0.0:
        return float(planar_dx)
    n_glob = 10 * (4 ** max(int(glevel), 0)) + 2
    area_glob = 4.0 * math.pi * (float(earth_radius) ** 2) / float(n_glob)
    return math.sqrt(2.0 * area_glob / math.sqrt(3.0))


def build_planar_diamond_scvt_mesh(
    nx: int = 32,
    ny: int = 32,
    dx_m: float = 0.0,
    glevel: int = 6,
    lat_deg: float = 0.0,
    surface_mode: str = "ocean",
    omega: float = C.OMEGA_EARTH,
    beta_plane: bool = False,
    ocean_depth_m: float = 4000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SCVTMesh:
    """Build a doubly-periodic planar diamond of regular hexagons (`plane-NICAM` Wigner-Seitz geometry).

    A 60°/120° diamond of `nx × ny` hexagonal Voronoi cells with doubly-periodic boundaries is
    topologically identical to a Wigner-Seitz regular hexagon when `nx == ny`. Pre-caches flat 2D
    Cartesian tangent-basis operators (`_agrid_basis_cpu64`) so AOBA's standard TRiSK-free
    Helmholtz-coupled A–C hybrid dynamical core (`atmos_grid_mode = "ac"`, default) runs cleanly,
    while also populating exact degree-6 connectivity and Ringler et al. (2010, Eq. 23)
    skew-symmetric TRiSK weights for optional `'c'`-grid comparisons.
    """
    nx_i = int(nx)
    ny_i = int(ny)
    if nx_i < 4 or ny_i < 4:
        raise ValueError(f"Planar diamond mesh requires nx >= 4 and ny >= 4, got ({nx_i}, {ny_i})")

    dx = resolve_planar_hex_dx(glevel, dx_m, earth_radius=C.EARTH_RADIUS)
    rt3 = math.sqrt(3.0)
    dv = dx / rt3
    area_c_val = 0.5 * rt3 * dx * dx
    area_v_val = 0.25 * rt3 * dx * dx
    area_e_val = 0.5 * dx * dv

    n_cells = nx_i * ny_i
    n_edges = 3 * n_cells
    n_verts = 2 * n_cells

    ii, jj = np.meshgrid(np.arange(nx_i, dtype=np.int64), np.arange(ny_i, dtype=np.int64), indexing="xy")
    ii = ii.ravel()
    jj = jj.ravel()

    def _cid(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return (j % ny_i) * nx_i + (i % nx_i)

    def _vup(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return 2 * _cid(i, j)

    def _vdn(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return 2 * _cid(i, j) + 1

    c_self = _cid(ii, jj)
    # 3 edge types per cell: 0 (0 deg), 1 (60 deg), 2 (120 deg)
    e0_id = c_self
    e1_id = n_cells + c_self
    e2_id = 2 * n_cells + c_self

    c0 = np.concatenate([c_self, c_self, c_self])
    c1 = np.concatenate([_cid(ii + 1, jj), _cid(ii, jj + 1), _cid(ii - 1, jj + 1)])
    v0 = np.concatenate([_vdn(ii, jj - 1), _vup(ii, jj), _vdn(ii - 1, jj)])
    v1 = np.concatenate([_vup(ii, jj), _vdn(ii - 1, jj), _vup(ii - 1, jj)])
    east_normal = np.concatenate([
        np.ones(n_cells, dtype=np.float64),
        np.full(n_cells, 0.5, dtype=np.float64),
        np.full(n_cells, -0.5, dtype=np.float64),
    ])
    north_normal = np.concatenate([
        np.zeros(n_cells, dtype=np.float64),
        np.full(n_cells, 0.5 * rt3, dtype=np.float64),
        np.full(n_cells, 0.5 * rt3, dtype=np.float64),
    ])

    cells_on_edge = np.column_stack([c0, c1])
    verts_on_edge = np.column_stack([v0, v1])

    # Exact CCW edge ring around every regular hexagon: 0, 60, 120, 180, 240, 300 deg
    edges_on_cell = np.column_stack([
        e0_id,
        e1_id,
        e2_id,
        _cid(ii - 1, jj),
        n_cells + _cid(ii, jj - 1),
        2 * n_cells + _cid(ii + 1, jj - 1),
    ])
    edge_sign_on_cell = np.tile(np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float64), (n_cells, 1))
    n_edges_on_cell = np.full(n_cells, 6, dtype=np.int64)

    # Exact CCW curl incidence around dual triangles
    edges_on_vert = np.empty((n_verts, 3), dtype=np.int64)
    edge_sign_on_vert = np.empty((n_verts, 3), dtype=np.float64)
    edges_on_vert[0::2, 0] = e0_id
    edges_on_vert[0::2, 1] = 2 * n_cells + _cid(ii + 1, jj)
    edges_on_vert[0::2, 2] = e1_id
    edge_sign_on_vert[0::2, 0] = 1.0
    edge_sign_on_vert[0::2, 1] = 1.0
    edge_sign_on_vert[0::2, 2] = -1.0

    edges_on_vert[1::2, 0] = n_cells + _cid(ii + 1, jj)
    edges_on_vert[1::2, 1] = _cid(ii, jj + 1)
    edges_on_vert[1::2, 2] = 2 * n_cells + _cid(ii + 1, jj)
    edge_sign_on_vert[1::2, 0] = 1.0
    edge_sign_on_vert[1::2, 1] = -1.0
    edge_sign_on_vert[1::2, 2] = -1.0

    # Exact Ringler et al. (2010, Eq. 23) skew-symmetric TRiSK weights on uniform regular hexagons
    dc_edge = np.full(n_edges, dx, dtype=np.float64)
    dv_edge = np.full(n_edges, dv, dtype=np.float64)
    area_edge = np.full(n_edges, area_e_val, dtype=np.float64)
    area_cell = np.full(n_cells, area_c_val, dtype=np.float64)
    area_vert = np.full(n_verts, area_v_val, dtype=np.float64)

    # Edge local slot inside c0 and c1
    pos_in_c0 = np.concatenate([
        np.zeros(n_cells, dtype=np.int64),
        np.ones(n_cells, dtype=np.int64),
        np.full(n_cells, 2, dtype=np.int64),
    ])
    pos_in_c1 = np.concatenate([
        np.full(n_cells, 3, dtype=np.int64),
        np.full(n_cells, 4, dtype=np.int64),
        np.full(n_cells, 5, dtype=np.int64),
    ])
    trisk_edges = np.zeros((n_edges, 10), dtype=np.int64)
    trisk_weights = np.zeros((n_edges, 10), dtype=np.float64)
    slot_cur = np.zeros(n_edges, dtype=np.int64)
    ratio_dv_dc = dv / dx
    for c_arr, pos_arr, sgn_e_val in ((c0, pos_in_c0, 1.0), (c1, pos_in_c1, -1.0)):
        running_t = np.full(n_edges, 0.5, dtype=np.float64)
        for step in range(1, 6):
            running_t = running_t - (1.0 / 6.0)
            curr_k = (pos_arr + step) % 6
            ep = edges_on_cell[c_arr, curr_k]
            sgn_ep = edge_sign_on_cell[c_arr, curr_k]
            w_raw = sgn_e_val * sgn_ep * running_t * ratio_dv_dc
            trisk_edges[np.arange(n_edges), slot_cur] = ep
            trisk_weights[np.arange(n_edges), slot_cur] = w_raw
            slot_cur += 1

    # Symmetrize pair weights strictly (machine precision skew-symmetry)
    e_arange = np.arange(n_edges, dtype=np.int64)
    e1_f = np.repeat(e_arange, 10)
    s1_f = np.tile(np.arange(10, dtype=np.int64), n_edges)
    e2_f = trisk_edges.ravel()
    w1_f = trisk_weights.ravel()
    key_fwd = e1_f * n_edges + e2_f
    ord_f = np.argsort(key_fwd)
    keys_sorted = key_fwd[ord_f]
    upper = np.flatnonzero(e1_f < e2_f)
    if upper.size > 0 and keys_sorted.size > 0:
        key_rev_u = e2_f[upper] * n_edges + e1_f[upper]
        pos_u = np.minimum(np.searchsorted(keys_sorted, key_rev_u), keys_sorted.size - 1)
        hit = keys_sorted[pos_u] == key_rev_u
        matched = upper[hit]
        peer = ord_f[pos_u[hit]]
        anti = 0.5 * (w1_f[matched] - w1_f[peer])
        trisk_weights[e1_f[matched], s1_f[matched]] = anti
        trisk_weights[e2_f[matched], s1_f[peer]] = -anti

    # Wigner-Seitz minimum-image mapping from diamond (i, j) onto a regular hexagon centered at (0, 0)
    e1_vec = np.array([dx, 0.0], dtype=np.float64)
    e2_vec = np.array([0.5 * dx, 0.5 * rt3 * dx], dtype=np.float64)
    L1 = nx_i * e1_vec
    L2 = ny_i * e2_vec
    di = (ii - (nx_i // 2)).astype(np.float64)
    dj = (jj - (ny_i // 2)).astype(np.float64)
    x_raw = di * e1_vec[0] + dj * e2_vec[0]
    y_raw = di * e1_vec[1] + dj * e2_vec[1]
    best_x = x_raw.copy()
    best_y = y_raw.copy()
    best_r2 = np.full(n_cells, np.inf, dtype=np.float64)
    for m1 in (-2, -1, 0, 1, 2):
        for m2 in (-2, -1, 0, 1, 2):
            xc = x_raw + m1 * L1[0] + m2 * L2[0]
            yc = y_raw + m1 * L1[1] + m2 * L2[1]
            # Tiny deterministic irrational tie-breaker maps boundary pairs bijectively into the Wigner-Seitz hexagon
            r2 = xc * xc + yc * yc + 1.0e-9 * dx * (xc * 0.6180339887 + yc * 0.7861513778)
            better = r2 < best_r2
            best_r2 = np.where(better, r2, best_r2)
            best_x = np.where(better, xc, best_x)
            best_y = np.where(better, yc, best_y)

    ang_hex = np.deg2rad(np.array([30.0, 90.0, 150.0, 210.0, 270.0, 330.0], dtype=np.float64))
    hex_dx = dv * np.cos(ang_hex)
    hex_dy = dv * np.sin(ang_hex)
    hex_verts = np.stack([best_x[:, None] + hex_dx[None, :], best_y[:, None] + hex_dy[None, :]], axis=-1)
    r_outer = min(nx_i, ny_i) * dx / rt3
    outer_hex = np.column_stack([r_outer * np.cos(ang_hex), r_outer * np.sin(ang_hex)])

    lat_rad_val = math.radians(float(lat_deg))
    f_0 = 2.0 * float(omega) * math.sin(lat_rad_val)
    beta_val = (2.0 * float(omega) / float(C.EARTH_RADIUS)) * math.cos(lat_rad_val) if bool(beta_plane) else 0.0
    # Surface mode: 0=ocean, 1=land, 2=icesheet
    sm = str(surface_mode or "ocean").strip().lower()
    depth_val = max(float(ocean_depth_m), 50.0)
    z_topo_np = np.zeros(n_cells, dtype=np.float64)
    if sm == "land":
        surf_type_np = np.ones(n_cells, dtype=np.int64)
        ocn_frac_np = np.zeros(n_cells, dtype=np.float64)
        z_bed_np = np.zeros(n_cells, dtype=np.float64)
    elif sm == "urban_island":
        surf_type_np = np.ones(n_cells, dtype=np.int64)
        ocn_frac_np = np.zeros(n_cells, dtype=np.float64)
        z_bed_np = np.zeros(n_cells, dtype=np.float64)
    elif sm == "closed_basin":
        r_apothem = 0.5 * min(nx_i, ny_i) * dx
        ang_wall = np.deg2rad(np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=np.float64))
        h_wall = np.max(best_x[:, None] * np.cos(ang_wall)[None, :] + best_y[:, None] * np.sin(ang_wall)[None, :], axis=1)
        rim_m = max(135.0e3, 2.25 * dx)
        is_land = h_wall >= (r_apothem - rim_m)
        surf_type_np = is_land.astype(np.int64)
        ocn_frac_np = (~is_land).astype(np.float64)
        z_topo_np = np.where(is_land, 200.0, 0.0)
        z_bed_np = np.where(is_land, 200.0, -depth_val)
    elif sm == "island":
        r_dist = np.hypot(best_x, best_y)
        is_land = r_dist <= (0.25 * r_outer)
        surf_type_np = is_land.astype(np.int64)
        ocn_frac_np = (~is_land).astype(np.float64)
        z_bed_np = np.where(ocn_frac_np > 0.5, -depth_val, 0.0)
    else:
        surf_type_np = np.zeros(n_cells, dtype=np.int64)
        ocn_frac_np = np.ones(n_cells, dtype=np.float64)
        z_bed_np = np.full(n_cells, -depth_val, dtype=np.float64)

    dev = torch.device(device)
    _tf = lambda a: torch.tensor(a, device=dev, dtype=dtype)
    _ti = lambda a: torch.tensor(a, device=dev, dtype=torch.int64)

    lon_cell_np = (best_x / (C.EARTH_RADIUS * max(math.cos(lat_rad_val), 0.1)))
    if bool(beta_plane):
        lat_cell_np = np.clip(lat_rad_val + best_y / float(C.EARTH_RADIUS), -0.5 * math.pi + 1.0e-4, 0.5 * math.pi - 1.0e-4)
        f_cell_np = f_0 + beta_val * best_y
        non_wrap = np.abs(best_y[c1] - best_y[c0]) < (2.5 * dx)
        y_edge_np = np.where(non_wrap, 0.5 * (best_y[c0] + best_y[c1]), best_y[c0])
        f_edge_np = f_0 + beta_val * y_edge_np
        y_vert_np = np.empty(n_verts, dtype=np.float64)
        y_vert_np[0::2] = best_y + 0.5 * dv
        y_vert_np[1::2] = best_y - 0.5 * dv
        f_vert_np = f_0 + beta_val * y_vert_np
    else:
        lat_cell_np = np.full(n_cells, lat_rad_val, dtype=np.float64)
        f_cell_np = np.full(n_cells, f_0, dtype=np.float64)
        f_edge_np = np.full(n_edges, f_0, dtype=np.float64)
        f_vert_np = np.full(n_verts, f_0, dtype=np.float64)
    lat_edge_np = np.full(n_edges, lat_rad_val, dtype=np.float64)
    lon_edge_np = np.zeros(n_edges, dtype=np.float64)
    xyz_cell_np = np.column_stack([
        np.cos(lat_cell_np) * np.cos(lon_cell_np),
        np.cos(lat_cell_np) * np.sin(lon_cell_np),
        np.sin(lat_cell_np),
    ])

    z_zeros_c = np.zeros(n_cells, dtype=np.float64)
    mesh_out = SCVTMesh(
        glevel=int(glevel),
        n_cells=n_cells,
        n_edges=n_edges,
        n_verts=n_verts,
        lat_cell=_tf(lat_cell_np),
        lon_cell=_tf(lon_cell_np),
        xyz_cell=_tf(xyz_cell_np),
        area_cell=_tf(area_cell),
        f_cell=_tf(f_cell_np),
        lat_edge=_tf(lat_edge_np),
        lon_edge=_tf(lon_edge_np),
        f_edge=_tf(f_edge_np),
        dc_edge=_tf(dc_edge),
        dv_edge=_tf(dv_edge),
        area_edge=_tf(area_edge),
        cells_on_edge=_ti(cells_on_edge),
        verts_on_edge=_ti(verts_on_edge),
        east_normal_edge=_tf(east_normal),
        north_normal_edge=_tf(north_normal),
        edges_on_cell=_ti(edges_on_cell),
        edge_sign_on_cell=_tf(edge_sign_on_cell),
        n_edges_on_cell=_ti(n_edges_on_cell),
        area_vert=_tf(area_vert),
        f_vert=_tf(f_vert_np),
        edges_on_vert=_ti(edges_on_vert),
        edge_sign_on_vert=_tf(edge_sign_on_vert),
        trisk_edges=_ti(trisk_edges),
        trisk_weights=_tf(trisk_weights),
        surf_type=_ti(surf_type_np),
        ocean_frac=_tf(ocn_frac_np),
        icesheet_frac=_tf(z_zeros_c),
        z_topo=_tf(z_topo_np),
        z_topo_smooth=_tf(z_topo_np),
        sigma_topo=_tf(z_zeros_c),
        slope_topo=_tf(z_zeros_c),
        aniso_topo=_tf(z_zeros_c),
        angle_topo=_tf(z_zeros_c),
        coastal_ocean_idx=_ti(np.zeros(n_cells, dtype=np.int64)),
        z_bed=_tf(z_bed_np),
        h_ice_init=_tf(z_zeros_c),
        z_min_land=_tf(z_zeros_c),
        lake_basin_frac_bed=_tf(z_zeros_c),
        lake_basin_vol_bed=_tf(z_zeros_c),
    )

    # Pre-cache exact flat-plane 2D tangent basis so 'a' and 'ac' modes operate on Cartesian (x, y, z)
    e_east_c64 = torch.zeros((3, n_cells), dtype=torch.float64)
    e_east_c64[0] = 1.0
    e_north_c64 = torch.zeros((3, n_cells), dtype=torch.float64)
    e_north_c64[1] = 1.0
    r_c64 = torch.zeros((3, n_cells), dtype=torch.float64)
    r_c64[2] = 1.0
    n_xyz_e64 = torch.zeros((3, n_edges), dtype=torch.float64)
    n_xyz_e64[0] = torch.tensor(east_normal, dtype=torch.float64)
    n_xyz_e64[1] = torch.tensor(north_normal, dtype=torch.float64)

    idx_t64 = torch.tensor(edges_on_cell, dtype=torch.int64)
    w_raw = torch.full((n_cells, 6), area_e_val / area_c_val, dtype=torch.float64)
    alpha = n_xyz_e64[0, idx_t64]
    beta = n_xyz_e64[1, idx_t64]
    m11 = (w_raw * alpha * alpha).sum(dim=-1)
    m12 = (w_raw * alpha * beta).sum(dim=-1)
    m22 = (w_raw * beta * beta).sum(dim=-1)
    det = torch.clamp(m11 * m22 - m12 * m12, min=1.0e-15)
    inv11 = (m22 / det).unsqueeze(-1)
    inv12 = (-m12 / det).unsqueeze(-1)
    inv22 = (m11 / det).unsqueeze(-1)
    c_east = w_raw * (inv11 * alpha + inv12 * beta)
    c_north = w_raw * (inv12 * alpha + inv22 * beta)
    recon_w_xyz64 = torch.zeros((3, n_cells, 6), dtype=torch.float64)
    recon_w_xyz64[0] = c_east
    recon_w_xyz64[1] = c_north
    mesh_out._agrid_basis_cpu64 = ((n_cells, n_edges), e_east_c64, e_north_c64, r_c64, n_xyz_e64, recon_w_xyz64)

    mesh_out.is_planar = True
    mesh_out.planar_nx = nx_i
    mesh_out.planar_ny = ny_i
    mesh_out.planar_beta_s1m1 = float(beta_val)
    mesh_out.planar_dx_m = float(dx)
    mesh_out.planar_x_m = _tf(best_x)
    mesh_out.planar_y_m = _tf(best_y)
    mesh_out.planar_hex_verts_m = _tf(hex_verts)
    mesh_out.planar_outer_hex_m = _tf(outer_hex)
    mesh_out._dc_edge_min_m = float(dx)
    mesh_out._dc_edge_mean_m = float(dx)
    mesh_out._planet_radius_m = float(C.EARTH_RADIUS)
    return mesh_out


# ---------------------------------------------------------------------------
# 4. Vector Calculus Operators on the SCVT Voronoi C-Grid
# ---------------------------------------------------------------------------
def reconstruct_cell_winds(
    mesh: SCVTMesh,
    u_edge: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct cell-center zonal & meridional winds `(u_zonal, v_merid)` `[..., n_cells]`
    from edge normal velocities `u_edge` `[..., n_edges]` via Perot (2000) / Ringler et al. (2010, Eq. 29)."""
    if u_edge.ndim in (1, 2) and u_edge.shape[-1] == mesh.n_edges and can_use_elem_metal(u_edge):
        return dispatch_scvt_reconstruct_winds_metal(mesh, u_edge)

    # Weighted least-squares / Perot vector reconstruction:
    # u_vec_i = (1 / A_i) * sum_{e in cell i} (0.5 * dc_e * dv_e) * u_e * n_e
    w_e = 0.5 * mesh.dc_edge * mesh.dv_edge  # [n_edges] = area_edge
    ue_east = u_edge * w_e * mesh.east_normal_edge
    ue_north = u_edge * w_e * mesh.north_normal_edge

    # Gather [..., n_cells, 6]
    idx = mesh.edges_on_cell  # [n_cells, 6]
    active = (mesh.edge_sign_on_cell != 0.0).to(u_edge.dtype)  # [n_cells, 6]

    u_zonal = (ue_east[..., idx] * active).sum(dim=-1) / mesh.area_cell
    v_merid = (ue_north[..., idx] * active).sum(dim=-1) / mesh.area_cell
    return u_zonal, v_merid


def project_cell_vectors_to_edges(
    mesh: SCVTMesh,
    vec_east_cell: torch.Tensor,
    vec_north_cell: torch.Tensor,
) -> torch.Tensor:
    """Project cell-centered `(east, north)` vector tendencies `[..., n_cells]` onto C-grid edge normals."""
    if (
        vec_east_cell.ndim in (1, 2)
        and vec_east_cell.shape == vec_north_cell.shape
        and vec_east_cell.shape[-1] == mesh.n_cells
        and can_use_elem_metal(vec_east_cell)
        and not vec_north_cell.requires_grad
    ):
        return dispatch_scvt_project_winds_metal(mesh, vec_east_cell, vec_north_cell)

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    ve = 0.5 * (vec_east_cell[..., c0] + vec_east_cell[..., c1])
    vn = 0.5 * (vec_north_cell[..., c0] + vec_north_cell[..., c1])
    return ve * mesh.east_normal_edge + vn * mesh.north_normal_edge

