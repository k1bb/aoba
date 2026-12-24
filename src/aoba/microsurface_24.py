"""Unified 24x24 Land-Topography-Coastline-Ocean Microsurface & Fourier Periodic Coupling.

Constructs a per-cell 24x24 tangent-plane 2D microsurface (`~5 km` resolution at `AG6`)
encoding Earth2014 subgrid elevation, 5 km terrain slopes, coastlines, offshore normals,
and dynamic ocean subgrid SST structure (host/OG7 gradient, unresolved Rossby-radius
coastal Ekman upwelling cold filaments, and mesoscale eddy SST variance scaled by
`sqrt(E_eddy)` and `1 - R_Hallberg`).

Provides a detrended wavenumber-aware 2D real Fourier periodic projection operator
(`project_24_to_periodic_crm`) that maps 24x24 host microsurface fields (e.g., `120 km`
at `AG6`) onto the doubly-periodic `24x24` 3D teacher CRM (`30 km`) with exact DC mean
conservation, zero Gibbs ringing on steep Andes slopes, overlapping mesoscale band
preservation, and exact identity convergence at `AG8` (`W_host == L_CRM`).

References
----------
- Hirt, C., & Rexer, M. (2015): Earth2014: 1 arc-min shape, topography, bedrock and
  ice-sheet models. *Int. J. Appl. Earth Obs. Geoinf.*, 39, 103-112.
- Kang, S. M., et al. (2026): Kilometer-scale coupled simulation and model-observation
  SST trend discrepancy. *PNAS*, 123(8), e2522161123.
- Hallberg, R. (2013): Using a resolution function to regulate parameterizations of
  oceanic mesoscale eddy effects. *Ocean Modelling*, 72, 92-103.

AOBA Formulation Reference: Sec. 8.9, Eqs. (8.19)-(8.21).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from aoba import constants as C

if TYPE_CHECKING:
    from aoba.scvt_mesh import SCVTMesh


MS_N: int = 24
MS_NP: int = MS_N * MS_N


def _build_fourier_1d_matrices(n: int = MS_N) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build unitary 1D DFT real/imag matrices `(F_re, F_im)` and integer frequencies `k`."""
    idx = np.arange(n, dtype=np.float64)
    freq = np.fft.fftfreq(n, d=1.0 / n)  # exact integers: 0, 1..n/2-1, -n/2..-1
    ang = -2.0 * math.pi * (freq[:, None] * idx[None, :]) / float(n)
    scale = 1.0 / math.sqrt(float(n))
    f_re = np.cos(ang) * scale
    f_im = np.sin(ang) * scale
    return f_re.astype(np.float32), f_im.astype(np.float32), freq.astype(np.float32)


def _build_ramp_coords(n: int = MS_N) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build centered tangent coordinates `(xi, eta) in (-0.5, 0.5)` and periodic cosines."""
    u = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    c1d = u - 0.5
    xi, eta = np.meshgrid(c1d, c1d, indexing="xy")  # [n, n]: x varies along dim=-1, y along dim=-2
    # Zero-mean unit-period cosine modes cos(2*pi*u) with zero boundary jump (cos(0)=cos(2*pi)=1)
    cos_u = np.cos(2.0 * math.pi * u)
    cos_x, cos_y = np.meshgrid(cos_u, cos_u, indexing="xy")
    # Subtract tiny float roundoff mean identically
    cos_x -= cos_x.mean()
    cos_y -= cos_y.mean()
    return (
        xi.astype(np.float32),
        eta.astype(np.float32),
        cos_x.astype(np.float32),
        cos_y.astype(np.float32),
    )


@dataclass
class MicroSurface24:
    """Static per-cell 24x24 microsurface geometry and cached Fourier projection basis."""

    n_cells: int
    n_grid: int
    cell_width_m: torch.Tensor        # [N_cells] sqrt(A_i) [m]
    alpha_crm: torch.Tensor           # [N_cells] min(1, L_CRM / W_i) [-]
    e_east: torch.Tensor              # [N_cells, 3] local tangent unit vector east
    e_north: torch.Tensor             # [N_cells, 3] local tangent unit vector north
    is_ocean_24: torch.Tensor         # [N_cells, 24, 24] float32 {0, 1}
    dz_topo_24: torch.Tensor          # [N_cells, 24, 24] zero-mean elevation anomaly [m]
    slope_east_24: torch.Tensor       # [N_cells, 24, 24] local terrain slope dh/dx [-]
    slope_north_24: torch.Tensor      # [N_cells, 24, 24] local terrain slope dh/dy [-]
    coast_dist_km_24: torch.Tensor    # [N_cells, 24, 24] distance from ocean sub-pixel to land [km]
    n_off_east_24: torch.Tensor       # [N_cells, 24, 24] offshore unit normal east component [-]
    n_off_north_24: torch.Tensor      # [N_cells, 24, 24] offshore unit normal north component [-]
    tile4_idx_24: torch.Tensor        # [N_cells, 24, 24] int64 mapping into 4 surface tiles {0..3}
    # Precomputed Fourier basis (pure float32, complex-free, MPS/CUDA/CPU identical)
    dft_re: torch.Tensor              # [24, 24]
    dft_im: torch.Tensor              # [24, 24]
    k_rad: torch.Tensor               # [24, 24] isotropic integer wavenumber magnitude
    xi: torch.Tensor                  # [24, 24] in (-0.5, 0.5)
    eta: torch.Tensor                 # [24, 24] in (-0.5, 0.5)
    inv_var_xi: float                 # 1 / mean(xi^2)
    cos_x: torch.Tensor               # [24, 24] cos(2*pi*u)
    cos_y: torch.Tensor               # [24, 24] cos(2*pi*v)
    eddy_pat_24: torch.Tensor         # [N_cells, 24, 24] zero-mean unit-variance smooth eddy pattern
    unres_ocn_frac: torch.Tensor      # [N_cells] unresolved ocean eddy fraction (1 - R_Hallberg(L_d/dx_ocn))
    ocean_frac_24: torch.Tensor       # [N_cells] mean(is_ocean_24)
    has_coast_24: torch.Tensor        # [N_cells] bool (0 < ocean_frac_24 < 1)

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> "MicroSurface24":
        kwargs: dict[str, object] = {}
        for name, val in self.__dict__.items():
            if isinstance(val, torch.Tensor):
                if val.is_floating_point() and dtype is not None:
                    kwargs[name] = val.to(device=device, dtype=dtype)
                else:
                    kwargs[name] = val.to(device=device)
            else:
                kwargs[name] = val
        return MicroSurface24(**kwargs)  # type: ignore[arg-type]


def _procedural_microsurface_np(
    n_cells: int,
    width_m: np.ndarray,
    sigma_topo: np.ndarray,
    slope_topo: np.ndarray,
    aniso_topo: np.ndarray,
    angle_topo: np.ndarray,
    ocean_frac: np.ndarray,
    xi: np.ndarray,
    eta: np.ndarray,
    n: int = MS_N,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean map-free 24x24 topography & coastline arrays from host SCVT statistics."""
    dx_sub = np.maximum(width_m[:, None, None] / float(n), 50.0)
    # Orient local ridge coordinate along Lott & Miller (1997) principal gradient axis psi
    ca = np.cos(angle_topo)[:, None, None]
    sa = np.sin(angle_topo)[:, None, None]
    xr = xi[None, :, :] * ca + eta[None, :, :] * sa
    yr = -xi[None, :, :] * sa + eta[None, :, :] * ca
    gam = np.clip(aniso_topo, 0.0, 1.0)[:, None, None]

    # Combine linear ridge ramp + smooth harmonic crest matching exact cell sigma_topo
    ridge_raw = np.sin(2.0 * math.pi * xr) + gam * 0.5 * np.sin(2.0 * math.pi * yr)
    ridge_raw -= ridge_raw.mean(axis=(1, 2), keepdims=True)
    r_std = np.maximum(ridge_raw.std(axis=(1, 2), keepdims=True), 1.0e-6)
    dz = (ridge_raw / r_std) * np.maximum(sigma_topo, 0.0)[:, None, None]
    dz -= dz.mean(axis=(1, 2), keepdims=True)

    # Local 5 km terrain slopes dh/dx, dh/dy
    se = np.gradient(dz, axis=2) / dx_sub
    sn = np.gradient(dz, axis=1) / dx_sub

    # Match coastline fraction using west-east ramp (zero map dependence)
    of = np.clip(ocean_frac, 0.0, 1.0)[:, None, None]
    is_ocn = ((xi[None, :, :] + 0.5) < of).astype(np.float32)
    coast_dist = np.full((n_cells, n, n), 1.0e4, dtype=np.float32)
    n_off_e = np.zeros((n_cells, n, n), dtype=np.float32)
    n_off_n = np.zeros((n_cells, n, n), dtype=np.float32)
    coastal = (ocean_frac > 0.02) & (ocean_frac < 0.98)
    if np.any(coastal):
        d_raw = np.maximum(0.5 - (xi[None, :, :] + 0.5) + of - 0.5, 0.0)
        coast_dist[coastal] = (
            np.maximum(of[coastal] - (xi[None, :, :] + 0.5), 0.0) * width_m[coastal, None, None] * 1.0e-3
        ).astype(np.float32)
        n_off_e[coastal] = -1.0
    return (
        is_ocn,
        dz.astype(np.float32),
        se.astype(np.float32),
        sn.astype(np.float32),
        coast_dist,
        n_off_e,
        n_off_n,
    )


def _sample_earth2014_24_np(
    xyz_c: np.ndarray,
    e_east: np.ndarray,
    e_north: np.ndarray,
    width_m: np.ndarray,
    earth2014_dir: Path,
    xi: np.ndarray,
    eta: np.ndarray,
    n: int = MS_N,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Sample cached 5-arc-min Earth2014 SUR2014 topography onto 24x24 tangent patches."""
    sur_path = earth2014_dir / "Earth2014.SUR2014.5min.geod.bin"
    if not sur_path.exists():
        return None
    n_lat, n_lon = 2160, 4320  # 5-arc-min global grid
    try:
        raw = np.fromfile(str(sur_path), dtype=">i2")
        if raw.size != n_lat * n_lon:
            return None
        sur = raw.reshape(n_lat, n_lon).astype(np.float32)
    except OSError:
        return None

    from scipy.ndimage import distance_transform_edt

    n_cells = int(xyz_c.shape[0])
    is_ocn = np.zeros((n_cells, n, n), dtype=np.float32)
    dz_out = np.zeros((n_cells, n, n), dtype=np.float32)
    se_out = np.zeros((n_cells, n, n), dtype=np.float32)
    sn_out = np.zeros((n_cells, n, n), dtype=np.float32)
    cd_out = np.full((n_cells, n, n), 1.0e4, dtype=np.float32)
    ne_out = np.zeros((n_cells, n, n), dtype=np.float32)
    nn_out = np.zeros((n_cells, n, n), dtype=np.float32)

    r_earth = float(C.EARTH_RADIUS)
    chunk = 4096
    for c0 in range(0, n_cells, chunk):
        c1 = min(c0 + chunk, n_cells)
        w_ang = (width_m[c0:c1] / r_earth)[:, None, None]
        pts = (
            xyz_c[c0:c1, None, None, :]
            + (w_ang * xi[None, :, :])[:, :, :, None] * e_east[c0:c1, None, None, :]
            + (w_ang * eta[None, :, :])[:, :, :, None] * e_north[c0:c1, None, None, :]
        )
        norms = np.maximum(np.linalg.norm(pts, axis=-1, keepdims=True), 1.0e-12)
        pts /= norms
        lat_d = np.degrees(np.arcsin(np.clip(pts[..., 2], -1.0, 1.0)))
        lon_d = np.degrees(np.arctan2(pts[..., 1], pts[..., 0]))
        # Earth2014 row 0 = -90 S to +90 N, col 0 = -180 W to +180 E
        ilat = np.clip(np.floor((lat_d + 90.0) * (n_lat / 180.0)).astype(np.int64), 0, n_lat - 1)
        ilon = np.mod(np.floor((lon_d + 180.0) * (n_lon / 360.0)).astype(np.int64), n_lon)
        h_patch = sur[ilat, ilon]
        ocn_p = (h_patch <= 0.0).astype(np.float32)
        h_surf = np.maximum(h_patch, 0.0)
        dz_p = h_surf - h_surf.mean(axis=(1, 2), keepdims=True)
        dx_sub = np.maximum(width_m[c0:c1, None, None] / float(n), 50.0)
        se_p = np.gradient(h_surf, axis=2) / dx_sub
        sn_p = np.gradient(h_surf, axis=1) / dx_sub

        is_ocn[c0:c1] = ocn_p
        dz_out[c0:c1] = dz_p
        se_out[c0:c1] = se_p
        sn_out[c0:c1] = sn_p

        # Distance transform & offshore normal pointing land -> ocean for coastal cells
        for loc_i in range(c1 - c0):
            op = ocn_p[loc_i]
            o_mean = float(op.mean())
            if 0.0 < o_mean < 1.0:
                d_pix, near_idx = distance_transform_edt(op > 0.5, return_indices=True)
                dx_km = float(width_m[c0 + loc_i]) * 1.0e-3 / float(n)
                cd_out[c0 + loc_i] = (d_pix * dx_km).astype(np.float32)
                yy, xx = np.indices((n, n), dtype=np.float32)
                vx = xx - near_idx[1].astype(np.float32)
                vy = yy - near_idx[0].astype(np.float32)
                vn = np.maximum(np.sqrt(vx * vx + vy * vy), 1.0e-6)
                ne_out[c0 + loc_i] = np.where(op > 0.5, vx / vn, 0.0)
                nn_out[c0 + loc_i] = np.where(op > 0.5, vy / vn, 0.0)
    return is_ocn, dz_out, se_out, sn_out, cd_out, ne_out, nn_out


def build_microsurface_24(
    mesh: "SCVTMesh",
    *,
    ocn_mesh: "SCVTMesh | None" = None,
    use_earth2014: bool = True,
    earth2014_dir: str | Path = "data/boundary/earth2014_5min",
    crm_dx: float = 1250.0,
    crm_nx: int = MS_N,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> MicroSurface24:
    """Build static 24x24 unified microsurface & Fourier periodic basis on `mesh`."""
    dev = device if device is not None else mesh.area_cell.device
    nc = int(mesh.n_cells)
    n = MS_N

    xyz_c = mesh.xyz_cell.detach().cpu().numpy().astype(np.float64)
    lon_c = mesh.lon_cell.detach().cpu().numpy().astype(np.float64)
    lat_c = mesh.lat_cell.detach().cpu().numpy().astype(np.float64)
    area_c = mesh.area_cell.detach().cpu().numpy().astype(np.float64)
    width_m = np.sqrt(np.maximum(area_c, 1.0))

    sin_lon, cos_lon = np.sin(lon_c), np.cos(lon_c)
    sin_lat, cos_lat = np.sin(lat_c), np.cos(lat_c)
    e_east = np.stack([-sin_lon, cos_lon, np.zeros(nc, dtype=np.float64)], axis=-1)
    e_north = np.stack([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat], axis=-1)

    xi_np, eta_np, cos_x_np, cos_y_np = _build_ramp_coords(n)
    f_re_np, f_im_np, freq_np = _build_fourier_1d_matrices(n)
    ky_g, kx_g = np.meshgrid(freq_np, freq_np, indexing="ij")
    k_rad_np = np.sqrt(kx_g * kx_g + ky_g * ky_g).astype(np.float32)

    sampled = None
    if use_earth2014:
        sampled = _sample_earth2014_24_np(
            xyz_c, e_east, e_north, width_m, Path(earth2014_dir), xi_np, eta_np, n=n,
        )
    if sampled is None:
        sampled = _procedural_microsurface_np(
            n_cells=nc,
            width_m=width_m,
            sigma_topo=mesh.sigma_topo.detach().cpu().numpy().astype(np.float64),
            slope_topo=mesh.slope_topo.detach().cpu().numpy().astype(np.float64),
            aniso_topo=mesh.aniso_topo.detach().cpu().numpy().astype(np.float64),
            angle_topo=mesh.angle_topo.detach().cpu().numpy().astype(np.float64),
            ocean_frac=mesh.ocean_frac.detach().cpu().numpy().astype(np.float64),
            xi=xi_np,
            eta=eta_np,
            n=n,
        )
    is_ocn_np, dz_np, se_np, sn_np, cd_np, ne_np, nn_np = sampled

    # 4-tile assignment: elevation quartiles on land-dominant cells, 2x2 quadrants on ocean cells
    ocn_frac_np = is_ocn_np.mean(axis=(1, 2))
    quad_y = (np.arange(n)[:, None] >= (n // 2)).astype(np.int64)
    quad_x = (np.arange(n)[None, :] >= (n // 2)).astype(np.int64)
    tile_quad = (quad_y * 2 + quad_x).astype(np.int64)
    tile4_np = np.broadcast_to(tile_quad[None, :, :], (nc, n, n)).copy()
    land_dom = ocn_frac_np < 0.5
    if np.any(land_dom):
        flat_dz = dz_np[land_dom].reshape(-1, n * n)
        order = np.argsort(flat_dz, axis=1)
        ranks = np.empty_like(order)
        rows = np.arange(flat_dz.shape[0])[:, None]
        ranks[rows, order] = (np.arange(n * n)[None, :] * 4) // (n * n)
        tile4_np[land_dom] = ranks.reshape(-1, n, n)

    # Smooth deterministic zero-mean unit-variance mesoscale eddy SST pattern (phase-shifted per cell)
    phase_x = (np.arange(nc, dtype=np.float64) * 1.6180339) % 1.0
    phase_y = (np.arange(nc, dtype=np.float64) * 2.7182818) % 1.0
    pat_raw = (
        np.cos(2.0 * math.pi * (2.0 * xi_np[None] + phase_x[:, None, None]))
        * np.sin(2.0 * math.pi * (2.0 * eta_np[None] + phase_y[:, None, None]))
        + 0.5 * np.cos(2.0 * math.pi * (3.0 * eta_np[None] - 2.0 * xi_np[None] + phase_x[:, None, None]))
    )
    pat_raw -= pat_raw.mean(axis=(1, 2), keepdims=True)
    pat_std = np.maximum(pat_raw.std(axis=(1, 2), keepdims=True), 1.0e-6)
    eddy_pat_np = (pat_raw / pat_std).astype(np.float32)

    # Unresolved ocean eddy fraction 1 - R_Hallberg(L_d / dx_ocn) vanishing at OG9/OG10
    if ocn_mesh is not None:
        dx_ocn_m = float(ocn_mesh.dc_edge.detach().cpu().mean().item())
    else:
        dx_ocn_m = float(mesh.dc_edge.detach().cpu().mean().item())
    f_abs = np.maximum(np.abs(mesh.f_cell.detach().cpu().numpy().astype(np.float64)), 2.5e-5)
    c1_bc = 2.2 * (0.60 + 0.40 / (1.0 + (f_abs / 8.0e-5) ** 2))
    ld_m = c1_bc / f_abs
    r_hallberg = 1.0 / (1.0 + (ld_m / max(dx_ocn_m, 1000.0)) ** 2)
    unres_np = np.clip(1.0 - r_hallberg, 0.0, 1.0).astype(np.float32)

    l_crm = max(float(crm_nx) * float(crm_dx), 1000.0)
    alpha_np = np.clip(l_crm / width_m, 0.05, 1.0).astype(np.float32)
    inv_var_xi = float(1.0 / max(float((xi_np * xi_np).mean()), 1.0e-8))

    return MicroSurface24(
        n_cells=nc,
        n_grid=n,
        cell_width_m=torch.from_numpy(width_m.astype(np.float32)).to(device=dev, dtype=dtype),
        alpha_crm=torch.from_numpy(alpha_np).to(device=dev, dtype=dtype),
        e_east=torch.from_numpy(e_east.astype(np.float32)).to(device=dev, dtype=dtype),
        e_north=torch.from_numpy(e_north.astype(np.float32)).to(device=dev, dtype=dtype),
        is_ocean_24=torch.from_numpy(is_ocn_np).to(device=dev, dtype=dtype),
        dz_topo_24=torch.from_numpy(dz_np).to(device=dev, dtype=dtype),
        slope_east_24=torch.from_numpy(se_np).to(device=dev, dtype=dtype),
        slope_north_24=torch.from_numpy(sn_np).to(device=dev, dtype=dtype),
        coast_dist_km_24=torch.from_numpy(cd_np).to(device=dev, dtype=dtype),
        n_off_east_24=torch.from_numpy(ne_np).to(device=dev, dtype=dtype),
        n_off_north_24=torch.from_numpy(nn_np).to(device=dev, dtype=dtype),
        tile4_idx_24=torch.from_numpy(tile4_np).to(device=dev),
        dft_re=torch.from_numpy(f_re_np).to(device=dev, dtype=dtype),
        dft_im=torch.from_numpy(f_im_np).to(device=dev, dtype=dtype),
        k_rad=torch.from_numpy(k_rad_np).to(device=dev, dtype=dtype),
        xi=torch.from_numpy(xi_np).to(device=dev, dtype=dtype),
        eta=torch.from_numpy(eta_np).to(device=dev, dtype=dtype),
        inv_var_xi=inv_var_xi,
        cos_x=torch.from_numpy(cos_x_np).to(device=dev, dtype=dtype),
        cos_y=torch.from_numpy(cos_y_np).to(device=dev, dtype=dtype),
        eddy_pat_24=torch.from_numpy(eddy_pat_np).to(device=dev, dtype=dtype),
        unres_ocn_frac=torch.from_numpy(unres_np).to(device=dev, dtype=dtype),
        ocean_frac_24=torch.from_numpy(ocn_frac_np.astype(np.float32)).to(device=dev, dtype=dtype),
        has_coast_24=torch.from_numpy((ocn_frac_np > 0.0) & (ocn_frac_np < 1.0)).to(device=dev),
    )


# AOBA Formulation Eq. (8.19)
def project_24_to_periodic_crm(
    ms: MicroSurface24,
    field_24: torch.Tensor,
    cell_idx: torch.Tensor | slice | None = None,
    *,
    preserve_bounds: bool = False,
) -> torch.Tensor:
    """Detrended wavenumber-aware 2D real Fourier projection onto the doubly-periodic CRM.

    Decomposes each `[B, 24, 24]` patch into:
        1. Exact cell mean `X_bar` (conserved to machine precision),
        2. Least-squares planar ramp `(g_x * xi + g_y * eta)`, mapped smoothly onto the
           C-infinity periodic fundamental cosine modes `-(alpha / (2 sqrt(2))) * g * cos(2*pi*u)`
           (zero boundary jump and zero Gibbs ringing on steep 4000 m mountain slopes),
        3. Periodic residual `X_per`, filtered isotropically in 2D Fourier space with a
           scale-ratio-aware raised-cosine roll-off that preserves overlapping 10-30 km
           mesoscale bands (`1 <= k <= 6`) and reduces to the exact identity when
           `alpha_i == 1` (`AG8`, `W_host == L_CRM`).
    """
    dtype = field_24.dtype
    if cell_idx is None:
        alpha = ms.alpha_crm.to(dtype)
    else:
        alpha = ms.alpha_crm[cell_idx].to(dtype)
    if alpha.ndim == 1:
        alpha = alpha.view(-1, 1, 1)

    mean_x = field_24.mean(dim=(-2, -1), keepdim=True)
    x_c = field_24 - mean_x

    # Smooth ramp weight vanishing identically for already-periodic fields (exact AG8 identity)
    wrap_x = (field_24[:, :, 0] - field_24[:, :, -1]).abs().amax(dim=-1, keepdim=True).unsqueeze(-1)
    wrap_y = (field_24[:, 0, :] - field_24[:, -1, :]).abs().amax(dim=-1, keepdim=True).unsqueeze(-1)
    f_span = (field_24.amax(dim=(-2, -1), keepdim=True) - field_24.amin(dim=(-2, -1), keepdim=True)).clamp(min=1.0e-12)
    step_int = torch.maximum(
        (field_24[:, :, 1:] - field_24[:, :, :-1]).abs().amax(dim=(-2, -1), keepdim=True),
        (field_24[:, 1:, :] - field_24[:, :-1, :]).abs().amax(dim=(-2, -1), keepdim=True),
    ).clamp(min=1.0e-12)
    # Only activate linear detrending when boundary jump exceeds 1.5x interior step
    is_nonper = torch.clamp(((torch.maximum(wrap_x, wrap_y) / step_int) - 1.5) / 0.5, 0.0, 1.0)
    is_nonper = torch.where((torch.maximum(wrap_x, wrap_y) / f_span) < 0.01, torch.zeros_like(is_nonper), is_nonper)

    xi = ms.xi.to(dtype).unsqueeze(0)
    eta = ms.eta.to(dtype).unsqueeze(0)
    g_x = is_nonper * (x_c * xi).mean(dim=(-2, -1), keepdim=True) * ms.inv_var_xi
    g_y = is_nonper * (x_c * eta).mean(dim=(-2, -1), keepdim=True) * ms.inv_var_xi
    x_per = x_c - g_x * xi - g_y * eta

    # Exact separable 2D real/imag DFT via pure float32 matmul (zero complex ops, CUDA-Graph safe)
    f_re = ms.dft_re.to(dtype)
    f_im = ms.dft_im.to(dtype)
    f_re_t = f_re.transpose(0, 1)
    f_im_t = f_im.transpose(0, 1)

    a = f_re @ x_per @ f_re_t - f_im @ x_per @ f_im_t
    b = f_re @ x_per @ f_im_t + f_im @ x_per @ f_re_t

    # Raised-cosine band filter H(k; alpha): identically 1 when alpha == 1, roll-off above k=6 for alpha < 1
    k = ms.k_rad.to(dtype).unsqueeze(0)
    t_hi = torch.clamp((k - 6.0) / 6.0, 0.0, 1.0)
    h_coarse = 0.5 * (1.0 + torch.cos(math.pi * t_hi))
    h_filt = alpha + (1.0 - alpha) * h_coarse
    # Keep k == 0 zeroed inside the residual (mean_x is re-added exactly)
    h_filt = torch.where(k < 0.5, torch.zeros_like(h_filt), h_filt)

    af = a * h_filt
    bf = b * h_filt
    x_filt = f_re_t @ af @ f_re - f_im_t @ af @ f_im + f_re_t @ bf @ f_im + f_im_t @ bf @ f_re

    ramp_scale = -alpha * (1.0 / (2.0 * math.sqrt(2.0)))
    phi_ramp = ramp_scale * (g_x * ms.cos_x.to(dtype).unsqueeze(0) + g_y * ms.cos_y.to(dtype).unsqueeze(0))
    out = mean_x + phi_ramp + x_filt

    if preserve_bounds:
        x_min = field_24.amin(dim=(-2, -1), keepdim=True)
        x_max = field_24.amax(dim=(-2, -1), keepdim=True)
        out = torch.clamp(out, min=x_min, max=x_max)
        out = out + (mean_x - out.mean(dim=(-2, -1), keepdim=True))
    return out


# AOBA Formulation Eq. (8.20)
def reconstruct_microsurface_24_sst_and_eis(
    ms: MicroSurface24,
    sst_cell: torch.Tensor,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    f_cell: torch.Tensor,
    *,
    e_eddy_cell: torch.Tensor | None = None,
    grad_sst_east: torch.Tensor | None = None,
    grad_sst_north: torch.Tensor | None = None,
    cell_idx: torch.Tensor | slice | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct zero-wet-mean 24x24 subgrid SST anomaly, coastal upwelling cooling & Sc EIS boost.

    Sign convention: `(tau_x_sfc, tau_y_sfc)` in AOBA is surface drag on atmosphere (ocean feels
    `tau_ocn = -tau_sfc`), matching `ocean_ogcm.py`. Equatorward winds along eastern-boundary
    upwelling coasts (e.g., Peru/Chile, California) produce offshore Ekman transport `M_Ek > 0`
    and coastal cold filaments (`dT_upwell < 0`) strictly zero-mean over wet sub-pixels.
    """
    sl = slice(None) if cell_idx is None else cell_idx
    dtype = sst_cell.dtype
    is_ocn = ms.is_ocean_24[sl].to(dtype)
    w_m = ms.cell_width_m[sl].to(dtype).view(-1, 1, 1)
    unres = ms.unres_ocn_frac[sl].to(dtype).view(-1, 1, 1)
    cd_km = ms.coast_dist_km_24[sl].to(dtype)
    n_oe = ms.n_off_east_24[sl].to(dtype)
    n_on = ms.n_off_north_24[sl].to(dtype)
    eddy_pat = ms.eddy_pat_24[sl].to(dtype)

    sst_c = sst_cell[sl] if (cell_idx is not None and sst_cell.shape[0] == ms.n_cells) else sst_cell
    tx_ocn = -(tau_x_sfc[sl] if (cell_idx is not None and tau_x_sfc.shape[0] == ms.n_cells) else tau_x_sfc).view(-1, 1, 1)
    ty_ocn = -(tau_y_sfc[sl] if (cell_idx is not None and tau_y_sfc.shape[0] == ms.n_cells) else tau_y_sfc).view(-1, 1, 1)
    f_c = (f_cell[sl] if (cell_idx is not None and f_cell.shape[0] == ms.n_cells) else f_cell).view(-1, 1, 1)

    # 1. Tangent-plane host/OG7 SST gradient
    if grad_sst_east is not None and grad_sst_north is not None:
        ge = (grad_sst_east[sl] if (cell_idx is not None and grad_sst_east.shape[0] == ms.n_cells) else grad_sst_east).view(-1, 1, 1)
        gn = (grad_sst_north[sl] if (cell_idx is not None and grad_sst_north.shape[0] == ms.n_cells) else grad_sst_north).view(-1, 1, 1)
        dt_grad = (ge * ms.xi.to(dtype).unsqueeze(0) + gn * ms.eta.to(dtype).unsqueeze(0)) * w_m
        dt_grad = torch.clamp(dt_grad, min=-4.0, max=4.0)
    else:
        dt_grad = torch.zeros_like(is_ocn)

    # 2. Unresolved Rossby-radius coastal Ekman upwelling cold filament
    # M_Ek = (tau_ocn x z_hat) / (rho_0 * f) = (ty_ocn, -tx_ocn) / (rho_0 * f)
    f_abs = torch.abs(f_c)
    eq_taper = torch.clamp((f_abs - 1.5e-5) / 2.5e-5, 0.0, 1.0)
    f_safe = torch.where(f_c >= 0.0, torch.clamp(f_c, min=1.5e-5), torch.clamp(f_c, max=-1.5e-5))
    m_ek_e = ty_ocn / (C.RHO_SEAWATER * f_safe)
    m_ek_n = -tx_ocn / (C.RHO_SEAWATER * f_safe)
    m_off = torch.clamp(m_ek_e * n_oe + m_ek_n * n_on, min=0.0, max=4.0) * eq_taper
    l_up_km = 28.0
    dt_up_raw = -1.65 * unres * m_off * torch.exp(-cd_km / l_up_km)
    dt_up_raw = torch.clamp(dt_up_raw, min=-4.5, max=0.0) * is_ocn

    # 3. Zero-mean mesoscale eddy SST variance scaled by sqrt(E_eddy) and unresolved fraction
    if e_eddy_cell is not None:
        e_c = (e_eddy_cell[sl] if (cell_idx is not None and e_eddy_cell.shape[0] == ms.n_cells) else e_eddy_cell).view(-1, 1, 1)
        u_rms = torch.sqrt(torch.clamp(e_c, min=0.0, max=0.25))
    else:
        u_rms = torch.full_like(unres, 0.08)
    dt_eddy = torch.clamp(2.2 * u_rms * unres, max=1.5) * eddy_pat * is_ocn

    # Combine & enforce strict zero wet-area mean perturbation on every cell
    dt_tot = (dt_grad + dt_up_raw + dt_eddy) * is_ocn
    wet_sum = torch.clamp(is_ocn.sum(dim=(-2, -1), keepdim=True), min=1.0)
    dt_tot = (dt_tot - (dt_tot.sum(dim=(-2, -1), keepdim=True) / wet_sum)) * is_ocn

    # Coastal cold-filament EIS boost [K] for subtropical stratocumulus coupling
    dt_up_min = (-dt_up_raw).amax(dim=(-2, -1))
    delta_eis = torch.clamp(0.55 * dt_up_min, min=0.0, max=2.2)
    return sst_c.view(-1, 1, 1) + dt_tot, dt_tot, delta_eis


# AOBA Formulation Eq. (8.21)
def compute_microsurface_24_orographic_w(
    ms: MicroSurface24,
    u_low: torch.Tensor,
    v_low: torch.Tensor,
    z_rel_c: torch.Tensor,
    cell_idx: torch.Tensor | slice | None = None,
    *,
    h_decay_m: float = 1500.0,
) -> torch.Tensor:
    """Zero-mean periodic windward orographic vertical forcing `w_oro [Nz, B, 24, 24]` [m s^-1]."""
    sl = slice(None) if cell_idx is None else cell_idx
    dtype = u_low.dtype
    dz_per = project_24_to_periodic_crm(ms, ms.dz_topo_24[sl].to(dtype), cell_idx=sl)
    w_m = ms.cell_width_m[sl].to(dtype).view(-1, 1, 1)
    dx_eff = torch.clamp((ms.alpha_crm[sl].to(dtype).view(-1, 1, 1) * w_m) / float(ms.n_grid), min=500.0)
    # Centered periodic horizontal gradient on the CRM grid
    dh_dx = (torch.roll(dz_per, -1, dims=-1) - torch.roll(dz_per, 1, dims=-1)) / (2.0 * dx_eff)
    dh_dy = (torch.roll(dz_per, -1, dims=-2) - torch.roll(dz_per, 1, dims=-2)) / (2.0 * dx_eff)
    u_c = (u_low[sl] if (cell_idx is not None and u_low.shape[0] == ms.n_cells) else u_low).view(-1, 1, 1)
    v_c = (v_low[sl] if (cell_idx is not None and v_low.shape[0] == ms.n_cells) else v_low).view(-1, 1, 1)
    w_sfc = torch.clamp(u_c * dh_dx + v_c * dh_dy, min=-2.0, max=2.0)
    w_sfc = w_sfc - w_sfc.mean(dim=(-2, -1), keepdim=True)
    zr_s = z_rel_c[:, sl] if (cell_idx is not None and z_rel_c.shape[1] == ms.n_cells) else z_rel_c
    decay = torch.exp(-torch.clamp(zr_s, min=0.0) / float(h_decay_m))
    return decay.unsqueeze(-1).unsqueeze(-1) * w_sfc.unsqueeze(0)


def compute_slope_aspect_sw_factor(
    ms: MicroSurface24,
    mu0: torch.Tensor,
    hour_angle: torch.Tensor,
    lat_cell: torch.Tensor,
    cos_dec: float,
    cell_idx: torch.Tensor | slice | None = None,
) -> torch.Tensor:
    """Mean-conserving 24x24 topographic slope-aspect direct SW modulation factor on land."""
    sl = slice(None) if cell_idx is None else cell_idx
    dtype = mu0.dtype
    is_land = 1.0 - ms.is_ocean_24[sl].to(dtype)
    se = ms.slope_east_24[sl].to(dtype) * is_land
    sn = ms.slope_north_24[sl].to(dtype) * is_land
    mu = (mu0[sl] if cell_idx is not None else mu0).view(-1, 1, 1)
    h = (hour_angle[sl] if cell_idx is not None else hour_angle).view(-1, 1, 1)
    lat = (lat_cell[sl] if cell_idx is not None else lat_cell).view(-1, 1, 1)
    sin_h = torch.sin(h)
    cos_h = torch.cos(h)
    # Local solar unit vector components (east, north) projected onto terrain normal (-dh/dx, -dh/dy, 1)
    s_east = -float(cos_dec) * sin_h
    s_north = torch.sin(lat) * (-float(cos_dec) * cos_h) + torch.cos(lat) * math.sqrt(max(1.0 - float(cos_dec) ** 2, 0.0))
    mu_loc = torch.clamp(mu - se * s_east - sn * s_north, min=0.0)
    mu_safe = torch.clamp(mu, min=0.05)
    fac_raw = torch.where(mu > 0.05, mu_loc / mu_safe, torch.ones_like(mu_loc))
    # Conserve exact horizontal-beam mean flux per cell
    fac_mean = torch.clamp(fac_raw.mean(dim=(-2, -1), keepdim=True), min=1.0e-3)
    return torch.where(mu > 0.05, fac_raw / fac_mean, torch.ones_like(fac_raw))
