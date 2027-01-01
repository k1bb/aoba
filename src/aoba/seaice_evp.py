"""Unstructured SCVT Voronoi Sea-Ice EVP Rheology & 5-Category Ice Thickness Distribution (ITD).

Extends AOBA's sea-ice transport (`ocean_ogcm.py`) with Elastic-Viscous-Plastic (EVP) rheology
and a 5-category Ice Thickness Distribution (ITD) on the orthogonal SCVT Voronoi mesh:

1. **EVP Internal Stress & Momentum Solver** (Hunke & Dukowicz, 1997, *J. Phys. Oceanogr.*,
   27, 1849-1867; Hibler, 1979, *JPO*, 9, 815-846; Turner et al., 2022, *Geosci. Model Dev.*,
   15, 3721-3751, MPAS-Seaice v1.0.0, Sec. 2.1):
   - Hibler (1979) compressive ice strength `P = P* h exp(-C* (1 - A))` with elliptical yield
     curve eccentricity `e = 2.0` (`zeta = P / (2 Delta)`, `eta = zeta / e^2`).
   - Subcycled (`N_EVP = 30`) implicit stress relaxation + semi-implicit ocean-ice quadratic drag
     and Coriolis stabilization (guaranteed stable at high polar latitudes).
2. **5-Category ITD, Conservative Advection, & Mechanical Ridging** (Lipscomb, 2001, *JGR*, 106;
   Turner et al., 2022, Sec. 2.2):
   - Five standard CICE/MPAS thickness categories (`[0, 0.6, 1.4, 2.4, 3.6, inf)` m),
     conservatively tracking area fraction `a_cat[5, nc]` and volume `v_cat[5, nc]`.
   - Mechanical ridging transfers converging excess area (`sum(a_cat) > 1`) from thin to thick
     categories while strictly conserving total ice volume (`sum(v_cat) * rho_ice == m_seaice`).

AOBA Formulation Reference: Sec. 9.7, Eqs. (9.11)-(9.12) (5-Category EVP-ITD Dynamic Sea Ice).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch

from aoba import constants as C
from aoba.kernels import (
    dispatch_seaice_evp_subcycle_metal,
    dispatch_seaice_itd_advect_tend_metal,
    dispatch_seaice_itd_fct_metal,
    dispatch_seaice_itd_sync_metal,
    get_active_gpu_backend,
)
from aoba.runtime import is_in_cuda_graph_capture_or_prep, maybe_cuda_compile
from aoba.surface import MC_SEAICE_CRIT, SURF_OCEAN, SurfaceState, _kahan_add

# 5-category ITD lower thickness bounds [m] (CICE / MPAS-Seaice standard; Turner et al., 2022)
N_ITD_CAT: int = 5
ITD_BOUNDS_M: tuple[float, ...] = (0.0, 0.60, 1.40, 2.40, 3.60)
ITD_MID_M: tuple[float, ...] = (0.30, 1.00, 1.90, 3.00, 4.50)

# Hibler (1979) & Hunke-Dukowicz (1997) EVP rheology constants
EVP_P_STAR: float = 2.75e4       # Ice compressive strength parameter P* [N m^-2]
EVP_C_STAR: float = 20.0         # Ice concentration strength decay C* [-]
EVP_ECCENT: float = 2.0          # Elliptical yield curve aspect ratio e [-]
EVP_DELTA_MIN: float = 2.0e-9    # Strain-rate regularization floor Delta_min [s^-1]
EVP_C_WATER: float = 5.5e-3      # Quadratic ice-ocean drag coefficient C_w [-]
EVP_N_SUBCYCLES: int = 24        # Fast elastic EVP subcycles per host ocean step
EVP_U_MAX_MS: float = 0.60       # Physical sea-ice speed safety cap [m s^-1]
EVP_DIFF_H: float = 40.0         # Weak lateral diffusion [m^2 s^-1] (preserves MIZ sharpness)


@dataclass
class SeaIceEVPState:
    """5-category ITD and EVP dynamic sea-ice state on the SCVT Voronoi mesh."""

    a_cat: torch.Tensor          # [5, N_cells] Ice area fraction per category (sum <= 1) [-]
    v_cat: torch.Tensor          # [5, N_cells] Ice volume per unit cell area per category [m]
    u_ice_e: torch.Tensor        # [N_edges] Edge-normal sea-ice velocity [m s^-1]
    sigma_1: torch.Tensor        # [N_cells] Isotropic compressive internal stress (s11 + s22) [N m^-1]
    sigma_s: torch.Tensor        # [N_cells] Deviatoric shear stress scalar invariant sqrt((s11-s22)^2 + 4*s12^2) [N m^-1]
    m_seaice_sync: torch.Tensor  # [N_cells] Last synced total ice mass [kg m^-2] for thermo delta
    sigma_2: torch.Tensor | None = None   # [N_cells] Deviatoric normal stress (s11 - s22) [N m^-1]
    sigma_12: torch.Tensor | None = None  # [N_cells] Deviatoric shear stress s12 [N m^-1]
    v_cat_comp: torch.Tensor | None = None  # [5, N_cells] Neumaier/Kahan float32 rounding compensation for v_cat [m]


def _get_evp_geom_cache(
    mesh: object,
    dtype: torch.dtype,
    dev: torch.device,
    cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute or retrieve Galilean-invariant strain-rate reconstruction and skew-adjoint stress divergence weights."""
    if cache is not None and "evp_w11" in cache:
        return (
            cache["evp_w11"],
            cache["evp_w22"],
            cache["evp_w12"],
            cache["evp_dw_c0"],
            cache["evp_dw_c1"],
        )
    cached = getattr(mesh, "_evp_geom_cache", None)
    if cached is not None and cached[0].device == dev and cached[0].dtype == dtype:
        if cache is not None:
            cache["evp_w11"], cache["evp_w22"], cache["evp_w12"], cache["evp_dw_c0"], cache["evp_dw_c1"] = cached
        return cached

    xyz_c = mesh.xyz_cell.detach().cpu().numpy().astype(np.float64)
    c0_np = mesh.cells_on_edge[:, 0].detach().cpu().numpy()
    c1_np = mesh.cells_on_edge[:, 1].detach().cpu().numpy()
    eoc_np = mesh.edges_on_cell.detach().cpu().numpy()
    esgn_np = mesh.edge_sign_on_cell.detach().cpu().numpy()
    dc_np = mesh.dc_edge.detach().cpu().numpy().astype(np.float64)
    dv_np = mesh.dv_edge.detach().cpu().numpy().astype(np.float64)
    area_np = mesh.area_cell.detach().cpu().numpy().astype(np.float64)

    nc, max_eoc = eoc_np.shape
    ne = c0_np.shape[0]
    r_eff = math.sqrt(max(float(area_np.sum()), 1.0) / (4.0 * math.pi))

    # Edge midpoints and unit normal vectors pointing c0 -> c1 in 3D Cartesian space
    r0 = xyz_c[c0_np]
    r1 = xyz_c[c1_np]
    re = r0 + r1
    re_norm = np.maximum(np.linalg.norm(re, axis=-1, keepdims=True), 1.0e-15)
    re /= re_norm
    n_raw = r1 - r0
    n_raw -= np.sum(n_raw * re, axis=-1, keepdims=True) * re
    n_e = n_raw / np.maximum(np.linalg.norm(n_raw, axis=-1, keepdims=True), 1.0e-15)
    area_e = np.maximum(0.5 * dc_np * dv_np, 1.0)

    w11_np = np.zeros((nc, max_eoc), dtype=np.float64)
    w22_np = np.zeros((nc, max_eoc), dtype=np.float64)
    w12_np = np.zeros((nc, max_eoc), dtype=np.float64)
    dw_c0_np = np.zeros((ne, 3), dtype=np.float64)
    dw_c1_np = np.zeros((ne, 3), dtype=np.float64)

    # Vectorized Galilean-invariant least-squares strain-rate & skew-adjoint divergence weights (zero Python cell/edge loops)
    xy_n = np.hypot(xyz_c[:, 0], xyz_c[:, 1])
    has_xy = xy_n > 1.0e-6
    xy_safe = np.where(has_xy, xy_n, 1.0)
    e1 = np.zeros_like(xyz_c)
    e1[:, 0] = np.where(has_xy, -xyz_c[:, 1] / xy_safe, 1.0)
    e1[:, 1] = np.where(has_xy, xyz_c[:, 0] / xy_safe, 0.0)
    e2 = np.cross(xyz_c, e1)
    e2 /= np.maximum(np.linalg.norm(e2, axis=-1, keepdims=True), 1.0e-15)

    l_c = np.sqrt(np.maximum(area_np, 1.0))
    valid_ce = esgn_np != 0.0
    eoc_safe = np.where(valid_ce, eoc_np, 0)
    ne_ce = n_e[eoc_safe]
    re_ce = re[eoc_safe]

    nx_ce = np.einsum("cmi,ci->cm", ne_ce, e1) * valid_ce
    ny_ce = np.einsum("cmi,ci->cm", ne_ce, e2) * valid_ce
    diff_ce = re_ce - xyz_c[:, None, :]
    dx_s = ((r_eff * np.einsum("cmi,ci->cm", diff_ce, e1)) / l_c[:, None]) * valid_ce
    dy_s = ((r_eff * np.einsum("cmi,ci->cm", diff_ce, e2)) / l_c[:, None]) * valid_ce

    mat = np.stack(
        [nx_ce, ny_ce, nx_ce * dx_s, ny_ce * dy_s, nx_ce * dy_s + ny_ce * dx_s],
        axis=-1,
    )
    w_sqrt = np.where(
        valid_ce,
        np.sqrt(np.maximum(dv_np[eoc_safe] / np.maximum(dc_np[eoc_safe], 1.0), 1.0e-6)),
        0.0,
    )
    pinv_w = np.linalg.pinv(mat * w_sqrt[:, :, None], rcond=1.0e-12) * w_sqrt[:, None, :]
    inv_lc = (1.0 / l_c)[:, None]
    w11_np = pinv_w[:, 2, :] * inv_lc
    w22_np = pinv_w[:, 3, :] * inv_lc
    w12_np = pinv_w[:, 4, :] * inv_lc

    # Track slot index m of edge e in c0 and c1 for skew-adjoint pairing (loop only over max_eoc=6)
    slot_c0 = np.full(ne, -1, dtype=np.int64)
    slot_c1 = np.full(ne, -1, dtype=np.int64)
    for m in range(max_eoc):
        c_m = np.flatnonzero(valid_ce[:, m])
        if c_m.size == 0:
            continue
        e_m = eoc_np[c_m, m]
        m_is0 = c0_np[e_m] == c_m
        if np.any(m_is0):
            slot_c0[e_m[m_is0]] = m
        m_is1 = (~m_is0) & (c1_np[e_m] == c_m)
        if np.any(m_is1):
            slot_c1[e_m[m_is1]] = m

    dw_c0_np = np.zeros((ne, 3), dtype=np.float64)
    dw_c1_np = np.zeros((ne, 3), dtype=np.float64)
    v0_m = slot_c0 >= 0
    if np.any(v0_m):
        e0_i = np.flatnonzero(v0_m)
        ic0 = c0_np[e0_i]
        m0 = slot_c0[e0_i]
        fac0 = -(area_np[ic0] / area_e[e0_i])
        g11_0 = fac0 * w11_np[ic0, m0]
        g22_0 = fac0 * w22_np[ic0, m0]
        g12_0 = fac0 * 2.0 * w12_np[ic0, m0]
        dw_c0_np[e0_i, 0] = 0.5 * (g11_0 + g22_0)
        dw_c0_np[e0_i, 1] = 0.5 * (g11_0 - g22_0)
        dw_c0_np[e0_i, 2] = g12_0
    v1_m = slot_c1 >= 0
    if np.any(v1_m):
        e1_i = np.flatnonzero(v1_m)
        ic1 = c1_np[e1_i]
        m1 = slot_c1[e1_i]
        fac1 = -(area_np[ic1] / area_e[e1_i])
        g11_1 = fac1 * w11_np[ic1, m1]
        g22_1 = fac1 * w22_np[ic1, m1]
        g12_1 = fac1 * 2.0 * w12_np[ic1, m1]
        dw_c1_np[e1_i, 0] = 0.5 * (g11_1 + g22_1)
        dw_c1_np[e1_i, 1] = 0.5 * (g11_1 - g22_1)
        dw_c1_np[e1_i, 2] = g12_1

    res = (
        torch.tensor(w11_np, device=dev, dtype=dtype).contiguous(),
        torch.tensor(w22_np, device=dev, dtype=dtype).contiguous(),
        torch.tensor(w12_np, device=dev, dtype=dtype).contiguous(),
        torch.tensor(dw_c0_np, device=dev, dtype=dtype).contiguous(),
        torch.tensor(dw_c1_np, device=dev, dtype=dtype).contiguous(),
    )
    setattr(mesh, "_evp_geom_cache", res)
    if cache is not None:
        cache["evp_w11"], cache["evp_w22"], cache["evp_w12"], cache["evp_dw_c0"], cache["evp_dw_c1"] = res
    return res


def _sync_itd_from_total_mass(
    a_cat: torch.Tensor,
    v_cat: torch.Tensor,
    m_target: torch.Tensor,
    m_prev: torch.Tensor,
    is_ocean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservatively reconcile thermodynamic `m_target - m_prev` into 5 ITD categories & rebin."""
    dtype = m_target.dtype
    dev = m_target.device
    is_ocn_f = is_ocean.to(dtype)
    if get_active_gpu_backend(dev) in ("mps", "cuda"):
        return dispatch_seaice_itd_sync_metal(
            a_cat=a_cat,
            v_cat=v_cat,
            m_target=m_target,
            m_prev=m_prev,
            is_ocn_f=is_ocn_f,
            inv_rho_seaice=1.0 / C.RHO_SEAICE,
        )
    v_target = torch.clamp(m_target / C.RHO_SEAICE, min=0.0) * is_ocn_f
    v_cur = torch.clamp(v_cat, min=0.0).sum(dim=0)
    dv = v_target - v_cur

    # Distribute positive growth into thin/existing categories, and melting proportionally across active categories
    a_tot = torch.clamp(a_cat.sum(dim=0), min=0.0, max=1.0)
    has_ice = v_cur > 1.0e-6

    # Hibler (1979) / Maykut (1982) open-lead-weighted lateral frazil growth into Cat 0 (r_lead = 1.65, h0 = 0.24 m)
    # and basal/congelation thickening weighted by existing category area fractions
    f_open = torch.clamp(1.0 - a_tot, min=0.0, max=1.0)
    f_lat = (1.65 * f_open) / torch.clamp(1.65 * f_open + a_tot, min=1.0e-6)
    dv_pos_scalar = torch.clamp(dv, min=0.0)
    dv_lat = torch.where(has_ice, dv_pos_scalar * f_lat, dv_pos_scalar) * is_ocn_f
    dv_cong = dv_pos_scalar - dv_lat

    w_cong = torch.where(
        has_ice.unsqueeze(0),
        a_cat / torch.clamp(a_tot.unsqueeze(0), min=1.0e-6),
        torch.zeros_like(a_cat),
    )
    w_melt = torch.where(
        has_ice.unsqueeze(0),
        v_cat / torch.clamp(v_cur.unsqueeze(0), min=1.0e-6),
        torch.zeros_like(v_cat),
    )
    dv_pos = dv_cong.unsqueeze(0) * w_cong
    dv_pos[0] = dv_pos[0] + dv_lat
    dv_neg = torch.clamp(dv, max=0.0).unsqueeze(0) * w_melt
    v_new = torch.clamp(v_cat + dv_pos + dv_neg, min=0.0) * is_ocn_f.unsqueeze(0)

    # Expand Cat 0 area from lateral frazil pancake ice growth (h_0 = 0.24 m) and shrink with category-aware
    # lateral melt (thin MIZ Cat 0 exponent 0.74; pack categories n >= 1 Hibler sqrt exponent 0.50)
    a_new = a_cat.clone()
    da0_lat = torch.minimum(dv_lat / 0.24, torch.where(has_ice, f_open, torch.ones_like(f_open)))
    a_new[0] = torch.clamp(a_new[0] + da0_lat, 0.0, 1.0) * is_ocn_f
    melt_ratio = torch.where(v_cat > 1.0e-7, torch.clamp(v_new / torch.clamp(v_cat, min=1.0e-7), 0.0, 1.0), torch.ones_like(v_cat))
    melt_scale = torch.cat([torch.pow(melt_ratio[0:1], 0.74), torch.sqrt(melt_ratio[1:])], dim=0)
    a_new = torch.where(dv.unsqueeze(0) < 0.0, a_new * melt_scale, a_new)
    a_new = torch.where(v_new > 1.0e-12, a_new, torch.zeros_like(a_new))
    thin_cap = torch.clamp(v_new / 0.14, max=1.0)
    a_new = torch.where((v_new > 1.0e-12) & (a_new > 1.0e-8) & (v_new / torch.clamp(a_new, min=1.0e-12) < 0.14), thin_cap, a_new)
    a_new = torch.where((v_new > 1.0e-12) & (a_new <= 1.0e-11), torch.clamp(v_new / 0.24, 1.0e-12, 1.0), a_new)

    # Exact category rebinning whenever thickness h_n = v_n / a_n crosses ITD_BOUNDS_M
    a_out = torch.zeros_like(a_new)
    v_out = torch.zeros_like(v_new)
    bounds = ITD_BOUNDS_M
    for n in range(N_ITD_CAT):
        an = a_new[n]
        vn = v_new[n]
        hn = vn / torch.clamp(an, min=1.0e-12)
        active = vn > 1.0e-12
        # Determine target category index for each cell's category-n ice
        tgt = torch.zeros_like(an, dtype=torch.int64)
        for c in range(1, N_ITD_CAT):
            tgt = torch.where(hn >= bounds[c], torch.full_like(tgt, c), tgt)
        for c in range(N_ITD_CAT):
            m_c = (active & (tgt == c)).to(dtype)
            a_out[c] = a_out[c] + an * m_c
            v_out[c] = v_out[c] + vn * m_c

    # Enforce sum(a_out) <= 1.0 via mechanical ridging (thin -> thick, conserving total volume exactly!)
    a_sum = a_out.sum(dim=0)
    excess = torch.clamp(a_sum - 1.0, min=0.0)
    if bool((excess > 1.0e-6).any()):
        # Ridge excess area starting from thinnest categories into thicker categories (h_ridge ~ 2x)
        rem = excess
        for n in range(N_ITD_CAT - 1):
            take_a = torch.minimum(a_out[n], rem)
            frac = take_a / torch.clamp(a_out[n], min=1.0e-7)
            move_v = v_out[n] * frac
            a_out[n] = a_out[n] - take_a
            v_out[n] = v_out[n] - move_v
            # Ridged ice doubles thickness -> half the area in category n+1
            a_out[n + 1] = a_out[n + 1] + 0.5 * take_a
            v_out[n + 1] = v_out[n + 1] + move_v
            rem = torch.clamp(a_out.sum(dim=0) - 1.0, min=0.0)
        # Final safety scale on area only (never alters volume v_out!)
        a_sum2 = a_out.sum(dim=0)
        a_out = torch.where(a_sum2.unsqueeze(0) > 1.0, a_out / torch.clamp(a_sum2.unsqueeze(0), min=1.0), a_out)

    # Exact volume rescaling check (guard against float32 sub-ULP drift)
    v_sum_out = v_out.sum(dim=0)
    scale_v = torch.where(v_sum_out > 1.0e-12, v_target / torch.clamp(v_sum_out, min=1.0e-12), torch.ones_like(v_target))
    v_out = v_out * scale_v.unsqueeze(0) * is_ocn_f.unsqueeze(0)
    a_out = torch.clamp(a_out, 0.0, 1.0) * is_ocn_f.unsqueeze(0)
    return a_out, v_out


def init_seaice_evp_state(sfc: SurfaceState, mesh) -> SeaIceEVPState:
    """Initialize 5-category ITD and EVP dynamic sea-ice state from `sfc.m_seaice`."""
    dev = sfc.m_seaice.device
    dtype = sfc.m_seaice.dtype
    nc = mesh.n_cells
    ne = mesh.n_edges
    is_ocean = sfc.surf_type == SURF_OCEAN

    a_cat = torch.zeros((N_ITD_CAT, nc), device=dev, dtype=dtype)
    v_cat = torch.zeros((N_ITD_CAT, nc), device=dev, dtype=dtype)
    v_tot = torch.clamp(sfc.m_seaice / C.RHO_SEAICE, min=0.0) * is_ocean.to(dtype)
    a_tot = torch.clamp(torch.clamp(sfc.m_seaice, min=0.0) / MC_SEAICE_CRIT, 0.0, 1.0) * is_ocean.to(dtype)
    h_mean = v_tot / torch.clamp(a_tot, min=1.0e-5)

    # Place initial ice into its matching ITD thickness category
    tgt = torch.zeros(nc, device=dev, dtype=torch.int64)
    for c in range(1, N_ITD_CAT):
        tgt = torch.where(h_mean >= ITD_BOUNDS_M[c], torch.full_like(tgt, c), tgt)
    for c in range(N_ITD_CAT):
        m_c = ((v_tot > 1.0e-6) & (tgt == c)).to(dtype)
        a_cat[c] = a_tot * m_c
        v_cat[c] = v_tot * m_c

    return SeaIceEVPState(
        a_cat=a_cat,
        v_cat=v_cat,
        u_ice_e=torch.zeros(ne, device=dev, dtype=dtype),
        sigma_1=torch.zeros(nc, device=dev, dtype=dtype),
        sigma_s=torch.zeros(nc, device=dev, dtype=dtype),
        m_seaice_sync=sfc.m_seaice.clone(),
        sigma_2=torch.zeros(nc, device=dev, dtype=dtype),
        sigma_12=torch.zeros(nc, device=dev, dtype=dtype),
        v_cat_comp=torch.zeros((N_ITD_CAT, nc), device=dev, dtype=dtype),
    )


def _evp_subcycle_core(
    u_ice_e: torch.Tensor,
    sigma_1: torch.Tensor,
    sigma_2: torch.Tensor,
    sigma_12: torch.Tensor,
    sigma_s: torch.Tensor,
    p_strength: torch.Tensor,
    m_ice_e: torch.Tensor,
    a_ice_e: torch.Tensor,
    tau_air_e: torch.Tensor,
    u_ocn_e: torch.Tensor,
    grad_eta_e: torch.Tensor,
    f_vert: torch.Tensor,
    v0_e: torch.Tensor,
    v1_e: torch.Tensor,
    ep_idx: torch.Tensor,
    w_trisk: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    w11: torch.Tensor,
    w22: torch.Tensor,
    w12: torch.Tensor,
    dw_c0: torch.Tensor,
    dw_c1: torch.Tensor,
    mask_e: torch.Tensor,
    is_ocn_f: torch.Tensor,
    u_cap: float,
    dt: float,
    n_sub: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor Galilean-invariant MPAS-Seaice EVP elastic subcycling on Voronoi C-grid."""
    dt_e = dt / float(n_sub)
    t_damp = 0.36 * dt  # Hunke & Dukowicz (1997) elastic damping timescale T = 0.36 * dt
    e2_inv = 1.0 / (EVP_ECCENT * EVP_ECCENT)
    # Implicit elastic relaxation factor alpha = dt_e / T_damp
    alpha_e = dt_e / max(t_damp, 1.0)
    inv_1pa = 1.0 / (1.0 + alpha_e)

    # Planetary Coriolis edge factor f_e for TRiSK rotation (no nonlinear advection in EVP)
    f_e = 0.5 * (f_vert[v0_e] + f_vert[v1_e])
    f_pair = 0.5 * (f_e.unsqueeze(-1) + f_e[ep_idx])
    cor_w = w_trisk * f_pair  # [n_edges, max_trisk]

    m_safe = torch.clamp(m_ice_e, min=10.0)
    has_ice_e = (m_ice_e > 1.0).to(u_ice_e.dtype) * mask_e
    u_cur = u_ice_e * has_ice_e
    s1 = sigma_1
    s2 = sigma_2
    s12 = sigma_12
    ss = sigma_s

    dw0_s1, dw0_s2, dw0_s12 = dw_c0[:, 0], dw_c0[:, 1], dw_c0[:, 2]
    dw1_s1, dw1_s2, dw1_s12 = dw_c1[:, 0], dw_c1[:, 1], dw_c1[:, 2]

    for _ in range(n_sub):
        # 1. Galilean-invariant least-squares symmetric strain-rate tensor on Voronoi cells
        u_eoc = u_cur[eoc]
        e11 = (u_eoc * w11).sum(dim=-1) * is_ocn_f
        e22 = (u_eoc * w22).sum(dim=-1) * is_ocn_f
        e12 = (u_eoc * w12).sum(dim=-1) * is_ocn_f

        eps_i = e11 + e22
        eps_d = e11 - e22
        eps_ii = torch.sqrt(eps_d * eps_d + 4.0 * e12 * e12)
        delta_kin = torch.sqrt(eps_i * eps_i + e2_inv * eps_ii * eps_ii)
        delta = delta_kin + EVP_DELTA_MIN

        # Hunke & Dukowicz (1997) viscous-plastic moduli + Kreyscher (2000) pressure replacement
        zeta = p_strength / (2.0 * delta)
        eta_v = zeta * e2_inv
        s1_target = 2.0 * zeta * (eps_i - delta_kin)
        s2_target = 2.0 * eta_v * eps_d
        s12_target = 2.0 * eta_v * e12

        s1_raw = (s1 + alpha_e * s1_target) * inv_1pa
        s2_raw = (s2 + alpha_e * s2_target) * inv_1pa
        s12_raw = (s12 + alpha_e * s12_target) * inv_1pa

        s1 = torch.clamp(torch.maximum(s1_raw, -2.0 * p_strength - 1.0), max=0.0) * is_ocn_f
        ss_mag = torch.sqrt(s2_raw * s2_raw + 4.0 * s12_raw * s12_raw)
        ss_cap = p_strength + 1.0
        ss_scale = torch.where(ss_mag > ss_cap, ss_cap / torch.clamp(ss_mag, min=1.0e-12), torch.ones_like(ss_mag))
        s2 = (s2_raw * ss_scale) * is_ocn_f
        s12 = (s12_raw * ss_scale) * is_ocn_f
        ss = torch.minimum(ss_mag, ss_cap) * is_ocn_f

        # 2. Skew-adjoint full stress tensor divergence projected along edge normal
        f_int_e = (
            dw0_s1 * s1[c0] + dw0_s2 * s2[c0] + dw0_s12 * s12[c0]
            + dw1_s1 * s1[c1] + dw1_s2 * s2[c1] + dw1_s12 * s12[c1]
        ) * has_ice_e

        # 3. 2-stage semi-implicit midpoint momentum update with implicit ocean drag
        #    for inertial stability at high latitudes.
        f_ext_e = a_ice_e * tau_air_e + f_int_e - m_ice_e * C.GRAVITY * grad_eta_e
        u_rel_mag = torch.abs(u_cur - u_ocn_e) + 0.05
        c_drag_o = a_ice_e * C.RHO_SEAWATER * EVP_C_WATER * u_rel_mag  # [kg m^-2 s^-1]
        cor_0 = (cor_w * u_cur[ep_idx]).sum(dim=-1) * m_ice_e
        u_half = torch.clamp(
            ((m_safe * u_cur + (0.5 * dt_e) * (f_ext_e + cor_0 + c_drag_o * u_ocn_e))
             / (m_safe + (0.5 * dt_e) * c_drag_o)) * has_ice_e,
            -u_cap,
            u_cap,
        )
        cor_half = (cor_w * u_half[ep_idx]).sum(dim=-1) * m_ice_e
        u_rel_h = torch.abs(u_half - u_ocn_e) + 0.05
        c_drag_h = a_ice_e * C.RHO_SEAWATER * EVP_C_WATER * u_rel_h
        rhs_u = m_safe * u_cur + dt_e * (f_ext_e + cor_half + c_drag_h * u_ocn_e)
        u_cur = torch.clamp((rhs_u / (m_safe + dt_e * c_drag_h)) * has_ice_e, -u_cap, u_cap)

    return u_cur, s1, s2, s12, ss


def step_seaice_evp_itd_voronoi(
    evp: SeaIceEVPState,
    sfc: SurfaceState,
    mesh,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    u_ocn_e: torch.Tensor,
    eta_ocn: torch.Tensor,
    dt: float,
    cache: dict | None = None,
    enable_fct: bool = False,
) -> None:
    """Advance 5-category ITD and EVP sea-ice dynamics on SCVT Voronoi mesh, updating `sfc.m_seaice`."""
    is_ocean = sfc.surf_type == SURF_OCEAN
    dtype = sfc.m_seaice.dtype
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    eoc = mesh.edges_on_cell
    if cache is not None:
        is_ocn_f = cache["is_ocn_f"]
        mask_e = cache["ocn_e0f"]
        div_w = cache["div_w"]
        inv_dc_edge = cache["inv_dc_edge"]
    else:
        is_ocn_f = is_ocean.to(dtype)
        mask_e = (is_ocean[c0] & is_ocean[c1]).to(dtype)
        div_w = (mesh.edge_sign_on_cell.to(dtype) * mesh.dv_edge[eoc].to(dtype)) / mesh.area_cell.unsqueeze(-1)
        inv_dc_edge = 1.0 / mesh.dc_edge

    # 1. Reconcile latest thermodynamic sea-ice growth/melt from `step_surface` into 5 ITD categories
    evp.a_cat, evp.v_cat = _sync_itd_from_total_mass(
        evp.a_cat, evp.v_cat, sfc.m_seaice, evp.m_seaice_sync, is_ocean
    )
    if evp.v_cat_comp is not None:
        evp.v_cat_comp.zero_()

    # 2. Compute Hibler (1979) ice compressive strength P = P* h exp(-C* (1 - A))
    a_tot = torch.clamp(evp.a_cat.sum(dim=0), 0.0, 1.0)
    v_tot = torch.clamp(evp.v_cat.sum(dim=0), min=0.0)
    p_strength = (EVP_P_STAR * v_tot * torch.exp(-EVP_C_STAR * (1.0 - a_tot))) * is_ocn_f

    m_ice_c = v_tot * C.RHO_SEAICE
    m_ice_e = 0.5 * (m_ice_c[c0] + m_ice_c[c1]) * mask_e
    a_ice_e = 0.5 * (a_tot[c0] + a_tot[c1]) * mask_e
    tx_air = -tau_x_sfc
    ty_air = -tau_y_sfc
    tau_air_e = (0.5 * (tx_air[c0] + tx_air[c1]) * mesh.east_normal_edge + 0.5 * (ty_air[c0] + ty_air[c1]) * mesh.north_normal_edge) * mask_e
    grad_eta_e = ((eta_ocn[c1] - eta_ocn[c0]) * inv_dc_edge) * mask_e

    dc_min = getattr(mesh, "_dc_edge_min_m", None)
    if dc_min is None:
        dc_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dc_min)
    u_cap = min(EVP_U_MAX_MS, 0.25 * dc_min / max(dt, 1.0))

    # 3. Subcycled EVP momentum & internal stress solver
    dev = sfc.m_seaice.device
    if evp.sigma_2 is None:
        evp.sigma_2 = torch.zeros_like(evp.sigma_1)
    if evp.sigma_12 is None:
        evp.sigma_12 = torch.zeros_like(evp.sigma_1)
    w11, w22, w12, dw_c0, dw_c1 = _get_evp_geom_cache(mesh, dtype, dev, cache)

    if get_active_gpu_backend(dev) in ("mps", "cuda"):
        evp_c = cache if cache is not None else {}
        c0_i32 = evp_c.get("c0_i32")
        if c0_i32 is None:
            c0_i32 = c0.to(torch.int32).contiguous()
            c1_i32 = c1.to(torch.int32).contiguous()
            eoc_i32 = eoc.to(torch.int32).contiguous()
            if cache is not None:
                cache["c0_i32"] = c0_i32
                cache["c1_i32"] = c1_i32
                cache["eoc_i32"] = eoc_i32
        else:
            c1_i32 = evp_c["c1_i32"]
            eoc_i32 = evp_c["eoc_i32"]
        ep_idx_i32 = evp_c.get("ep_idx_i32")
        if ep_idx_i32 is None:
            ep_idx_i32 = mesh.trisk_edges.to(torch.int32).contiguous()
            f_e = 0.5 * (mesh.f_vert[mesh.verts_on_edge[:, 0]] + mesh.f_vert[mesh.verts_on_edge[:, 1]])
            f_pair = 0.5 * (f_e.unsqueeze(-1) + f_e[mesh.trisk_edges])
            cor_w_c = (mesh.trisk_weights * f_pair).contiguous()
            if cache is not None:
                cache["ep_idx_i32"] = ep_idx_i32
                cache["evp_cor_w"] = cor_w_c
        else:
            cor_w_c = evp_c["evp_cor_w"]
        dt_e = float(dt) / float(EVP_N_SUBCYCLES)
        t_damp = 0.36 * float(dt)
        alpha_e = dt_e / max(t_damp, 1.0)
        inv_1pa = 1.0 / (1.0 + alpha_e)
        e2_inv = 1.0 / (EVP_ECCENT * EVP_ECCENT)
        has_ice_e = (m_ice_e > 1.0).to(dtype) * mask_e
        pre_compact = None
        is_capturing = is_in_cuda_graph_capture_or_prep(dev)
        if (not is_capturing) and (cache is not None):
            # Cache 3-Voronoi-ring-dilated active sea-ice + near-freezing (< T_FREEZE + 2 K) compaction for 16 ocean steps:
            # mathematically bit-identical to per-step compaction (kernels early-exit on zero-strength/zero-ice halo items)
            # while eliminating 30 of 32 GPU->CPU `torch.nonzero` sync stalls across every 16 ocean steps.
            cc_hit = cache.get("_evp_compact_cache")
            if cc_hit is not None and int(cc_hit[4]) > 0:
                cache["_evp_compact_cache"] = (cc_hit[0], cc_hit[1], cc_hit[2], cc_hit[3], int(cc_hit[4]) - 1)
                pre_compact = (cc_hit[0], cc_hit[1], cc_hit[2], cc_hit[3])
            else:
                cold_c = is_ocean & (
                    (p_strength > 0.0)
                    | (evp.sigma_1 != 0.0)
                    | (evp.sigma_2 != 0.0)
                    | (evp.sigma_12 != 0.0)
                    | (sfc.m_seaice > 0.0)
                    | (sfc.t_ocean_ml < (C.T_FREEZE + 2.0))
                )
                dil_c = cold_c
                for _ in range(3):
                    e_hit = dil_c[c0] | dil_c[c1]
                    dil_c = (dil_c | e_hit[eoc].any(dim=-1)) & is_ocean
                e_mask_d = (dil_c[c0] | dil_c[c1]) & (mask_e > 0.5)
                ocn_c_i = torch.nonzero(dil_c, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
                ocn_e_i = torch.nonzero(e_mask_d, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
                n_ci, n_ei = int(ocn_c_i.numel()), int(ocn_e_i.numel())
                cache["_evp_compact_cache"] = (ocn_c_i, n_ci, ocn_e_i, n_ei, 15)
                pre_compact = (ocn_c_i, n_ci, ocn_e_i, n_ei)
        evp.u_ice_e, evp.sigma_1, evp.sigma_2, evp.sigma_12, evp.sigma_s = dispatch_seaice_evp_subcycle_metal(
            u_ice_e=evp.u_ice_e,
            sigma_1=evp.sigma_1,
            sigma_2=evp.sigma_2,
            sigma_12=evp.sigma_12,
            sigma_s=evp.sigma_s,
            p_strength=p_strength,
            m_ice_e=m_ice_e,
            a_ice_e=a_ice_e,
            tau_air_e=tau_air_e,
            u_ocn_e=u_ocn_e,
            grad_eta_e=grad_eta_e,
            cor_w=cor_w_c,
            ep_idx_i32=ep_idx_i32,
            c0_i32=c0_i32,
            c1_i32=c1_i32,
            eoc_i32=eoc_i32,
            w11=w11,
            w22=w22,
            w12=w12,
            dw_c0=dw_c0,
            dw_c1=dw_c1,
            has_ice_e=has_ice_e,
            is_ocn_f=is_ocn_f,
            alpha_e=alpha_e,
            inv_1pa=inv_1pa,
            e2_inv=e2_inv,
            delta_min=EVP_DELTA_MIN,
            dt_e=dt_e,
            u_cap=u_cap,
            rho_sw_cw=C.RHO_SEAWATER * EVP_C_WATER,
            gravity=C.GRAVITY,
            n_sub=EVP_N_SUBCYCLES,
            pre_compact=pre_compact,
        )
    else:
        evp_fn = maybe_cuda_compile(_evp_subcycle_core, device=dev)
        evp.u_ice_e, evp.sigma_1, evp.sigma_2, evp.sigma_12, evp.sigma_s = evp_fn(
            evp.u_ice_e, evp.sigma_1, evp.sigma_2, evp.sigma_12, evp.sigma_s, p_strength, m_ice_e, a_ice_e,
            tau_air_e, u_ocn_e, grad_eta_e, mesh.f_vert,
            mesh.verts_on_edge[:, 0], mesh.verts_on_edge[:, 1], mesh.trisk_edges, mesh.trisk_weights,
            c0, c1, eoc, w11, w22, w12, dw_c0, dw_c1, mask_e, is_ocn_f, u_cap, float(dt), EVP_N_SUBCYCLES,
        )

    # 4. Batched strictly conservative Voronoi advection of [a_cat(5), v_cat(5), swe(1)]
    diff_w = EVP_DIFF_H * inv_dc_edge * mask_e
    q_all = torch.cat([evp.a_cat, evp.v_cat, torch.clamp(sfc.swe_seaice, min=0.0).unsqueeze(0)], dim=0)

    use_gpu_itd = get_active_gpu_backend(dev) in ("mps", "cuda") and dtype == torch.float32
    if use_gpu_itd:
        evp_c = cache if cache is not None else {}
        eoc_i32_a = evp_c.get("eoc_i32")
        if eoc_i32_a is None:
            eoc_i32_a = eoc.to(torch.int32).contiguous()
            if cache is not None:
                cache["eoc_i32"] = eoc_i32_a
        nb_c_i32 = evp_c.get("itd_nb_c_i32")
        if nb_c_i32 is None:
            eoc_l = eoc.to(torch.long)
            c_self = torch.arange(int(mesh.n_cells), device=dev, dtype=torch.long).unsqueeze(1)
            nb_c_i32 = torch.where(c0[eoc_l] == c_self, c1[eoc_l], c0[eoc_l]).to(torch.int32).contiguous()
            if cache is not None:
                cache["itd_nb_c_i32"] = nb_c_i32
        itd_ocn_idx = evp_c.get("itd_ocn_c_idx")
        itd_n_ocn = int(evp_c.get("itd_n_ocn_c", -1))
        if itd_ocn_idx is None or itd_n_ocn < 0:
            itd_ocn_idx = torch.nonzero(is_ocn_f > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
            itd_n_ocn = int(itd_ocn_idx.numel())
            if cache is not None:
                cache["itd_ocn_c_idx"] = itd_ocn_idx
                cache["itd_n_ocn_c"] = itd_n_ocn

        def _tend_b(q: torch.Tensor) -> torch.Tensor:
            return dispatch_seaice_itd_advect_tend_metal(
                q_in=q,
                is_ocn_f=is_ocn_f,
                eoc_i32=eoc_i32_a,
                nb_c_i32=nb_c_i32,
                div_w=div_w,
                u_ice_e=evp.u_ice_e,
                diff_w=diff_w,
                ocn_c_idx=itd_ocn_idx,
                n_ocn_c=itd_n_ocn,
            )
    else:
        u_pos = torch.clamp(evp.u_ice_e, min=0.0)
        u_neg = torch.clamp(evp.u_ice_e, max=0.0)

        def _tend_b(q: torch.Tensor) -> torch.Tensor:
            f_q = (
                u_pos.unsqueeze(0) * q[:, c0]
                + u_neg.unsqueeze(0) * q[:, c1]
                - (q[:, c1] - q[:, c0]) * diff_w.unsqueeze(0)
            )
            return -(f_q[:, eoc] * div_w.unsqueeze(0)).sum(dim=-1) * is_ocn_f.unsqueeze(0)

    t0 = _tend_b(q_all)
    if enable_fct:
        # Midpoint 2nd-order space+time Zalesak (1979) Voronoi FCT; AOBA Formulation Eq. (9.12b)
        q_td = torch.clamp(q_all + dt * t0, min=0.0) * is_ocn_f.unsqueeze(0)
        q_half = torch.clamp(q_all + (0.5 * dt) * t0, min=0.0) * is_ocn_f.unsqueeze(0)
        if use_gpu_itd:
            dq_rk2 = dispatch_seaice_itd_fct_metal(
                q_in=q_all,
                q_td=q_td,
                q_half=q_half,
                t_lo=t0,
                is_ocn_f=is_ocn_f,
                mask_e=mask_e,
                eoc_i32=eoc_i32_a,
                nb_c_i32=nb_c_i32,
                div_w=div_w,
                u_ice_e=evp.u_ice_e,
                diff_w=diff_w,
                dt=float(dt),
                ocn_c_idx=itd_ocn_idx,
                n_ocn_c=itd_n_ocn,
            )
        else:
            f_lo_e = (
                u_pos.unsqueeze(0) * q_all[:, c0]
                + u_neg.unsqueeze(0) * q_all[:, c1]
                - (q_all[:, c1] - q_all[:, c0]) * diff_w.unsqueeze(0)
            ) * mask_e.unsqueeze(0)
            f_hi_e = (
                0.5 * evp.u_ice_e.unsqueeze(0) * (q_half[:, c0] + q_half[:, c1])
                - (q_half[:, c1] - q_half[:, c0]) * diff_w.unsqueeze(0)
            ) * mask_e.unsqueeze(0)
            a_e = (f_hi_e - f_lo_e) * mask_e.unsqueeze(0)
            a_in = -(a_e[:, eoc] * div_w.unsqueeze(0))
            p_plus = dt * torch.clamp(a_in, min=0.0).sum(dim=-1)
            p_minus = dt * torch.clamp(-a_in, min=0.0).sum(dim=-1)
            q_hi0 = torch.maximum(q_all, q_td)
            q_lo0 = torch.minimum(q_all, q_td)
            act_ocn = ((div_w != 0.0) & (mask_e[eoc] > 0.5)).unsqueeze(0)
            e_hi = torch.maximum(q_hi0[:, c0], q_hi0[:, c1])
            e_lo = torch.minimum(q_lo0[:, c0], q_lo0[:, c1])
            q_max = torch.maximum(q_hi0, torch.where(act_ocn, e_hi[:, eoc], q_hi0.unsqueeze(-1)).max(dim=-1).values)
            q_min = torch.minimum(q_lo0, torch.where(act_ocn, e_lo[:, eoc], q_lo0.unsqueeze(-1)).min(dim=-1).values)
            eps = 1.0e-12
            r_plus = torch.where(
                p_plus > eps,
                torch.clamp(torch.clamp(q_max - q_td, min=0.0) / (p_plus + eps), 0.0, 1.0),
                torch.ones_like(q_all),
            )
            r_minus = torch.where(
                p_minus > eps,
                torch.clamp(torch.clamp(q_td - q_min, min=0.0) / (p_minus + eps), 0.0, 1.0),
                torch.ones_like(q_all),
            )
            c_lim_e = torch.where(
                a_e >= 0.0,
                torch.minimum(r_minus[:, c0], r_plus[:, c1]),
                torch.minimum(r_plus[:, c0], r_minus[:, c1]),
            ) * mask_e.unsqueeze(0)
            div_a = ((c_lim_e * a_e)[:, eoc] * div_w.unsqueeze(0)).sum(dim=-1) * is_ocn_f.unsqueeze(0)
            dq_rk2 = dt * (t0 - div_a)
    else:
        q_1 = torch.clamp(q_all + dt * t0, min=0.0) * is_ocn_f.unsqueeze(0)
        t1 = _tend_b(q_1)
        dq_rk2 = (0.5 * dt) * (t0 + t1)

    if evp.v_cat_comp is None:
        evp.v_cat_comp = torch.zeros_like(evp.v_cat)
    evp.a_cat = torch.clamp(q_all[:N_ITD_CAT] + dq_rk2[:N_ITD_CAT], min=0.0) * is_ocn_f.unsqueeze(0)
    v_adv, v_comp = _kahan_add(evp.v_cat, dq_rk2[N_ITD_CAT : 2 * N_ITD_CAT], evp.v_cat_comp)
    v_clamped = v_adv < 0.0
    evp.v_cat = torch.clamp(v_adv, min=0.0) * is_ocn_f.unsqueeze(0)
    evp.v_cat_comp = torch.where(v_clamped, torch.zeros_like(v_comp), v_comp) * is_ocn_f.unsqueeze(0)
    swe_next = torch.clamp(q_all[2 * N_ITD_CAT] + dq_rk2[2 * N_ITD_CAT], min=0.0) * is_ocn_f
    sfc.swe_seaice = torch.where(is_ocean, swe_next, sfc.swe_seaice)

    # 5. Mechanical ridging & exact ITD rebinning -> write conserved total mass back to sfc.m_seaice
    m_adv = torch.clamp((evp.v_cat + evp.v_cat_comp).sum(dim=0), min=0.0) * C.RHO_SEAICE
    evp.a_cat, evp.v_cat = _sync_itd_from_total_mass(evp.a_cat, evp.v_cat, m_adv, m_adv, is_ocean)
    evp.v_cat_comp.zero_()
    m_final = evp.v_cat.sum(dim=0) * C.RHO_SEAICE
    sfc.m_seaice = torch.where(is_ocean, m_final, sfc.m_seaice)
    evp.m_seaice_sync = sfc.m_seaice.clone()
