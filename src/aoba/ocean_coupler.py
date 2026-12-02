"""Exact Voronoi Conservative Atmosphere <-> High-Resolution Ocean Grid Coupler.

Enables AOBA to run its 3D SCVT OGCM (`ogcm.py`), FlexPFT marine biogeochemistry
(`ocean_bgc.py`), and EVP-ITD sea-ice dynamics (`seaice_evp.py`) on an **independent
higher-resolution icosahedral SCVT mesh** (`ocean_glevel > glevel`, e.g., Glevel-3/5
superparameterized atmosphere coupled to a Glevel-6/7/8 eddy-permitting or
eddy-resolving ocean) while strictly preserving fine-scale SST fronts, western boundary
currents, eddies, and global heat/freshwater/ice conservation.

Mathematical Construction
-------------------------
Every coarse host atmosphere cell `i` on the unit sphere is the exact spherical Voronoi
polygon of its generator `xyz_atm[i]`. Consequently, each fine ocean cell center
`xyz_ocn[j]` belongs to the unique parent atmosphere cell:

    parent[j] = argmax_i (xyz_ocn[j] . xyz_atm[i])

- **Ocean -> Atmosphere (`ocn_to_atm_mean`)**: Exact area-weighted average over all wet
  fine ocean cells inside each coarse atmosphere cell via vectorized `scatter_add_`,
  with nearest-wet-cell fallback along mismatched coastal boundaries.
- **Atmosphere -> Ocean (`atm_to_ocn_intensive` / `atm_to_ocn_conservative`)**:
  Direct gather of intensive forcing fields (wind stress, 10 m wind, PAR, ice fraction),
  or globally area-conserving transfer of extensive fluxes (runoff, freshwater, heat
  increments) so global integrals match across mismatched land-sea masks.
- **Increment-Based Surface Coupling**: Atmospheric surface-layer tendencies
  `(dT_sfc, dm_ice_sfc, dswe_sfc)` from `step_surface` are applied directly to the fine
  ocean surface state `ocn_sfc` (with exact latent-heat freezing protection) so fine-scale
  ocean SST and sea-ice structures are never diffused onto the coarse atmospheric grid.

AOBA Formulation Reference: Sec. 9.5, Eq. (9.8) (Independent Fine Ocean Grid Voronoi Conservative Coupler).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import SURF_OCEAN, _kahan_add


@dataclass
class OceanAtmosCoupler:
    """Precomputed GPU-resident Voronoi coupler between coarse atmosphere and fine ocean SCVT meshes."""

    n_atm: int
    n_ocn: int
    atm_glevel: int
    ocn_glevel: int
    ocn_to_atm_idx: torch.Tensor         # [N_ocn] int64 parent host atmosphere cell index
    ocn_to_atm_ocn_idx: torch.Tensor     # [N_ocn] int64 nearest coarse OCEAN host cell (avoids land-drag leakage)
    atm_to_ocn_nearest_wet: torch.Tensor # [N_atm] int64 nearest wet fine ocean cell (coastal fallback)
    ocn_wet_mask: torch.Tensor           # [N_ocn] bool (fine ocean cell is wet SURF_OCEAN)
    atm_ocn_mask: torch.Tensor           # [N_atm] bool (coarse host cell is SURF_OCEAN)
    ocn_area: torch.Tensor               # [N_ocn] float32 fine cell area [m^2]
    atm_area: torch.Tensor               # [N_atm] float32 coarse cell area [m^2]
    ocn_wet_area: torch.Tensor           # [N_ocn] float32 ocn_area * ocn_wet_mask
    atm_wet_area_sum: torch.Tensor       # [N_atm] float32 sum of fine wet ocean area inside host cell
    has_wet_children: torch.Tensor       # [N_atm] bool (atm_wet_area_sum > 0)
    coastal_ocn_nearest: torch.Tensor    # [N_atm] int64 nearest wet fine ocean cell for coastal runoff routing
    has_orphan_all: bool = True          # Static flag: any coarse cell lacks wet children (avoids per-step sync)
    has_orphan_ocn: bool = True          # Static flag: any coarse ocean cell lacks wet children


def _nearest_spherical_indices(
    src_xyz: torch.Tensor,
    dst_xyz: torch.Tensor,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Return index in `dst_xyz` minimizing great-circle distance for every point in `src_xyz`.

    On the unit sphere, minimizing 3D Euclidean distance `||x - y||^2 = 2 - 2 (x . y)` is
    mathematically identical to maximizing `x . y`, so a `scipy.spatial.cKDTree` query runs
    in `O((N_src + N_dst) log N_dst)` instead of `O(N_src * N_dst)`.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    src_np = src_xyz.detach().cpu().numpy().astype(np.float64, copy=False)
    dst_np = dst_xyz.detach().cpu().numpy().astype(np.float64, copy=False)
    tree = cKDTree(dst_np)
    _, idx = tree.query(src_np, k=1)
    return torch.from_numpy(np.asarray(idx, dtype=np.int64))


def build_ocean_atmos_coupler(
    atm_mesh: SCVTMesh,
    ocn_mesh: SCVTMesh,
    device: torch.device | None = None,
) -> OceanAtmosCoupler:
    """Construct an exact spherical Voronoi coupler between `atm_mesh` and `ocn_mesh`."""
    dev = device if device is not None else atm_mesh.area_cell.device
    n_atm = int(atm_mesh.n_cells)
    n_ocn = int(ocn_mesh.n_cells)

    # Exact Voronoi containment: fine ocean cell center -> coarse atmosphere parent cell
    ocn_to_atm = _nearest_spherical_indices(ocn_mesh.xyz_cell, atm_mesh.xyz_cell).to(dev)

    ocn_wet = (ocn_mesh.surf_type.to(dev) == SURF_OCEAN)
    atm_ocn = (atm_mesh.surf_type.to(dev) == SURF_OCEAN)
    ocn_area = ocn_mesh.area_cell.to(device=dev, dtype=torch.float32)
    atm_area = atm_mesh.area_cell.to(device=dev, dtype=torch.float32)
    ocn_wet_area = torch.where(ocn_wet, ocn_area, torch.zeros_like(ocn_area))

    atm_wet_area_sum = torch.zeros(n_atm, device=dev, dtype=torch.float32)
    atm_wet_area_sum.scatter_add_(0, ocn_to_atm, ocn_wet_area)
    has_wet_children = atm_wet_area_sum > 0.0

    # Nearest wet fine ocean cell for every coarse cell (coastal fallback & river-mouth transfer)
    wet_indices = torch.nonzero(ocn_wet, as_tuple=False).squeeze(-1)
    if wet_indices.numel() > 0:
        wet_xyz = ocn_mesh.xyz_cell.to(dev)[wet_indices]
        nearest_wet_pos = _nearest_spherical_indices(atm_mesh.xyz_cell, wet_xyz).to(dev)
        atm_to_ocn_nearest_wet = wet_indices[nearest_wet_pos]
    else:
        atm_to_ocn_nearest_wet = torch.zeros(n_atm, device=dev, dtype=torch.long)

    # Nearest coarse OCEAN cell for every fine cell: coastal wet fine ocean cells that fall
    # inside a coarse land cell inherit marine forcing (stress, evap, SW, heat increment) from
    # the nearest coarse ocean cell rather than from high-roughness forested land!
    atm_ocn_indices = torch.nonzero(atm_ocn, as_tuple=False).squeeze(-1)
    if atm_ocn_indices.numel() > 0:
        parent_is_ocn = atm_ocn[ocn_to_atm]
        if bool((ocn_wet & (~parent_is_ocn)).any()):
            atm_ocn_xyz = atm_mesh.xyz_cell.to(dev)[atm_ocn_indices]
            nearest_atm_ocn_pos = _nearest_spherical_indices(ocn_mesh.xyz_cell, atm_ocn_xyz).to(dev)
            nearest_atm_ocn = atm_ocn_indices[nearest_atm_ocn_pos]
            ocn_to_atm_ocn = torch.where(parent_is_ocn, ocn_to_atm, nearest_atm_ocn)
        else:
            ocn_to_atm_ocn = ocn_to_atm
    else:
        ocn_to_atm_ocn = ocn_to_atm

    has_orphan_all = bool((~has_wet_children).any().item())
    has_orphan_ocn = bool((atm_ocn & (~has_wet_children)).any().item())

    return OceanAtmosCoupler(
        n_atm=n_atm,
        n_ocn=n_ocn,
        atm_glevel=int(atm_mesh.glevel),
        ocn_glevel=int(ocn_mesh.glevel),
        ocn_to_atm_idx=ocn_to_atm,
        ocn_to_atm_ocn_idx=ocn_to_atm_ocn,
        atm_to_ocn_nearest_wet=atm_to_ocn_nearest_wet,
        ocn_wet_mask=ocn_wet,
        atm_ocn_mask=atm_ocn,
        ocn_area=ocn_area,
        atm_area=atm_area,
        ocn_wet_area=ocn_wet_area,
        atm_wet_area_sum=atm_wet_area_sum,
        has_wet_children=has_wet_children,
        coastal_ocn_nearest=atm_to_ocn_nearest_wet,
        has_orphan_all=has_orphan_all,
        has_orphan_ocn=has_orphan_ocn,
    )


def atm_to_ocn_intensive(
    coupler: OceanAtmosCoupler,
    field_atm: torch.Tensor,
    *,
    ocean_only_source: bool = True,
) -> torch.Tensor:
    """Gather an intensive atmospheric surface field `[N_atm]` onto the fine ocean mesh `[N_ocn]`.

    When `ocean_only_source=True` (default), fine wet coastal ocean cells whose Voronoi parent
    coarse cell is land sample the nearest coarse ocean cell instead, preventing high-roughness
    land wind stress or dry-soil increments from contaminating coastal marine cells.
    """
    idx = coupler.ocn_to_atm_ocn_idx if ocean_only_source else coupler.ocn_to_atm_idx
    return field_atm.index_select(0, idx)


def atm_to_ocn_intensive_batch(
    coupler: OceanAtmosCoupler,
    fields_atm: torch.Tensor,
    *,
    ocean_only_source: bool = True,
) -> torch.Tensor:
    """Batched gather of `[K, N_atm]` intensive atmospheric surface fields onto `[K, N_ocn]` in 1 launch."""
    idx = coupler.ocn_to_atm_ocn_idx if ocean_only_source else coupler.ocn_to_atm_idx
    return fields_atm.index_select(1, idx)


def atm_to_ocn_conservative_flux(
    coupler: OceanAtmosCoupler,
    flux_atm: torch.Tensor,
    *,
    ocean_only_source: bool = False,
) -> torch.Tensor:
    """Conservatively map a per-area flux `[N_atm]` (e.g. runoff/freshwater) onto fine wet ocean cells `[N_ocn]`.

    Guarantees exact global integral conservation:
        sum(flux_ocn * ocn_wet_area) == sum(flux_atm * src_area)
    """
    src_mask = coupler.atm_ocn_mask if ocean_only_source else torch.ones_like(coupler.atm_ocn_mask)
    src_mask_f = src_mask.to(flux_atm.dtype)
    acc_dtype = torch.float64 if flux_atm.device.type != "mps" else flux_atm.dtype
    total_mass_atm = (flux_atm.to(acc_dtype) * coupler.atm_area.to(acc_dtype) * src_mask.to(acc_dtype)).sum()

    # Scale each parent cell flux locally by atm_area / atm_wet_area_sum so partial-wet coastal
    # coarse cells preserve exact local integral over their wet ocean children without skewing
    # open-ocean cells, and route orphan coarse cells to their nearest wet ocean cell.
    p_idx = coupler.ocn_to_atm_idx
    parent_has_wet = coupler.has_wet_children.index_select(0, p_idx)
    local_scale = torch.where(
        parent_has_wet,
        coupler.atm_area.index_select(0, p_idx).to(flux_atm.dtype)
        / torch.clamp(coupler.atm_wet_area_sum.index_select(0, p_idx).to(flux_atm.dtype), min=1.0),
        torch.zeros(coupler.n_ocn, device=flux_atm.device, dtype=flux_atm.dtype),
    )
    raw_ocn = (
        (flux_atm * src_mask_f).index_select(0, p_idx)
        * local_scale
        * coupler.ocn_wet_mask.to(flux_atm.dtype)
    )
    has_orphan = coupler.has_orphan_ocn if ocean_only_source else coupler.has_orphan_all
    if has_orphan:
        orphan_mask = src_mask & (~coupler.has_wet_children)
        orphan_mass = torch.where(orphan_mask, flux_atm * coupler.atm_area, torch.zeros_like(flux_atm))
        extra_mass = torch.zeros(coupler.n_ocn, device=flux_atm.device, dtype=flux_atm.dtype)
        extra_mass.scatter_add_(0, coupler.coastal_ocn_nearest, orphan_mass)
        raw_ocn = raw_ocn + extra_mass / torch.clamp(coupler.ocn_wet_area.to(flux_atm.dtype), min=1.0) * coupler.ocn_wet_mask.to(flux_atm.dtype)

    total_mass_ocn = (raw_ocn.to(acc_dtype) * coupler.ocn_wet_area.to(acc_dtype)).sum()
    # Exact global conservation closure: multiplicative scaling for well-conditioned single-sign integrals,
    # area-weighted additive residual distribution for near-zero or mixed-sign cancelling integrals.
    nz_ocn = total_mass_ocn.abs() > 1.0e-20
    same_sign = (total_mass_atm * total_mass_ocn) > 0.0
    raw_scale = total_mass_atm / torch.where(nz_ocn, total_mass_ocn, torch.ones_like(total_mass_ocn))
    use_mult = nz_ocn & same_sign & (raw_scale >= 0.1) & (raw_scale <= 10.0)
    tot_wet_area = torch.clamp(coupler.ocn_wet_area.to(acc_dtype).sum(), min=1.0)
    add_corr = ((total_mass_atm - total_mass_ocn) / tot_wet_area).to(flux_atm.dtype) * coupler.ocn_wet_mask.to(flux_atm.dtype)
    return torch.where(use_mult, raw_ocn * raw_scale.to(flux_atm.dtype), raw_ocn + add_corr)


# AOBA Formulation Eq. (9.8)
def ocn_to_atm_mean(
    coupler: OceanAtmosCoupler,
    field_ocn: torch.Tensor,
    fallback_atm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Area-weighted conservative mean of fine wet ocean field `[N_ocn]` onto coarse host cells `[N_atm]`."""
    num = torch.zeros(coupler.n_atm, device=field_ocn.device, dtype=field_ocn.dtype)
    num.scatter_add_(0, coupler.ocn_to_atm_idx, field_ocn * coupler.ocn_wet_area.to(field_ocn.dtype))
    den = torch.clamp(coupler.atm_wet_area_sum.to(field_ocn.dtype), min=1.0)
    mean_atm = num / den
    # Coastal coarse ocean cells without wet children fall back to nearest wet fine ocean cell
    nearest_val = field_ocn.index_select(0, coupler.atm_to_ocn_nearest_wet)
    ocn_agg = torch.where(coupler.has_wet_children, mean_atm, nearest_val)
    if fallback_atm is None:
        return ocn_agg
    return torch.where(coupler.atm_ocn_mask, ocn_agg, fallback_atm)


def ocn_to_atm_mean_batch(
    coupler: OceanAtmosCoupler,
    fields_ocn: torch.Tensor,
    fallback_atm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched area-weighted conservative mean of `[K, N_ocn]` fine ocean fields onto `[K, N_atm]` in 1 launch."""
    k_dim = int(fields_ocn.shape[0])
    dtype = fields_ocn.dtype
    num = torch.zeros((k_dim, coupler.n_atm), device=fields_ocn.device, dtype=dtype)
    idx_2d = coupler.ocn_to_atm_idx.unsqueeze(0).expand(k_dim, -1)
    num.scatter_add_(1, idx_2d, fields_ocn * coupler.ocn_wet_area.to(dtype).unsqueeze(0))
    den = torch.clamp(coupler.atm_wet_area_sum.to(dtype), min=1.0).unsqueeze(0)
    mean_atm = num / den
    nearest_val = fields_ocn.index_select(1, coupler.atm_to_ocn_nearest_wet)
    ocn_agg = torch.where(coupler.has_wet_children.unsqueeze(0), mean_atm, nearest_val)
    if fallback_atm is None:
        return ocn_agg
    return torch.where(coupler.atm_ocn_mask.unsqueeze(0), ocn_agg, fallback_atm)


def apply_atm_surface_increments_to_ocn_sfc(
    coupler: OceanAtmosCoupler,
    ocn_sfc: object,
    dt_ml_atm: torch.Tensor,
    dm_ice_atm: torch.Tensor,
    dswe_ice_atm: torch.Tensor,
    *,
    t_ml_atm_ref: torch.Tensor | None = None,
    h_ml_atm: torch.Tensor | None = None,
    dt: float = 0.0,
    lambda_airsea_wm2k: float = 40.0,
) -> None:
    """Apply atmospheric surface-layer enthalpy tendencies onto fine `ocn_sfc` conservatively.

    Transfers the exact total water+ice surface enthalpy increment
    `dE_atm = c_ml_atm * dT_ml_atm - L_f0 * dm_ice_atm` rather than `(dT, dm_ice)`
    separately. Whenever a coarse atmosphere host cell straddles a fine-grid sea-ice edge
    (`T_coarse > T_f` and `m_ice_coarse > 0`), internal coarse-cell basal melting cancels
    identically in `dE_atm`, eliminating spurious open-ocean cooling and artificial ice
    ratcheting across mismatched grid resolutions while preserving fine-scale SST fronts
    and exact local enthalpy conservation `c_ml * dT - L_f0 * dm_ice == dE_tot`.
    """
    is_wet = coupler.ocn_wet_mask
    h_ocn_safe = torch.clamp(ocn_sfc.h_ocean_ml, min=1.0)
    c_ml_ocn = C.CP_SEAWATER * C.RHO_SEAWATER * h_ocn_safe
    if h_ml_atm is not None:
        c_ml_atm = C.CP_SEAWATER * C.RHO_SEAWATER * torch.clamp(h_ml_atm, min=1.0)
        de_atm = c_ml_atm * dt_ml_atm - C.L_F0 * dm_ice_atm
        de_ocn = atm_to_ocn_intensive(coupler, de_atm)
        # AOBA Formulation Eq. (9.8): Exact global enthalpy conservation across mismatched
        # coarse-atm / fine-ocn coastlines. Redistribute any coastal area-weighting residual
        # uniformly over wet fine ocean cells so global air-sea heat exchange closes identically.
        acc_dtype = torch.float64 if de_atm.device.type != "mps" else de_atm.dtype
        e_atm_sum = (
            de_atm.to(acc_dtype)
            * coupler.atm_area.to(acc_dtype)
            * coupler.atm_ocn_mask.to(acc_dtype)
        ).sum()
        e_ocn_sum = (de_ocn.to(acc_dtype) * coupler.ocn_wet_area.to(acc_dtype)).sum()
        wet_area_sum = torch.clamp(coupler.ocn_wet_area.to(acc_dtype).sum(), min=1.0)
        de_ocn = de_ocn + ((e_atm_sum - e_ocn_sum) / wet_area_sum).to(de_ocn.dtype)
    else:
        dt_ocn = atm_to_ocn_intensive(coupler, dt_ml_atm)
        dm_ocn = atm_to_ocn_intensive(coupler, dm_ice_atm)
        de_ocn = c_ml_ocn * dt_ocn - C.L_F0 * dm_ocn

    de_tot = de_ocn
    if t_ml_atm_ref is not None and dt > 0.0 and lambda_airsea_wm2k > 0.0:
        # Strictly zero-sum per-coarse-cell subgrid SST relaxation: only damp fine wet cells
        # sharing an ocean parent cell toward that parent cell's own area-weighted mean,
        # subtracting any residual parent mean so net enthalpy creation is identically zero.
        parent_is_ocn = coupler.atm_ocn_mask.index_select(0, coupler.ocn_to_atm_idx) & is_wet
        t_parent_mean = ocn_to_atm_mean(coupler, ocn_sfc.t_ocean_ml).index_select(0, coupler.ocn_to_atm_idx)
        r_fb = -torch.expm1(-(float(lambda_airsea_wm2k) * float(dt)) / c_ml_ocn)
        de_fb_raw = torch.where(
            parent_is_ocn,
            -c_ml_ocn * r_fb * (ocn_sfc.t_ocean_ml - t_parent_mean),
            torch.zeros_like(de_ocn),
        )
        de_fb_mean = ocn_to_atm_mean(coupler, de_fb_raw).index_select(0, coupler.ocn_to_atm_idx)
        de_tot = de_tot + torch.where(parent_is_ocn, de_fb_raw - de_fb_mean, torch.zeros_like(de_ocn))

    # Partition total enthalpy increment conservatively between fine-grid SST and sea ice with Kahan summation
    comp0 = (
        ocn_sfc.t_ocean_ml_comp
        if getattr(ocn_sfc, "t_ocean_ml_comp", None) is not None
        else torch.zeros_like(ocn_sfc.t_ocean_ml)
    )
    t_prov, comp_k = _kahan_add(ocn_sfc.t_ocean_ml, de_tot / c_ml_ocn, comp0)
    # Use compensated temperature departure t_eff = (t_prov - T_f) + comp_k so small float32 fluxes
    # (< 1 ULP at ~271 K) are not lost to ULP stagnation before partitioning between melt and SST.
    t_eff = (t_prov - C.T_FREEZE_OCEAN) + comp_k
    e_freeze = torch.where(is_wet, c_ml_ocn * torch.clamp(-t_eff, min=0.0), torch.zeros_like(t_prov))
    e_excess = torch.where(is_wet, c_ml_ocn * torch.clamp(t_eff, min=0.0), torch.zeros_like(t_prov))
    m_freeze = e_freeze / C.L_F0
    m_ice_old = torch.clamp(ocn_sfc.m_seaice, min=0.0)
    m_melt = torch.minimum(e_excess / C.L_F0, m_ice_old)
    m_next = torch.clamp(m_ice_old + m_freeze - m_melt, min=0.0)

    # Apply melt latent cooling with Kahan summation; only zero comp_k when pinning at freezing (freeze
    # or incomplete basal melt with remaining ice) or upper SST cap 313.15 K.
    melt_only = is_wet & (m_melt > 0.0) & (m_freeze == 0.0)
    partial_melt = melt_only & (m_next > 1.0e-12)
    t_melt, comp_melt = _kahan_add(t_prov, -(C.L_F0 * m_melt) / c_ml_ocn, comp_k)
    pin_freeze = (m_freeze > 0.0) | partial_melt
    t_raw = torch.where(
        pin_freeze,
        torch.full_like(t_prov, C.T_FREEZE_OCEAN),
        torch.where(melt_only, t_melt, t_prov),
    )
    comp_raw = torch.where(
        pin_freeze,
        torch.zeros_like(comp_k),
        torch.where(melt_only, comp_melt, comp_k),
    )
    t_raw_eff = t_raw + comp_raw
    pin_low = is_wet & (t_raw_eff < C.T_FREEZE_OCEAN)
    pin_high = is_wet & (t_raw_eff >= 313.15)
    t_next = torch.where(pin_low, torch.full_like(t_raw, C.T_FREEZE_OCEAN), torch.where(pin_high, torch.full_like(t_raw, 313.15), torch.clamp(t_raw, min=C.T_FREEZE_OCEAN, max=313.15)))
    comp_next = torch.where(is_wet & (~pin_low) & (~pin_high), comp_raw, torch.zeros_like(comp_raw))

    # Map snow-on-sea-ice accumulation/melt conservatively onto sea-ice-covered fine cells
    # without creating spurious snow or melt ratchets over ice-free or snow-free cells.
    p_idx = coupler.ocn_to_atm_idx
    ocn_wet_a = coupler.ocn_wet_area.to(dswe_ice_atm.dtype)
    has_ice_fine = is_wet & (m_next > 1.0e-6)
    ice_area_parent = torch.zeros(coupler.n_atm, device=dswe_ice_atm.device, dtype=dswe_ice_atm.dtype)
    ice_area_parent.scatter_add_(0, p_idx, torch.where(has_ice_fine, ocn_wet_a, torch.zeros_like(ocn_wet_a)))
    swe_old = torch.clamp(ocn_sfc.swe_seaice, min=0.0)
    swe_mass_parent = torch.zeros(coupler.n_atm, device=dswe_ice_atm.device, dtype=dswe_ice_atm.dtype)
    swe_mass_parent.scatter_add_(0, p_idx, torch.where(is_wet, swe_old * ocn_wet_a, torch.zeros_like(ocn_wet_a)))

    src_mask_f = coupler.atm_ocn_mask.to(dswe_ice_atm.dtype)
    atm_area_f = coupler.atm_area.to(dswe_ice_atm.dtype)
    dswe_pos_mass = torch.clamp(dswe_ice_atm, min=0.0) * atm_area_f * src_mask_f
    dswe_neg_mass = torch.clamp(dswe_ice_atm, max=0.0) * atm_area_f * src_mask_f

    ice_sum_c = ice_area_parent.index_select(0, p_idx)
    swe_sum_c = swe_mass_parent.index_select(0, p_idx)
    dswe_pos_ocn = torch.where(
        has_ice_fine & (ice_sum_c > 1.0),
        dswe_pos_mass.index_select(0, p_idx) / torch.clamp(ice_sum_c, min=1.0),
        torch.zeros_like(swe_old),
    )
    dswe_neg_ocn = torch.where(
        is_wet & (swe_sum_c > 1.0e-12),
        dswe_neg_mass.index_select(0, p_idx) * (swe_old / torch.clamp(swe_sum_c, min=1.0e-12)),
        torch.zeros_like(swe_old),
    )
    swe_next = torch.where(
        has_ice_fine,
        torch.clamp(swe_old + dswe_pos_ocn + dswe_neg_ocn, min=0.0),
        torch.zeros_like(swe_old),
    )

    ocn_sfc.t_ocean_ml = torch.where(is_wet, t_next, ocn_sfc.t_ocean_ml)
    if hasattr(ocn_sfc, "t_ocean_ml_comp"):
        ocn_sfc.t_ocean_ml_comp = comp_next
    ocn_sfc.m_seaice = torch.where(is_wet, m_next, ocn_sfc.m_seaice)
    ocn_sfc.swe_seaice = torch.where(is_wet, swe_next, ocn_sfc.swe_seaice)
