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
import math
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import C_H_ICE_OCN, SURF_OCEAN, _kahan_add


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
    atm_nb_idx: torch.Tensor | None = None      # [N_atm, K_nb] coarse neighbor cell indices for gradient reconstruction
    atm_grad_w: torch.Tensor | None = None      # [N_atm, K_nb, 3] least-squares gradient weights on coarse mesh
    ocn_offset_xyz: torch.Tensor | None = None  # [N_ocn, 3] tangent displacement (x_ocn - x_atm_parent) on unit sphere
    ocn_wet_mask_f: torch.Tensor | None = None        # [N_ocn] float32 wet mask
    atm_ocn_mask_f: torch.Tensor | None = None        # [N_atm] float32 coarse ocean mask
    local_area_scale: torch.Tensor | None = None      # [N_ocn] float32 (A_atm[p]/A_ocn_wet[p]) * ocn_wet
    atm_wet_inv_area: torch.Tensor | None = None      # [N_atm] float32 1 / max(atm_wet_area_sum, 1.0)
    tot_ocn_wet_area: float = 1.0                     # scalar total wet ocean area [m^2]
    orphan_idx_all: torch.Tensor | None = None        # [M_all] int64 coarse cells lacking wet children
    orphan_dst_all: torch.Tensor | None = None        # [M_all] int64 nearest fine wet ocean targets
    orphan_area_ratio_all: torch.Tensor | None = None # [M_all] float32 A_atm[orphan] / A_ocn[dst]
    orphan_idx_ocn: torch.Tensor | None = None        # [M_ocn] int64 coarse ocean cells lacking wet children
    orphan_dst_ocn: torch.Tensor | None = None        # [M_ocn] int64 nearest fine wet ocean targets
    orphan_area_ratio_ocn: torch.Tensor | None = None # [M_ocn] float32 A_atm[orphan] / A_ocn[dst]
    act_nb_all: torch.Tensor | None = None            # [N_atm, K_nb] bool active stencil mask (all parents)
    act_nb_ocn: torch.Tensor | None = None            # [N_atm, K_nb] bool active stencil mask (ocean parents)
    valid_child_all: torch.Tensor | None = None       # [N_ocn] bool valid child mask (all parents)
    valid_child_ocn: torch.Tensor | None = None       # [N_ocn] bool valid child mask (ocean parents)
    parent_ocn_and_wet: torch.Tensor | None = None    # [N_ocn] bool (atm_ocn[parent] & ocn_wet)
    atm_device: torch.device | None = None            # Atmosphere host mesh device (may differ from coupler device)
    _atm_ocn_mask_on_atm: torch.Tensor | None = None  # Cached copy of atm_ocn_mask on atm_device for cross-GPU reads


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

    # Precompute least-squares tangential gradient stencil on coarse atm_mesh and child displacements
    atm_xyz = atm_mesh.xyz_cell.to(device=dev, dtype=torch.float32)
    ocn_xyz = ocn_mesh.xyz_cell.to(device=dev, dtype=torch.float32)
    eoc = atm_mesh.edges_on_cell.to(dev)
    c0_a = atm_mesh.cells_on_edge[:, 0].to(dev)
    c1_a = atm_mesh.cells_on_edge[:, 1].to(dev)
    active_a = (atm_mesh.edge_sign_on_cell.to(dev) != 0.0)
    self_idx = torch.arange(n_atm, device=dev).unsqueeze(1).expand_as(eoc)
    nb_c0 = c0_a[eoc]
    nb_c1 = c1_a[eoc]
    nb_raw = torch.where(nb_c0 == self_idx, nb_c1, nb_c0)
    atm_nb_idx = torch.where(active_a, nb_raw, self_idx)

    # Local tangential neighbor vectors dx_k = (x_nb - x_i) - ((x_nb - x_i) . n_i) n_i
    d_nb = atm_xyz[atm_nb_idx] - atm_xyz.unsqueeze(1)  # [N_atm, K, 3]
    dot_n = (d_nb * atm_xyz.unsqueeze(1)).sum(dim=-1, keepdim=True)
    dx_tan = (d_nb - dot_n * atm_xyz.unsqueeze(1)) * active_a.to(torch.float32).unsqueeze(-1)
    # Solve damped normal equations (J^T J + reg I) in tangent space (add normal rank-1 n n^T for invertibility).
    # Compute one-time geometric weights on CPU float64 to avoid Apple Silicon MPS linalg NotImplementedError.
    dx_tan64 = dx_tan.detach().cpu().to(torch.float64)
    atm_xyz64 = atm_xyz.detach().cpu().to(torch.float64)
    jtj64 = torch.einsum("nki,nkj->nij", dx_tan64, dx_tan64) + torch.einsum("ni,nj->nij", atm_xyz64, atm_xyz64)
    reg64 = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 1.0e-8
    atm_grad_w = torch.linalg.solve(jtj64 + reg64, dx_tan64.transpose(1, 2)).transpose(1, 2).to(device=dev, dtype=torch.float32).contiguous()

    p_xyz = atm_xyz[ocn_to_atm]
    d_child = ocn_xyz - p_xyz
    ocn_offset_xyz = d_child - (d_child * p_xyz).sum(dim=-1, keepdim=True) * p_xyz

    ocn_wet_f = ocn_wet.to(torch.float32)
    atm_ocn_f = atm_ocn.to(torch.float32)
    atm_wet_inv_area = 1.0 / torch.clamp(atm_wet_area_sum, min=1.0)
    has_wet_child = has_wet_children.index_select(0, ocn_to_atm)
    local_area_scale = torch.where(
        has_wet_child & ocn_wet,
        atm_area.index_select(0, ocn_to_atm) * atm_wet_inv_area.index_select(0, ocn_to_atm),
        torch.zeros_like(ocn_area),
    )
    ocn_wet_inv_area = 1.0 / torch.clamp(ocn_wet_area, min=1.0)
    tot_ocn_wet_area = max(float(ocn_wet_area.detach().cpu().to(torch.float64).sum().item()), 1.0)

    def _orphan_pack(mask_atm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o_idx = torch.nonzero(mask_atm, as_tuple=False).reshape(-1)
        if o_idx.numel() == 0:
            z_i = torch.empty((0,), device=dev, dtype=torch.long)
            z_f = torch.empty((0,), device=dev, dtype=torch.float32)
            return z_i, z_i, z_f
        o_dst = atm_to_ocn_nearest_wet.index_select(0, o_idx)
        o_rat = atm_area.index_select(0, o_idx) * ocn_wet_inv_area.index_select(0, o_dst) * ocn_wet_f.index_select(0, o_dst)
        return o_idx, o_dst, o_rat

    orphan_idx_all, orphan_dst_all, orphan_area_ratio_all = _orphan_pack(~has_wet_children)
    orphan_idx_ocn, orphan_dst_ocn, orphan_area_ratio_ocn = _orphan_pack(atm_ocn & (~has_wet_children))

    par_all = has_wet_children
    par_ocn = atm_ocn & has_wet_children
    act_nb_all = par_all[atm_nb_idx] & par_all.unsqueeze(1)
    act_nb_ocn = par_ocn[atm_nb_idx] & par_ocn.unsqueeze(1)
    valid_child_all = ocn_wet & par_all.index_select(0, ocn_to_atm)
    valid_child_ocn = ocn_wet & par_ocn.index_select(0, ocn_to_atm)
    parent_ocn_and_wet = atm_ocn.index_select(0, ocn_to_atm) & ocn_wet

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
        atm_nb_idx=atm_nb_idx,
        atm_grad_w=atm_grad_w,
        ocn_offset_xyz=ocn_offset_xyz,
        ocn_wet_mask_f=ocn_wet_f,
        atm_ocn_mask_f=atm_ocn_f,
        local_area_scale=local_area_scale,
        atm_wet_inv_area=atm_wet_inv_area,
        tot_ocn_wet_area=tot_ocn_wet_area,
        orphan_idx_all=orphan_idx_all,
        orphan_dst_all=orphan_dst_all,
        orphan_area_ratio_all=orphan_area_ratio_all,
        orphan_idx_ocn=orphan_idx_ocn,
        orphan_dst_ocn=orphan_dst_ocn,
        orphan_area_ratio_ocn=orphan_area_ratio_ocn,
        act_nb_all=act_nb_all,
        act_nb_ocn=act_nb_ocn,
        valid_child_all=valid_child_all,
        valid_child_ocn=valid_child_ocn,
        parent_ocn_and_wet=parent_ocn_and_wet,
        atm_device=atm_mesh.area_cell.device,
        _atm_ocn_mask_on_atm=atm_mesh.surf_type == SURF_OCEAN,
    )


def _limited_linear_child_delta_batch(
    coupler: OceanAtmosCoupler,
    f_src: torch.Tensor,
    *,
    ocean_only_source: bool,
    non_negative: bool = False,
) -> torch.Tensor:
    """Batched zero-mean monotonic linear-gradient sub-cell correction `[K, N_atm] -> [K, N_ocn]`."""
    k_dim = int(f_src.shape[0])
    dtype = f_src.dtype
    dev = f_src.device
    if coupler.atm_nb_idx is None or coupler.atm_grad_w is None or coupler.ocn_offset_xyz is None:
        return torch.zeros((k_dim, coupler.n_ocn), device=dev, dtype=dtype)

    if ocean_only_source:
        act_nb = coupler.act_nb_ocn
        valid_child = coupler.valid_child_ocn
        if act_nb is None or valid_child is None:
            parent_active = coupler.atm_ocn_mask & coupler.has_wet_children
            act_nb = parent_active[coupler.atm_nb_idx] & parent_active.unsqueeze(1)
            valid_child = coupler.ocn_wet_mask & parent_active[coupler.ocn_to_atm_idx]
    else:
        act_nb = coupler.act_nb_all
        valid_child = coupler.valid_child_all
        if act_nb is None or valid_child is None:
            parent_active = coupler.has_wet_children
            act_nb = parent_active[coupler.atm_nb_idx] & parent_active.unsqueeze(1)
            valid_child = coupler.ocn_wet_mask & parent_active[coupler.ocn_to_atm_idx]

    f_nb = f_src[:, coupler.atm_nb_idx]  # [K, N_atm, K_nb]
    f_c = f_src.unsqueeze(2)
    f_nb_eff = torch.where(act_nb.unsqueeze(0), f_nb, f_c.expand_as(f_nb))
    grad_atm = torch.einsum("nkd,bnk->bnd", coupler.atm_grad_w.to(dtype), f_nb_eff - f_c)

    p_idx = coupler.ocn_to_atm_idx
    df_raw = (grad_atm[:, p_idx, :] * coupler.ocn_offset_xyz.to(dtype).unsqueeze(0)).sum(dim=-1)
    f_min = torch.minimum(f_src, f_nb_eff.min(dim=2).values)[:, p_idx]
    f_max = torch.maximum(f_src, f_nb_eff.max(dim=2).values)[:, p_idx]
    f_p = f_src[:, p_idx]
    df_lim = torch.where(
        df_raw >= 0.0,
        torch.minimum(df_raw, torch.clamp(f_max - f_p, min=0.0)),
        torch.maximum(df_raw, torch.clamp(f_min - f_p, max=0.0)),
    )
    zero_ocn = torch.zeros((1, 1), device=dev, dtype=dtype)
    valid_2d = valid_child.unsqueeze(0)
    df_lim = torch.where(valid_2d, df_lim, zero_ocn)

    p_idx_2d = p_idx.unsqueeze(0).expand(k_dim, -1)
    sum_df = torch.zeros((k_dim, coupler.n_atm), device=dev, dtype=dtype)
    sum_df.scatter_add_(1, p_idx_2d, df_lim * coupler.ocn_wet_area.to(dtype).unsqueeze(0))
    inv_wet = (
        coupler.atm_wet_inv_area.to(dtype)
        if coupler.atm_wet_inv_area is not None
        else 1.0 / torch.clamp(coupler.atm_wet_area_sum.to(dtype), min=1.0)
    )
    mean_df = sum_df * inv_wet.unsqueeze(0)
    delta_c = torch.where(valid_2d, df_lim - mean_df[:, p_idx], zero_ocn)
    if non_negative:
        f_pos = torch.clamp(f_p, min=0.0)
        req_scale = torch.where(
            valid_2d & (delta_c < -1.0e-30),
            torch.clamp(f_pos / torch.clamp(-delta_c, min=1.0e-30), 0.0, 1.0),
            torch.ones((1, 1), device=dev, dtype=dtype).expand_as(delta_c),
        )
        alpha_p = torch.ones((k_dim, coupler.n_atm), device=dev, dtype=dtype)
        alpha_p.scatter_reduce_(1, p_idx_2d, req_scale, reduce="amin", include_self=True)
        delta_c = alpha_p[:, p_idx] * delta_c
    return delta_c


def _to_device(t: torch.Tensor, dst_dev: torch.device) -> torch.Tensor:
    """Transfer tensor to `dst_dev`, using non-blocking DMA only between CUDA devices."""
    if t.device == dst_dev:
        return t
    return t.to(device=dst_dev, non_blocking=(t.device.type == "cuda" and dst_dev.type == "cuda"))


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
    c_dev = coupler.ocn_to_atm_idx.device
    src = _to_device(field_atm, c_dev)
    idx = coupler.ocn_to_atm_ocn_idx if ocean_only_source else coupler.ocn_to_atm_idx
    return src.index_select(0, idx)


def atm_to_ocn_intensive_batch(
    coupler: OceanAtmosCoupler,
    fields_atm: torch.Tensor,
    *,
    ocean_only_source: bool = True,
    linear_recon: bool = False,
) -> torch.Tensor:
    """Batched gather of `[K, N_atm]` intensive atmospheric surface fields onto `[K, N_ocn]` in 1 launch."""
    c_dev = coupler.ocn_to_atm_idx.device
    src = _to_device(fields_atm, c_dev)
    idx = coupler.ocn_to_atm_ocn_idx if ocean_only_source else coupler.ocn_to_atm_idx
    out = src.index_select(1, idx)
    if linear_recon:
        out = out + _limited_linear_child_delta_batch(
            coupler, src, ocean_only_source=ocean_only_source, non_negative=False
        )
    return out


def atm_to_ocn_conservative_flux_batch(
    coupler: OceanAtmosCoupler,
    fluxes_atm: torch.Tensor,
    *,
    ocean_only_source: bool = False,
    non_negative: bool = False,
) -> torch.Tensor:
    """Batched conservative flux transfer `[K, N_atm] -> [K, N_ocn]` using cached coupler weights."""
    dtype = fluxes_atm.dtype
    dev = coupler.ocn_to_atm_idx.device
    fluxes_atm = _to_device(fluxes_atm, dev)
    k_dim = int(fluxes_atm.shape[0])
    p_idx = coupler.ocn_to_atm_idx

    wet_f = coupler.ocn_wet_mask_f.to(dtype) if coupler.ocn_wet_mask_f is not None else coupler.ocn_wet_mask.to(dtype)
    if coupler.local_area_scale is not None:
        local_scale = coupler.local_area_scale.to(dtype)
    else:
        inv_wet = 1.0 / torch.clamp(coupler.atm_wet_area_sum.to(dtype), min=1.0)
        local_scale = torch.where(
            coupler.has_wet_children.index_select(0, p_idx) & coupler.ocn_wet_mask,
            coupler.atm_area.index_select(0, p_idx).to(dtype) * inv_wet.index_select(0, p_idx),
            torch.zeros(coupler.n_ocn, device=dev, dtype=dtype),
        )

    if ocean_only_source:
        src_mask_f = coupler.atm_ocn_mask_f.to(dtype) if coupler.atm_ocn_mask_f is not None else coupler.atm_ocn_mask.to(dtype)
        f_src = fluxes_atm * src_mask_f.unsqueeze(0)
    else:
        src_mask_f = None
        f_src = fluxes_atm

    df_lin = _limited_linear_child_delta_batch(
        coupler, f_src, ocean_only_source=ocean_only_source, non_negative=non_negative,
    )
    raw_ocn = (f_src.index_select(1, p_idx) + df_lin) * local_scale.unsqueeze(0)
    if non_negative:
        raw_ocn = torch.clamp(raw_ocn, min=0.0)

    has_orphan = coupler.has_orphan_ocn if ocean_only_source else coupler.has_orphan_all
    if has_orphan:
        o_idx = coupler.orphan_idx_ocn if ocean_only_source else coupler.orphan_idx_all
        o_dst = coupler.orphan_dst_ocn if ocean_only_source else coupler.orphan_dst_all
        o_rat = coupler.orphan_area_ratio_ocn if ocean_only_source else coupler.orphan_area_ratio_all
        if o_idx is not None and o_dst is not None and o_rat is not None:
            if o_idx.numel() > 0:
                raw_ocn.index_add_(1, o_dst, fluxes_atm.index_select(1, o_idx) * o_rat.to(dtype).unsqueeze(0))
        else:
            src_m = coupler.atm_ocn_mask if ocean_only_source else torch.ones_like(coupler.atm_ocn_mask)
            orphan_mask = src_m & (~coupler.has_wet_children)
            orphan_mass = torch.where(orphan_mask.unsqueeze(0), fluxes_atm * coupler.atm_area.to(dtype).unsqueeze(0), torch.zeros_like(fluxes_atm))
            extra_mass = torch.zeros((k_dim, coupler.n_ocn), device=dev, dtype=dtype)
            extra_mass.scatter_add_(1, coupler.coastal_ocn_nearest.unsqueeze(0).expand(k_dim, -1), orphan_mass)
            raw_ocn = raw_ocn + extra_mass / torch.clamp(coupler.ocn_wet_area.to(dtype).unsqueeze(0), min=1.0) * wet_f.unsqueeze(0)

    acc_dtype = torch.float64 if dev.type != "mps" else dtype
    atm_area_acc = coupler.atm_area.to(acc_dtype)
    if src_mask_f is not None:
        atm_area_acc = atm_area_acc * src_mask_f.to(acc_dtype)
    ocn_wet_area_acc = coupler.ocn_wet_area.to(acc_dtype)
    total_mass_atm = (fluxes_atm.to(acc_dtype) * atm_area_acc.unsqueeze(0)).sum(dim=1, keepdim=True)
    raw_acc = raw_ocn.to(acc_dtype)
    total_mass_ocn = (raw_acc * ocn_wet_area_acc.unsqueeze(0)).sum(dim=1, keepdim=True)
    res_mass = total_mass_atm - total_mass_ocn
    raw_abs = raw_acc.abs()
    abs_sum = (raw_abs * ocn_wet_area_acc.unsqueeze(0)).sum(dim=1, keepdim=True)
    tot_wet_area = coupler.tot_ocn_wet_area
    local_corr = torch.where(
        abs_sum > 1.0e-20,
        res_mass * (raw_abs / torch.clamp(abs_sum, min=1.0e-20)),
        (res_mass / tot_wet_area).expand_as(raw_acc),
    )
    out_ocn = raw_ocn + local_corr.to(dtype) * wet_f.unsqueeze(0)
    return torch.clamp(out_ocn, min=0.0) if non_negative else out_ocn


def atm_to_ocn_conservative_flux(
    coupler: OceanAtmosCoupler,
    flux_atm: torch.Tensor,
    *,
    ocean_only_source: bool = False,
    non_negative: bool = False,
) -> torch.Tensor:
    """Conservatively map a per-area flux `[N_atm]` (e.g. runoff/freshwater) onto fine wet ocean cells `[N_ocn]`.

    Uses monotonic piecewise-linear gradient reconstruction with local coastal closure so global
    and per-basin integrals close identically (`sum(flux_ocn * ocn_wet_area) == sum(flux_atm * src_area)`).
    """
    return atm_to_ocn_conservative_flux_batch(
        coupler,
        flux_atm.unsqueeze(0),
        ocean_only_source=ocean_only_source,
        non_negative=non_negative,
    ).squeeze(0)


def _atm_ocn_mask_for_device(coupler: OceanAtmosCoupler, dst_dev: torch.device) -> torch.Tensor:
    """Return `coupler.atm_ocn_mask` resident on `dst_dev` without repeated cross-device copies."""
    if dst_dev == coupler.atm_ocn_mask.device:
        return coupler.atm_ocn_mask
    cached = getattr(coupler, "_atm_ocn_mask_on_atm", None)
    if cached is not None and cached.device == dst_dev:
        return cached
    moved = _to_device(coupler.atm_ocn_mask, dst_dev)
    if coupler.atm_device == dst_dev:
        coupler._atm_ocn_mask_on_atm = moved
    return moved


# AOBA Formulation Eq. (9.8)
def ocn_to_atm_mean(
    coupler: OceanAtmosCoupler,
    field_ocn: torch.Tensor,
    fallback_atm: torch.Tensor | None = None,
    *,
    out_device: torch.device | None = None,
) -> torch.Tensor:
    """Area-weighted conservative mean of fine wet ocean field `[N_ocn]` onto coarse host cells `[N_atm]`."""
    c_dev = coupler.ocn_to_atm_idx.device
    f_ocn = _to_device(field_ocn, c_dev)
    num = torch.zeros(coupler.n_atm, device=c_dev, dtype=f_ocn.dtype)
    num.scatter_add_(0, coupler.ocn_to_atm_idx, f_ocn * coupler.ocn_wet_area.to(f_ocn.dtype))
    den = torch.clamp(coupler.atm_wet_area_sum.to(f_ocn.dtype), min=1.0)
    mean_atm = num / den
    # Coastal coarse ocean cells without wet children fall back to nearest wet fine ocean cell
    nearest_val = f_ocn.index_select(0, coupler.atm_to_ocn_nearest_wet)
    ocn_agg = torch.where(coupler.has_wet_children, mean_atm, nearest_val)
    dst_dev = (
        out_device
        if out_device is not None
        else (fallback_atm.device if fallback_atm is not None else (coupler.atm_device if coupler.atm_device is not None else c_dev))
    )
    ocn_agg = _to_device(ocn_agg, dst_dev)
    if fallback_atm is None:
        return ocn_agg
    fb = _to_device(fallback_atm, dst_dev)
    return torch.where(_atm_ocn_mask_for_device(coupler, dst_dev), ocn_agg, fb)


def ocn_to_atm_mean_batch(
    coupler: OceanAtmosCoupler,
    fields_ocn: torch.Tensor,
    fallback_atm: torch.Tensor | None = None,
    *,
    out_device: torch.device | None = None,
) -> torch.Tensor:
    """Batched area-weighted conservative mean of `[K, N_ocn]` fine ocean fields onto `[K, N_atm]` in 1 launch."""
    c_dev = coupler.ocn_to_atm_idx.device
    f_ocn = _to_device(fields_ocn, c_dev)
    k_dim = int(f_ocn.shape[0])
    dtype = f_ocn.dtype
    num = torch.zeros((k_dim, coupler.n_atm), device=c_dev, dtype=dtype)
    idx_2d = coupler.ocn_to_atm_idx.unsqueeze(0).expand(k_dim, -1)
    num.scatter_add_(1, idx_2d, f_ocn * coupler.ocn_wet_area.to(dtype).unsqueeze(0))
    den = torch.clamp(coupler.atm_wet_area_sum.to(dtype), min=1.0).unsqueeze(0)
    mean_atm = num / den
    nearest_val = f_ocn.index_select(1, coupler.atm_to_ocn_nearest_wet)
    ocn_agg = torch.where(coupler.has_wet_children.unsqueeze(0), mean_atm, nearest_val)
    dst_dev = (
        out_device
        if out_device is not None
        else (fallback_atm.device if fallback_atm is not None else (coupler.atm_device if coupler.atm_device is not None else c_dev))
    )
    ocn_agg = _to_device(ocn_agg, dst_dev)
    if fallback_atm is None:
        return ocn_agg
    fb = _to_device(fallback_atm, dst_dev)
    return torch.where(_atm_ocn_mask_for_device(coupler, dst_dev).unsqueeze(0), ocn_agg, fb)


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
    lambda_airsea_wm2k: float = 15.0,
    tau_mag_atm: torch.Tensor | None = None,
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
    c_dev = coupler.ocn_to_atm_idx.device
    dt_ml_atm = _to_device(dt_ml_atm, c_dev)
    dm_ice_atm = _to_device(dm_ice_atm, c_dev)
    dswe_ice_atm = _to_device(dswe_ice_atm, c_dev)
    if t_ml_atm_ref is not None:
        t_ml_atm_ref = _to_device(t_ml_atm_ref, c_dev)
    if h_ml_atm is not None:
        h_ml_atm = _to_device(h_ml_atm, c_dev)

    is_wet = coupler.ocn_wet_mask
    h_ocn_safe = torch.clamp(ocn_sfc.h_ocean_ml, min=1.0)
    c_ml_ocn = C.CP_SEAWATER * C.RHO_SEAWATER * h_ocn_safe
    m_ice_old = torch.clamp(ocn_sfc.m_seaice, min=0.0)
    p_idx = coupler.ocn_to_atm_idx
    ocn_wet_a = coupler.ocn_wet_area.to(t_next_dtype := dt_ml_atm.dtype)
    src_mask_f = coupler.atm_ocn_mask.to(t_next_dtype)
    atm_area_f = coupler.atm_area.to(t_next_dtype)
    if h_ml_atm is not None:
        c_ml_atm = C.CP_SEAWATER * C.RHO_SEAWATER * torch.clamp(h_ml_atm, min=1.0)
        de_tot_atm = c_ml_atm * dt_ml_atm - C.L_F0 * dm_ice_atm
        has_ice_old = is_wet & (m_ice_old > 1.0e-6)
        ice_area_old_p = torch.zeros(coupler.n_atm, device=c_dev, dtype=t_next_dtype)
        ice_area_old_p.scatter_add_(0, p_idx, torch.where(has_ice_old, ocn_wet_a, torch.zeros_like(ocn_wet_a)))
        ocn_area_old_p = torch.zeros(coupler.n_atm, device=c_dev, dtype=t_next_dtype)
        ocn_area_old_p.scatter_add_(0, p_idx, torch.where(is_wet, ocn_wet_a, torch.zeros_like(ocn_wet_a)))
        f_ice_p = torch.clamp(ice_area_old_p / torch.clamp(ocn_area_old_p, min=1.0), 0.0, 1.0)
        e_top_atm = torch.minimum(
            f_ice_p * torch.clamp(de_tot_atm, min=0.0),
            C.L_F0 * torch.clamp(-dm_ice_atm, min=0.0),
        )
        ice_mass_old_p = torch.zeros(coupler.n_atm, device=c_dev, dtype=t_next_dtype)
        ice_mass_old_p.scatter_add_(0, p_idx, torch.where(has_ice_old, m_ice_old * ocn_wet_a, torch.zeros_like(ocn_wet_a)))
        ice_mass_sum_c = ice_mass_old_p.index_select(0, p_idx)
        e_top_mass_p = e_top_atm * atm_area_f * src_mask_f
        e_top_fine = torch.where(
            has_ice_old & (ice_mass_sum_c > 1.0e-6),
            e_top_mass_p.index_select(0, p_idx) * (m_ice_old / torch.clamp(ice_mass_sum_c, min=1.0e-6)),
            torch.zeros_like(m_ice_old),
        )
        m_top_melt = torch.where(
            has_ice_old,
            torch.minimum(e_top_fine / C.L_F0, m_ice_old),
            torch.zeros_like(m_ice_old),
        )
        m_after_atm = torch.where(is_wet, m_ice_old - m_top_melt, m_ice_old)
        e_top_used_p = torch.zeros(coupler.n_atm, device=c_dev, dtype=t_next_dtype)
        e_top_used_p.scatter_add_(0, p_idx, C.L_F0 * m_top_melt * ocn_wet_a)
        de_rem_atm = de_tot_atm - e_top_used_p / torch.clamp(atm_area_f, min=1.0)
        de_tot = atm_to_ocn_conservative_flux(
            coupler, de_rem_atm, ocean_only_source=True
        )
    else:
        has_ice_old = is_wet & (m_ice_old > 1.0e-6)
        f_ice_fine_old = has_ice_old.to(t_next_dtype)
        de_tot_i = (
            c_ml_ocn * atm_to_ocn_intensive(coupler, dt_ml_atm)
            - C.L_F0 * atm_to_ocn_intensive(coupler, dm_ice_atm)
        )
        e_top_i = torch.minimum(
            f_ice_fine_old * torch.clamp(de_tot_i, min=0.0),
            C.L_F0 * torch.clamp(-atm_to_ocn_intensive(coupler, dm_ice_atm), min=0.0),
        )
        m_top_melt = torch.where(has_ice_old, torch.minimum(e_top_i / C.L_F0, m_ice_old), torch.zeros_like(m_ice_old))
        m_after_atm = torch.where(is_wet, m_ice_old - m_top_melt, m_ice_old)
        de_tot = de_tot_i - C.L_F0 * m_top_melt

    de_tot = torch.where(is_wet, de_tot, torch.zeros_like(de_tot))
    if t_ml_atm_ref is not None and dt > 0.0 and lambda_airsea_wm2k > 0.0:
        # Strictly zero-sum per-coarse-cell subgrid SST relaxation: only damp fine wet cells
        # sharing an ocean parent cell toward that parent cell's own area-weighted mean,
        # subtracting any residual parent mean so net enthalpy creation is identically zero.
        parent_is_ocn = coupler.atm_ocn_mask.index_select(0, coupler.ocn_to_atm_idx) & is_wet
        t_parent_mean = ocn_to_atm_mean(coupler, ocn_sfc.t_ocean_ml, out_device=c_dev).index_select(0, coupler.ocn_to_atm_idx)
        r_fb = -torch.expm1(-(float(lambda_airsea_wm2k) * float(dt)) / c_ml_ocn)
        de_fb_raw = torch.where(
            parent_is_ocn,
            -c_ml_ocn * r_fb * (ocn_sfc.t_ocean_ml - t_parent_mean),
            torch.zeros_like(de_tot),
        )
        de_fb_mean = ocn_to_atm_mean(coupler, de_fb_raw, out_device=c_dev).index_select(0, coupler.ocn_to_atm_idx)
        de_tot = de_tot + torch.where(parent_is_ocn, de_fb_raw - de_fb_mean, torch.zeros_like(de_tot))

    # Partition total enthalpy increment conservatively between fine-grid SST and sea ice with Kahan summation
    comp0 = (
        ocn_sfc.t_ocean_ml_comp
        if getattr(ocn_sfc, "t_ocean_ml_comp", None) is not None
        else torch.zeros_like(ocn_sfc.t_ocean_ml)
    )
    t_prov, comp_k = _kahan_add(ocn_sfc.t_ocean_ml, de_tot / c_ml_ocn, comp0)
    # Use compensated temperature departure t_eff = (t_prov - T_f(S)) + comp_k so small float32 fluxes
    # (< 1 ULP at ~271 K) are not lost to ULP stagnation before partitioning between melt and SST.
    s_ml_o = getattr(ocn_sfc, "s_ocean_ml", None)
    t_freeze_loc = (
        torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(s_ml_o, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
        if s_ml_o is not None
        else C.T_FREEZE_OCEAN
    )
    t_eff = (t_prov - t_freeze_loc) + comp_k
    e_freeze = torch.where(is_wet, c_ml_ocn * torch.clamp(-t_eff, min=0.0), torch.zeros_like(t_prov))
    # Rate-limit ocean-to-ice basal melt via concentration-scaled McPhee (1992) turbulent exchange
    # consistent with surface.py (C_H_ICE_OCN = 0.00068).
    f_prog = getattr(ocn_sfc, "f_ice_prog", None)
    f_ice_fine = (
        torch.clamp(f_prog.to(device=c_dev, dtype=t_prov.dtype), 0.0, 1.0)
        if f_prog is not None
        else torch.clamp(torch.sqrt(torch.clamp(m_after_atm, min=0.0) / 460.0), 0.0, 1.0)
    )
    s_ml_eff = (
        torch.clamp(s_ml_o.to(device=c_dev, dtype=t_prov.dtype), 0.0, 60.0)
        if s_ml_o is not None
        else torch.full_like(t_prov, 34.0)
    )
    # Polar freshwater/meltwater halocline & wave-pancake frazil nucleation (Wadhams et al., 1987; McPhee, 1992):
    # f_halo ~ 1 across Arctic & Antarctic seasonal pack (<= 34.54 psu); 0 in salty Atlantic (>= 34.82 psu).
    f_halo = torch.clamp((34.82 - s_ml_eff) / 0.28, 0.0, 1.0)
    f_strat_ocn = 0.10 + 0.90 * f_halo
    dt_safe_c = float(dt) if float(dt) > 0.0 else 720.0
    q_loss_ocn = torch.clamp(-de_tot, min=0.0) / (dt_safe_c * torch.clamp(1.0 - f_ice_fine, min=0.05))
    f_cool_ocn = torch.clamp((q_loss_ocn - 35.0) / 95.0, 0.0, 1.0)
    dt_frz_thr_ocn = (0.14 + 0.42 * f_cool_ocn + 0.22 * torch.clamp(f_ice_fine * 3.0, 0.0, 1.0)) * f_strat_ocn
    has_lead_frz_ocn = is_wet & ((1.0 - f_ice_fine) > 0.01) & (de_tot < 0.0) & (t_eff > 0.0) & (t_eff < dt_frz_thr_ocn)
    e_frazil_ocn = torch.where(
        has_lead_frz_ocn,
        torch.clamp(
            torch.minimum(
                c_ml_ocn * (dt_frz_thr_ocn - t_eff),
                -de_tot * (0.52 * f_strat_ocn) * (1.0 - f_ice_fine) * (1.0 - t_eff / dt_frz_thr_ocn),
            ),
            min=0.0,
        ),
        torch.zeros_like(t_prov),
    )
    e_freeze = e_freeze + e_frazil_ocn
    # McPhee (1992) / Steele (1992) basal shielding: protect cold polar pack (t_eff_pos < 0.65 K) while
    # ventilating unconsolidated MIZ floes drifting into warm subpolar water (t_eff_pos > 0.65 K) or salty MIZ.
    t_eff_pos = torch.clamp(t_eff, min=0.0)
    w_miz_open = torch.clamp((0.65 - f_ice_fine) / 0.45, 0.0, 1.0)
    w_warm_miz = torch.clamp((t_eff_pos - 0.65) / 0.75, 0.0, 1.0) * w_miz_open
    w_salty_miz = (1.0 - f_halo) * w_miz_open
    w_vent = torch.maximum(w_warm_miz, torch.where(de_tot < 0.0, w_salty_miz, torch.zeros_like(w_salty_miz)))
    u_star_cap = 0.0055 + 0.0220 * w_vent
    u_star_min = 0.0045 - 0.0029 * torch.clamp((f_ice_fine - 0.35) / 0.45, 0.0, 1.0)
    if tau_mag_atm is not None:
        tau_ocn = torch.clamp(atm_to_ocn_intensive(coupler, _to_device(tau_mag_atm, c_dev)), min=0.0)
        u_star_ocn = torch.minimum(
            torch.maximum((1.0 - 0.88 * f_ice_fine) * torch.sqrt(tau_ocn / C.RHO_SEAWATER), u_star_min),
            u_star_cap,
        )
    else:
        u_star_ocn = u_star_min
    if float(dt) > 0.0:
        tau_basal_s = torch.clamp(h_ocn_safe, min=5.0) / (C_H_ICE_OCN * u_star_ocn)
        f_basal = f_ice_fine * (-torch.expm1(-float(dt) / tau_basal_s))
    else:
        f_basal = f_ice_fine
    basal_shield_pack = torch.clamp((t_eff_pos - 0.30) / 0.70, 0.06, 1.0)
    basal_shield = basal_shield_pack + w_vent * (1.0 - basal_shield_pack)
    f_basal = f_basal * basal_shield
    e_excess = torch.where(is_wet, c_ml_ocn * t_eff_pos * f_basal, torch.zeros_like(t_prov))
    m_freeze = e_freeze / C.L_F0
    m_melt = torch.minimum(e_excess / C.L_F0, m_after_atm + m_freeze)
    m_next = torch.clamp(m_after_atm + m_freeze - m_melt, min=0.0)

    # Exact Kahan water+ice enthalpy closure (reduces to T_f under supercooling, preserves frazil latent heat when t_eff > 0)
    has_phase_chg = is_wet & ((m_freeze > 0.0) | (m_melt > 0.0))
    t_adj, comp_adj = _kahan_add(t_prov, (C.L_F0 * (m_freeze - m_melt)) / c_ml_ocn, comp_k)
    pin_supercool = is_wet & (t_eff < 0.0) & (m_melt == 0.0)
    t_frz_tensor = (
        t_freeze_loc
        if isinstance(t_freeze_loc, torch.Tensor)
        else torch.full_like(t_prov, float(t_freeze_loc))
    )
    t_raw = torch.where(
        pin_supercool,
        t_frz_tensor,
        torch.where(has_phase_chg, t_adj, t_prov),
    )
    comp_raw = torch.where(
        pin_supercool,
        torch.zeros_like(comp_k),
        torch.where(has_phase_chg, comp_adj, comp_k),
    )
    t_raw_eff = t_raw + comp_raw
    pin_low = is_wet & (t_raw_eff < t_frz_tensor)
    pin_high = is_wet & (t_raw_eff >= 313.15)
    t_next = torch.where(pin_low, t_frz_tensor, torch.where(pin_high, torch.full_like(t_raw, 313.15), torch.clamp(torch.maximum(t_raw, t_frz_tensor), max=313.15)))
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


def differentiate_child_flux_by_sst(
    coupler: OceanAtmosCoupler,
    t_ocn: torch.Tensor,
    dq_dt_wm2k: float = -35.0,
) -> torch.Tensor:
    """Zero-sum subgrid SST-gradient heat-flux differentiation `[N_ocn]` [W m^-2].

    For every coarse parent atmosphere cell containing multiple wet fine ocean children
    (e.g., `AG6 -> OG7`), computes a linear radiative/turbulent damping adjustment
    `dQ_j = dq_dt_wm2k * (T_j - T_bar_p)` and subtracts the exact area-weighted parent
    mean so `sum_{j in V_p} A_wet_j * dQ_j == 0` identically to machine precision.
    Warm anomalies lose extra heat and cold upwelling child filaments receive reduced
    heat loss without changing the parent atmosphere's integrated heat budget.

    # AOBA Formulation Reference: Sec. 8.9, Eq. (8.20).
    """
    dtype = t_ocn.dtype
    dev = t_ocn.device
    p_idx = coupler.ocn_to_atm_idx
    a_wet = coupler.ocn_wet_area.to(device=dev, dtype=dtype)
    inv_aw = (
        coupler.atm_wet_inv_area.to(device=dev, dtype=dtype)
        if coupler.atm_wet_inv_area is not None
        else (1.0 / torch.clamp(coupler.atm_wet_area_sum.to(device=dev, dtype=dtype), min=1.0))
    )
    t_wet_sum = torch.zeros(coupler.n_atm, device=dev, dtype=dtype)
    t_wet_sum.scatter_add_(0, p_idx, t_ocn * a_wet)
    t_bar_p = t_wet_sum * inv_aw
    dt_anom = t_ocn - t_bar_p.index_select(0, p_idx)
    dq_raw = torch.clamp(float(dq_dt_wm2k) * dt_anom, min=-120.0, max=120.0) * coupler.ocn_wet_mask.to(dtype)
    # Re-center strictly per parent cell so clipped values still conserve exact parent integral
    dq_sum = torch.zeros(coupler.n_atm, device=dev, dtype=dtype)
    dq_sum.scatter_add_(0, p_idx, dq_raw * a_wet)
    dq_mean_p = dq_sum * inv_aw
    return (dq_raw - dq_mean_p.index_select(0, p_idx)) * coupler.ocn_wet_mask.to(dtype)

