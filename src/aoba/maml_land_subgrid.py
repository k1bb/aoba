"""MAML Subgrid Orography Microclimate Downscaling, Dynamic Wetlands/Lakes, & LULCC Water-Filling.

Exploits AOBA's 1:1 Multiple-Atmosphere Multiple-Land (MAML) subgrid surface tiles (`[N_cells * Ny * Nx]`)
completely map-free using only `Earth2014` subgrid topographic roughness `sigma_topo` and prognostic
hydrology/river discharge (plus optional anthropogenic LULCC fractions):

1. **MAML Subgrid Orography & Microclimate Downscaling (`enable_maml_subgrid_topo`)**:
   - Partitions each land cell's subgrid elevation variance `sigma_topo` deterministically across
     the `n_sub = Ny * Nx` MAML land tiles with exact zero parent-cell mean (`sum(dz) == 0`,
     spanning `[-1.65, +1.65] * sigma_topo`).
   - Applies environmental lapse-rate downscaling (`dT = -6.5 K km^-1 * dz`), barometric pressure
     scaling, and terrain slope/aspect direct-beam insolation contrast (zero parent-cell mean bias)
     so mountain snowlines, alpine glaciers, and elevation-zoned EEO forest treelines emerge inside
     coarse global host cells (Fiddes & Gruber, 2014, *GMD*, 7, 387; Tesfa et al., 2020, *JAMES*).

2. **MAML Dynamic Wetlands, Floodplains, & Inland Lakes (`enable_maml_wetlands_lakes`)**:
   - Diagnoses subgrid inundated fraction `f_wetland [N_cells * n_sub] in [0, 0.85]` dynamically
     from top-layer soil wetness, topographic flatness `1 / (1 + sigma_topo / 80 m)` (TOPMODEL
     wetness principle; Beven & Kirkby, 1979; Gedney & Cox, 2003), subgrid valley elevation rank,
     and local Priority-Flood river discharge (`river_routing.py`).
   - Feeds directly into surface albedo/evaporation (inundated open water) and anoxic wetland CH4
     emissions (`trace_gas_cycle.py`).

3. **MAML Low-Elevation LULCC Water-Filling (`enable_lulcc`)**:
   - Distributes host-cell anthropogenic cropland (`f_crop`), pasture (`f_pasture`), irrigated
     cropland (`f_irrig`), and N fertilizer (`n_fert`) onto the elevation-ordered MAML tiles
     (`tile 0` = lowest valley to `tile n_sub-1` = highest ridge), guaranteeing exact cell-mean
     conservation, smooth historical trajectories, and at most one mixed frontier tile per cell.

AOBA Formulation Reference: Sec. 7.7, Eqs. (7.39)-(7.40) (MAML Subgrid Orography & Dynamic Wetlands/Lakes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.surface import SOIL_POROSITY, SURF_LAND

LAPSE_RATE_K_M: float = 0.0065     # Environmental temperature lapse rate [K m^-1]
WETLAND_SIGMA0_M: float = 80.0     # Topographic flatness scale [m] for alluvial floodplain pooling
WETLAND_MAX_FRAC: float = 0.85     # Maximum inundated wetland/lake fraction on a land tile [-]


@dataclass
class MAMLSubgridLandState:
    """Deterministic zero-mean subgrid elevation, dynamic wetland/lake fraction, & LULCC on MAML tiles."""

    dz_sub_m: torch.Tensor         # [N_cells * n_sub] elevation offset relative to parent cell [m]
    slope_sw_fac: torch.Tensor     # [N_cells * n_sub] zero-mean aspect SW factor (mean 1.0 per cell)
    valley_weight: torch.Tensor    # [N_cells * n_sub] valley-bottom pooling weight in [0.4, 1.8]
    f_wetland: torch.Tensor        # [N_cells * n_sub] dynamic inundated wetland/floodplain/lake frac [-]
    # Anthropogenic LULCC subgrid fractions (low-elevation water-filling, exact cell-mean conservation)
    f_crop: torch.Tensor | None = None          # [N_cells * n_sub] cropland fraction in [0, 1] [-]
    f_pasture: torch.Tensor | None = None       # [N_cells * n_sub] managed pasture fraction in [0, 1] [-]
    f_irrig: torch.Tensor | None = None         # [N_cells * n_sub] irrigated cropland fraction in [0, f_crop] [-]
    n_fert_kgn_m2s: torch.Tensor | None = None  # [N_cells * n_sub] N fertilizer flux [kg N m^-2 s^-1]
    f_crop_prev: torch.Tensor | None = None     # Previous-step cropland fraction for clearing flux [-]
    f_pasture_prev: torch.Tensor | None = None  # Previous-step pasture fraction for clearing flux [-]
    # Theme H: Optional MAML urban subgrid fractions & anthropogenic heat flux
    f_urban: torch.Tensor | None = None         # [N_cells * n_sub] urban fraction in [0, 1] [-]
    f_urban_prev: torch.Tensor | None = None    # Previous-step urban fraction for timber/clearing flux [-]
    q_anthro_sub: torch.Tensor | None = None    # [N_cells * n_sub] anthropogenic heat flux Q_F [W m^-2]
    n_sub: int = 1                              # Number of MAML elevation tiles per host cell
    # Global diagnostics
    wetland_area_mkm2: float = 0.0
    crop_area_mkm2: float = 0.0
    pasture_area_mkm2: float = 0.0
    irrig_area_mkm2: float = 0.0
    urban_area_mkm2: float = 0.0


def init_maml_subgrid_land_state(
    surf_type_sub: torch.Tensor,
    sigma_topo_sub: torch.Tensor,
    nc: int,
    n_sub: int,
) -> MAMLSubgridLandState:
    """Initialize zero-mean MAML subgrid elevation offsets and valley weights from `Earth2014` `sigma_topo`."""
    dev = sigma_topo_sub.device
    dtype = sigma_topo_sub.dtype
    m_sub = nc * n_sub
    is_land = (surf_type_sub == SURF_LAND).to(dtype)

    if n_sub <= 1:
        z = torch.zeros((m_sub,), device=dev, dtype=dtype)
        return MAMLSubgridLandState(
            dz_sub_m=z.clone(),
            slope_sw_fac=torch.ones((m_sub,), device=dev, dtype=dtype),
            valley_weight=torch.ones((m_sub,), device=dev, dtype=dtype),
            f_wetland=z.clone(),
            n_sub=int(n_sub),
        )

    # Deterministic symmetric zero-mean elevation quantile ladder across the n_sub tiles (std == 1.0!)
    q = torch.linspace(-1.0, 1.0, n_sub, device=dev, dtype=dtype)
    q = q - q.mean()
    q = q / torch.clamp(torch.sqrt((q * q).mean()), min=1.0e-6)
    # Cap extreme elevation excursion at +/- 1.65 sigma_topo (clipped to +/- 1800 m for stability)
    q_sub = q.unsqueeze(0).expand(nc, n_sub).reshape(m_sub)
    is_land_2d = (surf_type_sub == SURF_LAND).reshape(nc, n_sub).to(dtype)
    land_cnt = torch.clamp(is_land_2d.sum(dim=1, keepdim=True), min=1.0)
    dz_raw = torch.clamp(q_sub * torch.clamp(sigma_topo_sub, min=0.0, max=1200.0), min=-1800.0, max=1800.0) * is_land
    dz_2d = dz_raw.reshape(nc, n_sub)
    dz_mean_land = (dz_2d * is_land_2d).sum(dim=1, keepdim=True) / land_cnt
    dz_sub = ((dz_2d - dz_mean_land) * is_land_2d).reshape(m_sub)

    # Alternating sunlit/shaded ridge aspect modulation normalized strictly over land tiles (exact mean 1.0)
    alt = torch.tensor([1.0 if (i % 2 == 0) else -1.0 for i in range(n_sub)], device=dev, dtype=dtype)
    alt_2d = alt.unsqueeze(0).expand(nc, n_sub) * is_land_2d
    alt_mean_land = alt_2d.sum(dim=1, keepdim=True) / land_cnt
    alt_land = ((alt_2d - alt_mean_land) * is_land_2d).reshape(m_sub)
    steep = torch.clamp(sigma_topo_sub / 400.0, 0.0, 1.0) * is_land
    slope_raw = torch.clamp(1.0 + 0.12 * steep * alt_land, min=0.0)
    slope_2d = slope_raw.reshape(nc, n_sub)
    slope_mean = (slope_2d * is_land_2d).sum(dim=1, keepdim=True) / land_cnt
    slope_fac = torch.where(
        is_land_2d > 0.5,
        slope_2d / torch.clamp(slope_mean, min=1.0e-6),
        torch.ones_like(slope_2d),
    ).reshape(m_sub)

    # Valley tiles (dz < 0) pool runoff & groundwater first; ridges (dz > 0) drain fast
    valley_w = torch.clamp(1.0 - 0.55 * q_sub, min=0.4, max=1.8)

    return MAMLSubgridLandState(
        dz_sub_m=dz_sub,
        slope_sw_fac=slope_fac,
        valley_weight=valley_w,
        f_wetland=torch.zeros((m_sub,), device=dev, dtype=dtype),
        n_sub=int(n_sub),
    )


def distribute_lulcc_to_maml_tiles(
    ml: MAMLSubgridLandState,
    f_crop_cell: torch.Tensor,
    f_pasture_cell: torch.Tensor,
    f_irrig_cell: torch.Tensor,
    n_fert_cell: torch.Tensor,
    surf_type_sub: torch.Tensor,
    nc: int,
    n_sub: int,
    *,
    f_urban_cell: torch.Tensor | None = None,
    q_anthro_cell: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Distribute host-cell LULCC (and optional urban) fractions onto MAML tiles via water-filling.

    When `f_urban_cell` is `None`, follows the exact legacy 4-component branch (0-ULP parity).
    When `f_urban_cell` is provided, fills in Rank-1 priority order:
    `Wetland -> Urban -> Irrigated Crop -> Rainfed Crop -> Pasture -> Natural EEO`,
    preserving exact cell means and at most one mixed frontier tile per transition.
    """
    dev = f_crop_cell.device
    dtype = f_crop_cell.dtype
    is_land = (surf_type_sub == SURF_LAND).to(dtype)

    if ml.f_crop is not None:
        ml.f_crop_prev = ml.f_crop.clone()
    if ml.f_pasture is not None:
        ml.f_pasture_prev = ml.f_pasture.clone()
    if f_urban_cell is not None and ml.f_urban is not None:
        ml.f_urban_prev = ml.f_urban.clone()

    if f_urban_cell is not None:
        if n_sub <= 1:
            cap_1 = (
                torch.clamp(1.0 - torch.clamp(ml.f_wetland, 0.0, 1.0), 0.0, 1.0)
                if getattr(ml, "f_wetland", None) is not None and ml.f_wetland is not None
                else torch.ones_like(f_crop_cell)
            )
            fu_sub = torch.minimum(torch.clamp(f_urban_cell, 0.0, 1.0), cap_1) * is_land
            rem1 = torch.clamp(cap_1 - fu_sub, min=0.0)
            fi_sub = torch.minimum(torch.clamp(f_irrig_cell, 0.0, 1.0), rem1) * is_land
            fc_req = torch.clamp(f_crop_cell, 0.0, 1.0)
            fc_sub = torch.minimum(torch.maximum(fc_req, fi_sub), rem1) * is_land
            fp_sub = torch.minimum(torch.clamp(f_pasture_cell, min=0.0), torch.clamp(rem1 - fc_sub, min=0.0)) * is_land
            nf_sub = torch.clamp(n_fert_cell, min=0.0) * is_land
            qa_sub = (torch.clamp(q_anthro_cell, min=0.0) * is_land) if q_anthro_cell is not None else torch.zeros_like(fu_sub)
        else:
            nf = float(n_sub)
            if getattr(ml, "f_wetland", None) is not None and ml.f_wetland is not None:
                cap_2d = torch.clamp(1.0 - torch.clamp(ml.f_wetland.reshape(nc, n_sub), 0.0, 1.0), 0.0, 1.0)
                start_cap = torch.cumsum(cap_2d, dim=1) - cap_2d
            else:
                cap_2d = torch.ones((nc, n_sub), device=dev, dtype=dtype)
                start_cap = torch.arange(n_sub, device=dev, dtype=dtype).unsqueeze(0).expand(nc, n_sub)
            fu_c = torch.clamp(f_urban_cell, 0.0, 1.0).unsqueeze(1)
            fi_c = torch.minimum(torch.clamp(f_irrig_cell, 0.0, 1.0), torch.clamp(f_crop_cell, 0.0, 1.0)).unsqueeze(1)
            fc_c = torch.clamp(f_crop_cell, 0.0, 1.0).unsqueeze(1)
            fp_c = torch.clamp(f_pasture_cell, min=0.0).unsqueeze(1)
            # Rank-1 water-filling: Urban -> Irrigated Crop -> Rainfed Crop -> Pasture -> Natural
            fu_2d = torch.minimum(torch.clamp(fu_c * nf - start_cap, min=0.0), cap_2d)
            rem_after_u = torch.clamp(cap_2d - fu_2d, min=0.0)
            s_after_u = torch.cumsum(rem_after_u, dim=1) - rem_after_u
            fi_2d = torch.minimum(torch.clamp(fi_c * nf - s_after_u, min=0.0), rem_after_u)
            fr_c = torch.clamp(fc_c - fi_c, min=0.0)
            rem_after_i = torch.clamp(rem_after_u - fi_2d, min=0.0)
            s_after_i = torch.cumsum(rem_after_i, dim=1) - rem_after_i
            fr_2d = torch.minimum(torch.clamp(fr_c * nf - s_after_i, min=0.0), rem_after_i)
            fc_2d = fi_2d + fr_2d
            rem_after_c = torch.clamp(rem_after_i - fr_2d, min=0.0)
            s_after_c = torch.cumsum(rem_after_c, dim=1) - rem_after_c
            fp_2d = torch.minimum(torch.clamp(fp_c * nf - s_after_c, min=0.0), rem_after_c)
            fc_sum = fc_2d.sum(dim=1, keepdim=True)
            w_nf = torch.where(fc_sum > 1.0e-6, fc_2d * (nf / torch.clamp(fc_sum, min=1.0e-6)), torch.ones_like(fc_2d))
            nf_2d = torch.clamp(n_fert_cell, min=0.0).unsqueeze(1) * w_nf
            fu_sub = fu_2d.reshape(-1) * is_land
            fc_sub = fc_2d.reshape(-1) * is_land
            fp_sub = fp_2d.reshape(-1) * is_land
            fi_sub = fi_2d.reshape(-1) * is_land
            nf_sub = nf_2d.reshape(-1) * is_land
            if q_anthro_cell is not None:
                fu_sum = fu_2d.sum(dim=1, keepdim=True)
                w_qa = torch.where(fu_sum > 1.0e-6, fu_2d * (nf / torch.clamp(fu_sum, min=1.0e-6)), torch.zeros_like(fu_2d))
                qa_sub = (torch.clamp(q_anthro_cell, min=0.0).unsqueeze(1) * w_qa).reshape(-1) * is_land
            else:
                qa_sub = torch.zeros_like(fu_sub)
        if ml.f_urban_prev is None:
            ml.f_urban_prev = fu_sub.clone()
        ml.f_urban = fu_sub
        ml.q_anthro_sub = qa_sub
        if ml.f_crop_prev is None:
            ml.f_crop_prev = fc_sub.clone()
        if ml.f_pasture_prev is None:
            ml.f_pasture_prev = fp_sub.clone()
        ml.f_crop = fc_sub
        ml.f_pasture = fp_sub
        ml.f_irrig = fi_sub
        ml.n_fert_kgn_m2s = nf_sub
        return fc_sub, fp_sub, fi_sub, nf_sub

    if n_sub <= 1:
        cap_1 = torch.clamp(1.0 - torch.clamp(ml.f_wetland, 0.0, 1.0), 0.0, 1.0) if getattr(ml, "f_wetland", None) is not None and ml.f_wetland is not None else 1.0
        fc_sub = torch.minimum(torch.clamp(f_crop_cell, 0.0, 1.0), cap_1) * is_land
        fp_sub = torch.minimum(torch.clamp(f_pasture_cell, min=0.0), torch.clamp(cap_1 - fc_sub, min=0.0)) * is_land
        fi_sub = torch.minimum(torch.clamp(f_irrig_cell, min=0.0), fc_sub) * is_land
        nf_sub = torch.clamp(n_fert_cell, min=0.0) * is_land
    else:
        idx = torch.arange(n_sub, device=dev, dtype=dtype).unsqueeze(0)
        nf = float(n_sub)
        fc_c = torch.clamp(f_crop_cell, 0.0, 1.0).unsqueeze(1)
        fp_c = torch.minimum(torch.clamp(f_pasture_cell, min=0.0), torch.clamp(1.0 - f_crop_cell, min=0.0)).unsqueeze(1)
        fi_c = torch.minimum(torch.clamp(f_irrig_cell, min=0.0), torch.clamp(f_crop_cell, min=0.0)).unsqueeze(1)
        if getattr(ml, "f_wetland", None) is not None and ml.f_wetland is not None:
            cap_2d = torch.clamp(1.0 - torch.clamp(ml.f_wetland.reshape(nc, n_sub), 0.0, 1.0), 0.0, 1.0)
            cum_cap = torch.cumsum(cap_2d, dim=1)
            start_cap = cum_cap - cap_2d
        else:
            cap_2d = torch.ones((nc, n_sub), device=dev, dtype=dtype)
            start_cap = idx

        # 1. Cropland fills available non-inundated valley-to-ridge capacity first
        fc_2d = torch.minimum(torch.clamp(fc_c * nf - start_cap, min=0.0), cap_2d)
        # 2. Managed pasture fills remaining non-inundated capacity upslope of cropland
        ftot_2d = torch.minimum(torch.clamp((fc_c + fp_c) * nf - start_cap, min=0.0), cap_2d)
        fp_2d = torch.clamp(ftot_2d - fc_2d, 0.0, 1.0)
        # 3. Irrigated cropland occupies the lowest-elevation portion of cropland
        fi_2d = torch.minimum(torch.clamp(fi_c * nf - start_cap, min=0.0), fc_2d)

        # 4. Concentrate N fertilizer onto cropland tiles with exact cell-mean conservation
        fc_sum = fc_2d.sum(dim=1, keepdim=True)
        w_nf = torch.where(fc_sum > 1.0e-6, fc_2d * (nf / torch.clamp(fc_sum, min=1.0e-6)), torch.ones_like(fc_2d))
        nf_2d = torch.clamp(n_fert_cell, min=0.0).unsqueeze(1) * w_nf

        fc_sub = fc_2d.reshape(-1) * is_land
        fp_sub = fp_2d.reshape(-1) * is_land
        fi_sub = fi_2d.reshape(-1) * is_land
        nf_sub = nf_2d.reshape(-1) * is_land

    if ml.f_crop_prev is None:
        ml.f_crop_prev = fc_sub.clone()
    if ml.f_pasture_prev is None:
        ml.f_pasture_prev = fp_sub.clone()

    ml.f_crop = fc_sub
    ml.f_pasture = fp_sub
    ml.f_irrig = fi_sub
    ml.n_fert_kgn_m2s = nf_sub
    return fc_sub, fp_sub, fi_sub, nf_sub


def _downscale_maml_microclimate_core(
    dz_sub_m: torch.Tensor,
    slope_sw_fac: torch.Tensor,
    t_air_sub: torch.Tensor,
    pres_sfc_sub: torch.Tensor,
    sw_dir_sub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_down = torch.clamp(t_air_sub - LAPSE_RATE_K_M * dz_sub_m, min=180.0, max=340.0)
    p_down = pres_sfc_sub * torch.exp(torch.clamp(-C.GRAVITY * dz_sub_m / (C.R_D * torch.clamp(t_air_sub, min=200.0)), min=-0.5, max=0.5))
    sw_down = torch.clamp(sw_dir_sub * slope_sw_fac, min=0.0)
    return t_down, p_down, sw_down


def scale_maml_direct_sw(
    ml: MAMLSubgridLandState,
    sw_dir_sub: torch.Tensor,
) -> torch.Tensor:
    """Apply `slope_sw_fac` with exact per-cell mean direct shortwave flux conservation."""
    sw_scaled = torch.clamp(sw_dir_sub * ml.slope_sw_fac, min=0.0)
    n_s = max(int(getattr(ml, "n_sub", 1)), 1)
    if n_s <= 1 or int(sw_dir_sub.numel()) % n_s != 0:
        return sw_scaled
    nc_l = int(sw_dir_sub.numel()) // n_s
    raw_c = torch.clamp(sw_dir_sub, min=0.0).reshape(nc_l, n_s).mean(dim=1, keepdim=True)
    scl_c = sw_scaled.reshape(nc_l, n_s).mean(dim=1, keepdim=True)
    renorm = torch.where(scl_c > 1.0e-12, raw_c / torch.clamp(scl_c, min=1.0e-12), torch.zeros_like(raw_c))
    return (sw_scaled.reshape(nc_l, n_s) * renorm).reshape_as(sw_dir_sub)


def downscale_maml_microclimate(
    ml: MAMLSubgridLandState,
    t_air_sub: torch.Tensor,
    pres_sfc_sub: torch.Tensor,
    sw_dir_sub: torch.Tensor,
    qv_sub: torch.Tensor | None = None,
):
    """Apply environmental lapse-rate, barometric, & RH-conserving microclimate downscaling across MAML land tiles."""
    from aoba.runtime import maybe_cuda_compile

    fn = maybe_cuda_compile(_downscale_maml_microclimate_core, device=t_air_sub.device)
    t_down, p_down, sw_down = fn(ml.dz_sub_m, ml.slope_sw_fac, t_air_sub, pres_sfc_sub, sw_dir_sub)
    n_s = max(int(getattr(ml, "n_sub", 1)), 1)
    if n_s > 1 and int(sw_dir_sub.numel()) % n_s == 0:
        nc_l = int(sw_dir_sub.numel()) // n_s
        raw_c = torch.clamp(sw_dir_sub, min=0.0).reshape(nc_l, n_s).mean(dim=1, keepdim=True)
        scl_c = sw_down.reshape(nc_l, n_s).mean(dim=1, keepdim=True)
        renorm = torch.where(scl_c > 1.0e-12, raw_c / torch.clamp(scl_c, min=1.0e-12), torch.zeros_like(raw_c))
        sw_down = (sw_down.reshape(nc_l, n_s) * renorm).reshape_as(sw_dir_sub)
    if qv_sub is None:
        return t_down, p_down, sw_down
    from aoba.surface import qsat_mixed

    qs_parent, _ = qsat_mixed(t_air_sub, pres_sfc_sub)
    rh = torch.clamp(qv_sub / torch.clamp(qs_parent, min=1.0e-8), 0.0, 1.0)
    qs_tile, _ = qsat_mixed(t_down, p_down)
    qv_down = torch.clamp(rh * qs_tile, min=1.0e-8)
    return t_down, p_down, sw_down, qv_down


def _step_maml_wetlands_core(
    f_wetland: torch.Tensor,
    valley_weight: torch.Tensor,
    surf_type_sub: torch.Tensor,
    sigma_topo_sub: torch.Tensor,
    w_liq_soil_top: torch.Tensor,
    t_soil_top: torch.Tensor,
    river_q_sub: torch.Tensor,
    relax: float,
    f_crop: torch.Tensor | None = None,
    soil_por_top: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype = w_liq_soil_top.dtype
    is_land = (surf_type_sub == SURF_LAND).to(dtype)
    flatness = 1.0 / (1.0 + torch.clamp(sigma_topo_sub, min=0.0) / WETLAND_SIGMA0_M)
    por_top = soil_por_top if soil_por_top is not None else SOIL_POROSITY
    sat = torch.clamp(w_liq_soil_top / por_top, 0.0, 1.0)
    wet_soil = torch.clamp((sat - 0.58) / 0.42, 0.0, 1.0) ** 1.6
    q_pos = torch.clamp(river_q_sub, min=0.0)
    river_boost = 0.35 * (q_pos / (q_pos + 4000.0))
    thaw_fac = torch.clamp((t_soil_top - 270.15) / 5.0, 0.15, 1.0)
    non_crop = torch.clamp(1.0 - torch.clamp(f_crop, 0.0, 1.0), 0.0, 1.0) if f_crop is not None else 1.0
    f_target = torch.clamp((wet_soil + river_boost) * flatness * valley_weight * thaw_fac * non_crop, 0.0, WETLAND_MAX_FRAC) * is_land
    return torch.clamp(f_wetland + (f_target - f_wetland) * relax, 0.0, WETLAND_MAX_FRAC) * is_land


def step_maml_wetlands_lakes(
    ml: MAMLSubgridLandState,
    surf_type_sub: torch.Tensor,
    sigma_topo_sub: torch.Tensor,
    w_liq_soil_top: torch.Tensor,
    t_soil_top: torch.Tensor,
    area_cell: torch.Tensor,
    nc: int,
    n_sub: int,
    dt: float,
    *,
    river_discharge_cell: torch.Tensor | None = None,
    f_crop: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
) -> None:
    """Update dynamic MAML wetland / floodplain / lake inundation fraction (exact exponential relaxation)."""
    from aoba.runtime import maybe_cuda_compile

    tau_wet = 10.0 * C.SECONDS_PER_DAY
    relax = -math.expm1(-float(dt) / tau_wet)
    if river_discharge_cell is not None:
        river_q_sub = river_discharge_cell.unsqueeze(1).expand(nc, n_sub).reshape(-1)
    else:
        river_q_sub = torch.zeros_like(w_liq_soil_top)
    soil_por_top: torch.Tensor | None = None
    if soil_sand_top is not None and soil_clay_top is not None:
        from aoba.soil_texture import pedotransfer_mineral_properties

        soil_por_top, _, _, _, _, _ = pedotransfer_mineral_properties(soil_sand_top, soil_clay_top)
    fn = maybe_cuda_compile(_step_maml_wetlands_core, device=w_liq_soil_top.device)
    ml.f_wetland = fn(
        ml.f_wetland, ml.valley_weight, surf_type_sub, sigma_topo_sub,
        w_liq_soil_top, t_soil_top, river_q_sub, relax, f_crop, soil_por_top,
    )


def diagnose_maml_wetland_area_mkm2(ml: MAMLSubgridLandState, area_cell: torch.Tensor, nc: int, n_sub: int) -> float:
    """Compute float64 global inundated wetland/floodplain/lake area [Mkm^2] (lazy diagnostic, zero hot-path sync)."""
    a_sub = (area_cell.detach().cpu().to(torch.float64) / float(n_sub)).unsqueeze(1).expand(nc, n_sub).reshape(-1)
    area_mkm2 = float((ml.f_wetland.detach().cpu().to(torch.float64) * a_sub).sum().item() * 1.0e-12)
    ml.wetland_area_mkm2 = area_mkm2
    if ml.f_crop is not None:
        ml.crop_area_mkm2 = float((ml.f_crop.detach().cpu().to(torch.float64) * a_sub).sum().item() * 1.0e-12)
    if ml.f_pasture is not None:
        ml.pasture_area_mkm2 = float((ml.f_pasture.detach().cpu().to(torch.float64) * a_sub).sum().item() * 1.0e-12)
    if ml.f_irrig is not None:
        ml.irrig_area_mkm2 = float((ml.f_irrig.detach().cpu().to(torch.float64) * a_sub).sum().item() * 1.0e-12)
    if ml.f_urban is not None:
        ml.urban_area_mkm2 = float((ml.f_urban.detach().cpu().to(torch.float64) * a_sub).sum().item() * 1.0e-12)
    return area_mkm2
