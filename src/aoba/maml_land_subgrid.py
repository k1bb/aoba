"""MAML Subgrid Orography Microclimate Downscaling & Dynamic Wetlands/Floodplains/Lakes.

Exploits AOBA's 1:1 Multiple-Atmosphere Multiple-Land (MAML) subgrid surface tiles (`[N_cells * Ny * Nx]`)
completely map-free using only `Earth2014` subgrid topographic roughness `sigma_topo` and prognostic
hydrology/river discharge:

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
    """Deterministic zero-mean subgrid elevation & dynamic wetland/lake fraction on MAML tiles."""

    dz_sub_m: torch.Tensor         # [N_cells * n_sub] elevation offset relative to parent cell [m]
    slope_sw_fac: torch.Tensor     # [N_cells * n_sub] zero-mean aspect SW factor (mean 1.0 per cell)
    valley_weight: torch.Tensor    # [N_cells * n_sub] valley-bottom pooling weight in [0.4, 1.8]
    f_wetland: torch.Tensor        # [N_cells * n_sub] dynamic inundated wetland/floodplain/lake frac [-]
    # Global diagnostics
    wetland_area_mkm2: float = 0.0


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
    )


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
) -> torch.Tensor:
    dtype = w_liq_soil_top.dtype
    is_land = (surf_type_sub == SURF_LAND).to(dtype)
    flatness = 1.0 / (1.0 + torch.clamp(sigma_topo_sub, min=0.0) / WETLAND_SIGMA0_M)
    sat = torch.clamp(w_liq_soil_top / SOIL_POROSITY, 0.0, 1.0)
    wet_soil = torch.clamp((sat - 0.58) / 0.42, 0.0, 1.0) ** 1.6
    q_pos = torch.clamp(river_q_sub, min=0.0)
    river_boost = 0.35 * (q_pos / (q_pos + 4000.0))
    thaw_fac = torch.clamp((t_soil_top - 270.15) / 5.0, 0.15, 1.0)
    f_target = torch.clamp((wet_soil + river_boost) * flatness * valley_weight * thaw_fac, 0.0, WETLAND_MAX_FRAC) * is_land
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
) -> None:
    """Update dynamic MAML wetland / floodplain / lake inundation fraction (exact exponential relaxation)."""
    from aoba.runtime import maybe_cuda_compile

    tau_wet = 10.0 * C.SECONDS_PER_DAY
    relax = -math.expm1(-float(dt) / tau_wet)
    if river_discharge_cell is not None:
        river_q_sub = river_discharge_cell.unsqueeze(1).expand(nc, n_sub).reshape(-1)
    else:
        river_q_sub = torch.zeros_like(w_liq_soil_top)
    fn = maybe_cuda_compile(_step_maml_wetlands_core, device=w_liq_soil_top.device)
    ml.f_wetland = fn(
        ml.f_wetland, ml.valley_weight, surf_type_sub, sigma_topo_sub,
        w_liq_soil_top, t_soil_top, river_q_sub, relax,
    )


def diagnose_maml_wetland_area_mkm2(ml: MAMLSubgridLandState, area_cell: torch.Tensor, nc: int, n_sub: int) -> float:
    """Compute float64 global inundated wetland/floodplain/lake area [Mkm^2] (lazy diagnostic, zero hot-path sync)."""
    a_sub = (area_cell.detach().cpu().to(torch.float64) / float(n_sub)).unsqueeze(1).expand(nc, n_sub).reshape(-1)
    area_mkm2 = float((ml.f_wetland.detach().cpu().to(torch.float64) * a_sub).sum().item() * 1.0e-12)
    ml.wetland_area_mkm2 = area_mkm2
    return area_mkm2
