"""Hardcoded Conservation-Exact GPU Socioeconomic & Demographic Core (AOBA HESM Phase 1).

Implements an O(N_cells) PyTorch tensor engine (CPU / MPS / CUDA single-source) that closes
every physical, demographic, macroeconomic, energy-transition, land-use, and carbon/nitrogen
conservation law to machine precision while keeping the physical Earth system 100% map-free:

1. Population- and terrain-weighted geodesic spherical k-means nation partitioning
   (Du, Faber, & Gunzburger, 1999) with ocean/mountain barrier penalties and fixed or
   long-period boundary updates to prevent artificial border oscillation.
2. Endogenous demographic transition (KC & Lutz, 2017) + heat/famine excess mortality +
   O(N_c + K^2) hierarchical mass-conserving gravity migration combining real wage gaps,
   human climate niche comfort (Xu et al., 2020), agglomeration economies (Krugman, 1991),
   distance decay (Jones & O'Neill, 2016), and cross-border friction (Benveniste et al., 2020).
3. Four non-retracted contemporary climate damage channels (explicitly rejecting distributed-lag
   permanent growth-rate drift extrapolation):
   (i)   EEO biosphere-coupled agricultural food supply & irrigation/fertilizer response
   (ii)  Wet-bulb temperature T_wb -> 35 C effective labor supply (Sherwood & Huber, 2010; Lenton et al., 2023)
   (iii) Contemporary TFP productivity level multiplier Omega_i(t) (Kalkuhl & Wenz, 2020;
         Burke et al., 2015 level curvature shape; Kotz et al., 2022 wet days > 1 mm & extreme rainfall)
   (iv)  River flood & coastal surge direct physical capital depreciation delta_clim(t).
4. Four-technology energy system (coal, oil_gas, renewable, clean_firm) with endogenous Wright
   experience learning curves (Way et al., 2022; Acemoglu et al., 2012), fossil reserve limits,
   and normalized asymmetric geopolitical bargaining power W_b(t) governing CBAM climate clubs
   (Nordhaus, 2015) and free-driver SAI moratorium quorums (Weitzman, 2015; Barrett, 1994;
   Keohane & Victor, 2011).
5. Hardcoded conservation projector Pi_U enforcing Simplex budgets, MAML land-area closure,
   policy rate-of-change clips, proven fossil reserve bounds, and float64 C/N mass conservation.

AOBA HESM Formulation Reference: docs/formulation_hesm_ja.md / docs/formulation_hesm.md, Eqs. (H.1)-(H.18).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Any

import numpy as np
import torch

from aoba import constants as C
from aoba.surface import SURF_LAND, SURF_OCEAN, _kahan_add

SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
KG_C_PER_MOL: float = 0.012011
ENERGY_TECHS: tuple[str, ...] = ("coal", "oil_gas", "solar_pv", "wind", "hydro", "nuclear_firm")
N_TECH: int = len(ENERGY_TECHS)
CRITICAL_MINERALS: tuple[str, ...] = ("Cu", "Li", "Ni", "Co", "REE")
N_MINERALS: int = len(CRITICAL_MINERALS)
TRADE_SECTORS: tuple[str, ...] = ("food", "fossil_fuels", "clean_ind", "crit_minerals")
N_TRADE_SECTORS: int = len(TRADE_SECTORS)

# Stoichiometric critical mineral intensity [Mt / (EJ/yr)] for new capacity (Shi et al., 2025)
# Rows: ENERGY_TECHS (coal, oil_gas, solar_pv, wind, hydro, nuclear_firm)
# Cols: CRITICAL_MINERALS (Cu, Li, Ni, Co, REE)
MINERAL_INTENSITY_MT_PER_EJYR: np.ndarray = np.array(
    [
        [0.015, 0.000, 0.002, 0.000, 0.000],  # coal
        [0.012, 0.000, 0.003, 0.000, 0.000],  # oil_gas
        [0.145, 0.022, 0.018, 0.006, 0.003],  # solar_pv (+ battery storage)
        [0.185, 0.018, 0.024, 0.005, 0.014],  # wind (+ rare-earth magnets + storage)
        [0.045, 0.000, 0.004, 0.000, 0.001],  # hydro
        [0.055, 0.000, 0.012, 0.002, 0.001],  # nuclear_firm
    ],
    dtype=np.float64,
)
# Reference global geological reserves [Mt] and equipment retirement lifetime [yr]
MINERAL_RESERVE_INIT_MT: tuple[float, ...] = (950.0, 32.0, 130.0, 11.0, 110.0)
MINERAL_ASSET_LIFETIME_YR: float = 20.0
MINERAL_RECYCLING_INIT: float = 0.22
# Micro-founded hegemonic/bloc alignment resolution constants (zero hardcoded regime labels)
BIOFUEL_YIELD_EJ_PER_M2_YR: float = 1.4e-11  # ~140 GJ ha^-1 yr^-1 reference bioenergy crop yield (Calvin et al., 2014)

# Physical & macroeconomic reference constants (1850 map-free baseline scaling)
POP_1850_GLOBAL: float = 1.26e9            # Historical ~1850 world population [persons]
GDP_1850_GLOBAL_TUSD: float = 1.05         # ~1.05 trillion 2015-USD yr^-1 global output in 1850
K_TO_Y_INIT: float = 2.6                   # Initial physical capital-to-output ratio [yr]
CROP_1850_GLOBAL_M2: float = 5.7e12        # ~5.7 Mkm^2 global 1850 cropland
PASTURE_1850_GLOBAL_M2: float = 11.3e12    # ~11.3 Mkm^2 global 1850 pasture

# Proven fossil carbon reserves [Pg C] (finite exhaustible stock constraints)
COAL_RESERVE_INIT_PGC: float = 1000.0
OILGAS_RESERVE_INIT_PGC: float = 600.0

# Fossil CO2, CH4, N2O, and aerosol stoichiometric emission intensities per EJ primary energy
# Order: (coal, oil_gas, solar_pv, wind, hydro, nuclear_firm)
CO2_INTENSITY_PGC_PER_EJ: tuple[float, ...] = (0.0255, 0.0172, 0.0002, 0.00015, 0.0001, 0.0002)
CH4_INTENSITY_TGYR_PER_EJ: tuple[float, ...] = (0.28, 0.45, 0.00, 0.00, 0.01, 0.00)
N2O_INTENSITY_TGN_PER_EJ: tuple[float, ...] = (0.0012, 0.0005, 0.00, 0.00, 0.00, 0.00)
# Base SO2 (before desulfurization), BC, OC [Tg / EJ]
SO2_INTENSITY_TG_PER_EJ: tuple[float, ...] = (0.42, 0.08, 0.00, 0.00, 0.00, 0.002)
BC_INTENSITY_TG_PER_EJ: tuple[float, ...] = (0.016, 0.007, 0.00, 0.00, 0.00, 0.0002)
OC_INTENSITY_TG_PER_EJ: tuple[float, ...] = (0.032, 0.010, 0.00, 0.00, 0.00, 0.0003)

# Wright (1936) / Way et al. (2022, Joule) experience-curve learning exponents & reference Q_0 [EJ/yr equiv cap]
# Note: flat nuclear learning exponent (0.06) reflects historical regulatory/bespoke build rigidity (Way et al., 2022).
TECH_BASE_COST_TUSD_PER_EJ: tuple[float, ...] = (0.018, 0.021, 0.052, 0.044, 0.034, 0.060)
TECH_WRIGHT_EXPONENT: tuple[float, ...] = (0.03, 0.04, 0.38, 0.24, 0.04, 0.06)
TECH_MIN_COST_FRAC: tuple[float, ...] = (0.75, 0.75, 0.12, 0.22, 0.75, 0.55)
TECH_Q_CUM_INIT: tuple[float, ...] = (6.0, 2.0, 0.15, 0.35, 1.2, 0.2)
ENERGY_W0_DEFAULT: tuple[float, ...] = (0.55, 0.22, 0.01, 0.04, 0.18, 0.00)
PV_AREA_M2_PER_EJ_YR: float = 1.86e9       # Utility-scale solar park footprint (~17 W_avg/m^2 packing density) [m^2 / (EJ/yr)]

# Quorum, technology-maturity & hegemonic bargaining parameters (Nordhaus, 2015; Weitzman, 2015; Keohane & Victor, 2011)
CLUB_QUORUM_WEIGHT: float = 0.55
SAI_MORATORIUM_QUORUM: float = 0.55
SAI_TECH_GDP_PC_MIN_USD: float = 5000.0    # Per-capita GDP threshold for stratospheric aerosol deployment capability
NUCLEAR_TECH_GDP_PC_MIN_USD: float = 2500.0  # Industrial/scientific maturity threshold for fission power deployment
CBAM_TARIFF_GDP_FRIC: float = 0.035        # Max non-member trade friction loss (~3.5% GDP when quorum=1)
HEGEMON_PENALTY_SHIELD: float = 0.65       # Defection penalty reduction factor beta_heg for large W_b

# Daily policy bounds & max annual rate-of-change clips (Pi_U feasible set U)
POLICY_CLIPS: dict[str, tuple[float, float, float]] = {
    # key: (min, max, max_delta_per_year)
    "carbon_tax_usd_tco2": (0.0, 400.0, 35.0),
    "clean_subsidy_rate": (0.0, 0.60, 0.10),
    "fossil_subsidy_rate": (0.0, 0.40, 0.08),
    "desulfurization_rate": (0.0, 0.96, 0.12),
    "ag_expansion_rate": (-0.04, 0.06, 0.025),
    "irrigation_intensity": (0.0, 1.0, 0.15),
    "fertilizer_intensity": (0.0, 1.0, 0.15),
    "adaptation_invest_rate": (0.0, 0.08, 0.02),
    "climate_finance_rate": (0.0, 0.03, 0.01),
    "sai_so2_tg_yr": (0.0, 25.0, 4.0),
    "ndc_target_frac": (-0.50, 0.95, 0.25),
    # General fiscal, trade, welfare & innovation levers (FRIDA v2.1; Zheng et al., 2022; Nordhaus, 2015; Acemoglu et al., 2012)
    "income_tax_rate": (0.05, 0.50, 0.05),
    "import_tariff_rate": (0.00, 0.35, 0.05),
    "tariff_cap_pledge": (0.00, 0.35, 0.10),
    "social_transfer_rate": (0.00, 0.15, 0.025),
    "healthcare_education_rate": (0.01, 0.15, 0.02),
    "rd_innovation_rate": (0.00, 0.08, 0.015),
    "biofuel_cropland_share": (0.00, 0.60, 0.12),
    "policy_alignment_strength": (0.00, 1.00, 0.25),
    # Resource extraction, livestock, groundwater/river & bilateral trade/mineral levers (Themes A-D)
    "fishery_msy_reg_strength": (0.0, 1.0, 0.25),
    "fishery_subsidy_rate": (0.0, 0.50, 0.12),
    "high_seas_moratorium_vote": (0.0, 1.0, 1.0),
    "livestock_methane_abate_rate": (0.0, 0.85, 0.15),
    "groundwater_extract_cap": (0.10, 1.0, 0.20),
    "transboundary_water_release_share": (0.10, 1.0, 0.20),
    "food_export_ban_rate": (0.0, 0.90, 0.30),
    "mineral_recycling_invest_rate": (0.0, 0.05, 0.015),
    # Theme H: Urban planning & building policy levers
    "urban_compactness_zoning": (0.0, 1.0, 0.15),
    "urban_cool_roof_frac": (0.0, 1.0, 0.15),
    "timber_construction_mandate": (0.0, 1.0, 0.15),
}
MAX_DELTAX_ENERGY_SHARE: float = 0.12
MAX_DELTAX_BUDGET_SHARE: float = 0.06
BUDGET_BOUNDS_LO: tuple[float, float, float, float, float] = (0.40, 0.05, 0.005, 0.0, 0.0)
BUDGET_BOUNDS_HI: tuple[float, float, float, float, float] = (0.90, 0.45, 0.150, 0.08, 0.03)
BUDGET_DEFAULTS: tuple[float, float, float, float, float] = (0.735, 0.220, 0.035, 0.008, 0.002)


def _coerce_energy_weights_6(arr: Any) -> np.ndarray:
    """Convert a 4-tech or 6-tech power vector/matrix into 6-tech [coal, oil_gas, solar_pv, wind, hydro, nuclear_firm]."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        if a.size == N_TECH:
            return a.copy()
        if a.size == 4:
            r = a[2]
            return np.array([a[0], a[1], 0.20 * r, 0.35 * r, 0.45 * r, a[3]], dtype=np.float64)
        out = np.zeros((N_TECH,), dtype=np.float64)
        out[: min(a.size, N_TECH)] = a[: min(a.size, N_TECH)]
        return out
    if a.ndim == 2:
        if a.shape[1] == N_TECH:
            return a.copy()
        if a.shape[1] == 4:
            r = a[:, 2]
            return np.stack([a[:, 0], a[:, 1], 0.20 * r, 0.35 * r, 0.45 * r, a[:, 3]], axis=1)
        out = np.zeros((a.shape[0], N_TECH), dtype=np.float64)
        ncp = min(a.shape[1], N_TECH)
        out[:, :ncp] = a[:, :ncp]
        return out
    return np.array(ENERGY_W0_DEFAULT, dtype=np.float64)


def _coerce_energy_cap_6(ecap: np.ndarray) -> np.ndarray:
    """Coerce cell energy capital array [N_cells, 4|6] to [N_cells, 6]."""
    return _coerce_energy_weights_6(ecap)


def _coerce_tech_vec_6(arr: np.ndarray, defaults: tuple[float, ...]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == N_TECH:
        return a.copy()
    if a.size == 4:
        r = a[2]
        return np.array([a[0], a[1], 0.20 * r, 0.35 * r, 0.45 * r, a[3]], dtype=np.float64)
    return np.array(defaults, dtype=np.float64)


def _to_cpu64(t: torch.Tensor) -> torch.Tensor:
    """Two-stage MPS-safe conversion to CPU float64 (prevents Metal float64 crash)."""
    return t.detach().cpu().to(torch.float64)


def _clamp_finite_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return max(lo, min(hi, x))


def _project_simplex_1d_np(v: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) == total} (Duchi et al., 2008)."""
    arr = np.asarray(v, dtype=np.float64).copy()
    arr = np.where(np.isfinite(arr), arr, 0.0)
    if arr.size == 0:
        return arr
    if total <= 0.0:
        return np.zeros_like(arr)
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - total
    ind = np.arange(1, arr.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.full_like(arr, total / float(arr.size))
    rho = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho]) / float(rho + 1)
    out = np.maximum(arr - theta, 0.0)
    s = float(np.sum(out))
    if s > 0.0:
        out *= total / s
    else:
        out[:] = total / float(arr.size)
    return out


def _project_bounded_simplex_1d_np(
    v: np.ndarray,
    lo_vec: np.ndarray,
    hi_vec: np.ndarray,
    total: float = 1.0,
) -> np.ndarray:
    """Exact float64 Euclidean projection onto {w : lo <= w <= hi, sum(w) == total} via bisection."""
    arr = np.where(np.isfinite(v), np.asarray(v, dtype=np.float64), 0.5 * (lo_vec + hi_vec))
    lo = np.asarray(lo_vec, dtype=np.float64)
    hi = np.maximum(np.asarray(hi_vec, dtype=np.float64), lo)
    s_lo = float(np.sum(lo))
    s_hi = float(np.sum(hi))
    if s_lo >= total:
        return lo * (total / s_lo) if s_lo > 0.0 else lo.copy()
    if s_hi <= total:
        return hi * (total / s_hi) if s_hi > 0.0 else hi.copy()
    th_lo = float(np.min(arr - hi)) - 1.0
    th_hi = float(np.max(arr - lo)) + 1.0
    for _ in range(72):
        mid = 0.5 * (th_lo + th_hi)
        s_mid = float(np.sum(np.clip(arr - mid, lo, hi)))
        if s_mid > total:
            th_lo = mid
        else:
            th_hi = mid
    out = np.clip(arr - 0.5 * (th_lo + th_hi), lo, hi)
    # Absorb tiny float64 ULP residual strictly within available [lo, hi] slack
    res = total - float(np.sum(out))
    if abs(res) > 0.0:
        slack = (hi - out) if res > 0.0 else (out - lo)
        idx = int(np.argmax(slack))
        out[idx] = float(np.clip(out[idx] + res, lo[idx], hi[idx]))
    return out


def compute_wetbulb_stull_c(t_c: torch.Tensor, rh_pct: torch.Tensor) -> torch.Tensor:
    """Diagnose surface wet-bulb temperature T_wb [deg C] via Stull (2011) analytical formula.

    Valid vectorized approximation across all GPU/CPU backends for Sherwood & Huber (2010)
    heat-stress limits (T_wb -> 35 deg C). AOBA HESM Eq. (H.6).
    """
    tc = torch.clamp(t_c, min=-50.0, max=60.0)
    rh = torch.clamp(rh_pct, min=5.0, max=100.0)
    return (
        tc * torch.atan(0.151977 * torch.sqrt(rh + 8.313659))
        + torch.atan(tc + rh)
        - torch.atan(rh - 1.676331)
        + 0.00391838 * torch.pow(rh, 1.5) * torch.atan(0.023101 * rh)
        - 4.686035
    )


def build_geodesic_barrier_graph(mesh: Any) -> tuple[list[list[tuple[int, float]]], np.ndarray]:
    """Construct SCVT neighbor adjacency list weighted by geodesic distance + ocean/terrain barriers."""
    nc = int(mesh.n_cells)
    ce = _to_cpu64(mesh.cells_on_edge).to(torch.int64).numpy()
    dc = _to_cpu64(mesh.dc_edge).numpy()
    surf = _to_cpu64(mesh.surf_type).to(torch.int64).numpy()
    zt = _to_cpu64(mesh.z_topo).numpy()
    sig = _to_cpu64(mesh.sigma_topo).numpy()
    lat_deg = np.rad2deg(_to_cpu64(mesh.lat_cell).numpy())
    lon_deg = np.rad2deg(_to_cpu64(mesh.lon_cell).numpy())
    if np.any(~np.isfinite(lat_deg)) or np.any(~np.isfinite(lon_deg)):
        raise ValueError("Non-finite mesh coordinates")

    adj: list[list[tuple[int, float]]] = [[] for _ in range(nc)]
    alpha_ocean = 12.0
    alpha_topo = 4.0
    r_km = max(float(C.EARTH_RADIUS), 1.0) * 1.0e-3
    fallback_dc_km = r_km * math.sqrt(4.0 * math.pi / max(nc, 1))

    for e_i in range(ce.shape[0]):
        u = int(ce[e_i, 0])
        v = int(ce[e_i, 1])
        if u < 0 or v < 0 or u >= nc or v >= nc or u == v:
            continue
        d_km = max(float(dc[e_i]) * 1.0e-3, 1.0e-3) if math.isfinite(float(dc[e_i])) else fallback_dc_km
        u_land = surf[u] == SURF_LAND
        v_land = surf[v] == SURF_LAND
        ocean_pen = 0.0 if (u_land and v_land) else (0.5 * alpha_ocean if (u_land or v_land) else alpha_ocean)
        barrier_m = abs(float(zt[u]) - float(zt[v])) + 0.5 * (max(0.0, float(sig[u])) + max(0.0, float(sig[v])))
        topo_pen = alpha_topo * (barrier_m / 1000.0)
        w = d_km * (1.0 + ocean_pen + topo_pen)
        adj[u].append((v, w))
        adj[v].append((u, w))

    return adj, (surf == SURF_LAND)


def partition_scvt_nations(
    mesh: Any,
    n_nations: int,
    *,
    cell_weights: torch.Tensor | None = None,
    n_iter: int = 8,
    recluster_step: int = 0,
) -> tuple[torch.Tensor, int, torch.Tensor, np.ndarray]:
    """Partition land SCVT cells into K contiguous nations via weighted geodesic k-means.

    Uses multi-source Dijkstra Voronoi assignment on the SCVT graph with ocean-crossing and
    mountain-barrier penalties, plus weighted medoid updates (Du, Faber, & Gunzburger, 1999;
    AOBA HESM Eq. H.1). Non-land cells receive ``nation_id = -1``.
    """
    nc = int(mesh.n_cells)
    dev = mesh.area_cell.device
    k_req = max(1, min(32, int(n_nations)))

    adj, is_land_np = build_geodesic_barrier_graph(mesh)
    land_idx = np.nonzero(is_land_np)[0]
    n_land = int(land_idx.size)
    if n_land == 0:
        return (
            torch.full((nc,), -1, device=dev, dtype=torch.int64),
            0,
            torch.zeros((0, 3), device=dev, dtype=torch.float32),
            np.zeros((0, 0), dtype=np.float64),
        )

    k = min(k_req, n_land)
    area_np = _to_cpu64(mesh.area_cell).numpy()
    xyz_np = _to_cpu64(mesh.xyz_cell).numpy()
    zt_np = _to_cpu64(mesh.z_topo).numpy()
    if cell_weights is not None and int(cell_weights.numel()) == nc:
        w_cell = np.maximum(_to_cpu64(cell_weights).numpy(), 1.0e-12)
    else:
        lat_abs = np.abs(np.rad2deg(_to_cpu64(mesh.lat_cell).numpy()))
        t_clim_proxy = 27.0 - 0.55 * lat_abs - 0.0065 * np.maximum(zt_np, 0.0)
        niche = np.exp(-0.5 * ((t_clim_proxy - 13.5) / 11.0) ** 2)
        w_cell = np.maximum(area_np * (0.20 + 0.80 * niche), 1.0e-12)

    def _dijkstra_from_seeds(seed_list: list[int]) -> tuple[np.ndarray, np.ndarray]:
        dist = np.full(nc, np.inf, dtype=np.float64)
        owner = np.full(nc, -1, dtype=np.int64)
        pq: list[tuple[float, int, int]] = []
        for s_id, c_seed in enumerate(seed_list):
            ci = int(c_seed)
            dist[ci] = 0.0
            owner[ci] = s_id
            heapq.heappush(pq, (0.0, s_id, ci))
        while pq:
            d_u, o_u, u = heapq.heappop(pq)
            if d_u > dist[u] + 1.0e-12:
                continue
            for v, w_uv in adj[u]:
                nd = d_u + w_uv
                if nd < dist[v] - 1.0e-12:
                    dist[v] = nd
                    owner[v] = o_u
                    heapq.heappush(pq, (nd, o_u, v))
        return owner, dist

    # 1. Deterministic weighted farthest-point geodesic seeding
    # Pick initial seed deterministically by highest suitability on land (+ small deterministic tie-break)
    first_pos = int(np.argmax(w_cell[land_idx]))
    seeds: list[int] = [int(land_idx[(first_pos + recluster_step) % n_land])]
    while len(seeds) < k:
        _, min_d = _dijkstra_from_seeds(seeds)
        cand_d = min_d[land_idx]
        cand_score = np.where(np.isfinite(cand_d), cand_d, 1.0e12) * np.sqrt(w_cell[land_idx])
        for s_used in seeds:
            cand_score[land_idx == s_used] = -1.0
        next_c = int(land_idx[int(np.argmax(cand_score))])
        seeds.append(next_c)

    # 2. Geodesic Voronoi Lloyd / weighted-medoid refinement
    owner_all = np.full(nc, -1, dtype=np.int64)
    for _ in range(max(1, int(n_iter))):
        owner_all, _ = _dijkstra_from_seeds(seeds)
        new_seeds: list[int] = []
        used: set[int] = set()
        for b in range(k):
            members = land_idx[owner_all[land_idx] == b]
            if members.size == 0:
                rem = [int(c) for c in land_idx if int(c) not in used]
                chosen = rem[0] if rem else int(land_idx[b % n_land])
            else:
                wb = w_cell[members]
                mean_xyz = np.sum(xyz_np[members] * wb[:, None], axis=0)
                norm_m = float(np.linalg.norm(mean_xyz))
                if norm_m > 1.0e-12:
                    mean_xyz /= norm_m
                dots = np.clip(xyz_np[members] @ mean_xyz, -1.0, 1.0)
                ang = np.arccos(dots)
                # Weighted medoid nearest to population-weighted geodesic centroid
                order = np.argsort(ang)
                chosen = int(members[int(order[0])])
                if chosen in used:
                    for oi in order[1:]:
                        c_try = int(members[int(oi)])
                        if c_try not in used:
                            chosen = c_try
                            break
            new_seeds.append(chosen)
            used.add(chosen)
        if new_seeds == seeds:
            break
        seeds = new_seeds

    owner_all, _ = _dijkstra_from_seeds(seeds)
    nation_np = np.where(is_land_np, owner_all, -1).astype(np.int64)

    # Ensure every territory 0..k-1 is non-empty and spatially contiguous over land if possible
    # Fill any unassigned land cells (isolated islands if graph disconnected, though SCVT is connected)
    unassigned = land_idx[nation_np[land_idx] < 0]
    if unassigned.size > 0:
        seed_xyz = xyz_np[np.array(seeds, dtype=np.int64)]
        dots_u = xyz_np[unassigned] @ seed_xyz.T
        nation_np[unassigned] = np.argmax(dots_u, axis=1)

    # Enforce strict territory contiguity over land edges when split by narrow channels
    land_adj: list[list[int]] = [[] for _ in range(nc)]
    for u in land_idx:
        ui = int(u)
        land_adj[ui] = [v for v, _ in adj[ui] if is_land_np[v]]

    for b in range(k):
        m_b = land_idx[nation_np[land_idx] == b]
        if m_b.size <= 1:
            continue
        seed_b = seeds[b] if nation_np[seeds[b]] == b else int(m_b[0])
        vis: set[int] = {seed_b}
        q: deque[int] = deque([seed_b])
        while q:
            u = q.popleft()
            for v in land_adj[u]:
                if nation_np[v] == b and v not in vis:
                    vis.add(v)
                    q.append(v)
        # Reassign disconnected fragments (other than largest land component) if adjacent land neighbor exists
        if len(vis) < m_b.size:
            for c_frag in m_b:
                ci = int(c_frag)
                if ci in vis:
                    continue
                nbr_owners = [int(nation_np[v]) for v in land_adj[ci] if nation_np[v] >= 0 and nation_np[v] != b]
                if nbr_owners:
                    nation_np[ci] = nbr_owners[0]

    # Compute nation centroids and pairwise great-circle distance matrix [K, K] in km
    cent_xyz = np.zeros((k, 3), dtype=np.float64)
    for b in range(k):
        m_b = land_idx[nation_np[land_idx] == b]
        if m_b.size == 0:
            cent_xyz[b] = xyz_np[seeds[b]]
        else:
            wb = w_cell[m_b]
            v = np.sum(xyz_np[m_b] * wb[:, None], axis=0)
            nv = float(np.linalg.norm(v))
            cent_xyz[b] = (v / nv) if nv > 1.0e-12 else xyz_np[seeds[b]]
    r_km = max(float(C.EARTH_RADIUS), 1.0) * 1.0e-3
    dots_mat = np.clip(cent_xyz @ cent_xyz.T, -1.0, 1.0)
    dist_mat_km = r_km * np.arccos(dots_mat)
    np.fill_diagonal(dist_mat_km, 0.0)

    return (
        torch.as_tensor(nation_np, device=dev, dtype=torch.int64),
        k,
        torch.as_tensor(cent_xyz, device=dev, dtype=torch.float32),
        dist_mat_km,
    )


@dataclass
class NationalPolicyLevers:
    """Bounded annual & multi-round summit policy levers for all K nations."""

    carbon_tax_usd_tco2: np.ndarray        # [K] Carbon/energy excise tax [USD / tCO2]
    budget_weights: np.ndarray             # [K, 5] Simplex shares (cons, cap_inv, e_inv, adapt, finance) (sum == 1)
    energy_invest_weights: np.ndarray      # [K, 6] Simplex shares for ENERGY_TECHS (sum == 1)
    clean_subsidy_rate: np.ndarray         # [K] Clean power & storage subsidy fraction [0, 0.60]
    fossil_subsidy_rate: np.ndarray        # [K] Fossil subsidy rate [0, 0.40]
    desulfurization_rate: np.ndarray       # [K] SO2 flue-gas desulfurization control [0, 0.96]
    ag_expansion_rate: np.ndarray          # [K] Annual managed land expansion rate [-0.04, +0.06 yr^-1]
    irrigation_intensity: np.ndarray       # [K] Irrigated fraction of cropland [0, 1]
    fertilizer_intensity: np.ndarray       # [K] N fertilizer intensity [0, 1]
    adaptation_invest_rate: np.ndarray     # [K] Adaptation share of GDP [0, 0.08]
    ndc_target_frac: np.ndarray            # [K] Summit emissions reduction pledge [-0.5, 0.95]
    join_cbam: np.ndarray                  # [K] bool CBAM Climate Club membership
    climate_finance_rate: np.ndarray       # [K] Cross-border green finance transfer share [0, 0.03]
    sai_so2_tg_yr: np.ndarray              # [K] Desired national SAI stratospheric injection [Tg SO2 / yr]
    sai_moratorium_vote: np.ndarray        # [K] bool True = vote in favor of SAI ban/moratorium
    # Standard macroeconomic, trade, welfare, innovation & diplomatic charter levers
    income_tax_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    import_tariff_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    tariff_cap_pledge: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    social_transfer_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    healthcare_education_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    rd_innovation_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    biofuel_cropland_share: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    align_with_nation_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    policy_alignment_strength: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    # Resource extraction, livestock, groundwater/river & bilateral trade/mineral levers (Themes A-D)
    fishery_msy_reg_strength: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    fishery_subsidy_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    high_seas_moratorium_vote: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    livestock_methane_abate_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    groundwater_extract_cap: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    transboundary_water_release_share: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    food_export_ban_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    mineral_recycling_invest_rate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    # Theme H: Urban planning & building policy levers [0, 1]
    urban_compactness_zoning: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    urban_cool_roof_frac: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    timber_construction_mandate: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))


def default_national_policy_levers(k: int) -> NationalPolicyLevers:
    """Construct baseline pre-industrial / initial feasible policy levers for K nations."""
    kk = max(0, int(k))
    b0 = np.tile(np.array([list(BUDGET_DEFAULTS)], dtype=np.float64), (kk, 1)) if kk > 0 else np.zeros((0, 5), dtype=np.float64)
    w0 = np.tile(np.array([list(ENERGY_W0_DEFAULT)], dtype=np.float64), (kk, 1)) if kk > 0 else np.zeros((0, N_TECH), dtype=np.float64)
    return NationalPolicyLevers(
        carbon_tax_usd_tco2=np.zeros((kk,), dtype=np.float64),
        budget_weights=b0,
        energy_invest_weights=w0,
        clean_subsidy_rate=np.full((kk,), 0.02, dtype=np.float64),
        fossil_subsidy_rate=np.full((kk,), 0.02, dtype=np.float64),
        desulfurization_rate=np.full((kk,), 0.05, dtype=np.float64),
        ag_expansion_rate=np.full((kk,), 0.002, dtype=np.float64),
        irrigation_intensity=np.full((kk,), 0.12, dtype=np.float64),
        fertilizer_intensity=np.full((kk,), 0.05, dtype=np.float64),
        adaptation_invest_rate=np.full((kk,), BUDGET_DEFAULTS[3], dtype=np.float64),
        ndc_target_frac=np.zeros((kk,), dtype=np.float64),
        join_cbam=np.zeros((kk,), dtype=bool),
        climate_finance_rate=np.full((kk,), BUDGET_DEFAULTS[4], dtype=np.float64),
        sai_so2_tg_yr=np.zeros((kk,), dtype=np.float64),
        sai_moratorium_vote=np.ones((kk,), dtype=bool),
        income_tax_rate=np.full((kk,), 0.18, dtype=np.float64),
        import_tariff_rate=np.full((kk,), 0.05, dtype=np.float64),
        tariff_cap_pledge=np.full((kk,), 0.35, dtype=np.float64),
        social_transfer_rate=np.full((kk,), 0.03, dtype=np.float64),
        healthcare_education_rate=np.full((kk,), 0.04, dtype=np.float64),
        rd_innovation_rate=np.full((kk,), 0.015, dtype=np.float64),
        biofuel_cropland_share=np.full((kk,), 0.02, dtype=np.float64),
        align_with_nation_id=np.full((kk,), -1, dtype=np.int64),
        policy_alignment_strength=np.zeros((kk,), dtype=np.float64),
        fishery_msy_reg_strength=np.zeros((kk,), dtype=np.float64),
        fishery_subsidy_rate=np.zeros((kk,), dtype=np.float64),
        high_seas_moratorium_vote=np.zeros((kk,), dtype=np.float64),
        livestock_methane_abate_rate=np.zeros((kk,), dtype=np.float64),
        groundwater_extract_cap=np.ones((kk,), dtype=np.float64),
        transboundary_water_release_share=np.full((kk,), 0.50, dtype=np.float64),
        food_export_ban_rate=np.zeros((kk,), dtype=np.float64),
        mineral_recycling_invest_rate=np.zeros((kk,), dtype=np.float64),
        urban_compactness_zoning=np.full((kk,), 0.25, dtype=np.float64),
        urban_cool_roof_frac=np.zeros((kk,), dtype=np.float64),
        timber_construction_mandate=np.zeros((kk,), dtype=np.float64),
    )


def clone_policy_levers(lev: NationalPolicyLevers) -> NationalPolicyLevers:
    k = int(lev.carbon_tax_usd_tco2.shape[0])
    def _opt_copy(arr: np.ndarray | None, default_val: float, dt_tp: Any = np.float64) -> np.ndarray:
        if arr is None or int(arr.shape[0]) != k:
            return np.full((k,), default_val, dtype=dt_tp)
        return np.asarray(arr, dtype=dt_tp).copy()
    return NationalPolicyLevers(
        carbon_tax_usd_tco2=lev.carbon_tax_usd_tco2.copy(),
        budget_weights=lev.budget_weights.copy(),
        energy_invest_weights=_coerce_energy_weights_6(lev.energy_invest_weights),
        clean_subsidy_rate=lev.clean_subsidy_rate.copy(),
        fossil_subsidy_rate=lev.fossil_subsidy_rate.copy(),
        desulfurization_rate=lev.desulfurization_rate.copy(),
        ag_expansion_rate=lev.ag_expansion_rate.copy(),
        irrigation_intensity=lev.irrigation_intensity.copy(),
        fertilizer_intensity=lev.fertilizer_intensity.copy(),
        adaptation_invest_rate=lev.adaptation_invest_rate.copy(),
        ndc_target_frac=lev.ndc_target_frac.copy(),
        join_cbam=lev.join_cbam.copy(),
        climate_finance_rate=lev.climate_finance_rate.copy(),
        sai_so2_tg_yr=lev.sai_so2_tg_yr.copy(),
        sai_moratorium_vote=lev.sai_moratorium_vote.copy(),
        income_tax_rate=_opt_copy(getattr(lev, "income_tax_rate", None), 0.18),
        import_tariff_rate=_opt_copy(getattr(lev, "import_tariff_rate", None), 0.05),
        tariff_cap_pledge=_opt_copy(getattr(lev, "tariff_cap_pledge", None), 0.35),
        social_transfer_rate=_opt_copy(getattr(lev, "social_transfer_rate", None), 0.03),
        healthcare_education_rate=_opt_copy(getattr(lev, "healthcare_education_rate", None), 0.04),
        rd_innovation_rate=_opt_copy(getattr(lev, "rd_innovation_rate", None), 0.015),
        biofuel_cropland_share=_opt_copy(getattr(lev, "biofuel_cropland_share", None), 0.02),
        align_with_nation_id=_opt_copy(getattr(lev, "align_with_nation_id", None), -1, dt_tp=np.int64),
        policy_alignment_strength=_opt_copy(getattr(lev, "policy_alignment_strength", None), 0.0),
        fishery_msy_reg_strength=_opt_copy(getattr(lev, "fishery_msy_reg_strength", None), 0.0),
        fishery_subsidy_rate=_opt_copy(getattr(lev, "fishery_subsidy_rate", None), 0.0),
        high_seas_moratorium_vote=_opt_copy(getattr(lev, "high_seas_moratorium_vote", None), 0.0),
        livestock_methane_abate_rate=_opt_copy(getattr(lev, "livestock_methane_abate_rate", None), 0.0),
        groundwater_extract_cap=_opt_copy(getattr(lev, "groundwater_extract_cap", None), 1.0),
        transboundary_water_release_share=_opt_copy(getattr(lev, "transboundary_water_release_share", None), 0.50),
        food_export_ban_rate=_opt_copy(getattr(lev, "food_export_ban_rate", None), 0.0),
        mineral_recycling_invest_rate=_opt_copy(getattr(lev, "mineral_recycling_invest_rate", None), 0.0),
        urban_compactness_zoning=_opt_copy(getattr(lev, "urban_compactness_zoning", None), 0.25),
        urban_cool_roof_frac=_opt_copy(getattr(lev, "urban_cool_roof_frac", None), 0.0),
        timber_construction_mandate=_opt_copy(getattr(lev, "timber_construction_mandate", None), 0.0),
    )


def resolve_alignment_blocs(
    align_id: np.ndarray,
    align_strength: np.ndarray,
    w_b: np.ndarray,
    compliance_b: np.ndarray,
    tariff_cap_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve cycle-safe diplomatic alignment blocs & continuous bilateral integration matrix sigma_bm.

    No macro international-order labels or regime switches exist. Each nation b independently picks
    an optional patron/leader align_id[b] (-1 = unaligned) and institutional openness/deference
    align_strength[b] in [0, 1]. De facto hegemonic consolidation, horizontal cooperative clubs,
    and fragmented rivalry emerge continuously from the resulting bilateral matrix sigma[b, m].
    """
    k = int(w_b.shape[0])
    if k <= 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    al = np.asarray(align_id, dtype=np.int64)
    st = np.clip(np.asarray(align_strength, dtype=np.float64), 0.0, 1.0)
    w = np.maximum(np.asarray(w_b, dtype=np.float64), 0.0)
    comp = np.clip(np.asarray(compliance_b, dtype=np.float64), 0.0, 1.0)
    tcap = np.clip(np.asarray(tariff_cap_b, dtype=np.float64), 0.0, 0.35)

    root_b = np.arange(k, dtype=np.int64)
    for b in range(k):
        cur = b
        path: list[int] = [cur]
        seen: dict[int, int] = {cur: 0}
        while True:
            nxt = int(al[cur]) if cur < al.size else -1
            str_c = float(st[cur]) if cur < st.size else 0.0
            if nxt < 0 or nxt >= k or nxt == cur or str_c <= 0.05:
                root_b[b] = cur
                break
            if nxt in seen:
                cyc = path[seen[nxt]:]
                # Cycle tie-break: member with highest bargaining power W_m (lowest index on tie)
                root_b[b] = int(max(cyc, key=lambda idx: (float(w[idx]), -int(idx))))
                break
            seen[nxt] = len(path)
            path.append(nxt)
            cur = nxt

    bloc_power_w = np.zeros((k,), dtype=np.float64)
    bloc_members: dict[int, list[int]] = {}
    for b in range(k):
        h = int(root_b[b])
        bloc_power_w[h] += float(w[b])
        bloc_members.setdefault(h, []).append(b)

    # Effective within-bloc institutional coupling c_i (leader reflects deference of followers)
    c_bloc = st.copy()
    for h, mems in bloc_members.items():
        followers = [i for i in mems if i != h]
        if followers:
            mean_f = float(np.mean([st[i] for i in followers]))
            c_bloc[h] = max(float(st[h]), 0.55 + 0.45 * mean_f)

    sigma = np.eye(k, dtype=np.float64)
    for b in range(k):
        for m in range(b + 1, k):
            sigma_bloc = 0.0
            if root_b[b] == root_b[m] and len(bloc_members[int(root_b[b])]) > 1:
                sigma_bloc = math.sqrt(max(0.0, float(c_bloc[b]) * float(c_bloc[m])))
            tcap_pair = max(float(tcap[b]), float(tcap[m]))
            tcap_open = max(0.0, min(1.0, 1.0 - tcap_pair / 0.18))
            sigma_treaty = (
                0.65
                * math.sqrt(max(0.0, float(st[b]) * float(st[m])))
                * math.sqrt(max(0.0, float(comp[b]) * float(comp[m])))
                * tcap_open
            )
            val = max(0.0, min(1.0, max(sigma_bloc, sigma_treaty)))
            sigma[b, m] = val
            sigma[m, b] = val
    return root_b, bloc_power_w, sigma


def project_policy_levers(
    proposed: NationalPolicyLevers,
    previous: NationalPolicyLevers,
    *,
    dt_decision_yr: float = 1.0,
    nation_gdp_pc_usd: np.ndarray | None = None,
) -> NationalPolicyLevers:
    """Hardcoded exact conservation & feasibility projector Pi_U(u_b) (AOBA HESM Eq. H.17).

    Sanitizes NaN/Inf/out-of-range outputs, enforces per-year maximum policy step bounds
    |u_b - u_b(t-1)| <= du_max * dt_decision_yr, gates nuclear/SAI deployment by industrial
    per-capita GDP maturity, and projects 6-tech energy & 5-component budget portfolios onto
    exact float64 bounded simplexes.
    """
    k = int(previous.carbon_tax_usd_tco2.shape[0])
    out = clone_policy_levers(previous)
    if k == 0:
        return out
    dt_scale = max(float(dt_decision_yr), 0.25)
    prev_e_all = _coerce_energy_weights_6(previous.energy_invest_weights)
    prop_e_all = _coerce_energy_weights_6(proposed.energy_invest_weights)

    for b in range(k):
        for attr in (
            "carbon_tax_usd_tco2",
            "clean_subsidy_rate",
            "fossil_subsidy_rate",
            "desulfurization_rate",
            "ag_expansion_rate",
            "irrigation_intensity",
            "fertilizer_intensity",
            "adaptation_invest_rate",
            "climate_finance_rate",
            "sai_so2_tg_yr",
            "ndc_target_frac",
            "income_tax_rate",
            "import_tariff_rate",
            "tariff_cap_pledge",
            "social_transfer_rate",
            "healthcare_education_rate",
            "rd_innovation_rate",
            "biofuel_cropland_share",
            "policy_alignment_strength",
            "fishery_msy_reg_strength",
            "fishery_subsidy_rate",
            "high_seas_moratorium_vote",
            "livestock_methane_abate_rate",
            "groundwater_extract_cap",
            "transboundary_water_release_share",
            "food_export_ban_rate",
            "mineral_recycling_invest_rate",
            "urban_compactness_zoning",
            "urban_cool_roof_frac",
            "timber_construction_mandate",
        ):
            lo, hi, du = POLICY_CLIPS[attr]
            prev_arr = getattr(previous, attr, None)
            prev_v = float(prev_arr[b]) if (prev_arr is not None and b < len(prev_arr)) else float(getattr(out, attr)[b])
            prop_arr = getattr(proposed, attr, None)
            raw_v = prop_arr[b] if (prop_arr is not None and b < len(prop_arr)) else prev_v
            v_clean = _clamp_finite_float(raw_v, lo, hi, prev_v)
            max_step = du * dt_scale
            v_step = max(prev_v - max_step, min(prev_v + max_step, v_clean))
            getattr(out, attr)[b] = max(lo, min(hi, v_step))

        # Exact bounded simplex projection on 5-component macro budget_weights [cons, cap, energy, adapt, fin]
        prev_b = np.asarray(previous.budget_weights[b], dtype=np.float64)
        prop_b_raw = proposed.budget_weights[b] if b < proposed.budget_weights.shape[0] else prev_b
        prop_b = np.array(
            [_clamp_finite_float(prop_b_raw[j], BUDGET_BOUNDS_LO[j], BUDGET_BOUNDS_HI[j], float(prev_b[j])) for j in range(5)],
            dtype=np.float64,
        )
        # Synchronize scalar adaptation/climate_finance edits cleanly into budget_weights
        if abs(float(out.adaptation_invest_rate[b]) - float(prev_b[3])) > 1.0e-12:
            prop_b[3] = float(out.adaptation_invest_rate[b])
        if abs(float(out.climate_finance_rate[b]) - float(prev_b[4])) > 1.0e-12:
            prop_b[4] = float(out.climate_finance_rate[b])
        b_lo = np.maximum(np.array(BUDGET_BOUNDS_LO, dtype=np.float64), prev_b - MAX_DELTAX_BUDGET_SHARE * dt_scale)
        b_hi = np.minimum(np.array(BUDGET_BOUNDS_HI, dtype=np.float64), prev_b + MAX_DELTAX_BUDGET_SHARE * dt_scale)
        b_proj = _project_bounded_simplex_1d_np(prop_b, b_lo, b_hi, total=1.0)
        out.budget_weights[b] = b_proj
        out.adaptation_invest_rate[b] = float(b_proj[3])
        out.climate_finance_rate[b] = float(b_proj[4])

        # Exact bounded simplex projection on 6-tech energy_invest_weights (sum == 1 AND |dw| <= du_max)
        prev_w = np.asarray(prev_e_all[b], dtype=np.float64)
        prop_w_raw = prop_e_all[b] if b < prop_e_all.shape[0] else prev_w
        prop_w = np.array([_clamp_finite_float(prop_w_raw[j], 0.0, 1.0, float(prev_w[j])) for j in range(N_TECH)], dtype=np.float64)

        # Industrial/scientific maturity gate: nuclear fission requires GDP/capita >= $2,500
        if nation_gdp_pc_usd is not None and b < len(nation_gdp_pc_usd):
            gdp_pc_b = float(nation_gdp_pc_usd[b])
            if (not math.isfinite(gdp_pc_b)) or gdp_pc_b < NUCLEAR_TECH_GDP_PC_MIN_USD:
                excess_nuc = max(0.0, float(prop_w[5] - prev_w[5]))
                if excess_nuc > 0.0:
                    prop_w[5] = float(prev_w[5])
                    other_s = float(np.sum(prop_w[:5]))
                    if other_s > 1.0e-12:
                        prop_w[:5] += excess_nuc * (prop_w[:5] / other_s)
                    else:
                        prop_w[:5] += excess_nuc / 5.0

        w_lo = np.maximum(0.0, prev_w - MAX_DELTAX_ENERGY_SHARE * dt_scale)
        w_hi = np.minimum(1.0, prev_w + MAX_DELTAX_ENERGY_SHARE * dt_scale)
        w_proj = _project_bounded_simplex_1d_np(prop_w, w_lo, w_hi, total=1.0)
        out.energy_invest_weights[b] = w_proj

        # Boolean & discrete charter choices
        out.join_cbam[b] = bool(proposed.join_cbam[b]) if b < len(proposed.join_cbam) else bool(previous.join_cbam[b])
        out.sai_moratorium_vote[b] = (
            bool(proposed.sai_moratorium_vote[b])
            if b < len(proposed.sai_moratorium_vote)
            else bool(previous.sai_moratorium_vote[b])
        )
        prop_al = getattr(proposed, "align_with_nation_id", None)
        if prop_al is not None and b < len(prop_al):
            try:
                cand_id = int(prop_al[b])
            except (TypeError, ValueError):
                cand_id = -1
            if cand_id < 0 or cand_id >= k or cand_id == b or k <= 1:
                out.align_with_nation_id[b] = -1
            else:
                out.align_with_nation_id[b] = cand_id
        elif out.align_with_nation_id[b] >= k or out.align_with_nation_id[b] == b or k <= 1:
            out.align_with_nation_id[b] = -1
        if k <= 1:
            out.policy_alignment_strength[b] = 0.0

        # Technological feasibility gate: stratospheric aerosol deployment requires high-altitude aviation capability
        if nation_gdp_pc_usd is not None and b < len(nation_gdp_pc_usd):
            gdp_pc_b = float(nation_gdp_pc_usd[b])
            if not math.isfinite(gdp_pc_b) or gdp_pc_b < SAI_TECH_GDP_PC_MIN_USD:
                out.sai_so2_tg_yr[b] = 0.0

    return out


def project_maml_land_simplex_np(
    f_crop: np.ndarray,
    f_pasture: np.ndarray,
    f_irrig: np.ndarray,
    f_lake: np.ndarray,
    is_land: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project cell land fractions onto exact conservation simplex f_crop + f_past + f_nat + f_lake == 1.0."""
    fc = np.where(np.isfinite(f_crop), np.clip(f_crop, 0.0, 1.0), 0.0) * is_land
    fp = np.where(np.isfinite(f_pasture), np.clip(f_pasture, 0.0, 1.0), 0.0) * is_land
    fl = np.where(np.isfinite(f_lake), np.clip(f_lake, 0.0, 0.85), 0.0) * is_land
    avail = np.maximum(1.0 - fl, 0.0)
    tot_ag = fc + fp
    over = tot_ag > avail
    scale = np.where(over & (tot_ag > 1.0e-12), avail / np.maximum(tot_ag, 1.0e-12), 1.0)
    fc = fc * scale * is_land
    fp = fp * scale * is_land
    fnat = np.maximum(1.0 - fl - fc - fp, 0.0) * is_land
    fi = np.where(np.isfinite(f_irrig), np.clip(f_irrig, 0.0, 1.0), 0.0) * is_land
    fi = np.minimum(fi, fc)
    return fc, fp, fnat, fi


def project_maml_land_simplex_5_np(
    f_urban: np.ndarray,
    f_crop: np.ndarray,
    f_pasture: np.ndarray,
    f_irrig: np.ndarray,
    f_lake: np.ndarray,
    is_land: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 5-component cell land fractions with Rank-1 urban priority:
    `f_urban + f_crop + f_pasture + f_nat + f_lake == 1.0`."""
    fl = np.where(np.isfinite(f_lake), np.clip(f_lake, 0.0, 0.85), 0.0) * is_land
    avail = np.maximum(1.0 - fl, 0.0)
    fu = np.minimum(np.where(np.isfinite(f_urban), np.clip(f_urban, 0.0, 1.0), 0.0), avail) * is_land
    rem = np.maximum(avail - fu, 0.0)
    fc_raw = np.where(np.isfinite(f_crop), np.clip(f_crop, 0.0, 1.0), 0.0) * is_land
    fp_raw = np.where(np.isfinite(f_pasture), np.clip(f_pasture, 0.0, 1.0), 0.0) * is_land
    tot_ag = fc_raw + fp_raw
    over = tot_ag > rem
    scale = np.where(over & (tot_ag > 1.0e-12), rem / np.maximum(tot_ag, 1.0e-12), 1.0)
    fc = fc_raw * scale * is_land
    fp = fp_raw * scale * is_land
    fnat = np.maximum(1.0 - fl - fu - fc - fp, 0.0) * is_land
    fi = np.minimum(np.where(np.isfinite(f_irrig), np.clip(f_irrig, 0.0, 1.0), 0.0) * is_land, fc)
    return fu, fc, fp, fnat, fi


@dataclass
class ClimateImpactAccumulator:
    """Zero-sync GPU daily/annual accumulators feeding HESM four damage channels."""

    t_air_sum_k: torch.Tensor              # [N_cells] cumulative air temperature [K * steps]
    precip_day_mm: torch.Tensor            # [N_cells] daily precipitation accumulator [mm]
    twb_day_max_c: torch.Tensor            # [N_cells] daily max wet-bulb temperature [deg C]
    wet_days_ann: torch.Tensor             # [N_cells] annual count of wet days (P_day > 1 mm)
    extreme_pr_ann_mm: torch.Tensor        # [N_cells] annual extreme daily precip excess (> 20 mm)
    heatwave_days_ann: torch.Tensor        # [N_cells] annual days with T_wb,max > 30 deg C
    labor_eff_day_sum: torch.Tensor        # [N_cells] sum of daily Sherwood-Huber labor factor [-]
    gpp_sum_kgc_m2: torch.Tensor           # [N_cells] cumulative EEO GPP [kg C m^-2]
    root_wet_sum: torch.Tensor             # [N_cells] cumulative root wetness index [-]
    flood_excess_sum: torch.Tensor         # [N_cells] cumulative normalized river flood exceedance
    surge_excess_sum: torch.Tensor         # [N_cells] cumulative coastal storm surge proxy [m]
    twb_ann_max_c: torch.Tensor | None = None   # [N_cells] annual peak wet-bulb temperature [deg C]
    net_toa_sum: torch.Tensor | None = None     # [N_cells] cumulative net TOA imbalance [W m^-2 * steps]
    pm25_ugm3_sum: torch.Tensor | None = None   # [N_cells] cumulative surface aerosol PM2.5 [ug m^-3 * steps]
    precip_ann_mm: torch.Tensor | None = None   # [N_cells] cumulative annual precipitation [mm]
    evap_ann_mm: torch.Tensor | None = None     # [N_cells] cumulative annual evapotranspiration [mm]
    aquifer_mm_sum: torch.Tensor | None = None  # [N_cells] cumulative aquifer storage [mm * steps]
    river_storage_kg_sum: torch.Tensor | None = None  # [N_cells] cumulative river channel storage [kg * steps]
    river_q_sum: torch.Tensor | None = None     # [N_cells] cumulative river discharge [m^3 s^-1 * steps]
    sw_down_sum: torch.Tensor | None = None     # [N_cells] cumulative downward surface SW [W m^-2 * steps]
    wind_cf_sum: torch.Tensor | None = None     # [N_cells] cumulative hub-height cubic wind capacity factor [- * steps]
    water_obs_steps: int = 0
    evap_obs_steps: int = 0
    sw_obs_steps: int = 0
    wind_obs_steps: int = 0
    river_obs_steps: int = 0
    step_count_ann: int = 0
    day_count_ann: int = 0
    day_time_sec: float = 0.0


@dataclass
class SocioEconState:
    """Complete prognostic state of AOBA's HESM socioeconomic, energy & demographic system."""

    init_mode: str
    n_nations: int
    nation_id: torch.Tensor                # [N_cells] int64 (-1 non-land, 0..K-1 land nation ID)
    nation_centroids_xyz: torch.Tensor     # [K, 3] float32 unit-sphere nation centroids
    nation_dist_km: np.ndarray             # [K, K] float64 geodesic distance matrix [km]
    policy_border_friction: np.ndarray     # [K] float64 cross-border migration openness in (0.1, 1.0]

    # Spatial cell socioeconomic state tensors [N_cells] (maintained in float32 on device, exact float64 updates at yr boundary)
    population: torch.Tensor               # [N_cells] inhabitants [persons]
    capital: torch.Tensor                  # [N_cells] physical productive capital [T USD_2015]
    tfp_base: torch.Tensor                 # [N_cells] baseline frontier TFP [dimensionless]
    adaptation_stock: torch.Tensor         # [N_cells] defensive infrastructure stock [T USD_2015]
    gdp_cell: torch.Tensor                 # [N_cells] contemporary cell GDP [T USD_2015 / yr]
    tfp_climate_mult: torch.Tensor         # [N_cells] contemporary TFP level multiplier Omega_i in (0, 1]
    labor_eff_cell: torch.Tensor           # [N_cells] annual mean wet-bulb effective labor factor in [0, 1]
    capital_disaster_depr: torch.Tensor    # [N_cells] annual disaster capital depreciation delta_clim [yr^-1]
    ag_yield_cell: torch.Tensor            # [N_cells] annual crop/food supply index [Mt food eq / yr]

    # LULCC / agricultural managed land fractions at cell level [N_cells] (coupled to MAML)
    f_crop_cell: torch.Tensor              # [N_cells] in [0, 1]
    f_pasture_cell: torch.Tensor           # [N_cells] in [0, 1]
    f_nat_cell: torch.Tensor               # [N_cells] residual natural land fraction in [0, 1]
    f_lake_cell: torch.Tensor              # [N_cells] dynamic freshwater lake fraction in [0, 0.85]
    f_irrig_cell: torch.Tensor             # [N_cells] in [0, f_crop]
    n_fert_cell: torch.Tensor              # [N_cells] synthetic N fertilizer [kg N m^-2 s^-1]

    # Energy technology capital [N_cells, 6] for (coal, oil_gas, solar_pv, wind, hydro, nuclear_firm) [T USD]
    energy_cap_cell: torch.Tensor          # [N_cells, 6]
    tech_cum_deploy: np.ndarray            # [6] cumulative global capacity deployment [EJ-yr eq]
    tech_unit_cost: np.ndarray             # [6] current Wright experience-curve capital cost [T USD / EJ-yr]

    # Finite fossil carbon reserves [Pg C] (strict >= 0) & geological per-nation endowments
    fossil_reserve_coal_pgc: float
    fossil_reserve_oilgas_pgc: float

    # Physical hazard & climate baseline references [N_cells]
    pr_wetdays_ref: torch.Tensor           # [N_cells] baseline annual wet days reference
    pr_ext_ref_mm: torch.Tensor            # [N_cells] baseline extreme rainfall reference [mm]
    river_q_ref_m3s: torch.Tensor          # [N_cells] baseline bankfull river discharge scale [m^3 s^-1]
    niche_suitability: torch.Tensor        # [N_cells] static terrain/coastal accessibility factor [0, 1]

    # Instantaneous spatial emission fluxes [N_cells] passed cleanly into AOBA physics/BGC
    emis_co2_cell_kgc_m2s: torch.Tensor    # [N_cells] anthropogenic CO2 surface flux [kg C m^-2 s^-1]
    emis_so4_cell_kgm2s: torch.Tensor      # [N_cells] anthropogenic SO4 aerosol flux [kg SO4 m^-2 s^-1]
    emis_bc_cell_kgm2s: torch.Tensor       # [N_cells] anthropogenic BC flux [kg BC m^-2 s^-1]
    emis_oc_cell_kgm2s: torch.Tensor       # [N_cells] anthropogenic OC flux [kg OC m^-2 s^-1]
    emis_ndep_cell_kgn_m2s: torch.Tensor   # [N_cells] anthropogenic reactive N deposition [kg N m^-2 s^-1]
    emis_co2_glob_pgc_yr: float = 0.0
    emis_ch4_glob_tgyr: float = 0.0
    emis_n2o_glob_tgn_yr: float = 0.0
    sai_so2_glob_tgyr: float = 0.0
    c_anthro_cum_pgc: float = 0.0          # Exact cumulative anthropogenic C extracted [Pg C]
    n_anthro_cum_tgn: float = 0.0          # Exact cumulative anthropogenic N applied/emitted [Tg N]

    # Online solar PV land-cover fraction & resource/endowment spatial masks
    f_solar_pv_cell: torch.Tensor | None = None
    coast_flag_cell: torch.Tensor | None = None
    wind_cf_base_cell: torch.Tensor | None = None
    river_q_base_cell: torch.Tensor | None = None
    hydro_site_fac_cell: torch.Tensor | None = None
    oilgas_reserve_cell_pgc: torch.Tensor | None = None
    coal_reserve_cell_pgc: torch.Tensor | None = None

    # Nation-level governance & international regime scalars [K]
    bargaining_power_w: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_pop: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_gdp: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_energy_ej: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_co2_pgc_yr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_ndc_compliance: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.float64))
    nation_defection_penalty: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_food_inflation: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_energy_inflation: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_consumer_inflation: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_debt_to_gdp: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_fiscal_balance: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_unemployment_rate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_public_health_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_pm25_ugm3: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_food_supply_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_water_security_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_forest_cover_pct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_trade_loss_pct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_poverty_rate_pct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_age_shares: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    nation_old_age_dep: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_pop_growth_pct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    # Geological reserves, fuel trade rents, & 6-source realized grid metrics
    nation_oilgas_reserve_pgc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_coal_reserve_pgc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_fuel_trade_balance_tusd: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_net_transfer_tusd: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_power_mix_shares: np.ndarray = field(default_factory=lambda: np.zeros((0, N_TECH), dtype=np.float64))
    nation_solar_cf_rel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_wind_cf_rel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_hydro_cf_rel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_nuclear_cf_rel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_solar_pv_area_pct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_vre_curtail_loss_pct: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_grid_perf_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    # Purely micro-founded emergent alignment & integration state (zero hardcoded regime labels)
    nation_bloc_leader_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    nation_market_integration: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_biofuel_ej_yr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_effective_ctax: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    nation_effective_desulf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    dominant_bloc_leader_id: int = 0
    dominant_bloc_power_share: float = 1.0
    mean_market_integration: float = 0.0
    mean_bilateral_tariff: float = 0.05
    global_trust: float = 0.45
    # Continuous 3D cabinet preference / electoral-mandate traits [K, 3]:
    # (planning_horizon, external_openness, social_redistribution) in [0.05, 0.95].
    cabinet_traits: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    # Persistent multi-year cabinet journal & civil-service diagnostic archive (survives checkpoints).
    cabinet_memory: list[list[dict[str, Any]]] = field(default_factory=list)
    institutional_findings: list[dict[str, Any]] = field(default_factory=list)
    voter_approval: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    cbam_active: bool = False
    cbam_club_weight: float = 0.0
    sai_moratorium_active: bool = True
    sai_moratorium_weight: float = 1.0
    last_governance_year: int = -1
    annual_year_count: int = 0
    governance_meta: dict[str, Any] = field(default_factory=dict)

    levers: NationalPolicyLevers = field(default_factory=lambda: default_national_policy_levers(0))
    prev_levers: NationalPolicyLevers = field(default_factory=lambda: default_national_policy_levers(0))
    accum: ClimateImpactAccumulator | None = None
    history_nation: dict[str, list[list[float]]] = field(default_factory=dict)
    history_observatory: dict[str, Any] = field(default_factory=dict)

    # Theme B-live: optional endogenous livestock sector state & exact DMI C/N closure
    livestock_rum: torch.Tensor | None = None
    livestock_mono: torch.Tensor | None = None
    livestock_ch4_tgyr: float = 0.0
    livestock_manure_c_cell: torch.Tensor | None = None
    livestock_manure_n_cell: torch.Tensor | None = None
    livestock_feed_grain_demand_k: np.ndarray | None = None
    livestock_dmi_c_balance_err: float = 0.0
    livestock_dmi_n_balance_err: float = 0.0

    # Theme D: optional 4-sector bilateral trade & 5 critical mineral supply/recycling stocks
    trade_share_ks: np.ndarray | None = None           # [4, K, K] float64
    sector_price_idx: np.ndarray | None = None         # [4, K] float64
    mineral_res: np.ndarray | None = None              # [K, 5] float64 [Mt]
    mineral_stock: np.ndarray | None = None            # [K, 5] float64 [Mt]
    mineral_recycling_rate: np.ndarray | None = None   # [K] float64 in [0.05, 0.90]
    mineral_scarcity_mult: np.ndarray | None = None    # [K] float64 >= 1.0
    mineral_mass_init_mt: np.ndarray | None = None     # [5] float64 [Mt]
    mineral_retired_waste_mt: np.ndarray | None = None # [5] float64 [Mt]

    # Theme A-econ & Theme C ingestion diagnostics
    fish_catch_by_nation_kgc_yr: np.ndarray | None = None
    fish_wastewater_n_cell_kgn_m2s: torch.Tensor | None = None
    high_seas_moratorium_active: bool = False
    high_seas_moratorium_weight: float = 0.0
    transboundary_water_summary: dict[str, Any] = field(default_factory=dict)
    dam_hydro_cap_factor_k: np.ndarray | None = None
    gw_pumping_cost_mult_k: np.ndarray | None = None


def _init_observatory_archive(k: int) -> dict[str, Any]:
    """Allocate empty physical observatory archive queried on demand by autonomous agents."""
    return {
        "year": [],
        "global_t_sfc_c": [],
        "land_t_sfc_c": [],
        "global_net_toa_wm2": [],
        "co2_ppmv": [],
        "ch4_ppbv": [],
        "n2o_ppbv": [],
        "anthro_co2_pgc_yr": [],
        "cum_anthro_c_pgc": [],
        "global_trust": [],
        "nation_t_ann_c": [[] for _ in range(k)],
        "nation_twb_max_c": [[] for _ in range(k)],
        "nation_heat_labor_loss_pct": [[] for _ in range(k)],
        "nation_heatwave_days": [[] for _ in range(k)],
        "nation_wet_days": [[] for _ in range(k)],
        "nation_ext_precip_mm": [[] for _ in range(k)],
        "nation_crop_moisture_stress_pct": [[] for _ in range(k)],
        "nation_crop_gpp_index": [[] for _ in range(k)],
        "nation_flood_damage_pct": [[] for _ in range(k)],
        "nation_pm25_ugm3": [[] for _ in range(k)],
        "nation_public_health_index": [[] for _ in range(k)],
        "nation_health_gap_med_pts": [[] for _ in range(k)],
        "nation_health_gap_nut_pts": [[] for _ in range(k)],
        "nation_health_gap_wat_pts": [[] for _ in range(k)],
        "nation_health_gap_ap_pts": [[] for _ in range(k)],
        "nation_health_gap_wb_pts": [[] for _ in range(k)],
        "nation_food_supply_idx": [[] for _ in range(k)],
        "nation_crop_temp_loss_pct": [[] for _ in range(k)],
        "nation_crop_rain_loss_pct": [[] for _ in range(k)],
        "nation_crop_deforest_loss_pct": [[] for _ in range(k)],
        "nation_water_security_index": [[] for _ in range(k)],
        "nation_aquifer_mm": [[] for _ in range(k)],
        "nation_river_q_m3s": [[] for _ in range(k)],
        "nation_forest_cover_pct": [[] for _ in range(k)],
        "nation_ag_cover_pct": [[] for _ in range(k)],
        "nation_precip_mm": [[] for _ in range(k)],
        "nation_evap_mm": [[] for _ in range(k)],
        "nation_sw_down_wm2": [[] for _ in range(k)],
        "nation_wind_cf": [[] for _ in range(k)],
        "nation_solar_cf_rel": [[] for _ in range(k)],
        "nation_wind_cf_rel": [[] for _ in range(k)],
        "nation_hydro_cf_rel": [[] for _ in range(k)],
        "nation_nuclear_cf_rel": [[] for _ in range(k)],
        "nation_solar_pv_area_pct": [[] for _ in range(k)],
        "nation_biofuel_ej_yr": [[] for _ in range(k)],
        "nation_co2_pgc_yr": [[] for _ in range(k)],
    }


def _init_geological_fossil_reserves(
    mesh: Any,
    cfg: Any,
    *,
    is_land_np: np.ndarray,
    area_np: np.ndarray,
    flatness: np.ndarray,
    low_elev: np.ndarray,
    coast_flag: np.ndarray,
    lat_deg_np: np.ndarray,
    lon_deg_np: np.ndarray,
    xyz_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute geological oil/gas & coal basin endowments over land cells [Pg C].

    Uses USGS giant hydrocarbon & coal province spherical-Gaussian basins when running
    Earth historical_1850 with Earth2014 geography (authorized crustal boundary condition),
    falling back automatically to topography-derived sedimentary foreland/coastal basins on
    non-Earth / paleoclimate / emergent_niche presets.
    """
    init_mode = str(getattr(cfg, "socioecon_init_mode", "historical_1850") or "historical_1850").strip().lower()
    preset = str(getattr(cfg, "planet_preset", "earth") or "earth").strip().lower()
    use_earth_basins = (
        init_mode == "historical_1850"
        and preset in ("", "earth", "present", "picontrol")
        and bool(getattr(cfg, "use_earth2014", True))
    )
    lat_r = np.deg2rad(lat_deg_np)
    lon_r = np.deg2rad(lon_deg_np)

    def _gauss_sum(provinces: tuple[tuple[float, float, float, float], ...]) -> np.ndarray:
        acc = np.zeros_like(lat_deg_np, dtype=np.float64)
        for plat, plon, sig_deg, wt in provinces:
            pr, lr = math.radians(plat), math.radians(plon)
            dcos = np.clip(np.sin(lat_r) * math.sin(pr) + np.cos(lat_r) * np.cos(pr) * np.cos(lon_r - lr), -1.0, 1.0)
            ang_deg = np.rad2deg(np.arccos(dcos))
            acc += float(wt) * np.exp(-0.5 * (ang_deg / float(sig_deg)) ** 2)
        return acc

    if use_earth_basins:
        oil_provinces = (
            (26.0, 50.0, 8.5, 4.2),     # Persian Gulf / Arabian Basin
            (60.0, 70.0, 9.5, 2.2),     # West Siberia
            (54.0, 52.0, 7.5, 1.1),     # Volga-Ural
            (31.0, -102.0, 8.0, 2.0),   # Permian / US Gulf Coast
            (56.0, -113.0, 7.5, 1.5),   # Western Canada Sedimentary Basin
            (8.0, -65.0, 6.5, 1.8),     # Orinoco / Maracaibo
            (29.0, 18.0, 8.0, 1.2),     # North Africa (Sirte/Hassi)
            (5.0, 6.0, 5.5, 0.8),       # Niger Delta
            (40.0, 52.0, 6.5, 1.0),     # Caspian / Tengiz
            (2.0, 114.0, 7.0, 0.7),     # Sunda / Malay
            (58.0, 2.0, 5.5, 0.9),      # North Sea margin
        )
        coal_provinces = (
            (38.5, -81.0, 7.5, 2.1),    # Appalachian / Illinois
            (44.0, -106.0, 7.5, 2.3),   # Powder River
            (38.0, 111.0, 8.0, 3.0),    # Shanxi / Ordos
            (54.5, 86.5, 8.0, 2.1),     # Kuzbass
            (-26.0, 149.0, 8.0, 1.8),   # Bowen / Sydney
            (51.5, 10.0, 7.0, 1.4),     # Ruhr / Silesia
            (23.5, 85.0, 6.5, 1.5),     # Damodar / Gondwana
            (-26.0, 29.0, 6.5, 1.3),    # Highveld
        )
        og_raw = is_land_np * area_np * (0.04 * flatness * low_elev + _gauss_sum(oil_provinces))
        cl_raw = is_land_np * area_np * (0.04 * flatness * low_elev + _gauss_sum(coal_provinces))
        basin_mode = "earth_usgs_basins"
    else:
        x, y, z = xyz_np[:, 0], xyz_np[:, 1], xyz_np[:, 2]
        harm_og = np.maximum(0.10, 0.55 + 0.45 * np.sin(3.0 * x + 2.0 * y) * np.cos(2.5 * z - x))
        harm_cl = np.maximum(0.10, 0.55 + 0.45 * np.cos(2.5 * x - 3.0 * y) * np.sin(2.0 * z + 1.5 * x))
        og_raw = is_land_np * area_np * low_elev * flatness * (0.4 + 0.6 * coast_flag) * harm_og
        cl_raw = is_land_np * area_np * low_elev * (0.3 + 0.7 * flatness) * (0.8 - 0.3 * coast_flag) * harm_cl
        basin_mode = "sedimentary_foreland_proxy"

    og_s = float(np.sum(og_raw))
    cl_s = float(np.sum(cl_raw))
    og_cell = og_raw * (OILGAS_RESERVE_INIT_PGC / og_s) if og_s > 0.0 else np.zeros_like(og_raw)
    cl_cell = cl_raw * (COAL_RESERVE_INIT_PGC / cl_s) if cl_s > 0.0 else np.zeros_like(cl_raw)
    return og_cell, cl_cell, basin_mode


def _aggregate_to_nations_64(
    cell_t: torch.Tensor,
    nation_np: np.ndarray,
    k: int,
    *,
    mode: str = "sum",
    weights_np: np.ndarray | None = None,
) -> np.ndarray:
    """Exact float64 cell->nation reduction over K contiguous territories."""
    if k <= 0:
        return np.zeros((0,), dtype=np.float64)
    vals = _to_cpu64(cell_t).numpy()
    out = np.zeros((k,), dtype=np.float64)
    valid = nation_np >= 0
    nid = nation_np[valid]
    v = vals[valid]
    np.add.at(out, nid, v if weights_np is None else v * weights_np[valid])
    if mode == "mean":
        denom = np.zeros((k,), dtype=np.float64)
        np.add.at(denom, nid, 1.0 if weights_np is None else weights_np[valid])
        out = np.where(denom > 1.0e-12, out / np.maximum(denom, 1.0e-12), 0.0)
    return out


def compute_bargaining_power_np(
    pop_b: np.ndarray,
    gdp_b: np.ndarray,
    energy_b: np.ndarray,
    power_weights: tuple[float, float, float],
) -> np.ndarray:
    """Compute normalized geopolitical bargaining power W_b(t), sum_b W_b == 1 (AOBA HESM Eq. H.15)."""
    k = int(pop_b.shape[0])
    if k == 0:
        return np.zeros((0,), dtype=np.float64)
    wp, wy, we = (max(0.0, float(power_weights[0])), max(0.0, float(power_weights[1])), max(0.0, float(power_weights[2])))
    w_tot = wp + wy + we
    if w_tot <= 0.0:
        wp, wy, we = 1.0, 0.0, 0.0
    else:
        wp, wy, we = wp / w_tot, wy / w_tot, we / w_tot

    p_pos = np.maximum(np.asarray(pop_b, dtype=np.float64), 0.0)
    y_pos = np.maximum(np.asarray(gdp_b, dtype=np.float64), 0.0)
    e_pos = np.maximum(np.asarray(energy_b, dtype=np.float64), 0.0)
    sp = float(np.sum(p_pos))
    sy = float(np.sum(y_pos))
    se = float(np.sum(e_pos))
    sh_p = p_pos / sp if sp > 1.0e-12 else np.full((k,), 1.0 / k, dtype=np.float64)
    sh_y = y_pos / sy if sy > 1.0e-12 else np.full((k,), 1.0 / k, dtype=np.float64)
    sh_e = e_pos / se if se > 1.0e-12 else np.full((k,), 1.0 / k, dtype=np.float64)
    w = wp * sh_p + wy * sh_y + we * sh_e
    sw = float(np.sum(w))
    if sw <= 0.0:
        w = np.full((k,), 1.0 / k, dtype=np.float64)
    else:
        w = w / sw
    imax = int(np.argmax(w))
    w[imax] = max(0.0, 1.0 - float(np.sum(w) - w[imax]))
    return w


def init_socioecon_state(
    mesh: Any,
    cfg: Any,
    *,
    t_sfc_k: torch.Tensor | None = None,
    f_lake_cell: torch.Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> SocioEconState:
    """Initialize AOBA Phase 1 socioeconomic & nation-partition state 100% map-free."""
    dev = device if device is not None else mesh.area_cell.device
    nc = int(mesh.n_cells)
    init_mode = str(getattr(cfg, "socioecon_init_mode", "historical_1850") or "historical_1850").strip().lower()
    if init_mode not in ("historical_1850", "emergent_niche"):
        init_mode = "historical_1850"

    # Physical climate-niche suitability (Xu et al., 2020) without geographic lookup maps
    area_np = _to_cpu64(mesh.area_cell).numpy()
    is_land_np = (_to_cpu64(mesh.surf_type).numpy() == SURF_LAND).astype(np.float64)
    zt_np = np.maximum(_to_cpu64(mesh.z_topo).numpy(), 0.0)
    sig_np = np.maximum(_to_cpu64(mesh.sigma_topo).numpy(), 0.0)
    lat_deg_np = np.rad2deg(_to_cpu64(mesh.lat_cell).numpy())

    if t_sfc_k is not None and int(t_sfc_k.numel()) == nc:
        t_c_est = _to_cpu64(t_sfc_k).numpy() - 273.15
    else:
        t_c_est = 27.0 - 0.55 * np.abs(lat_deg_np) - 0.0065 * zt_np

    # Double-mode Xu et al. (2020) niche: temperate ~13 C core + subtropical/tropical ~24 C belt
    niche_temp = 0.72 * np.exp(-0.5 * ((t_c_est - 13.5) / 8.5) ** 2) + 0.38 * np.exp(-0.5 * ((t_c_est - 24.0) / 6.0) ** 2)
    flatness = 1.0 / (1.0 + sig_np / 150.0)
    low_elev = np.exp(-np.maximum(zt_np - 200.0, 0.0) / 1500.0)
    # Coastal access bonus from immediate neighbors being ocean
    ce_np = _to_cpu64(mesh.cells_on_edge).to(torch.int64).numpy()
    surf_np = _to_cpu64(mesh.surf_type).to(torch.int64).numpy()
    coast_flag = np.zeros((nc,), dtype=np.float64)
    for e_i in range(ce_np.shape[0]):
        u, v = int(ce_np[e_i, 0]), int(ce_np[e_i, 1])
        if 0 <= u < nc and 0 <= v < nc:
            if surf_np[u] == SURF_LAND and surf_np[v] == SURF_OCEAN:
                coast_flag[u] = 1.0
            elif surf_np[v] == SURF_LAND and surf_np[u] == SURF_OCEAN:
                coast_flag[v] = 1.0

    suit_raw = is_land_np * np.maximum(niche_temp * flatness * low_elev * (0.75 + 0.35 * coast_flag), 1.0e-4)
    suit_mass = suit_raw * area_np
    suit_sum = float(np.sum(suit_mass))

    nation_id, k, cent_xyz, dist_mat_km = partition_scvt_nations(
        mesh,
        int(getattr(cfg, "socioecon_n_nations", 12)),
        cell_weights=torch.as_tensor(suit_mass, device=dev, dtype=dtype),
    )
    nation_np = _to_cpu64(nation_id).to(torch.int64).numpy()

    fl_np = (
        np.clip(_to_cpu64(f_lake_cell).numpy(), 0.0, 0.85) * is_land_np
        if (f_lake_cell is not None and int(f_lake_cell.numel()) == nc)
        else np.zeros((nc,), dtype=np.float64)
    )
    if suit_sum <= 0.0 or k == 0:
        pop_np = np.zeros((nc,), dtype=np.float64)
        gdp_np = np.zeros((nc,), dtype=np.float64)
        cap_np = np.zeros((nc,), dtype=np.float64)
        tfp_np = np.ones((nc,), dtype=np.float64)
        adapt_np = np.zeros((nc,), dtype=np.float64)
        fc_np = np.zeros((nc,), dtype=np.float64)
        fp_np = np.zeros((nc,), dtype=np.float64)
        fnat_np = np.maximum(1.0 - fl_np, 0.0) * is_land_np
        fi_np = np.zeros((nc,), dtype=np.float64)
        nf_np = np.zeros((nc,), dtype=np.float64)
        ecap_np = np.zeros((nc, 4), dtype=np.float64)
    else:
        share = suit_mass / suit_sum
        if init_mode == "historical_1850":
            pop_tot0 = POP_1850_GLOBAL
            gdp_tot0 = GDP_1850_GLOBAL_TUSD
            crop_tot0 = CROP_1850_GLOBAL_M2
            past_tot0 = PASTURE_1850_GLOBAL_M2
        else:
            # Emergent carrying capacity scales with total productive suitable area
            pop_tot0 = max(0.3e9, min(3.0e9, 12.0 * suit_sum * 1.0e-6))
            gdp_tot0 = pop_tot0 * 8.5e-10
            crop_tot0 = min(0.35 * float(np.sum(area_np * is_land_np)), pop_tot0 * 4500.0)
            past_tot0 = min(0.45 * float(np.sum(area_np * is_land_np)), pop_tot0 * 9000.0)

        pop_np = pop_tot0 * share * is_land_np
        gdp_np = gdp_tot0 * (0.70 * share + 0.30 * (share * (0.75 + 0.50 * flatness))) * is_land_np
        gdp_s = float(np.sum(gdp_np))
        if gdp_s > 0.0:
            gdp_np *= gdp_tot0 / gdp_s
        cap_np = gdp_np * K_TO_Y_INIT
        tfp_np = np.where(is_land_np > 0.5, 0.85 + 0.30 * flatness, 1.0)
        adapt_np = cap_np * 0.025

        # Physical energy capital (1850 coal/hydro/oil-gas mix; nuclear_firm starts at 0.0!)
        e_cap_tot_cell = gdp_np * 0.32
        ecap_np = np.zeros((nc, N_TECH), dtype=np.float64)
        for _j in range(N_TECH):
            ecap_np[:, _j] = ENERGY_W0_DEFAULT[_j] * e_cap_tot_cell

        # Land fractions strictly conserved within available land cell area
        ag_des_crop = crop_tot0 * share / np.maximum(area_np, 1.0)
        ag_des_past = past_tot0 * share / np.maximum(area_np, 1.0)
        fc_np, fp_np, fnat_np, fi_np = project_maml_land_simplex_np(
            ag_des_crop,
            ag_des_past,
            0.12 * ag_des_crop,
            fl_np,
            is_land_np,
        )
        nf_np = np.full((nc,), 0.0, dtype=np.float64)

    # Initial Wright cumulative deployment & unit costs
    q_cum0 = np.array(TECH_Q_CUM_INIT, dtype=np.float64)
    unit_cost0 = np.array(TECH_BASE_COST_TUSD_PER_EJ, dtype=np.float64)
    if ecap_np.shape[1] != N_TECH:
        ecap_np = _coerce_energy_cap_6(ecap_np)

    # Geological sedimentary oil/gas & coal basin endowments (authorized crustal map on Earth)
    lon_deg_np = np.rad2deg(_to_cpu64(mesh.lon_cell).numpy())
    xyz_np = _to_cpu64(mesh.xyz_cell).numpy()
    og_res_cell, cl_res_cell, basin_mode = _init_geological_fossil_reserves(
        mesh,
        cfg,
        is_land_np=is_land_np,
        area_np=area_np,
        flatness=flatness,
        low_elev=low_elev,
        coast_flag=coast_flag,
        lat_deg_np=lat_deg_np,
        lon_deg_np=lon_deg_np,
        xyz_np=xyz_np,
    )
    hydro_site_np = np.where(is_land_np > 0.5, np.clip(0.55 + 0.55 * (1.0 - flatness) + 0.25 * np.minimum(zt_np / 1000.0, 1.5), 0.35, 1.45), 0.0)
    wind_cf_base0 = np.clip(0.18 + 0.14 * np.abs(np.sin(np.deg2rad(lat_deg_np * 1.5))) + 0.06 * coast_flag, 0.10, 0.45)
    river_q_base0 = np.maximum(area_np * 2.5e-8, 50.0)
    pv_area0 = np.clip((ecap_np[:, 2] / max(unit_cost0[2], 1.0e-4)) * PV_AREA_M2_PER_EJ_YR / np.maximum(area_np, 1.0), 0.0, 0.45 * np.maximum(1.0 - fl_np, 0.0)) * is_land_np

    # Normalize initial TFP A_i so Year-0 -> Year-1 Cobb-Douglas output equals initial GDP
    # (`gdp_np`) on populated land cells without an artificial Y0->Y1 jump.
    omega0_init = np.ones((nc,), dtype=np.float64)
    if suit_sum > 0.0 and k > 0:
        alpha_cd, beta_cd, gamma_cd = 0.30, 0.56, 0.14
        e_svc0 = np.maximum(np.sum(ecap_np / np.maximum(unit_cost0[None, :], 1.0e-4), axis=1), 1.0e-9)
        l_in0 = np.maximum(pop_np * 1.0e-9, 1.0e-12)
        k_in0 = np.maximum(cap_np, 1.0e-12)
        cd_base0 = np.power(k_in0, alpha_cd) * np.power(l_in0, beta_cd) * np.power(e_svc0, gamma_cd) * 1.35
        ar0 = np.clip(adapt_np / np.maximum(cap_np * 0.25 + gdp_np * 0.20, 1.0e-9), 0.0, 1.0)
        sa0 = 0.72 * (ar0 / (0.35 + ar0))
        lt0 = (1.0 - 0.45 * sa0) * (
            2.6e-3 * (np.maximum(t_c_est - 13.0, 0.0) ** 2) + 8.0e-4 * (np.maximum(13.0 - t_c_est, 0.0) ** 2)
        )
        omega0 = np.clip(np.exp(-lt0), 0.15, 1.0)
        omega0_init = np.where(is_land_np > 0.5, omega0, 1.0)
        active0 = (is_land_np > 0.5) & (pop_np > 1.0) & (cd_base0 > 1.0e-18)
        tfp_np = np.where(active0, np.clip(gdp_np / np.maximum(omega0 * cd_base0, 1.0e-18), 1.0e-3, 1.0e4), tfp_np)

    lev0 = default_national_policy_levers(k)
    lev0 = project_policy_levers(lev0, lev0)

    # Continuous cabinet preference / electoral-mandate traits [K, 3] (zero categorical archetypes).
    seed = int(getattr(cfg, "gemma_seed", 42))
    rng = np.random.default_rng(seed)
    p_b = _aggregate_to_nations_64(torch.as_tensor(pop_np), nation_np, k)
    y_b = _aggregate_to_nations_64(torch.as_tensor(gdp_np), nation_np, k)
    e_b = np.maximum(y_b * 18.0, 0.0)
    w_b = compute_bargaining_power_np(p_b, y_b, e_b, tuple(getattr(cfg, "power_weights", (0.50, 0.35, 0.15))))
    if k > 0:
        border_fric = 0.20 + 0.26 * rng.random(k)
        gdp_pc_init = (y_b * 1.0e12) / np.maximum(p_b, 1.0)
        u_draw = rng.uniform(-0.18, 0.18, size=(k, 3))
        h0 = np.clip(0.45 + 0.08 * np.tanh((gdp_pc_init - 900.0) / 800.0) + u_draw[:, 0], 0.12, 0.88)
        o0 = np.clip(0.52 - 0.55 * (border_fric - 0.33) + u_draw[:, 1], 0.12, 0.88)
        r0 = np.clip(0.46 + u_draw[:, 2], 0.12, 0.88)
        cab_traits = np.stack([h0, o0, r0], axis=1)
    else:
        border_fric = np.zeros((0,), dtype=np.float64)
        cab_traits = np.zeros((0, 3), dtype=np.float64)

    pr_wet_ref = np.clip(45.0 + 75.0 * np.exp(-0.5 * (lat_deg_np / 15.0) ** 2), 10.0, 220.0)
    pr_ext_ref = np.clip(120.0 + 200.0 * np.exp(-0.5 * (lat_deg_np / 18.0) ** 2), 40.0, 600.0)

    zero_f = torch.zeros((nc,), device=dev, dtype=dtype)
    acc = ClimateImpactAccumulator(
        t_air_sum_k=zero_f.clone(),
        precip_day_mm=zero_f.clone(),
        twb_day_max_c=torch.full((nc,), -40.0, device=dev, dtype=dtype),
        wet_days_ann=zero_f.clone(),
        extreme_pr_ann_mm=zero_f.clone(),
        heatwave_days_ann=zero_f.clone(),
        labor_eff_day_sum=zero_f.clone(),
        gpp_sum_kgc_m2=zero_f.clone(),
        root_wet_sum=zero_f.clone(),
        flood_excess_sum=zero_f.clone(),
        surge_excess_sum=zero_f.clone(),
        twb_ann_max_c=torch.full((nc,), -40.0, device=dev, dtype=dtype),
        net_toa_sum=zero_f.clone(),
        pm25_ugm3_sum=zero_f.clone(),
        precip_ann_mm=zero_f.clone(),
        evap_ann_mm=zero_f.clone(),
        aquifer_mm_sum=zero_f.clone(),
        river_storage_kg_sum=zero_f.clone(),
        river_q_sum=zero_f.clone(),
        sw_down_sum=zero_f.clone(),
        wind_cf_sum=zero_f.clone(),
    )

    og_nat_b = _aggregate_to_nations_64(torch.as_tensor(og_res_cell), nation_np, k)
    cl_nat_b = _aggregate_to_nations_64(torch.as_tensor(cl_res_cell), nation_np, k)
    init_age = np.tile(np.array([[0.34, 0.60, 0.06]], dtype=np.float64), (k, 1)) if k > 0 else np.zeros((0, 3), dtype=np.float64)
    init_pmix = np.tile(np.array([list(ENERGY_W0_DEFAULT)], dtype=np.float64), (k, 1)) if k > 0 else np.zeros((0, N_TECH), dtype=np.float64)
    fnat_pct0 = _aggregate_to_nations_64(torch.as_tensor(fnat_np * 100.0), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))

    state = SocioEconState(
        init_mode=init_mode,
        n_nations=k,
        nation_id=nation_id,
        nation_centroids_xyz=cent_xyz,
        nation_dist_km=dist_mat_km,
        policy_border_friction=border_fric,
        population=torch.as_tensor(pop_np, device=dev, dtype=dtype),
        capital=torch.as_tensor(cap_np, device=dev, dtype=dtype),
        tfp_base=torch.as_tensor(tfp_np, device=dev, dtype=dtype),
        adaptation_stock=torch.as_tensor(adapt_np, device=dev, dtype=dtype),
        gdp_cell=torch.as_tensor(gdp_np, device=dev, dtype=dtype),
        tfp_climate_mult=torch.as_tensor(omega0_init, device=dev, dtype=dtype),
        labor_eff_cell=torch.ones((nc,), device=dev, dtype=dtype),
        capital_disaster_depr=zero_f.clone(),
        ag_yield_cell=torch.as_tensor(np.maximum(fc_np * area_np * 3.0e-10, 0.0), device=dev, dtype=dtype),
        f_crop_cell=torch.as_tensor(fc_np, device=dev, dtype=dtype),
        f_pasture_cell=torch.as_tensor(fp_np, device=dev, dtype=dtype),
        f_nat_cell=torch.as_tensor(fnat_np, device=dev, dtype=dtype),
        f_lake_cell=torch.as_tensor(fl_np, device=dev, dtype=dtype),
        f_irrig_cell=torch.as_tensor(fi_np, device=dev, dtype=dtype),
        n_fert_cell=torch.as_tensor(nf_np, device=dev, dtype=dtype),
        energy_cap_cell=torch.as_tensor(ecap_np, device=dev, dtype=dtype),
        tech_cum_deploy=q_cum0,
        tech_unit_cost=unit_cost0,
        fossil_reserve_coal_pgc=float(np.sum(cl_res_cell)),
        fossil_reserve_oilgas_pgc=float(np.sum(og_res_cell)),
        pr_wetdays_ref=torch.as_tensor(pr_wet_ref, device=dev, dtype=dtype),
        pr_ext_ref_mm=torch.as_tensor(pr_ext_ref, device=dev, dtype=dtype),
        river_q_ref_m3s=torch.as_tensor(river_q_base0, device=dev, dtype=dtype),
        niche_suitability=torch.as_tensor(suit_raw, device=dev, dtype=dtype),
        emis_co2_cell_kgc_m2s=zero_f.clone(),
        emis_so4_cell_kgm2s=zero_f.clone(),
        emis_bc_cell_kgm2s=zero_f.clone(),
        emis_oc_cell_kgm2s=zero_f.clone(),
        emis_ndep_cell_kgn_m2s=zero_f.clone(),
        f_solar_pv_cell=torch.as_tensor(pv_area0, device=dev, dtype=dtype),
        coast_flag_cell=torch.as_tensor(coast_flag, device=dev, dtype=dtype),
        wind_cf_base_cell=torch.as_tensor(wind_cf_base0, device=dev, dtype=dtype),
        river_q_base_cell=torch.as_tensor(river_q_base0, device=dev, dtype=dtype),
        hydro_site_fac_cell=torch.as_tensor(hydro_site_np, device=dev, dtype=dtype),
        oilgas_reserve_cell_pgc=torch.as_tensor(og_res_cell, device=dev, dtype=dtype),
        coal_reserve_cell_pgc=torch.as_tensor(cl_res_cell, device=dev, dtype=dtype),
        bargaining_power_w=w_b,
        nation_pop=p_b,
        nation_gdp=y_b,
        nation_energy_ej=e_b,
        nation_co2_pgc_yr=np.zeros((k,), dtype=np.float64),
        nation_ndc_compliance=np.ones((k,), dtype=np.float64),
        nation_defection_penalty=np.zeros((k,), dtype=np.float64),
        nation_food_inflation=np.zeros((k,), dtype=np.float64),
        nation_energy_inflation=np.zeros((k,), dtype=np.float64),
        nation_consumer_inflation=np.full((k,), 0.02, dtype=np.float64),
        nation_debt_to_gdp=np.full((k,), 0.35, dtype=np.float64),
        nation_fiscal_balance=np.zeros((k,), dtype=np.float64),
        nation_unemployment_rate=np.full((k,), 0.055, dtype=np.float64),
        nation_public_health_index=np.full((k,), 78.0, dtype=np.float64),
        nation_pm25_ugm3=np.full((k,), 8.0, dtype=np.float64),
        nation_food_supply_idx=np.full((k,), 105.0, dtype=np.float64),
        nation_water_security_index=np.full((k,), 84.0, dtype=np.float64),
        nation_forest_cover_pct=fnat_pct0,
        nation_trade_loss_pct=np.full((k,), 0.3, dtype=np.float64),
        nation_poverty_rate_pct=np.full((k,), 28.0, dtype=np.float64),
        nation_age_shares=init_age,
        nation_old_age_dep=np.full((k,), 0.10, dtype=np.float64),
        nation_pop_growth_pct=np.full((k,), 1.0, dtype=np.float64),
        nation_oilgas_reserve_pgc=og_nat_b,
        nation_coal_reserve_pgc=cl_nat_b,
        nation_fuel_trade_balance_tusd=np.zeros((k,), dtype=np.float64),
        nation_net_transfer_tusd=np.zeros((k,), dtype=np.float64),
        nation_power_mix_shares=init_pmix,
        nation_solar_cf_rel=np.ones((k,), dtype=np.float64),
        nation_wind_cf_rel=np.ones((k,), dtype=np.float64),
        nation_hydro_cf_rel=np.ones((k,), dtype=np.float64),
        nation_nuclear_cf_rel=np.ones((k,), dtype=np.float64),
        nation_solar_pv_area_pct=np.zeros((k,), dtype=np.float64),
        nation_vre_curtail_loss_pct=np.zeros((k,), dtype=np.float64),
        nation_grid_perf_index=np.full((k,), 100.0, dtype=np.float64),
        nation_bloc_leader_id=np.arange(k, dtype=np.int64),
        nation_market_integration=np.zeros((k,), dtype=np.float64),
        nation_biofuel_ej_yr=np.zeros((k,), dtype=np.float64),
        nation_effective_ctax=np.zeros((k,), dtype=np.float64),
        nation_effective_desulf=np.full((k,), 0.05, dtype=np.float64),
        dominant_bloc_leader_id=0,
        dominant_bloc_power_share=(1.0 / max(k, 1)),
        mean_market_integration=0.0,
        mean_bilateral_tariff=0.05,
        global_trust=0.45,
        cabinet_traits=cab_traits,
        cabinet_memory=[[] for _ in range(k)],
        institutional_findings=[{} for _ in range(k)],
        voter_approval=np.full((k,), 0.62, dtype=np.float64),
        levers=clone_policy_levers(lev0),
        prev_levers=clone_policy_levers(lev0),
        accum=acc,
        history_nation={
            "gdp_growth": [[] for _ in range(k)],
            "food_inflation": [[] for _ in range(k)],
            "energy_inflation": [[] for _ in range(k)],
            "consumer_inflation": [[] for _ in range(k)],
            "disaster_depr": [[] for _ in range(k)],
            "heatwave_days": [[] for _ in range(k)],
            "heat_labor_loss": [[] for _ in range(k)],
            "public_health_index": [[] for _ in range(k)],
            "water_security_index": [[] for _ in range(k)],
            "workforce_capacity_index": [[] for _ in range(k)],
            "food_supply_idx": [[] for _ in range(k)],
            "unemployment_rate": [[] for _ in range(k)],
            "poverty_rate_pct": [[] for _ in range(k)],
            "old_age_dep": [[] for _ in range(k)],
            "pop_growth_pct": [[] for _ in range(k)],
            "debt_to_gdp": [[] for _ in range(k)],
            "fiscal_balance": [[] for _ in range(k)],
            "trade_loss_pct": [[] for _ in range(k)],
            "grid_perf_index": [[] for _ in range(k)],
            "approval": [[0.62] for _ in range(k)],
        },
        history_observatory=_init_observatory_archive(k),
        governance_meta={
            "backend": str(getattr(cfg, "governance_mode", "heuristic")),
            "seed": seed,
            "fossil_basin_mode": basin_mode,
        },
    )
    # Seed initial industrial emissions (tiny 1850 baseline) cleanly
    _update_emissions_from_state(state, mesh, step_dt_yr=0.0)
    return state


def _update_emissions_from_state(
    state: SocioEconState,
    mesh: Any,
    *,
    step_dt_yr: float,
    apply_reserve_depletion: bool = False,
) -> None:
    """Compute exact carbon/nitrogen/aerosol spatial fluxes from energy capital & policy levers."""
    nc = int(mesh.n_cells)
    dev = state.population.device
    dtype = state.population.dtype
    k = state.n_nations
    if k == 0 or float(state.population.sum().item() if dev.type == "cpu" else _to_cpu64(state.population).sum().item()) <= 0.0:
        state.emis_co2_cell_kgc_m2s.zero_()
        state.emis_so4_cell_kgm2s.zero_()
        state.emis_bc_cell_kgm2s.zero_()
        state.emis_oc_cell_kgm2s.zero_()
        state.emis_ndep_cell_kgn_m2s.zero_()
        state.emis_co2_glob_pgc_yr = 0.0
        state.emis_ch4_glob_tgyr = 0.0
        state.emis_n2o_glob_tgn_yr = 0.0
        return

    nation_np = _to_cpu64(state.nation_id).to(torch.int64).numpy()
    ecap_np = _coerce_energy_cap_6(np.maximum(_to_cpu64(state.energy_cap_cell).numpy(), 0.0))  # [nc, 6]
    area_np = np.maximum(_to_cpu64(mesh.area_cell).numpy(), 1.0)
    valid = nation_np >= 0

    # Carbon price shifts short-run dispatch away from coal toward gas & clean capacity
    ctax_cell = np.zeros((nc,), dtype=np.float64)
    desulf_cell = np.zeros((nc,), dtype=np.float64)
    sub_clean_cell = np.zeros((nc,), dtype=np.float64)
    sub_fos_cell = np.zeros((nc,), dtype=np.float64)
    if k > 0:
        eff_ctax_b = state.nation_effective_ctax if state.nation_effective_ctax.shape[0] == k else state.levers.carbon_tax_usd_tco2
        eff_des_b = state.nation_effective_desulf if state.nation_effective_desulf.shape[0] == k else state.levers.desulfurization_rate
        ctax_cell[valid] = eff_ctax_b[nation_np[valid]]
        desulf_cell[valid] = eff_des_b[nation_np[valid]]
        sub_clean_cell[valid] = state.levers.clean_subsidy_rate[nation_np[valid]]
        sub_fos_cell[valid] = state.levers.fossil_subsidy_rate[nation_np[valid]]

    # Energy service output per unit capital [EJ / (yr * T_USD)], damped if fossil reserves become scarce
    disp = np.zeros((nc, N_TECH), dtype=np.float64)
    cost = np.maximum(_coerce_tech_vec_6(state.tech_unit_cost, TECH_BASE_COST_TUSD_PER_EJ), 1.0e-4)
    coal_disp_fac = np.exp(-ctax_cell / 95.0 + 0.35 * sub_fos_cell)
    gas_disp_fac = np.exp(-ctax_cell / 190.0 + 0.20 * sub_fos_cell)
    clean_disp_fac = 1.0 + 0.55 * sub_clean_cell

    # Smooth scarcity throttling when remaining reserves are low (< 50 Pg C)
    coal_scarc = min(1.0, max(0.0, state.fossil_reserve_coal_pgc / 50.0))
    gas_scarc = min(1.0, max(0.0, state.fossil_reserve_oilgas_pgc / 50.0))

    disp[:, 0] = (ecap_np[:, 0] / cost[0]) * coal_disp_fac * coal_scarc
    disp[:, 1] = (ecap_np[:, 1] / cost[1]) * gas_disp_fac * gas_scarc
    disp[:, 2] = (ecap_np[:, 2] / cost[2]) * clean_disp_fac
    disp[:, 3] = (ecap_np[:, 3] / cost[3]) * clean_disp_fac
    disp[:, 4] = (ecap_np[:, 4] / cost[4]) * clean_disp_fac
    disp[:, 5] = (ecap_np[:, 5] / cost[5]) * (1.0 + 0.35 * sub_clean_cell)
    disp[~valid, :] = 0.0

    # Compute raw CO2 emissions [Pg C / yr] per cell (vectorized)
    coal_pgc_raw = disp[:, 0] * CO2_INTENSITY_PGC_PER_EJ[0]
    gas_pgc_raw = disp[:, 1] * CO2_INTENSITY_PGC_PER_EJ[1]
    clean_pgc = np.zeros((nc,), dtype=np.float64)
    for _jc in range(2, N_TECH):
        clean_pgc += disp[:, _jc] * CO2_INTENSITY_PGC_PER_EJ[_jc]

    if apply_reserve_depletion and step_dt_yr > 0.0:
        coal_tot = float(np.sum(coal_pgc_raw)) * step_dt_yr
        gas_tot = float(np.sum(gas_pgc_raw)) * step_dt_yr
        if coal_tot > state.fossil_reserve_coal_pgc and coal_tot > 0.0:
            s_c = max(0.0, state.fossil_reserve_coal_pgc / coal_tot)
            coal_pgc_raw *= s_c
            disp[:, 0] *= s_c
            state.fossil_reserve_coal_pgc = 0.0
        else:
            state.fossil_reserve_coal_pgc = max(0.0, state.fossil_reserve_coal_pgc - coal_tot)

        if gas_tot > state.fossil_reserve_oilgas_pgc and gas_tot > 0.0:
            s_g = max(0.0, state.fossil_reserve_oilgas_pgc / gas_tot)
            gas_pgc_raw *= s_g
            disp[:, 1] *= s_g
            state.fossil_reserve_oilgas_pgc = 0.0
        else:
            state.fossil_reserve_oilgas_pgc = max(0.0, state.fossil_reserve_oilgas_pgc - gas_tot)

        # Proportionally deplete nation-level geological reserves while keeping sum == global reserve
        for _res_attr, _tot_g, _glob_r, _cell_attr in (
            ("nation_coal_reserve_pgc", coal_tot, state.fossil_reserve_coal_pgc, "coal_reserve_cell_pgc"),
            ("nation_oilgas_reserve_pgc", gas_tot, state.fossil_reserve_oilgas_pgc, "oilgas_reserve_cell_pgc"),
        ):
            _arr_n = np.maximum(np.asarray(getattr(state, _res_attr, np.zeros((k,))), dtype=np.float64), 0.0)
            if _arr_n.size == k and float(np.sum(_arr_n)) > 1.0e-12:
                _arr_n = np.maximum(0.0, _arr_n * (_glob_r / float(np.sum(_arr_n))))
                setattr(state, _res_attr, _arr_n)
            _cell_r = getattr(state, _cell_attr, None)
            if _cell_r is not None:
                _cn = np.maximum(_to_cpu64(_cell_r).numpy(), 0.0)
                if float(np.sum(_cn)) > 1.0e-12:
                    _cn = _cn * (_glob_r / float(np.sum(_cn)))
                    setattr(state, _cell_attr, torch.as_tensor(_cn, device=dev, dtype=dtype))

    co2_c_pgc_yr = coal_pgc_raw + gas_pgc_raw + clean_pgc
    ch4_c_tgyr = np.zeros((nc,), dtype=np.float64)
    n2o_c_tgnyr = np.zeros((nc,), dtype=np.float64)
    so2_c_tgyr = np.zeros((nc,), dtype=np.float64)
    bc_c_tgyr = np.zeros((nc,), dtype=np.float64)
    oc_c_tgyr = np.zeros((nc,), dtype=np.float64)
    for j in range(N_TECH):
        ch4_c_tgyr += disp[:, j] * CH4_INTENSITY_TGYR_PER_EJ[j]
        n2o_c_tgnyr += disp[:, j] * N2O_INTENSITY_TGN_PER_EJ[j]
        so2_c_tgyr += disp[:, j] * SO2_INTENSITY_TG_PER_EJ[j] * (1.0 - desulf_cell)
        bc_c_tgyr += disp[:, j] * BC_INTENSITY_TG_PER_EJ[j] * (1.0 - 0.5 * desulf_cell)
        oc_c_tgyr += disp[:, j] * OC_INTENSITY_TG_PER_EJ[j] * (1.0 - 0.35 * desulf_cell)

    # Exact float64 cell flux conversions:
    # 1 Pg C / yr = 1e12 kg C / (SEC_PER_YEAR s) -> flux [kg C m^-2 s^-1]
    pgc_yr_to_flux = (1.0e12 / SEC_PER_YEAR) / area_np
    tg_yr_to_flux = (1.0e9 / SEC_PER_YEAR) / area_np
    so2_to_so4 = 0.65 * (96.06 / 64.06)

    co2_flux = co2_c_pgc_yr * pgc_yr_to_flux
    so4_flux = so2_c_tgyr * so2_to_so4 * tg_yr_to_flux
    bc_flux = bc_c_tgyr * tg_yr_to_flux
    oc_flux = oc_c_tgyr * tg_yr_to_flux
    ndep_flux = (0.55 * so4_flux + 1.40 * oc_flux) + state.n_fert_cell.detach().cpu().to(torch.float64).numpy() * 0.25

    state.emis_co2_cell_kgc_m2s.copy_(torch.as_tensor(co2_flux, device=dev, dtype=dtype))
    state.emis_so4_cell_kgm2s.copy_(torch.as_tensor(so4_flux, device=dev, dtype=dtype))
    state.emis_bc_cell_kgm2s.copy_(torch.as_tensor(bc_flux, device=dev, dtype=dtype))
    state.emis_oc_cell_kgm2s.copy_(torch.as_tensor(oc_flux, device=dev, dtype=dtype))
    state.emis_ndep_cell_kgn_m2s.copy_(torch.as_tensor(ndep_flux, device=dev, dtype=dtype))

    # Nation & global exact float64 sums
    state.emis_co2_glob_pgc_yr = float(np.sum(co2_c_pgc_yr))
    state.emis_ch4_glob_tgyr = float(np.sum(ch4_c_tgyr))
    state.emis_n2o_glob_tgn_yr = float(np.sum(n2o_c_tgnyr))
    if apply_reserve_depletion and step_dt_yr > 0.0:
        state.c_anthro_cum_pgc += state.emis_co2_glob_pgc_yr * step_dt_yr
        ndep_tot_tgn_yr = float(np.sum(ndep_flux * area_np)) * (SEC_PER_YEAR * 1.0e-9)
        state.n_anthro_cum_tgn += ndep_tot_tgn_yr * step_dt_yr
    e_cell_ej = np.sum(disp, axis=1)
    state.nation_energy_ej = _aggregate_to_nations_64(torch.as_tensor(e_cell_ej), nation_np, k)
    state.nation_co2_pgc_yr = _aggregate_to_nations_64(torch.as_tensor(co2_c_pgc_yr), nation_np, k)
    state.bargaining_power_w = compute_bargaining_power_np(
        state.nation_pop,
        state.nation_gdp,
        state.nation_energy_ej,
        tuple(state.governance_meta.get("power_weights", (0.50, 0.35, 0.15))),
    )


def accumulate_socioecon_step(
    state: SocioEconState,
    *,
    t_air_k: torch.Tensor,
    pres_sfc_pa: torch.Tensor,
    qv_sfc: torch.Tensor,
    precip_rate_kgm2s: torch.Tensor,
    dt: float,
    gpp_cell_umol: torch.Tensor | None = None,
    w_root_cell: torch.Tensor | None = None,
    s_root_cap_cell: torch.Tensor | None = None,
    river_discharge_m3s: torch.Tensor | None = None,
    wind_sfc_ms: torch.Tensor | None = None,
    co2_ppmv: float | None = None,
    ch4_ppbv: float | None = None,
    n2o_ppbv: float | None = None,
    net_toa_cell: torch.Tensor | None = None,
    pm25_sfc_ugm3: torch.Tensor | None = None,
    evap_rate_kgm2s: torch.Tensor | None = None,
    w_aquifer_mm: torch.Tensor | None = None,
    river_storage_kg: torch.Tensor | None = None,
    sw_sfc_down_wm2: torch.Tensor | None = None,
) -> None:
    """Zero-sync vectorized GPU climate/hazard step accumulation for annual HESM update."""
    acc = state.accum
    if acc is None:
        return
    dev = acc.t_air_sum_k.device
    dt_f = max(float(dt), 1.0)
    t_k = t_air_k.to(device=dev, dtype=acc.t_air_sum_k.dtype)
    p_pa = torch.clamp(pres_sfc_pa.to(device=dev, dtype=t_k.dtype), min=1000.0)
    qv = torch.clamp(qv_sfc.to(device=dev, dtype=t_k.dtype), min=1.0e-7)
    pr_mm = torch.clamp(precip_rate_kgm2s.to(device=dev, dtype=t_k.dtype), min=0.0) * dt_f

    # Saturation vapor pressure & wet-bulb temperature (AOBA HESM Eq. H.6)
    tc = t_k - 273.15
    es_pa = 611.2 * torch.exp(17.67 * tc / torch.clamp(tc + 243.5, min=20.0))
    e_pa = (qv * p_pa) / torch.clamp(0.622 + 0.378 * qv, min=0.1)
    rh_pct = torch.clamp(100.0 * e_pa / torch.clamp(es_pa, min=10.0), min=5.0, max=100.0)
    twb_c = compute_wetbulb_stull_c(tc, rh_pct)

    acc.t_air_sum_k = acc.t_air_sum_k + t_k
    acc.precip_day_mm = acc.precip_day_mm + pr_mm
    if acc.precip_ann_mm is None:
        acc.precip_ann_mm = torch.zeros_like(acc.t_air_sum_k)
    acc.precip_ann_mm = acc.precip_ann_mm + pr_mm
    if evap_rate_kgm2s is not None:
        if acc.evap_ann_mm is None:
            acc.evap_ann_mm = torch.zeros_like(acc.t_air_sum_k)
        acc.evap_ann_mm = acc.evap_ann_mm + torch.clamp(evap_rate_kgm2s.to(device=dev, dtype=t_k.dtype), min=0.0) * dt_f
        acc.evap_obs_steps += 1
    if w_aquifer_mm is not None or river_storage_kg is not None:
        if acc.aquifer_mm_sum is None:
            acc.aquifer_mm_sum = torch.zeros_like(acc.t_air_sum_k)
        if acc.river_storage_kg_sum is None:
            acc.river_storage_kg_sum = torch.zeros_like(acc.t_air_sum_k)
        if w_aquifer_mm is not None:
            acc.aquifer_mm_sum = acc.aquifer_mm_sum + torch.clamp(w_aquifer_mm.to(device=dev, dtype=t_k.dtype), min=0.0)
        if river_storage_kg is not None:
            acc.river_storage_kg_sum = acc.river_storage_kg_sum + torch.clamp(river_storage_kg.to(device=dev, dtype=t_k.dtype), min=0.0)
        acc.water_obs_steps += 1
    if sw_sfc_down_wm2 is not None:
        if acc.sw_down_sum is None:
            acc.sw_down_sum = torch.zeros_like(acc.t_air_sum_k)
        acc.sw_down_sum = acc.sw_down_sum + torch.clamp(sw_sfc_down_wm2.to(device=dev, dtype=t_k.dtype), min=0.0, max=1400.0)
        acc.sw_obs_steps += 1
    acc.twb_day_max_c = torch.maximum(acc.twb_day_max_c, twb_c)
    if acc.twb_ann_max_c is not None:
        acc.twb_ann_max_c = torch.maximum(acc.twb_ann_max_c, twb_c)
    if net_toa_cell is not None and acc.net_toa_sum is not None:
        acc.net_toa_sum = acc.net_toa_sum + net_toa_cell.to(device=dev, dtype=t_k.dtype)
    if pm25_sfc_ugm3 is not None:
        if acc.pm25_ugm3_sum is None:
            acc.pm25_ugm3_sum = torch.zeros_like(acc.t_air_sum_k)
        acc.pm25_ugm3_sum = acc.pm25_ugm3_sum + torch.clamp(pm25_sfc_ugm3.to(device=dev, dtype=t_k.dtype), min=0.0, max=500.0)
    if co2_ppmv is not None or ch4_ppbv is not None or n2o_ppbv is not None:
        tg = dict(state.governance_meta.get("_latest_trace_gas", {}))
        if co2_ppmv is not None:
            tg["co2_ppmv"] = float(co2_ppmv)
        if ch4_ppbv is not None:
            tg["ch4_ppbv"] = float(ch4_ppbv)
        if n2o_ppbv is not None:
            tg["n2o_ppbv"] = float(n2o_ppbv)
        state.governance_meta["_latest_trace_gas"] = tg
    acc.step_count_ann += 1
    acc.day_time_sec += dt_f

    if gpp_cell_umol is not None:
        # umol CO2 m^-2 s^-1 -> kg C m^-2 integrated over dt
        gpp_kgc = torch.clamp(gpp_cell_umol.to(device=dev, dtype=t_k.dtype), min=0.0) * (12.011e-9 * dt_f)
        acc.gpp_sum_kgc_m2 = acc.gpp_sum_kgc_m2 + gpp_kgc

    if w_root_cell is not None and s_root_cap_cell is not None:
        rw = torch.clamp(w_root_cell.to(device=dev, dtype=t_k.dtype) / torch.clamp(s_root_cap_cell.to(device=dev, dtype=t_k.dtype), min=1.0), 0.0, 1.0)
        acc.root_wet_sum = acc.root_wet_sum + rw
    else:
        acc.root_wet_sum = acc.root_wet_sum + 0.55

    if river_discharge_m3s is not None:
        q_riv = torch.clamp(river_discharge_m3s.to(device=dev, dtype=t_k.dtype), min=0.0)
        flood_ex = torch.clamp((q_riv / torch.clamp(state.river_q_ref_m3s, min=10.0)) - 2.0, min=0.0, max=10.0)
        acc.flood_excess_sum = acc.flood_excess_sum + flood_ex
        if acc.river_q_sum is None:
            acc.river_q_sum = torch.zeros_like(acc.t_air_sum_k)
        acc.river_q_sum = acc.river_q_sum + q_riv
        acc.river_obs_steps += 1

    if wind_sfc_ms is not None:
        wspd = torch.clamp(wind_sfc_ms.to(device=dev, dtype=t_k.dtype), min=0.0)
        surge_ex = torch.clamp(wspd - 22.0, min=0.0, max=50.0) * 0.08
        acc.surge_excess_sum = acc.surge_excess_sum + surge_ex
        # Normalized hub-height cubic wind turbine power curve (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s)
        u_hub = 1.28 * wspd
        cf_w = torch.clamp((u_hub - 3.0) / 9.0, min=0.0, max=1.0).pow(3) * (u_hub < 25.0).to(t_k.dtype)
        if acc.wind_cf_sum is None:
            acc.wind_cf_sum = torch.zeros_like(acc.t_air_sum_k)
        acc.wind_cf_sum = acc.wind_cf_sum + cf_w
        acc.wind_obs_steps += 1

    # Daily boundary rollup (when accumulated >= 1 solar day)
    if acc.day_time_sec >= C.SECONDS_PER_DAY - 1.0e-3:
        is_wet = (acc.precip_day_mm > 1.0).to(t_k.dtype)
        ext_mm = torch.clamp(acc.precip_day_mm - 20.0, min=0.0)
        is_hw = (acc.twb_day_max_c > 30.0).to(t_k.dtype)
        # Sherwood & Huber (2010) effective outdoor labor capability logistic
        l_day = torch.sigmoid((30.0 - acc.twb_day_max_c) / 1.6)
        acc.wet_days_ann = acc.wet_days_ann + is_wet
        acc.extreme_pr_ann_mm = acc.extreme_pr_ann_mm + ext_mm
        acc.heatwave_days_ann = acc.heatwave_days_ann + is_hw
        acc.labor_eff_day_sum = acc.labor_eff_day_sum + l_day
        acc.day_count_ann += 1
        acc.day_time_sec = 0.0
        acc.precip_day_mm.zero_()
        acc.twb_day_max_c.fill_(-40.0)


def _init_critical_mineral_endowments(state: SocioEconState) -> None:
    """Lazily initialize map-free deterministic geological mineral endowments [K, 5] [Mt]."""
    k = int(state.n_nations)
    if k <= 0:
        state.mineral_res = np.zeros((0, N_MINERALS), dtype=np.float64)
        state.mineral_stock = np.zeros((0, N_MINERALS), dtype=np.float64)
        state.mineral_recycling_rate = np.zeros((0,), dtype=np.float64)
        state.mineral_scarcity_mult = np.zeros((0,), dtype=np.float64)
        state.mineral_retired_waste_mt = np.zeros((N_MINERALS,), dtype=np.float64)
        state.mineral_mass_init_mt = np.zeros((N_MINERALS,), dtype=np.float64)
        return
    # Map-free spherical-harmonic geological variance over nation centroid unit vectors
    if isinstance(state.nation_centroids_xyz, torch.Tensor) and int(state.nation_centroids_xyz.shape[0]) == k:
        xyz = _to_cpu64(state.nation_centroids_xyz).numpy()
    else:
        ang = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
        xyz = np.stack([np.cos(ang), np.sin(ang), np.sin(2.0 * ang) * 0.5], axis=1)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    res = np.zeros((k, N_MINERALS), dtype=np.float64)
    for m in range(N_MINERALS):
        phase = 1.15 * float(m + 1)
        w_m = np.maximum(
            0.08,
            0.55 + 0.45 * np.sin((2.1 + 0.4 * m) * x + phase) * np.cos((1.7 + 0.3 * m) * y - (1.9 - 0.2 * m) * z),
        )
        # Mild crustal heterogeneity (concentrated deposits for Li, Co, REE)
        if m in (1, 3, 4):
            w_m = np.power(w_m, 2.2)
        res[:, m] = MINERAL_RESERVE_INIT_MT[m] * (w_m / max(float(np.sum(w_m)), 1.0e-12))
    state.mineral_res = res
    state.mineral_stock = np.zeros((k, N_MINERALS), dtype=np.float64)
    state.mineral_recycling_rate = np.full((k,), MINERAL_RECYCLING_INIT, dtype=np.float64)
    state.mineral_scarcity_mult = np.ones((k,), dtype=np.float64)
    state.mineral_retired_waste_mt = np.zeros((N_MINERALS,), dtype=np.float64)
    state.mineral_mass_init_mt = np.sum(res, axis=0).copy()


def step_hesm_livestock(
    state: SocioEconState,
    *,
    crop_yield_k: np.ndarray,
    f_pasture_cell: np.ndarray | torch.Tensor,
    area_cell: np.ndarray | torch.Tensor,
    dt_yr: float = 1.0,
    rd_stock_k: np.ndarray | None = None,
    abate_rate_k: np.ndarray | None = None,
) -> dict[str, Any]:
    """Advance endogenous ruminant/monogastric livestock demand with exact DMI C/N closure.

    Income-driven dietary transition splits demand across grazing ruminants and grain-fed
    monogastrics, enforces Dry Matter Intake balance per nation and globally
    (Wolf et al., 2017; Chang et al., 2021):
        F_DMI_C == F_prod_C + F_resp_CO2 + F_ent_CH4 + F_man_CH4 + F_man_to_soil_C
        F_DMI_N == F_prod_N + F_man_to_soil_N
    and couples livestock_methane_abate_rate cleanly into enteric/manure CH4 emissions.
    """
    k = int(state.n_nations)
    dev = state.population.device
    dtype = state.population.dtype
    nc = int(state.population.numel())
    dt_y = max(float(dt_yr), 1.0e-4)

    if k <= 0 or nc <= 0:
        state.livestock_ch4_tgyr = 0.0
        state.livestock_dmi_c_balance_err = 0.0
        state.livestock_dmi_n_balance_err = 0.0
        state.livestock_feed_grain_demand_k = np.zeros((0,), dtype=np.float64)
        return {
            "f_dmi_c_kgyr": 0.0,
            "f_prod_c_kgyr": 0.0,
            "f_resp_co2_kgyr": 0.0,
            "f_ent_ch4_kgyr": 0.0,
            "f_man_ch4_kgyr": 0.0,
            "f_man_soil_c_kgyr": 0.0,
            "f_dmi_n_kgyr": 0.0,
            "f_prod_n_kgyr": 0.0,
            "f_man_soil_n_kgyr": 0.0,
            "ch4_tgyr": 0.0,
            "dmi_c_balance_err": 0.0,
            "dmi_n_balance_err": 0.0,
            "feed_grain_demand_k": np.zeros((0,), dtype=np.float64),
            "f_prod_c_by_nation_kgyr": np.zeros((0,), dtype=np.float64),
        }

    fp_np = (
        np.clip(_to_cpu64(f_pasture_cell).numpy(), 0.0, 1.0)
        if isinstance(f_pasture_cell, torch.Tensor)
        else np.clip(np.asarray(f_pasture_cell, dtype=np.float64), 0.0, 1.0)
    )
    area_np = (
        np.maximum(_to_cpu64(area_cell).numpy(), 1.0)
        if isinstance(area_cell, torch.Tensor)
        else np.maximum(np.asarray(area_cell, dtype=np.float64), 1.0)
    )
    nation_np = _to_cpu64(state.nation_id).to(torch.int64).numpy()
    pop_cell = np.maximum(_to_cpu64(state.population).numpy(), 0.0)
    p_b = (
        np.maximum(np.asarray(state.nation_pop, dtype=np.float64), 0.0)
        if state.nation_pop.shape[0] == k
        else _aggregate_to_nations_64(state.population, nation_np, k)
    )
    y_b = (
        np.maximum(np.asarray(state.nation_gdp, dtype=np.float64), 0.0)
        if state.nation_gdp.shape[0] == k
        else _aggregate_to_nations_64(state.gdp_cell, nation_np, k)
    )
    y_pc_kusd_b = np.where(p_b > 1.0, (y_b * 1.0e12) / np.maximum(p_b, 1.0) * 1.0e-3, 0.5)

    # R&D-driven feed-conversion efficiency improvement (Chang et al., 2021)
    if rd_stock_k is not None and np.asarray(rd_stock_k).size == k:
        rd_b = np.clip(np.asarray(rd_stock_k, dtype=np.float64), 0.0, 0.25)
    else:
        rd_arr = getattr(state.levers, "rd_innovation_rate", None)
        rd_b = np.clip(np.asarray(rd_arr, dtype=np.float64), 0.0, 0.25) if (rd_arr is not None and rd_arr.size == k) else np.full((k,), 0.015, dtype=np.float64)

    if abate_rate_k is not None and np.asarray(abate_rate_k).size == k:
        abate_b = np.clip(np.asarray(abate_rate_k, dtype=np.float64), 0.0, 0.85)
    else:
        ab_arr = getattr(state.levers, "livestock_methane_abate_rate", None)
        abate_b = np.clip(np.asarray(ab_arr, dtype=np.float64), 0.0, 0.85) if (ab_arr is not None and ab_arr.size == k) else np.zeros((k,), dtype=np.float64)

    crop_k = np.maximum(np.asarray(crop_yield_k, dtype=np.float64), 0.0)
    if crop_k.size != k:
        crop_k = np.zeros((k,), dtype=np.float64)

    # Income-driven animal-protein demand [kg C person^-1 yr^-1] & ruminant/monogastric split
    inc_sat_prod = y_pc_kusd_b / (y_pc_kusd_b + 10.0)
    inc_sat_fce = y_pc_kusd_b / (y_pc_kusd_b + 12.0)
    prod_pc_c_b = 2.5 + 14.0 * inc_sat_prod
    rum_share_b = 0.62 - 0.22 * inc_sat_fce
    mono_share_b = 1.0 - rum_share_b

    # Feed conversion efficiencies [kg product C / kg DMI C]
    fce_rum_b = np.clip(0.045 + 0.055 * inc_sat_fce + 0.18 * rd_b, 0.04, 0.14)
    fce_mono_b = np.clip(0.160 + 0.100 * inc_sat_fce + 0.25 * rd_b, 0.15, 0.35)

    # Pasture area [m^2] per nation and available crop carbon [kg C yr^-1] (1 Mt food eq = 4.5e8 kg C)
    food_unit_to_kgc = 4.5e8
    past_area_cell = fp_np * area_np
    past_area_b = np.zeros((k,), dtype=np.float64)
    valid = nation_np >= 0
    if valid.any():
        np.add.at(past_area_b, nation_np[valid], past_area_cell[valid])

    dmi_rum_dem_b = (p_b * prod_pc_c_b * rum_share_b) / fce_rum_b
    dmi_rum_cap_b = past_area_b * 0.25  # Sustainable pasture roughage cap [kg C m^-2 yr^-1]
    dmi_rum_b = np.where(past_area_b > 1.0, np.minimum(dmi_rum_dem_b, dmi_rum_cap_b), 0.0)

    dmi_mono_dem_b = (p_b * prod_pc_c_b * mono_share_b) / fce_mono_b
    crop_avail_c_b = crop_k * food_unit_to_kgc
    dmi_mono_b = np.minimum(dmi_mono_dem_b, 0.45 * crop_avail_c_b)
    feed_grain_demand_k = dmi_mono_b / food_unit_to_kgc

    # Exact Dry Matter Intake carbon partitioning per nation (Wolf et al., 2017):
    # methane abatement redirects saved C into aerobic respiration CO2 (exact closure).
    f_ent_ch4_r = 0.042 * (1.0 - abate_b)
    f_man_ch4_r = 0.008 * (1.0 - abate_b)
    f_man_soil_r = 0.34
    f_resp_r = 1.0 - fce_rum_b - f_ent_ch4_r - f_man_ch4_r - f_man_soil_r

    f_ent_ch4_m = 0.004 * (1.0 - abate_b)
    f_man_ch4_m = 0.012 * (1.0 - abate_b)
    f_man_soil_m = 0.28
    f_resp_m = 1.0 - fce_mono_b - f_ent_ch4_m - f_man_ch4_m - f_man_soil_m

    f_dmi_c_b = dmi_rum_b + dmi_mono_b
    f_prod_c_b = dmi_rum_b * fce_rum_b + dmi_mono_b * fce_mono_b
    f_ent_ch4_c_b = dmi_rum_b * f_ent_ch4_r + dmi_mono_b * f_ent_ch4_m
    f_man_ch4_c_b = dmi_rum_b * f_man_ch4_r + dmi_mono_b * f_man_ch4_m
    f_man_soil_c_b = dmi_rum_b * f_man_soil_r + dmi_mono_b * f_man_soil_m
    f_resp_c_b = dmi_rum_b * f_resp_r + dmi_mono_b * f_resp_m

    f_dmi_c_tot = float(np.sum(f_dmi_c_b))
    f_prod_c_tot = float(np.sum(f_prod_c_b))
    f_resp_c_tot = float(np.sum(f_resp_c_b))
    f_ent_ch4_tot = float(np.sum(f_ent_ch4_c_b))
    f_man_ch4_tot = float(np.sum(f_man_ch4_c_b))
    f_man_soil_c_tot = float(np.sum(f_man_soil_c_b))
    c_rhs_tot = f_prod_c_tot + f_resp_c_tot + f_ent_ch4_tot + f_man_ch4_tot + f_man_soil_c_tot
    c_bal_err = abs(f_dmi_c_tot - c_rhs_tot) / max(f_dmi_c_tot, 1.0e-30)

    # Exact Dry Matter Intake nitrogen partitioning per nation (C:N feed ratios 28 & 18)
    dmi_n_rum_b = dmi_rum_b / 28.0
    dmi_n_mono_b = dmi_mono_b / 18.0
    f_dmi_n_b = dmi_n_rum_b + dmi_n_mono_b
    f_prod_n_r = np.clip(fce_rum_b * 1.45, 0.05, 0.25)
    f_prod_n_m = np.clip(fce_mono_b * 1.35, 0.15, 0.45)
    f_prod_n_b = dmi_n_rum_b * f_prod_n_r + dmi_n_mono_b * f_prod_n_m
    f_man_soil_n_b = f_dmi_n_b - f_prod_n_b

    f_dmi_n_tot = float(np.sum(f_dmi_n_b))
    f_prod_n_tot = float(np.sum(f_prod_n_b))
    f_man_soil_n_tot = float(np.sum(f_man_soil_n_b))
    n_bal_err = abs(f_dmi_n_tot - (f_prod_n_tot + f_man_soil_n_tot)) / max(f_dmi_n_tot, 1.0e-30)

    # CH4 carbon [kg C yr^-1] -> Tg CH4 yr^-1
    ch4_tgyr = (f_ent_ch4_tot + f_man_ch4_tot) * (16.043 / 12.011) * 1.0e-9

    # Distribute standing livestock biomass [kg C m^-2] and manure C/N fluxes [kg m^-2 s^-1]
    prev_rum = (
        _to_cpu64(state.livestock_rum).numpy()
        if (state.livestock_rum is not None and int(state.livestock_rum.numel()) == nc)
        else np.zeros((nc,), dtype=np.float64)
    )
    prev_mono = (
        _to_cpu64(state.livestock_mono).numpy()
        if (state.livestock_mono is not None and int(state.livestock_mono.numel()) == nc)
        else np.zeros((nc,), dtype=np.float64)
    )
    target_rum_cell = np.zeros((nc,), dtype=np.float64)
    target_mono_cell = np.zeros((nc,), dtype=np.float64)
    manure_c_cell = np.zeros((nc,), dtype=np.float64)
    manure_n_cell = np.zeros((nc,), dtype=np.float64)
    inv_sec_yr = 1.0 / SEC_PER_YEAR

    for b in range(k):
        mask_b = nation_np == b
        if not np.any(mask_b):
            continue
        wp_b = past_area_cell[mask_b]
        sp_b = float(np.sum(wp_b))
        w_rum = (wp_b / sp_b) if sp_b > 1.0e-12 else (area_np[mask_b] / max(float(np.sum(area_np[mask_b])), 1.0))

        wm_b = pop_cell[mask_b]
        sm_b = float(np.sum(wm_b))
        w_mono = (wm_b / sm_b) if sm_b > 1.0e-12 else (area_np[mask_b] / max(float(np.sum(area_np[mask_b])), 1.0))

        # Standing biomass target proportional to annual intake (~0.35 yr ruminant, ~0.18 yr monogastric turnover)
        target_rum_cell[mask_b] = (0.35 * dmi_rum_b[b] * w_rum) / area_np[mask_b]
        target_mono_cell[mask_b] = (0.18 * dmi_mono_b[b] * w_mono) / area_np[mask_b]

        mc_b = (
            dmi_rum_b[b] * f_man_soil_r * w_rum
            + dmi_mono_b[b] * f_man_soil_m * w_mono
        ) * (inv_sec_yr / area_np[mask_b])
        mn_b = (
            dmi_n_rum_b[b] * (1.0 - f_prod_n_r[b]) * w_rum
            + dmi_n_mono_b[b] * (1.0 - f_prod_n_m[b]) * w_mono
        ) * (inv_sec_yr / area_np[mask_b])
        manure_c_cell[mask_b] = mc_b
        manure_n_cell[mask_b] = mn_b

    # Exact exponential relaxation (unconditionally stable, avoids Forward Euler)
    a_rum = -math.expm1(-dt_y / 2.5)
    a_mono = -math.expm1(-dt_y / 1.0)
    rum_next = np.maximum(prev_rum + a_rum * (target_rum_cell - prev_rum), 0.0)
    mono_next = np.maximum(prev_mono + a_mono * (target_mono_cell - prev_mono), 0.0)

    state.livestock_rum = torch.as_tensor(rum_next, device=dev, dtype=dtype)
    state.livestock_mono = torch.as_tensor(mono_next, device=dev, dtype=dtype)
    state.livestock_ch4_tgyr = float(ch4_tgyr)
    state.livestock_manure_c_cell = torch.as_tensor(manure_c_cell, device=dev, dtype=dtype)
    state.livestock_manure_n_cell = torch.as_tensor(manure_n_cell, device=dev, dtype=dtype)
    state.livestock_feed_grain_demand_k = feed_grain_demand_k
    state.livestock_dmi_c_balance_err = float(c_bal_err)
    state.livestock_dmi_n_balance_err = float(n_bal_err)

    return {
        "f_dmi_c_kgyr": f_dmi_c_tot,
        "f_prod_c_kgyr": f_prod_c_tot,
        "f_resp_co2_kgyr": f_resp_c_tot,
        "f_ent_ch4_kgyr": f_ent_ch4_tot,
        "f_man_ch4_kgyr": f_man_ch4_tot,
        "f_man_soil_c_kgyr": f_man_soil_c_tot,
        "f_dmi_n_kgyr": f_dmi_n_tot,
        "f_prod_n_kgyr": f_prod_n_tot,
        "f_man_soil_n_kgyr": f_man_soil_n_tot,
        "ch4_tgyr": float(ch4_tgyr),
        "dmi_c_balance_err": float(c_bal_err),
        "dmi_n_balance_err": float(n_bal_err),
        "feed_grain_demand_k": feed_grain_demand_k,
        "f_prod_c_by_nation_kgyr": f_prod_c_b,
    }


def solve_gravity_trade_4sector(
    tech_prod_ks: np.ndarray,
    unit_cost_ks: np.ndarray,
    dist_km_kk: np.ndarray,
    tariff_kk_s: np.ndarray,
    *,
    theta_s: tuple[float, ...] = (4.0, 6.0, 4.5, 3.5),
    n_mr_iter: int = 20,
    exp_share_ks: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve O(K^2) 4-sector Eaton-Kortum (2002) & Anderson-van Wincoop (2003) gravity trade.

    Parameters
    ----------
    tech_prod_ks : ndarray [4, K]
        Sectoral Ricardian technology/productivity levels T_i^{(s)} > 0.
    unit_cost_ks : ndarray [4, K]
        Sectoral input unit costs c_i^{(s)} > 0.
    dist_km_kk : ndarray [K, K]
        Pairwise geodesic distances [km] between nations.
    tariff_kk_s : ndarray [4, K, K] or [K, K]
        Bilateral ad-valorem tariff/barrier wedge tau_{ni}^{(s)} >= 0 (importer n, exporter i).

    Returns
    -------
    trade_share_ks : ndarray [4, K, K] float64
        Bilateral trade expenditure shares pi_{ni}^{(s)} with exact row sums == 1.0.
    sector_price_idx : ndarray [4, K] float64
        Consumer price indices P_n^{(s)} reflecting multilateral trade barriers.
    """
    t_arr = np.maximum(np.asarray(tech_prod_ks, dtype=np.float64), 1.0e-12)
    c_arr = np.maximum(np.asarray(unit_cost_ks, dtype=np.float64), 1.0e-12)
    n_sec = int(t_arr.shape[0])
    k = int(t_arr.shape[1]) if t_arr.ndim == 2 else 0
    if k <= 0:
        return np.zeros((n_sec, 0, 0), dtype=np.float64), np.zeros((n_sec, 0), dtype=np.float64)

    dist = np.maximum(np.asarray(dist_km_kk, dtype=np.float64), 0.0)
    tar_in = np.asarray(tariff_kk_s, dtype=np.float64)
    if tar_in.ndim == 2:
        tar = np.broadcast_to(tar_in[None, :, :], (n_sec, k, k)).copy()
    else:
        tar = tar_in.copy()
    tar = np.maximum(tar, 0.0)

    alpha_dist = (0.28, 0.22, 0.16, 0.14)
    pi_out = np.zeros((n_sec, k, k), dtype=np.float64)
    p_idx_out = np.zeros((n_sec, k), dtype=np.float64)

    for s in range(n_sec):
        th = max(float(theta_s[s] if s < len(theta_s) else 4.0), 1.0)
        a_d = float(alpha_dist[s] if s < len(alpha_dist) else 0.20)
        d_mat = 1.0 + a_d * (dist / 5000.0)
        np.fill_diagonal(d_mat, 1.0)
        tau_s = tar[s].copy()
        np.fill_diagonal(tau_s, 0.0)
        wedge = np.maximum(d_mat * (1.0 + tau_s), 1.0)

        t_s = t_arr[s]
        c_s = c_arr[s]
        # Log-space stabilized Eaton-Kortum kernel: T_i * (c_i * d_{ni} * (1 + tau_{ni}))^-theta_s
        log_k = np.log(t_s)[None, :] - th * (np.log(c_s)[None, :] + np.log(wedge))
        # Exact price index P_n^{(s)} = (sum_m exp(log_k[n, m]))^(-1/theta_s)
        l_max = np.max(log_k, axis=1)
        sum_exp = np.sum(np.exp(log_k - l_max[:, None]), axis=1)
        log_sum = l_max + np.log(np.maximum(sum_exp, 1.0e-300))
        p_idx_out[s] = np.exp(-log_sum / th)

        # Anderson & van Wincoop (2003) fixed-point multilateral resistance normalization
        if exp_share_ks is not None and np.asarray(exp_share_ks).shape == (n_sec, k):
            y_sh = np.maximum(np.asarray(exp_share_ks[s], dtype=np.float64), 1.0e-12)
        else:
            y_sh = t_s.copy()
        y_sh = y_sh / max(float(np.sum(y_sh)), 1.0e-12)

        mr_in = np.ones((k,), dtype=np.float64)
        mr_out = np.ones((k,), dtype=np.float64)
        w_pow = np.power(wedge, -th)
        for _ in range(max(1, int(n_mr_iter))):
            mr_in_new = np.power(
                np.maximum(w_pow @ (y_sh * np.power(np.maximum(mr_out, 1.0e-12), th)), 1.0e-300),
                -1.0 / th,
            )
            mr_out_new = np.power(
                np.maximum(w_pow.T @ (y_sh * np.power(np.maximum(mr_in_new, 1.0e-12), th)), 1.0e-300),
                -1.0 / th,
            )
            # Geometric-mean gauge normalization eliminates arbitrary multiplicative scaling drift
            g_out = math.exp(float(np.mean(np.log(np.maximum(mr_out_new, 1.0e-300)))))
            mr_out = mr_out_new / max(g_out, 1.0e-300)
            mr_in = mr_in_new * g_out

        # Bilateral trade shares with exact row sums == 1.0
        log_w = log_k + th * np.log(np.maximum(mr_out, 1.0e-300))[None, :]
        lw_max = np.max(log_w, axis=1)
        w_norm = np.exp(log_w - lw_max[:, None])
        row_s = np.sum(w_norm, axis=1, keepdims=True)
        pi_s = w_norm / np.maximum(row_s, 1.0e-300)
        for n in range(k):
            idx_m = int(np.argmax(pi_s[n]))
            pi_s[n, idx_m] = max(0.0, 1.0 - float(np.sum(pi_s[n]) - pi_s[n, idx_m]))
        pi_out[s] = pi_s

    return pi_out, p_idx_out


def step_critical_minerals(
    state: SocioEconState,
    delta_cap_ej_yr_k6: np.ndarray,
    cap_ej_yr_k6: np.ndarray,
    *,
    dt_yr: float = 1.0,
    recycle_invest_k: np.ndarray | None = None,
    trade_share_minerals: np.ndarray | None = None,
) -> dict[str, Any]:
    """Advance critical mineral reserves, urban-mine stocks, EOL recycling & scarcity premiums.

    Tracks 5 mineral classes (Cu, Li, Ni, Co, REE) with exact global mass conservation
    (Shi et al., 2025):
        sum_b (mineral_res[b, m] + mineral_stock[b, m]) + mineral_retired_waste_mt[m] == init[m]
    """
    k = int(state.n_nations)
    dt_y = max(float(dt_yr), 1.0e-4)
    if k <= 0:
        return {
            "mineral_mass_rel_err": 0.0,
            "extracted_mt": np.zeros((N_MINERALS,), dtype=np.float64),
            "recycled_mt": np.zeros((N_MINERALS,), dtype=np.float64),
            "waste_mt": np.zeros((N_MINERALS,), dtype=np.float64),
            "scarcity_mult_k": np.zeros((0,), dtype=np.float64),
            "recycling_rate_k": np.zeros((0,), dtype=np.float64),
            "res_remaining_frac_m": np.ones((N_MINERALS,), dtype=np.float64),
        }

    if (
        state.mineral_res is None
        or state.mineral_stock is None
        or state.mineral_recycling_rate is None
        or state.mineral_scarcity_mult is None
        or state.mineral_mass_init_mt is None
        or state.mineral_retired_waste_mt is None
        or state.mineral_res.shape != (k, N_MINERALS)
        or state.mineral_stock.shape != (k, N_MINERALS)
    ):
        _init_critical_mineral_endowments(state)

    res_prev = np.maximum(np.asarray(state.mineral_res, dtype=np.float64), 0.0)
    stock_prev = np.maximum(np.asarray(state.mineral_stock, dtype=np.float64), 0.0)
    rho_prev = np.clip(np.asarray(state.mineral_recycling_rate, dtype=np.float64), 0.05, 0.90)
    waste_prev = np.maximum(np.asarray(state.mineral_retired_waste_mt, dtype=np.float64), 0.0)
    init_m = np.maximum(np.asarray(state.mineral_mass_init_mt, dtype=np.float64), 1.0e-12)

    if recycle_invest_k is not None and np.asarray(recycle_invest_k).size == k:
        r_inv = np.clip(np.asarray(recycle_invest_k, dtype=np.float64), 0.0, 0.05)
    else:
        r_arr = getattr(state.levers, "mineral_recycling_invest_rate", None)
        r_inv = np.clip(np.asarray(r_arr, dtype=np.float64), 0.0, 0.05) if (r_arr is not None and r_arr.size == k) else np.zeros((k,), dtype=np.float64)

    # Exponential EOL recycling rate adaptation (no Forward Euler)
    rho_target = np.clip(0.18 + 14.0 * r_inv, 0.05, 0.90)
    a_rho = -math.expm1(-dt_y / 6.0)
    rho_next = np.clip(rho_prev + a_rho * (rho_target - rho_prev), 0.05, 0.90)

    # Equipment EOL retirement -> recycled scrap + non-recycled retired waste
    f_ret = -math.expm1(-dt_y / MINERAL_ASSET_LIFETIME_YR)
    retired_bm = stock_prev * f_ret
    recycled_bm = retired_bm * rho_next[:, None]
    waste_bm = retired_bm - recycled_bm
    stock_rem = stock_prev - retired_bm

    # Stoichiometric mineral demand for new capacity additions [Mt]
    dcap_pos = np.maximum(_coerce_energy_weights_6(np.asarray(delta_cap_ej_yr_k6, dtype=np.float64)), 0.0)
    if dcap_pos.shape != (k, N_TECH):
        dcap_pos = np.zeros((k, N_TECH), dtype=np.float64)
    demand_bm = dcap_pos @ MINERAL_INTENSITY_MT_PER_EJYR

    recyc_used_bm = np.minimum(recycled_bm, demand_bm)
    excess_recyc_bm = recycled_bm - recyc_used_bm
    net_dem_bm = np.maximum(demand_bm - recyc_used_bm, 0.0)

    # Bilateral mineral trade matrix [K, K] (row sums == 1.0)
    if trade_share_minerals is not None and np.asarray(trade_share_minerals).shape == (k, k):
        pi_min = np.maximum(np.asarray(trade_share_minerals, dtype=np.float64), 0.0)
        rs = np.sum(pi_min, axis=1, keepdims=True)
        pi_min = np.where(rs > 1.0e-12, pi_min / np.maximum(rs, 1.0e-12), np.eye(k, dtype=np.float64))
    else:
        res_tot_i = np.sum(res_prev, axis=1)
        s_r = float(np.sum(res_tot_i))
        w_sup = (res_tot_i / s_r) if s_r > 1.0e-12 else np.full((k,), 1.0 / k, dtype=np.float64)
        pi_min = np.tile(w_sup[None, :], (k, 1))

    # Annual mining capacity & reserve-limited extraction
    mine_cap_bm = res_prev * (0.08 * min(dt_y, 5.0))
    req_ext_bm = pi_min.T @ net_dem_bm
    ext_bm = np.minimum(req_ext_bm, np.minimum(mine_cap_bm, res_prev))
    fill_bm = np.where(req_ext_bm > 1.0e-18, ext_bm / np.maximum(req_ext_bm, 1.0e-18), 1.0)
    recv_bm = np.zeros_like(net_dem_bm)
    for m in range(N_MINERALS):
        recv_bm[:, m] = (pi_min * fill_bm[None, :, m]) @ net_dem_bm[:, m]
        # Exact mass reconciliation between extracted and received primary mineral mass
        ext_tot_m = float(np.sum(ext_bm[:, m]))
        rec_tot_m = float(np.sum(recv_bm[:, m]))
        if ext_tot_m > 0.0:
            im = int(np.argmax(recv_bm[:, m]))
            recv_bm[im, m] = max(0.0, recv_bm[im, m] + (ext_tot_m - rec_tot_m))

    res_next = np.maximum(res_prev - ext_bm, 0.0)
    stock_next = stock_rem + recyc_used_bm + recv_bm + excess_recyc_bm
    waste_next = waste_prev + np.sum(waste_bm, axis=0)

    tot_now_m = np.sum(res_next + stock_next, axis=0) + waste_next
    rel_err_m = np.abs(tot_now_m - init_m) / init_m
    mass_rel_err = float(np.max(rel_err_m))

    # Endogenous scarcity cost premium multiplier >= 1.0
    res_frac_m = np.sum(res_next, axis=0) / init_m
    tight_glob = float(np.mean(np.maximum(0.0, 0.65 - res_frac_m) / 0.65))
    res_prem = float(np.mean(1.0 / np.maximum(res_frac_m, 0.05) - 1.0)) * 0.08
    sup_tot_bm = recyc_used_bm + recv_bm
    def_frac_bm = np.where(
        demand_bm > 1.0e-12,
        np.maximum(demand_bm - sup_tot_bm, 0.0) / np.maximum(demand_bm, 1.0e-12),
        0.0,
    )
    scarc_mult_k = 1.0 + np.clip(res_prem + 1.8 * np.max(def_frac_bm, axis=1) + 0.35 * tight_glob, 0.0, 4.0)

    state.mineral_res = res_next
    state.mineral_stock = stock_next
    state.mineral_recycling_rate = rho_next
    state.mineral_scarcity_mult = scarc_mult_k
    state.mineral_retired_waste_mt = waste_next

    return {
        "mineral_mass_rel_err": mass_rel_err,
        "extracted_mt": np.sum(ext_bm, axis=0),
        "recycled_mt": np.sum(recycled_bm, axis=0),
        "waste_mt": waste_next.copy(),
        "scarcity_mult_k": scarc_mult_k.copy(),
        "recycling_rate_k": rho_next.copy(),
        "res_remaining_frac_m": res_frac_m.copy(),
    }


def step_socioecon_annual(
    state: SocioEconState,
    mesh: Any,
    cfg: Any,
    *,
    dt_yr: float = 1.0,
    f_lake_cell: torch.Tensor | None = None,
    governance_callback: Any = None,
    enable_hesm_fisheries: bool | None = None,
    enable_hesm_livestock: bool | None = None,
    enable_bilateral_trade_minerals: bool | None = None,
    enable_deep_groundwater_dams: bool | None = None,
    fish_catch_by_nation_kgc_yr: np.ndarray | None = None,
    fish_wastewater_n_cell_kgn_m2s: torch.Tensor | np.ndarray | None = None,
    dam_hydro_cap_factor_cell: torch.Tensor | np.ndarray | None = None,
    gw_pumping_cost_mult_cell: torch.Tensor | np.ndarray | None = None,
    transboundary_water_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance annual socioeconomics, four non-retracted climate damage channels, migration, & governance.

    Strict float64 conservation on all global & national sums (population migration, land simplex,
    bargaining power sum == 1, fossil reserves >= 0, C/N accounting). Returns summary diagnostics.
    """
    nc = int(mesh.n_cells)
    dev = state.population.device
    dtype = state.population.dtype
    k = state.n_nations
    dt_y = max(float(dt_yr), 1.0e-4)

    use_fish = bool(getattr(cfg, "enable_hesm_fisheries", False)) if enable_hesm_fisheries is None else bool(enable_hesm_fisheries)
    use_live = bool(getattr(cfg, "enable_hesm_livestock", False)) if enable_hesm_livestock is None else bool(enable_hesm_livestock)
    use_trade_min = (
        bool(getattr(cfg, "enable_bilateral_trade_minerals", False))
        if enable_bilateral_trade_minerals is None
        else bool(enable_bilateral_trade_minerals)
    )
    use_gw_dams = (
        bool(getattr(cfg, "enable_deep_groundwater_dams", False))
        if enable_deep_groundwater_dams is None
        else bool(enable_deep_groundwater_dams)
    )

    area_np = np.maximum(_to_cpu64(mesh.area_cell).numpy(), 1.0)
    is_land_np = (_to_cpu64(mesh.surf_type).numpy() == SURF_LAND).astype(np.float64)
    nation_np = _to_cpu64(state.nation_id).to(torch.int64).numpy()
    valid = nation_np >= 0

    if k == 0 or int(np.sum(valid)) == 0:
        state.annual_year_count += 1
        return {"ok": True, "n_nations": 0, "global_pop": 0.0, "global_gdp_tusd": 0.0}

    # 1. Extract & reset annual climate impact accumulators safely via two-stage CPU transfer
    acc = state.accum
    if acc is not None and acc.step_count_ann > 0:
        n_st = float(max(acc.step_count_ann, 1))
        n_dy = float(max(acc.day_count_ann, 1))
        ann_scale = 365.2425 / n_dy if acc.day_count_ann > 0 else 1.0
        t_ann_c = (_to_cpu64(acc.t_air_sum_k).numpy() / n_st) - 273.15
        wet_days = _to_cpu64(acc.wet_days_ann).numpy() * ann_scale
        ext_pr_mm = _to_cpu64(acc.extreme_pr_ann_mm).numpy() * ann_scale
        hw_days = _to_cpu64(acc.heatwave_days_ann).numpy() * ann_scale
        l_exp_raw = (
            _to_cpu64(acc.labor_eff_day_sum).numpy() / float(acc.day_count_ann)
            if acc.day_count_ann > 0
            else 1.0 / (1.0 + np.exp((t_ann_c - 30.0) / 2.5))
        )
        gpp_yr = _to_cpu64(acc.gpp_sum_kgc_m2).numpy() * (SEC_PER_YEAR / max(n_st * float(getattr(cfg, "dt_host", 720.0)), 1.0))
        root_wet = _to_cpu64(acc.root_wet_sum).numpy() / n_st
        flood_mean = _to_cpu64(acc.flood_excess_sum).numpy() / n_st
        surge_mean = _to_cpu64(acc.surge_excess_sum).numpy() / n_st
        twb_ann_max = (
            _to_cpu64(acc.twb_ann_max_c).numpy()
            if acc.twb_ann_max_c is not None
            else (t_ann_c - 3.0)
        )
        net_toa_cell_mean = (
            _to_cpu64(acc.net_toa_sum).numpy() / n_st
            if acc.net_toa_sum is not None
            else np.zeros((nc,), dtype=np.float64)
        )
        pm25_atm_mean = (
            _to_cpu64(acc.pm25_ugm3_sum).numpy() / n_st
            if acc.pm25_ugm3_sum is not None
            else np.zeros((nc,), dtype=np.float64)
        )
        pr_ann_mm = (
            _to_cpu64(acc.precip_ann_mm).numpy() * ann_scale
            if acc.precip_ann_mm is not None
            else np.full((nc,), 900.0, dtype=np.float64)
        )
        has_evap_obs = acc.evap_obs_steps > 0 and acc.evap_ann_mm is not None
        ev_ann_mm = (
            _to_cpu64(acc.evap_ann_mm).numpy() * ann_scale
            if has_evap_obs and acc.evap_ann_mm is not None
            else pr_ann_mm * 0.62
        )
        has_water_obs = acc.water_obs_steps > 0
        aq_mm_obs = (
            _to_cpu64(acc.aquifer_mm_sum).numpy() / float(max(acc.water_obs_steps, 1))
            if (has_water_obs and acc.aquifer_mm_sum is not None)
            else None
        )
        riv_stor_obs = (
            _to_cpu64(acc.river_storage_kg_sum).numpy() / float(max(acc.water_obs_steps, 1))
            if (has_water_obs and acc.river_storage_kg_sum is not None)
            else None
        )
        has_sw_obs = acc.sw_obs_steps > 0 and acc.sw_down_sum is not None
        sw_down_ann = (
            _to_cpu64(acc.sw_down_sum).numpy() / float(max(acc.sw_obs_steps, 1))
            if (has_sw_obs and acc.sw_down_sum is not None)
            else None
        )
        has_wind_obs = acc.wind_obs_steps > 0 and acc.wind_cf_sum is not None
        wind_cf_ann = (
            _to_cpu64(acc.wind_cf_sum).numpy() / float(max(acc.wind_obs_steps, 1))
            if (has_wind_obs and acc.wind_cf_sum is not None)
            else None
        )
        has_river_obs = acc.river_obs_steps > 0 and acc.river_q_sum is not None
        riv_q_ann = (
            _to_cpu64(acc.river_q_sum).numpy() / float(max(acc.river_obs_steps, 1))
            if (has_river_obs and acc.river_q_sum is not None)
            else None
        )

        # Reset annual accumulators
        acc.t_air_sum_k.zero_()
        acc.precip_day_mm.zero_()
        acc.twb_day_max_c.fill_(-40.0)
        if acc.twb_ann_max_c is not None:
            acc.twb_ann_max_c.fill_(-40.0)
        if acc.net_toa_sum is not None:
            acc.net_toa_sum.zero_()
        if acc.pm25_ugm3_sum is not None:
            acc.pm25_ugm3_sum.zero_()
        if acc.precip_ann_mm is not None:
            acc.precip_ann_mm.zero_()
        if acc.evap_ann_mm is not None:
            acc.evap_ann_mm.zero_()
        if acc.aquifer_mm_sum is not None:
            acc.aquifer_mm_sum.zero_()
        if acc.river_storage_kg_sum is not None:
            acc.river_storage_kg_sum.zero_()
        if acc.river_q_sum is not None:
            acc.river_q_sum.zero_()
        if acc.sw_down_sum is not None:
            acc.sw_down_sum.zero_()
        if acc.wind_cf_sum is not None:
            acc.wind_cf_sum.zero_()
        acc.water_obs_steps = 0
        acc.evap_obs_steps = 0
        acc.sw_obs_steps = 0
        acc.wind_obs_steps = 0
        acc.river_obs_steps = 0
        acc.wet_days_ann.zero_()
        acc.extreme_pr_ann_mm.zero_()
        acc.heatwave_days_ann.zero_()
        acc.labor_eff_day_sum.zero_()
        acc.gpp_sum_kgc_m2.zero_()
        acc.root_wet_sum.zero_()
        acc.flood_excess_sum.zero_()
        acc.surge_excess_sum.zero_()
        acc.step_count_ann = 0
        acc.day_count_ann = 0
        acc.day_time_sec = 0.0
    else:
        t_ann_c = np.full((nc,), 14.0, dtype=np.float64)
        wet_days = _to_cpu64(state.pr_wetdays_ref).numpy()
        ext_pr_mm = _to_cpu64(state.pr_ext_ref_mm).numpy()
        hw_days = np.zeros((nc,), dtype=np.float64)
        l_exp_raw = np.ones((nc,), dtype=np.float64)
        gpp_yr = np.full((nc,), 0.65, dtype=np.float64)
        root_wet = np.full((nc,), 0.60, dtype=np.float64)
        flood_mean = np.zeros((nc,), dtype=np.float64)
        surge_mean = np.zeros((nc,), dtype=np.float64)
        twb_ann_max = t_ann_c - 3.0
        net_toa_cell_mean = np.zeros((nc,), dtype=np.float64)
        pm25_atm_mean = np.zeros((nc,), dtype=np.float64)
        pr_ann_mm = np.full((nc,), 900.0, dtype=np.float64)
        ev_ann_mm = np.full((nc,), 560.0, dtype=np.float64)
        has_water_obs = False
        aq_mm_obs = None
        riv_stor_obs = None
        has_sw_obs = False
        sw_down_ann = None
        has_wind_obs = False
        wind_cf_ann = None
        has_river_obs = False
        riv_q_ann = None

    pop_np = np.maximum(_to_cpu64(state.population).numpy(), 0.0)
    cap_np = np.maximum(_to_cpu64(state.capital).numpy(), 0.0)
    tfp_np = np.maximum(_to_cpu64(state.tfp_base).numpy(), 0.05)
    adapt_np = np.maximum(_to_cpu64(state.adaptation_stock).numpy(), 0.0)
    ecap_np = _coerce_energy_cap_6(np.maximum(_to_cpu64(state.energy_cap_cell).numpy(), 0.0))
    fc_np = _to_cpu64(state.f_crop_cell).numpy()
    fp_np = _to_cpu64(state.f_pasture_cell).numpy()
    fl_prev = _to_cpu64(state.f_lake_cell).numpy()
    fnat_prev = np.maximum(1.0 - fl_prev - fc_np - fp_np, 0.0) * is_land_np
    fi_np = _to_cpu64(state.f_irrig_cell).numpy()
    suit_np = _to_cpu64(state.niche_suitability).numpy()
    coast_np = (
        _to_cpu64(state.coast_flag_cell).numpy()
        if state.coast_flag_cell is not None
        else np.zeros((nc,), dtype=np.float64)
    )
    hydro_site_np = (
        _to_cpu64(state.hydro_site_fac_cell).numpy()
        if state.hydro_site_fac_cell is not None
        else np.ones((nc,), dtype=np.float64)
    )
    wind_cf_base_np = (
        _to_cpu64(state.wind_cf_base_cell).numpy()
        if state.wind_cf_base_cell is not None
        else np.full((nc,), 0.24, dtype=np.float64)
    )
    riv_q_base_np = (
        _to_cpu64(state.river_q_base_cell).numpy()
        if state.river_q_base_cell is not None
        else _to_cpu64(state.river_q_ref_m3s).numpy()
    )

    # Adaptation protection ratio in [0, 0.72] from defensive capital per unit output
    gdp_prev = np.maximum(_to_cpu64(state.gdp_cell).numpy(), 1.0e-12)
    adapt_ratio = np.clip(adapt_np / np.maximum(cap_np * 0.25 + gdp_prev * 0.20, 1.0e-9), 0.0, 1.0)
    s_adapt = 0.72 * (adapt_ratio / (0.35 + adapt_ratio))

    # Helper for backward-compatible optional national lever arrays
    def _nat_lev(attr: str, default_v: float) -> np.ndarray:
        arr = getattr(state.levers, attr, None)
        if arr is None or int(arr.shape[0]) != k:
            return np.full((k,), default_v, dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    tau_inc_b = np.clip(_nat_lev("income_tax_rate", 0.18), 0.05, 0.50)
    tau_tar_b = np.clip(_nat_lev("import_tariff_rate", 0.05), 0.00, 0.35)
    tau_cap_b = np.clip(_nat_lev("tariff_cap_pledge", 0.35), 0.00, 0.35)
    u_soc_b = np.clip(_nat_lev("social_transfer_rate", 0.03), 0.00, 0.15)
    u_he_b = np.clip(_nat_lev("healthcare_education_rate", 0.04), 0.01, 0.15)
    u_rd_b = np.clip(_nat_lev("rd_innovation_rate", 0.015), 0.00, 0.08)
    phi_bio_b = np.clip(_nat_lev("biofuel_cropland_share", 0.02), 0.00, 0.60)
    align_str_b = np.clip(_nat_lev("policy_alignment_strength", 0.0), 0.00, 1.00)
    al_raw = getattr(state.levers, "align_with_nation_id", None)
    align_id_b = (
        np.asarray(al_raw, dtype=np.int64).copy()
        if (al_raw is not None and int(al_raw.shape[0]) == k)
        else np.full((k,), -1, dtype=np.int64)
    )

    # Combine atmospheric aerosol PM2.5 with local subgrid unscrubbed urban/industrial combustion plume
    # (reduced directly by pollution_scrubbing_mandate / desulfurization_rate).
    emis_pm_flux = (
        _to_cpu64(state.emis_so4_cell_kgm2s).numpy()
        + _to_cpu64(state.emis_bc_cell_kgm2s).numpy()
        + _to_cpu64(state.emis_oc_cell_kgm2s).numpy()
    )
    pop_dens_cell = pop_np / np.maximum(area_np * 1.0e-6, 1.0)
    urban_conc_fac = 1.0 + 0.35 * np.log1p(pop_dens_cell / 50.0)
    pm25_local = np.clip(emis_pm_flux * (1.0e9 / 2.2e-3) * urban_conc_fac, 0.0, 180.0)
    pm25_cell = np.clip(np.maximum(pm25_atm_mean, 4.0) + pm25_local, 2.0, 250.0)

    # --- Freshwater availability (aquifer + river channel + recharge vs irrigation & urban demand) ---
    fert_cell = np.zeros((nc,), dtype=np.float64)
    irrig_cell = np.zeros((nc,), dtype=np.float64)
    fert_cell[valid] = state.levers.fertilizer_intensity[nation_np[valid]]
    irrig_cell[valid] = state.levers.irrigation_intensity[nation_np[valid]]
    if has_water_obs and aq_mm_obs is not None:
        aq_mm = aq_mm_obs
        riv_mm = (riv_stor_obs / np.maximum(area_np, 1.0)) if riv_stor_obs is not None else np.zeros((nc,), dtype=np.float64)
        w_sup_mm = np.maximum(aq_mm - 15.0, 0.0) * 0.45 + riv_mm * 12.0 + pr_ann_mm * 0.22
        w_dem_mm = irrig_cell * np.maximum(fc_np, 0.01) * 550.0 + pop_dens_cell * 0.08 + 8.0
        water_avail_cell = np.clip(w_sup_mm / np.maximum(w_dem_mm, 1.0), 0.18, 1.0)
    else:
        aq_mm = np.clip(180.0 * root_wet, 15.0, 400.0)
        water_avail_cell = np.ones((nc,), dtype=np.float64)
    irrig_realized = irrig_cell * water_avail_cell

    # --- Channel (i) EEO-coupled agricultural yield + crop heat, waterlogging & deforestation sustainability ---
    wet_ref = np.maximum(_to_cpu64(state.pr_wetdays_ref).numpy(), 5.0)
    ext_ref = np.maximum(_to_cpu64(state.pr_ext_ref_mm).numpy(), 20.0)
    dwet_pos = np.maximum(wet_days - wet_ref, 0.0) / 365.2425
    dext_pos = np.maximum(ext_pr_mm - ext_ref, 0.0) / ext_ref

    moist_eff = np.clip(root_wet + 0.35 * irrig_realized * (1.0 - root_wet), 0.05, 1.0)
    fert_eff = 1.0 + 0.55 * (fert_cell / (0.35 + fert_cell))
    gpp_fac = np.clip(0.30 + 0.70 * (gpp_yr / 0.65), 0.10, 2.2)
    crop_temp_eff = np.exp(
        -(1.0 - 0.35 * s_adapt)
        * (0.0038 * (np.maximum(t_ann_c - 21.0, 0.0) ** 2) + 0.0065 * (np.maximum(twb_ann_max - 27.5, 0.0) ** 2))
    )
    crop_rain_eff = 1.0 / (1.0 + 0.12 * np.minimum(dext_pos, 3.0))
    # Severe deforestation/plantation monoculture (<28% natural cover) causes erosion & local microclimate drying loss
    land_sust_eff = 0.72 + 0.28 * np.clip(fnat_prev / 0.28, 0.0, 1.0)
    phi_bio_cell = np.zeros((nc,), dtype=np.float64)
    if valid.any():
        phi_bio_cell[valid] = phi_bio_b[nation_np[valid]]
    fc_food_cell = (1.0 - phi_bio_cell) * fc_np
    fc_bio_cell = phi_bio_cell * fc_np
    ag_area_m2 = area_np * (fc_food_cell + 0.35 * fp_np) * is_land_np
    crop_prod_fac = gpp_fac * moist_eff * fert_eff * crop_temp_eff * crop_rain_eff * land_sust_eff
    ag_yield_np = ag_area_m2 * 3.2e-10 * crop_prod_fac
    # Harvested bioenergy on biofuel-allocated cropland (Calvin et al., 2014; Searchinger et al., 2008)
    # Direct combustion is biogenic (fixed from atmospheric GPP); forest clearing emits woody CO2 via land_carbon.py.
    e_bio_cell = area_np * fc_bio_cell * is_land_np * BIOFUEL_YIELD_EJ_PER_M2_YR * crop_prod_fac

    # --- Channel (ii) Wet-bulb thermal stress & PM2.5 air-pollution effective labor supply ---
    l_wb_np = np.clip((1.0 - 0.55 * s_adapt) * l_exp_raw + 0.55 * s_adapt * np.maximum(l_exp_raw, 0.35), 0.08, 1.0)
    ap_labor_drag = np.clip(0.08 * np.log1p(np.maximum(pm25_cell - 8.0, 0.0) / 25.0), 0.0, 0.25)
    l_eff_np = np.clip(l_wb_np * (1.0 - ap_labor_drag), 0.08, 1.0)

    # --- Channel (iii) Contemporary TFP level multiplier Omega_i(t) (ZERO permanent growth-rate drift!) ---
    t_opt = 13.0
    dt_pos = np.maximum(t_ann_c - t_opt, 0.0)
    dt_neg = np.maximum(t_opt - t_ann_c, 0.0)
    loss_t = (1.0 - 0.45 * s_adapt) * (2.6e-3 * (dt_pos ** 2) + 8.0e-4 * (dt_neg ** 2))
    loss_p = 0.085 * dwet_pos + 0.045 * np.minimum(dext_pos, 3.0)
    omega_np = np.clip(1.0 / (1.0 + loss_t + loss_p), 0.15, 1.0)

    # --- Channel (iv) Direct river flood & coastal surge physical capital depreciation delta_clim(t) ---
    delta_clim = np.clip((1.0 - 0.65 * s_adapt) * (0.018 * flood_mean + 0.014 * surge_mean), 0.0, 0.25) * is_land_np

    # --- 1b. Latch Year-1 climate resource baselines on first live observation ---
    if has_wind_obs and wind_cf_ann is not None and not state.governance_meta.get("_wind_base_latched", False):
        wind_cf_base_np = np.clip(wind_cf_ann, 0.08, 0.65)
        state.wind_cf_base_cell = torch.as_tensor(wind_cf_base_np, device=dev, dtype=dtype)
        state.governance_meta["_wind_base_latched"] = True
    if has_river_obs and riv_q_ann is not None and not state.governance_meta.get("_river_base_latched", False):
        riv_q_base_np = np.maximum(riv_q_ann, 5.0)
        state.river_q_base_cell = torch.as_tensor(riv_q_base_np, device=dev, dtype=dtype)
        state.governance_meta["_river_base_latched"] = True

    # --- 1c. Realized 6-source power capacity factors (PV, Wind U^3, Hydro Q, Nuclear cooling) ---
    cost_now_e = np.maximum(_coerce_tech_vec_6(state.tech_unit_cost, TECH_BASE_COST_TUSD_PER_EJ), 1.0e-4)
    if has_sw_obs and sw_down_ann is not None:
        cf_solar_cell = np.clip((sw_down_ann / 195.0) * (1.0 - 0.0045 * np.maximum(t_ann_c - 25.0, 0.0)), 0.30, 1.45)
    else:
        cf_solar_cell = np.clip(1.0 - 0.0045 * np.maximum(t_ann_c - 25.0, 0.0), 0.70, 1.05)

    if has_wind_obs and wind_cf_ann is not None:
        cf_wind_cell = np.clip(wind_cf_ann / np.maximum(wind_cf_base_np, 0.08), 0.20, 1.55)
    else:
        cf_wind_cell = np.ones((nc,), dtype=np.float64)

    if has_river_obs and riv_q_ann is not None:
        cf_hydro_cell = np.clip(hydro_site_np * (riv_q_ann / np.maximum(riv_q_base_np, 5.0)), 0.10, 1.35)
        hydro_rel_cell = np.clip(riv_q_ann / np.maximum(riv_q_base_np, 5.0), 0.10, 1.30)
    else:
        cf_hydro_cell = np.clip(hydro_site_np, 0.50, 1.35)
        hydro_rel_cell = np.ones((nc,), dtype=np.float64)

    if use_gw_dams:
        if dam_hydro_cap_factor_cell is not None:
            dh_t = (
                dam_hydro_cap_factor_cell
                if isinstance(dam_hydro_cap_factor_cell, torch.Tensor)
                else torch.as_tensor(dam_hydro_cap_factor_cell, device=dev, dtype=dtype)
            )
            dh_np = np.clip(_to_cpu64(dh_t).numpy(), 0.10, 1.50)
            if dh_np.size == nc:
                cf_hydro_cell = np.clip(cf_hydro_cell * dh_np, 0.05, 1.50)
                hydro_rel_cell = np.clip(hydro_rel_cell * dh_np, 0.05, 1.50)
                state.dam_hydro_cap_factor_k = _aggregate_to_nations_64(
                    torch.as_tensor(dh_np), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0)
                )
        if gw_pumping_cost_mult_cell is not None:
            gw_t = (
                gw_pumping_cost_mult_cell
                if isinstance(gw_pumping_cost_mult_cell, torch.Tensor)
                else torch.as_tensor(gw_pumping_cost_mult_cell, device=dev, dtype=dtype)
            )
            gw_np = np.clip(_to_cpu64(gw_t).numpy(), 1.0, 10.0)
            if gw_np.size == nc:
                state.gw_pumping_cost_mult_k = _aggregate_to_nations_64(
                    torch.as_tensor(gw_np), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0)
                )
        if isinstance(transboundary_water_summary, dict):
            state.transboundary_water_summary = dict(transboundary_water_summary)

    # Nuclear thermodynamic cooling-water derating (van Vliet et al., 2012): inland drought+heat throttles output
    cf_nuclear_cell = np.clip(
        1.0
        - (1.0 - coast_np) * 0.35 * np.clip((t_ann_c - 22.0) / 10.0, 0.0, 1.0) * (1.0 - water_avail_cell)
        - 0.15 * np.clip((twb_ann_max - 29.0) / 5.0, 0.0, 1.0),
        0.45,
        1.0,
    )
    # Utility-scale solar PV ground-cover fraction (fed into surface.py albedo darkening!)
    cap_pv_ej = ecap_np[:, 2] / cost_now_e[2]
    f_pv_next = np.clip(cap_pv_ej * PV_AREA_M2_PER_EJ_YR / np.maximum(area_np, 1.0), 0.0, 0.45 * np.maximum(1.0 - fl_prev, 0.0)) * is_land_np

    # Effective energy dispatch across 6 power techs + dispatchable biofuel + VRE grid-firming (Sepulveda et al., 2018)
    w_prev_pre = state.bargaining_power_w if state.bargaining_power_w.shape[0] == k else np.full((k,), 1.0 / max(k, 1))
    root_b, bloc_power_w, sigma_mat = resolve_alignment_blocs(
        align_id_b,
        align_str_b,
        w_prev_pre,
        state.nation_ndc_compliance if state.nation_ndc_compliance.shape[0] == k else np.ones((k,), dtype=np.float64),
        tau_cap_b,
    )
    ctax_raw_b = np.asarray(state.levers.carbon_tax_usd_tco2, dtype=np.float64)
    desulf_raw_b = np.asarray(state.levers.desulfurization_rate, dtype=np.float64)
    ndc_raw_b = np.asarray(state.levers.ndc_target_frac, dtype=np.float64)
    ctax_eff_b = np.zeros((k,), dtype=np.float64)
    desulf_eff_b = np.zeros((k,), dtype=np.float64)
    ndc_eff_b = np.zeros((k,), dtype=np.float64)
    cbam_eff_b = np.zeros((k,), dtype=bool)
    tau_tar_base = np.zeros((k,), dtype=np.float64)
    for b in range(k):
        h = int(root_b[b])
        theta_h = float(align_str_b[b]) if h != b else 0.0
        if h != b:
            tau_tar_base[b] = (1.0 - theta_h) * float(tau_tar_b[b]) + theta_h * min(float(tau_tar_b[b]), float(tau_cap_b[h]))
        else:
            tau_tar_base[b] = (1.0 - 0.5 * float(align_str_b[b])) * float(tau_tar_b[b]) + 0.5 * float(align_str_b[b]) * min(float(tau_tar_b[b]), float(tau_cap_b[b]))
        ctax_eff_b[b] = (1.0 - 0.65 * theta_h) * float(ctax_raw_b[b]) + 0.65 * theta_h * float(ctax_raw_b[h])
        desulf_eff_b[b] = (1.0 - 0.65 * theta_h) * float(desulf_raw_b[b]) + 0.65 * theta_h * float(desulf_raw_b[h])
        ndc_eff_b[b] = (1.0 - 0.65 * theta_h) * float(ndc_raw_b[b]) + 0.65 * theta_h * float(ndc_raw_b[h])
        cbam_eff_b[b] = bool(state.levers.join_cbam[b]) or (theta_h >= 0.50 and bool(state.levers.join_cbam[h]))
    state.nation_effective_ctax = ctax_eff_b
    state.nation_effective_desulf = desulf_eff_b

    sub_clean_cell = np.zeros((nc,), dtype=np.float64)
    ctax_cell_pre = np.zeros((nc,), dtype=np.float64)
    sub_fos_cell = np.zeros((nc,), dtype=np.float64)
    if valid.any():
        sub_clean_cell[valid] = state.levers.clean_subsidy_rate[nation_np[valid]]
        ctax_cell_pre[valid] = ctax_eff_b[nation_np[valid]]
        sub_fos_cell[valid] = state.levers.fossil_subsidy_rate[nation_np[valid]]
    e_nom = ecap_np / cost_now_e[None, :]
    e_real = np.zeros_like(e_nom)
    e_real[:, 0] = e_nom[:, 0] * np.exp(-ctax_cell_pre / 110.0 + 0.25 * sub_fos_cell)
    e_real[:, 1] = e_nom[:, 1] * np.exp(-ctax_cell_pre / 210.0 + 0.15 * sub_fos_cell)
    e_real[:, 2] = e_nom[:, 2] * cf_solar_cell
    e_real[:, 3] = e_nom[:, 3] * cf_wind_cell
    e_real[:, 4] = e_nom[:, 4] * cf_hydro_cell
    e_real[:, 5] = e_nom[:, 5] * cf_nuclear_cell
    e_real[~valid, :] = 0.0
    e_tot_real = np.sum(e_real, axis=1) + e_bio_cell
    e_tot_nom = np.maximum(np.sum(e_nom, axis=1) + e_bio_cell, 1.0e-9)
    vre_share_cell = np.where(e_tot_real > 1.0e-12, (e_real[:, 2] + e_real[:, 3]) / np.maximum(e_tot_real, 1.0e-12), 0.0)
    vre_grid_eff = 1.0 / (1.0 + 0.38 * (np.maximum(vre_share_cell - (0.45 + 0.25 * sub_clean_cell), 0.0) ** 2))
    e_service = np.maximum(e_tot_real * vre_grid_eff, 1.0e-9)
    grid_perf_cell = np.clip(100.0 * (e_tot_real * vre_grid_eff) / e_tot_nom, 20.0, 140.0)
    e_bio_b = _aggregate_to_nations_64(torch.as_tensor(e_bio_cell), nation_np, k)
    state.nation_biofuel_ej_yr = e_bio_b

    # 2. Cobb-Douglas regional output with working-age cohort share (f_work / 0.60 == 1.0 at init)
    alpha, beta, gamma = 0.30, 0.56, 0.14
    age_prev_b = (
        np.asarray(state.nation_age_shares, dtype=np.float64).copy()
        if state.nation_age_shares.shape == (k, 3)
        else np.tile(np.array([[0.34, 0.60, 0.06]], dtype=np.float64), (k, 1))
    )
    work_age_cell = np.full((nc,), 1.0, dtype=np.float64)
    if valid.any():
        work_age_cell[valid] = np.clip(age_prev_b[nation_np[valid], 1] / 0.60, 0.55, 1.20)
    l_input = np.maximum(l_eff_np * work_age_cell * (pop_np * 1.0e-9), 1.0e-12)
    k_input = np.maximum(cap_np, 1.0e-12)
    gdp_raw = omega_np * tfp_np * np.power(k_input, alpha) * np.power(l_input, beta) * np.power(e_service, gamma) * 1.35 * is_land_np
    gdp_raw = np.where(pop_np > 1.0, gdp_raw, 0.0)

    # 3. Micro-founded bilateral alignment, CBAM Club, tariffs & Petrostate fuel trade rents
    w_prev = w_prev_pre
    club_weight = float(np.sum(w_prev[cbam_eff_b]))
    cbam_active = club_weight >= CLUB_QUORUM_WEIGHT
    state.cbam_active = cbam_active
    state.cbam_club_weight = club_weight

    sai_ban_weight = float(np.sum(w_prev[state.levers.sai_moratorium_vote]))
    state.sai_moratorium_active = sai_ban_weight >= SAI_MORATORIUM_QUORUM
    state.sai_moratorium_weight = sai_ban_weight

    # Continuous bilateral tariffs, foreign market integration & hegemonic bloc diagnostics
    tau_bilat = np.zeros((k, k), dtype=np.float64)
    mkt_integ_b = np.zeros((k,), dtype=np.float64)
    ext_tar_b = np.zeros((k,), dtype=np.float64)
    own_tar_b = np.zeros((k,), dtype=np.float64)
    if k > 1:
        for m in range(k):
            for b in range(k):
                if m != b:
                    tau_bilat[m, b] = (1.0 - float(sigma_mat[m, b])) * float(tau_tar_base[m])
        for b in range(k):
            for_w = max(1.0 - float(w_prev[b]), 1.0e-6)
            others = [m for m in range(k) if m != b]
            mkt_integ_b[b] = float(sum(float(w_prev[m]) * float(sigma_mat[b, m]) for m in others)) / for_w
            ext_tar_b[b] = float(sum(float(w_prev[m]) * float(tau_bilat[m, b]) for m in others)) / for_w
            own_tar_b[b] = float(sum(float(w_prev[m]) * float(tau_bilat[b, m]) for m in others)) / for_w
    mean_mkt_integ = float(np.sum(w_prev * mkt_integ_b))
    mean_tar = float(np.sum(w_prev * ext_tar_b))
    state.nation_bloc_leader_id = root_b
    state.nation_market_integration = mkt_integ_b
    state.dominant_bloc_leader_id = int(np.argmax(bloc_power_w)) if k > 0 else 0
    state.dominant_bloc_power_share = float(np.max(bloc_power_w)) if k > 0 else 1.0
    state.mean_market_integration = mean_mkt_integ
    state.mean_bilateral_tariff = mean_tar

    # Compute trailing emissions compliance vs effective (leader-harmonized) NDC pledge
    y_b_pre = _aggregate_to_nations_64(torch.as_tensor(gdp_raw), nation_np, k)
    e_base_b = np.maximum(y_b_pre * 0.012, 1.0e-4)
    actual_red = 1.0 - (state.nation_co2_pgc_yr / e_base_b)
    mean_comp_pre = float(np.sum(w_prev * state.nation_ndc_compliance))
    mean_fin = float(np.sum(w_prev * np.asarray(state.levers.climate_finance_rate, dtype=np.float64)))
    rogue_sai = bool(state.sai_moratorium_active and float(np.sum(np.maximum(state.levers.sai_so2_tg_yr, 0.0))) > 0.25)
    # Dual-use proliferation friction if nations rapidly build nuclear power under low global trust
    mean_nuc_inv = float(np.sum(w_prev * _coerce_energy_weights_6(state.levers.energy_invest_weights)[:, 5]))
    prolif_drag = 0.035 * max(0.0, mean_nuc_inv - 0.12) if state.global_trust < 0.42 else 0.0

    d_trust = (
        0.085 * (mean_mkt_integ - 0.25)
        + 0.045 * (mean_comp_pre - 0.70)
        + 1.8 * mean_fin
        + (0.025 if cbam_active else 0.0)
        - 0.34 * max(0.0, mean_tar - 0.08)
        - (0.14 if rogue_sai else 0.0)
        - prolif_drag
    )
    state.global_trust = float(np.clip(state.global_trust + d_trust * dt_y, 0.02, 0.98))

    retal_scale = 1.35 - 0.85 * mean_mkt_integ * state.global_trust
    enforce_scale = 0.25 + 0.90 * state.global_trust * (0.4 + 0.6 * mean_mkt_integ)

    defect_pen_b = np.zeros((k,), dtype=np.float64)
    for b in range(k):
        gap = max(0.0, float(ndc_eff_b[b]) - float(actual_red[b]))
        comp_b = max(0.0, min(1.0, 1.0 - gap))
        state.nation_ndc_compliance[b] = comp_b
        defect_pen_b[b] = enforce_scale * 0.025 * (1.0 - comp_b) * (1.0 - HEGEMON_PENALTY_SHIELD * float(w_prev[b]))
    state.nation_defection_penalty = defect_pen_b

    # Non-member CBAM trade friction + continuous bilateral tariff loss & single-market specialization gain
    trade_mult_b = 1.0 - defect_pen_b
    for b in range(k):
        if cbam_active and not bool(cbam_eff_b[b]):
            heg_shield = 1.0 - 0.35 * float(w_prev[b])
            cbam_att = 1.0 - 0.75 * float(mkt_integ_b[b])
            cbam_mult = max(0.85, 1.0 - enforce_scale * CBAM_TARIFF_GDP_FRIC * club_weight * heg_shield * cbam_att)
            trade_mult_b[b] = trade_mult_b[b] * cbam_mult
        tariff_mult_b = max(
            0.76,
            min(
                1.04,
                1.0
                - retal_scale * (0.18 * (float(own_tar_b[b]) ** 2) + 0.10 * float(ext_tar_b[b]))
                + 0.028 * float(mkt_integ_b[b]) * (0.5 + 0.5 * state.global_trust),
            ),
        )
        trade_mult_b[b] = trade_mult_b[b] * tariff_mult_b
    trade_loss_pct_b = np.clip((1.0 - trade_mult_b) * 100.0, -5.0, 30.0)

    trade_mult_cell = np.ones((nc,), dtype=np.float64)
    trade_mult_cell[valid] = trade_mult_b[nation_np[valid]]
    gdp_np = gdp_raw * trade_mult_cell

    # Exact zero-sum Petrostate fuel export rents vs importer fuel bills (domestic biofuels substitute imports!)
    og_res_b = (
        np.maximum(np.asarray(state.nation_oilgas_reserve_pgc, dtype=np.float64), 0.0)
        if state.nation_oilgas_reserve_pgc.size == k
        else np.zeros((k,), dtype=np.float64)
    )
    cl_res_b = (
        np.maximum(np.asarray(state.nation_coal_reserve_pgc, dtype=np.float64), 0.0)
        if state.nation_coal_reserve_pgc.size == k
        else np.zeros((k,), dtype=np.float64)
    )
    fos_res_b = og_res_b + 0.35 * cl_res_b
    y_b_pre_rent = _aggregate_to_nations_64(torch.as_tensor(gdp_np), nation_np, k)
    fos_burn_b = _aggregate_to_nations_64(torch.as_tensor(e_real[:, 0] * 0.025 + e_real[:, 1] * 0.017), nation_np, k)
    imp_need_b = np.maximum(fos_burn_b - 0.025 * fos_res_b - 0.019 * e_bio_b, 0.0)
    bill_b = np.minimum(0.08 * y_b_pre_rent, imp_need_b * (0.28 + 0.45 * mean_tar))
    exp_cap_b = np.maximum(fos_res_b - 4.0 * fos_burn_b, 0.0)
    if float(np.sum(bill_b)) > 1.0e-12 and float(np.sum(exp_cap_b)) > 1.0e-12:
        rent_in_b = float(np.sum(bill_b)) * (exp_cap_b / float(np.sum(exp_cap_b)))
        fuel_bal_b = rent_in_b - bill_b
        im_f = int(np.argmax(np.abs(fuel_bal_b)))
        fuel_bal_b[im_f] -= float(np.sum(fuel_bal_b))
    else:
        fuel_bal_b = np.zeros((k,), dtype=np.float64)
    state.nation_fuel_trade_balance_tusd = fuel_bal_b

    # Unilateral SAI deployment & continuous trust/integration moratorium suppression
    sai_by_b = np.maximum(state.levers.sai_so2_tg_yr, 0.0)
    if state.sai_moratorium_active:
        sai_supp = 0.20 + 0.78 * state.global_trust * (0.4 + 0.6 * mean_mkt_integ)
        for b in range(k):
            if sai_by_b[b] > 0.0:
                penalty_eff = sai_ban_weight * (1.0 - HEGEMON_PENALTY_SHIELD * float(w_prev[b]))
                sai_by_b[b] = sai_by_b[b] * max(0.0, 1.0 - sai_supp * penalty_eff)
    state.sai_so2_glob_tgyr = float(np.sum(sai_by_b))

    # 4. Domestic inflation, fiscal debt, unemployment, poverty, water & unified 5-channel health index
    p_b = _aggregate_to_nations_64(torch.as_tensor(pop_np), nation_np, k)
    y_b = np.maximum(y_b_pre_rent + fuel_bal_b, 1.0e-9)
    y_prev_b = np.maximum(state.nation_gdp, 1.0e-9)
    gdp_growth_b = (y_b - y_prev_b) / y_prev_b / dt_y
    y_pc_glob_kusd = (float(np.sum(y_b)) * 1.0e12) / max(float(np.sum(p_b)), 1.0) * 1.0e-3
    y_pc_kusd_b = np.where(p_b > 1.0, (y_b * 1.0e12) / np.maximum(p_b, 1.0) * 1.0e-3, 1.0)

    # Exact zero-sum cross-border bilateral/bloc fiscal & patronage transfers (sum_b == 0.0)
    f_fin_b = np.asarray(state.levers.climate_finance_rate, dtype=np.float64)
    net_tr_b = np.zeros((k,), dtype=np.float64)
    if k > 1:
        contrib_b = np.array(
            [
                (float(f_fin_b[m]) + 0.012 * float(mkt_integ_b[m]) * float(align_str_b[m]) * (1.0 if y_pc_kusd_b[m] > y_pc_glob_kusd else 0.0))
                * float(y_b[m])
                for m in range(k)
            ],
            dtype=np.float64,
        )
        inflow_b = np.zeros((k,), dtype=np.float64)
        disbursed_b = np.zeros((k,), dtype=np.float64)
        for m in range(k):
            if contrib_b[m] <= 1.0e-12:
                continue
            w_rec = np.zeros((k,), dtype=np.float64)
            for j in range(k):
                if j == m:
                    continue
                link_jm = max(float(sigma_mat[j, m]), 0.15 if float(f_fin_b[m]) > 1.0e-4 else 0.0)
                w_rec[j] = link_jm * float(p_b[j]) * max(float(y_pc_glob_kusd - y_pc_kusd_b[j]), 0.0) * (0.4 + 0.6 * float(state.nation_ndc_compliance[j]))
            w_sum = float(np.sum(w_rec))
            if w_sum > 1.0e-12:
                inflow_b += contrib_b[m] * (w_rec / w_sum)
                disbursed_b[m] = contrib_b[m]
        net_tr_b = inflow_b - disbursed_b
        if float(np.max(np.abs(net_tr_b))) > 0.0:
            im_tr = int(np.argmax(np.abs(net_tr_b)))
            net_tr_b[im_tr] -= float(np.sum(net_tr_b))
    state.nation_net_transfer_tusd = net_tr_b
    fed_pc_kusd_b = np.where(p_b > 1.0, (0.5 * np.maximum(net_tr_b, 0.0) * 1.0e12) / np.maximum(p_b, 1.0) * 1.0e-3, 0.0)

    food_b = _aggregate_to_nations_64(torch.as_tensor(ag_yield_np), nation_np, k)
    food_req_b = np.maximum(p_b * 3.5e-7, 1.0e-6)
    if use_fish:
        if fish_catch_by_nation_kgc_yr is not None and np.asarray(fish_catch_by_nation_kgc_yr).size == k:
            fc_b = np.maximum(np.asarray(fish_catch_by_nation_kgc_yr, dtype=np.float64), 0.0)
            state.fish_catch_by_nation_kgc_yr = fc_b.copy()
            food_b = food_b + fc_b / 4.5e8
        if fish_wastewater_n_cell_kgn_m2s is not None:
            fw_t = (
                fish_wastewater_n_cell_kgn_m2s.to(device=dev, dtype=dtype)
                if isinstance(fish_wastewater_n_cell_kgn_m2s, torch.Tensor)
                else torch.as_tensor(fish_wastewater_n_cell_kgn_m2s, device=dev, dtype=dtype)
            )
            state.fish_wastewater_n_cell_kgn_m2s = fw_t
        hs_votes = _nat_lev("high_seas_moratorium_vote", 0.0)
        hs_w = float(np.sum(w_prev[hs_votes >= 0.5]))
        state.high_seas_moratorium_weight = hs_w
        state.high_seas_moratorium_active = bool(hs_w >= CLUB_QUORUM_WEIGHT)
    if use_live:
        live_res = step_hesm_livestock(
            state,
            crop_yield_k=food_b,
            f_pasture_cell=fp_np,
            area_cell=area_np,
            dt_yr=dt_y,
            rd_stock_k=u_rd_b,
            abate_rate_k=_nat_lev("livestock_methane_abate_rate", 0.0),
        )
        # Deduct grain feed consumed by monogastrics and add animal protein output
        food_b = np.maximum(0.0, food_b - live_res["feed_grain_demand_k"] + live_res["f_prod_c_by_nation_kgyr"] / 4.5e8)
    food_supply_idx_b = np.clip(100.0 * (food_b / food_req_b), 10.0, 200.0)
    food_deficit_b = np.clip((food_req_b - food_b) / food_req_b, 0.0, 1.0)
    food_infl_b = 0.02 + 0.35 * food_deficit_b
    if use_trade_min:
        food_ban_b = np.clip(_nat_lev("food_export_ban_rate", 0.0), 0.0, 0.90)
        # Construct 4-sector productivity [food, fossil_fuels, clean_ind, crit_minerals]
        t_food_b = np.maximum(food_b / np.maximum(food_req_b, 1.0e-6), 0.05)
        t_fos_b = np.maximum(fos_res_b / max(float(np.mean(fos_res_b)), 1.0e-6), 0.05)
        t_clean_b = np.maximum((y_b / np.maximum(p_b * 1.0e-9, 1.0e-6)) / max(float(np.mean(y_b / np.maximum(p_b * 1.0e-9, 1.0e-6))), 1.0e-6), 0.05)
        if state.mineral_res is None or state.mineral_res.shape != (k, N_MINERALS):
            _init_critical_mineral_endowments(state)
        m_tot_b = np.sum(np.maximum(state.mineral_res, 0.0), axis=1)
        t_min_b = np.maximum(m_tot_b / max(float(np.mean(m_tot_b)), 1.0e-6), 0.05)
        tech_ks = np.stack([t_food_b, t_fos_b, t_clean_b, t_min_b], axis=0)
        cost_ks = np.ones((N_TRADE_SECTORS, k), dtype=np.float64)
        tar_ks = np.broadcast_to(tau_bilat[None, :, :], (N_TRADE_SECTORS, k, k)).copy()
        # Exporter i food export ban increases outward barrier tau_{ni}^{(food)} for n != i
        for _i in range(k):
            ban_i = float(food_ban_b[_i])
            if ban_i > 0.0:
                ban_wedge = ban_i / max(1.0 - ban_i, 0.05)
                for _n in range(k):
                    if _n != _i:
                        tar_ks[0, _n, _i] = (1.0 + tar_ks[0, _n, _i]) * (1.0 + ban_wedge) - 1.0
        trade_sh_ks, sec_p_idx = solve_gravity_trade_4sector(tech_ks, cost_ks, state.nation_dist_km, tar_ks)
        state.trade_share_ks = trade_sh_ks
        state.sector_price_idx = sec_p_idx
        p_food_med = max(float(np.median(sec_p_idx[0])), 1.0e-6)
        food_infl_b = food_infl_b + 0.18 * np.maximum((sec_p_idx[0] / p_food_med) - 1.0, 0.0)

    grid_perf_b = _aggregate_to_nations_64(torch.as_tensor(grid_perf_cell), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    grid_short_b = np.clip((100.0 - grid_perf_b) / 100.0, 0.0, 0.60)
    ctax_b = ctax_eff_b
    energy_infl_b = 0.015 + 0.0012 * ctax_b - 0.05 * state.levers.fossil_subsidy_rate + 0.22 * grid_short_b + 0.40 * np.clip(-fuel_bal_b / np.maximum(y_b, 1.0e-6), 0.0, 0.15)
    if use_gw_dams and state.gw_pumping_cost_mult_k is not None and state.gw_pumping_cost_mult_k.size == k:
        energy_infl_b = energy_infl_b + 0.015 * np.maximum(state.gw_pumping_cost_mult_k - 1.0, 0.0)

    # Fiscal budget & sovereign debt-to-GDP (includes mandatory pension/aging & continuous security spending!)
    old_age_dep_prev_b = age_prev_b[:, 2] / np.maximum(age_prev_b[:, 1], 0.15)
    sec_spend_b = 0.032 * (1.0 - state.global_trust) * (1.0 - 0.75 * mkt_integ_b) - 0.015 * mkt_integ_b * state.global_trust
    fuel_rev_b = np.clip(0.35 * fuel_bal_b / np.maximum(y_b, 1.0e-6), -0.05, 0.18)
    tax_rev_frac_b = (
        tau_inc_b
        + 0.18 * own_tar_b
        + fuel_rev_b
        + np.clip((ctax_b * state.nation_co2_pgc_yr * 3.664e-3) / np.maximum(y_b, 1.0e-6), 0.0, 0.12)
    )
    pub_spend_frac_b = (
        0.11
        + u_soc_b
        + u_he_b
        + u_rd_b
        + 0.26 * np.maximum(old_age_dep_prev_b - 0.10, 0.0)
        + sec_spend_b
        + np.asarray(state.levers.adaptation_invest_rate, dtype=np.float64)
        + np.asarray(state.levers.climate_finance_rate, dtype=np.float64)
        + 0.08 * np.asarray(state.levers.clean_subsidy_rate, dtype=np.float64)
        + 0.08 * np.asarray(state.levers.fossil_subsidy_rate, dtype=np.float64)
    )
    fiscal_bal_b = tax_rev_frac_b - pub_spend_frac_b
    debt_prev_b = (
        np.asarray(state.nation_debt_to_gdp, dtype=np.float64)
        if state.nation_debt_to_gdp.shape[0] == k
        else np.full((k,), 0.35, dtype=np.float64)
    )
    r_debt_b = 0.020 + 0.035 * np.maximum(debt_prev_b - 0.70, 0.0)
    debt_next_b = np.clip(
        debt_prev_b * (1.0 + (r_debt_b - np.clip(gdp_growth_b, -0.05, 0.08)) * dt_y) - fiscal_bal_b * dt_y,
        0.0,
        3.0,
    )
    consumer_infl_b = np.clip(
        0.55 * food_infl_b
        + 0.45 * energy_infl_b
        + 0.14 * own_tar_b
        + 0.04 * np.maximum(debt_next_b - 0.85, 0.0),
        -0.02,
        0.60,
    )
    unemp_b = np.clip(
        0.052
        - 0.45 * (gdp_growth_b - 0.015)
        + 0.22 * np.maximum(u_rd_b - 0.020, 0.0)
        + 0.10 * np.maximum(tau_inc_b - 0.28, 0.0)
        + 0.08 * np.maximum(own_tar_b - 0.12, 0.0),
        0.020,
        0.250,
    )

    hw_days_b = _aggregate_to_nations_64(torch.as_tensor(hw_days), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    depr_b = _aggregate_to_nations_64(torch.as_tensor(delta_clim), nation_np, k, mode="mean", weights_np=np.maximum(cap_np, 1.0e-9))
    heat_loss_pct_b = _aggregate_to_nations_64(
        torch.as_tensor(100.0 * (1.0 - l_wb_np)), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0)
    )
    workforce_cap_b = _aggregate_to_nations_64(
        torch.as_tensor(100.0 * l_eff_np), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0)
    )
    pm25_b = _aggregate_to_nations_64(torch.as_tensor(pm25_cell), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    urban_share_b = _aggregate_to_nations_64(
        torch.as_tensor((pop_dens_cell >= 300.0).astype(np.float64)), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0)
    )
    water_sec_cell = np.clip(100.0 * (0.55 * water_avail_cell + 0.45 * np.clip(root_wet / 0.65, 0.0, 1.0)), 5.0, 99.0)
    water_sec_b = _aggregate_to_nations_64(
        torch.as_tensor(water_sec_cell), nation_np, k, mode="mean", weights_np=np.maximum(pop_np + ag_area_m2 * 1.0e-6, 1.0)
    )
    # Poverty rate driven by disposable income, social transfers, health/edu, food, unemployment, inflation & disasters
    disp_ypc_kusd_b = np.maximum((1.0 - 0.75 * tau_inc_b) * y_pc_kusd_b + 2.2 * u_soc_b * y_pc_glob_kusd + fed_pc_kusd_b, 0.15)
    poverty_pct_b = np.clip(
        68.0 * np.exp(-disp_ypc_kusd_b / 2.6 - 7.5 * u_soc_b - 4.5 * u_he_b)
        + 28.0 * food_deficit_b
        + 45.0 * unemp_b
        + 18.0 * np.maximum(consumer_infl_b - 0.04, 0.0)
        + 35.0 * depr_b,
        1.0,
        80.0,
    )

    # Unified 5-channel public_health_index (0-100): healthcare, nutrition, water scarcity, PM2.5 smog, wet-bulb strain
    h_gap_med_b = 18.0 * np.exp(-y_pc_kusd_b / 8.0 - 14.0 * u_he_b) + 6.0 * urban_share_b * np.exp(-18.0 * u_he_b)
    h_gap_nut_b = 32.0 * food_deficit_b
    h_gap_wat_b = 0.28 * np.maximum(68.0 - water_sec_b, 0.0)
    h_gap_ap_b = 11.5 * np.log1p(np.maximum(pm25_b - 5.0, 0.0) / 14.0)
    h_gap_wb_b = 1.35 * heat_loss_pct_b + 0.22 * hw_days_b
    pub_health_b = np.clip(94.0 - h_gap_med_b - h_gap_nut_b - h_gap_wat_b - h_gap_ap_b - h_gap_wb_b, 5.0, 99.0)

    # Nation-level 6-source power mix & resource diagnostics
    pmix_b = np.zeros((k, N_TECH), dtype=np.float64)
    for _jt in range(N_TECH):
        pmix_b[:, _jt] = _aggregate_to_nations_64(torch.as_tensor(e_real[:, _jt]), nation_np, k)
    pmix_s = np.sum(pmix_b, axis=1, keepdims=True)
    pmix_b = np.where(pmix_s > 1.0e-12, pmix_b / np.maximum(pmix_s, 1.0e-12), np.array([list(ENERGY_W0_DEFAULT)]))
    sol_cf_b = _aggregate_to_nations_64(torch.as_tensor(cf_solar_cell), nation_np, k, mode="mean", weights_np=np.maximum(ecap_np[:, 2] + 1.0e-9, 1.0e-9))
    wnd_cf_b = _aggregate_to_nations_64(torch.as_tensor(cf_wind_cell), nation_np, k, mode="mean", weights_np=np.maximum(ecap_np[:, 3] + 1.0e-9, 1.0e-9))
    hyd_cf_b = _aggregate_to_nations_64(torch.as_tensor(hydro_rel_cell), nation_np, k, mode="mean", weights_np=np.maximum(ecap_np[:, 4] + 1.0e-9, 1.0e-9))
    nuc_cf_b = _aggregate_to_nations_64(torch.as_tensor(cf_nuclear_cell), nation_np, k, mode="mean", weights_np=np.maximum(ecap_np[:, 5] + 1.0e-9, 1.0e-9))
    pv_area_pct_b = _aggregate_to_nations_64(torch.as_tensor(f_pv_next * 100.0), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    curt_loss_b = _aggregate_to_nations_64(torch.as_tensor(100.0 * (1.0 - vre_grid_eff)), nation_np, k, mode="mean", weights_np=np.maximum(e_tot_real, 1.0e-9))
    forest_pct_b = _aggregate_to_nations_64(torch.as_tensor(fnat_prev * 100.0), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    ag_cov_pct_b = _aggregate_to_nations_64(torch.as_tensor((fc_np + fp_np) * 100.0), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))

    t_ann_b_obs = _aggregate_to_nations_64(torch.as_tensor(t_ann_c), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    twb_max_b_obs = _aggregate_to_nations_64(torch.as_tensor(twb_ann_max), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    wet_days_b_obs = _aggregate_to_nations_64(torch.as_tensor(wet_days), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    ext_pr_b_obs = _aggregate_to_nations_64(torch.as_tensor(ext_pr_mm), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    aq_b_obs = _aggregate_to_nations_64(torch.as_tensor(aq_mm), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    riv_q_b_obs = _aggregate_to_nations_64(torch.as_tensor(riv_q_ann if riv_q_ann is not None else riv_q_base_np), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    pr_b_obs = _aggregate_to_nations_64(torch.as_tensor(pr_ann_mm), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    ev_b_obs = _aggregate_to_nations_64(torch.as_tensor(ev_ann_mm), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    sw_b_obs = _aggregate_to_nations_64(torch.as_tensor(sw_down_ann if sw_down_ann is not None else np.full((nc,), 195.0)), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    wcf_b_obs = _aggregate_to_nations_64(torch.as_tensor(wind_cf_ann if wind_cf_ann is not None else wind_cf_base_np), nation_np, k, mode="mean", weights_np=np.maximum(area_np, 1.0))
    crop_moist_stress_b = _aggregate_to_nations_64(
        torch.as_tensor(100.0 * (1.0 - moist_eff)), nation_np, k, mode="mean", weights_np=np.maximum(ag_area_m2, 1.0)
    )
    crop_gpp_idx_b = _aggregate_to_nations_64(
        torch.as_tensor(gpp_fac), nation_np, k, mode="mean", weights_np=np.maximum(ag_area_m2, 1.0)
    )
    crop_temp_loss_b = _aggregate_to_nations_64(
        torch.as_tensor(100.0 * (1.0 - crop_temp_eff)), nation_np, k, mode="mean", weights_np=np.maximum(ag_area_m2, 1.0)
    )
    crop_rain_loss_b = _aggregate_to_nations_64(
        torch.as_tensor(100.0 * (1.0 - crop_rain_eff)), nation_np, k, mode="mean", weights_np=np.maximum(ag_area_m2, 1.0)
    )
    crop_defor_loss_b = _aggregate_to_nations_64(
        torch.as_tensor(100.0 * (1.0 - land_sust_eff)), nation_np, k, mode="mean", weights_np=np.maximum(ag_area_m2, 1.0)
    )

    # 5. Update history ring buffers & physical observatory archive BEFORE Governance
    state.nation_pop = p_b
    state.nation_gdp = y_b
    state.nation_food_inflation = food_infl_b
    state.nation_energy_inflation = energy_infl_b
    state.nation_consumer_inflation = consumer_infl_b
    state.nation_debt_to_gdp = debt_next_b
    state.nation_fiscal_balance = fiscal_bal_b
    state.nation_unemployment_rate = unemp_b
    state.nation_public_health_index = pub_health_b
    state.nation_pm25_ugm3 = pm25_b
    state.nation_food_supply_idx = food_supply_idx_b
    state.nation_water_security_index = water_sec_b
    state.nation_forest_cover_pct = forest_pct_b
    state.nation_trade_loss_pct = trade_loss_pct_b
    state.nation_poverty_rate_pct = poverty_pct_b
    state.nation_old_age_dep = old_age_dep_prev_b
    state.nation_power_mix_shares = pmix_b
    state.nation_solar_cf_rel = sol_cf_b
    state.nation_wind_cf_rel = wnd_cf_b
    state.nation_hydro_cf_rel = hyd_cf_b
    state.nation_nuclear_cf_rel = nuc_cf_b
    state.nation_solar_pv_area_pct = pv_area_pct_b
    state.nation_vre_curtail_loss_pct = curt_loss_b
    state.nation_grid_perf_index = grid_perf_b
    state.bargaining_power_w = compute_bargaining_power_np(
        p_b, y_b, state.nation_energy_ej, tuple(state.governance_meta.get("power_weights", (0.50, 0.35, 0.15)))
    )

    for hk in (
        "heat_labor_loss",
        "public_health_index",
        "water_security_index",
        "workforce_capacity_index",
        "food_supply_idx",
        "unemployment_rate",
        "poverty_rate_pct",
        "old_age_dep",
        "pop_growth_pct",
        "debt_to_gdp",
        "fiscal_balance",
        "consumer_inflation",
        "trade_loss_pct",
        "grid_perf_index",
    ):
        if hk not in state.history_nation or len(state.history_nation[hk]) != k:
            state.history_nation[hk] = [[] for _ in range(k)]

    for b in range(k):
        state.history_nation["gdp_growth"][b].append(float(gdp_growth_b[b]))
        state.history_nation["food_inflation"][b].append(float(food_infl_b[b]))
        state.history_nation["energy_inflation"][b].append(float(energy_infl_b[b]))
        state.history_nation["consumer_inflation"][b].append(float(consumer_infl_b[b]))
        state.history_nation["disaster_depr"][b].append(float(depr_b[b]))
        state.history_nation["heatwave_days"][b].append(float(hw_days_b[b]))
        state.history_nation["heat_labor_loss"][b].append(float(heat_loss_pct_b[b]))
        state.history_nation["public_health_index"][b].append(float(pub_health_b[b]))
        state.history_nation["water_security_index"][b].append(float(water_sec_b[b]))
        state.history_nation["workforce_capacity_index"][b].append(float(workforce_cap_b[b]))
        state.history_nation["food_supply_idx"][b].append(float(food_supply_idx_b[b]))
        state.history_nation["unemployment_rate"][b].append(float(unemp_b[b]))
        state.history_nation["poverty_rate_pct"][b].append(float(poverty_pct_b[b]))
        state.history_nation["old_age_dep"][b].append(float(old_age_dep_prev_b[b]))
        state.history_nation["debt_to_gdp"][b].append(float(debt_next_b[b]))
        state.history_nation["fiscal_balance"][b].append(float(fiscal_bal_b[b]))
        state.history_nation["trade_loss_pct"][b].append(float(trade_loss_pct_b[b]))
        state.history_nation["grid_perf_index"][b].append(float(grid_perf_b[b]))
        for hist_list in (
            state.history_nation["gdp_growth"][b],
            state.history_nation["food_inflation"][b],
            state.history_nation["energy_inflation"][b],
            state.history_nation["consumer_inflation"][b],
            state.history_nation["disaster_depr"][b],
            state.history_nation["heatwave_days"][b],
            state.history_nation["heat_labor_loss"][b],
            state.history_nation["public_health_index"][b],
            state.history_nation["water_security_index"][b],
            state.history_nation["workforce_capacity_index"][b],
            state.history_nation["food_supply_idx"][b],
            state.history_nation["unemployment_rate"][b],
            state.history_nation["poverty_rate_pct"][b],
            state.history_nation["old_age_dep"][b],
            state.history_nation["debt_to_gdp"][b],
            state.history_nation["fiscal_balance"][b],
            state.history_nation["trade_loss_pct"][b],
            state.history_nation["grid_perf_index"][b],
        ):
            if len(hist_list) > 5:
                del hist_list[:-5]

    state.annual_year_count += 1
    obs = state.history_observatory
    if not obs or len(obs.get("nation_t_ann_c", [])) != k:
        obs = _init_observatory_archive(k)
        state.history_observatory = obs
    area_tot = max(float(np.sum(area_np)), 1.0)
    land_area_tot = max(float(np.sum(area_np * is_land_np)), 1.0)
    tg = state.governance_meta.get("_latest_trace_gas", {})
    obs["year"].append(int(state.annual_year_count))
    obs["global_t_sfc_c"].append(float(np.sum(t_ann_c * area_np) / area_tot))
    obs["land_t_sfc_c"].append(float(np.sum(t_ann_c * area_np * is_land_np) / land_area_tot))
    obs["global_net_toa_wm2"].append(float(np.sum(net_toa_cell_mean * area_np) / area_tot))
    obs["co2_ppmv"].append(float(tg.get("co2_ppmv", 284.3)))
    obs["ch4_ppbv"].append(float(tg.get("ch4_ppbv", 791.0)))
    obs["n2o_ppbv"].append(float(tg.get("n2o_ppbv", 275.0)))
    obs["anthro_co2_pgc_yr"].append(float(state.emis_co2_glob_pgc_yr))
    obs["cum_anthro_c_pgc"].append(float(state.c_anthro_cum_pgc))
    if "global_trust" not in obs:
        obs["global_trust"] = []
    obs["global_trust"].append(float(state.global_trust))
    for g_key in (
        "year",
        "global_t_sfc_c",
        "land_t_sfc_c",
        "global_net_toa_wm2",
        "co2_ppmv",
        "ch4_ppbv",
        "n2o_ppbv",
        "anthro_co2_pgc_yr",
        "cum_anthro_c_pgc",
        "global_trust",
    ):
        if len(obs[g_key]) > 120:
            del obs[g_key][:-120]
    for b in range(k):
        obs["nation_t_ann_c"][b].append(float(t_ann_b_obs[b]))
        obs["nation_twb_max_c"][b].append(float(twb_max_b_obs[b]))
        obs["nation_heat_labor_loss_pct"][b].append(float(heat_loss_pct_b[b]))
        obs["nation_heatwave_days"][b].append(float(hw_days_b[b]))
        obs["nation_wet_days"][b].append(float(wet_days_b_obs[b]))
        obs["nation_ext_precip_mm"][b].append(float(ext_pr_b_obs[b]))
        obs["nation_crop_moisture_stress_pct"][b].append(float(crop_moist_stress_b[b]))
        obs["nation_crop_gpp_index"][b].append(float(crop_gpp_idx_b[b]))
        obs["nation_flood_damage_pct"][b].append(float(100.0 * depr_b[b]))
        for ok_new, val_new in (
            ("nation_pm25_ugm3", float(pm25_b[b])),
            ("nation_public_health_index", float(pub_health_b[b])),
            ("nation_health_gap_med_pts", float(h_gap_med_b[b])),
            ("nation_health_gap_nut_pts", float(h_gap_nut_b[b])),
            ("nation_health_gap_wat_pts", float(h_gap_wat_b[b])),
            ("nation_health_gap_ap_pts", float(h_gap_ap_b[b])),
            ("nation_health_gap_wb_pts", float(h_gap_wb_b[b])),
            ("nation_food_supply_idx", float(food_supply_idx_b[b])),
            ("nation_crop_temp_loss_pct", float(crop_temp_loss_b[b])),
            ("nation_crop_rain_loss_pct", float(crop_rain_loss_b[b])),
            ("nation_crop_deforest_loss_pct", float(crop_defor_loss_b[b])),
            ("nation_water_security_index", float(water_sec_b[b])),
            ("nation_aquifer_mm", float(aq_b_obs[b])),
            ("nation_river_q_m3s", float(riv_q_b_obs[b])),
            ("nation_forest_cover_pct", float(forest_pct_b[b])),
            ("nation_ag_cover_pct", float(ag_cov_pct_b[b])),
            ("nation_precip_mm", float(pr_b_obs[b])),
            ("nation_evap_mm", float(ev_b_obs[b])),
            ("nation_sw_down_wm2", float(sw_b_obs[b])),
            ("nation_wind_cf", float(wcf_b_obs[b])),
            ("nation_solar_cf_rel", float(sol_cf_b[b])),
            ("nation_wind_cf_rel", float(wnd_cf_b[b])),
            ("nation_hydro_cf_rel", float(hyd_cf_b[b])),
            ("nation_nuclear_cf_rel", float(nuc_cf_b[b])),
            ("nation_solar_pv_area_pct", float(pv_area_pct_b[b])),
            ("nation_biofuel_ej_yr", float(e_bio_b[b])),
            ("nation_co2_pgc_yr", float(state.nation_co2_pgc_yr[b])),
        ):
            if ok_new not in obs or len(obs[ok_new]) != k:
                obs[ok_new] = [[] for _ in range(k)]
            obs[ok_new][b].append(val_new)
        for n_key in (
            "nation_t_ann_c",
            "nation_twb_max_c",
            "nation_heat_labor_loss_pct",
            "nation_heatwave_days",
            "nation_wet_days",
            "nation_ext_precip_mm",
            "nation_crop_moisture_stress_pct",
            "nation_crop_gpp_index",
            "nation_flood_damage_pct",
            "nation_pm25_ugm3",
            "nation_public_health_index",
            "nation_health_gap_med_pts",
            "nation_health_gap_nut_pts",
            "nation_health_gap_wat_pts",
            "nation_health_gap_ap_pts",
            "nation_health_gap_wb_pts",
            "nation_food_supply_idx",
            "nation_crop_temp_loss_pct",
            "nation_crop_rain_loss_pct",
            "nation_crop_deforest_loss_pct",
            "nation_water_security_index",
            "nation_aquifer_mm",
            "nation_river_q_m3s",
            "nation_forest_cover_pct",
            "nation_ag_cover_pct",
            "nation_precip_mm",
            "nation_evap_mm",
            "nation_sw_down_wm2",
            "nation_wind_cf",
            "nation_solar_cf_rel",
            "nation_wind_cf_rel",
            "nation_hydro_cf_rel",
            "nation_nuclear_cf_rel",
            "nation_solar_pv_area_pct",
            "nation_biofuel_ej_yr",
            "nation_co2_pgc_yr",
        ):
            if len(obs[n_key][b]) > 120:
                del obs[n_key][b][:-120]

    nation_gdp_pc_usd_now = np.where(p_b > 1.0, (y_b * 1.0e12) / np.maximum(p_b, 1.0), 0.0)
    if governance_callback is not None:
        state.prev_levers = clone_policy_levers(state.levers)
        proposed_levers = governance_callback(state, year_idx=state.annual_year_count)
        state.levers = project_policy_levers(
            proposed_levers,
            state.prev_levers,
            dt_decision_yr=dt_y,
            nation_gdp_pc_usd=nation_gdp_pc_usd_now,
        )

    # 6. Endogenous demographics + mass-conserving O(N_c + K^2) gravity migration
    # Demographic transition (KC & Lutz, 2017): birth rate falls with income per capita & healthcare/education
    u_he_cell = np.full((nc,), 0.04, dtype=np.float64)
    u_rd_cell = np.full((nc,), 0.015, dtype=np.float64)
    tau_inc_cell = np.full((nc,), 0.18, dtype=np.float64)
    debt_cell = np.full((nc,), 0.35, dtype=np.float64)
    r_debt_cell = np.full((nc,), 0.020, dtype=np.float64)
    s65_cell = np.full((nc,), 0.06, dtype=np.float64)
    if valid.any():
        u_he_cell[valid] = u_he_b[nation_np[valid]]
        u_rd_cell[valid] = u_rd_b[nation_np[valid]]
        tau_inc_cell[valid] = tau_inc_b[nation_np[valid]]
        debt_cell[valid] = debt_next_b[nation_np[valid]]
        r_debt_cell[valid] = r_debt_b[nation_np[valid]]
        s65_cell[valid] = age_prev_b[nation_np[valid], 2]
    y_pc_kusd = np.where(pop_np > 1.0, (gdp_np * 1.0e12) / np.maximum(pop_np, 1.0) * 1.0e-3, 1.0)
    y_pc_eff = np.maximum(y_pc_kusd * (1.0 + 4.0 * (u_he_cell - 0.04)), 0.1)
    # KC & Lutz (2017) demographic transition allowing post-transition population decline (r_nat < 0)
    birth_rate = 0.0082 + 0.0268 / (1.0 + np.power(y_pc_eff / 5.8, 1.25))
    mort_base = 0.0068 + 0.016 * np.exp(-y_pc_eff / 4.5) + 0.016 * np.maximum(s65_cell - 0.14, 0.0)
    # Excess heat + air-pollution + famine mortality
    mort_heat = 0.025 * np.power(np.clip(hw_days / 60.0, 0.0, 2.0), 2.0) * (1.0 - 0.50 * s_adapt)
    mort_ap = 0.0045 * np.log1p(np.maximum(pm25_cell - 10.0, 0.0) / 25.0) * np.exp(-8.0 * u_he_cell)
    food_def_cell = np.zeros((nc,), dtype=np.float64)
    food_def_cell[valid] = food_deficit_b[nation_np[valid]]
    mort_famine = 0.030 * np.power(food_def_cell, 1.6)
    r_nat = np.clip(birth_rate - mort_base - mort_heat - mort_ap - mort_famine, -0.06, 0.035)
    pop_post_nat = pop_np * np.exp(r_nat * dt_y) * is_land_np

    # Hierarchical mass-conserving gravity migration (continuously modulated by bilateral integration & trust!)
    border_eff_b = np.clip(
        state.policy_border_friction * (0.45 + 0.55 * state.global_trust) + 0.55 * mkt_integ_b,
        0.05,
        0.95,
    )
    pop_after_mig = pop_post_nat.copy()
    p_nat_b = _aggregate_to_nations_64(torch.as_tensor(pop_post_nat), nation_np, k)
    y_pc_b = np.where(p_nat_b > 1.0, y_b * 1.0e12 / np.maximum(p_nat_b, 1.0), 500.0)
    t_mean_b = _aggregate_to_nations_64(torch.as_tensor(t_ann_c), nation_np, k, mode="mean", weights_np=np.maximum(pop_post_nat, 1.0))
    niche_b = np.exp(-0.5 * ((t_mean_b - 13.5) / 10.0) ** 2)
    agglom_b = np.power(np.maximum(p_nat_b / 1.0e7, 0.05), 0.12)
    attract_b = np.power(np.maximum(y_pc_b / 1000.0, 0.2), 0.55) * (0.45 + 0.55 * niche_b) * agglom_b

    mig_intl_net_b = np.zeros((k,), dtype=np.float64)
    if k > 1:
        m_flow = np.zeros((k, k), dtype=np.float64)
        for a in range(k):
            if p_nat_b[a] <= 1.0:
                continue
            for b in range(k):
                if a == b or p_nat_b[b] <= 1.0:
                    continue
                if attract_b[b] <= attract_b[a]:
                    continue
                pull = (attract_b[b] - attract_b[a]) / (attract_b[a] + attract_b[b])
                dist_f = math.exp(-float(state.nation_dist_km[a, b]) / 4500.0)
                border_f = 0.5 * (float(border_eff_b[a]) + float(border_eff_b[b]))
                m_flow[a, b] = 0.008 * min(1.0, dt_y) * p_nat_b[a] * pull * dist_f * border_f
            out_a = float(np.sum(m_flow[a, :]))
            max_out = 0.04 * p_nat_b[a]
            if out_a > max_out and out_a > 0.0:
                m_flow[a, :] *= max_out / out_a
        mig_intl_net_b = np.sum(m_flow, axis=0) - np.sum(m_flow, axis=1)
        imax_p = int(np.argmax(p_nat_b))
        mig_intl_net_b[imax_p] -= float(np.sum(mig_intl_net_b))

    # Intra-national redistribution O(N_c): rural/overheated -> productive/niche cells inside each nation
    niche_cell = np.exp(-0.5 * ((t_ann_c - 13.5) / 10.0) ** 2)
    agglom_cell = np.power(np.maximum(pop_post_nat / (area_np * 1.0e-4 + 1.0), 0.1), 0.10)
    wage_cell = np.power(np.maximum(y_pc_kusd, 0.2), 0.45)
    attract_cell = wage_cell * (0.40 + 0.60 * niche_cell) * agglom_cell * np.maximum(suit_np, 0.01) * is_land_np
    for b in range(k):
        mask_b = (nation_np == b) & (is_land_np > 0.5)
        if not np.any(mask_b):
            continue
        p_cell_b = pop_post_nat[mask_b]
        # Domestic mobility outflow (up to 1.5%/yr) redistributed within nation + net international balance
        a_b = attract_cell[mask_b] * area_np[mask_b]
        a_sum = float(np.sum(a_b))
        w_b_dest = a_b / a_sum if a_sum > 1.0e-12 else np.full_like(p_cell_b, 1.0 / float(p_cell_b.size))
        dom_out = 0.015 * min(1.0, dt_y) * p_cell_b
        p_target_tot = max(0.0, float(np.sum(p_cell_b)) + float(mig_intl_net_b[b]))
        p_new_b = (p_cell_b - dom_out) + (float(np.sum(dom_out)) + float(mig_intl_net_b[b])) * w_b_dest
        p_new_b = np.maximum(p_new_b, 0.0)
        s_new = float(np.sum(p_new_b))
        if s_new > 0.0:
            p_new_b *= p_target_tot / s_new
        pop_after_mig[mask_b] = p_new_b

    # Exact float64 reconciliation of migration zero-sum & 3-cohort age-structure aging
    pop_next = pop_after_mig
    p_next_b = _aggregate_to_nations_64(torch.as_tensor(pop_next), nation_np, k)
    birth_b = _aggregate_to_nations_64(torch.as_tensor(birth_rate), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    mort_ex_b = _aggregate_to_nations_64(torch.as_tensor(mort_heat + mort_ap + mort_famine), nation_np, k, mode="mean", weights_np=np.maximum(pop_np, 1.0))
    age_next_b = np.zeros((k, 3), dtype=np.float64)
    for b in range(k):
        sy, sw, se = float(age_prev_b[b, 0]), float(age_prev_b[b, 1]), float(age_prev_b[b, 2])
        mat_yw = (1.0 / 15.0) * sy
        age_we = (1.0 / 48.0) * sw
        m_y = 0.008 + 0.015 * math.exp(-y_pc_kusd_b[b] / 4.0) + mort_ex_b[b]
        m_w = 0.004 + 0.004 * math.exp(-y_pc_kusd_b[b] / 6.0) + 0.8 * mort_ex_b[b]
        m_e = 0.042 + 0.035 * math.exp(-y_pc_kusd_b[b] / 8.0 - 8.0 * u_he_b[b]) + 1.5 * mort_ex_b[b]
        mig_in = max(0.0, float(mig_intl_net_b[b])) / max(float(p_next_b[b]), 1.0)
        ny = max(0.0, sy + (float(birth_b[b]) - mat_yw - m_y * sy + 0.20 * mig_in) * dt_y)
        nw = max(0.0, sw + (mat_yw - age_we - m_w * sw + 0.74 * mig_in) * dt_y)
        ne = max(0.0, se + (age_we - m_e * se + 0.06 * mig_in) * dt_y)
        age_next_b[b] = _project_simplex_1d_np(np.array([ny, nw, ne], dtype=np.float64), total=1.0)
    state.nation_age_shares = age_next_b
    state.nation_old_age_dep = age_next_b[:, 2] / np.maximum(age_next_b[:, 1], 0.15)
    pop_growth_pct_b = 100.0 * (p_next_b - np.maximum(p_b, 1.0)) / np.maximum(p_b, 1.0) / dt_y
    state.nation_pop_growth_pct = pop_growth_pct_b
    for b in range(k):
        state.history_nation["pop_growth_pct"][b].append(float(pop_growth_pct_b[b]))
        if len(state.history_nation["pop_growth_pct"][b]) > 5:
            del state.history_nation["pop_growth_pct"][b][:-5]

    # 7. Capital, TFP (no growth-rate climate drift!), adaptation stock, 6-source energy & Wright learning
    sav_rate_cell = np.full((nc,), BUDGET_DEFAULTS[1], dtype=np.float64)
    e_inv_rate_cell = np.full((nc,), BUDGET_DEFAULTS[2], dtype=np.float64)
    adapt_rate_cell = np.zeros((nc,), dtype=np.float64)
    if valid.any():
        sav_rate_cell[valid] = state.levers.budget_weights[nation_np[valid], 1]
        e_inv_rate_cell[valid] = state.levers.budget_weights[nation_np[valid], 2]
        adapt_rate_cell[valid] = state.levers.budget_weights[nation_np[valid], 3]
    delta0 = 0.05
    crowd_mult_cell = np.clip(1.0 - 0.35 * np.maximum(tau_inc_cell - 0.24, 0.0) - 0.15 * np.maximum(debt_cell - 0.90, 0.0), 0.55, 1.08)
    invest_cell = sav_rate_cell * gdp_np * crowd_mult_cell
    adapt_inv = adapt_rate_cell * gdp_np
    # Recipient share of multilateral/federal fiscal transfers boosts adaptation & clean power capital
    tr_cell = np.zeros((nc,), dtype=np.float64)
    if valid.any():
        p_b_pos = np.maximum(p_b, 1.0)
        tr_pos_per_p = 0.5 * np.maximum(net_tr_b, 0.0) / p_b_pos
        tr_cell[valid] = tr_pos_per_p[nation_np[valid]] * pop_np[valid]

    depr_tot = np.clip(delta0 + delta_clim, 0.0, 0.35)
    cap_next = np.maximum(cap_np * (1.0 - depr_tot * dt_y) + invest_cell * dt_y, 0.0) * is_land_np
    adapt_next = np.maximum(adapt_np * (1.0 - 0.04 * dt_y) + (adapt_inv + 0.5 * tr_cell) * dt_y, 0.0) * is_land_np

    # Baseline frontier TFP growth g_A is strictly independent of climate shocks (no growth drift!)
    rd_reg_bonus = 0.0030 * mean_mkt_integ * state.global_trust
    g_a_val = (
        0.0105
        + 0.0035 * (np.log1p(u_rd_cell / 0.015) / math.log(2.0))
        + 0.0015 * np.clip((u_he_cell - 0.04) / 0.04, -0.5, 1.5)
        + rd_reg_bonus
    )
    g_a = np.where(is_land_np > 0.5, np.clip(g_a_val, 0.0105, 0.028), 0.0)
    tfp_next = np.clip(tfp_np * np.exp(g_a * dt_y), 0.1, 1.0e6)

    # 6-tech energy capital evolution (with nuclear high-CAPEX sovereign interest-rate sensitivity!)
    e_invest_tot = e_inv_rate_cell * gdp_np + 0.5 * tr_cell
    e_share_cell = np.zeros((nc, N_TECH), dtype=np.float64)
    w_e6_all = _coerce_energy_weights_6(state.levers.energy_invest_weights)
    if valid.any():
        e_share_cell[valid] = w_e6_all[nation_np[valid]]
    e_depr = np.clip(0.035 + 0.50 * delta_clim, 0.0, 0.25)[:, None]
    e_add = e_invest_tot[:, None] * e_share_cell
    # Sovereign bond-rate penalty on capital-intensive nuclear buildout (zero random accidents!)
    nuc_fin_eff = 1.0 / (1.0 + 6.0 * np.maximum(r_debt_cell - 0.025, 0.0))
    e_add[:, 5] *= nuc_fin_eff
    if use_trade_min:
        cost_pre_m = np.maximum(_coerce_tech_vec_6(state.tech_unit_cost, TECH_BASE_COST_TUSD_PER_EJ), 1.0e-4)
        cap_k6 = np.zeros((k, N_TECH), dtype=np.float64)
        dcap_k6 = np.zeros((k, N_TECH), dtype=np.float64)
        for _jt in range(N_TECH):
            cap_k6[:, _jt] = _aggregate_to_nations_64(torch.as_tensor(ecap_np[:, _jt] / cost_pre_m[_jt]), nation_np, k)
            dcap_k6[:, _jt] = _aggregate_to_nations_64(torch.as_tensor((e_add[:, _jt] * dt_y) / cost_pre_m[_jt]), nation_np, k)
        ts_min = state.trade_share_ks[3] if (state.trade_share_ks is not None and state.trade_share_ks.shape == (N_TRADE_SECTORS, k, k)) else None
        min_res = step_critical_minerals(
            state,
            dcap_k6,
            cap_k6,
            dt_yr=dt_y,
            recycle_invest_k=_nat_lev("mineral_recycling_invest_rate", 0.0),
            trade_share_minerals=ts_min,
        )
        # Apply scarcity cost premium on new solar_pv & wind capacity builds
        scarc_cell = np.ones((nc,), dtype=np.float64)
        if valid.any():
            scarc_cell[valid] = np.maximum(min_res["scarcity_mult_k"][nation_np[valid]], 1.0)
        e_add[:, 2] /= scarc_cell
        e_add[:, 3] /= scarc_cell
    ecap_next = np.maximum(ecap_np * (1.0 - e_depr * dt_y) + e_add * dt_y, 0.0) * is_land_np[:, None]

    # Wright's Law experience curve (supply-chain fragmentation continuously discounts global learning)
    cost_now = np.maximum(_coerce_tech_vec_6(state.tech_unit_cost, TECH_BASE_COST_TUSD_PER_EJ), 1.0e-4)
    q_cum_cur = _coerce_tech_vec_6(state.tech_cum_deploy, TECH_Q_CUM_INIT)
    disp_global = np.sum(ecap_next / cost_now[None, :], axis=0)
    learn_eff = float(np.clip(0.35 + 0.65 * np.sum(w_prev * (w_prev + (1.0 - w_prev) * mkt_integ_b)), 0.35, 1.0))
    q_cum_next = q_cum_cur + learn_eff * disp_global * dt_y
    new_costs = np.zeros((N_TECH,), dtype=np.float64)
    for j in range(N_TECH):
        c0 = TECH_BASE_COST_TUSD_PER_EJ[j]
        beta_w = TECH_WRIGHT_EXPONENT[j]
        ratio = max(1.0, q_cum_next[j] / TECH_Q_CUM_INIT[j])
        c_wright = c0 * (ratio ** (-beta_w))
        new_costs[j] = max(c0 * TECH_MIN_COST_FRAC[j], c_wright)
    state.tech_cum_deploy = q_cum_next
    state.tech_unit_cost = new_costs
    f_pv_out = np.clip((ecap_next[:, 2] / new_costs[2]) * PV_AREA_M2_PER_EJ_YR / np.maximum(area_np, 1.0), 0.0, 0.45 * np.maximum(1.0 - fl_prev, 0.0)) * is_land_np

    # 8. Agricultural land expansion / contraction (+ optional HESM endogenous urbanization)
    fl_now = (
        np.clip(_to_cpu64(f_lake_cell).numpy(), 0.0, 0.85) * is_land_np
        if (f_lake_cell is not None and int(f_lake_cell.numel()) == nc)
        else np.clip(_to_cpu64(state.f_lake_cell).numpy(), 0.0, 0.85) * is_land_np
    )
    ag_exp_cell = np.zeros((nc,), dtype=np.float64)
    if valid.any():
        ag_exp_cell[valid] = state.levers.ag_expansion_rate[nation_np[valid]]
    fc_cand = fc_np + ag_exp_cell * dt_y * np.where(is_land_np > 0.5, 0.65, 0.0)
    fp_cand = fp_np + ag_exp_cell * dt_y * np.where(is_land_np > 0.5, 0.35, 0.0)
    fi_cand = irrig_cell * np.maximum(fc_cand, 0.0)
    if bool(getattr(cfg, "enable_hesm_urban", False)):
        # Bettencourt (2013) + Gao & O'Neill (2020) scaling with asymmetric hysteresis (10 yr grow / 80 yr shrink)
        fu_prev = np.clip(_to_cpu64(getattr(state, "f_urban_cell", torch.zeros_like(state.f_crop_cell))).numpy(), 0.0, 0.95) * is_land_np
        pop_d = np.maximum(pop_next, 0.0) / np.maximum(area_np * 1.0e-6, 1.0)
        gdp_d = np.maximum(gdp_np, 0.0) * 1.0e12 / np.maximum(pop_next, 1.0)
        z_comp = np.zeros((nc,), dtype=np.float64)
        cr_lev = np.zeros((nc,), dtype=np.float64)
        if valid.any():
            zc_a = getattr(state.levers, "urban_compactness_zoning", None)
            cr_a = getattr(state.levers, "urban_cool_roof_frac", None)
            if zc_a is not None and len(zc_a) > 0:
                z_comp[valid] = np.clip(zc_a[nation_np[valid]], 0.0, 1.0)
            if cr_a is not None and len(cr_a) > 0:
                cr_lev[valid] = np.clip(cr_a[nation_np[valid]], 0.0, 1.0)
        scale_compact = 1.0 - 0.35 * z_comp
        fu_targ = np.clip(0.0012 * (np.maximum(pop_d, 1.0) ** 0.72) * (np.maximum(gdp_d, 500.0) / 5000.0) ** 0.18 * scale_compact, 0.0, 0.85) * is_land_np
        k_grow = -math.expm1(-dt_y / 10.0)
        k_shrink = -math.expm1(-dt_y / 80.0)
        k_urb = np.where(fu_targ >= fu_prev, k_grow, k_shrink)
        fu_cand = np.clip(fu_prev + (fu_targ - fu_prev) * k_urb, 0.0, 0.85) * is_land_np
        fu_next, fc_next, fp_next, fnat_next, fi_next = project_maml_land_simplex_5_np(
            fu_cand, fc_cand, fp_cand, fi_cand, fl_now, is_land_np
        )
        # First-Law anthropogenic heat flux proxy Q_F [W m^-2] (Flanner, 2009 + cooling load feedback)
        t_deg_c = np.maximum(np.nan_to_num(_to_cpu64(acc.t_air_sum_k).numpy() / max(float(acc.n_steps), 1.0) - 273.15, nan=15.0), -30.0)
        cdd = np.maximum(t_deg_c - 22.0, 0.0)
        qf_np = np.clip((np.maximum(gdp_np, 0.0) * 1.0e12 / np.maximum(area_np * np.maximum(fu_next, 1.0e-4), 1.0)) * 0.045 * (1.0 + 0.05 * cdd * (1.0 - 0.35 * cr_lev)), 0.0, 120.0) * (fu_next > 1.0e-5)
        state.f_urban_cell = torch.as_tensor(fu_next, device=dev, dtype=dtype)
        state.f_urban_target = torch.as_tensor(fu_targ, device=dev, dtype=dtype)
        state.q_anthro_cell = torch.as_tensor(qf_np, device=dev, dtype=dtype)
        # Wet-bulb urban heat + impervious flash-flood diagnostics
        twb_u = np.maximum(t_deg_c - 2.0 + 0.04 * qf_np * np.maximum(fu_next, 0.0), -30.0)
        state.twb_urban_max = torch.as_tensor(twb_u, device=dev, dtype=dtype)
        state.wbgt30_person_days_ann = torch.as_tensor(np.maximum(twb_u - 28.0, 0.0) * 12.0 * np.maximum(pop_next, 0.0) * fu_next, device=dev, dtype=dtype)
        ext_pr = np.maximum(_to_cpu64(acc.extreme_pr_ann_mm).numpy(), 0.0)
        state.urban_flood_loss_frac = torch.as_tensor(np.clip(fu_next * 0.0004 * ext_pr, 0.0, 0.10), device=dev, dtype=dtype)
    else:
        fc_next, fp_next, fnat_next, fi_next = project_maml_land_simplex_np(
            fc_cand, fp_cand, fi_cand, fl_now, is_land_np
        )
    # Synthetic N fertilizer application concentrated on cropland [kg N m^-2 s^-1] (~1e-10..2e-9 peak)
    nf_next = fc_next * fert_cell * 2.5e-10 * is_land_np

    # Write back to GPU state tensors
    state.population = torch.as_tensor(pop_next, device=dev, dtype=dtype)
    state.capital = torch.as_tensor(cap_next, device=dev, dtype=dtype)
    state.tfp_base = torch.as_tensor(tfp_next, device=dev, dtype=dtype)
    state.adaptation_stock = torch.as_tensor(adapt_next, device=dev, dtype=dtype)
    state.gdp_cell = torch.as_tensor(gdp_np, device=dev, dtype=dtype)
    state.tfp_climate_mult = torch.as_tensor(omega_np, device=dev, dtype=dtype)
    state.labor_eff_cell = torch.as_tensor(l_eff_np, device=dev, dtype=dtype)
    state.capital_disaster_depr = torch.as_tensor(delta_clim, device=dev, dtype=dtype)
    state.ag_yield_cell = torch.as_tensor(ag_yield_np, device=dev, dtype=dtype)
    state.f_crop_cell = torch.as_tensor(fc_next, device=dev, dtype=dtype)
    state.f_pasture_cell = torch.as_tensor(fp_next, device=dev, dtype=dtype)
    state.f_nat_cell = torch.as_tensor(fnat_next, device=dev, dtype=dtype)
    state.f_lake_cell = torch.as_tensor(fl_now, device=dev, dtype=dtype)
    state.f_irrig_cell = torch.as_tensor(fi_next, device=dev, dtype=dtype)
    state.n_fert_cell = torch.as_tensor(nf_next, device=dev, dtype=dtype)
    state.energy_cap_cell = torch.as_tensor(ecap_next, device=dev, dtype=dtype)
    state.f_solar_pv_cell = torch.as_tensor(f_pv_out, device=dev, dtype=dtype)

    # Recompute exact nation aggregates & emissions
    state.nation_pop = _aggregate_to_nations_64(state.population, nation_np, k)
    state.nation_gdp = _aggregate_to_nations_64(state.gdp_cell, nation_np, k)
    _update_emissions_from_state(state, mesh, step_dt_yr=dt_y, apply_reserve_depletion=True)
    if use_live:
        state.emis_ch4_glob_tgyr = float(state.emis_ch4_glob_tgyr) + float(state.livestock_ch4_tgyr)

    # Optional long-period nation border re-clustering (disabled by default when period <= 0)
    recl_p = int(getattr(cfg, "socioecon_recluster_period_yr", 0))
    if recl_p > 0 and (state.annual_year_count % recl_p == 0):
        nid_new, _, c_xyz, d_mat = partition_scvt_nations(
            mesh,
            k,
            cell_weights=torch.clamp(state.population * 1.0e-6 + state.niche_suitability, min=1.0e-4),
            recluster_step=state.annual_year_count,
        )
        state.nation_id = nid_new
        state.nation_centroids_xyz = c_xyz
        state.nation_dist_km = d_mat

    return {
        "ok": True,
        "n_nations": k,
        "year": state.annual_year_count,
        "global_pop": float(np.sum(pop_next)),
        "global_gdp_tusd": float(np.sum(gdp_np)),
        "mean_omega_tfp": float(np.sum(omega_np * pop_next) / max(float(np.sum(pop_next)), 1.0)),
        "emis_co2_pgc_yr": state.emis_co2_glob_pgc_yr,
        "cbam_active": state.cbam_active,
        "sai_so2_tgyr": state.sai_so2_glob_tgyr,
        "dominant_bloc_leader_id": int(state.dominant_bloc_leader_id),
        "dominant_bloc_power_share": float(state.dominant_bloc_power_share),
        "mean_market_integration": float(state.mean_market_integration),
        "mean_bilateral_tariff": float(state.mean_bilateral_tariff),
        "global_trust": state.global_trust,
        "learn_eff": learn_eff,
        "global_biofuel_ej_yr": float(np.sum(e_bio_b)),
        "mig_sum_err": float(np.sum(pop_after_mig - pop_post_nat)),
    }


def _get_cabinet_traits_b(state: SocioEconState, b: int) -> tuple[float, float, float]:
    """Return continuous (horizon, openness, redistribution) mandate traits for Nation b."""
    ct = getattr(state, "cabinet_traits", None)
    if isinstance(ct, np.ndarray) and ct.shape == (state.n_nations, 3) and 0 <= b < state.n_nations:
        row = np.clip(np.asarray(ct[b], dtype=np.float64), 0.05, 0.95)
        return float(row[0]), float(row[1]), float(row[2])
    return 0.45, 0.50, 0.45


def build_hesm_telemetry_dict(
    state: SocioEconState,
    mesh: Any,
    *,
    year: int | None = None,
    urban_pop_density_km2: float = 300.0,
) -> dict[str, Any]:
    """Assemble compact JSON-serializable HESM summary for AOBA Studio live monitoring."""
    k = int(state.n_nations)
    pop_np = np.maximum(_to_cpu64(state.population).numpy(), 0.0)
    gdp_np = np.maximum(_to_cpu64(state.gdp_cell).numpy(), 0.0)
    area_km2 = np.maximum(_to_cpu64(mesh.area_cell).numpy() * 1.0e-6, 1.0)
    nid_np = _to_cpu64(state.nation_id).to(torch.int64).numpy()
    omega_np = _to_cpu64(state.tfp_climate_mult).numpy()
    depr_np = _to_cpu64(state.capital_disaster_depr).numpy()
    pop_dens = pop_np / area_km2
    is_urban = (nid_np >= 0) & (pop_dens >= float(urban_pop_density_km2))
    tot_pop = max(float(np.sum(pop_np)), 1.0)
    urban_pop = float(np.sum(pop_np[is_urban])) if is_urban.any() else 0.0

    gmeta = state.governance_meta or {}
    turned_set = set(int(i) for i in gmeta.get("last_turnovers", []))
    cbam_q = float(sum(float(state.bargaining_power_w[b]) for b in range(k) if state.levers.join_cbam[b]))
    sai_ban_q = float(sum(float(state.bargaining_power_w[b]) for b in range(k) if state.levers.sai_moratorium_vote[b]))

    nations: list[dict[str, Any]] = []
    for b in range(k):
        mask = nid_np == b
        p_b = float(state.nation_pop[b]) if b < len(state.nation_pop) else float(np.sum(pop_np[mask]))
        y_b = float(state.nation_gdp[b]) if b < len(state.nation_gdp) else float(np.sum(gdp_np[mask]))
        u_b = float(np.sum(pop_np[mask & is_urban])) / max(p_b, 1.0) if mask.any() else 0.0
        om_b = float(np.sum(omega_np[mask] * pop_np[mask]) / max(float(np.sum(pop_np[mask])), 1.0)) if mask.any() else 1.0
        dp_b = float(np.mean(depr_np[mask])) if mask.any() else 0.0
        g_hist = state.history_nation.get("gdp_growth", [[]])[b] if b < len(state.history_nation.get("gdp_growth", [])) else []
        hw_hist = state.history_nation.get("heatwave_days", [[]])[b] if b < len(state.history_nation.get("heatwave_days", [])) else []
        hl_hist = state.history_nation.get("heat_labor_loss", [[]])[b] if b < len(state.history_nation.get("heat_labor_loss", [])) else []
        disc_map = gmeta.get("discovered_warming_by_nation", {})
        tools_map = gmeta.get("last_tools_by_nation", {})
        thought_map = gmeta.get("last_thought_by_nation", {})
        mem_b = state.cabinet_memory[b] if b < len(state.cabinet_memory) else []
        find_b = state.institutional_findings[b] if b < len(state.institutional_findings) else {}
        h_t, o_t, r_t = _get_cabinet_traits_b(state, b)
        nations.append({
            "id": b,
            "cabinet_traits": {
                "horizon": round(h_t, 3),
                "openness": round(o_t, 3),
                "redistribution": round(r_t, 3),
            },
            "memory_entries": len(mem_b),
            "last_cabinet_memo": str(mem_b[-1].get("memo", ""))[:180] if mem_b else "",
            "verified_findings": list(find_b.keys()),
            "approval": round(float(state.voter_approval[b]), 4),
            "turned_over": bool(b in turned_set),
            "power_w": round(float(state.bargaining_power_w[b]), 5),
            "pop_million": round(p_b * 1.0e-6, 3),
            "urban_share": round(u_b, 4),
            "gdp_tusd": round(y_b, 4),
            "gdp_pc_kusd": round((y_b * 1.0e12 / max(p_b, 1.0)) * 1.0e-3, 2),
            "gdp_growth": round(float(g_hist[-1]) if g_hist else 0.0, 4),
            "food_inflation": round(float(state.nation_food_inflation[b]), 4),
            "energy_inflation": round(float(state.nation_energy_inflation[b]), 4),
            "consumer_inflation": round(float(state.nation_consumer_inflation[b]), 4) if b < len(state.nation_consumer_inflation) else 0.02,
            "public_health_index": round(float(state.nation_public_health_index[b]), 2) if b < len(state.nation_public_health_index) else 78.0,
            "water_security_index": round(float(state.nation_water_security_index[b]), 2) if b < len(state.nation_water_security_index) else 84.0,
            "forest_cover_pct": round(float(state.nation_forest_cover_pct[b]), 1) if b < len(state.nation_forest_cover_pct) else 75.0,
            "poverty_rate_pct": round(float(state.nation_poverty_rate_pct[b]), 1) if b < len(state.nation_poverty_rate_pct) else 28.0,
            "old_age_dep": round(float(state.nation_old_age_dep[b]), 3) if b < len(state.nation_old_age_dep) else 0.10,
            "pop_growth_pct": round(float(state.nation_pop_growth_pct[b]), 2) if b < len(state.nation_pop_growth_pct) else 1.0,
            "trade_loss_pct": round(float(state.nation_trade_loss_pct[b]), 2) if b < len(state.nation_trade_loss_pct) else 0.0,
            "pm25_ugm3": round(float(state.nation_pm25_ugm3[b]), 2) if b < len(state.nation_pm25_ugm3) else 8.0,
            "food_supply_idx": round(float(state.nation_food_supply_idx[b]), 1) if b < len(state.nation_food_supply_idx) else 105.0,
            "unemployment_rate": round(float(state.nation_unemployment_rate[b]), 4) if b < len(state.nation_unemployment_rate) else 0.055,
            "debt_to_gdp": round(float(state.nation_debt_to_gdp[b]), 3) if b < len(state.nation_debt_to_gdp) else 0.35,
            "fiscal_balance": round(float(state.nation_fiscal_balance[b]), 4) if b < len(state.nation_fiscal_balance) else 0.0,
            "income_tax_rate": round(float(state.levers.income_tax_rate[b]), 4) if b < len(getattr(state.levers, "income_tax_rate", [])) else 0.18,
            "import_tariff_rate": round(float(state.levers.import_tariff_rate[b]), 4) if b < len(getattr(state.levers, "import_tariff_rate", [])) else 0.05,
            "social_transfer_rate": round(float(state.levers.social_transfer_rate[b]), 4) if b < len(getattr(state.levers, "social_transfer_rate", [])) else 0.03,
            "healthcare_education_rate": round(float(state.levers.healthcare_education_rate[b]), 4) if b < len(getattr(state.levers, "healthcare_education_rate", [])) else 0.04,
            "rd_innovation_rate": round(float(state.levers.rd_innovation_rate[b]), 4) if b < len(getattr(state.levers, "rd_innovation_rate", [])) else 0.015,
            "align_with_nation_id": int(state.levers.align_with_nation_id[b]) if b < len(getattr(state.levers, "align_with_nation_id", [])) else -1,
            "policy_alignment_strength": round(float(state.levers.policy_alignment_strength[b]), 3) if b < len(getattr(state.levers, "policy_alignment_strength", [])) else 0.0,
            "bloc_leader_id": int(state.nation_bloc_leader_id[b]) if b < len(state.nation_bloc_leader_id) else b,
            "market_integration": round(float(state.nation_market_integration[b]), 3) if b < len(state.nation_market_integration) else 0.0,
            "biofuel_cropland_share": round(float(state.levers.biofuel_cropland_share[b]), 3) if b < len(getattr(state.levers, "biofuel_cropland_share", [])) else 0.02,
            "biofuel_ej_yr": round(float(state.nation_biofuel_ej_yr[b]), 3) if b < len(state.nation_biofuel_ej_yr) else 0.0,
            "oilgas_reserve_pgc": round(float(state.nation_oilgas_reserve_pgc[b]), 2) if b < len(state.nation_oilgas_reserve_pgc) else 0.0,
            "coal_reserve_pgc": round(float(state.nation_coal_reserve_pgc[b]), 2) if b < len(state.nation_coal_reserve_pgc) else 0.0,
            "fuel_trade_balance_tusd": round(float(state.nation_fuel_trade_balance_tusd[b]), 4) if b < len(state.nation_fuel_trade_balance_tusd) else 0.0,
            "power_mix_shares": [round(float(x), 4) for x in state.nation_power_mix_shares[b]] if b < len(state.nation_power_mix_shares) else list(ENERGY_W0_DEFAULT),
            "solar_cf_rel": round(float(state.nation_solar_cf_rel[b]), 3) if b < len(state.nation_solar_cf_rel) else 1.0,
            "wind_cf_rel": round(float(state.nation_wind_cf_rel[b]), 3) if b < len(state.nation_wind_cf_rel) else 1.0,
            "hydro_cf_rel": round(float(state.nation_hydro_cf_rel[b]), 3) if b < len(state.nation_hydro_cf_rel) else 1.0,
            "nuclear_cf_rel": round(float(state.nation_nuclear_cf_rel[b]), 3) if b < len(state.nation_nuclear_cf_rel) else 1.0,
            "solar_pv_area_pct": round(float(state.nation_solar_pv_area_pct[b]), 3) if b < len(state.nation_solar_pv_area_pct) else 0.0,
            "grid_perf_index": round(float(state.nation_grid_perf_index[b]), 1) if b < len(state.nation_grid_perf_index) else 100.0,
            "tfp_mult_omega": round(om_b, 4),
            "disaster_depr": round(dp_b, 5),
            "heatwave_days": round(float(hw_hist[-1]) if hw_hist else 0.0, 1),
            "heat_labor_loss_pct": round(float(hl_hist[-1]) if hl_hist else 0.0, 2),
            "discovered_warming": bool(disc_map.get(str(b), disc_map.get(b, False))),
            "last_tools_used": list(tools_map.get(str(b), tools_map.get(b, []))),
            "last_thought_summary": str(thought_map.get(str(b), thought_map.get(b, "")))[:240],
            "co2_pgc_yr": round(float(state.nation_co2_pgc_yr[b]), 4),
            "ndc_target_frac": round(float(state.levers.ndc_target_frac[b]), 4),
            "ndc_compliance": round(float(state.nation_ndc_compliance[b]), 3),
            "join_cbam": bool(state.levers.join_cbam[b]),
            "climate_finance_rate": round(float(state.levers.climate_finance_rate[b]), 5),
            "sai_so2_tg_yr": round(float(state.levers.sai_so2_tg_yr[b]), 3),
            "sai_moratorium_vote": bool(state.levers.sai_moratorium_vote[b]),
            "carbon_tax_usd_tco2": round(float(state.levers.carbon_tax_usd_tco2[b]), 2),
            "energy_invest_weights": [round(float(x), 4) for x in state.levers.energy_invest_weights[b]],
            "clean_subsidy_rate": round(float(state.levers.clean_subsidy_rate[b]), 4),
            "fossil_subsidy_rate": round(float(state.levers.fossil_subsidy_rate[b]), 4),
            "desulfurization_rate": round(float(state.levers.desulfurization_rate[b]), 4),
            "adaptation_invest_rate": round(float(state.levers.adaptation_invest_rate[b]), 4),
            "ag_expansion_rate": round(float(state.levers.ag_expansion_rate[b]), 4),
            "irrigation_intensity": round(float(state.levers.irrigation_intensity[b]), 4),
            "fertilizer_intensity": round(float(state.levers.fertilizer_intensity[b]), 4),
        })

    return {
        "enabled": True,
        "year": int(state.annual_year_count if year is None else year),
        "last_governance_year": int(state.last_governance_year),
        "n_nations": k,
        "governance_mode": str(gmeta.get("mode", gmeta.get("backend", "heuristic"))),
        "backend_used": str(gmeta.get("backend_used", gmeta.get("backend", "heuristic"))),
        "seed": int(gmeta.get("seed", 42)),
        "inference_calls": int(gmeta.get("inference_calls", 0)),
        "fallback_count": int(gmeta.get("fallback_count", 0)),
        "total_tool_calls": int(gmeta.get("total_tool_calls", 0)),
        "nations_discovered_warming": int(gmeta.get("nations_discovered_warming", 0)),
        "summit_regime_inaugurated": bool(gmeta.get("summit_regime_inaugurated", False)),
        "last_summit_callers": list(gmeta.get("last_summit_callers", [])),
        "global_pop_billion": round(float(np.sum(pop_np)) * 1.0e-9, 4),
        "global_gdp_tusd": round(float(np.sum(gdp_np)), 3),
        "emis_co2_pgc_yr": round(float(state.emis_co2_glob_pgc_yr), 4),
        "emis_ch4_tgyr": round(float(state.emis_ch4_glob_tgyr), 3),
        "emis_n2o_tgnyr": round(float(state.emis_n2o_glob_tgn_yr), 3),
        "fossil_reserve_coal_pgc": round(float(state.fossil_reserve_coal_pgc), 2),
        "fossil_reserve_oilgas_pgc": round(float(state.fossil_reserve_oilgas_pgc), 2),
        "tech_unit_cost": [round(float(x), 4) for x in state.tech_unit_cost],
        "cbam_quorum_weight": round(cbam_q, 4),
        "cbam_active": bool(cbam_q >= CLUB_QUORUM_WEIGHT or state.cbam_active),
        "dominant_bloc_leader_id": int(state.dominant_bloc_leader_id),
        "dominant_bloc_power_share": round(float(state.dominant_bloc_power_share), 4),
        "mean_market_integration": round(float(state.mean_market_integration), 4),
        "mean_bilateral_tariff": round(float(state.mean_bilateral_tariff), 4),
        "global_trust": round(float(state.global_trust), 4),
        "global_biofuel_ej_yr": round(float(np.sum(state.nation_biofuel_ej_yr)), 4),
        "fossil_basin_mode": str(gmeta.get("fossil_basin_mode", "earth_usgs_basins")),
        "sai_ban_weight": round(sai_ban_q, 4),
        "sai_moratorium_active": bool(sai_ban_q >= CLUB_QUORUM_WEIGHT),
        "sai_deployed_tg_so2_yr": round(float(state.sai_so2_glob_tgyr), 3),
        "urban_threshold_km2": float(urban_pop_density_km2),
        "urban_cells_count": int(np.sum(is_urban)),
        "urban_pop_share": round(urban_pop / tot_pop, 4),
        "nations": nations,
        "latest_cop_summit": gmeta.get("latest_cop_summit"),
        "event_log": list(gmeta.get("event_log", []))[-16:],
    }
