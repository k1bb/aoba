"""Anthropogenic Land-Use & Land-Cover Change (LULCC) Boundary Forcing (Cropland, Pasture, Irrigation, N Fertilizer, Urban).

Preserves AOBA's map-free Eco-Evolutionary Optimality (EEO) biosphere philosophy by supplying
only anthropogenic land-management boundary fractions and inputs (LUH2/LUH3-compatible):
- `f_crop [N_cells]` in `[0, 0.95]`: fractional cropland cover per host cell `[-]`
- `f_pasture [N_cells]` in `[0, 0.95]`: fractional managed pasture/rangeland cover `[-]`
- `f_irrig [N_cells]` in `[0, f_crop]`: fractional irrigated cropland cover `[-]`
- `n_fert_kgn_m2s [N_cells]`: synthetic nitrogen fertilizer application flux `[kg N m^-2 s^-1]`
- `f_urban [N_cells]` in `[0, 0.95]`: fractional urban built-up cover per host cell `[-]` (Theme H)

Supported boundary sources (mirroring `anthro_aerosols.py`):
1. **Bundled LUH2/LUH3/HYDE3.2/FAOSTAT-Calibrated Regional Inventory** (`assets/lulcc_cmip7.csv`,
   1850–2025 historical + ScenarioMIP-CMIP7 `vl`, `ln`, `l`, `ml`, `m`, `hl`, `h`, `*_ext` +
   legacy CMIP6 `ssp119`, `ssp245`, `ssp585`, `constant_1850`, `constant_2020`):
   - 8 major regions projected onto any SCVT mesh (`G3`–`G8`) using topographic
     flatness-weighted, area-normalized spatial kernels (`sum(f * area_cell) == A_region`).
   - Urban land uses an independent coastal/lowland kernel (`sigma_topo / 80 m` + SCVT 1st/2nd-ring
     coastal boost + `_URBAN_REGION_LOBES`) so built-up area concentrates in alluvial plains and
     coastal metropolitan corridors rather than inland grain belts.
2. **External Custom Boundary File** (`lulcc_path`):
   - `.csv` (regional schema `scenario,year,region,crop_mkm2,pasture_mkm2,irrig_mkm2,n_fert_tgn_yr[,urban_mkm2]`).
   - `.npz` (2D lat-lon gridded LUH2/LUH3 arrays or pre-binned SCVT arrays, aggregated onto SCVT cells
     via exact spherical Voronoi area-conserving binning on `S^2`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import logging
from pathlib import Path

import numpy as np
import torch

from aoba import constants as C
from aoba.cmip7_scenarios import merge_historical_and_future_rows, normalize_forcing_scenario
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import SURF_LAND, SURF_OCEAN

logger = logging.getLogger(__name__)

TG_YR_TO_KG_S: float = 1.0e9 / (365.2425 * C.SECONDS_PER_DAY)
KG_HA_YR_TO_KG_M2_S: float = 1.0e-4 / (365.2425 * C.SECONDS_PER_DAY)
LULCC_MAX_TOTAL_FRAC: float = 0.95

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_LULCC_CSV = _ASSETS_DIR / "lulcc_cmip7.csv"

# Regional agricultural suitability lobes: (lat_deg, lon_deg, sigma_lat_deg, sigma_lon_deg, rel_weight)
# Masked strictly to ice-free SURF_LAND and modulated by topographic flatness 1 / (1 + sigma_topo / 250 m).
_LULCC_REGION_LOBES: dict[str, list[tuple[float, float, float, float, float]]] = {
    "europe": [
        (50.0, 12.0, 6.5, 11.0, 0.45),
        (51.5, 34.0, 6.5, 13.0, 0.40),
        (42.0, 10.0, 4.5, 11.0, 0.15),
    ],
    "north_america": [
        (42.0, -93.0, 6.5, 11.0, 0.55),
        (51.5, -106.0, 4.5, 9.0, 0.18),
        (33.0, -92.0, 5.5, 9.5, 0.17),
        (22.0, -101.0, 5.0, 6.0, 0.10),
    ],
    "east_asia": [
        (35.0, 115.0, 5.5, 7.5, 0.52),
        (44.5, 125.0, 4.5, 6.5, 0.22),
        (27.0, 112.0, 5.0, 7.5, 0.16),
        (36.0, 136.0, 4.5, 6.5, 0.10),
    ],
    "south_asia": [
        (27.0, 80.5, 4.5, 8.5, 0.58),
        (17.5, 77.5, 5.5, 5.5, 0.42),
    ],
    "southeast_asia": [
        (15.0, 102.5, 5.5, 6.0, 0.42),
        (-6.0, 109.0, 4.5, 9.5, 0.30),
        (-33.5, 145.5, 5.5, 8.5, 0.28),
    ],
    "africa_me": [
        (11.0, 5.0, 6.0, 16.0, 0.34),
        (2.0, 34.0, 8.0, 8.0, 0.26),
        (-25.0, 26.0, 6.5, 8.5, 0.20),
        (34.0, 38.0, 5.5, 11.0, 0.20),
    ],
    "south_america": [
        (-34.0, -61.0, 6.0, 7.5, 0.42),
        (-19.0, -49.0, 7.5, 8.5, 0.40),
        (5.0, -72.0, 6.5, 7.5, 0.18),
    ],
    "central_asia": [
        (52.5, 68.0, 5.0, 16.0, 0.55),
        (41.5, 66.0, 4.5, 10.0, 0.30),
        (54.0, 86.0, 4.5, 11.0, 0.15),
    ],
}

# Metropolitan corridor lobes for Theme H urban built-up area (independent of agricultural plains)
_URBAN_REGION_LOBES: dict[str, list[tuple[float, float, float, float, float]]] = {
    "europe": [
        (51.5, 4.0, 4.0, 6.5, 0.42),     # London–Benelux–Ruhr–Paris
        (45.5, 10.5, 3.5, 6.0, 0.24),    # Northern Italy / Rhine-Alps
        (40.5, -3.5, 3.5, 5.0, 0.14),    # Iberia
        (55.5, 37.5, 4.0, 7.0, 0.20),    # Moscow / Eastern Europe
    ],
    "north_america": [
        (40.5, -75.0, 4.0, 5.5, 0.44),   # BosWash / Great Lakes
        (34.5, -118.0, 4.0, 4.5, 0.24),  # California coast
        (29.8, -95.4, 4.0, 6.0, 0.20),   # Gulf / Texas triangle
        (19.4, -99.1, 3.0, 3.5, 0.12),   # Valley of Mexico
    ],
    "east_asia": [
        (35.7, 139.7, 2.8, 3.5, 0.26),   # Tokyo–Osaka–Seoul belt
        (31.2, 121.5, 3.5, 4.0, 0.30),   # Yangtze Delta
        (22.6, 114.0, 3.0, 3.8, 0.22),   # Pearl River Delta
        (39.9, 116.4, 3.5, 4.5, 0.22),   # Beijing–Tianjin–Bohai
    ],
    "south_asia": [
        (28.6, 77.2, 3.8, 5.5, 0.45),    # Delhi–Indo-Gangetic megacities
        (19.1, 72.9, 3.5, 3.5, 0.28),    # Mumbai–Pune
        (22.6, 88.4, 3.0, 3.5, 0.27),    # Kolkata–Dhaka
    ],
    "southeast_asia": [
        (-6.2, 106.8, 3.0, 5.0, 0.32),   # Java / Jakarta
        (13.8, 100.5, 3.5, 4.5, 0.28),   # Bangkok / Singapore / Manila
        (1.3, 103.8, 3.0, 4.0, 0.18),
        (-33.9, 151.2, 3.5, 4.5, 0.22),  # Sydney–Melbourne
    ],
    "africa_me": [
        (30.0, 31.2, 3.0, 4.0, 0.28),    # Cairo / Nile Delta / Levant
        (6.5, 3.4, 3.5, 4.5, 0.30),      # Lagos / Gulf of Guinea
        (-26.2, 28.0, 3.5, 4.0, 0.22),   # Gauteng / Cape
        (25.2, 55.3, 3.5, 5.0, 0.20),    # Persian Gulf / Riyadh
    ],
    "south_america": [
        (-23.5, -46.6, 3.5, 4.5, 0.42),  # São Paulo–Rio
        (-34.6, -58.4, 3.5, 4.5, 0.28),  # Buenos Aires–Montevideo
        (4.7, -74.1, 4.0, 5.0, 0.18),    # Andean capitals
        (-12.0, -77.0, 3.0, 3.5, 0.12),
    ],
    "central_asia": [
        (41.3, 69.2, 3.5, 5.5, 0.48),    # Tashkent / Fergana / Almaty
        (55.0, 82.9, 4.0, 7.0, 0.52),    # Western Siberian corridor
    ],
}

LULCC_REGION_NAMES: tuple[str, ...] = tuple(_LULCC_REGION_LOBES.keys())


@dataclass
class LULCCInventory:
    """Calendar-driven LULCC boundary inventory projected onto the active SCVT mesh."""

    scenario: str
    # Regional mode: {region: (years, crop_mkm2, pasture_mkm2, irrig_mkm2, n_fert_tgn_yr, urban_mkm2)}
    regional_series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    # Gridded / pre-binned NPZ mode: [N_time, N_cells] arrays
    grid_years: np.ndarray | None = None
    grid_f_crop: np.ndarray | None = None
    grid_f_pasture: np.ndarray | None = None
    grid_f_irrig: np.ndarray | None = None
    grid_n_fert_kgn_m2s: np.ndarray | None = None
    grid_f_urban: np.ndarray | None = None
    # Optional static WUDAPT LCZ morphology & baseline anthropogenic heat [N_cells]
    urban_h_bld_m: torch.Tensor | None = None
    urban_h_over_w: torch.Tensor | None = None
    urban_lambda_p: torch.Tensor | None = None
    urban_gamma_imp: torch.Tensor | None = None
    urban_lcz_class: torch.Tensor | None = None
    urban_q_anthro_wm2: torch.Tensor | None = None
    # Cached SCVT normalized spatial weights `[N_regions, N_cells]` [m^-2] (sum(w * area) == 1)
    region_weights: torch.Tensor | None = None
    urban_region_weights: torch.Tensor | None = None
    region_order: tuple[str, ...] = LULCC_REGION_NAMES
    land_mask: torch.Tensor | None = None
    # Monthly cache to avoid recomputing tensors on every atmospheric step
    _cached_key: tuple[int, int] | None = None
    _cached_fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    _cached_urban_key: tuple[int, int] | None = None
    _cached_urban_fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    last_f_urban: torch.Tensor | None = None


def _build_scvt_lulcc_weights(
    mesh: SCVTMesh,
    regions: tuple[str, ...],
    device: torch.device,
    dtype: torch.dtype,
    sigma_topo_cell: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact area-normalized arable-land spatial weights `[N_regions, N_cells]` [m^-2]."""
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float64)
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float64)
    area_m2 = mesh.area_cell.detach().cpu().numpy().astype(np.float64)
    surf_np = mesh.surf_type.detach().cpu().numpy()
    land_mask_np = (surf_np == SURF_LAND).astype(np.float64)

    if sigma_topo_cell is not None:
        st_np = np.maximum(sigma_topo_cell.detach().cpu().numpy().astype(np.float64), 0.0)
        flatness = 1.0 / (1.0 + st_np / 250.0)
    else:
        flatness = np.ones_like(lat_deg)

    lat_suit = 1.0 / (1.0 + np.exp((np.abs(lat_deg) - 62.0) / 3.0))
    suit_mask = land_mask_np * flatness * lat_suit

    nc = lat_deg.shape[0]
    weights = np.zeros((len(regions), nc), dtype=np.float64)
    for r_idx, r_name in enumerate(regions):
        lobes = _LULCC_REGION_LOBES.get(r_name, [(35.0, 20.0, 20.0, 50.0, 1.0)])
        w = np.zeros(nc, dtype=np.float64)
        for lat0, lon0, slat, slon, rw in lobes:
            dlat = (lat_deg - lat0) / max(slat, 1.0)
            dlon = ((lon_deg - lon0 + 180.0) % 360.0 - 180.0) / max(slon, 1.0)
            w += rw * np.exp(-0.5 * (dlat * dlat + dlon * dlon))
        w_masked = w * suit_mask
        denom = float(np.sum(w_masked * area_m2))
        if denom <= 0.0:
            w_masked = w * land_mask_np
            denom = float(np.sum(w_masked * area_m2))
        if denom > 0.0:
            weights[r_idx] = w_masked / denom

    return (
        torch.as_tensor(weights, device=device, dtype=dtype),
        torch.as_tensor(land_mask_np, device=device, dtype=dtype),
    )


def _build_scvt_urban_weights(
    mesh: SCVTMesh,
    regions: tuple[str, ...],
    device: torch.device,
    dtype: torch.dtype,
    sigma_topo_cell: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build urban area-normalized spatial weights `[N_regions, N_cells]` [m^-2].

    Applies stronger lowland flatness (`sigma_topo / 80 m`), SCVT 1st/2nd-ring coastal
    proximity boost, and metropolitan corridor lobes `_URBAN_REGION_LOBES`.
    """
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float64)
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float64)
    area_m2 = mesh.area_cell.detach().cpu().numpy().astype(np.float64)
    surf_np = mesh.surf_type.detach().cpu().numpy()
    land_mask_np = (surf_np == SURF_LAND).astype(np.float64)
    nc = lat_deg.shape[0]

    if sigma_topo_cell is not None:
        st_np = np.maximum(sigma_topo_cell.detach().cpu().numpy().astype(np.float64), 0.0)
        flatness = 1.0 / (1.0 + st_np / 80.0)
    else:
        flatness = np.ones_like(lat_deg)

    # SCVT 1st/2nd-ring coastal boost
    coast_boost = np.ones(nc, dtype=np.float64)
    coe = getattr(mesh, "cells_on_edge", None)
    if coe is not None and coe.numel() > 0:
        coe_np = coe.detach().cpu().numpy()
        c0 = np.clip(coe_np[0], 0, nc - 1)
        c1 = np.clip(coe_np[1], 0, nc - 1)
        is_ocn = surf_np == SURF_OCEAN
        ring1 = np.zeros(nc, dtype=bool)
        m01 = (surf_np[c0] == SURF_LAND) & is_ocn[c1]
        m10 = (surf_np[c1] == SURF_LAND) & is_ocn[c0]
        ring1[c0[m01]] = True
        ring1[c1[m10]] = True
        ring2 = np.zeros(nc, dtype=bool)
        n01 = (surf_np[c0] == SURF_LAND) & ring1[c1] & (~ring1[c0])
        n10 = (surf_np[c1] == SURF_LAND) & ring1[c0] & (~ring1[c1])
        ring2[c0[n01]] = True
        ring2[c1[n10]] = True
        coast_boost[ring2] = 1.6
        coast_boost[ring1] = 2.6

    lat_suit = 1.0 / (1.0 + np.exp((np.abs(lat_deg) - 62.0) / 3.0))
    suit_mask = land_mask_np * flatness * coast_boost * lat_suit

    weights = np.zeros((len(regions), nc), dtype=np.float64)
    for r_idx, r_name in enumerate(regions):
        lobes = _URBAN_REGION_LOBES.get(
            r_name, _LULCC_REGION_LOBES.get(r_name, [(35.0, 20.0, 20.0, 50.0, 1.0)])
        )
        w = np.zeros(nc, dtype=np.float64)
        for lat0, lon0, slat, slon, rw in lobes:
            dlat = (lat_deg - lat0) / max(slat, 1.0)
            dlon = ((lon_deg - lon0 + 180.0) % 360.0 - 180.0) / max(slon, 1.0)
            w += rw * np.exp(-0.5 * (dlat * dlat + dlon * dlon))
        w_masked = w * suit_mask
        denom = float(np.sum(w_masked * area_m2))
        if denom <= 0.0:
            w_masked = w * land_mask_np
            denom = float(np.sum(w_masked * area_m2))
        if denom > 0.0:
            weights[r_idx] = w_masked / denom

    return torch.as_tensor(weights, device=device, dtype=dtype)


def _read_regional_rows(
    csv_path: Path,
    target_scen: str,
) -> tuple[dict[str, dict[float, tuple[float, float, float, float, float]]], dict[str, dict[float, tuple[float, float, float, float, float]]]]:
    rows_hist: dict[str, dict[float, tuple[float, float, float, float, float]]] = {r: {} for r in LULCC_REGION_NAMES}
    rows_fut: dict[str, dict[float, tuple[float, float, float, float, float]]] = {r: {} for r in LULCC_REGION_NAMES}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = set(reader.fieldnames or [])
        has_region = "region" in fnames
        has_scen = "scenario" in fnames
        for row in reader:
            try:
                yr = float(row["year"])
                crop = float(row.get("crop_mkm2", 0.0) or 0.0)
                past = float(row.get("pasture_mkm2", 0.0) or 0.0)
                irrig = float(row.get("irrig_mkm2", 0.0) or 0.0)
                nfert = float(row.get("n_fert_tgn_yr", 0.0) or 0.0)
                urban = float(row.get("urban_mkm2", 0.0) or 0.0)
            except (KeyError, ValueError, TypeError):
                continue
            sc = str(row.get("scenario", "historical")).strip().lower() if has_scen else "historical"
            if has_region:
                reg = str(row["region"]).strip().lower()
                if reg not in rows_hist:
                    rows_hist[reg] = {}
                    rows_fut[reg] = {}
                if sc == "historical":
                    rows_hist[reg][yr] = (crop, past, irrig, nfert, urban)
                elif sc == target_scen:
                    rows_fut[reg][yr] = (crop, past, irrig, nfert, urban)
            else:
                shares = {
                    "europe": 0.14, "north_america": 0.14, "east_asia": 0.11, "south_asia": 0.14,
                    "southeast_asia": 0.10, "africa_me": 0.18, "south_america": 0.10, "central_asia": 0.09,
                }
                for reg, sh in shares.items():
                    if sc == "historical" or not has_scen:
                        rows_hist[reg][yr] = (crop * sh, past * sh, irrig * sh, nfert * sh, urban * sh)
                    elif sc == target_scen:
                        rows_fut[reg][yr] = (crop * sh, past * sh, irrig * sh, nfert * sh, urban * sh)
    return rows_hist, rows_fut


def _load_lulcc_regional_csv(
    csv_path: Path,
    scenario: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load historical (1850-2025) + future ScenarioMIP-CMIP7 or legacy SSP regional LULCC series."""
    norm = normalize_forcing_scenario(scenario)
    scen_key = norm.key

    rows_hist, rows_fut = _read_regional_rows(csv_path, scen_key)
    has_any_fut = any(len(v) > 0 for v in rows_fut.values())

    # Explicit logged fallback for CMIP7 `l` / `l_ext` until UofMD-landState-l-* is published:
    # area-conserving 0.5 * (vl + ml) blend.
    if (not has_any_fut) and scen_key in ("l", "l_ext"):
        k_vl = "vl_ext" if scen_key == "l_ext" else "vl"
        k_ml = "ml_ext" if scen_key == "l_ext" else "ml"
        _, fut_vl = _read_regional_rows(csv_path, k_vl)
        _, fut_ml = _read_regional_rows(csv_path, k_ml)
        if any(fut_vl.values()) and any(fut_ml.values()):
            logger.warning(
                "LUH3 dataset lacks dedicated %r rows in %s; using area-conserving 0.5*(%s + %s) fallback.",
                scen_key, csv_path.name, k_vl, k_ml,
            )
            for reg in rows_fut:
                common_yrs = sorted(set(fut_vl.get(reg, {}).keys()) & set(fut_ml.get(reg, {}).keys()))
                for yr in common_yrs:
                    a = fut_vl[reg][yr]
                    b = fut_ml[reg][yr]
                    rows_fut[reg][yr] = tuple(0.5 * (a[j] + b[j]) for j in range(5))  # type: ignore[assignment]

    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for reg in rows_hist:
        merged = merge_historical_and_future_rows(rows_hist[reg], rows_fut[reg], norm)
        if not merged:
            continue
        yrs = np.array(sorted(merged.keys()), dtype=np.float64)
        c_a = np.array([merged[y][0] for y in yrs], dtype=np.float64)
        p_a = np.array([merged[y][1] for y in yrs], dtype=np.float64)
        i_a = np.array([merged[y][2] for y in yrs], dtype=np.float64)
        n_a = np.array([merged[y][3] for y in yrs], dtype=np.float64)
        u_a = np.array([merged[y][4] for y in yrs], dtype=np.float64)
        series[reg] = (yrs, c_a, p_a, i_a, n_a, u_a)
    return series


def spherical_voronoi_bin_to_scvt(
    src_lat_deg: np.ndarray,
    src_lon_deg: np.ndarray,
    src_area_m2: np.ndarray,
    src_fields: dict[str, np.ndarray],
    mesh: SCVTMesh,
    *,
    block_size: int = 8192,
    land_only: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Area-conservingly bin gridded `(N_src,)` fields into SCVT spherical Voronoi cells on `S^2`.

    For each target cell `i` (restricted to `SURF_LAND` when `land_only=True`, or all
    global cells when `land_only=False` for land+shipping inventories), computes:
        f_{X,i}(t) = sum_{g in V_i} A_g * f_{X,g}(t) / sum_{g in V_i} A_g
    Returns `(binned_dict, denom_area_m2)` where `binned_dict[k]` has shape `[T, N_cells]`
    (or `[N_cells]` for 1D static arrays).
    """
    nc = int(mesh.n_cells)
    surf_np = mesh.surf_type.detach().cpu().numpy()
    target_idx = np.nonzero(surf_np == SURF_LAND)[0] if land_only else np.arange(nc, dtype=np.int64)
    if target_idx.size == 0:
        out_empty = {
            k: np.zeros((v.shape[0], nc) if v.ndim == 2 else (nc,), dtype=np.float32)
            for k, v in src_fields.items()
        }
        return out_empty, np.zeros(nc, dtype=np.float64)

    c_lat = mesh.lat_cell.detach().cpu().numpy().astype(np.float64)[target_idx]
    c_lon = mesh.lon_cell.detach().cpu().numpy().astype(np.float64)[target_idx]
    scvt_xyz = np.column_stack([
        np.cos(c_lat) * np.cos(c_lon),
        np.cos(c_lat) * np.sin(c_lon),
        np.sin(c_lat),
    ])

    g_lat = np.deg2rad(src_lat_deg.astype(np.float64))
    g_lon = np.deg2rad(src_lon_deg.astype(np.float64))
    src_xyz = np.column_stack([
        np.cos(g_lat) * np.cos(g_lon),
        np.cos(g_lat) * np.sin(g_lon),
        np.sin(g_lat),
    ])
    n_src = src_xyz.shape[0]
    assign_local = np.empty(n_src, dtype=np.int64)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(scvt_xyz)
        _, assign_local = tree.query(src_xyz, k=1)
    except Exception:
        # Chunked S^2 inner-product maximization fallback (no scipy required)
        scvt_t = scvt_xyz.T
        for s0 in range(0, n_src, block_size):
            s1 = min(n_src, s0 + block_size)
            dots = src_xyz[s0:s1] @ scvt_t
            assign_local[s0:s1] = np.argmax(dots, axis=1)

    assign_cell = target_idx[assign_local]
    w_src = np.maximum(src_area_m2.astype(np.float64), 0.0)
    denom = np.bincount(assign_cell, weights=w_src, minlength=nc).astype(np.float64)
    safe_den = np.where(denom > 0.0, denom, 1.0)

    out: dict[str, np.ndarray] = {}
    for key, arr in src_fields.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            num = np.bincount(assign_cell, weights=a * w_src, minlength=nc)
            out[key] = np.where(denom > 0.0, num / safe_den, 0.0).astype(np.float32)
        elif a.ndim == 2:
            nt = a.shape[0]
            res = np.zeros((nt, nc), dtype=np.float32)
            for ti in range(nt):
                num = np.bincount(assign_cell, weights=a[ti] * w_src, minlength=nc)
                res[ti] = np.where(denom > 0.0, num / safe_den, 0.0).astype(np.float32)
            out[key] = res
        else:
            raise ValueError(f"Unsupported field ndim={a.ndim} for {key!r}")
    return out, denom


def _load_lulcc_gridded_npz(
    npz_path: Path,
    mesh: SCVTMesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load pre-binned SCVT or 2D lat-lon gridded LUH2/LUH3 `.npz` via spherical Voronoi binning."""
    nc = int(mesh.n_cells)
    surf_np = mesh.surf_type.detach().cpu().numpy()
    land_m = (surf_np == SURF_LAND).astype(np.float32)[None, :]
    extra_static: dict[str, np.ndarray] = {}

    with np.load(npz_path) as data:
        years = np.asarray(data["years"], dtype=np.float64).reshape(-1)
        crop_raw = np.asarray(data["f_crop"], dtype=np.float64)
        # Case 1: already pre-binned directly onto this SCVT mesh `[T, N_cells]`
        if crop_raw.ndim == 2 and crop_raw.shape[1] == nc:
            fc = np.clip(crop_raw, 0.0, LULCC_MAX_TOTAL_FRAC).astype(np.float32) * land_m
            fp = (
                np.clip(np.asarray(data["f_pasture"], dtype=np.float64), 0.0, LULCC_MAX_TOTAL_FRAC).astype(np.float32) * land_m
                if "f_pasture" in data else np.zeros_like(fc)
            )
            fi = (
                np.clip(np.asarray(data["f_irrig"], dtype=np.float64), 0.0, LULCC_MAX_TOTAL_FRAC).astype(np.float32) * land_m
                if "f_irrig" in data else np.zeros_like(fc)
            )
            fi = np.minimum(fi, fc)
            if "n_fert" in data:
                nf = np.maximum(np.asarray(data["n_fert"], dtype=np.float64), 0.0).astype(np.float32) * land_m
            elif "n_fert_kg_ha_yr" in data:
                nf = np.maximum(np.asarray(data["n_fert_kg_ha_yr"], dtype=np.float64) * KG_HA_YR_TO_KG_M2_S, 0.0).astype(np.float32) * land_m
            else:
                nf = np.zeros_like(fc)
            fu = (
                np.clip(np.asarray(data["f_urban"], dtype=np.float64), 0.0, LULCC_MAX_TOTAL_FRAC).astype(np.float32) * land_m
                if "f_urban" in data else np.zeros_like(fc)
            )
            for k in ("h_bld_m", "h_over_w", "lambda_p", "gamma_imp", "lcz_class", "q_anthro_wm2"):
                if k in data:
                    arr_k = np.asarray(data[k], dtype=np.float32)
                    if arr_k.ndim == 1 and arr_k.shape[0] == nc:
                        extra_static[k] = arr_k * land_m[0]
            return years, fc, fp, fi, nf, fu, extra_static

        # Case 2: 2D lat-lon grid `[T, n_lat, n_lon]` -> exact S^2 spherical Voronoi binning
        lat_g = np.asarray(data["lat_deg"], dtype=np.float64).reshape(-1)
        lon_g = np.asarray(data["lon_deg"], dtype=np.float64).reshape(-1)
        past_raw = np.asarray(data["f_pasture"], dtype=np.float64) if "f_pasture" in data else np.zeros_like(crop_raw)
        irrig_raw = np.asarray(data["f_irrig"], dtype=np.float64) if "f_irrig" in data else np.zeros_like(crop_raw)
        urban_raw = np.asarray(data["f_urban"], dtype=np.float64) if "f_urban" in data else np.zeros_like(crop_raw)
        if "n_fert" in data:
            nfert_raw = np.asarray(data["n_fert"], dtype=np.float64)
        elif "n_fert_kg_ha_yr" in data:
            nfert_raw = np.asarray(data["n_fert_kg_ha_yr"], dtype=np.float64) * KG_HA_YR_TO_KG_M2_S
        else:
            nfert_raw = np.zeros_like(crop_raw)

        n_lat, n_lon = lat_g.size, lon_g.size
        dlat = abs(float(np.median(np.diff(lat_g)))) if n_lat > 1 else 1.0
        dlon = abs(float(np.median(np.diff(lon_g)))) if n_lon > 1 else 1.0
        if "carea_land" in data:
            area_2d = np.maximum(np.asarray(data["carea_land"], dtype=np.float64), 0.0)
        elif "carea" in data:
            icw = np.asarray(data["icwtr"], dtype=np.float64) if "icwtr" in data else 0.0
            area_2d = np.maximum(np.asarray(data["carea"], dtype=np.float64) * np.maximum(1.0 - icw, 0.0), 0.0)
        else:
            r2 = float(C.EARTH_RADIUS) ** 2
            cos_lat = np.maximum(np.cos(np.deg2rad(lat_g)), 1.0e-6)
            area_2d = (r2 * np.deg2rad(dlat) * np.deg2rad(dlon) * cos_lat)[:, None] * np.ones((1, n_lon))

        lat_2d, lon_2d = np.meshgrid(lat_g, lon_g, indexing="ij")
        src_fields: dict[str, np.ndarray] = {
            "f_crop": crop_raw.reshape(len(years), -1),
            "f_pasture": past_raw.reshape(len(years), -1),
            "f_irrig": irrig_raw.reshape(len(years), -1),
            "n_fert": nfert_raw.reshape(len(years), -1),
            "f_urban": urban_raw.reshape(len(years), -1),
        }
        static_keys: list[str] = []
        for k in ("h_bld_m", "h_over_w", "lambda_p", "gamma_imp", "lcz_class", "q_anthro_wm2"):
            if k in data:
                arr_k = np.asarray(data[k], dtype=np.float64)
                if arr_k.ndim == 2 and arr_k.shape == (n_lat, n_lon):
                    src_fields[k] = arr_k.reshape(-1)
                    static_keys.append(k)

    # Filter strictly to nonzero-area land source pixels when present
    a_flat = area_2d.reshape(-1)
    valid = a_flat > 0.0
    if not np.any(valid):
        valid = np.ones_like(a_flat, dtype=bool)
    f_filt = {k: (v[:, valid] if v.ndim == 2 else v[valid]) for k, v in src_fields.items()}
    binned, _ = spherical_voronoi_bin_to_scvt(
        lat_2d.reshape(-1)[valid],
        lon_2d.reshape(-1)[valid],
        a_flat[valid],
        f_filt,
        mesh,
    )
    fc = np.clip(binned["f_crop"], 0.0, LULCC_MAX_TOTAL_FRAC) * land_m
    fp = np.clip(binned["f_pasture"], 0.0, LULCC_MAX_TOTAL_FRAC) * land_m
    fi = np.minimum(np.clip(binned["f_irrig"], 0.0, LULCC_MAX_TOTAL_FRAC) * land_m, fc)
    nf = np.maximum(binned["n_fert"], 0.0) * land_m
    fu = np.clip(binned["f_urban"], 0.0, LULCC_MAX_TOTAL_FRAC) * land_m
    for k in static_keys:
        extra_static[k] = binned[k] * land_m[0]
    return years, fc.astype(np.float32), fp.astype(np.float32), fi.astype(np.float32), nf.astype(np.float32), fu.astype(np.float32), extra_static


def init_lulcc_inventory(
    mesh: SCVTMesh,
    scenario: str = "historical",
    custom_path: str = "",
    sigma_topo_cell: torch.Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> LULCCInventory:
    """Initialize LULCC inventory and precompute SCVT agricultural and urban spatial weights."""
    dev = device if device is not None else mesh.lat_cell.device
    norm = normalize_forcing_scenario(scenario or "historical")
    scen = norm.key
    cp = Path(str(custom_path).strip()).expanduser() if str(custom_path or "").strip() else None

    if cp is not None and cp.is_file() and cp.suffix.lower() == ".npz":
        yrs, fc, fp, fi, nf, fu, extra_static = _load_lulcc_gridded_npz(cp, mesh)
        land_m = (mesh.surf_type.to(dev) == SURF_LAND).to(dtype)

        def _opt_t(k: str) -> torch.Tensor | None:
            return torch.as_tensor(extra_static[k], device=dev, dtype=dtype) if k in extra_static else None

        return LULCCInventory(
            scenario=scen,
            grid_years=yrs,
            grid_f_crop=fc,
            grid_f_pasture=fp,
            grid_f_irrig=fi,
            grid_n_fert_kgn_m2s=nf,
            grid_f_urban=fu,
            urban_h_bld_m=_opt_t("h_bld_m"),
            urban_h_over_w=_opt_t("h_over_w"),
            urban_lambda_p=_opt_t("lambda_p"),
            urban_gamma_imp=_opt_t("gamma_imp"),
            urban_lcz_class=_opt_t("lcz_class"),
            urban_q_anthro_wm2=_opt_t("q_anthro_wm2"),
            land_mask=land_m,
        )

    csv_p = cp if (cp is not None and cp.is_file()) else DEFAULT_LULCC_CSV
    series = _load_lulcc_regional_csv(csv_p, scen)
    reg_order = tuple(r for r in LULCC_REGION_NAMES if r in series) + tuple(
        r for r in series if r not in LULCC_REGION_NAMES
    )
    weights, land_m = _build_scvt_lulcc_weights(
        mesh, reg_order, device=dev, dtype=dtype, sigma_topo_cell=sigma_topo_cell
    )
    u_weights = _build_scvt_urban_weights(
        mesh, reg_order, device=dev, dtype=dtype, sigma_topo_cell=sigma_topo_cell
    )
    return LULCCInventory(
        scenario=scen,
        regional_series=series,
        region_weights=weights,
        urban_region_weights=u_weights,
        region_order=reg_order,
        land_mask=land_m,
    )


def _effective_year(scen: str, decimal_year: float) -> float:
    if scen in ("constant_1850", "const_1850", "picontrol"):
        return 1850.0
    if scen in ("constant_2020", "const_2020", "present", "present_day"):
        return 2020.0
    if scen.startswith(("constant_", "const_")):
        norm = normalize_forcing_scenario(scen, allow_unknown=True)
        if norm.fixed_year is not None:
            return float(norm.fixed_year)
    return float(decimal_year)


def eval_lulcc_fields(
    inv: LULCCInventory,
    decimal_year: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(f_crop, f_pasture, f_irrig, n_fert_kgn_m2s)` on host cells `[N_cells]`.

    Preserves exact 4-tuple return signature and 0-ULP parity when `enable_maml_urban=False`.
    """
    yr_eff = _effective_year(inv.scenario, decimal_year)
    yr_bin = int(round(yr_eff * 12.0))
    cache_key = (yr_bin, 0)
    if inv._cached_key == cache_key and inv._cached_fields is not None:
        c0, c1, c2, c3 = inv._cached_fields
        if c0.device == device and c0.dtype == dtype:
            return c0, c1, c2, c3

    if inv.grid_years is not None and inv.grid_f_crop is not None:
        yrs = inv.grid_years
        if yr_eff <= yrs[0]:
            fc, fp, fi, nf = inv.grid_f_crop[0], inv.grid_f_pasture[0], inv.grid_f_irrig[0], inv.grid_n_fert_kgn_m2s[0]
        elif yr_eff >= yrs[-1]:
            fc, fp, fi, nf = inv.grid_f_crop[-1], inv.grid_f_pasture[-1], inv.grid_f_irrig[-1], inv.grid_n_fert_kgn_m2s[-1]
        else:
            idx = int(np.searchsorted(yrs, yr_eff, side="right")) - 1
            idx = max(0, min(len(yrs) - 2, idx))
            w = float((yr_eff - yrs[idx]) / max(yrs[idx + 1] - yrs[idx], 1.0e-9))
            fc = (1.0 - w) * inv.grid_f_crop[idx] + w * inv.grid_f_crop[idx + 1]
            fp = (1.0 - w) * inv.grid_f_pasture[idx] + w * inv.grid_f_pasture[idx + 1]
            fi = (1.0 - w) * inv.grid_f_irrig[idx] + w * inv.grid_f_irrig[idx + 1]
            nf = (1.0 - w) * inv.grid_n_fert_kgn_m2s[idx] + w * inv.grid_n_fert_kgn_m2s[idx + 1]
        out = (
            torch.as_tensor(fc, device=device, dtype=dtype),
            torch.as_tensor(fp, device=device, dtype=dtype),
            torch.as_tensor(fi, device=device, dtype=dtype),
            torch.as_tensor(nf, device=device, dtype=dtype),
        )
        inv._cached_key = cache_key
        inv._cached_fields = out
        return out

    assert inv.region_weights is not None
    n_reg = len(inv.region_order)
    crop_m2 = np.zeros(n_reg, dtype=np.float64)
    past_m2 = np.zeros(n_reg, dtype=np.float64)
    irrig_m2 = np.zeros(n_reg, dtype=np.float64)
    nfert_kgs = np.zeros(n_reg, dtype=np.float64)

    for r_idx, reg in enumerate(inv.region_order):
        yrs, c_a, p_a, i_a, n_a = inv.regional_series[reg][:5]
        crop_m2[r_idx] = max(float(np.interp(yr_eff, yrs, c_a)), 0.0) * 1.0e12
        past_m2[r_idx] = max(float(np.interp(yr_eff, yrs, p_a)), 0.0) * 1.0e12
        irrig_m2[r_idx] = max(float(np.interp(yr_eff, yrs, i_a)), 0.0) * 1.0e12
        nfert_kgs[r_idx] = max(float(np.interp(yr_eff, yrs, n_a)), 0.0) * TG_YR_TO_KG_S

    w_mat = inv.region_weights.to(device=device, dtype=dtype)
    land_m = inv.land_mask.to(device=device, dtype=dtype) if inv.land_mask is not None else torch.ones((w_mat.shape[1],), device=device, dtype=dtype)

    v_crop = torch.as_tensor(crop_m2, device=device, dtype=dtype)
    v_past = torch.as_tensor(past_m2, device=device, dtype=dtype)
    v_irrig = torch.as_tensor(irrig_m2, device=device, dtype=dtype)
    v_nfert = torch.as_tensor(nfert_kgs, device=device, dtype=dtype)

    f_crop = torch.clamp(torch.matmul(v_crop, w_mat), 0.0, LULCC_MAX_TOTAL_FRAC) * land_m
    f_past = torch.minimum(torch.clamp(torch.matmul(v_past, w_mat), min=0.0), torch.clamp(LULCC_MAX_TOTAL_FRAC - f_crop, min=0.0)) * land_m
    f_irrig = torch.minimum(torch.clamp(torch.matmul(v_irrig, w_mat), min=0.0), f_crop) * land_m
    n_fert = torch.clamp(torch.matmul(v_nfert, w_mat), min=0.0) * land_m

    out = (f_crop, f_past, f_irrig, n_fert)
    inv._cached_key = cache_key
    inv._cached_fields = out
    return out


def eval_lulcc_fields_with_urban(
    inv: LULCCInventory,
    decimal_year: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    f_lake_cell: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return priority-clipped `(f_crop, f_pasture, f_irrig, n_fert_kgn_m2s, f_urban)` `[N_cells]`.

    Priority order: lake -> urban -> cropland (irrigated first) -> pasture -> natural EEO
    subject to `f_max = min(0.95, max(1 - f_lake - 0.02, 0))` (Theme H 5-simplex closure).
    """
    yr_eff = _effective_year(inv.scenario, decimal_year)
    yr_bin = int(round(yr_eff * 12.0))
    cache_key = (yr_bin, 1 if f_lake_cell is not None else 0)
    if inv._cached_urban_key == cache_key and inv._cached_urban_fields is not None:
        c0, c1, c2, c3, c4 = inv._cached_urban_fields
        if c0.device == device and c0.dtype == dtype:
            return c0, c1, c2, c3, c4

    fc_raw, fp_raw, fi_raw, nf = eval_lulcc_fields(inv, decimal_year, device=device, dtype=dtype)
    land_m = inv.land_mask.to(device=device, dtype=dtype) if inv.land_mask is not None else torch.ones_like(fc_raw)

    if inv.grid_years is not None and inv.grid_f_urban is not None:
        yrs = inv.grid_years
        if yr_eff <= yrs[0]:
            fu_np = inv.grid_f_urban[0]
        elif yr_eff >= yrs[-1]:
            fu_np = inv.grid_f_urban[-1]
        else:
            idx = int(np.searchsorted(yrs, yr_eff, side="right")) - 1
            idx = max(0, min(len(yrs) - 2, idx))
            w = float((yr_eff - yrs[idx]) / max(yrs[idx + 1] - yrs[idx], 1.0e-9))
            fu_np = (1.0 - w) * inv.grid_f_urban[idx] + w * inv.grid_f_urban[idx + 1]
        fu_raw = torch.as_tensor(fu_np, device=device, dtype=dtype) * land_m
    elif inv.urban_region_weights is not None:
        n_reg = len(inv.region_order)
        urb_m2 = np.zeros(n_reg, dtype=np.float64)
        for r_idx, reg in enumerate(inv.region_order):
            row_tup = inv.regional_series[reg]
            yrs = row_tup[0]
            u_a = row_tup[5] if len(row_tup) >= 6 else np.zeros_like(yrs)
            urb_m2[r_idx] = max(float(np.interp(yr_eff, yrs, u_a)), 0.0) * 1.0e12
        uw_mat = inv.urban_region_weights.to(device=device, dtype=dtype)
        v_urb = torch.as_tensor(urb_m2, device=device, dtype=dtype)
        fu_raw = torch.clamp(torch.matmul(v_urb, uw_mat), min=0.0) * land_m
    else:
        fu_raw = torch.zeros_like(fc_raw)

    if f_lake_cell is not None:
        fl = torch.clamp(f_lake_cell.to(device=device, dtype=dtype), 0.0, 0.85)
        f_max = torch.clamp(1.0 - fl - 0.02, min=0.0, max=LULCC_MAX_TOTAL_FRAC)
    else:
        f_max = torch.full_like(fc_raw, LULCC_MAX_TOTAL_FRAC)

    f_urban = torch.minimum(torch.clamp(fu_raw, min=0.0), f_max) * land_m
    f_crop = torch.minimum(torch.clamp(fc_raw, min=0.0), torch.clamp(f_max - f_urban, min=0.0)) * land_m
    f_past = torch.minimum(torch.clamp(fp_raw, min=0.0), torch.clamp(f_max - f_urban - f_crop, min=0.0)) * land_m
    f_irrig = torch.minimum(torch.clamp(fi_raw, min=0.0), f_crop) * land_m

    out = (f_crop, f_past, f_irrig, nf, f_urban)
    inv._cached_urban_key = cache_key
    inv._cached_urban_fields = out
    inv.last_f_urban = f_urban
    return out
