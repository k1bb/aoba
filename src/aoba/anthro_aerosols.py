"""Anthropogenic Aerosol Emissions Boundary Forcing (SO2 -> SO4, BC, OC).

Provides calendar-driven anthropogenic surface aerosol emission fluxes `[kg m^-2 s^-1]`
for AOBA's prognostic 3D aerosol module (`aerosols.py`), coupling directly into:
- 3D FCT transport, PBL turbulent mixing, gravitational settling, dry/wet deposition
- RH-dependent 550 nm AOD and SW/LW direct radiative forcing (`enable_aerosol_rad_forcing`)
- Hygroscopic CCN number concentration for 2-moment cloud microphysics (Twomey/Albrecht)
- Surface BC deposition onto snow and sea ice (`enable_snow_bc_darkening`)

Supported boundary sources:
1. **Bundled CEDS / CMIP6–CMIP7 Regional Inventory** (`assets/anthro_aerosols_cmip7.csv`,
   1850–2025 historical + SSP1-1.9 / SSP2-4.5 / SSP5-8.5 / `co2_coupled` / `constant_1850` / `constant_2020`):
   - 8 major industrial & shipping regions projected onto any SCVT mesh (`G3`–`G8`) using
     exact area-normalized spatial kernels (`sum(w_r * area_cell) == 1.0`), guaranteeing
     resolution-independent global and regional emission integrals in `Tg yr^-1`.
2. **External Custom Boundary File** (`anthro_aerosol_path`):
   - `.csv` (same regional schema `scenario,year,region,so2_tg_yr,bc_tg_yr,oc_tg_yr` or
     simple global `year,so2_tg_yr,bc_tg_yr,oc_tg_yr`).
   - `.npz` (2D lat-lon gridded arrays `years`, `lat_deg`, `lon_deg`, plus `so2` or `so4`,
     `bc`, `oc` in `[kg m^-2 s^-1]`, nearest-neighbor interpolated onto the active SCVT mesh).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import SURF_LAND, SURF_OCEAN

# Tropospheric SO2 -> SO4^2- effective mass conversion factor:
# ~65% of emitted SO2 oxidizes in-atmosphere to SO4^2- (35% dry-deposits as SO2 gas),
# and M(SO4)/M(SO2) = 96.06 / 64.06 = 1.4995 -> 0.65 * 1.4995 = 0.9747 kg SO4 / kg SO2.
SO2_TO_SO4_MASS_FACTOR: float = 0.65 * (96.06 / 64.06)
TG_YR_TO_KG_S: float = 1.0e9 / (365.2425 * C.SECONDS_PER_DAY)

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_ANTHRO_CSV = _ASSETS_DIR / "anthro_aerosols_cmip7.csv"

# Regional emission centers: (lat_deg, lon_deg, sigma_lat_deg, sigma_lon_deg, rel_weight)
# Land regions are masked to SURF_LAND; shipping is masked to SURF_OCEAN.
_REGION_LOBES: dict[str, tuple[str, list[tuple[float, float, float, float, float]]]] = {
    "europe": (
        "land",
        [
            (50.5, 11.0, 6.5, 10.0, 0.55),   # Western & Central Europe
            (53.0, 32.0, 7.5, 14.0, 0.30),   # Eastern Europe / Western Russia
            (42.0, 14.0, 5.0, 11.0, 0.15),   # Mediterranean / Southern Europe
        ],
    ),
    "north_america": (
        "land",
        [
            (40.5, -83.0, 6.5, 11.0, 0.62),  # US Midwest & East Coast
            (31.5, -97.0, 6.0, 9.0, 0.20),   # US South / Gulf / Mexico
            (37.0, -120.0, 6.0, 6.0, 0.18),  # US West Coast
        ],
    ),
    "east_asia": (
        "land",
        [
            (34.5, 114.5, 6.5, 8.5, 0.68),   # Eastern China (NCP / Yangtze / Pearl)
            (41.5, 124.0, 5.0, 7.0, 0.14),   # Northeast China / Korea
            (35.5, 138.0, 4.5, 5.0, 0.18),   # Japan
        ],
    ),
    "south_asia": (
        "land",
        [
            (26.5, 81.0, 5.5, 8.5, 0.65),    # Indo-Gangetic Plain (India / Pakistan / Bangladesh)
            (17.5, 77.5, 6.0, 6.0, 0.35),    # Peninsular India
        ],
    ),
    "southeast_asia": (
        "land",
        [
            (15.5, 103.5, 6.5, 7.0, 0.45),   # Mainland SE Asia
            (-3.0, 110.0, 6.5, 12.0, 0.40),  # Maritime Continent (Java / Sumatra / Malaysia)
            (-32.0, 147.0, 6.0, 9.0, 0.15),  # Eastern Australia
        ],
    ),
    "africa_me": (
        "land",
        [
            (28.0, 46.0, 7.5, 12.0, 0.35),   # Middle East / Persian Gulf
            (8.0, 8.0, 7.5, 14.0, 0.35),     # West & Central Africa
            (-24.0, 28.0, 7.0, 9.0, 0.30),   # Southern & East Africa
        ],
    ),
    "south_america": (
        "land",
        [
            (-23.0, -47.0, 7.5, 8.5, 0.55),  # Southeastern Brazil / Rio-Sao Paulo
            (-34.0, -61.0, 6.5, 7.5, 0.25),  # Argentina / Chile
            (4.0, -72.0, 7.0, 8.0, 0.20),    # Northern Andes / Venezuela / Colombia
        ],
    ),
    "shipping": (
        "ocean",
        [
            (43.0, -35.0, 10.0, 28.0, 0.32), # North Atlantic corridor
            (36.0, 165.0, 10.0, 38.0, 0.30), # North Pacific corridor
            (14.0, 82.0, 9.0, 26.0, 0.24),   # Indian Ocean / Malacca / Red Sea
            (36.0, 15.0, 5.0, 18.0, 0.14),   # Mediterranean / North Sea
        ],
    ),
}

REGION_NAMES: tuple[str, ...] = tuple(_REGION_LOBES.keys())


@dataclass
class AnthroAerosolInventory:
    """Calendar-driven anthropogenic aerosol boundary inventory projected onto the active SCVT mesh."""

    scenario: str
    # Regional mode: {region: (years_np, so2_tg_np, bc_tg_np, oc_tg_np)}
    regional_series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)
    # Gridded NPZ mode: optional pre-interpolated [N_time, N_cells] arrays
    grid_years: np.ndarray | None = None
    grid_so4_kgm2s: np.ndarray | None = None
    grid_bc_kgm2s: np.ndarray | None = None
    grid_oc_kgm2s: np.ndarray | None = None
    # Cached SCVT normalized spatial weights `[N_regions, N_cells]` [m^-2] (sum(w * area) == 1)
    region_weights: torch.Tensor | None = None
    region_order: tuple[str, ...] = REGION_NAMES
    # Per-month cache to avoid recomputing tensors every step
    _cached_key: tuple[int, int, int] | None = None
    _cached_fluxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def _build_scvt_region_weights(
    mesh: SCVTMesh,
    regions: tuple[str, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build exact area-normalized regional emission weights `[N_regions, N_cells]` [m^-2]."""
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float64)
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float64)
    area_m2 = mesh.area_cell.detach().cpu().numpy().astype(np.float64)
    surf_np = mesh.surf_type.detach().cpu().numpy()
    land_mask = (surf_np == SURF_LAND).astype(np.float64)
    ocn_mask = (surf_np == SURF_OCEAN).astype(np.float64)

    nc = lat_deg.shape[0]
    weights = np.zeros((len(regions), nc), dtype=np.float64)
    for r_idx, r_name in enumerate(regions):
        mask_kind, lobes = _REGION_LOBES.get(r_name, ("land", [(35.0, 20.0, 25.0, 60.0, 1.0)]))
        w = np.zeros(nc, dtype=np.float64)
        for lat0, lon0, slat, slon, rw in lobes:
            dlat = (lat_deg - lat0) / max(slat, 1.0)
            dlon = ((lon_deg - lon0 + 180.0) % 360.0 - 180.0) / max(slon, 1.0)
            w += rw * np.exp(-0.5 * (dlat * dlat + dlon * dlon))
        mask = land_mask if mask_kind == "land" else ocn_mask
        w_masked = w * mask
        denom = float(np.sum(w_masked * area_m2))
        if denom <= 0.0:
            denom = float(np.sum(w * area_m2))
            w_masked = w
        if denom > 0.0:
            weights[r_idx] = w_masked / denom
    return torch.as_tensor(weights, device=device, dtype=dtype)


def _load_regional_csv(
    csv_path: Path,
    scenario: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load historical (1850-2025) + optional future scenario regional emissions from CSV."""
    from aoba.cmip7_scenarios import merge_historical_and_future_rows, normalize_forcing_scenario

    norm = normalize_forcing_scenario(scenario)
    scen_key = norm.key

    rows_hist: dict[str, dict[float, tuple[float, float, float]]] = {r: {} for r in REGION_NAMES}
    rows_fut: dict[str, dict[float, tuple[float, float, float]]] = {r: {} for r in REGION_NAMES}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = set(reader.fieldnames or [])
        has_region = "region" in fnames
        has_scen = "scenario" in fnames
        for row in reader:
            try:
                yr = float(row["year"])
                so2 = float(row.get("so2_tg_yr", 0.0) or 0.0)
                bc = float(row.get("bc_tg_yr", 0.0) or 0.0)
                oc = float(row.get("oc_tg_yr", 0.0) or 0.0)
            except (KeyError, ValueError, TypeError):
                continue
            sc = str(row.get("scenario", "historical")).strip().lower() if has_scen else "historical"
            if has_region:
                reg = str(row["region"]).strip().lower()
                if reg not in rows_hist:
                    rows_hist[reg] = {}
                    rows_fut[reg] = {}
                if sc == "historical":
                    rows_hist[reg][yr] = (so2, bc, oc)
                elif sc == scen_key:
                    rows_fut[reg][yr] = (so2, bc, oc)
            else:
                # Global-total fallback CSV: distribute across default 2020 regional shares
                shares = {
                    "europe": 0.09, "north_america": 0.07, "east_asia": 0.25, "south_asia": 0.24,
                    "southeast_asia": 0.10, "africa_me": 0.14, "south_america": 0.06, "shipping": 0.05,
                }
                for reg, sh in shares.items():
                    if sc == "historical" or not has_scen:
                        rows_hist[reg][yr] = (so2 * sh, bc * sh, oc * sh)
                    elif sc == scen_key:
                        rows_fut[reg][yr] = (so2 * sh, bc * sh, oc * sh)

    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for reg in rows_hist:
        merged = merge_historical_and_future_rows(rows_hist[reg], rows_fut[reg], norm)
        if not merged:
            continue
        yrs = np.array(sorted(merged.keys()), dtype=np.float64)
        so2_a = np.array([merged[y][0] for y in yrs], dtype=np.float64)
        bc_a = np.array([merged[y][1] for y in yrs], dtype=np.float64)
        oc_a = np.array([merged[y][2] for y in yrs], dtype=np.float64)
        series[reg] = (yrs, so2_a, bc_a, oc_a)
    return series


def _regular_grid_cell_area_m2(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Exact spherical zone cell areas `[N_lat, N_lon]` [m^2] on a regular lat-lon grid."""
    r_e = float(C.EARTH_RADIUS)
    lat_s = np.asarray(lat_deg, dtype=np.float64)
    lon_s = np.asarray(lon_deg, dtype=np.float64)
    n_lat, n_lon = lat_s.size, lon_s.size
    if n_lat > 1:
        edges = np.empty(n_lat + 1, dtype=np.float64)
        edges[1:-1] = 0.5 * (lat_s[:-1] + lat_s[1:])
        edges[0] = np.clip(lat_s[0] - 0.5 * (lat_s[1] - lat_s[0]), -90.0, 90.0)
        edges[-1] = np.clip(lat_s[-1] + 0.5 * (lat_s[-1] - lat_s[-2]), -90.0, 90.0)
    else:
        edges = np.array([-90.0, 90.0], dtype=np.float64)
    dsin = np.abs(np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1])))
    dlon = np.deg2rad(360.0 / float(max(n_lon, 1)))
    if n_lon > 1:
        diffs = np.diff(np.sort(np.mod(lon_s, 360.0)))
        if diffs.size > 0 and float(np.median(diffs)) > 0.0:
            dlon = np.deg2rad(float(np.median(diffs)))
    return (r_e * r_e * dlon) * dsin[:, None] * np.ones((1, n_lon), dtype=np.float64)


def _load_gridded_npz(npz_path: Path, mesh: SCVTMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load pre-binned SCVT or 2D lat-lon gridded anthropogenic aerosol emissions `.npz`.

    Uses exact spherical Voronoi (`S^2`) area-conserving binning over all cells (land +
    shipping ocean) so global `SO4`, `BC`, and `OC` integrals in `Tg yr^-1` are preserved
    across any SCVT resolution (`AG3`-`AG8`).
    """
    from aoba.lulcc_forcing import spherical_voronoi_bin_to_scvt

    nc = int(mesh.n_cells)
    with np.load(npz_path) as data:
        years = np.asarray(data["years"], dtype=np.float64).reshape(-1)
        so4_raw = (
            np.asarray(data["so4"], dtype=np.float64)
            if "so4" in data
            else np.asarray(data["so2"], dtype=np.float64) * SO2_TO_SO4_MASS_FACTOR
        )
        bc_raw = np.asarray(data["bc"], dtype=np.float64) if "bc" in data else np.zeros_like(so4_raw)
        oc_raw = np.asarray(data["oc"], dtype=np.float64) if "oc" in data else np.zeros_like(so4_raw)
        # Fast path: pre-binned directly to this SCVT mesh
        if so4_raw.ndim == 2 and so4_raw.shape[1] == nc:
            return (
                years,
                np.maximum(so4_raw, 0.0).astype(np.float32),
                np.maximum(bc_raw, 0.0).astype(np.float32),
                np.maximum(oc_raw, 0.0).astype(np.float32),
            )
        lat_g = np.asarray(data["lat_deg"], dtype=np.float64).reshape(-1)
        lon_g = np.asarray(data["lon_deg"], dtype=np.float64).reshape(-1)
        src_area = (
            np.maximum(np.asarray(data["carea"], dtype=np.float64), 0.0)
            if "carea" in data
            else _regular_grid_cell_area_m2(lat_g, lon_g)
        )

    lat_2d, lon_2d = np.meshgrid(lat_g, lon_g, indexing="ij")
    a_flat = src_area.reshape(-1)
    valid = np.isfinite(a_flat) & (a_flat > 0.0)
    nt = years.size
    binned, denom = spherical_voronoi_bin_to_scvt(
        lat_2d.reshape(-1)[valid],
        lon_2d.reshape(-1)[valid],
        a_flat[valid],
        {
            "so4": np.nan_to_num(so4_raw.reshape(nt, -1)[:, valid], nan=0.0),
            "bc": np.nan_to_num(bc_raw.reshape(nt, -1)[:, valid], nan=0.0),
            "oc": np.nan_to_num(oc_raw.reshape(nt, -1)[:, valid], nan=0.0),
        },
        mesh,
        land_only=False,
    )
    # Exact global integral preservation against SCVT cell area vs source cell area ratio
    scvt_area = mesh.area_cell.detach().cpu().numpy().astype(np.float64)
    scale = np.where((denom > 0.0) & (scvt_area > 0.0), denom / np.maximum(scvt_area, 1.0), 1.0).astype(np.float32)
    so4_c = np.maximum(binned["so4"] * scale[None, :], 0.0).astype(np.float32)
    bc_c = np.maximum(binned["bc"] * scale[None, :], 0.0).astype(np.float32)
    oc_c = np.maximum(binned["oc"] * scale[None, :], 0.0).astype(np.float32)
    return years, so4_c, bc_c, oc_c


def init_anthro_aerosol_inventory(
    mesh: SCVTMesh,
    scenario: str = "ssp245",
    custom_path: str = "",
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> AnthroAerosolInventory:
    """Initialize anthropogenic aerosol inventory and precompute SCVT spatial weights."""
    dev = device if device is not None else mesh.lat_cell.device
    scen = str(scenario or "ssp245").strip().lower()
    cp = Path(str(custom_path).strip()).expanduser() if str(custom_path or "").strip() else None

    if cp is not None and cp.is_file() and cp.suffix.lower() == ".npz":
        yrs, so4_c, bc_c, oc_c = _load_gridded_npz(cp, mesh)
        return AnthroAerosolInventory(
            scenario=scen,
            grid_years=yrs,
            grid_so4_kgm2s=so4_c,
            grid_bc_kgm2s=bc_c,
            grid_oc_kgm2s=oc_c,
        )

    csv_p = cp if (cp is not None and cp.is_file()) else DEFAULT_ANTHRO_CSV
    series = _load_regional_csv(csv_p, scen)
    reg_order = tuple(r for r in REGION_NAMES if r in series) + tuple(r for r in series if r not in REGION_NAMES)
    weights = _build_scvt_region_weights(mesh, reg_order, device=dev, dtype=dtype)
    return AnthroAerosolInventory(
        scenario=scen,
        regional_series=series,
        region_weights=weights,
        region_order=reg_order,
    )


def eval_anthro_aerosol_fluxes(
    inv: AnthroAerosolInventory,
    decimal_year: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    co2_anthro_pgc_yr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(emis_so4, emis_bc, emis_oc)` surface mass fluxes `[N_cells]` [kg m^-2 s^-1]."""
    scen_l = str(inv.scenario or "").strip().lower()
    if scen_l in ("constant_1850", "const_1850", "picontrol"):
        yr_eff = 1850.0
        yr_bin = 1850 * 12
        yr_eval = 1850.0
    elif scen_l in ("constant_2020", "const_2020"):
        yr_eff = 2020.0
        yr_bin = 2020 * 12
        yr_eval = 2020.0
    elif scen_l.startswith(("constant_", "const_")):
        from aoba.cmip7_scenarios import normalize_forcing_scenario

        norm_sc = normalize_forcing_scenario(scen_l, allow_unknown=True)
        if norm_sc.fixed_year is not None:
            yr_eff = float(norm_sc.fixed_year)
            yr_bin = int(round(yr_eff * 12.0))
            yr_eval = yr_eff
        else:
            yr_eff = float(decimal_year)
            yr_bin = int(math.floor(yr_eff * 12.0))
            yr_eval = (float(yr_bin) + 0.5) / 12.0
    else:
        yr_eff = float(decimal_year)
        # Quantize cache key to monthly bins and evaluate at bin midpoint (yr_bin + 0.5) / 12
        yr_bin = int(math.floor(yr_eff * 12.0))
        yr_eval = (float(yr_bin) + 0.5) / 12.0
    co2_bin = int(round(float(co2_anthro_pgc_yr) * 10.0)) if (inv.scenario == "co2_coupled" and co2_anthro_pgc_yr is not None) else -9999
    cache_key = (yr_bin, co2_bin, 0)
    if inv._cached_key == cache_key and inv._cached_fluxes is not None:
        f0, f1, f2 = inv._cached_fluxes
        if f0.device == device and f0.dtype == dtype:
            return f0, f1, f2

    if inv.grid_years is not None and inv.grid_so4_kgm2s is not None:
        yrs = inv.grid_years
        if yr_eval <= yrs[0]:
            s4, bc, oc = inv.grid_so4_kgm2s[0], inv.grid_bc_kgm2s[0], inv.grid_oc_kgm2s[0]
        elif yr_eval >= yrs[-1]:
            s4, bc, oc = inv.grid_so4_kgm2s[-1], inv.grid_bc_kgm2s[-1], inv.grid_oc_kgm2s[-1]
        else:
            idx = int(np.searchsorted(yrs, yr_eval, side="right")) - 1
            idx = max(0, min(len(yrs) - 2, idx))
            w = float((yr_eval - yrs[idx]) / max(yrs[idx + 1] - yrs[idx], 1.0e-9))
            s4 = (1.0 - w) * inv.grid_so4_kgm2s[idx] + w * inv.grid_so4_kgm2s[idx + 1]
            bc = (1.0 - w) * inv.grid_bc_kgm2s[idx] + w * inv.grid_bc_kgm2s[idx + 1]
            oc = (1.0 - w) * inv.grid_oc_kgm2s[idx] + w * inv.grid_oc_kgm2s[idx + 1]
        out = (
            torch.as_tensor(s4, device=device, dtype=dtype),
            torch.as_tensor(bc, device=device, dtype=dtype),
            torch.as_tensor(oc, device=device, dtype=dtype),
        )
        inv._cached_key = cache_key
        inv._cached_fluxes = out
        return out

    assert inv.region_weights is not None
    n_reg = len(inv.region_order)
    so4_kg_s = np.zeros(n_reg, dtype=np.float64)
    bc_kg_s = np.zeros(n_reg, dtype=np.float64)
    oc_kg_s = np.zeros(n_reg, dtype=np.float64)

    # Pre-1850 spin-up: smoothly taper to zero (clean pre-industrial atmosphere)
    if yr_eval < 1850.0:
        scale_pre = max(0.0, (yr_eval - 1750.0) / 100.0) if yr_eval > 1750.0 else 0.0
    else:
        scale_pre = 1.0

    # Future co2_coupled scaling (Education Mode): track user CO2 emissions + gradual air-quality cleanup
    fut_scale = 1.0
    yr_lookup = yr_eval
    if inv.scenario == "co2_coupled" and yr_eval > 2025.0:
        yr_lookup = 2025.0
        co2_now = max(float(co2_anthro_pgc_yr) if co2_anthro_pgc_yr is not None else 10.9, 0.0)
        # Scale proportionally to fossil CO2 (floor 0.08 for residual non-energy sources) * clean-air tech decay
        rel_co2 = max(0.08, min(1.80, co2_now / 10.9))
        tech_clean = math.exp(-max(0.0, yr_eval - 2025.0) / 65.0)
        fut_scale = max(0.06, rel_co2 * (0.25 + 0.75 * tech_clean))

    mult = scale_pre * fut_scale * TG_YR_TO_KG_S
    for r_idx, reg in enumerate(inv.region_order):
        yrs, s2_a, bc_a, oc_a = inv.regional_series[reg]
        s2_tg = float(np.interp(yr_lookup, yrs, s2_a))
        bc_tg = float(np.interp(yr_lookup, yrs, bc_a))
        oc_tg = float(np.interp(yr_lookup, yrs, oc_a))
        so4_kg_s[r_idx] = max(s2_tg, 0.0) * SO2_TO_SO4_MASS_FACTOR * mult
        bc_kg_s[r_idx] = max(bc_tg, 0.0) * mult
        oc_kg_s[r_idx] = max(oc_tg, 0.0) * mult

    w_mat = inv.region_weights.to(device=device, dtype=dtype)
    v_so4 = torch.as_tensor(so4_kg_s, device=device, dtype=dtype)
    v_bc = torch.as_tensor(bc_kg_s, device=device, dtype=dtype)
    v_oc = torch.as_tensor(oc_kg_s, device=device, dtype=dtype)
    out = (
        torch.matmul(v_so4, w_mat),
        torch.matmul(v_bc, w_mat),
        torch.matmul(v_oc, w_mat),
    )
    inv._cached_key = cache_key
    inv._cached_fluxes = out
    return out


# Stoichiometric anthropogenic reactive-N (NOx + NH3) deposition proxy per unit SO4+OC emission
# Calibrated to CMIP6/CMIP7 input4MIPs global anthropogenic N deposition:
# ~0 TgN/yr (1850) -> ~25 TgN/yr (1950) -> ~75 TgN/yr (2015) across land & coastal ocean.
ANTHRO_NDEP_PER_SO4: float = 0.55
ANTHRO_NDEP_PER_OC: float = 1.40


def eval_anthro_ndep_flux(
    inv: AnthroAerosolInventory,
    decimal_year: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    co2_anthro_pgc_yr: float | None = None,
) -> torch.Tensor:
    """Return anthropogenic atmospheric reactive-N deposition flux `[N_cells]` `[kg N m^-2 s^-1]`.

    Couples seamlessly to both terrestrial (`land_carbon.py`) and marine (`ocean_bgc.py`)
    biogeochemistry using the exact same regional CEDS/CMIP7 inventory and spatial kernels.
    """
    so4, _, oc = eval_anthro_aerosol_fluxes(
        inv, decimal_year, device=device, dtype=dtype, co2_anthro_pgc_yr=co2_anthro_pgc_yr
    )
    return torch.clamp(ANTHRO_NDEP_PER_SO4 * so4 + ANTHRO_NDEP_PER_OC * oc, min=0.0)
