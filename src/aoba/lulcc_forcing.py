"""Anthropogenic Land-Use & Land-Cover Change (LULCC) Boundary Forcing (Cropland, Pasture, Irrigation, N Fertilizer).

Preserves AOBA's map-free Eco-Evolutionary Optimality (EEO) biosphere philosophy by supplying
only anthropogenic land-management boundary fractions and inputs (LUH2/LUH3-compatible):
- `f_crop [N_cells]` in `[0, 0.95]`: fractional cropland cover per host cell `[-]`
- `f_pasture [N_cells]` in `[0, 0.95]`: fractional managed pasture/rangeland cover `[-]`
- `f_irrig [N_cells]` in `[0, f_crop]`: fractional irrigated cropland cover `[-]`
- `n_fert_kgn_m2s [N_cells]`: synthetic nitrogen fertilizer application flux `[kg N m^-2 s^-1]`

Supported boundary sources (mirroring `anthro_aerosols.py`):
1. **Bundled LUH2/HYDE3.2/FAOSTAT-Calibrated Regional Inventory** (`assets/lulcc_cmip7.csv`,
   1850–2025 historical + SSP1-1.9 / SSP2-4.5 / SSP5-8.5 / `constant_1850` / `constant_2020`):
   - 8 major agricultural regions projected onto any SCVT mesh (`G3`–`G8`) using topographic
     flatness-weighted, area-normalized spatial kernels (`sum(f * area_cell) == A_region`),
     guaranteeing resolution-independent regional and global cropland/pasture/irrigation areas
     and N fertilizer totals.
2. **External Custom Boundary File** (`lulcc_path`):
   - `.csv` (same regional schema `scenario,year,region,crop_mkm2,pasture_mkm2,irrig_mkm2,n_fert_tgn_yr`).
   - `.npz` (2D lat-lon gridded LUH2/LUH3 arrays `years`, `lat_deg`, `lon_deg`, `f_crop`,
     plus optional `f_pasture`, `f_irrig`, `n_fert` in `[kg N m^-2 s^-1]` or `n_fert_kg_ha_yr`,
     interpolated onto the active SCVT mesh).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import SURF_LAND

TG_YR_TO_KG_S: float = 1.0e9 / (365.2425 * C.SECONDS_PER_DAY)
KG_HA_YR_TO_KG_M2_S: float = 1.0e-4 / (365.2425 * C.SECONDS_PER_DAY)
LULCC_MAX_TOTAL_FRAC: float = 0.95

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_LULCC_CSV = _ASSETS_DIR / "lulcc_cmip7.csv"

# Regional agricultural suitability lobes: (lat_deg, lon_deg, sigma_lat_deg, sigma_lon_deg, rel_weight)
# Masked strictly to ice-free SURF_LAND and modulated by topographic flatness 1 / (1 + sigma_topo / 250 m).
_LULCC_REGION_LOBES: dict[str, list[tuple[float, float, float, float, float]]] = {
    "europe": [
        (50.0, 12.0, 6.5, 11.0, 0.45),    # Western & Central European Plains
        (51.5, 34.0, 6.5, 13.0, 0.40),    # Ukraine / Chernozem / European Russia
        (42.0, 10.0, 4.5, 11.0, 0.15),    # Mediterranean / Iberia / Po Valley
    ],
    "north_america": [
        (42.0, -93.0, 6.5, 11.0, 0.55),   # US Corn Belt / Great Plains
        (51.5, -106.0, 4.5, 9.0, 0.18),   # Canadian Prairies
        (33.0, -92.0, 5.5, 9.5, 0.17),    # US South / Mississippi Valley
        (22.0, -101.0, 5.0, 6.0, 0.10),   # Central Mexico
    ],
    "east_asia": [
        (35.0, 115.0, 5.5, 7.5, 0.52),    # North China Plain & Yangtze Basin
        (44.5, 125.0, 4.5, 6.5, 0.22),    # Northeast China (Manchuria)
        (27.0, 112.0, 5.0, 7.5, 0.16),    # Southern China
        (36.0, 136.0, 4.5, 6.5, 0.10),    # Japan & Korean Peninsula
    ],
    "south_asia": [
        (27.0, 80.5, 4.5, 8.5, 0.58),     # Indo-Gangetic Plain (India / Pakistan / Bangladesh)
        (17.5, 77.5, 5.5, 5.5, 0.42),     # Deccan Plateau & Peninsular India
    ],
    "southeast_asia": [
        (15.0, 102.5, 5.5, 6.0, 0.42),    # Mekong / Chao Phraya / Irrawaddy Basins
        (-6.0, 109.0, 4.5, 9.5, 0.30),    # Java / Sumatra / Maritime Continent
        (-33.5, 145.5, 5.5, 8.5, 0.28),   # Murray-Darling & Eastern Australia
    ],
    "africa_me": [
        (11.0, 5.0, 6.0, 16.0, 0.34),     # West Africa / Sahel Savanna Belt
        (2.0, 34.0, 8.0, 8.0, 0.26),      # East Africa / Ethiopian Highlands
        (-25.0, 26.0, 6.5, 8.5, 0.20),    # Southern Africa
        (34.0, 38.0, 5.5, 11.0, 0.20),    # Nile / Fertile Crescent / Maghreb
    ],
    "south_america": [
        (-34.0, -61.0, 6.0, 7.5, 0.42),   # Argentine Pampas & Uruguay
        (-19.0, -49.0, 7.5, 8.5, 0.40),   # Brazilian Cerrado & Southeast
        (5.0, -72.0, 6.5, 7.5, 0.18),     # Northern South America / Llanos
    ],
    "central_asia": [
        (52.5, 68.0, 5.0, 16.0, 0.55),    # Northern Kazakhstan / Western Siberian Steppe
        (41.5, 66.0, 4.5, 10.0, 0.30),    # Aral / Amu Darya / Syr Darya Oases
        (54.0, 86.0, 4.5, 11.0, 0.15),    # Altai / Southern Siberia
    ],
}

LULCC_REGION_NAMES: tuple[str, ...] = tuple(_LULCC_REGION_LOBES.keys())


@dataclass
class LULCCInventory:
    """Calendar-driven LULCC boundary inventory projected onto the active SCVT mesh."""

    scenario: str
    # Regional mode: {region: (years, crop_mkm2, pasture_mkm2, irrig_mkm2, n_fert_tgn_yr)}
    regional_series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    # Gridded NPZ mode: pre-interpolated [N_time, N_cells] arrays
    grid_years: np.ndarray | None = None
    grid_f_crop: np.ndarray | None = None
    grid_f_pasture: np.ndarray | None = None
    grid_f_irrig: np.ndarray | None = None
    grid_n_fert_kgn_m2s: np.ndarray | None = None
    # Cached SCVT normalized spatial weights `[N_regions, N_cells]` [m^-2] (sum(w * area) == 1)
    region_weights: torch.Tensor | None = None
    region_order: tuple[str, ...] = LULCC_REGION_NAMES
    land_mask: torch.Tensor | None = None
    # Monthly cache to avoid recomputing tensors on every atmospheric step
    _cached_key: tuple[int, int] | None = None
    _cached_fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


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

    # Favor flat/lowland arable basins over rugged alpine terrain (sigma_topo ~ 250 m scale)
    if sigma_topo_cell is not None:
        st_np = np.maximum(sigma_topo_cell.detach().cpu().numpy().astype(np.float64), 0.0)
        flatness = 1.0 / (1.0 + st_np / 250.0)
    else:
        flatness = np.ones_like(lat_deg)

    # Exclude polar ice-free barrens (> 64 deg latitude) from agricultural suitability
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


def _load_lulcc_regional_csv(
    csv_path: Path,
    scenario: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load historical (1850-2025) + optional future SSP regional LULCC areas & N fertilizer from CSV."""
    scen_key = str(scenario or "ssp245").strip().lower()
    if scen_key in ("ssp1-1.9", "ssp1_19"):
        scen_key = "ssp119"
    elif scen_key in ("ssp2-4.5", "ssp2_45"):
        scen_key = "ssp245"
    elif scen_key in ("ssp5-8.5", "ssp5_85"):
        scen_key = "ssp585"

    rows_hist: dict[str, dict[float, tuple[float, float, float, float]]] = {r: {} for r in LULCC_REGION_NAMES}
    rows_fut: dict[str, dict[float, tuple[float, float, float, float]]] = {r: {} for r in LULCC_REGION_NAMES}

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
            except (KeyError, ValueError, TypeError):
                continue
            sc = str(row.get("scenario", "historical")).strip().lower() if has_scen else "historical"
            if has_region:
                reg = str(row["region"]).strip().lower()
                if reg not in rows_hist:
                    rows_hist[reg] = {}
                    rows_fut[reg] = {}
                if sc == "historical":
                    rows_hist[reg][yr] = (crop, past, irrig, nfert)
                elif sc == scen_key:
                    rows_fut[reg][yr] = (crop, past, irrig, nfert)
            else:
                shares = {
                    "europe": 0.14, "north_america": 0.14, "east_asia": 0.11, "south_asia": 0.14,
                    "southeast_asia": 0.10, "africa_me": 0.18, "south_america": 0.10, "central_asia": 0.09,
                }
                for reg, sh in shares.items():
                    if sc == "historical" or not has_scen:
                        rows_hist[reg][yr] = (crop * sh, past * sh, irrig * sh, nfert * sh)
                    elif sc == scen_key:
                        rows_fut[reg][yr] = (crop * sh, past * sh, irrig * sh, nfert * sh)

    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for reg in rows_hist:
        merged = dict(rows_hist[reg])
        if scen_key in ("ssp119", "ssp245", "ssp585"):
            merged.update(rows_fut[reg])
        if not merged:
            continue
        yrs = np.array(sorted(merged.keys()), dtype=np.float64)
        c_a = np.array([merged[y][0] for y in yrs], dtype=np.float64)
        p_a = np.array([merged[y][1] for y in yrs], dtype=np.float64)
        i_a = np.array([merged[y][2] for y in yrs], dtype=np.float64)
        n_a = np.array([merged[y][3] for y in yrs], dtype=np.float64)
        series[reg] = (yrs, c_a, p_a, i_a, n_a)
    return series


def _load_lulcc_gridded_npz(
    npz_path: Path,
    mesh: SCVTMesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load custom 2D lat-lon gridded LUH2/LUH3 `.npz` onto SCVT cells."""
    with np.load(npz_path) as data:
        years = np.asarray(data["years"], dtype=np.float64).reshape(-1)
        lat_g = np.asarray(data["lat_deg"], dtype=np.float64).reshape(-1)
        lon_g = np.asarray(data["lon_deg"], dtype=np.float64).reshape(-1)
        crop_raw = np.asarray(data["f_crop"], dtype=np.float64)
        past_raw = np.asarray(data["f_pasture"], dtype=np.float64) if "f_pasture" in data else np.zeros_like(crop_raw)
        irrig_raw = np.asarray(data["f_irrig"], dtype=np.float64) if "f_irrig" in data else np.zeros_like(crop_raw)
        if "n_fert" in data:
            nfert_raw = np.asarray(data["n_fert"], dtype=np.float64)
        elif "n_fert_kg_ha_yr" in data:
            nfert_raw = np.asarray(data["n_fert_kg_ha_yr"], dtype=np.float64) * KG_HA_YR_TO_KG_M2_S
        else:
            nfert_raw = np.zeros_like(crop_raw)

    c_lat = np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float64)
    c_lon = np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float64)
    surf_np = mesh.surf_type.detach().cpu().numpy()
    land_m = (surf_np == SURF_LAND).astype(np.float64)[None, :]
    if float(np.nanmax(lon_g)) > 180.5:
        c_lon = np.mod(c_lon, 360.0)
    i_lat = np.argmin(np.abs(c_lat[:, None] - lat_g[None, :]), axis=1)
    dlon = np.abs(((c_lon[:, None] - lon_g[None, :] + 180.0) % 360.0) - 180.0)
    i_lon = np.argmin(dlon, axis=1)

    fc = np.clip(crop_raw[:, i_lat, i_lon] * land_m, 0.0, LULCC_MAX_TOTAL_FRAC)
    fp = np.clip(past_raw[:, i_lat, i_lon] * land_m, 0.0, np.maximum(LULCC_MAX_TOTAL_FRAC - fc, 0.0))
    fi = np.clip(irrig_raw[:, i_lat, i_lon] * land_m, 0.0, fc)
    nf = np.maximum(nfert_raw[:, i_lat, i_lon] * land_m, 0.0)
    return years, fc.astype(np.float32), fp.astype(np.float32), fi.astype(np.float32), nf.astype(np.float32)


def init_lulcc_inventory(
    mesh: SCVTMesh,
    scenario: str = "historical",
    custom_path: str = "",
    sigma_topo_cell: torch.Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> LULCCInventory:
    """Initialize LULCC inventory and precompute SCVT spatial suitability weights."""
    dev = device if device is not None else mesh.lat_cell.device
    scen = str(scenario or "historical").strip().lower()
    cp = Path(str(custom_path).strip()).expanduser() if str(custom_path or "").strip() else None

    if cp is not None and cp.is_file() and cp.suffix.lower() == ".npz":
        yrs, fc, fp, fi, nf = _load_lulcc_gridded_npz(cp, mesh)
        land_m = (mesh.surf_type.to(dev) == SURF_LAND).to(dtype)
        return LULCCInventory(
            scenario=scen,
            grid_years=yrs,
            grid_f_crop=fc,
            grid_f_pasture=fp,
            grid_f_irrig=fi,
            grid_n_fert_kgn_m2s=nf,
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
    return LULCCInventory(
        scenario=scen,
        regional_series=series,
        region_weights=weights,
        region_order=reg_order,
        land_mask=land_m,
    )


def eval_lulcc_fields(
    inv: LULCCInventory,
    decimal_year: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(f_crop, f_pasture, f_irrig, n_fert_kgn_m2s)` on host cells `[N_cells]`."""
    scen = inv.scenario
    if scen in ("constant_1850", "const_1850", "picontrol"):
        yr_eff = 1850.0
    elif scen in ("constant_2020", "const_2020", "present"):
        yr_eff = 2020.0
    else:
        yr_eff = float(decimal_year)

    # Monthly cache key (~1/12 yr resolution) to eliminate redundant CPU-GPU transfers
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
        yrs, c_a, p_a, i_a, n_a = inv.regional_series[reg]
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
