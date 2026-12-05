"""AMIP Prescribed-SST & Sea-Ice Ocean Boundary Mode (`ocean_mode = "prescribed_sst"`).

Provides calendar-driven monthly sea-surface temperature (`t_ocean_ml [K]`) and sea-ice
concentration (`sic in [0, 1]` -> `m_seaice = MC_SEAICE_CRIT * sic^2`) on AOBA's SCVT
atmosphere mesh for CMIP DECK `amip` and atmosphere-only diagnostic experiments.

Supported boundary sources (`amip_sst_path`):
1. **HadISST1 Directory** (e.g. `~/aoba_data/hadisst1` containing `HadISST1_SST_*.txt.gz`
   and `HadISST1_ICE_*.txt.gz` 1x1 deg monthly ASCII archives): parsed directly with Python
   stdlib `gzip` and mapped onto SCVT ocean cells via valid-ocean nearest-neighbor lookup.
2. **Custom Gridded NPZ** (`.npz` with `time_yr` [or `years` + `months`], `lat_deg`, `lon_deg`,
   `sst_c` [or `sst_k`], and optional `sic` in `[0, 1]`).
3. **Analytic Seasonal Climatology Fallback** (when `amip_sst_path` is blank or missing):
   smooth latitude-season SST and polar sea-ice cycle for zero-dependency AMIP smoke tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import math
from pathlib import Path
import numpy as np
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import MC_SEAICE_CRIT, SURF_OCEAN


@dataclass
class PrescribedOceanState:
    """Monthly prescribed SST [K] & sea-ice concentration [-] interpolated onto SCVT cells."""

    time_yr: np.ndarray | None        # [N_time] decimal year midpoints (None = analytic fallback)
    sst_k: np.ndarray | None          # [N_time, N_cells] float32 SST [K]
    sic: np.ndarray | None            # [N_time, N_cells] float32 sea-ice fraction [0, 1]
    lat_rad: torch.Tensor             # [N_cells] cell latitude [rad]
    is_ocean: torch.Tensor            # [N_cells] bool ocean mask
    source_desc: str = "analytic"
    _cached_day_bin: int = -999999
    _cached_sst: torch.Tensor | None = None
    _cached_sic: torch.Tensor | None = None


def _nearest_valid_ocean_indices(
    c_lat: np.ndarray,
    c_lon: np.ndarray,
    lat_g: np.ndarray,
    lon_g: np.ndarray,
    valid_mask_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map SCVT cells to nearest valid ocean (i_lat, i_lon) on a regular lat-lon grid."""
    lon_c = c_lon.copy()
    if float(np.nanmax(lon_g)) > 180.5:
        lon_c = np.mod(lon_c, 360.0)
    else:
        lon_c = ((lon_c + 180.0) % 360.0) - 180.0

    i_lat = np.argmin(np.abs(c_lat[:, None] - lat_g[None, :]), axis=1)
    dlon = np.abs(((lon_c[:, None] - lon_g[None, :] + 180.0) % 360.0) - 180.0)
    i_lon = np.argmin(dlon, axis=1)

    # Repair any coastal ocean cell whose nearest 1-deg pixel is land (-32768)
    bad = ~valid_mask_2d[i_lat, i_lon]
    if np.any(bad):
        v_lat_idx, v_lon_idx = np.nonzero(valid_mask_2d)
        if v_lat_idx.size > 0:
            v_lat = lat_g[v_lat_idx]
            v_lon = lon_g[v_lon_idx]
            for c_idx in np.nonzero(bad)[0]:
                dlat = v_lat - c_lat[c_idx]
                dl = ((v_lon - lon_c[c_idx] + 180.0) % 360.0) - 180.0
                d2 = dlat * dlat + (dl * math.cos(math.radians(float(c_lat[c_idx])))) ** 2
                best = int(np.argmin(d2))
                i_lat[c_idx] = v_lat_idx[best]
                i_lon[c_idx] = v_lon_idx[best]
    return i_lat, i_lon


def _parse_hadisst1_ascii_gz(
    files: list[Path],
    c_lat: np.ndarray,
    c_lon: np.ndarray,
    *,
    is_ice: bool,
    start_year: int | None = None,
    end_year: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse HadISST1 1x1 deg monthly gzipped ASCII files directly onto SCVT cells."""
    lat_g = 89.5 - np.arange(180, dtype=np.float64)
    lon_g = -179.5 + np.arange(360, dtype=np.float64)
    i_lat: np.ndarray | None = None
    i_lon: np.ndarray | None = None

    times: list[float] = []
    frames: list[np.ndarray] = []

    for fp in sorted(files):
        with gzip.open(fp, "rt", encoding="ascii", errors="ignore") as fh:
            while True:
                hdr = fh.readline()
                if not hdr:
                    break
                parts = hdr.split()
                if len(parts) < 3:
                    continue
                month = int(parts[1])
                year = int(parts[2])
                rows_raw = [fh.readline() for _ in range(180)]
                if (start_year is not None and year < start_year) or (end_year is not None and year > end_year):
                    continue
                grid = np.empty((180, 360), dtype=np.float32)
                for r_i, line in enumerate(rows_raw):
                    s_line = line.rstrip("\r\n")
                    if len(s_line) == 2160:
                        vals = np.frombuffer(s_line.encode("ascii"), dtype="S6").astype(np.float32)
                    else:
                        vals = np.fromstring(s_line.replace("-", " -"), sep=" ", dtype=np.float32)
                    if vals.size == 360:
                        grid[r_i] = vals
                    else:
                        grid[r_i] = -32768.0
                if i_lat is None or i_lon is None:
                    valid_2d = grid > -30000.0
                    i_lat, i_lon = _nearest_valid_ocean_indices(c_lat, c_lon, lat_g, lon_g, valid_2d)
                sampled = grid[i_lat, i_lon]
                if is_ice:
                    arr = np.where(sampled < 0.0, 0.0, np.clip(sampled * 0.01, 0.0, 1.0)).astype(np.float32)
                else:
                    # HadISST1 encodes ice-covered ocean as -1000 (-1.8 C) and valid SST in 0.01 degC
                    sst_c = np.where(sampled <= -999.0, -1.8, sampled * 0.01)
                    arr = np.clip(sst_c + C.T_FREEZE, C.T_FREEZE_OCEAN, 315.0).astype(np.float32)
                times.append(float(year) + (float(month) - 0.5) / 12.0)
                frames.append(arr)

    if not times:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, c_lat.shape[0]), dtype=np.float32)
    order = np.argsort(np.array(times, dtype=np.float64))
    return np.array(times, dtype=np.float64)[order], np.stack(frames, axis=0)[order]


def init_prescribed_ocean_state(
    mesh: SCVTMesh,
    amip_sst_path: str = "",
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    start_date: str = "",
    device: torch.device | None = None,
) -> PrescribedOceanState:
    """Initialize AMIP prescribed SST & sea-ice state from HadISST1 dir, NPZ, or analytic fallback."""
    if start_year is None and str(start_date or "").strip():
        try:
            start_year = int(str(start_date).strip().split("-")[0])
        except ValueError:
            start_year = None
    dev = device if device is not None else mesh.lat_cell.device
    is_ocn = (mesh.surf_type.to(dev) == SURF_OCEAN)
    c_lat = np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float64)
    c_lon = np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float64)

    cp = Path(str(amip_sst_path).strip()).expanduser() if str(amip_sst_path or "").strip() else None
    if cp is not None and cp.is_dir():
        sst_files = sorted(cp.glob("HadISST1_SST_*.txt.gz"))
        ice_files = sorted(cp.glob("HadISST1_ICE_*.txt.gz"))
        if sst_files:
            t_sst, sst_k = _parse_hadisst1_ascii_gz(
                sst_files, c_lat, c_lon, is_ice=False, start_year=start_year, end_year=end_year
            )
            if ice_files and t_sst.size > 0:
                t_ice, sic = _parse_hadisst1_ascii_gz(
                    ice_files, c_lat, c_lon, is_ice=True, start_year=start_year, end_year=end_year
                )
                if t_ice.size != t_sst.size:
                    # Align ice onto SST timestamps if lengths differ
                    sic_aligned = np.zeros_like(sst_k)
                    if t_ice.size > 0:
                        idx = np.clip(np.searchsorted(t_ice, t_sst), 0, t_ice.size - 1)
                        sic_aligned = sic[idx]
                    sic = sic_aligned
            else:
                sic = np.where(sst_k <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
            if t_sst.size > 0:
                return PrescribedOceanState(
                    time_yr=t_sst,
                    sst_k=sst_k,
                    sic=sic,
                    lat_rad=mesh.lat_cell.to(dev),
                    is_ocean=is_ocn,
                    source_desc=f"HadISST1({cp}, {t_sst.size} mo)",
                )

    if cp is not None and cp.is_file() and cp.suffix.lower() == ".npz":
        with np.load(cp) as data:
            if "time_yr" in data:
                t_yr = np.asarray(data["time_yr"], dtype=np.float64).reshape(-1)
            else:
                yrs = np.asarray(data["years"], dtype=np.float64).reshape(-1)
                mos = np.asarray(data["months"], dtype=np.float64).reshape(-1) if "months" in data else np.full_like(yrs, 6.5)
                t_yr = yrs + (mos - 0.5) / 12.0
            lat_g = np.asarray(data["lat_deg"], dtype=np.float64).reshape(-1)
            lon_g = np.asarray(data["lon_deg"], dtype=np.float64).reshape(-1)
            if "sst_k" in data:
                sst_raw = np.asarray(data["sst_k"], dtype=np.float32)
            else:
                sst_raw = np.asarray(data["sst_c"], dtype=np.float32) + float(C.T_FREEZE)
            sic_raw = np.asarray(data["sic"], dtype=np.float32) if "sic" in data else None
        valid_2d = np.isfinite(sst_raw[0]) & (sst_raw[0] > 250.0)
        i_lat, i_lon = _nearest_valid_ocean_indices(c_lat, c_lon, lat_g, lon_g, valid_2d)
        sst_k = np.clip(sst_raw[:, i_lat, i_lon], C.T_FREEZE_OCEAN, 315.0).astype(np.float32)
        if sic_raw is not None:
            sic = np.clip(np.nan_to_num(sic_raw[:, i_lat, i_lon], nan=0.0), 0.0, 1.0).astype(np.float32)
        else:
            sic = np.where(sst_k <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
        return PrescribedOceanState(
            time_yr=t_yr,
            sst_k=sst_k,
            sic=sic,
            lat_rad=mesh.lat_cell.to(dev),
            is_ocean=is_ocn,
            source_desc=f"NPZ({cp.name}, {t_yr.size} mo)",
        )

    return PrescribedOceanState(
        time_yr=None,
        sst_k=None,
        sic=None,
        lat_rad=mesh.lat_cell.to(dev),
        is_ocean=is_ocn,
        source_desc="analytic_seasonal",
    )


def step_prescribed_ocean(
    state: PrescribedOceanState,
    sfc,
    decimal_year: float,
) -> None:
    """Update `sfc.t_ocean_ml`, `sfc.m_seaice`, and `sfc.swe_seaice` to prescribed AMIP fields."""
    dev = sfc.t_ocean_ml.device
    dtype = sfc.t_ocean_ml.dtype
    day_bin = int(math.floor(float(decimal_year) * 365.2425))

    if state._cached_day_bin == day_bin and state._cached_sst is not None and state._cached_sic is not None:
        sst_t, sic_t = state._cached_sst, state._cached_sic
    elif state.time_yr is not None and state.sst_k is not None and state.sic is not None and state.time_yr.size > 0:
        yr = float(decimal_year)
        t_arr = state.time_yr
        if yr <= t_arr[0]:
            sst_np, sic_np = state.sst_k[0], state.sic[0]
        elif yr >= t_arr[-1]:
            sst_np, sic_np = state.sst_k[-1], state.sic[-1]
        else:
            idx = int(np.searchsorted(t_arr, yr, side="right")) - 1
            idx = max(0, min(len(t_arr) - 2, idx))
            w = float((yr - t_arr[idx]) / max(t_arr[idx + 1] - t_arr[idx], 1.0e-9))
            sst_np = (1.0 - w) * state.sst_k[idx] + w * state.sst_k[idx + 1]
            sic_np = (1.0 - w) * state.sic[idx] + w * state.sic[idx + 1]
        sst_t = torch.as_tensor(sst_np, device=dev, dtype=dtype)
        sic_t = torch.as_tensor(sic_np, device=dev, dtype=dtype)
        state._cached_day_bin = day_bin
        state._cached_sst = sst_t
        state._cached_sic = sic_t
    else:
        # Smooth analytic seasonal SST & polar sea-ice climatology fallback
        lat = state.lat_rad.to(device=dev, dtype=dtype)
        frac_yr = float(decimal_year) - math.floor(float(decimal_year))
        seas = math.sin(2.0 * math.pi * (frac_yr - 0.30))  # Peak NH warmth in late July / August
        cos2 = torch.cos(lat) ** 2
        sst_c = -1.8 + 29.8 * cos2 + 4.5 * torch.sin(2.0 * lat) * seas
        sst_t = torch.clamp(sst_c + float(C.T_FREEZE), min=float(C.T_FREEZE_OCEAN), max=306.0)
        sic_t = torch.clamp((float(C.T_FREEZE_OCEAN) + 1.2 - sst_t) / 1.2, 0.0, 0.98)
        state._cached_day_bin = day_bin
        state._cached_sst = sst_t
        state._cached_sic = sic_t

    is_ocn = state.is_ocean.to(device=dev)
    m_ice_prev = sfc.m_seaice
    sfc.t_ocean_ml = torch.where(is_ocn, sst_t, sfc.t_ocean_ml)
    sfc.t_ocean_ml_comp = torch.where(is_ocn, torch.zeros_like(sfc.t_ocean_ml_comp), sfc.t_ocean_ml_comp)
    # Match AOBA's Hibler (1979) linear demarcation sea-ice fraction f_ice = clamp(m_seaice / MC_SEAICE_CRIT, 0, 1).
    # Preserve existing prognostic sea-ice skin/layer temperatures so winter ice cools realistically;
    # only initialize to T_FREEZE_OCEAN on ice-free or newly frozen cells.
    m_ice_presc = float(MC_SEAICE_CRIT) * torch.clamp(sic_t, 0.0, 1.0)
    keep_ice = is_ocn & (m_ice_prev > 1.0e-3) & (m_ice_presc > 1.0e-3)
    sfc.m_seaice = torch.where(is_ocn, m_ice_presc, sfc.m_seaice)
    sfc.t_seaice = torch.where(
        is_ocn & (~keep_ice),
        torch.full_like(sfc.t_seaice, float(C.T_FREEZE_OCEAN)),
        sfc.t_seaice,
    )
    if getattr(sfc, "t_seaice_layers", None) is not None and sfc.t_seaice_layers is not None:
        sfc.t_seaice_layers = torch.where(
            (is_ocn & (~keep_ice)).unsqueeze(0),
            torch.full_like(sfc.t_seaice_layers, float(C.T_FREEZE_OCEAN)),
            sfc.t_seaice_layers,
        )
    f_ice_prev = torch.clamp(torch.clamp(m_ice_prev, min=0.0) / max(float(MC_SEAICE_CRIT), 1.0), 0.0, 1.0)
    f_ice_new = torch.clamp(sic_t, 0.0, 1.0)
    swe_keep = sfc.swe_seaice * torch.clamp(f_ice_new / torch.clamp(f_ice_prev, min=1.0e-4), max=1.0)
    swe_init = torch.where(f_ice_new > 1.0e-3, 25.0 * f_ice_new, torch.zeros_like(f_ice_new))
    sfc.swe_seaice = torch.where(is_ocn, torch.where(keep_ice, swe_keep, swe_init), sfc.swe_seaice)
