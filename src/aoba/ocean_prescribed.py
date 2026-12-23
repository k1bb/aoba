"""AMIP Prescribed-SST & Sea-Ice Ocean Boundary Mode (`ocean_mode = "prescribed_sst"`).

Provides calendar-driven monthly sea-surface temperature (`t_ocean_ml [K]`) and sea-ice
concentration (`sic in [0, 1]` -> `m_seaice = MC_SEAICE_CRIT * sic^2`) on AOBA's SCVT
atmosphere mesh for CMIP DECK `amip` and atmosphere-only diagnostic experiments.

Supported boundary sources (`amip_sst_path`):
1. **HadISST1 Directory** (e.g. `~/aoba_data/hadisst1` containing `HadISST1_SST_*.txt.gz`
   and `HadISST1_ICE_*.txt.gz` 1x1 deg monthly ASCII archives): parsed directly with Python
   stdlib `gzip` and mapped onto SCVT ocean cells via valid-ocean nearest-neighbor lookup.
2. **Auto-Discovery Tokens**:
   - `"auto_amip"`: loads HadISST1 (1870–2003+) and seamlessly splices bias-harmonized
     ERSSTv5 SST (`ersst/sst.mnmean.nc`) for post-HadISST1 years (e.g. 2004–2026) with
     SST-anomaly-modulated seasonal sea-ice climatology.
   - `"auto_piclim_1850"`: constructs a 12-month pre-industrial climatology from ERSSTv5
     (1854–1885) SST and HadISST1 (1870–1900) sea-ice concentration.
3. **Custom Gridded NPZ / NetCDF4** (`.npz` with `time_yr` [or `years` + `months`], `lat_deg`,
   `lon_deg`, `sst_c` [or `sst_k`], optional `sic` in `[0, 1]`; or `.nc` CF SST dataset).
4. **Analytic Seasonal Climatology Fallback** (when `amip_sst_path` is blank or missing):
   smooth latitude-season SST and polar sea-ice cycle for zero-dependency AMIP smoke tests.

Applies PCMDI/Hurrell monthly-mean-preserving mid-month control-point enhancement
(`[-1/24, 26/24, -1/24]`, clamped to physical bounds) so linear interpolation between
monthly midpoints preserves exact monthly-mean SST and sea-ice extrema.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import logging
import math
import os
from pathlib import Path
import numpy as np
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import MC_SEAICE_CRIT, SURF_OCEAN

logger = logging.getLogger(__name__)


def _resolve_aoba_data_dir() -> Path | None:
    """Locate the external validation/boundary dataset directory if present."""
    candidates: list[Path] = []
    env_dir = os.environ.get("AOBA_DATA_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        Path("~/aoba_data").expanduser(),
        Path("/S/data00/G5012/c0558/aoba_data"),
        Path("data/validation"),
    ])
    first_dir: Path | None = None
    for cand in candidates:
        if cand.is_dir():
            if first_dir is None:
                first_dir = cand
            if (cand / "hadisst1").is_dir() or (cand / "ersst").is_dir():
                return cand
    return first_dir


def _enhance_midmonth_control_points(
    arr: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    periodic: bool = False,
) -> np.ndarray:
    """Apply PCMDI/Hurrell `[-1/24, 26/24, -1/24]` monthly-mean-preserving adjustment.

    Ensures piecewise-linear interpolation between monthly midpoints integrates to the
    exact original monthly mean rather than damping winter/summer extrema.
    """
    if arr.shape[0] < 3:
        return arr
    if periodic:
        prev_a = np.roll(arr, 1, axis=0)
        next_a = np.roll(arr, -1, axis=0)
    else:
        prev_a = np.concatenate([arr[0:1], arr[:-1]], axis=0)
        next_a = np.concatenate([arr[1:], arr[-1:]], axis=0)
    enh = (26.0 * arr.astype(np.float64) - prev_a.astype(np.float64) - next_a.astype(np.float64)) / 24.0
    return np.clip(enh, vmin, vmax).astype(np.float32)


def _load_ersstv5_monthly(
    ersst_nc: Path,
    c_lat: np.ndarray,
    c_lon: np.ndarray,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ERSSTv5 monthly NetCDF4 (`sst.mnmean.nc`) onto SCVT ocean cells."""
    import netCDF4 as nc

    ds = nc.Dataset(str(ersst_nc))
    lat_g = np.asarray(ds["lat"][:], dtype=np.float64)
    lon_g = np.asarray(ds["lon"][:], dtype=np.float64)
    t_var = ds["time"]
    t_units = str(getattr(t_var, "units", "days since 1800-01-01"))
    t_vals = np.asarray(t_var[:], dtype=np.float64)
    base_yr = 1800.0
    if "since" in t_units:
        ref_str = t_units.split("since", 1)[1].strip().split()[0]
        try:
            base_yr = float(ref_str.split("-")[0])
        except ValueError:
            base_yr = 1800.0
    if "day" in t_units:
        t_yr = base_yr + t_vals / 365.2425
    elif "month" in t_units:
        t_yr = base_yr + t_vals / 12.0
    else:
        t_yr = base_yr + t_vals
    # Snap monthly midpoints cleanly to `(year) + (month - 0.5)/12`
    n_t = t_yr.size
    t_mid = np.floor(t_yr[0] + 0.02) + (np.arange(n_t, dtype=np.float64) + 0.5) / 12.0
    mask = np.ones(n_t, dtype=bool)
    if start_year is not None:
        mask &= t_mid >= float(start_year)
    if end_year is not None:
        mask &= t_mid < float(end_year) + 1.0
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        ds.close()
        return np.zeros((0,), dtype=np.float64), np.zeros((0, c_lat.size), dtype=np.float32)

    sst_sub = np.ma.filled(ds["sst"][idx], np.nan).astype(np.float32)
    ds.close()
    valid_2d = np.isfinite(sst_sub[0]) & (sst_sub[0] > -5.0) & (sst_sub[0] < 45.0)
    i_lat, i_lon = _nearest_valid_ocean_indices(c_lat, c_lon, lat_g, lon_g, valid_2d)
    sampled = sst_sub[:, i_lat, i_lon]
    sampled = np.where(np.isfinite(sampled), sampled, -1.8)
    sst_k = np.clip(sampled + float(C.T_FREEZE), float(C.T_FREEZE_OCEAN), 315.0).astype(np.float32)
    return t_mid[idx], sst_k


@dataclass
class PrescribedOceanState:
    """Monthly prescribed SST [K] & sea-ice concentration [-] interpolated onto SCVT cells."""

    time_yr: np.ndarray | None        # [N_time] decimal year midpoints (None = analytic fallback)
    sst_k: np.ndarray | None          # [N_time, N_cells] float32 SST [K]
    sic: np.ndarray | None            # [N_time, N_cells] float32 sea-ice fraction [0, 1]
    lat_rad: torch.Tensor             # [N_cells] cell latitude [rad]
    is_ocean: torch.Tensor            # [N_cells] bool ocean mask
    source_desc: str = "analytic"
    is_climatology: bool = False      # Wrap 12-month cycle periodically across years
    _cached_day_bin: int = -999999
    _cached_sst: torch.Tensor | None = None
    _cached_sic: torch.Tensor | None = None


def map_nearest_valid_sphere(
    dst_lat_deg: np.ndarray,
    dst_lon_deg: np.ndarray,
    src_lat_deg: np.ndarray,
    src_lon_deg: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Map unstructured `(lat, lon)` points to nearest valid source index on the sphere."""
    if valid_mask is not None:
        v_idx = np.nonzero(np.asarray(valid_mask, dtype=bool).reshape(-1))[0]
        if v_idx.size == 0:
            v_idx = np.arange(src_lat_deg.size, dtype=np.int64)
    else:
        v_idx = np.arange(src_lat_deg.size, dtype=np.int64)

    s_lat = np.deg2rad(np.asarray(src_lat_deg, dtype=np.float64).reshape(-1)[v_idx])
    s_lon = np.deg2rad(np.asarray(src_lon_deg, dtype=np.float64).reshape(-1)[v_idx])
    s_xyz = np.stack([np.cos(s_lat) * np.cos(s_lon), np.cos(s_lat) * np.sin(s_lon), np.sin(s_lat)], axis=1)

    d_lat = np.deg2rad(np.asarray(dst_lat_deg, dtype=np.float64).reshape(-1))
    d_lon = np.deg2rad(np.asarray(dst_lon_deg, dtype=np.float64).reshape(-1))
    d_xyz = np.stack([np.cos(d_lat) * np.cos(d_lon), np.cos(d_lat) * np.sin(d_lon), np.sin(d_lat)], axis=1)

    out = np.empty(d_xyz.shape[0], dtype=np.int64)
    blk = 1024
    for i0 in range(0, d_xyz.shape[0], blk):
        i1 = min(i0 + blk, d_xyz.shape[0])
        dots = d_xyz[i0:i1] @ s_xyz.T
        out[i0:i1] = v_idx[np.argmax(dots, axis=1)]
    return out


def resolve_aoba_zarr_stores(cp: Path) -> list[Path]:
    """Return sorted `monthly.zarr` store path(s) from an AOBA run directory, year dir, or zarr path."""
    if (cp.is_dir() and (cp / "zarr.json").exists()) or cp.suffix.lower() == ".zarr":
        return [cp] if cp.exists() else []
    if (cp / "monthly.zarr").is_dir():
        return [cp / "monthly.zarr"]
    year_stores = sorted(p for p in cp.glob("year_*/monthly.zarr") if p.is_dir())
    if year_stores:
        return year_stores
    cmip_stores = sorted(p for p in cp.glob("year_*/cmip7_monthly.zarr") if p.is_dir())
    return cmip_stores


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

    raw_token = str(amip_sst_path or "").strip()
    tok_l = raw_token.lower()

    # Special auto-discovery tokens for official CMIP7 AMIP & RFMIP piClim-* experiments
    if tok_l in ("auto_amip", "auto_piclim_1850"):
        data_root = _resolve_aoba_data_dir()
        if data_root is not None:
            had_dir = data_root / "hadisst1"
            ersst_nc = data_root / "ersst" / "sst.mnmean.nc"
            sst_files = sorted(had_dir.glob("HadISST1_SST_*.txt.gz")) if had_dir.is_dir() else []
            ice_files = sorted(had_dir.glob("HadISST1_ICE_*.txt.gz")) if had_dir.is_dir() else []
            if tok_l == "auto_piclim_1850":
                sst_clim = None
                ice_clim = None
                if ersst_nc.is_file():
                    t_e, s_e = _load_ersstv5_monthly(ersst_nc, c_lat, c_lon, start_year=1854, end_year=1885)
                    n_full = (t_e.size // 12) * 12
                    if n_full >= 12:
                        sst_clim = np.nanmean(s_e[:n_full].reshape(-1, 12, c_lat.size), axis=0).astype(np.float32)
                elif sst_files:
                    t_h, s_h = _parse_hadisst1_ascii_gz(sst_files, c_lat, c_lon, is_ice=False, start_year=1870, end_year=1900)
                    n_full = (t_h.size // 12) * 12
                    if n_full >= 12:
                        sst_clim = np.nanmean(s_h[:n_full].reshape(-1, 12, c_lat.size), axis=0).astype(np.float32)
                if ice_files:
                    t_i, i_h = _parse_hadisst1_ascii_gz(ice_files, c_lat, c_lon, is_ice=True, start_year=1870, end_year=1900)
                    n_full = (t_i.size // 12) * 12
                    if n_full >= 12:
                        ice_clim = np.nanmean(i_h[:n_full].reshape(-1, 12, c_lat.size), axis=0).astype(np.float32)
                if sst_clim is not None:
                    if ice_clim is None:
                        ice_clim = np.where(sst_clim <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
                    sst_clim = _enhance_midmonth_control_points(sst_clim, vmin=float(C.T_FREEZE_OCEAN), vmax=315.0, periodic=True)
                    ice_clim = _enhance_midmonth_control_points(ice_clim, vmin=0.0, vmax=1.0, periodic=True)
                    t_clim = 1850.0 + (np.arange(12, dtype=np.float64) + 0.5) / 12.0
                    return PrescribedOceanState(
                        time_yr=t_clim,
                        sst_k=sst_clim,
                        sic=ice_clim,
                        lat_rad=mesh.lat_cell.to(dev),
                        is_ocean=is_ocn,
                        source_desc="auto_piclim_1850(ERSSTv5 1854-1885 + HadISST1 ICE 1870-1900)",
                        is_climatology=True,
                    )
            else:
                # auto_amip: splice HadISST1 (<= last HadISST1 year) + bias-harmonized ERSSTv5 (> last HadISST1 year)
                if sst_files:
                    sy_load = min(start_year, 1981) if start_year is not None else None
                    t_sst, sst_k = _parse_hadisst1_ascii_gz(
                        sst_files, c_lat, c_lon, is_ice=False, start_year=sy_load, end_year=end_year
                    )
                    if ice_files and t_sst.size > 0:
                        t_ice, sic = _parse_hadisst1_ascii_gz(
                            ice_files, c_lat, c_lon, is_ice=True, start_year=sy_load, end_year=end_year
                        )
                        if t_ice.size != t_sst.size and t_ice.size > 0:
                            idx_i = np.clip(np.searchsorted(t_ice, t_sst), 0, t_ice.size - 1)
                            sic = sic[idx_i]
                        elif t_ice.size == 0:
                            sic = np.where(sst_k <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
                    else:
                        sic = np.where(sst_k <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
                    desc = f"auto_amip(HadISST1 {int(t_sst[0])}-{int(t_sst[-1])}"
                    if ersst_nc.is_file() and t_sst.size >= 120:
                        last_had_yr = int(math.floor(float(t_sst[-1])))
                        t_e, sst_e = _load_ersstv5_monthly(ersst_nc, c_lat, c_lon, start_year=1981, end_year=end_year)
                        if t_e.size > 0 and float(t_e[-1]) > float(t_sst[-1]) + 0.5:
                            # Bias-harmonize ERSSTv5 -> HadISST1 over 1981..last_had_yr monthly climatology
                            ov_h = (t_sst >= 1981.0) & (t_sst < float(last_had_yr + 1))
                            ov_e = (t_e >= 1981.0) & (t_e < float(last_had_yr + 1))
                            nh_ov = (int(ov_h.sum()) // 12) * 12
                            ne_ov = (int(ov_e.sum()) // 12) * 12
                            if nh_ov >= 12 and ne_ov >= 12:
                                h_cl = np.mean(sst_k[ov_h][:nh_ov].reshape(-1, 12, c_lat.size), axis=0)
                                e_cl = np.mean(sst_e[ov_e][:ne_ov].reshape(-1, 12, c_lat.size), axis=0)
                                bias_12 = (h_cl - e_cl).astype(np.float32)
                            else:
                                bias_12 = np.zeros((12, c_lat.size), dtype=np.float32)
                            # Tail 1991..last_had_yr sea-ice climatology modulated by local SST warming
                            tail_h = t_sst >= float(max(1991, last_had_yr - 12))
                            nt_ov = (int(tail_h.sum()) // 12) * 12
                            if nt_ov >= 12:
                                ice_cl_12 = np.mean(sic[tail_h][:nt_ov].reshape(-1, 12, c_lat.size), axis=0)
                                sst_cl_12 = np.mean(sst_k[tail_h][:nt_ov].reshape(-1, 12, c_lat.size), axis=0)
                            else:
                                ice_cl_12 = np.zeros((12, c_lat.size), dtype=np.float32)
                                sst_cl_12 = np.full((12, c_lat.size), 288.0, dtype=np.float32)
                            post_m = t_e > float(t_sst[-1]) + 0.02
                            if np.any(post_m):
                                t_post = t_e[post_m]
                                mon_idx = np.clip(np.floor((t_post - np.floor(t_post)) * 12.0).astype(np.int64), 0, 11)
                                sst_post = np.clip(sst_e[post_m] + bias_12[mon_idx], float(C.T_FREEZE_OCEAN), 315.0).astype(np.float32)
                                # Gentle thermodynamic ice-edge modulation (-0.18 SIC per +1 K warm anomaly near ice edge)
                                d_sst = sst_post - sst_cl_12[mon_idx]
                                edge = (ice_cl_12[mon_idx] > 0.01) | (sst_post < float(C.T_FREEZE_OCEAN) + 1.5)
                                sic_post = np.where(
                                    edge,
                                    np.clip(ice_cl_12[mon_idx] - 0.18 * d_sst, 0.0, 1.0),
                                    0.0,
                                ).astype(np.float32)
                                t_sst = np.concatenate([t_sst, t_post], axis=0)
                                sst_k = np.concatenate([sst_k, sst_post], axis=0)
                                sic = np.concatenate([sic, sic_post], axis=0)
                                desc += f" + ERSSTv5->{int(t_post[-1])}"
                    if start_year is not None:
                        keep_m = t_sst >= float(start_year)
                        if np.any(keep_m):
                            t_sst, sst_k, sic = t_sst[keep_m], sst_k[keep_m], sic[keep_m]
                    if t_sst.size > 0:
                        sst_k = _enhance_midmonth_control_points(sst_k, vmin=float(C.T_FREEZE_OCEAN), vmax=315.0, periodic=False)
                        sic = _enhance_midmonth_control_points(sic, vmin=0.0, vmax=1.0, periodic=False)
                        return PrescribedOceanState(
                            time_yr=t_sst,
                            sst_k=sst_k,
                            sic=sic,
                            lat_rad=mesh.lat_cell.to(dev),
                            is_ocean=is_ocn,
                            source_desc=desc + f", {t_sst.size} mo)",
                        )
        logger.warning("amip_sst_path=%r could not locate HadISST1/ERSSTv5 data; falling back to analytic_seasonal.", raw_token)

    cp = Path(raw_token).expanduser() if (raw_token and tok_l not in ("auto_amip", "auto_piclim_1850")) else None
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
                sst_k = _enhance_midmonth_control_points(sst_k, vmin=float(C.T_FREEZE_OCEAN), vmax=315.0, periodic=False)
                sic = _enhance_midmonth_control_points(sic, vmin=0.0, vmax=1.0, periodic=False)
                return PrescribedOceanState(
                    time_yr=t_sst,
                    sst_k=sst_k,
                    sic=sic,
                    lat_rad=mesh.lat_cell.to(dev),
                    is_ocean=is_ocn,
                    source_desc=f"HadISST1({cp}, {t_sst.size} mo)",
                )

    if cp is not None and cp.is_file() and cp.suffix.lower() == ".nc":
        t_nc, sst_nc = _load_ersstv5_monthly(cp, c_lat, c_lon, start_year=start_year, end_year=end_year)
        if t_nc.size > 0:
            is_clim = int(t_nc.size) == 12
            sic_nc = np.where(sst_nc <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
            sst_nc = _enhance_midmonth_control_points(sst_nc, vmin=float(C.T_FREEZE_OCEAN), vmax=315.0, periodic=is_clim)
            return PrescribedOceanState(
                time_yr=t_nc,
                sst_k=sst_nc,
                sic=sic_nc,
                lat_rad=mesh.lat_cell.to(dev),
                is_ocean=is_ocn,
                source_desc=f"NetCDF({cp.name}, {t_nc.size} mo)",
                is_climatology=is_clim,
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
        is_clim_npz = int(t_yr.size) == 12
        sst_k = _enhance_midmonth_control_points(sst_k, vmin=float(C.T_FREEZE_OCEAN), vmax=315.0, periodic=is_clim_npz)
        sic = _enhance_midmonth_control_points(sic, vmin=0.0, vmax=1.0, periodic=is_clim_npz)
        return PrescribedOceanState(
            time_yr=t_yr,
            sst_k=sst_k,
            sic=sic,
            lat_rad=mesh.lat_cell.to(dev),
            is_ocean=is_ocn,
            source_desc=f"NPZ({cp.name}, {t_yr.size} mo)",
            is_climatology=is_clim_npz,
        )

    if cp is not None and cp.exists():
        z_stores = resolve_aoba_zarr_stores(cp)
        if z_stores:
            import zarr

            t_list: list[np.ndarray] = []
            sst_list: list[np.ndarray] = []
            sic_list: list[np.ndarray] = []
            nn_idx: np.ndarray | None = None
            t_offset_yr = 0.0
            for zs in z_stores:
                zg = zarr.open_group(str(zs), mode="r")
                keys = set(zg.keys())
                use_ocn_mesh = ("ocn_temp" in keys) and ("lat_cell_ocn" in keys) and ("lon_cell_ocn" in keys)
                if use_ocn_mesh:
                    s_lat = np.asarray(zg["lat_cell_ocn"][:], dtype=np.float64)
                    s_lon = np.asarray(zg["lon_cell_ocn"][:], dtype=np.float64)
                    sst_raw = np.asarray(zg["ocn_temp"][:, 0, :], dtype=np.float32)
                    if "siconc" in keys and np.asarray(zg["siconc"]).shape[-1] == s_lat.size:
                        sic_raw = np.clip(np.asarray(zg["siconc"][:], dtype=np.float32) * 0.01, 0.0, 1.0)
                    else:
                        sic_raw = np.where(sst_raw <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
                elif "t_ocean_ml" in keys and "lat_cell" in keys and "lon_cell" in keys:
                    s_lat = np.asarray(zg["lat_cell"][:], dtype=np.float64)
                    s_lon = np.asarray(zg["lon_cell"][:], dtype=np.float64)
                    sst_raw = np.asarray(zg["t_ocean_ml"][:], dtype=np.float32)
                    if "siconc" in keys:
                        sic_raw = np.clip(np.asarray(zg["siconc"][:], dtype=np.float32) * 0.01, 0.0, 1.0)
                    elif "m_seaice" in keys:
                        sic_raw = np.clip(np.asarray(zg["m_seaice"][:], dtype=np.float32) / float(MC_SEAICE_CRIT), 0.0, 1.0)
                    else:
                        sic_raw = np.where(sst_raw <= C.T_FREEZE_OCEAN + 0.15, 0.85, 0.0).astype(np.float32)
                else:
                    continue
                if float(np.nanmax(np.abs(s_lat))) <= 3.2:
                    s_lat = np.rad2deg(s_lat)
                    s_lon = np.rad2deg(s_lon)
                if nn_idx is None:
                    valid_src = np.isfinite(sst_raw[0]) & (sst_raw[0] > 250.0)
                    if "surf_type" in keys and not use_ocn_mesh:
                        valid_src = valid_src & (np.asarray(zg["surf_type"][:], dtype=np.int32) == SURF_OCEAN)
                    nn_idx = map_nearest_valid_sphere(c_lat, c_lon, s_lat, s_lon, valid_src)
                n_t = int(sst_raw.shape[0])
                t_raw = (
                    (np.asarray(zg["time"][:], dtype=np.float64) / C.DAYS_PER_YEAR)
                    if "time" in keys
                    else (t_offset_yr + (np.arange(n_t, dtype=np.float64) + 0.5) / 12.0)
                )
                base_y = float(start_year) if start_year is not None else 2000.0
                if float(t_raw[0]) < 1000.0:
                    t_raw = base_y + t_raw
                t_list.append(t_raw)
                t_offset_yr += float(n_t) / 12.0
                sst_list.append(np.clip(sst_raw[:, nn_idx], C.T_FREEZE_OCEAN, 318.0).astype(np.float32))
                sic_list.append(np.clip(np.nan_to_num(sic_raw[:, nn_idx], nan=0.0), 0.0, 1.0).astype(np.float32))
            if sst_list:
                t_all = np.concatenate(t_list, axis=0)
                sst_all = np.concatenate(sst_list, axis=0)
                sic_all = np.concatenate(sic_list, axis=0)
                return PrescribedOceanState(
                    time_yr=t_all,
                    sst_k=sst_all,
                    sic=sic_all,
                    lat_rad=mesh.lat_cell.to(dev),
                    is_ocean=is_ocn,
                    source_desc=f"AOBA_Zarr({cp.name}, {t_all.size} mo)",
                    is_climatology=(int(t_all.size) == 12),
                )

    return PrescribedOceanState(
        time_yr=None,
        sst_k=None,
        sic=None,
        lat_rad=mesh.lat_cell.to(dev),
        is_ocean=is_ocn,
        source_desc="analytic_seasonal",
        is_climatology=True,
    )


def step_prescribed_ocean(
    state: PrescribedOceanState,
    sfc,
    decimal_year: float,
    sst_offset_k: float = 0.0,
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
        if bool(getattr(state, "is_climatology", False)) and t_arr.size == 12:
            # Periodic wrap across 12 monthly climatology midpoints (including Dec -> Jan)
            frac = yr - math.floor(yr)
            m_pos = frac * 12.0 - 0.5
            i0 = int(math.floor(m_pos)) % 12
            i1 = (i0 + 1) % 12
            w = float(m_pos - math.floor(m_pos))
            sst_np = (1.0 - w) * state.sst_k[i0] + w * state.sst_k[i1]
            sic_np = (1.0 - w) * state.sic[i0] + w * state.sic[i1]
        elif yr <= t_arr[0]:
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

    d_off = float(sst_offset_k)
    if abs(d_off) > 1.0e-7:
        open_mask = (sic_t < 0.15) & (sst_t > float(C.T_FREEZE_OCEAN) + 0.15)
        sst_t = torch.where(
            open_mask,
            torch.clamp(sst_t + d_off, min=float(C.T_FREEZE_OCEAN), max=320.0),
            sst_t,
        )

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
