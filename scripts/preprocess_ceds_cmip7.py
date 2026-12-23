#!/usr/bin/env python3
"""Convert input4MIPs CEDS / ScenarioMIP aerosol emission NetCDF4 files to AOBA area-conserving NPZ.

Reads anthropogenic `SO2`, `BC`, and `OC` emission fluxes (`kg m^-2 s^-1`, summing over
sector dimension if present, and converting `SO2 -> SO4^2-` via `SO2_TO_SO4_MASS_FACTOR`
when requested or keeping `so2` raw for runtime conversion), aggregates to annual means
when monthly inputs are supplied, computes exact spherical zone cell areas (`carea`),
and optionally bins directly onto a target AOBA SCVT glevel on `S^2` (land + shipping).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from aoba.anthro_aerosols import SO2_TO_SO4_MASS_FACTOR, _regular_grid_cell_area_m2
from aoba.lulcc_forcing import spherical_voronoi_bin_to_scvt

logger = logging.getLogger(__name__)


def _parse_cf_years(time_vals: np.ndarray, units: str) -> np.ndarray:
    u = str(units or "").strip().lower()
    tv = np.asarray(time_vals, dtype=np.float64)
    if "days since" in u:
        ref = u.split("days since", 1)[1].strip().split()[0]
        base_yr = float(ref.split("-")[0])
        return base_yr + tv / 365.2425
    if "months since" in u:
        ref = u.split("months since", 1)[1].strip().split()[0]
        base_yr = float(ref.split("-")[0])
        return base_yr + tv / 12.0
    if "years since" in u:
        ref = u.split("years since", 1)[1].strip().split()[0]
        base_yr = float(ref.split("-")[0])
        return base_yr + tv
    return tv


def _read_species_annual(
    nc_path: Path,
    var_candidates: tuple[str, ...],
    year_min: float,
    year_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import xarray as xr

    ds = xr.open_dataset(nc_path, decode_times=False)
    vname = next((v for v in var_candidates if v in ds.data_vars), None)
    if vname is None:
        ds.close()
        raise KeyError(f"None of {var_candidates} found in {nc_path} (vars={list(ds.data_vars)})")
    da = ds[vname]
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    lat = np.asarray(ds[lat_name].values, dtype=np.float64)
    lon = np.asarray(ds[lon_name].values, dtype=np.float64)
    t_units = str(ds["time"].attrs.get("units", ""))
    years_raw = _parse_cf_years(ds["time"].values, t_units)

    arr = np.nan_to_num(np.asarray(da.values, dtype=np.float64), nan=0.0)
    # Sum over any extra sector / level dimension so result is [time, lat, lon]
    dims = list(da.dims)
    t_ax = dims.index("time")
    lat_ax = dims.index(lat_name)
    lon_ax = dims.index(lon_name)
    sum_axes = tuple(i for i in range(arr.ndim) if i not in (t_ax, lat_ax, lon_ax))
    if sum_axes:
        arr = arr.sum(axis=sum_axes)
        rem_dims = [d for i, d in enumerate(dims) if i not in sum_axes]
    else:
        rem_dims = dims
    perm = [rem_dims.index("time"), rem_dims.index(lat_name), rem_dims.index(lon_name)]
    arr = np.transpose(arr, perm)

    ym = (years_raw >= year_min - 0.5) & (years_raw <= year_max + 0.5)
    years_sel = years_raw[ym]
    arr_sel = np.maximum(arr[ym], 0.0)

    # Collapse sub-annual monthly steps to integer-year means
    yr_int = np.floor(years_sel + 1.0e-4).astype(np.int64)
    uniq_yrs = np.unique(yr_int)
    out = np.empty((uniq_yrs.size, lat.size, lon.size), dtype=np.float32)
    for k, y in enumerate(uniq_yrs):
        out[k] = arr_sel[yr_int == y].mean(axis=0).astype(np.float32)
    ds.close()
    return uniq_yrs.astype(np.float64), lat, lon, out


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CEDS/CMIP7 aerosol NetCDF4 files to AOBA NPZ.")
    parser.add_argument("--so2", type=Path, required=True, help="CEDS SO2 emissions NetCDF4")
    parser.add_argument("--bc", type=Path, default=None, help="Optional CEDS BC emissions NetCDF4")
    parser.add_argument("--oc", type=Path, default=None, help="Optional CEDS OC emissions NetCDF4")
    parser.add_argument("--year-min", type=float, default=1850.0)
    parser.add_argument("--year-max", type=float, default=2150.0)
    parser.add_argument("--target-glevel", type=int, default=-1, help="Optional SCVT glevel for direct Voronoi binning")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    years, lat, lon, so2 = _read_species_annual(
        args.so2, ("SO2_em_anthro", "SO2", "so2", "emiso2"), args.year_min, args.year_max
    )
    so4 = (so2.astype(np.float64) * SO2_TO_SO4_MASS_FACTOR).astype(np.float32)
    bc = np.zeros_like(so4)
    oc = np.zeros_like(so4)
    if args.bc is not None:
        _, _, _, bc = _read_species_annual(
            args.bc, ("BC_em_anthro", "BC", "bc", "emibc"), args.year_min, args.year_max
        )
    if args.oc is not None:
        _, _, _, oc = _read_species_annual(
            args.oc, ("OC_em_anthro", "OC", "oc", "emioc"), args.year_min, args.year_max
        )
    carea = _regular_grid_cell_area_m2(lat, lon)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.target_glevel >= 0:
        import torch
        from aoba.scvt_mesh import build_scvt_mesh

        mesh = build_scvt_mesh(int(args.target_glevel), use_earth2014=True, device=torch.device("cpu"))
        lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")
        a_flat = carea.reshape(-1)
        nt = years.size
        binned, denom = spherical_voronoi_bin_to_scvt(
            lat_2d.reshape(-1),
            lon_2d.reshape(-1),
            a_flat,
            {
                "so4": so4.reshape(nt, -1),
                "bc": bc.reshape(nt, -1),
                "oc": oc.reshape(nt, -1),
            },
            mesh,
            land_only=False,
        )
        scvt_area = mesh.area_cell.detach().cpu().numpy().astype(np.float64)
        scale = np.where((denom > 0.0) & (scvt_area > 0.0), denom / np.maximum(scvt_area, 1.0), 1.0).astype(np.float32)
        np.savez_compressed(
            args.out,
            years=years,
            so4=np.maximum(binned["so4"] * scale[None, :], 0.0).astype(np.float32),
            bc=np.maximum(binned["bc"] * scale[None, :], 0.0).astype(np.float32),
            oc=np.maximum(binned["oc"] * scale[None, :], 0.0).astype(np.float32),
        )
    else:
        np.savez_compressed(args.out, years=years, lat_deg=lat, lon_deg=lon, carea=carea, so4=so4, bc=bc, oc=oc)
    logger.info("Saved %s (%d years, SO4 total[0]=%.2f Tg/yr, SO4 total[-1]=%.2f Tg/yr)",
                args.out, years.size,
                float((so4[0] * carea).sum() * 365.2425 * 86400.0 * 1e-9),
                float((so4[-1] * carea).sum() * 365.2425 * 86400.0 * 1e-9))


if __name__ == "__main__":
    main()
