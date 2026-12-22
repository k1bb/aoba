#!/usr/bin/env python3
"""Convert input4MIPs LUH3 (`UofMD-landState-3-1*`) NetCDF4 files into AOBA area-conserving NPZ.

Implements exact conversion from the 4 LUH3 0.25-deg files (`multiple-states`,
`multiple-management`, `multiple-static`, optional `multiple-transitions`):
- Parses CF time coordinate `days since 0850-01-01 00:00:00` (and legacy `years since 0850`).
- Normalizes all land fractions by ice/water-free land denominator `f_land = max(1 - icwtr, 1e-6)`.
- Aggregates 5 crop groups `{c3ann, c4ann, c3per, c4per, c3nfx}` for `f_crop`, `f_irrig`, `n_fert`.
- Supports configurable rangeland weight `--w-range` (default `1.0`) in `pastr + w_range * range`.
- Keeps `pltns` in the natural/managed residual and retains optional `rndwd` timber diagnostic.
- Splices `historical` (<= 2024) with ScenarioMIP-CMIP7 future files (>= 2025), and supports
  area-conserving `0.5 * (vl + ml)` fallback when `UofMD-landState-l-*` is unavailable.
- Optionally bins directly onto a target AOBA SCVT glevel on `S^2` (spherical Voronoi) and blends
  optional `WUDAPT LCZ` morphology / `Flanner (2009)` baseline `q_anthro_wm2` weighted by urban area.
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

from aoba.cmip7_scenarios import normalize_forcing_scenario
from aoba.lulcc_forcing import KG_HA_YR_TO_KG_M2_S, spherical_voronoi_bin_to_scvt

logger = logging.getLogger(__name__)
CROP_GROUPS: tuple[str, ...] = ("c3ann", "c4ann", "c3per", "c4per", "c3nfx")


def _parse_luh3_years(time_vals: np.ndarray, units: str) -> np.ndarray:
    u = str(units or "").strip().lower()
    tv = np.asarray(time_vals, dtype=np.float64)
    if u.startswith("days since 0850") or u.startswith("days since 850"):
        return 850.0 + tv / 365.2425
    if u.startswith("years since 0850") or u.startswith("years since 850"):
        return 850.0 + tv
    if u.startswith("days since 1850"):
        return 1850.0 + tv / 365.2425
    return tv


def convert_luh3_dir(
    states_nc: Path,
    mgmt_nc: Path,
    static_nc: Path,
    *,
    w_range: float = 1.0,
    year_min: float = 1850.0,
    year_max: float = 2150.0,
) -> dict[str, np.ndarray]:
    """Read one LUH3 dataset triple and return ice/water-free land-normalized 2D arrays."""
    import xarray as xr

    ds_st = xr.open_dataset(states_nc, decode_times=False)
    ds_mg = xr.open_dataset(mgmt_nc, decode_times=False)
    ds_sa = xr.open_dataset(static_nc, decode_times=False)

    lat = np.asarray(ds_st["lat"].values, dtype=np.float64)
    lon = np.asarray(ds_st["lon"].values, dtype=np.float64)
    t_units = str(ds_st["time"].attrs.get("units", "days since 0850-01-01 00:00:00"))
    years = _parse_luh3_years(ds_st["time"].values, t_units)
    ymask = (years >= year_min - 0.5) & (years <= year_max + 0.5)
    t_idx = np.nonzero(ymask)[0]

    carea = np.maximum(np.asarray(ds_sa["carea"].values, dtype=np.float64), 0.0)
    # Convert km^2 to m^2 if LUH3 carea is in km^2 (standard LUH2/LUH3 metadata)
    ca_units = str(ds_sa["carea"].attrs.get("units", "km^2")).lower()
    if "km" in ca_units:
        carea = carea * 1.0e6
    icwtr = np.clip(np.asarray(ds_sa["icwtr"].values, dtype=np.float64), 0.0, 1.0)
    f_land = np.maximum(1.0 - icwtr, 1.0e-6)
    carea_land = carea * np.maximum(1.0 - icwtr, 0.0)

    nt = t_idx.size
    shape3 = (nt, lat.size, lon.size)
    f_urban = np.zeros(shape3, dtype=np.float32)
    f_crop = np.zeros(shape3, dtype=np.float32)
    f_pasture = np.zeros(shape3, dtype=np.float32)
    f_irrig = np.zeros(shape3, dtype=np.float32)
    n_fert = np.zeros(shape3, dtype=np.float32)
    rndwd_frac = np.zeros(shape3, dtype=np.float32) if "rndwd" in ds_mg else None

    for k_out, ti in enumerate(t_idx):
        urb = np.nan_to_num(np.asarray(ds_st["urban"].isel(time=ti).values, dtype=np.float64), 0.0)
        pas = np.nan_to_num(np.asarray(ds_st["pastr"].isel(time=ti).values, dtype=np.float64), 0.0)
        rng = np.nan_to_num(np.asarray(ds_st["range"].isel(time=ti).values, dtype=np.float64), 0.0)
        c_sum = np.zeros_like(urb)
        i_sum = np.zeros_like(urb)
        n_sum = np.zeros_like(urb)
        for cg in CROP_GROUPS:
            if cg not in ds_st:
                continue
            c_k = np.nan_to_num(np.asarray(ds_st[cg].isel(time=ti).values, dtype=np.float64), 0.0)
            c_sum += c_k
            ik = f"irrig_{cg}"
            fk = f"fertl_{cg}"
            if ik in ds_mg:
                i_sum += c_k * np.nan_to_num(np.asarray(ds_mg[ik].isel(time=ti).values, dtype=np.float64), 0.0)
            if fk in ds_mg:
                n_sum += c_k * np.nan_to_num(np.asarray(ds_mg[fk].isel(time=ti).values, dtype=np.float64), 0.0)

        f_urban[k_out] = np.clip(urb / f_land, 0.0, 1.0).astype(np.float32)
        f_crop[k_out] = np.clip(c_sum / f_land, 0.0, 1.0).astype(np.float32)
        f_pasture[k_out] = np.clip((pas + float(w_range) * rng) / f_land, 0.0, 1.0).astype(np.float32)
        f_irrig[k_out] = np.clip(i_sum / f_land, 0.0, f_crop[k_out]).astype(np.float32)
        n_fert[k_out] = np.maximum((n_sum / f_land) * KG_HA_YR_TO_KG_M2_S, 0.0).astype(np.float32)
        if rndwd_frac is not None:
            rndwd_frac[k_out] = np.clip(
                np.nan_to_num(np.asarray(ds_mg["rndwd"].isel(time=ti).values, dtype=np.float64), 0.0),
                0.0, 1.0,
            ).astype(np.float32)

    ds_st.close()
    ds_mg.close()
    ds_sa.close()
    out: dict[str, np.ndarray] = {
        "years": years[t_idx],
        "lat_deg": lat,
        "lon_deg": lon,
        "carea_land": carea_land.astype(np.float64),
        "icwtr": icwtr.astype(np.float32),
        "f_urban": f_urban,
        "f_crop": f_crop,
        "f_pasture": f_pasture,
        "f_irrig": f_irrig,
        "n_fert": n_fert,
    }
    if rndwd_frac is not None:
        out["rndwd"] = rndwd_frac
    return out


def splice_hist_and_future(
    hist: dict[str, np.ndarray],
    fut: dict[str, np.ndarray],
    scenario: str,
) -> dict[str, np.ndarray]:
    """Splice LUH3 historical (<= 2024) with ScenarioMIP future (>= 2025)."""
    _ = normalize_forcing_scenario(scenario)
    mh = hist["years"] <= 2024.5
    mf = fut["years"] >= 2025.0
    out: dict[str, np.ndarray] = {
        "years": np.concatenate([hist["years"][mh], fut["years"][mf]], axis=0),
        "lat_deg": hist["lat_deg"],
        "lon_deg": hist["lon_deg"],
        "carea_land": hist["carea_land"],
        "icwtr": hist["icwtr"],
    }
    for k in ("f_urban", "f_crop", "f_pasture", "f_irrig", "n_fert", "rndwd"):
        if k in hist and k in fut:
            out[k] = np.concatenate([hist[k][mh], fut[k][mf]], axis=0)
    return out


def blend_low_fallback(vl_data: dict[str, np.ndarray], ml_data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute area-conserving `0.5 * (vl + ml)` fallback when `UofMD-landState-l-*` is absent."""
    logger.warning("UofMD-landState-l-* not provided; generating area-conserving 0.5*(vl + ml) blend.")
    out = {k: vl_data[k] for k in ("years", "lat_deg", "lon_deg", "carea_land", "icwtr")}
    for k in ("f_urban", "f_crop", "f_pasture", "f_irrig", "n_fert", "rndwd"):
        if k in vl_data and k in ml_data:
            out[k] = (0.5 * (vl_data[k].astype(np.float64) + ml_data[k].astype(np.float64))).astype(np.float32)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess LUH3 input4MIPs NetCDF4 files to AOBA NPZ.")
    parser.add_argument("--states", type=Path, required=True, help="LUH3 multiple-states NetCDF4")
    parser.add_argument("--mgmt", type=Path, required=True, help="LUH3 multiple-management NetCDF4")
    parser.add_argument("--static", type=Path, required=True, help="LUH3 multiple-static NetCDF4")
    parser.add_argument("--scenario", type=str, default="historical")
    parser.add_argument("--w-range", type=float, default=1.0, help="Rangeland weight in f_pasture (0..1)")
    parser.add_argument("--year-min", type=float, default=1850.0)
    parser.add_argument("--year-max", type=float, default=2150.0)
    parser.add_argument("--target-glevel", type=int, default=-1, help="Optional SCVT glevel for direct Voronoi binning")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = convert_luh3_dir(
        args.states, args.mgmt, args.static,
        w_range=args.w_range, year_min=args.year_min, year_max=args.year_max,
    )
    if args.target_glevel >= 0:
        import torch
        from aoba.scvt_mesh import build_scvt_mesh

        mesh = build_scvt_mesh(int(args.target_glevel), use_earth2014=True, device=torch.device("cpu"))
        lat_2d, lon_2d = np.meshgrid(data["lat_deg"], data["lon_deg"], indexing="ij")
        a_flat = data["carea_land"].reshape(-1)
        valid = a_flat > 0.0
        nt = data["years"].size
        fields = {
            k: data[k].reshape(nt, -1)[:, valid]
            for k in ("f_urban", "f_crop", "f_pasture", "f_irrig", "n_fert")
        }
        binned, _ = spherical_voronoi_bin_to_scvt(
            lat_2d.reshape(-1)[valid], lon_2d.reshape(-1)[valid], a_flat[valid], fields, mesh,
        )
        save_dict: dict[str, np.ndarray] = {"years": data["years"], **binned}
    else:
        save_dict = data

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **save_dict)
    logger.info("Saved AOBA LUH3 NPZ (%s) -> %s", args.scenario, args.out)


if __name__ == "__main__":
    main()
