#!/usr/bin/env python3
"""Evaluate CMIP7 forcing-response experiments (`piClim-*` ERF, `AMIP`, `abrupt-4xCO2` Gregory ECS).

Computes monthly paired-difference Effective Radiative Forcing (ERF) with clear-sky/CRE
decomposition (`ERF_tot`, `ERF_SW_clr`, `ERF_SWCRE`, `ERF_LW_clr`, `ERF_LWCRE` ± 1 SE),
or coupled `abrupt-4xCO2` Gregory regression (`ERF_4x`, `ECS`, `λ_net`, `λ_SWCRE`, `λ_LWCRE`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import zarr


def _load_global_monthly_fluxes(run_dir: Path, year_start: int = 1, year_end: int = 9999) -> dict[str, np.ndarray]:
    """Concatenate global area-weighted monthly mean TOA fluxes and `tas` across available years."""
    series: dict[str, list[np.ndarray]] = {
        k: [] for k in ("tas", "asr", "olr", "rsdt", "rsut", "rlut", "rsutcs", "rlutcs", "lwp", "iwp", "clt")
    }
    year_dirs = sorted(p for p in run_dir.glob("year_*") if p.is_dir())
    for yd in year_dirs:
        try:
            yr = int(yd.name.split("_")[1])
        except Exception:
            continue
        if yr < year_start or yr > year_end:
            continue
        mp = yd / "monthly.zarr"
        cp = yd / "cmip7_monthly.zarr"
        if not mp.is_dir():
            continue
        gm = zarr.open_group(str(mp), mode="r")
        gc = zarr.open_group(str(cp), mode="r") if cp.is_dir() else None
        lat = np.asarray(gm["lat_cell"][:], dtype=np.float64)
        if np.nanmax(np.abs(lat)) < 4.0:
            lat = np.rad2deg(lat)
        fx_p = run_dir / "cmip7_fx.zarr"
        mz_p = run_dir / "mesh.zarr"
        w = None
        if fx_p.is_dir():
            gfx = zarr.open_group(str(fx_p), mode="r")
            if "areacella" in gfx:
                w = np.asarray(gfx["areacella"][:], dtype=np.float64)
        if w is None and mz_p.is_dir():
            gmz = zarr.open_group(str(mz_p), mode="r")
            if "area_cell" in gmz:
                w = np.asarray(gmz["area_cell"][:], dtype=np.float64)
        if w is None:
            w = np.asarray(gm["area_cell"][:], dtype=np.float64) if "area_cell" in gm else np.ones(lat.size, dtype=np.float64)
        w = w / w.sum()
        n_m = min(12, gm["asr"].shape[0])

        def _gmean(grp: Any, key: str, idx_hi: int) -> np.ndarray | None:
            if grp is None or key not in grp:
                return None
            arr = np.asarray(grp[key][:], dtype=np.float64)[-idx_hi:]
            return np.nansum(arr * w[None, :], axis=1)

        t_m = _gmean(gm, "temp", n_m)
        if t_m is not None:
            t_arr = np.asarray(gm["temp"][:, 0, :], dtype=np.float64)[-n_m:]
            series["tas"].append(np.nansum(t_arr * w[None, :], axis=1))
        for k in ("asr", "olr", "lwp", "iwp", "clt"):
            v = _gmean(gm, k, n_m)
            if v is not None:
                series[k].append(v)
        if gc is not None:
            for k in ("rsdt", "rsut", "rlut", "rsutcs", "rlutcs"):
                v = _gmean(gc, k, n_m)
                if v is not None:
                    series[k].append(v)
    return {k: np.concatenate(v, axis=0) for k, v in series.items() if v}


def eval_erf(ctrl_dir: Path, pert_dir: Path, skip_months: int = 2) -> dict[str, Any]:
    c = _load_global_monthly_fluxes(ctrl_dir)
    p = _load_global_monthly_fluxes(pert_dir)
    n = min(len(c.get("asr", [])), len(p.get("asr", [])))
    s = min(skip_months, max(0, n - 1))

    def _diff_stats(vals: np.ndarray) -> dict[str, float]:
        x = vals[s:n]
        se = float(np.nanstd(x, ddof=1) / np.sqrt(max(len(x), 1))) if len(x) > 1 else 0.0
        return {"mean": float(np.nanmean(x)), "se": se, "n_mo": int(len(x))}

    out: dict[str, Any] = {"mode": "piclim_erf", "ctrl": str(ctrl_dir), "pert": str(pert_dir)}
    out["ERF_tot_wm2"] = _diff_stats((p["asr"] - p["olr"])[:n] - (c["asr"] - c["olr"])[:n])
    out["dASR_wm2"] = _diff_stats(p["asr"][:n] - c["asr"][:n])
    out["dOLR_wm2"] = _diff_stats(p["olr"][:n] - c["olr"][:n])
    if "rsutcs" in c and "rsutcs" in p and "rsut" in c and "rsut" in p:
        nc_ = min(n, len(c["rsutcs"]), len(p["rsutcs"]))
        sw_clr = -(p["rsutcs"][:nc_] - c["rsutcs"][:nc_])
        sw_cre = ((p["rsutcs"] - p["rsut"])[:nc_] - (c["rsutcs"] - c["rsut"])[:nc_])
        out["ERF_SW_clr_wm2"] = _diff_stats(sw_clr)
        out["ERF_SWCRE_wm2"] = _diff_stats(sw_cre)
    if "rlutcs" in c and "rlutcs" in p and "rlut" in c and "rlut" in p:
        nc_ = min(n, len(c["rlutcs"]), len(p["rlutcs"]))
        lw_clr = -(p["rlutcs"][:nc_] - c["rlutcs"][:nc_])
        lw_cre = ((p["rlutcs"] - p["rlut"])[:nc_] - (c["rlutcs"] - c["rlut"])[:nc_])
        out["ERF_LW_clr_wm2"] = _diff_stats(lw_clr)
        out["ERF_LWCRE_wm2"] = _diff_stats(lw_cre)
    for k in ("tas", "lwp", "iwp", "clt"):
        if k in c and k in p:
            mult = 1000.0 if k in ("lwp", "iwp") else 1.0
            out[f"d_{k}"] = _diff_stats((p[k][:n] - c[k][:n]) * mult)
    return out


def eval_gregory(ctrl_dir: Path, pert_dir: Path) -> dict[str, Any]:
    c = _load_global_monthly_fluxes(ctrl_dir)
    p = _load_global_monthly_fluxes(pert_dir)
    n_yr_p = len(p["tas"]) // 12
    n_yr_c = max(1, len(c["tas"]) // 12)
    t_c = float(np.nanmean(c["tas"][: n_yr_c * 12]))
    n_c = float(np.nanmean((c["asr"] - c["olr"])[: n_yr_c * 12]))
    dt = np.array([float(np.nanmean(p["tas"][y * 12 : (y + 1) * 12]) - t_c) for y in range(n_yr_p)])
    dn = np.array([float(np.nanmean((p["asr"] - p["olr"])[y * 12 : (y + 1) * 12]) - n_c) for y in range(n_yr_p)])
    out: dict[str, Any] = {"mode": "gregory_4xco2", "n_years": int(n_yr_p), "dT_yr": dt.tolist(), "dN_yr": dn.tolist()}
    if n_yr_p >= 2 and float(np.std(dt)) > 1e-6:
        slope, intercept = np.polyfit(dt, dn, 1)
        ecs_4x = -intercept / slope if slope < 0 else float("nan")
        out["ERF_4x_wm2"] = float(intercept)
        out["lambda_net_wm2_k"] = float(slope)
        out["ECS_2x_K"] = float(0.5 * ecs_4x)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CMIP7 ERF / Gregory forcing-response experiments.")
    parser.add_argument("--mode", choices=("erf", "gregory"), required=True)
    parser.add_argument("--ctrl", type=Path, required=True)
    parser.add_argument("--pert", type=Path, required=True)
    parser.add_argument("--skip-months", type=int, default=2)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = eval_erf(args.ctrl, args.pert, skip_months=args.skip_months) if args.mode == "erf" else eval_gregory(args.ctrl, args.pert)
    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
