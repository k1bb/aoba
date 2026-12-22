#!/usr/bin/env python3
"""Run an AOBA-ORM idealized Double-Gyre experiment on a closed hexagonal Voronoi beta-plane basin."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch
import xarray as xr

from aoba import build_configs_from_dict, init_aoba_model, step_aoba_model
import aoba.constants as C
from aoba.io_zarr import save_zarr
from aoba.ocean_bc_grid import get_ogcm_cell_winds
from aoba.ocean_ogcm import KAPPA_GM
from aoba.params import compose_mode_and_experiment
from aoba.runtime import get_device, get_output_dir, synchronize_device
from aoba.scvt_dynamics import compute_scvt_vorticity


def _precompute_diagnostics_geometry(mesh, ogcm) -> dict[str, np.ndarray]:
    """Precompute wet-neighbor stencils, dual-vertex honeycomb stencils, and Hallberg R_GM diagnostics."""
    wet0 = ogcm.wet_c[0].detach().cpu().numpy().astype(bool)
    wet_e0 = ogcm.wet_e[0].detach().cpu().numpy().astype(bool)
    nc = int(mesh.n_cells)
    nv = int(mesh.n_verts)

    coe = mesh.cells_on_edge.detach().cpu().numpy()
    voe = mesh.verts_on_edge.detach().cpu().numpy()
    eoc = mesh.edges_on_cell.detach().cpu().numpy()
    eov = mesh.edges_on_vert.detach().cpu().numpy()
    f_edge = 0.5 * (mesh.f_cell[coe[:, 0]] + mesh.f_cell[coe[:, 1]]).detach().cpu().numpy().astype(np.float64)
    dc_edge = mesh.dc_edge.detach().cpu().numpy().astype(np.float64)
    h_col_e = np.maximum(ogcm.h_col_e.detach().cpu().numpy().astype(np.float64), 10.0)
    beta_val = float(getattr(mesh, "planar_beta_s1m1", 2.0 * C.OMEGA_EARTH / C.EARTH_RADIUS))
    if beta_val <= 0.0:
        beta_val = 2.0 * C.OMEGA_EARTH / C.EARTH_RADIUS

    # Exact Hallberg (2013) R_GM matching ocean_ogcm.py:718-728
    c1_bc_e = 2.2 * np.sqrt(np.clip(h_col_e / 1500.0, 0.01, 1.0)) * (0.60 + 0.40 / (1.0 + (np.abs(f_edge) / 8.0e-5) ** 2))
    f_eff_ld = np.maximum(np.abs(f_edge), np.sqrt(2.0 * beta_val * c1_bc_e))
    ld_edge_m = c1_bc_e / np.maximum(f_eff_ld, 1.0e-6)
    shelf_taper = np.clip((h_col_e - 50.0) / 200.0, 0.10, 1.0)
    gm_scale_e = (1.0 / (1.0 + (ld_edge_m / np.maximum(dc_edge, 1.0e3)) ** 2)) * shelf_taper

    wet_ef_c = wet_e0[eoc]
    w_sum = np.maximum(wet_ef_c.sum(axis=1), 1)
    gm_scale_c = np.where(wet0, (gm_scale_e[eoc] * wet_ef_c).sum(axis=1) / w_sum, np.nan).astype(np.float32)
    ld_km_c = np.where(wet0, (ld_edge_m[eoc] * wet_ef_c).sum(axis=1) / w_sum * 1.0e-3, np.nan).astype(np.float32)

    # 6 neighbor cells per cell (for 2dx hex Laplacian)
    c0_e = coe[eoc, 0]
    c1_e = coe[eoc, 1]
    self_idx = np.arange(nc, dtype=np.int64)[:, None]
    nb_c = np.where(c0_e == self_idx, c1_e, c0_e)
    all_nb_wet = wet0 & np.all(wet0[nb_c], axis=1)

    # 6 dual vertices per cell (for mapping zeta_v -> cell)
    cell_verts = np.empty((nc, 6), dtype=np.int64)
    for k in range(6):
        cell_verts[:, k] = voe[eoc[:, k], 0]
    # Deduplicate properly: take all 12 incident vertex endpoints (each vertex appears twice)
    cell_verts_12 = voe[eoc].reshape(nc, 12)
    wet_v_int = np.all(wet_e0[eov], axis=1)

    # 3 neighbor vertices per vertex (for dual-vertex honeycomb 2dx Laplacian)
    v_idx = np.arange(nv, dtype=np.int64)[:, None]
    v0_e = voe[eov, 0]
    v1_e = voe[eov, 1]
    nb_v = np.where(v0_e == v_idx, v1_e, v0_e)
    all_nb_v_wet = wet_v_int & np.all(wet_v_int[nb_v], axis=1)

    hx_km = mesh.planar_x_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3
    hy_km = mesh.planar_y_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3
    wbc_c = all_nb_wet & (hx_km < -1250.0) & (np.abs(hy_km) < 1050.0)
    # Vertex x, y approx mean of adjacent cell centroids
    vx_km = hx_km[coe[eov[:, 0], 0]]
    vy_km = hy_km[coe[eov[:, 0], 0]]
    wbc_v = all_nb_v_wet & (vx_km < -1250.0) & (np.abs(vy_km) < 1050.0)

    # Transect bands for meridional barotropic transport streamfunction Psi [Sv]
    dx_km = float(mesh.planar_dx_m) * 1.0e-3
    band_half = max(60.0, 1.05 * dx_km)
    subtrop_band = wet0 & (np.abs(hy_km + 900.0) <= band_half)
    subpol_band = wet0 & (np.abs(hy_km - 900.0) <= band_half)

    return {
        "wet0": wet0,
        "wet_e0": wet_e0,
        "wet_v_int": wet_v_int,
        "nb_c": nb_c,
        "all_nb_wet": all_nb_wet,
        "wbc_c": wbc_c,
        "nb_v": nb_v,
        "all_nb_v_wet": all_nb_v_wet,
        "wbc_v": wbc_v,
        "cell_verts_12": cell_verts_12,
        "gm_scale_c": gm_scale_c,
        "ld_km_c": ld_km_c,
        "hx_km": hx_km,
        "hy_km": hy_km,
        "subtrop_band": subtrop_band,
        "subpol_band": subpol_band,
        "dx_m": np.array([float(mesh.planar_dx_m)], dtype=np.float64),
    }


def _gyre_transport_sv(v_bt: np.ndarray, h_col: np.ndarray, hx_km: np.ndarray, mask: np.ndarray, dx_m: float, band_half_km: float) -> float:
    """Estimate peak meridional barotropic transport Psi [Sv] integrated eastward along a zonal band."""
    if not np.any(mask):
        return 0.0
    xs = hx_km[mask]
    tr = (v_bt[mask] * h_col[mask])  # [m^2/s]
    order = np.argsort(xs)
    xs_s = xs[order]
    tr_s = tr[order]
    # Bin into zonal columns of width dx_km so every row in band averages consistently
    dx_km = max(dx_m * 1.0e-3, 1.0)
    bins = np.floor((xs_s - xs_s.min()) / dx_km + 0.5).astype(np.int64)
    n_b = int(bins.max()) + 1
    b_mean = np.zeros(n_b, dtype=np.float64)
    b_cnt = np.zeros(n_b, dtype=np.int64)
    np.add.at(b_mean, bins, tr_s)
    np.add.at(b_cnt, bins, 1)
    valid = b_cnt > 0
    if not np.any(valid):
        return 0.0
    b_mean[valid] /= b_cnt[valid]
    psi_sv = np.cumsum(b_mean[valid]) * dx_m * 1.0e-6
    return float(np.max(np.abs(psi_sv)))


def _save_ckpt(ckpt_path: Path, step_done: int, model, records: dict[str, list]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    ogcm = model.ogcm
    ogcm_keep = ("temp", "sal", "u_edge", "u_baro", "eta", "w_vel", "t_comp", "s_comp", "u_vert_xyz", "h_bl", "kv_last")
    torch.save(
        {
            "step_done": int(step_done),
            "sim_time_sec": float(model.sim_time_sec),
            "step_count": int(model.step_count),
            "ogcm": {k: getattr(ogcm, k).detach().cpu() for k in ogcm_keep if getattr(ogcm, k, None) is not None},
            "t_ocean_ml": model.sfc.t_ocean_ml.detach().cpu(),
            "records": records,
        },
        tmp,
    )
    os.replace(tmp, ckpt_path)


def _write_zarr(out_zarr: Path, records: dict[str, list], mesh, geom: dict[str, np.ndarray], meta: dict) -> None:
    t_days = np.asarray(records["time_days"], dtype=np.float64)
    n_cells = int(mesh.n_cells)
    data_vars = {
        "ssh_m": (("time", "n_cell"), np.stack(records["ssh_m"], axis=0)),
        "sst_c": (("time", "n_cell"), np.stack(records["sst_c"], axis=0)),
        "u_sfc": (("time", "n_cell"), np.stack(records["u_sfc"], axis=0)),
        "v_sfc": (("time", "n_cell"), np.stack(records["v_sfc"], axis=0)),
        "speed_sfc": (("time", "n_cell"), np.stack(records["speed_sfc"], axis=0)),
        "rossby_zf": (("time", "n_cell"), np.stack(records["rossby_zf"], axis=0)),
        "u_100m": (("time", "n_cell"), np.stack(records["u_100m"], axis=0)),
        "v_100m": (("time", "n_cell"), np.stack(records["v_100m"], axis=0)),
        "temp_300m_c": (("time", "n_cell"), np.stack(records["temp_300m_c"], axis=0)),
        "ke_mean_j_m3": ("time", np.asarray(records["ke_mean_j_m3"], dtype=np.float32)),
        "max_speed_m_s": ("time", np.asarray(records["max_speed_m_s"], dtype=np.float32)),
        "ssh_span_m": ("time", np.asarray(records["ssh_span_m"], dtype=np.float32)),
        "gyre_subtrop_sv": ("time", np.asarray(records["gyre_subtrop_sv"], dtype=np.float32)),
        "gyre_subpol_sv": ("time", np.asarray(records["gyre_subpol_sv"], dtype=np.float32)),
        "eta_2dx_ratio_wbc": ("time", np.asarray(records["eta_2dx_ratio_wbc"], dtype=np.float32)),
        "spd_2dx_ratio_wbc": ("time", np.asarray(records["spd_2dx_ratio_wbc"], dtype=np.float32)),
        "zeta_v_2dx_ratio_wbc": ("time", np.asarray(records["zeta_v_2dx_ratio_wbc"], dtype=np.float32)),
        "eta_2dx_ratio_all": ("time", np.asarray(records["eta_2dx_ratio_all"], dtype=np.float32)),
        "spd_2dx_ratio_all": ("time", np.asarray(records["spd_2dx_ratio_all"], dtype=np.float32)),
        "wet_mask": ("n_cell", geom["wet0"].astype(np.uint8)),
        "f_cell": ("n_cell", mesh.f_cell.detach().cpu().numpy().astype(np.float32)),
        "gm_scale_cell": ("n_cell", geom["gm_scale_c"]),
        "kappa_gm_eff_cell": ("n_cell", geom["gm_scale_c"] * np.float32(KAPPA_GM)),
        "ld_km_cell": ("n_cell", geom["ld_km_c"]),
        "hex_x_km": ("n_cell", geom["hx_km"]),
        "hex_y_km": ("n_cell", geom["hy_km"]),
        "hex_verts_km": (("n_cell", "hex_vert", "xy"), mesh.planar_hex_verts_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3),
        "outer_hex_km": (("hex_vert", "xy"), mesh.planar_outer_hex_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3),
    }
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": t_days / 365.0,
            "time_days": ("time", t_days),
            "n_cell": np.arange(n_cells, dtype=np.int64),
            "hex_vert": np.arange(6, dtype=np.int64),
            "xy": np.arange(2, dtype=np.int64),
        },
        attrs=meta,
    )
    save_zarr(ds, out_zarr, overwrite=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AOBA-ORM idealized Double-Gyre experiment.")
    parser.add_argument("--mode", type=str, default="AOBA-ORM")
    parser.add_argument("--exp", type=str, default="double_gyre", help="'double_gyre' (64x64) or 'double_gyre_hr' (256x256)")
    parser.add_argument("--grid-mode", type=str, default="bc", choices=["bc", "b", "c"])
    parser.add_argument("--years", type=float, default=10.0)
    parser.add_argument("--out-days", type=float, default=5.0)
    parser.add_argument("--dt", type=float, default=0.0, help="Optional dt_host override [s] (<=0 uses experiment default).")
    parser.add_argument("--out-dir", type=str, default=str(get_output_dir("orm_double_gyre")))
    parser.add_argument("--zarr-name", type=str, default="orm_double_gyre.zarr")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-ckpt-years", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    out_zarr = out_dir / args.zarr_name
    done_flag = out_dir / "_COMPLETE"

    dev = torch.device(args.device) if args.device else get_device()
    raw = compose_mode_and_experiment(args.mode, exp_key=args.exp)
    raw["forcing"]["ocean_grid_mode"] = str(args.grid_mode)
    if args.dt > 0.0:
        raw["grid"]["dt_host"] = float(args.dt)
    cfg, _ = build_configs_from_dict(raw, apply_modules=True)

    model = init_aoba_model(cfg, device=dev)
    mesh = model.mesh
    ogcm = model.ogcm
    assert ogcm is not None

    geom = _precompute_diagnostics_geometry(mesh, ogcm)
    wet0 = geom["wet0"]
    wet_v_int = geom["wet_v_int"]
    nb_c = geom["nb_c"]
    all_nb_wet = geom["all_nb_wet"]
    wbc_c = geom["wbc_c"]
    nb_v = geom["nb_v"]
    all_nb_v_wet = geom["all_nb_v_wet"]
    wbc_v = geom["wbc_v"]
    cell_verts_12 = geom["cell_verts_12"]
    f_cell_np = mesh.f_cell.detach().cpu().numpy().astype(np.float64)
    f_safe = np.where(np.abs(f_cell_np) > 1.0e-6, f_cell_np, 1.0e-5)
    h_col_np = ogcm.h_col.detach().cpu().numpy().astype(np.float64)
    vol_c_np = (ogcm.h_c.detach().cpu().numpy().astype(np.float64)) * mesh.area_cell.detach().cpu().numpy().astype(np.float64)[None, :]
    vol_tot = max(float(vol_c_np.sum()), 1.0)
    z_c_np = ogcm.z_c.detach().cpu().numpy()
    k_100m = int(np.argmin(np.abs(z_c_np - 100.0)))
    k_300m = int(np.argmin(np.abs(z_c_np - 300.0)))
    wet_v_int_t = torch.tensor(wet_v_int, device=dev, dtype=ogcm.u_edge.dtype)
    dx_m = float(mesh.planar_dx_m)
    band_half_km = max(60.0, 1.05 * dx_m * 1.0e-3)

    rec_keys = [
        "time_days", "ssh_m", "sst_c", "u_sfc", "v_sfc", "speed_sfc", "rossby_zf",
        "u_100m", "v_100m", "temp_300m_c",
        "ke_mean_j_m3", "max_speed_m_s", "ssh_span_m", "gyre_subtrop_sv", "gyre_subpol_sv",
        "eta_2dx_ratio_wbc", "spd_2dx_ratio_wbc", "zeta_v_2dx_ratio_wbc",
        "eta_2dx_ratio_all", "spd_2dx_ratio_all",
    ]
    records: dict[str, list] = {k: [] for k in rec_keys}
    start_step = 0

    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_step = int(ck["step_done"])
        model.sim_time_sec = float(ck["sim_time_sec"])
        model.step_count = int(ck["step_count"])
        for k, v in ck["ogcm"].items():
            if hasattr(ogcm, k) and getattr(ogcm, k, None) is not None:
                getattr(ogcm, k).copy_(v.to(dev))
        model.sfc.t_ocean_ml.copy_(ck["t_ocean_ml"].to(dev))
        records = ck["records"]
        print(f"Resumed AOBA-ORM at step {start_step} (day {model.sim_time_sec/86400.0:.1f})", flush=True)

    dt = float(cfg.dt_host)
    steps_per_day = max(int(round(86400.0 / dt)), 1)
    n_steps = max(int(round(args.years * 365.0 * steps_per_day)), 1)
    if args.max_steps > 0:
        n_steps = min(n_steps, int(args.max_steps))
    out_stride = max(int(round(args.out_days * steps_per_day)), 1)
    ckpt_stride = max(int(round(args.save_ckpt_years * 365.0 * steps_per_day)), 1)

    gm_wet = geom["gm_scale_c"][wet0]
    ld_wet = geom["ld_km_c"][wet0]
    meta = {
        "experiment": out_zarr.stem,
        "mode": "AOBA-ORM",
        "exp_key": str(args.exp),
        "ocean_grid_mode": str(cfg.ocean_grid_mode),
        "glevel": int(cfg.glevel),
        "planar_nx": int(cfg.planar_nx),
        "planar_ny": int(cfg.planar_ny),
        "dx_m": dx_m,
        "domain_width_km": float(cfg.planar_nx * dx_m * 1.0e-3),
        "ocean_nz": int(cfg.ocean_nz),
        "ocean_depth_m": float(cfg.planar_ocean_depth_m),
        "planar_lat_deg": float(cfg.planar_lat_deg),
        "planar_beta_s1m1": float(getattr(mesh, "planar_beta_s1m1", 0.0)),
        "dt_s": dt,
        "kappa_gm_m2_s": float(KAPPA_GM),
        "gm_scale_mean": float(np.nanmean(gm_wet)),
        "ld_km_mean": float(np.nanmean(ld_wet)),
        "z_100m_actual_m": float(z_c_np[k_100m]),
        "z_300m_actual_m": float(z_c_np[k_300m]),
        "wet_cells": int(wet0.sum()),
        "device": str(dev),
        "Conventions": "CF-1.11 UGRID-1.0",
    }

    print(
        f"Starting AOBA-ORM ({dev}) exp={args.exp} grid_mode={cfg.ocean_grid_mode}: "
        f"{cfg.planar_nx}x{cfg.planar_ny}={mesh.n_cells} hex (wet={int(wet0.sum())}, dx={dx_m*1e-3:.2f} km, "
        f"W={cfg.planar_nx*dx_m*1e-3:.1f} km, H={cfg.planar_ocean_depth_m:.0f} m, nz_o={cfg.ocean_nz}), "
        f"lat0={cfg.planar_lat_deg:.1f}°N, beta={meta['planar_beta_s1m1']:.3e}, "
        f"<L_d>={meta['ld_km_mean']:.1f} km, <R_GM>={meta['gm_scale_mean']:.3f}, "
        f"dt={dt:.0f}s, years={args.years:.1f} ({n_steps} steps, out_stride={out_stride})",
        flush=True,
    )

    def _record_snapshot(step_idx: int) -> tuple[float, float, float, float, float, float, float, float]:
        t_day = float(model.sim_time_sec) / 86400.0
        eta = ogcm.eta.detach().cpu().numpy().astype(np.float64)
        sst = (ogcm.temp[0].detach().cpu().numpy().astype(np.float64)) - 273.15
        t300 = (ogcm.temp[k_300m].detach().cpu().numpy().astype(np.float64)) - 273.15
        u_c_all, v_c_all = get_ogcm_cell_winds(mesh, ogcm)
        u_c_np = u_c_all.detach().cpu().numpy().astype(np.float64)
        v_c_np = v_c_all.detach().cpu().numpy().astype(np.float64)
        u0, v0 = u_c_np[0], v_c_np[0]
        spd0 = np.hypot(u0, v0)
        u100, v100 = u_c_np[k_100m], v_c_np[k_100m]
        # Barotropic cell-center meridional velocity from h-weighted vertical mean
        h_c_np = ogcm.h_c.detach().cpu().numpy().astype(np.float64)
        v_bt = (h_c_np * v_c_np).sum(axis=0) / np.maximum(h_col_np, 1.0)
        psi_sub = _gyre_transport_sv(v_bt, h_col_np, geom["hx_km"], geom["subtrop_band"], dx_m, band_half_km)
        psi_pol = _gyre_transport_sv(v_bt, h_col_np, geom["hx_km"], geom["subpol_band"], dx_m, band_half_km)

        zeta_v = (compute_scvt_vorticity(mesh, ogcm.u_edge[0]) * wet_v_int_t).detach().cpu().numpy().astype(np.float64)
        zeta_c = zeta_v[cell_verts_12].mean(axis=1)
        ro_zf = zeta_c / f_safe

        ke_mean = float((0.5 * C.RHO_SEAWATER * (u_c_np * u_c_np + v_c_np * v_c_np) * vol_c_np).sum() / vol_tot)
        max_spd = float(spd0[wet0].max())
        ssh_span = float(eta[wet0].max() - eta[wet0].min())

        # 2dx hex-Laplacian computational-mode ratios
        eta_lap = np.abs(eta - eta[nb_c].mean(axis=1))
        spd_lap = np.abs(spd0 - spd0[nb_c].mean(axis=1))
        zv_lap = np.abs(zeta_v - zeta_v[nb_v].mean(axis=1))
        eta_2dx_wbc = float(np.sqrt(np.mean(eta_lap[wbc_c] ** 2)) / max(np.std(eta[wbc_c]), 1.0e-4)) if np.any(wbc_c) else 0.0
        spd_2dx_wbc = float(np.sqrt(np.mean(spd_lap[wbc_c] ** 2)) / max(np.sqrt(np.mean(spd0[wbc_c] ** 2)), 1.0e-4)) if np.any(wbc_c) else 0.0
        zv_2dx_wbc = float(np.sqrt(np.mean(zv_lap[wbc_v] ** 2)) / max(np.sqrt(np.mean(zeta_v[wbc_v] ** 2)), 1.0e-7)) if np.any(wbc_v) else 0.0
        eta_2dx_all = float(np.sqrt(np.mean(eta_lap[all_nb_wet] ** 2)) / max(np.std(eta[all_nb_wet]), 1.0e-4))
        spd_2dx_all = float(np.sqrt(np.mean(spd_lap[all_nb_wet] ** 2)) / max(np.sqrt(np.mean(spd0[all_nb_wet] ** 2)), 1.0e-4))

        if not (math.isfinite(ke_mean) and math.isfinite(max_spd) and math.isfinite(ssh_span)):
            raise RuntimeError(f"Non-finite AOBA-ORM state at step={step_idx}, day={t_day:.1f}")

        def _mask(a: np.ndarray) -> np.ndarray:
            return np.where(wet0, a, np.nan).astype(np.float32)

        records["time_days"].append(t_day)
        records["ssh_m"].append(_mask(eta))
        records["sst_c"].append(_mask(sst))
        records["u_sfc"].append(_mask(u0))
        records["v_sfc"].append(_mask(v0))
        records["speed_sfc"].append(_mask(spd0))
        records["rossby_zf"].append(_mask(ro_zf))
        records["u_100m"].append(_mask(u100))
        records["v_100m"].append(_mask(v100))
        records["temp_300m_c"].append(_mask(t300))
        records["ke_mean_j_m3"].append(ke_mean)
        records["max_speed_m_s"].append(max_spd)
        records["ssh_span_m"].append(ssh_span)
        records["gyre_subtrop_sv"].append(psi_sub)
        records["gyre_subpol_sv"].append(psi_pol)
        records["eta_2dx_ratio_wbc"].append(eta_2dx_wbc)
        records["spd_2dx_ratio_wbc"].append(spd_2dx_wbc)
        records["zeta_v_2dx_ratio_wbc"].append(zv_2dx_wbc)
        records["eta_2dx_ratio_all"].append(eta_2dx_all)
        records["spd_2dx_ratio_all"].append(spd_2dx_all)
        return t_day, ke_mean, max_spd, ssh_span, psi_sub, eta_2dx_wbc, spd_2dx_wbc, zv_2dx_wbc

    t0 = time.perf_counter()
    done_steps = 0
    for step in range(start_step, n_steps):
        step_aoba_model(model, compute_diagnostics=False)
        done_steps = step - start_step + 1
        is_out = (step == 0 and len(records["time_days"]) == 0) or ((step + 1) % out_stride == 0) or (step == n_steps - 1)
        if is_out:
            t_day, ke_m, vmax, dssh, p_sv, e2x, s2x, z2x = _record_snapshot(step)
            log_now = (step == 0) or (step == n_steps - 1) or (len(records["time_days"]) % 12 == 0)
            if log_now:
                synchronize_device(dev)
                wall = time.perf_counter() - t0
                eta_s = wall * (n_steps - 1 - step) / max(done_steps, 1)
                print(
                    f"[yr {t_day/365.0:4.2f}/{args.years:.1f}] wall={wall:6.1f}s eta={eta_s:6.1f}s | "
                    f"KE={ke_m:5.2f} J/m3 Umax={vmax:4.2f} m/s dSSH={dssh:4.2f} m Psi={p_sv:4.1f} Sv | "
                    f"2dx_WBC(eta={e2x:.3f}, |u|={s2x:.3f}, zv={z2x:.3f})",
                    flush=True,
                )
        if ((step + 1) % ckpt_stride == 0) and (step + 1 < n_steps) and args.max_steps == 0:
            _save_ckpt(ckpt_path, step + 1, model, records)
            _write_zarr(out_zarr, records, mesh, geom, meta)

    _write_zarr(out_zarr, records, mesh, geom, meta)
    if args.max_steps == 0:
        _save_ckpt(ckpt_path, n_steps, model, records)
        done_flag.write_text(f"COMPLETE {args.years}yr {len(records['time_days'])} frames\n", encoding="utf-8")
    print(f"COMPLETE: {len(records['time_days'])} frames in {time.perf_counter()-t0:.1f}s -> {out_zarr}", flush=True)


if __name__ == "__main__":
    main()
