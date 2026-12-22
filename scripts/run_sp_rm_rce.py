#!/usr/bin/env python3
"""Run a planar hexagonal Voronoi AOBA-ARM experiment with pinned 3D CRM landmarks."""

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

from aoba import (
    build_configs_from_dict,
    init_aoba_model,
    load_aoba_toml,
    step_aoba_model,
)
import aoba.constants as C
from aoba.io_zarr import save_zarr
from aoba.runtime import get_device, get_output_dir
from aoba.scvt_ac_grid import get_atmos_cell_winds
from aoba.scvt_dynamics import compute_scvt_vorticity


def _select_pinned_landmarks(mesh, nx: int, ny: int) -> list[int]:
    """Select pinned 3D CRM landmark cells across the periodic hexagon.

    Uses center + 6 symmetric ring cells for compact grids (`nx * ny < 4096`) and a
    torus-covering `4 x 4` uniform lattice starting at center for larger grids (`nx, ny >= 64`).
    """
    ic, jc = nx // 2, ny // 2
    if nx >= 64 and ny >= 64:
        sx, sy = nx // 4, ny // 4
        offsets = [(0, 0)] + [(a * sx, b * sy) for a in range(4) for b in range(4) if (a, b) != (0, 0)]
    else:
        r_off = max(2, min(nx, ny) // 4)
        offsets = [(0, 0), (r_off, 0), (0, r_off), (-r_off, r_off), (-r_off, 0), (0, -r_off), (r_off, -r_off)]
    ids: list[int] = []
    for di, dj in offsets:
        cid = ((jc + dj) % ny) * nx + ((ic + di) % nx)
        if cid not in ids:
            ids.append(cid)
    return ids


def _extract_pinned_crm_fields(
    model,
    pinned_ids: list[int],
    dz4: torch.Tensor,
    k_500: int,
    ny_c: int,
    nx_c: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract genuine unbroken 24x24 3D CRM snapshots for all pinned landmark hexagons."""
    pool = getattr(model, "sparse_crm_pool", None)
    if pool is None:
        if getattr(model, "crm", None) is None:
            idx_t = torch.tensor(pinned_ids, dtype=torch.int64, device=model.atmos.rho_d.device)
            dz2 = dz4.view(dz4.shape[0], 1)
            pw = (model.atmos.rho_d[:, idx_t] * model.atmos.q_v[:, idx_t] * dz2).sum(dim=0).view(len(pinned_ids), 1, 1)
            cwp = (model.atmos.rho_d[:, idx_t] * (model.atmos.q_c[:, idx_t] + model.atmos.q_i[:, idx_t]) * dz2).sum(dim=0).view(len(pinned_ids), 1, 1)
            w5 = model.atmos.w[k_500, idx_t].view(len(pinned_ids), 1, 1)
            h_r = model.rad_cache.get("rain")
            h_s = model.rad_cache.get("snow")
            if isinstance(h_r, torch.Tensor) and isinstance(h_s, torch.Tensor):
                pr = ((h_r[idx_t] + h_s[idx_t]) * 3600.0).view(len(pinned_ids), 1, 1)
            else:
                pr = torch.zeros_like(w5)
            max_w = float(model.atmos.w.abs().max().item())
            return (
                pw.detach().cpu().numpy().astype(np.float32),
                cwp.detach().cpu().numpy().astype(np.float32),
                w5.detach().cpu().numpy().astype(np.float32),
                pr.detach().cpu().numpy().astype(np.float32),
                max_w,
            )
        crm = model.crm
        idx_t = torch.tensor(pinned_ids, dtype=torch.int64, device=crm.rho_d.device)
        rho = crm.rho_d[:, idx_t]
        qv = crm.q_v[:, idx_t]
        qci = crm.q_c[:, idx_t] + crm.q_i[:, idx_t]
        w5 = crm.w[k_500, idx_t]
        rain_sub = model.rad_cache.get("rain_sub")
        snow_sub = model.rad_cache.get("snow_sub")
        if (
            isinstance(rain_sub, torch.Tensor)
            and isinstance(snow_sub, torch.Tensor)
            and rain_sub.numel() == model.mesh.n_cells * ny_c * nx_c
        ):
            pr = (rain_sub.reshape(model.mesh.n_cells, ny_c, nx_c)[idx_t] + snow_sub.reshape(model.mesh.n_cells, ny_c, nx_c)[idx_t]) * 3600.0
        else:
            h_r = model.rad_cache.get("rain")
            h_s = model.rad_cache.get("snow")
            if isinstance(h_r, torch.Tensor) and isinstance(h_s, torch.Tensor):
                pr = ((h_r[idx_t] + h_s[idx_t]) * 3600.0).view(len(pinned_ids), 1, 1).expand_as(w5)
            else:
                pr = torch.zeros_like(w5)
        pw = (rho * qv * dz4).sum(dim=0)
        cwp = (rho * qci * dz4).sum(dim=0)
        max_w = float(crm.w.abs().max().item())
        return (
            pw.detach().cpu().numpy().astype(np.float32),
            cwp.detach().cpu().numpy().astype(np.float32),
            w5.detach().cpu().numpy().astype(np.float32),
            pr.detach().cpu().numpy().astype(np.float32),
            max_w,
        )

    slot_ids = pool.slot_cell_ids.detach().cpu().tolist()
    slot_map = {int(cid): s for s, cid in enumerate(slot_ids) if int(cid) >= 0}
    slots = [slot_map[cid] for cid in pinned_ids if cid in slot_map]
    if len(slots) != len(pinned_ids):
        missing = [cid for cid in pinned_ids if cid not in slot_map]
        raise RuntimeError(f"Pinned landmark cells missing from sparse_crm_pool: {missing} (slots={slot_ids})")
    s_t = torch.tensor(slots, dtype=torch.int64, device=pool.crm.rho_d.device)
    rho = pool.crm.rho_d[:, s_t]
    qv = pool.crm.q_v[:, s_t]
    qci = pool.crm.q_c[:, s_t] + pool.crm.q_i[:, s_t]
    w5 = pool.crm.w[k_500, s_t]
    pw = (rho * qv * dz4).sum(dim=0)
    cwp = (rho * qci * dz4).sum(dim=0)
    pr_pool = model.rad_cache.get("_last_pool_rain_sub")
    sn_pool = model.rad_cache.get("_last_pool_snow_sub")
    if isinstance(pr_pool, torch.Tensor) and isinstance(sn_pool, torch.Tensor) and pr_pool.shape[0] > max(slots):
        pr = (pr_pool[s_t] + sn_pool[s_t]) * 3600.0
    else:
        h_r = model.rad_cache.get("rain")
        h_s = model.rad_cache.get("snow")
        if isinstance(h_r, torch.Tensor) and isinstance(h_s, torch.Tensor):
            p_t = torch.tensor(pinned_ids, dtype=torch.int64, device=h_r.device)
            pr = ((h_r[p_t] + h_s[p_t]) * 3600.0).view(len(pinned_ids), 1, 1).expand_as(w5)
        else:
            pr = torch.zeros_like(w5)
    max_w = float(pool.crm.w[:, : len(slots)].abs().max().item())
    return (
        pw.detach().cpu().numpy().astype(np.float32),
        cwp.detach().cpu().numpy().astype(np.float32),
        w5.detach().cpu().numpy().astype(np.float32),
        pr.detach().cpu().numpy().astype(np.float32),
        max_w,
    )


def _save_ckpt(ckpt_path: Path, step_done: int, model, records: dict[str, list]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    pool = getattr(model, "sparse_crm_pool", None)
    torch.save(
        {
            "step_done": int(step_done),
            "sim_time_sec": float(model.sim_time_sec),
            "step_count": int(model.step_count),
            "atmos": {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in vars(model.atmos).items()},
            "crm": (
                {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in vars(model.crm).items()}
                if getattr(model, "crm", None) is not None else None
            ),
            "pool_crm": (
                {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in vars(pool.crm).items()}
                if pool is not None else None
            ),
            "pool_slots": pool.slot_cell_ids.detach().cpu() if pool is not None else None,
            "pool_q_rad": pool.q_rad.detach().cpu() if pool is not None else None,
            "pool_q_rad_valid": bool(pool.q_rad_valid) if pool is not None else False,
            "pool_slot_age": list(pool.slot_age_cpu) if pool is not None else [],
            "pool_slot_strat": list(pool.slot_is_strat_cpu) if pool is not None else [],
            "records": records,
        },
        tmp,
    )
    os.replace(tmp, ckpt_path)


def _write_zarr(out_zarr: Path, records: dict[str, list], mesh, pinned_ids: list[int], meta: dict) -> None:
    times = np.asarray(records["time"], dtype=np.float64)
    ny_c = meta["crm_ny"]
    nx_c = meta["crm_nx"]
    dx_c_km = meta["crm_dx_m"] * 1.0e-3
    x_crm_km = (np.arange(nx_c, dtype=np.float32) + 0.5) * dx_c_km
    y_crm_km = (np.arange(ny_c, dtype=np.float32) + 0.5) * dx_c_km

    ds = xr.Dataset(
        data_vars={
            "host_pw_mm": (("time", "n_cell"), np.stack(records["host_pw_mm"], axis=0).astype(np.float32), {"units": "mm"}),
            "host_cwp_kg_m2": (("time", "n_cell"), np.stack(records["host_cwp_kg_m2"], axis=0).astype(np.float32), {"units": "kg m-2"}),
            "host_rain_mm_h": (("time", "n_cell"), np.stack(records["host_rain_mm_h"], axis=0).astype(np.float32), {"units": "mm h-1"}),
            "host_u850": (("time", "n_cell"), np.stack(records["host_u850"], axis=0).astype(np.float32), {"units": "m s-1"}),
            "host_v850": (("time", "n_cell"), np.stack(records["host_v850"], axis=0).astype(np.float32), {"units": "m s-1"}),
            "host_w500": (("time", "n_cell"), np.stack(records["host_w500"], axis=0).astype(np.float32), {"units": "m s-1"}),
            "host_olr": (("time", "n_cell"), np.stack(records["host_olr"], axis=0).astype(np.float32), {"units": "W m-2"}),
            "host_psfc_hpa": (("time", "n_cell"), np.stack(records["host_psfc_hpa"], axis=0).astype(np.float32), {"units": "hPa"}),
            "host_u_low": (("time", "n_cell"), np.stack(records["host_u_low"], axis=0).astype(np.float32), {"units": "m s-1"}),
            "host_v_low": (("time", "n_cell"), np.stack(records["host_v_low"], axis=0).astype(np.float32), {"units": "m s-1"}),
            "host_vort850": (("time", "n_cell"), np.stack(records["host_vort850"], axis=0).astype(np.float32), {"units": "1e-4 s-1"}),
            "psfc_min_hpa": (("time",), np.asarray(records["psfc_min_hpa"], dtype=np.float32), {"units": "hPa"}),
            "ws_low_max": (("time",), np.asarray(records["ws_low_max"], dtype=np.float32), {"units": "m s-1"}),
            "crm_pw_mm": (("time", "n_pin", "crm_y", "crm_x"), np.stack(records["crm_pw_mm"], axis=0).astype(np.float32), {"units": "mm"}),
            "crm_cwp_kg_m2": (("time", "n_pin", "crm_y", "crm_x"), np.stack(records["crm_cwp_kg_m2"], axis=0).astype(np.float32), {"units": "kg m-2"}),
            "crm_w500_m_s": (("time", "n_pin", "crm_y", "crm_x"), np.stack(records["crm_w500_m_s"], axis=0).astype(np.float32), {"units": "m s-1"}),
            "crm_rain_mm_h": (("time", "n_pin", "crm_y", "crm_x"), np.stack(records["crm_rain_mm_h"], axis=0).astype(np.float32), {"units": "mm h-1"}),
            "olr": (("time",), np.asarray(records["olr"], dtype=np.float32), {"units": "W m-2"}),
            "asr": (("time",), np.asarray(records["asr"], dtype=np.float32), {"units": "W m-2"}),
            "lhf": (("time",), np.asarray(records["lhf"], dtype=np.float32), {"units": "W m-2"}),
            "shf": (("time",), np.asarray(records["shf"], dtype=np.float32), {"units": "W m-2"}),
            "precip_mm_day": (("time",), np.asarray(records["precip_mm_day"], dtype=np.float32), {"units": "mm day-1"}),
            "host_pw_mean": (("time",), np.asarray(records["host_pw_mean"], dtype=np.float32), {"units": "mm"}),
            "host_pw_std": (("time",), np.asarray(records["host_pw_std"], dtype=np.float32), {"units": "mm"}),
            "host_pw_p90_p10": (("time",), np.asarray(records["host_pw_p90_p10"], dtype=np.float32), {"units": "mm"}),
            "crm_pw_std_mean": (("time",), np.asarray(records["crm_pw_std_mean"], dtype=np.float32), {"units": "mm"}),
            "max_w_crm": (("time",), np.asarray(records["max_w_crm"], dtype=np.float32), {"units": "m s-1"}),
            "hex_x_km": (("n_cell",), mesh.planar_x_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3, {"units": "km"}),
            "hex_y_km": (("n_cell",), mesh.planar_y_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3, {"units": "km"}),
            "hex_verts_km": (("n_cell", "hex_vert", "xy"), mesh.planar_hex_verts_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3, {"units": "km"}),
            "outer_hex_km": (("hex_vert", "xy"), mesh.planar_outer_hex_m.detach().cpu().numpy().astype(np.float32) * 1.0e-3, {"units": "km"}),
            "pinned_cell_ids": (("n_pin",), np.asarray(pinned_ids, dtype=np.int32)),
        },
        coords={
            "time": ("time", times, {"units": "days"}),
            "crm_y_km": ("crm_y", y_crm_km, {"units": "km"}),
            "crm_x_km": ("crm_x", x_crm_km, {"units": "km"}),
        },
        attrs=meta,
    )
    save_zarr(ds, out_zarr, overwrite=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run planar hexagonal Voronoi AOBA-ARM / AOBA-RCRM experiment.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parents[1] / "config" / "presets" / "sp_rm_rce_32x32.toml"))
    parser.add_argument("--mode", type=str, default="", help="Optional mode key (e.g. AOBA-ARM, AOBA-RCRM)")
    parser.add_argument("--exp", type=str, default="", help="Optional regional experiment key (e.g. rce_nonrot, rce_tc_20n, urban_island)")
    parser.add_argument("--days", type=float, default=100.0)
    parser.add_argument("--out-dir", type=str, default=str(get_output_dir("sp_rm_32x32_100d")))
    parser.add_argument("--zarr-name", type=str, default="sp_rm_32x32_100d.zarr")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-wall-sec", type=float, default=0.0, help="Graceful checkpoint-and-exit walltime guard (seconds; 0 disables).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    out_zarr = out_dir / args.zarr_name

    dev = torch.device(args.device) if args.device else get_device()
    if args.mode or args.exp:
        from aoba.params import compose_mode_and_experiment

        raw = compose_mode_and_experiment(args.mode or "aoba_arm", exp_key=(args.exp or None))
    else:
        raw = load_aoba_toml(Path(args.config))
    cfg, _ = build_configs_from_dict(raw, apply_modules=True)

    model = init_aoba_model(cfg, device=dev)
    mesh = model.mesh
    vgrid = model.vgrid
    pinned_ids = _select_pinned_landmarks(mesh, int(cfg.planar_nx), int(cfg.planar_ny))
    pool_init = getattr(model, "sparse_crm_pool", None)
    if pool_init is not None:
        pinned_ids = pinned_ids[: max(1, int(pool_init.n_pool))]
    if model.crm_distill is not None:
        model.crm_distill.pinned_teacher_ids = torch.tensor(pinned_ids, dtype=torch.int64, device=dev)

    dt = float(cfg.dt_host)
    steps_per_day = max(int(round(86400.0 / dt)), 1)
    n_steps = max(int(round(args.days * steps_per_day)), 1)
    out_stride = max(int(round(3600.0 / dt)), 1)
    print_stride = 2 * steps_per_day
    ckpt_stride = 10 * steps_per_day

    k_500 = int(torch.argmin((vgrid.zeta_w.detach().cpu() - 5500.0).abs()).item())
    k_850 = int(torch.argmin((vgrid.zeta_c.detach().cpu() - 1500.0).abs()).item())
    dz2 = vgrid.dzeta_c.view(vgrid.nz, 1)
    dz4 = vgrid.dzeta_c.view(vgrid.nz, 1, 1, 1)

    keys = [
        "time", "host_pw_mm", "host_cwp_kg_m2", "host_rain_mm_h", "host_u850", "host_v850", "host_w500", "host_olr",
        "host_psfc_hpa", "host_u_low", "host_v_low", "host_vort850", "psfc_min_hpa", "ws_low_max",
        "crm_pw_mm", "crm_cwp_kg_m2", "crm_w500_m_s", "crm_rain_mm_h",
        "olr", "asr", "lhf", "shf", "precip_mm_day",
        "host_pw_mean", "host_pw_std", "host_pw_p90_p10", "crm_pw_std_mean", "max_w_crm",
    ]
    cell_verts_v = mesh.verts_on_edge[mesh.edges_on_cell]  # [n_cells, 6, 2]
    cell_verts_flat = cell_verts_v.reshape(mesh.n_cells, -1)
    records: dict[str, list] = {k: [] for k in keys}
    start_step = 0

    mode_tag = "AOBA-ARM" if cfg.enable_superparam else "AOBA-RCRM"
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_step = int(ckpt["step_done"])
        model.sim_time_sec = float(ckpt["sim_time_sec"])
        model.step_count = int(ckpt["step_count"])
        for k, v in ckpt["atmos"].items():
            if isinstance(v, torch.Tensor):
                getattr(model.atmos, k).copy_(v.to(dev))
        if getattr(model, "crm", None) is not None and ckpt.get("crm") is not None:
            for k, v in ckpt["crm"].items():
                if isinstance(v, torch.Tensor):
                    getattr(model.crm, k).copy_(v.to(dev))
        if pool_init is not None and ckpt["pool_crm"] is not None:
            for k, v in ckpt["pool_crm"].items():
                if isinstance(v, torch.Tensor):
                    getattr(pool_init.crm, k).copy_(v.to(dev))
            pool_init.slot_cell_ids.copy_(ckpt["pool_slots"].to(dev))
            pool_init.q_rad.copy_(ckpt["pool_q_rad"].to(dev))
            pool_init.q_rad_valid = bool(ckpt["pool_q_rad_valid"])
            if ckpt.get("pool_slot_age"):
                pool_init.slot_age_cpu = list(ckpt["pool_slot_age"])
            if ckpt.get("pool_slot_strat"):
                pool_init.slot_is_strat_cpu = list(ckpt["pool_slot_strat"])
        records = ckpt["records"]
        print(f"Resumed {mode_tag} at step {start_step}/{n_steps} (day {start_step * dt / 86400.0:.2f})", flush=True)

    dx_km = float(mesh.planar_dx_m) * 1.0e-3
    print(
        f"Starting {mode_tag} ({dev}): {cfg.planar_nx}x{cfg.planar_ny}={mesh.n_cells} hexagons "
        f"(dx_host={dx_km:.2f} km, W={cfg.planar_nx*dx_km:.1f} km), "
        f"CRM={cfg.crm_ny}x{cfg.crm_nx} (dx={cfg.crm_dx:.0f} m), nz={cfg.nz} (z_top={cfg.z_top:.1f} m), "
        f"OSSP={cfg.enable_crm_self_distill} (stride={cfg.crm_distill_stride}, pinned={pinned_ids}), "
        f"days={args.days:.1f} ({n_steps} steps)",
        flush=True,
    )

    t0 = time.perf_counter()
    for step in range(start_step, n_steps):
        diag = step_aoba_model(model)
        is_out = (step == 0 and len(records["time"]) == 0) or ((step + 1) % out_stride == 0) or (step == n_steps - 1)
        if is_out:
            t_day = float(model.sim_time_sec) / 86400.0
            hpw = (model.atmos.rho_d * model.atmos.q_v * dz2).sum(dim=0).detach().cpu().numpy().astype(np.float32)
            hcwp = (model.atmos.rho_d * (model.atmos.q_c + model.atmos.q_i) * dz2).sum(dim=0).detach().cpu().numpy().astype(np.float32)
            hw5 = model.atmos.w[k_500].detach().cpu().numpy().astype(np.float32)
            uh_c, vh_c = get_atmos_cell_winds(mesh, model.atmos)
            u850 = uh_c[k_850].detach().cpu().numpy().astype(np.float32)
            v850 = vh_c[k_850].detach().cpu().numpy().astype(np.float32)
            u_low = uh_c[0].detach().cpu().numpy().astype(np.float32)
            v_low = vh_c[0].detach().cpu().numpy().astype(np.float32)
            ws_low_max_v = float(np.hypot(u_low, v_low).max())
            rho_0 = model.atmos.rho_d[0]
            thm_0 = model.atmos.theta_m[0]
            qv_0 = torch.clamp(model.atmos.q_v[0], min=0.0)
            p_0 = C.P_REF * torch.pow(torch.clamp((C.R_D * rho_0 * thm_0) / C.P_REF, min=1.0e-12), C.GAMMA_D)
            psfc_hpa_t = (p_0 + C.GRAVITY * rho_0 * (1.0 + qv_0) * vgrid.zeta_c[0]) * 1.0e-2
            psfc_hpa = psfc_hpa_t.detach().cpu().numpy().astype(np.float32)
            psfc_min_v = float(psfc_hpa.min())
            zeta_850_v = compute_scvt_vorticity(mesh, model.atmos.u_edge[k_850])
            vort850 = (zeta_850_v[cell_verts_flat].mean(dim=-1) * 1.0e4).detach().cpu().numpy().astype(np.float32)
            h_rain_t = model.rad_cache.get("rain")
            h_snow_t = model.rad_cache.get("snow")
            if isinstance(h_rain_t, torch.Tensor) and isinstance(h_snow_t, torch.Tensor):
                hrain = (h_rain_t + h_snow_t).detach().cpu().numpy().astype(np.float32) * 3600.0
            else:
                hrain = np.full(mesh.n_cells, float(diag.global_mean_precip_mm_day) / 24.0, dtype=np.float32)
            holr_t = model.rad_cache.get("olr")
            holr = holr_t.detach().cpu().numpy().astype(np.float32) if isinstance(holr_t, torch.Tensor) else np.full(mesh.n_cells, float(diag.global_mean_olr_wm2), dtype=np.float32)

            cpw, ccwp, cw5, crain, max_wc = _extract_pinned_crm_fields(
                model, pinned_ids, dz4, k_500, int(cfg.crm_ny), int(cfg.crm_nx)
            )
            hpw_m = float(hpw.mean())
            hpw_s = float(hpw.std())
            p10, p90 = np.percentile(hpw, [10, 90])
            olr_v = float(diag.global_mean_olr_wm2)
            asr_v = float(diag.global_mean_asr_wm2)
            pr_v = float(diag.global_mean_precip_mm_day)
            evap_c = model.rad_cache.get("evap")
            shf_c = model.rad_cache.get("shf")
            lhf_v = float(evap_c.mean().item()) * float(C.L_V0) if isinstance(evap_c, torch.Tensor) else 0.0
            shf_v = float(shf_c.mean().item()) if isinstance(shf_c, torch.Tensor) else 0.0

            if not (math.isfinite(hpw_m) and math.isfinite(olr_v) and math.isfinite(float(cpw.mean()))):
                raise RuntimeError(f"Non-finite OSSP-RM state at day={t_day:.3f}: hpw={hpw_m}, olr={olr_v}")

            records["time"].append(t_day)
            records["host_pw_mm"].append(hpw)
            records["host_cwp_kg_m2"].append(hcwp)
            records["host_rain_mm_h"].append(hrain)
            records["host_u850"].append(u850)
            records["host_v850"].append(v850)
            records["host_w500"].append(hw5)
            records["host_olr"].append(holr)
            records["host_psfc_hpa"].append(psfc_hpa)
            records["host_u_low"].append(u_low)
            records["host_v_low"].append(v_low)
            records["host_vort850"].append(vort850)
            records["psfc_min_hpa"].append(psfc_min_v)
            records["ws_low_max"].append(ws_low_max_v)
            records["crm_pw_mm"].append(cpw)
            records["crm_cwp_kg_m2"].append(ccwp)
            records["crm_w500_m_s"].append(cw5)
            records["crm_rain_mm_h"].append(crain)
            records["olr"].append(olr_v)
            records["asr"].append(asr_v)
            records["lhf"].append(lhf_v)
            records["shf"].append(shf_v)
            records["precip_mm_day"].append(pr_v)
            records["host_pw_mean"].append(hpw_m)
            records["host_pw_std"].append(hpw_s)
            records["host_pw_p90_p10"].append(float(p90 - p10))
            records["crm_pw_std_mean"].append(float(cpw.std(axis=(-2, -1)).mean()))
            records["max_w_crm"].append(max_wc)

            if (step + 1) % print_stride == 0 or step == n_steps - 1:
                el = time.perf_counter() - t0
                done_n = (step + 1) - start_step
                eta = el * (n_steps - (step + 1)) / max(done_n, 1)
                print(
                    f"[day {t_day:6.2f}/{args.days:.0f}] wall={el:6.1f}s eta={eta:6.1f}s | "
                    f"H_PW={hpw_m:5.2f} (σ={hpw_s:5.2f}, [{float(hpw.min()):4.1f}..{float(hpw.max()):4.1f}]) mm | "
                    f"C_σ={float(cpw.std(axis=(-2,-1)).mean()):4.2f} mm | "
                    f"OLR={olr_v:5.1f} ASR={asr_v:5.1f} P={pr_v:5.2f} mm/d | "
                    f"Pmin={psfc_min_v:6.1f} hPa Vmax={ws_low_max_v:4.1f} m/s | max|w|={max_wc:5.2f} m/s",
                    flush=True,
                )

        if is_out and args.max_wall_sec > 0.0 and (time.perf_counter() - t0) >= args.max_wall_sec and (step + 1) < n_steps:
            _save_ckpt(ckpt_path, step + 1, model, records)
            t_day = float(model.sim_time_sec) / 86400.0
            print(
                f"PARTIAL_WALLTIME_GUARD: step={step + 1}/{n_steps} (day={t_day:.2f}/{args.days:.1f}) "
                f"wall={time.perf_counter() - t0:.1f}s -> {ckpt_path}",
                flush=True,
            )
            return

        if (step + 1) % ckpt_stride == 0 and (step + 1) < n_steps:
            _save_ckpt(ckpt_path, step + 1, model, records)

    _save_ckpt(ckpt_path, n_steps, model, records)
    meta = {
        "experiment": out_zarr.stem,
        "domain_mode": "planar_hex",
        "planar_nx": int(cfg.planar_nx),
        "planar_ny": int(cfg.planar_ny),
        "dx_host_m": float(mesh.planar_dx_m),
        "domain_width_km": float(cfg.planar_nx) * float(mesh.planar_dx_m) * 1.0e-3,
        "crm_ny": int(cfg.crm_ny),
        "crm_nx": int(cfg.crm_nx),
        "crm_dx_m": float(cfg.crm_dx),
        "nz": int(cfg.nz),
        "z_top_m": float(cfg.z_top),
        "z_500_m": float(vgrid.zeta_w[k_500].item()),
        "dt_host_s": dt,
        "enable_ossp": bool(cfg.enable_crm_self_distill),
        "crm_distill_stride": int(cfg.crm_distill_stride),
        "fixed_sst_k": float(cfg.planar_sst_k),
        "planar_lat_deg": float(cfg.planar_lat_deg),
        "coriolis_f_s1": float(mesh.f_cell[0].item()),
        "co2_ppmv": float(cfg.co2_ppmv),
        "device": str(dev),
    }
    _write_zarr(out_zarr, records, mesh, pinned_ids, meta)
    print(f"COMPLETE: {args.days:.1f}d in {time.perf_counter()-t0:.1f}s -> {out_zarr}", flush=True)


if __name__ == "__main__":
    main()
