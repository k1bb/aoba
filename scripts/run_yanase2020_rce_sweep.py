#!/usr/bin/env python3
"""Run Yanase et al. (2020) 50-day 3D RCE convective self-aggregation sweep for AOBA's CRM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch

from aoba.crm import (
    CRMState,
    _get_crm_lid_vgrid,
    build_discrete_hydrostatic_rcemip_crm,
    step_coupled_crm_rce,
)
from aoba.surface import SURF_OCEAN, init_surface_state
from aoba.vertical_grid import build_vertical_grid


@dataclass(frozen=True)
class RCECase:
    """Single `(H, L)` experiment specification matching Yanase et al. (2020, Fig. 2)."""

    name: str
    h_m: int
    l_km: int
    n_xy: int

    @property
    def est_cost(self) -> float:
        return float(self.n_xy * self.n_xy) * (4000.0 / float(self.h_m))


def build_yanase2020_cases() -> list[RCECase]:
    """Return the 37-case `(H, L)` matrix (Yanase et al. 2020 + SP small domains)."""
    specs: list[tuple[int, list[int]]] = [
        (4000, [32, 64, 96, 144, 192, 384]),
        (3000, [96, 144, 192, 288]),
        (2000, [32, 64, 96, 192, 240, 288, 384, 960]),
        (1875, [270, 360, 540]),
        (1750, [252, 336, 378, 504, 672]),
        (1500, [216, 288, 384, 480, 576]),
        (1000, [96, 192, 384, 560]),
        (500, [96, 192]),
    ]
    cases: list[RCECase] = []
    for h_m, l_list in specs:
        for l_km in l_list:
            n_xy = (l_km * 1000) // h_m
            if n_xy * h_m != l_km * 1000:
                raise ValueError(f"Non-integer grid count for H={h_m}, L={l_km} km")
            cases.append(RCECase(name=f"H{h_m}L{l_km}", h_m=h_m, l_km=l_km, n_xy=n_xy))
    cases.sort(key=lambda c: (-c.est_cost, c.h_m, -c.l_km))
    return cases


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _compute_pw_diagnostics(
    crm: CRMState,
    dz_4d: torch.Tensor,
    olr: torch.Tensor | None,
    asr: torch.Tensor | None,
    precip: torch.Tensor | None,
    lhf: torch.Tensor | None,
    shf: torch.Tensor | None,
) -> tuple[torch.Tensor, list[float]]:
    """Compute column precipitable water `[N, N]` and 14 scalar summary diagnostics on device."""
    pw_2d = (crm.rho_d[:, 0] * crm.q_v[:, 0] * dz_4d).sum(dim=0)
    pw_flat = pw_2d.reshape(-1)
    n_tot = int(pw_flat.numel())
    pw_sorted = torch.sort(pw_flat).values
    p25 = pw_sorted[max(0, min(n_tot - 1, (n_tot - 1) // 4))]
    p75 = pw_sorted[max(0, min(n_tot - 1, (3 * (n_tot - 1)) // 4))]
    nan_t = torch.tensor(float("nan"), device=pw_2d.device, dtype=pw_2d.dtype)
    vec = torch.stack([
        (pw_flat < 30.0).float().mean(),
        (pw_flat < 25.0).float().mean(),
        (pw_flat < 35.0).float().mean(),
        pw_flat.mean(),
        pw_flat.std(unbiased=False),
        p75 - p25,
        pw_sorted[0],
        pw_sorted[-1],
        olr[0] if olr is not None else nan_t,
        asr[0] if asr is not None else nan_t,
        (precip[0] * 86400.0) if precip is not None else nan_t,
        lhf[0] if lhf is not None else nan_t,
        shf[0] if shf is not None else nan_t,
        crm.w.abs().max(),
    ])
    return pw_2d, [float(v) for v in vec.detach().cpu().tolist()]


def _serialize_crm(crm: CRMState) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (
        "rho_d", "u", "v", "w", "theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "qke",
        "n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g",
    ):
        val = getattr(crm, k)
        out[k] = val.detach().cpu() if isinstance(val, torch.Tensor) else None
    return out


def _restore_crm(crm: CRMState, saved: dict[str, Any], dev: torch.device) -> None:
    for k, val in saved.items():
        if val is not None:
            setattr(crm, k, val.to(device=dev, dtype=torch.float32))


def run_single_case(
    case: RCECase,
    work_dir: Path,
    *,
    days: float,
    dt: float,
    rad_stride: int,
    sst_k: float,
    co2_ppmv: float,
    device: str,
    max_wall_sec: float | None,
    worker_t0: float,
) -> int:
    """Run or resume one 50-day 3D RCE case to completion or soft walltime checkpoint."""
    res_dir = work_dir / "results"
    ckpt_dir = work_dir / "checkpoints"
    snap_dir = work_dir / "snapshots"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    res_path = res_dir / f"{case.name}.json"
    ckpt_path = ckpt_dir / f"{case.name}.pt"
    snap_path = snap_dir / f"{case.name}_pw_day50.npy"
    if res_path.exists():
        try:
            prev = json.loads(res_path.read_text(encoding="utf-8"))
            if prev.get("completed", False):
                print(f"[SKIP] {case.name} already completed.", flush=True)
                return 0
        except Exception:
            pass

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    vg_full = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, device=dev)
    kl = int(torch.nonzero(vg_full.zeta_w.cpu() >= 28000.0, as_tuple=False)[0].item())
    vgrid = _get_crm_lid_vgrid(vg_full, kl)

    crm = build_discrete_hydrostatic_rcemip_crm(
        vgrid,
        n_col=1,
        ny=case.n_xy,
        nx=case.n_xy,
        dx=float(case.h_m),
        dy=float(case.h_m),
        t_sfc=sst_k,
        p_sfc=101480.0,
        f_coriolis=0.0,
        pert_amplitude_k=0.10,
        seed=42,
        microphysics_scheme="six_class_2m",
    )
    m_sub = case.n_xy * case.n_xy
    sfc = init_surface_state(
        torch.full((m_sub,), SURF_OCEAN, device=dev, dtype=torch.int64),
        t_init=sst_k,
    )
    mu0 = torch.tensor([0.7426], device=dev, dtype=torch.float32)
    dz_3d = vgrid.dzeta_c.view(vgrid.nz, 1, 1)

    n_steps = max(int(round(days * 86400.0 / dt)), 1)
    diag_stride = max(int(round(10800.0 / dt)), 1)  # every 3 hours (90 steps at dt=120s)
    ckpt_stride = max(int(round(5.0 * 86400.0 / dt)), 1)  # every 5 simulated days
    lock_file = work_dir / "claims" / f"{case.name}.lock"

    keys = (
        "t_day", "pw_lt_30", "pw_lt_25", "pw_lt_35", "pw_mean", "pw_std", "pw_iqr",
        "pw_min", "pw_max", "olr", "asr", "precip_mm_day", "lhf", "shf", "max_w",
    )
    series: dict[str, list[float]] = {k: [] for k in keys}
    rad_cache: dict[str, torch.Tensor] = {}
    start_step = 0
    prior_wall_s = 0.0

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        _restore_crm(crm, ck["crm"], dev)
        sfc.u_star_ocean = ck["u_star_ocean"].to(device=dev, dtype=torch.float32)
        for rk, rv in ck.get("rad_cache", {}).items():
            if isinstance(rv, torch.Tensor):
                rad_cache[rk] = rv.to(device=dev)
        series = ck["series"]
        start_step = int(ck["next_step"])
        prior_wall_s = float(ck.get("wall_s", 0.0))
        print(
            f"[RESUME] {case.name} ({case.n_xy}x{case.n_xy}, H={case.h_m}m, L={case.l_km}km) "
            f"from step {start_step}/{n_steps} (day {start_step * dt / 86400.0:.2f})",
            flush=True,
        )
    else:
        pw_2d, vals = _compute_pw_diagnostics(crm, dz_3d, None, None, None, None, None)
        series["t_day"].append(0.0)
        for idx_k, k in enumerate(keys[1:]):
            val = vals[idx_k]
            series[k].append(None if np.isnan(val) else round(val, 6))  # type: ignore[arg-type]
        print(
            f"[START] {case.name} ({case.n_xy}x{case.n_xy}, H={case.h_m}m, L={case.l_km}km, "
            f"nz={vgrid.nz}, dt={dt}s, rad_stride={rad_stride})",
            flush=True,
        )

    def _build_result_payload(completed: bool, cur_step: int, wall_tot: float) -> dict[str, Any]:
        cur_day = cur_step * dt / 86400.0
        tail_idx = [i for i, td in enumerate(series["t_day"]) if td >= 45.0]
        if completed and not tail_idx:
            tail_idx = [len(series["t_day"]) - 1]
        d45_pw_lt_30 = float(np.mean([series["pw_lt_30"][i] for i in tail_idx])) if tail_idx else None
        d45_pw_lt_25 = float(np.mean([series["pw_lt_25"][i] for i in tail_idx])) if tail_idx else None
        d45_pw_mean = float(np.mean([series["pw_mean"][i] for i in tail_idx])) if tail_idx else None
        d45_pw_std = float(np.mean([series["pw_std"][i] for i in tail_idx])) if tail_idx else None
        d45_pw_iqr = float(np.mean([series["pw_iqr"][i] for i in tail_idx])) if tail_idx else None
        peak_gb = (
            round(torch.cuda.max_memory_allocated(dev) / 1e9, 3) if dev.type == "cuda" else 0.0
        )
        return {
            "name": case.name,
            "h_m": case.h_m,
            "l_km": case.l_km,
            "n_xy": case.n_xy,
            "nz": vgrid.nz,
            "dt_s": dt,
            "rad_stride": rad_stride,
            "sst_k": sst_k,
            "co2_ppmv": co2_ppmv,
            "completed": completed,
            "current_step": cur_step,
            "total_steps": n_steps,
            "current_day": round(cur_day, 4),
            "wall_s": round(wall_tot, 2),
            "peak_gb": peak_gb,
            "day45_50_pw_lt_30": d45_pw_lt_30,
            "day45_50_pw_lt_25": d45_pw_lt_25,
            "day45_50_pw_mean": d45_pw_mean,
            "day45_50_pw_std": d45_pw_std,
            "day45_50_pw_iqr": d45_pw_iqr,
            "aggregated": (
                bool(d45_pw_lt_30 >= 0.04 and d45_pw_std is not None and d45_pw_std >= 4.0)
                if (completed and d45_pw_lt_30 is not None)
                else None
            ),
            "series": series,
        }

    case_t0 = time.perf_counter()
    for step_idx in range(start_step, n_steps):
        diag = step_coupled_crm_rce(
            crm=crm,
            sfc=sfc,
            vgrid=vgrid,
            dt_crm=dt,
            step_idx=step_idx,
            cos_zenith=mu0,
            solar_constant=551.58,
            co2_ppmv=co2_ppmv,
            n_dyn_substeps=1,
            rad_stride=rad_stride,
            cached_rad_cache=rad_cache,
            rad_scheme="rrtmgp",
            microphysics_scheme="six_class_2m",
            fixed_sst_k=sst_k,
            compute_max_w=False,
        )

        is_diag = ((step_idx + 1) % diag_stride == 0) or (step_idx == n_steps - 1)
        if is_diag:
            pw_2d, vals = _compute_pw_diagnostics(
                crm, dz_3d, diag.olr, diag.asr, diag.precip_tot, diag.lhf, diag.shf
            )
            if not all(np.isfinite(vals)):
                raise RuntimeError(f"Non-finite state in {case.name} at step {step_idx + 1}: {vals}")
            t_day = (step_idx + 1) * dt / 86400.0
            series["t_day"].append(round(t_day, 6))
            for idx_k, k in enumerate(keys[1:]):
                series[k].append(round(vals[idx_k], 6))
            if (step_idx + 1) % (diag_stride * 8) == 0 or step_idx == n_steps - 1:
                elapsed_now = prior_wall_s + (time.perf_counter() - case_t0)
                steps_done = (step_idx + 1) - start_step
                ms_step = ((time.perf_counter() - case_t0) * 1000.0) / max(steps_done, 1)
                print(
                    f"[{case.name}] day={t_day:5.2f} | PW_lt_30={vals[0]:.4f} | "
                    f"PW={vals[3]:.2f}+-{vals[5]:.2f} | OLR={vals[8]:.1f} | "
                    f"P={vals[10]:.2f} mm/d | max|w|={vals[13]:.2f} m/s | {ms_step:.2f} ms/step",
                    flush=True,
                )
                try:
                    if lock_file.exists():
                        os.utime(lock_file, None)
                except OSError:
                    pass

        near_wall = (
            max_wall_sec is not None
            and ((time.perf_counter() - worker_t0) >= max_wall_sec)
            and (step_idx + 1 < n_steps)
        )
        is_ckpt = ((step_idx + 1) % ckpt_stride == 0) and (step_idx + 1 < n_steps)
        if is_ckpt or near_wall:
            wall_tot = prior_wall_s + (time.perf_counter() - case_t0)
            rc_save = {
                rk: rv.detach().cpu()
                for rk, rv in rad_cache.items()
                if isinstance(rv, torch.Tensor) and rk != "_is_ocn_sub"
            }
            _atomic_torch_save(
                ckpt_path,
                {
                    "next_step": step_idx + 1,
                    "wall_s": wall_tot,
                    "crm": _serialize_crm(crm),
                    "u_star_ocean": sfc.u_star_ocean.detach().cpu(),
                    "rad_cache": rc_save,
                    "series": series,
                },
            )
            _atomic_write_json(res_path, _build_result_payload(False, step_idx + 1, wall_tot))
            try:
                if lock_file.exists():
                    os.utime(lock_file, None)
            except OSError:
                pass
            if near_wall:
                print(f"[WALLSTOP] {case.name} checkpointed cleanly at step {step_idx + 1}/{n_steps}.", flush=True)
                return 42

    pw_2d, _ = _compute_pw_diagnostics(crm, dz_3d, None, None, None, None, None)
    np.save(snap_path, pw_2d.detach().cpu().numpy().astype(np.float32))
    wall_tot = prior_wall_s + (time.perf_counter() - case_t0)
    payload = _build_result_payload(True, n_steps, wall_tot)
    _atomic_write_json(res_path, payload)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(
        f"[DONE] {case.name} | day45_50 PW_lt_30={payload['day45_50_pw_lt_30']:.4f} | "
        f"std={payload['day45_50_pw_std']:.2f} | agg={payload['aggregated']} | wall={wall_tot:.1f}s",
        flush=True,
    )
    return 0


def _try_claim_case(lock_path: Path, worker_tag: str, stale_sec: float = 64800.0) -> bool:
    if lock_path.exists():
        try:
            age = time.time() - lock_path.stat().st_mtime
            if age > stale_sec:
                lock_path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, f"{worker_tag} pid={os.getpid()} ts={time.time():.0f}\n".encode("utf-8"))
    finally:
        os.close(fd)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Yanase et al. (2020) 3D RCE sweep runner")
    parser.add_argument("--work-dir", type=str, required=True, help="Shared sweep output directory")
    parser.add_argument("--tier", choices=["all", "large", "small_med"], default="all")
    parser.add_argument("--case", type=str, default="", help="Run a single case in-process")
    parser.add_argument("--days", type=float, default=50.0)
    parser.add_argument("--dt", type=float, default=120.0)
    parser.add_argument("--rad-stride", type=int, default=5)
    parser.add_argument("--sst", type=float, default=300.0)
    parser.add_argument("--co2-ppmv", type=float, default=348.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-wall-sec", type=float, default=0.0, help="Soft walltime budget [s] (0=unlimited)")
    parser.add_argument("--worker-id", type=str, default="w0")
    args = parser.parse_args()

    work_dir = Path(args.work_dir).expanduser().resolve()
    cases = build_yanase2020_cases()
    case_map = {c.name: c for c in cases}

    worker_t0 = time.perf_counter()
    max_wall = float(args.max_wall_sec) if args.max_wall_sec > 0.0 else None

    if args.case:
        c = case_map[args.case]
        rc = run_single_case(
            c, work_dir, days=args.days, dt=args.dt, rad_stride=args.rad_stride,
            sst_k=args.sst, co2_ppmv=args.co2_ppmv, device=args.device,
            max_wall_sec=max_wall, worker_t0=worker_t0,
        )
        sys.exit(rc)

    if args.tier == "small_med":
        pool = [c for c in cases if c.n_xy <= 192]
    elif args.tier == "large":
        pool = [c for c in cases if c.n_xy > 192]
    else:
        pool = list(cases)

    claims_dir = work_dir / "claims"
    res_dir = work_dir / "results"
    claims_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # First prefer already-started checkpoints so partially completed large runs resume immediately
    while True:
        rem_wall = (max_wall - (time.perf_counter() - worker_t0)) if max_wall is not None else None
        if rem_wall is not None and rem_wall < 300.0:
            print(f"[WORKER {args.worker_id}] Remaining walltime {rem_wall:.0f}s < 300s; exiting cleanly.", flush=True)
            break

        ckpt_dir = work_dir / "checkpoints"
        ordered = sorted(
            pool,
            key=lambda c: (0 if (ckpt_dir / f"{c.name}.pt").exists() else 1, -c.est_cost),
        )
        claimed_case: RCECase | None = None
        lock_path: Path | None = None
        for c in ordered:
            res_p = res_dir / f"{c.name}.json"
            if res_p.exists():
                try:
                    if json.loads(res_p.read_text(encoding="utf-8")).get("completed", False):
                        continue
                except Exception:
                    pass
            lp = claims_dir / f"{c.name}.lock"
            if _try_claim_case(lp, args.worker_id):
                claimed_case = c
                lock_path = lp
                break

        if claimed_case is None:
            print(f"[WORKER {args.worker_id}] No unclaimed pending cases in tier={args.tier}; done.", flush=True)
            break

        sub_wall = max(rem_wall - 60.0, 60.0) if rem_wall is not None else 0.0
        try:
            cmd = [
                sys.executable,
                __file__,
                "--work-dir", str(work_dir),
                "--case", claimed_case.name,
                "--days", str(args.days),
                "--dt", str(args.dt),
                "--rad-stride", str(args.rad_stride),
                "--sst", str(args.sst),
                "--co2-ppmv", str(args.co2_ppmv),
                "--device", args.device,
                "--max-wall-sec", str(sub_wall),
                "--worker-id", args.worker_id,
            ]
            proc = subprocess.run(cmd)
            if proc.returncode == 42:
                print(f"[WORKER {args.worker_id}] Stopping after clean walltime checkpoint.", flush=True)
                break
            if proc.returncode != 0:
                print(f"[WORKER {args.worker_id}] Case {claimed_case.name} exited with {proc.returncode}.", flush=True)
        finally:
            if lock_path is not None:
                lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
