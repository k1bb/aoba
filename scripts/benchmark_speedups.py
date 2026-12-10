#!/usr/bin/env python3
"""Wall-clock & sub-component benchmark for AOBA Glevel 6/7..8/9 speedups (MPS / CUDA / CPU).

Supports benchmarking either an explicit production TOML configuration (e.g. `glevel6_10yr`)
in steady-state `ACTIVE` OSSP mode (`tf=1.6%`, matching multi-year climate runs) or custom CLI flags.

Usage (run in native terminal outside sandbox so Metal MPS / NVIDIA CUDA attaches directly):
    PYTHONPATH=src /Users/andrew/miniforge/envs/myenv/bin/python scripts/benchmark_speedups.py --config /Users/andrew/aoba_outputs/glevel6_10yr/run_config_resolved.toml
    PYTHONPATH=src /Users/andrew/miniforge/envs/myenv/bin/python scripts/benchmark_speedups.py --glevel 6 --ocean-glevel 7 --steps 20
"""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
import sys
import time
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.kernels import get_active_gpu_backend


def _sync_device(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _select_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_aoba_cfg_from_toml(toml_path: Path, use_earth2014_override: bool | None = None) -> AOBAConfig:
    raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    if "grid" in raw or "forcing" in raw or "output" in raw:
        from aoba.params import build_configs_from_dict, load_aoba_toml

        cfg, _ = build_configs_from_dict(load_aoba_toml(toml_path), apply_modules=True)
        if use_earth2014_override is not None:
            cfg = replace(cfg, use_earth2014=bool(use_earth2014_override))
        return cfg
    model_sec = dict(raw.get("model", raw))
    valid_names = {f.name for f in fields(AOBAConfig) if not f.name.startswith("_")}
    kw = {k: v for k, v in model_sec.items() if k in valid_names}
    if use_earth2014_override is not None:
        kw["use_earth2014"] = bool(use_earth2014_override)
    return AOBAConfig(**kw)


def _preset_steady_state_ossp(model) -> None:
    """Place CRM, Radiation, and Lightning OSSP controllers into steady-state ACTIVE mode (`tf=1.6%`).

    Avoids benchmarking the transient 100%-teacher warmup phase when measuring multi-year production throughput.
    """
    if getattr(model, "crm_distill", None) is not None:
        cd = model.crm_distill
        cd.steps_seen = max(int(cd.steps_seen), int(cd.warmup_steps) + 500)
        cd.grad_updates = max(int(cd.grad_updates), 2000)
        cd.ema_val_rmse_thm = min(float(cd.ema_val_rmse_thm), 0.13)
        cd.ema_val_rmse_qn = min(float(cd.ema_val_rmse_qn), 0.08)
    if getattr(model, "rad_distill", None) is not None:
        rd = model.rad_distill
        rd.steps_seen = max(int(rd.steps_seen), int(rd.warmup_steps) + 500)
        rd.grad_updates = max(int(rd.grad_updates), 3000)
        rd.ema_val_rmse_olr = min(float(rd.ema_val_rmse_olr), 3.1)
        rd.ema_val_rmse_asr = min(float(rd.ema_val_rmse_asr), 4.8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AOBA coupled & sub-component step throughput.")
    parser.add_argument("--config", type=str, default="", help="Optional path to run_config.toml / run_config_resolved.toml")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | mps | cuda | cpu")
    parser.add_argument("--glevel", type=int, default=6, help="Atmosphere SCVT glevel (default: 6)")
    parser.add_argument("--ocean-glevel", type=int, default=7, help="Ocean SCVT glevel (default: 7)")
    parser.add_argument("--nz", type=int, default=64, help="Atmosphere vertical levels (default: 64)")
    parser.add_argument("--ocean-nz", type=int, default=64, help="Ocean vertical levels (default: 64)")
    parser.add_argument("--dt", type=float, default=720.0, help="Host coupling timestep [s] (default: 720.0)")
    parser.add_argument("--crm-nx", type=int, default=32, help="Embedded CRM columns per host cell (default: 32)")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup coupled steps (default: 5; covers 1 rad_stride + 1 ocean_stride)")
    parser.add_argument("--steps", type=int, default=20, help="Timed coupled steps (default: 20; exact LCM of rad_stride=5 & ocean_stride=4)")
    parser.add_argument("--no-steady-ossp", action="store_true", help="Benchmark initial 100%%-teacher warmup instead of steady-state ACTIVE OSSP")
    parser.add_argument("--no-earth2014", action="store_true", help="Use idealized bathymetry/topography if Earth2014 is absent")
    args = parser.parse_args()

    dev = _select_default_device() if args.device == "auto" else torch.device(args.device)
    t_init0 = time.perf_counter()
    if args.config:
        cfg_path = Path(args.config).expanduser().resolve()
        cfg = _load_aoba_cfg_from_toml(cfg_path, use_earth2014_override=(False if args.no_earth2014 else None))
        src_desc = f"TOML={cfg_path}"
    else:
        cfg = AOBAConfig(
            glevel=args.glevel,
            nz=args.nz,
            z_top=90000.0,
            dt_host=args.dt,
            atmos_grid_mode="ac",
            crm_nx=args.crm_nx,
            crm_ny=1,
            crm_sfc_tiles=min(8, max(1, args.crm_nx)),
            ocean_mode="ogcm_3d",
            ocean_glevel=args.ocean_glevel,
            ocean_grid_mode="bc",
            ocean_nz=args.ocean_nz,
            ocean_stride=4,
            ocean_bgc_stride=2,
            enable_ocean_bgc=True,
            enable_ocean_o2_omz=True,
            enable_seaice_evp_itd=True,
            use_earth2014=not args.no_earth2014,
        )
        src_desc = "CLI defaults"

    print(f"[AOBA Benchmark] Device={dev} (active_gpu_backend={get_active_gpu_backend(dev)}) | Source: {src_desc}")
    print(
        f"[AOBA Benchmark] Config: Atmos G{cfg.glevel} L{cfg.nz} ({cfg.atmos_grid_mode}, z_top={cfg.z_top/1000:.0f}km, "
        f"crm={cfg.crm_nx}x{cfg.crm_ny}, tiles={cfg.crm_sfc_tiles}, rad={cfg.rad_scheme}/{cfg.rad_stride}) + "
        f"Ocean {cfg.ocean_mode} G{cfg.ocean_glevel or cfg.glevel} L{cfg.ocean_nz} ({cfg.ocean_grid_mode}, "
        f"stride={cfg.ocean_stride}, bgc_stride={cfg.ocean_bgc_stride}), dt={cfg.dt_host:.0f}s"
    )

    model = init_aoba_model(cfg, device=dev)
    if not args.no_steady_ossp:
        _preset_steady_state_ossp(model)
    _sync_device(dev)
    t_init = time.perf_counter() - t_init0

    c0_a, c1_a = model.mesh.cells_on_edge[:, 0], model.mesh.cells_on_edge[:, 1]
    jmp_a = (c1_a - c0_a).abs().to(torch.float64)
    ocn_mesh = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
    c0_o, c1_o = ocn_mesh.cells_on_edge[:, 0], ocn_mesh.cells_on_edge[:, 1]
    jmp_o = (c1_o - c0_o).abs().to(torch.float64)
    print(
        f"[AOBA Benchmark] Init finished in {t_init:.2f}s | "
        f"Atmos Hilbert median|c1-c0|={jmp_a.median().item():.1f} (mean={jmp_a.mean().item():.1f}) | "
        f"Ocean Hilbert median|c1-c0|={jmp_o.median().item():.1f} (mean={jmp_o.mean().item():.1f})"
    )

    print(f"[AOBA Benchmark] Running {args.warmup} warmup steps (steady_ossp={not args.no_steady_ossp})...")
    for _ in range(args.warmup):
        step_aoba_model(model, compute_diagnostics=False, sync_host_surface=False)
        if not args.no_steady_ossp and getattr(model, "lightning_distill", None) is not None:
            ld = model.lightning_distill
            ld.steps_seen = max(int(ld.steps_seen), 500)
            ld.grad_updates = max(int(ld.grad_updates), 500)
            ld.ema_val_corr = max(float(ld.ema_val_corr), 0.72)
    _sync_device(dev)

    crm_tf = getattr(model.crm_distill, "teacher_frac_last", 1.0) if model.crm_distill is not None else 1.0
    rad_tf = getattr(model.rad_distill, "teacher_frac_last", 1.0) if model.rad_distill is not None else 1.0
    print(
        f"[AOBA Benchmark] Running {args.steps} timed steps "
        f"(CRM tf={100.0 * crm_tf:.1f}%, Rad tf={100.0 * rad_tf:.1f}%, compute_diagnostics=False as in run_aoba.py)..."
    )

    step_times: list[float] = []
    t_all0 = time.perf_counter()
    for s in range(args.steps):
        t0 = time.perf_counter()
        is_last = (s + 1 == args.steps)
        step_aoba_model(model, compute_diagnostics=is_last, sync_host_surface=is_last)
        _sync_device(dev)
        dt_wall = time.perf_counter() - t0
        step_times.append(dt_wall)
        tags = []
        if (model.step_count - 1) % max(int(cfg.rad_stride), 1) == 0:
            tags.append("rad")
        if int(model.ocn_flux_accum.get("count", 0)) == 0 and int(cfg.ocean_stride) > 1:
            tags.append("ocn")
        tag_s = f" [{'+'.join(tags)}]" if tags else ""
        print(f"  step {s + 1:02d}/{args.steps:02d}: {dt_wall:.3f} s{tag_s}")
    t_total = time.perf_counter() - t_all0

    mean_step = t_total / max(len(step_times), 1)
    steps_per_day = 86400.0 / float(cfg.dt_host)
    sec_per_sim_day = mean_step * steps_per_day
    hr_per_sim_yr = (sec_per_sim_day * 365.0) / 3600.0
    sypd = 86400.0 / max(sec_per_sim_day * 365.0, 1.0e-9)

    assert torch.isfinite(model.atmos.theta_m).all(), "Non-finite atmos.theta_m detected!"
    if model.ogcm is not None:
        assert torch.isfinite(model.ogcm.temp).all(), "Non-finite ogcm.temp detected!"

    print("\n=== AOBA Steady-State Speedup Benchmark Summary ===")
    print(f"  Mean wall time / step    : {mean_step:.3f} s  (min={min(step_times):.3f}s, max={max(step_times):.3f}s)")
    print(f"  Wall time / sim day      : {sec_per_sim_day:.2f} s/day  (pre-speedup glevel6_10yr steady mean: ~183.0 s/day)")
    print(f"  Wall time / sim year     : {hr_per_sim_yr:.2f} hr/yr  ({sypd:.2f} SYPD)")


if __name__ == "__main__":
    main()
