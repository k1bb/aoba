#!/usr/bin/env python3
"""Wall-clock & sub-component benchmark for AOBA Glevel 6/7..8/9 speedups (MPS / CUDA / CPU).

Usage (run in native terminal outside sandbox so Metal MPS / NVIDIA CUDA attaches directly):
    PYTHONPATH=src /Users/andrew/miniforge/envs/myenv/bin/python scripts/benchmark_speedups.py
    PYTHONPATH=src /Users/andrew/miniforge/envs/myenv/bin/python scripts/benchmark_speedups.py --glevel 6 --ocean-glevel 7 --steps 10
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
import sys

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AOBA coupled & sub-component step throughput.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | mps | cuda | cpu")
    parser.add_argument("--glevel", type=int, default=6, help="Atmosphere SCVT glevel (default: 6)")
    parser.add_argument("--ocean-glevel", type=int, default=7, help="Ocean SCVT glevel (default: 7)")
    parser.add_argument("--nz", type=int, default=64, help="Atmosphere vertical levels (default: 64)")
    parser.add_argument("--ocean-nz", type=int, default=64, help="Ocean vertical levels (default: 64)")
    parser.add_argument("--dt", type=float, default=720.0, help="Host coupling timestep [s] (default: 720.0)")
    parser.add_argument("--crm-nx", type=int, default=32, help="Embedded CRM columns per host cell (default: 32)")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup coupled steps (default: 3)")
    parser.add_argument("--steps", type=int, default=12, help="Timed coupled steps (default: 12; multiple of ocean_stride=4)")
    parser.add_argument("--no-earth2014", action="store_true", help="Use idealized bathymetry/topography if Earth2014 is absent")
    args = parser.parse_args()

    dev = _select_default_device() if args.device == "auto" else torch.device(args.device)
    print(f"[AOBA Benchmark] Device={dev} (active_gpu_backend={get_active_gpu_backend(dev)})")
    print(
        f"[AOBA Benchmark] Config: Atmos G{args.glevel} L{args.nz} (ac, z_top=90km, crm_nx={args.crm_nx}) + "
        f"Ocean G{args.ocean_glevel} L{args.ocean_nz} (bc, BGC+O2+EVP-ITD, stride=4), dt={args.dt:.0f}s"
    )

    t_init0 = time.perf_counter()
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
    model = init_aoba_model(cfg, device=dev)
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

    print(f"[AOBA Benchmark] Running {args.warmup} warmup steps...")
    for _ in range(args.warmup):
        step_aoba_model(model)
    _sync_device(dev)

    step_times: list[float] = []
    print(f"[AOBA Benchmark] Running {args.steps} timed steps...")
    t_all0 = time.perf_counter()
    for s in range(args.steps):
        t0 = time.perf_counter()
        step_aoba_model(model)
        _sync_device(dev)
        dt_wall = time.perf_counter() - t0
        step_times.append(dt_wall)
        print(f"  step {s + 1:02d}/{args.steps:02d}: {dt_wall:.3f} s")
    t_total = time.perf_counter() - t_all0

    mean_step = t_total / max(len(step_times), 1)
    steps_per_day = 86400.0 / float(args.dt)
    sec_per_sim_day = mean_step * steps_per_day
    hr_per_sim_yr = (sec_per_sim_day * 365.0) / 3600.0
    sypd = 86400.0 / max(sec_per_sim_day * 365.0, 1.0e-9)

    assert torch.isfinite(model.atmos.theta_m).all(), "Non-finite atmos.theta_m detected!"
    if model.ogcm is not None:
        assert torch.isfinite(model.ogcm.temp).all(), "Non-finite ogcm.temp detected!"

    print("\n=== AOBA Speedup Benchmark Summary ===")
    print(f"  Mean wall time / step    : {mean_step:.3f} s  (min={min(step_times):.3f}s, max={max(step_times):.3f}s)")
    print(f"  Wall time / sim day      : {sec_per_sim_day:.2f} s/day  (baseline glevel6_10yr was ~172.5 s/day)")
    print(f"  Wall time / sim year     : {hr_per_sim_yr:.2f} hr/yr  ({sypd:.2f} SYPD)")


if __name__ == "__main__":
    main()
