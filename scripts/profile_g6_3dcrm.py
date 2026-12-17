#!/usr/bin/env python3
"""End-to-end throughput & per-operator profiler for coupled AOBA G6 + 3D CRM (40x40, dx=1250m)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import functools
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch


def _build_cfg(
    *,
    crm_distill_stride: int,
    microphysics_scheme: str,
) -> tuple[Any, Any]:
    from aoba.params import build_configs_from_dict, default_config_dict

    cfg, out_cfg = build_configs_from_dict(default_config_dict())
    cfg = replace(
        cfg,
        glevel=6,
        ocean_glevel=7,
        nz=64,
        dt_host=720.0,
        crm_nx=40,
        crm_ny=40,
        crm_dx=1250.0,
        crm_sfc_tiles=4,
        enable_superparam=True,
        enable_crm_self_distill=True,
        enable_rad_self_distill=True,
        enable_rad_3d_tica=True,
        rad_stride=5,
        crm_distill_stride=int(crm_distill_stride),
        microphysics_scheme=str(microphysics_scheme),
    )
    return cfg, out_cfg


def _fast_forward_steady_state(model: Any, day_accum: torch.Tensor) -> None:
    """Run 2 bootstrap steps to allocate lazy state, then jump past OSSP/Rad warmups & immature slots."""
    from aoba.coupled_model import step_aoba_model

    for _ in range(2):
        step_aoba_model(
            model,
            compute_diagnostics=False,
            sync_host_surface=False,
            accum_diag_gpu=day_accum,
        )

    if model.crm_distill is not None:
        model.crm_distill.steps_seen = max(int(model.crm_distill.warmup_steps) + 60, 120)
        model.crm_distill.ema_val_rmse_thm = 0.02
        model.crm_distill.ema_val_rmse_qn = 1.0e-5
        if hasattr(model.crm_distill, "_sel_cache"):
            delattr(model.crm_distill, "_sel_cache")

    if model.rad_distill is not None:
        model.rad_distill.steps_seen = max(int(model.rad_distill.warmup_steps) + 60, 120)
        model.rad_distill.ema_val_rmse_olr = 0.5
        model.rad_distill.ema_val_rmse_asr = 0.5
        if hasattr(model.rad_distill, "_sel_cache"):
            delattr(model.rad_distill, "_sel_cache")

    if getattr(model, "lightning_distill", None) is not None and hasattr(model.lightning_distill, "steps_seen"):
        lt_w = int(getattr(model.lightning_distill, "warmup_steps", 60))
        model.lightning_distill.steps_seen = max(lt_w + 60, 120)

    if model.sparse_crm_pool is not None and hasattr(model.sparse_crm_pool, "slot_age_cpu"):
        model.sparse_crm_pool.slot_age_cpu = [10] * len(model.sparse_crm_pool.slot_age_cpu)


def _cleanup_model(model: Any, dev: torch.device) -> None:
    from aoba.runtime import clear_cuda_graph_cache, synchronize_device

    synchronize_device(dev)
    if dev.type == "cuda":
        clear_cuda_graph_cache(dev.index if dev.index is not None else torch.cuda.current_device())
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    elif dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def run_suite1_throughput(
    dev: torch.device,
    hw: Any,
    cases: list[dict[str, Any]],
    *,
    warmup_steps: int,
    timed_steps: int,
) -> list[dict[str, Any]]:
    from aoba.coupled_model import init_aoba_model, step_aoba_model
    from aoba.runtime import resolve_runtime_chunks, synchronize_device

    results: list[dict[str, Any]] = []
    steps_per_year = 86400.0 * 365.0 / 720.0  # 43800
    orig_moist_env = os.environ.get("AOBA_CRM_MOIST_SUBCYCLES")

    for spec in cases:
        n_pool_req = int(spec["n_pool"])
        stride = int(spec["stride"])
        mp = str(spec["mp"])
        moist_sub = spec.get("moist_subcycles")
        label = spec["label"]
        print(f"\n[Suite 1] Starting {label} (stride={stride}, mp={mp}, moist={moist_sub})...", flush=True)

        if moist_sub is None:
            os.environ.pop("AOBA_CRM_MOIST_SUBCYCLES", None)
        else:
            os.environ["AOBA_CRM_MOIST_SUBCYCLES"] = str(moist_sub)

        model = None
        try:
            cfg, _ = _build_cfg(crm_distill_stride=stride, microphysics_scheme=mp)
            opt = resolve_runtime_chunks(cfg, device=dev, hw=hw)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            model = init_aoba_model(cfg, device=dev)
            day_accum = torch.zeros(7, device=dev, dtype=torch.float64 if dev.type == "cuda" else torch.float32)

            _fast_forward_steady_state(model, day_accum)
            actual_pool = int(model.sparse_crm_pool.crm.rho_d.shape[1]) if model.sparse_crm_pool is not None else -1

            # Capture CUDA Graphs and settle caches across a full rad_stride=5 cycle
            for _ in range(warmup_steps):
                step_aoba_model(
                    model, compute_diagnostics=False, sync_host_surface=False, accum_diag_gpu=day_accum,
                )

            synchronize_device(dev)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(timed_steps):
                step_aoba_model(
                    model, compute_diagnostics=False, sync_host_surface=False, accum_diag_gpu=day_accum,
                )
            synchronize_device(dev)
            wall_s = time.perf_counter() - t0

            finite_ok = bool(torch.isfinite(day_accum).all().item())
            sec_per_step = wall_s / float(timed_steps)
            ms_per_step = sec_per_step * 1000.0
            sypd = 86400.0 / (steps_per_year * sec_per_step)
            peak_gb = round(torch.cuda.max_memory_allocated(dev) / 1e9, 3) if dev.type == "cuda" else 0.0

            row = {
                "label": label,
                "n_pool_target": n_pool_req,
                "n_pool_actual": actual_pool,
                "stride": stride,
                "microphysics": mp,
                "moist_subcycles_env": moist_sub,
                "timed_steps": timed_steps,
                "ms_per_step": round(ms_per_step, 3),
                "sypd": round(sypd, 3),
                "peak_vram_gb": peak_gb,
                "est_resident_gb": round(float(opt.get("resident_gb", 0.0)), 3),
                "finite_ok": finite_ok,
                "status": "ok",
            }
            print(
                f"  -> {label}: actual_pool={actual_pool}, {ms_per_step:.2f} ms/step, "
                f"{sypd:.3f} SYPD, peak={peak_gb:.2f} GB, finite={finite_ok}",
                flush=True,
            )
            results.append(row)
        except Exception as exc:
            print(f"  -> {label} FAILED: {exc}", flush=True)
            results.append({
                "label": label,
                "n_pool_target": n_pool_req,
                "stride": stride,
                "microphysics": mp,
                "moist_subcycles_env": moist_sub,
                "status": "error",
                "error": str(exc),
            })
        finally:
            if model is not None:
                _cleanup_model(model, dev)
            if orig_moist_env is None:
                os.environ.pop("AOBA_CRM_MOIST_SUBCYCLES", None)
            else:
                os.environ["AOBA_CRM_MOIST_SUBCYCLES"] = orig_moist_env

    return results


def run_suite2_breakdown(
    dev: torch.device,
    hw: Any,
    schemes: list[str],
    *,
    stride: int = 2561,
    warmup_steps: int = 5,
    timed_steps: int = 10,
) -> list[dict[str, Any]]:
    from aoba import coupled_model as cm, crm as crm_mod, crm_self_distill as csd, lightning_explicit as le_mod, microphysics_6class as mp6
    from aoba.runtime import resolve_runtime_chunks, synchronize_device

    os.environ["AOBA_DISABLE_CUDA_GRAPH"] = "1"
    out_list: list[dict[str, Any]] = []

    try:
        for mp_scheme in schemes:
            print(f"\n[Suite 2] Synchronized breakdown (stride={stride}, mp={mp_scheme}, CUDA Graph OFF)...", flush=True)
            stats: dict[str, dict[str, float]] = {}
            call_stack: list[tuple[str, float, float]] = []  # [name, t_start, child_ms]
            active_names: set[str] = set()
            recording = {"on": False}
            originals: list[tuple[Any, str, Any]] = []

            def _ensure(name: str) -> dict[str, float]:
                if name not in stats:
                    stats[name] = {"inc_ms": 0.0, "exc_ms": 0.0, "calls": 0.0}
                return stats[name]

            def _wrap(mod: Any, attr: str, label: str) -> None:
                orig_fn = getattr(mod, attr)
                originals.append((mod, attr, orig_fn))

                @functools.wraps(orig_fn)
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    if not recording["on"] or label in active_names:
                        return orig_fn(*args, **kwargs)
                    synchronize_device(dev)
                    t0 = time.perf_counter()
                    call_stack.append((label, t0, 0.0))
                    active_names.add(label)
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        synchronize_device(dev)
                        t1 = time.perf_counter()
                        active_names.discard(label)
                        lbl_pop, t_s, child_ms = call_stack.pop()
                        inc_ms = (t1 - t_s) * 1000.0
                        exc_ms = max(inc_ms - child_ms, 0.0)
                        st = _ensure(lbl_pop)
                        st["inc_ms"] += inc_ms
                        st["exc_ms"] += exc_ms
                        st["calls"] += 1.0
                        if call_stack:
                            p_lbl, p_t0, p_ch = call_stack[-1]
                            call_stack[-1] = (p_lbl, p_t0, p_ch + inc_ms)

                setattr(mod, attr, _wrapped)

            # Instrument outer step and component modules
            _wrap(cm, "step_aoba_model", "TOTAL_STEP")
            _wrap(cm, "step_scvt_rk3_hevi", "Host_SCVT_Dycore")
            _wrap(cm, "step_ogcm_voronoi", "Ocean_3D_OGCM_SeaIce_BGC")
            _wrap(cm, "step_surface", "Surface_EEO")
            _wrap(cm, "_compute_four_band_radiation_chunked", "Rad_Full_RRTMGP")
            _wrap(csd, "predict_rad_student_columns", "Rad_Student_Predict")
            _wrap(csd, "train_rad_student_online", "Rad_Student_Train")
            _wrap(csd, "evaluate_rad_shadow_on_teachers", "Rad_Shadow_Eval")
            _wrap(csd, "predict_student_columns", "CRM_Student_Predict")
            _wrap(csd, "train_student_online", "CRM_Student_Train")
            _wrap(csd, "evaluate_crm_shadow_on_teachers", "CRM_Shadow_Eval")
            _wrap(cm, "step_crm_physics_and_dynamics", "Teacher_3D_CRM")
            _wrap(crm_mod, "step_crm_rk3_hevi", "CRM_RK3_HEVI_Dyn")
            _wrap(crm_mod, "fct_advect_3d", "CRM_3D_FCT")
            _wrap(crm_mod, "_compute_3d_sgs_tendencies", "CRM_3D_SGS")
            _wrap(crm_mod, "step_mynn_level25", "CRM_MYNN25")
            _wrap(mp6, "step_microphysics_six_class_2m", "CRM_MP_6Class2M")
            _wrap(crm_mod, "step_microphysics_two_moment", "CRM_MP_2Moment")
            _wrap(crm_mod, "dispatch_crm_fct_multi_metal", "CRM_3D_FCT_Metal")
            _wrap(le_mod, "step_ossp_distilled_lightning", "Lightning_OSSP")
            _wrap(cm, "_prepare_tica_sw_rad_args", "Rad_3D_TICA_Prep")
            _wrap(cm, "fct_advect_scvt_batch", "Host_SCVT_FCT")
            _wrap(cm, "compute_orographic_drag_lott_miller", "Host_Oro_GWD")
            _wrap(cm, "compute_nonorographic_gwd", "Host_NonOro_GWD")

            model = None
            try:
                cfg, _ = _build_cfg(crm_distill_stride=stride, microphysics_scheme=mp_scheme)
                resolve_runtime_chunks(cfg, device=dev, hw=hw)
                model = cm.init_aoba_model(cfg, device=dev)
                day_accum = torch.zeros(7, device=dev, dtype=torch.float64 if dev.type == "cuda" else torch.float32)

                _fast_forward_steady_state(model, day_accum)
                for _ in range(warmup_steps):
                    cm.step_aoba_model(
                        model, compute_diagnostics=False, sync_host_surface=False, accum_diag_gpu=day_accum,
                    )

                synchronize_device(dev)
                recording["on"] = True
                t_start = time.perf_counter()
                for _ in range(timed_steps):
                    cm.step_aoba_model(
                        model, compute_diagnostics=False, sync_host_surface=False, accum_diag_gpu=day_accum,
                    )
                synchronize_device(dev)
                recording["on"] = False
                wall_ms = (time.perf_counter() - t_start) * 1000.0
                actual_pool = int(model.sparse_crm_pool.crm.rho_d.shape[1]) if model.sparse_crm_pool is not None else -1

                per_step = {}
                for k, v in stats.items():
                    per_step[k] = {
                        "inc_ms_per_step": round(v["inc_ms"] / timed_steps, 3),
                        "exc_ms_per_step": round(v["exc_ms"] / timed_steps, 3),
                        "calls_per_step": round(v["calls"] / timed_steps, 2),
                    }
                tot_step_ms = wall_ms / float(timed_steps)
                print(f"  Wall/step (CUDA Graph OFF, synced): {tot_step_ms:.2f} ms (n_pool={actual_pool})", flush=True)
                for k, v in sorted(per_step.items(), key=lambda kv: -kv[1]["inc_ms_per_step"]):
                    pct = 100.0 * v["inc_ms_per_step"] / max(tot_step_ms, 1.0e-6)
                    print(
                        f"    {k:26s}: inc={v['inc_ms_per_step']:7.2f} ms ({pct:5.1f}%) | "
                        f"exc={v['exc_ms_per_step']:7.2f} ms | calls/step={v['calls_per_step']:.1f}",
                        flush=True,
                    )
                out_list.append({
                    "microphysics": mp_scheme,
                    "stride": stride,
                    "n_pool_actual": actual_pool,
                    "timed_steps": timed_steps,
                    "wall_ms_per_step_sync": round(tot_step_ms, 3),
                    "components": per_step,
                    "status": "ok",
                })
            except Exception as exc:
                print(f"  -> Suite 2 ({mp_scheme}) FAILED: {exc}", flush=True)
                out_list.append({"microphysics": mp_scheme, "status": "error", "error": str(exc)})
            finally:
                recording["on"] = False
                for mod, attr, orig_fn in reversed(originals):
                    setattr(mod, attr, orig_fn)
                if model is not None:
                    _cleanup_model(model, dev)
    finally:
        os.environ.pop("AOBA_DISABLE_CUDA_GRAPH", None)

    return out_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & Profile AOBA G6 + 40x40 dx=1250m 3D CRM")
    parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    parser.add_argument("--repo-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--quick-mps", action="store_true")
    parser.add_argument("--suite1-only", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    src_dir = str(Path(args.repo_root).resolve() / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from aoba.runtime import apply_runtime_tuning

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        torch.cuda.set_device(dev)
    else:
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        dev = torch.device("mps")

    hw = apply_runtime_tuning(dev)
    print(f"Hardware: {hw.chip_name}, GPUc/SMs={hw.gpu_cores}, VRAM={hw.device_mem_gb:.1f} GB on {dev}", flush=True)

    if args.quick_mps:
        suite1_cases = [
            {"label": "N08_6c2m", "n_pool": 8, "stride": 5121, "mp": "six_class_2m"},
            {"label": "N12_6c2m", "n_pool": 12, "stride": 3414, "mp": "six_class_2m"},
            {"label": "N16_6c2m", "n_pool": 16, "stride": 2561, "mp": "six_class_2m"},
            {"label": "N16_2m", "n_pool": 16, "stride": 2561, "mp": "two_moment"},
        ]
        s1_warm, s1_timed = 6, 8
        s2_schemes = ["six_class_2m", "two_moment"]
        s2_warm, s2_timed = 6, 8
    else:
        suite1_cases = [
            {"label": "N08_6c2m", "n_pool": 8, "stride": 5121, "mp": "six_class_2m"},
            {"label": "N12_6c2m", "n_pool": 12, "stride": 3414, "mp": "six_class_2m"},
            {"label": "N16_6c2m", "n_pool": 16, "stride": 2561, "mp": "six_class_2m"},
            {"label": "N24_6c2m", "n_pool": 24, "stride": 1707, "mp": "six_class_2m"},
            {"label": "N32_6c2m", "n_pool": 32, "stride": 1281, "mp": "six_class_2m"},
            {"label": "N12_2m", "n_pool": 12, "stride": 3414, "mp": "two_moment"},
            {"label": "N16_2m", "n_pool": 16, "stride": 2561, "mp": "two_moment"},
            {"label": "N24_2m", "n_pool": 24, "stride": 1707, "mp": "two_moment"},
            {"label": "N16_2m_moist2", "n_pool": 16, "stride": 2561, "mp": "two_moment", "moist_subcycles": 2},
        ]
        s1_warm, s1_timed = 6, 16
        s2_schemes = ["six_class_2m", "two_moment"]
        s2_warm, s2_timed = 6, 8

    s1 = run_suite1_throughput(dev, hw, suite1_cases, warmup_steps=s1_warm, timed_steps=s1_timed)
    s2 = (
        []
        if args.suite1_only
        else run_suite2_breakdown(dev, hw, s2_schemes, stride=2561, warmup_steps=s2_warm, timed_steps=s2_timed)
    )

    payload = {
        "device": str(dev),
        "chip_name": hw.chip_name,
        "gpu_cores": hw.gpu_cores,
        "device_mem_gb": hw.device_mem_gb,
        "grid": {
            "glevel": 6,
            "nc": 40962,
            "ocean_glevel": 7,
            "nz": 64,
            "dt_host": 720.0,
            "crm_nx": 40,
            "crm_ny": 40,
            "crm_dx": 1250.0,
            "crm_sfc_tiles": 4,
            "rad_stride": 5,
        },
        "suite1_throughput": s1,
        "suite2_breakdown": s2,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
