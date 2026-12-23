#!/usr/bin/env python3
"""Gate-A coupled AG6z64 + OG7z64 readiness, throughput, and conservation audit for Themes A-H.

Compares baseline `AOBA-ESM` against staged Theme A-H extension bundles over a short
coupled integration (`--steps`, default 60 = 12 h) on the target GPU/CPU device:
  1. `baseline`: standard `aoba_esm` + `picontrol_1850`
  2. `phase1_microbes_cnp`: + `marine_microbial_loop`, `explicit_soil_microbes`, `land_phosphorus`
  3. `mam4_aerosols`: + `enable_mam4_aerosols`
  4. `cryo_hydro_urban`: + `enable_pico_icebergs`, `enable_deep_groundwater_dams`, `enable_maml_urban`
  5. `all_phys_bgc_on`: all physical & BGC Themes A-H enabled (excluding Layer-2 LLM)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
import traceback

import torch

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from aoba import build_configs_from_dict, init_aoba_model, step_aoba_model
from aoba.params import compose_mode_and_experiment
from aoba.runtime import clear_cuda_graph_cache, get_device, synchronize_device


PROFILES: dict[str, dict[str, dict[str, object]]] = {
    "baseline": {},
    "phase1_microbes_cnp": {
        "forcing": {
            "enable_marine_microbial_loop": True,
            "marine_microbe_quasi_steady": True,
            "enable_explicit_soil_microbes": True,
            "enable_land_phosphorus": True,
        }
    },
    "mam4_aerosols": {
        "forcing": {
            "enable_mam4_aerosols": True,
        }
    },
    "cryo_hydro_urban": {
        "icesheet": {
            "enable_pico_icebergs": True,
        },
        "forcing": {
            "enable_deep_groundwater_dams": True,
            "enable_maml_urban": True,
        },
    },
    "all_phys_bgc_on": {
        "icesheet": {
            "enable_pico_icebergs": True,
        },
        "forcing": {
            "enable_marine_microbial_loop": True,
            "marine_microbe_quasi_steady": True,
            "enable_explicit_soil_microbes": True,
            "enable_land_phosphorus": True,
            "enable_marine_fish": True,
            "enable_terrestrial_fauna": True,
            "enable_mam4_aerosols": True,
            "enable_deep_groundwater_dams": True,
            "enable_maml_urban": True,
        },
    },
}


def run_profile(name: str, overrides: dict[str, dict[str, object]], dev: torch.device, glevel: int, ocean_glevel: int, warmup: int, steps: int) -> dict[str, object]:
    raw = compose_mode_and_experiment("aoba_esm", "picontrol_1850")
    raw["grid"]["glevel"] = int(glevel)
    raw["forcing"]["ocean_glevel"] = int(ocean_glevel)
    raw["forcing"]["enable_distill_shadow_diag"] = False
    for sec, kv in overrides.items():
        raw.setdefault(sec, {}).update(kv)

    t_init0 = time.perf_counter()
    cfg, _ = build_configs_from_dict(raw, apply_modules=True)
    model = init_aoba_model(cfg, device=dev)
    synchronize_device(dev)
    init_s = time.perf_counter() - t_init0

    res: dict[str, object] = {"profile": name, "init_s": round(init_s, 2), "ok": False}
    try:
        for _ in range(warmup):
            diag = step_aoba_model(model)
        synchronize_device(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        last_diag = None
        for _ in range(steps):
            last_diag = step_aoba_model(model)
        synchronize_device(dev)
        wall = time.perf_counter() - t0
        ms_step = 1000.0 * wall / max(steps, 1)
        sypd = (86400.0 / max(wall / max(steps, 1), 1e-9)) / (365.2425 * 86400.0 / float(cfg.dt_host))
        vram_gb = (torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)) if dev.type == "cuda" else 0.0

        finite_ok = (
            bool(torch.isfinite(model.atmos.rho_d).all().item())
            and bool(torch.isfinite(model.atmos.theta_m).all().item())
            and bool(torch.isfinite(model.atmos.q_v).all().item())
            and (model.ogcm is None or bool(torch.isfinite(model.ogcm.temp).all().item()))
        )
        res.update({
            "ok": finite_ok,
            "ms_step": round(ms_step, 2),
            "sypd": round(sypd, 3),
            "peak_vram_gb": round(vram_gb, 2),
            "ts_k": round(float(last_diag.global_mean_t_sfc_k), 3) if last_diag is not None else float("nan"),
            "asr_wm2": round(float(last_diag.global_mean_asr_wm2), 2) if last_diag is not None else float("nan"),
            "olr_wm2": round(float(last_diag.global_mean_olr_wm2), 2) if last_diag is not None else float("nan"),
            "precip_mmd": round(float(last_diag.global_mean_precip_mm_day), 3) if last_diag is not None else float("nan"),
            "gpp_umol": round(float(getattr(last_diag, "land_mean_gpp_umol", float("nan"))), 3) if last_diag is not None else float("nan"),
        })
        if model.ogcm is not None and model.ogcm.bgc is not None:
            b = model.ogcm.bgc
            res["bgc_finite"] = bool(torch.isfinite(b.dic).all().item() and torch.isfinite(b.no3).all().item())
    except Exception as exc:
        traceback.print_exc()
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            clear_cuda_graph_cache(dev.index if dev.type == "cuda" else None)
        except Exception:
            pass
        del model
        gc.collect()
        if dev.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception as exc_c:
                res.setdefault("cleanup_warning", f"{type(exc_c).__name__}: {exc_c}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate-A Themes A-H coupled readiness audit")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--glevel", type=int, default=6)
    parser.add_argument("--ocean-glevel", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--profiles", type=str, default="", help="Comma-separated subset of profiles to run")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    dev = torch.device(args.device) if args.device else get_device()
    selected = [p.strip() for p in args.profiles.split(",") if p.strip()] if args.profiles else list(PROFILES.keys())
    unknown = [p for p in selected if p not in PROFILES]
    if unknown:
        raise ValueError(f"Unknown profile(s): {unknown}; valid={list(PROFILES.keys())}")
    results = []
    for name in selected:
        ov = PROFILES[name]
        print(f"=== Running Gate-A profile: {name} ===", flush=True)
        r = run_profile(name, ov, dev, args.glevel, args.ocean_glevel, args.warmup, args.steps)
        print(json.dumps(r), flush=True)
        results.append(r)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"device": str(dev), "glevel": args.glevel, "ocean_glevel": args.ocean_glevel, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
