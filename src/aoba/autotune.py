"""Hardware-aware offline/startup autotuner for AOBA GPU kernels and backend flags.

Measures representative column, dynamics, ocean, and neural-network operators once per
hardware architecture, verifies numerical parity against float32 reference outputs, and
persists validated settings under ``get_cache_dir("autotune") / f"{hw_key}.json"``.
Runtime dispatch paths perform only O(1) dictionary lookups with zero per-step
synchronizations or dynamic re-benchmarking.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterator

import torch

from aoba.runtime import (
    detect_hardware_profile,
    get_cache_dir,
    get_device,
    resolve_device_index,
    synchronize_device,
)

AUTOTUNE_SCHEMA_VERSION: int = 7
_VALID_BLOCK_SIZES: tuple[int, ...] = (32, 64, 128, 256, 512)
_DEFAULT_BLOCK_SIZE_MAP: dict[str, int] = {
    "rad_ckd_col": 128,
    "rad_ckd_hd_col": 128,
    "crm_microphysics_2m_col": 128,
    "microphysics_6class_col": 128,
    "crm_mynn_col": 128,
    "crm_2d_fct_11": 128,
    "scvt_fct_thomas_prep": 128,
    "scvt_fct_cell_td": 128,
    "scvt_fct_bounds_ratios": 128,
    "scvt_fct_limit_apply": 128,
    "scvt_fct_limit_apply_k8": 128,
    "scvt_fast_edge": 128,
    "scvt_fast_cell_hevi": 128,
    "ogcm_multi_vdiff_col": 128,
    "ogcm_bt_vel_edge": 256,
    "ogcm_bt_eta_cell": 256,
    "ogcm_bgrid_rk3_stage_vert": 256,
    "ocean_wave_swell_step": 256,
    "seaice_itd_advect_tend": 256,
    "kahan_add_elem": 256,
}

# O(1) process-local cache keyed by (dev_type, dev_idx); None stores negative lookup too.
_LOADED_CFG_CACHE: dict[tuple[str, int], dict[str, Any] | None] = {}
_OVERRIDE_CFG: dict[str, Any] | None = None


def is_autotune_disabled() -> bool:
    """Return True when `AOBA_DISABLE_AUTOTUNE` explicitly disables tuned overrides."""
    return os.environ.get("AOBA_DISABLE_AUTOTUNE", "0").strip().lower() in ("1", "true", "yes")


def clear_autotune_cache() -> None:
    """Clear the O(1) in-memory autotune configuration cache (useful in tests)."""
    _LOADED_CFG_CACHE.clear()


def _normalize_device(device: torch.device | str | int | None = None) -> torch.device:
    if device is None:
        return get_device()
    if isinstance(device, int):
        return torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")
    if isinstance(device, str):
        return torch.device(device)
    return device


def _device_cache_key(device: torch.device | str | int | None = None) -> tuple[str, int]:
    dev = _normalize_device(device)
    return (dev.type, resolve_device_index(dev))


def get_hardware_key(device: torch.device | str | int | None = None) -> str:
    """Return a canonical filesystem-safe hardware key from `detect_hardware_profile`."""
    dev = _normalize_device(device)
    hw = detect_hardware_profile(dev)
    slug = re.sub(r"[^a-z0-9]+", "_", hw.chip_name.lower()).strip("_") or "unknown"
    slug = slug[:40].strip("_")
    if dev.type == "cpu":
        return f"cpu_{slug}_{max(int(hw.perf_cores), 1)}c"
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = resolve_device_index(dev)
        maj, min_ = torch.cuda.get_device_capability(idx)
        return f"cuda_{slug}_cc{maj}{min_}_{hw.gpu_cores}sm"
    if dev.type == "mps":
        cores = max(int(hw.gpu_cores), 0)
        return f"mps_{slug}_{cores}c" if cores > 0 else f"mps_{slug}"
    return f"cpu_{slug}_{max(int(hw.perf_cores), 1)}c"


def get_autotune_path(device: torch.device | str | int | None = None) -> Path:
    """Return `get_cache_dir("autotune") / f"{hw_key}.json"` for `device`."""
    return get_cache_dir("autotune") / f"{get_hardware_key(device)}.json"


def _validate_loaded_config(data: Any, expected_hw_key: str | None = None) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != AUTOTUNE_SCHEMA_VERSION:
        return None
    if not isinstance(data.get("block_sizes"), dict) or not isinstance(data.get("flags"), dict):
        return None
    if expected_hw_key is not None and data.get("hardware_key") not in (None, expected_hw_key):
        return None
    clean_bs: dict[str, int] = {}
    for k, v in data["block_sizes"].items():
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
            vi = int(v)
            if vi in _VALID_BLOCK_SIZES:
                clean_bs[k] = vi
    out = dict(data)
    out["block_sizes"] = clean_bs
    out["flags"] = dict(data["flags"])
    return out


def load_autotune_config(
    device: torch.device | str | int | None = None,
    *,
    reload: bool = False,
) -> dict[str, Any] | None:
    """Load cached autotune configuration once per device into an O(1) dictionary.

    Returns `None` when `AOBA_DISABLE_AUTOTUNE=1` or when no valid file exists yet,
    safely ignoring missing, truncated, or schema-mismatched JSON files.
    """
    if is_autotune_disabled():
        return None
    if _OVERRIDE_CFG is not None:
        return _OVERRIDE_CFG
    dkey = _device_cache_key(device)
    if not reload and dkey in _LOADED_CFG_CACHE:
        return _LOADED_CFG_CACHE[dkey]
    path = get_autotune_path(device)
    if not path.is_file():
        _LOADED_CFG_CACHE[dkey] = None
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cfg = _validate_loaded_config(raw, expected_hw_key=get_hardware_key(device))
    except Exception:
        cfg = None
    _LOADED_CFG_CACHE[dkey] = cfg
    return cfg


def save_autotune_config(
    cfg: dict[str, Any],
    device: torch.device | str | int | None = None,
) -> Path:
    """Atomically persist `cfg` JSON to `get_autotune_path(device)` and refresh memory cache."""
    path = get_autotune_path(device)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    _LOADED_CFG_CACHE[_device_cache_key(device)] = _validate_loaded_config(
        cfg, expected_hw_key=get_hardware_key(device)
    )
    return path


@contextmanager
def override_autotune_config(cfg: dict[str, Any] | None) -> Iterator[None]:
    """Temporarily override the active O(1) autotune dict (used during probing and tests)."""
    global _OVERRIDE_CFG
    prev = _OVERRIDE_CFG
    _OVERRIDE_CFG = cfg
    try:
        yield
    finally:
        _OVERRIDE_CFG = prev


def get_tuned_block_size(
    kernel_name: str,
    default: int = 0,
    device: torch.device | str | int | None = None,
) -> int:
    """Return tuned 1D threadgroup/block width for `kernel_name` in O(1), or `default`."""
    if is_autotune_disabled():
        return int(default)
    cfg = _OVERRIDE_CFG if _OVERRIDE_CFG is not None else _LOADED_CFG_CACHE.get(_device_cache_key(device))
    if cfg is None and _OVERRIDE_CFG is None and _device_cache_key(device) not in _LOADED_CFG_CACHE:
        cfg = load_autotune_config(device)
    if cfg is None:
        return int(default)
    val = cfg.get("block_sizes", {}).get(kernel_name)
    if isinstance(val, int) and val in _VALID_BLOCK_SIZES:
        return val
    return int(default)


def get_tuned_flag(
    flag_name: str,
    default: Any = None,
    device: torch.device | str | int | None = None,
) -> Any:
    """Return tuned boolean/scalar backend flag in O(1), falling back to `default`."""
    if is_autotune_disabled():
        return default
    cfg = _OVERRIDE_CFG if _OVERRIDE_CFG is not None else _LOADED_CFG_CACHE.get(_device_cache_key(device))
    if cfg is None and _OVERRIDE_CFG is None and _device_cache_key(device) not in _LOADED_CFG_CACHE:
        cfg = load_autotune_config(device)
    if cfg is None:
        return default
    return cfg.get("flags", {}).get(flag_name, default)


def launch_1d_tuned(
    n_elem: int,
    kernel_name: str,
    default_gs: int,
    device: torch.device | str | int | None = None,
) -> tuple[int, int]:
    """Return padded 1D `(threads, group_size)` aligned to the tuned block width."""
    gs = get_tuned_block_size(kernel_name, default_gs, device)
    if gs <= 0:
        gs = max(int(default_gs), 64)
    n = int(n_elem)
    return ((n + gs - 1) // gs) * gs, gs


def _check_parity(
    outputs: Any,
    ref_outputs: Any,
    *,
    atol: float = 1.0e-4,
    rtol: float = 1.0e-3,
) -> tuple[bool, float, str]:
    """Verify every tensor in `outputs` is finite and within `atol + rtol * |ref|` of `ref_outputs`."""
    def _flat(x: Any) -> list[torch.Tensor]:
        if isinstance(x, torch.Tensor):
            return [x]
        if isinstance(x, (tuple, list)):
            return [t for t in x if isinstance(t, torch.Tensor)]
        return []

    cand_t = _flat(outputs)
    ref_t = _flat(ref_outputs)
    if not cand_t or len(cand_t) != len(ref_t):
        return False, float("inf"), "tensor_count_mismatch"

    max_err = 0.0
    for c, r in zip(cand_t, ref_t):
        c_f = c.detach().float()
        r_f = r.detach().float()
        if not bool(torch.isfinite(c_f).all().item()):
            return False, float("nan"), "non_finite_output"
        diff = (c_f - r_f).abs()
        err_val = float(diff.max().item()) if diff.numel() > 0 else 0.0
        max_err = max(max_err, err_val)
        allowed = atol + rtol * r_f.abs()
        if diff.numel() > 0 and bool((diff > allowed).any().item()):
            max_rel = float((diff / torch.clamp(r_f.abs(), min=1.0e-8)).max().item())
            return False, max_err, f"parity_exceeded(abs={err_val:.2e},rel={max_rel:.2e})"
    return True, max_err, "ok"


def _bench_candidates(
    probe_name: str,
    candidates: list[tuple[str, Callable[[], Any], dict[str, Any]]],
    ref_fn: Callable[[], Any],
    *,
    dev: torch.device,
    atol: float = 1.0e-4,
    rtol: float = 1.0e-3,
    warmup: int = 3,
    iters: int = 9,
    max_probe_s: float = 3.5,
    default_label: str | None = None,
    min_gain_frac: float = 0.03,
) -> tuple[str | None, dict[str, Any]]:
    """Time candidates via median latency, verify parity, apply hysteresis, and return best."""
    ref_out = ref_fn()
    synchronize_device(dev)
    t_probe0 = time.perf_counter()

    records: list[dict[str, Any]] = []
    valid_results: list[tuple[str, float, dict[str, Any]]] = []

    for label, fn, meta in candidates:
        if records and (time.perf_counter() - t_probe0) > max_probe_s:
            records.append({"candidate": label, "status": "skipped_budget", "ms": None})
            continue
        try:
            for _ in range(warmup):
                out = fn()
            synchronize_device(dev)
            ok, max_err, msg = _check_parity(out, ref_out, atol=atol, rtol=rtol)
            if not ok:
                records.append({"candidate": label, "status": "rejected", "reason": msg, "max_err": max_err})
                continue

            samples_ms: list[float] = []
            for _ in range(max(iters, 1)):
                synchronize_device(dev)
                t0 = time.perf_counter()
                fn()
                synchronize_device(dev)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
            samples_ms.sort()
            med_ms = samples_ms[len(samples_ms) // 2]
            records.append({"candidate": label, "status": "ok", "ms": round(med_ms, 4), "max_err": float(f"{max_err:.2e}")})
            valid_results.append((label, med_ms, dict(meta)))
        except Exception as exc:
            records.append({"candidate": label, "status": "error", "reason": f"{type(exc).__name__}: {exc}"})

    best_label: str | None = None
    best_ms: float = float("inf")
    best_meta: dict[str, Any] = {}
    default_kept_margin = False

    if valid_results:
        fastest_label, fastest_ms, fastest_meta = min(valid_results, key=lambda r: r[1])
        best_label, best_ms, best_meta = fastest_label, fastest_ms, fastest_meta
        if default_label is not None:
            for lbl, d_ms, d_meta in valid_results:
                if lbl == default_label:
                    if fastest_label != default_label and fastest_ms >= d_ms * (1.0 - max(0.0, float(min_gain_frac))):
                        best_label, best_ms, best_meta = lbl, d_ms, d_meta
                        default_kept_margin = True
                    break

    info: dict[str, Any] = {
        "probe": probe_name,
        "selected": best_label,
        "best_ms": None if math.isinf(best_ms) else round(best_ms, 4),
        "candidates": records,
        "meta": best_meta,
    }
    if default_kept_margin:
        info["default_kept_margin"] = True
    return best_label, info


def _probe_rad_ckd(dev: torch.device) -> tuple[int, dict[str, Any]]:
    from aoba.radiation_ckd import compute_ckd_radiation

    nz, m = 48, 1024
    z_idx = torch.linspace(0.0, 1.0, nz, device=dev, dtype=torch.float32).unsqueeze(1)
    pres_c = (100000.0 * torch.exp(-4.5 * z_idx)).expand(nz, m).contiguous()
    pres_w = (101325.0 * torch.exp(-4.5 * torch.linspace(0.0, 1.0, nz + 1, device=dev).unsqueeze(1))).expand(nz + 1, m).contiguous()
    temp_c = (295.0 - 75.0 * z_idx).expand(nz, m).contiguous()
    temp_w = torch.full((nz + 1, m), 260.0, device=dev, dtype=torch.float32)
    dz_c = torch.full((nz, m), 450.0, device=dev, dtype=torch.float32)
    rho_d = torch.clamp(pres_c / (287.0 * temp_c), min=1.0e-3)
    qv = (0.014 * torch.exp(-5.0 * z_idx)).expand(nz, m).contiguous()
    qc = torch.zeros_like(qv)
    qc[6:12] = 1.5e-4
    qi = torch.zeros_like(qv)
    qi[18:24] = 4.0e-5
    t_sfc = torch.full((m,), 298.0, device=dev)
    alb_v = torch.full((m,), 0.08, device=dev)
    alb_n = torch.full((m,), 0.08, device=dev)
    mu0 = torch.full((m,), 0.65, device=dev)
    s_toa = torch.full((m,), 1361.0, device=dev)

    def _run_with(gs: int) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {"rad_ckd_col": gs}, "flags": {}}):
            ro = compute_ckd_radiation(
                pres_c, pres_w, temp_c, temp_w, dz_c, rho_d, qv, qc, qi,
                t_sfc, alb_v, alb_n, mu0, s_toa,
            )
        return (ro.q_rad_net, ro.toa_olr, ro.toa_asr)

    cands = [(f"gs_{gs}", (lambda g=gs: _run_with(g)), {"gs": gs}) for gs in (64, 128, 256)]
    _, info = _bench_candidates(
        "rad_ckd_col", cands, lambda: _run_with(128), dev=dev, atol=1.0e-4, rtol=1.0e-4,
        default_label="gs_128",
    )
    return int(info["meta"].get("gs", 128)), info


def _probe_microphysics_2m(dev: torch.device) -> tuple[int, dict[str, Any]]:
    from aoba.microphysics import step_microphysics_two_moment

    nz, m = 48, 2048
    z_idx = torch.linspace(0.0, 1.0, nz, device=dev).unsqueeze(1)
    rho_d = (1.15 * torch.exp(-3.0 * z_idx)).expand(nz, m).contiguous()
    thm_c = (295.0 + 90.0 * z_idx).expand(nz, m).contiguous()
    qn = (0.012 * torch.exp(-4.0 * z_idx)).expand(nz, m).contiguous()
    qp = torch.full((nz, m), 1.0e-4, device=dev)
    qv_p = qn * 0.92
    nc_in = torch.full((nz, m), 8.0e7, device=dev)
    ni_in = torch.full((nz, m), 1.0e4, device=dev)
    dz_c = torch.full((nz, m), 400.0, device=dev)

    def _run_with(gs: int) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {"crm_microphysics_2m_col": gs}, "flags": {}}):
            res = step_microphysics_two_moment(rho_d, thm_c, qn, qp, qv_p, nc_in, ni_in, dz_c, dt=20.0)
        return (res.theta_m_c, res.q_n, res.q_p, res.precip_rain)

    cands = [(f"gs_{gs}", (lambda g=gs: _run_with(g)), {"gs": gs}) for gs in (64, 128, 256)]
    _, info = _bench_candidates(
        "crm_microphysics_2m_col", cands, lambda: _run_with(128), dev=dev, atol=1.0e-5, rtol=1.0e-4,
        default_label="gs_128",
    )
    return int(info["meta"].get("gs", 128)), info


def _probe_mynn(dev: torch.device) -> tuple[int, dict[str, Any]]:
    from aoba.turbulence import step_mynn_level25

    nz, m = 48, 1024
    z_idx = torch.linspace(0.0, 1.0, nz, device=dev).unsqueeze(1)
    dz_c = torch.full((nz, m), 300.0, device=dev)
    z_w = torch.linspace(0.0, nz * 300.0, nz + 1, device=dev).unsqueeze(1).expand(nz + 1, m).contiguous()
    z_c = 0.5 * (z_w[:-1] + z_w[1:])
    rho_d = (1.18 * torch.exp(-z_c / 8500.0)).contiguous()
    u = torch.full((nz, m), 8.0, device=dev)
    v = torch.full((nz, m), 2.0, device=dev)
    thm_c = (296.0 + 40.0 * z_idx).expand(nz, m).contiguous()
    qv = (0.010 * torch.exp(-3.5 * z_idx)).expand(nz, m).contiguous()
    qc = torch.zeros_like(qv)
    qi = torch.zeros_like(qv)
    qke = torch.full((nz, m), 0.25, device=dev)
    u_star = torch.full((m,), 0.35, device=dev)
    bflux = torch.full((m,), 5.0e-4, device=dev)
    taux = torch.full((m,), 0.12, device=dev)
    tauy = torch.full((m,), 0.03, device=dev)
    shf = torch.full((m,), 45.0, device=dev)
    evap = torch.full((m,), 2.0e-5, device=dev)

    def _run_with(gs: int) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {"crm_mynn_col": gs}, "flags": {}}):
            res = step_mynn_level25(
                rho_d, u, v, thm_c, qv, qv, qc, qi, qke, z_c, z_w, dz_c,
                u_star, bflux, taux, tauy, shf, evap, dt=30.0,
            )
        return (res[0], res[2], res[4])

    cands = [(f"gs_{gs}", (lambda g=gs: _run_with(g)), {"gs": gs}) for gs in (64, 128, 256)]
    _, info = _bench_candidates(
        "crm_mynn_col", cands, lambda: _run_with(128), dev=dev, atol=1.0e-5, rtol=1.0e-4,
        default_label="gs_128",
    )
    return int(info["meta"].get("gs", 128)), info


def _probe_crm_2d_rk3_and_fct(
    dev: torch.device, hw_device_mem_gb: float = 16.0
) -> tuple[dict[str, Any], dict[str, int], dict[str, Any]]:
    from aoba import constants as C
    from aoba.kernels import run_crm_rk3_hevi_metal
    from aoba.kernels_extra import run_crm_fct_multi_metal, run_crm_fct_quad_metal
    from aoba.kernels import _get_gpu_lib

    lib = _get_gpu_lib(dev)
    flags_out: dict[str, Any] = {}
    bs_out: dict[str, int] = {}
    infos: dict[str, Any] = {}
    is_large_gpu = hw_device_mem_gb >= 24.0
    n_col_p, nx_p = (512, 32) if is_large_gpu else (256, 16)

    for nz_test, flag_key in ((48, "use_crm_rk3_smem_48"), (64, "use_crm_rk3_smem_64")):
        if nz_test == 48:
            nz_rk3 = 46
            n_col_rk3 = 640 if hw_device_mem_gb >= 16.0 else 256
            nx_rk3 = 32
        else:
            nz_rk3 = nz_test
            n_col_rk3 = n_col_p
            nx_rk3 = nx_p
        shape = (nz_rk3, n_col_rk3, 1, nx_rk3)
        w_shape = (nz_rk3 + 1, n_col_rk3, 1, nx_rk3)
        rho = torch.ones(shape, device=dev)
        Thm = torch.full(shape, 300.0, device=dev)
        u = torch.ones(shape, device=dev) * 2.0
        v = torch.zeros(shape, device=dev)
        w = torch.zeros(w_shape, device=dev)
        qn = torch.full(shape, 0.005, device=dev)
        qp = torch.zeros(shape, device=dev)
        du = torch.zeros(shape, device=dev)
        dv = torch.zeros(shape, device=dev)
        dw = torch.zeros(w_shape, device=dev)
        dThm = torch.zeros(shape, device=dev)
        dz_c = torch.full((nz_rk3, n_col_rk3, 1, 1), 300.0, device=dev)
        dz_w = torch.full((nz_rk3 - 1, n_col_rk3, 1, 1), 300.0, device=dev)
        spc = torch.zeros(nz_rk3, device=dev)
        spw = torch.zeros(nz_rk3 - 1, device=dev)

        def _run_rk3(use_smem: bool, unthrottled: bool, l2cap: bool = False) -> tuple[torch.Tensor, ...]:
            fdict = {
                "use_crm_rk3_smem_48": bool(use_smem) if nz_test <= 48 else False,
                "use_crm_rk3_smem_64": bool(use_smem) if nz_test > 48 else False,
                "crm_rk3_unthrottled_mps": bool(unthrottled),
                "crm_rk3_l2_cap_cuda": bool(l2cap),
            }
            with override_autotune_config({"block_sizes": {}, "flags": fdict}):
                out = run_crm_rk3_hevi_metal(
                    10.0, 0.60, 9.714, C.P_REF, C.R_D, C.GAMMA_D, C.GRAVITY, 4000.0, 4000.0,
                    rho, Thm, u, v, w, None, du, dv, dw, dThm, dz_c, dz_w, spc, spw, None,
                    q_n=qn, q_p=qp, n_sub_grp=2, clone_out=True,
                )
            return out[:5]

        if dev.type == "cuda" and nz_test == 48:
            cands = [
                ("reg", lambda: _run_rk3(False, True, False), {"smem": False, "unthrottled": True, "l2cap": False}),
                ("smem_full", lambda: _run_rk3(True, True, False), {"smem": True, "unthrottled": True, "l2cap": False}),
                ("smem_l2cap", lambda: _run_rk3(True, True, True), {"smem": True, "unthrottled": True, "l2cap": True}),
            ]
            def_lbl = "smem_full"
        else:
            cands = [
                ("fused_unthrottled", lambda: _run_rk3(False, True, False), {"smem": False, "unthrottled": True, "l2cap": False}),
                ("smem_variant", lambda: _run_rk3(True, True, False), {"smem": True, "unthrottled": True, "l2cap": False}),
            ]
            if dev.type == "mps":
                cands.append(("fused_l2_throttled", lambda: _run_rk3(False, False, False), {"smem": False, "unthrottled": False, "l2cap": False}))
            def_lbl = "smem_variant" if dev.type == "cuda" else "fused_unthrottled"

        _, info = _bench_candidates(
            f"crm_2d_rk3_nz{nz_test}", cands, lambda: _run_rk3(False, True, False), dev=dev, atol=1.0e-4, rtol=1.0e-5,
            default_label=def_lbl,
        )
        flags_out[flag_key] = bool(info["meta"].get("smem", False))
        if nz_test == 48 and dev.type == "cuda":
            flags_out["crm_rk3_l2_cap_cuda"] = bool(info["meta"].get("l2cap", False))
        if nz_test == 64 and dev.type == "mps":
            flags_out["crm_rk3_unthrottled_mps"] = bool(info["meta"].get("unthrottled", True))
        infos[f"crm_2d_rk3_nz{nz_test}"] = info

    # Probe crm_2d_fct_simd_quad vs crm_2d_fct_simd_quad_smem at production-scale nx
    nz_f, n_col_f, nx_f = 48, n_col_p, nx_p
    sh_f = (nz_f, n_col_f, 1, nx_f)
    qs = [torch.rand(sh_f, device=dev) * 0.01 for _ in range(4)]
    rho_f = torch.ones(sh_f, device=dev)
    fx_f = torch.randn(sh_f, device=dev) * 2.0
    fy_f = torch.zeros(sh_f, device=dev)
    fz_f = torch.randn((nz_f + 1, n_col_f, 1, nx_f), device=dev) * 0.3
    fz_f[0].zero_()
    fz_f[-1].zero_()
    dz_f = torch.full((nz_f, n_col_f, 1, 1), 300.0, device=dev)

    def _run_fct(use_smem: bool) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {}, "flags": {"use_crm_fct_smem": bool(use_smem)}}):
            return run_crm_fct_quad_metal(
                lib, qs[0], qs[1], qs[2], qs[3], rho_f, rho_f, fx_f, fy_f, fz_f, 4000.0, 4000.0, dz_f, 20.0,
            )

    _, f_info = _bench_candidates(
        "crm_2d_fct_quad",
        [
            ("reg_simd", lambda: _run_fct(False), {"smem": False}),
            ("smem_simd", lambda: _run_fct(True), {"smem": True}),
        ],
        lambda: _run_fct(False),
        dev=dev,
        atol=1.0e-5,
        rtol=1.0e-5,
        default_label=("smem_simd" if dev.type == "cuda" else "reg_simd"),
    )
    flags_out["use_crm_fct_smem"] = bool(f_info["meta"].get("smem", dev.type == "cuda"))
    infos["crm_2d_fct_quad"] = f_info

    # Probe crm_2d_fct_simd_11_48 across multi-warp group_size=(32,64,128,256) vs smem (11 tracers, 6-class MP)
    nz_11 = 46
    n_col_11 = 640 if hw_device_mem_gb >= 16.0 else 128
    nx_11 = 32
    sh_11 = (nz_11, n_col_11, 1, nx_11)
    qs11 = tuple(torch.rand(sh_11, device=dev) * 0.01 for _ in range(11))
    rho_11 = torch.ones(sh_11, device=dev)
    fx_11 = torch.randn(sh_11, device=dev) * 2.0
    fy_11 = torch.zeros(sh_11, device=dev)
    fz_11 = torch.randn((nz_11 + 1, n_col_11, 1, nx_11), device=dev) * 0.3
    fz_11[0].zero_()
    fz_11[-1].zero_()
    dz_11 = torch.full((nz_11, n_col_11, 1, 1), 300.0, device=dev)

    def _run_fct11(use_smem: bool, gs: int) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {"crm_2d_fct_11": int(gs)}, "flags": {"use_crm_fct_11_smem": bool(use_smem)}}):
            return run_crm_fct_multi_metal(
                lib, qs11, rho_11, rho_11, fx_11, fy_11, fz_11, 4000.0, 4000.0, dz_11, 20.0,
            )

    _, f11_info = _bench_candidates(
        "crm_2d_fct_11",
        [
            ("reg_gs32", lambda: _run_fct11(False, 32), {"smem": False, "gs": 32}),
            ("reg_gs64", lambda: _run_fct11(False, 64), {"smem": False, "gs": 64}),
            ("reg_gs128", lambda: _run_fct11(False, 128), {"smem": False, "gs": 128}),
            ("reg_gs256", lambda: _run_fct11(False, 256), {"smem": False, "gs": 256}),
            ("smem_gs32", lambda: _run_fct11(True, 32), {"smem": True, "gs": 32}),
        ],
        lambda: _run_fct11(False, 32),
        dev=dev,
        atol=1.0e-5,
        rtol=1.0e-5,
        warmup=2,
        iters=5,
        max_probe_s=3.0,
        default_label="reg_gs128",
    )
    flags_out["use_crm_fct_11_smem"] = bool(f11_info["meta"].get("smem", False))
    bs_out["crm_2d_fct_11"] = int(f11_info["meta"].get("gs", 128))
    infos["crm_2d_fct_11"] = f11_info
    return flags_out, bs_out, infos


def _probe_ogcm_dynamics(dev: torch.device) -> tuple[dict[str, int], dict[str, Any]]:
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.kernels_physics import run_ogcm_barotropic_rk3_metal, run_ogcm_multi_vdiff_metal
    from aoba.kernels import _get_gpu_lib, dispatch_ogcm_bgrid_rk3_stage_metal

    lib = _get_gpu_lib(dev)
    mesh = build_scvt_mesh(glevel=3, device=dev)
    nc = int(mesh.n_cells)
    ne = int(mesh.n_edges)
    nv = int(mesh.n_verts)
    nzo = 32
    is_ocn_c = (mesh.lon_cell < 1.2).to(torch.float32)
    wet_c = is_ocn_c.unsqueeze(0).expand(nzo, nc).contiguous()
    wet_e = (is_ocn_c[mesh.cells_on_edge[:, 0]] * is_ocn_c[mesh.cells_on_edge[:, 1]]).unsqueeze(0).expand(nzo, ne).contiguous()

    # 1. ogcm_multi_vdiff_col
    q_arr = torch.ones((4, nzo, nc), device=dev, dtype=torch.float32) * 300.0
    qc_arr = torch.zeros_like(q_arr)
    c_dif = torch.full((nzo - 1, nc), 1.0e-3, device=dev, dtype=torch.float32)
    h_eff = torch.full((nzo, nc), 50.0, device=dev, dtype=torch.float32)

    def _run_vdiff(gs: int) -> tuple[torch.Tensor, torch.Tensor]:
        with override_autotune_config({"block_sizes": {"ogcm_multi_vdiff_col": gs}, "flags": {}}):
            return run_ogcm_multi_vdiff_metal(lib, q_arr.clone(), qc_arr.clone(), c_dif, h_eff, wet_c, 0)

    _, v_info = _bench_candidates(
        "ogcm_multi_vdiff_col",
        [(f"gs_{gs}", (lambda g=gs: _run_vdiff(g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_vdiff(128),
        dev=dev,
        atol=1.0e-4,
        rtol=1.0e-5,
        default_label="gs_128",
    )

    # 2. ogcm_bt_vel_edge / ogcm_bt_eta_cell
    u_bt = torch.zeros(ne, device=dev)
    eta_bt = torch.zeros(nc, device=dev)
    f_b = torch.full((ne,), 1.0e-7, device=dev)
    g_inv = 1.0 / torch.clamp(mesh.dc_edge.to(torch.float32), min=100.0)
    hc_e = torch.full((ne,), 2000.0, device=dev)
    eoc_i = torch.clamp(mesh.edges_on_cell, min=0).to(torch.int32).contiguous()
    dw = (mesh.edge_sign_on_cell.to(torch.float32) * mesh.dv_edge[eoc_i.long()].to(torch.float32)) / mesh.area_cell.to(torch.float32).unsqueeze(-1)
    c0_i = mesh.cells_on_edge[:, 0].to(torch.int32).contiguous()
    c1_i = mesh.cells_on_edge[:, 1].to(torch.int32).contiguous()

    def _run_bt(gs: int) -> tuple[torch.Tensor, torch.Tensor]:
        with override_autotune_config({"block_sizes": {"ogcm_bt_vel_edge": gs, "ogcm_bt_eta_cell": gs}, "flags": {}}):
            return run_ogcm_barotropic_rk3_metal(
                lib, u_bt, eta_bt, f_b, g_inv, hc_e,
                wet_e[0], wet_c[0], c0_i, c1_i, eoc_i, dw, n_bt=4, dt_bt=15.0,
            )

    _, bt_info = _bench_candidates(
        "ogcm_bt_rk3",
        [(f"gs_{gs}", (lambda g=gs: _run_bt(g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_bt(256),
        dev=dev,
        atol=1.0e-5,
        rtol=1.0e-5,
        default_label="gs_256",
    )

    # 3. ogcm_bgrid_rk3_stage_vert
    u_v0 = torch.zeros((3, nzo, nv), device=dev)
    u_vs = torch.zeros((3, nzo, nv), device=dev)
    u_es = torch.zeros((nzo, ne), device=dev)
    f_fix = torch.full((3, nzo, nv), 1.0e-6, device=dev)
    is_bot_v = torch.zeros((nzo, nv), device=dev)

    def _run_bg(gs: int) -> torch.Tensor:
        with override_autotune_config({"block_sizes": {"ogcm_bgrid_rk3_stage_vert": gs}, "flags": {}}):
            out, _ = dispatch_ogcm_bgrid_rk3_stage_metal(
                mesh,
                u_vert_0=u_v0,
                u_vert_s=u_vs,
                u_edge_s=u_es,
                f_fixed_v=f_fix,
                is_bot_vf=is_bot_v,
                wet_ef=wet_e,
                rk_dt=150.0,
                r_rayleigh=0.0,
                need_lamb=False,
            )
            return out.clone()

    _, bg_info = _bench_candidates(
        "ogcm_bgrid_rk3_stage_vert",
        [(f"gs_{gs}", (lambda g=gs: _run_bg(g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_bg(256),
        dev=dev,
        atol=1.0e-5,
        rtol=1.0e-5,
        default_label="gs_256",
    )

    bs_out = {
        "ogcm_multi_vdiff_col": int(v_info["meta"].get("gs", 128)),
        "ogcm_bt_vel_edge": int(bt_info["meta"].get("gs", 256)),
        "ogcm_bt_eta_cell": int(bt_info["meta"].get("gs", 256)),
        "ogcm_bgrid_rk3_stage_vert": int(bg_info["meta"].get("gs", 256)),
    }
    return bs_out, {
        "ogcm_multi_vdiff_col": v_info,
        "ogcm_bt_rk3": bt_info,
        "ogcm_bgrid_rk3_stage_vert": bg_info,
    }


def _probe_rad_ckd_hd(dev: torch.device) -> tuple[int, dict[str, Any]]:
    from aoba.radiation_hd import compute_ckd_hd_radiation

    nz, m = 48, 256
    z_idx = torch.linspace(0.0, 1.0, nz, device=dev, dtype=torch.float32).unsqueeze(1)
    pres_c = (100000.0 * torch.exp(-4.5 * z_idx)).expand(nz, m).contiguous()
    pres_w = (101325.0 * torch.exp(-4.5 * torch.linspace(0.0, 1.0, nz + 1, device=dev).unsqueeze(1))).expand(nz + 1, m).contiguous()
    temp_c = (295.0 - 75.0 * z_idx).expand(nz, m).contiguous()
    temp_w = torch.full((nz + 1, m), 260.0, device=dev, dtype=torch.float32)
    dz_c = torch.full((nz, m), 450.0, device=dev, dtype=torch.float32)
    rho_d = torch.clamp(pres_c / (287.0 * temp_c), min=1.0e-3)
    qv = (0.014 * torch.exp(-5.0 * z_idx)).expand(nz, m).contiguous()
    qc = torch.zeros_like(qv)
    qc[6:12] = 1.5e-4
    qi = torch.zeros_like(qv)
    qi[18:24] = 4.0e-5
    t_sfc = torch.full((m,), 298.0, device=dev)
    alb_v = torch.full((m,), 0.08, device=dev)
    alb_n = torch.full((m,), 0.08, device=dev)
    mu0 = torch.full((m,), 0.65, device=dev)
    s_toa = torch.full((m,), 1361.0, device=dev)

    def _run_with(gs: int) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {"rad_ckd_hd_col": gs}, "flags": {}}):
            ro = compute_ckd_hd_radiation(
                pres_c, pres_w, temp_c, temp_w, dz_c, rho_d, qv, qc, qi,
                t_sfc, alb_v, alb_n, mu0, s_toa,
            )
        return (ro.q_rad_net, ro.toa_olr, ro.toa_asr)

    cands = [(f"gs_{gs}", (lambda g=gs: _run_with(g)), {"gs": gs}) for gs in (64, 128, 256)]
    _, info = _bench_candidates(
        "rad_ckd_hd_col", cands, lambda: _run_with(128), dev=dev, atol=1.0e-4, rtol=1.0e-4,
        warmup=2, iters=5, max_probe_s=2.0, default_label="gs_128",
    )
    return int(info["meta"].get("gs", 128)), info


def _probe_microphysics_6c(dev: torch.device) -> tuple[int, dict[str, Any]]:
    from aoba.microphysics_6class import step_microphysics_six_class_2m

    nz, n_col, ny, nx = 48, 256, 1, 4
    sh = (nz, n_col, ny, nx)
    z_idx = torch.linspace(0.0, 1.0, nz, device=dev).view(nz, 1, 1, 1)
    rho_d = (1.15 * torch.exp(-3.0 * z_idx)).expand(sh).contiguous()
    thm = (295.0 + 90.0 * z_idx).expand(sh).contiguous()
    qv = (0.011 * torch.exp(-4.0 * z_idx)).expand(sh).contiguous()
    qc = torch.full(sh, 2.0e-4, device=dev)
    qi = torch.full(sh, 5.0e-5, device=dev)
    qr = torch.full(sh, 5.0e-5, device=dev)
    qs = torch.full(sh, 2.0e-5, device=dev)
    qg = torch.zeros(sh, device=dev)
    nc = torch.full(sh, 8.0e7, device=dev)
    ni = torch.full(sh, 1.0e4, device=dev)
    nr = torch.full(sh, 1.0e3, device=dev)
    ns = torch.full(sh, 1.0e3, device=dev)
    ng = torch.zeros(sh, device=dev)
    dz_c = torch.full((nz,), 400.0, device=dev)

    def _run_with(gs: int) -> tuple[torch.Tensor, ...]:
        with override_autotune_config({"block_sizes": {"microphysics_6class_col": gs}, "flags": {}}):
            res = step_microphysics_six_class_2m(
                rho_d, thm, qv, qc, qi, qr, qs, qg, nc, ni, nr, ns, ng, dz_c, dt=20.0,
            )
        return (res[0], res[1], res[12], res[13])

    cands = [(f"gs_{gs}", (lambda g=gs: _run_with(g)), {"gs": gs}) for gs in (64, 128, 256)]
    _, info = _bench_candidates(
        "microphysics_6class_col", cands, lambda: _run_with(128), dev=dev, atol=1.0e-5, rtol=1.0e-4,
        warmup=2, iters=5, max_probe_s=2.0, default_label="gs_128",
    )
    return int(info["meta"].get("gs", 128)), info


def _probe_scvt_dynamics(dev: torch.device) -> tuple[dict[str, int], dict[str, Any]]:
    from aoba.scvt_dynamics import fct_advect_scvt_batch, init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.vertical_grid import build_vertical_grid

    mesh = build_scvt_mesh(glevel=4, device=dev)
    vgrid = build_vertical_grid(nz=48, z_top=60000.0, device=dev)
    st = init_global_hydrostatic_atmosphere(mesh, vgrid)
    nc = int(mesh.n_cells)
    q_b = torch.rand((16, 48, nc), device=dev, dtype=torch.float32) * 0.01
    m_h = st.rho_d * st.dz_c
    uh0 = torch.randn_like(st.u_edge) * 1.0e4
    om0 = torch.randn_like(st.w) * 0.05

    def _run_fct(gs: int) -> torch.Tensor:
        with override_autotune_config({
            "block_sizes": {
                "scvt_fct_thomas_prep": gs,
                "scvt_fct_cell_td": gs,
                "scvt_fct_bounds_ratios": gs,
                "scvt_fct_limit_apply": gs,
            },
            "flags": {},
        }):
            return fct_advect_scvt_batch(mesh, q_b, m_h, m_h, uh0, om0, dt=360.0)

    _, fct_info = _bench_candidates(
        "scvt_fct_advect",
        [(f"gs_{gs}", (lambda g=gs: _run_fct(g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_fct(128),
        dev=dev, atol=1.0e-5, rtol=1.0e-5, warmup=2, iters=5, max_probe_s=2.0, default_label="gs_128",
    )
    fct_gs = int(fct_info["meta"].get("gs", 128))

    rho0, thm0, ue0, w0 = st.rho_d.clone(), st.theta_m.clone(), st.u_edge.clone(), st.w.clone()
    du_e = torch.zeros_like(ue0)

    def _run_rk3(edge_gs: int, cell_gs: int) -> tuple[torch.Tensor, ...]:
        st.rho_d.copy_(rho0)
        st.theta_m.copy_(thm0)
        st.u_edge.copy_(ue0)
        st.w.copy_(w0)
        with override_autotune_config({
            "block_sizes": {"scvt_fast_edge": edge_gs, "scvt_fast_cell_hevi": cell_gs},
            "flags": {},
        }):
            uh, om = step_scvt_rk3_hevi(st, mesh, vgrid, dt_dyn=360.0, du_phys_edge=du_e)
        return (st.rho_d.clone(), st.theta_m.clone(), uh, om)

    _, edge_info = _bench_candidates(
        "scvt_fast_edge",
        [(f"gs_{gs}", (lambda g=gs: _run_rk3(g, 128)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_rk3(128, 128),
        dev=dev, atol=1.0e-4, rtol=1.0e-5, warmup=1, iters=4, max_probe_s=6.0, default_label="gs_128",
    )
    edge_gs = int(edge_info["meta"].get("gs", 128))

    _, cell_info = _bench_candidates(
        "scvt_fast_cell_hevi",
        [(f"gs_{gs}", (lambda g=gs: _run_rk3(edge_gs, g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_rk3(edge_gs, 128),
        dev=dev, atol=1.0e-4, rtol=1.0e-5, warmup=1, iters=4, max_probe_s=6.0, default_label="gs_128",
    )
    cell_gs = int(cell_info["meta"].get("gs", 128))

    bs_out = {
        "scvt_fct_thomas_prep": fct_gs,
        "scvt_fct_cell_td": fct_gs,
        "scvt_fct_bounds_ratios": fct_gs,
        "scvt_fct_limit_apply": fct_gs,
        "scvt_fast_edge": edge_gs,
        "scvt_fast_cell_hevi": cell_gs,
    }
    return bs_out, {
        "scvt_fct_advect": fct_info,
        "scvt_fast_edge": edge_info,
        "scvt_fast_cell_hevi": cell_info,
    }


def _probe_scvt_hevi_stack(dev: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.vertical_grid import build_vertical_grid

    mesh = build_scvt_mesh(glevel=5, device=dev)
    vgrid = build_vertical_grid(nz=48, z_top=60000.0, device=dev)
    st = init_global_hydrostatic_atmosphere(mesh, vgrid)
    rho0, thm0, ue0, w0 = st.rho_d.clone(), st.theta_m.clone(), st.u_edge.clone(), st.w.clone()
    du_e = torch.zeros_like(ue0)

    def _run_l2(use_l2: bool) -> tuple[torch.Tensor, ...]:
        st.rho_d.copy_(rho0)
        st.theta_m.copy_(thm0)
        st.u_edge.copy_(ue0)
        st.w.copy_(w0)
        with override_autotune_config({
            "block_sizes": {},
            "flags": {"use_scvt_hevi_l2_stack": bool(use_l2)},
        }):
            uh, om = step_scvt_rk3_hevi(st, mesh, vgrid, dt_dyn=360.0, du_phys_edge=du_e)
        return (st.rho_d.clone(), st.theta_m.clone(), st.u_edge.clone(), uh, om)

    _, info = _bench_candidates(
        "scvt_hevi_l2_stack",
        [
            ("stack_768B", lambda: _run_l2(False), {"use_l2": False}),
            ("l2_256B", lambda: _run_l2(True), {"use_l2": True}),
        ],
        lambda: _run_l2(False),
        dev=dev, atol=1.0e-5, rtol=1.0e-6, warmup=2, iters=6, max_probe_s=6.0,
        default_label="stack_768B", min_gain_frac=0.02,
    )
    use_l2 = bool(info["meta"].get("use_l2", False))
    return {"use_scvt_hevi_l2_stack": use_l2}, {"scvt_hevi_l2_stack": info}


def _probe_ocean_wave_and_seaice(dev: torch.device) -> tuple[dict[str, int], dict[str, Any]]:
    from aoba.kernels import dispatch_ocean_wave_swell_metal, dispatch_seaice_itd_advect_tend_metal
    from aoba.scvt_mesh import build_scvt_mesh

    mesh = build_scvt_mesh(glevel=5, device=dev)
    nc, ne = int(mesh.n_cells), int(mesh.n_edges)
    is_ocn_f = (mesh.lon_cell < 1.2).to(torch.float32)
    ocn_c_idx = torch.nonzero(is_ocn_f > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
    n_ocn_c = int(ocn_c_idx.numel())
    eoc_i32 = torch.clamp(mesh.edges_on_cell, min=0).to(torch.int32).contiguous()
    nb_c0 = mesh.cells_on_edge[eoc_i32.long(), 0]
    nb_c1 = mesh.cells_on_edge[eoc_i32.long(), 1]
    cid = torch.arange(nc, device=dev).unsqueeze(1)
    nb_c_i32 = torch.where(nb_c0 == cid, nb_c1, nb_c0).to(torch.int32).contiguous()
    active_eoc = (mesh.edge_sign_on_cell != 0.0).to(torch.float32).contiguous()
    inv_area_c = (1.0 / torch.clamp(mesh.area_cell.to(torch.float32), min=1.0)).contiguous()

    e_init = torch.full((nc,), 1.5, device=dev, dtype=torch.float32)
    p_init = torch.full((nc,), 8.0, device=dev, dtype=torch.float32)
    open_f = is_ocn_f.clone()
    coeff_e = torch.full((ne,), 12.0, device=dev, dtype=torch.float32)

    def _run_wave(gs: int) -> tuple[torch.Tensor, torch.Tensor]:
        with override_autotune_config({"block_sizes": {"ocean_wave_swell_step": gs}, "flags": {}}):
            return dispatch_ocean_wave_swell_metal(
                e_init=e_init, p_init=p_init, open_f=open_f, coeff_e=coeff_e,
                is_ocn_f=is_ocn_f, eoc_i32=eoc_i32, nb_c_i32=nb_c_i32,
                active_eoc=active_eoc, inv_area_c=inv_area_c, n_sub=4,
                ocn_c_idx=ocn_c_idx, n_ocn_c=n_ocn_c,
            )

    _, wave_info = _bench_candidates(
        "ocean_wave_swell_step",
        [(f"gs_{gs}", (lambda g=gs: _run_wave(g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_wave(256),
        dev=dev, atol=1.0e-5, rtol=1.0e-5, warmup=2, iters=5, max_probe_s=1.8, default_label="gs_256",
    )

    q_itd = torch.rand((15, nc), device=dev, dtype=torch.float32)
    div_w = (mesh.edge_sign_on_cell.to(torch.float32) * mesh.dv_edge[eoc_i32.long()].to(torch.float32)) / torch.clamp(mesh.area_cell.to(torch.float32).unsqueeze(-1), min=1.0)
    u_ice_e = torch.randn((ne,), device=dev, dtype=torch.float32) * 0.1
    diff_w = torch.full((ne,), 0.02, device=dev, dtype=torch.float32)

    def _run_itd(gs: int) -> torch.Tensor:
        with override_autotune_config({"block_sizes": {"seaice_itd_advect_tend": gs}, "flags": {}}):
            return dispatch_seaice_itd_advect_tend_metal(
                q_in=q_itd, is_ocn_f=is_ocn_f, eoc_i32=eoc_i32, nb_c_i32=nb_c_i32,
                div_w=div_w, u_ice_e=u_ice_e, diff_w=diff_w,
                ocn_c_idx=ocn_c_idx, n_ocn_c=n_ocn_c,
            )

    _, itd_info = _bench_candidates(
        "seaice_itd_advect_tend",
        [(f"gs_{gs}", (lambda g=gs: _run_itd(g)), {"gs": gs}) for gs in (64, 128, 256)],
        lambda: _run_itd(256),
        dev=dev, atol=1.0e-5, rtol=1.0e-5, warmup=2, iters=5, max_probe_s=1.8, default_label="gs_256",
    )

    return {
        "ocean_wave_swell_step": int(wave_info["meta"].get("gs", 256)),
        "seaice_itd_advect_tend": int(itd_info["meta"].get("gs", 256)),
    }, {
        "ocean_wave_swell_step": wave_info,
        "seaice_itd_advect_tend": itd_info,
    }


def _probe_kahan_add(dev: torch.device) -> tuple[int, dict[str, Any]]:
    from aoba.kernels import dispatch_kahan_add_metal

    n = 262144
    val = torch.full((n,), 285.0, device=dev, dtype=torch.float32)
    delta = torch.full((n,), 1.0e-6, device=dev, dtype=torch.float32)
    comp = torch.zeros((n,), device=dev, dtype=torch.float32)

    def _run_with(gs: int) -> tuple[torch.Tensor, torch.Tensor]:
        with override_autotune_config({"block_sizes": {"kahan_add_elem": gs}, "flags": {}}):
            return dispatch_kahan_add_metal(val, delta, comp)

    _, info = _bench_candidates(
        "kahan_add_elem",
        [(f"gs_{gs}", (lambda g=gs: _run_with(g)), {"gs": gs}) for gs in (128, 256, 512)],
        lambda: _run_with(256),
        dev=dev, atol=1.0e-7, rtol=1.0e-7, warmup=2, iters=7, max_probe_s=1.2, default_label="gs_256",
    )
    return int(info["meta"].get("gs", 256)), info


def _probe_cuda_streams(dev: torch.device, hw_device_mem_gb: float = 16.0) -> tuple[bool, dict[str, Any]]:
    """Measure whether concurrent CUDA stream overlap outperforms sequential HBM execution."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False, {"selected": "disabled", "reason": "non_cuda"}

    aux = torch.cuda.Stream(device=dev)
    n_c = 40962 if hw_device_mem_gb >= 16.0 else 10242
    n_e = 163842 if hw_device_mem_gb >= 16.0 else 40962
    a0 = torch.randn((64, n_c), device=dev, dtype=torch.float32)
    a1 = torch.randn((64, n_c), device=dev, dtype=torch.float32)
    out_a = torch.empty_like(a0)
    b0 = torch.randn((64, n_e), device=dev, dtype=torch.float32)
    b1 = torch.randn((64, n_e), device=dev, dtype=torch.float32)
    out_b = torch.empty_like(b0)
    default_s = torch.cuda.current_stream(dev)

    def _run_seq() -> None:
        for _ in range(4):
            torch.mul(a0, a1, out=out_a)
            out_a.add_(a0)
            torch.mul(b0, b1, out=out_b)
            out_b.add_(b0)

    def _run_conc() -> None:
        aux.wait_stream(default_s)
        for _ in range(4):
            torch.mul(b0, b1, out=out_b)
            out_b.add_(b0)
        with torch.cuda.stream(aux):
            for _ in range(4):
                torch.mul(a0, a1, out=out_a)
                out_a.add_(a0)
        default_s.wait_stream(aux)

    for _ in range(3):
        _run_seq()
        _run_conc()
    torch.cuda.synchronize(dev)

    t_seq_ms: list[float] = []
    t_conc_ms: list[float] = []
    for _ in range(10):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        _run_seq()
        e1.record()
        e1.synchronize()
        t_seq_ms.append(float(e0.elapsed_time(e1)))

        e0.record()
        _run_conc()
        e1.record()
        e1.synchronize()
        t_conc_ms.append(float(e0.elapsed_time(e1)))

    med_seq = sorted(t_seq_ms)[len(t_seq_ms) // 2]
    med_conc = sorted(t_conc_ms)[len(t_conc_ms) // 2]
    enable = bool(med_conc < 0.98 * med_seq)
    return enable, {
        "selected": "enabled" if enable else "disabled",
        "seq_ms": round(med_seq, 4),
        "conc_ms": round(med_conc, 4),
    }


def _probe_ossp_backend(dev: torch.device, hw_device_mem_gb: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Benchmark representative OSSP residual Linear+LayerNorm+SiLU MLP inference in fp32 / bf16 with parity check.

    IEEE float16 is intentionally excluded because its narrow dynamic range and LayerNorm/SiLU autocast
    rounding error can corrupt physical ESM emulator residuals on consumer GPUs (e.g. Apple7 MPS).
    """
    torch.manual_seed(11)
    d_in, h_dim, d_out = 640, 192, 512
    in_proj = torch.nn.Linear(d_in, h_dim).to(dev)
    norm1 = torch.nn.LayerNorm(h_dim).to(dev)
    fc1 = torch.nn.Linear(h_dim, h_dim).to(dev)
    fc2 = torch.nn.Linear(h_dim, h_dim).to(dev)
    head = torch.nn.Linear(h_dim, d_out).to(dev)
    for m_sub in (in_proj, norm1, fc1, fc2, head):
        m_sub.eval()
    batch_ossp = 4096 if hw_device_mem_gb >= 24.0 else 512
    x = torch.randn((batch_ossp, d_in), device=dev, dtype=torch.float32)

    @torch.no_grad()
    def _run_amp(amp_mode: str) -> torch.Tensor:
        def _fwd() -> torch.Tensor:
            h = torch.nn.functional.silu(in_proj(x))
            h = h + fc2(torch.nn.functional.silu(fc1(norm1(h))))
            return head(h)

        if amp_mode == "fp32":
            return _fwd()
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
            return _fwd().float()

    from aoba.crm_self_distill import _can_use_bf16_amp

    cands: list[tuple[str, Callable[[], Any], dict[str, Any]]] = [
        ("fp32", lambda: _run_amp("fp32"), {"amp": "fp32"}),
    ]
    if _can_use_bf16_amp(dev):
        cands.append(("bf16", lambda: _run_amp("bf16"), {"amp": "bf16"}))

    _, amp_info = _bench_candidates(
        "ossp_amp_dtype",
        cands,
        lambda: _run_amp("fp32"),
        dev=dev,
        atol=5.0e-3,
        rtol=2.5e-2,
        warmup=3,
        iters=9,
        default_label=("bf16" if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"),
    )
    selected_amp = str(amp_info["meta"].get("amp", "fp32"))
    use_streams, stream_info = _probe_cuda_streams(dev, hw_device_mem_gb)
    # Keep chunk memory fraction conservative on <= 16 GB laptops, slightly higher on >= 32 GB GPUs
    chunk_mem_frac = 0.50 if hw_device_mem_gb >= 32.0 else 0.45
    flags_out: dict[str, Any] = {
        "ossp_amp_dtype": selected_amp,
        "allow_tf32": bool(dev.type == "cuda"),
        "enable_cuda_graph": bool(dev.type == "cuda"),
        "enable_cuda_streams": bool(dev.type == "cuda" or use_streams),
        "enable_torch_compile": bool(dev.type == "cuda"),
        "chunk_mem_frac": chunk_mem_frac,
    }
    return flags_out, {"ossp_amp_dtype": amp_info, "cuda_streams": stream_info}


def run_autotune(
    device: torch.device | str | int | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run parity-verified microbenchmarks across AOBA's core GPU operators and save JSON.

    If a valid schema-matching cache file already exists and `force=False`, returns it
    immediately without re-benchmarking.
    """
    dev = _normalize_device(device)
    hw = detect_hardware_profile(dev)
    hw_key = get_hardware_key(dev)

    if not force:
        existing = load_autotune_config(dev, reload=True)
        if existing is not None:
            if verbose:
                print(f"[AOBA Autotune] Using cached profile: {get_autotune_path(dev)}", flush=True)
            return existing

    if verbose:
        print(f"[AOBA Autotune] Probing {hw_key} ({hw.chip_name}, backend={dev.type}) ...", flush=True)

    t_all0 = time.perf_counter()
    block_sizes: dict[str, int] = dict(_DEFAULT_BLOCK_SIZE_MAP)
    flags: dict[str, Any] = {
        "ossp_amp_dtype": "bf16" if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32",
        "allow_tf32": bool(dev.type == "cuda"),
        "enable_cuda_graph": bool(dev.type == "cuda"),
        "enable_cuda_streams": bool(dev.type == "cuda"),
        "enable_torch_compile": bool(dev.type == "cuda"),
        "use_crm_rk3_smem_48": bool(dev.type == "cuda"),
        "use_crm_rk3_smem_64": bool(dev.type == "cuda"),
        "crm_rk3_l2_cap_cuda": False,
        "use_crm_fct_smem": bool(dev.type == "cuda"),
        "use_crm_fct_11_smem": False,
        "use_scvt_hevi_l2_stack": False,
        "crm_rk3_unthrottled_mps": True,
        "chunk_mem_frac": 0.50 if hw.device_mem_gb >= 32.0 else 0.45,
    }
    probes: dict[str, Any] = {}

    if dev.type in ("mps", "cuda"):
        from aoba.kernels import _get_gpu_lib

        if _get_gpu_lib(dev) is not None:
            for pname, probe_fn in (
                ("rad_ckd_col", lambda: ("bs", "rad_ckd_col", _probe_rad_ckd(dev))),
                ("rad_ckd_hd_col", lambda: ("bs", "rad_ckd_hd_col", _probe_rad_ckd_hd(dev))),
                ("crm_microphysics_2m_col", lambda: ("bs", "crm_microphysics_2m_col", _probe_microphysics_2m(dev))),
                ("microphysics_6class_col", lambda: ("bs", "microphysics_6class_col", _probe_microphysics_6c(dev))),
                ("crm_mynn_col", lambda: ("bs", "crm_mynn_col", _probe_mynn(dev))),
                ("crm_2d_rk3_and_fct", lambda: ("flags_and_bs", None, _probe_crm_2d_rk3_and_fct(dev, hw.device_mem_gb))),
                ("scvt_dynamics", lambda: ("bs_dict", None, _probe_scvt_dynamics(dev))),
                ("scvt_hevi_l2_stack", lambda: ("flags", None, _probe_scvt_hevi_stack(dev))),
                ("ogcm_dynamics", lambda: ("bs_dict", None, _probe_ogcm_dynamics(dev))),
                ("ocean_wave_and_seaice", lambda: ("bs_dict", None, _probe_ocean_wave_and_seaice(dev))),
                ("kahan_add_elem", lambda: ("bs", "kahan_add_elem", _probe_kahan_add(dev))),
            ):
                try:
                    kind, bkey, res = probe_fn()
                    if kind == "bs" and bkey is not None:
                        val, pinfo = res
                        block_sizes[bkey] = int(val)
                        probes[bkey] = pinfo
                    elif kind == "bs_dict":
                        val, pinfo = res
                        block_sizes.update(val)
                        probes.update(pinfo)
                    elif kind == "flags":
                        val, pinfo = res
                        flags.update(val)
                        probes.update(pinfo)
                    elif kind == "flags_and_bs":
                        f_val, bs_val, pinfo = res
                        flags.update(f_val)
                        block_sizes.update(bs_val)
                        probes.update(pinfo)
                except Exception as exc:
                    probes[f"{pname}_error"] = f"{type(exc).__name__}: {exc}"

    ossp_flags, ossp_infos = _probe_ossp_backend(dev, hw.device_mem_gb)
    flags.update(ossp_flags)
    probes.update(ossp_infos)

    elapsed_s = round(time.perf_counter() - t_all0, 2)
    cfg: dict[str, Any] = {
        "schema_version": AUTOTUNE_SCHEMA_VERSION,
        "hardware_key": hw_key,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "hardware_profile": hw.to_dict(),
        "block_sizes": block_sizes,
        "flags": flags,
        "probes": probes,
    }
    out_path = save_autotune_config(cfg, dev)
    if verbose:
        print(format_autotune_summary(cfg), flush=True)
        print(f"[AOBA Autotune] Saved profile to {out_path} in {elapsed_s:.2f} s", flush=True)
    return cfg


def format_autotune_summary(cfg: dict[str, Any]) -> str:
    """Format a compact multi-line human-readable summary of autotuned hardware settings."""
    hw = cfg.get("hardware_profile", {})
    lines = [
        f"=== AOBA Autotune Summary ({cfg.get('hardware_key', 'unknown')}) ===",
        f"  Device: {hw.get('chip_name', '?')} | backend={hw.get('backend', '?')} | "
        f"cores={hw.get('gpu_cores', 0)} | mem={hw.get('device_mem_gb', '?')} GB | "
        f"elapsed={cfg.get('elapsed_s', '?')}s",
        "  Tuned 1D Block Sizes:",
    ]
    bs = cfg.get("block_sizes", {})
    for k in sorted(bs):
        p = cfg.get("probes", {}).get(k, {})
        ms_str = f" ({p['best_ms']} ms)" if isinstance(p, dict) and p.get("best_ms") is not None else ""
        lines.append(f"    - {k:<28s}: {bs[k]}{ms_str}")
    lines.append("  Tuned Backend & Kernel Variant Flags:")
    fl = cfg.get("flags", {})
    for k in sorted(fl):
        lines.append(f"    - {k:<28s}: {fl[k]}")
    return "\n".join(lines)
