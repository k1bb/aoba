"""Hardware backend selection, data directory discovery, and output directory management.

References
----------
- Repository I/O specification: Zarr v3 native output in ~/aoba_outputs; local protected
  boundary/validation datasets in <repo>/data (Hirt & Rexer, 2015; Beck et al., 2018).
"""

from __future__ import annotations

import fcntl
import gc
import itertools
import math
import os
import platform
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any
import urllib.request
import uuid
import torch


EARTH2014_BASE_URL = "https://ddfe.curtin.edu.au/models/Earth2014/data_5min/topo_grids"
EARTH2014_5MIN_BYTES = 2160 * 4320 * 2  # 18,662,400 bytes (>i2 global 5-arc-min grid)
EARTH2014_REQUIRED_LAYERS = ("SUR2014", "ICE2014", "TBI2014", "BED2014")
SOILGRIDS_5KM_BASE_URL = "https://files.isric.org/soilgrids/latest/data_aggregated/5000m"
SOILGRIDS_DEPTHS: tuple[str, ...] = ("0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm", "100-200cm")
SOIL_TEXTURE_ZARR_NAME = "soilgrids_v2_5layer_6min.zarr"


def resolve_device_index(device: torch.device | torch.Tensor | str | int | None = None) -> int:
    """Resolve explicit device index (or current CUDA device index when unindexed)."""
    if device is None:
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    if isinstance(device, int):
        return int(device)
    if isinstance(device, torch.Tensor):
        device = device.device
    elif isinstance(device, str):
        device = torch.device(device)
    if device.index is not None:
        return int(device.index)
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def global_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce `tensor` across ranks via `torch.distributed.all_reduce` when initialized (no-op otherwise)."""
    if (
        hasattr(torch, "distributed")
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        out = tensor.clone()
        torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM)
        return out
    return tensor


def get_device(preferred: str | None = None) -> torch.device:
    """Return the optimal Float32 compute device (CUDA -> MPS -> CPU)."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize_device(device: torch.device | str | None = None) -> None:
    """Synchronize asynchronous GPU streams cleanly on CUDA or Apple Silicon MPS."""
    dev = torch.device(device) if device is not None else get_device()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def get_output_dir(run_name: str | None = None) -> Path:
    """Return the default local output directory path."""
    base = Path(os.environ.get("AOBA_OUTPUT_DIR", Path.home() / "aoba_outputs")).expanduser()
    target = base / run_name if run_name else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_data_dir() -> Path:
    """Return path to local boundary and validation datasets."""
    if "AOBA_DATA_DIR" in os.environ:
        return Path(os.environ["AOBA_DATA_DIR"]).expanduser()
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").is_file() or (repo_root / "data").is_dir():
        return repo_root / "data"
    return Path.home() / ".cache" / "aoba" / "data"


def get_cache_dir(subdir: str | None = None) -> Path:
    """Return user-writable cache directory (override via `AOBA_CACHE_DIR`)."""
    base = Path(os.environ.get("AOBA_CACHE_DIR", Path.home() / ".cache" / "aoba")).expanduser()
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def _has_all_earth2014_layers(d: Path) -> bool:
    return d.is_dir() and all((d / f"Earth2014.{layer}.5min.geod.bin").is_file() for layer in EARTH2014_REQUIRED_LAYERS)


def resolve_earth2014_dir(earth2014_dir: str | Path | None = None) -> Path:
    """Resolve `earth2014_dir` cleanly relative to repo root / `AOBA_DATA_DIR`."""
    default_dir = get_data_dir() / "boundary" / "earth2014_5min"
    if earth2014_dir is None or str(earth2014_dir).strip() == "":
        return default_dir
    p = Path(earth2014_dir).expanduser()
    if p.is_absolute() or _has_all_earth2014_layers(p):
        return p
    repo_rel = Path(__file__).resolve().parents[2] / p
    if _has_all_earth2014_layers(repo_rel):
        return repo_rel
    if str(p) == "data/boundary/earth2014_5min":
        if _has_all_earth2014_layers(default_dir) or os.environ.get("AOBA_DATA_DIR", "").strip() != "":
            return default_dir
        return repo_rel
    return default_dir


def _download_file(url: str, dst: Path, *, prefer_wget: bool = False, expected_bytes: int | None = EARTH2014_5MIN_BYTES, min_bytes: int = 1024, tiff_magic: bool = False) -> None:
    """Download `url` to `dst` atomically via process-unique `.part` file + `fcntl.flock` lock."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst.with_name(f".{dst.name}.lock")
    def _is_valid(path: Path) -> bool:
        if not path.is_file():
            return False
        sz = path.stat().st_size
        if expected_bytes is not None and sz != expected_bytes:
            return False
        if sz < min_bytes:
            return False
        if tiff_magic:
            with open(path, "rb") as tf:
                hdr = tf.read(4)
            return hdr in (b"II*\x00", b"MM\x00*")
        return True

    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        if _is_valid(dst):
            return
        tmp = dst.with_name(f".{dst.name}.part.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            if prefer_wget and shutil.which("wget"):
                subprocess.run(["wget", "-q", "--show-progress", "-O", str(tmp), url], check=True)
            else:
                try:
                    with urllib.request.urlopen(url, timeout=120.0) as resp, open(tmp, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 256)
                            if not chunk:
                                break
                            f.write(chunk)
                except Exception:
                    if shutil.which("wget"):
                        subprocess.run(["wget", "-q", "-O", str(tmp), url], check=True)
                    elif shutil.which("curl"):
                        subprocess.run(["curl", "-fsSL", "-o", str(tmp), url], check=True)
                    else:
                        raise

            if not _is_valid(tmp):
                got = tmp.stat().st_size if tmp.is_file() else 0
                if expected_bytes is not None:
                    raise RuntimeError(f"Downloaded size mismatch for {dst.name}: got {got} bytes, expected {expected_bytes}")
                raise RuntimeError(f"Downloaded file validation failed for {dst.name} (bytes={got}, tiff_magic={tiff_magic})")
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)


def _has_soil_texture_zarr(d: Path) -> bool:
    zp = d / SOIL_TEXTURE_ZARR_NAME
    return (
        zp.is_dir()
        and (zp / "_COMPLETE").is_file()
        and (zp / "sand_gkg" / "zarr.json").is_file()
        and (zp / "clay_gkg" / "zarr.json").is_file()
    )


def resolve_soil_texture_dir(soil_texture_dir: str | Path | None = None) -> Path:
    """Resolve `soil_texture_dir` cleanly relative to repo root / `AOBA_DATA_DIR`."""
    default_dir = get_data_dir() / "boundary" / "soil_texture"
    if soil_texture_dir is None or str(soil_texture_dir).strip() == "":
        return default_dir
    p = Path(soil_texture_dir).expanduser()
    if p.is_absolute() or _has_soil_texture_zarr(p):
        return p
    repo_rel = Path(__file__).resolve().parents[2] / p
    if _has_soil_texture_zarr(repo_rel):
        return repo_rel
    if str(p) == "data/boundary/soil_texture":
        if _has_soil_texture_zarr(default_dir) or os.environ.get("AOBA_DATA_DIR", "").strip() != "":
            return default_dir
        return repo_rel
    return default_dir


def ensure_soil_texture_data(
    soil_texture_dir: str | Path | None = None,
    *,
    auto_download: bool = True,
    prefer_wget: bool = False,
    verbose: bool = True,
) -> Path:
    """Verify ISRIC SoilGrids v2.0 5-layer Zarr v3 cache, downloading 5000 m GeoTIFFs on first use."""
    target_dir = resolve_soil_texture_dir(soil_texture_dir)
    if _has_soil_texture_zarr(target_dir):
        return target_dir
    if not auto_download or os.environ.get("AOBA_NO_AUTO_DOWNLOAD") == "1":
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / f".{SOIL_TEXTURE_ZARR_NAME}.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        if _has_soil_texture_zarr(target_dir):
            return target_dir
        raw_dir = target_dir / "raw_5000m"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for var in ("sand", "clay"):
            for depth in SOILGRIDS_DEPTHS:
                fname = f"{var}_{depth}_mean_5000.tif"
                url = f"{SOILGRIDS_5KM_BASE_URL}/{var}/{fname}"
                dst = raw_dir / fname
                if not (dst.is_file() and dst.stat().st_size > 1_000_000):
                    if verbose:
                        print(f"[AOBA Setup] Downloading ISRIC SoilGrids v2.0 {fname} ...", flush=True)
                    _download_file(
                        url, dst, prefer_wget=prefer_wget,
                        expected_bytes=None, min_bytes=1_000_000, tiff_magic=True,
                    )
        from aoba.soil_texture import build_soilgrids_zarr_cache

        if verbose:
            print(f"[AOBA Setup] Building 5-layer Zarr v3 cache {target_dir / SOIL_TEXTURE_ZARR_NAME} ...", flush=True)
        build_soilgrids_zarr_cache(raw_dir, target_dir / SOIL_TEXTURE_ZARR_NAME)
        if verbose:
            print(f"[AOBA Setup] Saved {target_dir / SOIL_TEXTURE_ZARR_NAME}", flush=True)
    return target_dir


def ensure_earth2014_data(
    earth2014_dir: str | Path | None = None,
    *,
    layers: tuple[str, ...] = EARTH2014_REQUIRED_LAYERS,
    auto_download: bool = True,
    prefer_wget: bool = False,
    verbose: bool = True,
) -> Path:
    """Verify Earth2014 5-arc-min binary grids and auto-download missing layers on first use."""
    target_dir = resolve_earth2014_dir(earth2014_dir)
    missing: list[str] = []
    for layer in layers:
        f = target_dir / f"Earth2014.{layer}.5min.geod.bin"
        if not (f.exists() and f.stat().st_size == EARTH2014_5MIN_BYTES):
            missing.append(layer)

    if not missing:
        return target_dir
    if not auto_download or os.environ.get("AOBA_NO_AUTO_DOWNLOAD") == "1":
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    for layer in missing:
        fname = f"Earth2014.{layer}.5min.geod.bin"
        url = f"{EARTH2014_BASE_URL}/{fname}"
        dst = target_dir / fname
        if verbose:
            print(f"[AOBA Setup] Downloading {fname} (17.8 MB) from {EARTH2014_BASE_URL} ...", flush=True)
        _download_file(url, dst, prefer_wget=prefer_wget)
        if verbose:
            print(f"[AOBA Setup] Saved {dst}", flush=True)
    return target_dir


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host CPU/GPU/memory specification for runtime auto-tuning."""

    chip_name: str
    backend: str
    gpu_cores: int
    perf_cores: int
    total_cores: int
    total_ram_gb: float
    device_mem_gb: float

    def to_dict(self) -> dict:
        return asdict(self)


def _sysctl_str(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def _sysctl_int(key: str, default: int = 0) -> int:
    s = _sysctl_str(key)
    try:
        return int(s) if s else default
    except ValueError:
        return default


def _detect_apple_gpu_cores() -> tuple[str, int]:
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        m_model = re.search(r'"model"\s*=\s*"([^"]+)"', out)
        m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        model = m_model.group(1) if m_model else ""
        cores = int(m_cores.group(1)) if m_cores else 0
        return model, cores
    except Exception:
        return "", 0


@lru_cache(maxsize=32)
def _detect_hardware_profile_for_index(cuda_idx: int) -> HardwareProfile:
    """Detect CPU, GPU, and memory capacity on macOS (Apple Silicon), specific CUDA index, or CPU."""
    total_cores = os.cpu_count() or 1
    perf_cores = total_cores
    total_ram_gb = 8.0
    chip_name = platform.processor() or "CPU"
    gpu_cores = 0

    if platform.system() == "Darwin":
        brand = _sysctl_str("machdep.cpu.brand_string")
        if brand:
            chip_name = brand
        p0 = _sysctl_int("hw.perflevel0.physicalcpu", 0)
        if p0 > 0:
            perf_cores = p0
        mem_bytes = _sysctl_int("hw.memsize", 0)
        if mem_bytes > 0:
            total_ram_gb = mem_bytes / (1024.0 ** 3)
        agx_name, agx_cores = _detect_apple_gpu_cores()
        if agx_name and chip_name in ("arm", "CPU", ""):
            chip_name = agx_name
        gpu_cores = agx_cores
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        total_ram_gb = kb / (1024.0 ** 2)
                        break
        except Exception:
            pass

    if torch.cuda.is_available():
        backend = "cuda"
        idx = max(0, min(int(cuda_idx), torch.cuda.device_count() - 1))
        props = torch.cuda.get_device_properties(idx)
        chip_name = props.name
        gpu_cores = int(props.multi_processor_count)
        device_mem_gb = props.total_memory / (1024.0 ** 3)
    elif torch.backends.mps.is_available():
        backend = "mps"
        try:
            rec = torch.mps.recommended_max_memory()
            device_mem_gb = rec / (1024.0 ** 3) if rec > 0 else total_ram_gb * 0.70
        except Exception:
            device_mem_gb = total_ram_gb * 0.70
    else:
        backend = "cpu"
        device_mem_gb = total_ram_gb * 0.70

    return HardwareProfile(
        chip_name=chip_name,
        backend=backend,
        gpu_cores=gpu_cores,
        perf_cores=perf_cores,
        total_cores=total_cores,
        total_ram_gb=round(total_ram_gb, 1),
        device_mem_gb=round(device_mem_gb, 1),
    )


def detect_hardware_profile(device: torch.device | str | int | None = None) -> HardwareProfile:
    """Detect hardware profile for `device` (per CUDA device index when running multi-GPU)."""
    idx = resolve_device_index(device)
    return _detect_hardware_profile_for_index(idx)


def compute_optimal_chunks(
    glevel: int,
    nz: int,
    crm_nx: int,
    crm_ny: int,
    hw: HardwareProfile | None = None,
    *,
    ocean_glevel: int = 0,
    ocean_nz: int = 0,
    ocean_mode: str = "ekman_sw",
    crm_sfc_tiles: int = 8,
    ocean_on_same_device: bool = True,
    enable_crm_self_distill: bool = False,
    ossp_teacher_frac: float = 1.0,
    enable_rad_self_distill: bool = False,
) -> dict[str, Any]:
    """Compute fastest memory-safe `crm_col_chunk` and `rad_col_chunk` scaled to resident state and device VRAM."""
    if hw is None:
        hw = detect_hardware_profile()

    n_cells = 10 * (4 ** max(int(glevel), 0)) + 2
    n_sub = max(int(crm_nx), 1) * max(int(crm_ny), 1)
    m_sub = n_cells * n_sub
    nz_safe = max(int(nz), 1)
    tiles_eff = min(n_sub, max(int(crm_sfc_tiles), 1))
    has_ossp_pool = bool(enable_crm_self_distill) and (int(crm_ny) > 1 and int(crm_nx) > 1) and (tiles_eff < n_sub)
    n_pool_est = (
        max(1, min(n_cells, int(round(max(float(ossp_teacher_frac), 0.001) * n_cells))))
        if has_ossp_pool
        else n_cells
    )

    # Estimate permanent device-resident model state + caches [bytes] across resolved grids
    resident_bytes = float((150 * nz_safe + 140 * nz_safe * tiles_eff) * n_cells)
    if has_ossp_pool:
        resident_bytes += float(140 * nz_safe * n_sub * n_pool_est)
    if ocean_on_same_device and str(ocean_mode).strip().lower() in ("ogcm_3d", "ogcm_only"):
        g_ocn = int(ocean_glevel) if int(ocean_glevel) > 0 else int(glevel)
        nz_ocn = int(ocean_nz) if int(ocean_nz) > 0 else 18
        n_ocn = 10 * (4 ** max(g_ocn, 0)) + 2
        resident_bytes += float(1020 * nz_ocn * n_ocn)

    safe_frac = 0.80 if hw.backend == "mps" else (0.88 if hw.backend == "cuda" else 0.75)
    safe_bytes = max(float(hw.device_mem_gb), 1.0) * (1024.0 ** 3) * safe_frac
    headroom_bytes = max(0.08 * max(float(hw.device_mem_gb), 1.0) * (1024.0 ** 3), safe_bytes - resident_bytes)

    # Keep transient working buffers within tuned fraction of remaining VRAM headroom
    mem_frac = 0.45
    try:
        from aoba.autotune import get_tuned_flag

        mem_frac = min(max(float(get_tuned_flag("chunk_mem_frac", 0.45)), 0.25), 0.75)
    except Exception:
        mem_frac = 0.45
    budget_bytes = headroom_bytes * mem_frac

    # Calibrated Float32 working memory peaks: ~240 * nz * active_crm_cols bytes/cell, ~1200 * nz bytes/subcol (CKD/RRTMGP)
    crm_cols_per_cell = tiles_eff if has_ossp_pool else n_sub
    crm_bytes_per_cell = 240.0 * nz_safe * crm_cols_per_cell
    rad_bytes_per_col = 1200.0 * nz_safe

    max_crm = max(512, int(budget_bytes / max(crm_bytes_per_cell, 1.0)))
    max_rad = max(2048, int(budget_bytes / max(rad_bytes_per_col, 1.0)))

    def _round_down_1024(v: int, lo: int) -> int:
        return max(lo, (v // 1024) * 1024)

    if max_crm >= n_cells:
        crm_chunk = max(16384, ((n_cells + 1023) // 1024) * 1024)
        crm_single_pass = True
    else:
        crm_chunk = _round_down_1024(max_crm, 512)
        crm_single_pass = False

    if max_rad >= m_sub:
        rad_chunk = max(32768, ((m_sub + 1023) // 1024) * 1024)
        rad_single_pass = True
    else:
        rad_chunk = _round_down_1024(max_rad, 2048)
        rad_single_pass = False

    if hw.backend == "mps":
        # Bound single-dispatch Metal radiation batches by GPU core count (avoids macOS watchdog timeouts)
        # while scaling monotonically with remaining VRAM headroom across 16 GB .. 192 GB Apple Silicon systems.
        watchdog_rad = min(65536, max(16384, (max(int(hw.gpu_cores), 8) * 2048 // 1024) * 1024))
        rad_cap_mem = max(4096, _round_down_1024(int((headroom_bytes * 0.22) / max(rad_bytes_per_col, 1.0)), 4096))
        rad_chunk = min(rad_chunk, watchdog_rad, rad_cap_mem)
        if headroom_bytes < 16.0 * (1024.0 ** 3):
            crm_cap_mem = max(1024, min(16384, (int((headroom_bytes * 0.30) / max(crm_bytes_per_cell, 1.0)) // 512) * 512))
            crm_chunk = min(crm_chunk, crm_cap_mem)
        rad_single_pass = rad_chunk >= m_sub
        crm_single_pass = crm_chunk >= n_cells
    elif hw.backend == "cuda" and n_cells >= 262_144 and float(hw.device_mem_gb) <= 60.0:
        # At glevel>=8 on <=48 GiB GPUs, 32,768 columns saturates all A100/H100 SMs while capping
        # CRM/SGS/MYNN/CKD working buffers under ~0.6 GiB so host RK3/FCT have ample room.
        rad_chunk = min(rad_chunk, 32768)
        crm_cap_highres = max(4096, ((32768 // max(n_sub, 1)) // 512) * 512)
        crm_chunk = min(crm_chunk, crm_cap_highres)
        rad_single_pass = rad_chunk >= m_sub
        crm_single_pass = crm_chunk >= n_cells

    return {
        "crm_col_chunk": int(crm_chunk),
        "rad_col_chunk": int(rad_chunk),
        "crm_single_pass": crm_single_pass,
        "rad_single_pass": rad_single_pass,
        "n_cells": int(n_cells),
        "m_sub": int(m_sub),
        "resident_gb": round(resident_bytes / (1024.0 ** 3), 2),
        "headroom_gb": round(headroom_bytes / (1024.0 ** 3), 2),
    }


def resolve_runtime_chunks(
    cfg: Any,
    device: torch.device | str | None = None,
    hw: HardwareProfile | None = None,
    ocean_on_same_device: bool | None = None,
) -> dict[str, Any]:
    """Auto-fill (`<= 0`) and safely clamp `cfg.crm_col_chunk` and `cfg.rad_col_chunk` for `device`."""
    dev = torch.device(device) if device is not None else None
    if hw is None:
        hw = detect_hardware_profile(dev)
    if ocean_on_same_device is None:
        od_spec = str(getattr(cfg, "ocean_device", "same") or "same").strip().lower()
        om_spec = str(getattr(cfg, "ocean_mode", "ekman_sw") or "ekman_sw").strip().lower()
        if om_spec != "ogcm_3d" or od_spec in ("", "same"):
            ocean_on_same_device = True
        elif od_spec == "auto":
            ocean_on_same_device = not (
                dev is not None and dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() >= 2
            )
        elif od_spec == "cpu":
            ocean_on_same_device = (dev is not None and dev.type == "cpu")
        elif od_spec.startswith("cuda"):
            o_idx = int(od_spec.split(":")[1]) if ":" in od_spec else 0
            a_idx = resolve_device_index(dev) if (dev is not None and dev.type == "cuda") else -1
            ocean_on_same_device = (dev is not None and dev.type == "cuda" and o_idx == a_idx)
        else:
            ocean_on_same_device = True
    if dev is not None and dev.type == "cpu" and hw.backend != "cpu":
        hw_eff = HardwareProfile(
            chip_name=hw.chip_name,
            backend="cpu",
            gpu_cores=0,
            perf_cores=hw.perf_cores,
            total_cores=hw.total_cores,
            total_ram_gb=hw.total_ram_gb,
            device_mem_gb=round(hw.total_ram_gb * 0.70, 1),
        )
    else:
        hw_eff = hw

    if hasattr(cfg, "ossp_teacher_frac"):
        ossp_frac = float(getattr(cfg, "ossp_teacher_frac"))
    elif bool(getattr(cfg, "enable_crm_self_distill", False)):
        from aoba.coupled_model import resolve_effective_crm_distill_stride

        n_c_est = 10 * (4 ** max(int(cfg.glevel), 0)) + 2
        st_eff = max(resolve_effective_crm_distill_stride(cfg, n_c_est), 1)
        ossp_frac = 1.0 / float(st_eff)
    else:
        ossp_frac = 0.125

    opt = compute_optimal_chunks(
        int(cfg.glevel),
        int(cfg.nz),
        int(cfg.crm_nx),
        int(cfg.crm_ny),
        hw=hw_eff,
        ocean_glevel=int(getattr(cfg, "ocean_glevel", 0)),
        ocean_nz=int(getattr(cfg, "ocean_nz", 0)),
        ocean_mode=str(getattr(cfg, "ocean_mode", "ekman_sw")),
        crm_sfc_tiles=int(getattr(cfg, "crm_sfc_tiles", 8)),
        ocean_on_same_device=bool(ocean_on_same_device),
        enable_crm_self_distill=bool(getattr(cfg, "enable_crm_self_distill", False)),
        ossp_teacher_frac=ossp_frac,
        enable_rad_self_distill=bool(getattr(cfg, "enable_rad_self_distill", False)),
    )
    if int(cfg.crm_col_chunk) <= 0:
        cfg.crm_col_chunk = int(opt["crm_col_chunk"])
    elif (not opt["crm_single_pass"]) or hw_eff.backend == "mps":
        cfg.crm_col_chunk = min(int(cfg.crm_col_chunk), int(opt["crm_col_chunk"]))

    if int(cfg.rad_col_chunk) <= 0:
        cfg.rad_col_chunk = int(opt["rad_col_chunk"])
    elif (not opt["rad_single_pass"]) or hw_eff.backend == "mps":
        cfg.rad_col_chunk = min(int(cfg.rad_col_chunk), int(opt["rad_col_chunk"]))

    return opt


def clear_ogcm_transient_workspaces(
    device: torch.device | str | None = None,
    *,
    scope: str = "all",
) -> int:
    """Drop cached transient OGCM workspace buffers for `device` (`scope='momentum'|'all'`) while keeping `u_vert_xyz`."""
    dev_type = None
    dev_idx = None
    if device is not None:
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        dev_type = dev.type
        dev_idx = resolve_device_index(dev)
    caches: list[dict] = []
    try:
        from aoba.kernels_ac_grid import _OGCM_BC_WS_CACHE

        caches.append(_OGCM_BC_WS_CACHE)
    except Exception:
        pass
    try:
        from aoba.ocean_ogcm import _OGCM_MOM_WS_CACHE

        caches.append(_OGCM_MOM_WS_CACHE)
    except Exception:
        pass
    if str(scope).lower() == "all":
        try:
            from aoba.kernels_physics import _OGCM_FCT_WS_CACHE, _OGCM_GM_WS_CACHE

            caches.extend([_OGCM_FCT_WS_CACHE, _OGCM_GM_WS_CACHE])
        except Exception:
            pass
    cleared = 0
    for cache in caches:
        for k in list(cache.keys()):
            if dev_type is None or (isinstance(k, tuple) and len(k) >= 2 and k[0] == dev_type and k[1] == dev_idx):
                cache.pop(k, None)
                cleared += 1
    if cleared > 0 and (dev_type is None or dev_type == "cuda") and torch.cuda.is_available():
        clear_cuda_graph_cache(dev_idx if dev_type == "cuda" else None)
    return cleared


def maybe_reclaim_device_cache(
    device: torch.device | str | None,
    threshold_frac: float = 0.70,
    *,
    cuda_threshold_frac: float = 0.85,
    release_transient_ws: bool = False,
    ws_scope: str = "all",
    simulated_limit_bytes: int | None = None,
) -> bool:
    """Release unused GPU slabs (and transient ocean workspaces when tight) on MPS or CUDA without hurting capture."""
    if device is None:
        return False
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    env_lim_gb = os.environ.get("AOBA_MPS_MEM_LIMIT_GB")
    if simulated_limit_bytes is None and env_lim_gb:
        try:
            lim_val = float(env_lim_gb)
            if lim_val > 0.0:
                simulated_limit_bytes = int(lim_val * (1024.0 ** 3))
        except ValueError:
            pass

    if dev.type == "mps" and torch.backends.mps.is_available():
        try:
            drv = int(torch.mps.driver_allocated_memory())
            rec = int(simulated_limit_bytes) if simulated_limit_bytes is not None else int(torch.mps.recommended_max_memory())
            eff_thr = float(threshold_frac) if simulated_limit_bytes is not None else max(float(threshold_frac), 0.88)
            if rec > 0 and drv > int(eff_thr * rec):
                # Synchronize first so in-flight Metal command buffers finish before dropping workspaces / empty_cache()
                torch.mps.synchronize()
                if release_transient_ws and (simulated_limit_bytes is not None or drv > int(0.90 * rec)):
                    clear_ogcm_transient_workspaces(dev, scope=ws_scope)
                torch.mps.empty_cache()
                return True
        except Exception:
            pass
        return False

    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            idx = resolve_device_index(dev)
            if torch.cuda.is_current_stream_capturing() or _cg_outer_depth() > 0 or _cg_prep_depth() > 0:
                return False
            alloc = int(torch.cuda.memory_allocated(idx))
            total = (
                int(simulated_limit_bytes)
                if simulated_limit_bytes is not None
                else int(torch.cuda.get_device_properties(idx).total_memory)
            )
            if total > 0 and alloc > int(float(cuda_threshold_frac) * total):
                has_live_cg = any(
                    v.get("graph") is not None and (v.get("dev_idx") == idx or (k and k[0] == idx))
                    for k, v in _CUDA_GRAPH_CACHE.items()
                )
                if release_transient_ws and not has_live_cg:
                    clear_ogcm_transient_workspaces(dev, scope=ws_scope)
                torch.cuda.empty_cache()
                return True
        except Exception:
            pass
        return False

    return False


def maybe_reclaim_mps_cache(
    device: torch.device | str | None,
    threshold_frac: float = 0.72,
    *,
    release_transient_ws: bool = False,
    simulated_limit_bytes: int | None = None,
) -> bool:
    """Backward-compatible wrapper around `maybe_reclaim_device_cache` for MPS cache reclamation."""
    return maybe_reclaim_device_cache(
        device,
        threshold_frac=threshold_frac,
        release_transient_ws=release_transient_ws,
        simulated_limit_bytes=simulated_limit_bytes,
    )


from collections import OrderedDict

_CUDA_COMPILED_FN_CACHE: dict[int, object] = {}
_NEXT_CG_OBJ_UID = itertools.count(1)


def get_obj_cuda_graph_uid(obj: Any) -> int:
    """Return a process-monotonic unique integer ID attached to `obj` (never recycled after GC)."""
    uid = getattr(obj, "_aoba_cg_uid", None)
    if uid is None:
        uid = next(_NEXT_CG_OBJ_UID)
        object.__setattr__(obj, "_aoba_cg_uid", uid)
    return int(uid)


_CUDA_GRAPH_CACHE: OrderedDict[tuple, dict[str, object]] = OrderedDict()
_CUDA_GRAPH_MAX_ENTRIES: int = 128
_CUDA_GRAPH_POOL_BY_DEV: dict[tuple[int, int, str], object] = {}
_CUDA_GRAPH_TRAIN_POOL_BY_DEV: dict[tuple[int, int], object] = {}
_CUDA_AUX_STREAMS: dict[tuple[int, str], object] = {}
_CUDA_CAPTURE_STREAMS: dict[int, object] = {}
_CUDA_HIGHRES_STREAMING_DEVS: set[int] = set()
HIGHRES_3D_ELEMS_THRESHOLD: int = 20_000_000
_OUTER_CG_TLS = threading.local()
_PREP_CG_TLS = threading.local()


def configure_highres_device_policy(
    device: torch.device | str | int | None,
    n_cells: int,
    nz: int = 48,
) -> bool:
    """Enable streaming workspace recycling and bypass outer CUDA Graph duplication at glevel>=8 scale."""
    if device is None or not torch.cuda.is_available():
        return False
    dev = torch.device(f"cuda:{device}") if isinstance(device, int) else torch.device(device)
    if dev.type != "cuda":
        return False
    idx = resolve_device_index(dev)
    mem_gb = float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
    vol_3d = int(n_cells) * max(int(nz), 1)
    enable_streaming = (vol_3d >= HIGHRES_3D_ELEMS_THRESHOLD and mem_gb <= 60.0) or (vol_3d >= 60_000_000)
    if enable_streaming:
        _CUDA_HIGHRES_STREAMING_DEVS.add(idx)
        clear_cuda_graph_cache(idx)
    else:
        _CUDA_HIGHRES_STREAMING_DEVS.discard(idx)
    return enable_streaming


def should_pin_gpu_workspace(device: torch.device, n_3d_elems: int) -> bool:
    """Return False when multi-GB 3D workspaces should recycle through CUDACachingAllocator across phases."""
    if device.type != "cuda":
        return True
    if torch.cuda.is_current_stream_capturing() or _cg_outer_depth() > 0 or _cg_prep_depth() > 0:
        return True
    idx = resolve_device_index(device)
    if idx in _CUDA_HIGHRES_STREAMING_DEVS:
        return False
    if int(n_3d_elems) >= HIGHRES_3D_ELEMS_THRESHOLD:
        try:
            mem_gb = float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
            if mem_gb <= 60.0 or int(n_3d_elems) >= 60_000_000:
                return False
        except Exception:
            pass
    return True


def _cg_outer_depth() -> int:
    return int(getattr(_OUTER_CG_TLS, "depth", 0))


def _cg_cache_get(key: tuple) -> dict[str, object] | None:
    slot = _CUDA_GRAPH_CACHE.get(key)
    if slot is not None:
        _CUDA_GRAPH_CACHE.move_to_end(key)
    return slot


def _cg_cache_put(key: tuple, slot: dict[str, object]) -> bool:
    """Insert or refresh `slot` in `_CUDA_GRAPH_CACHE` without evicting live captured graphs."""
    if key in _CUDA_GRAPH_CACHE:
        _CUDA_GRAPH_CACHE.move_to_end(key)
        _CUDA_GRAPH_CACHE[key] = slot
        return True
    while len(_CUDA_GRAPH_CACHE) >= _CUDA_GRAPH_MAX_ENTRIES:
        evict_key = next(
            (k for k, v in _CUDA_GRAPH_CACHE.items() if v.get("graph") is None or bool(v.get("failed", False))),
            None,
        )
        if evict_key is None:
            return False
        _CUDA_GRAPH_CACHE.pop(evict_key, None)
    _CUDA_GRAPH_CACHE[key] = slot
    return True


class outer_cuda_graph_region:
    """Suppress nested inner CUDA Graph capture/replay while capturing a parent super-graph."""

    def __enter__(self) -> None:
        _OUTER_CG_TLS.depth = _cg_outer_depth() + 1

    def __exit__(self, exc_type, exc, tb) -> None:
        _OUTER_CG_TLS.depth = max(_cg_outer_depth() - 1, 0)


def _cg_prep_depth() -> int:
    return int(getattr(_PREP_CG_TLS, "depth", 0))


class cuda_graph_capture_prep_region:
    """Signal pre-capture warmup runs on the capture stream so static-shape paths pre-populate caches."""

    def __enter__(self) -> None:
        _PREP_CG_TLS.depth = _cg_prep_depth() + 1

    def __exit__(self, exc_type, exc, tb) -> None:
        _PREP_CG_TLS.depth = max(_cg_prep_depth() - 1, 0)


def is_in_cuda_graph_capture_or_prep(device: torch.device | torch.Tensor | str | None) -> bool:
    """Return True when `device` is inside CUDA stream capture, outer super-graph, or capture-prep warmup."""
    if device is None:
        return False
    if isinstance(device, torch.Tensor):
        device = device.device
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if dev_type != "cuda" or not torch.cuda.is_available():
        return False
    return bool(torch.cuda.is_current_stream_capturing() or _cg_outer_depth() > 0 or _cg_prep_depth() > 0)


def clear_cuda_graph_cache(device_index: int | None = None) -> None:
    """Release captured CUDA Graphs and reset per-device memory pool handles safely."""
    if device_index is None:
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                torch.cuda.synchronize(idx)
        _CUDA_GRAPH_CACHE.clear()
        _CUDA_GRAPH_POOL_BY_DEV.clear()
        _CUDA_GRAPH_TRAIN_POOL_BY_DEV.clear()
        _CUDA_AUX_STREAMS.clear()
        _CUDA_CAPTURE_STREAMS.clear()
    else:
        idx = int(device_index)
        if torch.cuda.is_available():
            torch.cuda.synchronize(idx)
        for k in [k for k, v in _CUDA_GRAPH_CACHE.items() if v.get("dev_idx") == idx or (k and k[0] == idx)]:
            _CUDA_GRAPH_CACHE.pop(k, None)
        for pk in [pk for pk in _CUDA_GRAPH_POOL_BY_DEV if pk[0] == idx]:
            _CUDA_GRAPH_POOL_BY_DEV.pop(pk, None)
        for sk in [sk for sk in _CUDA_AUX_STREAMS if sk[0] == idx]:
            _CUDA_AUX_STREAMS.pop(sk, None)
        _CUDA_CAPTURE_STREAMS.pop(idx, None)
        for tk in [tk for tk in _CUDA_GRAPH_TRAIN_POOL_BY_DEV if (isinstance(tk, tuple) and tk and tk[0] == idx) or tk == idx]:
            _CUDA_GRAPH_TRAIN_POOL_BY_DEV.pop(tk, None)
        import sys

        kp = sys.modules.get("aoba.kernels_physics")
        if kp is not None:
            ws_fct = getattr(kp, "_OGCM_FCT_WS_CACHE", None)
            if isinstance(ws_fct, dict):
                for wk in [wk for wk in ws_fct if isinstance(wk, tuple) and len(wk) >= 2 and wk[0] == "cuda" and wk[1] == idx]:
                    ws_fct.pop(wk, None)
        kac = sys.modules.get("aoba.kernels_ac_grid")
        if kac is not None:
            for attr in ("_AGRID_ACOUSTIC_WS_CACHE", "_OGCM_BC_WS_CACHE"):
                ws_ac = getattr(kac, attr, None)
                if isinstance(ws_ac, dict):
                    for wk in [wk for wk in ws_ac if isinstance(wk, tuple) and len(wk) >= 2 and wk[0] == "cuda" and wk[1] == idx]:
                        ws_ac.pop(wk, None)


def can_use_cuda_stream_overlap(device: torch.device | torch.Tensor | str | int | None = None) -> bool:
    """Return True when asynchronous CUDA multi-stream overlap is safe and enabled."""
    if _cg_outer_depth() > 0:
        return False
    if os.environ.get("AOBA_DISABLE_CUDA_STREAMS", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if device is None:
        return False
    if isinstance(device, torch.Tensor):
        device = device.device
    dev_type = "cuda" if isinstance(device, int) else (
        device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    )
    if not (dev_type == "cuda" and torch.cuda.is_available()):
        return False
    try:
        from aoba.autotune import get_tuned_flag

        if not bool(get_tuned_flag("enable_cuda_streams", True, device)):
            return False
    except Exception:
        pass
    return True


def _get_cuda_capture_stream(dev_idx: int):
    """Return a reusable device-scoped CUDA stream for graph capture."""
    stream = _CUDA_CAPTURE_STREAMS.get(dev_idx)
    if stream is None:
        with torch.cuda.device(dev_idx):
            stream = torch.cuda.Stream(device=dev_idx)
        _CUDA_CAPTURE_STREAMS[dev_idx] = stream
    return stream


def get_cuda_aux_stream(tag: str, device: torch.device | str | int | None = None):
    """Return a cached persistent CUDA side stream for `tag` when stream overlap is enabled."""
    if not can_use_cuda_stream_overlap(device):
        return None
    dev_idx = resolve_device_index(device)
    skey = (dev_idx, str(tag))
    stream = _CUDA_AUX_STREAMS.get(skey)
    if stream is None:
        with torch.cuda.device(dev_idx):
            stream = torch.cuda.Stream(device=dev_idx)
        _CUDA_AUX_STREAMS[skey] = stream
    return stream


def can_use_cuda_graph(device: torch.device | torch.Tensor | str | None) -> bool:
    """Return True when PyTorch CUDA Graph capture/replay is safe and enabled."""
    if _cg_outer_depth() > 0:
        return False
    if os.environ.get("AOBA_DISABLE_CUDA_GRAPH", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if device is None:
        return False
    if isinstance(device, torch.Tensor):
        device = device.device
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if not (dev_type == "cuda" and torch.cuda.is_available()):
        return False
    if resolve_device_index(device) in _CUDA_HIGHRES_STREAMING_DEVS:
        return False
    try:
        from aoba.autotune import get_tuned_flag

        if not bool(get_tuned_flag("enable_cuda_graph", True, device)):
            return False
    except Exception:
        pass
    return True


def _foreach_copy_grouped(dsts: list[torch.Tensor], srcs: list[torch.Tensor]) -> None:
    """Copy `srcs` into `dsts` using dtype-grouped `torch._foreach_copy_` on CUDA when eligible."""
    buckets: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for d, s in zip(dsts, srcs):
        if d.data_ptr() == s.data_ptr():
            continue
        if (
            d.is_cuda
            and s.is_cuda
            and d.dtype == s.dtype
            and d.is_contiguous()
            and s.is_contiguous()
            and d.shape == s.shape
            and d.numel() > 0
        ):
            pair = buckets.get(d.dtype)
            if pair is None:
                buckets[d.dtype] = ([d], [s])
            else:
                pair[0].append(d)
                pair[1].append(s)
        else:
            d.copy_(s)
    for b_dsts, b_srcs in buckets.values():
        if len(b_dsts) >= 2:
            torch._foreach_copy_(b_dsts, b_srcs)
        else:
            b_dsts[0].copy_(b_srcs[0])


def _clone_list_grouped(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Clone a list of tensors using `empty_like` plus batched `_foreach_copy_` on CUDA."""
    outs: list[torch.Tensor] = []
    dsts: list[torch.Tensor] = []
    srcs: list[torch.Tensor] = []
    for t in tensors:
        if t.is_cuda and t.is_contiguous() and t.numel() > 0:
            out = torch.empty_like(t)
            outs.append(out)
            dsts.append(out)
            srcs.append(t)
        else:
            outs.append(t.clone())
    if len(dsts) >= 2:
        _foreach_copy_grouped(dsts, srcs)
    elif len(dsts) == 1:
        dsts[0].copy_(srcs[0])
    return outs


def step_optimizer_zero_sync(optimizer: torch.optim.Optimizer) -> None:
    """Advance `optimizer` with zero CPU-GPU `.item()` syncs on Apple Silicon MPS AdamW.

    Delegates directly to `optimizer.step()` on CUDA/CPU or non-AdamW optimizers. On MPS
    `torch.optim.AdamW`, runs the exact decoupled-weight-decay update across parameter groups
    using batched `torch._foreach_*` kernels and a Python step counter, avoiding the per-parameter
    `.item()` pipeline flushes inside PyTorch's eager MPS optimizer loop.
    """
    if not isinstance(optimizer, torch.optim.AdamW):
        optimizer.step()
        return
    has_mps = any(
        p.device.type == "mps"
        for g in optimizer.param_groups
        for p in g["params"]
        if p.grad is not None
    )
    if (not has_mps) or any(
        bool(g.get("amsgrad", False)) or bool(g.get("maximize", False)) or bool(g.get("differentiable", False))
        for g in optimizer.param_groups
    ):
        optimizer.step()
        return

    with torch.no_grad():
        for group in optimizer.param_groups:
            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []
            step_int: int | None = None

            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            b1 = float(beta1)
            b2 = float(beta2)
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                g_t = p.grad
                if g_t is None:
                    continue
                if p.device.type != "mps" or g_t.is_sparse or p.is_complex():
                    optimizer.step()
                    return
                st = optimizer.state[p]
                if len(st) == 0:
                    st["step"] = torch.tensor(0.0, dtype=torch.float32)
                    st["_mps_step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                cur_s = st.get("_mps_step")
                if cur_s is None:
                    cur_s = int(st["step"].item()) if "step" in st else 0
                nxt_s = int(cur_s) + 1
                st["_mps_step"] = nxt_s
                if isinstance(st.get("step"), torch.Tensor) and st["step"].device.type == "cpu":
                    st["step"].fill_(float(nxt_s))
                else:
                    st["step"] = torch.tensor(float(nxt_s), dtype=torch.float32)
                if step_int is None:
                    step_int = nxt_s

                params.append(p)
                grads.append(g_t)
                exp_avgs.append(st["exp_avg"])
                exp_avg_sqs.append(st["exp_avg_sq"])

            if not params or step_int is None:
                continue
            if wd != 0.0:
                torch._foreach_mul_(params, 1.0 - lr * wd)
            torch._foreach_lerp_(exp_avgs, grads, 1.0 - b1)
            torch._foreach_mul_(exp_avg_sqs, b2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - b2)

            bias_corr1 = 1.0 - (b1 ** step_int)
            bias_corr2 = 1.0 - (b2 ** step_int)
            step_size = [-(lr / bias_corr1)] * len(params)
            bias_corr2_sqrt = [bias_corr2 ** 0.5] * len(params)

            denom = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denom, bias_corr2_sqrt)
            torch._foreach_add_(denom, eps)
            torch._foreach_addcdiv_(params, exp_avgs, denom, step_size)


def _record_tensors_on_cuda_stream(tensors: Any, stream: Any) -> None:
    """Record execution stream usage on CUDA tensors owned by a captured graph."""
    if stream is None or not tensors:
        return
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(stream)


def run_cuda_graph_cached(
    key: tuple,
    live_inputs: list[torch.Tensor],
    body_fn,
    *,
    warmup_calls: int = 0,
    clone_outputs: bool = True,
    suppress_inner_graphs: bool = False,
    pool_tag: str = "default",
    reuse_warmup_outputs: bool = False,
    max_variants_per_pool: int = 0,
) -> list[torch.Tensor]:
    """Execute `body_fn(inputs) -> list[Tensor]` via a lazily captured device-scoped CUDA Graph.

    Runs `warmup_calls` eager invocations first so all `torch.compile` Inductor kernels,
    workspace caches, and cuBLAS handles are fully populated prior to stream capture.
    When `suppress_inner_graphs=True`, nested `can_use_cuda_graph()` calls inside `body_fn`
    are flattened directly into this outer super-graph. Falls back transparently to eager
    execution if capture is unsupported for the inputs.
    """
    if any(t.requires_grad for t in live_inputs):
        return body_fn(live_inputs)
    dev_idx = resolve_device_index(live_inputs[0].device if live_inputs else None)
    if dev_idx in _CUDA_HIGHRES_STREAMING_DEVS:
        return body_fn(live_inputs)
    cur_stream = torch.cuda.current_stream(device=dev_idx) if torch.cuda.is_available() else None
    cur_stream_id = int(cur_stream.cuda_stream) if cur_stream is not None else 0
    scoped_key = (dev_idx, cur_stream_id) + key
    slot = _cg_cache_get(scoped_key)
    if slot is not None and slot.get("failed", False):
        return body_fn(live_inputs)

    if slot is None:
        slot = {
            "seen": 0,
            "graph": None,
            "failed": False,
            "dev_idx": dev_idx,
            "stream_id": cur_stream_id,
            "pool_tag": str(pool_tag),
        }
        if not _cg_cache_put(scoped_key, slot):
            return body_fn(live_inputs)

    if slot["graph"] is None:
        seen = int(slot["seen"])
        if seen < warmup_calls:
            slot["seen"] = seen + 1
            with torch.cuda.device(dev_idx):
                if suppress_inner_graphs:
                    with outer_cuda_graph_region():
                        return body_fn(live_inputs)
                return body_fn(live_inputs)
        # Capture on a dedicated device-local side stream using static cloned input buffers
        pool_key = (dev_idx, cur_stream_id, str(pool_tag))
        try:
            with torch.cuda.device(dev_idx):
                with torch.no_grad():
                    static_in = _clone_list_grouped([t.detach() for t in live_inputs])
                    torch.cuda.synchronize(dev_idx)
                    if max_variants_per_pool > 0:
                        superseded = [
                            k_old
                            for k_old, s_old in list(_CUDA_GRAPH_CACHE.items())
                            if k_old != scoped_key
                            and s_old.get("dev_idx") == dev_idx
                            and s_old.get("stream_id") == cur_stream_id
                            and s_old.get("pool_tag") == str(pool_tag)
                            and s_old.get("graph") is not None
                        ]
                        evicted_any = False
                        while len(superseded) >= max_variants_per_pool:
                            k_old = superseded.pop(0)
                            s_old = _CUDA_GRAPH_CACHE.pop(k_old, None)
                            if cur_stream is not None and isinstance(s_old, dict):
                                _record_tensors_on_cuda_stream(s_old.get("static_in"), cur_stream)
                                _record_tensors_on_cuda_stream(s_old.get("static_out"), cur_stream)
                            evicted_any = True
                        if evicted_any:
                            gc.collect()
                    has_live_pool_graph = any(
                        s_rem.get("dev_idx") == dev_idx
                        and s_rem.get("stream_id") == cur_stream_id
                        and s_rem.get("pool_tag") == str(pool_tag)
                        and s_rem.get("graph") is not None
                        for s_rem in _CUDA_GRAPH_CACHE.values()
                    )
                    if not has_live_pool_graph:
                        _CUDA_GRAPH_POOL_BY_DEV.pop(pool_key, None)
                    pool = _CUDA_GRAPH_POOL_BY_DEV.get(pool_key)
                    if pool is None:
                        pool = torch.cuda.graphs.graph_pool_handle()
                        _CUDA_GRAPH_POOL_BY_DEV[pool_key] = pool
                    cap_stream = _get_cuda_capture_stream(dev_idx)
                    cap_stream.wait_stream(torch.cuda.current_stream(device=dev_idx))
                    with torch.cuda.stream(cap_stream), cuda_graph_capture_prep_region():
                        n_comp_before = len(_CUDA_COMPILED_FN_CACHE)
                        saved_eager_out: list[torch.Tensor] | None = None
                        if suppress_inner_graphs:
                            with outer_cuda_graph_region():
                                _tmp_in = _clone_list_grouped(static_in)
                                _eager_out = body_fn(_tmp_in)
                                del _tmp_in
                                if len(_CUDA_COMPILED_FN_CACHE) != n_comp_before:
                                    _tmp_in2 = _clone_list_grouped(static_in)
                                    _eager_out = body_fn(_tmp_in2)
                                    del _tmp_in2
                                if reuse_warmup_outputs:
                                    saved_eager_out = _clone_list_grouped(_eager_out)
                                del _eager_out
                                g = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g, pool=pool):
                                    static_out = body_fn(static_in)
                        else:
                            _tmp_in = _clone_list_grouped(static_in)
                            _eager_out = body_fn(_tmp_in)
                            del _tmp_in
                            if len(_CUDA_COMPILED_FN_CACHE) != n_comp_before:
                                _tmp_in2 = _clone_list_grouped(static_in)
                                _eager_out = body_fn(_tmp_in2)
                                del _tmp_in2
                            if reuse_warmup_outputs:
                                saved_eager_out = _clone_list_grouped(_eager_out)
                            del _eager_out
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=pool):
                                static_out = body_fn(static_in)
                    torch.cuda.current_stream(device=dev_idx).wait_stream(cap_stream)
                    if cur_stream is not None:
                        _record_tensors_on_cuda_stream(static_in, cur_stream)
                        _record_tensors_on_cuda_stream(static_out, cur_stream)
                    slot["graph"] = g
                    slot["static_in"] = static_in
                    slot["static_out"] = static_out
                    if saved_eager_out is not None:
                        return saved_eager_out
                    g.replay()
                    if clone_outputs:
                        return _clone_list_grouped(static_out)
                    if cur_stream is not None:
                        _record_tensors_on_cuda_stream(static_out, cur_stream)
                    return list(static_out)
        except Exception as exc:
            has_live_pool_graph = any(
                s_rem.get("dev_idx") == dev_idx
                and s_rem.get("stream_id") == cur_stream_id
                and s_rem.get("pool_tag") == str(pool_tag)
                and s_rem.get("graph") is not None
                for s_rem in _CUDA_GRAPH_CACHE.values()
            )
            if not has_live_pool_graph:
                _CUDA_GRAPH_POOL_BY_DEV.pop(pool_key, None)
            print(f"[AOBA CUDA Graph] Capture fallback for {key[0]}: {type(exc).__name__}: {exc}", flush=True)
            slot["failed"] = True
            return body_fn(live_inputs)

    static_in = slot["static_in"]
    static_out = slot["static_out"]
    with torch.cuda.device(dev_idx), torch.no_grad():
        _foreach_copy_grouped(static_in, live_inputs)
        slot["graph"].replay()
        if clone_outputs:
            return _clone_list_grouped(static_out)
        if cur_stream is not None:
            _record_tensors_on_cuda_stream(static_out, cur_stream)
        return list(static_out)


def run_cuda_graph_train_step(
    key: tuple,
    live_inputs: list[torch.Tensor],
    train_body_fn,
    *,
    warmup_calls: int = 1,
    optimizer: Any = None,
) -> list[torch.Tensor]:
    """Execute one autograd + optimizer training step via a lazily captured device-scoped CUDA Graph.

    Runs `warmup_calls` real eager training steps first so fused AdamW state buffers and cuDNN
    convolution heuristics are fully initialized on GPU before stream capture (or performs one
    uncaptured snapshot-restored warmup pass inside the capture call when `optimizer` is given).
    Because CUDA Graph capture only records kernels without executing them, calling `g.replay()`
    immediately after capture applies the exact single gradient update for the capture step with
    zero extra steps.
    """
    dev_idx = resolve_device_index(live_inputs[0].device if live_inputs else None)
    if dev_idx in _CUDA_HIGHRES_STREAMING_DEVS:
        return train_body_fn(live_inputs)
    cur_stream = torch.cuda.current_stream(device=dev_idx) if torch.cuda.is_available() else None
    cur_stream_id = int(cur_stream.cuda_stream) if cur_stream is not None else 0
    scoped_key = (dev_idx, cur_stream_id) + key
    slot = _cg_cache_get(scoped_key)
    if slot is not None and slot.get("failed", False):
        return train_body_fn(live_inputs)

    if slot is None:
        slot = {
            "seen": 0,
            "graph": None,
            "failed": False,
            "dev_idx": dev_idx,
            "stream": torch.cuda.Stream(device=dev_idx),
        }
        if not _cg_cache_put(scoped_key, slot):
            return train_body_fn(live_inputs)

    if slot["graph"] is None:
        seen = int(slot["seen"])
        cap_stream = slot["stream"]
        eff_warmup = 0 if optimizer is not None else int(warmup_calls)
        if seen < eff_warmup:
            with torch.cuda.device(dev_idx):
                if seen == 0:
                    pass
                slot["seen"] = seen + 1
                cap_stream.wait_stream(torch.cuda.current_stream(device=dev_idx))
                with torch.cuda.stream(cap_stream):
                    out_w = train_body_fn(live_inputs)
                torch.cuda.current_stream(device=dev_idx).wait_stream(cap_stream)
                return out_w
        try:
            with torch.cuda.device(dev_idx):
                tr_pool_key = (dev_idx, cur_stream_id)
                pool = _CUDA_GRAPH_TRAIN_POOL_BY_DEV.get(tr_pool_key)
                if pool is None:
                    pool = torch.cuda.graphs.graph_pool_handle()
                    _CUDA_GRAPH_TRAIN_POOL_BY_DEV[tr_pool_key] = pool
                static_in = _clone_list_grouped([t.detach() for t in live_inputs])
                torch.cuda.synchronize(dev_idx)
                cap_stream.wait_stream(torch.cuda.current_stream(device=dev_idx))
                if seen == 0 and optimizer is not None:
                    p_list = [
                        p
                        for pg in optimizer.param_groups
                        for p in pg.get("params", ())
                        if isinstance(p, torch.Tensor)
                    ]
                    p_saved = _clone_list_grouped([p.detach() for p in p_list])
                    opt_saved = {
                        id(p): {
                            k: v.detach().clone()
                            for k, v in optimizer.state[p].items()
                            if isinstance(v, torch.Tensor)
                        }
                        for p in p_list
                        if p in optimizer.state
                    }
                    with torch.cuda.stream(cap_stream), cuda_graph_capture_prep_region():
                        _tmp_tr_in = _clone_list_grouped([t.detach() for t in static_in])
                        _ = train_body_fn(_tmp_tr_in)
                        del _tmp_tr_in
                        with torch.no_grad():
                            _foreach_copy_grouped([p.data for p in p_list], p_saved)
                            for p in p_list:
                                st_p = optimizer.state.get(p)
                                if not st_p:
                                    continue
                                sv_p = opt_saved.get(id(p))
                                for k, v in st_p.items():
                                    if isinstance(v, torch.Tensor):
                                        if sv_p is not None and k in sv_p:
                                            v.copy_(sv_p[k])
                                        else:
                                            v.zero_()
                    del p_saved, opt_saved
                with torch.cuda.stream(cap_stream):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        static_out = train_body_fn(static_in)
                torch.cuda.current_stream(device=dev_idx).wait_stream(cap_stream)
                slot["graph"] = g
                slot["static_in"] = static_in
                slot["static_out"] = static_out
                g.replay()
                return list(static_out)
        except Exception as exc:
            print(f"[AOBA CUDA Graph] Train capture fallback for {key[0]}: {type(exc).__name__}: {exc}", flush=True)
            slot["failed"] = True
            return train_body_fn(live_inputs)

    static_in = slot["static_in"]
    static_out = slot["static_out"]
    with torch.cuda.device(dev_idx):
        with torch.no_grad():
            for dst, src in zip(static_in, live_inputs):
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
        slot["graph"].replay()
        return list(static_out)


def maybe_cuda_compile(fn, *, device: torch.device | str | None = None):
    """Return a lazily `torch.compile`-fused version of pure-tensor `fn` on CUDA (no-op on CPU/MPS).

    Disabled when `AOBA_DISABLE_TORCH_COMPILE=1`. Falls back cleanly to eager `fn` if Inductor/Triton
    is unavailable on the host system.
    """
    if device is not None:
        dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    else:
        dev_type = "cuda" if torch.cuda.is_available() else "cpu"
    if dev_type != "cuda" or os.environ.get("AOBA_DISABLE_TORCH_COMPILE") == "1":
        return fn
    try:
        from aoba.autotune import get_tuned_flag

        if not bool(get_tuned_flag("enable_torch_compile", True, device)):
            return fn
    except Exception:
        pass
    fid = id(fn)
    cached = _CUDA_COMPILED_FN_CACHE.get(fid)
    if cached is not None:
        return cached
    try:
        compiled = torch.compile(fn, dynamic=False)
    except Exception:
        compiled = fn
    _CUDA_COMPILED_FN_CACHE[fid] = compiled
    return compiled


def apply_runtime_tuning(device: torch.device | str | None = None) -> HardwareProfile:
    """Apply thread-count and backend tuning matched to the host hardware and active device."""
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(resolve_device_index(dev))
    hw = detect_hardware_profile(dev)
    allow_tf32 = True
    try:
        from aoba.autotune import get_tuned_flag, load_autotune_config

        load_autotune_config(dev)
        allow_tf32 = bool(get_tuned_flag("allow_tf32", True, dev))
    except Exception:
        allow_tf32 = True
    # Pin CPU intra-op threads to performance cores (avoids E-core straggler slowdown on Apple Silicon)
    try:
        torch.set_num_threads(max(hw.perf_cores, 1))
    except Exception:
        pass
    if str(device or hw.backend).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        try:
            torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        except Exception:
            pass
        try:
            torch._dynamo.config.recompile_limit = max(int(getattr(torch._dynamo.config, "recompile_limit", 8)), 64)
            torch._dynamo.config.cache_size_limit = max(int(getattr(torch._dynamo.config, "cache_size_limit", 8)), 64)
        except Exception:
            pass
    return hw
