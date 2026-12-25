#!/usr/bin/env python3
"""End-to-End Web GUI Workbench for AOBA: Configure, Launch, Monitor & Live 3-Globe CPU Preview.

Zero-dependency stdlib HTTP server + HTML5 Canvas workbench offering:
1. Interactive SCVT `glevel` globe + CRM subgrid scale + vertical levels visual configurator
2. Planetary/orbital/dynamic-SIA ice-sheet presets & acceleration curve preview
3. Output streams, time-mean vs instantaneous Zarr cadence, and storage estimator
4. Searchable 188-parameter TOML registry editor & live TOML export
5. Model Run Launcher + Live Process Monitor (CSV trajectories & `run.log` tail)
6. Idle-CPU background SCVT->LatLon regridder driving 3 slowly rotating Orthographic Earth globes
   for `T2` (surface air temperature), `OLR` (outgoing longwave radiation), and `LAI` (leaf area index),
   compatible with both new `--config` runs (`live_preview.npz`) and existing Zarr runs (`PID ...`).
"""

from __future__ import annotations

import argparse
import base64
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import tomllib
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from aoba.calendar import AobaCalendar  # noqa: E402
from aoba.co2_forcing import fetch_latest_co2_sources, get_co2_catalog_summary  # noqa: E402
from aoba.ozone_forcing import fetch_input4mips_ozone_climatology, get_ozone_status_summary  # noqa: E402
from aoba.param_docs import PARAM_DOCS  # noqa: E402
from aoba.params import (  # noqa: E402
    EXPERIMENT_CATALOG,
    MODE_CATALOG,
    SECTION_META,
    _NATIVE_CRM_DISTILL_CLOSURE_VERSION,
    build_configs_from_dict,
    compose_mode_and_experiment,
    default_config_dict,
    default_toml_path,
    dump_aoba_toml,
    is_mode_experiment_compatible,
    load_aoba_toml,
    load_aoba_toml_overlay,
    local_user_toml_path,
    merge_config_dicts,
    save_aoba_toml,
)
from aoba.runtime import compute_optimal_chunks, detect_hardware_profile, get_cache_dir, get_output_dir  # noqa: E402


def _coerce_like_default(val: Any, default_val: Any) -> Any:
    """Coerce JSON payload values back into the exact Python type of `default_val`."""
    if isinstance(default_val, tuple):
        if isinstance(val, str):
            parts = [p.strip() for p in val.strip("[]() ").split(",") if p.strip()]
            raw_seq = [float(p) for p in parts]
        elif isinstance(val, (list, tuple)):
            raw_seq = [float(x) for x in val]
        else:
            raw_seq = list(default_val)
        if len(raw_seq) != len(default_val):
            raw_seq = (raw_seq + list(default_val))[: len(default_val)]
        return tuple(float(x) for x in raw_seq)
    if isinstance(default_val, bool):
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "on")
        return bool(val)
    if isinstance(default_val, int):
        return int(round(float(val)))
    if isinstance(default_val, float):
        return float(val)
    return str(val)


def sanitize_config_dict(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge arbitrary partial dict onto baseline defaults and coerce every known key's type."""
    defaults = default_config_dict()
    merged = merge_config_dicts(defaults, raw)
    for sec, sec_defaults in defaults.items():
        for k, def_v in sec_defaults.items():
            try:
                merged[sec][k] = _coerce_like_default(merged[sec][k], def_v)
            except (TypeError, ValueError):
                merged[sec][k] = def_v
    if "ossp" in merged and "crm_distill_closure_version" in merged["ossp"]:
        merged["ossp"]["crm_distill_closure_version"] = max(
            int(merged["ossp"]["crm_distill_closure_version"]),
            _NATIVE_CRM_DISTILL_CLOSURE_VERSION,
        )
    return merged


def count_modified_keys(cfg: dict[str, dict[str, Any]]) -> int:
    """Count how many keys differ from factory defaults."""
    defaults = default_config_dict()
    n = 0
    for sec, sec_defaults in defaults.items():
        cur_sec = cfg.get(sec, {})
        for k, def_v in sec_defaults.items():
            cur_v = cur_sec.get(k, def_v)
            if isinstance(def_v, tuple):
                cur_t = tuple(float(x) for x in cur_v) if isinstance(cur_v, (list, tuple)) else def_v
                if len(cur_t) != len(def_v) or any(abs(a - b) > 1e-12 * max(1.0, abs(b)) for a, b in zip(cur_t, def_v)):
                    n += 1
            elif isinstance(def_v, float):
                if abs(float(cur_v) - float(def_v)) > 1e-12 * max(1.0, abs(float(def_v))):
                    n += 1
            elif cur_v != def_v:
                n += 1
    return n


# =============================================================================
# CPU-Only SCVT -> Equirectangular Regridder & Live Run Monitor Engine
# =============================================================================
class CPUGlobePreviewEngine:
    """Runs strictly on CPU (`numpy`/`scipy`) to convert SCVT simulation outputs into live raster maps."""

    GRID_H = 360
    GRID_W = 720

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mesh_cache: dict[tuple[int, float, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._frame_cache: dict[tuple[str, str, int, float], dict[str, Any]] = {}
        d_lat = 180.0 / self.GRID_H
        d_lon = 360.0 / self.GRID_W
        lat_centers = np.linspace(90.0 - 0.5 * d_lat, -90.0 + 0.5 * d_lat, self.GRID_H, dtype=np.float64)
        lon_centers = np.linspace(-180.0 + 0.5 * d_lon, 180.0 - 0.5 * d_lon, self.GRID_W, dtype=np.float64)
        lon2d, lat2d = np.meshgrid(lon_centers, lat_centers)
        lat_r = np.deg2rad(lat2d.ravel())
        lon_r = np.deg2rad(lon2d.ravel())
        self._target_xyz = np.stack(
            [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
            axis=-1,
        )

    def _get_interp_weights(
        self, lat_deg: np.ndarray, lon_deg: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build or fetch cached 3-neighbor spherical IDW weights + nearest index on CPU."""
        sig = (int(lat_deg.size), round(float(lat_deg[0]), 4), round(float(lon_deg[-1]), 4))
        with self._lock:
            cached = self._mesh_cache.get(sig)
        if cached is not None:
            return cached

        lat_r = np.deg2rad(lat_deg.astype(np.float64))
        lon_r = np.deg2rad(lon_deg.astype(np.float64))
        src_xyz = np.stack(
            [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
            axis=-1,
        )

        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(src_xyz)
            dists, idxs = tree.query(self._target_xyz, k=3, workers=2)
        except Exception:
            # Pure-NumPy fallback via chordal cosine dot product
            dots = self._target_xyz @ src_xyz.T
            idxs = np.argpartition(-dots, kth=2, axis=1)[:, :3]
            row_idx = np.arange(dots.shape[0])[:, None]
            d_cos = np.clip(dots[row_idx, idxs], -1.0, 1.0)
            dists = np.sqrt(np.maximum(2.0 * (1.0 - d_cos), 0.0))

        nn1 = idxs[:, 0].astype(np.int32)
        w = 1.0 / (dists * dists + 1.0e-5)
        w /= w.sum(axis=1, keepdims=True)
        res = (idxs.astype(np.int32), w.astype(np.float32), nn1)
        with self._lock:
            self._mesh_cache[sig] = res
        return res

    @staticmethod
    def _quantize_u8(arr: np.ndarray, vmin: float, vmax: float) -> str:
        safe = np.nan_to_num(arr, nan=vmin, posinf=vmax, neginf=vmin)
        norm = np.clip((safe - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        u8 = np.rint(norm * 255.0).astype(np.uint8)
        return base64.b64encode(u8.tobytes()).decode("ascii")

    def regrid_fields(
        self,
        lat_deg: np.ndarray,
        lon_deg: np.ndarray,
        t2_c: np.ndarray,
        precip: np.ndarray,
        lai: np.ndarray,
        surf_type: np.ndarray,
        esm_range: tuple[float, float] = (0.0, 7.0),
        esm_land_only: bool = True,
        *,
        esm_mask_mode: str | None = None,
        olr: np.ndarray | None = None,
        sst_c: np.ndarray | None = None,
        seaice_frac: np.ndarray | None = None,
        ocn_speed_ms: np.ndarray | None = None,
        ocn_lat_deg: np.ndarray | None = None,
        ocn_lon_deg: np.ndarray | None = None,
        ocn_wet: np.ndarray | None = None,
        ocn_is_wind: bool = False,
        lwp_gm2: np.ndarray | None = None,
        iwp_gm2: np.ndarray | None = None,
        swe_land: np.ndarray | None = None,
        z_topo: np.ndarray | None = None,
        h_canopy: np.ndarray | None = None,
        soil_wet: np.ndarray | None = None,
        wave_hs_m: np.ndarray | None = None,
        u10_u: np.ndarray | None = None,
        u10_v: np.ndarray | None = None,
        u250_u: np.ndarray | None = None,
        u250_v: np.ndarray | None = None,
        ocn_u_ms: np.ndarray | None = None,
        ocn_v_ms: np.ndarray | None = None,
        ocn_depth_m: np.ndarray | None = None,
        lightning_km2yr: np.ndarray | None = None,
        sprite_km2yr: np.ndarray | None = None,
        elves_km2yr: np.ndarray | None = None,
        blue_jet_km2yr: np.ndarray | None = None,
        gigantic_jet_km2yr: np.ndarray | None = None,
        solar_decl_deg: float | None = None,
        subsolar_lon_deg: float | None = None,
        nation_id: np.ndarray | None = None,
        pop_density_km2: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Regrid irregular SCVT cell arrays onto `[180, 360]` on CPU and encode compact Uint8 rasters for 6 globes."""
        t0 = time.perf_counter()
        mask_mode = esm_mask_mode if esm_mask_mode in ("land", "ocean", "global") else ("land" if esm_land_only else "global")
        idxs, w, nn1 = self._get_interp_weights(lat_deg, lon_deg)

        t2_grid = (t2_c[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
        precip_grid = (precip[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
        surf_grid = surf_type[nn1].reshape(self.GRID_H, self.GRID_W).astype(np.uint8)
        olr_arr = olr if olr is not None else np.full_like(t2_c, 240.0)
        olr_grid = (olr_arr[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)

        # Coastline edge detection directly on CPU raster (`surf_type == 0` vs terrestrial `>= 1`)
        is_land = surf_grid >= 1
        coast = np.zeros_like(surf_grid)
        diff_x = is_land != np.roll(is_land, 1, axis=1)
        diff_y = np.zeros_like(is_land)
        diff_y[1:, :] = is_land[1:, :] != is_land[:-1, :]
        coast[(diff_x | diff_y)] = 1

        # Ocean globes (SST + Sea Ice, Surface Current Speed): use native fine OGCM mesh (e.g. G7 28 km) when present!
        has_native_ocn = (
            ocn_lat_deg is not None
            and ocn_lon_deg is not None
            and ocn_lat_deg.shape[0] > 0
        )
        o_idxs = o_w = o_nn1 = None
        if has_native_ocn:
            o_idxs, o_w, o_nn1 = self._get_interp_weights(ocn_lat_deg, ocn_lon_deg)
        if has_native_ocn and sst_c is not None and sst_c.shape[0] == ocn_lat_deg.shape[0]:
            sst_grid = (sst_c[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            ice_arr = seaice_frac if (seaice_frac is not None and seaice_frac.shape[0] == ocn_lat_deg.shape[0]) else np.zeros_like(sst_c)
            ice_grid = (ice_arr[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            spd_arr = ocn_speed_ms if (ocn_speed_ms is not None and ocn_speed_ms.shape[0] == ocn_lat_deg.shape[0]) else np.zeros_like(sst_c)
            spd_grid = (spd_arr[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            if ocn_wet is not None and ocn_wet.shape[0] == ocn_lat_deg.shape[0]:
                owet_grid = (ocn_wet[o_nn1] > 0).reshape(self.GRID_H, self.GRID_W).astype(np.uint8)
            else:
                owet_grid = (surf_grid == 0).astype(np.uint8)
            ocn_res_lbl = f"Native Ocean ({ocn_lat_deg.shape[0]:,} cells)"
        else:
            sst_arr = sst_c if sst_c is not None else t2_c
            sst_grid = (sst_arr[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            ice_arr = seaice_frac if seaice_frac is not None else np.zeros_like(t2_c)
            ice_grid = (ice_arr[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            spd_arr = ocn_speed_ms if ocn_speed_ms is not None else np.zeros_like(t2_c)
            spd_grid = (spd_arr[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            owet_grid = (surf_grid == 0).astype(np.uint8)
            ocn_res_lbl = f"Host Grid ({lat_deg.shape[0]:,} cells)"

        # Selectable 6th ESM globe field: supports both host SCVT mesh AND native fine OGCM mesh!
        if has_native_ocn and o_idxs is not None and lai.shape[0] == ocn_lat_deg.shape[0] and lai.shape[0] != lat_deg.shape[0]:
            lai_grid = (lai[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
        else:
            lai_nn = np.where(surf_type == 1, lai, 0.0) if mask_mode == "land" else lai
            lai_grid = (lai_nn[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
        if mask_mode == "land":
            lai_grid = np.where(surf_grid == 1, lai_grid, 0.0)
        elif mask_mode == "ocean":
            lai_grid = np.where(owet_grid == 1, lai_grid, float(esm_range[0]))

        o_land = owet_grid == 0
        ocn_coast = np.zeros_like(owet_grid)
        odx = o_land != np.roll(o_land, 1, axis=1)
        ody = np.zeros_like(o_land)
        ody[1:, :] = o_land[1:, :] != o_land[:-1, :]
        ocn_coast[(odx | ody)] = 1

        spd_max = 30.0 if ocn_is_wind else 1.2
        extra_b64: dict[str, Any] = {}
        if lwp_gm2 is not None and lwp_gm2.shape[0] == lat_deg.shape[0]:
            lwp_g = (lwp_gm2[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["lwp_b64"] = self._quantize_u8(lwp_g, 0.0, 400.0)
        if iwp_gm2 is not None and iwp_gm2.shape[0] == lat_deg.shape[0]:
            iwp_g = (iwp_gm2[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["iwp_b64"] = self._quantize_u8(iwp_g, 0.0, 200.0)
        if swe_land is not None and swe_land.shape[0] == lat_deg.shape[0]:
            swe_g = (swe_land[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["swe_b64"] = self._quantize_u8(swe_g, 0.0, 150.0)
        if z_topo is not None and z_topo.shape[0] == lat_deg.shape[0]:
            zt_g = (z_topo[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["ztopo_b64"] = self._quantize_u8(zt_g, 0.0, 5000.0)
        if h_canopy is not None and h_canopy.shape[0] == lat_deg.shape[0]:
            hc_g = (np.maximum(h_canopy, 0.0)[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["hcan_b64"] = self._quantize_u8(hc_g, 0.0, 35.0)
        if soil_wet is not None and soil_wet.shape[0] == lat_deg.shape[0]:
            sw_g = (np.clip(soil_wet, 0.0, 1.0)[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["soilw_b64"] = self._quantize_u8(sw_g, 0.0, 1.0)
        if wave_hs_m is not None and wave_hs_m.shape[0] == lat_deg.shape[0]:
            wv_g = (wave_hs_m[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["wave_b64"] = self._quantize_u8(wv_g, 0.0, 10.0)
        if lightning_km2yr is not None and lightning_km2yr.shape[0] == lat_deg.shape[0]:
            # Log-compressed lightning intensity so both light storms and intense cores glow crisply
            lgt_pos = np.maximum(lightning_km2yr, 0.0)
            lgt_g = (lgt_pos[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            lgt_log = np.log1p(lgt_g / 1.5) / math.log1p(250.0 / 1.5)
            extra_b64["light_b64"] = self._quantize_u8(lgt_log, 0.0, 1.0)
        if sprite_km2yr is not None and sprite_km2yr.shape[0] == lat_deg.shape[0]:
            spr_pos = np.maximum(sprite_km2yr, 0.0)
            spr_g = (spr_pos[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            spr_log = np.log1p(spr_g / 0.05) / math.log1p(12.0 / 0.05)
            extra_b64["sprite_b64"] = self._quantize_u8(spr_log, 0.0, 1.0)
        if elves_km2yr is not None and elves_km2yr.shape[0] == lat_deg.shape[0]:
            elv_pos = np.maximum(elves_km2yr, 0.0)
            elv_g = (elv_pos[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            elv_log = np.log1p(elv_g / 0.05) / math.log1p(15.0 / 0.05)
            extra_b64["elves_b64"] = self._quantize_u8(elv_log, 0.0, 1.0)
        if blue_jet_km2yr is not None and blue_jet_km2yr.shape[0] == lat_deg.shape[0]:
            bj_pos = np.maximum(blue_jet_km2yr, 0.0)
            bj_g = (bj_pos[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            bj_log = np.log1p(bj_g / 0.03) / math.log1p(8.0 / 0.03)
            extra_b64["bjet_b64"] = self._quantize_u8(bj_log, 0.0, 1.0)
        if gigantic_jet_km2yr is not None and gigantic_jet_km2yr.shape[0] == lat_deg.shape[0]:
            gj_pos = np.maximum(gigantic_jet_km2yr, 0.0)
            gj_g = (gj_pos[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            gj_log = np.log1p(gj_g / 0.005) / math.log1p(2.0 / 0.005)
            extra_b64["gjet_b64"] = self._quantize_u8(gj_log, 0.0, 1.0)
        if u10_u is not None and u10_v is not None and u10_u.shape[0] == lat_deg.shape[0]:
            wu_g = (u10_u[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            wv_g = (u10_v[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            wspd_g = np.hypot(wu_g, wv_g)
            extra_b64["wind_u_b64"] = self._quantize_u8(wu_g, -30.0, 30.0)
            extra_b64["wind_v_b64"] = self._quantize_u8(wv_g, -30.0, 30.0)
            extra_b64["wind_spd_b64"] = self._quantize_u8(wspd_g, 0.0, 30.0)
        if u250_u is not None and u250_v is not None and u250_u.shape[0] == lat_deg.shape[0]:
            ju_g = (u250_u[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            jv_g = (u250_v[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            extra_b64["jet_u_b64"] = self._quantize_u8(ju_g, -70.0, 70.0)
            extra_b64["jet_v_b64"] = self._quantize_u8(jv_g, -70.0, 70.0)
        if ocn_u_ms is not None and ocn_v_ms is not None:
            if has_native_ocn and o_idxs is not None and ocn_u_ms.shape[0] == ocn_lat_deg.shape[0]:
                ou_g = (ocn_u_ms[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
                ov_g = (ocn_v_ms[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            elif ocn_u_ms.shape[0] == lat_deg.shape[0]:
                ou_g = (ocn_u_ms[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
                ov_g = (ocn_v_ms[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
            else:
                ou_g = ov_g = None
            if ou_g is not None and ov_g is not None:
                extra_b64["ocn_u_b64"] = self._quantize_u8(ou_g, -1.2, 1.2)
                extra_b64["ocn_v_b64"] = self._quantize_u8(ov_g, -1.2, 1.2)
        if ocn_depth_m is not None:
            if has_native_ocn and o_idxs is not None and ocn_depth_m.shape[0] == ocn_lat_deg.shape[0]:
                dp_g = (ocn_depth_m[o_idxs] * o_w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
                extra_b64["depth_b64"] = self._quantize_u8(dp_g, 0.0, 4000.0)
            elif ocn_depth_m.shape[0] == lat_deg.shape[0]:
                dp_g = (ocn_depth_m[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W)
                extra_b64["depth_b64"] = self._quantize_u8(dp_g, 0.0, 4000.0)
        if solar_decl_deg is not None:
            extra_b64["solar_decl_deg"] = round(float(solar_decl_deg), 3)
        if subsolar_lon_deg is not None:
            extra_b64["subsolar_lon_deg"] = round(float(subsolar_lon_deg), 3)
        if nation_id is not None and nation_id.shape[0] == lat_deg.shape[0]:
            nid_arr = np.asarray(nation_id, dtype=np.int16)
            nat_grid = nid_arr[nn1].reshape(self.GRID_H, self.GRID_W)
            nat_grid = np.where(surf_grid == 1, nat_grid, np.int16(-1))
            nat_u8 = np.where(nat_grid >= 0, np.clip(nat_grid, 0, 254), 255).astype(np.uint8)
            extra_b64["nation_id_b64"] = base64.b64encode(nat_u8.tobytes()).decode("ascii")
            border = np.zeros((self.GRID_H, self.GRID_W), dtype=np.uint8)
            nat_l = np.roll(nat_grid, 1, axis=1)
            nat_r = np.roll(nat_grid, -1, axis=1)
            b_h = (nat_grid >= 0) & (((nat_l >= 0) & (nat_l != nat_grid)) | ((nat_r >= 0) & (nat_r != nat_grid)))
            b_v = np.zeros_like(b_h)
            b_v[1:, :] |= (nat_grid[1:, :] >= 0) & (nat_grid[:-1, :] >= 0) & (nat_grid[1:, :] != nat_grid[:-1, :])
            b_v[:-1, :] |= (nat_grid[:-1, :] >= 0) & (nat_grid[1:, :] >= 0) & (nat_grid[:-1, :] != nat_grid[1:, :])
            border[(b_h | b_v) & (coast == 0)] = 1
            extra_b64["border_b64"] = base64.b64encode(border.tobytes()).decode("ascii")
        if pop_density_km2 is not None and pop_density_km2.shape[0] == lat_deg.shape[0]:
            pd_pos = np.maximum(np.asarray(pop_density_km2, dtype=np.float32), 0.0)
            pd_g = np.where(surf_grid == 1, (pd_pos[idxs] * w).sum(axis=1).reshape(self.GRID_H, self.GRID_W), 0.0)
            u_idx = np.where(
                pd_g > 80.0,
                np.clip(np.log(np.maximum(pd_g, 80.0) / 80.0) / math.log(2500.0 / 80.0), 0.0, 1.0),
                0.0,
            )
            extra_b64["urban_b64"] = self._quantize_u8(u_idx, 0.0, 1.0)
            extra_b64["pop_dens_b64"] = self._quantize_u8(np.log1p(pd_g) / math.log1p(5000.0), 0.0, 1.0)

        cpu_ms = (time.perf_counter() - t0) * 1000.0
        lo3, hi3 = float(esm_range[0]), float(esm_range[1])
        return {
            "width": self.GRID_W,
            "height": self.GRID_H,
            "t2_range": [-45.0, 40.0],
            "ir_range": [110.0, 320.0],
            "precip_range": [0.0, 25.0],
            "sst_range": [-2.0, 32.0],
            "ocn_spd_range": [0.0, spd_max],
            "ocn_is_wind": bool(ocn_is_wind),
            "ocn_res_lbl": ocn_res_lbl,
            "lai_range": [lo3, hi3],
            "esm_land_only": bool(mask_mode == "land"),
            "esm_mask_mode": mask_mode,
            "t2_b64": self._quantize_u8(t2_grid, -45.0, 40.0),
            "ir_b64": self._quantize_u8(olr_grid, 110.0, 320.0),
            "precip_b64": self._quantize_u8(precip_grid, 0.0, 25.0),
            "sst_b64": self._quantize_u8(sst_grid, -2.0, 32.0),
            "seaice_b64": self._quantize_u8(ice_grid, 0.0, 1.0),
            "ocn_spd_b64": self._quantize_u8(spd_grid, 0.0, spd_max),
            "lai_b64": self._quantize_u8(lai_grid, lo3, hi3),
            "surf_b64": base64.b64encode(surf_grid.tobytes()).decode("ascii"),
            "coast_b64": base64.b64encode(coast.tobytes()).decode("ascii"),
            "ocn_wet_b64": base64.b64encode(owet_grid.tobytes()).decode("ascii"),
            "ocn_coast_b64": base64.b64encode(ocn_coast.tobytes()).decode("ascii"),
            "cpu_regrid_ms": round(cpu_ms, 2),
            **extra_b64,
        }


_ESM_GLOBE_SPECS: dict[str, tuple[str, float, float, str]] = {
    "lai": ("LAI [m² m⁻²]", 0.0, 7.0, "land"),
    "h_canopy": ("Canopy Height [m]", 0.0, 35.0, "land"),
    "f_evg": ("Evergreen Frac [-]", 0.0, 1.0, "land"),
    "f_c4": ("C₄ Grass Frac [-]", 0.0, 1.0, "land"),
    "o3_tco_du": ("Total Ozone O₃ [DU]", 150.0, 420.0, "global"),
    "lightning_flash_rate": ("Lightning [fl km⁻² yr⁻¹]", 0.0, 40.0, "global"),
    "sprite_rate": ("Red Sprites & Halos [ev km⁻² yr⁻¹]", 0.0, 2.0, "global"),
    "elves_rate": ("ELVES (EMP Rings) [ev km⁻² yr⁻¹]", 0.0, 4.0, "global"),
    "blue_jet_rate": ("Blue Jets [ev km⁻² yr⁻¹]", 0.0, 1.5, "global"),
    "gigantic_jet_rate": ("Gigantic Jets [ev km⁻² yr⁻¹]", 0.0, 0.3, "global"),
    "volc_aod": ("Volcanic / Aero AOD (550nm)", 0.0, 0.4, "global"),
    "f_wetland": ("Wetland/Lake Frac [-]", 0.0, 0.85, "land"),
    "d18o_precip_permil": ("Precip δ¹⁸O [‰]", -45.0, 2.0, "global"),
    "co2_sfc_ppmv": ("Surface CO₂ [ppmv]", 260.0, 460.0, "global"),
    "ocn_chl_sfc": ("Ocean Chl [mg m⁻³]", 0.0, 2.0, "ocean"),
    "ocn_o2_sfc": ("Ocean O₂ [mmol m⁻³]", 140.0, 360.0, "ocean"),
    "wave_hs_m": ("Wave Height H_s [m]", 0.0, 8.0, "ocean"),
    "pop_density_km2": ("Pop Density [人/km²]", 0.0, 1500.0, "land"),
    "nation_id": ("Nation Block ID [-]", 0.0, 31.0, "land"),
    "tfp_climate_level_mult": ("Climate TFP Mult Ω [-]", 0.65, 1.02, "land"),
}
_FL_M2S_TO_KM2YR = 1.0e6 * 365.2425 * 86400.0


def _compute_obs_benchmark(csv_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare active run's recent global climate means against Earth observational reference ranges."""
    refs = [
        ("ts_k", "Surface T_s [K]", "ERA5 (1981–2010)", 286.5, 289.2, 287.8),
        ("olr_wm2", "TOA OLR [W m⁻²]", "CERES EBAF", 234.0, 245.0, 239.7),
        ("asr_wm2", "TOA ASR [W m⁻²]", "CERES EBAF", 235.0, 246.0, 240.5),
        ("precip_mm_d", "Precip [mm d⁻¹]", "GPCP v2.3", 2.45, 3.05, 2.72),
        ("lai", "Land LAI [m² m⁻²]", "MODIS/GLASS", 1.20, 2.20, 1.65),
        ("seaice_mkm2", "Sea-Ice [Mkm²]", "NSIDC CDR", 17.0, 27.0, 22.0),
    ]
    rows: list[dict[str, Any]] = []
    for key, label, src, lo, hi, obs_mid in refs:
        vals = csv_data.get(key) or []
        if not vals:
            continue
        tail = [float(x) for x in vals[-min(len(vals), 365):]]
        mean_v = sum(tail) / max(len(tail), 1)
        in_band = (lo <= mean_v <= hi)
        rows.append({
            "key": key,
            "label": label,
            "obs_source": src,
            "obs_mid": obs_mid,
            "obs_range": f"{lo:g}–{hi:g}",
            "model_mean": round(mean_v, 2),
            "bias": round(mean_v - obs_mid, 2),
            "status": "ok" if in_band else "warn",
        })
    return rows


def _find_zarr_frames(out_root: Path, kind: str) -> list[dict[str, Any]]:
    """List available `(store_path, time_idx, label, sim_days)` across `single` or `yearly` Zarr stores."""
    import xarray as xr

    frames: list[dict[str, Any]] = []
    stores: list[tuple[str, Path]] = []
    single_store = out_root / f"{kind}.zarr"
    if single_store.exists():
        stores.append(("single", single_store))
    for ydir in sorted(out_root.glob("year_*")):
        p = ydir / f"{kind}.zarr"
        if p.exists():
            stores.append((ydir.name, p))

    for tag, store in stores:
        try:
            ds = xr.open_zarr(store, consolidated=False, decode_times=False)
            t_vals = ds["time"].values if "time" in ds else np.arange(ds.sizes.get("time", 0), dtype=np.float64)
            for idx, tv in enumerate(t_vals):
                frames.append({
                    "store": str(store),
                    "local_idx": int(idx),
                    "global_idx": len(frames),
                    "sim_days": float(tv),
                    "label": f"{tag} #{idx + 1} ({float(tv):.1f}d)",
                })
            ds.close()
        except Exception:
            continue
    return frames


def _load_zarr_frame_payload(
    out_root: Path,
    frame_info: dict[str, Any],
    kind: str,
    esm_field: str = "lai",
) -> dict[str, Any]:
    """Extract 2D/surface arrays (including fine-ocean fields and TLE rates) from a Zarr slice."""
    import xarray as xr

    store = Path(frame_info["store"])
    idx = int(frame_info["local_idx"])
    ds = xr.open_zarr(store, consolidated=False, decode_times=False)
    try:
        lat_deg = np.asarray(ds["lat_cell"].values, dtype=np.float32)
        lon_deg = np.asarray(ds["lon_cell"].values, dtype=np.float32)
        n_cell = int(lat_deg.shape[0])

        # Optional fine-ocean mesh coordinates for native OGCM fields (e.g. ocn_chl_sfc, ocn_o2_sfc)
        ocn_lat_deg: np.ndarray | None = None
        ocn_lon_deg: np.ndarray | None = None
        ocn_wet: np.ndarray | None = None
        if "ocn_lat_cell" in ds and "ocn_lon_cell" in ds:
            ocn_lat_deg = np.asarray(ds["ocn_lat_cell"].values, dtype=np.float32)
            ocn_lon_deg = np.asarray(ds["ocn_lon_cell"].values, dtype=np.float32)
        elif (out_root / "mesh_ocean.zarr").exists():
            mo = xr.open_zarr(out_root / "mesh_ocean.zarr", consolidated=False)
            if "lat_cell" in mo and "lon_cell" in mo:
                ocn_lat_deg = np.asarray(mo["lat_cell"].values, dtype=np.float32)
                ocn_lon_deg = np.asarray(mo["lon_cell"].values, dtype=np.float32)
                if "wet_c" in mo:
                    ocn_wet = np.asarray(mo["wet_c"].values[0], dtype=np.uint8)
            mo.close()
        elif (out_root / "live_preview.npz").exists():
            try:
                with np.load(out_root / "live_preview.npz") as zlp:
                    if "ocn_lat_deg" in zlp and "ocn_lon_deg" in zlp:
                        ocn_lat_deg = np.asarray(zlp["ocn_lat_deg"], dtype=np.float32)
                        ocn_lon_deg = np.asarray(zlp["ocn_lon_deg"], dtype=np.float32)
                        if "ocn_wet" in zlp:
                            ocn_wet = np.asarray(zlp["ocn_wet"], dtype=np.uint8)
            except Exception:
                pass
        n_ocn = int(ocn_lat_deg.shape[0]) if ocn_lat_deg is not None else -1

        def _has_var(key: str) -> bool:
            if key == "pop_density_km2" and key not in ds and "population" in ds:
                pop_v = np.maximum(np.asarray(ds["population"].isel(time=idx).values, dtype=np.float64), 0.0)
                return (pop_v / np.maximum(area_cell_m2 * 1.0e-6, 1.0)).astype(np.float32), True
            if key == "nation_id" and key in ds:
                arr_n = np.asarray(ds["nation_id"].isel(time=idx).values, dtype=np.float32) if "time" in ds["nation_id"].dims else np.asarray(ds["nation_id"].values, dtype=np.float32)
                return np.where(arr_n >= 0, arr_n, np.float32("nan")), True
            if key in ds and ds[key].shape[-1] in (n_cell, n_ocn):
                return True
            if key == "ocn_o2_sfc" and "ocn_o2" in ds and ds["ocn_o2"].shape[-1] in (n_cell, n_ocn):
                return True
            if key == "volc_aod" and any(a in ds for a in ("aod_so4", "aod_ss", "aod_bc", "aod_oc")):
                return True
            if key == "f_wetland" and "f_lake" in ds:
                return True
            if key == "pop_density_km2" and "population" in ds and ds["population"].shape[-1] == n_cell:
                return True
            if key == "nation_id" and "nation_id" in ds and ds["nation_id"].shape[-1] == n_cell:
                return True
            return False

        avail_esm = [k for k in _ESM_GLOBE_SPECS if _has_var(k)]
        if "lai" not in avail_esm:
            avail_esm.insert(0, "lai")

        surf_type = None
        z_topo = None
        area_cell_m2 = None
        if "surf_type" in ds:
            surf_type = np.asarray(ds["surf_type"].values, dtype=np.int8)
        if "area_cell" in ds:
            area_cell_m2 = np.asarray(ds["area_cell"].values, dtype=np.float64)
        if (surf_type is None or area_cell_m2 is None) and (out_root / "mesh.zarr").exists():
            m = xr.open_zarr(out_root / "mesh.zarr", consolidated=False)
            if surf_type is None and "surf_type" in m:
                surf_type = np.asarray(m["surf_type"].values, dtype=np.int8)
            if "z_topo" in m:
                z_topo = np.asarray(m["z_topo"].values, dtype=np.float32)
            if area_cell_m2 is None and "area_cell" in m:
                area_cell_m2 = np.asarray(m["area_cell"].values, dtype=np.float64)
            m.close()
        if surf_type is None:
            surf_type = np.ones_like(lat_deg, dtype=np.int8)
        if area_cell_m2 is None:
            area_cell_m2 = np.full(n_cell, (4.0 * math.pi * 6371220.0 ** 2) / max(n_cell, 1), dtype=np.float64)

        t_ocn = np.asarray(ds["t_ocean_ml"].isel(time=idx).values, dtype=np.float32) if "t_ocean_ml" in ds else np.full_like(lat_deg, 288.0)
        t_can = np.asarray(ds["t_canopy"].isel(time=idx).values, dtype=np.float32) if "t_canopy" in ds else t_ocn
        t_sfc = np.where(surf_type == 0, t_ocn, t_can)

        if "temp" in ds:
            temp0 = np.asarray(ds["temp"].isel(time=idx, nz=0).values, dtype=np.float32)
            t2_k = 0.35 * t_sfc + 0.65 * temp0
        else:
            t2_k = t_sfc
        t2_c = t2_k - 273.15

        if "precip_mm_day" in ds:
            precip = np.asarray(ds["precip_mm_day"].isel(time=idx).values, dtype=np.float32)
        elif "precip_mm_day_sub" in ds:
            arr = np.asarray(ds["precip_mm_day_sub"].isel(time=idx).values, dtype=np.float32)
            precip = arr.mean(axis=tuple(range(1, arr.ndim)))
        else:
            precip = np.zeros_like(lat_deg, dtype=np.float32)

        def _extract_esm(key: str) -> tuple[np.ndarray | None, bool]:
            if key == "ocn_o2_sfc" and key not in ds and "ocn_o2" in ds:
                arr = np.asarray(ds["ocn_o2"].isel(time=idx).values, dtype=np.float32)
                return (arr[0] if arr.ndim >= 2 else arr), True
            if key == "volc_aod" and key not in ds:
                tot = None
                for ak in ("aod_ss", "aod_so4", "aod_bc", "aod_oc"):
                    if ak in ds:
                        v = np.asarray(ds[ak].isel(time=idx).values, dtype=np.float32)
                        tot = v if tot is None else (tot + v)
                if tot is not None:
                    return tot, True
            if key == "f_wetland":
                fw = np.asarray(ds["f_wetland"].isel(time=idx).values, dtype=np.float32) if "f_wetland" in ds else None
                fl = np.asarray(ds["f_lake"].isel(time=idx).values, dtype=np.float32) if "f_lake" in ds else None
                if fw is not None and fl is not None:
                    return np.clip(fw + fl, 0.0, 1.0), True
                if fw is not None:
                    return fw, True
                if fl is not None:
                    return fl, True
            if key in ("sprite_rate", "elves_rate", "blue_jet_rate", "gigantic_jet_rate"):
                if key in ds and ds[key].shape[-1] in (n_cell, n_ocn):
                    val = np.asarray(ds[key].isel(time=idx).values, dtype=np.float32)
                    if val.ndim >= 2:
                        val = val[0]
                    return val * _FL_M2S_TO_KM2YR, True
                return None, False
            if key == "pop_density_km2" and key not in ds and "population" in ds:
                pop_v = np.maximum(np.asarray(ds["population"].isel(time=idx).values, dtype=np.float64), 0.0)
                return (pop_v / np.maximum(area_cell_m2 * 1.0e-6, 1.0)).astype(np.float32), True
            if key == "nation_id" and key in ds:
                arr_n = np.asarray(ds["nation_id"].isel(time=idx).values, dtype=np.float32) if "time" in ds["nation_id"].dims else np.asarray(ds["nation_id"].values, dtype=np.float32)
                return np.where(arr_n >= 0, arr_n, np.float32("nan")), True
            if key in ds and ds[key].shape[-1] in (n_cell, n_ocn):
                val = np.asarray(ds[key].isel(time=idx).values, dtype=np.float32)
                if val.ndim >= 2:
                    val = val[0]
                if key == "lightning_flash_rate":
                    val = val * _FL_M2S_TO_KM2YR
                return val, True
            return None, False

        esm_missing = False
        if esm_field == "lai":
            if "lai" in ds:
                f3 = np.asarray(ds["lai"].isel(time=idx).values, dtype=np.float32)
            elif "lai_sub" in ds:
                arr = np.asarray(ds["lai_sub"].isel(time=idx).values, dtype=np.float32)
                f3 = arr.mean(axis=tuple(range(1, arr.ndim)))
            else:
                f3 = np.zeros_like(lat_deg, dtype=np.float32)
        else:
            f3_ext, found = _extract_esm(esm_field)
            if found and f3_ext is not None:
                f3 = f3_ext
            else:
                esm_missing = True
                f3 = np.zeros_like(lat_deg, dtype=np.float32)

        olr_arr = np.asarray(ds["olr"].isel(time=idx).values, dtype=np.float32) if "olr" in ds else np.full_like(lat_deg, 240.0)
        sst_c = t_ocn - 273.15
        if "m_seaice" in ds:
            seaice = np.clip(np.sqrt(np.maximum(np.asarray(ds["m_seaice"].isel(time=idx).values, dtype=np.float32), 0.0) / 500.0), 0.0, 1.0)
        elif "seaice_frac" in ds:
            seaice = np.clip(np.asarray(ds["seaice_frac"].isel(time=idx).values, dtype=np.float32), 0.0, 1.0)
        else:
            seaice = np.zeros_like(lat_deg, dtype=np.float32)

        lwp_gm2 = np.asarray(ds["lwp"].isel(time=idx).values, dtype=np.float32) * 1.0e3 if "lwp" in ds else None
        iwp_gm2 = np.asarray(ds["iwp"].isel(time=idx).values, dtype=np.float32) * 1.0e3 if "iwp" in ds else None
        swe_land = np.asarray(ds["swe_land"].isel(time=idx).values, dtype=np.float32) if "swe_land" in ds else None
        h_canopy = np.asarray(ds["h_canopy"].isel(time=idx).values, dtype=np.float32) if "h_canopy" in ds else None
        if "soil_wet" in ds:
            soil_wet = np.clip(np.asarray(ds["soil_wet"].isel(time=idx).values, dtype=np.float32), 0.0, 1.0)
        elif "w_liq_soil" in ds:
            wls = np.asarray(ds["w_liq_soil"].isel(time=idx).values, dtype=np.float32)
            soil_wet = np.clip((wls[0] if wls.ndim >= 2 else wls) / 0.45, 0.0, 1.0)
        else:
            soil_wet = None
        wave_hs_m = np.asarray(ds["wave_hs_m"].isel(time=idx).values, dtype=np.float32) if "wave_hs_m" in ds else None
        u850_u = u850_v = u850_ms = u250_u = u250_v = None
        if "u_zonal" in ds and "v_merid" in ds:
            u3 = np.asarray(ds["u_zonal"].isel(time=idx).values, dtype=np.float32)
            v3 = np.asarray(ds["v_merid"].isel(time=idx).values, dtype=np.float32)
            if u3.ndim == 2 and u3.shape[1] == n_cell:
                nz_u = u3.shape[0]
                if "pres" in ds:
                    p_prof = np.nanmean(np.asarray(ds["pres"].isel(time=idx).values, dtype=np.float32), axis=-1)
                    k_850 = int(np.argmin(np.abs(p_prof - 85000.0)))
                    k_250 = int(np.argmin(np.abs(p_prof - 25000.0)))
                else:
                    k_850 = min(6, nz_u - 1)
                    k_250 = min(18, nz_u - 1)
                u850_u = u3[k_850]
                u850_v = v3[k_850]
                u850_ms = np.hypot(u850_u, u850_v)
                u250_u = u3[k_250]
                u250_v = v3[k_250]
        lgt_km2yr, _ = _extract_esm("lightning_flash_rate")
        spr_km2yr, _ = _extract_esm("sprite_rate")
        elv_km2yr, _ = _extract_esm("elves_rate")
        bj_km2yr, _ = _extract_esm("blue_jet_rate")
        gj_km2yr, _ = _extract_esm("gigantic_jet_rate")
        nation_id_arr = None
        if "nation_id" in ds:
            nid_v = ds["nation_id"].isel(time=idx).values if "time" in ds["nation_id"].dims else ds["nation_id"].values
            nation_id_arr = np.asarray(nid_v, dtype=np.int16)
        pop_dens_arr = None
        if "population" in ds:
            pop_v = np.maximum(np.asarray(ds["population"].isel(time=idx).values, dtype=np.float64), 0.0)
            pop_dens_arr = (pop_v / np.maximum(area_cell_m2 * 1.0e-6, 1.0)).astype(np.float32)

        return {
            "lat_deg": lat_deg,
            "lon_deg": lon_deg,
            "t2_c": t2_c,
            "precip": precip,
            "f3": f3,
            "surf_type": surf_type,
            "src_lbl": f"{kind} ({frame_info['label']})",
            "avail_esm": avail_esm,
            "esm_missing": esm_missing,
            "olr": olr_arr,
            "sst_c": sst_c,
            "seaice": seaice,
            "ocn_lat_deg": ocn_lat_deg,
            "ocn_lon_deg": ocn_lon_deg,
            "ocn_wet": ocn_wet,
            "lwp_gm2": lwp_gm2,
            "iwp_gm2": iwp_gm2,
            "swe_land": swe_land,
            "z_topo": z_topo,
            "h_canopy": h_canopy,
            "soil_wet": soil_wet,
            "wave_hs_m": wave_hs_m,
            "u850_u": u850_u,
            "u850_v": u850_v,
            "u850_ms": u850_ms,
            "u250_u": u250_u,
            "u250_v": u250_v,
            "lightning_km2yr": lgt_km2yr,
            "sprite_km2yr": spr_km2yr,
            "elves_km2yr": elv_km2yr,
            "blue_jet_km2yr": bj_km2yr,
            "gigantic_jet_km2yr": gj_km2yr,
            "nation_id": nation_id_arr,
            "pop_density_km2": pop_dens_arr,
        }
    finally:
        ds.close()


def _read_hesm_live_json(out_root: Path | None) -> dict[str, Any] | None:
    """Safely load optional `hesm_live.json` telemetry from an active or completed run directory."""
    if out_root is None:
        return None
    hp = out_root / "hesm_live.json"
    if not hp.is_file():
        return None
    try:
        data = json.loads(hp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data.get("enabled") else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _read_csv_series(out_root: Path, max_points: int = 800) -> dict[str, list[float]]:
    """Aggregate all `year_XXXX/daily_global.csv` series for real-time plotting."""
    cols = ("sim_days", "ts_k", "olr_wm2", "asr_wm2", "net_toa_wm2", "precip_mm_d", "lai", "seaice_mkm2", "wall_s_per_day")
    rows: list[list[float]] = []
    for csv_p in sorted(out_root.glob("year_*/daily_global.csv")):
        try:
            with open(csv_p, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        rows.append([float(row[c]) for c in cols])
                    except (KeyError, ValueError, TypeError):
                        continue
        except OSError:
            continue

    if len(rows) > max_points:
        stride = max(len(rows) // max_points, 1)
        rows = rows[::stride] + ([rows[-1]] if (len(rows) - 1) % stride != 0 else [])

    out = {c: [] for c in cols}
    for r in rows:
        for i, c in enumerate(cols):
            out[c].append(round(r[i], 3))
    return out


def _read_shadow_csv_series(out_root: Path, max_points: int = 800) -> dict[str, list[float | None]]:
    """Read `distill_shadow.csv` for live Teacher-Student shadow divergence plotting (Atmos + Land)."""
    cols = (
        "sim_days", "co2_ppmv",
        "atm_rmse_thm_k", "atm_rmse_qn_gkg", "atm_rmse_prec_mmd", "atm_corr_prec", "atm_unc_mean",
        "rad_rmse_olr_wm2", "rad_bias_olr_wm2", "rad_rmse_qrad_kd",
        "sfc_rmse_thm0_k", "sfc_rmse_qv0_gkg", "sfc_rmse_wind0_ms", "sfc_rmse_prec_mmd", "sfc_corr_prec_anom",
        "sfc_rad_rmse_swdn_wm2", "sfc_rad_rmse_par_wm2", "sfc_rad_rmse_lwd_wm2", "sfc_rad_bias_lwd_wm2",
    )
    csv_p = out_root / "distill_shadow.csv"
    if not csv_p.exists():
        return {}
    rows: list[list[float | None]] = []
    try:
        with open(csv_p, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vals: list[float | None] = []
                ok_day = False
                for i, c in enumerate(cols):
                    raw = row.get(c, "")
                    try:
                        v = float(raw)
                        if math.isfinite(v):
                            vals.append(v)
                            if i == 0:
                                ok_day = True
                        else:
                            vals.append(None)
                    except (ValueError, TypeError):
                        vals.append(None)
                if ok_day:
                    rows.append(vals)
    except OSError:
        return {}

    if not rows:
        return {}
    if len(rows) > max_points:
        # Preserve spikes (e.g. abrupt 4xCO2 jump) by selecting the peak-OLR-error row within each bucket
        bucket = max(len(rows) // max_points, 1)
        idx_olr = cols.index("rad_rmse_olr_wm2")
        idx_th = cols.index("atm_rmse_thm_k")
        sampled: list[list[float | None]] = [rows[0]]
        for i0 in range(1, len(rows) - 1, bucket):
            grp = rows[i0:min(i0 + bucket, len(rows) - 1)]
            best = max(grp, key=lambda r: (r[idx_olr] or 0.0) + 10.0 * (r[idx_th] or 0.0))
            sampled.append(best)
        sampled.append(rows[-1])
        rows = sampled

    out: dict[str, list[float | None]] = {c: [] for c in cols}
    for r in rows:
        for i, c in enumerate(cols):
            v = r[i]
            out[c].append(round(v, 4) if v is not None else None)
    return out


def _tail_log_lines(log_path: Path, n_lines: int = 75) -> str:
    if not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:])
    except OSError:
        return ""


def _discover_active_processes() -> list[dict[str, Any]]:
    """Inspect active OS `run_aoba.py` processes cleanly without disturbing them."""
    procs: list[dict[str, Any]] = []
    try:
        res = subprocess.run(
            ["ps", "-axo", "pid,%cpu,etime,command"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        for line in res.stdout.splitlines():
            if "run_aoba.py" not in line or "grep" in line:
                continue
            parts = line.strip().split(None, 3)
            if len(parts) < 4:
                continue
            pid_s, cpu_s, etime_s, cmd = parts
            m_out = re.search(r"--out-dir\s+([^\s]+)", cmd)
            out_dir = str(Path(m_out.group(1)).expanduser()) if m_out else ""
            if not out_dir:
                m_cfg = re.search(r"--config\s+([^\s]+)", cmd)
                if m_cfg:
                    cfg_p = Path(m_cfg.group(1)).expanduser()
                    if cfg_p.exists():
                        try:
                            cfg_loaded = load_aoba_toml(cfg_p)
                            raw_od = str(cfg_loaded.get("output", {}).get("out_dir", "")).strip()
                            if raw_od:
                                out_dir = str(Path(raw_od).expanduser())
                        except Exception:
                            pass
                        if not out_dir:
                            out_dir = str(cfg_p.parent)
            procs.append({
                "pid": int(pid_s),
                "cpu_pct": cpu_s,
                "etime": etime_s,
                "out_dir": out_dir,
                "command": cmd,
            })
    except Exception:
        pass
    return procs


def _discover_output_dirs(extra_dir: str = "") -> list[str]:
    """List candidate AOBA output directories containing mesh/Zarr/CSV/live preview files."""
    candidates: list[Path] = []
    base = get_output_dir(None)
    if base.exists():
        for child in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
            if child.is_dir():
                if (child / "mesh.zarr").exists() or (child / "live_preview.npz").exists() or list(child.glob("year_*")):
                    candidates.append(child)
    if extra_dir:
        ep = Path(extra_dir).expanduser()
        if ep not in candidates and ep.exists():
            candidates.insert(0, ep)
    return [str(p) for p in candidates[:25]]


def _scan_restart_checkpoints(dir_path: str) -> list[dict[str, Any]]:
    """Scan an experiment directory for all available `restart.pt`, `restart_mid.pt`, and top-level `restart*.pt` files."""
    if not dir_path or not str(dir_path).strip():
        return []
    root = Path(dir_path).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    # 1. Year directories (year_XXXX/restart.pt & year_XXXX/restart_mid.pt)
    for y_dir in sorted(root.glob("year_*"), reverse=True):
        if not y_dir.is_dir():
            continue
        m_yr = re.match(r"^year_(\d+)$", y_dir.name)
        yr_num = int(m_yr.group(1)) if m_yr else None
        is_complete = (y_dir / "_COMPLETE").exists()
        for fname, kind, sub_rank in (("restart_mid.pt", "mid_year", 2), ("restart.pt", "year_end", 1)):
            pt = y_dir / fname
            if pt.is_file():
                st = pt.stat()
                found.append({
                    "abs_path": str(pt),
                    "rel_path": f"{y_dir.name}/{fname}",
                    "year": yr_num,
                    "kind": kind,
                    "complete": is_complete if kind == "year_end" else False,
                    "size_mb": round(st.st_size / (1024.0 * 1024.0), 1),
                    "mtime": st.st_mtime,
                    "_sort": (yr_num or 0, sub_rank, st.st_mtime),
                })
    # 2. Top-level restart*.pt (e.g. restart_phase3_init.pt)
    for pt in sorted(root.glob("restart*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if pt.is_file():
            st = pt.stat()
            found.append({
                "abs_path": str(pt),
                "rel_path": pt.name,
                "year": None,
                "kind": "custom",
                "complete": True,
                "size_mb": round(st.st_size / (1024.0 * 1024.0), 1),
                "mtime": st.st_mtime,
                "_sort": (-1, 0, st.st_mtime),
            })
    found.sort(key=lambda item: item["_sort"], reverse=True)
    for item in found:
        item.pop("_sort", None)
    return found


# =============================================================================
# Education Mode Helpers (G4/16L Preset, Pre-baked Historical & Point Timeseries)
# =============================================================================
_EDU_DECADAL_YEARS: list[int] = [2025, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]
_EDU_SSP_GUIDES: dict[str, dict[str, Any]] = {
    "ssp119": {
        "label_ja": "脱炭素 (SSP1-1.9)",
        "label_en": "Net-Zero (SSP1-1.9)",
        "color": "#34d399",
        "years": _EDU_DECADAL_YEARS,
        "gtco2": [40.5, 22.0, 6.0, -1.0, -4.0, -6.0, -7.0, -8.0, -8.5],
    },
    "ssp245": {
        "label_ja": "中庸 (SSP2-4.5)",
        "label_en": "Middle Road (SSP2-4.5)",
        "color": "#38bdf8",
        "years": _EDU_DECADAL_YEARS,
        "gtco2": [40.5, 43.0, 44.0, 42.0, 35.0, 26.0, 17.0, 11.0, 9.0],
    },
    "ssp585": {
        "label_ja": "高排出 (SSP5-8.5)",
        "label_en": "High Emissions (SSP5-8.5)",
        "color": "#f87171",
        "years": _EDU_DECADAL_YEARS,
        "gtco2": [40.5, 52.0, 66.0, 82.0, 98.0, 114.0, 126.0, 129.0, 126.0],
    },
}


def _edu_present_year() -> int:
    return max(2025, min(2090, time.localtime().tm_year))


def _inspect_edu_dir(cand: Path, source_tag: str) -> dict[str, Any]:
    """Inspect an Education Mode bundle directory for restart checkpoints, CSV history, and Zarr monthly frames."""
    if cand.is_dir():
        ckpts = _scan_restart_checkpoints(str(cand))
        has_csv = (cand / "spinup_monitor.csv").is_file() or (cand / "daily_summary.csv").is_file()
        n_monthly_dirs = sum(1 for yd in cand.glob("year_*") if ((yd / "monthly.zarr").is_dir() or (yd / "monthly_mean.zarr").is_dir()))
        if ckpts or has_csv or n_monthly_dirs > 0:
            latest_pt = ckpts[0]["abs_path"] if ckpts else ""
            max_yr = max((int(c["year"]) for c in ckpts if c.get("year") is not None), default=n_monthly_dirs)
            return {
                "ready": bool(latest_pt),
                "has_history_data": bool(has_csv or ckpts or n_monthly_dirs > 0),
                "has_replay_frames": bool(n_monthly_dirs > 0),
                "monthly_years": n_monthly_dirs,
                "source": source_tag,
                "dir": str(cand),
                "restart_path": latest_pt,
                "years_completed": max_yr,
            }
    return {
        "ready": False,
        "has_history_data": False,
        "has_replay_frames": False,
        "monthly_years": 0,
        "source": source_tag,
        "dir": str(cand),
        "restart_path": "",
        "years_completed": 0,
    }


def _find_edu_picontrol_bundle() -> dict[str, Any]:
    for tag, cand in (
        ("bundled", _REPO_ROOT / "data" / "education" / "picontrol_g4"),
        ("local", get_output_dir("education_picontrol_g4")),
    ):
        info = _inspect_edu_dir(cand, tag)
        if info["has_history_data"]:
            return info
    return _inspect_edu_dir(get_output_dir("education_picontrol_g4"), "local")


def _load_edu_volcano_markers(min_so2_tg: float = 0.5) -> list[dict[str, Any]]:
    """Load major historical volcanic eruptions (CMIP7 v2.2.1) with valid lat/lon for RGB globe red markers."""
    csv_p = _SRC_DIR / "aoba" / "assets" / "volcanic_eruptions_cmip7.csv"
    if not csv_p.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with csv_p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                so2_s = (row.get("so2_tg") or "").strip()
                lat_s = (row.get("lat_deg") or "").strip()
                lon_s = (row.get("lon_deg") or "").strip()
                dy_s = (row.get("decimal_year") or "").strip()
                if not (so2_s and lat_s and lon_s and dy_s):
                    continue
                so2_v = float(so2_s)
                if so2_v < float(min_so2_tg):
                    continue
                out.append({
                    "year": round(float(dy_s), 3),
                    "name": (row.get("volcano_name") or "Volcano").strip(),
                    "lat": round(float(lat_s), 2),
                    "lon": round(float(lon_s), 2),
                    "so2": round(so2_v, 2),
                })
    except Exception:
        pass
    return out


def _find_edu_historical_bundle(source: str = "auto", custom_dir: str = "") -> dict[str, Any]:
    src = str(source or "auto").strip().lower()
    bundled_p = _REPO_ROOT / "data" / "education" / "historical_g4"
    local_p = get_output_dir("education_historical_g4")
    if src == "bundled":
        return _inspect_edu_dir(bundled_p, "bundled")
    if src == "local":
        return _inspect_edu_dir(local_p, "local")
    if src == "custom":
        cp = Path(custom_dir).expanduser() if str(custom_dir).strip() else local_p
        return _inspect_edu_dir(cp, "custom")
    b_info = _inspect_edu_dir(bundled_p, "bundled")
    if b_info["has_history_data"]:
        return b_info
    return _inspect_edu_dir(local_p, "local")


def _build_education_config(
    kind: str = "future",
    *,
    out_dir: str = "",
    emissions_csv_path: str = "",
) -> dict[str, dict[str, Any]]:
    """Build fixed lightweight G4/16L + Ocean G4/10L Education Mode config (BGC ON, Lightning ON, Sprites OFF)."""
    present_yr = _edu_present_year()
    cfg = default_config_dict()
    g = cfg["grid"]
    g["glevel"] = 4
    g["nz"] = 24
    g["z_top"] = 24000.0
    g["dz_min"] = 75.0
    g["z_sponge_base"] = 17500.0
    g["crm_nx"] = 4
    g["crm_ny"] = 1
    g["crm_dx"] = 2000.0
    g["dt_host"] = 900.0
    g["n_crm_dyn_substeps"] = 12
    g["rad_stride"] = 6
    try:
        hw = detect_hardware_profile()
        chunks = compute_optimal_chunks(4, 24, 4, 1, hw=hw)
        g["crm_col_chunk"] = int(chunks.get("crm_col_chunk", 8192))
        g["rad_col_chunk"] = int(chunks.get("rad_col_chunk", 16384))
    except Exception:
        pass

    f = cfg["forcing"]
    f["ocean_mode"] = "ogcm_3d"
    f["ocean_glevel"] = 4
    f["ocean_nz"] = 12
    f["h_ml_ocean"] = 15.0
    f["ocean_stride"] = 4
    f["ocean_bgc_stride"] = 4
    f["enable_seaice_drift"] = True
    f["enable_seaice_evp_itd"] = True
    f["enable_ogcm_fct_zstar"] = True
    f["enable_ogcm_scale_aware_redi"] = True
    f["enable_nonoro_gwd"] = False
    f["enable_crm_self_distill"] = True
    f["enable_rad_self_distill"] = True
    f["enable_distill_shadow_diag"] = True
    f["crm_distill_stride"] = 64
    # G4/24L (24 km low-top) + six_class_2m + snow-rad coupling restores mid/high-lat clouds & tropical anvil LW
    f["microphysics_scheme"] = "six_class_2m"
    f["cloud_sw_inhomog"] = 0.58
    f["enable_ocean_bgc"] = True
    f["enable_land_carbon"] = True
    f["enable_land_nitrogen"] = True
    f["enable_river_routing"] = True
    f["enable_fire_veg_feedback"] = True
    f["enable_lightning"] = True
    f["enable_red_sprites"] = False
    f["enable_solar_cycle"] = True
    f["enable_ogcm_submeso"] = True
    if kind == "picontrol":
        f["co2_mode"] = "constant"
        f["co2_ppmv"] = 284.3
        f["ch4_ppmv"] = 0.80825
        f["n2o_ppmv"] = 0.27302
        f["cfc12eq_ppbv"] = 0.0
        f["o3_ecl_ppbv"] = 0.55
        f["solar_constant"] = 1360.75
        f["obliquity_deg"] = 23.459
        f["eccentricity"] = 0.016764
        f["perihelion_deg"] = 280.33
        f["co2_emissions_csv_path"] = ""
        f["enable_anthro_aerosols"] = True
        f["anthro_aerosol_scenario"] = "constant_1850"
        f["enable_anthro_ndep"] = True
        f["enable_lulcc"] = True
        f["lulcc_scenario"] = "constant_1850"
        f["enable_volcanic_aerosols"] = True
        f["volcanic_mode"] = "cmip7_background"
        f["start_date"] = "1850-01-01"
    elif kind == "historical":
        f["co2_mode"] = "scenario"
        f["co2_scenario"] = "obs_historical_noaa"
        f["co2_ppmv"] = 284.3
        f["ch4_ppmv"] = 0.80825
        f["n2o_ppmv"] = 0.27302
        f["cfc12eq_ppbv"] = 0.0
        f["o3_ecl_ppbv"] = 0.55
        f["solar_constant"] = 1360.75
        f["obliquity_deg"] = 23.459
        f["eccentricity"] = 0.016764
        f["perihelion_deg"] = 280.33
        f["co2_emissions_csv_path"] = ""
        f["enable_anthro_aerosols"] = True
        f["anthro_aerosol_scenario"] = "historical"
        f["enable_anthro_ndep"] = True
        f["enable_lulcc"] = True
        f["lulcc_scenario"] = "historical"
        f["enable_volcanic_aerosols"] = True
        f["volcanic_mode"] = "cmip7_historical"
        f["start_date"] = "1850-01-01"
    else:
        f["co2_mode"] = "prognostic"
        f["co2_ppmv"] = 425.0
        f["co2_anthro_pgc_yr"] = 10.9
        f["co2_emissions_csv_path"] = str(emissions_csv_path)
        f["enable_anthro_aerosols"] = True
        f["anthro_aerosol_scenario"] = "co2_coupled"
        f["enable_volcanic_aerosols"] = True
        f["volcanic_mode"] = "cmip7_historical"
        f["start_date"] = f"{present_yr}-01-01"

    cfg["icesheet"]["enable_dynamic_icesheet"] = False
    o = cfg["output"]
    o["out_dir"] = str(out_dir)
    o["years"] = 1000 if kind == "picontrol" else ((present_yr - 1850) if kind == "historical" else max(1, 2100 - present_yr))
    o["daily_csv_enabled"] = True
    o["monthly_mean_enabled"] = True
    o["monthly_mean_include_2d"] = True
    o["monthly_mean_include_3d"] = False
    o["monthly_mean_include_subgrid_2d"] = False
    o["snapshots_enabled"] = False
    o["restart_enabled"] = True
    o["restart_interval_years"] = 1
    o["restart_monthly"] = True
    o["live_preview_enabled"] = True
    # 4 steps * 900s = 1 model hour (hourly live preview; server meta-cache keeps updates smooth)
    o["live_preview_interval_steps"] = 4
    o["cmip7_output_enabled"] = False
    o["highfreq_enabled"] = False
    return sanitize_config_dict(cfg)


def _nearest_cell_index(lat_deg_arr: np.ndarray, lon_deg_arr: np.ndarray, lat_q: float, lon_q: float) -> int:
    """Return index of nearest spherical grid cell to `(lat_q, lon_q)` [deg]."""
    la = np.deg2rad(lat_deg_arr.astype(np.float64))
    lo = np.deg2rad(lon_deg_arr.astype(np.float64))
    lq = math.radians(float(lat_q))
    oq = math.radians(float(lon_q))
    dot = np.sin(la) * math.sin(lq) + np.cos(la) * math.cos(lq) * np.cos(lo - oq)
    return int(np.argmax(dot))


def _read_run_start_year(run_dir: Path, fallback: float) -> float:
    """Read `start_date = "YYYY-..."` from `run_config.toml` if present, else return fallback."""
    toml_p = run_dir / "run_config.toml"
    if toml_p.is_file():
        try:
            m = re.search(r'start_date\s*=\s*"(\d{1,4})-', toml_p.read_text(encoding="utf-8", errors="ignore"))
            if m:
                return float(int(m.group(1)))
        except OSError:
            pass
    return float(fallback)


def _read_run_co2_fallback(run_dir: Path) -> float | None:
    """Read configured `co2_ppmv` from `run_config.toml` as fallback when CSV has no co2 column yet."""
    toml_p = run_dir / "run_config.toml"
    if toml_p.is_file():
        try:
            m = re.search(r'^co2_ppmv\s*=\s*([0-9.]+)', toml_p.read_text(encoding="utf-8", errors="ignore"), re.M)
            if m:
                return round(float(m.group(1)), 1)
        except (OSError, ValueError):
            pass
    return None


def _extract_edu_dir_timeseries(run_dir: Path, lat_q: float, lon_q: float, *, default_start_year: float = 2026.0) -> dict[str, Any]:
    """Extract daily/monthly global-mean AND nearest-point (lat_q, lon_q) T2 [degC] & Precip [mm/d] series (NaN-safe)."""
    out: dict[str, Any] = {
        "years": [], "global_t2_c": [], "global_precip": [], "co2_ppmv": [],
        "point_years": [], "point_t2_c": [], "point_precip": [],
        "live_global": None,
        "live_point": None,
    }
    if not run_dir.exists() or not run_dir.is_dir():
        return out
    default_start_year = _read_run_start_year(run_dir, default_start_year)

    # 1. Prefer high-cadence daily_global.csv across year_* directories for instant daily updates!
    daily_pts: list[tuple[float, float, float]] = []
    for y_dir in sorted(run_dir.glob("year_*")):
        d_csv = y_dir / "daily_global.csv"
        if not d_csv.is_file():
            continue
        try:
            with d_csv.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    ts_s = (row.get("ts_k") or "").strip()
                    pr_s = (row.get("precip_mm_d") or "").strip()
                    sd_s = (row.get("sim_days") or "").strip()
                    if not (ts_s and pr_s and sd_s):
                        continue
                    ts_v = float(ts_s) - 273.15
                    pr_v = float(pr_s)
                    sd_v = float(sd_s)
                    if not (math.isfinite(ts_v) and math.isfinite(pr_v) and math.isfinite(sd_v)):
                        continue
                    dec_yr = round(default_start_year + sd_v / 365.2425, 4)
                    daily_pts.append((dec_yr, ts_v, pr_v))
        except Exception:
            continue

    if daily_pts:
        step_d = max(1, len(daily_pts) // 800) if len(daily_pts) > 1500 else 1
        sampled = daily_pts[::step_d]
        if sampled[-1] != daily_pts[-1]:
            sampled.append(daily_pts[-1])
        for dec_yr, ts_v, pr_v in sampled:
            out["years"].append(dec_yr)
            out["global_t2_c"].append(round(ts_v, 3))
            out["global_precip"].append(round(pr_v, 3))
            out["co2_ppmv"].append(None)

    # 2. Read spinup_monitor.csv (for CO2 trajectory and as fallback when daily_global.csv is absent)
    csv_p = run_dir / "spinup_monitor.csv"
    if csv_p.is_file():
        try:
            monthly_pts: list[tuple[float, int, float, float, float | None]] = []
            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    ts_s = (row.get("ts_k") or "").strip()
                    pr_s = (row.get("precip_mm_d") or "").strip()
                    if not ts_s or not pr_s:
                        continue
                    ts_v = float(ts_s) - 273.15
                    pr_v = float(pr_s)
                    if not (math.isfinite(ts_v) and math.isfinite(pr_v)):
                        continue
                    c2_s = (row.get("co2_ppmv") or "").strip()
                    c2_v = float(c2_s) if c2_s else float("nan")
                    c2_opt = round(c2_v, 2) if math.isfinite(c2_v) else None
                    d_str = (row.get("date") or "").strip()
                    yr_int = None
                    dec_yr = None
                    m_d = re.match(r'^(\d{1,4})-(\d{1,2})', d_str)
                    if m_d:
                        yr_int = int(m_d.group(1))
                        mo_int = max(1, min(12, int(m_d.group(2))))
                        dec_yr = round(yr_int + (mo_int - 0.5) / 12.0, 3)
                    elif (row.get("year") or "").strip():
                        yr_int = int(round(default_start_year + float(row["year"]) - 1.0))
                        mo_s = (row.get("month") or "").strip()
                        mo_int = max(1, min(12, int(float(mo_s)))) if mo_s else 6
                        dec_yr = round(yr_int + (mo_int - 0.5) / 12.0, 3)
                    if yr_int is None or dec_yr is None:
                        continue
                    monthly_pts.append((dec_yr, yr_int, ts_v, pr_v, c2_opt))
            if not out["years"] and monthly_pts:
                for dec_yr, _, ts_v, pr_v, c2_opt in monthly_pts:
                    out["years"].append(dec_yr)
                    out["global_t2_c"].append(round(ts_v, 3))
                    out["global_precip"].append(round(pr_v, 3))
                    out["co2_ppmv"].append(c2_opt)
            elif monthly_pts:
                c2_vals = [p[4] for p in monthly_pts if p[4] is not None]
                if c2_vals and out["co2_ppmv"]:
                    out["co2_ppmv"][-1] = c2_vals[-1]
        except Exception:
            pass

    lat_arr = None
    lon_arr = None
    surf_arr = None
    live_p = run_dir / "live_preview.npz"
    if live_p.is_file():
        try:
            with np.load(live_p) as npz:
                if "lat_deg" in npz and "lon_deg" in npz:
                    lat_arr = np.asarray(npz["lat_deg"], dtype=np.float64)
                    lon_arr = np.asarray(npz["lon_deg"], dtype=np.float64)
                    if "surf_type" in npz:
                        surf_arr = np.asarray(npz["surf_type"], dtype=np.int8)
                    idx_p = _nearest_cell_index(lat_arr, lon_arr, lat_q, lon_q)
                    t2_key = "t2_k" if "t2_k" in npz else ("t_2m_k" if "t_2m_k" in npz else None)
                    t2_arr = np.asarray(npz[t2_key], dtype=np.float64) if t2_key else None
                    pr_arr = np.asarray(npz["precip_mm_day"], dtype=np.float64) if "precip_mm_day" in npz else None
                    sim_d = float(npz["sim_days"]) if "sim_days" in npz else 0.0
                    yr_now = round(default_start_year + sim_d / 365.2425, 4)
                    if t2_arr is not None and pr_arr is not None:
                        gt_v = float(np.nanmean(t2_arr)) - 273.15
                        gp_v = float(np.nanmean(pr_arr))
                        if math.isfinite(gt_v) and math.isfinite(gp_v):
                            out["live_global"] = {"year": yr_now, "t2_c": round(gt_v, 2), "precip": round(gp_v, 2)}
                    t2_k = float(t2_arr[idx_p]) if t2_arr is not None else float("nan")
                    pr_v = float(pr_arr[idx_p]) if pr_arr is not None else float("nan")
                    out["live_point"] = {
                        "year": yr_now,
                        "t2_c": round(t2_k - 273.15, 2) if math.isfinite(t2_k) else None,
                        "precip": round(pr_v, 2) if math.isfinite(pr_v) else None,
                        "cell_lat": round(float(lat_arr[idx_p]), 2),
                        "cell_lon": round(float(lon_arr[idx_p]), 2),
                    }
        except Exception:
            pass

    try:
        import xarray as xr

        if lat_arr is None and (run_dir / "mesh.zarr").is_dir():
            ds_m = xr.open_zarr(run_dir / "mesh.zarr", consolidated=False)
            if "lat_cell" in ds_m and "lon_cell" in ds_m:
                lat_arr = np.rad2deg(np.asarray(ds_m["lat_cell"].values, dtype=np.float64))
                lon_arr = np.rad2deg(np.asarray(ds_m["lon_cell"].values, dtype=np.float64))
            if "surf_type" in ds_m:
                surf_arr = np.asarray(ds_m["surf_type"].values, dtype=np.int8)
            ds_m.close()
        if lat_arr is not None and lon_arr is not None:
            idx_p = _nearest_cell_index(lat_arr, lon_arr, lat_q, lon_q)
            nc_bin = int(lat_arr.shape[0])
            # 1. Prefer exact daily 2D binary log (daily_2d_t2pr.bin) matching daily_global.csv cadence!
            daily_pt_rows: list[tuple[float, float, float]] = []
            rec_dt = np.dtype([("sim_days", "<f8"), ("t2_q", "<i2", (nc_bin,)), ("pr_q", "<u2", (nc_bin,))])
            for y_dir in sorted(run_dir.glob("year_*")):
                bp = y_dir / "daily_2d_t2pr.bin"
                if not bp.is_file() or bp.stat().st_size < rec_dt.itemsize:
                    continue
                try:
                    n_rec = bp.stat().st_size // rec_dt.itemsize
                    if n_rec <= 0:
                        continue
                    arr_b = np.fromfile(bp, dtype=rec_dt, count=n_rec)
                    sds = arr_b["sim_days"]
                    t2s = arr_b["t2_q"][:, idx_p].astype(np.float64) * 0.01
                    prs = arr_b["pr_q"][:, idx_p].astype(np.float64) * 0.01
                    for k_i in range(n_rec):
                        sd_v, tv, pv = float(sds[k_i]), float(t2s[k_i]), float(prs[k_i])
                        if math.isfinite(sd_v) and math.isfinite(tv) and math.isfinite(pv):
                            daily_pt_rows.append((round(default_start_year + sd_v / 365.2425, 4), tv, pv))
                except Exception:
                    continue
            if daily_pt_rows:
                step_p = max(1, len(daily_pt_rows) // 800) if len(daily_pt_rows) > 1500 else 1
                sampled_p = daily_pt_rows[::step_p]
                if sampled_p[-1] != daily_pt_rows[-1]:
                    sampled_p.append(daily_pt_rows[-1])
                for dec_yr, tv, pv in sampled_p:
                    out["point_years"].append(dec_yr)
                    out["point_t2_c"].append(round(tv, 3))
                    out["point_precip"].append(round(pv, 3))
            else:
                # 2. Fallback to monthly.zarr for runs created before daily_2d_t2pr.bin existed
                is_ocean_cell = bool(surf_arr is not None and idx_p < len(surf_arr) and int(surf_arr[idx_p]) == 0)
                for y_dir in sorted(run_dir.glob("year_*")):
                    mz = y_dir / "monthly.zarr"
                    if not mz.is_dir():
                        mz = y_dir / "monthly_mean.zarr"
                    if not mz.is_dir():
                        continue
                    m_yr = re.match(r"^year_(\d+)$", y_dir.name)
                    yr_idx = int(m_yr.group(1)) if m_yr else None
                    try:
                        ds = xr.open_zarr(mz, consolidated=False)
                        def _sel_cell(da):
                            for dim in ("n_cell", "cell", "ncell"):
                                if dim in da.dims:
                                    return np.asarray(da.isel({dim: idx_p}).values, dtype=np.float64)
                            return np.asarray(da.values[..., idx_p], dtype=np.float64)

                        t2_v = None
                        if "t2_k" in ds:
                            t2_v = _sel_cell(ds["t2_k"])
                        elif "t_2m_k" in ds:
                            t2_v = _sel_cell(ds["t_2m_k"])
                        else:
                            tc_v = _sel_cell(ds["t_canopy"]) if "t_canopy" in ds else None
                            to_v = _sel_cell(ds["t_ocean_ml"]) if "t_ocean_ml" in ds else None
                            if tc_v is not None and to_v is not None:
                                t2_v = np.where(np.isfinite(to_v), to_v, tc_v) if is_ocean_cell else np.where(np.isfinite(tc_v), tc_v, to_v)
                            elif tc_v is not None:
                                t2_v = tc_v
                            elif to_v is not None:
                                t2_v = to_v
                        pr_v = _sel_cell(ds["precip_mm_day"]) if "precip_mm_day" in ds else None
                        ds.close()
                        if t2_v is not None and pr_v is not None and len(t2_v) > 0:
                            cal_yr = (default_start_year + (yr_idx - 1)) if yr_idx is not None else default_start_year
                            for mi in range(len(t2_v)):
                                tv = float(t2_v[mi]) - 273.15
                                pv = float(pr_v[mi])
                                if math.isfinite(tv) and math.isfinite(pv):
                                    out["point_years"].append(round(cal_yr + (mi + 0.5) / 12.0, 3))
                                    out["point_t2_c"].append(round(tv, 3))
                                    out["point_precip"].append(round(pv, 3))
                    except Exception:
                        continue
    except Exception:
        pass
    return out


# =============================================================================
# Managed Process Controller (Launch & Safe Stop for GUI-spawned Runs Only)
# =============================================================================
class RunManager:
    """Manages child `run_aoba.py` subprocesses started from this GUI."""

    def __init__(self, preview_engine: CPUGlobePreviewEngine) -> None:
        self.engine = preview_engine
        self._lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.proc_out_dir: str = ""
        self.proc_log_path: str = ""
        self.proc_toml_path: str = ""
        self.last_watch_dir: str = ""
        self._meta_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._meta_refreshing: set[str] = set()

    def _refresh_meta_async(self, chosen_str: str) -> None:
        with self._lock:
            if chosen_str in self._meta_refreshing:
                return
            self._meta_refreshing.add(chosen_str)

        def _worker() -> None:
            try:
                out_root = Path(chosen_str).expanduser()
                if not out_root.exists():
                    return
                entry = {
                    "active_procs": _discover_active_processes(),
                    "discovered": _discover_output_dirs(self.last_watch_dir),
                    "csv": _read_csv_series(out_root),
                    "shadow": _read_shadow_csv_series(out_root),
                    "log_tail": _tail_log_lines(out_root / "run.log", n_lines=80),
                    "snap_frames": _find_zarr_frames(out_root, "snapshots"),
                    "mon_frames": _find_zarr_frames(out_root, "monthly"),
                }
                self._meta_cache[chosen_str] = (time.monotonic(), entry)
            except Exception:
                pass
            finally:
                with self._lock:
                    self._meta_refreshing.discard(chosen_str)

        threading.Thread(target=_worker, daemon=True).start()

    def get_managed_status(self) -> dict[str, Any]:
        with self._lock:
            if self.proc is None:
                return {"running": False, "pid": None, "out_dir": self.proc_out_dir, "returncode": None}
            rc = self.proc.poll()
            return {
                "running": rc is None,
                "pid": self.proc.pid,
                "out_dir": self.proc_out_dir,
                "log_path": self.proc_log_path,
                "toml_path": self.proc_toml_path,
                "returncode": rc,
            }

    def start_run(
        self,
        cfg_dict: dict[str, dict[str, Any]],
        device: str = "auto",
        no_resume: bool = False,
        restart_opts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": f"GUI から起動したジョブ (PID {self.proc.pid}) が既に稼働中です。"}

            ro = restart_opts or {}
            rst_mode = str(ro.get("mode", "fresh" if no_resume else "auto")).strip().lower()
            rst_ckpt = str(ro.get("init_from_restart", "")).strip()
            rst_scope = str(ro.get("scope", "full")).strip().lower()
            rst_reset_clock = bool(ro.get("reset_clock", False))
            rst_reset_ossp = bool(ro.get("reset_ossp", False))
            dir_policy = str(ro.get("dir_policy", "current")).strip().lower()
            custom_out_dir = str(ro.get("custom_out_dir", "")).strip()

            clean_cfg = sanitize_config_dict(cfg_dict)
            g = int(clean_cfg["grid"]["glevel"])
            yrs = int(clean_cfg["output"]["years"])
            out_dir_raw = str(clean_cfg["output"].get("out_dir", "")).strip()
            base_out_dir = Path(out_dir_raw).expanduser() if out_dir_raw else get_output_dir(f"glevel{g}_{yrs}yr")

            if dir_policy == "new_custom" and custom_out_dir:
                cand = Path(custom_out_dir).expanduser()
                out_dir = cand if cand.is_absolute() else (get_output_dir(None) / cand)
            elif dir_policy == "new_auto":
                stamp = time.strftime("%Y%m%d_%H%M%S")
                tag = "ocn" if (rst_mode == "from_run" and rst_scope == "ocean_only") else ("branch" if rst_mode == "from_run" else "fresh")
                out_dir = base_out_dir.parent / f"{base_out_dir.name}_{tag}_{stamp}"
            else:
                out_dir = base_out_dir

            if rst_mode == "from_run":
                if not rst_ckpt:
                    return {"ok": False, "error": "リスタート元のチェックポイント (.pt) が選択されていません。"}
                ckpt_p = Path(rst_ckpt).expanduser()
                if not ckpt_p.is_file():
                    return {"ok": False, "error": f"指定されたリスタートファイルが見つかりません: {ckpt_p}"}

            out_dir.mkdir(parents=True, exist_ok=True)
            clean_cfg["output"]["out_dir"] = str(out_dir)

            run_toml = out_dir / "run_config.toml"
            save_aoba_toml(clean_cfg, run_toml)
            log_path = out_dir / "run.log"

            cmd = [sys.executable, "-u", str(_REPO_ROOT / "scripts" / "run_aoba.py"), "--config", str(run_toml)]
            if device and device != "auto":
                cmd.extend(["--device", device])
            if rst_mode == "fresh" or no_resume:
                cmd.append("--no-resume")
            elif rst_mode == "from_run" and rst_ckpt:
                cmd.append("--no-resume")
                cmd.extend(["--init-from-restart", str(Path(rst_ckpt).expanduser())])
                if rst_scope == "ocean_only":
                    cmd.append("--init-ocean-only")
                if rst_reset_clock:
                    cmd.append("--reset-clock")
            if rst_reset_ossp:
                cmd.append("--reset-ossp")

            env = os.environ.copy()
            env["PYTHONPATH"] = str(_SRC_DIR)
            if sys.platform == "darwin":
                env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.95")
                env.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.82")
            log_file = open(log_path, "a", encoding="utf-8")
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(_REPO_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
            log_file.close()
            self.proc_out_dir = str(out_dir)
            self.proc_log_path = str(log_path)
            self.proc_toml_path = str(run_toml)
            self.last_watch_dir = str(out_dir)
            print(
                f"[AOBA Studio] Started run (PID {self.proc.pid})\n"
                f"  Output dir : {out_dir.resolve()}\n"
                f"  Config TOML: {run_toml.resolve()}\n"
                f"  Log file   : {log_path.resolve()}",
                flush=True,
            )
            return {
                "ok": True,
                "pid": self.proc.pid,
                "out_dir": str(out_dir),
                "log_path": str(log_path),
                "toml_path": str(run_toml),
            }

    def stop_managed_run(self) -> dict[str, Any]:
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._meta_cache.clear()
                return {"ok": False, "error": "GUI 管理下の稼働中ジョブはありません（外部ジョブは保護のためここから停止できません）。"}
            pid = self.proc.pid
            out_dir = Path(self.proc_out_dir) if getattr(self, "proc_out_dir", "") else None
            if out_dir is not None and out_dir.exists():
                try:
                    (out_dir / "STOP_NOW").touch()
                except Exception:
                    pass
            self.proc.terminate()
            try:
                self.proc.wait(timeout=45.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            saved_rst = ""
            if out_dir is not None and out_dir.exists():
                cands = sorted(
                    list(out_dir.glob("year_*/restart_mid.pt")) + list(out_dir.glob("year_*/restart.pt")),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if cands:
                    saved_rst = str(cands[0])
            self._meta_cache.clear()
            print(f"[AOBA Studio] Stopped run (PID {pid}) | saved_restart={saved_rst or 'none'}", flush=True)
            return {"ok": True, "pid": pid, "saved_restart": bool(saved_rst), "restart_path": saved_rst}

    def build_monitor_payload(
        self,
        out_dir_str: str,
        source: str = "auto",
        frame_req: int = -1,
        esm_field: str = "lai",
        last_mtime: float = 0.0,
    ) -> dict[str, Any]:
        # Fast-path when live_preview.npz mtime is unchanged: skip raster regridding,
        # but always return fresh process state, live log tail, and trailing CSV metrics.
        chosen_fast = out_dir_str.strip()
        if chosen_fast and last_mtime > 0.0 and source in ("auto", "live") and frame_req < 0:
            live_fast = Path(chosen_fast).expanduser() / "live_preview.npz"
            try:
                if live_fast.exists():
                    cur_m = live_fast.stat().st_mtime
                    if abs(cur_m - last_mtime) < 1e-6:
                        out_p = Path(chosen_fast).expanduser()
                        now_fast = time.monotonic()
                        cached_fast = self._meta_cache.get(chosen_fast)
                        if cached_fast is not None:
                            meta_f = cached_fast[1]
                            if (now_fast - cached_fast[0]) >= 3.0:
                                self._refresh_meta_async(chosen_fast)
                            active_fast = meta_f["active_procs"]
                            csv_fast = meta_f["csv"]
                        else:
                            active_fast = []
                            csv_fast = _read_csv_series(out_p)
                            self._refresh_meta_async(chosen_fast)
                        return {
                            "ok": True,
                            "unchanged": True,
                            "mtime": cur_m,
                            "managed_run": self.get_managed_status(),
                            "active_processes": active_fast,
                            "log_tail": _tail_log_lines(out_p / "run.log", n_lines=80),
                            "csv": csv_fast,
                            "hesm": _read_hesm_live_json(out_p),
                        }
            except OSError:
                pass

        managed = self.get_managed_status()
        chosen_str = out_dir_str.strip()
        is_live_poll = bool(chosen_str) and source in ("auto", "live") and frame_req < 0
        now_mono = time.monotonic()
        meta_entry = None
        if is_live_poll:
            cached_meta = self._meta_cache.get(chosen_str)
            if cached_meta is not None:
                meta_entry = cached_meta[1]
                if (now_mono - cached_meta[0]) >= 4.0:
                    self._refresh_meta_async(chosen_str)

        if meta_entry is not None:
            active_procs = meta_entry["active_procs"]
            discovered = meta_entry["discovered"]
        else:
            active_procs = _discover_active_processes()
            discovered = _discover_output_dirs(self.last_watch_dir)

        if not chosen_str:
            if managed.get("out_dir"):
                chosen_str = managed["out_dir"]
            elif active_procs and active_procs[0].get("out_dir"):
                chosen_str = active_procs[0]["out_dir"]
            elif discovered:
                chosen_str = discovered[0]

        payload: dict[str, Any] = {
            "ok": True,
            "out_dir": chosen_str,
            "discovered_dirs": discovered,
            "active_processes": active_procs,
            "managed_run": managed,
            "csv": {},
            "shadow": {},
            "log_tail": "",
            "frames": [],
            "active_frame_idx": -1,
            "raster": None,
            "meta": {},
            "hesm": None,
        }
        if not chosen_str:
            return payload

        out_root = Path(chosen_str).expanduser()
        if not out_root.exists():
            payload["meta"] = {"status": "waiting_for_dir"}
            return payload
        payload["hesm"] = _read_hesm_live_json(out_root)

        if meta_entry is not None:
            payload["csv"] = meta_entry["csv"]
            payload["shadow"] = meta_entry["shadow"]
            payload["log_tail"] = meta_entry["log_tail"]
            snap_frames = meta_entry["snap_frames"]
            mon_frames = meta_entry["mon_frames"]
        else:
            payload["csv"] = _read_csv_series(out_root)
            payload["shadow"] = _read_shadow_csv_series(out_root)
            payload["log_tail"] = _tail_log_lines(out_root / "run.log", n_lines=80)
            snap_frames = _find_zarr_frames(out_root, "snapshots")
            mon_frames = _find_zarr_frames(out_root, "monthly")
            if is_live_poll:
                self._meta_cache[chosen_str] = (
                    now_mono,
                    {
                        "active_procs": active_procs,
                        "discovered": discovered,
                        "csv": payload["csv"],
                        "shadow": payload["shadow"],
                        "log_tail": payload["log_tail"],
                        "snap_frames": snap_frames,
                        "mon_frames": mon_frames,
                    },
                )

        live_npz = out_root / "live_preview.npz"

        chosen_mode = source
        if source == "auto":
            if live_npz.exists():
                use_live = True
                if esm_field != "lai" and (snap_frames or mon_frames):
                    try:
                        with np.load(live_npz) as zchk:
                            use_live = esm_field in zchk.files
                    except Exception:
                        use_live = False
                if use_live:
                    chosen_mode = "live"
                elif snap_frames:
                    chosen_mode = "snapshots"
                elif mon_frames:
                    chosen_mode = "monthly"
            elif snap_frames:
                chosen_mode = "snapshots"
            elif mon_frames:
                chosen_mode = "monthly"

        if chosen_mode == "live" and live_npz.exists():
            try:
                mtime = live_npz.stat().st_mtime
                spec = _ESM_GLOBE_SPECS.get(esm_field, _ESM_GLOBE_SPECS["lai"])
                cache_key = (str(out_root), "live", 0, mtime, esm_field)
                cached = self.engine._frame_cache.get(cache_key)
                if cached is None:
                    with np.load(live_npz) as zf:
                        zfiles = set(zf.files)
                        lat_deg = np.asarray(zf["lat_deg"], dtype=np.float32)
                        lon_deg = np.asarray(zf["lon_deg"], dtype=np.float32)
                        t2_c = np.asarray(zf["t2_k"], dtype=np.float32) - 273.15
                        precip = (
                            np.asarray(zf["precip_mm_day"], dtype=np.float32)
                            if "precip_mm_day" in zfiles
                            else np.zeros_like(t2_c)
                        )
                        olr = np.asarray(zf["olr"], dtype=np.float32) if "olr" in zfiles else np.full_like(t2_c, 240.0)
                        lai_base = np.asarray(zf["lai"], dtype=np.float32)
                        surf_type = np.asarray(zf["surf_type"], dtype=np.int8)
                        has_ocn_mesh = "ocn_lat_deg" in zfiles and "ocn_sst_c" in zfiles
                        lwp_gm2 = np.asarray(zf["lwp_gm2"], dtype=np.float32) if "lwp_gm2" in zfiles else None
                        iwp_gm2 = np.asarray(zf["iwp_gm2"], dtype=np.float32) if "iwp_gm2" in zfiles else None
                        swe_land = np.asarray(zf["swe_land"], dtype=np.float32) if "swe_land" in zfiles else None
                        z_topo = np.asarray(zf["z_topo"], dtype=np.float32) if "z_topo" in zfiles else None
                        h_canopy = np.asarray(zf["h_canopy"], dtype=np.float32) if "h_canopy" in zfiles else None
                        soil_wet = np.asarray(zf["soil_wet"], dtype=np.float32) if "soil_wet" in zfiles else None
                        wave_hs_m = np.asarray(zf["wave_hs_m"], dtype=np.float32) if "wave_hs_m" in zfiles else None
                        u850_u = np.asarray(zf["u850_u"], dtype=np.float32) if "u850_u" in zfiles else (np.asarray(zf["u10_u"], dtype=np.float32) if "u10_u" in zfiles else None)
                        u850_v = np.asarray(zf["u850_v"], dtype=np.float32) if "u850_v" in zfiles else (np.asarray(zf["u10_v"], dtype=np.float32) if "u10_v" in zfiles else None)
                        u250_u = np.asarray(zf["u250_u"], dtype=np.float32) if "u250_u" in zfiles else None
                        u250_v = np.asarray(zf["u250_v"], dtype=np.float32) if "u250_v" in zfiles else None
                        lgt_km2yr = (
                            np.asarray(zf["lightning_flash_rate"], dtype=np.float32) * _FL_M2S_TO_KM2YR
                            if "lightning_flash_rate" in zfiles
                            else None
                        )
                        spr_km2yr = (
                            np.asarray(zf["sprite_rate"], dtype=np.float32) * _FL_M2S_TO_KM2YR
                            if "sprite_rate" in zfiles
                            else None
                        )
                        elv_km2yr = (
                            np.asarray(zf["elves_rate"], dtype=np.float32) * _FL_M2S_TO_KM2YR
                            if "elves_rate" in zfiles
                            else None
                        )
                        bj_km2yr = (
                            np.asarray(zf["blue_jet_rate"], dtype=np.float32) * _FL_M2S_TO_KM2YR
                            if "blue_jet_rate" in zfiles
                            else None
                        )
                        gj_km2yr = (
                            np.asarray(zf["gigantic_jet_rate"], dtype=np.float32) * _FL_M2S_TO_KM2YR
                            if "gigantic_jet_rate" in zfiles
                            else None
                        )
                        solar_decl_deg = float(zf["solar_decl_deg"]) if "solar_decl_deg" in zfiles else None
                        subsolar_lon_deg = float(zf["subsolar_lon_deg"]) if "subsolar_lon_deg" in zfiles else None
                        nation_id_arr = np.asarray(zf["nation_id"], dtype=np.int16) if "nation_id" in zfiles else None
                        pop_dens_arr = np.asarray(zf["pop_density_km2"], dtype=np.float32) if "pop_density_km2" in zfiles else None
                        if has_ocn_mesh:
                            ocn_lat_deg = np.asarray(zf["ocn_lat_deg"], dtype=np.float32)
                            ocn_lon_deg = np.asarray(zf["ocn_lon_deg"], dtype=np.float32)
                            ocn_wet = np.asarray(zf["ocn_wet"], dtype=np.uint8) if "ocn_wet" in zfiles else None
                            ocn_depth_m = np.asarray(zf["ocn_depth_m"], dtype=np.float32) if "ocn_depth_m" in zfiles else None
                            sst_c = np.asarray(zf["ocn_sst_c"], dtype=np.float32)
                            ocn_spd = np.asarray(zf["ocn_speed_ms"], dtype=np.float32) if "ocn_speed_ms" in zfiles else np.zeros_like(sst_c)
                            ocn_u_ms = np.asarray(zf["ocn_u_ms"], dtype=np.float32) if "ocn_u_ms" in zfiles else None
                            ocn_v_ms = np.asarray(zf["ocn_v_ms"], dtype=np.float32) if "ocn_v_ms" in zfiles else None
                            seaice = np.asarray(zf["ocn_seaice_frac"], dtype=np.float32) if "ocn_seaice_frac" in zfiles else np.zeros_like(sst_c)
                            ocn_is_wind = False
                        else:
                            ocn_lat_deg = ocn_lon_deg = ocn_wet = ocn_depth_m = ocn_u_ms = ocn_v_ms = None
                            sst_c = np.asarray(zf["sst_c"], dtype=np.float32) if "sst_c" in zfiles else t2_c
                            seaice = np.asarray(zf["seaice_frac"], dtype=np.float32) if "seaice_frac" in zfiles else np.zeros_like(t2_c)
                            ocn_spd = np.asarray(zf["u850_ms"], dtype=np.float32) if "u850_ms" in zfiles else (np.asarray(zf["u10_ms"], dtype=np.float32) if "u10_ms" in zfiles else np.zeros_like(t2_c))
                            ocn_is_wind = True

                        avail_esm = [k for k in _ESM_GLOBE_SPECS if k in zfiles]
                        if "lai" not in avail_esm:
                            avail_esm.insert(0, "lai")
                        esm_missing = False
                        if esm_field == "lai":
                            f3 = lai_base
                        elif esm_field == "lightning_flash_rate" and lgt_km2yr is not None:
                            f3 = lgt_km2yr
                        elif esm_field == "sprite_rate" and spr_km2yr is not None:
                            f3 = spr_km2yr
                        elif esm_field == "elves_rate" and elv_km2yr is not None:
                            f3 = elv_km2yr
                        elif esm_field == "blue_jet_rate" and bj_km2yr is not None:
                            f3 = bj_km2yr
                        elif esm_field == "gigantic_jet_rate" and gj_km2yr is not None:
                            f3 = gj_km2yr
                        elif esm_field in zfiles:
                            f3 = np.asarray(zf[esm_field], dtype=np.float32)
                            if esm_field == "nation_id":
                                f3 = np.where(f3 >= 0, f3, np.float32("nan"))
                        else:
                            esm_missing = True
                            f3 = np.full_like(t2_c, float(spec[1]))

                        yr = int(zf["year"])
                        day_yr = float(zf["day_in_yr"])
                        sim_days = float(zf["sim_days"])
                        wall_spd = float(zf["wall_s_per_day"])
                        date_str = str(zf["date_str"]) if "date_str" in zfiles else ""
                    if not date_str:
                        run_toml_p = out_root / "run_config.toml"
                        rc = load_aoba_toml(run_toml_p) if run_toml_p.exists() else {}
                        fc = rc.get("forcing", {})
                        cal = AobaCalendar(
                            start_date=str(fc.get("start_date", "2000-01-01")),
                            calendar_type=str(fc.get("calendar_type", "gregorian")),
                        )
                        date_str = cal.date_at(sim_days * 86400.0).iso_date
                    if solar_decl_deg is None:
                        solar_decl_deg = math.degrees(math.asin(max(-1.0, min(1.0, math.sin(math.radians(23.44)) * math.sin(2.0 * math.pi * (day_yr / 365.2425))))))
                    raster = self.engine.regrid_fields(
                        lat_deg, lon_deg, t2_c, precip, f3, surf_type,
                        esm_range=(spec[1], spec[2]), esm_mask_mode=spec[3],
                        olr=olr, sst_c=sst_c, seaice_frac=seaice, ocn_speed_ms=ocn_spd,
                        ocn_lat_deg=ocn_lat_deg, ocn_lon_deg=ocn_lon_deg, ocn_wet=ocn_wet,
                        ocn_is_wind=ocn_is_wind,
                        lwp_gm2=lwp_gm2, iwp_gm2=iwp_gm2, swe_land=swe_land, z_topo=z_topo,
                        h_canopy=h_canopy, soil_wet=soil_wet, wave_hs_m=wave_hs_m, u10_u=u850_u, u10_v=u850_v,
                        u250_u=u250_u, u250_v=u250_v,
                        ocn_u_ms=ocn_u_ms, ocn_v_ms=ocn_v_ms, ocn_depth_m=ocn_depth_m,
                        lightning_km2yr=lgt_km2yr, sprite_km2yr=spr_km2yr,
                        elves_km2yr=elv_km2yr, blue_jet_km2yr=bj_km2yr, gigantic_jet_km2yr=gj_km2yr,
                        solar_decl_deg=solar_decl_deg, subsolar_lon_deg=subsolar_lon_deg,
                        nation_id=nation_id_arr, pop_density_km2=pop_dens_arr,
                    )
                    meta = {
                        "source": "live_preview.npz",
                        "year": yr,
                        "day_in_yr": round(day_yr, 2),
                        "sim_days": round(sim_days, 2),
                        "wall_s_per_day": round(wall_spd, 2),
                        "date_str": date_str,
                        "n_cells": int(lat_deg.size),
                        "mtime": mtime,
                        "esm_field": esm_field,
                        "esm_label": spec[0],
                        "esm_missing": esm_missing,
                        "avail_esm_fields": avail_esm,
                        "has_tle": bool(lgt_km2yr is not None or spr_km2yr is not None),
                    }
                    cached = {"raster": raster, "meta": meta}
                    if len(self.engine._frame_cache) > 16:
                        self.engine._frame_cache.clear()
                    self.engine._frame_cache[cache_key] = cached
                payload["raster"] = cached["raster"]
                payload["meta"] = cached["meta"]
                payload["frames"] = snap_frames if snap_frames else mon_frames
                payload["obs_benchmark"] = _compute_obs_benchmark(payload.get("csv", {}))
                return payload
            except Exception:
                pass

        frames = mon_frames if (chosen_mode == "monthly" and mon_frames) else (snap_frames if snap_frames else mon_frames)
        kind_used = "monthly" if (chosen_mode == "monthly" and mon_frames) else ("snapshots" if snap_frames else "monthly")
        payload["frames"] = frames
        if frames:
            idx = len(frames) - 1 if (frame_req < 0 or frame_req >= len(frames)) else int(frame_req)
            finfo = frames[idx]
            store_p = Path(finfo["store"])
            mtime = store_p.stat().st_mtime if store_p.exists() else 0.0
            cache_key = (str(out_root), kind_used, idx, mtime, esm_field)
            cached = self.engine._frame_cache.get(cache_key)
            if cached is None:
                try:
                    zdat = _load_zarr_frame_payload(out_root, finfo, kind_used, esm_field=esm_field)
                    spec = _ESM_GLOBE_SPECS.get(esm_field, _ESM_GLOBE_SPECS["lai"])
                    raster = self.engine.regrid_fields(
                        zdat["lat_deg"], zdat["lon_deg"], zdat["t2_c"], zdat["precip"], zdat["f3"], zdat["surf_type"],
                        esm_range=(spec[1], spec[2]), esm_mask_mode=spec[3],
                        olr=zdat["olr"], sst_c=zdat["sst_c"], seaice_frac=zdat["seaice"],
                        ocn_speed_ms=zdat.get("u850_ms"),
                        ocn_lat_deg=zdat["ocn_lat_deg"], ocn_lon_deg=zdat["ocn_lon_deg"], ocn_wet=zdat["ocn_wet"],
                        ocn_is_wind=True,
                        lwp_gm2=zdat["lwp_gm2"], iwp_gm2=zdat["iwp_gm2"], swe_land=zdat["swe_land"],
                        z_topo=zdat["z_topo"], h_canopy=zdat["h_canopy"], soil_wet=zdat["soil_wet"], wave_hs_m=zdat["wave_hs_m"],
                        u10_u=zdat.get("u850_u"), u10_v=zdat.get("u850_v"),
                        u250_u=zdat.get("u250_u"), u250_v=zdat.get("u250_v"),
                        lightning_km2yr=zdat["lightning_km2yr"], sprite_km2yr=zdat["sprite_km2yr"],
                        elves_km2yr=zdat["elves_km2yr"], blue_jet_km2yr=zdat["blue_jet_km2yr"],
                        gigantic_jet_km2yr=zdat["gigantic_jet_km2yr"],
                        nation_id=zdat.get("nation_id"), pop_density_km2=zdat.get("pop_density_km2"),
                    )
                    sim_d = float(finfo["sim_days"])
                    run_toml_p = out_root / "run_config.toml"
                    rc = load_aoba_toml(run_toml_p) if run_toml_p.exists() else {}
                    fc = rc.get("forcing", {})
                    cal = AobaCalendar(
                        start_date=str(fc.get("start_date", "2000-01-01")),
                        calendar_type=str(fc.get("calendar_type", "gregorian")),
                    )
                    meta = {
                        "source": zdat["src_lbl"],
                        "sim_days": round(sim_d, 2),
                        "date_str": cal.date_at(sim_d * 86400.0).iso_date,
                        "n_cells": int(zdat["lat_deg"].size),
                        "esm_field": esm_field,
                        "esm_label": spec[0],
                        "esm_missing": bool(zdat["esm_missing"]),
                        "avail_esm_fields": zdat["avail_esm"],
                        "has_tle": bool(zdat["lightning_km2yr"] is not None or zdat["sprite_km2yr"] is not None),
                    }
                    cached = {"raster": raster, "meta": meta}
                    self.engine._frame_cache[cache_key] = cached
                except Exception as exc:
                    payload["meta"] = {"source": "error", "error": str(exc)}
                    return payload
            payload["raster"] = cached["raster"]
            payload["meta"] = cached["meta"]
            payload["active_frame_idx"] = idx
        else:
            payload["meta"] = {"source": "waiting_for_first_output"}

        payload["obs_benchmark"] = _compute_obs_benchmark(payload.get("csv", {}))
        return payload


# =============================================================================
# Interactive Workbench HTML5 UI (Config + Run + Live 3 Rotating Globes)
# =============================================================================
_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" type="image/png" href="/assets/aoba_icon.png" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+JP:wght@400;500;600;700&family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous" onload="if (typeof CURRENT_DOC_BASE !== 'undefined' && document.getElementById('doc-viewer') && document.getElementById('doc-viewer').innerHTML) loadDoc(CURRENT_DOC_BASE);"></script>
<title>AOBA Studio — 設定・実行・監視・リアルタイム地球可視化</title>
<style>
  @font-face {
    font-family: "IBM Plex Math";
    src: url("https://cdn.jsdelivr.net/npm/@ibm/plex-math@1.1.0/fonts/complete/woff2/IBMPlexMath-Regular.woff2") format("woff2");
    font-weight: 400;
    font-style: normal;
    font-display: swap;
  }
  :root {
    --bg: #0c1119;
    --panel: #141c27;
    --panel-2: #1b2432;
    --border: #2a374b;
    --text: #e7eef8;
    --muted: #93a4bd;
    --accent: #38bdf8;
    --accent-2: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --sans: "IBM Plex Sans", "IBM Plex Sans JP", "Hiragino Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --math: "IBM Plex Math", "STIX Two Math", "Cambria Math", Georgia, serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #101929 0%, #0d1423 100%);
    border-bottom: 1px solid var(--border);
    padding: 12px 22px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    position: sticky; top: 0; z-index: 30;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-badge {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, #0284c7, #10b981);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; color: #fff; font-size: 16px;
  }
  .brand h1 { margin: 0; font-size: 17px; font-weight: 700; }
  .brand p { margin: 0; font-size: 12px; color: var(--muted); }
  .header-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pill {
    padding: 4px 10px; border-radius: 999px; font-size: 12px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill strong { color: var(--accent); }
  .pill.modified strong { color: var(--warn); }
  .pill.live { border-color: rgba(16, 185, 129, 0.5); color: #6ee7b7; }
  button {
    cursor: pointer; border-radius: 7px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text);
    padding: 7px 13px; font-size: 13px; font-weight: 600;
    transition: background 0.15s, border-color 0.15s;
  }
  button:hover { background: #243043; border-color: #3d5270; }
  button.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #059669; border-color: #10b981; color: #fff; }
  button.success:hover { background: #047857; }
  button.danger { background: #991b1b; border-color: #ef4444; color: #fee2e2; }
  button.danger:hover { background: #7f1d1d; }
  .tabs {
    display: flex; gap: 4px; padding: 9px 22px 0;
    border-bottom: 1px solid var(--border); background: #101620;
    overflow-x: auto;
  }
  .tab-btn {
    border: none; border-bottom: 2px solid transparent; border-radius: 6px 6px 0 0;
    background: transparent; color: var(--muted); padding: 9px 14px; font-size: 13px;
    white-space: nowrap;
  }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); background: var(--panel); }
  main { padding: 18px 22px 60px; max-width: 1520px; margin: 0 auto; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  .globes-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  @media (max-width: 1120px) { .grid-2, .globes-3 { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px 18px; margin-bottom: 16px;
  }
  .card h2 { margin: 0 0 6px; font-size: 15px; color: #f1f5f9; }
  .card .sub { margin: 0 0 12px; font-size: 12.5px; color: var(--muted); }
  .field-row {
    display: grid; grid-template-columns: 1fr 165px; gap: 10px;
    align-items: center; padding: 8px 0; border-bottom: 1px solid #1e2837;
  }
  .field-row:last-child { border-bottom: none; }
  .field-label { font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
  .field-desc { font-size: 11.5px; color: var(--muted); }
  .tag-mod {
    font-size: 10px; padding: 1px 6px; border-radius: 4px;
    background: rgba(251, 191, 36, 0.16); color: var(--warn); border: 1px solid rgba(251, 191, 36, 0.35);
  }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%; background: #0a0f17; border: 1px solid var(--border);
    color: var(--text); border-radius: 6px; padding: 6px 9px;
    font-size: 13px; font-family: var(--mono);
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .switch { display: inline-flex; align-items: center; gap: 8px; cursor: pointer; font-size: 13px; }
  .switch input { width: 17px; height: 17px; accent-color: var(--accent-2); }
  canvas { display: block; width: 100%; background: #070b12; border-radius: 10px; border: 1px solid #223045; }
  .globe-card {
    background: #0d131d; border: 1px solid #26344a; border-radius: 12px;
    padding: 12px; text-align: center;
  }
  .globe-card h3 { margin: 0 0 4px; font-size: 14px; color: #e2e8f0; }
  .globe-card .g-sub { font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }
  .globe-canvas { width: 100%; max-width: 310px; aspect-ratio: 1 / 1; margin: 0 auto; cursor: grab; border-radius: 10px; }
  .globe-canvas:active { cursor: grabbing; }
  .globe-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 8px; }
  .globe-head h3 { margin: 0; font-size: 13.5px; text-align: left; }
  .globe-fs-btn { padding: 2px 7px; font-size: 12px; line-height: 1.25; border-radius: 6px; background: rgba(15, 23, 42, 0.72); border: 1px solid #334155; color: #94a3b8; cursor: pointer; flex-shrink: 0; }
  .globe-fs-btn:hover { color: #e0f2fe; border-color: var(--accent); background: rgba(14, 165, 233, 0.18); }
  .theater-tab { padding: 4px 10px; font-size: 11.5px; border-radius: 999px; background: rgba(15, 23, 42, 0.75); border: 1px solid #334155; color: #cbd5e1; cursor: pointer; }
  .theater-tab:hover { border-color: var(--accent); color: #f8fafc; }
  .theater-tab.active { background: rgba(14, 165, 233, 0.25); border-color: #38bdf8; color: #e0f2fe; font-weight: 700; }
  .cbar {
    height: 10px; border-radius: 5px; margin: 10px 16px 4px; border: 1px solid #334155;
  }
  .cbar-labels {
    display: flex; justify-content: space-between; font-size: 11px; color: var(--muted);
    font-family: var(--mono); padding: 0 14px;
  }
  .kpi-strip {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px; margin-top: 10px;
  }
  .kpi {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px;
  }
  .kpi .k-title { font-size: 11px; color: var(--muted); }
  .kpi .k-val { font-size: 15px; font-weight: 700; color: var(--accent); font-family: var(--mono); }
  .preset-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }
  .preset-group-box {
    background: rgba(15, 23, 42, 0.55); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; margin-bottom: 14px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .preset-row { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  .preset-btn {
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    padding: 6px 11px; font-size: 12.5px; font-weight: 600; border-radius: 7px;
    cursor: pointer; transition: background 0.14s, border-color 0.14s, color 0.14s;
  }
  .preset-btn:hover:not(:disabled) { background: #243043; border-color: #475569; }
  .preset-btn.active {
    background: rgba(14, 165, 233, 0.22); border-color: var(--accent); color: #e0f2fe;
    box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.38);
  }
  .preset-btn.active.bgc-off {
    background: rgba(148, 163, 184, 0.20); border-color: #94a3b8; color: #f1f5f9;
    box-shadow: inset 0 0 0 1px rgba(148, 163, 184, 0.35);
  }
  .preset-btn:disabled { opacity: 0.38; cursor: not-allowed; pointer-events: none; }
  .template-bar {
    background: rgba(15,23,42,0.78); border-bottom: 1px solid var(--border);
    padding: 8px 20px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  }
  .scope-badge {
    font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
    border: 1px solid #334155; background: #0f172a; color: #94a3b8; white-space: nowrap;
  }
  .mode-seg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .mode-seg-btn {
    text-align: left; padding: 9px 11px; border-radius: 9px; border: 1px solid var(--border);
    background: rgba(15,23,42,0.7); color: var(--text); cursor: pointer; transition: all 0.14s;
  }
  .mode-seg-btn:hover { border-color: var(--accent); }
  .mode-seg-btn.active { background: rgba(14,165,233,0.16); border-color: #38bdf8; box-shadow: inset 0 0 0 1px rgba(56,189,248,0.35); }
  .mode-seg-title { font-size: 12.5px; font-weight: 700; display: block; }
  .mode-seg-sub { font-size: 11px; color: var(--muted); display: block; margin-top: 2px; }
  .sub-panel {
    margin: 8px 0 10px 0; padding: 10px 12px;
    background: rgba(15,23,42,0.55); border: 1px solid #334155; border-radius: 8px;
  }
  .dimmed-group { opacity: 0.48; transition: opacity 0.15s; }
  .cmd-box {
    background: #0a0e14; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-family: var(--mono); font-size: 12px; color: #a5f3fc;
    overflow-x: auto; white-space: nowrap;
  }
  .registry-layout { display: grid; grid-template-columns: 260px 1fr; gap: 16px; }
  @media (max-width: 900px) { .registry-layout { grid-template-columns: 1fr; } }
  .sec-list button {
    width: 100%; text-align: left; margin-bottom: 5px; display: flex;
    justify-content: space-between; align-items: center; font-weight: 500;
  }
  .sec-list button.active { background: #0c4a6e; border-color: #38bdf8; color: #fff; }
  .toast {
    position: fixed; right: 20px; bottom: 20px; background: #064e3b;
    border: 1px solid #10b981; color: #ecfdf5; padding: 10px 16px;
    border-radius: 8px; font-size: 13px; font-weight: 600; display: none; z-index: 60;
  }
  .tree-box, .log-box {
    background: #090d14; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 14px; font-family: var(--mono); font-size: 12px; white-space: pre-wrap;
    overflow: auto; color: #cbd5e1; max-height: 290px;
  }
  .hover-banner {
    background: #101a28; border: 1px solid #2b4263; border-radius: 8px;
    padding: 8px 14px; font-family: var(--mono); font-size: 12.5px; color: #bae6fd;
    margin-bottom: 12px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;
  }
  .docs-layout { display: grid; grid-template-columns: 280px 1fr; gap: 16px; align-items: start; }
  @media (max-width: 960px) { .docs-layout { grid-template-columns: 1fr; } }
  .doc-sidebar { position: sticky; top: 76px; max-height: calc(100vh - 100px); overflow-y: auto; }
  .toc-link {
    display: block; padding: 4px 6px; font-size: 12px; color: var(--muted);
    text-decoration: none; border-radius: 5px; cursor: pointer;
  }
  .toc-link:hover { background: var(--panel-2); color: var(--accent); }
  .toc-link.h3 { padding-left: 16px; font-size: 11.5px; }
  .doc-content { max-height: calc(100vh - 140px); overflow-y: auto; padding: 20px 26px; font-size: 14px; line-height: 1.72; }
  .doc-content h1 { font-size: 22px; margin-top: 0; border-bottom: 1px solid var(--border); padding-bottom: 8px; color: #f8fafc; }
  .doc-content h2 { font-size: 17px; margin-top: 26px; border-bottom: 1px solid #223045; padding-bottom: 5px; color: var(--accent); }
  .doc-content h3 { font-size: 15px; margin-top: 18px; color: #a7f3d0; }
  .doc-content table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 12.5px; }
  .doc-content th, .doc-content td { border: 1px solid var(--border); padding: 6px 9px; text-align: left; vertical-align: top; }
  .doc-content th { background: var(--panel-2); color: #f1f5f9; }
  .doc-content pre { background: #090d14; border: 1px solid var(--border); padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; }
  .doc-content code { background: #0d1522; padding: 1px 5px; border-radius: 4px; font-family: var(--mono); font-size: 12.5px; color: #bae6fd; }
  .doc-content pre code { background: transparent; padding: 0; }
  .doc-content blockquote { border-left: 3px solid var(--accent); margin: 10px 0; padding: 4px 12px; color: var(--muted); background: #101723; border-radius: 0 6px 6px 0; }
  .math-block {
    background: #0d1523; border: 1px solid #24344c; border-radius: 8px;
    padding: 11px 16px; margin: 12px 0; overflow-x: auto;
    font-family: var(--math);
    font-size: 16px; color: #f1f5f9;
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }
  .math-block-eq { flex: 1; text-align: center; line-height: 1.65; font-style: normal; overflow-x: auto; overflow-y: hidden; }
  .math-tag { flex-shrink: 0; font-family: var(--mono); font-size: 12.5px; font-style: normal; color: #94a3b8; user-select: text; }
  .math-inline { font-family: var(--math); font-style: normal; color: #e0f2fe; padding: 0 1px; }
  .math-block .katex-display { margin: 0; }
  .math-block .katex { font-size: 1.04em; color: #f1f5f9; }
  .math-inline .katex { font-size: 1.01em; color: #e0f2fe; }
  .katex .text { font-family: var(--sans); }
  .math-rm { font-style: normal; }
  .math-it { font-style: italic; }
  .math-bf { font-style: normal; font-weight: 700; }
  .math-block sup, .math-block sub, .math-inline sup, .math-inline sub { font-size: 0.72em; line-height: 0; position: relative; vertical-align: baseline; }
  .math-block sup, .math-inline sup { top: -0.45em; }
  .math-block sub, .math-inline sub { bottom: -0.25em; }
  .math-frac { display: inline-flex; flex-direction: column; vertical-align: middle; text-align: center; font-size: 0.88em; margin: 0 3px; line-height: 1.15; }
  .math-frac > span:first-child { border-bottom: 1px solid #cbd5e1; padding: 0 4px 2px; }
  .math-frac > span:last-child { padding: 2px 4px 0; }
  .math-sqrt { display: inline-flex; align-items: stretch; vertical-align: middle; }
  .math-sqrt-rad { font-style: normal; font-size: 1.12em; line-height: 1.0; padding-right: 1px; }
  .math-sqrt-body { border-top: 1px solid #cbd5e1; padding: 0 3px; }
  .math-over { display: inline-block; border-top: 1px solid #cbd5e1; line-height: 1.05; padding-top: 1px; }
  .math-under { display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; line-height: 1.1; }
  .math-under > span:last-child { font-size: 0.72em; color: #94a3b8; border-top: 1px solid #64748b; padding-top: 1px; }
  .math-aligned { border-collapse: collapse; margin: 0 auto; }
  .math-aligned td { border: none !important; padding: 2px 4px !important; background: transparent !important; vertical-align: middle; }
  .math-aligned td.al-r { text-align: right; }
  .math-aligned td.al-l { text-align: left; }
  .math-cases-wrap { display: inline-flex; align-items: center; vertical-align: middle; }
  .math-cases-brace { font-style: normal; font-size: 2.1em; font-weight: 200; line-height: 0.9; margin-right: 4px; color: #cbd5e1; }
  .doc-fig { margin: 16px 0; text-align: center; }
  .doc-fig img { max-width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); box-shadow: 0 4px 18px rgba(0,0,0,0.35); background: #f8fafc; }
  .doc-fig figcaption { font-size: 12px; color: var(--muted); margin-top: 6px; }
  .rst-badge { display: inline-block; margin-left: 5px; padding: 1px 6px; border-radius: 999px; font-size: 10.5px; font-weight: 700; background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35); }
  .rst-badge.fresh { background: rgba(251, 191, 36, 0.16); color: var(--warn); border-color: rgba(251, 191, 36, 0.35); }
  .rst-badge.from-run { background: rgba(52, 211, 153, 0.16); color: var(--accent-2); border-color: rgba(52, 211, 153, 0.35); }
  .modal-backdrop { position: fixed; inset: 0; background: rgba(5, 10, 18, 0.78); backdrop-filter: blur(5px); z-index: 200; display: none; align-items: center; justify-content: center; padding: 18px; }
  .modal-backdrop.open { display: flex; }
  .modal-card { width: 100%; max-width: 680px; max-height: 90vh; overflow-y: auto; background: var(--panel); border: 1px solid #334155; border-radius: 14px; box-shadow: 0 20px 56px rgba(0, 0, 0, 0.6); padding: 20px 22px; }
  .modal-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 14px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }
  .modal-head h2 { margin: 0; font-size: 16px; color: #f8fafc; }
  .rst-section { margin-bottom: 14px; }
  .rst-section-title { font-size: 12px; font-weight: 700; color: var(--accent); letter-spacing: 0.03em; margin-bottom: 8px; }
  .rst-radio-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  @media (max-width: 640px) { .rst-radio-grid { grid-template-columns: 1fr; } }
  .rst-radio-card { display: flex; flex-direction: column; gap: 4px; padding: 10px 11px; border-radius: 9px; border: 1px solid var(--border); background: var(--panel-2); cursor: pointer; transition: border-color 0.15s, background 0.15s; }
  .rst-radio-card:hover { border-color: #475569; }
  .rst-radio-card.active { border-color: var(--accent); background: rgba(56, 189, 248, 0.10); }
  .rst-radio-card .r-head { display: flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 700; color: #f1f5f9; }
  .rst-radio-card .r-desc { font-size: 11px; color: var(--muted); line-height: 1.4; }
  .rst-subbox { background: #0d1420; border: 1px solid #26344a; border-radius: 10px; padding: 12px 14px; margin-top: 10px; }
  .rst-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  @media (max-width: 640px) { .rst-row { grid-template-columns: 1fr; } }
  .rst-hint { font-size: 11.5px; color: #93c5fd; background: rgba(56, 189, 248, 0.09); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 7px; padding: 7px 10px; margin-top: 8px; line-height: 1.45; }
  .rst-preview { background: #080d14; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-family: var(--mono); font-size: 11.5px; color: #a5f3fc; word-break: break-all; line-height: 1.5; white-space: pre-wrap; }
  .modal-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--border); }
  body.edu-mode .research-only { display: none !important; }
  #edu-root { display: none; max-width: 1860px; margin: 0 auto; padding: 10px 18px 24px; }
  body.edu-mode #edu-root { display: block; }
  .edu-top-grid { display: grid; grid-template-columns: 1.75fr 1fr; gap: 12px; margin-bottom: 12px; }
  @media (max-width: 1080px) { .edu-top-grid { grid-template-columns: 1fr; } }
  .edu-globes-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 4px; }
  @media (max-width: 1200px) { .edu-globes-4 { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 680px) { .edu-globes-4 { grid-template-columns: 1fr; } }
  .edu-charts-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 960px) { .edu-charts-2 { grid-template-columns: 1fr; } }
  .edu-preset-btn { padding: 4px 10px; font-size: 11.5px; border-radius: 999px; background: var(--panel-2); border: 1px solid var(--border); color: var(--text); cursor: pointer; }
  .edu-preset-btn:hover { border-color: #475569; color: #fff; }
  .edu-preset-btn.active { background: rgba(14, 165, 233, 0.22); border-color: var(--accent); color: #e0f2fe; font-weight: 700; }
  #btn-edu-toggle.active { background: rgba(16, 185, 129, 0.22); border-color: #34d399; color: #d1fae5; }
  .edu-spec-bar { font-size: 11.5px; color: #a5f3fc; background: rgba(14, 165, 233, 0.10); border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 8px; padding: 7px 10px; margin-bottom: 10px; line-height: 1.45; }
  .hesm-split { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; margin-top: 10px; }
  @media (max-width: 1080px) { .hesm-split { grid-template-columns: 1fr; } }
  .hesm-scroll { max-height: 410px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; padding-right: 4px; }
  .hesm-nation-card { background: rgba(15, 23, 42, 0.72); border: 1px solid #1e293b; border-radius: 9px; padding: 8px 10px; font-size: 11.5px; }
  .hesm-cop-item { background: rgba(15, 23, 42, 0.65); border: 1px solid #1e293b; border-radius: 8px; padding: 7px 10px; font-size: 11.5px; }
  .hesm-pill { display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700; border: 1px solid #334155; background: rgba(30, 41, 59, 0.8); color: #cbd5e1; }
  .hesm-pill.ok { border-color: rgba(16, 185, 129, 0.45); background: rgba(16, 185, 129, 0.14); color: #6ee7b7; }
  .hesm-pill.warn { border-color: rgba(245, 158, 11, 0.45); background: rgba(245, 158, 11, 0.14); color: #fcd34d; }
  .hesm-bar-wrap { display: flex; height: 7px; border-radius: 4px; overflow: hidden; background: #0b1120; margin-top: 4px; }
  .edu-pin-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; font-size: 12.5px; color: #cbd5e1; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <canvas id="aoba-header-icon" width="96" height="96"
            onclick="triggerOthelloFlip()"
            title="AOBA Othello Grid — Click to flip / クリックでオセロ反転"
            style="width:46px;height:46px;border-radius:11px;display:block;cursor:pointer;flex-shrink:0;"></canvas>
    <div>
      <h1>AOBA Studio</h1>
      <p id="brand-sub-p" data-i18n="brand_sub">設定 (TOML <span id="param-total">329</span>項目) → 実行 → 監視 → リアルタイム 6地球可視化</p>
    </div>
  </div>
  <div class="header-actions">
    <span class="pill research-only" id="mod-pill"><span data-i18n="mod_prefix">変更:</span> <strong id="mod-count">0</strong></span>
    <span class="pill" id="run-badge" data-i18n="run_idle">待機中</span>
    <button id="btn-edu-toggle" onclick="toggleEducationMode()" data-i18n="btn_edu_mode">🎓 教育モード</button>
    <button id="lang-btn" onclick="toggleLang()">🌐 日本語 / EN</button>
    <button class="research-only" onclick="resetAll()" data-i18n="btn_reset">初期値に戻す</button>
    <button class="research-only" onclick="saveTomlPrompt()" data-i18n="btn_save">TOML保存</button>
    <button class="research-only" id="btn-restart-cfg" onclick="openRestartModal()">🔄 <span data-i18n="btn_restart_cfg">リスタート設定</span><span class="rst-badge" id="restart-mode-badge">自動再開</span></button>
    <select id="launch-device" class="research-only" title="実行デバイス / Compute Device" style="width:112px; font-size:12px; padding:6px 8px;">
      <option value="auto">Auto (GPU)</option>
      <option value="cuda">CUDA GPU</option>
      <option value="mps">MPS GPU</option>
      <option value="cpu">CPU</option>
    </select>
    <button class="primary research-only" id="btn-start-run" onclick="launchFromStudio()" data-i18n="btn_launch">▶ この設定で実行＆監視</button>
    <button class="danger" id="btn-stop-run" onclick="stopManagedRun()" style="display:none;" data-i18n="btn_stop">■ ジョブを停止</button>
  </div>
</header>

<div class="tabs research-only" style="align-items:center;">
  <button class="tab-btn active" onclick="switchTab('grid', this)" data-i18n="tab_grid">1. モデル構成・格子・陸面共有</button>
  <button class="tab-btn" onclick="switchTab('forcing', this)" data-i18n="tab_forcing">2. 境界条件・外力・氷床</button>
  <button class="tab-btn" onclick="switchTab('output', this)" data-i18n="tab_output">3. 出力ファイル・間隔</button>
  <button class="tab-btn" onclick="switchTab('registry', this)" data-i18n="tab_registry">4. 全パラメタ (<span id="tab-param-total">250</span>)</button>
  <button class="tab-btn" onclick="switchTab('monitor', this)" data-i18n="tab_monitor">5. 監視＆7地球プレビュー 🌍</button>
  <button class="tab-btn" onclick="switchTab('toml', this)" data-i18n="tab_toml">6. TOML・CLI</button>
  <button class="tab-btn" onclick="switchTab('docs', this)" data-i18n="tab_docs">7. ドキュメント 📖</button>
  <span id="hw-badge" class="pill" style="font-size:11px; margin-left:auto;"></span>
</div>

<main class="research-only">
  <!-- TAB 1: MODEL MODE, MESH & CRM LAND SHARING -->
  <div id="tab-grid" class="tab-pane active">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="g_canvas_title">全球正20面体 SCVT 格子 &amp; 埋め込み CRM スケール図</h2>
        <p class="sub" data-i18n="g_canvas_sub">Glevel に応じた全球 Voronoi セル分割と、埋め込まれる周期 CRM 領域・MAML 陸面タイル共有・鉛直ストレッチ層をリアルタイム描画します。</p>
        <canvas id="gridCanvas" width="760" height="440"></canvas>
        <div class="kpi-strip">
          <div class="kpi"><div class="k-title" data-i18n="kpi_ncell">全球セル数 N<sub>cell</sub></div><div class="k-val" id="kpi-ncell">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="kpi_dx">ホスト平均格子幅 Δx</div><div class="k-val" id="kpi-dx">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="kpi_crmw">CRM ドメイン幅</div><div class="k-val" id="kpi-crmw">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="kpi_subcols">全球総サブカラム数</div><div class="k-val" id="kpi-subcols">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="kpi_pts">総3D格子点 (×nz)</div><div class="k-val" id="kpi-pts">-</div></div>
        </div>
      </div>
      <div class="card">
        <h2 data-i18n="g_ctrl_title">実行モード・水平解像度 (SCVT) &amp; CRM–陸面共有設定</h2>
        <div class="sub-panel" id="tab1-aoba-mode-exp-box" style="margin-bottom:10px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
            <span class="field-label" data-i18n="mode_exp_title">2層構成セレクタ: <code>AOBA-*</code> モード × 実験境界条件</span>
            <button type="button" class="preset-btn" onclick="applyComposedModeExp()" data-i18n="btn_apply_mode_exp">適用</button>
          </div>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
            <select id="sel-aoba-mode" onchange="onSelectAobaMode()"></select>
            <select id="sel-aoba-exp" onchange="onSelectAobaExp()"></select>
          </div>
          <div id="mode-exp-compat-msg" class="field-desc" style="margin-top:5px; color:#94a3b8;"></div>
        </div>
        <div class="sub-panel" id="tab1-exec-mode-card">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
            <span class="field-label" data-i18n="exec_mode_title">モデル結合・単体モード (<code>ocean_mode</code>)</span>
          </div>
          <div class="mode-seg" id="tab1-mode-seg">
            <button type="button" class="mode-seg-btn" data-exec-kind="coupled" onclick="setExecutionKind('coupled')">
              <span class="mode-seg-title" data-i18n="m_coupled_t">🌍 大気海洋結合 Coupled</span>
              <span class="mode-seg-sub" data-i18n="m_coupled_s">大気・CRM・3D OGCM 双方向結合</span>
            </button>
            <button type="button" class="mode-seg-btn" data-exec-kind="agcm" onclick="setExecutionKind('agcm')">
              <span class="mode-seg-title" data-i18n="m_agcm_t">☁️ AGCM 大気単体</span>
              <span class="mode-seg-sub" data-i18n="m_agcm_s">規定 SST・海氷 (AMIP 境界)</span>
            </button>
            <button type="button" class="mode-seg-btn" data-exec-kind="ogcm" onclick="setExecutionKind('ogcm')">
              <span class="mode-seg-title" data-i18n="m_ogcm_t">🌊 OGCM 海洋単体</span>
              <span class="mode-seg-sub" data-i18n="m_ogcm_s">規定大気外力で海洋・海氷・BGCのみ</span>
            </button>
          </div>
          <div id="tab1-mode-summary" class="field-desc" style="margin-top:6px; color:#cbd5e1;"></div>
          <div id="exec-boundary-detail" style="margin-top:10px; padding-top:10px; border-top:1px solid #1e293b;"></div>
        </div>
        <div class="preset-group-box" id="res-preset-bar">
          <div class="preset-row">
            <span class="scope-badge" data-i18n="grid_scope_badge">解像度・構成プリセット (外力・シナリオは維持)</span>
            <button type="button" class="preset-btn" data-res-preset="ag6_og7_ossp" onclick="applyResolutionPreset('ag6_og7_ossp')" data-i18n="pre_res_ag6_og7">AG6 OG7 OSSP (標準)</button>
            <button type="button" class="preset-btn" data-res-preset="ag5_og5_ossp" onclick="applyResolutionPreset('ag5_og5_ossp')" data-i18n="pre_res_ag5_og5">AG5 OG5 OSSP (中解像度)</button>
            <button type="button" class="preset-btn" data-res-preset="ag4_og7_spinup" onclick="applyResolutionPreset('ag4_og7_spinup')" data-i18n="pre_res_ag4_og7">AG4 OG7 (海洋スピンアップ)</button>
            <button type="button" class="preset-btn" data-res-preset="gcrm" onclick="applyGCRMPreset()" data-i18n="pre_res_gcrm">GCRM (SP OFF・陽的雲解像)</button>
            <button type="button" class="preset-btn" data-res-preset="edu_light" onclick="applyResolutionPreset('edu_light')" data-i18n="pre_res_edu">教育用・軽量 (AG4 OG4)</button>
          </div>
        </div>
        <div class="preset-group-box" id="bgc-toggle-box">
          <div class="preset-row">
            <span class="scope-badge" data-i18n="bgc_scope_badge">物質循環 BGC (海洋BGC + 陸域C/N + Fe/LNOx)</span>
            <button type="button" class="preset-btn" data-bgc-state="on" onclick="setBgcEnabled(true)" data-i18n="btn_bgc_on">BGC ON</button>
            <button type="button" class="preset-btn bgc-off" data-bgc-state="off" onclick="setBgcEnabled(false)" data-i18n="btn_bgc_off">BGC OFF</button>
            <span class="field-desc" id="tab1-bgc-status" style="margin-left:4px;"></span>
          </div>
          <details id="bgc-details-collapse" style="margin-top:6px;">
            <summary style="cursor:pointer; font-size:11.5px; color:var(--muted); user-select:none;" data-i18n="bgc_detail_summary">▶ 個別 BGC スイッチを展開・編集</summary>
            <div id="bgc-detail-fields" style="margin-top:8px;"></div>
          </details>
        </div>
        <div class="field-row">
          <div>
            <div class="field-label">glevel <span class="field-desc" data-i18n="glevel_desc">(大気 正20面体再帰分割レベル: 0〜15)</span></div>
            <input type="range" id="rng-glevel" min="0" max="15" step="1" oninput="setKey('grid','glevel',parseInt(this.value))" />
          </div>
          <input type="number" id="inp-grid-glevel" min="0" max="15" step="1" onchange="setKey('grid','glevel',parseInt(this.value))" />
        </div>
        <div class="field-row" id="grp-ocean-glevel">
          <div>
            <div class="field-label">ocean_glevel <span class="field-desc" data-i18n="ocean_glevel_desc">(海洋 OGCM 分割レベル: 0=大気と同等, 1〜15=独立設定)</span> <span id="ocean-glevel-info" class="field-desc" style="color:#38bdf8; margin-left:4px;"></span></div>
            <input type="range" id="rng-ocean-glevel" min="0" max="15" step="1" oninput="setKey('forcing','ocean_glevel',parseInt(this.value))" />
          </div>
          <input type="number" id="inp-forcing-ocean_glevel" min="0" max="15" step="1" onchange="setKey('forcing','ocean_glevel',parseInt(this.value))" />
        </div>
        <div class="sub-panel" id="grp-sp-mode">
          <div class="field-label" style="margin-bottom:4px;"><code>enable_superparam</code> <span class="field-desc" id="lbl-quick-sp-mode">大気対流モード</span> <span id="quick-sp-mode-info" class="field-desc" style="color:#f59e0b; margin-left:4px;"></span></div>
          <select id="sel-quick-sp-mode" style="width:100%;" onchange="setQuickSPMode(this.value === 'true')"></select>
        </div>
        <div class="sub-panel" id="crm-sfc-share-panel">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px;">
            <div class="field-label"><code>crm_sfc_tiles</code> <span class="field-desc" id="lbl-quick-crm-share">CRM大気カラム・陸面共有設定 (MAML)</span></div>
            <span id="crm-sfc-share-info" class="field-desc" style="color:#34d399; font-family:var(--mono);"></span>
          </div>
          <div style="display:grid; grid-template-columns:1.35fr 1fr 82px; gap:8px; align-items:center;">
            <select id="sel-quick-crm-sfc-share" style="width:100%;" onchange="setQuickCrmSfcShareMode(this.value)"></select>
            <select id="sel-quick-crm-sfc-count" style="width:100%;" onchange="setKey('forcing','crm_sfc_tiles',parseInt(this.value))"></select>
            <input type="number" id="inp-quick-crm-sfc-tiles" min="0" max="4096" step="1" style="width:100%;" onchange="setKey('forcing','crm_sfc_tiles',Math.max(0,parseInt(this.value)||0))" />
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:14px; margin-top:7px; font-size:11.5px; color:#cbd5e1;">
            <label class="switch" style="font-size:11.5px;"><input type="checkbox" id="chk-quick-maml-topo" onchange="setKey('forcing','enable_maml_subgrid_topo',this.checked)" /> <span id="lbl-quick-maml-topo">MAML サブグリッド地形・日射斜度補正</span></label>
            <label class="switch" style="font-size:11.5px;"><input type="checkbox" id="chk-quick-maml-wet" onchange="setKey('forcing','enable_maml_wetlands_lakes',this.checked)" /> <span id="lbl-quick-maml-wet">MAML 氾濫原・湿地タイル</span></label>
          </div>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:8px 0 10px 0; padding:10px 12px; background:rgba(15,23,42,0.55); border:1px solid #334155; border-radius:8px;">
          <div id="grp-atmos-grid">
            <div class="field-label" style="margin-bottom:4px;"><code>atmos_grid_mode</code> <span class="field-desc" id="lbl-quick-atmos-grid">大気水平グリッド</span></div>
            <select id="sel-quick-atmos-grid" style="width:100%;" onchange="setKey('grid','atmos_grid_mode',this.value)"></select>
          </div>
          <div id="grp-ocean-grid">
            <div class="field-label" style="margin-bottom:4px;"><code>ocean_grid_mode</code> <span class="field-desc" id="lbl-quick-ocean-grid">海洋水平グリッド (3D OGCM)</span></div>
            <select id="sel-quick-ocean-grid" style="width:100%;" onchange="setKey('forcing','ocean_grid_mode',this.value)"></select>
          </div>
        </div>
        <div id="grp-ocean-strides" style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:0 0 10px 0; padding:10px 12px; background:rgba(15,23,42,0.55); border:1px solid #334155; border-radius:8px;">
          <div>
            <div class="field-label" style="margin-bottom:4px;"><code>ocean_stride</code> <span class="field-desc" id="lbl-quick-ocean-stride">海洋タイムステップ倍率</span> <span id="quick-dt-ocn-info" class="field-desc" style="color:#38bdf8; margin-left:4px;"></span></div>
            <input type="number" id="inp-quick-ocean-stride" min="1" max="48" step="1" style="width:100%;" onchange="setKey('forcing','ocean_stride',Math.max(1,parseInt(this.value)||1))" />
          </div>
          <div>
            <div class="field-label" style="margin-bottom:4px;"><code>ocean_bgc_stride</code> <span class="field-desc" id="lbl-quick-ocean-bgc-stride">海洋BGC間隔 [OGCMステップ]</span> <span id="quick-dt-bgc-info" class="field-desc" style="color:#38bdf8; margin-left:4px;"></span></div>
            <input type="number" id="inp-quick-ocean-bgc-stride" min="1" max="48" step="1" style="width:100%;" onchange="setKey('forcing','ocean_bgc_stride',Math.max(1,parseInt(this.value)||1))" />
          </div>
        </div>
        <div id="grid-fields"></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: BOUNDARY CONDITIONS, FORCING & DYNAMIC ICESHEET -->
  <div id="tab-forcing" class="tab-pane">
    <div class="preset-group-box" id="scenario-preset-box">
      <div class="preset-row">
        <span class="scope-badge" data-i18n="scen_grp_conc">濃度駆動 CMIP7</span>
        <button type="button" class="preset-btn" data-scen-preset="picontrol" onclick="applyScenarioPreset('picontrol')" data-i18n="scen_picontrol">piControl (1850)</button>
        <button type="button" class="preset-btn" data-scen-preset="historical" onclick="applyScenarioPreset('historical')" data-i18n="scen_historical">historical</button>
        <button type="button" class="preset-btn" data-scen-preset="ssp119" onclick="applyScenarioPreset('ssp119')">SSP1-1.9</button>
        <button type="button" class="preset-btn" data-scen-preset="ssp126" onclick="applyScenarioPreset('ssp126')">SSP1-2.6</button>
        <button type="button" class="preset-btn" data-scen-preset="ssp245" onclick="applyScenarioPreset('ssp245')">SSP2-4.5</button>
        <button type="button" class="preset-btn" data-scen-preset="ssp370" onclick="applyScenarioPreset('ssp370')">SSP3-7.0</button>
        <button type="button" class="preset-btn" data-scen-preset="ssp585" onclick="applyScenarioPreset('ssp585')">SSP5-8.5</button>
        <button type="button" class="preset-btn" data-scen-preset="abrupt4xco2" onclick="applyScenarioPreset('abrupt4xco2')" data-i18n="scen_4xco2">abrupt-4×CO₂</button>
        <button type="button" class="preset-btn" data-scen-preset="1pctco2" onclick="applyScenarioPreset('1pctco2')" data-i18n="scen_1pctco2">1pctCO₂</button>
        <span class="scope-badge" data-i18n="forcing_scope_badge" style="margin-left:auto;">シナリオ設定のみ変更 (格子・結合モードは維持)</span>
      </div>
      <div class="preset-row">
        <span class="scope-badge" data-i18n="scen_grp_paleo">古気候・惑星</span>
        <button type="button" class="preset-btn" data-scen-preset="green_sahara_6ka" onclick="applyScenarioPreset('green_sahara_6ka')" data-i18n="scen_gs6ka">6 ka 緑のサハラ</button>
        <button type="button" class="preset-btn" data-scen-preset="lgm" onclick="applyScenarioPreset('lgm')" data-i18n="scen_lgm">21 ka 最終氷期 (LGM)</button>
        <button type="button" class="preset-btn" data-scen-preset="pangaea" onclick="applyScenarioPreset('pangaea')" data-i18n="scen_pangaea">250 Ma パンゲア</button>
        <button type="button" class="preset-btn" data-scen-preset="snowball" onclick="applyScenarioPreset('snowball')" data-i18n="scen_snowball">全球凍結 (Snowball)</button>
        <button type="button" class="preset-btn" data-scen-preset="aquaplanet" onclick="applyScenarioPreset('aquaplanet')" data-i18n="scen_aqua">水惑星 (Aquaplanet)</button>
        <button type="button" class="preset-btn" data-scen-preset="trappist1e" onclick="applyScenarioPreset('trappist1e')" data-i18n="scen_trappist">TRAPPIST-1e</button>
      </div>
      <div class="preset-row">
        <span class="scope-badge" data-i18n="scen_grp_emis">排出量駆動 (BGC ON時のみ)</span>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_picontrol" onclick="applyScenarioPreset('esm_picontrol')">esm-piControl</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_hist" onclick="applyScenarioPreset('esm_hist')">esm-hist</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_ssp119" onclick="applyScenarioPreset('esm_ssp119')">esm-SSP1-1.9</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_ssp126" onclick="applyScenarioPreset('esm_ssp126')">esm-SSP1-2.6</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_ssp245" onclick="applyScenarioPreset('esm_ssp245')">esm-SSP2-4.5</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_ssp370" onclick="applyScenarioPreset('esm_ssp370')">esm-SSP3-7.0</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_ssp585" onclick="applyScenarioPreset('esm_ssp585')">esm-SSP5-8.5</button>
        <button type="button" class="preset-btn" data-emis-driven="1" data-scen-preset="esm_zec" onclick="applyScenarioPreset('esm_zec')">esm-ZEC</button>
        <span class="field-desc" id="tab2-emis-hint" style="margin-left:auto;"></span>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="f_title">惑星・軌道・大気境界外力 (Forcing)</h2>
        <div id="forcing-fields"></div>
      </div>
      <div>
        <div class="card">
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-bottom:8px;">
            <h2 style="margin:0;" data-i18n="co2_card_title">大気 CO₂ 強制シナリオ ＆ 外部データ更新</h2>
            <div style="display:flex; gap:6px; flex-wrap:wrap;">
              <button class="btn-secondary" style="padding:5px 10px; font-size:12px;" onclick="fetchLatestCO2(false)" data-i18n="btn_noaa">🌐 NOAA最新取得</button>
              <button class="btn-secondary" style="padding:5px 10px; font-size:12px;" onclick="fetchLatestCO2(true)" data-i18n="btn_resync">🔄 全ソース再同期</button>
            </div>
          </div>
          <div id="co2-status-lbl" class="sub" style="margin-bottom:8px;">Loading CO2 catalog...</div>
          <canvas id="co2Canvas" width="600" height="180"></canvas>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-top:10px; padding-top:8px; border-top:1px solid #1e293b;">
            <span id="o3-status-lbl" class="sub" style="margin:0;">-</span>
            <div style="display:flex; gap:6px; flex-wrap:wrap;">
              <button class="btn-secondary" style="padding:4px 9px; font-size:11px;" onclick="fetchOzoneData('CMIP6')" data-i18n="btn_cmip6_o3">🌐 CMIP6 O₃取得</button>
              <button class="btn-secondary" style="padding:4px 9px; font-size:11px;" onclick="fetchOzoneData('CMIP7')" data-i18n="btn_cmip7_o3">🌐 CMIP7 O₃取得</button>
            </div>
          </div>
        </div>
        <div class="card">
          <h2 data-i18n="ice_title">平衡/加速 SIA 氷床モデル設定 (Dynamic Ice Sheet)</h2>
          <div id="icesheet-fields"></div>
        </div>
        <div class="card">
          <h2 data-i18n="ice_chart_title">氷床加速係数 &amp; EMA 減衰曲線</h2>
          <canvas id="iceCanvas" width="600" height="220"></canvas>
        </div>
        <div class="card" id="hesm-config-card">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
            <h2 style="margin:0;" data-i18n="hesm_cfg_title">🏛️ 内生社会経済・AI国家代表・COP国際交渉 (HESM)</h2>
            <span id="hesm-gemma-badge" class="sub" style="margin:0; font-size:11px;">Checking Gemma cache...</span>
          </div>
          <div class="preset-row" style="margin-bottom:8px;">
            <button type="button" class="preset-btn" id="btn-hesm-gemma" onclick="applyHesmPreset('local_gemma')" data-i18n="btn_hesm_gemma">🤖 AI Gemma 国家交渉 ON</button>
            <button type="button" class="preset-btn" id="btn-hesm-heur" onclick="applyHesmPreset('heuristic')" data-i18n="btn_hesm_heur">⚖️ 高速ルール国家 ON</button>
            <button type="button" class="preset-btn" id="btn-hesm-off" onclick="applyHesmPreset('off')" data-i18n="btn_hesm_off">⏸️ HESM OFF</button>
          </div>
          <div id="socioecon-fields"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 3: OUTPUT STREAMS & CADENCE -->
  <div id="tab-output" class="tab-pane">
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="out_title">出力ファイル種類・時間平均 / 瞬時値・変数群</h2>
        <div id="output-fields"></div>
      </div>
      <div class="card">
        <h2 data-i18n="out_tree_title">出力ディレクトリ構成 &amp; 推定データ容量</h2>
        <div class="kpi-strip">
          <div class="kpi"><div class="k-title" data-i18n="est_mean">時間平均 Zarr / 年</div><div class="k-val" id="est-mean-gb">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="est_snap">瞬時値 Zarr / 年</div><div class="k-val" id="est-snap-gb">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="est_rst">リスタート / 回</div><div class="k-val" id="est-rst-gb">-</div></div>
          <div class="kpi"><div class="k-title" data-i18n="est_tot">合計 (全期間)</div><div class="k-val" id="est-total-gb">-</div></div>
        </div>
        <h3 style="margin:14px 0 6px; font-size:13px; color:var(--muted);" data-i18n="out_struct_lbl">生成されるディレクトリ構造</h3>
        <div class="tree-box" id="output-tree"></div>
      </div>
    </div>
  </div>

  <!-- TAB 4: FULL PARAMETER REGISTRY -->
  <div id="tab-registry" class="tab-pane">
    <div class="card" style="padding:12px 16px; display:flex; flex-wrap:wrap; gap:12px; align-items:center;">
      <input type="text" id="search-box" placeholder="パラメタ名で検索 (例: v_cmax, albedo, sia, mynn...)" style="max-width:420px;" oninput="renderRegistrySection()" />
      <label class="switch"><input type="checkbox" id="filter-mod" onchange="renderRegistrySection()" /> <span data-i18n="lbl_filter_mod">変更された項目のみ表示</span></label>
    </div>
    <div class="registry-layout">
      <div class="card sec-list" id="sec-buttons"></div>
      <div class="card">
        <h2 id="reg-sec-title">-</h2>
        <p class="sub" data-i18n="reg_sync_sub">保存された TOML から起動時に各モジュール定数・GPU カーネル定数へ自動同期されます。</p>
        <div id="reg-fields"></div>
      </div>
    </div>
  </div>

  <!-- TAB 5: LIVE MONITOR & 7 INTERACTIVE GLOBES -->
  <div id="tab-monitor" class="tab-pane">
    <div class="card">
      <div style="display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between;">
        <div>
          <h2 style="margin:0;" data-i18n="mon_ctrl_title">リアルタイム監視 ＆ 表示ソース</h2>
          <p class="sub" style="margin:2px 0 0;" data-i18n="mon_ctrl_sub">MPS GPU 上で稼働中の計算（既存の外部ジョブやこの画面から起動した実験）を邪魔せず、CPU バックグラウンド処理でリアルタイムプレビューを生成します。</p>
        </div>
      </div>

      <div style="display:grid; grid-template-columns: 1.5fr 1fr 1fr 1fr; gap:10px; margin-top:12px; align-items:end;">
        <div>
          <label style="font-size:11.5px; color:var(--muted);" data-i18n="lbl_watch_dir">監視対象の出力ディレクトリ (既存実験を選択)</label>
          <select id="watch-dir-select" onchange="onWatchDirSelect(this.value)"></select>
        </div>
        <div>
          <label style="font-size:11.5px; color:var(--muted);" data-i18n="lbl_watch_src">表示ソース</label>
          <select id="watch-source" onchange="fetchMonitorOnce()">
            <option value="auto" data-i18n="opt_auto">自動 (Live優先 / Zarr)</option>
            <option value="live" data-i18n="opt_live">Live Preview (日次)</option>
            <option value="snapshots" data-i18n="opt_snap">Snapshots Zarr (瞬時値)</option>
            <option value="monthly" data-i18n="opt_mon">Monthly Zarr (月平均)</option>
          </select>
        </div>
        <div>
          <label style="font-size:11.5px; color:var(--muted);" data-i18n="lbl_watch_frame">履歴フレーム選択 (Zarr閲覧時)</label>
          <select id="watch-frame" onchange="fetchMonitorOnce()"></select>
        </div>
        <div style="display:flex; gap:8px; align-items:center;">
          <button onclick="fetchMonitorOnce()" style="flex:1;" data-i18n="btn_refresh">⟳ 今すぐ更新</button>
          <label class="switch" style="font-size:12px;"><input type="checkbox" id="auto-poll" checked /> <span data-i18n="lbl_autopoll">2秒自動</span></label>
        </div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-title" data-i18n="mkpi_proc">稼働プロセス</div><div class="k-val" id="mon-proc">-</div></div>
        <div class="kpi"><div class="k-title" data-i18n="mkpi_time">表示データ時刻</div><div class="k-val" id="mon-time" style="white-space:nowrap;">-</div></div>
        <div class="kpi"><div class="k-title" data-i18n="mkpi_src">データソース</div><div class="k-val" id="mon-src" style="font-size:12px;">-</div></div>
        <div class="kpi"><div class="k-title" data-i18n="mkpi_cpu">CPU 投影処理時間</div><div class="k-val" id="mon-cpums">-</div></div>
        <div class="kpi"><div class="k-title" data-i18n="mkpi_latest">最新全球 T<sub>s</sub> / OLR / LAI</div><div class="k-val" id="mon-latest" style="font-size:12.5px;">-</div></div>
      </div>
    </div>

    <!-- HIMAWARI-8/9 TRUE-COLOR RGB SATELLITE EMULATOR -->
    <div class="card" style="margin-bottom:14px;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;">
        <div>
          <h2 style="margin:0;" data-i18n="hima_title">🛰️ ひまわり True-Color RGB エミュレータ</h2>
          <p class="sub" style="margin:2px 0 0;" data-i18n="hima_sub">太陽入射角・レイリー散乱・薄明・海洋サングリント・植生・積雪/海氷・LWP/IWP 雲の物理合成地球儀（クリックで全画面表示）。</p>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center;">
          <button class="preset-btn" onclick="openGlobeTheater('himawari')" style="font-size:12px; padding:5px 12px;" data-i18n="btn_fullscreen">⛶ 全画面表示</button>
        </div>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:18px; align-items:center; justify-content:center;">
        <div id="hero-globe-wrap" style="position:relative; width:380px; height:380px; flex-shrink:0;">
          <canvas id="globeHimawari" class="globe-canvas" width="380" height="380" style="width:380px; height:380px; max-width:380px; cursor:grab;" ondblclick="openGlobeTheater('himawari')"></canvas>
        </div>
        <div style="flex:1; min-width:260px; max-width:460px; display:flex; flex-direction:column; gap:10px; font-size:12.5px;">
          <div style="display:flex; flex-wrap:wrap; gap:12px;">
            <label class="switch"><input type="checkbox" id="hima-solar" checked onchange="markHeroDirty()" /> <span data-i18n="hima_solar">☀️ 太陽入射角（昼夜・薄明）</span></label>
            <label class="switch"><input type="checkbox" id="hima-night-ir" checked onchange="markHeroDirty()" /> <span data-i18n="hima_night_ir">🌙 夜間 GeoColor 赤外雲</span></label>
            <label class="switch"><input type="checkbox" id="hima-glint" checked onchange="markHeroDirty()" /> <span data-i18n="hima_glint">✨ 海洋サングリント＆白波</span></label>
            <label class="switch"><input type="checkbox" id="hima-tle" checked onchange="markHeroDirty()" /> <span data-i18n="hima_tle">⚡ 雷・スプライト (TLE)</span></label>
            <label class="switch"><input type="checkbox" id="hima-borders" checked onchange="markHeroDirty()" /> <span data-i18n="hima_borders">🗺️ 国境線</span></label>
            <label class="switch"><input type="checkbox" id="hima-urban" checked onchange="markHeroDirty()" /> <span data-i18n="hima_urban">🏙️ 都市域・夜間都市光</span></label>
          </div>
          <div id="hima-sun-info" style="font-size:11.5px; color:#94a3b8; background:rgba(15,23,42,0.55); padding:8px 10px; border-radius:8px; border:1px solid var(--border);" data-i18n="hima_sun_wait">
            太陽直下点: 計算待機中...（ドラッグ回転は下の6地球儀と同期）
          </div>
        </div>
      </div>
    </div>

    <!-- 4K HIGH-RES FULLSCREEN THEATER MODAL FOR ALL 7 GLOBES -->
    <div id="hima-theater" style="display:none; position:fixed; inset:0; z-index:9999; background:radial-gradient(ellipse at center, #060d1c 0%, #02040a 72%, #000 100%); flex-direction:column; align-items:center; justify-content:center; user-select:none;">
      <div style="position:absolute; top:14px; left:20px; right:20px; display:flex; justify-content:space-between; align-items:center; pointer-events:none; gap:10px;">
        <div style="pointer-events:auto; background:rgba(7,12,24,0.76); border:1px solid rgba(56,189,248,0.3); padding:7px 14px; border-radius:10px; backdrop-filter:blur(8px);">
          <div id="theater-title" style="font-size:14px; font-weight:700; color:#e0f2fe;">🛰️ AOBA Himawari True-Color Theater</div>
          <div id="theater-meta" style="font-size:11.5px; color:#94a3b8;" data-i18n="theater_hint">ドラッグで回転 / Esc で終了</div>
        </div>
        <div style="pointer-events:auto; display:flex; gap:8px;">
          <button onclick="toggleBrowserFullscreen()" style="background:rgba(15,23,42,0.82); color:#bae6fd; border:1px solid rgba(56,189,248,0.4); padding:6px 12px; font-size:12px;" data-i18n="btn_os_fs">🖥️ ブラウザ全画面</button>
          <button onclick="closeHimawariTheater()" style="background:rgba(127,29,29,0.85); color:#fecaca; border:1px solid rgba(248,113,113,0.5); padding:6px 14px; font-size:12px;" data-i18n="btn_close_esc">✕ 閉じる (Esc)</button>
        </div>
      </div>
      <div id="theater-stage" style="position:relative; width:min(80vh,80vw); height:min(80vh,80vw);">
        <canvas id="globeTheater" width="1536" height="1536" style="width:100%; height:100%; cursor:grab; background:transparent; border:none; border-radius:50%;"></canvas>
        <canvas id="globeTheaterStream" width="1536" height="1536" style="position:absolute; inset:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none; border-radius:50%;"></canvas>
      </div>
      <div style="position:absolute; bottom:14px; display:flex; flex-direction:column; gap:7px; align-items:center; max-width:94vw;">
        <div id="theater-cbar-wrap" style="display:none; width:min(420px, 84vw); background:rgba(7,12,24,0.78); border:1px solid rgba(56,189,248,0.25); padding:6px 12px; border-radius:10px; backdrop-filter:blur(8px);">
          <div id="theater-cbar" class="cbar" style="margin:2px 4px 4px;"></div>
          <div id="theater-cbar-labels" class="cbar-labels" style="padding:0 4px;"></div>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:center; background:rgba(7,12,24,0.82); border:1px solid rgba(56,189,248,0.3); padding:7px 14px; border-radius:12px; backdrop-filter:blur(8px); font-size:12px; color:#cbd5e1;">
          <div id="theater-switcher" style="display:flex; flex-wrap:wrap; gap:4px; align-items:center;">
            <button class="theater-tab active" data-panel="himawari" onclick="switchTheaterPanel('himawari')">🛰️ RGB</button>
            <button class="theater-tab" data-panel="t2" onclick="switchTheaterPanel('t2')">🌡️ T₂</button>
            <button class="theater-tab" data-panel="ir" onclick="switchTheaterPanel('ir')">☁️ OLR</button>
            <button class="theater-tab" data-panel="olr" onclick="switchTheaterPanel('olr')">🌧️ Precip</button>
            <button class="theater-tab" data-panel="sst" onclick="switchTheaterPanel('sst')">🌊 SST</button>
            <button class="theater-tab" data-panel="ocn" onclick="switchTheaterPanel('ocn')">🌀 Flow</button>
            <button class="theater-tab" data-panel="lai" onclick="switchTheaterPanel('lai')">🌿 ESM</button>
          </div>
          <div id="theater-hima-ctrls" style="display:flex; flex-wrap:wrap; gap:10px; align-items:center; border-left:1px solid #334155; padding-left:10px;">
            <label style="display:flex; align-items:center; gap:5px; cursor:pointer;"><input type="checkbox" id="theater-tle" checked onchange="document.getElementById('hima-tle').checked=this.checked; markHeroDirty();" /> <span data-i18n="hima_tle">⚡ 雷・スプライト (TLE)</span></label>
            <label style="display:flex; align-items:center; gap:5px; cursor:pointer;"><input type="checkbox" id="theater-borders" checked onchange="document.getElementById('hima-borders').checked=this.checked; markHeroDirty();" /> <span data-i18n="hima_borders">🗺️ 国境線</span></label>
            <label style="display:flex; align-items:center; gap:5px; cursor:pointer;"><input type="checkbox" id="theater-urban" checked onchange="document.getElementById('hima-urban').checked=this.checked; markHeroDirty();" /> <span data-i18n="hima_urban">🏙️ 都市域・夜間都市光</span></label>
          </div>
          <div id="theater-ocn-ctrls" style="display:none; flex-wrap:wrap; gap:8px; align-items:center; border-left:1px solid #334155; padding-left:10px;">
            <label style="display:flex; align-items:center; gap:5px; cursor:pointer;"><input type="checkbox" id="theater-stream-chk" checked onchange="document.getElementById('ocn-stream-mini').checked=this.checked; resetStreamParticles();" /> <span data-i18n="lbl_stream">🌀流線</span></label>
          </div>
        </div>
      </div>
    </div>
    <div class="card">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;">
        <div>
          <h2 style="margin:0;" data-i18n="globes_title">6地球 リアルタイム正射図法プレビュー (T<sub>2</sub> ・ 赤外雲 OLR ・ 降水 ・ SST ・ 海流 ・ LAI)</h2>
          <p class="sub" style="margin:2px 0 0;" data-i18n="globes_sub">ドラッグで任意の緯度経度へ傾け・回転できます。6つの地球儀が同期して自転します（SST・海流は高解像海洋格子を直接描画）。</p>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center;">
          <div style="display:inline-flex; align-items:center; gap:8px; background:var(--panel-2); border:1px solid var(--border); border-radius:8px; padding:4px 10px;">
            <button id="btn-rot-day" class="preset-btn active" onclick="toggleDaySideRot()" style="padding:3px 9px; font-size:12px; border-radius:6px;"><span id="lbl-sync-day" data-i18n="lbl_rot_day">☀️ 昼半球</span></button>
            <div style="display:flex; align-items:center; gap:6px; font-size:12px; color:var(--muted);">
              <span id="lbl-rot-still" data-i18n="lbl_rot_still" onclick="setGlobeRotMode('still', 0)" style="cursor:pointer; font-size:11.5px;">静止</span>
              <input type="range" id="globe-speed" min="0" max="45" step="1" value="0" style="width:96px; opacity:0.55;" oninput="onGlobeSpeedInput(this.value)" onmousedown="if(GLOBE_VIEW.rotMode==='day' && Number(this.value)===0) setGlobeRotMode('still', 0)" />
              <span id="lbl-rot-const" style="min-width:64px; font-family:var(--mono); font-size:11.5px; color:var(--muted);">一定</span>
            </div>
          </div>
          <label class="switch" style="font-size:12.5px;"><input type="checkbox" id="globe-grid" checked /> <span data-i18n="lbl_grid">経緯線</span></label>
          <button onclick="resetGlobeView()" style="padding:5px 10px; font-size:12px;" data-i18n="btn_reset_view">視点リセット</button>
        </div>
      </div>

      <div class="hover-banner">
        <span id="hover-coords" data-i18n="hover_hint">地球儀の上にマウスを置くと、その地点の緯度経度・T₂・赤外雲 OLR・降水・SST・海流・LAI が表示されます</span>
        <span id="view-angles" style="color:var(--muted);">Center: lat +18.0°, lon +140.0°</span>
      </div>

      <div class="globes-3">
        <div class="globe-card">
          <div class="globe-head">
            <h3 id="g-t2-title" data-i18n="g_t2_title">地表付近気温 T<sub>2</sub> [°C]</h3>
            <div style="display:flex; align-items:center; gap:5px;">
              <label style="display:flex; align-items:center; gap:3px; font-size:11px; color:var(--muted); cursor:pointer;">
                <input type="checkbox" id="t2-stream-mini" checked onchange="resetStreamParticles()" /> <span data-i18n="lbl_wind10">💨850hPa風</span>
              </label>
              <button class="globe-fs-btn" onclick="openGlobeTheater('t2')" title="全画面表示 / Fullscreen">⛶</button>
            </div>
          </div>
          <div style="position:relative; width:100%; max-width:310px; aspect-ratio:1/1; margin:0 auto;">
            <canvas id="globeT2" class="globe-canvas" width="300" height="300" style="width:100%; height:100%; max-width:none;" ondblclick="openGlobeTheater('t2')"></canvas>
            <canvas id="globeT2Stream" width="300" height="300" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none;"></canvas>
          </div>
          <div id="g-t2-cbar" class="cbar" style="background:linear-gradient(90deg, #1e1b4b, #1d4ed8, #38bdf8, #fde047, #f97316, #b91c1c);"></div>
          <div id="g-t2-cbar-labels" class="cbar-labels"><span>-45°C</span><span>-10°C</span><span>+15°C</span><span>+40°C</span></div>
        </div>
        <div class="globe-card">
          <div class="globe-head">
            <h3 id="g-ir-title" data-i18n="g_ir_title">衛星赤外雲 OLR [W m⁻²]</h3>
            <button class="globe-fs-btn" onclick="openGlobeTheater('ir')" title="全画面表示 / Fullscreen">⛶</button>
          </div>
          <canvas id="globeIR" class="globe-canvas" width="300" height="300" ondblclick="openGlobeTheater('ir')"></canvas>
          <div id="g-ir-cbar" class="cbar" style="background:linear-gradient(90deg, #f8fafc, #cbd5e1, #64748b, #1e3a5f, #0b1120);"></div>
          <div id="g-ir-cbar-labels" class="cbar-labels"><span>110</span><span>180</span><span>250</span><span>320 W/m²</span></div>
        </div>
        <div class="globe-card">
          <div class="globe-head">
            <h3 id="g-olr-title" data-i18n="g_olr_title">降水量 Precip [mm d⁻¹]</h3>
            <div style="display:flex; align-items:center; gap:5px;">
              <label style="display:flex; align-items:center; gap:3px; font-size:11px; color:var(--muted); cursor:pointer;">
                <input type="checkbox" id="precip-stream-mini" checked onchange="resetStreamParticles()" /> <span data-i18n="lbl_jet250">✈️250hPa風</span>
              </label>
              <button class="globe-fs-btn" onclick="openGlobeTheater('olr')" title="全画面表示 / Fullscreen">⛶</button>
            </div>
          </div>
          <div style="position:relative; width:100%; max-width:310px; aspect-ratio:1/1; margin:0 auto;">
            <canvas id="globeOLR" class="globe-canvas" width="300" height="300" style="width:100%; height:100%; max-width:none;" ondblclick="openGlobeTheater('olr')"></canvas>
            <canvas id="globePrecipStream" width="300" height="300" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none;"></canvas>
          </div>
          <div id="g-olr-cbar" class="cbar" style="background:linear-gradient(90deg, #0f172a, #1e3a8a, #0ea5e9, #34d399, #facc15, #f97316, #ec4899);"></div>
          <div id="g-olr-cbar-labels" class="cbar-labels"><span>0</span><span>4</span><span>10</span><span>18</span><span>25+ mm/d</span></div>
        </div>
        <div class="globe-card">
          <div class="globe-head">
            <h3 id="g-sst-title" data-i18n="g_sst_title">海面水温 SST [°C] &amp; 海氷</h3>
            <button class="globe-fs-btn" onclick="openGlobeTheater('sst')" title="全画面表示 / Fullscreen">⛶</button>
          </div>
          <canvas id="globeSST" class="globe-canvas" width="300" height="300" ondblclick="openGlobeTheater('sst')"></canvas>
          <div id="g-sst-cbar" class="cbar" style="background:linear-gradient(90deg, #172554, #1d4ed8, #06b6d4, #22c55e, #facc15, #f97316, #b91c1c);"></div>
          <div id="g-sst-cbar-labels" class="cbar-labels"><span>-2°C</span><span>+6°C</span><span>+15°C</span><span>+24°C</span><span>+32°C</span></div>
        </div>
        <div class="globe-card">
          <div class="globe-head">
            <h3 id="g-ocn-title" data-i18n="g_ocn_title">表層海流速 |u<sub>ocn</sub>|</h3>
            <div style="display:flex; align-items:center; gap:5px;">
              <select id="ocn-panel-mode" onchange="onOcnPanelModeChange()" style="font-size:11px; padding:2px 5px; width:auto;">
                <option value="ocean" data-i18n="opt_ocn_cur" selected>🌊 海流</option>
                <option value="wind" data-i18n="opt_ocn_wind">💨 850hPa風</option>
              </select>
              <label style="display:flex; align-items:center; gap:3px; font-size:11px; color:var(--muted); cursor:pointer;">
                <input type="checkbox" id="ocn-stream-mini" checked onchange="resetStreamParticles()" /> <span data-i18n="lbl_stream">🌀流線</span>
              </label>
              <button class="globe-fs-btn" onclick="openGlobeTheater('ocn')" title="全画面表示 / Fullscreen">⛶</button>
            </div>
          </div>
          <div style="position:relative; width:100%; max-width:310px; aspect-ratio:1/1; margin:0 auto;">
            <canvas id="globeOCN" class="globe-canvas" width="300" height="300" style="width:100%; height:100%; max-width:none;" ondblclick="openGlobeTheater('ocn')"></canvas>
            <canvas id="globeOCNStream" width="300" height="300" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none;"></canvas>
          </div>
          <div id="g-ocn-cbar" class="cbar" style="background:linear-gradient(90deg, #040d1c, #0c2d5c, #0284c7, #22d3ee, #fde047, #f97316);"></div>
          <div id="g-ocn-cbar-labels" class="cbar-labels"><span>0.0</span><span>0.3</span><span>0.6</span><span>0.9</span><span>1.2+ m/s</span></div>
        </div>
        <div class="globe-card">
          <div class="globe-head">
            <h3 id="g-esm-title" data-i18n="g_lai_title">葉面積指数 LAI [m² m⁻²]</h3>
            <div style="display:flex; align-items:center; gap:5px;">
              <select id="esm-globe-field" onchange="fetchMonitorOnce()" style="font-size:11px; padding:2px 6px; width:auto; max-width:140px;">
                <option value="lai" data-i18n="esm_lai">LAI (植生)</option>
                <option value="h_canopy" data-i18n="esm_h_canopy">樹高 H_c [m]</option>
                <option value="f_evg" data-i18n="esm_f_evg">常緑率 f_evg</option>
                <option value="f_c4" data-i18n="esm_f_c4">C₄草本率 f_c4</option>
                <option value="o3_tco_du" data-i18n="esm_o3">全オゾン O₃ [DU]</option>
                <option value="lightning_flash_rate" data-i18n="esm_lgt">発雷頻度 [fl/km²/yr]</option>
                <option value="sprite_rate" data-i18n="esm_sprite">レッドスプライト・ハロー</option>
                <option value="elves_rate" data-i18n="esm_elves">エルブス ELVES</option>
                <option value="blue_jet_rate" data-i18n="esm_bjet">ブルージェット</option>
                <option value="gigantic_jet_rate" data-i18n="esm_gjet">巨大ジェット</option>
                <option value="volc_aod" data-i18n="esm_aod">火山・エアロゾル AOD</option>
                <option value="f_wetland" data-i18n="esm_wet">湿地・湖沼被覆率</option>
                <option value="d18o_precip_permil" data-i18n="esm_d18o">降水 δ¹⁸O [‰]</option>
                <option value="co2_sfc_ppmv" data-i18n="esm_co2">地表 CO₂ [ppmv]</option>
                <option value="ocn_chl_sfc" data-i18n="esm_chl">海洋 Chl [mg/m³]</option>
                <option value="ocn_o2_sfc" data-i18n="esm_o2">海洋溶存 O₂ [mmol/m³]</option>
                <option value="wave_hs_m" data-i18n="esm_wave">有義波高 H_s [m]</option>
                <option value="pop_density_km2" data-i18n="esm_pop_dens">人口密度 [人/km²]</option>
                <option value="nation_id" data-i18n="esm_nation_id">国家ブロック ID</option>
                <option value="tfp_climate_level_mult" data-i18n="esm_omega_tfp">気候 TFP 乗数 Ω</option>
              </select>
              <button class="globe-fs-btn" onclick="openGlobeTheater('lai')" title="全画面表示 / Fullscreen">⛶</button>
            </div>
          </div>
          <div id="g-esm-sub" class="g-sub" style="display:none;"></div>
          <canvas id="globeLAI" class="globe-canvas" width="300" height="300" ondblclick="openGlobeTheater('lai')"></canvas>
          <div id="g-esm-cbar" class="cbar" style="background:linear-gradient(90deg, #92704a, #a3a332, #4d9e38, #15803d, #064e3b);"></div>
          <div id="g-esm-cbar-labels" class="cbar-labels"><span>0</span><span>2</span><span>4</span><span>7 m²/m²</span></div>
        </div>
      </div>
    </div>

    <div class="card" id="hesm-monitor-card" style="display:none; margin-bottom:14px;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
        <div>
          <h2 style="margin:0;" data-i18n="hesm_mon_title">🏛️ AI 国家代表：国内意思決定 ＆ COP 国際交渉モニター</h2>
          <p class="sub" style="margin:2px 0 0;" data-i18n="hesm_mon_sub">発電投資・炭素税・有権者支持率・政権交代・CBAM/SAI国際協調と外交声明をリアルタイム監視します。</p>
        </div>
        <div id="hesm-summary-pills" style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;"></div>
      </div>
      <div class="hesm-split">
        <div>
          <div style="font-size:12px; font-weight:700; color:#bae6fd; margin-bottom:6px;" data-i18n="hesm_left_hdr">各国政権・支持率・国内政策レバー (交渉力 W_b 順)</div>
          <div id="hesm-nations-box" class="hesm-scroll"></div>
        </div>
        <div>
          <div style="font-size:12px; font-weight:700; color:#fde68a; margin-bottom:6px;" data-i18n="hesm_right_hdr">4年周期 COP サミット 2ラウンド交渉・外交声明</div>
          <div id="hesm-cop-box" class="hesm-scroll"></div>
        </div>
      </div>
    </div>

    <div class="card" id="obs-benchmark-card" style="margin-bottom:14px;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
        <h2 style="margin:0;" data-i18n="obs_bench_title">🛰️ 現代地球観測ベンチマーク比較 (ERA5 / CERES / GPCP / MODIS / NSIDC)</h2>
        <span class="sub" style="margin:0;" data-i18n="obs_bench_sub">直近最大365日平均との対照</span>
      </div>
      <div id="obs-benchmark-box" class="sub" data-i18n="obs_bench_wait">日次統計 (daily_global.csv) 待機中...</div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="ts_title">全球平均時系列モニター (`daily_global.csv`)</h2>
        <canvas id="tsCanvas" width="700" height="270"></canvas>
      </div>
      <div class="card">
        <h2 data-i18n="log_title">実行ログリアルタイム表示 (`run.log`)</h2>
        <div class="log-box" id="run-log-box">...</div>
      </div>
    </div>

    <div class="grid-2" style="margin-top:14px;">
      <div class="card">
        <h2 data-i18n="shadow_atm_title">OSSP 教師–学生シャドウ乖離：ホスト大気 (`distill_shadow.csv`)</h2>
        <canvas id="shadowAtmCanvas" width="700" height="240"></canvas>
      </div>
      <div class="card">
        <h2 data-i18n="shadow_land_title">OSSP 教師–学生シャドウ乖離：陸面タイル (`distill_shadow.csv`)</h2>
        <canvas id="shadowLandCanvas" width="700" height="240"></canvas>
      </div>
    </div>
  </div>

  <!-- TAB 6: LIVE TOML & RUN COMMAND -->
  <div id="tab-toml" class="tab-pane">
    <div class="card">
      <h2 data-i18n="toml_cmd_title">設定ファイルを指定した手動実行コマンド</h2>
      <div class="cmd-box" id="run-cmd-box"></div>
      <div style="margin-top:10px; display:flex; gap:8px;">
        <button onclick="copyRunCmd()" data-i18n="btn_copy_cmd">コマンドをコピー</button>
        <button onclick="downloadToml()" data-i18n="btn_dl_toml">TOMLダウンロード</button>
      </div>
    </div>
    <div class="card">
      <h2 data-i18n="toml_preview_title">統合設定 TOML プレビュー</h2>
      <div style="display:flex; gap:8px; margin-bottom:10px; align-items:center;">
        <span style="font-size:13px; color:var(--muted); min-width:85px;" data-i18n="lbl_save_path">保存パス:</span>
        <input type="text" id="toml-path-input" />
        <button class="success" onclick="saveTomlDirect()" data-i18n="btn_save_direct">保存</button>
      </div>
      <textarea id="toml-preview" rows="24" readonly></textarea>
    </div>
  </div>

  <!-- TAB 7: MODEL DOCUMENTATION READER -->
  <div id="tab-docs" class="tab-pane">
    <div class="docs-layout">
      <div class="card doc-sidebar">
        <h2 data-i18n="docs_menu_title">モデルドキュメント</h2>
        <div style="display:flex; flex-direction:column; gap:6px; margin-bottom:12px;">
          <button onclick="loadDoc('formulation')" id="docbtn-formulation" class="preset-btn active" data-i18n="doc_formulation">数理定式化モデル記述書 (全12章)</button>
          <button onclick="loadDoc('formulation_hesm')" id="docbtn-formulation_hesm" class="preset-btn" data-i18n="doc_formulation_hesm">HESM 社会経済・AI国家定式化</button>
          <button onclick="loadDoc('configurations')" id="docbtn-configurations" class="preset-btn" data-i18n="doc_configurations">実験構成例 (Configurations)</button>
          <button onclick="loadDoc('architecture')" id="docbtn-architecture" class="preset-btn" data-i18n="doc_architecture">アーキテクチャ ＆ 根拠文献</button>
          <button onclick="loadDoc('readme')" id="docbtn-readme" class="preset-btn" data-i18n="doc_readme">概要・クイックスタート (README)</button>
        </div>
        <div style="font-size:11.5px; color:var(--muted); margin-bottom:6px;" id="doc-filename-badge">-</div>
        <hr style="border:none; border-top:1px solid var(--border); margin:10px 0;" />
        <div style="font-size:12px; font-weight:700; color:var(--muted); margin-bottom:6px;" data-i18n="docs_toc_title">目次 (クリックで移動)</div>
        <div id="doc-toc"></div>
      </div>
      <div class="card doc-content" id="doc-viewer">
        <p style="color:var(--muted);">Loading documentation...</p>
      </div>
    </div>
  </div>
</main>

<!-- EDUCATION MODE SINGLE-SCREEN WORKSPACE -->
<section id="edu-root">
  <div class="edu-top-grid">
    <div class="card">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
        <div>
          <h2 style="margin:0;" data-i18n="edu_emis_title">🎛️ 未来の CO₂ 排出シナリオを描く (2025–2100)</h2>
          <p class="sub" style="margin:2px 0 0;" data-i18n="edu_emis_sub">10年ごとの丸いハンドルを上下にドラッグして、世界の CO₂ 排出量 [Gt CO₂/yr] を自由に選べます。</p>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
          <div style="display:inline-flex; border:1px solid var(--border); border-radius:999px; overflow:hidden; background:var(--panel-2);">
            <button id="edu-emis-span-all" class="edu-preset-btn" style="border:none; border-radius:0;" onclick="setEduEmisSpan(true)" data-i18n="edu_span_all">過去＋未来</button>
            <button id="edu-emis-span-fut" class="edu-preset-btn active" style="border:none; border-radius:0;" onclick="setEduEmisSpan(false)" data-i18n="edu_span_fut">未来のみ</button>
          </div>
          <button class="edu-preset-btn" data-edu-ssp="ssp119" onclick="applyEduSspPreset('ssp119')" data-i18n="edu_ssp119">🌿 脱炭素 (SSP1-1.9)</button>
          <button class="edu-preset-btn" data-edu-ssp="ssp245" onclick="applyEduSspPreset('ssp245')" data-i18n="edu_ssp245">⚖️ 中庸 (SSP2-4.5)</button>
          <button class="edu-preset-btn" data-edu-ssp="ssp585" onclick="applyEduSspPreset('ssp585')" data-i18n="edu_ssp585">🔥 高排出 (SSP5-8.5)</button>
        </div>
      </div>
      <canvas id="eduEmisCanvas" width="1040" height="220" style="width:100%; height:210px; cursor:ns-resize;"></canvas>
      <div style="display:flex; justify-content:space-between; align-items:center; margin-top:6px; font-size:12px; color:var(--muted);">
        <span id="edu-emis-budget">2025–2100 累計排出量: - Gt CO₂</span>
        <span data-i18n="edu_emis_hint">点線: IPCC SSP 参照カーブ / 負値 = 炭素回収 (CDR)</span>
      </div>
    </div>

    <div class="card" style="display:flex; flex-direction:column; justify-content:space-between;">
      <div>
        <h2 style="margin:0 0 6px;" data-i18n="edu_ctrl_title">🌍 地球シミュレータ実行 (教育モード)</h2>
        <div class="edu-spec-bar" data-i18n="edu_spec_bar">固定設定: 大気 G4 / 24層 ・ 海洋 3D OGCM G4 / 12層 ・ 生物化学 (海洋BGC+陸域炭素+植生) ON ・ 雷 ON ・ CMIP7 歴史火山 ON</div>
        <div style="display:flex; gap:6px; align-items:center; margin-bottom:8px;">
          <label style="font-size:11.5px; color:var(--muted); white-space:nowrap;" data-i18n="edu_lbl_src">既存データ:</label>
          <select id="edu-hist-source" onchange="onEduSourceChange()" style="font-size:12px; padding:4px 7px;">
            <option value="auto" data-i18n="edu_src_auto">自動（配布同梱 → ローカル）</option>
            <option value="bundled" data-i18n="edu_src_bundled">配布同梱データ (data/education)</option>
            <option value="local" data-i18n="edu_src_local">ローカル出力 (aoba_outputs)</option>
            <option value="custom" data-i18n="edu_src_custom">任意のフォルダを指定</option>
          </select>
        </div>
        <div id="edu-hist-custom-wrap" style="display:none; margin-bottom:8px;">
          <input type="text" id="edu-hist-custom-dir" placeholder="/path/to/education_historical_g4" onchange="onEduSourceChange()" style="font-size:11.5px; padding:4px 8px;" />
        </div>
        <div id="edu-hist-box" style="font-size:12px; color:#cbd5e1; background:var(--panel-2); border:1px solid var(--border); border-radius:8px; padding:8px 10px; margin-bottom:10px; line-height:1.5;">
          <span id="edu-hist-status">既存ヒストリカルデータの状態を確認中...</span>
        </div>
        <div style="display:flex; flex-direction:column; gap:7px;">
          <button class="primary" id="edu-btn-launch-future" onclick="runEducationReplayThenFuture()" style="padding:10px 14px; font-size:13.5px; font-weight:700;" data-i18n="edu_btn_future">▶ 過去アニメ再生 → 未来シナリオを実行</button>
          <button id="edu-btn-skip-replay" onclick="skipEduReplayToFuture()" style="display:none; padding:6px 12px; font-size:12px;" data-i18n="edu_btn_skip">⏭ 再生をスキップしてすぐ未来を実行</button>
          <details style="margin-top:2px; background:rgba(15,23,42,0.55); border:1px solid var(--border); border-radius:8px; padding:6px 10px;">
            <summary style="cursor:pointer; font-size:11.5px; color:var(--muted); user-select:none;" data-i18n="edu_admin_summary">🔧 業務用：基準データ準備 (piControl 850–1850 → Historical 1850–今年)</summary>
            <div style="margin-top:8px; display:flex; flex-direction:column; gap:6px;">
              <div id="edu-admin-status" style="font-size:11px; color:var(--muted);">-</div>
              <div style="display:flex; align-items:center; gap:12px; font-size:11.5px; color:#cbd5e1; padding:2px 0;">
                <label style="display:inline-flex; align-items:center; gap:4px; cursor:pointer;"><input type="radio" name="edu-admin-mode" value="resume" checked /> <span data-i18n="edu_admin_resume">🔄 リスタートから</span></label>
                <label style="display:inline-flex; align-items:center; gap:4px; cursor:pointer;"><input type="radio" name="edu-admin-mode" value="fresh" /> <span data-i18n="edu_admin_fresh">🆕 初めから</span></label>
              </div>
              <button id="edu-btn-launch-hist" onclick="launchEducationRun('historical')" style="padding:6px 10px; font-size:11.5px;" data-i18n="edu_btn_hist">📜 piControl (850–1850) → Historical (1850–今年) を準備実行</button>
            </div>
          </details>
        </div>
      </div>
      <div class="kpi-strip" style="margin-top:10px;">
        <div class="kpi"><div class="k-title" data-i18n="edu_kpi_year">年月日</div><div class="k-val" id="edu-kpi-year" style="font-size:13.5px;">-</div></div>
        <div class="kpi"><div class="k-title">CO₂ [ppmv]</div><div class="k-val" id="edu-kpi-co2">-</div></div>
        <div class="kpi"><div class="k-title" data-i18n="edu_kpi_gt">全球気温</div><div class="k-val" id="edu-kpi-gt">-</div></div>
        <div class="kpi"><div class="k-title" data-i18n="edu_kpi_pt">選択地点気温</div><div class="k-val" id="edu-kpi-pt">-</div></div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px;">
    <div class="edu-pin-bar">
      <div>
        <strong style="color:#e0f2fe;" data-i18n="edu_globes_title">🌏 リアルタイム地球儀（ドラッグで回転・クリックで任意地点を選択）</strong>
      </div>
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
        <span class="pill" id="edu-pin-badge" style="color:#fde047; border-color:rgba(250,204,21,0.4);">📍 東京 (35.7°N, 139.8°E)</span>
        <button onclick="resetEduPinTokyo()" style="padding:3px 9px; font-size:11.5px;" data-i18n="edu_btn_tokyo">📍 東京に戻す</button>
      </div>
    </div>
    <div class="edu-globes-4">
      <div class="globe-card">
        <div class="globe-head">
          <h3 data-i18n="edu_g_rgb">🛰️ ひまわり True-Color RGB</h3>
          <button class="globe-fs-btn" onclick="openGlobeTheater('himawari')" title="全画面表示 / Fullscreen">⛶</button>
        </div>
        <canvas id="eduGlobeHima" class="globe-canvas" width="300" height="300"></canvas>
      </div>
      <div class="globe-card">
        <div class="globe-head">
          <h3 data-i18n="edu_g_t2_wind">🌡️ 地表気温 T<sub>2</sub> [°C] ＆ 850hPa風</h3>
          <button class="globe-fs-btn" onclick="openGlobeTheater('t2')" title="全画面表示 / Fullscreen">⛶</button>
        </div>
        <div style="position:relative; width:100%; max-width:310px; aspect-ratio:1/1; margin:0 auto;">
          <canvas id="eduGlobeT2" class="globe-canvas" width="300" height="300" style="width:100%; height:100%; max-width:none;"></canvas>
          <canvas id="eduGlobeT2Stream" width="300" height="300" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none;"></canvas>
        </div>
        <div class="cbar" style="background:linear-gradient(90deg, #1e1b4b, #1d4ed8, #38bdf8, #fde047, #f97316, #b91c1c);"></div>
        <div class="cbar-labels"><span>-45°C</span><span>-10°C</span><span>+15°C</span><span>+40°C</span></div>
      </div>
      <div class="globe-card">
        <div class="globe-head">
          <h3 data-i18n="edu_g_precip_jet">🌧️ 降水量 ＆ 250 hPa風</h3>
          <button class="globe-fs-btn" onclick="openGlobeTheater('olr')" title="全画面表示 / Fullscreen">⛶</button>
        </div>
        <div style="position:relative; width:100%; max-width:310px; aspect-ratio:1/1; margin:0 auto;">
          <canvas id="eduGlobePrecip" class="globe-canvas" width="300" height="300" style="width:100%; height:100%; max-width:none;"></canvas>
          <canvas id="eduGlobePrecipStream" width="300" height="300" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none;"></canvas>
        </div>
        <div class="cbar" style="background:linear-gradient(90deg, #0f172a, #1e3a8a, #0ea5e9, #34d399, #facc15, #f97316, #ec4899);"></div>
        <div class="cbar-labels"><span>0</span><span>4</span><span>10</span><span>18</span><span>25+ mm/d</span></div>
      </div>
      <div class="globe-card">
        <div class="globe-head">
          <h3 data-i18n="edu_g_sst_flow">🌊 海面水温 SST [°C] ＆ 海流</h3>
          <button class="globe-fs-btn" onclick="openGlobeTheater('sst')" title="全画面表示 / Fullscreen">⛶</button>
        </div>
        <div style="position:relative; width:100%; max-width:310px; aspect-ratio:1/1; margin:0 auto;">
          <canvas id="eduGlobeSST" class="globe-canvas" width="300" height="300" style="width:100%; height:100%; max-width:none;"></canvas>
          <canvas id="eduGlobeSSTStream" width="300" height="300" style="position:absolute; left:0; top:0; width:100%; height:100%; pointer-events:none; background:transparent; border:none;"></canvas>
        </div>
        <div class="cbar" style="background:linear-gradient(90deg, #172554, #1d4ed8, #06b6d4, #22c55e, #facc15, #f97316, #b91c1c);"></div>
        <div class="cbar-labels"><span>-2°C</span><span>+6°C</span><span>+15°C</span><span>+24°C</span><span>+32°C</span></div>
      </div>
    </div>
  </div>

  <div class="edu-charts-2">
    <div class="card">
      <h2 style="margin:0 0 6px;" data-i18n="edu_chart_t2_title">🌡️ 気温の推移（全球平均 vs 選択地点）[°C]</h2>
      <canvas id="eduTempChart" width="820" height="225" style="width:100%; height:215px;"></canvas>
    </div>
    <div class="card">
      <h2 style="margin:0 0 6px;" data-i18n="edu_chart_pr_title">🌧️ 降水量の推移（全球平均 vs 選択地点）[mm d⁻¹]</h2>
      <canvas id="eduPrecipChart" width="820" height="225" style="width:100%; height:215px;"></canvas>
    </div>
  </div>

  <details class="card" id="edu-teacher-guide" style="margin-top:12px;" ontoggle="if(this.open) ensureAndRenderEduGlossary();">
    <summary style="cursor:pointer; font-weight:700; font-size:13.5px; color:#e2e8f0; list-style:none; display:flex; align-items:center; justify-content:space-between; gap:8px;">
      <span data-i18n="edu_guide_title">📖 先生・大人向け解説：地球科学キーワード辞典（現実の描像 vs このモデルでの表現）</span>
      <span style="font-size:11.5px; color:var(--muted); font-weight:500;" data-i18n="edu_guide_toggle">クリックして開く / 閉じる ▾</span>
    </summary>
    <div style="margin-top:10px; display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:8px; font-size:11.8px; line-height:1.55; color:#cbd5e1;">
      <div style="background:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.26); border-radius:8px; padding:8px 10px;"><b style="color:#6ee7b7;" data-i18n="edu_gsum_real_h">✅ 物理・生態の法則から計算（本物）</b><div data-i18n="edu_gsum_real_b" style="margin-top:3px;">大気大循環・雲と雨・16バンド放射・3次元海流と海氷・地図なしの植生自律生成・陸海のCO₂吸収と森林火災・雷・自然エアロゾル。</div></div>
      <div style="background:rgba(245,158,11,0.08); border:1px solid rgba(245,158,11,0.26); border-radius:8px; padding:8px 10px;"><b style="color:#fcd34d;" data-i18n="edu_gsum_approx_h">🟡 境界データ・近似（作り物の部分）</b><div data-i18n="edu_gsum_approx_b" style="margin-top:3px;">水平約500 km格子（G4）・雲と放射の自己蒸留AI高速化（OSSP）・大陸地形・観測CO₂・CMIP7火山と人為エアロゾル排出・赤い噴火マーカー演出。</div></div>
      <div style="background:rgba(244,63,94,0.08); border:1px solid rgba(244,63,94,0.26); border-radius:8px; padding:8px 10px;"><b style="color:#fda4af;" data-i18n="edu_gsum_excl_h">❌ 入っていない過程</b><div data-i18n="edu_gsum_excl_b" style="margin-top:3px;">氷床の流動と海面上昇・メタン/N₂Oの将来変化や永久凍土・オゾンホール等の気相大気化学・人間社会の自動政策応答・台風や線状降水帯の直接解像。</div></div>
    </div>
    <div style="margin-top:12px; display:flex; flex-wrap:wrap; align-items:center; gap:6px; justify-content:space-between;">
      <div id="edu-gloss-cats" style="display:flex; flex-wrap:wrap; gap:5px;"></div>
      <input type="text" id="edu-gloss-search" oninput="renderEduGlossary()" placeholder="🔍 キーワード検索（例: 黒潮, 台風, 植物, ロスビー波）" style="min-width:240px; max-width:340px; flex:1; font-size:12px; padding:5px 10px; border-radius:7px; border:1px solid var(--border); background:var(--panel-2); color:#e2e8f0;" />
    </div>
    <div id="edu-gloss-count" style="margin-top:6px; font-size:11px; color:var(--muted);"></div>
    <div id="edu-gloss-grid" style="margin-top:8px; display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:9px;"></div>
  </details>
</section>

<!-- START / RESTART CONFIGURATION MODAL -->
<div class="modal-backdrop" id="restart-modal" onclick="if(event.target===this) closeRestartModal();">
  <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="rst-modal-title">
    <div class="modal-head">
      <h2 id="rst-modal-title" data-i18n="rst_modal_title">🔄 開始・リスタート設定</h2>
      <button onclick="closeRestartModal()" style="padding:4px 10px; font-size:12px;">✕</button>
    </div>

    <div class="rst-section">
      <div class="rst-section-title" data-i18n="rst_sec_mode">1. 開始モード</div>
      <div class="rst-radio-grid">
        <label class="rst-radio-card active" id="rst-card-auto" onclick="onRestartModeChange('auto')">
          <div class="r-head"><input type="radio" name="rst-mode" value="auto" checked /> <span data-i18n="rst_mode_auto">自動再開 / 初期値</span></div>
          <div class="r-desc" data-i18n="rst_mode_auto_desc">出力先にチェックポイントがあれば続きから、なければ初期値から開始</div>
        </label>
        <label class="rst-radio-card" id="rst-card-fresh" onclick="onRestartModeChange('fresh')">
          <div class="r-head"><input type="radio" name="rst-mode" value="fresh" /> <span data-i18n="rst_mode_fresh">初期値から新規開始</span></div>
          <div class="r-desc" data-i18n="rst_mode_fresh_desc">既存チェックポイントを無視し、初期条件から開始 (--no-resume)</div>
        </label>
        <label class="rst-radio-card" id="rst-card-from_run" onclick="onRestartModeChange('from_run')">
          <div class="r-head"><input type="radio" name="rst-mode" value="from_run" /> <span data-i18n="rst_mode_from_run">既存実験から引き継ぎ</span></div>
          <div class="r-desc" data-i18n="rst_mode_from_run_desc">任意の実験の最終年または任意の年から開始（異解像度も自動補間）</div>
        </label>
      </div>

      <div class="rst-subbox" id="rst-from-run-box" style="display:none;">
        <div class="rst-row">
          <div>
            <label style="font-size:11.5px; color:var(--muted); display:block; margin-bottom:4px;" data-i18n="rst_lbl_src_dir">引き継ぎ元の実験ディレクトリ</label>
            <select id="rst-src-dir" onchange="onRestartSrcDirChange(this.value)"></select>
          </div>
          <div>
            <label style="font-size:11.5px; color:var(--muted); display:block; margin-bottom:4px;" data-i18n="rst_lbl_ckpt">チェックポイント（最新 / 任意の年）</label>
            <select id="rst-ckpt-select" onchange="updateRestartPreview()"></select>
          </div>
        </div>
        <div class="rst-row" style="margin-bottom:6px;">
          <div>
            <label style="font-size:11.5px; color:var(--muted); display:block; margin-bottom:4px;" data-i18n="rst_lbl_scope">引き継ぎ範囲</label>
            <select id="rst-scope" onchange="onRestartScopeChange(this.value)">
              <option value="full" data-i18n="rst_scope_full">全コンポーネント（大気・CRM・海洋・海氷・陸面）</option>
              <option value="ocean_only" data-i18n="rst_scope_ocean">海洋のみ（3D OGCM・BGC・海氷のみ / 大気・陸面は初期値）</option>
            </select>
          </div>
          <div style="display:flex; flex-direction:column; justify-content:center; gap:6px; padding-top:14px;">
            <label class="switch" style="font-size:12px;"><input type="checkbox" id="rst-reset-clock" onchange="updateRestartPreview()" /> <span data-i18n="rst_lbl_reset_clock">時刻を Year 1 (start_date) にリセット</span></label>
            <label class="switch" style="font-size:12px;"><input type="checkbox" id="rst-reset-ossp" onchange="updateRestartPreview()" /> <span data-i18n="rst_lbl_reset_ossp">OSSP 蒸留ウェイトをリセット (--reset-ossp)</span></label>
          </div>
        </div>
        <div class="rst-hint" data-i18n="rst_remap_hint">💡 Universal Grid Remap 対応: glevel・nz・z_top・CRM数・海洋解像度が元実験と異なっていても、自動的に球面・鉛直補間して接続します。</div>
      </div>
    </div>

    <div class="rst-section">
      <div class="rst-section-title" data-i18n="rst_sec_dir">2. 出力ディレクトリの扱い</div>
      <div class="rst-radio-grid">
        <label class="rst-radio-card active" id="rst-dir-current" onclick="onRestartDirPolicyChange('current')">
          <div class="r-head"><input type="radio" name="rst-dir-policy" value="current" checked /> <span data-i18n="rst_dir_current">現在の設定先を使う</span></div>
          <div class="r-desc" data-i18n="rst_dir_current_desc">output.out_dir にそのまま出力（継続／上書き）</div>
        </label>
        <label class="rst-radio-card" id="rst-dir-new_auto" onclick="onRestartDirPolicyChange('new_auto')">
          <div class="r-head"><input type="radio" name="rst-dir-policy" value="new_auto" /> <span data-i18n="rst_dir_new_auto">新規ディレクトリを自動作成</span></div>
          <div class="r-desc" data-i18n="rst_dir_new_auto_desc">タイムスタンプ付きの別ディレクトリを自動生成して分離</div>
        </label>
        <label class="rst-radio-card" id="rst-dir-new_custom" onclick="onRestartDirPolicyChange('new_custom')">
          <div class="r-head"><input type="radio" name="rst-dir-policy" value="new_custom" /> <span data-i18n="rst_dir_new_custom">新しいディレクトリ名を指定</span></div>
          <div class="r-desc" data-i18n="rst_dir_new_custom_desc">任意の実験名または絶対パスを新規作成して分離</div>
        </label>
      </div>
      <div id="rst-custom-dir-wrap" style="display:none; margin-top:8px;">
        <input type="text" id="rst-custom-dir" placeholder="例: exp_pinatubo_branch または /Users/.../my_run" oninput="updateRestartPreview()" />
      </div>
    </div>

    <div class="rst-section" style="margin-bottom:0;">
      <div class="rst-section-title" data-i18n="rst_sec_preview">3. 実行プレビュー</div>
      <div class="rst-preview" id="rst-preview-box">-</div>
    </div>

    <div class="modal-foot">
      <button onclick="closeRestartModal()" data-i18n="rst_btn_cancel">キャンセル</button>
      <button class="success" onclick="applyRestartModal()" data-i18n="rst_btn_apply">設定を反映</button>
      <button class="primary" onclick="applyRestartModal(); launchFromStudio();" data-i18n="btn_launch">▶ この設定で実行＆監視</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let STATE = { defaults: {}, config: {}, section_meta: {}, toml_path: "", param_count: 0, default_lang: "auto" };
function normalizeExplicitLang(val) {
  const v = String(val || "").trim().toLowerCase();
  if (v === "en" || v.startsWith("en-") || v.startsWith("en_")) return "en";
  if (v === "ja" || v === "jp" || v.startsWith("ja-") || v.startsWith("ja_")) return "ja";
  return "";
}
function detectBrowserLang() {
  const cands = (typeof navigator !== "undefined" && Array.isArray(navigator.languages) && navigator.languages.length)
    ? navigator.languages
    : [typeof navigator !== "undefined" ? (navigator.language || "") : ""];
  for (const raw of cands) {
    const tag = String(raw || "").trim().toLowerCase();
    if (!tag) continue;
    return tag.startsWith("ja") ? "ja" : "en";
  }
  return "en";
}
function resolveInitialLang(serverDefaultLang) {
  try {
    const qsLang = normalizeExplicitLang(new URLSearchParams(window.location.search).get("lang"));
    if (qsLang) return qsLang;
  } catch (e) { /* ignore */ }
  const srvLang = normalizeExplicitLang(serverDefaultLang);
  if (srvLang) return srvLang;
  return detectBrowserLang();
}
let LANG = resolveInitialLang("");
let CURRENT_DOC_BASE = "formulation";
let ACTIVE_REG_SEC = "constants";
const TAB1_OWNED_FORCING_KEYS = [
  "ocean_mode", "amip_sst_path", "amip_sst_offset_k", "ogcm_forcing_path", "ogcm_sss_restore_days",
  "enable_superparam", "crm_sfc_tiles",
  "ocean_glevel", "ocean_grid_mode", "ocean_stride", "ocean_bgc_stride",
  "enable_maml_subgrid_topo", "enable_maml_wetlands_lakes",
  "enable_ocean_bgc", "enable_ocean_o2_omz", "enable_land_carbon",
  "enable_land_nitrogen", "enable_bgc_fe_lnox_coupling",
];
const BGC_DETAIL_KEYS = [
  "enable_ocean_bgc", "enable_ocean_o2_omz", "enable_land_carbon",
  "enable_land_nitrogen", "enable_bgc_fe_lnox_coupling",
];
const TAB123_SECTIONS = new Set(["grid", "forcing", "icesheet", "output"]);
let MON = {
  raster: null, rawT2: null, rawOLR: null, rawLAI: null, rawHCanopy: null, rawSoilWet: null, rawSurf: null, rawCoast: null,
  rawLight: null, rawSprite: null, rawNationId: null, rawBorder: null, rawUrban: null, rawPopDens: null, hesm: null,
  esmField: "lai", esmLabel: "LAI [m² m⁻²]", esmMissing: false,
  outDir: "", lastMtime: 0, lastQuerySig: "",
  frameQueue: [], paceMs: 760, lastArrivalTs: 0, lastSwapTs: 0
};
let GLOBE_VIEW = {
  lat0: 18.0, lon0: 140.0, dragging: false, lastX: 0, lastY: 0,
  geoCacheLat: null, geoCache: null,
  rotMode: "day", spinSpeed: 0,
  subsolarLon: null, displaySubsolarLon: null, subsolarRateDegPerSec: 0.0, lastSubsolarTs: 0
};
let GRID_VIEW = { lon0: 138.0, lat0: 24.0, dragging: false, lastX: 0, lastY: 0, cache: {}, inflight: {} };

const I18N = {
  ja: {
    page_title: "AOBA Studio — 設定・実行・監視・リアルタイム地球可視化",
    brand_sub: '設定 (TOML <span id="param-total">329</span>項目) → 実行 → 監視 → リアルタイム 6地球可視化',
    mod_prefix: "変更:",
    run_idle: "待機中",
    btn_reset: "初期値に戻す",
    btn_save: "TOML保存",
    btn_launch: "▶ この設定で実行＆監視",
    tab_grid: "1. モデル構成・格子・陸面共有",
    tab_forcing: "2. 境界条件・外力・氷床",
    tab_output: "3. 出力ファイル・間隔",
    tab_registry: '4. 全パラメタ (<span id="tab-param-total">250</span>)',
    tab_monitor: "5. 監視＆7地球プレビュー 🌍",
    tab_toml: "6. TOML・CLI",
    tab_docs: "7. ドキュメント 📖",
    g_canvas_title: "全球正20面体 SCVT 格子 & 埋め込み CRM スケール図",
    g_canvas_sub: "Glevel に応じた全球 Voronoi セル分割と、埋め込まれる周期 CRM 領域・MAML 陸面タイル共有・鉛直ストレッチ層をリアルタイム描画します。",
    kpi_ncell: "全球セル数 N<sub>cell</sub>",
    kpi_dx: "ホスト平均格子幅 Δx",
    kpi_crmw: "CRM ドメイン幅",
    kpi_subcols: "全球総サブカラム数",
    kpi_pts: "総3D格子点 (×nz)",
    g_ctrl_title: "実行モード・水平解像度 (SCVT) & CRM–陸面共有設定",
    tpl_scope_badge: "🧪 全体実験テンプレート (格子＋境界外力＋出力を一括読込)",
    pre_flagship: "AG6 OG7 OSSP (標準 Full-ESM)",
    pre_spinup: "AG4 OG7 (スピンアップ)",
    pre_tpl_agcm: "☁️ AGCM 大気単体 (AMIP)",
    pre_tpl_ogcm: "🌊 OGCM 海洋単体 (OMIP)",
    exec_mode_title: "モデル結合・単体モード (<code>ocean_mode</code>)",
    btn_goto_boundary: "2. 境界条件タブで詳細設定 →",
    m_coupled_t: "🌍 大気海洋結合 Coupled",
    m_coupled_s: "大気・CRM・3D OGCM 双方向結合",
    m_agcm_t: "☁️ AGCM 大気単体",
    m_agcm_s: "規定 SST・海氷 (AMIP 境界)",
    m_ogcm_t: "🌊 OGCM 海洋単体",
    m_ogcm_s: "規定大気外力で海洋・海氷・BGCのみ",
    grid_scope_badge: "解像度・構成プリセット (外力・シナリオは維持)",
    pre_res_ag6_og7: "AG6 OG7 OSSP (標準)",
    pre_res_ag5_og5: "AG5 OG5 OSSP (中解像度)",
    pre_res_ag4_og7: "AG4 OG7 (海洋スピンアップ)",
    pre_res_gcrm: "GCRM (SP OFF・陽的雲解像)",
    pre_res_edu: "教育用・軽量 (AG4 OG4)",
    bgc_scope_badge: "物質循環 BGC (海洋BGC + 陸域C/N + Fe/LNOx)",
    btn_bgc_on: "BGC ON",
    btn_bgc_off: "BGC OFF",
    bgc_detail_summary: "▶ 個別 BGC スイッチを展開・編集",
    pre_grid_ag6: "AG6z64 + OG7z64 (標準90km)",
    pre_grid_ag4: "AG4z64 + OG7z64 (軽量)",
    pre_gcrm: "⚡ GCRM (SP OFF・陽的雲解像)",
    glevel_desc: "(大気 正20面体再帰分割レベル: 0〜15)",
    ocean_glevel_desc: "(海洋 OGCM 分割レベル: 0=大気と同等, 1〜15=独立設定)",
    bc_card_title: "結合モード ＆ 大気／海洋 下部・上部境界条件",
    bc_sync_badge: "タブ1と双方向同期",
    forcing_scope_badge: "シナリオ設定のみ変更 (格子・結合モードは維持)",
    scen_grp_conc: "濃度駆動 CMIP7",
    scen_picontrol: "piControl (1850)",
    scen_historical: "historical",
    scen_4xco2: "abrupt-4×CO₂",
    scen_1pctco2: "1pctCO₂",
    scen_grp_paleo: "古気候・惑星",
    scen_gs6ka: "6 ka 緑のサハラ",
    scen_lgm: "21 ka 最終氷期 (LGM)",
    scen_pangaea: "250 Ma パンゲア",
    scen_snowball: "全球凍結 (Snowball)",
    scen_aqua: "水惑星 (Aquaplanet)",
    scen_trappist: "TRAPPIST-1e",
    scen_grp_emis: "排出量駆動 (BGC ON時のみ)",
    f_title: "惑星・軌道・大気境界外力 (Forcing)",
    co2_card_title: "大気 CO₂ 強制シナリオ ＆ 外部データ更新",
    btn_noaa: "🌐 NOAA最新取得",
    btn_resync: "🔄 全ソース再同期",
    btn_cmip6_o3: "🌐 CMIP6 O₃取得",
    btn_cmip7_o3: "🌐 CMIP7 O₃取得",
    ice_title: "平衡/加速 SIA 氷床モデル設定 (Dynamic Ice Sheet)",
    ice_chart_title: "氷床加速係数 & EMA 減衰曲線",
    out_title: "出力ファイル種類・時間平均 / 瞬時値・変数群",
    out_tree_title: "出力ディレクトリ構成 & 推定データ容量",
    est_mean: "時間平均 Zarr / 年",
    est_snap: "瞬時値 Zarr / 年",
    est_rst: "リスタート / 回",
    est_tot: "合計 (全期間)",
    out_struct_lbl: "生成されるディレクトリ構造",
    lbl_filter_mod: "変更された項目のみ表示",
    reg_sync_sub: "保存された TOML から起動時に各モジュール定数・GPU カーネル定数へ自動同期されます。",
    mon_ctrl_title: "リアルタイム監視 ＆ 表示ソース",
    mon_ctrl_sub: "GPU 上で稼働中の計算（既存の外部ジョブやこの画面から起動した実験）を邪魔せず、CPU バックグラウンド処理でリアルタイムプレビューを生成します。",
    btn_load_flagship: "標準 Full-ESM 読込",
    btn_edu_mode: "🎓 教育モード",
    btn_research_mode: "🔬 研究モードへ戻る",
    edu_emis_title: "🎛️ 未来の CO₂ 排出シナリオを描く (2025–2100)",
    edu_emis_sub: "10年ごとの丸いハンドルを上下にドラッグして、世界の CO₂ 排出量 [Gt CO₂/yr] を自由に選べます。",
    edu_span_fut: "未来のみ",
    edu_span_all: "過去＋未来",
    edu_ssp119: "🌿 脱炭素 (SSP1-1.9)",
    edu_ssp245: "⚖️ 中庸 (SSP2-4.5)",
    edu_ssp585: "🔥 高排出 (SSP5-8.5)",
    edu_emis_hint: "点線: IPCC SSP 参照カーブ / 負値 = 炭素回収 (CDR)",
    edu_ctrl_title: "🌍 地球シミュレータ実行 (教育モード)",
    edu_spec_bar: "固定設定: 大気 G4 / 24層 ・ 海洋 3D OGCM G4 / 12層 ・ 生物化学 (海洋BGC+陸域炭素+植生) ON ・ 雷 ON ・ CMIP7 歴史火山 ON",
    edu_lbl_src: "既存データ:",
    edu_src_auto: "自動（配布同梱 → ローカル）",
    edu_src_bundled: "配布同梱データ (data/education)",
    edu_src_local: "ローカル出力 (aoba_outputs)",
    edu_src_custom: "任意のフォルダを指定",
    edu_btn_future: "▶ 過去アニメ再生 → 未来シナリオを実行",
    edu_btn_skip: "⏭ 再生をスキップしてすぐ未来を実行",
    edu_admin_summary: "🔧 業務用：基準データ準備 (piControl 850–1850 → Historical 1850–今年)",
    edu_admin_resume: "🔄 リスタートから",
    edu_admin_fresh: "🆕 初めから",
    edu_btn_hist: "📜 piControl (850–1850) → Historical (1850–今年) を準備実行",
    edu_kpi_year: "年月日",
    edu_kpi_gt: "全球気温",
    edu_kpi_pt: "選択地点気温",
    edu_guide_title: "📖 先生・大人向け解説：地球科学キーワード辞典（現実の描像 vs このモデルでの表現）",
    edu_guide_toggle: "クリックして開く / 閉じる ▾",
    edu_gsum_real_h: "✅ 物理・生態の法則から計算（本物）",
    edu_gsum_real_b: "大気大循環・雲と雨・16バンド放射・3次元海流と海氷・地図なしの植生自律生成・陸海のCO₂吸収と森林火災・雷・自然エアロゾル。",
    edu_gsum_approx_h: "🟡 境界データ・近似（作り物の部分）",
    edu_gsum_approx_b: "水平約500 km格子（G4）・雲と放射の自己蒸留AI高速化（OSSP）・大陸地形・観測CO₂・CMIP7火山と人為エアロゾル排出・赤い噴火マーカー演出。",
    edu_gsum_excl_h: "❌ 入っていない過程",
    edu_gsum_excl_b: "氷床の流動と海面上昇・メタン/N₂Oの将来変化や永久凍土・オゾンホール等の気相大気化学・人間社会の自動政策応答・台風や線状降水帯の直接解像。",


    edu_globes_title: "🌏 リアルタイム地球儀（ドラッグで回転・クリックで任意地点を選択）",
    edu_btn_tokyo: "📍 東京に戻す",
    edu_g_rgb: "🛰️ ひまわり True-Color RGB",
    edu_g_t2_wind: "🌡️ 地表気温 T₂ [°C] ＆ 850hPa風",
    edu_g_precip_jet: "🌧️ 降水量 ＆ 250 hPa風",
    edu_g_sst_flow: "🌊 海面水温 SST [°C] ＆ 海流",
    edu_chart_t2_title: "🌡️ 気温の推移（全球平均 vs 選択地点）[°C]",
    edu_chart_pr_title: "🌧️ 降水量の推移（全球平均 vs 選択地点）[mm d⁻¹]",
    btn_restart_cfg: "リスタート設定",
    rst_modal_title: "🔄 開始・リスタート設定",
    rst_sec_mode: "1. 開始モード",
    rst_mode_auto: "自動再開 / 初期値",
    rst_mode_auto_desc: "出力先にチェックポイントがあれば続きから、なければ初期値から開始",
    rst_mode_fresh: "初期値から新規開始",
    rst_mode_fresh_desc: "既存チェックポイントを無視し、初期条件から開始 (--no-resume)",
    rst_mode_from_run: "既存実験から引き継ぎ",
    rst_mode_from_run_desc: "任意の実験の最終年または任意の年から開始（異解像度も自動補間）",
    rst_lbl_src_dir: "引き継ぎ元の実験ディレクトリ",
    rst_lbl_ckpt: "チェックポイント（最新 / 任意の年）",
    rst_lbl_scope: "引き継ぎ範囲",
    rst_scope_full: "全コンポーネント（大気・CRM・海洋・海氷・陸面）",
    rst_scope_ocean: "海洋のみ（3D OGCM・BGC・海氷のみ / 大気・陸面は初期値）",
    rst_lbl_reset_clock: "時刻を Year 1 (start_date) にリセット",
    rst_lbl_reset_ossp: "OSSP 蒸留ウェイトをリセット (--reset-ossp)",
    rst_remap_hint: "💡 Universal Grid Remap 対応: glevel・nz・z_top・CRM数・海洋解像度が元実験と異なっていても、自動的に球面・鉛直補間して接続します。",
    rst_sec_dir: "2. 出力ディレクトリの扱い",
    rst_dir_current: "現在の設定先を使う",
    rst_dir_current_desc: "output.out_dir にそのまま出力（継続／上書き）",
    rst_dir_new_auto: "新規ディレクトリを自動作成",
    rst_dir_new_auto_desc: "タイムスタンプ付きの別ディレクトリを自動生成して分離",
    rst_dir_new_custom: "新しいディレクトリ名を指定",
    rst_dir_new_custom_desc: "任意の実験名または絶対パスを新規作成して分離",
    rst_sec_preview: "3. 実行プレビュー",
    rst_btn_cancel: "キャンセル",
    rst_btn_apply: "設定を反映",
    btn_stop: "■ ジョブを停止",
    lbl_watch_dir: "監視対象の出力ディレクトリ",
    lbl_watch_src: "表示ソース",
    opt_auto: "自動 (Live優先 / Zarr)",
    opt_live: "Live Preview (逐次)",
    opt_snap: "Snapshots Zarr (瞬時値)",
    opt_mon: "Monthly Zarr (月平均)",
    lbl_watch_frame: "履歴フレーム選択 (Zarr閲覧時)",
    btn_refresh: "⟳ 今すぐ更新",
    lbl_autopoll: "自動更新",
    mkpi_proc: "稼働プロセス",
    mkpi_time: "表示データ時刻",
    mkpi_src: "データソース",
    mkpi_cpu: "CPU 投影処理時間",
    mkpi_latest: "最新全球 T<sub>s</sub> / OLR / LAI",
    hima_title: "🛰️ ひまわり True-Color RGB エミュレータ",
    hima_sub: "太陽入射角・レイリー散乱・薄明・海洋サングリント・植生・積雪/海氷・LWP/IWP 雲の物理合成地球儀（クリックで全画面表示）。",
    btn_fullscreen: "⛶ 全画面表示",
    hima_solar: "☀️ 太陽入射角（昼夜・薄明）",
    hima_night_ir: "🌙 夜間 GeoColor 赤外雲",
    hima_glint: "✨ 海洋サングリント＆白波",
    hima_tle: "⚡ 雷・スプライト (TLE)",
    hima_sun_off: "太陽経度オフセット",
    hima_sun_off_short: "太陽オフセット",
    hima_sun_wait: "太陽直下点: 計算待機中...（ドラッグ回転は下の6地球儀と同期）",
    theater_hint: "ドラッグで回転 / Esc で終了",
    btn_os_fs: "🖥️ ブラウザ全画面",
    btn_close_esc: "✕ 閉じる (Esc)",
    globes_title: "6地球 リアルタイム正射図法プレビュー (T<sub>2</sub> ・ 赤外雲 OLR ・ 降水 ・ SST ・ 海流 ・ LAI)",
    globes_sub: "ドラッグで任意の緯度経度へ傾け・回転できます。6つの地球儀が同期して自転します（SST・海流は高解像海洋格子を直接描画）。",
    lbl_rot_day: "☀️ 昼半球",
    lbl_rot_still: "静止",
    lbl_grid: "経緯線",
    btn_reset_view: "視点リセット",
    hover_hint: "地球儀の上にマウスを置くと、その地点の緯度経度・T₂・赤外雲 OLR・降水・SST・海流・LAI が表示されます",
    g_t2_title: "地表付近気温 T<sub>2</sub> [°C]",
    g_ir_title: "衛星赤外雲 OLR [W m⁻²]",
    g_olr_title: "降水量 Precip [mm d⁻¹]",
    g_sst_title: "海面水温 SST [°C] & 海氷",
    g_ocn_title: "表層海流速 |u<sub>ocn</sub>|",
    g_lai_title: "葉面積指数 LAI [m² m⁻²]",
    opt_ocn_cur: "🌊 海流",
    opt_ocn_wind: "💨 850hPa風",
    lbl_stream: "🌀流線",
    lbl_wind10: "💨850hPa風",
    lbl_jet250: "✈️250hPa風",
    esm_lai: "LAI (植生)",
    esm_h_canopy: "樹高 H_c [m]",
    esm_f_evg: "常緑率 f_evg",
    esm_f_c4: "C₄草本率 f_c4",
    esm_o3: "全オゾン O₃ [DU]",
    esm_lgt: "発雷頻度 [fl/km²/yr]",
    esm_sprite: "レッドスプライト・ハロー",
    esm_elves: "エルブス ELVES",
    esm_bjet: "ブルージェット",
    esm_gjet: "巨大ジェット",
    esm_aod: "火山・エアロゾル AOD",
    esm_wet: "湿地・湖沼被覆率",
    esm_d18o: "降水 δ¹⁸O [‰]",
    esm_co2: "地表 CO₂ [ppmv]",
    esm_chl: "海洋 Chl [mg/m³]",
    esm_o2: "海洋溶存 O₂ [mmol/m³]",
    esm_wave: "有義波高 H_s [m]",
    obs_bench_title: "🛰️ 現代地球観測ベンチマーク比較 (ERA5 / CERES / GPCP / MODIS / NSIDC)",
    obs_bench_sub: "直近最大365日平均との対照",
    obs_bench_wait: "日次統計 (daily_global.csv) 待機中...",
    ts_title: "全球平均時系列モニター (daily_global.csv)",
    log_title: "実行ログリアルタイム表示 (run.log)",
    shadow_atm_title: "OSSP 教師–学生シャドウ乖離：ホスト大気 (distill_shadow.csv)",
    shadow_land_title: "OSSP 教師–学生シャドウ乖離：陸面タイル (distill_shadow.csv)",
    toml_cmd_title: "設定ファイルを指定した手動実行コマンド",
    btn_copy_cmd: "コマンドをコピー",
    btn_dl_toml: "TOMLダウンロード",
    toml_preview_title: "統合設定 TOML プレビュー",
    lbl_save_path: "保存パス:",
    btn_save_direct: "保存",
    docs_menu_title: "モデルドキュメント",
    doc_formulation: "数理定式化モデル記述書 (全12章)",
    doc_architecture: "アーキテクチャ ＆ 根拠文献",
    doc_configurations: "実験構成例 (Configurations)",
    doc_readme: "概要・クイックスタート (README)",
    doc_formulation_hesm: "HESM 社会経済・AI国家定式化",
    hesm_cfg_title: "🏛️ 内生社会経済・AI国家代表・COP国際交渉 (HESM)",
    btn_hesm_gemma: "🤖 AI Gemma 国家交渉 ON",
    btn_hesm_heur: "⚖️ 高速ルール国家 ON",
    btn_hesm_off: "⏸️ HESM OFF",
    hima_borders: "🗺️ 国境線",
    hima_urban: "🏙️ 都市域・夜間都市光",
    esm_pop_dens: "人口密度 [人/km²]",
    esm_nation_id: "国家ブロック ID",
    esm_omega_tfp: "気候 TFP 乗数 Ω",
    hesm_mon_title: "🏛️ AI 国家代表：国内意思決定 ＆ COP 国際交渉モニター",
    hesm_mon_sub: "発電投資・炭素税・有権者支持率・政権交代・CBAM/SAI国際協調と外交声明をリアルタイム監視します。",
    hesm_left_hdr: "各国政権・支持率・国内政策レバー (交渉力 W_b 順)",
    hesm_right_hdr: "4年周期 COP サミット 2ラウンド交渉・外交声明",
    docs_toc_title: "目次 (クリックで移動)",
  },
  en: {
    page_title: "AOBA Studio — Configure, Run, Monitor & Real-Time Globe Preview",
    brand_sub: 'Config (TOML <span id="param-total">329</span> keys) → Launch → Monitor → Real-Time 6-Globe Preview',
    mod_prefix: "Modified:",
    run_idle: "Idle",
    btn_reset: "Reset Defaults",
    btn_save: "Save TOML",
    btn_launch: "▶ Launch & Monitor",
    tab_grid: "1. Mode, Mesh & Land Sharing",
    tab_forcing: "2. Boundaries, Forcing & Ice",
    tab_output: "3. Output & Cadence",
    tab_registry: '4. All Parameters (<span id="tab-param-total">250</span>)',
    tab_monitor: "5. Monitor & 7 Globes 🌍",
    tab_toml: "6. TOML & CLI",
    tab_docs: "7. Documentation 📖",
    g_canvas_title: "Global Icosahedral SCVT Mesh & Embedded CRM Scale Diagram",
    g_canvas_sub: "Live visualization of recursive icosahedral Voronoi cells, nested periodic CRM domain, MAML land-tile sharing, and vertical levels.",
    kpi_ncell: "Global Cells N<sub>cell</sub>",
    kpi_dx: "Host Cell Width Δx",
    kpi_crmw: "CRM Domain Width",
    kpi_subcols: "Total Subcolumns",
    kpi_pts: "Total 3D Points (×nz)",
    g_ctrl_title: "Execution Mode, Horizontal Resolution (SCVT) & CRM–Land Sharing",
    tpl_scope_badge: "🧪 Full Experiment Templates (Sets Grid + Forcing + Output)",
    pre_flagship: "AG6 OG7 OSSP (Default ESM)",
    pre_spinup: "AG4 OG7 (Spin-up)",
    pre_tpl_agcm: "☁️ AGCM Standalone (AMIP)",
    pre_tpl_ogcm: "🌊 OGCM Standalone (OMIP)",
    exec_mode_title: "Coupling / Standalone Execution Mode (<code>ocean_mode</code>)",
    btn_goto_boundary: "Configure Boundaries in Tab 2 →",
    m_coupled_t: "🌍 Coupled ESM",
    m_coupled_s: "Two-way Atmos + CRM + 3D OGCM",
    m_agcm_t: "☁️ AGCM Standalone",
    m_agcm_s: "Prescribed SST & Sea Ice (AMIP)",
    m_ogcm_t: "🌊 OGCM Standalone",
    m_ogcm_s: "Ocean, Ice & BGC under Air Forcing",
    grid_scope_badge: "Resolution & Model Config (Keeps Scenario)",
    pre_res_ag6_og7: "AG6 OG7 OSSP (Standard)",
    pre_res_ag5_og5: "AG5 OG5 OSSP (Medium)",
    pre_res_ag4_og7: "AG4 OG7 (Ocean Spin-up)",
    pre_res_gcrm: "GCRM (SP OFF · Explicit)",
    pre_res_edu: "Educational (AG4 OG4)",
    bgc_scope_badge: "Biogeochemistry BGC (Ocean BGC + Land C/N + Fe/LNOx)",
    btn_bgc_on: "BGC ON",
    btn_bgc_off: "BGC OFF",
    bgc_detail_summary: "▶ Expand individual BGC switches",
    pre_grid_ag6: "AG6z64 + OG7z64 (Standard 90km)",
    pre_grid_ag4: "AG4z64 + OG7z64 (Fast)",
    pre_gcrm: "⚡ GCRM (SP OFF · Explicit)",
    glevel_desc: "(Atmosphere icosahedral recursion level: 0–15)",
    ocean_glevel_desc: "(Ocean OGCM recursion level: 0=match atmos, 1–15=independent)",
    bc_card_title: "Coupling Mode & Surface Boundary Conditions",
    bc_sync_badge: "Synced with Tab 1",
    forcing_scope_badge: "Scenario & Planet Only (Keeps Mesh & Mode)",
    scen_grp_conc: "Concentration-Driven CMIP7",
    scen_picontrol: "piControl (1850)",
    scen_historical: "historical",
    scen_4xco2: "abrupt-4×CO₂",
    scen_1pctco2: "1pctCO₂",
    scen_grp_paleo: "Paleoclimate & Planetary",
    scen_gs6ka: "6 ka Green Sahara",
    scen_lgm: "21 ka LGM",
    scen_pangaea: "250 Ma Pangaea",
    scen_snowball: "Snowball Earth",
    scen_aqua: "Aquaplanet",
    scen_trappist: "TRAPPIST-1e",
    scen_grp_emis: "Emissions-Driven (BGC ON Only)",
    f_title: "Planetary, Orbital & Atmospheric Forcing",
    co2_card_title: "Atmospheric CO₂ Forcing Scenarios & External Data",
    btn_noaa: "🌐 Fetch Latest NOAA",
    btn_resync: "🔄 Sync All Sources",
    btn_cmip6_o3: "🌐 Fetch CMIP6 O₃",
    btn_cmip7_o3: "🌐 Fetch CMIP7 O₃",
    ice_title: "Equilibrium / Accelerated SIA Ice Sheet (Dynamic Ice Sheet)",
    ice_chart_title: "Ice-Sheet Acceleration & EMA Weight Curve",
    out_title: "Output File Types, Averaging vs Instantaneous & Variable Groups",
    out_tree_title: "Output Directory Layout & Estimated Disk Usage",
    est_mean: "Time-Mean Zarr / yr",
    est_snap: "Snapshots Zarr / yr",
    est_rst: "Restart / checkpoint",
    est_tot: "Total Footprint",
    out_struct_lbl: "Generated Directory Structure",
    lbl_filter_mod: "Show modified keys only",
    reg_sync_sub: "Saved TOML values synchronize automatically to module constants and GPU kernel parameters at startup.",
    mon_ctrl_title: "Live Monitor & Data Source",
    mon_ctrl_sub: "Monitors active or completed runs without disturbing GPU compute, regridding live globe previews strictly on CPU.",
    btn_load_flagship: "Load Default Full-ESM",
    btn_edu_mode: "🎓 Education Mode",
    btn_research_mode: "🔬 Research Mode",
    edu_emis_title: "🎛️ Design Future CO₂ Emissions (2025–2100)",
    edu_emis_sub: "Drag the decadal handles up or down to choose global CO₂ emissions [Gt CO₂/yr].",
    edu_span_fut: "Future Only",
    edu_span_all: "Past + Future",
    edu_ssp119: "🌿 Net-Zero (SSP1-1.9)",
    edu_ssp245: "⚖️ Middle Road (SSP2-4.5)",
    edu_ssp585: "🔥 High Emissions (SSP5-8.5)",
    edu_emis_hint: "Dashed: IPCC SSP guides / Negative = Carbon Removal (CDR)",
    edu_ctrl_title: "🌍 Interactive Earth Simulator (Education)",
    edu_spec_bar: "Fixed preset: Atmos G4 / 24L · Ocean 3D OGCM G4 / 12L · Full BGC ON · Lightning ON · CMIP7 Volcanoes ON",
    edu_lbl_src: "Historical Source:",
    edu_src_auto: "Auto (Bundled → Local)",
    edu_src_bundled: "Bundled Official (data/education)",
    edu_src_local: "Local Output (aoba_outputs)",
    edu_src_custom: "Custom Local Folder",
    edu_btn_future: "▶ Replay Historical → Run Future Scenario",
    edu_btn_skip: "⏭ Skip Replay & Start Future Now",
    edu_admin_summary: "🔧 Maintainer Prep: piControl (850–1850) → Historical (1850–Present)",
    edu_admin_resume: "🔄 From Restart",
    edu_admin_fresh: "🆕 From Scratch",
    edu_btn_hist: "📜 Run Prep: piControl (850–1850) → Historical (1850–Present)",
    edu_kpi_year: "Sim Date",
    edu_kpi_gt: "Global T₂",
    edu_kpi_pt: "Pinned Point T₂",
    edu_guide_title: "📖 Guide for Teachers & Adults: Earth Science Keyword Dictionary (Real World vs. This Model)",
    edu_guide_toggle: "Click to expand / collapse ▾",
    edu_gsum_real_h: "✅ Computed from Physics & Ecology (Real)",
    edu_gsum_real_b: "3D winds, clouds & rain, 16-band radiation, 3D ocean currents & sea ice, map-free vegetation, land/ocean CO₂ exchange, wildfires, lightning & natural aerosols.",
    edu_gsum_approx_h: "🟡 Boundary Data & Approximations",
    edu_gsum_approx_b: "~500 km horizontal grid (G4), online self-distilling AI acceleration (OSSP), topography, historical CO₂, CMIP7 volcanoes & anthropogenic aerosol emissions, red volcano markers.",
    edu_gsum_excl_h: "❌ Excluded Processes",
    edu_gsum_excl_b: "Ice-sheet flow & sea-level rise, CH₄/N₂O changes & permafrost, gas-phase atmospheric chemistry, automatic human policy, and directly resolved typhoons / flash-flood bands.",


    edu_globes_title: "🌏 Live Earth Globes (Drag to rotate · Click anywhere to pin location)",
    edu_btn_tokyo: "📍 Reset to Tokyo",
    edu_g_rgb: "🛰️ Himawari True-Color RGB",
    edu_g_t2_wind: "🌡️ Surface Temp T₂ & 850 hPa Wind",
    edu_g_precip_jet: "🌧️ Precip & 250 hPa Wind",
    edu_g_sst_flow: "🌊 Sea Surface Temp & Currents",
    edu_chart_t2_title: "🌡️ Temperature History (Global Mean vs Pinned Point) [°C]",
    edu_chart_pr_title: "🌧️ Precipitation History (Global Mean vs Pinned Point) [mm d⁻¹]",
    btn_restart_cfg: "Restart",
    rst_modal_title: "🔄 Start & Restart Options",
    rst_sec_mode: "1. Start Mode",
    rst_mode_auto: "Auto Resume / Fresh",
    rst_mode_auto_desc: "Resume if a checkpoint exists in output dir, otherwise start from initial conditions",
    rst_mode_fresh: "Fresh Initial Start",
    rst_mode_fresh_desc: "Ignore existing checkpoints and start cleanly from scratch (--no-resume)",
    rst_mode_from_run: "Branch from Existing Run",
    rst_mode_from_run_desc: "Start from the end or any specific year of another run (cross-resolution auto-remapped)",
    rst_lbl_src_dir: "Source Experiment Directory",
    rst_lbl_ckpt: "Checkpoint (Latest / Specific Year)",
    rst_lbl_scope: "Components to Restore",
    rst_scope_full: "Full Coupled State (Atmosphere, CRM, Ocean, Sea Ice, Land)",
    rst_scope_ocean: "Ocean Only (3D OGCM, BGC, Sea Ice; fresh Atmosphere & Land)",
    rst_lbl_reset_clock: "Reset simulation clock to Year 1 (start_date)",
    rst_lbl_reset_ossp: "Reset OSSP student weights (--reset-ossp)",
    rst_remap_hint: "💡 Universal Grid Remap: Different glevel, nz, z_top, CRM count, or ocean resolution is automatically remapped across spherical and vertical grids.",
    rst_sec_dir: "2. Output Directory",
    rst_dir_current: "Use Current Output Dir",
    rst_dir_current_desc: "Write directly into output.out_dir (continue / overwrite)",
    rst_dir_new_auto: "Create New Auto Dir",
    rst_dir_new_auto_desc: "Auto-create a separate timestamped branch directory",
    rst_dir_new_custom: "Specify New Dir Name",
    rst_dir_new_custom_desc: "Create a separate directory using a custom name or path",
    rst_sec_preview: "3. Launch Preview",
    rst_btn_cancel: "Cancel",
    rst_btn_apply: "Apply Settings",
    btn_stop: "■ Stop GUI Run",
    lbl_watch_dir: "Target Output Directory",
    lbl_watch_src: "Data Source",
    opt_auto: "Auto (Live / Zarr)",
    opt_live: "Live Preview (Streaming)",
    opt_snap: "Snapshots Zarr (Inst.)",
    opt_mon: "Monthly Zarr (Mean)",
    lbl_watch_frame: "History Frame (Zarr)",
    btn_refresh: "⟳ Refresh Now",
    lbl_autopoll: "Auto",
    mkpi_proc: "Active Process",
    mkpi_time: "Simulated Time",
    mkpi_src: "Active Source",
    mkpi_cpu: "CPU Regrid Time",
    mkpi_latest: "Global Mean T<sub>s</sub> / OLR / LAI",
    hima_title: "🛰️ Himawari True-Color RGB Emulator",
    hima_sub: "Physical RGB globe combining solar incidence, Rayleigh scattering, twilight, ocean sunglint, EEO vegetation, snow/sea ice, and LWP/IWP clouds (click for fullscreen).",
    btn_fullscreen: "⛶ Fullscreen",
    hima_solar: "☀️ Solar Incidence (Day/Night & Twilight)",
    hima_night_ir: "🌙 Night GeoColor IR Clouds",
    hima_glint: "✨ Ocean Sunglint & Whitecaps",
    hima_tle: "⚡ Lightning & Sprites (TLE)",
    hima_sun_off: "Solar Lon Offset",
    hima_sun_off_short: "Sun Offset",
    hima_sun_wait: "Subsolar point: waiting for data... (drag syncs with the 6 globes below)",
    theater_hint: "Drag to rotate / Esc to exit",
    btn_os_fs: "🖥️ Browser Fullscreen",
    btn_close_esc: "✕ Close (Esc)",
    globes_title: "Live 6-Globe Preview (T<sub>2</sub> · IR Clouds · Precip · SST · Ocean Currents · LAI)",
    globes_sub: "Drag any globe to tilt or spin synchronously; SST & currents render directly on the fine OGCM mesh.",
    lbl_rot_day: "☀️ Day-Side",
    lbl_rot_still: "Still",
    lbl_grid: "Graticule",
    btn_reset_view: "Reset View",
    hover_hint: "Hover over any globe to inspect latitude, longitude, surface type, T₂, OLR, Precip, SST, Currents, and LAI",
    g_t2_title: "Surface Air Temperature T<sub>2</sub> [°C]",
    g_ir_title: "Satellite IR Clouds OLR [W m⁻²]",
    g_olr_title: "Precipitation [mm d⁻¹]",
    g_sst_title: "Sea Surface Temp SST [°C] & Ice",
    g_ocn_title: "Ocean Current |u<sub>ocn</sub>|",
    g_lai_title: "Leaf Area Index LAI [m² m⁻²]",
    opt_ocn_cur: "🌊 Currents",
    opt_ocn_wind: "💨 850 hPa Wind",
    lbl_stream: "🌀Lines",
    lbl_wind10: "💨850 hPa Wind",
    lbl_jet250: "✈️250hPa Jet",
    esm_lai: "LAI (Vegetation)",
    esm_h_canopy: "Canopy Height H_c [m]",
    esm_f_evg: "Evergreen Frac f_evg",
    esm_f_c4: "C₄ Grass Frac f_c4",
    esm_o3: "Total Ozone O₃ [DU]",
    esm_lgt: "Lightning [fl/km²/yr]",
    esm_sprite: "Red Sprites & Halos",
    esm_elves: "ELVES (EMP Rings)",
    esm_bjet: "Blue Jets",
    esm_gjet: "Gigantic Jets",
    esm_aod: "Volcanic / Aero AOD",
    esm_wet: "Wetland / Lake Frac",
    esm_d18o: "Precip δ¹⁸O [‰]",
    esm_co2: "Surface CO₂ [ppmv]",
    esm_chl: "Ocean Chl [mg/m³]",
    esm_o2: "Ocean O₂ [mmol/m³]",
    esm_wave: "Wave Height H_s [m]",
    obs_bench_title: "🛰️ Present-Day Earth Observational Benchmark (ERA5 / CERES / GPCP / MODIS / NSIDC)",
    obs_bench_sub: "Compared against trailing mean (up to 365 days)",
    obs_bench_wait: "Waiting for daily_global.csv...",
    ts_title: "Global-Mean Time Series (daily_global.csv)",
    log_title: "Live Run Log (run.log)",
    shadow_atm_title: "OSSP Teacher–Student Shadow Divergence: Host Atmosphere",
    shadow_land_title: "OSSP Teacher–Student Shadow Divergence: Land Surface Tiles",
    toml_cmd_title: "CLI Execution Command with Unified TOML",
    btn_copy_cmd: "Copy Command",
    btn_dl_toml: "Download TOML",
    toml_preview_title: "Unified Configuration TOML Preview",
    lbl_save_path: "Save Path:",
    btn_save_direct: "Save",
    docs_menu_title: "Model Documentation",
    doc_formulation: "Mathematical Formulation (12 Chapters)",
    doc_architecture: "Architecture & Literature Traceability",
    doc_configurations: "Experiment Configurations",
    doc_readme: "Overview & Quick Start (README)",
    doc_formulation_hesm: "HESM Socioeconomics & AI Governance",
    hesm_cfg_title: "🏛️ Endogenous Socioeconomics & AI-Nation COP Governance (HESM)",
    btn_hesm_gemma: "🤖 AI Gemma Nations ON",
    btn_hesm_heur: "⚖️ Fast Rule Nations ON",
    btn_hesm_off: "⏸️ HESM OFF",
    hima_borders: "🗺️ Borders",
    hima_urban: "🏙️ Urban & City Lights",
    esm_pop_dens: "Pop Density [/km²]",
    esm_nation_id: "Nation Block ID",
    esm_omega_tfp: "Climate TFP Mult Ω",
    hesm_mon_title: "🏛️ AI-Nation Governance: Domestic Policy & COP Negotiation Monitor",
    hesm_mon_sub: "Live tracker for energy investment mix, carbon tax, voter approval, turnovers, CBAM/SAI treaties, and diplomatic statements.",
    hesm_left_hdr: "National Regimes, Approval & Domestic Levers (Ranked by Power W_b)",
    hesm_right_hdr: "Quadrennial 2-Round COP Summit & Diplomatic Statements",
    docs_toc_title: "Table of Contents",
  },
};

const PARAM_DOCS = {
  glevel: { ja: "正20面体格子の再帰分割回数 (0=12セル, 3=642, 4=2562, 5=10242)", en: "Icosahedral recursion level (N_cell = 10*4^g + 2)" },
  atmos_grid_mode: { ja: "大気ホスト水平速度グリッド配置 (c: Voronoi C-grid TRiSK [既定] / a: 3D接デカルト A-grid / ac: Helmholtz結合 A-C グリッド)", en: "Atmospheric horizontal velocity grid (c: Voronoi C-grid TRiSK [default] / a: 3D tangent A-grid / ac: Helmholtz-coupled A-C grid)" },
  nz: { ja: "大気・CRM 共通の鉛直層数", en: "Shared vertical Charney-Phillips levels" },
  z_top: { ja: "モデル上端高度 [m]", en: "Model top height [m]" },
  dz_min: { ja: "最下層の鉛直格子厚 [m]", en: "Lowest layer thickness [m]" },
  z_sponge_base: { ja: "上空レーリーダンピング層の底面高度 [m]", en: "Rayleigh sponge layer base height [m]" },
  tau_sponge_min: { ja: "モデル上端での最小減衰タイムスケール [s]", en: "Minimum damping timescale at model top [s]" },
  terrain_scale_exp: { ja: "鉛直座標の地形追従減衰スケール指数 p", en: "Klemp STF vertical decay exponent p [-]" },
  crm_nx: { ja: "各ホストセル内 CRM の x方向格子数", en: "Embedded CRM x-grid points per SCVT cell" },
  crm_ny: { ja: "各ホストセル内 CRM の y方向格子数 (1=2.5Dカーテン)", en: "Embedded CRM y-grid points (1 = 2.5D curtain)" },
  crm_dx: { ja: "CRM の水平格子間隔 [m]", en: "CRM horizontal grid spacing [m]" },
  dt_host: { ja: "ホスト大気・結合ステップの時間刻み [s]", en: "Host coupling time step [s]" },
  co2_ppmv: { ja: "大気 CO₂ 濃度 [ppmv] (co2_mode='constant' 時)", en: "Atmospheric CO2 concentration [ppmv] (used when co2_mode='constant')" },
  co2_mode: { ja: "CO₂ 強制モード (constant: 固定 / scenario: CMIP・観測・古気候 / 1pct_co2: 年率1%増 / csv: 独自CSV / prognostic: 排出駆動予報)", en: "CO2 forcing mode (constant / scenario / 1pct_co2 / csv / prognostic)" },
  co2_scenario: { ja: "CO₂ シナリオ名 (NOAA観測 / CMIP5 RCP / CMIP6 SSP / 80万年氷床コア)", en: "CO2 scenario key (NOAA Obs / CMIP5 RCP / CMIP6 SSP / 800ka Ice Core)" },
  co2_csv_path: { ja: "独自 CO₂ 時系列 CSV パス (year, co2_ppmv 列; co2_mode='csv' 時)", en: "Custom (year, co2_ppmv) CSV path when co2_mode='csv'" },
  volcanic_mode: { ja: "火山噴火モード (pulse: 単発 / cmip7_historical: 歴史噴火 1750-2023 / cmip7_background: 定常背景 SAOD=0.0135 / csv: 独自CSV)", en: "Volcanic forcing mode (pulse / cmip7_historical 1750-2023 / cmip7_background steady SAOD=0.0135 / csv)" },
  rainout_l_cloud_mode: { ja: "層状雲 rainout 雲水量モード (prognostic: 予報 ρd q_cond/f_cld + f_cld 上限 / temperature: Gultepe 2002 L(T)・上限なし)", en: "Layer-cloud rainout L mode (prognostic: rho_d*q_cond/f_cld + f_cld cap / temperature: Gultepe 2002 L(T))" },
  volcanic_csv_path: { ja: "独自火山噴火カタログ CSV パス (volcanic_mode='csv' 時)", en: "Custom volcanic eruption CSV path when volcanic_mode='csv'" },
  ch4_ppmv: { ja: "大気 CH₄ 濃度 [ppmv] (1850 piControl: 0.80825, 現代: 1.803)", en: "Atmospheric CH4 concentration [ppmv] (1850 piControl: 0.80825)" },
  n2o_ppmv: { ja: "大気 N₂O 濃度 [ppmv] (1850 piControl: 0.27302, 現代: 0.332)", en: "Atmospheric N2O concentration [ppmv] (1850 piControl: 0.27302)" },
  rad_scheme: { ja: "放射伝達スキーム (four_band: 4バンド / ckd: 16バンド50g点 / ckd_hd: 29バンド111g点 / rrtmgp: HITRAN 240g点)", en: "Radiative transfer scheme (four_band / ckd / ckd_hd / rrtmgp)" },
  ocean_mode: { ja: "結合・実行モード選択 (ogcm_3d: 大気+3D OGCM結合 / ekman_sw: 1.5層浅水結合 / prescribed_sst: AGCM大気単体 / ogcm_only: OGCM海洋単体)", en: "Execution mode (ogcm_3d coupled 3D OGCM / ekman_sw coupled 1.5-layer / prescribed_sst AGCM / ogcm_only standalone 3D OGCM)" },
  amip_sst_offset_k: { ja: "AGCM モード (prescribed_sst) 時の外洋 SST 一律加算オフセット [K] (例: +4.0 で AMIP+4K)", en: "Uniform open-ocean SST perturbation [K] in AGCM prescribed_sst mode (e.g. +4.0 for AMIP+4K)" },
  ogcm_forcing_path: { ja: "OGCM 単体モード (ogcm_only) 時の大気境界ファイル / AOBA Zarr 出力パス (空欄=解析的季節気候値)", en: "Atmospheric surface forcing source (AOBA run dir/monthly.zarr or NPZ; blank=analytic) for ogcm_only" },
  ogcm_sss_restore_days: { ja: "OGCM 単体モード (ogcm_only) 時の海面塩分 (SSS) 緩和時定数 [days] (<=0 で無効)", en: "Surface salinity restoring timescale [days] in ogcm_only mode (<=0 disables restoring)" },
  ocean_grid_mode: { ja: "3D海洋OGCMの水平速度グリッド配置 (c: Voronoi C-grid TRiSK [既定] / b: 双対頂点 B-grid / bc: Helmholtz結合 B-C グリッド)", en: "3D OGCM horizontal velocity grid (c: Voronoi C-grid TRiSK [default] / b: dual-vertex B-grid / bc: Helmholtz-coupled B-C grid)" },
  ocean_device: { ja: "3D OGCM の実行GPU配置 (same: 大気と同一 / auto: 2GPU時に自動オフロード / cuda:1 / cuda:0 / cpu)", en: "3D OGCM execution device (same: share atmosphere GPU / auto: offload on multi-GPU / cuda:1 / cuda:0 / cpu)" },
  ocean_nz: { ja: "3D OGCM の鉛直層数 (ocean_mode='ogcm_3d' 時; 既定18層 0〜6000 m)", en: "Number of 3D OGCM vertical z-levels (default 18 covering 0-6000 m)" },
  ocean_stride: { ja: "3D OGCM 更新間隔 [大気ステップ数] (dt_ocn = dt_host × ocean_stride)", en: "Conservative asynchronous 3D OGCM coupling interval [host steps] (dt_ocn = dt_host * ocean_stride)" },
  ocean_bgc_stride: { ja: "3D 海洋 BGC 更新間隔 [OGCMステップ数] (dt_bgc = dt_ocn × ocean_bgc_stride)", en: "Exact z*-conservative marine BGC sub-stepping stride [OGCM steps] (dt_bgc = dt_ocn * ocean_bgc_stride)" },
  enable_seaice_drift: { ja: "3D OGCM 時の風・海流による海氷の力学的移流 (Hibler 1979 準拠)", en: "Enable dynamic wind/current sea-ice drift in 3D OGCM mode" },
  enable_ocean_bgc: { ja: "FlexPFT 最適性海洋生態系＋OMIP/mocsy 2.0 炭酸塩化学・大気海洋CO₂交換を有効化 (既定 false)", en: "Enable FlexPFT optimality marine BGC & OMIP/mocsy 2.0 carbonate chemistry (default false)" },
  enable_river_routing: { ja: "Priority-Flood (Barnes 2014)＋運動波遅延 (mizuRoute) によるボロノイ河川ルーティングを有効化 (既定 false)", en: "Enable map-free Priority-Flood Voronoi river routing & kinematic delay (default false)" },
  enable_land_carbon: { ja: "マップフリー陸域炭素循環（木部・リター・5層凍土C・Rh）＋SPITFIRE自律森林火災を有効化 (既定 false)", en: "Enable map-free terrestrial carbon cycle (wood/litter/5-layer permafrost soil C) & autonomous SPITFIRE wildfire (default false)" },
  enable_seaice_evp_itd: { ja: "MPAS-Seaice 準拠の海氷 EVP レオロジー＋5区分氷厚分布 (ITD)・機械的リッジングを有効化 (既定 false)", en: "Enable MPAS-Seaice Voronoi EVP sea-ice rheology & 5-category ITD with mechanical ridging (default false)" },
  enable_ogcm_fct_zstar: { ja: "FESOM2 準拠の 3D OGCM 高次 Zalesak FCT トレーサー移流＋厳密 z* 体積保存座標を有効化 (既定 false)", en: "Enable FESOM2-style 3D OGCM Zalesak FCT tracer advection & exact z* vertical coordinate (default false)" },
  enable_natural_aerosols: { ja: "マップフリー自然エアロゾル（海塩・海洋 DMS 硫酸塩・森林火災 BC/OC）を有効化 (既定 false)", en: "Enable map-free natural aerosols (sea salt, marine DMS sulfate, wildfire BC/OC) (default false)" },
  microphysics_scheme: { ja: "雲微物理スキーム (one_moment: 1M / two_moment: 2M KK00 / six_class_2m: 6種2M雨・雪・霰)", en: "Cloud microphysics scheme (one_moment / two_moment / six_class_2m)" },
  o3_mode: { ja: "オゾン分布モード (rcemip: 1D / latitude_seasonal: 2D解析 / climatology: 外部気候値 / prognostic: 3D予報化学)", en: "Ozone mode (rcemip / latitude_seasonal / climatology / prognostic)" },
  o3_file_path: { ja: "外部オゾン気候値ファイル (.npz / .nc; 空欄時は data/boundary/ozone を参照)", en: "External ozone climatology path (.npz/.nc; blank uses data/boundary/ozone)" },
  o3_lw_coupling: { ja: "長波 9.6 μm 窓領域オゾン吸収を有効化", en: "Enable 9.6 um longwave O3 absorption in LW2 window" },
  enable_nonoro_gwd: { ja: "マップ不要・流れ依存の非地形性重力波 (対流 Beres 2004 + 前線 Charron & Manzini 2002)", en: "Map-free flow-dependent non-orographic GWD (convective + frontal sources)" },
  start_date: { ja: "シミュレーション開始年月日 (YYYY-MM-DD)", en: "Simulation start date (YYYY-MM-DD)" },
  end_date: { ja: "終了年月日 (YYYY-MM-DD、空欄なら years を使用)", en: "Optional end date (YYYY-MM-DD; blank uses years)" },
  calendar_type: { ja: "暦の種類 (gregorian: 閏年あり / noleap: 365日 / 360_day)", en: "Calendar type (gregorian / noleap / 360_day)" },
  insolation_mode: { ja: "日射モード (seasonal: 季節変化 / perpetual_date: 固定日射)", en: "Insolation mode (seasonal / perpetual_date)" },
  fixed_insolation_date: { ja: "固定日射実験の基準日 (例: 2000-03-20 春分, 2000-06-21 夏至)", en: "Fixed orbital date for perpetual insolation experiments" },
  diurnal_cycle: { ja: "日変化あり (OFF にすると日平均日射を一定に保つ)", en: "Enable diurnal solar cycle (OFF = daily-mean insolation)" },
  restart_monthly: { ja: "毎月末に途中再開用チェックポイント (restart_mid.pt) を保存", en: "Save mid-year restart checkpoint at the end of each month" },
  cmip7_output_enabled: { ja: "CMIP7 標準出力 (ESM-BCV 61変数・cmip7_monthly.zarr / cmip7_fx.zarr) を有効化 (スピンアップ中は OFF 推奨)", en: "Enable CMIP7 Data Request v1.2 ESM-BCV monthly Zarr stream (OFF recommended during spin-up)" },
  cmip7_include_plev19: { ja: "CMIP7 3D 大気変数を標準 19 気圧面 (plev19: 1000-1 hPa) へ補間出力", en: "Include 3D atmospheric variables interpolated onto CMIP7 plev19 (1000-1 hPa)" },
  cmip7_include_ocean_3d: { ja: "CMIP7 3D 海洋変数 (thetao, so, uo, vo, wo) を全層出力", en: "Include 3D ocean variables (thetao, so, uo, vo, wo) on ocean depth levels" },
  cmip7_daily_enabled: { ja: "CMIP7 日平均・日極値ストリーム (cmip7_daily.zarr) を出力", en: "Enable CMIP7 daily mean, extrema, and key plev stream (cmip7_daily.zarr)" },
  cmip7_cosp_enabled: { ja: "AOBA-COSP2 衛星シミュレータ (CALIPSO/ISCCP/MODIS/CloudSat) を出力", en: "Enable GPU-native AOBA-COSP2 satellite simulators (CALIPSO/ISCCP/MODIS/CloudSat)" },
  solar_constant: { ja: "太陽定数 S₀ [W m⁻²]", en: "Total solar irradiance S0 [W m^-2]" },
  omega: { ja: "惑星自転角速度 Ω [rad s⁻¹] (地球標準: 7.292115e-5)", en: "Planetary rotation rate Omega [rad s^-1]" },
  obliquity_deg: { ja: "地軸傾斜角 ε [deg]", en: "Axial obliquity [deg]" },
  eccentricity: { ja: "公転軌道離心率 e [-]", en: "Orbital eccentricity [-]" },
  enable_dynamic_icesheet: { ja: "動的 SIA + EMA 平衡加速氷床モデルを有効化", en: "Enable dynamic SIA + EMA equilibrium ice-sheet coupling" },
  icesheet_ema_years: { ja: "年平均 SMB の指数移動平均時定数 τ_EMA [yr]", en: "EMA smoothing timescale for annual SMB [yr]" },
  icesheet_accel_factor: { ja: "SIA 氷床力学の時間加速倍率 α [-]", en: "SIA ice-sheet dynamics time acceleration factor [-]" },
  icesheet_accel_spinup_years: { ja: "加速率を 1 へ戻す指数減衰時定数 (0 で固定)", en: "Spinup e-folding decay timescale to alpha=1 [yr] (0=constant)" },
  icesheet_isostasy_tau_yr: { ja: "アイソスタシー盤面緩和時定数 [yr]", en: "Lithospheric isostasy relaxation timescale [yr]" },
  out_dir: { ja: "出力ルートディレクトリ (空で ~/aoba_outputs/glevel{g}_{y}yr)", en: "Output root directory (empty -> ~/aoba_outputs/glevel{g}_{y}yr)" },
  years: { ja: "積分年数 [years]", en: "Integration duration [years]" },
  zarr_dir_partition: { ja: "'yearly' (年別) または 'single' (単一Zarr)", en: "'yearly' (per-year subdirs) or 'single' Zarr store" },
  monthly_mean_periods_per_year: { ja: "1年あたりの時間平均出力回数 (12=月平均)", en: "Time-averaged Zarr periods per year (12 = monthly)" },
  snapshots_periods_per_year: { ja: "1年あたりの瞬時値スナップショット回数", en: "Instantaneous snapshot writes per year" },
};

function tKey(k) { return I18N[LANG]?.[k] ?? I18N.ja[k] ?? k; }

function applyStaticDomLanguage() {
  document.documentElement.lang = LANG;
  if (I18N[LANG]?.page_title) document.title = I18N[LANG].page_title;
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const k = el.getAttribute("data-i18n");
    if (I18N[LANG]?.[k] !== undefined) el.innerHTML = I18N[LANG][k];
  });
  const totalEl = document.getElementById("param-total");
  if (totalEl && STATE.param_count) totalEl.textContent = STATE.param_count;
  const tabTotalEl = document.getElementById("tab-param-total");
  if (tabTotalEl && STATE.param_count) tabTotalEl.textContent = getRegistryParamCount();
  const sb = document.getElementById("search-box");
  if (sb) sb.placeholder = LANG === "ja" ? "パラメタ名で検索 (例: v_cmax, albedo, sia, mynn...)" : "Search parameter keys (e.g. v_cmax, albedo, sia, mynn...)";
  if (typeof updateRestartBadge === "function") updateRestartBadge();
  if (typeof updateGlobeRotUI === "function") updateGlobeRotUI();
  if (typeof EDU !== "undefined" && typeof updateEduModeButton === "function") updateEduModeButton();
}

function applyLanguage() {
  applyStaticDomLanguage();
  updateCO2StatusLabel();
  fetchOzoneStatus();
  onOcnPanelModeChange(false);
  updateHwBadge();
  renderAll();
  markHeroDirty();
  if (typeof EDU !== "undefined" && EDU.active) {
    updateEduPinBadge();
    drawEduEmisEditor();
    drawEduClimateCharts();
    renderEduGlossary();
  }
  if (document.getElementById("tab-monitor")?.classList.contains("active")) {
    MON.lastMtime = 0;
    fetchMonitorOnce();
  }
  if (document.getElementById("tab-docs")?.classList.contains("active")) loadDoc(CURRENT_DOC_BASE);
}

function toggleLang() {
  LANG = LANG === "ja" ? "en" : "ja";
  applyLanguage();
  showToast(LANG === "ja" ? "表示言語を日本語に切り替えました" : "Switched UI language to English");
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { t.style.display = "none"; }, 2800);
}

let CO2_CATALOG = { active_source: "bundled", scenarios: [], status: {} };

async function fetchCO2Catalog() {
  try {
    const res = await fetch("/api/co2_catalog");
    CO2_CATALOG = await res.json();
    updateCO2StatusLabel();
    renderSectionContainer("forcing", "forcing-fields");
    drawCO2Canvas();
  } catch (e) { console.warn("CO2 catalog load failed:", e); }
  fetchOzoneStatus();
}

async function fetchOzoneStatus() {
  try {
    const res = await fetch("/api/ozone_status");
    const d = await res.json();
    const el = document.getElementById("o3-status-lbl");
    if (el) {
      if (d.cache_exists && d.meta && d.meta.mip_era) {
        const rng = (d.meta.p_hpa_range || []).map(x => x.toFixed(2)).join("..");
        el.textContent = LANG === "ja"
          ? `O₃ 外部境界: ${d.meta.mip_era} (${rng} hPa)`
          : `External O₃ climatology: ${d.meta.mip_era} (${rng} hPa)`;
      } else {
        el.textContent = LANG === "ja"
          ? "O₃ 外部境界: 未取得（rcemip / latitude_seasonal では不要）"
          : "External O₃ climatology: not fetched (not needed for rcemip / latitude_seasonal)";
      }
    }
  } catch (e) { console.warn("O3 status failed:", e); }
}

async function fetchOzoneData(era) {
  const el = document.getElementById("o3-status-lbl");
  if (el) {
    el.textContent = LANG === "ja"
      ? `ESGF input4MIPs (${era}) から帯状平均 O₃ を取得中...`
      : `Fetching zonal-mean O₃ from ESGF input4MIPs (${era})...`;
  }
  try {
    const res = await fetch("/api/ozone_fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mip_era: era }),
    });
    const d = await res.json();
    if (d.ok) {
      showToast(LANG === "ja" ? `${era} オゾン気候値を取得・キャッシュしました` : `Fetched and cached ${era} ozone climatology`);
      fetchOzoneStatus();
    } else {
      showToast((LANG === "ja" ? "O₃ 取得エラー: " : "O₃ fetch error: ") + (d.error || "unknown"));
    }
  } catch (e) {
    showToast((LANG === "ja" ? "O₃ 取得に失敗しました: " : "Failed to fetch O₃: ") + e);
  }
}

async function fetchLatestCO2(fullSync) {
  const lbl = document.getElementById("co2-status-lbl");
  if (lbl) lbl.textContent = fullSync ? "Fetching RCMIP (CMIP5/6) + NCEI Paleo + NOAA GML..." : "Fetching latest NOAA GML observations...";
  try {
    const res = await fetch("/api/co2_fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_rcmip: Boolean(fullSync), include_paleo: Boolean(fullSync) }),
    });
    const data = await res.json();
    if (data.ok && data.catalog) {
      CO2_CATALOG = data.catalog;
      updateCO2StatusLabel();
      renderSectionContainer("forcing", "forcing-fields");
      drawCO2Canvas();
      const gl = data.status?.sources?.noaa_gml_global;
      showToast(
        gl
          ? (LANG === "ja" ? `最新CO₂更新完了: NOAA ${gl.latest_year}年 = ${gl.latest_ppmv} ppmv` : `CO₂ updated: NOAA ${gl.latest_year} = ${gl.latest_ppmv} ppmv`)
          : (LANG === "ja" ? "CO₂データを更新しました" : "CO₂ data updated")
      );
    } else {
      showToast((LANG === "ja" ? "CO₂取得エラー: " : "CO₂ fetch error: ") + (data.error || "unknown"));
    }
  } catch (e) {
    showToast((LANG === "ja" ? "CO₂取得に失敗しました: " : "Failed to fetch CO₂: ") + e);
  }
}

function updateCO2StatusLabel() {
  const lbl = document.getElementById("co2-status-lbl");
  if (!lbl) return;
  const nScn = (CO2_CATALOG.scenarios || []).length;
  const gl = CO2_CATALOG.status?.sources?.noaa_gml_global;
  if (LANG === "ja") {
    const src = CO2_CATALOG.active_source === "local_cache" ? "ローカル最新キャッシュ (data/forcing/co2)" : "同梱ベースライン (src/aoba/assets)";
    const obsTxt = gl ? ` | NOAA最新: ${gl.latest_year}年 = ${gl.latest_ppmv} ppmv` : "";
    lbl.textContent = `ソース: ${src} (${nScn} シナリオ)${obsTxt}`;
  } else {
    const src = CO2_CATALOG.active_source === "local_cache" ? "Local cache (data/forcing/co2)" : "Bundled baseline (src/aoba/assets)";
    const obsTxt = gl ? ` | Latest NOAA: ${gl.latest_year} = ${gl.latest_ppmv} ppmv` : "";
    lbl.textContent = `Source: ${src} (${nScn} scenarios)${obsTxt}`;
  }
}

function drawCO2Canvas() {
  const cv = document.getElementById("co2Canvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#080f1c";
  ctx.fillRect(0, 0, W, H);
  const f = STATE.config?.forcing || {};
  const mode = f.co2_mode || "constant";
  const padL = 48, padR = 16, padT = 18, padB = 28;
  const pw = W - padL - padR, ph = H - padT - padB;
  if (mode === "constant") {
    const val = Number(f.co2_ppmv || 400);
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(padL, padT + ph * 0.5); ctx.lineTo(W - padR, padT + ph * 0.5); ctx.stroke();
    ctx.fillStyle = "#e2e8f0"; ctx.font = "13px system-ui";
    ctx.fillText(`Constant Mode: ${val.toFixed(1)} ppmv`, padL + 12, padT + ph * 0.5 - 10);
    return;
  }
  if (mode === "1pct_co2") {
    const c0 = Number(f.co2_ppmv || 284.3);
    const ys = [], xs = [];
    for (let yr = 0; yr <= 140; yr += 5) { xs.push(yr); ys.push(c0 * Math.pow(1.01, yr)); }
    const yMin = c0 * 0.9, yMax = ys[ys.length - 1] * 1.05;
    ctx.strokeStyle = "#34d399"; ctx.lineWidth = 2.2; ctx.beginPath();
    xs.forEach((x, i) => {
      const px = padL + (x / 140) * pw;
      const py = padT + (1 - (ys[i] - yMin) / Math.max(yMax - yMin, 1)) * ph;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.fillStyle = "#e2e8f0"; ctx.font = "12px system-ui";
    ctx.fillText(`1pctCO₂: ${c0.toFixed(1)} → ${ys[ys.length - 1].toFixed(1)} ppmv (+1%/yr, 140 yr)`, padL + 8, padT + 18);
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px monospace";
    ctx.fillText("Year 0", padL, H - 8); ctx.fillText("Year 140", W - padR - 46, H - 8);
    return;
  }
  if (mode === "prognostic") {
    const c0 = Number(f.co2_ppmv || 284.3);
    const csvP = String(f.co2_emissions_csv_path || "").trim();
    const rate = Number(f.co2_anthro_pgc_yr || 0.0);
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(padL, padT + ph * 0.55); ctx.lineTo(W - padR, padT + ph * 0.55); ctx.stroke();
    ctx.fillStyle = "#e0f2fe"; ctx.font = "12.5px system-ui";
    const srcDesc = csvP ? `Emissions: ${csvP}` : `Constant Emissions: ${rate.toFixed(2)} PgC/yr`;
    ctx.fillText(`Prognostic CO₂ (Init ${c0.toFixed(1)} ppmv · 3D=${Boolean(f.enable_co2_3d_transport)})`, padL + 8, padT + 22);
    ctx.fillStyle = "#94a3b8"; ctx.font = "11.5px monospace";
    ctx.fillText(srcDesc, padL + 8, padT + ph * 0.55 - 10);
    return;
  }
  const scn = (CO2_CATALOG.scenarios || []).find(s => s.key === f.co2_scenario);
  if (!scn || !scn.preview_years || scn.preview_years.length < 2) {
    ctx.fillStyle = "#94a3b8"; ctx.font = "12px system-ui";
    ctx.fillText(`Scenario: ${f.co2_scenario || "-"} (no preview data)`, padL, padT + 20);
    return;
  }
  const xs = scn.preview_years, ys = scn.preview_ppmv;
  const xMin = xs[0], xMax = xs[xs.length - 1];
  const yMin = Math.min(...ys) * 0.92, yMax = Math.max(...ys) * 1.05;
  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const yy = padT + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    const v = yMax - ((yMax - yMin) * i) / 4;
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px monospace";
    ctx.fillText(v.toFixed(0), 6, yy + 3);
  }
  ctx.strokeStyle = "#34d399"; ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    const px = padL + ((xs[i] - xMin) / Math.max(xMax - xMin, 1)) * pw;
    const py = padT + (1 - (ys[i] - yMin) / Math.max(yMax - yMin, 1)) * ph;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui";
  ctx.fillText(`${scn.key} (${xMin.toFixed(0)}..${xMax.toFixed(0)})`, padL + 6, padT + 12);
  ctx.fillStyle = "#94a3b8"; ctx.font = "10px monospace";
  ctx.fillText(xMin.toFixed(0), padL, H - 8);
  ctx.fillText(xMax.toFixed(0), W - padR - 36, H - 8);
}

function updateHwBadge() {
  if (!STATE.hardware) return;
  const h = STATE.hardware;
  const gpuTxt = h.gpu_cores > 0 ? `${h.gpu_cores} GPUc` : h.backend.toUpperCase();
  const autoTxt = LANG === "ja" ? "チャンク自動最適" : "Auto-chunk";
  const el = document.getElementById("hw-badge");
  if (el) el.textContent = `${h.chip_name} · ${gpuTxt} · ${h.total_ram_gb} GB · ${h.perf_cores} P-cores · ${autoTxt}`;
}

function getRegistryParamCount() {
  if (!STATE.config) return STATE.param_count || 0;
  return Object.keys(STATE.config)
    .filter(sec => !TAB123_SECTIONS.has(sec))
    .reduce((acc, sec) => acc + Object.keys(STATE.config[sec] || {}).length, 0);
}

async function fetchInitial() {
  const res = await fetch("/api/state");
  STATE = await res.json();
  LANG = resolveInitialLang(STATE.default_lang);
  applyStaticDomLanguage();
  onOcnPanelModeChange(false);
  const ptEl = document.getElementById("param-total");
  if (ptEl) ptEl.textContent = STATE.param_count;
  const tptEl = document.getElementById("tab-param-total");
  if (tptEl) tptEl.textContent = getRegistryParamCount();
  document.getElementById("toml-path-input").value = STATE.toml_path;
  updateHwBadge();
  renderAll();
  await autoTuneChunks(true);
  fetchCO2Catalog();
  fetchHesmStatus();
  loadAobaCatalog();
  fetch("/api/runs/discover").then(r => r.json()).then(d => {
    if (d && Array.isArray(d.discovered_dirs)) {
      MON.discoveredDirs = d.discovered_dirs;
      renderExecBoundaryDetail();
    }
  }).catch(() => {});
  const qsInit = new URLSearchParams(window.location.search);
  const urlTab = qsInit.get("tab") || window.location.hash.replace(/^#/, "");
  if (STATE.default_education_mode || qsInit.get("mode") === "edu" || urlTab === "edu") {
    setEducationMode(true);
  } else if (urlTab && document.getElementById("tab-" + urlTab)) {
    const tabBtn = document.querySelector(`.tab-btn[onclick*="'${urlTab}'"]`);
    switchTab(urlTab, tabBtn);
  }
  fetchMonitorOnce();
}

let _tuneSeq = 0;
async function autoTuneChunks(silent = true) {
  const g = STATE.config.grid || {};
  const f = STATE.config.forcing || {};
  const seq = ++_tuneSeq;
  const qs = new URLSearchParams({
    glevel: g.glevel ?? 3,
    nz: g.nz ?? 32,
    crm_nx: g.crm_nx ?? 8,
    crm_ny: g.crm_ny ?? 1,
    ocean_glevel: f.ocean_glevel ?? 0,
    ocean_nz: f.ocean_nz ?? 0,
    ocean_mode: f.ocean_mode ?? "ekman_sw",
    crm_sfc_tiles: f.crm_sfc_tiles ?? 8,
  });
  try {
    const res = await fetch("/api/hardware/tune?" + qs.toString());
    const data = await res.json();
    if (seq !== _tuneSeq) return;
    if (data.ok && data.chunks) {
      const changed =
        STATE.config.grid.crm_col_chunk !== data.chunks.crm_col_chunk ||
        STATE.config.grid.rad_col_chunk !== data.chunks.rad_col_chunk;
      STATE.config.grid.crm_col_chunk = data.chunks.crm_col_chunk;
      STATE.config.grid.rad_col_chunk = data.chunks.rad_col_chunk;
      if (changed) {
        renderAll();
        if (document.getElementById("tab-toml")?.classList.contains("active")) refreshTomlPreview();
      }
      if (!silent) {
        const isSingle = data.chunks.crm_single_pass && data.chunks.rad_single_pass;
        const passMsg = LANG === "ja" ? (isSingle ? "単一パス" : "分割処理") : (isSingle ? "Single-pass" : "Chunked");
        showToast(
          LANG === "ja"
            ? `最適チャンク適用 (${passMsg}): CRM=${data.chunks.crm_col_chunk}, RAD=${data.chunks.rad_col_chunk}`
            : `Auto-tuned chunks (${passMsg}): CRM=${data.chunks.crm_col_chunk}, RAD=${data.chunks.rad_col_chunk}`
        );
      }
    }
  } catch (e) { /* keep current chunk settings on transient error */ }
}

function switchTab(id, btn) {
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("tab-" + id).classList.add("active");
  if (btn) btn.classList.add("active");
  if (id === "grid") drawGridCanvas();
  if (id === "forcing") { drawIceCanvas(); drawCO2Canvas(); }
  if (id === "toml") refreshTomlPreview();
  if (id === "output") updateOutputEstimates();
  if (id === "monitor") fetchMonitorOnce();
  if (id === "docs") loadDoc(CURRENT_DOC_BASE);
}

function isModified(sec, key) {
  const def = STATE.defaults[sec]?.[key];
  const cur = STATE.config[sec]?.[key];
  if (Array.isArray(def)) {
    if (!Array.isArray(cur) || cur.length !== def.length) return true;
    return def.some((d, i) => Math.abs(Number(cur[i]) - Number(d)) > 1e-12 * Math.max(1, Math.abs(Number(d))));
  }
  if (typeof def === "number") return Math.abs(Number(cur) - def) > 1e-12 * Math.max(1, Math.abs(def));
  return cur !== def;
}

function countModified() {
  let n = 0;
  for (const sec of Object.keys(STATE.defaults))
    for (const k of Object.keys(STATE.defaults[sec])) if (isModified(sec, k)) n++;
  return n;
}

function setKey(sec, key, val) {
  const def = STATE.defaults[sec]?.[key];
  if (Array.isArray(def)) {
    const parts = String(val || "").split(",").map(s => Number(s.trim())).filter(x => !Number.isNaN(x));
    val = parts.length === def.length ? parts : def.slice();
  } else if (typeof def === "boolean") val = Boolean(val);
  else if (typeof def === "number") {
    const intKeys = ["glevel","ocean_glevel","ocean_stride","ocean_bgc_stride","nz","ocean_nz","crm_nx","crm_ny","n_host_dyn_substeps","n_crm_dyn_substeps","rad_stride","crm_col_chunk","rad_col_chunk","earth2014_stride","years","monthly_mean_periods_per_year","snapshots_periods_per_year","restart_interval_years","land_eb_iterations","socioecon_n_nations","domestic_period_yr","cop_period_yr","cop_max_rounds","socioecon_recluster_period_yr","gemma_seed"];
    val = intKeys.includes(key) ? Math.round(Number(val)) : Number(val);
    if (Number.isNaN(val)) val = def;
    if (sec === "forcing" && (key === "ocean_stride" || key === "ocean_bgc_stride")) val = Math.max(1, val);
  }
  STATE.config[sec][key] = val;
  updateBadgesAndDiagrams();
  if (sec === "grid" && ["glevel", "nz", "crm_nx", "crm_ny"].includes(key)) {
    autoTuneChunks(true);
  }
}

function buildFieldRow(sec, key, skipKeys = []) {
  if (skipKeys.includes(key)) return "";
  const cur = STATE.config[sec][key];
  const def = STATE.defaults[sec][key];
  const mod = isModified(sec, key);
  const pd = (STATE.param_docs && STATE.param_docs[key]) || PARAM_DOCS[key];
  const desc = pd ? (pd[LANG] || pd.ja || pd.en) : ("Default: " + String(def));
  const modLbl = LANG === "ja" ? "変更" : "MOD";
  const ja = (LANG === "ja");
  let ctrl = "";
  if (key === "zarr_dir_partition") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="yearly" ${cur==="yearly"?"selected":""}>${ja?"yearly (年別 year_XXXX/ 分割・推奨)":"yearly (per-year year_XXXX/ subdirs, recommended)"}</option>
      <option value="single" ${cur==="single"?"selected":""}>${ja?"single (単一 Zarr ストア)":"single (single Zarr store)"}</option>
    </select>`;
  } else if (key === "zarr_compressor") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="blosc_zstd" ${cur==="blosc_zstd"?"selected":""}>${ja?"blosc_zstd (並列 Blosc + Zstd・推奨)":"blosc_zstd (multi-threaded Blosc + Zstd, default)"}</option>
      <option value="blosc_lz4" ${cur==="blosc_lz4"?"selected":""}>${ja?"blosc_lz4 (超高速 Blosc + LZ4)":"blosc_lz4 (ultra-fast Blosc + LZ4)"}</option>
      <option value="zstd" ${cur==="zstd"?"selected":""}>${ja?"zstd (標準 Zstd)":"zstd (standard Zstd)"}</option>
      <option value="none" ${cur==="none"?"selected":""}>${ja?"none (非圧縮)":"none (uncompressed)"}</option>
    </select>`;
  } else if (key === "zarr_shuffle") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="bitshuffle" ${cur==="bitshuffle"?"selected":""}>${ja?"bitshuffle (IEEE-754 ビット面整列・推奨)":"bitshuffle (IEEE-754 bit-plane, default)"}</option>
      <option value="shuffle" ${cur==="shuffle"?"selected":""}>${ja?"shuffle (バイト整列)":"shuffle (byte shuffle)"}</option>
      <option value="noshuffle" ${cur==="noshuffle"?"selected":""}>${ja?"noshuffle (整列なし)":"noshuffle (disabled)"}</option>
    </select>`;
  } else if (key === "calendar_type") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="gregorian" ${cur==="gregorian"?"selected":""}>${ja?"gregorian (グレゴリオ暦・閏年あり)":"gregorian (with leap years)"}</option>
      <option value="noleap" ${cur==="noleap"?"selected":""}>${ja?"noleap (365日固定・閏年なし)":"noleap (fixed 365-day year)"}</option>
      <option value="360_day" ${cur==="360_day"?"selected":""}>${ja?"360_day (360日理想暦・毎月30日)":"360_day (idealized 30-day months)"}</option>
    </select>`;
  } else if (key === "co2_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="constant" ${cur==="constant"?"selected":""}>${ja?"constant (固定数値 ppmv)":"constant (fixed ppmv)"}</option>
      <option value="scenario" ${cur==="scenario"?"selected":""}>${ja?"scenario (CMIP・NOAA観測・古気候補間)":"scenario (CMIP / NOAA / Paleo time series)"}</option>
      <option value="1pct_co2" ${cur==="1pct_co2"?"selected":""}>${ja?"1pct_co2 (CMIP7 年率 1% 複利漸増)":"1pct_co2 (CMIP7 1%/yr compound increase)"}</option>
      <option value="csv" ${cur==="csv"?"selected":""}>${ja?"csv (独自 CSV ファイル)":"csv (custom CSV file)"}</option>
      <option value="prognostic" ${cur==="prognostic"?"selected":""}>${ja?"prognostic (排出駆動・双方向予報 CO₂)":"prognostic (emission-driven interactive CO₂)"}</option>
    </select>`;
  } else if (key === "volcanic_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="pulse" ${cur==="pulse"?"selected":""}>${ja?"pulse (単発噴火パルス)":"pulse (single eruption pulse)"}</option>
      <option value="cmip7_historical" ${cur==="cmip7_historical"?"selected":""}>${ja?"cmip7_historical (CMIP7 v2.2.1 歴史噴火 1750-2023)":"cmip7_historical (CMIP7 v2.2.1 1750-2023 catalog)"}</option>
      <option value="cmip7_background" ${cur==="cmip7_background"?"selected":""}>${ja?"cmip7_background (CMIP7 定常背景 SAOD=0.0135)":"cmip7_background (CMIP7 steady background SAOD=0.0135)"}</option>
      <option value="csv" ${cur==="csv"?"selected":""}>${ja?"csv (独自 CSV ファイル)":"csv (custom CSV file)"}</option>
    </select>`;
  } else if (key === "rainout_l_cloud_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="prognostic" ${cur==="prognostic"?"selected":""}>${ja?"prognostic (予報雲水量 ρd q_cond/f_cld + f_cld 上限)":"prognostic (rho_d*q_cond/f_cld + f_cld cap)"}</option>
      <option value="temperature" ${cur==="temperature"?"selected":""}>${ja?"temperature (Gultepe et al., 2002 L(T)・上限なし)":"temperature (Gultepe et al., 2002 L(T), uncapped)"}</option>
    </select>`;
  } else if (key === "co2_scenario") {
    const scns = CO2_CATALOG.scenarios || [];
    if (scns.length > 0) {
      const opts = scns.map(s => `<option value="${s.key}" ${cur===s.key?"selected":""}>[${s.group}] ${ja?s.label_ja:s.label_en}</option>`).join("");
      ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">${opts}</select>`;
    } else {
      ctrl = `<input type="text" value="${String(cur).replace(/"/g,'&quot;')}" onchange="setKey('${sec}','${key}',this.value)" />`;
    }
  } else if (key === "rad_scheme") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="four_band" ${cur==="four_band"?"selected":""}>${ja?"four_band (高速4バンド解析2ストリーム)":"four_band (fast 4-band analytical two-stream)"}</option>
      <option value="ckd" ${cur==="ckd"?"selected":""}>${ja?"ckd (標準16バンド 50g点 Correlated-k)":"ckd (16-band 50 g-pt Correlated-k)"}</option>
      <option value="ckd_hd" ${cur==="ckd_hd"?"selected":""}>${ja?"ckd_hd (高精細29バンド 111g点)":"ckd_hd (high-detail 29-band 111 g-pt)"}</option>
      <option value="rrtmgp" ${cur==="rrtmgp"?"selected":""}>${ja?"rrtmgp (公式 HITRAN / MT_CKD 4.1 240g点)":"rrtmgp (HITRAN / MT_CKD 4.1 240 g-pt)"}</option>
    </select>`;
  } else if (key === "ocean_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="ogcm_3d" ${cur==="ogcm_3d"?"selected":""}>${ja?"ogcm_3d (Coupled: 3次元多層OGCM・海底地形・塩分・GM90)":"ogcm_3d (Coupled: 3D multi-layer OGCM, salinity, GM90)"}</option>
      <option value="ekman_sw" ${cur==="ekman_sw"?"selected":""}>${ja?"ekman_sw (Coupled: 高速1.5層浅水・風成エクマン海洋)":"ekman_sw (Coupled: fast 1.5-layer Ekman ocean)"}</option>
      <option value="prescribed_sst" ${cur==="prescribed_sst"?"selected":""}>${ja?"prescribed_sst (AGCM大気単体: AMIP 規定海面水温・海氷)":"prescribed_sst (AGCM standalone: prescribed SST / sea ice)"}</option>
      <option value="fixed_sst" ${cur==="fixed_sst"?"selected":""}>${ja?"fixed_sst (一様固定SST: RCE / AOBA-ARM 用)":"fixed_sst (uniform fixed SST: RCE / AOBA-ARM)"}</option>
      <option value="ogcm_only" ${cur==="ogcm_only"?"selected":""}>${ja?"ogcm_only (OGCM海洋単体: 規定大気外力 OMIP 海洋・海氷・BGC)":"ogcm_only (OGCM standalone: OMIP prescribed air forcing)"}</option>
    </select>`;
  } else if (key === "ghg_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="constant" ${cur==="constant"?"selected":""}>${ja?"constant (固定値)":"constant (fixed values)"}</option>
      <option value="scenario" ${cur==="scenario"?"selected":""}>${ja?"scenario (CMIP7 シナリオ)":"scenario (CMIP7 scenario)"}</option>
      <option value="csv" ${cur==="csv"?"selected":""}>${ja?"csv (独自 CSV ファイル)":"csv (custom CSV file)"}</option>
    </select>`;
  } else if (key === "ghg_scenario" || key === "lulcc_scenario") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="historical" ${cur==="historical"?"selected":""}>historical</option>
      ${["vl","ln","l","ml","m","hl","h","vl_ext","ln_ext","l_ext","ml_ext","m_ext","hl_ext","h_ext"].map(k => `<option value="${k}" ${cur===k?"selected":""}>CMIP7 ${k}</option>`).join("")}
      <option value="ssp119" ${cur==="ssp119"?"selected":""}>ssp119 (legacy)</option>
      <option value="ssp245" ${cur==="ssp245"?"selected":""}>ssp245 (legacy)</option>
      <option value="ssp585" ${cur==="ssp585"?"selected":""}>ssp585 (legacy)</option>
      <option value="constant_1850" ${cur==="constant_1850"?"selected":""}>constant_1850</option>
      <option value="constant_2020" ${cur==="constant_2020"?"selected":""}>constant_2020</option>
    </select>`;
  } else if (key === "anthro_aerosol_scenario") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="historical" ${cur==="historical"?"selected":""}>historical</option>
      ${["vl","ln","l","ml","m","hl","h","vl_ext","ln_ext","l_ext","ml_ext","m_ext","hl_ext","h_ext"].map(k => `<option value="${k}" ${cur===k?"selected":""}>CMIP7 ${k}</option>`).join("")}
      <option value="ssp119" ${cur==="ssp119"?"selected":""}>ssp119 (legacy)</option>
      <option value="ssp245" ${cur==="ssp245"?"selected":""}>ssp245 (legacy)</option>
      <option value="ssp585" ${cur==="ssp585"?"selected":""}>ssp585 (legacy)</option>
      <option value="co2_coupled" ${cur==="co2_coupled"?"selected":""}>co2_coupled</option>
      <option value="constant_1850" ${cur==="constant_1850"?"selected":""}>constant_1850</option>
      <option value="constant_2020" ${cur==="constant_2020"?"selected":""}>constant_2020</option>
    </select>`;
  } else if (key === "urban_canopy_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="canyon_blend" ${cur==="canyon_blend"?"selected":""}>${ja?"canyon_blend (連続キャニオン形質混合＋5層蓄熱)":"canyon_blend (continuous canyon blend + 5-layer storage)"}</option>
      <option value="slucm_bem" ${cur==="slucm_bem"?"selected":""}>${ja?"slucm_bem (疎タイル 3面 roof/wall/road + BEM 空調)":"slucm_bem (sparse 3-facet SLUCM + indoor BEM HVAC)"}</option>
    </select>`;
  } else if (key === "solar_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="analytic" ${cur==="analytic"?"selected":""}>${ja?"analytic (11年正弦波サイクル)":"analytic (11-yr Schwabe sine)"}</option>
      <option value="cmip7_historical" ${cur==="cmip7_historical"?"selected":""}>${ja?"cmip7_historical (SOLARIS-HEPPA 歴史時系列)":"cmip7_historical (SOLARIS-HEPPA table)"}</option>
      <option value="csv" ${cur==="csv"?"selected":""}>${ja?"csv (独自 CSV ファイル)":"csv (custom CSV file)"}</option>
    </select>`;
  } else if (key === "microphysics_scheme") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="one_moment" ${cur==="one_moment"?"selected":""}>${ja?"one_moment (SAM 1モーメント固定粒径)":"one_moment (SAM 1-moment bulk)"}</option>
      <option value="two_moment" ${cur==="two_moment"?"selected":""}>${ja?"two_moment (標準2モーメント KK00 Nc/Ni・CCN/INP)":"two_moment (2-moment KK00 Nc/Ni & CCN/INP)"}</option>
      <option value="six_class_2m" ${cur==="six_class_2m"?"selected":""}>${ja?"six_class_2m (6種2モーメント Morrison 雨・雪・霰)":"six_class_2m (6-class 2-moment Morrison rain/snow/graupel)"}</option>
    </select>`;
  } else if (key === "lightning_scheme") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="diagnostic" ${cur==="diagnostic"?"selected":""}>${ja?"diagnostic (高速 CRM 霰フラックス＋寒冷雲厚診断 McCaul 2009)":"diagnostic (fast CRM graupel flux + cold-cloud depth, McCaul 2009)"}</option>
      <option value="explicit_bulk" ${cur==="explicit_bulk"?"selected":""}>${ja?"explicit_bulk (SCALE-LT 相当 5種電荷予報・Takahashi帯電・ポアソン放電)":"explicit_bulk (5-species charge, Takahashi charging & Poisson discharge)"}</option>
    </select>`;
  } else if (key === "crm_orientation_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="random" ${cur==="random"?"selected":""}>${ja?"random (各親セル固有の擬似乱数方位角・方向異方性除去)":"random (per-cell quasi-random azimuth, eliminates anisotropy)"}</option>
      <option value="shear" ${cur==="shear"?"selected":""}>${ja?"shear (対流圏深層風鉛直シアーに動的整列)":"shear (dynamically aligned with deep tropospheric shear)"}</option>
      <option value="fixed" ${cur==="fixed"?"selected":""}>${ja?"fixed (従来型・東西方向固定)":"fixed (traditional fixed East-West orientation)"}</option>
    </select>`;
  } else if (key === "o3_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="rcemip" ${cur==="rcemip"?"selected":""}>${ja?"rcemip (Wing 2018 1D一様)":"rcemip (Wing 2018 1D profile)"}</option>
      <option value="latitude_seasonal" ${cur==="latitude_seasonal"?"selected":""}>${ja?"latitude_seasonal (解析的 2D 緯度×季節)":"latitude_seasonal (analytical 2D lat × season)"}</option>
      <option value="climatology" ${cur==="climatology"?"selected":""}>${ja?"climatology (外部 CMIP6/7 帯状平均)":"climatology (external CMIP6/7 zonal mean)"}</option>
      <option value="prognostic" ${cur==="prognostic"?"selected":""}>${ja?"prognostic (地図不要 3D 光化学・PSC 予報オゾン)":"prognostic (map-free 3D photochemical + PSC ozone)"}</option>
    </select>`;
  } else if (key === "planet_preset") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="earth" ${cur==="earth"?"selected":""}>${ja?"earth (現代／古気候地球)":"earth (present / paleoclimate Earth)"}</option>
      <option value="aquaplanet" ${cur==="aquaplanet"?"selected":""}>${ja?"aquaplanet (100% 全球海・地形なし)":"aquaplanet (100% global ocean, flat)"}</option>
      <option value="snowball_earth" ${cur==="snowball_earth"?"selected":""}>${ja?"snowball_earth (全球凍結スノーボールアース)":"snowball_earth (Snowball Earth)"}</option>
      <option value="tidally_locked" ${cur==="tidally_locked"?"selected":""}>${ja?"tidally_locked (同期潮汐固定惑星)":"tidally_locked (tidally locked planet)"}</option>
      <option value="trappist1e" ${cur==="trappist1e"?"selected":""}>${ja?"trappist1e (TRAPPIST-1e 系外惑星)":"trappist1e (TRAPPIST-1e exoplanet)"}</option>
      <option value="mars_like" ${cur==="mars_like"?"selected":""}>${ja?"mars_like (乾燥寒冷・火星型惑星)":"mars_like (arid cold Mars-like planet)"}</option>
      <option value="pangaea" ${cur==="pangaea"?"selected":""}>${ja?"pangaea (250 Ma パンゲア超大陸・テチス海)":"pangaea (250 Ma Pangaea supercontinent)"}</option>
    </select>`;
  } else if (key === "domain_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="global" ${cur==="global"?"selected":""}>${ja?"global — 全球正二十面体 SCVT 球面":"global — Global icosahedral SCVT sphere"}</option>
      <option value="planar_hex" ${cur==="planar_hex"?"selected":""}>${ja?"planar_hex — AOBA-ARM / AOBA-RCRM / AOBA-ORM 正六角形領域":"planar_hex — AOBA-ARM / AOBA-RCRM / AOBA-ORM regular hexagon"}</option>
    </select>`;
  } else if (key === "planar_surface") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="ocean" ${cur==="ocean"?"selected":""}>${ja?"ocean — 全面海洋 (RCE 標準)":"ocean — Uniform ocean (RCE default)"}</option>
      <option value="land" ${cur==="land"?"selected":""}>${ja?"land — 全面植生陸地":"land — Uniform vegetated land"}</option>
      <option value="island" ${cur==="island"?"selected":""}>${ja?"island — 中央円形島 (海陸混在)":"island — Central circular island"}</option>
      <option value="urban_island" ${cur==="urban_island"?"selected":""}>${ja?"urban_island — LCZ 都市島＋郊外/外周スポンジ":"urban_island — LCZ urban island + rural sponge"}</option>
      <option value="closed_basin" ${cur==="closed_basin"?"selected":""}>${ja?"closed_basin — AOBA-ORM 外周陸地壁の閉鎖海盆":"closed_basin — AOBA-ORM closed ocean basin"}</option>
    </select>`;
  } else if (key === "atmos_grid_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="c" ${cur==="c"?"selected":""}>${ja?"c — Voronoi C-grid (TRiSK 標準)":"c — Voronoi C-grid (TRiSK standard)"}</option>
      <option value="a" ${cur==="a"?"selected":""}>${ja?"a — 3D 接デカルト A-grid (+ Rhie-Chow)":"a — 3D Tangent A-grid (+ Rhie-Chow)"}</option>
      <option value="ac" ${cur==="ac"?"selected":""}>${ja?"ac — Helmholtz結合 A–C グリッド (TRiSKフリー)":"ac — Helmholtz-coupled A–C grid (zero TRiSK)"}</option>
    </select>`;
  } else if (key === "ocean_grid_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="c" ${cur==="c"?"selected":""}>${ja?"c — Voronoi C-grid (TRiSK 標準)":"c — Voronoi C-grid (TRiSK standard)"}</option>
      <option value="b" ${cur==="b"?"selected":""}>${ja?"b — 双対頂点 3D 接デカルト B-grid (+ Rhie-Chow)":"b — Dual-Vertex 3D B-grid (+ Rhie-Chow)"}</option>
      <option value="bc" ${cur==="bc"?"selected":""}>${ja?"bc — Helmholtz結合 B–C グリッド (TRiSKフリー)":"bc — Helmholtz-coupled B–C grid (zero TRiSK)"}</option>
    </select>`;
  } else if (key === "ocean_device") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="same" ${cur==="same"?"selected":""}>${ja?"same — 大気と同一デバイス (1GPU 標準)":"same — Share atmosphere device (1-GPU default)"}</option>
      <option value="auto" ${cur==="auto"?"selected":""}>${ja?"auto — 2GPU以上検出時に第2GPUへ自動オフロード":"auto — Auto-offload ocean onto secondary CUDA GPU"}</option>
      <option value="cuda:1" ${cur==="cuda:1"?"selected":""}>${ja?"cuda:1 — 第2 NVIDIA GPU に海洋を専用配置":"cuda:1 — Dedicate 2nd NVIDIA GPU to Ocean"}</option>
      <option value="cuda:0" ${cur==="cuda:0"?"selected":""}>cuda:0</option>
      <option value="cpu" ${cur==="cpu"?"selected":""}>cpu</option>
    </select>`;
  } else if (key === "insolation_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="seasonal" ${cur==="seasonal"?"selected":""}>${ja?"seasonal (通常の年周季節変化)":"seasonal (standard annual cycle)"}</option>
      <option value="perpetual_date" ${cur==="perpetual_date"?"selected":""}>${ja?"perpetual_date (日付固定日射実験)":"perpetual_date (fixed orbital date)"}</option>
      <option value="annual_mean" ${cur==="annual_mean"?"selected":""}>${ja?"annual_mean (年平均固定日射)":"annual_mean (annual-mean insolation)"}</option>
      <option value="rcemip_constant" ${cur==="rcemip_constant"?"selected":""}>${ja?"rcemip_constant (RCEMIP 定常太陽天頂角)":"rcemip_constant (uniform RCEMIP zenith)"}</option>
    </select>`;
  } else if (key === "start_date" || key === "end_date" || key === "fixed_insolation_date") {
    ctrl = `<input type="date" value="${String(cur||"")}" onchange="setKey('${sec}','${key}',this.value)" />`;
  } else if (key === "socioecon_init_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="historical_1850" ${cur==="historical_1850"?"selected":""}>${ja?"historical_1850 (環境収容力比例・1850年全球基準)":"historical_1850 (suitability-weighted 1850 totals)"}</option>
      <option value="emergent_niche" ${cur==="emergent_niche"?"selected":""}>${ja?"emergent_niche (純粋創発気候ニッチ密度)":"emergent_niche (pure emergent climate niche)"}</option>
    </select>`;
  } else if (key === "governance_mode") {
    ctrl = `<select onchange="setKey('${sec}','${key}',this.value)">
      <option value="heuristic" ${cur==="heuristic"?"selected":""}>${ja?"heuristic (決定論的ルールベース政策)":"heuristic (deterministic rule-based policy)"}</option>
      <option value="local_gemma" ${cur==="local_gemma"?"selected":""}>${ja?"local_gemma (ローカル量子化 Gemma + 自動フォールバック)":"local_gemma (offline Gemma JSON + fallback)"}</option>
    </select>`;
  } else if (Array.isArray(def)) {
    const arrTxt = Array.isArray(cur) ? cur.join(", ") : String(cur);
    ctrl = `<input type="text" value="${arrTxt.replace(/"/g,'&quot;')}" onchange="setKey('${sec}','${key}',this.value)" />`;
  } else if (typeof def === "boolean") {
    ctrl = `<label class="switch"><input type="checkbox" ${cur?"checked":""} onchange="setKey('${sec}','${key}',this.checked)" /> <span>${cur?"ON":"OFF"}</span></label>`;
  } else if (typeof def === "number") {
    const idAttr = (sec === "forcing" && (key === "ocean_stride" || key === "ocean_bgc_stride")) ? `id="inp-forcing-${key}" ` : "";
    const minAttr = (sec === "forcing" && (key === "ocean_stride" || key === "ocean_bgc_stride")) ? `min="1" step="1" ` : `step="any" `;
    ctrl = `<input type="number" ${idAttr}${minAttr}value="${cur}" onchange="setKey('${sec}','${key}',parseFloat(this.value))" />`;
  } else {
    ctrl = `<input type="text" value="${String(cur).replace(/"/g,'&quot;')}" onchange="setKey('${sec}','${key}',this.value)" />`;
  }
  return `<div class="field-row">
    <div><div class="field-label"><code>${key}</code> ${mod?`<span class="tag-mod">${modLbl}</span>`:''}</div><div class="field-desc">${desc}</div></div>
    <div>${ctrl}</div>
  </div>`;
}

function renderSectionContainer(sec, containerId, skipKeys = []) {
  const el = document.getElementById(containerId);
  if (!el || !STATE.config[sec]) return;
  const effectiveSkip = (sec === "forcing" && containerId === "forcing-fields" && skipKeys.length === 0)
    ? TAB1_OWNED_FORCING_KEYS
    : skipKeys;
  el.innerHTML = Object.keys(STATE.config[sec]).map(k => buildFieldRow(sec, k, effectiveSkip)).join("");
}

function syncQuickSPModeUI() {
  const ja = LANG === "ja";
  const spOn = Boolean(STATE.config.forcing?.enable_superparam ?? true);
  const el = document.getElementById("sel-quick-sp-mode");
  const lb = document.getElementById("lbl-quick-sp-mode");
  const info = document.getElementById("quick-sp-mode-info");
  if (lb) lb.textContent = ja ? "大気対流モード" : "Convection Mode";
  if (el) {
    el.innerHTML = [
      ["true", ja ? "SP-GCM (1:1 埋め込み CRM ON)" : "SP-GCM (1:1 Embedded CRM ON)"],
      ["false", ja ? "GCRM (グローバル雲解像・SP OFF)" : "GCRM (Global Cloud-Resolving · SP OFF)"],
    ].map(([v, t]) => `<option value="${v}" ${(spOn ? "true" : "false") === v ? "selected" : ""}>${t}</option>`).join("");
  }
  if (info) {
    info.textContent = spOn
      ? (ja ? "各ホストセル内に CRM 展開" : "Embedded CRM per host cell")
      : (ja ? "ホスト SCVT で直接陽的対流 (1×1)" : "Direct explicit convection on host SCVT (1×1)");
  }
}

function setQuickSPMode(enableSp) {
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  f.enable_superparam = Boolean(enableSp);
  if (!enableSp) {
    f.enable_crm_self_distill = false;
    f.crm_sfc_tiles = 1;
  }
  renderAll();
  autoTuneChunks(true);
}

function applyGCRMPreset() {
  applyResolutionPreset("gcrm");
}

let AOBA_CATALOG = { modes: [], experiments: [] };

async function loadAobaCatalog() {
  try {
    const res = await fetch("/api/catalog");
    const data = await res.json();
    if (!data || !data.ok) return;
    AOBA_CATALOG = data;
    const selM = document.getElementById("sel-aoba-mode");
    const ja = LANG === "ja";
    if (selM) {
      selM.innerHTML = data.modes.map(m =>
        `<option value="${m.key}">${ja ? m.label_ja : m.label_en}</option>`
      ).join("");
    }
    onSelectAobaMode();
  } catch (_) {}
}

function onSelectAobaMode() {
  const selM = document.getElementById("sel-aoba-mode");
  const selE = document.getElementById("sel-aoba-exp");
  const msg = document.getElementById("mode-exp-compat-msg");
  if (!selM || !selE) return;
  const ja = LANG === "ja";
  const mk = selM.value || "aoba_esm";
  const prevE = selE.value;
  let firstOk = "";
  selE.innerHTML = (AOBA_CATALOG.experiments || []).map(e => {
    const ok = (e.compatible_modes || []).includes(mk);
    if (ok && !firstOk) firstOk = e.key;
    const lbl = ja ? e.label_ja : e.label_en;
    return `<option value="${e.key}" ${ok ? "" : "disabled"}>${ok ? lbl : (lbl + (ja ? " [非互換]" : " [incompatible]"))}</option>`;
  }).join("");
  const keepOk = (AOBA_CATALOG.experiments || []).some(e => e.key === prevE && (e.compatible_modes || []).includes(mk));
  selE.value = keepOk ? prevE : firstOk;
  const mObj = (AOBA_CATALOG.modes || []).find(m => m.key === mk);
  if (msg && mObj) msg.textContent = ja ? mObj.desc_ja : mObj.desc_en;
}

function onSelectAobaExp() {}

async function applyComposedModeExp() {
  const selM = document.getElementById("sel-aoba-mode");
  const selE = document.getElementById("sel-aoba-exp");
  if (!selM || !selE) return;
  const res = await fetch(`/api/compose?mode=${encodeURIComponent(selM.value)}&exp=${encodeURIComponent(selE.value)}`);
  const data = await res.json();
  if (!data || !data.ok) {
    showToast((data && data.error) || "Incompatible mode/experiment");
    return;
  }
  STATE.config = data.config;
  renderAll();
  const ja = LANG === "ja";
  showToast(ja ? `${selM.value.toUpperCase()} × ${selE.value} を適用しました` : `Applied ${selM.value} × ${selE.value}`);
}

function syncQuickGridSelectors() {
  const ja = LANG === "ja";
  const ag = String(STATE.config.grid?.atmos_grid_mode || "c").toLowerCase();
  const og = String(STATE.config.forcing?.ocean_grid_mode || "c").toLowerCase();
  const elAg = document.getElementById("sel-quick-atmos-grid");
  const elOg = document.getElementById("sel-quick-ocean-grid");
  const lbAg = document.getElementById("lbl-quick-atmos-grid");
  const lbOg = document.getElementById("lbl-quick-ocean-grid");
  if (lbAg) lbAg.textContent = ja ? "大気水平グリッド" : "Atmospheric Grid";
  if (lbOg) lbOg.textContent = ja ? "海洋水平グリッド (3D OGCM)" : "Ocean Grid (3D OGCM)";
  if (elAg) {
    elAg.innerHTML = [
      ["c", ja ? "C-grid (Voronoi TRiSK 標準)" : "C-grid (Voronoi TRiSK)"],
      ["a", ja ? "A-grid (3D接デカルト + Rhie-Chow)" : "A-grid (3D Tangent + Rhie-Chow)"],
      ["ac", ja ? "A–C grid (Helmholtz結合・TRiSK無)" : "A–C grid (Helmholtz-coupled)"],
    ].map(([v, t]) => `<option value="${v}" ${ag===v?"selected":""}>${t}</option>`).join("");
  }
  if (elOg) {
    elOg.innerHTML = [
      ["c", ja ? "C-grid (Voronoi TRiSK 標準)" : "C-grid (Voronoi TRiSK)"],
      ["b", ja ? "B-grid (双対頂点3D + Rhie-Chow)" : "B-grid (Dual-Vertex 3D + Rhie-Chow)"],
      ["bc", ja ? "B–C grid (Helmholtz結合・TRiSK無)" : "B–C grid (Helmholtz-coupled)"],
    ].map(([v, t]) => `<option value="${v}" ${og===v?"selected":""}>${t}</option>`).join("");
  }
}

function _formatGridScaleKm(dxKm) {
  if (dxKm < 1.0) return `${(dxKm * 1000.0).toFixed(0)} m`;
  if (dxKm < 10.0) return `${dxKm.toFixed(2)} km`;
  return `${Math.round(dxKm)} km`;
}

function _fmtDurationSec(sec) {
  if (sec < 120) return `${Math.round(sec)} s`;
  if (sec < 7200) return `${Math.round(sec)} s (${(sec / 60).toFixed(0)} min)`;
  return `${Math.round(sec)} s (${(sec / 3600).toFixed(1)} h)`;
}

function syncQuickOceanTimeUI() {
  const ja = LANG === "ja";
  const dtHost = Math.max(1.0, Number(STATE.config.grid?.dt_host ?? 720.0));
  const oStride = Math.max(1, Math.round(Number(STATE.config.forcing?.ocean_stride ?? 4)));
  const bStride = Math.max(1, Math.round(Number(STATE.config.forcing?.ocean_bgc_stride ?? 2)));
  const qOcn = document.getElementById("inp-quick-ocean-stride");
  const qBgc = document.getElementById("inp-quick-ocean-bgc-stride");
  const tOcn = document.getElementById("inp-forcing-ocean_stride");
  const tBgc = document.getElementById("inp-forcing-ocean_bgc_stride");
  const lbOcn = document.getElementById("lbl-quick-ocean-stride");
  const lbBgc = document.getElementById("lbl-quick-ocean-bgc-stride");
  const iOcn = document.getElementById("quick-dt-ocn-info");
  const iBgc = document.getElementById("quick-dt-bgc-info");
  if (qOcn) qOcn.value = oStride;
  if (qBgc) qBgc.value = bStride;
  if (tOcn) tOcn.value = oStride;
  if (tBgc) tBgc.value = bStride;
  if (lbOcn) lbOcn.textContent = ja ? "海洋タイムステップ倍率" : "Ocean Stride";
  if (lbBgc) lbBgc.textContent = ja ? "海洋BGC間隔 [OGCM]" : "BGC Stride [OGCM]";
  const dtOcn = dtHost * oStride;
  const dtBgc = dtOcn * bStride;
  if (iOcn) iOcn.textContent = `Δt_ocn = ${_fmtDurationSec(dtOcn)}`;
  if (iBgc) iBgc.textContent = `Δt_bgc = ${_fmtDurationSec(dtBgc)}`;
}

function _syncOceanGlevelUI() {
  const g = Math.max(0, Math.min(15, Math.round(STATE.config.grid?.glevel ?? 3)));
  const og = Math.max(0, Math.min(15, Math.round(STATE.config.forcing?.ocean_glevel ?? 0)));
  const rng = document.getElementById("rng-ocean-glevel");
  const inp = document.getElementById("inp-forcing-ocean_glevel");
  const info = document.getElementById("ocean-glevel-info");
  if (rng) rng.value = og;
  if (inp) inp.value = og;
  if (info) {
    const ogEff = og > 0 ? og : g;
    const nOcn = 10 * Math.pow(4, ogEff) + 2;
    const dxKm = Math.sqrt(510064472.0 / nOcn);
    const tag = og === 0 ? (LANG === "ja" ? `大気同期 G${ogEff}` : `Matched G${ogEff}`) : `G${ogEff}`;
    info.textContent = `${tag} (${nOcn.toLocaleString()} cells, Δx≈${_formatGridScaleKm(dxKm)})`;
  }
}

function resolveCrmSfcTileGridJS(ny, nx, req) {
  const nyI = Math.max(1, Math.round(ny || 1));
  const nxI = Math.max(1, Math.round(nx || 1));
  const nCrm = nyI * nxI;
  const reqI = Math.round(req ?? 0);
  if (reqI <= 0 || reqI >= nCrm) return [nyI, nxI];
  const divY = [], divX = [];
  for (let d = 1; d <= nyI; d++) if (nyI % d === 0) divY.push(d);
  for (let d = 1; d <= nxI; d++) if (nxI % d === 0) divX.push(d);
  let best = [1, 1], bestKey = null;
  const targetY = nyI * Math.sqrt(reqI / nCrm);
  for (const dy of divY) {
    for (const dx of divX) {
      const prod = dy * dx;
      if (prod > reqI) continue;
      const by = nyI / dy, bx = nxI / dx;
      const key = [-prod, Math.abs(Math.log(by / bx)), Math.abs(dy - targetY)];
      if (!bestKey || key[0] < bestKey[0] || (key[0] === bestKey[0] && (key[1] < bestKey[1] || (key[1] === bestKey[1] && key[2] < bestKey[2])))) {
        bestKey = key;
        best = [dy, dx];
      }
    }
  }
  return best;
}

function getExecutionKind() {
  const om = String(STATE.config.forcing?.ocean_mode || "ogcm_3d").trim().toLowerCase();
  if (om === "prescribed_sst") return "agcm";
  if (om === "ogcm_only") return "ogcm";
  return "coupled";
}

function setExecutionKind(kind) {
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  if (kind === "agcm") {
    f.ocean_mode = "prescribed_sst";
  } else if (kind === "ogcm") {
    f.ocean_mode = "ogcm_only";
    f.enable_crm_self_distill = false;
    f.enable_rad_self_distill = false;
  } else {
    const cur = String(f.ocean_mode || "ogcm_3d").trim().toLowerCase();
    if (cur !== "ogcm_3d" && cur !== "ekman_sw") f.ocean_mode = "ogcm_3d";
  }
  renderAll();
  autoTuneChunks(true);
}

function _detectBoundarySrcKind(pathVal) {
  const p = String(pathVal || "").trim();
  if (!p) return "analytic";
  const pl = p.toLowerCase();
  if (pl.endsWith(".npz")) return "npz";
  if (pl.includes("hadisst")) return "hadisst";
  return "aoba_zarr";
}

function _applyBoundarySrcSelect(fieldKey, kind) {
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  const dirs = MON.discoveredDirs || [];
  if (kind === "analytic") {
    f[fieldKey] = "";
  } else if (kind === "aoba_zarr") {
    if (!String(f[fieldKey] || "").trim() || String(f[fieldKey]).toLowerCase().endsWith(".npz") || String(f[fieldKey]).toLowerCase().includes("hadisst")) {
      f[fieldKey] = dirs.length ? dirs[0] : (MON.outDir || "aoba_outputs/PROD_AG6_PI_CTRL");
    }
  } else if (kind === "hadisst") {
    if (!String(f[fieldKey] || "").toLowerCase().includes("hadisst")) f[fieldKey] = "data/hadisst1";
  } else if (kind === "npz") {
    if (!String(f[fieldKey] || "").toLowerCase().endsWith(".npz")) f[fieldKey] = "path/to/forcing.npz";
  }
  renderAll();
}

function renderExecBoundaryDetail() {
  const el = document.getElementById("exec-boundary-detail");
  if (!el || !STATE.config?.forcing) return;
  const ja = LANG === "ja";
  const f = STATE.config.forcing;
  const kind = getExecutionKind();
  const dirs = MON.discoveredDirs || [];
  const esc = (s) => String(s || "").replace(/"/g, "&quot;");

  if (kind === "coupled") {
    const om = String(f.ocean_mode || "ogcm_3d").toLowerCase();
    el.innerHTML = `<div style="display:grid; grid-template-columns:1.2fr 1.8fr; gap:12px; align-items:center;">
      <div>
        <div class="field-label" style="margin-bottom:4px;">${ja ? "結合海洋モデル選択" : "Coupled Ocean Physics"}</div>
        <select style="width:100%;" onchange="setKey('forcing','ocean_mode',this.value)">
          <option value="ogcm_3d" ${om==="ogcm_3d"?"selected":""}>ogcm_3d (${ja?"3次元多層 OGCM + 海氷EVP + BGC":"3D multi-layer OGCM + EVP ice + BGC"})</option>
          <option value="ekman_sw" ${om==="ekman_sw"?"selected":""}>ekman_sw (${ja?"高速 1.5層 浅水エクマン海洋":"Fast 1.5-layer Ekman shallow-water"})</option>
        </select>
      </div>
      <div class="field-desc" style="color:#cbd5e1;">
        ${ja
          ? "🌍 <strong>双方向大気–海洋–海氷–陸面結合モード</strong>です。海面フラックス・降水流出・風応力は各ステップで自動交換されます（SST や大気外力の処方は不要）。"
          : "🌍 <strong>Interactive Atmosphere–Ocean–Ice–Land Coupled Mode</strong>. Air–sea heat, water, salt, and momentum fluxes are exchanged internally with zero prescribed SST/atmospheric maps."}
      </div>
    </div>`;
  } else if (kind === "agcm") {
    const curPath = String(f.amip_sst_path || "");
    const srcKind = window._agcmUiKind || _detectBoundarySrcKind(curPath);
    const runOpts = dirs.map(d => `<option value="${esc(d)}" ${curPath===d?"selected":""}>${esc(d)}</option>`).join("");
    const offK = Number(f.amip_sst_offset_k ?? 0.0);
    el.innerHTML = `<div style="display:grid; grid-template-columns:1fr 1.6fr 1fr; gap:12px; align-items:end;">
      <div>
        <div class="field-label" style="margin-bottom:4px;">${ja ? "AGCM 海洋境界データ種別" : "AGCM SST/Sea-Ice Source"}</div>
        <select id="sel-agcm-source-kind" style="width:100%;" onchange="window._agcmUiKind=this.value;_applyBoundarySrcSelect('amip_sst_path',this.value)">
          <option value="analytic" ${srcKind==="analytic"?"selected":""}>${ja?"解析的季節気候値 (外部ファイル不要)":"Analytic Seasonal Climatology"}</option>
          <option value="aoba_zarr" ${srcKind==="aoba_zarr"?"selected":""}>${ja?"既存 AOBA 結合ラン出力 (monthly.zarr)":"Existing AOBA Run Output (monthly.zarr)"}</option>
          <option value="hadisst" ${srcKind==="hadisst"?"selected":""}>${ja?"HadISST1 ディレクトリ (1×1°)":"HadISST1 Directory (1×1°)"}</option>
          <option value="npz" ${srcKind==="npz"?"selected":""}>${ja?"カスタム格子ファイル (.npz)":"Custom Gridded File (.npz)"}</option>
        </select>
      </div>
      <div>
        <div class="field-label" style="margin-bottom:4px;"><code>amip_sst_path</code> <span class="field-desc">${ja?"境界ソース指定":"Path / Run Dir"}</span></div>
        ${srcKind === "aoba_zarr" && dirs.length > 0 ? `<select id="sel-agcm-zarr-run" style="width:100%; margin-bottom:5px;" onchange="setKey('forcing','amip_sst_path',this.value)"><option value="">-- ${ja?"既存ランを選択":"Pick existing run"} --</option>${runOpts}</select>` : ""}
        <input type="text" style="width:100%;" value="${esc(curPath)}" placeholder="${ja?"空欄で解析気候値 / パス入力":"Blank = analytic / path or run dir"}" onchange="window._agcmUiKind=_detectBoundarySrcKind(this.value);setKey('forcing','amip_sst_path',this.value)" />
      </div>
      <div>
        <div class="field-label" style="margin-bottom:4px;"><code>amip_sst_offset_k</code> <span class="field-desc">${ja?"一律 SST 摂動 [K]":"Uniform SST ΔT [K]"}</span></div>
        <div style="display:flex; gap:5px; align-items:center;">
          <input type="number" step="0.5" style="width:80px;" value="${offK}" onchange="setKey('forcing','amip_sst_offset_k',parseFloat(this.value)||0)" />
          <button type="button" class="preset-btn ${Math.abs(offK)<1e-6?"active":""}" style="padding:4px 7px; font-size:11px;" onclick="setKey('forcing','amip_sst_offset_k',0)">0K</button>
          <button type="button" class="preset-btn ${Math.abs(offK-4)<1e-6?"active":""}" style="padding:4px 7px; font-size:11px;" onclick="setKey('forcing','amip_sst_offset_k',4)">+4K</button>
          <button type="button" class="preset-btn ${Math.abs(offK+2)<1e-6?"active":""}" style="padding:4px 7px; font-size:11px;" onclick="setKey('forcing','amip_sst_offset_k',-2)">-2K</button>
        </div>
      </div>
    </div>`;
  } else {
    const curPath = String(f.ogcm_forcing_path || "");
    const srcKind = window._ogcmUiKind || (curPath ? (_detectBoundarySrcKind(curPath) === "npz" ? "npz" : "aoba_zarr") : "analytic");
    const runOpts = dirs.map(d => `<option value="${esc(d)}" ${curPath===d?"selected":""}>${esc(d)}</option>`).join("");
    const tauDays = Number(f.ogcm_sss_restore_days ?? 30.0);
    el.innerHTML = `<div style="display:grid; grid-template-columns:1fr 1.6fr 1fr; gap:12px; align-items:end;">
      <div>
        <div class="field-label" style="margin-bottom:4px;">${ja ? "OGCM 大気境界外力種別" : "OGCM Air Forcing Source"}</div>
        <select id="sel-ogcm-source-kind" style="width:100%;" onchange="window._ogcmUiKind=this.value;_applyBoundarySrcSelect('ogcm_forcing_path',this.value)">
          <option value="analytic" ${srcKind==="analytic"?"selected":""}>${ja?"解析的季節海上大気 (OMIP型・地図不要)":"Analytic Seasonal OMIP (Map-free)"}</option>
          <option value="aoba_zarr" ${srcKind==="aoba_zarr"?"selected":""}>${ja?"既存 AOBA ラン出力 (monthly.zarr)":"Existing AOBA Run Output (monthly.zarr)"}</option>
          <option value="npz" ${srcKind==="npz"?"selected":""}>${ja?"外部大気強制ファイル (.npz: CORE/JRA等)":"Custom Gridded Air File (.npz)"}</option>
        </select>
      </div>
      <div>
        <div class="field-label" style="margin-bottom:4px;"><code>ogcm_forcing_path</code> <span class="field-desc">${ja?"境界外力ソース":"Forcing Path / Run Dir"}</span></div>
        ${srcKind === "aoba_zarr" && dirs.length > 0 ? `<select id="sel-ogcm-zarr-run" style="width:100%; margin-bottom:5px;" onchange="setKey('forcing','ogcm_forcing_path',this.value)"><option value="">-- ${ja?"既存ランを選択":"Pick existing run"} --</option>${runOpts}</select>` : ""}
        <input type="text" style="width:100%;" value="${esc(curPath)}" placeholder="${ja?"空欄で解析OMIP大気 / パス入力":"Blank = analytic / path or run dir"}" onchange="window._ogcmUiKind=(this.value.trim()?(_detectBoundarySrcKind(this.value)==='npz'?'npz':'aoba_zarr'):'analytic');setKey('forcing','ogcm_forcing_path',this.value)" />
      </div>
      <div>
        <div class="field-label" style="margin-bottom:4px;"><code>ogcm_sss_restore_days</code> <span class="field-desc">${ja?"SSS 緩和時定数 [日]":"SSS Restoring τ [d]"}</span></div>
        <div style="display:flex; gap:5px; align-items:center;">
          <input type="number" step="5" min="0" style="width:76px;" value="${tauDays}" onchange="setKey('forcing','ogcm_sss_restore_days',parseFloat(this.value)||0)" />
          <button type="button" class="preset-btn ${tauDays<=0?"active":""}" style="padding:4px 7px; font-size:11px;" onclick="setKey('forcing','ogcm_sss_restore_days',0)">OFF</button>
          <button type="button" class="preset-btn ${Math.abs(tauDays-30)<1e-6?"active":""}" style="padding:4px 7px; font-size:11px;" onclick="setKey('forcing','ogcm_sss_restore_days',30)">30d</button>
          <button type="button" class="preset-btn ${Math.abs(tauDays-60)<1e-6?"active":""}" style="padding:4px 7px; font-size:11px;" onclick="setKey('forcing','ogcm_sss_restore_days',60)">60d</button>
        </div>
      </div>
    </div>`;
  }
}

function syncExecutionModeUI() {
  const ja = LANG === "ja";
  const kind = getExecutionKind();
  const f = STATE.config.forcing || {};
  document.querySelectorAll(".mode-seg-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-exec-kind") === kind);
  });
  const tab1Sum = document.getElementById("tab1-mode-summary");
  if (tab1Sum) {
    if (kind === "agcm") {
      const p = String(f.amip_sst_path || "").trim();
      const off = Number(f.amip_sst_offset_k ?? 0);
      tab1Sum.textContent = ja
        ? `☁️ AGCM 単体: 3D海洋OGCMは停止中 · 境界SST=${p || "解析季節気候値"}${off ? ` (ΔSST=${off>0?"+":""}${off}K)` : ""}`
        : `☁️ AGCM Mode: 3D OGCM inactive · SST=${p || "analytic seasonal"}${off ? ` (ΔSST=${off>0?"+":""}${off}K)` : ""}`;
    } else if (kind === "ogcm") {
      const p = String(f.ogcm_forcing_path || "").trim();
      const tau = Number(f.ogcm_sss_restore_days ?? 30);
      tab1Sum.textContent = ja
        ? `🌊 OGCM 単体: 大気3D力学・CRM・放射・陸面をスキップし、海洋+海氷+BGCのみ積分 · 外力=${p || "解析OMIP"} / SSS緩和=${tau>0?tau+"日":"OFF"}`
        : `🌊 OGCM Mode: Atmos 3D/CRM/Rad/Land bypassed; stepping Ocean+Ice+BGC · Air=${p || "analytic OMIP"} / SSS τ=${tau>0?tau+"d":"OFF"}`;
    } else {
      const om = String(f.ocean_mode || "ogcm_3d");
      tab1Sum.textContent = ja
        ? `🌍 大気海洋結合: 全ドメイン双方向結合 (${om})`
        : `🌍 Coupled ESM: Full interactive coupling (${om})`;
    }
  }
  const dimOcn = (kind === "agcm");
  const dimAtm = (kind === "ogcm");
  ["grp-ocean-glevel", "grp-ocean-grid", "grp-ocean-strides"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("dimmed-group", dimOcn);
  });
  ["grp-sp-mode", "crm-sfc-share-panel", "grp-atmos-grid"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("dimmed-group", dimAtm);
  });
  renderExecBoundaryDetail();
}

function setQuickCrmSfcShareMode(mode) {
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  const g = STATE.config.grid || {};
  const ny = Math.max(1, Math.round(g.crm_ny ?? 1));
  const nx = Math.max(1, Math.round(g.crm_nx ?? 1));
  const nCrm = ny * nx;
  if (mode === "uniform_1") {
    f.crm_sfc_tiles = 1;
  } else if (mode === "one_to_one") {
    f.crm_sfc_tiles = 0;
  } else {
    f.crm_sfc_tiles = (ny > 1 && nx > 1)
      ? Math.min(nCrm, 4)
      : Math.min(nCrm, Math.max(2, Math.min(8, nCrm >= 8 ? 8 : Math.max(2, Math.floor(nCrm / 2)))));
  }
  renderAll();
  autoTuneChunks(true);
}

function syncQuickCrmShareUI() {
  const ja = LANG === "ja";
  const g = STATE.config.grid || {};
  const f = STATE.config.forcing || {};
  const spOn = Boolean(f.enable_superparam ?? true);
  const ny = spOn ? Math.max(1, Math.round(g.crm_ny ?? 1)) : 1;
  const nx = spOn ? Math.max(1, Math.round(g.crm_nx ?? 1)) : 1;
  const nCrm = ny * nx;
  const rawReq = Math.max(0, Math.round(f.crm_sfc_tiles ?? 4));
  const [nyT, nxT] = resolveCrmSfcTileGridJS(ny, nx, rawReq);
  const nTiles = nyT * nxT;
  const colsPerTile = Math.max(1, Math.round(nCrm / Math.max(nTiles, 1)));

  const lb = document.getElementById("lbl-quick-crm-share");
  if (lb) lb.textContent = ja ? "CRM大気カラム・陸面共有設定 (MAML)" : "CRM Column – Land Surface Sharing";
  const lTopo = document.getElementById("lbl-quick-maml-topo");
  if (lTopo) lTopo.textContent = ja ? "MAML サブグリッド地形・日射斜度補正" : "MAML Subgrid Orography & Slope Rad";
  const lWet = document.getElementById("lbl-quick-maml-wet");
  if (lWet) lWet.textContent = ja ? "MAML 氾濫原・湿地タイル" : "MAML Floodplain & Wetland Tiles";
  const cTopo = document.getElementById("chk-quick-maml-topo");
  if (cTopo) cTopo.checked = Boolean(f.enable_maml_subgrid_topo ?? true);
  const cWet = document.getElementById("chk-quick-maml-wet");
  if (cWet) cWet.checked = Boolean(f.enable_maml_wetlands_lakes ?? true);

  const shareMode = (nCrm === 1 || nTiles === 1)
    ? "uniform_1"
    : ((rawReq === 0 || nTiles >= nCrm) ? "one_to_one" : "block_maml");
  const sMode = document.getElementById("sel-quick-crm-sfc-share");
  if (sMode) {
    sMode.innerHTML = [
      ["uniform_1", ja ? "単一陸面を全CRMで共有 (1タイル = 1)" : "Single Shared Land Surface (1 tile)"],
      ["block_maml", ja ? "ブロック共有 MAML (複数CRM/タイル)" : "Block-Shared MAML Tiles"],
      ["one_to_one", ja ? "1:1 個別結合 (各CRMに独立陸面 = 0)" : "1:1 Dedicated Land per CRM (0)"],
    ].map(([v, txt]) => `<option value="${v}" ${shareMode===v?"selected":""}>${txt}</option>`).join("");
  }

  const divProducts = new Map();
  for (let dy = 1; dy <= ny; dy++) {
    if (ny % dy !== 0) continue;
    for (let dx = 1; dx <= nx; dx++) {
      if (nx % dx !== 0) continue;
      const p = dy * dx;
      if (!divProducts.has(p)) divProducts.set(p, [dy, dx]);
    }
  }
  const sortedProds = Array.from(divProducts.keys()).sort((a, b) => a - b);
  const sCnt = document.getElementById("sel-quick-crm-sfc-count");
  if (sCnt) {
    sCnt.innerHTML = sortedProds.map(p => {
      const [dy, dx] = divProducts.get(p);
      const val = (p === nCrm && rawReq === 0) ? 0 : p;
      const cpt = Math.round(nCrm / p);
      const sel = (val === rawReq || (rawReq > 0 && p === nTiles && !(rawReq === 0 && p === nCrm))) ? "selected" : "";
      const label = p === 1
        ? (ja ? `1 タイル (${nCrm} CRM共有)` : `1 tile (all ${nCrm} CRM)`)
        : `${dx}×${dy} = ${p} (${cpt} CRM/${ja?"タイル":"tile"})`;
      return `<option value="${val}" ${sel}>${label}</option>`;
    }).join("");
  }
  const nInp = document.getElementById("inp-quick-crm-sfc-tiles");
  if (nInp) nInp.value = rawReq;

  const info = document.getElementById("crm-sfc-share-info");
  if (info) {
    const crmDxKm = Number(g.crm_dx ?? 2000) / 1000.0;
    const wTileKm = (nx / nxT) * crmDxKm;
    const hTileKm = (ny / nyT) * crmDxKm;
    info.textContent = nTiles === 1
      ? (ja ? `1×1 均一陸面 (${nCrm} CRM共有)` : `1×1 single land (${nCrm} CRM shared)`)
      : `${nxT}×${nyT} = ${nTiles} (${colsPerTile} CRM/tile · ${wTileKm.toFixed(0)}×${hTileKm.toFixed(0)} km)`;
  }
}

function renderAll() {
  const g = Math.max(0, Math.min(15, Math.round(STATE.config.grid?.glevel ?? 3)));
  document.getElementById("rng-glevel").value = g;
  document.getElementById("inp-grid-glevel").value = g;
  _syncOceanGlevelUI();
  syncExecutionModeUI();
  syncQuickSPModeUI();
  syncQuickCrmShareUI();
  syncQuickGridSelectors();
  renderSectionContainer("grid", "grid-fields", ["glevel", "atmos_grid_mode"]);
  const bgcDetEl = document.getElementById("bgc-detail-fields");
  if (bgcDetEl && STATE.config.forcing) {
    bgcDetEl.innerHTML = BGC_DETAIL_KEYS
      .filter(k => Object.prototype.hasOwnProperty.call(STATE.config.forcing, k))
      .map(k => buildFieldRow("forcing", k, []))
      .join("");
  }
  renderSectionContainer("forcing", "forcing-fields");
  renderSectionContainer("icesheet", "icesheet-fields");
  renderSectionContainer("socioecon", "socioecon-fields");
  syncHesmConfigUI();
  renderHesmMonitor();
  renderSectionContainer("output", "output-fields");
  syncQuickOceanTimeUI();
  renderSectionButtons();
  renderRegistrySection();
  updateBadgesAndDiagrams();
}

function updateBadgesAndDiagrams() {
  const n = countModified();
  document.getElementById("mod-count").textContent = n;
  document.getElementById("mod-pill").classList.toggle("modified", n > 0);
  const g = Math.max(0, Math.min(15, Math.round(STATE.config.grid?.glevel ?? 3)));
  document.getElementById("rng-glevel").value = g;
  document.getElementById("inp-grid-glevel").value = g;
  _syncOceanGlevelUI();
  syncExecutionModeUI();
  syncQuickSPModeUI();
  syncQuickCrmShareUI();
  syncQuickGridSelectors();
  syncQuickOceanTimeUI();
  syncPresetActiveStates();
  drawGridCanvas();
  drawIceCanvas();
  drawCO2Canvas();
  updateOutputEstimates();
  updateRunCmd();
}

function isBgcEnabled() {
  const f = STATE.config?.forcing || {};
  return Boolean(f.enable_ocean_bgc && f.enable_land_carbon);
}

function setBgcEnabled(on) {
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  const en = Boolean(on);
  f.enable_ocean_bgc = en;
  f.enable_ocean_o2_omz = en;
  f.enable_land_carbon = en;
  f.enable_land_nitrogen = en;
  f.enable_bgc_fe_lnox_coupling = en;
  let revertedCo2 = false;
  if (!en) {
    f.enable_prognostic_ch4_n2o = false;
    f.enable_co2_3d_transport = false;
    if (f.co2_mode === "prognostic") {
      f.co2_mode = "constant";
      f.co2_emissions_csv_path = "";
      f.co2_anthro_pgc_yr = 0.0;
      revertedCo2 = true;
    }
  }
  renderAll();
  if (revertedCo2) {
    showToast(
      LANG === "ja"
        ? "BGC OFF: 排出量駆動シナリオは BGC ON が必要なため定数 CO₂ モードへ切替えました"
        : "BGC OFF: switched prognostic CO₂ to constant mode (emissions-driven runs require BGC ON)"
    );
  } else {
    showToast(
      en
        ? (LANG === "ja" ? "物質循環 BGC を ON にしました（排出量駆動シナリオ有効）" : "Biogeochemistry BGC ON (emissions-driven scenarios enabled)")
        : (LANG === "ja" ? "物質循環 BGC を OFF にしました（生物物理・植生は維持）" : "Biogeochemistry BGC OFF (biogeophysics remains active)")
    );
  }
}

function detectActiveResolutionPreset() {
  const g = STATE.config?.grid || {};
  const f = STATE.config?.forcing || {};
  const gl = Number(g.glevel ?? 6);
  const ogl = Number(f.ocean_glevel ?? 0) > 0 ? Number(f.ocean_glevel) : gl;
  const nz = Number(g.nz ?? 64);
  const onz = Number(f.ocean_nz ?? 64);
  const sp = Boolean(f.enable_superparam ?? true);
  if (!sp || (Number(g.crm_nx ?? 24) <= 1 && Number(g.crm_ny ?? 24) <= 1)) return "gcrm";
  if (gl === 4 && ogl === 4 && nz <= 28 && onz <= 20) return "edu_light";
  if (gl === 6 && ogl === 7 && nz === 64) return "ag6_og7_ossp";
  if (gl === 5 && ogl === 5 && nz === 64) return "ag5_og5_ossp";
  if (gl === 4 && ogl === 7 && nz === 64) return "ag4_og7_spinup";
  return "";
}

function detectActiveScenarioPreset() {
  const f = STATE.config?.forcing || {};
  const ic = STATE.config?.icesheet || {};
  const pl = String(f.planet_preset || "earth").toLowerCase();
  if (pl === "pangaea") return "pangaea";
  if (pl === "snowball_earth") return "snowball";
  if (pl === "aquaplanet") return "aquaplanet";
  if (pl === "trappist1e") return "trappist1e";
  const cmode = String(f.co2_mode || "constant").toLowerCase();
  const csc = String(f.co2_scenario || "").toLowerCase();
  const cpp = Number(f.co2_ppmv ?? 284.3);
  const obl = Number(f.obliquity_deg ?? 23.459);
  const emCsv = String(f.co2_emissions_csv_path || "").toLowerCase();
  if (cmode === "prognostic") {
    if (emCsv.includes("esm_hist")) return "esm_hist";
    if (emCsv.includes("esm_ssp119")) return "esm_ssp119";
    if (emCsv.includes("esm_ssp126")) return "esm_ssp126";
    if (emCsv.includes("esm_ssp245")) return "esm_ssp245";
    if (emCsv.includes("esm_ssp370")) return "esm_ssp370";
    if (emCsv.includes("esm_ssp585")) return "esm_ssp585";
    if (Math.abs(cpp - 284.3) < 2.0 && Number(f.co2_anthro_pgc_yr ?? 0) === 0) return "esm_picontrol";
    if (cpp >= 350.0 && Number(f.co2_anthro_pgc_yr ?? 0) === 0 && !emCsv) return "esm_zec";
    return "";
  }
  if (cmode === "1pct_co2") return "1pctco2";
  if (cmode === "scenario") {
    if (csc.includes("ssp119")) return "ssp119";
    if (csc.includes("ssp126")) return "ssp126";
    if (csc.includes("ssp245")) return "ssp245";
    if (csc.includes("ssp370")) return "ssp370";
    if (csc.includes("ssp585")) return "ssp585";
    if (csc.includes("hist")) return "historical";
    return "";
  }
  if (Math.abs(obl - 24.105) < 0.05 && Math.abs(cpp - 264.4) < 5.0) return "green_sahara_6ka";
  if ((Math.abs(obl - 22.95) < 0.1 || Boolean(ic.enable_dynamic_icesheet)) && cpp <= 200.0) return "lgm";
  if (cpp > 900.0) return "abrupt4xco2";
  if (Math.abs(cpp - 284.3) < 2.0) return "picontrol";
  return "";
}

function syncPresetActiveStates() {
  const ja = LANG === "ja";
  const resKey = detectActiveResolutionPreset();
  document.querySelectorAll("[data-res-preset]").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-res-preset") === resKey);
  });

  const bgcOn = isBgcEnabled();
  document.querySelectorAll("[data-bgc-state]").forEach(btn => {
    const want = btn.getAttribute("data-bgc-state") === "on";
    btn.classList.toggle("active", want === bgcOn);
  });
  const bgcText = bgcOn
    ? (ja ? "ON（海洋BGC・陸域C/N・Fe/LNOx結合・排出量駆動有効）" : "ON (Ocean BGC, Land C/N, Fe/LNOx & emissions-driven enabled)")
    : (ja ? "OFF（高速モード・植生生物物理のみ・排出量駆動無効）" : "OFF (Fast mode; land biophysics only; emissions-driven disabled)");
  const bgcStatusEl = document.getElementById("tab1-bgc-status");
  if (bgcStatusEl) bgcStatusEl.textContent = bgcText;
  const emisHintEl = document.getElementById("tab2-emis-hint");
  if (emisHintEl) {
    emisHintEl.textContent = bgcOn
      ? (ja ? "BGC ON のため選択可" : "Unlocked (BGC ON)")
      : (ja ? "タブ1「物質循環 BGC」を ON にすると選択可" : "Enable BGC ON in Tab 1 to unlock");
  }

  const scenKey = detectActiveScenarioPreset();
  document.querySelectorAll("[data-scen-preset]").forEach(btn => {
    const isEmis = btn.getAttribute("data-emis-driven") === "1";
    btn.disabled = isEmis && !bgcOn;
    if (isEmis && !bgcOn) {
      btn.title = ja ? "排出量駆動シナリオを使うには BGC ON にしてください" : "Enable BGC ON to use emissions-driven scenarios";
    } else {
      btn.title = "";
    }
    btn.classList.toggle("active", (!btn.disabled) && (btn.getAttribute("data-scen-preset") === scenKey));
  });
}

function applyResolutionPreset(kind) {
  const g = STATE.config.grid || (STATE.config.grid = {});
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  const os = STATE.config.ossp || (STATE.config.ossp = {});
  if (kind === "ag6_og7_ossp" || kind === "ag6_og7") {
    Object.assign(g, {
      glevel: 6, atmos_grid_mode: "ac", nz: 64, z_top: 90000.0, dz_min: 60.0, z_sponge_base: 78000.0, tau_sponge_min: 3600.0,
      crm_nx: 24, crm_ny: 24, crm_dx: 1250.0, dt_host: 720.0, n_crm_dyn_substeps: 16, rad_stride: 5,
      enable_fp16_fast_dynamics: true, chem_fct_stride: 2,
    });
    Object.assign(f, {
      ocean_glevel: 7, ocean_nz: 64, ocean_grid_mode: "bc", ocean_stride: 4, ocean_bgc_stride: 2, h_ml_ocean: 10.0,
      crm_sfc_tiles: 4, enable_superparam: true, enable_crm_self_distill: true, enable_rad_self_distill: true, crm_distill_stride: 1280,
      enable_nonoro_gwd: true, enable_red_sprites: true,
    });
    Object.assign(os, { enable_async_teacher_crm: true, async_teacher_stride: 2 });
    showToast(LANG === "ja" ? "解像度プリセット AG6 OG7 OSSP を適用しました" : "Applied AG6 OG7 OSSP resolution preset");
  } else if (kind === "ag5_og5_ossp") {
    Object.assign(g, {
      glevel: 5, atmos_grid_mode: "ac", nz: 64, z_top: 90000.0, dz_min: 60.0, z_sponge_base: 78000.0, tau_sponge_min: 3600.0,
      crm_nx: 24, crm_ny: 24, crm_dx: 1250.0, dt_host: 720.0, n_crm_dyn_substeps: 16, rad_stride: 5,
      enable_fp16_fast_dynamics: true, chem_fct_stride: 2,
    });
    Object.assign(f, {
      ocean_glevel: 5, ocean_nz: 64, ocean_grid_mode: "bc", ocean_stride: 4, ocean_bgc_stride: 2, h_ml_ocean: 10.0,
      crm_sfc_tiles: 4, enable_superparam: true, enable_crm_self_distill: true, enable_rad_self_distill: true, crm_distill_stride: 320,
      enable_nonoro_gwd: true, enable_red_sprites: true,
    });
    Object.assign(os, { enable_async_teacher_crm: true, async_teacher_stride: 2 });
    showToast(LANG === "ja" ? "解像度プリセット AG5 OG5 OSSP を適用しました" : "Applied AG5 OG5 OSSP resolution preset");
  } else if (kind === "ag4_og7_spinup" || kind === "ag4_og7") {
    Object.assign(g, {
      glevel: 4, atmos_grid_mode: "ac", nz: 64, z_top: 90000.0, dz_min: 60.0, z_sponge_base: 78000.0, tau_sponge_min: 3600.0,
      crm_nx: 24, crm_ny: 24, crm_dx: 1250.0, dt_host: 900.0, n_crm_dyn_substeps: 20, rad_stride: 4,
      enable_fp16_fast_dynamics: true, chem_fct_stride: 2,
    });
    Object.assign(f, {
      ocean_glevel: 7, ocean_nz: 64, ocean_grid_mode: "bc", ocean_stride: 4, ocean_bgc_stride: 2, h_ml_ocean: 10.0,
      crm_sfc_tiles: 4, enable_superparam: true, enable_crm_self_distill: true, enable_rad_self_distill: true, crm_distill_stride: 321,
      enable_nonoro_gwd: true, enable_red_sprites: true,
    });
    Object.assign(os, { enable_async_teacher_crm: true, async_teacher_stride: 2 });
    showToast(LANG === "ja" ? "解像度プリセット AG4 OG7 (海洋スピンアップ) を適用しました" : "Applied AG4 OG7 (Ocean Spin-up) preset");
  } else if (kind === "gcrm") {
    Object.assign(g, {
      glevel: 8, atmos_grid_mode: "ac", nz: 48, z_top: 48000.0, dz_min: 60.0, z_sponge_base: 36000.0,
      crm_nx: 1, crm_ny: 1, crm_dx: 2000.0, dt_host: 90.0, n_crm_dyn_substeps: 1, rad_stride: 10,
    });
    Object.assign(f, {
      ocean_glevel: 8, ocean_nz: 64, ocean_grid_mode: "bc", ocean_stride: 16, ocean_bgc_stride: 2, h_ml_ocean: 10.0,
      crm_sfc_tiles: 1, enable_superparam: false, enable_crm_self_distill: false,
    });
    showToast(LANG === "ja" ? "GCRM (SP OFF・陽的雲解像) を適用しました" : "Applied GCRM (SP OFF · Explicit Cloud-Resolving) preset");
  } else if (kind === "edu_light") {
    Object.assign(g, {
      glevel: 4, atmos_grid_mode: "ac", nz: 24, z_top: 24000.0, dz_min: 75.0, z_sponge_base: 17500.0,
      crm_nx: 4, crm_ny: 1, crm_dx: 2000.0, dt_host: 900.0, n_crm_dyn_substeps: 12, rad_stride: 6,
    });
    Object.assign(f, {
      ocean_glevel: 4, ocean_nz: 12, ocean_grid_mode: "bc", ocean_stride: 4, ocean_bgc_stride: 4, h_ml_ocean: 15.0,
      crm_sfc_tiles: 4, enable_superparam: true, enable_crm_self_distill: true, enable_rad_self_distill: true, crm_distill_stride: 16,
      enable_nonoro_gwd: false, enable_red_sprites: false,
    });
    showToast(LANG === "ja" ? "教育用・軽量プリセット (AG4z24 + OG4z12) を適用しました" : "Applied Educational Lightweight preset (AG4z24 + OG4z12)");
  }
  renderAll();
  autoTuneChunks(true);
}

function applyGridOnlyPreset(kind) {
  applyResolutionPreset(kind);
}

function applyStandaloneOGCMPreset() {
  const g = STATE.config.grid || (STATE.config.grid = {});
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  Object.assign(g, { glevel: 4, dt_host: 900.0 });
  Object.assign(f, {
    ocean_mode: "ogcm_only",
    ocean_glevel: 7,
    ocean_nz: 64,
    ocean_grid_mode: "bc",
    ocean_stride: 4,
    ocean_bgc_stride: 2,
    enable_seaice_evp_itd: true,
    enable_ocean_bgc: true,
    enable_wave_coupling: true,
    ogcm_sss_restore_days: 30.0,
    enable_crm_self_distill: false,
    enable_rad_self_distill: false,
  });
  renderAll();
  autoTuneChunks(true);
  showToast(LANG === "ja" ? "🌊 OGCM 海洋単体テンプレート (OG7z64 + 海氷 + BGC) を適用しました" : "🌊 Applied Standalone OGCM (OG7z64 + Sea Ice + BGC)");
}

function applyGridPreset(g, nx, ny, dx, nz, dt, ztop = 48000, zsp = 36000) {
  Object.assign(STATE.config.grid, { glevel: g, crm_nx: nx, crm_ny: ny, crm_dx: dx, nz: nz, dt_host: dt, z_top: ztop, z_sponge_base: zsp });
  renderAll();
  autoTuneChunks(true);
  showToast(
    LANG === "ja"
      ? `格子プリセット G${g} (${nx}×${ny}, dx=${dx}m, nz=${nz}, top=${ztop/1000}km) を適用しました`
      : `Applied grid preset G${g} (${nx}×${ny}, dx=${dx}m, nz=${nz}, top=${ztop/1000}km)`
  );
}

async function applyFullPreset(name) {
  try {
    const res = await fetch("/api/preset/load?name=" + encodeURIComponent(name));
    const data = await res.json();
    if (!data.ok || !data.config) {
      showToast((LANG === "ja" ? "プリセット読込失敗: " : "Failed to load preset: ") + (data.error || "unknown"));
      return;
    }
    STATE.config = data.config;
    if (data.path) {
      STATE.toml_path = data.path;
      const tp = document.getElementById("toml-path-input");
      if (tp) tp.value = data.path;
    }
    renderAll();
    await autoTuneChunks(true);
    refreshTomlPreview();
    showToast((LANG === "ja" ? "全体テンプレート読込: " : "Loaded full template: ") + (data.label || name));
  } catch (e) {
    showToast(LANG === "ja" ? "プリセット読込通信エラー" : "Network error while loading preset");
  }
}

function applyScenarioPreset(kind) {
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  const ic = STATE.config.icesheet || (STATE.config.icesheet = {});
  const key = String(kind || "").toLowerCase();

  if (key.startsWith("esm_") && !isBgcEnabled()) {
    showToast(LANG === "ja" ? "排出量駆動シナリオを有効にするには先に BGC ON に切り替えてください" : "Turn BGC ON first to select emissions-driven scenarios");
    return;
  }

  // Baseline Earth reset so switching out of paleo/exoplanet restores standard geometry
  f.planet_preset = "earth";
  f.use_earth2014 = true;
  f.use_soil_texture = true;
  f.enable_tidal_lock = false;
  f.omega = 7.292115e-5;
  f.obliquity_deg = 23.459;
  f.eccentricity = 0.016764;
  f.perihelion_deg = 280.33;
  f.solar_constant = 1360.75;
  f.co2_anthro_pgc_yr = 0.0;
  f.co2_emissions_csv_path = "";
  f.enable_co2_3d_transport = false;
  f.volcanic_eruption_year = -1.0;
  f.volcanic_so2_tg = 0.0;
  ic.enable_dynamic_icesheet = false;

  const set1850Base = () => {
    f.co2_mode = "constant"; f.co2_ppmv = 284.3;
    f.ch4_ppmv = 0.80825; f.n2o_ppmv = 0.27302; f.cfc12eq_ppbv = 0.0; f.o3_ecl_ppbv = 0.55;
    f.ghg_mode = "constant"; f.ghg_scenario = "constant_1850";
    f.start_date = "1850-01-01";
    f.enable_lulcc = true; f.lulcc_scenario = "constant_1850";
    f.enable_anthro_aerosols = true; f.anthro_aerosol_scenario = "constant_1850"; f.enable_anthro_ndep = true;
    f.enable_volcanic_aerosols = true; f.volcanic_mode = "cmip7_background";
    f.enable_solar_cycle = false; f.solar_mode = "analytic";
  };

  const auxMap = { ssp119: "ssp119", ssp126: "ssp245", ssp245: "ssp245", ssp370: "ssp245", ssp585: "ssp585" };

  if (key === "picontrol" || key === "pi_1850") {
    set1850Base();
    f.cmip_experiment_id = "piControl"; f.cmip_parent_experiment_id = "piControl";
  } else if (key === "historical") {
    set1850Base();
    f.co2_mode = "scenario"; f.co2_scenario = "obs_historical_noaa";
    f.ghg_mode = "scenario"; f.ghg_scenario = "historical";
    f.lulcc_scenario = "historical"; f.anthro_aerosol_scenario = "historical";
    f.volcanic_mode = "cmip7_historical";
    f.enable_solar_cycle = true; f.solar_mode = "cmip7_historical";
    f.cmip_experiment_id = "historical"; f.cmip_parent_experiment_id = "piControl";
  } else if (key in auxMap) {
    set1850Base();
    const aux = auxMap[key];
    f.co2_mode = "scenario"; f.co2_scenario = "cmip6_" + key;
    f.co2_ppmv = 400.0; f.start_date = "2015-01-01";
    f.ghg_mode = "scenario"; f.ghg_scenario = aux;
    f.lulcc_scenario = aux; f.anthro_aerosol_scenario = aux;
    f.volcanic_mode = "cmip7_historical";
    f.enable_solar_cycle = true; f.solar_mode = "cmip7_historical";
    f.cmip_experiment_id = key; f.cmip_parent_experiment_id = "historical";
  } else if (key === "abrupt4xco2" || key === "4xco2") {
    set1850Base();
    f.co2_ppmv = 1137.2;
    f.cmip_experiment_id = "abrupt-4xCO2"; f.cmip_parent_experiment_id = "piControl";
  } else if (key === "1pctco2") {
    set1850Base();
    f.co2_mode = "1pct_co2"; f.co2_ppmv = 284.3;
    f.cmip_experiment_id = "1pctCO2"; f.cmip_parent_experiment_id = "piControl";
  } else if (key === "green_sahara_6ka") {
    set1850Base();
    f.co2_ppmv = 264.4; f.ch4_ppmv = 0.597; f.n2o_ppmv = 0.262;
    f.obliquity_deg = 24.105; f.eccentricity = 0.018682; f.perihelion_deg = 180.87;
    f.enable_lulcc = false; f.enable_anthro_aerosols = false; f.enable_anthro_ndep = false;
    f.cmip_experiment_id = "midHolocene"; f.cmip_parent_experiment_id = "piControl";
  } else if (key === "lgm") {
    set1850Base();
    f.co2_ppmv = 185.0; f.ch4_ppmv = 0.350; f.n2o_ppmv = 0.200;
    f.obliquity_deg = 22.95; f.eccentricity = 0.018994; f.perihelion_deg = 294.42;
    f.enable_lulcc = false; f.enable_anthro_aerosols = false; f.enable_anthro_ndep = false;
    ic.enable_dynamic_icesheet = true; ic.icesheet_accel_factor = 100.0;
    f.cmip_experiment_id = "lgm"; f.cmip_parent_experiment_id = "piControl";
  } else if (key === "pangaea") {
    set1850Base();
    f.planet_preset = "pangaea"; f.use_earth2014 = false; f.use_soil_texture = false;
    f.co2_ppmv = 1137.2; f.solar_constant = 1333.0; f.obliquity_deg = 23.44; f.eccentricity = 0.0167;
    f.enable_lulcc = false; f.enable_anthro_aerosols = false; f.enable_anthro_ndep = false; f.enable_volcanic_aerosols = false;
    f.cmip_experiment_id = "pangaea-250Ma"; f.cmip_parent_experiment_id = "no parent";
  } else if (key === "snowball") {
    set1850Base();
    f.planet_preset = "snowball_earth"; f.use_soil_texture = false; f.solar_constant = 1280.0; f.co2_ppmv = 100.0;
    f.enable_lulcc = false; f.enable_anthro_aerosols = false; f.enable_anthro_ndep = false;
    f.cmip_experiment_id = "snowball-earth"; f.cmip_parent_experiment_id = "no parent";
  } else if (key === "aquaplanet") {
    set1850Base();
    f.planet_preset = "aquaplanet"; f.use_earth2014 = false; f.use_soil_texture = false;
    f.solar_constant = 1361.0; f.obliquity_deg = 0.0; f.eccentricity = 0.0;
    f.enable_lulcc = false; f.enable_anthro_aerosols = false; f.enable_anthro_ndep = false;
    f.cmip_experiment_id = "aqua"; f.cmip_parent_experiment_id = "no parent";
  } else if (key === "trappist1e") {
    set1850Base();
    f.planet_preset = "trappist1e"; f.use_earth2014 = false; f.use_soil_texture = false; f.enable_tidal_lock = true;
    f.co2_ppmv = 400.0; f.solar_constant = 900.0; f.omega = 1.19e-5; f.obliquity_deg = 0.0; f.eccentricity = 0.0;
    f.enable_lulcc = false; f.enable_anthro_aerosols = false; f.enable_anthro_ndep = false;
    f.cmip_experiment_id = "trappist1e"; f.cmip_parent_experiment_id = "no parent";
  } else if (key === "esm_picontrol") {
    set1850Base();
    f.co2_mode = "prognostic"; f.enable_co2_3d_transport = true; f.co2_ppmv = 284.3;
    f.cmip_experiment_id = "esm-piControl"; f.cmip_parent_experiment_id = "esm-piControl-spinup";
  } else if (key === "esm_hist") {
    set1850Base();
    f.co2_mode = "prognostic"; f.enable_co2_3d_transport = true; f.co2_ppmv = 284.3;
    f.co2_emissions_csv_path = "bundled:esm_hist";
    f.ghg_mode = "scenario"; f.ghg_scenario = "historical";
    f.lulcc_scenario = "historical"; f.anthro_aerosol_scenario = "historical";
    f.volcanic_mode = "cmip7_historical";
    f.enable_solar_cycle = true; f.solar_mode = "cmip7_historical";
    f.cmip_experiment_id = "esm-hist"; f.cmip_parent_experiment_id = "esm-piControl";
  } else if (key.startsWith("esm_ssp")) {
    const sub = key.slice(4);
    const aux = auxMap[sub] || "ssp245";
    set1850Base();
    f.co2_mode = "prognostic"; f.enable_co2_3d_transport = true; f.co2_ppmv = 400.0;
    f.start_date = "2015-01-01";
    f.co2_emissions_csv_path = "bundled:" + key;
    f.ghg_mode = "scenario"; f.ghg_scenario = aux;
    f.lulcc_scenario = aux; f.anthro_aerosol_scenario = aux;
    f.volcanic_mode = "cmip7_historical";
    f.enable_solar_cycle = true; f.solar_mode = "cmip7_historical";
    f.cmip_experiment_id = "esm-" + sub; f.cmip_parent_experiment_id = "esm-hist";
  } else if (key === "esm_zec") {
    set1850Base();
    f.co2_mode = "prognostic"; f.enable_co2_3d_transport = true; f.co2_ppmv = 450.0;
    f.cmip_experiment_id = "esm-1pct-brch-1000PgC"; f.cmip_parent_experiment_id = "esm-piControl";
  } else if (key === "full_esm") {
    set1850Base();
    f.co2_ppmv = 400.0; f.co2_mode = "prognostic"; f.enable_co2_3d_transport = true;
    f.rad_scheme = "rrtmgp"; f.microphysics_scheme = "six_class_2m"; f.o3_mode = "prognostic";
    f.enable_ocean_bgc = true; f.enable_ocean_o2_omz = true; f.enable_land_carbon = true; f.enable_land_nitrogen = true;
    f.enable_lightning = true; f.enable_fire_veg_feedback = true; f.enable_natural_aerosols = true;
    f.enable_aerosol_rad_forcing = true; f.enable_snow_bc_darkening = true; f.enable_bgc_fe_lnox_coupling = true;
    f.enable_bvoc_soa = true; f.enable_prognostic_ch4_n2o = true; f.enable_volcanic_aerosols = true;
    f.enable_solar_cycle = true; f.enable_maml_subgrid_topo = true; f.enable_maml_wetlands_lakes = true;
    f.enable_wave_coupling = true; f.enable_water_isotopes = true;
  } else if (key === "present") {
    set1850Base(); f.co2_ppmv = 400.0; f.solar_constant = 1361.0; f.obliquity_deg = 23.44;
  } else if (key === "half_omega") { f.co2_ppmv = 400.0; f.omega = 7.292115e-5 * 0.5; }
  else if (key === "slow_rot") { f.co2_ppmv = 400.0; f.omega = 7.292115e-5 * 0.25; }

  renderAll();
  showToast(LANG === "ja" ? `シナリオ (${kind}) を適用しました` : `Applied scenario (${kind})`);
}

function applyForcingPreset(kind) {
  applyScenarioPreset(kind);
}

/* --- TAB 1 CANVAS: REAL SCVT VORONOI MESH + CRM + VERTICAL --- */
function b64ToTyped(b64, TypedArr) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TypedArr(bytes.buffer);
}

async function ensureSCVTPreviewMesh(g) {
  if (GRID_VIEW.cache[g] || GRID_VIEW.inflight[g]) return;
  GRID_VIEW.inflight[g] = true;
  try {
    const res = await fetch(`/api/scvt_mesh?glevel=${g}`);
    const data = await res.json();
    if (data && data.ok) {
      GRID_VIEW.cache[g] = {
        glevel: data.glevel,
        nCells: data.n_cells,
        nVerts: data.n_verts,
        nEdges: data.n_edges,
        xyzCell: b64ToTyped(data.xyz_cell_b64, Int16Array),
        xyzVert: b64ToTyped(data.xyz_vert_b64, Int16Array),
        vertsOnCell: b64ToTyped(data.verts_on_cell_b64, Int32Array),
        nVertsOnCell: b64ToTyped(data.n_verts_on_cell_b64, Uint8Array),
        vertsOnEdge: b64ToTyped(data.verts_on_edge_b64, Int32Array),
        surfType: b64ToTyped(data.surf_type_b64, Uint8Array),
      };
      drawGridCanvas();
    }
  } catch (e) {
    /* keep shaded ocean gradient fallback */
  } finally {
    delete GRID_VIEW.inflight[g];
  }
}

function drawGridCanvas() {
  const canvas = document.getElementById("gridCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const cfgG = STATE.config.grid || {};
  const g = Math.max(0, Math.min(15, Math.round(cfgG.glevel ?? 3)));
  const gPreview = Math.min(g, 6);
  const nz = Math.max(4, Math.round(cfgG.nz ?? 32));
  const zTop = Number(cfgG.z_top ?? 24000);
  const dzMin = Number(cfgG.dz_min ?? 60);
  const zSponge = Number(cfgG.z_sponge_base ?? 17500);
  const crmNx = Math.max(1, Math.round(cfgG.crm_nx ?? 8));
  const crmNy = Math.max(1, Math.round(cfgG.crm_ny ?? 1));
  const crmDx = Number(cfgG.crm_dx ?? 4000);

  const R_earth_km = 6371.0;
  const nCell = 10 * Math.pow(4, g) + 2;
  const dxHostKm = Math.sqrt((4 * Math.PI * R_earth_km * R_earth_km) / nCell);
  const spOn = Boolean((STATE.config.forcing || {}).enable_superparam ?? true);
  const crmWKm = (crmNx * crmDx) / 1000.0, crmHKm = (crmNy * crmDx) / 1000.0;
  const totalSubcols = spOn ? (nCell * crmNx * crmNy) : nCell;

  document.getElementById("kpi-ncell").textContent = nCell.toLocaleString();
  document.getElementById("kpi-dx").textContent = _formatGridScaleKm(dxHostKm);
  document.getElementById("kpi-crmw").textContent = spOn ? `${crmWKm.toFixed(0)}×${crmHKm.toFixed(0)} km` : "SP OFF (GCRM)";
  document.getElementById("kpi-subcols").textContent = totalSubcols.toLocaleString();
  document.getElementById("kpi-pts").textContent = (totalSubcols * nz).toLocaleString();

  const cx = 185, cy = 224, rad = 148;
  // Ocean background sphere with limb gradient
  const grad = ctx.createRadialGradient(cx - 42, cy - 48, 25, cx, cy, rad);
  grad.addColorStop(0, "#173c7a"); grad.addColorStop(0.65, "#0d2554"); grad.addColorStop(1, "#071128");
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.fillStyle = grad; ctx.fill();

  const mesh = GRID_VIEW.cache[gPreview];
  let hlScreenX = cx + 18, hlScreenY = cy - 12, hlPoly = null;

  if (!mesh) {
    ensureSCVTPreviewMesh(gPreview);
    ctx.fillStyle = "#94a3b8"; ctx.font = "12px sans-serif";
    ctx.fillText(`Loading real SCVT Glevel-${gPreview}...`, cx - 72, cy);
  } else {
    const lonRad = (GRID_VIEW.lon0 * Math.PI) / 180.0;
    const latRad = (GRID_VIEW.lat0 * Math.PI) / 180.0;
    const cl = Math.cos(lonRad), sl = Math.sin(lonRad), cp = Math.cos(latRad), sp = Math.sin(latRad);
    const invS = 1.0 / 32767.0;

    // Project all Voronoi vertices once
    const nV = mesh.nVerts;
    const vx = new Float32Array(nV), vy = new Float32Array(nV), vz = new Float32Array(nV);
    const xyzV = mesh.xyzVert;
    for (let v = 0; v < nV; v++) {
      const x0 = xyzV[v * 3] * invS, y0 = xyzV[v * 3 + 1] * invS, z0 = xyzV[v * 3 + 2] * invS;
      // Rotate around z by -lon0 (bring lon0 to +x), then around y so +x points at viewer (z_cam)
      const xr = cl * x0 + sl * y0;
      const yr = -sl * x0 + cl * y0;
      const zr = z0;
      // Camera right = yr (east), camera up = z*cp - xr*sp (north), camera forward = xr*cp + z*sp
      vx[v] = yr;
      vy[v] = zr * cp - xr * sp;
      vz[v] = xr * cp + zr * sp;
    }

    ctx.save();
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.clip();

    // Draw real filled Voronoi polygons colored by Earth2014 surface mask (Ocean/Land/Ice)
    const nC = mesh.nCells, xyzC = mesh.xyzCell, voc = mesh.vertsOnCell, nvoc = mesh.nVertsOnCell, st = mesh.surfType;
    let bestLandScore = -1e9, bestIdx = 0;
    for (let c = 0; c < nC; c++) {
      const x0 = xyzC[c * 3] * invS, y0 = xyzC[c * 3 + 1] * invS, z0 = xyzC[c * 3 + 2] * invS;
      const xr = cl * x0 + sl * y0, yr = -sl * x0 + cl * y0, zr = z0;
      const cx_cam = yr, cy_cam = zr * cp - xr * sp, cz_cam = xr * cp + zr * sp;
      if (cz_cam < -0.08) continue;

      // Pick a prominent mid-latitude land/host cell near front-right to zoom into CRM
      const landBonus = st[c] === 1 ? 0.5 : 0.0;
      const score = cz_cam + landBonus - 1.2 * Math.hypot(cx_cam - 0.16, cy_cam - 0.08);
      if (score > bestLandScore && nvoc[c] === 6 && cz_cam > 0.45) {
        bestLandScore = score; bestIdx = c;
      }

      const deg = nvoc[c];
      const base = c * 6;
      const shade = 0.55 + 0.45 * Math.max(0.0, cz_cam);
      const sType = st[c];
      let rC, gC, bC;
      if (sType === 0) { rC = 20 * shade; gC = 64 * shade; bC = 132 * shade; }
      else if (sType === 2) { rC = 225 * shade; gC = 240 * shade; bC = 250 * shade; }
      else { rC = 54 * shade; gC = 122 * shade; bC = 76 * shade; }
      // Highlight the 12 icosahedral pentagons subtly with warm gold tint on border/fill
      if (deg === 5) { rC = Math.min(255, rC + 28); gC = Math.min(255, gC + 18); }

      ctx.fillStyle = `rgb(${rC | 0},${gC | 0},${bC | 0})`;
      ctx.beginPath();
      for (let k = 0; k < deg; k++) {
        const vid = voc[base + k];
        const px = cx + vx[vid] * rad, py = cy - vy[vid] * rad;
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
    }

    // Stroke true Voronoi edges across the visible hemisphere
    const voe = mesh.vertsOnEdge, nE = mesh.nEdges;
    ctx.strokeStyle = gPreview <= 2 ? "rgba(56,189,248,0.85)" : (gPreview <= 4 ? "rgba(56,189,248,0.52)" : (gPreview === 5 ? "rgba(125,211,252,0.34)" : "rgba(125,211,252,0.22)"));
    ctx.lineWidth = gPreview <= 2 ? 1.5 : (gPreview <= 4 ? 0.9 : 0.55);
    ctx.beginPath();
    for (let e = 0; e < nE; e++) {
      const a = voe[e * 2], b = voe[e * 2 + 1];
      if (vz[a] < -0.02 && vz[b] < -0.02) continue;
      ctx.moveTo(cx + vx[a] * rad, cy - vy[a] * rad);
      ctx.lineTo(cx + vx[b] * rad, cy - vy[b] * rad);
    }
    ctx.stroke();

    // Highlight selected host hexagon + collect its true vertex offsets for zoomed panel
    const degH = nvoc[bestIdx], baseH = bestIdx * 6;
    const xh0 = xyzC[bestIdx*3]*invS, yh0 = xyzC[bestIdx*3+1]*invS, zh0 = xyzC[bestIdx*3+2]*invS;
    const xrh = cl*xh0 + sl*yh0, yrh = -sl*xh0 + cl*yh0, zrh = zh0;
    hlScreenX = cx + yrh * rad;
    hlScreenY = cy - (zrh * cp - xrh * sp) * rad;
    hlPoly = [];
    ctx.beginPath();
    let maxR = 1e-6;
    for (let k = 0; k < degH; k++) {
      const vid = voc[baseH + k];
      const px = cx + vx[vid] * rad, py = cy - vy[vid] * rad;
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      const dxp = px - hlScreenX, dyp = py - hlScreenY;
      maxR = Math.max(maxR, Math.hypot(dxp, dyp));
      hlPoly.push([dxp, dyp]);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(251,191,36,0.42)"; ctx.fill();
    ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2.0; ctx.stroke();
    hlPoly = hlPoly.map(([dxp, dyp]) => [dxp / maxR, dyp / maxR]);
    ctx.restore();
  }

  // Globe crisp outer rim
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2);
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.6; ctx.stroke();

  ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 13px sans-serif";
  const gNote = g > 6 ? ` (preview G${gPreview})` : "";
  ctx.fillText((LANG === "ja" ? `実 SCVT Voronoi 格子: Glevel-${g}` : `Real SCVT Voronoi Mesh: Glevel-${g}`) + gNote, 18, 26);
  ctx.fillStyle = "#94a3b8"; ctx.font = "11.5px monospace";
  ctx.fillText(`N_cell=${nCell.toLocaleString()} (Δx≈${_formatGridScaleKm(dxHostKm)}) · ${LANG==="ja"?"ドラッグで回転":"drag to rotate"}`, 18, 45);

  // Connector to Zoomed Host Voronoi Cell + Nested CRM (isotropic true physical scale)
  const zcx = 495, zcy = 198, baseRad = 86, maxBoxPx = 224;
  const hostDiamKm = 1.2408 * Math.max(dxHostKm, 1e-6);
  const spanWKm = Math.max(hostDiamKm, crmWKm);
  const spanHKm = Math.max(hostDiamKm, crmHKm);
  const pxPerKm = spOn
    ? Math.min((2.0 * baseRad) / hostDiamKm, maxBoxPx / spanWKm, maxBoxPx / spanHKm)
    : (2.0 * baseRad) / hostDiamKm;
  const zRad = spOn ? Math.max(5.0, 0.5 * hostDiamKm * pxPerKm) : baseRad;

  ctx.strokeStyle = "rgba(251,191,36,0.75)"; ctx.lineWidth = 1.5; ctx.setLineDash([4,3]);
  ctx.beginPath(); ctx.moveTo(hlScreenX, hlScreenY); ctx.lineTo(zcx - zRad * 0.85, zcy - Math.min(18, zRad * 0.25)); ctx.stroke(); ctx.setLineDash([]);

  ctx.beginPath();
  if (hlPoly && hlPoly.length >= 5) {
    hlPoly.forEach(([ux, uy], i) => {
      const px = zcx + ux * zRad, py = zcy + uy * zRad;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
  } else {
    for (let i = 0; i < 6; i++) {
      const ang = (Math.PI/3)*i + Math.PI/6, px = zcx+zRad*Math.cos(ang), py = zcy+zRad*Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
  }
  ctx.closePath(); ctx.fillStyle = "rgba(16,185,129,0.14)"; ctx.fill(); ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2; ctx.stroke();

  const fmtCrmKm = (v) => (v < 10 ? v.toFixed(1) : v.toFixed(0));
  const execKind = getExecutionKind();
  const rawShareReq = Math.round((STATE.config.forcing || {}).crm_sfc_tiles ?? 8);
  const [nyT, nxT] = resolveCrmSfcTileGridJS(spOn ? crmNy : 1, spOn ? crmNx : 1, rawShareReq);
  const nTiles = nyT * nxT;
  const colsPerTile = Math.max(1, Math.round((crmNx * crmNy) / Math.max(nTiles, 1)));
  if (execKind === "ogcm") {
    ctx.fillStyle = "#38bdf8"; ctx.font = "bold 12px sans-serif";
    ctx.fillText(LANG === "ja" ? "🌊 OGCM 海洋単体モード (OMIP型)" : "🌊 OGCM Standalone Mode (OMIP)", 392, 26);
    ctx.fillStyle = "#94a3b8"; ctx.font = "11.5px monospace";
    ctx.fillText("Atmos 3D / CRM / Rad / Land: BYPASSED", 392, 45);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11.5px monospace";
    ctx.fillText(`${LANG==="ja"?"ホスト参照幅":"Ref Mesh"}: ~${_formatGridScaleKm(dxHostKm)}`, 410, 328);
    ctx.fillText(LANG==="ja"?"海面境界: 規定大気外力 + SSS緩和":"Sfc Forcing: Air + SSS restoring", 410, 346);
  } else if (spOn) {
    const rawBoxW = crmWKm * pxPerKm;
    const rawBoxH = crmHKm * pxPerKm;
    const boxW = Math.max(3.0, rawBoxW);
    const boxH = Math.max(3.0, rawBoxH);
    const bx0 = zcx - boxW * 0.5, by0 = zcy - boxH * 0.5;
    const crmOverflows = (crmWKm > dxHostKm * 1.001) || (crmHKm > dxHostKm * 1.001);

    ctx.fillStyle = crmOverflows ? "rgba(248,113,113,0.26)" : "rgba(56,189,248,0.22)";
    ctx.fillRect(bx0, by0, boxW, boxH);
    ctx.save();
    if (crmOverflows) ctx.setLineDash([5, 3]);
    ctx.strokeStyle = crmOverflows ? "#f87171" : "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(bx0, by0, boxW, boxH);
    ctx.restore();

    const maxColsDraw = Math.floor(boxW / 3.0);
    const maxRowsDraw = Math.floor(boxH / 3.0);
    ctx.strokeStyle = crmOverflows ? "rgba(248,113,113,0.45)" : "rgba(56,189,248,0.5)";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    if (crmNx > 1 && maxColsDraw >= 2) {
      const stepX = Math.max(1, Math.ceil(crmNx / maxColsDraw));
      for (let i = stepX; i < crmNx; i += stepX) {
        const x = bx0 + boxW * (i / crmNx);
        ctx.moveTo(x, by0); ctx.lineTo(x, by0 + boxH);
      }
    }
    if (crmNy > 1 && maxRowsDraw >= 2) {
      const stepY = Math.max(1, Math.ceil(crmNy / maxRowsDraw));
      for (let j = stepY; j < crmNy; j += stepY) {
        const y = by0 + boxH * (j / crmNy);
        ctx.moveTo(bx0, y); ctx.lineTo(bx0 + boxW, y);
      }
    }
    ctx.stroke();

    // Emerald-green MAML Land-Surface Tile Sharing Boundaries
    ctx.save();
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(bx0, by0, boxW, boxH);
    if (nxT > 1 || nyT > 1) {
      ctx.beginPath();
      for (let tx = 1; tx < nxT; tx++) {
        const x = bx0 + boxW * (tx / nxT);
        ctx.moveTo(x, by0); ctx.lineTo(x, by0 + boxH);
      }
      for (let ty = 1; ty < nyT; ty++) {
        const y = by0 + boxH * (ty / nyT);
        ctx.moveTo(bx0, y); ctx.lineTo(bx0 + boxW, y);
      }
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = "#f8fafc"; ctx.font = "bold 13px sans-serif";
    ctx.fillText(LANG === "ja" ? "埋め込み CRM (MAML+ICA)" : "Embedded CRM (MAML+ICA)", 400, 26);
    ctx.fillStyle = crmOverflows ? "#fca5a5" : "#38bdf8"; ctx.font = "12px monospace";
    ctx.fillText(`${crmNx}×${crmNy} (dx=${(crmDx/1000).toFixed(1)} km)`, 400, 45);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11.5px monospace";
    ctx.fillText(`${LANG==="ja"?"ホスト幅":"Host"}: ~${_formatGridScaleKm(dxHostKm)}`, 415, 328);
    ctx.fillText(`${LANG==="ja"?"CRM 域":"CRM"}: ${fmtCrmKm(crmWKm)}×${fmtCrmKm(crmHKm)} km`, 415, 346);
    ctx.fillStyle = "#34d399"; ctx.font = "bold 11px monospace";
    ctx.fillText(
      nTiles === 1
        ? (LANG === "ja" ? `陸面共有: 1×1 均一 (${crmNx*crmNy} CRM/陸面)` : `Land Share: 1×1 uniform (${crmNx*crmNy} CRM)`)
        : (LANG === "ja" ? `陸面タイル: ${nxT}×${nyT} (${colsPerTile} CRM/タイル)` : `Land Tiles: ${nxT}×${nyT} (${colsPerTile} CRM/tile)`),
      392, 366
    );
    if (crmOverflows) {
      const ratioMax = Math.max(crmWKm, crmHKm) / Math.max(dxHostKm, 1e-6);
      const ratioStr = ratioMax >= 10 ? ratioMax.toFixed(0) : ratioMax.toFixed(1);
      ctx.fillStyle = "#f87171"; ctx.font = "bold 11px sans-serif";
      ctx.fillText(
        LANG === "ja" ? `⚠ 子領域 > 親セル (${ratioStr}×) · GCRM推奨` : `⚠ CRM > Host cell (${ratioStr}×) · Use GCRM`,
        396, 312
      );
    }
  } else {
    ctx.fillStyle = "#fde68a"; ctx.font = "bold 12px sans-serif";
    ctx.fillText(LANG === "ja" ? "GCRM 直接陽的対流 (SP OFF)" : "GCRM Direct Convection (SP OFF)", 395, 26);
    ctx.fillStyle = "#f59e0b"; ctx.font = "12px monospace"; ctx.fillText("1×1 (explicit host dynamics)", 400, 45);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11.5px monospace";
    ctx.fillText(`${LANG==="ja"?"ホスト幅":"Host"}: ~${_formatGridScaleKm(dxHostKm)}`, 415, 328);
    ctx.fillText("SP-GCM: OFF (GCRM)", 415, 346);
  }
  const agLbl = String(cfgG.atmos_grid_mode || "c").toUpperCase();
  const ogLbl = String((STATE.config.forcing || {}).ocean_grid_mode || "c").toUpperCase();
  const ogCfg = Number((STATE.config.forcing || {}).ocean_glevel ?? 0);
  const ogEff = ogCfg > 0 ? ogCfg : g;
  ctx.fillStyle = execKind === "agcm" ? "#c084fc" : "#38bdf8"; ctx.font = "bold 11.5px monospace";
  ctx.fillText(
    execKind === "agcm"
      ? `AGCM: G${g} (${agLbl}) | SST: prescribed_sst`
      : (execKind === "ogcm" ? `OGCM Only: G${ogEff} (${ogLbl}) | OMIP` : `Atmos: G${g} (${agLbl}) | Ocean: G${ogEff} (${ogLbl})`),
    392, 385
  );

  const vx = 640, vw = 85, vyTop = 62, vyBot = 380, vH = vyBot - vyTop;
  const spRatio = Math.max(0, Math.min(1, 1.0 - zSponge / Math.max(zTop, 1)));
  if (spRatio > 0) { ctx.fillStyle = "rgba(251,191,36,0.16)"; ctx.fillRect(vx, vyTop, vw, vH*spRatio); }
  ctx.strokeStyle = "#475569"; ctx.lineWidth = 1.2; ctx.strokeRect(vx, vyTop, vw, vH);

  let r = 1.08;
  for (let it = 0; it < 30; it++) {
    const f = dzMin * (Math.pow(r, nz) - 1)/(r - 1) - zTop;
    const df = dzMin * ((nz*Math.pow(r, nz-1)*(r-1) - (Math.pow(r,nz)-1))/Math.pow(r-1,2));
    r = Math.max(1.001, r - f/(df || 1));
  }
  ctx.strokeStyle = "#34d399"; ctx.lineWidth = 0.9; ctx.beginPath();
  let cumZ = 0;
  for (let k = 0; k <= nz; k++) {
    const py = vyBot - (cumZ/zTop)*vH;
    ctx.moveTo(vx, py); ctx.lineTo(vx+vw, py);
    cumZ += dzMin * Math.pow(r, k);
  }
  ctx.stroke();
  ctx.fillStyle = "#f8fafc"; ctx.font = "bold 13px sans-serif"; ctx.fillText(LANG==="ja"?`鉛直層 nz=${nz}`:`Levels nz=${nz}`, 636, 26);
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
  ctx.fillText(`top: ${(zTop/1000).toFixed(1)} km`, 636, 45);
  ctx.fillText(`dz0: ${dzMin.toFixed(0)} m`, 636, 404);
}

function drawIceCanvas() {
  const canvas = document.getElementById("iceCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const ic = STATE.config.icesheet || {};
  const enabled = Boolean(ic.enable_dynamic_icesheet), alpha0 = Math.max(1, Number(ic.icesheet_accel_factor ?? 100));
  const tauSpin = Math.max(0, Number(ic.icesheet_accel_spinup_years ?? 0)), emaYr = Math.max(1, Number(ic.icesheet_ema_years ?? 5));
  const padL = 48, padR = 20, padT = 28, padB = 34, cw = W - padL - padR, ch = H - padT - padB;
  ctx.strokeStyle = "#334155"; ctx.strokeRect(padL, padT, cw, ch);
  if (!enabled) {
    ctx.fillStyle = "#64748b"; ctx.font = "bold 14px sans-serif";
    ctx.fillText(LANG === "ja" ? "現在: 動的氷床 OFF（固定 Earth2014 氷床）" : "Dynamic Ice Sheet: OFF (fixed Earth2014 ice sheets)", padL+60, padT+ch/2);
    return;
  }
  const maxT = Math.max(30, tauSpin > 0 ? tauSpin*4 : 30);
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.4; ctx.beginPath();
  for (let i = 0; i <= 100; i++) {
    const t = (i/100)*maxT, aEff = tauSpin > 0 ? (1+(alpha0-1)*Math.exp(-t/tauSpin)) : alpha0;
    const x = padL+(i/100)*cw, y = padT+ch-((aEff-1)/Math.max(alpha0-1,1))*ch;
    if (i === 0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
  }
  ctx.stroke();
  ctx.strokeStyle = "#34d399"; ctx.lineWidth = 2; ctx.setLineDash([5,4]); ctx.beginPath();
  for (let i = 0; i <= 100; i++) {
    const t = (i/100)*maxT, w = Math.exp(-t/emaYr), x = padL+(i/100)*cw, y = padT+ch-w*ch;
    if (i === 0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
  }
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#e2e8f0"; ctx.font = "12px monospace"; ctx.fillText(`α_eff(t): ×${alpha0} -> ×1 (τ_spin=${tauSpin} yr)`, padL+8, padT+18);
  ctx.fillStyle = "#34d399"; ctx.fillText(`${LANG==="ja"?"EMA SMB 重み":"EMA SMB weight"} (τ_EMA=${emaYr} yr)`, padL+8, padT+36);
}

function updateOutputEstimates() {
  const g = STATE.config.grid || {}, o = STATE.config.output || {};
  const nCell = 10*Math.pow(4, g.glevel ?? 3)+2, nz = g.nz ?? 32, nx = g.crm_nx ?? 8, ny = g.crm_ny ?? 1, yrs = Math.max(1, o.years ?? 30);
  const bytesRec = (inc2d, inc3d, incSg) => ((inc2d ? 13*nCell*4 : 0) + (inc3d ? 5*nz*nCell*4 : 0) + (incSg ? 17*nCell*ny*nx*4 : 0)) * 0.6;
  const meanGb = o.monthly_mean_enabled ? (bytesRec(o.monthly_mean_include_2d, o.monthly_mean_include_3d, o.monthly_mean_include_subgrid_2d) * (o.monthly_mean_periods_per_year ?? 12))/1e9 : 0;
  const snapGb = o.snapshots_enabled ? (bytesRec(o.snapshots_include_2d, o.snapshots_include_3d, o.snapshots_include_subgrid_2d) * (o.snapshots_periods_per_year ?? 12))/1e9 : 0;
  const rstGb = ((7*nz*nCell + 6*nCell*nz*ny*nx + 18*nCell)*4)/1e9;
  const totGb = (meanGb+snapGb)*yrs + rstGb*Math.ceil(yrs/Math.max(1, o.restart_interval_years ?? 1));
  document.getElementById("est-mean-gb").textContent = (meanGb*1000).toFixed(1) + " MB";
  document.getElementById("est-snap-gb").textContent = (snapGb*1000).toFixed(1) + " MB";
  document.getElementById("est-rst-gb").textContent = (rstGb*1000).toFixed(1) + " MB";
  document.getElementById("est-total-gb").textContent = totGb.toFixed(2) + " GB";
  const root = o.out_dir ? o.out_dir : `~/aoba_outputs/glevel${g.glevel}_${yrs}yr`;
  const liveDesc = LANG === "ja" ? "(逐次ライブプレビュー)" : "(streaming live preview)";
  const meshDesc = LANG === "ja" ? "(SCVT 格子・地形)" : "(SCVT mesh & topography)";
  document.getElementById("output-tree").textContent = `${root}/\n├── live_preview.npz   ${liveDesc}\n├── mesh.zarr          ${meshDesc}\n└── ${o.zarr_dir_partition==="single"?"monthly.zarr & snapshots.zarr":"year_0001..year_"+String(yrs).padStart(4,"0")+"/{monthly.zarr, snapshots.zarr, daily_global.csv, restart.pt}"}`;
}

function renderSectionButtons() {
  const el = document.getElementById("sec-buttons");
  const regSecs = Object.keys(STATE.config).filter(sec => !TAB123_SECTIONS.has(sec));
  if (!regSecs.includes(ACTIVE_REG_SEC) && regSecs.length > 0) ACTIVE_REG_SEC = regSecs[0];
  el.innerHTML = regSecs.map(sec => {
    const meta = STATE.section_meta[sec] || { ja: sec, en: sec };
    const lbl = meta[LANG] || meta.ja || sec;
    return `<button class="${sec===ACTIVE_REG_SEC?"active":""}" onclick="selectRegSec('${sec}')"><span>${lbl}</span><span style="font-size:11px;opacity:.75">${Object.keys(STATE.config[sec]||{}).length}</span></button>`;
  }).join("");
}
function selectRegSec(sec) { ACTIVE_REG_SEC = sec; renderSectionButtons(); renderRegistrySection(); }
function renderRegistrySection() {
  const q = (document.getElementById("search-box").value || "").trim().toLowerCase();
  const onlyMod = document.getElementById("filter-mod").checked;
  const c = document.getElementById("reg-fields");
  let rows = "";
  if (q || onlyMod) {
    document.getElementById("reg-sec-title").textContent = q
      ? (LANG === "ja" ? `検索結果: "${q}"` : `Search: "${q}"`)
      : (LANG === "ja" ? "変更済みパラメタ" : "Modified Parameters");
    for (const sec of Object.keys(STATE.config))
      for (const k of Object.keys(STATE.config[sec]))
        if ((!q || k.toLowerCase().includes(q) || sec.toLowerCase().includes(q)) && (!onlyMod || isModified(sec, k)))
          rows += buildFieldRow(sec, k);
    c.innerHTML = rows || `<p style="color:var(--muted);">${LANG==="ja"?"一致する項目がありません。":"No matching parameters."}</p>`;
  } else {
    const meta = STATE.section_meta[ACTIVE_REG_SEC] || { ja: ACTIVE_REG_SEC, en: ACTIVE_REG_SEC };
    const lbl = meta[LANG] || meta.ja || ACTIVE_REG_SEC;
    document.getElementById("reg-sec-title").textContent = `${lbl} ([${ACTIVE_REG_SEC}])`;
    c.innerHTML = Object.keys(STATE.config[ACTIVE_REG_SEC] || {}).map(k => buildFieldRow(ACTIVE_REG_SEC, k)).join("");
  }
}

function getActiveTomlPath() { return (document.getElementById("toml-path-input").value || STATE.toml_path || "config/aoba_custom.toml").trim(); }
function updateRunCmd() { document.getElementById("run-cmd-box").textContent = `PYTHONPATH=src python -u scripts/run_aoba.py --config "${getActiveTomlPath()}"`; }
async function refreshTomlPreview() {
  const res = await fetch("/api/toml", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({config:STATE.config}) });
  document.getElementById("toml-preview").value = (await res.json()).toml_text; updateRunCmd();
}
async function saveTomlDirect() {
  const res = await fetch("/api/save", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({config:STATE.config, save_path:getActiveTomlPath()}) });
  const data = await res.json();
  if (data.ok) { STATE.toml_path = data.path; document.getElementById("toml-path-input").value = data.path; showToast((LANG==="ja"?"保存しました: ":"Saved: ") + data.path); }
}
function saveTomlPrompt() {
  const next = window.prompt(LANG==="ja" ? "保存先の TOML パスを入力:" : "Enter destination TOML path:", getActiveTomlPath());
  if (next && next.trim()) { document.getElementById("toml-path-input").value = next.trim(); saveTomlDirect(); }
}
async function downloadToml() {
  const res = await fetch("/api/toml", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({config:STATE.config}) });
  const blob = new Blob([(await res.json()).toml_text], { type:"text/plain;charset=utf-8" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "aoba_config.toml"; a.click();
}
async function resetAll() {
  const res = await fetch("/api/reset", { method:"POST" });
  STATE.config = (await res.json()).config; renderAll(); await autoTuneChunks(true); refreshTomlPreview();
  showToast(LANG==="ja" ? "全パラメタを初期値に戻しました" : "Reset all parameters to defaults");
}
function copyRunCmd() { navigator.clipboard.writeText(document.getElementById("run-cmd-box").textContent); showToast(LANG==="ja" ? "コマンドをコピーしました" : "Copied command to clipboard"); }

/* --- START / RESTART CONFIGURATION MODAL --- */
const RESTART_CFG = {
  mode: "auto",          // "auto" | "fresh" | "from_run"
  src_dir: "",
  init_from_restart: "",
  ckpt_label: "",
  scope: "full",         // "full" | "ocean_only"
  reset_clock: false,
  reset_ossp: false,
  dir_policy: "current", // "current" | "new_auto" | "new_custom"
  custom_out_dir: "",
};
let _RST_CKPTS = [];

function updateRestartBadge() {
  const b = document.getElementById("restart-mode-badge");
  if (!b) return;
  const ja = LANG === "ja";
  b.classList.remove("fresh", "from-run");
  if (RESTART_CFG.mode === "fresh") {
    b.classList.add("fresh");
    b.textContent = ja ? "初期値" : "Fresh";
  } else if (RESTART_CFG.mode === "from_run") {
    b.classList.add("from-run");
    const sc = RESTART_CFG.scope === "ocean_only" ? (ja ? "海洋のみ" : "Ocean") : (ja ? "引継" : "Branch");
    const yr = RESTART_CFG.ckpt_label ? ` ${RESTART_CFG.ckpt_label}` : "";
    b.textContent = `${sc}${yr}`;
  } else {
    b.textContent = ja ? "自動再開" : "Auto";
  }
}

async function openRestartModal() {
  const modal = document.getElementById("restart-modal");
  modal.classList.add("open");
  const srcSel = document.getElementById("rst-src-dir");
  try {
    const r = await fetch("/api/runs/discover");
    const d = await r.json();
    const dirs = d.discovered_dirs || [];
    srcSel.innerHTML = "";
    if (dirs.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = LANG === "ja" ? "(既存実験が見つかりません)" : "(No existing runs found)";
      srcSel.appendChild(opt);
    } else {
      for (const dir of dirs) {
        const opt = document.createElement("option");
        opt.value = dir;
        opt.textContent = dir.split("/").slice(-2).join("/");
        opt.title = dir;
        srcSel.appendChild(opt);
      }
    }
    if (RESTART_CFG.src_dir && dirs.includes(RESTART_CFG.src_dir)) {
      srcSel.value = RESTART_CFG.src_dir;
    } else if (dirs.length > 0) {
      srcSel.value = dirs[0];
    }
  } catch (_) {}
  onRestartModeChange(RESTART_CFG.mode);
  document.getElementById("rst-scope").value = RESTART_CFG.scope;
  document.getElementById("rst-reset-clock").checked = !!RESTART_CFG.reset_clock;
  document.getElementById("rst-reset-ossp").checked = !!RESTART_CFG.reset_ossp;
  document.getElementById("rst-custom-dir").value = RESTART_CFG.custom_out_dir || "";
  onRestartDirPolicyChange(RESTART_CFG.dir_policy);
  if (srcSel.value) {
    await onRestartSrcDirChange(srcSel.value);
  } else {
    updateRestartPreview();
  }
}

function closeRestartModal() {
  document.getElementById("restart-modal").classList.remove("open");
}

function onRestartModeChange(mode) {
  for (const m of ["auto", "fresh", "from_run"]) {
    const card = document.getElementById(`rst-card-${m}`);
    if (card) card.classList.toggle("active", m === mode);
    const inp = card ? card.querySelector("input[type=radio]") : null;
    if (inp) inp.checked = (m === mode);
  }
  document.getElementById("rst-from-run-box").style.display = (mode === "from_run") ? "block" : "none";
  if (mode === "from_run" && document.querySelector("input[name='rst-dir-policy']:checked")?.value === "current") {
    onRestartDirPolicyChange("new_auto");
  }
  updateRestartPreview();
}

async function onRestartSrcDirChange(dirPath) {
  const sel = document.getElementById("rst-ckpt-select");
  sel.innerHTML = `<option value="">${LANG==="ja"?"読み込み中...":"Loading..."}</option>`;
  _RST_CKPTS = [];
  if (!dirPath) { updateRestartPreview(); return; }
  try {
    const r = await fetch(`/api/runs/restarts?dir=${encodeURIComponent(dirPath)}`);
    const d = await r.json();
    _RST_CKPTS = d.checkpoints || [];
  } catch (_) { _RST_CKPTS = []; }
  sel.innerHTML = "";
  if (_RST_CKPTS.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = LANG === "ja" ? "(restart.pt が見つかりません)" : "(No restart.pt found)";
    sel.appendChild(opt);
  } else {
    _RST_CKPTS.forEach((ck, i) => {
      const opt = document.createElement("option");
      opt.value = ck.abs_path;
      const prefix = i === 0 ? (LANG === "ja" ? "★ 最新: " : "★ Latest: ") : "";
      const yrTxt = ck.year != null
        ? (ck.kind === "mid_year" ? `Year ${String(ck.year).padStart(4, "0")} (${LANG==="ja"?"途中":"mid"})` : `Year ${String(ck.year).padStart(4, "0")} (${LANG==="ja"?"年末":"end"})`)
        : ck.rel_path;
      opt.textContent = `${prefix}${yrTxt} [${ck.size_mb} MB]`;
      opt.dataset.shortLabel = ck.year != null ? `Y${ck.year}` : ck.rel_path;
      sel.appendChild(opt);
    });
    if (RESTART_CFG.init_from_restart && _RST_CKPTS.some(c => c.abs_path === RESTART_CFG.init_from_restart)) {
      sel.value = RESTART_CFG.init_from_restart;
    }
  }
  updateRestartPreview();
}

function onRestartScopeChange(scope) {
  if (scope === "ocean_only") {
    document.getElementById("rst-reset-clock").checked = true;
  }
  updateRestartPreview();
}

function onRestartDirPolicyChange(policy) {
  for (const p of ["current", "new_auto", "new_custom"]) {
    const card = document.getElementById(`rst-dir-${p}`);
    if (card) card.classList.toggle("active", p === policy);
    const inp = card ? card.querySelector("input[type=radio]") : null;
    if (inp) inp.checked = (p === policy);
  }
  document.getElementById("rst-custom-dir-wrap").style.display = (policy === "new_custom") ? "block" : "none";
  updateRestartPreview();
}

function _readRestartModalValues() {
  const mode = document.querySelector("input[name='rst-mode']:checked")?.value || "auto";
  const dir_policy = document.querySelector("input[name='rst-dir-policy']:checked")?.value || "current";
  const ckptSel = document.getElementById("rst-ckpt-select");
  const selOpt = ckptSel && ckptSel.selectedIndex >= 0 ? ckptSel.options[ckptSel.selectedIndex] : null;
  return {
    mode,
    src_dir: document.getElementById("rst-src-dir")?.value || "",
    init_from_restart: ckptSel?.value || "",
    ckpt_label: selOpt?.dataset?.shortLabel || "",
    scope: document.getElementById("rst-scope")?.value || "full",
    reset_clock: !!document.getElementById("rst-reset-clock")?.checked,
    reset_ossp: !!document.getElementById("rst-reset-ossp")?.checked,
    dir_policy,
    custom_out_dir: (document.getElementById("rst-custom-dir")?.value || "").trim(),
  };
}

function updateRestartPreview() {
  const box = document.getElementById("rst-preview-box");
  if (!box) return;
  const v = _readRestartModalValues();
  const ja = LANG === "ja";
  const outCfg = (STATE.config && STATE.config.output) || {};
  const g = (STATE.config && STATE.config.grid && STATE.config.grid.glevel) || 5;
  const yrs = outCfg.years || 30;
  const baseDir = (outCfg.out_dir || "").trim() || `aoba_outputs/glevel${g}_${yrs}yr`;
  let targetDir = baseDir;
  if (v.dir_policy === "new_auto") {
    const tag = (v.mode === "from_run" && v.scope === "ocean_only") ? "ocn" : (v.mode === "from_run" ? "branch" : "fresh");
    targetDir = `${baseDir}_${tag}_YYYYMMDD_HHMMSS`;
  } else if (v.dir_policy === "new_custom") {
    targetDir = v.custom_out_dir || (ja ? "(ディレクトリ名を入力してください)" : "(enter directory name)");
  }
  const flags = [];
  if (v.mode === "fresh") {
    flags.push("--no-resume");
  } else if (v.mode === "from_run") {
    flags.push("--no-resume");
    flags.push(`--init-from-restart "${v.init_from_restart || (ja ? '(未選択)' : '(none)')}"`);
    if (v.scope === "ocean_only") flags.push("--init-ocean-only");
    if (v.reset_clock) flags.push("--reset-clock");
  }
  if (v.reset_ossp) flags.push("--reset-ossp");
  box.textContent = `out_dir: ${targetDir}\nCLI: run_aoba.py --config run_config.toml ${flags.join(" ")}`;
}

function applyRestartModal() {
  const v = _readRestartModalValues();
  Object.assign(RESTART_CFG, v);
  updateRestartBadge();
  closeRestartModal();
  showToast(LANG === "ja" ? "開始・リスタート設定を反映しました" : "Updated start & restart settings");
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.getElementById("restart-modal")?.classList.contains("open")) {
    closeRestartModal();
  }
});

/* --- EXECUTION & LIVE MONITORING --- */
async function launchFromStudio() {
  const devEl = document.getElementById("launch-device");
  const dev = devEl ? devEl.value : "auto";
  if (RESTART_CFG.mode === "from_run" && !RESTART_CFG.init_from_restart) {
    openRestartModal();
    showToast(LANG === "ja" ? "リスタート元のチェックポイントを選択してください" : "Please select a source restart checkpoint");
    return;
  }
  const res = await fetch("/api/run/start", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      config: STATE.config,
      device: dev,
      no_resume: RESTART_CFG.mode === "fresh",
      restart_opts: RESTART_CFG,
    }),
  });
  const data = await res.json();
  if (!data.ok) { alert((LANG==="ja"?"実行エラー: ":"Launch error: ") + data.error); return; }
  MON.outDir = data.out_dir;
  showToast(LANG==="ja" ? `ジョブを開始しました (PID ${data.pid}) -> ${data.out_dir}` : `Started job (PID ${data.pid}) -> ${data.out_dir}`);
  const monBtn = document.querySelectorAll(".tab-btn")[4];
  switchTab("monitor", monBtn);
}

async function stopManagedRun() {
  if (!confirm(LANG==="ja" ? "この GUI から起動したジョブを停止し、その時点のリスタートを保存しますか？" : "Stop the GUI run cleanly and save a restart checkpoint now?")) return;
  const btnStop = document.getElementById("btn-stop-run");
  const btnStart = document.getElementById("btn-start-run");
  if (btnStop) {
    btnStop.disabled = true;
    btnStop.textContent = LANG === "ja" ? "停止・リスタート保存中..." : "Stopping & saving restart...";
  }
  try {
    const res = await fetch("/api/run/stop", { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      if (data.saved_restart && data.restart_path) {
        const tail = String(data.restart_path).split("/").slice(-2).join("/");
        showToast(LANG==="ja" ? `PID ${data.pid} を停止しリスタート (${tail}) を保存しました` : `Stopped PID ${data.pid} and saved restart (${tail})`);
      } else {
        showToast(LANG==="ja" ? `PID ${data.pid} を停止しました` : `Stopped PID ${data.pid}`);
      }
    } else if (data.error) {
      showToast(data.error);
    }
  } finally {
    if (btnStop) {
      btnStop.disabled = false;
      btnStop.textContent = tKey("btn_stop");
      btnStop.style.display = "none";
    }
    if (btnStart) btnStart.style.display = "inline-block";
    MON.lastMtime = 0;
    await fetchMonitorOnce();
  }
}

function onWatchDirSelect(v) {
  MON.outDir = v;
  MON.lastMtime = 0;
  MON.lastFrameKey = "";
  MON.frameQueue = [];
  MON.lastSwapTs = 0;
  document.getElementById("watch-frame").innerHTML = `<option value="-1">${LANG==="ja"?"最新フレーム":"Latest frame"}</option>`;
  fetchMonitorOnce();
}

function _applyMonitorFrame(fr) {
  MON.raster = fr.raster;
  MON.rawOcnWet = fr.ocnWet;
  MON.rawOcnCoast = fr.ocnCoast;
  MON.rawSurf = fr.surf;
  MON.rawCoast = fr.coast;
  MON.rawZTopo = fr.zTopo;
  MON.rawDepth = fr.depth;
  MON.rawWindU = fr.windU;
  MON.rawWindV = fr.windV;
  MON.rawJetU = fr.jetU;
  MON.rawJetV = fr.jetV;
  MON.rawOcnU = fr.ocnU;
  MON.rawOcnV = fr.ocnV;
  MON.rawSST = fr.sst;
  MON.rawSeaIce = fr.seaIce;
  MON.rawLAI = fr.lai;
  MON.rawHCanopy = fr.hcan;
  MON.rawSoilWet = fr.soilWet;
  MON.rawSWE = fr.swe;
  MON.rawWave = fr.wave;
  MON.rawLight = fr.light;
  MON.rawSprite = fr.sprite;
  MON.rawNationId = fr.nationId || null;
  MON.rawBorder = fr.border || null;
  MON.rawUrban = fr.urban || null;
  MON.rawPopDens = fr.popDens || null;
  MON.rawElves = fr.elves;
  MON.rawBJet = fr.bjet;
  MON.rawGJet = fr.gjet;
  MON.solarDeclDeg = fr.declDeg;
  MON.rawT2 = fr.t2;
  MON.rawIR = fr.ir;
  MON.rawOLR = fr.olr;
  MON.rawOcnSpd = fr.ocnSpd;
  MON.rawLWP = fr.lwp;
  MON.rawIWP = fr.iwp;
  MON.rawWindSpd = fr.windSpd;
  if (fr.esmField !== undefined) MON.esmField = fr.esmField;
  if (fr.esmLabel !== undefined) MON.esmLabel = fr.esmLabel;
  MON.esmMissing = !!fr.esmMissing;

  // Smooth terminator velocity tracking: estimate westward deg/s across consecutive live frames
  const nowTs = performance.now();
  const prevTarget = GLOBE_VIEW.subsolarLon;
  const prevTs = GLOBE_VIEW.lastSubsolarTs;
  GLOBE_VIEW.subsolarLon = fr.subLon;
  GLOBE_VIEW.lastSubsolarTs = nowTs;
  if (GLOBE_VIEW.displaySubsolarLon === null || !fr.isLive) {
    GLOBE_VIEW.displaySubsolarLon = fr.subLon;
    GLOBE_VIEW.subsolarRateDegPerSec = 0.0;
  } else if (prevTarget !== null && prevTs > 0) {
    const dtSec = (nowTs - prevTs) / 1000.0;
    const dLon = wrapLonDeg(fr.subLon - prevTarget);
    if (dtSec >= 0.05 && dtSec <= 25.0 && Math.abs(dLon) > 0.2 && Math.abs(dLon) < 165.0) {
      const instRate = Math.max(-240.0, Math.min(240.0, dLon / dtSec));
      GLOBE_VIEW.subsolarRateDegPerSec = GLOBE_VIEW.subsolarRateDegPerSec === 0.0
        ? instRate
        : (GLOBE_VIEW.subsolarRateDegPerSec * 0.82 + instRate * 0.18);
    } else if (Math.abs(dLon) >= 165.0) {
      GLOBE_VIEW.displaySubsolarLon = fr.subLon;
      GLOBE_VIEW.subsolarRateDegPerSec = 0.0;
    }
  }
  if (GLOBE_VIEW.rotMode === "day" && !GLOBE_VIEW.dragging && !fr.isLive) {
    GLOBE_VIEW.lon0 = GLOBE_VIEW.displaySubsolarLon;
  }
  const timeEl = document.getElementById("mon-time");
  if (timeEl && fr.timeLabel) timeEl.textContent = fr.timeLabel;
  _lastRenderKey = "";
  markHeroDirty();
}

function b64ToUint8(b64) {
  const bin = atob(b64), arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return arr;
}

function renderObsBenchmark(rows) {
  const box = document.getElementById("obs-benchmark-box");
  if (!box) return;
  if (!Array.isArray(rows) || rows.length === 0) {
    box.innerHTML = `<span class="sub">${LANG === "ja" ? "日次統計 (daily_global.csv) 待機中..." : "Waiting for daily_global.csv..."}</span>`;
    return;
  }
  let html = `<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:8px;">`;
  for (const r of rows) {
    const ok = r.status === "ok";
    const badgeColor = ok ? "#22c55e" : "#f59e0b";
    const sign = r.bias >= 0 ? "+" : "";
    html += `<div style="background:#0f172a; border:1px solid #1e293b; border-left:3px solid ${badgeColor}; border-radius:8px; padding:7px 9px; font-size:12px;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <strong>${escHtml(r.label)}</strong>
        <span style="color:${badgeColor}; font-weight:700; font-size:11px;">${ok ? "IN BAND" : "BIAS"} (${sign}${r.bias})</span>
      </div>
      <div style="color:#cbd5e1; margin-top:2px;">Model: <b>${r.model_mean}</b> &nbsp;|&nbsp; Obs: ${r.obs_mid} (${escHtml(r.obs_range)})</div>
      <div style="color:#64748b; font-size:10.5px;">Ref: ${escHtml(r.obs_source)}</div>
    </div>`;
  }
  html += `</div>`;
  box.innerHTML = html;
}

function _syncRunStatusAndLog(data) {
  const mg = data.managed_run || {}, aps = data.active_processes || [];
  const btnStart = document.getElementById("btn-start-run");
  const btnStop = document.getElementById("btn-stop-run");
  const runBadge = document.getElementById("run-badge");
  const monProc = document.getElementById("mon-proc");
  if (btnStart) btnStart.style.display = mg.running ? "none" : "inline-block";
  if (btnStop) btnStop.style.display = mg.running ? "inline-block" : "none";
  if (mg.running) {
    if (monProc) monProc.textContent = LANG==="ja" ? `GUI起動 PID ${mg.pid}` : `GUI Run PID ${mg.pid}`;
    if (runBadge) { runBadge.textContent = LANG==="ja" ? `稼働中 PID ${mg.pid}` : `Running PID ${mg.pid}`; runBadge.className = "pill live"; }
  } else if (aps.length > 0) {
    if (monProc) monProc.textContent = LANG==="ja" ? `外部稼働 PID ${aps[0].pid} (${aps[0].cpu_pct}%)` : `External PID ${aps[0].pid} (${aps[0].cpu_pct}%)`;
    if (runBadge) { runBadge.textContent = LANG==="ja" ? `外部監視中 PID ${aps[0].pid}` : `Monitoring PID ${aps[0].pid}`; runBadge.className = "pill live"; }
  } else {
    if (monProc) monProc.textContent = LANG==="ja" ? "待機中" : "Idle";
    if (runBadge) { runBadge.textContent = LANG==="ja" ? "待機中" : "Idle"; runBadge.className = "pill"; }
  }
  const logEl = document.getElementById("run-log-box");
  if (logEl && data.log_tail !== undefined) {
    const nextTxt = data.log_tail || (LANG==="ja" ? "ログファイルはまだありません。" : "No run.log yet.");
    if (logEl.textContent !== nextTxt) {
      logEl.textContent = nextTxt;
      logEl.scrollTop = logEl.scrollHeight;
    }
  }
  if (data.hesm !== undefined) {
    MON.hesm = data.hesm || null;
    renderHesmMonitor();
  }
  const csv = data.csv || {};
  if (csv.ts_k && csv.ts_k.length > 0) {
    drawTimeSeries(csv);
    const li = csv.ts_k.length - 1;
    const ml = document.getElementById("mon-latest");
    if (ml) ml.textContent = `${(csv.ts_k[li]-273.15).toFixed(1)}°C / ${csv.olr_wm2[li].toFixed(0)} / ${csv.lai[li].toFixed(2)}`;
  }
}

async function fetchMonitorOnce() {
  const src = document.getElementById("watch-source")?.value || "auto";
  const frm = document.getElementById("watch-frame")?.value || "-1";
  const esmField = document.getElementById("esm-globe-field")?.value || "lai";
  const qSig = `${MON.outDir || ""}|${src}|${frm}|${esmField}`;
  const isLiveAuto = (src === "auto" || src === "live") && frm === "-1";
  const queryChanged = (qSig !== MON.lastQuerySig);
  if (queryChanged) {
    MON.lastQuerySig = qSig;
    MON.lastMtime = 0;
    MON.lastFrameKey = "";
    MON.frameQueue = [];
    MON.lastSwapTs = 0;
  }
  const qs = new URLSearchParams({
    out_dir: MON.outDir || "",
    source: src,
    frame: frm,
    esm_field: esmField,
    if_mtime: isLiveAuto ? String(MON.lastMtime || 0) : "0",
  });
  try {
    const res = await fetch("/api/monitor/snapshot?" + qs.toString());
    const data = await res.json();
    _syncRunStatusAndLog(data);
    if (data.unchanged) return;
    MON.outDir = data.out_dir || "";
    MON.esmField = (data.meta && data.meta.esm_field) || esmField;
    MON.esmLabel = (data.meta && data.meta.esm_label) || "LAI [m² m⁻²]";
    MON.esmMissing = !!(data.meta && data.meta.esm_missing);
    if (data.meta && data.meta.mtime) MON.lastMtime = Number(data.meta.mtime);

    // Update directory picker
    const dirSel = document.getElementById("watch-dir-select");
    const dirs = data.discovered_dirs || [];
    MON.discoveredDirs = dirs.slice();
    if (MON.outDir && !dirs.includes(MON.outDir)) dirs.unshift(MON.outDir);
    dirSel.innerHTML = dirs.length
      ? dirs.map(d => `<option value="${d}" ${d===MON.outDir?"selected":""}>${d}</option>`).join("")
      : `<option value="">${LANG==="ja"?"(出力ディレクトリ未検出)":"(No output directory found)"}</option>`;

    // Update frames selector
    const frmSel = document.getElementById("watch-frame");
    const frames = data.frames || [];
    if (frames.length > 0) {
      const curVal = frmSel.value;
      const latestLbl = LANG==="ja" ? "最新" : "Latest";
      frmSel.innerHTML = `<option value="-1">${latestLbl} (${frames[frames.length-1].label})</option>` +
        frames.map(f => `<option value="${f.global_idx}">${f.label}</option>`).join("");
      if (Array.from(frmSel.options).some(o => o.value === curVal)) frmSel.value = curVal;
    } else {
      frmSel.innerHTML = `<option value="-1">${LANG==="ja"?"Live / 最新":"Live / Latest"}</option>`;
    }

    // Metadata & KPIs
    const meta = data.meta || {};
    MON.wallSPerDay = Number(meta.wall_s_per_day || 0);
    document.getElementById("mon-src").textContent = meta.source || "-";
    const timeLabel = meta.date_str ? String(meta.date_str) : (meta.sim_days !== undefined ? `Day ${meta.sim_days}` : "-");
    if (!MON.raster) document.getElementById("mon-time").textContent = timeLabel;
    updateGlobeRotUI();
    document.getElementById("mon-cpums").textContent = data.raster ? `${data.raster.cpu_regrid_ms} ms (CPU)` : "-";

    if (!data.csv || !data.csv.ts_k || data.csv.ts_k.length === 0) drawTimeSeries(data.csv || {});
    drawShadowCharts(data.shadow || {});

    if (data.raster) {
      const newSimDays = (meta.sim_days !== undefined && meta.sim_days !== null) ? Number(meta.sim_days) : null;
      const frameKey = `${meta.source || ""}|${newSimDays}|${MON.esmField}`;
      const isNewFrame = (frameKey !== MON.lastFrameKey);
      if (isNewFrame) {
        MON.lastFrameKey = frameKey;
        const subLon = (data.raster.subsolar_lon_deg !== undefined)
          ? Number(data.raster.subsolar_lon_deg)
          : (newSimDays !== null ? wrapLonDeg(180.0 - 360.0 * (((newSimDays % 1.0) + 1.0) % 1.0)) : 140.0);
        const declDeg = (data.raster.solar_decl_deg !== undefined) ? Number(data.raster.solar_decl_deg) : 0.0;
        const isLiveSrc = (meta.source === "live_preview.npz");
        const fr = {
          raster: data.raster,
          timeLabel,
          isLive: isLiveSrc,
          esmField: MON.esmField,
          esmLabel: MON.esmLabel,
          esmMissing: MON.esmMissing,
          t2: b64ToUint8(data.raster.t2_b64),
          ir: data.raster.ir_b64 ? b64ToUint8(data.raster.ir_b64) : null,
          olr: b64ToUint8(data.raster.precip_b64 || data.raster.olr_b64),
          sst: data.raster.sst_b64 ? b64ToUint8(data.raster.sst_b64) : null,
          seaIce: data.raster.seaice_b64 ? b64ToUint8(data.raster.seaice_b64) : null,
          ocnSpd: data.raster.ocn_spd_b64 ? b64ToUint8(data.raster.ocn_spd_b64) : null,
          lai: b64ToUint8(data.raster.lai_b64),
          hcan: data.raster.hcan_b64 ? b64ToUint8(data.raster.hcan_b64) : null,
          soilWet: data.raster.soilw_b64 ? b64ToUint8(data.raster.soilw_b64) : null,
          lwp: data.raster.lwp_b64 ? b64ToUint8(data.raster.lwp_b64) : null,
          iwp: data.raster.iwp_b64 ? b64ToUint8(data.raster.iwp_b64) : null,
          swe: data.raster.swe_b64 ? b64ToUint8(data.raster.swe_b64) : null,
          wave: data.raster.wave_b64 ? b64ToUint8(data.raster.wave_b64) : null,
          light: data.raster.light_b64 ? b64ToUint8(data.raster.light_b64) : null,
          sprite: data.raster.sprite_b64 ? b64ToUint8(data.raster.sprite_b64) : null,
          elves: data.raster.elves_b64 ? b64ToUint8(data.raster.elves_b64) : null,
          bjet: data.raster.bjet_b64 ? b64ToUint8(data.raster.bjet_b64) : null,
          gjet: data.raster.gjet_b64 ? b64ToUint8(data.raster.gjet_b64) : null,
          nationId: data.raster.nation_id_b64 ? b64ToUint8(data.raster.nation_id_b64) : null,
          border: data.raster.border_b64 ? b64ToUint8(data.raster.border_b64) : null,
          urban: data.raster.urban_b64 ? b64ToUint8(data.raster.urban_b64) : null,
          popDens: data.raster.pop_dens_b64 ? b64ToUint8(data.raster.pop_dens_b64) : null,
          windSpd: data.raster.wind_spd_b64 ? b64ToUint8(data.raster.wind_spd_b64) : null,
          ocnWet: data.raster.ocn_wet_b64 ? b64ToUint8(data.raster.ocn_wet_b64) : null,
          ocnCoast: data.raster.ocn_coast_b64 ? b64ToUint8(data.raster.ocn_coast_b64) : null,
          surf: b64ToUint8(data.raster.surf_b64),
          coast: b64ToUint8(data.raster.coast_b64),
          zTopo: data.raster.ztopo_b64 ? b64ToUint8(data.raster.ztopo_b64) : null,
          depth: data.raster.depth_b64 ? b64ToUint8(data.raster.depth_b64) : null,
          windU: data.raster.wind_u_b64 ? b64ToUint8(data.raster.wind_u_b64) : null,
          windV: data.raster.wind_v_b64 ? b64ToUint8(data.raster.wind_v_b64) : null,
          jetU: data.raster.jet_u_b64 ? b64ToUint8(data.raster.jet_u_b64) : null,
          jetV: data.raster.jet_v_b64 ? b64ToUint8(data.raster.jet_v_b64) : null,
          ocnU: data.raster.ocn_u_b64 ? b64ToUint8(data.raster.ocn_u_b64) : null,
          ocnV: data.raster.ocn_v_b64 ? b64ToUint8(data.raster.ocn_v_b64) : null,
          subLon,
          declDeg,
        };
        const nowTs = performance.now();
        if (isLiveAuto && isLiveSrc && MON.raster && !queryChanged) {
          // Track true model cadence EMA and enqueue raw frame for metronome-steady pacing
          if (MON.lastArrivalTs > 0) {
            const dtArr = nowTs - MON.lastArrivalTs;
            if (dtArr >= 50 && dtArr <= 12000) {
              MON.paceMs = MON.paceMs * 0.80 + dtArr * 0.20;
            }
          }
          MON.lastArrivalTs = nowTs;
          MON.frameQueue.push(fr);
          while (MON.frameQueue.length > 6) MON.frameQueue.shift();
        } else {
          MON.lastArrivalTs = nowTs;
          MON.lastSwapTs = nowTs;
          MON.frameQueue = [];
          _applyMonitorFrame(fr);
        }
      }
      onOcnPanelModeChange(false);
      const tEl = document.getElementById("g-esm-title");
      const sEl = document.getElementById("g-esm-sub");
      const cEl = document.getElementById("g-esm-cbar");
      const lEl = document.getElementById("g-esm-cbar-labels");
      const rng = data.raster.lai_range || [0, 7];
      if (tEl) tEl.textContent = MON.esmLabel || "LAI [m² m⁻²]";
      if (sEl) {
        if (MON.esmMissing) {
          sEl.style.display = "block";
          sEl.textContent = LANG === "ja"
            ? `⚠️ ${MON.esmField} は現在のデータに未出力`
            : `⚠️ ${MON.esmField} not present in current output`;
          sEl.style.color = "#f59e0b";
        } else {
          sEl.style.display = "none";
          sEl.textContent = "";
        }
      }
      if (cEl) {
        cEl.style.background = MON.esmField === "lai"
          ? "linear-gradient(90deg, #92704a, #a3a332, #4d9e38, #15803d, #064e3b)"
          : "linear-gradient(90deg, #1e1b4b, #1d4ed8, #0ea5e9, #34d399, #facc15, #f97316)";
      }
      if (lEl) {
        const lo = rng[0], hi = rng[1], m1 = lo + (hi - lo) * 0.33, m2 = lo + (hi - lo) * 0.67;
        const fmt = (v) => Math.abs(hi - lo) < 2 ? v.toFixed(2) : (Math.abs(hi - lo) < 20 ? v.toFixed(1) : v.toFixed(0));
        lEl.innerHTML = `<span>${fmt(lo)}</span><span>${fmt(m1)}</span><span>${fmt(m2)}</span><span>${fmt(hi)}</span>`;
      }
    }
    renderObsBenchmark(data.obs_benchmark || []);
  } catch (e) { /* keep polling calmly */ }
}

/* --- ROTATING ORTHOGRAPHIC 3 GLOBES ENGINE --- */
function makeColorLUT(stops) {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0], s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k+1][0]) { s0 = stops[k]; s1 = stops[k+1]; break; }
    }
    const f = (t - s0[0]) / Math.max(s1[0] - s0[0], 1e-6);
    lut[i*3]   = Math.round(s0[1][0] + f * (s1[1][0] - s0[1][0]));
    lut[i*3+1] = Math.round(s0[1][1] + f * (s1[1][1] - s0[1][1]));
    lut[i*3+2] = Math.round(s0[1][2] + f * (s1[1][2] - s0[1][2]));
  }
  return lut;
}
const LUT_T2  = makeColorLUT([[0,[30,27,75]],[0.24,[29,78,216]],[0.44,[56,189,248]],[0.60,[253,224,71]],[0.80,[249,115,22]],[1,[185,28,28]]]);
const LUT_IR  = makeColorLUT([[0,[255,255,255]],[0.22,[226,232,240]],[0.48,[116,138,164]],[0.72,[30,58,95]],[1,[11,17,32]]]);
const LUT_OLR = makeColorLUT([[0,[15,23,42]],[0.04,[30,58,138]],[0.16,[14,165,233]],[0.40,[52,211,153]],[0.68,[250,204,21]],[0.88,[249,115,22]],[1,[236,72,153]]]);
const LUT_SST = makeColorLUT([[0,[23,37,84]],[0.22,[29,78,216]],[0.42,[6,182,212]],[0.60,[34,197,94]],[0.76,[250,204,21]],[0.89,[249,115,22]],[1,[185,28,28]]]);
const LUT_OCN = makeColorLUT([[0,[4,13,28]],[0.14,[12,45,92]],[0.34,[2,132,199]],[0.58,[34,211,238]],[0.82,[253,224,71]],[1,[249,115,22]]]);
const LUT_LAI = makeColorLUT([[0,[146,112,74]],[0.20,[163,163,50]],[0.45,[77,158,56]],[0.72,[21,128,61]],[1,[6,78,59]]]);
const LUT_ESM = makeColorLUT([[0,[30,27,75]],[0.20,[29,78,216]],[0.42,[14,165,233]],[0.65,[52,211,153]],[0.84,[250,204,21]],[1,[249,115,22]]]);

function buildOrthographicCache(lat0Deg, size = 300, R = 132) {
  const cx = size * 0.5, cy = size * 0.5;
  const lat0 = (lat0Deg * Math.PI) / 180, sinL0 = Math.sin(lat0), cosL0 = Math.cos(lat0);
  const pixIdx = [], latRow = [], dlonDeg = [], shade = [], latVal = [], zArr = [];
  for (let py = 0; py < size; py++) {
    const Y = (cy - py) / R;
    for (let px = 0; px < size; px++) {
      const X = (px - cx) / R, r2 = X*X + Y*Y;
      if (r2 > 1.0) continue;
      const Z = Math.sqrt(Math.max(0, 1 - r2));
      const sinLat = Math.max(-1, Math.min(1, Z*sinL0 + Y*cosL0));
      const lat = Math.asin(sinLat) * (180 / Math.PI);
      const dlon = Math.atan2(X, Z*cosL0 - Y*sinL0) * (180 / Math.PI);
      const j = Math.max(0, Math.min(359, Math.floor((90.0 - lat) * 2.0)));
      const li = 0.58 + 0.42 * Math.max(0, 0.78*Z - 0.32*X + 0.38*Y); // subtle 3D sphere shading
      pixIdx.push((py*size + px) * 4);
      latRow.push(j);
      dlonDeg.push(dlon);
      shade.push(li);
      latVal.push(lat);
      zArr.push(Z);
    }
  }
  return { size, R, cx, cy, count: pixIdx.length, pixIdx: new Int32Array(pixIdx), latRow: new Uint16Array(latRow), dlonDeg: new Float32Array(dlonDeg), shade: new Float32Array(shade), latVal: new Float32Array(latVal), zVal: new Float32Array(zArr) };
}

function getOrthoGeo() {
  if (GLOBE_VIEW.geoCache && Math.abs(GLOBE_VIEW.geoCacheLat - GLOBE_VIEW.lat0) < 0.05) return GLOBE_VIEW.geoCache;
  GLOBE_VIEW.geoCacheLat = GLOBE_VIEW.lat0;
  GLOBE_VIEW.geoCache = buildOrthographicCache(GLOBE_VIEW.lat0, 300, 132);
  return GLOBE_VIEW.geoCache;
}

function getHeroGeo() {
  if (GLOBE_VIEW.heroGeoCache && Math.abs(GLOBE_VIEW.heroGeoCacheLat - GLOBE_VIEW.lat0) < 0.05) return GLOBE_VIEW.heroGeoCache;
  GLOBE_VIEW.heroGeoCacheLat = GLOBE_VIEW.lat0;
  GLOBE_VIEW.heroGeoCache = buildOrthographicCache(GLOBE_VIEW.lat0, 380, 168);
  return GLOBE_VIEW.heroGeoCache;
}

function _computeTheaterPixelSize() {
  const stage = document.getElementById("theater-stage");
  const cssPx = (stage && stage.clientWidth > 100)
    ? Math.max(stage.clientWidth, stage.clientHeight)
    : Math.min(window.innerHeight, window.innerWidth) * 0.80;
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  // Snap to 64px multiples, capped at 2048px for razor-sharp 4K/Retina CPU Canvas2D rendering
  return Math.max(1088, Math.min(2048, Math.round((cssPx * dpr) / 64) * 64));
}

function _syncTheaterCanvasResolution(targetSize) {
  const cv = document.getElementById("globeTheater");
  const st = document.getElementById("globeTheaterStream");
  if (cv && (cv.width !== targetSize || cv.height !== targetSize)) {
    cv.width = targetSize; cv.height = targetSize;
  }
  if (st && (st.width !== targetSize || st.height !== targetSize)) {
    st.width = targetSize; st.height = targetSize;
  }
}

function getTheaterGeo() {
  const sz = _computeTheaterPixelSize();
  _syncTheaterCanvasResolution(sz);
  if (
    GLOBE_VIEW.theaterGeoCache &&
    GLOBE_VIEW.theaterGeoCache.size === sz &&
    Math.abs(GLOBE_VIEW.theaterGeoCacheLat - GLOBE_VIEW.lat0) < 0.05
  ) {
    return GLOBE_VIEW.theaterGeoCache;
  }
  GLOBE_VIEW.theaterGeoCacheLat = GLOBE_VIEW.lat0;
  GLOBE_VIEW.theaterGeoCache = buildOrthographicCache(GLOBE_VIEW.lat0, sz, Math.round(sz * 0.453));
  return GLOBE_VIEW.theaterGeoCache;
}

let _theaterOpen = false;
let _theaterPanel = "himawari"; // "himawari" | "t2" | "ir" | "olr" | "sst" | "ocn" | "lai"

function _syncTheaterHUD() {
  const p = _theaterPanel;
  const titleEl = document.getElementById("theater-title");
  const himaCtrls = document.getElementById("theater-hima-ctrls");
  const ocnCtrls = document.getElementById("theater-ocn-ctrls");
  const cbarWrap = document.getElementById("theater-cbar-wrap");
  const cbarEl = document.getElementById("theater-cbar");
  const cbarLbl = document.getElementById("theater-cbar-labels");
  document.querySelectorAll("#theater-switcher .theater-tab").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.panel === p);
  });
  if (himaCtrls) himaCtrls.style.display = (p === "himawari") ? "flex" : "none";
  const hasStream = (p === "ocn" || p === "t2" || p === "olr");
  if (ocnCtrls) ocnCtrls.style.display = hasStream ? "flex" : "none";
  const stChk = document.getElementById("theater-stream-chk");
  if (stChk && hasStream) {
    const miniId = p === "t2" ? "t2-stream-mini" : (p === "olr" ? "precip-stream-mini" : "ocn-stream-mini");
    stChk.checked = document.getElementById(miniId)?.checked ?? true;
    stChk.onchange = () => {
      const mEl = document.getElementById(miniId);
      if (mEl) mEl.checked = stChk.checked;
      resetStreamParticles();
    };
  }

  if (p === "himawari") {
    if (titleEl) titleEl.textContent = "🛰️ AOBA Himawari True-Color Theater (4K)";
    if (cbarWrap) cbarWrap.style.display = "none";
  } else {
    const map = {
      t2:  { titleId: "g-t2-title",  cbarId: "g-t2-cbar",  lblId: "g-t2-cbar-labels",  icon: "🌡️" },
      ir:  { titleId: "g-ir-title",  cbarId: "g-ir-cbar",  lblId: "g-ir-cbar-labels",  icon: "☁️" },
      olr: { titleId: "g-olr-title", cbarId: "g-olr-cbar", lblId: "g-olr-cbar-labels", icon: "🌧️" },
      sst: { titleId: "g-sst-title", cbarId: "g-sst-cbar", lblId: "g-sst-cbar-labels", icon: "🌊" },
      ocn: { titleId: "g-ocn-title", cbarId: "g-ocn-cbar", lblId: "g-ocn-cbar-labels", icon: "🌀" },
      lai: { titleId: "g-esm-title", cbarId: "g-esm-cbar", lblId: "g-esm-cbar-labels", icon: "🌿" },
    };
    const m = map[p];
    const srcTitle = m ? (document.getElementById(m.titleId)?.textContent || p.toUpperCase()) : p.toUpperCase();
    if (titleEl) titleEl.textContent = `${m ? m.icon : "🌍"} ${srcTitle}`;
    if (cbarWrap && m) {
      const srcCbar = document.getElementById(m.cbarId);
      const srcLbl = document.getElementById(m.lblId);
      if (cbarEl && srcCbar) cbarEl.style.background = srcCbar.style.background;
      if (cbarLbl && srcLbl) cbarLbl.innerHTML = srcLbl.innerHTML;
      cbarWrap.style.display = "block";
    }
  }
  const ts = document.getElementById("globeTheaterStream");
  if (ts && !hasStream) ts.getContext("2d").clearRect(0, 0, ts.width, ts.height);
}

function switchTheaterPanel(panel) {
  _theaterPanel = panel || "himawari";
  _syncTheaterHUD();
  markHeroDirty();
  _lastRenderKey = "";
  _lastHeroKey = "";
}

function openGlobeTheater(panel = "himawari") {
  const el = document.getElementById("hima-theater");
  if (!el) return;
  _theaterPanel = panel || "himawari";
  el.style.display = "flex";
  _theaterOpen = true;
  _syncTheaterHUD();
  markHeroDirty();
  _lastRenderKey = "";
  _lastHeroKey = "";
  resetStreamParticles();
  const ts = document.getElementById("globeTheaterStream");
  if (ts) ts.getContext("2d").clearRect(0, 0, ts.width, ts.height);
}
function openHimawariTheater() { openGlobeTheater("himawari"); }
function closeHimawariTheater() {
  const el = document.getElementById("hima-theater");
  if (el) el.style.display = "none";
  _theaterOpen = false;
  _lastRenderKey = "";
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  }
}
function toggleBrowserFullscreen() {
  const el = document.getElementById("hima-theater");
  if (!el) return;
  if (!document.fullscreenElement) {
    el.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
}
window.addEventListener("keydown", e => {
  if (e.key === "Escape" && _theaterOpen) closeHimawariTheater();
});
window.addEventListener("resize", () => {
  if (_theaterOpen) { markHeroDirty(); _lastRenderKey = ""; _lastHeroKey = ""; }
});
document.addEventListener("fullscreenchange", () => {
  if (_theaterOpen) { markHeroDirty(); _lastRenderKey = ""; _lastHeroKey = ""; }
});

let _heroDirty = true;
function markHeroDirty() { _heroDirty = true; }

function _hash3i(ix, iy, iz) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 1274126177)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296.0;
}

function _sphereNoise(x, y, z) {
  const x0 = Math.floor(x), y0 = Math.floor(y), z0 = Math.floor(z);
  const fx = x - x0, fy = y - y0, fz = z - z0;
  const u = fx * fx * (3.0 - 2.0 * fx);
  const v = fy * fy * (3.0 - 2.0 * fy);
  const w = fz * fz * (3.0 - 2.0 * fz);
  const c000 = _hash3i(x0, y0, z0),     c100 = _hash3i(x0 + 1, y0, z0);
  const c010 = _hash3i(x0, y0 + 1, z0), c110 = _hash3i(x0 + 1, y0 + 1, z0);
  const c001 = _hash3i(x0, y0, z0 + 1), c101 = _hash3i(x0 + 1, y0, z0 + 1);
  const c011 = _hash3i(x0, y0 + 1, z0 + 1), c111 = _hash3i(x0 + 1, y0 + 1, z0 + 1);
  const x00 = c000 + u * (c100 - c000), x10 = c010 + u * (c110 - c010);
  const x01 = c001 + u * (c101 - c001), x11 = c011 + u * (c111 - c011);
  const y0v = x00 + v * (x10 - x00), y1v = x01 + v * (x11 - x01);
  return y0v + w * (y1v - y0v);
}

function renderHimawariGlobe(geo, targetCanvasId = "globeHimawari") {
  const canvas = document.getElementById(targetCanvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = geo.size;
  if (!MON.raster) {
    ctx.clearRect(0, 0, W, W);
    const g = ctx.createRadialGradient(geo.cx, geo.cy, geo.R*0.2, geo.cx, geo.cy, geo.R);
    g.addColorStop(0, "#12325c"); g.addColorStop(1, "#050b18");
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(geo.cx, geo.cy, geo.R, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#bae6fd"; ctx.font = `${Math.max(13, Math.round(W * 0.028))}px sans-serif`; ctx.textAlign = "center";
    ctx.fillText(LANG === "ja" ? "ライブ出力待機中 (Himawari RGB)" : "Waiting for live output (Himawari RGB)", geo.cx, geo.cy + 4);
    ctx.textAlign = "left";
    return;
  }
  if (!canvas._offCv || canvas._offCv.width !== W || canvas._offCv.height !== W) {
    canvas._offCv = document.createElement("canvas");
    canvas._offCv.width = W; canvas._offCv.height = W;
    canvas._imgData = canvas._offCv.getContext("2d").createImageData(W, W);
  }
  const offCtx = canvas._offCv.getContext("2d");
  const img = canvas._imgData, buf = img.data;
  buf.fill(0);

  const baseMode = document.getElementById("hero-base-mode")?.value || "himawari";
  const useSolar = document.getElementById("hima-solar")?.checked ?? true;
  const useNightIR = document.getElementById("hima-night-ir")?.checked ?? true;
  const useGlint = document.getElementById("hima-glint")?.checked ?? true;
  const useTLE = document.getElementById("hima-tle")?.checked ?? true;
  const useBorders = document.getElementById("hima-borders")?.checked ?? true;
  const useUrban = document.getElementById("hima-urban")?.checked ?? true;
  const drawGrid = document.getElementById("globe-grid")?.checked ?? true;

  const lon0 = GLOBE_VIEW.lon0;
  const lat0Rad = GLOBE_VIEW.lat0 * Math.PI / 180;
  const lon0Rad = lon0 * Math.PI / 180;
  const vx = Math.cos(lat0Rad) * Math.cos(lon0Rad);
  const vy = Math.cos(lat0Rad) * Math.sin(lon0Rad);
  const vz = Math.sin(lat0Rad);

  const declDeg = Number(MON.solarDeclDeg || 0.0);
  const baseSubLon = GLOBE_VIEW.displaySubsolarLon !== null
    ? GLOBE_VIEW.displaySubsolarLon
    : (GLOBE_VIEW.subsolarLon !== null ? GLOBE_VIEW.subsolarLon : 140.0);
  const subLonDeg = wrapLonDeg(baseSubLon);
  const declRad = declDeg * Math.PI / 180;
  const subLonRad = subLonDeg * Math.PI / 180;
  const sx = Math.cos(declRad) * Math.cos(subLonRad);
  const sy = Math.cos(declRad) * Math.sin(subLonRad);
  const sz = Math.sin(declRad);

  // Half-vector h = normalize(s + v) for physical Cox-Munk ocean sunglint
  let hx = sx + vx, hy = sy + vy, hz = sz + vz;
  const hNorm = Math.hypot(hx, hy, hz) || 1.0;
  hx /= hNorm; hy /= hNorm; hz /= hNorm;

  const sunInfo = document.getElementById("hima-sun-info");
  if (sunInfo) {
    const hasVec = (MON.rawWindU && MON.rawWindV) || (MON.rawOcnU && MON.rawOcnV);
    const hasTLE = !!(MON.rawLight || MON.rawSprite);
    if (LANG === "ja") {
      const tleMsg = hasTLE ? "・⚡雷/スプライト連動" : "・⚡雷/スプライト待機";
      sunInfo.textContent = `太陽直下点: lat ${declDeg>=0?"+":""}${declDeg.toFixed(1)}°, lon ${subLonDeg>=0?"+":""}${subLonDeg.toFixed(1)}° | ` +
        (hasVec ? "物理雲(LWP/IWP)・波高・風/海流" : "旧プレビュー互換") + tleMsg;
    } else {
      const tleMsg = hasTLE ? " · ⚡TLE active" : " · ⚡TLE standby";
      sunInfo.textContent = `Subsolar: lat ${declDeg>=0?"+":""}${declDeg.toFixed(1)}°, lon ${subLonDeg>=0?"+":""}${subLonDeg.toFixed(1)}° | ` +
        (hasVec ? "LWP/IWP clouds · waves · wind/currents" : "legacy preview") + tleMsg;
    }
  }

  const rH = MON.raster.height || 360, rW = MON.raster.width || 720;
  const latScale = rH / 180.0, lonScale = rW / 360.0;
  const surf = MON.rawSurf, coast = MON.rawCoast, laiU8 = MON.rawLAI, hcanU8 = MON.rawHCanopy, soilwU8 = MON.rawSoilWet;
  const seaIce = MON.rawSeaIce, ocnWet = MON.rawOcnWet;
  const lwpU8 = MON.rawLWP, iwpU8 = MON.rawIWP, irU8 = MON.rawIR;
  const sweU8 = MON.rawSWE, ztU8 = MON.rawZTopo, depthU8 = MON.rawDepth, waveU8 = MON.rawWave;
  const lightU8 = useTLE ? MON.rawLight : null;
  const spriteU8 = useTLE ? MON.rawSprite : null;
  const elvesU8 = useTLE ? MON.rawElves : null;
  const bjetU8 = useTLE ? MON.rawBJet : null;
  const gjetU8 = useTLE ? MON.rawGJet : null;
  const natIdU8 = MON.rawNationId;
  const borderU8 = useBorders ? MON.rawBorder : null;
  const urbanU8 = useUrban ? MON.rawUrban : null;
  const twinkleTick = Math.floor(performance.now() / 130);
  const deg2rad = Math.PI / 180.0;

  for (let p = 0; p < geo.count; p++) {
    const fy = Math.max(0, Math.min(rH - 1.0001, (90.0 - geo.latVal[p]) * latScale));
    const lon = wrapLonDeg(lon0 + geo.dlonDeg[p]);
    const fx = ((lon + 180.0) * lonScale) % rW;
    const y0 = fy | 0, y1 = y0 + 1 < rH ? y0 + 1 : rH - 1, wy = fy - y0;
    const x0 = fx | 0, x1 = x0 + 1 < rW ? x0 + 1 : 0, wx = fx - x0;
    const w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy;
    const i00 = y0 * rW + x0, i10 = y0 * rW + x1, i01 = y1 * rW + x0, i11 = y1 * rW + x1;
    const row = Math.min(rH - 1, Math.round(fy));
    const col = Math.round(fx) % rW;
    const gIdx = row * rW + col;
    const Z = geo.zVal[p];
    const st = surf[gIdx];
    const isWet = ocnWet ? (ocnWet[gIdx] === 1) : (st === 0);

    if (baseMode === "dark") {
      // earth.nullschool.net dark sphere base for high-contrast streamlines
      const sh = geo.shade[p];
      let r, g, b;
      if (isWet) {
        r = 7 * sh; g = 14 * sh; b = 28 * sh;
        if (seaIce) {
          const iceV = seaIce[i00]*w00 + seaIce[i10]*w10 + seaIce[i01]*w01 + seaIce[i11]*w11;
          if (iceV > 40) {
            const fi = Math.min(1, (iceV - 40) / 160);
            r = r*(1-fi) + 46*sh*fi; g = g*(1-fi) + 64*sh*fi; b = b*(1-fi) + 86*sh*fi;
          }
        }
      } else if (st === 2) {
        r = 42 * sh; g = 52 * sh; b = 66 * sh;
      } else {
        r = 24 * sh; g = 30 * sh; b = 40 * sh;
      }
      if (coast[gIdx] === 1) { r += 48; g += 62; b += 78; }
      if (borderU8 && borderU8[gIdx] === 1) { r = r * 0.35 + 245 * 0.65; g = g * 0.35 + 190 * 0.65; b = b * 0.35 + 75 * 0.65; }
      if (urbanU8 && !isWet && st === 1) {
        const uV = (urbanU8[i00]*w00 + urbanU8[i10]*w10 + urbanU8[i01]*w01 + urbanU8[i11]*w11) / 255.0;
        if (uV > 0.14) { const gl = Math.pow(uV, 1.3) * 0.95; r = Math.min(255, r + gl * 255); g = Math.min(255, g + gl * 188); b = Math.min(255, b + gl * 78); }
      }
      if (drawGrid && (Math.abs(geo.latVal[p] % 30) < 0.7 || Math.abs((lon + 360) % 30) < 0.7)) {
        r += 16; g += 24; b += 34;
      }
      const o = geo.pixIdx[p];
      buf[o] = Math.min(255, r); buf[o+1] = Math.min(255, g); buf[o+2] = Math.min(255, b); buf[o+3] = 255;
      continue;
    }

    // --- HIMAWARI-8/9 TRUE-COLOR RGB PHYSICAL SYNTHESIS (bilinear continuous fields) ---
    const latRad = geo.latVal[p] * deg2rad;
    const lonRad = lon * deg2rad;
    const cosLat = Math.cos(latRad);
    const nx = cosLat * Math.cos(lonRad);
    const ny = cosLat * Math.sin(lonRad);
    const nz = Math.sin(latRad);
    const mu0 = useSolar ? (nx * sx + ny * sy + nz * sz) : 0.78;

    // 1. Surface spectral albedo (R, G, B in 0..1)
    let sr, sg, sb;
    let glintAdd = 0.0;
    if (isWet) {
      // Bathymetry-aware deep navy -> turquoise continental shelf
      const dRaw = depthU8 ? (depthU8[i00]*w00 + depthU8[i10]*w10 + depthU8[i01]*w01 + depthU8[i11]*w11) : 159.0;
      const depthM = (dRaw / 255.0) * 4000.0;
      const shallow = Math.exp(-depthM / 220.0);
      sr = 0.025 + 0.055 * shallow;
      sg = 0.085 + 0.240 * shallow;
      sb = 0.210 + 0.260 * shallow;

      // Significant wave height H_s -> sea-surface swell/chop texture, broken whitecap crests & Cox-Munk sunglint
      const wRaw = waveU8 ? (waveU8[i00]*w00 + waveU8[i10]*w10 + waveU8[i01]*w01 + waveU8[i11]*w11) : 38.25;
      const hs = (wRaw / 255.0) * 10.0;
      const iceV = seaIce ? (seaIce[i00]*w00 + seaIce[i10]*w10 + seaIce[i01]*w01 + seaIce[i11]*w11) : 0.0;
      const fIce = iceV > 30 ? Math.min(1.0, (iceV - 30) / 145.0) : 0.0;
      const wf = Math.min(1.0, Math.max(0.0, (hs - 0.35) / 4.2)) * (1.0 - fIce);
      let waveChop = 0.0, waveCrest = 1.0;
      if (wf > 0.02) {
        const w1 = _sphereNoise(nx * 96.0 + 3.1, ny * 96.0 - 1.7, nz * 96.0 + 4.3);
        const w2 = _sphereNoise(nx * 245.0 - 8.4, ny * 245.0 + 5.9, nz * 245.0 - 2.6);
        waveChop = (w1 * 0.55 + w2 * 0.45) - 0.5;
        waveCrest = 0.50 + 1.45 * Math.max(0.0, w2 - 0.32) / 0.68;
        sr = Math.max(0.01, sr + wf * waveChop * 0.050);
        sg = Math.max(0.03, sg + wf * waveChop * 0.075);
        sb = Math.max(0.10, sb + wf * waveChop * 0.105);
      }
      const foam = useGlint ? Math.min(0.32, Math.max(0.0, (hs - 1.8) * 0.034) * waveCrest) : 0.0;
      sr = sr * (1 - foam) + 0.88 * foam;
      sg = sg * (1 - foam) + 0.92 * foam;
      sb = sb * (1 - foam) + 0.96 * foam;

      // Sea ice overlay
      if (fIce > 0.0) {
        sr = sr * (1 - fIce) + 0.88 * fIce;
        sg = sg * (1 - fIce) + 0.93 * fIce;
        sb = sb * (1 - fIce) + 0.97 * fIce;
      } else if (useGlint && mu0 > 0.02) {
        const nhBase = Math.max(0.0, nx * hx + ny * hy + nz * hz);
        const nh = Math.max(0.0, Math.min(1.0, nhBase + wf * waveChop * 0.026));
        const sig2 = 0.008 + 0.024 * Math.min(hs / 3.5, 2.5);
        const gVal = Math.exp(-(1.0 - nh * nh) / (2.0 * sig2)) * (0.045 / Math.sqrt(sig2));
        glintAdd = Math.min(0.85, gVal * Math.pow(Math.max(mu0, 0.0), 0.6));
      }
    } else if (st === 2) {
      // Continental ice sheets (Antarctica / Greenland)
      sr = 0.90; sg = 0.94; sb = 0.98;
    } else {
      // Land true color from LAI + elevation + snow cover + canopy-height crown relief
      const laiRaw = laiU8 ? (laiU8[i00]*w00 + laiU8[i10]*w10 + laiU8[i01]*w01 + laiU8[i11]*w11) : 54.6;
      const lai = (laiRaw / 255.0) * 7.0;
      const vf = Math.min(1.0, Math.pow(lai / 5.0, 0.72));
      const ztRaw = ztU8 ? (ztU8[i00]*w00 + ztU8[i10]*w10 + ztU8[i01]*w01 + ztU8[i11]*w11) : 20.4;
      const elev = (ztRaw / 255.0) * 5000.0;
      const rock = Math.min(0.7, Math.max(0.0, (elev - 2200.0) / 2800.0));
      // Moisture/albedo-coupled bare soil (CLM4.5: bright dry desert sand -> dark moist soil) -> grassland -> rainforest emerald
      const swRaw = soilwU8 ? (soilwU8[i00]*w00 + soilwU8[i10]*w10 + soilwU8[i01]*w01 + soilwU8[i11]*w11) / 255.0 : Math.min(1.0, lai / 3.5);
      const dryPow = Math.pow(Math.max(0.0, 1.0 - swRaw), 1.5);
      const soilR = 0.34 + 0.44 * dryPow;
      const soilG = 0.27 + 0.38 * dryPow;
      const soilB = 0.19 + 0.26 * dryPow;
      sr = soilR * (1 - vf) + 0.09 * vf;
      sg = soilG * (1 - vf) + 0.29 * vf;
      sb = soilB * (1 - vf) + 0.12 * vf;
      sr = sr * (1 - rock) + 0.44 * rock;
      sg = sg * (1 - rock) + 0.42 * rock;
      sb = sb * (1 - rock) + 0.39 * rock;
      const sweRaw = sweU8 ? (sweU8[i00]*w00 + sweU8[i10]*w10 + sweU8[i01]*w01 + sweU8[i11]*w11) : 0.0;
      const swe = (sweRaw / 255.0) * 150.0;
      const fSnow = swe > 0.2 ? Math.min(1.0, Math.pow(swe / 25.0, 0.65)) : 0.0;
      const hc = hcanU8
        ? ((hcanU8[i00]*w00 + hcanU8[i10]*w10 + hcanU8[i01]*w01 + hcanU8[i11]*w11) / 255.0) * 35.0
        : Math.min(30.0, lai * 4.5);
      const hf = Math.min(1.0, Math.max(0.0, (hc - 1.2) / 22.0)) * vf * (1.0 - rock) * (1.0 - fSnow);
      if (hf > 0.02) {
        const c1 = _sphereNoise(nx * 140.0 + 7.2, ny * 140.0 - 4.1, nz * 140.0 + 9.6);
        const c2 = _sphereNoise(nx * 320.0 - 11.5, ny * 320.0 + 6.4, nz * 320.0 - 3.8);
        const tuft = (c1 * 0.58 + c2 * 0.42) - 0.5;
        const tx = sx - mu0 * nx, ty = sy - mu0 * ny, tz = sz - mu0 * nz;
        const cSun = _sphereNoise((nx + tx * 0.008) * 140.0 + 7.2, (ny + ty * 0.008) * 140.0 - 4.1, (nz + tz * 0.008) * 140.0 + 9.6);
        const crownRelief = (c1 - cSun) * 1.15;
        const gain = Math.max(0.45, Math.min(1.55, 1.0 + hf * (0.58 * tuft + 0.42 * crownRelief)));
        sr = Math.max(0.02, sr * gain * (1.0 - 0.06 * hf * tuft));
        sg = Math.max(0.05, sg * gain * (1.0 + 0.14 * hf * tuft));
        sb = Math.max(0.02, sb * gain);
      }
      if (fSnow > 0.0) {
        sr = sr * (1 - fSnow) + 0.91 * fSnow;
        sg = sg * (1 - fSnow) + 0.94 * fSnow;
        sb = sb * (1 - fSnow) + 0.97 * fSnow;
      }
      if (urbanU8) {
        const uDay = (urbanU8[i00]*w00 + urbanU8[i10]*w10 + urbanU8[i01]*w01 + urbanU8[i11]*w11) / 255.0;
        if (uDay > 0.18) {
          const uM = Math.min(0.85, (uDay - 0.18) / 0.82);
          sr = sr * (1 - 0.60 * uM) + 0.42 * 0.60 * uM;
          sg = sg * (1 - 0.60 * uM) + 0.39 * 0.60 * uM;
          sb = sb * (1 - 0.60 * uM) + 0.40 * 0.60 * uM;
        }
      }
    }

    // 2. Cloud reflectance from LWP & IWP (two-stream reflectance tau/(tau+6.5)) or OLR fallback
    let alphaCld = 0.0, cirrusFrac = 0.0;
    const irRaw = irU8 ? (irU8[i00]*w00 + irU8[i10]*w10 + irU8[i01]*w01 + irU8[i11]*w11) : null;
    if (lwpU8 && iwpU8) {
      const lwpRaw = lwpU8[i00]*w00 + lwpU8[i10]*w10 + lwpU8[i01]*w01 + lwpU8[i11]*w11;
      const iwpRaw = iwpU8[i00]*w00 + iwpU8[i10]*w10 + iwpU8[i01]*w01 + iwpU8[i11]*w11;
      const lwp = (lwpRaw / 255.0) * 400.0;
      const iwp = (iwpRaw / 255.0) * 200.0;
      const tauL = 0.085 * lwp;
      const tauI = 0.038 * iwp;
      const tau = tauL + tauI;
      // Physical two-stream cloud reflectance R = tau / (tau + 7.7) (Bohren 1987, g ~ 0.87),
      // matching Himawari-8/9 TrueColor transparency over subtropical clear-sky oceans while
      // capping peak cloud luminance below pure white so dayside lightning flashes stay clearly visible.
      const reflLin = tau / (tau + 6.8);
      alphaCld = Math.min(0.91, reflLin * 0.97);
      cirrusFrac = tau > 0.05 ? (tauI / tau) : 0.0;
    } else if (irRaw !== null) {
      const olrV = 110.0 + (irRaw / 255.0) * 210.0;
      alphaCld = Math.min(0.88, Math.max(0.0, (255.0 - olrV) / 115.0));
      cirrusFrac = 0.35;
    }
    const cldR = 0.91 - 0.04 * cirrusFrac;
    const cldG = 0.93 - 0.01 * cirrusFrac;
    const cldB = 0.96;

    // Combine surface (+ glint attenuated by clouds) and clouds
    const oneMinusC = 1.0 - alphaCld;
    let cr = sr * oneMinusC + cldR * alphaCld + glintAdd * oneMinusC * oneMinusC;
    let cg = sg * oneMinusC + cldG * alphaCld + glintAdd * 0.95 * oneMinusC * oneMinusC;
    let cb = sb * oneMinusC + cldB * alphaCld + glintAdd * 0.85 * oneMinusC * oneMinusC;

    // 3. Solar incidence angle illumination, Rayleigh limb scattering, twilight & night GeoColor IR
    const limb = Math.pow(1.0 - Z, 2.4);
    let r, g, b;
    if (mu0 > 0.0) {
      const illum = Math.pow(mu0, 0.68);
      // Subtle Rayleigh blue airglow on day side + limb
      const rayl = (0.04 + 0.16 * limb) * Math.pow(mu0, 0.35);
      // Warm twilight glow near terminator (0 < mu0 < 0.18)
      const tw = Math.exp(-Math.pow((mu0 - 0.03) / 0.09, 2)) * 0.22;
      r = (cr * illum + rayl * 0.32 + tw * 0.95) * 255.0;
      g = (cg * illum + rayl * 0.56 + tw * 0.42) * 255.0;
      b = (cb * illum + rayl * 1.00 + tw * 0.12) * 255.0;
    } else {
      // Night hemisphere + twilight scatter (-0.11 < mu0 <= 0)
      const tw = Math.exp(-Math.pow((mu0 - 0.01) / 0.065, 2)) * 0.18;
      let nr = 0.018 + (isWet ? 0.0 : 0.016) + tw * 0.85;
      let ng = 0.026 + (isWet ? 0.005 : 0.016) + tw * 0.35;
      let nb = 0.055 + (isWet ? 0.018 : 0.014) + tw * 0.18 + limb * 0.04;
      if (useNightIR && irRaw !== null) {
        const olrV = 110.0 + (irRaw / 255.0) * 210.0;
        const irCld = Math.min(1.0, Math.max(0.0, (250.0 - olrV) / 120.0));
        nr += irCld * 0.24;
        ng += irCld * 0.31;
        nb += irCld * 0.44;
      }
      r = nr * 255.0; g = ng * 255.0; b = nb * 255.0;
    }

    if (spriteU8) {
      const sRaw = spriteU8[i00]*w00 + spriteU8[i10]*w10 + spriteU8[i01]*w01 + spriteU8[i11]*w11;
      if (sRaw > 28 && mu0 < 0.12) {
        const sn = Math.min(1.0, (sRaw - 28) / 210.0);
        // Subtle diffuse mesospheric halo on night/twilight side (crisp vertical filaments drawn on 2D overlay)
        const vis = mu0 < 0.05 ? 0.35 : 0.14;
        const sAmp = sn * vis;
        r += sAmp * 210.0;
        g += sAmp * 22.0;
        b += sAmp * 68.0;
      }
    }

    if (urbanU8 && !isWet && st === 1) {
      const uVal = (urbanU8[i00]*w00 + urbanU8[i10]*w10 + urbanU8[i01]*w01 + urbanU8[i11]*w11) / 255.0;
      if (uVal > 0.14 && mu0 < 0.10) {
        // Night-side Black Marble anthropogenic city lights attenuated smoothly by thick cloud optical depth
        const nightVis = Math.min(1.0, (0.10 - mu0) / 0.14) * (1.0 - 0.68 * alphaCld);
        const glow = Math.pow(uVal, 1.32) * nightVis;
        r += glow * 255.0;
        g += glow * 195.0;
        b += glow * 85.0;
      } else if (uVal > 0.50 && mu0 >= 0.10) {
        const dayRing = (uVal - 0.50) * 2.0 * (1.0 - 0.72 * alphaCld) * 0.25;
        r = r * (1 - dayRing) + 245 * dayRing;
        g = g * (1 - dayRing) + 190 * dayRing;
        b = b * (1 - dayRing) + 95 * dayRing;
      }
    }

    if (borderU8 && borderU8[gIdx] === 1 && !isWet && st >= 1) {
      const bVis = (1.0 - 0.45 * alphaCld) * (mu0 > 0.0 ? 0.76 : 0.65);
      const nCode = natIdU8 ? natIdU8[gIdx] : 0;
      const br = (nCode % 2 === 0) ? 250.0 : 255.0;
      const bg = (nCode % 3 === 0) ? 225.0 : 196.0;
      const bb = 95.0;
      r = r * (1 - bVis) + br * bVis;
      g = g * (1 - bVis) + bg * bVis;
      b = b * (1 - bVis) + bb * bVis;
    }

    if (drawGrid && (Math.abs(geo.latVal[p] % 30) < 0.65 || Math.abs((lon + 360) % 30) < 0.65)) {
      r = r * 0.88 + 24; g = g * 0.88 + 38; b = b * 0.88 + 54;
    }
    const o = geo.pixIdx[p];
    buf[o] = Math.max(0, Math.min(255, r));
    buf[o+1] = Math.max(0, Math.min(255, g));
    buf[o+2] = Math.max(0, Math.min(255, b));
    buf[o+3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  ctx.clearRect(0, 0, W, W);
  const halo = ctx.createRadialGradient(geo.cx, geo.cy, geo.R*0.92, geo.cx, geo.cy, geo.R*1.09);
  halo.addColorStop(0, "rgba(96,165,250,0.42)");
  halo.addColorStop(0.55, "rgba(56,189,248,0.16)");
  halo.addColorStop(1, "rgba(56,189,248,0)");
  ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(geo.cx, geo.cy, geo.R*1.09, 0, Math.PI*2); ctx.fill();
  ctx.drawImage(canvas._offCv, 0, 0);

  // Red glowing volcanic eruption markers on RGB globe for active CMIP7 historical eruptions
  if (typeof EDU !== "undefined" && EDU.volcanoes && EDU.volcanoes.length && EDU.currentSimYear != null) {
    const sy = EDU.currentSimYear;
    const sinL0v = Math.sin(lat0Rad), cosL0v = Math.cos(lat0Rad);
    const scV = geo.R / 150.0;
    ctx.save();
    for (const v of EDU.volcanoes) {
      const age = sy - v.year;
      if (age < -0.05 || age > 1.6) continue;
      const phi = v.lat * deg2rad, dl = (v.lon - lon0) * deg2rad;
      const z = sinL0v * Math.sin(phi) + cosL0v * Math.cos(phi) * Math.cos(dl);
      if (z <= 0.03) continue;
      const px = geo.cx + geo.R * Math.cos(phi) * Math.sin(dl);
      const py = geo.cy - geo.R * (cosL0v * Math.sin(phi) - sinL0v * Math.cos(phi) * Math.cos(dl));
      const fade = Math.max(0.15, 1.0 - Math.max(0, age) / 1.6);
      const pulse = 0.85 + 0.25 * Math.sin(performance.now() / 180);
      const mag = Math.min(2.2, 0.7 + 0.55 * Math.log10(1.0 + v.so2));
      const rGlow = scV * 11.0 * mag * pulse;
      const rg = ctx.createRadialGradient(px, py, 0, px, py, rGlow);
      rg.addColorStop(0, `rgba(255, 55, 55, ${(0.95 * fade).toFixed(2)})`);
      rg.addColorStop(0.45, `rgba(239, 68, 68, ${(0.55 * fade).toFixed(2)})`);
      rg.addColorStop(1, "rgba(220, 38, 38, 0)");
      ctx.fillStyle = rg; ctx.beginPath(); ctx.arc(px, py, rGlow, 0, Math.PI * 2); ctx.fill();
      const tri = scV * 4.8 * mag;
      ctx.fillStyle = `rgba(255, 45, 45, ${fade.toFixed(2)})`;
      ctx.strokeStyle = `rgba(255, 235, 200, ${(0.9 * fade).toFixed(2)})`;
      ctx.lineWidth = Math.max(1.0, scV * 1.0);
      ctx.beginPath();
      ctx.moveTo(px, py - tri); ctx.lineTo(px + tri * 0.9, py + tri * 0.75); ctx.lineTo(px - tri * 0.9, py + tri * 0.75); ctx.closePath();
      ctx.fill(); ctx.stroke();
      if (W >= 280) {
        ctx.font = `bold ${Math.max(10, Math.round(scV * 10))}px sans-serif`;
        ctx.fillStyle = `rgba(254, 202, 202, ${fade.toFixed(2)})`;
        ctx.textAlign = "center";
        ctx.fillText(`🌋 ${v.name}`, px, py - tri - 4);
      }
    }
    ctx.restore();
  }

  // Crisp 2D additive overlay for bright lightning cores, red sprites, ELVES EMP rings, Blue Jets & Gigantic Jets
  if (useTLE && (lightU8 || spriteU8 || elvesU8 || bjetU8 || gjetU8)) {
    const sinL0 = Math.sin(lat0Rad), cosL0 = Math.cos(lat0Rad);
    const stepLat = Math.max(2, Math.floor(rH / 45));
    const stepLon = Math.max(2, Math.floor(rW / 90));
    const sc = geo.R / 168.0;
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (let rr = 1; rr < rH - 1; rr += stepLat) {
      const latD = 90.0 - (rr + 0.5) * (180.0 / rH);
      const phi = latD * deg2rad;
      const sinP = Math.sin(phi), cosP = Math.cos(phi);
      const stepLonLat = Math.min(rW, Math.max(stepLon, Math.round(stepLon / Math.max(0.06, cosP))));
      for (let cc = 0; cc < rW; cc += stepLonLat) {
        const gi = rr * rW + cc;
        const lv = lightU8 ? lightU8[gi] : 0;
        const sv = spriteU8 ? spriteU8[gi] : 0;
        const ev = elvesU8 ? elvesU8[gi] : 0;
        const bv = bjetU8 ? bjetU8[gi] : 0;
        const gv = gjetU8 ? gjetU8[gi] : 0;
        if (lv < 75 && sv < 42 && ev < 45 && bv < 38 && gv < 24) continue;
        const lonD = (cc + 0.5) * (360.0 / rW) - 180.0;
        const dl = (lonD - lon0) * deg2rad;
        const z = sinL0 * sinP + cosL0 * cosP * Math.cos(dl);
        if (z <= 0.04) continue;
        const px = geo.cx + geo.R * cosP * Math.sin(dl);
        const py = geo.cy - geo.R * (cosL0 * sinP - sinL0 * cosP * Math.cos(dl));
        const muC = useSolar ? (cosP * Math.cos(lonD * deg2rad) * sx + cosP * Math.sin(lonD * deg2rad) * sy + sinP * sz) : 0.78;
        const hSeed = (((rr * 73856093) ^ (cc * 19349663) ^ (twinkleTick * 83492791)) >>> 0) & 255;
        const dxC = px - geo.cx, dyC = py - geo.cy;
        const dNorm = Math.hypot(dxC, dyC) || 1.0;
        const ux = dxC / dNorm, uy = dyC / dNorm;
        const limbFactor = Math.sqrt(Math.max(0.05, 1.0 - z * z));
        // 1. Lightning (crisp intermittent optical flash pulses, zero persistent tint)
        const lHash = (((rr * 2654435761) ^ (cc * 2246822519) ^ (twinkleTick * 3266489917)) >>> 0) & 255;
        const lFrac = lv > 45 ? Math.min(1.0, (lv - 45) / 185.0) : 0.0;
        const lThresh = 247 - Math.round(lFrac * 42);
        if (lv > 45 && lHash > lThresh) {
          const lInt = Math.min(1.0, lFrac * (0.55 + 0.45 * ((lHash - lThresh) / Math.max(1, 255 - lThresh)))) * (muC < 0.10 ? 1.0 : 0.72);
          const rad = sc * (3.0 + 5.2 * lInt);
          const gr = ctx.createRadialGradient(px, py, 0, px, py, rad);
          gr.addColorStop(0, `rgba(255,255,255,${Math.min(1.0, 0.98 * lInt).toFixed(2)})`);
          gr.addColorStop(0.28, `rgba(186,230,253,${(0.70 * lInt).toFixed(2)})`);
          gr.addColorStop(1, "rgba(56,189,248,0)");
          ctx.fillStyle = gr;
          ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();
        }
        // 2. Red Sprites (crisp vertical crimson-red filaments standing radially upward + compact head)
        if (sv >= 42 && hSeed > 135) {
          const sInt = Math.min(1.0, (sv - 42) / 150.0) * (muC < 0.08 ? 1.0 : (muC < 0.25 ? 0.55 : 0.22));
          const liftBase = sc * 1.4 * Math.max(0.28, limbFactor);
          const liftTop = sc * (6.5 + 7.5 * sInt) * Math.max(0.32, limbFactor);
          const bx0 = px + ux * liftBase, by0 = py + uy * liftBase;
          const sx2 = px + ux * liftTop, sy2 = py + uy * liftTop;
          // Tangent unit vector perpendicular to vertical radial direction
          const tx = -uy, ty = ux;
          const spW = sc * (0.9 + 0.9 * sInt);
          // 3 delicate vertical sprite streamers (central column + two flanking carrot tendrils)
          ctx.lineCap = "round";
          ctx.strokeStyle = `rgba(255,48,96,${(0.92 * sInt).toFixed(2)})`;
          ctx.lineWidth = Math.max(1.0, sc * 1.15);
          ctx.beginPath();
          ctx.moveTo(bx0, by0); ctx.lineTo(sx2, sy2);
          ctx.stroke();
          ctx.strokeStyle = `rgba(255,95,130,${(0.62 * sInt).toFixed(2)})`;
          ctx.lineWidth = Math.max(0.75, sc * 0.72);
          ctx.beginPath();
          ctx.moveTo(bx0 + tx * spW * 0.65, by0 + ty * spW * 0.65);
          ctx.lineTo(sx2 + tx * spW - ux * sc * 0.9, sy2 + ty * spW - uy * sc * 0.9);
          ctx.moveTo(bx0 - tx * spW * 0.65, by0 - ty * spW * 0.65);
          ctx.lineTo(sx2 - tx * spW - ux * sc * 0.9, sy2 - ty * spW - uy * sc * 0.9);
          ctx.stroke();
          // Subtle blue lower tendril root + compact red mesospheric cap
          ctx.strokeStyle = `rgba(120,165,255,${(0.42 * sInt).toFixed(2)})`;
          ctx.lineWidth = Math.max(0.75, sc * 0.8);
          ctx.beginPath();
          ctx.moveTo(px, py); ctx.lineTo(bx0, by0);
          ctx.stroke();
          ctx.fillStyle = `rgba(255,70,115,${(0.55 * sInt).toFixed(2)})`;
          ctx.beginPath();
          ctx.ellipse(sx2, sy2, sc * (1.8 + 1.4 * sInt), sc * (0.85 + 0.55 * sInt) * Math.max(0.25, z), Math.atan2(uy, ux) + Math.PI * 0.5, 0, Math.PI * 2);
          ctx.fill();
        }
        // 3. ELVES (thick hollow-center annular EMP disk hugging spherical ~90 km D-region shell)
        if (ev >= 45 && ((hSeed + 91) & 255) > 155) {
          const eInt = Math.min(1.0, (ev - 45) / 155.0) * (muC < 0.05 ? 0.95 : (muC < 0.20 ? 0.45 : 0.15));
          const phase = ((twinkleTick + rr * 3 + cc) % 6) / 5.0;
          const rOuter = sc * (7.5 + 11.5 * phase) * (0.70 + 0.35 * eInt);
          const rInner = rOuter * (0.34 + 0.16 * phase);
          const rotAng = Math.atan2(uy, ux) + Math.PI * 0.5;
          const liftE = sc * 5.2 * limbFactor;
          const ex2 = px + ux * liftE, ey2 = py + uy * liftE;
          const alphaE = 0.90 * eInt * (1.0 - 0.50 * phase);
          ctx.save();
          ctx.translate(ex2, ey2);
          ctx.rotate(rotAng);
          ctx.scale(1.0, Math.max(0.18, z));
          const eg = ctx.createRadialGradient(0, 0, rInner * 0.72, 0, 0, rOuter);
          eg.addColorStop(0.0, "rgba(255,110,65,0)");
          eg.addColorStop(0.24, "rgba(255,110,65,0)");
          eg.addColorStop(0.45, `rgba(255,118,72,${(alphaE * 0.92).toFixed(2)})`);
          eg.addColorStop(0.70, `rgba(255,58,64,${(alphaE * 0.78).toFixed(2)})`);
          eg.addColorStop(0.88, `rgba(230,32,78,${(alphaE * 0.36).toFixed(2)})`);
          eg.addColorStop(1.0, "rgba(210,20,65,0)");
          ctx.fillStyle = eg;
          ctx.beginPath();
          ctx.arc(0, 0, rOuter, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
        // 4. Blue Jets (narrow vertical cobalt-blue stratospheric cone & beam rising from cloud top)
        if (bv >= 38 && ((hSeed + 173) & 255) > 145) {
          const bInt = Math.min(1.0, (bv - 38) / 150.0) * (muC < 0.12 ? 0.95 : 0.45);
          const liftB = sc * (4.5 + 5.5 * bInt) * Math.max(0.30, limbFactor);
          const bx2 = px + ux * liftB, by2 = py + uy * liftB;
          const txB = -uy, tyB = ux;
          const halfW = sc * (0.85 + 0.75 * bInt);
          // Narrow upward cobalt-blue cone (no circular blob)
          const bg = ctx.createLinearGradient(px, py, bx2, by2);
          bg.addColorStop(0, `rgba(147,215,255,${(0.95 * bInt).toFixed(2)})`);
          bg.addColorStop(0.55, `rgba(59,130,246,${(0.75 * bInt).toFixed(2)})`);
          bg.addColorStop(1, `rgba(37,99,235,0)`);
          ctx.fillStyle = bg;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(bx2 + txB * halfW, by2 + tyB * halfW);
          ctx.lineTo(bx2 - txB * halfW, by2 - tyB * halfW);
          ctx.closePath();
          ctx.fill();
          ctx.strokeStyle = `rgba(125,211,252,${(0.92 * bInt).toFixed(2)})`;
          ctx.lineWidth = Math.max(0.9, sc * 1.0);
          ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(bx2, by2); ctx.stroke();
        }
        // 5. Gigantic Jets (tall vertical cloud-to-ionosphere bridge: blue trunk -> violet/crimson forks)
        if (gv >= 24 && ((hSeed + 221) & 255) > 160) {
          const gInt = Math.min(1.0, (gv - 24) / 140.0) * (muC < 0.10 ? 1.0 : 0.35);
          const liftG = sc * (8.5 + 8.5 * gInt) * Math.max(0.34, limbFactor);
          const gxMid = px + ux * (liftG * 0.52), gyMid = py + uy * (liftG * 0.52);
          const gx2 = px + ux * liftG, gy2 = py + uy * liftG;
          const txG = -uy, tyG = ux;
          const forkW = sc * (1.2 + 1.0 * gInt);
          const lg = ctx.createLinearGradient(px, py, gx2, gy2);
          lg.addColorStop(0, `rgba(56,189,248,${(0.95 * gInt).toFixed(2)})`);
          lg.addColorStop(0.45, `rgba(139,92,246,${(0.92 * gInt).toFixed(2)})`);
          lg.addColorStop(1, `rgba(255,45,105,${(0.95 * gInt).toFixed(2)})`);
          ctx.strokeStyle = lg;
          ctx.lineWidth = Math.max(1.2, sc * 1.45);
          ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(gx2, gy2); ctx.stroke();
          // Vertical upward upper-mesospheric branches (carrot/tree crown, no circular blob)
          ctx.strokeStyle = `rgba(244,63,94,${(0.75 * gInt).toFixed(2)})`;
          ctx.lineWidth = Math.max(0.8, sc * 0.85);
          ctx.beginPath();
          ctx.moveTo(gxMid, gyMid); ctx.lineTo(gx2 + txG * forkW, gy2 + tyG * forkW);
          ctx.moveTo(gxMid, gyMid); ctx.lineTo(gx2 - txG * forkW, gy2 - tyG * forkW);
          ctx.stroke();
          // Thin foreshortened ionospheric contact disk at tip
          ctx.fillStyle = `rgba(255,70,115,${(0.55 * gInt).toFixed(2)})`;
          ctx.beginPath();
          ctx.ellipse(gx2, gy2, sc * (2.0 + 1.4 * gInt), sc * (0.75 + 0.45 * gInt) * Math.max(0.20, z), Math.atan2(uy, ux) + Math.PI * 0.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }
}

/* --- EARTH.NULLSCHOOL.NET LONG SILKY SPHERICAL RIBBON STREAMLINES --- */
const STREAM_STATE = { mini: [], wind: [], jet: [] };
const _TRAIL_LEN = 52;

function _spawnParticle(isOcean) {
  for (let tries = 0; tries < 16; tries++) {
    const u = Math.random() * 2 - 1;
    const lat = Math.asin(Math.max(-0.985, Math.min(0.985, u))) * (180 / Math.PI);
    const lon = Math.random() * 360 - 180;
    if (isOcean && MON.raster && (MON.rawOcnWet || MON.rawSurf)) {
      const rH = MON.raster.height || 360, rW = MON.raster.width || 720;
      const row = Math.max(0, Math.min(rH - 1, Math.floor((90 - lat) * (rH / 180))));
      const col = Math.max(0, Math.min(rW - 1, Math.floor((lon + 180) * (rW / 360))));
      const gi = row * rW + col;
      const wet = MON.rawOcnWet ? (MON.rawOcnWet[gi] === 1) : (MON.rawSurf[gi] === 0);
      if (!wet) continue;
    }
    const maxAge = 160 + Math.floor(Math.random() * 140);
    return { lat, lon, age: Math.floor(Math.random() * 50), maxAge, dying: false, trail: [[lat, lon]], spd: 0.0 };
  }
  return { lat: (Math.random() - 0.5) * 140, lon: Math.random() * 360 - 180, age: 0, maxAge: 180, dying: false, trail: [], spd: 0.0 };
}

function onOcnPanelModeChange(doReset = true) {
  if (doReset) {
    _lastRenderKey = "";
    resetStreamParticles();
  }
  const mode = document.getElementById("ocn-panel-mode")?.value || "ocean";
  const ocnT = document.getElementById("g-ocn-title");
  const ocnL = document.getElementById("g-ocn-cbar-labels");
  const showWind = (mode === "wind") || (MON.raster && MON.raster.ocn_is_wind);
  if (showWind) {
    if (ocnT) ocnT.innerHTML = LANG === "ja" ? "850hPa風速 |u<sub>850</sub>|" : "850 hPa Wind |u<sub>850</sub>|";
    if (ocnL) ocnL.innerHTML = "<span>0</span><span>7.5</span><span>15</span><span>22.5</span><span>30+ m/s</span>";
  } else {
    if (ocnT) ocnT.innerHTML = LANG === "ja" ? "表層海流速 |u<sub>ocn</sub>|" : "Ocean Current |u<sub>ocn</sub>|";
    if (ocnL) ocnL.innerHTML = "<span>0.0</span><span>0.3</span><span>0.6</span><span>0.9</span><span>1.2+ m/s</span>";
  }
}

function resetStreamParticles() {
  const ocnMode = document.getElementById("ocn-panel-mode")?.value || "ocean";
  const isOcnM = (ocnMode === "ocean") && !(MON.raster && MON.raster.ocn_is_wind);
  STREAM_STATE.mini = [];
  STREAM_STATE.wind = [];
  STREAM_STATE.jet = [];
  for (let i = 0; i < 680; i++) STREAM_STATE.mini.push(_spawnParticle(isOcnM));
  for (let i = 0; i < 520; i++) STREAM_STATE.wind.push(_spawnParticle(false));
  for (let i = 0; i < 480; i++) STREAM_STATE.jet.push(_spawnParticle(false));
  for (const cid of ["globeOCNStream", "globeT2Stream", "globePrecipStream", "eduGlobeSSTStream", "eduGlobeT2Stream", "eduGlobePrecipStream", "globeTheaterStream"]) {
    const c = document.getElementById(cid);
    if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
  }
}

function _sampleVec(lat, lon, uArr, vArr, vMax) {
  const rH = MON.raster.height || 360, rW = MON.raster.width || 720;
  const fy = Math.max(0, Math.min(rH - 1.001, (90.0 - lat) * (rH / 180.0)));
  const fx = ((((lon + 180.0) % 360.0) + 360.0) % 360.0) * (rW / 360.0);
  const y0 = Math.floor(fy), y1 = Math.min(rH - 1, y0 + 1), wy = fy - y0;
  const x0 = Math.floor(fx) % rW, x1 = (x0 + 1) % rW, wx = fx - Math.floor(fx);
  const i00 = y0 * rW + x0, i10 = y0 * rW + x1, i01 = y1 * rW + x0, i11 = y1 * rW + x1;
  const u8 = (uArr[i00]*(1-wx) + uArr[i10]*wx)*(1-wy) + (uArr[i01]*(1-wx) + uArr[i11]*wx)*wy;
  const v8 = (vArr[i00]*(1-wx) + vArr[i10]*wx)*(1-wy) + (vArr[i01]*(1-wx) + vArr[i11]*wx)*wy;
  return [(u8 / 255.0 * 2.0 - 1.0) * vMax, (v8 / 255.0 * 2.0 - 1.0) * vMax];
}

function _stepStreamCanvas(canvasId, particles, uArr, vArr, vMax, isOcean, size, R, dt, styleMode = "default") {
  const cv = document.getElementById(canvasId);
  if (!cv || !MON.raster) return;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, size, size);
  if (!uArr || !vArr) return;

  const cx = size * 0.5, cy = size * 0.5;
  const lat0 = GLOBE_VIEW.lat0 * Math.PI / 180;
  const lon0 = GLOBE_VIEW.lon0 * Math.PI / 180;
  const sinL0 = Math.sin(lat0), cosL0 = Math.cos(lat0);
  const deg2rad = Math.PI / 180;
  // Sweeping earth.nullschool.net RK2 spherical ribbons (long graceful tails, zero popping!)
  const isJet = (styleMode === "jet");
  const dtClamped = Math.min(dt, 0.045);
  const baseScale = (isOcean ? 38.0 : (isJet ? 0.85 : 1.85)) * dtClamped;
  const refSpd = isOcean ? 0.35 : (isJet ? 28.0 : 9.0);
  const rH = MON.raster.height || 360, rW = MON.raster.width || 720;

  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, R - 1, 0, Math.PI * 2); ctx.clip();
  ctx.lineCap = "round";

  // 5 smooth tapered opacity & width layers from wispy tail to luminous head
  const layers = isJet ? [
    { style: "rgba(254,240,138,0.12)", lw: 0.95, segs: [] },
    { style: "rgba(254,240,138,0.28)", lw: 1.15, segs: [] },
    { style: "rgba(254,249,195,0.50)", lw: 1.35, segs: [] },
    { style: "rgba(255,251,235,0.78)", lw: 1.55, segs: [] },
    { style: "rgba(255,255,255,0.96)", lw: 1.75, segs: [] },
  ] : [
    { style: "rgba(186,230,253,0.11)", lw: 0.90, segs: [] },
    { style: "rgba(186,230,253,0.25)", lw: 1.05, segs: [] },
    { style: "rgba(224,242,254,0.45)", lw: 1.20, segs: [] },
    { style: "rgba(240,249,255,0.72)", lw: 1.35, segs: [] },
    { style: "rgba(255,255,255,0.95)", lw: 1.50, segs: [] },
  ];

  for (let i = 0; i < particles.length; i++) {
    const p = particles[i];
    p.age++;
    if (p.age > p.maxAge || Math.abs(p.lat) > 84.5) p.dying = true;

    if (p.dying) {
      // Smoothly reel in the tail instead of abruptly popping out!
      if (p.trail.length > 0) p.trail.shift();
      if (p.trail.length > 1) p.trail.shift();
      if (p.trail.length < 2) {
        particles[i] = _spawnParticle(isOcean);
        continue;
      }
    } else {
      const [u1, v1] = _sampleVec(p.lat, p.lon, uArr, vArr, vMax);
      const spd1 = Math.hypot(u1, v1);
      if (spd1 < (isOcean ? 0.004 : (isJet ? 3.0 : 0.15))) {
        p.dying = true;
      } else {
        // Gentle sublinear speed boost so slow gyres also draw long readable curves
        const boost = Math.pow(Math.max(spd1 / refSpd, 0.06), -0.32);
        const advScale = baseScale * boost;
        const cosL1 = Math.max(0.18, Math.cos(p.lat * deg2rad));
        const midLat = Math.max(-85, Math.min(85, p.lat + 0.5 * v1 * advScale));
        const midLon = wrapLonDeg(p.lon + (0.5 * u1 * advScale) / cosL1);
        const [u2, v2] = _sampleVec(midLat, midLon, uArr, vArr, vMax);
        const cosLm = Math.max(0.18, Math.cos(midLat * deg2rad));
        const lat2 = Math.max(-85, Math.min(85, p.lat + v2 * advScale));
        const lon2 = wrapLonDeg(p.lon + (u2 * advScale) / cosLm);

        if (isOcean && (MON.rawOcnWet || MON.rawSurf)) {
          const row = Math.max(0, Math.min(rH - 1, Math.floor((90 - lat2) * (rH / 180))));
          const col = Math.max(0, Math.min(rW - 1, Math.floor((lon2 + 180) * (rW / 360))));
          const gi = row * rW + col;
          const wet = MON.rawOcnWet ? (MON.rawOcnWet[gi] === 1) : (MON.rawSurf[gi] === 0);
          if (!wet) {
            p.dying = true;
          } else {
            p.lat = lat2; p.lon = lon2; p.spd = spd1;
            p.trail.push([lat2, lon2]);
            if (p.trail.length > _TRAIL_LEN) p.trail.shift();
          }
        } else {
          p.lat = lat2; p.lon = lon2; p.spd = spd1;
          p.trail.push([lat2, lon2]);
          if (p.trail.length > _TRAIL_LEN) p.trail.shift();
        }
      }
    }

    const tr = p.trail;
    const m = tr.length;
    if (m < 2) continue;
    const head = tr[m - 1];
    const phiH = head[0] * deg2rad, dlH = head[1] * deg2rad - lon0;
    const zH = sinL0 * Math.sin(phiH) + cosL0 * Math.cos(phiH) * Math.cos(dlH);
    const tail = tr[0];
    const phiT = tail[0] * deg2rad, dlT = tail[1] * deg2rad - lon0;
    const zT = sinL0 * Math.sin(phiT) + cosL0 * Math.cos(phiT) * Math.cos(dlT);
    if (zH < -0.22 && zT < -0.22) continue;

    let prevX = null, prevY = null;
    for (let j = 0; j < m; j++) {
      const phi = tr[j][0] * deg2rad, dl = tr[j][1] * deg2rad - lon0;
      const z = sinL0 * Math.sin(phi) + cosL0 * Math.cos(phi) * Math.cos(dl);
      if (z <= 0.01) { prevX = null; continue; }
      const x = cx + R * Math.cos(phi) * Math.sin(dl);
      const y = cy - R * (cosL0 * Math.sin(phi) - sinL0 * Math.cos(phi) * Math.cos(dl));
      if (prevX !== null && Math.hypot(x - prevX, y - prevY) < 24) {
        const frac = j / (m - 1);
        const lb = frac < 0.22 ? 0 : (frac < 0.45 ? 1 : (frac < 0.68 ? 2 : (frac < 0.87 ? 3 : 4)));
        layers[lb].segs.push(prevX, prevY, x, y);
      }
      prevX = x; prevY = y;
    }
  }

  for (let b = 0; b < 5; b++) {
    const arr = layers[b].segs;
    if (!arr.length) continue;
    ctx.beginPath();
    ctx.lineWidth = layers[b].lw;
    ctx.strokeStyle = layers[b].style;
    for (let k = 0; k < arr.length; k += 4) {
      ctx.moveTo(arr[k], arr[k+1]);
      ctx.lineTo(arr[k+2], arr[k+3]);
    }
    ctx.stroke();
  }
  ctx.restore();
}

function wrapLonDeg(lon) {
  return ((((lon + 180) % 360) + 360) % 360) - 180;
}

function renderIdleGlobe(canvasId, kind, geo) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = geo.size;
  if (!canvas._offCv || canvas._offCv.width !== W || canvas._offCv.height !== W) {
    canvas._offCv = document.createElement("canvas");
    canvas._offCv.width = W; canvas._offCv.height = W;
    canvas._imgData = canvas._offCv.getContext("2d").createImageData(W, W);
  }
  const offCtx = canvas._offCv.getContext("2d");
  const img = canvas._imgData, buf = img.data;
  buf.fill(0);
  const drawGrid = document.getElementById("globe-grid")?.checked ?? true;
  const lon0 = GLOBE_VIEW.lon0;
  const baseCol = kind === "t2" ? [24, 62, 130] : (kind === "olr" ? [46, 36, 108] : [18, 76, 86]);

  for (let p = 0; p < geo.count; p++) {
    const lon = wrapLonDeg(lon0 + geo.dlonDeg[p]);
    const sh = geo.shade[p];
    let r = baseCol[0] * sh, g = baseCol[1] * sh, b = baseCol[2] * sh;
    if (drawGrid) {
      const lat = geo.latVal[p];
      if (Math.abs(lat % 30) < 0.9 || Math.abs(((lon + 360) % 30)) < 0.9) {
        r = r * 0.72 + 56; g = g * 0.72 + 95; b = b * 0.72 + 135;
      }
    }
    const o = geo.pixIdx[p];
    buf[o] = r; buf[o + 1] = g; buf[o + 2] = b; buf[o + 3] = 255;
  }
  offCtx.putImageData(img, 0, 0);

  ctx.clearRect(0, 0, W, W);
  const halo = ctx.createRadialGradient(geo.cx, geo.cy, geo.R * 0.90, geo.cx, geo.cy, geo.R * 1.10);
  halo.addColorStop(0, "rgba(56,189,248,0.28)"); halo.addColorStop(1, "rgba(56,189,248,0)");
  ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(geo.cx, geo.cy, geo.R * 1.10, 0, Math.PI * 2); ctx.fill();
  ctx.drawImage(canvas._offCv, 0, 0);
  ctx.beginPath(); ctx.arc(geo.cx, geo.cy, geo.R, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(56,189,248,0.65)"; ctx.lineWidth = 1.4; ctx.stroke();

  ctx.fillStyle = "rgba(15,23,42,0.72)";
  ctx.fillRect(geo.cx - 86, geo.cy - 13, 172, 26);
  ctx.strokeStyle = "rgba(56,189,248,0.45)";
  ctx.strokeRect(geo.cx - 86, geo.cy - 13, 172, 26);
  ctx.fillStyle = "#bae6fd"; ctx.font = "11.5px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(LANG === "ja" ? "出力待機中 (▶実行で描画)" : "Waiting for model output...", geo.cx, geo.cy + 4);
  ctx.textAlign = "left";
}

function renderOneGlobe(canvasId, kind, geo) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  if (!MON.raster) { renderIdleGlobe(canvasId, kind, geo); return; }
  const ctx = canvas.getContext("2d");
  const W = geo.size;
  if (!canvas._offCv || canvas._offCv.width !== W || canvas._offCv.height !== W) {
    canvas._offCv = document.createElement("canvas");
    canvas._offCv.width = W; canvas._offCv.height = W;
    canvas._imgData = canvas._offCv.getContext("2d").createImageData(W, W);
  }
  const offCtx = canvas._offCv.getContext("2d");
  const img = canvas._imgData, buf = img.data;
  buf.fill(0);
  const drawGrid = document.getElementById("globe-grid")?.checked ?? true;
  const lon0 = GLOBE_VIEW.lon0;
  const ocnPanelMode = document.getElementById("ocn-panel-mode")?.value || "ocean";
  const showWindOnOcn = (kind === "ocn") && (ocnPanelMode === "wind" || MON.raster.ocn_is_wind);
  const isOcnGlobe = (kind === "sst") || (kind === "ocn" && !showWindOnOcn);
  const srcVals = kind === "t2" ? MON.rawT2
    : (kind === "ir" ? (MON.rawIR || MON.rawOLR)
    : (kind === "olr" ? MON.rawOLR
    : (kind === "sst" ? (MON.rawSST || MON.rawT2)
    : (kind === "ocn" ? (showWindOnOcn ? (MON.rawWindSpd || MON.rawOcnSpd || MON.rawOLR) : (MON.rawOcnSpd || MON.rawOLR))
    : MON.rawLAI))));
  const isLaiMode = (MON.esmField || "lai") === "lai";
  const maskMode3 = MON.raster.esm_mask_mode || (MON.raster.esm_land_only !== false ? "land" : "global");
  const landOnly3 = maskMode3 === "land";
  const oceanOnly3 = (kind === "lai") && (maskMode3 === "ocean");
  const lut = kind === "t2" ? LUT_T2
    : (kind === "ir" ? LUT_IR
    : (kind === "olr" ? LUT_OLR
    : (kind === "sst" ? LUT_SST
    : (kind === "ocn" ? LUT_OCN
    : (isLaiMode ? LUT_LAI : LUT_ESM)))));
  const surf = MON.rawSurf;
  const ocnWet = MON.rawOcnWet;
  const seaIce = MON.rawSeaIce;
  const coast = ((isOcnGlobe || oceanOnly3) && MON.rawOcnCoast) ? MON.rawOcnCoast : MON.rawCoast;

  const rH = (MON.raster && MON.raster.height) || 360;
  const rW = (MON.raster && MON.raster.width) || 720;
  const latScale = rH / 180.0;
  const lonScale = rW / 360.0;

  for (let p = 0; p < geo.count; p++) {
    const fy = Math.max(0, Math.min(rH - 1.0001, (90.0 - geo.latVal[p]) * latScale));
    const lon = wrapLonDeg(lon0 + geo.dlonDeg[p]);
    const fx = ((lon + 180.0) * lonScale) % rW;
    const y0 = fy | 0, y1 = y0 + 1 < rH ? y0 + 1 : rH - 1, wy = fy - y0;
    const x0 = fx | 0, x1 = x0 + 1 < rW ? x0 + 1 : 0, wx = fx - x0;
    const row = Math.min(rH - 1, Math.round(fy));
    const col = Math.round(fx) % rW;
    const gIdx = row * rW + col;
    const sh = geo.shade[p];

    let r, g, b;
    if (kind === "lai" && landOnly3 && surf[gIdx] === 0) {
      r = 12 * sh; g = 34 * sh; b = 74 * sh; // crisp ocean blue on land-only globe
    } else if (kind === "lai" && landOnly3 && surf[gIdx] === 2) {
      r = 228 * sh; g = 242 * sh; b = 250 * sh; // ice sheets crisp white-cyan
    } else if ((isOcnGlobe || oceanOnly3) && (ocnWet ? ocnWet[gIdx] === 0 : surf[gIdx] !== 0)) {
      if (surf[gIdx] === 2) {
        r = 185 * sh; g = 200 * sh; b = 215 * sh; // ice sheets soft silver on ocean globes
      } else {
        r = 34 * sh; g = 42 * sh; b = 56 * sh; // crisp dark slate land mask on ocean globes
      }
    } else {
      const i00 = y0 * rW + x0, i10 = y0 * rW + x1, i01 = y1 * rW + x0, i11 = y1 * rW + x1;
      const vB = (srcVals[i00]*(1-wx) + srcVals[i10]*wx)*(1-wy) + (srcVals[i01]*(1-wx) + srcVals[i11]*wx)*wy;
      const k3 = Math.max(0, Math.min(255, Math.round(vB))) * 3;
      r = lut[k3] * sh; g = lut[k3+1] * sh; b = lut[k3+2] * sh;
      if (kind === "sst" && seaIce) {
        const iceV = (seaIce[i00]*(1-wx) + seaIce[i10]*wx)*(1-wy) + (seaIce[i01]*(1-wx) + seaIce[i11]*wx)*wy;
        if (iceV > 38) {
          const fIce = Math.min(1.0, (iceV - 38) / 140.0);
          r = r * (1 - fIce) + 236 * sh * fIce;
          g = g * (1 - fIce) + 248 * sh * fIce;
          b = b * (1 - fIce) + 255 * sh * fIce;
        }
      }
    }

    if (coast[gIdx] === 1) {
      if (kind === "olr" || kind === "ir" || kind === "ocn") {
        r = r * 0.45 + 90; g = g * 0.45 + 100; b = b * 0.45 + 120;
      } else {
        r = 12; g = 18; b = 28;
      }
    }

    if (drawGrid) {
      const lat = geo.latVal[p];
      if (Math.abs(lat % 30) < 0.85 || Math.abs(((lon + 360) % 30) - 0) < 0.85) {
        r = r * 0.82 + 45; g = g * 0.82 + 65; b = b * 0.82 + 90;
      }
    }
    const o = geo.pixIdx[p];
    buf[o] = r; buf[o+1] = g; buf[o+2] = b; buf[o+3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  ctx.clearRect(0, 0, W, W);
  const halo = ctx.createRadialGradient(geo.cx, geo.cy, geo.R*0.92, geo.cx, geo.cy, geo.R*1.08);
  halo.addColorStop(0, "rgba(56,189,248,0.28)"); halo.addColorStop(1, "rgba(56,189,248,0)");
  ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(geo.cx, geo.cy, geo.R*1.08, 0, Math.PI*2); ctx.fill();
  ctx.drawImage(canvas._offCv, 0, 0);
}

let _lastAnimTs = 0;
let _lastRenderKey = "";
let _lastHeroKey = "";
let _lastHeroDrawTs = 0;

function animateGlobes(ts) {
  requestAnimationFrame(animateGlobes);
  const monPane = document.getElementById("tab-monitor");
  const eduOn = (typeof EDU !== "undefined" && EDU.active);
  if (!eduOn && (!monPane || !monPane.classList.contains("active"))) { _lastAnimTs = ts; return; }
  const dt = Math.min((ts - (_lastAnimTs || ts)) / 1000.0, 0.1);
  _lastAnimTs = ts;

  // Metronome-steady FIFO pacer: deliver 100% raw model frames at rock-steady tempo (zero blending, zero jitter!)
  if (MON.frameQueue.length > 0) {
    const qLen = MON.frameQueue.length;
    const basePace = Math.max(50, Math.min(2500, MON.paceMs || 350));
    const effPace = qLen === 1 ? basePace * 1.05 : (qLen === 2 ? basePace : basePace * 0.88);
    if (MON.lastSwapTs === 0 || (ts - MON.lastSwapTs) >= effPace) {
      MON.lastSwapTs = ts;
      _applyMonitorFrame(MON.frameQueue.shift());
    }
  } else if (MON.lastSwapTs > 0 && (ts - MON.lastSwapTs) > Math.max(2200, (MON.paceMs || 760) * 2.8)) {
    MON.lastSwapTs = 0;
  }

  // Smooth 60 FPS continuous terminator sweep (eliminates discrete 15° hourly jumps!)
  if (GLOBE_VIEW.subsolarLon !== null && GLOBE_VIEW.displaySubsolarLon !== null) {
    const elapsedSec = GLOBE_VIEW.lastSubsolarTs > 0 ? Math.max(0.0, (ts - GLOBE_VIEW.lastSubsolarTs) / 1000.0) : 0.0;
    const expectedStepSec = Math.max(0.12, Math.min(18.0, (MON.paceMs || 1500) / 1000.0));
    // Smoothly extrapolate across the inter-frame interval, tapering gently if paused
    const leadSec = Math.min(elapsedSec, expectedStepSec * 1.15);
    const predLon = wrapLonDeg(GLOBE_VIEW.subsolarLon + GLOBE_VIEW.subsolarRateDegPerSec * leadSec);
    const errLon = wrapLonDeg(predLon - GLOBE_VIEW.displaySubsolarLon);
    if (Math.abs(errLon) > 0.005) {
      const alpha = 1.0 - Math.exp(-dt * 4.5);
      GLOBE_VIEW.displaySubsolarLon = wrapLonDeg(GLOBE_VIEW.displaySubsolarLon + errLon * alpha);
    }
  }

  if (!GLOBE_VIEW.dragging) {
    if (GLOBE_VIEW.rotMode === "day" && GLOBE_VIEW.displaySubsolarLon !== null) {
      const lonErr = wrapLonDeg(GLOBE_VIEW.displaySubsolarLon - GLOBE_VIEW.lon0);
      if (Math.abs(lonErr) > 0.005) {
        GLOBE_VIEW.lon0 = wrapLonDeg(GLOBE_VIEW.lon0 + lonErr * (1.0 - Math.exp(-dt * 5.0)));
      }
    } else if (GLOBE_VIEW.rotMode === "const" && GLOBE_VIEW.spinSpeed > 0) {
      GLOBE_VIEW.lon0 = wrapLonDeg(GLOBE_VIEW.lon0 + GLOBE_VIEW.spinSpeed * dt);
    }
  }
  const drawGrid = document.getElementById("globe-grid")?.checked ?? true;
  const useTLE = document.getElementById("hima-tle")?.checked ?? true;
  const hasTLE = useTLE && !!(MON.rawLight || MON.rawSprite || MON.rawElves || MON.rawBJet || MON.rawGJet);
  const subDisp = GLOBE_VIEW.displaySubsolarLon !== null ? GLOBE_VIEW.displaySubsolarLon : 140.0;
  const rKey = `${GLOBE_VIEW.lat0.toFixed(3)}|${GLOBE_VIEW.lon0.toFixed(3)}|${MON.raster?.sim_days ?? "idle"}|${MON.raster?.step ?? ""}|${MON.esmField ?? "lai"}|${drawGrid}|${LANG}`;
  const hKey = `${rKey}|${subDisp.toFixed(2)}|${hasTLE ? Math.floor(ts / 130) : 0}`;

  const needAll = (rKey !== _lastRenderKey);
  const needHero = _heroDirty || needAll || (hKey !== _lastHeroKey && (ts - _lastHeroDrawTs) >= 32);

  if (needAll || needHero) {
    _heroDirty = false;
    if (_theaterOpen) {
      const needTheaterDraw = (_theaterPanel === "himawari") ? needHero : (needAll || needHero);
      if (needTheaterDraw) {
        _lastHeroKey = hKey;
        _lastRenderKey = rKey;
        _lastHeroDrawTs = ts;
        const tGeo = getTheaterGeo();
        if (_theaterPanel === "himawari") {
          renderHimawariGlobe(tGeo, "globeTheater");
        } else {
          renderOneGlobe("globeTheater", _theaterPanel, tGeo);
        }
        const tm = document.getElementById("theater-meta");
        const tTxt = document.getElementById("mon-time")?.textContent || "";
        if (tm) tm.textContent = `${tTxt} | ${tGeo.size}×${tGeo.size}px | Center: lat ${GLOBE_VIEW.lat0>=0?"+":""}${GLOBE_VIEW.lat0.toFixed(1)}°, lon ${GLOBE_VIEW.lon0>=0?"+":""}${GLOBE_VIEW.lon0.toFixed(1)}° | ${LANG==="ja"?"ドラッグ回転 / Esc 終了":"Drag to rotate / Esc to exit"}`;
      }
    } else if (eduOn) {
      const geo = getOrthoGeo();
      if (needHero) {
        _lastHeroKey = hKey;
        _lastHeroDrawTs = ts;
        renderHimawariGlobe(geo, "eduGlobeHima");
        drawEduPinOverlay("eduGlobeHima", geo);
      }
      if (needAll) {
        _lastRenderKey = rKey;
        renderOneGlobe("eduGlobeT2", "t2", geo);
        renderOneGlobe("eduGlobePrecip", "olr", geo);
        renderOneGlobe("eduGlobeSST", "sst", geo);
        drawEduPinOverlay("eduGlobeT2", geo);
        drawEduPinOverlay("eduGlobePrecip", geo);
        drawEduPinOverlay("eduGlobeSST", geo);
      }
    } else {
      if (needHero) {
        _lastHeroKey = hKey;
        _lastHeroDrawTs = ts;
        renderHimawariGlobe(getHeroGeo(), "globeHimawari");
      }
      if (needAll) {
        _lastRenderKey = rKey;
        const geo = getOrthoGeo();
        renderOneGlobe("globeT2", "t2", geo);
        renderOneGlobe("globeIR", "ir", geo);
        renderOneGlobe("globeOLR", "olr", geo);
        renderOneGlobe("globeSST", "sst", geo);
        renderOneGlobe("globeOCN", "ocn", geo);
        renderOneGlobe("globeLAI", "lai", geo);
      }
    }
    if (needAll) {
      const va = document.getElementById("view-angles");
      if (va) va.textContent = `Center: lat ${GLOBE_VIEW.lat0>=0?"+":""}${GLOBE_VIEW.lat0.toFixed(1)}°, lon ${GLOBE_VIEW.lon0>=0?"+":""}${GLOBE_VIEW.lon0.toFixed(1)}°`;
    }
  }

  // Smooth 60 FPS Nullschool particle streamline advection (Globe #5, Fullscreen Ocean Theater, and Education SST+Currents Globe)
  if (MON.raster && (!_theaterOpen || _theaterPanel === "ocn")) {
    const useEduStream = eduOn && !_theaterOpen;
    const miniOn = useEduStream ? true : (document.getElementById("ocn-stream-mini")?.checked ?? true);
    const ocnMode = useEduStream ? "ocean" : (document.getElementById("ocn-panel-mode")?.value || "ocean");
    const isOcnM = (ocnMode === "ocean") && !MON.raster.ocn_is_wind && !!(MON.rawOcnU && MON.rawOcnV);
    const uArr = isOcnM ? MON.rawOcnU : MON.rawWindU;
    const vArr = isOcnM ? MON.rawOcnV : MON.rawWindV;
    const targetStreamId = (_theaterOpen && _theaterPanel === "ocn") ? "globeTheaterStream" : (useEduStream ? "eduGlobeSSTStream" : "globeOCNStream");
    if (miniOn && uArr && vArr) {
      if (STREAM_STATE.mini.length === 0) resetStreamParticles();
      const tGeo = (_theaterOpen && _theaterPanel === "ocn") ? getTheaterGeo() : null;
      const sSize = tGeo ? tGeo.size : 300;
      const sR = tGeo ? tGeo.R : 132;
      _stepStreamCanvas(targetStreamId, STREAM_STATE.mini, uArr, vArr, isOcnM ? 1.2 : 30.0, isOcnM, sSize, sR, dt);
    } else {
      const c = document.getElementById(targetStreamId);
      if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
    }
  }
  // Smooth 60 FPS 850 hPa wind streamlines on Surface Temperature (T2) globe (Monitor, Theater, & Education)
  if (MON.raster && (!_theaterOpen || _theaterPanel === "t2")) {
    const isT2Th = _theaterOpen && _theaterPanel === "t2";
    const t2On = eduOn && !_theaterOpen ? true : (isT2Th ? (document.getElementById("theater-stream-chk")?.checked ?? true) : (document.getElementById("t2-stream-mini")?.checked ?? true));
    const t2Target = isT2Th ? "globeTheaterStream" : (eduOn ? "eduGlobeT2Stream" : "globeT2Stream");
    if (t2On && MON.rawWindU && MON.rawWindV) {
      if (STREAM_STATE.wind.length === 0) resetStreamParticles();
      const tGeo = isT2Th ? getTheaterGeo() : null;
      _stepStreamCanvas(t2Target, STREAM_STATE.wind, MON.rawWindU, MON.rawWindV, 30.0, false, tGeo ? tGeo.size : 300, tGeo ? tGeo.R : 132, dt);
    } else {
      const c = document.getElementById(t2Target);
      if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
    }
  }
  // Smooth 60 FPS 250 hPa (~10 km) jet stream / westerlies on Precip globe (Monitor, Theater, & Education)
  if (MON.raster && (!_theaterOpen || _theaterPanel === "olr")) {
    const isPrTh = _theaterOpen && _theaterPanel === "olr";
    const prOn = eduOn && !_theaterOpen ? true : (isPrTh ? (document.getElementById("theater-stream-chk")?.checked ?? true) : (document.getElementById("precip-stream-mini")?.checked ?? true));
    const prTarget = isPrTh ? "globeTheaterStream" : (eduOn ? "eduGlobePrecipStream" : "globePrecipStream");
    if (prOn && MON.rawJetU && MON.rawJetV) {
      if (STREAM_STATE.jet.length === 0) resetStreamParticles();
      const tGeo = isPrTh ? getTheaterGeo() : null;
      _stepStreamCanvas(prTarget, STREAM_STATE.jet, MON.rawJetU, MON.rawJetV, 70.0, false, tGeo ? tGeo.size : 300, tGeo ? tGeo.R : 132, dt, "jet");
    } else {
      const c = document.getElementById(prTarget);
      if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
    }
  }
}

function updateGlobeRotUI() {
  const mode = GLOBE_VIEW.rotMode;
  const btnDay = document.getElementById("btn-rot-day");
  const dayLbl = document.getElementById("lbl-sync-day");
  const stillLbl = document.getElementById("lbl-rot-still");
  const constLbl = document.getElementById("lbl-rot-const");
  const slider = document.getElementById("globe-speed");
  if (dayLbl) {
    const rate = MON.wallSPerDay > 0 ? ` (${MON.wallSPerDay.toFixed(1)}${LANG === "ja" ? "s/日" : "s/d"})` : "";
    dayLbl.textContent = (LANG === "ja" ? "☀️ 昼半球" : "☀️ Day-Side") + rate;
  }
  if (btnDay) {
    btnDay.classList.toggle("active", mode === "day");
  }
  if (slider) {
    slider.value = mode === "const" ? String(GLOBE_VIEW.spinSpeed) : "0";
    slider.style.opacity = mode === "day" ? "0.55" : "1.0";
  }
  if (stillLbl) {
    stillLbl.style.color = mode === "still" ? "#e2e8f0" : "var(--muted)";
    stillLbl.style.fontWeight = mode === "still" ? "700" : "400";
  }
  if (constLbl) {
    if (mode === "const") {
      constLbl.textContent = LANG === "ja" ? `一定 ${GLOBE_VIEW.spinSpeed}°/s` : `Const ${GLOBE_VIEW.spinSpeed}°/s`;
      constLbl.style.color = "#38bdf8";
      constLbl.style.fontWeight = "700";
    } else {
      constLbl.textContent = LANG === "ja" ? "一定" : "Const";
      constLbl.style.color = "var(--muted)";
      constLbl.style.fontWeight = "400";
    }
  }
}

/* =========================================================================
 * EDUCATION MODE CONTROLLER (Decadal CO2 Editor, 3 Globes + Click Pin, Charts)
 * ========================================================================= */
const EDU = {
  active: false,
  years: [2025, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100],
  gtco2: [40.5, 43.0, 44.0, 42.0, 35.0, 26.0, 17.0, 11.0, 9.0],
  sspGuides: {
    ssp119: { color: "#34d399", gtco2: [40.5, 22.0, 6.0, -1.0, -4.0, -6.0, -7.0, -8.0, -8.5] },
    ssp245: { color: "#38bdf8", gtco2: [40.5, 43.0, 44.0, 42.0, 35.0, 26.0, 17.0, 11.0, 9.0] },
    ssp585: { color: "#f87171", gtco2: [40.5, 52.0, 66.0, 82.0, 98.0, 114.0, 126.0, 129.0, 126.0] },
  },
  dragIdx: -1,
  pinLat: 35.68,
  pinLon: 139.77,
  pinIsTokyo: true,
  emisShowHistory: false,
  histEmisYears: [1850, 1870, 1890, 1910, 1930, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2025],
  histEmisGtco2: [0.2,  0.5,  1.3,  3.0,  3.9,  6.0,  9.4,  14.9, 19.5, 22.7, 25.5, 33.4, 35.0, 40.5],
  currentSimYear: null,
  historical: null,
  tsData: null,
  futureDir: "",
  pollTimer: null,
  bound: false,
};

function setEduEmisSpan(showHist) {
  EDU.emisShowHistory = !!showHist;
  const bF = document.getElementById("edu-emis-span-fut");
  const bA = document.getElementById("edu-emis-span-all");
  if (bF) bF.classList.toggle("active", !EDU.emisShowHistory);
  if (bA) bA.classList.toggle("active", EDU.emisShowHistory);
  drawEduEmisEditor();
}

function updateEduModeButton() {
  const btn = document.getElementById("btn-edu-toggle");
  if (!btn) return;
  btn.classList.toggle("active", Boolean(EDU.active));
  btn.textContent = EDU.active
    ? (LANG === "ja" ? "🎓 教育モード (ON) → 研究モードへ" : "🎓 Education (ON) → Research")
    : (LANG === "ja" ? "🎓 教育モード" : "🎓 Education Mode");
}

function toggleEducationMode() { setEducationMode(!EDU.active); }

function setEducationMode(on) {
  EDU.active = !!on;
  document.body.classList.toggle("edu-mode", EDU.active);
  updateEduModeButton();
  if (EDU.active) {
    // Keep globes stationary in Education Mode so fast G4 multi-year runs never strobe or jump
    if (GLOBE_VIEW.rotMode !== "still") setGlobeRotMode("still", 0);
    _bindEduInteractions();
    updateEduPinBadge();
    drawEduEmisEditor();
    fetchEduStatusAndSeries();
    markHeroDirty(); _lastRenderKey = ""; _lastHeroKey = "";
    // Globe live preview is driven by the shared 120ms high-speed poll loop; refresh timeseries every 2s
    if (!EDU.pollTimer) {
      EDU.pollTimer = setInterval(() => {
        if (EDU.active) fetchEduTimeseries();
      }, 2000);
    }
  } else {
    if (EDU.pollTimer) { clearInterval(EDU.pollTimer); EDU.pollTimer = null; }
    markHeroDirty(); _lastRenderKey = ""; _lastHeroKey = "";
  }
}

function applyEduSspPreset(key) {
  const g = EDU.sspGuides[key];
  if (!g) return;
  EDU.gtco2 = g.gtco2.slice();
  document.querySelectorAll("[data-edu-ssp]").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-edu-ssp") === key);
  });
  drawEduEmisEditor();
}

function resetEduPinTokyo() {
  EDU.pinLat = 35.68; EDU.pinLon = 139.77; EDU.pinIsTokyo = true;
  updateEduPinBadge();
  markHeroDirty(); _lastRenderKey = "";
  fetchEduTimeseries();
}

function updateEduPinBadge() {
  const el = document.getElementById("edu-pin-badge");
  if (!el) return;
  const latS = `${Math.abs(EDU.pinLat).toFixed(1)}°${EDU.pinLat >= 0 ? "N" : "S"}`;
  const lonS = `${Math.abs(EDU.pinLon).toFixed(1)}°${EDU.pinLon >= 0 ? "E" : "W"}`;
  if (EDU.pinIsTokyo) {
    el.textContent = LANG === "ja" ? `📍 東京 (${latS}, ${lonS})` : `📍 Tokyo (${latS}, ${lonS})`;
  } else {
    el.textContent = LANG === "ja" ? `📍 選択地点 (${latS}, ${lonS})` : `📍 Pinned (${latS}, ${lonS})`;
  }
}

function drawEduPinOverlay(canvasId, geo) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const deg2rad = Math.PI / 180.0;
  const lat0 = GLOBE_VIEW.lat0 * deg2rad, lon0 = GLOBE_VIEW.lon0 * deg2rad;
  const phi = EDU.pinLat * deg2rad, dl = EDU.pinLon * deg2rad - lon0;
  const z = Math.sin(lat0) * Math.sin(phi) + Math.cos(lat0) * Math.cos(phi) * Math.cos(dl);
  if (z <= 0.02) return;
  const px = geo.cx + geo.R * Math.cos(phi) * Math.sin(dl);
  const py = geo.cy - geo.R * (Math.cos(lat0) * Math.sin(phi) - Math.sin(lat0) * Math.cos(phi) * Math.cos(dl));
  ctx.save();
  ctx.beginPath(); ctx.arc(px, py, 7.5, 0, Math.PI * 2);
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 2.2; ctx.stroke();
  ctx.beginPath(); ctx.arc(px, py, 2.8, 0, Math.PI * 2);
  ctx.fillStyle = "#ef4444"; ctx.fill();
  ctx.restore();
}

function _eduEmisLayout(cv) {
  return { padL: 52, padR: 22, padT: 22, padB: 28, W: cv.width, H: cv.height, yMin: -15, yMax: 140, xMin: EDU.emisShowHistory ? 1850 : 2025, xMax: 2100 };
}

function drawEduEmisEditor() {
  const cv = document.getElementById("eduEmisCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const L = _eduEmisLayout(cv);
  const pw = L.W - L.padL - L.padR, ph = L.H - L.padT - L.padB;
  const toX = yr => L.padL + ((yr - L.xMin) / (L.xMax - L.xMin)) * pw;
  const toY = v  => L.padT + (1.0 - (v - L.yMin) / (L.yMax - L.yMin)) * ph;
  ctx.clearRect(0, 0, L.W, L.H);
  ctx.fillStyle = "#070b12"; ctx.fillRect(0, 0, L.W, L.H);

  // Shaded read-only historical region (1850..presentYear) when Past + Future view is active
  if (EDU.emisShowHistory) {
    const splitYr = EDU.presentYear || 2026;
    const xSplit = toX(Math.min(L.xMax, Math.max(L.xMin, splitYr)));
    ctx.fillStyle = "rgba(51, 65, 85, 0.22)";
    ctx.fillRect(L.padL, L.padT, Math.max(0, xSplit - L.padL), ph);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(xSplit, L.padT); ctx.lineTo(xSplit, L.H - L.padB); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px sans-serif"; ctx.textAlign = "left";
    ctx.fillText(LANG === "ja" ? "🔒 過去 (変更不可)" : "🔒 Historical (locked)", L.padL + 8, L.padT + 14);
  }
  // Bright 'イマココ' vertical marker at the CURRENT SIMULATION POSITION (not fixed 2026)
  if (EDU.currentSimYear != null && isFinite(EDU.currentSimYear)) {
    const simYr = Number(EDU.currentSimYear);
    const simIso = _decimalYearToIsoDate(simYr);
    const simShort = simIso.slice(0, 7);
    if (simYr >= L.xMin && simYr <= L.xMax) {
      const xSim = toX(simYr);
      ctx.strokeStyle = "rgba(251, 191, 36, 0.92)"; ctx.setLineDash([5, 3]); ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(xSim, L.padT); ctx.lineTo(xSim, L.H - L.padB); ctx.stroke(); ctx.setLineDash([]);
      const simLbl = LANG === "ja" ? `📍 イマココ (${simShort})` : `📍 SIM (${simShort})`;
      ctx.font = "bold 10.5px sans-serif";
      const ntw = ctx.measureText(simLbl).width + 10;
      const nbx = Math.max(L.padL, Math.min(L.W - L.padR - ntw, xSim - ntw * 0.5));
      ctx.fillStyle = "rgba(180, 83, 9, 0.92)";
      ctx.fillRect(nbx, L.padT + 2, ntw, 16);
      ctx.fillStyle = "#fef3c7"; ctx.textAlign = "center";
      ctx.fillText(simLbl, nbx + ntw * 0.5, L.padT + 13.5);
    } else {
      const isBefore = simYr < L.xMin;
      const simLbl = LANG === "ja"
        ? (isBefore ? `◀ 📍 イマココ: ${simIso} (スピンアップ)` : `📍 イマココ: ${simIso} ▶`)
        : (isBefore ? `◀ 📍 SIM: ${simIso} (Spinup)` : `📍 SIM: ${simIso} ▶`);
      ctx.font = "bold 10.5px sans-serif";
      const ntw = ctx.measureText(simLbl).width + 12;
      const nbx = isBefore ? (L.padL + 6) : (L.W - L.padR - ntw - 6);
      const nby = EDU.emisShowHistory && isBefore ? (L.padT + 20) : (L.padT + 4);
      ctx.fillStyle = "rgba(180, 83, 9, 0.90)";
      ctx.fillRect(nbx, nby, ntw, 17);
      ctx.fillStyle = "#fef3c7"; ctx.textAlign = "left";
      ctx.fillText(simLbl, nbx + 6, nby + 12);
    }
  }

  // Grid & Zero line
  ctx.font = "11px monospace"; ctx.textAlign = "right";
  for (const v of [0, 25, 50, 75, 100, 125]) {
    const y = toY(v);
    ctx.strokeStyle = v === 0 ? "rgba(248,250,252,0.45)" : "rgba(148,163,184,0.14)";
    ctx.lineWidth = v === 0 ? 1.4 : 1;
    ctx.beginPath(); ctx.moveTo(L.padL, y); ctx.lineTo(L.W - L.padR, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.fillText(`${v}`, L.padL - 7, y + 4);
  }
  ctx.textAlign = "center";
  const xGridYears = EDU.emisShowHistory
    ? [1850, 1875, 1900, 1925, 1950, 1975, 2000, 2025, 2050, 2075, 2100]
    : EDU.years;
  for (const yr of xGridYears) {
    const x = toX(yr);
    ctx.strokeStyle = "rgba(148,163,184,0.10)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, L.padT); ctx.lineTo(x, L.H - L.padB); ctx.stroke();
    ctx.fillStyle = yr === 2025 ? "#38bdf8" : "#94a3b8"; ctx.fillText(String(yr), x, L.H - 9);
  }

  // Read-only Historical emissions curve (1850-2025)
  if (EDU.emisShowHistory) {
    ctx.save();
    ctx.beginPath();
    EDU.histEmisYears.forEach((yr, i) => { const x = toX(yr), y = toY(EDU.histEmisGtco2[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
    ctx.strokeStyle = "#60a5fa"; ctx.lineWidth = 2.6; ctx.stroke();
    ctx.restore();
  }

  // Faint SSP reference curves (2025-2100)
  ctx.save(); ctx.setLineDash([5, 5]); ctx.lineWidth = 1.4;
  for (const key of ["ssp119", "ssp245", "ssp585"]) {
    const g = EDU.sspGuides[key];
    ctx.strokeStyle = g.color + "88";
    ctx.beginPath();
    EDU.years.forEach((yr, i) => { const x = toX(yr), y = toY(g.gtco2[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
    ctx.stroke();
  }
  ctx.restore();

  // User editable curve (2025-2100)
  ctx.beginPath();
  EDU.years.forEach((yr, i) => { const x = toX(yr), y = toY(EDU.gtco2[i]); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 3; ctx.stroke();

  // Draggable handles (2025 anchored, 2030-2100 editable)
  EDU.years.forEach((yr, i) => {
    const x = toX(yr), y = toY(EDU.gtco2[i]);
    const rad = EDU.emisShowHistory ? (i === EDU.dragIdx ? 7.5 : 5.5) : (i === EDU.dragIdx ? 9 : 7);
    ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? "#38bdf8" : "#facc15"; ctx.fill();
    ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.8; ctx.stroke();
    if (!EDU.emisShowHistory || i % 2 === 0 || i === EDU.dragIdx) {
      ctx.fillStyle = "#f8fafc"; ctx.font = "10px monospace"; ctx.textAlign = "center";
      ctx.fillText(EDU.gtco2[i].toFixed(0), x, y - 10);
    }
  });

  // Live Simulation Progress Bar & Playhead Marker
  if (EDU.currentSimYear != null && isFinite(EDU.currentSimYear)) {
    const sy = EDU.currentSimYear;
    const clampedX = toX(Math.max(L.xMin, Math.min(L.xMax, sy)));
    ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
    ctx.fillRect(L.padL, L.H - L.padB - 4, pw, 4);
    ctx.fillStyle = "#22d3ee";
    ctx.fillRect(L.padL, L.H - L.padB - 4, Math.max(0, clampedX - L.padL), 4);
    if (sy >= L.xMin && sy <= L.xMax) {
      ctx.save();
      ctx.strokeStyle = "rgba(34, 211, 238, 0.90)"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(clampedX, L.padT); ctx.lineTo(clampedX, L.H - L.padB); ctx.stroke();
      const lbl = `▼ ${sy.toFixed(1)}`;
      ctx.font = "bold 10.5px monospace";
      const tw = ctx.measureText(lbl).width + 10;
      const bx = Math.max(L.padL, Math.min(L.W - L.padR - tw, clampedX - tw * 0.5));
      ctx.fillStyle = "rgba(8, 145, 178, 0.92)";
      ctx.fillRect(bx, 3, tw, 16);
      ctx.fillStyle = "#f0f9ff"; ctx.textAlign = "center";
      ctx.fillText(lbl, bx + tw * 0.5, 14.5);
      ctx.restore();
    }
  }

  // Cumulative 2025-2100 CO2 budget (trapezoidal integration)
  let cum = 0;
  for (let i = 0; i < EDU.years.length - 1; i++) {
    cum += 0.5 * (EDU.gtco2[i] + EDU.gtco2[i + 1]) * (EDU.years[i + 1] - EDU.years[i]);
  }
  const bEl = document.getElementById("edu-emis-budget");
  if (bEl) {
    bEl.textContent = LANG === "ja"
      ? `2025–2100 累計排出量: ${Math.round(cum).toLocaleString()} Gt CO₂`
      : `2025–2100 Cumulative Emissions: ${Math.round(cum).toLocaleString()} Gt CO₂`;
  }
}

function _bindEduInteractions() {
  if (EDU.bound) return;
  EDU.bound = true;
  // 1. Draggable decadal emission handles
  const cv = document.getElementById("eduEmisCanvas");
  if (cv) {
    const pickHandle = (ev) => {
      const rect = cv.getBoundingClientRect();
      const mx = (ev.clientX - rect.left) * (cv.width / rect.width);
      const my = (ev.clientY - rect.top) * (cv.height / rect.height);
      const L = _eduEmisLayout(cv);
      const pw = L.W - L.padL - L.padR, ph = L.H - L.padT - L.padB;
      const toX = yr => L.padL + ((yr - L.xMin) / (L.xMax - L.xMin)) * pw;
      const toY = v  => L.padT + (1.0 - (v - L.yMin) / (L.yMax - L.yMin)) * ph;
      let best = -1, bestD = 26;
      EDU.years.forEach((yr, i) => {
        if (i === 0) return; // Keep 2025 anchored at present-day 40.5 GtCO2/yr
        const d = Math.hypot(mx - toX(yr), my - toY(EDU.gtco2[i]));
        if (d < bestD) { bestD = d; best = i; }
      });
      return best;
    };
    const updateDrag = (ev) => {
      if (EDU.dragIdx < 1) return;
      const rect = cv.getBoundingClientRect();
      const my = (ev.clientY - rect.top) * (cv.height / rect.height);
      const L = _eduEmisLayout(cv);
      const ph = L.H - L.padT - L.padB;
      const frac = 1.0 - (my - L.padT) / ph;
      const val = Math.max(L.yMin, Math.min(L.yMax, Math.round((L.yMin + frac * (L.yMax - L.yMin)) * 2) / 2));
      EDU.gtco2[EDU.dragIdx] = val;
      drawEduEmisEditor();
    };
    cv.addEventListener("pointerdown", (ev) => {
      const idx = pickHandle(ev);
      if (idx >= 1) { EDU.dragIdx = idx; cv.setPointerCapture(ev.pointerId); updateDrag(ev); }
    });
    cv.addEventListener("pointermove", updateDrag);
    cv.addEventListener("pointerup", () => { EDU.dragIdx = -1; drawEduEmisEditor(); });
  }
  // 2. Drag-rotate & Click-to-pin on all 3 Education Globes
  for (const cid of ["eduGlobeHima", "eduGlobeT2", "eduGlobePrecip", "eduGlobeSST"]) {
    const gc = document.getElementById(cid);
    if (!gc) continue;
    let downX = 0, downY = 0, moved = false;
    gc.addEventListener("pointerdown", (ev) => {
      downX = ev.clientX; downY = ev.clientY; moved = false;
      GLOBE_VIEW.dragging = true;
      GLOBE_VIEW.lastX = ev.clientX; GLOBE_VIEW.lastY = ev.clientY;
      gc.setPointerCapture(ev.pointerId);
    });
    gc.addEventListener("pointermove", (ev) => {
      if (!GLOBE_VIEW.dragging) return;
      const dx = ev.clientX - GLOBE_VIEW.lastX, dy = ev.clientY - GLOBE_VIEW.lastY;
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) >= 3) {
        moved = true;
        if (GLOBE_VIEW.rotMode !== "still") setGlobeRotMode("still", 0);
        GLOBE_VIEW.lon0 = wrapLonDeg(GLOBE_VIEW.lon0 - dx * 0.45);
        GLOBE_VIEW.lat0 = Math.max(-85, Math.min(85, GLOBE_VIEW.lat0 + dy * 0.45));
        GLOBE_VIEW.lastX = ev.clientX; GLOBE_VIEW.lastY = ev.clientY;
        markHeroDirty();
      }
    });
    gc.addEventListener("pointerup", (ev) => {
      GLOBE_VIEW.dragging = false;
      if (!moved) {
        // Inverse orthographic projection: click pixel -> (lat, lon)
        const rect = gc.getBoundingClientRect();
        const geo = getOrthoGeo();
        const px = (ev.clientX - rect.left) * (geo.size / rect.width);
        const py = (ev.clientY - rect.top) * (geo.size / rect.height);
        const X = (px - geo.cx) / geo.R, Y = (geo.cy - py) / geo.R;
        const r2 = X * X + Y * Y;
        if (r2 <= 1.0) {
          const Z = Math.sqrt(Math.max(0, 1.0 - r2));
          const lat0 = GLOBE_VIEW.lat0 * Math.PI / 180;
          const sinLat = Math.max(-1, Math.min(1, Z * Math.sin(lat0) + Y * Math.cos(lat0)));
          const lat = Math.asin(sinLat) * (180 / Math.PI);
          const dlon = Math.atan2(X, Z * Math.cos(lat0) - Y * Math.sin(lat0)) * (180 / Math.PI);
          EDU.pinLat = Math.round(lat * 10) / 10;
          EDU.pinLon = Math.round(wrapLonDeg(GLOBE_VIEW.lon0 + dlon) * 10) / 10;
          EDU.pinIsTokyo = false;
          updateEduPinBadge();
          markHeroDirty(); _lastRenderKey = "";
          fetchEduTimeseries();
        }
      }
    });
  }
}

function _getEduHistSourceParams() {
  const src = document.getElementById("edu-hist-source")?.value || "auto";
  const cdir = (document.getElementById("edu-hist-custom-dir")?.value || "").trim();
  return { source: src, custom_dir: cdir };
}

function onEduSourceChange() {
  const { source } = _getEduHistSourceParams();
  const wrap = document.getElementById("edu-hist-custom-wrap");
  if (wrap) wrap.style.display = (source === "custom") ? "block" : "none";
  fetchEduStatusAndSeries();
}

async function fetchEduStatusAndSeries() {
  try {
    const { source, custom_dir } = _getEduHistSourceParams();
    const qs = new URLSearchParams({ source, custom_dir });
    const r = await fetch(`/api/edu/status?${qs.toString()}`);
    const d = await r.json();
    if (d.ok) {
      EDU.historical = d.historical;
      EDU.picontrol = d.picontrol;
      EDU.presentYear = d.present_year || 2026;
      EDU.volcanoes = d.volcanoes || [];
      const stEl = document.getElementById("edu-hist-status");
      const admEl = document.getElementById("edu-admin-status");
      const hi = d.historical || {}, pi = d.picontrol || {};
      if (stEl) {
        const srcTag = hi.source === "bundled" ? (LANG==="ja"?"配布同梱":"Bundled") : (hi.source === "custom" ? (LANG==="ja"?"指定フォルダ":"Custom") : (LANG==="ja"?"ローカル":"Local"));
        if (hi.ready) {
          stEl.innerHTML = LANG === "ja"
            ? `✅ <strong>ヒストリカル準備済み</strong> [${srcTag}]（${hi.years_completed}年分・Zarr ${hi.monthly_years||0}年）<br><span style="color:var(--muted); font-size:11px;">過去アニメーション再生のあと、そのまま ${EDU.presentYear}→2100 の未来シナリオを実行します。</span>`
            : `✅ <strong>Historical Ready</strong> [${srcTag}] (${hi.years_completed} yrs · Zarr ${hi.monthly_years||0} yrs)<br><span style="color:var(--muted); font-size:11px;">Replays historical animation, then launches live ${EDU.presentYear}→2100 future run.</span>`;
        } else {
          stEl.innerHTML = LANG === "ja"
            ? `ℹ️ 選択中のソース [${srcTag}] にヒストリカルデータがありません。<br><span style="color:var(--muted); font-size:11px;">そのまま未来シナリオ（${EDU.presentYear}→2100）を直接実行するか、下の業務用メニューから基準データを準備してください。</span>`
            : `ℹ️ No historical dataset found in [${srcTag}].<br><span style="color:var(--muted); font-size:11px;">Launch ${EDU.presentYear}→2100 directly, or prepare baseline data in the Maintainer panel below.</span>`;
        }
      }
      if (admEl) {
        const s1 = pi.ready ? `✅ piControl (${pi.years_completed}/1000y)` : `⏳ piControl (850–1850, 1000y)`;
        const s2 = hi.ready ? `✅ Historical (${hi.years_completed}y)` : `⏳ Historical (1850–${EDU.presentYear})`;
        admEl.textContent = `${s1} → ${s2}`;
      }
    }
  } catch (_) {}
  await fetchEduTimeseries();
}

function _decimalYearToIsoDate(decYr) {
  if (decYr == null || !isFinite(decYr)) return "-";
  const yr = Math.floor(decYr);
  const frac = Math.max(0, decYr - yr);
  const isLeap = (yr % 4 === 0 && (yr % 100 !== 0 || yr % 400 === 0));
  const mdays = [31, isLeap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  let doy = Math.floor(frac * (isLeap ? 366 : 365));
  let mo = 0;
  while (mo < 11 && doy >= mdays[mo]) { doy -= mdays[mo]; mo++; }
  const dy = Math.max(1, Math.min(mdays[mo], doy + 1));
  return `${String(yr).padStart(4, "0")}-${String(mo + 1).padStart(2, "0")}-${String(dy).padStart(2, "0")}`;
}

async function fetchEduTimeseries() {
  try {
    const { source, custom_dir } = _getEduHistSourceParams();
    const qs = new URLSearchParams({ lat: String(EDU.pinLat), lon: String(EDU.pinLon), future_dir: EDU.futureDir || MON.outDir || "", source, custom_dir });
    const r = await fetch(`/api/edu/timeseries?${qs.toString()}`);
    const d = await r.json();
    if (!d.ok) return;
    EDU.tsData = d;
    drawEduClimateCharts();
    const fut = d.future || {}, hist = d.historical || {};
    const lastYr = (fut.live_global ? fut.live_global.year : ((fut.years && fut.years.length) ? fut.years[fut.years.length - 1] : (hist.live_global ? hist.live_global.year : ((hist.years && hist.years.length) ? hist.years[hist.years.length - 1] : "-"))));
    EDU.currentSimYear = (lastYr !== "-" && isFinite(Number(lastYr))) ? Number(lastYr) : null;
    drawEduEmisEditor();
    const lastCo2 = (fut.co2_ppmv && fut.co2_ppmv.length && fut.co2_ppmv[fut.co2_ppmv.length - 1] != null) ? fut.co2_ppmv[fut.co2_ppmv.length - 1] : (d.active_co2_fallback != null ? d.active_co2_fallback : ((hist.co2_ppmv && hist.co2_ppmv.length) ? hist.co2_ppmv[hist.co2_ppmv.length - 1] : "-"));
    const lastGT = (fut.global_t2_c && fut.global_t2_c.length) ? fut.global_t2_c[fut.global_t2_c.length - 1] : (fut.live_global ? fut.live_global.t2_c : ((hist.global_t2_c && hist.global_t2_c.length) ? hist.global_t2_c[hist.global_t2_c.length - 1] : (hist.live_global ? hist.live_global.t2_c : null)));
    const lastPT = (fut.live_point && fut.live_point.t2_c != null) ? fut.live_point.t2_c : ((fut.point_t2_c && fut.point_t2_c.length) ? fut.point_t2_c[fut.point_t2_c.length - 1] : ((hist.live_point && hist.live_point.t2_c != null) ? hist.live_point.t2_c : ((hist.point_t2_c && hist.point_t2_c.length) ? hist.point_t2_c[hist.point_t2_c.length - 1] : null)));
    document.getElementById("edu-kpi-year").textContent = lastYr !== "-" ? _decimalYearToIsoDate(Number(lastYr)) : "-";
    document.getElementById("edu-kpi-co2").textContent = (lastCo2 !== "-" && lastCo2 != null) ? Number(lastCo2).toFixed(1) : "-";
    document.getElementById("edu-kpi-gt").textContent = lastGT != null ? `${Number(lastGT).toFixed(1)}°C` : "-";
    document.getElementById("edu-kpi-pt").textContent = lastPT != null ? `${Number(lastPT).toFixed(1)}°C` : "-";
  } catch (_) {}
}

function _drawEduLineChart(canvasId, seriesList, unitLabel) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, padL = 48, padR = 16, padT = 24, padB = 28;
  const pw = W - padL - padR, ph = H - padT - padB;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#070b12"; ctx.fillRect(0, 0, W, H);

  const allX = [], allY = [];
  seriesList.forEach(s => {
    for (let i = 0; i < s.xs.length; i++) {
      if (s.xs[i] != null && s.ys[i] != null && isFinite(s.xs[i]) && isFinite(s.ys[i])) {
        allX.push(s.xs[i]); allY.push(s.ys[i]);
      }
    }
  });
  const presYr = EDU.presentYear || 2026;
  let xMin = EDU.emisShowHistory ? 1850 : presYr, xMax = 2100;
  if (allX.length) {
    const dMin = Math.min(...allX), dMax = Math.max(...allX);
    if ((dMax - dMin) < 12) {
      xMin = Math.floor(dMin);
      xMax = Math.max(xMin + 5, Math.ceil(dMax + 1));
    } else if (dMin < 1800) {
      xMin = Math.floor(dMin);
      xMax = Math.ceil(dMax + 5);
    } else {
      xMin = Math.floor(dMin);
      xMax = Math.max(2100, Math.ceil(dMax));
    }
  }
  let yMin = allY.length ? Math.min(...allY) : 0, yMax = allY.length ? Math.max(...allY) : 20;
  if (Math.abs(yMax - yMin) < 0.5) { yMin -= 2; yMax += 2; }
  const yPad = (yMax - yMin) * 0.16; yMin -= yPad; yMax += yPad;
  const toX = x => padL + ((x - xMin) / Math.max(0.1, xMax - xMin)) * pw;
  const toY = y => padT + (1.0 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  if (presYr > xMin && presYr < xMax) {
    const xPres = toX(presYr);
    ctx.strokeStyle = "rgba(250,204,21,0.35)"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(xPres, padT); ctx.lineTo(xPres, H - padB); ctx.stroke(); ctx.setLineDash([]);
  }

  ctx.font = "10.5px monospace"; ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (i / 4) * (yMax - yMin), y = toY(v);
    ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.fillText(v.toFixed(1), padL - 6, y + 4);
  }
  ctx.textAlign = "center";
  const xSpan = xMax - xMin;
  const nTicks = Math.min(7, Math.max(2, Math.round(xSpan)));
  const xTicks = (xSpan <= 40 || xMin < 1800 || xMin >= 2020)
    ? Array.from({ length: nTicks + 1 }, (_, i) => Math.round(xMin + (i * xSpan) / nTicks))
    : [1850, 1900, 1950, 2000, presYr, 2050, 2075, 2100];
  for (const yr of xTicks) {
    if (yr < xMin || yr > xMax) continue;
    const x = toX(yr);
    ctx.fillStyle = yr === 2025 ? "#fde047" : "#94a3b8"; ctx.fillText(String(yr), x, H - 9);
  }

  let lx = padL + 4;
  ctx.font = "11px sans-serif"; ctx.textAlign = "left";
  seriesList.forEach(s => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 8, 12, 3);
    ctx.fillStyle = "#cbd5e1"; ctx.fillText(s.label, lx + 16, 13);
    lx += ctx.measureText(s.label).width + 32;
  });

  if (allY.length === 0) {
    ctx.fillStyle = "#64748b"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(LANG === "ja" ? "シミュレーションを実行すると時系列が表示されます" : "Run a scenario to plot live time series", padL + pw * 0.5, padT + ph * 0.5);
    return;
  }

  seriesList.forEach(s => {
    const pts = [];
    for (let i = 0; i < s.xs.length; i++) {
      if (s.xs[i] != null && s.ys[i] != null && isFinite(s.xs[i]) && isFinite(s.ys[i])) pts.push([s.xs[i], s.ys[i]]);
    }
    if (!pts.length) return;
    ctx.save(); ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2.2;
    if (s.dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    pts.forEach(([x, y], idx) => { const px = toX(x), py = toY(y); idx === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py); });
    ctx.stroke();
    if (pts.length <= 3) {
      ctx.fillStyle = s.color;
      pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(toX(x), toY(y), 3.8, 0, Math.PI * 2); ctx.fill(); });
    }
    ctx.restore();
  });
}

function drawEduClimateCharts() {
  const d = EDU.tsData || { historical: {}, future: {} };
  const h = d.historical || {}, f = d.future || {};
  const ja = LANG === "ja";
  const ptName = EDU.pinIsTokyo ? (ja ? "東京" : "Tokyo") : (ja ? "選択地点" : "Pinned");
  const gYears = [...(h.years || []), ...(f.years || [])];
  const gT2    = [...(h.global_t2_c || []), ...(f.global_t2_c || [])];
  const gPr    = [...(h.global_precip || []), ...(f.global_precip || [])];
  if (h.live_global && !(h.years && h.years.length) && h.live_global.t2_c != null) {
    gYears.push(h.live_global.year); gT2.push(h.live_global.t2_c); gPr.push(h.live_global.precip);
  }
  if (f.live_global && f.live_global.t2_c != null && (!gYears.length || f.live_global.year > gYears[gYears.length - 1])) {
    gYears.push(f.live_global.year); gT2.push(f.live_global.t2_c); gPr.push(f.live_global.precip);
  }
  const pYears = [...(h.point_years || []), ...(f.point_years || [])];
  const pT2    = [...(h.point_t2_c || []), ...(f.point_t2_c || [])];
  const pPr    = [...(h.point_precip || []), ...(f.point_precip || [])];
  if (h.live_point && h.live_point.t2_c != null && !(h.point_years && h.point_years.length)) {
    pYears.push(h.live_point.year); pT2.push(h.live_point.t2_c); pPr.push(h.live_point.precip);
  }
  if (f.live_point && f.live_point.t2_c != null && (!pYears.length || f.live_point.year > pYears[pYears.length - 1])) {
    pYears.push(f.live_point.year); pT2.push(f.live_point.t2_c); pPr.push(f.live_point.precip);
  }
  // Draw noisy local pinned-location series BEHIND the global mean curve
  _drawEduLineChart("eduTempChart", [
    { label: ptName, color: "rgba(251,146,60,0.52)", width: 1.35, xs: pYears, ys: pT2 },
    { label: ja ? "全球平均" : "Global Mean", color: "#38bdf8", width: 2.5, xs: gYears, ys: gT2 },
  ], "°C");
  _drawEduLineChart("eduPrecipChart", [
    { label: ptName, color: "rgba(52,211,153,0.52)", width: 1.35, xs: pYears, ys: pPr },
    { label: ja ? "全球平均" : "Global Mean", color: "#38bdf8", width: 2.5, xs: gYears, ys: gPr },
  ], "mm/d");
}

let _eduReplayAbort = false;

function skipEduReplayToFuture() {
  _eduReplayAbort = true;
}

async function runEducationReplayThenFuture() {
  const hi = EDU.historical;
  if (hi && hi.has_replay_frames && hi.dir) {
    _eduReplayAbort = false;
    const skipBtn = document.getElementById("edu-btn-skip-replay");
    if (skipBtn) skipBtn.style.display = "block";
    showToast(LANG === "ja" ? "ヒストリカル (1850→現在) を再生中..." : "Replaying Historical (1850→Present)...");
    try {
      const r0 = await fetch(`/api/monitor/snapshot?out_dir=${encodeURIComponent(hi.dir)}&source=monthly&frame=0`);
      const d0 = await r0.json();
      const nFrames = (d0 && d0.frame_count) ? Number(d0.frame_count) : 0;
      if (nFrames > 0) {
        const step = Math.max(1, Math.floor(nFrames / 28));
        for (let fi = 0; fi < nFrames && !_eduReplayAbort; fi += step) {
          const rf = await fetch(`/api/monitor/snapshot?out_dir=${encodeURIComponent(hi.dir)}&source=monthly&frame=${fi}`);
          const df = await rf.json();
          if (df && df.raster) {
            _applyMonitorFrame(df);
            const simY = 1850.0 + (Number(df.raster.sim_days || 0) / 365.2425);
            EDU.currentSimYear = simY;
            document.getElementById("edu-kpi-year").textContent = _decimalYearToIsoDate(simY);
            drawEduEmisEditor();
          }
          await new Promise(res => setTimeout(res, 220));
        }
      }
    } catch (_) {}
    if (skipBtn) skipBtn.style.display = "none";
  }
  await launchEducationRun("future");
}

let _eduGlossCat = "all";
let _eduGlossData = null;

async function ensureAndRenderEduGlossary() {
  if (_eduGlossData === null) {
    try {
      const r = await fetch("/api/edu/glossary");
      const d = await r.json();
      _eduGlossData = (d && Array.isArray(d.entries)) ? d.entries : [];
    } catch (_) { _eduGlossData = []; }
  }
  renderEduGlossary();
}

function setEduGlossCat(cat) { _eduGlossCat = cat; renderEduGlossary(); }

function renderEduGlossary() {
  const grid = document.getElementById("edu-gloss-grid");
  const catsEl = document.getElementById("edu-gloss-cats");
  const cntEl = document.getElementById("edu-gloss-count");
  const srchEl = document.getElementById("edu-gloss-search");
  if (!grid || !catsEl || !Array.isArray(_eduGlossData)) return;
  const ja = LANG === "ja";
  if (srchEl) srchEl.placeholder = ja ? "🔍 キーワード検索（例: 黒潮, 台風, 植物, ロスビー波）" : "🔍 Search keywords (e.g. Kuroshio, Typhoon, Plants, Rossby)";
  const catDefs = [
    ["all", ja ? "すべて" : "All"],
    ["geo_ocn", ja ? "🗺️ 地形・海" : "🗺️ Geography & Ocean"],
    ["weather", ja ? "🌦️ 大気・天気" : "🌦️ Weather & Winds"],
    ["climate", ja ? "🌍 気候帯・季節" : "🌍 Climate & Seasons"],
    ["waves", ja ? "〰️ 波動・循環" : "〰️ Waves & Circulation"],
    ["bio_ice", ja ? "🌱 生物・氷・炭素" : "🌱 Biosphere, Ice & Carbon"],
  ];
  catsEl.innerHTML = catDefs.map(([k, lbl]) => {
    const act = (_eduGlossCat === k);
    const st = act ? "background:rgba(56,189,248,0.22); border-color:#38bdf8; color:#e0f2fe; font-weight:700;" : "background:var(--panel-2); border-color:var(--border); color:var(--muted);";
    return `<button type="button" onclick="setEduGlossCat('${k}')" style="padding:4px 9px; font-size:11.5px; border-radius:999px; border:1px solid; cursor:pointer; ${st}">${lbl}</button>`;
  }).join("");
  const q = (srchEl ? srchEl.value : "").trim().toLowerCase();
  const badgeStyle = {
    "◎": ["rgba(16,185,129,0.18)", "#6ee7b7", ja ? "◎ しっかり再現" : "◎ Well Simulated"],
    "○": ["rgba(56,189,248,0.18)", "#7dd3fc", ja ? "○ 骨格を再現" : "○ Core Captured"],
    "△": ["rgba(245,158,11,0.18)", "#fcd34d", ja ? "△ 粗い・限定的" : "△ Coarse / Limited"],
    "✕": ["rgba(244,63,94,0.18)", "#fda4af", ja ? "✕ 非解像・省略" : "✕ Not Resolved / Off"],
  };
  const items = _eduGlossData.filter(item => {
    if (_eduGlossCat !== "all" && item.cat !== _eduGlossCat) return false;
    if (!q) return true;
    const hay = `${item.ja.t} ${item.ja.r} ${item.ja.m} ${item.en.t} ${item.en.r} ${item.en.m}`.toLowerCase();
    return hay.includes(q);
  });
  if (cntEl) cntEl.textContent = ja ? `${items.length} / ${_eduGlossData.length} 項目を表示中（教育モード G4・水平約500 km格子基準）` : `Showing ${items.length} / ${_eduGlossData.length} entries (Education Mode G4, ~500 km grid)`;
  grid.innerHTML = items.map(item => {
    const loc = ja ? item.ja : item.en;
    const [bg, fg, blbl] = badgeStyle[item.b] || badgeStyle["○"];
    return `<div style="background:rgba(15,23,42,0.62); border:1px solid var(--border); border-radius:9px; padding:10px 12px; font-size:12px; line-height:1.58;">` +
      `<div style="display:flex; align-items:center; justify-content:space-between; gap:6px; margin-bottom:5px;">` +
        `<span style="font-weight:700; font-size:13px; color:#f1f5f9;">${loc.t}</span>` +
        `<span style="font-size:10.5px; font-weight:700; padding:2px 7px; border-radius:999px; background:${bg}; color:${fg}; white-space:nowrap;">${blbl}</span>` +
      `</div>` +
      `<div style="color:#94a3b8; margin-bottom:4px;"><b style="color:#cbd5e1;">${ja ? "現実" : "Reality"}:</b> ${loc.r}</div>` +
      `<div style="color:#dbeafe;"><b style="color:#7dd3fc;">${ja ? "このモデル" : "This Model"}:</b> ${loc.m}</div>` +
    `</div>`;
  }).join("");
}

async function launchEducationRun(kind) {
  const devEl = document.getElementById("launch-device");
  const dev = devEl ? devEl.value : "auto";
  const { source, custom_dir } = _getEduHistSourceParams();
  const modeEl = document.querySelector("input[name='edu-admin-mode']:checked");
  const admin_start_mode = modeEl ? modeEl.value : "resume";
  const points = EDU.years.map((yr, i) => ({ year: yr, gtco2: EDU.gtco2[i] }));
  const res = await fetch("/api/edu/launch", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, points, device: dev, start_from_historical: true, source, custom_dir, admin_start_mode }),
  });
  const data = await res.json();
  if (!data.ok) { alert((LANG === "ja" ? "実行エラー: " : "Launch error: ") + data.error); return; }
  MON.outDir = data.out_dir;
  if (kind === "future") EDU.futureDir = data.out_dir;
  showToast(LANG === "ja" ? `教育モード実行を開始しました (PID ${data.pid})` : `Started Education Mode run (PID ${data.pid})`);
  fetchMonitorOnce();
  fetchEduStatusAndSeries();
}

function setGlobeRotMode(mode, speed = null) {
  if (mode === "const") {
    const spd = Math.max(1, Math.min(45, Math.round(Number(speed ?? GLOBE_VIEW.spinSpeed) || 12)));
    GLOBE_VIEW.rotMode = "const";
    GLOBE_VIEW.spinSpeed = spd;
  } else if (mode === "day") {
    GLOBE_VIEW.rotMode = "day";
    GLOBE_VIEW.spinSpeed = 0;
  } else {
    GLOBE_VIEW.rotMode = "still";
    GLOBE_VIEW.spinSpeed = 0;
  }
  updateGlobeRotUI();
}

function toggleDaySideRot() {
  setGlobeRotMode(GLOBE_VIEW.rotMode === "day" ? "still" : "day");
}

function onGlobeSpeedInput(val) {
  const v = Math.round(Number(val) || 0);
  if (v <= 0) setGlobeRotMode("still", 0);
  else setGlobeRotMode("const", v);
}

function resetGlobeView() {
  GLOBE_VIEW.lat0 = 18.0;
  GLOBE_VIEW.lon0 = GLOBE_VIEW.displaySubsolarLon !== null
    ? GLOBE_VIEW.displaySubsolarLon
    : (GLOBE_VIEW.subsolarLon !== null ? GLOBE_VIEW.subsolarLon : 140.0);
  setGlobeRotMode("day");
}

function bindGlobeInteractions() {
  ["globeHimawari", "globeTheater", "globeT2", "globeIR", "globeOLR", "globeSST", "globeOCN", "globeLAI"].forEach(id => {
    const cv = document.getElementById(id);
    if (!cv) return;
    let downX = 0, downY = 0;
    cv.addEventListener("mousedown", e => { downX = e.clientX; downY = e.clientY; GLOBE_VIEW.dragging = true; GLOBE_VIEW.lastX = e.clientX; GLOBE_VIEW.lastY = e.clientY; });
    if (id === "globeHimawari") {
      cv.addEventListener("click", e => {
        if (Math.hypot(e.clientX - downX, e.clientY - downY) < 6) openHimawariTheater();
      });
    }
    cv.addEventListener("mousemove", e => {
      if (GLOBE_VIEW.dragging) {
        const dx = e.clientX - GLOBE_VIEW.lastX, dy = e.clientY - GLOBE_VIEW.lastY;
        if (GLOBE_VIEW.rotMode !== "still" && Math.hypot(e.clientX - downX, e.clientY - downY) >= 2) {
          setGlobeRotMode("still", 0);
        }
        GLOBE_VIEW.lastX = e.clientX; GLOBE_VIEW.lastY = e.clientY;
        GLOBE_VIEW.lon0 = ((GLOBE_VIEW.lon0 - dx * 0.55 + 180) % 360) - 180;
        GLOBE_VIEW.lat0 = Math.max(-80, Math.min(80, GLOBE_VIEW.lat0 + dy * 0.55));
      }
      if (!MON.raster) return;
      const rect = cv.getBoundingClientRect();
      const X = ((e.clientX - rect.left) / rect.width * 300 - 150) / 132;
      const Y = (150 - (e.clientY - rect.top) / rect.height * 300) / 132;
      if (X*X + Y*Y > 1) return;
      const Z = Math.sqrt(Math.max(0, 1 - X*X - Y*Y));
      const lat0 = GLOBE_VIEW.lat0 * Math.PI / 180;
      const lat = Math.asin(Math.max(-1, Math.min(1, Z*Math.sin(lat0) + Y*Math.cos(lat0)))) * 180 / Math.PI;
      let lon = GLOBE_VIEW.lon0 + Math.atan2(X, Z*Math.cos(lat0) - Y*Math.sin(lat0)) * 180 / Math.PI;
      lon = ((lon + 180) % 360 + 360) % 360 - 180;
      const rH = MON.raster.height || 360;
      const rW = MON.raster.width || 720;
      const row = Math.max(0, Math.min(rH - 1, Math.floor((90.0 - lat) * (rH / 180.0))));
      const col = Math.max(0, Math.min(rW - 1, Math.floor((lon + 180.0) * (rW / 360.0))));
      const idx = row * rW + col;
      const t2v = -45 + (MON.rawT2[idx]/255) * 85;
      const irv = MON.rawIR ? (110 + (MON.rawIR[idx]/255) * 210) : 240;
      const precipv = (MON.rawOLR[idx]/255) * 25.0;
      const sstv = MON.rawSST ? (-2 + (MON.rawSST[idx]/255) * 34) : t2v;
      const showW = (document.getElementById("ocn-panel-mode")?.value === "wind") || MON.raster.ocn_is_wind;
      const spdMax = (MON.raster.ocn_spd_range && MON.raster.ocn_spd_range[1]) || 1.2;
      const spdv = showW && MON.rawWindSpd ? ((MON.rawWindSpd[idx]/255) * 30.0) : (MON.rawOcnSpd ? ((MON.rawOcnSpd[idx]/255) * spdMax) : 0.0);
      const spdLbl = showW ? "|u₈₅₀|" : "|u_ocn|";
      const r3 = MON.raster.lai_range || [0.0, 7.0];
      const v3 = r3[0] + (MON.rawLAI[idx]/255) * (r3[1] - r3[0]);
      const lbl3 = MON.esmLabel || "LAI [m² m⁻²]";
      const stype = MON.rawSurf[idx] === 0 ? (LANG==="ja"?"海洋":"Ocean") : (MON.rawSurf[idx] === 2 ? (LANG==="ja"?"氷床":"IceSheet") : (LANG==="ja"?"陸域":"Land"));
      const ptLbl = LANG === "ja" ? "地点" : "Point";
      const sstTxt = MON.rawSurf[idx] === 0 ? ` | SST: ${sstv.toFixed(1)}°C` : "";
      let hesmTxt = "";
      if (MON.rawNationId && MON.rawNationId[idx] < 255) {
        const nid = MON.rawNationId[idx];
        const pdStr = MON.rawPopDens ? ` · Pop ${Math.max(0, Math.expm1((MON.rawPopDens[idx] / 255.0) * Math.log1p(5000.0))).toFixed(0)}/km²` : "";
        const nObj = (MON.hesm && Array.isArray(MON.hesm.nations)) ? MON.hesm.nations.find(n => n.id === nid) : null;
        const _tb = nObj ? _traitInfo(nObj.cabinet_traits) : null;
        const nMeta = nObj ? ` (${_tb.label}, W=${(nObj.power_w*100).toFixed(1)}%)` : "";
        hesmTxt = ` | 🏛️ N#${nid}${nMeta}${pdStr}`;
      }
      document.getElementById("hover-coords").textContent =
        `${ptLbl} (${lat.toFixed(1)}°, ${lon.toFixed(1)}°, ${stype}) — T₂: ${t2v.toFixed(1)}°C | OLR: ${irv.toFixed(0)} W/m² | P: ${precipv.toFixed(1)} mm/d${sstTxt} | ${spdLbl}: ${spdv.toFixed(2)} m/s | ${lbl3}: ${v3.toFixed(2)}${hesmTxt}`;
    });
  });
  window.addEventListener("mouseup", () => { GLOBE_VIEW.dragging = false; GRID_VIEW.dragging = false; });
  const gcv = document.getElementById("gridCanvas");
  if (gcv) {
    gcv.style.cursor = "grab";
    gcv.addEventListener("mousedown", e => { GRID_VIEW.dragging = true; GRID_VIEW.lastX = e.clientX; GRID_VIEW.lastY = e.clientY; });
    gcv.addEventListener("mousemove", e => {
      if (!GRID_VIEW.dragging) return;
      const dx = e.clientX - GRID_VIEW.lastX, dy = e.clientY - GRID_VIEW.lastY;
      GRID_VIEW.lastX = e.clientX; GRID_VIEW.lastY = e.clientY;
      GRID_VIEW.lon0 = ((GRID_VIEW.lon0 - dx * 0.5 + 180) % 360) - 180;
      GRID_VIEW.lat0 = Math.max(-80, Math.min(80, GRID_VIEW.lat0 + dy * 0.5));
      drawGridCanvas();
    });
  }
}

/* --- OFFLINE MARKDOWN + RECURSIVE-DESCENT LATEX DOCUMENTATION VIEWER --- */
function escHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

const _TEX_SYMS = {
  alpha:"α", beta:"β", gamma:"γ", delta:"δ", epsilon:"ε", varepsilon:"ε", zeta:"ζ",
  eta:"η", theta:"θ", vartheta:"ϑ", iota:"ι", kappa:"κ", lambda:"λ", mu:"μ", nu:"ν",
  xi:"ξ", pi:"π", varpi:"ϖ", rho:"ρ", varrho:"ϱ", sigma:"σ", varsigma:"ς", tau:"τ",
  upsilon:"υ", phi:"φ", varphi:"φ", chi:"χ", psi:"ψ", omega:"ω",
  Gamma:"Γ", Delta:"Δ", Theta:"Θ", Lambda:"Λ", Xi:"Ξ", Pi:"Π", Sigma:"Σ",
  Upsilon:"Υ", Phi:"Φ", Psi:"Ψ", Omega:"Ω",
  nabla:"∇", partial:"∂", infty:"∞", ell:"ℓ", hbar:"ℏ", Re:"ℜ", Im:"ℑ",
  cdot:"·", cdotp:"·", times:"×", div:"÷", pm:"±", mp:"∓", ast:"∗", star:"⋆", circ:"°", bullet:"•",
  le:"≤", leq:"≤", ge:"≥", geq:"≥", ll:"≪", gg:"≫", ne:"≠", neq:"≠", approx:"≈",
  simeq:"≃", sim:"∼", equiv:"≡", propto:"∝", cong:"≅", doteq:"≐",
  to:"→", rightarrow:"→", leftarrow:"←", leftrightarrow:"↔", Rightarrow:"⇒", Leftarrow:"⇐",
  Leftrightarrow:"⇔", implies:"⇒", iff:"⇔", mapsto:"↦", uparrow:"↑", downarrow:"↓",
  in:"∈", notin:"∉", subset:"⊂", subseteq:"⊆", supset:"⊃", cup:"∪", cap:"∩",
  forall:"∀", exists:"∃", neg:"¬", land:"∧", lor:"∨", empty:"∅", varnothing:"∅",
  sum:"∑", prod:"∏", int:"∫", oint:"∮",
  dots:"…", ldots:"…", cdots:"⋯", vdots:"⋮", ddots:"⋱",
  langle:"⟨", rangle:"⟩", lfloor:"⌊", rfloor:"⌋", lceil:"⌈", rceil:"⌉",
  vert:"|", mid:"∣", parallel:"∥", backslash:"\\", prime:"′", dagger:"†",
  oplus:"⊕", otimes:"⊗", top:"⊤", bot:"⊥", perp:"⊥", angle:"∠",
  quad:"&emsp;", qquad:"&emsp;&emsp;", enspace:"&ensp;", thinspace:"&thinsp;"
};
const _TEX_MATH_ITALIC_GREEK = {
  alpha:"𝛼", beta:"𝛽", gamma:"𝛾", delta:"𝛿", epsilon:"𝜀", varepsilon:"𝜀", zeta:"𝜁",
  eta:"𝜂", theta:"𝜃", vartheta:"𝜗", iota:"𝜄", kappa:"𝜅", lambda:"𝜆", mu:"𝜇", nu:"𝜈",
  xi:"𝜉", pi:"𝜋", varpi:"𝜛", rho:"𝜌", varrho:"𝜚", sigma:"𝜎", varsigma:"𝜍", tau:"𝜏",
  upsilon:"𝜐", phi:"𝜙", varphi:"𝜑", chi:"𝜒", psi:"𝜓", omega:"𝜔", ell:"ℓ"
};
function _toMathItalicChar(ch) {
  const c = ch.charCodeAt(0);
  if (c >= 65 && c <= 90) return String.fromCodePoint(0x1D434 + (c - 65));
  if (c === 104) return "\u210E"; // Planck italic h
  if (c >= 97 && c <= 122) return String.fromCodePoint(0x1D44E + (c - 97));
  return escHtml(ch);
}
const _TEX_FUNCS = new Set([
  "exp","ln","log","sin","cos","tan","cot","sec","csc","arcsin","arccos","arctan",
  "sinh","cosh","tanh","max","min","sup","inf","lim","arg","det","dim","ker",
  "sgn","mod","bmod","gcd","erf","erfc","atan2","expm1","log1p","clamp","clip"
]);

function _parseLatex(src, upright = false) {
  let i = 0;
  const n = src.length;
  const skipWs = () => { while (i < n && /\s/.test(src[i])) i++; };

  function readGroup() {
    skipWs();
    if (i >= n) return "";
    if (src[i] === "{") {
      i++;
      const inner = parseSeq("}");
      if (i < n && src[i] === "}") i++;
      return inner;
    }
    return parseAtom();
  }

  function readRawGroup() {
    skipWs();
    if (i >= n) return "";
    if (src[i] === "{") {
      let depth = 0, start = i + 1;
      for (; i < n; i++) {
        if (src[i] === "\\" && i + 1 < n) { i++; continue; }
        if (src[i] === "{") depth++;
        else if (src[i] === "}") {
          depth--;
          if (depth === 0) { const s = src.slice(start, i); i++; return s; }
        }
      }
      return src.slice(start);
    }
    return src[i++];
  }

  function readOptBracket() {
    skipWs();
    if (i < n && src[i] === "[") {
      i++;
      const start = i;
      let depth = 1;
      while (i < n && depth > 0) {
        if (src[i] === "[") depth++;
        else if (src[i] === "]") depth--;
        if (depth > 0) i++;
      }
      const content = src.slice(start, i);
      if (i < n && src[i] === "]") i++;
      return content;
    }
    return null;
  }

  function parseEnv(envName) {
    const endTag = `\\end{${envName}}`;
    const endIdx = src.indexOf(endTag, i);
    const body = endIdx >= 0 ? src.slice(i, endIdx) : src.slice(i);
    i = endIdx >= 0 ? endIdx + endTag.length : n;
    const rows = body.split(/\\\\/).map(r => r.trim()).filter(r => r.length > 0);
    if (envName === "cases") {
      const trs = rows.map(r => {
        const cols = r.split("&").map(c => _parseLatex(c.trim()));
        return `<tr><td class="al-l">${cols[0] || ""}</td><td class="al-l" style="padding-left:14px !important;">${cols.slice(1).join(" ")}</td></tr>`;
      }).join("");
      return `<span class="math-cases-wrap"><span class="math-cases-brace">{</span><table class="math-aligned">${trs}</table></span>`;
    }
    const trs = rows.map(r => {
      const cols = r.split("&").map(c => _parseLatex(c.trim()));
      if (cols.length === 1) return `<tr><td colspan="2" class="al-l">${cols[0]}</td></tr>`;
      return `<tr>${cols.map((c, ci) => `<td class="${ci % 2 === 0 ? "al-r" : "al-l"}">${c}</td>`).join("")}</tr>`;
    }).join("");
    return `<table class="math-aligned">${trs}</table>`;
  }

  function parseAtom() {
    skipWs();
    if (i >= n) return "";
    const ch = src[i];
    if (ch === "{") {
      i++;
      const inner = parseSeq("}");
      if (i < n && src[i] === "}") i++;
      return inner;
    }
    if (ch === "\\") {
      i++;
      if (i >= n) return "";
      const c1 = src[i];
      if (!/[A-Za-z]/.test(c1)) {
        i++;
        if (c1 === "," || c1 === ";") return "&thinsp;";
        if (c1 === ":") return "&nbsp;";
        if (c1 === "!") return "";
        if (c1 === " ") return "&nbsp;";
        if (c1 === "\\") return "<br/>";
        if (c1 === "|") return "∥";
        if (c1 === "{" || c1 === "}" || c1 === "%" || c1 === "_" || c1 === "$" || c1 === "#") return escHtml(c1);
        return escHtml(c1);
      }
      const start = i;
      while (i < n && /[A-Za-z]/.test(src[i])) i++;
      const cmd = src.slice(start, i);

      if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
        const num = readGroup();
        const den = readGroup();
        return `<span class="math-frac"><span>${num}</span><span>${den}</span></span>`;
      }
      if (cmd === "sqrt") {
        const opt = readOptBracket();
        const arg = readGroup();
        const idxHtml = opt ? `<sup style="font-size:0.7em;margin-right:-2px;">${_parseLatex(opt)}</sup>` : "";
        return `${idxHtml}<span class="math-sqrt"><span class="math-sqrt-rad">√</span><span class="math-sqrt-body">${arg}</span></span>`;
      }
      if (cmd === "mathrm" || cmd === "text" || cmd === "textrm" || cmd === "operatorname" || cmd === "rm") {
        if (cmd === "rm") return "";
        const raw = readRawGroup();
        if (cmd === "text" || cmd === "textrm") return `<span class="math-rm">${escHtml(raw)}</span>`;
        return `<span class="math-rm">${_parseLatex(raw, true)}</span>`;
      }
      if (cmd === "mathbf" || cmd === "boldsymbol" || cmd === "bm") {
        const raw = readRawGroup();
        return `<span class="math-bf">${_parseLatex(raw, true)}</span>`;
      }
      if (cmd === "mathcal" || cmd === "mathbb" || cmd === "mathit" || cmd === "mathsf") {
        return `<span class="math-rm">${readGroup()}</span>`;
      }
      if (cmd === "overline" || cmd === "bar") {
        return `<span class="math-over">${readGroup()}</span>`;
      }
      if (cmd === "hat" || cmd === "widehat") {
        return `${readGroup()}\u0302`;
      }
      if (cmd === "tilde" || cmd === "widetilde") {
        return `${readGroup()}\u0303`;
      }
      if (cmd === "vec") {
        return `<span class="math-bf">${readGroup()}</span>`;
      }
      if (cmd === "dot") return `${readGroup()}\u0307`;
      if (cmd === "ddot") return `${readGroup()}\u0308`;
      if (cmd === "underbrace" || cmd === "overbrace") {
        const body = readGroup();
        skipWs();
        let note = "";
        if (i < n && (src[i] === "_" || src[i] === "^")) {
          i++;
          note = readGroup();
        }
        return `<span class="math-under"><span>${body}</span><span>${note}</span></span>`;
      }
      if (cmd === "left" || cmd === "right" || cmd === "big" || cmd === "Big" || cmd === "bigg" || cmd === "Bigg" || cmd === "bigl" || cmd === "bigr" || cmd === "Bigl" || cmd === "Bigr") {
        skipWs();
        if (i < n && src[i] === ".") { i++; return ""; }
        if (i < n && src[i] === "\\") return parseAtom();
        if (i < n) return `<span class="math-rm">${escHtml(src[i++])}</span>`;
        return "";
      }
      if (cmd === "begin") {
        const env = readRawGroup().trim();
        return parseEnv(env);
      }
      if (cmd === "end") {
        readRawGroup();
        return "";
      }
      if (cmd === "tag") {
        readRawGroup();
        return "";
      }
      if (cmd === "displaystyle" || cmd === "textstyle" || cmd === "limits" || cmd === "nolimits" || cmd === "nonumber" || cmd === "notag") {
        return "";
      }
      if (_TEX_FUNCS.has(cmd)) {
        return `<span class="math-rm">${cmd}</span>`;
      }
      if (Object.prototype.hasOwnProperty.call(_TEX_SYMS, cmd)) {
        if (!upright && Object.prototype.hasOwnProperty.call(_TEX_MATH_ITALIC_GREEK, cmd)) {
          return _TEX_MATH_ITALIC_GREEK[cmd];
        }
        return `<span class="math-rm">${_TEX_SYMS[cmd]}</span>`;
      }
      return `<span class="math-rm">${escHtml(cmd)}</span>`;
    }
    i++;
    if (ch === "&") return "&emsp;";
    if (/[0-9.,:;()[\]=+\-/*<>|!]/.test(ch)) return `<span class="math-rm">${escHtml(ch)}</span>`;
    if (!upright && /[A-Za-z]/.test(ch)) return _toMathItalicChar(ch);
    return escHtml(ch);
  }

  function parseSeq(stopChar) {
    let out = "";
    while (i < n) {
      if (stopChar && src[i] === stopChar) break;
      if (/\s/.test(src[i])) {
        while (i < n && /\s/.test(src[i])) i++;
        if (out && !out.endsWith(" ")) out += " ";
        continue;
      }
      if (src[i] === "^" || src[i] === "_") {
        const tag = src[i++] === "^" ? "sup" : "sub";
        out += `<${tag}>${readGroup()}</${tag}>`;
        continue;
      }
      let atom = parseAtom();
      let sup = null, sub = null;
      while (true) {
        const saved = i;
        skipWs();
        if (i < n && src[i] === "^" && sup === null) { i++; sup = readGroup(); }
        else if (i < n && src[i] === "_" && sub === null) { i++; sub = readGroup(); }
        else { i = saved; break; }
      }
      if (sub !== null) atom += `<sub>${sub}</sub>`;
      if (sup !== null) atom += `<sup>${sup}</sup>`;
      out += atom;
    }
    return out;
  }

  return parseSeq(null);
}

function _renderKatexOrFallback(tex, displayMode) {
  const clean = String(tex || "").trim();
  if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
    try {
      return window.katex.renderToString(clean, {
        displayMode: Boolean(displayMode),
        throwOnError: false,
        strict: false,
        trust: false,
      });
    } catch (_) { /* fall through to offline renderer */ }
  }
  return _parseLatex(clean);
}

function renderLatexPretty(tex) {
  return _renderKatexOrFallback(tex, false);
}

function renderMathBlock(tex) {
  let raw = String(tex || "").trim();
  let tagText = "";
  raw = raw.replace(/\\tag\{([^{}]+)\}/g, (_, t) => { tagText = t.trim(); return ""; }).trim();
  const eqHtml = _renderKatexOrFallback(raw, true);
  const tagHtml = tagText ? `<div class="math-tag">(${escHtml(tagText)})</div>` : "";
  return `<div class="math-block"><div class="math-block-eq">${eqHtml}</div>${tagHtml}</div>`;
}

function _resolveDocAssetUrl(href) {
  const clean = href.replace(/^\.\//, "");
  if (clean.startsWith("assets/")) return "/docs/" + clean;
  if (clean.startsWith("docs/assets/")) return "/" + clean;
  if (clean.startsWith("../docs/assets/")) return "/docs/assets/" + clean.slice("../docs/assets/".length);
  return href;
}

function renderInlineMd(line) {
  const slots = [];
  const stash = (html) => { const idx = slots.length; slots.push(html); return `@@S${idx}@@`; };

  // 1. Protect inline code spans first so `$` inside backticks is never parsed as math
  let s = line.replace(/`([^`]+)`/g, (_, code) => stash(`<code>${escHtml(code)}</code>`));
  // 2. Protect inline images ![alt](href)
  s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, href) => {
    const src = _resolveDocAssetUrl(href.trim());
    return stash(`<figure class="doc-fig"><img src="${escHtml(src)}" alt="${escHtml(alt)}" loading="lazy"/>${alt ? `<figcaption>${escHtml(alt)}</figcaption>` : ""}</figure>`);
  });
  // 3. Protect inline math $...$ and \(...\)
  s = s.replace(/\\\((.+?)\\\)/g, (_, m) => stash(`<span class="math-inline">${renderLatexPretty(m)}</span>`));
  s = s.replace(/(^|[^\\])\$([^$\n]+?)\$/g, (_, pre, m) => pre + stash(`<span class="math-inline">${renderLatexPretty(m)}</span>`));
  s = s.replace(/\\\$/g, "$");
  // 4. Preserve safe inline <sub>/<sup> tags used in GitHub-native READMEs & docs
  s = s.replace(/<(sub|sup)>([^<]+)<\/\1>/gi, (_, tag, inner) => stash(`<${tag.toLowerCase()}>${escHtml(inner)}</${tag.toLowerCase()}>`));

  s = escHtml(s);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, txt, href) =>
    href.startsWith("#") ? `<a href="${href}" style="color:var(--accent)">${txt}</a>` : `<span style="color:var(--accent)">${txt}</span>`
  );
  // Restore stashed HTML (may be nested once)
  for (let p = 0; p < 2; p++) {
    s = s.replace(/@@S(\d+)@@/g, (_, idx) => slots[Number(idx)]);
  }
  return s;
}

function renderMarkdownWithMath(md) {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  let html = "", inCode = false, inMath = false, mathBuf = [], inList = false, inTable = false, toc = [];
  const flushList = () => { if (inList) { html += "</ul>"; inList = false; } };
  const flushTable = () => { if (inTable) { html += "</tbody></table>"; inTable = false; } };

  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    const trimmed = ln.trim();
    if (trimmed.startsWith("```")) {
      flushList(); flushTable();
      if (!inCode) { html += "<pre><code>"; inCode = true; } else { html += "</code></pre>"; inCode = false; }
      continue;
    }
    if (inCode) { html += escHtml(ln) + "\n"; continue; }

    if (trimmed === "$$" || trimmed === "\\[" || trimmed === "\\]") {
      flushList(); flushTable();
      if (!inMath && trimmed !== "\\]") { inMath = true; mathBuf = []; }
      else { html += renderMathBlock(mathBuf.join("\n")); inMath = false; }
      continue;
    }
    if (inMath) { mathBuf.push(ln); continue; }
    if (trimmed.startsWith("$$") && trimmed.endsWith("$$") && trimmed.length > 4) {
      flushList(); flushTable();
      html += renderMathBlock(trimmed.slice(2, -2)); continue;
    }

    // Standalone image line -> full textbook figure card
    const imgM = trimmed.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (imgM) {
      flushList(); flushTable();
      const alt = imgM[1], src = _resolveDocAssetUrl(imgM[2].trim());
      html += `<figure class="doc-fig"><img src="${escHtml(src)}" alt="${escHtml(alt)}" loading="lazy"/>${alt ? `<figcaption>${escHtml(alt)}</figcaption>` : ""}</figure>`;
      continue;
    }

    const hm = ln.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      flushList(); flushTable();
      const lvl = hm[1].length, rawTitle = hm[2].replace(/`([^`]+)`/g, "$1").replace(/\$([^$]+)\$/g, "$1");
      const id = "sec-" + toc.length;
      if (lvl === 2 || lvl === 3) toc.push({ id, lvl, text: rawTitle });
      html += `<h${lvl} id="${id}">${renderInlineMd(hm[2])}</h${lvl}>`;
      continue;
    }
    if (trimmed === "---") { flushList(); flushTable(); html += "<hr style='border:none;border-top:1px solid var(--border);margin:16px 0;'/>"; continue; }
    if (trimmed.startsWith("|") && ln.includes("|")) {
      flushList();
      const cells = trimmed.slice(1, -1).split("|").map(c => c.trim());
      if (cells.every(c => /^:?-{2,}:?$/.test(c))) continue;
      if (!inTable) {
        inTable = true;
        html += "<table><thead><tr>" + cells.map(c => `<th>${renderInlineMd(c)}</th>`).join("") + "</tr></thead><tbody>";
      } else {
        html += "<tr>" + cells.map(c => `<td>${renderInlineMd(c)}</td>`).join("") + "</tr>";
      }
      continue;
    } else { flushTable(); }

    if (trimmed.startsWith("> ")) { flushList(); html += `<blockquote>${renderInlineMd(trimmed.slice(2))}</blockquote>`; continue; }
    const lm = ln.match(/^\s*(?:[-*]|\d+\.)\s+(.+)$/);
    if (lm) {
      if (!inList) { html += "<ul style='padding-left:20px;margin:6px 0;'>"; inList = true; }
      html += `<li>${renderInlineMd(lm[1])}</li>`;
      continue;
    } else { flushList(); }

    if (trimmed === "") { html += "<div style='height:6px'></div>"; continue; }
    html += `<p style='margin:6px 0;'>${renderInlineMd(ln)}</p>`;
  }
  flushList(); flushTable();
  return { html, toc };
}

async function loadDoc(base) {
  CURRENT_DOC_BASE = base || "formulation";
  ["formulation","formulation_hesm","configurations","architecture","readme"].forEach(b => {
    const btn = document.getElementById("docbtn-" + b);
    if (btn) btn.className = b === CURRENT_DOC_BASE ? "preset-btn active" : "preset-btn";
  });
  const docKey = `${CURRENT_DOC_BASE}_${LANG}`;
  const res = await fetch("/api/docs?name=" + encodeURIComponent(docKey));
  const data = await res.json();
  if (!data.ok) { document.getElementById("doc-viewer").innerHTML = `<p>${data.error}</p>`; return; }
  document.getElementById("doc-filename-badge").textContent = data.filename;
  const rendered = renderMarkdownWithMath(data.markdown);
  const viewer = document.getElementById("doc-viewer");
  viewer.innerHTML = rendered.html;
  viewer.scrollTop = 0;
  document.getElementById("doc-toc").innerHTML = rendered.toc.map(t =>
    `<a class="toc-link ${t.lvl===3?"h3":""}" onclick="document.getElementById('${t.id}')?.scrollIntoView({behavior:'smooth'})">${escHtml(t.text)}</a>`
  ).join("");
}

async function fetchHesmStatus() {
  const el = document.getElementById("hesm-gemma-badge");
  if (!el) return;
  try {
    const r = await fetch("/api/hesm/status");
    const d = await r.json();
    if (d.ok) {
      el.innerHTML = d.is_cached
        ? `<span class="hesm-pill ok">✓ ${escHtml(d.default_repo)} cached</span>`
        : `<span class="hesm-pill warn">⏬ ${escHtml(d.default_repo)} (auto-fetch on setup/run)</span>`;
    }
  } catch (e) { /* quiet */ }
}

function syncHesmConfigUI() {
  const se = STATE.config?.socioecon || {};
  const en = Boolean(se.enable_socioecon);
  const gm = String(se.governance_mode || "heuristic");
  const bg = document.getElementById("btn-hesm-gemma");
  const bh = document.getElementById("btn-hesm-heur");
  const bo = document.getElementById("btn-hesm-off");
  if (bg) bg.classList.toggle("active", en && gm === "local_gemma");
  if (bh) bh.classList.toggle("active", en && gm !== "local_gemma");
  if (bo) bo.classList.toggle("active", !en);
}

function applyHesmPreset(mode) {
  const se = STATE.config.socioecon || (STATE.config.socioecon = {});
  const f = STATE.config.forcing || (STATE.config.forcing = {});
  if (mode === "off") {
    se.enable_socioecon = false;
  } else {
    se.enable_socioecon = true;
    se.governance_mode = (mode === "local_gemma") ? "local_gemma" : "heuristic";
    f.enable_ocean_bgc = true;
    f.enable_ocean_o2_omz = true;
    f.enable_land_carbon = true;
    f.enable_land_nitrogen = true;
    f.enable_bgc_fe_lnox_coupling = true;
    f.co2_mode = "prognostic";
    f.enable_prognostic_ch4_n2o = true;
    f.enable_lulcc = true;
    f.enable_anthro_aerosols = true;
    f.enable_anthro_ndep = true;
  }
  renderAll();
  const msg = mode === "off"
    ? (LANG === "ja" ? "HESM (内生社会経済・AI国家) を OFF にしました" : "Disabled HESM socioeconomics & AI governance")
    : (LANG === "ja" ? `HESM (${se.governance_mode}) と双方向 C/N/土地利用結合を ON にしました` : `Enabled HESM (${se.governance_mode}) with full C/N/LULCC coupling`);
  showToast(msg);
}

function _traitInfo(ct) {
  const h = Math.max(0, Math.min(1, Number(ct?.horizon ?? 0.45)));
  const o = Math.max(0, Math.min(1, Number(ct?.openness ?? 0.50)));
  const r = Math.max(0, Math.min(1, Number(ct?.redistribution ?? 0.45)));
  const color = `rgb(${Math.round(235 - 165 * h)}, ${Math.round(115 + 115 * o)}, ${Math.round(120 + 125 * r)})`;
  const label = `H${Math.round(h * 100)}·O${Math.round(o * 100)}·R${Math.round(r * 100)}`;
  return { h, o, r, color, label };
}

function renderHesmMonitor() {
  const card = document.getElementById("hesm-monitor-card");
  if (!card) return;
  const h = MON.hesm;
  const cfgEn = Boolean(STATE.config?.socioecon?.enable_socioecon);
  if (!h && !cfgEn) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  const pillsEl = document.getElementById("hesm-summary-pills");
  const natEl = document.getElementById("hesm-nations-box");
  const copEl = document.getElementById("hesm-cop-box");
  if (!h) {
    if (pillsEl) pillsEl.innerHTML = `<span class="hesm-pill">${LANG === "ja" ? "HESM 年次テレメトリ待機中..." : "Waiting for HESM telemetry..."}</span>`;
    if (natEl) natEl.innerHTML = `<div class="sub" style="padding:8px;">${LANG === "ja" ? "シミュレーション開始後に各国データと国境線・都市域が描画されます。" : "National levers, borders, and urban clusters appear once the coupled run outputs live frames."}</div>`;
    if (copEl) copEl.innerHTML = `<div class="sub" style="padding:8px;">${LANG === "ja" ? "COP 交渉記録を待機中..." : "Waiting for COP summit records..."}</div>`;
    return;
  }
  if (pillsEl) {
    const cbamCls = h.cbam_active ? "hesm-pill ok" : "hesm-pill";
    const saiCls = h.sai_deployed_tg_so2_yr > 0.01 ? "hesm-pill warn" : (h.sai_moratorium_active ? "hesm-pill ok" : "hesm-pill");
    const domW = ((h.dominant_bloc_power_share ?? 0) * 100).toFixed(0);
    const integPct = ((h.mean_market_integration ?? 0) * 100).toFixed(0);
    const blocCls = (h.dominant_bloc_power_share ?? 0) >= 0.65 || (h.mean_market_integration ?? 0) >= 0.50 ? "hesm-pill ok" : ((h.global_trust ?? 0.45) < 0.30 ? "hesm-pill warn" : "hesm-pill");
    pillsEl.innerHTML = [
      `<span class="hesm-pill">Yr ${h.year ?? 0}</span>`,
      `<span class="${blocCls}">Top Bloc #${h.dominant_bloc_leader_id ?? 0}: ${domW}% W · Integ ${integPct}% · T=${((h.global_trust ?? 0.45)*100).toFixed(0)}%</span>`,
      `<span class="hesm-pill ok">${escHtml(String(h.backend_used || h.governance_mode || "heuristic"))}</span>`,
      `<span class="hesm-pill">Pop ${(h.global_pop_billion ?? 0).toFixed(2)}B (${((h.urban_pop_share ?? 0)*100).toFixed(0)}% urb)</span>`,
      `<span class="hesm-pill">GDP $${(h.global_gdp_tusd ?? 0).toFixed(1)}T</span>`,
      `<span class="hesm-pill">CO₂ ${(h.emis_co2_pgc_yr ?? 0).toFixed(2)} PgC/yr</span>`,
      `<span class="hesm-pill">🔍 Tools ${h.total_tool_calls ?? 0} · Disc ${h.nations_discovered_warming ?? 0}/${h.n_nations ?? 0}</span>`,
      `<span class="${cbamCls}">CBAM ${((h.cbam_quorum_weight ?? 0)*100).toFixed(0)}% ${h.cbam_active ? "ACTIVE" : "<55%"}</span>`,
      `<span class="${saiCls}">SAI ${(h.sai_deployed_tg_so2_yr ?? 0).toFixed(2)} Tg (Ban ${((h.sai_ban_weight ?? 0)*100).toFixed(0)}%)</span>`,
    ].join("");
  }
  if (natEl) {
    const nations = (h.nations || []).slice().sort((a, b) => (b.power_w || 0) - (a.power_w || 0));
    natEl.innerHTML = nations.map(n => {
      const tb = _traitInfo(n.cabinet_traits);
      const pCol = tb.color;
      const ewRaw = n.power_mix_shares || n.energy_invest_weights || [0.55, 0.22, 0.01, 0.04, 0.18, 0.0];
      const ew = ewRaw.length === 6 ? ewRaw : [ewRaw[0]||0.4, ewRaw[1]||0.3, (ewRaw[2]||0.2)*0.2, (ewRaw[2]||0.2)*0.35, (ewRaw[2]||0.2)*0.45, ewRaw[3]||0.1];
      const wPct = ((n.power_w || 0) * 100).toFixed(1);
      const appPct = ((n.approval || 0) * 100).toFixed(0);
      const turnBadge = n.turned_over ? `<span class="hesm-pill warn">🔄 Election Turnover</span>` : "";
      const cbamTag = n.join_cbam ? `<span class="hesm-pill ok">CBAM</span>` : "";
      const alignTag = (n.align_with_nation_id != null && n.align_with_nation_id >= 0) ? `<span class="hesm-pill ok">Align→#${n.align_with_nation_id} (θ=${((n.policy_alignment_strength||0)*100).toFixed(0)}%)</span>` : "";
      const bioTag = (n.biofuel_cropland_share || 0) > 0.03 ? `<span class="hesm-pill">Biofuel ${((n.biofuel_cropland_share||0)*100).toFixed(0)}%</span>` : "";
      const discTag = n.discovered_warming ? `<span class="hesm-pill warn">🌡️ Warming Discovered</span>` : "";
      const petroTag = (n.oilgas_reserve_pgc || 0) > 25 ? `<span class="hesm-pill" title="Oil/Gas Reserve">🛢️ ${(n.oilgas_reserve_pgc||0).toFixed(0)} PgC</span>` : "";
      const toolTag = (Array.isArray(n.last_tools_used) && n.last_tools_used.length)
        ? `<span class="hesm-pill" title="${escHtml(n.last_tools_used.join(", "))}">🔍 ${n.last_tools_used.length}</span>`
        : "";
      const thoughtText = n.last_cabinet_memo || n.last_thought_summary || "";
      const memTag = (n.memory_entries || 0) > 0 ? `<span class="hesm-pill" title="Cabinet journal entries">📝 ${n.memory_entries}</span>` : "";
      const thoughtLine = thoughtText
        ? `<div style="color:#cbd5e1; font-size:0.74rem; margin-top:2px; font-style:italic;">${escHtml(thoughtText)}</div>`
        : "";
      return `<div class="hesm-nation-card" style="border-left:3px solid ${pCol};">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px; align-items:center;">
          <div><strong>Nation #${n.id}</strong> <span class="hesm-pill" style="color:${pCol}; border-color:${pCol};" title="Continuous mandate weights: Horizon / Openness / Redistribution">${tb.label}</span> ${cbamTag} ${alignTag} ${bioTag} ${petroTag} ${discTag} ${toolTag} ${memTag} ${turnBadge}</div>
          <div style="font-family:var(--mono); color:#e2e8f0;">W=${wPct}% | V=${appPct}% | Tar=${((n.import_tariff_rate||0)*100).toFixed(0)}% | Duty=$${(n.carbon_tax_usd_tco2||0).toFixed(0)}</div>
        </div>
        <div style="color:#94a3b8; margin-top:3px;">
          Pop ${(n.pop_million||0).toFixed(1)}M (${(n.pop_growth_pct||0).toFixed(1)}%, Dep65+=${((n.old_age_dep||0)*100).toFixed(0)}%) · GDP $${(n.gdp_tusd||0).toFixed(2)}T (Debt ${((n.debt_to_gdp||0.35)*100).toFixed(0)}%) · Health=${(n.public_health_index||78).toFixed(0)} · Water=${(n.water_security_index||84).toFixed(0)} · Pov=${(n.poverty_rate_pct||28).toFixed(0)}% · Grid=${(n.grid_perf_index||100).toFixed(0)}
        </div>
        ${thoughtLine}
        <div class="hesm-bar-wrap" title="Coal / Oil-Gas / Solar PV / Wind / Hydro / Nuclear-Firm">
          <div style="width:${(ew[0]*100).toFixed(1)}%; background:#475569;"></div>
          <div style="width:${(ew[1]*100).toFixed(1)}%; background:#f97316;"></div>
          <div style="width:${(ew[2]*100).toFixed(1)}%; background:#facc15;"></div>
          <div style="width:${(ew[3]*100).toFixed(1)}%; background:#38bdf8;"></div>
          <div style="width:${(ew[4]*100).toFixed(1)}%; background:#0ea5e9;"></div>
          <div style="width:${(ew[5]*100).toFixed(1)}%; background:#a855f7;"></div>
        </div>
      </div>`;
    }).join("");
  }
  if (copEl) {
    const cs = h.latest_cop_summit;
    const evs = (h.event_log || []).slice().reverse().slice(0, 6);
    let html = "";
    if (cs && Array.isArray(cs.round2) && cs.round2.length > 0) {
      const r1Map = new Map((cs.round1 || []).map(x => [x.nation_id, x]));
      const ranked = (cs.ranked_powers && cs.ranked_powers.length) ? cs.ranked_powers : cs.round2.map(x => x.nation_id);
      const r2ById = new Map(cs.round2.map(x => [x.nation_id, x]));
      const callersTxt = (Array.isArray(cs.summit_callers) && cs.summit_callers.length)
        ? ` · Called by #${cs.summit_callers.join(", #")}`
        : "";
      const rndTxt = cs.num_rounds ? ` · Rounds 1→${cs.num_rounds}${cs.converged ? " (converged)" : ""}` : "";
      html += `<div class="hesm-cop-item" style="border-color:rgba(251,191,36,0.4);">
        <strong>Emergent Summit Year ${cs.year}</strong>
        <span class="sub" style="margin-left:8px;">Top-W_b superpowers highlighted${escHtml(rndTxt)}${escHtml(callersTxt)}</span>
      </div>`;
      for (const nid of ranked) {
        const r2 = r2ById.get(nid);
        if (!r2) continue;
        const r1 = r1Map.get(nid) || r2;
        const ndcShift = `${((r1.ndc_target_frac||0)*100).toFixed(0)}%→${((r2.ndc_target_frac||0)*100).toFixed(0)}%`;
        const tcapTag = r2.tariff_cap_pledge != null ? `<span class="hesm-pill">Tar≤${(r2.tariff_cap_pledge*100).toFixed(0)}%</span>` : "";
        const alignRTag = (r2.align_with_nation_id != null && r2.align_with_nation_id >= 0)
          ? `<span class="hesm-pill ok">→#${r2.align_with_nation_id} (${((r2.policy_alignment_strength||0)*100).toFixed(0)}%)</span>`
          : `<span class="hesm-pill">Indep (${((r2.policy_alignment_strength||0)*100).toFixed(0)}%)</span>`;
        const saiTag = r2.sai_so2_tg_yr > 0.01 ? `<span class="hesm-pill warn">SAI +${r2.sai_so2_tg_yr.toFixed(1)} Tg</span>` : (r2.sai_moratorium_vote ? `<span class="hesm-pill ok">SAI Ban</span>` : "");
        html += `<div class="hesm-cop-item">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:4px;">
            <span><strong>Nation #${nid}</strong> (W=${((r2.power_w||0)*100).toFixed(1)}%, comp=${((r2.compliance||1)*100).toFixed(0)}%)</span>
            <span><span class="hesm-pill">NDC ${ndcShift}</span> ${tcapTag} ${alignRTag} ${r2.join_cbam ? '<span class="hesm-pill ok">CBAM</span>' : ''} ${saiTag}</span>
          </div>
          <div style="color:#e2e8f0; margin-top:4px; font-style:italic;">“${escHtml(r2.statement || "")}”</div>
        </div>`;
      }
    } else {
      html += `<div class="sub" style="padding:8px;">${LANG === "ja" ? "COP サミット記録待機中..." : "Waiting for COP summit..."}</div>`;
    }
    if (evs.length) {
      html += `<div class="hesm-cop-item"><strong style="color:#93c5fd;">${LANG==="ja"?"政治イベント履歴":"Governance Event Log"}</strong>` +
        evs.map(e => `<div style="color:#cbd5e1; margin-top:2px;">Yr ${e.year}: ${escHtml(JSON.stringify(e))}</div>`).join("") +
        `</div>`;
    }
    copEl.innerHTML = html;
  }
}

/* --- LIVE TIME SERIES CHART --- */
function drawTimeSeries(csv) {
  const cv = document.getElementById("tsCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const days = csv.sim_days || [];
  if (days.length < 2) {
    ctx.fillStyle = "#64748b"; ctx.font = "13px sans-serif";
    ctx.fillText(LANG === "ja" ? "日次統計 (daily_global.csv) 待機中..." : "Waiting for daily_global.csv...", 36, H/2); return;
  }
  const padL = 48, padR = 16, padT = 24, padB = 28, cw = W-padL-padR, ch = H-padT-padB;
  ctx.strokeStyle = "#263347"; ctx.strokeRect(padL, padT, cw, ch);

  const plotNorm = (arr, color, vmin, vmax) => {
    ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = padL + (i / (arr.length - 1)) * cw;
      const y = padT + ch - Math.max(0, Math.min(1, (arr[i] - vmin) / (vmax - vmin))) * ch;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plotNorm(csv.ts_k, "#f87171", 275, 295);       // Red: Ts 275..295 K
  plotNorm(csv.olr_wm2, "#fbbf24", 210, 260);    // Amber: OLR 210..260 W/m2
  plotNorm(csv.precip_mm_d, "#38bdf8", 1.0, 3.5);// Cyan: Precip 1..3.5 mm/d
  plotNorm(csv.lai, "#34d399", 0.0, 2.5);        // Green: LAI 0..2.5

  const li = days.length - 1;
  ctx.font = "11.5px monospace";
  ctx.fillStyle = "#f87171"; ctx.fillText(`Ts=${csv.ts_k[li].toFixed(2)}K [275-295]`, padL+6, 16);
  ctx.fillStyle = "#fbbf24"; ctx.fillText(`OLR=${csv.olr_wm2[li].toFixed(1)} [210-260]`, padL+185, 16);
  ctx.fillStyle = "#38bdf8"; ctx.fillText(`P=${csv.precip_mm_d[li].toFixed(2)}mm/d [1-3.5]`, padL+355, 16);
  ctx.fillStyle = "#34d399"; ctx.fillText(`LAI=${csv.lai[li].toFixed(2)} [0-2.5]`, padL+530, 16);
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(`Day ${days[0].toFixed(0)}`, padL, H - 8);
  ctx.fillText(`Day ${days[li].toFixed(0)}`, W - 82, H - 8);
}

function drawShadowCharts(sh) {
  const _plotPanel = (canvasId, seriesList) => {
    const cv = document.getElementById(canvasId);
    if (!cv) return;
    const ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const days = sh.sim_days || [];
    if (days.length < 2) {
      ctx.fillStyle = "#64748b"; ctx.font = "13px sans-serif";
      ctx.fillText(LANG === "ja" ? "シャドウ評価 (distill_shadow.csv) 待機中..." : "Waiting for distill_shadow.csv...", 36, H/2);
      return;
    }
    const padL = 48, padR = 16, padT = 30, padB = 26, cw = W - padL - padR, ch = H - padT - padB;
    ctx.strokeStyle = "#263347"; ctx.strokeRect(padL, padT, cw, ch);

    // Optional dashed CO2 overlay to highlight abrupt 4xCO2 steps
    const co2 = sh.co2_ppmv || [];
    if (co2.length === days.length) {
      const cVals = co2.filter(v => v !== null && v !== undefined);
      const cMin = Math.min(...cVals, 250), cMax = Math.max(...cVals, cMin + 50);
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(148,163,184,0.55)"; ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let i = 0; i < co2.length; i++) {
        if (co2[i] === null) continue;
        const x = padL + (i / (co2.length - 1)) * cw;
        const y = padT + ch - Math.max(0, Math.min(1, (co2[i] - cMin) / Math.max(cMax - cMin, 1))) * ch;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke(); ctx.restore();
    }

    let lx = padL + 2;
    let prevGroup = null;
    ctx.font = "11px monospace";
    for (const s of seriesList) {
      const arr = sh[s.key] || [];
      const finite = arr.filter(v => v !== null && v !== undefined && Number.isFinite(v));
      if (finite.length < 2) continue;
      const vmax = Math.max(s.minMax, Math.max(...finite) * 1.15);
      ctx.save();
      if (s.dash && s.dash.length) ctx.setLineDash(s.dash);
      ctx.strokeStyle = s.color; ctx.lineWidth = 1.8; ctx.beginPath();
      let started = false;
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (v === null || v === undefined || !Number.isFinite(v)) continue;
        const x = padL + (i / (arr.length - 1)) * cw;
        const y = padT + ch - Math.max(0, Math.min(1, v / vmax)) * ch;
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
      if (prevGroup !== null && s.group !== prevGroup) {
        ctx.fillStyle = "#64748b";
        ctx.fillText("|", lx, 18);
        lx += 11;
      }
      prevGroup = s.group || null;
      ctx.save();
      if (s.dash && s.dash.length) ctx.setLineDash([4, 2]);
      ctx.strokeStyle = s.color; ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.moveTo(lx, 14); ctx.lineTo(lx + 12, 14); ctx.stroke();
      ctx.restore();
      lx += 16;
      const lv = finite[finite.length - 1];
      ctx.fillStyle = s.color;
      const txt = `${s.lbl}=${lv.toFixed(s.dp)}${s.unit}`;
      ctx.fillText(txt, lx, 18);
      lx += ctx.measureText(txt).width + 10;
    }
    const li = days.length - 1;
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`Day ${days[0].toFixed(1)}`, padL, H - 8);
    const co2Last = (co2[li] !== null && co2[li] !== undefined) ? ` | CO2=${co2[li].toFixed(0)}ppm` : "";
    ctx.fillText(`Day ${days[li].toFixed(1)}${co2Last}`, W - 190, H - 8);
  };

  _plotPanel("shadowAtmCanvas", [
    { key: "atm_rmse_thm_k", lbl: "dTh", unit: "K", color: "#f87171", dp: 3, minMax: 0.5, dash: [], group: "crm" },
    { key: "atm_rmse_prec_mmd", lbl: "dP", unit: "mm/d", color: "#38bdf8", dp: 2, minMax: 5.0, dash: [], group: "crm" },
    { key: "atm_unc_mean", lbl: "unc", unit: "", color: "#c084fc", dp: 3, minMax: 0.2, dash: [], group: "crm" },
    { key: "rad_rmse_olr_wm2", lbl: "dOLR", unit: "W/m2", color: "#fbbf24", dp: 2, minMax: 5.0, dash: [6, 3], group: "rad" },
    { key: "rad_rmse_qrad_kd", lbl: "dQrad", unit: "K/d", color: "#fb923c", dp: 2, minMax: 1.0, dash: [6, 3], group: "rad" },
  ]);
  _plotPanel("shadowLandCanvas", [
    { key: "sfc_rmse_thm0_k", lbl: "dTh0", unit: "K", color: "#fb7185", dp: 3, minMax: 0.5, dash: [], group: "crm" },
    { key: "sfc_rmse_prec_mmd", lbl: "dP_land", unit: "mm/d", color: "#60a5fa", dp: 2, minMax: 5.0, dash: [], group: "crm" },
    { key: "sfc_rad_rmse_lwd_wm2", lbl: "dLWdn", unit: "W/m2", color: "#f59e0b", dp: 2, minMax: 5.0, dash: [6, 3], group: "rad" },
    { key: "sfc_rad_rmse_swdn_wm2", lbl: "dSWdn", unit: "W/m2", color: "#34d399", dp: 1, minMax: 15.0, dash: [6, 3], group: "rad" },
  ]);
}

let _pollBusy = false;
setInterval(async () => {
  const eduOn = (typeof EDU !== "undefined" && EDU.active);
  const auto = eduOn || document.getElementById("auto-poll")?.checked;
  const active = eduOn || document.getElementById("tab-monitor")?.classList.contains("active");
  if (auto && active && !_pollBusy) {
    _pollBusy = true;
    try { await fetchMonitorOnce(); } finally { _pollBusy = false; }
  }
}, 60);

/* --- HEADER OTHELLO VORONOI 'A' ICON ANIMATION --- */
let OTHELLO_CELLS = null;
let othelloTargetInverted = false;
let othelloFlipStartMs = -1;
let othelloNextAutoMs = performance.now() + 3400;
let othelloDirty = true;

function triggerOthelloFlip() {
  if (!OTHELLO_CELLS) return;
  const now = performance.now();
  othelloTargetInverted = !othelloTargetInverted;
  othelloFlipStartMs = now;
  othelloNextAutoMs = now + (othelloTargetInverted ? 4200 : 5400);
  othelloDirty = true;
}

function drawOthelloIconFrame(nowMs) {
  const cv = document.getElementById("aoba-header-icon");
  if (!cv) return;

  if (OTHELLO_CELLS && othelloFlipStartMs < 0 && nowMs >= othelloNextAutoMs) {
    othelloTargetInverted = !othelloTargetInverted;
    othelloFlipStartMs = nowMs;
    othelloNextAutoMs = nowMs + (othelloTargetInverted ? 4200 : 5400);
    othelloDirty = true;
  }

  const waveDur = 1550;
  const tileFlipDur = 420;
  const totalDur = waveDur + tileFlipDur;
  const isFlipping = othelloFlipStartMs >= 0 && (nowMs - othelloFlipStartMs) <= totalDur;
  if (othelloFlipStartMs >= 0 && !isFlipping) {
    othelloFlipStartMs = -1;
    othelloDirty = true;
  }
  if (!othelloDirty && !isFlipping) return;
  othelloDirty = isFlipping;

  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const S = W / 512.0;
  ctx.clearRect(0, 0, W, H);

  // Rounded dark icon badge (portable across all Safari / Chrome / Firefox versions)
  const pad = 16 * S, bw = 480 * S, r = 112 * S;
  ctx.beginPath();
  ctx.moveTo(pad + r, pad);
  ctx.arcTo(pad + bw, pad, pad + bw, pad + bw, r);
  ctx.arcTo(pad + bw, pad + bw, pad, pad + bw, r);
  ctx.arcTo(pad, pad + bw, pad, pad, r);
  ctx.arcTo(pad, pad, pad + bw, pad, r);
  ctx.closePath();
  const sqBg = ctx.createRadialGradient(184 * S, 150 * S, 10 * S, 256 * S, 256 * S, 374 * S);
  sqBg.addColorStop(0, "#132238");
  sqBg.addColorStop(1, "#070e1a");
  ctx.fillStyle = sqBg;
  ctx.fill();
  ctx.lineWidth = 2.2 * S;
  ctx.strokeStyle = "#1e324d";
  ctx.stroke();

  if (!OTHELLO_CELLS) {
    // Crisp fallback before JSON arrives
    ctx.beginPath();
    ctx.arc(256 * S, 256 * S, 196 * S, 0, Math.PI * 2);
    ctx.fillStyle = "#164176";
    ctx.fill();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.6 * S;
    ctx.stroke();
    return;
  }

  ctx.save();
  ctx.beginPath();
  ctx.arc(256 * S, 256 * S, 196 * S, 0, Math.PI * 2);
  ctx.clip();
  ctx.fillStyle = "#070e1a";
  ctx.fillRect(0, 0, W, H);

  const bluePal = ["#387cb8", "#1e528e", "#102d55"];
  const greenPal = ["#5ce0a8", "#22a878", "#0f6b56"];
  const barePal = ["#e2be88", "#c08d54", "#7a5430"];
  const flipAxis = -0.5585; // -32 deg diagonal Othello flip axis

  for (let i = 0; i < OTHELLO_CELLS.length; i++) {
    const cell = OTHELLO_CELLS[i]; // [cx, cy, isA, shade, wave, pts, colMain?, colBare?]
    const cx = cell[0] * S, cy = cell[1] * S;
    const isA = cell[2] === 1;
    const shade = cell[3];
    const wave = cell[4];
    const pts = cell[5];
    const colMain = cell[6] || (isA ? greenPal[shade] : bluePal[shade]);
    const colBare = cell[7] || (isA ? barePal[shade] : colMain);

    let showBare = false;
    let flipScale = 1.0;
    let rimEdge = false;

    if (isA) {
      showBare = othelloTargetInverted;
      if (isFlipping) {
        const elapsed = nowMs - othelloFlipStartMs;
        const delay = (othelloTargetInverted ? wave : (1.0 - wave)) * waveDur;
        const u = (elapsed - delay) / tileFlipDur;
        if (u <= 0) {
          showBare = !othelloTargetInverted;
        } else if (u >= 1) {
          showBare = othelloTargetInverted;
        } else {
          const th = Math.PI * (0.5 - 0.5 * Math.cos(Math.PI * u));
          const sc = Math.cos(th);
          showBare = sc < 0 ? othelloTargetInverted : !othelloTargetInverted;
          flipScale = Math.max(0.08, Math.abs(sc));
          rimEdge = Math.abs(sc) < 0.18;
        }
      }
    }

    ctx.fillStyle = rimEdge ? "#cbd5e1" : (isA ? (showBare ? colBare : colMain) : colMain);

    ctx.save();
    if (flipScale < 0.999) {
      ctx.translate(cx, cy);
      ctx.rotate(flipAxis);
      ctx.scale(flipScale, 1.0);
      ctx.rotate(-flipAxis);
      ctx.translate(-cx, -cy);
    }
    ctx.beginPath();
    ctx.moveTo(pts[0] * S, pts[1] * S);
    for (let k = 2; k < pts.length; k += 2) {
      ctx.lineTo(pts[k] * S, pts[k + 1] * S);
    }
    ctx.closePath();
    ctx.fill();
    ctx.lineWidth = 4.2 * S;
    ctx.strokeStyle = "#070e1a";
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();

  const rimGrad = ctx.createLinearGradient(76 * S, 51 * S, 436 * S, 461 * S);
  rimGrad.addColorStop(0, "rgba(147, 229, 255, 0.95)");
  rimGrad.addColorStop(0.5, "rgba(56, 189, 248, 0.40)");
  rimGrad.addColorStop(1, "rgba(15, 41, 74, 0.15)");
  ctx.beginPath();
  ctx.arc(256 * S, 256 * S, 196 * S, 0, Math.PI * 2);
  ctx.strokeStyle = rimGrad;
  ctx.lineWidth = 2.6 * S;
  ctx.stroke();
}

async function initOthelloIcon() {
  try {
    const res = await fetch("/assets/aoba_icon.json");
    const data = await res.json();
    if (data.ok && Array.isArray(data.cells)) {
      OTHELLO_CELLS = data.cells;
      othelloDirty = true;
    }
  } catch (e) { /* keep static fallback */ }
}

function animateHeaderIcon(now) {
  drawOthelloIconFrame(now);
  requestAnimationFrame(animateHeaderIcon);
}

if (LANG !== "ja") applyStaticDomLanguage();
fetchInitial();
initOthelloIcon();
bindGlobeInteractions();
requestAnimationFrame(animateGlobes);
requestAnimationFrame(animateHeaderIcon);
</script>
</body>
</html>
"""


_SCVT_PREVIEW_MEM: dict[int, dict[str, Any]] = {}
_SCVT_NPZ_CACHE_PATH = get_cache_dir() / "scvt_preview_meshes.npz"
_SCVT_NPZ_LEGACY_PATH = _REPO_ROOT / "config" / "scvt_preview_meshes.npz"
_SCVT_NPZ_PATH = _SCVT_NPZ_CACHE_PATH if _SCVT_NPZ_CACHE_PATH.exists() else _SCVT_NPZ_LEGACY_PATH
_OTHELLO_ICON_MEM: dict[str, Any] | None = None


def get_othello_icon_payload() -> dict[str, Any]:
    """Return compact SCVT G2 Voronoi 'A' icon cells for live green/bare Othello header animation."""
    global _OTHELLO_ICON_MEM
    if _OTHELLO_ICON_MEM is not None:
        return _OTHELLO_ICON_MEM
    if str(_REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    from build_aoba_icon import build_voronoi_a_geometry  # type: ignore

    cells = build_voronoi_a_geometry(glevel=2)
    compact = [
        [c["cx"], c["cy"], 1 if c["is_a"] else 0, c["shade"], c["wave"],
         [coord for pt in c["pts"] for coord in pt], c["col_main"], c["col_bare"]]
        for c in cells
    ]
    _OTHELLO_ICON_MEM = {"ok": True, "cells": compact}
    return _OTHELLO_ICON_MEM


def get_scvt_preview_payload(glevel: int) -> dict[str, Any]:
    """Return real precomputed SCVT Voronoi polygon mesh for `glevel` (`0..6`), with dynamic fallback."""
    g = max(0, min(6, int(glevel)))
    if g in _SCVT_PREVIEW_MEM:
        return _SCVT_PREVIEW_MEM[g]

    if _SCVT_NPZ_PATH.exists():
        with np.load(_SCVT_NPZ_PATH) as zf:
            if f"g{g}_xyz_cell" in zf:
                raw = {
                    "xyz_cell": zf[f"g{g}_xyz_cell"],
                    "xyz_vert": zf[f"g{g}_xyz_vert"],
                    "verts_on_cell": zf[f"g{g}_verts_on_cell"],
                    "n_verts_on_cell": zf[f"g{g}_n_verts_on_cell"],
                    "verts_on_edge": zf[f"g{g}_verts_on_edge"],
                    "surf_type": zf[f"g{g}_surf_type"],
                }
            else:
                raw = None
    else:
        raw = None

    if raw is None:
        if str(_REPO_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT / "scripts"))
        from build_scvt_preview_cache import (  # type: ignore
            _extract_voronoi_preview_level,
            load_earth2014_mask_tree,
        )

        if not hasattr(get_scvt_preview_payload, "_earth_mask"):
            get_scvt_preview_payload._earth_mask = load_earth2014_mask_tree(stride=3)  # type: ignore[attr-defined]
        e_tree, e_ocn, e_ice = get_scvt_preview_payload._earth_mask  # type: ignore[attr-defined]
        d = _extract_voronoi_preview_level(
            g, earth_tree=e_tree, earth_is_ocn=e_ocn, earth_is_ice=e_ice
        )
        raw = {
            "xyz_cell": d[f"g{g}_xyz_cell"],
            "xyz_vert": d[f"g{g}_xyz_vert"],
            "verts_on_cell": d[f"g{g}_verts_on_cell"],
            "n_verts_on_cell": d[f"g{g}_n_verts_on_cell"],
            "verts_on_edge": d[f"g{g}_verts_on_edge"],
            "surf_type": d[f"g{g}_surf_type"],
        }

    payload = {
        "ok": True,
        "glevel": g,
        "n_cells": int(raw["xyz_cell"].shape[0]),
        "n_verts": int(raw["xyz_vert"].shape[0]),
        "n_edges": int(raw["verts_on_edge"].shape[0]),
        "xyz_cell_b64": base64.b64encode(np.ascontiguousarray(raw["xyz_cell"], dtype=np.int16).tobytes()).decode("ascii"),
        "xyz_vert_b64": base64.b64encode(np.ascontiguousarray(raw["xyz_vert"], dtype=np.int16).tobytes()).decode("ascii"),
        "verts_on_cell_b64": base64.b64encode(np.ascontiguousarray(raw["verts_on_cell"], dtype=np.int32).tobytes()).decode("ascii"),
        "n_verts_on_cell_b64": base64.b64encode(np.ascontiguousarray(raw["n_verts_on_cell"], dtype=np.uint8).tobytes()).decode("ascii"),
        "verts_on_edge_b64": base64.b64encode(np.ascontiguousarray(raw["verts_on_edge"], dtype=np.int32).tobytes()).decode("ascii"),
        "surf_type_b64": base64.b64encode(np.ascontiguousarray(raw["surf_type"], dtype=np.uint8).tobytes()).decode("ascii"),
    }
    _SCVT_PREVIEW_MEM[g] = payload
    return payload


_DOC_FILES: dict[str, Path] = {
    "formulation_ja": _REPO_ROOT / "docs" / "formulation_ja.md",
    "formulation_en": _REPO_ROOT / "docs" / "formulation.md",
    "formulation_hesm_ja": _REPO_ROOT / "docs" / "formulation_hesm_ja.md",
    "formulation_hesm_en": _REPO_ROOT / "docs" / "formulation_hesm.md",
    "configurations_ja": _REPO_ROOT / "docs" / "configurations_ja.md",
    "configurations_en": _REPO_ROOT / "docs" / "configurations.md",
    "architecture_ja": _REPO_ROOT / "docs" / "architecture_ja.md",
    "architecture_en": _REPO_ROOT / "docs" / "architecture.md",
    "readme_ja": _REPO_ROOT / "README_ja.md",
    "readme_en": _REPO_ROOT / "README.md",
}

_PRESET_FILES: dict[str, tuple[str, Path]] = {
    "default_ag6": (
        "標準設定 (AG6z64 + OG7z64 + 90km Full-ESM piControl)",
        _REPO_ROOT / "config" / "aoba_default.toml",
    ),
    "spinup_ag4": (
        "軽量スピンアップ (AG4z64 + OG7z64 + 90km Full-ESM piControl)",
        _REPO_ROOT / "config" / "presets" / "earth_g4z64_g7z64_all_esm_spinup.toml",
    ),
    "paleo_g4z64_g7z64_all_esm_green_sahara_6ka_spinup": (
        "完新世中期 6ka 緑のサハラ ALL-ESM スピンアップ (AG4z64 + OG7z64)",
        _REPO_ROOT / "config" / "presets" / "paleo_g4z64_g7z64_all_esm_green_sahara_6ka_spinup.toml",
    ),
    "paleo_g6z64_g7z64_all_esm_green_sahara_6ka": (
        "完新世中期 6ka 緑のサハラ ALL-ESM 標準 (AG6z64 + OG7z64)",
        _REPO_ROOT / "config" / "presets" / "paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml",
    ),
    "pangaea_g4z64_g7z64_all_esm_spinup": (
        "250Ma パンゲア ALL-ESM スピンアップ (AG4z64 + OG7z64)",
        _REPO_ROOT / "config" / "presets" / "pangaea_g4z64_g7z64_all_esm_spinup.toml",
    ),
    "pangaea_g6z64_g7z64_all_esm": (
        "250Ma パンゲア ALL-ESM 標準 (AG6z64 + OG7z64)",
        _REPO_ROOT / "config" / "presets" / "pangaea_g6z64_g7z64_all_esm.toml",
    ),
    "cmip7_deck_1pctco2": (
        "CMIP7 DECK 1pctCO2 (1%/yr CO₂ increase)",
        _REPO_ROOT / "config" / "presets" / "cmip7_deck_1pctco2.toml",
    ),
    "cmip7_deck_abrupt4xco2": (
        "CMIP7 DECK abrupt-4xCO2",
        _REPO_ROOT / "config" / "presets" / "cmip7_deck_abrupt4xco2.toml",
    ),
    "cmip7_deck_amip": (
        "CMIP7 DECK AMIP (prescribed_sst)",
        _REPO_ROOT / "config" / "presets" / "cmip7_deck_amip.toml",
    ),
    "cmip7_historical": (
        "CMIP7 Historical (1850-2023)",
        _REPO_ROOT / "config" / "presets" / "cmip7_historical.toml",
    ),
}


class ConfigGUIHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the full AOBA Config + Run + Monitor + 3-Globe Preview UI."""

    server_version = "AOBAStudio/2.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            raw = _HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/state":
            defaults = default_config_dict()
            cur = self.server.current_config  # type: ignore[attr-defined]
            self._send_json({
                "defaults": defaults,
                "config": cur,
                "section_meta": SECTION_META,
                "param_docs": PARAM_DOCS,
                "toml_path": str(self.server.toml_path),  # type: ignore[attr-defined]
                "param_count": sum(len(v) for v in defaults.values()),
                "hardware": detect_hardware_profile().to_dict(),
                "default_education_mode": bool(getattr(self.server, "default_education_mode", False)),
                "default_lang": str(getattr(self.server, "default_lang", "auto")),
            })
            return

        if parsed.path == "/api/edu/glossary":
            gp = _SRC_DIR / "aoba" / "assets" / "edu_glossary.json"
            entries = []
            if gp.is_file():
                try:
                    entries = json.loads(gp.read_text(encoding="utf-8"))
                except Exception:
                    entries = []
            self._send_json({"ok": True, "entries": entries})
            return

        if parsed.path == "/api/edu/status":
            qs = parse_qs(parsed.query)
            src_req = qs.get("source", ["auto"])[0]
            cdir_req = qs.get("custom_dir", [""])[0]
            rm: RunManager = self.server.run_manager  # type: ignore[attr-defined]
            hist = _find_edu_historical_bundle(src_req, cdir_req)
            pi = _find_edu_picontrol_bundle()
            self._send_json({
                "ok": True,
                "default_education_mode": bool(getattr(self.server, "default_education_mode", False)),
                "present_year": _edu_present_year(),
                "picontrol": pi,
                "historical": hist,
                "volcanoes": _load_edu_volcano_markers(0.5),
                "ssp_guides": _EDU_SSP_GUIDES,
                "decadal_years": _EDU_DECADAL_YEARS,
                "managed_run": rm.get_managed_status(),
                "last_watch_dir": rm.last_watch_dir,
            })
            return

        if parsed.path == "/api/edu/timeseries":
            qs = parse_qs(parsed.query)
            try:
                lat_q = float(qs.get("lat", ["35.68"])[0])
                lon_q = float(qs.get("lon", ["139.77"])[0])
            except ValueError:
                lat_q, lon_q = 35.68, 139.77
            future_dir_str = qs.get("future_dir", [""])[0]
            src_req = qs.get("source", ["auto"])[0]
            cdir_req = qs.get("custom_dir", [""])[0]
            rm: RunManager = self.server.run_manager  # type: ignore[attr-defined]
            managed = rm.get_managed_status()
            if managed.get("running") and managed.get("out_dir"):
                future_dir_str = managed["out_dir"]
            elif not future_dir_str:
                for pr in _discover_active_processes():
                    if pr.get("out_dir"):
                        future_dir_str = str(pr["out_dir"])
                        break
                if not future_dir_str:
                    future_dir_str = rm.proc_out_dir or rm.last_watch_dir
            hist = _find_edu_historical_bundle(src_req, cdir_req)
            pi = _find_edu_picontrol_bundle()
            if not future_dir_str and pi["has_history_data"]:
                pi_live = Path(pi["dir"]) / "live_preview.npz"
                hi_live = Path(hist["dir"]) / "live_preview.npz"
                pi_m = pi_live.stat().st_mtime if pi_live.is_file() else 0.0
                hi_m = hi_live.stat().st_mtime if hi_live.is_file() else 0.0
                if pi_m > hi_m:
                    future_dir_str = pi["dir"]
            empty_ts = {
                "years": [], "global_t2_c": [], "global_precip": [], "co2_ppmv": [],
                "point_years": [], "point_t2_c": [], "point_precip": [], "live_global": None, "live_point": None,
            }
            active_is_pi = False
            if future_dir_str and pi["dir"]:
                try:
                    active_is_pi = Path(future_dir_str).expanduser().resolve() == Path(pi["dir"]).expanduser().resolve()
                except OSError:
                    active_is_pi = "picontrol" in future_dir_str.lower()
            elif future_dir_str:
                active_is_pi = "picontrol" in future_dir_str.lower()
            active_co2_fb = _read_run_co2_fallback(Path(future_dir_str).expanduser()) if future_dir_str else None
            if active_is_pi:
                hist_ts = empty_ts
                fut_ts = _extract_edu_dir_timeseries(Path(future_dir_str).expanduser(), lat_q, lon_q, default_start_year=850.0)
            else:
                hist_ts = _extract_edu_dir_timeseries(Path(hist["dir"]), lat_q, lon_q, default_start_year=1850.0) if hist["has_history_data"] else empty_ts
                same_as_hist = False
                if future_dir_str and hist["dir"]:
                    try:
                        same_as_hist = Path(future_dir_str).expanduser().resolve() == Path(hist["dir"]).expanduser().resolve()
                    except OSError:
                        same_as_hist = False
                fut_ts = _extract_edu_dir_timeseries(Path(future_dir_str).expanduser(), lat_q, lon_q, default_start_year=float(_edu_present_year())) if (future_dir_str and not same_as_hist) else empty_ts
            self._send_json({
                "ok": True,
                "lat": lat_q,
                "lon": lon_q,
                "historical": hist_ts,
                "future": fut_ts,
                "future_dir": future_dir_str,
                "active_co2_fallback": active_co2_fb,
            })
            return

        if parsed.path == "/api/runs/discover":
            rm: RunManager = self.server.run_manager  # type: ignore[attr-defined]
            self._send_json({
                "ok": True,
                "discovered_dirs": _discover_output_dirs(rm.last_watch_dir),
                "active_processes": _discover_active_processes(),
                "managed_run": rm.get_managed_status(),
            })
            return

        if parsed.path == "/api/runs/restarts":
            qs = parse_qs(parsed.query)
            target_dir = qs.get("dir", [""])[0]
            self._send_json({
                "ok": True,
                "dir": target_dir,
                "checkpoints": _scan_restart_checkpoints(target_dir),
            })
            return

        if parsed.path == "/api/monitor/snapshot":
            qs = parse_qs(parsed.query)
            out_dir = qs.get("out_dir", [""])[0]
            source = qs.get("source", ["auto"])[0]
            esm_field = qs.get("esm_field", ["lai"])[0]
            try:
                frame = int(qs.get("frame", ["-1"])[0])
            except ValueError:
                frame = -1
            try:
                if_mtime = float(qs.get("if_mtime", ["0"])[0])
            except ValueError:
                if_mtime = 0.0
            rm = self.server.run_manager  # type: ignore[attr-defined]
            self._send_json(rm.build_monitor_payload(
                out_dir, source=source, frame_req=frame, esm_field=esm_field, last_mtime=if_mtime
            ))
            return

        if parsed.path == "/api/distill_shadow":
            qs = parse_qs(parsed.query)
            out_dir = qs.get("out_dir", [""])[0]
            rm = self.server.run_manager  # type: ignore[attr-defined]
            target = out_dir or rm.last_watch_dir
            out_p = Path(target).expanduser() if target else None
            self._send_json({"ok": True, "shadow": _read_shadow_csv_series(out_p) if (out_p and out_p.exists()) else {}})
            return

        if parsed.path == "/api/tuning_history":
            qs = parse_qs(parsed.query)
            out_dir = qs.get("out_dir", [""])[0]
            rm = self.server.run_manager  # type: ignore[attr-defined]
            target = out_dir or rm.last_watch_dir
            out_p = Path(target).expanduser() if target else None
            entries: list[dict[str, Any]] = []
            if out_p and (out_p / "tuning_history.jsonl").exists():
                try:
                    for line in (out_p / "tuning_history.jsonl").read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line:
                            entries.append(json.loads(line))
                except (OSError, json.JSONDecodeError):
                    pass
            self._send_json({"ok": True, "entries": entries})
            return

        if parsed.path == "/api/co2_catalog":
            self._send_json(get_co2_catalog_summary(prefer_cache=True))
            return

        if parsed.path == "/api/ozone_status":
            self._send_json(get_ozone_status_summary())
            return

        if parsed.path == "/api/hesm/status":
            try:
                from aoba.llm_governance import DEFAULT_GEMMA_REPO_ID, ensure_local_gemma_model

                p = ensure_local_gemma_model("", auto_download=False)
                self._send_json({
                    "ok": True,
                    "default_repo": DEFAULT_GEMMA_REPO_ID,
                    "is_cached": bool(p is not None),
                    "cached_path": str(p) if p is not None else "",
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if parsed.path == "/api/scvt_mesh":
            qs = parse_qs(parsed.query)
            try:
                g = int(qs.get("glevel", ["3"])[0])
            except ValueError:
                g = 3
            self._send_json(get_scvt_preview_payload(g))
            return

        if parsed.path == "/api/hardware/tune":
            qs = parse_qs(parsed.query)
            glevel = int(qs.get("glevel", ["3"])[0])
            nz = int(qs.get("nz", ["32"])[0])
            crm_nx = int(qs.get("crm_nx", ["8"])[0])
            crm_ny = int(qs.get("crm_ny", ["1"])[0])
            ocean_glevel = int(qs.get("ocean_glevel", ["0"])[0])
            ocean_nz = int(qs.get("ocean_nz", ["0"])[0])
            ocean_mode = str(qs.get("ocean_mode", ["ekman_sw"])[0])
            crm_sfc_tiles = int(qs.get("crm_sfc_tiles", ["8"])[0])
            hw = detect_hardware_profile()
            chunks = compute_optimal_chunks(
                glevel, nz, crm_nx, crm_ny, hw=hw,
                ocean_glevel=ocean_glevel, ocean_nz=ocean_nz,
                ocean_mode=ocean_mode, crm_sfc_tiles=crm_sfc_tiles,
            )
            self._send_json({"ok": True, "hardware": hw.to_dict(), "chunks": chunks})
            return

        if parsed.path == "/assets/aoba_icon.png":
            icon_p = _REPO_ROOT / "docs" / "assets" / "aoba_icon.png"
            if not icon_p.exists():
                self._send_json({"error": "Icon not found"}, status=HTTPStatus.NOT_FOUND)
                return
            raw = icon_p.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/assets/aoba_icon.svg":
            svg_p = _REPO_ROOT / "docs" / "assets" / "aoba_icon.svg"
            if not svg_p.exists():
                self._send_json({"error": "SVG icon not found"}, status=HTTPStatus.NOT_FOUND)
                return
            raw = svg_p.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path.startswith("/docs/assets/"):
            fname = Path(parsed.path).name
            asset_p = (_REPO_ROOT / "docs" / "assets" / fname).resolve()
            assets_root = (_REPO_ROOT / "docs" / "assets").resolve()
            if not str(asset_p).startswith(str(assets_root)) or not asset_p.is_file():
                self._send_json({"error": "Asset not found"}, status=HTTPStatus.NOT_FOUND)
                return
            ext = asset_p.suffix.lower()
            ctype = "image/svg+xml; charset=utf-8" if ext == ".svg" else ("image/png" if ext == ".png" else "application/octet-stream")
            raw = asset_p.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/assets/aoba_icon.json":
            self._send_json(get_othello_icon_payload())
            return

        if parsed.path == "/api/catalog":
            modes_out = [
                {
                    "key": k,
                    "display": m["display"],
                    "label_ja": m["label_ja"],
                    "label_en": m["label_en"],
                    "desc_ja": m["desc_ja"],
                    "desc_en": m["desc_en"],
                }
                for k, m in MODE_CATALOG.items()
            ]
            exps_out = [
                {
                    "key": k,
                    "kind": e["kind"],
                    "compatible_modes": list(e["compatible_modes"]),
                    "label_ja": e["label_ja"],
                    "label_en": e["label_en"],
                }
                for k, e in EXPERIMENT_CATALOG.items()
            ]
            self._send_json({"ok": True, "modes": modes_out, "experiments": exps_out})
            return

        if parsed.path == "/api/compose":
            qs = parse_qs(parsed.query)
            mode_req = qs.get("mode", ["aoba_esm"])[0]
            exp_req = qs.get("exp", [""])[0] or None
            if exp_req is not None:
                ok_c, reason_c = is_mode_experiment_compatible(mode_req, exp_req)
                if not ok_c:
                    self._send_json({"ok": False, "error": reason_c}, status=HTTPStatus.BAD_REQUEST)
                    return
            try:
                raw_cfg = compose_mode_and_experiment(mode_req, exp_key=exp_req)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            cfg = sanitize_config_dict(raw_cfg)
            self.server.current_config = cfg  # type: ignore[attr-defined]
            self._send_json({"ok": True, "mode": mode_req, "exp": exp_req or "", "config": cfg})
            return

        if parsed.path == "/api/preset/load":
            qs = parse_qs(parsed.query)
            key = qs.get("name", ["default_ag6"])[0]
            if key == "flagship_ag6":
                key = "default_ag6"
            entry = _PRESET_FILES.get(key)
            if entry is None or not entry[1].exists():
                self._send_json({"ok": False, "error": f"Unknown or missing preset: {key}"}, status=HTTPStatus.NOT_FOUND)
                return
            label, preset_p = entry
            raw_cfg = load_aoba_toml(preset_p)
            cfg = sanitize_config_dict(raw_cfg)
            self.server.current_config = cfg  # type: ignore[attr-defined]
            self._send_json({
                "ok": True,
                "name": key,
                "label": label,
                "path": str(preset_p.relative_to(_REPO_ROOT)),
                "config": cfg,
            })
            return

        if parsed.path == "/api/docs":
            qs = parse_qs(parsed.query)
            key = qs.get("name", ["formulation_ja"])[0]
            doc_p = _DOC_FILES.get(key)
            if doc_p is None or not doc_p.exists():
                self._send_json({"ok": False, "error": f"Unknown or missing document: {key}"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({
                "ok": True,
                "key": key,
                "filename": str(doc_p.relative_to(_REPO_ROOT)),
                "markdown": doc_p.read_text(encoding="utf-8"),
            })
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
        except json.JSONDecodeError as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/toml":
            cfg = sanitize_config_dict(payload.get("config", {}))
            self._send_json({
                "ok": True,
                "toml_text": dump_aoba_toml(cfg),
                "modified_count": count_modified_keys(cfg),
            })
            return

        if parsed.path == "/api/save":
            cfg = sanitize_config_dict(payload.get("config", {}))
            save_path = Path(str(payload.get("save_path", self.server.toml_path))).expanduser()  # type: ignore[attr-defined]
            if not save_path.is_absolute():
                save_path = _REPO_ROOT / save_path
            if save_path.resolve() == default_toml_path().resolve():
                save_path = local_user_toml_path()
            saved = save_aoba_toml(cfg, save_path)
            self.server.current_config = cfg  # type: ignore[attr-defined]
            self.server.toml_path = saved  # type: ignore[attr-defined]
            self._send_json({
                "ok": True,
                "path": str(saved),
                "toml_text": dump_aoba_toml(cfg),
                "modified_count": count_modified_keys(cfg),
            })
            return

        if parsed.path == "/api/load":
            load_path = Path(str(payload.get("load_path", ""))).expanduser()
            if not load_path.is_absolute():
                load_path = _REPO_ROOT / load_path
            if not load_path.exists():
                self._send_json({"ok": False, "error": f"File not found: {load_path}"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                cfg = load_aoba_toml(load_path)
            except (OSError, tomllib.TOMLDecodeError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.server.current_config = cfg  # type: ignore[attr-defined]
            self.server.toml_path = load_path  # type: ignore[attr-defined]
            self._send_json({"ok": True, "path": str(load_path), "config": cfg, "toml_text": dump_aoba_toml(cfg)})
            return

        if parsed.path == "/api/reset":
            cfg = default_config_dict()
            self.server.current_config = cfg  # type: ignore[attr-defined]
            self._send_json({"ok": True, "config": cfg, "toml_text": dump_aoba_toml(cfg)})
            return

        if parsed.path == "/api/co2_fetch":
            try:
                inc_rcmip = bool(payload.get("include_rcmip", False))
                inc_paleo = bool(payload.get("include_paleo", False))
                st = fetch_latest_co2_sources(include_rcmip=inc_rcmip, include_paleo=inc_paleo, write_bundled=False)
                self._send_json({"ok": True, "status": st, "catalog": get_co2_catalog_summary(prefer_cache=True)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/ozone_fetch":
            try:
                era = str(payload.get("mip_era", "CMIP6"))
                res = fetch_input4mips_ozone_climatology(mip_era=era)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if parsed.path == "/api/run/start":
            rm: RunManager = self.server.run_manager  # type: ignore[attr-defined]
            cfg = sanitize_config_dict(payload.get("config", self.server.current_config))  # type: ignore[attr-defined]
            self.server.current_config = cfg  # type: ignore[attr-defined]
            device = str(payload.get("device", "auto"))
            no_resume = bool(payload.get("no_resume", False))
            restart_opts = payload.get("restart_opts") if isinstance(payload.get("restart_opts"), dict) else None
            res = rm.start_run(cfg, device=device, no_resume=no_resume, restart_opts=restart_opts)
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT)
            return

        if parsed.path == "/api/run/stop":
            rm = self.server.run_manager  # type: ignore[attr-defined]
            res = rm.stop_managed_run()
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/edu/launch":
            rm = self.server.run_manager  # type: ignore[attr-defined]
            kind = str(payload.get("kind", "future")).strip().lower()
            device = str(payload.get("device", "auto"))
            points = payload.get("points") or []
            use_hist = bool(payload.get("start_from_historical", True))
            src_req = str(payload.get("source", "auto"))
            cdir_req = str(payload.get("custom_dir", ""))
            admin_start_mode = str(payload.get("admin_start_mode", "resume")).strip().lower()
            is_fresh = admin_start_mode == "fresh"
            hist = _find_edu_historical_bundle(src_req, cdir_req)
            pi = _find_edu_picontrol_bundle()
            if kind == "historical":
                hist_dir = get_output_dir("education_historical_g4")
                hist_dir.mkdir(parents=True, exist_ok=True)
                hist_cfg = _build_education_config("historical", out_dir=str(hist_dir))
                pi_done = bool(
                    pi["ready"]
                    and pi["restart_path"]
                    and (pi.get("source") == "bundled" or int(pi.get("years_completed", 0)) >= 1000)
                )
                if (not is_fresh) and pi_done:
                    rst_pi = {
                        "mode": "from_run",
                        "init_from_restart": pi["restart_path"],
                        "scope": "full",
                        "reset_clock": True,
                        "dir_policy": "current",
                    }
                    res = rm.start_run(hist_cfg, device=device, no_resume=False, restart_opts=rst_pi)
                else:
                    pi_dir = get_output_dir("education_picontrol_g4")
                    pi_dir.mkdir(parents=True, exist_ok=True)
                    pi_cfg = _build_education_config("picontrol", out_dir=str(pi_dir))
                    pi_toml = pi_dir / "run_config.toml"
                    hist_toml = hist_dir / "run_config.toml"
                    save_aoba_toml(pi_cfg, pi_toml)
                    save_aoba_toml(hist_cfg, hist_toml)
                    dev_flags = ["--device", device] if (device and device != "auto") else []
                    fresh_flags = ["--no-resume"] if is_fresh else []
                    runner_py = str(_REPO_ROOT / "scripts" / "run_aoba.py")
                    chain_code = (
                        "import subprocess, sys; from pathlib import Path; "
                        f"r1 = subprocess.run([sys.executable, '-u', {runner_py!r}, '--config', {str(pi_toml)!r}] + {fresh_flags!r} + {dev_flags!r}); "
                        "sys.exit(r1.returncode) if r1.returncode != 0 else None; "
                        f"pts = sorted(Path({str(pi_dir)!r}).glob('year_*/restart.pt')); "
                        "init_args = ['--init-from-restart', str(pts[-1]), '--reset-clock'] if pts else []; "
                        f"r2 = subprocess.run([sys.executable, '-u', {runner_py!r}, '--config', {str(hist_toml)!r}] + init_args + {fresh_flags!r} + {dev_flags!r}); "
                        "sys.exit(r2.returncode)"
                    )
                    with rm._lock:
                        if rm.proc is not None and rm.proc.poll() is None:
                            res = {"ok": False, "error": f"GUI から起動したジョブ (PID {rm.proc.pid}) が既に稼働中です。"}
                        else:
                            env = os.environ.copy()
                            env["PYTHONPATH"] = str(_SRC_DIR)
                            if sys.platform == "darwin":
                                env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.95")
                                env.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.82")
                            log_path = pi_dir / "run.log"
                            lf = open(log_path, "a", encoding="utf-8")
                            rm.proc = subprocess.Popen([sys.executable, "-u", "-c", chain_code], cwd=str(_REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env)
                            lf.close()
                            rm.proc_out_dir = str(pi_dir)
                            rm.proc_log_path = str(log_path)
                            rm.proc_toml_path = str(pi_toml)
                            rm.last_watch_dir = str(pi_dir)
                            print(
                                f"[AOBA Studio] Started chained run (PID {rm.proc.pid})\n"
                                f"  piControl dir : {pi_dir.resolve()}\n"
                                f"  Historical dir: {hist_dir.resolve()}\n"
                                f"  Log file      : {log_path.resolve()}",
                                flush=True,
                            )
                            res = {"ok": True, "pid": rm.proc.pid, "out_dir": str(pi_dir), "chained_historical": True}
            else:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                out_dir = get_output_dir(f"edu_future_{stamp}")
                out_dir.mkdir(parents=True, exist_ok=True)
                emis_csv = out_dir / "edu_emissions.csv"
                with emis_csv.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["year", "gtco2_yr"])
                    if points:
                        for pt in points:
                            w.writerow([float(pt["year"]), float(pt["gtco2"])])
                    else:
                        for y, v in zip(_EDU_DECADAL_YEARS, _EDU_SSP_GUIDES["ssp245"]["gtco2"]):
                            w.writerow([float(y), float(v)])
                edu_cfg = _build_education_config("future", out_dir=str(out_dir), emissions_csv_path=str(emis_csv))
                rst_opts = None
                if use_hist and hist["ready"] and hist["restart_path"]:
                    rst_opts = {
                        "mode": "from_run",
                        "init_from_restart": hist["restart_path"],
                        "scope": "full",
                        "reset_clock": True,
                        "dir_policy": "current",
                    }
                res = rm.start_run(edu_cfg, device=device, no_resume=True, restart_opts=rst_opts)
                if res.get("ok"):
                    res["used_historical_restart"] = bool(rst_opts is not None)
                    res["emissions_csv"] = str(emis_csv)
            self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def _normalize_default_lang(lang: str | None) -> str:
    """Normalize AOBA Studio initial UI language setting to `'auto'`, `'en'`, or `'ja'`."""
    v = str(lang or "auto").strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v == "en" or v.startswith(("en-", "en_")):
        return "en"
    if v in ("ja", "jp") or v.startswith(("ja-", "ja_")):
        return "ja"
    raise ValueError(f"Unsupported language {lang!r}; expected one of ('auto', 'en', 'ja').")


def create_gui_server(
    toml_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    education_mode: bool = False,
    default_lang: str = "auto",
) -> ThreadingHTTPServer:
    """Create and bind an interactive AOBA Studio HTTP server."""
    norm_lang = _normalize_default_lang(default_lang)
    if toml_path:
        target = Path(toml_path).expanduser()
        if not target.is_absolute():
            target = _REPO_ROOT / target
        if target.resolve() == default_toml_path().resolve():
            cfg = load_aoba_toml_overlay(target, local_user_toml_path())
            save_target = local_user_toml_path()
        else:
            cfg = load_aoba_toml(target) if target.exists() else default_config_dict()
            save_target = target
    else:
        cfg = load_aoba_toml_overlay(default_toml_path(), local_user_toml_path())
        save_target = local_user_toml_path()
    server = ThreadingHTTPServer((host, port), ConfigGUIHandler)
    server.toml_path = save_target  # type: ignore[attr-defined]
    server.current_config = cfg  # type: ignore[attr-defined]
    server.preview_engine = CPUGlobePreviewEngine()  # type: ignore[attr-defined]
    server.run_manager = RunManager(server.preview_engine)  # type: ignore[attr-defined]
    server.default_education_mode = bool(education_mode)  # type: ignore[attr-defined]
    server.default_lang = norm_lang  # type: ignore[attr-defined]
    init_out_dir = str((cfg.get("output") or {}).get("out_dir", "")).strip()
    if init_out_dir:
        server.run_manager.last_watch_dir = str(Path(init_out_dir).expanduser())  # type: ignore[attr-defined]
    return server


def main() -> None:
    env_lang_raw = os.environ.get("AOBA_STUDIO_LANG", "auto")
    try:
        env_default_lang = _normalize_default_lang(env_lang_raw)
    except ValueError:
        env_default_lang = "auto"

    parser = argparse.ArgumentParser(description="Launch AOBA Studio Web GUI (Config, Run, Monitor, Live Globe Preview & Education Mode).")
    parser.add_argument("--toml", type=str, default=str(default_toml_path()), help="TOML configuration file path")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--lang",
        type=str,
        choices=("auto", "en", "ja"),
        default=env_default_lang,
        help="Initial UI language: 'auto' (follow browser locale; default), 'en' (English), or 'ja' (Japanese)",
    )
    parser.add_argument("--education", action="store_true", help="Launch directly into simplified Education Mode (G4/16L)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open a web browser")
    args = parser.parse_args()

    server = create_gui_server(
        args.toml,
        host=args.host,
        port=args.port,
        education_mode=bool(args.education),
        default_lang=args.lang,
    )
    base_url = f"http://{server.server_address[0]}:{server.server_address[1]}/"
    open_url = f"{base_url}?lang={server.default_lang}" if server.default_lang in ("en", "ja") else base_url  # type: ignore[attr-defined]
    print(f"AOBA Studio running at {open_url}", flush=True)
    print(f"Loaded TOML: {server.toml_path}", flush=True)  # type: ignore[attr-defined]
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(open_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AOBA Studio.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
