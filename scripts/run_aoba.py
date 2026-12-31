#!/usr/bin/env python3
"""Long-duration AOBA climate integration runner with 1-year-per-directory Zarr v3 output & restart."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

if sys.platform == "darwin":
    # PyTorch MPS defaults (HIGH=1.4, LOW=1.0) let driver_allocated_memory() exceed
    # Metal's recommendedMaxWorkingSetSize (e.g. 25.0 GB on 32 GB M1 Max), causing silent
    # Apple7 Metal buffer zeroing/corruption. Cap below 1.0 before MPS allocator init.
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.95")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.82")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import torch
import xarray as xr

from aoba import __version__, constants as C, get_aoba_provenance
from aoba.calendar import AobaCalendar, days_in_month, days_in_year, month_lengths_for_year
from aoba.coupled_model import (
    AOBAConfig,
    AOBAState,
    diagnose_model_koppen_geiger,
    init_aoba_model,
    step_aoba_model,
)
from aoba.io_zarr import (
    append_zarr,
    diagnose_subgrid_2d_fields,
    export_aoba_snapshot_xarray,
    export_scvt_mesh_xarray,
    save_zarr,
    write_run_provenance_toml,
)
from aoba.cmip7_diag import CMIP7DailyAccumulator, CMIP7MonthlyAccumulator, export_cmip7_fx_xarray
from aoba.ocean_ogcm import diagnose_ocean_spinup_metrics
from aoba.params import (
    OutputConfig,
    build_configs_from_dict,
    default_config_dict,
    load_aoba_toml,
)
from aoba.radiation import compute_four_band_radiation
from aoba.kernels import get_active_gpu_backend
from aoba.runtime import (
    apply_runtime_tuning,
    compute_optimal_chunks,
    get_device,
    get_output_dir,
    resolve_runtime_chunks,
    synchronize_device,
)
from aoba.ocean_bc_grid import VALID_OCEAN_GRID_MODES, ensure_ogcm_grid_state, get_ogcm_cell_winds, normalize_ocean_grid_mode
from aoba.scvt_ac_grid import (
    VALID_ATMOS_GRID_MODES,
    cell_winds_to_xyz,
    ensure_atmos_grid_state,
    get_atmos_cell_winds,
    normalize_atmos_grid_mode,
    project_tangent_xyz,
)
from aoba.scvt_mesh import reconstruct_cell_winds
from aoba.surface import SURF_LAND, SURF_OCEAN, compute_surface_albedos
from aoba.thermodynamics import diagnose_pressure_temperature
from aoba.water_isotopes import (
    inland_isotope_means,
    inland_isotope_step_terms,
    precip_isotope_step_terms,
    precip_weighted_isotope_means,
)


def _move_obj_tensors(obj, target_device: torch.device):
    """Recursively move all tensors inside nested dataclasses/dicts to `target_device`."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device=target_device)
    if isinstance(obj, dict):
        return {k: _move_obj_tensors(v, target_device) for k, v in obj.items()}
    if is_dataclass(obj):
        for k, v in obj.__dict__.items():
            setattr(obj, k, _move_obj_tensors(v, target_device))
        return obj
    return obj


def _serialize_surface(sfc_obj) -> dict:
    """Detach and transfer all `SurfaceState` and embedded `BiosphereState` tensors to CPU (omitting private caches)."""
    return {
        k: (
            {
                bk: bv.detach().cpu() if isinstance(bv, torch.Tensor) else bv
                for bk, bv in v.__dict__.items()
                if not str(bk).startswith("_")
            }
            if k == "bio"
            else (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
        )
        for k, v in sfc_obj.__dict__.items()
        if not str(k).startswith("_")
    }


_STATIC_SFC_KEYS: frozenset[str] = frozenset({
    "surf_type", "z_topo", "sigma_topo", "slope_topo", "aniso_topo", "angle_topo",
})


def _remap_horizontal_tensor(
    t: torch.Tensor,
    h_idx: torch.Tensor | None,
    n_old: int,
    n_sub_old: int = 1,
    n_sub_new: int = 1,
) -> torch.Tensor:
    """Remap a 1D/2D tensor whose last axis is `n_old` or `n_old * n_sub_old` onto `h_idx` (`[n_new]`)."""
    if h_idx is None and n_sub_old == n_sub_new:
        return t
    last = int(t.shape[-1])
    if n_sub_old == 1 and n_sub_new == 1:
        if last == n_old and h_idx is not None:
            return t.index_select(-1, h_idx)
        return t
    if last == n_old * n_sub_old:
        prefix = t.shape[:-1]
        t_rs = t.reshape(*prefix, n_old, n_sub_old)
        if h_idx is not None:
            t_rs = t_rs.index_select(-2, h_idx)
        if n_sub_new != n_sub_old:
            s_idx = torch.arange(n_sub_new, dtype=torch.long) % max(n_sub_old, 1)
            t_rs = t_rs.index_select(-1, s_idx)
        n_c = int(h_idx.numel()) if h_idx is not None else n_old
        return t_rs.reshape(*prefix, n_c * n_sub_new)
    return t


def _restore_surface(
    sfc_target,
    payload: dict,
    device: torch.device,
    *,
    h_idx: torch.Tensor | None = None,
    n_old: int = 0,
    n_sub_old: int = 1,
    n_sub_new: int = 1,
) -> None:
    """Restore serialized `SurfaceState` tensors onto `device` (with optional horizontal/subgrid remap)."""
    do_remap = (h_idx is not None) or (n_sub_old != n_sub_new)
    for k, v in payload.items():
        if str(k).startswith("_"):
            continue
        if k == "bio":
            for bk, bv in v.items():
                if str(bk).startswith("_"):
                    continue
                if isinstance(bv, torch.Tensor):
                    bv_use = _remap_horizontal_tensor(bv.cpu(), h_idx, n_old, n_sub_old, n_sub_new) if do_remap else bv
                    setattr(sfc_target.bio, bk, bv_use.to(device=device))
                else:
                    setattr(sfc_target.bio, bk, bv)
        elif do_remap and k in _STATIC_SFC_KEYS:
            # Keep active target mesh's static topography and surface-type masks intact
            continue
        elif isinstance(v, torch.Tensor):
            v_use = _remap_horizontal_tensor(v.cpu(), h_idx, n_old, n_sub_old, n_sub_new) if do_remap else v
            setattr(sfc_target, k, v_use.to(device=device))
        else:
            setattr(sfc_target, k, v)
    # Backward-compatible warm-start when resuming from pre-3-source restart checkpoints
    if "t_leaf_sun" not in payload or sfc_target.t_leaf_sun is None:
        sfc_target.t_leaf_sun = sfc_target.t_canopy.clone()
    if "t_leaf_sh" not in payload or sfc_target.t_leaf_sh is None:
        sfc_target.t_leaf_sh = sfc_target.t_canopy.clone()
    if "t_gnd_skin" not in payload or sfc_target.t_gnd_skin is None:
        sfc_target.t_gnd_skin = sfc_target.t_soil[0].clone()
    if "t_seaice_layers" not in payload or sfc_target.t_seaice_layers is None:
        sfc_target.t_seaice_layers = sfc_target.t_seaice.unsqueeze(0).expand(3, *sfc_target.t_seaice.shape).clone()
    if "s_ocean_ml" not in payload or getattr(sfc_target, "s_ocean_ml", None) is None:
        sfc_target.s_ocean_ml = torch.full_like(sfc_target.t_ocean_ml, 34.7)
    if "f_pond" not in payload or getattr(sfc_target, "f_pond", None) is None:
        sfc_target.f_pond = torch.zeros_like(sfc_target.m_seaice)
    if "w_snow_canopy" not in payload or getattr(sfc_target, "w_snow_canopy", None) is None:
        sfc_target.w_snow_canopy = torch.zeros_like(sfc_target.w_canopy)
    if "t_soil_deep" not in payload or getattr(sfc_target, "t_soil_deep", None) is None:
        sfc_target.t_soil_deep = sfc_target.t_soil[-1].clone()
    if "w_aquifer_mm" not in payload or getattr(sfc_target, "w_aquifer_mm", None) is None:
        from aoba.surface import _default_aquifer_mm
        sfc_target.w_aquifer_mm = _default_aquifer_mm(
            sfc_target.surf_type, sfc_target.w_liq_soil, sfc_target.w_ice_soil, sfc_target.t_soil,
        )
    if "f_org_soil" not in payload or getattr(sfc_target, "f_org_soil", None) is None:
        sfc_target.f_org_soil = torch.zeros_like(sfc_target.t_soil)
    # Clamp restored soil ice to available pore space (respecting local soil texture when attached)
    from aoba.surface import SOIL_POROSITY

    if getattr(sfc_target, "soil_sand", None) is not None and getattr(sfc_target, "soil_clay", None) is not None:
        from aoba.soil_texture import pedotransfer_mineral_properties

        _por_cap, _, _, _, _, _ = pedotransfer_mineral_properties(sfc_target.soil_sand, sfc_target.soil_clay)
    else:
        _por_cap = SOIL_POROSITY
    w_ice_cap = torch.clamp(_por_cap - sfc_target.w_liq_soil, min=0.0)
    sfc_target.w_ice_soil = torch.clamp(sfc_target.w_ice_soil, min=0.0).minimum(w_ice_cap)
    # Backward-compatible warm-start for evergreen/deciduous leaf-habit & leaf-angle fields
    bio_payload = payload.get("bio", {}) or {}
    if "f_evg" not in bio_payload or sfc_target.bio.f_evg is None:
        from aoba.surface import SURF_LAND
        veg_f = (sfc_target.surf_type == SURF_LAND).to(sfc_target.bio.lai.dtype)
        sfc_target.bio.f_evg = 0.5 * veg_f
    if "lai_evg" not in bio_payload or sfc_target.bio.lai_evg is None:
        sfc_target.bio.lai_evg = sfc_target.bio.f_evg * sfc_target.bio.lai
    if "lai_dec" not in bio_payload or sfc_target.bio.lai_dec is None:
        sfc_target.bio.lai_dec = (1.0 - sfc_target.bio.f_evg) * sfc_target.bio.lai
    if "ema_offseason_temp" not in bio_payload or sfc_target.bio.ema_offseason_temp is None:
        sfc_target.bio.ema_offseason_temp = sfc_target.t_canopy.clone()
    if "ann_min_temp_k" not in bio_payload or sfc_target.bio.ann_min_temp_k is None:
        sfc_target.bio.ann_min_temp_k = sfc_target.t_canopy.clone()
    if "ema_tmin_k" not in bio_payload or sfc_target.bio.ema_tmin_k is None:
        sfc_target.bio.ema_tmin_k = sfc_target.t_canopy.clone()
    if "ema_ann_a0_fav" not in bio_payload or sfc_target.bio.ema_ann_a0_fav is None:
        sfc_target.bio.ema_ann_a0_fav = sfc_target.bio.ema_ann_a0.clone()
    if "ema_temp_home" not in bio_payload or sfc_target.bio.ema_temp_home is None:
        sfc_target.bio.ema_temp_home = sfc_target.bio.ema_temp_mid.clone()
    if "n_avail_fac" not in bio_payload or sfc_target.bio.n_avail_fac is None:
        sfc_target.bio.n_avail_fac = torch.ones_like(sfc_target.bio.lai)
    if "chi_leaf" not in bio_payload or sfc_target.bio.chi_leaf is None:
        sfc_target.bio.chi_leaf = torch.zeros_like(sfc_target.bio.lai)
    if "ema_a0_day_max" not in bio_payload or getattr(sfc_target.bio, "ema_a0_day_max", None) is None:
        gsl_d = torch.clamp(sfc_target.bio.ema_gsl_frac * 365.2425, min=45.0)
        sfc_target.bio.ema_a0_day_max = torch.clamp(sfc_target.bio.ema_ann_a0_fav / gsl_d, min=0.05, max=4.0)
    if "ema_drought_frac" not in bio_payload or getattr(sfc_target.bio, "ema_drought_frac", None) is None:
        sfc_target.bio.ema_drought_frac = torch.clamp(sfc_target.bio.f_c4, 0.0, 1.0) * 0.5
    if hasattr(sfc_target, "invalidate_surface_type_caches"):
        sfc_target.invalidate_surface_type_caches()


def _inspect_nonfinite_state(model: AOBAState) -> list[str]:
    """Return human-readable diagnostics for any non-finite prognostic tensors (empty if all finite)."""
    mesh = model.mesh
    nc = int(mesh.n_cells)
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy())
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy())
    st_np = mesh.surf_type.detach().cpu().numpy()

    checks: list[tuple[str, torch.Tensor | None]] = [
        ("atmos.rho_d", model.atmos.rho_d),
        ("atmos.theta_m", model.atmos.theta_m),
        ("atmos.u_edge", model.atmos.u_edge),
        ("atmos.u_xyz", getattr(model.atmos, "u_xyz", None)),
        ("atmos.w", model.atmos.w),
        ("atmos.q_n", model.atmos.q_n),
        ("crm.rho_d", model.crm.rho_d),
        ("crm.theta_m", model.crm.theta_m),
        ("crm.q_n", model.crm.q_n),
        ("sfc.t_canopy", model.sfc.t_canopy),
        ("sfc.t_ocean_ml", model.sfc.t_ocean_ml),
        ("sfc.m_seaice", model.sfc.m_seaice),
        ("sfc.bio.lai", model.sfc.bio.lai),
    ]
    if model.sfc_sub is not None:
        checks.extend([
            ("sfc_sub.t_canopy", model.sfc_sub.t_canopy),
            ("sfc_sub.t_leaf_sun", model.sfc_sub.t_leaf_sun),
            ("sfc_sub.t_gnd_skin", model.sfc_sub.t_gnd_skin),
            ("sfc_sub.t_soil", model.sfc_sub.t_soil),
            ("sfc_sub.t_ocean_ml", model.sfc_sub.t_ocean_ml),
            ("sfc_sub.m_seaice", model.sfc_sub.m_seaice),
            ("sfc_sub.bio.lai", model.sfc_sub.bio.lai),
        ])
    if model.ogcm is not None:
        checks.extend([
            ("ogcm.temp", model.ogcm.temp),
            ("ogcm.sal", model.ogcm.sal),
            ("ogcm.u_edge", model.ogcm.u_edge),
            ("ogcm.u_vert_xyz", getattr(model.ogcm, "u_vert_xyz", None)),
            ("ogcm.eta", model.ogcm.eta),
            ("ogcm.u_baro", model.ogcm.u_baro),
        ])
        if model.ogcm.seaice_evp is not None:
            checks.extend([
                ("seaice_evp.a_cat", model.ogcm.seaice_evp.a_cat),
                ("seaice_evp.v_cat", model.ogcm.seaice_evp.v_cat),
                ("seaice_evp.u_ice_e", model.ogcm.seaice_evp.u_ice_e),
            ])
        if model.ogcm.bgc is not None:
            checks.extend([
                ("bgc.no3", model.ogcm.bgc.no3),
                ("bgc.dic", model.ogcm.bgc.dic),
                ("bgc.phy", model.ogcm.bgc.phy),
            ])
    if model.land_carbon is not None:
        checks.append(("land_carbon.c_leaf", model.land_carbon.c_leaf))
        if getattr(model.land_carbon, "n_min", None) is not None:
            checks.append(("land_carbon.n_min", model.land_carbon.n_min))
    if model.aerosols is not None:
        checks.append(("aerosols.q_ss", model.aerosols.q_ss))
    if model.ozone is not None:
        checks.append(("ozone.o3_vmr", model.ozone.o3_vmr))

    from aoba.coupled_model import resolve_crm_sfc_tiles

    n_sub = resolve_crm_sfc_tiles(model.cfg)
    bad_lines: list[str] = []
    for name, ten in checks:
        if ten is None or not isinstance(ten, torch.Tensor) or not ten.is_floating_point():
            continue
        bad_mask = ~torch.isfinite(ten)
        n_bad = int(bad_mask.sum().item())
        if n_bad > 0:
            loc_str = ""
            # Map first up to 5 offending cells onto (lat, lon, surf_type) when last dim matches nc or nc*n_sub
            if ten.shape[-1] == nc:
                cell_bad = bad_mask.reshape(-1, nc).any(dim=0).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                if isinstance(cell_bad, int):
                    cell_bad = [cell_bad]
                locs = [f"c={c}(lat={lat_deg[c]:+.1f},lon={lon_deg[c]:+.1f},st={int(st_np[c])})" for c in cell_bad[:5]]
                loc_str = " | cells: " + ", ".join(locs)
            elif ten.shape[-1] == nc * n_sub:
                sub_bad = bad_mask.reshape(-1, nc, n_sub).any(dim=(0, 2)).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                if isinstance(sub_bad, int):
                    sub_bad = [sub_bad]
                locs = [f"c={c}(lat={lat_deg[c]:+.1f},lon={lon_deg[c]:+.1f},st={int(st_np[c])})" for c in sub_bad[:5]]
                loc_str = " | cells: " + ", ".join(locs)
            bad_lines.append(f"  - {name}: {n_bad}/{ten.numel()} non-finite{loc_str}")
    return bad_lines


def _abort_if_nonfinite(
    model: AOBAState,
    year: int,
    step_in_yr: int,
    date_str: str,
    reason: str,
) -> None:
    """Dump offending tensors/cells and abort immediately without overwriting any restart checkpoint."""
    bad = _inspect_nonfinite_state(model)
    print(
        f"\n[ABORT: NON-FINITE STATE DETECTED] Y{year:04d} step_in_yr={step_in_yr} "
        f"(global_step={model.step_count}, date={date_str}) | reason={reason}",
        flush=True,
    )
    if bad:
        for line in bad:
            print(line, flush=True)
    else:
        print("  (Prognostic core tensors finite; non-finite originated in step diagnostics/radiation.)", flush=True)
    print("  [Guard] Refusing to overwrite restart_mid.pt / restart.pt. Exiting with code 2.", flush=True)
    sys.exit(2)


_STATEFUL_RAD_CACHE_KEYS: tuple[str, ...] = (
    "_ice_calve_kgm2s",
    "_wave_acc_n",
    "_wave_u10_sum",
    "_wave_fice_sum",
    "_wave_drag_c",
    "_bgc_dep_acc",
)


def _tensor_tree_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _tensor_tree_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_tensor_tree_to_cpu(v) for v in obj]
        return tuple(t) if isinstance(obj, tuple) else t
    return obj


def _tensor_tree_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: _tensor_tree_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_tensor_tree_to_device(v, device) for v in obj]
        return tuple(t) if isinstance(obj, tuple) else t
    return obj


def _opt_state_to_cpu(opt: torch.optim.Optimizer | None) -> dict[str, Any] | None:
    if opt is None:
        return None
    sd = opt.state_dict()
    return {
        "state": {k: _tensor_tree_to_cpu(v) for k, v in sd.get("state", {}).items()},
        "param_groups": _tensor_tree_to_cpu(sd.get("param_groups", [])),
    }


def _opt_state_load_device(opt: torch.optim.Optimizer | None, ck_opt: dict[str, Any] | None, device: torch.device) -> None:
    if opt is None or not isinstance(ck_opt, dict):
        return
    try:
        _defs = getattr(opt, "defaults", {})
        is_cap = bool(_defs.get("capturable", False) or _defs.get("fused", False))
        state_out: dict[Any, Any] = {}
        for k, v in ck_opt.get("state", {}).items():
            if isinstance(v, dict):
                state_out[k] = {
                    sk: (
                        sv.detach().cpu()
                        if (sk == "step" and isinstance(sv, torch.Tensor) and not is_cap)
                        else _tensor_tree_to_device(sv, device)
                    )
                    for sk, sv in v.items()
                }
            else:
                state_out[k] = _tensor_tree_to_device(v, device)
        pg_out: list[dict[str, Any]] = []
        for pg in ck_opt.get("param_groups", []):
            if isinstance(pg, dict):
                pg_copy = dict(pg)
                if "lr" in pg_copy:
                    lr_val = float(pg_copy["lr"].item() if isinstance(pg_copy["lr"], torch.Tensor) else pg_copy["lr"])
                    pg_copy["lr"] = (
                        torch.tensor(lr_val, device=device, dtype=torch.float32)
                        if (is_cap and device.type == "cuda")
                        else lr_val
                    )
                pg_out.append(pg_copy)
        sd = {
            "state": state_out,
            "param_groups": pg_out,
        }
        opt.load_state_dict(sd)
    except Exception:
        pass


def _ossp_forcing_signature(cfg: AOBAConfig) -> dict[str, Any]:
    """Return compact GHG/aerosol/solar/orbital/volcanic/SST forcing signature for OSSP forcing-shift detection."""
    return {
        "co2_ppmv": float(getattr(cfg, "co2_ppmv", 284.317)),
        "ch4_ppmv": float(getattr(cfg, "ch4_ppmv", 0.80825)),
        "n2o_ppmv": float(getattr(cfg, "n2o_ppmv", 0.27302)),
        "cfc12eq_ppbv": float(getattr(cfg, "cfc12eq_ppbv", 0.0)),
        "co2_mode": str(getattr(cfg, "co2_mode", "constant")),
        "co2_scenario": str(getattr(cfg, "co2_scenario", "")),
        "ghg_mode": str(getattr(cfg, "ghg_mode", "constant")),
        "ghg_scenario": str(getattr(cfg, "ghg_scenario", "")),
        "anthro_aerosol_scenario": str(getattr(cfg, "anthro_aerosol_scenario", "constant_1850")),
        "enable_anthro_aerosols": bool(getattr(cfg, "enable_anthro_aerosols", True)),
        "enable_aerosol_rad_forcing": bool(getattr(cfg, "enable_aerosol_rad_forcing", True)),
        "enable_volcanic_aerosols": bool(getattr(cfg, "enable_volcanic_aerosols", False)),
        "volcanic_mode": str(getattr(cfg, "volcanic_mode", "")),
        "volcanic_so2_tg": float(getattr(cfg, "volcanic_so2_tg", 0.0)),
        "sai_so2_tg_yr": float(getattr(cfg, "sai_so2_tg_yr", 0.0)),
        "solar_constant": float(getattr(cfg, "solar_constant", 1361.0)),
        "enable_solar_cycle": bool(getattr(cfg, "enable_solar_cycle", False)),
        "solar_mode": str(getattr(cfg, "solar_mode", "")),
        "obliquity_deg": float(getattr(cfg, "obliquity_deg", 23.44)),
        "eccentricity": float(getattr(cfg, "eccentricity", 0.0167)),
        "perihelion_deg": float(getattr(cfg, "perihelion_deg", 102.9)),
        "insolation_mode": str(getattr(cfg, "insolation_mode", "")),
        "amip_sst_offset_k": float(getattr(cfg, "amip_sst_offset_k", 0.0)),
    }


def _ossp_physics_signatures(cfg: AOBAConfig) -> dict[str, dict[str, Any]]:
    """Return per-component physics/discretization parameter signatures for OSSP replay validation."""
    from aoba.params import extract_current_config_dict

    cur = extract_current_config_dict(cfg)
    mp = cur.get("microphysics", {})
    turb = cur.get("turbulence", {})
    rad = cur.get("radiation", {})
    lgt = cur.get("lightning", {})
    dust = cur.get("dust", {})
    aero = cur.get("aerosols", {})
    sfc = cur.get("surface", {})
    fund = cur.get("constants", {}) if isinstance(cur.get("constants"), dict) else {}
    crm_sig: dict[str, Any] = {
        "crm_nx": int(getattr(cfg, "crm_nx", 0)),
        "crm_ny": int(getattr(cfg, "crm_ny", 0)),
        "crm_dx": float(getattr(cfg, "crm_dx", 0.0)),
        "dt_host": float(getattr(cfg, "dt_host", 0.0)),
        "n_crm_dyn_substeps": int(getattr(cfg, "n_crm_dyn_substeps", 0)),
        "microphysics_scheme": str(getattr(cfg, "microphysics_scheme", "")),
        "enable_crm_rk3_tracer_transport": bool(getattr(cfg, "enable_crm_rk3_tracer_transport", True)),
        "enable_conv_cmt": bool(getattr(cfg, "enable_conv_cmt", True)),
        "cmt_pg_factor": float(getattr(cfg, "cmt_pg_factor", 0.4)),
        "enable_2d_crm_cmt": bool(getattr(cfg, "enable_2d_crm_cmt", False)),
        "enable_microsurface_24": bool(getattr(cfg, "enable_microsurface_24", False)),
        "crm_orientation_mode": str(getattr(cfg, "crm_orientation_mode", "shear")),
        "planet_preset": str(getattr(cfg, "planet_preset", "earth")),
    }
    crm_sig.update(mp)
    crm_sig.update(turb)
    if "bc_inp_scale" in aero:
        crm_sig["bc_inp_scale"] = aero["bc_inp_scale"]
    for k in ("gravity", "r_d", "cp_d", "r_v", "l_v0", "l_f0", "t_freeze", "t_ice_all", "t_liq_all", "omega"):
        if k in fund:
            crm_sig[k] = fund[k]

    rad_sig: dict[str, Any] = {
        "crm_dx": float(getattr(cfg, "crm_dx", 0.0)),
        "rad_scheme": str(getattr(cfg, "rad_scheme", "")),
        "microphysics_scheme": str(getattr(cfg, "microphysics_scheme", "")),
        "enable_rad_3d_tica": bool(getattr(cfg, "enable_rad_3d_tica", True)),
        "o3_lw_coupling": bool(getattr(cfg, "o3_lw_coupling", True)),
        "re_liq_um": float(getattr(cfg, "re_liq_um", 10.8)),
        "re_ice_um": float(getattr(cfg, "re_ice_um", 44.0)),
        "cloud_sw_inhomog": float(getattr(cfg, "cloud_sw_inhomog", 0.84)),
        "planet_preset": str(getattr(cfg, "planet_preset", "earth")),
    }
    rad_sig.update(rad)
    rad_sig.update({f"dust_{dk}": dv for dk, dv in dust.items() if "k_ext" in dk or "ssa" in dk or "k_abs" in dk})
    for k in (
        "alb_snow_vis_new", "alb_snow_nir_new", "alb_snow_vis_old", "alb_snow_nir_old",
        "alb_seaice_vis", "alb_seaice_nir", "alb_seaice_cold_vis", "alb_seaice_cold_nir",
        "snicar_bc_abs_m2kg", "snicar_dust_abs_m2kg", "emissivity_land", "emissivity_ocean",
    ):
        if k in sfc:
            rad_sig[k] = sfc[k]
    for k in ("mee_ss_550", "mee_so4_550", "mee_bc_550", "mee_oc_550"):
        if k in aero:
            rad_sig[k] = aero[k]
    for k in ("liq_disp_kappa", "re_liq_min_um", "re_liq_max_um", "re_ice_min_um", "re_ice_max_um"):
        if k in mp:
            rad_sig[k] = mp[k]
    for k in ("cp_d", "stefan_boltzmann", "o2_mixing_ratio"):
        if k in fund:
            rad_sig[k] = fund[k]

    lgt_sig: dict[str, Any] = {
        "crm_nx": int(getattr(cfg, "crm_nx", 0)),
        "crm_ny": int(getattr(cfg, "crm_ny", 0)),
        "crm_dx": float(getattr(cfg, "crm_dx", 0.0)),
        "dt_host": float(getattr(cfg, "dt_host", 0.0)),
        "lightning_scheme": str(getattr(cfg, "lightning_scheme", "")),
        "microphysics_scheme": str(getattr(cfg, "microphysics_scheme", "")),
    }
    lgt_sig.update(lgt)
    lgt_sig.update({f"mp_{mk}": mv for mk, mv in mp.items()})
    if "bc_inp_scale" in aero:
        lgt_sig["bc_inp_scale"] = aero["bc_inp_scale"]
    return {"crm": crm_sig, "rad": rad_sig, "lightning": lgt_sig}


def _is_physics_shifted(old_sig: Any, new_sig: dict[str, Any]) -> list[str]:
    """Return sorted parameter names that differ between saved and active OSSP physics signatures."""
    if not isinstance(old_sig, dict):
        return []
    changed: list[str] = []
    for k, nv in new_sig.items():
        if k not in old_sig:
            # Backward compatibility: skip newly added signature keys absent from older checkpoints
            continue
        ov = old_sig[k]
        if isinstance(nv, bool) or isinstance(ov, bool):
            if bool(ov) != bool(nv):
                changed.append(k)
        elif isinstance(nv, float) or isinstance(ov, float):
            try:
                if not math.isclose(float(ov), float(nv), rel_tol=1.0e-9, abs_tol=1.0e-15):
                    changed.append(k)
            except Exception:
                if ov != nv:
                    changed.append(k)
        elif ov != nv:
            changed.append(k)
    return sorted(changed)


def _is_ossp_forcing_shifted(old_sig: Any, cfg: AOBAConfig) -> bool:
    """Return True when GHG, aerosol, solar, orbital, volcanic, or SST forcing shifted meaningfully."""
    if not isinstance(old_sig, dict):
        return False
    co2_old = max(float(old_sig.get("co2_ppmv", 284.317)), 1.0)
    co2_new = max(float(getattr(cfg, "co2_ppmv", 284.317)), 1.0)
    ch4_old = max(float(old_sig.get("ch4_ppmv", 0.80825)), 1.0e-3)
    ch4_new = max(float(getattr(cfg, "ch4_ppmv", 0.80825)), 1.0e-3)
    n2o_old = max(float(old_sig.get("n2o_ppmv", 0.27302)), 1.0e-3)
    n2o_new = max(float(getattr(cfg, "n2o_ppmv", 0.27302)), 1.0e-3)
    aer_old = str(old_sig.get("anthro_aerosol_scenario", "constant_1850"))
    aer_new = str(getattr(cfg, "anthro_aerosol_scenario", "constant_1850"))
    sst_old = float(old_sig.get("amip_sst_offset_k", 0.0))
    sst_new = float(getattr(cfg, "amip_sst_offset_k", 0.0))
    if (
        abs(math.log(co2_new / co2_old)) > 0.05
        or aer_new != aer_old
        or abs(math.log(ch4_new / ch4_old)) > 0.10
        or ("n2o_ppmv" in old_sig and abs(math.log(n2o_new / n2o_old)) > 0.10)
        or abs(sst_new - sst_old) > 0.5
    ):
        return True
    # Check extended forcing keys ONLY when present in old_sig (backward compatible with 5-key restarts)
    for sk in ("co2_mode", "co2_scenario", "ghg_mode", "ghg_scenario", "volcanic_mode", "solar_mode", "insolation_mode"):
        if sk in old_sig and str(old_sig[sk]) != str(getattr(cfg, sk, "")):
            return True
    for bk in ("enable_anthro_aerosols", "enable_aerosol_rad_forcing", "enable_volcanic_aerosols", "enable_solar_cycle"):
        if bk in old_sig and bool(old_sig[bk]) != bool(getattr(cfg, bk, False)):
            return True
    for fk, tol in (
        ("cfc12eq_ppbv", 0.05), ("volcanic_so2_tg", 0.5), ("sai_so2_tg_yr", 0.5),
        ("solar_constant", 1.0), ("obliquity_deg", 0.2), ("eccentricity", 0.005), ("perihelion_deg", 5.0),
    ):
        if fk in old_sig and abs(float(old_sig[fk]) - float(getattr(cfg, fk, 0.0))) > tol:
            return True
    return False


def _save_restart_atomic(model: AOBAState, path: Path, *, extra: dict[str, Any] | None = None) -> None:
    """Save complete prognostic `AOBAState` (including subgrid `sfc_sub`) via atomic temp file + rename."""
    from aoba.coupled_model import harvest_pending_async_teacher

    harvest_pending_async_teacher(model)
    bad = _inspect_nonfinite_state(model)
    if bad:
        date_s = model.calendar.date_at(model.sim_time_sec).iso_datetime
        print(
            f"\n[ABORT: REFUSING TO SAVE NON-FINITE CHECKPOINT -> {path}] "
            f"(global_step={model.step_count}, date={date_s})",
            flush=True,
        )
        for line in bad:
            print(line, flush=True)
        sys.exit(2)
    if getattr(model, "lightning_distill", None) is not None and hasattr(model.lightning_distill, "sync_cpu_metrics"):
        model.lightning_distill.sync_cpu_metrics()
    _phys_sigs = _ossp_physics_signatures(model.cfg)
    _forc_sig = _ossp_forcing_signature(model.cfg)
    def _pub_dict_cpu(obj: Any) -> dict[str, Any]:
        return {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in obj.__dict__.items()
            if not k.startswith("_")
        }

    def _dc_clone_cpu(obj: Any) -> Any:
        fnames = {f.name for f in fields(obj)}
        kw = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in obj.__dict__.items()
            if k in fnames
        }
        return _move_obj_tensors(type(obj)(**kw), torch.device("cpu"))

    payload = {
        "aoba_version": __version__,
        "provenance": get_aoba_provenance(),
        "cfg": model.cfg,
        "sim_time_sec": model.sim_time_sec,
        "step_count": model.step_count,
        "atmos": _dc_clone_cpu(model.atmos),
        "crm": _dc_clone_cpu(model.crm),
        "sfc": _serialize_surface(model.sfc),
        "sfc_sub": _serialize_surface(model.sfc_sub) if model.sfc_sub is not None else None,
        "ocn_sfc": _serialize_surface(model.ocn_sfc) if model.ocn_sfc is not None else None,
        "ocn": _pub_dict_cpu(model.ocn),
        "ogcm": (
            {
                **{
                    k: (
                        _pub_dict_cpu(v)
                        if k in ("bgc", "seaice_evp") and v is not None
                        else (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    )
                    for k, v in model.ogcm.__dict__.items()
                    if not k.startswith("_")
                },
                "_bgc_stride_phase": int(getattr(model.ogcm, "_bgc_stride_phase", 0)),
                "_bgc_flux_acc": (
                    tuple(t.detach().cpu() for t in model.ogcm._bgc_flux_acc)
                    if isinstance(getattr(model.ogcm, "_bgc_flux_acc", None), tuple)
                    else None
                ),
            }
            if model.ogcm is not None
            else None
        ),
        "river": _pub_dict_cpu(model.river) if model.river is not None else None,
        "lakes": _pub_dict_cpu(model.lakes) if getattr(model, "lakes", None) is not None else None,
        "explicit_lightning": (
            _pub_dict_cpu(model.explicit_lightning)
            if getattr(model, "explicit_lightning", None) is not None
            else None
        ),
        "lightning_distill": (
            {
                "lgt_version": int(__import__("aoba.lightning_explicit", fromlist=["LIGHTNING_DISTILL_VERSION"]).LIGHTNING_DISTILL_VERSION),
                "net_state": {k: v.detach().cpu() for k, v in model.lightning_distill.net.state_dict().items()},
                "ema_net_state": (
                    {k: v.detach().cpu() for k, v in model.lightning_distill.ema_net.state_dict().items()}
                    if getattr(model.lightning_distill, "ema_net", None) is not None
                    else None
                ),
                "opt_state": _opt_state_to_cpu(getattr(model.lightning_distill, "opt", None)),
                "slot_cell_ids": (
                    model.lightning_distill.slot_cell_ids.detach().cpu()
                    if getattr(model.lightning_distill, "slot_cell_ids", None) is not None
                    else None
                ),
                "slot_dwell_age": (
                    model.lightning_distill.slot_dwell_age.detach().cpu()
                    if getattr(model.lightning_distill, "slot_dwell_age", None) is not None
                    else None
                ),
                "steps_seen": int(model.lightning_distill.steps_seen),
                "grad_updates": int(model.lightning_distill.grad_updates),
                "teacher_frac_last": float(getattr(model.lightning_distill, "teacher_frac_last", 1.0)),
                "ema_loss": float(model.lightning_distill.ema_loss),
                "ema_val_corr": float(model.lightning_distill.ema_val_corr),
                "all_ptr": int(getattr(model.lightning_distill, "all_ptr", 0)),
                "all_size": int(getattr(model.lightning_distill, "all_size", 0)),
                "all_ring_size": int(getattr(model.lightning_distill, "all_ring_size", 0)),
                "all_res_size": int(getattr(model.lightning_distill, "all_res_size", 0)),
                "all_res_ptr": int(getattr(model.lightning_distill, "all_res_ptr", 0)),
                "all_res_seen": int(getattr(model.lightning_distill, "all_res_seen", 0)),
                "forcing_sig": _forc_sig,
                "physics_sig": _phys_sigs["lightning"],
                **{
                    _ak: (
                        getattr(model.lightning_distill, _ak).detach().cpu()
                        if getattr(model.lightning_distill, _ak, None) is not None
                        else None
                    )
                    for _ak in (
                        "all_x", "all_hit", "all_ccd", "all_valid", "all_fl", "all_gate",
                        "act_x", "act_y", "act_fcg", "act_valid", "act_ccd", "act_gate",
                        "act_ptr_gpu", "act_size_gpu", "act_res_ptr_gpu", "act_res_size_gpu", "act_seen_gpu",
                    )
                },
            }
            if getattr(model, "lightning_distill", None) is not None
            else None
        ),
        "crm_distill": (
            {
                "closure_version": int(getattr(__import__("aoba.crm_self_distill", fromlist=["CRM_DISTILL_CLOSURE_VERSION"]), "CRM_DISTILL_CLOSURE_VERSION", 3)),
                "net_state": {k: v.detach().cpu() for k, v in model.crm_distill.net.state_dict().items()},
                "ema_net_state": (
                    {k: v.detach().cpu() for k, v in model.crm_distill.ema_net.state_dict().items()}
                    if getattr(model.crm_distill, "ema_net", None) is not None
                    else None
                ),
                "opt_state": _opt_state_to_cpu(getattr(model.crm_distill, "optimizer", None)),
                "cohort_id": (model.crm_distill.cohort_id.detach().cpu() if getattr(model.crm_distill, "cohort_id", None) is not None else None),
                "last_uncertainty": (model.crm_distill.last_uncertainty.detach().cpu() if getattr(model.crm_distill, "last_uncertainty", None) is not None else None),
                "shadow_map_sum": (model.crm_distill.shadow_map_sum.detach().cpu() if getattr(model.crm_distill, "shadow_map_sum", None) is not None else None),
                "shadow_map_cnt": (model.crm_distill.shadow_map_cnt.detach().cpu() if getattr(model.crm_distill, "shadow_map_cnt", None) is not None else None),
                "replay_state": model.crm_distill.replay.state_dict(),
                "mem_prec_fast": (model.crm_distill.mem_prec_fast.detach().cpu() if model.crm_distill.mem_prec_fast is not None else None),
                "mem_prec_slow": (model.crm_distill.mem_prec_slow.detach().cpu() if model.crm_distill.mem_prec_slow is not None else None),
                "mem_buoy_slow": (model.crm_distill.mem_buoy_slow.detach().cpu() if model.crm_distill.mem_buoy_slow is not None else None),
                "steps_seen": int(model.crm_distill.steps_seen),
                "grad_updates": int(model.crm_distill.grad_updates),
                "ema_loss": float(model.crm_distill.ema_loss),
                "ema_val_rmse_thm": float(model.crm_distill.ema_val_rmse_thm),
                "ema_val_rmse_qn": float(model.crm_distill.ema_val_rmse_qn),
                "forcing_sig": _forc_sig,
                "physics_sig": _phys_sigs["crm"],
            }
            if getattr(model, "crm_distill", None) is not None
            else None
        ),
        "rad_distill": (
            {
                "closure_version": int(getattr(__import__("aoba.crm_self_distill", fromlist=["RAD_CLOSURE_VERSION"]), "RAD_CLOSURE_VERSION", 5)),
                "net_state": {k: v.detach().cpu() for k, v in model.rad_distill.net.state_dict().items()},
                "ema_net_state": (
                    {k: v.detach().cpu() for k, v in model.rad_distill.ema_net.state_dict().items()}
                    if getattr(model.rad_distill, "ema_net", None) is not None
                    else None
                ),
                "opt_state": _opt_state_to_cpu(getattr(model.rad_distill, "optimizer", None)),
                "cohort_id": (model.rad_distill.cohort_id.detach().cpu() if getattr(model.rad_distill, "cohort_id", None) is not None else None),
                "last_uncertainty": (model.rad_distill.last_uncertainty.detach().cpu() if getattr(model.rad_distill, "last_uncertainty", None) is not None else None),
                "shadow_map_sum": (model.rad_distill.shadow_map_sum.detach().cpu() if getattr(model.rad_distill, "shadow_map_sum", None) is not None else None),
                "shadow_map_cnt": (model.rad_distill.shadow_map_cnt.detach().cpu() if getattr(model.rad_distill, "shadow_map_cnt", None) is not None else None),
                "replay_state": model.rad_distill.replay.state_dict(),
                "steps_seen": int(model.rad_distill.steps_seen),
                "grad_updates": int(model.rad_distill.grad_updates),
                "ema_loss": float(model.rad_distill.ema_loss),
                "ema_val_rmse_olr": float(model.rad_distill.ema_val_rmse_olr),
                "ema_val_rmse_asr": float(model.rad_distill.ema_val_rmse_asr),
                "feature_version": int(getattr(model.rad_distill, "feature_version", 4)),
                "forcing_sig": _forc_sig,
                "physics_sig": _phys_sigs["rad"],
            }
            if getattr(model, "rad_distill", None) is not None
            else None
        ),
        "sparse_crm_pool": (
            {
                "crm": _pub_dict_cpu(model.sparse_crm_pool.crm),
                "q_rad": model.sparse_crm_pool.q_rad.detach().cpu(),
                "slot_cell_ids": model.sparse_crm_pool.slot_cell_ids.detach().cpu(),
                "slot_age_cpu": (
                    [int(a) for a in model.sparse_crm_pool.slot_age_cpu]
                    if isinstance(getattr(model.sparse_crm_pool, "slot_age_cpu", None), (list, tuple))
                    else (
                        [int(a) for a in model.sparse_crm_pool.slot_age_cpu.detach().cpu().tolist()]
                        if isinstance(getattr(model.sparse_crm_pool, "slot_age_cpu", None), torch.Tensor)
                        else None
                    )
                ),
                "slot_is_strat_cpu": (
                    [bool(x) for x in model.sparse_crm_pool.slot_is_strat_cpu]
                    if isinstance(getattr(model.sparse_crm_pool, "slot_is_strat_cpu", None), (list, tuple))
                    else None
                ),
                "ny_full": int(model.sparse_crm_pool.ny_full),
                "nx_full": int(model.sparse_crm_pool.nx_full),
                "n_pool": int(model.sparse_crm_pool.n_pool),
                "q_rad_valid": bool(model.sparse_crm_pool.q_rad_valid),
            }
            if getattr(model, "sparse_crm_pool", None) is not None
            else None
        ),
        "land_carbon": _pub_dict_cpu(model.land_carbon) if model.land_carbon is not None else None,
        "aerosols": _pub_dict_cpu(model.aerosols) if model.aerosols is not None else None,
        "ozone": _pub_dict_cpu(model.ozone) if model.ozone is not None else None,
        "meso_nox": _pub_dict_cpu(model.meso_nox) if getattr(model, "meso_nox", None) is not None else None,
        "trace_gas": (
            {k: v for k, v in model.trace_gas.__dict__.items() if not k.startswith("_")}
            if model.trace_gas is not None
            else None
        ),
        "weathering": _pub_dict_cpu(model.weathering) if model.weathering is not None else None,
        "prognostic_co2": (
            (lambda _pco2: (
                __import__("aoba.prognostic_co2", fromlist=["sync_prognostic_co2_scalars"]).sync_prognostic_co2_scalars(_pco2),
                _pub_dict_cpu(_pco2),
            )[1])(model.prognostic_co2)
            if getattr(model, "prognostic_co2", None) is not None
            else None
        ),
        "volcanic_solar": _pub_dict_cpu(model.volcanic_solar) if getattr(model, "volcanic_solar", None) is not None else None,
        "water_isotopes": _pub_dict_cpu(model.water_isotopes) if getattr(model, "water_isotopes", None) is not None else None,
        "ocean_waves": _pub_dict_cpu(model.ocean_waves) if getattr(model, "ocean_waves", None) is not None else None,
        "maml_land": _pub_dict_cpu(model.maml_land) if getattr(model, "maml_land", None) is not None else None,
        "socioecon": (
            _tensor_tree_to_cpu({
                k: (
                    _pub_dict_cpu(v)
                    if k in ("levers", "prev_levers", "accum") and v is not None
                    else (
                        {gk: gv for gk, gv in v.items() if gk != "_cached_gov_cb"}
                        if k == "governance_meta" and isinstance(v, dict)
                        else v
                    )
                )
                for k, v in model.socioecon.__dict__.items()
            })
            if getattr(model, "socioecon", None) is not None
            else None
        ),
        "clim": _pub_dict_cpu(model.clim),
        "clim_sub": _pub_dict_cpu(model.clim_sub) if model.clim_sub is not None else None,
        "icesheet": _pub_dict_cpu(model.icesheet) if model.icesheet is not None else None,
        "marine_fish": _pub_dict_cpu(model.marine_fish) if getattr(model, "marine_fish", None) is not None else None,
        "terrestrial_fauna": _pub_dict_cpu(model.terrestrial_fauna) if getattr(model, "terrestrial_fauna", None) is not None else None,
        "icebergs": _pub_dict_cpu(model.icebergs) if getattr(model, "icebergs", None) is not None else None,
        "mesh_dynamic": {
            "z_topo": model.mesh.z_topo.detach().cpu(),
            "z_topo_smooth": model.mesh.z_topo_smooth.detach().cpu(),
            "surf_type": model.mesh.surf_type.detach().cpu(),
        },
        "mesh_coords": (
            lambda u_c_s, v_c_s, ocn_uv: {
                "atm_xyz": model.mesh.xyz_cell.detach().cpu(),
                "atm_st": model.mesh.surf_type.detach().cpu(),
                "atm_u_cell": u_c_s.detach().cpu(),
                "atm_v_cell": v_c_s.detach().cpu(),
                "ocn_xyz": (model.ocn_mesh if model.ocn_mesh is not None else model.mesh).xyz_cell.detach().cpu(),
                "ocn_z_c": model.ogcm.z_c.detach().cpu() if model.ogcm is not None else None,
                "ocn_wet0": model.ogcm.wet_c[0].detach().cpu() if model.ogcm is not None else None,
                "ocn_u_cell": ocn_uv[0].detach().cpu() if ocn_uv is not None else None,
                "ocn_v_cell": ocn_uv[1].detach().cpu() if ocn_uv is not None else None,
            }
        )(
            *get_atmos_cell_winds(model.mesh, model.atmos),
            get_ogcm_cell_winds(model.ocn_mesh if model.ocn_mesh is not None else model.mesh, model.ogcm)
            if model.ogcm is not None
            else None,
        ),
        "rad_cache": {
            **{
                k: v.detach().cpu()
                for k, v in model.rad_cache.items()
                if isinstance(v, torch.Tensor) and not k.startswith("_")
            },
            **{
                k: _tensor_tree_to_cpu(model.rad_cache[k])
                for k in _STATEFUL_RAD_CACHE_KEYS
                if k in model.rad_cache and model.rad_cache[k] is not None
            },
        },
        "ocn_flux_accum": (
            _tensor_tree_to_cpu(model.ocn_flux_accum)
            if getattr(model, "ocn_flux_accum", None)
            else None
        ),
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _save_ossp_weights_snapshot(
    model: AOBAState,
    path: Path,
    *,
    sim_year: int,
    mon_num: int,
    sim_date: str,
    sim_days: float,
) -> None:
    """Atomically save lightweight (~4 MB) OSSP neural weights for frozen cross-season retention audits."""
    cd = getattr(model, "crm_distill", None)
    rd = getattr(model, "rad_distill", None)
    ld = getattr(model, "lightning_distill", None)
    if ld is None and cd is None and rd is None:
        return
    if ld is not None and hasattr(ld, "sync_cpu_metrics"):
        ld.sync_cpu_metrics()
    _phys_sigs_s = _ossp_physics_signatures(model.cfg)
    _forc_sig_s = _ossp_forcing_signature(model.cfg)
    payload: dict[str, Any] = {
        "sim_year": int(sim_year),
        "mon_num": int(mon_num),
        "sim_date": str(sim_date),
        "sim_days": float(sim_days),
        "step_count": int(model.step_count),
        "co2_ppmv": float(getattr(model.cfg, "co2_ppmv", 284.3)),
        "crm_distill": (
            {
                "closure_version": int(getattr(__import__("aoba.crm_self_distill", fromlist=["CRM_DISTILL_CLOSURE_VERSION"]), "CRM_DISTILL_CLOSURE_VERSION", 59)),
                "net_state": {k: v.detach().cpu() for k, v in cd.net.state_dict().items()},
                "ema_net_state": (
                    {k: v.detach().cpu() for k, v in cd.ema_net.state_dict().items()}
                    if getattr(cd, "ema_net", None) is not None
                    else None
                ),
                "steps_seen": int(cd.steps_seen),
                "grad_updates": int(cd.grad_updates),
                "ema_loss": float(cd.ema_loss),
                "ema_val_rmse_thm": float(cd.ema_val_rmse_thm),
                "ema_val_rmse_qn": float(cd.ema_val_rmse_qn),
                "forcing_sig": _forc_sig_s,
                "physics_sig": _phys_sigs_s["crm"],
            }
            if cd is not None
            else None
        ),
        "rad_distill": (
            {
                "closure_version": int(getattr(__import__("aoba.crm_self_distill", fromlist=["RAD_CLOSURE_VERSION"]), "RAD_CLOSURE_VERSION", 5)),
                "net_state": {k: v.detach().cpu() for k, v in rd.net.state_dict().items()},
                "ema_net_state": (
                    {k: v.detach().cpu() for k, v in rd.ema_net.state_dict().items()}
                    if getattr(rd, "ema_net", None) is not None
                    else None
                ),
                "steps_seen": int(rd.steps_seen),
                "grad_updates": int(rd.grad_updates),
                "ema_loss": float(rd.ema_loss),
                "ema_val_rmse_olr": float(rd.ema_val_rmse_olr),
                "ema_val_rmse_asr": float(rd.ema_val_rmse_asr),
                "feature_version": int(getattr(rd, "feature_version", 4)),
                "forcing_sig": _forc_sig_s,
                "physics_sig": _phys_sigs_s["rad"],
            }
            if rd is not None
            else None
        ),
        "lightning_distill": (
            {
                "lgt_version": int(__import__("aoba.lightning_explicit", fromlist=["LIGHTNING_DISTILL_VERSION"]).LIGHTNING_DISTILL_VERSION),
                "net_state": {k: v.detach().cpu() for k, v in ld.net.state_dict().items()},
                "ema_net_state": (
                    {k: v.detach().cpu() for k, v in ld.ema_net.state_dict().items()}
                    if getattr(ld, "ema_net", None) is not None
                    else None
                ),
                "steps_seen": int(ld.steps_seen),
                "grad_updates": int(ld.grad_updates),
                "teacher_frac_last": float(getattr(ld, "teacher_frac_last", 1.0)),
                "ema_loss": float(ld.ema_loss),
                "ema_val_corr": float(ld.ema_val_corr),
                "act_seen": int(ld.act_seen_gpu.detach().cpu().item()) if getattr(ld, "act_seen_gpu", None) is not None else 0,
                "forcing_sig": _forc_sig_s,
                "physics_sig": _phys_sigs_s["lightning"],
            }
            if ld is not None
            else None
        ),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _interp_vertical_batch(
    z_old: torch.Tensor,
    val_old: torch.Tensor,
    z_new: torch.Tensor,
) -> torch.Tensor:
    """Vectorized 1D piecewise-linear vertical interpolation `[nz_old, N] -> [nz_new, N]`."""
    nz_old = z_old.shape[0]
    zo_t = z_old.transpose(0, 1).contiguous()   # [N, nz_old]
    vo_t = val_old.transpose(0, 1).contiguous() # [N, nz_old]
    zn_t = z_new.transpose(0, 1).contiguous()   # [N, nz_new]

    idx_hi = torch.searchsorted(zo_t, zn_t).clamp(1, nz_old - 1)
    idx_lo = idx_hi - 1
    z0 = torch.gather(zo_t, 1, idx_lo)
    z1 = torch.gather(zo_t, 1, idx_hi)
    v0 = torch.gather(vo_t, 1, idx_lo)
    v1 = torch.gather(vo_t, 1, idx_hi)
    w = ((zn_t - z0) / torch.clamp(z1 - z0, min=1.0e-3)).clamp(0.0, 1.0)
    return ((1.0 - w) * v0 + w * v1).transpose(0, 1).contiguous()


def _stratosphere_temp_extension(z_new: torch.Tensor, z_top_old: torch.Tensor, t_top_old: torch.Tensor) -> torch.Tensor:
    """Continuous U.S. Standard Atmosphere (1976) temperature extrapolation above `z_top_old`."""
    def _us76_offset(z: torch.Tensor) -> torch.Tensor:
        return torch.where(
            z <= 20000.0,
            torch.zeros_like(z),
            torch.where(
                z <= 32000.0,
                0.0010 * (z - 20000.0),
                torch.where(
                    z <= 47000.0,
                    12.0 + 0.0028 * (z - 32000.0),
                    torch.where(
                        z <= 51000.0,
                        torch.full_like(z, 54.0),
                        torch.where(
                            z <= 71000.0,
                            54.0 - 0.0028 * (z - 51000.0),
                            torch.clamp(-2.0 - 0.0020 * (z - 71000.0), min=-32.0),
                        ),
                    ),
                ),
            ),
        )

    dt_ext = _us76_offset(z_new) - _us76_offset(z_top_old)
    return torch.clamp(t_top_old + dt_ext, min=180.0, max=285.0)


def _remap_thermo_columns(
    z_old: torch.Tensor,
    rho_old: torch.Tensor,
    thm_old: torch.Tensor,
    qv_old: torch.Tensor,
    qc_old: torch.Tensor,
    qi_old: torch.Tensor,
    qp_old: torch.Tensor,
    z_new: torch.Tensor,
    *,
    rebalance_hydrostatic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hydrostatically consistent vertical remap + downward/upward extension `[nz_old, N] -> [nz_new, N]`."""
    zo = z_old.to(torch.float64)
    zn = z_new.to(torch.float64)
    p_old, _, t_old = diagnose_pressure_temperature(
        rho_old.to(torch.float64), thm_old.to(torch.float64), qv_old.to(torch.float64)
    )
    ln_p_interp = _interp_vertical_batch(zo, torch.log(torch.clamp(p_old, min=1.0e-3)), zn)
    t_interp = _interp_vertical_batch(zo, t_old, zn)
    qv_interp = torch.clamp(_interp_vertical_batch(zo, qv_old.to(torch.float64), zn), min=1.0e-7)
    qc_interp = torch.clamp(_interp_vertical_batch(zo, qc_old.to(torch.float64), zn), min=0.0)
    qi_interp = torch.clamp(_interp_vertical_batch(zo, qi_old.to(torch.float64), zn), min=0.0)
    qp_interp = torch.clamp(_interp_vertical_batch(zo, qp_old.to(torch.float64), zn), min=0.0)

    z_bot_old = zo[0:1].expand_as(zn)
    z_top_old = zo[-1:].expand_as(zn)
    below = zn < z_bot_old
    above = zn > z_top_old

    # Standard 6.5 K/km tropospheric lapse extension below coarse terrain (prevents valley shockwaves on AG4->AG6)
    t_below = torch.clamp(t_old[0:1].expand_as(zn) + 0.0065 * (z_bot_old - zn), min=180.0, max=330.0)
    t_new = torch.where(below, t_below, t_interp)
    t_new = torch.where(above, _stratosphere_temp_extension(zn, z_top_old, t_old[-1:].expand_as(zn)), t_new)

    qv_top_dry = torch.clamp(qv_old[-1:].to(torch.float64), min=1.0e-7, max=4.0e-6).expand_as(zn)
    qv_new = torch.where(above, qv_top_dry, qv_interp)
    qc_new = torch.where(above | below, torch.zeros_like(qc_interp), qc_interp)
    qi_new = torch.where(above | below, torch.zeros_like(qi_interp), qi_interp)
    qp_new = torch.where(above | below, torch.zeros_like(qp_interp), qp_interp)
    qn_new = qv_new + qc_new + qi_new

    p_new = torch.exp(ln_p_interp)
    nz_new = zn.shape[0]
    tv_new = t_new * (1.0 + (C.RV_OVER_RD - 1.0) * qv_new)

    # 1. Integrate hydrostatically DOWNWARD into valleys below z_bot_old (critical for AG4 -> AG6 mountain slopes!)
    for k in range(nz_new - 2, -1, -1):
        bl_k = below[k]
        if bl_k.any():
            dz_k = torch.clamp(zn[k + 1] - zn[k], min=1.0)
            tv_mid = 0.5 * (tv_new[k] + tv_new[k + 1])
            p_hyd_dn = p_new[k + 1] * torch.exp(C.GRAVITY * dz_k / (C.R_D * tv_mid))
            p_new[k] = torch.where(bl_k, torch.clamp(p_hyd_dn, min=1.0e-3, max=1.15e5), p_new[k])

    # 2. Integrate hydrostatically UPWARD above z_top_old (or full-column discrete balance on horizontal grid change)
    q_tot_new = qn_new + qp_new
    for k in range(1, nz_new):
        do_k = torch.ones_like(above[k]) if rebalance_hydrostatic else above[k]
        if do_k.any():
            dz_k = torch.clamp(zn[k] - zn[k - 1], min=1.0)
            tv_mid = 0.5 * (tv_new[k - 1] + tv_new[k])
            p_hyd = p_new[k - 1] * torch.exp(-C.GRAVITY * dz_k / (C.R_D * tv_mid))
            if rebalance_hydrostatic:
                # Exact discrete trapezoidal balance matching step_scvt_rk3_hevi (eliminates 5% top-layer shock)
                rho_below = p_new[k - 1] / (C.R_D * t_new[k - 1] * (1.0 + C.RV_OVER_RD * qv_new[k - 1]))
                rtot_below = rho_below * (1.0 + q_tot_new[k - 1])
                fac_k = (1.0 + q_tot_new[k]) / (C.R_D * t_new[k] * (1.0 + C.RV_OVER_RD * qv_new[k]))
                p_lin = (p_new[k - 1] - 0.5 * dz_k * C.GRAVITY * rtot_below) / (1.0 + 0.5 * dz_k * C.GRAVITY * fac_k)
                p_hyd = torch.where(p_lin > 0.1 * p_new[k - 1], p_lin, p_hyd)
            p_new[k] = torch.where(do_k, torch.clamp(p_hyd, min=1.0e-3), p_new[k])

    rho_new = p_new / (C.R_D * t_new * (1.0 + C.RV_OVER_RD * qv_new))
    thm_new = (C.P_REF / (C.R_D * rho_new)) * torch.pow(p_new / C.P_REF, 1.0 / C.GAMMA_D)
    return (
        rho_new.to(rho_old.dtype),
        thm_new.to(thm_old.dtype),
        qn_new.to(qv_old.dtype),
        qp_new.to(qp_old.dtype),
        qv_new.to(qv_old.dtype),
        qc_new.to(qc_old.dtype),
        qi_new.to(qi_old.dtype),
    )


def _infer_glevel_from_ncells(n_cells: int) -> int:
    """Recover icosahedral grid level `g` from `n_cells = 10 * 4^g + 2`."""
    ratio = max((int(n_cells) - 2) / 10.0, 1.0)
    return max(int(round(math.log(ratio) / math.log(4.0))), 0)


def _build_surface_aware_remap_idx(
    xyz_old: torch.Tensor,
    st_old: torch.Tensor | None,
    xyz_new: torch.Tensor,
    st_new: torch.Tensor | None,
) -> torch.Tensor:
    """Nearest-neighbor spherical remap index matching surface class (ocean/land/ice) when available."""
    from scipy.spatial import cKDTree

    xo = xyz_old.detach().cpu().numpy().astype(np.float64)
    xn = xyz_new.detach().cpu().numpy().astype(np.float64)
    tree_all = cKDTree(xo)
    _, idx_all = tree_all.query(xn, k=1)
    idx_out = np.asarray(idx_all, dtype=np.int64)

    if st_old is None or st_new is None:
        return torch.from_numpy(idx_out)

    sto = st_old.detach().cpu().numpy().astype(np.int64)
    stn = st_new.detach().cpu().numpy().astype(np.int64)
    for cls in (0, 1, 2):
        tgt_mask = stn == cls
        if not np.any(tgt_mask):
            continue
        src_ids = np.nonzero(sto == cls)[0]
        if src_ids.size == 0 and cls == 2:
            # Fallback: ice-sheet cells inherit from land cells if old grid had no ice sheets
            src_ids = np.nonzero(sto == 1)[0]
        if src_ids.size == 0:
            continue
        sub_tree = cKDTree(xo[src_ids])
        _, local_nn = sub_tree.query(xn[tgt_mask], k=1)
        idx_out[tgt_mask] = src_ids[local_nn]
    return torch.from_numpy(idx_out)


def _build_same_res_edge_perm(
    old_xyz_cell: torch.Tensor,
    new_mesh: Any,
    cell_perm_idx: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Reconstruct exact `(c0 < c1)` edge permutation and orientation sign between two orderings of the same SCVT cells."""
    from scipy.spatial import ConvexHull

    xyz_old = old_xyz_cell.detach().cpu().numpy().astype(np.float64)
    nc = int(xyz_old.shape[0])
    ne = int(new_mesh.n_edges)
    hull = ConvexHull(xyz_old)
    tris_old = hull.simplices.astype(np.int64)
    if int(tris_old.shape[0]) * 3 != 2 * ne:
        return None, None
    raw_a = tris_old[:, [0, 1, 2]].ravel()
    raw_b = tris_old[:, [1, 2, 0]].ravel()
    raw_v = np.repeat(np.arange(int(tris_old.shape[0]), dtype=np.int64), 3)
    c_lo = np.minimum(raw_a, raw_b)
    c_hi = np.maximum(raw_a, raw_b)
    ord_e = np.lexsort((raw_v, c_hi, c_lo))
    c0_old = c_lo[ord_e].reshape(ne, 2)[:, 0]
    c1_old = c_hi[ord_e].reshape(ne, 2)[:, 0]
    key_old = c0_old * nc + c1_old

    perm_np = cell_perm_idx.detach().cpu().numpy().astype(np.int64)
    ce_new = new_mesh.cells_on_edge.detach().cpu().numpy().astype(np.int64)
    old_a = perm_np[ce_new[:, 0]]
    old_b = perm_np[ce_new[:, 1]]
    q_lo = np.minimum(old_a, old_b)
    q_hi = np.maximum(old_a, old_b)
    q_key = q_lo * nc + q_hi
    e_idx = np.searchsorted(key_old, q_key)
    valid = (e_idx < ne) & (key_old[np.minimum(e_idx, max(ne - 1, 0))] == q_key)
    if not bool(np.all(valid)):
        return None, None
    e_sgn = np.where(old_a < old_b, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(e_idx.astype(np.int64)), torch.from_numpy(e_sgn)


def _compute_zarr_mesh_alignment(
    mesh_zarr: Path,
    model: AOBAState,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `(atm_idx, ocn_idx)` mapping `model` cells onto an existing `out_root/mesh.zarr` order when permuted."""
    if not mesh_zarr.exists():
        return None, None
    try:
        import xarray as xr
        from scipy.spatial import cKDTree

        with xr.open_zarr(mesh_zarr, consolidated=False, decode_times=False) as ds_m:
            atm_idx: np.ndarray | None = None
            ocn_idx: np.ndarray | None = None
            if "lat_cell" in ds_m and "lon_cell" in ds_m and int(ds_m.sizes.get("n_cell", -1)) == int(model.mesh.n_cells):
                lat_r = np.deg2rad(np.asarray(ds_m["lat_cell"].values, dtype=np.float64))
                lon_r = np.deg2rad(np.asarray(ds_m["lon_cell"].values, dtype=np.float64))
                xyz_z = np.column_stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)])
                xyz_m = model.mesh.xyz_cell.detach().cpu().numpy().astype(np.float64)
                if float(np.max(np.abs(xyz_z - xyz_m))) > 1.0e-4:
                    _, nn = cKDTree(xyz_m).query(xyz_z, k=1)
                    nn = np.asarray(nn, dtype=np.int64)
                    if int(np.unique(nn).size) == int(model.mesh.n_cells):
                        atm_idx = nn
            if model.ocn_mesh is not None and "lat_cell_ocn" in ds_m and "lon_cell_ocn" in ds_m:
                n_ocn = int(model.ocn_mesh.n_cells)
                if int(ds_m.sizes.get("n_cell_ocn", -1)) == n_ocn:
                    lat_or = np.deg2rad(np.asarray(ds_m["lat_cell_ocn"].values, dtype=np.float64))
                    lon_or = np.deg2rad(np.asarray(ds_m["lon_cell_ocn"].values, dtype=np.float64))
                    xyz_oz = np.column_stack([np.cos(lat_or) * np.cos(lon_or), np.cos(lat_or) * np.sin(lon_or), np.sin(lat_or)])
                    xyz_om = model.ocn_mesh.xyz_cell.detach().cpu().numpy().astype(np.float64)
                    if float(np.max(np.abs(xyz_oz - xyz_om))) > 1.0e-4:
                        _, onn = cKDTree(xyz_om).query(xyz_oz, k=1)
                        onn = np.asarray(onn, dtype=np.int64)
                        if int(np.unique(onn).size) == n_ocn:
                            ocn_idx = onn
            return atm_idx, ocn_idx
    except Exception:
        return None, None


def _align_ds_to_root_mesh(
    ds: Any,
    atm_idx: np.ndarray | None,
    ocn_idx: np.ndarray | None,
) -> Any:
    """Re-index `n_cell` / `n_cell_ocn` onto an existing `out_root/mesh.zarr` cell ordering when needed."""
    sel: dict[str, np.ndarray] = {}
    if atm_idx is not None and "n_cell" in ds.dims and int(ds.sizes["n_cell"]) == int(atm_idx.shape[0]):
        sel["n_cell"] = atm_idx
    if ocn_idx is not None and "n_cell_ocn" in ds.dims and int(ds.sizes["n_cell_ocn"]) == int(ocn_idx.shape[0]):
        sel["n_cell_ocn"] = ocn_idx
    return ds.isel(**sel) if sel else ds


def _permute_mid_accumulators(
    resume_m_sums: dict[str, torch.Tensor],
    resume_mon_esm_sums: dict[str, torch.Tensor],
    cmip7_acc: Any,
    *,
    atm_perm: torch.Tensor | None,
    ocn_perm: torch.Tensor | None,
    nc_atm: int,
    nc_ocn: int,
) -> None:
    """Permute mid-month accumulated diagnostic sums across same-resolution `v3 -> v4` mesh transitions."""
    if atm_perm is None and ocn_perm is None:
        return

    def _perm_t(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            return t
        last = int(t.shape[-1])
        idx: torch.Tensor | None = None
        if ocn_perm is not None and nc_ocn != nc_atm and last == nc_ocn:
            idx = ocn_perm
        elif atm_perm is not None and last == nc_atm:
            idx = atm_perm
        elif ocn_perm is not None and last == nc_ocn:
            idx = ocn_perm
        if idx is None:
            return t
        return t.index_select(t.ndim - 1, idx.to(device=t.device))

    for d in (resume_m_sums, resume_mon_esm_sums):
        for k in list(d.keys()):
            if isinstance(d[k], torch.Tensor):
                d[k] = _perm_t(d[k])
    if cmip7_acc is not None and atm_perm is not None:
        from aoba.cmip7_diag import CMIP7_META

        for d in (cmip7_acc.sums, cmip7_acc.counts):
            for k in list(d.keys()):
                t = d[k]
                if not isinstance(t, torch.Tensor) or t.ndim == 0:
                    continue
                last = int(t.shape[-1])
                is_ocn_k = CMIP7_META.get(k, ("", "", "", "", ""))[4] in ("ocean", "seaIce")
                idx = ocn_perm if (is_ocn_k and ocn_perm is not None and last == nc_ocn) else (atm_perm if last == nc_atm else None)
                if idx is not None:
                    d[k] = t.index_select(t.ndim - 1, idx.to(device=t.device))
        for attr in ("day_tas_max", "day_tas_min", "tasmax_sum", "tasmin_sum"):
            tv = getattr(cmip7_acc, attr, None)
            if isinstance(tv, torch.Tensor) and int(tv.shape[-1]) == nc_atm:
                setattr(cmip7_acc, attr, tv.index_select(tv.ndim - 1, atm_perm.to(device=tv.device)))


def _build_wet_ocean_remap_idx(
    xyz_old: torch.Tensor,
    wet0_old: torch.Tensor | None,
    xyz_new: torch.Tensor,
) -> torch.Tensor:
    """Nearest wet-ocean-column spherical remap index `[n_cells_new]`."""
    from scipy.spatial import cKDTree

    xo = xyz_old.detach().cpu().numpy().astype(np.float64)
    xn = xyz_new.detach().cpu().numpy().astype(np.float64)
    if wet0_old is not None:
        wet_ids = np.nonzero(wet0_old.detach().cpu().numpy() > 0.5)[0]
        if wet_ids.size > 0:
            tree_w = cKDTree(xo[wet_ids])
            _, local_nn = tree_w.query(xn, k=1)
            return torch.from_numpy(wet_ids[local_nn].astype(np.int64))
    tree_all = cKDTree(xo)
    _, idx_all = tree_all.query(xn, k=1)
    return torch.from_numpy(np.asarray(idx_all, dtype=np.int64))


def _forward_fill_wet_downward(val: torch.Tensor, wet: torch.Tensor) -> torch.Tensor:
    """Propagate deepest wet-layer ocean values downward into dry bathymetry cells `[nz, N]`."""
    out = val.clone()
    nz = int(out.shape[0])
    for k in range(1, nz):
        dry = wet[k] <= 0.5
        out[k] = torch.where(dry, out[k - 1], out[k])
    return out


def _remap_ocean_3d_field(
    val_old: torch.Tensor,
    wet_old: torch.Tensor,
    z_old: torch.Tensor,
    z_new: torch.Tensor,
    og_h_idx: torch.Tensor | None,
    wet_new: torch.Tensor,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> torch.Tensor:
    """Horizontally + vertically remap a 3D OGCM tracer `[nz_old, nc_old] -> [nz_new, nc_new]`."""
    v = val_old.cpu()
    w = wet_old.cpu()
    if og_h_idx is not None:
        v = v.index_select(1, og_h_idx)
        w = w.index_select(1, og_h_idx)
    v_fill = _forward_fill_wet_downward(v, w)
    nc_new = int(v_fill.shape[1])
    zo_2d = z_old.cpu().unsqueeze(1).expand(-1, nc_new).contiguous()
    zn_2d = z_new.cpu().unsqueeze(1).expand(-1, nc_new).contiguous()
    v_new = _interp_vertical_batch(zo_2d, v_fill, zn_2d)
    if vmin is not None or vmax is not None:
        v_new = torch.clamp(v_new, min=vmin, max=vmax)
    return v_new * (wet_new.cpu() > 0.5).to(v_new.dtype)


def _load_restart_into_model(model: AOBAState, path: Path, device: torch.device) -> dict[str, Any]:
    """Restore prognostic tensors with universal cross-grid remapping across `(glevel, nz, z_top, crm_nx/ny, ocean_glevel, ocean_nz)`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.sim_time_sec = float(ckpt["sim_time_sec"])
    model.step_count = int(ckpt["step_count"])

    ck_atmos = ckpt["atmos"]
    ck_crm = ckpt["crm"]
    mesh_coords = ckpt.get("mesh_coords") or {}

    nz_old = int(ck_atmos.rho_d.shape[0])
    nz_new = int(model.atmos.rho_d.shape[0])
    nc_old = int(ck_atmos.rho_d.shape[1])
    nc_new = int(model.atmos.rho_d.shape[1])
    _, _, ny_old, nx_old = ck_crm.rho_d.shape
    _, _, ny_new, nx_new = model.crm.rho_d.shape
    n_sub_old = int(ny_old * nx_old)
    n_sub_new = int(ny_new * nx_new)

    z_top_old_val = float(ck_atmos.z_w[-1].mean().item())
    z_top_new_val = float(model.atmos.z_w[-1].mean().item())
    old_atm_xyz: torch.Tensor | None = mesh_coords.get("atm_xyz")
    _atm_xyz_perm = (
        isinstance(old_atm_xyz, torch.Tensor)
        and int(old_atm_xyz.shape[0]) == nc_new
        and float((old_atm_xyz.cpu() - model.mesh.xyz_cell.cpu()).abs().max().item()) > 1.0e-4
    )
    is_same_res_atm_perm = (nc_old == nc_new) and _atm_xyz_perm
    needs_hremap = (nc_old != nc_new) or _atm_xyz_perm
    needs_subremap = (ny_old != ny_new) or (nx_old != nx_new)
    if nz_old == nz_new:
        _h_agl_old = (ck_atmos.z_c - ck_atmos.z_w[:1]).mean(dim=1).cpu()
        _h_agl_new = (model.atmos.z_c - model.atmos.z_w[:1]).mean(dim=1).cpu()
        _vgrid_prof_diff = float((_h_agl_old - _h_agl_new).abs().max().item())
    else:
        _vgrid_prof_diff = float("inf")
    needs_vremap = (nz_old != nz_new) or (abs(z_top_old_val - z_top_new_val) > 50.0) or (_vgrid_prof_diff > 50.0)
    needs_atm_remap = needs_hremap or needs_vremap or needs_subremap

    # Build spherical remap index (exact 1-to-1 bijection on same-res SFC permutation; surface-aware NN otherwise)
    atm_h_idx: torch.Tensor | None = None
    inv_atm_h_idx: torch.Tensor | None = None
    old_atm_st: torch.Tensor | None = mesh_coords.get("atm_st")
    if old_atm_st is None and isinstance(ckpt.get("sfc"), dict):
        old_atm_st = ckpt["sfc"].get("surf_type")
    if old_atm_st is None and isinstance(ckpt.get("mesh_dynamic"), dict):
        old_atm_st = ckpt["mesh_dynamic"].get("surf_type")

    old_atm_mesh_rebuilt = None
    if needs_hremap:
        if old_atm_xyz is None:
            from aoba.scvt_mesh import build_scvt_mesh

            g_old = _infer_glevel_from_ncells(nc_old)
            old_atm_mesh_rebuilt = build_scvt_mesh(g_old, use_earth2014=False, device=torch.device("cpu"))
            old_atm_xyz = old_atm_mesh_rebuilt.xyz_cell.cpu()
        if is_same_res_atm_perm:
            from scipy.spatial import cKDTree

            _, _perm_nn = cKDTree(old_atm_xyz.detach().cpu().numpy().astype(np.float64)).query(
                model.mesh.xyz_cell.detach().cpu().numpy().astype(np.float64), k=1
            )
            atm_h_idx = torch.from_numpy(np.asarray(_perm_nn, dtype=np.int64))
            if int(torch.unique(atm_h_idx).numel()) == nc_new:
                inv_atm_h_idx = torch.empty_like(atm_h_idx)
                inv_atm_h_idx[atm_h_idx] = torch.arange(nc_new, dtype=torch.int64)
        if atm_h_idx is None:
            atm_h_idx = _build_surface_aware_remap_idx(
                old_atm_xyz, old_atm_st, model.mesh.xyz_cell.cpu(), model.mesh.surf_type.cpu()
            )

    if not needs_atm_remap:
        for k, v in ck_atmos.__dict__.items():
            setattr(model.atmos, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
        ensure_atmos_grid_state(model.mesh, model.atmos, getattr(model.cfg, "atmos_grid_mode", "c"))
        for k, v in ck_crm.__dict__.items():
            setattr(model.crm, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
        model.rad_cache = {
            **{
                k: v.to(device=device)
                for k, v in ckpt["rad_cache"].items()
                if isinstance(v, torch.Tensor) and not k.startswith("_")
            },
            **{
                k: _tensor_tree_to_device(ckpt["rad_cache"][k], device)
                for k in _STATEFUL_RAD_CACHE_KEYS
                if k in ckpt["rad_cache"] and ckpt["rad_cache"][k] is not None
            },
        }
        if ckpt.get("ocn_flux_accum") is not None and not needs_hremap:
            model.ocn_flux_accum = _tensor_tree_to_device(ckpt["ocn_flux_accum"], device)
            _l_dev = (model.ocn_mesh if model.ocn_mesh is not None else model.mesh).area_cell.device
            if isinstance(model.ocn_flux_accum.get("langmuir"), torch.Tensor):
                model.ocn_flux_accum["langmuir"] = model.ocn_flux_accum["langmuir"].to(device=_l_dev)
        else:
            model.ocn_flux_accum.clear()
            model.ocn_flux_accum["count"] = 0
    else:
        print(
            f"  [Universal Grid Remap] Seamlessly connecting restart "
            f"(nc={nc_old}, nz={nz_old}, top={z_top_old_val/1000:.1f} km, crm={ny_old}x{nx_old}) "
            f"-> active grid (nc={nc_new}, nz={nz_new}, top={z_top_new_val/1000:.1f} km, crm={ny_new}x{nx_new})...",
            flush=True,
        )
        z_old_c = ck_atmos.z_c.cpu()
        z_new_c = model.atmos.z_c.cpu()
        z_old_w = ck_atmos.z_w.cpu()
        z_new_w = model.atmos.z_w.cpu()

        def _h_atm(t: torch.Tensor) -> torch.Tensor:
            t_cpu = t.cpu()
            return t_cpu.index_select(1, atm_h_idx) if atm_h_idx is not None else t_cpu

        z_old_c_h = _h_atm(z_old_c)
        z_old_w_h = _h_atm(z_old_w)

        # 1. Host thermodynamics (hydrostatic remap + downward/upward extension; full rebalance on horizontal change)
        rho_n, thm_n, qn_n, qp_n, qv_n, qc_n, qi_n = _remap_thermo_columns(
            z_old_c_h,
            _h_atm(ck_atmos.rho_d),
            _h_atm(ck_atmos.theta_m),
            _h_atm(ck_atmos.q_v),
            _h_atm(ck_atmos.q_c),
            _h_atm(ck_atmos.q_i),
            _h_atm(ck_atmos.q_p),
            z_new_c,
            rebalance_hydrostatic=bool(needs_hremap),
        )
        model.atmos.rho_d = rho_n.to(device=device)
        model.atmos.theta_m = thm_n.to(device=device)
        model.atmos.q_n = qn_n.to(device=device)
        model.atmos.q_v = qv_n.to(device=device)
        model.atmos.q_c = qc_n.to(device=device)
        model.atmos.q_i = qi_n.to(device=device)
        _atm_mp = str(model.cfg.microphysics_scheme)
        if _atm_mp == "six_class_2m" and all(hasattr(model.atmos, _pf) for _pf in ("q_r", "q_s", "q_g")):
            for _pf in ("q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
                _ov = getattr(ck_atmos, _pf, None)
                if isinstance(_ov, torch.Tensor):
                    _rm = torch.clamp(_interp_vertical_batch(z_old_c_h, _h_atm(_ov), z_new_c), min=0.0)
                    _rm = torch.where(z_new_c > z_old_c_h[-1:], torch.zeros_like(_rm), _rm)
                    setattr(model.atmos, _pf, _rm.to(device=device))
                elif getattr(model.atmos, _pf, None) is not None:
                    setattr(model.atmos, _pf, torch.zeros((nz_new, nc_new), device=device, dtype=rho_n.dtype))
            model.atmos.q_p = model.atmos.q_r + model.atmos.q_s + model.atmos.q_g
        else:
            model.atmos.q_p = torch.zeros_like(qp_n, device=device) if needs_vremap else qp_n.to(device=device)

        # Host winds (`u_edge` and optional 3D tangent `u_xyz`): direct vertical remap or cell-vector remap
        target_atm_mode = normalize_atmos_grid_mode(getattr(model.cfg, "atmos_grid_mode", "c"))
        if not needs_hremap:
            if needs_vremap:
                c0 = model.mesh.cells_on_edge[:, 0].cpu()
                c1 = model.mesh.cells_on_edge[:, 1].cpu()
                ze_old = 0.5 * (z_old_c[:, c0] + z_old_c[:, c1])
                ze_new = 0.5 * (z_new_c[:, c0] + z_new_c[:, c1])
                ue_interp = _interp_vertical_batch(ze_old, ck_atmos.u_edge.cpu(), ze_new)
                taper_e = torch.exp(-torch.clamp(ze_new - ze_old[-1:], min=0.0) / 12000.0)
                model.atmos.u_edge = (ue_interp * taper_e).to(device=device)
                if getattr(ck_atmos, "u_xyz", None) is not None and target_atm_mode in ("a", "ac"):
                    taper_c = torch.exp(-torch.clamp(z_new_c - z_old_c[-1:], min=0.0) / 12000.0)
                    ux_old = ck_atmos.u_xyz.cpu()
                    ux_new = torch.stack(
                        [_interp_vertical_batch(z_old_c, ux_old[d], z_new_c) * taper_c for d in range(3)],
                        dim=0,
                    ).to(device=device)
                    model.atmos.u_xyz = project_tangent_xyz(model.mesh, ux_new)
                else:
                    model.atmos.u_xyz = None
            else:
                model.atmos.u_edge = ck_atmos.u_edge.to(device=device)
                if getattr(ck_atmos, "u_xyz", None) is not None and target_atm_mode in ("a", "ac"):
                    model.atmos.u_xyz = ck_atmos.u_xyz.to(device=device)
                else:
                    model.atmos.u_xyz = None
        else:
            _atm_edge_perm_done = False
            if is_same_res_atm_perm and not needs_vremap and old_atm_xyz is not None and atm_h_idx is not None:
                atm_e_idx, atm_e_sgn = _build_same_res_edge_perm(old_atm_xyz, model.mesh, atm_h_idx)
                if (
                    atm_e_idx is not None
                    and atm_e_sgn is not None
                    and int(ck_atmos.u_edge.shape[0]) == nz_new
                    and int(ck_atmos.u_edge.shape[1]) == int(model.mesh.n_edges)
                ):
                    model.atmos.u_edge = (
                        ck_atmos.u_edge.cpu().index_select(1, atm_e_idx) * atm_e_sgn.unsqueeze(0)
                    ).to(device=device, dtype=ck_atmos.u_edge.dtype)
                    if (
                        getattr(ck_atmos, "u_xyz", None) is not None
                        and target_atm_mode in ("a", "ac")
                        and int(ck_atmos.u_xyz.shape[2]) == nc_new
                    ):
                        model.atmos.u_xyz = project_tangent_xyz(
                            model.mesh,
                            ck_atmos.u_xyz.cpu().index_select(2, atm_h_idx).to(device=device),
                        )
                    else:
                        model.atmos.u_xyz = None
                    _atm_edge_perm_done = True
            if not _atm_edge_perm_done:
                from aoba.scvt_mesh import build_scvt_mesh, project_cell_vectors_to_edges, reconstruct_cell_winds

                u_c_old = mesh_coords.get("atm_u_cell")
                v_c_old = mesh_coords.get("atm_v_cell")
                if u_c_old is None or v_c_old is None:
                    if old_atm_mesh_rebuilt is None:
                        g_old = _infer_glevel_from_ncells(nc_old)
                        old_atm_mesh_rebuilt = build_scvt_mesh(g_old, use_earth2014=False, device=torch.device("cpu"))
                    u_c_old, v_c_old = get_atmos_cell_winds(old_atm_mesh_rebuilt, ck_atmos)
                u_c_h = u_c_old.cpu().index_select(1, atm_h_idx)
                v_c_h = v_c_old.cpu().index_select(1, atm_h_idx)
                taper_c = torch.exp(-torch.clamp(z_new_c - z_old_c_h[-1:], min=0.0) / 12000.0)
                u_c_new = (_interp_vertical_batch(z_old_c_h, u_c_h, z_new_c) * taper_c).to(device=device)
                v_c_new = (_interp_vertical_batch(z_old_c_h, v_c_h, z_new_c) * taper_c).to(device=device)
                model.atmos.u_edge = project_cell_vectors_to_edges(model.mesh, u_c_new, v_c_new)
                if target_atm_mode in ("a", "ac"):
                    model.atmos.u_xyz = cell_winds_to_xyz(model.mesh, u_c_new, v_c_new)
                else:
                    model.atmos.u_xyz = None
        ensure_atmos_grid_state(model.mesh, model.atmos, target_atm_mode)

        if is_same_res_atm_perm and not needs_vremap:
            model.atmos.w = _h_atm(ck_atmos.w).to(device=device)
        elif needs_hremap:
            model.atmos.w = torch.zeros_like(model.atmos.w)
        else:
            w_interp = _interp_vertical_batch(z_old_w_h, _h_atm(ck_atmos.w), z_new_w)
            model.atmos.w = torch.where(z_new_w > z_old_w_h[-1:], torch.zeros_like(w_interp), w_interp).to(device=device)
        if getattr(ck_atmos, "q_dust_fine", None) is not None and getattr(ck_atmos, "q_dust_coarse", None) is not None:
            qdf_i = torch.clamp(_interp_vertical_batch(z_old_c_h, _h_atm(ck_atmos.q_dust_fine), z_new_c), min=0.0)
            qdc_i = torch.clamp(_interp_vertical_batch(z_old_c_h, _h_atm(ck_atmos.q_dust_coarse), z_new_c), min=0.0)
            model.atmos.q_dust_fine = torch.where(z_new_c > z_old_c_h[-1:], torch.zeros_like(qdf_i), qdf_i).to(device=device)
            model.atmos.q_dust_coarse = torch.where(z_new_c > z_old_c_h[-1:], torch.zeros_like(qdc_i), qdc_i).to(device=device)
            model.atmos.q_dust = model.atmos.q_dust_fine + model.atmos.q_dust_coarse
        elif getattr(ck_atmos, "q_dust", None) is not None:
            from aoba.dust import DUST_LEGACY_RESTART_FINE_FRAC

            qd_i = torch.clamp(_interp_vertical_batch(z_old_c_h, _h_atm(ck_atmos.q_dust), z_new_c), min=0.0)
            qd_m = torch.where(z_new_c > z_old_c_h[-1:], torch.zeros_like(qd_i), qd_i).to(device=device)
            model.atmos.q_dust = qd_m
            model.atmos.q_dust_fine = qd_m * DUST_LEGACY_RESTART_FINE_FRAC
            model.atmos.q_dust_coarse = qd_m * (1.0 - DUST_LEGACY_RESTART_FINE_FRAC)

        # 2. Embedded CRM columns [nz_old, nc_old, ny_old, nx_old] -> [nz_new, nc_new, ny_new, nx_new]
        m_sub_new = nc_new * n_sub_new
        s_idx = torch.arange(n_sub_new, dtype=torch.long) % max(n_sub_old, 1)

        def _hs_crm(t: torch.Tensor) -> torch.Tensor:
            # t: [nz_in, nc_old, ny_old, nx_old] -> [nz_in, nc_new * n_sub_new]
            t_flat = t.cpu().reshape(t.shape[0], nc_old, n_sub_old)
            if atm_h_idx is not None:
                t_flat = t_flat.index_select(1, atm_h_idx)
            if n_sub_new == 1 and n_sub_old > 1:
                t_flat = t_flat.mean(dim=2, keepdim=True)
            elif n_sub_new != n_sub_old:
                t_flat = t_flat.index_select(2, s_idx)
            return t_flat.reshape(t.shape[0], m_sub_new).contiguous()

        zo_sub = z_old_c_h.unsqueeze(-1).expand(nz_old, nc_new, n_sub_new).reshape(nz_old, m_sub_new)
        zn_sub = z_new_c.unsqueeze(-1).expand(nz_new, nc_new, n_sub_new).reshape(nz_new, m_sub_new)
        zow_sub = z_old_w_h.unsqueeze(-1).expand(nz_old + 1, nc_new, n_sub_new).reshape(nz_old + 1, m_sub_new)
        znw_sub = z_new_w.unsqueeze(-1).expand(nz_new + 1, nc_new, n_sub_new).reshape(nz_new + 1, m_sub_new)

        c_rho, c_thm, c_qn, c_qp, c_qv, c_qc, c_qi = _remap_thermo_columns(
            zo_sub,
            _hs_crm(ck_crm.rho_d),
            _hs_crm(ck_crm.theta_m),
            _hs_crm(ck_crm.q_v),
            _hs_crm(ck_crm.q_c),
            _hs_crm(ck_crm.q_i),
            _hs_crm(ck_crm.q_p),
            zn_sub,
            rebalance_hydrostatic=bool(needs_hremap),
        )
        taper_sub = torch.exp(-torch.clamp(zn_sub - zo_sub[-1:], min=0.0) / 12000.0)
        c_u = _interp_vertical_batch(zo_sub, _hs_crm(ck_crm.u), zn_sub) * taper_sub
        c_v = _interp_vertical_batch(zo_sub, _hs_crm(ck_crm.v), zn_sub) * taper_sub
        if is_same_res_atm_perm and not needs_vremap and not needs_subremap:
            c_w = _hs_crm(ck_crm.w)
        elif needs_hremap:
            c_w = torch.zeros_like(znw_sub, dtype=ck_crm.w.dtype)
        else:
            c_w_i = _interp_vertical_batch(zow_sub, _hs_crm(ck_crm.w), znw_sub)
            c_w = torch.where(znw_sub > zow_sub[-1:], torch.zeros_like(c_w_i), c_w_i)
        c_qke_i = _interp_vertical_batch(zo_sub, _hs_crm(ck_crm.qke), zn_sub)
        c_qke = torch.where(zn_sub > zo_sub[-1:], torch.full_like(c_qke_i, 2.0e-4), torch.clamp(c_qke_i, min=2.0e-4))

        sh4 = (nz_new, nc_new, ny_new, nx_new)
        model.crm.rho_d = c_rho.reshape(sh4).to(device=device)
        model.crm.theta_m = c_thm.reshape(sh4).to(device=device)
        model.crm.q_n = c_qn.reshape(sh4).to(device=device)
        model.crm.q_v = c_qv.reshape(sh4).to(device=device)
        model.crm.q_c = c_qc.reshape(sh4).to(device=device)
        model.crm.q_i = c_qi.reshape(sh4).to(device=device)
        model.crm.u = c_u.reshape(sh4).to(device=device)
        model.crm.v = c_v.reshape(sh4).to(device=device)
        model.crm.w = c_w.reshape(nz_new + 1, nc_new, ny_new, nx_new).to(device=device)
        model.crm.qke = c_qke.reshape(sh4).to(device=device)
        _mp_scheme = str(model.cfg.microphysics_scheme)
        _keep_opt = (
            {"n_c", "n_i"} if _mp_scheme == "two_moment"
            else ({"n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"} if _mp_scheme == "six_class_2m" else set())
        )
        _precip_opt = {"q_r", "q_s", "q_g", "n_r", "n_s", "n_g"}
        for opt_field in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
            old_val = getattr(ck_crm, opt_field, None)
            if isinstance(old_val, torch.Tensor) and (opt_field in _keep_opt or getattr(model.crm, opt_field, None) is not None):
                rm = torch.clamp(_interp_vertical_batch(zo_sub, _hs_crm(old_val), zn_sub), min=0.0)
                rm = torch.where(zn_sub > zo_sub[-1:], torch.zeros_like(rm), rm)
                setattr(model.crm, opt_field, rm.reshape(sh4).to(device=device))
            elif opt_field in _keep_opt or getattr(model.crm, opt_field, None) is not None:
                setattr(model.crm, opt_field, torch.zeros(sh4, device=device, dtype=model.crm.rho_d.dtype))
            else:
                setattr(model.crm, opt_field, None)
        if _mp_scheme == "six_class_2m" and model.crm.q_r is not None and model.crm.q_s is not None and model.crm.q_g is not None:
            model.crm.q_p = model.crm.q_r + model.crm.q_s + model.crm.q_g
        else:
            model.crm.q_p = torch.zeros(sh4, device=device, dtype=c_qp.dtype) if needs_vremap else c_qp.reshape(sh4).to(device=device)

        # Force fresh radiation evaluation on the first step with the remapped grid,
        # while preserving stateful flux/wave/calving accumulators (remapping cell arrays if needed)
        _ck_rc = ckpt.get("rad_cache") or {}
        if needs_hremap:
            def _remap_rc_obj(obj: Any) -> Any:
                if isinstance(obj, torch.Tensor):
                    if obj.ndim >= 1 and int(obj.shape[-1]) == nc_old:
                        return _remap_horizontal_tensor(obj.cpu(), atm_h_idx, nc_old).to(device=device)
                    return obj.to(device=device)
                if isinstance(obj, dict):
                    return {rk: _remap_rc_obj(rv) for rk, rv in obj.items()}
                if isinstance(obj, tuple):
                    return tuple(_remap_rc_obj(rv) for rv in obj)
                if isinstance(obj, list):
                    return [_remap_rc_obj(rv) for rv in obj]
                return obj
            model.rad_cache = {
                k: _remap_rc_obj(_ck_rc[k])
                for k in _STATEFUL_RAD_CACHE_KEYS
                if k in _ck_rc and _ck_rc[k] is not None
            }
        else:
            model.rad_cache = {
                k: _tensor_tree_to_device(_ck_rc[k], device)
                for k in _STATEFUL_RAD_CACHE_KEYS
                if k in _ck_rc and _ck_rc[k] is not None
            }
        stride = max(int(model.cfg.rad_stride), 1)
        model.step_count = (model.step_count // stride) * stride
        if needs_vremap:
            ckpt["_vertical_remapped"] = True
        if needs_hremap:
            ckpt["_horizontal_remapped"] = True

    # Honor active run_config grid spacing (`crm_dx`) when switching spacing on resume
    if getattr(model, "sparse_crm_pool", None) is None:
        model.crm.dx = float(model.cfg.crm_dx)
        model.crm.dy = float(model.cfg.crm_dx)
    else:
        model.sparse_crm_pool.crm.dx = float(model.cfg.crm_dx)
        model.sparse_crm_pool.crm.dy = float(model.cfg.crm_dx)

    # 3. Surface states (`sfc`, `sfc_sub`, `ocn_sfc`)
    from aoba.coupled_model import resolve_crm_sfc_tiles

    n_sfc_new = resolve_crm_sfc_tiles(model.cfg)
    n_sfc_old = n_sub_old
    _restore_surface(model.sfc, ckpt["sfc"], device, h_idx=atm_h_idx, n_old=nc_old)
    if model.sfc_sub is not None:
        if ckpt.get("sfc_sub") is not None:
            ck_sfc_sub = ckpt["sfc_sub"]
            n_sfc_old = max(int(ck_sfc_sub["t_canopy"].shape[-1]) // max(nc_old, 1), 1)
            _restore_surface(
                model.sfc_sub,
                ck_sfc_sub,
                device,
                h_idx=atm_h_idx,
                n_old=nc_old,
                n_sub_old=n_sfc_old,
                n_sub_new=n_sfc_new,
            )
        else:
            _restore_surface(
                model.sfc_sub,
                ckpt["sfc"],
                device,
                h_idx=atm_h_idx,
                n_old=nc_old,
                n_sub_old=1,
                n_sub_new=n_sfc_new,
            )
    needs_sfc_remap = (n_sfc_old != n_sfc_new)
    if needs_sfc_remap:
        for _sk in [k for k in model.rad_cache if k.endswith("_sub")]:
            model.rad_cache.pop(_sk, None)
        stride = max(int(model.cfg.rad_stride), 1)
        model.step_count = (model.step_count // stride) * stride

    # Build ocean horizontal remap index when ocean mesh changed (or transitioning from unified -> high-res ocean)
    ocn_mesh_act = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
    ocn_sfc_act = model.ocn_sfc if model.ocn_sfc is not None else model.sfc
    ocn_dev = ocn_mesh_act.area_cell.device
    ocn_nc_new = int(ocn_mesh_act.n_cells)
    ck_ocn_sfc = ckpt.get("ocn_sfc")
    _ck_ocn_xyz_saved = mesh_coords.get("ocn_xyz")
    _ocn_xyz_perm = (
        isinstance(_ck_ocn_xyz_saved, torch.Tensor)
        and int(_ck_ocn_xyz_saved.shape[0]) == ocn_nc_new
        and float((_ck_ocn_xyz_saved.cpu() - ocn_mesh_act.xyz_cell.cpu()).abs().max().item()) > 1.0e-4
    )
    if model.ocn_sfc is not None:
        src_sfc = ck_ocn_sfc if ck_ocn_sfc is not None else ckpt["sfc"]
        src_n_ocn = int(src_sfc["t_ocean_ml"].shape[-1])
        src_xyz_cand = _ck_ocn_xyz_saved if ck_ocn_sfc is not None else old_atm_xyz
        src_perm = (
            isinstance(src_xyz_cand, torch.Tensor)
            and int(src_xyz_cand.shape[0]) == ocn_nc_new
            and float((src_xyz_cand.cpu() - ocn_mesh_act.xyz_cell.cpu()).abs().max().item()) > 1.0e-4
        )
        if src_n_ocn == ocn_nc_new and not src_perm:
            _restore_surface(model.ocn_sfc, src_sfc, ocn_dev)
        else:
            src_xyz = src_xyz_cand
            if src_xyz is None or int(src_xyz.shape[0]) != src_n_ocn:
                from aoba.scvt_mesh import build_scvt_mesh

                src_xyz = build_scvt_mesh(_infer_glevel_from_ncells(src_n_ocn), use_earth2014=False, device=torch.device("cpu")).xyz_cell.cpu()
            ocn_sfc_h_idx = _build_surface_aware_remap_idx(
                src_xyz, src_sfc.get("surf_type"), ocn_mesh_act.xyz_cell.cpu(), ocn_mesh_act.surf_type.cpu()
            )
            _restore_surface(model.ocn_sfc, src_sfc, ocn_dev, h_idx=ocn_sfc_h_idx, n_old=src_n_ocn)

    # 4. 1.5-layer Ekman-SW ocean state (`model.ocn`)
    if not needs_hremap:
        for k, v in ckpt["ocn"].items():
            setattr(model.ocn, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
    else:
        for k, v in ckpt["ocn"].items():
            if not isinstance(v, torch.Tensor):
                setattr(model.ocn, k, v)
            elif v.ndim >= 1 and int(v.shape[-1]) == nc_old:
                setattr(model.ocn, k, _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old).to(device=device))
            elif k == "u_sw_edge" and hasattr(model.ocn, k) and isinstance(getattr(model.ocn, k), torch.Tensor):
                setattr(model.ocn, k, torch.zeros_like(getattr(model.ocn, k)))

    # 5. 3D OGCM (+ BGC + EVP-ITD sea ice) with universal (ocean_glevel, ocean_nz) remapping
    if model.ogcm is not None:
        from contextlib import nullcontext

        _ocn_ctx = torch.cuda.device(ocn_dev) if ocn_dev.type == "cuda" else nullcontext()
        ck_og = ckpt.get("ogcm")
        ck_og_nc = int(ck_og["eta"].shape[0]) if (ck_og is not None and "eta" in ck_og and isinstance(ck_og["eta"], torch.Tensor)) else -1
        ck_og_nz = int(ck_og.get("nz_ocn", -1)) if ck_og is not None else -1
        ck_og_zc = ck_og.get("z_c") if ck_og is not None else None
        ck_og_z_same = (
            isinstance(ck_og_zc, torch.Tensor)
            and int(ck_og_zc.numel()) == model.ogcm.nz_ocn
            and float(torch.abs(ck_og_zc.cpu() - model.ogcm.z_c.cpu()).max().item()) < 0.5
        )
        if ck_og is not None and ck_og_nz == model.ogcm.nz_ocn and ck_og_nc == ocn_nc_new and ck_og_z_same and not _ocn_xyz_perm:
            for k, v in ck_og.items():
                if k == "_static_cache":
                    continue
                if k == "_bgc_stride_phase":
                    setattr(model.ogcm, "_bgc_stride_phase", int(v) if v is not None else 0)
                    continue
                if k == "_bgc_flux_acc":
                    if isinstance(v, (tuple, list)) and len(v) == 10:
                        setattr(model.ogcm, "_bgc_flux_acc", tuple(t.to(device=ocn_dev) if isinstance(t, torch.Tensor) else t for t in v))
                        setattr(model.ogcm, "_bgc_flux_acc_spec", (int(model.ogcm.nz_ocn), int(ocn_nc_new), int(ocn_mesh_act.n_edges), str(ocn_dev), str(model.ogcm.temp.dtype)))
                    else:
                        setattr(model.ogcm, "_bgc_flux_acc", None)
                        setattr(model.ogcm, "_bgc_flux_acc_spec", None)
                    continue
                if k in ("bgc", "seaice_evp"):
                    sub_target = getattr(model.ogcm, k, None)
                    if v is not None and sub_target is not None:
                        sub_items = v.items() if isinstance(v, dict) else v.__dict__.items()
                        for bk, bv in sub_items:
                            setattr(sub_target, bk, bv.to(device=ocn_dev) if isinstance(bv, torch.Tensor) else bv)
                    continue
                setattr(model.ogcm, k, v.to(device=ocn_dev) if isinstance(v, torch.Tensor) else v)
            _t_frz_3d = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(model.ogcm.sal, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
            model.ogcm.temp = torch.clamp(torch.maximum(model.ogcm.temp, _t_frz_3d), max=348.15)
            wet0_mask = model.ogcm.wet_c[0] > 0.5
            if int(model.ocn_flux_accum.get("count", 0)) == 0:
                ocn_sfc_act.t_ocean_ml = torch.where(wet0_mask, model.ogcm.temp[0], ocn_sfc_act.t_ocean_ml)
            ocn_sfc_act.t_ocean_ml = torch.clamp(torch.maximum(ocn_sfc_act.t_ocean_ml, _t_frz_3d[0]), max=348.15)
            with _ocn_ctx:
                ensure_ogcm_grid_state(ocn_mesh_act, model.ogcm, getattr(model.cfg, "ocean_grid_mode", "c"))
        elif (
            ck_og is not None
            and ck_og_nz == model.ogcm.nz_ocn
            and ck_og_nc == ocn_nc_new
            and ck_og_z_same
            and _ocn_xyz_perm
            and isinstance(_ck_ocn_xyz_saved, torch.Tensor)
        ):
            from scipy.spatial import cKDTree
            from aoba.scvt_mesh import project_cell_vectors_to_edges

            print(
                f"  [Ocean OGCM Permutation] Losslessly permuting 3D OGCM + BGC + EVP-ITD "
                f"(nc={ocn_nc_new}, nz={model.ogcm.nz_ocn}) onto Hilbert SFC ordering...",
                flush=True,
            )
            _, _og_nn = cKDTree(_ck_ocn_xyz_saved.detach().cpu().numpy().astype(np.float64)).query(
                ocn_mesh_act.xyz_cell.detach().cpu().numpy().astype(np.float64), k=1
            )
            og_perm_idx = torch.from_numpy(np.asarray(_og_nn, dtype=np.int64))
            ckpt["_same_res_ocn_perm"] = og_perm_idx
            og_e_idx, og_e_sgn = _build_same_res_edge_perm(_ck_ocn_xyz_saved, ocn_mesh_act, og_perm_idx)
            for _ok in ("temp", "sal", "sal_init", "t_comp", "s_comp", "w_vel"):
                _ov = ck_og.get(_ok)
                if isinstance(_ov, torch.Tensor) and _ov.ndim == 2 and int(_ov.shape[1]) == ocn_nc_new:
                    setattr(model.ogcm, _ok, _ov.cpu().index_select(1, og_perm_idx).to(device=ocn_dev))
            for _ok1 in ("eta", "h_bl", "m_seaice_prev", "swe_seaice_prev", "e_eddy"):
                _ov1 = ck_og.get(_ok1)
                if isinstance(_ov1, torch.Tensor) and _ov1.ndim == 1 and int(_ov1.shape[0]) == ocn_nc_new:
                    setattr(model.ogcm, _ok1, _ov1.cpu().index_select(0, og_perm_idx).to(device=ocn_dev))
            for _oks in ("eta_eustatic_m_t", "eta_eustatic_comp_t"):
                _ovs = ck_og.get(_oks)
                _tgts = getattr(model.ogcm, _oks, None)
                if isinstance(_ovs, torch.Tensor) and _tgts is not None:
                    _tgts.copy_(_ovs.reshape(1).to(device=ocn_dev, dtype=_tgts.dtype))
            for _osf in ("rho_mean_init", "rho_anom_thermo_init_mean"):
                if ck_og.get(_osf, 0.0):
                    setattr(model.ogcm, _osf, float(ck_og[_osf]))
            _ou_c = mesh_coords.get("ocn_u_cell")
            _ov_c = mesh_coords.get("ocn_v_cell")
            _ck_oue = ck_og.get("u_edge")
            _ck_oub = ck_og.get("u_baro")
            if (
                og_e_idx is not None
                and og_e_sgn is not None
                and isinstance(_ck_oue, torch.Tensor)
                and tuple(_ck_oue.shape) == (int(model.ogcm.nz_ocn), int(ocn_mesh_act.n_edges))
            ):
                model.ogcm.u_edge = (
                    _ck_oue.cpu().index_select(1, og_e_idx) * og_e_sgn.unsqueeze(0)
                ).to(device=ocn_dev, dtype=model.ogcm.u_edge.dtype)
                if getattr(model.ogcm, "u_vert_xyz", None) is not None:
                    model.ogcm.u_vert_xyz = None
                if isinstance(_ck_oub, torch.Tensor) and int(_ck_oub.shape[0]) == int(ocn_mesh_act.n_edges):
                    model.ogcm.u_baro = (
                        _ck_oub.cpu().index_select(0, og_e_idx) * og_e_sgn
                    ).to(device=ocn_dev, dtype=model.ogcm.u_baro.dtype)
                else:
                    _he_w = model.ogcm.h_e * model.ogcm.wet_e.to(model.ogcm.h_e.dtype)
                    model.ogcm.u_baro = (model.ogcm.u_edge * _he_w).sum(dim=0) / torch.clamp(_he_w.sum(dim=0), min=1.0)
            elif isinstance(_ou_c, torch.Tensor) and isinstance(_ov_c, torch.Tensor) and int(_ou_c.shape[1]) == ocn_nc_new:
                _ou_p = _ou_c.cpu().index_select(1, og_perm_idx).to(device=ocn_dev)
                _ov_p = _ov_c.cpu().index_select(1, og_perm_idx).to(device=ocn_dev)
                with _ocn_ctx:
                    model.ogcm.u_edge = project_cell_vectors_to_edges(ocn_mesh_act, _ou_p, _ov_p) * model.ogcm.wet_e.to(model.ogcm.u_edge.dtype)
                    if getattr(model.ogcm, "u_vert_xyz", None) is not None:
                        model.ogcm.u_vert_xyz = None
                    _he_w = model.ogcm.h_e * model.ogcm.wet_e.to(model.ogcm.h_e.dtype)
                    model.ogcm.u_baro = (model.ogcm.u_edge * _he_w).sum(dim=0) / torch.clamp(_he_w.sum(dim=0), min=1.0)
            else:
                model.ogcm.u_edge.zero_()
                if getattr(model.ogcm, "u_vert_xyz", None) is not None and model.ogcm.u_vert_xyz is not None:
                    model.ogcm.u_vert_xyz.zero_()
                model.ogcm.u_baro.zero_()
            ck_bgc_p = ck_og.get("bgc")
            if ck_bgc_p is not None and model.ogcm.bgc is not None:
                _bgc_it = ck_bgc_p.items() if isinstance(ck_bgc_p, dict) else ck_bgc_p.__dict__.items()
                for bk, bv in _bgc_it:
                    if isinstance(bv, torch.Tensor) and hasattr(model.ogcm.bgc, bk):
                        if bv.ndim == 2 and int(bv.shape[1]) == ocn_nc_new:
                            setattr(model.ogcm.bgc, bk, bv.cpu().index_select(1, og_perm_idx).to(device=ocn_dev))
                        elif bv.ndim == 1 and int(bv.shape[0]) == ocn_nc_new:
                            setattr(model.ogcm.bgc, bk, bv.cpu().index_select(0, og_perm_idx).to(device=ocn_dev))
            ck_evp_p = ck_og.get("seaice_evp")
            if ck_evp_p is not None and model.ogcm.seaice_evp is not None:
                _evp_it = ck_evp_p.items() if isinstance(ck_evp_p, dict) else ck_evp_p.__dict__.items()
                for ek, ev in _evp_it:
                    if not isinstance(ev, torch.Tensor) or not hasattr(model.ogcm.seaice_evp, ek):
                        continue
                    if ev.ndim == 2 and int(ev.shape[1]) == ocn_nc_new:
                        setattr(model.ogcm.seaice_evp, ek, ev.cpu().index_select(1, og_perm_idx).to(device=ocn_dev))
                    elif ev.ndim == 1 and int(ev.shape[0]) == ocn_nc_new:
                        setattr(model.ogcm.seaice_evp, ek, ev.cpu().index_select(0, og_perm_idx).to(device=ocn_dev))
                    elif ek == "u_ice_e":
                        if og_e_idx is not None and og_e_sgn is not None and int(ev.shape[0]) == int(ocn_mesh_act.n_edges):
                            model.ogcm.seaice_evp.u_ice_e = (ev.cpu().index_select(0, og_e_idx) * og_e_sgn).to(device=ocn_dev, dtype=model.ogcm.seaice_evp.u_ice_e.dtype)
                        else:
                            model.ogcm.seaice_evp.u_ice_e.zero_()
            _t_frz_3d_p = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(model.ogcm.sal, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
            model.ogcm.temp = torch.clamp(torch.maximum(model.ogcm.temp, _t_frz_3d_p), max=348.15)
            wet0_mask = model.ogcm.wet_c[0] > 0.5
            if int(model.ocn_flux_accum.get("count", 0)) == 0:
                ocn_sfc_act.t_ocean_ml = torch.where(wet0_mask, model.ogcm.temp[0], ocn_sfc_act.t_ocean_ml)
            ocn_sfc_act.t_ocean_ml = torch.clamp(torch.maximum(ocn_sfc_act.t_ocean_ml, _t_frz_3d_p[0]), max=348.15)
            setattr(model.ogcm, "_bgc_stride_phase", 0)
            setattr(model.ogcm, "_bgc_flux_acc", None)
            setattr(model.ogcm, "_bgc_flux_acc_spec", None)
            with _ocn_ctx:
                ensure_ogcm_grid_state(ocn_mesh_act, model.ogcm, getattr(model.cfg, "ocean_grid_mode", "c"))
        elif ck_og is not None and "temp" in ck_og and "sal" in ck_og and ck_og_nc > 0 and ck_og_nz > 0:
            _h0_old = float(ck_og["z_c"][0].item()) * 2.0 if (isinstance(ck_og.get("z_c"), torch.Tensor) and ck_og["z_c"].numel() > 0) else -1.0
            _h0_new = float(model.ogcm.z_c[0].item()) * 2.0
            print(
                f"  [Ocean OGCM Remap] Remapping 3D OGCM (nc={ck_og_nc}, nz={ck_og_nz}, h0={_h0_old:.1f}m) "
                f"-> active grid (nc={ocn_nc_new}, nz={model.ogcm.nz_ocn}, h0={_h0_new:.1f}m)...",
                flush=True,
            )
            ocn_xyz_old = mesh_coords.get("ocn_xyz")
            if ocn_xyz_old is None or int(ocn_xyz_old.shape[0]) != ck_og_nc:
                from aoba.scvt_mesh import build_scvt_mesh

                ocn_xyz_old = build_scvt_mesh(_infer_glevel_from_ncells(ck_og_nc), use_earth2014=False, device=torch.device("cpu")).xyz_cell.cpu()
            wet_old = ck_og.get("wet_c")
            if wet_old is None:
                wet_old = torch.ones_like(ck_og["temp"])
            wet0_old = mesh_coords.get("ocn_wet0")
            if wet0_old is None:
                wet0_old = wet_old[0]
            og_h_idx = (
                _build_wet_ocean_remap_idx(ocn_xyz_old, wet0_old, ocn_mesh_act.xyz_cell.cpu())
                if (ck_og_nc != ocn_nc_new or _ocn_xyz_perm)
                else None
            )
            z_old_ocn = ck_og.get("z_c")
            if z_old_ocn is None:
                z_old_ocn = mesh_coords.get("ocn_z_c")
            if z_old_ocn is None:
                z_old_ocn = torch.linspace(10.0, 4500.0, ck_og_nz)
            z_new_ocn = model.ogcm.z_c.cpu()

            model.ogcm.temp = _remap_ocean_3d_field(
                ck_og["temp"], wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=271.15, vmax=315.0
            ).to(device=ocn_dev)
            model.ogcm.sal = _remap_ocean_3d_field(
                ck_og["sal"], wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=5.0, vmax=45.0
            ).to(device=ocn_dev)
            if isinstance(ck_og.get("sal_init"), torch.Tensor):
                model.ogcm.sal_init = _remap_ocean_3d_field(
                    ck_og["sal_init"], wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=5.0, vmax=45.0
                ).to(device=ocn_dev)
            else:
                model.ogcm.sal_init = model.ogcm.sal.clone()
            # Zero currents, SSH, and Kahan residuals for clean geostrophic spinup on the new bathymetry
            model.ogcm.u_edge.zero_()
            if getattr(model.ogcm, "u_vert_xyz", None) is not None and model.ogcm.u_vert_xyz is not None:
                model.ogcm.u_vert_xyz.zero_()
            model.ogcm.u_baro.zero_()
            model.ogcm.eta.zero_()
            model.ogcm.w_vel.zero_()
            model.ogcm.t_comp.zero_()
            model.ogcm.s_comp.zero_()
            if isinstance(ck_og.get("eta_eustatic_m_t"), torch.Tensor) and model.ogcm.eta_eustatic_m_t is not None:
                model.ogcm.eta_eustatic_m_t.copy_(ck_og["eta_eustatic_m_t"].reshape(1).to(device=ocn_dev, dtype=model.ogcm.eta_eustatic_m_t.dtype))
            if isinstance(ck_og.get("eta_eustatic_comp_t"), torch.Tensor) and model.ogcm.eta_eustatic_comp_t is not None:
                model.ogcm.eta_eustatic_comp_t.copy_(ck_og["eta_eustatic_comp_t"].reshape(1).to(device=ocn_dev, dtype=model.ogcm.eta_eustatic_comp_t.dtype))
            if isinstance(model.ogcm.m_seaice_prev, torch.Tensor):
                model.ogcm.m_seaice_prev = ocn_sfc_act.m_seaice.clone()
            model.ogcm.swe_seaice_prev = ocn_sfc_act.swe_seaice.clone()
            if ck_og.get("rho_mean_init", 0.0):
                model.ogcm.rho_mean_init = float(ck_og["rho_mean_init"])
            if ck_og.get("rho_anom_thermo_init_mean", 0.0):
                model.ogcm.rho_anom_thermo_init_mean = float(ck_og["rho_anom_thermo_init_mean"])
            else:
                from aoba import constants as _C_og
                from aoba.ocean_ogcm import compute_seawater_density_anomaly

                _sal_r = model.ogcm.sal_init if model.ogcm.sal_init is not None else model.ogcm.sal
                _v64 = (model.ogcm.h_c * model.ogcm.wet_c.to(model.ogcm.h_c.dtype)).detach().cpu().to(torch.float64) * ocn_mesh_act.area_cell.detach().cpu().to(torch.float64).unsqueeze(0)
                _ra64 = compute_seawater_density_anomaly(
                    model.ogcm.temp.detach().cpu().to(torch.float64),
                    _sal_r.detach().cpu().to(torch.float64),
                    model.ogcm.z_c.detach().cpu().to(torch.float64).unsqueeze(1),
                )
                model.ogcm.rho_anom_thermo_init_mean = float((_v64 * _ra64).sum().item()) / max(float(_v64.sum().item()), 1.0)
                model.ogcm.rho_mean_init = float(_C_og.RHO_SEAWATER) + model.ogcm.rho_anom_thermo_init_mean
            # Keep surface ocean mixed-layer temperature & depth synchronized with remapped top OGCM layer
            wet0_mask = model.ogcm.wet_c[0] > 0.5
            ocn_sfc_act.t_ocean_ml = torch.where(wet0_mask, model.ogcm.temp[0], ocn_sfc_act.t_ocean_ml)
            ocn_sfc_act.h_ocean_ml = torch.where(wet0_mask, model.ogcm.h_c[0], ocn_sfc_act.h_ocean_ml)
            if getattr(ocn_sfc_act, "s_ocean_ml", None) is not None and ocn_sfc_act.s_ocean_ml is not None:
                ocn_sfc_act.s_ocean_ml = torch.where(wet0_mask, model.ogcm.sal[0], ocn_sfc_act.s_ocean_ml)
            if model.ocn_sfc is None:
                model.sfc.h_ocean_ml = ocn_sfc_act.h_ocean_ml.clone()
                if model.sfc_sub is not None:
                    n_sub_ocn = int(model.sfc_sub.h_ocean_ml.numel()) // max(int(model.mesh.n_cells), 1)
                    model.sfc_sub.h_ocean_ml = model.sfc.h_ocean_ml.unsqueeze(-1).expand(-1, n_sub_ocn).reshape(-1).clone()

            # Remap 3D Ocean BGC tracers when present in both checkpoint and active model
            ck_bgc = ck_og.get("bgc")
            if ck_bgc is not None and model.ogcm.bgc is not None:
                bgc_items = ck_bgc.items() if isinstance(ck_bgc, dict) else ck_bgc.__dict__.items()
                for bk, bv in bgc_items:
                    if not isinstance(bv, torch.Tensor) or not hasattr(model.ogcm.bgc, bk):
                        continue
                    tgt = getattr(model.ogcm.bgc, bk)
                    if bk.endswith("_comp") and isinstance(tgt, torch.Tensor):
                        tgt.zero_()
                    elif bv.ndim == 2 and int(bv.shape[0]) == ck_og_nz and int(bv.shape[1]) == ck_og_nc:
                        rm_bgc = _remap_ocean_3d_field(
                            bv, wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=0.0
                        )
                        setattr(model.ogcm.bgc, bk, rm_bgc.to(device=ocn_dev))
                    elif bv.ndim == 1 and int(bv.shape[0]) == ck_og_nc:
                        rm_1d = bv.cpu().index_select(0, og_h_idx) if og_h_idx is not None else bv.cpu()
                        setattr(model.ogcm.bgc, bk, (rm_1d * wet0_mask.cpu().to(rm_1d.dtype)).to(device=ocn_dev))

            # Re-sync EVP-ITD sea-ice categories cleanly from the already-remapped `ocn_sfc_act.m_seaice`
            with _ocn_ctx:
                if bool(model.cfg.enable_seaice_evp_itd):
                    from aoba.seaice_evp import init_seaice_evp_state

                    model.ogcm.seaice_evp = init_seaice_evp_state(ocn_sfc_act, ocn_mesh_act)
                ensure_ogcm_grid_state(ocn_mesh_act, model.ogcm, getattr(model.cfg, "ocean_grid_mode", "c"))
        else:
            from aoba.ocean_ogcm import init_ogcm_state

            with _ocn_ctx:
                model.ogcm = init_ogcm_state(
                    ocn_sfc_act, ocn_mesh_act, nz_ocn=model.cfg.ocean_nz, grid_mode=getattr(model.cfg, "ocean_grid_mode", "c")
                )
                if bool(model.cfg.enable_ocean_bgc):
                    from aoba.ocean_bgc import init_ocean_bgc_state

                    model.ogcm.bgc = init_ocean_bgc_state(model.ogcm.wet_c, model.ogcm.h_c, model.ogcm.z_c, ocn_mesh_act.area_cell)
                if bool(model.cfg.enable_seaice_evp_itd):
                    from aoba.seaice_evp import init_seaice_evp_state

                    model.ogcm.seaice_evp = init_seaice_evp_state(ocn_sfc_act, ocn_mesh_act)
    elif model.ogcm is None and ckpt.get("ogcm") is not None:
        from aoba.surface import SURF_OCEAN

        h_ml_cfg = float(model.cfg.h_ml_ocean)
        model.sfc.h_ocean_ml = torch.where(
            model.sfc.surf_type == SURF_OCEAN,
            torch.full_like(model.sfc.h_ocean_ml, h_ml_cfg),
            model.sfc.h_ocean_ml,
        )
        if model.sfc_sub is not None:
            model.sfc_sub.h_ocean_ml = torch.where(
                model.sfc_sub.surf_type == SURF_OCEAN,
                torch.full_like(model.sfc_sub.h_ocean_ml, h_ml_cfg),
                model.sfc_sub.h_ocean_ml,
            )
        if model.ocn_sfc is not None:
            model.ocn_sfc.h_ocean_ml = torch.where(
                model.ocn_sfc.surf_type == SURF_OCEAN,
                torch.full_like(model.ocn_sfc.h_ocean_ml, h_ml_cfg),
                model.ocn_sfc.h_ocean_ml,
            )

    # 6. River routing state (keep new mesh static drainage network if horizontal grid changed)
    _STATIC_RIVER_KEYS = {"downstream_idx", "reach_len_m", "channel_slope", "flow_vel_ms", "drain_area_m2", "is_land_river"}
    if ckpt.get("river") is not None and model.river is not None:
        ck_riv = ckpt["river"]
        if not needs_hremap:
            for k, v in ck_riv.items():
                if k in _STATIC_RIVER_KEYS:
                    continue
                if hasattr(model.river, k):
                    setattr(model.river, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
        else:
            is_lr = model.river.is_land_river
            if isinstance(ck_riv.get("storage_kg"), torch.Tensor) and int(ck_riv["storage_kg"].shape[0]) == nc_old:
                st_new = _remap_horizontal_tensor(ck_riv["storage_kg"].cpu(), atm_h_idx, nc_old).to(device=device)
                model.river.storage_kg = st_new * is_lr.to(st_new.dtype)
                model.river.storage_comp.zero_()
            for _rk in ("storage_n_kg", "storage_c_kg", "storage_alk_mol"):
                _rv = ck_riv.get(_rk)
                if isinstance(_rv, torch.Tensor) and int(_rv.shape[0]) == nc_old and hasattr(model.river, _rk):
                    _rn = _remap_horizontal_tensor(_rv.cpu(), atm_h_idx, nc_old).to(device=device)
                    setattr(model.river, _rk, _rn * is_lr.to(_rn.dtype))

    # 7. Dynamic lakes state (exact copy on same grid; fill-fraction-conserving remap on grid change)
    _STATIC_LAKE_KEYS = {"f_cap", "h_cap", "v_cap_m3", "d_pf_m", "is_basin"}
    if ckpt.get("lakes") is not None and getattr(model, "lakes", None) is not None:
        from aoba.lakes import update_lake_hypsometry

        ck_lk = ckpt["lakes"]
        if not needs_hremap:
            for k, v in ck_lk.items():
                if k in _STATIC_LAKE_KEYS:
                    continue
                if hasattr(model.lakes, k):
                    setattr(model.lakes, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
        else:
            v_old = ck_lk.get("v_lake_m3")
            vcap_old = ck_lk.get("v_cap_m3")
            if isinstance(v_old, torch.Tensor) and isinstance(vcap_old, torch.Tensor) and int(v_old.shape[0]) == nc_old:
                phi_old = torch.where(vcap_old > 1.0, (v_old / torch.clamp(vcap_old, min=1.0)).clamp(0.0, 1.0), torch.zeros_like(v_old))
                phi_new = _remap_horizontal_tensor(phi_old.cpu(), atm_h_idx, nc_old).to(device=device)
                model.lakes.v_lake_m3 = phi_new * model.lakes.v_cap_m3
                model.lakes.v_lake_comp.zero_()
            for k in ("t_ml", "t_bot", "h_ml", "h_ice", "swe_ice", "t_ice"):
                v = ck_lk.get(k)
                if isinstance(v, torch.Tensor) and int(v.shape[0]) == nc_old and hasattr(model.lakes, k):
                    setattr(model.lakes, k, _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old).to(device=device))
            model.lakes.h_ml = torch.minimum(model.lakes.h_ml, torch.clamp(model.lakes.h_cap, min=1.0))
        v_raw_lk = torch.clamp(model.lakes.v_lake_m3, min=0.0)
        v_clamped_lk = torch.minimum(v_raw_lk, model.lakes.v_cap_m3)
        if not needs_hremap and model.river is not None:
            v_excess_lk = torch.clamp(v_raw_lk - v_clamped_lk, min=0.0)
            model.river.storage_kg = model.river.storage_kg + v_excess_lk * 1000.0
        model.lakes.v_lake_m3 = v_clamped_lk
        update_lake_hypsometry(model.lakes, model.mesh.area_cell)

    # 7b. Explicit bulk lightning charge state & optional OSSP lightning distillation head
    if (
        ckpt.get("explicit_lightning") is not None
        and bool(getattr(model.cfg, "enable_lightning", False))
        and str(getattr(model.cfg, "lightning_scheme", "diagnostic")).strip().lower() == "explicit_bulk"
        and (not needs_hremap or is_same_res_atm_perm)
        and not needs_vremap
        and not needs_subremap
    ):
        ck_lt = ckpt["explicit_lightning"]
        q_old = ck_lt.get("q_chg")
        if isinstance(q_old, torch.Tensor) and q_old.ndim == 5:
            if getattr(model, "explicit_lightning", None) is None:
                from aoba.lightning_explicit import init_explicit_lightning_state

                pool_chk = getattr(model, "sparse_crm_pool", None)
                exp_nc = (
                    int(pool_chk.n_pool)
                    if (pool_chk is not None and int(q_old.shape[2]) == int(pool_chk.n_pool))
                    else int(model.mesh.n_cells)
                )
                exp_ny = int(q_old.shape[3])
                exp_nx = int(q_old.shape[4])
                if tuple(q_old.shape) == (5, int(model.atmos.rho_d.shape[0]), exp_nc, exp_ny, exp_nx):
                    model.explicit_lightning = init_explicit_lightning_state(
                        nz=int(q_old.shape[1]),
                        n_cells=exp_nc,
                        ny=exp_ny,
                        nx=exp_nx,
                        device=device,
                        dtype=model.atmos.rho_d.dtype,
                    )
            if getattr(model, "explicit_lightning", None) is not None and tuple(q_old.shape) == tuple(model.explicit_lightning.q_chg.shape):
                _perm_lt_full = is_same_res_atm_perm and atm_h_idx is not None and int(q_old.shape[2]) == nc_new
                for k, v in ck_lt.items():
                    if hasattr(model.explicit_lightning, k):
                        if isinstance(v, torch.Tensor):
                            if _perm_lt_full and v.ndim == 5 and int(v.shape[2]) == nc_new:
                                v = v.cpu().index_select(2, atm_h_idx)
                            elif _perm_lt_full and v.ndim == 4 and int(v.shape[1]) == nc_new:
                                v = v.cpu().index_select(1, atm_h_idx)
                            setattr(model.explicit_lightning, k, v.to(device=device))
                        else:
                            setattr(model.explicit_lightning, k, v)
    _cur_phys_sigs = _ossp_physics_signatures(model.cfg)
    _crm_phys_shifted = False
    _rad_phys_shifted = False
    _lgt_phys_shifted = False
    if (
        ckpt.get("lightning_distill") is not None
        and bool(getattr(model.cfg, "enable_lightning", False))
        and bool(getattr(model.cfg, "enable_crm_self_distill", False))
        and (not needs_hremap or is_same_res_atm_perm)
        and not needs_vremap
        and not needs_subremap
    ):
        from aoba.lightning_explicit import LIGHTNING_DISTILL_VERSION, init_lightning_self_distill_state

        ck_ld = ckpt["lightning_distill"]
        if getattr(model, "lightning_distill", None) is None:
            model.lightning_distill = init_lightning_self_distill_state(device=device)
        lgt_ver_match = int(ck_ld.get("lgt_version", 1)) == int(LIGHTNING_DISTILL_VERSION)
        ck_net = ck_ld.get("net_state")
        cur_w = model.lightning_distill.net.fc_in.weight
        ck_w = ck_net.get("fc_in.weight") if isinstance(ck_net, dict) else None
        ld_dim_match = isinstance(ck_w, torch.Tensor) and tuple(ck_w.shape) == tuple(cur_w.shape)
        if not lgt_ver_match:
            print(
                "  [RESTART] Re-initializing lightning_distill student network & buffers across lgt_version upgrade."
            )
        elif ld_dim_match and isinstance(ck_net, dict):
            model.lightning_distill.net.load_state_dict(
                {k: v.to(device=device) for k, v in ck_net.items()}, strict=False
            )
            if getattr(model.lightning_distill, "ema_net", None) is not None:
                _ck_ema_l = ck_ld.get("ema_net_state")
                if isinstance(_ck_ema_l, dict):
                    model.lightning_distill.ema_net.load_state_dict(
                        {k: v.to(device=device) for k, v in _ck_ema_l.items()}, strict=False
                    )
                else:
                    model.lightning_distill.ema_net.load_state_dict(
                        model.lightning_distill.net.state_dict(), strict=False
                    )
            _lgt_changed = _is_physics_shifted(ck_ld.get("physics_sig"), _cur_phys_sigs["lightning"])
            if _lgt_changed:
                _lgt_phys_shifted = True
                model.lightning_distill.steps_seen = 0
                model.lightning_distill.grad_updates = 60
                model.lightning_distill.teacher_frac_last = float(ck_ld.get("teacher_frac_last", 1.0))
                model.lightning_distill.ema_loss = 1.5
                model.lightning_distill.ema_val_corr = 0.0
                model.lightning_distill.all_res_ptr_gpu = None
                model.lightning_distill.all_res_size_gpu = None
                model.lightning_distill.all_res_seen_gpu = None
                if getattr(model.lightning_distill, "ema_loss_gpu", None) is not None:
                    model.lightning_distill.ema_loss_gpu.fill_(1.5)
                    if getattr(model.lightning_distill, "ema_loss_valid_gpu", None) is not None:
                        model.lightning_distill.ema_loss_valid_gpu.fill_(1.0)
                if getattr(model.lightning_distill, "ema_val_corr_gpu", None) is not None:
                    model.lightning_distill.ema_val_corr_gpu.fill_(0.0)
                    if getattr(model.lightning_distill, "ema_val_corr_valid_gpu", None) is not None:
                        model.lightning_distill.ema_val_corr_valid_gpu.fill_(1.0)
                print(
                    f"  [OSSP Physics Shift] Lightning parameters changed ({', '.join(_lgt_changed[:8])}): "
                    "retained warm weights, flushed stale replay/opt state, and reset OOD adaptation triggers.",
                    flush=True,
                )
            else:
                _opt_state_load_device(getattr(model.lightning_distill, "opt", None), ck_ld.get("opt_state"), device)
                if getattr(model.lightning_distill, "opt", None) is not None and model.lightning_distill.opt.param_groups:
                    model.lightning_distill._last_lr = float(model.lightning_distill.opt.param_groups[0]["lr"])
                for _lk in ("slot_cell_ids", "slot_dwell_age"):
                    _lv = ck_ld.get(_lk)
                    if isinstance(_lv, torch.Tensor):
                        if _lk == "slot_cell_ids" and is_same_res_atm_perm:
                            _lv_c = _lv.cpu().to(torch.int64)
                            if inv_atm_h_idx is not None:
                                _lv = torch.where(_lv_c >= 0, inv_atm_h_idx[_lv_c.clamp(min=0)], _lv_c)
                            else:
                                _lv = torch.full_like(_lv_c, -1)
                        setattr(model.lightning_distill, _lk, _lv.to(device=device))
                model.lightning_distill.steps_seen = int(ck_ld.get("steps_seen", 0))
                model.lightning_distill.grad_updates = int(ck_ld.get("grad_updates", 0))
                model.lightning_distill.teacher_frac_last = float(ck_ld.get("teacher_frac_last", 1.0))
                restored_loss = float(ck_ld.get("ema_loss", 0.0))
                restored_corr = float(ck_ld.get("ema_val_corr", 0.0))
                if _is_ossp_forcing_shifted(ck_ld.get("forcing_sig"), model.cfg):
                    restored_corr = min(restored_corr, 0.35)
                    print(
                        "  [LGT-OSSP Forcing Shift] Detected GHG/aerosol forcing change on Lightning resume: "
                        "retained warm weights and long-term reservoir, lowered ema_val_corr to <= 0.35.",
                        flush=True,
                    )
                model.lightning_distill.ema_loss = restored_loss
                model.lightning_distill.ema_val_corr = restored_corr
                if getattr(model.lightning_distill, "ema_loss_gpu", None) is not None and restored_loss != 0.0:
                    model.lightning_distill.ema_loss_gpu.fill_(restored_loss)
                    if getattr(model.lightning_distill, "ema_loss_valid_gpu", None) is not None:
                        model.lightning_distill.ema_loss_valid_gpu.fill_(1.0)
                if getattr(model.lightning_distill, "ema_val_corr_gpu", None) is not None:
                    if restored_corr != 0.0 or _is_ossp_forcing_shifted(ck_ld.get("forcing_sig"), model.cfg):
                        model.lightning_distill.ema_val_corr_gpu.fill_(restored_corr)
                        if getattr(model.lightning_distill, "ema_val_corr_valid_gpu", None) is not None:
                            model.lightning_distill.ema_val_corr_valid_gpu.fill_(1.0)
                for _ak in (
                    "all_x", "all_hit", "all_ccd", "all_valid", "all_fl", "all_gate",
                    "act_x", "act_y", "act_fcg", "act_valid", "act_ccd", "act_gate",
                    "act_ptr_gpu", "act_size_gpu", "act_res_ptr_gpu", "act_res_size_gpu", "act_seen_gpu",
                ):
                    _av = ck_ld.get(_ak)
                    _cur_a = getattr(model.lightning_distill, _ak, None)
                    if isinstance(_av, torch.Tensor) and isinstance(_cur_a, torch.Tensor) and tuple(_av.shape) == tuple(_cur_a.shape):
                        _cur_a.copy_(_av.to(device=device, dtype=_cur_a.dtype))
                for _sk in ("all_ptr", "all_size", "all_ring_size", "all_res_size", "all_res_ptr", "all_res_seen"):
                    if _sk in ck_ld:
                        setattr(model.lightning_distill, _sk, int(ck_ld.get(_sk, 0)))
                model.lightning_distill.all_res_ptr_gpu = None
                model.lightning_distill.all_res_size_gpu = None
                model.lightning_distill.all_res_seen_gpu = None

    # 8. Land carbon & nitrogen pools (supports both cell-level and subgrid pools)
    if ckpt.get("land_carbon") is not None and model.land_carbon is not None:
        ck_lc = ckpt["land_carbon"]
        ck_c_leaf = ck_lc.get("c_leaf")
        if isinstance(ck_c_leaf, torch.Tensor):
            lc_old_n = int(ck_c_leaf.shape[-1])
            lc_new_n = int(model.land_carbon.c_leaf.shape[-1])
            if lc_old_n == lc_new_n and not needs_hremap and not needs_subremap:
                for k, v in ck_lc.items():
                    if hasattr(model.land_carbon, k):
                        setattr(model.land_carbon, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
            else:
                lc_sub_old = n_sfc_old if lc_old_n == nc_old * n_sfc_old else 1
                lc_sub_new = n_sfc_new if lc_new_n == nc_new * n_sfc_new else 1
                for k, v in ck_lc.items():
                    if not hasattr(model.land_carbon, k):
                        continue
                    if not isinstance(v, torch.Tensor):
                        setattr(model.land_carbon, k, v)
                    elif k.endswith("_comp"):
                        if (
                            is_same_res_atm_perm
                            and not needs_subremap
                            and isinstance(v, torch.Tensor)
                            and v.ndim >= 1
                            and int(v.shape[-1]) == lc_old_n
                        ):
                            rm = _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old, lc_sub_old, lc_sub_new)
                            setattr(model.land_carbon, k, rm.to(device=device))
                        else:
                            tgt = getattr(model.land_carbon, k)
                            if isinstance(tgt, torch.Tensor):
                                tgt.zero_()
                            elif isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[-1]) == lc_old_n:
                                setattr(
                                    model.land_carbon,
                                    k,
                                    torch.zeros((*(v.shape[:-1]), lc_new_n), device=device, dtype=v.dtype),
                                )
                    elif v.ndim >= 1 and int(v.shape[-1]) == lc_old_n:
                        rm = _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old, lc_sub_old, lc_sub_new)
                        setattr(model.land_carbon, k, rm.to(device=device))

    # 9. Natural aerosols & prognostic ozone (horizontal + vertical remap)
    if ckpt.get("aerosols") is not None and model.aerosols is not None:
        z_oc_a = z_old_c_h if needs_atm_remap else ck_atmos.z_c.cpu()
        z_nc_a = model.atmos.z_c.cpu()
        for k, v in ckpt["aerosols"].items():
            if not hasattr(model.aerosols, k):
                continue
            # The active config decides on 222Rn/210Pb and SO2/H2O2, and budget integrals start afresh
            if k in ("budget_acc", "budget_acc_s") or (k in ("q_rn222", "q_pb210", "q_so2", "q_h2o2") and (v is None or getattr(model.aerosols, k) is None)):
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.aerosols, k, v)
            elif v.ndim == 2 and int(v.shape[0]) == nz_old and int(v.shape[1]) == nc_old:
                vh = v.cpu().index_select(1, atm_h_idx) if atm_h_idx is not None else v.cpu()
                if needs_hremap or needs_vremap:
                    remapped = torch.clamp(_interp_vertical_batch(z_oc_a, vh, z_nc_a), min=0.0)
                    remapped = torch.where(z_nc_a > z_oc_a[-1:], torch.zeros_like(remapped), remapped)
                    setattr(model.aerosols, k, remapped.to(device=device))
                else:
                    setattr(model.aerosols, k, vh.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                vh = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.aerosols, k, vh.to(device=device))
            elif (not needs_hremap and not needs_vremap) and v.ndim >= 3 and int(v.shape[-1]) == nc_old:
                setattr(model.aerosols, k, v.to(device=device))

    if ckpt.get("ozone") is not None and model.ozone is not None:
        z_oc_o = z_old_c_h if needs_atm_remap else ck_atmos.z_c.cpu()
        z_nc_o = model.atmos.z_c.cpu()
        for k, v in ckpt["ozone"].items():
            if not hasattr(model.ozone, k):
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.ozone, k, v)
            elif v.ndim == 2 and int(v.shape[0]) == nz_old and int(v.shape[1]) == nc_old:
                vh = v.cpu().index_select(1, atm_h_idx) if atm_h_idx is not None else v.cpu()
                if needs_hremap or needs_vremap:
                    remapped = torch.clamp(_interp_vertical_batch(z_oc_o, vh, z_nc_o), min=1.0e-10)
                    setattr(model.ozone, k, remapped.to(device=device))
                else:
                    setattr(model.ozone, k, vh.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                vh = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.ozone, k, vh.to(device=device))

    if ckpt.get("meso_nox") is not None and (bool(model.cfg.enable_red_sprites) or float(model.cfg.z_top) >= 68000.0):
        from aoba.mesosphere import init_prognostic_nox_state
        from aoba.thermodynamics import diagnose_pressure_temperature

        if model.meso_nox is None:
            p_nx_r, _, _ = diagnose_pressure_temperature(model.atmos.rho_d, model.atmos.theta_m, model.atmos.q_v)
            model.meso_nox = init_prognostic_nox_state(p_nx_r, n2o_ppmv=model.current_n2o_ppmv())
        z_oc_n = z_old_c_h if needs_atm_remap else ck_atmos.z_c.cpu()
        z_nc_n = model.atmos.z_c.cpu()
        for k, v in ckpt["meso_nox"].items():
            if not hasattr(model.meso_nox, k):
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.meso_nox, k, v)
            elif v.ndim == 2 and int(v.shape[0]) == nz_old and int(v.shape[1]) == nc_old:
                vh = v.cpu().index_select(1, atm_h_idx) if atm_h_idx is not None else v.cpu()
                if needs_hremap or needs_vremap:
                    remapped = torch.clamp(_interp_vertical_batch(z_oc_n, vh, z_nc_n), min=1.0e-12, max=2.0e-6)
                    setattr(model.meso_nox, k, remapped.to(device=device))
                else:
                    setattr(model.meso_nox, k, vh.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                vh = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.meso_nox, k, vh.to(device=device))

    if ckpt.get("trace_gas") is not None and bool(model.cfg.enable_prognostic_ch4_n2o):
        from aoba.trace_gas_cycle import init_trace_gas_cycle_state

        if model.trace_gas is None:
            model.trace_gas = init_trace_gas_cycle_state()
        for k, v in ckpt["trace_gas"].items():
            if hasattr(model.trace_gas, k):
                setattr(model.trace_gas, k, v)
    if ckpt.get("weathering") is not None and bool(model.cfg.enable_silicate_weathering):
        from aoba.planetary_geochem import init_weathering_state

        if model.weathering is None:
            model.weathering = init_weathering_state()
        for k, v in ckpt["weathering"].items():
            if hasattr(model.weathering, k):
                setattr(model.weathering, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)

    if ckpt.get("prognostic_co2") is not None and str(model.cfg.co2_mode).strip().lower() == "prognostic":
        from aoba.prognostic_co2 import init_prognostic_co2_state

        if model.prognostic_co2 is None:
            model.prognostic_co2 = init_prognostic_co2_state(
                co2_ppmv_init=float(model.cfg.co2_ppmv),
                nz=nz_new,
                n_cells=nc_new,
                enable_3d=bool(getattr(model.cfg, "enable_co2_3d_transport", True)),
                device=device,
                dtype=model.atmos.q_n.dtype,
            )
        z_oc_p = z_old_c_h if needs_atm_remap else ck_atmos.z_c.cpu()
        z_nc_p = model.atmos.z_c.cpu()
        for k, v in ckpt["prognostic_co2"].items():
            if not hasattr(model.prognostic_co2, k):
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.prognostic_co2, k, v)
            elif v.ndim == 2 and int(v.shape[0]) == nz_old and int(v.shape[1]) == nc_old:
                vh = v.cpu().index_select(1, atm_h_idx) if atm_h_idx is not None else v.cpu()
                if needs_hremap or needs_vremap:
                    remapped = torch.clamp(_interp_vertical_batch(z_oc_p, vh, z_nc_p), min=1.0e-7)
                    setattr(model.prognostic_co2, k, remapped.to(device=device))
                else:
                    setattr(model.prognostic_co2, k, vh.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                vh = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.prognostic_co2, k, vh.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == 1:
                tgt = getattr(model.prognostic_co2, k)
                t_dev = v.to(device=device, dtype=tgt.dtype if isinstance(tgt, torch.Tensor) else v.dtype)
                setattr(model.prognostic_co2, k, t_dev)

    if ckpt.get("volcanic_solar") is not None and (
        bool(getattr(model.cfg, "enable_volcanic_aerosols", False))
        or bool(getattr(model.cfg, "enable_solar_cycle", False))
    ):
        from aoba.volcanic_solar import init_volcanic_solar_state

        if getattr(model, "volcanic_solar", None) is None:
            model.volcanic_solar = init_volcanic_solar_state(
                n_cells=nc_new,
                device=device,
                dtype=model.atmos.q_n.dtype,
            )
        for k, v in ckpt["volcanic_solar"].items():
            if not hasattr(model.volcanic_solar, k):
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.volcanic_solar, k, v)
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                vh = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.volcanic_solar, k, vh.to(device=device))

    if ckpt.get("water_isotopes") is not None and bool(getattr(model.cfg, "enable_water_isotopes", False)):
        from aoba.water_isotopes import init_water_isotope_state

        if getattr(model, "water_isotopes", None) is None:
            model.water_isotopes = init_water_isotope_state(model.atmos.q_n)
        z_oc_w = z_old_c_h if needs_atm_remap else ck_atmos.z_c.cpu()
        z_nc_w = model.atmos.z_c.cpu()
        ck_iso = dict(ckpt["water_isotopes"])
        for _tag in ("18o", "hdo"):  # older checkpoints hold vapor only: give their cloud the ratio of its vapor
            if f"q_v_{_tag}" in ck_iso:
                _f_tot = ck_atmos.q_n.cpu() / torch.clamp(ck_atmos.q_v.cpu(), min=1.0e-12)
                ck_iso[f"q_n_{_tag}"] = ck_iso.pop(f"q_v_{_tag}").cpu() * _f_tot
        for k, v in ck_iso.items():
            if not hasattr(model.water_isotopes, k):
                continue
            if k in ("q_p_18o", "q_p_hdo") and (needs_hremap or needs_vremap):
                setattr(model.water_isotopes, k, None)  # started again from the remapped `q_p` in the first step
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.water_isotopes, k, v)
            elif v.ndim == 2 and int(v.shape[0]) == nz_old and int(v.shape[1]) == nc_old:
                vh = v.cpu().index_select(1, atm_h_idx) if atm_h_idx is not None else v.cpu()
                if needs_hremap or needs_vremap:
                    remapped = torch.clamp(_interp_vertical_batch(z_oc_w, vh, z_nc_w), min=0.0)
                    setattr(model.water_isotopes, k, remapped.to(device=device))
                else:
                    setattr(model.water_isotopes, k, vh.to(device=device))
            elif k.startswith(("x_land_", "x_lake_")) and v.ndim == 2 and int(v.shape[1]) == nc_old:
                vh = v.cpu().index_select(1, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.water_isotopes, k, vh.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                vh = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v.cpu()
                setattr(model.water_isotopes, k, vh.to(device=device))

    if ckpt.get("ocean_waves") is not None and bool(getattr(model.cfg, "enable_wave_coupling", False)):
        from contextlib import nullcontext
        from aoba.ocean_waves import init_ocean_wave_state

        w_mesh_act = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
        w_dev = w_mesh_act.area_cell.device
        if getattr(model, "ocean_waves", None) is None:
            with (torch.cuda.device(w_dev) if w_dev.type == "cuda" else nullcontext()):
                model.ocean_waves = init_ocean_wave_state(w_mesh_act.n_cells, device=w_dev, dtype=model.atmos.q_n.dtype)
        ck_ow = ckpt["ocean_waves"]
        ck_ow_nc = int(ck_ow["hs_m"].shape[0]) if isinstance(ck_ow.get("hs_m"), torch.Tensor) else -1
        if ck_ow_nc == int(w_mesh_act.n_cells):
            _ow_perm = ckpt.get("_same_res_ocn_perm") if model.ocn_mesh is not None else (atm_h_idx if is_same_res_atm_perm else None)
            _use_ow_perm = isinstance(_ow_perm, torch.Tensor) and int(_ow_perm.numel()) == ck_ow_nc
            for k, v in ck_ow.items():
                if hasattr(model.ocean_waves, k):
                    if _use_ow_perm and isinstance(v, torch.Tensor) and v.ndim == 1 and int(v.shape[0]) == ck_ow_nc:
                        setattr(model.ocean_waves, k, v.cpu().index_select(0, _ow_perm).to(device=w_dev))
                    else:
                        setattr(model.ocean_waves, k, v.to(device=w_dev) if isinstance(v, torch.Tensor) else v)
        elif ck_ow_nc > 0:
            from aoba.scvt_mesh import build_scvt_mesh

            ow_xyz = mesh_coords.get("ocn_xyz")
            ow_st = mesh_coords.get("ocn_st")
            if ow_xyz is None or int(ow_xyz.shape[0]) != ck_ow_nc:
                ow_xyz = mesh_coords.get("atm_xyz")
                ow_st = old_atm_st
            if ow_xyz is None or int(ow_xyz.shape[0]) != ck_ow_nc:
                ow_m = build_scvt_mesh(_infer_glevel_from_ncells(ck_ow_nc), use_earth2014=False, device=torch.device("cpu"))
                ow_xyz = ow_m.xyz_cell.cpu()
                ow_st = ow_m.surf_type.cpu()
            ow_idx = _build_surface_aware_remap_idx(
                ow_xyz, ow_st, w_mesh_act.xyz_cell.cpu(), w_mesh_act.surf_type.cpu()
            )
            for k, v in ck_ow.items():
                if not hasattr(model.ocean_waves, k):
                    continue
                if not isinstance(v, torch.Tensor):
                    setattr(model.ocean_waves, k, v)
                elif v.ndim == 1 and int(v.shape[0]) == ck_ow_nc:
                    setattr(model.ocean_waves, k, _remap_horizontal_tensor(v.cpu(), ow_idx, ck_ow_nc).to(device=w_dev))

    if ckpt.get("maml_land") is not None and (
        bool(getattr(model.cfg, "enable_maml_subgrid_topo", False))
        or bool(getattr(model.cfg, "enable_maml_wetlands_lakes", False))
        or bool(getattr(model.cfg, "enable_lulcc", False))
    ):
        from aoba.maml_land_subgrid import init_maml_subgrid_land_state

        if getattr(model, "maml_land", None) is None:
            model.maml_land = init_maml_subgrid_land_state(
                model.sfc_sub.surf_type, model.sfc_sub.sigma_topo, nc_new, n_sfc_new
            )
        _MAML_STATIC = {"dz_sub_m", "slope_sw_fac", "valley_weight"}
        for k, v in ckpt["maml_land"].items():
            if not hasattr(model.maml_land, k) or v is None:
                continue
            if (needs_hremap or needs_sfc_remap) and k in _MAML_STATIC:
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.maml_land, k, v)
            elif v.ndim == 1 and int(v.shape[0]) == nc_old * n_sfc_old:
                rm = _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old, n_sfc_old, n_sfc_new) if (needs_hremap or needs_sfc_remap) else v
                setattr(model.maml_land, k, rm.to(device=device))
            elif v.ndim == 1 and int(v.shape[0]) == nc_old:
                rm = v.cpu().index_select(0, atm_h_idx) if atm_h_idx is not None else v
                setattr(model.maml_land, k, rm.to(device=device))
        if bool(getattr(model.cfg, "enable_lulcc", False)) and getattr(model.maml_land, "f_crop", None) is None:
            from aoba.coupled_model import _sub_to_cell
            from aoba.lulcc_forcing import eval_lulcc_fields, init_lulcc_inventory
            from aoba.maml_land_subgrid import distribute_lulcc_to_maml_tiles

            if model.lulcc_inventory is None:
                model.lulcc_inventory = init_lulcc_inventory(
                    model.mesh,
                    scenario=str(model.cfg.lulcc_scenario),
                    custom_path=str(model.cfg.lulcc_path),
                    sigma_topo_cell=model.mesh.sigma_topo,
                    device=device,
                    dtype=model.atmos.q_n.dtype,
                )
            _fc_r, _fp_r, _fi_r, _nf_r = eval_lulcc_fields(
                model.lulcc_inventory,
                decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
                device=device,
                dtype=model.atmos.q_n.dtype,
            )
            distribute_lulcc_to_maml_tiles(
                model.maml_land,
                _fc_r, _fp_r, _fi_r, _nf_r,
                model.sfc_sub.surf_type, nc_new, n_sfc_new,
            )
            model.sfc_sub.f_crop = model.maml_land.f_crop
            model.sfc_sub.f_pasture = model.maml_land.f_pasture
            model.sfc.f_crop = _sub_to_cell(model.maml_land.f_crop, nc_new, n_sfc_new) if model.maml_land.f_crop is not None else None
            model.sfc.f_pasture = _sub_to_cell(model.maml_land.f_pasture, nc_new, n_sfc_new) if model.maml_land.f_pasture is not None else None

    # 10. Climate accumulators (`clim`, `clim_sub`)
    for k, v in ckpt["clim"].items():
        if not isinstance(v, torch.Tensor):
            setattr(model.clim, k, v)
        elif needs_hremap and v.ndim >= 1 and int(v.shape[-1]) == nc_old:
            setattr(model.clim, k, _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old).to(device=device))
        else:
            setattr(model.clim, k, v.to(device=device))
    if model.clim_sub is not None:
        ck_cs = ckpt.get("clim_sub")
        if ck_cs is not None:
            for k, v in ck_cs.items():
                if not isinstance(v, torch.Tensor):
                    setattr(model.clim_sub, k, v)
                elif (needs_hremap or needs_sfc_remap) and v.ndim >= 1 and int(v.shape[-1]) == nc_old * n_sfc_old:
                    setattr(model.clim_sub, k, _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old, n_sfc_old, n_sfc_new).to(device=device))
                else:
                    setattr(model.clim_sub, k, v.to(device=device))

    # 11. Dynamic ice sheet (`icesheet`) & dynamic mesh fields
    _STATIC_ICE_KEYS = {"z_bed", "z_bed_unloaded"}
    if ckpt.get("icesheet") is not None and model.icesheet is not None:
        for k, v in ckpt["icesheet"].items():
            if not hasattr(model.icesheet, k):
                continue
            if needs_hremap and k in _STATIC_ICE_KEYS:
                continue
            if not isinstance(v, torch.Tensor):
                setattr(model.icesheet, k, v)
            elif needs_hremap and v.ndim >= 1 and int(v.shape[-1]) == nc_old:
                setattr(model.icesheet, k, _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old).to(device=device))
            else:
                setattr(model.icesheet, k, v.to(device=device))
        if needs_hremap:
            from aoba.coupled_model import _cell_to_sub, resolve_crm_sfc_tiles
            from aoba.icesheet import (
                H_ICE_THRESHOLD_M,
                ISOSTASY_RATIO,
                remap_atmosphere_and_crm_vertical,
                smooth_scvt_terrain_torch,
            )
            from aoba.surface import SURF_ICESHEET, SURF_LAND, SURF_OCEAN

            is_ocn_ice = model.mesh.ocean_frac >= 0.5
            model.icesheet.h_ice = torch.where(
                is_ocn_ice, torch.zeros_like(model.icesheet.h_ice), torch.clamp(model.icesheet.h_ice, min=0.0)
            )
            model.icesheet.z_bed = torch.where(
                is_ocn_ice,
                model.icesheet.z_bed,
                model.icesheet.z_bed_unloaded - ISOSTASY_RATIO * model.icesheet.h_ice,
            )
            z_topo_ice = torch.where(is_ocn_ice, torch.zeros_like(model.mesh.z_topo), model.icesheet.z_bed + model.icesheet.h_ice)
            model.mesh.z_topo = z_topo_ice
            model.mesh.z_topo_smooth = smooth_scvt_terrain_torch(model.mesh, z_topo_ice)
            new_st_ice = torch.where(
                is_ocn_ice,
                torch.full_like(model.mesh.surf_type, SURF_OCEAN),
                torch.where(
                    model.icesheet.h_ice >= H_ICE_THRESHOLD_M,
                    torch.full_like(model.mesh.surf_type, SURF_ICESHEET),
                    torch.full_like(model.mesh.surf_type, SURF_LAND),
                ),
            )
            model.mesh.surf_type = new_st_ice
            model.sfc.surf_type = new_st_ice
            model.sfc.z_topo = z_topo_ice
            model.sfc.invalidate_surface_type_caches()
            if model.sfc_sub is not None:
                n_sub_ice = resolve_crm_sfc_tiles(model.cfg)
                model.sfc_sub.surf_type = _cell_to_sub(new_st_ice, model.mesh.n_cells, n_sub_ice)
                model.sfc_sub.z_topo = _cell_to_sub(z_topo_ice, model.mesh.n_cells, n_sub_ice)
                model.sfc_sub.invalidate_surface_type_caches()
            remap_atmosphere_and_crm_vertical(
                model.atmos,
                model.crm,
                model.mesh,
                model.vgrid,
                model.mesh.z_topo_smooth,
                sparse_crm_pool=getattr(model, "sparse_crm_pool", None),
                aerosols=model.aerosols,
                ozone=model.ozone,
                meso_nox=getattr(model, "meso_nox", None),
                prognostic_co2=getattr(model, "prognostic_co2", None),
                water_isotopes=getattr(model, "water_isotopes", None),
                explicit_lightning=getattr(model, "explicit_lightning", None),
                explicit_t_idx=(model.lightning_distill.slot_cell_ids if getattr(model, "lightning_distill", None) is not None else None),
            )
    if ckpt.get("mesh_dynamic") is not None and not needs_hremap:
        for k, v in ckpt["mesh_dynamic"].items():
            setattr(model.mesh, k, v.to(device=device))
    _ocn_dev_r = (model.ocn_mesh.area_cell.device if model.ocn_mesh is not None else device)
    _ocn_nc_r = int(model.ocn_mesh.n_cells) if model.ocn_mesh is not None else nc_new
    if ckpt.get("marine_fish") is not None and model.ogcm is not None:
        from aoba.marine_fish import MarineFishState

        _mf_ck = ckpt["marine_fish"]
        _mf_fs = _mf_ck.get("fish_spec")
        if isinstance(_mf_fs, torch.Tensor) and int(_mf_fs.shape[0]) == _ocn_nc_r:
            _mf_d = {k: (v.to(device=_ocn_dev_r) if isinstance(v, torch.Tensor) else v) for k, v in _mf_ck.items()}
            model.marine_fish = MarineFishState(**{k: v for k, v in _mf_d.items() if k in MarineFishState.__dataclass_fields__})
    if ckpt.get("terrestrial_fauna") is not None and not needs_hremap and not needs_subremap:
        from aoba.terrestrial_fauna import TerrestrialFaunaState

        _tf_ck = {k: (v.to(device=device) if isinstance(v, torch.Tensor) else v) for k, v in ckpt["terrestrial_fauna"].items()}
        model.terrestrial_fauna = TerrestrialFaunaState(**{k: v for k, v in _tf_ck.items() if k in TerrestrialFaunaState.__dataclass_fields__})
    if ckpt.get("icebergs") is not None and model.ogcm is not None:
        from aoba.icebergs import IcebergState

        _ib_ck = ckpt["icebergs"]
        _ib_bm = _ib_ck.get("berg_mass_10")
        if isinstance(_ib_bm, torch.Tensor) and int(_ib_bm.shape[0]) == _ocn_nc_r:
            _ib_d = {k: (v.to(device=_ocn_dev_r) if isinstance(v, torch.Tensor) else v) for k, v in _ib_ck.items()}
            model.icebergs = IcebergState(**{k: v for k, v in _ib_d.items() if k in IcebergState.__dataclass_fields__})
    if ckpt.get("socioecon") is not None and getattr(model, "socioecon", None) is not None and not needs_hremap:
        ck_se = ckpt["socioecon"]
        se = model.socioecon
        for sk, sv in ck_se.items():
            if not hasattr(se, sk):
                continue
            if sk in ("levers", "prev_levers") and isinstance(sv, dict):
                tgt = getattr(se, sk)
                for lk, lv in sv.items():
                    if hasattr(tgt, lk):
                        setattr(tgt, lk, lv.copy() if isinstance(lv, np.ndarray) else lv)
            elif sk == "accum" and isinstance(sv, dict) and se.accum is not None:
                for ak, av in sv.items():
                    if hasattr(se.accum, ak):
                        setattr(se.accum, ak, av.to(device=device) if isinstance(av, torch.Tensor) else av)
            elif isinstance(sv, torch.Tensor):
                setattr(se, sk, sv.to(device=device))
            elif sk == "governance_meta" and isinstance(sv, dict):
                se.governance_meta = {gk: gv for gk, gv in sv.items() if gk != "_cached_gov_cb"}
            elif isinstance(sv, np.ndarray):
                setattr(se, sk, sv.copy())
            else:
                setattr(se, sk, sv)
    if needs_vremap and (
        getattr(model, "crm_distill", None) is not None or getattr(model, "rad_distill", None) is not None
    ):
        # 1D-ResNet OSSP students map vertical level index `k` to tendencies; weights trained
        # on a different `(nz, z_top, dz)` vertical coordinate are invalid and must re-train
        # from scratch via full 100%-CRM / RRTMGP warmup on the active vertical grid.
        print(
            f"  [OSSP Grid Remap] Vertical grid changed "
            f"(nz={nz_old}->{nz_new}, top={z_top_old_val/1000:.1f}->{z_top_new_val/1000:.1f} km): "
            f"resetting CRM/Rad OSSP students & q_p for fresh warmup.",
            flush=True,
        )
    else:
        _ALLOWED_NEW_CLOS_KEYS: set[str] = set()

        def _load_ossp_net_warm(net_mod: Any, sd_raw: dict[str, Any], dev_t: torch.device) -> tuple[bool, bool]:
            cur_sd = net_mod.state_dict()
            cur_keys = set(cur_sd.keys())
            raw_keys = set(sd_raw.keys())
            unexpected = raw_keys - cur_keys
            missing = cur_keys - raw_keys
            if unexpected or not missing.issubset(_ALLOWED_NEW_CLOS_KEYS):
                return False, bool(missing)
            sd_dev = {}
            for _k, _v in sd_raw.items():
                if isinstance(_v, torch.Tensor) and tuple(_v.shape) != tuple(cur_sd[_k].shape):
                    return False, False
                sd_dev[_k] = _v.to(device=dev_t) if isinstance(_v, torch.Tensor) else _v
            net_mod.load_state_dict(sd_dev, strict=False)
            return True, bool(missing)

        def _is_forcing_shifted(old_sig: Any) -> bool:
            return _is_ossp_forcing_shifted(old_sig, model.cfg)

        def _crm_shift_min_replay() -> int:
            pool_obj = getattr(model, "sparse_crm_pool", None)
            if pool_obj is not None and getattr(pool_obj, "n_pool", 0) > 0:
                n_pool_eff = int(pool_obj.n_pool)
            else:
                n_pool_eff = max(1, int(round(nc_new / max(int(getattr(model.cfg, "crm_distill_stride", 1)), 1))))
            tea_str_eff = (
                max(1, int(getattr(model.cfg, "async_teacher_stride", 1)))
                if bool(getattr(model.cfg, "enable_async_teacher", True))
                else 1
            )
            steps_per_day = max(1.0, 86400.0 / max(float(getattr(model.cfg, "dt_host", 720.0)), 1.0))
            cols_per_day = max(1.0, float(n_pool_eff) * (steps_per_day / float(tea_str_eff)) * 0.78)
            cap_quarter = max(int(model.crm_distill.replay.capacity) // 4, 1024)
            return int(min(8192, cap_quarter, max(1024, int(round(7.0 * cols_per_day)))))

        if ckpt.get("crm_distill") is not None and getattr(model, "crm_distill", None) is not None:
            ck_cd = ckpt["crm_distill"]
            from aoba.crm_self_distill import CRM_DISTILL_CLOSURE_VERSION as _CRM_CLOS_VER
            ck_ver = int(ck_cd.get("closure_version", 1))
            if ck_ver != int(_CRM_CLOS_VER):
                _warm_ok = False
                if isinstance(ck_cd.get("net_state"), dict) and ck_ver >= 59 and not needs_subremap:
                    try:
                        _ok_n, _ = _load_ossp_net_warm(model.crm_distill.net, ck_cd["net_state"], device)
                        if _ok_n and getattr(model.crm_distill, "ema_net", None) is not None:
                            _ema_src_c = ck_cd.get("ema_net_state") or ck_cd["net_state"]
                            _ok_e, _ = _load_ossp_net_warm(model.crm_distill.ema_net, _ema_src_c, device)
                            _ok_n = _ok_n and _ok_e
                        _warm_ok = _ok_n
                    except Exception:
                        _warm_ok = False
                if _warm_ok:
                    print(
                        f"  [OSSP Closure Upgrade] Warm-transferring CRM OSSP student weights from "
                        f"closure_version={ck_ver} -> {_CRM_CLOS_VER} "
                        f"(refreshing replay buffer for fast continual adaptation).",
                        flush=True,
                    )
                    model.crm_distill.steps_seen = int(model.crm_distill.warmup_steps) + 1200
                    model.crm_distill.grad_updates = 900
                    model.crm_distill.ema_loss = 0.5
                    model.crm_distill.ema_val_rmse_thm = 0.55
                    model.crm_distill.ema_val_rmse_qn = 1.0e-4
                    model.crm_distill.min_replay_override = _crm_shift_min_replay()
                else:
                    print(
                        f"  [OSSP Closure Upgrade] Checkpoint closure_version={ck_ver} != active {_CRM_CLOS_VER}: "
                        f"resetting CRM OSSP student for clean warmup (convective memory & host/ocean states preserved).",
                        flush=True,
                    )
                for _mk in ("mem_prec_fast", "mem_prec_slow", "mem_buoy_slow"):
                    _mv = ck_cd.get(_mk)
                    if isinstance(_mv, torch.Tensor) and int(_mv.numel()) == model.crm_distill.n_cells:
                        setattr(model.crm_distill, _mk, _mv.to(device=device))
            else:
                try:
                    _ok_n, _miss_c = _load_ossp_net_warm(model.crm_distill.net, ck_cd["net_state"], device)
                    if not _ok_n:
                        raise ValueError("Incompatible CRM OSSP checkpoint keys")
                    if getattr(model.crm_distill, "ema_net", None) is not None:
                        _ema_src_c = ck_cd.get("ema_net_state") or ck_cd["net_state"]
                        _ok_e, _ = _load_ossp_net_warm(model.crm_distill.ema_net, _ema_src_c, device)
                        if not _ok_e:
                            raise ValueError("Incompatible CRM OSSP EMA checkpoint keys")
                    if (nc_old != nc_new) or needs_subremap:
                        # Genuine horizontal/CRM resolution change: keep warm weights
                        # but reset schedule & EMA RMSE so full warmup + fast adaptation runs.
                        model.crm_distill.steps_seen = 0
                        model.crm_distill.grad_updates = 0
                        model.crm_distill.ema_loss = 1.0
                        model.crm_distill.ema_val_rmse_thm = 2.0
                        model.crm_distill.ema_val_rmse_qn = 1.0e-3
                    else:
                        _crm_changed = _is_physics_shifted(ck_cd.get("physics_sig"), _cur_phys_sigs["crm"])
                        if _crm_changed:
                            _crm_phys_shifted = True
                            model.crm_distill.steps_seen = int(model.crm_distill.warmup_steps) + 1200
                            model.crm_distill.grad_updates = 900
                            model.crm_distill.ema_loss = 0.5
                            model.crm_distill.ema_val_rmse_thm = 0.55
                            model.crm_distill.ema_val_rmse_qn = 1.0e-4
                            _crm_ovr = _crm_shift_min_replay()
                            model.crm_distill.min_replay_override = _crm_ovr
                            print(
                                f"  [OSSP Physics Shift] CRM parameters changed ({', '.join(_crm_changed[:8])}): "
                                f"retained warm weights, flushed stale replay/opt state, deferred AdamW until replay >= {_crm_ovr}, "
                                "and switched to moderate adaptation LR.",
                                flush=True,
                            )
                        else:
                            model.crm_distill.steps_seen = int(ck_cd.get("steps_seen", model.crm_distill.warmup_steps))
                            model.crm_distill.grad_updates = int(ck_cd.get("grad_updates", 0))
                            model.crm_distill.ema_loss = float(ck_cd.get("ema_loss", 1.0))
                            model.crm_distill.ema_val_rmse_thm = float(ck_cd.get("ema_val_rmse_thm", 1.0))
                            model.crm_distill.ema_val_rmse_qn = float(ck_cd.get("ema_val_rmse_qn", 1.0e-3))
                            if ck_cd.get("replay_state") is not None:
                                model.crm_distill.replay.load_state_dict(ck_cd["replay_state"])
                            if _is_forcing_shifted(ck_cd.get("forcing_sig")):
                                model.crm_distill.ema_val_rmse_thm = max(float(model.crm_distill.ema_val_rmse_thm), 0.85)
                                print(
                                    "  [OSSP Forcing Shift] Detected GHG/aerosol forcing change on CRM resume: "
                                    "retained converged recency ring/reservoir/weights and raised ema_val_rmse_thm to >= 0.85.",
                                    flush=True,
                                )
                            if not _miss_c:
                                _opt_state_load_device(getattr(model.crm_distill, "optimizer", None), ck_cd.get("opt_state"), device)
                            if getattr(model.crm_distill, "optimizer", None) is not None and model.crm_distill.optimizer.param_groups:
                                model.crm_distill._last_lr = float(model.crm_distill.optimizer.param_groups[0]["lr"])
                        for _ck_arr in ("cohort_id", "last_uncertainty", "shadow_map_sum", "shadow_map_cnt"):
                            _cv = ck_cd.get(_ck_arr)
                            _cur_v = getattr(model.crm_distill, _ck_arr, None)
                            if isinstance(_cv, torch.Tensor) and (_cur_v is None or tuple(_cv.shape) == tuple(_cur_v.shape)):
                                if is_same_res_atm_perm and atm_h_idx is not None and int(_cv.shape[-1]) == nc_old:
                                    _cv = _remap_horizontal_tensor(_cv.cpu(), atm_h_idx, nc_old)
                                if _ck_arr == "cohort_id":
                                    _st_act = max(int(model.crm_distill.stride), 1)
                                    _exp_u = min(_st_act, int(_cv.numel()))
                                    _cv_i = _cv.detach().cpu().to(dtype=torch.int64)
                                    _ok_cid = _exp_u == 0 or (
                                        int(_cv_i.min().item()) == 0
                                        and int(_cv_i.max().item()) == _exp_u - 1
                                        and int(_cv_i.unique().numel()) == _exp_u
                                    )
                                    if not _ok_cid:
                                        print(
                                            f"  [OSSP Cohort Rebuild] CRM checkpoint cohort_id "
                                            f"(unique={int(_cv_i.unique().numel())}, max={int(_cv_i.max().item())}) "
                                            f"!= active stride={_st_act}; retaining fresh stratified cohort_id.",
                                            flush=True,
                                        )
                                        model.crm_distill._cohort_members_cache = None  # type: ignore[attr-defined]
                                        model.crm_distill._sel_cache = None  # type: ignore[attr-defined]
                                        continue
                                setattr(model.crm_distill, _ck_arr, _cv.to(device=device))
                                if _ck_arr == "cohort_id":
                                    model.crm_distill._cohort_members_cache = None  # type: ignore[attr-defined]
                                    model.crm_distill._sel_cache = None  # type: ignore[attr-defined]
                        for _mk in ("mem_prec_fast", "mem_prec_slow", "mem_buoy_slow"):
                            _mv = ck_cd.get(_mk)
                            if isinstance(_mv, torch.Tensor) and int(_mv.numel()) == model.crm_distill.n_cells:
                                if is_same_res_atm_perm and atm_h_idx is not None:
                                    _mv = _mv.cpu().index_select(0, atm_h_idx)
                                setattr(model.crm_distill, _mk, _mv.to(device=device))
                except Exception:
                    # Architecture width changed: start student fresh with warmup automatically
                    pass
        if ckpt.get("rad_distill") is not None and getattr(model, "rad_distill", None) is not None:
            ck_rd = ckpt["rad_distill"]
            ckpt_fv = int(ck_rd.get("feature_version", 1))
            cur_fv = int(getattr(model.rad_distill, "feature_version", 3))
            ckpt_rv = int(ck_rd.get("closure_version", 3))
            cur_rv = int(getattr(__import__("aoba.crm_self_distill", fromlist=["RAD_CLOSURE_VERSION"]), "RAD_CLOSURE_VERSION", 5))
            if ckpt_fv != cur_fv or ckpt_rv != cur_rv:
                print(
                    f"  [RAD-OSSP] Checkpoint rad_distill (fv={ckpt_fv}, cv={ckpt_rv}) != current (fv={cur_fv}, cv={cur_rv}); "
                    "reinitializing rad_distill for clean warmup."
                )
            else:
                try:
                    _ok_rn, _miss_r = _load_ossp_net_warm(model.rad_distill.net, ck_rd["net_state"], device)
                    if not _ok_rn:
                        raise ValueError("Incompatible Rad OSSP checkpoint keys")
                    if getattr(model.rad_distill, "ema_net", None) is not None:
                        _ema_src_r = ck_rd.get("ema_net_state") or ck_rd["net_state"]
                        _ok_re, _ = _load_ossp_net_warm(model.rad_distill.ema_net, _ema_src_r, device)
                        if not _ok_re:
                            raise ValueError("Incompatible Rad OSSP EMA checkpoint keys")
                    if (nc_old != nc_new) or needs_subremap:
                        model.rad_distill.steps_seen = 0
                        model.rad_distill.grad_updates = 0
                        model.rad_distill.ema_loss = 1.0
                        model.rad_distill.ema_val_rmse_olr = 99.0
                        model.rad_distill.ema_val_rmse_asr = 99.0
                    else:
                        _rad_changed = _is_physics_shifted(ck_rd.get("physics_sig"), _cur_phys_sigs["rad"])
                        if _rad_changed:
                            _rad_phys_shifted = True
                            model.rad_distill.steps_seen = 0
                            model.rad_distill.grad_updates = 0
                            model.rad_distill.ema_loss = 0.5
                            model.rad_distill.ema_val_rmse_olr = 15.0
                            model.rad_distill.ema_val_rmse_asr = 20.0
                            print(
                                f"  [OSSP Physics Shift] Rad parameters changed ({', '.join(_rad_changed[:8])}): "
                                "retained warm weights, flushed stale replay/opt state, and restarted tf=100% warmup convergence.",
                                flush=True,
                            )
                        else:
                            model.rad_distill.steps_seen = int(ck_rd.get("steps_seen", model.rad_distill.warmup_steps))
                            model.rad_distill.grad_updates = int(ck_rd.get("grad_updates", 0))
                            model.rad_distill.ema_loss = float(ck_rd.get("ema_loss", 1.0))
                            model.rad_distill.ema_val_rmse_olr = float(ck_rd.get("ema_val_rmse_olr", 99.0))
                            model.rad_distill.ema_val_rmse_asr = float(ck_rd.get("ema_val_rmse_asr", 99.0))
                            if ck_rd.get("replay_state") is not None:
                                model.rad_distill.replay.load_state_dict(ck_rd["replay_state"])
                            if _is_forcing_shifted(ck_rd.get("forcing_sig")):
                                model.rad_distill.replay.ring_size = 0
                                model.rad_distill.replay.write_ptr = 0
                                model.rad_distill.ema_val_rmse_olr = max(float(model.rad_distill.ema_val_rmse_olr), 15.0)
                                model.rad_distill.ema_val_rmse_asr = max(float(model.rad_distill.ema_val_rmse_asr), 20.0)
                                print(
                                    "  [RAD-OSSP Forcing Shift] Detected GHG/aerosol forcing change on Rad resume: "
                                    "cleared recency ring (reservoir & weights retained) and raised OLR/ASR RMSE triggers.",
                                    flush=True,
                                )
                            if not _miss_r:
                                _opt_state_load_device(getattr(model.rad_distill, "optimizer", None), ck_rd.get("opt_state"), device)
                            if getattr(model.rad_distill, "optimizer", None) is not None and model.rad_distill.optimizer.param_groups:
                                model.rad_distill._last_lr = float(model.rad_distill.optimizer.param_groups[0]["lr"])
                        for _rk_arr in ("cohort_id", "last_uncertainty", "shadow_map_sum", "shadow_map_cnt"):
                            _rv = ck_rd.get(_rk_arr)
                            _cur_r = getattr(model.rad_distill, _rk_arr, None)
                            if isinstance(_rv, torch.Tensor) and (_cur_r is None or tuple(_rv.shape) == tuple(_cur_r.shape)):
                                if is_same_res_atm_perm and atm_h_idx is not None and int(_rv.shape[-1]) == nc_old:
                                    _rv = _remap_horizontal_tensor(_rv.cpu(), atm_h_idx, nc_old)
                                if _rk_arr == "cohort_id":
                                    _st_act_r = max(int(model.rad_distill.stride), 1)
                                    _exp_u_r = min(_st_act_r, int(_rv.numel()))
                                    _rv_i = _rv.detach().cpu().to(dtype=torch.int64)
                                    _ok_rid = _exp_u_r == 0 or (
                                        int(_rv_i.min().item()) == 0
                                        and int(_rv_i.max().item()) == _exp_u_r - 1
                                        and int(_rv_i.unique().numel()) == _exp_u_r
                                    )
                                    if not _ok_rid:
                                        print(
                                            f"  [OSSP Cohort Rebuild] Rad checkpoint cohort_id "
                                            f"(unique={int(_rv_i.unique().numel())}, max={int(_rv_i.max().item())}) "
                                            f"!= active stride={_st_act_r}; retaining fresh stratified cohort_id.",
                                            flush=True,
                                        )
                                        model.rad_distill._cohort_members_cache = None  # type: ignore[attr-defined]
                                        model.rad_distill._sel_cache = None  # type: ignore[attr-defined]
                                        continue
                                setattr(model.rad_distill, _rk_arr, _rv.to(device=device))
                                if _rk_arr == "cohort_id":
                                    model.rad_distill._cohort_members_cache = None  # type: ignore[attr-defined]
                                    model.rad_distill._sel_cache = None  # type: ignore[attr-defined]
                except Exception:
                    pass
        # Self-heal OSSP schedule/metrics if an earlier same-resolution Hilbert remap reset `steps_seen`/`ema_val_rmse_*`
        # while an adjacent monthly `ossp_weights_M*.pt` snapshot in the same year directory holds converged active metrics.
        if not needs_vremap and (nc_old == nc_new) and not needs_subremap:
            _rd_h = getattr(model, "rad_distill", None)
            _cd_h = getattr(model, "crm_distill", None)
            _ld_h = getattr(model, "lightning_distill", None)
            _need_rad_heal = (
                (not _rad_phys_shifted)
                and _rd_h is not None
                and int(getattr(_rd_h, "steps_seen", 0)) < 500
                and (
                    float(getattr(_rd_h, "ema_val_rmse_olr", 99.0)) > 4.0
                    or float(getattr(_rd_h, "ema_val_rmse_asr", 99.0)) > 6.0
                )
            )
            _need_lgt_heal = (not _lgt_phys_shifted) and _ld_h is not None and int(getattr(_ld_h, "grad_updates", 0)) < 50
            if (_need_rad_heal or _need_lgt_heal) and path.parent.exists():
                _snaps = sorted(path.parent.glob("ossp_weights_M*.pt"))
                if _snaps:
                    try:
                        _snap = torch.load(_snaps[-1], map_location="cpu", weights_only=False)
                        _healed_parts: list[str] = []
                        _s_rd = _snap.get("rad_distill") if isinstance(_snap, dict) else None
                        _cur_rad_ver = int(getattr(__import__("aoba.crm_self_distill", fromlist=["RAD_CLOSURE_VERSION"]), "RAD_CLOSURE_VERSION", 5))
                        if (
                            _need_rad_heal
                            and _rd_h is not None
                            and isinstance(_s_rd, dict)
                            and int(_s_rd.get("feature_version", 1)) == int(getattr(_rd_h, "feature_version", 2))
                            and int(_s_rd.get("closure_version", -1)) == _cur_rad_ver
                            and int(_s_rd.get("grad_updates", 0)) >= 1000
                            and float(_s_rd.get("ema_val_rmse_olr", 99.0)) <= 6.0
                            and not _is_forcing_shifted(_s_rd.get("forcing_sig"))
                            and not _is_physics_shifted(_s_rd.get("physics_sig"), _cur_phys_sigs["rad"])
                            and isinstance(_s_rd.get("net_state"), dict)
                        ):
                            _rd_h.net.load_state_dict({k: v.to(device=device) for k, v in _s_rd["net_state"].items()}, strict=False)
                            if getattr(_rd_h, "ema_net", None) is not None:
                                _s_rd_ema = _s_rd.get("ema_net_state")
                                if isinstance(_s_rd_ema, dict):
                                    _rd_h.ema_net.load_state_dict({k: v.to(device=device) for k, v in _s_rd_ema.items()}, strict=False)
                                else:
                                    _rd_h.ema_net.load_state_dict(_rd_h.net.state_dict(), strict=False)
                            _rd_h.steps_seen = max(int(_rd_h.steps_seen), int(_s_rd["steps_seen"]))
                            _rd_h.grad_updates = max(int(_rd_h.grad_updates), int(_s_rd["grad_updates"]))
                            _rd_h.ema_loss = float(_s_rd.get("ema_loss", _rd_h.ema_loss))
                            _rd_h.ema_val_rmse_olr = min(float(_rd_h.ema_val_rmse_olr), float(_s_rd["ema_val_rmse_olr"]))
                            _rd_h.ema_val_rmse_asr = min(float(_rd_h.ema_val_rmse_asr), float(_s_rd["ema_val_rmse_asr"]))
                            _healed_parts.append(
                                f"Rad(steps={_rd_h.steps_seen}, OLR={_rd_h.ema_val_rmse_olr:.2f}, ASR={_rd_h.ema_val_rmse_asr:.2f})"
                            )
                        _s_cd = _snap.get("crm_distill") if isinstance(_snap, dict) else None
                        _cur_crm_ver = int(getattr(__import__("aoba.crm_self_distill", fromlist=["CRM_DISTILL_CLOSURE_VERSION"]), "CRM_DISTILL_CLOSURE_VERSION", 59))
                        if (
                            (not _crm_phys_shifted)
                            and _cd_h is not None
                            and int(getattr(_cd_h, "steps_seen", 0)) < 500
                            and isinstance(_s_cd, dict)
                            and int(_s_cd.get("closure_version", -1)) == _cur_crm_ver
                            and int(_s_cd.get("grad_updates", 0)) >= 500
                            and isinstance(_s_cd.get("net_state"), dict)
                        ):
                            _cd_h.net.load_state_dict({k: v.to(device=device) for k, v in _s_cd["net_state"].items()}, strict=False)
                            if getattr(_cd_h, "ema_net", None) is not None:
                                _s_cd_ema = _s_cd.get("ema_net_state")
                                if isinstance(_s_cd_ema, dict):
                                    _cd_h.ema_net.load_state_dict({k: v.to(device=device) for k, v in _s_cd_ema.items()}, strict=False)
                                else:
                                    _cd_h.ema_net.load_state_dict(_cd_h.net.state_dict(), strict=False)
                            _cd_h.steps_seen = max(int(_cd_h.steps_seen), int(_s_cd["steps_seen"]))
                            _cd_h.grad_updates = max(int(_cd_h.grad_updates), int(_s_cd["grad_updates"]))
                            _cd_h.ema_val_rmse_thm = min(float(_cd_h.ema_val_rmse_thm), float(_s_cd.get("ema_val_rmse_thm", 1.0)))
                            _healed_parts.append(f"CRM(steps={_cd_h.steps_seen}, dTh={_cd_h.ema_val_rmse_thm:.3f}K)")
                        _s_ld = _snap.get("lightning_distill") if isinstance(_snap, dict) else None
                        if (
                            _need_lgt_heal
                            and _ld_h is not None
                            and isinstance(_s_ld, dict)
                            and int(_s_ld.get("lgt_version", 1)) == int(__import__("aoba.lightning_explicit", fromlist=["LIGHTNING_DISTILL_VERSION"]).LIGHTNING_DISTILL_VERSION)
                            and int(_s_ld.get("grad_updates", 0)) >= 200
                            and not _is_forcing_shifted(_s_ld.get("forcing_sig"))
                            and not _is_physics_shifted(_s_ld.get("physics_sig"), _cur_phys_sigs["lightning"])
                            and isinstance(_s_ld.get("net_state"), dict)
                        ):
                            _ld_h.net.load_state_dict({k: v.to(device=device) for k, v in _s_ld["net_state"].items()}, strict=False)
                            if getattr(_ld_h, "ema_net", None) is not None:
                                _s_ld_ema = _s_ld.get("ema_net_state")
                                if isinstance(_s_ld_ema, dict):
                                    _ld_h.ema_net.load_state_dict({k: v.to(device=device) for k, v in _s_ld_ema.items()}, strict=False)
                                else:
                                    _ld_h.ema_net.load_state_dict(_ld_h.net.state_dict(), strict=False)
                            if getattr(_ld_h, "act_seen_gpu", None) is not None and int(_s_ld.get("act_seen", 0)) > 0:
                                _ld_h.act_seen_gpu.fill_(int(_s_ld["act_seen"]))
                            _ld_h.steps_seen = int(_s_ld.get("steps_seen", 0))
                            _ld_h.grad_updates = int(_s_ld.get("grad_updates", 0))
                            _ld_h.teacher_frac_last = float(_s_ld.get("teacher_frac_last", 1.0))
                            _ld_h.ema_loss = float(_s_ld.get("ema_loss", 0.0))
                            _ld_h.ema_val_corr = float(_s_ld.get("ema_val_corr", 0.0))
                            if getattr(_ld_h, "ema_val_corr_gpu", None) is not None and _ld_h.ema_val_corr != 0.0:
                                _ld_h.ema_val_corr_gpu.fill_(_ld_h.ema_val_corr)
                                if getattr(_ld_h, "ema_val_corr_valid_gpu", None) is not None:
                                    _ld_h.ema_val_corr_valid_gpu.fill_(1.0)
                            _healed_parts.append(f"Lgt(grad={_ld_h.grad_updates}, r={_ld_h.ema_val_corr:.2f})")
                        if _healed_parts:
                            print(
                                f"  [OSSP Self-Heal] Recovered converged OSSP state from {_snaps[-1].name}: "
                                + ", ".join(_healed_parts),
                                flush=True,
                            )
                    except Exception:
                        pass
    if getattr(model, "sparse_crm_pool", None) is not None:
        pool_dst = model.sparse_crm_pool
        ck_sp = ckpt.get("sparse_crm_pool")
        restored_pool = False
        if (
            ck_sp is not None
            and (not needs_hremap or is_same_res_atm_perm)
            and not needs_vremap
            and not needs_subremap
            and int(ck_sp.get("ny_full", -1)) == int(pool_dst.ny_full)
            and int(ck_sp.get("nx_full", -1)) == int(pool_dst.nx_full)
            and int(ck_sp.get("n_pool", -1)) == int(pool_dst.n_pool)
        ):
            try:
                for k, v in ck_sp["crm"].items():
                    if isinstance(v, torch.Tensor):
                        setattr(pool_dst.crm, k, v.to(device=device))
                    else:
                        setattr(pool_dst.crm, k, v)
                pool_dst.q_rad = ck_sp["q_rad"].to(device=device)
                _sp_sids = ck_sp["slot_cell_ids"].cpu().to(torch.int64)
                if is_same_res_atm_perm:
                    if inv_atm_h_idx is not None:
                        _sp_sids = torch.where(_sp_sids >= 0, inv_atm_h_idx[_sp_sids.clamp(min=0)], _sp_sids)
                    else:
                        _sp_sids = torch.full_like(_sp_sids, -1)
                pool_dst.slot_cell_ids = _sp_sids.to(device=device, dtype=torch.int64)
                _sp_age = ck_sp.get("slot_age_cpu")
                if isinstance(_sp_age, torch.Tensor) and int(_sp_age.numel()) == int(pool_dst.n_pool):
                    pool_dst.slot_age_cpu = [int(a) for a in _sp_age.detach().cpu().tolist()]
                elif isinstance(_sp_age, (list, tuple)) and len(_sp_age) == int(pool_dst.n_pool):
                    pool_dst.slot_age_cpu = [int(a) for a in _sp_age]
                _sp_strat = ck_sp.get("slot_is_strat_cpu")
                if isinstance(_sp_strat, (list, tuple)) and len(_sp_strat) == int(pool_dst.n_pool):
                    pool_dst.slot_is_strat_cpu = [bool(x) for x in _sp_strat]
                pool_dst.q_rad_valid = bool(ck_sp.get("q_rad_valid", False)) and bool((_sp_sids >= 0).any())
                restored_pool = True
            except Exception:
                restored_pool = False
        if not restored_pool:
            # Cross-grid / resolution remap or legacy checkpoint: repopulate slots cleanly from remapped tile CRM
            pool_dst.slot_cell_ids.fill_(-1)
            pool_dst.q_rad_valid = False
    if is_same_res_atm_perm and atm_h_idx is not None:
        ckpt["_same_res_atm_perm"] = atm_h_idx
    return ckpt


_OCEAN_SFC_KEYS: tuple[str, ...] = (
    "t_ocean_ml", "t_ocean_ml_comp", "u_star_ocean", "m_seaice", "t_seaice", "t_seaice_layers", "swe_seaice",
    "s_ocean_ml", "f_pond",
)


def _load_ocean_only_restart_into_model(model: AOBAState, path: Path, device: torch.device) -> dict[str, Any]:
    """Restore ONLY ocean (3D OGCM + BGC + 1.5L Ekman-SW) & sea-ice states with universal grid remap.

    Leaves atmosphere, CRM, land, biosphere, dust, ozone, and ice-sheet states at fresh initial conditions.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.sim_time_sec = float(ckpt.get("sim_time_sec", 0.0))
    model.step_count = int(ckpt.get("step_count", 0))

    mesh_coords = ckpt.get("mesh_coords") or {}
    ck_atmos = ckpt.get("atmos")
    has_atm_in_ck = ck_atmos is not None
    nc_old = int(ck_atmos.rho_d.shape[1]) if has_atm_in_ck else int(model.mesh.n_cells)
    nc_new = int(model.mesh.n_cells)
    needs_hremap = has_atm_in_ck and (nc_old != nc_new)

    old_atm_xyz: torch.Tensor | None = mesh_coords.get("atm_xyz") if has_atm_in_ck else None
    old_atm_st: torch.Tensor | None = mesh_coords.get("atm_st") if has_atm_in_ck else None
    if has_atm_in_ck and old_atm_st is None and isinstance(ckpt.get("sfc"), dict):
        old_atm_st = ckpt["sfc"].get("surf_type")
    atm_h_idx: torch.Tensor | None = None
    if needs_hremap:
        if old_atm_xyz is None or int(old_atm_xyz.shape[0]) != nc_old:
            from aoba.scvt_mesh import build_scvt_mesh

            old_atm_xyz = build_scvt_mesh(_infer_glevel_from_ncells(nc_old), use_earth2014=False, device=torch.device("cpu")).xyz_cell.cpu()
        atm_h_idx = _build_surface_aware_remap_idx(
            old_atm_xyz, old_atm_st, model.mesh.xyz_cell.cpu(), model.mesh.surf_type.cpu()
        )

    ocn_mesh_act = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
    ocn_sfc_act = model.ocn_sfc if model.ocn_sfc is not None else model.sfc
    ocn_dev = ocn_mesh_act.area_cell.device

    def _copy_ocean_sfc_fields(dst_sfc, src_dict: dict[str, Any], h_idx: torch.Tensor | None, n_src: int, n_sub_new: int = 1, dst_dev: torch.device = ocn_dev) -> None:
        for k in _OCEAN_SFC_KEYS:
            if k not in src_dict or not hasattr(dst_sfc, k):
                continue
            v = src_dict[k]
            if not isinstance(v, torch.Tensor):
                continue
            if h_idx is not None or n_sub_new != 1:
                rem = _remap_horizontal_tensor(v.cpu(), h_idx, n_src, 1, n_sub_new).to(device=dst_dev)
            else:
                rem = v.to(device=dst_dev)
            tgt = getattr(dst_sfc, k)
            if isinstance(tgt, torch.Tensor) and tgt.shape == rem.shape:
                setattr(dst_sfc, k, rem)

    ocn_nc_new = int(ocn_mesh_act.n_cells)
    ck_ocn_sfc = ckpt.get("ocn_sfc")
    is_offline_ocn_sfc = (ck_ocn_sfc is None) and (not has_atm_in_ck) and (ckpt.get("ogcm") is not None)
    src_ocn_sfc = ck_ocn_sfc if ck_ocn_sfc is not None else ckpt.get("sfc", {})

    # 1. Ocean surface & sea-ice fields on active ocean mesh
    if src_ocn_sfc and "t_ocean_ml" in src_ocn_sfc:
        src_n_ocn = int(src_ocn_sfc["t_ocean_ml"].shape[-1])
        if src_n_ocn == ocn_nc_new:
            _copy_ocean_sfc_fields(ocn_sfc_act, src_ocn_sfc, None, src_n_ocn)
        else:
            src_xyz = mesh_coords.get("ocn_xyz") if (ck_ocn_sfc is not None or is_offline_ocn_sfc) else old_atm_xyz
            src_st = mesh_coords.get("ocn_st") if (ck_ocn_sfc is not None or is_offline_ocn_sfc) else old_atm_st
            if src_st is None:
                src_st = src_ocn_sfc.get("surf_type")
            if src_xyz is None or int(src_xyz.shape[0]) != src_n_ocn:
                from aoba.scvt_mesh import build_scvt_mesh

                src_m = build_scvt_mesh(_infer_glevel_from_ncells(src_n_ocn), use_earth2014=False, device=torch.device("cpu"))
                src_xyz = src_m.xyz_cell.cpu()
                if src_st is None:
                    src_st = src_m.surf_type.cpu()
            ocn_sfc_h_idx = _build_surface_aware_remap_idx(
                src_xyz, src_st, ocn_mesh_act.xyz_cell.cpu(), ocn_mesh_act.surf_type.cpu()
            )
            _copy_ocean_sfc_fields(ocn_sfc_act, src_ocn_sfc, ocn_sfc_h_idx, src_n_ocn)

    # 2. 1.5-layer Ekman-SW ocean state (`model.ocn`)
    if ckpt.get("ocn") is not None and model.ocn is not None:
        if not needs_hremap:
            for k, v in ckpt["ocn"].items():
                setattr(model.ocn, k, v.to(device=device) if isinstance(v, torch.Tensor) else v)
        else:
            for k, v in ckpt["ocn"].items():
                if not isinstance(v, torch.Tensor):
                    setattr(model.ocn, k, v)
                elif v.ndim >= 1 and int(v.shape[-1]) == nc_old:
                    setattr(model.ocn, k, _remap_horizontal_tensor(v.cpu(), atm_h_idx, nc_old).to(device=device))
                elif k == "u_sw_edge" and hasattr(model.ocn, k) and isinstance(getattr(model.ocn, k), torch.Tensor):
                    setattr(model.ocn, k, torch.zeros_like(getattr(model.ocn, k)))

    # 3. 3D OGCM (+ BGC + EVP-ITD sea ice) with universal (ocean_glevel, ocean_nz) remapping
    if model.ogcm is not None:
        from contextlib import nullcontext

        _ocn_ctx = torch.cuda.device(ocn_dev) if ocn_dev.type == "cuda" else nullcontext()
        ck_og = ckpt.get("ogcm")
        ck_og_nc = int(ck_og["eta"].shape[0]) if (ck_og is not None and "eta" in ck_og and isinstance(ck_og["eta"], torch.Tensor)) else -1
        ck_og_nz = int(ck_og.get("nz_ocn", -1)) if ck_og is not None else -1
        if ck_og is not None and ck_og_nz == model.ogcm.nz_ocn and ck_og_nc == ocn_nc_new:
            for k, v in ck_og.items():
                if k == "_static_cache":
                    continue
                if k == "_bgc_stride_phase":
                    setattr(model.ogcm, "_bgc_stride_phase", int(v) if v is not None else 0)
                    continue
                if k == "_bgc_flux_acc":
                    if isinstance(v, (tuple, list)) and len(v) == 10:
                        setattr(model.ogcm, "_bgc_flux_acc", tuple(t.to(device=ocn_dev) if isinstance(t, torch.Tensor) else t for t in v))
                        setattr(model.ogcm, "_bgc_flux_acc_spec", (int(model.ogcm.nz_ocn), int(ocn_nc_new), int(ocn_mesh_act.n_edges), str(ocn_dev), str(model.ogcm.temp.dtype)))
                    else:
                        setattr(model.ogcm, "_bgc_flux_acc", None)
                        setattr(model.ogcm, "_bgc_flux_acc_spec", None)
                    continue
                if k in ("bgc", "seaice_evp"):
                    sub_target = getattr(model.ogcm, k, None)
                    if v is not None and sub_target is not None:
                        sub_items = v.items() if isinstance(v, dict) else v.__dict__.items()
                        for bk, bv in sub_items:
                            setattr(sub_target, bk, bv.to(device=ocn_dev) if isinstance(bv, torch.Tensor) else bv)
                    continue
                setattr(model.ogcm, k, v.to(device=ocn_dev) if isinstance(v, torch.Tensor) else v)
            _t_frz_3d = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(model.ogcm.sal, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
            model.ogcm.temp = torch.clamp(torch.maximum(model.ogcm.temp, _t_frz_3d), max=348.15)
            wet0_mask = model.ogcm.wet_c[0] > 0.5
            if int(model.ocn_flux_accum.get("count", 0)) == 0:
                ocn_sfc_act.t_ocean_ml = torch.where(wet0_mask, model.ogcm.temp[0], ocn_sfc_act.t_ocean_ml)
            ocn_sfc_act.t_ocean_ml = torch.clamp(torch.maximum(ocn_sfc_act.t_ocean_ml, _t_frz_3d[0]), max=348.15)
            with _ocn_ctx:
                ensure_ogcm_grid_state(ocn_mesh_act, model.ogcm, getattr(model.cfg, "ocean_grid_mode", "c"))
            print(f"  [Ocean-Only Restart] Restored 3D OGCM (nc={ocn_nc_new}, nz={model.ogcm.nz_ocn}) + sea ice; atmosphere/land kept fresh.", flush=True)
        elif ck_og is not None and "temp" in ck_og and "sal" in ck_og and ck_og_nc > 0 and ck_og_nz > 0:
            print(
                f"  [Ocean-Only Remap] Remapping 3D OGCM (nc={ck_og_nc}, nz={ck_og_nz}) "
                f"-> active grid (nc={ocn_nc_new}, nz={model.ogcm.nz_ocn}); atmosphere/land kept fresh...",
                flush=True,
            )
            ocn_xyz_old = mesh_coords.get("ocn_xyz")
            if ocn_xyz_old is None or int(ocn_xyz_old.shape[0]) != ck_og_nc:
                from aoba.scvt_mesh import build_scvt_mesh

                ocn_xyz_old = build_scvt_mesh(_infer_glevel_from_ncells(ck_og_nc), use_earth2014=False, device=torch.device("cpu")).xyz_cell.cpu()
            wet_old = ck_og.get("wet_c")
            if wet_old is None:
                wet_old = torch.ones_like(ck_og["temp"])
            wet0_old = mesh_coords.get("ocn_wet0")
            if wet0_old is None:
                wet0_old = wet_old[0]
            og_h_idx = (
                _build_wet_ocean_remap_idx(ocn_xyz_old, wet0_old, ocn_mesh_act.xyz_cell.cpu())
                if ck_og_nc != ocn_nc_new
                else None
            )
            z_old_ocn = ck_og.get("z_c")
            if z_old_ocn is None:
                z_old_ocn = mesh_coords.get("ocn_z_c")
            if z_old_ocn is None:
                z_old_ocn = torch.linspace(10.0, 4500.0, ck_og_nz)
            z_new_ocn = model.ogcm.z_c.cpu()

            model.ogcm.temp = _remap_ocean_3d_field(
                ck_og["temp"], wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=271.15, vmax=315.0
            ).to(device=ocn_dev)
            model.ogcm.sal = _remap_ocean_3d_field(
                ck_og["sal"], wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=5.0, vmax=45.0
            ).to(device=ocn_dev)
            if isinstance(ck_og.get("sal_init"), torch.Tensor):
                model.ogcm.sal_init = _remap_ocean_3d_field(
                    ck_og["sal_init"], wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=5.0, vmax=45.0
                ).to(device=ocn_dev)
            else:
                model.ogcm.sal_init = model.ogcm.sal.clone()
            model.ogcm.u_edge.zero_()
            if getattr(model.ogcm, "u_vert_xyz", None) is not None and model.ogcm.u_vert_xyz is not None:
                model.ogcm.u_vert_xyz.zero_()
            model.ogcm.u_baro.zero_()
            model.ogcm.eta.zero_()
            model.ogcm.w_vel.zero_()
            model.ogcm.t_comp.zero_()
            model.ogcm.s_comp.zero_()
            if isinstance(ck_og.get("eta_eustatic_m_t"), torch.Tensor) and model.ogcm.eta_eustatic_m_t is not None:
                model.ogcm.eta_eustatic_m_t.copy_(ck_og["eta_eustatic_m_t"].reshape(1).to(device=ocn_dev, dtype=model.ogcm.eta_eustatic_m_t.dtype))
            if isinstance(ck_og.get("eta_eustatic_comp_t"), torch.Tensor) and model.ogcm.eta_eustatic_comp_t is not None:
                model.ogcm.eta_eustatic_comp_t.copy_(ck_og["eta_eustatic_comp_t"].reshape(1).to(device=ocn_dev, dtype=model.ogcm.eta_eustatic_comp_t.dtype))
            if isinstance(model.ogcm.m_seaice_prev, torch.Tensor):
                model.ogcm.m_seaice_prev = ocn_sfc_act.m_seaice.clone()
            model.ogcm.swe_seaice_prev = ocn_sfc_act.swe_seaice.clone()
            if ck_og.get("rho_mean_init", 0.0):
                model.ogcm.rho_mean_init = float(ck_og["rho_mean_init"])
            if ck_og.get("rho_anom_thermo_init_mean", 0.0):
                model.ogcm.rho_anom_thermo_init_mean = float(ck_og["rho_anom_thermo_init_mean"])
            else:
                from aoba import constants as _C_og
                from aoba.ocean_ogcm import compute_seawater_density_anomaly

                _sal_r = model.ogcm.sal_init if model.ogcm.sal_init is not None else model.ogcm.sal
                _v64 = (model.ogcm.h_c * model.ogcm.wet_c.to(model.ogcm.h_c.dtype)).detach().cpu().to(torch.float64) * ocn_mesh_act.area_cell.detach().cpu().to(torch.float64).unsqueeze(0)
                _ra64 = compute_seawater_density_anomaly(
                    model.ogcm.temp.detach().cpu().to(torch.float64),
                    _sal_r.detach().cpu().to(torch.float64),
                    model.ogcm.z_c.detach().cpu().to(torch.float64).unsqueeze(1),
                )
                model.ogcm.rho_anom_thermo_init_mean = float((_v64 * _ra64).sum().item()) / max(float(_v64.sum().item()), 1.0)
                model.ogcm.rho_mean_init = float(_C_og.RHO_SEAWATER) + model.ogcm.rho_anom_thermo_init_mean
            wet0_mask = model.ogcm.wet_c[0] > 0.5
            ocn_sfc_act.t_ocean_ml = torch.where(wet0_mask, model.ogcm.temp[0], ocn_sfc_act.t_ocean_ml)
            if getattr(ocn_sfc_act, "s_ocean_ml", None) is not None and ocn_sfc_act.s_ocean_ml is not None:
                ocn_sfc_act.s_ocean_ml = torch.where(wet0_mask, model.ogcm.sal[0], ocn_sfc_act.s_ocean_ml)
            ck_bgc = ck_og.get("bgc")
            if ck_bgc is not None and model.ogcm.bgc is not None:
                bgc_items = ck_bgc.items() if isinstance(ck_bgc, dict) else ck_bgc.__dict__.items()
                for bk, bv in bgc_items:
                    if not isinstance(bv, torch.Tensor) or not hasattr(model.ogcm.bgc, bk):
                        continue
                    tgt = getattr(model.ogcm.bgc, bk)
                    if bk.endswith("_comp") and isinstance(tgt, torch.Tensor):
                        tgt.zero_()
                    elif bv.ndim == 2 and int(bv.shape[0]) == ck_og_nz and int(bv.shape[1]) == ck_og_nc:
                        rm_bgc = _remap_ocean_3d_field(
                            bv, wet_old, z_old_ocn, z_new_ocn, og_h_idx, model.ogcm.wet_c, vmin=0.0
                        )
                        setattr(model.ogcm.bgc, bk, rm_bgc.to(device=ocn_dev))
                    elif bv.ndim == 1 and int(bv.shape[0]) == ck_og_nc:
                        rm_1d = bv.cpu().index_select(0, og_h_idx) if og_h_idx is not None else bv.cpu()
                        setattr(model.ogcm.bgc, bk, (rm_1d * wet0_mask.cpu().to(rm_1d.dtype)).to(device=ocn_dev))
            with _ocn_ctx:
                if bool(model.cfg.enable_seaice_evp_itd):
                    from aoba.seaice_evp import init_seaice_evp_state

                    model.ogcm.seaice_evp = init_seaice_evp_state(ocn_sfc_act, ocn_mesh_act)
                ensure_ogcm_grid_state(ocn_mesh_act, model.ogcm, getattr(model.cfg, "ocean_grid_mode", "c"))

    # 4. Sync restarted SST / sea-ice onto host surface (`model.sfc` & `model.sfc_sub`) for step-0 coupling
    if model.ocn_sfc is not None and model.ocn_coupler is not None:
        from aoba.ocean_coupler import ocn_to_atm_mean, ocn_to_atm_mean_batch

        for k in ("t_ocean_ml", "t_ocean_ml_comp", "u_star_ocean", "m_seaice", "t_seaice", "t_seaice_layers", "swe_seaice", "s_ocean_ml", "f_pond"):
            if hasattr(model.ocn_sfc, k) and hasattr(model.sfc, k):
                v_ocn = getattr(model.ocn_sfc, k)
                if isinstance(v_ocn, torch.Tensor):
                    if v_ocn.ndim == 2:
                        setattr(model.sfc, k, ocn_to_atm_mean_batch(model.ocn_coupler, v_ocn))
                    else:
                        setattr(model.sfc, k, ocn_to_atm_mean(model.ocn_coupler, v_ocn))
    if model.sfc_sub is not None:
        from aoba.coupled_model import resolve_crm_sfc_tiles

        n_sfc_new = resolve_crm_sfc_tiles(model.cfg)
        host_ocean_dict = {k: getattr(model.sfc, k) for k in _OCEAN_SFC_KEYS if hasattr(model.sfc, k) and isinstance(getattr(model.sfc, k), torch.Tensor)}
        _copy_ocean_sfc_fields(model.sfc_sub, host_ocean_dict, None, nc_new, n_sub_new=n_sfc_new)
    return ckpt


_SUBGRID_2D_UNITS: dict[str, str] = {
    "lwp_sub": "kg m-2", "iwp_sub": "kg m-2", "w_max_sub": "m s-1",
    "precip_mm_day_sub": "mm day-1", "sw1_dir_sub": "W m-2", "sw1_dif_sub": "W m-2",
    "sw_dn_sub": "W m-2", "lw_dn_sub": "W m-2", "olr_sub": "W m-2", "shf_sub": "W m-2",
    "evap_mm_day_sub": "mm day-1", "gpp_sub": "umol m-2 s-1", "t_sfc_sub": "K",
    "m_seaice_sub": "kg m-2", "swe_land_sub": "kg m-2", "w_root_sub": "kg m-2", "lai_sub": "m2 m-2",
}


def _build_monthly_mean_xarray(
    model: AOBAState,
    sums: dict[str, torch.Tensor],
    count: int,
    *,
    include_2d: bool = True,
    include_3d: bool = True,
    include_subgrid_2d: bool = True,
) -> xr.Dataset:
    """Package accumulated time-mean 2D, 3D & subgrid 2D fields into a CF/UGRID Zarr Dataset."""
    inv = 1.0 / float(max(count, 1))
    mesh = model.mesh
    t_days = np.array([model.sim_time_sec / C.SECONDS_PER_DAY], dtype=np.float64)
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy())
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy())

    data_vars = {}
    units_2d = {
        "t_ocean_ml": "K", "t_canopy": "K", "m_seaice": "kg m-2", "swe_land": "kg m-2",
        "w_root": "kg m-2", "lai": "m2 m-2", "precip_mm_day": "mm day-1",
        "olr": "W m-2", "asr": "W m-2", "evap_mm_day": "mm day-1", "gpp": "umol m-2 s-1",
        # Complete-optimality EEO vegetation & cloud/sea-ice diagnostics for spin-up & paper verification
        "h_canopy": "m", "f_evg": "1", "f_c4": "1", "s_root_cap": "kg m-2",
        "vcmax25": "umol m-2 s-1", "chi_leaf": "1",
        "clt": "%", "cll": "%", "clm": "%", "clh": "%",
        "lwp": "kg m-2", "iwp": "kg m-2", "prw": "kg m-2",
        "siconc": "%", "sithick": "m",
        "tau_ngwd_col": "Pa", "tau_ogwd_col": "Pa",
        # Material cycles: terrestrial C/N, aerosols/dust, isotopes, trace gases, lightning/TLEs
        "c_veg": "kg C m-2", "c_soil": "kg C m-2",
        "npp_land": "kg C m-2 s-1", "ra_land": "kg C m-2 s-1", "rh_land": "kg C m-2 s-1", "nbp_land": "kg C m-2 s-1",
        "fire_c_flux": "kg C m-2 s-1", "burned_area_rate": "s-1",
        "n_veg": "kg N m-2", "n_soil": "kg N m-2", "n_min": "kg N m-2",
        "phi_n": "1", "f_root_alloc": "1",
        "bnf_flux": "kg N m-2 s-1", "n_leach_flux": "kg N m-2 s-1",
        "n_denit_flux": "kg N m-2 s-1", "n_dep_lnox": "kg N m-2 s-1",
        "aod_ss": "1", "aod_so4": "1", "aod_bc": "1", "aod_oc": "1",
        "ccn_aero_m3": "m-3", "dust_col_kgm2": "kg m-2",
        "emis_ss_kgm2s": "kg m-2 s-1", "emis_so4_kgm2s": "kg m-2 s-1",
        **{f"{f}_{sp}_kgm2s": "kg m-2 s-1" for f in ("emis", "drydep", "wetdep") for sp in ("ss", "so4", "bc", "oc", "dust")},
        **{f"load_{sp}_kgm2": "kg m-2" for sp in ("ss", "so4", "bc", "oc")},
        **{f"{f}_so2_kgm2s": "kg m-2 s-1" for f in ("emis", "drydep", "wetdep", "oxgas", "oxaq")},
        "so2_sfc_kgkg": "kg kg-1", "load_so2_kgm2": "kg m-2", "load_h2o2_kgm2": "kg m-2",
        "emis_rn222_bq_m2s": "Bq m-2 s-1", "drydep_pb210_bq_m2s": "Bq m-2 s-1", "wetdep_pb210_bq_m2s": "Bq m-2 s-1",
        "rn222_sfc_bq_kg": "Bq kg-1", "pb210_sfc_mbq_kg": "mBq kg-1", "rn222_col_bq_m2": "Bq m-2", "pb210_col_bq_m2": "Bq m-2",
        "o3_sfc_ppbv": "ppbv", "o3_tropo_du": "DU", "o3_drydep": "kg m-2 s-1",
        "co2_sfc_ppmv": "ppmv",
        "d18o_precip_permil": "permil", "d18o_snow_permil": "permil",
        "precip_iso_mm_day": "mm day-1", "d18o_precip_pw_permil": "permil",
        "river_discharge_m3s": "m3 s-1", "d18o_river_permil": "permil", "dd_river_permil": "permil",
        "d18o_lake_permil": "permil", "dd_lake_permil": "permil",
        "dd_precip_pw_permil": "permil", "dexcess_precip_pw_permil": "permil",
        "f_wetland": "1", "f_lake": "1", "h_lake": "m", "weath_alk_flux": "mol m-2 s-1",
        "t_sfc_sub_std": "K", "lai_sub_std": "m2 m-2", "lai_sub_max": "m2 m-2",
        "flash_tot_rate": "fl m-2 s-1", "flash_cg_rate": "fl m-2 s-1",
        "sprite_rate": "sprites m-2 s-1", "elves_rate": "elves m-2 s-1", "nlc_frac": "1",
        "population": "persons", "gdp": "TUSD_2015 yr-1", "bargaining_power_w": "1",
        "tfp_climate_level_mult": "1", "capital_disaster_depr": "yr-1",
    }
    long_names = {
        "d18o_precip_permil": "Precipitation d18O, precipitation-weighted over the output samples only (plain mean where P < 0.05 mm/day)",
        "precip_iso_mm_day": "Total precipitation averaged over every step (weight of the *_pw_permil fields)",
        "river_discharge_m3s": "Outflow of the river channel of each cell (weight of the *_river_permil fields)",
        "d18o_river_permil": "River water d18O, discharge-weighted over every step",
        "dd_river_permil": "River water dD, discharge-weighted over every step",
        "d18o_lake_permil": "Lake water d18O, weighted by lake area over every step",
        "dd_lake_permil": "Lake water dD, weighted by lake area over every step",
        "d18o_precip_pw_permil": "Precipitation-weighted mean d18O of precipitation (VSMOW); NaN where dry",
        "dd_precip_pw_permil": "Precipitation-weighted mean dD of precipitation (VSMOW); NaN where dry",
        "dexcess_precip_pw_permil": "Deuterium excess dD - 8 d18O of the precipitation-weighted means; NaN where dry",
    }
    units_2d_ocn = {
        "ocn_eta": "m",
        "ocn_sss": "psu",
        "ocn_h_bl": "m",
        "ocn_chl_sfc": "mg m-3",
        "ocn_chl_dcm_max": "mg m-3",
        "ocn_chl_dcm_depth": "m",
        "ocn_intpp": "mol C m-2 s-1",
        "ocn_epc100": "mol C m-2 s-1",
        "ocn_fgco2": "mol C m-2 s-1",
        "ocn_spco2": "uatm",
        "ocn_ph_sfc": "1",
        "ocn_fe_sfc": "umol m-3",
        "ocn_fgo2": "mol O2 m-2 s-1",
        "ocn_omz_frac": "1",
        "ocn_denit": "mol N m-2 s-1",
        "ocn_n2fix": "mol N m-2 s-1",
        "tau_x_sfc": "N m-2",
        "tau_y_sfc": "N m-2",
        "runoff_total": "kg m-2 s-1",
        "runoff_glacier": "kg m-2 s-1",
        "precip_snow_mm_day": "mm day-1",
        "sw1_dir_sfc": "W m-2",
        "sw1_dif_sfc": "W m-2",
        "sw2_dir_sfc": "W m-2",
        "sw2_dif_sfc": "W m-2",
        "lw_dn_sfc": "W m-2",
    }
    units_3d = {
        "temp": "K", "pres": "Pa", "q_v": "kg kg-1", "u_zonal": "m s-1", "v_merid": "m s-1",
        "rn222_bq_kg": "Bq kg-1", "pb210_mbq_kg": "mBq kg-1",
    }
    units_3d_ocn = {
        "ocn_temp": "K",
        "ocn_sal": "psu",
        "ocn_u_zonal": "m s-1",
        "ocn_v_merid": "m s-1",
        "ocn_w_vel": "m s-1",
        "ocn_dic": "mmol C m-3",
        "ocn_alk": "mmol eq m-3",
        "ocn_no3": "mmol N m-3",
        "ocn_o2": "mmol O2 m-3",
    }

    if include_2d:
        kg30, kg5 = diagnose_model_koppen_geiger(model)
        for name, unit in units_2d.items():
            if name in sums:
                if name == "d18o_precip_permil" and "_d18o_p_wnum" in sums and "precip_mm_day" in sums:
                    p_den = sums["precip_mm_day"] * inv
                    arith = sums[name] * inv
                    wt_val = sums["_d18o_p_wnum"] / torch.clamp(sums["precip_mm_day"], min=1.0e-6)
                    arr = torch.where(p_den > 0.05, wt_val, arith).detach().cpu().numpy()[None, :]
                else:
                    arr = (sums[name] * inv).detach().cpu().numpy()[None, :]
                attrs_v = {"units": unit}
                if name in long_names:
                    attrs_v["long_name"] = long_names[name]
                data_vars[name] = (("time", "n_cell"), arr, attrs_v)
        if model.ozone is not None and "o3_tco_du" in sums:
            data_vars["o3_tco_du"] = (("time", "n_cell"), (sums["o3_tco_du"] * inv).detach().cpu().numpy()[None, :], {"units": "DU"})
        if model.ogcm is not None:
            ocn_cell_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
            for name, unit in units_2d_ocn.items():
                if name in sums:
                    arr = (sums[name] * inv).detach().cpu().numpy()[None, :]
                    c_dim = ocn_cell_dim if name.startswith("ocn_") else "n_cell"
                    data_vars[name] = (("time", c_dim), arr, {"units": unit})
        if model.icesheet is not None:
            for name in ("h_ice", "z_topo_dyn"):
                if name in sums:
                    arr = (sums[name] * inv).detach().cpu().numpy()[None, :]
                    data_vars[name] = (("time", "n_cell"), arr, {"units": "m"})
        if getattr(model, "socioecon", None) is not None:
            se = model.socioecon
            data_vars["nation_id"] = (("time", "n_cell"), se.nation_id.detach().cpu().numpy().astype(np.int32)[None, :], {"long_name": "Contiguous HESM nation ID"})
            if se.n_nations > 0:
                lev = se.levers
                data_vars["nation_bargaining_power_w"] = (("time", "n_nation"), np.asarray(se.bargaining_power_w, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_carbon_tax_usd_tco2"] = (("time", "n_nation"), np.asarray(lev.carbon_tax_usd_tco2, dtype=np.float32)[None, :], {"units": "USD (tCO2)-1"})
                data_vars["nation_desulfurization_rate"] = (("time", "n_nation"), np.asarray(lev.desulfurization_rate, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_ndc_target_frac"] = (("time", "n_nation"), np.asarray(lev.ndc_target_frac, dtype=np.float32)[None, :], {"units": "1"})
                data_vars["nation_sai_so2_tg_yr"] = (("time", "n_nation"), np.asarray(lev.sai_so2_tg_yr, dtype=np.float32)[None, :], {"units": "Tg SO2 yr-1"})
                data_vars["nation_voter_approval"] = (("time", "n_nation"), np.asarray(se.voter_approval, dtype=np.float32)[None, :], {"units": "1"})
        data_vars["koppen_code"] = (("time", "n_cell"), kg30.detach().cpu().numpy()[None, :])
        data_vars["koppen_major"] = (("time", "n_cell"), kg5.detach().cpu().numpy()[None, :])
        if getattr(model, "crm_distill", None) is not None or getattr(model, "rad_distill", None) is not None:
            from aoba.crm_self_distill import consume_distill_shadow_maps

            sh_maps = consume_distill_shadow_maps(
                getattr(model, "crm_distill", None),
                getattr(model, "rad_distill", None),
                reset=False,
            )
            _sh_units = {
                "shadow_atm_dthm_k": "K",
                "shadow_atm_dprec_mmd": "mm day-1",
                "shadow_atm_unc": "1",
                "shadow_land_dthm0_k": "K",
                "shadow_land_dprec_mmd": "mm day-1",
                "shadow_rad_dolr_wm2": "W m-2",
                "shadow_rad_bias_olr_wm2": "W m-2",
                "shadow_land_dlwd_wm2": "W m-2",
                "shadow_land_dswd_wm2": "W m-2",
                "shadow_teacher_visits": "1",
            }
            for sk, sv in sh_maps.items():
                data_vars[sk] = (
                    ("time", "n_cell"),
                    sv.detach().cpu().numpy().astype(np.float32)[None, :],
                    {"units": _sh_units.get(sk, "1")},
                )
    if include_3d:
        for name, unit in units_3d.items():
            if name in sums:
                arr = (sums[name] * inv).detach().cpu().numpy()[None, :, :]
                data_vars[name] = (("time", "nz", "n_cell"), arr, {"units": unit})
        if model.ozone is not None and "o3_vmr" in sums:
            data_vars["o3_vmr"] = (("time", "nz", "n_cell"), (sums["o3_vmr"] * inv).detach().cpu().numpy()[None, :, :], {"units": "mol mol-1"})
        if model.ogcm is not None:
            ocn_cell_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
            for name, unit in units_3d_ocn.items():
                if name in sums:
                    arr = (sums[name] * inv).detach().cpu().numpy()[None, :, :]
                    data_vars[name] = (("time", "nz_ocn", ocn_cell_dim), arr, {"units": unit})
    if include_subgrid_2d:
        for name, unit in _SUBGRID_2D_UNITS.items():
            if name in sums:
                arr = (sums[name] * inv).detach().cpu().numpy()[None, :, :, :]
                data_vars[name] = (("time", "n_cell", "crm_y", "crm_x"), arr, {"units": unit})

    _, _, ny, nx = model.crm.rho_d.shape

    t_origin_m = f"days since {getattr(model.cfg, 'start_date', '2000-03-20') or '2000-03-20'} 00:00:00"
    coords: dict[str, Any] = {
        "time": ("time", t_days, {"units": t_origin_m}),
        "lat_cell": ("n_cell", lat_deg, {"units": "degrees_north"}),
        "lon_cell": ("n_cell", lon_deg, {"units": "degrees_east"}),
    }
    if model.ocn_mesh is not None:
        coords["lat_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lat_cell.detach().cpu().numpy()), {"units": "degrees_north"})
        coords["lon_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lon_cell.detach().cpu().numpy()), {"units": "degrees_east"})
    if include_3d:
        coords["nz"] = ("nz", model.vgrid.zeta_c.detach().cpu().numpy(), {"units": "m", "positive": "up"})
        if model.ogcm is not None:
            coords["nz_ocn"] = ("nz_ocn", model.ogcm.z_c.detach().cpu().numpy(), {"units": "m", "positive": "down"})
    if include_subgrid_2d:
        coords["crm_y"] = ("crm_y", np.arange(ny, dtype=np.float32) * model.crm.dy, {"units": "m"})
        coords["crm_x"] = ("crm_x", np.arange(nx, dtype=np.float32) * model.crm.dx, {"units": "m"})
    if getattr(model, "socioecon", None) is not None and model.socioecon.n_nations > 0:
        coords["n_nation"] = ("n_nation", np.arange(model.socioecon.n_nations, dtype=np.int32), {"long_name": "Contiguous HESM nation index"})

    m_attrs = {
        "Conventions": "CF-1.11 UGRID-1.0",
        "glevel": model.cfg.glevel,
        "co2_ppmv": model.cfg.co2_ppmv,
    }
    if getattr(model, "socioecon", None) is not None:
        gmeta = getattr(model.socioecon, "governance_meta", {}) or {}
        m_attrs.update({
            "hesm_enabled": 1,
            "hesm_governance_mode": str(getattr(model.cfg, "governance_mode", "heuristic")),
            "hesm_governance_backend": str(gmeta.get("backend_used", gmeta.get("backend", "heuristic"))),
            "hesm_gemma_model_path": str(getattr(model.cfg, "gemma_model_path", "")),
            "hesm_gemma_seed": int(getattr(model.cfg, "gemma_seed", 42)),
        })
    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs=m_attrs,
    )


def _format_ossp_ml_status(
    model: AOBAState,
    last_shadow_metrics: dict[str, float] | None = None,
    *,
    compact: bool = False,
) -> str:
    """Format zero-sync CPU-scalar OSSP ML training & rollout status for live/daily `run.log` lines."""
    sm = last_shadow_metrics or {}
    cd = getattr(model, "crm_distill", None)
    rd = getattr(model, "rad_distill", None)
    ld = getattr(model, "lightning_distill", None)
    parts: list[str] = []

    if cd is not None:
        steps = int(getattr(cd, "steps_seen", 0))
        wup = int(getattr(cd, "warmup_steps", 1))
        tf = float(getattr(cd, "teacher_frac_last", 1.0))
        grad = int(getattr(cd, "grad_updates", 0))
        lr = float(getattr(cd, "_last_lr", 0.0))
        dth = float(sm.get("atm_rmse_thm_k", getattr(cd, "ema_val_rmse_thm", float("nan"))))
        unc = float(sm.get("atm_unc_mean", float("nan")))
        if compact:
            st = f"ON({100.0 * tf:.1f}%)" if (steps >= wup and tf < 0.99) else f"WUP({steps}/{wup})"
            parts.append(f"CRM:{st}")
        else:
            mode = "WARMUP" if steps < wup else ("ACTIVE" if tf < 0.99 else "FULL-CRM")
            unc_s = f", unc={unc:.3f}" if math.isfinite(unc) else ""
            parts.append(f"CRM={mode}(tf={100.0 * tf:.1f}%, grad={grad}, lr={lr:.1e}, dTh={dth:.3f}K{unc_s})")

    if rd is not None:
        steps = int(getattr(rd, "steps_seen", 0))
        wup = int(getattr(rd, "warmup_steps", 1))
        tf = float(getattr(rd, "teacher_frac_last", 1.0))
        grad = int(getattr(rd, "grad_updates", 0))
        lr = float(getattr(rd, "_last_lr", 0.0))
        olr = float(sm.get("rad_rmse_olr_wm2", getattr(rd, "ema_val_rmse_olr", float("nan"))))
        asr = float(sm.get("rad_rmse_asr_wm2", getattr(rd, "ema_val_rmse_asr", float("nan"))))
        unc = float(sm.get("rad_unc_mean", float("nan")))
        if compact:
            if tf < 0.99:
                parts.append(f"Rad:ON({100.0 * tf:.1f}%)")
            elif steps < wup:
                parts.append(f"Rad:WUP({steps}/{wup})")
            else:
                parts.append(f"Rad:CONV(OLR={olr:.1f}/ASR={asr:.1f})")
        else:
            mode = "ACTIVE" if tf < 0.99 else ("WARMUP" if steps < wup else "CONVERGING")
            unc_s = f", unc={unc:.3f}" if math.isfinite(unc) else ""
            parts.append(
                f"Rad={mode}(tf={100.0 * tf:.1f}%, grad={grad}, lr={lr:.1e}, "
                f"OLR={olr:.1f}, ASR={asr:.1f}{unc_s})"
            )

    if ld is not None:
        if hasattr(ld, "sync_cpu_metrics"):
            ld.sync_cpu_metrics()
        wup = int(getattr(ld, "warmup_steps", 20))
        tf = float(getattr(ld, "teacher_frac_last", 1.0))
        grad = int(getattr(ld, "grad_updates", 0))
        corr = float(getattr(ld, "ema_val_corr", float("nan")))
        is_active = grad >= wup and tf < 0.99
        if compact:
            parts.append(f"Lgt:ON({100.0 * tf:.1f}%)" if is_active else f"Lgt:WUP({grad}/{wup})")
        else:
            mode = "ACTIVE" if is_active else "WARMUP"
            corr_s = f", r={corr:.2f}" if math.isfinite(corr) else ""
            parts.append(f"Lgt={mode}(tf={100.0 * tf:.1f}%, grad={grad}{corr_s})")

    if not parts:
        return ""
    return f" | ML[{' '.join(parts)}]" if compact else f"  [OSSP ML] {' | '.join(parts)}"


def _build_zonal_bin_matrix(
    mesh: Any,
    n_lat: int = 36,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Precompute area-weighted latitude-band projection matrix `W_zm [n_cell, n_lat]` on device."""
    dev = mesh.area_cell.device
    lat_deg = torch.rad2deg(mesh.lat_cell)
    dlat = 180.0 / float(n_lat)
    bin_idx = torch.clamp(((lat_deg + 90.0) / dlat).long(), 0, n_lat - 1)
    area = mesh.area_cell.to(torch.float32)
    w_mat = torch.zeros((mesh.n_cells, n_lat), device=dev, dtype=torch.float32)
    w_mat.scatter_(1, bin_idx.unsqueeze(1), area.unsqueeze(1))
    col_sum = w_mat.sum(dim=0, keepdim=True)
    w_mat = torch.where(col_sum > 0.0, w_mat / torch.clamp(col_sum, min=1.0e-30), torch.zeros_like(w_mat))
    lat_centers = (-90.0 + (np.arange(n_lat, dtype=np.float32) + 0.5) * dlat).astype(np.float32)
    return lat_centers, bin_idx, w_mat


def _parse_hf_levels(
    vgrid: Any,
    levels_str: str,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Map comma-separated target altitudes [km] to unique sorted nearest model vertical indices."""
    zc_km = (vgrid.zeta_c.detach().cpu().numpy() * 1.0e-3).astype(np.float64)
    targets: list[float] = []
    for tok in str(levels_str or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            targets.append(float(tok))
        except ValueError:
            continue
    if not targets:
        targets = [10.0, 20.0, 30.0, 50.0, 75.0]
    k_uniq = sorted({int(np.argmin(np.abs(zc_km - t))) for t in targets})
    k_np = np.array(k_uniq, dtype=np.int32)
    z_np = zc_km[k_np].astype(np.float32)
    k_dev = torch.tensor(k_uniq, device=vgrid.zeta_c.device, dtype=torch.long)
    return k_dev, z_np, k_np


def _compute_zonal_wave_snapshot(
    model: AOBAState,
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    temp_c: torch.Tensor,
    lat_bin_idx: torch.Tensor,
    w_zm: torch.Tensor,
    *,
    as_numpy: bool = True,
) -> dict[str, Any]:
    """Compute full-column (`0..z_top`) zonal-mean circulation, resolved wave/EP fluxes & GWD profiles."""
    w_c = 0.5 * (model.atmos.w[:-1] + model.atmos.w[1:])
    u_zm = u_c @ w_zm
    v_zm = v_c @ w_zm
    t_zm = temp_c @ w_zm
    w_mean = w_c @ w_zm

    u_p = u_c - u_zm.index_select(1, lat_bin_idx)
    v_p = v_c - v_zm.index_select(1, lat_bin_idx)
    t_p = temp_c - t_zm.index_select(1, lat_bin_idx)
    w_p = w_c - w_mean.index_select(1, lat_bin_idx)

    uw_zm = (u_p * w_p) @ w_zm
    vw_zm = (v_p * w_p) @ w_zm
    vt_zm = (v_p * t_p) @ w_zm
    uv_zm = (u_p * v_p) @ w_zm
    w_rms = torch.sqrt(torch.clamp((w_p * w_p) @ w_zm, min=0.0))
    t_rms = torch.sqrt(torch.clamp((t_p * t_p) @ w_zm, min=0.0))

    z_zero = torch.zeros_like(u_zm)
    du_ngwd = model.rad_cache.get("_du_ngwd", None)
    dv_ngwd = model.rad_cache.get("_dv_ngwd", None)
    du_ogwd = model.rad_cache.get("_du_ogwd", None)
    du_ngwd_zm = (du_ngwd @ w_zm) if du_ngwd is not None else z_zero
    dv_ngwd_zm = (dv_ngwd @ w_zm) if dv_ngwd is not None else z_zero
    du_ogwd_zm = (du_ogwd @ w_zm) if du_ogwd is not None else z_zero

    stacked_t = torch.stack(
        [
            u_zm, v_zm, t_zm, w_mean,
            uw_zm, vw_zm, vt_zm, uv_zm,
            w_rms, t_rms,
            du_ngwd_zm, dv_ngwd_zm, du_ogwd_zm,
        ],
        dim=0,
    ).detach().to(torch.float32)
    keys = (
        "u_zm", "v_zm", "temp_zm", "w_zm",
        "uw_eddy_zm", "vw_eddy_zm", "vt_eddy_zm", "uv_eddy_zm",
        "w_rms_zm", "t_rms_zm",
        "du_ngwd_zm", "dv_ngwd_zm", "du_ogwd_zm",
    )
    if as_numpy:
        stacked = stacked_t.cpu().numpy().astype(np.float32)
        return {k: stacked[i] for i, k in enumerate(keys)}
    return {k: stacked_t[i] for i, k in enumerate(keys)}


def _build_highfreq_xarray(
    model: AOBAState,
    times_days: list[float],
    buf_2d: dict[str, list[np.ndarray]],
    buf_upper: dict[str, list[np.ndarray]],
    z_hf_km: np.ndarray,
    k_hf_idx: np.ndarray,
) -> xr.Dataset:
    """Package buffered high-frequency 2D convective/wave & upper-air slices into CF/UGRID Zarr Dataset."""
    mesh = model.mesh
    t_arr = np.asarray(times_days, dtype=np.float64)
    lat_deg = np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float32)
    lon_deg = np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float32)
    units_2d = {"precip_mm_day": "mm day-1", "olr": "W m-2", "t2_k": "K"}
    units_up = {"temp_hf": "K", "u_hf": "m s-1", "v_hf": "m s-1", "w_hf": "m s-1"}
    data_vars: dict[str, Any] = {}
    for k, u in units_2d.items():
        if k in buf_2d and buf_2d[k]:
            data_vars[k] = (("time", "n_cell"), np.stack(buf_2d[k], axis=0).astype(np.float32), {"units": u})
    t_origin = f"days since {getattr(model.cfg, 'start_date', '2000-03-20') or '2000-03-20'} 00:00:00"
    cal_cf = getattr(model.calendar, "cf_calendar", "proleptic_gregorian")
    coords: dict[str, Any] = {
        "time": ("time", t_arr, {"units": t_origin, "calendar": cal_cf}),
        "lat_cell": ("n_cell", lat_deg, {"units": "degrees_north"}),
        "lon_cell": ("n_cell", lon_deg, {"units": "degrees_east"}),
    }
    if buf_upper and any(buf_upper.values()):
        for k, u in units_up.items():
            if k in buf_upper and buf_upper[k]:
                data_vars[k] = (("time", "nz_hf", "n_cell"), np.stack(buf_upper[k], axis=0).astype(np.float32), {"units": u})
        coords["nz_hf"] = ("nz_hf", z_hf_km.astype(np.float32), {"units": "km", "positive": "up"})
        coords["k_hf_idx"] = ("nz_hf", k_hf_idx.astype(np.int32), {"long_name": "0-based vertical model level index"})
    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs={
            "Conventions": "CF-1.11 UGRID-1.0",
            "glevel": model.cfg.glevel,
            "co2_ppmv": model.cfg.co2_ppmv,
            "z_top_m": float(model.vgrid.z_top),
            "crm_sponge_base_m": float(min(model.cfg.z_sponge_base, 26000.0) if model.vgrid.z_top > 32000.0 else model.cfg.z_sponge_base),
        },
    )


def _build_zonal_waves_xarray(
    model: AOBAState,
    times_days: list[float],
    buf_zw: dict[str, list[np.ndarray]],
    lat_deg_zm: np.ndarray,
) -> xr.Dataset:
    """Package buffered full-column zonal-mean wave, EP-flux & GWD profiles into a CF Zarr Dataset."""
    t_arr = np.asarray(times_days, dtype=np.float64)
    units_zw = {
        "u_zm": "m s-1", "v_zm": "m s-1", "temp_zm": "K", "w_zm": "m s-1",
        "uw_eddy_zm": "m2 s-2", "vw_eddy_zm": "m2 s-2",
        "vt_eddy_zm": "K m s-1", "uv_eddy_zm": "m2 s-2",
        "w_rms_zm": "m s-1", "t_rms_zm": "K",
        "du_ngwd_zm": "m s-2", "dv_ngwd_zm": "m s-2", "du_ogwd_zm": "m s-2",
    }
    data_vars: dict[str, Any] = {}
    for k, u in units_zw.items():
        if k in buf_zw and buf_zw[k]:
            data_vars[k] = (("time", "nz", "n_lat"), np.stack(buf_zw[k], axis=0).astype(np.float32), {"units": u})
    t_origin = f"days since {getattr(model.cfg, 'start_date', '2000-03-20') or '2000-03-20'} 00:00:00"
    cal_cf = getattr(model.calendar, "cf_calendar", "proleptic_gregorian")
    coords: dict[str, Any] = {
        "time": ("time", t_arr, {"units": t_origin, "calendar": cal_cf}),
        "nz": ("nz", model.vgrid.zeta_c.detach().cpu().numpy().astype(np.float32), {"units": "m", "positive": "up"}),
        "n_lat": ("n_lat", lat_deg_zm.astype(np.float32), {"units": "degrees_north"}),
    }
    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs={
            "Conventions": "CF-1.11",
            "glevel": model.cfg.glevel,
            "co2_ppmv": model.cfg.co2_ppmv,
            "z_top_m": float(model.vgrid.z_top),
            "crm_sponge_base_m": float(min(model.cfg.z_sponge_base, 26000.0) if model.vgrid.z_top > 32000.0 else model.cfg.z_sponge_base),
        },
    )


import threading as _threading

_PREVIEW_THREAD_LOCK = _threading.Lock()
_PREVIEW_THREAD: _threading.Thread | None = None


def _flush_live_preview_writer() -> None:
    """Wait for any pending background live-preview disk write to complete."""
    global _PREVIEW_THREAD
    with _PREVIEW_THREAD_LOCK:
        th = _PREVIEW_THREAD
    if th is not None and th.is_alive():
        th.join(timeout=10.0)


def _write_live_preview_atomic(
    model: AOBAState,
    out_path: Path,
    year: int,
    day_in_yr: float,
    sim_days: float,
    wall_s_per_day: float,
    t2_k_override: torch.Tensor | None = None,
    precip_mm_day_override: torch.Tensor | None = None,
    olr_override: torch.Tensor | None = None,
    lightning_override: torch.Tensor | None = None,
    sprite_override: torch.Tensor | None = None,
    elves_override: torch.Tensor | None = None,
    blue_jet_override: torch.Tensor | None = None,
    gigantic_jet_override: torch.Tensor | None = None,
    *,
    async_write: bool = False,
) -> None:
    """Atomically write lightweight 2D live-preview fields using a single batched GPU transfer."""
    global _PREVIEW_THREAD
    if async_write:
        with _PREVIEW_THREAD_LOCK:
            if _PREVIEW_THREAD is not None and _PREVIEW_THREAD.is_alive():
                return
    mesh = model.mesh
    if t2_k_override is None:
        _, _, temp0 = diagnose_pressure_temperature(
            model.atmos.rho_d[0:1], model.atmos.theta_m[0:1], model.atmos.q_v[0:1]
        )
        t_sfc = torch.where(mesh.surf_type == SURF_OCEAN, model.sfc.t_ocean_ml, model.sfc.t_canopy)
        t2_k = 0.35 * t_sfc + 0.65 * temp0[0]
    else:
        t2_k = t2_k_override
    if precip_mm_day_override is None:
        rain = model.rad_cache.get("rain", torch.zeros_like(t2_k))
        snow = model.rad_cache.get("snow", torch.zeros_like(t2_k))
        precip_mm_day = (rain + snow) * C.SECONDS_PER_DAY
    else:
        precip_mm_day = precip_mm_day_override
    if olr_override is None:
        t_sfc_olr = torch.where(mesh.surf_type == SURF_OCEAN, model.sfc.t_ocean_ml, model.sfc.t_canopy)
        olr = model.rad_cache.get("olr", 0.85 * C.STEFAN_BOLTZMANN * torch.clamp(t_sfc_olr, min=150.0) ** 4)
    else:
        olr = olr_override
    lai = model.sfc.bio.lai
    h_ice = model.icesheet.h_ice if model.icesheet is not None else torch.zeros_like(t2_k)
    sst_c_host = (model.sfc.t_ocean_ml - 273.15)
    seaice_host = torch.clamp(torch.sqrt(torch.clamp(model.sfc.m_seaice, min=0.0) / 500.0), 0.0, 1.0)
    swe_land = torch.clamp(model.sfc.swe_land, min=0.0)

    # Column LWP & IWP [g m^-2] for Himawari True-Color RGB cloud reflectance
    dz_c4 = model.atmos.dz_c.unsqueeze(-1).unsqueeze(-1)
    lwp_gm2 = (model.crm.rho_d * torch.clamp(model.crm.q_c, min=0.0) * dz_c4).sum(dim=0).mean(dim=(-2, -1)) * 1.0e3
    iwp_gm2 = (model.crm.rho_d * torch.clamp(model.crm.q_i, min=0.0) * dz_c4).sum(dim=0).mean(dim=(-2, -1)) * 1.0e3

    # Lowest-layer wind for wave-height diagnostic + 850 hPa (~1.5 km) wind vector (u850_u, u850_v) for GUI streamlines
    u_prev_all, v_prev_all = get_atmos_cell_winds(mesh, model.atmos)
    u_sfc_ms = torch.sqrt(torch.clamp(u_prev_all[0] * u_prev_all[0] + v_prev_all[0] * v_prev_all[0], min=0.0))
    k_850 = getattr(mesh, "_live_preview_k_850", None)
    if k_850 is None:
        k_850 = int(torch.argmin(torch.abs(model.vgrid.zeta_c - 1500.0)).item())
        mesh._live_preview_k_850 = k_850
    u850_u = u_prev_all[k_850]
    u850_v = v_prev_all[k_850]
    u850_ms = torch.sqrt(torch.clamp(u850_u * u850_u + u850_v * u850_v, min=0.0))
    # Upper-tropospheric jet stream / westerlies (~250 hPa / ~10 km)
    k_jet = getattr(mesh, "_live_preview_k_jet", None)
    if k_jet is None:
        k_jet = int(torch.argmin(torch.abs(model.vgrid.zeta_c - 10000.0)).item())
        mesh._live_preview_k_jet = k_jet
    u250_u = u_prev_all[k_jet]
    u250_v = v_prev_all[k_jet]
    if getattr(model, "ocean_waves", None) is not None and getattr(model.ocean_waves, "hs_m", None) is not None:
        hs_raw = model.ocean_waves.hs_m
        if hs_raw.shape[0] == mesh.n_cells:
            wave_hs_m = torch.clamp(hs_raw, min=0.0, max=15.0)
        else:
            wave_hs_m = torch.clamp(0.0246 * u_sfc_ms * u_sfc_ms, min=0.0, max=12.0) * (mesh.surf_type == SURF_OCEAN).to(u_sfc_ms.dtype)
    else:
        wave_hs_m = torch.clamp(0.0246 * u_sfc_ms * u_sfc_ms, min=0.0, max=12.0) * (mesh.surf_type == SURF_OCEAN).to(u_sfc_ms.dtype)

    # Exact solar declination & subsolar longitude for Himawari solar incidence angle
    cal_dt = model.calendar.date_at(model.sim_time_sec)
    obliq_rad = math.radians(float(model.cfg.obliquity_deg))
    doy_now = float(cal_dt.doy)
    yr_days = max(float(cal_dt.days_in_year), 1.0)
    orb_ang = 2.0 * math.pi * ((doy_now - 80.0) / yr_days)
    solar_decl_deg = math.degrees(math.asin(max(-1.0, min(1.0, math.sin(obliq_rad) * math.sin(orb_ang)))))
    frac_day = ((model.sim_time_sec / C.SECONDS_PER_DAY) % 1.0 + 1.0) % 1.0
    subsolar_lon_deg = ((180.0 - 360.0 * frac_day + 180.0) % 360.0) - 180.0

    date_str = cal_dt.iso_datetime[:16]
    coords_np = getattr(mesh, "_live_preview_coords", None)
    if coords_np is None or len(coords_np) < 4:
        coords_np = (
            np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float32),
            np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float32),
            mesh.surf_type.detach().cpu().numpy().astype(np.int8),
            mesh.z_topo.detach().cpu().numpy().astype(np.float32),
        )
        mesh._live_preview_coords = coords_np
    lat_deg_np, lon_deg_np, surf_type_np, z_topo_np = coords_np

    # Single stacked GPU -> CPU transfer for all host-mesh 2D preview fields
    bio_lp = model.sfc.bio
    host_t: dict[str, torch.Tensor] = {
        "t2_k": t2_k,
        "precip_mm_day": precip_mm_day,
        "olr": olr,
        "lai": lai,
        "h_ice": h_ice,
        "sst_c": sst_c_host,
        "seaice_frac": seaice_host,
        "u850_ms": u850_ms,
        "u850_u": u850_u,
        "u850_v": u850_v,
        "u10_ms": u850_ms,
        "u10_u": u850_u,
        "u10_v": u850_v,
        "u250_u": u250_u,
        "u250_v": u250_v,
        "lwp_gm2": lwp_gm2,
        "iwp_gm2": iwp_gm2,
        "swe_land": swe_land,
        "wave_hs_m": wave_hs_m,
        "h_canopy": bio_lp.h_canopy,
        "f_c4": torch.clamp(bio_lp.f_c4, 0.0, 1.0),
    }
    if getattr(model.sfc, "w_liq_soil", None) is not None:
        host_t["soil_wet"] = torch.clamp(model.sfc.w_liq_soil[0] / 0.45, 0.0, 1.0)
    if bio_lp.f_evg is not None:
        host_t["f_evg"] = torch.clamp(bio_lp.f_evg, 0.0, 1.0)
    if model.ozone is not None and getattr(model.ozone, "tco_du", None) is not None:
        host_t["o3_tco_du"] = model.ozone.tco_du
    if lightning_override is not None:
        host_t["lightning_flash_rate"] = lightning_override
    elif getattr(model, "last_lightning", None) is not None:
        host_t["lightning_flash_rate"] = model.last_lightning.flash_tot_cell
    if sprite_override is not None:
        host_t["sprite_rate"] = sprite_override
    elif getattr(model, "last_red_sprites", None) is not None:
        _sp = model.last_red_sprites
        _sp_tot = _sp.sprite_rate_cell
        if getattr(_sp, "halo_rate_cell", None) is not None:
            _sp_tot = _sp_tot + _sp.halo_rate_cell
        host_t["sprite_rate"] = _sp_tot
    if elves_override is not None:
        host_t["elves_rate"] = elves_override
    elif getattr(model, "last_red_sprites", None) is not None and getattr(model.last_red_sprites, "elves_rate_cell", None) is not None:
        host_t["elves_rate"] = model.last_red_sprites.elves_rate_cell
    if blue_jet_override is not None:
        host_t["blue_jet_rate"] = blue_jet_override
    elif getattr(model, "last_red_sprites", None) is not None and getattr(model.last_red_sprites, "blue_jet_rate_cell", None) is not None:
        host_t["blue_jet_rate"] = model.last_red_sprites.blue_jet_rate_cell
    if gigantic_jet_override is not None:
        host_t["gigantic_jet_rate"] = gigantic_jet_override
    elif getattr(model, "last_red_sprites", None) is not None and getattr(model.last_red_sprites, "gigantic_jet_rate_cell", None) is not None:
        host_t["gigantic_jet_rate"] = model.last_red_sprites.gigantic_jet_rate_cell
    _aod_v = None
    if getattr(model, "volcanic_solar", None) is not None and getattr(model.volcanic_solar, "aod_550", None) is not None:
        _aod_v = model.volcanic_solar.aod_550
    if getattr(model, "aerosols", None) is not None:
        _ae = model.aerosols
        _aod_nat = _ae.aod_ss + _ae.aod_so4 + _ae.aod_bc + _ae.aod_oc
        _aod_v = (_aod_v + _aod_nat) if _aod_v is not None else _aod_nat
    if _aod_v is not None:
        host_t["volc_aod"] = _aod_v
    _fw_lp = None
    if getattr(model, "maml_land", None) is not None:
        _fw_lp = model.maml_land.f_wetland.reshape(mesh.n_cells, -1).mean(dim=-1)
    if getattr(model, "lakes", None) is not None:
        _fw_lp = torch.clamp(_fw_lp + model.lakes.f_lake, 0.0, 1.0) if _fw_lp is not None else model.lakes.f_lake
    if _fw_lp is not None:
        host_t["f_wetland"] = _fw_lp
    if getattr(model, "water_isotopes", None) is not None:
        host_t["d18o_precip_permil"] = model.water_isotopes.d18o_precip_permil
    if getattr(model, "prognostic_co2", None) is not None and model.prognostic_co2.co2_vmr is not None:
        host_t["co2_sfc_ppmv"] = model.prognostic_co2.co2_vmr[0] * 1.0e6

    host_keys = list(host_t.keys())
    host_np = torch.stack([host_t[k].reshape(-1).to(torch.float32) for k in host_keys], dim=0).detach().cpu().numpy().astype(np.float32)

    save_payload: dict[str, Any] = {
        "lat_deg": lat_deg_np,
        "lon_deg": lon_deg_np,
        "surf_type": surf_type_np,
        "z_topo": z_topo_np,
        "solar_decl_deg": np.float32(solar_decl_deg),
        "subsolar_lon_deg": np.float32(subsolar_lon_deg),
        "year": np.int32(year),
        "day_in_yr": np.float32(day_in_yr),
        "sim_days": np.float64(sim_days),
        "wall_s_per_day": np.float32(wall_s_per_day),
        "date_str": np.array(date_str),
    }
    for hi, hk in enumerate(host_keys):
        save_payload[hk] = host_np[hi]
    if "co2_sfc_ppmv" not in save_payload:
        save_payload["co2_sfc_ppmv"] = np.full(mesh.n_cells, float(model.cfg.co2_ppmv), dtype=np.float32)

    if model.ogcm is not None:
        omesh = model.ocn_mesh if model.ocn_mesh is not None else mesh
        ocn_coords = getattr(omesh, "_live_preview_ocn_coords", None)
        if ocn_coords is None or len(ocn_coords) < 4:
            ocn_coords = (
                np.rad2deg(omesh.lat_cell.detach().cpu().numpy()).astype(np.float32),
                np.rad2deg(omesh.lon_cell.detach().cpu().numpy()).astype(np.float32),
                model.ogcm.wet_c[0].detach().cpu().numpy().astype(np.uint8),
                model.ogcm.h_col.detach().cpu().numpy().astype(np.float32),
            )
            omesh._live_preview_ocn_coords = ocn_coords
        olat_np, olon_np, owet_np, odepth_np = ocn_coords
        k_30m = getattr(omesh, "_live_preview_k_30m", None)
        if k_30m is None:
            z_bot_o = torch.cumsum(model.ogcm.h_c.detach(), dim=0)
            k_30m = int(torch.searchsorted(z_bot_o.mean(dim=1), 30.0).item())
            k_30m = max(1, min(k_30m + 1, int(model.ogcm.u_edge.shape[0])))
            omesh._live_preview_k_30m = k_30m
        u_top = model.ogcm.u_edge[:k_30m] * model.ogcm.wet_e[:k_30m].to(model.ogcm.u_edge.dtype)
        he_top = torch.clamp(model.ogcm.h_e[:k_30m], min=0.0) * model.ogcm.wet_e[:k_30m].to(model.ogcm.u_edge.dtype)
        u_mean_e = (u_top * he_top).sum(dim=0, keepdim=True) / torch.clamp(he_top.sum(dim=0, keepdim=True), min=1.0e-3)
        ou_c_t, ov_c_t = reconstruct_cell_winds(omesh, u_mean_e)
        ou_c = ou_c_t[0]
        ov_c = ov_c_t[0]
        ospd_t = torch.sqrt(torch.clamp(ou_c * ou_c + ov_c * ov_c, min=0.0))
        osfc = model.ocn_sfc if model.ocn_sfc is not None else model.sfc
        if getattr(model.ogcm, "seaice_evp", None) is not None and model.ogcm.seaice_evp is not None:
            oice_t = torch.clamp(model.ogcm.seaice_evp.a_cat.sum(dim=0), 0.0, 1.0)
        else:
            from aoba.surface import MC_SEAICE_CRIT as _MC_SI_PV

            oice_t = torch.clamp(torch.sqrt(torch.clamp(osfc.m_seaice, min=0.0) / max(float(_MC_SI_PV), 1.0)), 0.0, 1.0)
        ocn_t: dict[str, torch.Tensor] = {
            "ocn_sst_c": model.ogcm.temp[0] - float(C.T_FREEZE),
            "ocn_speed_ms": ospd_t,
            "ocn_u_ms": ou_c,
            "ocn_v_ms": ov_c,
            "ocn_seaice_frac": oice_t,
        }
        if model.ogcm.bgc is not None:
            ocn_t["ocn_chl_sfc"] = model.ogcm.bgc.chl[0]
            if model.ogcm.bgc.o2 is not None:
                ocn_t["ocn_o2_sfc"] = model.ogcm.bgc.o2[0]
        ocn_keys = list(ocn_t.keys())
        ocn_np = torch.stack([ocn_t[k].reshape(-1).to(torch.float32) for k in ocn_keys], dim=0).detach().cpu().numpy().astype(np.float32)
        save_payload["ocn_lat_deg"] = olat_np
        save_payload["ocn_lon_deg"] = olon_np
        save_payload["ocn_wet"] = owet_np
        save_payload["ocn_depth_m"] = odepth_np
        for oi, ok in enumerate(ocn_keys):
            save_payload[ok] = ocn_np[oi]

    hesm_payload: dict[str, Any] | None = None
    if getattr(model, "socioecon", None) is not None and model.socioecon.n_nations > 0:
        from aoba.socioecon import build_hesm_telemetry_dict

        se = model.socioecon
        save_payload["nation_id"] = se.nation_id.detach().cpu().numpy().astype(np.int16)
        area_km2_t = torch.clamp(mesh.area_cell.detach().cpu().to(torch.float64) * 1.0e-6, min=1.0)
        pop_64 = se.population.detach().cpu().to(torch.float64)
        save_payload["pop_density_km2"] = (pop_64 / area_km2_t).numpy().astype(np.float32)
        save_payload["tfp_climate_level_mult"] = se.tfp_climate_mult.detach().cpu().numpy().astype(np.float32)
        hesm_payload = build_hesm_telemetry_dict(se, mesh, year=int(year))

    def _do_disk_write() -> None:
        tmp_path = out_path.with_name(f".{out_path.name}.tmp.npz")
        np.savez(tmp_path, **save_payload)
        os.replace(tmp_path, out_path)
        if hesm_payload is not None:
            import json as _json

            hesm_p = out_path.parent / "hesm_live.json"
            hesm_tmp = out_path.parent / ".hesm_live.json.tmp"
            hesm_tmp.write_text(_json.dumps(hesm_payload, ensure_ascii=False), encoding="utf-8")
            os.replace(hesm_tmp, hesm_p)

    if async_write:
        with _PREVIEW_THREAD_LOCK:
            th = _threading.Thread(target=_do_disk_write, daemon=True)
            _PREVIEW_THREAD = th
            th.start()
    else:
        _flush_live_preview_writer()
        _do_disk_write()


def _ensure_csv_header_upgraded(csv_path: Path, expected_header: list[str]) -> None:
    """Safely upgrade an existing CSV file's header if new diagnostic columns were appended."""
    if not csv_path.exists():
        return
    try:
        with open(csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))
    except OSError:
        return
    if not rows:
        return
    old_hdr = rows[0]
    if old_hdr == expected_header:
        return
    if len(old_hdr) < len(expected_header) and expected_header[:len(old_hdr)] == old_hdr:
        pad = ["nan"] * (len(expected_header) - len(old_hdr))
        tmp_p = csv_path.with_name(f".{csv_path.name}.upgrade.tmp")
        with open(tmp_p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(expected_header)
            for r in rows[1:]:
                w.writerow(r + pad)
        os.replace(tmp_p, csv_path)


def _git_version_info() -> tuple[str, bool]:
    """Return `(short_sha, is_dirty)` of the AOBA repository without failing if git is absent."""
    repo = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        st = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return sha, bool(st)
    except Exception:
        return "unknown", False


def _serialize_applied_config(cfg: AOBAConfig, out_cfg: OutputConfig) -> dict[str, Any]:
    """Build a JSON-serializable canonical snapshot of all model + output parameters."""
    flat: dict[str, Any] = {}
    for k, v in asdict(cfg).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            flat[k] = v
        else:
            flat[k] = str(v)
    for k, v in asdict(out_cfg).items():
        if k == "out_dir":
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            flat[f"output.{k}"] = v
        else:
            flat[f"output.{k}"] = str(v)
    return flat


def _record_tuning_history(
    out_root: Path,
    cfg: AOBAConfig,
    out_cfg: OutputConfig,
    *,
    sim_year: int,
    sim_date: str,
    sim_days: float,
    step_count: int,
    source_ckpt: str = "",
    prev_ckpt_cfg: dict[str, Any] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Automatically log initial configuration, code commits, and any parameter changes over spin-up.

    Writes both machine-readable `tuning_history.jsonl` and publication-ready `tuning_history.md`
    (with exact simulated year, date, step, git commit, parameter diffs, and tuning rationale).
    """
    cur_cfg = _serialize_applied_config(cfg, out_cfg)
    git_sha, git_dirty = _git_version_info()
    snap_path = out_root / "last_applied_config.json"
    jsonl_path = out_root / "tuning_history.jsonl"
    md_path = out_root / "tuning_history.md"

    prev_cfg: dict[str, Any] | None = None
    prev_sha: str | None = None
    event = "INIT"
    if snap_path.exists():
        try:
            prev_rec = json.loads(snap_path.read_text(encoding="utf-8"))
            prev_cfg = prev_rec.get("config")
            prev_sha = prev_rec.get("git_commit")
            event = "RESUME"
        except (OSError, json.JSONDecodeError):
            prev_cfg = None
    elif prev_ckpt_cfg is not None:
        prev_cfg = prev_ckpt_cfg
        event = "PHASE_TRANSITION"

    diffs: dict[str, dict[str, Any]] = {}
    if prev_cfg is not None:
        all_keys = sorted(set(prev_cfg.keys()) | set(cur_cfg.keys()))
        for k in all_keys:
            v_old = prev_cfg.get(k)
            v_new = cur_cfg.get(k)
            if v_old != v_new:
                diffs[k] = {"old": v_old, "new": v_new}
        if diffs and event == "RESUME":
            event = "CONFIG_CHANGE"
        elif prev_sha is not None and prev_sha != git_sha and event == "RESUME":
            event = "CODE_CHANGE"

    should_log = (event != "RESUME") or bool(diffs) or bool(note.strip()) or not jsonl_path.exists()
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if should_log:
        entry: dict[str, Any] = {
            "timestamp_utc": ts_utc,
            "event": event,
            "sim_year": int(sim_year),
            "sim_date": str(sim_date),
            "sim_days": round(float(sim_days), 3),
            "step": int(step_count),
            "git_commit": git_sha,
            "git_dirty": bool(git_dirty),
            "source_ckpt": str(source_ckpt),
            "note": str(note.strip()),
            "changes": diffs,
        }
        if event == "INIT":
            entry["initial_summary"] = {
                "glevel": cfg.glevel,
                "ocean_glevel": cfg.ocean_glevel,
                "nz": cfg.nz,
                "ocean_nz": cfg.ocean_nz,
                "crm_nx": cfg.crm_nx,
                "crm_ny": cfg.crm_ny,
                "crm_dx": cfg.crm_dx,
                "crm_sfc_tiles": cfg.crm_sfc_tiles,
                "enable_crm_self_distill": cfg.enable_crm_self_distill,
                "enable_rad_self_distill": cfg.enable_rad_self_distill,
                "crm_distill_stride": cfg.crm_distill_stride,
                "co2_mode": cfg.co2_mode,
                "co2_scenario": cfg.co2_scenario,
                "co2_ppmv": cfg.co2_ppmv,
                "rad_scheme": cfg.rad_scheme,
                "microphysics_scheme": cfg.microphysics_scheme,
            }
        with open(jsonl_path, "a", encoding="utf-8") as f_j:
            f_j.write(json.dumps(entry, ensure_ascii=False) + "\n")

        if not md_path.exists():
            md_path.write_text(
                "# AOBA Spin-Up & Experiment Tuning History\n\n"
                "| UTC Time | Event | Sim Year | Sim Date | Step | Git | Changes (`old -> new`) | Note |\n"
                "| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |\n",
                encoding="utf-8",
            )
        if diffs:
            chg_str = "; ".join(f"`{k}`: `{v['old']}` -> `{v['new']}`" for k, v in diffs.items())
        elif event == "INIT":
            chg_str = (
                f"Initial run: G{cfg.glevel}z{cfg.nz} / CRM {cfg.crm_ny}x{cfg.crm_nx}@{cfg.crm_dx:.0f}m / "
                f"OG{cfg.ocean_glevel or cfg.glevel}z{cfg.ocean_nz} / CO2={cfg.co2_mode}:{cfg.co2_scenario if cfg.co2_mode=='scenario' else cfg.co2_ppmv}"
            )
        else:
            chg_str = "(no parameter diff)"
        git_lbl = f"`{git_sha}{'*' if git_dirty else ''}`"
        note_clean = note.strip().replace("|", "/").replace("\n", " ") or (f"from `{Path(source_ckpt).name}`" if source_ckpt else "-")
        with open(md_path, "a", encoding="utf-8") as f_m:
            f_m.write(
                f"| {ts_utc} | {event} | {sim_year} | {sim_date} | {step_count} | {git_lbl} | {chg_str} | {note_clean} |\n"
            )
        print(f"[TUNING LOG] Recorded {event} at Y{sim_year:04d} ({sim_date}, step {step_count}): {len(diffs)} param diff(s)", flush=True)

    snap_tmp = out_root / ".last_applied_config.json.tmp"
    snap_tmp.write_text(
        json.dumps(
            {
                "timestamp_utc": ts_utc,
                "git_commit": git_sha,
                "git_dirty": bool(git_dirty),
                "sim_year": int(sim_year),
                "sim_date": str(sim_date),
                "step": int(step_count),
                "config": cur_cfg,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.replace(snap_tmp, snap_path)
    return cur_cfg


def _compute_calendar_bounds(
    cal: AobaCalendar,
    cal_year: int,
    steps_per_year: int,
    n_mean_periods: int,
    dt_host: float,
    eff_days_per_year: float,
) -> list[int]:
    """Return step boundaries for `n_mean_periods`, aligned to exact calendar months when starting on Jan 1."""
    if (
        n_mean_periods == 12
        and cal.start_month == 1
        and cal.start_day == 1
        and abs(eff_days_per_year - float(days_in_year(cal_year, cal.calendar_type))) < 1.0e-3
    ):
        mlens = month_lengths_for_year(cal_year, cal.calendar_type)
        cum_d = [0]
        for md in mlens:
            cum_d.append(cum_d[-1] + md)
        bounds = [int(round(d * C.SECONDS_PER_DAY / dt_host)) for d in cum_d]
        bounds[-1] = steps_per_year
        return bounds
    return [int(round(m * steps_per_year / float(n_mean_periods))) for m in range(n_mean_periods + 1)]


def _rebase_calendar_start_date_on_resume(
    model: AOBAState,
    *,
    ckpt_obj: dict[str, Any] | None,
    start_year: int,
    out_root: Path,
    resumed_existing: bool,
    resume_step_in_yr: int,
    resume_m_idx: int,
) -> tuple[float, int, int, bool]:
    """Preserve seasonal & diurnal orbital phase when `start_date` changes on a checkpoint resume."""
    if ckpt_obj is None:
        return 0.0, resume_step_in_yr, resume_m_idx, False
    ck_cfg = ckpt_obj.get("cfg")
    ck_app = ckpt_obj.get("applied_config")
    old_sd = ""
    old_ct = model.calendar.calendar_type
    if ck_cfg is not None:
        old_sd = str(getattr(ck_cfg, "start_date", "") or "").strip()
        old_ct = str(getattr(ck_cfg, "calendar_type", old_ct) or old_ct).strip()
    elif isinstance(ck_app, dict):
        old_sd = str(ck_app.get("start_date", "") or "").strip()
        old_ct = str(ck_app.get("calendar_type", old_ct) or old_ct).strip()
    if not old_sd:
        return 0.0, resume_step_in_yr, resume_m_idx, False

    old_cal = AobaCalendar(
        start_date=old_sd,
        calendar_type=old_ct,
        insolation_mode=model.calendar.insolation_mode,
        fixed_insolation_date=model.calendar.fixed_insolation_date,
        diurnal_cycle=model.calendar.diurnal_cycle,
        seconds_per_day=model.calendar.seconds_per_day,
    )
    new_cal = model.calendar
    if old_cal.start_date == new_cal.start_date:
        return 0.0, resume_step_in_yr, resume_m_idx, False

    old_sim_time_sec = float(model.sim_time_sec)
    old_dt = old_cal.date_at(old_sim_time_sec)
    spd = max(float(new_cal.seconds_per_day), 1.0)
    sec_in_day = ((old_sim_time_sec % spd) + spd) % spd

    target_cal_yr = new_cal.start_year + max(int(start_year) - 1, 0)
    mlens_tgt = month_lengths_for_year(target_cal_yr, new_cal.calendar_type)
    target_day = min(old_dt.day, mlens_tgt[old_dt.month - 1])
    if (target_cal_yr, old_dt.month, target_day) < (new_cal.start_year, new_cal.start_month, new_cal.start_day):
        target_cal_yr += 1
        mlens_tgt = month_lengths_for_year(target_cal_yr, new_cal.calendar_type)
        target_day = min(old_dt.day, mlens_tgt[old_dt.month - 1])

    days_from_origin = 0
    for y_k in range(new_cal.start_year, target_cal_yr):
        days_from_origin += days_in_year(y_k, new_cal.calendar_type)
    mlens_orig = month_lengths_for_year(new_cal.start_year, new_cal.calendar_type)
    orig_doy0 = sum(mlens_orig[: new_cal.start_month - 1]) + (new_cal.start_day - 1)
    tgt_doy0 = sum(mlens_tgt[: old_dt.month - 1]) + (target_day - 1)
    days_from_origin += tgt_doy0 - orig_doy0

    new_sim_time_sec = float(days_from_origin) * spd + sec_in_day
    delta_sec = new_sim_time_sec - old_sim_time_sec
    model.sim_time_sec = new_sim_time_sec

    rebased_step = resume_step_in_yr
    rebased_m_idx = resume_m_idx
    clear_partial = False
    if new_cal.start_month == 1 and new_cal.start_day == 1:
        dt_host = max(float(model.cfg.dt_host), 1.0)
        rebased_step = int(round((float(tgt_doy0) * spd + sec_in_day) / dt_host))
        rebased_m_idx = old_dt.month - 1
        clear_partial = (target_day == 1) and (sec_in_day < dt_host)

    if resumed_existing and abs(delta_sec) > 1.0e-6:
        y_dir = out_root / f"year_{start_year:04d}"
        delta_days = delta_sec / spd
        try:
            import zarr as _zarr

            for z_name in ("monthly.zarr", "cmip7_monthly.zarr", "cmip7_daily.zarr", "snapshots.zarr", "highfreq.zarr", "zonal_waves.zarr"):
                z_p = y_dir / z_name
                if not z_p.exists():
                    continue
                grp = _zarr.open_group(z_p, mode="r+")
                if "time" not in grp:
                    continue
                t_units = str(grp["time"].attrs.get("units", ""))
                if t_units.startswith(f"days since {old_cal.start_date}"):
                    t_arr = np.asarray(grp["time"][:], dtype=np.float64)
                    grp["time"][:] = (t_arr + delta_days).astype(grp["time"].dtype, copy=False)
                    grp["time"].attrs["units"] = f"days since {new_cal.start_date} 00:00:00"
        except Exception as exc:
            print(f"  [Calendar Rebase] Warning: unable to shift existing Zarr timestamps in {y_dir}: {exc}", flush=True)

    print(
        f"  [Calendar Rebase] Rebased start_date '{old_cal.start_date}' -> '{new_cal.start_date}' "
        f"preserving seasonal/diurnal phase: {old_dt.iso_datetime} -> {new_cal.date_at(model.sim_time_sec).iso_datetime} "
        f"(step_in_yr={rebased_step}, m_idx={rebased_m_idx}, clear_partial={clear_partial})",
        flush=True,
    )
    return delta_sec, rebased_step, rebased_m_idx, clear_partial


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-year AOBA climate integration (TOML-configurable Zarr v3 output)")
    parser.add_argument("--config", type=str, default="", help="Path to unified AOBA TOML configuration file (or override on top of --mode/--exp)")
    parser.add_argument("--mode", type=str, default="", help="Canonical AOBA mode key/name (e.g. AOBA-ESM, AOBA-HESM, AOBA-AESM, AOBA-HR, AOBA-EDU, AOBA-AGCRM, AOBA-ARM, AOBA-RCRM, AOBA-ORM)")
    parser.add_argument("--exp", type=str, default="", help="Orthogonal experiment key from config/experiments/ (e.g. picontrol_1850, cmip7_vl, rce_tc_20n)")
    parser.add_argument("--glevel", type=int, default=None)
    parser.add_argument(
        "--atmos-grid-mode",
        "--grid-mode",
        dest="atmos_grid_mode",
        type=str,
        default=None,
        choices=VALID_ATMOS_GRID_MODES,
        help="Override [grid].atmos_grid_mode ('c', 'a', or 'ac')",
    )
    parser.add_argument(
        "--ocean-grid-mode",
        dest="ocean_grid_mode",
        type=str,
        default=None,
        choices=VALID_OCEAN_GRID_MODES,
        help="Override [forcing].ocean_grid_mode ('c', 'b', or 'bc')",
    )
    parser.add_argument("--years", type=int, default=None)
    parser.add_argument("--days-per-year", type=float, default=None)
    parser.add_argument("--co2-ppmv", type=float, default=None)
    parser.add_argument("--co2-mode", type=str, default=None, help="constant, scenario, or csv")
    parser.add_argument("--co2-scenario", type=str, default=None, help="CO2 scenario key (e.g. obs_historical_noaa, cmip6_ssp245)")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument(
        "--ocean-device",
        type=str,
        default=None,
        help="Override [forcing].ocean_device ('same', 'auto', 'cuda:1', 'cuda:0', or 'cpu')",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--reset-ossp",
        action="store_true",
        help="Reset loaded CRM/Rad OSSP student weights on resume so fresh warmup runs on updated closure physics",
    )
    parser.add_argument(
        "--slow-carbon-accel",
        type=float,
        default=1.0,
        help="Spin-up acceleration multiplier for slow land C/N pools (only active when prognostic CO2 is off; use 1.0 for evaluation)",
    )
    parser.add_argument(
        "--init-from-restart",
        type=str,
        default="",
        help="Optional external restart.pt / restart_mid.pt to warm-start from (supports universal grid remap)",
    )
    parser.add_argument(
        "--init-ocean-only",
        action="store_true",
        help="When used with --init-from-restart, restore only ocean/OGCM/sea-ice state and start atmosphere/land fresh",
    )
    parser.add_argument(
        "--reset-clock",
        action="store_true",
        help="When used with --init-from-restart, reset simulation clock to Year 1 / start_date",
    )
    parser.add_argument("--dynamic-icesheet", action="store_true", default=None, help="Enable SIA + EMA-accelerated ice-sheet coupling")
    parser.add_argument("--icesheet-ema-years", type=float, default=None)
    parser.add_argument("--icesheet-accel", type=float, default=None)
    parser.add_argument("--icesheet-accel-spinup-years", type=float, default=None)
    parser.add_argument("--icesheet-isostasy-tau-yr", type=float, default=None)
    parser.add_argument("--cmip7-output", action="store_true", default=None, help="Enable CMIP7 Data Request v1.2 ESM-BCV monthly Zarr stream")
    parser.add_argument("--cmip7-daily", action="store_true", default=None, help="Enable CMIP7 daily mean/extrema/plev Zarr stream (cmip7_daily.zarr)")
    parser.add_argument("--cmip7-cosp", action="store_true", default=None, help="Enable GPU-native AOBA-COSP2 satellite simulators in cmip7_monthly.zarr")
    parser.add_argument("--highfreq", action="store_true", default=None, help="Enable high-frequency (3-hourly) convective/wave & zonal-wave Zarr streams")
    parser.add_argument("--enable-ocean-bgc", action="store_true", default=None, help="Enable FlexPFT marine BGC & OMIP/mocsy 2.0 carbonate chemistry")
    parser.add_argument("--tuning-note", type=str, default="", help="Optional provenance note recorded in tuning_history.md / tuning_history.jsonl")
    args = parser.parse_args()

    if args.mode:
        from aoba.params import compose_mode_and_experiment

        ovs = [args.config] if args.config else None
        cfg_dict = compose_mode_and_experiment(args.mode, exp_key=(args.exp or None), overrides=ovs)
        cfg, out_cfg = build_configs_from_dict(cfg_dict, apply_modules=True)
    elif args.config:
        cfg_dict = load_aoba_toml(args.config)
        cfg, out_cfg = build_configs_from_dict(cfg_dict, apply_modules=True)
    else:
        cfg_dict = default_config_dict()
        cfg, out_cfg = build_configs_from_dict(cfg_dict, apply_modules=False)

    if args.glevel is not None:
        cfg.glevel = args.glevel
    if args.atmos_grid_mode is not None:
        cfg.atmos_grid_mode = normalize_atmos_grid_mode(args.atmos_grid_mode)
    if args.ocean_grid_mode is not None:
        cfg.ocean_grid_mode = normalize_ocean_grid_mode(args.ocean_grid_mode)
    if args.ocean_device is not None:
        cfg.ocean_device = str(args.ocean_device).strip()
    if args.co2_ppmv is not None:
        cfg.co2_ppmv = args.co2_ppmv
        if args.co2_mode is None:
            cfg.co2_mode = "constant"
    if args.co2_mode is not None:
        cfg.co2_mode = args.co2_mode
    if args.co2_scenario is not None:
        cfg.co2_scenario = args.co2_scenario
    if args.dynamic_icesheet is not None:
        cfg.enable_dynamic_icesheet = bool(args.dynamic_icesheet)
    if args.icesheet_ema_years is not None:
        cfg.icesheet_ema_years = args.icesheet_ema_years
    if args.icesheet_accel is not None:
        cfg.icesheet_accel_factor = args.icesheet_accel
    if args.icesheet_accel_spinup_years is not None:
        cfg.icesheet_accel_spinup_years = args.icesheet_accel_spinup_years
    if args.icesheet_isostasy_tau_yr is not None:
        cfg.icesheet_isostasy_tau_yr = args.icesheet_isostasy_tau_yr
    if args.cmip7_output is not None:
        out_cfg.cmip7_output_enabled = bool(args.cmip7_output)
    if args.cmip7_daily is not None:
        out_cfg.cmip7_daily_enabled = bool(args.cmip7_daily)
    if args.cmip7_cosp is not None:
        out_cfg.cmip7_cosp_enabled = bool(args.cmip7_cosp)
    if args.highfreq is not None:
        out_cfg.highfreq_enabled = bool(args.highfreq)
    if args.enable_ocean_bgc is not None:
        cfg.enable_ocean_bgc = bool(args.enable_ocean_bgc)

    years = args.years if args.years is not None else out_cfg.years
    out_dpy = float(out_cfg.days_per_year) if float(out_cfg.days_per_year) > 0.0 else float(C.DAYS_PER_YEAR)
    days_per_year = float(args.days_per_year) if args.days_per_year is not None else out_dpy
    from aoba.io_zarr import configure_zarr_compression

    configure_zarr_compression(
        compressor=str(getattr(out_cfg, "zarr_compressor", "blosc_zstd")),
        clevel=int(getattr(out_cfg, "zarr_clevel", 3)),
        shuffle=str(getattr(out_cfg, "zarr_shuffle", "bitshuffle")),
        keepbits=int(getattr(out_cfg, "zarr_keepbits", 16)),
        time_chunk_max=int(getattr(out_cfg, "zarr_time_chunk_max", 24)),
    )
    out_dir_str = args.out_dir if args.out_dir else out_cfg.out_dir

    dev = torch.device(args.device) if args.device else get_device()
    if dev.type == "cuda" and torch.cuda.is_available():
        if dev.index is None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        torch.cuda.set_device(dev)
    hw = apply_runtime_tuning(dev)
    opt = resolve_runtime_chunks(cfg, device=dev, hw=hw)
    # Keep monthly 3D accumulators off Metal/MPS unified-memory heaps: PyTorch MPSHeapAllocator can alias
    # freshly allocated multi-GB accumulator buffers onto live BGC/state slabs above the 70% watermark.
    has_acc_headroom = float(opt.get("headroom_gb", 0.0)) >= 8.0
    m_sums_dev = (
        torch.device("cpu")
        if dev.type == "mps"
        else (
            dev
            if has_acc_headroom
            else (
                torch.device("cpu")
                if (dev.type == "cuda" and float(hw.device_mem_gb) <= 48.0)
                else dev
            )
        )
    )

    def _clone_owned(t: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
        out = torch.empty(t.shape, dtype=t.dtype, device=target_dev)
        out.copy_(t.detach())
        return out
    from aoba.coupled_model import resolve_ocean_device

    ocn_dev_resolved = resolve_ocean_device(cfg, dev)
    ocn_banner = f" | Ocean@{ocn_dev_resolved} (g{cfg.ocean_glevel if int(cfg.ocean_glevel) > 0 else cfg.glevel})" if ocn_dev_resolved != dev else ""

    out_root = Path(out_dir_str).expanduser() if out_dir_str else get_output_dir(f"glevel{cfg.glevel}_{years}yr")
    out_root.mkdir(parents=True, exist_ok=True)

    gpu_kern = get_active_gpu_backend(dev)
    cfg_banner = f" | Config: {Path(args.config).expanduser().resolve()}" if args.config else ""
    print(f"[AOBA START] Output dir: {out_root.resolve()}{cfg_banner}", flush=True)
    print(
        f"Initializing AOBA Glevel-{cfg.glevel} ({cfg.crm_nx}x{cfg.crm_ny}, dx={cfg.crm_dx:.0f} m, "
        f"nz={cfg.nz}, dt={cfg.dt_host:.0f} s, CO2={cfg.co2_mode}:{cfg.co2_scenario if cfg.co2_mode == 'scenario' else cfg.co2_ppmv}) on {dev}{ocn_banner} "
        f"[{hw.chip_name}, {hw.gpu_cores} GPUc/SMs, {hw.device_mem_gb:.1f}GB VRAM "
        f"(est resident={opt['resident_gb']:.2f}GB headroom={opt['headroom_gb']:.2f}GB), kernels={gpu_kern} | "
        f"chunks crm={cfg.crm_col_chunk} rad={cfg.rad_col_chunk}]...",
        flush=True,
    )
    model = init_aoba_model(cfg, device=dev)
    write_run_provenance_toml(out_root, cfg, out_cfg, device=dev)

    mesh_zarr = out_root / "mesh.zarr"
    if not mesh_zarr.exists():
        save_zarr(export_scvt_mesh_xarray(model), mesh_zarr, overwrite=True)
    zarr_atm_out_idx, zarr_ocn_out_idx = _compute_zarr_mesh_alignment(mesh_zarr, model)
    if zarr_atm_out_idx is not None or zarr_ocn_out_idx is not None:
        print(
            f"  [Zarr Mesh Continuity] Aligning cell-indexed Zarr writes to existing {mesh_zarr.name} "
            f"(atm={'reordered' if zarr_atm_out_idx is not None else 'native'}, "
            f"ocn={'reordered' if zarr_ocn_out_idx is not None else 'native'}).",
            flush=True,
        )

    cmip7_enabled = bool(getattr(out_cfg, "cmip7_output_enabled", False))
    cmip7_acc: CMIP7MonthlyAccumulator | None = None
    if cmip7_enabled:
        cmip7_fx_zarr = out_root / "cmip7_fx.zarr"
        if not cmip7_fx_zarr.exists():
            save_zarr(export_cmip7_fx_xarray(model), cmip7_fx_zarr, overwrite=True)
        cmip7_acc = CMIP7MonthlyAccumulator(
            include_plev19=bool(getattr(out_cfg, "cmip7_include_plev19", True)),
            include_ocean_3d=bool(getattr(out_cfg, "cmip7_include_ocean_3d", True)),
            include_cosp=bool(getattr(out_cfg, "cmip7_cosp_enabled", False)),
            acc_device=m_sums_dev,
        )
    cmip7_daily_enabled = bool(getattr(out_cfg, "cmip7_daily_enabled", False))
    cmip7_daily_acc: CMIP7DailyAccumulator | None = CMIP7DailyAccumulator() if cmip7_daily_enabled else None

    start_year = 1
    resume_step_in_yr = 0
    resume_m_idx = 0
    resume_m_cnt = 0
    resume_m_sums: dict[str, torch.Tensor] = {}
    resume_mon_accum: dict[str, float] | None = None
    resume_mon_cnt = 0
    resume_mon_esm_sums: dict[str, torch.Tensor] = {}
    resume_mon_esm_cnt = 0
    prev_ohc_j: float | None = None
    prev_ohc_time_sec: float | None = None
    resumed_existing = False
    loaded_ckpt_path = ""
    loaded_ckpt_cfg: dict[str, Any] | None = None
    loaded_ckpt_obj: dict[str, Any] | None = None
    if not args.no_resume:
        for y in range(years, 0, -1):
            y_dir = out_root / f"year_{y:04d}"
            if (y_dir / "_COMPLETE").exists() and (y_dir / "restart.pt").exists():
                print(f"Resuming from completed Year {y:04d} ({y_dir / 'restart.pt'})...", flush=True)
                ckpt_yr = _load_restart_into_model(model, y_dir / "restart.pt", dev)
                loaded_ckpt_obj = ckpt_yr
                loaded_ckpt_path = str(y_dir / "restart.pt")
                loaded_ckpt_cfg = ckpt_yr.get("applied_config", None)
                prev_ohc_j = ckpt_yr.get("prev_ohc_j", None)
                prev_ohc_time_sec = ckpt_yr.get("prev_ohc_time_sec", None)
                start_year = y + 1
                resumed_existing = True
                break
        for y in range(years, start_year - 1, -1):
            mid_pt = out_root / f"year_{y:04d}" / "restart_mid.pt"
            if mid_pt.exists():
                print(f"Resuming mid-year from {mid_pt}...", flush=True)
                ckpt_mid = _load_restart_into_model(model, mid_pt, dev)
                loaded_ckpt_obj = ckpt_mid
                loaded_ckpt_path = str(mid_pt)
                loaded_ckpt_cfg = ckpt_mid.get("applied_config", None)
                start_year = y
                resumed_existing = True
                prev_ohc_j = ckpt_mid.get("prev_ohc_j", None)
                prev_ohc_time_sec = ckpt_mid.get("prev_ohc_time_sec", None)
                if not ckpt_mid.get("_vertical_remapped", False):
                    resume_step_in_yr = int(ckpt_mid.get("resume_step_in_yr", 0))
                    resume_m_idx = int(ckpt_mid.get("resume_m_idx", 0))
                    resume_m_cnt = int(ckpt_mid.get("resume_m_cnt", 0))
                    raw_msums = ckpt_mid.get("resume_m_sums", {}) or {}
                    resume_m_sums = {k: _clone_owned(v, m_sums_dev) for k, v in raw_msums.items()}
                    resume_mon_accum = ckpt_mid.get("resume_mon_accum", None)
                    resume_mon_cnt = int(ckpt_mid.get("resume_mon_cnt", 0))
                    raw_mesm = ckpt_mid.get("resume_mon_esm_sums", {}) or {}
                    resume_mon_esm_sums = {k: _clone_owned(v, m_sums_dev) for k, v in raw_mesm.items()}
                    resume_mon_esm_cnt = int(ckpt_mid.get("resume_mon_esm_cnt", 0))
                    if cmip7_acc is not None and ckpt_mid.get("resume_cmip7_state") is not None:
                        cmip7_acc.load_state_dict(ckpt_mid["resume_cmip7_state"], dev)
                    if cmip7_daily_acc is not None and ckpt_mid.get("resume_cmip7_daily_state") is not None:
                        cmip7_daily_acc.load_state_dict(ckpt_mid["resume_cmip7_daily_state"], dev)
                    _perm_atm_mid = ckpt_mid.get("_same_res_atm_perm")
                    _perm_ocn_mid = ckpt_mid.get("_same_res_ocn_perm")
                    if _perm_atm_mid is not None or _perm_ocn_mid is not None:
                        _ocn_m_nc = int(model.ocn_mesh.n_cells) if model.ocn_mesh is not None else int(model.mesh.n_cells)
                        _permute_mid_accumulators(
                            resume_m_sums,
                            resume_mon_esm_sums,
                            cmip7_acc,
                            atm_perm=_perm_atm_mid,
                            ocn_perm=_perm_ocn_mid,
                            nc_atm=int(model.mesh.n_cells),
                            nc_ocn=_ocn_m_nc,
                        )
                break

    if not resumed_existing and args.init_from_restart:
        init_pt = Path(args.init_from_restart).expanduser()
        if not init_pt.exists():
            raise FileNotFoundError(f"--init-from-restart file not found: {init_pt}")
        if args.init_ocean_only:
            print(f"Warm-starting OCEAN-ONLY from external restart checkpoint: {init_pt}...", flush=True)
            ckpt_ext = _load_ocean_only_restart_into_model(model, init_pt, dev)
        else:
            print(f"Warm-starting from external restart checkpoint: {init_pt}...", flush=True)
            ckpt_ext = _load_restart_into_model(model, init_pt, dev)
        loaded_ckpt_obj = ckpt_ext
        loaded_ckpt_path = str(init_pt)
        loaded_ckpt_cfg = ckpt_ext.get("applied_config", None)
        if getattr(model, "ogcm", None) is not None and getattr(model.ogcm, "bgc", None) is not None:
            from aoba.ocean_bgc import sanitize_ocean_bgc_state

            _bgc_rep = sanitize_ocean_bgc_state(model.ogcm)
            if any(v > 0 for v in _bgc_rep.values()):
                print(f"  [BGC sanitize] Repaired legacy outlier cells from restart: {_bgc_rep}", flush=True)
        if str(getattr(cfg, "planet_preset", "earth")).strip().lower() == "earth" and float(model.mesh.z_topo.abs().max().item()) > 1.0:
            # Exact isothermal hydrostatic dry-air mass normalization (Trenberth & Smith, 2005: P_dry = 983.05 hPa)
            area64 = model.mesh.area_cell.detach().cpu().to(torch.float64)
            col_md = (
                model.atmos.rho_d.detach().cpu().to(torch.float64)
                * model.atmos.dz_c.detach().cpu().to(torch.float64)
            ).sum(dim=0)
            pd_cur = float(C.GRAVITY * (col_md * area64).sum() / area64.sum())
            if abs(pd_cur - 98305.0) > 100.0:
                alpha_dm = 98305.0 / pd_cur
                thm_fac = alpha_dm ** (-C.R_D / C.CP_D)
                model.atmos.rho_d.mul_(alpha_dm)
                model.atmos.theta_m.mul_(thm_fac)
                model.crm.rho_d.mul_(alpha_dm)
                model.crm.theta_m.mul_(thm_fac)
                print(
                    f"  [DryMass normalize] Normalized global dry-air mass {pd_cur / 100.0:.2f} -> 983.05 hPa "
                    f"(alpha={alpha_dm:.6f}; exact T & hydrostatic balance preserved)",
                    flush=True,
                )
        if args.reset_clock:
            model.sim_time_sec = 0.0
            model.step_count = 0
            start_year = 1
            print(
                f"  [--reset-clock] Reset simulation clock to {model.calendar.date_at(0.0).iso_datetime} "
                f"(start_year=0001/{years:04d})",
                flush=True,
            )
        else:
            elapsed_yr = int(math.floor(model.sim_time_sec / (C.SECONDS_PER_DAY * days_per_year) + 1.0e-6))
            start_year = max(1, min(years, elapsed_yr + 1))
            print(
                f"  Continuing at date {model.calendar.date_at(model.sim_time_sec).iso_datetime} "
                f"(start_year={start_year:04d}/{years:04d})",
                flush=True,
            )

    if loaded_ckpt_obj is not None and (resumed_existing or not args.reset_clock):
        _rebase_delta_s, resume_step_in_yr, resume_m_idx, _clear_partial = _rebase_calendar_start_date_on_resume(
            model,
            ckpt_obj=loaded_ckpt_obj,
            start_year=start_year,
            out_root=out_root,
            resumed_existing=resumed_existing,
            resume_step_in_yr=resume_step_in_yr,
            resume_m_idx=resume_m_idx,
        )
        if prev_ohc_time_sec is not None and abs(_rebase_delta_s) > 1.0e-6:
            prev_ohc_time_sec = float(prev_ohc_time_sec) + _rebase_delta_s
        if _clear_partial:
            resume_m_cnt = 0
            resume_m_sums = {}
            resume_mon_accum = None
            resume_mon_cnt = 0
            resume_mon_esm_sums = {}
            resume_mon_esm_cnt = 0
            if cmip7_acc is not None:
                cmip7_acc.reset()
            if cmip7_daily_acc is not None:
                cmip7_daily_acc.reset()

    if args.reset_ossp:
        if getattr(model, "crm_distill", None) is not None:
            model.crm_distill = None
        if getattr(model, "rad_distill", None) is not None:
            model.rad_distill = None
        if getattr(model, "lightning_distill", None) is not None:
            model.lightning_distill = None
        _sp_rst = getattr(model, "sparse_crm_pool", None)
        if _sp_rst is not None:
            _sp_rst.slot_cell_ids.fill_(-1)
            _sp_rst.slot_age_cpu = [0] * int(_sp_rst.n_pool)
            _sp_rst.slot_is_strat_cpu = [True] * int(_sp_rst.n_pool)
            _sp_rst.q_rad.zero_()
            _sp_rst.q_rad_valid = False
            for _attr in (
                "_last_cohort",
                "_sync_cache_ref",
                "_sync_cache_slots_ptr",
                "_cur_ids_cpu",
                "_cur_ids_ptr",
                "_m_loc_cache",
                "_sh_loc_cache",
            ):
                if hasattr(_sp_rst, _attr):
                    delattr(_sp_rst, _attr)
        _lt_rst = getattr(model, "explicit_lightning", None)
        if _lt_rst is not None:
            _lt_rst.q_chg.zero_()
            _lt_rst.phi_e.zero_()
            _lt_rst.e_mag.zero_()
            _lt_rst.e_z.zero_()
            _lt_rst.last_flash_ic_s = 0.0
            _lt_rst.last_flash_cg_s = 0.0
            _lt_rst.last_e_max_kv_m = 0.0
        print("  [--reset-ossp] Cleared CRM/Rad/Lightning OSSP student weights, sparse teacher pool, and explicit lightning state for clean warmup on current closure.", flush=True)

    model.slow_carbon_accel = max(float(args.slow_carbon_accel), 1.0)
    if model.slow_carbon_accel > 1.0:
        print(f"  [--slow-carbon-accel] Land C/N slow-pool acceleration = {model.slow_carbon_accel:.2f}x (active only when prognostic CO2 is off).", flush=True)

    # Automatic spin-up tuning & provenance history log (`tuning_history.jsonl` + `tuning_history.md`)
    applied_cfg_snapshot = _record_tuning_history(
        out_root,
        cfg,
        out_cfg,
        sim_year=start_year,
        sim_date=model.calendar.date_at(model.sim_time_sec).iso_date,
        sim_days=model.sim_time_sec / C.SECONDS_PER_DAY,
        step_count=model.step_count,
        source_ckpt=loaded_ckpt_path,
        prev_ckpt_cfg=loaded_ckpt_cfg,
        note=args.tuning_note,
    )

    # Continuous ocean + coupled spin-up monitor CSV across all years & restarts
    spinup_csv = out_root / "spinup_monitor.csv"
    _SPINUP_HEADER = [
        "year", "month", "date", "sim_days",
        "ts_k", "olr_wm2", "asr_wm2", "net_toa_wm2", "ohc_flux_wm2",
        "precip_mm_d", "gpp_umol", "lai", "seaice_mkm2", "seaice_nh_mkm2", "seaice_sh_mkm2",
        "sst_global_k", "sss_global_psu",
        "t_ocn_global_k", "t_ocn_0_300m_k", "t_ocn_300_1500m_k", "t_ocn_deep_k",
        "s_ocn_global_psu", "ohc_zj", "ocn_ke_jm2", "ocn_eta_rms_m",
        "ocn_hbl_mean_m", "ocn_hbl_max_m", "amoc_26n_sv", "amoc_max_sv", "acc_drake_sv",
        # Extended Letter-paper spin-up, EEO vegetation, sea-ice extent/vol, MOC/OHT & OSSP shadow columns
        "co2_ppmv", "clt_pct", "lwp_gm2", "iwp_gm2", "prw_kgm2",
        "gpp_pgc_yr", "lai_land_mean", "hcanopy_land_m", "fevg_land", "fc4_land",
        "seaice_ext_nh_mkm2", "seaice_ext_sh_mkm2", "seaice_vol_nh_km3", "seaice_vol_sh_km3",
        "amoc_26n_depth_m", "aabw_30s_sv", "oht_atl_26n_pw",
        "land_c_veg_pgc", "land_c_soil_pgc",
        "shadow_atm_dthm_k", "shadow_rad_dolr_wm2", "shadow_land_dthm0_k", "shadow_land_dlwd_wm2",
    ]
    a_earth_m2 = float(model.mesh.area_cell.detach().cpu().to(torch.float64).sum().item())
    if spinup_csv.exists() and (resumed_existing or start_year > 1 or resume_step_in_yr > 0):
        _ensure_csv_header_upgraded(spinup_csv, _SPINUP_HEADER)
    if not spinup_csv.exists() or (start_year == 1 and resume_step_in_yr == 0 and not resumed_existing):
        with open(spinup_csv, "w", newline="") as f_sp:
            csv.writer(f_sp).writerow(_SPINUP_HEADER)
            if model.ogcm is not None:
                ocn_mesh_0 = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
                ocn_sfc_0 = model.ocn_sfc if model.ocn_sfc is not None else model.sfc
                m0 = diagnose_ocean_spinup_metrics(model.ogcm, ocn_sfc_0, ocn_mesh_0)
                prev_ohc_j = m0.get("ohc_j", None)
                prev_ohc_time_sec = model.sim_time_sec
                date0 = model.calendar.date_at(model.sim_time_sec).iso_date
                csv.writer(f_sp).writerow([
                    0, 0, date0, f"{model.sim_time_sec / C.SECONDS_PER_DAY:.2f}",
                    "nan", "nan", "nan", "nan", "0.000",
                    "nan", "nan", "nan",
                    f"{m0.get('seaice_nh_mkm2', 0.0) + m0.get('seaice_sh_mkm2', 0.0):.3f}",
                    f"{m0.get('seaice_nh_mkm2', float('nan')):.3f}",
                    f"{m0.get('seaice_sh_mkm2', float('nan')):.3f}",
                    f"{m0.get('sst_global_k', float('nan')):.4f}",
                    f"{m0.get('sss_global_psu', float('nan')):.4f}",
                    f"{m0.get('t_ocn_global_k', float('nan')):.5f}",
                    f"{m0.get('t_ocn_0_300m_k', float('nan')):.5f}",
                    f"{m0.get('t_ocn_300_1500m_k', float('nan')):.5f}",
                    f"{m0.get('t_ocn_deep_k', float('nan')):.5f}",
                    f"{m0.get('s_ocn_global_psu', float('nan')):.5f}",
                    f"{m0.get('ohc_zj', float('nan')):.4f}",
                    f"{m0.get('ocn_ke_jm2', float('nan')):.2f}",
                    f"{m0.get('ocn_eta_rms_m', float('nan')):.4f}",
                    f"{m0.get('ocn_hbl_mean_m', float('nan')):.2f}",
                    f"{m0.get('ocn_hbl_max_m', float('nan')):.1f}",
                    f"{m0.get('amoc_26n_sv', float('nan')):.2f}",
                    f"{m0.get('amoc_max_sv', float('nan')):.2f}",
                    f"{m0.get('acc_drake_sv', float('nan')):.2f}",
                    f"{model.current_co2_ppmv():.2f}",
                    "nan", "nan", "nan", "nan",
                    "nan", "nan", "nan", "nan", "nan",
                    f"{m0.get('seaice_ext_nh_mkm2', float('nan')):.3f}",
                    f"{m0.get('seaice_ext_sh_mkm2', float('nan')):.3f}",
                    f"{m0.get('seaice_vol_nh_km3', float('nan')):.3f}",
                    f"{m0.get('seaice_vol_sh_km3', float('nan')):.3f}",
                    f"{m0.get('amoc_26n_depth_m', float('nan')):.1f}",
                    f"{m0.get('aabw_30s_sv', float('nan')):.2f}",
                    f"{m0.get('oht_atl_26n_pw', float('nan')):.3f}",
                    "nan", "nan",
                    "nan", "nan", "nan", "nan",
                ])
    elif prev_ohc_j is None and model.ogcm is not None:
        ocn_mesh_r = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
        ocn_sfc_r = model.ocn_sfc if model.ocn_sfc is not None else model.sfc
        m_res = diagnose_ocean_spinup_metrics(model.ogcm, ocn_sfc_r, ocn_mesh_r)
        prev_ohc_j = m_res.get("ohc_j", None)
        prev_ohc_time_sec = model.sim_time_sec

    # Continuous pre-update teacher-student shadow divergence CSV (Host Atmosphere + Land Surface)
    from aoba.crm_self_distill import CRM_SHADOW_KEYS, RAD_SHADOW_KEYS, read_distill_shadow_metrics

    shadow_enabled = bool(cfg.enable_distill_shadow_diag) and (
        bool(cfg.enable_crm_self_distill) or bool(cfg.enable_rad_self_distill)
    )
    shadow_csv = (out_root / "distill_shadow.csv") if shadow_enabled else None
    _SHADOW_HEADER = [
        "year", "date", "step", "sim_days", "co2_ppmv",
        "crm_teacher_frac", "rad_teacher_frac",
        *CRM_SHADOW_KEYS,
        *RAD_SHADOW_KEYS,
    ]
    shadow_stride_steps = max(int(round(6.0 * 3600.0 / float(cfg.dt_host))), int(cfg.rad_stride), 1)
    last_shadow_metrics: dict[str, float] = {}
    if shadow_csv is not None and (
        not shadow_csv.exists() or (start_year == 1 and resume_step_in_yr == 0 and not resumed_existing)
    ):
        with open(shadow_csv, "w", newline="") as f_sh:
            csv.writer(f_sh).writerow(_SHADOW_HEADER)

    # Expose initial T2 / OLR / LAI + Earth2014 continents immediately for Tab 5 live globes
    _write_live_preview_atomic(
        model, out_root / "live_preview.npz", start_year, 0.0, float(model.sim_time_sec / C.SECONDS_PER_DAY), 0.0
    )

    steps_per_day = max(int(round(C.SECONDS_PER_DAY / cfg.dt_host)), 1)
    end_days_limit = model.calendar.days_until(getattr(out_cfg, "end_date", ""))
    max_total_steps = (end_days_limit * steps_per_day) if (end_days_limit is not None and args.years is None) else None
    if end_days_limit is not None and args.years is None:
        # Ensure enough outer year iterations to cover end_date
        years = max(years, int(math.ceil(end_days_limit / 360.0)) + 1)

    sample_stride = max(int(round(out_cfg.monthly_mean_sample_hours * 3600.0 / cfg.dt_host)), 1)
    csv_stride_steps = max(int(out_cfg.daily_csv_interval_days) * steps_per_day, 1)
    preview_enabled = bool(getattr(out_cfg, "live_preview_enabled", True))
    cfg_preview_stride = int(getattr(out_cfg, "live_preview_interval_steps", 0) or 0)
    preview_stride_steps = max(cfg_preview_stride, 1) if cfg_preview_stride > 0 else max(int(round(3600.0 / cfg.dt_host)), 1)
    hf_enabled = bool(getattr(out_cfg, "highfreq_enabled", False))
    hf_stride_steps = max(int(round(float(getattr(out_cfg, "highfreq_interval_hours", 1.0)) * 3600.0 / cfg.dt_host)), 1)
    hf_include_upper = bool(getattr(out_cfg, "highfreq_include_upper_air", True))
    hf_k_dev: torch.Tensor | None = None
    hf_z_km = np.array([], dtype=np.float32)
    hf_k_np = np.array([], dtype=np.int32)
    zm_lat_deg = np.array([], dtype=np.float32)
    zm_bin_idx: torch.Tensor | None = None
    zm_w_mat: torch.Tensor | None = None
    if hf_enabled:
        hf_k_dev, hf_z_km, hf_k_np = _parse_hf_levels(
            model.vgrid, str(getattr(out_cfg, "highfreq_upper_air_km", "10,20,30,50,75"))
        )
        zm_lat_deg, zm_bin_idx, zm_w_mat = _build_zonal_bin_matrix(model.mesh, n_lat=36)
        print(
            f"[HighFreq] Enabled: every {getattr(out_cfg, 'highfreq_interval_hours', 3.0):.2g} h "
            f"({hf_stride_steps} steps) | upper-air levels={hf_z_km.round(1).tolist()} km (k={hf_k_np.tolist()})",
            flush=True,
        )

    import shutil

    single_partition = out_cfg.zarr_dir_partition == "single"
    if single_partition and start_year == 1 and resume_step_in_yr == 0:
        for p in (
            out_root / "monthly.zarr",
            out_root / "snapshots.zarr",
            out_root / "cmip7_monthly.zarr",
            out_root / "highfreq.zarr",
            out_root / "zonal_waves.zarr",
        ):
            if p.exists():
                shutil.rmtree(p)

    stop_requested_reason: list[str] = []

    def _on_stop_signal(signum: int, _frame: Any) -> None:
        if not stop_requested_reason:
            try:
                sig_name = signal.Signals(signum).name
            except Exception:
                sig_name = f"sig{signum}"
            stop_requested_reason.append(sig_name)
        if signum == signal.SIGINT:
            signal.signal(signal.SIGINT, signal.SIG_DFL)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_stop_signal)
        except Exception:
            pass

    stop_by_end_date = False
    for year in range(start_year, years + 1):
        cal_yr_cur = model.calendar.start_year + year - 1
        cal_yr_days = days_in_year(cal_yr_cur, model.calendar.calendar_type)
        if args.days_per_year is not None:
            eff_days_per_year = float(args.days_per_year)
        elif float(out_cfg.days_per_year) > 0.0 and abs(float(out_cfg.days_per_year) - C.DAYS_PER_YEAR) > 1.0e-3:
            eff_days_per_year = float(out_cfg.days_per_year)
        else:
            eff_days_per_year = float(cal_yr_days)
        steps_per_year = max(int(round(eff_days_per_year * C.SECONDS_PER_DAY / cfg.dt_host)), 12)
        n_mean_periods = max(int(out_cfg.monthly_mean_periods_per_year), 1)
        mean_bounds = _compute_calendar_bounds(
            model.calendar, cal_yr_cur, steps_per_year, n_mean_periods, cfg.dt_host, eff_days_per_year
        )
        n_snap_periods = max(int(out_cfg.snapshots_periods_per_year), 1)
        snap_steps = {int(round(s * steps_per_year / float(n_snap_periods))) for s in range(1, n_snap_periods + 1)}

        y_dir = out_root / f"year_{year:04d}"
        y_dir.mkdir(parents=True, exist_ok=True)
        monthly_zarr = (out_root / "monthly.zarr") if single_partition else (y_dir / "monthly.zarr")
        snap_zarr = (out_root / "snapshots.zarr") if single_partition else (y_dir / "snapshots.zarr")
        cmip7_zarr = (out_root / "cmip7_monthly.zarr") if single_partition else (y_dir / "cmip7_monthly.zarr")
        cmip7_daily_zarr = (out_root / "cmip7_daily.zarr") if single_partition else (y_dir / "cmip7_daily.zarr")
        highfreq_zarr = (out_root / "highfreq.zarr") if single_partition else (y_dir / "highfreq.zarr")
        zonal_waves_zarr = (out_root / "zonal_waves.zarr") if single_partition else (y_dir / "zonal_waves.zarr")
        csv_path = y_dir / "daily_global.csv"

        is_mid_resume = (year == start_year and resume_step_in_yr > 0)

        # Clean partial current-year Zarr only in yearly-partition mode when starting year fresh
        if not single_partition and not is_mid_resume:
            for p in (monthly_zarr, snap_zarr, cmip7_zarr, cmip7_daily_zarr, highfreq_zarr, zonal_waves_zarr):
                if p.exists():
                    shutil.rmtree(p)

        if out_cfg.daily_csv_enabled and not (is_mid_resume and csv_path.exists()):
            with open(csv_path, "w", newline="") as f_csv:
                csv.writer(f_csv).writerow([
                    "year", "date", "day_in_yr", "sim_days", "ts_k", "olr_wm2", "asr_wm2",
                    "net_toa_wm2", "precip_mm_d", "gpp_umol", "lai", "seaice_mkm2", "wall_s_per_day",
                ])

        day_accum = {"ts": 0.0, "olr": 0.0, "asr": 0.0, "p": 0.0, "gpp": 0.0, "lai": 0.0, "ice": 0.0}
        day_cnt = 0
        daily_2d_bin = y_dir / "daily_2d_t2pr.bin"
        daily_2d_enabled = bool(out_cfg.daily_csv_enabled) and (model.mesh.n_cells <= 12000)
        if daily_2d_enabled and not (is_mid_resume and daily_2d_bin.exists()) and daily_2d_bin.exists():
            daily_2d_bin.unlink(missing_ok=True)
        day_t2_2d_sum: torch.Tensor | None = None
        day_pr_2d_sum: torch.Tensor | None = None
        day_2d_cnt = 0
        mon_accum = (
            dict(resume_mon_accum)
            if (is_mid_resume and resume_mon_accum is not None)
            else {"ts": 0.0, "olr": 0.0, "asr": 0.0, "p": 0.0, "gpp": 0.0, "lai": 0.0, "ice": 0.0}
        )
        mon_cnt = resume_mon_cnt if is_mid_resume else 0
        mon_esm_sums: dict[str, torch.Tensor] = dict(resume_mon_esm_sums) if is_mid_resume else {}
        mon_esm_cnt = resume_mon_esm_cnt if is_mid_resume else 0
        hr_t2_sum: torch.Tensor | None = None
        hr_precip_sum: torch.Tensor | None = None
        hr_olr_sum: torch.Tensor | None = None
        hr_lgt_sum: torch.Tensor | None = None
        hr_spr_sum: torch.Tensor | None = None
        hr_elv_sum: torch.Tensor | None = None
        hr_bjet_sum: torch.Tensor | None = None
        hr_gjet_sum: torch.Tensor | None = None
        hr_cnt = 0
        hf_t2_sum: torch.Tensor | None = None
        hf_precip_sum: torch.Tensor | None = None
        hf_olr_sum: torch.Tensor | None = None
        hf_cnt = 0
        hf_times: list[float] = []
        hf_buf_2d: dict[str, list[torch.Tensor]] = {"precip_mm_day": [], "olr": [], "t2_k": []}
        hf_buf_up: dict[str, list[torch.Tensor]] = {"temp_hf": [], "u_hf": [], "v_hf": [], "w_hf": []}
        zw_buf: dict[str, list[torch.Tensor]] = {}
        shadow_csv_buf: list[list[Any]] = []

        def _flush_shadow_csv() -> None:
            if shadow_csv is None or not shadow_csv_buf:
                return
            with open(shadow_csv, "a", newline="") as f_sh:
                csv.writer(f_sh).writerows(shadow_csv_buf)
            shadow_csv_buf.clear()

        def _filter_unseen_indices(store_path: Path, times: list[float]) -> list[int]:
            if not store_path.exists():
                return list(range(len(times)))
            try:
                import xarray as _xr

                with _xr.open_zarr(store_path, consolidated=False, decode_times=False) as _ds_ex:
                    if "time" in _ds_ex and int(_ds_ex.sizes.get("time", 0)) > 0:
                        t_last = float(_ds_ex["time"].values[-1])
                        return [i for i, tv in enumerate(times) if tv > t_last + 1.0e-9]
            except Exception:
                pass
            return list(range(len(times)))

        def _flush_highfreq_buffers() -> None:
            if not hf_enabled or not hf_times:
                return
            keep_hf = _filter_unseen_indices(highfreq_zarr, hf_times)
            if keep_hf:
                t_hf = [hf_times[i] for i in keep_hf]
                b2_keys = [k for k, v in hf_buf_2d.items() if v]
                b2_hf: dict[str, list[np.ndarray]] = {}
                if b2_keys:
                    b2_arr = torch.stack(
                        [torch.stack([hf_buf_2d[k][i] for i in keep_hf], dim=0) for k in b2_keys], dim=0
                    ).detach().cpu().numpy().astype(np.float32)
                    b2_hf = {k: list(b2_arr[ki]) for ki, k in enumerate(b2_keys)}
                bup_hf: dict[str, list[np.ndarray]] = {}
                if hf_include_upper:
                    bup_keys = [k for k, v in hf_buf_up.items() if v]
                    if bup_keys:
                        bup_arr = torch.stack(
                            [torch.stack([hf_buf_up[k][i] for i in keep_hf], dim=0) for k in bup_keys], dim=0
                        ).detach().cpu().numpy().astype(np.float32)
                        bup_hf = {k: list(bup_arr[ki]) for ki, k in enumerate(bup_keys)}
                append_zarr(
                    _align_ds_to_root_mesh(
                        _build_highfreq_xarray(model, t_hf, b2_hf, bup_hf, hf_z_km, hf_k_np),
                        zarr_atm_out_idx,
                        zarr_ocn_out_idx,
                    ),
                    highfreq_zarr,
                )
            if zw_buf:
                keep_zw = _filter_unseen_indices(zonal_waves_zarr, hf_times)
                if keep_zw:
                    t_zw = [hf_times[i] for i in keep_zw]
                    zw_keys = [k for k, v in zw_buf.items() if v]
                    b_zw: dict[str, list[np.ndarray]] = {}
                    if zw_keys:
                        zw_arr = torch.stack(
                            [torch.stack([zw_buf[k][i] for i in keep_zw], dim=0) for k in zw_keys], dim=0
                        ).detach().cpu().numpy().astype(np.float32)
                        b_zw = {k: list(zw_arr[ki]) for ki, k in enumerate(zw_keys)}
                    append_zarr(
                        _build_zonal_waves_xarray(model, t_zw, b_zw, zm_lat_deg),
                        zonal_waves_zarr,
                    )
            hf_times.clear()
            for v in hf_buf_2d.values():
                v.clear()
            for v in hf_buf_up.values():
                v.clear()
            for v in zw_buf.values():
                v.clear()
        t_hr0 = time.perf_counter()
        m_idx = resume_m_idx if is_mid_resume else 0
        m_sums: dict[str, torch.Tensor] = resume_m_sums if is_mid_resume else {}
        m_cnt = resume_m_cnt if is_mid_resume else 0
        step_start = (resume_step_in_yr + 1) if is_mid_resume else 1
        resume_step_in_yr = 0
        resume_m_idx = 0
        resume_m_cnt = 0
        resume_m_sums = {}
        resume_mon_accum = None
        resume_mon_cnt = 0
        resume_mon_esm_sums = {}
        resume_mon_esm_cnt = 0
        t_day0 = time.perf_counter()
        last_log_wall_t = t_day0
        last_preview_wall_t = t_day0
        prev_cal_month = model.calendar.date_at(model.sim_time_sec).month

        day_accum_gpu = torch.zeros(7, device=dev, dtype=torch.float64 if dev.type == "cuda" else torch.float32) if bool(out_cfg.daily_csv_enabled) else None
        for step_in_yr in range(step_start, steps_per_year + 1):
            is_monthly_end = (
                out_cfg.monthly_mean_enabled
                and m_idx + 1 < len(mean_bounds)
                and step_in_yr >= mean_bounds[m_idx + 1]
            )
            is_monthly_sample = out_cfg.monthly_mean_enabled and (
                (step_in_yr % sample_stride == 0) or is_monthly_end
            )
            is_snap_step = out_cfg.snapshots_enabled and (step_in_yr in snap_steps)
            next_cal_month = model.calendar.date_at(model.sim_time_sec + cfg.dt_host).month
            is_month_restart = (
                getattr(out_cfg, "restart_monthly", True)
                and (next_cal_month != prev_cal_month)
                and (step_in_yr < steps_per_year)
            )
            is_year_end = (step_in_yr == steps_per_year) or (
                max_total_steps is not None and (model.step_count + 1) >= max_total_steps
            )
            is_daily_flush = (step_in_yr % csv_stride_steps == 0) or is_monthly_end or is_month_restart or is_year_end
            if cfg_preview_stride > 0:
                is_preview_step = preview_enabled and (step_in_yr % preview_stride_steps == 0)
            else:
                is_preview_step = preview_enabled and (step_in_yr % preview_stride_steps == 0) and (
                    step_in_yr == 1 or is_daily_flush or (time.perf_counter() - last_preview_wall_t) >= 10.0
                )
            is_nan_check = (step_in_yr % 60 == 0) or is_daily_flush
            is_sync_step = is_preview_step or is_monthly_sample or is_snap_step or is_month_restart or is_year_end

            diag = step_aoba_model(
                model,
                compute_diagnostics=False if day_accum_gpu is not None else bool(out_cfg.daily_csv_enabled),
                sync_host_surface=is_sync_step,
                accum_diag_gpu=day_accum_gpu,
            )

            if day_accum_gpu is not None:
                day_cnt += 1
                mon_cnt += 1
                if is_nan_check or is_monthly_end:
                    _dg_vals = day_accum_gpu.detach().cpu().tolist()
                    _dvals = (
                        ("Ts", _dg_vals[0]), ("OLR", _dg_vals[1]), ("ASR", _dg_vals[2]),
                        ("P", _dg_vals[3]), ("GPP", _dg_vals[4]), ("LAI", _dg_vals[5]), ("Ice", _dg_vals[6]),
                    )
                    _bad_d = [f"{k}={v}" for k, v in _dvals if not math.isfinite(v)]
                    if str(cfg.co2_mode).strip().lower() == "prognostic":
                        _co2_chk = float(model.current_co2_ppmv())
                        if not math.isfinite(_co2_chk):
                            _bad_d.append(f"CO2={_co2_chk}")
                    if _bad_d:
                        _abort_if_nonfinite(
                            model, year, step_in_yr, diag.date_str,
                            reason="non-finite step diagnostics: " + ", ".join(_bad_d),
                        )
                    if is_daily_flush or is_monthly_end:
                        day_accum["ts"] += _dg_vals[0]
                        day_accum["olr"] += _dg_vals[1]
                        day_accum["asr"] += _dg_vals[2]
                        day_accum["p"] += _dg_vals[3]
                        day_accum["gpp"] += _dg_vals[4]
                        day_accum["lai"] += _dg_vals[5]
                        day_accum["ice"] += _dg_vals[6]
                        mon_accum["ts"] += _dg_vals[0]
                        mon_accum["olr"] += _dg_vals[1]
                        mon_accum["asr"] += _dg_vals[2]
                        mon_accum["p"] += _dg_vals[3]
                        mon_accum["gpp"] += _dg_vals[4]
                        mon_accum["lai"] += _dg_vals[5]
                        mon_accum["ice"] += _dg_vals[6]
                        day_accum_gpu.zero_()
            else:
                day_accum["ts"] += diag.global_mean_t_sfc_k
                day_accum["olr"] += diag.global_mean_olr_wm2
                day_accum["asr"] += diag.global_mean_asr_wm2
                day_accum["p"] += diag.global_mean_precip_mm_day
                day_accum["gpp"] += diag.land_mean_gpp_umol
                day_accum["lai"] += diag.land_mean_lai
                day_accum["ice"] += diag.seaice_area_million_km2
                day_cnt += 1

                mon_accum["ts"] += diag.global_mean_t_sfc_k
                mon_accum["olr"] += diag.global_mean_olr_wm2
                mon_accum["asr"] += diag.global_mean_asr_wm2
                mon_accum["p"] += diag.global_mean_precip_mm_day
                mon_accum["gpp"] += diag.land_mean_gpp_umol
                mon_accum["lai"] += diag.land_mean_lai
                mon_accum["ice"] += diag.seaice_area_million_km2
                mon_cnt += 1
            # Zero-sync on-device monthly accumulators for intermittent ESM fluxes (MAML fires, lightning, BNF, O3 dep)
            _esm_step: dict[str, torch.Tensor] = {}
            if model.land_carbon is not None:
                _lc = model.land_carbon
                _esm_step["lc_fire_c"] = _lc.fire_c_kgc_m2s
                _esm_step["lc_ba_s"] = _lc.burned_frac_s
                if _lc.bnf_kgn_m2s is not None:
                    _esm_step["lc_bnf"] = _lc.bnf_kgn_m2s
                if _lc.n_leach_kgn_m2s is not None:
                    _esm_step["lc_leach"] = _lc.n_leach_kgn_m2s
                if getattr(_lc, "n_denit_kgn_m2s", None) is not None:
                    _esm_step["lc_denit"] = _lc.n_denit_kgn_m2s
            if model.last_lightning is not None:
                _esm_step["lgt_tot"] = model.last_lightning.flash_tot_cell
                _esm_step["lgt_cg"] = model.last_lightning.flash_cg_cell
                _esm_step["lgt_lnox"] = model.last_lightning.n_dep_lnox_cell
            if getattr(model, "last_red_sprites", None) is not None:
                _esm_step["tle_sprite"] = model.last_red_sprites.sprite_rate_cell
                if getattr(model.last_red_sprites, "elves_rate_cell", None) is not None:
                    _esm_step["tle_elves"] = model.last_red_sprites.elves_rate_cell
            if getattr(model, "meso_nox", None) is not None:
                _esm_step["meso_nlc"] = model.meso_nox.nlc_frac
            if model.ozone is not None:
                _esm_step["oz_dep"] = model.ozone.o3_drydep_kgm2s
            if getattr(model, "water_isotopes", None) is not None and "rain" in model.rad_cache:
                _esm_step.update(
                    precip_isotope_step_terms(model.water_isotopes, model.rad_cache["rain"] + model.rad_cache["snow"])
                )
                _esm_step.update(inland_isotope_step_terms(
                    model.water_isotopes,
                    model.river.discharge_m3s if model.river is not None else None,
                    model.lakes.f_lake if getattr(model, "lakes", None) is not None else None,
                ))
            if _esm_step:
                if mon_esm_cnt == 0:
                    mon_esm_sums = {k: _clone_owned(v, m_sums_dev) for k, v in _esm_step.items()}
                else:
                    for k, v in _esm_step.items():
                        v_acc = v.detach().to(m_sums_dev)
                        if k in mon_esm_sums:
                            if mon_esm_sums[k].device != m_sums_dev:
                                mon_esm_sums[k] = _clone_owned(mon_esm_sums[k], m_sums_dev)
                            mon_esm_sums[k] += v_acc
                        else:
                            mon_esm_sums[k] = _clone_owned(v_acc, m_sums_dev)
                mon_esm_cnt += 1
            if cmip7_acc is not None:
                cmip7_acc.update_step_extrema(
                    model,
                    end_of_day=(step_in_yr % steps_per_day == 0 or step_in_yr == steps_per_year),
                )
            if cmip7_daily_acc is not None:
                cmip7_daily_acc.update_step_extrema(model)
                _daily_hr_stride = max(int(round(3600.0 / float(cfg.dt_host))), 1)
                if (step_in_yr % _daily_hr_stride == 0) or (step_in_yr % steps_per_day == 0) or (step_in_yr == steps_per_year):
                    cmip7_daily_acc.sample(model)
                if (step_in_yr % steps_per_day == 0) or (step_in_yr == steps_per_year):
                    cmip7_daily_acc.finalize_day(float(diag.sim_time_days))

            # Accumulate 1-hour-mean 2D preview fields on device
            _, _, temp0_p = diagnose_pressure_temperature(
                model.atmos.rho_d[0:1], model.atmos.theta_m[0:1], model.atmos.q_v[0:1]
            )
            if is_sync_step or model.sfc_sub is None:
                t_sfc_p = torch.where(model.mesh.surf_type == SURF_OCEAN, model.sfc.t_ocean_ml, model.sfc.t_canopy)
            else:
                from aoba.coupled_model import resolve_crm_sfc_tiles

                ss = model.sfc_sub
                n_sub = resolve_crm_sfc_tiles(model.cfg)
                t_sfc_p = torch.where(ss.surf_type == SURF_OCEAN, ss.t_ocean_ml, ss.t_canopy).reshape(model.mesh.n_cells, n_sub).mean(dim=-1)
            t2_inst = 0.35 * t_sfc_p + 0.65 * temp0_p[0]
            rain_p = model.rad_cache.get("rain", torch.zeros_like(t2_inst))
            snow_p = model.rad_cache.get("snow", torch.zeros_like(t2_inst))
            precip_inst = (rain_p + snow_p) * C.SECONDS_PER_DAY
            olr_inst = model.rad_cache.get("olr", 0.85 * C.STEFAN_BOLTZMANN * torch.clamp(t_sfc_p, min=150.0) ** 4)
            if hr_t2_sum is None:
                hr_t2_sum = t2_inst.clone()
                hr_precip_sum = precip_inst.clone()
                hr_olr_sum = olr_inst.clone()
            else:
                hr_t2_sum += t2_inst
                hr_precip_sum += precip_inst
                hr_olr_sum += olr_inst
            if daily_2d_enabled:
                if day_t2_2d_sum is None:
                    day_t2_2d_sum = t2_inst.detach().clone()
                    day_pr_2d_sum = precip_inst.detach().clone()
                else:
                    day_t2_2d_sum += t2_inst.detach()
                    day_pr_2d_sum += precip_inst.detach()
                day_2d_cnt += 1
            if getattr(model, "last_lightning", None) is not None:
                _lgt_inst = model.last_lightning.flash_tot_cell
                hr_lgt_sum = _lgt_inst.clone() if hr_lgt_sum is None else (hr_lgt_sum + _lgt_inst)
            if getattr(model, "last_red_sprites", None) is not None:
                _sp_o = model.last_red_sprites
                _spr_inst = _sp_o.sprite_rate_cell
                if getattr(_sp_o, "halo_rate_cell", None) is not None:
                    _spr_inst = _spr_inst + _sp_o.halo_rate_cell
                hr_spr_sum = _spr_inst.clone() if hr_spr_sum is None else (hr_spr_sum + _spr_inst)
                if getattr(_sp_o, "elves_rate_cell", None) is not None:
                    _e_inst = _sp_o.elves_rate_cell
                    hr_elv_sum = _e_inst.clone() if hr_elv_sum is None else (hr_elv_sum + _e_inst)
                if getattr(_sp_o, "blue_jet_rate_cell", None) is not None:
                    _bj_inst = _sp_o.blue_jet_rate_cell
                    hr_bjet_sum = _bj_inst.clone() if hr_bjet_sum is None else (hr_bjet_sum + _bj_inst)
                if getattr(_sp_o, "gigantic_jet_rate_cell", None) is not None:
                    _gj_inst = _sp_o.gigantic_jet_rate_cell
                    hr_gjet_sum = _gj_inst.clone() if hr_gjet_sum is None else (hr_gjet_sum + _gj_inst)
            hr_cnt += 1

            if hf_enabled:
                if hf_t2_sum is None:
                    hf_t2_sum = t2_inst.clone()
                    hf_precip_sum = precip_inst.clone()
                    hf_olr_sum = olr_inst.clone()
                else:
                    hf_t2_sum += t2_inst
                    hf_precip_sum += precip_inst
                    hf_olr_sum += olr_inst
                hf_cnt += 1
                if step_in_yr % hf_stride_steps == 0 and hf_cnt > 0:
                    inv_hf = 1.0 / float(hf_cnt)
                    hf_times.append(float(model.sim_time_sec / C.SECONDS_PER_DAY))
                    hf_buf_2d["precip_mm_day"].append((hf_precip_sum * inv_hf).detach().to(m_sums_dev))
                    hf_buf_2d["olr"].append((hf_olr_sum * inv_hf).detach().to(m_sums_dev))
                    hf_buf_2d["t2_k"].append((hf_t2_sum * inv_hf).detach().to(m_sums_dev))
                    u_hf_full, v_hf_full = get_atmos_cell_winds(model.mesh, model.atmos)
                    _, _, t_hf_full = diagnose_pressure_temperature(
                        model.atmos.rho_d, model.atmos.theta_m, model.atmos.q_v
                    )
                    if hf_include_upper and hf_k_dev is not None and hf_k_dev.numel() > 0:
                        w_hf_full = 0.5 * (model.atmos.w[:-1] + model.atmos.w[1:])
                        hf_buf_up["temp_hf"].append(t_hf_full.index_select(0, hf_k_dev).detach().to(m_sums_dev))
                        hf_buf_up["u_hf"].append(u_hf_full.index_select(0, hf_k_dev).detach().to(m_sums_dev))
                        hf_buf_up["v_hf"].append(v_hf_full.index_select(0, hf_k_dev).detach().to(m_sums_dev))
                        hf_buf_up["w_hf"].append(w_hf_full.index_select(0, hf_k_dev).detach().to(m_sums_dev))
                    if zm_bin_idx is not None and zm_w_mat is not None:
                        zw_snap = _compute_zonal_wave_snapshot(
                            model, u_hf_full, v_hf_full, t_hf_full, zm_bin_idx, zm_w_mat, as_numpy=False
                        )
                        for kz, vz in zw_snap.items():
                            zw_buf.setdefault(kz, []).append(vz)
                    hf_t2_sum = None
                    hf_precip_sum = None
                    hf_olr_sum = None
                    hf_cnt = 0
                    if len(hf_times) >= 120:
                        _flush_highfreq_buffers()

            if is_preview_step and hr_cnt > 0:
                wall_hr = time.perf_counter() - t_hr0
                t_hr0 = time.perf_counter()
                _write_live_preview_atomic(
                    model,
                    out_root / "live_preview.npz",
                    year,
                    float(step_in_yr) / float(steps_per_day),
                    model.sim_time_sec / C.SECONDS_PER_DAY,
                    wall_hr * (float(steps_per_day) / float(max(hr_cnt, 1))),
                    t2_k_override=hr_t2_sum / float(hr_cnt),
                    precip_mm_day_override=hr_precip_sum / float(hr_cnt),
                    olr_override=hr_olr_sum / float(hr_cnt),
                    lightning_override=(hr_lgt_sum / float(hr_cnt)) if hr_lgt_sum is not None else None,
                    sprite_override=(hr_spr_sum / float(hr_cnt)) if hr_spr_sum is not None else None,
                    elves_override=(hr_elv_sum / float(hr_cnt)) if hr_elv_sum is not None else None,
                    blue_jet_override=(hr_bjet_sum / float(hr_cnt)) if hr_bjet_sum is not None else None,
                    gigantic_jet_override=(hr_gjet_sum / float(hr_cnt)) if hr_gjet_sum is not None else None,
                    async_write=True,
                )
                last_preview_wall_t = time.perf_counter()
                now_live_t = time.perf_counter()
                if (now_live_t - last_log_wall_t) >= 20.0:
                    day_now = float(step_in_yr) / float(max(steps_per_day, 1))
                    pct_yr = 100.0 * float(step_in_yr) / float(max(steps_per_year, 1))
                    inv_hr = 1.0 / float(hr_cnt)
                    t2_now = float(hr_t2_sum.mean().item()) * inv_hr
                    p_now = float(hr_precip_sum.mean().item()) * inv_hr
                    ml_live = _format_ossp_ml_status(model, last_shadow_metrics, compact=True)
                    print(
                        f"[LIVE {diag.date_str} | Y{year:02d} D{day_now:6.2f} ({pct_yr:5.1f}%)] "
                        f"step={step_in_yr}/{steps_per_year} | T2={t2_now:6.2f} K | P={p_now:4.2f} mm/d"
                        f"{ml_live} | +{now_live_t - last_log_wall_t:4.1f}s",
                        flush=True,
                    )
                    last_log_wall_t = now_live_t
                hr_t2_sum = None
                hr_precip_sum = None
                hr_olr_sum = None
                hr_lgt_sum = None
                hr_spr_sum = None
                hr_elv_sum = None
                hr_bjet_sum = None
                hr_gjet_sum = None
                hr_cnt = 0

            if out_cfg.monthly_mean_enabled and (
                step_in_yr % sample_stride == 0
                or (m_idx + 1 < len(mean_bounds) and step_in_yr >= mean_bounds[m_idx + 1])
            ):
                sample: dict[str, torch.Tensor] = {}
                pres_c = temp_c = None
                if out_cfg.monthly_mean_include_2d or out_cfg.monthly_mean_include_3d:
                    pres_c, _, temp_c = diagnose_pressure_temperature(model.atmos.rho_d, model.atmos.theta_m, model.atmos.q_v)
                if out_cfg.monthly_mean_include_2d:
                    assert pres_c is not None
                    rain = model.rad_cache.get("rain", torch.zeros_like(model.sfc.t_ocean_ml))
                    snow = model.rad_cache.get("snow", torch.zeros_like(model.sfc.t_ocean_ml))
                    evap = model.rad_cache.get("evap", torch.zeros_like(model.sfc.t_ocean_ml))
                    gpp_c = model.rad_cache.get("gpp", torch.zeros_like(model.sfc.t_ocean_ml))
                    olr_c = model.rad_cache.get("olr", torch.zeros_like(model.sfc.t_ocean_ml))
                    asr_c = model.rad_cache.get("asr", torch.zeros_like(model.sfc.t_ocean_ml))
                    bio_m = model.sfc.bio
                    fc4_m = torch.clamp(bio_m.f_c4, 0.0, 1.0)
                    fevg_m = torch.clamp(bio_m.f_evg, 0.0, 1.0) if bio_m.f_evg is not None else torch.zeros_like(fc4_m)
                    vcmax_m = (1.0 - fc4_m) * bio_m.vcmax25_c3 + fc4_m * bio_m.vcmax25_c4
                    chi_m = bio_m.chi_leaf if bio_m.chi_leaf is not None else torch.zeros_like(fc4_m)
                    dz_4m = model.atmos.dz_c[:, :, None, None]
                    lwp_4d = model.crm.rho_d * model.crm.q_c * dz_4m
                    _has_crm_stu_m = bool(getattr(model.cfg, "enable_crm_self_distill", False)) and (getattr(model, "crm_distill", None) is not None)
                    qs_4m = None if _has_crm_stu_m else getattr(model.crm, "q_s", None)
                    qs_4m_eff = (
                        qs_4m
                        if qs_4m is not None
                        else torch.where(
                            temp_c[: lwp_4d.shape[0], :, None, None] < 263.15,
                            model.crm.q_p,
                            torch.zeros_like(model.crm.q_p),
                        )
                    )
                    iwp_4d = model.crm.rho_d * (model.crm.q_i + 0.5 * qs_4m_eff) * dz_4m
                    lwp_sub_m = lwp_4d.sum(dim=0)
                    iwp_sub_m = iwp_4d.sum(dim=0)
                    nc_m = model.mesh.n_cells
                    # CERES/MODIS IR+VIS radiative total-cloud detection threshold tau > 0.05 matching RAD_SNOW_OPT_FRAC
                    tau_4d = 150.0 * lwp_4d + 27.3 * (model.crm.rho_d * model.crm.q_i * dz_4m) + 6.5 * float(C.RAD_SNOW_OPT_FRAC) * (model.crm.rho_d * qs_4m_eff * dz_4m)
                    p4 = pres_c[: tau_4d.shape[0], :, None, None]
                    if tau_4d.shape[2] * tau_4d.shape[3] == 1 and "f_cld" in model.rad_cache:
                        # Single-column OSSP mode: deterministic N_cosp = 20 non-colliding SCOPS max-random overlap
                        f_cld_2d = torch.clamp(model.rad_cache["f_cld"][: tau_4d.shape[0]], 0.0, 1.0)
                        tau_lay_2d = tau_4d[:, :, 0, 0]
                        p_2d = p4[:, :, 0, 0]
                        tau_in_2d = torch.where(f_cld_2d > 1.0e-4, tau_lay_2d / torch.clamp(f_cld_2d, min=1.0e-4), torch.zeros_like(tau_lay_2d))
                        n_cosp = 20
                        c_tot_acc = torch.zeros(nc_m, device=olr_c.device, dtype=olr_c.dtype)
                        c_l_acc = torch.zeros_like(c_tot_acc)
                        c_m_acc = torch.zeros_like(c_tot_acc)
                        c_h_acc = torch.zeros_like(c_tot_acc)
                        for i_sc in range(n_cosp):
                            r_cur = torch.full_like(f_cld_2d[0], (i_sc + 0.5) / float(n_cosp))
                            tau_abv = torch.zeros_like(c_tot_acc)
                            tau_l = torch.zeros_like(c_tot_acc)
                            tau_m = torch.zeros_like(c_tot_acc)
                            tau_h = torch.zeros_like(c_tot_acc)
                            f_prev = torch.zeros_like(c_tot_acc)
                            for k_sc in range(int(f_cld_2d.shape[0]) - 1, -1, -1):
                                f_k = f_cld_2d[k_sc]
                                u_norm = torch.clamp((r_cur - f_prev) / torch.clamp(1.0 - f_prev, min=1.0e-6), 0.0, 1.0 - 1.0e-7)
                                u_ind = torch.frac(u_norm + 0.61803399 * float(k_sc + 1))
                                r_ind = f_prev + (1.0 - f_prev) * u_ind
                                r_cur = torch.where(f_k <= f_prev, r_cur, torch.where(r_cur <= f_prev, r_cur, r_ind))
                                hit = (r_cur < f_k).to(olr_c.dtype)
                                dt_sc = hit * tau_in_2d[k_sc]
                                unatt_sc = (tau_abv < 4.8).to(olr_c.dtype)
                                pk = p_2d[k_sc]
                                tau_h = tau_h + torch.where(pk < 44000.0, dt_sc * unatt_sc, torch.zeros_like(dt_sc))
                                tau_m = tau_m + torch.where((pk >= 44000.0) & (pk <= 68000.0), dt_sc * unatt_sc, torch.zeros_like(dt_sc))
                                tau_l = tau_l + torch.where(pk > 68000.0, dt_sc * unatt_sc, torch.zeros_like(dt_sc))
                                tau_abv = tau_abv + dt_sc
                                f_prev = f_k
                            c_tot_acc = c_tot_acc + (tau_abv > 0.05).to(olr_c.dtype)
                            c_l_acc = c_l_acc + (tau_l > 0.05).to(olr_c.dtype)
                            c_m_acc = c_m_acc + (tau_m > 0.05).to(olr_c.dtype)
                            c_h_acc = c_h_acc + (tau_h > 0.05).to(olr_c.dtype)
                        sc_cosp = 100.0 / float(n_cosp)
                        clt_m = c_tot_acc * sc_cosp
                        cll_m = c_l_acc * sc_cosp
                        clm_m = c_m_acc * sc_cosp
                        clh_m = c_h_acc * sc_cosp
                    else:
                        tau_above_4d = torch.cumsum(tau_4d.flip(0), dim=0).flip(0) - tau_4d
                        unatt_4d = tau_above_4d < 4.8
                        clt_m = ((tau_4d.sum(dim=0) > 0.05).to(olr_c.dtype).reshape(nc_m, -1).mean(dim=-1)) * 100.0
                        cll_m = ((tau_4d.masked_fill((p4 <= 68000.0) | (~unatt_4d), 0.0).sum(dim=0) > 0.05).to(olr_c.dtype).reshape(nc_m, -1).mean(dim=-1)) * 100.0
                        clm_m = ((tau_4d.masked_fill((p4 < 44000.0) | (p4 > 68000.0) | (~unatt_4d), 0.0).sum(dim=0) > 0.05).to(olr_c.dtype).reshape(nc_m, -1).mean(dim=-1)) * 100.0
                        clh_m = ((tau_4d.masked_fill((p4 >= 44000.0) | (~unatt_4d), 0.0).sum(dim=0) > 0.05).to(olr_c.dtype).reshape(nc_m, -1).mean(dim=-1)) * 100.0
                    lwp_m = lwp_sub_m.reshape(nc_m, -1).mean(dim=-1)
                    iwp_m = iwp_sub_m.reshape(nc_m, -1).mean(dim=-1)
                    prw_m = (model.atmos.rho_d * model.atmos.q_v * model.atmos.dz_c).sum(dim=0)
                    from aoba.surface import MC_SEAICE_CRIT as _MC_SI_MON

                    f_ice_m = (
                        torch.clamp(model.sfc.f_ice_prog, 0.0, 1.0)
                        if getattr(model.sfc, "f_ice_prog", None) is not None and model.sfc.f_ice_prog is not None
                        else torch.clamp(torch.sqrt(torch.clamp(model.sfc.m_seaice, min=0.0) / _MC_SI_MON), 0.0, 1.0)
                    )
                    sithick_m = torch.where(
                        f_ice_m > 1.0e-3,
                        (torch.clamp(model.sfc.m_seaice, min=0.0) / C.RHO_SEAICE) / torch.clamp(f_ice_m, min=1.0e-3),
                        torch.zeros_like(f_ice_m),
                    )
                    if model.sfc_sub is not None:
                        _f_land_sub = (model.sfc_sub.surf_type == SURF_LAND).reshape(nc_m, -1).to(gpp_c.dtype).mean(dim=-1)
                        _land_dens_inv = torch.where(
                            (model.mesh.surf_type == SURF_LAND) & (_f_land_sub > 0.0),
                            1.0 / torch.clamp(_f_land_sub, min=0.05),
                            torch.ones_like(gpp_c),
                        )
                    else:
                        _land_dens_inv = torch.ones_like(gpp_c)
                    sample.update({
                        "t_ocean_ml": model.sfc.t_ocean_ml,
                        "t_canopy": model.sfc.t_canopy,
                        "m_seaice": model.sfc.m_seaice,
                        "swe_land": model.sfc.swe_land,
                        "w_root": model.sfc.w_root,
                        "lai": model.sfc.bio.lai,
                        "precip_mm_day": (rain + snow) * C.SECONDS_PER_DAY,
                        "olr": olr_c,
                        "asr": asr_c,
                        "evap_mm_day": evap * C.SECONDS_PER_DAY,
                        "gpp": gpp_c * _land_dens_inv,
                        "h_canopy": bio_m.h_canopy,
                        "f_evg": fevg_m,
                        "f_c4": fc4_m,
                        "s_root_cap": bio_m.s_root_cap,
                        "vcmax25": vcmax_m,
                        "chi_leaf": chi_m,
                        "clt": clt_m,
                        "cll": cll_m,
                        "clm": clm_m,
                        "clh": clh_m,
                        "lwp": lwp_m,
                        "iwp": iwp_m,
                        "prw": prw_m,
                        "siconc": f_ice_m * 100.0,
                        "sithick": sithick_m,
                    })
                    if model.ogcm is not None:
                        from aoba.ocean_ogcm import diagnose_ocean_mld_003

                        og = model.ogcm
                        sample["ocn_eta"] = og.eta
                        sample["ocn_sss"] = og.sal[0]
                        if og.h_bl is not None:
                            sample["ocn_h_bl"] = og.h_bl
                        sample["ocn_mld"] = diagnose_ocean_mld_003(og)
                        if og.bgc is not None:
                            bg = og.bgc
                            sample["ocn_chl_sfc"] = bg.chl[0]
                            chl_dcm_max, chl_dcm_idx = bg.chl.max(dim=0)
                            z_lvl_abs = torch.abs(og.z_c) if hasattr(og, "z_c") and og.z_c is not None else (torch.cumsum(og.h_k, dim=0) - 0.5 * og.h_k)
                            sample["ocn_chl_dcm_max"] = chl_dcm_max
                            sample["ocn_chl_dcm_depth"] = z_lvl_abs.to(dtype=chl_dcm_max.dtype)[chl_dcm_idx]
                            sample["ocn_intpp"] = bg.intpp
                            sample["ocn_epc100"] = bg.epc100
                            sample["ocn_fgco2"] = bg.fgco2
                            sample["ocn_spco2"] = bg.spco2_uatm
                            sample["ocn_ph_sfc"] = bg.ph_sfc
                            if bg.fe_sfc is not None:
                                sample["ocn_fe_sfc"] = bg.fe_sfc
                            if bg.fgo2 is not None:
                                sample["ocn_fgo2"] = bg.fgo2
                            if bg.omz_col_frac is not None:
                                sample["ocn_omz_frac"] = bg.omz_col_frac
                            if bg.denit_moln_m2s is not None:
                                sample["ocn_denit"] = bg.denit_moln_m2s
                            if bg.n2fix_moln_m2s is not None:
                                sample["ocn_n2fix"] = bg.n2fix_moln_m2s
                        sample["precip_snow_mm_day"] = snow * C.SECONDS_PER_DAY
                        sample["sw1_dir_sfc"] = model.rad_cache.get("sw1_dir", torch.zeros_like(model.sfc.t_ocean_ml))
                        sample["sw1_dif_sfc"] = model.rad_cache.get("sw1_dif", torch.zeros_like(model.sfc.t_ocean_ml))
                        sample["sw2_dir_sfc"] = model.rad_cache.get("sw2_dir", torch.zeros_like(model.sfc.t_ocean_ml))
                        sample["sw2_dif_sfc"] = model.rad_cache.get("sw2_dif", torch.zeros_like(model.sfc.t_ocean_ml))
                        sample["lw_dn_sfc"] = model.rad_cache.get("lw_dn", torch.zeros_like(model.sfc.t_ocean_ml))
                        sd_sub = model.last_sfc_diag_sub
                        if sd_sub is not None:
                            from aoba.coupled_model import resolve_crm_sfc_tiles

                            n_sub_c = resolve_crm_sfc_tiles(model.cfg)
                            nc_c = model.mesh.n_cells
                            sample["tau_x_sfc"] = sd_sub.tau_x.reshape(nc_c, n_sub_c).mean(dim=-1)
                            sample["tau_y_sfc"] = sd_sub.tau_y.reshape(nc_c, n_sub_c).mean(dim=-1)
                            sample["runoff_total"] = sd_sub.runoff_total.reshape(nc_c, n_sub_c).mean(dim=-1)
                            sample["runoff_glacier"] = sd_sub.runoff_ice.reshape(nc_c, n_sub_c).mean(dim=-1)
                    if model.ozone is not None:
                        sample["o3_tco_du"] = model.ozone.tco_du
                        sample["o3_sfc_ppbv"] = model.ozone.o3_sfc_ppbv
                        # Tropospheric column ozone (WMO/OMI-MLS 150 ppbv ozonopause below 100 hPa)
                        dn_air_o3 = (model.atmos.rho_d * model.atmos.dz_c / 0.0289647) * 6.02214076e23 * 1.0e-4
                        trop_mask = ((model.ozone.o3_vmr < 150.0e-9) & (pres_c > 10000.0)).to(model.ozone.o3_vmr.dtype)
                        sample["o3_tropo_du"] = (model.ozone.o3_vmr * dn_air_o3 * trop_mask).sum(dim=0) / 2.6867e16
                    if model.land_carbon is not None:
                        lc_s = model.land_carbon
                        nc_lc = model.mesh.n_cells
                        def _lc_cm(t: torch.Tensor, scale_land: bool = False) -> torch.Tensor:
                            v = t.reshape(nc_lc, -1).mean(dim=-1) if t.shape[-1] != nc_lc else t
                            return (v * _land_dens_inv) if (scale_land and t.shape[-1] != nc_lc) else v
                        sample["c_veg"] = _lc_cm(lc_s.c_leaf + lc_s.c_wood + lc_s.c_root, scale_land=True)
                        sample["c_soil"] = _lc_cm(lc_s.c_lit_fast + lc_s.c_lit_slow + lc_s.c_soil.sum(dim=0), scale_land=True)
                        sample["npp_land"] = _lc_cm(lc_s.npp_kgc_m2s, scale_land=True)
                        sample["ra_land"] = _lc_cm(lc_s.ra_kgc_m2s, scale_land=True)
                        sample["rh_land"] = _lc_cm(lc_s.rh_kgc_m2s, scale_land=True)
                        sample["nbp_land"] = _lc_cm(lc_s.nbp_kgc_m2s, scale_land=True)
                        if lc_s.n_leaf is not None and lc_s.n_wood is not None and lc_s.n_root is not None:
                            sample["n_veg"] = _lc_cm(lc_s.n_leaf + lc_s.n_wood + lc_s.n_root)
                        if lc_s.n_soil is not None and lc_s.n_lit_fast is not None and lc_s.n_lit_slow is not None:
                            sample["n_soil"] = _lc_cm(lc_s.n_lit_fast + lc_s.n_lit_slow + lc_s.n_soil.sum(dim=0))
                        if lc_s.n_min is not None:
                            sample["n_min"] = _lc_cm(lc_s.n_min)
                        if lc_s.phi_n is not None:
                            sample["phi_n"] = _lc_cm(lc_s.phi_n)
                        if lc_s.f_root_alloc is not None:
                            sample["f_root_alloc"] = _lc_cm(lc_s.f_root_alloc)
                    if model.aerosols is not None:
                        ae_s = model.aerosols
                        sample["aod_ss"] = ae_s.aod_ss
                        sample["aod_so4"] = ae_s.aod_so4
                        sample["aod_bc"] = ae_s.aod_bc
                        sample["aod_oc"] = ae_s.aod_oc
                        sample["ccn_aero_m3"] = ae_s.ccn_aero_m3
                        sample["emis_ss_kgm2s"] = ae_s.emis_ss_kgm2s
                        sample["emis_so4_kgm2s"] = ae_s.emis_so4_kgm2s
                        # Budget: fluxes averaged over every step since the last sample (emis_ss, emis_so4 replace the snapshots)
                        from aoba.aerosols import PB210_LAMBDA_S, RN222_LAMBDA_S, read_budget_means

                        for bk, bv in read_budget_means(ae_s).items():
                            if bk.endswith("_so2") and ae_s.q_so2 is None:
                                continue
                            if bk.endswith("rn222") or bk.endswith("pb210"):
                                if ae_s.q_rn222 is None:
                                    continue
                                sample[f"{bk}_bq_m2s"] = bv * (RN222_LAMBDA_S if bk.endswith("rn222") else PB210_LAMBDA_S)
                            else:
                                sample[f"{bk}_kgm2s"] = bv
                        m_air_ae = model.atmos.rho_d * model.atmos.dz_c
                        if ae_s.budget_acc is not None:
                            for sp_ae in ("ss", "so4", "bc", "oc"):
                                sample[f"load_{sp_ae}_kgm2"] = (m_air_ae * getattr(ae_s, f"q_{sp_ae}")).sum(dim=0)
                        if ae_s.q_so2 is not None and ae_s.q_h2o2 is not None:
                            sample["so2_sfc_kgkg"] = ae_s.q_so2[0]
                            sample["load_so2_kgm2"] = (m_air_ae * ae_s.q_so2).sum(dim=0)
                            sample["load_h2o2_kgm2"] = (m_air_ae * ae_s.q_h2o2).sum(dim=0)
                        if ae_s.q_rn222 is not None and ae_s.q_pb210 is not None:
                            sample["rn222_sfc_bq_kg"] = RN222_LAMBDA_S * ae_s.q_rn222[0]
                            sample["pb210_sfc_mbq_kg"] = 1.0e3 * PB210_LAMBDA_S * ae_s.q_pb210[0]
                            sample["rn222_col_bq_m2"] = RN222_LAMBDA_S * (m_air_ae * ae_s.q_rn222).sum(dim=0)
                            sample["pb210_col_bq_m2"] = PB210_LAMBDA_S * (m_air_ae * ae_s.q_pb210).sum(dim=0)
                    if getattr(model.atmos, "q_dust", None) is not None:
                        sample["dust_col_kgm2"] = (model.atmos.rho_d * model.atmos.q_dust * model.atmos.dz_c).sum(dim=0)
                    if getattr(model, "water_isotopes", None) is not None:
                        sample["d18o_precip_permil"] = model.water_isotopes.d18o_precip_permil
                        sample["_d18o_p_wnum"] = sample["precip_mm_day"] * model.water_isotopes.d18o_precip_permil
                        sample["d18o_snow_permil"] = model.water_isotopes.d18o_snow_permil
                    if getattr(model, "prognostic_co2", None) is not None and model.prognostic_co2.co2_vmr is not None:
                        sample["co2_sfc_ppmv"] = model.prognostic_co2.co2_vmr[0] * 1.0e6
                    if getattr(model, "maml_land", None) is not None:
                        sample["f_wetland"] = model.maml_land.f_wetland.reshape(model.mesh.n_cells, -1).mean(dim=-1)
                    if getattr(model, "lakes", None) is not None:
                        sample["f_lake"] = model.lakes.f_lake
                        sample["h_lake"] = model.lakes.h_lake
                    if getattr(model, "socioecon", None) is not None:
                        se_s = model.socioecon
                        sample["population"] = se_s.population
                        sample["gdp"] = se_s.gdp_cell
                        sample["tfp_climate_level_mult"] = se_s.tfp_climate_mult
                        sample["capital_disaster_depr"] = se_s.capital_disaster_depr
                        nid_s = se_s.nation_id.detach().cpu().numpy()
                        if se_s.n_nations > 0:
                            w_c_arr = np.where(
                                nid_s >= 0,
                                se_s.bargaining_power_w[np.clip(nid_s, 0, se_s.n_nations - 1)],
                                0.0,
                            ).astype(np.float32)
                        else:
                            w_c_arr = np.zeros_like(nid_s, dtype=np.float32)
                        sample["bargaining_power_w"] = torch.as_tensor(w_c_arr, device=m_sums_dev)
                    if model.sfc_sub is not None:
                        ss_d = model.sfc_sub
                        t_sub_2d = ss_d.t_ocean_ml.where(ss_d.surf_type == SURF_OCEAN, ss_d.t_canopy).reshape(nc_m, -1)
                        lai_sub_2d = ss_d.bio.lai.reshape(nc_m, -1)
                        sample["t_sfc_sub_std"] = t_sub_2d.std(dim=-1, unbiased=False)
                        sample["lai_sub_std"] = lai_sub_2d.std(dim=-1, unbiased=False)
                        sample["lai_sub_max"] = lai_sub_2d.max(dim=-1).values
                    if getattr(model, "weathering", None) is not None and model.weathering.alk_flux_mol_m2s is not None:
                        sample["weath_alk_flux"] = model.weathering.alk_flux_mol_m2s
                    _du_ng = model.rad_cache.get("_du_ngwd", None)
                    _dv_ng = model.rad_cache.get("_dv_ngwd", None)
                    if _du_ng is not None and _dv_ng is not None:
                        sample["tau_ngwd_col"] = (
                            model.atmos.rho_d * model.atmos.dz_c * torch.sqrt(_du_ng * _du_ng + _dv_ng * _dv_ng)
                        ).sum(dim=0)
                    _du_og = model.rad_cache.get("_du_ogwd", None)
                    _dv_og = model.rad_cache.get("_dv_ogwd", None)
                    if _du_og is not None and _dv_og is not None:
                        sample["tau_ogwd_col"] = (
                            model.atmos.rho_d * model.atmos.dz_c * torch.sqrt(_du_og * _du_og + _dv_og * _dv_og)
                        ).sum(dim=0)
                    if model.icesheet is not None:
                        sample["h_ice"] = model.icesheet.h_ice
                        sample["z_topo_dyn"] = model.mesh.z_topo
                if out_cfg.monthly_mean_include_3d:
                    assert pres_c is not None and temp_c is not None
                    u_c, v_c = get_atmos_cell_winds(model.mesh, model.atmos)
                    sample.update({
                        "temp": temp_c,
                        "pres": pres_c,
                        "q_v": model.atmos.q_v,
                        "u_zonal": u_c,
                        "v_merid": v_c,
                    })
                    if model.ozone is not None:
                        sample["o3_vmr"] = model.ozone.o3_vmr
                    _ae3 = getattr(model, "aerosols", None)
                    if _ae3 is not None and _ae3.q_rn222 is not None and _ae3.q_pb210 is not None:
                        from aoba.aerosols import PB210_LAMBDA_S, RN222_LAMBDA_S

                        sample["rn222_bq_kg"] = RN222_LAMBDA_S * _ae3.q_rn222
                        sample["pb210_mbq_kg"] = 1.0e3 * PB210_LAMBDA_S * _ae3.q_pb210
                    if model.ogcm is not None:
                        og = model.ogcm
                        ocn_mesh_z = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
                        uo_c, vo_c = get_ogcm_cell_winds(ocn_mesh_z, og)
                        wo_c = 0.5 * (og.w_vel[:-1] + og.w_vel[1:])
                        sample.update({
                            "ocn_temp": og.temp,
                            "ocn_sal": og.sal,
                            "ocn_u_zonal": uo_c,
                            "ocn_v_merid": vo_c,
                            "ocn_w_vel": wo_c,
                        })
                        if og.bgc is not None:
                            sample["ocn_dic"] = og.bgc.dic
                            sample["ocn_alk"] = og.bgc.alk
                            sample["ocn_no3"] = og.bgc.no3
                            if og.bgc.o2 is not None:
                                sample["ocn_o2"] = og.bgc.o2
                if out_cfg.monthly_mean_include_subgrid_2d:
                    sample.update({k: val for k, (val, _) in diagnose_subgrid_2d_fields(model).items()})

                if m_cnt == 0:
                    m_sums = {k: _clone_owned(v, m_sums_dev) for k, v in sample.items()}
                else:
                    for k, v in sample.items():
                        v_acc = v.detach().to(m_sums_dev)
                        if k in m_sums:
                            if m_sums[k].device != m_sums_dev:
                                m_sums[k] = _clone_owned(m_sums[k], m_sums_dev)
                            m_sums[k] += v_acc
                        else:
                            m_sums[k] = _clone_owned(v_acc, m_sums_dev)
                m_cnt += 1
                if cmip7_acc is not None:
                    cmip7_acc.sample(model)

            if shadow_csv is not None and (
                step_in_yr % shadow_stride_steps == 0
                or step_in_yr == 1
                or step_in_yr == steps_per_year
            ):
                sm = read_distill_shadow_metrics(model.crm_distill, model.rad_distill)
                if sm:
                    last_shadow_metrics = sm
                    co2_sh = model.current_co2_ppmv()
                    sh_row = [
                        year,
                        diag.date_str,
                        int(model.step_count),
                        f"{diag.sim_time_days:.4f}",
                        f"{co2_sh:.2f}",
                        f"{sm.get('crm_teacher_frac', float('nan')):.4f}",
                        f"{sm.get('rad_teacher_frac', float('nan')):.4f}",
                    ]
                    for k_sh in (*CRM_SHADOW_KEYS, *RAD_SHADOW_KEYS):
                        v_sh = sm.get(k_sh, float("nan"))
                        sh_row.append(f"{v_sh:.5g}" if math.isfinite(v_sh) else "nan")
                    shadow_csv_buf.append(sh_row)
                    if len(shadow_csv_buf) >= 16 or step_in_yr == 1 or step_in_yr == steps_per_year:
                        _flush_shadow_csv()

            if step_in_yr % csv_stride_steps == 0 or step_in_yr == steps_per_year:
                synchronize_device(dev)
                wall_day = time.perf_counter() - t_day0
                t_day0 = time.perf_counter()
                inv_d = 1.0 / float(max(day_cnt, 1))
                day_num = step_in_yr / float(steps_per_day)
                ts_m = day_accum["ts"] * inv_d
                olr_m = day_accum["olr"] * inv_d
                asr_m = day_accum["asr"] * inv_d
                if out_cfg.daily_csv_enabled:
                    with open(csv_path, "a", newline="") as f_csv:
                        csv.writer(f_csv).writerow([
                            year, diag.date_str, f"{day_num:.2f}", f"{diag.sim_time_days:.2f}",
                            f"{ts_m:.3f}", f"{olr_m:.2f}", f"{asr_m:.2f}", f"{asr_m - olr_m:.2f}",
                            f"{day_accum['p'] * inv_d:.3f}", f"{day_accum['gpp'] * inv_d:.3f}",
                            f"{day_accum['lai'] * inv_d:.3f}", f"{day_accum['ice'] * inv_d:.3f}", f"{wall_day:.2f}",
                        ])
                if daily_2d_enabled and day_t2_2d_sum is not None and day_2d_cnt > 0:
                    inv_2d = 1.0 / float(day_2d_cnt)
                    t2_c_np = (day_t2_2d_sum * inv_2d - 273.15).detach().cpu().numpy()
                    pr_np = (day_pr_2d_sum * inv_2d).detach().cpu().numpy()
                    t2_q = np.clip(np.rint(np.nan_to_num(t2_c_np, nan=0.0) * 100.0), -32767, 32767).astype("<i2")
                    pr_q = np.clip(np.rint(np.nan_to_num(pr_np, nan=0.0) * 100.0), 0, 65535).astype("<u2")
                    with open(daily_2d_bin, "ab") as f_bin:
                        f_bin.write(np.array([float(diag.sim_time_days)], dtype="<f8").tobytes())
                        f_bin.write(t2_q.tobytes())
                        f_bin.write(pr_q.tobytes())
                    day_t2_2d_sum = None
                    day_pr_2d_sum = None
                    day_2d_cnt = 0
                day_int = int(round(day_num))
                now_day_t = time.perf_counter()
                is_summary_10d = (day_int % 10 == 0) or (step_in_yr == steps_per_year)
                emit_daily_line = (
                    is_summary_10d
                    or (day_int <= 3)
                    or (wall_day >= 10.0)
                    or ((now_day_t - last_log_wall_t) >= 15.0)
                )
                if emit_daily_line:
                    print(
                        f"[{diag.date_str} | Y{year:02d} D{day_num:5.1f}] Ts={ts_m:6.2f} K | NetTOA={asr_m - olr_m:+5.2f} | "
                        f"P={day_accum['p'] * inv_d:4.2f} mm/d | LAI={day_accum['lai'] * inv_d:4.2f} | "
                        f"Ice={day_accum['ice'] * inv_d:5.2f} Mkm2 | {wall_day:5.1f} s/d",
                        flush=True,
                    )
                    ml_daily = _format_ossp_ml_status(model, last_shadow_metrics, compact=False)
                    if ml_daily:
                        print(ml_daily, flush=True)
                    last_log_wall_t = now_day_t
                if is_summary_10d:
                    if last_shadow_metrics:
                        sm_p = last_shadow_metrics
                        co2_p = model.current_co2_ppmv()
                        print(
                            f"  [SHADOW ATMOS | CO2={co2_p:6.1f} ppmv] "
                            f"dTh={sm_p.get('atm_rmse_thm_k', float('nan')):.3f}K "
                            f"dQn={sm_p.get('atm_rmse_qn_gkg', float('nan')):.3f}g/kg "
                            f"dP={sm_p.get('atm_rmse_prec_mmd', float('nan')):.2f}mm/d(r={sm_p.get('atm_corr_prec', float('nan')):.2f}) | "
                            f"dOLR={sm_p.get('rad_rmse_olr_wm2', float('nan')):.2f}({sm_p.get('rad_bias_olr_wm2', float('nan')):+.2f}) "
                            f"dASR={sm_p.get('rad_rmse_asr_wm2', float('nan')):.2f} "
                            f"dQrad={sm_p.get('rad_rmse_qrad_kd', float('nan')):.2f}K/d | "
                            f"unc={sm_p.get('atm_unc_mean', float('nan')):.3f}",
                            flush=True,
                        )
                        print(
                            f"  [SHADOW LAND  | tiles={int(sm_p.get('sfc_n_land_tiles', 0))}] "
                            f"dTh0={sm_p.get('sfc_rmse_thm0_k', float('nan')):.3f}K "
                            f"dQv0={sm_p.get('sfc_rmse_qv0_gkg', float('nan')):.3f}g/kg "
                            f"dU0={sm_p.get('sfc_rmse_wind0_ms', float('nan')):.2f}m/s "
                            f"dP={sm_p.get('sfc_rmse_prec_mmd', float('nan')):.2f}mm/d(r_an={sm_p.get('sfc_corr_prec_anom', float('nan')):.2f}) | "
                            f"dSWdn={sm_p.get('sfc_rad_rmse_swdn_wm2', float('nan')):.1f} "
                            f"dPAR={sm_p.get('sfc_rad_rmse_par_wm2', float('nan')):.1f} "
                            f"dLWdn={sm_p.get('sfc_rad_rmse_lwd_wm2', float('nan')):.2f}({sm_p.get('sfc_rad_bias_lwd_wm2', float('nan')):+.2f}) W/m2",
                            flush=True,
                        )
                    # Live unbiased Teacher-cohort vs Student-cohort parity canary
                    # In shadow_pool mode, compare true teacher `sparse_crm_pool.crm` against student
                    # `model.atmos` on the active valid pool cell IDs so shadow writes never mask bias.
                    if model.crm_distill is not None:
                        with torch.no_grad():
                            _cd = model.crm_distill
                            _st = int(_cd.stride)
                            _cid = _cd.cohort_id
                            _step_w = max(_cd.steps_seen - _cd.warmup_steps, 0)
                            _rot_c = (_step_w // max(_cd.dwell_steps, 1)) % max(_st, 1)
                            _anc_c = getattr(_cd, "anchor_cohort", None)
                            if _anc_c is None:
                                _anc_c = (_step_w // max(_cd.dwell_steps * 8, 1)) % max(_st, 1)
                            else:
                                _anc_c = int(_anc_c) % max(_st, 1)
                            _m_tea = (_cid == _rot_c) | (_cid == _anc_c)
                            _m_stu = ~_m_tea
                            _dm_c = torch.clamp(model.atmos.rho_d * model.atmos.dz_c, min=0.0)
                            _p_c = (model.rad_cache["rain"] + model.rad_cache["snow"]) * 86400.0
                            _lwp_c = (_dm_c * torch.clamp(model.atmos.q_c, min=0.0)).sum(dim=0) * 1.0e3
                            _iwp_c = (_dm_c * torch.clamp(model.atmos.q_i, min=0.0)).sum(dim=0) * 1.0e3
                            _pool = getattr(model, "sparse_crm_pool", None)
                            _p_r = _lwp_r = _iwp_r = float("nan")
                            _has_par = False
                            _sids = _pool.get("slot_cell_ids") if isinstance(_pool, dict) else getattr(_pool, "slot_cell_ids", None)
                            _pc = _pool.get("crm") if isinstance(_pool, dict) else getattr(_pool, "crm", None)
                            if _sids is not None and _pc is not None:
                                _val = _sids >= 0
                                if bool(_val.any()):
                                    _ages = _pool.get("slot_age_cpu") if isinstance(_pool, dict) else getattr(_pool, "slot_age_cpu", None)
                                    if isinstance(_ages, (list, tuple)) and len(_ages) == int(_sids.numel()):
                                        _age_t = torch.tensor([int(a) for a in _ages], device=_sids.device, dtype=torch.int64)
                                    elif isinstance(_ages, torch.Tensor) and int(_ages.numel()) == int(_sids.numel()):
                                        _age_t = _ages.to(device=_sids.device, dtype=torch.int64)
                                    else:
                                        _age_t = torch.zeros_like(_sids)
                                    _is_strat = _pool.get("slot_is_strat_cpu") if isinstance(_pool, dict) else getattr(_pool, "slot_is_strat_cpu", None)
                                    if isinstance(_is_strat, (list, tuple)) and len(_is_strat) == int(_sids.numel()):
                                        _strat_t = torch.tensor([bool(x) for x in _is_strat], device=_sids.device, dtype=torch.bool)
                                    elif isinstance(_is_strat, torch.Tensor) and int(_is_strat.numel()) == int(_sids.numel()):
                                        _strat_t = _is_strat.to(device=_sids.device, dtype=torch.bool)
                                    else:
                                        _strat_t = torch.ones_like(_val)
                                    _val_strat = _val & _strat_t
                                    _ood_n = int((_val & ~_strat_t).sum().item())
                                    _val_m40 = _val_strat & (_age_t >= 40)
                                    _val_m4 = _val_strat & (_age_t >= 4)
                                    if int(_val_m40.sum().item()) >= 1:
                                        _sel = _val_m40
                                        _age_tag = f"strat age>=40 n={int(_val_m40.sum().item())}"
                                    elif int(_val_m4.sum().item()) >= 1:
                                        _sel = _val_m4
                                        _age_tag = f"strat age>=4 n={int(_val_m4.sum().item())}"
                                    elif int(_val_strat.sum().item()) >= 1:
                                        _sel = _val_strat
                                        _age_tag = f"strat n={int(_val_strat.sum().item())}"
                                    else:
                                        _sel = _val
                                        _age_tag = f"all n={int(_val.sum().item())}"
                                    if _ood_n > 0:
                                        _age_tag += f" ood_n={_ood_n}"
                                    _sel_idx = torch.nonzero(_sel, as_tuple=False).squeeze(-1)
                                    _t_ids = _sids[_sel].long()
                                    _pqc = _pc.q_c.index_select(1, _sel_idx).mean(dim=(-2, -1))
                                    _pqi = _pc.q_i.index_select(1, _sel_idx).mean(dim=(-2, -1))
                                    _pdm = _dm_c.index_select(1, _t_ids)
                                    _tea_lwp_v = (_pdm * torch.clamp(_pqc, min=0.0)).sum(dim=0) * 1.0e3
                                    _tea_iwp_v = (_pdm * torch.clamp(_pqi, min=0.0)).sum(dim=0) * 1.0e3
                                    _stu_lwp_v = _lwp_c.index_select(0, _t_ids)
                                    _stu_iwp_v = _iwp_c.index_select(0, _t_ids)
                                    _lwp_r = float(_tea_lwp_v.sum().item()) / max(float(_stu_lwp_v.sum().item()), 1.0e-4)
                                    _iwp_r = float(_tea_iwp_v.sum().item()) / max(float(_stu_iwp_v.sum().item()), 1.0e-4)
                                    _all_idx = torch.nonzero(_val, as_tuple=False).squeeze(-1)
                                    _at_ids = _sids[_val].long()
                                    _apqi = _pc.q_i.index_select(1, _all_idx).mean(dim=(-2, -1))
                                    _apdm = _dm_c.index_select(1, _at_ids)
                                    _all_iwp_r = float(((_apdm * torch.clamp(_apqi, min=0.0)).sum(dim=0) * 1.0e3).sum().item()) / max(float(_iwp_c.index_select(0, _at_ids).sum().item()), 1.0e-4)
                                    _b_strs = []
                                    for _bl, _bm in (
                                        ("<30", _stu_iwp_v < 30.0),
                                        ("30-300", (_stu_iwp_v >= 30.0) & (_stu_iwp_v < 300.0)),
                                        (">300", _stu_iwp_v >= 300.0),
                                    ):
                                        _nb = int(_bm.sum().item())
                                        if _nb > 0:
                                            _rb = float(_tea_iwp_v[_bm].sum().item()) / max(float(_stu_iwp_v[_bm].sum().item()), 1.0e-4)
                                            _b_strs.append(f"{_bl}:{_rb:.2f}x({_nb})")
                                    _lp_prec = model.rad_cache.get("_last_pool_prec_t") if isinstance(getattr(model, "rad_cache", None), dict) else None
                                    if _lp_prec is not None and len(_lp_prec) == 2 and int(_lp_prec[0].numel()) > 0:
                                        _tp_ids, _tp_val = _lp_prec
                                        _p_r = (float(_tp_val.mean().item()) * 86400.0) / max(float(_p_c.index_select(0, _tp_ids).mean().item()), 1.0e-4)
                                    elif bool(_m_tea.any()) and bool(_m_stu.any()):
                                        _p_r = float(_p_c[_m_tea].mean().item()) / max(float(_p_c[_m_stu].mean().item()), 1.0e-4)
                                    _par_detail = f" [{_age_tag}; allIWP={_all_iwp_r:.2f}x; " + " ".join(_b_strs) + "]"
                                    _has_par = True
                            elif bool(_m_tea.any()) and bool(_m_stu.any()):
                                _p_r = float(_p_c[_m_tea].mean().item()) / max(float(_p_c[_m_stu].mean().item()), 1.0e-4)
                                _lwp_r = float(_lwp_c[_m_tea].mean().item()) / max(float(_lwp_c[_m_stu].mean().item()), 1.0e-4)
                                _iwp_r = float(_iwp_c[_m_tea].mean().item()) / max(float(_iwp_c[_m_stu].mean().item()), 1.0e-4)
                                _par_detail = ""
                                _has_par = True
                            if _has_par:
                                _lt_str = ""
                                if model.last_lightning is not None:
                                    _fl_c = model.last_lightning.flash_tot_cell
                                    _lt_pair = getattr(model.lightning_distill, "_last_teacher_diag", None) if model.lightning_distill is not None else None
                                    if _lt_pair is not None and len(_lt_pair) == 2 and int(_lt_pair[0].numel()) > 0:
                                        _lt_ids, _lt_diag = _lt_pair
                                        _fl_r = float(_lt_diag.flash_tot_cell.mean().item()) / max(float(_fl_c.index_select(0, _lt_ids).mean().item()), 1.0e-20)
                                        _lt_str += f" Light={_fl_r:.2f}x"
                                    elif bool(_m_tea.any()) and bool(_m_stu.any()):
                                        _fl_r = float(_fl_c[_m_tea].mean().item()) / max(float(_fl_c[_m_stu].mean().item()), 1.0e-20)
                                        _lt_str += f" Light={_fl_r:.2f}x"
                                if getattr(model, "last_red_sprites", None) is not None and bool(_m_tea.any()) and bool(_m_stu.any()):
                                    _sp_c = model.last_red_sprites.sprite_rate_cell
                                    _sp_r = float(_sp_c[_m_tea].mean().item()) / max(float(_sp_c[_m_stu].mean().item()), 1.0e-25)
                                    _lt_str += f" Sprite={_sp_r:.2f}x"
                                print(
                                    f"  [OSSP PARITY  | cohort T/S] P={_p_r:.2f}x LWP={_lwp_r:.2f}x IWP={_iwp_r:.2f}x{_lt_str}{_par_detail}",
                                    flush=True,
                                )
                for k in day_accum:
                    day_accum[k] = 0.0
                day_cnt = 0

            if out_cfg.monthly_mean_enabled and m_idx + 1 < len(mean_bounds) and step_in_yr >= mean_bounds[m_idx + 1]:
                if m_cnt > 0 and (
                    out_cfg.monthly_mean_include_2d
                    or out_cfg.monthly_mean_include_3d
                    or out_cfg.monthly_mean_include_subgrid_2d
                ):
                    if out_cfg.monthly_mean_include_2d and mon_esm_cnt > 0:
                        _scale_esm = float(m_cnt) / float(mon_esm_cnt)
                        _nc_h = model.mesh.n_cells
                        def _esm_cm(t: torch.Tensor) -> torch.Tensor:
                            return (t.reshape(_nc_h, -1).mean(dim=-1) if t.shape[-1] != _nc_h else t) * _scale_esm
                        _esm_map = (
                            ("lc_fire_c", "fire_c_flux"),
                            ("lc_ba_s", "burned_area_rate"),
                            ("lc_bnf", "bnf_flux"),
                            ("lc_leach", "n_leach_flux"),
                            ("lc_denit", "n_denit_flux"),
                            ("lgt_tot", "flash_tot_rate"),
                            ("lgt_cg", "flash_cg_rate"),
                            ("lgt_lnox", "n_dep_lnox"),
                            ("oz_dep", "o3_drydep"),
                            ("tle_sprite", "sprite_rate"),
                            ("tle_elves", "elves_rate"),
                            ("meso_nlc", "nlc_frac"),
                        )
                        for _src_k, _dst_k in _esm_map:
                            if _src_k in mon_esm_sums:
                                m_sums[_dst_k] = _esm_cm(mon_esm_sums[_src_k]).detach().to(m_sums_dev)
                        if "iso_p" in mon_esm_sums:
                            # Already means; the writer divides every sum by m_cnt
                            for _dst_k, _v in {
                                **precip_weighted_isotope_means(mon_esm_sums, mon_esm_cnt),
                                **inland_isotope_means(mon_esm_sums, mon_esm_cnt),
                            }.items():
                                m_sums[_dst_k] = (_v * float(m_cnt)).detach().to(m_sums_dev)
                    append_zarr(
                        _align_ds_to_root_mesh(
                            _build_monthly_mean_xarray(
                                model,
                                m_sums,
                                m_cnt,
                                include_2d=out_cfg.monthly_mean_include_2d,
                                include_3d=out_cfg.monthly_mean_include_3d,
                                include_subgrid_2d=out_cfg.monthly_mean_include_subgrid_2d,
                            ),
                            zarr_atm_out_idx,
                            zarr_ocn_out_idx,
                        ),
                        monthly_zarr,
                    )
                # Log monthly coupled + 3D OGCM spin-up monitoring metrics
                inv_m = 1.0 / float(max(mon_cnt, 1))
                m_ts = mon_accum["ts"] * inv_m
                m_olr = mon_accum["olr"] * inv_m
                m_asr = mon_accum["asr"] * inv_m
                m_net_toa = m_asr - m_olr
                m_p = mon_accum["p"] * inv_m
                m_gpp = mon_accum["gpp"] * inv_m
                m_lai = mon_accum["lai"] * inv_m
                m_ice = mon_accum["ice"] * inv_m
                ocn_mesh_d = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
                ocn_sfc_d = model.ocn_sfc if model.ocn_sfc is not None else model.sfc
                ocn_m = diagnose_ocean_spinup_metrics(model.ogcm, ocn_sfc_d, ocn_mesh_d) if model.ogcm is not None else {}
                ohc_now = ocn_m.get("ohc_j", float("nan"))
                if prev_ohc_j is not None and prev_ohc_time_sec is not None and math.isfinite(ohc_now):
                    dt_mon = max(model.sim_time_sec - prev_ohc_time_sec, 1.0)
                    ohc_flux_wm2 = (ohc_now - prev_ohc_j) / (dt_mon * a_earth_m2)
                else:
                    ohc_flux_wm2 = float("nan")
                if math.isfinite(ohc_now):
                    prev_ohc_j = ohc_now
                    prev_ohc_time_sec = model.sim_time_sec
                mon_num = m_idx + 1
                # Monthly global cloud, EEO vegetation, land-carbon, and shadow-divergence summaries
                a_h64 = model.mesh.area_cell.detach().cpu().to(torch.float64)
                a_h_tot = max(float(a_h64.sum().item()), 1.0)
                is_lnd_64 = (model.mesh.surf_type.detach().cpu() == SURF_LAND).to(torch.float64)
                a_lnd_tot = max(float((a_h64 * is_lnd_64).sum().item()), 1.0)
                def _gmean(key: str) -> float:
                    if m_cnt <= 0 or key not in m_sums:
                        return float("nan")
                    return float(((m_sums[key].detach().cpu().double() / float(m_cnt)) * a_h64).sum().item() / a_h_tot)
                def _lmean(t_dev: torch.Tensor) -> float:
                    return float((t_dev.detach().cpu().double() * a_h64 * is_lnd_64).sum().item() / a_lnd_tot)
                clt_mon = _gmean("clt")
                lwp_mon = _gmean("lwp") * 1.0e3
                iwp_mon = _gmean("iwp") * 1.0e3
                prw_mon = _gmean("prw")
                bio_now = model.sfc.bio
                lai_lnd = _lmean(bio_now.lai)
                hc_lnd = _lmean(bio_now.h_canopy)
                fevg_lnd = _lmean(torch.clamp(bio_now.f_evg, 0.0, 1.0)) if bio_now.f_evg is not None else float("nan")
                fc4_lnd = _lmean(torch.clamp(bio_now.f_c4, 0.0, 1.0))
                # Global terrestrial GPP [PgC/yr] from land-only monthly mean gpp [umol CO2 m^-2 s^-1]
                gpp_pgc_yr = m_gpp * 12.011e-9 * a_lnd_tot * (C.DAYS_PER_YEAR * C.SECONDS_PER_DAY) * 1.0e-12
                lc_veg_pgc = float("nan")
                lc_soil_pgc = float("nan")
                if model.land_carbon is not None:
                    from aoba.land_carbon import diagnose_land_carbon_metrics

                    _lc_sp = diagnose_land_carbon_metrics(model.land_carbon, model.mesh.area_cell, model.mesh.surf_type)
                    lc_veg_pgc = float(_lc_sp.get("c_veg_pgc", float("nan")))
                    lc_soil_pgc = float(_lc_sp.get("c_soil_pgc", float("nan")))
                with open(spinup_csv, "a", newline="") as f_sp:
                    csv.writer(f_sp).writerow([
                        year, mon_num, diag.date_str, f"{diag.sim_time_days:.2f}",
                        f"{m_ts:.3f}", f"{m_olr:.2f}", f"{m_asr:.2f}", f"{m_net_toa:.3f}", f"{ohc_flux_wm2:.3f}",
                        f"{m_p:.3f}", f"{m_gpp:.3f}", f"{m_lai:.3f}", f"{m_ice:.3f}",
                        f"{ocn_m.get('seaice_nh_mkm2', float('nan')):.3f}",
                        f"{ocn_m.get('seaice_sh_mkm2', float('nan')):.3f}",
                        f"{ocn_m.get('sst_global_k', float('nan')):.4f}",
                        f"{ocn_m.get('sss_global_psu', float('nan')):.4f}",
                        f"{ocn_m.get('t_ocn_global_k', float('nan')):.5f}",
                        f"{ocn_m.get('t_ocn_0_300m_k', float('nan')):.5f}",
                        f"{ocn_m.get('t_ocn_300_1500m_k', float('nan')):.5f}",
                        f"{ocn_m.get('t_ocn_deep_k', float('nan')):.5f}",
                        f"{ocn_m.get('s_ocn_global_psu', float('nan')):.5f}",
                        f"{ocn_m.get('ohc_zj', float('nan')):.4f}",
                        f"{ocn_m.get('ocn_ke_jm2', float('nan')):.2f}",
                        f"{ocn_m.get('ocn_eta_rms_m', float('nan')):.4f}",
                        f"{ocn_m.get('ocn_hbl_mean_m', float('nan')):.2f}",
                        f"{ocn_m.get('ocn_hbl_max_m', float('nan')):.1f}",
                        f"{ocn_m.get('amoc_26n_sv', float('nan')):.2f}",
                        f"{ocn_m.get('amoc_max_sv', float('nan')):.2f}",
                        f"{ocn_m.get('acc_drake_sv', float('nan')):.2f}",
                        f"{model.current_co2_ppmv():.2f}",
                        f"{clt_mon:.2f}", f"{lwp_mon:.2f}", f"{iwp_mon:.2f}", f"{prw_mon:.2f}",
                        f"{gpp_pgc_yr:.2f}", f"{lai_lnd:.3f}", f"{hc_lnd:.2f}", f"{fevg_lnd:.3f}", f"{fc4_lnd:.3f}",
                        f"{ocn_m.get('seaice_ext_nh_mkm2', float('nan')):.3f}",
                        f"{ocn_m.get('seaice_ext_sh_mkm2', float('nan')):.3f}",
                        f"{ocn_m.get('seaice_vol_nh_km3', float('nan')):.3f}",
                        f"{ocn_m.get('seaice_vol_sh_km3', float('nan')):.3f}",
                        f"{ocn_m.get('amoc_26n_depth_m', float('nan')):.1f}",
                        f"{ocn_m.get('aabw_30s_sv', float('nan')):.2f}",
                        f"{ocn_m.get('oht_atl_26n_pw', float('nan')):.3f}",
                        f"{lc_veg_pgc:.1f}", f"{lc_soil_pgc:.1f}",
                        f"{last_shadow_metrics.get('atm_rmse_thm_k', float('nan')):.4f}",
                        f"{last_shadow_metrics.get('rad_rmse_olr_wm2', float('nan')):.3f}",
                        f"{last_shadow_metrics.get('sfc_rmse_thm0_k', float('nan')):.4f}",
                        f"{last_shadow_metrics.get('sfc_rad_rmse_lwd_wm2', float('nan')):.3f}",
                    ])
                if ocn_m:
                    print(
                        f"[OCEAN Y{year:03d} M{mon_num:02d} | {diag.date_str}] "
                        f"NetTOA={m_net_toa:+5.2f} dOHC={ohc_flux_wm2:+5.2f} W/m2 | "
                        f"Tocn(glob/up/mid/deep)={ocn_m['t_ocn_global_k']:.3f}/{ocn_m['t_ocn_0_300m_k']:.2f}/"
                        f"{ocn_m['t_ocn_300_1500m_k']:.2f}/{ocn_m['t_ocn_deep_k']:.3f} K | "
                        f"S={ocn_m['s_ocn_global_psu']:.4f} psu | "
                        f"AMOC(26N/max)={ocn_m['amoc_26n_sv']:.1f}/{ocn_m['amoc_max_sv']:.1f} Sv | "
                        f"ACC={ocn_m['acc_drake_sv']:.1f} Sv | KE={ocn_m['ocn_ke_jm2']:.0f} J/m2 | "
                        f"MLD={ocn_m['ocn_hbl_mean_m']:.0f}m(max {ocn_m['ocn_hbl_max_m']:.0f}m) | "
                        f"Ice(NH/SH)={ocn_m['seaice_nh_mkm2']:.1f}/{ocn_m['seaice_sh_mkm2']:.1f} Mkm2",
                        flush=True,
                    )
                if model.ogcm is not None and model.ogcm.bgc is not None:
                    from aoba.ocean_bgc import diagnose_ocean_bgc_metrics

                    bgc_m = diagnose_ocean_bgc_metrics(model.ogcm.bgc, model.ogcm, ocn_mesh_d)
                    if bgc_m:
                        print(
                            f"[FlexPFT Y{year:03d} M{mon_num:02d} | {diag.date_str}] "
                            f"NPP={bgc_m['ocean_npp_pgc_yr']:.1f} PgC/yr | "
                            f"EPC100={bgc_m['ocean_epc100_pgc_yr']:.1f} PgC/yr | "
                            f"fgCO2={bgc_m['ocean_fgco2_pgc_yr']:+.2f} PgC/yr | "
                            f"Chl={bgc_m['ocean_chl_sfc_mg_m3']:.3f} mg/m3 | "
                            f"pCO2={bgc_m['ocean_spco2_uatm']:.1f} uatm | pH={bgc_m['ocean_ph_sfc']:.3f}",
                            flush=True,
                        )
                esm_parts: list[str] = []
                inv_esm = 1.0 / float(max(mon_esm_cnt, 1))
                sec_yr = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
                a_host_64 = model.mesh.area_cell.detach().cpu().to(torch.float64)
                if model.river is not None:
                    q_riv_sv = float((model.river.mouth_flux_kgm2s.detach().cpu().double() * a_host_64).sum().item()) * 1.0e-9
                    esm_parts.append(f"River={q_riv_sv:.3f} Sv")
                if model.land_carbon is not None:
                    from aoba.land_carbon import diagnose_land_carbon_metrics

                    lc_m = diagnose_land_carbon_metrics(model.land_carbon, model.mesh.area_cell, model.mesh.surf_type)
                    # Prefer true monthly-integrated fluxes for intermittent discrete MAML fires & N fluxes
                    fire_pg_yr = lc_m["land_fire_pgc_yr"]
                    ba_mha_yr = lc_m["burned_area_mha_yr"]
                    bnf_tgn_yr = lc_m.get("bnf_tgn_yr", 0.0)
                    leach_tgn_yr = lc_m.get("n_leach_tgn_yr", 0.0)
                    if mon_esm_cnt > 0 and "lc_fire_c" in mon_esm_sums:
                        m_lc = mon_esm_sums["lc_fire_c"].shape[0]
                        nc_h = a_host_64.shape[0]
                        if m_lc != nc_h and (m_lc % nc_h == 0):
                            n_s = m_lc // nc_h
                            a_lc = (a_host_64 / float(n_s)).unsqueeze(1).expand(nc_h, n_s).reshape(m_lc)
                        else:
                            a_lc = a_host_64
                        fire_pg_yr = float((mon_esm_sums["lc_fire_c"].detach().cpu().double() * inv_esm * a_lc).sum().item() * sec_yr * 1.0e-12)
                        ba_mha_yr = float((mon_esm_sums["lc_ba_s"].detach().cpu().double() * inv_esm * a_lc).sum().item() * sec_yr * 1.0e-10)
                        if "lc_bnf" in mon_esm_sums:
                            bnf_tgn_yr = float((mon_esm_sums["lc_bnf"].detach().cpu().double() * inv_esm * a_lc).sum().item() * sec_yr * 1.0e-9)
                        if "lc_leach" in mon_esm_sums:
                            leach_tgn_yr = float((mon_esm_sums["lc_leach"].detach().cpu().double() * inv_esm * a_lc).sum().item() * sec_yr * 1.0e-9)
                    esm_parts.append(
                        f"LandC={lc_m['c_land_total_pgc']:.0f} PgC "
                        f"(Veg={lc_m['c_veg_pgc']:.0f}, Soil={lc_m['c_soil_pgc']:.0f}, "
                        f"Fire={fire_pg_yr:.2f} PgC/yr, BA={ba_mha_yr:.1f} Mha/yr)"
                    )
                    if "n_min_pgn" in lc_m:
                        esm_parts.append(
                            f"LandN(Nmin={lc_m['n_min_pgn']:.3f} PgN, BNF={bnf_tgn_yr:.1f} TgN/yr, "
                            f"Leach={leach_tgn_yr:.1f}, phiN={lc_m.get('phi_n_mean', 1.0):.2f}, "
                            f"froot={lc_m.get('f_root_mean', 0.35):.2f})"
                        )
                if model.last_lightning is not None:
                    if mon_esm_cnt > 0 and "lgt_tot" in mon_esm_sums:
                        ft_m = mon_esm_sums["lgt_tot"].detach().cpu().double() * inv_esm
                        fcg_m = mon_esm_sums["lgt_cg"].detach().cpu().double() * inv_esm
                        lnox_m = mon_esm_sums["lgt_lnox"].detach().cpu().double() * inv_esm
                        fl_tot_s = float((ft_m * a_host_64).sum().item())
                        fl_cg_s = float((fcg_m * a_host_64).sum().item())
                        cg_pct = 100.0 * fl_cg_s / max(fl_tot_s, 1.0e-12)
                        lnox_tg = float((lnox_m * a_host_64).sum().item() * sec_yr * 1.0e-9)
                        st_cpu = model.mesh.surf_type.detach().cpu()
                        m_l = st_cpu == SURF_LAND
                        m_o = st_cpu == SURF_OCEAN
                        l_den = float((ft_m[m_l] * a_host_64[m_l]).sum().item()) / max(float(a_host_64[m_l].sum().item()), 1.0)
                        o_den = float((ft_m[m_o] * a_host_64[m_o]).sum().item()) / max(float(a_host_64[m_o].sum().item()), 1.0)
                        lo_r = l_den / max(o_den, 1.0e-30)
                        esm_parts.append(
                            f"Light={fl_tot_s:.1f} fl/s (CG={cg_pct:.0f}%, L/O={lo_r:.1f}x, LNOx={lnox_tg:.2f} TgN/yr)"
                        )
                    else:
                        from aoba.lightning import diagnose_lightning_metrics

                        lm = diagnose_lightning_metrics(model.last_lightning, model.mesh.area_cell, model.mesh.surf_type)
                        lo_r = lm.get("land_ocean_flash_ratio", 0.0)
                        esm_parts.append(
                            f"Light={lm['flash_tot_per_s']:.1f} fl/s "
                            f"(CG={lm['cg_frac_pct']:.0f}%, L/O={lo_r:.1f}x, LNOx={lm['lnox_tgn_yr']:.2f} TgN/yr)"
                        )
                if model.ozone is not None:
                    from aoba.ozone_chemistry import diagnose_ozone_metrics

                    oz_m = diagnose_ozone_metrics(model.ozone, model.mesh.area_cell, model.mesh.lat_cell)
                    dep_tg = oz_m["o3_drydep_tg_yr"]
                    if mon_esm_cnt > 0 and "oz_dep" in mon_esm_sums:
                        dep_tg = float((mon_esm_sums["oz_dep"].detach().cpu().double() * inv_esm * a_host_64).sum().item() * sec_yr * 1.0e-9)
                    esm_parts.append(
                        f"O3={oz_m['o3_tco_du']:.0f} DU (tr={oz_m['o3_tco_trop_du']:.0f}/hi={oz_m['o3_tco_high_du']:.0f}, "
                        f"sfc={oz_m['o3_sfc_ppbv']:.1f} ppbv, dep={dep_tg:.0f} Tg/yr)"
                    )
                if model.trace_gas is not None:
                    tg = model.trace_gas
                    esm_parts.append(f"GHG(CH4={tg.ch4_ppmv:.3f}, N2O={tg.n2o_ppmv:.3f} ppmv)")
                if model.weathering is not None:
                    ws = model.weathering
                    esm_parts.append(f"Weath(CO2={ws.co2_ppmv:.1f} ppmv, W={ws.weath_co2_pgc_yr:.3f} PgC/yr)")
                if model.ogcm is not None and model.ogcm.seaice_evp is not None:
                    evp_s = model.ogcm.seaice_evp
                    v_ice_kkm3 = float((evp_s.v_cat.sum(dim=0).detach().cpu().double() * ocn_mesh_d.area_cell.detach().cpu().double()).sum().item()) * 1.0e-12
                    u_ice_max = float(evp_s.u_ice_e.abs().max().item())
                    esm_parts.append(f"EVP_Ice={v_ice_kkm3:.1f}e3 km3 (max|u|={u_ice_max:.2f} m/s)")
                if model.aerosols is not None:
                    a_w = a_host_64
                    a_tot_m2 = float(a_w.sum().item())
                    aod_nat = float(((model.aerosols.aod_ss + model.aerosols.aod_so4 + model.aerosols.aod_bc + model.aerosols.aod_oc).detach().cpu().double() * a_w).sum().item()) / a_tot_m2
                    ccn_mean = float((model.aerosols.ccn_aero_m3.detach().cpu().double() * a_w).sum().item()) * 1.0e-6 / a_tot_m2
                    if model.atmos.q_dust is not None:
                        from aoba.dust import DUST_K_EXT_SW1, DUST_K_EXT_SW1_COARSE, DUST_K_EXT_SW1_FINE
                        if model.atmos.q_dust_fine is not None and model.atmos.q_dust_coarse is not None:
                            dm_d = (model.atmos.rho_d * model.atmos.dz_c).detach().cpu().double()
                            col_f = (dm_d * torch.clamp(model.atmos.q_dust_fine, min=0.0).detach().cpu().double()).sum(dim=0)
                            col_c = (dm_d * torch.clamp(model.atmos.q_dust_coarse, min=0.0).detach().cpu().double()).sum(dim=0)
                            aod_dust = float(((DUST_K_EXT_SW1_FINE * col_f + DUST_K_EXT_SW1_COARSE * col_c) * a_w).sum().item()) / a_tot_m2
                        else:
                            col_dust = (model.atmos.rho_d * model.atmos.dz_c * torch.clamp(model.atmos.q_dust, min=0.0)).sum(dim=0).detach().cpu().double()
                            aod_dust = float((DUST_K_EXT_SW1 * col_dust * a_w).sum().item()) / a_tot_m2
                        esm_parts.append(f"Aero(AOD_nat={aod_nat:.4f}, AOD_dust={aod_dust:.4f}, CCN={ccn_mean:.1f} cm^-3)")
                    else:
                        esm_parts.append(f"Aero(AOD={aod_nat:.4f}, CCN={ccn_mean:.1f} cm^-3)")
                if getattr(model, "meso_nox", None) is not None or getattr(model, "last_red_sprites", None) is not None:
                    a_w_m = a_host_64
                    a_tot_m = float(a_w_m.sum().item())
                    m_bits = []
                    if getattr(model, "meso_nox", None) is not None:
                        mn = model.meso_nox
                        t_mp_min = float(mn.t_mesopause_k.detach().cpu().double().min().item())
                        nox_m = float((mn.nox_meso_ppbv.detach().cpu().double() * a_w_m).sum().item()) / a_tot_m
                        nlc_pct = float((mn.nlc_frac.detach().cpu().double() * a_w_m).sum().item()) / a_tot_m * 100.0
                        m_bits.append(f"Tmp_min={t_mp_min:.1f}K, NOx={nox_m:.1f}ppbv, NLC={nlc_pct:.2f}%")
                    if getattr(model, "last_red_sprites", None) is not None:
                        sp_o = model.last_red_sprites
                        sp_min = float((sp_o.sprite_rate_cell.detach().cpu().double() * a_w_m).sum().item()) * 60.0
                        el_min = float((sp_o.elves_rate_cell.detach().cpu().double() * a_w_m).sum().item()) * 60.0 if getattr(sp_o, "elves_rate_cell", None) is not None else 0.0
                        bj_min = float((sp_o.blue_jet_rate_cell.detach().cpu().double() * a_w_m).sum().item()) * 60.0 if getattr(sp_o, "blue_jet_rate_cell", None) is not None else 0.0
                        gj_hr = float((sp_o.gigantic_jet_rate_cell.detach().cpu().double() * a_w_m).sum().item()) * 3600.0 if getattr(sp_o, "gigantic_jet_rate_cell", None) is not None else 0.0
                        m_bits.append(f"TLE(Sp={sp_min:.2f}/m, Elv={el_min:.1f}/m, BJ={bj_min:.2f}/m, GJ={gj_hr:.2f}/h)")
                    esm_parts.append(f"Meso({', '.join(m_bits)})")
                if esm_parts:
                    print(f"[ESM Y{year:03d} M{mon_num:02d} | {diag.date_str}] " + " | ".join(esm_parts), flush=True)
                for k in mon_accum:
                    mon_accum[k] = 0.0
                mon_cnt = 0
                mon_esm_sums.clear()
                mon_esm_cnt = 0
                if cmip7_acc is not None and cmip7_acc.sample_count > 0:
                    append_zarr(
                        _align_ds_to_root_mesh(cmip7_acc.to_xarray(model), zarr_atm_out_idx, zarr_ocn_out_idx),
                        cmip7_zarr,
                    )
                    cmip7_acc.reset()
                if cmip7_daily_acc is not None and cmip7_daily_acc.has_records():
                    append_zarr(
                        _align_ds_to_root_mesh(cmip7_daily_acc.to_xarray(model), zarr_atm_out_idx, zarr_ocn_out_idx),
                        cmip7_daily_zarr,
                    )
                    cmip7_daily_acc.reset_records()
                if getattr(model, "crm_distill", None) is not None or getattr(model, "rad_distill", None) is not None:
                    from aoba.crm_self_distill import consume_distill_shadow_maps

                    consume_distill_shadow_maps(
                        getattr(model, "crm_distill", None),
                        getattr(model, "rad_distill", None),
                        reset=True,
                    )
                    if mon_num in (3, 6, 9, 12):
                        _save_ossp_weights_snapshot(
                            model,
                            monthly_zarr.parent / f"ossp_weights_M{mon_num:02d}.pt",
                            sim_year=year,
                            mon_num=mon_num,
                            sim_date=diag.date_str,
                            sim_days=diag.sim_time_days,
                        )
                m_sums.clear()
                m_cnt = 0
                m_idx += 1
                _flush_highfreq_buffers()
                _flush_shadow_csv()

            if out_cfg.snapshots_enabled and step_in_yr in snap_steps:
                if (
                    out_cfg.snapshots_include_2d
                    or out_cfg.snapshots_include_3d
                    or out_cfg.snapshots_include_subgrid_2d
                ):
                    append_zarr(
                        _align_ds_to_root_mesh(
                            export_aoba_snapshot_xarray(
                                model,
                                include_2d=out_cfg.snapshots_include_2d,
                                include_3d=out_cfg.snapshots_include_3d,
                                include_subgrid_2d=out_cfg.snapshots_include_subgrid_2d,
                            ),
                            zarr_atm_out_idx,
                            zarr_ocn_out_idx,
                        ),
                        snap_zarr,
                    )

            def _write_mid_restart() -> Path:
                _flush_highfreq_buffers()
                _flush_shadow_csv()
                _flush_live_preview_writer()
                mid_p = y_dir / "restart_mid.pt"
                _save_restart_atomic(
                    model,
                    mid_p,
                    extra={
                        "resume_step_in_yr": step_in_yr,
                        "resume_m_idx": m_idx,
                        "resume_m_cnt": m_cnt,
                        "resume_m_sums": {k: v.detach().cpu() for k, v in m_sums.items()},
                        "resume_mon_accum": dict(mon_accum),
                        "resume_mon_cnt": mon_cnt,
                        "resume_mon_esm_sums": {k: v.detach().cpu() for k, v in mon_esm_sums.items()},
                        "resume_mon_esm_cnt": mon_esm_cnt,
                        "prev_ohc_j": prev_ohc_j,
                        "prev_ohc_time_sec": prev_ohc_time_sec,
                        "resume_cmip7_state": cmip7_acc.state_dict_cpu() if cmip7_acc is not None else None,
                        "resume_cmip7_daily_state": cmip7_daily_acc.state_dict_cpu() if cmip7_daily_acc is not None else None,
                        "applied_config": applied_cfg_snapshot,
                    },
                )
                return mid_p

            cur_cal_month = model.calendar.date_at(model.sim_time_sec).month
            if getattr(out_cfg, "restart_monthly", True) and cur_cal_month != prev_cal_month and step_in_yr < steps_per_year:
                mid_p = _write_mid_restart()
                print(f"[Saved mid-year restart at {diag.date_str} (step {step_in_yr}/{steps_per_year})]", flush=True)
                stop_flag = out_root / "STOP_AFTER_MONTH"
                if stop_flag.exists():
                    stop_flag.unlink(missing_ok=True)
                    print(f"[Graceful STOP_AFTER_MONTH requested; exiting cleanly after saving {mid_p}]", flush=True)
                    return
            prev_cal_month = cur_cal_month

            if stop_requested_reason or (out_root / "STOP_NOW").exists():
                (out_root / "STOP_NOW").unlink(missing_ok=True)
                reason_lbl = stop_requested_reason[0] if stop_requested_reason else "STOP_NOW"
                mid_p = _write_mid_restart()
                print(
                    f"[Graceful immediate stop ({reason_lbl}); exiting cleanly after saving {mid_p} (step {step_in_yr}/{steps_per_year})]",
                    flush=True,
                )
                return

            if max_total_steps is not None and model.step_count >= max_total_steps:
                stop_by_end_date = True
                break

        _flush_highfreq_buffers()
        _flush_shadow_csv()
        _flush_live_preview_writer()
        if getattr(model, "socioecon", None) is not None and int(getattr(model.socioecon, "n_nations", 0)) > 0:
            import json as _hesm_json
            from aoba.llm_governance import make_governance_callback as _mk_gov_cb
            from aoba.socioecon import build_hesm_telemetry_dict, step_socioecon_annual as _step_se_ann

            _se_cur = model.socioecon
            _se_el = float(_se_cur.governance_meta.get("_year_elapsed_sec", 0.0))
            if not stop_by_end_date and _se_el >= 180.0 * C.SECONDS_PER_DAY:
                _se_cur.governance_meta["_year_elapsed_sec"] = 0.0
                _gov_cb = _se_cur.governance_meta.get("_cached_gov_cb")
                if _gov_cb is None:
                    _gov_cb = _mk_gov_cb(cfg, device=str(model.mesh.area_cell.device))
                    _se_cur.governance_meta["_cached_gov_cb"] = _gov_cb
                _step_se_ann(
                    _se_cur,
                    model.mesh,
                    cfg,
                    dt_yr=_se_el / (C.DAYS_PER_YEAR * C.SECONDS_PER_DAY),
                    f_lake_cell=(model.lakes.f_lake if model.lakes is not None else None),
                    governance_callback=_gov_cb,
                )
            _hesm_rec = build_hesm_telemetry_dict(_se_cur, model.mesh, year=int(year))
            _hesm_hist_p = out_root / "hesm_history.jsonl"
            with _hesm_hist_p.open("a", encoding="utf-8") as _hf:
                _hf.write(_hesm_json.dumps(_hesm_rec, ensure_ascii=False) + "\n")
            _omega_m = float(_se_cur.tfp_climate_mult.detach().cpu().mean().item())
            print(
                f"[HESM Y{year:04d}] pop={_hesm_rec['global_pop_billion']:.4f}B "
                f"gdp={_hesm_rec['global_gdp_tusd']:.3f}TUSD "
                f"co2_anthro={_hesm_rec['emis_co2_pgc_yr']:.4f}PgC/yr "
                f"omega={_omega_m:.4f} gov={_hesm_rec['backend_used']} "
                f"calls={_hesm_rec['inference_calls']} tools={_hesm_rec.get('total_tool_calls', 0)} "
                f"disc={_hesm_rec.get('nations_discovered_warming', 0)}/{_hesm_rec['n_nations']} "
                f"fb={_hesm_rec['fallback_count']} "
                f"cbam={_hesm_rec['cbam_active']}({ _hesm_rec['cbam_quorum_weight']:.2f}) "
                f"sai={_hesm_rec['sai_deployed_tg_so2_yr']:.2f}Tg",
                flush=True,
            )
        if year % max(int(out_cfg.restart_interval_years), 1) == 0 or year == years or stop_by_end_date:
            _save_restart_atomic(
                model,
                y_dir / "restart.pt",
                extra={
                    "prev_ohc_j": prev_ohc_j,
                    "prev_ohc_time_sec": prev_ohc_time_sec,
                    "applied_config": applied_cfg_snapshot,
                },
            )
            (y_dir / "_COMPLETE").touch()
            (y_dir / "restart_mid.pt").unlink(missing_ok=True)
        print(f"=== Completed Year {year:04d} / {years:04d} -> {y_dir} ===", flush=True)
        stop_flag = out_root / "STOP_AFTER_MONTH"
        if stop_flag.exists():
            stop_flag.unlink(missing_ok=True)
            print(f"[Graceful STOP_AFTER_MONTH requested; exiting cleanly after completing Year {year:04d}]", flush=True)
            return
        if stop_by_end_date:
            print(f"Reached target end_date ({out_cfg.end_date}) at {model.calendar.date_at(model.sim_time_sec).iso_date}.", flush=True)
            break


if __name__ == "__main__":
    main()
