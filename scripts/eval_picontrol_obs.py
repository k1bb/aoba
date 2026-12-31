#!/usr/bin/env python3
"""Comprehensive piControl observational benchmark & 9-panel diagnostic map suite.

Compares an AOBA run's `monthly.zarr` (12 months) against observational and
CMIP6 climatologies in `/S/data00/G5012/c0558/aoba_data` (or `--obs-dir`):
  - SST: ERSSTv5 (1854-1900 pre-industrial climatology)
  - Sea Ice: HadISST1 ICE (1870-1900 pre-industrial monthly NH/SH area & cycle)
  - Precipitation: GPCP v2.3 monthly climatology (Ann, JJA, DJF)
  - TOA Radiation & Clouds: CERES-EBAF Ed4.2.1 (ASR, OLR, NetTOA, CLT)
  - Vegetation:
      * FLUXCOM-X GPP (2001-2021 monthly climatology, gC m-2 d-1, Ann/JJA/DJF)
      * CMIP6 piControl LAI climatology (Ann/JJA/DJF)
      * Regional LAI (Ann/JJA/DJF), Canopy Height H, f_evg, f_C4, GPP, VegC
  - Ocean Dynamics: Equatorial Pacific 0-300 m T(z), Warm Pool, Nino3, |tau_x|,
    EP u250 Walker return flow, Southern Ocean 50-70S ASR/SST/HBL & 65-78S halocline.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import os
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.spatial import cKDTree
import zarr

if os.environ.get("BLOSC_NTHREADS") == "1":
    try:
        from numcodecs import blosc as _blosc

        _blosc.use_threads = False
        zarr.config.set({"threading.max_workers": 1, "async.concurrency": 1})
    except Exception:
        pass


def _to_deg(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.nanmax(np.abs(lat)) < 4.0:
        lat = np.rad2deg(lat)
        lon = np.rad2deg(lon)
    return lat.astype(np.float64), np.mod(lon.astype(np.float64), 360.0)


def _latlon_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _regrid_to_regular(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    data: np.ndarray,
    tgt_lat: np.ndarray,
    tgt_lon: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    if valid_mask is not None:
        src_lat = lat_deg[valid_mask]
        src_lon = lon_deg[valid_mask]
        src_val = data[..., valid_mask]
    else:
        src_lat, src_lon, src_val = lat_deg, lon_deg, data
    tree = cKDTree(_latlon_to_xyz(src_lat, src_lon))
    lon2d, lat2d = np.meshgrid(np.mod(tgt_lon, 360.0), tgt_lat)
    _, idx = tree.query(_latlon_to_xyz(lat2d.ravel(), lon2d.ravel()), k=1)
    return src_val[..., idx].reshape(data.shape[:-1] + lat2d.shape)


def _area_weighted_stats(mod: np.ndarray, obs: np.ndarray, lat_deg: np.ndarray) -> tuple[float, float, float, float]:
    w2d = np.broadcast_to(np.cos(np.deg2rad(lat_deg))[:, None], obs.shape)
    m = np.isfinite(mod) & np.isfinite(obs) & (w2d > 0)
    if not np.any(m):
        return float("nan"), float("nan"), float("nan"), float("nan")
    w = w2d[m]
    wsum = w.sum()
    mm = float((mod[m] * w).sum() / wsum)
    om = float((obs[m] * w).sum() / wsum)
    diff = mod[m] - obs[m]
    bias = float((diff * w).sum() / wsum)
    rmse = float(np.sqrt(((diff ** 2) * w).sum() / wsum))
    return mm, om, bias, rmse


def load_ersst_pi(obs_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = nc.Dataset(os.path.join(obs_dir, "ersst/sst.mnmean.nc"))
    lat = np.asarray(ds["lat"][:], dtype=np.float64)
    lon = np.asarray(ds["lon"][:], dtype=np.float64)
    n_pi = min(47 * 12, ds["sst"].shape[0] - (ds["sst"].shape[0] % 12))
    sst_raw = np.ma.filled(ds["sst"][:n_pi], np.nan).astype(np.float64)
    ds.close()
    clim = np.nanmean(sst_raw.reshape(-1, 12, len(lat), len(lon)), axis=0)
    return lat, lon, clim


def load_gpcp(obs_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = nc.Dataset(os.path.join(obs_dir, "gpcp/precip.mon.mean.nc"))
    lat = np.asarray(ds["lat"][:], dtype=np.float64)
    lon = np.asarray(ds["lon"][:], dtype=np.float64)
    n_full = (ds["precip"].shape[0] // 12) * 12
    pr_raw = np.ma.filled(ds["precip"][:n_full], np.nan).astype(np.float64)
    pr_raw = np.where(pr_raw < 0, np.nan, pr_raw)
    ds.close()
    clim = np.nanmean(pr_raw.reshape(-1, 12, len(lat), len(lon)), axis=0)
    return lat, lon, clim


def load_ceres(obs_dir: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    ds = nc.Dataset(os.path.join(obs_dir, "ceres_ebaf/CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202609.nc"))
    lat = np.asarray(ds["lat"][:], dtype=np.float64)
    lon = np.asarray(ds["lon"][:], dtype=np.float64)
    n_tot = ds["toa_lw_all_mon"].shape[0]
    n_full = ((n_tot - 10) // 12) * 12
    sl = slice(10, 10 + n_full)
    sol = np.ma.filled(ds["solar_mon"][sl], np.nan).astype(np.float64)
    sw = np.ma.filled(ds["toa_sw_all_mon"][sl], np.nan).astype(np.float64)
    lw = np.ma.filled(ds["toa_lw_all_mon"][sl], np.nan).astype(np.float64)
    clt = np.ma.filled(ds["cldarea_total_daynight_mon"][sl], np.nan).astype(np.float64)
    ds.close()
    asr = sol - sw
    out = {
        "asr": np.nanmean(asr.reshape(-1, 12, len(lat), len(lon)), axis=0),
        "olr": np.nanmean(lw.reshape(-1, 12, len(lat), len(lon)), axis=0),
        "clt": np.nanmean(clt.reshape(-1, 12, len(lat), len(lon)), axis=0),
    }
    return lat, lon, out


def load_hadisst_ice_pi(obs_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = os.path.join(obs_dir, "hadisst1/HadISST1_ICE_1870-1900.txt.gz")
    lat = np.linspace(89.5, -89.5, 180)
    lon = np.linspace(-179.5, 179.5, 360)
    lon360 = np.mod(lon, 360.0)
    sums = np.zeros((12, 180, 360), dtype=np.float64)
    cnts = np.zeros((12, 180, 360), dtype=np.float64)
    with gzip.open(path, "rt") as f:
        while True:
            hdr = f.readline()
            if not hdr:
                break
            parts = hdr.split()
            if len(parts) < 3:
                break
            mon = int(parts[1]) - 1
            grid = np.empty((180, 360), dtype=np.float64)
            for r in range(180):
                line = f.readline()
                grid[r] = [int(line[6 * c : 6 * (c + 1)]) for c in range(360)]
            valid = (grid >= 0) & (grid <= 100)
            sums[mon, valid] += grid[valid] / 100.0
            cnts[mon, valid] += 1.0
    clim = np.where(cnts > 0, sums / np.maximum(cnts, 1.0), np.nan)
    order = np.argsort(lon360)
    lon360 = lon360[order]
    clim = clim[:, :, order]
    R_km = 6371.0
    cell_area_km2 = (R_km ** 2) * np.deg2rad(1.0) * np.deg2rad(1.0) * np.cos(np.deg2rad(lat))[:, None]
    nh_area = np.nansum(clim[:, lat > 0, :] * cell_area_km2[lat > 0, :], axis=(1, 2)) / 1e6
    sh_area = np.nansum(clim[:, lat < 0, :] * cell_area_km2[lat < 0, :], axis=(1, 2)) / 1e6
    return lat, lon360, clim, nh_area, sh_area


def load_fluxcom_gpp(obs_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load FLUXCOM-X GPP monthly climatology coarsened to 1 deg [12, 180, 360] in gC m-2 d-1."""
    files = sorted(glob.glob(os.path.join(obs_dir, "fluxcom_x/GPP_*_050_monthly.nc")))
    if not files:
        return None
    # Use up to 10 evenly spaced years for speed (~2s)
    step = max(1, len(files) // 10)
    sel = files[::step]
    acc = None
    cnt = None
    lat = lon = None
    for fp in sel:
        ds = nc.Dataset(fp)
        if lat is None:
            lat = np.asarray(ds["lat"][:], dtype=np.float64)
            lon = np.mod(np.asarray(ds["lon"][:], dtype=np.float64), 360.0)
        gpp = np.ma.filled(ds["GPP"][:], np.nan).astype(np.float64)
        ds.close()
        valid = np.isfinite(gpp) & (gpp >= 0.0)
        if acc is None:
            acc = np.where(valid, gpp, 0.0)
            cnt = valid.astype(np.float64)
        else:
            acc += np.where(valid, gpp, 0.0)
            cnt += valid.astype(np.float64)
    clim = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
    # Sort lon 0..360 and downsample 2x2 -> 1 deg (180x360) for fast regridding
    order = np.argsort(lon)
    lon = lon[order]
    clim = clim[:, :, order]
    lat_1d = 0.5 * (lat[0::2] + lat[1::2])
    lon_1d = 0.5 * (lon[0::2] + lon[1::2])
    clim_1d = np.nanmean(clim.reshape(12, 180, 2, 360, 2), axis=(2, 4))
    return lat_1d, lon_1d, clim_1d


def load_cmip6_veg(obs_dir: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]] | None:
    p = os.path.join(obs_dir, "cmip6_picontrol_clim.zarr")
    if not os.path.exists(p):
        return None
    gz = zarr.open_group(p, mode="r")
    lat = np.asarray(gz["lat"][:], dtype=np.float64)
    lon = np.mod(np.asarray(gz["lon"][:], dtype=np.float64), 360.0)
    out = {}
    for k in [
        "lai_ann_mean", "lai_jja_mean", "lai_djf_mean", "gpp_ann_mean",
        "tas_ann_mean", "tas_jja_mean", "tas_djf_mean",
    ]:
        if k in gz:
            arr = np.asarray(gz[k][:], dtype=np.float64)
            if k.startswith("tas_"):
                arr = np.where(np.isfinite(arr) & (arr > 150.0), arr - 273.15, np.nan)
            else:
                arr = np.where(arr > 0.01, arr, np.nan)
            out[k] = arr
    return lat, lon, out


def _build_regridder(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    valid_mask: np.ndarray | None = None,
):
    if valid_mask is not None:
        src_lat = lat_deg[valid_mask]
        src_lon = lon_deg[valid_mask]
    else:
        src_lat, src_lon = lat_deg, lon_deg
    tree = cKDTree(_latlon_to_xyz(src_lat, src_lon))
    idx_cache: dict[tuple[tuple[int, ...], tuple[int, ...], bytes, bytes], tuple[np.ndarray, tuple[int, int]]] = {}

    def _apply(data: np.ndarray, tgt_lat: np.ndarray, tgt_lon: np.ndarray) -> np.ndarray:
        key = (tgt_lat.shape, tgt_lon.shape, tgt_lat.tobytes(), tgt_lon.tobytes())
        if key not in idx_cache:
            lon2d, lat2d = np.meshgrid(np.mod(tgt_lon, 360.0), tgt_lat)
            _, idx = tree.query(_latlon_to_xyz(lat2d.ravel(), lon2d.ravel()), k=1)
            idx_cache[key] = (idx, lat2d.shape)
        idx, out_shape = idx_cache[key]
        src_val = data[..., valid_mask] if valid_mask is not None else data
        return src_val[..., idx].reshape(data.shape[:-1] + out_shape)

    return _apply


def _load_obs_bundle(
    obs_dir: str,
    obs_cache: str | None = None,
    obs_from_npz: str | None = None,
) -> dict:
    """Load static observational climatologies, optionally from a fast NPZ cache."""
    if obs_from_npz:
        d = dict(np.load(obs_from_npz, allow_pickle=False))
        return {
            "lat_ersst": d["lat_ersst"],
            "lon_ersst": d["lon_ersst"],
            "sst_obs_ann": d["sst_obs_ann"],
            "lat_gpcp": d["lat_gpcp"],
            "lon_gpcp": d["lon_gpcp"],
            "pr_obs_ann": d["pr_obs_ann"],
            "pr_obs": None,
            "lat_cer": d["lat_cer"],
            "lon_cer": d["lon_cer"],
            "asr_obs_ann": d["asr_obs_ann"],
            "olr_obs_ann": d["olr_obs_ann"],
            "clt_obs_ann": d["clt_obs_ann"],
            "cer_obs": None,
            "nh_ice_obs": d["nh_ice_obs"],
            "sh_ice_obs": d["sh_ice_obs"],
            "lat_flx": d["lat_flx"] if "lat_flx" in d else None,
            "lon_flx": d["lon_flx"] if "lon_flx" in d else None,
            "gpp_obs_ann": d["gpp_obs_ann"] if "gpp_obs_ann" in d else None,
            "gpp_obs": None,
            "lat_cm": d["lat_cm"] if "lat_cm" in d else None,
            "lon_cm": d["lon_cm"] if "lon_cm" in d else None,
            "cm_d": {
                k_dst: d[k_src]
                for k_dst, k_src in [("tas_ann_mean", "tas_obs_cmip"), ("lai_ann_mean", "lai_obs_cmip")]
                if k_src in d
            },
        }

    cache_path = obs_cache or os.path.join(obs_dir, "obs_clim_cache.npz")
    if cache_path and os.path.exists(cache_path):
        d = dict(np.load(cache_path, allow_pickle=False))
        cm_d = {}
        for k in [
            "lai_ann_mean", "lai_jja_mean", "lai_djf_mean", "gpp_ann_mean",
            "tas_ann_mean", "tas_jja_mean", "tas_djf_mean",
        ]:
            ck = f"cm_{k}"
            if ck in d:
                cm_d[k] = d[ck]
        return {
            "lat_ersst": d["lat_ersst"],
            "lon_ersst": d["lon_ersst"],
            "sst_obs_ann": np.nanmean(d["sst_obs"], axis=0) if "sst_obs" in d else d["sst_obs_ann"],
            "lat_gpcp": d["lat_gpcp"],
            "lon_gpcp": d["lon_gpcp"],
            "pr_obs": d["pr_obs"],
            "pr_obs_ann": np.nanmean(d["pr_obs"], axis=0),
            "lat_cer": d["lat_cer"],
            "lon_cer": d["lon_cer"],
            "cer_obs": {"asr": d["cer_asr"], "olr": d["cer_olr"], "clt": d["cer_clt"]},
            "asr_obs_ann": np.nanmean(d["cer_asr"], axis=0),
            "olr_obs_ann": np.nanmean(d["cer_olr"], axis=0),
            "clt_obs_ann": np.nanmean(d["cer_clt"], axis=0),
            "nh_ice_obs": d["nh_ice_obs"],
            "sh_ice_obs": d["sh_ice_obs"],
            "lat_flx": d["lat_flx"] if "lat_flx" in d else None,
            "lon_flx": d["lon_flx"] if "lon_flx" in d else None,
            "gpp_obs": d["gpp_obs"] if "gpp_obs" in d else None,
            "gpp_obs_ann": np.nanmean(d["gpp_obs"], axis=0) if "gpp_obs" in d else None,
            "lat_cm": d["lat_cm"] if "lat_cm" in d else None,
            "lon_cm": d["lon_cm"] if "lon_cm" in d else None,
            "cm_d": cm_d,
        }

    lat_ersst, lon_ersst, sst_obs = load_ersst_pi(obs_dir)
    lat_gpcp, lon_gpcp, pr_obs = load_gpcp(obs_dir)
    lat_cer, lon_cer, cer_obs = load_ceres(obs_dir)
    _lat_ice, _lon_ice, _ice_obs, nh_ice_obs, sh_ice_obs = load_hadisst_ice_pi(obs_dir)
    flux_res = load_fluxcom_gpp(obs_dir)
    cmip_res = load_cmip6_veg(obs_dir)

    if cache_path:
        try:
            cache_dict = {
                "lat_ersst": lat_ersst,
                "lon_ersst": lon_ersst,
                "sst_obs": sst_obs.astype(np.float32),
                "lat_gpcp": lat_gpcp,
                "lon_gpcp": lon_gpcp,
                "pr_obs": pr_obs.astype(np.float32),
                "lat_cer": lat_cer,
                "lon_cer": lon_cer,
                "cer_asr": cer_obs["asr"].astype(np.float32),
                "cer_olr": cer_obs["olr"].astype(np.float32),
                "cer_clt": cer_obs["clt"].astype(np.float32),
                "nh_ice_obs": nh_ice_obs,
                "sh_ice_obs": sh_ice_obs,
            }
            if flux_res is not None:
                cache_dict["lat_flx"] = flux_res[0]
                cache_dict["lon_flx"] = flux_res[1]
                cache_dict["gpp_obs"] = flux_res[2].astype(np.float32)
            if cmip_res is not None:
                cache_dict["lat_cm"] = cmip_res[0]
                cache_dict["lon_cm"] = cmip_res[1]
                for k, v in cmip_res[2].items():
                    cache_dict[f"cm_{k}"] = v.astype(np.float32)
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, **cache_dict)
            print(f"[Saved obs cache -> {cache_path}]")
        except OSError as exc:
            print(f"[warn] could not write obs cache {cache_path}: {exc}")

    return {
        "lat_ersst": lat_ersst,
        "lon_ersst": lon_ersst,
        "sst_obs_ann": np.nanmean(sst_obs, axis=0),
        "lat_gpcp": lat_gpcp,
        "lon_gpcp": lon_gpcp,
        "pr_obs": pr_obs,
        "pr_obs_ann": np.nanmean(pr_obs, axis=0),
        "lat_cer": lat_cer,
        "lon_cer": lon_cer,
        "cer_obs": cer_obs,
        "asr_obs_ann": np.nanmean(cer_obs["asr"], axis=0),
        "olr_obs_ann": np.nanmean(cer_obs["olr"], axis=0),
        "clt_obs_ann": np.nanmean(cer_obs["clt"], axis=0),
        "nh_ice_obs": nh_ice_obs,
        "sh_ice_obs": sh_ice_obs,
        "lat_flx": flux_res[0] if flux_res is not None else None,
        "lon_flx": flux_res[1] if flux_res is not None else None,
        "gpp_obs": flux_res[2] if flux_res is not None else None,
        "gpp_obs_ann": np.nanmean(flux_res[2], axis=0) if flux_res is not None else None,
        "lat_cm": cmip_res[0] if cmip_res is not None else None,
        "lon_cm": cmip_res[1] if cmip_res is not None else None,
        "cm_d": cmip_res[2] if cmip_res is not None else {},
    }


def evaluate_run(
    run_dir: str,
    year: int,
    obs_dir: str,
    out_png: str | None = None,
    out_npz: str | None = None,
    label: str = "AOBA",
    obs_cache: str | None = None,
    obs_from_npz: str | None = None,
) -> None:
    mpath = os.path.join(run_dir, f"year_{year:04d}", "monthly.zarr")
    g = zarr.open_group(mpath, mode="r")

    lat_a, lon_a = _to_deg(np.asarray(g["lat_cell"][:]), np.asarray(g["lon_cell"][:]))
    has_ogcm = ("lat_cell_ocn" in g) and ("ocn_temp" in g)
    R = 6.371e6
    area_a = np.full(len(lat_a), 4.0 * np.pi * R * R / len(lat_a))
    if has_ogcm:
        lat_o, lon_o = _to_deg(np.asarray(g["lat_cell_ocn"][:]), np.asarray(g["lon_cell_ocn"][:]))
        zo = np.abs(np.asarray(g["nz_ocn"][:]))
    else:
        lat_o, lon_o = lat_a, lon_a
        zo = np.array([1.0], dtype=np.float64)
    area_o = np.full(len(lat_o), 4.0 * np.pi * R * R / len(lat_o))

    # Read only surface level temp[:, 0, :] to avoid loading all 64 vertical levels
    t_sfc_raw = np.asarray(g["temp"][:, 0, :])
    n_mon = int(t_sfc_raw.shape[0])
    if n_mon > 12:
        if "time" in g:
            t_arr = np.round(np.asarray(g["time"][:], dtype=np.float64), 1)
            last_for_t: dict[float, int] = {}
            for idx_t, t_val in enumerate(t_arr):
                last_for_t[float(t_val)] = idx_t
            keep_idx = np.array(sorted(last_for_t.values()), dtype=np.int64)[-12:]
        else:
            keep_idx = np.arange(n_mon - 12, n_mon, dtype=np.int64)
    else:
        keep_idx = np.arange(n_mon, dtype=np.int64)
    t_sfc = t_sfc_raw[keep_idx]
    use_time_order = False
    if "time" in g and len(keep_idx) == 12:
        t_keep = np.asarray(g["time"][:], dtype=np.float64)[keep_idx]
        if np.all(np.diff(t_keep) > 0.0) and 20.0 <= (float(t_keep[0]) % 365.0) <= 35.0:
            use_time_order = True
    if use_time_order:
        cal_idx = keep_idx
        cal_local = np.arange(len(keep_idx), dtype=np.int64)
    else:
        nh_mid = (lat_a >= 30) & (lat_a <= 60)
        peak_idx = int(np.argmax(np.nanmean(t_sfc[:, nh_mid], axis=1)))
        shift = (6 - peak_idx) % 12
        cal_local = np.argsort((np.arange(t_sfc.shape[0]) + shift) % 12)
        cal_idx = keep_idx[cal_local]

    wp_t_by_k: dict[int, float] | None = None
    wp_z_targets = [1, 50, 100, 150, 200, 300]
    wp_k_targets: list[int] = []
    if has_ogcm:
        hbl_m = np.asarray(g["ocn_h_bl"][:])[cal_idx]
        hbl_max = np.nanmax(hbl_m, axis=0)
        wp_geo = (lat_o >= -5) & (lat_o <= 5) & (lon_o >= 120) & (lon_o <= 165) & (hbl_max > 0.1)
        if len(zo) > 1:
            wp_k_targets = [int(np.argmin(np.abs(zo - z_t))) for z_t in wp_z_targets]
            k_uniq = sorted(set(wp_k_targets))
            wp_acc = {k_i: [] for k_i in k_uniq}
        else:
            k_uniq = []
            wp_acc = {}
        sst_list = []
        ocn_temp_arr = g["ocn_temp"]
        for m_idx in cal_idx:
            slab = np.asarray(ocn_temp_arr[int(m_idx), :, :])
            sst_list.append(slab[0].copy())
            if k_uniq:
                wp_m = wp_geo & np.isfinite(slab[0])
                for k_i in k_uniq:
                    wp_acc[k_i].append(float(np.nanmean(slab[k_i, wp_m])))
            del slab
        sst_m = np.stack(sst_list, axis=0)
        is_kelvin = float(np.nanmean(sst_m)) > 150.0
        if is_kelvin:
            sst_m = sst_m - 273.15
        wet_o = np.isfinite(sst_m[0]) & (hbl_max > 0.1)
        if k_uniq:
            wp_t_by_k = {
                k_i: (float(np.nanmean(vals)) - (273.15 if is_kelvin else 0.0))
                for k_i, vals in wp_acc.items()
            }
    else:
        if "t_ocean_ml" in g:
            sst_m = np.asarray(g["t_ocean_ml"][:])[cal_idx]
        else:
            sst_m = t_sfc[cal_local]
        if np.nanmean(sst_m) > 150.0:
            sst_m = sst_m - 273.15
        hbl_m = np.zeros_like(sst_m)
        wet_o = (np.asarray(g["surf_type"][:]) == 0) if "surf_type" in g else np.isfinite(sst_m[0])

    pr_m = np.asarray(g["precip_mm_day"][:])[cal_idx]
    asr_m = np.asarray(g["asr"][:])[cal_idx]
    olr_m = np.asarray(g["olr"][:])[cal_idx]
    clt_m = np.asarray(g["clt"][:])[cal_idx]
    lwp_m = np.asarray(g["lwp"][:])[cal_idx] * 1000.0
    iwp_m = np.asarray(g["iwp"][:])[cal_idx] * 1000.0
    prw_m = np.asarray(g["prw"][:])[cal_idx]
    cpath = os.path.join(run_dir, f"year_{year:04d}", "cmip7_monthly.zarr")
    sic_m = None
    if os.path.isdir(cpath):
        gc = zarr.open_group(cpath, mode="r")
        if "siconc" in gc:
            sic_raw = np.asarray(gc["siconc"][:])
            if int(sic_raw.shape[0]) > 12:
                if "time" in gc:
                    tc_arr = np.round(np.asarray(gc["time"][:], dtype=np.float64), 1)
                    last_c: dict[float, int] = {}
                    for idx_c, tv_c in enumerate(tc_arr):
                        last_c[float(tv_c)] = idx_c
                    keep_c = np.array(sorted(last_c.values()), dtype=np.int64)[-12:]
                else:
                    keep_c = np.arange(int(sic_raw.shape[0]) - 12, int(sic_raw.shape[0]), dtype=np.int64)
            else:
                keep_c = np.arange(int(sic_raw.shape[0]), dtype=np.int64)
            if len(keep_c) == len(cal_local):
                sic_m = sic_raw[keep_c][cal_local]
    if sic_m is None:
        sic_m = np.asarray(g["siconc"][:])[cal_idx]
    if np.nanmax(sic_m) > 2.0:
        sic_m = sic_m * 0.01
    taux_m = np.asarray(g["tau_x_sfc"][:])[cal_idx] if "tau_x_sfc" in g else np.full_like(asr_m, np.nan)

    # Vegetation, lightning & carbon/aerosol arrays (Jan..Dec aligned)
    tas_m = t_sfc[cal_local] - 273.15
    lai_m = np.asarray(g["lai"][:])[cal_idx] if "lai" in g else None
    gpp_m = np.asarray(g["gpp"][:])[cal_idx] * 1.03775 if "gpp" in g else None  # umol m-2 s-1 -> gC m-2 d-1
    npp_m = np.asarray(g["npp_land"][:])[cal_idx] * 86400.0 * 1000.0 if "npp_land" in g else None
    hcan_m = np.asarray(g["h_canopy"][:])[cal_idx] if "h_canopy" in g else None
    fevg_m = np.asarray(g["f_evg"][:])[cal_idx] if "f_evg" in g else None
    fc4_m = np.asarray(g["f_c4"][:])[cal_idx] if "f_c4" in g else None
    cveg_m = np.asarray(g["c_veg"][:])[cal_idx] if "c_veg" in g else None
    csoil_m = np.asarray(g["c_soil"][:])[cal_idx] if "c_soil" in g else None
    fire_m = np.asarray(g["fire_c_flux"][:])[cal_idx] if "fire_c_flux" in g else None
    dust_m = np.asarray(g["dust_col_kgm2"][:])[cal_idx] * 1000.0 if "dust_col_kgm2" in g else None
    fl_raw_m = np.asarray(g["flash_tot_rate"][:])[cal_idx] if "flash_tot_rate" in g else None
    fl_m = fl_raw_m * 3.1536e13 if fl_raw_m is not None else None  # flashes m-2 s-1 -> km-2 yr-1
    land_a = (np.nanmax(lai_m, axis=0) > 1e-4) if lai_m is not None else np.zeros(len(lat_a), dtype=bool)

    # Load observations (with optional NPZ cache or reuse from an existing 16-panel NPZ)
    obs = _load_obs_bundle(obs_dir, obs_cache=obs_cache, obs_from_npz=obs_from_npz)
    lat_ersst, lon_ersst, sst_obs_ann = obs["lat_ersst"], obs["lon_ersst"], obs["sst_obs_ann"]
    lat_gpcp, lon_gpcp, pr_obs, pr_obs_ann = obs["lat_gpcp"], obs["lon_gpcp"], obs["pr_obs"], obs["pr_obs_ann"]
    lat_cer, lon_cer, cer_obs = obs["lat_cer"], obs["lon_cer"], obs["cer_obs"]
    asr_obs_ann, olr_obs_ann, clt_obs_ann = obs["asr_obs_ann"], obs["olr_obs_ann"], obs["clt_obs_ann"]
    nh_ice_obs, sh_ice_obs = obs["nh_ice_obs"], obs["sh_ice_obs"]
    lat_flx, lon_flx, gpp_obs, gpp_obs_ann = obs["lat_flx"], obs["lon_flx"], obs["gpp_obs"], obs["gpp_obs_ann"]
    lat_cm, lon_cm, cm_d = obs["lat_cm"], obs["lon_cm"], obs["cm_d"]

    # Build one cached cKDTree per source grid
    regrid_a = _build_regridder(lat_a, lon_a)
    regrid_o = _build_regridder(lat_o, lon_o, valid_mask=wet_o)

    # Regrid model annual & seasonal means to obs grids
    sst_mod_ann = regrid_o(np.nanmean(sst_m, axis=0), lat_ersst, lon_ersst)
    sst_mod_ann = np.where(np.isfinite(sst_obs_ann), sst_mod_ann, np.nan)

    pr_mod_ann = regrid_a(np.nanmean(pr_m, axis=0), lat_gpcp, lon_gpcp)
    pr_mod_jja = regrid_a(np.nanmean(pr_m[5:8], axis=0), lat_gpcp, lon_gpcp) if pr_obs is not None else None
    pr_mod_djf = regrid_a(np.nanmean(pr_m[[11, 0, 1]], axis=0), lat_gpcp, lon_gpcp) if pr_obs is not None else None

    asr_mod_ann = regrid_a(np.nanmean(asr_m, axis=0), lat_cer, lon_cer)
    olr_mod_ann = regrid_a(np.nanmean(olr_m, axis=0), lat_cer, lon_cer)
    clt_mod_ann = regrid_a(np.nanmean(clt_m, axis=0), lat_cer, lon_cer)

    la_i, aa_i = (lat_a, area_a) if sic_m.shape[-1] == len(lat_a) else (lat_o, area_o)
    nh_ice_mod = (np.nan_to_num(sic_m[:, la_i > 0]) * aa_i[la_i > 0]).sum(axis=1) / 1e12
    sh_ice_mod = (np.nan_to_num(sic_m[:, la_i < 0]) * aa_i[la_i < 0]).sum(axis=1) / 1e12

    print(f"================ {label} (Year {year:04d}) vs OBS ================")
    stat_rows = [
        ("SST_ann (ERSST 1854-1900)", sst_mod_ann, sst_obs_ann, lat_ersst, "C"),
        ("Precip_ann (GPCP)",         pr_mod_ann,  pr_obs_ann,  lat_gpcp,  "mm/d"),
    ]
    if pr_obs is not None and pr_mod_jja is not None and pr_mod_djf is not None:
        stat_rows.extend([
            ("Precip_JJA (GPCP)", pr_mod_jja, np.nanmean(pr_obs[5:8], axis=0), lat_gpcp, "mm/d"),
            ("Precip_DJF (GPCP)", pr_mod_djf, np.nanmean(pr_obs[[11, 0, 1]], axis=0), lat_gpcp, "mm/d"),
        ])
    stat_rows.extend([
        ("ASR_ann (CERES)", asr_mod_ann, asr_obs_ann, lat_cer, "W/m2"),
        ("OLR_ann (CERES)", olr_mod_ann, olr_obs_ann, lat_cer, "W/m2"),
        ("CLT_ann (CERES)", clt_mod_ann, clt_obs_ann, lat_cer, "%"),
    ])
    for name, mod2d, obs2d, la_g, unit in stat_rows:
        mm, om, bias, rmse = _area_weighted_stats(mod2d, obs2d, la_g)
        print(f"  {name:28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} {unit}")

    # Vegetation obs benchmarks (FLUXCOM-X GPP & CMIP6 LAI)
    gpp_mod_ann = None
    if gpp_obs_ann is not None and lat_flx is not None and lon_flx is not None and gpp_m is not None:
        gpp_mod_ann = np.where(np.isfinite(gpp_obs_ann), regrid_a(np.nanmean(gpp_m, axis=0), lat_flx, lon_flx), np.nan)
        gpp_rows = [("GPP_ann (FLUXCOM-X)", gpp_mod_ann, gpp_obs_ann)]
        if gpp_obs is not None:
            gpp_obs_jja = np.nanmean(gpp_obs[5:8], axis=0)
            gpp_obs_djf = np.nanmean(gpp_obs[[11, 0, 1]], axis=0)
            gpp_mod_jja = regrid_a(np.nanmean(gpp_m[5:8], axis=0), lat_flx, lon_flx)
            gpp_mod_djf = regrid_a(np.nanmean(gpp_m[[11, 0, 1]], axis=0), lat_flx, lon_flx)
            gpp_rows.extend([
                ("GPP_JJA (FLUXCOM-X)", np.where(np.isfinite(gpp_obs_jja), gpp_mod_jja, np.nan), gpp_obs_jja),
                ("GPP_DJF (FLUXCOM-X)", np.where(np.isfinite(gpp_obs_djf), gpp_mod_djf, np.nan), gpp_obs_djf),
            ])
        for name, m2, o2 in gpp_rows:
            mm, om, bias, rmse = _area_weighted_stats(m2, o2, lat_flx)
            print(f"  {name:28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} gC/m2/d")
        gpp_pgc = float((np.nanmean(gpp_m, axis=0) * area_a).sum() * 365.2425 / 1e15)
        print(f"  {'Global Land GPP':28s}: MOD={gpp_pgc:7.1f} PgC/yr (obs ~120-145)")

    lai_mod_cmip = lai_obs_cmip = tas_mod_cmip = tas_obs_cmip = None
    if lat_cm is not None and lon_cm is not None and cm_d:
        if "tas_ann_mean" in cm_d:
            tas_obs_cmip = cm_d["tas_ann_mean"]
            tas_mod_cmip = regrid_a(np.nanmean(tas_m, axis=0), lat_cm, lon_cm)
            tas_mod_cmip = np.where(np.isfinite(tas_obs_cmip), tas_mod_cmip, np.nan)
            mm, om, bias, rmse = _area_weighted_stats(tas_mod_cmip, tas_obs_cmip, lat_cm)
            print(f"  {'tas_ann (CMIP6 piControl)':28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} C")
        for sname, sk, midx in [("tas_JJA (CMIP6)", "tas_jja_mean", [5, 6, 7]), ("tas_DJF (CMIP6)", "tas_djf_mean", [11, 0, 1])]:
            if sk in cm_d:
                m2 = regrid_a(np.nanmean(tas_m[midx], axis=0), lat_cm, lon_cm)
                mm, om, bias, rmse = _area_weighted_stats(np.where(np.isfinite(cm_d[sk]), m2, np.nan), cm_d[sk], lat_cm)
                print(f"  {sname:28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} C")
        if lai_m is not None and "lai_ann_mean" in cm_d:
            lai_obs_cmip = cm_d["lai_ann_mean"]
            lai_mod_cmip = regrid_a(np.nanmean(lai_m, axis=0), lat_cm, lon_cm)
            lai_mod_cmip = np.where(np.isfinite(lai_obs_cmip), lai_mod_cmip, np.nan)
            mm, om, bias, rmse = _area_weighted_stats(lai_mod_cmip, lai_obs_cmip, lat_cm)
            print(f"  {'LAI_ann (CMIP6 piControl)':28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} m2/m2")
        if lai_m is not None:
            for sname, sk, midx in [("LAI_JJA (CMIP6)", "lai_jja_mean", [5, 6, 7]), ("LAI_DJF (CMIP6)", "lai_djf_mean", [11, 0, 1])]:
                if sk in cm_d:
                    m2 = regrid_a(np.nanmean(lai_m[midx], axis=0), lat_cm, lon_cm)
                    mm, om, bias, rmse = _area_weighted_stats(np.where(np.isfinite(cm_d[sk]), m2, np.nan), cm_d[sk], lat_cm)
                    print(f"  {sname:28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} m2/m2")

    net_toa = float(np.nanmean(asr_m - olr_m))
    print(f"  {'Global NetTOA (ASR-OLR)':28s}: MOD={net_toa:+7.2f} W/m2 (tgt -> 0.0)")
    print(f"  {'Global LWP / IWP / PRW':28s}: LWP={np.nanmean(lwp_m):6.1f} g/m2 (tgt 50-70) | IWP={np.nanmean(iwp_m):5.1f} g/m2 (tgt 20-25) | PRW={np.nanmean(prw_m):5.2f} kg/m2 (tgt 22-25)")
    print(f"  {'NH Sea Ice (HadISST 1870-00)':28s}: MOD max={nh_ice_mod.max():5.2f} min={nh_ice_mod.min():5.2f} | OBS max={nh_ice_obs.max():5.2f} min={nh_ice_obs.min():5.2f} Mkm2")
    print(f"  {'SH Sea Ice (HadISST 1870-00)':28s}: MOD max={sh_ice_mod.max():5.2f} min={sh_ice_mod.min():5.2f} | OBS max={sh_ice_obs.max():5.2f} min={sh_ice_obs.min():5.2f} Mkm2")

    # Lightning spatial, latitudinal, & seasonal diagnostics
    if fl_m is not None and fl_raw_m is not None:
        tot_fl_s = float(np.nanmean((np.nan_to_num(fl_raw_m) * area_a).sum(axis=1)))
        fl_ann = np.nanmean(fl_m, axis=0)
        fl_glob = float(np.nanmean(fl_ann))
        fl_land = float(np.nanmean(fl_ann[land_a])) if land_a.any() else float("nan")
        fl_ocn = float(np.nanmean(fl_ann[~land_a])) if (~land_a).any() else float("nan")
        fl_nh_jja = float(np.nanmean(fl_m[5:8][:, lat_a > 0]))
        fl_nh_djf = float(np.nanmean(fl_m[[11, 0, 1]][:, lat_a > 0]))
        fl_sh_jja = float(np.nanmean(fl_m[5:8][:, lat_a < 0]))
        fl_sh_djf = float(np.nanmean(fl_m[[11, 0, 1]][:, lat_a < 0]))
        print("\n--- Lightning Distribution (LIS/OTD ~44 fl/s; Land ~8-10, Ocean ~0.8-1.2 fl/km2/yr) ---")
        print(f"  Global total={tot_fl_s:6.1f} fl/s | Glob={fl_glob:5.2f} | Land={fl_land:5.2f} | Ocean={fl_ocn:5.2f} | L/O={fl_land / max(fl_ocn, 1e-6):5.2f}x")
        print(f"  Seasonality (fl/km2/yr) : NH JJA={fl_nh_jja:5.2f} vs DJF={fl_nh_djf:5.2f} | SH JJA={fl_sh_jja:5.2f} vs DJF={fl_sh_djf:5.2f}")
        band_parts = []
        for bname, la0, la1 in [("90S-60S", -90, -60), ("60S-30S", -60, -30), ("30S-10S", -30, -10), ("10S-10N", -10, 10), ("10N-30N", 10, 30), ("30N-60N", 30, 60), ("60N-90N", 60, 90)]:
            bm = (lat_a >= la0) & (lat_a < la1)
            if bm.any():
                band_parts.append(f"{bname}={np.nanmean(fl_ann[bm]):5.2f}")
        print("  Lat bands (fl/km2/yr)   : " + " | ".join(band_parts))

    # Regional SST & Ocean diagnostics
    def _reg_sst(lat_lo, lat_hi, lon_lo, lon_hi):
        m_o = wet_o & (lat_o >= lat_lo) & (lat_o <= lat_hi) & (lon_o >= lon_lo) & (lon_o <= lon_hi)
        la2, lo2 = np.meshgrid(lat_ersst, np.mod(lon_ersst, 360.0), indexing="ij")
        m_obs = np.isfinite(sst_obs_ann) & (la2 >= lat_lo) & (la2 <= lat_hi) & (lo2 >= lon_lo) & (lo2 <= lon_hi)
        w2 = np.cos(np.deg2rad(la2))
        mv = float(np.nanmean(sst_m[:, m_o])) if m_o.any() else float("nan")
        ov = float((sst_obs_ann[m_obs] * w2[m_obs]).sum() / w2[m_obs].sum()) if m_obs.any() else float("nan")
        return mv, ov

    print("\n--- Regional Ocean, Walker Circulation & Southern Ocean ---")
    for rname, b in [
        ("WarmPool (5S-5N,120-165E)", (-5, 5, 120, 165)),
        ("Nino3    (5S-5N,210-270E)", (-5, 5, 210, 270)),
        ("SouthOcn (50S-70S)",        (-70, -50, 0, 360)),
        ("AntShelf (65S-78S)",        (-78, -65, 0, 360)),
    ]:
        mv, ov = _reg_sst(*b)
        print(f"  {rname:28s}: MOD={mv:6.2f} C  OBS={ov:6.2f} C  bias={mv-ov:+6.2f} C")

    wp_o = wet_o & (lat_o >= -5) & (lat_o <= 5) & (lon_o >= 120) & (lon_o <= 165)
    if wp_t_by_k is not None and wp_k_targets:
        prof_str = " ".join(f"{z_t}m={wp_t_by_k[k_i]:.2f}C" for z_t, k_i in zip(wp_z_targets, wp_k_targets))
        print(f"  WarmPool T(z)               : {prof_str}  (dT 1-200m={wp_t_by_k[wp_k_targets[0]]-wp_t_by_k[wp_k_targets[4]]:+.2f} C)")
    else:
        print(f"  WarmPool SST (prescribed)   : {np.nanmean(sst_m[:, wp_o]):.2f} C (no 3D OGCM)")

    wp_a = (lat_a >= -5) & (lat_a <= 5) & (lon_a >= 120) & (lon_a <= 160)
    ep_a = (lat_a >= -5) & (lat_a <= 5) & (lon_a >= 210) & (lon_a <= 270)
    so_a = (lat_a >= -70) & (lat_a <= -50)
    so_o = wet_o & (lat_o >= -78) & (lat_o <= -65)
    print(f"  WP tau_x (120-160E)         : {np.nanmean(taux_m[:, wp_a]):+.4f} Pa (|tau_x|={np.nanmean(np.abs(taux_m[:, wp_a])):.4f} Pa, obs ~0.02-0.05)")
    if "u_zonal" in g and "pres" in g:
        p_m0 = np.asarray(g["pres"][int(cal_idx[0]), :, :])
        p_prof = np.nanmean(p_m0[:, ep_a], axis=1) / 100.0
        k250 = int(np.argmin(np.abs(p_prof - 250.0)))
        u250 = np.asarray(g["u_zonal"][:, k250, :])[cal_idx]
        print(f"  Walker u250 (p={p_prof[k250]:.0f} hPa)   : EP={np.nanmean(u250[:, ep_a]):+.2f} m/s (obs >0), WP={np.nanmean(u250[:, wp_a]):+.2f} m/s")
    so_asr_obs = float(np.nanmean(asr_obs_ann[(lat_cer >= -70) & (lat_cer <= -50), :]))
    print(f"  SO (50-70S) ASR             : MOD={np.nanmean(asr_m[:, so_a]):6.2f}  OBS={so_asr_obs:6.2f} W/m2 | AntShelf HBL_JAS={np.nanmean(hbl_m[6:9, so_o]):5.1f} m | HBL_DJF={np.nanmean(hbl_m[[11,0,1]][:, so_o]):5.1f} m")

    # Regional Vegetation summary (including JJA/DJF seasonality, GPP, CUE, Dust) & Carbon Pools
    if lai_m is not None:
        if cveg_m is not None or csoil_m is not None or fire_m is not None:
            vegc_pgc = float((np.nanmean(cveg_m, axis=0) * area_a).sum() / 1e12) if cveg_m is not None else float("nan")
            if csoil_m is not None:
                cs_tot = np.nanmean(csoil_m, axis=0)
                if cs_tot.ndim == 2:
                    cs_tot = cs_tot.sum(axis=0)
                soilc_pgc = float((cs_tot * area_a).sum() / 1e12)
            else:
                soilc_pgc = float("nan")
            fire_pgc = float((np.nanmean(fire_m, axis=0) * area_a).sum() * 86400.0 * 365.2425 / 1e12) if fire_m is not None else float("nan")
            npp_pgc = float((np.nanmean(npp_m, axis=0) * area_a).sum() * 365.2425 / 1e15) if npp_m is not None else float("nan")
            print(f"\n--- Global Land Carbon: NPP={npp_pgc:.1f} PgC/yr | VegC={vegc_pgc:.1f} PgC | SoilC={soilc_pgc:.1f} PgC | Fire={fire_pgc:.2f} PgC/yr ---")
        print("\n--- Regional Vegetation (Ann / JJA / DJF LAI, H, f_evg, f_C4, GPP, CUE, Precip, Dust) ---")
        print("  Region       | LAI(JJA/DJF)  |   H   | f_evg | f_C4 |  GPP  |  CUE | Precip | Dust")
        for rname, la0, la1, lo0, lo1 in [
            ("Amazon",      -10,  5, 285, 310),
            ("Congo",        -5,  5,  10,  30),
            ("SE_Asia/MC",  -10, 10,  95, 145),
            ("Sahara",       15, 30, 345, 395),
            ("Sahel",        10, 16, 345, 395),
            ("Savanna_Af",  -15,  0,  15,  38),
            ("Temp_NH",      35, 55,   0, 360),
            ("Boreal_NH",    55, 70,   0, 360),
        ]:
            if lo1 > 360:
                m = (lat_a >= la0) & (lat_a <= la1) & ((lon_a >= lo0) | (lon_a <= lo1 - 360))
            else:
                m = (lat_a >= la0) & (lat_a <= la1) & (lon_a >= lo0) & (lon_a <= lo1)
            m = m & land_a
            if m.any():
                la_ann = float(np.nanmean(lai_m[:, m]))
                la_jja = float(np.nanmean(lai_m[5:8, m]))
                la_djf = float(np.nanmean(lai_m[[11, 0, 1]][:, m]))
                hv = float(np.nanmean(hcan_m[:, m])) if hcan_m is not None else float("nan")
                ev = float(np.nanmean(fevg_m[:, m])) if fevg_m is not None else float("nan")
                c4 = float(np.nanmean(fc4_m[:, m])) if fc4_m is not None else float("nan")
                gv = float(np.nanmean(gpp_m[:, m])) if gpp_m is not None else float("nan")
                nv = float(np.nanmean(npp_m[:, m])) if npp_m is not None else float("nan")
                cue = nv / gv if np.isfinite(nv) and gv > 1e-4 else float("nan")
                pv = float(np.nanmean(pr_m[:, m]) * 365.2425)
                dv = float(np.nanmean(dust_m[:, m])) if dust_m is not None else float("nan")
                print(f"  {rname:12s} | {la_ann:4.2f}({la_jja:4.2f}/{la_djf:4.2f}) | {hv:4.1f}m | {ev:5.2f} | {c4:4.2f} | {gv:5.2f} | {cue:4.2f} | {pv:5.0f}mm | {dv:6.3f}")

    # OSSP Shadow Divergence Check
    sh_keys = [
        ("shadow_atm_dthm_k", "atm_dThm[K]"),
        ("shadow_atm_dprec_mmd", "atm_dP[mm/d]"),
        ("shadow_rad_dolr_wm2", "rad_dOLR[W/m2]"),
        ("shadow_rad_bias_olr_wm2", "rad_biasOLR"),
        ("shadow_land_dthm0_k", "lnd_dTh0[K]"),
        ("shadow_land_dlwd_wm2", "lnd_dLWd"),
    ]
    sh_parts = []
    for sk, sname in sh_keys:
        if sk in g:
            arr = np.asarray(g[sk][:])
            sh_parts.append(f"{sname}={np.nanmean(arr):.3f}(M12:{np.nanmean(arr[-1]):.3f})")
    csv_path = os.path.join(run_dir, "distill_shadow.csv")
    if sh_parts or os.path.exists(csv_path):
        print("\n--- OSSP Shadow Divergence (Gate: r>=0.80, dThm<0.20K, rad_dOLR<6W/m2, atm_dP<2.5mm/d) ---")
        if sh_parts:
            print("  monthly.zarr: " + " | ".join(sh_parts))
        if os.path.exists(csv_path):
            try:
                import csv
                with open(csv_path, "r") as cf:
                    rows = list(csv.DictReader(cf))
                tail_rows = [r for r in rows if int(float(r.get("year", year))) == year][-200:]
                if tail_rows:
                    def _cm(col):
                        vals = [float(r[col]) for r in tail_rows if col in r and r[col] not in ("", "nan")]
                        return float(np.mean(vals)) if vals else float("nan")
                    print(
                        f"  shadow_csv (last {len(tail_rows)}): atm_rmse_thm={_cm('atm_rmse_thm_k'):.4f}K "
                        f"atm_corr_p={_cm('atm_corr_prec'):.3f} rad_rmse_olr={_cm('rad_rmse_olr_wm2'):.2f} "
                        f"rad_bias_olr={_cm('rad_bias_olr_wm2'):+.2f} lnd_rmse_thm0={_cm('sfc_rmse_thm0_k'):.3f}K"
                    )
            except Exception as exc:
                print(f"  [warn] failed to parse distill_shadow.csv: {exc}")

    land_gpcp = regrid_a(land_a.astype(float), lat_gpcp, lon_gpcp) > 0.5
    hcan_reg = np.where(land_gpcp, regrid_a(np.nanmean(hcan_m, axis=0), lat_gpcp, lon_gpcp), np.nan) if hcan_m is not None else np.full_like(pr_obs_ann, np.nan)
    fevg_reg = np.where(land_gpcp, regrid_a(np.nanmean(fevg_m, axis=0), lat_gpcp, lon_gpcp), np.nan) if fevg_m is not None else np.full_like(pr_obs_ann, np.nan)
    fc4_reg = np.where(land_gpcp, regrid_a(np.nanmean(fc4_m, axis=0), lat_gpcp, lon_gpcp), np.nan) if fc4_m is not None else np.full_like(pr_obs_ann, np.nan)
    lai_reg_gpcp = np.where(land_gpcp, regrid_a(np.nanmean(lai_m, axis=0), lat_gpcp, lon_gpcp), np.nan) if lai_m is not None else np.full_like(pr_obs_ann, np.nan)
    flash_reg = regrid_a(np.nanmean(fl_m, axis=0), lat_gpcp, lon_gpcp) if fl_m is not None else np.full_like(pr_obs_ann, np.nan)
    bundle = dict(
        label=label, year=year,
        lon_ersst=lon_ersst, lat_ersst=lat_ersst, sst_mod_ann=sst_mod_ann, sst_obs_ann=sst_obs_ann,
        lon_gpcp=lon_gpcp, lat_gpcp=lat_gpcp, pr_mod_ann=pr_mod_ann, pr_obs_ann=pr_obs_ann,
        lon_cer=lon_cer, lat_cer=lat_cer,
        asr_mod_ann=asr_mod_ann, asr_obs_ann=asr_obs_ann,
        olr_mod_ann=olr_mod_ann, olr_obs_ann=olr_obs_ann,
        clt_mod_ann=clt_mod_ann, clt_obs_ann=clt_obs_ann,
        nh_ice_mod=nh_ice_mod, nh_ice_obs=nh_ice_obs, sh_ice_mod=sh_ice_mod, sh_ice_obs=sh_ice_obs,
        lon_cm=lon_cm if lon_cm is not None else lon_gpcp,
        lat_cm=lat_cm if lat_cm is not None else lat_gpcp,
        tas_mod_cmip=tas_mod_cmip if tas_mod_cmip is not None else np.full_like(pr_obs_ann, np.nan),
        tas_obs_cmip=tas_obs_cmip if tas_obs_cmip is not None else np.full_like(pr_obs_ann, np.nan),
        lai_mod_cmip=lai_mod_cmip if lai_mod_cmip is not None else np.full_like(pr_obs_ann, np.nan),
        lai_obs_cmip=lai_obs_cmip if lai_obs_cmip is not None else np.full_like(pr_obs_ann, np.nan),
        lon_flx=lon_flx if lon_flx is not None else lon_gpcp,
        lat_flx=lat_flx if lat_flx is not None else lat_gpcp,
        gpp_mod_ann=gpp_mod_ann if gpp_mod_ann is not None else np.full_like(pr_obs_ann, np.nan),
        gpp_obs_ann=gpp_obs_ann if gpp_obs_ann is not None else np.full_like(pr_obs_ann, np.nan),
        hcan_reg=hcan_reg,
        fevg_reg=fevg_reg,
        fc4_reg=fc4_reg,
        lai_reg_gpcp=lai_reg_gpcp,
        flash_reg=flash_reg,
    )
    if out_npz:
        Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, **bundle)
        print(f"\n[Saved diagnostic bundle -> {out_npz}]")

    if out_png:
        plot_bundle(bundle, out_png)


def plot_bundle(b: dict, out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    label = str(b["label"])
    year = int(b["year"])
    fig, axes = plt.subplots(4, 4, figsize=(22, 16), constrained_layout=True)

    # Row 0: SST Bias, tas Bias, Sea-Ice Seasonal Cycle, Lightning Flash Density
    ax = axes[0, 0]
    im = ax.pcolormesh(b["lon_ersst"], b["lat_ersst"], b["sst_mod_ann"] - b["sst_obs_ann"], cmap="RdBu_r", vmin=-6, vmax=6, shading="auto")
    ax.set_title(f"{label} Y{year} SST Bias vs ERSST [C]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[0, 1]
    tas_diff = b.get("tas_mod_cmip", np.full_like(b["lai_mod_cmip"], np.nan)) - b.get("tas_obs_cmip", np.full_like(b["lai_obs_cmip"], np.nan))
    im = ax.pcolormesh(b["lon_cm"], b["lat_cm"], tas_diff, cmap="RdBu_r", vmin=-8, vmax=8, shading="auto")
    ax.set_title("tas Bias vs CMIP6 piControl [C]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[0, 2]
    months = np.arange(1, 13)
    ax.plot(months, b["nh_ice_mod"], "b-o", label="NH MOD")
    ax.plot(months, b["nh_ice_obs"], "b--", label="NH OBS")
    ax.plot(months, b["sh_ice_mod"], "r-o", label="SH MOD")
    ax.plot(months, b["sh_ice_obs"], "r--", label="SH OBS")
    ax.set_xticks(months)
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Sea-Ice Area [Mkm2]")
    ax.set_title("Sea-Ice Seasonal Cycle (vs HadISST)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 3]
    fl_reg = np.clip(b.get("flash_reg", np.full_like(b["pr_obs_ann"], np.nan)), 0.0, None)
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], fl_reg, cmap="inferno_r", norm=PowerNorm(gamma=0.45, vmin=0.0, vmax=max(float(np.nanpercentile(fl_reg, 99)) if np.isfinite(fl_reg).any() else 40.0, 10.0)), shading="auto")
    ax.set_title("Lightning Flash Density [fl/km2/yr]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Row 1: Precip Bias, ASR Bias, OLR Bias, CLT Bias
    ax = axes[1, 0]
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], b["pr_mod_ann"] - b["pr_obs_ann"], cmap="BrBG", vmin=-5, vmax=5, shading="auto")
    ax.set_title("Precip Bias vs GPCP [mm/d]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1, 1]
    im = ax.pcolormesh(b["lon_cer"], b["lat_cer"], b["asr_mod_ann"] - b["asr_obs_ann"], cmap="RdBu_r", vmin=-40, vmax=40, shading="auto")
    ax.set_title("ASR Bias vs CERES [W/m2]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1, 2]
    im = ax.pcolormesh(b["lon_cer"], b["lat_cer"], b["olr_mod_ann"] - b["olr_obs_ann"], cmap="RdBu_r", vmin=-30, vmax=30, shading="auto")
    ax.set_title("OLR Bias vs CERES [W/m2]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1, 3]
    clt_diff = b.get("clt_mod_ann", np.full_like(b["olr_obs_ann"], np.nan)) - b.get("clt_obs_ann", np.full_like(b["olr_obs_ann"], np.nan))
    im = ax.pcolormesh(b["lon_cer"], b["lat_cer"], clt_diff, cmap="RdBu_r", vmin=-35, vmax=35, shading="auto")
    ax.set_title("CLT Bias vs CERES [%]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Row 2: LAI Bias, GPP Bias, Canopy Height, Annual Mean SST
    ax = axes[2, 0]
    im = ax.pcolormesh(b["lon_cm"], b["lat_cm"], b["lai_mod_cmip"] - b["lai_obs_cmip"], cmap="BrBG", vmin=-3, vmax=3, shading="auto")
    ax.set_title("LAI Bias vs CMIP6 piControl [m2/m2]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[2, 1]
    im = ax.pcolormesh(b["lon_flx"], b["lat_flx"], b["gpp_mod_ann"] - b["gpp_obs_ann"], cmap="BrBG", vmin=-4, vmax=4, shading="auto")
    ax.set_title("GPP Bias vs FLUXCOM-X [gC m-2 d-1]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[2, 2]
    hc = b["hcan_reg"]
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], np.where(hc > 0.2, hc, np.nan), cmap="YlGn", vmin=0, vmax=35, shading="auto")
    ax.set_title("Annual Mean Canopy Height [m]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[2, 3]
    im = ax.pcolormesh(b["lon_ersst"], b["lat_ersst"], b["sst_mod_ann"], cmap="turbo", vmin=-2, vmax=30, shading="auto")
    ax.set_title("Annual Mean SST [C]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Row 3: Annual Mean LAI, C4 Fraction, Evergreen Fraction, Zonal Mean Precip & OLR
    land_mask = b.get("lai_reg_gpcp", hc) > 0.02
    ax = axes[3, 0]
    lai_abs = b.get("lai_reg_gpcp", np.full_like(hc, np.nan))
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], np.where(land_mask, lai_abs, np.nan), cmap="YlGn", vmin=0, vmax=6, shading="auto")
    ax.set_title("Annual Mean LAI [m2/m2]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[3, 1]
    fc4 = b.get("fc4_reg", np.full_like(hc, np.nan))
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], np.where(land_mask, fc4, np.nan), cmap="YlOrRd", vmin=0, vmax=1, shading="auto")
    ax.set_title("C4 Fraction (f_C4) [0-1]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[3, 2]
    fevg = b.get("fevg_reg", np.full_like(hc, np.nan))
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], np.where(land_mask, fevg, np.nan), cmap="viridis", vmin=0, vmax=1, shading="auto")
    ax.set_title("Evergreen Fraction (f_evg) [0-1]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[3, 3]
    pr_z_mod = np.nanmean(b["pr_mod_ann"], axis=1)
    pr_z_obs = np.nanmean(b["pr_obs_ann"], axis=1)
    olr_z_mod = np.nanmean(b["olr_mod_ann"], axis=1)
    olr_z_obs = np.nanmean(b["olr_obs_ann"], axis=1)
    l1 = ax.plot(b["lat_gpcp"], pr_z_mod, "b-", label="Precip MOD")
    l2 = ax.plot(b["lat_gpcp"], pr_z_obs, "b--", label="Precip OBS")
    ax.set_xlim(-90, 90)
    ax.set_xlabel("Latitude [deg]")
    ax.set_ylabel("Precip [mm/d]", color="b")
    ax.set_title("Zonal Mean Precip & OLR (MOD vs OBS)")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    l3 = ax2.plot(b["lat_cer"], olr_z_mod, "r-", label="OLR MOD")
    l4 = ax2.plot(b["lat_cer"], olr_z_obs, "r--", label="OLR OBS")
    ax2.set_ylabel("OLR [W/m2]", color="r")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7, ncol=2, loc="lower center")

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"\n[Saved diagnostic figure -> {out_png}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--year", type=int, default=1)
    ap.add_argument("--obs-dir", default="/S/data00/G5012/c0558/aoba_data")
    ap.add_argument("--out-png", default=None)
    ap.add_argument("--out-npz", default=None)
    ap.add_argument("--plot-npz", default=None)
    ap.add_argument("--obs-cache", default=None, help="Path to cached static obs climatology NPZ (defaults to <obs_dir>/obs_clim_cache.npz)")
    ap.add_argument("--obs-from-npz", default=None, help="Reuse annual obs grids from an existing 16-panel NPZ (skips raw NetCDF4/gz reads)")
    ap.add_argument("--label", default="AOBA")
    args = ap.parse_args()
    if args.plot_npz:
        data = dict(np.load(args.plot_npz, allow_pickle=False))
        plot_bundle(data, args.out_png)
    else:
        evaluate_run(
            args.run_dir,
            args.year,
            args.obs_dir,
            args.out_png,
            args.out_npz,
            args.label,
            obs_cache=args.obs_cache,
            obs_from_npz=args.obs_from_npz,
        )


if __name__ == "__main__":
    main()
