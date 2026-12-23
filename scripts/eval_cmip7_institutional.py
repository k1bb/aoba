#!/usr/bin/env python3
"""Institutional-grade 8-realm CMIP7 evaluation suite for AOBA coupled/AMIP runs.

Evaluates one simulated year (`monthly.zarr`, `cmip7_monthly.zarr`, `cmip7_fx.zarr`, and
optional `cmip7_daily.zarr` / `highfreq.zarr`) against lightweight cached climatologies
derived from ES4 observational archives (explicitly skipping raw 677 GB `era5/*.grib`):
  1. TOA All-Sky, Clear-Sky & Cloud Radiative Effects (CERES-EBAF Ed4.2.1: ASR/OLR/SWCRE/LWCRE)
  2. 3D Cloud Vertical Structure & 5 Subtropical Sc Decks (CALIPSO-GOCCP)
  3. 3D Atmosphere & Middle Atmosphere Zonal-Mean T(lat,p), U(lat,p), PSL, PRW (CIRA-86, 20CRv3)
  4. 3D Ocean Hydrography, Transports & Cryosphere (WOA23, ERSSTv5, HadISST1, MLD)
  5. 3D Marine Biogeochemistry (GLODAPv2 PI_TCO2/TAlk/NO3/O2/pH, SOM-FFN, OC-CCI)
  6. 11-Biome Terrestrial Biosphere, Carbon, Fire, Isotopes & Köppen (FLUXCOM-X, CMIP6, Simard, Luo2024, Beck, OIPC)
  7. Chemistry, Aerosols & Explicit Lightning (OMI/MLS TCO, LIS/OTD flash rate)
  8. High-Frequency Variability & Extremes (when `cmip7_daily.zarr` or `highfreq.zarr` exists)

Outputs `<out_prefix>.json` scorecard and `<out_prefix>_inst_overview.png` diagnostic figure.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
from scipy.spatial import cKDTree
import zarr


SC_DECK_BOXES: dict[str, tuple[float, float, float, float]] = {
    "Peruvian":    (-20.0, -8.0,  270.0, 290.0),
    "Namibian":    (-22.0, -10.0,   0.0,  14.0),
    "Californian": ( 20.0,  34.0, 228.0, 244.0),
    "Canary":      ( 16.0,  28.0, 326.0, 344.0),
    "Australian":  (-32.0, -20.0,  96.0, 114.0),
}

BIOME_BOXES: dict[str, tuple[float, float, float, float]] = {
    "Amazon":     (-12.0,   4.0, 288.0, 310.0),
    "Congo":      ( -5.0,   5.0,  12.0,  30.0),
    "SE_Asia":    ( -8.0,  12.0,  95.0, 125.0),
    "Savanna_Af": (-18.0,  -6.0,  18.0,  38.0),
    "Cerrado":    (-22.0,  -8.0, 304.0, 322.0),
    "Sahel":      ( 10.0,  18.0, 348.0,  36.0),
    "Sahara":     ( 19.0,  30.0, 348.0,  32.0),
    "Temp_ENA":   ( 32.0,  46.0, 268.0, 292.0),
    "Temp_Eur":   ( 44.0,  56.0,   0.0,  30.0),
    "Boreal_Sib": ( 56.0,  70.0,  60.0, 140.0),
    "Boreal_Can": ( 54.0,  68.0, 230.0, 290.0),
}


def _to_deg(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.nanmax(np.abs(lat)) < 4.0:
        lat = np.rad2deg(lat)
        lon = np.rad2deg(lon)
    return lat.astype(np.float64), np.mod(lon.astype(np.float64), 360.0)


def _latlon_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _regrid_nn(
    lat_s: np.ndarray,
    lon_s: np.ndarray,
    data: np.ndarray,
    tgt_lat: np.ndarray,
    tgt_lon: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    if valid is not None:
        m = np.asarray(valid, dtype=bool)
        s_la, s_lo, s_d = lat_s[m], lon_s[m], data[..., m]
    else:
        s_la, s_lo, s_d = lat_s, lon_s, data
    if s_la.size == 0:
        return np.full(data.shape[:-1] + (len(tgt_lat), len(tgt_lon)), np.nan, dtype=np.float64)
    tree = cKDTree(_latlon_to_xyz(s_la, s_lo))
    lon2d, lat2d = np.meshgrid(np.mod(tgt_lon, 360.0), tgt_lat)
    _, idx = tree.query(_latlon_to_xyz(lat2d.ravel(), lon2d.ravel()), k=1)
    return s_d[..., idx].reshape(data.shape[:-1] + lat2d.shape)


def _area_stats(mod: np.ndarray, obs: np.ndarray, lat_deg: np.ndarray) -> dict[str, float]:
    w2 = np.broadcast_to(np.cos(np.deg2rad(lat_deg))[:, None], obs.shape)
    m = np.isfinite(mod) & np.isfinite(obs) & (w2 > 0)
    if not np.any(m):
        return {"mod": float("nan"), "obs": float("nan"), "bias": float("nan"), "rmse": float("nan"), "r": float("nan")}
    w = w2[m]
    ws = w.sum()
    mm = float((mod[m] * w).sum() / ws)
    om = float((obs[m] * w).sum() / ws)
    d = mod[m] - obs[m]
    bias = float((d * w).sum() / ws)
    rmse = float(np.sqrt((d * d * w).sum() / ws))
    dm, do = mod[m] - mm, obs[m] - om
    den = math.sqrt(float((dm * dm * w).sum() * (do * do * w).sum()))
    r = float((dm * do * w).sum() / den) if den > 0 else float("nan")
    return {"mod": mm, "obs": om, "bias": bias, "rmse": rmse, "r": r}


def _dedup_last_n(arr_len: int, times: np.ndarray | None, n_max: int = 12) -> np.ndarray:
    if arr_len <= n_max:
        return np.arange(arr_len, dtype=np.int64)
    if times is not None:
        t_r = np.round(np.asarray(times, dtype=np.float64), 1)
        last: dict[float, int] = {}
        for i, v in enumerate(t_r):
            last[float(v)] = i
        return np.array(sorted(last.values()), dtype=np.int64)[-n_max:]
    return np.arange(arr_len - n_max, arr_len, dtype=np.int64)


def _box_mean_unstruct(arr: np.ndarray, lat: np.ndarray, lon: np.ndarray, mask: np.ndarray, box: tuple[float, float, float, float]) -> float:
    la0, la1, lo0, lo1 = box
    if lo0 <= lo1:
        bm = (lon >= lo0) & (lon <= lo1)
    else:
        bm = (lon >= lo0) | (lon <= lo1)
    m = mask & (lat >= la0) & (lat <= la1) & bm & np.isfinite(arr)
    if not np.any(m):
        return float("nan")
    w = np.cos(np.deg2rad(lat[m]))
    return float((arr[m] * w).sum() / np.maximum(w.sum(), 1e-12))


def _load_or_build_obs_cache(obs_dir: Path) -> dict[str, np.ndarray]:
    cache_dir = obs_dir / "_aoba_cmip7_obs_cache"
    cache_path = cache_dir / "inst_obs_v3.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    out: dict[str, np.ndarray] = {}

    # 1. CERES-EBAF Ed4.2.1 (all-sky + clear-sky + CRE)
    cer_p = obs_dir / "ceres_ebaf" / "CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202609.nc"
    if cer_p.is_file():
        ds = nc.Dataset(str(cer_p))
        lat = np.asarray(ds["lat"][:], dtype=np.float64)
        lon = np.mod(np.asarray(ds["lon"][:], dtype=np.float64), 360.0)
        n_tot = ds["toa_lw_all_mon"].shape[0]
        n_full = ((n_tot - 10) // 12) * 12
        sl = slice(10, 10 + n_full)
        sol = np.ma.filled(ds["solar_mon"][sl], np.nan).astype(np.float64)
        sw = np.ma.filled(ds["toa_sw_all_mon"][sl], np.nan).astype(np.float64)
        lw = np.ma.filled(ds["toa_lw_all_mon"][sl], np.nan).astype(np.float64)
        clt = np.ma.filled(ds["cldarea_total_daynight_mon"][sl], np.nan).astype(np.float64)
        out["cer_lat"], out["cer_lon"] = lat, lon
        out["cer_asr"] = np.nanmean((sol - sw).reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
        out["cer_olr"] = np.nanmean(lw.reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
        out["cer_clt"] = np.nanmean(clt.reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
        if "toa_sw_clr_c_mon" in ds.variables and "toa_lw_clr_c_mon" in ds.variables:
            swc = np.ma.filled(ds["toa_sw_clr_c_mon"][sl], np.nan).astype(np.float64)
            lwc = np.ma.filled(ds["toa_lw_clr_c_mon"][sl], np.nan).astype(np.float64)
        elif "toa_sw_clr_t_mon" in ds.variables and "toa_lw_clr_t_mon" in ds.variables:
            swc = np.ma.filled(ds["toa_sw_clr_t_mon"][sl], np.nan).astype(np.float64)
            lwc = np.ma.filled(ds["toa_lw_clr_t_mon"][sl], np.nan).astype(np.float64)
        else:
            swc = lwc = None
        if swc is not None and lwc is not None:
            out["cer_sw_clr"] = np.nanmean(swc.reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
            out["cer_lw_clr"] = np.nanmean(lwc.reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
            out["cer_swcre"] = np.nanmean((swc - sw).reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
            out["cer_lwcre"] = np.nanmean((lwc - lw).reshape(-1, 12, len(lat), len(lon)), axis=(0, 1)).astype(np.float32)
        ds.close()

    # 2. CALIPSO-GOCCP Low/Mid/High/Total Cloud
    cal_p = obs_dir / "calipso_goccp" / "climato" / "MapLowMidHigh330m_200606-201803_avg_CFMIP2_sat_3.1.2.nc"
    if cal_p.is_file():
        ds = nc.Dataset(str(cal_p))
        out["cal_lat"] = np.asarray(ds["latitude"][:], dtype=np.float64) if "latitude" in ds.variables else np.asarray(ds["lat"][:], dtype=np.float64)
        out["cal_lon"] = np.mod(np.asarray(ds["longitude"][:], dtype=np.float64) if "longitude" in ds.variables else np.asarray(ds["lon"][:], dtype=np.float64), 360.0)
        for dst_k, src_k in (("cal_cll", "cllcalipso"), ("cal_clm", "clmcalipso"), ("cal_clh", "clhcalipso"), ("cal_clt", "cltcalipso")):
            if src_k in ds.variables:
                arr = np.ma.filled(ds[src_k][:], np.nan).astype(np.float64)
                if np.nanmax(arr) <= 1.5:
                    arr = arr * 100.0
                out[dst_k] = (np.nanmean(arr, axis=0) if arr.ndim == 3 else arr).astype(np.float32)
        ds.close()

    # 2b. CALIPSO-GOCCP Phase330m (liquid/ice phase) & OPAQ330m (opaque/thin/zopaque)
    cal_ph = obs_dir / "calipso_goccp" / "climato" / "MapLowMidHigh_Phase330m_200606-201910_avg_CFMIP2_sat_3.1.2.nc"
    if cal_ph.is_file():
        ds = nc.Dataset(str(cal_ph))
        for k in ("cllcalipso_liq", "cllcalipso_ice", "clmcalipso_liq", "clmcalipso_ice", "clhcalipso_liq", "clhcalipso_ice", "cltcalipso_liq", "cltcalipso_ice"):
            if k in ds.variables:
                arr = np.ma.filled(ds[k][:], np.nan).astype(np.float64)
                if np.nanmax(arr) <= 1.5:
                    arr = arr * 100.0
                out[f"cal_{k}"] = np.nanmean(arr, axis=0).astype(np.float32)
        ds.close()

    cal_op = obs_dir / "calipso_goccp" / "climato" / "Map_OPAQ330m_200606-201712_avg_CFMIP2_sat_3.1.2.nc"
    if cal_op.is_file():
        ds = nc.Dataset(str(cal_op))
        for k in ("cltcalipso_opaque", "cltcalipso_thin", "zopaque"):
            if k in ds.variables:
                arr = np.ma.filled(ds[k][:], np.nan).astype(np.float64)
                if k != "zopaque" and np.nanmax(arr) <= 1.5:
                    arr = arr * 100.0
                out[f"cal_{k}"] = np.nanmean(arr, axis=0).astype(np.float32)
        ds.close()

    # 3. CIRA-86 zonal-mean T(lat, p) & U(lat, p)
    cira_p = obs_dir / "cira86" / "cira.nc"
    if cira_p.is_file():
        ds = nc.Dataset(str(cira_p))
        if "lat" in ds.variables:
            out["cira_lat"] = np.asarray(ds["lat"][:], dtype=np.float64)
        for pk in ("plev", "pressure", "lev"):
            if pk in ds.variables:
                pv = np.asarray(ds[pk][:], dtype=np.float64)
                out["cira_p_pa"] = pv * 100.0 if np.nanmax(pv) < 2000.0 else pv
                break
        for tk in ("ta", "temp", "t"):
            if tk in ds.variables:
                tv = np.ma.filled(ds[tk][:], np.nan).astype(np.float64)
                out["cira_ta"] = (np.nanmean(tv, axis=0) if tv.ndim == 3 else tv).astype(np.float32)
                break
        for uk in ("ua", "u", "uwnd"):
            if uk in ds.variables:
                uv = np.ma.filled(ds[uk][:], np.nan).astype(np.float64)
                out["cira_ua"] = (np.nanmean(uv, axis=0) if uv.ndim == 3 else uv).astype(np.float32)
                break
        ds.close()

    # 4. NOAA-20CRv3 PSL & PRW (late 20th/early 21st c. mean)
    for key, fn, vn in (
        ("cr20_psl", "prmsl.mon.mean.nc", "prmsl"),
        ("cr20_prw", "pr_wtr.eatm.mon.mean.nc", "pr_wtr"),
    ):
        fp = obs_dir / "noaa_20crv3" / fn
        if fp.is_file():
            ds = nc.Dataset(str(fp))
            if "cr20_lat" not in out:
                out["cr20_lat"] = np.asarray(ds["lat"][:], dtype=np.float64)
                out["cr20_lon"] = np.mod(np.asarray(ds["lon"][:], dtype=np.float64), 360.0)
            v = ds[vn]
            n_t = v.shape[0]
            # Last 30 full years (360 months)
            n_use = min(360, (n_t // 12) * 12)
            raw = np.ma.filled(v[n_t - n_use : n_t], np.nan).astype(np.float64)
            out[key] = np.nanmean(raw, axis=0).astype(np.float32)
            ds.close()

    # 5. WOA23 3D annual T, S, O2, NO3 zonal means [z, lat]
    woa_dir = obs_dir / "woa23"
    for key, fn, vn in (
        ("woa_t", "woa23_decav71A0_t13_01.nc", "t_an"),
        ("woa_s", "woa23_decav71A0_s13_01.nc", "s_an"),
        ("woa_o", "woa23_decav71A0_o13_01.nc", "o_an"),
        ("woa_n", "woa23_all_n13_01.nc", "n_an"),
    ):
        fp = woa_dir / fn
        if not fp.is_file():
            matches = sorted(woa_dir.glob(f"*{vn[0]}*_01.nc"))
            fp = matches[0] if matches else fp
        if fp.is_file():
            ds = nc.Dataset(str(fp))
            if "woa_lat" not in out:
                out["woa_lat"] = np.asarray(ds["lat"][:], dtype=np.float64)
                out["woa_z"] = np.asarray(ds["depth"][:], dtype=np.float64)
            raw = np.ma.filled(ds[vn][0], np.nan).astype(np.float64)
            out[key] = np.nanmean(raw, axis=-1).astype(np.float32)
            ds.close()

    # 6. GLODAPv2.2016b zonal means (PI_TCO2, TAlk, oxygen, NO3, pH)
    gd = obs_dir / "glodapv2" / "GLODAPv2.2016b_MappedClimatologies"
    for key, fn, vn in (
        ("glodap_dic", "GLODAPv2.2016b.PI_TCO2.nc", "PI_TCO2"),
        ("glodap_alk", "GLODAPv2.2016b.TAlk.nc", "TAlk"),
        ("glodap_o2",  "GLODAPv2.2016b.oxygen.nc", "oxygen"),
        ("glodap_no3", "GLODAPv2.2016b.NO3.nc", "NO3"),
        ("glodap_ph",  "GLODAPv2.2016b.pHtsinsitutp.nc", "pHtsinsitutp"),
    ):
        fp = gd / fn
        if fp.is_file():
            ds = nc.Dataset(str(fp))
            if "glodap_lat" not in out:
                out["glodap_lat"] = np.asarray(ds["lat"][:], dtype=np.float64)
                out["glodap_z"] = np.asarray(ds["Depth"][:], dtype=np.float64) if "Depth" in ds.variables else np.asarray(ds["depth"][:], dtype=np.float64)
            raw = np.ma.filled(ds[vn][:], np.nan).astype(np.float64)
            if raw.ndim == 4:
                raw = raw[0]
            # Handle [depth, lat, lon] vs [depth, lon, lat]
            if raw.shape[1] != out["glodap_lat"].size and raw.shape[2] == out["glodap_lat"].size:
                raw = np.transpose(raw, (0, 2, 1))
            out[key] = np.nanmean(raw, axis=-1).astype(np.float32)
            out[key + "_sfc"] = raw[0].astype(np.float32)
            ds.close()

    # 7. OC-CCI Chlorophyll & OMI/MLS TCO & LIS/OTD Flash Rate
    occ_p = obs_dir / "oc-cci" / "oc_cci_v6_chlor_a_clim_0p5deg.nc"
    if occ_p.is_file():
        ds = nc.Dataset(str(occ_p))
        out["oc_lat"] = np.asarray(ds["lat"][:], dtype=np.float64)
        out["oc_lon"] = np.mod(np.asarray(ds["lon"][:], dtype=np.float64), 360.0)
        for vk in ("chlor_a_ann", "chlor_a_clim", "chlor_a"):
            if vk in ds.variables:
                chl = np.ma.filled(ds[vk][:], np.nan).astype(np.float64)
                out["oc_chl"] = (np.nanmean(chl, axis=0) if chl.ndim == 3 else chl).astype(np.float32)
                break
        ds.close()

    omi_p = obs_dir / "omimls" / "tco_omimls_monthly_v2_oct2004_to_dec2024_1by1.nc"
    if omi_p.is_file():
        ds = nc.Dataset(str(omi_p))
        lk = "lat" if "lat" in ds.variables else "Latitude"
        ok = "lon" if "lon" in ds.variables else "Longitude"
        out["omi_lat"] = np.asarray(ds[lk][:], dtype=np.float64)
        out["omi_lon"] = np.mod(np.asarray(ds[ok][:], dtype=np.float64), 360.0)
        for vk in ("TropoO3", "tco", "TCO", "ozone", "o3"):
            if vk in ds.variables:
                arr = np.ma.filled(ds[vk][:], np.nan).astype(np.float64)
                arr = np.where((arr >= 0.0) & (arr < 600.0), arr, np.nan)
                out["omi_tco"] = (np.nanmean(arr, axis=0) if arr.ndim == 3 else arr).astype(np.float32)
                out["omi_is_tropo"] = np.array(vk == "TropoO3", dtype=bool)
                break
        ds.close()

    lis_p = obs_dir / "lis_otd_flash" / "LISOTD_HRFC_V2.3.2015.nc"
    if lis_p.is_file():
        ds = nc.Dataset(str(lis_p))
        out["lis_lat"] = np.asarray(ds["Latitude"][:], dtype=np.float64)
        out["lis_lon"] = np.mod(np.asarray(ds["Longitude"][:], dtype=np.float64), 360.0)
        fl = np.ma.filled(ds["HRFC_COM_FR"][:], np.nan).astype(np.float64)
        out["lis_fl"] = fl.astype(np.float32)
        ds.close()

    # 8. Mixed Layer Depth (de Boyer Montegut)
    mld_p = obs_dir / "mixed_layer_depth_climatology" / "mld_DT02_c1m_reg2.0.nc"
    if mld_p.is_file():
        ds = nc.Dataset(str(mld_p))
        out["mld_lat"] = np.asarray(ds["lat"][:], dtype=np.float64)
        out["mld_lon"] = np.mod(np.asarray(ds["lon"][:], dtype=np.float64), 360.0)
        mld = np.ma.filled(ds["mld"][:], np.nan).astype(np.float64)
        out["mld_ann"] = (np.nanmean(mld, axis=0) if mld.ndim == 3 else mld).astype(np.float32)
        ds.close()

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    except Exception:
        pass
    return out


def _eval_highfreq_variability(run_dir: Path, year: int, lat_a: np.ndarray) -> dict[str, Any]:
    """Compute diurnal precipitation peak/amp, Wheeler-Kiladis MJO ratio, and ETCCDI metrics."""
    res: dict[str, Any] = {}
    daily_p = run_dir / f"year_{year:04d}" / "cmip7_daily.zarr"
    if daily_p.is_dir():
        gd = zarr.open_group(str(daily_p), mode="r")
        if "pr" in gd:
            pr_d = np.asarray(gd["pr"][:], dtype=np.float64) * 86400.0  # mm/d
            res["rx1day_p99_mm"] = float(np.nanpercentile(np.nanmax(pr_d, axis=0), 99))
            res["rx1day_global_mean_mm"] = float(np.nanmean(np.nanmax(pr_d, axis=0)))
            if pr_d.shape[0] >= 5:
                # Rolling 5-day precipitation max (Rx5day)
                r5 = np.convolve(np.ones(5), [1.0], mode="valid")
                del r5
                cs = np.cumsum(np.nan_to_num(pr_d, nan=0.0), axis=0)
                rx5 = np.max(cs[4:] - np.vstack([np.zeros((1, pr_d.shape[1])), cs[:-5]]), axis=0)
                res["rx5day_p99_mm"] = float(np.nanpercentile(rx5, 99))
            dry_mask = pr_d < 1.0
            res["dry_day_frac"] = float(np.nanmean(dry_mask))
        if "tasmax" in gd and "tasmin" in gd:
            tx = np.asarray(gd["tasmax"][:], dtype=np.float64) - 273.15
            tn = np.asarray(gd["tasmin"][:], dtype=np.float64) - 273.15
            res["txx_mean_c"] = float(np.nanmean(np.nanmax(tx, axis=0)))
            res["tnn_mean_c"] = float(np.nanmean(np.nanmin(tn, axis=0)))
            res["dtr_mean_k"] = float(np.nanmean(tx - tn))
        if "rlut" in gd and pr_d.shape[0] >= 60:
            olr_d = np.asarray(gd["rlut"][:], dtype=np.float64)
            trop = np.abs(lat_a) <= 15.0
            # Regrid onto 144 lon bins for fast Wheeler-Kiladis FFT power ratio
            lon_g = zarr.open_group(str(daily_p), mode="r")["lon_cell"][:]
            _, lon_deg = _to_deg(lat_a, np.asarray(lon_g, dtype=np.float64))
            l_idx = np.clip((lon_deg[trop] / 2.5).astype(np.int64), 0, 143)
            nt = olr_d.shape[0]
            hov = np.full((nt, 144), np.nan, dtype=np.float64)
            for b in range(144):
                bm = l_idx == b
                if np.any(bm):
                    hov[:, b] = np.nanmean(olr_d[:, trop][:, bm], axis=1)
            hov = np.nan_to_num(hov - np.nanmean(hov, axis=0, keepdims=True), nan=0.0)
            spec = np.abs(np.fft.fft2(hov)) ** 2
            freqs = np.fft.fftfreq(nt, d=1.0)
            knums = np.fft.fftfreq(144, d=1.0 / 144.0)
            # Eastward MJO band: k in [1..3], period 30..90 d
            m_east = (freqs[:, None] >= 1.0 / 90.0) & (freqs[:, None] <= 1.0 / 30.0) & (knums[None, :] <= -1.0) & (knums[None, :] >= -3.0)
            m_west = (freqs[:, None] >= 1.0 / 90.0) & (freqs[:, None] <= 1.0 / 30.0) & (knums[None, :] >= 1.0) & (knums[None, :] <= 3.0)
            p_e = float(spec[m_east].mean()) if np.any(m_east) else float("nan")
            p_w = float(spec[m_west].mean()) if np.any(m_west) else float("nan")
            res["mjo_ew_ratio"] = p_e / max(p_w, 1e-12) if (np.isfinite(p_e) and np.isfinite(p_w)) else float("nan")
        if "zg500" in gd and gd["zg500"].shape[0] >= 30:
            zg = np.asarray(gd["zg500"][:], dtype=np.float64)
            ml = (np.abs(lat_a) >= 35.0) & (np.abs(lat_a) <= 65.0)
            z_ml = zg[:, ml]
            z_ml = z_ml - np.nanmean(z_ml, axis=0, keepdims=True)
            res["storm_track_zg500_std_m"] = float(np.nanmean(np.nanstd(z_ml, axis=0)))

    hf_p = run_dir / f"year_{year:04d}" / "highfreq.zarr"
    if hf_p.is_dir():
        gh = zarr.open_group(str(hf_p), mode="r")
        if "precip_mm_day" in gh and "time" in gh:
            t_d = np.asarray(gh["time"][:], dtype=np.float64)
            n_h = min(t_d.size, 24 * 60)
            pr_h = np.asarray(gh["precip_mm_day"][:n_h], dtype=np.float64)
            utc_h = np.mod(t_d[:n_h] * 24.0, 24.0)
            lon_c = np.asarray(gh["lon_cell"][:], dtype=np.float64)
            _, lon_deg = _to_deg(lat_a, lon_c)
            trop = np.abs(lat_a) <= 20.0
            bins_p = np.zeros(24, dtype=np.float64)
            bins_c = np.zeros(24, dtype=np.float64)
            for ti in range(n_h):
                lst = np.mod(utc_h[ti] + lon_deg[trop] / 15.0, 24.0).astype(np.int64) % 24
                np.add.at(bins_p, lst, np.nan_to_num(pr_h[ti, trop], nan=0.0))
                np.add.at(bins_c, lst, 1.0)
            diurnal = np.where(bins_c > 0, bins_p / np.maximum(bins_c, 1.0), 0.0)
            res["diurnal_trop_peak_lst_h"] = float(np.argmax(diurnal))
            res["diurnal_trop_amp_mmd"] = float(diurnal.max() - diurnal.min())
    return res


def _plot_overview(out_png: Path, label: str, year: int, payload: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    fig.suptitle(f"{label} (Year {year:04d}) — CMIP7 Institutional 8-Realm Overview", fontsize=14, fontweight="bold")

    # Panel 1: Zonal-mean CRE & TOA fluxes
    ax = axes[0, 0]
    if "zonal_rad" in payload:
        zr = payload["zonal_rad"]
        ax.plot(zr["lat"], zr["asr_mod"], color="#d95f02", lw=1.8, label="ASR mod")
        ax.plot(zr["lat"], zr["asr_obs"], color="#d95f02", lw=1.2, ls="--", label="ASR CERES")
        ax.plot(zr["lat"], zr["olr_mod"], color="#1b9e77", lw=1.8, label="OLR mod")
        ax.plot(zr["lat"], zr["olr_obs"], color="#1b9e77", lw=1.2, ls="--", label="OLR CERES")
    ax.set_title("Zonal-Mean ASR & OLR (W/m²)")
    ax.set_xlabel("Latitude (°)")
    ax.set_xlim(-90, 90)
    ax.legend(ncol=2, fontsize=8, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.5)

    # Panel 2: Cloud Vertical Structure (Sc decks bar chart)
    ax = axes[0, 1]
    decks = payload.get("sc_decks", {})
    if decks:
        names = list(decks.keys())
        x = np.arange(len(names))
        m_v = [decks[n].get("cll_mod", np.nan) for n in names]
        o_v = [decks[n].get("cll_obs", np.nan) for n in names]
        ax.bar(x - 0.18, m_v, 0.35, color="#377eb8", label="Model CLL")
        ax.bar(x + 0.18, o_v, 0.35, color="#999999", label="CALIPSO CLL")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, fontsize=8)
        ax.legend(fontsize=8, framealpha=0.92)
    ax.set_title("Subtropical Stratocumulus CLL (%)")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # Panel 3: 3D Atmos Zonal T(lat, p) bias or profile
    ax = axes[0, 2]
    if "atmos_sec" in payload:
        asec = payload["atmos_sec"]
        cf = ax.contourf(asec["lat"], asec["plev_hpa"], asec["ta_mod"] - 273.15, levels=15, cmap="RdYlBu_r")
        fig.colorbar(cf, ax=ax, label="°C")
        ax.invert_yaxis()
        ax.set_yscale("log")
        ax.set_ylim(1000, 1)
    ax.set_title("Zonal-Mean Air Temperature (°C)")
    ax.set_xlabel("Latitude (°)")
    ax.set_ylabel("Pressure (hPa)")

    # Panel 4: 3D Ocean Zonal T bias vs WOA23
    ax = axes[1, 0]
    if "ocn_t_sec" in payload:
        osec = payload["ocn_t_sec"]
        cf = ax.contourf(osec["lat"], osec["z_m"], osec["bias"], levels=np.linspace(-4, 4, 17), cmap="RdBu_r", extend="both")
        fig.colorbar(cf, ax=ax, label="K")
        ax.invert_yaxis()
        ax.set_ylim(4500, 0)
    ax.set_title("Ocean θ Bias vs WOA23 (K)")
    ax.set_xlabel("Latitude (°)")
    ax.set_ylabel("Depth (m)")

    # Panel 5: 3D Ocean Zonal O2 bias vs GLODAPv2
    ax = axes[1, 1]
    if "ocn_o2_sec" in payload:
        bsec = payload["ocn_o2_sec"]
        cf = ax.contourf(bsec["lat"], bsec["z_m"], bsec["bias"], levels=np.linspace(-80, 80, 17), cmap="BrBG", extend="both")
        fig.colorbar(cf, ax=ax, label="mmol m⁻³")
        ax.invert_yaxis()
        ax.set_ylim(4500, 0)
    ax.set_title("Ocean O₂ Bias vs GLODAPv2")
    ax.set_xlabel("Latitude (°)")
    ax.set_ylabel("Depth (m)")

    # Panel 6: Normalized Scorecard Summary
    ax = axes[1, 2]
    sc_items = payload.get("scorecard_bar", {})
    if sc_items:
        ks = list(sc_items.keys())
        vs = [sc_items[k] for k in ks]
        cols = ["#2ca02c" if abs(v) <= 1.0 else "#ff7f0e" if abs(v) <= 2.0 else "#d62728" for v in vs]
        y = np.arange(len(ks))
        ax.barh(y, vs, color=cols)
        ax.set_yticks(y)
        ax.set_yticklabels(ks, fontsize=8)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.axvline(1.0, color="gray", ls="--", lw=0.8)
        ax.axvline(-1.0, color="gray", ls="--", lw=0.8)
    ax.set_title("Key Bias / Target Ratio (Green |x|≤1)")
    ax.set_xlabel("Normalized Error")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="AOBA Institutional 8-Realm CMIP7 Evaluation Suite")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--obs-dir", type=Path, default=Path("/S/data00/G5012/c0558/aoba_data"))
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--label", type=str, default="AOBA")
    args = parser.parse_args()

    y_dir = args.run_dir / f"year_{args.year:04d}"
    mpath = y_dir / "monthly.zarr"
    cpath = y_dir / "cmip7_monthly.zarr"
    if not mpath.is_dir():
        raise FileNotFoundError(f"Missing {mpath}")
    gm = zarr.open_group(str(mpath), mode="r")
    gc = zarr.open_group(str(cpath), mode="r") if cpath.is_dir() else None
    obs = _load_or_build_obs_cache(args.obs_dir)

    lat_a, lon_a = _to_deg(np.asarray(gm["lat_cell"][:]), np.asarray(gm["lon_cell"][:]))
    has_ogcm = ("lat_cell_ocn" in gm) and ("ocn_h_bl" in gm)
    keep_m = _dedup_last_n(gm["temp"].shape[0], np.asarray(gm["time"][:]) if "time" in gm else None, 12)
    keep_c = _dedup_last_n(gc["tas"].shape[0], np.asarray(gc["time"][:]) if (gc is not None and "time" in gc) else None, 12) if (gc is not None and "tas" in gc) else None

    land_a = (np.nanmax(np.asarray(gm["lai"][:])[keep_m], axis=0) > 1e-4) if "lai" in gm else np.zeros(lat_a.size, dtype=bool)
    if has_ogcm:
        lat_o, lon_o = _to_deg(np.asarray(gm["lat_cell_ocn"][:]), np.asarray(gm["lon_cell_ocn"][:]))
        wet_o = np.nanmax(np.asarray(gm["ocn_h_bl"][:])[keep_m], axis=0) > 0.1
    else:
        lat_o, lon_o = lat_a, lon_a
        wet_o = (np.asarray(gm["surf_type"][:]) == 0) if "surf_type" in gm else (~land_a)
    fx_p = args.run_dir / "cmip7_fx.zarr"
    mz_p = args.run_dir / "mesh.zarr"
    if fx_p.is_dir():
        gfx = zarr.open_group(str(fx_p), mode="r")
        area_w_a = np.asarray(gfx["areacella"][:], dtype=np.float64) if "areacella" in gfx else None
    else:
        area_w_a = None
    if area_w_a is None and mz_p.is_dir():
        gmz = zarr.open_group(str(mz_p), mode="r")
        area_w_a = np.asarray(gmz["area_cell"][:], dtype=np.float64) if "area_cell" in gmz else None
    if area_w_a is None:
        area_w_a = np.asarray(gm["area_cell"][:], dtype=np.float64) if "area_cell" in gm else np.ones(lat_a.size, dtype=np.float64)

    def _gm_mean(k: str) -> np.ndarray | None:
        return np.nanmean(np.asarray(gm[k][:])[keep_m], axis=0).astype(np.float64) if k in gm else None

    def _gc_mean(k: str) -> np.ndarray | None:
        return np.nanmean(np.asarray(gc[k][:])[keep_c], axis=0).astype(np.float64) if (gc is not None and keep_c is not None and k in gc) else None

    summary: dict[str, Any] = {"label": args.label, "year": int(args.year), "realms": {}}
    plot_payload: dict[str, Any] = {}

    # Realm 1: Radiation, Clear-Sky & CRE
    r1: dict[str, Any] = {}
    asr_a = _gm_mean("asr")
    olr_a = _gm_mean("olr")
    if asr_a is not None and olr_a is not None and "cer_asr" in obs:
        asr_g = _regrid_nn(lat_a, lon_a, asr_a, obs["cer_lat"], obs["cer_lon"])
        olr_g = _regrid_nn(lat_a, lon_a, olr_a, obs["cer_lat"], obs["cer_lon"])
        r1["ASR"] = _area_stats(asr_g, obs["cer_asr"], obs["cer_lat"])
        r1["OLR"] = _area_stats(olr_g, obs["cer_olr"], obs["cer_lat"])
        r1["NetTOA_wm2"] = float(((asr_a - olr_a) * area_w_a).sum() / area_w_a.sum())
        lat_bins = np.linspace(-90, 90, 37)
        lat_mid = 0.5 * (lat_bins[:-1] + lat_bins[1:])
        am, ao, om, oo = [], [], [], []
        for i in range(36):
            mm = (lat_a >= lat_bins[i]) & (lat_a < lat_bins[i + 1])
            mo = (obs["cer_lat"] >= lat_bins[i]) & (obs["cer_lat"] < lat_bins[i + 1])
            am.append(float(np.nanmean(asr_a[mm])) if np.any(mm) else np.nan)
            om.append(float(np.nanmean(olr_a[mm])) if np.any(mm) else np.nan)
            ao.append(float(np.nanmean(obs["cer_asr"][mo])) if np.any(mo) else np.nan)
            oo.append(float(np.nanmean(obs["cer_olr"][mo])) if np.any(mo) else np.nan)
        plot_payload["zonal_rad"] = {"lat": lat_mid, "asr_mod": am, "asr_obs": ao, "olr_mod": om, "olr_obs": oo}
    rsut = _gc_mean("rsut")
    rlut = _gc_mean("rlut")
    rsutcs = _gc_mean("rsutcs")
    rlutcs = _gc_mean("rlutcs")
    if rsutcs is not None and rsut is not None and "cer_swcre" in obs:
        swcre_g = _regrid_nn(lat_a, lon_a, rsutcs - rsut, obs["cer_lat"], obs["cer_lon"])
        r1["SWCRE"] = _area_stats(swcre_g, obs["cer_swcre"], obs["cer_lat"])
    if rlutcs is not None and rlut is not None and "cer_lwcre" in obs:
        lwcre_g = _regrid_nn(lat_a, lon_a, rlutcs - rlut, obs["cer_lat"], obs["cer_lon"])
        r1["LWCRE"] = _area_stats(lwcre_g, obs["cer_lwcre"], obs["cer_lat"])
    for k_wp, mult in (("lwp", 1000.0), ("iwp", 1000.0)):
        arr = _gm_mean(k_wp)
        if arr is not None:
            r1[f"{k_wp.upper()}_gm2"] = float((arr * mult * area_w_a).sum() / area_w_a.sum())
    summary["realms"]["radiation_cre"] = r1

    # Realm 2: Clouds & 5 Subtropical Sc Decks
    r2: dict[str, Any] = {}
    cll_a = _gm_mean("cll")
    clm_a = _gm_mean("clm")
    clh_a = _gm_mean("clh")
    clt_a = _gm_mean("clt")
    if "cal_lat" in obs:
        for nm, arr, ok in (("CLL", cll_a, "cal_cll"), ("CLM", clm_a, "cal_clm"), ("CLH", clh_a, "cal_clh"), ("CLT", clt_a, "cal_clt")):
            if arr is not None and ok in obs:
                g = _regrid_nn(lat_a, lon_a, arr, obs["cal_lat"], obs["cal_lon"])
                r2[nm] = _area_stats(g, obs[ok], obs["cal_lat"])
    decks: dict[str, dict[str, float]] = {}
    if cll_a is not None:
        all_m = np.ones(lat_a.size, dtype=bool)
        for dname, box in SC_DECK_BOXES.items():
            dm = {"cll_mod": _box_mean_unstruct(cll_a, lat_a, lon_a, all_m & (~land_a), box)}
            if "cal_cll" in obs and "cal_lat" in obs:
                la0, la1, lo0, lo1 = box
                lm = (obs["cal_lat"] >= la0) & (obs["cal_lat"] <= la1)
                om = (obs["cal_lon"] >= lo0) & (obs["cal_lon"] <= lo1)
                sub = obs["cal_cll"][np.ix_(lm, om)]
                dm["cll_obs"] = float(np.nanmean(sub)) if sub.size else float("nan")
            decks[dname] = dm
    r2["sc_decks"] = decks
    # Satellite-consistent COSP2 comparisons (CALIPSO phase/opacity & MODIS LWP/IWP)
    if gc is not None and "cltcalipso" in gc and "cal_lat" in obs:
        cosp_res: dict[str, Any] = {}
        for ck, ok in (
            ("cllcalipso", "cal_cll"), ("clmcalipso", "cal_clm"), ("clhcalipso", "cal_clh"), ("cltcalipso", "cal_clt"),
            ("cllcalipso_liq", "cal_cllcalipso_liq"), ("cllcalipso_ice", "cal_cllcalipso_ice"),
            ("cltcalipso_liq", "cal_cltcalipso_liq"), ("cltcalipso_ice", "cal_cltcalipso_ice"),
            ("cltcalipso_opaque", "cal_cltcalipso_opaque"), ("cltcalipso_thin", "cal_cltcalipso_thin"),
        ):
            cm = _gc_mean(ck)
            if cm is not None and ok in obs:
                cg = _regrid_nn(lat_a, lon_a, cm, obs["cal_lat"], obs["cal_lon"])
                cosp_res[ck] = _area_stats(cg, obs[ok], obs["cal_lat"])
        # Southern Ocean (50-70S) supercooled liquid fraction diagnostic
        so_m = (lat_a >= -70.0) & (lat_a <= -50.0) & (~land_a)
        so_liq_m = _gc_mean("cllcalipso_liq")
        so_ice_m = _gc_mean("cllcalipso_ice")
        if so_liq_m is not None and so_ice_m is not None and np.any(so_m):
            lm_v = float(np.nanmean(so_liq_m[so_m]))
            im_v = float(np.nanmean(so_ice_m[so_m]))
            cosp_res["SO_cll_liq_mod"] = lm_v
            cosp_res["SO_cll_ice_mod"] = im_v
            cosp_res["SO_liq_frac_mod"] = lm_v / max(lm_v + im_v, 1.0e-6)
        if "cal_cllcalipso_liq" in obs and "cal_cllcalipso_ice" in obs:
            so_o = (obs["cal_lat"] >= -70.0) & (obs["cal_lat"] <= -50.0)
            lo_v = float(np.nanmean(obs["cal_cllcalipso_liq"][so_o]))
            io_v = float(np.nanmean(obs["cal_cllcalipso_ice"][so_o]))
            cosp_res["SO_cll_liq_obs"] = lo_v
            cosp_res["SO_cll_ice_obs"] = io_v
            cosp_res["SO_liq_frac_obs"] = lo_v / max(lo_v + io_v, 1.0e-6)
        for mk, mult in (("lwp_modis", 1000.0), ("iwp_modis", 1000.0), ("tau_modis", 1.0), ("cltcloudsat", 1.0)):
            mv = _gc_mean(mk)
            if mv is not None:
                cosp_res[f"{mk}_mean"] = float(np.nansum(mv * mult * area_w_a) / np.maximum(np.nansum(np.where(np.isfinite(mv), area_w_a, 0.0)), 1e-12))
        r2["cosp2"] = cosp_res
    plot_payload["sc_decks"] = decks
    summary["realms"]["clouds"] = r2

    # Realm 3: 3D Atmosphere & Middle Atmosphere
    r3: dict[str, Any] = {}
    psl_a = _gc_mean("psl")
    if psl_a is not None and "cr20_psl" in obs:
        r3["PSL_hPa"] = _area_stats(_regrid_nn(lat_a, lon_a, psl_a, obs["cr20_lat"], obs["cr20_lon"]), obs["cr20_psl"], obs["cr20_lat"])
    prw_a = _gm_mean("prw")
    if prw_a is not None and "cr20_prw" in obs:
        r3["PRW_kgm2"] = _area_stats(_regrid_nn(lat_a, lon_a, prw_a, obs["cr20_lat"], obs["cr20_lon"]), obs["cr20_prw"], obs["cr20_lat"])
    if gc is not None and "ta" in gc and "plev" in gc:
        plev = np.asarray(gc["plev"][:], dtype=np.float64)
        ta3 = _gc_mean("ta")
        lat_bins = np.linspace(-90, 90, 37)
        lat_mid = 0.5 * (lat_bins[:-1] + lat_bins[1:])
        ta_zm = np.full((plev.size, 36), np.nan, dtype=np.float64)
        for i in range(36):
            mm = (lat_a >= lat_bins[i]) & (lat_a < lat_bins[i + 1])
            if np.any(mm):
                ta_zm[:, i] = np.nanmean(ta3[:, mm], axis=1)
        plot_payload["atmos_sec"] = {"lat": lat_mid, "plev_hpa": plev * 0.01, "ta_mod": ta_zm}
        # Tropopause (100 hPa) & stratopause (1 hPa) global mean T
        for phpa in (100, 10, 1):
            kp = int(np.argmin(np.abs(plev * 0.01 - phpa)))
            r3[f"T_{phpa}hPa_K"] = float(np.nanmean(ta_zm[kp]))
    summary["realms"]["atmosphere_3d"] = r3

    # Realm 4: 3D Ocean Hydrography, Transports & Cryosphere
    r4: dict[str, Any] = {}
    if "ocn_temp" in gm and "nz_ocn" in gm:
        zo = np.abs(np.asarray(gm["nz_ocn"][:], dtype=np.float64))
        t3 = np.nanmean(np.asarray(gm["ocn_temp"][:])[keep_m], axis=0).astype(np.float64)
        if np.nanmean(t3[0, wet_o]) > 150.0:
            t3 = t3 - 273.15
        if "woa_t" in obs and "woa_lat" in obs:
            wl = obs["woa_lat"]
            wz = obs["woa_z"]
            t_zm = np.full((zo.size, 36), np.nan)
            lat_bins = np.linspace(-90, 90, 37)
            lat_mid = 0.5 * (lat_bins[:-1] + lat_bins[1:])
            for i in range(36):
                mm = wet_o & (lat_o >= lat_bins[i]) & (lat_o < lat_bins[i + 1])
                if np.any(mm):
                    t_zm[:, i] = np.nanmean(t3[:, mm], axis=1)
            obs_t_i = np.full_like(t_zm, np.nan)
            for k in range(zo.size):
                jz = int(np.argmin(np.abs(wz - zo[k])))
                obs_t_i[k] = np.interp(lat_mid, wl, obs["woa_t"][jz])
            bias_t = t_zm - obs_t_i
            r4["ocean_3d_T_bias_mean_K"] = float(np.nanmean(bias_t))
            r4["ocean_3d_T_rmse_K"] = float(np.sqrt(np.nanmean(bias_t ** 2)))
            plot_payload["ocn_t_sec"] = {"lat": lat_mid, "z_m": zo, "bias": bias_t}
    if gc is not None and "msftmz_atl" in gc and "lat_moc" in gc:
        lmoc = np.asarray(gc["lat_moc"][:], dtype=np.float64)
        amoc = np.nanmean(np.asarray(gc["msftmz_atl"][:])[keep_c], axis=0)
        j26 = int(np.argmin(np.abs(lmoc - 26.5)))
        if amoc.ndim == 2 and amoc.shape[1] == lmoc.size:
            r4["AMOC_26p5N_Sv"] = float(np.nanmax(amoc[:, j26]))
        elif amoc.ndim == 2 and amoc.shape[0] == lmoc.size:
            r4["AMOC_26p5N_Sv"] = float(np.nanmax(amoc[j26, :]))
        else:
            r4["AMOC_26p5N_Sv"] = float(np.nanmax(amoc))
        r4["AMOC_max_Sv"] = float(np.nanmax(amoc))
        if "oht_atl" in gc:
            oa = np.nanmean(np.asarray(gc["oht_atl"][:])[keep_c], axis=0)
            r4["OHT_atl_24N_PW"] = float(oa[int(np.argmin(np.abs(lmoc - 24.0)))])
        if "oht_glob" in gc:
            og = np.nanmean(np.asarray(gc["oht_glob"][:])[keep_c], axis=0)
            r4["OHT_glob_16N_PW"] = float(og[int(np.argmin(np.abs(lmoc - 16.0)))])
            r4["OHT_glob_20S_PW"] = float(og[int(np.argmin(np.abs(lmoc + 20.0)))])
    if gc is not None and "sithick" in gc and "siconc" in gc:
        sit = np.nanmean(np.asarray(gc["sithick"][:])[keep_c], axis=0)
        sic = np.nanmean(np.asarray(gc["siconc"][:])[keep_c], axis=0)
        r4["NH_sithick_mean_m"] = float(np.nanmean(sit[(lat_o > 60) & (sic > 15)])) if np.any((lat_o > 60) & (sic > 15)) else float("nan")
        r4["SH_sithick_mean_m"] = float(np.nanmean(sit[(lat_o < -55) & (sic > 15)])) if np.any((lat_o < -55) & (sic > 15)) else float("nan")
    summary["realms"]["ocean_cryosphere"] = r4

    # Realm 5: 3D Marine Biogeochemistry
    r5: dict[str, Any] = {}
    if gc is not None and "o2" in gc and "glodap_o2" in obs:
        zo = np.abs(np.asarray(gc["lev"][:], dtype=np.float64))
        o2_3 = _gc_mean("o2") * 1000.0  # mol m^-3 -> mmol m^-3
        lat_bins = np.linspace(-90, 90, 37)
        lat_mid = 0.5 * (lat_bins[:-1] + lat_bins[1:])
        o2_zm = np.full((zo.size, 36), np.nan)
        for i in range(36):
            mm = wet_o & (lat_o >= lat_bins[i]) & (lat_o < lat_bins[i + 1])
            if np.any(mm):
                o2_zm[:, i] = np.nanmean(o2_3[:, mm], axis=1)
        obs_o2_i = np.full_like(o2_zm, np.nan)
        for k in range(zo.size):
            jz = int(np.argmin(np.abs(obs["glodap_z"] - zo[k])))
            obs_o2_i[k] = np.interp(lat_mid, obs["glodap_lat"], obs["glodap_o2"][jz])
        bias_o2 = o2_zm - obs_o2_i
        r5["O2_3d_bias_mmol_m3"] = float(np.nanmean(bias_o2))
        r5["O2_3d_rmse_mmol_m3"] = float(np.sqrt(np.nanmean(bias_o2 ** 2)))
        valid_o2 = np.isfinite(o2_3) & (o2_3 > 0.0)
        r5["OMZ_hypoxic_frac_lt60"] = float((o2_3[valid_o2] < 60.0).mean()) if np.any(valid_o2) else float("nan")
        plot_payload["ocn_o2_sec"] = {"lat": lat_mid, "z_m": zo, "bias": bias_o2}
    if gc is not None and "no3" in gc:
        n3 = _gc_mean("no3") * 1000.0
        r5["NO3_sfc_mean_mmol_m3"] = float(np.nanmean(n3[0, wet_o]))
    if gc is not None and "spco2" in gc:
        sp = _gc_mean("spco2") / 0.101325
        r5["spCO2_mean_uatm"] = float(np.nanmean(sp[wet_o]))
    if gc is not None and "ph" in gc:
        ph = _gc_mean("ph")
        r5["pH_sfc_mean"] = float(np.nanmean(ph[wet_o]))
    if gc is not None and "chl" in gc and "oc_chl" in obs:
        chl_s = _gc_mean("chl")[0] * 1.0e6  # kg m^-3 -> mg m^-3
        r5["Chl_sfc_mod_mgm3"] = float(np.nanmean(chl_s[wet_o]))
    summary["realms"]["marine_bgc"] = r5

    # Realm 6: 11-Biome Terrestrial Biosphere
    r6: dict[str, Any] = {"biomes": {}}
    lai_a = _gm_mean("lai")
    gpp_a = _gm_mean("gpp")
    hcan_a = _gm_mean("h_canopy")
    fevg_a = _gm_mean("f_evg")
    fc4_a = _gm_mean("f_c4")
    cveg_a = _gm_mean("c_veg")
    csoil_a = _gm_mean("c_soil")
    for bname, box in BIOME_BOXES.items():
        bd: dict[str, float] = {}
        for kn, arr in (("LAI", lai_a), ("GPP_umol", gpp_a), ("h_can_m", hcan_a), ("f_evg", fevg_a), ("f_c4", fc4_a), ("cVeg", cveg_a), ("cSoil", csoil_a)):
            if arr is not None:
                bd[kn] = _box_mean_unstruct(arr, lat_a, lon_a, land_a, box)
        r6["biomes"][bname] = bd
    summary["realms"]["biosphere_11biome"] = r6

    # Realm 7: Chemistry, Aerosols & Lightning
    r7: dict[str, Any] = {}
    fl_a = _gm_mean("flash_tot_rate")
    if fl_a is not None:
        r7["lightning_fl_s"] = float(np.nansum(fl_a * (4.0 * math.pi * (6.371e6 ** 2) / lat_a.size)))
        l_m = float(np.nanmean(fl_a[land_a])) if np.any(land_a) else float("nan")
        o_m = float(np.nanmean(fl_a[~land_a])) if np.any(~land_a) else float("nan")
        r7["lightning_land_ocean_ratio"] = l_m / max(o_m, 1e-18) if (np.isfinite(l_m) and np.isfinite(o_m)) else float("nan")
    tco_a = _gm_mean("o3_tco_du")
    if tco_a is not None and "omi_tco" in obs:
        if bool(obs.get("omi_is_tropo", False)):
            r7["TCO_DU_mod_mean"] = float(np.nansum(tco_a * area_w_a) / area_w_a.sum())
            r7["TropoO3_DU_obs_mean"] = float(np.nanmean(obs["omi_tco"]))
        else:
            r7["TCO_DU"] = _area_stats(_regrid_nn(lat_a, lon_a, tco_a, obs["omi_lat"], obs["omi_lon"]), obs["omi_tco"], obs["omi_lat"])
    summary["realms"]["chem_aerosol_lightning"] = r7

    # Realm 8: High-Frequency Variability & Extremes
    summary["realms"]["variability_extremes"] = _eval_highfreq_variability(args.run_dir, args.year, lat_a)

    # Compact normalized scorecard bars (bias / tolerance)
    sc_bar: dict[str, float] = {}
    if "ASR" in r1:
        sc_bar["ASR (±3)"] = r1["ASR"]["bias"] / 3.0
    if "OLR" in r1:
        sc_bar["OLR (±3)"] = r1["OLR"]["bias"] / 3.0
    if "SWCRE" in r1:
        sc_bar["SWCRE (±5)"] = r1["SWCRE"]["bias"] / 5.0
    if "LWCRE" in r1:
        sc_bar["LWCRE (±4)"] = r1["LWCRE"]["bias"] / 4.0
    if "CLT" in r2:
        sc_bar["CLT (±5%)"] = r2["CLT"]["bias"] / 5.0
    if "CLL" in r2:
        sc_bar["CLL (±5%)"] = r2["CLL"]["bias"] / 5.0
    if "AMOC_26p5N_Sv" in r4:
        sc_bar["AMOC (±2Sv)"] = (r4["AMOC_26p5N_Sv"] - 16.0) / 2.0
    if "OHT_atl_24N_PW" in r4:
        sc_bar["AtlOHT (±0.2)"] = (r4["OHT_atl_24N_PW"] - 1.15) / 0.20
    if "ocean_3d_T_bias_mean_K" in r4:
        sc_bar["Ocn3D_T (±0.5K)"] = r4["ocean_3d_T_bias_mean_K"] / 0.5
    if "O2_3d_bias_mmol_m3" in r5:
        sc_bar["Ocn_O2 (±20)"] = r5["O2_3d_bias_mmol_m3"] / 20.0
    if "lightning_fl_s" in r7:
        sc_bar["Light (±10)"] = (r7["lightning_fl_s"] - 44.0) / 10.0
    plot_payload["scorecard_bar"] = sc_bar
    summary["scorecard_norm"] = sc_bar

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_p = args.out_prefix.with_suffix(".json")
    png_p = Path(str(args.out_prefix) + "_inst_overview.png")
    json_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    try:
        _plot_overview(png_p, args.label, args.year, plot_payload)
    except ModuleNotFoundError as exc:
        print(f"Skipping PNG plot ({exc}); run locally with matplotlib if needed.")

    print(f"=== Institutional 8-Realm Audit: {args.label} (Y{args.year:04d}) ===")
    for rk, rv in summary["realms"].items():
        if rk == "biosphere_11biome":
            print(f"  [{rk}]")
            for bn, bv in rv["biomes"].items():
                print(f"    {bn:11s}: LAI={bv.get('LAI', float('nan')):4.2f} H={bv.get('h_can_m', float('nan')):4.1f}m f_evg={bv.get('f_evg', float('nan')):4.2f} f_c4={bv.get('f_c4', float('nan')):4.2f} GPP={bv.get('GPP_umol', float('nan')):4.2f}")
        else:
            print(f"  [{rk}] {json.dumps(rv)}")
    print(f"Saved -> {json_p} & {png_p}")


if __name__ == "__main__":
    main()
