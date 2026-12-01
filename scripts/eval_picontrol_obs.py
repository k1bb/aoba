#!/usr/bin/env python3
"""Comprehensive piControl observational benchmark & diagnostic map suite.

Compares an AOBA run's `monthly.zarr` (12 months, starting from start_date)
against observational climatologies in `/S/data00/G5012/c0558/aoba_data`
(or a user-specified `--obs-dir`):
  - SST: ERSSTv5 (1854-1900 pre-industrial climatology)
  - Sea Ice: HadISST1 ICE (1870-1900 pre-industrial monthly NH/SH area & maps)
  - Precipitation: GPCP v2.3 monthly climatology
  - TOA Radiation & Clouds: CERES-EBAF Ed4.2.1 (ASR, OLR, NetTOA, CLT)
  - Vegetation: Regional LAI, Canopy Height, f_evg, f_C4, GPP, VegC
  - Ocean Dynamics: Equatorial Pacific 0-300 m T(z), Warm Pool, Nino3, |tau_x|,
    EP u250 Walker return flow, Southern Ocean 50-70S ASR/SST/HBL, OHT.
"""

from __future__ import annotations

import argparse
import gzip
import os
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.spatial import cKDTree
import zarr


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
    """Nearest-neighbor spherical regrid from unstructured cells [..., N] to [..., nlat, nlon]."""
    if valid_mask is not None:
        src_lat = lat_deg[valid_mask]
        src_lon = lon_deg[valid_mask]
        src_val = data[..., valid_mask]
    else:
        src_lat, src_lon, src_val = lat_deg, lon_deg, data
    tree = cKDTree(_latlon_to_xyz(src_lat, src_lon))
    lon2d, lat2d = np.meshgrid(np.mod(tgt_lon, 360.0), tgt_lat)
    _, idx = tree.query(_latlon_to_xyz(lat2d.ravel(), lon2d.ravel()), k=1)
    out = src_val[..., idx].reshape(data.shape[:-1] + lat2d.shape)
    return out


def _area_weighted_stats(mod: np.ndarray, obs: np.ndarray, lat_deg: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mod_mean, obs_mean, bias, rmse) on 2D [nlat, nlon] grids with cos(lat) weights."""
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
    """Load ERSSTv5 1854-1900 monthly climatology [12, nlat, nlon] in degC."""
    ds = nc.Dataset(os.path.join(obs_dir, "ersst/sst.mnmean.nc"))
    lat = np.asarray(ds["lat"][:], dtype=np.float64)
    lon = np.asarray(ds["lon"][:], dtype=np.float64)
    # 1854-01 to 1900-12 = 47 years = 564 months
    n_pi = min(47 * 12, ds["sst"].shape[0] - (ds["sst"].shape[0] % 12))
    sst_raw = np.ma.filled(ds["sst"][:n_pi], np.nan).astype(np.float64)
    ds.close()
    clim = np.nanmean(sst_raw.reshape(-1, 12, len(lat), len(lon)), axis=0)
    return lat, lon, clim


def load_gpcp(obs_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load GPCP monthly climatology [12, nlat, nlon] in mm/day."""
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
    """Load CERES-EBAF monthly climatology (Jan..Dec) for ASR, OLR, NetTOA, CLT."""
    ds = nc.Dataset(os.path.join(obs_dir, "ceres_ebaf/CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202609.nc"))
    lat = np.asarray(ds["lat"][:], dtype=np.float64)
    lon = np.asarray(ds["lon"][:], dtype=np.float64)
    # Starts 2000-03 -> skip first 10 months to start at 2001-01
    n_tot = ds["toa_lw_all_mon"].shape[0]
    n_full = ((n_tot - 10) // 12) * 12
    sl = slice(10, 10 + n_full)
    sol = np.ma.filled(ds["solar_mon"][sl], np.nan).astype(np.float64)
    sw = np.ma.filled(ds["toa_sw_all_mon"][sl], np.nan).astype(np.float64)
    lw = np.ma.filled(ds["toa_lw_all_mon"][sl], np.nan).astype(np.float64)
    clt = np.ma.filled(ds["cldarea_total_daynight_mon"][sl], np.nan).astype(np.float64)
    ds.close()
    asr = sol - sw
    net = asr - lw
    out = {
        "asr": np.nanmean(asr.reshape(-1, 12, len(lat), len(lon)), axis=0),
        "olr": np.nanmean(lw.reshape(-1, 12, len(lat), len(lon)), axis=0),
        "net": np.nanmean(net.reshape(-1, 12, len(lat), len(lon)), axis=0),
        "clt": np.nanmean(clt.reshape(-1, 12, len(lat), len(lon)), axis=0),
    }
    return lat, lon, out


def load_hadisst_ice_pi(obs_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse HadISST1_ICE_1870-1900.txt.gz -> lat, lon, clim [12, 180, 360] (0-1), nh_area[12], sh_area[12] [Mkm2]."""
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
                # Fixed-width 6-char integers
                vals = [int(line[6 * c : 6 * (c + 1)]) for c in range(360)]
                grid[r] = vals
            valid = (grid >= 0) & (grid <= 100)
            sums[mon, valid] += grid[valid] / 100.0
            cnts[mon, valid] += 1.0
    clim = np.where(cnts > 0, sums / np.maximum(cnts, 1.0), np.nan)
    # Sort lon to 0..360
    order = np.argsort(lon360)
    lon360 = lon360[order]
    clim = clim[:, :, order]
    # Area of 1x1 deg cell in km^2
    R_km = 6371.0
    dlat = np.deg2rad(1.0)
    dlon = np.deg2rad(1.0)
    cell_area_km2 = (R_km ** 2) * dlat * dlon * np.cos(np.deg2rad(lat))[:, None]
    nh_area = np.nansum(clim[:, lat > 0, :] * cell_area_km2[lat > 0, :], axis=(1, 2)) / 1e6
    sh_area = np.nansum(clim[:, lat < 0, :] * cell_area_km2[lat < 0, :], axis=(1, 2)) / 1e6
    return lat, lon360, clim, nh_area, sh_area


def _align_model_months(n_mon: int, start_month: int = 3) -> np.ndarray:
    """Return index mapping [0..11] -> calendar month 0=Jan..11=Dec for AOBA monthly.zarr.

    AOBA piControl starts on 2000-03-20, so monthly index 0 is roughly Apr (month 3, 0-based)
    or Mar/Apr. We infer calendar month from the first month's NH/SH temperature or default to Mar-20 start
    (m0=Apr=3 -> roll by +3 so index 0 is Jan).
    """
    return (np.arange(n_mon) + start_month) % 12


def evaluate_run(
    run_dir: str,
    year: int,
    obs_dir: str,
    out_png: str | None = None,
    out_npz: str | None = None,
    label: str = "AOBA",
) -> None:
    mpath = os.path.join(run_dir, f"year_{year:04d}", "monthly.zarr")
    g = zarr.open_group(mpath, mode="r")

    lat_a, lon_a = _to_deg(np.asarray(g["lat_cell"][:]), np.asarray(g["lon_cell"][:]))
    lat_o, lon_o = _to_deg(np.asarray(g["lat_cell_ocn"][:]), np.asarray(g["lon_cell_ocn"][:]))
    R = 6.371e6
    area_a = np.full(len(lat_a), 4.0 * np.pi * R * R / len(lat_a))
    area_o = np.full(len(lat_o), 4.0 * np.pi * R * R / len(lat_o))
    zo = np.abs(np.asarray(g["nz_ocn"][:]))

    # Infer calendar month alignment from NH 30-60N surface temp peak (July = month 6)
    T_atm = np.asarray(g["temp"][:])  # [T, nz, N_a]
    t_sfc = T_atm[:, 0, :]
    nh_mid = (lat_a >= 30) & (lat_a <= 60)
    nh_t_mon = np.nanmean(t_sfc[:, nh_mid], axis=1)
    peak_idx = int(np.argmax(nh_t_mon))
    # Map model index k -> calendar month (0=Jan..11=Dec) such that peak_idx -> July (6)
    shift = (6 - peak_idx) % 12
    cal_idx = np.argsort((np.arange(len(nh_t_mon)) + shift) % 12)  # reorder model -> Jan..Dec

    # Load model arrays reordered to Jan..Dec
    T3_o = np.asarray(g["ocn_temp"][:])[cal_idx]
    if np.nanmean(T3_o[:, 0, :]) > 150.0:
        T3_o = T3_o - 273.15
    sst_m = T3_o[:, 0, :]
    hbl_m = np.asarray(g["ocn_h_bl"][:])[cal_idx]
    # Dry land cells store t_abyss (+1.35 C) and h_bl == 0; mask strictly on active ocean cells
    wet_o = np.isfinite(sst_m[0]) & (np.nanmax(hbl_m, axis=0) > 0.1)

    pr_m = np.asarray(g["precip_mm_day"][:])[cal_idx]
    asr_m = np.asarray(g["asr"][:])[cal_idx]
    olr_m = np.asarray(g["olr"][:])[cal_idx]
    clt_m = np.asarray(g["clt"][:])[cal_idx]
    lwp_m = np.asarray(g["lwp"][:])[cal_idx] * 1000.0
    iwp_m = np.asarray(g["iwp"][:])[cal_idx] * 1000.0
    prw_m = np.asarray(g["prw"][:])[cal_idx]
    sic_m = np.asarray(g["siconc"][:])[cal_idx]
    if np.nanmax(sic_m) > 2.0:
        sic_m = sic_m * 0.01
    taux_m = np.asarray(g["tau_x_sfc"][:])[cal_idx]
    hbl_m = np.asarray(g["ocn_h_bl"][:])[cal_idx]

    # Load observations
    lat_ersst, lon_ersst, sst_obs = load_ersst_pi(obs_dir)
    lat_gpcp, lon_gpcp, pr_obs = load_gpcp(obs_dir)
    lat_cer, lon_cer, cer_obs = load_ceres(obs_dir)
    lat_ice, lon_ice, ice_obs, nh_ice_obs, sh_ice_obs = load_hadisst_ice_pi(obs_dir)

    # Regrid model annual & seasonal means to obs grids
    sst_mod_ann = _regrid_to_regular(lat_o, lon_o, np.nanmean(sst_m, axis=0), lat_ersst, lon_ersst, valid_mask=wet_o)
    sst_obs_ann = np.nanmean(sst_obs, axis=0)
    sst_mod_ann = np.where(np.isfinite(sst_obs_ann), sst_mod_ann, np.nan)

    pr_mod_ann = _regrid_to_regular(lat_a, lon_a, np.nanmean(pr_m, axis=0), lat_gpcp, lon_gpcp)
    pr_obs_ann = np.nanmean(pr_obs, axis=0)
    pr_mod_jja = _regrid_to_regular(lat_a, lon_a, np.nanmean(pr_m[5:8], axis=0), lat_gpcp, lon_gpcp)
    pr_obs_jja = np.nanmean(pr_obs[5:8], axis=0)
    pr_mod_djf = _regrid_to_regular(lat_a, lon_a, np.nanmean(pr_m[[11, 0, 1]], axis=0), lat_gpcp, lon_gpcp)
    pr_obs_djf = np.nanmean(pr_obs[[11, 0, 1]], axis=0)

    asr_mod_ann = _regrid_to_regular(lat_a, lon_a, np.nanmean(asr_m, axis=0), lat_cer, lon_cer)
    olr_mod_ann = _regrid_to_regular(lat_a, lon_a, np.nanmean(olr_m, axis=0), lat_cer, lon_cer)
    clt_mod_ann = _regrid_to_regular(lat_a, lon_a, np.nanmean(clt_m, axis=0), lat_cer, lon_cer)

    # Sea-ice monthly area [Mkm2]
    la_i, aa_i = (lat_a, area_a) if sic_m.shape[-1] == len(lat_a) else (lat_o, area_o)
    nh_ice_mod = (np.nan_to_num(sic_m[:, la_i > 0]) * aa_i[la_i > 0]).sum(axis=1) / 1e12
    sh_ice_mod = (np.nan_to_num(sic_m[:, la_i < 0]) * aa_i[la_i < 0]).sum(axis=1) / 1e12

    print(f"================ {label} (Year {year:04d}) vs OBS ================")
    for name, mod2d, obs2d, la_g, unit in [
        ("SST_ann (ERSST 1854-1900)", sst_mod_ann, sst_obs_ann, lat_ersst, "C"),
        ("Precip_ann (GPCP)",         pr_mod_ann,  pr_obs_ann,  lat_gpcp,  "mm/d"),
        ("Precip_JJA (GPCP)",         pr_mod_jja,  pr_obs_jja,  lat_gpcp,  "mm/d"),
        ("Precip_DJF (GPCP)",         pr_mod_djf,  pr_obs_djf,  lat_gpcp,  "mm/d"),
        ("ASR_ann (CERES)",           asr_mod_ann, np.nanmean(cer_obs["asr"], axis=0), lat_cer, "W/m2"),
        ("OLR_ann (CERES)",           olr_mod_ann, np.nanmean(cer_obs["olr"], axis=0), lat_cer, "W/m2"),
        ("CLT_ann (CERES)",           clt_mod_ann, np.nanmean(cer_obs["clt"], axis=0), lat_cer, "%"),
    ]:
        mm, om, bias, rmse = _area_weighted_stats(mod2d, obs2d, la_g)
        print(f"  {name:28s}: MOD={mm:7.2f}  OBS={om:7.2f}  bias={bias:+6.2f}  RMSE={rmse:6.2f} {unit}")

    # Global scalars
    print(f"  {'Global LWP / IWP / PRW':28s}: LWP={np.nanmean(lwp_m):6.1f} g/m2 (tgt 50-70) | IWP={np.nanmean(iwp_m):5.1f} g/m2 (tgt 20-25) | PRW={np.nanmean(prw_m):5.2f} kg/m2 (tgt 22-25)")

    # Sea-ice seasonality
    print(f"  {'NH Sea Ice (HadISST 1870-00)':28s}: MOD max={nh_ice_mod.max():5.2f} min={nh_ice_mod.min():5.2f} | OBS max={nh_ice_obs.max():5.2f} min={nh_ice_obs.min():5.2f} Mkm2")
    print(f"  {'SH Sea Ice (HadISST 1870-00)':28s}: MOD max={sh_ice_mod.max():5.2f} min={sh_ice_mod.min():5.2f} | OBS max={sh_ice_obs.max():5.2f} min={sh_ice_obs.min():5.2f} Mkm2")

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

    # Warm Pool vertical T(z)
    wp_o = wet_o & (lat_o >= -5) & (lat_o <= 5) & (lon_o >= 120) & (lon_o <= 165)
    Tp = np.nanmean(T3_o[:, :, wp_o], axis=(0, 2))
    prof_str = " ".join(f"{z_t}m={Tp[int(np.argmin(np.abs(zo - z_t)))]:.2f}C" for z_t in [1, 50, 100, 150, 200, 300])
    print(f"  WarmPool T(z)               : {prof_str}  (dT 1-200m={Tp[0]-Tp[int(np.argmin(np.abs(zo-200)))]:+.2f} C)")

    # WP wind stress & EP u250
    wp_a = (lat_a >= -5) & (lat_a <= 5) & (lon_a >= 120) & (lon_a <= 160)
    ep_a = (lat_a >= -5) & (lat_a <= 5) & (lon_a >= 210) & (lon_a <= 270)
    so_a = (lat_a >= -70) & (lat_a <= -50)
    so_o = wet_o & (lat_o >= -78) & (lat_o <= -65)
    print(f"  WP tau_x (120-160E)         : {np.nanmean(taux_m[:, wp_a]):+.4f} Pa (|tau_x|={np.nanmean(np.abs(taux_m[:, wp_a])):.4f} Pa, obs ~0.02-0.05)")
    if "u_zonal" in g and "pres" in g:
        u3 = np.asarray(g["u_zonal"][:])[cal_idx]
        p3 = np.asarray(g["pres"][:])[cal_idx]
        p_prof = np.nanmean(p3[:, :, ep_a], axis=(0, 2)) / 100.0  # hPa
        k250 = int(np.argmin(np.abs(p_prof - 250.0)))
        u250_ep = float(np.nanmean(u3[:, k250, ep_a]))
        u250_wp = float(np.nanmean(u3[:, k250, wp_a]))
        print(f"  Walker u250 (p={p_prof[k250]:.0f} hPa)   : EP={u250_ep:+.2f} m/s (obs >0 westerly), WP={u250_wp:+.2f} m/s")
    so_asr_obs = float(np.nanmean(cer_obs["asr"][:, (lat_cer >= -70) & (lat_cer <= -50), :]))
    print(f"  SO (50-70S) ASR             : MOD={np.nanmean(asr_m[:, so_a]):6.2f}  OBS={so_asr_obs:6.2f} W/m2 | AntShelf HBL_JAS={np.nanmean(hbl_m[6:9, so_o]):5.1f} m")

    # Regional Vegetation summary
    if "lai" in g:
        lai = np.nanmean(np.asarray(g["lai"][:]), axis=0)
        hcan = np.nanmean(np.asarray(g["h_canopy"][:]), axis=0)
        fevg = np.nanmean(np.asarray(g["f_evg"][:]), axis=0)
        fc4 = np.nanmean(np.asarray(g["f_c4"][:]), axis=0)
        print("\n--- Regional Vegetation (Annual Mean) ---")
        print("  Region       |  LAI  |   H   | f_evg | f_C4 ")
        for rname, la0, la1, lo0, lo1 in [
            ("Amazon",      -10,  5, 285, 310),
            ("Congo",        -5,  5,  10,  30),
            ("SE_Asia/MC",  -10, 10,  95, 145),
            ("Sahara",       15, 30, 345, 395),
            ("Temp_NH",      35, 55,   0, 360),
            ("Boreal_NH",    55, 70,   0, 360),
        ]:
            if lo1 > 360:
                m = (lat_a >= la0) & (lat_a <= la1) & ((lon_a >= lo0) | (lon_a <= lo1 - 360))
            else:
                m = (lat_a >= la0) & (lat_a <= la1) & (lon_a >= lo0) & (lon_a <= lo1)
            m = m & np.isfinite(lai) & (lai > 1e-4)
            if m.any():
                print(f"  {rname:12s} | {np.nanmean(lai[m]):5.2f} | {np.nanmean(hcan[m]):4.1f}m | {np.nanmean(fevg[m]):5.2f} | {np.nanmean(fc4[m]):5.2f}")

    lai_reg = None
    if "lai" in g:
        lai_reg = _regrid_to_regular(lat_a, lon_a, np.nanmean(np.asarray(g["lai"][:]), axis=0), lat_gpcp, lon_gpcp)

    bundle = dict(
        label=label,
        year=year,
        lon_ersst=lon_ersst,
        lat_ersst=lat_ersst,
        sst_mod_ann=sst_mod_ann,
        sst_obs_ann=sst_obs_ann,
        lon_gpcp=lon_gpcp,
        lat_gpcp=lat_gpcp,
        pr_mod_ann=pr_mod_ann,
        pr_obs_ann=pr_obs_ann,
        lon_cer=lon_cer,
        lat_cer=lat_cer,
        asr_mod_ann=asr_mod_ann,
        asr_obs_ann=np.nanmean(cer_obs["asr"], axis=0),
        nh_ice_mod=nh_ice_mod,
        nh_ice_obs=nh_ice_obs,
        sh_ice_mod=sh_ice_mod,
        sh_ice_obs=sh_ice_obs,
        lai_reg=lai_reg if lai_reg is not None else np.full_like(pr_obs_ann, np.nan),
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

    label = str(b["label"])
    year = int(b["year"])
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)

    ax = axes[0, 0]
    im = ax.pcolormesh(b["lon_ersst"], b["lat_ersst"], b["sst_mod_ann"] - b["sst_obs_ann"], cmap="RdBu_r", vmin=-6, vmax=6, shading="auto")
    ax.set_title(f"{label} Y{year} SST Bias vs ERSST (1854-1900) [C]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[0, 1]
    im = ax.pcolormesh(b["lon_ersst"], b["lat_ersst"], b["sst_mod_ann"], cmap="turbo", vmin=-2, vmax=30, shading="auto")
    ax.set_title(f"{label} Y{year} Annual Mean SST [C]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1, 0]
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], b["pr_mod_ann"] - b["pr_obs_ann"], cmap="BrBG", vmin=-5, vmax=5, shading="auto")
    ax.set_title(f"{label} Y{year} Precip Bias vs GPCP [mm/d]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[1, 1]
    im = ax.pcolormesh(b["lon_cer"], b["lat_cer"], b["asr_mod_ann"] - b["asr_obs_ann"], cmap="RdBu_r", vmin=-40, vmax=40, shading="auto")
    ax.set_title(f"{label} Y{year} ASR Bias vs CERES [W/m2]")
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax = axes[2, 0]
    months = np.arange(1, 13)
    ax.plot(months, b["nh_ice_mod"], "b-o", label="NH MOD")
    ax.plot(months, b["nh_ice_obs"], "b--", label="NH OBS (HadISST)")
    ax.plot(months, b["sh_ice_mod"], "r-o", label="SH MOD")
    ax.plot(months, b["sh_ice_obs"], "r--", label="SH OBS (HadISST)")
    ax.set_xticks(months)
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Sea-Ice Area [Mkm2]")
    ax.set_title("Sea-Ice Seasonal Cycle (MOD vs HadISST 1870-1900)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2, 1]
    lai_reg = b["lai_reg"]
    im = ax.pcolormesh(b["lon_gpcp"], b["lat_gpcp"], np.where(lai_reg > 0.01, lai_reg, np.nan), cmap="YlGn", vmin=0, vmax=6, shading="auto")
    ax.set_title(f"{label} Y{year} Annual Mean LAI [m2/m2]")
    plt.colorbar(im, ax=ax, shrink=0.8)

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
    ap.add_argument("--label", default="AOBA")
    args = ap.parse_args()
    if args.plot_npz:
        data = dict(np.load(args.plot_npz, allow_pickle=False))
        plot_bundle(data, args.out_png)
    else:
        evaluate_run(args.run_dir, args.year, args.obs_dir, args.out_png, args.out_npz, args.label)


if __name__ == "__main__":
    main()
