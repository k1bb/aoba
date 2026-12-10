"""Standardized annual audit script for AOBA coupled spin-up runs.

Computes identical, reproducible diagnostics across atmosphere, OSSP, ocean physics,
sea ice, regional vegetation structure (LAI, h_canopy, f_evg, f_c4, VegC, CUE, phi_N),
ocean BGC, atmospheric chemistry/aerosols, and global conservation closures.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Any

import numpy as np
import torch
import zarr

SEC_PER_YEAR: float = 365.0 * 86400.0
CP_SW: float = 3990.0
RHO_SW: float = 1025.0
L_F0: float = 3.337e5
UMOL_TO_KGC: float = 12.011e-9
MMOLC_TO_PGC_YR: float = 12.011e-15 * SEC_PER_YEAR

DEFAULT_ES4_BASE: str = "/S/data00/G5012/c0558/aoba_outputs"
DEFAULT_RUNS: list[tuple[str, str]] = [
    ("piControl", "SPINUP_AG4z64_OG7z64_ALLESM_30yr"),
    ("GreenSahara", "SPINUP_AG4z64_OG7z64_ALLESM_GREEN_SAHARA_6ka_30yr"),
    ("Pangaea", "SPINUP_AG4z64_OG7z64_ALLESM_PANGAEA_250Ma_30yr"),
]
DEFAULT_RUNS_AG6: list[tuple[str, str]] = [
    ("piControl", "SPINUP_AG6z64_OG7z64_ALLESM_30yr"),
    ("GreenSahara", "SPINUP_AG6z64_OG7z64_ALLESM_GREEN_SAHARA_6ka_30yr"),
    ("Pangaea", "SPINUP_AG6z64_OG7z64_ALLESM_PANGAEA_250Ma_30yr"),
]
DEFAULT_RUNS_PROD_AG6: list[tuple[str, str]] = [
    ("piControl", "PROD_AG6_PI_CTRL"),
    ("GreenSahara", "PROD_AG6_GS6KA"),
    ("Pangaea", "PROD_AG6_PANGAEA_250MA"),
]

VEG_REGIONS: list[tuple[str, tuple[float, float, float, float]]] = [
    ("Amazon", (-15.0, 5.0, -75.0, -48.0)),
    ("Congo", (-6.0, 6.0, 10.0, 30.0)),
    ("SE_Asia/MC", (-10.0, 10.0, 95.0, 145.0)),
    ("Tropics_All", (-20.0, 20.0, -180.0, 180.0)),
    ("Sahara", (18.0, 30.0, -10.0, 30.0)),
    ("Sahel", (10.0, 18.0, -15.0, 35.0)),
    ("Savanna_Af", (-15.0, 10.0, 15.0, 40.0)),
    ("Temp_NH", (30.0, 50.0, -130.0, 145.0)),
    ("Boreal_NH", (50.0, 68.0, -180.0, 180.0)),
]


def _latest_complete_year(run_dir: str) -> int | None:
    yrs: list[int] = []
    for p in glob.glob(os.path.join(run_dir, "year_*")):
        if os.path.isfile(os.path.join(p, "_COMPLETE")):
            try:
                yrs.append(int(os.path.basename(p).split("_")[1]))
            except (IndexError, ValueError):
                pass
    return max(yrs) if yrs else None


def _last_shadow_metrics(run_dir: str) -> dict[str, str]:
    path = os.path.join(run_dir, "distill_shadow.csv")
    if not os.path.isfile(path):
        return {}
    last: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            last = row
    return last


def _ocn_state_summary(
    ckpt: dict[str, Any],
    a_ocn_val: float,
    lat_ocn: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    og = ckpt["ogcm"]
    zstar = 1.0 + og["eta"].double() / torch.clamp(og["h_col"].double(), min=1.0)
    h3 = og["h_c"].double() * zstar.unsqueeze(0) * og["wet_c"].double()
    e3 = float((RHO_SW * CP_SW * (og["temp"].double() - 271.35) * h3).sum().item()) * a_ocn_val
    ei = float((-L_F0 * ckpt["ocn_sfc"]["m_seaice"].double() * og["wet_c"][0].double()).sum().item()) * a_ocn_val
    vol = float(h3.sum().item()) * a_ocn_val
    s_mean = float((og["sal"].double() * h3).sum().item()) * a_ocn_val / max(vol, 1.0)
    t_mean = float((og["temp"].double() * h3).sum().item()) * a_ocn_val / max(vol, 1.0) - 273.15
    m_si = ckpt["ocn_sfc"]["m_seaice"].double()
    wet0 = og["wet_c"][0]
    _ocn_xyz = (ckpt.get("mesh_coords") or {}).get("ocn_xyz")
    if isinstance(_ocn_xyz, torch.Tensor) and int(_ocn_xyz.shape[0]) == len(m_si):
        nh_mask = _ocn_xyz[:, 2].double() >= 0.0
        nh_ice = float(((m_si > 1.0) & wet0 & nh_mask).sum().item()) * a_ocn_val * 1e-12
        sh_ice = float(((m_si > 1.0) & wet0 & (~nh_mask)).sum().item()) * a_ocn_val * 1e-12
    elif lat_ocn is not None and len(lat_ocn) == len(m_si):
        lat_t = torch.as_tensor(lat_ocn, dtype=torch.float64)
        nh_ice = float(((m_si > 1.0) & wet0 & (lat_t >= 0)).sum().item()) * a_ocn_val * 1e-12
        sh_ice = float(((m_si > 1.0) & wet0 & (lat_t < 0)).sum().item()) * a_ocn_val * 1e-12
    else:
        nh_ice = float(((m_si > 1.0) & wet0).sum().item()) * a_ocn_val * 1e-12
        sh_ice = 0.0
    bgc = og.get("bgc", None)
    dic_m = alk_m = no3_m = float("nan")
    if isinstance(bgc, dict) and "dic" in bgc:
        dic_m = float((bgc["dic"].double() * h3).sum().item()) * a_ocn_val / max(vol, 1.0)
        alk_m = float((bgc["alk"].double() * h3).sum().item()) * a_ocn_val / max(vol, 1.0)
        no3_m = float((bgc["no3"].double() * h3).sum().item()) * a_ocn_val / max(vol, 1.0)
    return e3, ei, s_mean, t_mean, nh_ice, sh_ice, dic_m, alk_m, no3_m


def audit_run(label: str, run_dir: str, year: int | None, skip_ckpt: bool = False) -> None:
    yr = year if year is not None else _latest_complete_year(run_dir)
    if yr is None:
        print(f"\n=== {label}: no completed year found in {run_dir} ===")
        return

    yr_dir = os.path.join(run_dir, f"year_{yr:04d}")
    z = zarr.open_group(os.path.join(yr_dir, "monthly.zarr"), mode="r")
    mz = zarr.open_group(os.path.join(run_dir, "mesh.zarr"), mode="r")
    a_atm = np.asarray(mz["area_cell"][:], dtype=np.float64)
    A_earth = float(a_atm.sum())
    w_atm = a_atm / A_earth
    surf = np.asarray(mz["surf_type"][:], dtype=np.int32)
    veg = surf == 1

    n_mon = int(z["temp"].shape[0])
    if n_mon > 12:
        if "time" in z:
            t_arr = np.round(np.asarray(z["time"][:], dtype=np.float64), 1)
            last_for_t: dict[float, int] = {}
            for idx_t, t_val in enumerate(t_arr):
                last_for_t[float(t_val)] = idx_t
            keep_idx = np.array(sorted(last_for_t.values()), dtype=np.int64)[-12:]
        else:
            keep_idx = np.arange(n_mon - 12, n_mon, dtype=np.int64)
    else:
        keep_idx = np.arange(n_mon, dtype=np.int64)

    def atm_mean(key: str) -> np.ndarray | None:
        if key not in z:
            return None
        return np.asarray(z[key][:], dtype=np.float64)[keep_idx].mean(axis=0)

    def gmean(key: str) -> float:
        v = atm_mean(key)
        return float(np.sum(v * w_atm)) if v is not None else float("nan")

    # 1. Atmosphere, Radiation & Water
    ts = gmean("t_sfc_k") if "t_sfc_k" in z else gmean("temp")
    # Use daily_global.csv for exact annual mean Ts if available
    dg_path = os.path.join(yr_dir, "daily_global.csv")
    ts_dg = float("nan")
    if os.path.isfile(dg_path):
        with open(dg_path, newline="") as f:
            vals = [float(r["ts_k"]) for r in csv.DictReader(f) if r.get("ts_k")]
            if vals:
                ts_dg = float(np.mean(vals))
    asr = gmean("asr")
    olr = gmean("olr")
    net_toa = asr - olr
    pr = gmean("precip_mm_day")
    ev = gmean("evap_mm_day")
    prw = gmean("prw")
    clt = gmean("clt")
    lwp = gmean("lwp")
    iwp = gmean("iwp")

    print(f"\n==================== {label} | Year {yr:04d} ====================")
    print(
        f"  [1. Atm/Rad/Water] Ts={ts_dg:.2f}K | ASR={asr:.2f} OLR={olr:.2f} NetTOA={net_toa:+.2f} W/m2 | "
        f"P={pr:.3f} E={ev:.3f} P-E={pr-ev:+.4f} mm/d | PRW={prw:.2f} clt={clt:.3f} LWP={lwp*1e3:.1f}g IWP={iwp*1e3:.1f}g"
    )

    # 2. OSSP Stability (including signed Student - Teacher biases)
    sh = _last_shadow_metrics(run_dir)
    if sh:
        print(
            f"  [2. OSSP Shadow]   day={sh.get('sim_days','?')} dTh={sh.get('atm_rmse_thm_k','?')}K(b={sh.get('atm_bias_thm_k','?')}) "
            f"qv_b={sh.get('atm_bias_qn_gkg','?')}g/kg dOLR={sh.get('rad_rmse_olr_wm2','?')}W/m2(b={sh.get('rad_bias_olr_wm2','?')}) "
            f"dP={sh.get('atm_rmse_prec_mmd','?')}(b={sh.get('atm_bias_prec_mmd','?')}) unc={sh.get('atm_unc_mean','?')}"
        )

    # 3 & 7. Ocean Physics, Sea Ice & Exact Conservation Closure
    n_ocn = int(z["ocn_sss"].shape[1]) if "ocn_sss" in z else 0
    a_ocn_val = A_earth / max(n_ocn, 1)
    lat_ocn = np.asarray(z["lat_cell_ocn"][:], dtype=np.float64) if "lat_cell_ocn" in z else None
    lon_ocn = np.asarray(z["lon_cell_ocn"][:], dtype=np.float64) if "lon_cell_ocn" in z else None
    if lon_ocn is not None:
        lon_ocn = np.where(lon_ocn > 180.0, lon_ocn - 360.0, lon_ocn)
    bgc_inv_str = ""
    if not skip_ckpt:
        c_cur_p = os.path.join(yr_dir, "restart.pt")
        c_prv_p = os.path.join(run_dir, f"year_{yr-1:04d}", "restart.pt")
        if os.path.isfile(c_cur_p):
            c_cur = torch.load(c_cur_p, map_location="cpu", weights_only=False)
            e3_1, ei_1, s1, t1, nh_i, sh_i, dic1, alk1, no31 = _ocn_state_summary(c_cur, a_ocn_val, lat_ocn=lat_ocn)
            og_t_max = float(c_cur["ogcm"]["temp"][c_cur["ogcm"]["wet_c"] > 0.5].max().item()) - 273.15
            if os.path.isfile(c_prv_p):
                c_prv = torch.load(c_prv_p, map_location="cpu", weights_only=False)
                e3_0, ei_0, s0, t0, _, _, dic0, alk0, no30 = _ocn_state_summary(c_prv, a_ocn_val, lat_ocn=lat_ocn)
                d_ohc = (e3_1 - e3_0) / (SEC_PER_YEAR * A_earth)
                d_ice = (ei_1 - ei_0) / (SEC_PER_YEAR * A_earth)
                gap = net_toa - (d_ohc + d_ice)
                print(
                    f"  [3. Ocean/Ice]     T_vol={t1:.3f}C ({t1-t0:+.4f}/yr) T_max={og_t_max:.1f}C S_vol={s1:.5f}psu ({s1-s0:+.6f}/yr) "
                    f"IceArea={nh_i:.2f}(+{sh_i:.2f}) Mkm2"
                )
                print(
                    f"  [7. Energy Close]  NetTOA={net_toa:+.2f} vs dOHC({d_ohc:+.2f})+dIce({d_ice:+.2f})={d_ohc+d_ice:+.2f} W/m2 (gap={gap:+.2f})"
                )
                bgc_inv_str = f" | glob DIC={dic1:.2f}({dic1-dic0:+.2f}) ALK={alk1:.2f}({alk1-alk0:+.2f}) NO3={no31:.3f}({no31-no30:+.3f})"
            else:
                print(f"  [3. Ocean/Ice]     T_vol={t1:.3f}C S_vol={s1:.5f}psu IceArea={nh_i:.2f} Mkm2")
                bgc_inv_str = f" | glob DIC={dic1:.2f} ALK={alk1:.2f} NO3={no31:.3f}"

    # 4. Global Land Carbon
    def pgc_yr(key: str, scale: float = 1.0) -> float:
        v = atm_mean(key)
        return float(np.sum(v * scale * a_atm) * SEC_PER_YEAR * 1e-12) if v is not None else float("nan")

    gpp_tot = pgc_yr("gpp", UMOL_TO_KGC)
    ra_tot = pgc_yr("ra_land")
    npp_tot = pgc_yr("npp_land")
    rh_tot = pgc_yr("rh_land")
    fire_tot = pgc_yr("fire_c_flux")
    nbp_tot = pgc_yr("nbp_land")
    cveg_tot = float(np.sum(np.asarray(z["c_veg"][:], dtype=np.float64)[-1] * a_atm) * 1e-12)
    csoil_tot = float(np.sum(np.asarray(z["c_soil"][:], dtype=np.float64)[-1] * a_atm) * 1e-12)
    print(
        f"  [4. Land Carbon]   GPP={gpp_tot:.1f} Ra={ra_tot:.1f} NPP={npp_tot:.1f} (CUE={npp_tot/max(gpp_tot,1e-6):.2f}) "
        f"Rh={rh_tot:.1f} Fire={fire_tot:.2f} NBP={nbp_tot:+.2f} PgC/yr | VegC={cveg_tot:.1f} SoilC={csoil_tot:.1f} PgC"
    )

    # 5. Ocean BGC & 6. Atm Chemistry / Aerosols
    if "ocn_intpp" in z:
        intpp_v = np.nan_to_num(np.asarray(z["ocn_intpp"][:], dtype=np.float64)[keep_idx].mean(axis=0))
        epc_v = np.nan_to_num(np.asarray(z["ocn_epc100"][:], dtype=np.float64)[keep_idx].mean(axis=0))
        fg_v = np.nan_to_num(np.asarray(z["ocn_fgco2"][:], dtype=np.float64)[keep_idx].mean(axis=0))
        sss_v = np.asarray(z["ocn_sss"][:], dtype=np.float64)[keep_idx].mean(axis=0)
        wet_z = np.isfinite(sss_v) & (sss_v > 1.0)
        pp_pgc = float(np.sum(intpp_v[wet_z]) * a_ocn_val * MMOLC_TO_PGC_YR)
        ep_pgc = float(np.sum(epc_v[wet_z]) * a_ocn_val * MMOLC_TO_PGC_YR)
        fg_pgc = float(np.sum(fg_v[wet_z]) * a_ocn_val * MMOLC_TO_PGC_YR)
        sp_v = np.asarray(z["ocn_spco2"][:], dtype=np.float64)[keep_idx].mean(axis=0)
        wet_sp = wet_z & np.isfinite(sp_v) & (sp_v > 1.0)
        spco2 = float(np.nanmean(sp_v[wet_sp])) if np.any(wet_sp) else float("nan")
        print(
            f"  [5. Ocean BGC]     intpp={pp_pgc:.2f} epc100={ep_pgc:.2f} fgCO2={fg_pgc:+.2f} PgC/yr | spCO2={spco2:.1f} uatm{bgc_inv_str}"
        )

    o3 = gmean("o3_tco_du")
    aod = sum(gmean(f"aod_{k}") for k in ["bc", "oc", "so4", "ss"])
    dust = gmean("dust_col_kgm2") * 1e3
    flash = gmean("flash_tot_rate")
    fl_v = atm_mean("flash_tot_rate")
    flash_tot_s = float(np.sum(fl_v * a_atm)) if fl_v is not None else float("nan")
    flash_km2_yr = flash * 1.0e6 * SEC_PER_YEAR
    print(
        f"  [6. Chem/Aero]     O3={o3:.1f} DU | AOD={aod:.4f} | Dust={dust:.2f} g/m2 | "
        f"Lightning={flash_tot_s:.1f} fl/s ({flash_km2_yr:.2f} fl/km2/yr)"
    )

    # 1b. Latitudinal & Land-Sea Distribution of Precipitation, OLR, and Lightning
    lat_deg = np.asarray(z["lat_cell"][:], dtype=np.float64)
    pr_v = atm_mean("precip_mm_day")
    olr_v = atm_mean("olr")
    if pr_v is not None and olr_v is not None and fl_v is not None:
        ocn_m = surf == 0
        land_m = ~ocn_m
        # Convert flash_tot_rate [fl m^-2 s^-1] -> [fl km^-2 yr^-1] (x 1e6 * SEC_PER_YEAR)
        fl_km2_yr = fl_v * 1.0e6 * SEC_PER_YEAR
        def _wmean(arr: np.ndarray, mask: np.ndarray) -> float:
            if mask.sum() == 0 or a_atm[mask].sum() <= 0:
                return float("nan")
            return float(np.sum(arr[mask] * a_atm[mask]) / a_atm[mask].sum())

        print("  [1b. Lat/LS Dist]  Band         |  P[mm/d] | OLR[W/m2] | Flash[km-2 yr-1]")
        for bname, mask in [
            ("Global Land", land_m),
            ("Global Ocean", ocn_m),
            ("60N-90N", (lat_deg >= 60.0)),
            ("30N-60N", (lat_deg >= 30.0) & (lat_deg < 60.0)),
            ("10N-30N", (lat_deg >= 10.0) & (lat_deg < 30.0)),
            ("10S-10N", (lat_deg >= -10.0) & (lat_deg < 10.0)),
            ("30S-10S", (lat_deg >= -30.0) & (lat_deg < -10.0)),
            ("60S-30S", (lat_deg >= -60.0) & (lat_deg < -30.0)),
            ("90S-60S", (lat_deg < -60.0)),
        ]:
            print(
                f"                     {bname:12s} | {_wmean(pr_v, mask):8.3f} | {_wmean(olr_v, mask):9.2f} | {_wmean(fl_km2_yr, mask):16.3f}"
            )

    # 8. Extended Diagnostics (Eq. Pacific Cold Tongue, AMOC/ACC/HBL, Double-ITCZ, High-Top 90km T)
    if lat_ocn is not None and lon_ocn is not None and "t_ocean_ml" in z:
        sst_o = np.asarray(z["t_ocean_ml"][:], dtype=np.float64).mean(axis=0) - 273.15
        sss_o = np.asarray(z["ocn_sss"][:], dtype=np.float64).mean(axis=0)
        wet_o = np.isfinite(sss_o) & (sss_o > 1.0)
        # Note: t_ocean_ml may be on n_atm or n_ocn
        if len(sst_o) == len(lat_ocn):
            wp = wet_o & (lat_ocn >= -5.0) & (lat_ocn <= 5.0) & (lon_ocn >= 120.0) & (lon_ocn <= 160.0)
            n3 = wet_o & (lat_ocn >= -5.0) & (lat_ocn <= 5.0) & (lon_ocn >= -150.0) & (lon_ocn <= -90.0)
            sst_wp = float(np.nanmean(sst_o[wp])) if wp.sum() > 0 else float("nan")
            sst_n3 = float(np.nanmean(sst_o[n3])) if n3.sum() > 0 else float("nan")
            hbl_m = float(np.nanmean(np.asarray(z["ocn_h_bl"][:], dtype=np.float64).mean(axis=0)[wet_o])) if "ocn_h_bl" in z else float("nan")
        else:
            lon_a = np.where(np.asarray(z["lon_cell"][:], dtype=np.float64) > 180.0, np.asarray(z["lon_cell"][:], dtype=np.float64) - 360.0, np.asarray(z["lon_cell"][:], dtype=np.float64))
            ocn_a = surf == 0
            wp = ocn_a & (lat_deg >= -5.0) & (lat_deg <= 5.0) & (lon_a >= 120.0) & (lon_a <= 160.0)
            n3 = ocn_a & (lat_deg >= -5.0) & (lat_deg <= 5.0) & (lon_a >= -150.0) & (lon_a <= -90.0)
            sst_wp = float(np.nanmean(sst_o[wp])) if wp.sum() > 0 else float("nan")
            sst_n3 = float(np.nanmean(sst_o[n3])) if n3.sum() > 0 else float("nan")
            hbl_m = float(np.nanmean(np.asarray(z["ocn_h_bl"][:], dtype=np.float64).mean(axis=0))) if "ocn_h_bl" in z else float("nan")
        # Latest AMOC / ACC from spinup_monitor.csv
        amoc_s = acc_s = "?"
        mon_p = os.path.join(run_dir, "spinup_monitor.csv")
        if os.path.isfile(mon_p):
            with open(mon_p, newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("year") == str(yr):
                        amoc_s = row.get("amoc_max_sv", "?")
                        acc_s = row.get("acc_sv", row.get("acc_drake_sv", "?"))
        print(f"  [8a. EqPac/Circ]   WarmPool={sst_wp:.2f}C Nino3={sst_n3:.2f}C (WP-N3={sst_wp-sst_n3:+.2f}C) | HBL={hbl_m:.1f}m AMOC={amoc_s}Sv ACC={acc_s}Sv")

    if pr_v is not None and olr_v is not None:
        lon_a = np.where(np.asarray(z["lon_cell"][:], dtype=np.float64) > 180.0, np.asarray(z["lon_cell"][:], dtype=np.float64) - 360.0, np.asarray(z["lon_cell"][:], dtype=np.float64))
        ep_n = (lat_deg >= 0.0) & (lat_deg <= 10.0) & (lon_a >= -150.0) & (lon_a <= -90.0)
        ep_s = (lat_deg >= -10.0) & (lat_deg < 0.0) & (lon_a >= -150.0) & (lon_a <= -90.0)
        pn = float(np.sum(pr_v[ep_n] * a_atm[ep_n]) / max(a_atm[ep_n].sum(), 1.0))
        ps = float(np.sum(pr_v[ep_s] * a_atm[ep_s]) / max(a_atm[ep_s].sum(), 1.0))
        olr_m = np.asarray(z["olr"][:], dtype=np.float64)  # [12, nc]
        trop = (lat_deg >= -15.0) & (lat_deg <= 15.0)
        deep_conv_frac = float(np.mean(olr_m[:, trop] < 220.0)) * 100.0 if trop.sum() > 0 else float("nan")
        print(f"  [8b. TropConv]     EastPac P_0-10N={pn:.2f} vs P_0-10S={ps:.2f} (N/S={pn/max(ps,1e-3):.2f}) | Trop(15S-15N) OLR<220 frac={deep_conv_frac:.1f}%")

    if "temp" in z and "pres" in z:
        t_prof = np.asarray(z["temp"][:], dtype=np.float64).mean(axis=0)  # [nz, nc]
        p_prof = np.asarray(z["pres"][:], dtype=np.float64).mean(axis=0)  # [nz, nc]
        p_g = np.sum(p_prof * w_atm.reshape(1, -1), axis=1) / 100.0  # hPa
        t_g = np.sum(t_prof * w_atm.reshape(1, -1), axis=1)
        idx_100 = int(np.argmin(np.abs(p_g - 100.0)))
        idx_1 = int(np.argmin(np.abs(p_g - 1.0)))
        idx_meso = 40 + int(np.argmin(t_g[40:]))
        idx_top = len(p_g) - 1
        print(
            f"  [8c. HighTop T]    T({p_g[idx_100]:.0f}hPa)={t_g[idx_100]:.1f}K | "
            f"T({p_g[idx_1]:.2f}hPa)={t_g[idx_1]:.1f}K | T_meso({p_g[idx_meso]:.3f}hPa)={t_g[idx_meso]:.1f}K | T_top({p_g[idx_top]:.3f}hPa)={t_g[idx_top]:.1f}K"
        )

    # 4b. Geographic Vegetation Breakdown (Tropical Forest Fidelity)
    if veg.sum() > 0:
        lat = np.asarray(z["lat_cell"][:], dtype=np.float64)
        lon = np.asarray(z["lon_cell"][:], dtype=np.float64)
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        lai = atm_mean("lai")
        hcan = atm_mean("h_canopy")
        fevg = atm_mean("f_evg")
        fc4 = atm_mean("f_c4")
        phin = atm_mean("phi_n")
        cveg_m = np.asarray(z["c_veg"][:], dtype=np.float64)[-1]
        gpp_m = atm_mean("gpp") * UMOL_TO_KGC * SEC_PER_YEAR
        npp_m = atm_mean("npp_land") * SEC_PER_YEAR
        pr_m = atm_mean("precip_mm_day") * 365.0
        print("  [4b. Regional Veg] Region       |  LAI  |   H   | f_evg | f_C4 |  VegC | phiN |  GPP |  NPP | CUE  | Precip")
        for rname, (la0, la1, lo0, lo1) in VEG_REGIONS:
            m = veg & (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
            if m.sum() == 0:
                continue
            gm = float(np.mean(gpp_m[m]))
            nm = float(np.mean(npp_m[m]))
            print(
                f"                     {rname:12s} | {np.mean(lai[m]):4.2f} | {np.mean(hcan[m]):4.1f}m | "
                f"{np.mean(fevg[m]):5.2f} | {np.mean(fc4[m]):4.2f} | {np.mean(cveg_m[m]):5.2f} | "
                f"{np.mean(phin[m]):4.2f} | {gm:4.2f} | {nm:4.2f} | {nm/max(gm,1e-6):4.2f} | {np.mean(pr_m[m]):4.0f}mm"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="AOBA spin-up standardized annual audit")
    parser.add_argument("--base-dir", default=DEFAULT_ES4_BASE)
    parser.add_argument("--year", type=int, default=None, help="Specific year to audit (default: latest _COMPLETE)")
    parser.add_argument("--suite", choices=["auto", "ag4", "ag6", "prod_ag6"], default="auto", help="Resolution suite")
    parser.add_argument("--skip-ckpt", action="store_true", help="Skip loading restart.pt for fast Zarr-only check")
    args = parser.parse_args()

    if args.suite == "prod_ag6":
        runs = DEFAULT_RUNS_PROD_AG6
    elif args.suite == "ag6":
        runs = DEFAULT_RUNS_AG6
    else:
        runs = DEFAULT_RUNS
    if args.suite == "auto":
        if os.path.isdir(os.path.join(args.base_dir, DEFAULT_RUNS_PROD_AG6[0][1])):
            runs = DEFAULT_RUNS_PROD_AG6
        else:
            ag6_yrs = [
                _latest_complete_year(os.path.join(args.base_dir, sub)) or 0
                for _, sub in DEFAULT_RUNS_AG6
            ]
            if any(y >= 16 for y in ag6_yrs):
                runs = DEFAULT_RUNS_AG6

    for label, sub in runs:
        run_dir = os.path.join(args.base_dir, sub)
        if os.path.isdir(run_dir):
            audit_run(label, run_dir, args.year, skip_ckpt=args.skip_ckpt)


if __name__ == "__main__":
    main()
