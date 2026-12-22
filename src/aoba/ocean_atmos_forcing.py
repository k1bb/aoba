"""Standalone OGCM Surface Atmospheric Boundary Forcing (`ocean_mode = "ogcm_only"`).

Provides OMIP-style surface air temperature, specific humidity, 10 m winds, surface
pressure, downward shortwave/longwave radiation, liquid/frozen precipitation, continental
runoff, and reference sea-surface salinity on AOBA's SCVT ocean mesh so the 3D OGCM,
EVP/ITD sea-ice model, surface waves, and FlexPFT marine biogeochemistry can run standalone
without advancing the 3D atmosphere, CRM/OSSP, or land biosphere.

Supported forcing sources (`ogcm_forcing_path`):
1. **AOBA Coupled Run Directory / `monthly.zarr`**: extracts atmospheric surface state,
   radiative fluxes, winds, precipitation/runoff, and reference SSS on `lat_cell` / `lon_cell`.
2. **Custom Gridded NPZ** (`.npz` with `lat_deg`, `lon_deg`, optional `time_yr`, and surface
   air/flux arrays).
3. **Map-Free Analytic Seasonal Atmospheric Climatology** (when `ogcm_forcing_path` is blank):
   universal latitudinal/seasonal wind belts (trades, midlatitude westerlies, polar easterlies),
   thermodynamic air temperature/humidity, downwelling radiation, ITCZ/storm-track precipitation,
   and analytical SSS reference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
import torch

from aoba import constants as C
from aoba.ocean_prescribed import map_nearest_valid_sphere, resolve_aoba_zarr_stores
from aoba.scvt_mesh import SCVTMesh
from aoba.thermodynamics import esat_liquid


@dataclass
class AtmosSurfaceForcingStep:
    """Instantaneous GPU surface boundary fields on the ocean SCVT mesh (`[N_ocn]`)."""

    temp_air_k: torch.Tensor
    qv_air: torch.Tensor
    u10_ms: torch.Tensor
    v10_ms: torch.Tensor
    pres_sfc_pa: torch.Tensor
    sw1_dir_wm2: torch.Tensor
    sw1_dif_wm2: torch.Tensor
    sw2_dir_wm2: torch.Tensor
    sw2_dif_wm2: torch.Tensor
    lw_dn_wm2: torch.Tensor
    precip_rain_kgm2s: torch.Tensor
    precip_snow_kgm2s: torch.Tensor
    runoff_total_kgm2s: torch.Tensor
    sss_ref_psu: torch.Tensor


@dataclass
class PrescribedAtmosForcingState:
    """Monthly or analytic atmospheric boundary state for standalone 3D OGCM (`ogcm_only`)."""

    lat_rad: torch.Tensor
    lon_rad: torch.Tensor
    time_yr: np.ndarray | None = None
    tables: dict[str, np.ndarray] | None = None
    source_desc: str = "analytic_omip"
    is_climatology: bool = True
    _cached_day_bin: int = -999999
    _cached_tensors: dict[str, torch.Tensor] | None = None


def _sat_q_from_t(temp_k: np.ndarray, pres_pa: np.ndarray, rh: float = 0.80) -> np.ndarray:
    t_c = np.asarray(temp_k, dtype=np.float64) - 273.15
    es = 611.2 * np.exp(17.67 * t_c / np.maximum(t_c + 243.5, 50.0))
    return (float(rh) * 0.622 * es / np.maximum(np.asarray(pres_pa, dtype=np.float64) - 0.378 * es, 1000.0)).astype(np.float32)


def _analytic_sss_ref(lat_rad: torch.Tensor) -> torch.Tensor:
    s = torch.sin(lat_rad)
    s2 = s * s
    # Subtropical evaporative salinity maxima (~35.6 psu around +-25 deg), fresher ITCZ & polar belts
    return torch.clamp(35.0 + 1.05 * torch.sin(2.5 * torch.abs(lat_rad)) - 1.55 * (s2 * s2), 31.5, 37.5)


def init_prescribed_atmos_state(
    ocn_mesh: SCVTMesh,
    ogcm_forcing_path: str = "",
    *,
    start_date: str = "",
    planet_preset: str = "earth",
    device: torch.device | None = None,
) -> PrescribedAtmosForcingState:
    """Initialize surface atmospheric forcing state on `ocn_mesh` for standalone OGCM runs."""
    dev = device if device is not None else ocn_mesh.lat_cell.device
    lat_deg = np.rad2deg(ocn_mesh.lat_cell.detach().cpu().numpy()).astype(np.float64)
    lon_deg = np.rad2deg(ocn_mesh.lon_cell.detach().cpu().numpy()).astype(np.float64)
    start_yr: int | None = None
    if str(start_date or "").strip():
        try:
            start_yr = int(str(start_date).strip().split("-")[0])
        except ValueError:
            start_yr = None

    cp = Path(str(ogcm_forcing_path).strip()).expanduser() if str(ogcm_forcing_path or "").strip() else None
    if cp is not None and cp.is_file() and cp.suffix.lower() == ".npz":
        with np.load(cp) as data:
            keys = set(data.files)
            lat_g = np.asarray(data["lat_deg"], dtype=np.float64).reshape(-1)
            lon_g = np.asarray(data["lon_deg"], dtype=np.float64).reshape(-1)
            if lat_g.size != lon_g.size:
                lg2, ln2 = np.meshgrid(lat_g, lon_g, indexing="ij")
                s_lat_flat, s_lon_flat = lg2.reshape(-1), ln2.reshape(-1)
                reshape_grid = True
            else:
                s_lat_flat, s_lon_flat = lat_g, lon_g
                reshape_grid = False

            def _read_f(name: str, alt: str | None = None, offset: float = 0.0, scale: float = 1.0, default_val: float = 0.0) -> np.ndarray | None:
                k_use = name if name in keys else (alt if (alt and alt in keys) else None)
                if k_use is None:
                    return None
                arr = np.asarray(data[k_use], dtype=np.float32) * float(scale) + float(offset)
                if reshape_grid and arr.ndim == 3:
                    arr = arr.reshape(arr.shape[0], -1)
                return arr

            if "time_yr" in keys:
                t_yr = np.asarray(data["time_yr"], dtype=np.float64).reshape(-1)
            elif "years" in keys:
                yrs = np.asarray(data["years"], dtype=np.float64).reshape(-1)
                mos = np.asarray(data["months"], dtype=np.float64).reshape(-1) if "months" in keys else np.full_like(yrs, 6.5)
                t_yr = yrs + (mos - 0.5) / 12.0
            else:
                n_ref = _read_f("t_air_k", "t2m_c")
                n_t = int(n_ref.shape[0]) if n_ref is not None else 12
                t_yr = (float(start_yr or 2000) + (np.arange(n_t, dtype=np.float64) + 0.5) / 12.0)

            nn = map_nearest_valid_sphere(lat_deg, lon_deg, s_lat_flat, s_lon_flat)
            t_air = _read_f("t_air_k")
            if t_air is None:
                t_air = _read_f("t2m_c", offset=273.15)
            if t_air is None:
                raise KeyError(f"{cp} must provide 't_air_k' or 't2m_c'")
            n_t = int(t_air.shape[0])
            t_air_m = np.clip(t_air[:, nn], 180.0, 330.0)
            p_sfc = _read_f("pres_sfc_pa", "p_sfc")
            p_sfc_m = np.clip(p_sfc[:, nn], 4.0e4, 1.1e5) if p_sfc is not None else np.full_like(t_air_m, 101325.0)
            qv = _read_f("qv_air", "q_air")
            qv_m = np.clip(qv[:, nn], 1.0e-6, 0.04) if qv is not None else _sat_q_from_t(t_air_m, p_sfc_m, rh=0.80)
            u10 = _read_f("u10_ms", "u10")
            v10 = _read_f("v10_ms", "v10")
            u10_m = u10[:, nn] if u10 is not None else np.zeros_like(t_air_m)
            v10_m = v10[:, nn] if v10 is not None else np.zeros_like(t_air_m)
            sw_dn = _read_f("sw_down_wm2", "sw_down")
            sw_dn_m = np.maximum(sw_dn[:, nn], 0.0) if sw_dn is not None else np.full_like(t_air_m, 180.0)
            lw_dn = _read_f("lw_down_wm2", "lw_down")
            lw_dn_m = np.clip(lw_dn[:, nn], 60.0, 520.0) if lw_dn is not None else (0.78 * C.STEFAN_BOLTZMANN * (t_air_m ** 4)).astype(np.float32)
            prec = _read_f("precip_kgm2s")
            if prec is None:
                prec = _read_f("precip_mm_day", scale=1.0 / 86400.0)
            prec_m = np.maximum(prec[:, nn], 0.0) if prec is not None else np.full_like(t_air_m, 2.5 / 86400.0)
            snow = _read_f("snow_kgm2s")
            if snow is not None:
                snow_m = np.clip(snow[:, nn], 0.0, prec_m)
            else:
                snow_m = np.where(t_air_m < 273.15, prec_m, 0.0).astype(np.float32)
            rain_m = np.maximum(prec_m - snow_m, 0.0).astype(np.float32)
            runoff = _read_f("runoff_kgm2s", "runoff_total")
            runoff_m = np.maximum(runoff[:, nn], 0.0) if runoff is not None else np.zeros_like(t_air_m)
            sss = _read_f("sss_ref_psu", "sss")
            sss_m = (
                np.clip(sss[:, nn], 5.0, 45.0)
                if sss is not None
                else np.broadcast_to(_analytic_sss_ref(ocn_mesh.lat_cell.cpu()).numpy()[None, :], (n_t, lat_deg.size)).copy()
            )
        return PrescribedAtmosForcingState(
            lat_rad=ocn_mesh.lat_cell.to(dev),
            lon_rad=ocn_mesh.lon_cell.to(dev),
            time_yr=t_yr,
            tables={
                "t_air_k": t_air_m, "qv_air": qv_m, "u10_ms": u10_m, "v10_ms": v10_m,
                "pres_sfc_pa": p_sfc_m, "sw_down_wm2": sw_dn_m, "lw_dn_wm2": lw_dn_m,
                "precip_rain_kgm2s": rain_m, "precip_snow_kgm2s": snow_m,
                "runoff_total_kgm2s": runoff_m, "sss_ref_psu": sss_m,
            },
            source_desc=f"NPZ({cp.name}, {n_t} mo)",
            is_climatology=(n_t == 12),
        )

    if cp is not None and cp.exists():
        z_stores = resolve_aoba_zarr_stores(cp)
        if z_stores:
            import zarr

            t_list: list[np.ndarray] = []
            tbl_lists: dict[str, list[np.ndarray]] = {
                k: [] for k in (
                    "t_air_k", "qv_air", "u10_ms", "v10_ms", "pres_sfc_pa", "sw_down_wm2",
                    "lw_dn_wm2", "precip_rain_kgm2s", "precip_snow_kgm2s", "runoff_total_kgm2s", "sss_ref_psu",
                )
            }
            nn_atm: np.ndarray | None = None
            nn_ocn: np.ndarray | None = None
            t_off = 0.0
            for zs in z_stores:
                zg = zarr.open_group(str(zs), mode="r")
                keys = set(zg.keys())
                if "lat_cell" not in keys or "lon_cell" not in keys:
                    continue
                s_lat = np.asarray(zg["lat_cell"][:], dtype=np.float64)
                s_lon = np.asarray(zg["lon_cell"][:], dtype=np.float64)
                if float(np.nanmax(np.abs(s_lat))) <= 3.2:
                    s_lat = np.rad2deg(s_lat)
                    s_lon = np.rad2deg(s_lon)
                if nn_atm is None:
                    nn_atm = map_nearest_valid_sphere(lat_deg, lon_deg, s_lat, s_lon)
                if "temp" in keys:
                    t_air = np.asarray(zg["temp"][:, 0, :], dtype=np.float32)[:, nn_atm]
                elif "t_canopy" in keys:
                    t_air = np.asarray(zg["t_canopy"][:], dtype=np.float32)[:, nn_atm]
                else:
                    continue
                n_t = int(t_air.shape[0])
                p_sfc = (
                    np.asarray(zg["pres"][:, 0, :], dtype=np.float32)[:, nn_atm]
                    if "pres" in keys
                    else np.full_like(t_air, 101325.0)
                )
                qv = (
                    np.asarray(zg["q_v"][:, 0, :], dtype=np.float32)[:, nn_atm]
                    if "q_v" in keys
                    else _sat_q_from_t(t_air, p_sfc, rh=0.80)
                )
                u10 = np.asarray(zg["u_zonal"][:, 0, :], dtype=np.float32)[:, nn_atm] * 0.85 if "u_zonal" in keys else np.zeros_like(t_air)
                v10 = np.asarray(zg["v_merid"][:, 0, :], dtype=np.float32)[:, nn_atm] * 0.85 if "v_merid" in keys else np.zeros_like(t_air)
                sw_dn = np.zeros_like(t_air)
                for sk in ("sw1_dir_sfc", "sw1_dif_sfc", "sw2_dir_sfc", "sw2_dif_sfc"):
                    if sk in keys:
                        sw_dn += np.maximum(np.asarray(zg[sk][:], dtype=np.float32)[:, nn_atm], 0.0)
                if not any(sk in keys for sk in ("sw1_dir_sfc", "sw1_dif_sfc", "sw2_dir_sfc", "sw2_dif_sfc")):
                    sw_dn.fill(180.0)
                lw_dn = (
                    np.clip(np.asarray(zg["lw_dn_sfc"][:], dtype=np.float32)[:, nn_atm], 60.0, 520.0)
                    if "lw_dn_sfc" in keys
                    else (0.78 * C.STEFAN_BOLTZMANN * (t_air ** 4)).astype(np.float32)
                )
                prec_tot = (
                    np.maximum(np.asarray(zg["precip_mm_day"][:], dtype=np.float32)[:, nn_atm], 0.0) / 86400.0
                    if "precip_mm_day" in keys
                    else np.full_like(t_air, 2.5 / 86400.0)
                )
                if "precip_snow_mm_day" in keys:
                    p_snow = np.clip(np.asarray(zg["precip_snow_mm_day"][:], dtype=np.float32)[:, nn_atm] / 86400.0, 0.0, prec_tot)
                else:
                    p_snow = np.where(t_air < 273.15, prec_tot, 0.0).astype(np.float32)
                p_rain = np.maximum(prec_tot - p_snow, 0.0).astype(np.float32)
                runoff = (
                    np.maximum(np.asarray(zg["runoff_total"][:], dtype=np.float32)[:, nn_atm], 0.0)
                    if "runoff_total" in keys
                    else np.zeros_like(t_air)
                )
                if "ocn_sss" in keys:
                    if nn_ocn is None:
                        if "lat_cell_ocn" in keys and "lon_cell_ocn" in keys:
                            olat = np.asarray(zg["lat_cell_ocn"][:], dtype=np.float64)
                            olon = np.asarray(zg["lon_cell_ocn"][:], dtype=np.float64)
                            if float(np.nanmax(np.abs(olat))) <= 3.2:
                                olat, olon = np.rad2deg(olat), np.rad2deg(olon)
                        else:
                            olat, olon = s_lat, s_lon
                        s0 = np.asarray(zg["ocn_sss"][0], dtype=np.float32)
                        nn_ocn = map_nearest_valid_sphere(lat_deg, lon_deg, olat, olon, np.isfinite(s0) & (s0 > 5.0))
                    sss = np.clip(np.asarray(zg["ocn_sss"][:], dtype=np.float32)[:, nn_ocn], 5.0, 45.0)
                else:
                    sss = np.broadcast_to(_analytic_sss_ref(ocn_mesh.lat_cell.cpu()).numpy()[None, :], (n_t, lat_deg.size)).copy()

                t_raw = (
                    np.asarray(zg["time"][:], dtype=np.float64) / C.DAYS_PER_YEAR
                    if "time" in keys
                    else (t_off + (np.arange(n_t, dtype=np.float64) + 0.5) / 12.0)
                )
                if float(t_raw[0]) < 1000.0:
                    t_raw = float(start_yr or 2000) + t_raw
                t_off += float(n_t) / 12.0
                t_list.append(t_raw)
                tbl_lists["t_air_k"].append(t_air)
                tbl_lists["qv_air"].append(qv)
                tbl_lists["u10_ms"].append(u10)
                tbl_lists["v10_ms"].append(v10)
                tbl_lists["pres_sfc_pa"].append(p_sfc)
                tbl_lists["sw_down_wm2"].append(sw_dn)
                tbl_lists["lw_dn_wm2"].append(lw_dn)
                tbl_lists["precip_rain_kgm2s"].append(p_rain)
                tbl_lists["precip_snow_kgm2s"].append(p_snow)
                tbl_lists["runoff_total_kgm2s"].append(runoff)
                tbl_lists["sss_ref_psu"].append(sss)

            if t_list:
                t_all = np.concatenate(t_list, axis=0)
                return PrescribedAtmosForcingState(
                    lat_rad=ocn_mesh.lat_cell.to(dev),
                    lon_rad=ocn_mesh.lon_cell.to(dev),
                    time_yr=t_all,
                    tables={k: np.concatenate(v, axis=0) for k, v in tbl_lists.items()},
                    source_desc=f"AOBA_Zarr({cp.name}, {t_all.size} mo)",
                    is_climatology=(int(t_all.size) == 12),
                )

    return PrescribedAtmosForcingState(
        lat_rad=ocn_mesh.lat_cell.to(dev),
        lon_rad=ocn_mesh.lon_cell.to(dev),
        time_yr=None,
        tables=None,
        source_desc=f"analytic_omip({planet_preset})",
        is_climatology=True,
    )


def eval_prescribed_atmos_forcing(
    state: PrescribedAtmosForcingState,
    decimal_year: float,
    mu0_ocn: torch.Tensor,
    s_toa_ocn: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    planet_preset: str = "earth",
) -> AtmosSurfaceForcingStep:
    """Evaluate ocean surface atmospheric boundary conditions on `ocn_mesh` [N_ocn]."""
    day_bin = int(math.floor(float(decimal_year) * 365.2425))
    if state.time_yr is not None and state.tables is not None and state.time_yr.size > 0:
        if state._cached_day_bin != day_bin or state._cached_tensors is None:
            yr = float(decimal_year)
            t_arr = state.time_yr
            if state.is_climatology and t_arr.size == 12:
                frac = yr - math.floor(yr)
                m_pos = frac * 12.0 - 0.5
                i0 = int(math.floor(m_pos)) % 12
                i1 = (i0 + 1) % 12
                w = float(m_pos - math.floor(m_pos))
            elif yr <= t_arr[0]:
                i0 = i1 = 0
                w = 0.0
            elif yr >= t_arr[-1]:
                i0 = i1 = int(t_arr.size - 1)
                w = 0.0
            else:
                i0 = max(0, min(int(t_arr.size) - 2, int(np.searchsorted(t_arr, yr, side="right")) - 1))
                i1 = i0 + 1
                w = float((yr - t_arr[i0]) / max(t_arr[i1] - t_arr[i0], 1.0e-9))
            state._cached_tensors = {
                k: torch.as_tensor((1.0 - w) * arr[i0] + w * arr[i1], device=device, dtype=dtype)
                for k, arr in state.tables.items()
            }
            state._cached_day_bin = day_bin
        ct = state._cached_tensors
        # Apply astronomical diurnal/seasonal zenith factor when instantaneous mu0 exceeds daily mean
        sw_mean = ct["sw_down_wm2"]
        sw_tot = torch.clamp(sw_mean * torch.where(mu0_ocn > 0.01, torch.clamp(mu0_ocn * 3.14159265, min=0.0, max=3.2), torch.zeros_like(mu0_ocn)), min=0.0, max=1300.0)
        t_air = ct["t_air_k"]
        qv_air = ct["qv_air"]
        u10 = ct["u10_ms"]
        v10 = ct["v10_ms"]
        p_sfc = ct["pres_sfc_pa"]
        lw_dn = ct["lw_dn_wm2"]
        rain = ct["precip_rain_kgm2s"]
        snow = ct["precip_snow_kgm2s"]
        runoff = ct["runoff_total_kgm2s"]
        sss_ref = ct["sss_ref_psu"]
    else:
        lat = state.lat_rad.to(device=device, dtype=dtype)
        frac_yr = float(decimal_year) - math.floor(float(decimal_year))
        seas = math.sin(2.0 * math.pi * (frac_yr - 0.30))
        cos_l = torch.cos(lat)
        cos2 = cos_l * cos_l
        sin2l = torch.sin(2.0 * lat)

        # Analytic marine surface air temperature (2 K cooler in tropics, cold winter poles)
        is_snowball = str(planet_preset).strip().lower() == "snowball_earth"
        t_air = (
            torch.full_like(lat, 238.0) + 12.0 * cos2
            if is_snowball
            else torch.clamp(271.5 + 28.0 * cos2 + 7.5 * sin2l * seas, min=242.0, max=305.0)
        )
        p_sfc = torch.full_like(lat, 101325.0)
        e_sat = esat_liquid(t_air)
        qv_air = torch.clamp(0.80 * 0.622 * e_sat / torch.clamp(p_sfc - 0.378 * e_sat, min=1000.0), min=1.0e-5, max=0.03)

        # Classic 3-cell surface wind belts: tropics easterly trades (-6 m/s), midlat westerlies (+9.5 m/s), polar easterlies
        abs_lat_deg = torch.rad2deg(torch.abs(lat))
        u10 = (
            -6.5 * torch.exp(-((abs_lat_deg - 14.0) / 14.0) ** 2)
            + 9.5 * torch.exp(-((abs_lat_deg - 48.0) / 13.0) ** 2)
            - 4.0 * torch.exp(-((abs_lat_deg - 72.0) / 12.0) ** 2)
            + 2.0 * seas * torch.sin(lat)
        )
        v10 = -2.0 * torch.sin(lat) * torch.exp(-((abs_lat_deg - 12.0) / 15.0) ** 2)

        # Clear/partly-cloudy marine SW & downward LW
        tr_sw = 0.62 * torch.clamp(1.0 - 0.25 * torch.exp(-((abs_lat_deg - 50.0) / 18.0) ** 2), min=0.38, max=0.75)
        sw_tot = torch.clamp(s_toa_ocn * mu0_ocn * tr_sw, min=0.0, max=1200.0)
        e_vp_hpa = torch.clamp(0.80 * e_sat * 0.01, min=0.2, max=45.0)
        eps_sky = torch.clamp(0.72 + 0.055 * torch.sqrt(e_vp_hpa) + 0.06 * torch.exp(-((abs_lat_deg - 52.0) / 16.0) ** 2), 0.65, 0.96)
        lw_dn = eps_sky * C.STEFAN_BOLTZMANN * (t_air ** 4)

        # ITCZ + midlatitude storm-track precipitation [mm/day -> kg m-2 s-1]
        lat_itcz = 5.0 * seas
        p_mmd = (
            6.8 * torch.exp(-((torch.rad2deg(lat) - lat_itcz) / 8.5) ** 2)
            + 3.6 * torch.exp(-((abs_lat_deg - 48.0) / 14.0) ** 2)
            + 0.7
        )
        p_tot = p_mmd / C.SECONDS_PER_DAY
        snow = torch.where(t_air < C.T_FREEZE, p_tot, torch.zeros_like(p_tot))
        rain = p_tot - snow
        runoff = torch.zeros_like(lat)
        sss_ref = _analytic_sss_ref(lat)

    # Standard 52% VIS / 48% NIR split (72% direct in clear tropics, 55% diffuse midlat average)
    sw1 = 0.52 * sw_tot
    sw2 = 0.48 * sw_tot
    f_dir = torch.where(mu0_ocn > 0.1, 0.65 * mu0_ocn, torch.zeros_like(mu0_ocn))
    return AtmosSurfaceForcingStep(
        temp_air_k=t_air,
        qv_air=qv_air,
        u10_ms=u10,
        v10_ms=v10,
        pres_sfc_pa=p_sfc,
        sw1_dir_wm2=sw1 * f_dir,
        sw1_dif_wm2=sw1 * (1.0 - f_dir),
        sw2_dir_wm2=sw2 * f_dir,
        sw2_dif_wm2=sw2 * (1.0 - f_dir),
        lw_dn_wm2=lw_dn,
        precip_rain_kgm2s=rain,
        precip_snow_kgm2s=snow,
        runoff_total_kgm2s=runoff,
        sss_ref_psu=sss_ref,
    )


def eval_idealized_double_gyre_forcing(
    mesh: SCVTMesh,
    *,
    t_center_k: float = 289.15,
    dt_ns_k: float = 20.0,
    tau0_pa: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return steady idealized Double-Gyre forcing `(tau_x_sfc, tau_y_sfc, t_star_k)`.

    Uses AOBA's upward ocean-to-atmosphere wind-stress convention: eastward westerlies
    acting on the ocean at the gyre boundary (`y = 0`) have `tau_ocn_x = +tau0_pa > 0`,
    hence `tau_x_sfc = -tau_ocn_x < 0`. Trade winds (`y = -y_b`) and subpolar easterlies
    (`y = +y_b`) have `tau_x_sfc > 0`, driving clockwise subtropical and counter-clockwise
    subpolar gyres with a western boundary current along the western hexagonal wall.
    """
    is_ocn = mesh.surf_type == 0
    if bool(getattr(mesh, "is_planar", False)) and getattr(mesh, "planar_y_m", None) is not None:
        y_m = mesh.planar_y_m.to(dtype=mesh.area_cell.dtype)
    else:
        y_m = (mesh.lat_cell * C.EARTH_RADIUS).to(dtype=mesh.area_cell.dtype)
    y_max_wet = float(y_m[is_ocn].abs().max().item()) if bool(is_ocn.any()) else 1.85e6
    y_b = max(0.92 * y_max_wet, 1.0e5)
    eta_y = torch.clamp(y_m / y_b, -1.0, 1.0)
    tau_ocn_x = float(tau0_pa) * torch.cos(math.pi * eta_y)
    tau_x_sfc = -tau_ocn_x
    tau_y_sfc = torch.zeros_like(tau_x_sfc)
    t_star_k = torch.clamp(float(t_center_k) - 0.5 * float(dt_ns_k) * eta_y, min=C.T_FREEZE_OCEAN + 0.5)
    return tau_x_sfc, tau_y_sfc, t_star_k
