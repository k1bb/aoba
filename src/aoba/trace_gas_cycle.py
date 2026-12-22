"""Map-Free Prognostic Atmospheric CH4 & N2O Cycles with OH & Stratospheric Photolysis Feedback.

Closes the natural non-CO2 greenhouse-gas biogeochemical loops completely map-free:
1. **Prognostic CH4 (`ch4_ppmv_prog`)**:
   - Sources: (i) anoxic wetland & permafrost-thaw soil methanogenesis driven directly by
     AOBA's 5-layer soil heterotrophic respiration under warm waterlogged soils
     (Walter & Heimann, 2000, *GBC*, 14, 745; Riley et al., 2011, *BG*, 8, 1925), plus
     (ii) pyrogenic wildfire CH4 (`0.006 kg CH4 / kg C burned`; Andreae & Merlet, 2001).
   - Sinks: (i) tropospheric OH oxidation with temperature, humidity, overhead-O3 UV, and
     CH4-OH self-feedback (`d ln[OH] / d ln[CH4] = -0.32`, Prather et al., 2012, *GRL*;
     Holmes et al., 2013, *ACP*), plus (ii) aerated soil microbial methanotrophy (~30 Tg/yr).
2. **Prognostic N2O (`n2o_ppmv_prog`)**:
   - Sources: (i) terrestrial microbial denitrification & nitrification coupled directly to
     `land_carbon.n_denit_kgn_m2s` & soil mineralization (Butterbach-Bahl et al., 2013,
     *Phil. Trans. R. Soc. B*), plus (ii) marine subsurface remineralization/denitrification
     coupled to `ogcm.bgc.epc100` export production (Battaglia & Joos, 2018, *BG*, 15, 3551).
   - Sink: stratospheric UV photolysis & O(1D) destruction (`tau_N2O ~ 116 yr`; Prather et al.,
     2015), modulated by overhead stratospheric ozone self-shielding.

Uses float64 global atmospheric burden integration and exact exponential relaxation
(zero Forward Euler, unconditionally stable for multi-millennial runs).

AOBA Formulation Reference: Sec. 10.6, Eq. (10.7) (Prognostic Atmospheric CH4 & N2O Cycles).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.surface import SOIL_POROSITY, SURF_LAND

SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
# Conversion factors between atmospheric mixing ratio [ppmv] and global mass burden [Tg]
# Total dry air mass ~ 5.135e18 kg = 1.7728e20 mol -> 1 ppmv = 1.7728e14 mol
TG_CH4_PER_PPMV: float = 2844.0        # 1.7728e14 mol * 16.0425 g/mol = 2844 Tg CH4 / ppmv
TG_N2O_N_PER_PPMV: float = 4966.0      # 1.7728e14 mol * 28.0134 g N/mol = 4966 Tg N / ppmv

# Physical source/sink constants (map-free universal global parameters)
CH4_PI_REF_PPMV: float = 0.80825       # 1850 piControl reference [ppmv]
N2O_PI_REF_PPMV: float = 0.27302       # 1850 piControl reference [ppmv]
CH4_TAU_OH_REF_YR: float = 9.5         # Pre-industrial tropospheric OH lifetime [yr] (Prather et al., 2012)
CH4_OH_SELF_EXP: float = -0.32         # CH4-OH self-feedback exponent d ln[OH]/d ln[CH4] [-]
CH4_SOIL_SINK_YR: float = 1.0 / 120.0  # Aerated upland soil methanotrophy sink rate [yr^-1]
CH4_FIRE_EF: float = 0.006             # Wildfire emission factor [kg CH4 / kg C burned]
CH4_WETLAND_FRAC: float = 0.045        # Fraction of anoxic waterlogged soil Rh emitted as CH4-C (16/12 mass ratio)
CH4_BG_GEO_TGYR: float = 20.0          # Natural geological/marine/termite background [Tg CH4 yr^-1]

N2O_TAU_STRAT_REF_YR: float = 116.0    # Stratospheric photolysis lifetime [yr] (Prather et al., 2015)
N2O_DENIT_YIELD: float = 0.025         # Fraction of soil denitrification N released as N2O-N [-]
N2O_RH_NITRIF_YIELD: float = 3.5e-4    # Soil nitrification N2O-N per kg soil Rh-C [kg N / kg C]
N2O_OCEAN_EXPORT_YIELD: float = 3.5e-4 # Marine subsurface N2O-N per kg exported POC (Battaglia & Joos, 2018)


@dataclass
class TraceGasCycleState:
    """Prognostic well-mixed atmospheric CH4 & N2O state [ppmv] and global flux diagnostics."""

    ch4_ppmv: float
    n2o_ppmv: float
    # Instantaneous global flux diagnostics [Tg CH4/yr] and [Tg N/yr]
    ch4_emis_wetland_tgyr: float = 0.0
    ch4_emis_fire_tgyr: float = 0.0
    ch4_sink_oh_tgyr: float = 0.0
    ch4_net_co2_pgc_yr: float = 0.0
    n2o_emis_land_tgn_yr: float = 0.0
    n2o_emis_ocean_tgn_yr: float = 0.0
    n2o_sink_strat_tgn_yr: float = 0.0


def init_trace_gas_cycle_state(
    ch4_ppmv_init: float = CH4_PI_REF_PPMV,
    n2o_ppmv_init: float = N2O_PI_REF_PPMV,
) -> TraceGasCycleState:
    """Initialize prognostic CH4 & N2O state from configured baseline concentrations."""
    return TraceGasCycleState(
        ch4_ppmv=max(float(ch4_ppmv_init), 0.05),
        n2o_ppmv=max(float(n2o_ppmv_init), 0.05),
    )


def _air_mol_scale() -> float:
    """Dimensionless ratio of planetary dry-air total moles to Earth PI reference (1.7728e20 mol)."""
    m_air = float(C.R_GAS_UNIVERSAL) / max(float(C.R_D), 1.0)
    m_air_earth = float(C.R_GAS_UNIVERSAL) / 287.04
    return (
        (float(C.P_REF) / 1.0e5)
        * (9.80665 / max(float(C.GRAVITY), 0.1))
        * ((float(C.EARTH_RADIUS) / 6.371e6) ** 2)
        * (m_air_earth / m_air)
    )


def step_trace_gas_cycle(
    tg: TraceGasCycleState,
    area_cell: torch.Tensor,
    surf_type: torch.Tensor,
    t_sfc_k: torch.Tensor,
    w_liq_soil_top: torch.Tensor,
    dt: float,
    *,
    rh_kgc_m2s: torch.Tensor | None = None,
    fire_c_kgc_m2s: torch.Tensor | None = None,
    n_denit_kgn_m2s: torch.Tensor | None = None,
    ocean_epc100_molc_m2s: torch.Tensor | None = None,
    ocean_denit_moln_m2s: torch.Tensor | None = None,
    ocean_n2o_moln_m2s: torch.Tensor | None = None,
    ocean_area_cell: torch.Tensor | None = None,
    f_wetland_sub: torch.Tensor | None = None,
    f_org_soil_top: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
    mean_tco_du: float = 300.0,
    anthro_ch4_tgyr: float = 0.0,
    anthro_n2o_tgn_yr: float = 0.0,
) -> None:
    """Advance global prognostic CH4 & N2O mixing ratios via exact exponential integration."""
    sec_yr = float(C.DAYS_PER_YEAR * C.SECONDS_PER_DAY)
    dt_yr = float(dt) / sec_yr
    air_sc = max(_air_mol_scale(), 1.0e-6)
    tg_ch4_per_ppmv = TG_CH4_PER_PPMV * air_sc
    tg_n2o_n_per_ppmv = TG_N2O_N_PER_PPMV * air_sc

    dev = area_cell.device
    is_mps = dev.type == "mps"
    red_dtype = torch.float32 if is_mps else torch.float64
    a_dev = area_cell.to(dtype=red_dtype)
    a_mean = torch.clamp(a_dev.mean(), min=1.0) if is_mps else torch.ones(1, device=dev, dtype=red_dtype).squeeze(0)
    a_norm = a_dev / a_mean
    a_norm_sum = torch.clamp(a_norm.sum(), min=1.0e-12)
    t_glob_t = (t_sfc_k.to(device=dev, dtype=red_dtype) * a_norm).sum() / a_norm_sum

    nc = int(area_cell.shape[0])

    def _area_for(t: torch.Tensor) -> torch.Tensor:
        m = int(t.shape[0])
        if m != nc and (m % nc == 0):
            ns = m // nc
            return (a_norm / float(ns)).unsqueeze(1).expand(nc, ns).reshape(m)
        return a_norm

    z0_t = torch.zeros((), device=dev, dtype=red_dtype)

    # 1. CH4 Emissions [Tg CH4 yr^-1] (computed on-device; 1 single sync at end)
    wet_scale = sec_yr * 1.0e-9 * CH4_WETLAND_FRAC * 1.3356
    emis_wet_t: torch.Tensor | None = None
    if rh_kgc_m2s is not None:
        rh_r = torch.clamp(rh_kgc_m2s.to(device=dev, dtype=red_dtype), min=0.0)
        a_lc = _area_for(rh_r)
        if soil_sand_top is not None and soil_clay_top is not None:
            from aoba.soil_texture import pedotransfer_mineral_properties

            por_m, _, _, _, _, _ = pedotransfer_mineral_properties(
                soil_sand_top.to(device=dev, dtype=red_dtype),
                soil_clay_top.to(device=dev, dtype=red_dtype),
            )
        else:
            por_m = SOIL_POROSITY
        if f_org_soil_top is not None:
            fo = torch.clamp(f_org_soil_top.to(device=dev, dtype=red_dtype), 0.0, 0.85)
            por_top = (1.0 - fo) * por_m + fo * 0.90
        else:
            por_top = por_m
        sat = torch.clamp(w_liq_soil_top.to(device=dev, dtype=red_dtype) / por_top, 0.0, 1.0)
        if sat.shape[0] > rh_r.shape[0] and (sat.shape[0] % rh_r.shape[0] == 0):
            sat = sat.reshape(rh_r.shape[0], sat.shape[0] // rh_r.shape[0]).mean(dim=1)
        elif sat.shape[0] < rh_r.shape[0] and (rh_r.shape[0] % sat.shape[0] == 0):
            sat = sat.unsqueeze(1).expand(sat.shape[0], rh_r.shape[0] // sat.shape[0]).reshape(-1)
        anoxic = torch.clamp((sat - 0.65) / 0.35, 0.0, 1.0) ** 2
        if f_wetland_sub is not None:
            fw_r = torch.clamp(f_wetland_sub.to(device=dev, dtype=red_dtype), 0.0, 1.0)
            if fw_r.shape[0] > rh_r.shape[0] and (fw_r.shape[0] % rh_r.shape[0] == 0):
                fw_r = fw_r.reshape(rh_r.shape[0], fw_r.shape[0] // rh_r.shape[0]).mean(dim=1)
            elif fw_r.shape[0] < rh_r.shape[0] and (rh_r.shape[0] % fw_r.shape[0] == 0):
                fw_r = fw_r.unsqueeze(1).expand(fw_r.shape[0], rh_r.shape[0] // fw_r.shape[0]).reshape(-1)
            anoxic = torch.clamp(0.5 * anoxic + 0.5 * fw_r, 0.0, 1.0)
        emis_wet_t = (rh_r * anoxic * a_lc).sum() * (a_mean * wet_scale)

    emis_fire_t = z0_t
    if fire_c_kgc_m2s is not None:
        fc_r = torch.clamp(fire_c_kgc_m2s.to(device=dev, dtype=red_dtype), min=0.0)
        emis_fire_t = (fc_r * _area_for(fc_r)).sum() * (a_mean * sec_yr * 1.0e-9 * CH4_FIRE_EF)

    emis_n2o_land_t: torch.Tensor | None = None
    if n_denit_kgn_m2s is not None or rh_kgc_m2s is not None:
        emis_n2o_land_t = z0_t
        if n_denit_kgn_m2s is not None:
            dn_r = torch.clamp(n_denit_kgn_m2s.to(device=dev, dtype=red_dtype), min=0.0)
            emis_n2o_land_t = emis_n2o_land_t + (dn_r * _area_for(dn_r)).sum() * (a_mean * sec_yr * 1.0e-9 * N2O_DENIT_YIELD)
        if rh_kgc_m2s is not None:
            rh_n = torch.clamp(rh_kgc_m2s.to(device=dev, dtype=red_dtype), min=0.0)
            emis_n2o_land_t = emis_n2o_land_t + (rh_n * _area_for(rh_n)).sum() * (a_mean * sec_yr * 1.0e-9 * N2O_RH_NITRIF_YIELD)

    emis_n2o_ocn_t: torch.Tensor | None = None
    if ocean_area_cell is not None and (ocean_epc100_molc_m2s is not None or ocean_n2o_moln_m2s is not None):
        ao_r = ocean_area_cell.to(device=dev, dtype=red_dtype)
        ao_mean = torch.clamp(ao_r.mean(), min=1.0) if is_mps else torch.ones(1, device=dev, dtype=red_dtype).squeeze(0)
        ao_norm = ao_r / ao_mean
        if ocean_epc100_molc_m2s is not None:
            epc_r = torch.clamp(ocean_epc100_molc_m2s.to(device=dev, dtype=red_dtype), min=0.0)
            emis_n2o_ocn_t = (epc_r * ao_norm).sum() * (ao_mean * 0.012011 * sec_yr * 1.0e-9 * N2O_OCEAN_EXPORT_YIELD)
            if ocean_denit_moln_m2s is not None:
                od_r = torch.clamp(ocean_denit_moln_m2s.to(device=dev, dtype=red_dtype), min=0.0)
                emis_n2o_ocn_t = emis_n2o_ocn_t + (od_r * ao_norm).sum() * (ao_mean * 0.014007 * sec_yr * 1.0e-9 * 0.030)
        if ocean_n2o_moln_m2s is not None:
            on2o_r = torch.clamp(ocean_n2o_moln_m2s.to(device=dev, dtype=red_dtype), min=0.0)
            n2o_mloop_t = (on2o_r * ao_norm).sum() * (ao_mean * 0.014007 * sec_yr * 1.0e-9)
            emis_n2o_ocn_t = n2o_mloop_t if emis_n2o_ocn_t is None else (emis_n2o_ocn_t + n2o_mloop_t)

    # Single batched host readout of reduced scalars
    vec_vals = torch.stack([
        t_glob_t,
        emis_wet_t if emis_wet_t is not None else z0_t,
        emis_fire_t,
        emis_n2o_land_t if emis_n2o_land_t is not None else z0_t,
        emis_n2o_ocn_t if emis_n2o_ocn_t is not None else z0_t,
    ]).detach().cpu().tolist()
    t_glob = float(vec_vals[0])
    emis_wet_tg = float(vec_vals[1]) if emis_wet_t is not None else 175.0 * math.exp(0.06 * max(-15.0, min(15.0, t_glob - 287.0)))
    emis_fire_tg = float(vec_vals[2])
    emis_n2o_land = float(vec_vals[3]) if emis_n2o_land_t is not None else 6.5 * math.exp(0.04 * max(-15.0, min(15.0, t_glob - 287.0)))
    emis_n2o_ocn = float(vec_vals[4]) if emis_n2o_ocn_t is not None else 3.8

    e_ch4_tot = emis_wet_tg + emis_fire_tg + CH4_BG_GEO_TGYR + max(0.0, float(anthro_ch4_tgyr))

    # Tropospheric OH sink rate [yr^-1]: temperature Q10 + UV/O3 + CH4-OH self-feedback
    t_oh_fac = math.exp(0.032 * max(-20.0, min(20.0, t_glob - 287.0)))
    uv_oh_fac = (300.0 / max(float(mean_tco_du), 120.0)) ** 0.35
    ch4_oh_fac = (max(tg.ch4_ppmv, 0.05) / CH4_PI_REF_PPMV) ** CH4_OH_SELF_EXP
    k_ch4_oh = (1.0 / CH4_TAU_OH_REF_YR) * t_oh_fac * uv_oh_fac * ch4_oh_fac
    k_ch4_tot = k_ch4_oh + CH4_SOIL_SINK_YR

    # Exact exponential update for d(C)/dt = E/M - k*C
    p_ch4 = e_ch4_tot / tg_ch4_per_ppmv
    c_eq = p_ch4 / max(k_ch4_tot, 1.0e-9)
    ch4_new = tg.ch4_ppmv + (c_eq - tg.ch4_ppmv) * (-math.expm1(-k_ch4_tot * dt_yr))
    tg.ch4_ppmv = max(0.05, min(25.0, ch4_new))
    tg.ch4_emis_wetland_tgyr = emis_wet_tg
    tg.ch4_emis_fire_tgyr = emis_fire_tg
    tg.ch4_sink_oh_tgyr = k_ch4_oh * tg.ch4_ppmv * tg_ch4_per_ppmv
    # Net CH4 -> CO2 atmospheric carbon transfer [Pg C yr^-1] reconciling land_carbon C accounting
    tg.ch4_net_co2_pgc_yr = (tg.ch4_sink_oh_tgyr - (emis_wet_tg + emis_fire_tg)) * (12.011 / 16.0425) * 1.0e-3

    # 2. N2O Budget
    e_n2o_tot = emis_n2o_land + emis_n2o_ocn + max(0.0, float(anthro_n2o_tgn_yr))
    uv_n2o_fac = (300.0 / max(float(mean_tco_du), 120.0)) ** 0.25
    k_n2o = (1.0 / N2O_TAU_STRAT_REF_YR) * uv_n2o_fac
    p_n2o = e_n2o_tot / tg_n2o_n_per_ppmv
    n2o_eq = p_n2o / max(k_n2o, 1.0e-9)
    n2o_new = tg.n2o_ppmv + (n2o_eq - tg.n2o_ppmv) * (-math.expm1(-k_n2o * dt_yr))
    tg.n2o_ppmv = max(0.05, min(2.0, n2o_new))
    tg.n2o_emis_land_tgn_yr = emis_n2o_land
    tg.n2o_emis_ocean_tgn_yr = emis_n2o_ocn
    tg.n2o_sink_strat_tgn_yr = k_n2o * tg.n2o_ppmv * tg_n2o_n_per_ppmv
