"""Map-Free Planetary Geochemistry (Silicate Weathering Thermostat) & Milankovitch Orbital Evolution.

Enables AOBA to run deep-time paleoclimate (Snowball Earth, glacial-interglacial cycles,
hothouse climates) and planetary habitability experiments from universal physical laws:
1. **Carbonate-Silicate Weathering Thermostat** (Walker et al., 1981, *JGR*, 86, 9776;
   Berner, 2004, *The Phanerozoic Carbon Cycle*; Maher & Chamberlain, 2014, *Science*):
   - Computes map-free local chemical weathering CO2 drawdown on ice-free land cells as a
     function of surface runoff `q_runoff`, soil temperature `T_s`, and atmospheric pCO2,
     balanced against volcanic outgassing `volcanic_co2_pgc_yr` (default 0.03 Pg C/yr ~
     2.5 Tmol C/yr; optional acceleration factor for deep-time equilibrium tests).
   - Delivers exact stoichiometric riverine alkalinity (`2 mol Alk / mol CO2 weathered`)
     to surface ocean BGC (`ogcm.bgc.alk`) while updating prognostic atmospheric CO2.
2. **Analytical Milankovitch Orbital Evolution** (Berger, 1978, *JAS*, 35, 2362-2367;
   Laskar et al., 2004, *A&A*, 428, 261-285):
   - Evaluates continuous eccentricity `e(t)`, obliquity `eps(t)`, and climatic precession
     index `e * sin(varpi(t))` across multi-millennial timescales (`t_kyr` relative to J2000),
     directly driving AOBA's orbital insolation (`compute_orbital_insolation`) and dynamic
     SIA ice sheets (`icesheet.py`).

AOBA Formulation Reference: Sec. 10.6 Eq. (10.8) & Sec. 11.2 Eq. (11.4) (Silicate Weathering & Milankovitch Orbital Evolution).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.surface import SURF_LAND

SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
PGC_PER_PPMV_CO2: float = 2.124        # 1 ppmv atmospheric CO2 = 2.124 Pg C

# Silicate weathering universal physical parameters (Walker et al., 1981; Maher & Chamberlain, 2014)
WEATH_T_REF_K: float = 288.15          # Reference land temperature [K]
WEATH_T_EFOLD_K: float = 13.7          # Arrhenius e-folding scale (~60 kJ/mol activation energy) [K]
WEATH_RUNOFF_REF: float = 1.0e-5       # Reference runoff (~315 mm/yr) [kg m^-2 s^-1]
WEATH_CO2_REF_PPMV: float = 284.3      # Pre-industrial reference pCO2 [ppmv]
WEATH_K_BASE_KGC_M2S: float = 6.5e-12  # Base silicate weathering C drawdown on bare wet land (~0.03 Pg C/yr global)

# Exact Berger (1978, JAS 35, 2362-2367, Table 4 & Table 2) orbital series (epoch 1950.0 CE)
# e*sin(pi_tilde), e*cos(pi_tilde): (M_i, g_i [arcsec yr^-1], beta_i [deg at 1950.0])
_BERGER78_ECC: tuple[tuple[float, float, float], ...] = (
    (0.01860798, 4.2072050, 28.620089),
    (0.01627522, 7.3460910, 193.788772),
    (-0.01300660, 17.8572630, 308.307024),
    (0.00988829, 17.2205460, 320.199637),
    (-0.00336700, 16.8469330, 279.376984),
    (0.00333077, 5.1990790, 87.195000),
    (-0.00235400, 18.2308760, 349.129677),
    (0.00140015, 26.2167580, 128.443387),
    (0.00100700, 6.3591690, 154.143880),
    (0.00085700, 16.2100160, 291.579597),
    (0.00064990, 3.0651810, 114.512741),
    (0.00059900, 16.5838290, 332.092251),
    (0.00037800, 18.4939800, 296.414411),
    (-0.00033700, 17.2098590, 145.769910),
    (0.00027600, 18.8675930, 337.237063),
    (0.00018200, 17.4255670, 152.092288),
    (-0.00017400, 6.1860010, 126.839891),
    (-0.00012400, 18.0173610, 210.667249),
    (0.00001250, 0.6678630, 72.108838),
)
# Obliquity terms [arcsec]: (A_i [arcsec], f_i [arcsec yr^-1], delta_i [deg at 1950.0])
_BERGER78_OBL: tuple[tuple[float, float, float], ...] = (
    (-2462.2214466, 31.609974, 251.9025),
    (-857.3232075, 32.620504, 280.8325),
    (-629.3231835, 24.172203, 128.3057),
    (-414.2804924, 31.983787, 292.7252),
    (-311.7632587, 44.828336, 15.3747),
    (308.9408604, 30.973257, 263.7951),
    (-162.5533601, 43.668246, 308.4258),
    (-116.1077911, 32.246691, 240.0099),
    (101.1189923, 30.599444, 222.9725),
    (-67.6856209, 42.681324, 268.7809),
    (24.9079067, 43.836462, 316.7998),
    (22.5811241, 47.439436, 319.6024),
    (-21.1648355, 63.219948, 143.8050),
    (-15.6549876, 64.230478, 172.7351),
    (15.3936813, 1.010530, 28.9300),
)


@dataclass
class WeatheringState:
    """Prognostic geological carbon-cycle (silicate weathering + volcanism) state."""

    co2_ppmv: float
    weath_co2_pgc_yr: float = 0.0
    volc_co2_pgc_yr: float = 0.03
    alk_flux_mol_m2s: torch.Tensor | None = None  # [N_cells] riverine alkalinity flux for ocean BGC


def init_weathering_state(co2_ppmv_init: float = 284.3, volcanic_co2_pgc_yr: float = 0.03) -> WeatheringState:
    """Initialize carbonate-silicate weathering thermostat state."""
    return WeatheringState(
        co2_ppmv=max(float(co2_ppmv_init), 10.0),
        volc_co2_pgc_yr=max(float(volcanic_co2_pgc_yr), 0.0),
    )


def step_silicate_weathering(
    ws: WeatheringState,
    area_cell: torch.Tensor,
    surf_type: torch.Tensor,
    t_sfc_k: torch.Tensor,
    runoff_liq_kgm2s: torch.Tensor,
    f_snow_land: torch.Tensor,
    dt: float,
    *,
    volcanic_co2_pgc_yr: float = 0.03,
    accel_factor: float = 1.0,
    co2_ppmv_override: float | None = None,
) -> float:
    """Advance silicate-weathering thermostat & return updated global atmospheric CO2 [ppmv]."""
    if co2_ppmv_override is not None:
        ws.co2_ppmv = max(float(co2_ppmv_override), 10.0)
    dev = area_cell.device
    dtype = area_cell.dtype
    is_icefree_land = (surf_type == SURF_LAND).to(dtype) * (1.0 - torch.clamp(f_snow_land, 0.0, 1.0))

    # Walker et al. (1981) & Maher-Chamberlain (2014) kinetics: f_T * f_runoff * f_CO2
    t_clamped = torch.clamp(t_sfc_k, min=250.0, max=340.0)
    f_t = torch.exp(torch.clamp((t_clamped - WEATH_T_REF_K) / WEATH_T_EFOLD_K, min=-4.0, max=4.5))
    q_norm = torch.clamp(runoff_liq_kgm2s / WEATH_RUNOFF_REF, min=0.0, max=50.0)
    f_q = torch.pow(q_norm + 1.0e-6, 0.65)
    f_co2 = (max(ws.co2_ppmv, 10.0) / WEATH_CO2_REF_PPMV) ** 0.30

    # Local CO2 C drawdown [kg C m^-2 s^-1]
    f_w_cell = is_icefree_land * WEATH_K_BASE_KGC_M2S * f_t * f_q * f_co2

    is_mps = dev.type == "mps"
    red_dt = torch.float32 if is_mps else torch.float64
    a_r = area_cell.to(dtype=red_dt)
    if is_mps:
        a_m = torch.clamp(a_r.mean(), min=1.0)
        w_pgc_yr = float(((f_w_cell.to(dtype=red_dt) * (a_r / a_m)).sum() * (a_m * SEC_PER_YEAR * 1.0e-12)).item())
    else:
        w_pgc_yr = float((f_w_cell.to(dtype=red_dt) * a_r).sum().item() * SEC_PER_YEAR * 1.0e-12)
    ws.weath_co2_pgc_yr = w_pgc_yr
    ws.volc_co2_pgc_yr = float(volcanic_co2_pgc_yr)

    m_air = float(C.R_GAS_UNIVERSAL) / max(float(C.R_D), 1.0)
    m_air_earth = float(C.R_GAS_UNIVERSAL) / 287.04
    air_sc = max(
        (float(C.P_REF) / 1.0e5)
        * (9.79764 / max(float(C.GRAVITY), 0.1))
        * ((float(C.EARTH_RADIUS) / 6.371e6) ** 2)
        * (m_air_earth / m_air),
        1.0e-6,
    )
    pgc_per_ppmv_eff = PGC_PER_PPMV_CO2 * air_sc

    # Implicitly stabilized update for geological CO2 [ppmv] (safe even at high accel_factor!)
    dt_eff_yr = (float(dt) / SEC_PER_YEAR) * max(float(accel_factor), 1.0)
    # Linearize negative weathering feedback around current CO2: dW/dC = 0.30 * W / C
    c_cur = max(ws.co2_ppmv, 10.0)
    k_fb = (0.30 * w_pgc_yr) / (pgc_per_ppmv_eff * c_cur)
    net_rate_ppmv_yr = (ws.volc_co2_pgc_yr - w_pgc_yr) / pgc_per_ppmv_eff
    if k_fb * dt_eff_yr > 1.0e-6:
        dc = (net_rate_ppmv_yr / k_fb) * (-math.expm1(-min(k_fb * dt_eff_yr, 20.0)))
    else:
        dc = net_rate_ppmv_yr * dt_eff_yr
    ws.co2_ppmv = max(20.0, min(50000.0, c_cur + dc))

    # Stoichiometric riverine alkalinity delivery: 2 mol eq / mol C weathered = 2 / 0.012011 mol eq / kg C
    # Spread globally across ocean cells by caller (or coupled via river mouths)
    ws.alk_flux_mol_m2s = f_w_cell * (2.0 / 0.012011)
    return ws.co2_ppmv


def compute_milankovitch_orbital_params(t_kyr_from_j2000: float) -> tuple[float, float, float]:
    """Evaluate analytical Berger (1978) / Laskar (2004) Earth orbital elements at `t_kyr` relative to J2000.

    Parameters
    ----------
    t_kyr_from_j2000 : float
        Time in kiloyears relative to J2000 (e.g., `-21.0` = Last Glacial Maximum, `0.0` = present).

    Returns
    -------
    (eccentricity, obliquity_deg, perihelion_deg) : tuple[float, float, float]
        Orbital eccentricity `e in [0.0005, 0.065]`, axial tilt `eps in [22.0, 24.6]` deg,
        and longitude of perihelion `varpi in [0, 360)` deg.
    """
    t = float(t_kyr_from_j2000) * 1000.0 + 50.0  # years relative to Berger (1978) 1950.0 CE epoch
    es = sum(m * math.sin(math.radians(g * t / 3600.0 + b)) for m, g, b in _BERGER78_ECC)
    ec = sum(m * math.cos(math.radians(g * t / 3600.0 + b)) for m, g, b in _BERGER78_ECC)
    ecc = max(0.0005, min(0.065, math.hypot(es, ec)))

    obl_raw = 23.320556 + sum(
        (a / 3600.0) * math.cos(math.radians(f * t / 3600.0 + d)) for a, f, d in _BERGER78_OBL
    )
    obl_deg = max(21.8, min(24.8, obl_raw))

    psi_deg = (50.439273 * t) / 3600.0 + 3.392506
    varpi_deg = (math.degrees(math.atan2(es, ec)) + psi_deg + 180.0) % 360.0
    return ecc, obl_deg, varpi_deg
