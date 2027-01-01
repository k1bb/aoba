"""Prognostic Stable Water Isotopes (H2^18O and HDO) for Paleoclimate Ice-Core Comparison.

Tracks the VSMOW-normalized heavy isotopologues `q_n_18o` and `q_n_hdo` `[Nz, N_cells]` of non-precipitating water
(vapor + cloud, `q_n`), advected conservatively by AOBA's fused SCVT FCT solver alongside `q_n`:
    R_i = q_n_i / q_n,   delta_i [permil] = (R_i - 1) * 1000   (relative to VSMOW = 1.0)
Cloud is taken in equilibrium with the vapor of its layer. Carrying the sum keeps phase changes inside a layer and the
transport of cloud from creating isotopes; cloud and vapor are told apart only where condensate forms or falls.

Physical Parameterizations & References
---------------------------------------
1. **Liquid-Vapor Equilibrium Fractionation** (Majoube, 1971, *J. Chim. Phys.*, 68, 1423-1436):
   - ln(alpha_l^18) = 1137/T^2 - 0.4156/T - 0.0020667
   - ln(alpha_l^D)  = 24844/T^2 - 76.248/T + 0.052612
2. **Ice-Vapor Equilibrium & Supersaturation Kinetic Fractionation**
   (Majoube, 1971; Merlivat & Nief, 1967, *Tellus*, 19, 122; Jouzel & Merlivat, 1984, *JGR*, 89):
   - ln(alpha_i^18) = 11.839/T - 0.028224
   - ln(alpha_i^D)  = 16288/T^2 - 0.0934
   - Kinetic supersaturation damping `S_i = 1.0 - 0.0042 * (T - 273.15)` below freezing reproduces
     Antarctic/Greenland d-excess (`d = dD - 8 * d18O`).
3. **Craig & Gordon (1965) / Merlivat & Jouzel (1979) Marine Evaporation Fractionation**:
   - Ocean surface isotopic ratio `R_ocn = 1.0` (0 permil VSMOW) with kinetic diffusivity
     factors (`k_18 = 0.006`, `k_D = 0.0053`), producing realistic marine vapor `~ -11 permil`.
   - The humidity `h` is relative to saturation at the sea-surface temperature (`ocean_surface_humidity`).
4. **Convection, Condensation & Rain From the Host's Own Water Fluxes** (Stewart, 1975, *JGR*, 80, 1133):
   - Where the CRM closure runs, isotopes follow its updraft, compensating subsidence, layer condensate, fallout and
     rain evaporation layer by layer (`WATER_FLUX_PLANES`, `_step_convective_isotopes_core`).
   - There the isotopes of suspended precipitation (`q_p_18o`, `q_p_hdo`) are prognostic and transported with `q_p`.
   - Evaporating raindrops are colder than the air: their humidity and equilibrium factor are those at the drop surface
     temperature of a steady heat balance (`evaporating_drop_surface`).
   - Elsewhere condensation is the net column sink of `q_n`, spread over a fixed mid-level weight.
5. **Land Water Stores** (Craig & Gordon, 1965, over the top soil layer):
   - Canopy water, snow, soil layers and aquifer carry prognostic ratios moved by the host's own land water budget
     (`LAND_WATER_PLANES`, `_land_isotope_sources`, `_land_isotope_update`).
6. **Lakes, Rivers & Irrigation**:
   - Lakes and river channels carry prognostic ratios moved by the host's lake step, river routing and irrigation
     (`INLAND_WATER_PLANES`, `_lake_isotope_sources`, `_inland_isotope_update`); lakes evaporate after Craig & Gordon.
7. **Conservative Flux-Form Column Transport, Condensation & Snow/Ice-Core Archiving**:
   - The host MYNN `K_h` adds the two-way turbulent exchange of isotopes between layers (`turbulent_exchange_mass`).
   - Every water flux (evaporation, net inter-layer flux, net condensation, precipitation, raindrop
     exchange) carries isotopes, solved implicitly as a diagonally dominant tridiagonal system without
     ratio clamps, so `dI = R_evap E - R_precip P - R_cond S` closes to round-off (`S` = storage of suspended precipitation).
   - Archives snowfall `d18o_snow_permil` & `dd_snow_permil` for direct proxy comparison with ice cores.

AOBA Formulation Reference: Sec. 10.7, Eqs. (10.9)-(10.25) (Prognostic 3D H2^18O/HDO, Craig-Gordon & flux-form condensation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import torch

from aoba import constants as C
from aoba.runtime import maybe_cuda_compile
from aoba.surface import N_SOIL_LAYERS, SURF_ICESHEET, SURF_LAND, SURF_OCEAN
from aoba.thermodynamics import esat_liquid

if TYPE_CHECKING:
    from aoba.lakes import DynamicLakeState

# Kinetic evaporation factors over open ocean (Merlivat & Jouzel, 1979, JGR, 84, 5029)
K_KIN_18O_SMOOTH: float = 0.0060   # Smooth regime (U_10 < 7 m s^-1)
K_KIN_18O: float = 0.0060          # Backward-compatible alias
K_KIN_HDO: float = 0.00528         # 0.88 * K_KIN_18O_SMOOTH (Merlivat, 1978)
U10_ROUGH_SWITCH_MS: float = 7.0   # Aerodynamic smooth-to-rough ocean transition [m s^-1]
K_KIN_18O_SOIL: float = 0.0120     # Bare-soil diffusive boundary-layer kinetic factor (Mathieu & Bariac, 1996)
K_KIN_D_OVER_18: float = 0.88      # Merlivat (1978) ratio k_D / k_18
# Ratio diffusivity ratios D_light / D_heavy for snow kinetic supersaturation (Jouzel & Merlivat, 1984)
DIFF_RATIO_18O: float = 1.0285
DIFF_RATIO_HDO: float = 1.0251
ISO_ICE_SUPERSAT_SLOPE: float = 0.0042  # Jouzel & Merlivat (1984) snow kinetic supersaturation slope [K^-1]
# Below-cloud raindrop diffusive kinetic ratios (D_light / D_heavy)^0.58 (Stewart, 1975, JGR, 80, 1133)
KAPPA_DROP_18O: float = 1.0285 ** 0.58   # = 1.01645
KAPPA_DROP_HDO: float = 1.0251 ** 0.58   # = 1.01449
Z_COND_TOP_M: float = 14000.0      # Top of the net-condensation layer [m above ground]
Z_SUBCLOUD_M: float = 1500.0       # Depth of the vapor reservoir exchanging isotopes with falling rain [m]
ONE_MINUS_H_DROP_MIN: float = 1.0e-3   # Floor of 1 - h at the drop surface, where the Stewart (1975) solution is singular
ISO_RAIN_REEVAP_KGM2S: float = 1.5e-4  # Reference rain intensity (~13 mm/day) for sub-cloud re-evaporation (Risi et al., 2008)
RAIN_REEVAP_PREF_KGM2S: float = ISO_RAIN_REEVAP_KGM2S  # Backward-compatible alias


def recompute_derived_constants() -> None:
    """Recompute derived kinetic fractionation constants after primary isotope updates."""
    global KAPPA_DROP_18O, KAPPA_DROP_HDO, RAIN_REEVAP_PREF_KGM2S, K_KIN_D_OVER_18, K_KIN_18O
    K_KIN_18O = K_KIN_18O_SMOOTH
    K_KIN_D_OVER_18 = K_KIN_HDO / max(K_KIN_18O_SMOOTH, 1.0e-6)
    KAPPA_DROP_18O = DIFF_RATIO_18O ** 0.58
    KAPPA_DROP_HDO = DIFF_RATIO_HDO ** 0.58
    RAIN_REEVAP_PREF_KGM2S = ISO_RAIN_REEVAP_KGM2S
MELT_HALF_WIDTH_K: float = 2.0     # Falling precipitation turns from ice to liquid across T_FREEZE -/+ this width [K]
MAX_PLUME_SUBSTEPS: int = 32       # Cap on the explicit sub-steps of the convective isotope transport
# Water made by stratospheric CH4 oxidation: hydrogen of tropospheric CH4 (dD ~ -86 permil; Quay et al., 1999, GBC,
# 13, 445) and oxygen of atmospheric O2 (d18O = +23.5 permil; Kroopnick & Craig, 1972, Science, 175, 54)
D18O_CH4_WATER: float = 23.5
DD_CH4_WATER: float = -86.0
# Sea ice frozen from seawater: ice-water equilibrium enrichment (Lehmann & Siegenthaler, 1991, J. Glaciol., 37, 23)
EPS_SEAICE_18O: float = 2.91e-3
EPS_SEAICE_HDO: float = 21.2e-3

# Planes of the host closure's `water_flux` `[15, Nz, N_cells]` (interface planes: face between layers k and k + 1)
WATER_FLUX_PLANES: tuple[str, ...] = (
    "q_tot",         # total non-precipitating water after turbulent mixing [kg kg^-1]
    "m_up",          # updraft air mass crossing the interface per step [kg m^-2]
    "w_keep",        # share of that mass coming from the updraft below (the rest is entrained from layer k)
    "dq_cond_u",     # condensate in the updraft [kg kg^-1 of updraft]
    "dq_out_u",      # part of it that falls out as precipitation into layer k + 1 [kg kg^-1 of updraft]
    "t_up",          # updraft temperature [K]
    "q_cond",        # layer condensate after transport, before fallout [kg kg^-1]
    "q_out",         # part of it turned into precipitation [kg kg^-1]
    "p_fall",        # precipitation released from the layer per step [kg m^-2]
    "dq_evap",       # evaporation of falling precipitation in the layer [kg kg^-1]
    "t_cond",        # temperature at which the layer condensate forms [K]
    "f_cld",         # layer cloud fraction [-]
    "m_sed_i",       # cloud-ice mass settling downward across bottom face of layer k per step [kg m^-2] (>= 0 at k=0 for surface ice fallout)
    "m_sed_p",       # suspended-only precipitation mass settling downward across bottom face of layer k per step [kg m^-2] (0 at k=0)
    "dm_melt_i",     # cloud-ice mass melted into liquid precipitation in layer k per step [kg m^-2]
)

# Planes of `land_water` `[34, N_cells]`: stores in kg m^-2 before and after the host surface step, and fluxes per step
N_LAND_STORES: int = N_SOIL_LAYERS + 3   # canopy water, snow, soil layers (liquid + ice), aquifer
LAND_WATER_PLANES: tuple[str, ...] = (
    *(f"w_old_{k}" for k in range(N_LAND_STORES)), *(f"w_new_{k}" for k in range(N_LAND_STORES)),
    "rain", "snow",                            # precipitation that fell on the land [kg m^-2]
    "rain_thru", "melt", "e_soil", "dew_gnd",  # throughfall, snowmelt, soil evaporation, liquid dew on the ground
    *(f"uptake_{k}" for k in range(N_SOIL_LAYERS)),
    "runoff_sfc", "runoff_sub", "runoff_ice",
    "subl_seaice_snow", "subl_seaice_bare",    # sublimation on sea ice: of its snow, of bare ice beyond it (ocean cells)
    "frost_seaice", "frost_seaice_t",          # frost on sea ice, and frost times the ice surface temperature [K]
)

# Planes of `inland_water` `[13, N_cells]`: lakes [kg m^-2 of the cell], rivers [kg] and irrigation [kg m^-2] of one step
INLAND_WATER_PLANES: tuple[str, ...] = (
    "lake_new", "lake_precip", "lake_evap",    # lake water (liquid, ice and snow) after the surface step, its P and E
    "lake_t_sfc", "lake_frozen",               # lake surface temperature [K], 1 where the lake is ice-covered
    "is_basin",                                # 1 where runoff and rivers enter a lake first
    "river_old", "river_runoff", "river_out", "river_spill",
    "irrig_0", "irrig_1",                      # river water added to the two top soil layers
    "area",                                    # cell area [m^2]
)


@dataclass
class WaterIsotopeState:
    """Prognostic 3D atmospheric H2^18O / HDO fields (vapor + cloud) & precipitation/ice-core archives."""

    q_n_18o: torch.Tensor              # [Nz, N_cells] VSMOW-normalized H2^18O in vapor + cloud [kg kg^-1]
    q_n_hdo: torch.Tensor              # [Nz, N_cells] VSMOW-normalized HDO in vapor + cloud [kg kg^-1]
    d18o_precip_permil: torch.Tensor   # [N_cells] instantaneous precipitation d18O [permil VSMOW]
    dd_precip_permil: torch.Tensor     # [N_cells] instantaneous precipitation dD [permil VSMOW]
    dexcess_permil: torch.Tensor       # [N_cells] precipitation deuterium excess d = dD - 8*d18O [permil]
    d18o_snow_permil: torch.Tensor     # [N_cells] accumulated snowpack/ice-core d18O archive [permil]
    dd_snow_permil: torch.Tensor       # [N_cells] accumulated snowpack/ice-core dD archive [permil]
    snow_iso_weight: torch.Tensor      # [N_cells] cumulative snowfall mass weight [kg m^-2]
    x_land_18o: torch.Tensor | None = None   # [N_LAND_STORES, N_cells] H2^18O anomaly R - 1 of each land water store
    x_land_hdo: torch.Tensor | None = None   # [N_LAND_STORES, N_cells] HDO anomaly R - 1 of each land water store
    x_lake_18o: torch.Tensor | None = None   # [2, N_cells] H2^18O anomaly R - 1 of lake water and its rounding compensation
    x_lake_hdo: torch.Tensor | None = None   # [2, N_cells] the same for HDO
    x_river_18o: torch.Tensor | None = None  # [N_cells] H2^18O anomaly R - 1 of river water (at sea: of the mouth inflow)
    x_river_hdo: torch.Tensor | None = None  # [N_cells] the same for HDO
    q_p_18o: torch.Tensor | None = None      # [Nz, N_cells] VSMOW-normalized H2^18O in suspended precipitation `q_p` [kg kg^-1]
    q_p_hdo: torch.Tensor | None = None      # [Nz, N_cells] the same for HDO


def ocean_surface_humidity(
    q_v_0: torch.Tensor,       # [N_cells] lowest-layer vapor [kg kg^-1]
    t_ocean: torch.Tensor,     # [N_cells] open-water surface temperature [K]
    pres_0: torch.Tensor,      # [N_cells] lowest-layer mid-point pressure [Pa]
    rho_d_0: torch.Tensor,     # [N_cells] lowest-layer dry density [kg m^-3]
    dz_0: torch.Tensor,        # [N_cells] lowest-layer thickness [m]
    activity: float = 0.98,    # lowering of the saturation vapor pressure by sea salt (1 for fresh water)
) -> torch.Tensor:
    """Return the Craig-Gordon humidity `h = q_v / q_sat(SST)`, with the same seawater `q_sat` as the bulk evaporation.

    `h` must be the ratio that drives `E ~ q_sat(SST) (1 - h)`. The relative humidity of the air itself is much
    higher in cold-air outbreaks over warm water and would make the evaporated vapor too heavy with too low d-excess.
    """
    pres_sfc = pres_0 + 0.5 * C.GRAVITY * rho_d_0 * (1.0 + q_v_0) * dz_0
    e_s = esat_liquid(t_ocean)
    q_s = activity * C.EPS_WATER * e_s / torch.clamp(pres_sfc - e_s, min=0.1 * pres_sfc)
    return torch.clamp(q_v_0, min=0.0) / q_s


def turbulent_exchange_mass(
    k_h_int: torch.Tensor,     # [Nz-1, N_cells] MYNN eddy diffusivity at interior faces [m^2 s^-1]
    q_n_mix: torch.Tensor,     # [Nz, N_cells] water (vapor + cloud) right after the MYNN mixing [kg kg^-1]
    rho_d: torch.Tensor,       # [Nz, N_cells] dry density used by MYNN [kg m^-3]
    z_c: torch.Tensor,         # [Nz, N_cells] layer mid-point height [m]
    dt: float,
) -> torch.Tensor:
    """Return the water mass swapped both ways across each interior face by turbulence `[Nz-1, N_cells]` [kg m^-2].

    MYNN mixes water with the flux `c (q_k - q_{k+1})`, `c = dt rho K_h / dz`. The matching isotope flux
    `c (q_k R_k - q_{k+1} R_{k+1})` equals that net flux carrying the upwind ratio plus the two-way exchange
    `c min(q_k, q_{k+1}) (R_k - R_{k+1})`. The net part is already in the column water budget; this is the rest.
    """
    c = float(dt) * 0.5 * (rho_d[1:] + rho_d[:-1]) * k_h_int / torch.clamp(z_c[1:] - z_c[:-1], min=1.0)
    return c * torch.clamp(torch.minimum(q_n_mix[1:], q_n_mix[:-1]), min=0.0)


# AOBA Formulation Eqs. (10.9)-(10.10)
def equilibrium_fractionation_factors(
    temp_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(alpha_18_eff, alpha_d_eff, alpha_liq_18, alpha_liq_d)` at temperature `temp_k` [K].

    Blends liquid (Majoube, 1971) and ice (Merlivat & Nief, 1967 + Jouzel & Merlivat, 1984 kinetic)
    across the mixed-phase window `[253.15, 273.15] K`.
    """
    t = torch.clamp(temp_k, min=190.0, max=330.0)
    inv_t = 1.0 / t
    inv_t2 = inv_t * inv_t

    a_l18 = torch.exp(1137.0 * inv_t2 - 0.4156 * inv_t - 0.0020667)
    a_ld = torch.exp(24844.0 * inv_t2 - 76.248 * inv_t + 0.052612)

    a_i18_eq = torch.exp(11.839 * inv_t - 0.028224)
    a_id_eq = torch.exp(16288.0 * inv_t2 - 0.0934)

    # Jouzel & Merlivat (1984) supersaturation kinetic factor for ice crystal deposition
    s_ice = 1.0 + ISO_ICE_SUPERSAT_SLOPE * torch.clamp(C.T_FREEZE - t, min=0.0, max=60.0)
    a_i18 = a_i18_eq * (s_ice / (1.0 + a_i18_eq * (s_ice - 1.0) * DIFF_RATIO_18O))
    a_id = a_id_eq * (s_ice / (1.0 + a_id_eq * (s_ice - 1.0) * DIFF_RATIO_HDO))

    f_liq = torch.clamp((t - C.T_ICE_ALL) / (C.T_FREEZE - C.T_ICE_ALL), 0.0, 1.0)
    a_18_eff = f_liq * a_l18 + (1.0 - f_liq) * a_i18
    a_d_eff = f_liq * a_ld + (1.0 - f_liq) * a_id
    return a_18_eff, a_d_eff, a_l18, a_ld


# AOBA Formulation Eq. (10.17a)
def evaporating_drop_surface(
    temp: torch.Tensor,    # air temperature [K]
    rho_v: torch.Tensor,   # water vapor density of the air [kg m^-3], not clamped to a range of humidity
    rho_d: torch.Tensor,   # dry air density [kg m^-3]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the surface temperature `T_s` [K] of a falling raindrop and `1 - h_s`, `h_s = rho_v / rho_sat(T_s)`.

    The drop is in steady heat balance, `K (T - T_s) = L D [rho_sat(T_s) - rho_v]`, with equal ventilation of heat and
    vapor. Stewart (1975) and Graf et al. (2019, Eqs. A18-A20) define humidity and equilibrium fractionation of rain
    evaporation at `T_s`. In saturated air `T_s = T`. `K` and `D` after Pruppacher & Klett (1997, Ch. 13).
    """
    t = torch.clamp(temp, min=160.0)
    rs = esat_liquid(t) / (C.R_V * t)
    rv = torch.minimum(torch.clamp(rho_v, min=0.0), rs)
    pres = (torch.clamp(rho_d, min=1.0e-6) * C.R_D + rv * C.R_V) * t
    diff_v = 2.11e-5 * torch.pow(t / C.T_FREEZE, 1.94) * (101325.0 / pres)
    b = torch.clamp(0.024 + 7.5e-5 * (t - C.T_FREEZE), min=0.010) / (C.L_V0 * diff_v)
    ts = t
    for _ in range(4):  # Newton steps from above converge without overshoot: the balance is convex in T_s
        ts = ts - (rs - rv - b * (t - ts)) / (rs * (C.L_V0 / (C.R_V * ts * ts) - 1.0 / ts) + b)
        rs = esat_liquid(ts) / (C.R_V * ts)
    return ts, torch.clamp((rs - rv) / rs, ONE_MINUS_H_DROP_MIN, 0.75)


def init_water_isotope_state(q_n: torch.Tensor) -> WaterIsotopeState:
    """Initialize 3D H2^18O / HDO of total water `q_n` near marine equilibrium (`-12 permil` d18O, `-86 permil` dD)."""
    qn_pos = torch.clamp(q_n, min=0.0)
    nc = q_n.shape[1]
    dev = q_n.device
    dtype = q_n.dtype
    z = torch.zeros((nc,), device=dev, dtype=dtype)
    return WaterIsotopeState(
        q_n_18o=qn_pos * 0.988,   # -12 permil VSMOW
        q_n_hdo=qn_pos * 0.914,   # -86 permil VSMOW (d-excess = +10 permil)
        d18o_precip_permil=torch.full((nc,), -5.0, device=dev, dtype=dtype),
        dd_precip_permil=torch.full((nc,), -30.0, device=dev, dtype=dtype),
        dexcess_permil=torch.full((nc,), 10.0, device=dev, dtype=dtype),
        d18o_snow_permil=torch.full((nc,), -20.0, device=dev, dtype=dtype),
        dd_snow_permil=torch.full((nc,), -150.0, device=dev, dtype=dtype),
        snow_iso_weight=z.clone(),
    )


def init_suspended_precip_isotopes(iso: WaterIsotopeState, q_p: torch.Tensor, q_n: torch.Tensor, temp: torch.Tensor) -> None:
    """Start the isotopes of suspended precipitation `q_p` as condensate in equilibrium with the water of its layer.

    Only needed once, after a cold start or an older checkpoint: `q_p` is renewed by falling and forming within hours.
    """
    a18, ad, _, _ = equilibrium_fractionation_factors(temp)
    q_s = torch.clamp(q_n, min=1.0e-12)
    has_n = q_n > 1.0e-12
    qp = torch.clamp(q_p, min=0.0)
    iso.q_p_18o = qp * a18 * torch.where(has_n, iso.q_n_18o / q_s, torch.full_like(q_n, 0.988))
    iso.q_p_hdo = qp * ad * torch.where(has_n, iso.q_n_hdo / q_s, torch.full_like(q_n, 0.914))


def init_land_isotopes(iso: WaterIsotopeState, t_ground: torch.Tensor) -> None:
    """Start every land water store, lakes and rivers from the local meteoric water implied by the deep-ground temperature [K].

    Uses `d18O = 0.69 T - 13.6` (Dansgaard, 1964, Tellus, 16, 436; T in deg C), capped at -4 permil where it does not
    hold, and the meteoric line `dD = 8 d18O + 10`. This is an initial guess only: soil water forgets it within about
    a year, the aquifer and large lakes within their own (longer) turnover times. Stores already present are kept.
    """
    d18 = torch.clamp(0.69 * (t_ground - C.T_FREEZE) - 13.6, -50.0, -4.0)
    for tag, x in (("18o", 1.0e-3 * d18), ("hdo", 1.0e-3 * (8.0 * d18 + 10.0))):
        if getattr(iso, f"x_land_{tag}") is None:
            setattr(iso, f"x_land_{tag}", x.unsqueeze(0).repeat(N_LAND_STORES, 1))
        if getattr(iso, f"x_lake_{tag}") is None:
            setattr(iso, f"x_lake_{tag}", torch.stack([x, torch.zeros_like(x)], dim=0))
        if getattr(iso, f"x_river_{tag}") is None:
            setattr(iso, f"x_river_{tag}", x.clone())


def pack_land_water(
    w_old: torch.Tensor,          # [N_LAND_STORES, N_sub] stores before the host surface step (`land_water_stores`)
    w_new: torch.Tensor,          # [N_LAND_STORES, N_sub] stores after it
    rain: torch.Tensor,           # [N_sub] rain and snow used by that surface step [kg m^-2 s^-1]
    snow: torch.Tensor,
    flux: torch.Tensor,           # [8 + N_SOIL, N_sub] `land_water_flux_planes` + `seaice_water_planes` [kg m^-2 s^-1]
    runoff_sfc: torch.Tensor,
    runoff_total: torch.Tensor,
    runoff_ice: torch.Tensor,
    dt: float,
    land_share: torch.Tensor | None = None,  # [N_sub] share of the tile not covered by lakes
) -> torch.Tensor:
    """Stack the host land and sea-ice water budget of one step as `LAND_WATER_PLANES` `[34, N_sub]` [kg m^-2]."""
    n_lf = 4 + N_SOIL_LAYERS
    f = torch.cat([
        torch.stack([rain, snow], dim=0), flux[:n_lf],
        torch.stack([runoff_sfc, runoff_total - runoff_ice - runoff_sfc, runoff_ice], dim=0), flux[n_lf:],
    ], dim=0) * float(dt)
    if land_share is not None:
        return torch.cat([w_old * land_share, w_new * land_share, f * land_share], dim=0)
    return torch.cat([w_old, w_new, f], dim=0)


def lake_water_record(
    lake: DynamicLakeState, precip: torch.Tensor, f_lake: torch.Tensor, frozen: torch.Tensor, area: torch.Tensor, dt: float,
) -> dict[str, torch.Tensor]:
    """Lake planes of `INLAND_WATER_PLANES` right after the host lake step, `[N_cells]` each.

    `f_lake` and `frozen` (1 where ice-covered) are those before that step. `precip` is in kg m^-2 s^-1.
    """
    return dict(
        lake_new=1000.0 * lake.v_lake_m3 / area + lake.swe_ice * lake.f_lake,
        lake_precip=f_lake * precip * float(dt),
        lake_evap=f_lake * lake.evap * float(dt),
        lake_t_sfc=torch.where(frozen > 0.5, lake.t_ice, lake.t_ml),
        lake_frozen=frozen,
    )


def pack_inland_water(record: dict[str, torch.Tensor], area: torch.Tensor) -> torch.Tensor:
    """Stack `record` as `INLAND_WATER_PLANES` `[13, N_cells]`; what the host did not run is zero."""
    zero = torch.zeros_like(area)
    rec = {"lake_t_sfc": torch.full_like(area, C.T_FREEZE), **record, "area": area}
    return torch.stack([rec.get(name, zero) for name in INLAND_WATER_PLANES], dim=0)


def precip_isotope_step_terms(iso: WaterIsotopeState, precip: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return `P`, `P d18O` and `P dD` of one step, to be summed over time for precipitation-weighted means.

    `precip` is the total surface precipitation [kg m^-2 s^-1]. Steps at or below the 1e-8 threshold of the isotope
    step carry no weight, because `d18o_precip_permil` then still holds the value of the last wet step.
    """
    p = torch.where(precip > 1.0e-8, precip, torch.zeros_like(precip))
    return {"iso_p": p, "iso_p_d18o": p * iso.d18o_precip_permil, "iso_p_dd": p * iso.dd_precip_permil}


def inland_isotope_step_terms(
    iso: WaterIsotopeState, discharge_m3s: torch.Tensor | None, f_lake: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Return the river and lake terms of one step, to be summed over time for `inland_isotope_means`."""
    out: dict[str, torch.Tensor] = {}
    if discharge_m3s is not None and iso.x_river_18o is not None and iso.x_river_hdo is not None:
        q = discharge_m3s
        out.update(iso_riv_q=q, iso_riv_d18o=1000.0 * q * iso.x_river_18o, iso_riv_dd=1000.0 * q * iso.x_river_hdo)
    if f_lake is not None and iso.x_lake_18o is not None and iso.x_lake_hdo is not None:
        out.update(
            iso_lak_f=f_lake, iso_lak_d18o=1000.0 * f_lake * iso.x_lake_18o[0], iso_lak_dd=1000.0 * f_lake * iso.x_lake_hdo[0]
        )
    return out


def inland_isotope_means(sums: dict[str, torch.Tensor], count: int) -> dict[str, torch.Tensor]:
    """Turn summed `inland_isotope_step_terms` into output fields; NaN where there is no river or lake.

    River deltas are weighted by discharge and lake deltas by lake area.
    """
    out: dict[str, torch.Tensor] = {}
    for key, name in (("riv", "river"), ("lak", "lake")):
        weight = sums.get("iso_riv_q" if key == "riv" else "iso_lak_f")
        if weight is None:
            continue
        w_nan = torch.where(weight > 0.0, weight, torch.full_like(weight, float("nan")))
        out[f"d18o_{name}_permil"] = sums[f"iso_{key}_d18o"] / w_nan
        out[f"dd_{name}_permil"] = sums[f"iso_{key}_dd"] / w_nan
        if key == "riv":
            out["river_discharge_m3s"] = weight / float(max(count, 1))
    return out


def precip_weighted_isotope_means(sums: dict[str, torch.Tensor], count: int) -> dict[str, torch.Tensor]:
    """Turn `count` summed steps of `precip_isotope_step_terms` into output fields; ratios are NaN where it stayed dry.

    The result combines exactly: the mean over several months is `sum(P delta) / sum(P)` with
    `P = precip_iso_mm_day` times the month length.
    """
    p = sums["iso_p"]
    p_nan = torch.where(p > 0.0, p, torch.full_like(p, float("nan")))
    d18o, dd = sums["iso_p_d18o"] / p_nan, sums["iso_p_dd"] / p_nan
    return {
        "precip_iso_mm_day": p * (C.SECONDS_PER_DAY / float(max(count, 1))),
        "d18o_precip_pw_permil": d18o,
        "dd_precip_pw_permil": dd,
        "dexcess_precip_pw_permil": dd - 8.0 * d18o,
    }


def _step_water_isotopes_core(
    q_n_18o: torch.Tensor,
    q_n_hdo: torch.Tensor,
    d18o_precip: torch.Tensor,
    dd_precip: torch.Tensor,
    d18o_snow: torch.Tensor,
    dd_snow: torch.Tensor,
    snow_iso_weight: torch.Tensor,
    q_n: torch.Tensor,
    temp_c: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    t_sfc: torch.Tensor,
    evap_cell: torch.Tensor,
    rain_cell: torch.Tensor,
    snow_cell: torch.Tensor,
    dt: float,
    rh_sfc: torch.Tensor | None,
    u10_cell: torch.Tensor | None,
    lai_cell: torch.Tensor | None,
    qn_old: torch.Tensor | None = None,
    h_ocn: torch.Tensor | None = None,
    mix_m: torch.Tensor | None = None,
    land_src: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Pure-tensor, flux-form water isotope update (PyTorch twin of the `water_isotopes_col` GPU kernel).

    The column water change `qn_old -> q_n` is decomposed into surface evaporation, net inter-layer
    fluxes and net condensation, and each of those water fluxes carries isotopes. The column isotope
    inventory `I` therefore satisfies, to round-off and for both isotopologues,
        I_new - I_old = R_evap * E - R_precip * P - R_cond * S,   S = E - P - (V_new - V_old)
    where `S` is the column storage change of (isotopically untracked) suspended precipitation.

    `land_src` `[4, N]` = `(s_18, b_18, s_D, b_D)` gives the anomaly flux `s - b X_0` from land (`_land_isotope_sources`).
    The last two results are `X_0 = R_0 - 1` of the lowest layer that this flux sees.
    """
    dtype = q_n.dtype
    nz = int(q_n.shape[0])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    z_mid = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
    z0 = torch.zeros_like(t_sfc)

    a18_eff, ad_eff, _, _ = equilibrium_fractionation_factors(temp_c)
    _, _, a18_sfc, ad_sfc = equilibrium_fractionation_factors(t_sfc)

    # 1. Water budget of the column [kg m^-2 per step]
    m_new = torch.clamp(q_n, min=0.0) * dm
    evap_m = evap_cell * float(dt)
    e_pos = torch.clamp(evap_m, min=0.0)
    dew = torch.clamp(-evap_m, min=0.0)
    rain_m = torch.clamp(rain_cell, min=0.0) * float(dt)
    snow_m = torch.clamp(snow_cell, min=0.0) * float(dt)
    precip_m = rain_m + snow_m

    # Vertical distribution of net condensation (tropospheric, mid-level weighted; sums to 1)
    is_trop_f = (z_mid < Z_COND_TOP_M).to(dtype)
    w_raw = m_new * is_trop_f * torch.clamp(z_mid / 1500.0, 0.2, 1.0) * torch.exp(-z_mid / 6000.0)
    w_raw = torch.cat([w_raw[:1] + 1.0e-12, w_raw[1:]], dim=0)
    w_cond = w_raw / w_raw.sum(dim=0)

    if qn_old is not None:
        m_old = torch.clamp(qn_old, min=0.0) * dm
        i18_old = q_n_18o * dm
        id_old = q_n_hdo * dm
        c_tot = evap_m - (m_new - m_old).sum(dim=0)
        c_k = c_tot.unsqueeze(0) * w_cond
        # Net upward water mass through the lower face of each layer, accumulated downward from F_top = 0
        f_lo = torch.flip(torch.cumsum(torch.flip((m_new - m_old) + c_k, dims=[0]), dim=0), dims=[0])
    else:
        # No pre-physics water: precipitation storage is taken as zero and water is replenished in place
        c_tot = precip_m
        c_k = c_tot.unsqueeze(0) * w_cond
        m_old = m_new + c_k
        m_old = torch.cat([torch.clamp(m_old[:1] - evap_m.unsqueeze(0), min=0.0), m_old[1:]], dim=0)
        q_safe = torch.clamp(q_n, min=1.0e-12)
        i18_old = (q_n_18o / q_safe) * m_old
        id_old = (q_n_hdo / q_safe) * m_old
        f_lo = torch.zeros_like(m_new)

    # Interior faces only: in_up = inflow from the layer below, in_dn = inflow from the layer above
    in_up = torch.cat([torch.zeros_like(f_lo[:1]), torch.clamp(f_lo[1:], min=0.0)], dim=0)
    in_dn = torch.cat([torch.clamp(-f_lo[1:], min=0.0), torch.zeros_like(f_lo[:1])], dim=0)
    if mix_m is not None:  # turbulent two-way exchange: equal and opposite water fluxes
        in_up = torch.cat([in_up[:1], in_up[1:] + mix_m], dim=0)
        in_dn = torch.cat([in_dn[:-1] + mix_m, in_dn[-1:]], dim=0)
    c_pos = torch.clamp(c_k, min=0.0)
    c_neg = torch.clamp(-c_k, min=0.0)

    # 2. Surface evaporation ratio, linear in lowest-layer vapor: R_evap = A - B * R_0
    #    (Craig & Gordon, 1965; Merlivat & Jouzel, 1979)
    is_ocn = (surf_type == SURF_OCEAN).to(dtype)
    h_rel = torch.clamp(rh_sfc, 0.25, 0.94) if rh_sfc is not None else torch.full_like(t_sfc, 0.78)
    one_m_h = torch.clamp(1.0 - h_rel, min=0.06)
    h_o = torch.clamp(h_ocn, 0.05, 0.94) if h_ocn is not None else h_rel
    k18_ocn = _k18_open_water(u10_cell, t_sfc)
    f_bare = torch.exp(-0.5 * torch.clamp(lai_cell, min=0.0)) if lai_cell is not None else z0

    # 3. Below-cloud raindrop factors (Stewart, 1975; Risi et al., 2008)
    h_sub = torch.clamp(rh_sfc, 0.25, 0.98) if rh_sfc is not None else torch.full_like(t_sfc, 0.78)
    one_m_hs = torch.clamp(1.0 - h_sub, min=0.02)
    # Fractionation sees the humidity and temperature at the drop surface; the empirical f_reevap and f_eq keep `h_sub`
    t_0 = torch.clamp(temp_c[0], min=160.0)
    rh_0 = rh_sfc if rh_sfc is not None else h_sub
    t_drop, one_m_hd = evaporating_drop_surface(t_0, rh_0 * esat_liquid(t_0) / (C.R_V * t_0), rho_d[0])
    _, _, a18_d, ad_d = equilibrium_fractionation_factors(t_drop)
    rain_rate = torch.clamp(rain_cell, min=0.0)
    f_rain_share = torch.where(precip_m > 1.0e-12, rain_m / torch.clamp(precip_m, min=1.0e-12), z0)
    f_reevap = f_rain_share * torch.clamp(
        0.35 * one_m_hs / (1.0 + rain_rate / ISO_RAIN_REEVAP_KGM2S), min=0.0, max=0.45
    )
    ln_fdrop = torch.log(1.0 - f_reevap)
    f_eq = f_rain_share * torch.clamp(rain_rate / (rain_rate + RAIN_REEVAP_PREF_KGM2S), min=0.0, max=0.85) * h_sub
    is_sub = torch.cat([torch.ones_like(z_mid[:1]), (z_mid[1:] < Z_SUBCLOUD_M).to(dtype)], dim=0)
    m_sub = torch.clamp((m_new * is_sub).sum(dim=0), min=1.0e-9)

    def _solve(
        i_old: torch.Tensor, a_eff: torch.Tensor, a_l0: torch.Tensor, a_sfc: torch.Tensor,
        k_ocn: torch.Tensor, k_soil: float, kappa: float, d_precip: torch.Tensor, r_lo: float, r_hi: float,
        land: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r_soil = torch.clamp(1.0 + 0.85 * d_precip * 1.0e-3, r_lo, r_hi)
        cg_ocn = (1.0 - k_ocn) / torch.clamp(1.0 - h_o, min=0.06)
        cg_soil = f_bare * (1.0 - k_soil) / one_m_h
        ev_a = is_ocn * cg_ocn / a_sfc + (1.0 - is_ocn) * ((1.0 - f_bare) * r_soil + cg_soil * r_soil / a_sfc)
        ev_b = is_ocn * cg_ocn * h_o + (1.0 - is_ocn) * cg_soil * h_rel

        # Implicit upwind transport + condensation for the anomaly X = R - 1 (diagonally dominant M-matrix:
        # unconditionally positive, and R = 1 is preserved exactly when every fractionation factor is 1)
        r_old = (i_old + 1.0e-15 * dm) / (m_old + 1.0e-15 * dm)
        # When c_tot < 0 (c_neg > 0), moisture returns to vapor without condensation fractionation;
        # applying alpha_eff here would amplify heavy isotopologues as alpha^N in cold columns.
        r_src = (w_cond * r_old).sum(dim=0)
        diag = m_old + in_up + in_dn + c_neg + (a_eff - 1.0) * c_pos + 1.0e-15 * dm
        rhs = (i_old - m_old) + c_neg * (r_src - 1.0) - (a_eff - 1.0) * c_pos
        diag0 = diag[0] + e_pos * (1.0 + ev_b) + (a_sfc - 1.0) * dew
        rhs0 = rhs[0] + e_pos * (ev_a - ev_b - 1.0) - (a_sfc - 1.0) * dew
        if land is not None:
            diag0 = torch.where(is_ocn > 0.5, diag0, diag[0] + evap_m + land[1])
            rhs0 = torch.where(is_ocn > 0.5, rhs0, rhs[0] + land[0])
        cp: list[torch.Tensor] = []
        dp: list[torch.Tensor] = []
        c_prev, d_prev = z0, z0
        for k in range(nz):
            den = (diag0 if k == 0 else diag[k]) - in_up[k] * c_prev
            c_new = in_dn[k] / den
            d_prev = ((rhs0 if k == 0 else rhs[k]) + in_up[k] * d_prev) / den
            c_prev = c_new
            cp.append(c_prev)
            dp.append(d_prev)
        xs: list[torch.Tensor] = [dp[nz - 1]] * nz
        for k in range(nz - 2, -1, -1):
            xs[k] = dp[k] + cp[k] * xs[k + 1]
        r_new = 1.0 + torch.stack(xs, dim=0)

        # Ratio of the net condensate actually exchanged with vapor (c_tot * r_cond closes the budget)
        r_cond = torch.where(c_tot > 0.0, (w_cond * a_eff * r_new).sum(dim=0), r_src)

        # Raindrop <-> sub-cloud vapor exchange: R_drop = a * R_v_new + b * R_cond, solved implicitly so that
        # the isotopes gained by rain are exactly those lost by sub-cloud vapor
        ak = a_l0 * kappa
        den_s = torch.clamp(1.0 - ak * one_m_hd, min=0.10)
        gam = a_l0 * (1.0 - one_m_hd) / den_s
        pw = torch.exp(torch.clamp(den_s / (ak * one_m_hd) * ln_fdrop, min=-40.0, max=0.0))
        ex_a = (1.0 - f_eq) * gam * (1.0 - pw) + f_eq * a_l0
        ex_b = (1.0 - f_eq) * pw
        r_sub = (m_new * is_sub * r_new).sum(dim=0) / m_sub
        d_r = rain_m * ((1.0 - ex_b) * r_cond - ex_a * r_sub) / (m_sub + rain_m * ex_a)
        # Uniform gain, or loss in proportion to each layer's ratio (same mass; a depleted layer cannot turn negative)
        d_rel = d_r / torch.where(d_r < 0.0, r_sub, torch.ones_like(r_sub))
        r_new = r_new + d_rel.unsqueeze(0) * is_sub * torch.where(d_r < 0.0, r_new, torch.ones_like(r_new))
        r_drop = ex_a * (r_sub + d_r) + ex_b * r_cond
        return r_new, r_cond, f_rain_share * r_drop + (1.0 - f_rain_share) * r_cond, xs[0]

    r18, r18_cond, r18_sfc_p, x18_0 = _solve(
        i18_old, a18_eff, a18_d, a18_sfc, k18_ocn, K_KIN_18O_SOIL, KAPPA_DROP_18O, d18o_precip, 0.965, 1.01,
        land_src[:2] if land_src is not None else None,
    )
    rd, rd_cond, rd_sfc_p, xd_0 = _solve(
        id_old, ad_eff, ad_d, ad_sfc, K_KIN_D_OVER_18 * k18_ocn, K_KIN_D_OVER_18 * K_KIN_18O_SOIL,
        KAPPA_DROP_HDO, dd_precip, 0.72, 1.05, land_src[2:] if land_src is not None else None,
    )

    has_p = (rain_rate + torch.clamp(snow_cell, min=0.0)) > 1.0e-8
    d18o_precip_new = torch.where(has_p, (r18_sfc_p - 1.0) * 1000.0, d18o_precip)
    dd_precip_new = torch.where(has_p, (rd_sfc_p - 1.0) * 1000.0, dd_precip)
    dexcess_new = dd_precip_new - 8.0 * d18o_precip_new

    d18_sn_now = (r18_cond - 1.0) * 1000.0
    dd_sn_now = (rd_cond - 1.0) * 1000.0
    w_old = torch.clamp(snow_iso_weight, min=0.0, max=1000.0)
    w_new = w_old + snow_m
    alpha_sn = torch.where(w_new > 1.0e-9, snow_m / torch.clamp(w_new, min=1.0e-9), z0)
    d18o_snow_new = d18o_snow + (d18_sn_now - d18o_snow) * alpha_sn
    dd_snow_new = dd_snow + (dd_sn_now - dd_snow) * alpha_sn
    snow_w_new = torch.clamp(w_new, max=1000.0)

    q_pos = torch.clamp(q_n, min=0.0)
    return (
        r18 * q_pos,
        rd * q_pos,
        d18o_precip_new,
        dd_precip_new,
        dexcess_new,
        d18o_snow_new,
        dd_snow_new,
        snow_w_new,
        x18_0,
        xd_0,
    )


def _k18_open_water(u10_cell: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """Kinetic factor of open-water evaporation for H2^18O (Merlivat & Jouzel, 1979): smooth below 7 m/s, rough above."""
    if u10_cell is None:
        return torch.full_like(like, K_KIN_18O_SMOOTH)
    u10 = torch.clamp(u10_cell, min=0.0, max=50.0)
    k18_rough = torch.clamp(0.000285 * u10 + 0.00082, min=0.0028, max=0.012)
    return torch.where(u10 < U10_ROUGH_SWITCH_MS, torch.full_like(u10, K_KIN_18O_SMOOTH), k18_rough)


def _craig_gordon_flux(
    e: torch.Tensor, m_rem: torch.Tensor, x: torch.Tensor, h: torch.Tensor, alpha: torch.Tensor,
    k: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Anomaly flux `s - b X_0` of evaporation `e` [kg m^-2] from a store of ratio `1 + x` that keeps `m_rem` [kg m^-2].

    Implicit in the ratio of the store: a store that evaporates completely gives up exactly the isotopes it held.
    """
    a = (1.0 - k) / ((1.0 - h) * alpha)
    b = (1.0 - k) * h / (1.0 - h)
    den = torch.clamp(m_rem + a * e, min=1.0e-12)
    return e * (m_rem * (a - b - 1.0) + a * (m_rem + e) * x) / den, e * b * m_rem / den


# AOBA Formulation Eqs. (10.19)-(10.20)
def _land_isotope_sources(
    x_land: torch.Tensor,         # [N_LAND_STORES, N] anomaly R - 1 of one isotopologue in each store
    land_water: torch.Tensor,     # [30, N] LAND_WATER_PLANES [kg m^-2]
    x_precip: torch.Tensor,       # [N] R - 1 of the precipitation that the surface step used
    alpha: torch.Tensor,          # [N] liquid-vapor equilibrium factor at the surface temperature
    alpha_dew: torch.Tensor,      # [N] the same for dew and frost
    k_soil: float,
    h_sfc: torch.Tensor,          # [N] lowest-layer vapor relative to saturation at the surface temperature
    evap_m: torch.Tensor,         # [N] net evaporation of the cell in this step [kg m^-2]
    is_ice: torch.Tensor,
    lake: dict[str, torch.Tensor] | None = None,  # `_lake_isotope_sources`
) -> dict[str, torch.Tensor]:
    """Split the host's land evaporation by source and return the isotope flux as `s - b X_0`, with the mixed stores.

    Intercepted water, snow and root uptake leave with the ratio of their store. Soil evaporation follows Craig & Gordon
    (1965) over the top layer, implicitly in the ratio of that layer: water that evaporates completely leaves with
    exactly the isotopes it held. `lake` adds the evaporation of lakes. Whatever the host evaporates beyond all of these
    (rounding, or lakes when `lake` is missing) carries the aquifer ratio. Dew and frost form in equilibrium.
    """
    nl, ns = N_LAND_STORES, N_SOIL_LAYERS
    w0, w1, f = land_water[:nl], land_water[nl:2 * nl], land_water[2 * nl:]
    rain, snow, thru, melt, e_soil, dew_g = f[0], f[1], f[2], f[3], f[4], f[5]
    up, ro_ice = f[6:6 + ns], f[8 + ns]
    e_can = w0[0] + rain - thru - w1[0]                  # net evaporation of canopy water, negative for dew
    e_snw = w0[1] + snow - melt - ro_ice - w1[1]         # net sublimation of snow, negative for frost
    e_oth = evap_m - (e_can + e_snw + e_soil + up.sum(dim=0) - dew_g)
    if lake is not None:
        e_oth = e_oth - lake["e"]
    x_can = (w0[0] * x_land[0] + rain * x_precip) / torch.clamp(w0[0] + rain, min=1.0e-12)
    x_can = torch.where(w0[0] + rain > 1.0e-12, x_can, x_precip)
    x_snw = (w0[1] * x_land[1] + snow * x_precip) / torch.clamp(w0[1] + snow, min=1.0e-12)
    x_snw = torch.where(w0[1] + snow > 1.0e-12, x_snw, x_precip)

    # Soil evaporation R_e = A (1 + X) - B (1 + X_0); m_rem is the water of the top layer that is left behind
    e_soil_p = torch.clamp(e_soil, min=0.0)
    dew_soil = e_soil_p - e_soil
    m_rem = torch.clamp(w0[2] - up[0] - e_soil_p, min=0.0)
    m_top = m_rem + e_soil_p
    h_soil = torch.clamp(h_sfc, 0.25, 0.94)
    a_soil = (1.0 - k_soil) / ((1.0 - h_soil) * alpha)
    bcg_soil = (1.0 - k_soil) * h_soil / (1.0 - h_soil)
    s_soil, b_soil = _craig_gordon_flux(e_soil_p, m_rem, x_land[2], h_soil, alpha, k_soil)
    s_soil = torch.where(is_ice, e_soil_p * x_snw, s_soil)
    b_soil = torch.where(is_ice, torch.zeros_like(e_soil_p), b_soil)

    e_can_p, e_snw_p, e_oth_p = (torch.clamp(e, min=0.0) for e in (e_can, e_snw, e_oth))
    dew = (e_can_p - e_can) + (e_snw_p - e_snw) + (e_oth_p - e_oth) + dew_soil + dew_g
    s = (
        e_can_p * x_can + e_snw_p * x_snw + (up * x_land[2:2 + ns]).sum(dim=0) + e_oth_p * x_land[nl - 1]
        + s_soil - (alpha_dew - 1.0) * dew
    )
    b = b_soil + alpha_dew * dew
    if lake is not None:
        s, b = s + lake["s"], b + lake["b"]
    return dict(
        s=s, b=b, x_can=x_can, x_snw=x_snw, e_can=e_can, e_snw=e_snw,
        s_soil=s_soil, b_soil=b_soil, m_top=m_top, m_rem=m_rem,
        e_soil_p=e_soil_p, a_soil=a_soil, bcg_soil=bcg_soil, dew_soil=dew_soil, alpha_dew=alpha_dew,
    )


# AOBA Formulation Eq. (10.27)
def _seaice_isotope_sources(
    land_water: torch.Tensor,     # [34, N] LAND_WATER_PLANES [kg m^-2]
    evap_m: torch.Tensor,         # [N] net evaporation of the cell in this step [kg m^-2]
    x_snow: torch.Tensor,         # [N] R - 1 of the snow on sea ice (the snowfall archive of the cell)
    x_ice: float,                 # R - 1 of sea ice frozen from seawater
    alpha_ow: torch.Tensor,       # [N] liquid-vapor equilibrium factor at the sea-surface temperature
    alpha_frost: torch.Tensor,    # [N] ice-vapor factor at the temperature of the ice that takes up frost
    k_ow: torch.Tensor,           # [N] kinetic factor of open water
    h_ow: torch.Tensor,           # [N] humidity relative to saturation at the sea-surface temperature
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anomaly flux `s - b X_0` of an ocean cell whose evaporation the host splits between open water and sea ice.

    Open water evaporates from seawater after Craig & Gordon (1965). Snow and ice sublimate without fractionation, so
    they give up the ratio they hold; frost forms in equilibrium with the vapor. Returns `(s, b, has_ice)`.
    """
    ns = N_SOIL_LAYERS
    f = land_water[2 * N_LAND_STORES:]
    e_snow, e_bare, frost = f[9 + ns], f[10 + ns], f[11 + ns]
    e_ow = evap_m - (e_snow + e_bare - frost)
    e_pos, dew = torch.clamp(e_ow, min=0.0), torch.clamp(-e_ow, min=0.0)
    cg = (1.0 - k_ow) / torch.clamp(1.0 - h_ow, min=0.06)
    ev_a, ev_b = cg / alpha_ow, cg * h_ow
    s = e_pos * (ev_a - ev_b - 1.0) - (alpha_ow - 1.0) * dew + e_snow * x_snow + e_bare * x_ice - (alpha_frost - 1.0) * frost
    b = e_pos * ev_b + alpha_ow * dew + alpha_frost * frost
    return s, b, (e_snow + e_bare + frost) > 0.0


# AOBA Formulation Eqs. (10.21)-(10.22)
def _land_isotope_update(
    x_land: torch.Tensor,
    land_water: torch.Tensor,
    src: dict[str, torch.Tensor],
    x_0: torch.Tensor,            # [N] R - 1 of the lowest atmospheric layer after the evaporation step
    is_ice: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance the land stores and return `(x_land_new, isotope anomaly of liquid runoff, of ice runoff [kg m^-2])`.

    Water moves in the order canopy -> snow -> ground -> soil layers -> aquifer. The flux between soil layers follows from
    the host's own layer budgets, and carries the ratio of the layer it leaves (implicit upwind, so ratios stay bounded).
    """
    nl, ns = N_LAND_STORES, N_SOIL_LAYERS
    w0, w1, f = land_water[:nl], land_water[nl:2 * nl], land_water[2 * nl:]
    rain, snow, thru, melt, e_soil, dew_g = f[0], f[1], f[2], f[3], f[4], f[5]
    up, ro_sfc, ro_sub, ro_ice = f[6:6 + ns], f[6 + ns], f[7 + ns], f[8 + ns]
    x_dew = src["alpha_dew"] * (1.0 + x_0) - 1.0

    def _store(m_in: torch.Tensor, x_in: torch.Tensor, e_net: torch.Tensor, m_left: torch.Tensor) -> torch.Tensor:
        """Ratio after net evaporation at `x_in` (no change) or net dew at `x_dew` (mixing)."""
        dew = torch.clamp(-e_net, min=0.0)
        share = torch.where(dew > 0.0, dew / torch.clamp(m_in + dew, min=1.0e-12), torch.zeros_like(dew))
        return torch.where(m_left > 0.0, x_in + share * (x_dew - x_in), x_in)

    x_can = _store(w0[0] + rain, src["x_can"], src["e_can"], w1[0] + thru)
    x_snw = _store(w0[1] + snow, src["x_snw"], src["e_snw"], w1[1] + melt + ro_ice)

    # Water reaching the ground; what does not run off enters the soil
    q_gnd = thru + melt + dew_g
    x_gnd = (thru * x_can + melt * x_snw + dew_g * x_dew) / torch.clamp(q_gnd, min=1.0e-12)
    infil = q_gnd - ro_sfc

    # Soil after evaporation and root uptake: water mass m, anomaly inventory an
    m = torch.cat([(w0[2:3] - up[:1] - e_soil), w0[3:2 + ns] - up[1:], w0[nl - 1:]], dim=0)
    m = torch.where(is_ice, w0[2:], torch.clamp(m, min=0.0))
    an = m * x_land[2:]
    # Factored post-evaporation residual vanishes identically as O(m_rem) -> 0 without m_top*x - s cancellation
    rem_evap = src["m_rem"] * (
        (src["m_rem"] + src["e_soil_p"]) * x_land[2]
        - src["e_soil_p"] * ((src["a_soil"] - src["bcg_soil"] - 1.0) - src["bcg_soil"] * x_0)
    ) / torch.clamp(src["m_rem"] + src["a_soil"] * src["e_soil_p"], min=1.0e-12)
    evaporated = rem_evap + src["dew_soil"] * x_dew
    an = torch.cat([torch.where(is_ice, an[:1], evaporated.unsqueeze(0)), an[1:]], dim=0)

    # Downward flux through the top of soil layers 1..N_SOIL and of the aquifer, from the host's layer budgets
    f_dn = [torch.where(is_ice, torch.zeros_like(infil), infil)]
    for k in range(ns):
        f_dn.append(f_dn[k] - (w1[2 + k] - m[k]))
    eps = 1.0e-9
    cp: list[torch.Tensor] = []
    dp: list[torch.Tensor] = []
    for k in range(ns + 1):
        in_top = torch.clamp(f_dn[k], min=0.0)
        in_bot = torch.clamp(-f_dn[k + 1], min=0.0) if k < ns else torch.zeros_like(infil)
        diag = m[k] + in_top + in_bot + eps
        rhs = an[k] + eps * x_land[2 + k]
        if k == 0:
            rhs, den = rhs + in_top * x_gnd, diag
        else:
            rhs, den = rhs + in_top * dp[k - 1], diag - in_top * cp[k - 1]
        cp.append(in_bot / den)
        dp.append(rhs / den)
    xs = [dp[ns]] * (ns + 1)
    for k in range(ns - 1, -1, -1):
        xs[k] = dp[k] + cp[k] * xs[k + 1]

    back = torch.clamp(-f_dn[0], min=0.0)  # saturation excess leaving the top layer upward
    runoff = (ro_sfc - back) * x_gnd + back * xs[0] + ro_sub * xs[ns]
    return torch.stack([x_can, x_snw, *xs], dim=0), runoff, ro_ice * x_snw


# AOBA Formulation Eq. (10.23)
def _lake_isotope_sources(
    x_lake: torch.Tensor,         # [2, N] anomaly R - 1 of the lake water and its rounding compensation
    inland_water: torch.Tensor,   # [13, N] INLAND_WATER_PLANES
    x_precip: torch.Tensor,
    alpha: torch.Tensor,          # [N] liquid-vapor equilibrium factor at the lake surface temperature
    alpha_dew: torch.Tensor,      # [N] the same for dew and frost
    k_open: torch.Tensor,
    h_lake: torch.Tensor,         # [N] lowest-layer vapor relative to saturation at the lake surface temperature
) -> dict[str, torch.Tensor]:
    """Isotope flux `s - b X_0` of lakes: Craig & Gordon (1965) over open water, sublimation of an ice cover unchanged.

    Precipitation first mixes with the whole lake (liquid, ice and the snow on it are one store).
    """
    w1, p, e, frozen = inland_water[0], inland_water[1], inland_water[2], inland_water[4] > 0.5
    e_pos, dew = torch.clamp(e, min=0.0), torch.clamp(-e, min=0.0)
    w_pre = torch.clamp(w1 + e - p, min=0.0)
    m_p = w_pre + p
    dx = torch.where(m_p > 1.0e-12, p * (x_precip - x_lake[0]) / torch.clamp(m_p, min=1.0e-12), torch.zeros_like(p))
    x = x_lake[0] + dx
    h_lk = torch.clamp(h_lake, 0.05, 0.94)
    a_lk = (1.0 - k_open) / ((1.0 - h_lk) * alpha)
    bcg_lk = (1.0 - k_open) * h_lk / (1.0 - h_lk)
    s, b = _craig_gordon_flux(e_pos, w1, x, h_lk, alpha, k_open)
    s, b = torch.where(frozen, e_pos * x, s), torch.where(frozen, torch.zeros_like(b), b)
    return dict(
        e=e, s=s - (alpha_dew - 1.0) * dew, b=b + alpha_dew * dew, x=x, dx=dx,
        a_lk=a_lk, bcg_lk=bcg_lk, e_pos=e_pos, dew=dew, m_p=m_p, frozen=frozen, alpha_dew=alpha_dew,
    )


# AOBA Formulation Eqs. (10.24)-(10.25)
def _inland_isotope_update(
    x_lake: torch.Tensor,
    x_river: torch.Tensor,        # [N] anomaly R - 1 of river water
    x_land: torch.Tensor,         # [N_LAND_STORES, N] after `_land_isotope_update`
    land_water: torch.Tensor,
    inland_water: torch.Tensor,
    lake: dict[str, torch.Tensor],
    x_0: torch.Tensor,
    runoff_anom: torch.Tensor,    # [N] isotope anomaly of the liquid runoff [kg m^-2]
    downstream_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance lakes and rivers with the water the host routed, and return `(x_lake, x_river, x_land)`.

    Lake water changes by increments with compensated summation: one step moves a deep lake by less than the single-
    precision spacing of its ratio. River outflow has the ratio of the channel after local runoff has entered, as in the
    host; lake overflow has that of the lake after all inflow. Irrigation brings river water into the top soil layers.
    """
    nl, ns = N_LAND_STORES, N_SOIL_LAYERS
    w1, _, e, _, _, basin, s0, run, out, spill, irr0, irr1, area = inland_water.unbind(0)
    ro = land_water[2 * nl + 6 + ns] + land_water[2 * nl + 7 + ns]
    x_ro = torch.where(ro > 1.0e-12, runoff_anom / torch.clamp(ro, min=1.0e-12), x_land[nl - 1])

    run_ch, run_lk = run * (1.0 - basin), run * basin
    m_mid = s0 + run_ch
    x_mid = torch.where(m_mid > 0.0, x_river + run_ch / torch.clamp(m_mid, min=1.0e-6) * (x_ro - x_river), x_river)
    in_up = torch.zeros_like(out).scatter_add_(0, downstream_idx, out)
    an_up = torch.zeros_like(out).scatter_add_(0, downstream_idx, out * x_mid)

    # Lake: exact w1-cancelled evaporation + convex dew increment, then inflow
    x_e = lake["x"]
    x_dew_lk = lake["alpha_dew"] * (1.0 + x_0) - 1.0
    dx_evap = torch.where(
        (~lake["frozen"]) & (w1 > 1.0e-6),
        lake["e_pos"] * ((1.0 - lake["a_lk"]) * x_e + lake["bcg_lk"] * x_0 - (lake["a_lk"] - lake["bcg_lk"] - 1.0))
        / torch.clamp(w1 + lake["a_lk"] * lake["e_pos"], min=1.0e-12),
        torch.zeros_like(w1),
    )
    m_end = torch.maximum(w1, lake["m_p"] + lake["dew"])
    dx_dew = torch.where(
        lake["dew"] > 0.0,
        lake["dew"] * (x_dew_lk - (x_e + dx_evap)) / torch.clamp(m_end, min=1.0e-12),
        torch.zeros_like(w1),
    )
    dx = dx_evap + dx_dew
    m_in = (run_lk + in_up * basin) / area
    an_in = (run_lk * x_ro + an_up * basin) / area
    dx = dx + (an_in - m_in * (x_e + dx)) / torch.clamp(w1 + m_in, min=1.0e-6)
    y = (lake["dx"] + dx) + x_lake[1]
    x_lk = x_lake[0] + y
    x_lake_new = torch.stack([x_lk, y - (x_lk - x_lake[0])], dim=0)

    # River channel: what stays, inflow from upstream outside basins, lake overflow
    stay = torch.clamp(m_mid - out, min=0.0)
    m_new = stay + in_up * (1.0 - basin) + spill
    an_new = stay * x_mid + an_up * (1.0 - basin) + spill * x_lk
    x_riv = torch.where(m_new > 1.0e-3, an_new / torch.clamp(m_new, min=1.0e-3), x_mid)

    # Irrigation
    w_top = land_water[nl + 2: nl + 4]
    irr = torch.stack([irr0, irr1], dim=0)
    x_top = x_land[2:4] + irr / torch.clamp(w_top + irr, min=1.0e-6) * (x_riv - x_land[2:4])
    return x_lake_new, x_riv, torch.cat([x_land[:2], x_top, x_land[4:]], dim=0)


# AOBA Formulation Eqs. (10.14)-(10.18)
def _step_convective_isotopes_core(
    q_n_18o: torch.Tensor,        # [Nz, N] isotopes of the total water `q_tot` (vapor + cloud) after turbulent mixing
    q_n_hdo: torch.Tensor,
    d18o_precip: torch.Tensor,
    dd_precip: torch.Tensor,
    d18o_snow: torch.Tensor,
    dd_snow: torch.Tensor,
    snow_iso_weight: torch.Tensor,
    q_n: torch.Tensor,            # [Nz, N] total water after the closure
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    rain_cell: torch.Tensor,
    snow_cell: torch.Tensor,
    water_flux: torch.Tensor,     # [15, Nz, N] (11/12/13/14-plane legacy accepted), see WATER_FLUX_PLANES
    dt: float,
    q_p_old: torch.Tensor | None = None,  # [Nz, N] suspended precipitation before the closure
    q_p_new: torch.Tensor | None = None,  # [Nz, N] suspended precipitation after the closure
    q_p_18o: torch.Tensor | None = None,  # [Nz, N] isotopes of `q_p_old`
    q_p_hdo: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Carry isotopes with the host closure's own water: updraft, compensating subsidence, condensation, settling, rain.

    PyTorch twin of the `water_isotopes_conv_col` GPU kernel. Every stage moves isotopes between named water
    masses, so the column closes to round-off. As in the closure, the precipitation a layer forms is mixed with the
    precipitation `q_p` already suspended there; what falls and what stays share the ratio of the mixture. The isotopes
    of `q_p` after the step are appended to the output. Without `q_p_old`, any excess of `p_fall` over what the layer
    forms is given the ratio of its vapor. All sums are anomalies `mass * (R - 1)` to keep single precision.
    """
    q_tot, m_up, w_keep, dq_cond_u, dq_out_u, t_up, q_cond, q_out, p_fall, dq_evap, t_cond = water_flux[:11].unbind(0)
    m_sed_out = water_flux[12] if int(water_flux.shape[0]) >= 13 else torch.zeros_like(q_tot)
    m_sed_p_out = water_flux[13] if int(water_flux.shape[0]) >= 14 else torch.zeros_like(q_tot)
    dm_melt_i = water_flux[14] if int(water_flux.shape[0]) >= 15 else torch.zeros_like(q_tot)
    nz = int(q_tot.shape[0])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    z0 = torch.zeros_like(q_tot[0])
    m_sed_in = torch.cat([m_sed_out[1:], z0.unsqueeze(0)], dim=0) if nz > 1 else torch.zeros_like(q_tot)
    m_sed_p_in = torch.cat([m_sed_p_out[1:], z0.unsqueeze(0)], dim=0) if nz > 1 else torch.zeros_like(q_tot)
    a18, ad, _, _ = equilibrium_fractionation_factors(t_cond)
    a18_u, ad_u, _, _ = equilibrium_fractionation_factors(t_up)

    # 1. Water moved by the updraft in one step, and the number of explicit sub-steps that keeps every layer positive
    q_u, dw, out = z0, torch.zeros_like(q_tot), torch.zeros_like(q_tot)
    for k in range(nz - 1):
        act_m = m_up[k] > 0.0
        q_mix = torch.where(act_m, w_keep[k] * q_u + (1.0 - w_keep[k]) * q_tot[k], z0)
        dqo = torch.minimum(dq_out_u[k], torch.minimum(dq_cond_u[k], q_mix))
        q_u = torch.where(act_m, torch.clamp(q_mix - dqo, min=0.0), z0)
        dw[k] = dw[k] - m_up[k] * (q_mix - q_tot[k + 1])
        dw[k + 1] = dw[k + 1] + m_up[k] * (q_u - q_tot[k + 1])
        out[k] = out[k] + m_up[k] * (1.0 - w_keep[k]) * q_tot[k]
        out[k + 1] = out[k + 1] + m_up[k] * q_tot[k + 1]
    w0 = q_tot * dm
    w_min = torch.clamp(torch.minimum(w0, w0 + dw), min=1.0e-12 * dm)
    n_sub = torch.clamp(torch.ceil((out / w_min).amax(dim=0) / 0.9), 1.0, float(MAX_PLUME_SUBSTEPS))

    # 2. Rain properties: liquid share, humidity over liquid, degree of equilibration without net evaporation
    f_liq = torch.clamp(0.5 + 0.5 * (t_cond - C.T_FREEZE) / MELT_HALF_WIDTH_K, 0.0, 1.0)
    w_cld_pre = torch.clamp(q_cond - q_out, min=0.0) * dm  # cloud formed locally before settling
    w_cld_stay = torch.clamp(w_cld_pre + m_sed_in - m_sed_out - dm_melt_i, min=0.0)
    w_vn = torch.clamp(q_n * dm - w_cld_stay, min=0.0)
    w_v_pre = torch.clamp(w_vn - dq_evap * dm, min=0.0)
    qv_pre = w_v_pre / dm
    h_air = torch.clamp(rho_d * qv_pre * C.R_V * t_cond / esat_liquid(t_cond), 0.25, 0.98)  # only for f_eq
    t_drop, one_m_hd = evaporating_drop_surface(t_cond, rho_d * qv_pre, rho_d)
    _, _, a18_d, ad_d = equilibrium_fractionation_factors(t_drop)

    def _solve(
        q_iso: torch.Tensor, a_c: torch.Tensor, a_l: torch.Tensor, a_u: torch.Tensor, kappa: float,
        qp_iso: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        a_tot = (q_iso - q_tot) * dm

        # Updraft (closed-system equilibrium with its condensate) and compensating subsidence
        w_j, a_pl = w0.clone(), torch.zeros_like(q_tot)
        for j in range(int(n_sub.max())):
            act = (n_sub > float(j)).to(q_tot.dtype) / n_sub
            x = a_tot / torch.clamp(w_j, min=1.0e-15 * dm)
            a_tot, q_u, au = a_tot.clone(), z0, z0
            for k in range(nz - 1):
                act_m = m_up[k] > 0.0
                q_mix = torch.where(act_m, w_keep[k] * q_u + (1.0 - w_keep[k]) * q_tot[k], z0)
                a_mix = torch.where(act_m, w_keep[k] * au + (1.0 - w_keep[k]) * q_tot[k] * x[k], z0)
                dqc = torch.minimum(dq_cond_u[k], q_mix)
                dqo = torch.minimum(dq_out_u[k], dqc)
                x_vu = (a_mix - (a_u[k] - 1.0) * dqc) / torch.clamp(
                    q_mix + (a_u[k] - 1.0) * dqc, min=1.0e-15
                )
                a_out = dqo * (a_u[k] * x_vu + (a_u[k] - 1.0))
                q_u = torch.where(act_m, torch.clamp(q_mix - dqo, min=0.0), z0)
                au = torch.where(act_m, a_mix - a_out, z0)
                m = m_up[k] * act
                down = q_tot[k + 1] * x[k + 1]
                a_tot[k] = a_tot[k] - m * (a_mix - down)
                a_tot[k + 1] = a_tot[k + 1] + m * (au - down)
                a_pl[k + 1] = a_pl[k + 1] + m * a_out
            w_j = w_j + act * dw

        # Condensation of the layer in equilibrium with the remaining vapor
        w_c = q_cond * dm
        w_v = w_v_pre
        den_c = w_v + a_c * w_c
        x_v = torch.where(
            den_c > 1.0e-13 * dm,
            (a_tot - (a_c - 1.0) * w_c) / torch.clamp(den_c, min=1.0e-13 * dm),
            torch.zeros_like(a_tot),
        )
        x_v = torch.clamp(x_v, min=-1.0)
        x_c = a_c * x_v + (a_c - 1.0)

        # Precipitation released by each layer falls through the layers below and exchanges with their vapor
        w_pl = torch.zeros_like(q_tot)
        q_u_pl = z0
        for k in range(nz - 1):
            act_m = m_up[k] > 0.0
            qm_pl = torch.where(act_m, w_keep[k] * q_u_pl + (1.0 - w_keep[k]) * q_tot[k], z0)
            dqo_pl = torch.minimum(dq_out_u[k], torch.minimum(dq_cond_u[k], qm_pl))
            q_u_pl = torch.where(act_m, torch.clamp(qm_pl - dqo_pl, min=0.0), z0)
            w_pl[k + 1] = m_up[k] * dqo_pl
        # Fresh fallout (q_out * dm + w_pl) mixes with the precipitation already suspended in the layer; both shares keep that ratio
        w_o = q_out * dm + w_pl
        if q_p_old is not None and q_p_new is not None and qp_iso is not None:
            qp0 = torch.clamp(q_p_old, min=0.0)
            w_s, a_s = qp0 * dm, (qp_iso - qp0) * dm
        else:
            w_s = torch.clamp(p_fall - w_o, min=0.0)
            a_s = w_s * x_v
        w_a = w_o + w_s
        x_p_loc = torch.where(w_a > 1.0e-12, (q_out * dm * x_c + a_pl + a_s) / torch.clamp(w_a, min=1.0e-12), x_v)
        ap_fall = p_fall * x_p_loc
        qp_iso_new = torch.zeros_like(q_tot) if q_p_new is not None and qp_iso is not None else None
        p, ap = z0, z0
        a_sed_in = z0
        a_sed_p_in = z0
        x_new = x_v.clone()
        for k in range(nz - 1, -1, -1):
            if qp_iso_new is not None and q_p_new is not None:
                w_p_stay_loc = torch.clamp(w_a[k] - p_fall[k], min=0.0)
                w_p_avail = w_p_stay_loc + m_sed_p_in[k]
                x_p_mix = torch.where(
                    w_p_avail > 1.0e-15 * dm[k],
                    (w_p_stay_loc * x_p_loc[k] + a_sed_p_in) / torch.clamp(w_p_avail, min=1.0e-15 * dm[k]),
                    x_p_loc[k],
                )
                a_sed_p_in = m_sed_p_out[k] * x_p_mix
                qp_iso_new[k] = torch.clamp(q_p_new[k], min=0.0) * torch.clamp(1.0 + x_p_mix, min=0.0)
            # Cloud-ice sedimentation carries condensate anomaly conservatively top-down (k -> k-1)
            w_cld_avail = w_cld_pre[k] + m_sed_in[k]
            x_cld_mix = torch.where(
                w_cld_avail > 1.0e-15 * dm[k],
                (w_cld_pre[k] * x_c[k] + a_sed_in) / torch.clamp(w_cld_avail, min=1.0e-15 * dm[k]),
                x_c[k],
            )
            a_sed_in = m_sed_out[k] * x_cld_mix
            # Melted falling cloud ice enters precipitation before subcloud evaporation
            p, ap = p + p_fall[k] + dm_melt_i[k], ap + ap_fall[k] + dm_melt_i[k] * x_cld_mix
            e = torch.minimum(dq_evap[k] * dm[k], p)
            pr = p - e
            rate = p / float(dt)
            one_m_h = one_m_hd[k]
            ak = a_l[k] * kappa
            den_s = torch.clamp(1.0 - ak * one_m_h, min=0.10)
            ln_f = torch.log(torch.clamp(pr / torch.clamp(p, min=1.0e-12), min=1.0e-6, max=1.0))
            pw = torch.exp(torch.clamp(den_s / (ak * one_m_h) * ln_f, min=-40.0))
            f_tot = torch.clamp(rate / (rate + RAIN_REEVAP_PREF_KGM2S), max=0.85) * h_air[k]
            f_eq = -torch.expm1(torch.log1p(-f_tot) * dz_c[k] / Z_SUBCLOUD_M)
            ex_a = f_liq[k] * ((1.0 - f_eq) * (al_k := a_l[k]) * ((1.0 - one_m_h) / den_s) * (1.0 - pw) + f_eq * al_k)
            ex_b = f_liq[k] * (1.0 - f_eq) * pw + (1.0 - f_liq[k])
            xl = ap / torch.clamp(p, min=1.0e-12)
            x1 = (w_v[k] * x_v[k] + xl * (p - pr * ex_b) + pr * (1.0 - ex_a - ex_b)) / torch.clamp(
                w_v[k] + e + pr * ex_a, min=1.0e-15 * dm[k]
            )
            wet = p > 1.0e-12
            x_v_after = torch.where(wet, x1, x_v[k])
            ap = torch.where(wet, pr * (ex_a * (1.0 + x1) + ex_b * (1.0 + xl) - 1.0), ap)
            p = torch.where(wet, pr, p)
            if k == 0:
                p = p + m_sed_out[0]
                ap = ap + m_sed_out[0] * x_cld_mix
            x_new[k] = (w_vn[k] * x_v_after + w_cld_stay[k] * x_cld_mix) / torch.clamp(
                w_vn[k] + w_cld_stay[k], min=1.0e-15 * dm[k]
            )

        return torch.clamp(1.0 + x_new, min=0.0) * torch.clamp(q_n, min=0.0), ap / torch.clamp(p, min=1.0e-12), qp_iso_new

    q18_new, x18_p, qp18_new = _solve(q_n_18o, a18, a18_d, a18_u, KAPPA_DROP_18O, q_p_18o)
    qd_new, xd_p, qpd_new = _solve(q_n_hdo, ad, ad_d, ad_u, KAPPA_DROP_HDO, q_p_hdo)

    has_p = (torch.clamp(rain_cell, min=0.0) + torch.clamp(snow_cell, min=0.0)) > 1.0e-8
    d18_now = torch.where(has_p, x18_p * 1000.0, d18o_precip)
    dd_now = torch.where(has_p, xd_p * 1000.0, dd_precip)
    snow_m = torch.where(has_p, torch.clamp(snow_cell, min=0.0), z0) * float(dt)
    w_new = torch.clamp(snow_iso_weight, min=0.0, max=1000.0) + snow_m
    alpha_sn = torch.where(w_new > 1.0e-9, snow_m / torch.clamp(w_new, min=1.0e-9), z0)
    return (
        q18_new, qd_new, d18_now, dd_now, dd_now - 8.0 * d18_now,
        d18o_snow + (d18_now - d18o_snow) * alpha_sn,
        dd_snow + (dd_now - dd_snow) * alpha_sn,
        torch.clamp(w_new, max=1000.0),
        *((qp18_new, qpd_new) if qp18_new is not None and qpd_new is not None else ()),
    )


# AOBA Formulation Eq. (10.26)
def _chemical_water_isotopes(
    q_iso: torch.Tensor, q_before: torch.Tensor, q_after: torch.Tensor, x_made: float,
) -> torch.Tensor:
    """Isotopes of total water after chemistry took `q_before` to `q_after` [kg kg^-1].

    A loss keeps the ratio of the layer; a gain adds water of anomaly `x_made`. Written in anomalies so that the
    ratio stays exact in single precision.
    """
    q_safe = torch.clamp(q_before, min=1.0e-30)
    x = torch.where(q_before > 0.0, q_iso / q_safe - 1.0, torch.full_like(q_iso, x_made))
    kept = torch.minimum(q_before, q_after)
    gain = torch.clamp(q_after - q_before, min=0.0)
    return q_after + kept * x + gain * x_made


# AOBA Formulation Eqs. (10.10)-(10.13)
def step_water_isotopes(
    iso: WaterIsotopeState,
    q_n: torch.Tensor,            # [Nz, N_cells] updated atmospheric water, vapor + cloud [kg kg^-1]
    temp_c: torch.Tensor,         # [Nz, N_cells] temperature [K]
    rho_d: torch.Tensor,          # [Nz, N_cells] dry air density [kg m^-3]
    dz_c: torch.Tensor,           # [Nz, N_cells] layer thickness [m]
    surf_type: torch.Tensor,      # [N_cells] surface type (SURF_OCEAN = 0)
    t_sfc: torch.Tensor,          # [N_cells] surface temperature [K]
    evap_cell: torch.Tensor,      # [N_cells] surface evaporation [kg m^-2 s^-1]
    rain_cell: torch.Tensor,      # [N_cells] surface rain rate [kg m^-2 s^-1]
    snow_cell: torch.Tensor,      # [N_cells] surface snow rate [kg m^-2 s^-1]
    dt: float,
    *,
    rh_sfc: torch.Tensor | None = None,
    u10_cell: torch.Tensor | None = None,
    lai_cell: torch.Tensor | None = None,
    qn_old: torch.Tensor | None = None,
    h_ocn: torch.Tensor | None = None,
    mix_m: torch.Tensor | None = None,
    water_flux: torch.Tensor | None = None,
    land_water: torch.Tensor | None = None,
    h_land: torch.Tensor | None = None,
    inland_water: torch.Tensor | None = None,
    h_lake: torch.Tensor | None = None,
    downstream_idx: torch.Tensor | None = None,
    dq_chem: torch.Tensor | None = None,
    t_ocean: torch.Tensor | None = None,
    q_p_old: torch.Tensor | None = None,
    q_p_new: torch.Tensor | None = None,
) -> None:
    """Advance isotopic fractionation (Craig-Gordon wind-regime + bare-soil + condensation + Stewart raindrop exchange).

    Conservative and fully implicit: positive without ratio clamps. Pass `qn_old` (`q_n` at the time level of the
    incoming isotope fields) so the column budget closes; uses the fused Metal/CUDA column kernel when available.
    `h_ocn` is the SST-based humidity of `ocean_surface_humidity` for ocean evaporation; without it `rh_sfc` is used.
    `mix_m` is the two-way turbulent exchange of `turbulent_exchange_mass`; without it only net fluxes carry isotopes.
    `water_flux` `[14, Nz, N_cells]` holds the host closure's own water fluxes (`WATER_FLUX_PLANES`). With it, evaporation
    and turbulence first take `qn_old` to the water after the host's turbulent mixing; convection, condensation and rain
    then follow the host's fluxes layer by layer. Without it, they are inferred from the net column change of `q_n`.
    `land_water` `[34, N_cells]` holds the host's land water budget (`LAND_WATER_PLANES`). With it, the ratios of the land
    stores `x_land_*` are prognostic and land evaporation draws on them; `h_land` is the humidity relative to saturation
    at the land surface temperature. Without it, evaporation over land uses 0.85 times the last precipitation delta.
    `inland_water` `[13, N_cells]` holds the lake, river and irrigation water of the step (`INLAND_WATER_PLANES`); it makes
    `x_lake_*` and `x_river_*` prognostic and needs `land_water`, the flow direction `downstream_idx`, and `h_lake`, the
    humidity relative to saturation at the lake surface temperature.
    `dq_chem` `[Nz, N_cells]` is the part of `q_n` that host chemistry changed after the water fluxes (stratospheric CH4
    oxidation and mesospheric photolysis): water it removes leaves with the ratio of its layer, water it makes carries
    `D18O_CH4_WATER` / `DD_CH4_WATER`.
    Over sea ice, `land_water` also splits the evaporation of ocean cells between open water and sublimation of snow
    and bare ice (`_seaice_isotope_sources`); open water then uses the sea-surface temperature `t_ocean`.
    `q_p_old` and `q_p_new` `[Nz, N_cells]` are the host's suspended precipitation before and after the closure. With
    `water_flux` they make its isotopes `q_p_18o` / `q_p_hdo` prognostic (see `init_suspended_precip_isotopes`); without
    `water_flux` those isotopes keep their ratio while the amount changes.
    """
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal, dispatch_water_isotopes_metal

    q_chem_new = q_n
    if dq_chem is not None:
        q_n = torch.clamp(q_n - dq_chem, min=0.0)  # the water that the fluxes account for
    land_src: torch.Tensor | None = None
    _sfc_dtype = torch.float64 if (q_n.device.type != "mps" and q_n.dtype == torch.float32) else q_n.dtype
    lw_s: torch.Tensor | None = None
    iw_s: torch.Tensor | None = None
    is_ice: torch.Tensor | None = None
    if land_water is not None:
        assert iso.x_land_18o is not None and iso.x_land_hdo is not None, "call init_land_isotopes first"
        lw_s = land_water.to(_sfc_dtype)
        t_sfc_s = t_sfc.to(_sfc_dtype)
        h_l = (
            h_land if h_land is not None else (rh_sfc if rh_sfc is not None else torch.full_like(t_sfc, 0.78))
        ).to(_sfc_dtype)
        a18_e, ad_e, a18_l, ad_l = equilibrium_fractionation_factors(t_sfc_s)
        is_ice = surf_type == SURF_ICESHEET
        evap_m = evap_cell.to(_sfc_dtype) * float(dt)
        u10_s = u10_cell.to(_sfc_dtype) if u10_cell is not None else None
        xl18_s = iso.x_land_18o.to(_sfc_dtype)
        xld_s = iso.x_land_hdo.to(_sfc_dtype)
        d18p_s = (1.0e-3 * iso.d18o_precip_permil).to(_sfc_dtype)
        ddp_s = (1.0e-3 * iso.dd_precip_permil).to(_sfc_dtype)
        lk18: dict[str, torch.Tensor] | None = None
        lkd: dict[str, torch.Tensor] | None = None
        xlk18_s: torch.Tensor | None = None
        xlkd_s: torch.Tensor | None = None
        if inland_water is not None:
            assert iso.x_lake_18o is not None and iso.x_lake_hdo is not None and h_lake is not None
            iw_s = inland_water.to(_sfc_dtype)
            xlk18_s = iso.x_lake_18o.to(_sfc_dtype)
            xlkd_s = iso.x_lake_hdo.to(_sfc_dtype)
            h_lk_s = h_lake.to(_sfc_dtype)
            b18_e, bd_e, b18_l, bd_l = equilibrium_fractionation_factors(iw_s[3])
            k18_lk = _k18_open_water(u10_s, t_sfc_s)
            lk18 = _lake_isotope_sources(xlk18_s, iw_s, d18p_s, b18_l, b18_e, k18_lk, h_lk_s)
            lkd = _lake_isotope_sources(xlkd_s, iw_s, ddp_s, bd_l, bd_e, K_KIN_D_OVER_18 * k18_lk, h_lk_s)
        src18 = _land_isotope_sources(xl18_s, lw_s, d18p_s, a18_l, a18_e, K_KIN_18O_SOIL, h_l, evap_m, is_ice, lk18)
        srcd = _land_isotope_sources(
            xld_s, lw_s, ddp_s, ad_l, ad_e, K_KIN_D_OVER_18 * K_KIN_18O_SOIL, h_l, evap_m, is_ice, lkd
        )
        land_src = torch.stack([src18["s"], src18["b"], srcd["s"], srcd["b"]], dim=0)
        if int(lw_s.shape[0]) >= len(LAND_WATER_PLANES):
            t_ow = (t_ocean if t_ocean is not None else t_sfc).to(_sfc_dtype)
            _, _, a18_ow, ad_ow = equilibrium_fractionation_factors(t_ow)
            frost = lw_s[2 * N_LAND_STORES + 11 + N_SOIL_LAYERS]
            t_fr = torch.where(
                frost > 0.0, lw_s[2 * N_LAND_STORES + 12 + N_SOIL_LAYERS] / torch.clamp(frost, min=1.0e-30), t_sfc_s
            )
            a18_fr, ad_fr, _, _ = equilibrium_fractionation_factors(t_fr)
            h_ow = (
                torch.clamp(h_ocn.to(_sfc_dtype), 0.05, 0.94) if h_ocn is not None else torch.clamp(h_l, 0.05, 0.94)
            )
            k18_ow = _k18_open_water(u10_s, t_sfc_s)
            s18, b18, has_ice = _seaice_isotope_sources(
                lw_s, evap_m, (1.0e-3 * iso.d18o_snow_permil).to(_sfc_dtype), EPS_SEAICE_18O, a18_ow, a18_fr, k18_ow, h_ow
            )
            sd, bd, _ = _seaice_isotope_sources(
                lw_s, evap_m, (1.0e-3 * iso.dd_snow_permil).to(_sfc_dtype), EPS_SEAICE_HDO, ad_ow, ad_fr, K_KIN_D_OVER_18 * k18_ow, h_ow
            )
            has_ice = has_ice & (surf_type == SURF_OCEAN)
            land_src = torch.where(has_ice.unsqueeze(0), torch.stack([s18, b18, sd, bd], dim=0), land_src)
            # The column kernels take the land source wherever the surface is not ocean
            surf_type = torch.where(has_ice, torch.full_like(surf_type, SURF_LAND), surf_type)
        land_src = land_src.to(q_n.dtype)

    # Surface exchange and turbulence, plus inferred condensation and rain when the host's own fluxes are missing
    if water_flux is not None:
        assert qn_old is not None, "water_flux needs qn_old"
        q_1, rain_1, snow_1 = water_flux[0], torch.zeros_like(rain_cell), torch.zeros_like(snow_cell)
    else:
        q_1, rain_1, snow_1 = q_n, rain_cell, snow_cell
    on_gpu = can_use_crm_metal(q_n) and q_n.numel() > 0
    if on_gpu:
        out = dispatch_water_isotopes_metal(
            q_n_18o=iso.q_n_18o, q_n_hdo=iso.q_n_hdo,
            d18o_precip=iso.d18o_precip_permil, dd_precip=iso.dd_precip_permil,
            d18o_snow=iso.d18o_snow_permil, dd_snow=iso.dd_snow_permil,
            snow_iso_weight=iso.snow_iso_weight,
            q_n=q_1, temp_c=temp_c, rho_d=rho_d, dz_c=dz_c,
            surf_type=surf_type, t_sfc=t_sfc, evap_cell=evap_cell,
            rain_cell=rain_1, snow_cell=snow_1, dt=float(dt),
            rh_sfc=rh_sfc, u10_cell=u10_cell, lai_cell=lai_cell,
            surf_ocean_id=int(SURF_OCEAN),
            kappa_drop_18o=float(KAPPA_DROP_18O),
            kappa_drop_hdo=float(KAPPA_DROP_HDO),
            k_kin_18o_smooth=float(K_KIN_18O_SMOOTH),
            k_kin_hdo=float(K_KIN_HDO),
            u10_rough_switch_ms=float(U10_ROUGH_SWITCH_MS),
            k_kin_18o_soil=float(K_KIN_18O_SOIL),
            diff_ratio_18o=float(DIFF_RATIO_18O),
            diff_ratio_hdo=float(DIFF_RATIO_HDO),
            iso_ice_supersat_slope=float(ISO_ICE_SUPERSAT_SLOPE),
            iso_rain_reevap_kgm2s=float(ISO_RAIN_REEVAP_KGM2S),
            qn_old=qn_old, h_ocn=h_ocn, mix_m=mix_m, land_src=land_src,
        )
    else:
        out = maybe_cuda_compile(_step_water_isotopes_core, device=q_n.device)(
            iso.q_n_18o, iso.q_n_hdo, iso.d18o_precip_permil, iso.dd_precip_permil,
            iso.d18o_snow_permil, iso.dd_snow_permil, iso.snow_iso_weight,
            q_1, temp_c, rho_d, dz_c, surf_type, t_sfc, evap_cell, rain_1, snow_1,
            float(dt), rh_sfc, u10_cell, lai_cell, qn_old, h_ocn, mix_m, land_src,
        )
    if lw_s is not None and is_ice is not None:
        x0_18_s = out[8].to(_sfc_dtype)
        x0_d_s = out[9].to(_sfc_dtype)
        xl18_new, ro18, _ = _land_isotope_update(xl18_s, lw_s, src18, x0_18_s, is_ice)
        xld_new, rod, _ = _land_isotope_update(xld_s, lw_s, srcd, x0_d_s, is_ice)
        if iw_s is not None:
            assert lk18 is not None and lkd is not None and downstream_idx is not None
            assert xlk18_s is not None and xlkd_s is not None
            assert iso.x_river_18o is not None and iso.x_river_hdo is not None
            xlk18_new, xriv18_new, xl18_new = _inland_isotope_update(
                xlk18_s, iso.x_river_18o.to(_sfc_dtype), xl18_new, lw_s, iw_s, lk18, x0_18_s, ro18, downstream_idx
            )
            xlkd_new, xrivd_new, xld_new = _inland_isotope_update(
                xlkd_s, iso.x_river_hdo.to(_sfc_dtype), xld_new, lw_s, iw_s, lkd, x0_d_s, rod, downstream_idx
            )
            iso.x_lake_18o = xlk18_new.to(q_n.dtype)
            iso.x_lake_hdo = xlkd_new.to(q_n.dtype)
            iso.x_river_18o = xriv18_new.to(q_n.dtype)
            iso.x_river_hdo = xrivd_new.to(q_n.dtype)
        iso.x_land_18o = xl18_new.to(q_n.dtype)
        iso.x_land_hdo = xld_new.to(q_n.dtype)
    has_qp = q_p_old is not None and q_p_new is not None and iso.q_p_18o is not None and iso.q_p_hdo is not None
    if water_flux is not None:
        conv = dispatch_water_isotopes_conv_metal if on_gpu else _step_convective_isotopes_core
        out = conv(
            out[0], out[1], out[2], out[3], out[5], out[6], out[7],
            q_n, rho_d, dz_c, rain_cell, snow_cell, water_flux, float(dt),
            *((q_p_old, q_p_new, iso.q_p_18o, iso.q_p_hdo) if has_qp else ()),
        )
        if has_qp:
            iso.q_p_18o, iso.q_p_hdo = out[8], out[9]
    elif has_qp:
        assert q_p_old is not None and q_p_new is not None
        qp_0 = torch.clamp(q_p_old, min=0.0)
        qp_1 = torch.clamp(q_p_new, min=0.0)
        old_s, qn_s = torch.clamp(qp_0, min=1.0e-12), torch.clamp(q_n, min=1.0e-12)
        dq_pos = torch.clamp(qp_1 - qp_0, min=0.0)
        new_qp_isos = []
        for qp_i, qn_i in ((iso.q_p_18o, out[0]), (iso.q_p_hdo, out[1])):
            r_n = torch.clamp(qn_i / qn_s, min=0.0)
            r_p = torch.where(qp_0 > 1.0e-12, torch.clamp(qp_i / old_s, min=0.0), r_n)
            # When q_p grows without water_flux, newly suspended precip enters at current R_n (never stale R_p);
            # when q_p shrinks, remaining q_p retains its own ratio R_p.
            new_qp_isos.append(torch.where(qp_1 >= qp_0, torch.clamp(qp_i, min=0.0) + dq_pos * r_n, qp_1 * r_p))
        iso.q_p_18o, iso.q_p_hdo = new_qp_isos[0], new_qp_isos[1]
    (
        iso.q_n_18o, iso.q_n_hdo, iso.d18o_precip_permil, iso.dd_precip_permil, iso.dexcess_permil,
        iso.d18o_snow_permil, iso.dd_snow_permil, iso.snow_iso_weight,
    ) = out[:8]
    if dq_chem is not None:
        iso.q_n_18o, iso.q_n_hdo = (
            _chemical_water_isotopes(q, q_n, q_chem_new, 1.0e-3 * d) for q, d in
            ((iso.q_n_18o, D18O_CH4_WATER), (iso.q_n_hdo, DD_CH4_WATER))
        )
