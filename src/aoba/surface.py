"""Unified Land-Snow-Ice-Ocean surface coupling, multi-layer freeze-thaw soil, and sea ice.

Couples terrestrial canopy, snowpack, frozen soil, open ocean, and sea-ice thermodynamics
with zero external PFT, soil-texture, or albedo lookup maps:

1. Fractional Snow Cover, Snow Burial, Aging Snow Albedo, & Glacier Runoff Cap:
   - Swenson & Lawrence (2012, J. Geophys. Res., 117, D21107, Eqs. 3-6) &
     Nitta et al. (2014, J. Climate, 27, 3318-3330):
     Subgrid topographic/hysteretic fractional snow-covered area `A_sn`.
   - MATSIRO6 Document Writing Team (2021, CCSR Report No. 66, Ch. 2 Eqs. 2.1-2.3) &
     Abolafia-Rosenzweig et al. (2021, JAMES, 13, e2021MS002665):
     Snow-burial masking of canopy height `h_exp` and leaf area `L_exp`.
   - Yang et al. (1997, J. Climate, 10, 353-373) & MATSIRO6 (2021, Eq. 3.1, Sec. 8.6 Eq. 8.44,
     & Sec. 8.8.1 Eqs. 8.58-8.62):
     Two-band (VIS/NIR) prognostic snow aging, solar-zenith dependence, and `1000 kg m^-2`
     glacier runoff cap.
2. Map-Free Two-Band Albedo & Three-Component Evapotranspiration:
   - Oleson et al. (2013, CLM4.5 Tech. Note, Sec. 3.2) & Lee & Khairoutdinov (2015, Eq. 21):
     Moisture-dependent bare-soil VIS & NIR albedo (bright dry desert sand -> dark wet soil).
   - Dai, Dickinson, & Wang (2004, J. Climate, 17, 2281-2299, Eqs. 5-9 & App. A):
     Two-Big-Leaf canopy radiative transfer and sunlit/shaded foliage energy balance.
   - Sakaguchi & Zeng (2009, J. Geophys. Res., 114, D01107), Lee & Khairoutdinov (2015,
     SLM Eqs. 5-16, 24-28 & App. A Eqs. A8-A14), & MATSIRO6 (2021, Sec. 5.4 & Ch. 7):
     Partitioning of evapotranspiration into sunlit/shaded transpiration, wet-canopy
     interception evaporation/sublimation, and stability-corrected bare-soil evaporation.
    - Lawrence et al. (2020, CLM5 Tech. Note, Eqs. 5.72-5.81, 5.109-5.113, 5.139, 7.2-7.23) &
      Swenson & Lawrence (2014): liquid-only tanh canopy interception, (W_can/W_max)^(2/3) wetted
      fraction, water-limited wet-canopy conductance, and dry-surface-layer soil resistance.
3. Five-Layer Soil Heat Conduction & Freeze-Thaw Permafrost Phase Change:
   - Nishizawa, Tomita, & Team SCALE (2025, SCALE-RM v5.5.5, Sec. 8.7.1 Eqs. 8.384-8.418),
     MATSIRO6 (2021, Ch. 10 Eqs. 10.1-10.27), & Clapp & Hornberger (1978, WRR, 14, 601-604):
     Implicit batched Thomas soil thermal diffusion down to 3.0 m depth with moisture-dependent
     thermal conductivity and exact enthalpy-conserving 0 degC liquid-ice phase change.
4. Ocean Surface Albedo, Slab Mixed Layer, & Fractional-Lead Thermodynamic Sea Ice:
   - Briegleb et al. (1986, J. Climate Appl. Meteorol., 25, 214-226, Eq. 11) &
     MIROC6 (2021, Sec. 3.8): Solar-zenith-dependent open-ocean direct/diffuse albedo.
   - Miller, Beljaars, & Palmer (1992, J. Climate, 5, 418-434): Viscous + Charnock roughness.
   - Semtner (1976, J. Phys. Oceanogr., 6, 379-389), Codron (2012, Clim. Dyn., 38, 379-389),
     & SCALE-RM (2025, Sec. 8.6 Eqs. 8.328-8.358):
     Slab ocean mixed layer with snowfall fusion cooling and fractional-lead sea ice `f_i`.

AOBA Formulation Reference: Sec. 7.6 Eqs. (7.32)-(7.38) & Sec. 9.2 Eq. (9.1) (3-Source Energy Balance, Snow/SNICAR, 5-Layer Soil & Sea Ice).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.biosphere import (
    BiosphereState,
    CHI_LEAF_MAX,
    CHI_LEAF_MIN,
    CROWN_LAI_MIN,
    KD_PRIME_PAR,
    LEAF_SCAT_NIR,
    LEAF_SCAT_VIS,
    canopy_sunlit_sw_fraction,
    canopy_two_stream_albedo_dai,
    compute_optimal_soil_water_beta,
    compute_two_leaf_gas_exchange,
    init_biosphere_state,
    prepare_two_leaf_allocation,
)
from aoba.kernels import (
    can_use_elem_metal,
    dispatch_kahan_add_metal,
    dispatch_root_zone_water_5layer_metal,
    dispatch_soil_hydro_5layer_metal,
    dispatch_soil_thermo_5layer_metal,
    dispatch_surface_albedos_metal,
    dispatch_surface_land_newton_jac_metal,
    dispatch_surface_land_post_newton_metal,
    dispatch_surface_land_pre_bio_metal,
    dispatch_surface_land_pre_newton_metal,
    dispatch_surface_ocean_pre_transfer_metal,
    dispatch_surface_ocean_seaice_post_metal,
    solve_tridiagonal_batched,
)
from aoba.runtime import can_use_cuda_graph, maybe_cuda_compile, resolve_device_index, run_cuda_graph_cached
from aoba.thermodynamics import esat_ice, esat_liquid, qsat_mixed
from aoba.turbulence import (
    KINEMATIC_VISC_AIR,
    canopy_roughness_raupach,
    compute_surface_transfer,
    ocean_roughness_miller,
)

# ---------------------------------------------------------------------------
# 1. Universal Soil, Snow, & Sea-Ice Constants (MATSIRO6, SCALE-RM Sec. 8.6-8.7, CLM4.5)
# ---------------------------------------------------------------------------
SOIL_LAYER_DEPTHS: tuple[float, ...] = (0.05, 0.15, 0.40, 0.80, 3.10)  # 5 layers = 4.50 m total [m]
N_SOIL_LAYERS: int = len(SOIL_LAYER_DEPTHS)

# Universal mineral soil baseline (Clapp & Hornberger, 1978 medium loam; SCALE-RM Sec. 8.7.1)
RHO_WATER: float = 1000.0          # Liquid freshwater density [kg m^-3]
RHO_ICE_SOLID: float = 917.0       # Solid ice density [kg m^-3]
CP_LIQ_WATER: float = 4186.0       # Specific heat of liquid water c_l [J kg^-1 K^-1]
CP_ICE_SOLID: float = 2106.0       # Specific heat of solid ice c_i [J kg^-1 K^-1]
CS_DRY_SOIL: float = 1.26e6        # Volumetric heat capacity of dry mineral soil matrix C_s [J m^-3 K^-1]
KAPPA_DRY_SOIL: float = 0.30       # Dry mineral soil thermal conductivity [W m^-1 K^-1] (MATSIRO6 Eq. 10.4)
COOL_SKIN_MAX_K: float = 0.60      # Maximum molecular cool-skin temperature depression [K] (Fairall et al., 1996)
SOIL_POROSITY: float = 0.43        # Volumetric saturation porosity w_sat [m^3 m^-3] (Clapp & Hornberger, 1978)
PSI_SAT_SOIL: float = -0.20        # Saturated matric head psi_s [m] (Clapp & Hornberger, 1978)
B_CLAPP_SOIL: float = 5.39         # Clapp & Hornberger (1978) retention exponent b [-]
K_SAT_SOIL: float = 7.0e-6         # Saturated hydraulic conductivity K_sat [m s^-1] (Clapp & Hornberger, 1978, Table 2 loam)
ICE_IMPEDANCE_OMEGA: float = 6.0   # Frozen-soil hydraulic impedance exponent Omega [-] (Swenson et al., 2012; CLM5 Eq. 7.89)

# Canopy hydrology (CLM5 Tech. Note Sec. 7.1, Eqs. 7.4, 7.12, 7.23; Dickinson et al., 1993)
WC_MAX_PER_LAI: float = 0.12       # Maximum liquid canopy storage per unit LAI p_liq [kg m^-2] (CLM5 Eq. 7.12; Shuttleworth, 1988)
ALPHA_INTERCEPT_LIQ: float = 0.45  # Fraction of a leaf collecting rain alpha_liq in f_pi = alpha tanh(L) (CLM5 Eq. 7.4)
F_WET_MAX: float = 0.28            # Upper bound on wetted canopy fraction f_wet (CLM5/Dickinson canopy evaporation)

# Land skin energy-balance solver: number of fixed Newton passes (1 = single linearized pass; CLM5 Sec. 5.3 iterates to convergence)
# Three passes remove >95% of the single-pass error at +4% cost (10 passes: +27% cost for no visible gain in coupled runs).
LAND_EB_ITERATIONS: int = 3

# Dry-surface-layer (DSL) bare-soil evaporation resistance (Swenson & Lawrence, 2014; CLM5 Eqs. 5.72-5.81)
DSL_DMAX_MM: float = 15.0          # Maximum DSL thickness D_max [mm] (CLM5 Eq. 5.77)
DSL_THETA_INIT_FRAC: float = 0.8   # DSL initiation moisture theta_init as a fraction of porosity [-] (secondary-source value)
PSI_AIR_MM: float = 1.0e7          # Air-dry matric potential Psi_air [mm] (CLM5 Eq. 5.78)

# Snow & albedo constants (MATSIRO6 Ch. 8; Yang et al., 1997)
RHO_SNOWPACK: float = 250.0        # Representative bulk snowpack density [kg m^-3]
SWE_GLACIER_MAX: float = 200.0    # Maximum SWE before glacier calving/runoff [kg m^-2] (MATSIRO6 Eq. 8.44)
TAU_SNOW_AGE: float = 1.0e6        # Snow aging timescale tau_age [s] (Yang et al., 1997; MATSIRO6 Eq. 8.60)
ALB_SNOW_VIS_NEW: float = 0.95     # Clean fresh snow visible albedo [-] (SNICAR; Flanner et al., 2007)
ALB_SNOW_NIR_NEW: float = 0.73     # Clean fresh snow near-IR albedo [-] (SNICAR; Flanner et al., 2007)
ALB_SNOW_VIS_OLD: float = 0.74     # Aged snow visible albedo [-] (MATSIRO6 Sec. 8.8.1)
ALB_SNOW_NIR_OLD: float = 0.48     # Aged snow near-IR albedo [-] (Yang et al., 1997)
EMISSIVITY_LAND: float = 0.98      # Thermal IR emissivity of vegetated/bare/snow land [-]
EMISSIVITY_OCEAN: float = 0.985    # Thermal IR emissivity of seawater/sea ice [-]

# Fractional-lead sea-ice constants (Hibler, 1979; Semtner, 1976; McPhee, 1992)
MC_SEAICE_CRIT: float = 760.0      # Demarcation sea-ice mass for 100% ice cover (h_0 = 0.83 m) [kg m^-2]
ALB_SEAICE_VIS: float = 0.78       # Bare melting sea-ice visible albedo [-] (Perovich et al., 2002; Ebert & Curry, 1993)
ALB_SEAICE_NIR: float = 0.43       # Bare melting sea-ice near-IR albedo [-]
ALB_SEAICE_COLD_VIS: float = 0.86  # Cold dry frozen bare sea-ice visible albedo [-] (Ebert & Curry, 1993)
ALB_SEAICE_COLD_NIR: float = 0.60  # Cold dry frozen bare sea-ice near-IR albedo [-] (Ebert & Curry, 1993)
# SNICAR Michaelis-Menten snow/sea-ice impurity darkening (Flanner et al., 2007, JGR, 112, D11202)
SNICAR_BC_ABS_M2KG: float = 2.0e5  # BC visible darkening coefficient [m^2 kg^-1] (M_1/2 = 5e-6 kg m^-2 ~ 1000 ng/g)
SNICAR_DUST_ABS_M2KG: float = 2.0e2  # Dust visible darkening coefficient [m^2 kg^-1] (M_1/2 = 5e-3 kg m^-2 ~ 1000 ppmw)
SNICAR_D_MAX: float = 0.45         # Asymptotic visible albedo reduction fraction [-]
ALB_POND_VIS: float = 0.27         # Bare sea-ice melt-pond visible albedo [-] (Perovich et al., 2002)
ALB_POND_NIR: float = 0.08         # Bare sea-ice melt-pond near-IR albedo [-]
ALB_SOLAR_PV_VIS: float = 0.13     # Silicon PV effective thermal visible albedo (reflectance + exported power; Li et al., 2018) [-]
ALB_SOLAR_PV_NIR: float = 0.17     # Silicon PV effective thermal near-IR albedo (Barron-Gafford et al., 2016; Li et al., 2018) [-]
C_H_ICE_OCN: float = 0.0055        # Ocean-ice turbulent basal heat transfer Stanton number [-] (McPhee, 1992)
U_STAR_ICE_MIN: float = 0.003      # Minimum under-ice oceanic friction velocity [m s^-1] (McPhee, 1992)
W_AQUIFER_MAX_MM: float = 5000.0   # Unconfined groundwater aquifer storage cap [kg m^-2 = mm] (Niu et al., 2007)
TAU_BASEFLOW_S: float = 90.0 * 86400.0  # Unconfined aquifer baseflow relaxation timescale [s]
DZ_DEEP_BEDROCK: float = 5.0       # Deep thermal bedrock slab thickness beneath 5-layer soil [m]
CS_DEEP_BEDROCK: float = 2.0e6     # Volumetric heat capacity of deep bedrock [J m^-3 K^-1]
KAPPA_DEEP_BEDROCK: float = 2.5    # Thermal conductivity of deep bedrock [W m^-1 K^-1]

# Surface type codes derived algebraically from Earth2014 (Hirt & Rexer, 2015)
SURF_OCEAN: int = 0                # Open ocean / shelf water (SUR - TBI > 0)
SURF_LAND: int = 1                 # Non-glaciated continental land (SUR == TBI, ICE == 0)
SURF_ICESHEET: int = 2             # Grounded continental ice sheet (SUR == TBI, ICE > 0)


# ---------------------------------------------------------------------------
# 2. Prognostic Surface State & Initialization
# ---------------------------------------------------------------------------
@dataclass
class SurfaceState:
    """Complete prognostic surface state across arbitrary tile grid shape `[...]`."""

    surf_type: torch.Tensor       # Integer mask: 0=ocean, 1=land, 2=grounded ice sheet `[...]`
    z_topo: torch.Tensor          # Surface elevation above sea level [m] `[...]`
    sigma_topo: torch.Tensor      # Subgrid topographic std-dev [m] `[...]`

    # Land & ice-sheet states
    t_soil: torch.Tensor          # 5-layer soil/firn temperatures `[N_SOIL, ...]` [K]
    w_liq_soil: torch.Tensor      # 5-layer volumetric liquid water `[N_SOIL, ...]` [m^3 m^-3]
    w_ice_soil: torch.Tensor      # 5-layer volumetric soil ice `[N_SOIL, ...]` [m^3 m^-3]
    w_root: torch.Tensor          # Prognostic root-zone available water bucket `W` [kg m^-2]
    w_canopy: torch.Tensor        # Intercepted canopy water/snow mass `W_c` [kg m^-2]
    t_canopy: torch.Tensor        # Effective foliage temperature [K]
    swe_land: torch.Tensor        # Land/glacier snow water equivalent `S_n` [kg m^-2]
    swe_max_season: torch.Tensor  # Seasonal peak SWE for melt hysteresis (Swenson & Lawrence, 2012) [kg m^-2]
    snow_age: torch.Tensor        # Nondimensional snow age `A_g` (Yang et al., 1997) [-]

    # Ocean & sea-ice states
    t_ocean_ml: torch.Tensor      # Ocean mixed-layer temperature `T_ml` [K]
    h_ocean_ml: torch.Tensor      # Ocean mixed-layer depth `H_ml` [m]
    u_star_ocean: torch.Tensor    # Previous-step ocean friction velocity `u_*` [m s^-1]
    m_seaice: torch.Tensor        # Sea-ice mass per unit cell area `M_i` [kg m^-2]
    t_seaice: torch.Tensor        # Sea-ice skin/interior temperature `T_i` [K]
    swe_seaice: torch.Tensor      # Snow water equivalent on sea ice [kg m^-2]

    # Embedded EEO biosphere state
    bio: BiosphereState
    t_ocean_ml_comp: torch.Tensor | None = None  # Kahan float32 rounding compensation for T_ml [K]
    # Optional 3-source warm-start temperatures (backward-compatible with older restart checkpoints)
    t_leaf_sun: torch.Tensor | None = None       # Sunlit leaf equilibrium temperature [K]
    t_leaf_sh: torch.Tensor | None = None        # Shaded leaf equilibrium temperature [K]
    t_gnd_skin: torch.Tensor | None = None       # Ground/snow skin temperature under canopy [K]
    # Optional SNICAR snow/sea-ice surface light-absorbing impurities (Flanner et al., 2007, 2009)
    bc_snow: torch.Tensor | None = None          # Top-2cm snow/ice black carbon load [kg BC m^-2]
    dust_snow: torch.Tensor | None = None        # Top-2cm snow/ice mineral dust load [kg dust m^-2]
    # 3-layer Bitz & Lipscomb (1999) interior sea-ice temperatures [3, ...] [K]
    t_seaice_layers: torch.Tensor | None = None
    # Optional LULCC cropland/pasture fractions mirrored from maml_land [-]
    f_crop: torch.Tensor | None = None
    f_pasture: torch.Tensor | None = None
    # Prognostic surface-ocean salinity [psu] & sea-ice melt-pond fraction [-]
    s_ocean_ml: torch.Tensor | None = None
    f_pond: torch.Tensor | None = None
    # Prognostic canopy snow [kg m^-2], deep bedrock temperature [K], aquifer storage [mm], & peat fraction [-]
    w_snow_canopy: torch.Tensor | None = None
    t_soil_deep: torch.Tensor | None = None
    w_aquifer_mm: torch.Tensor | None = None
    f_org_soil: torch.Tensor | None = None
    f_ice_prog: torch.Tensor | None = None       # Optional ITD prognostic sea-ice concentration [-]
    f_solar_pv: torch.Tensor | None = None       # Optional HESM utility-scale solar PV ground-cover fraction [-]
    soil_sand: torch.Tensor | None = None        # Optional 5-layer mineral sand mass fraction [5, ...] [-]
    soil_clay: torch.Tensor | None = None        # Optional 5-layer mineral clay mass fraction [5, ...] [-]
    # Theme H: Optional MAML urban canopy fields (all None when enable_maml_urban=False for 0-ULP parity)
    f_urban: torch.Tensor | None = None                # Urban tile/cell fraction [-]
    w_urb_puddle: torch.Tensor | None = None           # Impervious pavement puddle water [kg m^-2 == mm]
    w_urb_puddle_comp: torch.Tensor | None = None      # Kahan compensator for w_urb_puddle [kg m^-2]
    q_anthro_wm2: torch.Tensor | None = None           # Anthropogenic heat flux Q_F [W m^-2]
    urban_cool_roof_frac: torch.Tensor | None = None   # Cool-roof adoption fraction [-]
    urban_h_bld_m: torch.Tensor | None = None          # Mean building height H_bld [m]
    urban_h_over_w: torch.Tensor | None = None         # Street-canyon aspect ratio H/W [-]
    urban_lambda_p: torch.Tensor | None = None         # Building plan-area index lambda_p [-]
    urban_gamma_imp: torch.Tensor | None = None        # Impervious built fraction within urban tile [-]

    def invalidate_surface_type_caches(self) -> None:
        """Invalidate cached int32 surface-type device buffers & CUDA Graph epoch after ice-sheet/topography changes."""
        self._surf_type_version = int(getattr(self, "_surf_type_version", 0)) + 1
        for attr in ("_surf_type_i32", "_surf_type_i32_src"):
            if hasattr(self, attr):
                delattr(self, attr)


def step_snow_impurity_darkening(
    sfc: SurfaceState,
    bc_dep_kgm2s: torch.Tensor | None,
    dust_dep_kgm2s: torch.Tensor | None,
    snow_fall_kgm2s: torch.Tensor,
    dt: float,
) -> None:
    """Update top-layer snow/sea-ice BC & dust impurities via exact exponential burial/scavenging (Flanner et al., 2007)."""
    has_cover = (sfc.swe_land > 0.5) | (sfc.swe_seaice > 0.5) | (sfc.m_seaice > 10.0)
    if sfc.bc_snow is None:
        sfc.bc_snow = torch.zeros_like(sfc.swe_land)
    if sfc.dust_snow is None:
        sfc.dust_snow = torch.zeros_like(sfc.swe_land)
    # Burial by fresh snow (15 kg m^-2 fresh SWE buries surface layer) + 45-day melt/sublimation washout
    k_bury = torch.clamp(snow_fall_kgm2s, min=0.0) / 15.0 + 1.0 / (45.0 * C.SECONDS_PER_DAY)
    decay = torch.exp(-torch.clamp(k_bury * dt, max=20.0))
    int_fac = torch.where(k_bury > 1.0e-12, -torch.expm1(-torch.clamp(k_bury * dt, max=20.0)) / torch.clamp(k_bury, min=1.0e-12), torch.full_like(k_bury, float(dt)))
    bc_in = torch.clamp(bc_dep_kgm2s, min=0.0) if bc_dep_kgm2s is not None else torch.zeros_like(sfc.swe_land)
    du_in = torch.clamp(dust_dep_kgm2s, min=0.0) if dust_dep_kgm2s is not None else torch.zeros_like(sfc.swe_land)
    sfc.bc_snow = torch.where(has_cover, torch.clamp(sfc.bc_snow * decay + bc_in * int_fac, 0.0, 5.0e-5), torch.zeros_like(sfc.bc_snow))
    sfc.dust_snow = torch.where(has_cover, torch.clamp(sfc.dust_snow * decay + du_in * int_fac, 0.0, 5.0e-2), torch.zeros_like(sfc.dust_snow))


def _compute_snicar_darkening_frac(bc_m: torch.Tensor, du_m: torch.Tensor) -> torch.Tensor:
    """Smooth Michaelis-Menten snow/sea-ice visible darkening fraction (Flanner et al., 2007, Eq. 7.33)."""
    tau_imp = float(SNICAR_BC_ABS_M2KG) * bc_m + float(SNICAR_DUST_ABS_M2KG) * du_m
    return float(SNICAR_D_MAX) * (tau_imp / (1.0 + tau_imp))


def _kahan_add(val: torch.Tensor, delta: torch.Tensor, comp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate small `delta` onto `val` (~280 K) in float32 without swamping loss."""
    if (
        val.numel() > 0
        and not val.requires_grad
        and not delta.requires_grad
        and delta.dtype == torch.float32
        and comp.dtype == torch.float32
        and delta.device == val.device
        and comp.device == val.device
        and delta.shape == val.shape
        and comp.shape == val.shape
        and can_use_elem_metal(val)
    ):
        return dispatch_kahan_add_metal(val, delta, comp)
    y = delta + comp
    t = val + y
    new_comp = torch.where(val.abs() >= y.abs(), (val - t) + y, (y - t) + val)
    return t, new_comp


@dataclass
class SurfaceFluxDiagnostics:
    """Atmospheric lower-boundary fluxes and radiative properties returned by `step_surface`."""

    shf: torch.Tensor             # Upward sensible heat flux `H` [W m^-2]
    lhf: torch.Tensor             # Upward latent heat flux `lambda * E` [W m^-2]
    evap: torch.Tensor            # Upward water-vapor mass flux `E` [kg m^-2 s^-1]
    tau_x: torch.Tensor           # Upward momentum flux (opposing wind: `-rho C_M U u_1`) [N m^-2]
    tau_y: torch.Tensor           # Upward meridional momentum flux [N m^-2]
    u_star: torch.Tensor          # Surface friction velocity `u_*` [m s^-1]
    buoy_flux: torch.Tensor       # Kinematic surface buoyancy flux `(g/theta_0) <w'theta_v'>` [m^2 s^-3]

    alb_vis_dir: torch.Tensor     # Surface direct-beam visible (SW1) albedo [-]
    alb_vis_dif: torch.Tensor     # Surface diffuse visible (SW1) albedo [-]
    alb_nir_dir: torch.Tensor     # Surface direct-beam near-IR (SW2) albedo [-]
    alb_nir_dif: torch.Tensor     # Surface diffuse near-IR (SW2) albedo [-]
    t_rad_sfc: torch.Tensor       # Effective radiative skin temperature `(LW_emit / sigma)^(1/4)` [K]
    emiss_sfc: torch.Tensor       # Surface longwave emissivity [-]
    d_disp: torch.Tensor          # Aerodynamic zero-plane displacement `d` [m]
    z0m: torch.Tensor             # Momentum roughness length `z_0m` [m]

    runoff_total: torch.Tensor    # Liquid + glacier runoff mass flux to return to ocean [kg m^-2 s^-1]
    runoff_ice: torch.Tensor      # Solid glacier calving component (for fusion enthalpy closure) [kg m^-2 s^-1]
    gpp: torch.Tensor             # Ecosystem gross primary production [umol CO2 m^-2 s^-1]
    f_seaice: torch.Tensor        # Diagnosed fractional sea-ice area `f_i` [-]
    f_snow_land: torch.Tensor     # Diagnosed fractional snow cover on land `A_sn` [-]
    smb_ice_flux: torch.Tensor | None = None  # Climatic snow/ice surface mass balance flux [kg m^-2 s^-1]
    resp_leaf: torch.Tensor | None = None     # Canopy leaf dark respiration R_d [umol CO2 m^-2 s^-1]
    an_net: torch.Tensor | None = None        # Canopy net CO2 assimilation (GPP - R_d) [umol CO2 m^-2 s^-1]
    transp: torch.Tensor | None = None        # Canopy transpiration water flux [kg m^-2 s^-1]
    runoff_sfc: torch.Tensor | None = None    # Overland surface liquid runoff [kg m^-2 s^-1]
    land_water: torch.Tensor | None = None    # Internal land fluxes [4 + N_SOIL, ...] then sea-ice fluxes [4, ...], see `land_water_flux_planes` and `seaice_water_planes` [kg m^-2 s^-1]


def land_water_stores(sfc: SurfaceState) -> torch.Tensor:
    """Return the land water stores `[N_SOIL + 3, ...]` [kg m^-2]: canopy, snow, soil layers (liquid + ice), aquifer.

    Snow held by the canopy is counted with the snowpack.
    """
    snow = sfc.swe_land if sfc.w_snow_canopy is None else sfc.swe_land + sfc.w_snow_canopy
    aquifer = torch.zeros_like(sfc.swe_land) if sfc.w_aquifer_mm is None else sfc.w_aquifer_mm
    can_store = sfc.w_canopy if sfc.w_urb_puddle is None else sfc.w_canopy + sfc.w_urb_puddle
    dz, _, _ = _get_soil_geom_tensors(sfc.w_liq_soil.device, sfc.w_liq_soil.dtype, sfc.w_liq_soil.shape[1:])
    soil = dz * (RHO_WATER * sfc.w_liq_soil + RHO_ICE_SOLID * sfc.w_ice_soil)
    return torch.cat([can_store.unsqueeze(0), snow.unsqueeze(0), soil, aquifer.unsqueeze(0)], dim=0)


def land_water_flux_planes(
    w_liq: torch.Tensor,          # [N_SOIL, ...] soil liquid before the hydrology step [m^3 m^-3]
    s_root_cap: torch.Tensor,
    f_org_soil: torch.Tensor | None,
    rain_thru: torch.Tensor,
    melt_tot: torch.Tensor,
    e_soil: torch.Tensor,
    e_trans: torch.Tensor,
    dew_ground: torch.Tensor,
    dt: float,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stack throughfall, snowmelt, soil evaporation, liquid dew on the ground and root uptake of each layer.

    Returns `[4 + N_SOIL, ...]` [kg m^-2 s^-1]. The uptake repeats the split used inside `_soil_hydro_core`.
    """
    w_avail, w_up, _ = compute_root_zone_weights_and_water(
        w_liq, s_root_cap, f_org_soil=f_org_soil, soil_sand=soil_sand, soil_clay=soil_clay,
    )
    avail = torch.where(w_avail > 1.0e-6, w_avail, torch.zeros_like(w_avail)).unsqueeze(0) * w_up
    avail = torch.cat([torch.clamp(avail[:1] - e_soil.unsqueeze(0) * dt, min=0.0), avail[1:]], dim=0)
    tot = avail.sum(dim=0)
    e_cap = torch.minimum(torch.clamp(e_trans, min=0.0), tot / dt)
    uptake = e_cap.unsqueeze(0) * avail / torch.clamp(tot, min=1.0e-6).unsqueeze(0)
    return torch.cat([torch.stack([rain_thru, melt_tot, e_soil, dew_ground], dim=0), uptake], dim=0)


def seaice_water_planes(
    subl: torch.Tensor,           # [...] sublimation on the ice share of the cell, frost if negative [kg m^-2 s^-1]
    swe_old: torch.Tensor,        # [...] snow on sea ice before the step [kg m^-2 of the cell]
    f_ice: torch.Tensor,
    precip_snow: torch.Tensor,
    t_seaice: torch.Tensor,       # [...] sea-ice surface temperature after the step [K]
    dt: float,
) -> torch.Tensor:
    """Split sea-ice sublimation as `_ocean_seaice_post_core` does: snow first, bare ice beyond it.

    Returns `[4, ...]`: sublimation of snow, of bare ice, frost [kg m^-2 s^-1], and frost times the ice temperature.
    """
    swe_raw = torch.clamp(swe_old, min=0.0) + float(dt) * (f_ice * precip_snow - subl)
    s_pos = torch.clamp(subl, min=0.0)
    s_ice = torch.minimum(torch.clamp(-swe_raw, min=0.0) / float(dt), s_pos)
    frost = torch.clamp(-subl, min=0.0)
    return torch.stack([s_pos - s_ice, s_ice, frost, frost * t_seaice], dim=0)


def _default_aquifer_mm(
    surf_type: torch.Tensor,
    w_liq_soil: torch.Tensor,
    w_ice_soil: torch.Tensor,
    t_soil: torch.Tensor,
    por_bot: float | torch.Tensor = SOIL_POROSITY,
) -> torch.Tensor:
    """Initialize unconfined aquifer storage scaled by bottom-layer liquid wetness and unfrozen status."""
    sat_bot = torch.clamp(w_liq_soil[-1] / por_bot, 0.0, 1.0)
    unfrz_bot = torch.clamp(1.0 - w_ice_soil[-1] / por_bot, 0.0, 1.0)
    t_ok = (t_soil[-1] >= C.T_FREEZE) & (surf_type == SURF_LAND)
    return torch.where(t_ok, 400.0 * sat_bot * unfrz_bot, torch.zeros_like(w_liq_soil[-1]))


def attach_soil_texture(
    sfc: SurfaceState,
    soil_sand: torch.Tensor,
    soil_clay: torch.Tensor,
) -> None:
    """Attach 5-layer mineral `(sand, clay)` fractions `[5, ...]` and align initial soil pore caps."""
    from aoba.soil_texture import pedotransfer_mineral_properties

    dev = sfc.t_soil.device
    dtype = sfc.t_soil.dtype
    fs = soil_sand.to(device=dev, dtype=dtype)
    fc = soil_clay.to(device=dev, dtype=dtype)
    sfc.soil_sand = fs
    sfc.soil_clay = fc
    por_min, _, _, _, _, _ = pedotransfer_mineral_properties(fs, fc, kappa_dry_ref=KAPPA_DRY_SOIL)
    if sfc.f_org_soil is not None:
        fo = torch.clamp(sfc.f_org_soil, 0.0, 0.85)
        por_eff = (1.0 - fo) * por_min + fo * 0.90
    else:
        por_eff = por_min
    is_ice = (sfc.surf_type == SURF_ICESHEET).unsqueeze(0)
    sfc.w_ice_soil = torch.where(is_ice, por_eff, torch.minimum(torch.clamp(sfc.w_ice_soil, min=0.0), por_eff))
    w_liq_cap = torch.clamp(por_eff - sfc.w_ice_soil, min=0.0)
    sfc.w_liq_soil = torch.where(is_ice, torch.zeros_like(sfc.w_liq_soil), torch.minimum(torch.clamp(sfc.w_liq_soil, min=0.0), w_liq_cap))
    is_veg = sfc.surf_type == SURF_LAND
    w_root0, _, _ = compute_root_zone_weights_and_water(
        sfc.w_liq_soil, sfc.bio.s_root_cap, f_org_soil=sfc.f_org_soil, soil_sand=fs, soil_clay=fc,
    )
    sfc.w_root = torch.where(is_veg, w_root0, torch.zeros_like(sfc.w_root))
    sfc.w_aquifer_mm = _default_aquifer_mm(sfc.surf_type, sfc.w_liq_soil, sfc.w_ice_soil, sfc.t_soil, por_bot=por_eff[-1])


def init_surface_state(
    surf_type: torch.Tensor,
    z_topo: torch.Tensor | None = None,
    sigma_topo: torch.Tensor | None = None,
    t_init: float = 295.0,
    h_ml_ocean: float = 50.0,
) -> SurfaceState:
    """Initialize a consistent `SurfaceState` across tile shape `surf_type.shape`."""
    dev = surf_type.device
    shape = surf_type.shape
    f_dtype = torch.float32
    st = surf_type.to(dtype=torch.int64)

    z_t = torch.zeros(shape, device=dev, dtype=f_dtype) if z_topo is None else z_topo.to(dev, f_dtype)
    sig_t = torch.full(shape, 50.0, device=dev, dtype=f_dtype) if sigma_topo is None else sigma_topo.to(dev, f_dtype)

    is_veg = st == SURF_LAND
    is_ice = st == SURF_ICESHEET
    bio = init_biosphere_state(shape, is_veg, device=dev, dtype=f_dtype)

    t_land0 = torch.where(is_ice, torch.full(shape, 255.0, device=dev, dtype=f_dtype), torch.full(shape, t_init, device=dev, dtype=f_dtype))
    t_soil = t_land0.unsqueeze(0).repeat((N_SOIL_LAYERS,) + (1,) * len(shape))
    w_liq = torch.where(
        is_ice.unsqueeze(0),
        torch.zeros_like(t_soil),
        torch.full_like(t_soil, 0.25),
    )
    w_ice = torch.where(
        is_ice.unsqueeze(0),
        torch.full_like(t_soil, SOIL_POROSITY),
        torch.zeros_like(t_soil),
    )

    swe0 = torch.where(is_ice, torch.full(shape, SWE_GLACIER_MAX, device=dev, dtype=f_dtype), torch.zeros(shape, device=dev, dtype=f_dtype))

    w_root0, _, _ = compute_root_zone_weights_and_water(w_liq, bio.s_root_cap)
    return SurfaceState(
        surf_type=st,
        z_topo=z_t,
        sigma_topo=sig_t,
        t_soil=t_soil,
        w_liq_soil=w_liq,
        w_ice_soil=w_ice,
        w_root=torch.where(is_veg, w_root0, torch.zeros(shape, device=dev, dtype=f_dtype)),
        w_canopy=torch.zeros(shape, device=dev, dtype=f_dtype),
        t_canopy=t_land0.clone(),
        swe_land=swe0.clone(),
        swe_max_season=torch.maximum(swe0, torch.full_like(swe0, 10.0)),
        snow_age=torch.zeros(shape, device=dev, dtype=f_dtype),
        t_ocean_ml=torch.full(shape, max(t_init, C.T_FREEZE_OCEAN + 0.5), device=dev, dtype=f_dtype),
        h_ocean_ml=torch.full(shape, h_ml_ocean, device=dev, dtype=f_dtype),
        u_star_ocean=torch.full(shape, 0.15, device=dev, dtype=f_dtype),
        m_seaice=torch.zeros(shape, device=dev, dtype=f_dtype),
        t_seaice=torch.full(shape, C.T_FREEZE_OCEAN, device=dev, dtype=f_dtype),
        swe_seaice=torch.zeros(shape, device=dev, dtype=f_dtype),
        bio=bio,
        t_ocean_ml_comp=torch.zeros(shape, device=dev, dtype=f_dtype),
        t_leaf_sun=t_land0.clone(),
        t_leaf_sh=t_land0.clone(),
        t_gnd_skin=t_land0.clone(),
        t_seaice_layers=torch.full((3,) + shape, C.T_FREEZE_OCEAN, device=dev, dtype=f_dtype),
        s_ocean_ml=torch.full(shape, 34.7, device=dev, dtype=f_dtype),
        f_pond=torch.zeros(shape, device=dev, dtype=f_dtype),
        w_snow_canopy=torch.zeros(shape, device=dev, dtype=f_dtype),
        t_soil_deep=t_land0.clone(),
        w_aquifer_mm=_default_aquifer_mm(st, w_liq, w_ice, t_soil),
        f_org_soil=torch.zeros((N_SOIL_LAYERS,) + shape, device=dev, dtype=f_dtype),
    )


def _solve_3x3_batched(
    a00: torch.Tensor,
    a01: torch.Tensor,
    a02: torch.Tensor,
    a10: torch.Tensor,
    a11: torch.Tensor,
    a12: torch.Tensor,
    a20: torch.Tensor,
    a21: torch.Tensor,
    a22: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form batched 3x3 linear solve via cofactors for the 3-source land energy-balance Jacobian."""
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / torch.where(det.abs() < 1.0e-12, torch.full_like(det, 1.0e-12), det)

    c10 = a02 * a21 - a01 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a01 * a20 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10

    x0 = (c00 * b0 + c10 * b1 + c20 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c21 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return x0, x1, x2


# ---------------------------------------------------------------------------
# 3. Albedo & Snow-Cover Helper Functions
# ---------------------------------------------------------------------------
def compute_snow_fraction_swenson(
    swe: torch.Tensor,
    swe_max: torch.Tensor,
    sigma_topo: torch.Tensor,
    is_icesheet: torch.Tensor,
) -> torch.Tensor:
    """Fractional snow-covered area `A_sn` in `[0, 1]` with melt hysteresis & topography.

    References
    ----------
    - Swenson & Lawrence (2012, J. Geophys. Res., 117, D21107, Eqs. 4-6):
      Accumulation `tanh` curve and ablation power-law depletion `1 - (acos(...) / pi)^N_melt`
      with `N_melt = 200 / max(10, sigma_topo)`.
    - MATSIRO6 (2021, Sec. 8.1): `A_sn = 1` over permanent grounded ice sheets.
    """
    sn = torch.clamp(swe, min=0.0)
    sn_max = torch.maximum(swe_max, sn + 1.0e-4)
    n_melt = 200.0 / torch.clamp(sigma_topo, min=10.0, max=1000.0)

    # Accumulation limit when sn ~ sn_max; smooth depletion curve during melt (sn < sn_max)
    ratio = torch.clamp(sn / torch.clamp(sn_max, min=1.0), 0.0, 1.0)
    # Swenson & Lawrence (2012, Eq. 6): f_sno = 1 - (acos(2 * ratio - 1) / pi)^N_melt,
    # blended with accumulation cap tanh(sn / (2.5 * 20)) so very thin 1 mm dustings don't hit 100%
    f_acc = torch.tanh(sn / 25.0)
    theta_acos = torch.acos(torch.clamp(2.0 * ratio - 1.0, -1.0 + 1.0e-6, 1.0 - 1.0e-6)) / math.pi
    f_abl = 1.0 - torch.pow(torch.clamp(theta_acos, 0.0, 1.0), n_melt)
    a_sn = torch.minimum(f_acc, f_abl)
    a_sn = torch.where(sn <= 1.0e-3, torch.zeros_like(a_sn), a_sn)
    return torch.where(is_icesheet, torch.ones_like(a_sn), torch.clamp(a_sn, 0.0, 1.0))


def compute_snow_albedo_yang(
    snow_age: torch.Tensor,
    mu0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-band (VIS/NIR) direct and diffuse snow albedos with aging & zenith angle.

    References
    ----------
    - Yang et al. (1997, J. Climate, 10, 353-373) & MATSIRO6 (2021, Eq. 3.1 & Eqs. 8.58-8.60):
        f_alb = A_g / (1 + A_g)
        alpha_hat_b = alpha_b,new + f_alb * (alpha_b,old - alpha_b,new)
        alpha_b(mu) = alpha_hat_b + (1 - alpha_hat_b) * 0.4 * (1 - mu)^5,
      with `mu = mu_0` for direct beam and `mu = cos(50 deg) = 0.64279` for diffuse sky.
    """
    f_alb = torch.clamp(snow_age / (1.0 + torch.clamp(snow_age, min=0.0)), 0.0, 0.999)
    vis0 = ALB_SNOW_VIS_NEW + f_alb * (ALB_SNOW_VIS_OLD - ALB_SNOW_VIS_NEW)
    nir0 = ALB_SNOW_NIR_NEW + f_alb * (ALB_SNOW_NIR_OLD - ALB_SNOW_NIR_NEW)

    zen_dir = 0.4 * torch.pow(1.0 - torch.clamp(mu0, 0.0, 1.0), 5.0)
    zen_dif = 0.4 * ((1.0 - math.cos(math.radians(50.0))) ** 5)

    vis_dir = torch.clamp(vis0 + (1.0 - vis0) * zen_dir, 0.05, 0.98)
    vis_dif = torch.clamp(vis0 + (1.0 - vis0) * zen_dif, 0.05, 0.98)
    nir_dir = torch.clamp(nir0 + (1.0 - nir0) * zen_dir, 0.05, 0.95)
    nir_dif = torch.clamp(nir0 + (1.0 - nir0) * zen_dif, 0.05, 0.95)
    return vis_dir, vis_dif, nir_dir, nir_dif


def compute_ocean_albedo_briegleb(mu0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Solar-zenith-dependent open-ocean direct and diffuse shortwave albedos.

    References
    ----------
    - Briegleb, Minnis, Ramanathan, & Harrison (1986, J. Climate Appl. Meteorol., 25,
      214-226, Eq. 11):
        alpha_dir(mu_0) = 0.026 / (mu_0^1.7 + 0.065) + 0.15 * (mu_0 - 0.1) * (mu_0 - 0.5) * (mu_0 - 1.0)
    - MIROC6 (2021, Sec. 3.8.1.1 Eq. 3.476): diffuse sea-surface albedo `alpha_dif = 0.06`.
    """
    mu = torch.clamp(mu0, 0.01, 1.0)
    alb_dir = 0.026 / (torch.pow(mu, 1.7) + 0.065) + 0.15 * (mu - 0.1) * (mu - 0.5) * (mu - 1.0)
    alb_dir = torch.clamp(alb_dir, 0.02, 0.40)
    alb_dif = torch.full_like(alb_dir, 0.06)
    return alb_dir, alb_dif


def compute_bare_soil_albedo_moisture(
    w_liq_top: torch.Tensor,
    sand_top: torch.Tensor | None = None,
    clay_top: torch.Tensor | None = None,
    f_org_top: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Moisture-dependent bare-soil VIS & NIR albedo (Oleson et al., 2013; Post et al., 2000).

    Without soil texture, dry medium-loam soil reaches `(VIS = 0.20, NIR = 0.36)`, darkening with
    topsoil water to `(VIS = 0.10, NIR = 0.20)`. When mineral `(sand_top, clay_top)` are provided,
    dry/wet reflectance bounds and saturation porosity respond physically to quartz sand, clay, and peat.
    """
    if sand_top is not None and clay_top is not None:
        from aoba.soil_texture import bare_soil_mineral_albedo_bounds, pedotransfer_mineral_properties

        por_min, _, _, _, _, _ = pedotransfer_mineral_properties(sand_top, clay_top, kappa_dry_ref=KAPPA_DRY_SOIL)
        if f_org_top is not None:
            fo = torch.clamp(f_org_top, 0.0, 0.85)
            por0 = (1.0 - fo) * por_min + fo * 0.90
        else:
            por0 = por_min
        wetness = torch.clamp(w_liq_top / por0, 0.0, 1.0)
        dry_fac = torch.pow(1.0 - wetness, 1.5)
        vw, vd, nw, nd = bare_soil_mineral_albedo_bounds(sand_top, clay_top, f_org_top)
        return vw + (vd - vw) * dry_fac, nw + (nd - nw) * dry_fac
    wetness = torch.clamp(w_liq_top / SOIL_POROSITY, 0.0, 1.0)
    dry_fac = torch.pow(1.0 - wetness, 1.5)
    alb_vis = 0.10 + 0.10 * dry_fac
    alb_nir = 0.20 + 0.16 * dry_fac
    return alb_vis, alb_nir


def _blend_solar_pv_albedo(
    sfc: SurfaceState,
    alb_vd: torch.Tensor,
    alb_vf: torch.Tensor,
    alb_nd: torch.Tensor,
    alb_nf: torch.Tensor,
    a_sn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blend utility-scale solar PV park effective albedo over snow-free land (Li et al., 2018; Barron-Gafford et al., 2016)."""
    f_pv = getattr(sfc, "f_solar_pv", None)
    if f_pv is None:
        return alb_vd, alb_vf, alb_nd, alb_nf
    f_pv_exp = torch.clamp(f_pv, 0.0, 0.50) * torch.clamp(1.0 - a_sn, 0.0, 1.0) * (sfc.surf_type == SURF_LAND).to(alb_vd.dtype)
    omf = 1.0 - f_pv_exp
    return (
        omf * alb_vd + f_pv_exp * ALB_SOLAR_PV_VIS,
        omf * alb_vf + f_pv_exp * ALB_SOLAR_PV_VIS,
        omf * alb_nd + f_pv_exp * ALB_SOLAR_PV_NIR,
        omf * alb_nf + f_pv_exp * ALB_SOLAR_PV_NIR,
    )


def _blend_urban_canyon_albedo(
    sfc: SurfaceState,
    alb_vd: torch.Tensor,
    alb_vf: torch.Tensor,
    alb_nd: torch.Tensor,
    alb_nf: torch.Tensor,
    a_sn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blend analytical infinite-reflection street-canyon albedo on built urban fraction (Eq. 7.42)."""
    f_urb = getattr(sfc, "f_urban", None)
    if f_urb is None:
        return alb_vd, alb_vf, alb_nd, alb_nf
    from aoba.urban_canopy import compute_canyon_effective_radiative

    gamma_imp = (
        torch.clamp(sfc.urban_gamma_imp, 0.0, 1.0)
        if getattr(sfc, "urban_gamma_imp", None) is not None and sfc.urban_gamma_imp is not None
        else 0.72
    )
    f_built = (
        torch.clamp(f_urb, 0.0, 1.0)
        * gamma_imp
        * torch.clamp(1.0 - a_sn, 0.0, 1.0)
        * (sfc.surf_type == SURF_LAND).to(alb_vd.dtype)
    )
    hw = sfc.urban_h_over_w if sfc.urban_h_over_w is not None else torch.full_like(alb_vd, 1.1)
    lp = sfc.urban_lambda_p if sfc.urban_lambda_p is not None else torch.full_like(alb_vd, 0.42)
    cr = sfc.urban_cool_roof_frac if sfc.urban_cool_roof_frac is not None else 0.0
    pv = sfc.f_solar_pv if sfc.f_solar_pv is not None else 0.0
    a_roof = torch.full_like(alb_vd, 0.16)
    a_wall = torch.full_like(alb_vd, 0.25)
    a_road = torch.full_like(alb_vd, 0.11)
    alb_urb, _, _ = compute_canyon_effective_radiative(
        hw, lp, a_roof, a_wall, a_road, cool_roof_frac=cr, rooftop_pv_frac=pv,
    )
    alb_urb_nir = torch.clamp(alb_urb * 1.15, 0.04, 0.80)
    omf = 1.0 - f_built
    return (
        omf * alb_vd + f_built * alb_urb,
        omf * alb_vf + f_built * alb_urb,
        omf * alb_nd + f_built * alb_urb_nir,
        omf * alb_nf + f_built * alb_urb_nir,
    )


def compute_surface_albedos(
    sfc: SurfaceState,
    mu0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Diagnose 2-band direct/diffuse albedos, exposed canopy `(h_exp, lai_exp)`, `A_sn`, and `f_ice`."""
    if can_use_elem_metal(mu0) and mu0.shape == sfc.surf_type.shape:
        if getattr(sfc, "_surf_type_i32_src", None) is not sfc.surf_type:
            sfc._surf_type_i32 = sfc.surf_type.to(torch.int32)
            sfc._surf_type_i32_src = sfc.surf_type
        out_8 = dispatch_surface_albedos_metal(
            surf_type_i32=sfc._surf_type_i32,
            swe_land=sfc.swe_land,
            swe_max=sfc.swe_max_season,
            sigma_topo=sfc.sigma_topo,
            snow_age=sfc.snow_age,
            w_liq_top=sfc.w_liq_soil[0],
            h_canopy=sfc.bio.h_canopy,
            lai=sfc.bio.lai,
            m_seaice=sfc.m_seaice,
            swe_seaice=sfc.swe_seaice,
            mu0=mu0,
            chi_leaf=sfc.bio.chi_leaf,
            bc_snow=sfc.bc_snow,
            dust_snow=sfc.dust_snow,
            f_crop=sfc.f_crop,
            f_pasture=sfc.f_pasture,
            f_pond=sfc.f_pond,
            w_snow_canopy=sfc.w_snow_canopy,
            t_seaice=sfc.t_seaice,
            f_ice_prog=sfc.f_ice_prog,
            soil_sand_top=sfc.soil_sand[0] if sfc.soil_sand is not None else None,
            soil_clay_top=sfc.soil_clay[0] if sfc.soil_clay is not None else None,
            f_org_top=sfc.f_org_soil[0] if sfc.f_org_soil is not None else None,
            t_soil_top=sfc.t_soil[0],
            consts=(
                float(ALB_SNOW_VIS_NEW),
                float(ALB_SNOW_NIR_NEW),
                float(ALB_SNOW_VIS_OLD),
                float(ALB_SNOW_NIR_OLD),
                float(RHO_SNOWPACK),
                float(SOIL_POROSITY),
                float(MC_SEAICE_CRIT),
                float(ALB_SEAICE_VIS),
                float(ALB_SEAICE_NIR),
                float(LEAF_SCAT_VIS),
                float(LEAF_SCAT_NIR),
                float(CROWN_LAI_MIN),
                float(CHI_LEAF_MIN),
                float(CHI_LEAF_MAX),
                float(SNICAR_BC_ABS_M2KG),
                float(SNICAR_DUST_ABS_M2KG),
                float(ALB_SEAICE_COLD_VIS),
                float(ALB_SEAICE_COLD_NIR),
            ),
        )
        alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif = out_8[0], out_8[1], out_8[2], out_8[3]
        h_exp, lai_exp, a_sn, f_ice = out_8[4], out_8[5], out_8[6], out_8[7]
        alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif = _blend_solar_pv_albedo(
            sfc, alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif, a_sn
        )
        alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif = _blend_urban_canyon_albedo(
            sfc, alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif, a_sn
        )
        return (alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif, h_exp, lai_exp, a_sn, f_ice)

    is_ocean = sfc.surf_type == SURF_OCEAN
    is_ice = sfc.surf_type == SURF_ICESHEET

    # 1. Land & ice-sheet snow cover and snow-burial masking (MATSIRO6 Eqs. 2.1-2.3)
    a_sn = compute_snow_fraction_swenson(sfc.swe_land, sfc.swe_max_season, sfc.sigma_topo, is_ice)
    snow_depth = sfc.swe_land / RHO_SNOWPACK
    h0 = sfc.bio.h_canopy
    h_buried = torch.clamp(h0 - snow_depth, min=0.0)
    lai_buried = sfc.bio.lai * (h_buried / torch.clamp(h0, min=0.05))
    h_exp = (1.0 - a_sn) * h0 + a_sn * h_buried
    lai_exp = (1.0 - a_sn) * sfc.bio.lai + a_sn * lai_buried

    sn_vis_dir, sn_vis_dif, sn_nir_dir, sn_nir_dif = compute_snow_albedo_yang(sfc.snow_age, mu0)
    # Cold dry wind-scoured polar firn (0.85/0.60) vs warm melting ablation glacier ice (0.55/0.35; Cuffey & Paterson, 2010)
    bare_glac = is_ice & (sfc.swe_land <= 1.0e-2)
    w_abl = torch.clamp((sfc.t_soil[0] - (C.T_FREEZE - 3.0)) / 3.0, 0.0, 1.0)
    glac_vis = 0.85 - 0.30 * w_abl
    glac_nir = 0.60 - 0.25 * w_abl
    sn_vis_dir = torch.where(bare_glac, glac_vis, sn_vis_dir)
    sn_vis_dif = torch.where(bare_glac, glac_vis, sn_vis_dif)
    sn_nir_dir = torch.where(bare_glac, glac_nir, sn_nir_dir)
    sn_nir_dif = torch.where(bare_glac, glac_nir, sn_nir_dif)

    # Apply SNICAR light-absorbing impurity darkening directly on snow/sea-ice visible albedos
    # before canopy/ocean-ice two-stream partitioning.
    if sfc.bc_snow is not None or sfc.dust_snow is not None:
        bc_m = torch.clamp(sfc.bc_snow, min=0.0) if sfc.bc_snow is not None else torch.zeros_like(mu0)
        du_m = torch.clamp(sfc.dust_snow, min=0.0) if sfc.dust_snow is not None else torch.zeros_like(mu0)
        d_frac = _compute_snicar_darkening_frac(bc_m, du_m)
        imp_mult = 1.0 - d_frac
        sn_vis_dir = sn_vis_dir * imp_mult
        sn_vis_dif = sn_vis_dif * imp_mult
    else:
        imp_mult = torch.ones_like(mu0)

    soil_vis, soil_nir = compute_bare_soil_albedo_moisture(
        sfc.w_liq_soil[0],
        sand_top=sfc.soil_sand[0] if sfc.soil_sand is not None else None,
        clay_top=sfc.soil_clay[0] if sfc.soil_clay is not None else None,
        f_org_top=sfc.f_org_soil[0] if sfc.f_org_soil is not None else None,
    )

    gnd_vis_dir = (1.0 - a_sn) * soil_vis + a_sn * sn_vis_dir
    gnd_vis_dif = (1.0 - a_sn) * soil_vis + a_sn * sn_vis_dif
    gnd_nir_dir = (1.0 - a_sn) * soil_nir + a_sn * sn_nir_dir
    gnd_nir_dif = (1.0 - a_sn) * soil_nir + a_sn * sn_nir_dif

    chi_leaf = sfc.bio.chi_leaf
    l_vis_dir, _, l_nir_dir, _, _, _ = canopy_two_stream_albedo_dai(lai_exp, mu0, gnd_vis_dir, gnd_nir_dir, chi_leaf=chi_leaf)
    _, l_vis_dif, _, l_nir_dif, _, _ = canopy_two_stream_albedo_dai(lai_exp, mu0, gnd_vis_dif, gnd_nir_dif, chi_leaf=chi_leaf)
    if sfc.f_crop is not None or sfc.f_pasture is not None:
        fc_a = torch.clamp(sfc.f_crop, 0.0, 1.0) if sfc.f_crop is not None else torch.zeros_like(lai_exp)
        fp_a = torch.clamp(sfc.f_pasture, 0.0, 1.0) if sfc.f_pasture is not None else torch.zeros_like(lai_exp)
        fp_a = torch.minimum(fp_a, torch.clamp(1.0 - fc_a, min=0.0))
        fnat_a = torch.clamp(1.0 - fc_a - fp_a, min=0.0)
        fv_m = 1.0 - torch.exp(-torch.clamp(lai_exp, min=0.0))
        c_vd = (1.0 - fv_m) * gnd_vis_dir + fv_m * 0.14
        c_vf = (1.0 - fv_m) * gnd_vis_dif + fv_m * 0.14
        c_nd = (1.0 - fv_m) * gnd_nir_dir + fv_m * 0.42
        c_nf = (1.0 - fv_m) * gnd_nir_dif + fv_m * 0.42
        p_vd = (1.0 - fv_m) * gnd_vis_dir + fv_m * 0.12
        p_vf = (1.0 - fv_m) * gnd_vis_dif + fv_m * 0.12
        p_nd = (1.0 - fv_m) * gnd_nir_dir + fv_m * 0.38
        p_nf = (1.0 - fv_m) * gnd_nir_dif + fv_m * 0.38
        has_crop_veg = (~is_ice) & (lai_exp >= 1.0e-3)
        l_vis_dir = torch.where(has_crop_veg, fnat_a * l_vis_dir + fc_a * c_vd + fp_a * p_vd, l_vis_dir)
        l_vis_dif = torch.where(has_crop_veg, fnat_a * l_vis_dif + fc_a * c_vf + fp_a * p_vf, l_vis_dif)
        l_nir_dir = torch.where(has_crop_veg, fnat_a * l_nir_dir + fc_a * c_nd + fp_a * p_nd, l_nir_dir)
        l_nir_dif = torch.where(has_crop_veg, fnat_a * l_nir_dif + fc_a * c_nf + fp_a * p_nf, l_nir_dif)
    if sfc.w_snow_canopy is not None:
        w_sn_cap_a = torch.clamp(4.0 * torch.clamp(lai_exp, min=1.0e-3), min=0.1)
        f_sn_can = torch.where(
            (~is_ice) & (lai_exp >= 1.0e-3),
            torch.clamp(sfc.w_snow_canopy / w_sn_cap_a, 0.0, 1.0),
            torch.zeros_like(lai_exp),
        )
        l_vis_dir = (1.0 - f_sn_can) * l_vis_dir + f_sn_can * sn_vis_dir
        l_vis_dif = (1.0 - f_sn_can) * l_vis_dif + f_sn_can * sn_vis_dif
        l_nir_dir = (1.0 - f_sn_can) * l_nir_dir + f_sn_can * sn_nir_dir
        l_nir_dif = (1.0 - f_sn_can) * l_nir_dif + f_sn_can * sn_nir_dif

    # 2. Ocean + prognostic ITD (or Hibler linear demarcation M_i / M_crit fallback) fractional sea-ice area
    f_ice_lin = torch.clamp(torch.clamp(sfc.m_seaice, min=0.0) / MC_SEAICE_CRIT, 0.0, 1.0)
    if getattr(sfc, "f_ice_prog", None) is not None and sfc.f_ice_prog is not None:
        f_ice_raw = torch.where(sfc.m_seaice > 1.0e-6, torch.clamp(sfc.f_ice_prog, 0.0, 1.0), f_ice_lin)
    else:
        f_ice_raw = f_ice_lin
    f_ice = torch.where(is_ocean, f_ice_raw, torch.zeros_like(mu0))
    ocn_dir, ocn_dif = compute_ocean_albedo_briegleb(mu0)
    swe_on_ice = torch.clamp(sfc.swe_seaice, min=0.0) / torch.clamp(f_ice, min=1.0e-3)
    f_sn_ice = torch.tanh(swe_on_ice / 15.0)
    w_wet_sn = torch.clamp((sfc.t_seaice - (C.T_FREEZE - 1.5)) / 1.5, 0.0, 1.0)
    alb_sn_v_ice = ALB_SNOW_VIS_NEW - 0.12 * w_wet_sn
    alb_sn_n_ice = ALB_SNOW_NIR_NEW - 0.15 * w_wet_sn
    # Cold frozen bare sea ice (Ebert & Curry, 1993) with refrozen melt-pond lid below freezing
    w_melt_si = torch.clamp((sfc.t_seaice - (C.T_FREEZE - 2.0)) / 2.0, 0.0, 1.0)
    fp_ice_raw = torch.clamp(sfc.f_pond, 0.0, 0.12) if sfc.f_pond is not None else torch.zeros_like(f_sn_ice)
    fp_ice = fp_ice_raw * w_melt_si
    alb_si_v_eff = ALB_SEAICE_COLD_VIS + w_melt_si * (ALB_SEAICE_VIS - ALB_SEAICE_COLD_VIS)
    alb_si_n_eff = ALB_SEAICE_COLD_NIR + w_melt_si * (ALB_SEAICE_NIR - ALB_SEAICE_COLD_NIR)
    bare_vis = (1.0 - fp_ice) * alb_si_v_eff + fp_ice * ALB_POND_VIS
    bare_nir = (1.0 - fp_ice) * alb_si_n_eff + fp_ice * ALB_POND_NIR
    ice_vis = ((1.0 - f_sn_ice) * bare_vis + f_sn_ice * alb_sn_v_ice) * imp_mult
    ice_nir = (1.0 - f_sn_ice) * bare_nir + f_sn_ice * alb_sn_n_ice

    o_vis_dir = (1.0 - f_ice) * ocn_dir + f_ice * ice_vis
    o_vis_dif = (1.0 - f_ice) * ocn_dif + f_ice * ice_vis
    o_nir_dir = (1.0 - f_ice) * ocn_dir + f_ice * ice_nir
    o_nir_dif = (1.0 - f_ice) * ocn_dif + f_ice * ice_nir

    alb_vis_dir = torch.where(is_ocean, o_vis_dir, l_vis_dir)
    alb_vis_dif = torch.where(is_ocean, o_vis_dif, l_vis_dif)
    alb_nir_dir = torch.where(is_ocean, o_nir_dir, l_nir_dir)
    alb_nir_dif = torch.where(is_ocean, o_nir_dif, l_nir_dif)
    alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif = _blend_solar_pv_albedo(
        sfc, alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif, a_sn
    )
    alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif = _blend_urban_canyon_albedo(
        sfc, alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif, a_sn
    )

    return alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif, h_exp, lai_exp, a_sn, f_ice


# ---------------------------------------------------------------------------
# 4. Five-Layer Implicit Soil Heat Conduction & Freeze-Thaw Phase Change
# ---------------------------------------------------------------------------
_SOIL_GEOM_CACHE: dict[tuple[str, int, torch.dtype, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_soil_geom_tensors(
    dev: torch.device,
    dtype: torch.dtype,
    col_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached 5-layer soil `(dz, z_top, dz_int)` geometry tensors on `(dev, dtype)`."""
    key = (dev.type, resolve_device_index(dev), dtype, col_shape)
    cached = _SOIL_GEOM_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_SOIL_GEOM_CACHE) >= 32:
        _SOIL_GEOM_CACHE.pop(next(iter(_SOIL_GEOM_CACHE)))
    view_shape = (N_SOIL_LAYERS,) + (1,) * len(col_shape)
    dz = torch.tensor(SOIL_LAYER_DEPTHS, device=dev, dtype=dtype).view(view_shape)
    z_bot_vals = []
    z_mid_vals = []
    acc = 0.0
    for d in SOIL_LAYER_DEPTHS:
        z_mid_vals.append(acc + 0.5 * d)
        acc += d
        z_bot_vals.append(acc)
    z_top = torch.tensor([0.0] + z_bot_vals[:-1], device=dev, dtype=dtype).view(view_shape)
    dz_int = torch.tensor(
        [z_mid_vals[k + 1] - z_mid_vals[k] for k in range(N_SOIL_LAYERS - 1)],
        device=dev,
        dtype=dtype,
    ).view((N_SOIL_LAYERS - 1,) + (1,) * len(col_shape))
    cached = (dz, z_top, dz_int)
    _SOIL_GEOM_CACHE[key] = cached
    return cached


def _thomas_5layer_pure(
    dl: torch.Tensor,
    diag: torch.Tensor,
    du: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Pure-tensor 5-layer Thomas solver (compiles with zero graph breaks on CUDA Inductor)."""
    c = []
    d = []
    inv0 = 1.0 / diag[0]
    c.append(du[0] * inv0)
    d.append(rhs[0] * inv0)
    for k in range(1, 5):
        inv_k = 1.0 / (diag[k] - dl[k] * c[k - 1])
        c.append(du[k] * inv_k if k < 4 else torch.zeros_like(inv_k))
        d.append((rhs[k] - dl[k] * d[k - 1]) * inv_k)
    x = [d[4]] * 5
    for k in range(3, -1, -1):
        x[k] = d[k] - c[k] * x[k + 1]
    return torch.stack(x, dim=0)


def _soil_thermo_core(
    t_soil: torch.Tensor,
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    g_ground_down: torch.Tensor,
    dz: torch.Tensor,
    dt: float,
    use_pure_thomas: bool,
    t_soil_deep: torch.Tensor | None = None,
    f_org_soil: torch.Tensor | None = None,
    return_deep: bool = False,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
    f_built_urb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    mw = RHO_WATER * torch.clamp(w_liq, min=0.0)
    mi = RHO_ICE_SOLID * torch.clamp(w_ice, min=0.0)
    m_tot = mw + mi

    if soil_sand is not None and soil_clay is not None:
        from aoba.soil_texture import pedotransfer_mineral_properties

        _, _, _, _, cs_min, kap_min = pedotransfer_mineral_properties(
            soil_sand, soil_clay, kappa_dry_ref=KAPPA_DRY_SOIL,
        )
    else:
        cs_min = CS_DRY_SOIL
        kap_min = KAPPA_DRY_SOIL

    if f_org_soil is not None:
        fo = torch.clamp(f_org_soil, 0.0, 0.85)
        cs_dry_k = (1.0 - fo) * cs_min + fo * 0.58e6
        kap_dry_k = (1.0 - fo) * kap_min + fo * 0.05
    else:
        cs_dry_k = cs_min
        kap_dry_k = kap_min

    if f_built_urb is not None:
        from aoba.urban_canopy import blend_urban_soil_thermal_props

        cs_dry_k, kap_dry_k = blend_urban_soil_thermal_props(
            cs_dry_k, kap_dry_k, f_built_urb.unsqueeze(0),
        )

    t0 = C.T_FREEZE
    c_vol = cs_dry_k + CP_LIQ_WATER * mw + CP_ICE_SOLID * mi
    u_int0 = c_vol * (t_soil - t0) - C.L_F0 * mi
    u_top = u_int0[0] + (dt / dz[0]) * g_ground_down
    u_int = torch.cat([u_top.unsqueeze(0), u_int0[1:]], dim=0)

    mi_raw = -u_int / C.L_F0
    mi_new = torch.minimum(torch.clamp(mi_raw, min=0.0), m_tot)
    mw_new = torch.clamp(m_tot - mi_new, min=0.0)

    w_liq_new = mw_new / RHO_WATER
    w_ice_new = mi_new / RHO_ICE_SOLID
    c_vol_new = cs_dry_k + CP_LIQ_WATER * mw_new + CP_ICE_SOLID * mi_new
    dt_mid = (u_int + C.L_F0 * mi_new) / c_vol_new

    w_tot_vol = w_liq_new + w_ice_new
    kappa = kap_dry_k * (1.0 + 5.5 * torch.tanh(w_tot_vol / 0.25)) + 0.8 * w_ice_new

    dz_int = 0.5 * (dz[1:] + dz[:-1])
    k_int = 0.5 * (kappa[1:] + kappa[:-1])
    cond_int = dt * k_int / dz_int

    cap_layer = c_vol_new * dz
    z0 = torch.zeros_like(dt_mid[0:1])
    dl = torch.cat([z0, -cond_int / cap_layer[1:]], dim=0)
    du = torch.cat([-cond_int / cap_layer[:-1], z0], dim=0)
    diag = 1.0 - dl - du
    flux_up = torch.cat([z0, -dl[1:] * (dt_mid[:-1] - dt_mid[1:])], dim=0)
    flux_dn = torch.cat([-du[:-1] * (dt_mid[1:] - dt_mid[:-1]), z0], dim=0)
    rhs_inc = flux_up + flux_dn
    c_deep = CS_DEEP_BEDROCK * DZ_DEEP_BEDROCK
    cond_bot_eff: torch.Tensor | None = None
    if t_soil_deep is not None:
        k_bot_d = 0.5 * (kappa[-1] + KAPPA_DEEP_BEDROCK)
        cond_bot = dt * k_bot_d / (0.5 * (dz[-1].squeeze(0) + DZ_DEEP_BEDROCK))
        cond_bot_eff = (cond_bot * c_deep) / torch.clamp(c_deep + cond_bot, min=1.0)
        du4_neg = cond_bot_eff / cap_layer[-1]
        diag = torch.cat([diag[:-1], (diag[-1] + du4_neg).unsqueeze(0)], dim=0)
        rhs_bot = rhs_inc[-1] + du4_neg * ((t_soil_deep - t0) - dt_mid[-1])
        rhs_inc = torch.cat([rhs_inc[:-1], rhs_bot.unsqueeze(0)], dim=0)
    if use_pure_thomas and dt_mid.shape[0] == 5:
        t_final = t0 + dt_mid + _thomas_5layer_pure(dl, diag, du, rhs_inc)
    else:
        t_final = t0 + dt_mid + solve_tridiagonal_batched(dl, diag, du, rhs_inc)
    if return_deep:
        if t_soil_deep is not None and cond_bot_eff is not None:
            t_deep_new = t_soil_deep + (cond_bot_eff / c_deep) * (t_final[-1] - t_soil_deep)
        else:
            t_deep_new = t_final[-1]
        return t_final, w_liq_new, w_ice_new, t_deep_new
    return t_final, w_liq_new, w_ice_new


def step_multilayer_soil_thermodynamics(
    t_soil: torch.Tensor,
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    g_ground_down: torch.Tensor,
    dt: float,
    t_soil_deep: torch.Tensor | None = None,
    f_org_soil: torch.Tensor | None = None,
    return_deep: bool = False,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
    f_built_urb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Advance 5-layer soil temperature and liquid/ice phase change over `dt` [s].

    Implements the exact internal-energy conserving operator-split scheme of
    Nishizawa et al. (2025, SCALE-RM v5.5.5, Sec. 8.7.1 Eqs. 8.384-8.418) and
    MATSIRO6 (2021, Ch. 10 Eqs. 10.1-10.27):
    1. Apply downward ground heat flux `g_ground_down` [W m^-2] into top layer `k = 0`.
    2. Compute exact enthalpy-conserving 0 degC liquid-ice phase change (zero-curtain effect).
    3. Solve implicit Fourier heat conduction across the 5 layers via `solve_tridiagonal_batched`
       with moisture- and organic-peat-dependent thermal conductivity `kappa(w)` (MATSIRO6 Eq. 10.4;
       Lawrence & Slater, 2008) and deep 5 m bedrock thermal exchange.
    """
    dev = t_soil.device
    dtype = t_soil.dtype
    if f_built_urb is None and can_use_elem_metal(t_soil) and t_soil.shape[0] == 5 and N_SOIL_LAYERS == 5:
        consts = [
            float(SOIL_LAYER_DEPTHS[0]), float(SOIL_LAYER_DEPTHS[1]),
            float(SOIL_LAYER_DEPTHS[2]), float(SOIL_LAYER_DEPTHS[3]),
            float(SOIL_LAYER_DEPTHS[4]),
            float(C.T_FREEZE), float(C.L_F0),
            float(RHO_WATER), float(RHO_ICE_SOLID),
            float(CS_DRY_SOIL), float(CP_LIQ_WATER),
            float(CP_ICE_SOLID), float(KAPPA_DRY_SOIL),
        ]
        return dispatch_soil_thermo_5layer_metal(
            t_soil=t_soil, w_liq=w_liq, w_ice=w_ice,
            g_ground_down=g_ground_down, consts=consts, dt=dt,
            t_soil_deep=t_soil_deep, f_org_soil=f_org_soil, return_deep=return_deep,
            soil_sand=soil_sand, soil_clay=soil_clay,
        )
    col_shape = t_soil.shape[1:]
    dz, _, _ = _get_soil_geom_tensors(dev, dtype, col_shape)
    use_pure = (dev.type == "cuda") and (t_soil.shape[0] == 5)
    fn = maybe_cuda_compile(_soil_thermo_core, device=dev) if use_pure else _soil_thermo_core
    return fn(t_soil, w_liq, w_ice, g_ground_down, dz, dt, use_pure, t_soil_deep, f_org_soil, return_deep, soil_sand, soil_clay, f_built_urb)


# ---------------------------------------------------------------------------
# 4b. Five-Layer Implicit Richards Soil Hydrology & Dynamic Rooting Depth
# ---------------------------------------------------------------------------
def compute_root_zone_weights_and_water(
    w_liq_soil: torch.Tensor,
    s_root_cap: torch.Tensor,
    f_org_soil: torch.Tensor | None = None,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Diagnose vertically integrated root-zone plant-available water `W_avail` and layer uptake weights.

    Maps the Gao et al. (2014) optimal root-zone storage capacity `S_R` [kg m^-2] onto an effective
    dynamic rooting depth `z_root` [m] over AOBA's 5-layer soil grid using Clapp & Hornberger (1978)
    field capacity (`psi_fc = -3.3 m`) and wilting point (`psi_wp = -250 m`), including optional organic
    peat blending (`f_org_soil`; Lawrence & Slater, 2008), and integrates liquid plant-available water
    vertically for the Holtzman et al. (2024, Sec. 2.2.1 Eq. 1) stomatal water-stress optimality (`beta_opt`):
        z_root = clip(S_R / [rho_w * (theta_fc - theta_wp)], 0.15, Z_tot),
        W_avail = sum_k rho_w * dz_k * alpha_root_k * max(theta_liq_k - theta_wp_k, 0).

    Frozen layers naturally reduce `theta_liq_k`, eliminating any ad-hoc unfrozen fraction multiplier.
    Returns `(w_avail [kg m^-2], w_uptake_weights [N_SOIL, ...], alpha_root [N_SOIL, ...])`.
    """
    dev = w_liq_soil.device
    dtype = w_liq_soil.dtype
    z_tot = sum(SOIL_LAYER_DEPTHS)

    theta_fc = SOIL_POROSITY * (abs(PSI_SAT_SOIL) / 3.3) ** (1.0 / B_CLAPP_SOIL)
    theta_wp = SOIL_POROSITY * (abs(PSI_SAT_SOIL) / 250.0) ** (1.0 / B_CLAPP_SOIL)
    dtheta_paw = max(theta_fc - theta_wp, 0.05)

    if can_use_elem_metal(w_liq_soil) and w_liq_soil.shape[0] == 5 and N_SOIL_LAYERS == 5:
        z_top_vals = [0.0]
        acc = 0.0
        for d in SOIL_LAYER_DEPTHS[:-1]:
            acc += d
            z_top_vals.append(acc)
        consts = [
            *[float(d) for d in SOIL_LAYER_DEPTHS],
            *[float(z) for z in z_top_vals],
            float(z_tot), float(theta_wp), float(dtheta_paw), float(RHO_WATER),
            float(SOIL_POROSITY), float(B_CLAPP_SOIL), float(abs(PSI_SAT_SOIL)),
        ]
        return dispatch_root_zone_water_5layer_metal(
            w_liq_soil=w_liq_soil, s_root_cap=s_root_cap, consts=consts,
            f_org_soil=f_org_soil, soil_sand=soil_sand, soil_clay=soil_clay,
        )

    col_shape = w_liq_soil.shape[1:]
    dz, z_top, _ = _get_soil_geom_tensors(dev, dtype, col_shape)
    has_tex = soil_sand is not None and soil_clay is not None
    if has_tex or f_org_soil is not None:
        if has_tex:
            from aoba.soil_texture import pedotransfer_mineral_properties

            assert soil_sand is not None and soil_clay is not None
            por_m, b_m, psi_m, _, _, _ = pedotransfer_mineral_properties(soil_sand, soil_clay, kappa_dry_ref=KAPPA_DRY_SOIL)
            psi_abs_k: float | torch.Tensor = psi_m.abs()
        else:
            por_m = SOIL_POROSITY
            b_m = B_CLAPP_SOIL
            psi_abs_k = abs(PSI_SAT_SOIL)
        if f_org_soil is not None:
            fo = torch.clamp(f_org_soil, 0.0, 0.85)
            por_k = (1.0 - fo) * por_m + fo * 0.90
            b_k = (1.0 - fo) * b_m + fo * 2.7
        else:
            por_k = por_m
            b_k = b_m
        psi_fc_r = (psi_abs_k / 3.3) if isinstance(psi_abs_k, torch.Tensor) else torch.full_like(b_k, psi_abs_k / 3.3)
        psi_wp_r = (psi_abs_k / 250.0) if isinstance(psi_abs_k, torch.Tensor) else torch.full_like(b_k, psi_abs_k / 250.0)
        theta_fc_k = por_k * torch.pow(psi_fc_r, 1.0 / b_k)
        theta_wp_k = por_k * torch.pow(psi_wp_r, 1.0 / b_k)
        dtheta_paw_eff = torch.clamp((dz * (theta_fc_k - theta_wp_k)).sum(dim=0) / z_tot, min=0.05)
    else:
        theta_wp_k = theta_wp
        dtheta_paw_eff = dtheta_paw

    z_root = torch.clamp(
        torch.clamp(s_root_cap, min=20.0) / (RHO_WATER * dtheta_paw_eff),
        min=0.15,
        max=z_tot,
    )
    alpha_root = torch.clamp((z_root.unsqueeze(0) - z_top) / dz, 0.0, 1.0)

    avail_layer = RHO_WATER * dz * alpha_root * torch.clamp(w_liq_soil - theta_wp_k, min=0.0)
    w_avail = avail_layer.sum(dim=0)

    root_depth_w = alpha_root * dz
    root_depth_w = root_depth_w / torch.clamp(root_depth_w.sum(dim=0, keepdim=True), min=1.0e-6)
    w_up = torch.where(
        w_avail.unsqueeze(0) > 1.0e-6,
        avail_layer / torch.clamp(w_avail.unsqueeze(0), min=1.0e-6),
        root_depth_w,
    )
    return w_avail, w_up, alpha_root


def _soil_hydro_core(
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    rain_thru: torch.Tensor,
    melt_tot: torch.Tensor,
    e_soil: torch.Tensor,
    e_trans: torch.Tensor,
    dew_ground: torch.Tensor,
    s_root_cap: torch.Tensor,
    is_ice: torch.Tensor,
    dz: torch.Tensor,
    z_top: torch.Tensor,
    dz_int: torch.Tensor,
    dt: float,
    use_pure_thomas: bool,
    w_aquifer_mm: torch.Tensor | None = None,
    f_org_soil: torch.Tensor | None = None,
    return_aquifer: bool = False,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    w_l = torch.clamp(w_liq, min=0.0)
    w_i = torch.clamp(w_ice, min=0.0)
    has_tex = soil_sand is not None and soil_clay is not None
    if has_tex:
        from aoba.soil_texture import pedotransfer_mineral_properties

        assert soil_sand is not None and soil_clay is not None
        por_m, b_m, psi_sat_k, ksat_m, _, _ = pedotransfer_mineral_properties(soil_sand, soil_clay, kappa_dry_ref=KAPPA_DRY_SOIL)
    else:
        por_m = SOIL_POROSITY
        b_m = B_CLAPP_SOIL
        psi_sat_k = PSI_SAT_SOIL
        ksat_m = K_SAT_SOIL
    if f_org_soil is not None:
        fo = torch.clamp(f_org_soil, 0.0, 0.85)
        por_k = (1.0 - fo) * por_m + fo * 0.90
        b_k = (1.0 - fo) * b_m + fo * 2.7
        if isinstance(ksat_m, torch.Tensor):
            ksat_k = ksat_m * torch.exp(fo * torch.log(1.0e-4 / torch.clamp(ksat_m, min=1.0e-9)))
        else:
            ksat_k = ksat_m * torch.exp(fo * math.log(1.0e-4 / max(ksat_m, 1.0e-9)))
    else:
        por_k = por_m
        b_k = b_m
        ksat_k = ksat_m
    theta_max = torch.clamp(por_k - w_i, min=0.0)

    ice_frac = torch.clamp(w_i / por_k, 0.0, 1.0)
    f_ice = torch.pow(10.0, -ICE_IMPEDANCE_OMEGA * ice_frac)

    s_min = 0.02
    s_eff = torch.clamp(w_l / por_k, s_min, 1.0)
    th_safe = torch.clamp(w_l, min=s_min * por_k)
    psi = torch.clamp(psi_sat_k * torch.pow(s_eff, -b_k), min=-1.0e5)
    dpsi_dth = torch.clamp(-b_k * psi / th_safe, max=1.0e6)

    exp_k_mid = 2.0 * (0.5 * (b_k[:-1] + b_k[1:])) + 3.0 if isinstance(b_k, torch.Tensor) else (2.0 * B_CLAPP_SOIL + 3.0)
    exp_k_bot = 2.0 * b_k[-1] + 3.0 if isinstance(b_k, torch.Tensor) else (2.0 * B_CLAPP_SOIL + 3.0)
    ksat_mid = 0.5 * (ksat_k[:-1] + ksat_k[1:]) if isinstance(ksat_k, torch.Tensor) else K_SAT_SOIL
    ksat_bot = ksat_k[-1] if isinstance(ksat_k, torch.Tensor) else K_SAT_SOIL
    ksat_top = ksat_k[0] if isinstance(ksat_k, torch.Tensor) else K_SAT_SOIL

    # Inline root-zone depth & weights (compute before TOPMODEL infiltration so z_root drives macropores)
    z_tot = sum(SOIL_LAYER_DEPTHS)
    if has_tex or f_org_soil is not None:
        psi_abs_k: float | torch.Tensor = psi_sat_k.abs() if isinstance(psi_sat_k, torch.Tensor) else abs(psi_sat_k)
        psi_fc_r = (psi_abs_k / 3.3) if isinstance(psi_abs_k, torch.Tensor) else torch.full_like(b_k, psi_abs_k / 3.3)
        psi_wp_r = (psi_abs_k / 250.0) if isinstance(psi_abs_k, torch.Tensor) else torch.full_like(b_k, psi_abs_k / 250.0)
        s_fc_k = torch.pow(psi_fc_r, 1.0 / b_k)
        theta_fc_k = por_k * s_fc_k
        theta_wp_k = por_k * torch.pow(psi_wp_r, 1.0 / b_k)
        dtheta_paw_eff = torch.clamp((dz * (theta_fc_k - theta_wp_k)).sum(dim=0) / z_tot, min=0.05)
    else:
        s_fc_k = (abs(PSI_SAT_SOIL) / 3.3) ** (1.0 / B_CLAPP_SOIL)
        theta_fc = SOIL_POROSITY * s_fc_k
        theta_wp_k = SOIL_POROSITY * (abs(PSI_SAT_SOIL) / 250.0) ** (1.0 / B_CLAPP_SOIL)
        dtheta_paw_eff = max(theta_fc - theta_wp_k, 0.05)
    z_root = torch.clamp(torch.clamp(s_root_cap, min=20.0) / (RHO_WATER * dtheta_paw_eff), min=0.15, max=z_tot)
    alpha_root = torch.clamp((z_root.unsqueeze(0) - z_top) / dz, 0.0, 1.0)

    # Coarse-grid wetting-front upstream weighting + root-channel macropore percolation (Beven & Germann, 1982;
    # Fan et al., 2017; AOBA Formulation Eq. 7.37) so wet-season recharge penetrates past thin top layers.
    s_up = s_eff[:-1]
    s_dn = s_eff[1:]
    s_int = torch.where(s_up > s_dn, 0.75 * s_up + 0.25 * s_dn, 0.50 * (s_up + s_dn))
    if isinstance(s_fc_k, torch.Tensor):
        s_fc_up = s_fc_k[:-1]
        fc_exc = torch.clamp((s_up - s_fc_up) / torch.clamp(1.0 - s_fc_up, min=0.05), 0.0, 1.0)
    else:
        fc_exc = torch.clamp((s_up - s_fc_k) / max(1.0 - s_fc_k, 0.05), 0.0, 1.0)
    f_macro_int = 1.0 + 3.5 * alpha_root[1:] * fc_exc
    f_ice_int = torch.minimum(f_ice[:-1], f_ice[1:])
    k_int = f_ice_int * ksat_mid * f_macro_int * torch.pow(s_int, exp_k_mid)
    q_int = k_int * (1.0 + (psi[:-1] - psi[1:]) / dz_int)

    k_bot = f_ice[-1] * ksat_bot * torch.pow(s_eff[-1], exp_k_bot)
    dk_bot_dth = exp_k_bot * k_bot / th_safe[-1]

    # AOBA Formulation Eq. (7.36): column-wetness (0.60 m top 3 layers + water-table) TOPMODEL f_sat
    # and root-channel macropore conductivity enhancement (Beven & Germann, 1982; Fan et al., 2017).
    q_liq_in = torch.clamp(rain_thru + melt_tot + dew_ground, min=0.0)
    num_top3 = (dz[:3] * (w_l[:3] + w_i[:3])).sum(dim=0)
    den_top3 = (dz[:3] * (por_k[:3] if isinstance(por_k, torch.Tensor) else por_k)).sum(dim=0)
    s_top3 = torch.clamp(num_top3 / torch.clamp(den_top3, min=1.0e-4), 0.0, 1.0)
    if w_aquifer_mm is not None:
        f_aq = torch.clamp(w_aquifer_mm / max(float(W_AQUIFER_MAX_MM), 1.0), 0.0, 1.0)
        f_sat_wet = 0.70 * torch.pow(s_top3, 4.0) + 0.30 * (f_aq * f_aq)
    else:
        f_sat_wet = torch.pow(s_top3, 4.0)
    f_imp = 1.0 - f_ice[0]
    f_sat = f_imp + (1.0 - f_imp) * f_sat_wet
    fo_top = torch.clamp(f_org_soil[0], 0.0, 0.85) if f_org_soil is not None else 0.0
    f_macro = (1.0 + 3.5 * torch.clamp((z_root - 0.18) / 1.8, 0.0, 1.0)) * (1.0 + 0.6 * fo_top)
    psi_sat_0 = psi_sat_k[0] if isinstance(psi_sat_k, torch.Tensor) else PSI_SAT_SOIL
    q_infil_cap = RHO_WATER * f_ice[0] * (ksat_top * f_macro) * torch.clamp(
        1.0 + (psi_sat_0 - psi[0]) / (0.5 * SOIL_LAYER_DEPTHS[0]), min=1.0, max=1.0e4
    )
    q_infil = torch.minimum((1.0 - f_sat) * q_liq_in, q_infil_cap)
    q_infil = torch.where(is_ice, torch.zeros_like(q_infil), q_infil)
    sfc_runoff_0 = torch.where(is_ice, q_liq_in, q_liq_in - q_infil)
    # Cap bare-soil evaporation at available layer-0 liquid + infiltrated water and deduct
    # it from layer-0 root uptake availability so transpiration cannot double-draw layer 0.
    e_soil_raw = torch.where(is_ice, torch.zeros_like(e_soil), torch.clamp(e_soil, min=0.0)) / RHO_WATER
    w0_avail = torch.clamp(w_l[0] * dz[0] + q_infil * (dt / RHO_WATER), min=0.0)
    e_soil_ms = torch.minimum(e_soil_raw, w0_avail / max(dt, 1.0))

    avail_layer = RHO_WATER * dz * alpha_root * torch.clamp(w_l - theta_wp_k, min=0.0)
    avail0 = torch.clamp(avail_layer[0] - e_soil_ms * (RHO_WATER * dt), min=0.0)
    avail_layer = torch.cat([avail0.unsqueeze(0), avail_layer[1:]], dim=0)
    w_avail = avail_layer.sum(dim=0)
    root_depth_w = alpha_root * dz
    root_depth_w = root_depth_w / torch.clamp(root_depth_w.sum(dim=0, keepdim=True), min=1.0e-6)
    use_av = w_avail > 1.0e-6
    w_up = torch.where(
        use_av.unsqueeze(0),
        avail_layer / torch.clamp(w_avail.unsqueeze(0), min=1.0e-6),
        root_depth_w,
    )

    e_trans_cap = torch.minimum(torch.clamp(e_trans, min=0.0), w_avail / max(dt, 1.0))
    s_trans = (e_trans_cap / RHO_WATER).unsqueeze(0) * w_up
    s_trans = torch.where((is_ice | (~use_av)).unsqueeze(0), torch.zeros_like(s_trans), s_trans)

    a_int = (k_int / dz_int) * dpsi_dth[:-1]
    c_int = (k_int / dz_int) * dpsi_dth[1:]
    z0 = torch.zeros_like(w_l[0:1])
    dl = torch.cat([z0, -a_int], dim=0)
    du = torch.cat([-c_int, z0], dim=0)
    diag = (dz / dt).expand_as(w_l) + torch.cat([a_int, z0], dim=0) + torch.cat([z0, c_int], dim=0)
    diag = torch.cat([diag[:-1], (diag[-1] + dk_bot_dth).unsqueeze(0)], dim=0)

    rhs0 = (q_infil / RHO_WATER - e_soil_ms) - q_int[0] - s_trans[0]
    rhs_mid = q_int[:-1] - q_int[1:] - s_trans[1:-1]
    rhs_bot = q_int[-1] - k_bot - s_trans[-1]
    rhs = torch.cat([rhs0.unsqueeze(0), rhs_mid, rhs_bot.unsqueeze(0)], dim=0)

    if use_pure_thomas and w_l.shape[0] == 5:
        dtheta = _thomas_5layer_pure(dl, diag, du, rhs)
    else:
        dtheta = solve_tridiagonal_batched(dl, diag, du, rhs)
    theta_new_raw = w_l + dtheta

    q_drain_raw = k_bot + dk_bot_dth * dtheta[-1]
    q_drain_neg = torch.clamp(-q_drain_raw, min=0.0)
    q_drain = torch.clamp(q_drain_raw, min=0.0)
    th_layers = [theta_new_raw[k] for k in range(N_SOIL_LAYERS)]
    th_layers[-1] = th_layers[-1] - (dt / SOIL_LAYER_DEPTHS[-1]) * q_drain_neg

    excess_mass = torch.zeros_like(w_l[0])
    for k in range(N_SOIL_LAYERS - 1, -1, -1):
        th_k = th_layers[k] + excess_mass / (RHO_WATER * SOIL_LAYER_DEPTHS[k])
        over = torch.clamp(th_k - theta_max[k], min=0.0)
        th_layers[k] = th_k - over
        excess_mass = over * (RHO_WATER * SOIL_LAYER_DEPTHS[k])
    sfc_runoff = sfc_runoff_0 + excess_mass / dt

    deficit_mass = torch.zeros_like(w_l[0])
    for k in range(N_SOIL_LAYERS):
        th_k = th_layers[k] - deficit_mass / (RHO_WATER * SOIL_LAYER_DEPTHS[k])
        under = torch.clamp(-th_k, min=0.0)
        th_layers[k] = th_k + under
        deficit_mass = under * (RHO_WATER * SOIL_LAYER_DEPTHS[k])

    q_drain_mass = RHO_WATER * q_drain * dt
    reduce_drain = torch.minimum(deficit_mass, q_drain_mass)
    q_drain_mass = q_drain_mass - reduce_drain
    rem_def = torch.clamp(deficit_mass - reduce_drain, min=0.0)
    for k in range(N_SOIL_LAYERS - 1, -1, -1):
        layer_cap = torch.clamp(th_layers[k], min=0.0) * (RHO_WATER * SOIL_LAYER_DEPTHS[k])
        borrow_k = torch.minimum(rem_def, layer_cap)
        th_layers[k] = th_layers[k] - borrow_k / (RHO_WATER * SOIL_LAYER_DEPTHS[k])
        rem_def = rem_def - borrow_k
    sfc_runoff = torch.clamp(sfc_runoff - rem_def / dt, min=0.0)
    if w_aquifer_mm is not None:
        aq0 = torch.clamp(w_aquifer_mm, 0.0, W_AQUIFER_MAX_MM)
        aq_mid = aq0 + torch.where(is_ice, torch.zeros_like(q_drain_mass), q_drain_mass)
        aq_over = torch.clamp(aq_mid - W_AQUIFER_MAX_MM, min=0.0)
        aq_cap = aq_mid - aq_over
        bf_frac = -torch.expm1(-torch.clamp(f_ice[-1] * (float(dt) / TAU_BASEFLOW_S), 0.0, 20.0))
        bf_mass = aq_cap * bf_frac
        aq_after_bf = torch.clamp(aq_cap - bf_mass, min=0.0)
        th_tgt_bot = (
            torch.minimum(theta_fc_k[-1], theta_max[-1])
            if (has_tex or f_org_soil is not None)
            else torch.clamp(theta_max[-1], max=theta_fc)
        )
        m_def_bot = torch.clamp(th_tgt_bot - th_layers[-1], min=0.0) * (RHO_WATER * SOIL_LAYER_DEPTHS[-1])
        x_cap = (
            f_ice[-1]
            * (0.15 + 0.85 * alpha_root[-1])
            * torch.clamp(aq_after_bf / 400.0, 0.0, 1.0)
            * (float(dt) / (4.5 * 86400.0))
        )
        f_cap = -torch.expm1(-torch.clamp(x_cap, 0.0, 20.0))
        m_cap = torch.where(is_ice, torch.zeros_like(aq_after_bf), torch.minimum(m_def_bot * f_cap, aq_after_bf))
        th_layers[-1] = th_layers[-1] + m_cap / (RHO_WATER * SOIL_LAYER_DEPTHS[-1])
        aq_next = torch.where(is_ice, torch.zeros_like(aq_after_bf), torch.clamp(aq_after_bf - m_cap, min=0.0))
        sub_runoff = torch.where(is_ice, torch.zeros_like(q_drain_mass), (bf_mass + aq_over) / dt)
    else:
        aq_next = None
        sub_runoff = torch.where(is_ice, torch.zeros_like(q_drain_mass), q_drain_mass / dt)
    theta_new = torch.stack(th_layers, dim=0)
    w_liq_next = torch.where(is_ice.unsqueeze(0), w_liq, theta_new)
    if return_aquifer:
        aq_out = aq_next if aq_next is not None else torch.zeros_like(sub_runoff)
        return w_liq_next, sfc_runoff, sub_runoff, aq_out
    return w_liq_next, sfc_runoff, sub_runoff


def step_multilayer_soil_hydrology(
    w_liq: torch.Tensor,
    w_ice: torch.Tensor,
    rain_thru: torch.Tensor,
    melt_tot: torch.Tensor,
    e_soil: torch.Tensor,
    e_trans: torch.Tensor,
    dew_ground: torch.Tensor,
    s_root_cap: torch.Tensor,
    is_ice: torch.Tensor,
    dt: float,
    w_aquifer_mm: torch.Tensor | None = None,
    f_org_soil: torch.Tensor | None = None,
    return_aquifer: bool = False,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Advance 5-layer volumetric liquid soil water via linearized implicit Richards equation.

    Implements map-free unsaturated vertical water transport, frozen-soil hydraulic impedance,
    saturation/infiltration-excess surface runoff, root-zone transpiration uptake, and unconfined
    aquifer baseflow drainage on AOBA's 5-layer soil grid with exact mass conservation:
    - Clapp & Hornberger (1978, WRR, 14, 601-604): retention `psi(s) = psi_s s^-b` and
      hydraulic conductivity `K(s) = K_sat s^(2b+3)`.
    - Swenson, Lawrence, & Lee (2012, J. Geophys. Res., 117, F02022) & Lawrence et al. (2020,
      CLM5 Tech. Note, Sec. 7.3-7.5, Eqs. 7.89-7.129): ice impedance `f_ice = 10^(-Omega * f_i)`,
      midpoint-saturation interface conductivity `K_{k+1/2}`, implicit tridiagonal Richards solver,
      and organic-peat / unconfined-aquifer baseflow buffer (Lawrence & Slater, 2008; Niu et al., 2007).

    Returns `(w_liq_next [N_SOIL, ...], sfc_runoff [kg m^-2 s^-1], sub_runoff [kg m^-2 s^-1])`
    and optionally `w_aquifer_next [mm]` when `return_aquifer=True`.
    """
    dev = w_liq.device
    dtype = w_liq.dtype
    if can_use_elem_metal(w_liq) and w_liq.shape[0] == 5 and N_SOIL_LAYERS == 5:
        z_top_vals = []
        z_mid_vals = []
        acc = 0.0
        for d in SOIL_LAYER_DEPTHS:
            z_top_vals.append(acc)
            z_mid_vals.append(acc + 0.5 * d)
            acc += d
        dz_int_vals = [z_mid_vals[k + 1] - z_mid_vals[k] for k in range(4)]
        z_tot = acc
        theta_fc = SOIL_POROSITY * (abs(PSI_SAT_SOIL) / 3.3) ** (1.0 / B_CLAPP_SOIL)
        theta_wp = SOIL_POROSITY * (abs(PSI_SAT_SOIL) / 250.0) ** (1.0 / B_CLAPP_SOIL)
        dtheta_paw = max(theta_fc - theta_wp, 0.05)
        consts = [
            *[float(d) for d in SOIL_LAYER_DEPTHS],
            *[float(z) for z in z_top_vals],
            *[float(d) for d in dz_int_vals],
            float(z_tot), float(SOIL_POROSITY), float(PSI_SAT_SOIL),
            float(B_CLAPP_SOIL), float(K_SAT_SOIL), float(ICE_IMPEDANCE_OMEGA),
            float(RHO_WATER), float(theta_wp), float(dtheta_paw),
        ]
        return dispatch_soil_hydro_5layer_metal(
            w_liq=w_liq, w_ice=w_ice, rain_thru=rain_thru, melt_tot=melt_tot,
            e_soil=e_soil, e_trans=e_trans, dew_ground=dew_ground,
            s_root_cap=s_root_cap, is_ice=is_ice, consts=consts, dt=dt,
            w_aquifer_mm=w_aquifer_mm, f_org_soil=f_org_soil, return_aquifer=return_aquifer,
            soil_sand=soil_sand, soil_clay=soil_clay,
        )
    col_shape = w_liq.shape[1:]
    dz, z_top, dz_int = _get_soil_geom_tensors(dev, dtype, col_shape)
    use_pure = (dev.type == "cuda") and (w_liq.shape[0] == 5)
    fn = maybe_cuda_compile(_soil_hydro_core, device=dev) if use_pure else _soil_hydro_core
    return fn(
        w_liq, w_ice, rain_thru, melt_tot, e_soil, e_trans, dew_ground,
        s_root_cap, is_ice, dz, z_top, dz_int, dt, use_pure,
        w_aquifer_mm, f_org_soil, return_aquifer, soil_sand, soil_clay,
    )


def _surface_land_pre_newton_core(
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    alb_vis_dir: torch.Tensor,
    alb_vis_dif: torch.Tensor,
    alb_nir_dir: torch.Tensor,
    alb_nir_dif: torch.Tensor,
    h_exp: torch.Tensor,
    lai_exp: torch.Tensor,
    a_sn: torch.Tensor,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    mu0: torch.Tensor,
    l_sun: torch.Tensor,
    l_sh: torch.Tensor,
    k_db_inst: torch.Tensor,
    kd_par_inst: torch.Tensor,
    chi_leaf: torch.Tensor,
    snow_age: torch.Tensor,
    w_liq_soil0: torch.Tensor,
    w_ice_soil0: torch.Tensor,
    t_soil0: torch.Tensor,
    w_canopy: torch.Tensor,
    swe_land: torch.Tensor,
    is_ice: torch.Tensor | None = None,
    bc_snow: torch.Tensor | None = None,
    dust_snow: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
    f_org_top: torch.Tensor | None = None,
):
    """Pure-tensor terrestrial pre-Newton setup (albedo absorption, 3-source SW, soil DSL, RSL)."""
    sw_abs = (
        sw1_dir_down * (1.0 - alb_vis_dir)
        + sw1_dif_down * (1.0 - alb_vis_dif)
        + sw2_dir_down * (1.0 - alb_nir_dir)
        + sw2_dif_down * (1.0 - alb_nir_dif)
    )
    exner_1 = torch.pow(pres_1 / C.P_REF, C.KAPPA_D)
    exner_s = torch.pow(pres_sfc / C.P_REF, C.KAPPA_D)
    theta_1 = temp_1 / exner_1
    theta_v1 = theta_1 * (1.0 + C.ZVIR * qv_1)
    rho_sfc = pres_sfc / (C.R_D * temp_1 * (1.0 + C.ZVIR * qv_1))
    cp_air = C.CP_D + C.CP_V * qv_1

    d_land, z0m_land, _ = canopy_roughness_raupach(h_exp, lai_exp, z0_soil=0.01)
    z0m_terr = torch.where(lai_exp < 0.05, (1.0 - a_sn) * z0m_land + a_sn * 0.002, z0m_land)
    has_veg = lai_exp >= 0.01
    f_veg_rad = torch.where(has_veg, 1.0 - torch.exp(-lai_exp), torch.zeros_like(lai_exp))
    z0h_terr = 0.135335 * z0m_terr
    rsl_depth = torch.clamp(1.65 * h_exp - d_land, min=0.0)

    has_sun = has_veg & (l_sun > 1.0e-4)
    has_sh = has_veg & (l_sh > 1.0e-4)
    f_sun_area = torch.where(has_veg, torch.clamp(l_sun / torch.clamp(lai_exp, min=1.0e-4), 0.0, 1.0), torch.zeros_like(lai_exp))
    f_sh_area = torch.where(has_veg, 1.0 - f_sun_area, torch.zeros_like(lai_exp))

    sw_tot_vis = sw1_dir_down * (1.0 - alb_vis_dir) + sw1_dif_down * (1.0 - alb_vis_dif)
    sw_tot_nir = sw2_dir_down * (1.0 - alb_nir_dir) + sw2_dif_down * (1.0 - alb_nir_dif)
    sn_vis_d, sn_vis_f, sn_nir_d, sn_nir_f = compute_snow_albedo_yang(snow_age, mu0)
    if is_ice is not None:
        bare_glac = is_ice & (swe_land <= 1.0e-2)
        w_abl = torch.clamp((t_soil0 - (C.T_FREEZE - 3.0)) / 3.0, 0.0, 1.0)
        glac_vis = 0.85 - 0.30 * w_abl
        glac_nir = 0.60 - 0.25 * w_abl
        sn_vis_d = torch.where(bare_glac, glac_vis, sn_vis_d)
        sn_vis_f = torch.where(bare_glac, glac_vis, sn_vis_f)
        sn_nir_d = torch.where(bare_glac, glac_nir, sn_nir_d)
        sn_nir_f = torch.where(bare_glac, glac_nir, sn_nir_f)
    if bc_snow is not None or dust_snow is not None:
        bc_m = torch.clamp(bc_snow, min=0.0) if bc_snow is not None else torch.zeros_like(mu0)
        du_m = torch.clamp(dust_snow, min=0.0) if dust_snow is not None else torch.zeros_like(mu0)
        imp_mult = 1.0 - _compute_snicar_darkening_frac(bc_m, du_m)
        sn_vis_d = sn_vis_d * imp_mult
        sn_vis_f = sn_vis_f * imp_mult
    soil_v, soil_n = compute_bare_soil_albedo_moisture(
        w_liq_soil0, sand_top=soil_sand_top, clay_top=soil_clay_top, f_org_top=f_org_top,
    )
    ag_vis_d = (1.0 - a_sn) * soil_v + a_sn * sn_vis_d
    ag_vis_f = (1.0 - a_sn) * soil_v + a_sn * sn_vis_f
    ag_nir_d = (1.0 - a_sn) * soil_n + a_sn * sn_nir_d
    ag_nir_f = (1.0 - a_sn) * soil_n + a_sn * sn_nir_f

    kb_vis_p = k_db_inst * math.sqrt(1.0 - LEAF_SCAT_VIS)
    kd_vis_p = kd_par_inst
    kb_nir_p = k_db_inst * math.sqrt(1.0 - LEAF_SCAT_NIR)
    kd_nir_p = (kd_par_inst / math.sqrt(1.0 - LEAF_SCAT_VIS)) * math.sqrt(1.0 - LEAF_SCAT_NIR)
    tr_vis_d = torch.exp(-torch.clamp(kb_vis_p * lai_exp, max=40.0))
    tr_vis_f = torch.exp(-torch.clamp(kd_vis_p * lai_exp, max=40.0))
    tr_nir_d = torch.exp(-torch.clamp(kb_nir_p * lai_exp, max=40.0))
    tr_nir_f = torch.exp(-torch.clamp(kd_nir_p * lai_exp, max=40.0))

    sw_gnd_vis = torch.minimum(
        sw_tot_vis,
        tr_vis_d * sw1_dir_down * (1.0 - ag_vis_d) + tr_vis_f * sw1_dif_down * (1.0 - ag_vis_f),
    )
    sw_gnd_nir = torch.minimum(
        sw_tot_nir,
        tr_nir_d * sw2_dir_down * (1.0 - ag_nir_d) + tr_nir_f * sw2_dif_down * (1.0 - ag_nir_f),
    )
    sw_can_vis = torch.where(has_veg, torch.clamp(sw_tot_vis - sw_gnd_vis, min=0.0), torch.zeros_like(sw_tot_vis))
    sw_can_nir = torch.where(has_veg, torch.clamp(sw_tot_nir - sw_gnd_nir, min=0.0), torch.zeros_like(sw_tot_nir))
    f_sun_vis = canopy_sunlit_sw_fraction(sw1_dir_down, sw1_dif_down, mu0, lai_exp, LEAF_SCAT_VIS, chi_leaf=chi_leaf)
    f_sun_nir = canopy_sunlit_sw_fraction(sw2_dir_down, sw2_dif_down, mu0, lai_exp, LEAF_SCAT_NIR, chi_leaf=chi_leaf)
    sw_abs_sun = torch.where(has_sun, f_sun_vis * sw_can_vis + f_sun_nir * sw_can_nir, torch.zeros_like(sw_abs))
    sw_abs_sh = torch.where(has_sh, (sw_can_vis + sw_can_nir) - sw_abs_sun, torch.zeros_like(sw_abs))
    sw_abs_gnd = sw_abs - sw_abs_sun - sw_abs_sh

    wc_cap = WC_MAX_PER_LAI * lai_exp
    f_wet = torch.where(
        has_veg,
        torch.clamp(torch.pow(torch.clamp(w_canopy, min=0.0) / torch.clamp(wc_cap, min=1.0e-4), 2.0 / 3.0), 0.0, F_WET_MAX),
        torch.zeros_like(lai_exp),
    )
    if soil_sand_top is not None and soil_clay_top is not None:
        from aoba.soil_texture import pedotransfer_mineral_properties

        por_m0, b_m0, psi_m0, _, _, kap_m0 = pedotransfer_mineral_properties(
            soil_sand_top, soil_clay_top, kappa_dry_ref=KAPPA_DRY_SOIL,
        )
        if f_org_top is not None:
            fo0 = torch.clamp(f_org_top, 0.0, 0.85)
            por_eff0 = (1.0 - fo0) * por_m0 + fo0 * 0.90
            b_eff0 = (1.0 - fo0) * b_m0 + fo0 * 2.7
            kap_dry_eff0 = (1.0 - fo0) * kap_m0 + fo0 * 0.05
        else:
            por_eff0 = por_m0
            b_eff0 = b_m0
            kap_dry_eff0 = kap_m0
        sat_top = torch.clamp((w_liq_soil0 + w_ice_soil0) / por_eff0, 0.01, 1.0)
        psi_top = psi_m0 * torch.pow(sat_top, -b_eff0)
        h_soil_base = torch.exp(torch.clamp(psi_top * C.GRAVITY / (C.R_V * t_soil0), -10.0, 0.0))

        theta_liq_top = torch.minimum(torch.clamp(w_liq_soil0, min=0.0), por_eff0)
        theta_air = por_eff0 * torch.pow(psi_m0.abs() * 1.0e-4, 1.0 / b_eff0)
        theta_init = DSL_THETA_INIT_FRAC * por_eff0
        d_sl = DSL_DMAX_MM * 1.0e-3 * torch.clamp(
            (theta_init - theta_liq_top) / torch.clamp(theta_init - theta_air, min=1.0e-3), min=0.0, max=1.0,
        )
        phi_air = torch.clamp(por_eff0 - theta_air, min=1.0e-3)
        tau_soil = (phi_air * phi_air) * torch.pow(phi_air / por_eff0, 3.0 / b_eff0)
        d_vap = 2.12e-5 * torch.pow(t_soil0 / C.T_FREEZE, 1.75)
        r_soil = d_sl / (d_vap * tau_soil)

        dz_top_half = 0.5 * SOIL_LAYER_DEPTHS[0]
        k_top = kap_dry_eff0 * (1.0 + 5.5 * torch.tanh((w_liq_soil0 + w_ice_soil0) / 0.25)) + 0.8 * w_ice_soil0
    else:
        sat_top = torch.clamp((w_liq_soil0 + w_ice_soil0) / SOIL_POROSITY, 0.01, 1.0)
        psi_top = PSI_SAT_SOIL * torch.pow(sat_top, -B_CLAPP_SOIL)
        h_soil_base = torch.exp(torch.clamp(psi_top * C.GRAVITY / (C.R_V * t_soil0), -10.0, 0.0))

        theta_liq_top = torch.clamp(w_liq_soil0, min=0.0, max=SOIL_POROSITY)
        theta_air = SOIL_POROSITY * (abs(PSI_SAT_SOIL) * 1.0e3 / PSI_AIR_MM) ** (1.0 / B_CLAPP_SOIL)
        theta_init = DSL_THETA_INIT_FRAC * SOIL_POROSITY
        d_sl = DSL_DMAX_MM * 1.0e-3 * torch.clamp((theta_init - theta_liq_top) / max(theta_init - theta_air, 1.0e-3), min=0.0, max=1.0)
        phi_air = max(SOIL_POROSITY - theta_air, 1.0e-3)
        tau_soil = (phi_air ** 2) * (phi_air / SOIL_POROSITY) ** (3.0 / B_CLAPP_SOIL)
        d_vap = 2.12e-5 * torch.pow(t_soil0 / C.T_FREEZE, 1.75)
        r_soil = d_sl / (d_vap * tau_soil)

        dz_top_half = 0.5 * SOIL_LAYER_DEPTHS[0]
        k_top = KAPPA_DRY_SOIL * (1.0 + 5.5 * torch.tanh((w_liq_soil0 + w_ice_soil0) / 0.25)) + 0.8 * w_ice_soil0
    r_snow_therm = a_sn * (0.5 * torch.clamp(swe_land / RHO_SNOWPACK, max=1.0) / C.K_THERM_SNOW)
    g_cond_coeff = 1.0 / (dz_top_half / k_top + r_snow_therm)

    beta_rsl = torch.clamp(torch.sqrt(0.003 + 0.15 * torch.clamp(lai_exp, min=1.0e-4)), 0.12, 0.30)
    alpha_u_half = 0.5 * torch.clamp(0.20 / (2.0 * beta_rsl * beta_rsl), 0.30, 1.20)
    t_air_sfc = theta_1 * exner_s
    has_snow = swe_land > 1.0e-3
    eps_g = EMISSIVITY_LAND
    lw_refl_c = 1.0 + (1.0 - f_veg_rad) * (1.0 - eps_g)
    lw_emit_c_coef = 2.0 - f_veg_rad * (1.0 - eps_g)
    return (
        sw_abs, exner_s, theta_1, theta_v1, rho_sfc, cp_air,
        d_land, z0m_terr, z0h_terr, rsl_depth, has_veg, f_veg_rad,
        has_sun, has_sh, f_sun_area, f_sh_area,
        sw_abs_sun, sw_abs_sh, sw_abs_gnd, wc_cap, f_wet,
        h_soil_base, r_soil, g_cond_coeff, beta_rsl, alpha_u_half,
        t_air_sfc, has_snow, lw_refl_c, lw_emit_c_coef,
    )


def _surface_land_newton_pre_bio_core(
    t_sun_cur: torch.Tensor,
    t_sh_cur: torch.Tensor,
    t_gnd_cur: torch.Tensor,
    pres_sfc: torch.Tensor,
    q_af_in: torch.Tensor,
    c_h_land: torch.Tensor,
    wind_eff_land: torch.Tensor,
    u_star_land: torch.Tensor,
    beta_rsl: torch.Tensor,
    alpha_u_half: torch.Tensor,
    lai_exp: torch.Tensor,
    k_db_inst: torch.Tensor,
    h_exp: torch.Tensor,
    z0m_terr: torch.Tensor,
    has_veg: torch.Tensor,
    has_sun: torch.Tensor,
    has_sh: torch.Tensor,
    f_veg_rad: torch.Tensor,
    f_sun_area: torch.Tensor,
    f_sh_area: torch.Tensor,
):
    """Pure-tensor leaf boundary-layer conductances, r_d_uc, qsat, and leaf-surface VPD."""
    ga_land = c_h_land * wind_eff_land
    u_can_top = torch.minimum(torch.clamp(u_star_land / beta_rsl, min=0.10), wind_eff_land)
    gb_top = 0.01 * torch.sqrt(u_can_top / 0.04)
    gb_tot_can = gb_top * (1.0 - torch.exp(-torch.clamp(alpha_u_half * lai_exp, max=30.0))) / alpha_u_half
    gb_sun = torch.where(
        has_sun,
        torch.clamp(
            gb_top * (1.0 - torch.exp(-torch.clamp((k_db_inst + alpha_u_half) * lai_exp, max=30.0)))
            / (k_db_inst + alpha_u_half),
            min=1.0e-4,
        ),
        torch.zeros_like(lai_exp),
    )
    gb_sh = torch.where(has_sh, torch.clamp(gb_tot_can - gb_sun, min=1.0e-4), torch.zeros_like(lai_exp))

    t_fol_avg = torch.where(has_veg, f_sun_area * t_sun_cur + f_sh_area * t_sh_cur, t_gnd_cur)
    stab_uc = C.GRAVITY * h_exp * (t_fol_avg - t_gnd_cur) / (torch.clamp(t_gnd_cur, min=180.0) * (u_star_land * u_star_land + 1.0e-3))
    c_dense = torch.where(stab_uc > 0.0, 0.004 / (1.0 + 0.5 * torch.clamp(stab_uc, max=10.0)), torch.full_like(stab_uc, 0.004))
    c_bare = C.VON_KARMAN / (0.13 * torch.pow(torch.clamp(u_star_land * z0m_terr / 1.5e-5, min=1.0), 0.45))
    c_uv = (1.0 - f_veg_rad) * c_bare + f_veg_rad * c_dense
    r_d_uc = 1.0 / torch.clamp(c_uv * u_star_land, min=1.0e-3)

    qsat_sun, dq_sun = qsat_mixed(t_sun_cur, pres_sfc)
    qsat_sh, dq_sh = qsat_mixed(t_sh_cur, pres_sfc)
    qsat_gnd, dq_gnd = qsat_mixed(t_gnd_cur, pres_sfc)

    q_af_vpd = torch.clamp(q_af_in, min=1.0e-7)
    e_af_pa = q_af_vpd * pres_sfc / (C.EPS_WATER + (1.0 - C.EPS_WATER) * q_af_vpd)
    vpd_sun_af = torch.clamp(esat_liquid(t_sun_cur) - e_af_pa, min=20.0)
    vpd_sh_af = torch.clamp(esat_liquid(t_sh_cur) - e_af_pa, min=20.0)
    return (
        ga_land, gb_sun, gb_sh, r_d_uc,
        qsat_sun, dq_sun, qsat_sh, dq_sh, qsat_gnd, dq_gnd,
        q_af_vpd, vpd_sun_af, vpd_sh_af,
    )


def _surface_ocean_pre_transfer_core(
    u_star_ocean: torch.Tensor,
    f_ice: torch.Tensor,
    t_ocean_ml: torch.Tensor,
    t_seaice: torch.Tensor,
    pres_sfc: torch.Tensor,
    exner_s: torch.Tensor,
):
    """Pure-tensor ocean/sea-ice roughness and surface virtual potential temperature."""
    z0m_ocn, z0h_ocn, z0q_ocn = ocean_roughness_miller(u_star_ocean)
    z0m_sea = (1.0 - f_ice) * z0m_ocn + f_ice * 0.001
    z0h_sea = (1.0 - f_ice) * z0h_ocn + f_ice * 0.0002
    z0q_sea = (1.0 - f_ice) * z0q_ocn + f_ice * 0.0002
    esat_ow = esat_liquid(t_ocean_ml)
    esat_si = esat_ice(t_seaice)
    qsat_ow = 0.98 * C.EPS_WATER * esat_ow / torch.clamp(pres_sfc - esat_ow, min=0.1 * pres_sfc)
    qsat_si = C.EPS_WATER * esat_si / torch.clamp(pres_sfc - esat_si, min=0.1 * pres_sfc)
    t_skin_sea = (1.0 - f_ice) * t_ocean_ml + f_ice * t_seaice
    q_skin_sea = (1.0 - f_ice) * qsat_ow + f_ice * qsat_si
    theta_vsfc_o = (t_skin_sea / exner_s) * (1.0 + C.ZVIR * q_skin_sea)
    return z0m_sea, z0h_sea, z0q_sea, qsat_ow, qsat_si, theta_vsfc_o


def _land_newton_jacobian_core(
    t_sun_cur: torch.Tensor,
    t_sh_cur: torch.Tensor,
    t_gnd_cur: torch.Tensor,
    t_soil0: torch.Tensor,
    t_air_sfc: torch.Tensor,
    qv_1: torch.Tensor,
    q_af_vpd: torch.Tensor,
    qsat_sun: torch.Tensor,
    dq_sun: torch.Tensor,
    qsat_sh: torch.Tensor,
    dq_sh: torch.Tensor,
    qsat_gnd: torch.Tensor,
    dq_gnd: torch.Tensor,
    ga_land: torch.Tensor,
    gb_sun: torch.Tensor,
    gb_sh: torch.Tensor,
    gsw_sun: torch.Tensor,
    gsw_sh: torch.Tensor,
    r_d_uc: torch.Tensor,
    r_soil: torch.Tensor,
    h_soil_base: torch.Tensor,
    a_sn: torch.Tensor,
    f_wet: torch.Tensor,
    w_canopy: torch.Tensor,
    rho_sfc: torch.Tensor,
    cp_air: torch.Tensor,
    has_veg: torch.Tensor,
    has_sun: torch.Tensor,
    has_sh: torch.Tensor,
    has_snow: torch.Tensor,
    f_veg_rad: torch.Tensor,
    f_sun_area: torch.Tensor,
    f_sh_area: torch.Tensor,
    lw_refl_c: torch.Tensor,
    lw_emit_c_coef: torch.Tensor,
    sw_abs_sun: torch.Tensor,
    sw_abs_sh: torch.Tensor,
    sw_abs_gnd: torch.Tensor,
    lw_down: torch.Tensor,
    g_cond_coeff: torch.Tensor,
    prev_dt_sun: torch.Tensor,
    prev_dt_sh: torch.Tensor,
    prev_dt_gnd: torch.Tensor,
    dt: float,
    apply_damping: bool,
    t_sun_t0: torch.Tensor | None = None,
    t_sh_t0: torch.Tensor | None = None,
    c_sun_dt: torch.Tensor | None = None,
    c_sh_dt: torch.Tensor | None = None,
    is_ice: torch.Tensor | None = None,
):
    """Pure-tensor 3-source Newton Jacobian assembly & 3x3 solve (CUDA-compilable)."""
    e_pot_wet = rho_sfc * (
        gb_sun * (qsat_sun - q_af_vpd) + gb_sh * (qsat_sh - q_af_vpd)
    )
    dew_on_leaf = (e_pot_wet <= 0.0) & has_veg
    f_wet_eff = torch.where(
        e_pot_wet > 1.0e-12,
        torch.minimum(f_wet, torch.clamp(w_canopy, min=0.0) / (dt * torch.clamp(e_pot_wet, min=1.0e-12))),
        f_wet,
    )
    f_wet_eff = torch.where(dew_on_leaf, torch.ones_like(f_wet_eff), f_wet_eff)

    g_trans_sun = torch.where(
        dew_on_leaf | (~has_sun),
        torch.zeros_like(f_wet),
        (1.0 - f_wet) * (gb_sun * gsw_sun) / torch.clamp(gb_sun + gsw_sun, min=1.0e-6),
    )
    g_trans_sh = torch.where(
        dew_on_leaf | (~has_sh),
        torch.zeros_like(f_wet),
        (1.0 - f_wet) * (gb_sh * gsw_sh) / torch.clamp(gb_sh + gsw_sh, min=1.0e-6),
    )
    g_inter_sun = torch.where(has_sun, f_wet_eff * gb_sun, torch.zeros_like(f_wet))
    g_inter_sh = torch.where(has_sh, f_wet_eff * gb_sh, torch.zeros_like(f_wet))

    gw_0 = g_trans_sun + g_inter_sun
    gw_1 = g_trans_sh + g_inter_sh

    q_soil_ref = torch.where(has_veg, q_af_vpd, qv_1)
    dry_soil_cap = (qsat_gnd > q_soil_ref) & (q_soil_ref > h_soil_base * qsat_gnd)
    h_soil = torch.where(
        dry_soil_cap,
        q_soil_ref / torch.clamp(qsat_gnd, min=1.0e-8),
        h_soil_base,
    )
    g_soil_snowfree = (1.0 - a_sn) / torch.clamp(r_d_uc + r_soil, min=1.0e-4)
    g_snow_subl = a_sn / torch.clamp(r_d_uc, min=1.0e-4)
    gw_2 = g_soil_snowfree + g_snow_subl
    h_gnd = torch.where(
        gw_2 > 1.0e-8,
        (g_snow_subl + g_soil_snowfree * h_soil) / torch.clamp(gw_2, min=1.0e-8),
        h_soil,
    )
    dhq_gnd_dT = torch.where(
        gw_2 > 1.0e-8,
        (g_snow_subl + torch.where(dry_soil_cap, torch.zeros_like(g_soil_snowfree), g_soil_snowfree * h_soil))
        / torch.clamp(gw_2, min=1.0e-8),
        torch.where(dry_soil_cap, torch.zeros_like(h_soil), h_soil),
    ) * dq_gnd

    gh_0 = 2.0 * gb_sun
    gh_1 = 2.0 * gb_sh
    gh_2 = 1.0 / r_d_uc

    gh_sum = ga_land + gh_0 + gh_1 + gh_2
    t_af = torch.where(
        has_veg,
        (ga_land * t_air_sfc + gh_0 * t_sun_cur + gh_1 * t_sh_cur + gh_2 * t_gnd_cur) / gh_sum,
        t_gnd_cur,
    )
    gw_sum = ga_land + gw_0 + gw_1 + gw_2
    q_af = (ga_land * qv_1 + gw_0 * qsat_sun + gw_1 * qsat_sh + gw_2 * h_gnd * qsat_gnd) / gw_sum

    wh_0 = torch.where(has_veg, gh_0 / gh_sum, torch.zeros_like(gh_0))
    wh_1 = torch.where(has_veg, gh_1 / gh_sum, torch.zeros_like(gh_1))
    wh_2 = torch.where(has_veg, gh_2 / gh_sum, torch.ones_like(gh_2))
    ww_0 = gw_0 / gw_sum
    ww_1 = gw_1 / gw_sum
    ww_2 = gw_2 / gw_sum

    l_vap_sun = torch.where(t_sun_cur < C.T_FREEZE, C.L_S0, C.L_V0)
    l_vap_sh = torch.where(t_sh_cur < C.T_FREEZE, C.L_S0, C.L_V0)
    l_vap_gnd = torch.where((a_sn > 0.5) | (t_gnd_cur < C.T_FREEZE), C.L_S0, C.L_V0)

    eps_g = EMISSIVITY_LAND
    sig = C.STEFAN_BOLTZMANN
    t0_3 = t_sun_cur * t_sun_cur * t_sun_cur
    t1_3 = t_sh_cur * t_sh_cur * t_sh_cur
    t2_3 = t_gnd_cur * t_gnd_cur * t_gnd_cur
    t0_4 = t0_3 * t_sun_cur
    t1_4 = t1_3 * t_sh_cur
    t2_4 = t2_3 * t_gnd_cur

    dc_sun = f_veg_rad * f_sun_area
    dc_sh = f_veg_rad * f_sh_area
    r_lw_0 = dc_sun * (lw_refl_c * lw_down + eps_g * sig * t2_4 - lw_emit_c_coef * sig * t0_4)
    r_lw_1 = dc_sh * (lw_refl_c * lw_down + eps_g * sig * t2_4 - lw_emit_c_coef * sig * t1_4)
    r_lw_2 = eps_g * (1.0 - f_veg_rad) * lw_down + eps_g * sig * (dc_sun * t0_4 + dc_sh * t1_4) - eps_g * sig * t2_4

    rho_cp = rho_sfc * cp_air
    h_0 = rho_cp * gh_0 * (t_sun_cur - t_af)
    h_1 = rho_cp * gh_1 * (t_sh_cur - t_af)
    h_2 = torch.where(has_veg, rho_cp * gh_2 * (t_gnd_cur - t_af), rho_cp * ga_land * (t_gnd_cur - t_air_sfc))

    e_0 = rho_sfc * gw_0 * (qsat_sun - q_af)
    e_1 = rho_sfc * gw_1 * (qsat_sh - q_af)
    e_2 = torch.maximum(rho_sfc * gw_2 * (h_gnd * qsat_gnd - q_af), -rho_sfc * ga_land * qv_1)

    g0_down = g_cond_coeff * (t_gnd_cur - t_soil0)
    c_s0 = c_sun_dt if c_sun_dt is not None else torch.zeros_like(t_sun_cur)
    c_s1 = c_sh_dt if c_sh_dt is not None else torch.zeros_like(t_sh_cur)
    ts0_ref = t_sun_t0 if t_sun_t0 is not None else t_sun_cur
    ts1_ref = t_sh_t0 if t_sh_t0 is not None else t_sh_cur
    b0 = sw_abs_sun + r_lw_0 - h_0 - l_vap_sun * e_0 - c_s0 * (t_sun_cur - ts0_ref)
    b1 = sw_abs_sh + r_lw_1 - h_1 - l_vap_sh * e_1 - c_s1 * (t_sh_cur - ts1_ref)
    b2 = sw_abs_gnd + r_lw_2 - h_2 - l_vap_gnd * e_2 - g0_down

    k_lw_0 = 4.0 * dc_sun * sig
    k_lw_1 = 4.0 * dc_sh * sig
    lw_g_3 = 4.0 * eps_g * sig * t2_3

    j00 = rho_cp * gh_0 * (1.0 - wh_0) + l_vap_sun * rho_sfc * gw_0 * dq_sun * (1.0 - ww_0) + k_lw_0 * lw_emit_c_coef * t0_3 + c_s0
    j01 = -rho_cp * gh_0 * wh_1 - l_vap_sun * rho_sfc * gw_0 * ww_1 * dq_sh
    j02 = -rho_cp * gh_0 * wh_2 - l_vap_sun * rho_sfc * gw_0 * ww_2 * dhq_gnd_dT - dc_sun * lw_g_3

    j10 = -rho_cp * gh_1 * wh_0 - l_vap_sh * rho_sfc * gw_1 * ww_0 * dq_sun
    j11 = rho_cp * gh_1 * (1.0 - wh_1) + l_vap_sh * rho_sfc * gw_1 * dq_sh * (1.0 - ww_1) + k_lw_1 * lw_emit_c_coef * t1_3 + c_s1
    j12 = -rho_cp * gh_1 * wh_2 - l_vap_sh * rho_sfc * gw_1 * ww_2 * dhq_gnd_dT - dc_sh * lw_g_3

    dh2_dt2 = torch.where(has_veg, rho_cp * gh_2 * (1.0 - wh_2), rho_cp * ga_land)
    j20 = torch.where(has_veg, -rho_cp * gh_2 * wh_0 - l_vap_gnd * rho_sfc * gw_2 * ww_0 * dq_sun - eps_g * k_lw_0 * t0_3, torch.zeros_like(j00))
    j21 = torch.where(has_veg, -rho_cp * gh_2 * wh_1 - l_vap_gnd * rho_sfc * gw_2 * ww_1 * dq_sh - eps_g * k_lw_1 * t1_3, torch.zeros_like(j00))
    j22 = dh2_dt2 + l_vap_gnd * rho_sfc * gw_2 * dhq_gnd_dT * (1.0 - ww_2) + g_cond_coeff + lw_g_3

    one_t = torch.ones_like(j00)
    zero_t = torch.zeros_like(j00)
    t_pin_sun = torch.where(has_sh, t_sh_cur, t_gnd_cur)
    t_pin_sh = torch.where(has_sun, t_sun_cur, t_gnd_cur)

    j00_s = torch.where(has_sun, torch.clamp(j00, min=1.0), one_t)
    j01_s = torch.where(has_sun, j01, zero_t)
    j02_s = torch.where(has_sun, j02, zero_t)
    b0_s = torch.where(has_sun, b0, t_pin_sun - t_sun_cur)

    j10_s = torch.where(has_sh, j10, zero_t)
    j11_s = torch.where(has_sh, torch.clamp(j11, min=1.0), one_t)
    j12_s = torch.where(has_sh, j12, zero_t)
    b1_s = torch.where(has_sh, b1, t_pin_sh - t_sh_cur)

    j22_s = torch.clamp(j22, min=1.0)
    dt0_raw, dt1_raw, dt2_raw = _solve_3x3_batched(
        j00_s, j01_s, j02_s, j10_s, j11_s, j12_s, j20, j21, j22_s, b0_s, b1_s, b2
    )
    dt0 = torch.clamp(dt0_raw, -10.0, 10.0)
    dt1 = torch.clamp(dt1_raw, -10.0, 10.0)
    dt2 = torch.clamp(dt2_raw, -10.0, 10.0)
    if apply_damping:
        dt0 = torch.where(dt0 * prev_dt_sun < 0.0, 0.5 * dt0, dt0)
        dt1 = torch.where(dt1 * prev_dt_sh < 0.0, 0.5 * dt1, dt1)
        dt2 = torch.where(dt2 * prev_dt_gnd < 0.0, 0.5 * dt2, dt2)

    t_sun_new = torch.clamp(t_sun_cur + dt0, min=150.0, max=370.0)
    t_sh_new = torch.clamp(t_sh_cur + dt1, min=150.0, max=370.0)
    t_gnd_new = torch.clamp(t_gnd_cur + dt2, min=150.0, max=370.0)

    can_melt_sfc = (has_snow | is_ice) if is_ice is not None else has_snow
    melt_excess_t = torch.where(can_melt_sfc & (t_gnd_new > C.T_FREEZE), t_gnd_new - C.T_FREEZE, zero_t)
    t_gnd_final = t_gnd_new - melt_excess_t
    dt2_fin = t_gnd_final - t_gnd_cur
    q_melt_avail = melt_excess_t * j22_s
    return (
        t_sun_new, t_sh_new, t_gnd_new, t_gnd_final, dt0, dt1, dt2, dt2_fin, q_melt_avail,
        q_af, wh_0, wh_1, wh_2, ww_0, ww_1, ww_2, gh_0, gh_1, gh_2, rho_cp,
        h_0, h_1, h_2, g_trans_sun, g_trans_sh, g_inter_sun, g_inter_sh,
        g_soil_snowfree, g_snow_subl, h_soil, dry_soil_cap, dhq_gnd_dT, j22_s,
    )


def _land_post_newton_core(
    t_sun_cur: torch.Tensor,
    t_sh_cur: torch.Tensor,
    t_sun_new: torch.Tensor,
    t_sh_new: torch.Tensor,
    t_gnd_new: torch.Tensor,
    t_gnd_final: torch.Tensor,
    dt2_fin: torch.Tensor,
    q_melt_avail: torch.Tensor,
    q_af: torch.Tensor,
    wh_0: torch.Tensor,
    wh_1: torch.Tensor,
    wh_2: torch.Tensor,
    ww_0: torch.Tensor,
    ww_1: torch.Tensor,
    ww_2: torch.Tensor,
    gh_0: torch.Tensor,
    gh_1: torch.Tensor,
    gh_2: torch.Tensor,
    ga_land: torch.Tensor,
    rho_sfc: torch.Tensor,
    rho_cp: torch.Tensor,
    h_0: torch.Tensor,
    h_1: torch.Tensor,
    h_2: torch.Tensor,
    g_trans_sun: torch.Tensor,
    g_trans_sh: torch.Tensor,
    g_inter_sun: torch.Tensor,
    g_inter_sh: torch.Tensor,
    g_soil_snowfree: torch.Tensor,
    g_snow_subl: torch.Tensor,
    qsat_sun: torch.Tensor,
    dq_sun: torch.Tensor,
    qsat_sh: torch.Tensor,
    dq_sh: torch.Tensor,
    qsat_gnd: torch.Tensor,
    dq_gnd: torch.Tensor,
    h_soil: torch.Tensor,
    dry_soil_cap: torch.Tensor,
    dhq_gnd_dT: torch.Tensor,
    j22_s: torch.Tensor,
    qv_1: torch.Tensor,
    a_sn: torch.Tensor,
    has_veg: torch.Tensor,
    has_sun: torch.Tensor,
    has_sh: torch.Tensor,
    has_snow: torch.Tensor,
    is_terrestrial: torch.Tensor,
    is_ice: torch.Tensor,
    f_veg_rad: torch.Tensor,
    f_sun_area: torch.Tensor,
    f_sh_area: torch.Tensor,
    lw_refl_c: torch.Tensor,
    sw_abs: torch.Tensor,
    lw_down: torch.Tensor,
    lai_exp: torch.Tensor,
    wc_cap: torch.Tensor,
    w_canopy: torch.Tensor,
    w_avail_root: torch.Tensor,
    s_root_cap: torch.Tensor,
    water_stress: torch.Tensor,
    swe_land: torch.Tensor,
    swe_max_season: torch.Tensor,
    snow_age: torch.Tensor,
    w_liq_soil0: torch.Tensor,
    t_soil0: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    dt: float,
    t_sun_t0: torch.Tensor | None = None,
    t_sh_t0: torch.Tensor | None = None,
    c_sun_dt: torch.Tensor | None = None,
    c_sh_dt: torch.Tensor | None = None,
    dynamic_icesheet_active: bool = False,
    w_snow_canopy: torch.Tensor | None = None,
    return_snow_canopy: bool = False,
):
    """Pure-tensor post-Newton land fluxes, canopy water, and snowpack update (CUDA-compilable)."""
    eps_g = EMISSIVITY_LAND
    sig = C.STEFAN_BOLTZMANN
    t_sun_final = torch.where(has_sun, t_sun_new, torch.where(has_sh, t_sh_new, t_gnd_final))
    t_sh_final = torch.where(has_sh, t_sh_new, torch.where(has_sun, t_sun_new, t_gnd_final))
    dt0_fin = t_sun_final - t_sun_cur
    dt1_fin = t_sh_final - t_sh_cur

    dt_af_fin = wh_0 * dt0_fin + wh_1 * dt1_fin + wh_2 * dt2_fin
    dq_af_fin = ww_0 * dq_sun * dt0_fin + ww_1 * dq_sh * dt1_fin + ww_2 * dhq_gnd_dT * dt2_fin

    shf_0 = h_0 + rho_cp * gh_0 * (dt0_fin - dt_af_fin)
    shf_1 = h_1 + rho_cp * gh_1 * (dt1_fin - dt_af_fin)
    shf_2 = torch.where(
        has_veg,
        h_2 + rho_cp * gh_2 * (dt2_fin - dt_af_fin),
        h_2 + rho_cp * ga_land * dt2_fin,
    )
    shf_l = shf_0 + shf_1 + shf_2

    dq0_fin = (qsat_sun + dq_sun * dt0_fin) - (q_af + dq_af_fin)
    dq1_fin = (qsat_sh + dq_sh * dt1_fin) - (q_af + dq_af_fin)
    dq2_soil_fin = torch.where(
        dry_soil_cap,
        torch.zeros_like(qsat_gnd),
        h_soil * (qsat_gnd + dq_gnd * dt2_fin) - (q_af + dq_af_fin),
    )
    dq2_snow_fin = (qsat_gnd + dq_gnd * dt2_fin) - (q_af + dq_af_fin)

    e_trans_raw = rho_sfc * (g_trans_sun * dq0_fin + g_trans_sh * dq1_fin)
    e_inter_raw_signed = rho_sfc * (g_inter_sun * dq0_fin + g_inter_sh * dq1_fin)
    e_soil_raw_signed = rho_sfc * g_soil_snowfree * dq2_soil_fin
    e_snow_raw_signed = rho_sfc * g_snow_subl * dq2_snow_fin

    e_inter_pos = torch.clamp(e_inter_raw_signed, min=0.0)
    e_trans_pos = torch.clamp(e_trans_raw, min=0.0)
    e_soil_pos = torch.clamp(e_soil_raw_signed, min=0.0)
    e_snow_pos = torch.clamp(e_snow_raw_signed, min=0.0)
    dew_leaf_neg = torch.clamp(e_inter_raw_signed, max=0.0) + torch.clamp(e_trans_raw, max=0.0)
    dew_gnd_neg = torch.clamp(e_soil_raw_signed, max=0.0) + torch.clamp(e_snow_raw_signed, max=0.0)
    dew_raw_tot = dew_leaf_neg + dew_gnd_neg
    dew_cap = -rho_sfc * ga_land * qv_1
    dew_scale = torch.where(
        dew_raw_tot < dew_cap - 1.0e-12,
        dew_cap / torch.clamp(dew_raw_tot, max=-1.0e-12),
        torch.ones_like(dew_raw_tot),
    )
    dew_leaf_act = dew_leaf_neg * dew_scale
    dew_gnd_act = dew_gnd_neg * dew_scale
    dew_neg = dew_leaf_act + dew_gnd_act

    is_frost_gnd = has_snow | (t_gnd_final <= C.T_FREEZE) | is_ice
    dew_frost_g = torch.where(is_frost_gnd, -dew_gnd_act, torch.zeros_like(dew_gnd_act))
    dew_liq_g = torch.where(is_frost_gnd, torch.zeros_like(dew_gnd_act), -dew_gnd_act)

    l_vap_inter = torch.where(t_sun_final < C.T_FREEZE, C.L_S0, C.L_V0)
    e_inter = torch.minimum(e_inter_pos, torch.where(is_terrestrial, w_canopy / dt, e_inter_pos))
    if w_snow_canopy is not None:
        w_sn_can = torch.clamp(w_snow_canopy, min=0.0)
        e_sn_can = torch.minimum(
            torch.clamp(e_inter_pos - e_inter, min=0.0),
            torch.where(has_veg & (~is_ice), w_sn_can / dt, torch.zeros_like(w_sn_can)),
        )
    else:
        w_sn_can = torch.zeros_like(e_inter_pos)
        e_sn_can = torch.zeros_like(e_inter_pos)
    f_veg_r_s = torch.where(has_veg, f_veg_rad, torch.zeros_like(f_veg_rad))
    lai_vasc = -torch.log(torch.clamp(1.0 - f_veg_r_s, min=0.002))
    sw_max_rate = (1.05 / 3600.0) * water_stress * (0.60 + 0.35 * torch.clamp(lai_vasc, min=0.0, max=6.2))
    e_trans = torch.minimum(
        torch.minimum(e_trans_pos, sw_max_rate),
        torch.where(is_terrestrial, w_avail_root / dt, e_trans_pos),
    )
    e_snow = torch.minimum(e_snow_pos, torch.where(is_terrestrial, swe_land / dt, e_snow_pos))
    max_soil_evap = RHO_WATER * SOIL_LAYER_DEPTHS[0] * torch.clamp(w_liq_soil0 - 0.02, min=0.0) / dt
    e_soil = torch.minimum(e_soil_pos, torch.where(is_terrestrial, max_soil_evap, e_soil_pos))

    shf_l = (
        shf_l
        + l_vap_inter * (e_inter_pos - e_inter)
        - C.L_S0 * e_sn_can
        + C.L_V0 * ((e_trans_pos - e_trans) + (e_soil_pos - e_soil))
        + C.L_S0 * (e_snow_pos - e_snow)
    )

    evap_l = e_inter + e_sn_can + e_trans + e_snow + e_soil + dew_neg
    lhf_l = (
        l_vap_inter * (e_inter + dew_leaf_act)
        + C.L_S0 * e_sn_can
        + C.L_V0 * (e_trans + e_soil - dew_liq_g)
        + C.L_S0 * (e_snow - dew_frost_g)
    )

    tg4 = (t_gnd_final * t_gnd_final) ** 2
    ts4 = (t_sun_final * t_sun_final) ** 2
    tsh4 = (t_sh_final * t_sh_final) ** 2
    lw_emit_tot_l = (
        (1.0 - f_veg_rad) * eps_g * sig * tg4
        + f_veg_rad * lw_refl_c * sig * (f_sun_area * ts4 + f_sh_area * tsh4)
    )
    om_fv = 1.0 - f_veg_rad
    emiss_eff = 1.0 - (om_fv * om_fv) * (1.0 - eps_g)
    lw_up_l = (1.0 - emiss_eff) * lw_down + lw_emit_tot_l
    t_skin_final = torch.pow(torch.clamp(lw_emit_tot_l / (emiss_eff * sig), min=1.0e4), 0.25)
    if c_sun_dt is not None and c_sh_dt is not None and t_sun_t0 is not None and t_sh_t0 is not None:
        s_can = torch.where(
            has_veg,
            c_sun_dt * (t_sun_final - t_sun_t0) + c_sh_dt * (t_sh_final - t_sh_t0),
            torch.zeros_like(t_sun_final),
        )
    else:
        s_can = torch.zeros_like(t_sun_final)

    f_int = torch.clamp(ALPHA_INTERCEPT_LIQ * torch.tanh(lai_exp), 0.0, 1.0)
    wc_mid = w_canopy + dt * (f_int * precip_rain - e_inter - dew_leaf_act)
    drip = torch.clamp(wc_mid - wc_cap, min=0.0) / dt
    wc_next = torch.clamp(wc_mid - drip * dt, min=0.0)
    rain_thru = (1.0 - f_int) * precip_rain + drip
    if w_snow_canopy is not None:
        w_sn_cap = 4.0 * torch.clamp(lai_exp, min=0.0)
        f_int_sn = torch.where(has_veg, f_int, torch.zeros_like(f_int))
        w_sn_mid = torch.clamp(w_sn_can + dt * (f_int_sn * precip_snow - e_sn_can), min=0.0)
        w_sn_over = torch.clamp(w_sn_mid - w_sn_cap, min=0.0)
        w_sn_rem = w_sn_mid - w_sn_over
        tau_unl = torch.where(
            t_sun_final > (C.T_FREEZE - 2.0),
            torch.full_like(w_sn_rem, 2.0 * 86400.0),
            torch.full_like(w_sn_rem, 14.0 * 86400.0),
        )
        unl_frac = -torch.expm1(-float(dt) / tau_unl)
        w_sn_unl = w_sn_rem * unl_frac
        w_sn_next = torch.clamp(w_sn_rem - w_sn_unl, min=0.0)
        snow_thru = (1.0 - f_int_sn) * precip_snow + (w_sn_over + w_sn_unl) / dt
    else:
        w_sn_next = torch.zeros_like(precip_snow)
        snow_thru = precip_snow

    swe_mid = torch.clamp(swe_land + dt * (snow_thru + dew_frost_g - e_snow), min=0.0)
    melt_rate = torch.minimum(q_melt_avail / C.L_F0, swe_mid / dt)
    warm_ground_melt = torch.where(
        (~is_ice) & (t_soil0 > C.T_FREEZE + 1.0) & (swe_mid < 2.0),
        swe_mid / dt,
        torch.zeros_like(swe_mid),
    )
    melt_tot = torch.minimum(melt_rate + warm_ground_melt, swe_mid / dt)
    q_after_snow_melt = torch.clamp(q_melt_avail - C.L_F0 * melt_rate, min=0.0)
    bare_ice_melt_pot = torch.where(is_ice, q_after_snow_melt / C.L_F0, torch.zeros_like(q_melt_avail))
    g_into_soil = sw_abs + lw_down - lw_up_l - shf_l - lhf_l - C.L_F0 * (melt_tot + bare_ice_melt_pot) - s_can
    swe_after_melt = torch.clamp(swe_mid - melt_tot * dt, min=0.0)

    f_glac_calve = -math.expm1(-min(max(float(dt) / (60.0 * 86400.0), 0.0), 10.0))
    if dynamic_icesheet_active:
        glacier_runoff = torch.where(
            is_ice,
            torch.zeros_like(swe_after_melt),
            (torch.clamp(swe_after_melt - SWE_GLACIER_MAX, min=0.0) * f_glac_calve) / dt,
        )
    else:
        glacier_runoff = (torch.clamp(swe_after_melt - SWE_GLACIER_MAX, min=0.0) * f_glac_calve) / dt
    swe_next = swe_after_melt - glacier_runoff * dt
    smb_ice_land = torch.where(
        is_terrestrial,
        snow_thru + dew_frost_g - e_snow - melt_tot - bare_ice_melt_pot,
        torch.zeros_like(snow_thru),
    )

    swe_max_next = torch.where(
        swe_next <= 1.0e-2,
        torch.zeros_like(swe_next),
        torch.maximum(swe_max_season, swe_next),
    )
    t_sn = torch.clamp(t_skin_final, max=C.T_FREEZE)
    f_age = torch.exp(5000.0 * (1.0 / C.T_FREEZE - 1.0 / torch.clamp(t_sn, min=200.0)))
    r_dirt = torch.where(is_ice, torch.zeros_like(f_age), torch.full_like(f_age, 0.30))
    age_inc = (f_age + torch.pow(f_age, 10.0) + r_dirt) * (dt / TAU_SNOW_AGE)
    fresh_refresh = torch.clamp(snow_thru * dt / 10.0, 0.0, 1.0)
    snow_age_next = torch.where(
        swe_next <= 1.0e-3,
        torch.zeros_like(snow_age),
        (1.0 - fresh_refresh) * (snow_age + age_inc),
    )
    dew_ground = dew_liq_g
    res_l = (
        t_sun_final, t_sh_final, t_skin_final, shf_l, lhf_l, evap_l,
        e_soil, e_trans, g_into_soil, wc_next, rain_thru, melt_tot,
        dew_ground, glacier_runoff, swe_next, smb_ice_land, swe_max_next, snow_age_next,
        emiss_eff,
    )
    if return_snow_canopy:
        return res_l + (w_sn_next,)
    return res_l


def _implicit_coupled_transfer(
    c_x: torch.Tensor,
    wind_eff: torch.Tensor,
    z_ref_rel: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """C^inf-smooth implicit lowest-layer conductance limiter (Kalnay & Kanamitsu, 1988).

    Uses quadratic soft saturation `c_x / sqrt(1 + (alpha / alpha_max)^2)` with
    `alpha = c_x * wind_eff * dt / dz_0` and `alpha_max = 1.50 < 2.0`:
    - Leaves Monin-Obukhov/RSL fluxes accurate to O(alpha^2) (< 1% for typical alpha <= 0.2),
    - Guarantees `alpha_eff < 1.50 < 2.0` unconditionally for tall rough canopies on thin
      lowest model layers (`dz_0 = 2 * z_ref_rel`), eliminating 2*dt explicit surface-atmosphere
      flux oscillations while conserving energy, moisture, and momentum identically.
    """
    dz0 = 2.0 * torch.clamp(z_ref_rel, min=5.0)
    alpha = c_x * wind_eff * (float(dt) / dz0)
    return c_x * torch.rsqrt(1.0 + (alpha * (1.0 / 1.50)) ** 2)


def _ocean_seaice_post_core(
    t_ocean_ml: torch.Tensor,
    t_ocean_ml_comp: torch.Tensor,
    h_ocean_ml: torch.Tensor,
    m_seaice: torch.Tensor,
    t_seaice: torch.Tensor,
    swe_seaice: torch.Tensor,
    f_ice: torch.Tensor,
    qsat_ow: torch.Tensor,
    qsat_si: torch.Tensor,
    ga_h_o: torch.Tensor,
    ga_q_o: torch.Tensor,
    rho_sfc: torch.Tensor,
    cp_air: torch.Tensor,
    t_air_sfc: torch.Tensor,
    qv_1: torch.Tensor,
    sw_abs: torch.Tensor,
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    lw_down: torch.Tensor,
    precip_snow: torch.Tensor,
    mu0: torch.Tensor,
    dt: float,
    bc_snow: torch.Tensor | None = None,
    dust_snow: torch.Tensor | None = None,
    t_seaice_layers: torch.Tensor | None = None,
    s_ocean_ml: torch.Tensor | None = None,
    f_pond: torch.Tensor | None = None,
    return_f_pond: bool = False,
    u_star_ocean: torch.Tensor | None = None,
    return_subl: bool = False,
):
    """Pure-tensor open-water, 3-layer brine-enthalpy sea ice, Archimedes flooding, and mixed-layer update.

    Solves Bitz & Lipscomb (1999) 3-layer implicit sea-ice heat conduction with brine-pocket
    effective heat capacity and Leppäranta (1983) / Bitz & Lipscomb (1999) Archimedes snow-ice
    flooding alongside Kahan-compensated slab ocean mixed-layer enthalpy updates
    (AOBA Formulation Sec. 9.2 Eq. (9.1)).
    """
    if s_ocean_ml is not None:
        t_frz_s = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(s_ocean_ml, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
    else:
        t_frz_s = torch.full_like(t_ocean_ml, C.T_FREEZE_OCEAN)

    dshf_dT = rho_sfc * cp_air * ga_h_o
    shf_ow_bulk = dshf_dT * (t_ocean_ml - t_air_sfc)
    evap_ow_bulk = rho_sfc * ga_q_o * (qsat_ow - qv_1)
    lhf_ow_bulk = C.L_V0 * evap_ow_bulk
    t_ml_2 = t_ocean_ml * t_ocean_ml
    t_ml_3 = t_ml_2 * t_ocean_ml
    t_ml_4 = t_ml_2 * t_ml_2
    lw_emit_ow_bulk = EMISSIVITY_OCEAN * C.STEFAN_BOLTZMANN * t_ml_4
    alb_ocn_dir = compute_ocean_albedo_briegleb(mu0)[0]
    sw_abs_ow = (
        (sw1_dir_down + sw2_dir_down) * (1.0 - alb_ocn_dir)
        + (sw1_dif_down + sw2_dif_down) * 0.94
    )
    # Bolton (1980, Eq. 10) liquid saturation slope & open-water flux sensitivity [W m^-2 K^-1]
    d_to = torch.clamp(t_ocean_ml, min=250.0) - 29.65
    dqow_dT = qsat_ow * 4302.645 / (d_to * d_to)
    devap_dT = rho_sfc * ga_q_o * dqow_dT
    dlw_dT = 4.0 * EMISSIVITY_OCEAN * C.STEFAN_BOLTZMANN * t_ml_3
    lambda_ow = dshf_dT + C.L_V0 * devap_dT + dlw_dT

    # AOBA Formulation Eq. (9.1c): Fairall et al. (1996, Eqs. 11-17) / Zeng & Beljaars (2005)
    # open-ocean aqueous molecular sublayer cool-skin depression dT_cool = T_ml - T_ow,skin [K].
    if u_star_ocean is not None:
        nu_w = 1.0e-6
        kappa_w = 0.60
        lambda_s = 6.0
        q_ns = (lw_emit_ow_bulk - EMISSIVITY_OCEAN * lw_down) + shf_ow_bulk + lhf_ow_bulk + C.L_F0 * precip_snow
        alpha_w = torch.clamp(1.67e-4 + 1.0e-5 * (t_ocean_ml - 283.15), min=2.0e-5)
        u_star_w = torch.clamp(u_star_ocean, min=0.0) * torch.sqrt(torch.clamp(rho_sfc, min=0.1) / C.RHO_SEAWATER)
        u_star_w2 = u_star_w * u_star_w
        b_conv = (
            (16.0 * float(C.GRAVITY) * (nu_w ** 3))
            / (float(C.RHO_SEAWATER) * float(C.CP_SEAWATER) * (kappa_w * kappa_w))
        ) * alpha_w * torch.clamp(q_ns, min=0.0)
        delta_cs = (lambda_s * nu_w) * torch.pow(u_star_w2 * u_star_w2 + b_conv + 1.0e-16, -0.25)
        delta_safe = torch.clamp(delta_cs, min=1.0e-5)
        f_sw_cs = torch.clamp(
            0.065 + 11.0 * delta_cs - (6.6e-5 / delta_safe) * (-torch.expm1(-delta_cs / 8.0e-4)),
            0.02,
            0.20,
        )
        q_cool = torch.clamp(q_ns - f_sw_cs * sw_abs_ow, min=0.0)
        dt_cool = torch.minimum(
            torch.clamp(q_cool * delta_cs / kappa_w, 0.0, COOL_SKIN_MAX_K),
            torch.clamp(t_ocean_ml - t_frz_s, min=0.0),
        )
    else:
        dt_cool = torch.zeros_like(t_ocean_ml)
    shf_ow0 = shf_ow_bulk - dshf_dT * dt_cool
    evap_ow0 = evap_ow_bulk - devap_dT * dt_cool
    lhf_ow0 = C.L_V0 * evap_ow0
    lw_emit_ow0 = torch.clamp(lw_emit_ow_bulk - dlw_dT * dt_cool, min=0.0)
    lw_up_ow0 = lw_emit_ow0 + (1.0 - EMISSIVITY_OCEAN) * lw_down
    g_down_ow0 = sw_abs_ow + lw_down - lw_up_ow0 - shf_ow0 - lhf_ow0 - C.L_F0 * precip_snow

    # 3-layer Bitz & Lipscomb (1999) brine-enthalpy sea ice
    if t_seaice_layers is not None:
        tl0 = t_seaice_layers[0]
        tl1 = t_seaice_layers[1]
        tl2 = t_seaice_layers[2]
    else:
        tl0 = t_seaice
        tl1 = t_seaice
        tl2 = t_seaice

    h_ice_eff = torch.clamp(m_seaice / (C.RHO_SEAICE * torch.clamp(f_ice, min=0.05)), min=0.05)
    h_lay = h_ice_eff / 3.0
    swe_on_ice = torch.clamp(swe_seaice, min=0.0) / torch.clamp(f_ice, min=1.0e-3)
    h_sn_ice = swe_on_ice / RHO_SNOWPACK
    k_top = 1.0 / (0.5 * h_lay / C.K_THERM_SEAICE + h_sn_ice / C.K_THERM_SNOW)
    k_int = C.K_THERM_SEAICE / h_lay
    k_bot = C.K_THERM_SEAICE / (0.5 * h_lay)

    shf_si0 = rho_sfc * cp_air * ga_h_o * (t_seaice - t_air_sfc)
    subl_si0 = rho_sfc * ga_q_o * (qsat_si - qv_1)
    t_si_3 = t_seaice * t_seaice * t_seaice
    lw_up_si0 = EMISSIVITY_OCEAN * C.STEFAN_BOLTZMANN * (t_si_3 * t_seaice) + (1.0 - EMISSIVITY_OCEAN) * lw_down
    dqsi_dT = qsat_si * (21.8745584 * (C.T_FREEZE - 7.66)) / (torch.clamp(t_seaice, min=180.0) - 7.66) ** 2
    lambda_atm = torch.clamp(
        rho_sfc * cp_air * ga_h_o
        + C.L_S0 * rho_sfc * ga_q_o * dqsi_dT
        + 4.0 * EMISSIVITY_OCEAN * C.STEFAN_BOLTZMANN * t_si_3,
        min=1.0e-3,
    )
    denom_si = lambda_atm + k_top

    f_sn_ice = torch.tanh(swe_on_ice / 15.0)
    if bc_snow is not None or dust_snow is not None:
        bc_m = torch.clamp(bc_snow, min=0.0) if bc_snow is not None else torch.zeros_like(mu0)
        du_m = torch.clamp(dust_snow, min=0.0) if dust_snow is not None else torch.zeros_like(mu0)
        imp_mult = 1.0 - _compute_snicar_darkening_frac(bc_m, du_m)
    else:
        imp_mult = 1.0
    pond_cap = 0.12 * (0.15 + 0.85 * torch.clamp((f_ice - 0.35) / 0.50, 0.0, 1.0))
    fp0 = torch.minimum(torch.clamp(f_pond, min=0.0), pond_cap) if f_pond is not None else torch.zeros_like(f_sn_ice)
    w_wet_sn = torch.clamp((t_seaice - (C.T_FREEZE - 1.5)) / 1.5, 0.0, 1.0)
    alb_sn_v_ice = ALB_SNOW_VIS_NEW - 0.12 * w_wet_sn
    alb_sn_n_ice = ALB_SNOW_NIR_NEW - 0.15 * w_wet_sn
    w_melt_si = torch.clamp((t_seaice - (C.T_FREEZE - 2.0)) / 2.0, 0.0, 1.0)
    fp_eff = fp0 * w_melt_si
    alb_si_v_eff = ALB_SEAICE_COLD_VIS + w_melt_si * (ALB_SEAICE_VIS - ALB_SEAICE_COLD_VIS)
    alb_si_n_eff = ALB_SEAICE_COLD_NIR + w_melt_si * (ALB_SEAICE_NIR - ALB_SEAICE_COLD_NIR)
    bare_vis = (1.0 - fp_eff) * alb_si_v_eff + fp_eff * ALB_POND_VIS
    bare_nir = (1.0 - fp_eff) * alb_si_n_eff + fp_eff * ALB_POND_NIR
    ice_vis = ((1.0 - f_sn_ice) * bare_vis + f_sn_ice * alb_sn_v_ice) * imp_mult
    ice_nir = (1.0 - f_sn_ice) * bare_nir + f_sn_ice * alb_sn_n_ice
    sw_abs_si = (sw1_dir_down + sw1_dif_down) * (1.0 - ice_vis) + (sw2_dir_down + sw2_dif_down) * (1.0 - ice_nir)

    res_atm = sw_abs_si + lw_down - lw_up_si0 - shf_si0 - C.L_S0 * subl_si0
    k_sfc0 = (lambda_atm * k_top) / denom_si
    t_eq0 = torch.clamp(t_seaice + torch.clamp(res_atm / lambda_atm, -30.0, 30.0), min=140.0, max=320.0)

    inv_dt = 1.0 / max(float(dt), 1.0)
    mu_s_lf = 0.054 * 4.0 * C.L_F0
    db0 = torch.clamp(C.T_FREEZE - torch.minimum(tl0, torch.full_like(tl0, C.T_FREEZE - 0.5)), min=0.5)
    db1 = torch.clamp(C.T_FREEZE - torch.minimum(tl1, torch.full_like(tl1, C.T_FREEZE - 0.5)), min=0.5)
    db2 = torch.clamp(C.T_FREEZE - torch.minimum(tl2, torch.full_like(tl2, C.T_FREEZE - 0.5)), min=0.5)
    c0_e = (h_lay * inv_dt) * C.RHO_SEAICE * (CP_ICE_SOLID + mu_s_lf / (db0 * db0))
    c1_e = (h_lay * inv_dt) * C.RHO_SEAICE * (CP_ICE_SOLID + mu_s_lf / (db1 * db1))
    c2_e = (h_lay * inv_dt) * C.RHO_SEAICE * (CP_ICE_SOLID + mu_s_lf / (db2 * db2))

    a0 = c0_e + k_sfc0 + k_int
    b0 = -k_int
    r0 = c0_e * tl0 + k_sfc0 * t_eq0
    a1 = c1_e + 2.0 * k_int
    r1 = c1_e * tl1
    a2 = c2_e + k_int + k_bot
    r2 = c2_e * tl2 + k_bot * t_frz_s

    w1 = (-k_int) / a0
    a1p = a1 - w1 * b0
    r1p = r1 - w1 * r0
    w2 = (-k_int) / a1p
    a2p = a2 - w2 * (-k_int)
    r2p = r2 - w2 * r1p

    tl2_raw = r2p / a2p
    tl1_raw = (r1p - (-k_int) * tl2_raw) / a1p
    tl0_raw = (r0 - b0 * tl1_raw) / a0

    t_si_raw = torch.clamp((res_atm + lambda_atm * t_seaice + k_top * tl0_raw) / denom_si, min=170.0, max=310.0)
    si_melt_excess = torch.clamp(t_si_raw - C.T_FREEZE, min=0.0)
    has_ice_mask = f_ice > 1.0e-4
    t_si_new = torch.where(has_ice_mask, t_si_raw - si_melt_excess, t_frz_s)
    # Route clamped internal 3-layer sea-ice heat above T_FREEZE into melt energy (HIGH-S7).
    tl0_exc = torch.clamp(tl0_raw - C.T_FREEZE, min=0.0)
    tl1_exc = torch.clamp(tl1_raw - C.T_FREEZE, min=0.0)
    tl2_exc = torch.clamp(tl2_raw - C.T_FREEZE, min=0.0)
    q_int_melt = torch.where(
        has_ice_mask,
        f_ice * (C.CP_ICE_SOLID if hasattr(C, "CP_ICE_SOLID") else CP_ICE_SOLID) * (m_seaice / 3.0) * (tl0_exc + tl1_exc + tl2_exc),
        torch.zeros_like(tl0_exc),
    )
    tl0_new = torch.where(has_ice_mask, torch.clamp(tl0_raw, min=170.0, max=C.T_FREEZE), t_frz_s)
    tl1_new = torch.where(has_ice_mask, torch.clamp(tl1_raw, min=170.0, max=C.T_FREEZE), t_frz_s)
    tl2_new = torch.where(has_ice_mask, torch.clamp(tl2_raw, min=170.0, max=C.T_FREEZE), t_frz_s)
    t_si_layers_new = torch.stack([tl0_new, tl1_new, tl2_new], dim=0)
    dt_si = t_si_new - t_seaice

    shf_si = shf_si0 + rho_sfc * cp_air * ga_h_o * dt_si
    subl_si_raw = subl_si0 + rho_sfc * ga_q_o * dqsi_dT * dt_si
    subl_si_cap = (swe_seaice + m_seaice) / torch.clamp(f_ice * dt, min=1.0) + precip_snow
    subl_si = torch.where(has_ice_mask, torch.minimum(subl_si_raw, subl_si_cap), subl_si_raw)
    lhf_si = C.L_S0 * subl_si
    g_oi_up = torch.where(has_ice_mask, k_bot * (t_frz_s - tl2_new), torch.zeros_like(tl2_new))

    swe_si_raw = swe_seaice + f_ice * dt * (precip_snow - subl_si)
    dm_si_subl_ex = torch.clamp(-swe_si_raw, min=0.0)
    swe_si_mid = torch.clamp(swe_si_raw, min=0.0)
    m_si_avail = torch.clamp(m_seaice - dm_si_subl_ex, min=0.0)
    q_top_melt = f_ice * si_melt_excess * denom_si
    q_melt_tot = q_top_melt * dt + q_int_melt
    sn_si_melt = torch.minimum(q_melt_tot / C.L_F0, swe_si_mid)
    swe_si_next = swe_si_mid - sn_si_melt
    q_rem_melt = torch.clamp(q_melt_tot - C.L_F0 * sn_si_melt, min=0.0)

    cw_ml = C.RHO_SEAWATER * C.CP_SEAWATER * h_ocean_ml
    # AOBA Formulation Eq. (9.1b): semi-implicit open-water mixed-layer flux coupling
    dt_ml_flux = (dt * ((1.0 - f_ice) * g_down_ow0 - f_ice * g_oi_up)) / (
        cw_ml + dt * (1.0 - f_ice) * lambda_ow
    )
    t_ml_prov, comp1 = _kahan_add(t_ocean_ml, dt_ml_flux, t_ocean_ml_comp)

    # Strict thermodynamic supercooling freezing only (no above-freezing frazil nucleation).
    e_freeze = cw_ml * torch.clamp(t_frz_s - t_ml_prov, min=0.0)
    dt_ml_pos = torch.clamp(t_ml_prov - t_frz_s, min=0.0)
    # McPhee (1992) turbulent ocean-ice basal heat exchange without ad-hoc shielding or salinity cliff.
    if u_star_ocean is not None:
        u_star_ocn = torch.clamp(
            u_star_ocean * torch.sqrt(torch.clamp(rho_sfc, min=0.1) / C.RHO_SEAWATER),
            min=0.003,
            max=0.030,
        )
    else:
        u_star_ocn = torch.full_like(dt_ml_pos, 0.004)
    e_basal_cap = float(dt) * f_ice * C.RHO_SEAWATER * C.CP_SEAWATER * C_H_ICE_OCN * u_star_ocn * dt_ml_pos
    e_basal_melt = torch.minimum(cw_ml * dt_ml_pos, e_basal_cap)
    m_freeze = e_freeze / C.L_F0
    m_melt = torch.minimum((e_basal_melt + q_rem_melt) / C.L_F0, m_si_avail + m_freeze)
    m_si_next = torch.clamp(m_si_avail + m_freeze - m_melt, min=0.0)

    # Archimedes snow-ice flooding (Leppäranta, 1983; Bitz & Lipscomb, 1999)
    rho_sn_fl = 330.0
    excess_sn = torch.where(
        has_ice_mask,
        torch.clamp(swe_si_next - ((C.RHO_SEAWATER - C.RHO_SEAICE) / C.RHO_SEAICE) * m_si_next, min=0.0),
        torch.zeros_like(swe_si_next),
    )
    dm_sn_fl = torch.minimum(swe_si_next, (rho_sn_fl / (C.RHO_SEAWATER - C.RHO_SEAICE + rho_sn_fl)) * excess_sn)
    dm_sw_fl = ((C.RHO_SEAICE - rho_sn_fl) / rho_sn_fl) * dm_sn_fl
    swe_si_next = torch.clamp(swe_si_next - dm_sn_fl, min=0.0)
    m_si_next = m_si_next + dm_sn_fl + dm_sw_fl
    need_swe_ow_melt = (m_si_next <= 1.0e-6) & (swe_si_next > 0.0)
    swe_melt_ow = torch.where(need_swe_ow_melt, swe_si_next, torch.zeros_like(swe_si_next))
    swe_si_next = torch.where(need_swe_ow_melt, torch.zeros_like(swe_si_next), swe_si_next)

    # Exact water+ice enthalpy closure: cw_ml * dt_ml_lat - L_f0 * (m_si_next + swe_si_next - m_seaice - swe_seaice) == q_rem_melt
    dt_ml_lat = (q_rem_melt + C.L_F0 * (m_freeze + dm_sw_fl - m_melt - swe_melt_ow)) / cw_ml
    t_ml_next, comp2 = _kahan_add(t_ml_prov, dt_ml_lat, comp1)
    # Preserve Kahan compensation during melting; only clear when pinned at freezing point.
    comp_final = torch.where((t_ml_prov <= t_frz_s) | (t_ml_next <= t_frz_s), torch.zeros_like(comp2), comp2)

    # Update open-water fluxes consistently with dt_ml_flux for exact atmosphere-ocean energy conservation
    shf_ow = shf_ow0 + dshf_dT * dt_ml_flux
    evap_ow = evap_ow0 + devap_dT * dt_ml_flux
    lhf_ow = C.L_V0 * evap_ow
    lw_emit_ow = torch.clamp(lw_emit_ow0 + dlw_dT * dt_ml_flux, min=0.0)

    shf_o = (1.0 - f_ice) * shf_ow + f_ice * shf_si
    evap_o = (1.0 - f_ice) * evap_ow + f_ice * subl_si
    lhf_o = (1.0 - f_ice) * lhf_ow + f_ice * lhf_si
    lw_emit_o = (1.0 - f_ice) * lw_emit_ow + f_ice * (
        EMISSIVITY_OCEAN * C.STEFAN_BOLTZMANN * ((t_si_new * t_si_new) ** 2)
    )
    res = (t_ml_next, comp_final, m_si_next, t_si_new, swe_si_next, shf_o, evap_o, lhf_o, lw_emit_o, t_si_layers_new)
    if return_f_pond:
        melt_ice_kg = (sn_si_melt + q_rem_melt / max(float(C.L_F0), 1.0)) / torch.clamp(f_ice, min=1.0e-3)
        df_melt = melt_ice_kg / 600.0
        tau_drain = torch.where(
            t_si_new < (C.T_FREEZE - 1.5),
            torch.full_like(fp0, 3.0 * 86400.0),
            torch.full_like(fp0, 6.0 * 86400.0),
        )
        drain_fac = torch.exp(-max(float(dt), 1.0) / tau_drain)
        f_pond_next = torch.where(
            m_si_next > 1.0e-6,
            torch.minimum(torch.clamp(fp0 * drain_fac + df_melt, min=0.0), pond_cap),
            torch.zeros_like(fp0),
        )
        res = res + (f_pond_next,)
    if return_subl:
        res = res + (f_ice * subl_si,)  # sublimation (frost if negative) on the ice share of the cell
    return res


# ---------------------------------------------------------------------------
# 5. Unified Land / Ice-Sheet / Ocean+Sea-Ice Time-Stepping Driver
# ---------------------------------------------------------------------------
def _surface_part_c_merge_core(
    is_terrestrial: torch.Tensor,
    is_land: torch.Tensor,
    is_ocean: torch.Tensor,
    t_soil_new: torch.Tensor,
    w_liq_new: torch.Tensor,
    w_ice_new: torch.Tensor,
    w_root_next: torch.Tensor,
    wc_next: torch.Tensor,
    t_skin_final: torch.Tensor,
    t_sun_final: torch.Tensor,
    t_sh_final: torch.Tensor,
    t_gnd_final: torch.Tensor,
    swe_next: torch.Tensor,
    swe_max_next: torch.Tensor,
    snow_age_next: torch.Tensor,
    t_ml_next: torch.Tensor,
    comp_final: torch.Tensor,
    comp0: torch.Tensor,
    m_si_next: torch.Tensor,
    t_si_new: torch.Tensor,
    swe_si_next: torch.Tensor,
    sfc_t_soil: torch.Tensor,
    sfc_w_liq_soil: torch.Tensor,
    sfc_w_ice_soil: torch.Tensor,
    sfc_w_root: torch.Tensor,
    sfc_t_canopy: torch.Tensor,
    sfc_t_ocean_ml: torch.Tensor,
    sfc_u_star_ocean: torch.Tensor,
    sfc_t_seaice: torch.Tensor,
    shf_o: torch.Tensor,
    shf_l: torch.Tensor,
    lhf_o: torch.Tensor,
    lhf_l: torch.Tensor,
    evap_o: torch.Tensor,
    evap_l: torch.Tensor,
    lw_emit_o: torch.Tensor,
    cm_ocn: torch.Tensor,
    cm_land: torch.Tensor,
    wind_ocn: torch.Tensor,
    wind_land: torch.Tensor,
    ustar_ocn: torch.Tensor,
    ustar_land: torch.Tensor,
    rho_sfc: torch.Tensor,
    cp_air: torch.Tensor,
    exner_s: torch.Tensor,
    theta_1: torch.Tensor,
    theta_v1: torch.Tensor,
    qv_1: torch.Tensor,
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    d_land: torch.Tensor,
    z0m_sea: torch.Tensor,
    z0m_terr: torch.Tensor,
    liq_runoff: torch.Tensor,
    glacier_runoff: torch.Tensor,
    two_leaf_gpp: torch.Tensor,
    two_leaf_resp: torch.Tensor,
    two_leaf_an: torch.Tensor,
    e_trans: torch.Tensor,
    a_sn: torch.Tensor,
    emiss_l: torch.Tensor,
    t_si_layers_new: torch.Tensor,
    sfc_t_seaice_layers: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Pure-tensor Part C state commit & merged flux diagnostics (CUDA-compilable)."""
    terr_2d = is_terrestrial.unsqueeze(0)
    t_soil_out = torch.where(terr_2d, t_soil_new, sfc_t_soil)
    w_liq_out = torch.where(terr_2d, w_liq_new, sfc_w_liq_soil)
    w_ice_out = torch.where(terr_2d, w_ice_new, sfc_w_ice_soil)
    w_root_out = torch.where(is_land, w_root_next, sfc_w_root)
    z0 = torch.zeros_like(wc_next)
    wc_out = torch.where(is_land, wc_next, z0)
    t_can_out = torch.where(is_terrestrial, t_skin_final, sfc_t_canopy)
    t_sun_out = torch.where(is_terrestrial, t_sun_final, t_can_out)
    t_sh_out = torch.where(is_terrestrial, t_sh_final, t_can_out)
    t_gnd_out = torch.where(is_terrestrial, t_gnd_final, t_can_out)
    swe_out = torch.where(is_terrestrial, swe_next, z0)
    swe_max_out = torch.where(is_terrestrial, swe_max_next, z0)
    snow_age_out = torch.where(is_terrestrial, snow_age_next, z0)

    t_ml_out = torch.where(is_ocean, t_ml_next, sfc_t_ocean_ml)
    comp_out = torch.where(is_ocean, comp_final, comp0)
    ustar_o_out = torch.where(is_ocean, ustar_ocn, sfc_u_star_ocean)
    m_si_out = torch.where(is_ocean, m_si_next, z0)
    t_si_out = torch.where(is_ocean, t_si_new, sfc_t_seaice)
    t_si_layers_out = torch.where(is_ocean.unsqueeze(0), t_si_layers_new, sfc_t_seaice_layers)
    swe_si_out = torch.where(is_ocean, swe_si_next, z0)

    shf = torch.where(is_ocean, shf_o, shf_l)
    lhf = torch.where(is_ocean, lhf_o, lhf_l)
    evap = torch.where(is_ocean, evap_o, evap_l)

    cm_all = torch.where(is_ocean, cm_ocn, cm_land)
    wind_all = torch.where(is_ocean, wind_ocn, wind_land)
    ustar_all = torch.where(is_ocean, ustar_ocn, ustar_land)
    tau_x = -rho_sfc * cm_all * wind_all * u_1
    tau_y = -rho_sfc * cm_all * wind_all * v_1

    w_th_sfc = shf / (rho_sfc * cp_air * exner_s)
    w_qv_sfc = evap / rho_sfc
    buoy_flux = (C.GRAVITY / theta_v1) * (w_th_sfc * (1.0 + C.ZVIR * qv_1) + C.ZVIR * theta_1 * w_qv_sfc)

    emiss = torch.where(is_ocean, torch.full_like(shf, EMISSIVITY_OCEAN), emiss_l)
    lw_emit_l = emiss_l * C.STEFAN_BOLTZMANN * ((t_skin_final * t_skin_final) ** 2)
    t_rad = torch.pow(torch.where(is_ocean, lw_emit_o, lw_emit_l) / (emiss * C.STEFAN_BOLTZMANN), 0.25)

    d_out = torch.where(is_ocean, z0, d_land)
    z0m_out = torch.where(is_ocean, z0m_sea, z0m_terr)
    runoff_tot = torch.where(is_terrestrial, liq_runoff + glacier_runoff, z0)
    runoff_glac = torch.where(is_terrestrial, glacier_runoff, z0)
    gpp_out = torch.where(is_land, two_leaf_gpp, z0)
    resp_out = torch.where(is_land, two_leaf_resp, z0)
    an_out = torch.where(is_land, two_leaf_an, z0)
    transp_out = torch.where(is_land, e_trans, z0)
    f_snow_land = torch.where(is_terrestrial, a_sn, z0)

    return (
        t_soil_out, w_liq_out, w_ice_out, w_root_out, wc_out,
        t_can_out, t_sun_out, t_sh_out, t_gnd_out, swe_out, swe_max_out, snow_age_out,
        t_ml_out, comp_out, ustar_o_out, m_si_out, t_si_out, swe_si_out,
        shf, lhf, evap, tau_x, tau_y, ustar_all, buoy_flux, emiss, t_rad,
        d_out, z0m_out, runoff_tot, runoff_glac, gpp_out, resp_out, an_out, transp_out, f_snow_land,
        t_si_layers_out,
    )


_BIO_SURFACE_READ_ATTRS: tuple[str, ...] = (
    "s_root_cap",
    "ema_dmax_days",
    "ema_pet_day",
    "chi_leaf",
    "ema_mu0_mid",
    "ema_vis_beam",
    "ema_vis_diff",
    "vcmax25_c3",
    "jmax25_c3",
    "r25_c3",
    "vcmax25_c4",
    "jmax25_c4",
    "vpmax25_c4",
    "r25_c4",
    "f_c4",
    "ema_temp_mid",
    "ema_temp_home",
)


def _slice_bio_for_surface(bio: BiosphereState, idx: torch.Tensor) -> BiosphereState:
    """Shallow-copy `BiosphereState`, gathering only the 17 fields read by `step_surface`."""
    d = dict(bio.__dict__)
    for attr in _BIO_SURFACE_READ_ATTRS:
        val = d.get(attr)
        if isinstance(val, torch.Tensor):
            d[attr] = val.index_select(0, idx)
    return BiosphereState(**d)


def _get_surface_partition_cache(
    sfc: SurfaceState,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return cached `(terr_idx, ocn_idx, is_land_t, is_ice_t, is_terr_t)` when terrestrial compaction pays off."""
    st = sfc.surf_type
    if st.ndim != 1:
        return None
    n_tot = int(st.numel())
    if n_tot < 1024:
        return None
    st_ver = int(getattr(sfc, "_surf_type_version", 0))
    key = (int(st.data_ptr()), st_ver, n_tot, str(st.device))
    cached = getattr(sfc, "_part_cache", None)
    if cached is not None and cached[0] == key:
        res_c = cached[1]
        if res_c is None or (isinstance(res_c[0], torch.Tensor) and res_c[0].device == st.device):
            return res_c
    is_ocean = st == SURF_OCEAN
    is_terr = ~is_ocean
    terr_idx = torch.nonzero(is_terr, as_tuple=False).squeeze(-1)
    n_terr = int(terr_idx.numel())
    if n_terr <= 0 or n_terr >= int(0.65 * n_tot):
        sfc._part_cache = (key, None)  # type: ignore[attr-defined]
        return None
    ocn_idx = torch.nonzero(is_ocean, as_tuple=False).squeeze(-1)
    st_t = st.index_select(0, terr_idx)
    is_land_t = st_t == SURF_LAND
    is_ice_t = st_t == SURF_ICESHEET
    is_terr_t = torch.ones_like(is_land_t)
    # One-time hygiene: ensure opposite-surface prognostic reservoirs are cleanly zeroed
    z_o = torch.zeros(int(ocn_idx.numel()), device=st.device, dtype=sfc.w_canopy.dtype)
    sfc.w_canopy.index_copy_(0, ocn_idx, z_o)
    sfc.swe_land.index_copy_(0, ocn_idx, z_o)
    sfc.swe_max_season.index_copy_(0, ocn_idx, z_o)
    sfc.snow_age.index_copy_(0, ocn_idx, z_o)
    z_t = torch.zeros(n_terr, device=st.device, dtype=sfc.m_seaice.dtype)
    sfc.m_seaice.index_copy_(0, terr_idx, z_t)
    sfc.swe_seaice.index_copy_(0, terr_idx, z_t)
    res = (terr_idx, ocn_idx, is_land_t, is_ice_t, is_terr_t)
    sfc._part_cache = (key, res)  # type: ignore[attr-defined]
    return res


def _land_pre_newton_consts() -> list[float]:
    """Assemble physical constant vector for `dispatch_surface_land_pre_newton_metal`."""
    theta_air = SOIL_POROSITY * (abs(PSI_SAT_SOIL) * 1.0e3 / PSI_AIR_MM) ** (1.0 / B_CLAPP_SOIL)
    theta_init = DSL_THETA_INIT_FRAC * SOIL_POROSITY
    phi_air = max(SOIL_POROSITY - theta_air, 1.0e-3)
    tau_soil = (phi_air ** 2) * (phi_air / SOIL_POROSITY) ** (3.0 / B_CLAPP_SOIL)
    return [
        float(C.P_REF), float(C.KAPPA_D), float(C.ZVIR), float(C.R_D),
        float(C.CP_D), float(C.CP_V), float(C.VON_KARMAN), float(C.GRAVITY),
        float(C.R_V), float(C.T_FREEZE), float(C.K_THERM_SNOW),
        float(ALB_SNOW_VIS_NEW), float(ALB_SNOW_VIS_OLD),
        float(ALB_SNOW_NIR_NEW), float(ALB_SNOW_NIR_OLD),
        float(SOIL_POROSITY), float(PSI_SAT_SOIL), float(B_CLAPP_SOIL),
        float(LEAF_SCAT_VIS), float(LEAF_SCAT_NIR),
        float(WC_MAX_PER_LAI), float(F_WET_MAX),
        float(DSL_DMAX_MM * 1.0e-3), float(theta_init),
        float(1.0 / max(theta_init - theta_air, 1.0e-3)), float(tau_soil),
        float(0.5 * SOIL_LAYER_DEPTHS[0]), float(KAPPA_DRY_SOIL),
        float(RHO_SNOWPACK), float(EMISSIVITY_LAND),
        float(KD_PRIME_PAR / math.sqrt(1.0 - LEAF_SCAT_VIS)),
        float(CROWN_LAI_MIN), float(CHI_LEAF_MIN), float(CHI_LEAF_MAX),
        float(SNICAR_BC_ABS_M2KG), float(SNICAR_DUST_ABS_M2KG),
    ]


def _land_post_newton_consts() -> list[float]:
    """Assemble physical constant vector for `dispatch_surface_land_post_newton_metal`."""
    return [
        float(EMISSIVITY_LAND), float(C.STEFAN_BOLTZMANN), float(C.T_FREEZE),
        float(C.L_V0), float(C.L_S0), float(C.L_F0), float(RHO_WATER),
        float(SOIL_LAYER_DEPTHS[0]), float(ALPHA_INTERCEPT_LIQ),
        float(SWE_GLACIER_MAX), float(TAU_SNOW_AGE),
    ]


def _step_surface_compacted(
    sfc: SurfaceState,
    terr_idx: torch.Tensor,
    ocn_idx: torch.Tensor,
    is_land_t: torch.Tensor,
    is_ice_t: torch.Tensor,
    is_terr_t: torch.Tensor,
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    z_ref_rel: torch.Tensor,
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    lw_down: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    mu0: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    alb_vis_dir: torch.Tensor,
    alb_vis_dif: torch.Tensor,
    alb_nir_dir: torch.Tensor,
    alb_nir_dif: torch.Tensor,
    h_exp: torch.Tensor,
    lai_exp: torch.Tensor,
    a_sn: torch.Tensor,
    f_ice: torch.Tensor,
    dynamic_icesheet_active: bool = False,
    want_land_water: bool = False,
) -> SurfaceFluxDiagnostics:
    """Bit-equivalent compacted `step_surface` running Part A strictly on terrestrial tiles (~29%) and Part B on ocean tiles."""
    dev = u_1.device
    dtype = u_1.dtype
    n_tot = int(u_1.numel())

    # Initialize optional warm-start fields once if absent
    if sfc.t_leaf_sun is None:
        sfc.t_leaf_sun = sfc.t_canopy.clone()
    if sfc.t_leaf_sh is None:
        sfc.t_leaf_sh = sfc.t_canopy.clone()
    if sfc.t_gnd_skin is None:
        sfc.t_gnd_skin = sfc.t_soil[0].clone()
    if sfc.t_ocean_ml_comp is None:
        sfc.t_ocean_ml_comp = torch.zeros_like(sfc.t_ocean_ml)
    if sfc.t_seaice_layers is None:
        sfc.t_seaice_layers = sfc.t_seaice.unsqueeze(0).expand(3, *sfc.t_seaice.shape).clone()
    if sfc.s_ocean_ml is None:
        sfc.s_ocean_ml = torch.full_like(sfc.t_ocean_ml, 34.7)
    if sfc.f_pond is None:
        sfc.f_pond = torch.zeros_like(sfc.m_seaice)
    if sfc.w_snow_canopy is None:
        sfc.w_snow_canopy = torch.zeros_like(sfc.w_canopy)
    if sfc.t_soil_deep is None:
        sfc.t_soil_deep = sfc.t_soil[-1].clone()
    if sfc.w_aquifer_mm is None:
        sfc.w_aquifer_mm = _default_aquifer_mm(sfc.surf_type, sfc.w_liq_soil, sfc.w_ice_soil, sfc.t_soil)
    if sfc.f_org_soil is None:
        sfc.f_org_soil = torch.zeros_like(sfc.t_soil)

    if can_use_cuda_graph(dev):
        bio_dict0 = sfc.bio.__dict__
        bio_keys: list[str] = []
        bio_tensors: list[torch.Tensor] = []
        for attr in _BIO_SURFACE_READ_ATTRS:
            val = bio_dict0.get(attr)
            if isinstance(val, torch.Tensor):
                bio_keys.append(attr)
                bio_tensors.append(val)
        n_bio = len(bio_keys)

        sfc_state_in = [
            sfc.t_soil, sfc.w_liq_soil, sfc.w_ice_soil, sfc.w_root, sfc.w_canopy,
            sfc.t_canopy, sfc.t_leaf_sun, sfc.t_leaf_sh, sfc.t_gnd_skin,
            sfc.swe_land, sfc.swe_max_season, sfc.snow_age,
            sfc.t_ocean_ml, sfc.t_ocean_ml_comp, sfc.h_ocean_ml, sfc.u_star_ocean,
            sfc.m_seaice, sfc.t_seaice, sfc.swe_seaice,
        ]
        forcing_in = [
            u_1, v_1, temp_1, qv_1, pres_1, pres_sfc, z_ref_rel,
            sw1_dir_down, sw1_dif_down, sw2_dir_down, sw2_dif_down, lw_down,
            precip_rain, precip_snow, mu0,
            alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif,
            h_exp, lai_exp, a_sn, f_ice,
        ]
        imp_keys: tuple[bool, bool] = (sfc.bc_snow is not None, sfc.dust_snow is not None)
        imp_tensors: list[torch.Tensor] = []
        if sfc.bc_snow is not None:
            imp_tensors.append(sfc.bc_snow)
        if sfc.dust_snow is not None:
            imp_tensors.append(sfc.dust_snow)
        lulcc_keys: tuple[bool, bool] = (sfc.f_crop is not None, sfc.f_pasture is not None)
        lulcc_tensors: list[torch.Tensor] = []
        if sfc.f_crop is not None:
            lulcc_tensors.append(sfc.f_crop)
        if sfc.f_pasture is not None:
            lulcc_tensors.append(sfc.f_pasture)
        has_tex_cg = (sfc.soil_sand is not None and sfc.soil_clay is not None)
        tex_tensors: list[torch.Tensor] = []
        if has_tex_cg:
            assert sfc.soil_sand is not None and sfc.soil_clay is not None
            tex_tensors.extend([sfc.soil_sand, sfc.soil_clay])
        _URBAN_CG_FIELDS: tuple[str, ...] = (
            "f_urban", "q_anthro_wm2", "urban_h_bld_m", "urban_h_over_w",
            "urban_lambda_p", "urban_gamma_imp", "urban_cool_roof_frac", "f_solar_pv",
        )
        urban_cg_keys = tuple(getattr(sfc, k, None) is not None for k in _URBAN_CG_FIELDS)
        urban_cg_tensors = [
            getattr(sfc, k) for k, present in zip(_URBAN_CG_FIELDS, urban_cg_keys) if present
        ]
        co2_buf = getattr(sfc, "_co2_ppmv_buf", None)
        if not (isinstance(co2_buf, torch.Tensor) and co2_buf.device == dev and co2_buf.dtype == dtype and int(co2_buf.numel()) == 1):
            co2_buf = torch.empty((1,), device=dev, dtype=dtype)
            sfc._co2_ppmv_buf = co2_buf  # type: ignore[attr-defined]
        if isinstance(co2_ppmv, torch.Tensor):
            co2_buf.copy_(co2_ppmv.reshape(1).to(device=dev, dtype=dtype))
        else:
            co2_buf.fill_(float(co2_ppmv))
        live_in = (
            sfc_state_in + forcing_in + bio_tensors + imp_tensors
            + [sfc.t_seaice_layers, sfc.s_ocean_ml, sfc.f_pond, sfc.w_snow_canopy, sfc.t_soil_deep, sfc.w_aquifer_mm, sfc.f_org_soil]
            + lulcc_tensors + tex_tensors + urban_cg_tensors + [co2_buf]
        )
        g_key = (
            "surface_compacted",
            n_tot,
            int(getattr(sfc, "_surf_type_version", 0)),
            int(terr_idx.data_ptr()),
            int(ocn_idx.data_ptr()),
            str(dev),
            str(dtype),
            tuple(bio_keys),
            imp_keys,
            lulcc_keys,
            has_tex_cg,
            urban_cg_keys,
            bool(dynamic_icesheet_active),
            bool(want_land_water),
            round(float(dt), 6),
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            # Build shallow view states pointing to graph static buffers (never mutates outer `sfc`)
            s_d = dict(sfc.__dict__)
            (
                s_d["t_soil"], s_d["w_liq_soil"], s_d["w_ice_soil"], s_d["w_root"], s_d["w_canopy"],
                s_d["t_canopy"], s_d["t_leaf_sun"], s_d["t_leaf_sh"], s_d["t_gnd_skin"],
                s_d["swe_land"], s_d["swe_max_season"], s_d["snow_age"],
                s_d["t_ocean_ml"], s_d["t_ocean_ml_comp"], s_d["h_ocean_ml"], s_d["u_star_ocean"],
                s_d["m_seaice"], s_d["t_seaice"], s_d["swe_seaice"],
            ) = inp[0:19]
            b_d = dict(bio_dict0)
            for bi, bk in enumerate(bio_keys):
                b_d[bk] = inp[42 + bi]
            s_d["bio"] = BiosphereState(**b_d)
            imp_idx = 42 + n_bio
            if imp_keys[0]:
                s_d["bc_snow"] = inp[imp_idx]
                imp_idx += 1
            if imp_keys[1]:
                s_d["dust_snow"] = inp[imp_idx]
                imp_idx += 1
            s_d["t_seaice_layers"] = inp[imp_idx]
            imp_idx += 1
            s_d["s_ocean_ml"] = inp[imp_idx]
            imp_idx += 1
            s_d["f_pond"] = inp[imp_idx]
            imp_idx += 1
            s_d["w_snow_canopy"] = inp[imp_idx]
            imp_idx += 1
            s_d["t_soil_deep"] = inp[imp_idx]
            imp_idx += 1
            s_d["w_aquifer_mm"] = inp[imp_idx]
            imp_idx += 1
            s_d["f_org_soil"] = inp[imp_idx]
            imp_idx += 1
            if lulcc_keys[0]:
                s_d["f_crop"] = inp[imp_idx]
                imp_idx += 1
            if lulcc_keys[1]:
                s_d["f_pasture"] = inp[imp_idx]
                imp_idx += 1
            if has_tex_cg:
                s_d["soil_sand"] = inp[imp_idx]
                s_d["soil_clay"] = inp[imp_idx + 1]
                imp_idx += 2
            for uk, present in zip(_URBAN_CG_FIELDS, urban_cg_keys):
                if present:
                    s_d[uk] = inp[imp_idx]
                    imp_idx += 1
            co2_in_t = inp[imp_idx]
            # Shallow clone mutable state tensors so graph replay starts cleanly from `inp`
            for mk in (
                "t_soil", "w_liq_soil", "w_ice_soil", "w_root", "w_canopy",
                "t_canopy", "t_leaf_sun", "t_leaf_sh", "t_gnd_skin",
                "swe_land", "swe_max_season", "snow_age",
                "t_ocean_ml", "t_ocean_ml_comp", "u_star_ocean",
                "m_seaice", "t_seaice", "swe_seaice", "t_seaice_layers", "f_pond",
                "w_snow_canopy", "t_soil_deep", "w_aquifer_mm",
            ):
                s_d[mk] = s_d[mk].clone()
            sfc_v = SurfaceState(**{k: v for k, v in s_d.items() if k in SurfaceState.__dataclass_fields__})
            diag_v = _step_surface_compacted_impl(
                sfc_v, terr_idx, ocn_idx, is_land_t, is_ice_t, is_terr_t,
                inp[19], inp[20], inp[21], inp[22], inp[23], inp[24], inp[25],
                inp[26], inp[27], inp[28], inp[29], inp[30],
                inp[31], inp[32], inp[33], co2_in_t, dt,
                inp[34], inp[35], inp[36], inp[37],
                inp[38], inp[39], inp[40], inp[41],
                dynamic_icesheet_active=dynamic_icesheet_active,
                want_land_water=want_land_water,
            )
            return [
                sfc_v.t_soil, sfc_v.w_liq_soil, sfc_v.w_ice_soil, sfc_v.w_root, sfc_v.w_canopy,
                sfc_v.t_canopy, sfc_v.t_leaf_sun, sfc_v.t_leaf_sh, sfc_v.t_gnd_skin,
                sfc_v.swe_land, sfc_v.swe_max_season, sfc_v.snow_age,
                sfc_v.t_ocean_ml, sfc_v.t_ocean_ml_comp, sfc_v.u_star_ocean,
                sfc_v.m_seaice, sfc_v.t_seaice, sfc_v.swe_seaice,
                diag_v.shf, diag_v.lhf, diag_v.evap, diag_v.tau_x, diag_v.tau_y,
                diag_v.u_star, diag_v.buoy_flux, diag_v.t_rad_sfc, diag_v.emiss_sfc,
                diag_v.d_disp, diag_v.z0m, diag_v.runoff_total, diag_v.runoff_ice,
                diag_v.gpp, diag_v.f_snow_land, diag_v.smb_ice_flux,
                diag_v.resp_leaf, diag_v.an_net, diag_v.transp, diag_v.runoff_sfc,
                sfc_v.t_seaice_layers, sfc_v.f_pond,
                sfc_v.w_snow_canopy, sfc_v.t_soil_deep, sfc_v.w_aquifer_mm,
            ] + ([diag_v.land_water] if diag_v.land_water is not None else [])

        out = run_cuda_graph_cached(g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=False)
        sfc.t_soil.copy_(out[0])
        sfc.w_liq_soil.copy_(out[1])
        sfc.w_ice_soil.copy_(out[2])
        sfc.w_root.copy_(out[3])
        sfc.w_canopy.copy_(out[4])
        sfc.t_canopy.copy_(out[5])
        sfc.t_leaf_sun.copy_(out[6])
        sfc.t_leaf_sh.copy_(out[7])
        sfc.t_gnd_skin.copy_(out[8])
        sfc.swe_land.copy_(out[9])
        sfc.swe_max_season.copy_(out[10])
        sfc.snow_age.copy_(out[11])
        sfc.t_ocean_ml.copy_(out[12])
        sfc.t_ocean_ml_comp.copy_(out[13])
        sfc.u_star_ocean.copy_(out[14])
        sfc.m_seaice.copy_(out[15])
        sfc.t_seaice.copy_(out[16])
        sfc.swe_seaice.copy_(out[17])
        sfc.t_seaice_layers.copy_(out[38])
        sfc.f_pond.copy_(out[39])
        sfc.w_snow_canopy.copy_(out[40])
        sfc.t_soil_deep.copy_(out[41])
        sfc.w_aquifer_mm.copy_(out[42])
        return SurfaceFluxDiagnostics(
            shf=out[18].clone(),
            lhf=out[19].clone(),
            evap=out[20].clone(),
            tau_x=out[21].clone(),
            tau_y=out[22].clone(),
            u_star=out[23].clone(),
            buoy_flux=out[24].clone(),
            alb_vis_dir=alb_vis_dir,
            alb_vis_dif=alb_vis_dif,
            alb_nir_dir=alb_nir_dir,
            alb_nir_dif=alb_nir_dif,
            t_rad_sfc=out[25].clone(),
            emiss_sfc=out[26].clone(),
            d_disp=out[27].clone(),
            z0m=out[28].clone(),
            runoff_total=out[29].clone(),
            runoff_ice=out[30].clone(),
            gpp=out[31].clone(),
            f_seaice=f_ice,
            f_snow_land=out[32].clone(),
            smb_ice_flux=out[33].clone(),
            resp_leaf=out[34].clone(),
            an_net=out[35].clone(),
            transp=out[36].clone(),
            runoff_sfc=out[37].clone(),
            land_water=out[43].clone() if want_land_water else None,
        )

    return _step_surface_compacted_impl(
        sfc, terr_idx, ocn_idx, is_land_t, is_ice_t, is_terr_t,
        u_1, v_1, temp_1, qv_1, pres_1, pres_sfc, z_ref_rel,
        sw1_dir_down, sw1_dif_down, sw2_dir_down, sw2_dif_down, lw_down,
        precip_rain, precip_snow, mu0, co2_ppmv, dt,
        alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif,
        h_exp, lai_exp, a_sn, f_ice,
        dynamic_icesheet_active=dynamic_icesheet_active,
        want_land_water=want_land_water,
    )


def _step_surface_compacted_impl(
    sfc: SurfaceState,
    terr_idx: torch.Tensor,
    ocn_idx: torch.Tensor,
    is_land_t: torch.Tensor,
    is_ice_t: torch.Tensor,
    is_terr_t: torch.Tensor,
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    z_ref_rel: torch.Tensor,
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    lw_down: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    mu0: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    alb_vis_dir: torch.Tensor,
    alb_vis_dif: torch.Tensor,
    alb_nir_dir: torch.Tensor,
    alb_nir_dif: torch.Tensor,
    h_exp: torch.Tensor,
    lai_exp: torch.Tensor,
    a_sn: torch.Tensor,
    f_ice: torch.Tensor,
    dynamic_icesheet_active: bool = False,
    want_land_water: bool = False,
) -> SurfaceFluxDiagnostics:
    """Core compacted terrestrial+ocean surface integration body (shared across CUDA Graph & MPS/CPU)."""
    dev = u_1.device
    dtype = u_1.dtype
    n_tot = int(u_1.numel())

    # =========================================================================
    # PART A: TERRESTRIAL TILES ONLY (`terr_idx`, ~29% of Earth tiles -> 3.4x speedup)
    # =========================================================================
    u_1_t = u_1.index_select(0, terr_idx)
    v_1_t = v_1.index_select(0, terr_idx)
    temp_1_t = temp_1.index_select(0, terr_idx)
    qv_1_t = qv_1.index_select(0, terr_idx)
    pres_1_t = pres_1.index_select(0, terr_idx)
    pres_sfc_t = pres_sfc.index_select(0, terr_idx)
    z_ref_t = z_ref_rel.index_select(0, terr_idx)
    sw1d_t = sw1_dir_down.index_select(0, terr_idx)
    sw1f_t = sw1_dif_down.index_select(0, terr_idx)
    sw2d_t = sw2_dir_down.index_select(0, terr_idx)
    sw2f_t = sw2_dif_down.index_select(0, terr_idx)
    lwd_t = lw_down.index_select(0, terr_idx)
    pr_t = precip_rain.index_select(0, terr_idx)
    ps_t = precip_snow.index_select(0, terr_idx)
    mu0_t = mu0.index_select(0, terr_idx)
    avd_t = alb_vis_dir.index_select(0, terr_idx)
    avf_t = alb_vis_dif.index_select(0, terr_idx)
    and_t = alb_nir_dir.index_select(0, terr_idx)
    anf_t = alb_nir_dif.index_select(0, terr_idx)
    h_exp_t = h_exp.index_select(0, terr_idx)
    lai_exp_t = lai_exp.index_select(0, terr_idx)
    a_sn_t = a_sn.index_select(0, terr_idx)

    t_soil_t = sfc.t_soil.index_select(1, terr_idx)
    w_liq_t = sfc.w_liq_soil.index_select(1, terr_idx)
    w_ice_t = sfc.w_ice_soil.index_select(1, terr_idx)
    w_can_t = sfc.w_canopy.index_select(0, terr_idx)
    t_can_t = sfc.t_canopy.index_select(0, terr_idx)
    t_sun_t0 = sfc.t_leaf_sun.index_select(0, terr_idx)
    t_sh_t0 = sfc.t_leaf_sh.index_select(0, terr_idx)
    t_gnd_t0 = sfc.t_gnd_skin.index_select(0, terr_idx)
    swe_t = sfc.swe_land.index_select(0, terr_idx)
    swe_max_t = sfc.swe_max_season.index_select(0, terr_idx)
    snow_age_t = sfc.snow_age.index_select(0, terr_idx)
    bio_t = _slice_bio_for_surface(sfc.bio, terr_idx)
    f_org_t = sfc.f_org_soil.index_select(1, terr_idx) if getattr(sfc, "f_org_soil", None) is not None and sfc.f_org_soil is not None else None
    has_tex_t = sfc.soil_sand is not None and sfc.soil_clay is not None
    sand_t = sfc.soil_sand.index_select(1, terr_idx) if has_tex_t and sfc.soil_sand is not None else None
    clay_t = sfc.soil_clay.index_select(1, terr_idx) if has_tex_t and sfc.soil_clay is not None else None

    w_avail_root_t, _, _ = compute_root_zone_weights_and_water(
        w_liq_t, bio_t.s_root_cap, f_org_soil=f_org_t, soil_sand=sand_t, soil_clay=clay_t,
    )
    water_stress_t = compute_optimal_soil_water_beta(w_avail_root_t, bio_t)

    vis_beam_t = C.PAR_FRAC_OF_SW1 * sw1d_t
    vis_diff_t = C.PAR_FRAC_OF_SW1 * sw1f_t
    alloc_2l_t = prepare_two_leaf_allocation(bio_t, vis_beam_t, vis_diff_t, mu0_t, lai_exp_t)
    l_sun_t = alloc_2l_t.inst_rad.l_sun
    l_sh_t = alloc_2l_t.inst_rad.l_sh
    k_db_t = alloc_2l_t.inst_rad.k_db
    kd_par_t = (
        alloc_2l_t.inst_rad.kd_prime
        if alloc_2l_t.inst_rad.kd_prime is not None
        else torch.full_like(k_db_t, 0.78 * math.sqrt(1.0 - LEAF_SCAT_VIS))
    )
    chi_leaf_t = bio_t.chi_leaf if bio_t.chi_leaf is not None else torch.zeros_like(lai_exp_t)

    t_soil0_t = t_soil_t[0]
    bc_snow_t = sfc.bc_snow.index_select(0, terr_idx) if sfc.bc_snow is not None else None
    dust_snow_t = sfc.dust_snow.index_select(0, terr_idx) if sfc.dust_snow is not None else None
    inv_dt_s = 1.0 / max(float(dt), 1.0)
    use_gpu_land_eb = can_use_elem_metal(t_sun_t0)
    if use_gpu_land_eb:
        pre_consts = _land_pre_newton_consts()
        (
            sw_abs_t, exner_s_t, theta_1_t, theta_v1_t, rho_sfc_t, cp_air_t,
            d_land_t, z0m_terr_t, z0h_terr_t, rsl_depth_t, f_veg_rad_t,
            f_sun_area_t, f_sh_area_t, sw_abs_sun_t, sw_abs_sh_t, sw_abs_gnd_t,
            wc_cap_t, f_wet_t, h_soil_base_t, r_soil_t, g_cond_coeff_t,
            beta_rsl_t, alpha_u_half_t, t_air_sfc_t, lw_refl_c_t, lw_emit_c_coef_t,
            c_sun_dt_t, c_sh_dt_t, flags_pb_f, flags_jac_f,
        ) = dispatch_surface_land_pre_newton_metal(
            sw1_dir_down=sw1d_t, sw1_dif_down=sw1f_t, sw2_dir_down=sw2d_t, sw2_dif_down=sw2f_t,
            alb_vis_dir=avd_t, alb_vis_dif=avf_t, alb_nir_dir=and_t, alb_nir_dif=anf_t,
            h_exp=h_exp_t, lai_exp=lai_exp_t, a_sn=a_sn_t,
            temp_1=temp_1_t, qv_1=qv_1_t, pres_1=pres_1_t, pres_sfc=pres_sfc_t, mu0=mu0_t,
            l_sun=l_sun_t, l_sh=l_sh_t, k_db_inst=k_db_t, kd_par_inst=kd_par_t,
            chi_leaf=bio_t.chi_leaf, snow_age=snow_age_t,
            w_liq_soil0=w_liq_t[0], w_ice_soil0=w_ice_t[0], t_soil0=t_soil0_t,
            w_canopy=w_can_t, swe_land=swe_t, consts=pre_consts, inv_dt_s=inv_dt_s,
            is_ice=is_ice_t, bc_snow=bc_snow_t, dust_snow=dust_snow_t,
            soil_sand_top=sand_t[0] if sand_t is not None else None,
            soil_clay_top=clay_t[0] if clay_t is not None else None,
            f_org_top=f_org_t[0] if f_org_t is not None else None,
        )
        has_veg_t = lai_exp_t >= 0.01
        has_sun_t = has_veg_t & (l_sun_t > 1.0e-4)
        has_sh_t = has_veg_t & (l_sh_t > 1.0e-4)
    else:
        pre_land_fn = maybe_cuda_compile(_surface_land_pre_newton_core, device=dev)
        (
            sw_abs_t, exner_s_t, theta_1_t, theta_v1_t, rho_sfc_t, cp_air_t,
            d_land_t, z0m_terr_t, z0h_terr_t, rsl_depth_t, has_veg_t, f_veg_rad_t,
            has_sun_t, has_sh_t, f_sun_area_t, f_sh_area_t,
            sw_abs_sun_t, sw_abs_sh_t, sw_abs_gnd_t, wc_cap_t, f_wet_t,
            h_soil_base_t, r_soil_t, g_cond_coeff_t, beta_rsl_t, alpha_u_half_t,
            t_air_sfc_t, has_snow_t, lw_refl_c_t, lw_emit_c_coef_t,
        ) = pre_land_fn(
            sw1d_t, sw1f_t, sw2d_t, sw2f_t,
            avd_t, avf_t, and_t, anf_t,
            h_exp_t, lai_exp_t, a_sn_t, temp_1_t, qv_1_t, pres_1_t, pres_sfc_t, mu0_t,
            l_sun_t, l_sh_t, k_db_t, kd_par_t, chi_leaf_t, snow_age_t, w_liq_t[0],
            w_ice_t[0], t_soil0_t, w_can_t, swe_t,
            is_ice=is_ice_t, bc_snow=bc_snow_t, dust_snow=dust_snow_t,
            soil_sand_top=sand_t[0] if sand_t is not None else None,
            soil_clay_top=clay_t[0] if clay_t is not None else None,
            f_org_top=f_org_t[0] if f_org_t is not None else None,
        )
        # Emergent biomass + canopy-airspace thermal inertia C_can(LAI, h_c) [J m^-2 K^-1]
        # (AOBA Formulation Eq. 7.35; Swenson et al., 2019; Bonan, 2019)
        c_can_tot_t = torch.where(has_veg_t, 4200.0 * lai_exp_t + 5500.0 * h_exp_t, torch.zeros_like(lai_exp_t))
        c_sun_dt_t = torch.where(has_sun_t, f_sun_area_t * c_can_tot_t * inv_dt_s, torch.zeros_like(c_can_tot_t))
        c_sh_dt_t = torch.where(has_sh_t, f_sh_area_t * c_can_tot_t * inv_dt_s, torch.zeros_like(c_can_tot_t))

    if sfc.f_crop is not None or sfc.f_pasture is not None:
        fc_t = torch.clamp(sfc.f_crop.index_select(0, terr_idx), 0.0, 1.0) if sfc.f_crop is not None else torch.zeros_like(z0m_terr_t)
        fp_t = torch.clamp(sfc.f_pasture.index_select(0, terr_idx), 0.0, 1.0) if sfc.f_pasture is not None else torch.zeros_like(z0m_terr_t)
        fp_t = torch.minimum(fp_t, torch.clamp(1.0 - fc_t, min=0.0))
        fnat_t = torch.clamp(1.0 - fc_t - fp_t, min=0.0)
        z0m_man_t = fnat_t * z0m_terr_t + fc_t * torch.clamp(z0m_terr_t, max=0.12) + fp_t * torch.clamp(z0m_terr_t, max=0.06)
        z0m_terr_t = torch.where(is_land_t, z0m_man_t, z0m_terr_t)
        z0h_terr_t = torch.where(
            has_veg_t,
            (1.0 - f_veg_rad_t) * (0.135335 * z0m_terr_t) + f_veg_rad_t * z0m_terr_t,
            0.135335 * z0m_terr_t,
        )

    f_built_t: torch.Tensor | None = None
    if getattr(sfc, "f_urban", None) is not None and sfc.f_urban is not None:
        from aoba.urban_canopy import compute_macdonald_kanda_roughness

        fu_t = torch.clamp(sfc.f_urban.index_select(0, terr_idx), 0.0, 1.0) * is_land_t.to(dtype)
        gi_t = (
            torch.clamp(sfc.urban_gamma_imp.index_select(0, terr_idx), 0.0, 1.0)
            if getattr(sfc, "urban_gamma_imp", None) is not None and sfc.urban_gamma_imp is not None
            else torch.full_like(fu_t, 0.72)
        )
        f_built_t = fu_t * gi_t
        hb_t = (
            sfc.urban_h_bld_m.index_select(0, terr_idx)
            if getattr(sfc, "urban_h_bld_m", None) is not None and sfc.urban_h_bld_m is not None
            else torch.full_like(fu_t, 14.0)
        )
        hw_t = (
            sfc.urban_h_over_w.index_select(0, terr_idx)
            if getattr(sfc, "urban_h_over_w", None) is not None and sfc.urban_h_over_w is not None
            else torch.full_like(fu_t, 1.1)
        )
        lp_t = (
            sfc.urban_lambda_p.index_select(0, terr_idx)
            if getattr(sfc, "urban_lambda_p", None) is not None and sfc.urban_lambda_p is not None
            else torch.full_like(fu_t, 0.42)
        )
        lf_t = torch.clamp(0.55 * hw_t * (1.0 - lp_t), 0.05, 1.5)
        u_ref_t = torch.clamp(torch.sqrt(u_1_t * u_1_t + v_1_t * v_1_t) * 0.08, min=0.05, max=2.5)
        z0m_u, z0h_u, d_u = compute_macdonald_kanda_roughness(hb_t, lp_t, lf_t, u_ref_t)
        omf_b = 1.0 - f_built_t
        z0m_terr_t = omf_b * z0m_terr_t + f_built_t * z0m_u
        z0h_terr_t = omf_b * z0h_terr_t + f_built_t * z0h_u
        d_land_t = omf_b * d_land_t + f_built_t * d_u

    t_gnd_cur = torch.where(has_veg_t, t_gnd_t0, t_can_t)
    t_sun_cur = t_sun_t0
    t_sh_cur = t_sh_t0

    n_eb_iter = max(int(LAND_EB_ITERATIONS), 1)
    prev_dt_sun = torch.zeros_like(t_sun_cur)
    prev_dt_sh = torch.zeros_like(t_sh_cur)
    prev_dt_gnd = torch.zeros_like(t_gnd_cur)
    if use_gpu_land_eb:
        n_terr_len = int(t_sun_cur.numel())
        pb_const = torch.stack([
            pres_sfc_t, beta_rsl_t, alpha_u_half_t, lai_exp_t, k_db_t, h_exp_t,
            z0m_terr_t, f_veg_rad_t, f_sun_area_t, f_sh_area_t, flags_pb_f,
        ], dim=0).contiguous()
        jac_const = torch.stack([
            t_soil0_t, t_air_sfc_t, qv_1_t, r_soil_t, h_soil_base_t, a_sn_t,
            f_wet_t, w_can_t, rho_sfc_t, cp_air_t, f_veg_rad_t, f_sun_area_t,
            f_sh_area_t, lw_refl_c_t, lw_emit_c_coef_t, sw_abs_sun_t, sw_abs_sh_t,
            sw_abs_gnd_t, lwd_t, g_cond_coeff_t, flags_jac_f,
            t_sun_t0, t_sh_t0, c_sun_dt_t, c_sh_dt_t,
        ], dim=0).contiguous()
        pb_out = torch.empty((13, n_terr_len), device=dev, dtype=dtype)
        jac_out = torch.empty((33, n_terr_len), device=dev, dtype=dtype)
    else:
        pre_bio_fn = maybe_cuda_compile(_surface_land_newton_pre_bio_core, device=dev)
        jac_fn = maybe_cuda_compile(_land_newton_jacobian_core, device=dev)

    q_af = qv_1_t
    for _eb_it in range(n_eb_iter):
        t_eff_mo = torch.where(
            has_veg_t,
            f_veg_rad_t * (f_sun_area_t * t_sun_cur + f_sh_area_t * t_sh_cur) + (1.0 - f_veg_rad_t) * t_gnd_cur,
            t_gnd_cur,
        )
        qsat_mo, _ = qsat_mixed(t_eff_mo, pres_sfc_t)
        theta_vsfc_l = (t_eff_mo / exner_s_t) * (1.0 + C.ZVIR * qsat_mo)
        tr_land = compute_surface_transfer(
            u_1_t, v_1_t, theta_v1_t, theta_vsfc_l, z_ref_t,
            z0m_terr_t, z0h_terr_t, z0h_terr_t, rsl_depth=rsl_depth_t,
        )
        c_h_land_eff = _implicit_coupled_transfer(tr_land.c_h, tr_land.wind_eff, z_ref_t, dt)
        q_af_in = qv_1_t if _eb_it == 0 else q_af
        if use_gpu_land_eb:
            dispatch_surface_land_pre_bio_metal(
                t_sun_cur=t_sun_cur, t_sh_cur=t_sh_cur, t_gnd_cur=t_gnd_cur,
                q_af_in=q_af_in, c_h_land=c_h_land_eff, wind_eff_land=tr_land.wind_eff,
                u_star_land=tr_land.u_star, pb_const=pb_const, pb_out=pb_out,
            )
            gb_sun = pb_out[1]
            gb_sh = pb_out[2]
            vpd_sun_af = pb_out[11]
            vpd_sh_af = pb_out[12]
        else:
            (
                ga_land, gb_sun, gb_sh, r_d_uc,
                qsat_sun, dq_sun, qsat_sh, dq_sh, qsat_gnd, dq_gnd,
                q_af_vpd, vpd_sun_af, vpd_sh_af,
            ) = pre_bio_fn(
                t_sun_cur, t_sh_cur, t_gnd_cur, pres_sfc_t, q_af_in,
                c_h_land_eff, tr_land.wind_eff, tr_land.u_star,
                beta_rsl_t, alpha_u_half_t, lai_exp_t, k_db_t, h_exp_t, z0m_terr_t,
                has_veg_t, has_sun_t, has_sh_t, f_veg_rad_t, f_sun_area_t, f_sh_area_t,
            )
        two_leaf = compute_two_leaf_gas_exchange(
            bio_t, vis_beam_t, vis_diff_t, mu0_t, t_sun_cur, t_sh_cur, vpd_sun_af, vpd_sh_af,
            pres_sfc_t, co2_ppmv, lai_exp_t, water_stress_t,
            gbw_sun=torch.clamp(gb_sun, min=1.0e-4),
            gbw_sh=torch.clamp(gb_sh, min=1.0e-4),
            precomputed_alloc=alloc_2l_t,
        )
        if use_gpu_land_eb:
            is_last_eb = (_eb_it == n_eb_iter - 1)
            dispatch_surface_land_newton_jac_metal(
                jac_const=jac_const, pb_out=pb_out,
                t_sun_cur=t_sun_cur, t_sh_cur=t_sh_cur, t_gnd_cur=t_gnd_cur,
                gsw_sun=two_leaf.gsw_sun, gsw_sh=two_leaf.gsw_sh,
                prev_dt_sun=prev_dt_sun, prev_dt_sh=prev_dt_sh, prev_dt_gnd=prev_dt_gnd,
                jac_out=jac_out, dt=dt, eps_g=EMISSIVITY_LAND,
                apply_damping=(_eb_it > 0), write_full_diag=is_last_eb,
            )
            t_sun_new, t_sh_new, t_gnd_new, t_gnd_final = jac_out[0], jac_out[1], jac_out[2], jac_out[3]
            dt0, dt1, dt2 = jac_out[4], jac_out[5], jac_out[6]
            q_af = jac_out[9]
        else:
            (
                t_sun_new, t_sh_new, t_gnd_new, t_gnd_final, dt0, dt1, dt2, dt2_fin, q_melt_avail,
                q_af, wh_0, wh_1, wh_2, ww_0, ww_1, ww_2, gh_0, gh_1, gh_2, rho_cp,
                h_0, h_1, h_2, g_trans_sun, g_trans_sh, g_inter_sun, g_inter_sh,
                g_soil_snowfree, g_snow_subl, h_soil, dry_soil_cap, dhq_gnd_dT, j22_s,
            ) = jac_fn(
                t_sun_cur, t_sh_cur, t_gnd_cur, t_soil0_t, t_air_sfc_t, qv_1_t, q_af_vpd,
                qsat_sun, dq_sun, qsat_sh, dq_sh, qsat_gnd, dq_gnd,
                ga_land, gb_sun, gb_sh, two_leaf.gsw_sun, two_leaf.gsw_sh,
                r_d_uc, r_soil_t, h_soil_base_t, a_sn_t, f_wet_t, w_can_t,
                rho_sfc_t, cp_air_t, has_veg_t, has_sun_t, has_sh_t, has_snow_t,
                f_veg_rad_t, f_sun_area_t, f_sh_area_t, lw_refl_c_t, lw_emit_c_coef_t,
                sw_abs_sun_t, sw_abs_sh_t, sw_abs_gnd_t, lwd_t, g_cond_coeff_t,
                prev_dt_sun, prev_dt_sh, prev_dt_gnd, dt, (_eb_it > 0),
                t_sun_t0, t_sh_t0, c_sun_dt_t, c_sh_dt_t, is_ice=is_ice_t,
            )
        prev_dt_sun, prev_dt_sh, prev_dt_gnd = dt0, dt1, dt2
        if _eb_it < n_eb_iter - 1:
            t_sun_cur = torch.where(has_sun_t, t_sun_new, torch.where(has_sh_t, t_sh_new, t_gnd_final))
            t_sh_cur = torch.where(has_sh_t, t_sh_new, torch.where(has_sun_t, t_sun_new, t_gnd_final))
            t_gnd_cur = t_gnd_final
            if use_gpu_land_eb:
                # Clone views into jac_out before next iteration overwrites jac_out in-place
                t_gnd_cur = t_gnd_final.clone()
                prev_dt_sun = dt0.clone()
                prev_dt_sh = dt1.clone()
                prev_dt_gnd = dt2.clone()
                q_af = q_af.clone()

    if use_gpu_land_eb:
        flags_ti_f = (
            is_terr_t.to(dtype)
            + 2.0 * is_ice_t.to(dtype)
            + (4.0 if dynamic_icesheet_active else 0.0)
        )
        post_consts = _land_post_newton_consts()
        w_sn_can_t = (
            sfc.w_snow_canopy.index_select(0, terr_idx)
            if getattr(sfc, "w_snow_canopy", None) is not None and sfc.w_snow_canopy is not None
            else None
        )
        (
            t_sun_final, t_sh_final, t_skin_final, shf_l, lhf_l, evap_l,
            e_soil, e_trans, g_into_soil, wc_next, rain_thru, melt_tot,
            dew_ground, glacier_runoff, swe_next, smb_ice_land_t, swe_max_next, snow_age_next,
            emiss_l, w_sn_can_next,
        ) = dispatch_surface_land_post_newton_metal(
            pb_out=pb_out, jac_out=jac_out, jac_const=jac_const,
            t_sun_cur=t_sun_cur, t_sh_cur=t_sh_cur, sw_abs=sw_abs_t,
            lai_exp=lai_exp_t, wc_cap=wc_cap_t, w_avail_root=w_avail_root_t,
            s_root_cap=bio_t.s_root_cap, water_stress=water_stress_t,
            swe_land=swe_t, swe_max_season=swe_max_t, snow_age=snow_age_t,
            w_liq_soil0=w_liq_t[0], precip_rain=pr_t, precip_snow=ps_t,
            flags_ti=flags_ti_f, consts=post_consts, dt=dt,
            w_snow_canopy=w_sn_can_t,
        )
    else:
        w_sn_can_t = (
            sfc.w_snow_canopy.index_select(0, terr_idx)
            if getattr(sfc, "w_snow_canopy", None) is not None and sfc.w_snow_canopy is not None
            else None
        )
        post_land_fn = maybe_cuda_compile(_land_post_newton_core, device=dev)
        (
            t_sun_final, t_sh_final, t_skin_final, shf_l, lhf_l, evap_l,
            e_soil, e_trans, g_into_soil, wc_next, rain_thru, melt_tot,
            dew_ground, glacier_runoff, swe_next, smb_ice_land_t, swe_max_next, snow_age_next,
            emiss_l, w_sn_can_next,
        ) = post_land_fn(
            t_sun_cur, t_sh_cur, t_sun_new, t_sh_new, t_gnd_new, t_gnd_final, dt2_fin,
            q_melt_avail, q_af, wh_0, wh_1, wh_2, ww_0, ww_1, ww_2, gh_0, gh_1, gh_2,
            ga_land, rho_sfc_t, rho_cp, h_0, h_1, h_2, g_trans_sun, g_trans_sh,
            g_inter_sun, g_inter_sh, g_soil_snowfree, g_snow_subl, qsat_sun, dq_sun,
            qsat_sh, dq_sh, qsat_gnd, dq_gnd, h_soil, dry_soil_cap, dhq_gnd_dT, j22_s,
            qv_1_t, a_sn_t, has_veg_t, has_sun_t, has_sh_t, has_snow_t, is_terr_t, is_ice_t,
            f_veg_rad_t, f_sun_area_t, f_sh_area_t, lw_refl_c_t, sw_abs_t, lwd_t, lai_exp_t,
            wc_cap_t, w_can_t, w_avail_root_t, bio_t.s_root_cap, water_stress_t,
            swe_t, swe_max_t, snow_age_t, w_liq_t[0], t_soil0_t, pr_t, ps_t, dt,
            t_sun_t0, t_sh_t0, c_sun_dt_t, c_sh_dt_t,
            dynamic_icesheet_active=dynamic_icesheet_active,
            w_snow_canopy=w_sn_can_t, return_snow_canopy=True,
        )

    w_aq_t = sfc.w_aquifer_mm.index_select(0, terr_idx) if getattr(sfc, "w_aquifer_mm", None) is not None and sfc.w_aquifer_mm is not None else None
    t_deep_t = sfc.t_soil_deep.index_select(0, terr_idx) if getattr(sfc, "t_soil_deep", None) is not None and sfc.t_soil_deep is not None else None
    rain_thru_soil_t = rain_thru
    melt_tot_soil_t = melt_tot
    runoff_imp_t: torch.Tensor | None = None
    w_puddle_next_t: torch.Tensor | None = None
    w_puddle_comp_next_t: torch.Tensor | None = None
    if f_built_t is not None:
        from aoba.urban_canopy import step_urban_puddle_hydrology

        if sfc.w_urb_puddle is None:
            sfc.w_urb_puddle = torch.zeros_like(sfc.w_canopy)
        if sfc.w_urb_puddle_comp is None:
            sfc.w_urb_puddle_comp = torch.zeros_like(sfc.w_canopy)
        wp_t = sfc.w_urb_puddle.index_select(0, terr_idx)
        wpc_t = sfc.w_urb_puddle_comp.index_select(0, terr_idx)
        in_tot_t = torch.clamp(rain_thru + melt_tot, min=0.0)
        evap_pot_t = torch.clamp(evap_l, min=0.0)
        w_puddle_next_t, w_puddle_comp_next_t, evap_pud_t, runoff_imp_t = step_urban_puddle_hydrology(
            wp_t, wpc_t, f_built_t, in_tot_t, evap_pot_t, dt,
        )
        omf_b = 1.0 - f_built_t
        rain_thru_soil_t = rain_thru * omf_b
        melt_tot_soil_t = melt_tot * omf_b
        # Route impervious puddle evaporation cleanly without double counting soil evap
        lhf_l = lhf_l + evap_pud_t * C.L_V0
        evap_l = evap_l + evap_pud_t
        if getattr(sfc, "q_anthro_wm2", None) is not None and sfc.q_anthro_wm2 is not None:
            shf_l = shf_l + torch.clamp(sfc.q_anthro_wm2.index_select(0, terr_idx), min=0.0) * is_land_t.to(dtype)
    w_liq_hydro_t, sfc_runoff_t, sub_runoff_t, w_aq_next_t = step_multilayer_soil_hydrology(
        w_liq_t, w_ice_t, rain_thru_soil_t, melt_tot_soil_t, e_soil, e_trans, dew_ground,
        bio_t.s_root_cap, is_ice_t, dt,
        w_aquifer_mm=w_aq_t, f_org_soil=f_org_t, return_aquifer=True,
        soil_sand=sand_t, soil_clay=clay_t,
    )
    if runoff_imp_t is not None:
        sfc_runoff_t = sfc_runoff_t + runoff_imp_t
    liq_runoff_t = sfc_runoff_t + sub_runoff_t
    t_soil_new_t, w_liq_new_t, w_ice_new_t, t_deep_next_t = step_multilayer_soil_thermodynamics(
        t_soil_t, w_liq_hydro_t, w_ice_t, g_into_soil, dt,
        t_soil_deep=t_deep_t, f_org_soil=f_org_t, return_deep=True,
        soil_sand=sand_t, soil_clay=clay_t, f_built_urb=f_built_t,
    )
    w_root_next_t, _, _ = compute_root_zone_weights_and_water(
        w_liq_new_t, bio_t.s_root_cap, f_org_soil=f_org_t, soil_sand=sand_t, soil_clay=clay_t,
    )

    # =========================================================================
    # PART B: OCEAN + SEA ICE TILES ONLY (`ocn_idx`, ~71% of Earth tiles)
    # =========================================================================
    u_1_o = u_1.index_select(0, ocn_idx)
    v_1_o = v_1.index_select(0, ocn_idx)
    temp_1_o = temp_1.index_select(0, ocn_idx)
    qv_1_o = qv_1.index_select(0, ocn_idx)
    pres_1_o = pres_1.index_select(0, ocn_idx)
    pres_sfc_o = pres_sfc.index_select(0, ocn_idx)
    z_ref_o = z_ref_rel.index_select(0, ocn_idx)
    sw1d_o = sw1_dir_down.index_select(0, ocn_idx)
    sw1f_o = sw1_dif_down.index_select(0, ocn_idx)
    sw2d_o = sw2_dir_down.index_select(0, ocn_idx)
    sw2f_o = sw2_dif_down.index_select(0, ocn_idx)
    lwd_o = lw_down.index_select(0, ocn_idx)
    ps_o = precip_snow.index_select(0, ocn_idx)
    mu0_o = mu0.index_select(0, ocn_idx)
    f_ice_o = f_ice.index_select(0, ocn_idx)

    t_ml_o = sfc.t_ocean_ml.index_select(0, ocn_idx)
    comp0_o = sfc.t_ocean_ml_comp.index_select(0, ocn_idx)
    h_ml_o = sfc.h_ocean_ml.index_select(0, ocn_idx)
    u_star_o0 = sfc.u_star_ocean.index_select(0, ocn_idx)
    m_si_o = sfc.m_seaice.index_select(0, ocn_idx)
    t_si_o = sfc.t_seaice.index_select(0, ocn_idx)
    t_si_layers_o = (
        sfc.t_seaice_layers.index_select(1, ocn_idx)
        if sfc.t_seaice_layers is not None
        else t_si_o.unsqueeze(0).expand(3, -1)
    )
    swe_si_o = sfc.swe_seaice.index_select(0, ocn_idx)

    use_gpu_ocn = can_use_elem_metal(t_ml_o)
    if use_gpu_ocn:
        ocn_pre_consts = [
            float(C.P_REF), float(C.KAPPA_D), float(C.ZVIR), float(C.R_D),
            float(C.CP_D), float(C.CP_V), float(KINEMATIC_VISC_AIR), float(C.GRAVITY),
            float(C.E_TRIPLE), float(C.T_FREEZE), float(C.EPS_WATER),
        ]
        (
            exner_s_o, theta_1_o, theta_v1_o, rho_sfc_o, cp_air_o, t_air_sfc_o,
            z0m_sea_o, z0h_sea_o, z0q_sea_o, qsat_ow_o, qsat_si_o, theta_vsfc_o,
        ) = dispatch_surface_ocean_pre_transfer_metal(
            temp_1=temp_1_o, qv_1=qv_1_o, pres_1=pres_1_o, pres_sfc=pres_sfc_o,
            u_star_ocean=u_star_o0, f_ice=f_ice_o, t_ocean_ml=t_ml_o, t_seaice=t_si_o,
            consts=ocn_pre_consts,
        )
    else:
        exner_1_o = torch.pow(pres_1_o / C.P_REF, C.KAPPA_D)
        exner_s_o = torch.pow(pres_sfc_o / C.P_REF, C.KAPPA_D)
        theta_1_o = temp_1_o / exner_1_o
        theta_v1_o = theta_1_o * (1.0 + C.ZVIR * qv_1_o)
        rho_sfc_o = pres_sfc_o / (C.R_D * temp_1_o * (1.0 + C.ZVIR * qv_1_o))
        cp_air_o = C.CP_D + C.CP_V * qv_1_o
        t_air_sfc_o = theta_1_o * exner_s_o
        ocn_pre_fn = maybe_cuda_compile(_surface_ocean_pre_transfer_core, device=dev)
        z0m_sea_o, z0h_sea_o, z0q_sea_o, qsat_ow_o, qsat_si_o, theta_vsfc_o = ocn_pre_fn(
            u_star_o0, f_ice_o, t_ml_o, t_si_o, pres_sfc_o, exner_s_o,
        )
    tr_ocn = compute_surface_transfer(
        u_1_o, v_1_o, theta_v1_o, theta_vsfc_o, z_ref_o,
        z0m_sea_o, z0h_sea_o, z0q_sea_o, rsl_depth=None,
    )
    ga_h_o = _implicit_coupled_transfer(tr_ocn.c_h, tr_ocn.wind_eff, z_ref_o, dt) * tr_ocn.wind_eff
    ga_q_o = _implicit_coupled_transfer(tr_ocn.c_q, tr_ocn.wind_eff, z_ref_o, dt) * tr_ocn.wind_eff
    bc_snow_o = sfc.bc_snow.index_select(0, ocn_idx) if sfc.bc_snow is not None else None
    dust_snow_o = sfc.dust_snow.index_select(0, ocn_idx) if sfc.dust_snow is not None else None
    s_ml_o = sfc.s_ocean_ml.index_select(0, ocn_idx) if getattr(sfc, "s_ocean_ml", None) is not None and sfc.s_ocean_ml is not None else None
    fp_o = sfc.f_pond.index_select(0, ocn_idx) if getattr(sfc, "f_pond", None) is not None and sfc.f_pond is not None else None
    if use_gpu_ocn:
        ocn_res = (
            dispatch_surface_ocean_seaice_post_metal(
                t_ocean_ml=t_ml_o, t_ocean_ml_comp=comp0_o, h_ocean_ml=h_ml_o,
                m_seaice=m_si_o, t_seaice=t_si_o, swe_seaice=swe_si_o,
                f_ice=f_ice_o, qsat_ow=qsat_ow_o, qsat_si=qsat_si_o,
                ga_h_o=ga_h_o, ga_q_o=ga_q_o, rho_sfc=rho_sfc_o, cp_air=cp_air_o,
                t_air_sfc=t_air_sfc_o, qv_1=qv_1_o,
                sw1_dir_down=sw1d_o, sw1_dif_down=sw1f_o,
                sw2_dir_down=sw2d_o, sw2_dif_down=sw2f_o,
                lw_down=lwd_o, precip_snow=ps_o, mu0=mu0_o, dt=dt,
                emiss_ocn=EMISSIVITY_OCEAN, rho_snow=RHO_SNOWPACK,
                alb_si_v=ALB_SEAICE_VIS, alb_si_n=ALB_SEAICE_NIR,
                alb_sn_v=ALB_SNOW_VIS_NEW, alb_sn_n=ALB_SNOW_NIR_NEW,
                alb_si_cold_v=ALB_SEAICE_COLD_VIS, alb_si_cold_n=ALB_SEAICE_COLD_NIR,
                bc_snow=bc_snow_o, dust_snow=dust_snow_o,
                t_seaice_layers=t_si_layers_o,
                s_ocean_ml=s_ml_o, f_pond=fp_o, return_f_pond=True,
                u_star_ocean=tr_ocn.u_star, c_h_ice_ocn=C_H_ICE_OCN, cool_skin_max_k=COOL_SKIN_MAX_K,
                return_subl=want_land_water,
                snicar_bc_abs=float(SNICAR_BC_ABS_M2KG), snicar_dust_abs=float(SNICAR_DUST_ABS_M2KG),
            )
        )
    else:
        sw_abs_o = (
            sw1d_o * (1.0 - alb_vis_dir.index_select(0, ocn_idx))
            + sw1f_o * (1.0 - alb_vis_dif.index_select(0, ocn_idx))
            + sw2d_o * (1.0 - alb_nir_dir.index_select(0, ocn_idx))
            + sw2f_o * (1.0 - alb_nir_dif.index_select(0, ocn_idx))
        )
        ocn_post_fn = maybe_cuda_compile(_ocean_seaice_post_core, device=dev)
        ocn_res = ocn_post_fn(
            t_ml_o, comp0_o, h_ml_o, m_si_o, t_si_o, swe_si_o,
            f_ice_o, qsat_ow_o, qsat_si_o, ga_h_o, ga_q_o, rho_sfc_o, cp_air_o, t_air_sfc_o, qv_1_o,
            sw_abs_o, sw1d_o, sw1f_o, sw2d_o, sw2f_o, lwd_o, ps_o, mu0_o, dt,
            bc_snow=bc_snow_o, dust_snow=dust_snow_o,
            t_seaice_layers=t_si_layers_o,
            s_ocean_ml=s_ml_o, f_pond=fp_o, return_f_pond=True,
            u_star_ocean=tr_ocn.u_star, return_subl=want_land_water,
        )
    t_ml_next_o, comp_final_o, m_si_next_o, t_si_new_o, swe_si_next_o, shf_o, evap_o, lhf_o, lw_emit_o, t_si_layers_new_o, f_pond_new_o = ocn_res[:11]
    seaice_water_o = (
        seaice_water_planes(ocn_res[11], swe_si_o, f_ice_o, ps_o, t_si_new_o, dt) if want_land_water else None
    )

    # =========================================================================
    # PART C: COMMIT DISJOINT TERRESTRIAL & OCEAN UPDATES VIA FAST `index_copy_`
    # =========================================================================
    z_t = torch.zeros_like(t_skin_final)
    w_root_commit_t = torch.where(is_land_t, w_root_next_t, sfc.w_root.index_select(0, terr_idx))
    wc_commit_t = torch.where(is_land_t, wc_next, z_t)

    sfc.t_soil.index_copy_(1, terr_idx, t_soil_new_t)
    sfc.w_liq_soil.index_copy_(1, terr_idx, w_liq_new_t)
    sfc.w_ice_soil.index_copy_(1, terr_idx, w_ice_new_t)
    sfc.w_root.index_copy_(0, terr_idx, w_root_commit_t)
    sfc.w_canopy.index_copy_(0, terr_idx, wc_commit_t)
    sfc.t_canopy.index_copy_(0, terr_idx, t_skin_final)
    sfc.t_leaf_sun.index_copy_(0, terr_idx, t_sun_final)
    sfc.t_leaf_sh.index_copy_(0, terr_idx, t_sh_final)
    sfc.t_gnd_skin.index_copy_(0, terr_idx, t_gnd_final)
    sfc.swe_land.index_copy_(0, terr_idx, swe_next)
    sfc.swe_max_season.index_copy_(0, terr_idx, swe_max_next)
    sfc.snow_age.index_copy_(0, terr_idx, snow_age_next)

    sfc.t_ocean_ml.index_copy_(0, ocn_idx, t_ml_next_o)
    sfc.t_ocean_ml_comp.index_copy_(0, ocn_idx, comp_final_o)
    sfc.u_star_ocean.index_copy_(0, ocn_idx, tr_ocn.u_star)
    sfc.m_seaice.index_copy_(0, ocn_idx, m_si_next_o)
    sfc.t_seaice.index_copy_(0, ocn_idx, t_si_new_o)
    if sfc.t_seaice_layers is None:
        sfc.t_seaice_layers = sfc.t_seaice.unsqueeze(0).expand(3, *sfc.t_seaice.shape).clone()
    if sfc.s_ocean_ml is None:
        sfc.s_ocean_ml = torch.full_like(sfc.t_ocean_ml, 34.7)
    if sfc.f_pond is None:
        sfc.f_pond = torch.zeros_like(sfc.m_seaice)
    if sfc.w_snow_canopy is None:
        sfc.w_snow_canopy = torch.zeros_like(sfc.w_canopy)
    if sfc.t_soil_deep is None:
        sfc.t_soil_deep = sfc.t_soil[-1].clone()
    if sfc.w_aquifer_mm is None:
        sfc.w_aquifer_mm = _default_aquifer_mm(sfc.surf_type, sfc.w_liq_soil, sfc.w_ice_soil, sfc.t_soil)
    if sfc.f_org_soil is None:
        sfc.f_org_soil = torch.zeros_like(sfc.t_soil)
    sfc.w_snow_canopy.index_copy_(0, terr_idx, torch.where(is_land_t, w_sn_can_next, z_t))
    if w_puddle_next_t is not None and w_puddle_comp_next_t is not None:
        sfc.w_urb_puddle.index_copy_(0, terr_idx, torch.where(is_land_t, w_puddle_next_t, z_t))
        sfc.w_urb_puddle_comp.index_copy_(0, terr_idx, torch.where(is_land_t, w_puddle_comp_next_t, z_t))
    sfc.t_soil_deep.index_copy_(0, terr_idx, t_deep_next_t)
    sfc.w_aquifer_mm.index_copy_(0, terr_idx, torch.where(is_land_t, w_aq_next_t, z_t))
    sfc.t_seaice_layers.index_copy_(1, ocn_idx, t_si_layers_new_o)
    sfc.swe_seaice.index_copy_(0, ocn_idx, swe_si_next_o)
    sfc.f_pond.index_copy_(0, ocn_idx, f_pond_new_o)

    # Derived fluxes computed on disjoint compacted slices before scatter
    c_m_land_eff = _implicit_coupled_transfer(tr_land.c_m, tr_land.wind_eff, z_ref_t, dt)
    tau_x_t = -rho_sfc_t * c_m_land_eff * tr_land.wind_eff * u_1_t
    tau_y_t = -rho_sfc_t * c_m_land_eff * tr_land.wind_eff * v_1_t
    w_th_t = shf_l / (rho_sfc_t * cp_air_t * exner_s_t)
    w_qv_t = evap_l / rho_sfc_t
    buoy_t = (C.GRAVITY / theta_v1_t) * (w_th_t * (1.0 + C.ZVIR * qv_1_t) + C.ZVIR * theta_1_t * w_qv_t)
    t_rad_t = t_skin_final

    c_m_ocn_eff = _implicit_coupled_transfer(tr_ocn.c_m, tr_ocn.wind_eff, z_ref_o, dt)
    tau_x_o = -rho_sfc_o * c_m_ocn_eff * tr_ocn.wind_eff * u_1_o
    tau_y_o = -rho_sfc_o * c_m_ocn_eff * tr_ocn.wind_eff * v_1_o
    w_th_o = shf_o / (rho_sfc_o * cp_air_o * exner_s_o)
    w_qv_o = evap_o / rho_sfc_o
    buoy_o = (C.GRAVITY / theta_v1_o) * (w_th_o * (1.0 + C.ZVIR * qv_1_o) + C.ZVIR * theta_1_o * w_qv_o)
    t_rad_o = torch.pow(lw_emit_o / (EMISSIVITY_OCEAN * C.STEFAN_BOLTZMANN), 0.25)

    def _merge2(vt: torch.Tensor, vo: torch.Tensor) -> torch.Tensor:
        out = torch.empty(n_tot, device=dev, dtype=dtype)
        out.index_copy_(0, terr_idx, vt)
        out.index_copy_(0, ocn_idx, vo)
        return out

    def _scatter_t(vt: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(n_tot, device=dev, dtype=dtype)
        out.index_copy_(0, terr_idx, vt)
        return out

    emiss = torch.full((n_tot,), EMISSIVITY_OCEAN, device=dev, dtype=dtype)
    emiss.index_copy_(0, terr_idx, emiss_l)

    land_water: torch.Tensor | None = None
    if want_land_water:
        lw_t = land_water_flux_planes(
            w_liq_t, bio_t.s_root_cap, f_org_t, rain_thru, melt_tot, e_soil,
            torch.where(is_land_t, e_trans, z_t), dew_ground, dt,
            soil_sand=sand_t, soil_clay=clay_t,
        )
        assert seaice_water_o is not None
        n_lw = int(lw_t.shape[0])
        land_water = torch.zeros((n_lw + int(seaice_water_o.shape[0]), n_tot), device=dev, dtype=dtype)
        land_water[:n_lw].index_copy_(1, terr_idx, lw_t)
        land_water[n_lw:].index_copy_(1, ocn_idx, seaice_water_o)

    return SurfaceFluxDiagnostics(
        shf=_merge2(shf_l, shf_o),
        lhf=_merge2(lhf_l, lhf_o),
        evap=_merge2(evap_l, evap_o),
        tau_x=_merge2(tau_x_t, tau_x_o),
        tau_y=_merge2(tau_y_t, tau_y_o),
        u_star=_merge2(tr_land.u_star, tr_ocn.u_star),
        buoy_flux=_merge2(buoy_t, buoy_o),
        alb_vis_dir=alb_vis_dir,
        alb_vis_dif=alb_vis_dif,
        alb_nir_dir=alb_nir_dir,
        alb_nir_dif=alb_nir_dif,
        t_rad_sfc=_merge2(t_rad_t, t_rad_o),
        emiss_sfc=emiss,
        d_disp=_scatter_t(d_land_t),
        z0m=_merge2(z0m_terr_t, z0m_sea_o),
        runoff_total=_scatter_t(liq_runoff_t + glacier_runoff),
        runoff_ice=_scatter_t(glacier_runoff),
        gpp=_scatter_t(torch.where(is_land_t, two_leaf.gpp, z_t)),
        f_seaice=f_ice,
        f_snow_land=_scatter_t(a_sn_t),
        smb_ice_flux=_scatter_t(smb_ice_land_t),
        resp_leaf=_scatter_t(torch.where(is_land_t, two_leaf.resp_leaf, z_t)),
        an_net=_scatter_t(torch.where(is_land_t, two_leaf.an_net, z_t)),
        transp=_scatter_t(torch.where(is_land_t, e_trans, z_t)),
        runoff_sfc=_scatter_t(sfc_runoff_t),
        land_water=land_water,
    )


def step_surface(
    sfc: SurfaceState,
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    temp_1: torch.Tensor,
    qv_1: torch.Tensor,
    pres_1: torch.Tensor,
    pres_sfc: torch.Tensor,
    z_ref_rel: torch.Tensor,
    sw1_dir_down: torch.Tensor,
    sw1_dif_down: torch.Tensor,
    sw2_dir_down: torch.Tensor,
    sw2_dif_down: torch.Tensor,
    lw_down: torch.Tensor,
    precip_rain: torch.Tensor,
    precip_snow: torch.Tensor,
    mu0: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    precomputed_albedos: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    dynamic_icesheet_active: bool = False,
    want_land_water: bool = False,
) -> SurfaceFluxDiagnostics:
    """Advance land/snow/soil and ocean/sea-ice states by `dt` [s] and compute lower BCs."""
    is_ocean = sfc.surf_type == SURF_OCEAN
    is_land = sfc.surf_type == SURF_LAND
    is_ice = sfc.surf_type == SURF_ICESHEET
    is_terrestrial = ~is_ocean

    # 1. Surface albedos, exposed canopy geometry, snow fraction A_sn, and sea-ice fraction f_ice
    (
        alb_vis_dir,
        alb_vis_dif,
        alb_nir_dir,
        alb_nir_dif,
        h_exp,
        lai_exp,
        a_sn,
        f_ice,
    ) = precomputed_albedos if precomputed_albedos is not None else compute_surface_albedos(sfc, mu0)

    part = _get_surface_partition_cache(sfc)
    if part is not None:
        terr_idx, ocn_idx, is_land_t, is_ice_t, is_terr_t = part
        return _step_surface_compacted(
            sfc, terr_idx, ocn_idx, is_land_t, is_ice_t, is_terr_t,
            u_1, v_1, temp_1, qv_1, pres_1, pres_sfc, z_ref_rel,
            sw1_dir_down, sw1_dif_down, sw2_dir_down, sw2_dif_down, lw_down,
            precip_rain, precip_snow, mu0, co2_ppmv, dt,
            alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif,
            h_exp, lai_exp, a_sn, f_ice,
            dynamic_icesheet_active=dynamic_icesheet_active,
            want_land_water=want_land_water,
        )

    # Vertically integrated root-zone plant-available liquid water & optimal stress beta (Holtzman et al., 2024; Gao et al., 2014)
    f_org0 = getattr(sfc, "f_org_soil", None)
    sand0_all = sfc.soil_sand if (sfc.soil_sand is not None and sfc.soil_clay is not None) else None
    clay0_all = sfc.soil_clay if (sfc.soil_sand is not None and sfc.soil_clay is not None) else None
    w_avail_root, _, _ = compute_root_zone_weights_and_water(
        sfc.w_liq_soil, sfc.bio.s_root_cap, f_org_soil=f_org0, soil_sand=sand0_all, soil_clay=clay0_all,
    )
    water_stress = compute_optimal_soil_water_beta(w_avail_root, sfc.bio)

    # Precompute temperature-independent sunlit/shaded PAR & enzyme allocation once before Newton iterations
    vis_beam = C.PAR_FRAC_OF_SW1 * sw1_dir_down
    vis_diff = C.PAR_FRAC_OF_SW1 * sw1_dif_down
    alloc_2l = prepare_two_leaf_allocation(sfc.bio, vis_beam, vis_diff, mu0, lai_exp)
    l_sun = alloc_2l.inst_rad.l_sun
    l_sh = alloc_2l.inst_rad.l_sh
    k_db_inst = alloc_2l.inst_rad.k_db
    kd_par_inst = alloc_2l.inst_rad.kd_prime if alloc_2l.inst_rad.kd_prime is not None else torch.full_like(k_db_inst, 0.78 * math.sqrt(1.0 - LEAF_SCAT_VIS))
    chi_leaf_in = sfc.bio.chi_leaf if sfc.bio.chi_leaf is not None else torch.zeros_like(lai_exp)

    # =========================================================================
    # PART A: TERRESTRIAL TILES (3-Source Sunlit/Shaded/Ground + RSL + P-Model)
    # =========================================================================
    t_soil0 = sfc.t_soil[0]
    t_gnd_t0 = sfc.t_gnd_skin.clone() if sfc.t_gnd_skin is not None else t_soil0.clone()
    t_sun_t0 = sfc.t_leaf_sun.clone() if sfc.t_leaf_sun is not None else sfc.t_canopy.clone()
    t_sh_t0 = sfc.t_leaf_sh.clone() if sfc.t_leaf_sh is not None else sfc.t_canopy.clone()
    inv_dt_s = 1.0 / max(float(dt), 1.0)
    use_gpu_land_eb = can_use_elem_metal(t_sun_t0)

    if use_gpu_land_eb:
        (
            sw_abs, exner_s, theta_1, theta_v1, rho_sfc, cp_air,
            d_land, z0m_terr, z0h_terr, rsl_depth, f_veg_rad,
            f_sun_area, f_sh_area, sw_abs_sun, sw_abs_sh, sw_abs_gnd,
            wc_cap, f_wet, h_soil_base, r_soil, g_cond_coeff,
            beta_rsl, alpha_u_half, t_air_sfc, lw_refl_c, lw_emit_c_coef,
            c_sun_dt, c_sh_dt, flags_pb_f, flags_jac_f,
        ) = dispatch_surface_land_pre_newton_metal(
            sw1_dir_down=sw1_dir_down, sw1_dif_down=sw1_dif_down,
            sw2_dir_down=sw2_dir_down, sw2_dif_down=sw2_dif_down,
            alb_vis_dir=alb_vis_dir, alb_vis_dif=alb_vis_dif,
            alb_nir_dir=alb_nir_dir, alb_nir_dif=alb_nir_dif,
            h_exp=h_exp, lai_exp=lai_exp, a_sn=a_sn,
            temp_1=temp_1, qv_1=qv_1, pres_1=pres_1, pres_sfc=pres_sfc, mu0=mu0,
            l_sun=l_sun, l_sh=l_sh, k_db_inst=k_db_inst, kd_par_inst=kd_par_inst,
            chi_leaf=chi_leaf_in, snow_age=sfc.snow_age,
            w_liq_soil0=sfc.w_liq_soil[0], w_ice_soil0=sfc.w_ice_soil[0], t_soil0=t_soil0,
            w_canopy=sfc.w_canopy, swe_land=sfc.swe_land,
            consts=_land_pre_newton_consts(), inv_dt_s=inv_dt_s,
            is_ice=is_ice, bc_snow=sfc.bc_snow, dust_snow=sfc.dust_snow,
            soil_sand_top=sand0_all[0] if sand0_all is not None else None,
            soil_clay_top=clay0_all[0] if clay0_all is not None else None,
            f_org_top=f_org0[0] if f_org0 is not None else None,
        )
        has_veg = lai_exp >= 0.01
        has_sun = has_veg & (l_sun > 1.0e-4)
        has_sh = has_veg & (l_sh > 1.0e-4)
        has_snow = (a_sn > 0.0) | (sfc.swe_land > 0.0)
    else:
        pre_land_fn = maybe_cuda_compile(_surface_land_pre_newton_core, device=u_1.device)
        (
            sw_abs, exner_s, theta_1, theta_v1, rho_sfc, cp_air,
            d_land, z0m_terr, z0h_terr, rsl_depth, has_veg, f_veg_rad,
            has_sun, has_sh, f_sun_area, f_sh_area,
            sw_abs_sun, sw_abs_sh, sw_abs_gnd, wc_cap, f_wet,
            h_soil_base, r_soil, g_cond_coeff, beta_rsl, alpha_u_half,
            t_air_sfc, has_snow, lw_refl_c, lw_emit_c_coef,
        ) = pre_land_fn(
            sw1_dir_down, sw1_dif_down, sw2_dir_down, sw2_dif_down,
            alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif,
            h_exp, lai_exp, a_sn, temp_1, qv_1, pres_1, pres_sfc, mu0,
            l_sun, l_sh, k_db_inst, kd_par_inst, chi_leaf_in, sfc.snow_age, sfc.w_liq_soil[0],
            sfc.w_ice_soil[0], t_soil0, sfc.w_canopy, sfc.swe_land,
            is_ice=is_ice, bc_snow=sfc.bc_snow, dust_snow=sfc.dust_snow,
            soil_sand_top=sand0_all[0] if sand0_all is not None else None,
            soil_clay_top=clay0_all[0] if clay0_all is not None else None,
            f_org_top=f_org0[0] if f_org0 is not None else None,
        )
        c_can_tot = torch.where(has_veg, 4200.0 * lai_exp + 5500.0 * h_exp, torch.zeros_like(lai_exp))
        c_sun_dt = torch.where(has_sun, f_sun_area * c_can_tot * inv_dt_s, torch.zeros_like(c_can_tot))
        c_sh_dt = torch.where(has_sh, f_sh_area * c_can_tot * inv_dt_s, torch.zeros_like(c_can_tot))

    if sfc.f_crop is not None or sfc.f_pasture is not None:
        fc_l = torch.clamp(sfc.f_crop, 0.0, 1.0) if sfc.f_crop is not None else torch.zeros_like(z0m_terr)
        fp_l = torch.clamp(sfc.f_pasture, 0.0, 1.0) if sfc.f_pasture is not None else torch.zeros_like(z0m_terr)
        fp_l = torch.minimum(fp_l, torch.clamp(1.0 - fc_l, min=0.0))
        fnat_l = torch.clamp(1.0 - fc_l - fp_l, min=0.0)
        z0m_man_l = fnat_l * z0m_terr + fc_l * torch.clamp(z0m_terr, max=0.12) + fp_l * torch.clamp(z0m_terr, max=0.06)
        z0m_terr = torch.where(is_land, z0m_man_l, z0m_terr)
        z0h_terr = torch.where(
            has_veg,
            (1.0 - f_veg_rad) * (0.135335 * z0m_terr) + f_veg_rad * z0m_terr,
            0.135335 * z0m_terr,
        )

    f_built_l: torch.Tensor | None = None
    if getattr(sfc, "f_urban", None) is not None and sfc.f_urban is not None:
        from aoba.urban_canopy import compute_macdonald_kanda_roughness

        fu_l = torch.clamp(sfc.f_urban, 0.0, 1.0) * is_land.to(z0m_terr.dtype)
        gi_l = (
            torch.clamp(sfc.urban_gamma_imp, 0.0, 1.0)
            if getattr(sfc, "urban_gamma_imp", None) is not None and sfc.urban_gamma_imp is not None
            else torch.full_like(fu_l, 0.72)
        )
        f_built_l = fu_l * gi_l
        hb_l = sfc.urban_h_bld_m if sfc.urban_h_bld_m is not None else torch.full_like(fu_l, 14.0)
        hw_l = sfc.urban_h_over_w if sfc.urban_h_over_w is not None else torch.full_like(fu_l, 1.1)
        lp_l = sfc.urban_lambda_p if sfc.urban_lambda_p is not None else torch.full_like(fu_l, 0.42)
        lf_l = torch.clamp(0.55 * hw_l * (1.0 - lp_l), 0.05, 1.5)
        u_ref_l = torch.clamp(torch.sqrt(u_1 * u_1 + v_1 * v_1) * 0.08, min=0.05, max=2.5)
        z0m_u, z0h_u, d_u = compute_macdonald_kanda_roughness(hb_l, lp_l, lf_l, u_ref_l)
        omf_b = 1.0 - f_built_l
        z0m_terr = omf_b * z0m_terr + f_built_l * z0m_u
        z0h_terr = omf_b * z0h_terr + f_built_l * z0h_u
        d_land = omf_b * d_land + f_built_l * d_u

    # Warm-start sunlit leaf, shaded leaf, and ground skin temperatures (backward-compatible with older restarts)
    t_sun_cur = t_sun_t0
    t_sh_cur = t_sh_t0
    t_gnd_cur = torch.where(has_veg, t_gnd_t0, sfc.t_canopy)

    # Coupled 3-source (sunlit leaf, shaded leaf, ground) + canopy-air + stomatal Newton iteration
    # (Dai et al., 2004, Sec. 2b-c; Bonan et al., 2018, Eqs. 8-13, 21-24; CLM5 Sec. 5.2-5.3)
    n_eb_iter = max(int(LAND_EB_ITERATIONS), 1)
    prev_dt_sun = torch.zeros_like(t_sun_cur)
    prev_dt_sh = torch.zeros_like(t_sh_cur)
    prev_dt_gnd = torch.zeros_like(t_gnd_cur)
    dev_l = u_1.device
    dtype_l = t_sun_cur.dtype
    if use_gpu_land_eb:
        n_terr_len = int(t_sun_cur.numel())
        pb_const = torch.stack([
            pres_sfc, beta_rsl, alpha_u_half, lai_exp, k_db_inst, h_exp,
            z0m_terr, f_veg_rad, f_sun_area, f_sh_area, flags_pb_f,
        ], dim=0).contiguous()
        jac_const = torch.stack([
            t_soil0, t_air_sfc, qv_1, r_soil, h_soil_base, a_sn,
            f_wet, sfc.w_canopy, rho_sfc, cp_air, f_veg_rad, f_sun_area,
            f_sh_area, lw_refl_c, lw_emit_c_coef, sw_abs_sun, sw_abs_sh,
            sw_abs_gnd, lw_down, g_cond_coeff, flags_jac_f,
            t_sun_t0, t_sh_t0, c_sun_dt, c_sh_dt,
        ], dim=0).contiguous()
        pb_out = torch.empty((13, n_terr_len), device=dev_l, dtype=dtype_l)
        jac_out = torch.empty((33, n_terr_len), device=dev_l, dtype=dtype_l)
    else:
        pre_bio_fn = maybe_cuda_compile(_surface_land_newton_pre_bio_core, device=dev_l)
        jac_fn = maybe_cuda_compile(_land_newton_jacobian_core, device=dev_l)

    q_af = qv_1
    for _eb_it in range(n_eb_iter):
        # 1. Surface-layer RSL aerodynamic transfer g_a evaluated at composite radiative/canopy-air temperature
        t_eff_mo = torch.where(
            has_veg,
            f_veg_rad * (f_sun_area * t_sun_cur + f_sh_area * t_sh_cur) + (1.0 - f_veg_rad) * t_gnd_cur,
            t_gnd_cur,
        )
        qsat_mo, _ = qsat_mixed(t_eff_mo, pres_sfc)
        theta_vsfc_l = (t_eff_mo / exner_s) * (1.0 + C.ZVIR * qsat_mo)
        tr_land = compute_surface_transfer(
            u_1, v_1, theta_v1, theta_vsfc_l, z_ref_rel,
            z0m_terr, z0h_terr, z0h_terr, rsl_depth=rsl_depth,
        )
        c_h_land_eff = _implicit_coupled_transfer(tr_land.c_h, tr_land.wind_eff, z_ref_rel, dt)

        # 2-4. RSL leaf boundary-layer conductances, under-canopy r_d, qsat, & leaf-surface VPD
        q_af_in = qv_1 if _eb_it == 0 else q_af
        if use_gpu_land_eb:
            dispatch_surface_land_pre_bio_metal(
                t_sun_cur=t_sun_cur, t_sh_cur=t_sh_cur, t_gnd_cur=t_gnd_cur,
                q_af_in=q_af_in, c_h_land=c_h_land_eff, wind_eff_land=tr_land.wind_eff,
                u_star_land=tr_land.u_star, pb_const=pb_const, pb_out=pb_out,
            )
            gb_sun = pb_out[1]
            gb_sh = pb_out[2]
            vpd_sun_af = pb_out[11]
            vpd_sh_af = pb_out[12]
        else:
            (
                ga_land, gb_sun, gb_sh, r_d_uc,
                qsat_sun, dq_sun, qsat_sh, dq_sh, qsat_gnd, dq_gnd,
                q_af_vpd, vpd_sun_af, vpd_sh_af,
            ) = pre_bio_fn(
                t_sun_cur, t_sh_cur, t_gnd_cur, pres_sfc, q_af_in,
                c_h_land_eff, tr_land.wind_eff, tr_land.u_star,
                beta_rsl, alpha_u_half, lai_exp, k_db_inst, h_exp, z0m_terr,
                has_veg, has_sun, has_sh, f_veg_rad, f_sun_area, f_sh_area,
            )

        # 5. Iterative leaf-surface (c_s, D_s) P-model photosynthesis & stomatal conductance
        two_leaf = compute_two_leaf_gas_exchange(
            sfc.bio, vis_beam, vis_diff, mu0, t_sun_cur, t_sh_cur, vpd_sun_af, vpd_sh_af,
            pres_sfc, co2_ppmv, lai_exp, water_stress,
            gbw_sun=torch.clamp(gb_sun, min=1.0e-4),
            gbw_sh=torch.clamp(gb_sh, min=1.0e-4),
            precomputed_alloc=alloc_2l,
        )

        # 6-7. Coupled CLM5 wet-canopy limitation, 3-source conductances, Jacobian & 3x3 solve
        if use_gpu_land_eb:
            is_last_eb = (_eb_it == n_eb_iter - 1)
            dispatch_surface_land_newton_jac_metal(
                jac_const=jac_const, pb_out=pb_out,
                t_sun_cur=t_sun_cur, t_sh_cur=t_sh_cur, t_gnd_cur=t_gnd_cur,
                gsw_sun=two_leaf.gsw_sun, gsw_sh=two_leaf.gsw_sh,
                prev_dt_sun=prev_dt_sun, prev_dt_sh=prev_dt_sh, prev_dt_gnd=prev_dt_gnd,
                jac_out=jac_out, dt=dt, eps_g=EMISSIVITY_LAND,
                apply_damping=(_eb_it > 0), write_full_diag=is_last_eb,
            )
            t_sun_new, t_sh_new, t_gnd_new, t_gnd_final = jac_out[0], jac_out[1], jac_out[2], jac_out[3]
            dt0, dt1, dt2 = jac_out[4], jac_out[5], jac_out[6]
            q_af = jac_out[9]
        else:
            (
                t_sun_new, t_sh_new, t_gnd_new, t_gnd_final, dt0, dt1, dt2, dt2_fin, q_melt_avail,
                q_af, wh_0, wh_1, wh_2, ww_0, ww_1, ww_2, gh_0, gh_1, gh_2, rho_cp,
                h_0, h_1, h_2, g_trans_sun, g_trans_sh, g_inter_sun, g_inter_sh,
                g_soil_snowfree, g_snow_subl, h_soil, dry_soil_cap, dhq_gnd_dT, j22_s,
            ) = jac_fn(
                t_sun_cur, t_sh_cur, t_gnd_cur, t_soil0, t_air_sfc, qv_1, q_af_vpd,
                qsat_sun, dq_sun, qsat_sh, dq_sh, qsat_gnd, dq_gnd,
                ga_land, gb_sun, gb_sh, two_leaf.gsw_sun, two_leaf.gsw_sh,
                r_d_uc, r_soil, h_soil_base, a_sn, f_wet, sfc.w_canopy,
                rho_sfc, cp_air, has_veg, has_sun, has_sh, has_snow,
                f_veg_rad, f_sun_area, f_sh_area, lw_refl_c, lw_emit_c_coef,
                sw_abs_sun, sw_abs_sh, sw_abs_gnd, lw_down, g_cond_coeff,
                prev_dt_sun, prev_dt_sh, prev_dt_gnd, dt, (_eb_it > 0),
                t_sun_t0, t_sh_t0, c_sun_dt, c_sh_dt, is_ice=is_ice,
            )
        prev_dt_sun, prev_dt_sh, prev_dt_gnd = dt0, dt1, dt2

        if _eb_it < n_eb_iter - 1:
            t_sun_cur = torch.where(has_sun, t_sun_new, torch.where(has_sh, t_sh_new, t_gnd_final))
            t_sh_cur = torch.where(has_sh, t_sh_new, torch.where(has_sun, t_sun_new, t_gnd_final))
            t_gnd_cur = t_gnd_final
            if use_gpu_land_eb:
                t_gnd_cur = t_gnd_final.clone()
                prev_dt_sun = dt0.clone()
                prev_dt_sh = dt1.clone()
                prev_dt_gnd = dt2.clone()
                q_af = q_af.clone()

    # Final converged 3-source temperatures, fluxes, canopy water, and snowpack
    w_sn_can_in = getattr(sfc, "w_snow_canopy", None)
    if use_gpu_land_eb:
        flags_ti_f = (
            is_terrestrial.to(dtype_l)
            + 2.0 * is_ice.to(dtype_l)
            + (4.0 if dynamic_icesheet_active else 0.0)
        )
        (
            t_sun_final, t_sh_final, t_skin_final, shf_l, lhf_l, evap_l,
            e_soil, e_trans, g_into_soil, wc_next, rain_thru, melt_tot,
            dew_ground, glacier_runoff, swe_next, smb_ice_land, swe_max_next, snow_age_next,
            emiss_l, w_sn_can_next,
        ) = dispatch_surface_land_post_newton_metal(
            pb_out=pb_out, jac_out=jac_out, jac_const=jac_const,
            t_sun_cur=t_sun_cur, t_sh_cur=t_sh_cur, sw_abs=sw_abs,
            lai_exp=lai_exp, wc_cap=wc_cap, w_avail_root=w_avail_root,
            s_root_cap=sfc.bio.s_root_cap, water_stress=water_stress,
            swe_land=sfc.swe_land, swe_max_season=sfc.swe_max_season, snow_age=sfc.snow_age,
            w_liq_soil0=sfc.w_liq_soil[0], precip_rain=precip_rain, precip_snow=precip_snow,
            flags_ti=flags_ti_f, consts=_land_post_newton_consts(), dt=dt,
            w_snow_canopy=w_sn_can_in,
        )
    else:
        post_land_fn = maybe_cuda_compile(_land_post_newton_core, device=dev_l)
        (
            t_sun_final, t_sh_final, t_skin_final, shf_l, lhf_l, evap_l,
            e_soil, e_trans, g_into_soil, wc_next, rain_thru, melt_tot,
            dew_ground, glacier_runoff, swe_next, smb_ice_land, swe_max_next, snow_age_next,
            emiss_l, w_sn_can_next,
        ) = post_land_fn(
            t_sun_cur, t_sh_cur, t_sun_new, t_sh_new, t_gnd_new, t_gnd_final, dt2_fin,
            q_melt_avail, q_af, wh_0, wh_1, wh_2, ww_0, ww_1, ww_2, gh_0, gh_1, gh_2,
            ga_land, rho_sfc, rho_cp, h_0, h_1, h_2, g_trans_sun, g_trans_sh,
            g_inter_sun, g_inter_sh, g_soil_snowfree, g_snow_subl, qsat_sun, dq_sun,
            qsat_sh, dq_sh, qsat_gnd, dq_gnd, h_soil, dry_soil_cap, dhq_gnd_dT, j22_s,
            qv_1, a_sn, has_veg, has_sun, has_sh, has_snow, is_terrestrial, is_ice,
            f_veg_rad, f_sun_area, f_sh_area, lw_refl_c, sw_abs, lw_down, lai_exp,
            wc_cap, sfc.w_canopy, w_avail_root, sfc.bio.s_root_cap, water_stress,
            sfc.swe_land, sfc.swe_max_season, sfc.snow_age, sfc.w_liq_soil[0],
            sfc.t_soil[0], precip_rain, precip_snow, dt,
            t_sun_t0, t_sh_t0, c_sun_dt, c_sh_dt,
            dynamic_icesheet_active=dynamic_icesheet_active,
            w_snow_canopy=w_sn_can_in,
            return_snow_canopy=True,
        )
    if getattr(sfc, "w_snow_canopy", None) is not None and sfc.w_snow_canopy is not None:
        sfc.w_snow_canopy = torch.where(is_land, w_sn_can_next, torch.zeros_like(w_sn_can_next))

    # Advance 5-layer implicit Richards soil hydrology with dynamic rooting depth z_root(S_R)
    # (Clapp & Hornberger, 1978; Swenson et al., 2012; CLM5 Sec. 7.3-7.5; Holtzman et al., 2024)
    w_aq0 = getattr(sfc, "w_aquifer_mm", None)
    land_water: torch.Tensor | None = None
    if want_land_water:
        land_water = land_water_flux_planes(
            sfc.w_liq_soil, sfc.bio.s_root_cap, f_org0, rain_thru, melt_tot, e_soil,
            torch.where(is_land, e_trans, torch.zeros_like(e_trans)), dew_ground, dt,
            soil_sand=sand0_all, soil_clay=clay0_all,
        ) * is_terrestrial.to(e_soil.dtype)
    rain_thru_soil = rain_thru
    melt_tot_soil = melt_tot
    runoff_imp_l: torch.Tensor | None = None
    if f_built_l is not None:
        from aoba.urban_canopy import step_urban_puddle_hydrology

        if sfc.w_urb_puddle is None:
            sfc.w_urb_puddle = torch.zeros_like(sfc.w_canopy)
        if sfc.w_urb_puddle_comp is None:
            sfc.w_urb_puddle_comp = torch.zeros_like(sfc.w_canopy)
        in_tot_l = torch.clamp(rain_thru + melt_tot, min=0.0)
        evap_pot_l = torch.clamp(evap_l, min=0.0)
        wp_next_l, wpc_next_l, evap_pud_l, runoff_imp_l = step_urban_puddle_hydrology(
            sfc.w_urb_puddle, sfc.w_urb_puddle_comp, f_built_l, in_tot_l, evap_pot_l, dt,
        )
        sfc.w_urb_puddle = torch.where(is_land, wp_next_l, torch.zeros_like(wp_next_l))
        sfc.w_urb_puddle_comp = torch.where(is_land, wpc_next_l, torch.zeros_like(wpc_next_l))
        omf_b = 1.0 - f_built_l
        rain_thru_soil = rain_thru * omf_b
        melt_tot_soil = melt_tot * omf_b
        lhf_l = lhf_l + evap_pud_l * C.L_V0
        evap_l = evap_l + evap_pud_l
        if getattr(sfc, "q_anthro_wm2", None) is not None and sfc.q_anthro_wm2 is not None:
            shf_l = shf_l + torch.clamp(sfc.q_anthro_wm2, min=0.0) * is_land.to(shf_l.dtype)
    w_liq_hydro, sfc_runoff, sub_runoff, w_aq_next = step_multilayer_soil_hydrology(
        sfc.w_liq_soil, sfc.w_ice_soil, rain_thru_soil, melt_tot_soil, e_soil, e_trans, dew_ground,
        sfc.bio.s_root_cap, is_ice, dt,
        w_aquifer_mm=w_aq0, f_org_soil=f_org0, return_aquifer=True,
        soil_sand=sand0_all, soil_clay=clay0_all,
    )
    if runoff_imp_l is not None:
        sfc_runoff = sfc_runoff + runoff_imp_l
    if w_aq0 is not None:
        sfc.w_aquifer_mm = torch.where(is_land, w_aq_next, torch.zeros_like(w_aq_next))
    liq_runoff = sfc_runoff + sub_runoff

    # Advance 5-layer freeze-thaw soil heat conduction
    t_deep0 = getattr(sfc, "t_soil_deep", None)
    t_soil_new, w_liq_new, w_ice_new, t_deep_next = step_multilayer_soil_thermodynamics(
        sfc.t_soil, w_liq_hydro, sfc.w_ice_soil, g_into_soil, dt,
        t_soil_deep=t_deep0, f_org_soil=f_org0, return_deep=True,
        soil_sand=sand0_all, soil_clay=clay0_all, f_built_urb=f_built_l,
    )
    if t_deep0 is not None:
        sfc.t_soil_deep = torch.where(is_terrestrial, t_deep_next, t_deep0)
    # Synchronize diagnostic root-zone plant-available water W_avail after freeze-thaw update
    w_root_next, _, _ = compute_root_zone_weights_and_water(
        w_liq_new, sfc.bio.s_root_cap, f_org_soil=f_org0, soil_sand=sand0_all, soil_clay=clay0_all,
    )

    # =========================================================================
    # PART B: OCEAN + FRACTIONAL-LEAD SEA ICE (SCALE-RM Sec. 8.6 & MIROC6 Sec. 3.8)
    # =========================================================================
    ocn_pre_fn = maybe_cuda_compile(_surface_ocean_pre_transfer_core, device=u_1.device)
    z0m_sea, z0h_sea, z0q_sea, qsat_ow, qsat_si, theta_vsfc_o = ocn_pre_fn(
        sfc.u_star_ocean, f_ice, sfc.t_ocean_ml, sfc.t_seaice, pres_sfc, exner_s,
    )

    tr_ocn = compute_surface_transfer(
        u_1, v_1, theta_v1, theta_vsfc_o, z_ref_rel,
        z0m_sea, z0h_sea, z0q_sea, rsl_depth=None,
    )
    ga_h_o = _implicit_coupled_transfer(tr_ocn.c_h, tr_ocn.wind_eff, z_ref_rel, dt) * tr_ocn.wind_eff
    ga_q_o = _implicit_coupled_transfer(tr_ocn.c_q, tr_ocn.wind_eff, z_ref_rel, dt) * tr_ocn.wind_eff

    comp0 = sfc.t_ocean_ml_comp if sfc.t_ocean_ml_comp is not None else torch.zeros_like(sfc.t_ocean_ml)
    t_si_layers0 = (
        sfc.t_seaice_layers
        if sfc.t_seaice_layers is not None
        else sfc.t_seaice.unsqueeze(0).expand(3, *sfc.t_seaice.shape).clone()
    )
    ocn_post_fn = maybe_cuda_compile(_ocean_seaice_post_core, device=u_1.device)
    t_ml_next, comp_final, m_si_next, t_si_new, swe_si_next, shf_o, evap_o, lhf_o, lw_emit_o, t_si_layers_new, f_pond_next, *subl_l = ocn_post_fn(
        sfc.t_ocean_ml, comp0, sfc.h_ocean_ml, sfc.m_seaice, sfc.t_seaice, sfc.swe_seaice,
        f_ice, qsat_ow, qsat_si, ga_h_o, ga_q_o, rho_sfc, cp_air, t_air_sfc, qv_1,
        sw_abs, sw1_dir_down, sw1_dif_down, sw2_dir_down, sw2_dif_down, lw_down,
        precip_snow, mu0, dt,
        bc_snow=sfc.bc_snow, dust_snow=sfc.dust_snow,
        t_seaice_layers=t_si_layers0,
        s_ocean_ml=getattr(sfc, "s_ocean_ml", None),
        f_pond=getattr(sfc, "f_pond", None),
        return_f_pond=True,
        u_star_ocean=tr_ocn.u_star,
        return_subl=want_land_water,
    )
    if land_water is not None:
        land_water = torch.cat([
            land_water,
            seaice_water_planes(subl_l[0], sfc.swe_seaice, f_ice, precip_snow, t_si_new, dt) * is_ocean.to(land_water.dtype),
        ], dim=0)

    # =========================================================================
    # PART C: COMMIT PROGNOSTIC UPDATES BY SURFACE TYPE & MERGE DIAGNOSTICS
    # =========================================================================
    merge_fn = maybe_cuda_compile(_surface_part_c_merge_core, device=u_1.device)
    (
        sfc.t_soil, sfc.w_liq_soil, sfc.w_ice_soil, sfc.w_root, sfc.w_canopy,
        sfc.t_canopy, sfc.t_leaf_sun, sfc.t_leaf_sh, sfc.t_gnd_skin,
        sfc.swe_land, sfc.swe_max_season, sfc.snow_age,
        sfc.t_ocean_ml, sfc.t_ocean_ml_comp, sfc.u_star_ocean,
        sfc.m_seaice, sfc.t_seaice, sfc.swe_seaice,
        shf, lhf, evap, tau_x, tau_y, ustar_all, buoy_flux, emiss, t_rad,
        d_out, z0m_out, runoff_tot, runoff_glac, gpp_out, resp_out, an_out, transp_out, f_snow_land,
        sfc.t_seaice_layers,
    ) = merge_fn(
        is_terrestrial, is_land, is_ocean,
        t_soil_new, w_liq_new, w_ice_new, w_root_next, wc_next,
        t_skin_final, t_sun_final, t_sh_final, t_gnd_final,
        swe_next, swe_max_next, snow_age_next,
        t_ml_next, comp_final, comp0, m_si_next, t_si_new, swe_si_next,
        sfc.t_soil, sfc.w_liq_soil, sfc.w_ice_soil, sfc.w_root, sfc.t_canopy,
        sfc.t_ocean_ml, sfc.u_star_ocean, sfc.t_seaice,
        shf_o, shf_l, lhf_o, lhf_l, evap_o, evap_l, lw_emit_o,
        _implicit_coupled_transfer(tr_ocn.c_m, tr_ocn.wind_eff, z_ref_rel, dt),
        _implicit_coupled_transfer(tr_land.c_m, tr_land.wind_eff, z_ref_rel, dt),
        tr_ocn.wind_eff, tr_land.wind_eff,
        tr_ocn.u_star, tr_land.u_star,
        rho_sfc, cp_air, exner_s, theta_1, theta_v1, qv_1, u_1, v_1,
        d_land, z0m_sea, z0m_terr, liq_runoff, glacier_runoff,
        two_leaf.gpp, two_leaf.resp_leaf, two_leaf.an_net, e_trans, a_sn, emiss_l,
        t_si_layers_new, t_si_layers0,
    )
    sfc.f_pond = torch.where(is_ocean, f_pond_next, torch.zeros_like(f_pond_next))

    return SurfaceFluxDiagnostics(
        shf=shf,
        lhf=lhf,
        evap=evap,
        tau_x=tau_x,
        tau_y=tau_y,
        u_star=ustar_all,
        buoy_flux=buoy_flux,
        alb_vis_dir=alb_vis_dir,
        alb_vis_dif=alb_vis_dif,
        alb_nir_dir=alb_nir_dir,
        alb_nir_dif=alb_nir_dif,
        t_rad_sfc=t_rad,
        emiss_sfc=emiss,
        d_disp=d_out,
        z0m=z0m_out,
        runoff_total=runoff_tot,
        runoff_ice=runoff_glac,
        gpp=gpp_out,
        f_seaice=f_ice,
        f_snow_land=f_snow_land,
        smb_ice_flux=smb_ice_land,
        resp_leaf=resp_out,
        an_net=an_out,
        transp=transp_out,
        runoff_sfc=torch.where(is_terrestrial, sfc_runoff, torch.zeros_like(sfc_runoff)),
        land_water=land_water,
    )
