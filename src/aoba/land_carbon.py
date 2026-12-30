"""Map-Free EEO Terrestrial Carbon-Nitrogen (CN) Cycle, Permafrost Soil C/N, & MAML SPITFIRE Wildfire.

Extends AOBA's Eco-Evolutionary Optimality (EEO) terrestrial biosphere (`biosphere.py`)
into a fully closed, map-free coupled terrestrial carbon-nitrogen-fire system driven
purely by universal global parameters and 1:1 MAML subgrid patches (`[N_cells * Ny * Nx]`
or host `[N_cells]`):

1. **Stocker & Prentice (2024) CN-Model + FUN/Houlton Optimal Nitrogen Acquisition**:
   - Optimal leaf N demand driven by P-model acclimated `Vcmax25` and emergent leaf mass
     per area `LMA(f_evg, f_cold)` (Dong et al., 2022, *J. Ecol.*, 110, 2585-2602;
     Stocker & Prentice, 2024, *bioRxiv* 10.1101/2024.04.25.591063;
     Stocker et al., 2025, *New Phytologist*, 245, 49-68).
   - First-principles soil solute-transport N uptake (transpiration mass flow +
     moisture/fine-root-limited diffusion) plus temperature-dependent symbiotic biological
     nitrogen fixation (BNF; Houlton et al., 2008, *Nature*, 454, 327-330; Fisher et al.,
     2010, *Global Biogeochem. Cycles*, 24, GB1014, FUN Eq. 6), coupled with natural
     CRM lightning `LNOx` atmospheric deposition (`lightning.py`), leaching, anaerobic
     denitrification, and pyrogenic N volatilization.
   - Functional-balance dynamic carbon allocation: under nitrogen scarcity (`phi_N < 1`),
     plants shift assimilated carbon from aboveground tissues into fine roots (`f_root`)
     and gently elevate effective foliage carbon cost `z_eff` in `biosphere.py`.
2. **Vertically Resolved 5-Layer Soil Organic C & N + Permafrost Stabilization** (Koven et al.,
   2013, *Biogeosciences*, 10, 7109-7131, CLM4.5bgc):
   - Matches AOBA's 5 soil thermal/hydrology layers (`0.05, 0.15, 0.40, 0.80, 1.60 m`) with
     depth-attenuated decay, Q10 response, moisture limitation, frozen-soil permafrost
     suppression, organic N mineralization/immobilization, and conservative cryoturbation.
3. **Process-Based MAML Patch SPITFIRE Wildfire** (Thonicke et al., 2010, *Biogeosciences*,
   7, 1991-2011; Rothermel, 1972; Byram, 1959; Van Wagner, 1973):
   - Driven by explicit CRM cloud-to-ground lightning strikes (`lightning.py`), Nesterov
     dryness index, dead-fuel moisture damping, Rothermel forward/backward rate of spread,
     wind-elliptical burned area, Byram fireline intensity with 50 kW m^-1 self-extinction,
     scorch height, and canopy-height-dependent bark resistance.
   - In MAML subgrid mode (`maml_shape = (nc, ny, nx)`), burns discrete dry subcolumns and
     spreads to adjacent dry 2D CRM patches, directly resetting burnt-patch EEO `lai` and
     `h_canopy` to enable emergent subgrid forest-savanna patch mosaics.

Strictly conserves total land carbon and nitrogen via Neumaier/Kahan float32 summation:
    d(C_total) / dt == GPP - R_a_eff - R_h - F_fire_C == NBP
    d(N_total) / dt == F_dep + F_BNF - F_leach - F_denit - F_fire_N

AOBA Formulation Reference: Sec. 7.8, Eqs. (7.41)-(7.45) (Stocker-Prentice C/N, LES LMA/Lifespan, FUN BNF, 5-Layer Permafrost & MAML SPITFIRE Wildfire).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.biosphere import BiosphereState
from aoba.runtime import resolve_device_index
from aoba.surface import N_SOIL_LAYERS, SOIL_LAYER_DEPTHS, SOIL_POROSITY, SURF_LAND, _kahan_add

# Unit conversion: 1 umol CO2 m^-2 s^-1 -> kg C m^-2 s^-1 (12.011e-9 kg C / umol)
UMOL_TO_KG_C: float = 12.011e-9
SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY

# Pool turnover times & respiration parameters (Clark et al., 2011, Table 4)
TAU_LEAF_YR: float = 1.5           # Leaf turnover timescale [yr]
TAU_ROOT_YR: float = 2.0           # Fine-root turnover timescale [yr]
TAU_WOOD_YR: float = 40.0          # Woody stem/coarse-root turnover timescale [yr]
TAU_LIT_FAST_YR: float = 0.7       # Fast metabolic litter decay timescale at 25 C [yr]
TAU_LIT_SLOW_YR: float = 4.0       # Structural woody litter decay timescale at 25 C [yr]
TAU_SOIL_BASE_YR: float = 35.0     # Base surface soil organic C turnover timescale at 25 C [yr]
RESP_GROWTH_FRAC: float = 0.20     # Growth respiration fraction of (GPP - R_maint) [-]
R_MAINT_SAP_YR: float = 0.022      # Live sapwood maintenance respiration rate at 25 C [yr^-1] (Shinozaki et al., 1964; Sitch et al., 2003)
R_MAINT_WOOD_YR: float = 0.022     # Live sapwood maintenance respiration rate at 25 C [yr^-1]
R_MAINT_ROOT_YR: float = 0.14      # Fine-root maintenance respiration rate at 25 C [yr^-1]
HUMIF_FRAC_FAST: float = 0.14      # Fraction of decomposed fast litter entering soil C (rest -> R_h & net N min) [-]
HUMIF_FRAC_SLOW: float = 0.18      # Fraction of decomposed slow litter entering soil C (rest -> R_h & net N min) [-]

# Vertically resolved soil C/N & permafrost parameters (Koven et al., 2013, Sec. 2.2)
SOIL_Z_TAU_M: float = 0.50         # e-folding depth for intrinsic soil decay rate attenuation [m]
SOIL_Q10: float = 2.0              # Heterotrophic respiration Q10 [-]
SOIL_FROZEN_SUPPRESS: float = 0.05 # Decomposition multiplier when fully frozen (permafrost lock) [-]
SOIL_CRYO_DIFF_M2_YR: float = 5.0e-4  # Vertical bioturbation / cryoturbation diffusivity [m^2 yr^-1]

# Stocker & Prentice (2024) CN-model & FUN/Houlton (2008, 2010) Nitrogen parameters (100% map-free)
N_RUBISCO_SLOPE: float = 1.76e-5   # Leaf photosynthetic N per Vcmax25 [kg N m^-2 / (umol m^-2 s^-1)] (Dong et al., 2022)
N_STRUCT_SLOPE: float = 0.016      # Structural leaf N per leaf C mass [kg N (kg C)^-1] (Dong et al., 2022)
CN_LEAF_MIN: float = 15.0          # Minimum physiological leaf C:N ratio [kg C (kg N)^-1]
CN_LEAF_MAX: float = 65.0          # Maximum acclimated leaf C:N ratio [kg C (kg N)^-1]
CN_LEAF_OVERFLOW_MAX: float = 75.0 # Maximum flexible leaf C:N ceiling before respiratory C overflow [kg C (kg N)^-1]
CN_ROOT_TARGET: float = 45.0       # Fine-root C:N stoichiometry [kg C (kg N)^-1]
CN_ROOT_OVERFLOW_MAX: float = 80.0 # Maximum flexible fine-root C:N ceiling before overflow [kg C (kg N)^-1]
CN_WOOD_TARGET: float = 250.0      # Woody stem C:N stoichiometry [kg C (kg N)^-1]
CN_SOIL_TARGET: float = 15.0       # Humified soil organic matter target C:N [kg C (kg N)^-1]
N_RETRANS_LEAF: float = 0.50       # Foliar N resorption efficiency during senescence [-]
N_RETRANS_ROOT: float = 0.25       # Fine-root N resorption efficiency during turnover [-]
N_UPTAKE_K_YR: float = 180.0       # Maximum diffusive mineral-N uptake rate constant (~2.0-day rhizosphere diffusive mineral-N uptake timescale) [yr^-1]
N_ROOT_HALF_SAT: float = 0.25      # Fine-root C half-saturation for diffusive N uptake [kg C m^-2]
BNF_COST_S: float = 10.0           # FUN/Houlton BNF base carbon cost factor [kg C (kg N)^-1] (Fisher et al., 2010)
BNF_COST_A: float = -3.62          # Houlton et al. (2008) nitrogenase temperature curve intercept [-]
BNF_COST_B: float = 0.27           # Houlton et al. (2008) nitrogenase temperature slope [C^-1]
BNF_COST_C: float = 25.15          # Houlton et al. (2008) nitrogenase optimum temperature [C]
BNF_MAX_NPP_FRAC: float = 0.085    # Max fraction of daytime positive NPP allocatable to symbiotic BNF (Fisher et al., 2010) [-]
BNF_SYM_MAX_YR: float = 0.0018     # Physiological area-rate cap on symbiotic BNF (~18 kg N ha^-1 yr^-1; Cleveland et al., 1999; Davies-Barnard & Friedlingstein, 2020) [kg N m^-2 yr^-1]
BNF_NMIN_HALF_INHIB: float = 0.005 # Soil mineral-N half-inhibition scale for symbiotic N2 fixation [kg N m^-2] (Fisher et al., 2010 FUN)
BNF_ASYM_MAX_YR: float = 4.5e-4    # Asymbiotic free-living BNF max rate at 25 C [kg N m^-2 yr^-1]
N_LEACH_RATE_YR: float = 0.22      # Mineral-N leaching rate constant under wet soil drainage [yr^-1]
N_DENIT_RATE_YR: float = 0.28      # Anaerobic denitrification rate constant under waterlogging [yr^-1]
N_MIN_INIT: float = 0.0025         # Map-free initial soil mineral N stock (~2.5 g N m^-2, ~0.3 Pg N globally) [kg N m^-2]
PHI_N_EMA_DAYS: float = 15.0       # Smoothing timescale for N sufficiency factor phi_N [days]

# Process-based SPITFIRE wildfire parameters (Thonicke et al., 2010; Rothermel, 1972; Byram, 1959)
FIRE_DI_MAX: float = 5000.0        # Nesterov dryness index saturation cap [K^2]
FIRE_DI_K: float = 3.0e-4          # Fire danger index FDI = 1 - exp(-k * DI) [K^-2]
FIRE_FUEL_MIN_KGC: float = 0.12    # Minimum litter fuel load required to sustain fire [kg C m^-2]
FIRE_IGNIT_EFF: float = 0.23       # Effective natural dry-fuel ignition efficiency per total CG flash (Pfeiffer et al., 2013; Thonicke et al., 2010) [-]
FIRE_CG_EMA_DAYS: float = 2.0      # Multi-day smoldering holdover / dry-lightning ignition EMA timescale [days]
FIRE_MAX_DURATION_MIN: float = 241.0  # Max unsuppressed SPITFIRE fire duration [min] (Thonicke et al., 2010, Eq. 14)
FIRE_BG_CG_FLASH_M2S: float = 1.5e-14  # Fallback global mean CG flash density when lightning module disabled [fl m^-2 s^-1]
FIRE_ROS_BASE_M_MIN: float = 3.5   # Baseline Rothermel dry-fuel spread velocity [m min^-1]
FIRE_HEAT_CONTENT_KJ: float = 18000.0  # Low heat content of dry biomass fuel [kJ kg^-1] (Thonicke et al., 2010)
FIRE_EXTINCT_KW_M: float = 50.0    # Minimum Byram fireline intensity for self-sustaining spread [kW m^-1]
FIRE_SCORCH_COEF: float = 0.11     # Van Wagner (1973) / Thonicke et al. (2010) scorch-height factor [m (kW/m)^-2/3]
FIRE_MAX_RATE_YR: float = 0.45     # Peak dry-season instantaneous fractional burned-area cap [yr^-1]
FIRE_COMBUST_LIT: float = 0.70     # Litter combustion completeness [-]
FIRE_COMBUST_LEAF: float = 0.55    # Canopy leaf combustion completeness during crown/surface fire [-]
FIRE_COMBUST_WOOD: float = 0.10    # Woody stem combustion completeness weighted by crown mortality [-]
FIRE_N_VOL_FRAC: float = 0.55      # Net atmospheric pyrogenic N escape (45% retained locally as NHx/ash onto n_min) [-]
FIRE_EF_BC: float = 0.0012         # Black carbon emission factor [kg BC / kg C burned] (Andreae & Merlet, 2001)
FIRE_EF_OC: float = 0.0110         # Organic carbon aerosol emission factor [kg OC / kg C burned]

# Theme F: Trait-based soil microbes (MIMICS-CN + CORPSE) & FUN 2.0 mycorrhizal economy
# (Wieder et al., 2014, 2015; Kyker-Snowman et al., 2020; Cotrufo et al., 2013;
#  Sulman et al., 2014; Phillips et al., 2013; Brzostek et al., 2014; Steidinger et al., 2019)
MIMICS_CN_MIC_R: float = 6.0       # Bacterial copiotroph homeostatic C:N [kg C (kg N)^-1]
MIMICS_CN_MIC_K: float = 10.0      # Fungal oligotroph homeostatic C:N [kg C (kg N)^-1]
MIMICS_CUE_R_BASE: float = 0.38    # Copiotroph CUE at 20 degC (0.30-0.45 range) [-]
MIMICS_CUE_K_BASE: float = 0.52    # Oligotroph CUE at 20 degC (0.45-0.60 range) [-]
MIMICS_CUE_T_SLOPE: float = -0.005 # CUE thermal slope [C^-1]
MIMICS_NUE: float = 0.85           # Microbial nitrogen use efficiency [-] (Kyker-Snowman et al., 2020)
MIMICS_BETA_DENS: float = 1.5      # Density-dependent mortality exponent (tau^-1 ~ MIC^(beta-1)) [-]
MIMICS_VMAX_R_YR: float = 12.0     # Reverse M-M max uptake rate for MIC_r at 25 degC [yr^-1]
MIMICS_VMAX_K_YR: float = 5.5      # Reverse M-M max uptake rate for MIC_K at 25 degC [yr^-1]
MIMICS_KM_R: float = 0.25          # Reverse M-M microbial half-saturation for MIC_r [kg C m^-2]
MIMICS_KM_K: float = 0.18          # Reverse M-M microbial half-saturation for MIC_K [kg C m^-2]
MIMICS_TAU_MIC_R_YR: float = 0.25  # Reference MIC_r turnover timescale [yr]
MIMICS_TAU_MIC_K_YR: float = 0.70  # Reference MIC_K turnover timescale [yr]
MIMICS_MIC_REF: float = 0.08       # Reference microbial biomass density [kg C m^-2]
MIMICS_DESORB_YR: float = 0.015    # Base SOM_p (MAOM) desorption rate to SOM_a [yr^-1]
MIMICS_SOMC_BREAK_YR: float = 0.08 # Base SOM_c oxidation/breakdown rate to SOM_a [yr^-1]
MIMICS_F_ECM_INIT: float = 0.35    # Uniform map-free initial ECM mycorrhizal dominance [-]
FUN2_TAU_SYM_YR: float = 5.0       # Mycorrhizal community evolution timescale [yr]
FUN2_MAX_NPP_FRAC: float = 0.22    # Max fraction of positive NPP allocated to mycorrhizae/exudation [-]
FUN2_CORPSE_PRIME_GAIN: float = 6.0 # CORPSE rhizosphere priming gain [(kg C m^-2 yr^-1)^-1]

# Theme E.1: Terrestrial Phosphorus (C-N-P) cycle (Wang et al., 2010 CASA-CNP; Yang et al., 2014 CLM-CNP)
CP_LEAF_TARGET: float = 1200.0     # Target leaf C:P ratio [kg C (kg P)^-1]
CP_ROOT_TARGET: float = 1800.0     # Target fine-root C:P ratio [kg C (kg P)^-1]
CP_WOOD_TARGET: float = 6000.0     # Target woody stem C:P ratio [kg C (kg P)^-1]
CP_LIT_FAST_TARGET: float = 1000.0 # Initial fast litter C:P ratio [kg C (kg P)^-1]
CP_LIT_SLOW_TARGET: float = 3500.0 # Initial slow litter C:P ratio [kg C (kg P)^-1]
CP_SOIL_TARGET: float = 200.0      # Initial organic soil C:P ratio [kg C (kg P)^-1]
P_RETRANS_LEAF: float = 0.55       # Foliar P resorption efficiency during senescence [-]
P_RETRANS_ROOT: float = 0.30       # Fine-root P resorption efficiency during turnover [-]
P_DUST_FRAC: float = 0.0008        # Mineral dust P mass fraction [kg P (kg dust)^-1]
P_LANGMUIR_KS: float = 0.008       # Langmuir sorption half-saturation K_s [kg P m^-2]
P_LANGMUIR_SMAX_BASE: float = 0.015 # Base Langmuir sorption capacity S_max [kg P m^-2]
P_LANGMUIR_SMAX_CLAY: float = 0.085 # Clay-dependent Langmuir sorption capacity [kg P m^-2]
P_LAB_TO_SEC_YR: float = 0.12      # Slow sorption rate p_lab -> p_sec [yr^-1]
P_SEC_TO_LAB_YR: float = 0.03      # Slow desorption rate p_sec -> p_lab [yr^-1]
P_SEC_TO_OCC_YR: float = 0.002     # Occlusion rate p_sec -> p_occ [yr^-1]
P_BIOMIN_MAX_YR: float = 0.25      # Max phosphatase biochemical mineralization rate [yr^-1]
P_LEACH_RATE_YR: float = 0.08      # Dissolved phosphate leaching rate [yr^-1]
P_WEATH_BASE_YR: float = 3.0e-6    # Default map-free lithologic P weathering rate [kg P m^-2 yr^-1]
P_UPTAKE_K_YR: float = 120.0       # Maximum fine-root diffusive P uptake rate [yr^-1]
NP_LEAF_OPT_LO: float = 12.0       # Lower bound of optimal foliar N:P ratio [kg N (kg P)^-1]
NP_LEAF_OPT_HI: float = 16.0       # Upper bound of optimal foliar N:P ratio [kg N (kg P)^-1]
P_SOL_INIT: float = 0.0005         # Initial soil solution P [kg P m^-2]
P_LAB_INIT: float = 0.0030         # Initial labile sorbed P [kg P m^-2]
P_SEC_INIT: float = 0.0200         # Initial secondary Fe/Al-oxide P [kg P m^-2]
P_OCC_INIT: float = 0.0450         # Initial occluded P [kg P m^-2]

_LC_SOIL_DZ_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


@dataclass
class LandCarbonState:
    """Prognostic map-free terrestrial carbon & nitrogen pools, permafrost soil C/N, & MAML SPITFIRE state."""

    # Carbon pools [M] and [5, M] (M = N_cells or MAML N_cells*Ny*Nx) [kg C m^-2]
    c_leaf: torch.Tensor
    c_wood: torch.Tensor
    c_root: torch.Tensor
    c_lit_fast: torch.Tensor
    c_lit_slow: torch.Tensor
    c_soil: torch.Tensor

    # Neumaier/Kahan compensation buffers for multi-decadal float32 carbon conservation
    c_leaf_comp: torch.Tensor
    c_wood_comp: torch.Tensor
    c_root_comp: torch.Tensor
    c_lit_fast_comp: torch.Tensor
    c_lit_slow_comp: torch.Tensor
    c_soil_comp: torch.Tensor

    # Prognostic SPITFIRE Nesterov dryness index [K^2]
    fire_di: torch.Tensor

    # Instantaneous carbon & pyrogenic aerosol diagnostics [kg m^-2 s^-1]
    gpp_kgc_m2s: torch.Tensor
    ra_kgc_m2s: torch.Tensor
    npp_kgc_m2s: torch.Tensor
    rh_kgc_m2s: torch.Tensor
    fire_c_kgc_m2s: torch.Tensor
    nbp_kgc_m2s: torch.Tensor
    fire_bc_kg_m2s: torch.Tensor
    fire_oc_kg_m2s: torch.Tensor
    burned_frac_s: torch.Tensor

    # Prognostic Nitrogen pools [kg N m^-2] + Neumaier/Kahan compensators (Stocker & Prentice, 2024)
    n_leaf: torch.Tensor | None = None
    n_wood: torch.Tensor | None = None
    n_root: torch.Tensor | None = None
    n_lit_fast: torch.Tensor | None = None
    n_lit_slow: torch.Tensor | None = None
    n_soil: torch.Tensor | None = None        # [5, M]
    n_min: torch.Tensor | None = None         # [M] Soil mineral N (NH4+ + NO3-) [kg N m^-2]

    n_leaf_comp: torch.Tensor | None = None
    n_wood_comp: torch.Tensor | None = None
    n_root_comp: torch.Tensor | None = None
    n_lit_fast_comp: torch.Tensor | None = None
    n_lit_slow_comp: torch.Tensor | None = None
    n_soil_comp: torch.Tensor | None = None
    n_min_comp: torch.Tensor | None = None

    # Nitrogen cycle & functional-balance diagnostics
    phi_n: torch.Tensor | None = None             # 15-day EMA nitrogen sufficiency in [0.15, 1.0] [-]
    f_root_alloc: torch.Tensor | None = None      # Emergent root C allocation fraction [-]
    bnf_kgn_m2s: torch.Tensor | None = None       # Symbiotic + asymbiotic BNF flux [kg N m^-2 s^-1]
    n_uptake_kgn_m2s: torch.Tensor | None = None  # Soil mineral-N root uptake flux [kg N m^-2 s^-1]
    n_dep_kgn_m2s: torch.Tensor | None = None     # Natural LNOx atmospheric N deposition [kg N m^-2 s^-1]
    n_leach_kgn_m2s: torch.Tensor | None = None   # Soil drainage mineral-N leaching [kg N m^-2 s^-1]
    n_denit_kgn_m2s: torch.Tensor | None = None   # Anaerobic denitrification loss [kg N m^-2 s^-1]
    n_fire_kgn_m2s: torch.Tensor | None = None    # Pyrogenic N volatilization loss [kg N m^-2 s^-1]

    # MAML discrete-patch fire hazard accumulator & physical SPITFIRE diagnostics
    fire_accum: torch.Tensor | None = None        # Staggered patch burn-hazard accumulator in [0, 1) [-]
    fire_accum_comp: torch.Tensor | None = None   # Neumaier/Kahan compensation for float32 fire_accum [-]
    fire_cg_ema: torch.Tensor | None = None       # Multi-day synoptic CG lightning EMA for dt-invariant dry-lightning ignition [fl m^-2 s^-1]
    fire_intensity_kw_m: torch.Tensor | None = None  # Byram fireline intensity I_B [kW m^-1]
    fire_scorch_m: torch.Tensor | None = None     # Van Wagner / SPITFIRE scorch height [m]
    fire_mort_frac: torch.Tensor | None = None    # Woody crown/cambial mortality fraction [-]
    patch_burned_flag: torch.Tensor | None = None # 1.0 on patches that burned during the last step, else 0.0

    # Anthropogenic LULCC wood-product pool & fluxes (deforestation clearing + annual crop harvest)
    c_wood_prod: torch.Tensor | None = None         # Harvested wood-product pool [kg C m^-2] (tau = 15 yr)
    c_wood_prod_comp: torch.Tensor | None = None    # Neumaier/Kahan compensation for c_wood_prod [kg C m^-2]
    lulcc_c_kgc_m2s: torch.Tensor | None = None     # Net LULCC C emission to atmosphere [kg C m^-2 s^-1]
    lulcc_harv_kgc_m2s: torch.Tensor | None = None  # Annual crop harvest export C flux [kg C m^-2 s^-1]
    n_fert_kgn_m2s: torch.Tensor | None = None      # Applied synthetic N fertilizer flux [kg N m^-2 s^-1]
    c_leach_kgc_m2s: torch.Tensor | None = None     # Fluvial DOC+DIC C leached from Rh to rivers [kg C m^-2 s^-1]

    # Theme F: Trait-based soil microbes (MIMICS-CN + CORPSE) & FUN 2.0 mycorrhizal economy [M]
    c_lit_m: torch.Tensor | None = None             # Metabolic litter C [kg C m^-2]
    c_lit_s: torch.Tensor | None = None             # Structural litter C [kg C m^-2]
    c_mic_r: torch.Tensor | None = None             # Bacterial copiotroph microbial C [kg C m^-2]
    c_mic_k: torch.Tensor | None = None             # Fungal oligotroph microbial C [kg C m^-2]
    c_som_p: torch.Tensor | None = None             # Clay-protected physical SOM (MAOM) C [kg C m^-2]
    c_som_c: torch.Tensor | None = None             # Chemically recalcitrant SOM C [kg C m^-2]
    c_som_a: torch.Tensor | None = None             # Available SOM C (priming target) [kg C m^-2]
    c_lit_m_comp: torch.Tensor | None = None
    c_lit_s_comp: torch.Tensor | None = None
    c_mic_r_comp: torch.Tensor | None = None
    c_mic_k_comp: torch.Tensor | None = None
    c_som_p_comp: torch.Tensor | None = None
    c_som_c_comp: torch.Tensor | None = None
    c_som_a_comp: torch.Tensor | None = None

    n_lit_m: torch.Tensor | None = None             # Metabolic litter N [kg N m^-2]
    n_lit_s: torch.Tensor | None = None             # Structural litter N [kg N m^-2]
    n_mic_r: torch.Tensor | None = None             # Bacterial copiotroph microbial N [kg N m^-2]
    n_mic_k: torch.Tensor | None = None             # Fungal oligotroph microbial N [kg N m^-2]
    n_som_p: torch.Tensor | None = None             # Clay-protected physical SOM (MAOM) N [kg N m^-2]
    n_som_c: torch.Tensor | None = None             # Chemically recalcitrant SOM N [kg N m^-2]
    n_som_a: torch.Tensor | None = None             # Available SOM N [kg N m^-2]
    n_lit_m_comp: torch.Tensor | None = None
    n_lit_s_comp: torch.Tensor | None = None
    n_mic_r_comp: torch.Tensor | None = None
    n_mic_k_comp: torch.Tensor | None = None
    n_som_p_comp: torch.Tensor | None = None
    n_som_c_comp: torch.Tensor | None = None
    n_som_a_comp: torch.Tensor | None = None

    myc_c_cost_kgc_m2s: torch.Tensor | None = None  # Mycorrhizal/root C expenditure [kg C m^-2 s^-1]
    ecm_n_mine_kgn_m2s: torch.Tensor | None = None  # ECM direct organic-N mining flux [kg N m^-2 s^-1]
    f_ecm_diag: torch.Tensor | None = None          # Local ECM dominance diagnostic in [0.01, 0.99] [-]

    # Theme E.1: Terrestrial Phosphorus (C-N-P) pools [M] [kg P m^-2] + Neumaier/Kahan compensators
    p_leaf: torch.Tensor | None = None
    p_wood: torch.Tensor | None = None
    p_root: torch.Tensor | None = None
    p_lit_fast: torch.Tensor | None = None
    p_lit_slow: torch.Tensor | None = None
    p_soil: torch.Tensor | None = None
    p_lit_m: torch.Tensor | None = None
    p_lit_s: torch.Tensor | None = None
    p_mic_r: torch.Tensor | None = None
    p_mic_k: torch.Tensor | None = None
    p_som_p: torch.Tensor | None = None
    p_som_c: torch.Tensor | None = None
    p_som_a: torch.Tensor | None = None
    p_sol: torch.Tensor | None = None               # Soil solution phosphate [kg P m^-2]
    p_lab: torch.Tensor | None = None               # Labile sorbed P (Langmuir eq. with p_sol) [kg P m^-2]
    p_sec: torch.Tensor | None = None               # Secondary Fe/Al-oxide sorbed P [kg P m^-2]
    p_occ: torch.Tensor | None = None               # Occluded P [kg P m^-2]

    p_leaf_comp: torch.Tensor | None = None
    p_wood_comp: torch.Tensor | None = None
    p_root_comp: torch.Tensor | None = None
    p_lit_fast_comp: torch.Tensor | None = None
    p_lit_slow_comp: torch.Tensor | None = None
    p_soil_comp: torch.Tensor | None = None
    p_lit_m_comp: torch.Tensor | None = None
    p_lit_s_comp: torch.Tensor | None = None
    p_mic_r_comp: torch.Tensor | None = None
    p_mic_k_comp: torch.Tensor | None = None
    p_som_p_comp: torch.Tensor | None = None
    p_som_c_comp: torch.Tensor | None = None
    p_som_a_comp: torch.Tensor | None = None
    p_sol_comp: torch.Tensor | None = None
    p_lab_comp: torch.Tensor | None = None
    p_sec_comp: torch.Tensor | None = None
    p_occ_comp: torch.Tensor | None = None

    p_uptake_kgp_m2s: torch.Tensor | None = None    # Plant root P uptake [kg P m^-2 s^-1]
    p_biomin_kgp_m2s: torch.Tensor | None = None    # Phosphatase biochemical mineralization [kg P m^-2 s^-1]
    p_leach_kgp_m2s: torch.Tensor | None = None     # Dissolved phosphate leaching [kg P m^-2 s^-1]
    p_weath_kgp_m2s: torch.Tensor | None = None     # Lithologic P weathering input [kg P m^-2 s^-1]
    p_dep_kgp_m2s: torch.Tensor | None = None       # Dust P atmospheric deposition [kg P m^-2 s^-1]
    # Theme H: Urban mass-timber building stock (tau_bldg = 50 yr) + Kahan compensators
    c_bldg_wood: torch.Tensor | None = None         # Long-lived urban timber C stock [kg C m^-2]
    c_bldg_wood_comp: torch.Tensor | None = None    # Kahan compensator for c_bldg_wood [kg C m^-2]
    n_bldg_wood: torch.Tensor | None = None         # Long-lived urban timber N stock [kg N m^-2]
    n_bldg_wood_comp: torch.Tensor | None = None    # Kahan compensator for n_bldg_wood [kg N m^-2]


def init_land_carbon_state(
    surf_type: torch.Tensor,
    lai_init: torch.Tensor,
    h_canopy_init: torch.Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    maml_n_sub: int = 1,
    *,
    enable_explicit_soil_microbes: bool = False,
    enable_land_phosphorus: bool = False,
    bio: BiosphereState | None = None,
    soil_clay: torch.Tensor | None = None,
) -> LandCarbonState:
    """Initialize map-free terrestrial carbon & nitrogen pools purely from initial EEO LAI & canopy height."""
    dev = device if device is not None else surf_type.device
    m_tot = surf_type.shape[0]
    is_land = (surf_type.to(dev) == SURF_LAND).to(dtype)
    lai = torch.clamp(lai_init.to(dev, dtype=dtype), min=0.0) * is_land
    hc = torch.clamp(h_canopy_init.to(dev, dtype=dtype), min=0.0) * is_land

    # Map-free allometric initialization (no biome/PFT maps)
    c_leaf = (0.085 * lai) * is_land
    c_root = (0.08 * lai + 0.05 * hc) * is_land
    f_cr0 = 1.0 - torch.exp(-0.5 * lai)
    c_wood = (0.050 * f_cr0 * (hc / (hc + 2.0)) * torch.pow(hc, 1.70)) * is_land
    c_lit_fast = (0.25 * lai) * is_land
    c_lit_slow = (0.15 * c_wood) * is_land

    # 5-layer vertically distributed initial soil carbon (~8 kg C m^-2 vegetated land average, root-zone weighted)
    dz = torch.tensor(SOIL_LAYER_DEPTHS, device=dev, dtype=dtype)
    z_mid = torch.cumsum(dz, dim=0) - 0.5 * dz
    w_z = torch.exp(-z_mid / 0.28) * dz
    w_z = w_z / w_z.sum()
    soil_tot = (1.5 + 2.5 * torch.clamp(lai, max=6.0)) * is_land
    c_soil = w_z.unsqueeze(1) * soil_tot.unsqueeze(0)

    # Stoichiometrically consistent map-free initial nitrogen pools [kg N m^-2]
    n_leaf = (c_leaf / 30.0) * is_land
    n_root = (c_root / CN_ROOT_TARGET) * is_land
    n_wood = (c_wood / CN_WOOD_TARGET) * is_land
    n_lit_fast = (c_lit_fast / 35.0) * is_land
    n_lit_slow = (c_lit_slow / 150.0) * is_land
    n_soil = (c_soil / CN_SOIL_TARGET) * is_land.unsqueeze(0)
    n_min = (N_MIN_INIT * is_land)

    # Deterministic staggered initial phase across MAML subcolumns so discrete patch fires
    # sample the continuous burn-rate distribution smoothly without synchronized grid-cell flashes
    if maml_n_sub > 1 and (m_tot % maml_n_sub == 0):
        nc = m_tot // maml_n_sub
        # Golden-ratio quasi-random phase in [0, 1) across subcolumns & host cells
        idx_sub = torch.arange(maml_n_sub, device=dev, dtype=dtype).view(1, maml_n_sub)
        idx_c = torch.arange(nc, device=dev, dtype=dtype).view(nc, 1)
        fire_accum = torch.remainder(
            (idx_sub + 0.5) / float(maml_n_sub) + 0.61803398875 * idx_c,
            1.0,
        ).reshape(m_tot) * is_land
    else:
        fire_accum = torch.zeros(m_tot, device=dev, dtype=dtype)

    z1 = torch.zeros(m_tot, device=dev, dtype=dtype)
    lc = LandCarbonState(
        c_leaf=c_leaf,
        c_wood=c_wood,
        c_root=c_root,
        c_lit_fast=c_lit_fast,
        c_lit_slow=c_lit_slow,
        c_soil=c_soil,
        c_leaf_comp=z1.clone(),
        c_wood_comp=z1.clone(),
        c_root_comp=z1.clone(),
        c_lit_fast_comp=z1.clone(),
        c_lit_slow_comp=z1.clone(),
        c_soil_comp=torch.zeros_like(c_soil),
        fire_di=z1.clone(),
        gpp_kgc_m2s=z1.clone(),
        ra_kgc_m2s=z1.clone(),
        npp_kgc_m2s=z1.clone(),
        rh_kgc_m2s=z1.clone(),
        c_leach_kgc_m2s=z1.clone(),
        fire_c_kgc_m2s=z1.clone(),
        nbp_kgc_m2s=z1.clone(),
        fire_bc_kg_m2s=z1.clone(),
        fire_oc_kg_m2s=z1.clone(),
        burned_frac_s=z1.clone(),
        n_leaf=n_leaf,
        n_wood=n_wood,
        n_root=n_root,
        n_lit_fast=n_lit_fast,
        n_lit_slow=n_lit_slow,
        n_soil=n_soil,
        n_min=n_min,
        n_leaf_comp=z1.clone(),
        n_wood_comp=z1.clone(),
        n_root_comp=z1.clone(),
        n_lit_fast_comp=z1.clone(),
        n_lit_slow_comp=z1.clone(),
        n_soil_comp=torch.zeros_like(n_soil),
        n_min_comp=z1.clone(),
        phi_n=torch.ones(m_tot, device=dev, dtype=dtype),
        f_root_alloc=torch.full((m_tot,), 0.35, device=dev, dtype=dtype),
        bnf_kgn_m2s=z1.clone(),
        n_uptake_kgn_m2s=z1.clone(),
        n_dep_kgn_m2s=z1.clone(),
        n_leach_kgn_m2s=z1.clone(),
        n_denit_kgn_m2s=z1.clone(),
        n_fire_kgn_m2s=z1.clone(),
        fire_accum=fire_accum,
        fire_accum_comp=z1.clone(),
        fire_cg_ema=z1.clone(),
        fire_intensity_kw_m=z1.clone(),
        fire_scorch_m=z1.clone(),
        fire_mort_frac=z1.clone(),
        patch_burned_flag=z1.clone(),
    )
    if enable_explicit_soil_microbes:
        ensure_soil_microbes_state(lc, bio, is_land)
    if enable_land_phosphorus:
        ensure_land_phosphorus_state(lc, is_land, soil_clay=soil_clay)
    return lc


def _ensure_nitrogen_fields(lc: LandCarbonState, is_land: torch.Tensor) -> None:
    """Lazily initialize nitrogen & fire-patch fields for backward compatibility with older checkpoints."""
    if lc.n_leaf is not None and lc.fire_accum is not None and lc.fire_accum_comp is not None and lc.fire_cg_ema is not None:
        return
    z1 = torch.zeros_like(lc.c_leaf)
    if lc.n_leaf is None:
        lc.n_leaf = (lc.c_leaf / 30.0) * is_land
        lc.n_root = (lc.c_root / CN_ROOT_TARGET) * is_land
        lc.n_wood = (lc.c_wood / CN_WOOD_TARGET) * is_land
        lc.n_lit_fast = (lc.c_lit_fast / 35.0) * is_land
        lc.n_lit_slow = (lc.c_lit_slow / 150.0) * is_land
        lc.n_soil = (lc.c_soil / CN_SOIL_TARGET) * is_land.unsqueeze(0)
        lc.n_min = N_MIN_INIT * is_land
        lc.n_leaf_comp = z1.clone()
        lc.n_root_comp = z1.clone()
        lc.n_wood_comp = z1.clone()
        lc.n_lit_fast_comp = z1.clone()
        lc.n_lit_slow_comp = z1.clone()
        lc.n_soil_comp = torch.zeros_like(lc.c_soil)
        lc.n_min_comp = z1.clone()
        lc.phi_n = torch.ones_like(lc.c_leaf)
        lc.f_root_alloc = torch.full_like(lc.c_leaf, 0.35)
        lc.bnf_kgn_m2s = z1.clone()
        lc.n_uptake_kgn_m2s = z1.clone()
        lc.n_dep_kgn_m2s = z1.clone()
        lc.n_leach_kgn_m2s = z1.clone()
        lc.n_denit_kgn_m2s = z1.clone()
        lc.n_fire_kgn_m2s = z1.clone()
    if lc.fire_accum is None:
        lc.fire_accum = z1.clone()
        lc.fire_intensity_kw_m = z1.clone()
        lc.fire_scorch_m = z1.clone()
        lc.fire_mort_frac = z1.clone()
        lc.patch_burned_flag = z1.clone()
    if lc.fire_accum_comp is None:
        lc.fire_accum_comp = z1.clone()
    if lc.fire_cg_ema is None:
        lc.fire_cg_ema = z1.clone()


def compute_bnf_carbon_cost(t_soil_c: torch.Tensor) -> torch.Tensor:
    """Houlton et al. (2008) / Fisher et al. (2010, FUN Eq. 6) BNF carbon cost [kg C (kg N)^-1].

    Peaks in efficiency at ~25.15 degC (~6.26 kg C / kg N) and increases steeply in cold
    boreal/tundra soils (~187 kg C / kg N at 0 degC), shutting down symbiotic BNF map-free.
    """
    tc = torch.clamp(t_soil_c, min=-20.0, max=50.0)
    g_t = BNF_COST_A + BNF_COST_B * tc * (1.0 - 0.5 * tc / BNF_COST_C)
    eff = torch.clamp(torch.exp(torch.clamp(g_t, min=-10.0, max=2.0)), min=1.0e-3)
    return torch.clamp(BNF_COST_S / eff, min=6.2, max=5000.0)


@dataclass
class FUN2CostResult:
    """FUN 2.0 5-pathway parallel-resistance N-acquisition carbon costs [kg C (kg N)^-1]."""

    c_acq: torch.Tensor
    dc_acq_df_ecm: torch.Tensor
    r_am: torch.Tensor
    r_ecm: torch.Tensor
    r_root: torch.Tensor
    r_resorb: torch.Tensor
    r_bnf: torch.Tensor


def _extract_surface_clay(soil_clay: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
    """Extract surface clay fraction [M] clamped to [0, 1] with uniform 0.25 fallback."""
    if soil_clay is None:
        return torch.full_like(ref, 0.25)
    c = soil_clay.to(device=ref.device, dtype=ref.dtype)
    if c.ndim == 2:
        c = c[0]
    return torch.clamp(torch.nan_to_num(c, nan=0.25, posinf=1.0, neginf=0.0), 0.0, 1.0)


def ensure_soil_microbes_state(
    lc: LandCarbonState,
    bio: BiosphereState | None,
    is_land: torch.Tensor,
) -> None:
    """Lazily initialize paired MIMICS-CN C & N pools and map-free f_ecm while conserving totals exactly."""
    _ensure_nitrogen_fields(lc, is_land)
    z1 = torch.zeros_like(lc.c_leaf)
    if lc.c_lit_m is None:
        assert lc.n_lit_fast is not None and lc.n_lit_slow is not None and lc.n_soil is not None
        assert lc.n_lit_fast_comp is not None and lc.n_lit_slow_comp is not None and lc.n_soil_comp is not None

        # Exact litter conservation: c_lit_m + c_lit_s == c_lit_fast + c_lit_slow
        lc.c_lit_m = (lc.c_lit_fast * is_land).clone()
        lc.c_lit_s = (lc.c_lit_slow * is_land).clone()
        lc.c_lit_m_comp = (lc.c_lit_fast_comp * is_land).clone()
        lc.c_lit_s_comp = (lc.c_lit_slow_comp * is_land).clone()
        lc.n_lit_m = (lc.n_lit_fast * is_land).clone()
        lc.n_lit_s = (lc.n_lit_slow * is_land).clone()
        lc.n_lit_m_comp = (lc.n_lit_fast_comp * is_land).clone()
        lc.n_lit_s_comp = (lc.n_lit_slow_comp * is_land).clone()

        # Exact soil conservation: c_som_p + c_som_c + c_som_a + c_mic_r + c_mic_k == c_soil.sum(dim=0)
        f_mic_r = 0.015
        f_mic_k = 0.025
        f_som_p = 0.450
        f_som_c = 0.360
        c_soil_tot = lc.c_soil.sum(dim=0) * is_land
        lc.c_mic_r = f_mic_r * c_soil_tot
        lc.c_mic_k = f_mic_k * c_soil_tot
        lc.c_som_p = f_som_p * c_soil_tot
        lc.c_som_c = f_som_c * c_soil_tot
        lc.c_som_a = (c_soil_tot - lc.c_mic_r - lc.c_mic_k - lc.c_som_p - lc.c_som_c) * is_land

        lc.c_mic_r_comp = z1.clone()
        lc.c_mic_k_comp = z1.clone()
        lc.c_som_p_comp = z1.clone()
        lc.c_som_c_comp = z1.clone()
        lc.c_som_a_comp = (lc.c_soil_comp.sum(dim=0) * is_land).clone()

        n_soil_tot = lc.n_soil.sum(dim=0) * is_land
        lc.n_mic_r = f_mic_r * n_soil_tot
        lc.n_mic_k = f_mic_k * n_soil_tot
        lc.n_som_p = f_som_p * n_soil_tot
        lc.n_som_c = f_som_c * n_soil_tot
        lc.n_som_a = (n_soil_tot - lc.n_mic_r - lc.n_mic_k - lc.n_som_p - lc.n_som_c) * is_land

        lc.n_mic_r_comp = z1.clone()
        lc.n_mic_k_comp = z1.clone()
        lc.n_som_p_comp = z1.clone()
        lc.n_som_c_comp = z1.clone()
        lc.n_som_a_comp = (lc.n_soil_comp.sum(dim=0) * is_land).clone()

        lc.myc_c_cost_kgc_m2s = z1.clone()
        lc.ecm_n_mine_kgn_m2s = z1.clone()
        lc.f_ecm_diag = torch.full_like(lc.c_leaf, MIMICS_F_ECM_INIT) * is_land

    if lc.myc_c_cost_kgc_m2s is None:
        lc.myc_c_cost_kgc_m2s = z1.clone()
    if lc.ecm_n_mine_kgn_m2s is None:
        lc.ecm_n_mine_kgn_m2s = z1.clone()
    if lc.f_ecm_diag is None:
        lc.f_ecm_diag = torch.full_like(lc.c_leaf, MIMICS_F_ECM_INIT) * is_land

    if bio is not None:
        if bio.f_ecm is None:
            bio.f_ecm = torch.full_like(lc.c_leaf, MIMICS_F_ECM_INIT) * is_land
        lc.f_ecm_diag = bio.f_ecm.clone()


def compute_fun2_mycorrhizal_cost(
    n_min: torch.Tensor,
    n_som_c: torch.Tensor,
    c_root: torch.Tensor,
    n_leaf: torch.Tensor,
    t_soil_c: torch.Tensor,
    f_ecm: torch.Tensor,
) -> FUN2CostResult:
    """Compute FUN 2.0 5-pathway parallel-resistance N-acquisition carbon cost [kg C (kg N)^-1].

    1 / C_acq = (1 - f_ecm) / R_AM(n_min)
              + f_ecm / R_ECM(n_som_c, n_min)
              + 1 / R_root(n_min, c_root)
              + 1 / R_resorb(n_leaf)
              + 1 / R_BNF(t_soil_c)

    References: Brzostek et al. (2014), Phillips et al. (2013), Steidinger et al. (2019).
    """
    n_min_s = torch.clamp(n_min, min=1.0e-6)
    n_som_c_s = torch.clamp(n_som_c, min=1.0e-6)
    c_root_s = torch.clamp(c_root, min=1.0e-4)
    n_leaf_s = torch.clamp(n_leaf, min=1.0e-5)
    fe = torch.clamp(f_ecm, 0.01, 0.99)

    r_am = torch.clamp(0.18 / n_min_s + 2.5, min=3.0, max=2000.0)
    eff_n_ecm = 0.025 * n_som_c_s + 0.45 * n_min_s
    r_ecm = torch.clamp(0.16 / torch.clamp(eff_n_ecm, min=1.0e-6) + 14.0, min=14.0, max=2000.0)
    r_root = torch.clamp(0.30 / (n_min_s * (0.25 + c_root_s)) + 8.0, min=8.0, max=3000.0)
    r_resorb = torch.clamp(0.15 / n_leaf_s + 4.0, min=4.0, max=500.0)
    r_bnf = compute_bnf_carbon_cost(t_soil_c)

    g_tot = (1.0 - fe) / r_am + fe / r_ecm + 1.0 / r_root + 1.0 / r_resorb + 1.0 / r_bnf
    c_acq = 1.0 / torch.clamp(g_tot, min=1.0e-6)
    dc_acq_df_ecm = -(c_acq * c_acq) * (1.0 / r_ecm - 1.0 / r_am)
    return FUN2CostResult(
        c_acq=c_acq,
        dc_acq_df_ecm=dc_acq_df_ecm,
        r_am=r_am,
        r_ecm=r_ecm,
        r_root=r_root,
        r_resorb=r_resorb,
        r_bnf=r_bnf,
    )


def _sync_soil_profile_from_microbes(lc: LandCarbonState, is_land: torch.Tensor) -> None:
    """Keep 5-layer c_soil/n_soil and c_lit_fast/slow views consistent with authoritative MIMICS-CN pools."""
    assert lc.c_lit_m is not None and lc.c_lit_s is not None
    assert lc.c_mic_r is not None and lc.c_mic_k is not None
    assert lc.c_som_p is not None and lc.c_som_c is not None and lc.c_som_a is not None
    assert lc.n_lit_m is not None and lc.n_lit_s is not None
    assert lc.n_mic_r is not None and lc.n_mic_k is not None
    assert lc.n_som_p is not None and lc.n_som_c is not None and lc.n_som_a is not None

    dev = lc.c_leaf.device
    dtype = lc.c_leaf.dtype
    dz = torch.tensor(SOIL_LAYER_DEPTHS, device=dev, dtype=dtype)
    z_mid = torch.cumsum(dz, dim=0) - 0.5 * dz
    w_z = torch.exp(-z_mid / 0.28) * dz
    w_z = (w_z / w_z.sum()).unsqueeze(1)

    c_tot_new = torch.clamp(lc.c_mic_r + lc.c_mic_k + lc.c_som_p + lc.c_som_c + lc.c_som_a, min=0.0) * is_land
    c_tot_old = lc.c_soil.sum(dim=0)
    c_scale = c_tot_new / torch.clamp(c_tot_old, min=1.0e-12)
    lc.c_soil = torch.where(
        (c_tot_old > 1.0e-12).unsqueeze(0),
        lc.c_soil * c_scale.unsqueeze(0),
        w_z * c_tot_new.unsqueeze(0),
    ) * is_land.unsqueeze(0)
    lc.c_lit_fast = lc.c_lit_m.clone()
    lc.c_lit_slow = lc.c_lit_s.clone()

    if lc.n_soil is not None:
        n_tot_new = torch.clamp(lc.n_mic_r + lc.n_mic_k + lc.n_som_p + lc.n_som_c + lc.n_som_a, min=0.0) * is_land
        n_tot_old = lc.n_soil.sum(dim=0)
        n_scale = n_tot_new / torch.clamp(n_tot_old, min=1.0e-12)
        lc.n_soil = torch.where(
            (n_tot_old > 1.0e-12).unsqueeze(0),
            lc.n_soil * n_scale.unsqueeze(0),
            w_z * n_tot_new.unsqueeze(0),
        ) * is_land.unsqueeze(0)
    lc.n_lit_fast = lc.n_lit_m.clone()
    lc.n_lit_slow = lc.n_lit_s.clone()


def step_soil_microbes_mimics_fun(
    lc: LandCarbonState,
    is_land: torch.Tensor,
    turn_l: torch.Tensor,
    turn_r: torch.Tensor,
    turn_w: torch.Tensor,
    nturn_l_lit: torch.Tensor,
    nturn_r_lit: torch.Tensor,
    nturn_w: torch.Tensor,
    t_soil_c: torch.Tensor,
    f_moist_0: torch.Tensor,
    f_freeze_0: torch.Tensor,
    n_min_avail_immob: torch.Tensor,
    dc_myc: torch.Tensor,
    n_ecm_mine: torch.Tensor,
    c_ecm_dep: torch.Tensor,
    fun_cost: FUN2CostResult,
    dt: float,
    *,
    slow_acc: float = 1.0,
    soil_clay: torch.Tensor | None = None,
    bio: BiosphereState | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance MIMICS-CN + CORPSE soil microbes and evolve FUN 2.0 f_ecm with exact C & N conservation.

    Returns (rh_mic_kg, dn_min_mic, f_ecm_new):
      - rh_mic_kg: Total heterotrophic + overflow respiration [kg C m^-2] over dt.
      - dn_min_mic: Net microbial mineral-N exchange (+ = mineralization, - = immobilization) [kg N m^-2].
      - f_ecm_new: Updated local ECM dominance in [0.01, 0.99] [-].
    """
    ensure_soil_microbes_state(lc, bio, is_land)
    assert lc.c_lit_m is not None and lc.c_lit_s is not None
    assert lc.c_mic_r is not None and lc.c_mic_k is not None
    assert lc.c_som_p is not None and lc.c_som_c is not None and lc.c_som_a is not None
    assert lc.c_lit_m_comp is not None and lc.c_lit_s_comp is not None
    assert lc.c_mic_r_comp is not None and lc.c_mic_k_comp is not None
    assert lc.c_som_p_comp is not None and lc.c_som_c_comp is not None and lc.c_som_a_comp is not None
    assert lc.n_lit_m is not None and lc.n_lit_s is not None
    assert lc.n_mic_r is not None and lc.n_mic_k is not None
    assert lc.n_som_p is not None and lc.n_som_c is not None and lc.n_som_a is not None
    assert lc.n_lit_m_comp is not None and lc.n_lit_s_comp is not None
    assert lc.n_mic_r_comp is not None and lc.n_mic_k_comp is not None
    assert lc.n_som_p_comp is not None and lc.n_som_c_comp is not None and lc.n_som_a_comp is not None
    assert lc.f_ecm_diag is not None

    dt_yr = float(dt) / SEC_PER_YEAR
    dt_yr_slow = dt_yr * max(float(slow_acc), 1.0)
    inv_dt = 1.0 / max(float(dt), 1.0)

    clay_top = _extract_surface_clay(soil_clay, lc.c_leaf)
    # Cotrufo et al. (2013) / Sulman et al. (2014): higher clay strengthens MAOM (SOM_p) protection
    f_phys = torch.clamp(0.15 + 0.65 * clay_top, 0.15, 0.80)

    f_t_env = torch.pow(torch.full_like(t_soil_c, SOIL_Q10), 0.1 * (t_soil_c - 25.0))
    env_m = f_t_env * f_moist_0 * f_freeze_0 * is_land

    # 1. Litterfall inputs + rhizosphere exudation (dc_myc) + ECM depolymerization (c_ecm_dep, n_ecm_mine)
    c_lm, c_lm_comp = _kahan_add(lc.c_lit_m, turn_l + turn_r + 0.40 * dc_myc, lc.c_lit_m_comp)
    c_ls, c_ls_comp = _kahan_add(lc.c_lit_s, turn_w, lc.c_lit_s_comp)
    c_sa, c_sa_comp = _kahan_add(lc.c_som_a, 0.60 * dc_myc + c_ecm_dep, lc.c_som_a_comp)
    c_sc, c_sc_comp = _kahan_add(lc.c_som_c, -c_ecm_dep, lc.c_som_c_comp)
    c_sp, c_sp_comp = lc.c_som_p, lc.c_som_p_comp
    c_mr, c_mr_comp = lc.c_mic_r, lc.c_mic_r_comp
    c_mk, c_mk_comp = lc.c_mic_k, lc.c_mic_k_comp

    n_lm, n_lm_comp = _kahan_add(lc.n_lit_m, nturn_l_lit + nturn_r_lit, lc.n_lit_m_comp)
    n_ls, n_ls_comp = _kahan_add(lc.n_lit_s, nturn_w, lc.n_lit_s_comp)
    n_sc, n_sc_comp = _kahan_add(lc.n_som_c, -n_ecm_mine, lc.n_som_c_comp)
    n_sa, n_sa_comp = lc.n_som_a, lc.n_som_a_comp
    n_sp, n_sp_comp = lc.n_som_p, lc.n_som_p_comp
    n_mr, n_mr_comp = lc.n_mic_r, lc.n_mic_r_comp
    n_mk, n_mk_comp = lc.n_mic_k, lc.n_mic_k_comp

    # 2. CORPSE rhizosphere priming multiplier driven by mycorrhizal/root C expenditure
    myc_rate_yr = dc_myc / max(dt_yr, 1.0e-12)
    prime_mult = 1.0 + torch.clamp(FUN2_CORPSE_PRIME_GAIN * myc_rate_yr, 0.0, 2.5)

    # 3. Reverse Michaelis-Menten substrate uptake by bacterial (MIC_r) & fungal (MIC_K) guilds
    mr_pos = torch.clamp(c_mr, min=0.0)
    mk_pos = torch.clamp(c_mk, min=0.0)
    mm_r = mr_pos / (MIMICS_KM_R + mr_pos)
    mm_k = mk_pos / (MIMICS_KM_K + mk_pos)

    def _split_uptake(
        c_sub: torch.Tensor,
        n_sub: torch.Tensor,
        v_r: float | torch.Tensor,
        v_k: float | torch.Tensor,
        dt_eff_yr: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_pos = torch.clamp(c_sub, min=0.0)
        n_pos = torch.clamp(n_sub, min=0.0)
        rate_r = v_r * env_m * mm_r
        rate_k = v_k * env_m * mm_k
        rate_tot = rate_r + rate_k
        frac_tot = -torch.expm1(-torch.clamp(rate_tot * dt_eff_yr, max=20.0))
        c_tot = frac_tot * c_pos
        w_r = torch.where(rate_tot > 1.0e-16, rate_r / torch.clamp(rate_tot, min=1.0e-16), torch.zeros_like(rate_tot))
        c_to_r = c_tot * w_r
        c_to_k = c_tot - c_to_r
        n_tot = frac_tot * n_pos
        n_to_r = n_tot * w_r
        n_to_k = n_tot - n_to_r
        return c_tot, c_to_r, c_to_k, n_tot, n_to_r, n_to_k

    c_lm_out, c_lm_r, c_lm_k, n_lm_out, n_lm_r, n_lm_k = _split_uptake(
        c_lm, n_lm, MIMICS_VMAX_R_YR, 0.25 * MIMICS_VMAX_K_YR, dt_yr
    )
    c_ls_out, c_ls_r, c_ls_k, n_ls_out, n_ls_r, n_ls_k = _split_uptake(
        c_ls, n_ls, 0.15 * MIMICS_VMAX_R_YR, 0.85 * MIMICS_VMAX_K_YR, dt_yr_slow
    )
    c_sa_out, c_sa_r, c_sa_k, n_sa_out, n_sa_r, n_sa_k = _split_uptake(
        c_sa, n_sa, 0.65 * MIMICS_VMAX_R_YR * prime_mult, 0.55 * MIMICS_VMAX_K_YR * prime_mult, dt_yr_slow
    )

    c_lm, c_lm_comp = _kahan_add(c_lm, -c_lm_out, c_lm_comp)
    c_ls, c_ls_comp = _kahan_add(c_ls, -c_ls_out, c_ls_comp)
    c_sa, c_sa_comp = _kahan_add(c_sa, -c_sa_out, c_sa_comp)
    n_lm, n_lm_comp = _kahan_add(n_lm, -n_lm_out, n_lm_comp)
    n_ls, n_ls_comp = _kahan_add(n_ls, -n_ls_out, n_ls_comp)
    n_sa, n_sa_comp = _kahan_add(n_sa, -n_sa_out, n_sa_comp)

    # 4. Physical desorption SOM_p -> SOM_a (slower at high clay) & chemical breakdown SOM_c -> SOM_a (primed)
    f_desorb = -torch.expm1(-torch.clamp(MIMICS_DESORB_YR * (1.0 - 0.55 * clay_top) * env_m * dt_yr_slow, max=20.0))
    f_break_c = -torch.expm1(-torch.clamp(MIMICS_SOMC_BREAK_YR * prime_mult * env_m * dt_yr_slow, max=20.0))
    dc_p2a = f_desorb * torch.clamp(c_sp, min=0.0)
    dn_p2a = f_desorb * torch.clamp(n_sp, min=0.0)
    dc_c2a = f_break_c * torch.clamp(c_sc, min=0.0)
    dn_c2a = f_break_c * torch.clamp(n_sc, min=0.0)

    c_sp, c_sp_comp = _kahan_add(c_sp, -dc_p2a, c_sp_comp)
    c_sc, c_sc_comp = _kahan_add(c_sc, -dc_c2a, c_sc_comp)
    c_sa, c_sa_comp = _kahan_add(c_sa, dc_p2a + dc_c2a, c_sa_comp)
    n_sp, n_sp_comp = _kahan_add(n_sp, -dn_p2a, n_sp_comp)
    n_sc, n_sc_comp = _kahan_add(n_sc, -dn_c2a, n_sc_comp)
    n_sa, n_sa_comp = _kahan_add(n_sa, dn_p2a + dn_c2a, n_sa_comp)

    # 5. Homeostatic assimilation (C:N_r=6, C:N_K=10, NUE=0.85) + overflow respiration / N mineralization
    cue_r = torch.clamp(MIMICS_CUE_R_BASE + MIMICS_CUE_T_SLOPE * (t_soil_c - 20.0), 0.25, 0.45)
    cue_k = torch.clamp(MIMICS_CUE_K_BASE + MIMICS_CUE_T_SLOPE * (t_soil_c - 20.0), 0.40, 0.60)
    immob_cap_each = 0.40 * torch.clamp(n_min_avail_immob, min=0.0) * is_land

    def _assimilate_guild(
        c_in: torch.Tensor,
        n_in: torch.Tensor,
        cue: torch.Tensor,
        cn_tgt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_pot = cue * c_in
        r_base = c_in - c_pot
        n_pot = MIMICS_NUE * n_in
        n_nue_loss = n_in - n_pot
        n_req = c_pot / cn_tgt
        n_surplus = torch.clamp(n_pot - n_req, min=0.0)
        n_deficit = torch.clamp(n_req - n_pot, min=0.0)
        n_immob = torch.minimum(n_deficit, immob_cap_each)
        n_grow = torch.where(n_pot >= n_req, n_req, n_pot + n_immob)
        c_grow = torch.where(n_pot >= n_req, c_pot, torch.minimum(c_pot, n_grow * cn_tgt))
        r_overflow = c_pot - c_grow
        r_tot = r_base + r_overflow
        dn_min_g = n_nue_loss + n_surplus - n_immob
        return c_grow, n_grow, r_tot, dn_min_g

    c_in_r = c_lm_r + c_ls_r + c_sa_r
    c_in_k = c_lm_k + c_ls_k + c_sa_k
    n_in_r = n_lm_r + n_ls_r + n_sa_r
    n_in_k = n_lm_k + n_ls_k + n_sa_k

    c_gr_r, n_gr_r, r_tot_r, dn_min_r = _assimilate_guild(c_in_r, n_in_r, cue_r, MIMICS_CN_MIC_R)
    c_gr_k, n_gr_k, r_tot_k, dn_min_k = _assimilate_guild(c_in_k, n_in_k, cue_k, MIMICS_CN_MIC_K)

    c_mr, c_mr_comp = _kahan_add(c_mr, c_gr_r, c_mr_comp)
    c_mk, c_mk_comp = _kahan_add(c_mk, c_gr_k, c_mk_comp)
    n_mr, n_mr_comp = _kahan_add(n_mr, n_gr_r, n_mr_comp)
    n_mk, n_mk_comp = _kahan_add(n_mk, n_gr_k, n_mk_comp)

    slow_acc_f = max(float(slow_acc), 1.0)
    if slow_acc_f > 1.0:
        inv_sa = 1.0 / slow_acc_f
        f_sr = (c_ls_r + c_sa_r) / torch.clamp(c_in_r, min=1.0e-30)
        f_sk = (c_ls_k + c_sa_k) / torch.clamp(c_in_k, min=1.0e-30)
        rh_mic_kg = r_tot_r * ((1.0 - f_sr) + f_sr * inv_sa) + r_tot_k * ((1.0 - f_sk) + f_sk * inv_sa)
        fn_sr = (n_ls_r + n_sa_r) / torch.clamp(n_in_r, min=1.0e-30)
        fn_sk = (n_ls_k + n_sa_k) / torch.clamp(n_in_k, min=1.0e-30)
        dn_min_mic = dn_min_r * ((1.0 - fn_sr) + fn_sr * inv_sa) + dn_min_k * ((1.0 - fn_sk) + fn_sk * inv_sa)
    else:
        rh_mic_kg = r_tot_r + r_tot_k
        dn_min_mic = dn_min_r + dn_min_k

    # 6. Density-dependent microbial turnover (beta = 1.5) & clay-protected MAOM (SOM_p) stabilization
    k_turn_r = (1.0 / MIMICS_TAU_MIC_R_YR) * torch.pow(
        torch.clamp(torch.clamp(c_mr, min=0.0) / MIMICS_MIC_REF, min=0.05, max=25.0),
        MIMICS_BETA_DENS - 1.0,
    )
    k_turn_k = (1.0 / MIMICS_TAU_MIC_K_YR) * torch.pow(
        torch.clamp(torch.clamp(c_mk, min=0.0) / MIMICS_MIC_REF, min=0.05, max=25.0),
        MIMICS_BETA_DENS - 1.0,
    )
    f_turn_r = -torch.expm1(-torch.clamp(k_turn_r * env_m * dt_yr, max=20.0))
    f_turn_k = -torch.expm1(-torch.clamp(k_turn_k * env_m * dt_yr, max=20.0))

    dc_nec_r = f_turn_r * torch.clamp(c_mr, min=0.0)
    dn_nec_r = f_turn_r * torch.clamp(n_mr, min=0.0)
    dc_nec_k = f_turn_k * torch.clamp(c_mk, min=0.0)
    dn_nec_k = f_turn_k * torch.clamp(n_mk, min=0.0)

    c_mr, c_mr_comp = _kahan_add(c_mr, -dc_nec_r, c_mr_comp)
    c_mk, c_mk_comp = _kahan_add(c_mk, -dc_nec_k, c_mk_comp)
    n_mr, n_mr_comp = _kahan_add(n_mr, -dn_nec_r, n_mr_comp)
    n_mk, n_mk_comp = _kahan_add(n_mk, -dn_nec_k, n_mk_comp)

    f_chem_r = (1.0 - f_phys) * 0.30
    f_chem_k = (1.0 - f_phys) * 0.50
    dc_to_p = f_phys * (dc_nec_r + dc_nec_k)
    dc_to_c = f_chem_r * dc_nec_r + f_chem_k * dc_nec_k
    dc_to_a = (dc_nec_r + dc_nec_k) - dc_to_p - dc_to_c

    dn_to_p = f_phys * (dn_nec_r + dn_nec_k)
    dn_to_c = f_chem_r * dn_nec_r + f_chem_k * dn_nec_k
    dn_to_a = (dn_nec_r + dn_nec_k) - dn_to_p - dn_to_c

    c_sp, c_sp_comp = _kahan_add(c_sp, dc_to_p, c_sp_comp)
    c_sc, c_sc_comp = _kahan_add(c_sc, dc_to_c, c_sc_comp)
    c_sa, c_sa_comp = _kahan_add(c_sa, dc_to_a, c_sa_comp)
    n_sp, n_sp_comp = _kahan_add(n_sp, dn_to_p, n_sp_comp)
    n_sc, n_sc_comp = _kahan_add(n_sc, dn_to_c, n_sc_comp)
    n_sa, n_sa_comp = _kahan_add(n_sa, dn_to_a, n_sa_comp)

    # 7. Evolve local ECM dominance f_ecm down -dC_acq/df_ecm with tau_sym = 5 yr
    f_ecm_prev = (
        bio.f_ecm
        if (bio is not None and bio.f_ecm is not None)
        else lc.f_ecm_diag
    )
    alpha_sym = -math.expm1(-dt_yr / FUN2_TAU_SYM_YR)
    f_ecm_dir = torch.clamp(0.5 + 0.5 * torch.tanh(-fun_cost.dc_acq_df_ecm * 2.5), 0.01, 0.99)
    f_ecm_new = torch.where(
        is_land > 0.5,
        torch.clamp(f_ecm_prev + alpha_sym * (f_ecm_dir - f_ecm_prev), 0.01, 0.99),
        torch.zeros_like(f_ecm_prev),
    )

    # Commit state & diagnostics
    lc.c_lit_m = torch.clamp(c_lm, min=0.0) * is_land
    lc.c_lit_s = torch.clamp(c_ls, min=0.0) * is_land
    lc.c_mic_r = torch.clamp(c_mr, min=0.0) * is_land
    lc.c_mic_k = torch.clamp(c_mk, min=0.0) * is_land
    lc.c_som_p = torch.clamp(c_sp, min=0.0) * is_land
    lc.c_som_c = torch.clamp(c_sc, min=0.0) * is_land
    lc.c_som_a = torch.clamp(c_sa, min=0.0) * is_land
    lc.c_lit_m_comp = c_lm_comp * is_land
    lc.c_lit_s_comp = c_ls_comp * is_land
    lc.c_mic_r_comp = c_mr_comp * is_land
    lc.c_mic_k_comp = c_mk_comp * is_land
    lc.c_som_p_comp = c_sp_comp * is_land
    lc.c_som_c_comp = c_sc_comp * is_land
    lc.c_som_a_comp = c_sa_comp * is_land

    lc.n_lit_m = torch.clamp(n_lm, min=0.0) * is_land
    lc.n_lit_s = torch.clamp(n_ls, min=0.0) * is_land
    lc.n_mic_r = torch.clamp(n_mr, min=0.0) * is_land
    lc.n_mic_k = torch.clamp(n_mk, min=0.0) * is_land
    lc.n_som_p = torch.clamp(n_sp, min=0.0) * is_land
    lc.n_som_c = torch.clamp(n_sc, min=0.0) * is_land
    lc.n_som_a = torch.clamp(n_sa, min=0.0) * is_land
    lc.n_lit_m_comp = n_lm_comp * is_land
    lc.n_lit_s_comp = n_ls_comp * is_land
    lc.n_mic_r_comp = n_mr_comp * is_land
    lc.n_mic_k_comp = n_mk_comp * is_land
    lc.n_som_p_comp = n_sp_comp * is_land
    lc.n_som_c_comp = n_sc_comp * is_land
    lc.n_som_a_comp = n_sa_comp * is_land

    lc.myc_c_cost_kgc_m2s = dc_myc * inv_dt
    lc.ecm_n_mine_kgn_m2s = n_ecm_mine * inv_dt
    lc.f_ecm_diag = f_ecm_new
    if bio is not None:
        bio.f_ecm = f_ecm_new

    _sync_soil_profile_from_microbes(lc, is_land)
    return rh_mic_kg, dn_min_mic, f_ecm_new


def equilibrate_langmuir_p_sol_lab(
    p_sol: torch.Tensor,
    p_lab: torch.Tensor,
    s_max: torch.Tensor | float,
    k_s: torch.Tensor | float = P_LANGMUIR_KS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical quadratic Langmuir equilibrium P_lab = S_max * P_sol / (K_s + P_sol).

    Uses the cancellation-free Citardauq root branch and float64 intermediates on CPU/CUDA
    so total (P_sol + P_lab) is conserved to < 1e-12 (float64) or < 1e-6 (float32).
    """
    orig_dtype = p_sol.dtype
    dev = p_sol.device
    use_f64 = (orig_dtype == torch.float64) or (dev.type in ("cpu", "cuda"))
    work_dtype = torch.float64 if use_f64 else torch.float32

    ps = torch.clamp(p_sol.to(work_dtype), min=0.0)
    pl = torch.clamp(p_lab.to(work_dtype), min=0.0)
    tot = ps + pl
    sm = (
        torch.clamp(s_max.to(device=dev, dtype=work_dtype), min=0.0)
        if isinstance(s_max, torch.Tensor)
        else torch.full_like(tot, max(float(s_max), 0.0))
    )
    ks = (
        torch.clamp(k_s.to(device=dev, dtype=work_dtype), min=1.0e-12)
        if isinstance(k_s, torch.Tensor)
        else torch.full_like(tot, max(float(k_s), 1.0e-12))
    )

    b = ks + sm - tot
    disc = torch.clamp(b * b + 4.0 * tot * ks, min=0.0)
    sqrt_d = torch.sqrt(disc)
    ps_pos_b = (2.0 * tot * ks) / torch.clamp(b + sqrt_d, min=1.0e-30)
    ps_neg_b = 0.5 * (-b + sqrt_d)
    ps_eq = torch.where(b >= 0.0, ps_pos_b, ps_neg_b)
    ps_eq = torch.clamp(ps_eq, torch.zeros_like(tot), tot)
    pl_eq = tot - ps_eq
    return ps_eq.to(orig_dtype), pl_eq.to(orig_dtype)


def ensure_land_phosphorus_state(
    lc: LandCarbonState,
    is_land: torch.Tensor,
    soil_clay: torch.Tensor | None = None,
) -> None:
    """Lazily initialize terrestrial C-N-P pools & Langmuir-equilibrated inorganic P pools."""
    z1 = torch.zeros_like(lc.c_leaf)
    if lc.p_leaf is None:
        clay_top = _extract_surface_clay(soil_clay, lc.c_leaf)
        s_max = P_LANGMUIR_SMAX_BASE + P_LANGMUIR_SMAX_CLAY * clay_top

        lc.p_leaf = (torch.clamp(lc.c_leaf, min=0.0) / CP_LEAF_TARGET) * is_land
        lc.p_root = (torch.clamp(lc.c_root, min=0.0) / CP_ROOT_TARGET) * is_land
        lc.p_wood = (torch.clamp(lc.c_wood, min=0.0) / CP_WOOD_TARGET) * is_land
        lc.p_lit_fast = (torch.clamp(lc.c_lit_fast, min=0.0) / CP_LIT_FAST_TARGET) * is_land
        lc.p_lit_slow = (torch.clamp(lc.c_lit_slow, min=0.0) / CP_LIT_SLOW_TARGET) * is_land
        lc.p_soil = (torch.clamp(lc.c_soil.sum(dim=0), min=0.0) / CP_SOIL_TARGET) * is_land

        p_sol0, p_lab0 = equilibrate_langmuir_p_sol_lab(P_SOL_INIT * is_land, P_LAB_INIT * is_land, s_max, P_LANGMUIR_KS)
        lc.p_sol = p_sol0 * is_land
        lc.p_lab = p_lab0 * is_land
        lc.p_sec = P_SEC_INIT * is_land
        lc.p_occ = P_OCC_INIT * is_land

        lc.p_leaf_comp = z1.clone()
        lc.p_root_comp = z1.clone()
        lc.p_wood_comp = z1.clone()
        lc.p_lit_fast_comp = z1.clone()
        lc.p_lit_slow_comp = z1.clone()
        lc.p_soil_comp = z1.clone()
        lc.p_sol_comp = z1.clone()
        lc.p_lab_comp = z1.clone()
        lc.p_sec_comp = z1.clone()
        lc.p_occ_comp = z1.clone()

        lc.p_uptake_kgp_m2s = z1.clone()
        lc.p_biomin_kgp_m2s = z1.clone()
        lc.p_leach_kgp_m2s = z1.clone()
        lc.p_weath_kgp_m2s = z1.clone()
        lc.p_dep_kgp_m2s = z1.clone()

    if lc.c_lit_m is not None and lc.p_lit_m is None:
        assert lc.p_lit_fast is not None and lc.p_lit_slow is not None and lc.p_soil is not None
        assert lc.p_lit_fast_comp is not None and lc.p_lit_slow_comp is not None and lc.p_soil_comp is not None
        lc.p_lit_m = lc.p_lit_fast.clone()
        lc.p_lit_s = lc.p_lit_slow.clone()
        lc.p_lit_m_comp = lc.p_lit_fast_comp.clone()
        lc.p_lit_s_comp = lc.p_lit_slow_comp.clone()
        f_mr, f_mk, f_sp, f_sc = 0.025, 0.035, 0.45, 0.30
        p_st = lc.p_soil * is_land
        lc.p_mic_r = f_mr * p_st
        lc.p_mic_k = f_mk * p_st
        lc.p_som_p = f_sp * p_st
        lc.p_som_c = f_sc * p_st
        lc.p_som_a = (p_st - lc.p_mic_r - lc.p_mic_k - lc.p_som_p - lc.p_som_c) * is_land
        lc.p_mic_r_comp = z1.clone()
        lc.p_mic_k_comp = z1.clone()
        lc.p_som_p_comp = z1.clone()
        lc.p_som_c_comp = z1.clone()
        lc.p_som_a_comp = lc.p_soil_comp.clone()


def step_land_phosphorus(
    lc: LandCarbonState,
    is_land: torch.Tensor,
    f_turn_l: torch.Tensor,
    f_turn_r: torch.Tensor,
    f_turn_w: torch.Tensor,
    pos_in: torch.Tensor,
    f_leaf: torch.Tensor,
    f_root: torch.Tensor,
    f_wood: torch.Tensor,
    t_soil_c: torch.Tensor,
    f_moist_0: torch.Tensor,
    f_freeze_0: torch.Tensor,
    sat_frac_0: torch.Tensor,
    dt: float,
    *,
    slow_acc: float = 1.0,
    soil_clay: torch.Tensor | None = None,
    dust_dep_kgm2s: torch.Tensor | None = None,
    p_weath_kgp_m2s: torch.Tensor | None = None,
    bio: BiosphereState | None = None,
    close_p_box: bool = False,
    burn_frac_lit: torch.Tensor | None = None,
    burn_frac_lits: torch.Tensor | None = None,
    burn_frac_leaf: torch.Tensor | None = None,
    burn_frac_wood: torch.Tensor | None = None,
) -> None:
    """Advance terrestrial C-N-P pools, phosphatase mineralization, & exact Langmuir equilibrium.

    References: Wang et al. (2010, CASA-CNP), Yang et al. (2014, CLM-CNP).
    """
    ensure_land_phosphorus_state(lc, is_land, soil_clay=soil_clay)
    assert lc.p_leaf is not None and lc.p_root is not None and lc.p_wood is not None
    assert lc.p_lit_fast is not None and lc.p_lit_slow is not None and lc.p_soil is not None
    assert lc.p_sol is not None and lc.p_lab is not None and lc.p_sec is not None and lc.p_occ is not None
    assert lc.p_leaf_comp is not None and lc.p_root_comp is not None and lc.p_wood_comp is not None
    assert lc.p_lit_fast_comp is not None and lc.p_lit_slow_comp is not None and lc.p_soil_comp is not None
    assert lc.p_sol_comp is not None and lc.p_lab_comp is not None
    assert lc.p_sec_comp is not None and lc.p_occ_comp is not None

    dt_yr = float(dt) / SEC_PER_YEAR
    dt_yr_slow = dt_yr * max(float(slow_acc), 1.0)
    inv_dt = 1.0 / max(float(dt), 1.0)

    clay_top = _extract_surface_clay(soil_clay, lc.c_leaf)
    s_max = P_LANGMUIR_SMAX_BASE + P_LANGMUIR_SMAX_CLAY * clay_top
    f_t_soil = torch.pow(torch.full_like(t_soil_c, SOIL_Q10), 0.1 * (t_soil_c - 25.0))
    env_p = f_t_soil * f_moist_0 * f_freeze_0 * is_land

    # 1. Vegetation P turnover with internal foliar/root resorption
    p_l_pos = torch.clamp(lc.p_leaf, min=0.0)
    p_r_pos = torch.clamp(lc.p_root, min=0.0)
    p_w_pos = torch.clamp(lc.p_wood, min=0.0)
    pturn_l = f_turn_l * p_l_pos * is_land
    pturn_r = f_turn_r * p_r_pos * is_land
    pturn_w = f_turn_w * p_w_pos * is_land
    p_retrans = P_RETRANS_LEAF * pturn_l + P_RETRANS_ROOT * pturn_r
    pturn_l_lit = pturn_l - P_RETRANS_LEAF * pturn_l
    pturn_r_lit = pturn_r - P_RETRANS_ROOT * pturn_r

    # 2. Plant P demand (new growth + 60-day stoichiometric deficit) & root uptake from p_sol
    f_upt = -math.expm1(-float(dt) / (60.0 * C.SECONDS_PER_DAY))
    d_pl_def = torch.clamp(torch.clamp(lc.c_leaf, min=0.0) / CP_LEAF_TARGET - p_l_pos, min=0.0) * f_upt
    d_pr_def = torch.clamp(torch.clamp(lc.c_root, min=0.0) / CP_ROOT_TARGET - p_r_pos, min=0.0) * f_upt
    d_pw_def = torch.clamp(torch.clamp(lc.c_wood, min=0.0) / CP_WOOD_TARGET - p_w_pos, min=0.0) * f_upt
    w_pl = (pos_in * (f_leaf / CP_LEAF_TARGET) + d_pl_def) * is_land
    w_pr = (pos_in * (f_root / CP_ROOT_TARGET) + d_pr_def) * is_land
    w_pw = (pos_in * (f_wood / CP_WOOD_TARGET) + d_pw_def) * is_land
    d_p_gross = w_pl + w_pr + w_pw
    d_p_net = torch.clamp(d_p_gross - p_retrans, min=0.0)

    root_eff = torch.clamp(lc.c_root, min=0.0) / (torch.clamp(lc.c_root, min=0.0) + N_ROOT_HALF_SAT)
    k_p_up = P_UPTAKE_K_YR * f_moist_0 * f_freeze_0 * root_eff
    f_p_up = -torch.expm1(-torch.clamp(k_p_up * dt_yr, max=20.0))
    u_p_sol = torch.minimum(d_p_net, f_p_up * torch.clamp(lc.p_sol, min=0.0)) * is_land

    p_sup = p_retrans + u_p_sol
    w_psum = torch.clamp(d_p_gross, min=1.0e-18)
    p_in_l = p_sup * (w_pl / w_psum)
    p_in_r = p_sup * (w_pr / w_psum)
    p_in_w = p_sup - p_in_l - p_in_r

    p_leaf_1, pl_comp = _kahan_add(lc.p_leaf, p_in_l - pturn_l, lc.p_leaf_comp)
    p_root_1, pr_comp = _kahan_add(lc.p_root, p_in_r - pturn_r, lc.p_root_comp)
    p_wood_1, pw_comp = _kahan_add(lc.p_wood, p_in_w - pturn_w, lc.p_wood_comp)

    # 3. Litter & organic P mineralization + phosphatase biochemical mineralization
    p_lf_m, plf_comp = _kahan_add(lc.p_lit_fast, pturn_l_lit + pturn_r_lit, lc.p_lit_fast_comp)
    p_ls_m, pls_comp = _kahan_add(lc.p_lit_slow, pturn_w, lc.p_lit_slow_comp)
    f_min_lf = -torch.expm1(-torch.clamp((dt_yr / TAU_LIT_FAST_YR) * env_p, max=20.0))
    f_min_ls = -torch.expm1(-torch.clamp((dt_yr_slow / TAU_LIT_SLOW_YR) * env_p, max=20.0))
    dec_plf = f_min_lf * torch.clamp(p_lf_m, min=0.0)
    dec_pls = f_min_ls * torch.clamp(p_ls_m, min=0.0)
    p_lf_1, plf_comp = _kahan_add(p_lf_m, -dec_plf, plf_comp)
    p_ls_1, pls_comp = _kahan_add(p_ls_m, -dec_pls, pls_comp)

    p_lit_to_soil = 0.15 * (dec_plf + dec_pls)
    p_lit_to_sol = (dec_plf + dec_pls) - p_lit_to_soil

    phi_p_prev = (
        torch.clamp(bio.phi_p, 0.25, 1.0)
        if (bio is not None and bio.phi_p is not None)
        else torch.ones_like(lc.c_leaf)
    )
    p_lim_fac = 1.0 - phi_p_prev
    p_need_fac = torch.where(
        d_p_net > 1.0e-14,
        torch.clamp((d_p_net - u_p_sol) / torch.clamp(d_p_net, min=1.0e-14), 0.0, 1.0),
        torch.zeros_like(d_p_net),
    )
    k_soil_min = (1.0 / (1.5 * TAU_SOIL_BASE_YR)) * env_p
    k_biomin = P_BIOMIN_MAX_YR * (0.15 + 0.85 * torch.maximum(p_lim_fac, p_need_fac)) * env_p
    k_soil_tot = k_soil_min + k_biomin
    f_soil_loss = -torch.expm1(-torch.clamp(k_soil_tot * dt_yr_slow, max=20.0))

    p_soil_m, ps_comp = _kahan_add(lc.p_soil, p_lit_to_soil, lc.p_soil_comp)
    p_soil_rel = f_soil_loss * torch.clamp(p_soil_m, min=0.0)
    p_biomin = torch.where(
        k_soil_tot > 1.0e-16,
        p_soil_rel * (k_biomin / torch.clamp(k_soil_tot, min=1.0e-16)),
        torch.zeros_like(p_soil_rel),
    )
    p_soil_1, ps_comp = _kahan_add(p_soil_m, -p_soil_rel, ps_comp)

    # 4. Non-volatile wildfire ash P return to p_sol (exact closure)
    p_ash = torch.zeros_like(lc.p_sol)
    if burn_frac_lit is not None:
        b = torch.clamp(burn_frac_lit, 0.0, 1.0) * torch.clamp(p_lf_1, min=0.0)
        p_lf_1, plf_comp = _kahan_add(p_lf_1, -b, plf_comp)
        p_ash = p_ash + b
    if burn_frac_lits is not None:
        b = torch.clamp(burn_frac_lits, 0.0, 1.0) * torch.clamp(p_ls_1, min=0.0)
        p_ls_1, pls_comp = _kahan_add(p_ls_1, -b, pls_comp)
        p_ash = p_ash + b
    if burn_frac_leaf is not None:
        b = torch.clamp(burn_frac_leaf, 0.0, 1.0) * torch.clamp(p_leaf_1, min=0.0)
        p_leaf_1, pl_comp = _kahan_add(p_leaf_1, -b, pl_comp)
        p_ash = p_ash + b
    if burn_frac_wood is not None:
        b = torch.clamp(burn_frac_wood, 0.0, 1.0) * torch.clamp(p_wood_1, min=0.0)
        p_wood_1, pw_comp = _kahan_add(p_wood_1, -b, pw_comp)
        p_ash = p_ash + b

    # 5. External inputs (dust P deposition, lithologic weathering) & leaching loss
    p_dep = (
        P_DUST_FRAC * torch.clamp(dust_dep_kgm2s, min=0.0) * float(dt) * is_land
        if dust_dep_kgm2s is not None
        else torch.zeros_like(lc.p_sol)
    )
    if p_weath_kgp_m2s is not None:
        p_weath = torch.clamp(p_weath_kgp_m2s, min=0.0) * float(dt) * is_land
    elif not close_p_box:
        p_weath = P_WEATH_BASE_YR * env_p * dt_yr * is_land
    else:
        p_weath = torch.zeros_like(lc.p_sol)

    dp_sol_bio = p_lit_to_sol + p_soil_rel + p_ash + p_dep + p_weath - u_p_sol
    p_sol_1, psol_comp = _kahan_add(lc.p_sol, dp_sol_bio, lc.p_sol_comp)

    if not close_p_box:
        wet_leach = torch.clamp((sat_frac_0 - 0.35) / 0.65, 0.0, 1.0) * f_freeze_0
        f_leach = -torch.expm1(-torch.clamp(P_LEACH_RATE_YR * wet_leach * dt_yr, max=20.0))
        p_leach = f_leach * torch.clamp(p_sol_1, min=0.0) * is_land
        p_sol_1, psol_comp = _kahan_add(p_sol_1, -p_leach, psol_comp)
    else:
        p_leach = torch.zeros_like(lc.p_sol)

    # 6. Fast quadratic Langmuir equilibrium (p_sol <-> p_lab) + slow p_lab <-> p_sec -> p_occ
    p_sol_eq1, p_lab_eq1 = equilibrate_langmuir_p_sol_lab(p_sol_1, lc.p_lab, s_max, P_LANGMUIR_KS)
    dp_sol_eq1 = p_sol_eq1 - p_sol_1
    p_sol_2, psol_comp = _kahan_add(p_sol_1, dp_sol_eq1, psol_comp)
    p_lab_2, plab_comp = _kahan_add(lc.p_lab, -dp_sol_eq1, lc.p_lab_comp)

    f_l2s = -math.expm1(-min(P_LAB_TO_SEC_YR * dt_yr_slow, 20.0))
    p_l2s = f_l2s * torch.clamp(p_lab_2, min=0.0) * is_land
    s_rate_tot = P_SEC_TO_LAB_YR + P_SEC_TO_OCC_YR
    f_s_out = -math.expm1(-min(s_rate_tot * dt_yr_slow, 20.0))
    p_s_out = f_s_out * torch.clamp(lc.p_sec, min=0.0) * is_land
    p_s2l = p_s_out * (P_SEC_TO_LAB_YR / s_rate_tot)
    p_s2o = p_s_out - p_s2l

    p_lab_3, plab_comp = _kahan_add(p_lab_2, p_s2l - p_l2s, plab_comp)
    p_sec_1, psec_comp = _kahan_add(lc.p_sec, p_l2s - p_s_out, lc.p_sec_comp)
    p_occ_1, pocc_comp = _kahan_add(lc.p_occ, p_s2o, lc.p_occ_comp)

    # Re-equilibrate (p_sol, p_lab) onto exact Langmuir isotherm while preserving p_sol + p_lab
    p_sol_eq2, _ = equilibrate_langmuir_p_sol_lab(p_sol_2, p_lab_3, s_max, P_LANGMUIR_KS)
    dp_sol_eq2 = p_sol_eq2 - p_sol_2
    p_sol_new, psol_comp = _kahan_add(p_sol_2, dp_sol_eq2, psol_comp)
    p_lab_new, plab_comp = _kahan_add(p_lab_3, -dp_sol_eq2, plab_comp)

    # Commit P pools & sync optional microbe-coupled organic P views
    lc.p_leaf = torch.clamp(p_leaf_1, min=0.0) * is_land
    lc.p_root = torch.clamp(p_root_1, min=0.0) * is_land
    lc.p_wood = torch.clamp(p_wood_1, min=0.0) * is_land
    lc.p_lit_fast = torch.clamp(p_lf_1, min=0.0) * is_land
    lc.p_lit_slow = torch.clamp(p_ls_1, min=0.0) * is_land
    lc.p_soil = torch.clamp(p_soil_1, min=0.0) * is_land
    lc.p_sol = torch.clamp(p_sol_new, min=0.0) * is_land
    lc.p_lab = torch.clamp(p_lab_new, min=0.0) * is_land
    lc.p_sec = torch.clamp(p_sec_1, min=0.0) * is_land
    lc.p_occ = torch.clamp(p_occ_1, min=0.0) * is_land

    lc.p_leaf_comp = pl_comp * is_land
    lc.p_root_comp = pr_comp * is_land
    lc.p_wood_comp = pw_comp * is_land
    lc.p_lit_fast_comp = plf_comp * is_land
    lc.p_lit_slow_comp = pls_comp * is_land
    lc.p_soil_comp = ps_comp * is_land
    lc.p_sol_comp = psol_comp * is_land
    lc.p_lab_comp = plab_comp * is_land
    lc.p_sec_comp = psec_comp * is_land
    lc.p_occ_comp = pocc_comp * is_land

    if lc.p_lit_m is not None and lc.p_mic_r is not None and lc.p_som_a is not None:
        assert lc.p_mic_k is not None and lc.p_som_p is not None and lc.p_som_c is not None
        lc.p_lit_m = lc.p_lit_fast.clone()
        lc.p_lit_s = lc.p_lit_slow.clone()
        lc.p_lit_m_comp = lc.p_lit_fast_comp.clone()
        lc.p_lit_s_comp = lc.p_lit_slow_comp.clone()
        p_org_old = lc.p_mic_r + lc.p_mic_k + lc.p_som_p + lc.p_som_c + lc.p_som_a
        scale_p = torch.where(
            p_org_old > 1.0e-12,
            lc.p_soil / torch.clamp(p_org_old, min=1.0e-12),
            torch.zeros_like(lc.p_soil),
        )
        lc.p_mic_r = lc.p_mic_r * scale_p
        lc.p_mic_k = lc.p_mic_k * scale_p
        lc.p_som_p = lc.p_som_p * scale_p
        lc.p_som_c = lc.p_som_c * scale_p
        lc.p_som_a = (lc.p_soil - lc.p_mic_r - lc.p_mic_k - lc.p_som_p - lc.p_som_c) * is_land

    lc.p_uptake_kgp_m2s = u_p_sol * inv_dt
    lc.p_biomin_kgp_m2s = p_biomin * inv_dt
    lc.p_leach_kgp_m2s = p_leach * inv_dt
    lc.p_weath_kgp_m2s = p_weath * inv_dt
    lc.p_dep_kgp_m2s = p_dep * inv_dt

    # 7. Foliar N:P sufficiency factor phi_p in [0.25, 1.0] (1.0 for N:P <= 16; declines for N:P > 16)
    if bio is not None and lc.n_leaf is not None:
        has_veg_p = (lc.p_leaf > 1.0e-10) & (is_land > 0.5)
        np_leaf = torch.clamp(lc.n_leaf, min=0.0) / torch.clamp(lc.p_leaf, min=1.0e-10)
        phi_p_inst = torch.where(
            np_leaf <= NP_LEAF_OPT_HI,
            torch.ones_like(np_leaf),
            torch.clamp(NP_LEAF_OPT_HI / torch.clamp(np_leaf, min=NP_LEAF_OPT_HI), 0.25, 1.0),
        )
        phi_p_tgt = torch.where(has_veg_p, phi_p_inst, torch.ones_like(phi_p_inst))
        if bio.phi_p is None:
            bio.phi_p = phi_p_tgt
        else:
            alpha_p = -math.expm1(-float(dt) / (PHI_N_EMA_DAYS * C.SECONDS_PER_DAY))
            bio.phi_p = torch.where(
                is_land > 0.5,
                torch.clamp((1.0 - alpha_p) * bio.phi_p + alpha_p * phi_p_tgt, 0.25, 1.0),
                torch.ones_like(bio.phi_p),
            )


def _sync_lai_and_shed_excess_leaf(
    lc: LandCarbonState,
    bio: BiosphereState | None,
    surf_type: torch.Tensor,
    f_evg: torch.Tensor | None,
    dt: float,
    enable_nitrogen: bool,
) -> None:
    """Enforce downward-only leaf-carbon cap on EEO LAI and shed excess leaf C/N cleanly on senescence."""
    if bio is None:
        return
    is_land_b = surf_type == SURF_LAND
    is_land_f = is_land_b.to(lc.c_leaf.dtype)
    fevg_c = torch.clamp(f_evg, 0.0, 1.0) if f_evg is not None else torch.full_like(lc.c_leaf, 0.5)
    lma_eff = 0.045 + 0.055 * fevg_c
    relax_lc = -math.expm1(-float(dt) / (15.0 * 86400.0))

    # NSC root-reserve remobilization during spring/wet-season leaf flush (strict C & N conservation)
    # Pioneer seedling germination unlock (eliminates c_root == 0 -> LAI == 0 absorbing desert deadlock;
    # transfers <= 1e-3 kgC m^-2 conservatively from c_lit_fast or surface c_soil into pioneer leaves & fine roots)
    c_leaf_cur = torch.clamp(torch.nan_to_num(lc.c_leaf, nan=0.0, posinf=150.0, neginf=0.0), 0.0, 150.0)
    c_lit_pos = torch.clamp(torch.nan_to_num(lc.c_lit_fast, nan=0.0, posinf=150.0, neginf=0.0), 0.0, 150.0)
    c_soil0_pos = torch.clamp(torch.nan_to_num(lc.c_soil[0], nan=0.0, posinf=500.0, neginf=0.0), 0.0, 500.0)
    pioneer_need = is_land_b & (torch.clamp(lc.c_root, min=0.0) < 8.0e-3) & (bio.lai > 1.0e-3)
    from_lit = pioneer_need & (c_lit_pos > 2.0e-3)
    from_soil = pioneer_need & (~from_lit) & (c_soil0_pos > 2.0e-3)
    d_c_lit = torch.where(
        from_lit,
        torch.minimum(torch.full_like(c_leaf_cur, 1.0e-3), 0.25 * c_lit_pos),
        torch.zeros_like(c_leaf_cur),
    ) * is_land_f
    d_c_soil = torch.where(
        from_soil,
        torch.minimum(torch.full_like(c_leaf_cur, 1.0e-3), 0.25 * c_soil0_pos),
        torch.zeros_like(c_leaf_cur),
    ) * is_land_f
    d_c_germ = d_c_lit + d_c_soil

    def _kahan_add_ip(pool: torch.Tensor, delta: torch.Tensor, comp: torch.Tensor) -> None:
        s, c = _kahan_add(pool, delta, comp)
        pool.copy_(s)
        comp.copy_(c)

    _kahan_add_ip(lc.c_lit_fast, -d_c_lit, lc.c_lit_fast_comp)
    c_s0_new, c_s0_comp_new = _kahan_add(lc.c_soil[0], -d_c_soil, lc.c_soil_comp[0])
    lc.c_soil[0].copy_(c_s0_new)
    lc.c_soil_comp[0].copy_(c_s0_comp_new)
    _kahan_add_ip(lc.c_leaf, 0.5 * d_c_germ, lc.c_leaf_comp)
    _kahan_add_ip(lc.c_root, 0.5 * d_c_germ, lc.c_root_comp)
    if lc.c_lit_m is not None and lc.c_lit_m_comp is not None and lc.c_som_a is not None and lc.c_som_a_comp is not None:
        _kahan_add_ip(lc.c_lit_m, -d_c_lit, lc.c_lit_m_comp)
        _kahan_add_ip(lc.c_som_a, -d_c_soil, lc.c_som_a_comp)
    if enable_nitrogen and lc.n_leaf is not None and lc.n_root is not None and lc.n_lit_fast is not None:
        assert lc.n_leaf_comp is not None and lc.n_root_comp is not None and lc.n_lit_fast_comp is not None
        n_lit_pos = torch.clamp(lc.n_lit_fast, min=0.0)
        d_n_lit = torch.where(
            from_lit & (c_lit_pos > 1.0e-8),
            (d_c_lit / torch.clamp(c_lit_pos, min=1.0e-8)) * n_lit_pos,
            torch.zeros_like(d_c_lit),
        ) * is_land_f
        _kahan_add_ip(lc.n_lit_fast, -d_n_lit, lc.n_lit_fast_comp)
        if lc.n_lit_m is not None and lc.n_lit_m_comp is not None:
            _kahan_add_ip(lc.n_lit_m, -d_n_lit, lc.n_lit_m_comp)
        if lc.n_soil is not None and lc.n_soil_comp is not None:
            n_s0_pos = torch.clamp(lc.n_soil[0], min=0.0)
            d_n_soil = torch.where(
                from_soil & (c_soil0_pos > 1.0e-8),
                (d_c_soil / torch.clamp(c_soil0_pos, min=1.0e-8)) * n_s0_pos,
                torch.zeros_like(d_c_soil),
            ) * is_land_f
            n_s0_new, n_s0_comp_new = _kahan_add(lc.n_soil[0], -d_n_soil, lc.n_soil_comp[0])
            lc.n_soil[0].copy_(n_s0_new)
            lc.n_soil_comp[0].copy_(n_s0_comp_new)
            if lc.n_som_a is not None and lc.n_som_a_comp is not None:
                _kahan_add_ip(lc.n_som_a, -d_n_soil, lc.n_som_a_comp)
        else:
            d_n_soil = torch.zeros_like(d_n_lit)
        d_n_germ = d_n_lit + d_n_soil
        _kahan_add_ip(lc.n_leaf, 0.5 * d_n_germ, lc.n_leaf_comp)
        _kahan_add_ip(lc.n_root, 0.5 * d_n_germ, lc.n_root_comp)

    c_leaf_cur = torch.clamp(lc.c_leaf, min=0.0)
    c_target_bio = lma_eff * torch.clamp(bio.lai, min=0.0)
    relax_day = -math.expm1(-float(dt) / 86400.0)
    d_c_flush = torch.minimum(
        relax_lc * torch.clamp(c_target_bio - c_leaf_cur, min=0.0),
        0.045 * relax_day * torch.clamp(lc.c_root, min=0.0),
    ) * is_land_f
    _kahan_add_ip(lc.c_leaf, d_c_flush, lc.c_leaf_comp)
    _kahan_add_ip(lc.c_root, -d_c_flush, lc.c_root_comp)
    if enable_nitrogen and lc.n_leaf is not None and lc.n_root is not None:
        assert lc.n_leaf_comp is not None and lc.n_root_comp is not None
        d_n_flush = torch.minimum(d_c_flush / 30.0, 0.50 * torch.clamp(lc.n_root, min=0.0)) * is_land_f
        _kahan_add_ip(lc.n_leaf, d_n_flush, lc.n_leaf_comp)
        _kahan_add_ip(lc.n_root, -d_n_flush, lc.n_root_comp)
    c_leaf_cur = torch.clamp(lc.c_leaf, min=0.0)

    # Shed excess leaf C into fast litter when EEO LAI drops (e.g., autumn senescence or drought)
    d_c_shed = relax_lc * torch.clamp(c_leaf_cur - 1.10 * c_target_bio, min=0.0) * is_land_f
    if enable_nitrogen and lc.n_leaf is not None and lc.n_lit_fast is not None and lc.n_root is not None:
        n_leaf_cur = torch.clamp(lc.n_leaf, min=0.0)
        d_n_shed = torch.where(
            c_leaf_cur > 1.0e-8,
            (d_c_shed / torch.clamp(c_leaf_cur, min=1.0e-8)) * n_leaf_cur,
            torch.zeros_like(d_c_shed),
        ) * is_land_f
        d_n_ret = N_RETRANS_LEAF * d_n_shed
        d_n_lit = d_n_shed - d_n_ret
        _kahan_add_ip(lc.n_leaf, -d_n_shed, lc.n_leaf_comp)
        _kahan_add_ip(lc.n_root, d_n_ret, lc.n_root_comp)
        _kahan_add_ip(lc.n_lit_fast, d_n_lit, lc.n_lit_fast_comp)
        if lc.n_lit_m is not None and lc.n_lit_m_comp is not None:
            _kahan_add_ip(lc.n_lit_m, d_n_lit, lc.n_lit_m_comp)
    _kahan_add_ip(lc.c_leaf, -d_c_shed, lc.c_leaf_comp)
    _kahan_add_ip(lc.c_lit_fast, d_c_shed, lc.c_lit_fast_comp)
    if lc.c_lit_m is not None and lc.c_lit_m_comp is not None:
        _kahan_add_ip(lc.c_lit_m, d_c_shed, lc.c_lit_m_comp)
    if lc.p_leaf is not None and lc.p_leaf_comp is not None and lc.p_lit_fast is not None and lc.p_lit_fast_comp is not None:
        p_leaf_cur = torch.clamp(lc.p_leaf, min=0.0)
        d_p_shed = torch.where(
            c_leaf_cur > 1.0e-8,
            (d_c_shed / torch.clamp(c_leaf_cur, min=1.0e-8)) * p_leaf_cur,
            torch.zeros_like(d_c_shed),
        ) * is_land_f
        d_p_ret = N_RETRANS_LEAF * d_p_shed
        d_p_lit = d_p_shed - d_p_ret
        _kahan_add_ip(lc.p_leaf, -d_p_shed, lc.p_leaf_comp)
        if lc.p_root is not None and lc.p_root_comp is not None:
            _kahan_add_ip(lc.p_root, d_p_ret, lc.p_root_comp)
            _kahan_add_ip(lc.p_lit_fast, d_p_lit, lc.p_lit_fast_comp)
            if lc.p_lit_m is not None and lc.p_lit_m_comp is not None:
                _kahan_add_ip(lc.p_lit_m, d_p_lit, lc.p_lit_m_comp)
        else:
            _kahan_add_ip(lc.p_lit_fast, d_p_shed, lc.p_lit_fast_comp)
            if lc.p_lit_m is not None and lc.p_lit_m_comp is not None:
                _kahan_add_ip(lc.p_lit_m, d_p_shed, lc.p_lit_m_comp)

    # Structural woody allometry & dieback self-thinning (strict C & N conservation into slow woody litter)
    # Uses height-based crown fraction (rather than instantaneous seasonal LAI) so winter deciduous
    # trunks never experience spurious dormant-season dieback.
    hc_cur = torch.clamp(bio.h_canopy, min=0.05)
    f_crown_h = hc_cur / (hc_cur + 2.0)
    c_wood_cap = 0.056 * f_crown_h * torch.pow(hc_cur, 1.70)
    relax_wd = -math.expm1(-float(dt) / (45.0 * 86400.0))
    c_wood_cur = torch.clamp(lc.c_wood, min=0.0)
    d_c_wdie = relax_wd * torch.clamp(c_wood_cur - c_wood_cap, min=0.0) * is_land_f
    if enable_nitrogen and lc.n_wood is not None and lc.n_lit_slow is not None:
        assert lc.n_wood_comp is not None and lc.n_lit_slow_comp is not None
        n_wood_cur = torch.clamp(lc.n_wood, min=0.0)
        d_n_wdie = torch.where(
            c_wood_cur > 1.0e-8,
            (d_c_wdie / torch.clamp(c_wood_cur, min=1.0e-8)) * n_wood_cur,
            torch.zeros_like(d_c_wdie),
        ) * is_land_f
        _kahan_add_ip(lc.n_wood, -d_n_wdie, lc.n_wood_comp)
        _kahan_add_ip(lc.n_lit_slow, d_n_wdie, lc.n_lit_slow_comp)
        if lc.n_lit_s is not None and lc.n_lit_s_comp is not None:
            _kahan_add_ip(lc.n_lit_s, d_n_wdie, lc.n_lit_s_comp)
    _kahan_add_ip(lc.c_wood, -d_c_wdie, lc.c_wood_comp)
    _kahan_add_ip(lc.c_lit_slow, d_c_wdie, lc.c_lit_slow_comp)
    if lc.c_lit_s is not None and lc.c_lit_s_comp is not None:
        _kahan_add_ip(lc.c_lit_s, d_c_wdie, lc.c_lit_s_comp)
    if lc.p_wood is not None and lc.p_wood_comp is not None and lc.p_lit_slow is not None and lc.p_lit_slow_comp is not None:
        p_wood_cur = torch.clamp(lc.p_wood, min=0.0)
        d_p_wdie = torch.where(
            c_wood_cur > 1.0e-8,
            (d_c_wdie / torch.clamp(c_wood_cur, min=1.0e-8)) * p_wood_cur,
            torch.zeros_like(d_c_wdie),
        ) * is_land_f
        _kahan_add_ip(lc.p_wood, -d_p_wdie, lc.p_wood_comp)
        _kahan_add_ip(lc.p_lit_slow, d_p_wdie, lc.p_lit_slow_comp)
        if lc.p_lit_s is not None and lc.p_lit_s_comp is not None:
            _kahan_add_ip(lc.p_lit_s, d_p_wdie, lc.p_lit_s_comp)

    # Downward-only leaf-carbon cap on EEO LAI (up to seedling floor 0.08) & wood-biomass support on height
    lai_cur_pos = torch.clamp(bio.lai, min=0.0)
    h_herb_cur = 0.05 + 0.35 * (lai_cur_pos / (lai_cur_pos + 1.5))
    h_from_wood = h_herb_cur + torch.pow(
        torch.clamp(lc.c_wood, min=0.0) / torch.clamp(0.024 * f_crown_h, min=1.0e-3),
        1.0 / 1.70,
    )
    h_tgt = torch.minimum(bio.h_canopy, h_from_wood)
    bio.h_canopy = torch.where(is_land_b, bio.h_canopy + relax_lc * (h_tgt - bio.h_canopy), bio.h_canopy)

    lai_from_c = torch.clamp(torch.clamp(lc.c_leaf, min=0.0) / lma_eff, 0.0, 8.0)
    lai_eff_cap = torch.maximum(lai_from_c, torch.minimum(bio.lai, torch.full_like(lai_from_c, 0.22)))
    lai_tgt = torch.minimum(bio.lai, lai_eff_cap)
    lai_blend = bio.lai + relax_lc * (lai_tgt - bio.lai)
    lai_scale = lai_blend / torch.clamp(bio.lai, min=1.0e-4)
    if bio.lai_evg is not None and bio.lai_dec is not None:
        has_lai = is_land_b & (bio.lai > 1.0e-4)
        bio.lai_evg = torch.where(
            has_lai,
            torch.clamp(bio.lai_evg * lai_scale, 0.0, 8.0),
            torch.where(is_land_b, torch.clamp(fevg_c * lai_blend, 0.0, 8.0), bio.lai_evg),
        )
        bio.lai_dec = torch.where(
            has_lai,
            torch.clamp(bio.lai_dec * lai_scale, 0.0, 8.0),
            torch.where(is_land_b, torch.clamp((1.0 - fevg_c) * lai_blend, 0.0, 8.0), bio.lai_dec),
        )
        bio.lai = torch.where(is_land_b, torch.clamp(bio.lai_evg + bio.lai_dec, 0.0, 8.0), bio.lai)
    else:
        bio.lai = torch.where(is_land_b, torch.clamp(lai_blend, 0.0, 8.0), bio.lai)


def step_land_carbon_and_fire(
    lc: LandCarbonState,
    surf_type: torch.Tensor,
    gpp_umol: torch.Tensor,
    resp_leaf_umol: torch.Tensor,
    lai: torch.Tensor,
    h_canopy: torch.Tensor,
    t_soil: torch.Tensor,
    w_liq_soil: torch.Tensor,
    w_ice_soil: torch.Tensor,
    f_snow: torch.Tensor,
    t_sfc_k: torch.Tensor,
    vpd_pa: torch.Tensor,
    u10_ms: torch.Tensor,
    precip_kgm2s: torch.Tensor,
    dt: float,
    *,
    enable_nitrogen: bool = True,
    vcmax25_eff: torch.Tensor | None = None,
    f_evg: torch.Tensor | None = None,
    f_c4: torch.Tensor | None = None,
    slope_tan: torch.Tensor | None = None,
    transp_kgm2s: torch.Tensor | None = None,
    n_dep_kgn_m2s: torch.Tensor | None = None,
    flash_cg_m2s: torch.Tensor | None = None,
    bio: BiosphereState | None = None,
    enable_fire_veg_feedback: bool = True,
    maml_shape: tuple[int, int, int] | None = None,
    crm_dx_m: float = 4000.0,
    fluvial_c_leach_frac: float = 0.0,
    f_crop: torch.Tensor | None = None,
    slow_carbon_accel: float = 1.0,
    enable_explicit_soil_microbes: bool = False,
    soil_clay: torch.Tensor | None = None,
    enable_land_phosphorus: bool = False,
    dust_dep_kgm2s: torch.Tensor | None = None,
    p_weath_kgp_m2s: torch.Tensor | None = None,
    close_p_box: bool = False,
) -> None:
    """Advance terrestrial C-N pools, 5-layer soil/permafrost C & N, & MAML SPITFIRE wildfire by `dt` [s]."""
    dtype = lc.c_leaf.dtype
    dev = lc.c_leaf.device
    is_land = (surf_type == SURF_LAND).to(dtype)
    _ensure_nitrogen_fields(lc, is_land)
    if enable_explicit_soil_microbes:
        ensure_soil_microbes_state(lc, bio, is_land)
    if enable_land_phosphorus:
        ensure_land_phosphorus_state(lc, is_land, soil_clay=soil_clay)
    slow_acc = max(float(slow_carbon_accel), 1.0)
    dt_yr = dt / SEC_PER_YEAR
    dt_yr_slow = dt_yr * slow_acc
    inv_dt = 1.0 / max(dt, 1.0)

    from aoba.kernels import dispatch_land_carbon_cn_fire_metal, get_active_gpu_backend

    if (
        get_active_gpu_backend(dev) in ("mps", "cuda")
        and dtype == torch.float32
        and not enable_explicit_soil_microbes
        and not enable_land_phosphorus
    ):
        use_maml_patch = (maml_shape is not None) and (maml_shape[1] * maml_shape[2] > 1)
        cg_raw = (
            torch.clamp(flash_cg_m2s, min=0.0)
            if flash_cg_m2s is not None
            else torch.full_like(lc.c_leaf, FIRE_BG_CG_FLASH_M2S)
        )
        if use_maml_patch and flash_cg_m2s is not None:
            assert maml_shape is not None
            nc_cg, ny_cg, nx_cg = maml_shape
            cg_3d = cg_raw.view(nc_cg, ny_cg, nx_cg)
            cg_cell_mean = (
                cg_3d.reshape(nc_cg, ny_cg * nx_cg)
                .mean(dim=-1, keepdim=True)
                .expand(nc_cg, ny_cg * nx_cg)
                .reshape(-1)
            )
            cg_rate = 0.50 * cg_raw + 0.50 * cg_cell_mean
        else:
            cg_rate = cg_raw

        vc25_in = vcmax25_eff if vcmax25_eff is not None else torch.full_like(lc.c_leaf, 45.0)
        fevg_in = f_evg if f_evg is not None else torch.full_like(lc.c_leaf, 0.5)
        fc4_in = torch.clamp(f_c4, 0.0, 1.0) if f_c4 is not None else torch.zeros_like(lc.c_leaf)
        slope_in = torch.clamp(slope_tan, 0.0, 0.75) if slope_tan is not None else torch.zeros_like(lc.c_leaf)
        transp_in = transp_kgm2s if transp_kgm2s is not None else torch.zeros_like(lc.c_leaf)
        n_dep_in = n_dep_kgn_m2s if n_dep_kgn_m2s is not None else torch.zeros_like(lc.c_leaf)
        fcrop_in = torch.clamp(f_crop, 0.0, 1.0) if f_crop is not None else torch.zeros_like(lc.c_leaf)
        lai_in = torch.clamp(lai, min=0.25)

        f_in = torch.stack(
            [
                gpp_umol, resp_leaf_umol, h_canopy, f_snow, t_sfc_k, vpd_pa,
                u10_ms, precip_kgm2s, vc25_in, fevg_in, transp_in, n_dep_in, cg_rate,
                fc4_in, slope_in, lai_in, fcrop_in,
            ],
            dim=0,
        ).contiguous()
        c_fields = (
            lc.c_leaf, lc.c_root, lc.c_wood, lc.c_lit_fast, lc.c_lit_slow,
            lc.c_leaf_comp, lc.c_root_comp, lc.c_wood_comp, lc.c_lit_fast_comp, lc.c_lit_slow_comp,
        )
        m_c = int(lc.c_leaf.shape[0])
        elem_b = int(lc.c_leaf.element_size())
        c_buf = getattr(lc, "_c_1d_buf", None)
        _reuse_c = (
            isinstance(c_buf, torch.Tensor)
            and tuple(c_buf.shape) == (10, m_c)
            and c_buf.device == dev
            and c_buf.dtype == dtype
            and c_buf.is_contiguous()
            and all(
                f.device == dev
                and f.dtype == dtype
                and tuple(f.shape) == (m_c,)
                and f.is_contiguous()
                and f.untyped_storage().data_ptr() == c_buf.untyped_storage().data_ptr()
                and (f.storage_offset() - c_buf.storage_offset()) == i * m_c
                and elem_b == c_buf.element_size()
                for i, f in enumerate(c_fields)
            )
        )
        if _reuse_c:
            assert c_buf is not None
            c_1d_io = c_buf
        else:
            c_1d_io = torch.stack(c_fields, dim=0).contiguous()
            lc._c_1d_buf = c_1d_io  # type: ignore[attr-defined]
        c_soil_io = lc.c_soil.contiguous()
        c_soil_comp_io = lc.c_soil_comp.contiguous()

        if enable_nitrogen:
            assert lc.n_leaf is not None and lc.n_root is not None and lc.n_wood is not None
            assert lc.n_lit_fast is not None and lc.n_lit_slow is not None and lc.n_min is not None
            assert lc.n_soil is not None and lc.n_soil_comp is not None
            assert lc.n_leaf_comp is not None and lc.n_root_comp is not None and lc.n_wood_comp is not None
            assert lc.n_lit_fast_comp is not None and lc.n_lit_slow_comp is not None and lc.n_min_comp is not None
            n_fields = (
                lc.n_leaf, lc.n_root, lc.n_wood, lc.n_lit_fast, lc.n_lit_slow, lc.n_min,
                lc.n_leaf_comp, lc.n_root_comp, lc.n_wood_comp,
                lc.n_lit_fast_comp, lc.n_lit_slow_comp, lc.n_min_comp,
            )
            n_buf = getattr(lc, "_n_1d_buf", None)
            _reuse_n = (
                isinstance(n_buf, torch.Tensor)
                and tuple(n_buf.shape) == (12, m_c)
                and n_buf.device == dev
                and n_buf.dtype == dtype
                and n_buf.is_contiguous()
                and all(
                    f.device == dev
                    and f.dtype == dtype
                    and tuple(f.shape) == (m_c,)
                    and f.is_contiguous()
                    and f.untyped_storage().data_ptr() == n_buf.untyped_storage().data_ptr()
                    and (f.storage_offset() - n_buf.storage_offset()) == i * m_c
                    for i, f in enumerate(n_fields)
                )
            )
            if _reuse_n:
                assert n_buf is not None
                n_1d_io = n_buf
            else:
                n_1d_io = torch.stack(n_fields, dim=0).contiguous()
                lc._n_1d_buf = n_1d_io  # type: ignore[attr-defined]
            n_soil_io = lc.n_soil.contiguous()
            n_soil_comp_io = lc.n_soil_comp.contiguous()
        else:
            dummy_n = torch.empty((1,), device=dev, dtype=dtype)
            n_1d_io = dummy_n
            n_soil_io = dummy_n
            n_soil_comp_io = dummy_n
            _reuse_n = False

        phi_in = lc.phi_n if lc.phi_n is not None else torch.ones_like(lc.c_leaf)
        fa_in = lc.fire_accum if lc.fire_accum is not None else torch.zeros_like(lc.c_leaf)
        fr_in = lc.f_root_alloc if lc.f_root_alloc is not None else torch.full_like(lc.c_leaf, 0.35)
        # Update 2-day synoptic CG lightning EMA cleanly before fused SPITFIRE kernel (conserves E[cg_eff] == E[cg_rate],
        # eliminating 12-min rain-shaft anti-correlation while keeping constant fallback unchanged for single-step tests).
        if flash_cg_m2s is not None:
            alpha_cg = -math.expm1(-dt / (FIRE_CG_EMA_DAYS * C.SECONDS_PER_DAY))
            cg_ema_prev = lc.fire_cg_ema if lc.fire_cg_ema is not None else torch.zeros_like(lc.c_leaf)
            cg_ema_new = ((1.0 - alpha_cg) * cg_ema_prev + alpha_cg * cg_rate) * is_land
            lc.fire_cg_ema = cg_ema_new
            cg_eff = 0.50 * cg_rate + 0.50 * cg_ema_new
        else:
            cg_eff = cg_rate
        f_in[12] = cg_eff
        aux_io = torch.stack([phi_in, lc.fire_di, fa_in, fr_in], dim=0).contiguous()
        fa_comp_io = (
            lc.fire_accum_comp.clone().contiguous()
            if lc.fire_accum_comp is not None
            else torch.zeros_like(lc.c_leaf)
        )

        fire_out, n_diag_out, f_burn, fire_cn = dispatch_land_carbon_cn_fire_metal(
            surf_type_i32=surf_type.to(torch.int32).contiguous(),
            f_in=f_in,
            t_soil=t_soil.contiguous(),
            w_liq=w_liq_soil.contiguous(),
            w_ice=w_ice_soil.contiguous(),
            c_1d_io=c_1d_io,
            c_soil_io=c_soil_io,
            c_soil_comp_io=c_soil_comp_io,
            n_1d_io=n_1d_io,
            n_soil_io=n_soil_io,
            n_soil_comp_io=n_soil_comp_io,
            aux_io=aux_io,
            enable_n=bool(enable_nitrogen),
            use_maml=bool(use_maml_patch),
            maml_shape=maml_shape,
            dt=float(dt),
            sec_per_yr=float(SEC_PER_YEAR),
            crm_dx_m=float(crm_dx_m),
            soil_porosity=float(SOIL_POROSITY),
            fire_accum_comp_io=fa_comp_io,
            slow_carbon_accel=slow_acc,
        )

        # Unpack updated pools & diagnostics (skip rebinding when persistent row views are active)
        if not _reuse_c:
            lc.c_leaf = c_1d_io[0]
            lc.c_root = c_1d_io[1]
            lc.c_wood = c_1d_io[2]
            lc.c_lit_fast = c_1d_io[3]
            lc.c_lit_slow = c_1d_io[4]
            lc.c_leaf_comp = c_1d_io[5]
            lc.c_root_comp = c_1d_io[6]
            lc.c_wood_comp = c_1d_io[7]
            lc.c_lit_fast_comp = c_1d_io[8]
            lc.c_lit_slow_comp = c_1d_io[9]
        lc.c_soil = c_soil_io
        lc.c_soil_comp = c_soil_comp_io

        lc.phi_n = aux_io[0]
        lc.fire_di = aux_io[1]
        if use_maml_patch:
            lc.fire_accum = aux_io[2]
            lc.fire_accum_comp = fa_comp_io
            lc.patch_burned_flag = f_burn
        else:
            lc.patch_burned_flag = (f_burn > 1.0e-6).to(dtype)
        lc.f_root_alloc = aux_io[3]

        lc.fire_intensity_kw_m = fire_out[3]
        lc.fire_scorch_m = fire_out[4]
        p_mort = fire_out[5]
        lc.fire_mort_frac = p_mort

        gpp = fire_out[7]
        ra_eff = fire_out[8]
        npp_eff = gpp - ra_eff
        rh_flux = fire_out[9]
        fire_c_flux = fire_cn[0]

        if enable_nitrogen:
            if not _reuse_n:
                lc.n_leaf = n_1d_io[0]
                lc.n_root = n_1d_io[1]
                lc.n_wood = n_1d_io[2]
                lc.n_lit_fast = n_1d_io[3]
                lc.n_lit_slow = n_1d_io[4]
                lc.n_min = n_1d_io[5]
                lc.n_leaf_comp = n_1d_io[6]
                lc.n_root_comp = n_1d_io[7]
                lc.n_wood_comp = n_1d_io[8]
                lc.n_lit_fast_comp = n_1d_io[9]
                lc.n_lit_slow_comp = n_1d_io[10]
                lc.n_min_comp = n_1d_io[11]
            lc.n_soil = n_soil_io
            lc.n_soil_comp = n_soil_comp_io
            lc.bnf_kgn_m2s = n_diag_out[0]
            lc.n_uptake_kgn_m2s = n_diag_out[1]
            lc.n_dep_kgn_m2s = n_diag_out[2]
            lc.n_leach_kgn_m2s = n_diag_out[3]
            lc.n_denit_kgn_m2s = n_diag_out[4]
            lc.n_fire_kgn_m2s = fire_cn[1]
            if bio is not None:
                bio.n_avail_fac = lc.phi_n.clone()

        if enable_fire_veg_feedback and bio is not None:
            lai_drop = torch.clamp(f_burn * (0.35 + 0.55 * p_mort), 0.0, 0.92)
            hc_drop = torch.clamp(f_burn * (0.65 * p_mort), 0.0, 0.85)
            is_land_b = surf_type == SURF_LAND
            if bio.lai_evg is not None and bio.lai_dec is not None:
                bio.lai_evg = torch.where(is_land_b, bio.lai_evg * (1.0 - lai_drop), bio.lai_evg)
                bio.lai_dec = torch.where(is_land_b, bio.lai_dec * (1.0 - lai_drop), bio.lai_dec)
                bio.lai = torch.where(is_land_b, torch.clamp(bio.lai_evg + bio.lai_dec, 0.0, 8.0), bio.lai)
            else:
                bio.lai = torch.where(is_land_b, torch.clamp(bio.lai * (1.0 - lai_drop), 0.0, 8.0), bio.lai)
            bio.h_canopy = torch.where(is_land_b, torch.clamp(bio.h_canopy * (1.0 - hc_drop), min=0.10), bio.h_canopy)

        c_mask_loss = (
            torch.clamp(lc.c_leaf, min=0.0)
            + torch.clamp(lc.c_wood, min=0.0)
            + torch.clamp(lc.c_root, min=0.0)
            + torch.clamp(lc.c_lit_fast, min=0.0)
            + torch.clamp(lc.c_lit_slow, min=0.0)
            + torch.clamp(lc.c_soil, min=0.0).sum(dim=0)
        ) * (1.0 - is_land) * inv_dt
        if _reuse_c and isinstance(c_buf, torch.Tensor):
            c_buf[:5].mul_(is_land.unsqueeze(0))
        else:
            lc.c_leaf.mul_(is_land)
            lc.c_wood.mul_(is_land)
            lc.c_root.mul_(is_land)
            lc.c_lit_fast.mul_(is_land)
            lc.c_lit_slow.mul_(is_land)
        lc.c_soil.mul_(is_land.unsqueeze(0))
        _sync_lai_and_shed_excess_leaf(lc, bio, surf_type, fevg_in, dt, enable_nitrogen)

        fluv_f = min(max(float(fluvial_c_leach_frac), 0.0), 1.0)
        c_leach = fluv_f * torch.clamp(rh_flux, min=0.0)
        rh_atm = rh_flux - c_leach
        lc.gpp_kgc_m2s = gpp
        lc.ra_kgc_m2s = ra_eff
        lc.npp_kgc_m2s = npp_eff
        lc.rh_kgc_m2s = rh_atm
        lc.c_leach_kgc_m2s = c_leach
        lc.fire_c_kgc_m2s = fire_c_flux
        lc.nbp_kgc_m2s = npp_eff - rh_atm - fire_c_flux - c_mask_loss
        lc.fire_bc_kg_m2s = FIRE_EF_BC * fire_c_flux
        lc.fire_oc_kg_m2s = FIRE_EF_OC * fire_c_flux
        lc.burned_frac_s = f_burn * inv_dt
        return

    # 1. GPP & Autotrophic Respiration (Leaf + Pipe-Model Sapwood + Root maintenance + Growth)
    # Sanitize live pools and forcing identically to GPU kernel (land_carbon_cn_fire_prep_tile)
    def _san_p(x: torch.Tensor, hi: float) -> torch.Tensor:
        return torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=hi, neginf=0.0), 0.0, hi)

    def _san_cmp(x: torch.Tensor) -> torch.Tensor:
        xf = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.where((xf >= -1.0) & (xf <= 1.0), xf, torch.zeros_like(xf))

    lc.c_leaf = _san_p(lc.c_leaf, 150.0)
    lc.c_root = _san_p(lc.c_root, 150.0)
    lc.c_wood = _san_p(lc.c_wood, 250.0)
    lc.c_lit_fast = _san_p(lc.c_lit_fast, 150.0)
    lc.c_lit_slow = _san_p(lc.c_lit_slow, 150.0)
    lc.c_soil = _san_p(lc.c_soil, 500.0)
    lc.c_leaf_comp = _san_cmp(lc.c_leaf_comp)
    lc.c_root_comp = _san_cmp(lc.c_root_comp)
    lc.c_wood_comp = _san_cmp(lc.c_wood_comp)
    lc.c_lit_fast_comp = _san_cmp(lc.c_lit_fast_comp)
    lc.c_lit_slow_comp = _san_cmp(lc.c_lit_slow_comp)
    lc.c_soil_comp = _san_cmp(lc.c_soil_comp)
    if enable_nitrogen:
        if lc.n_leaf is not None: lc.n_leaf = _san_p(lc.n_leaf, 50.0)
        if lc.n_root is not None: lc.n_root = _san_p(lc.n_root, 50.0)
        if lc.n_wood is not None: lc.n_wood = _san_p(lc.n_wood, 50.0)
        if lc.n_lit_fast is not None: lc.n_lit_fast = _san_p(lc.n_lit_fast, 50.0)
        if lc.n_lit_slow is not None: lc.n_lit_slow = _san_p(lc.n_lit_slow, 50.0)
        if lc.n_min is not None: lc.n_min = _san_p(lc.n_min, 50.0)
        if lc.n_soil is not None: lc.n_soil = _san_p(lc.n_soil, 50.0)
        if lc.n_leaf_comp is not None: lc.n_leaf_comp = _san_cmp(lc.n_leaf_comp)
        if lc.n_root_comp is not None: lc.n_root_comp = _san_cmp(lc.n_root_comp)
        if lc.n_wood_comp is not None: lc.n_wood_comp = _san_cmp(lc.n_wood_comp)
        if lc.n_lit_fast_comp is not None: lc.n_lit_fast_comp = _san_cmp(lc.n_lit_fast_comp)
        if lc.n_lit_slow_comp is not None: lc.n_lit_slow_comp = _san_cmp(lc.n_lit_slow_comp)
        if lc.n_min_comp is not None: lc.n_min_comp = _san_cmp(lc.n_min_comp)
        if lc.n_soil_comp is not None: lc.n_soil_comp = _san_cmp(lc.n_soil_comp)

    gpp = _san_p(gpp_umol, 500.0) * UMOL_TO_KG_C * is_land
    r_leaf = _san_p(resp_leaf_umol, 500.0) * UMOL_TO_KG_C * is_land

    t0_c = torch.clamp(t_soil[0] - C.T_FREEZE, min=-40.0, max=50.0)
    q10_veg = torch.pow(torch.full_like(t0_c, SOIL_Q10), 0.1 * (t0_c - 25.0))
    lai_eff_m = torch.clamp(lai, min=0.25)
    cw_pos = torch.clamp(lc.c_wood, min=0.0)
    c_sap_tgt = (0.045 * lai_eff_m + 0.015) * torch.clamp(h_canopy, min=0.5)
    c_sap = torch.minimum(cw_pos, torch.minimum(c_sap_tgt, 0.35 * cw_pos + 0.60))
    r_wood_m = (c_sap * (R_MAINT_SAP_YR / SEC_PER_YEAR) * q10_veg) * is_land
    r_root_m = (torch.clamp(lc.c_root, min=0.0) * (R_MAINT_ROOT_YR / SEC_PER_YEAR) * q10_veg) * is_land
    r_maint = r_leaf + r_wood_m + r_root_m

    # Growth respiration applies only to positive net carbon surplus (Clark et al., 2011)
    surplus = torch.clamp(gpp - r_maint, min=0.0)
    r_growth = RESP_GROWTH_FRAC * surplus
    ra = r_maint + r_growth
    npp = gpp - ra

    # 1b. Topsoil environment computed first so root-zone moisture stress informs C allocation & wood turnover
    dz_key = (dev.type, resolve_device_index(dev), dtype)
    dz = _LC_SOIL_DZ_CACHE.get(dz_key)
    if dz is None:
        dz = torch.tensor(SOIL_LAYER_DEPTHS, device=dev, dtype=dtype).unsqueeze(1)  # [5, 1]
        _LC_SOIL_DZ_CACHE[dz_key] = dz
    z_mid = torch.cumsum(dz, dim=0) - 0.5 * dz                                 # [5, 1]
    t_s_c = torch.clamp(t_soil - C.T_FREEZE, min=-45.0, max=50.0)
    f_t_soil = torch.pow(torch.full_like(t_s_c, SOIL_Q10), 0.1 * (t_s_c - 25.0))
    w_tot = torch.clamp(w_liq_soil + w_ice_soil, min=1.0e-6)
    f_ice_soil = torch.clamp(w_ice_soil / w_tot, 0.0, 1.0)
    f_freeze = (1.0 - f_ice_soil) + SOIL_FROZEN_SUPPRESS * f_ice_soil
    sat_frac = torch.clamp(w_liq_soil / SOIL_POROSITY, 0.0, 1.0)
    f_moist = torch.clamp(0.15 + 0.85 * torch.sin(math.pi * torch.clamp(sat_frac, 0.0, 0.95)), 0.10, 1.0)
    env_soil = f_t_soil * f_freeze * f_moist * is_land.unsqueeze(0)
    f_mst_root = 0.5 * (f_moist[0] + f_moist[1])

    # 2. Functional-Balance Carbon Allocation (Stocker & Prentice, 2024; height + N sufficiency + moisture stress)
    hc_pos = torch.clamp(h_canopy, min=0.0)
    f_xylo_w = torch.sigmoid((t0_c - 5.0) * 0.5)
    f_wood_base = f_xylo_w * (0.08 + 0.30 * (hc_pos / (hc_pos + 3.5)))
    f_root_base = 0.45 * (1.0 - f_wood_base)
    phi_prev = torch.clamp(lc.phi_n, 0.15, 1.0) if (enable_nitrogen and lc.phi_n is not None) else torch.ones_like(hc_pos)
    d_mst_shift = 0.24 * (1.0 - f_mst_root)
    if enable_nitrogen:
        # Under N or water scarcity, shift C allocation into fine roots to forage for soil resources
        f_root = torch.clamp(f_root_base + 0.35 * (1.0 - phi_prev) + d_mst_shift, 0.15, 0.72)
        rem_abg = 1.0 - f_root
        abg_base = torch.clamp(1.0 - f_root_base, min=0.10)
        f_wood = rem_abg * (f_wood_base / abg_base)
        f_leaf = rem_abg - f_wood
    else:
        f_wood = f_wood_base
        f_root = torch.clamp(f_root_base + d_mst_shift, 0.15, 0.72)
        f_leaf = torch.clamp(1.0 - f_wood - f_root, min=0.05)
    lc.f_root_alloc = f_root

    d_npp = npp * dt
    live_tot = torch.clamp(lc.c_leaf + lc.c_wood + lc.c_root, min=1.0e-8)
    neg_draw = torch.clamp(-d_npp, min=0.0)
    neg_capped = torch.minimum(neg_draw, 0.5 * live_tot)
    ra_eff = ra - (neg_draw - neg_capped) * inv_dt
    pos_in = torch.clamp(d_npp, min=0.0)

    # 3. Tissue Turnover (exact exponential fractions) & Leaf/Root N Retranslocation
    # Under N scarcity (phi_N < 1), thicker high-LMA leaves extend leaf lifespan; under dry stress, woody mortality rises
    tau_leaf_eff = TAU_LEAF_YR * (1.0 + 0.80 * (1.0 - phi_prev))
    tau_wood_eff = TAU_WOOD_YR * (0.55 + 0.45 * f_mst_root)
    f_turn_l = -torch.expm1(-dt_yr / tau_leaf_eff)
    f_turn_r = -math.expm1(-dt_yr / TAU_ROOT_YR)
    f_turn_w = -torch.expm1(-dt_yr_slow / tau_wood_eff)

    # 3b. Stocker CN-Model Optimal Leaf N Demand, Soil Solute-Transport N Uptake & FUN/Houlton BNF
    u_don = torch.zeros_like(pos_in)
    c_bnf_spent = torch.zeros_like(pos_in)
    in_l_pos = f_leaf * pos_in
    in_r_pos = f_root * pos_in
    in_w_pos = f_wood * pos_in
    if enable_nitrogen:
        assert lc.n_leaf is not None and lc.n_root is not None and lc.n_wood is not None
        assert lc.n_lit_fast is not None and lc.n_lit_slow is not None
        assert lc.n_soil is not None and lc.n_min is not None
        assert lc.n_leaf_comp is not None and lc.n_root_comp is not None and lc.n_wood_comp is not None
        assert lc.n_lit_fast_comp is not None and lc.n_lit_slow_comp is not None
        assert lc.n_soil_comp is not None and lc.n_min_comp is not None

        # Optimal leaf C:N from Dong et al. (2022), Wright et al. (2004 LES) & Stocker & Prentice (2024):
        # N_area = n_rub*Vcmax25 + n_struct*LMA, with LMA increasing under evergreen habit, cold, or N scarcity
        fevg_v = torch.clamp(f_evg, 0.0, 1.0) if f_evg is not None else torch.full_like(hc_pos, 0.5)
        fc4_n = torch.clamp(f_c4, 0.0, 1.0) if f_c4 is not None else torch.zeros_like(hc_pos)
        f_cold_n = torch.sigmoid((-t0_c) / 5.0)
        lma_kgc = 0.045 + 0.055 * fevg_v + 0.025 * f_cold_n + 0.035 * (1.0 - phi_prev) + 0.018 * fc4_n * (1.0 - f_mst_root)
        vc25_tot = torch.clamp(vcmax25_eff, min=5.0, max=400.0) if vcmax25_eff is not None else torch.full_like(hc_pos, 45.0)
        vc25 = torch.clamp(vc25_tot / torch.clamp(lai, min=0.25), min=5.0, max=200.0)
        n_area_opt = N_RUBISCO_SLOPE * vc25 + N_STRUCT_SLOPE * lma_kgc
        cn_leaf_opt = torch.clamp(lma_kgc / torch.clamp(n_area_opt, min=1.0e-4), CN_LEAF_MIN, CN_LEAF_MAX)

        # Tissue N turnover & internal resorption (retranslocation) before new growth allocation
        nturn_l_tot = f_turn_l * torch.clamp(lc.n_leaf, min=0.0) * is_land
        nturn_r_tot = f_turn_r * torch.clamp(lc.n_root, min=0.0) * is_land
        nturn_w_tot = f_turn_w * torch.clamp(lc.n_wood, min=0.0) * is_land
        n_retrans = N_RETRANS_LEAF * nturn_l_tot + N_RETRANS_ROOT * nturn_r_tot
        nturn_l_lit = nturn_l_tot - N_RETRANS_LEAF * nturn_l_tot
        nturn_r_lit = nturn_r_tot - N_RETRANS_ROOT * nturn_r_tot

        # Gross & net plant N demand: daytime new-growth demand + smooth 60-day organ stoichiometric deficit uptake
        f_upt = -math.expm1(-float(dt) / (60.0 * C.SECONDS_PER_DAY))
        d_nl_def = torch.clamp(torch.clamp(lc.c_leaf, min=0.0) / cn_leaf_opt - torch.clamp(lc.n_leaf, min=0.0), min=0.0) * f_upt
        d_nr_def = torch.clamp(torch.clamp(lc.c_root, min=0.0) / CN_ROOT_TARGET - torch.clamp(lc.n_root, min=0.0), min=0.0) * f_upt
        d_nw_def = torch.clamp(torch.clamp(lc.c_wood, min=0.0) / CN_WOOD_TARGET - torch.clamp(lc.n_wood, min=0.0), min=0.0) * f_upt
        w_nl = (pos_in * (f_leaf / cn_leaf_opt) + d_nl_def) * is_land
        w_nr = (pos_in * (f_root / CN_ROOT_TARGET) + d_nr_def) * is_land
        w_nw = (pos_in * (f_wood / CN_WOOD_TARGET) + d_nw_def) * is_land
        d_n_gross = w_nl + w_nr + w_nw
        d_n_new = pos_in * (f_leaf / cn_leaf_opt + f_root / CN_ROOT_TARGET + f_wood / CN_WOOD_TARGET) * is_land
        d_n_net = torch.clamp(d_n_gross - n_retrans, min=0.0)

        # First-principles soil solute-transport N uptake (Stocker & Prentice, 2024):
        # (a) transpiration mass flow + (b) fine-root diffusive uptake
        n_min_avail = torch.clamp(lc.n_min, min=0.0) * is_land
        # Root-zone liquid water column [kg m^-2] (layers 0..2 = top 0.60 m)
        w_root_col = torch.clamp(
            (w_liq_soil[:3] * dz[:3] * 1000.0).sum(dim=0),
            min=15.0,
        )
        e_tr = torch.clamp(transp_kgm2s, min=0.0) if transp_kgm2s is not None else torch.zeros_like(pos_in)
        f_mass = -torch.expm1(-torch.clamp((e_tr * dt) / w_root_col, max=0.5))
        u_mass = f_mass * n_min_avail

        root_eff = torch.clamp(lc.c_root, min=0.0) / (torch.clamp(lc.c_root, min=0.0) + N_ROOT_HALF_SAT)
        k_diff = N_UPTAKE_K_YR * (0.5 * (f_moist[0] * f_freeze[0] + f_moist[1] * f_freeze[1])) * root_eff
        f_diff = -torch.expm1(-torch.clamp(k_diff * dt_yr, max=20.0))
        u_diff = f_diff * torch.clamp(n_min_avail - u_mass, min=0.0)
        u_soil_pot = u_mass + u_diff
        u_soil = torch.minimum(d_n_net, u_soil_pot)

        # Optimal Symbiotic BNF (Fisher et al., 2010 FUN; Houlton et al., 2008) with mineral-N down-regulation
        d_n_rem = torch.clamp(d_n_net - u_soil, min=0.0)
        cost_fix = compute_bnf_carbon_cost(t0_c)  # [kg C / kg N]
        f_nmin_inhib = 1.0 / (1.0 + n_min_avail / BNF_NMIN_HALF_INHIB)
        c_bnf_cap = BNF_MAX_NPP_FRAC * pos_in * f_nmin_inhib * is_land
        bnf_sym_rate_cap = BNF_SYM_MAX_YR * dt_yr * f_moist[0] * f_freeze[0] * is_land
        bnf_sym = torch.minimum(torch.minimum(d_n_rem, c_bnf_cap / cost_fix), bnf_sym_rate_cap)
        c_bnf_spent = bnf_sym * cost_fix  # Paid out of positive NPP surplus -> added to R_a (exact C conservation!)

        # Asymbiotic free-living + boreal feather-moss BNF entering soil mineral N directly
        f_t_bnf = torch.clamp(BNF_COST_S / cost_fix, 0.0, 1.0)
        f_moss_t = torch.sigmoid((t0_c + 1.0) * 0.4)
        bnf_asym = ((BNF_ASYM_MAX_YR * f_t_bnf + 2.0e-4 * f_moss_t) * dt_yr) * f_moist[0] * f_freeze[0] * is_land

        # Mycorrhizal direct DON uptake from decomposing fast litter (strictly N-conserving)
        if enable_explicit_soil_microbes:
            u_don = torch.zeros_like(pos_in)
        else:
            k_lf_don = -torch.expm1(-torch.clamp((dt_yr / TAU_LIT_FAST_YR) * env_soil[0], max=20.0))
            nlf_avail_don = torch.clamp(lc.n_lit_fast + nturn_l_lit + nturn_r_lit, min=0.0)
            dec_nlf_avail = k_lf_don * nlf_avail_don
            u_don = torch.minimum(torch.clamp(d_n_rem - bnf_sym, min=0.0), 0.15 * dec_nlf_avail)

        # FUN 2.0 mycorrhizal C cost & ECM organic-N mining from SOM_c (Theme F)
        dc_myc = torch.zeros_like(pos_in)
        n_ecm_mine = torch.zeros_like(pos_in)
        c_ecm_dep = torch.zeros_like(pos_in)
        fun_cost: FUN2CostResult | None = None
        if enable_explicit_soil_microbes:
            assert lc.n_som_c is not None and lc.c_som_c is not None and lc.f_ecm_diag is not None
            f_ecm_cur = bio.f_ecm if (bio is not None and bio.f_ecm is not None) else lc.f_ecm_diag
            fun_cost = compute_fun2_mycorrhizal_cost(
                n_min=n_min_avail,
                n_som_c=lc.n_som_c,
                c_root=lc.c_root,
                n_leaf=lc.n_leaf,
                t_soil_c=t0_c,
                f_ecm=f_ecm_cur,
            )
            share_ecm = torch.clamp((f_ecm_cur / fun_cost.r_ecm) * fun_cost.c_acq, 0.0, 1.0)
            n_sc_pos = torch.clamp(lc.n_som_c, min=0.0)
            c_sc_pos = torch.clamp(lc.c_som_c, min=0.0)
            k_mine_ecm = -torch.expm1(-torch.clamp(share_ecm * 1.5 * env_soil[0] * dt_yr, max=20.0))
            n_ecm_mine = torch.minimum(torch.clamp(d_n_rem - bnf_sym, min=0.0) * share_ecm, k_mine_ecm * n_sc_pos) * is_land
            c_ecm_dep = torch.where(
                n_sc_pos > 1.0e-12,
                (n_ecm_mine / torch.clamp(n_sc_pos, min=1.0e-12)) * c_sc_pos,
                torch.zeros_like(n_ecm_mine),
            )
            n_upt_for_myc = u_soil + bnf_sym + n_ecm_mine
            pos_avail_myc = torch.clamp(pos_in - c_bnf_spent, min=0.0)
            dc_myc = torch.minimum(fun_cost.c_acq * n_upt_for_myc, FUN2_MAX_NPP_FRAC * pos_avail_myc) * is_land

        # Update N sufficiency EMA phi_N in [0.15, 1.0] from daytime new-growth supply + foliar stoichiometry
        n_supply_tot = n_retrans + u_soil + bnf_sym + u_don + n_ecm_mine
        c_leaf_pos = torch.clamp(lc.c_leaf, min=0.0)
        n_leaf_pos = torch.clamp(lc.n_leaf, min=0.0)
        cn_ratio_fac = torch.where(
            c_leaf_pos > 1.0e-3,
            torch.clamp(cn_leaf_opt / torch.clamp(c_leaf_pos / torch.clamp(n_leaf_pos, min=1.0e-6), min=15.0), 0.20, 1.0),
            torch.ones_like(c_leaf_pos),
        )
        has_demand = (pos_in > 1.0e-8) & (d_n_new > 1.0e-12)
        phi_sup = torch.clamp(n_supply_tot / torch.clamp(d_n_new, min=1.0e-12), 0.0, 1.0)
        phi_inst = torch.where(
            has_demand,
            torch.clamp(0.70 * phi_sup + 0.30 * cn_ratio_fac, 0.15, 1.0),
            phi_prev,
        )
        alpha_phi = -math.expm1(-dt / (PHI_N_EMA_DAYS * C.SECONDS_PER_DAY))
        phi_new = torch.where(
            is_land > 0.5,
            torch.where(has_demand, (1.0 - alpha_phi) * phi_prev + alpha_phi * phi_inst, phi_prev),
            torch.ones_like(phi_prev),
        )
        lc.phi_n = torch.clamp(phi_new, 0.15, 1.0)
        if bio is not None:
            bio.n_avail_fac = lc.phi_n.clone()

        # Allocate acquired plant N proportionally across (leaf, root, wood) demands (exact N conservation!)
        w_nsum = torch.clamp(w_nl + w_nr + w_nw, min=1.0e-16)
        n_in_leaf = n_supply_tot * (w_nl / w_nsum)
        n_in_root = n_supply_tot * (w_nr / w_nsum)
        n_in_wood = n_supply_tot - n_in_leaf - n_in_root

        # Subtract C spent on symbiotic BNF from pos_in and add to autotrophic respiration ra_eff!
        pos_in = torch.clamp(pos_in - c_bnf_spent, min=0.0)
        ra_eff = ra_eff + c_bnf_spent * inv_dt
        # Transfer FUN 2.0 mycorrhizal/root C expenditure from plant growth to soil (NOT respired to atmosphere)
        if enable_explicit_soil_microbes:
            pos_in = torch.clamp(pos_in - dc_myc, min=0.0)

        # Enforce maximum physiological tissue C:N stoichiometry against per-organ post-uptake live N pools
        in_l_pos = f_leaf * pos_in
        in_r_pos = f_root * pos_in
        in_w_pos = f_wood * pos_in
        c_cap_l = torch.clamp(torch.clamp(lc.n_leaf + n_in_leaf, min=0.0) * CN_LEAF_OVERFLOW_MAX - lc.c_leaf, min=0.0)
        c_cap_r = torch.clamp(torch.clamp(lc.n_root + n_in_root, min=0.0) * CN_ROOT_OVERFLOW_MAX - lc.c_root, min=0.0)
        c_cap_w = torch.clamp(torch.clamp(lc.n_wood + n_in_wood, min=0.0) * (1.5 * CN_WOOD_TARGET) - lc.c_wood, min=0.0)
        ex_l = torch.clamp(in_l_pos - c_cap_l, min=0.0)
        ex_r = torch.clamp(in_r_pos - c_cap_r, min=0.0)
        ex_w = torch.clamp(in_w_pos - c_cap_w, min=0.0)
        r_excess = ex_l + ex_r + ex_w
        in_l_pos = in_l_pos - ex_l
        in_r_pos = in_r_pos - ex_r
        in_w_pos = in_w_pos - ex_w
        ra_eff = ra_eff + r_excess * inv_dt

        neg_pos = neg_capped > 0.0
        draw_l = torch.where(neg_pos, torch.clamp(neg_capped * (lc.c_leaf / live_tot) / torch.clamp(lc.c_leaf, min=1.0e-8), max=1.0), torch.zeros_like(neg_capped))
        draw_r = torch.where(neg_pos, torch.clamp(neg_capped * (lc.c_root / live_tot) / torch.clamp(lc.c_root, min=1.0e-8), max=1.0), torch.zeros_like(neg_capped))
        draw_w = torch.where(neg_pos, torch.clamp(neg_capped * (lc.c_wood / live_tot) / torch.clamp(lc.c_wood, min=1.0e-8), max=1.0), torch.zeros_like(neg_capped))
        n_minz_l = torch.clamp(lc.n_leaf, min=0.0) * draw_l
        n_minz_r = torch.clamp(lc.n_root, min=0.0) * draw_r
        n_minz_w = torch.clamp(lc.n_wood, min=0.0) * draw_w
        n_minz_tot = n_minz_l + n_minz_r + n_minz_w

    npp_eff = gpp - ra_eff
    in_leaf = in_l_pos - neg_capped * (lc.c_leaf / live_tot)
    in_wood = in_w_pos * slow_acc - neg_capped * (lc.c_wood / live_tot)
    in_root = in_r_pos - neg_capped * (lc.c_root / live_tot)

    # Apply carbon growth & turnover with Neumaier/Kahan summation
    c_leaf_m, leaf_comp = _kahan_add(lc.c_leaf, in_leaf, lc.c_leaf_comp)
    c_root_m, root_comp = _kahan_add(lc.c_root, in_root, lc.c_root_comp)
    c_wood_m, wood_comp = _kahan_add(lc.c_wood, in_wood, lc.c_wood_comp)

    turn_l = f_turn_l * torch.clamp(c_leaf_m, min=0.0) * is_land
    turn_r = f_turn_r * torch.clamp(c_root_m, min=0.0) * is_land
    turn_w = f_turn_w * torch.clamp(c_wood_m, min=0.0) * is_land

    c_leaf_1, leaf_comp = _kahan_add(c_leaf_m, -turn_l, leaf_comp)
    c_root_1, root_comp = _kahan_add(c_root_m, -turn_r, root_comp)
    c_wood_1, wood_comp = _kahan_add(c_wood_m, -turn_w, wood_comp)

    c_lit_fast_m, lf_comp = _kahan_add(lc.c_lit_fast, turn_l + turn_r, lc.c_lit_fast_comp)
    c_lit_slow_m, ls_comp = _kahan_add(lc.c_lit_slow, turn_w, lc.c_lit_slow_comp)

    # 4. Litter & Vertically Resolved 5-Layer Soil / Permafrost C & N Decomposition (Koven et al., 2013)
    #    or Trait-Based MIMICS-CN + CORPSE + FUN 2.0 Soil Microbes (Theme F)
    if enable_explicit_soil_microbes:
        if not enable_nitrogen:
            dc_myc = torch.zeros_like(pos_in)
            n_ecm_mine = torch.zeros_like(pos_in)
            c_ecm_dep = torch.zeros_like(pos_in)
            assert lc.n_som_c is not None and lc.f_ecm_diag is not None
            f_ecm_cur = bio.f_ecm if (bio is not None and bio.f_ecm is not None) else lc.f_ecm_diag
            fun_cost = compute_fun2_mycorrhizal_cost(
                n_min=torch.clamp(lc.n_min, min=0.0) if lc.n_min is not None else torch.zeros_like(pos_in),
                n_som_c=lc.n_som_c,
                c_root=lc.c_root,
                n_leaf=lc.n_leaf if lc.n_leaf is not None else torch.zeros_like(pos_in),
                t_soil_c=t0_c,
                f_ecm=f_ecm_cur,
            )
            n_min_immob_avail = torch.clamp(lc.n_min, min=0.0) if lc.n_min is not None else torch.zeros_like(pos_in)
            nturn_ll_in = torch.zeros_like(pos_in)
            nturn_rl_in = torch.zeros_like(pos_in)
            nturn_w_in = torch.zeros_like(pos_in)
        else:
            n_min_immob_avail = torch.clamp(lc.n_min - u_soil, min=0.0) * is_land
            nturn_ll_in = nturn_l_lit
            nturn_rl_in = nturn_r_lit
            nturn_w_in = nturn_w_tot
        assert fun_cost is not None
        rh_mic_kg, dn_min_mic, _ = step_soil_microbes_mimics_fun(
            lc=lc,
            is_land=is_land,
            turn_l=turn_l,
            turn_r=turn_r,
            turn_w=turn_w,
            nturn_l_lit=nturn_ll_in,
            nturn_r_lit=nturn_rl_in,
            nturn_w=nturn_w_in,
            t_soil_c=t0_c,
            f_moist_0=f_moist[0],
            f_freeze_0=f_freeze[0],
            n_min_avail_immob=n_min_immob_avail,
            dc_myc=dc_myc,
            n_ecm_mine=n_ecm_mine,
            c_ecm_dep=c_ecm_dep,
            fun_cost=fun_cost,
            dt=dt,
            slow_acc=slow_acc,
            soil_clay=soil_clay,
            bio=bio,
        )
        assert lc.c_lit_m is not None and lc.c_lit_s is not None
        assert lc.c_lit_m_comp is not None and lc.c_lit_s_comp is not None
        c_lit_fast_1, lf_comp = lc.c_lit_m, lc.c_lit_m_comp
        c_lit_slow_1, ls_comp = lc.c_lit_s, lc.c_lit_s_comp
        c_soil_new, soil_comp = lc.c_soil, lc.c_soil_comp
        rh_lit_kg = rh_mic_kg
        rh_soil_kg = torch.zeros_like(rh_mic_kg)
        if enable_nitrogen:
            n_leaf_1, nl_comp = _kahan_add(lc.n_leaf, n_in_leaf - n_minz_l - nturn_l_tot, lc.n_leaf_comp)
            n_root_1, nr_comp = _kahan_add(lc.n_root, n_in_root - n_minz_r - nturn_r_tot, lc.n_root_comp)
            n_wood_1, nw_comp = _kahan_add(lc.n_wood, (n_in_wood - n_minz_w) * slow_acc - nturn_w_tot, lc.n_wood_comp)
            assert lc.n_lit_m is not None and lc.n_lit_s is not None
            assert lc.n_lit_m_comp is not None and lc.n_lit_s_comp is not None
            n_lf_1, nlf_comp = lc.n_lit_m, lc.n_lit_m_comp
            n_ls_1, nls_comp = lc.n_lit_s, lc.n_lit_s_comp
            n_soil_new, nsoil_comp = lc.n_soil, lc.n_soil_comp

            n_dep_in = (torch.clamp(n_dep_kgn_m2s, min=0.0) * dt * is_land) if n_dep_kgn_m2s is not None else torch.zeros_like(pos_in)
            dn_min_bio = n_dep_in + bnf_asym + dn_min_mic + n_minz_tot - u_soil
            n_min_1, nmin_comp = _kahan_add(lc.n_min, dn_min_bio, lc.n_min_comp)

            n_min_pos = torch.clamp(n_min_1, min=0.0) * is_land
            wet_leach = torch.clamp((sat_frac[0] - 0.35) / 0.65, 0.0, 1.0) * f_freeze[0]
            wet_denit = torch.clamp((sat_frac[0] - 0.65) / 0.35, 0.0, 1.0) * f_t_soil[0] * f_freeze[0]
            k_leach = N_LEACH_RATE_YR * wet_leach
            k_denit = N_DENIT_RATE_YR * wet_denit
            k_loss_tot = k_leach + k_denit
            f_loss = -torch.expm1(-torch.clamp(k_loss_tot * dt_yr, max=20.0))
            n_loss_tot = f_loss * n_min_pos
            n_leach = torch.where(k_loss_tot > 1.0e-12, n_loss_tot * (k_leach / torch.clamp(k_loss_tot, min=1.0e-12)), torch.zeros_like(n_loss_tot))
            n_denit = n_loss_tot - n_leach
            n_min_2, nmin_comp = _kahan_add(n_min_1, -n_loss_tot, nmin_comp)
    else:
        env0 = env_soil[0]
        k_lf = -torch.expm1(-torch.clamp((dt_yr / TAU_LIT_FAST_YR) * env0, max=20.0))
        k_ls = -torch.expm1(-torch.clamp((dt_yr_slow / TAU_LIT_SLOW_YR) * env0, max=20.0))
        dec_lf = k_lf * torch.clamp(c_lit_fast_m, min=0.0)
        dec_ls = k_ls * torch.clamp(c_lit_slow_m, min=0.0)
        dec_ls_1x = dec_ls / slow_acc
        c_lit_fast_1, lf_comp = _kahan_add(c_lit_fast_m, -dec_lf, lf_comp)
        c_lit_slow_1, ls_comp = _kahan_add(c_lit_slow_m, -dec_ls, ls_comp)

        rh_lit_kg = (1.0 - HUMIF_FRAC_FAST) * dec_lf + (1.0 - HUMIF_FRAC_SLOW) * dec_ls_1x
        humif_in = HUMIF_FRAC_FAST * dec_lf + HUMIF_FRAC_SLOW * dec_ls_1x
        humif_soil = humif_in * slow_acc

        d_soil_in = torch.zeros_like(lc.c_soil)
        d_soil_in[0] = 0.70 * humif_soil
        d_soil_in[1] = 0.30 * humif_soil

        depth_fac = torch.exp(-z_mid / SOIL_Z_TAU_M)
        k_soil = -torch.expm1(-torch.clamp((dt_yr_slow / TAU_SOIL_BASE_YR) * depth_fac * env_soil, max=20.0))
        c_soil_m, soil_comp = _kahan_add(lc.c_soil, d_soil_in, lc.c_soil_comp)
        dec_soil = k_soil * torch.clamp(c_soil_m, min=0.0)
        c_soil_1, soil_comp = _kahan_add(c_soil_m, -dec_soil, soil_comp)
        rh_soil_kg = dec_soil.sum(dim=0) / slow_acc

        # Conservative vertical cryoturbation / bioturbation mixing across the 5 soil layers
        c_conc = torch.clamp(c_soil_1, min=0.0) / dz
        dz_int = 0.5 * (dz[:-1] + dz[1:])
        f_mix = -(SOIL_CRYO_DIFF_M2_YR * dt_yr_slow) * (c_conc[1:] - c_conc[:-1]) / dz_int
        f_cap = 0.25 * torch.minimum(torch.clamp(c_soil_1[:-1], min=0.0), torch.clamp(c_soil_1[1:], min=0.0))
        f_mix = torch.clamp(f_mix, -f_cap, f_cap)
        z_row = torch.zeros_like(c_soil_1[0:1])
        d_mix = (torch.cat([z_row, f_mix], dim=0) - torch.cat([f_mix, z_row], dim=0)) * is_land.unsqueeze(0)
        c_soil_new, soil_comp = _kahan_add(c_soil_1, d_mix, soil_comp)

        # Advance soil & litter Nitrogen pools in lockstep (exact conservation!)
        if enable_nitrogen:
            n_leaf_1, nl_comp = _kahan_add(lc.n_leaf, n_in_leaf - n_minz_l - nturn_l_tot, lc.n_leaf_comp)
            n_root_1, nr_comp = _kahan_add(lc.n_root, n_in_root - n_minz_r - nturn_r_tot, lc.n_root_comp)
            n_wood_1, nw_comp = _kahan_add(lc.n_wood, (n_in_wood - n_minz_w) * slow_acc - nturn_w_tot, lc.n_wood_comp)

            n_lf_m, nlf_comp = _kahan_add(lc.n_lit_fast, nturn_l_lit + nturn_r_lit, lc.n_lit_fast_comp)
            n_ls_m, nls_comp = _kahan_add(lc.n_lit_slow, nturn_w_tot, lc.n_lit_slow_comp)
            dec_nlf = k_lf * torch.clamp(n_lf_m, min=0.0)
            dec_nls = k_ls * torch.clamp(n_ls_m, min=0.0)
            dec_nls_1x = dec_nls / slow_acc
            n_lf_1, nlf_comp = _kahan_add(n_lf_m, -dec_nlf, nlf_comp)
            n_ls_1, nls_comp = _kahan_add(n_ls_m, -dec_nls, nls_comp)

            # Litter N released -> humified soil organic N (targeting CN_SOIL_TARGET) + mineral N net flux
            n_lit_rel = torch.clamp(dec_nlf - u_don, min=0.0) + dec_nls_1x
            n_humif_target = humif_in / CN_SOIL_TARGET
            # If litter N < target, immobilize from available n_min (after uptake) without going negative
            n_min_post_up = torch.clamp(lc.n_min - u_soil, min=0.0) * is_land
            n_immob_need = torch.clamp(n_humif_target - n_lit_rel, min=0.0)
            n_immob = torch.minimum(n_immob_need, 0.5 * n_min_post_up)
            n_humif_actual = torch.where(n_lit_rel >= n_humif_target, n_humif_target, n_lit_rel + n_immob)
            n_min_from_lit = n_lit_rel - n_humif_actual  # Positive = mineralization, negative = -n_immob
            n_humif_soil = n_humif_actual * slow_acc

            d_nsoil_in = torch.zeros_like(lc.n_soil)
            d_nsoil_in[0] = 0.70 * n_humif_soil
            d_nsoil_in[1] = 0.30 * n_humif_soil

            n_soil_m, nsoil_comp = _kahan_add(lc.n_soil, d_nsoil_in, lc.n_soil_comp)
            dec_nsoil = k_soil * torch.clamp(n_soil_m, min=0.0)
            n_soil_1, nsoil_comp = _kahan_add(n_soil_m, -dec_nsoil, nsoil_comp)
            n_min_from_soil = dec_nsoil.sum(dim=0) / slow_acc

            # Conservative cryoturbation mixing of 5-layer soil N
            n_conc = torch.clamp(n_soil_1, min=0.0) / dz
            fn_mix = -(SOIL_CRYO_DIFF_M2_YR * dt_yr_slow) * (n_conc[1:] - n_conc[:-1]) / dz_int
            fn_cap = 0.25 * torch.minimum(torch.clamp(n_soil_1[:-1], min=0.0), torch.clamp(n_soil_1[1:], min=0.0))
            fn_mix = torch.clamp(fn_mix, -fn_cap, fn_cap)
            dn_mix = (torch.cat([z_row, fn_mix], dim=0) - torch.cat([fn_mix, z_row], dim=0)) * is_land.unsqueeze(0)
            n_soil_new, nsoil_comp = _kahan_add(n_soil_1, dn_mix, nsoil_comp)

            # Atmospheric LNOx deposition + asymbiotic BNF + mineralization - uptake -> mineral N pool
            n_dep_in = (torch.clamp(n_dep_kgn_m2s, min=0.0) * dt * is_land) if n_dep_kgn_m2s is not None else torch.zeros_like(pos_in)
            dn_min_bio = n_dep_in + bnf_asym + n_min_from_lit + n_min_from_soil + n_minz_tot - u_soil
            n_min_1, nmin_comp = _kahan_add(lc.n_min, dn_min_bio, lc.n_min_comp)

            # Leaching (wet soil drainage) & anaerobic denitrification (waterlogged warm soils)
            n_min_pos = torch.clamp(n_min_1, min=0.0) * is_land
            wet_leach = torch.clamp((sat_frac[0] - 0.35) / 0.65, 0.0, 1.0) * f_freeze[0]
            wet_denit = torch.clamp((sat_frac[0] - 0.65) / 0.35, 0.0, 1.0) * f_t_soil[0] * f_freeze[0]
            k_leach = N_LEACH_RATE_YR * wet_leach
            k_denit = N_DENIT_RATE_YR * wet_denit
            k_loss_tot = k_leach + k_denit
            f_loss = -torch.expm1(-torch.clamp(k_loss_tot * dt_yr, max=20.0))
            n_loss_tot = f_loss * n_min_pos
            n_leach = torch.where(k_loss_tot > 1.0e-12, n_loss_tot * (k_leach / torch.clamp(k_loss_tot, min=1.0e-12)), torch.zeros_like(n_loss_tot))
            n_denit = n_loss_tot - n_leach
            n_min_2, nmin_comp = _kahan_add(n_min_1, -n_loss_tot, nmin_comp)

    # 5. Process-Based MAML SPITFIRE Wildfire (Thonicke et al., 2010; Rothermel, 1972; Byram, 1959)
    t_air_c = torch.clamp(t_sfc_k - C.T_FREEZE, min=-40.0, max=55.0)
    dp_dep = torch.clamp(vpd_pa / 160.0, 0.0, 35.0)
    di_inc = torch.clamp(t_air_c, min=0.0) * dp_dep * (dt / C.SECONDS_PER_DAY)
    # dt-invariant continuous Nesterov rainfall damping (3 mm actual accumulated rain damps DI by 86%,
    # while brief 12-min dry-lightning showers of ~0.1 mm do not falsely extinguish ignition danger!)
    p_step_mm = torch.clamp(precip_kgm2s, min=0.0) * dt
    is_wet_step = (precip_kgm2s * C.SECONDS_PER_DAY) > 3.0
    di_inc_eff = torch.where(is_wet_step, torch.zeros_like(di_inc), di_inc)
    di_damped = lc.fire_di * torch.exp(-p_step_mm / 1.5)
    di_new = torch.where(f_snow > 0.20, torch.zeros_like(lc.fire_di), torch.clamp(di_damped + di_inc_eff, 0.0, FIRE_DI_MAX)) * is_land
    lc.fire_di = di_new

    fdi = -torch.expm1(-FIRE_DI_K * di_new)
    fc4_pos = torch.clamp(f_c4, 0.0, 1.0) if f_c4 is not None else torch.zeros_like(fdi)
    slope_pos = torch.clamp(slope_tan, 0.0, 0.75) if slope_tan is not None else torch.zeros_like(fdi)

    # Multi-class fuel bed (Thonicke et al., 2010): 1h fine litter + dry-cured C4 grass vs. 100h coarse woody litter
    f_cure = torch.clamp(0.25 + 0.75 * fdi, 0.25, 1.0)
    c_grass_cured = f_cure * fc4_pos * torch.clamp(c_leaf_1, min=0.0)
    c_fuel_1h = torch.clamp(c_lit_fast_1, min=0.0) + c_grass_cured
    c_fuel_100h = torch.clamp(c_lit_slow_1, min=0.0)
    fuel_tot = c_fuel_1h + c_fuel_100h
    w_1h = c_fuel_1h / torch.clamp(fuel_tot, min=1.0e-6)
    fuel_surf = c_fuel_1h + 0.65 * c_fuel_100h
    f_fuel = torch.clamp((fuel_surf - FIRE_FUEL_MIN_KGC) / 0.38, 0.0, 1.0)

    # Differential Rothermel (1972) fuel moisture damping with root-zone & evergreen sub-canopy retention (Cochrane, 2003)
    sat_sub = 0.40 * sat_frac[1] + 0.35 * sat_frac[2] + 0.25 * sat_frac[3]
    fevg_pos = torch.clamp(f_evg, 0.0, 1.0) if f_evg is not None else torch.full_like(fdi, 0.5)
    f_can_hum = fevg_pos * (1.0 - fc4_pos) * torch.clamp((hc_pos - 9.0) * (1.0 / 9.0), 0.0, 1.0)
    sat_eff_1h = torch.clamp(0.30 * sat_frac[0] + 0.55 * sat_sub * f_can_hum, 0.0, 0.95)
    sat_eff_100h = torch.clamp(0.55 * sat_frac[0] + 0.40 * sat_sub * f_can_hum, 0.0, 0.95)
    r_m_1h = torch.clamp(1.0 - fdi * (1.0 - sat_eff_1h), 0.04, 1.0)
    r_m_100h = torch.clamp(1.0 - 0.72 * fdi * (1.0 - sat_eff_100h), 0.08, 1.0)
    r_moist = w_1h * r_m_1h + (1.0 - w_1h) * r_m_100h
    eta_m = torch.clamp(1.0 - 2.59 * r_moist + 5.11 * (r_moist ** 2) - 3.52 * (r_moist ** 3), 0.0, 1.0)
    eta_m_100h = torch.clamp(1.0 - 2.59 * r_m_100h + 5.11 * (r_m_100h ** 2) - 3.52 * (r_m_100h ** 3), 0.0, 1.0)

    # Fuel-bed baseline ROS (fast cured savanna grass ~8.5 m/min vs. forest litter ~3.5 m/min), wind & slope (Rothermel Eq. 51)
    grass_ros_w = torch.clamp(0.65 * fc4_pos + 0.35 * w_1h * (1.0 - torch.tanh(hc_pos / 4.0)), 0.0, 1.0)
    ros_base = FIRE_ROS_BASE_M_MIN + 5.0 * grass_ros_w
    u_fwd_ms = torch.clamp(u10_ms, min=0.0) * (1.0 - 0.45 * torch.tanh(hc_pos / 8.0))
    u_fwd_mmin = u_fwd_ms * 60.0
    phi_w = 0.05 * torch.pow(torch.clamp(u_fwd_mmin, max=1200.0), 0.85)
    phi_s = 3.5 * (slope_pos * slope_pos)
    crop_fire_sup = 1.0 - 0.80 * (torch.clamp(f_crop, 0.0, 1.0) if f_crop is not None else 0.0)
    ros_f = torch.clamp(ros_base * eta_m * (1.0 + phi_w + phi_s) * f_fuel * crop_fire_sup, 0.0, 60.0)
    ros_b = ros_f * torch.exp(-0.012 * torch.clamp(u_fwd_mmin, max=500.0))

    # Wind-dependent ellipse length-to-breadth ratio L_B & unsuppressed multi-day natural fire duration (Pfeiffer et al., 2013)
    l_b = 1.0 + 8.729 * torch.pow(1.0 - torch.exp(-0.03 * torch.clamp(u_fwd_ms, max=30.0)), 2.155)
    t_fire_min = float(FIRE_MAX_DURATION_MIN) / (1.0 + 240.0 * torch.exp(-11.06 * fdi))
    d_major_m = (ros_f + ros_b) * t_fire_min
    a_fire_cap = max(crm_dx_m * crm_dx_m, 5.0e7)
    a_fire_m2 = torch.clamp((0.25 * math.pi / l_b) * (d_major_m * d_major_m), max=a_fire_cap)

    # Byram (1959) fireline intensity I_B [kW m^-1] & self-extinction threshold (50 kW m^-1)
    # Factor 2.0 converts kg C -> kg dry biomass; includes cured 1h grass/fine litter + moisture-damped 100h coarse litter
    fc_dm = 2.0 * (0.80 * c_fuel_1h + 0.35 * eta_m_100h * c_fuel_100h)
    i_byram = FIRE_HEAT_CONTENT_KJ * fc_dm * (ros_f / 60.0)
    can_sustain = (i_byram >= FIRE_EXTINCT_KW_M).to(dtype) * is_land

    # Van Wagner (1973) / Thonicke et al. (2010) scorch height SH & bark-thickness woody mortality
    sh_m = FIRE_SCORCH_COEF * torch.pow(torch.clamp(i_byram, min=0.0), 2.0 / 3.0) * can_sustain
    f_ck = torch.clamp((sh_m - 0.35 * hc_pos) / torch.clamp(0.65 * hc_pos, min=0.5), 0.0, 1.0)
    p_crown = 0.85 * (f_ck * f_ck * f_ck)
    # Emergent bark thickness increases allometrically with tree height (tall trees survive mild surface fires)
    d_bark_cm = 0.8 + 1.8 * torch.pow(hc_pos / 10.0, 0.6)
    tau_l_min = 1.5 + 0.002 * torch.clamp(i_byram, max=5000.0)
    tau_c_min = 2.9 * (d_bark_cm * d_bark_cm)
    r_camb = tau_l_min / torch.clamp(tau_c_min, min=0.5)
    p_camb = torch.clamp((r_camb - 0.22) / 1.78, 0.0, 1.0)
    p_mort = torch.clamp(1.0 - (1.0 - p_crown) * (1.0 - p_camb), 0.0, 1.0) * can_sustain

    # Cloud-to-ground lightning ignitions [ignitions m^-2] & continuous SPITFIRE burn probability
    # In MAML subgrid mode, thunderstorms emit anvil/gust-front CG strikes ("dry lightning") across
    # adjacent dry subcolumns of the same parent grid cell, not solely inside the wet rain shaft
    # where precip > 3 mm/d resets FDI to zero. Blending 50% local + 50% parent-cell mean strictly
    # conserves total parent-cell CG strikes while enabling realistic dry-lightning ignition.
    use_maml_patch = (maml_shape is not None) and (maml_shape[1] * maml_shape[2] > 1)
    cg_raw = torch.clamp(flash_cg_m2s, min=0.0) if flash_cg_m2s is not None else torch.full_like(fdi, FIRE_BG_CG_FLASH_M2S)
    if use_maml_patch and flash_cg_m2s is not None:
        assert maml_shape is not None
        nc_cg, ny_cg, nx_cg = maml_shape
        cg_3d = cg_raw.view(nc_cg, ny_cg, nx_cg)
        cg_cell_mean = cg_3d.reshape(nc_cg, ny_cg * nx_cg).mean(dim=-1, keepdim=True).expand(nc_cg, ny_cg * nx_cg).reshape(-1)
        cg_rate = 0.50 * cg_raw + 0.50 * cg_cell_mean
    else:
        cg_rate = cg_raw
    if flash_cg_m2s is not None:
        alpha_cg = -math.expm1(-dt / (FIRE_CG_EMA_DAYS * C.SECONDS_PER_DAY))
        cg_ema_prev = lc.fire_cg_ema if lc.fire_cg_ema is not None else torch.zeros_like(fdi)
        cg_ema_new = ((1.0 - alpha_cg) * cg_ema_prev + alpha_cg * cg_rate) * is_land
        lc.fire_cg_ema = cg_ema_new
        cg_eff = 0.50 * cg_rate + 0.50 * cg_ema_new
    else:
        cg_eff = cg_rate
    n_ig = FIRE_IGNIT_EFF * cg_eff * fdi * dt
    rate_raw_s = torch.minimum(n_ig * a_fire_m2 * inv_dt * crop_fire_sup, torch.full_like(fdi, FIRE_MAX_RATE_YR / SEC_PER_YEAR)) * can_sustain
    p_burn_cont = -torch.expm1(-torch.clamp(rate_raw_s * dt, min=0.0, max=0.25))

    # Discrete MAML patch burning + conservative ember spotting to unburnt neighbors
    if use_maml_patch:
        assert maml_shape is not None
        nc_m, ny_m, nx_m = maml_shape
        assert lc.fire_accum is not None
        fa_comp_prev = lc.fire_accum_comp if lc.fire_accum_comp is not None else torch.zeros_like(p_burn_cont)
        acc_raw, fa_comp_raw = _kahan_add(lc.fire_accum, p_burn_cont, fa_comp_prev)
        acc_new = acc_raw * is_land
        did_burn = (acc_new >= 1.0) & (can_sustain > 0.5)
        spread_reach = (d_major_m >= 0.40 * crm_dx_m) & did_burn
        if ny_m > 1 or nx_m > 1:
            sr_3d = spread_reach.view(nc_m, ny_m, nx_m)
            nb_fire = torch.zeros_like(sr_3d)
            if nx_m > 1:
                nb_fire = nb_fire | torch.roll(sr_3d, 1, dims=-1) | torch.roll(sr_3d, -1, dims=-1)
            if ny_m > 1:
                nb_fire = nb_fire | torch.roll(sr_3d, 1, dims=-2) | torch.roll(sr_3d, -1, dims=-2)
            ember_boost = torch.where(
                (~did_burn) & nb_fire.reshape(-1) & (can_sustain > 0.5) & (fdi > 0.25),
                torch.full_like(acc_new, 0.25),
                torch.zeros_like(acc_new),
            )
            acc_new = torch.where(is_land > 0.5, acc_new + ember_boost, acc_new)
            did_burn = did_burn | ((acc_new >= 1.0) & (can_sustain > 0.5))
        # Carry overshoot hazard above 1.0 cleanly into next ignition cycle while preserving accumulation
        lc.fire_accum = torch.where(did_burn, torch.clamp(acc_new - 1.0, 0.0, 0.99), torch.clamp(acc_new, 0.0, 1.0))
        lc.fire_accum_comp = torch.where(did_burn | (is_land < 0.5), torch.zeros_like(fa_comp_raw), fa_comp_raw)
        f_burn = did_burn.to(dtype)
        lc.patch_burned_flag = f_burn
    else:
        f_burn = p_burn_cont
        lc.patch_burned_flag = (f_burn > 1.0e-6).to(dtype)

    lc.fire_intensity_kw_m = i_byram * can_sustain
    lc.fire_scorch_m = sh_m
    lc.fire_mort_frac = p_mort

    # Combust fine (1h) litter, coarse (100h) litter, foliage, and mortality-weighted wood (exact C & N conservation!)
    wood_comb_eff = FIRE_COMBUST_WOOD * (0.25 + 0.75 * p_mort)
    leaf_comb_eff = FIRE_COMBUST_LEAF * (0.30 + 0.70 * p_mort)
    burn_lf = (f_burn * FIRE_COMBUST_LIT) * torch.clamp(c_lit_fast_1, min=0.0)
    burn_ls = (f_burn * (0.57 * FIRE_COMBUST_LIT)) * torch.clamp(c_lit_slow_1, min=0.0)
    burn_leaf = (f_burn * leaf_comb_eff) * torch.clamp(c_leaf_1, min=0.0)
    burn_wood = (f_burn * wood_comb_eff) * torch.clamp(c_wood_1, min=0.0)

    c_lit_fast_new, lf_comp = _kahan_add(c_lit_fast_1, -burn_lf, lf_comp)
    c_lit_slow_new, ls_comp = _kahan_add(c_lit_slow_1, -burn_ls, ls_comp)
    c_leaf_new, leaf_comp = _kahan_add(c_leaf_1, -burn_leaf, leaf_comp)
    c_wood_new, wood_comp = _kahan_add(c_wood_1, -burn_wood, wood_comp)

    fire_c_kg = burn_lf + burn_ls + burn_leaf + burn_wood
    fire_c_flux = fire_c_kg * inv_dt
    rh_flux = (rh_lit_kg + rh_soil_kg) * inv_dt

    # Direct EEO vegetation structure feedback on burnt MAML patches (forest-savanna bistability!)
    if enable_fire_veg_feedback and bio is not None:
        # On burnt patches, crown mortality reduces LAI & canopy height, opening the understory to C4 grass!
        lai_drop = torch.clamp(f_burn * (0.35 + 0.55 * p_mort), 0.0, 0.92)
        hc_drop = torch.clamp(f_burn * (0.65 * p_mort), 0.0, 0.85)
        if bio.lai_evg is not None and bio.lai_dec is not None:
            bio.lai_evg = torch.where(is_land > 0.5, bio.lai_evg * (1.0 - lai_drop), bio.lai_evg)
            bio.lai_dec = torch.where(is_land > 0.5, bio.lai_dec * (1.0 - lai_drop), bio.lai_dec)
            bio.lai = torch.where(is_land > 0.5, torch.clamp(bio.lai_evg + bio.lai_dec, 0.0, 8.0), bio.lai)
        else:
            bio.lai = torch.where(is_land > 0.5, torch.clamp(bio.lai * (1.0 - lai_drop), 0.0, 8.0), bio.lai)
        bio.h_canopy = torch.where(
            is_land > 0.5,
            torch.clamp(bio.h_canopy * (1.0 - hc_drop), min=0.10),
            bio.h_canopy,
        )

    # Pyrogenic nitrogen volatilization + post-fire ash N return to soil mineral pool
    if enable_nitrogen:
        burn_nlf = (f_burn * 0.75) * torch.clamp(n_lf_1, min=0.0)
        burn_nls = (f_burn * 0.40) * torch.clamp(n_ls_1, min=0.0)
        burn_nleaf = (f_burn * leaf_comb_eff) * torch.clamp(n_leaf_1, min=0.0)
        burn_nwood = (f_burn * wood_comb_eff) * torch.clamp(n_wood_1, min=0.0)

        n_lf_new, nlf_comp = _kahan_add(n_lf_1, -burn_nlf, nlf_comp)
        n_ls_new, nls_comp = _kahan_add(n_ls_1, -burn_nls, nls_comp)
        n_leaf_new, nl_comp = _kahan_add(n_leaf_1, -burn_nleaf, nl_comp)
        n_wood_new, nw_comp = _kahan_add(n_wood_1, -burn_nwood, nw_comp)

        burn_n_tot = burn_nlf + burn_nls + burn_nleaf + burn_nwood
        n_fire_vol = FIRE_N_VOL_FRAC * burn_n_tot
        n_fire_ash = burn_n_tot - n_fire_vol
        n_min_new, nmin_comp = _kahan_add(n_min_2, n_fire_ash, nmin_comp)

        lc.n_leaf = n_leaf_new * is_land
        lc.n_root = n_root_1 * is_land
        lc.n_wood = n_wood_new * is_land
        lc.n_lit_fast = n_lf_new * is_land
        lc.n_lit_slow = n_ls_new * is_land
        lc.n_soil = n_soil_new * is_land.unsqueeze(0)
        lc.n_min = n_min_new * is_land

        lc.n_leaf_comp = nl_comp * is_land
        lc.n_root_comp = nr_comp * is_land
        lc.n_wood_comp = nw_comp * is_land
        lc.n_lit_fast_comp = nlf_comp * is_land
        lc.n_lit_slow_comp = nls_comp * is_land
        lc.n_soil_comp = nsoil_comp * is_land.unsqueeze(0)
        lc.n_min_comp = nmin_comp * is_land

        lc.bnf_kgn_m2s = (bnf_sym + bnf_asym) * inv_dt
        lc.n_uptake_kgn_m2s = (u_soil + u_don + n_ecm_mine) * inv_dt
        lc.n_dep_kgn_m2s = n_dep_in * inv_dt
        lc.n_leach_kgn_m2s = n_leach * inv_dt
        lc.n_denit_kgn_m2s = n_denit * inv_dt
        lc.n_fire_kgn_m2s = n_fire_vol * inv_dt
        if enable_explicit_soil_microbes:
            lc.n_lit_m = n_lf_new * is_land
            lc.n_lit_s = n_ls_new * is_land
            lc.n_lit_m_comp = nlf_comp * is_land
            lc.n_lit_s_comp = nls_comp * is_land

    c_mask_loss = (
        torch.clamp(lc.c_leaf, min=0.0)
        + torch.clamp(lc.c_wood, min=0.0)
        + torch.clamp(lc.c_root, min=0.0)
        + torch.clamp(lc.c_lit_fast, min=0.0)
        + torch.clamp(lc.c_lit_slow, min=0.0)
        + torch.clamp(lc.c_soil, min=0.0).sum(dim=0)
    ) * (1.0 - is_land) * inv_dt
    # Commit updated carbon state & diagnostics
    lc.c_leaf = _san_p(c_leaf_new, 150.0) * is_land
    lc.c_wood = _san_p(c_wood_new, 250.0) * is_land
    lc.c_root = _san_p(c_root_1, 150.0) * is_land
    lc.c_lit_fast = _san_p(c_lit_fast_new, 150.0) * is_land
    lc.c_lit_slow = _san_p(c_lit_slow_new, 150.0) * is_land
    lc.c_soil = _san_p(c_soil_new, 500.0) * is_land.unsqueeze(0)
    lc.c_leaf_comp = _san_cmp(leaf_comp) * is_land
    lc.c_wood_comp = _san_cmp(wood_comp) * is_land
    lc.c_root_comp = _san_cmp(root_comp) * is_land
    lc.c_lit_fast_comp = _san_cmp(lf_comp) * is_land
    lc.c_lit_slow_comp = _san_cmp(ls_comp) * is_land
    lc.c_soil_comp = _san_cmp(soil_comp) * is_land.unsqueeze(0)
    if enable_explicit_soil_microbes:
        lc.c_lit_m = _san_p(c_lit_fast_new, 150.0) * is_land
        lc.c_lit_s = _san_p(c_lit_slow_new, 150.0) * is_land
        lc.c_lit_m_comp = _san_cmp(lf_comp) * is_land
        lc.c_lit_s_comp = _san_cmp(ls_comp) * is_land
    _sync_lai_and_shed_excess_leaf(lc, bio, surf_type, f_evg, dt, enable_nitrogen)
    if enable_land_phosphorus:
        step_land_phosphorus(
            lc=lc,
            is_land=is_land,
            f_turn_l=f_turn_l,
            f_turn_r=f_turn_r,
            f_turn_w=f_turn_w,
            pos_in=pos_in,
            f_leaf=f_leaf,
            f_root=f_root,
            f_wood=f_wood,
            t_soil_c=t0_c,
            f_moist_0=f_moist[0],
            f_freeze_0=f_freeze[0],
            sat_frac_0=sat_frac[0],
            dt=dt,
            slow_acc=slow_acc,
            soil_clay=soil_clay,
            dust_dep_kgm2s=dust_dep_kgm2s,
            p_weath_kgp_m2s=p_weath_kgp_m2s,
            bio=bio,
            close_p_box=close_p_box,
            burn_frac_lit=f_burn * FIRE_COMBUST_LIT,
            burn_frac_lits=f_burn * (0.57 * FIRE_COMBUST_LIT),
            burn_frac_leaf=f_burn * leaf_comb_eff,
            burn_frac_wood=f_burn * wood_comb_eff,
        )

    fluv_f = min(max(float(fluvial_c_leach_frac), 0.0), 1.0)
    c_leach = fluv_f * torch.clamp(rh_flux, min=0.0)
    rh_atm = rh_flux - c_leach
    lc.gpp_kgc_m2s = gpp
    lc.ra_kgc_m2s = ra_eff
    lc.npp_kgc_m2s = npp_eff
    lc.rh_kgc_m2s = rh_atm
    lc.c_leach_kgc_m2s = c_leach
    lc.fire_c_kgc_m2s = fire_c_flux
    lc.nbp_kgc_m2s = npp_eff - rh_atm - fire_c_flux - c_mask_loss
    lc.fire_bc_kg_m2s = FIRE_EF_BC * fire_c_flux
    lc.fire_oc_kg_m2s = FIRE_EF_OC * fire_c_flux
    lc.burned_frac_s = f_burn * inv_dt


def diagnose_land_carbon_metrics(
    lc: LandCarbonState,
    area_cell: torch.Tensor,
    surf_type: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute global terrestrial C [Pg C, Pg C/yr] and N [Pg N, Tg N/yr] stocks & fluxes in float64.

    Handles both host-cell `[N_cells]` and MAML subcolumn `[N_cells * Ny * Nx]` shapes automatically.
    """
    area_c = area_cell.detach().cpu().to(torch.float64)
    nc = area_c.shape[0]
    m_tot = lc.c_leaf.shape[0]
    if m_tot != nc and (m_tot % nc == 0):
        n_sub = m_tot // nc
        area = (area_c / float(n_sub)).unsqueeze(1).expand(nc, n_sub).reshape(m_tot)
    else:
        area = area_c

    kg_to_pg = 1.0e-12
    kg_s_to_pg_yr = 1.0e-12 * SEC_PER_YEAR
    kg_s_to_tgn_yr = 1.0e-9 * SEC_PER_YEAR

    def _flux_pg(t: torch.Tensor) -> float:
        return float((t.detach().cpu().to(torch.float64) * area).sum().item() * kg_s_to_pg_yr)

    def _flux_tgn(t: torch.Tensor) -> float:
        return float((t.detach().cpu().to(torch.float64) * area).sum().item() * kg_s_to_tgn_yr)

    c_leaf_64 = lc.c_leaf.detach().cpu().to(torch.float64) + lc.c_leaf_comp.detach().cpu().to(torch.float64)
    c_root_64 = lc.c_root.detach().cpu().to(torch.float64) + lc.c_root_comp.detach().cpu().to(torch.float64)
    c_wood_64 = lc.c_wood.detach().cpu().to(torch.float64) + lc.c_wood_comp.detach().cpu().to(torch.float64)
    if lc.c_lit_m is not None and lc.c_lit_s is not None and lc.c_mic_r is not None and lc.c_mic_k is not None:
        assert lc.c_som_p is not None and lc.c_som_c is not None and lc.c_som_a is not None
        assert lc.c_lit_m_comp is not None and lc.c_lit_s_comp is not None
        assert lc.c_mic_r_comp is not None and lc.c_mic_k_comp is not None
        assert lc.c_som_p_comp is not None and lc.c_som_c_comp is not None and lc.c_som_a_comp is not None
        c_lf_64 = lc.c_lit_m.detach().cpu().to(torch.float64) + lc.c_lit_m_comp.detach().cpu().to(torch.float64)
        c_ls_64 = lc.c_lit_s.detach().cpu().to(torch.float64) + lc.c_lit_s_comp.detach().cpu().to(torch.float64)
        c_soil_64 = (
            lc.c_mic_r.detach().cpu().to(torch.float64) + lc.c_mic_r_comp.detach().cpu().to(torch.float64)
            + lc.c_mic_k.detach().cpu().to(torch.float64) + lc.c_mic_k_comp.detach().cpu().to(torch.float64)
            + lc.c_som_p.detach().cpu().to(torch.float64) + lc.c_som_p_comp.detach().cpu().to(torch.float64)
            + lc.c_som_c.detach().cpu().to(torch.float64) + lc.c_som_c_comp.detach().cpu().to(torch.float64)
            + lc.c_som_a.detach().cpu().to(torch.float64) + lc.c_som_a_comp.detach().cpu().to(torch.float64)
        )
    else:
        c_lf_64 = lc.c_lit_fast.detach().cpu().to(torch.float64) + lc.c_lit_fast_comp.detach().cpu().to(torch.float64)
        c_ls_64 = lc.c_lit_slow.detach().cpu().to(torch.float64) + lc.c_lit_slow_comp.detach().cpu().to(torch.float64)
        c_soil_64 = (lc.c_soil.detach().cpu().to(torch.float64) + lc.c_soil_comp.detach().cpu().to(torch.float64)).sum(dim=0)
    c_veg = float(((c_leaf_64 + c_root_64 + c_wood_64) * area).sum().item() * kg_to_pg)
    c_lit = float(((c_lf_64 + c_ls_64) * area).sum().item() * kg_to_pg)
    c_soil = float((c_soil_64 * area).sum().item() * kg_to_pg)

    c_wp = 0.0
    if lc.c_wood_prod is not None:
        c_wp_64 = lc.c_wood_prod.detach().cpu().to(torch.float64)
        if lc.c_wood_prod_comp is not None:
            c_wp_64 = c_wp_64 + lc.c_wood_prod_comp.detach().cpu().to(torch.float64)
        c_wp = float((c_wp_64 * area).sum().item() * kg_to_pg)
    c_bw = 0.0
    if lc.c_bldg_wood is not None:
        c_bw_64 = lc.c_bldg_wood.detach().cpu().to(torch.float64)
        if lc.c_bldg_wood_comp is not None:
            c_bw_64 = c_bw_64 + lc.c_bldg_wood_comp.detach().cpu().to(torch.float64)
        c_bw = float((c_bw_64 * area).sum().item() * kg_to_pg)
    out = {
        "c_veg_pgc": c_veg,
        "c_litter_pgc": c_lit,
        "c_soil_pgc": c_soil,
        "c_land_total_pgc": c_veg + c_lit + c_soil + c_wp + c_bw,
        "land_gpp_pgc_yr": _flux_pg(lc.gpp_kgc_m2s),
        "land_npp_pgc_yr": _flux_pg(lc.npp_kgc_m2s),
        "land_rh_pgc_yr": _flux_pg(lc.rh_kgc_m2s),
        "land_fire_pgc_yr": _flux_pg(lc.fire_c_kgc_m2s),
        "land_nbp_pgc_yr": _flux_pg(lc.nbp_kgc_m2s),
        # Burned area [Mha yr^-1] (1 Mha = 1e10 m^2)
        "burned_area_mha_yr": float((lc.burned_frac_s.detach().cpu().to(torch.float64) * area).sum().item() * SEC_PER_YEAR * 1.0e-10),
    }

    if lc.n_leaf is not None and lc.n_min is not None:
        nl = lc.n_leaf.detach().cpu().to(torch.float64) + lc.n_leaf_comp.detach().cpu().to(torch.float64)
        nr = lc.n_root.detach().cpu().to(torch.float64) + lc.n_root_comp.detach().cpu().to(torch.float64)
        nw = lc.n_wood.detach().cpu().to(torch.float64) + lc.n_wood_comp.detach().cpu().to(torch.float64)
        if lc.n_lit_m is not None and lc.n_lit_s is not None and lc.n_mic_r is not None and lc.n_mic_k is not None:
            assert lc.n_som_p is not None and lc.n_som_c is not None and lc.n_som_a is not None
            assert lc.n_lit_m_comp is not None and lc.n_lit_s_comp is not None
            assert lc.n_mic_r_comp is not None and lc.n_mic_k_comp is not None
            assert lc.n_som_p_comp is not None and lc.n_som_c_comp is not None and lc.n_som_a_comp is not None
            nlf = lc.n_lit_m.detach().cpu().to(torch.float64) + lc.n_lit_m_comp.detach().cpu().to(torch.float64)
            nls = lc.n_lit_s.detach().cpu().to(torch.float64) + lc.n_lit_s_comp.detach().cpu().to(torch.float64)
            ns = (
                lc.n_mic_r.detach().cpu().to(torch.float64) + lc.n_mic_r_comp.detach().cpu().to(torch.float64)
                + lc.n_mic_k.detach().cpu().to(torch.float64) + lc.n_mic_k_comp.detach().cpu().to(torch.float64)
                + lc.n_som_p.detach().cpu().to(torch.float64) + lc.n_som_p_comp.detach().cpu().to(torch.float64)
                + lc.n_som_c.detach().cpu().to(torch.float64) + lc.n_som_c_comp.detach().cpu().to(torch.float64)
                + lc.n_som_a.detach().cpu().to(torch.float64) + lc.n_som_a_comp.detach().cpu().to(torch.float64)
            )
        else:
            nlf = lc.n_lit_fast.detach().cpu().to(torch.float64) + lc.n_lit_fast_comp.detach().cpu().to(torch.float64)
            nls = lc.n_lit_slow.detach().cpu().to(torch.float64) + lc.n_lit_slow_comp.detach().cpu().to(torch.float64)
            ns = (lc.n_soil.detach().cpu().to(torch.float64) + lc.n_soil_comp.detach().cpu().to(torch.float64)).sum(dim=0)
        nm = lc.n_min.detach().cpu().to(torch.float64) + lc.n_min_comp.detach().cpu().to(torch.float64)
        n_veg = float(((nl + nr + nw) * area).sum().item() * kg_to_pg)
        n_lit = float(((nlf + nls) * area).sum().item() * kg_to_pg)
        n_soil = float((ns * area).sum().item() * kg_to_pg)
        n_min = float((nm * area).sum().item() * kg_to_pg)
        n_bw = 0.0
        if lc.n_bldg_wood is not None:
            nbw_64 = lc.n_bldg_wood.detach().cpu().to(torch.float64)
            if lc.n_bldg_wood_comp is not None:
                nbw_64 = nbw_64 + lc.n_bldg_wood_comp.detach().cpu().to(torch.float64)
            n_bw = float((nbw_64 * area).sum().item() * kg_to_pg)
        out.update(
            {
                "n_veg_pgn": n_veg,
                "n_soil_pgn": n_soil,
                "n_min_pgn": n_min,
                "n_land_total_pgn": n_veg + n_lit + n_soil + n_min + n_bw,
                "bnf_tgn_yr": _flux_tgn(lc.bnf_kgn_m2s),
                "n_uptake_tgn_yr": _flux_tgn(lc.n_uptake_kgn_m2s),
                "n_dep_tgn_yr": _flux_tgn(lc.n_dep_kgn_m2s),
                "n_leach_tgn_yr": _flux_tgn(lc.n_leach_kgn_m2s),
                "n_denit_tgn_yr": _flux_tgn(lc.n_denit_kgn_m2s),
                "n_fire_tgn_yr": _flux_tgn(lc.n_fire_kgn_m2s),
            }
        )
        if lc.phi_n is not None and lc.f_root_alloc is not None:
            if surf_type is not None:
                st_c = surf_type.detach().cpu()
                if st_c.shape[0] != m_tot and (m_tot % st_c.shape[0] == 0):
                    st_m = st_c.unsqueeze(1).expand(nc, m_tot // nc).reshape(m_tot)
                else:
                    st_m = st_c
                w_l = area * (st_m == SURF_LAND).to(torch.float64)
            else:
                w_l = area * (c_leaf_64 + c_soil_64 > 1.0e-6).to(torch.float64)
            wl_sum = max(float(w_l.sum().item()), 1.0)
            out["phi_n_mean"] = float((lc.phi_n.detach().cpu().to(torch.float64) * w_l).sum().item()) / wl_sum
            out["f_root_mean"] = float((lc.f_root_alloc.detach().cpu().to(torch.float64) * w_l).sum().item()) / wl_sum
    if lc.c_wood_prod is not None:
        out["c_wood_prod_pgc"] = float((lc.c_wood_prod.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg)
    if lc.c_bldg_wood is not None:
        out["c_bldg_wood_pgc"] = c_bw
    if lc.lulcc_c_kgc_m2s is not None:
        out["lulcc_c_pgc_yr"] = float((lc.lulcc_c_kgc_m2s.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg * SEC_PER_YEAR)
    if lc.c_mic_r is not None and lc.c_mic_k is not None and lc.c_som_p is not None and lc.c_som_c is not None and lc.c_som_a is not None:
        out["c_mic_r_pgc"] = float((lc.c_mic_r.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg)
        out["c_mic_k_pgc"] = float((lc.c_mic_k.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg)
        out["c_som_p_pgc"] = float((lc.c_som_p.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg)
        out["c_som_c_pgc"] = float((lc.c_som_c.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg)
        out["c_som_a_pgc"] = float((lc.c_som_a.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_pg)
        if lc.f_ecm_diag is not None:
            w_l_m = area * (c_leaf_64 + c_soil_64 > 1.0e-6).to(torch.float64)
            out["f_ecm_mean"] = float((lc.f_ecm_diag.detach().cpu().to(torch.float64) * w_l_m).sum().item()) / max(float(w_l_m.sum().item()), 1.0)
    if lc.p_leaf is not None and lc.p_sol is not None and lc.p_lab is not None and lc.p_sec is not None and lc.p_occ is not None:
        kg_to_tgp = 1.0e-9
        p_tot_64 = (
            lc.p_leaf.detach().cpu().to(torch.float64) + lc.p_leaf_comp.detach().cpu().to(torch.float64)
            + lc.p_root.detach().cpu().to(torch.float64) + lc.p_root_comp.detach().cpu().to(torch.float64)
            + lc.p_wood.detach().cpu().to(torch.float64) + lc.p_wood_comp.detach().cpu().to(torch.float64)
            + lc.p_lit_fast.detach().cpu().to(torch.float64) + lc.p_lit_fast_comp.detach().cpu().to(torch.float64)
            + lc.p_lit_slow.detach().cpu().to(torch.float64) + lc.p_lit_slow_comp.detach().cpu().to(torch.float64)
            + lc.p_soil.detach().cpu().to(torch.float64) + lc.p_soil_comp.detach().cpu().to(torch.float64)
            + lc.p_sol.detach().cpu().to(torch.float64) + lc.p_sol_comp.detach().cpu().to(torch.float64)
            + lc.p_lab.detach().cpu().to(torch.float64) + lc.p_lab_comp.detach().cpu().to(torch.float64)
            + lc.p_sec.detach().cpu().to(torch.float64) + lc.p_sec_comp.detach().cpu().to(torch.float64)
            + lc.p_occ.detach().cpu().to(torch.float64) + lc.p_occ_comp.detach().cpu().to(torch.float64)
        )
        out["p_land_total_tgp"] = float((p_tot_64 * area).sum().item() * kg_to_tgp)
        out["p_sol_tgp"] = float((lc.p_sol.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_tgp)
        out["p_lab_tgp"] = float((lc.p_lab.detach().cpu().to(torch.float64) * area).sum().item() * kg_to_tgp)
        out["p_biomin_tgp_yr"] = _flux_tgn(lc.p_biomin_kgp_m2s)
    return out


# Anthropogenic LULCC carbon-cycle constants (Houghton et al., 2012; Lawrence et al., 2016 LUMIP)
LULCC_CLEAR_IMMED_FRAC: float = 0.35   # Immediate clearing/slash-burn release to atmosphere [-]
LULCC_CLEAR_PROD_FRAC: float = 0.45    # Transferred to wood-product pool (tau = 15 yr) [-]
LULCC_CLEAR_LITTER_FRAC: float = 0.20  # Left on site as coarse woody slash litter [-]
LULCC_WOOD_PROD_TAU_YR: float = 15.0   # Wood-product pool decay e-folding time [yr]
LULCC_BLDG_WOOD_TAU_YR: float = 50.0   # Urban mass-timber building pool decay e-folding time [yr]
LULCC_CROP_HARV_RATE_YR: float = 0.65  # Annualized crop harvest removal rate from c_leaf [yr^-1]


def apply_lulcc_carbon_fluxes(
    lc: LandCarbonState,
    surf_type: torch.Tensor,
    f_crop: torch.Tensor,
    f_pasture: torch.Tensor,
    f_crop_prev: torch.Tensor,
    f_pasture_prev: torch.Tensor,
    dt: float,
    *,
    n_fert_kgn_m2s: torch.Tensor | None = None,
    h_canopy: torch.Tensor | None = None,
    f_urban: torch.Tensor | None = None,
    f_urban_prev: torch.Tensor | None = None,
    timber_mandate_frac: torch.Tensor | float = 0.0,
) -> None:
    """Apply mass-conserving LULCC deforestation clearing, wood-product decay, & crop harvest fluxes.

    Runs identically on CPU, MPS, and CUDA after `step_land_carbon_and_fire`, updating:
    - Deforestation/clearing when `f_managed = f_crop + f_pasture` expands: moves woody biomass
      into immediate atmospheric emission (35%), wood-product pool (45%, tau = 15 yr), and coarse
      slash litter (20%), with matching woody-N conservation.
    - Annual crop harvest export from `c_leaf` proportional to `f_crop`, respired within ~1 yr.
    - Deducts `lulcc_c_kgc_m2s` from `lc.nbp_kgc_m2s` so `prognostic_co2` sees exact LULCC emissions.
    """
    dtype = lc.c_leaf.dtype
    dev = lc.c_leaf.device
    is_land = (surf_type == SURF_LAND).to(dtype)
    dt_yr = float(dt) / SEC_PER_YEAR
    inv_dt = 1.0 / max(float(dt), 1.0)

    if lc.c_wood_prod is None:
        lc.c_wood_prod = torch.zeros_like(lc.c_wood)
    if lc.c_wood_prod_comp is None:
        lc.c_wood_prod_comp = torch.zeros_like(lc.c_wood)
    assert lc.c_wood_prod_comp is not None

    fc = torch.clamp(f_crop, 0.0, 1.0) * is_land
    fp = torch.clamp(f_pasture, 0.0, 1.0) * is_land
    if f_urban is not None:
        fu = torch.clamp(f_urban, 0.0, 1.0) * is_land
        fu_prev = torch.clamp(f_urban_prev if f_urban_prev is not None else fu, 0.0, 1.0) * is_land
        f_man_now = torch.clamp(fc + fp + fu, 0.0, 1.0)
        f_man_prev = torch.clamp(f_crop_prev + f_pasture_prev + fu_prev, 0.0, 1.0) * is_land
    else:
        fu = None
        f_man_now = torch.clamp(fc + fp, 0.0, 1.0)
        f_man_prev = torch.clamp(f_crop_prev + f_pasture_prev, 0.0, 1.0) * is_land

    # 1. Deforestation / land-clearing woody biomass removal on newly converted fraction
    df_expand = torch.clamp(f_man_now - f_man_prev, min=0.0)
    f_clear = torch.clamp(df_expand / torch.clamp(1.0 - f_man_prev, min=0.05), 0.0, 1.0)
    c_wood_pos = torch.clamp(lc.c_wood, min=0.0)
    c_cleared = c_wood_pos * f_clear * is_land

    # Also gently clear residual woody biomass above a managed herbaceous cap (0.5 kg C m^-2 on pure crop/pasture;
    # linearly interpolated with natural potential wood cap matching _sync_lai_and_shed_excess_leaf allometry).
    if h_canopy is not None:
        hc_lulcc = torch.clamp(h_canopy, min=0.05)
        f_cr_lulcc = hc_lulcc / (hc_lulcc + 2.0)
        c_wood_nat_cap = torch.clamp(0.056 * f_cr_lulcc * torch.pow(hc_lulcc, 1.70), min=2.0)
    else:
        c_wood_nat_cap = torch.full_like(c_wood_pos, 30.0)
    c_wood_cap = (1.0 - f_man_now) * c_wood_nat_cap + f_man_now * 0.5
    c_wood_excess = torch.clamp(c_wood_pos - c_cleared - c_wood_cap, min=0.0)
    k_clear_rem = -math.expm1(-dt_yr / 2.0)  # 2-yr clearing timescale for residual stumps/wood
    c_cleared = c_cleared + c_wood_excess * k_clear_rem * is_land

    c_clear_immed = LULCC_CLEAR_IMMED_FRAC * c_cleared
    c_clear_prod_tot = LULCC_CLEAR_PROD_FRAC * c_cleared
    c_clear_lit = c_cleared - c_clear_immed - c_clear_prod_tot
    if fu is not None:
        tm = torch.clamp(torch.as_tensor(timber_mandate_frac, device=dev, dtype=dtype), 0.0, 1.0)
        c_clear_bldg = c_clear_prod_tot * tm
        c_clear_prod = c_clear_prod_tot - c_clear_bldg
    else:
        c_clear_bldg = None
        c_clear_prod = c_clear_prod_tot

    lc.c_wood, lc.c_wood_comp = _kahan_add(lc.c_wood, -c_cleared, lc.c_wood_comp)
    z_cw = lc.c_wood <= 0.0
    lc.c_wood = torch.clamp(lc.c_wood, min=0.0) * is_land
    lc.c_wood_comp = torch.where(z_cw, torch.zeros_like(lc.c_wood_comp), lc.c_wood_comp) * is_land
    lc.c_lit_slow, lc.c_lit_slow_comp = _kahan_add(lc.c_lit_slow, c_clear_lit, lc.c_lit_slow_comp)
    z_cls = lc.c_lit_slow <= 0.0
    lc.c_lit_slow = torch.clamp(lc.c_lit_slow, min=0.0) * is_land
    lc.c_lit_slow_comp = torch.where(z_cls, torch.zeros_like(lc.c_lit_slow_comp), lc.c_lit_slow_comp) * is_land
    if lc.c_lit_s is not None and lc.c_lit_s_comp is not None:
        lc.c_lit_s, lc.c_lit_s_comp = _kahan_add(lc.c_lit_s, c_clear_lit, lc.c_lit_s_comp)
        z_clsm = lc.c_lit_s <= 0.0
        lc.c_lit_s = torch.clamp(lc.c_lit_s, min=0.0) * is_land
        lc.c_lit_s_comp = torch.where(z_clsm, torch.zeros_like(lc.c_lit_s_comp), lc.c_lit_s_comp) * is_land

    # Conserve woody nitrogen proportionally on clearing (50% coarse litter + 50% mineral N ash return)
    if lc.n_wood is not None and lc.n_wood_comp is not None and lc.n_lit_slow is not None and lc.n_lit_slow_comp is not None:
        f_w_rem = torch.where(c_wood_pos > 1.0e-6, torch.clamp(c_cleared / torch.clamp(c_wood_pos, min=1.0e-6), 0.0, 1.0), torch.zeros_like(c_cleared))
        n_w_rem = torch.clamp(lc.n_wood, min=0.0) * f_w_rem * is_land
        lc.n_wood, lc.n_wood_comp = _kahan_add(lc.n_wood, -n_w_rem, lc.n_wood_comp)
        z_nw = lc.n_wood <= 0.0
        lc.n_wood = torch.clamp(lc.n_wood, min=0.0) * is_land
        lc.n_wood_comp = torch.where(z_nw, torch.zeros_like(lc.n_wood_comp), lc.n_wood_comp) * is_land
        if fu is not None:
            tm_n = torch.clamp(torch.as_tensor(timber_mandate_frac, device=dev, dtype=dtype), 0.0, 1.0)
            n_to_bldg = LULCC_CLEAR_PROD_FRAC * tm_n * n_w_rem
            n_rem_pool = n_w_rem - n_to_bldg
            if lc.n_bldg_wood is None:
                lc.n_bldg_wood = torch.zeros_like(lc.n_wood)
            if lc.n_bldg_wood_comp is None:
                lc.n_bldg_wood_comp = torch.zeros_like(lc.n_wood)
            nbw_mid, nbw_comp = _kahan_add(lc.n_bldg_wood, n_to_bldg, lc.n_bldg_wood_comp)
            k_bw_n = -math.expm1(-dt_yr / LULCC_BLDG_WOOD_TAU_YR)
            n_bw_decay = torch.clamp(nbw_mid, min=0.0) * k_bw_n * is_land
            lc.n_bldg_wood, lc.n_bldg_wood_comp = _kahan_add(nbw_mid, -n_bw_decay, nbw_comp)
            z_nbw = lc.n_bldg_wood <= 0.0
            lc.n_bldg_wood = torch.clamp(lc.n_bldg_wood, min=0.0) * is_land
            lc.n_bldg_wood_comp = torch.where(z_nbw, torch.zeros_like(lc.n_bldg_wood_comp), lc.n_bldg_wood_comp) * is_land
            lc.n_lit_slow, lc.n_lit_slow_comp = _kahan_add(lc.n_lit_slow, 0.50 * n_rem_pool, lc.n_lit_slow_comp)
            if lc.n_lit_s is not None and lc.n_lit_s_comp is not None:
                lc.n_lit_s, lc.n_lit_s_comp = _kahan_add(lc.n_lit_s, 0.50 * n_rem_pool, lc.n_lit_s_comp)
            if lc.n_min is not None and lc.n_min_comp is not None:
                lc.n_min, lc.n_min_comp = _kahan_add(lc.n_min, 0.50 * n_rem_pool + n_bw_decay, lc.n_min_comp)
            else:
                lc.n_lit_slow, lc.n_lit_slow_comp = _kahan_add(lc.n_lit_slow, n_bw_decay, lc.n_lit_slow_comp)
                if lc.n_lit_s is not None and lc.n_lit_s_comp is not None:
                    lc.n_lit_s, lc.n_lit_s_comp = _kahan_add(lc.n_lit_s, n_bw_decay, lc.n_lit_s_comp)
        else:
            lc.n_lit_slow, lc.n_lit_slow_comp = _kahan_add(lc.n_lit_slow, 0.50 * n_w_rem, lc.n_lit_slow_comp)
            if lc.n_lit_s is not None and lc.n_lit_s_comp is not None:
                lc.n_lit_s, lc.n_lit_s_comp = _kahan_add(lc.n_lit_s, 0.50 * n_w_rem, lc.n_lit_s_comp)
            if lc.n_min is not None and lc.n_min_comp is not None:
                lc.n_min, lc.n_min_comp = _kahan_add(lc.n_min, 0.50 * n_w_rem, lc.n_min_comp)

    # 2. Wood-product pool accumulation & exponential decay (tau = 15 yr)
    wp_mid, wp_comp = _kahan_add(lc.c_wood_prod, c_clear_prod, lc.c_wood_prod_comp)
    k_wp = -math.expm1(-dt_yr / LULCC_WOOD_PROD_TAU_YR)
    c_wp_decay = torch.clamp(wp_mid, min=0.0) * k_wp * is_land
    lc.c_wood_prod, lc.c_wood_prod_comp = _kahan_add(wp_mid, -c_wp_decay, wp_comp)
    z_wp = lc.c_wood_prod <= 0.0
    lc.c_wood_prod = torch.clamp(lc.c_wood_prod, min=0.0) * is_land
    lc.c_wood_prod_comp = torch.where(z_wp, torch.zeros_like(lc.c_wood_prod_comp), lc.c_wood_prod_comp) * is_land

    c_bw_decay = torch.zeros_like(c_wp_decay)
    if c_clear_bldg is not None:
        if lc.c_bldg_wood is None:
            lc.c_bldg_wood = torch.zeros_like(lc.c_wood)
        if lc.c_bldg_wood_comp is None:
            lc.c_bldg_wood_comp = torch.zeros_like(lc.c_wood)
        bw_mid, bw_comp = _kahan_add(lc.c_bldg_wood, c_clear_bldg, lc.c_bldg_wood_comp)
        k_bw = -math.expm1(-dt_yr / LULCC_BLDG_WOOD_TAU_YR)
        c_bw_decay = torch.clamp(bw_mid, min=0.0) * k_bw * is_land
        lc.c_bldg_wood, lc.c_bldg_wood_comp = _kahan_add(bw_mid, -c_bw_decay, bw_comp)
        z_bw = lc.c_bldg_wood <= 0.0
        lc.c_bldg_wood = torch.clamp(lc.c_bldg_wood, min=0.0) * is_land
        lc.c_bldg_wood_comp = torch.where(z_bw, torch.zeros_like(lc.c_bldg_wood_comp), lc.c_bldg_wood_comp) * is_land

    # 3. Annualized crop harvest export from c_leaf (C respired within ~1 yr; N recycled conservatively)
    k_harv = -torch.expm1(-torch.clamp(LULCC_CROP_HARV_RATE_YR * fc * dt_yr, max=5.0))
    c_leaf_pos = torch.clamp(lc.c_leaf, min=0.0)
    c_harv = c_leaf_pos * k_harv * is_land
    lc.c_leaf, lc.c_leaf_comp = _kahan_add(lc.c_leaf, -c_harv, lc.c_leaf_comp)
    z_cl = lc.c_leaf <= 0.0
    lc.c_leaf = torch.clamp(lc.c_leaf, min=0.0) * is_land
    lc.c_leaf_comp = torch.where(z_cl, torch.zeros_like(lc.c_leaf_comp), lc.c_leaf_comp) * is_land
    if lc.n_leaf is not None and lc.n_leaf_comp is not None:
        n_harv = torch.clamp(lc.n_leaf, min=0.0) * k_harv * is_land
        lc.n_leaf, lc.n_leaf_comp = _kahan_add(lc.n_leaf, -n_harv, lc.n_leaf_comp)
        z_nl = lc.n_leaf <= 0.0
        lc.n_leaf = torch.clamp(lc.n_leaf, min=0.0) * is_land
        lc.n_leaf_comp = torch.where(z_nl, torch.zeros_like(lc.n_leaf_comp), lc.n_leaf_comp) * is_land
        if lc.n_lit_fast is not None and lc.n_lit_fast_comp is not None and lc.n_min is not None and lc.n_min_comp is not None:
            lc.n_lit_fast, lc.n_lit_fast_comp = _kahan_add(lc.n_lit_fast, 0.50 * n_harv, lc.n_lit_fast_comp)
            lc.n_min, lc.n_min_comp = _kahan_add(lc.n_min, 0.50 * n_harv, lc.n_min_comp)

    # 4. Update LULCC carbon diagnostics & deduct net LULCC emission from NBP
    lulcc_c_flux = (c_clear_immed + c_wp_decay + c_bw_decay + c_harv) * inv_dt
    lc.lulcc_c_kgc_m2s = lulcc_c_flux
    lc.lulcc_harv_kgc_m2s = c_harv * inv_dt
    lc.nbp_kgc_m2s = lc.nbp_kgc_m2s - lulcc_c_flux
    if n_fert_kgn_m2s is not None:
        lc.n_fert_kgn_m2s = torch.clamp(n_fert_kgn_m2s, min=0.0) * is_land
