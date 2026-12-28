"""FlexPFT Optimality-Based 3D Marine Biogeochemistry & OMIP/mocsy 2.0 Carbonate Chemistry.

Couples seamlessly to AOBA's 3D SCVT Voronoi OGCM (`ocean_ogcm.py`) as a map-free
marine carbon and ecosystem module (`enable_ocean_bgc = true` by default).
Mirrors AOBA's Eco-Evolutionary Optimality (EEO) terrestrial biosphere (`biosphere.py`)
in the ocean: phytoplankton instantaneously optimize their intracellular resource
allocation (light-harvesting Chl:C vs. nutrient-uptake machinery vs. carbon fixation)
and cellular stoichiometry (variable C:N and Chl:C ratios) without requiring rigid
fixed-Redfield PFT lookup tables or costly intracellular quota tracers.

Prognostic 3D Tracers (`[N_zo, N_cells]`, float32 + Neumaier/Kahan compensation):
1. `no3`   : Dissolved inorganic nitrogen NO3- [mmol N m^-3]
2. `phy`   : Phytoplankton nitrogen biomass P [mmol N m^-3] (flexible C:N = 1/Q, Chl:N = theta_hat/Q)
3. `zoo`   : Zooplankton nitrogen biomass Z [mmol N m^-3]
4. `det_n` : Sinking particulate organic nitrogen detritus D_N [mmol N m^-3]
5. `det_c` : Sinking particulate organic carbon detritus D_C [mmol C m^-3]
6. `dic`   : Dissolved inorganic carbon C_T [mmol C m^-3]
7. `alk`   : Total alkalinity A_T [mmol eq m^-3]

Key Physical & Biogeochemical Processes:
1. **FlexPFT Optimality Growth & Photoacclimation** (Pahlow, Dietze, & Oschlies, 2013,
   *MEPS*, 473, 1-5; Pahlow & Oschlies, 2013, *MEPS*, 489, 1-16; Smith et al., 2016,
   *J. Plankton Res.*, 38, 977-992; Sasai, Smith et al., 2022, *Biogeosciences*, 19,
   4865-4882, Eqs. 2-7 & Table 1):
   - Overflow-free float32 Lambert W0 solver (`_lambert_w0_exp`) for optimal chloroplast
     Chl:C ratio `theta_hat(I, T)`, naturally reproducing deep Subsurface Chlorophyll
     Maxima (SCM) in oligotrophic subtropical gyres.
   - Optimal cellular nitrogen quota `Q(N, I, T)` and nutrient-uptake allocation `f_V`,
     producing realistic flexible C:N (~5.5 in light-limited deep layers to ~18 in
     oligotrophic gyres) and feeding variable C:N export into `det_c`.
2. **Conservative NPZD Food Web, Implicit Detritus Sinking & CaCO3 Pump**:
   - Holling Type III grazing, linear/quadratic mortality, remineralization, and
     unconditionally stable implicit vertical sinking of `det_n` and `det_c` with
     complete benthic remineralization at the seafloor (strictly closed ocean box).
   - Strictly conserves total ocean nitrogen (`no3 + phy + zoo + det_n`), total carbon
     (`dic + det_c + C_org`, zero air-sea flux), and alkalinity (`alk + no3`).
3. **OMIP / mocsy 2.0 Surface Carbonate Chemistry & Air-Sea CO2 Exchange** (Orr &
   Epitalon, 2015, *GMD*, 8, 485-499; Orr et al., 2017, *GMD*, 10, 2169-2199, Sec. 2.5
   & Tables 1-2; Lueker et al., 2000; Dickson, 1990; Millero, 1995; Weiss & Price, 1980;
   Wanninkhof, 2014):
   - Scaled float32-safe SolveSAPHE-style Newton-Raphson pH / [H+] solver on the total
     pH scale (avoids float32 underflow of [H+]^2 ~ 10^-16).
   - Exact Wanninkhof (2014) CO2 Schmidt polynomial & quadratic gas-transfer velocity
     attenuated by sea-ice cover `(1 - f_seaice)`.

AOBA Formulation Reference: Sec. 9.8, Eqs. (9.13)-(9.15) (FlexPFT Marine BGC, OMIP/mocsy 2.0 Carbonate & O2/OMZ Denitrification).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.kernels import (
    dispatch_ocean_bgc_column_metal,
    dispatch_ocean_bgc_margin_fe_metal,
    get_active_gpu_backend,
    solve_tridiagonal_batched,
)
from aoba.runtime import is_in_cuda_graph_capture_or_prep, maybe_cuda_compile
from aoba.surface import _kahan_add

# ---------------------------------------------------------------------------
# 1. FlexPFT Optimality & Ecosystem Constants (Sasai et al., 2022, Table 1; Smith et al., 2016)
# ---------------------------------------------------------------------------
FLEXPFT_MU_MAX_D: float = 4.30         # Community-mean potential max growth rate mu_max [d^-1] (Sasai et al., 2022)
FLEXPFT_V0_HAT_D: float = 3.30         # Potential max N uptake rate V_hat_0 [mol N (mol C)^-1 d^-1]
FLEXPFT_A0_HAT: float = 14.5           # Potential max N affinity A_hat_0 [m^3 (mmol N)^-1 d^-1]
FLEXPFT_ALPHA_I: float = 0.68          # Chl-specific initial P-I slope [m^2 W^-1 (g Chl)^-1 mol C d^-1]
FLEXPFT_Q_S: float = 0.0195            # Structural minimum N:C cell quota Q_s = Q_0 / 2 [mol N (mol C)^-1]
FLEXPFT_ZETA_N: float = 0.60           # Respiratory cost of inorganic N assimilation [mol C (mol N)^-1]
FLEXPFT_ZETA_CHL: float = 0.60         # Biosynthetic cost of chlorophyll [mol C (g Chl)^-1] (Pahlow et al., 2013)
FLEXPFT_RM_CHL_D: float = 0.05         # Chlorophyll maintenance respiration rate R_M^Chl [d^-1]
FLEXPFT_THETA_MAX: float = 1.05        # Physiological cap on chloroplast Chl:C [g Chl (mol C)^-1]
FLEXPFT_EA_J_MOL: float = 3.2e4        # Arrhenius activation energy E_a (Eppley 1972 Q10 ~ 1.58) [J mol^-1]
FLEXPFT_T_REF_K: float = 293.15        # Reference temperature T_ref = 20 C [K]
R_GAS_J_MOL_K: float = 8.314462618     # Universal gas constant R [J mol^-1 K^-1]

# Underwater PAR attenuation (Morel, 1988; Sasai et al., 2022)
K_PAR_WATER: float = 0.04              # Pure seawater PAR attenuation coefficient [m^-1]
K_PAR_CHL: float = 0.03                # Chlorophyll self-shading attenuation [m^2 (mg Chl)^-1]
PAR_FRAC_SW: float = 0.43              # PAR fraction of net surface shortwave if PAR not supplied [-]

# NPZD food-web & detritus export parameters (Aumont et al., 2015; Sasai et al., 2022)
ZOO_G_MAX_D: float = 1.0               # Max zooplankton grazing rate at T_ref [d^-1]
ZOO_K_GRAZE: float = 0.50              # Holling Type III half-saturation biomass [mmol N m^-3]
ZOO_ASSIM_EFF: float = 0.70            # Zooplankton N assimilation efficiency [-]
ZOO_EXCR_D: float = 0.07               # Zooplankton linear excretion to NO3/DIC [d^-1]
ZOO_MORT_QUAD_D: float = 0.28          # Zooplankton quadratic mortality to detritus [(mmol N m^-3)^-1 d^-1]
PHY_MORT_LIN_D: float = 0.015          # Phytoplankton linear mortality [d^-1]
PHY_MORT_QUAD_D: float = 0.05          # Phytoplankton quadratic aggregation mortality [(mmol N m^-3)^-1 d^-1]
DET_REMIN_D: float = 0.145             # Detritus remineralization rate at T_ref (z* ~ 160 m) [d^-1]
DET_W_SINK_M_D: float = 8.0            # Minimum / 100 m reference particulate detritus sinking speed [m d^-1]
DET_MARTIN_B: float = 0.858            # Martin curve power-law exponent b [-] (Kriest & Oschlies, 2008)
F_DET_EXPORT: float = 0.45             # Fraction of phytoplankton mortality & sloppy grazing entering sinking POC vs rapid microbial DOM recycling [-] (Aumont et al., 2015)
R_CN_ZOO: float = 106.0 / 16.0         # Zooplankton C:N Redfield stoichiometry (6.625 mol C / mol N)
RAIN_RATIO_CACO3: float = 0.07         # CaCO3 : POC export rain ratio (Aumont et al., 2015; Orr et al., 2017)

# OMIP / Wanninkhof (2014) air-sea CO2 gas exchange constants (Orr et al., 2017, Sec. 2.5 & Tables 1-2)
WANNINKHOF_A_MS: float = 6.97e-7       # Quadratic transfer coefficient for m s^-1 [m s^-1 / (m s^-1)^2]
SC_CO2_A: float = 2116.8
SC_CO2_B: float = -136.25
SC_CO2_C: float = 4.7353
SC_CO2_D: float = -0.092307
SC_CO2_E: float = 0.0007555

# Weiss & Price (1980) CO2 solubility function phi_CO2^0 [mol L^-1 atm^-1] (Orr et al., 2017, Table 2)
WEISS_A1: float = -160.7333
WEISS_A2: float = 215.4152
WEISS_A3: float = 89.8920
WEISS_A4: float = -1.47759
WEISS_B1: float = 0.029941
WEISS_B2: float = -0.027455
WEISS_B3: float = 0.0053407

# Global reference initial BGC inventories (WOA/GLODAP volumetric mmol m^-3 = 1.025 * umol kg^-1; strictly map-free)
NO3_GLOBAL_MEAN: float = 30.5          # [mmol N m^-3]
DIC_GLOBAL_MEAN: float = 2311.0        # [mmol C m^-3] (~2254 umol kg^-1 * 1.025)
ALK_GLOBAL_MEAN: float = 2422.0        # [mmol eq m^-3] (~2363 umol kg^-1 * 1.025)
FE_GLOBAL_MEAN: float = 0.60           # Deep ocean ligand-buffered dissolved Fe [nM = umol Fe m^-3]

# 3D Dissolved Iron (Fe) cycle constants (Parekh et al., 2004; Moore et al., 2004; Aumont et al., 2015)
R_FE_TO_C: float = 0.0045              # Phytoplankton Fe:C stoichiometry [umol Fe / mmol C] (= 4.5 umol Fe : 1 mol C)
FE_HALF_SAT_NM: float = 0.34           # Michaelis-Menten Fe half-saturation for phytoplankton growth [nM]
FE_LIGAND_NM: float = 0.35             # Strong Fe-binding ligand concentration protecting Fe from scavenging [nM]
FE_SCAV_EXCESS_D: float = 0.045        # Scavenging rate acting on free uncomplexed Fe' [d^-1]
FE_SCAV_BG_D: float = 0.00045          # Background particle/colloidal Fe scavenging [d^-1]
FE_SED_FLUX_BG: float = 0.08           # Deep hydrothermal/benthic background dissolved Fe flux [umol Fe m^-2 d^-1]
FE_SED_FLUX_SURF: float = 1.75         # Shelf/upper-slope reducing-sediment Fe flux e-folding over 600 m [umol Fe m^-2 d^-1]


@dataclass
class OceanBGCState:
    """3D FlexPFT marine biogeochemistry & carbonate chemistry state on the SCVT OGCM mesh."""

    # 7 core + optional Fe/O2 prognostic 3D tracers [N_zo, N_cells]
    no3: torch.Tensor                  # Dissolved nitrate NO3- [mmol N m^-3]
    phy: torch.Tensor                  # Phytoplankton N biomass [mmol N m^-3]
    zoo: torch.Tensor                  # Zooplankton N biomass [mmol N m^-3]
    det_n: torch.Tensor                # Sinking PON detritus [mmol N m^-3]
    det_c: torch.Tensor                # Sinking POC detritus [mmol C m^-3]
    dic: torch.Tensor                  # Dissolved inorganic carbon C_T [mmol C m^-3]
    alk: torch.Tensor                  # Total alkalinity A_T [mmol eq m^-3]

    # Neumaier/Kahan float32 rounding compensation buffers for slow large-reservoir tracers
    no3_comp: torch.Tensor
    dic_comp: torch.Tensor
    alk_comp: torch.Tensor

    # Instantaneous FlexPFT & OMIP diagnostics (zero-copy for Zarr / CMIP7 diagnostics)
    chl: torch.Tensor                  # 3D Chlorophyll-a concentration [mg Chl m^-3]
    npp_c: torch.Tensor                # 3D Net Primary Production [mmol C m^-3 s^-1]
    c_to_n_phy: torch.Tensor           # 3D Flexible phytoplankton C:N ratio [mol C (mol N)^-1]
    fgco2: torch.Tensor                # 2D Air-sea CO2 flux (positive into ocean) [mol C m^-2 s^-1]
    spco2_uatm: torch.Tensor           # 2D Surface ocean pCO2 [uatm]
    ph_sfc: torch.Tensor               # 2D Surface ocean pH (total scale) [-]
    intpp: torch.Tensor                # 2D Vertically integrated NPP [mol C m^-2 s^-1]
    epc100: torch.Tensor               # 2D Sinking POC export flux across ~100 m [mol C m^-2 s^-1]
    phy_c: torch.Tensor | None = None  # 3D Prognostic phytoplankton C biomass [mmol C m^-3] (exact C conservation)
    fe_sfc: torch.Tensor | None = None # 2D Surface dissolved Fe [nM = umol Fe m^-3] (view/sync of fe[0])
    fe: torch.Tensor | None = None     # 3D Dissolved iron Fe [nM = umol Fe m^-3]
    fe_comp: torch.Tensor | None = None # 3D Neumaier/Kahan compensation for fe
    omega_calc_bot: torch.Tensor | None = None # 2D Seafloor calcite saturation state Omega_calc [-]
    # Optional prognostic 3D dissolved oxygen (O2), OMZ, & marine denitrification (enable_ocean_o2_omz)
    o2: torch.Tensor | None = None             # [N_zo, N_cells] dissolved O2 [mmol O2 m^-3]
    o2_comp: torch.Tensor | None = None        # [N_zo, N_cells] Neumaier/Kahan compensation
    fgo2: torch.Tensor | None = None           # [N_cells] air-sea O2 flux (pos into ocean) [mol O2 m^-2 s^-1]
    denit_moln_m2s: torch.Tensor | None = None # [N_cells] column anaerobic denitrification [mol N m^-2 s^-1]
    omz_col_frac: torch.Tensor | None = None   # [N_cells] fraction of water column with O2 < 20 mmol m^-3
    n2fix_moln_m2s: torch.Tensor | None = None # [N_cells] surface diazotrophic N2 fixation [mol N m^-2 s^-1]
    # Optional Theme G marine microbial loop (enable_marine_microbial_loop; 3D [N_zo, N_cells])
    nh4: torch.Tensor | None = None            # Dissolved ammonium NH4+ [mmol N m^-3]
    no2: torch.Tensor | None = None            # Dissolved nitrite NO2- [mmol N m^-3]
    doc_sl: torch.Tensor | None = None         # Semi-labile DOC [mmol C m^-3]
    don_sl: torch.Tensor | None = None         # Semi-labile DON [mmol N m^-3]
    dop_sl: torch.Tensor | None = None         # Semi-labile DOP [mmol P m^-3]
    doc_sr: torch.Tensor | None = None         # Semi-refractory DOC [mmol C m^-3]
    don_sr: torch.Tensor | None = None         # Semi-refractory DON [mmol N m^-3]
    b_het_l: torch.Tensor | None = None        # Labile-DOM heterotrophic bacteria [mmol N m^-3]
    b_het_sl: torch.Tensor | None = None       # Slow copiotrophs (SAR324/SAR202) [mmol N m^-3]
    b_aoa: torch.Tensor | None = None          # Ammonia-oxidizing archaea (AOA) [mmol N m^-3]
    b_nob: torch.Tensor | None = None          # Nitrite-oxidizing bacteria (NOB) [mmol N m^-3]
    nh4_comp: torch.Tensor | None = None
    no2_comp: torch.Tensor | None = None
    doc_sl_comp: torch.Tensor | None = None
    don_sl_comp: torch.Tensor | None = None
    dop_sl_comp: torch.Tensor | None = None
    doc_sr_comp: torch.Tensor | None = None
    don_sr_comp: torch.Tensor | None = None
    b_het_l_comp: torch.Tensor | None = None
    b_het_sl_comp: torch.Tensor | None = None
    b_aoa_comp: torch.Tensor | None = None
    b_nob_comp: torch.Tensor | None = None
    rdoc_diag: torch.Tensor | None = None          # Diagnostic ultra-refractory DOC (~41 mmol C m^-3; Hansell 2013)
    n2o_ocn_moln_m2s: torch.Tensor | None = None   # [N_cells] ocean AOA N2O emission flux [mol N m^-2 s^-1]


# Theme G marine microbial loop global constants (Hansell 2013; Letscher & Moore 2015; Zakem et al. 2018, 2025)
RDOC_DIAG_MMOL_C_M3: float = 40.0 * 1.025  # Ultra-refractory DOC diagnostic background [mmol C m^-3]
MLOOP_F_DOM_LABILE: float = 0.62           # Fast labile DOM partition of exudation/sloppy feeding [-]
MLOOP_F_DOM_SL: float = 0.30               # Semi-labile DOM (SLDOM) partition [-]
MLOOP_F_DOM_SR: float = 0.08               # Semi-refractory DOM (SRDOM) partition [-]
MLOOP_CN_SLDOM: float = 12.0               # Target SLDOM C:N stoichiometry [mol C (mol N)^-1]
MLOOP_CN_SRDOM: float = 18.0               # Target SRDOM C:N stoichiometry [mol C (mol N)^-1]
MLOOP_NP_SLDOM: float = 16.0               # Target SLDOM N:P stoichiometry [mol N (mol P)^-1]
MLOOP_CN_BACT: float = 5.5                 # Prokaryotic cellular C:N stoichiometry [mol C (mol N)^-1]
MLOOP_K_PHOTO_SR_D: float = 0.008          # Euphotic UV/PAR photobleaching SRDOM -> SLDOM [d^-1]
MLOOP_PAR_PHOTO_REF: float = 20.0          # Half-saturation PAR for photobleaching [W m^-2]
MLOOP_K_CLEAVE_DOP_D: float = 1.0 / 90.0   # Preferential DOP cleavage rate (tau ~ 90 d) [d^-1]
MLOOP_K_CLEAVE_DON_D: float = 1.0 / 180.0  # Preferential DON cleavage rate (tau ~ 180 d) [d^-1]
MLOOP_K_CLEAVE_DOC_D: float = 1.0 / 365.0  # Bulk SLDOC cleavage rate (tau ~ 365 d) [d^-1]
MLOOP_VMAX_HET_L_D: float = 4.5            # Labile-DOM heterotroph max C uptake [mol C (mol C)^-1 d^-1]
MLOOP_VMAX_HET_SL_D: float = 0.65          # Slow copiotroph max C uptake [mol C (mol C)^-1 d^-1]
MLOOP_K_DOC_SL: float = 3.0                # Half-saturation SLDOC uptake [mmol C m^-3]
MLOOP_K_DOC_SR: float = 15.0               # Half-saturation SRDOC uptake [mmol C m^-3]
MLOOP_SR_PREF_SL: float = 0.15             # Relative B_het,SL affinity on SRDOM vs SLDOM [-]
MLOOP_BGE_0: float = 0.35                  # Reference bacterial growth efficiency BGE_0 [-]
MLOOP_BGE_GAMMA: float = 1.0               # Temperature-sensitivity prefactor gamma_B [-]
MLOOP_BGE_ER_J_MOL: float = 3.0e4          # Respiratory activation energy E_r [J mol^-1]
MLOOP_BGE_T0_K: float = 293.15             # Reference temperature T_0 [K]
MLOOP_MORT_BACT_D: float = 0.015           # Basal bacterial viral lysis/mortality [d^-1]
MLOOP_GRAZE_MZ_BASE_D: float = 0.015       # Basal microzooplankton grazing [d^-1]
MLOOP_GRAZE_MZ_ZOO: float = 0.85           # Zooplankton-scaled microzooplankton grazing [(mmol N m^-3)^-1 d^-1]
MLOOP_GRAZE_SL_MULT: float = 1.25          # Slow copiotroph relative microzooplankton grazing factor [-]
MLOOP_Y_AOA: float = 0.025                 # AOA biomass yield [mol N_B (mol NH4)^-1]
MLOOP_VMAX_AOA_D: float = 32.0             # AOA NH4 oxidation capacity [mol NH4 (mol N_B)^-1 d^-1]
MLOOP_K_NH4_AOA: float = 0.13              # AOA NH4 half-saturation [mmol N m^-3]
MLOOP_I_AOA: float = 3.5                   # AOA mild photoinhibition scale [W m^-2]
MLOOP_MORT_AOA_D: float = 0.04             # AOA basal loss [d^-1]
MLOOP_Y_NOB: float = 0.015                 # NOB biomass yield [mol N_B (mol NO2)^-1]
MLOOP_VMAX_NOB_D: float = 42.0             # NOB NO2 oxidation capacity [mol NO2 (mol N_B)^-1 d^-1]
MLOOP_K_NO2_NOB: float = 0.20              # NOB NO2 half-saturation [mmol N m^-3]
MLOOP_I_NOB: float = 0.6                   # NOB stronger photoinhibition scale [W m^-2] (< I_AOA)
MLOOP_K_FE_NOB: float = 0.10               # NOB Fe half-saturation [nM]
MLOOP_MORT_NOB_D: float = 0.04             # NOB basal loss [d^-1]
MLOOP_K_O2_NIT: float = 1.0                # Nitrification O2 half-saturation [mmol O2 m^-3]
MLOOP_N2O_ALPHA0: float = 5.0e-4           # Baseline oxic AOA N2O yield [mol N / mol NO2]
MLOOP_N2O_ALPHA1: float = 0.08             # Hypoxic AOA N2O yield coefficient [mmol O2 m^-3]
MLOOP_N2O_K_O2: float = 5.0                # Hypoxic AOA N2O O2 scale [mmol O2 m^-3]

_BGC_MLOOP_Q_ATTRS: tuple[str, ...] = (
    "nh4", "no2", "doc_sl", "don_sl", "dop_sl",
    "doc_sr", "don_sr", "b_het_l", "b_het_sl", "b_aoa", "b_nob",
)
_BGC_MLOOP_C_ATTRS: tuple[str, ...] = (
    "nh4_comp", "no2_comp", "doc_sl_comp", "don_sl_comp", "dop_sl_comp",
    "doc_sr_comp", "don_sr_comp", "b_het_l_comp", "b_het_sl_comp", "b_aoa_comp", "b_nob_comp",
)


O2_GLOBAL_MEAN: float = 185.0          # Reference mean ocean dissolved O2 [mmol m^-3]
R_O2_TO_C: float = 138.0 / 106.0       # Anderson & Sarmiento (1994) photosynthetic/remin O2:C ratio [-]
O2_SUBOXIC_MMOL: float = 20.0          # OMZ hypoxia threshold [mmol O2 m^-3] (Paulmier & Ruiz-Pino, 2009)
O2_HALF_SAT_MMOL: float = 5.0          # Monod half-saturation for aerobic remineralization [mmol m^-3]
R_DENIT_N_PER_O2: float = 0.8          # Stoichiometric NO3 consumed per O2-equivalent in denitrification [-]
N2FIX_MAX_MMOL_M3_D: float = 0.038     # Warm-oligotrophic diazotroph N2 fixation rate (~120 Tg N/yr globally; Monteiro et al., 2011)
N2FIX_KN_INHIB: float = 1.5            # NO3 half-inhibition for N2 fixation [mmol N m^-3]


def compute_o2_saturation_mmol_m3(temp_k: torch.Tensor, sal_psu: torch.Tensor) -> torch.Tensor:
    """Exact seawater O2 saturation concentration [mmol m^-3] (Garcia & Gordon, 1992, L&O 37, Table 1)."""
    tc = torch.clamp(temp_k - 273.15, min=-2.0, max=40.0)
    ts = torch.log((298.15 - tc) / (273.15 + tc))
    s = torch.clamp(sal_psu, min=0.0, max=45.0)
    ln_c = (
        5.80871 + 3.20291 * ts + 4.17887 * (ts ** 2) + 5.10006 * (ts ** 3)
        - 9.86643e-2 * (ts ** 4) + 3.80369 * (ts ** 5)
        + s * (-7.01577e-3 - 7.70028e-3 * ts - 1.13864e-2 * (ts ** 2) - 9.51519e-3 * (ts ** 3))
        - 2.75915e-7 * (s ** 2)
    )
    # umol kg^-1 * (rho_sw / 1000) -> mmol m^-3
    return torch.clamp(torch.exp(torch.clamp(ln_c, min=4.0, max=6.5)) * (C.RHO_SEAWATER * 1.0e-3), min=120.0, max=450.0)


def _step_ocean_o2_omz_column(
    bgc: OceanBGCState,
    ogcm,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    h0_new: torch.Tensor,
    wet_cf: torch.Tensor,
    dt: float,
    o2_c_sink_3d: torch.Tensor | None = None,
) -> None:
    """Advance 3D dissolved O2 air-sea exchange, O2 photosynthesis/remineralization, & OMZ denitrification."""
    assert bgc.o2 is not None and bgc.o2_comp is not None
    t_c = torch.clamp(ogcm.temp - 273.15, min=-2.0, max=40.0)
    wet0 = ogcm.wet_c[0].to(bgc.o2.dtype)

    # 1. Surface air-sea O2 gas exchange (Wanninkhof, 2014 Sc_O2 + exact exponential relaxation)
    o2_sat = compute_o2_saturation_mmol_m3(ogcm.temp[0], ogcm.sal[0])
    sc_o2 = torch.clamp(1920.4 - 135.6 * t_c[0] + 5.2122 * (t_c[0] ** 2) - 0.10939 * (t_c[0] ** 3) + 0.00093777 * (t_c[0] ** 4), min=150.0, max=2500.0)
    # k_w [m s^-1] = 0.251 [cm/h / (m/s)^2] * (0.01/3600) * u10^2 * sqrt(660/Sc)
    kw_o2 = (0.251 * (0.01 / 3600.0)) * (torch.clamp(u10_ocn, min=0.0, max=40.0) ** 2) * torch.sqrt(660.0 / sc_o2) * torch.clamp(1.0 - 0.97 * torch.clamp(f_seaice, 0.0, 1.0), 0.03, 1.0) * wet0
    h0_safe = torch.clamp(h0_new, min=1.0)
    k_ex = kw_o2 / h0_safe
    f_ex = -torch.expm1(-torch.clamp(k_ex * float(dt), min=0.0, max=20.0))
    do2_sfc = (o2_sat - bgc.o2[0]) * f_ex * wet0
    # Air-sea O2 flux [mol O2 m^-2 s^-1] (mmol m^-3 * m * 1e-3 / s)
    bgc.fgo2 = (do2_sfc * h0_safe * 1.0e-3) / max(float(dt), 1.0)

    # 2. 3D biological O2 production (NPP) & aerobic/suboxic remineralization + OMZ denitrification
    o2_cur = torch.clamp(bgc.o2, min=0.0)
    o2_prod = (R_O2_TO_C * torch.clamp(bgc.npp_c, min=0.0)) * float(dt) * wet_cf

    # Match total organic carbon oxidation (zooplankton respiration + water-column detrital
    # remineralization + seafloor benthic remineralization) with FlexPFT using DET_REMIN_D.
    if o2_c_sink_3d is not None:
        rem_c = (torch.clamp(o2_c_sink_3d, min=0.0) / max(float(dt), 1.0)) * wet_cf
    else:
        f_t_rem = torch.exp(torch.clamp(0.0693 * (t_c - 20.0), min=-2.0, max=2.0))
        rem_c = (DET_REMIN_D / C.SECONDS_PER_DAY) * f_t_rem * torch.clamp(bgc.det_c, min=0.0) * wet_cf
    o2_dem_rate = R_O2_TO_C * rem_c  # mmol O2 m^-3 s^-1

    # Smooth Monod transition from aerobic respiration to anaerobic denitrification below ~20 mmol m^-3
    f_ox = o2_cur / (o2_cur + O2_HALF_SAT_MMOL)
    # Exact bounded exponential O2 consumption (strictly O2 >= 0)
    k_o2_loss = (o2_dem_rate * f_ox) / torch.clamp(o2_cur, min=1.0e-4)
    do2_cons = o2_cur * (-torch.expm1(-torch.clamp(k_o2_loss * float(dt), min=0.0, max=20.0)))

    do2_tot = o2_prod - do2_cons
    do2_tot[0] = do2_tot[0] + do2_sfc
    o2_new, o2_comp_new = _kahan_add(bgc.o2, do2_tot * wet_cf, bgc.o2_comp)
    o2_unclamped = (o2_new >= 0.0) & (o2_new <= 500.0) & (wet_cf > 0.5)
    bgc.o2 = torch.clamp(o2_new, min=0.0, max=500.0) * wet_cf
    bgc.o2_comp = torch.where(o2_unclamped, o2_comp_new, torch.zeros_like(o2_comp_new)) * wet_cf

    # Anaerobic denitrification in suboxic OMZs (O2 < 20 mmol m^-3) and shallow/eutrophic benthic sediments
    # (Middelburg et al., 1996): consumes NO3-, returns +1 eq Alk per mol NO3 denitrified.
    h_eff = ogcm.h_c.clone()
    h_eff[0] = h0_safe * wet0
    wet_below = torch.cat([wet_cf[1:], torch.zeros_like(wet_cf[:1])], dim=0)
    is_bot_f = wet_cf * (1.0 - wet_below)
    z_bot_3d = torch.cumsum(h_eff * wet_cf, dim=0)
    f_shelf_z = torch.exp(-torch.clamp(z_bot_3d / 350.0, max=20.0))

    omz_gate = torch.clamp((O2_SUBOXIC_MMOL - bgc.o2) / O2_SUBOXIC_MMOL, 0.0, 1.0) * wet_cf
    no3_pos = torch.clamp(bgc.no3, min=0.0)
    denit_omz_r = R_DENIT_N_PER_O2 * o2_dem_rate * (1.0 - f_ox) * omz_gate  # mmol N m^-3 s^-1
    denit_sed_r = is_bot_f * (
        0.32 * R_DENIT_N_PER_O2 * o2_dem_rate * (0.25 + 0.75 * f_shelf_z) * (no3_pos / (no3_pos + 12.0))
    )
    k_eutro = is_bot_f * (3.5e-7 * f_shelf_z * torch.clamp((no3_pos - 32.0) / 32.0, min=0.0, max=4.0))
    k_denit = ((denit_omz_r + denit_sed_r) / torch.clamp(no3_pos, min=1.0e-4)) + k_eutro
    dno3_denit = no3_pos * (-torch.expm1(-torch.clamp(k_denit * float(dt), min=0.0, max=10.0)))
    no3_pre_den = bgc.no3
    no3_new, no3_comp_new = _kahan_add(no3_pre_den, -dno3_denit * wet_cf, bgc.no3_comp)
    no3_in_b = (no3_new >= 0.0) & (wet_cf > 0.5)
    bgc.no3 = torch.clamp(no3_new, min=0.0) * wet_cf
    bgc.no3_comp = torch.where(no3_in_b, no3_comp_new, torch.zeros_like(no3_comp_new)) * wet_cf
    dno3_act = torch.clamp(no3_pre_den - bgc.no3, min=0.0) * wet_cf
    alk_d, alk_dc = _kahan_add(bgc.alk, dno3_act, bgc.alk_comp)
    bgc.alk = alk_d * wet_cf
    bgc.alk_comp = alk_dc * wet_cf

    # Column-integrated marine denitrification [mol N m^-2 s^-1]
    bgc.denit_moln_m2s = ((dno3_act * h_eff).sum(dim=0) * 1.0e-3) / max(float(dt), 1.0)
    h_tot = torch.clamp((h_eff * wet_cf).sum(dim=0), min=1.0)
    bgc.omz_col_frac = ((bgc.o2 < O2_SUBOXIC_MMOL).to(bgc.o2.dtype) * h_eff * wet_cf).sum(dim=0) / h_tot

    # 3. Surface Marine Diazotrophic N2 Fixation (Monteiro et al., 2011; Landolfi et al., 2017):
    #    Warm (>20 C), low-NO3, Fe-modulated surface N2 fixation balancing OMZ denitrification
    t0_f = t_c[0]
    f_t_fix = torch.clamp((t0_f - 18.0) / 10.0, 0.0, 1.0) ** 2
    f_n_inhib = N2FIX_KN_INHIB / (N2FIX_KN_INHIB + torch.clamp(bgc.no3[0], min=0.0))
    f_fe_fix = (
        torch.clamp(bgc.fe_sfc, min=0.0) / (torch.clamp(bgc.fe_sfc, min=0.0) + 0.08)
        if bgc.fe_sfc is not None
        else torch.full_like(t0_f, 0.78)
    )
    f_ice_open = 1.0 - torch.clamp(f_seaice, 0.0, 1.0)
    dno3_fix = (N2FIX_MAX_MMOL_M3_D * (float(dt) / C.SECONDS_PER_DAY)) * f_t_fix * f_n_inhib * f_fe_fix * f_ice_open * wet0
    no3_0_f, no3_0_fc = _kahan_add(bgc.no3[0], dno3_fix, bgc.no3_comp[0])
    bgc.no3[0] = no3_0_f * wet0
    bgc.no3_comp[0] = no3_0_fc * wet0
    # N2 -> NO3- nitrification decreases alkalinity by 1 eq / mol NO3-
    alk_0_f, alk_0_fc = _kahan_add(bgc.alk[0], -dno3_fix, bgc.alk_comp[0])
    bgc.alk[0] = alk_0_f * wet0
    bgc.alk_comp[0] = alk_0_fc * wet0
    bgc.n2fix_moln_m2s = (dno3_fix * h0_safe * 1.0e-3) / max(float(dt), 1.0)


def apply_atmospheric_bgc_deposition(
    bgc: OceanBGCState,
    ogcm,
    dust_dep_kgm2s: torch.Tensor | None,
    lnox_dep_kgn_m2s: torch.Tensor | None,
    alk_weath_mol_m2s: torch.Tensor | None,
    dt: float,
    *,
    bc_dep_kgm2s: torch.Tensor | None = None,
    fire_n_dep_kgn_m2s: torch.Tensor | None = None,
    river_n_kgn_m2s: torch.Tensor | None = None,
    river_c_kgc_m2s: torch.Tensor | None = None,
    river_fe_mol_m2s: torch.Tensor | None = None,
    h0_new: torch.Tensor | None = None,
    balance_caco3_burial: bool = False,
    area_cell: torch.Tensor | None = None,
) -> None:
    """Couple atmospheric (dust + pyrogenic BC Fe, lightning + wildfire N) and riverine (N, C, Alk, Fe)
    inputs into surface ocean FlexPFT BGC via Kahan compensated summation.

    References: Jickells et al. (2005, Science), Moore et al. (2004, GBC), Ito et al. (2019, Sci. Adv.),
    Seitzinger et al. (2002), Regnier et al. (2013), Raiswell & Canfield (2012).
    """
    wet0 = ogcm.wet_c[0].to(bgc.no3.dtype)
    if h0_new is not None:
        h0 = torch.clamp(h0_new, min=1.0)
    else:
        eta = getattr(ogcm, "eta", None)
        h0_raw = (ogcm.h_c[0] + eta) if eta is not None else ogcm.h_c[0]
        h0 = torch.clamp(h0_raw, min=1.0)
    wet_cf = ogcm.wet_c.to(bgc.no3.dtype)
    if bgc.fe is None:
        z_prof_fe = (0.25 + 0.45 * (1.0 - torch.exp(-ogcm.z_c.to(device=h0.device, dtype=h0.dtype).unsqueeze(1) / 500.0)))
        bgc.fe = z_prof_fe.expand_as(bgc.no3).clone() * wet_cf
        if bgc.fe_sfc is not None:
            bgc.fe[0] = torch.clamp(bgc.fe_sfc, min=0.01, max=10.0) * wet0
        bgc.fe_comp = torch.zeros_like(bgc.fe)
    elif bgc.fe_comp is None:
        bgc.fe_comp = torch.zeros_like(bgc.fe)
    # 1. Surface dissolved Fe [nM = umol m^-3]: mineral dust + pyrogenic BC soluble Fe + coastal river Fe -> 3D Fe[0]
    fe_in_nm_s = torch.zeros_like(h0)
    if dust_dep_kgm2s is not None:
        # 1 kg dust -> 0.035 * 0.02 = 7e-4 kg Fe = 1.253e4 umol Fe -> / h0 [m] = nM
        fe_in_nm_s = fe_in_nm_s + (torch.clamp(dust_dep_kgm2s, min=0.0) * 1.253e4) / h0
    if bc_dep_kgm2s is not None:
        # Pyrogenic wildfire aerosol soluble Fe (~4% Fe/BC mass * 15% solubility -> 1.07e5 umol Fe / kg BC; Ito et al., 2019)
        fe_in_nm_s = fe_in_nm_s + (torch.clamp(bc_dep_kgm2s, min=0.0) * 1.07e5) / h0
    if river_fe_mol_m2s is not None:
        # Coastal riverine bioavailable Fe [mol Fe m^-2 s^-1] -> * 1e6 [umol] / h0 [m] = nM s^-1
        fe_in_nm_s = fe_in_nm_s + (torch.clamp(river_fe_mol_m2s, min=0.0) * 1.0e6) / h0
    dfe_dep = fe_in_nm_s * float(dt) * wet0
    fe0_new, fe0_cmp = _kahan_add(bgc.fe[0], dfe_dep, bgc.fe_comp[0])
    fe0_in_b = (fe0_new >= 1.0e-4) & (fe0_new <= 10.0) & (wet0 > 0.5)
    bgc.fe[0] = torch.clamp(fe0_new, min=1.0e-4, max=10.0) * wet0
    bgc.fe_comp[0] = torch.where(fe0_in_b, fe0_cmp, torch.zeros_like(fe0_cmp)) * wet0
    bgc.fe_sfc = bgc.fe[0]

    # 2. Atmospheric (LNOx + wildfire) HNO3 & estuarine-filtered (0.28x) charge-balanced riverine DIN -> NO3[0]
    n_atm_kgn = None
    for n_src in (lnox_dep_kgn_m2s, fire_n_dep_kgn_m2s):
        if n_src is not None:
            v_pos = torch.clamp(n_src, min=0.0)
            n_atm_kgn = v_pos if n_atm_kgn is None else (n_atm_kgn + v_pos)
    if n_atm_kgn is not None:
        dno3_atm = ((n_atm_kgn * float(dt) / 0.014007) * 1.0e3 / h0) * wet0
        bgc.no3[0], bgc.no3_comp[0] = _kahan_add(bgc.no3[0], dno3_atm, bgc.no3_comp[0])
        # Atmospheric HNO3 deposition decreases total alkalinity by 1 eq / mol N (Wolf-Gladrow et al., 2007)
        bgc.alk[0], bgc.alk_comp[0] = _kahan_add(bgc.alk[0], -dno3_atm, bgc.alk_comp[0])
    if river_n_kgn_m2s is not None:
        # 72% estuarine/shelf pre-ocean retention/denitrification (Seitzinger et al., 2006); cation-balanced in runoff
        dno3_riv = ((0.28 * torch.clamp(river_n_kgn_m2s, min=0.0) * float(dt) / 0.014007) * 1.0e3 / h0) * wet0
        bgc.no3[0], bgc.no3_comp[0] = _kahan_add(bgc.no3[0], dno3_riv, bgc.no3_comp[0])

    # 3. Riverine fluvial carbon (post-evasion DIC+DOC -> surface DIC [mmol C m^-3])
    if river_c_kgc_m2s is not None:
        ddic = ((torch.clamp(river_c_kgc_m2s, min=0.0) * float(dt) / 0.012011) * 1.0e3 / h0) * wet0
        bgc.dic[0], bgc.dic_comp[0] = _kahan_add(bgc.dic[0], ddic, bgc.dic_comp[0])

    # 4. Riverine / silicate-weathering alkalinity -> surface Alk [mmol eq m^-3] via Kahan summation.
    #    When balance_caco3_burial=True, riverine weathering Alk (+0.5 eq DIC) enters Layer 0 while
    #    compensating CaCO3 burial (-dbur_alk, -0.5 * dbur_alk) occurs at the seafloor deepest wet layer
    #    with exact zero global integral.
    if alk_weath_mol_m2s is not None:
        alk_w_safe = torch.nan_to_num(alk_weath_mol_m2s, nan=0.0, posinf=0.0, neginf=0.0)
        dalk = ((torch.clamp(alk_w_safe, min=0.0) * float(dt)) * 1.0e3 / h0) * wet0
        if balance_caco3_burial:
            dev = h0.device
            f_pres = (
                torch.clamp((bgc.omega_calc_bot - 0.8) / 0.6, min=0.05, max=1.0)
                if bgc.omega_calc_bot is not None
                else 1.0
            )
            if dev.type == "mps":
                # Keep reduction strictly on MPS GPU (zero CPU transfer/sync); normalize area to O(1) for float32 safety
                if area_cell is not None:
                    a_raw = area_cell.to(device=dev, dtype=dalk.dtype)
                    a_norm = a_raw / torch.clamp(a_raw.mean(), min=1.0)
                else:
                    a_norm = torch.ones_like(h0)
                w_bur = (torch.clamp(bgc.epc100, min=0.0) * f_pres + 1.0e-12) * wet0 * a_norm
                tot_dalk_scaled = (dalk * h0 * a_norm).sum()
                f_bur = w_bur / torch.clamp(w_bur.sum(), min=1.0e-12)
                dbur_col = ((tot_dalk_scaled * f_bur) / torch.clamp(a_norm, min=1.0e-12)) * wet0  # [mmol eq m^-2]
            else:
                a64 = (
                    area_cell.to(device=dev, dtype=torch.float64)
                    if area_cell is not None
                    else torch.ones_like(h0, dtype=torch.float64)
                )
                f_pres_64 = f_pres.to(torch.float64) if isinstance(f_pres, torch.Tensor) else 1.0
                w_bur = (torch.clamp(bgc.epc100.to(torch.float64), min=0.0) * f_pres_64 + 1.0e-12) * wet0.to(torch.float64) * a64
                tot_dalk_mol = (dalk.to(torch.float64) * h0.to(torch.float64) * a64).sum()
                f_bur = w_bur / torch.clamp(w_bur.sum(), min=1.0)
                dbur_col = ((tot_dalk_mol * f_bur) / torch.clamp(a64, min=1.0)).to(dalk.dtype) * wet0
            bgc.alk[0], bgc.alk_comp[0] = _kahan_add(bgc.alk[0], dalk, bgc.alk_comp[0])
            bgc.dic[0], bgc.dic_comp[0] = _kahan_add(bgc.dic[0], 0.5 * dalk, bgc.dic_comp[0])
            is_bot_3d = torch.zeros_like(ogcm.wet_c)
            if ogcm.wet_c.shape[0] > 1:
                is_bot_3d[:-1] = ogcm.wet_c[:-1] & (~ogcm.wet_c[1:])
            is_bot_3d[-1] = ogcm.wet_c[-1]
            is_bot_f = is_bot_3d.to(dalk.dtype)
            h_col_eff = ogcm.h_c.clone()
            h_col_eff[0] = h0
            dbur_3d = torch.where(
                is_bot_3d,
                dbur_col.unsqueeze(0) / torch.clamp(h_col_eff, min=1.0),
                torch.zeros_like(bgc.dic),
            )
            bgc.alk, bgc.alk_comp = _kahan_add(bgc.alk, -dbur_3d, bgc.alk_comp)
            dic_bur_gate = torch.where(
                is_bot_3d,
                torch.sigmoid((bgc.dic - 1800.0) / 100.0),
                torch.zeros_like(bgc.dic),
            )
            bgc.dic, bgc.dic_comp = _kahan_add(bgc.dic, -0.5 * dbur_3d * dic_bur_gate, bgc.dic_comp)
        else:
            bgc.alk[0], bgc.alk_comp[0] = _kahan_add(bgc.alk[0], dalk, bgc.alk_comp[0])


def ensure_marine_microbial_loop_state(
    bgc: OceanBGCState,
    ogcm,
    wet_cf: torch.Tensor | None = None,
) -> None:
    """Lazily allocate map-free Theme G marine microbial loop 3D tracers, compensators, and diagnostics."""
    dev = bgc.dic.device
    dtype = bgc.dic.dtype
    nzo, nc = bgc.dic.shape
    w = (
        wet_cf.to(device=dev, dtype=dtype)
        if wet_cf is not None
        else ogcm.wet_c.to(device=dev, dtype=dtype)
    )
    if getattr(ogcm, "z_c", None) is not None:
        z_2d = ogcm.z_c.to(device=dev, dtype=dtype).reshape(nzo, 1)
    else:
        z_2d = torch.cumsum(ogcm.h_c.to(device=dev, dtype=dtype), dim=0) - 0.5 * ogcm.h_c.to(device=dev, dtype=dtype)

    if bgc.doc_sl is None:
        bgc.doc_sl = ((1.0 + 14.0 * torch.exp(-torch.clamp(z_2d, min=0.0) / 250.0)).expand(nzo, nc).contiguous()) * w
    if bgc.doc_sr is None:
        bgc.doc_sr = ((8.0 + 17.0 * torch.exp(-torch.clamp(z_2d, min=0.0) / 600.0)).expand(nzo, nc).contiguous()) * w
    if bgc.don_sl is None:
        bgc.don_sl = (bgc.doc_sl / MLOOP_CN_SLDOM) * w
    if bgc.dop_sl is None:
        bgc.dop_sl = (bgc.don_sl / MLOOP_NP_SLDOM) * w
    if bgc.don_sr is None:
        bgc.don_sr = (bgc.doc_sr / MLOOP_CN_SRDOM) * w
    if bgc.nh4 is None:
        bgc.nh4 = torch.full((nzo, nc), 0.15, device=dev, dtype=dtype) * w
    if bgc.no2 is None:
        bgc.no2 = torch.full((nzo, nc), 0.08, device=dev, dtype=dtype) * w
    for b_attr in ("b_het_l", "b_het_sl", "b_aoa", "b_nob"):
        if getattr(bgc, b_attr) is None:
            setattr(bgc, b_attr, torch.full((nzo, nc), 0.02, device=dev, dtype=dtype) * w)
    for c_attr in _BGC_MLOOP_C_ATTRS:
        if getattr(bgc, c_attr) is None:
            setattr(bgc, c_attr, torch.zeros((nzo, nc), device=dev, dtype=dtype))
    if bgc.rdoc_diag is None:
        bgc.rdoc_diag = torch.full((nzo, nc), RDOC_DIAG_MMOL_C_M3, device=dev, dtype=dtype) * w
    if bgc.n2o_ocn_moln_m2s is None:
        bgc.n2o_ocn_moln_m2s = torch.zeros((nc,), device=dev, dtype=dtype)


def init_ocean_bgc_state(
    wet_c: torch.Tensor,
    h_c: torch.Tensor,
    z_c: torch.Tensor,
    area_cell: torch.Tensor,
    enable_marine_microbial_loop: bool = False,
) -> OceanBGCState:
    """Initialize map-free 3D FlexPFT BGC state with analytic nutricline and carbonate profiles."""
    dev = h_c.device
    dtype = h_c.dtype
    nzo, nc = h_c.shape
    wet_f = wet_c.to(dtype)
    vol = h_c * area_cell.to(device=dev, dtype=dtype).unsqueeze(0)
    v_sum = torch.clamp(vol.sum(), min=1.0)

    # Smooth map-free vertical profiles normalized to WOA/GLODAP global means (no geographic maps)
    z_2d = z_c.to(device=dev, dtype=dtype).unsqueeze(1)
    nut_shape = 1.0 - torch.exp(-z_2d / 400.0)

    no3_raw = 0.5 + 33.5 * nut_shape
    no3_shift = NO3_GLOBAL_MEAN - (vol * no3_raw).sum() / v_sum
    no3 = torch.where(wet_c, torch.clamp(no3_raw + no3_shift, min=0.2), torch.zeros_like(no3_raw))

    dic_raw = 2070.0 + 272.0 * nut_shape
    dic_shift = DIC_GLOBAL_MEAN - (vol * dic_raw).sum() / v_sum
    dic = torch.where(wet_c, dic_raw + dic_shift, torch.zeros_like(dic_raw))

    alk_raw = 2363.0 + 77.0 * nut_shape
    alk_shift = ALK_GLOBAL_MEAN - (vol * alk_raw).sum() / v_sum
    alk = torch.where(wet_c, alk_raw + alk_shift, torch.zeros_like(alk_raw))

    fe_raw = 0.25 + 0.45 * (1.0 - torch.exp(-z_2d / 500.0))
    fe = torch.where(wet_c, fe_raw, torch.zeros_like(fe_raw))

    # Small uniform euphotic seed biomass so FlexPFT blooms autonomously where light & nutrients allow
    euph = torch.exp(-z_2d / 120.0)
    phy = (0.08 * euph) * wet_f
    zoo = (0.04 * euph) * wet_f
    det_n = (0.02 * euph) * wet_f
    det_c = (R_CN_ZOO * 0.02 * euph) * wet_f

    z3 = torch.zeros((nzo, nc), device=dev, dtype=dtype)
    z2 = torch.zeros(nc, device=dev, dtype=dtype)
    bgc = OceanBGCState(
        no3=no3,
        phy=phy,
        zoo=zoo,
        det_n=det_n,
        det_c=det_c,
        dic=dic,
        alk=alk,
        no3_comp=z3.clone(),
        dic_comp=z3.clone(),
        alk_comp=z3.clone(),
        chl=z3.clone(),
        npp_c=z3.clone(),
        c_to_n_phy=torch.full((nzo, nc), R_CN_ZOO, device=dev, dtype=dtype) * wet_f,
        fgco2=z2.clone(),
        spco2_uatm=torch.full((nc,), 284.3, device=dev, dtype=dtype) * wet_f[0],
        ph_sfc=torch.full((nc,), 8.15, device=dev, dtype=dtype) * wet_f[0],
        intpp=z2.clone(),
        epc100=z2.clone(),
        phy_c=(phy * R_CN_ZOO) * wet_f,
        fe_sfc=fe[0].clone(),
        fe=fe,
        fe_comp=z3.clone(),
        omega_calc_bot=torch.full((nc,), 1.5, device=dev, dtype=dtype) * wet_f[0],
    )
    if enable_marine_microbial_loop:
        class _InitGeom:
            pass
        _g = _InitGeom()
        _g.wet_c = wet_c
        _g.h_c = h_c
        _g.z_c = z_c
        ensure_marine_microbial_loop_state(bgc, _g, wet_cf=wet_f)
    return bgc


def step_marine_microbial_loop_column(
    bgc: OceanBGCState,
    temp_k: torch.Tensor,
    par_3d: torch.Tensor,
    h_eff: torch.Tensor,
    wet_cf: torch.Tensor,
    dt: float,
    *,
    dom_input_c: torch.Tensor | None = None,
    dom_input_n: torch.Tensor | None = None,
    dom_input_p: torch.Tensor | None = None,
    marine_microbe_quasi_steady: bool = False,
    close_n_strict: bool = False,
) -> dict[str, torch.Tensor]:
    """Advance Theme G non-Redfield DOM, prokaryotic guilds, two-step nitrification, and hypoxic N2O.

    Enforces exact conservation of total N, total C, and stoichiometric alkalinity
    ``dAlk = +dNH4 - dNO2 - dNO3`` using positivity-preserving exact exponential/bounded
    transfers and Neumaier/Kahan compensated summation with zero loops over cells or layers.

    References: Hansell (2013), Letscher et al. (2015), Letscher & Moore (2015),
    Zakem et al. (2018, Nat. Commun.), Zakem et al. (2025, Science).
    """
    for req_attr in _BGC_MLOOP_Q_ATTRS + _BGC_MLOOP_C_ATTRS:
        if getattr(bgc, req_attr, None) is None:
            raise ValueError(
                f"OceanBGCState.{req_attr} is None; call ensure_marine_microbial_loop_state() first."
            )

    dev = bgc.dic.device
    dtype = bgc.dic.dtype
    w = wet_cf.to(device=dev, dtype=dtype)
    dt_s = max(float(dt), 1.0)
    dt_day = dt_s / C.SECONDS_PER_DAY
    zero_3d = torch.zeros_like(bgc.dic)

    t_safe = torch.clamp(temp_k.to(device=dev, dtype=dtype), min=270.0, max=315.0)
    par_pos = torch.clamp(par_3d.to(device=dev, dtype=dtype), min=0.0) * w
    h_pos = torch.clamp(h_eff.to(device=dev, dtype=dtype), min=1.0)

    # Arrhenius temperature scaling & temperature-dependent BGE(T)
    f_t = torch.exp(-(FLEXPFT_EA_J_MOL / R_GAS_J_MOL_K) * (1.0 / t_safe - 1.0 / FLEXPFT_T_REF_K))
    arg_bge = torch.clamp(
        (MLOOP_BGE_ER_J_MOL / R_GAS_J_MOL_K) * (1.0 / MLOOP_BGE_T0_K - 1.0 / t_safe),
        min=-20.0,
        max=20.0,
    )
    bge = torch.clamp(MLOOP_BGE_0 / (1.0 + MLOOP_BGE_GAMMA * torch.exp(arg_bge)), min=0.03, max=MLOOP_BGE_0)

    # Working non-negative tracer states
    nh4_cur = torch.clamp(bgc.nh4, min=0.0) * w
    no2_cur = torch.clamp(bgc.no2, min=0.0) * w
    no3_cur = torch.clamp(bgc.no3, min=0.0) * w
    doc_sl_cur = torch.clamp(bgc.doc_sl, min=0.0) * w
    don_sl_cur = torch.clamp(bgc.don_sl, min=0.0) * w
    dop_sl_cur = torch.clamp(bgc.dop_sl, min=0.0) * w
    doc_sr_cur = torch.clamp(bgc.doc_sr, min=0.0) * w
    don_sr_cur = torch.clamp(bgc.don_sr, min=0.0) * w
    b_l_cur = torch.clamp(bgc.b_het_l, min=0.0) * w
    b_sl_cur = torch.clamp(bgc.b_het_sl, min=0.0) * w
    b_aoa_cur = torch.clamp(bgc.b_aoa, min=0.0) * w
    b_nob_cur = torch.clamp(bgc.b_nob, min=0.0) * w

    d_nh4 = zero_3d.clone()
    d_no2 = zero_3d.clone()
    d_no3 = zero_3d.clone()
    d_doc_sl = zero_3d.clone()
    d_don_sl = zero_3d.clone()
    d_dop_sl = zero_3d.clone()
    d_doc_sr = zero_3d.clone()
    d_don_sr = zero_3d.clone()
    d_b_l = zero_3d.clone()
    d_b_sl = zero_3d.clone()
    d_b_aoa = zero_3d.clone()
    d_b_nob = zero_3d.clone()
    d_dic = zero_3d.clone()
    d_alk = zero_3d.clone()
    d_o2_cons = zero_3d.clone()

    # 1. Partition exudation & sloppy feeding into labile (0.62), SLDOM (0.30, C:N=12), SRDOM (0.08, C:N=18)
    dom_c_in = (torch.clamp(dom_input_c.to(device=dev, dtype=dtype), min=0.0) * w) if dom_input_c is not None else zero_3d
    dom_n_in = (torch.clamp(dom_input_n.to(device=dev, dtype=dtype), min=0.0) * w) if dom_input_n is not None else zero_3d
    c_sl_in = MLOOP_F_DOM_SL * dom_c_in
    c_sr_in = MLOOP_F_DOM_SR * dom_c_in
    c_lab_in = dom_c_in - c_sl_in - c_sr_in
    n_sl_in = torch.minimum(c_sl_in / MLOOP_CN_SLDOM, MLOOP_F_DOM_SL * dom_n_in)
    n_sr_in = torch.minimum(c_sr_in / MLOOP_CN_SRDOM, MLOOP_F_DOM_SR * dom_n_in)
    n_lab_in = dom_n_in - n_sl_in - n_sr_in
    if dom_input_p is not None:
        dom_p_in = torch.clamp(dom_input_p.to(device=dev, dtype=dtype), min=0.0) * w
        p_sl_in = torch.minimum(n_sl_in / MLOOP_NP_SLDOM, MLOOP_F_DOM_SL * dom_p_in)
    else:
        p_sl_in = n_sl_in / MLOOP_NP_SLDOM

    doc_sl_cur = doc_sl_cur + c_sl_in
    don_sl_cur = don_sl_cur + n_sl_in
    dop_sl_cur = dop_sl_cur + p_sl_in
    doc_sr_cur = doc_sr_cur + c_sr_in
    don_sr_cur = don_sr_cur + n_sr_in
    d_doc_sl = d_doc_sl + c_sl_in
    d_don_sl = d_don_sl + n_sl_in
    d_dop_sl = d_dop_sl + p_sl_in
    d_doc_sr = d_doc_sr + c_sr_in
    d_don_sr = d_don_sr + n_sr_in

    # 2. Euphotic UV/PAR photobleaching: SRDOM -> SLDOM (conserves C and N identically)
    f_photo = -torch.expm1(
        -torch.clamp(MLOOP_K_PHOTO_SR_D * (par_pos / (par_pos + MLOOP_PAR_PHOTO_REF)) * dt_day, min=0.0, max=10.0)
    )
    dc_photo = (f_photo * doc_sr_cur) * w
    dn_photo = (f_photo * don_sr_cur) * w
    doc_sr_cur = doc_sr_cur - dc_photo
    don_sr_cur = don_sr_cur - dn_photo
    doc_sl_cur = doc_sl_cur + dc_photo
    don_sl_cur = don_sl_cur + dn_photo
    d_doc_sr = d_doc_sr - dc_photo
    d_don_sr = d_don_sr - dn_photo
    d_doc_sl = d_doc_sl + dc_photo
    d_don_sl = d_don_sl + dn_photo

    # 3. Preferential N/P cleavage on SLDOM (tau_DOP < tau_DON < tau_DOC; Letscher & Moore 2015)
    f_clv_p = -torch.expm1(-torch.clamp(MLOOP_K_CLEAVE_DOP_D * f_t * dt_day, min=0.0, max=10.0))
    f_clv_n = -torch.expm1(-torch.clamp(MLOOP_K_CLEAVE_DON_D * f_t * dt_day, min=0.0, max=10.0))
    f_clv_c = -torch.expm1(-torch.clamp(MLOOP_K_CLEAVE_DOC_D * f_t * dt_day, min=0.0, max=10.0))
    ddop_clv = (f_clv_p * dop_sl_cur) * w
    ddon_clv = (f_clv_n * don_sl_cur) * w
    ddoc_clv = (f_clv_c * doc_sl_cur) * w
    dop_sl_cur = dop_sl_cur - ddop_clv
    don_sl_cur = don_sl_cur - ddon_clv
    doc_sl_cur = doc_sl_cur - ddoc_clv
    nh4_cur = nh4_cur + ddon_clv
    d_dop_sl = d_dop_sl - ddop_clv
    d_don_sl = d_don_sl - ddon_clv
    d_doc_sl = d_doc_sl - ddoc_clv
    d_nh4 = d_nh4 + ddon_clv
    d_alk = d_alk + ddon_clv
    d_dic = d_dic + ddoc_clv
    d_o2_cons = d_o2_cons + R_O2_TO_C * ddoc_clv

    # 4. Shared microzooplankton grazing & heterotrophic prokaryotes (B_het,L and slow copiotrophs B_het,SL)
    zoo_pos = (torch.clamp(bgc.zoo.to(device=dev, dtype=dtype), min=0.0) * w) if bgc.zoo is not None else zero_3d
    g_mz = MLOOP_GRAZE_MZ_BASE_D + MLOOP_GRAZE_MZ_ZOO * zoo_pos
    loss_l = MLOOP_MORT_BACT_D + g_mz
    loss_sl = MLOOP_MORT_BACT_D + MLOOP_GRAZE_SL_MULT * g_mz

    # 4a. B_het,L processes fast labile DOM (any unassimilated excess remineralizes cleanly to DIC/NH4)
    c_cap_l = (MLOOP_VMAX_HET_L_D * f_t * (b_l_cur * MLOOP_CN_BACT) * dt_day) * w
    f_up_l = torch.where(
        c_lab_in > 1.0e-30,
        torch.clamp(c_cap_l / torch.clamp(c_lab_in, min=1.0e-30), min=0.0, max=1.0),
        zero_3d,
    )
    dc_up_l = f_up_l * c_lab_in
    dn_up_l = f_up_l * n_lab_in
    dc_rem_l = c_lab_in - dc_up_l
    dn_rem_l = n_lab_in - dn_up_l

    dn_need_l = (bge * dc_up_l) / MLOOP_CN_BACT
    dn_def_l = torch.clamp(dn_need_l - dn_up_l, min=0.0)
    dn_def_l_act = torch.minimum(dn_def_l, 0.5 * nh4_cur)
    dn_bio_l = torch.minimum(dn_need_l, dn_up_l + dn_def_l_act) * w
    dc_bio_l = dn_bio_l * MLOOP_CN_BACT
    dc_resp_l = dc_up_l - dc_bio_l
    dn_exch_l = dn_up_l - dn_bio_l

    b_l_cur = b_l_cur + dn_bio_l
    nh4_cur = nh4_cur + dn_rem_l + dn_exch_l
    d_b_l = d_b_l + dn_bio_l
    d_nh4 = d_nh4 + dn_rem_l + dn_exch_l
    d_alk = d_alk + dn_rem_l + dn_exch_l
    d_dic = d_dic + dc_rem_l + dc_resp_l
    d_o2_cons = d_o2_cons + R_O2_TO_C * (dc_rem_l + dc_resp_l)

    # 4b. Slow copiotrophs B_het,SL consume SLDOM and SRDOM (exact exponential pool loss)
    b_c_sl = b_sl_cur * MLOOP_CN_BACT
    k_up_sl_doc = (MLOOP_VMAX_HET_SL_D * f_t * b_c_sl) / (doc_sl_cur + MLOOP_K_DOC_SL)
    dc_up_sl = doc_sl_cur * (-torch.expm1(-torch.clamp(k_up_sl_doc * dt_day, min=0.0, max=10.0))) * w
    frac_sl = torch.where(doc_sl_cur > 1.0e-18, dc_up_sl / torch.clamp(doc_sl_cur, min=1.0e-18), zero_3d)
    dn_up_sl = frac_sl * don_sl_cur
    dp_up_sl = frac_sl * dop_sl_cur

    k_up_sr_doc = (MLOOP_VMAX_HET_SL_D * MLOOP_SR_PREF_SL * f_t * b_c_sl) / (doc_sr_cur + MLOOP_K_DOC_SR)
    dc_up_sr = doc_sr_cur * (-torch.expm1(-torch.clamp(k_up_sr_doc * dt_day, min=0.0, max=10.0))) * w
    frac_sr = torch.where(doc_sr_cur > 1.0e-18, dc_up_sr / torch.clamp(doc_sr_cur, min=1.0e-18), zero_3d)
    dn_up_sr = frac_sr * don_sr_cur

    doc_sl_cur = doc_sl_cur - dc_up_sl
    don_sl_cur = don_sl_cur - dn_up_sl
    dop_sl_cur = dop_sl_cur - dp_up_sl
    doc_sr_cur = doc_sr_cur - dc_up_sr
    don_sr_cur = don_sr_cur - dn_up_sr
    d_doc_sl = d_doc_sl - dc_up_sl
    d_don_sl = d_don_sl - dn_up_sl
    d_dop_sl = d_dop_sl - dp_up_sl
    d_doc_sr = d_doc_sr - dc_up_sr
    d_don_sr = d_don_sr - dn_up_sr

    dc_up_het_sl = dc_up_sl + dc_up_sr
    dn_up_het_sl = dn_up_sl + dn_up_sr
    dn_need_sl = (bge * dc_up_het_sl) / MLOOP_CN_BACT
    dn_def_sl = torch.clamp(dn_need_sl - dn_up_het_sl, min=0.0)
    dn_def_sl_act = torch.minimum(dn_def_sl, 0.5 * nh4_cur)
    dn_bio_sl = torch.minimum(dn_need_sl, dn_up_het_sl + dn_def_sl_act) * w
    dc_bio_sl = dn_bio_sl * MLOOP_CN_BACT
    dc_resp_sl = dc_up_het_sl - dc_bio_sl
    dn_exch_sl = dn_up_het_sl - dn_bio_sl

    b_sl_cur = b_sl_cur + dn_bio_sl
    nh4_cur = nh4_cur + dn_exch_sl
    d_b_sl = d_b_sl + dn_bio_sl
    d_nh4 = d_nh4 + dn_exch_sl
    d_alk = d_alk + dn_exch_sl
    d_dic = d_dic + dc_resp_sl
    d_o2_cons = d_o2_cons + R_O2_TO_C * dc_resp_sl

    # 5. Two-step nitrification (AOA: NH4+ -> NO2-, NOB: NO2- -> NO3-) & hypoxic AOA N2O yield
    f_i_aoa = 1.0 / (1.0 + par_pos / MLOOP_I_AOA)
    f_i_nob = 1.0 / (1.0 + par_pos / MLOOP_I_NOB)
    if bgc.o2 is not None:
        o2_pos = torch.clamp(bgc.o2.to(device=dev, dtype=dtype), min=0.0) * w
        f_o2_nit = o2_pos / (o2_pos + MLOOP_K_O2_NIT)
        y_n2o = torch.clamp(MLOOP_N2O_ALPHA0 + MLOOP_N2O_ALPHA1 / (o2_pos + MLOOP_N2O_K_O2), min=0.0, max=0.15)
    else:
        f_o2_nit = torch.ones_like(nh4_cur) * w
        y_n2o = torch.full_like(nh4_cur, MLOOP_N2O_ALPHA0 + MLOOP_N2O_ALPHA1 / (O2_GLOBAL_MEAN + MLOOP_N2O_K_O2)) * w
    if bgc.fe is not None:
        fe_pos = torch.clamp(bgc.fe.to(device=dev, dtype=dtype), min=0.0) * w
        f_fe_nob = fe_pos / (fe_pos + MLOOP_K_FE_NOB)
    else:
        f_fe_nob = torch.ones_like(no2_cur) * w

    # 5a. AOA: NH4+ -> NO2- (+ N2O branch + chemoautotrophic biomass)
    r_aoa_pot = MLOOP_VMAX_AOA_D * f_t * f_o2_nit * f_i_aoa * (nh4_cur / (nh4_cur + MLOOP_K_NH4_AOA))
    k_aoa = (MLOOP_VMAX_AOA_D * f_t * f_o2_nit * f_i_aoa * b_aoa_cur) / (nh4_cur + MLOOP_K_NH4_AOA)
    dn_aoa = nh4_cur * (-torch.expm1(-torch.clamp(k_aoa * dt_day, min=0.0, max=10.0))) * w
    dn_aoa_bio = MLOOP_Y_AOA * dn_aoa
    dn_aoa_to_no2_tot = dn_aoa - dn_aoa_bio
    dn_n2o = zero_3d if close_n_strict else (y_n2o * dn_aoa_to_no2_tot)
    dn_aoa_to_no2 = dn_aoa_to_no2_tot - dn_n2o

    nh4_cur = nh4_cur - dn_aoa
    no2_cur = no2_cur + dn_aoa_to_no2
    b_aoa_cur = b_aoa_cur + dn_aoa_bio
    d_nh4 = d_nh4 - dn_aoa
    d_no2 = d_no2 + dn_aoa_to_no2
    d_b_aoa = d_b_aoa + dn_aoa_bio
    d_dic = d_dic - MLOOP_CN_BACT * dn_aoa_bio
    d_o2_cons = d_o2_cons + 1.5 * dn_aoa_to_no2 + 1.0 * dn_n2o
    # Exact Alk: dAlk = dNH4 - dNO2 = -dn_aoa - dn_aoa_to_no2 (-2 eq/mol NH4->NO2, -1 eq/mol NH4->N2O/bio)
    d_alk = d_alk - dn_aoa - dn_aoa_to_no2

    # 5b. NOB: NO2- -> NO3- (+ chemoautotrophic biomass)
    r_nob_pot = MLOOP_VMAX_NOB_D * f_t * f_o2_nit * f_i_nob * f_fe_nob * (no2_cur / (no2_cur + MLOOP_K_NO2_NOB))
    k_nob = (MLOOP_VMAX_NOB_D * f_t * f_o2_nit * f_i_nob * f_fe_nob * b_nob_cur) / (no2_cur + MLOOP_K_NO2_NOB)
    dn_nob = no2_cur * (-torch.expm1(-torch.clamp(k_nob * dt_day, min=0.0, max=10.0))) * w
    dn_nob_bio = MLOOP_Y_NOB * dn_nob
    dn_nob_to_no3 = dn_nob - dn_nob_bio

    no2_cur = no2_cur - dn_nob
    no3_cur = no3_cur + dn_nob_to_no3
    b_nob_cur = b_nob_cur + dn_nob_bio
    d_no2 = d_no2 - dn_nob
    d_no3 = d_no3 + dn_nob_to_no3
    d_b_nob = d_b_nob + dn_nob_bio
    d_dic = d_dic - MLOOP_CN_BACT * dn_nob_bio
    d_o2_cons = d_o2_cons + 0.5 * dn_nob_to_no3
    # Exact Alk: dAlk = -dNO2 - dNO3 = dn_nob - dn_nob_to_no3 = +dn_nob_bio (0 eq/mol NO2->NO3)
    d_alk = d_alk + dn_nob_bio

    # 6. Exact exponential mortality & microzooplankton grazing turnover (returns N -> NH4, C -> DIC)
    dm_l = b_l_cur * (-torch.expm1(-torch.clamp(loss_l * dt_day, min=0.0, max=10.0))) * w
    dm_sl = b_sl_cur * (-torch.expm1(-torch.clamp(loss_sl * dt_day, min=0.0, max=10.0))) * w
    dm_aoa = b_aoa_cur * (-math.expm1(-min(max(MLOOP_MORT_AOA_D * dt_day, 0.0), 10.0))) * w
    dm_nob = b_nob_cur * (-math.expm1(-min(max(MLOOP_MORT_NOB_D * dt_day, 0.0), 10.0))) * w
    dm_tot = dm_l + dm_sl + dm_aoa + dm_nob

    b_l_cur = b_l_cur - dm_l
    b_sl_cur = b_sl_cur - dm_sl
    b_aoa_cur = b_aoa_cur - dm_aoa
    b_nob_cur = b_nob_cur - dm_nob
    nh4_cur = nh4_cur + dm_tot
    d_b_l = d_b_l - dm_l
    d_b_sl = d_b_sl - dm_sl
    d_b_aoa = d_b_aoa - dm_aoa
    d_b_nob = d_b_nob - dm_nob
    d_nh4 = d_nh4 + dm_tot
    d_dic = d_dic + MLOOP_CN_BACT * dm_tot
    d_o2_cons = d_o2_cons + R_O2_TO_C * MLOOP_CN_BACT * dm_tot
    d_alk = d_alk + dm_tot

    # 7. Optional analytical Monod quasi-steady biomass relaxation (strictly N/C/Alk conservative)
    if marine_microbe_quasi_steady:
        f_qs = -math.expm1(-min(dt_day / 0.5, 10.0))
        mu_l_eff = bge * MLOOP_VMAX_HET_L_D * f_t
        mu_sl_eff = bge * MLOOP_VMAX_HET_SL_D * f_t * (
            doc_sl_cur / (doc_sl_cur + MLOOP_K_DOC_SL)
            + MLOOP_SR_PREF_SL * doc_sr_cur / (doc_sr_cur + MLOOP_K_DOC_SR)
        )
        mu_aoa_eff = MLOOP_Y_AOA * r_aoa_pot
        mu_nob_eff = MLOOP_Y_NOB * r_nob_pot

        def _qs_delta(b_val: torch.Tensor, mu_v: torch.Tensor, loss_v: torch.Tensor | float) -> torch.Tensor:
            denom_l = loss_v if isinstance(loss_v, torch.Tensor) else torch.full_like(mu_v, float(loss_v))
            ratio = torch.clamp(mu_v / torch.clamp(denom_l, min=1.0e-6), min=0.1, max=4.0)
            b_tgt = torch.clamp(b_val * ratio, min=1.0e-5, max=2.0)
            return ((b_tgt - b_val) * f_qs) * w

        db_l_qs = _qs_delta(b_l_cur, mu_l_eff, loss_l)
        db_sl_qs = _qs_delta(b_sl_cur, mu_sl_eff, loss_sl)
        db_aoa_qs = _qs_delta(b_aoa_cur, mu_aoa_eff, MLOOP_MORT_AOA_D)
        db_nob_qs = _qs_delta(b_nob_cur, mu_nob_eff, MLOOP_MORT_NOB_D)

        # Bound total positive biomass draw strictly by 50% of remaining NH4
        pos_sum = (
            torch.clamp(db_l_qs, min=0.0)
            + torch.clamp(db_sl_qs, min=0.0)
            + torch.clamp(db_aoa_qs, min=0.0)
            + torch.clamp(db_nob_qs, min=0.0)
        )
        qs_sc = torch.where(
            pos_sum > 0.5 * nh4_cur,
            (0.5 * nh4_cur) / torch.clamp(pos_sum, min=1.0e-18),
            torch.ones_like(pos_sum),
        )
        db_l_qs = torch.where(db_l_qs > 0.0, db_l_qs * qs_sc, db_l_qs)
        db_sl_qs = torch.where(db_sl_qs > 0.0, db_sl_qs * qs_sc, db_sl_qs)
        db_aoa_qs = torch.where(db_aoa_qs > 0.0, db_aoa_qs * qs_sc, db_aoa_qs)
        db_nob_qs = torch.where(db_nob_qs > 0.0, db_nob_qs * qs_sc, db_nob_qs)
        db_qs_tot = db_l_qs + db_sl_qs + db_aoa_qs + db_nob_qs

        d_b_l = d_b_l + db_l_qs
        d_b_sl = d_b_sl + db_sl_qs
        d_b_aoa = d_b_aoa + db_aoa_qs
        d_b_nob = d_b_nob + db_nob_qs
        d_nh4 = d_nh4 - db_qs_tot
        d_dic = d_dic - MLOOP_CN_BACT * db_qs_tot
        d_alk = d_alk - db_qs_tot

    # 8. Kahan-compensated state updates (zero clamping bias on wet cells)
    bgc.nh4, bgc.nh4_comp = _kahan_add(bgc.nh4, d_nh4 * w, bgc.nh4_comp)
    bgc.no2, bgc.no2_comp = _kahan_add(bgc.no2, d_no2 * w, bgc.no2_comp)
    bgc.no3, bgc.no3_comp = _kahan_add(bgc.no3, d_no3 * w, bgc.no3_comp)
    bgc.doc_sl, bgc.doc_sl_comp = _kahan_add(bgc.doc_sl, d_doc_sl * w, bgc.doc_sl_comp)
    bgc.don_sl, bgc.don_sl_comp = _kahan_add(bgc.don_sl, d_don_sl * w, bgc.don_sl_comp)
    bgc.dop_sl, bgc.dop_sl_comp = _kahan_add(bgc.dop_sl, d_dop_sl * w, bgc.dop_sl_comp)
    bgc.doc_sr, bgc.doc_sr_comp = _kahan_add(bgc.doc_sr, d_doc_sr * w, bgc.doc_sr_comp)
    bgc.don_sr, bgc.don_sr_comp = _kahan_add(bgc.don_sr, d_don_sr * w, bgc.don_sr_comp)
    bgc.b_het_l, bgc.b_het_l_comp = _kahan_add(bgc.b_het_l, d_b_l * w, bgc.b_het_l_comp)
    bgc.b_het_sl, bgc.b_het_sl_comp = _kahan_add(bgc.b_het_sl, d_b_sl * w, bgc.b_het_sl_comp)
    bgc.b_aoa, bgc.b_aoa_comp = _kahan_add(bgc.b_aoa, d_b_aoa * w, bgc.b_aoa_comp)
    bgc.b_nob, bgc.b_nob_comp = _kahan_add(bgc.b_nob, d_b_nob * w, bgc.b_nob_comp)
    bgc.dic, bgc.dic_comp = _kahan_add(bgc.dic, d_dic * w, bgc.dic_comp)
    bgc.alk, bgc.alk_comp = _kahan_add(bgc.alk, d_alk * w, bgc.alk_comp)

    if bgc.o2 is not None:
        o2_c_in = bgc.o2_comp if bgc.o2_comp is not None else zero_3d
        o2_avail = torch.clamp(bgc.o2.to(device=dev, dtype=dtype), min=0.0) * w
        do2_act = torch.minimum(torch.clamp(d_o2_cons, min=0.0), o2_avail) * w
        o2_new, o2_c_new = _kahan_add(bgc.o2, -do2_act, o2_c_in)
        o2_ok = (o2_new >= 0.0) & (w > 0.5)
        bgc.o2 = torch.clamp(o2_new, min=0.0) * w
        bgc.o2_comp = torch.where(o2_ok, o2_c_new, zero_3d) * w

    bgc.n2o_ocn_moln_m2s = ((dn_n2o * h_pos * w).sum(dim=0) * 1.0e-3) / dt_s
    bgc.rdoc_diag = torch.full_like(bgc.dic, RDOC_DIAG_MMOL_C_M3) * w
    return {
        "n2o_n_mmol_m3": dn_n2o,
        "dn_aoa": dn_aoa,
        "dn_nob": dn_nob,
        "dc_resp_het": dc_rem_l + dc_resp_l + dc_resp_sl + ddoc_clv + MLOOP_CN_BACT * dm_tot,
        "d_alk": d_alk,
        "d_o2_cons": d_o2_cons,
    }


def _lambert_w0_exp(y: torch.Tensor) -> torch.Tensor:
    """Overflow-free float32 principal Lambert branch `w = W0(exp(y))` solving `w + ln(w) = y`.

    Uses Iacono & Boyd (2017) initial guess followed by 3 Newton/Halley updates on
    `g(w) = w + ln(w) - y = 0`. Never evaluates `exp(y)` for `y > 1`, preventing float32
    overflow at arbitrarily high irradiance while achieving ~1e-7 relative precision.
    """
    y_hi = torch.clamp(y, min=1.0001)
    ly = torch.log(y_hi)
    w_hi = y_hi - ly + ly / y_hi
    ey_lo = torch.exp(torch.clamp(y, min=-30.0, max=1.0))
    w_lo = ey_lo / (1.0 + ey_lo)
    w = torch.where(y > 1.0, w_hi, w_lo)
    w = torch.clamp(w, min=1.0e-12)
    for _ in range(3):
        w = torch.clamp(w * (1.0 + y - torch.log(w)) / (1.0 + w), min=1.0e-12)
    return w


def compute_flexpft_rates(
    no3: torch.Tensor,
    par_wm2: torch.Tensor,
    temp_k: torch.Tensor,
    wet_cf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FlexPFT optimal growth rate `mu_fl` [d^-1], quota `Q`, `theta_hat`, `f_v`, `f_temp`.

    Implements the instantaneous acclimation (IA) optimality theory of Pahlow, Dietze, &
    Oschlies (2013, MEPS, 473), Smith et al. (2016, J. Plankton Res., 38), and Sasai,
    Smith et al. (2022, Biogeosciences, 19, Eqs. 2-7 & Table 1).
    """
    t_safe = torch.clamp(temp_k, min=270.0, max=315.0)
    # Arrhenius temperature scaling F(T) (Sasai et al., 2022, Eq. 3, Q10 ~ 2.0)
    f_temp = torch.exp(-(FLEXPFT_EA_J_MOL / R_GAS_J_MOL_K) * (1.0 / t_safe - 1.0 / FLEXPFT_T_REF_K))
    v0 = FLEXPFT_MU_MAX_D * f_temp  # [d^-1]
    v0_chl = FLEXPFT_MU_MAX_D * torch.sqrt(torch.clamp(f_temp, min=0.04))

    # Optimal chloroplast Chl:C ratio theta_hat(I, T) (Pahlow et al., 2013; Smith et al., 2016)
    # Threshold irradiance I_0 = zeta_Chl * R_M^Chl / alpha_I below which Chl cost exceeds gain.
    i_pos = torch.clamp(par_wm2, min=0.0)
    i_thresh = (FLEXPFT_ZETA_CHL * FLEXPFT_RM_CHL_D) / FLEXPFT_ALPHA_I
    above_i0 = i_pos > i_thresh
    _dyn_ok = not (
        (par_wm2.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or (hasattr(torch, "compiler") and torch.compiler.is_compiling())
    )
    if _dyn_ok:
        lit_mask = above_i0 & (wet_cf > 0.5)
        theta_hat = torch.zeros_like(i_pos)
        if bool(lit_mask.any()):
            i_lit = torch.clamp(i_pos[lit_mask], min=i_thresh + 1.0e-6)
            v0_lit = v0[lit_mask]
            v0c_lit = v0_chl[lit_mask]
            ft_lit = f_temp[lit_mask]
            x_light = (FLEXPFT_ALPHA_I * i_lit) / (FLEXPFT_ZETA_CHL * v0c_lit)
            r_maint = (FLEXPFT_RM_CHL_D * ft_lit) / v0_lit
            y_arg = torch.log(1.0 + r_maint) + 1.0 + x_light
            w_val = _lambert_w0_exp(y_arg)
            theta_raw = (1.0 / FLEXPFT_ZETA_CHL) + (v0c_lit / (FLEXPFT_ALPHA_I * i_lit)) * (1.0 - w_val)
            theta_hat[lit_mask] = torch.clamp(theta_raw, min=0.0, max=FLEXPFT_THETA_MAX) * wet_cf[lit_mask]
    else:
        i_safe = torch.clamp(i_pos, min=i_thresh + 1.0e-6)
        x_light = (FLEXPFT_ALPHA_I * i_safe) / (FLEXPFT_ZETA_CHL * v0_chl)
        r_maint = (FLEXPFT_RM_CHL_D * f_temp) / v0  # = R_M^Chl / mu_max (temperature-coherent)
        y_arg = torch.log(1.0 + r_maint) + 1.0 + x_light
        w_val = _lambert_w0_exp(y_arg)
        theta_raw = (1.0 / FLEXPFT_ZETA_CHL) + (v0_chl / (FLEXPFT_ALPHA_I * i_safe)) * (1.0 - w_val)
        theta_hat = torch.where(
            above_i0,
            torch.clamp(theta_raw, min=0.0, max=FLEXPFT_THETA_MAX),
            torch.zeros_like(i_pos),
        ) * wet_cf

    # Light limitation S(I, T) = 1 - exp(-alpha * theta_hat * I / (mu_max * F(T))) (Eq. 2)
    # Using -expm1 for float32 accuracy as I -> 0.
    arg_s = torch.clamp((FLEXPFT_ALPHA_I * theta_hat * i_pos) / v0, min=0.0, max=40.0)
    s_light = -torch.expm1(-arg_s)
    v_light = v0 * s_light  # Light-limited carbon fixation rate [d^-1]

    # Potential nutrient uptake rate V_hat^N(N, T) (Pahlow, 2005; Sasai et al., 2022, Eq. 6)
    n_pos = torch.clamp(no3, min=0.0)
    v0_n = FLEXPFT_V0_HAT_D * f_temp
    a0_n = FLEXPFT_A0_HAT * f_temp
    ratio_va = v0_n / torch.clamp(a0_n, min=1.0e-6)  # = V0 / A0 [mmol N m^-3]
    v_hat_n = (v0_n * n_pos) / (n_pos + ratio_va + 2.0 * torch.sqrt(ratio_va * n_pos + 1.0e-12) + 1.0e-12)

    # Optimal cellular N:C quota Q(N, I, T) (Sasai et al., 2022, Eq. 5) & allocation f_V (Eq. 7)
    # Exact balanced-growth optimality: Q* = Q_s * (1 + sqrt(1 + 1 / (Q_s * (V_L / V_hat^N + zeta^N))))
    v_n_safe = torch.clamp(v_hat_n, min=1.0e-9)
    a_ratio = v_light / v_n_safe
    b_cost = a_ratio + FLEXPFT_ZETA_N
    gamma_q = torch.clamp(FLEXPFT_Q_S * b_cost, min=1.0e-5)
    q_quota = FLEXPFT_Q_S * (1.0 + torch.sqrt(1.0 + 1.0 / gamma_q))
    q_quota = torch.clamp(q_quota, min=FLEXPFT_Q_S * 1.05, max=0.25)

    # Optimal allocation f_V ensuring exact balanced growth mu = f_V * V_hat^N / Q
    v_l_safe = torch.clamp(v_light, min=1.0e-9)
    f_v = (1.0 - FLEXPFT_Q_S / q_quota) / (1.0 + (v_hat_n / v_l_safe) * (FLEXPFT_ZETA_N + 1.0 / q_quota))
    f_v = torch.where((v_light > 1.0e-9) & (n_pos > 1.0e-9), torch.clamp(f_v, 0.0, 0.99), torch.zeros_like(f_v))

    mu_fl = ((f_v * v_hat_n) / q_quota) * wet_cf
    return mu_fl, q_quota, theta_hat, f_v, f_temp


def solve_surface_carbonate_mocsy(
    dic_mmol_m3: torch.Tensor,
    alk_mmol_m3: torch.Tensor,
    temp_k: torch.Tensor,
    sal_psu: torch.Tensor,
    wet0_f: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve surface seawater carbonate equilibrium (`pCO2 [uatm]`, `pH_T`, `[CO2*] [mol m^-3]`).

    Implements OMIP / mocsy 2.0 equilibrium constants on the total pH scale (Orr & Epitalon,
    2015, GMD, 8, 485-499; Orr et al., 2017, GMD, 10, 2169-2199):
    - `K0`: Weiss (1974) / Weiss & Price (1980) CO2 solubility
    - `K1, K2`: Lueker et al. (2000) carbonic acid dissociation constants
    - `K_B`: Dickson (1990) boric acid dissociation constant + Uppström (1974) total boron
    - `K_W`: Millero (1995) water self-ionization constant

    Uses a scaled variable `x = [H+] * 1e8` (order unity) inside 6 bracketed Newton-Raphson
    iterations so float32 never suffers underflow on `[H+]^2 ~ 10^-16`.
    """
    t_k = torch.clamp(temp_k, min=271.15, max=315.0)
    s = torch.clamp(sal_psu, min=5.0, max=45.0)
    inv_t = 1.0 / t_k
    ln_t = torch.log(t_k)
    sqrt_s = torch.sqrt(s)

    # Convert [mmol m^-3] -> [mol kg^-1] (dividing by 1000 * rho_sw)
    inv_rho_1000 = 1.0 / (1000.0 * C.RHO_SEAWATER)
    ct = torch.clamp(dic_mmol_m3 * inv_rho_1000, min=1.0e-5, max=5.0e-3)
    at = torch.clamp(alk_mmol_m3 * inv_rho_1000, min=1.0e-5, max=5.0e-3)

    # Total boron B_T [mol kg^-1] (Uppström, 1974)
    bt = 4.157e-4 * (s / 35.0)

    # Lueker et al. (2000) pK1, pK2 (total pH scale)
    pk1 = 3633.86 * inv_t - 61.2172 + 9.67770 * ln_t - 0.011555 * s + 1.152e-4 * s * s
    pk2 = 471.78 * inv_t + 25.9290 - 3.16967 * ln_t - 0.01781 * s + 1.122e-4 * s * s

    # Dickson (1990) ln(K_B) (total pH scale)
    ln_kb = (
        (-8966.90 - 2890.53 * sqrt_s - 77.942 * s + 1.728 * s * sqrt_s - 0.0996 * s * s) * inv_t
        + (148.0248 + 137.1942 * sqrt_s + 1.62142 * s)
        + (-24.4344 - 25.085 * sqrt_s - 0.2474 * s) * ln_t
        + 0.053105 * sqrt_s * t_k
    )

    # Millero (1995) ln(K_W)
    ln_kw = (
        148.9652 - 13847.26 * inv_t - 23.6521 * ln_t
        + (-5.977 + 118.67 * inv_t + 1.0495 * ln_t) * sqrt_s
        - 0.01615 * s
    )

    # Scale all constants by 1e8 (K1s = K1 * 1e8, K2s = K2 * 1e8, KBs = KB * 1e8, KWs = KW * 1e16)
    # so x = [H+] * 1e8 is O(1) and all quadratic products stay well inside float32 normal range!
    ln10 = math.log(10.0)
    k1s = torch.exp((8.0 - pk1) * ln10)
    k2s = torch.exp((8.0 - pk2) * ln10)
    kbs = torch.exp(ln_kb + 8.0 * ln10)
    kws = torch.exp(ln_kw + 16.0 * ln10)

    # Bracketed Newton-Raphson for f(x) = TA_calc(x) - AT = 0, x in [1e-3, 1e4] (pH 4..11)
    # Initial guess pH = 8.1 -> x = 0.7943
    x = torch.full_like(ct, 0.794328)
    k12s = k1s * k2s
    for _ in range(12):
        denom_c = x * x + k1s * x + k12s
        inv_dc = 1.0 / torch.clamp(denom_c, min=1.0e-12)
        carb_alk = ct * (k1s * x + 2.0 * k12s) * inv_dc
        bor_alk = bt * kbs / (x + kbs)
        wat_alk = (kws / x - x) * 1.0e-8
        f_val = carb_alk + bor_alk + wat_alk - at

        # Exact analytic derivative df/dx < 0 (monotone decreasing in x = [H+]*1e8)
        dcarb_dx = ct * (k1s * denom_c - (k1s * x + 2.0 * k12s) * (2.0 * x + k1s)) * (inv_dc * inv_dc)
        dbor_dx = -bt * kbs / ((x + kbs) ** 2)
        dwat_dx = (-kws / (x * x) - 1.0) * 1.0e-8
        df_dx = torch.clamp(dcarb_dx + dbor_dx + dwat_dx, max=-1.0e-12)

        step = torch.clamp(f_val / df_dx, min=-0.75 * x, max=0.75 * x)
        x = torch.clamp(x - step, min=1.0e-3, max=1.0e4)

    # Dissolved [CO2*] [mol kg^-1] -> [mol m^-3]
    denom_c = x * x + k1s * x + k12s
    co2_star_mol_kg = ct * (x * x) / torch.clamp(denom_c, min=1.0e-12)
    co2_star_mol_m3 = co2_star_mol_kg * C.RHO_SEAWATER

    # Weiss (1974) CO2 solubility K0 [mol kg^-1 atm^-1] (Orr & Epitalon, 2015)
    t100 = t_k * 0.01
    ln_k0 = (
        -60.2409 + 93.4517 / t100 + 23.3585 * torch.log(t100)
        + s * (0.023517 - 0.023656 * t100 + 0.0047036 * t100 * t100)
    )
    k0_mol_kg_atm = torch.exp(ln_k0)

    pco2_uatm = torch.clamp((co2_star_mol_kg / torch.clamp(k0_mol_kg_atm, min=1.0e-6)) * 1.0e6, 20.0, 50000.0) * wet0_f
    ph_total = (8.0 - torch.log10(x)) * wet0_f
    return pco2_uatm, ph_total, co2_star_mol_m3 * wet0_f


def solve_benthic_omega_calc(
    dic_bot: torch.Tensor,
    alk_bot: torch.Tensor,
    temp_bot_k: torch.Tensor,
    sal_bot_psu: torch.Tensor,
    z_bot_m: torch.Tensor,
    wet0_f: torch.Tensor,
) -> torch.Tensor:
    """Compute seafloor calcite saturation state Omega_calc (Mucci 1983 + Millero 1995 pressure)."""
    t_k = torch.clamp(temp_bot_k, min=271.15, max=315.0)
    t_c = t_k - 273.15
    s = torch.clamp(sal_bot_psu, min=5.0, max=45.0)
    inv_t = 1.0 / t_k
    ln_t = torch.log(t_k)
    sqrt_s = torch.sqrt(s)

    inv_rho_1000 = 1.0 / (1000.0 * C.RHO_SEAWATER)
    ct = torch.clamp(dic_bot * inv_rho_1000, min=1.0e-5, max=5.0e-3)
    at = torch.clamp(alk_bot * inv_rho_1000, min=1.0e-5, max=5.0e-3)
    bt = 4.157e-4 * (s / 35.0)

    pk1 = 3633.86 * inv_t - 61.2172 + 9.67770 * ln_t - 0.011555 * s + 1.152e-4 * s * s
    pk2 = 471.78 * inv_t + 25.9290 - 3.16967 * ln_t - 0.01781 * s + 1.122e-4 * s * s
    ln_kb = (
        (-8966.90 - 2890.53 * sqrt_s - 77.942 * s + 1.728 * s * sqrt_s - 0.0996 * s * s) * inv_t
        + (148.0248 + 137.1942 * sqrt_s + 1.62142 * s)
        + (-24.4344 - 25.085 * sqrt_s - 0.2474 * s) * ln_t
        + 0.053105 * sqrt_s * t_k
    )
    ln_kw = (
        148.9652 - 13847.26 * inv_t - 23.6521 * ln_t
        + (-5.977 + 118.67 * inv_t + 1.0495 * ln_t) * sqrt_s
        - 0.01615 * s
    )

    ln10 = math.log(10.0)
    k1s = torch.exp((8.0 - pk1) * ln10)
    k2s = torch.exp((8.0 - pk2) * ln10)
    kbs = torch.exp(ln_kb + 8.0 * ln10)
    kws = torch.exp(ln_kw + 16.0 * ln10)

    # Millero (1995) pressure factor on K1, K2, KB (dominant calcite lysocline + K_sp)
    p_bar = torch.clamp(z_bot_m, min=0.0, max=12000.0) * (C.RHO_SEAWATER * C.GRAVITY * 1.0e-5)
    inv_rt_bar = p_bar / (83.144626 * t_k)
    k1s = k1s * torch.exp((-(-25.50 + 0.1271 * t_c) + 0.5 * (-3.08e-3 + 0.0877e-3 * t_c) * p_bar) * inv_rt_bar)
    k2s = k2s * torch.exp((-(-15.82 - 0.0219 * t_c) + 0.5 * (1.13e-3 - 0.1475e-3 * t_c) * p_bar) * inv_rt_bar)
    kbs = kbs * torch.exp((-(-29.48 + 0.1622 * t_c - 2.608e-3 * t_c * t_c) + 0.5 * (-2.84e-3) * p_bar) * inv_rt_bar)

    x = torch.full_like(ct, 1.2589)  # pH ~ 7.9 initial guess
    k12s = k1s * k2s
    for _ in range(8):
        denom_c = x * x + k1s * x + k12s
        inv_dc = 1.0 / torch.clamp(denom_c, min=1.0e-12)
        f_val = ct * (k1s * x + 2.0 * k12s) * inv_dc + bt * kbs / (x + kbs) + (kws / x - x) * 1.0e-8 - at
        dcarb_dx = ct * (k1s * denom_c - (k1s * x + 2.0 * k12s) * (2.0 * x + k1s)) * (inv_dc * inv_dc)
        df_dx = torch.clamp(dcarb_dx - bt * kbs / ((x + kbs) ** 2) + (-kws / (x * x) - 1.0) * 1.0e-8, max=-1.0e-12)
        x = torch.clamp(x - torch.clamp(f_val / df_dx, min=-0.75 * x, max=0.75 * x), min=1.0e-3, max=1.0e4)

    co3_mol_kg = ct * k12s / torch.clamp(x * x + k1s * x + k12s, min=1.0e-12)
    ca_mol_kg = 0.01028 * (s / 35.0)
    # Mucci (1983) K_sp,calc(T, S, 0 bar) + Millero (1995) pressure correction
    log10_ksp0 = (
        -171.9065 - 0.077993 * t_k + 2839.319 * inv_t + 71.595 * (ln_t / ln10)
        + (-0.77712 + 0.0028426 * t_k + 178.34 * inv_t) * sqrt_s
        - 0.07711 * s + 0.0041249 * s * sqrt_s
    )
    ksp = torch.exp(log10_ksp0 * ln10 + (-(-48.76 + 0.5304 * t_c) + 0.5 * (-11.76e-3 + 0.3692e-3 * t_c) * p_bar) * inv_rt_bar)
    omega = (ca_mol_kg * co3_mol_kg) / torch.clamp(ksp, min=1.0e-12)
    return torch.clamp(omega, min=0.05, max=15.0) * wet0_f


def _bgc_ecosystem_core_impl(
    no3: torch.Tensor,
    phy: torch.Tensor,
    phy_c: torch.Tensor,
    zoo: torch.Tensor,
    det_n: torch.Tensor,
    det_c: torch.Tensor,
    dic: torch.Tensor,
    alk: torch.Tensor,
    fe: torch.Tensor,
    no3_comp: torch.Tensor,
    dic_comp: torch.Tensor,
    alk_comp: torch.Tensor,
    fe_comp: torch.Tensor,
    temp_k: torch.Tensor,
    sal_psu: torch.Tensor,
    sw_par_sfc: torch.Tensor,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    h_c: torch.Tensor,
    h_c_safe: torch.Tensor,
    h0_new: torch.Tensor,
    wet_c: torch.Tensor,
    wet_cf: torch.Tensor,
    is_deepest_c: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    k_epc100: int = 1,
    chl_prev: torch.Tensor | None = None,
    route_dom_external: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Pure-tensor FlexPFT biological reactions, 3D Fe, implicit sinking, benthic Omega_calc, and CO2 exchange."""
    nzo = no3.shape[0]
    dt_day = dt / C.SECONDS_PER_DAY
    inv_dt = 1.0 / max(dt, 1.0)
    h_eff = torch.cat([torch.clamp(h0_new, min=1.0).unsqueeze(0), h_c_safe[1:]], dim=0)
    z_bot_c = torch.cumsum(h_eff, dim=0)

    # 1. Underwater PAR profile with chlorophyll self-shading (previous prognostic Chl if available, else phy * 1.59)
    chl_raw = torch.where(chl_prev > 0.0, chl_prev, phy * 1.59) if chl_prev is not None else (phy * 1.59)
    chl_est = torch.clamp(chl_raw, min=0.0, max=30.0) * wet_cf
    kd = (K_PAR_WATER + K_PAR_CHL * chl_est) * wet_cf
    tau_par = kd * h_eff
    tau_top = torch.cumsum(tau_par, dim=0) - tau_par
    i_sfc = torch.clamp(sw_par_sfc, min=0.0) * (1.0 - torch.clamp(f_seaice, 0.0, 1.0)) * wet_cf[0]
    i_top = i_sfc.unsqueeze(0) * torch.exp(-torch.clamp(tau_top, max=40.0))
    # Exact layer-mean PAR = I_top * (1 - exp(-tau)) / tau with Taylor expansion for tau -> 0
    att_fac = torch.where(
        tau_par > 1.0e-4,
        -torch.expm1(-torch.clamp(tau_par, max=40.0)) / torch.clamp(tau_par, min=1.0e-4),
        1.0 - 0.5 * tau_par + (1.0 / 6.0) * tau_par * tau_par,
    )
    par_layer = i_top * att_fac * wet_cf

    # 2. FlexPFT Optimal Growth, Quota Q, Photoacclimation theta_hat, & Variable C:N + 3D Fe co-limitation
    mu_fl, q_quota, theta_hat, f_v, f_temp = compute_flexpft_rates(no3, par_layer, temp_k, wet_cf)
    p_pos = torch.clamp(phy, min=0.0) * wet_cf
    fe_pos = torch.clamp(fe, min=0.0) * wet_cf
    fe_k_eff = FE_HALF_SAT_NM * (0.58 + 0.42 * (p_pos / (p_pos + 0.25)))
    f_fe_3d = fe_pos / (fe_pos + fe_k_eff)
    mu_fl = mu_fl * f_fe_3d
    c_to_n_up = torch.clamp(1.0 / q_quota, max=15.5)  # Bounded optimal uptake C:N [mol C (mol N)^-1] (Martiny et al., 2013)

    # 3. Strictly Conservative NPZD + Prognostic Flexible Carbon Reactions
    pc_pos = torch.clamp(phy_c, min=0.0) * wet_cf
    # Cellular C:N ratio from prognostic (phy_c / phy) ensures exact C conservation across mortality/grazing
    c_to_n_cell = torch.where(
        p_pos > 1.0e-6,
        torch.clamp(pc_pos / torch.clamp(p_pos, min=1.0e-6), min=4.0, max=40.0),
        c_to_n_up,
    )
    z_pos = torch.clamp(zoo, min=0.0) * wet_cf
    n_pos = torch.clamp(no3, min=0.0) * wet_cf
    dn_pos = torch.clamp(det_n, min=0.0) * wet_cf
    dc_pos = torch.clamp(det_c, min=0.0) * wet_cf

    # Phytoplankton N uptake (capped by both 50% NO3 and 50% Fe bioavailability for strict positivity)
    dn_up_bio = torch.minimum(mu_fl * p_pos * dt_day, 0.5 * n_pos)
    dn_fe_cap = (0.5 * fe_pos) / torch.clamp(R_FE_TO_C * c_to_n_up, min=1.0e-6)
    dn_up = torch.minimum(dn_up_bio, dn_fe_cap) * wet_cf
    dc_up = dn_up * c_to_n_up  # Flexible primary production [mmol C m^-3]

    # Grazing (Holling Type III) & phytoplankton mortality (capped to available P)
    p2 = p_pos * p_pos
    g_rate = (ZOO_G_MAX_D * f_temp) * (p2 / (p2 + ZOO_K_GRAZE * ZOO_K_GRAZE)) * z_pos
    m_p_rate = (PHY_MORT_LIN_D * f_temp) * p_pos + PHY_MORT_QUAD_D * p2
    tot_p_loss = (g_rate + m_p_rate) * dt_day
    scale_p = torch.where(tot_p_loss > 0.8 * p_pos, (0.8 * p_pos) / torch.clamp(tot_p_loss, min=1.0e-12), torch.ones_like(p_pos))
    dn_graze = (g_rate * dt_day) * scale_p * wet_cf
    dn_pmort = (m_p_rate * dt_day) * scale_p * wet_cf

    # Zooplankton excretion & temperature-scaled quadratic mortality (capped to available Z)
    z_excr_r = (ZOO_EXCR_D * f_temp) * z_pos
    z_mort_r = (ZOO_MORT_QUAD_D * f_temp) * z_pos * z_pos
    tot_z_loss = (z_excr_r + z_mort_r) * dt_day
    scale_z = torch.where(tot_z_loss > 0.8 * z_pos, (0.8 * z_pos) / torch.clamp(tot_z_loss, min=1.0e-12), torch.ones_like(z_pos))
    dn_zexcr = (z_excr_r * dt_day) * scale_z * wet_cf
    dn_zmort = (z_mort_r * dt_day) * scale_z * wet_cf

    # Detritus remineralization via exact exponential decay (temperature-dependent; same rate for PON & POC)
    f_remin = -torch.expm1(-torch.clamp(DET_REMIN_D * f_temp * dt_day, min=0.0, max=20.0)) * wet_cf
    dn_remin = f_remin * dn_pos
    dc_remin = f_remin * dc_pos

    # Update nitrogen pools with rapid upper-ocean microbial-loop DOM recycling (EXACT sum(dno3 + dphy + dzoo + ddet_n) == 0!)
    f_det_exp = 0.13 + max(F_DET_EXPORT - 0.13, 0.0) * (p_pos / (p_pos + 0.30))
    dn_mort_det = f_det_exp * dn_pmort
    dn_fecal_tot = (1.0 - ZOO_ASSIM_EFF) * dn_graze
    dn_fecal_det = f_det_exp * dn_fecal_tot
    dn_dom = (dn_pmort + dn_fecal_tot) - (dn_mort_det + dn_fecal_det)
    d_no3 = (-dn_up + dn_zexcr + dn_remin + (0.0 if route_dom_external else dn_dom)) * wet_cf
    d_phy = (dn_up - dn_graze - dn_pmort) * wet_cf
    d_zoo = (ZOO_ASSIM_EFF * dn_graze - dn_zexcr - dn_zmort) * wet_cf
    d_det_n = (dn_mort_det + dn_fecal_det + dn_zmort - dn_remin) * wet_cf

    # Update carbon & alkalinity pools with exact stoichiometry closure:
    # - Phytoplankton growth fixes dc_up = dn_up * min(1/Q, 12.0)
    # - 68% of phytoplankton mortality & sloppy grazing enters sinking detritus (and calcifies);
    #   32% recycles immediately via DOM / microbial loop back to NO3 & DIC.
    # - Zooplankton excretion respires dn_zexcr * R_CN_ZOO to DIC; mortality transfers dn_zmort * R_CN_ZOO to det_c
    # - CaCO3 rain ratio (export & remineralization balanced via alkalinity: 2 eq / mol CaCO3)
    dc_pmort = dn_pmort * c_to_n_cell
    dc_fecal = dn_fecal_tot * c_to_n_cell
    dc_pmort_det = f_det_exp * dc_pmort
    dc_fecal_det = f_det_exp * dc_fecal
    dc_dom = (dc_pmort + dc_fecal) - (dc_pmort_det + dc_fecal_det)
    dc_zoo_resp = ZOO_ASSIM_EFF * dn_graze * (c_to_n_cell - R_CN_ZOO) + dn_zexcr * R_CN_ZOO
    dc_zmort = dn_zmort * R_CN_ZOO
    d_phy_c = (dc_up - dc_pmort - dn_graze * c_to_n_cell) * wet_cf

    d_det_c = (dc_pmort_det + dc_fecal_det + dc_zmort - dc_remin) * wet_cf
    # Net DIC reaction balances organic production vs respiration + microbial DOM & detritus remineralization
    dc_caco3_prod = RAIN_RATIO_CACO3 * (dc_pmort_det + dc_fecal_det + dc_zmort)
    dc_caco3_diss = RAIN_RATIO_CACO3 * dc_remin
    d_dic = (-dc_up + dc_zoo_resp + dc_remin + (0.0 if route_dom_external else dc_dom) - dc_caco3_prod + dc_caco3_diss) * wet_cf
    # Alkalinity: +1 eq per mol NO3 assimilated, -1 eq per mol NO3 remineralized/excreted, -2 eq per mol CaCO3
    d_alk = (-d_no3 - 2.0 * (dc_caco3_prod - dc_caco3_diss)) * wet_cf

    no3_new, no3_c = _kahan_add(no3, d_no3, no3_comp)
    phy_new = torch.clamp(phy + d_phy, min=0.0) * wet_cf
    phy_c_new = torch.clamp(phy_c + d_phy_c, min=0.0) * wet_cf
    zoo_new = torch.clamp(zoo + d_zoo, min=0.0) * wet_cf
    det_n_mid = torch.clamp(det_n + d_det_n, min=0.0) * wet_cf
    det_c_mid = torch.clamp(det_c + d_det_c, min=0.0) * wet_cf
    dic_new, dic_c = _kahan_add(dic, d_dic, dic_comp)
    alk_new, alk_c = _kahan_add(alk, d_alk, alk_comp)

    # 4. Unconditionally Stable Implicit Vertical Detritus Sinking (Kriest & Oschlies 2008 Martin Curve)
    #    w_s(z_mid) = clamp((r_remin(T) / b) * z_mid, w_min, 200 m/d), b = DET_MARTIN_B (AOBA Formulation Eq. 9.14)
    z_mid_c = torch.clamp(z_bot_c - 0.5 * h_eff, min=25.0)
    w_s_z_md = torch.clamp(
        ((DET_REMIN_D * f_temp) / max(DET_MARTIN_B, 0.1)) * z_mid_c,
        min=DET_W_SINK_M_D,
        max=200.0,
    )
    w_dt_3d = (w_s_z_md / C.SECONDS_PER_DAY) * dt

    dn_list: list[torch.Tensor] = []
    dc_list: list[torch.Tensor] = []
    f_in_n = torch.zeros_like(det_n_mid[0])
    f_in_c = torch.zeros_like(det_c_mid[0])
    benth_n_list: list[torch.Tensor] = []
    benth_c_list: list[torch.Tensor] = []
    epc_100 = torch.zeros_like(det_c_mid[0])

    k_epc_eff = min(max(int(k_epc100), 0), max(nzo - 1, 0))
    for k in range(nzo):
        wk = wet_cf[k]
        hk = h_eff[k]
        w_dt_k = w_dt_3d[k]
        is_bot_k = is_deepest_c[k].to(no3.dtype)
        # Active sinking out of layer k (into k+1 if wet below, else into benthic remineralization)
        denom = hk + w_dt_k
        dn_k = ((hk * det_n_mid[k] + f_in_n) / denom) * wk
        dc_k = ((hk * det_c_mid[k] + f_in_c) / denom) * wk
        f_out_n = (w_dt_k * dn_k) * wk
        f_out_c = (w_dt_k * dc_k) * wk

        # Record sinking POC flux leaving the ~100 m interface (`k_epc100`) for CMIP7 `epc100` [mol C m^-2 s^-1]
        if k == k_epc_eff:
            epc_100 = (f_out_c * 1.0e-3) * inv_dt

        # If this is the deepest wet cell, remineralize bottom sinking flux directly in-place
        benth_n_list.append((f_out_n / hk) * is_bot_k)
        benth_c_list.append((f_out_c / hk) * is_bot_k)
        f_in_n = f_out_n * (1.0 - is_bot_k)
        f_in_c = f_out_c * (1.0 - is_bot_k)
        dn_list.append(dn_k)
        dc_list.append(dc_k)

    det_n_new = torch.stack(dn_list, dim=0)
    det_c_new = torch.stack(dc_list, dim=0)
    benth_n = torch.stack(benth_n_list, dim=0)
    benth_c = torch.stack(benth_c_list, dim=0)
    benth_caco3 = RAIN_RATIO_CACO3 * benth_c
    no3_new, no3_c = _kahan_add(no3_new, benth_n, no3_c)
    dic_new, dic_c = _kahan_add(dic_new, benth_c + benth_caco3, dic_c)
    alk_new, alk_c = _kahan_add(alk_new, -benth_n + 2.0 * benth_caco3, alk_c)
    no3_in_b = (no3_new >= 0.0) & (no3_new <= 100.0) & (wet_cf > 0.5)
    no3_new = torch.clamp(no3_new, min=0.0, max=100.0) * wet_cf
    no3_c = torch.where(no3_in_b, no3_c, torch.zeros_like(no3_c)) * wet_cf
    dic_in_b = (dic_new >= 200.0) & (dic_new <= 3800.0) & (wet_cf > 0.5)
    dic_new = torch.clamp(dic_new, min=200.0, max=3800.0) * wet_cf
    dic_c = torch.where(dic_in_b, dic_c, torch.zeros_like(dic_c)) * wet_cf
    alk_in_b = (alk_new >= 200.0) & (alk_new <= 4200.0) & (wet_cf > 0.5)
    alk_new = torch.clamp(alk_new, min=200.0, max=4200.0) * wet_cf
    alk_c = torch.where(alk_in_b, alk_c, torch.zeros_like(alk_c)) * wet_cf

    # 4b. Prognostic 3D Dissolved Iron (Parekh/PISCES quadratic Fe-ligand speciation, free Fe' scavenging)
    dfe_bio = R_FE_TO_C * (-dc_up + dc_zoo_resp + dc_remin + dc_dom + benth_c)
    b_lig = fe_pos - FE_LIGAND_NM - 0.01  # K_FeL = 100 nM^-1 -> 1/K = 0.01 nM
    fe_free = 0.5 * (b_lig + torch.sqrt(b_lig * b_lig + 0.04 * fe_pos))
    k_scav_eff = FE_SCAV_EXCESS_D * (0.35 + 0.65 * torch.clamp(dc_pos / 2.0, min=0.0, max=3.0))
    dfe_scav = (
        -fe_free * (-torch.expm1(-torch.clamp(k_scav_eff * dt_day, max=10.0)))
        - fe_pos * (-math.expm1(-min(max(FE_SCAV_BG_D * dt_day, 0.0), 1.0)))
    )
    is_bot_f = is_deepest_c.to(fe.dtype)
    fe_sed_flux = FE_SED_FLUX_BG + FE_SED_FLUX_SURF * torch.exp(-torch.clamp(z_bot_c / 600.0, max=20.0))
    dfe_sed = (fe_sed_flux * dt_day / h_eff) * is_bot_f
    fe_raw, fe_c_raw = _kahan_add(fe, (dfe_bio + dfe_scav + dfe_sed) * wet_cf, fe_comp)
    fe_unclamped = (fe_raw >= 1.0e-4) & (fe_raw <= 10.0) & (wet_cf > 0.5)
    fe_new = torch.clamp(fe_raw, min=1.0e-4, max=10.0) * wet_cf
    fe_c_new = torch.where(fe_unclamped, fe_c_raw, torch.zeros_like(fe_c_raw)) * wet_cf

    # 5. OMIP / mocsy 2.0 Surface Carbonate Equilibrium & Benthic Calcite Saturation Omega_calc
    wet0_f = wet_cf[0]
    spco2_uatm, ph_sfc, co2_star_mol_m3 = solve_surface_carbonate_mocsy(
        dic_new[0], alk_new[0], temp_k[0], sal_psu[0], wet0_f
    )
    dic_bot = (dic_new * is_bot_f).sum(dim=0)
    alk_bot = (alk_new * is_bot_f).sum(dim=0)
    t_bot = (temp_k * is_bot_f).sum(dim=0)
    s_bot = (sal_psu * is_bot_f).sum(dim=0)
    z_bot_m = (z_bot_c * is_bot_f).sum(dim=0)
    omega_calc_bot = solve_benthic_omega_calc(dic_bot, alk_bot, t_bot, s_bot, z_bot_m, wet0_f)
    # Weiss & Price (1980) combined solubility phi_CO2^0 [mol L^-1 atm^-1] -> *1000 [mol m^-3 atm^-1]
    t0_k = torch.clamp(temp_k[0], min=271.15, max=315.0)
    t0_c = t0_k - 273.15
    s0 = torch.clamp(sal_psu[0], min=5.0, max=45.0)
    t100 = t0_k * 0.01
    ln_phi0 = (
        WEISS_A1 + WEISS_A2 / t100 + WEISS_A3 * torch.log(t100) + WEISS_A4 * t100 * t100
        + s0 * (WEISS_B1 + WEISS_B2 * t100 + WEISS_B3 * t100 * t100)
    )
    phi0_mol_m3_atm = 1000.0 * torch.exp(ln_phi0)
    p_atm_scale = max(float(C.P_REF) / 1.0e5, 1.0e-4)
    if isinstance(co2_ppmv, torch.Tensor):
        co2_t = co2_ppmv.to(device=phi0_mol_m3_atm.device, dtype=phi0_mol_m3_atm.dtype)
        co2_v = co2_t.reshape(1) if co2_t.numel() == 1 else co2_t.reshape(-1)
    else:
        co2_v = float(co2_ppmv)
    co2_sat_mol_m3 = phi0_mol_m3_atm * (co2_v * 1.0e-6) * p_atm_scale  # Adjusted for surface pressure

    # Wanninkhof (2014) CO2 Schmidt number & gas-transfer velocity k_w [m s^-1] (Orr et al., 2017, Eq. 11)
    tc_c = torch.clamp(t0_c, min=-2.0, max=40.0)
    sc_co2 = SC_CO2_A + tc_c * (SC_CO2_B + tc_c * (SC_CO2_C + tc_c * (SC_CO2_D + tc_c * SC_CO2_E)))
    open_ocn = torch.clamp(1.0 - 0.97 * torch.clamp(f_seaice, 0.0, 1.0), 0.03, 1.0)
    u10_safe = torch.clamp(u10_ocn, min=0.0, max=50.0)
    kw_ms = open_ocn * WANNINKHOF_A_MS * (u10_safe * u10_safe) * torch.sqrt(660.0 / torch.clamp(sc_co2, min=50.0))

    # Air-sea CO2 flux [mol C m^-2 s^-1], positive INTO ocean (CMIP7 `fgco2` sign convention)
    fgco2_raw = (kw_ms * (co2_sat_mol_m3 - co2_star_mol_m3)) * wet0_f
    fgco2 = torch.clamp(torch.nan_to_num(fgco2_raw, nan=0.0, posinf=5.0e-4, neginf=-5.0e-4), min=-5.0e-4, max=5.0e-4) * wet0_f
    # Convert flux [mol C m^-2 s^-1] -> Layer-0 DIC tendency [mmol C m^-3] (* 1000 * dt / h0_new)
    ddic_gas_0 = (fgco2 * 1000.0 * dt / torch.clamp(h0_new, min=1.0)) * wet0_f
    dic0_g, dic0_gc = _kahan_add(dic_new[0], ddic_gas_0, dic_c[0])
    dic0_ok = (dic0_g >= 200.0) & (dic0_g <= 3800.0) & (wet0_f > 0.5)
    dic0_g = torch.clamp(dic0_g, min=200.0, max=3800.0) * wet0_f
    dic0_gc = torch.where(dic0_ok, dic0_gc, torch.zeros_like(dic0_gc)) * wet0_f
    dic_new = torch.cat([dic0_g.unsqueeze(0), dic_new[1:]], dim=0)
    dic_c = torch.cat([dic0_gc.unsqueeze(0), dic_c[1:]], dim=0)

    # 6. FlexPFT Time-Relaxed Chlorophyll with Chloroplast Allocation f_C & Nocturnal Retention (Sasai et al., 2022)
    i_thresh_c = (FLEXPFT_ZETA_CHL * FLEXPFT_RM_CHL_D) / FLEXPFT_ALPHA_I
    lit_k = (i_top * att_fac > i_thresh_c) & (i_sfc.unsqueeze(0) > 1.0e-6)
    chln_prev = torch.where(
        (p_pos > 1.0e-5) & (chl_raw > 0.0),
        torch.clamp(chl_raw / torch.clamp(p_pos, min=1.0e-5), min=0.03, max=3.0),
        torch.full_like(p_pos, 1.05),
    )
    f_c_chl = torch.clamp(1.0 - FLEXPFT_Q_S / q_quota - f_v, min=0.08, max=0.95)
    chln_tgt = torch.clamp((f_c_chl * theta_hat) / q_quota, min=0.03, max=3.0)
    a_chl = -torch.expm1(-torch.clamp(torch.clamp(mu_fl, min=0.35) * dt_day, min=0.0, max=10.0))
    chln_day = (1.0 - a_chl) * chln_prev + a_chl * chln_tgt
    chln_night = chln_prev * torch.exp(-0.05 * f_temp * dt_day)
    chln_new = torch.where(lit_k, chln_day, chln_night)
    chl_diag = (phy_new * chln_new) * wet_cf
    npp_c_diag = (dc_up * inv_dt) * wet_cf  # [mmol C m^-3 s^-1]
    intpp_diag = ((npp_c_diag * h_eff).sum(dim=0) * 1.0e-3) * wet0_f  # [mol C m^-2 s^-1]
    c_to_n_diag = torch.where(
        phy_new > 1.0e-6,
        torch.clamp(phy_c_new / torch.clamp(phy_new, min=1.0e-6), min=4.0, max=40.0),
        c_to_n_up,
    )
    # Middelburg et al. (1996): partition seafloor remineralization into aerobic vs anaerobic benthic pathways
    f_aer_sed = 1.0 - (0.25 + 0.45 * torch.exp(-torch.clamp(z_bot_c / 600.0, max=20.0)))
    o2_c_sink_3d = (
        torch.clamp(dc_zoo_resp, min=0.0)
        + torch.clamp(dc_remin, min=0.0)
        + (0.0 if route_dom_external else torch.clamp(dc_dom, min=0.0))
        + torch.clamp(benth_c, min=0.0) * f_aer_sed
    ) * wet_cf

    return (
        no3_new, phy_new, phy_c_new, zoo_new, det_n_new, det_c_new, dic_new, alk_new, fe_new,
        no3_c, dic_c, alk_c, fe_c_new,
        chl_diag, npp_c_diag, c_to_n_diag * wet_cf, fgco2, spco2_uatm, ph_sfc, intpp_diag, epc_100,
        o2_c_sink_3d, omega_calc_bot,
        dn_dom * wet_cf, dc_dom * wet_cf, par_layer,
    )


def _bgc_ecosystem_core(
    no3: torch.Tensor,
    phy: torch.Tensor,
    phy_c: torch.Tensor,
    zoo: torch.Tensor,
    det_n: torch.Tensor,
    det_c: torch.Tensor,
    dic: torch.Tensor,
    alk: torch.Tensor,
    fe: torch.Tensor,
    no3_comp: torch.Tensor,
    dic_comp: torch.Tensor,
    alk_comp: torch.Tensor,
    fe_comp: torch.Tensor,
    temp_k: torch.Tensor,
    sal_psu: torch.Tensor,
    sw_par_sfc: torch.Tensor,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    h_c: torch.Tensor,
    h_c_safe: torch.Tensor,
    h0_new: torch.Tensor,
    wet_c: torch.Tensor,
    wet_cf: torch.Tensor,
    is_deepest_c: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    k_epc100: int = 1,
    chl_prev: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """Pure-tensor FlexPFT biological reactions, 3D Fe, implicit sinking, benthic Omega_calc, and CO2 exchange."""
    return _bgc_ecosystem_core_impl(
        no3, phy, phy_c, zoo, det_n, det_c, dic, alk, fe,
        no3_comp, dic_comp, alk_comp, fe_comp,
        temp_k, sal_psu, sw_par_sfc, u10_ocn, f_seaice,
        h_c, h_c_safe, h0_new, wet_c, wet_cf, is_deepest_c,
        co2_ppmv, dt, k_epc100, chl_prev, route_dom_external=False,
    )[:23]  # type: ignore[return-value]


# Compact 4-bit nibble mapping from BGC tracer slot (0..9) -> q_comp slot (0..4, 15 = no compensation):
# 0:no3->0, 1:phy->15, 2:phy_c->15, 3:zoo->15, 4:det_n->15, 5:det_c->15, 6:dic->1, 7:alk->2, 8:fe->3, 9:o2->4
_BGC_Q_CORE_ATTRS: tuple[str, ...] = ("no3", "phy", "phy_c", "zoo", "det_n", "det_c", "dic", "alk", "fe")
_BGC_C_CORE_ATTRS: tuple[str, ...] = ("no3_comp", "dic_comp", "alk_comp", "fe_comp")
_BGC_COMP_SLOTS: tuple[int, ...] = (0, 15, 15, 15, 15, 15, 1, 2, 3, 4)


def _pack_bgc_kahan_map(slots: tuple[int, ...]) -> int:
    kmap = 0
    for idx, s in enumerate(slots):
        kmap |= (int(s) & 0xF) << (4 * idx)
    return kmap


def _ensure_bgc_packed_views(
    bgc: OceanBGCState,
    use_o2: bool,
    persistent_gpu: bool,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return `(qt [nt, nzo, nc], ct [nc_comp, nzo, nc], is_persistent)` without zero_c padding."""
    q_attrs = _BGC_Q_CORE_ATTRS + (("o2",) if use_o2 else ())
    c_attrs = _BGC_C_CORE_ATTRS + (("o2_comp",) if use_o2 else ())
    if not persistent_gpu:
        qt = torch.stack([getattr(bgc, a) for a in q_attrs], dim=0)
        ct = torch.stack([getattr(bgc, a) for a in c_attrs], dim=0)
        return qt, ct, False

    dev = bgc.dic.device
    dtype = bgc.dic.dtype
    nzo, nc = bgc.dic.shape
    qt_buf = getattr(bgc, "_qt_buf", None)
    if qt_buf is None or qt_buf.ndim != 3 or qt_buf.shape[0] < len(q_attrs) or qt_buf.shape[1:] != (nzo, nc) or qt_buf.device != dev or qt_buf.dtype != dtype:
        qt_buf = torch.zeros((10, nzo, nc), device=dev, dtype=dtype)
        setattr(bgc, "_qt_buf", qt_buf)
    ct_buf = getattr(bgc, "_ct_buf", None)
    if ct_buf is None or ct_buf.ndim != 3 or ct_buf.shape[0] < len(c_attrs) or ct_buf.shape[1:] != (nzo, nc) or ct_buf.device != dev or ct_buf.dtype != dtype:
        ct_buf = torch.zeros((5, nzo, nc), device=dev, dtype=dtype)
        setattr(bgc, "_ct_buf", ct_buf)

    for idx, attr in enumerate(q_attrs):
        cur = getattr(bgc, attr)
        sl = qt_buf[idx]
        if cur.data_ptr() != sl.data_ptr() or cur.shape != sl.shape or not cur.is_contiguous():
            sl.copy_(cur)
            setattr(bgc, attr, sl)
    bgc.fe_sfc = bgc.fe[0]
    for idx, attr in enumerate(c_attrs):
        cur = getattr(bgc, attr)
        sl = ct_buf[idx]
        if cur.data_ptr() != sl.data_ptr() or cur.shape != sl.shape or not cur.is_contiguous():
            sl.copy_(cur)
            setattr(bgc, attr, sl)
    return qt_buf[: len(q_attrs)], ct_buf[: len(c_attrs)], True


def _ensure_bgc_static_cache(
    ogcm,
    mesh,
    cache: dict,
    *,
    enable_o2_omz: bool = False,
) -> None:
    """Pre-populate BGC static caches (`bgc_f_margin_wall`, `k_epc100`, `bgc_ref_b_*`) before CUDA Graph capture."""
    bgc = getattr(ogcm, "bgc", None)
    if bgc is None:
        return
    dev = bgc.dic.device
    dtype = bgc.dic.dtype
    nzo, nc = bgc.dic.shape
    wet_c = ogcm.wet_c
    wet_cf = cache["wet_cf"]
    active_eoc = cache["active_eoc"]
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    eoc = mesh.edges_on_cell
    if cache.get("bgc_f_margin_wall") is None:
        is_bot_3d = torch.zeros_like(wet_c)
        if nzo > 1:
            is_bot_3d[:-1] = wet_c[:-1] & (~wet_c[1:])
        is_bot_3d[-1] = wet_c[-1]
        wall_e = ((wet_cf[:, c0] > 0.5) ^ (wet_cf[:, c1] > 0.5)).to(dtype)
        n_dry_nbr = (wall_e[:, eoc] * active_eoc.unsqueeze(0)).sum(dim=-1)
        n_nbr = torch.clamp(active_eoc.sum(dim=-1), min=1.0).unsqueeze(0)
        z_3d = ogcm.z_c.to(device=dev, dtype=dtype).unsqueeze(1)
        cache["bgc_f_margin_wall"] = (
            (n_dry_nbr / n_nbr)
            * (~is_bot_3d).to(dtype)
            * wet_cf
            * (0.35 * torch.exp(-torch.clamp(z_3d / 600.0, max=20.0)))
        ).contiguous()
    if cache.get("k_epc100") is None:
        h_c_safe = cache["h_c_safe"]
        if getattr(ogcm, "z_w", None) is not None and len(ogcm.z_w) > 1:
            z_bot = ogcm.z_w[1:].detach().cpu().abs()
        else:
            z_bot = torch.cumsum(h_c_safe.max(dim=1).values.detach().cpu(), dim=0)
        cache["k_epc100"] = int(torch.argmin((z_bot - 100.0).abs()).item())
    nt = 10 if (enable_o2_omz and bgc.o2 is not None and bgc.o2_comp is not None) else 9
    ref_key = f"bgc_ref_b_{nt}"
    if cache.get(ref_key) is None:
        ref_vals = [NO3_GLOBAL_MEAN, 0.0, 0.0, 0.0, 0.0, 0.0, DIC_GLOBAL_MEAN, ALK_GLOBAL_MEAN, FE_GLOBAL_MEAN]
        if nt == 10:
            ref_vals.append(O2_GLOBAL_MEAN)
        cache[ref_key] = torch.tensor(ref_vals, device=dev, dtype=dtype).view(nt, 1, 1)


def step_ocean_bgc_flexpft(
    bgc: OceanBGCState,
    ogcm,
    mesh,
    h_u_edge: torch.Tensor,
    sx_int: torch.Tensor,
    w_vel: torch.Tensor,
    h0_new: torch.Tensor,
    dh0_eff: torch.Tensor,
    a_t: torch.Tensor | None,
    b_t: torch.Tensor | None,
    d_t: torch.Tensor | None,
    c_dif: torch.Tensor,
    h_eff: torch.Tensor,
    cache: dict,
    sw_par_sfc: torch.Tensor,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    co2_ppmv: float | torch.Tensor,
    dt: float,
    enable_full_redi: bool = True,
    enable_o2_omz: bool = False,
    *,
    h_old_z: torch.Tensor | None = None,
    h_new_z: torch.Tensor | None = None,
    w_star: torch.Tensor | None = None,
    enable_fct_zstar: bool = False,
    c0_i32: torch.Tensor | None = None,
    c1_i32: torch.Tensor | None = None,
    eoc_i32: torch.Tensor | None = None,
    active_w_c: torch.Tensor | None = None,
    use_gpu_ogcm: bool = False,
    dm_fw_sfc: torch.Tensor | None = None,
    enable_marine_microbial_loop: bool = False,
    marine_microbe_quasi_steady: bool = False,
) -> None:
    """Advance 3D FlexPFT marine BGC tracers by `dt` [s]: transport + vertical mixing + FlexPFT + CO2 (+ O2/OMZ)."""
    from aoba.ocean_ogcm import KAPPA_REDI_HORIZ, _ogcm_advect_redi_batch, redi_edge_fields
    from aoba.kernels import dispatch_ogcm_fct_zstar_metal, dispatch_ogcm_multi_vdiff_metal

    dev = bgc.dic.device
    dtype = bgc.dic.dtype
    nzo, nc = bgc.dic.shape
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    eoc = mesh.edges_on_cell
    wet_c = ogcm.wet_c
    wet_cf = cache["wet_cf"]
    wet_ef = cache["wet_ef"]
    wet_int_cf = cache["wet_int_cf"]
    wet_int_ef = cache["wet_int_ef"]
    h_e, w_vor_edge = redi_edge_fields(cache, ogcm.h_e)  # BGC tracers share the physical-tracer Redi closure
    h_c_safe = cache["h_c_safe"]
    dz_c_int = cache["dz_c_int"]
    inv_dc_edge = cache["inv_dc_edge"]
    div_w = cache["div_w"]
    active_eoc = cache["active_eoc"]
    inv_area_c = cache["inv_area_c"]

    # Zero-global-integral concentration-proportional virtual freshwater dilution distributed over 0-40 m plume
    # (prevents negative DIC/ALK at river mouths and runaway concentration in evaporative marginal seas).
    if dm_fw_sfc is not None:
        a_wet = cache.get("a_wet_norm")
        a_wet_sum = cache.get("a_wet_norm_sum")
        if a_wet is None or a_wet_sum is None:
            a_raw = mesh.area_cell.to(device=dev, dtype=dtype)
            a_wet = ((a_raw / torch.clamp(a_raw.mean(), min=1.0)) * wet_cf[0]).contiguous()
            a_wet_sum = torch.clamp(a_wet.sum(), min=1.0e-12)
            cache["a_wet_norm"] = a_wet
            cache["a_wet_norm_sum"] = a_wet_sum
        if dev.type == "mps":
            dm_fw_mean = (dm_fw_sfc * a_wet).sum() / a_wet_sum
        else:
            aw64 = cache.get("a_w64")
            aw64_sum = cache.get("a_w64_sum")
            if aw64 is None or aw64_sum is None:
                aw64 = a_wet.to(torch.float64)
                aw64_sum = torch.clamp(aw64.sum(), min=1.0e-12)
                cache["a_w64"] = aw64
                cache["a_w64_sum"] = aw64_sum
            dm_fw_mean = ((dm_fw_sfc.to(torch.float64) * aw64).sum() / aw64_sum).to(dtype)
        dm_fw_anom = (dm_fw_sfc - dm_fw_mean) * wet_cf[0]
        h_fw_eff = torch.cat([torch.clamp(h0_new, min=10.0).unsqueeze(0), h_c_safe[1:]], dim=0)
        z_bot_fw = torch.cumsum(h_fw_eff, dim=0)
        z_top_fw = z_bot_fw - h_fw_eff
        ov_fw = torch.clamp(torch.clamp(z_bot_fw, max=40.0) - z_top_fw, min=0.0) * wet_cf
        ov_fw_sum = ov_fw.sum(dim=0, keepdim=True)
        w_fw = torch.where(ov_fw_sum > 1.0e-6, ov_fw / torch.clamp(ov_fw_sum, min=1.0e-6), torch.zeros_like(ov_fw))
        w_fw[0] = torch.where(ov_fw_sum[0] <= 1.0e-6, wet_cf[0], w_fw[0])
        frac_fw = torch.clamp((w_fw * dm_fw_anom.unsqueeze(0)) / (C.RHO_SEAWATER * h_fw_eff), min=-1.0, max=0.05) * wet_cf
        # Exact positivity-preserving exponential for dilution (frac_fw < 0) and bounded factor for evaporation
        mult_fw = torch.where(frac_fw < 0.0, torch.expm1(torch.clamp(frac_fw, min=-1.0)), frac_fw)
        for _tr_name, _cp_name, _lo, _hi in (
            ("dic", "dic_comp", 200.0, 3800.0),
            ("alk", "alk_comp", 200.0, 4200.0),
        ):
            _tr = getattr(bgc, _tr_name)
            _cp = getattr(bgc, _cp_name)
            _dc_raw = (_tr * mult_fw) * wet_cf
            _vol_w = h_fw_eff * a_wet.unsqueeze(0) * wet_cf
            if dev.type == "mps":
                _d_tot = (_dc_raw * _vol_w).sum()
                _c_tot = torch.clamp((torch.clamp(_tr, min=1.0) * _vol_w).sum(), min=1.0e-6)
                _dc_corr = _dc_raw - (_d_tot / _c_tot) * torch.clamp(_tr, min=1.0) * wet_cf
            else:
                _vw64 = h_fw_eff.to(torch.float64) * aw64.unsqueeze(0) * wet_cf.to(torch.float64)
                _d_tot64 = (_dc_raw.to(torch.float64) * _vw64).sum()
                _c_tot64 = torch.clamp((torch.clamp(_tr, min=1.0).to(torch.float64) * _vw64).sum(), min=1.0e-6)
                _dc_corr = _dc_raw - ((_d_tot64 / _c_tot64).to(dtype)) * torch.clamp(_tr, min=1.0) * wet_cf
            _t_upd, _c_upd = _kahan_add(_tr, _dc_corr, _cp)
            _in_b = (_t_upd >= _lo) & (_t_upd <= _hi) & (wet_cf > 0.5)
            _tr.copy_(torch.clamp(_t_upd, min=_lo, max=_hi) * wet_cf)
            _cp.copy_(torch.where(_in_b, _c_upd, torch.zeros_like(_c_upd)) * wet_cf)

    # Map-free subgrid continental-margin lateral-wall benthic sediment Fe source
    if bgc.fe is not None and bgc.fe_comp is not None:
        f_margin_wall = cache.get("bgc_f_margin_wall")
        if f_margin_wall is None:
            is_bot_3d = torch.zeros_like(wet_c)
            if nzo > 1:
                is_bot_3d[:-1] = wet_c[:-1] & (~wet_c[1:])
            is_bot_3d[-1] = wet_c[-1]
            wall_e = ((wet_cf[:, c0] > 0.5) ^ (wet_cf[:, c1] > 0.5)).to(dtype) * (active_eoc.max() * 0.0 + 1.0)
            n_dry_nbr = (wall_e[:, eoc] * active_eoc.unsqueeze(0)).sum(dim=-1)
            n_nbr = torch.clamp(active_eoc.sum(dim=-1), min=1.0).unsqueeze(0)
            z_3d = ogcm.z_c.to(device=dev, dtype=dtype).unsqueeze(1)
            f_margin_wall = (
                (n_dry_nbr / n_nbr)
                * (~is_bot_3d).to(dtype)
                * wet_cf
                * (0.35 * torch.exp(-torch.clamp(z_3d / 600.0, max=20.0)))
            ).contiguous()
            cache["bgc_f_margin_wall"] = f_margin_wall
        on_gpu_fe = use_gpu_ogcm and get_active_gpu_backend(dev) in ("mps", "cuda") and dtype == torch.float32
        if on_gpu_fe:
            in_place_fe = bool(getattr(bgc, "_qt_buf", None) is not None and not is_in_cuda_graph_capture_or_prep(dev))
            fe_upd, fe_c_upd = dispatch_ocean_bgc_margin_fe_metal(
                fe=bgc.fe,
                fe_comp=bgc.fe_comp,
                f_margin_wall=f_margin_wall,
                h_eff=h_eff,
                wet_cf=wet_cf,
                fe_sed_surf_dt=float(FE_SED_FLUX_SURF * (dt / C.SECONDS_PER_DAY)),
                in_place=in_place_fe,
            )
            if not in_place_fe:
                bgc.fe = fe_upd
                bgc.fe_comp = fe_c_upd
        else:
            dfe_margin = (FE_SED_FLUX_SURF * (dt / C.SECONDS_PER_DAY) / torch.clamp(h_eff, min=1.0)) * f_margin_wall
            fe_m, fe_mc = _kahan_add(bgc.fe, dfe_margin, bgc.fe_comp)
            fe_in_m = (fe_m >= 1.0e-4) & (fe_m <= 10.0) & (wet_cf > 0.5)
            fe_upd = torch.clamp(fe_m, min=1.0e-4, max=10.0) * wet_cf
            fe_c_upd = torch.where(fe_in_m, fe_mc, torch.zeros_like(fe_mc)) * wet_cf
            if getattr(bgc, "_qt_buf", None) is not None and not is_in_cuda_graph_capture_or_prep(dev):
                bgc.fe.copy_(fe_upd)
                bgc.fe_comp.copy_(fe_c_upd)
            else:
                bgc.fe = fe_upd
                bgc.fe_comp = fe_c_upd
        bgc.fe_sfc = bgc.fe[0]

    # Lazily allocate 3D dissolved O2 with map-free AOU-consistent vertical OMZ profile
    if enable_o2_omz and bgc.o2 is None:
        z_2d_o2 = ogcm.z_c.to(device=dev, dtype=dtype).unsqueeze(1)
        o2_raw = (
            250.0
            - 135.0 * torch.exp(-(((z_2d_o2 - 650.0) / 380.0) ** 2))
            - 45.0 * (1.0 - torch.exp(-z_2d_o2 / 1200.0))
        )
        bgc.o2 = torch.clamp(o2_raw, min=25.0, max=340.0).expand(nzo, nc).contiguous() * wet_cf
        bgc.o2_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
        bgc.fgo2 = torch.zeros((nc,), device=dev, dtype=dtype)
        bgc.denit_moln_m2s = torch.zeros((nc,), device=dev, dtype=dtype)
        bgc.omz_col_frac = torch.zeros((nc,), device=dev, dtype=dtype)
        bgc.n2fix_moln_m2s = torch.zeros((nc,), device=dev, dtype=dtype)

    # Lazily initialize prognostic phytoplankton C biomass, 3D Fe, & omega_calc_bot when resuming older restarts
    if bgc.phy_c is None:
        bgc.phy_c = (bgc.phy * bgc.c_to_n_phy) * wet_cf
    if bgc.fe is None:
        z_prof_fe = 0.25 + 0.45 * (1.0 - torch.exp(-ogcm.z_c.to(device=dev, dtype=dtype).unsqueeze(1) / 500.0))
        bgc.fe = z_prof_fe.expand(nzo, nc).contiguous() * wet_cf
        if bgc.fe_sfc is not None:
            bgc.fe[0] = torch.clamp(bgc.fe_sfc, min=1.0e-4, max=10.0) * wet_cf[0]
        bgc.fe_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
        bgc.fe_sfc = bgc.fe[0]
    elif bgc.fe_comp is None:
        bgc.fe_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
    if bgc.omega_calc_bot is None:
        bgc.omega_calc_bot = torch.full((nc,), 1.5, device=dev, dtype=dtype) * wet_cf[0]

    use_mloop = bool(enable_marine_microbial_loop)
    if use_mloop:
        ensure_marine_microbial_loop_state(bgc, ogcm, wet_cf=wet_cf)

    use_o2 = enable_o2_omz and bgc.o2 is not None and bgc.o2_comp is not None
    nt = 10 if use_o2 else 9
    k_idx_comp = [0, 6, 7, 8, 9] if use_o2 else [0, 6, 7, 8]

    # 1. Conservative 3D Advection + Full Rotated Redi Diffusion
    ref_key = f"bgc_ref_b_{nt}"
    bgc_ref = cache.get(ref_key)
    if bgc_ref is None:
        ref_vals = [NO3_GLOBAL_MEAN, 0.0, 0.0, 0.0, 0.0, 0.0, DIC_GLOBAL_MEAN, ALK_GLOBAL_MEAN, FE_GLOBAL_MEAN]
        if use_o2:
            ref_vals.append(O2_GLOBAL_MEAN)
        bgc_ref = torch.tensor(ref_vals, device=dev, dtype=dtype).view(nt, 1, 1)
        cache[ref_key] = bgc_ref

    on_gpu_f32 = get_active_gpu_backend(dev) in ("mps", "cuda") and dtype == torch.float32
    _capturing_cg = is_in_cuda_graph_capture_or_prep(dev)
    use_gpu_vdiff = on_gpu_f32 and (2 <= nzo <= 64)
    qt, ct, is_persistent = _ensure_bgc_packed_views(
        bgc,
        use_o2=use_o2,
        persistent_gpu=(use_gpu_vdiff and (not _capturing_cg or getattr(bgc, "_qt_buf", None) is not None)),
    )
    kmap_all = _pack_bgc_kahan_map(_BGC_COMP_SLOTS[:nt])

    use_gpu_fct = (
        use_gpu_ogcm
        and on_gpu_f32
        and enable_fct_zstar
        and h_old_z is not None
        and h_new_z is not None
        and w_star is not None
        and c0_i32 is not None
        and c1_i32 is not None
        and eoc_i32 is not None
        and active_w_c is not None
    )
    if use_gpu_fct:
        # Process tracers in batches sized to keep workspace within ~250 MB on laptops / <3 GB on 40 GB GPUs.
        _nzo_nc = nc * nzo
        if dev.type == "cuda":
            _vram_gb = float(torch.cuda.get_device_properties(dev).total_memory) / 1.0e9
            if _nzo_nc <= 3_500_000 and _vram_gb >= 35.0:
                bgc_batch = nt
            elif _vram_gb >= 70.0:
                bgc_batch = nt
            elif _vram_gb >= 35.0:
                bgc_batch = min(nt, 5)
            elif _nzo_nc > 3_500_000:
                bgc_batch = min(nt, 2)
            elif _vram_gb >= 20.0:
                bgc_batch = min(nt, 5)
            else:
                bgc_batch = min(nt, 2)
        elif dev.type == "mps":
            _mps_gb = float(torch.mps.recommended_max_memory()) / (1024.0 ** 3) if hasattr(torch.mps, "recommended_max_memory") else 0.0
            if _nzo_nc <= 3_500_000 and _mps_gb >= 20.0:
                bgc_batch = nt
            elif _nzo_nc <= 3_500_000:
                bgc_batch = min(nt, 5)
            else:
                bgc_batch = min(nt, 2)
        else:
            bgc_batch = nt if _nzo_nc <= 2_500_000 else (min(nt, 5) if _nzo_nc <= 3_500_000 else min(nt, 2))
        for i0 in range(0, nt, bgc_batch):
            i1 = min(i0 + bgc_batch, nt)
            kmap_sub = _pack_bgc_kahan_map(_BGC_COMP_SLOTS[i0:i1])
            dispatch_ogcm_fct_zstar_metal(
                q=qt[i0:i1],
                q_comp=ct,
                f_nl_q=None,
                h_u_edge=h_u_edge,
                sx_int=sx_int,
                w_star=w_star,
                h_e=h_e,
                h_old_z=h_old_z,
                h_new_z=h_new_z,
                dz_c_int=dz_c_int,
                inv_dc_edge=inv_dc_edge,
                wet_cf=wet_cf,
                wet_ef=wet_ef,
                wet_int_cf=wet_int_cf,
                wet_int_ef=wet_int_ef,
                c0_i32=c0_i32,
                c1_i32=c1_i32,
                eoc_i32=eoc_i32,
                div_w=div_w,
                w_vor_edge=w_vor_edge,
                active_w=active_w_c,
                q_ref=bgc_ref[i0:i1],
                dt=dt,
                kappa_redi=float(KAPPA_REDI_HORIZ),
                enable_full_redi=bool(enable_full_redi),
                in_place=True,
                kahan_map=kmap_sub,
            )
    else:
        adv_b_fn = maybe_cuda_compile(_ogcm_advect_redi_batch, device=dev)
        qt_adv, dq_adv = adv_b_fn(
            qt, None, None, h_u_edge, sx_int, w_vel, h_e, h_c_safe, h0_new, dh0_eff,
            dz_c_int, inv_dc_edge, wet_cf, wet_ef, wet_int_cf, wet_int_ef,
            c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
            bgc_ref, dt, enable_full_redi,
        )
        qt_k_sub, ct_upd = _kahan_add(qt[k_idx_comp], dq_adv[k_idx_comp], ct)
        if is_persistent:
            qt.copy_(qt_adv)
            qt[k_idx_comp] = qt_k_sub
            ct.copy_(ct_upd)
        else:
            qt = qt_adv.clone()
            qt[k_idx_comp] = qt_k_sub
            ct = ct_upd

    # Ensure NO3 remains non-negative after horizontal FCT+Redi transport before vertical mixing
    if qt.shape[0] > 0:
        _neg_no3 = qt[0] < 0.0
        qt[0].clamp_(min=0.0)
        ct[0].masked_fill_(_neg_no3, 0.0)

    # 2. Strictly Conservative Flux-Increment Implicit Vertical Mixing
    if use_gpu_vdiff:
        # Factor shared tridiagonal ONCE per ocean column across all B tracers (zero temp 3D buffers)
        clamp_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 8) | ((1 << 9) if use_o2 else 0)
        qt, ct = dispatch_ogcm_multi_vdiff_metal(
            q=qt,
            q_comp=ct,
            c_dif=c_dif,
            h_eff=h_eff,
            wet_cf=wet_cf,
            clamp_nonneg_mask=clamp_mask,
            kahan_map=kmap_all,
        )
        if is_persistent:
            qt[8].clamp_(min=1.0e-4).mul_(wet_cf)
            ct[3].mul_(wet_cf)
        else:
            bgc.no3, bgc.no3_comp = qt[0], ct[0]
            bgc.phy = qt[1]
            bgc.phy_c = qt[2]
            bgc.zoo = qt[3]
            bgc.det_n = qt[4]
            bgc.det_c = qt[5]
            bgc.dic, bgc.dic_comp = qt[6], ct[1]
            bgc.alk, bgc.alk_comp = qt[7], ct[2]
            bgc.fe, bgc.fe_comp = torch.clamp(qt[8], min=1.0e-4) * wet_cf, ct[3] * wet_cf
            if use_o2:
                bgc.o2, bgc.o2_comp = qt[9], ct[4]
        del qt, ct
    else:
        if a_t is None or b_t is None or d_t is None:
            z_row_1 = torch.zeros((1, nc), device=dev, dtype=dtype)
            a_t = torch.cat([z_row_1, -c_dif / h_eff[1:]], dim=0)
            d_t = torch.cat([-c_dif / h_eff[:-1], z_row_1], dim=0)
            b_t = 1.0 - a_t - d_t
        z_row = torch.zeros((nt, 1, nc), device=dev, dtype=dtype)
        q_diff = qt[:, 1:] - qt[:, :-1]
        c_dif_b = c_dif.unsqueeze(0)
        h_eff_b = h_eff.unsqueeze(0)
        f_exp = c_dif_b * q_diff
        rhs = (torch.cat([f_exp, z_row], dim=1) - torch.cat([z_row, f_exp], dim=1)) / h_eff_b
        rhs_flat = rhs.permute(1, 0, 2).reshape(nzo, nt * nc)
        a_b = a_t.unsqueeze(1).expand(nzo, nt, nc).reshape(nzo, nt * nc)
        b_b = b_t.unsqueeze(1).expand(nzo, nt, nc).reshape(nzo, nt * nc)
        d_b = d_t.unsqueeze(1).expand(nzo, nt, nc).reshape(nzo, nt * nc)
        dq_imp = solve_tridiagonal_batched(a_b, b_b, d_b, rhs_flat).view(nzo, nt, nc).permute(1, 0, 2)
        f_imp = c_dif_b * (q_diff + (dq_imp[:, 1:] - dq_imp[:, :-1]))
        dq_cons = ((torch.cat([f_imp, z_row], dim=1) - torch.cat([z_row, f_imp], dim=1)) / h_eff_b) * wet_cf.unsqueeze(0)

        qt_k_sub, ct_k = _kahan_add(qt[k_idx_comp], dq_cons[k_idx_comp], ct)
        bgc.no3, bgc.no3_comp = qt_k_sub[0].clone(), ct_k[0].clone()
        bgc.phy = torch.clamp(qt[1] + dq_cons[1], min=0.0) * wet_cf
        bgc.phy_c = torch.clamp(qt[2] + dq_cons[2], min=0.0) * wet_cf
        bgc.zoo = torch.clamp(qt[3] + dq_cons[3], min=0.0) * wet_cf
        bgc.det_n = torch.clamp(qt[4] + dq_cons[4], min=0.0) * wet_cf
        bgc.det_c = torch.clamp(qt[5] + dq_cons[5], min=0.0) * wet_cf
        bgc.dic, bgc.dic_comp = qt_k_sub[1].clone(), ct_k[1].clone()
        bgc.alk, bgc.alk_comp = qt_k_sub[2].clone(), ct_k[2].clone()
        bgc.fe, bgc.fe_comp = torch.clamp(qt_k_sub[3], min=1.0e-4) * wet_cf, ct_k[3] * wet_cf
        if use_o2:
            bgc.o2, bgc.o2_comp = torch.clamp(qt_k_sub[4], min=0.0) * wet_cf, ct_k[4].clone() * wet_cf
        del qt, ct, qt_k_sub, ct_k

    # 2b. Conservative 3D transport & implicit vertical mixing for Theme G microbial loop tracers
    if use_mloop:
        n_ml = len(_BGC_MLOOP_Q_ATTRS)
        qt_ml = torch.stack([getattr(bgc, a) for a in _BGC_MLOOP_Q_ATTRS], dim=0).contiguous()
        ct_ml = torch.stack([getattr(bgc, a) for a in _BGC_MLOOP_C_ATTRS], dim=0).contiguous()
        ml_ref = torch.zeros((n_ml, 1, 1), device=dev, dtype=dtype)
        if use_gpu_fct:
            ml_batch = n_ml if (nc * nzo) <= 3_500_000 else min(n_ml, 4)
            for i0 in range(0, n_ml, ml_batch):
                i1 = min(i0 + ml_batch, n_ml)
                dispatch_ogcm_fct_zstar_metal(
                    q=qt_ml[i0:i1],
                    q_comp=ct_ml[i0:i1],
                    f_nl_q=None,
                    h_u_edge=h_u_edge,
                    sx_int=sx_int,
                    w_star=w_star,
                    h_e=h_e,
                    h_old_z=h_old_z,
                    h_new_z=h_new_z,
                    dz_c_int=dz_c_int,
                    inv_dc_edge=inv_dc_edge,
                    wet_cf=wet_cf,
                    wet_ef=wet_ef,
                    wet_int_cf=wet_int_cf,
                    wet_int_ef=wet_int_ef,
                    c0_i32=c0_i32,
                    c1_i32=c1_i32,
                    eoc_i32=eoc_i32,
                    div_w=div_w,
                    w_vor_edge=w_vor_edge,
                    active_w=active_w_c,
                    q_ref=ml_ref[i0:i1],
                    dt=dt,
                    kappa_redi=float(KAPPA_REDI_HORIZ),
                    enable_full_redi=bool(enable_full_redi),
                    in_place=True,
                    kahan_map=0,
                )
        else:
            adv_ml_fn = maybe_cuda_compile(_ogcm_advect_redi_batch, device=dev)
            qt_ml_adv, dq_ml_adv = adv_ml_fn(
                qt_ml, None, None, h_u_edge, sx_int, w_vel, h_e, h_c_safe, h0_new, dh0_eff,
                dz_c_int, inv_dc_edge, wet_cf, wet_ef, wet_int_cf, wet_int_ef,
                c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
                ml_ref, dt, enable_full_redi,
            )
            qt_ml, ct_ml = _kahan_add(qt_ml, dq_ml_adv, ct_ml)
            del qt_ml_adv
        _neg_ml = qt_ml < 0.0
        qt_ml = torch.clamp(qt_ml, min=0.0) * wet_cf.unsqueeze(0)
        ct_ml = torch.where(_neg_ml, torch.zeros_like(ct_ml), ct_ml) * wet_cf.unsqueeze(0)

        if use_gpu_vdiff:
            qt_ml, ct_ml = dispatch_ogcm_multi_vdiff_metal(
                q=qt_ml,
                q_comp=ct_ml,
                c_dif=c_dif,
                h_eff=h_eff,
                wet_cf=wet_cf,
                clamp_nonneg_mask=(1 << n_ml) - 1,
                kahan_map=0,
            )
        else:
            if a_t is None or b_t is None or d_t is None:
                z_row_1 = torch.zeros((1, nc), device=dev, dtype=dtype)
                a_t = torch.cat([z_row_1, -c_dif / h_eff[1:]], dim=0)
                d_t = torch.cat([-c_dif / h_eff[:-1], z_row_1], dim=0)
                b_t = 1.0 - a_t - d_t
            z_row_ml = torch.zeros((n_ml, 1, nc), device=dev, dtype=dtype)
            q_diff_ml = qt_ml[:, 1:] - qt_ml[:, :-1]
            c_dif_b = c_dif.unsqueeze(0)
            h_eff_b = h_eff.unsqueeze(0)
            f_exp_ml = c_dif_b * q_diff_ml
            rhs_ml = (torch.cat([f_exp_ml, z_row_ml], dim=1) - torch.cat([z_row_ml, f_exp_ml], dim=1)) / h_eff_b
            rhs_ml_flat = rhs_ml.permute(1, 0, 2).reshape(nzo, n_ml * nc)
            a_ml = a_t.unsqueeze(1).expand(nzo, n_ml, nc).reshape(nzo, n_ml * nc)
            b_ml = b_t.unsqueeze(1).expand(nzo, n_ml, nc).reshape(nzo, n_ml * nc)
            d_ml = d_t.unsqueeze(1).expand(nzo, n_ml, nc).reshape(nzo, n_ml * nc)
            dq_ml_imp = solve_tridiagonal_batched(a_ml, b_ml, d_ml, rhs_ml_flat).view(nzo, n_ml, nc).permute(1, 0, 2)
            f_imp_ml = c_dif_b * (q_diff_ml + (dq_ml_imp[:, 1:] - dq_ml_imp[:, :-1]))
            dq_ml_cons = ((torch.cat([f_imp_ml, z_row_ml], dim=1) - torch.cat([z_row_ml, f_imp_ml], dim=1)) / h_eff_b) * wet_cf.unsqueeze(0)
            qt_ml, ct_ml = _kahan_add(qt_ml, dq_ml_cons, ct_ml)
            _neg_ml2 = qt_ml < 0.0
            qt_ml = torch.clamp(qt_ml, min=0.0) * wet_cf.unsqueeze(0)
            ct_ml = torch.where(_neg_ml2, torch.zeros_like(ct_ml), ct_ml) * wet_cf.unsqueeze(0)

        for _mi, (_qa, _ca) in enumerate(zip(_BGC_MLOOP_Q_ATTRS, _BGC_MLOOP_C_ATTRS)):
            setattr(bgc, _qa, qt_ml[_mi].clone())
            setattr(bgc, _ca, ct_ml[_mi].clone())
        del qt_ml, ct_ml

    # 3. FlexPFT Ecosystem Reactions, 3D Fe, Implicit Sinking, O2/OMZ+Diazotrophy, & OMIP/mocsy Air-Sea CO2 Exchange
    k_epc100 = cache.get("k_epc100")
    if k_epc100 is None:
        if getattr(ogcm, "z_w", None) is not None and len(ogcm.z_w) > 1:
            z_bot = ogcm.z_w[1:].detach().cpu().abs()
        else:
            z_bot = torch.cumsum(h_c_safe.max(dim=1).values.detach().cpu(), dim=0)
        k_epc100 = int(torch.argmin((z_bot - 100.0).abs()).item())
        cache["k_epc100"] = k_epc100

    if on_gpu_f32 and 2 <= nzo <= 64 and not use_mloop:
        p_atm_scale = max(float(C.P_REF) / 1.0e5, 1.0e-4)
        co2_gpu = (
            co2_ppmv * p_atm_scale
            if isinstance(co2_ppmv, torch.Tensor)
            else float(co2_ppmv) * p_atm_scale
        )
        (
            bgc.no3, bgc.phy, bgc.phy_c, bgc.zoo, bgc.det_n, bgc.det_c, bgc.dic, bgc.alk, bgc.fe,
            bgc.no3_comp, bgc.dic_comp, bgc.alk_comp, bgc.fe_comp,
            bgc.chl, bgc.npp_c, bgc.c_to_n_phy, bgc.fgco2, bgc.spco2_uatm, bgc.ph_sfc, bgc.intpp, bgc.epc100,
            o2_out, o2_c_out, fgo2_out, denit_out, omz_out, n2fix_out, bgc.omega_calc_bot,
        ) = dispatch_ocean_bgc_column_metal(
            no3=bgc.no3, phy=bgc.phy, phy_c=bgc.phy_c, zoo=bgc.zoo, det_n=bgc.det_n, det_c=bgc.det_c, dic=bgc.dic, alk=bgc.alk,
            fe=bgc.fe, no3_comp=bgc.no3_comp, dic_comp=bgc.dic_comp, alk_comp=bgc.alk_comp, fe_comp=bgc.fe_comp,
            temp_k=ogcm.temp, sal_psu=ogcm.sal, h_c=ogcm.h_c, wet_cf=wet_cf,
            h0_new=h0_new, sw_par_sfc=sw_par_sfc, u10_ocn=u10_ocn, f_seaice=f_seaice,
            co2_ppmv=co2_gpu, dt=float(dt), rho_sw=float(C.RHO_SEAWATER),
            o2=bgc.o2 if use_o2 else None,
            o2_comp=bgc.o2_comp if use_o2 else None,
            k_epc100=k_epc100,
            in_place=True,
            chl=bgc.chl,
        )
        bgc.fe_sfc = bgc.fe[0]
        if use_o2:
            bgc.o2 = o2_out
            bgc.o2_comp = o2_c_out
            bgc.fgo2 = fgo2_out
            bgc.denit_moln_m2s = denit_out
            bgc.omz_col_frac = omz_out
            bgc.n2fix_moln_m2s = n2fix_out
        return

    # Deepest wet cell mask (CPU fallback)
    is_deepest_c = cache.get("is_deepest_c")
    if is_deepest_c is None:
        is_deepest_c = torch.zeros_like(wet_c)
        if wet_c.shape[0] > 1:
            is_deepest_c[:-1] = wet_c[:-1] & (~wet_c[1:])
        is_deepest_c[-1] = wet_c[-1]
        cache["is_deepest_c"] = is_deepest_c

    co2_cpu = co2_ppmv if isinstance(co2_ppmv, torch.Tensor) else float(co2_ppmv)
    if use_mloop:
        (
            bgc.no3, bgc.phy, bgc.phy_c, bgc.zoo, bgc.det_n, bgc.det_c, bgc.dic, bgc.alk, bgc.fe,
            bgc.no3_comp, bgc.dic_comp, bgc.alk_comp, bgc.fe_comp,
            bgc.chl, bgc.npp_c, bgc.c_to_n_phy, bgc.fgco2, bgc.spco2_uatm, bgc.ph_sfc, bgc.intpp, bgc.epc100,
            o2_c_sink_3d, bgc.omega_calc_bot,
            dn_dom_ml, dc_dom_ml, par_3d_ml,
        ) = _bgc_ecosystem_core_impl(
            bgc.no3, bgc.phy, bgc.phy_c, bgc.zoo, bgc.det_n, bgc.det_c, bgc.dic, bgc.alk, bgc.fe,
            bgc.no3_comp, bgc.dic_comp, bgc.alk_comp, bgc.fe_comp,
            ogcm.temp, ogcm.sal, sw_par_sfc, u10_ocn, f_seaice,
            ogcm.h_c, h_c_safe, h0_new, wet_c, wet_cf, is_deepest_c,
            co2_cpu, float(dt), int(k_epc100), bgc.chl,
            route_dom_external=True,
        )
        bgc.fe_sfc = bgc.fe[0]
        if use_o2:
            _step_ocean_o2_omz_column(bgc, ogcm, u10_ocn, f_seaice, h0_new, wet_cf, dt, o2_c_sink_3d=o2_c_sink_3d)
        step_marine_microbial_loop_column(
            bgc=bgc,
            temp_k=ogcm.temp,
            par_3d=par_3d_ml,
            h_eff=h_eff,
            wet_cf=wet_cf,
            dt=float(dt),
            dom_input_c=dc_dom_ml,
            dom_input_n=dn_dom_ml,
            marine_microbe_quasi_steady=bool(marine_microbe_quasi_steady),
        )
        return

    eco_fn = maybe_cuda_compile(_bgc_ecosystem_core, device=dev)
    (
        bgc.no3, bgc.phy, bgc.phy_c, bgc.zoo, bgc.det_n, bgc.det_c, bgc.dic, bgc.alk, bgc.fe,
        bgc.no3_comp, bgc.dic_comp, bgc.alk_comp, bgc.fe_comp,
        bgc.chl, bgc.npp_c, bgc.c_to_n_phy, bgc.fgco2, bgc.spco2_uatm, bgc.ph_sfc, bgc.intpp, bgc.epc100,
        o2_c_sink_3d, bgc.omega_calc_bot,
    ) = eco_fn(
        bgc.no3, bgc.phy, bgc.phy_c, bgc.zoo, bgc.det_n, bgc.det_c, bgc.dic, bgc.alk, bgc.fe,
        bgc.no3_comp, bgc.dic_comp, bgc.alk_comp, bgc.fe_comp,
        ogcm.temp, ogcm.sal, sw_par_sfc, u10_ocn, f_seaice,
        ogcm.h_c, h_c_safe, h0_new, wet_c, wet_cf, is_deepest_c,
        co2_cpu, float(dt), int(k_epc100), bgc.chl,
    )
    bgc.fe_sfc = bgc.fe[0]
    if use_o2:
        _step_ocean_o2_omz_column(bgc, ogcm, u10_ocn, f_seaice, h0_new, wet_cf, dt, o2_c_sink_3d=o2_c_sink_3d)


def sanitize_ocean_bgc_state(ogcm) -> dict[str, int]:
    """Repair legacy outlier BGC cells inherited from older restarts via depth-layer wet median."""
    bgc = getattr(ogcm, "bgc", None)
    if bgc is None:
        return {}
    wet = ogcm.wet_c.detach().to(torch.bool)
    sal = ogcm.sal.detach()
    nzo = int(wet.shape[0])
    counts: dict[str, int] = {}
    specs = (
        ("no3", "no3_comp", 0.0, 65.0, 0.0, 65.0),
        ("dic", "dic_comp", 200.0, 3800.0, 800.0, 3000.0),
        ("alk", "alk_comp", 200.0, 4200.0, 800.0, 3200.0),
        ("fe", "fe_comp", 1.0e-4, 10.0, 1.0e-4, 10.0),
    )
    if getattr(bgc, "o2", None) is not None and getattr(bgc, "o2_comp", None) is not None:
        specs = specs + (("o2", "o2_comp", 0.0, 450.0, 0.0, 450.0),)
    for attr, c_attr, lo_abs, hi_abs, lo_open, hi_open in specs:
        tr = getattr(bgc, attr, None)
        cp = getattr(bgc, c_attr, None)
        if tr is None:
            continue
        tr_cpu = tr.detach().cpu().clone()
        wet_cpu = wet.cpu()
        sal_cpu = sal.cpu()
        open_w = wet_cpu & (sal_cpu > 15.0)
        bad = wet_cpu & ((~torch.isfinite(tr_cpu)) | (tr_cpu < lo_abs) | (tr_cpu > hi_abs) | (open_w & ((tr_cpu < lo_open) | (tr_cpu > hi_open))))
        n_bad = int(bad.sum().item())
        counts[attr] = n_bad
        if n_bad > 0:
            cp_cpu = cp.detach().cpu().clone() if cp is not None else None
            for k in range(nzo):
                bk = bad[k]
                if not bool(bk.any()):
                    continue
                gk = wet_cpu[k] & (~bk) & torch.isfinite(tr_cpu[k])
                med = float(tr_cpu[k, gk].median().item()) if bool(gk.any()) else 0.5 * (lo_open + hi_open)
                tr_cpu[k, bk] = med
                if cp_cpu is not None:
                    cp_cpu[k, bk] = 0.0
            tr.copy_(tr_cpu.to(device=tr.device, dtype=tr.dtype))
            if cp is not None and cp_cpu is not None:
                cp.copy_(cp_cpu.to(device=cp.device, dtype=cp.dtype))
    if getattr(bgc, "fe", None) is not None:
        bgc.fe_sfc = bgc.fe[0]
    return counts


def diagnose_ocean_bgc_metrics(bgc: OceanBGCState, ogcm, mesh) -> dict[str, float]:
    """Compute float64-accumulated global marine BGC metrics (NPP, CO2 uptake, Chl, pH, pCO2, inventories)."""
    area = mesh.area_cell.detach().cpu().to(torch.float64)
    wet0 = ogcm.wet_c[0].detach().cpu()
    area_ocn = torch.where(wet0, area, torch.zeros_like(area))
    a_ocn = float(area_ocn.sum().item())
    if a_ocn <= 0.0:
        return {}

    h_eff = ogcm.h_c.detach().cpu().to(torch.float64).clone()
    eta_64 = ogcm.eta.detach().cpu().to(torch.float64)
    h_col_64 = torch.clamp(h_eff.sum(dim=0), min=1.0)
    scale_z_64 = torch.clamp(1.0 + eta_64 / h_col_64, min=0.5, max=1.5)
    h_eff = torch.where(ogcm.wet_c.detach().cpu() > 0.5, torch.clamp(h_eff * scale_z_64.unsqueeze(0), min=1.0), torch.zeros_like(h_eff))
    vol = h_eff * area.unsqueeze(0)
    v_tot = float(vol.sum().item())

    no3_64 = bgc.no3.detach().cpu().to(torch.float64) + bgc.no3_comp.detach().cpu().to(torch.float64)
    phy_64 = bgc.phy.detach().cpu().to(torch.float64)
    zoo_64 = bgc.zoo.detach().cpu().to(torch.float64)
    det_n64 = bgc.det_n.detach().cpu().to(torch.float64)
    det_c64 = bgc.det_c.detach().cpu().to(torch.float64)
    dic_64 = bgc.dic.detach().cpu().to(torch.float64) + bgc.dic_comp.detach().cpu().to(torch.float64)
    alk_64 = bgc.alk.detach().cpu().to(torch.float64) + bgc.alk_comp.detach().cpu().to(torch.float64)

    # Convert [mol C s^-1] -> [Pg C yr^-1] (12.011 g/mol * 1e-15 Pg/g * seconds/yr)
    mol_s_to_pgc_yr = 12.011 * 1.0e-15 * C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
    intpp_pgc_yr = float((area_ocn * bgc.intpp.detach().cpu().to(torch.float64)).sum().item() * mol_s_to_pgc_yr)
    fgco2_pgc_yr = float((area_ocn * bgc.fgco2.detach().cpu().to(torch.float64)).sum().item() * mol_s_to_pgc_yr)
    epc100_pgc_yr = float((area_ocn * bgc.epc100.detach().cpu().to(torch.float64)).sum().item() * mol_s_to_pgc_yr)

    chl_sfc = float((area_ocn * bgc.chl[0].detach().cpu().to(torch.float64)).sum().item() / a_ocn)
    spco2 = float((area_ocn * bgc.spco2_uatm.detach().cpu().to(torch.float64)).sum().item() / a_ocn)
    ph_sfc = float((area_ocn * bgc.ph_sfc.detach().cpu().to(torch.float64)).sum().item() / a_ocn)

    tot_n_mmol = float((vol * (no3_64 + phy_64 + zoo_64 + det_n64)).sum().item())
    phy_c64 = (
        bgc.phy_c.detach().cpu().to(torch.float64)
        if bgc.phy_c is not None
        else (phy_64 * bgc.c_to_n_phy.detach().cpu().to(torch.float64))
    )
    tot_c_pgc = float(
        (vol * (dic_64 + phy_c64 + zoo_64 * R_CN_ZOO + (1.0 + RAIN_RATIO_CACO3) * det_c64)).sum().item() * 12.011e-18
    )
    tot_dic_pgc = float((vol * dic_64).sum().item() * 12.011e-18)
    tot_alk_meq = float((vol * alk_64).sum().item())

    out = {
        "ocean_npp_pgc_yr": intpp_pgc_yr,
        "ocean_fgco2_pgc_yr": fgco2_pgc_yr,
        "ocean_epc100_pgc_yr": epc100_pgc_yr,
        "ocean_chl_sfc_mg_m3": chl_sfc,
        "ocean_spco2_uatm": spco2,
        "ocean_ph_sfc": ph_sfc,
        "ocean_no3_global_mmol_m3": float((vol * no3_64).sum().item() / max(v_tot, 1.0)),
        "ocean_dic_global_mmol_m3": float((vol * dic_64).sum().item() / max(v_tot, 1.0)),
        "ocean_alk_global_mmol_m3": float((vol * alk_64).sum().item() / max(v_tot, 1.0)),
        "ocean_tot_n_mmol": tot_n_mmol,
        "ocean_tot_c_pgc": tot_c_pgc,
        "ocean_tot_dic_pgc": tot_dic_pgc,
        "ocean_tot_alk_meq": tot_alk_meq,
    }
    if bgc.o2 is not None and bgc.o2_comp is not None:
        o2_64 = bgc.o2.detach().cpu().to(torch.float64) + bgc.o2_comp.detach().cpu().to(torch.float64)
        out["ocean_o2_global_mmol_m3"] = float((vol * o2_64).sum().item() / max(v_tot, 1.0))
        omz_vol = float((vol * (o2_64 < O2_SUBOXIC_MMOL).to(torch.float64)).sum().item())
        out["ocean_omz_vol_pct"] = 100.0 * omz_vol / max(v_tot, 1.0)
        if bgc.denit_moln_m2s is not None:
            den64 = bgc.denit_moln_m2s.detach().cpu().to(torch.float64)
            out["ocean_denit_tgn_yr"] = float((area_ocn * den64).sum().item() * 0.014007 * C.DAYS_PER_YEAR * C.SECONDS_PER_DAY * 1.0e-9)
    return out
