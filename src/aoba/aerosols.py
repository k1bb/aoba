"""Map-Free Natural Aerosols: Sea Salt, Marine DMS Sulfate, and Wildfire Carbonaceous Smoke (BC/OC).

Extends AOBA's prognostic mineral dust (`dust.py`) with 4 fully interactive, map-free natural
aerosol mass mixing ratios `[Nz, N_cells]` [kg kg^-1] (`enable_natural_aerosols = true` by default):

1. **Sea-Salt Aerosol (`q_ss`)** (Jaeglé et al., 2011, *Atmos. Chem. Phys.*, 11, 3137-3157,
   Eq. 4; Gong, 2003):
   - SST-modulated whitecap emission `F_ss ~ (1 - f_ice) * f(SST) * u_10^3.41` over open ocean.
2. **Marine DMS-Derived Sulfate (`q_so4`)** (Kloster et al., 2006, *Biogeosciences*, 3, 29-51;
   Simó & Dachs, 2002; Wanninkhof, 2014 / Orr et al., 2017, Table 1 DMS Schmidt polynomial):
   - Seawater DMS diagnosed from FlexPFT surface chlorophyll (`ogcm.bgc.chl[0]` when active,
     or SST/insolation open-ocean proxy otherwise), transferred via wind-driven air-sea gas
     exchange and oxidized to hygroscopic nss-SO4 (marine stratocumulus CCN feedback!).
3. **Wildfire Black Carbon (`q_bc`) & Organic Carbon (`q_oc`)** (Thonicke et al., 2010,
   *Biogeosciences*, 7, 1991-2011):
   - Directly coupled to autonomous wildfire pyrogenic emission fluxes (`land_carbon.fire_bc_kg_m2s`,
     `land_carbon.fire_oc_kg_m2s`).

All 4 tracers are advected conservatively by host SCVT Zalesak FCT (`fct_advect_scvt_batch`),
subject to unconditionally stable implicit gravitational settling, exponential wet scavenging,
and dry deposition, and diagnose both 550 nm Aerosol Optical Depth (AOD) and hygroscopic CCN
number concentration for 2-moment cloud microphysics.

Optional radionuclide tracers (`enable_radionuclide_tracers`): 222Rn emitted by soils and its decay product 210Pb,
which attaches to submicron aerosol and is removed like sulfate. They test vertical transport and wet removal against
surface and deposition records (Jacob et al., 1997, *J. Geophys. Res.*, 102, 5953-5970). Optional
budget accumulators (`enable_aerosol_budget`) collect emission, dry and wet deposition of every species each step.

AOBA Formulation Reference: Sec. 10.4, Eq. (10.4) (Natural Sea-Salt, DMS Sulfate, Wildfire BC/OC & BVOC SOA).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_elem_metal,
    dispatch_aerosol_bc_aging_arg00_ccn_metal,
    dispatch_aerosol_plume_metal,
    dispatch_aerosol_rainout_metal,
    dispatch_natural_aerosol_4sp_metal,
    get_active_gpu_backend,
)
from aoba.dust import mix_column_implicit_
from aoba.surface import SURF_LAND, SURF_OCEAN

# Sea-salt emission & removal (Jaeglé et al., 2011, Eq. 4)
SEASALT_C0: float = 2.00e-13        # Base mass flux prefactor [kg m^-2 s^-1 (m/s)^-3.41] at synoptic-resolving <=120 km grid
SEASALT_V_SETTLE: float = 0.004    # Effective gravitational settling speed [m s^-1]
SEASALT_V_DRY: float = 0.005       # Surface dry deposition velocity [m s^-1]
SEASALT_WET_SCAV: float = 0.42     # Below-cloud wet scavenging [m^2 kg^-1] (Croft et al., 2010)

# Marine DMS -> SO4 emission & oxidation (Kloster et al., 2006; Orr et al., 2017 Table 1)
DMS_SC_A: float = 2855.7
DMS_SC_B: float = -177.63
DMS_SC_C: float = 6.0438
DMS_SC_D: float = -0.11645
DMS_SC_E: float = 0.00094743
DMS_KW_COEFF: float = 6.97e-7      # Wanninkhof (2014) transfer prefactor [m s^-1 / (m/s)^2]
DMS_TO_SO4_YIELD: float = 0.42     # Effective fraction of oxidized marine DMS yielding nss-SO4 particles (Kloster et al., 2006; Fung et al., 2022) [-]
M_SO4_KG_MOL: float = 0.09606      # Molar mass of SO4^2- [kg mol^-1]
SO4_V_SETTLE: float = 2.0e-5       # Fine-mode sulfate gravitational settling speed (accumulation mode) [m s^-1]
SO4_V_DRY: float = 0.0004          # Sulfate dry deposition velocity [m s^-1]
SO4_WET_SCAV: float = 0.21         # Hygroscopic sulfate wet scavenging [m^2 kg^-1]

# Wildfire BC & OC removal (fine carbonaceous smoke)
BC_V_SETTLE: float = 2.0e-5        # Fine BC/OC gravitational settling speed (accumulation mode) [m s^-1]
BC_V_DRY: float = 0.0010           # BC dry deposition velocity [m s^-1]
OC_V_DRY: float = 0.0005           # OC dry deposition velocity [m s^-1]
BC_WET_SCAV: float = 0.30          # Hydrophobic->aged BC wet scavenging [m^2 kg^-1]
BC_AGE_TAU_DAYS: float = 1.5       # Hydrophobic -> hydrophilic BC coating timescale [d]
BC_AGE_TAU_S: float = BC_AGE_TAU_DAYS * C.SECONDS_PER_DAY  # Hydrophobic -> hydrophilic BC coating timescale (~1.5 d)


def recompute_derived_constants() -> None:
    """Refresh derived aerosol timescales after primary TOML parameter updates."""
    global BC_AGE_TAU_S
    BC_AGE_TAU_S = max(BC_AGE_TAU_DAYS, 0.05) * C.SECONDS_PER_DAY
BC_FIRE_PHIL_INIT: float = 0.20    # Fresh wildfire BC hydrophilic coated fraction [-]
BC_ANTHRO_PHIL_INIT: float = 0.15  # Fresh anthropogenic/fossil BC hydrophilic fraction [-]
BC_INP_SCALE: float = 2.0e6        # BC mixed-phase immersion-freezing INP scaling [kg kg^-1]^-1 (Schill et al., 2020, PNAS)
OC_WET_SCAV: float = 0.29          # Partially hydrophilic OC wet scavenging [m^2 kg^-1]

# In-plume (convective) scavenging ratios: share of a tracer in the updraft that sits in its condensate, for soluble
# accumulation/coarse, insoluble modes, and glaciated ice clouds (Stier et al., 2005, ACP 5, 1125, Table 3)
PLUME_R_SOLUBLE: float = 0.99
PLUME_R_INSOLUBLE: float = 0.40
PLUME_R_ICE: float = 0.10
MAX_AEROSOL_PLUME_SUBSTEPS: int = 32
# In-cloud scavenging (rainout) of layer clouds: first-order loss over the precipitating share of the layer (Giorgi and
# Chameides, 1986; Jacob et al., 2000; Liu et al., 2001; as written in Luo et al., 2019, GMD 12, 3439, Eq. 1-2, 5-6)
RAINOUT_K_MIN_S: float = 1.0e-4      # Minimum conversion rate of cloud water to precipitation [s^-1]
RAINOUT_L_CLOUD: float = 1.5e-3      # Fallback condensed water inside precipitating cloud at 0 C and above (Liu et al., 2001) [kg m^-3]
RAINOUT_L_CLOUD_MODE: str = "prognostic"  # "prognostic" (rho_d*q_cond/f_cld with f_cld cap) | "temperature" (Gultepe et al., 2002 L(T))
RAINOUT_L_MIN: float = 5.0e-4        # Lower bound for prognostic in-cloud water rho_d * q_cond / f_cld [kg m^-3] (Liu et al., 2001; Luo et al., 2019)
RAINOUT_L_MAX: float = 2.0e-3        # Upper bound for prognostic in-cloud water rho_d * q_cond / f_cld [kg m^-3]
RAINOUT_FCLD_MIN: float = 0.05       # Minimum cloud fraction denominator for prognostic L [ - ]
# Its decrease with temperature follows the cloud water in aircraft data, LWC = 5e-5 T^2 + 0.0058 T + 0.1525 g m^-3 with
# T in C (Gultepe et al., 2002, AMS abstract 39083, Eq. 6), relative to 0 C and constant below -35 C.
RAINOUT_L_FIT: tuple[float, float] = (0.0058 / 0.1525, 5.0e-5 / 0.1525)
RAINOUT_L_T_MIN_C: float = -35.0
RAINOUT_T_ICE_K: float = 238.15      # Layer clouds are ice only below -35 C, mixed-phase up to 0 C [K]
# Share of the tracer in cloudy air that sits in the condensate, for liquid, mixed-phase (kept for API compatibility;
# continuous WBF interpolation uses index 0 and index 2) and ice layer clouds (Stier et al., 2005, ACP 5, 1125, Table 3)
RAINOUT_R_ACC_SOLUBLE: tuple[float, float, float] = (0.85, 0.75, 0.10)
RAINOUT_R_COARSE_SOLUBLE: tuple[float, float, float] = (0.99, 0.75, 0.10)
RAINOUT_R_INSOLUBLE: tuple[float, float, float] = (0.40, 0.40, 0.10)
# Below-cloud scavenging coefficients for rain and snow [m^2 kg^-1] (Croft et al., 2009, ACP 9, 4653, Table 1)
WASHOUT_ACC: tuple[float, float] = (1.0e-3, 5.0e-3)
WASHOUT_COARSE: tuple[float, float] = (1.0e-1, 5.0e-3)

# Radionuclide tracers [atoms kg^-1 dry air] (Jacob et al., 1997, as used in Zhang et al., 2021, ACP 21, 1861)
RN222_LAMBDA_S: float = math.log(2.0) / (3.8235 * 86400.0)            # 222Rn decay constant [s^-1]
PB210_LAMBDA_S: float = math.log(2.0) / (22.20 * 365.25 * 86400.0)    # 210Pb decay constant [s^-1]
RN222_EMIS_LAND: float = 1.0e4      # Land 60S-60N: 1 atom cm^-2 s^-1 [atoms m^-2 s^-1]
RN222_EMIS_LOW: float = 50.0        # Oceans, and land at 60-70 degrees: 0.005 atom cm^-2 s^-1 [atoms m^-2 s^-1]
RN222_FROZEN_FACTOR: float = 1.0 / 3.0  # Land emission is cut threefold below 0 C (frozen soil)

# Order of the rows of `budget_acc` [kg m^-2 for aerosols and dust; atoms m^-2 for 222Rn and 210Pb]
AEROSOL_SPECIES: tuple[str, ...] = ("ss", "so4", "bc", "oc")
# SO2 rows [kg SO2 m^-2]: source, deposition, and oxidation to sulfate by OH and in cloud (`enable_so2_tracer`)
SO2_BUDGET_FIELDS: tuple[str, ...] = ("emis_so2", "drydep_so2", "wetdep_so2", "oxgas_so2", "oxaq_so2")
BUDGET_FIELDS: tuple[str, ...] = (
    tuple(f"emis_{sp}" for sp in AEROSOL_SPECIES)
    + tuple(f"drydep_{sp}" for sp in AEROSOL_SPECIES)
    + tuple(f"wetdep_{sp}" for sp in AEROSOL_SPECIES)
    + ("emis_dust", "drydep_dust", "wetdep_dust", "emis_rn222", "drydep_pb210", "wetdep_pb210")
    + SO2_BUDGET_FIELDS
)

# Dry 550 nm Mass Extinction Efficiencies [m^2 kg^-1] (Chin et al., 2002 Table 2; Kinne et al., 2006)
# At typical marine RH = 80%, hygroscopic growth f(RH) raises effective wet MEE to ~3465 (SS), ~7220 (SO4), ~4416 (OC).
MEE_SS_550: float = 1350.0         # Dry sea salt (accumulation + coarse mode mass-weighted, Kinne et al., 2006)
MEE_SO4_550: float = 3800.0        # Dry sulfate (hygroscopic scattering, SSA_dry ~ 0.99)
MEE_BC_550: float = 10000.0        # Black carbon (hydrophobic, strongly absorbing, SSA ~ 0.25)
MEE_OC_550: float = 3200.0         # Dry organic carbon / SOA (moderately hygroscopic, SSA_dry ~ 0.92)

# Hygroscopic optical growth parameters f_i(RH) = min((1 - clamp(RH, 0, 0.95))^(-gamma_i), f_max_i)
# (Kasten, 1969; Tang & Munkelwitz, 1994; Chin et al., 2002 Table 2)
HYGRO_RH_MAX: float = 0.95
HYGRO_GAMMA_SS: float = 0.52       # f_ss(80%) = 2.31, f_ss(90%) = 3.31, cap 4.5
HYGRO_GAMMA_SO4: float = 0.40      # f_so4(80%) = 1.90, f_so4(90%) = 2.51, cap 3.2
HYGRO_GAMMA_BC: float = 0.00       # Hydrophobic fresh/aged BC: f_bc = 1.0
HYGRO_GAMMA_OC: float = 0.20       # f_oc(80%) = 1.38, f_oc(90%) = 1.58, cap 1.9
HYGRO_MAX_SS: float = 4.2
HYGRO_MAX_SO4: float = 3.2
HYGRO_MAX_BC: float = 1.0
HYGRO_MAX_OC: float = 1.9
G_WATER_SW: float = 0.78           # Asymmetry factor of condensed hygroscopic aerosol water [-]

# Wildfire buoyant smoke plume injection height (Freitas et al., 2007; Val Martin et al., 2012)
FIRE_PLUME_IB_MIN_KW_M: float = 10.0
FIRE_PLUME_Z_BASE_M: float = 300.0
FIRE_PLUME_Z_SCALE_M: float = 220.0
FIRE_PLUME_Z_MAX_M: float = 3500.0

# Single-scattering albedo, asymmetry g, & LW absorption [m^2 kg^-1] (Bond & Bergstrom, 2006; Kinne et al., 2006)
SSA_SS_SW: float = 0.99
SSA_SO4_SW: float = 0.99
SSA_BC_SW: float = 0.25
SSA_OC_SW: float = 0.92
G_SS_SW: float = 0.76
G_SO4_SW: float = 0.70
G_BC_SW: float = 0.35
G_OC_SW: float = 0.70
LW_K_ABS_SS: float = 80.0
LW_K_ABS_SO4: float = 120.0
LW_K_ABS_BC: float = 75.0
LW_K_ABS_OC: float = 180.0

# Biogenic VOC (isoprene + monoterpene) -> SOA yield (Guenther et al., 2012 MEGAN; Hallquist et al., 2009)
BVOC_SOA_BASE_KGM2S: float = 2.0e-10  # Pre-industrial biogenic SOA source (~65-75 Tg SOA/yr; AeroCom Phase II, Tsigaridis et al., 2014)
_MEGAN_CO2_ISMAX: float = 1.344
_MEGAN_CO2_H: float = 1.4614
_MEGAN_CO2_CSTAR: float = 585.0
_MEGAN_CO2_REF_PPMV: float = 284.3
_MEGAN_CO2_REF_CI: float = 0.7 * _MEGAN_CO2_REF_PPMV
_MEGAN_CO2_GAMMA_REF: float = _MEGAN_CO2_ISMAX - (
    _MEGAN_CO2_ISMAX * (_MEGAN_CO2_REF_CI ** _MEGAN_CO2_H)
    / (_MEGAN_CO2_CSTAR ** _MEGAN_CO2_H + _MEGAN_CO2_REF_CI ** _MEGAN_CO2_H)
)
_MEGAN_T_OPT_K: float = 312.5
_MEGAN_CT1: float = 95000.0
_MEGAN_CT2: float = 230000.0
_MEGAN_R_GAS: float = 8.314462618
_MEGAN_X_REF: float = (1.0 / _MEGAN_T_OPT_K - 1.0 / 303.15) / _MEGAN_R_GAS
_MEGAN_FT_REF: float = (
    _MEGAN_CT2 * math.exp(_MEGAN_CT1 * _MEGAN_X_REF)
    / (_MEGAN_CT2 - _MEGAN_CT1 * (1.0 - math.exp(_MEGAN_CT2 * _MEGAN_X_REF)))
)


@dataclass
class NaturalAerosolState:
    """Prognostic 3D natural aerosol mass mixing ratios `[Nz, N_cells]` [kg kg^-1] & AOD diagnostics."""

    q_ss: torch.Tensor             # Sea salt [kg kg^-1]
    q_so4: torch.Tensor            # Marine DMS-derived nss-sulfate [kg kg^-1]
    q_bc: torch.Tensor             # Wildfire black carbon [kg kg^-1]
    q_oc: torch.Tensor             # Wildfire organic carbon + biogenic SOA [kg kg^-1]

    # 2D Diagnostics [N_cells]
    aod_ss: torch.Tensor           # 550 nm Sea-salt AOD [-]
    aod_so4: torch.Tensor          # 550 nm Sulfate AOD [-]
    aod_bc: torch.Tensor           # 550 nm Black-carbon AOD [-]
    aod_oc: torch.Tensor           # 550 nm Organic-carbon / SOA AOD [-]
    emis_ss_kgm2s: torch.Tensor    # Sea-salt emission flux [kg m^-2 s^-1]
    emis_so4_kgm2s: torch.Tensor   # DMS-derived SO4 source flux [kg m^-2 s^-1]
    ccn_aero_m3: torch.Tensor      # Lowest-layer hygroscopic CCN proxy from SS + SO4 + OC [m^-3]
    ccn_aero_3d_m3: torch.Tensor | None = None  # 3D hygroscopic CCN proxy [Nz, N_cells] [m^-3]
    inp_bc_3d: torch.Tensor | None = None       # 3D black-carbon INP enhancement factor [Nz, N_cells] [-]
    emis_soa_kgm2s: torch.Tensor | None = None  # Biogenic forest BVOC -> SOA mass flux [kg m^-2 s^-1]
    dep_bc_kgm2s: torch.Tensor | None = None    # Total BC wet+dry deposition flux to surface [kg m^-2 s^-1]
    f_bc_phil: torch.Tensor | None = None       # Hydrophilic aged BC mass fraction [Nz, N_cells] [0..1]
    # Optional MAM4 four-mode two-moment modal aerosol tensors (None when enable_mam4_aerosols=False)
    mam4_num: torch.Tensor | None = None        # [4, Nz, N_cells] mode particle number [# kg_air^-1]
    mam4_q_spec: torch.Tensor | None = None     # [4, 6, Nz, N_cells] species mass mixing ratio [kg kg_air^-1]
    mam4_h2so4_gas: torch.Tensor | None = None  # [Nz, N_cells] gas-phase H2SO4 (SO4-equiv) [kg kg_air^-1]
    mam4_aged_frac: torch.Tensor | None = None  # [Nz, N_cells] Mode-3 -> Mode-0 aged fraction per step [-]
    mam4_inp_dust_3d: torch.Tensor | None = None  # [Nz, N_cells] sulfate-aged dust INP factor [-]
    budget_acc: torch.Tensor | None = None      # Time integrals of the `BUDGET_FIELDS` fluxes since the last read [F, N_cells]
    budget_acc_s: torch.Tensor | None = None    # Time covered by `budget_acc` [s] (0-dim)
    q_rn222: torch.Tensor | None = None         # 222Rn [atoms kg^-1] [Nz, N_cells]
    q_pb210: torch.Tensor | None = None         # 210Pb [atoms kg^-1] [Nz, N_cells]
    q_so2: torch.Tensor | None = None           # SO2 [kg kg^-1] [Nz, N_cells] (None when enable_so2_tracer=False)
    q_h2o2: torch.Tensor | None = None          # H2O2 that limits in-cloud oxidation [kg kg^-1] [Nz, N_cells]


def init_natural_aerosol_state(
    nz: int,
    n_cells: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    enable_mam4_aerosols: bool = False,
) -> NaturalAerosolState:
    """Initialize zero/clean 3D natural aerosol state."""
    z3 = torch.zeros((nz, n_cells), device=device, dtype=dtype)
    z2 = torch.zeros(n_cells, device=device, dtype=dtype)
    state = NaturalAerosolState(
        q_ss=z3.clone(),
        q_so4=z3.clone(),
        q_bc=z3.clone(),
        q_oc=z3.clone(),
        aod_ss=z2.clone(),
        aod_so4=z2.clone(),
        aod_bc=z2.clone(),
        aod_oc=z2.clone(),
        emis_ss_kgm2s=z2.clone(),
        emis_so4_kgm2s=z2.clone(),
        ccn_aero_m3=z2.clone(),
        ccn_aero_3d_m3=z3.clone(),
        inp_bc_3d=z3.clone(),
        emis_soa_kgm2s=z2.clone(),
        dep_bc_kgm2s=z2.clone(),
        f_bc_phil=torch.zeros_like(z3),
    )
    if enable_mam4_aerosols:
        init_mam4_fields(state, nz=nz, n_cells=n_cells, device=device, dtype=dtype)
    return state


def init_aerosol_budget(aero: NaturalAerosolState) -> None:
    """Start the time integrals of the `BUDGET_FIELDS` fluxes at zero."""
    q = aero.q_ss
    aero.budget_acc = torch.zeros((len(BUDGET_FIELDS), int(q.shape[1])), device=q.device, dtype=q.dtype)
    aero.budget_acc_s = torch.zeros((), device=q.device, dtype=q.dtype)


def init_radionuclide_tracers(aero: NaturalAerosolState, lat_cell_rad: torch.Tensor) -> None:
    """Add zero 222Rn and 210Pb fields and the static latitude dependence of the 222Rn source."""
    z3 = torch.zeros_like(aero.q_ss)
    aero.q_rn222 = z3.clone()
    aero.q_pb210 = z3.clone()
    # Compute latitude table in float64 on CPU (MPS lacks float64) then move to target device/dtype
    lat = torch.abs(torch.rad2deg(lat_cell_rad.detach().to(device="cpu", dtype=torch.float64)))
    # Source [atoms m^-2 s^-1]: land full to 60 degrees and low to 70; oceans low to 70; none poleward (Jacob et al., 1997)
    land = torch.where(lat <= 60.0, RN222_EMIS_LAND, torch.where(lat <= 70.0, RN222_EMIS_LOW, 0.0))
    ocean = torch.where(lat <= 70.0, RN222_EMIS_LOW, 0.0)
    aero._rn_src_land = land.to(device=z3.device, dtype=z3.dtype)
    aero._rn_src_ocean = ocean.to(device=z3.device, dtype=z3.dtype)


def read_budget_means(aero: NaturalAerosolState) -> dict[str, torch.Tensor]:
    """Mean fluxes since the last call (`BUDGET_FIELDS` per second), then restart the accumulation."""
    if aero.budget_acc is None or aero.budget_acc_s is None:
        return {}
    inv = 1.0 / torch.clamp(aero.budget_acc_s, min=1.0e-6)
    out = {k: aero.budget_acc[i] * inv for i, k in enumerate(BUDGET_FIELDS)}
    aero.budget_acc.zero_()
    aero.budget_acc_s.zero_()
    return out


_ARG00_MODE_CONSTS_CACHE: dict[tuple[str, int, bool, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_arg00_mode_consts(dev: torch.device, dtype: torch.dtype, has_dust: bool, ndim: int):
    from aoba.runtime import resolve_device_index

    key = (dev.type, resolve_device_index(dev), bool(has_dust), ndim)
    hit = _ARG00_MODE_CONSTS_CACHE.get(key)
    if hit is not None:
        return hit
    # (kappa, r_g [m], sigma_g, rho_p [kg m^-3]): bimodal sea spray (film + jet), sulfate, organic carbon, black carbon
    specs = [
        (1.10, 0.95e-7, 1.6, 2165.0),
        (1.10, 7.5e-7, 2.0, 2165.0),
        (0.65, 8.5e-8, 1.8, 1770.0),
        (0.10, 8.5e-8, 1.8, 1400.0),
        (0.10, 4.0e-8, 1.8, 1800.0),
    ]
    if has_dust:
        specs.append((0.03, 3.5e-7, 2.0, 2650.0))
    import math
    sqrt2_3 = 3.0 / math.sqrt(2.0)
    m_part_inv = []
    sm_coef = []
    f1_l = []
    f2_l = []
    inv_sig_den = []
    for kappa, rg, sig, rho_p in specs:
        ln_s = math.log(sig)
        mp = (4.0 / 3.0) * math.pi * rho_p * (rg ** 3) * math.exp(4.5 * ln_s * ln_s)
        m_part_inv.append(1.0 / mp)
        sm_coef.append((2.0 / math.sqrt(kappa)) * ((1.0 / (3.0 * rg)) ** 1.5))
        f1_l.append(0.5 * math.exp(2.5 * ln_s * ln_s))
        f2_l.append(1.0 + 0.25 * ln_s)
        inv_sig_den.append(1.0 / (sqrt2_3 * ln_s))
    view_sh = (len(specs),) + (1,) * ndim
    out = (
        torch.tensor(m_part_inv, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(sm_coef, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(f1_l, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(f2_l, device=dev, dtype=dtype).view(view_sh),
        torch.tensor(inv_sig_den, device=dev, dtype=dtype).view(view_sh),
    )
    _ARG00_MODE_CONSTS_CACHE[key] = out
    return out


def _compute_arg00_ccn_core(
    rho_d: torch.Tensor,
    q_stack: torch.Tensor,  # [M_modes, ...]
    f_phil: torch.Tensor,
    t_c: torch.Tensor,
    p_c: torch.Tensor,
    w_t: torch.Tensor,
    m_part_inv: torch.Tensor,
    sm_coef: torch.Tensor,
    f1_v: torch.Tensor,
    f2_v: torch.Tensor,
    inv_sig_den: torch.Tensor,
    max_ccn_m3: float,
) -> torch.Tensor:
    import math

    rho_a = torch.clamp(rho_d, min=0.02)
    tc_c = t_c - float(C.T_FREEZE)
    es = 611.2 * torch.exp(torch.clamp(17.67 * tc_c / torch.clamp(t_c - 29.65, min=20.0), min=-30.0, max=10.0))
    r_v = float(C.R_D / C.EPS_WATER)
    rho_w = 1000.0
    a_kel = (2.0 * 0.075) / (rho_w * r_v * t_c)
    dv = 2.11e-5 * torch.pow(t_c / float(C.T_FREEZE), 1.94) * (101325.0 / p_c)
    ka = 2.4e-2 + 7.5e-5 * tc_c
    g_grow = 1.0 / (
        (rho_w * r_v * t_c) / torch.clamp(es * dv, min=1.0e-12)
        + (float(C.L_V0) * rho_w / (ka * t_c)) * ((float(C.L_V0) / (r_v * t_c)) - 1.0)
    )
    alpha_w = torch.clamp(
        (float(C.GRAVITY) * float(C.L_V0) / (float(C.CP_D) * r_v * t_c * t_c) - float(C.GRAVITY) / (float(C.R_D) * t_c))
        * w_t,
        min=1.0e-8,
    )
    gamma_arg = (
        (p_c / torch.clamp(float(C.EPS_WATER) * es, min=1.0e-6))
        + (float(C.L_V0) ** 2) / (float(C.CP_D) * r_v * t_c * t_c)
    ) / rho_a

    aw_over_g = alpha_w / torch.clamp(g_grow, min=1.0e-15)
    zeta = (2.0 / 3.0) * a_kel * torch.sqrt(aw_over_g)
    eta_num = torch.pow(aw_over_g, 1.5) / (2.0 * math.pi * rho_w * gamma_arg)

    # Apply hydrophilic BC scaling on index 3 cleanly without branching inside mode tensor
    q_pos = torch.clamp(q_stack, min=0.0)
    mass_c = rho_d.unsqueeze(0) * q_pos
    n_i = mass_c * m_part_inv
    # Scale mode 3 (BC) by f_phil at computation step: equivalent since linearity in q_bc
    # Wait: f_phil applied before calling _compute_arg00_ccn_core via q_bc * f_phil!
    sm_i = sm_coef * torch.pow(a_kel, 1.5).unsqueeze(0)
    sm_sq = torch.clamp(sm_i * sm_i, min=1.0e-12)
    eta_i = eta_num.unsqueeze(0) / torch.clamp(n_i, min=1.0e-3)
    zeta_u = zeta.unsqueeze(0)
    term_i = (f1_v * torch.pow(zeta_u / eta_i, 1.5) + f2_v * torch.pow(sm_sq / (eta_i + 3.0 * zeta_u), 0.75)) / sm_sq
    active_m = n_i > 1.0
    inv_smax2 = torch.where(active_m, term_i, 0.0).sum(dim=0)

    has_any = inv_smax2 > 1.0e-6
    s_max = torch.where(has_any, torch.rsqrt(torch.clamp(inv_smax2, min=1.0e-6)), 1.0e-6)
    u_i = torch.log(torch.clamp(sm_i / torch.clamp(s_max.unsqueeze(0), min=1.0e-8), min=1.0e-4, max=1.0e4)) * inv_sig_den
    frac_i = 0.5 * torch.erfc(u_i)
    n_act = torch.where(has_any.unsqueeze(0) & active_m, n_i * frac_i, 0.0).sum(dim=0)
    return torch.clamp(n_act, min=0.0, max=max_ccn_m3)


def compute_arg00_ccn_m3(
    rho_d: torch.Tensor,
    q_ss: torch.Tensor,
    q_so4: torch.Tensor,
    q_bc: torch.Tensor,
    q_oc: torch.Tensor,
    f_bc_phil: torch.Tensor | None = None,
    q_dust: torch.Tensor | None = None,
    temp_3d: torch.Tensor | None = None,
    pres_3d: torch.Tensor | None = None,
    w_eff: float | torch.Tensor = 0.4,
    max_ccn_m3: float = 5.0e9,
) -> torch.Tensor:
    """Compute multimodal CCN activation concentration [m^-3] via Abdul-Razzak & Ghan (2000).

    Solves vapor-competition maximum supersaturation S_max across sea salt, sulfate,
    organic carbon/SOA, aged hydrophilic black carbon, and optional mineral dust modes.
    AOBA Formulation Sec. 10.4.
    """
    from aoba.runtime import maybe_cuda_compile

    t_c = torch.clamp(temp_3d, min=200.0, max=340.0) if temp_3d is not None else torch.full_like(rho_d, 285.0)
    p_c = (
        torch.clamp(pres_3d, min=5000.0, max=120000.0)
        if pres_3d is not None
        else torch.clamp(rho_d * float(C.R_D) * t_c, min=5000.0, max=120000.0)
    )
    w_t = torch.clamp(w_eff, min=0.05, max=20.0) if isinstance(w_eff, torch.Tensor) else torch.full_like(rho_d, max(float(w_eff), 0.05))
    f_phil = torch.clamp(f_bc_phil, 0.0, 1.0) if f_bc_phil is not None else 0.5
    q_ss_pos = torch.clamp(q_ss, min=0.0)
    q_bc_eff = torch.clamp(q_bc, min=0.0) * f_phil
    # Bimodal sea-spray partitioning (Quinn et al., 2017; Grythe et al., 2014): 0.10% film-drop accumulation + 99.90% coarse jet-drop
    q_list = [0.0010 * q_ss_pos, 0.9990 * q_ss_pos, q_so4, q_oc, q_bc_eff]
    has_dust = q_dust is not None
    if q_dust is not None:
        q_list.append(q_dust)
    q_stack = torch.stack(q_list, dim=0)
    m_part_inv, sm_coef, f1_v, f2_v, inv_sig_den = _get_arg00_mode_consts(
        rho_d.device, rho_d.dtype, has_dust, rho_d.ndim
    )
    fn = maybe_cuda_compile(_compute_arg00_ccn_core, device=rho_d.device)
    return fn(
        rho_d, q_stack, rho_d, t_c, p_c, w_t,
        m_part_inv, sm_coef, f1_v, f2_v, inv_sig_den, float(max_ccn_m3),
    )


def compute_bvoc_soa_emission(
    surf_type: torch.Tensor,
    lai_cell: torch.Tensor,
    t_canopy_k: torch.Tensor,
    sw_par_wm2: torch.Tensor,
    co2_ppmv: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Map-free biogenic terpene/isoprene -> SOA mass source (Guenther et al., 2012 MEGAN2.1; Hallquist et al., 2009)."""
    from aoba.surface import SURF_LAND

    is_land = (surf_type == SURF_LAND).to(lai_cell.dtype)
    f_canopy = 1.0 - torch.exp(-0.5 * torch.clamp(lai_cell, min=0.0))
    # MEGAN2.1 enzymatic temperature activity curve (Guenther et al., 2012, GMD 5, 1471-1492, Eqs. 8-9; AOBA Eq. 10.4),
    # normalized to 1.0 at 303.15 K (30 C), peaking near 39.35 C (1.896) and declining above 40 C.
    t_k_cl = torch.clamp(t_canopy_k, min=253.15, max=328.15)
    t_c = t_k_cl - 273.15
    x_t = (1.0 / _MEGAN_T_OPT_K - 1.0 / t_k_cl) / _MEGAN_R_GAS
    f_megan = (
        _MEGAN_CT2 * torch.exp(torch.clamp(_MEGAN_CT1 * x_t, min=-30.0, max=20.0))
    ) / torch.clamp(
        _MEGAN_CT2 - _MEGAN_CT1 * (1.0 - torch.exp(torch.clamp(_MEGAN_CT2 * x_t, min=-30.0, max=20.0))),
        min=1.0e-3,
    )
    f_temp = torch.maximum(
        f_megan / _MEGAN_FT_REF,
        0.18 * torch.sigmoid((t_c - 2.0) / 4.0),
    )
    # MEGAN2.1 CO2 isoprene inhibition (Guenther et al., 2012, GMD 5, 1471-1492, Eqs. 12-13; AOBA Eq. 10.4),
    # normalized to 1.0 at pre-industrial 284.3 ppmv and applied strictly to the light-dependent isoprene share.
    if co2_ppmv is None:
        gamma_co2_norm: float | torch.Tensor = 1.0
    elif isinstance(co2_ppmv, torch.Tensor):
        c_i = 0.7 * torch.clamp(co2_ppmv.to(device=lai_cell.device, dtype=lai_cell.dtype), min=10.0)
        ci_h = torch.pow(c_i, _MEGAN_CO2_H)
        cstar_h = _MEGAN_CO2_CSTAR ** _MEGAN_CO2_H
        gamma_co2_norm = (
            _MEGAN_CO2_ISMAX - (_MEGAN_CO2_ISMAX * ci_h) / (cstar_h + ci_h)
        ) / _MEGAN_CO2_GAMMA_REF
    else:
        c_i_f = 0.7 * max(float(co2_ppmv), 10.0)
        ci_h_f = c_i_f ** _MEGAN_CO2_H
        cstar_h_f = _MEGAN_CO2_CSTAR ** _MEGAN_CO2_H
        gamma_co2_norm = (
            _MEGAN_CO2_ISMAX - (_MEGAN_CO2_ISMAX * ci_h_f) / (cstar_h_f + ci_h_f)
        ) / _MEGAN_CO2_GAMMA_REF
    # Light-dependent (isoprene, CO2-inhibited) + dark-pool (monoterpene, CO2-insensitive) blend
    par_pos = torch.clamp(sw_par_wm2, min=0.0)
    f_light = 0.35 + 0.65 * (par_pos / (par_pos + 120.0)) * gamma_co2_norm
    return is_land * BVOC_SOA_BASE_KGM2S * f_canopy * f_temp * f_light


# AOBA Formulation Eq. (10.4a)
def compute_hygroscopic_growth(
    rh_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute hygroscopic optical growth factors `f_i(RH)` for `(SS, SO4, BC, OC)` (Chin et al., 2002)."""
    one_minus_rh = torch.clamp(1.0 - torch.clamp(rh_3d, min=0.0, max=HYGRO_RH_MAX), min=1.0 - HYGRO_RH_MAX)
    f_ss = torch.clamp(torch.pow(one_minus_rh, -HYGRO_GAMMA_SS), min=1.0, max=HYGRO_MAX_SS)
    f_so4 = torch.clamp(torch.pow(one_minus_rh, -HYGRO_GAMMA_SO4), min=1.0, max=HYGRO_MAX_SO4)
    f_bc = torch.ones_like(one_minus_rh)
    f_oc = torch.clamp(torch.pow(one_minus_rh, -HYGRO_GAMMA_OC), min=1.0, max=HYGRO_MAX_OC)
    return f_ss, f_so4, f_bc, f_oc


# AOBA Formulation Eq. (10.4b)
def compute_fire_plume_top_m(fire_intensity_kw_m: torch.Tensor) -> torch.Tensor:
    """Compute wildfire buoyant smoke plume injection top height [m] from Byram intensity I_B [kW m^-1].

    Follows Freitas et al. (2007) and Val Martin et al. (2012): weak surface fires (`I_B <= 10 kW m^-1`)
    inject into the surface layer (`z_plume = 0`), while vigorous savanna and crown fires loft smoke
    across `[0, z_plume]` up to `3500 m` into the lower free troposphere.
    """
    ib = torch.clamp(fire_intensity_kw_m, min=0.0)
    z_raw = FIRE_PLUME_Z_BASE_M + FIRE_PLUME_Z_SCALE_M * torch.sqrt(ib / 100.0)
    return torch.where(
        ib > FIRE_PLUME_IB_MIN_KW_M,
        torch.clamp(z_raw, min=FIRE_PLUME_Z_BASE_M, max=FIRE_PLUME_Z_MAX_M),
        torch.zeros_like(ib),
    )


def compute_aerosol_radiative_optics(
    aero: NaturalAerosolState,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    rh_3d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3D `[Nz, N_cells]` RH-dependent SW extinction, scattering, asymmetry*scat, & LW absorption."""
    dm = torch.clamp(rho_d * dz_c, min=0.0)
    q_ss = torch.clamp(aero.q_ss, min=0.0)
    q_so4 = torch.clamp(aero.q_so4, min=0.0)
    q_bc = torch.clamp(aero.q_bc, min=0.0)
    q_oc = torch.clamp(aero.q_oc, min=0.0)

    t_ss_dry = dm * (MEE_SS_550 * q_ss)
    t_so4_dry = dm * (MEE_SO4_550 * q_so4)
    t_bc = dm * (MEE_BC_550 * q_bc)
    t_oc_dry = dm * (MEE_OC_550 * q_oc)

    if rh_3d is not None:
        f_ss, f_so4, _, f_oc = compute_hygroscopic_growth(rh_3d)
        t_ss = t_ss_dry * f_ss
        t_so4 = t_so4_dry * f_so4
        t_oc = t_oc_dry * f_oc
    else:
        t_ss = t_ss_dry
        t_so4 = t_so4_dry
        t_oc = t_oc_dry

    # Water uptake adds pure scattering (omega_water = 1.0, g_water = 0.78), keeping dry absorption invariant
    scat_ss = t_ss - (1.0 - SSA_SS_SW) * t_ss_dry
    scat_so4 = t_so4 - (1.0 - SSA_SO4_SW) * t_so4_dry
    scat_bc = SSA_BC_SW * t_bc
    scat_oc = t_oc - (1.0 - SSA_OC_SW) * t_oc_dry

    tau_sw = t_ss + t_so4 + t_bc + t_oc
    scat_sw = scat_ss + scat_so4 + scat_bc + scat_oc
    asym_sw = (
        G_SS_SW * SSA_SS_SW * t_ss_dry + G_WATER_SW * (t_ss - t_ss_dry)
        + G_SO4_SW * SSA_SO4_SW * t_so4_dry + G_WATER_SW * (t_so4 - t_so4_dry)
        + G_BC_SW * scat_bc
        + G_OC_SW * SSA_OC_SW * t_oc_dry + G_WATER_SW * (t_oc - t_oc_dry)
    )
    tau_lw = dm * (
        LW_K_ABS_SS * q_ss
        + LW_K_ABS_SO4 * q_so4
        + LW_K_ABS_BC * q_bc
        + LW_K_ABS_OC * q_oc
    )
    return tau_sw, scat_sw, asym_sw, tau_lw


def compute_seasalt_and_dms_emissions(
    surf_type: torch.Tensor,
    sst_k: torch.Tensor,
    u10_ms: torch.Tensor,
    f_seaice: torch.Tensor,
    chl_sfc_mg_m3: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute map-free sea-salt (Jaeglé et al., 2011) & marine DMS->SO4 (Kloster et al., 2006) fluxes."""
    import math as _math

    is_ocn = (surf_type == SURF_OCEAN).to(sst_k.dtype)
    open_ocn = is_ocn * (1.0 - torch.clamp(f_seaice, 0.0, 1.0))
    tc = torch.clamp(sst_k - 273.15, min=-2.0, max=35.0)
    # Resolution-aware unresolved synoptic wind gustiness for sea-salt (Ridley et al., 2012, ACP, 12, 8185)
    n_c = int(sst_k.numel()) if sst_k.ndim == 1 else 0
    dx_host_km = _math.sqrt(4.0 * _math.pi * (6371.0 ** 2) / float(n_c)) if n_c >= 162 else 112.0
    u_gust_syn = _math.sqrt(1.44 + (3.6 * _math.log1p(max(dx_host_km - 120.0, 0.0) / 120.0)) ** 2)
    u_safe = torch.clamp(torch.hypot(u10_ms, torch.full_like(u10_ms, u_gust_syn)), min=0.0, max=40.0)
    u_dms = torch.clamp(torch.hypot(u10_ms, torch.full_like(u10_ms, 1.2)), min=0.0, max=40.0)

    # 1. Jaeglé et al. (2011, Eq. 4) SST-dependent sea-salt source [kg m^-2 s^-1], clamped at validity ceiling 30 C
    tc_ss = torch.clamp(tc, min=-2.0, max=30.0)
    f_sst = torch.clamp(0.3 + tc_ss * (0.1 + tc_ss * (-0.0076 + 0.00021 * tc_ss)), min=0.1, max=4.0)
    emis_ss = open_ocn * SEASALT_C0 * f_sst * torch.pow(u_safe + 1.0e-4, 3.41)

    # 2. Marine DMS concentration [nmol L^-1 = umol m^-3] -> Wanninkhof/Kloster air-sea flux -> SO4
    dms_cold = 3.8 * torch.exp(-((tc - 2.0) / 8.0) ** 2)
    if chl_sfc_mg_m3 is not None:
        # Simó & Dachs (2002) biological DMS scaling from FlexPFT Chl + subpolar/polar biogenic boost
        dms_nm = torch.clamp(1.6 + 3.4 * torch.log1p(torch.clamp(chl_sfc_mg_m3, min=0.0)) + dms_cold, min=0.6, max=13.5)
    else:
        # Map-free open-ocean baseline DMS (~3.0 nM warm subtropics, ~7.8 nM productive mid/high-lat)
        dms_nm = 2.4 + 1.8 * torch.exp(-((tc - 10.0) / 12.0) ** 2) + dms_cold

    sc_dms = DMS_SC_A + tc * (DMS_SC_B + tc * (DMS_SC_C + tc * (DMS_SC_D + tc * DMS_SC_E)))
    kw_dms = DMS_KW_COEFF * (u_dms * u_dms) * torch.sqrt(660.0 / torch.clamp(sc_dms, min=50.0))
    # DMS_w [umol m^-3] * 1e-6 [mol/umol] * kw [m/s] * yield * M_SO4 [kg/mol] -> [kg SO4 m^-2 s^-1]
    emis_so4 = open_ocn * (dms_nm * 1.0e-6) * kw_dms * DMS_TO_SO4_YIELD * M_SO4_KG_MOL
    return emis_ss, emis_so4


def _aerosol_pbl_exchange(
    rho_d: torch.Tensor, dz_c: torch.Tensor, u_star_cell: torch.Tensor, dt: float, h_pbl: float = 1200.0
) -> list[torch.Tensor]:
    """Exchange `dt rho K_z / dz` [kg m^-2] over every interface below `h_pbl`, whatever the layer thickness."""
    nz = rho_d.shape[0]
    u_st = torch.clamp(u_star_cell, min=0.05)
    exch: list[torch.Tensor] = []
    z_lo = 0.5 * dz_c[0]
    for k in range(nz - 1):
        z_up = z_lo + 0.5 * (dz_c[k] + dz_c[k + 1])
        z_int = 0.5 * (z_lo + z_up)
        z_lo = z_up
        if z_int.device.type == "cpu" and bool((z_int >= h_pbl).all()):
            break
        k_z = 0.4 * u_st * z_int * torch.clamp(1.0 - z_int / h_pbl, min=0.0) ** 2
        rho_int = 0.5 * (rho_d[k] + rho_d[k + 1])
        exch.append((dt * rho_int * k_z) / torch.clamp(0.5 * (dz_c[k] + dz_c[k + 1]), min=10.0))
    return exch


def _aerosol_wash_factor(
    dz_c: torch.Tensor, precip_rate: torch.Tensor, alpha_wet: float | torch.Tensor, dt: float
) -> torch.Tensor:
    """Fraction `[Nz, N]` left by precipitation-flux-weighted wet scavenging below 14 km (as in the fused kernel)."""
    z_rel_k = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
    u_z = torch.clamp(z_rel_k / 14000.0, min=0.0, max=1.0)
    w_wash = torch.where(z_rel_k < 14000.0, torch.exp(-4.0 * u_z * u_z) * (1.0 - u_z), torch.zeros_like(u_z))
    rate = alpha_wet * torch.clamp(precip_rate, min=0.0)
    return torch.exp(-torch.clamp(rate.unsqueeze(0) * w_wash * dt, max=20.0))


def _settle_dry_column(
    q: torch.Tensor, m_k: torch.Tensor, rho_d: torch.Tensor, v_settle: float, v_dry: float, dt: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-down implicit settling with dry deposition at the surface; returns `(q, flux to the surface [per m^2 s])`."""
    nz = q.shape[0]
    flux_above = torch.zeros_like(q[0])
    out_layers: list[torch.Tensor] = [torch.empty(0)] * nz
    for k in range(nz - 1, -1, -1):
        v_bot = (v_settle + v_dry) if k == 0 else v_settle
        sink = dt * rho_d[k] * v_bot
        q_k = (m_k[k] * q[k] + dt * flux_above) / (m_k[k] + sink)
        flux_above = rho_d[k] * v_bot * q_k
        out_layers[k] = q_k
    return torch.stack(out_layers, dim=0), flux_above


def _step_single_aerosol_column(
    q: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    emis_sfc: torch.Tensor,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    v_settle: float,
    v_dry: float,
    alpha_wet: float,
    dt: float,
    plume_top_m: torch.Tensor | None = None,
    fire_frac: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly positive implicit emission (surface + buoyant fire plume) + PBL mixing + settling + wet scavenging."""
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-5)
    q_cur = torch.clamp(q, min=0.0).clone()
    emis_pos = torch.clamp(emis_sfc, min=0.0)

    # 1. Inject surface emission into k = 0 and buoyant wildfire plume uniformly across [0, z_plume]
    if plume_top_m is not None:
        zp = torch.clamp(plume_top_m, min=0.0)
        f_loft = torch.clamp(fire_frac, 0.0, 1.0) if fire_frac is not None else torch.ones_like(zp)
        has_plume = (zp > 0.0) & (f_loft > 0.0)
        emis_loft = torch.where(has_plume, emis_pos * f_loft, torch.zeros_like(emis_pos))
        emis_grd = emis_pos - emis_loft
        q_cur[0] = q_cur[0] + (dt * emis_grd) / m_k[0]
        z_top_k = torch.cumsum(dz_c, dim=0)
        z_bot_k = z_top_k - dz_c
        zp_2d = zp.unsqueeze(0)
        z_cov = torch.clamp(torch.minimum(zp_2d, z_top_k[-1:]), min=1.0)
        dz_ov = torch.clamp(torch.minimum(z_top_k, zp_2d) - z_bot_k, min=0.0)
        q_cur = q_cur + (dt * emis_loft.unsqueeze(0) * (dz_ov / z_cov)) / m_k
    else:
        q_cur[0] = q_cur[0] + (dt * emis_pos) / m_k[0]

    # 2. Implicit PBL turbulent mixing over every interface below 1.2 km, whatever the layer thickness
    mix_column_implicit_(q_cur, m_k, _aerosol_pbl_exchange(rho_d, dz_c, u_star_cell, dt))

    # 3. Top-down implicit gravitational settling + surface dry deposition (unconditionally stable)
    q_post, _ = _settle_dry_column(q_cur, m_k, rho_d, v_settle, v_dry, dt)

    # 4. Precipitation-flux-weighted wet scavenging restricted to tropospheric column (< 14 km)
    q_post = q_post * _aerosol_wash_factor(dz_c, precip_rate, alpha_wet, dt)
    return torch.clamp(q_post, min=0.0, max=1.0e-3)


def _aerosol_deposition(
    q_pre: torch.Tensor,
    q_post: torch.Tensor,
    m_k: torch.Tensor,
    rho_0: torch.Tensor,
    wash_0: torch.Tensor,
    v_bot_0: float,
    emis: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dry and wet deposition `[N]` of one column step from its start and end states.

    The dry flux is the implicit surface flux, from the lowest layer before its washout. Wet removal is the rest of the
    column loss, summed layer by layer so float32 round-off does not swamp it.
    """
    loss = ((m_k * (q_pre - q_post)).sum(dim=0) + dt * torch.clamp(emis, min=0.0)) / dt
    dry = rho_0 * v_bot_0 * q_post[0] / torch.clamp(wash_0, min=1.0e-20)
    dry = torch.clamp(torch.minimum(dry, loss), min=0.0)
    return dry, torch.clamp(loss - dry, min=0.0)


def step_radionuclides_column(
    aero: NaturalAerosolState,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    f_seaice: torch.Tensor,
    t_air_sfc: torch.Tensor | None,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    dt: float,
    water_flux: torch.Tensor | None = None,
    rainout_flux: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance 222Rn and 210Pb one step; returns `(222Rn emission, 210Pb dry, 210Pb wet deposition)` [atoms m^-2 s^-1].

    With `water_flux` both also ride the convective plume (`aerosol_plume_transport`): 222Rn as an insoluble gas, 210Pb
    with the soluble scavenging ratio. `rainout_flux` replaces the bulk washout of 210Pb with `aerosol_rainout`.

    222Rn: soil source (Jacob et al., 1997), PBL mixing and decay. 210Pb: the decayed 222Rn, PBL mixing, then sulfate's
    settling, dry deposition and wet scavenging, so it tests the removal applied to submicron aerosol.
    """
    assert aero.q_rn222 is not None and aero.q_pb210 is not None
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-5)
    frozen = (t_air_sfc < C.T_FREEZE) if t_air_sfc is not None else torch.zeros_like(surf_type, dtype=torch.bool)
    src_land = aero._rn_src_land * torch.where(frozen, RN222_FROZEN_FACTOR, 1.0)
    src_ocean = aero._rn_src_ocean * (1.0 - torch.clamp(f_seaice, 0.0, 1.0))
    emis = torch.where(
        surf_type == SURF_LAND, src_land, torch.where(surf_type == SURF_OCEAN, src_ocean, torch.zeros_like(src_land))
    ).to(rho_d.dtype)
    exch = _aerosol_pbl_exchange(rho_d, dz_c, u_star_cell, dt)

    q_rn = torch.clamp(aero.q_rn222, min=0.0).clone()
    q_rn[0] = q_rn[0] + dt * emis / m_k[0]
    mix_column_implicit_(q_rn, m_k, exch)
    f_rn_loss = -math.expm1(-RN222_LAMBDA_S * float(dt))
    f_rn = math.exp(-RN222_LAMBDA_S * float(dt))
    q_pb = torch.clamp(aero.q_pb210, min=0.0) + q_rn * f_rn_loss
    aero.q_rn222 = q_rn * f_rn

    mix_column_implicit_(q_pb, m_k, exch)
    q_pb, dry = _settle_dry_column(q_pb, m_k, rho_d, SO4_V_SETTLE, SO4_V_DRY, dt)
    wet = torch.zeros_like(emis)
    if water_flux is not None:
        r_pl = torch.stack([torch.zeros_like(emis), torch.full_like(emis, PLUME_R_SOLUBLE)], dim=0)
        q2, wet2 = aerosol_plume_transport(torch.stack([aero.q_rn222, q_pb], dim=0), rho_d, dz_c, water_flux, r_pl)
        aero.q_rn222, q_pb = q2[0], q2[1]
        wet = wet + wet2[1] / dt
    if rainout_flux is not None:
        r_ph = torch.stack([torch.full_like(q_pb[:1], r) for r in RAINOUT_R_ACC_SOLUBLE], dim=0)
        c_w = torch.stack([torch.full_like(q_pb[0, :1], c) for c in WASHOUT_ACC], dim=0)
        q1, wet1 = aerosol_rainout(q_pb.unsqueeze(0), rho_d, dz_c, rainout_flux, r_ph, c_w, dt)
        q_pb = q1[0]
        wet = wet + wet1[0] / dt
    else:
        z_rel_k = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
        u_z = torch.clamp(z_rel_k / 14000.0, min=0.0, max=1.0)
        w_wash = torch.where(z_rel_k < 14000.0, torch.exp(-4.0 * u_z * u_z) * (1.0 - u_z), torch.zeros_like(u_z))
        wash_arg = torch.clamp((SO4_WET_SCAV * torch.clamp(precip_rate, min=0.0)).unsqueeze(0) * w_wash * dt, max=20.0)
        wash = torch.exp(-wash_arg)
        wet = wet + (m_k * q_pb * (-torch.expm1(-wash_arg))).sum(dim=0) / dt
        q_pb = q_pb * wash
    aero.q_pb210 = q_pb * math.exp(-PB210_LAMBDA_S * float(dt))
    return emis, dry, wet


def _suspended_and_melt_planes(water_flux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Settling of suspended precipitation through the bottom face of each layer (`m_sed_p`) and melted falling cloud ice
    (`dm_melt_i`) per step [kg m^-2]; zero for a closure that does not export them."""
    n = int(water_flux.shape[0])
    zero = torch.zeros_like(water_flux[8])
    return (
        torch.clamp(water_flux[13], min=0.0) if n >= 14 else zero,
        torch.clamp(water_flux[14], min=0.0) if n >= 15 else zero,
    )


def _aerosol_plume_transport_core(
    q: torch.Tensor,             # [n_tr, Nz, N] tracer mixing ratios
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    water_flux: torch.Tensor,    # [11-15, Nz, N] host closure fluxes (water_isotopes.WATER_FLUX_PLANES)
    r_scav: torch.Tensor,        # [n_tr, N] in-plume scavenging ratio R
    max_substeps: int = MAX_AEROSOL_PLUME_SUBSTEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carry tracers with the host closure's convective plume; returns `(q_new, wet [n_tr, N] per step)`.

    PyTorch twin of the `aerosol_plume_col` GPU kernel. The updraft takes the share `1 - w_keep` of its air from each
    layer, sheds it into the layer above and sinks the same air mass back down (compensating subsidence), as the water
    of `water_isotopes._step_convective_isotopes_core` does. Inside the updraft the share `R * E` of the tracer goes
    into precipitation, with `E = dq_out_u / dq_cond_u` the share of the updraft condensate that rains out (Stier et
    al., 2005, Eq. 6-7). That tracer falls with the precipitation, both the part that reaches the ground within the step
    and the part that settles through the layer (`m_sed_p`); evaporation in a layer releases the evaporated share of it
    (Stier et al., 2005, Eq. 11-12), and the rest reaches the ground. The column closes to round-off.
    """
    m_up, w_keep, dq_cond_u, dq_out_u, t_up = water_flux[1], water_flux[2], water_flux[3], water_flux[4], water_flux[5]
    p_fall, dq_evap = water_flux[8], water_flux[9]
    p_sed, p_melt = _suspended_and_melt_planes(water_flux)
    n_tr, nz = int(q.shape[0]), int(q.shape[1])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    fp = torch.where(dq_cond_u > 1.0e-6, torch.clamp(dq_out_u / torch.clamp(dq_cond_u, min=1.0e-6), 0.0, 1.0),
                     torch.zeros_like(dq_cond_u))
    inv_t_span = 1.0 / max(float(C.T_FREEZE) - RAINOUT_T_ICE_K, 1.0e-3)
    f_ice_u = torch.where(
        t_up > 100.0,
        torch.clamp((float(C.T_FREEZE) - t_up) * inv_t_span, 0.0, 1.0),
        torch.zeros_like(t_up),
    )
    r_ice = torch.clamp(r_scav, max=PLUME_R_ICE)
    chi = torch.clamp(q, min=0.0).clone()
    m_pos = torch.clamp(m_up, min=0.0)
    lo = torch.zeros_like(dm)
    lo[:-1] = lo[:-1] + m_pos[:-1] * (1.0 - w_keep[:-1])
    lo[1:] = lo[1:] + m_pos[:-1]
    n_sub = torch.clamp(torch.ceil((lo / dm).amax(dim=0) / 0.9), 1.0, float(max_substeps))
    sc = torch.zeros_like(chi)
    z0 = torch.zeros_like(chi[:, 0])
    for j in range(int(n_sub.max())):
        act = (n_sub > float(j)).to(chi.dtype) / n_sub
        dlt = torch.zeros_like(chi)
        chi_u = z0
        for k in range(nz - 1):
            on = m_up[k] > 0.0
            c_mix = torch.where(on, w_keep[k] * chi_u + (1.0 - w_keep[k]) * chi[:, k], z0)
            fi_k = f_ice_u[k].unsqueeze(0)
            r_eff = (1.0 - fi_k) * r_scav + fi_k * r_ice
            s_k = r_eff * fp[k] * c_mix
            chi_u = torch.where(on, torch.clamp(c_mix - s_k, min=0.0), z0)
            ma = torch.where(on, m_up[k] * act, torch.zeros_like(act))
            down = chi[:, k + 1]
            dlt[:, k] = dlt[:, k] - ma * (c_mix - down)
            dlt[:, k + 1] = dlt[:, k + 1] + ma * (chi_u - down)
            sc[:, k + 1] = sc[:, k + 1] + ma * s_k
        chi = torch.clamp(chi + dlt / dm, min=0.0)
    p = torch.zeros_like(dm[0])
    a = z0.clone()
    for k in range(nz - 1, -1, -1):
        p = p + torch.clamp(p_fall[k], min=0.0) + p_melt[k]
        a = a + sc[:, k]
        e_raw = torch.clamp(dq_evap[k], min=0.0) * dm[k]
        e = torch.minimum(e_raw, p)
        evap_active = (e_raw > 0.0) & (a > 0.0)
        p_car = p + p_sed[k]  # All the precipitation that carries the tracer through this layer
        full_evap = (p_car <= 1.0e-12) | ((p_car - e) <= 1.0e-12)
        rel = torch.where(
            evap_active,
            torch.where(full_evap, a, a * e / torch.clamp(p_car, min=1.0e-12)),
            torch.zeros_like(a),
        )
        chi[:, k] = chi[:, k] + rel / dm[k]
        a = a - rel
        p = p - e
    return chi, torch.clamp(a, min=0.0)


def aerosol_plume_transport(
    q: torch.Tensor, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor, r_scav: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_aerosol_plume_transport_core` on the fused GPU kernel when available."""
    if (
        get_active_gpu_backend(q.device) in ("mps", "cuda")
        and q.dtype == torch.float32
        and int(q.shape[0]) <= 8
        and int(q.shape[1]) <= 64
        and not q.requires_grad
    ):
        return dispatch_aerosol_plume_metal(
            q, rho_d, dz_c, water_flux.to(q.dtype), r_scav, MAX_AEROSOL_PLUME_SUBSTEPS,
            (float(C.T_FREEZE), RAINOUT_T_ICE_K, PLUME_R_ICE, 0.0),
        )
    return _aerosol_plume_transport_core(q, rho_d, dz_c, water_flux.to(q.dtype), r_scav)


def rainout_cloud_water(t_cond: torch.Tensor) -> torch.Tensor:
    """Condensed water inside precipitating layer cloud formed at `t_cond` [K], in kg m^-3."""
    t_c = torch.clamp(t_cond - C.T_FREEZE, RAINOUT_L_T_MIN_C, 0.0)
    return RAINOUT_L_CLOUD * (1.0 + t_c * (RAINOUT_L_FIT[0] + RAINOUT_L_FIT[1] * t_c))


def _aerosol_rainout_core(
    q: torch.Tensor,             # [n_tr, Nz, N] tracer mixing ratios
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    water_flux: torch.Tensor,    # [11-15, Nz, N] host closure fluxes (water_isotopes.WATER_FLUX_PLANES)
    r_phase: torch.Tensor,       # [3, n_tr, N] scavenged share R in liquid, mixed-phase and ice cloud
    c_wash: torch.Tensor,        # [2, n_tr] below-cloud coefficients for rain and snow [m^2 kg^-1]
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-cloud and below-cloud scavenging by the closure's layer precipitation; returns `(q_new, wet [n_tr, N] per step)`.

    PyTorch twin of the `aerosol_rainout_col` GPU kernel. In-cloud: with Q the precipitation a layer cloud forms
    (`q_out`), the layer loses `R f (1 - exp(-k dt))`, `k = k_min + Q / L`, over the precipitating share
    `f = Q / (k L)`. Below-cloud: `1 - exp(-c P dt)` with the layer-mean precipitation flux P. P is the precipitation
    that reaches the ground within the step (`p_fall` and melted cloud ice, less evaporation) plus the suspended
    precipitation that settles through the layer (`m_sed_p`). The tracer falls with both, and evaporation in a layer
    releases the evaporated share of it (Stier et al., 2005, Eq. 11-12).
    The column closes to round-off. Rain formed inside the convective plume is left to `aerosol_plume_transport`.
    """
    q_cond, q_out, p_fall, dq_evap, t_cond = water_flux[6], water_flux[7], water_flux[8], water_flux[9], water_flux[10]
    has_fcld = int(water_flux.shape[0]) >= 12
    f_cld = water_flux[11] if has_fcld else torch.zeros_like(q_cond)
    p_sed, p_melt = _suspended_and_melt_planes(water_flux)
    nz = int(q.shape[1])
    dm = torch.clamp(rho_d * dz_c, min=1.0e-12)
    l_fit = rainout_cloud_water(t_cond)
    allow_prog = has_fcld and (str(RAINOUT_L_CLOUD_MODE).strip().lower() != "temperature")
    if allow_prog:
        has_prog_cld = (q_cond > 1.0e-12)
        use_l_prog = has_prog_cld & (f_cld > 1.0e-4)
        l_prog = torch.clamp((rho_d * q_cond) / torch.clamp(f_cld, min=RAINOUT_FCLD_MIN), RAINOUT_L_MIN, RAINOUT_L_MAX)
        l_cloud = torch.where(use_l_prog, l_prog, l_fit)
        f_prec_cap = torch.where(has_prog_cld, torch.clamp(f_cld, 0.0, 1.0), torch.ones_like(f_cld))
    else:
        l_cloud = l_fit
        f_prec_cap = torch.ones_like(q_cond)
    q_l = torch.clamp(q_out, min=0.0) * rho_d / float(dt) / l_cloud  # Q / L [s^-1]
    k_r = RAINOUT_K_MIN_S + q_l
    f_in = torch.minimum(q_l / k_r, f_prec_cap) * (-torch.expm1(-k_r * float(dt)))
    liquid = t_cond > C.T_FREEZE
    inv_t_span = 1.0 / max(float(C.T_FREEZE) - RAINOUT_T_ICE_K, 1.0e-3)
    f_ice = torch.clamp((float(C.T_FREEZE) - t_cond) * inv_t_span, 0.0, 1.0)
    chi = torch.clamp(q, min=0.0).clone()
    p = torch.zeros_like(dm[0])
    a = torch.zeros_like(chi[:, 0])
    for k in range(nz - 1, -1, -1):
        p_in = p + torch.clamp(p_fall[k], min=0.0) + p_melt[k]
        e_raw = torch.clamp(dq_evap[k], min=0.0) * dm[k]
        e = torch.minimum(e_raw, p_in)
        p_mean = 0.5 * (p + p_in - e + p_sed[k] + (p_sed[k + 1] if k + 1 < nz else 0.0))
        p_car = p_in + p_sed[k]  # All the precipitation that carries the tracer through this layer
        fi_k = f_ice[k].unsqueeze(0)
        r = (1.0 - fi_k) * r_phase[0] + fi_k * r_phase[2]
        c = torch.where(liquid[k], c_wash[0].unsqueeze(1), c_wash[1].unsqueeze(1))
        ew = torch.exp(-c * p_mean)
        om_ew = -torch.expm1(-c * p_mean)
        lost = chi[:, k] * (r * f_in[k] * ew + om_ew)
        a = a + lost * dm[k]
        evap_active = (e_raw > 0.0) & (a > 0.0)
        full_evap = (p_car <= 1.0e-12) | ((p_car - e) <= 1.0e-12)
        rel = torch.where(
            evap_active,
            torch.where(full_evap, a, a * e / torch.clamp(p_car, min=1.0e-12)),
            torch.zeros_like(a),
        )
        chi[:, k] = chi[:, k] - lost + rel / dm[k]
        a = a - rel
        p = p_in - e
    return chi, torch.clamp(a, min=0.0)


def aerosol_rainout(
    q: torch.Tensor, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor, r_phase: torch.Tensor,
    c_wash: torch.Tensor, dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_aerosol_rainout_core` on the fused GPU kernel when available."""
    if (
        get_active_gpu_backend(q.device) in ("mps", "cuda")
        and q.dtype == torch.float32
        and int(q.shape[0]) <= 8
        and int(q.shape[1]) <= 64
        and not q.requires_grad
    ):
        temp_only_flag = 1.0 if str(RAINOUT_L_CLOUD_MODE).strip().lower() == "temperature" else 0.0
        return dispatch_aerosol_rainout_metal(
            q, rho_d, dz_c, water_flux.to(q.dtype), r_phase, c_wash,
            (float(dt), RAINOUT_K_MIN_S, RAINOUT_L_CLOUD, RAINOUT_T_ICE_K),
            (float(C.T_FREEZE), RAINOUT_L_FIT[0], RAINOUT_L_FIT[1], RAINOUT_L_T_MIN_C),
            (RAINOUT_L_MIN, RAINOUT_L_MAX, RAINOUT_FCLD_MIN, temp_only_flag),
        )
    return _aerosol_rainout_core(q, rho_d, dz_c, water_flux.to(q.dtype), r_phase, c_wash, dt)


def _rainout_four_species(
    aero: NaturalAerosolState, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor,
    bc_phil: torch.Tensor | float, dt: float,
) -> torch.Tensor:
    """`aerosol_rainout` of sea salt (coarse), sulfate, BC and OC; returns their wet deposition `[4, N]` per step [kg m^-2].

    BC ages from insoluble to soluble; fresh OC starts partially hydrophilic (`0.50 + 0.50 * bc_phil`) and ages to soluble.
    """
    like = aero.q_ss[0]
    phil = torch.clamp(torch.as_tensor(bc_phil, dtype=like.dtype, device=like.device), 0.0, 1.0) * torch.ones_like(like)
    oc_phil = 0.50 + 0.50 * phil
    r_rows: list[torch.Tensor] = []
    for r_sol, r_ins, r_ss in zip(RAINOUT_R_ACC_SOLUBLE, RAINOUT_R_INSOLUBLE, RAINOUT_R_COARSE_SOLUBLE):
        acc = torch.full_like(like, r_sol)
        r_bc = r_ins + (r_sol - r_ins) * phil
        r_oc = r_ins + (r_sol - r_ins) * oc_phil
        r_rows.append(torch.stack([torch.full_like(like, r_ss), acc, r_bc, r_oc], dim=0))
    r_phase = torch.stack(r_rows, dim=0)
    one = torch.ones_like(like[:1])
    c_wash = torch.stack(
        [torch.cat([c_ss * one, c_acc * one, c_acc * one, c_acc * one]) for c_ss, c_acc in zip(WASHOUT_COARSE, WASHOUT_ACC)],
        dim=0,
    )
    q_new, wet = aerosol_rainout(
        torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0), rho_d, dz_c, water_flux, r_phase, c_wash, dt
    )
    aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc = q_new.unbind(0)
    return wet


def _plume_four_species(
    aero: NaturalAerosolState, rho_d: torch.Tensor, dz_c: torch.Tensor, water_flux: torch.Tensor,
    bc_phil: torch.Tensor | float,
) -> torch.Tensor:
    """Convective plume step of sea salt, sulfate, BC and OC; returns their wet deposition `[4, N]` per step [kg m^-2].

    Sea salt and sulfate take the soluble ratio; BC and fresh OC age from insoluble/partially soluble toward soluble.
    """
    like = aero.q_ss[0]
    phil = torch.clamp(torch.as_tensor(bc_phil, dtype=like.dtype, device=like.device), 0.0, 1.0) * torch.ones_like(like)
    oc_phil = 0.50 + 0.50 * phil
    r_bc = PLUME_R_INSOLUBLE + (PLUME_R_SOLUBLE - PLUME_R_INSOLUBLE) * phil
    r_oc = PLUME_R_INSOLUBLE + (PLUME_R_SOLUBLE - PLUME_R_INSOLUBLE) * oc_phil
    sol = torch.full_like(like, PLUME_R_SOLUBLE)
    if aero.f_bc_phil is not None:
        q_bc_phil = torch.clamp(aero.q_bc, min=0.0) * torch.clamp(aero.f_bc_phil, 0.0, 1.0)
        q_new, wet = aerosol_plume_transport(
            torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc, q_bc_phil], dim=0),
            rho_d, dz_c, water_flux,
            torch.stack([sol, sol, r_bc, r_oc, r_bc], dim=0),
        )
        aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc, q_bc_phil_new = q_new.unbind(0)
        aero.f_bc_phil = torch.where(
            aero.q_bc > 1.0e-20,
            torch.clamp(q_bc_phil_new / torch.clamp(aero.q_bc, min=1.0e-20), 0.0, 1.0),
            aero.f_bc_phil,
        )
        return wet[:4]
    q_new, wet = aerosol_plume_transport(
        torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0), rho_d, dz_c, water_flux,
        torch.stack([sol, sol, r_bc, r_oc], dim=0),
    )
    aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc = q_new.unbind(0)
    return wet


def step_natural_aerosols_column(
    aero: NaturalAerosolState,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    surf_type: torch.Tensor,
    sst_k: torch.Tensor,
    u10_ms: torch.Tensor,
    f_seaice: torch.Tensor,
    precip_rate: torch.Tensor,
    dt: float,
    chl_sfc_mg_m3: torch.Tensor | None = None,
    fire_bc_kg_m2s: torch.Tensor | None = None,
    fire_oc_kg_m2s: torch.Tensor | None = None,
    soa_oc_kg_m2s: torch.Tensor | None = None,
    u_star_cell: torch.Tensor | None = None,
    fire_intensity_kw_m: torch.Tensor | None = None,
    rh_3d: torch.Tensor | None = None,
    anthro_so4_kg_m2s: torch.Tensor | None = None,
    anthro_bc_kg_m2s: torch.Tensor | None = None,
    anthro_oc_kg_m2s: torch.Tensor | None = None,
    enable_natural_sources: bool = True,
    temp_3d: torch.Tensor | None = None,
    pres_3d: torch.Tensor | None = None,
    q_dust_3d: torch.Tensor | None = None,
    w_eff: float | torch.Tensor = 0.4,
    enable_mam4_aerosols: bool = False,
    dust_budget_kgm2s: torch.Tensor | None = None,
    water_flux: torch.Tensor | None = None,
    rainout_flux: torch.Tensor | None = None,
    use_ccn_loft: bool = True,
    mu0: torch.Tensor | None = None,
    lai: torch.Tensor | None = None,
    f_snow: torch.Tensor | None = None,
    o3_vmr: torch.Tensor | None = None,
) -> None:
    """Advance natural + optional anthropogenic aerosol columns (emission, plume, PBL mixing, settling, washout) & AOD/CCN.

    `dust_budget_kgm2s` `[3, N]` (dust emission, dry and wet deposition of this step) joins the budget accumulators.
    `water_flux` (the host closure's `WATER_FLUX_PLANES`) adds convective transport with in-plume scavenging of the four
    species, 222Rn and 210Pb (`aerosol_plume_transport`); without it they see no convective transport.
    `rainout_flux` (`WATER_FLUX_PLANES`) replaces the bulk washout with separate in-cloud and below-cloud scavenging
    (`aerosol_rainout`). The modal scheme (`enable_mam4_aerosols`) uses neither.
    With `aero.q_so2` (`enable_so2_tracer`) sulfur enters as SO2 and turns into sulfate (`so2_chemistry.step_so2_column`), which
    needs `temp_3d`, `pres_3d`, `mu0`, `lai` and `f_snow`; without `o3_vmr` it assumes a fixed ozone.
    """
    if enable_mam4_aerosols:
        if enable_natural_sources:
            emis_ss_m, emis_so4_m = compute_seasalt_and_dms_emissions(
                surf_type, sst_k, u10_ms, f_seaice, chl_sfc_mg_m3=chl_sfc_mg_m3
            )
        else:
            emis_ss_m = torch.zeros_like(u10_ms)
            emis_so4_m = torch.zeros_like(u10_ms)
        if anthro_so4_kg_m2s is not None:
            emis_so4_m = emis_so4_m + torch.clamp(anthro_so4_kg_m2s, min=0.0)
        emis_bc_m = (
            torch.clamp(fire_bc_kg_m2s, min=0.0)
            if (enable_natural_sources and fire_bc_kg_m2s is not None)
            else torch.zeros_like(emis_ss_m)
        )
        if anthro_bc_kg_m2s is not None:
            emis_bc_m = emis_bc_m + torch.clamp(anthro_bc_kg_m2s, min=0.0)
        emis_oc_m = (
            torch.clamp(fire_oc_kg_m2s, min=0.0)
            if (enable_natural_sources and fire_oc_kg_m2s is not None)
            else torch.zeros_like(emis_ss_m)
        )
        if anthro_oc_kg_m2s is not None:
            emis_oc_m = emis_oc_m + torch.clamp(anthro_oc_kg_m2s, min=0.0)
        if enable_natural_sources and soa_oc_kg_m2s is not None:
            emis_soa_m = torch.clamp(soa_oc_kg_m2s, min=0.0)
        else:
            emis_soa_m = torch.zeros_like(emis_ss_m)
        aero.emis_ss_kgm2s = emis_ss_m
        aero.emis_so4_kgm2s = emis_so4_m
        aero.emis_soa_kgm2s = emis_soa_m
        nz_m, nc_m = int(rho_d.shape[0]), int(rho_d.shape[1])
        ensure_mam4_state(aero, nz=nz_m, n_cells=nc_m, device=rho_d.device, dtype=rho_d.dtype)
        t_m = temp_3d if temp_3d is not None else torch.full_like(rho_d, 280.0)
        p_m = (
            pres_3d
            if pres_3d is not None
            else torch.clamp(rho_d * float(C.R_D) * t_m, min=100.0, max=120000.0)
        )
        rh_m = rh_3d if rh_3d is not None else torch.full_like(rho_d, 0.5)
        q_v_m = torch.zeros_like(rho_d)
        f_ocn_m = (surf_type == SURF_OCEAN).to(rho_d.dtype)
        step_mam4_microphysics_column(
            aero,
            rho_d=rho_d,
            dz_c=dz_c,
            temp_k=t_m,
            pres_pa=p_m,
            q_v=q_v_m,
            rh=rh_m,
            precip_rate_kgm2s=precip_rate,
            u10_sfc=u10_ms,
            f_ocean=f_ocn_m,
            f_ice=f_seaice,
            dt=dt,
            emis_bc_kgm2s=emis_bc_m,
            emis_oc_kgm2s=emis_oc_m,
            emis_so2_kgm2s=emis_so4_m,
            emis_soa_kgm2s=emis_soa_m,
            emis_ss_kgm2s=emis_ss_m,
            q_dust_fine=(q_dust_3d * 0.35 if q_dust_3d is not None else None),
            q_dust_coarse=(q_dust_3d * 0.65 if q_dust_3d is not None else None),
            w_eff=w_eff,
            close_mass_strict=True,
        )
        return
    if enable_natural_sources:
        emis_ss, emis_so4 = compute_seasalt_and_dms_emissions(
            surf_type, sst_k, u10_ms, f_seaice, chl_sfc_mg_m3=chl_sfc_mg_m3
        )
    else:
        emis_ss = torch.zeros_like(u10_ms)
        emis_so4 = torch.zeros_like(u10_ms)
    use_so2 = aero.q_so2 is not None and aero.q_h2o2 is not None
    emis_so2 = None
    if use_so2:
        from aoba.anthro_aerosols import SO2_TO_SO4_MASS_FACTOR
        from aoba.so2_chemistry import F_PRIMARY_SO4, SO2_TO_SO4

        # DMS sulfur enters as SO2. The anthropogenic flux is given as sulfate after an assumed SO2 deposition: undo that
        emis_so2 = emis_so4 / SO2_TO_SO4
        emis_so4 = torch.zeros_like(emis_so4)
        if anthro_so4_kg_m2s is not None:
            anthro_so2 = torch.clamp(anthro_so4_kg_m2s, min=0.0) / SO2_TO_SO4_MASS_FACTOR
            emis_so2 = emis_so2 + (1.0 - F_PRIMARY_SO4) * anthro_so2
            emis_so4 = F_PRIMARY_SO4 * SO2_TO_SO4 * anthro_so2
    elif anthro_so4_kg_m2s is not None:
        emis_so4 = emis_so4 + torch.clamp(anthro_so4_kg_m2s, min=0.0)
    emis_bc_fire = (
        torch.clamp(fire_bc_kg_m2s, min=0.0)
        if (enable_natural_sources and fire_bc_kg_m2s is not None)
        else torch.zeros_like(emis_ss)
    )
    emis_bc = emis_bc_fire + (torch.clamp(anthro_bc_kg_m2s, min=0.0) if anthro_bc_kg_m2s is not None else 0.0)
    emis_oc_fire = (
        torch.clamp(fire_oc_kg_m2s, min=0.0)
        if (enable_natural_sources and fire_oc_kg_m2s is not None)
        else torch.zeros_like(emis_ss)
    )
    if enable_natural_sources and soa_oc_kg_m2s is not None:
        soa_pos = torch.clamp(soa_oc_kg_m2s, min=0.0)
        emis_oc = emis_oc_fire + soa_pos
        aero.emis_soa_kgm2s = soa_pos
    else:
        emis_oc = emis_oc_fire
        aero.emis_soa_kgm2s = torch.zeros_like(emis_ss)
    if anthro_oc_kg_m2s is not None:
        emis_oc = emis_oc + torch.clamp(anthro_oc_kg_m2s, min=0.0)

    plume_top_m = (
        compute_fire_plume_top_m(fire_intensity_kw_m)
        if fire_intensity_kw_m is not None
        else torch.zeros_like(emis_ss)
    )
    fire_oc_frac = torch.where(
        emis_oc > 1.0e-30,
        torch.clamp(emis_oc_fire / torch.clamp(emis_oc, min=1.0e-30), 0.0, 1.0),
        torch.zeros_like(emis_oc),
    )
    fire_bc_frac = torch.where(
        emis_bc > 1.0e-30,
        torch.clamp(emis_bc_fire / torch.clamp(emis_bc, min=1.0e-30), 0.0, 1.0),
        torch.zeros_like(emis_bc),
    )

    if getattr(aero, "f_bc_phil", None) is None:
        aero.f_bc_phil = torch.zeros_like(aero.q_bc)
    assert aero.f_bc_phil is not None
    q_bc_pre = torch.clamp(aero.q_bc, min=0.0)
    mass_c_pre = torch.clamp(rho_d * dz_c, min=0.0)
    use_fused_bc_arg00 = (
        can_use_elem_metal(rho_d)
        and can_use_elem_metal(q_bc_pre)
        and rho_d.ndim == 2
        and get_active_gpu_backend(aero.q_ss.device) in ("mps", "cuda")
        and not aero.q_ss.requires_grad
    )
    u_st = (
        torch.clamp(u_star_cell, min=0.05)
        if u_star_cell is not None
        else torch.clamp(0.035 * torch.clamp(u10_ms, min=0.0), min=0.05)
    )

    # Effective BC wet-scavenging weighted by mass-mean aged hydrophilic fraction (Bond et al., 2013)
    bc_w_col = torch.clamp((mass_c_pre * q_bc_pre).sum(dim=0), min=0.0)
    bc_phil_mean = torch.where(
        bc_w_col > 1.0e-20,
        (mass_c_pre * q_bc_pre * torch.clamp(aero.f_bc_phil, 0.0, 1.0)).sum(dim=0) / torch.clamp(bc_w_col, min=1.0e-20),
        torch.zeros_like(bc_w_col),
    )

    # `aerosol_rainout` takes over the wet removal: no bulk washout in the column step
    precip_bulk = precip_rate if rainout_flux is None else torch.zeros_like(precip_rate)
    want_budget = aero.budget_acc is not None and aero.budget_acc_s is not None
    so2_rows = None
    if use_so2:
        # Before the sulfate step, so that sulfate made in cloud can rain out in the same step
        from aoba.so2_chemistry import step_so2_column

        assert emis_so2 is not None and temp_3d is not None and pres_3d is not None and mu0 is not None
        zero_c = torch.zeros_like(emis_ss)
        so2_rows = step_so2_column(
            aero, rho_d, dz_c, temp_3d, pres_3d, emis_so2, surf_type, f_seaice,
            f_snow if f_snow is not None else zero_c, lai if lai is not None else zero_c,
            rh_3d[0] if rh_3d is not None else torch.full_like(emis_ss, 0.7),
            mu0, precip_rate, u10_ms, u_st, dt, o3_vmr=o3_vmr, water_flux=water_flux, rainout_flux=rainout_flux,
        )
    q_pre_4 = torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0).clamp(min=0.0) if want_budget else None
    emis_4 = torch.stack([emis_ss, emis_so4, emis_bc, emis_oc], dim=0)
    if (
        get_active_gpu_backend(aero.q_ss.device) in ("mps", "cuda")
        and aero.q_ss.dtype == torch.float32
        and int(aero.q_ss.shape[0]) <= 64
        and not aero.q_ss.requires_grad
    ):
        q_in = torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0)
        q_out, aod_out = dispatch_natural_aerosol_4sp_metal(
            q_in=q_in,
            rho_d=rho_d,
            dz_c=dz_c,
            emis_4=emis_4,
            precip_rate=precip_bulk,
            u_star_cell=u_st,
            v_settle_4=(SEASALT_V_SETTLE, SO4_V_SETTLE, BC_V_SETTLE, BC_V_SETTLE),
            v_dry_4=(SEASALT_V_DRY, SO4_V_DRY, BC_V_DRY, OC_V_DRY),
            alpha_wet_4=(SEASALT_WET_SCAV, SO4_WET_SCAV, BC_WET_SCAV, OC_WET_SCAV),
            mee_4=(MEE_SS_550, MEE_SO4_550, MEE_BC_550, MEE_OC_550),
            dt=float(dt),
            plume_top_m=plume_top_m,
            fire_oc_frac=torch.stack([fire_bc_frac, fire_oc_frac, bc_phil_mean], dim=0),
            rh_3d=rh_3d,
            hygro_gamma_4=(HYGRO_GAMMA_SS, HYGRO_GAMMA_SO4, HYGRO_GAMMA_BC, HYGRO_GAMMA_OC),
            hygro_max_4=(HYGRO_MAX_SS, HYGRO_MAX_SO4, HYGRO_MAX_BC, HYGRO_MAX_OC),
        )
        aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc = q_out[0], q_out[1], q_out[2], q_out[3]
        aero.aod_ss, aero.aod_so4, aero.aod_bc, aero.aod_oc = aod_out[0], aod_out[1], aod_out[2], aod_out[3]
    else:
        bc_wet_eff = BC_WET_SCAV * (0.35 + 1.30 * torch.clamp(bc_phil_mean, 0.0, 1.0))
        aero.q_ss = _step_single_aerosol_column(
            aero.q_ss, rho_d, dz_c, emis_ss, precip_bulk, u_st, SEASALT_V_SETTLE, SEASALT_V_DRY, SEASALT_WET_SCAV, dt
        )
        aero.q_so4 = _step_single_aerosol_column(
            aero.q_so4, rho_d, dz_c, emis_so4, precip_bulk, u_st, SO4_V_SETTLE, SO4_V_DRY, SO4_WET_SCAV, dt
        )
        aero.q_bc = _step_single_aerosol_column(
            aero.q_bc, rho_d, dz_c, emis_bc, precip_bulk * (bc_wet_eff / max(BC_WET_SCAV, 1.0e-6)),
            u_st, BC_V_SETTLE, BC_V_DRY, BC_WET_SCAV, dt,
            plume_top_m=plume_top_m,
            fire_frac=fire_bc_frac,
        )
        aero.q_oc = _step_single_aerosol_column(
            aero.q_oc, rho_d, dz_c, emis_oc, precip_bulk, u_st, BC_V_SETTLE, OC_V_DRY, OC_WET_SCAV, dt,
            plume_top_m=plume_top_m,
            fire_frac=fire_oc_frac,
        )
        # Diagnose 550 nm RH-dependent column AOD [-]
        mass_c = rho_d * dz_c
        if rh_3d is not None:
            f_ss, f_so4, _, f_oc = compute_hygroscopic_growth(rh_3d)
            aero.aod_ss = MEE_SS_550 * (mass_c * aero.q_ss * f_ss).sum(dim=0)
            aero.aod_so4 = MEE_SO4_550 * (mass_c * aero.q_so4 * f_so4).sum(dim=0)
            aero.aod_bc = MEE_BC_550 * (mass_c * aero.q_bc).sum(dim=0)
            aero.aod_oc = MEE_OC_550 * (mass_c * aero.q_oc * f_oc).sum(dim=0)
        else:
            aero.aod_ss = MEE_SS_550 * (mass_c * aero.q_ss).sum(dim=0)
            aero.aod_so4 = MEE_SO4_550 * (mass_c * aero.q_so4).sum(dim=0)
            aero.aod_bc = MEE_BC_550 * (mass_c * aero.q_bc).sum(dim=0)
            aero.aod_oc = MEE_OC_550 * (mass_c * aero.q_oc).sum(dim=0)

    # Budget of the column step: dry and wet deposition of the four species, before the closure-driven removal
    dry_4 = wet_4 = None
    if q_pre_4 is not None:
        q_post_4 = torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0)
        m_b = torch.clamp(rho_d * dz_c, min=1.0e-5)
        alpha_4 = (SEASALT_WET_SCAV, SO4_WET_SCAV, BC_WET_SCAV * (0.35 + 1.30 * torch.clamp(bc_phil_mean, 0.0, 1.0)), OC_WET_SCAV)
        v_bot_4 = (SEASALT_V_SETTLE + SEASALT_V_DRY, SO4_V_SETTLE + SO4_V_DRY, BC_V_SETTLE + BC_V_DRY, BC_V_SETTLE + OC_V_DRY)
        dep = [
            _aerosol_deposition(
                q_pre_4[i], q_post_4[i], m_b, rho_d[0], _aerosol_wash_factor(dz_c, precip_bulk, alpha_4[i], dt)[0],
                v_bot_4[i], emis_4[i], dt,
            )
            for i in range(4)
        ]
        dry_4, wet_4 = torch.stack([d for d, _ in dep], dim=0), torch.stack([w for _, w in dep], dim=0)

    # Convective plume transport first, then in-cloud/below-cloud scavenging, both driven by the closure's water fluxes
    if water_flux is not None:
        wet_p = _plume_four_species(aero, rho_d, dz_c, water_flux, bc_phil_mean)
        wet_4 = wet_4 + wet_p / float(dt) if wet_4 is not None else None
    if rainout_flux is not None:
        wet_r = _rainout_four_species(aero, rho_d, dz_c, rainout_flux, bc_phil_mean, float(dt))
        wet_4 = wet_4 + wet_r / float(dt) if wet_4 is not None else None
    if rainout_flux is not None or water_flux is not None:
        mass_c_post = rho_d * dz_c
        if rh_3d is not None:
            f_ss_p, f_so4_p, _, f_oc_p = compute_hygroscopic_growth(rh_3d)
            aero.aod_ss = MEE_SS_550 * (mass_c_post * aero.q_ss * f_ss_p).sum(dim=0)
            aero.aod_so4 = MEE_SO4_550 * (mass_c_post * aero.q_so4 * f_so4_p).sum(dim=0)
            aero.aod_bc = MEE_BC_550 * (mass_c_post * aero.q_bc).sum(dim=0)
            aero.aod_oc = MEE_OC_550 * (mass_c_post * aero.q_oc * f_oc_p).sum(dim=0)
        else:
            aero.aod_ss = MEE_SS_550 * (mass_c_post * aero.q_ss).sum(dim=0)
            aero.aod_so4 = MEE_SO4_550 * (mass_c_post * aero.q_so4).sum(dim=0)
            aero.aod_bc = MEE_BC_550 * (mass_c_post * aero.q_bc).sum(dim=0)
            aero.aod_oc = MEE_OC_550 * (mass_c_post * aero.q_oc).sum(dim=0)

    rn_pb = None
    if aero.q_rn222 is not None and aero.q_pb210 is not None:
        rn_pb = torch.stack(step_radionuclides_column(
            aero, rho_d, dz_c, surf_type, f_seaice, temp_3d[0] if temp_3d is not None else None, precip_bulk, u_st, dt,
            water_flux=water_flux, rainout_flux=rainout_flux,
        ), dim=0)
    if wet_4 is not None:
        zero_3 = torch.zeros_like(emis_4[:3])
        rows = torch.cat([
            torch.clamp(emis_4, min=0.0), dry_4, wet_4,
            dust_budget_kgm2s if dust_budget_kgm2s is not None else zero_3, rn_pb if rn_pb is not None else zero_3,
            so2_rows if so2_rows is not None else torch.zeros((len(SO2_BUDGET_FIELDS), int(emis_4.shape[1])), device=emis_4.device, dtype=emis_4.dtype),
        ], dim=0)
        aero.budget_acc = aero.budget_acc + float(dt) * rows.to(aero.budget_acc.dtype)
        aero.budget_acc_s = aero.budget_acc_s + float(dt)

    # Prognostic hydrophobic -> hydrophilic BC aging (tau ~ 1.5 d), BC deposition, & ARG00 CCN activation
    import math as _math

    alpha_age_bc = float(-_math.expm1(-min(max(float(dt) / BC_AGE_TAU_S, 0.0), 20.0)))
    aero.emis_ss_kgm2s = emis_ss
    aero.emis_so4_kgm2s = emis_so4

    if use_fused_bc_arg00:
        f_phil_out, ccn_3d_eff, ccn_0_eff, inp_bc_out, dep_bc_out = dispatch_aerosol_bc_aging_arg00_ccn_metal(
            rho_d=rho_d,
            dz_c=dz_c,
            q_ss=aero.q_ss,
            q_so4=aero.q_so4,
            q_bc=aero.q_bc,
            q_oc=aero.q_oc,
            q_bc_pre=q_bc_pre,
            f_bc_phil=aero.f_bc_phil,
            emis_bc=emis_bc,
            emis_bc_fire=emis_bc_fire,
            plume_top_m=plume_top_m,
            dt=float(dt),
            alpha_age_bc=alpha_age_bc,
            bc_fire_phil_init=float(BC_FIRE_PHIL_INIT),
            bc_anthro_phil_init=float(BC_ANTHRO_PHIL_INIT),
            q_dust_3d=q_dust_3d,
            temp_3d=temp_3d,
            pres_3d=pres_3d,
            w_eff=w_eff,
            use_ccn_loft=use_ccn_loft,
            bc_inp_scale=float(BC_INP_SCALE),
        )
        aero.f_bc_phil = f_phil_out
        aero.dep_bc_kgm2s = dep_bc_out
        aero.ccn_aero_3d_m3 = ccn_3d_eff
        aero.ccn_aero_m3 = ccn_0_eff
        aero.inp_bc_3d = inp_bc_out
        return

    nz_a = int(rho_d.shape[0])
    z_top_l = torch.cumsum(dz_c, dim=0)
    z_bot_l = z_top_l - dz_c
    z_rel = z_top_l - 0.5 * dz_c
    if z_rel.ndim == 1:
        z_rel = z_rel.unsqueeze(1)

    emis_bc_anthro = torch.clamp(emis_bc - emis_bc_fire, min=0.0)
    fire_loft = torch.where(plume_top_m > 0.0, emis_bc_fire, torch.zeros_like(emis_bc_fire))
    emis_bc_grd = emis_bc_anthro + (emis_bc_fire - fire_loft)
    dq_bc_grd_0 = (float(dt) * emis_bc_grd) / torch.clamp(mass_c_pre[0], min=1.0e-5)
    f_grd_src = torch.where(
        emis_bc_grd > 1.0e-30,
        (BC_FIRE_PHIL_INIT * (emis_bc_fire - fire_loft) + BC_ANTHRO_PHIL_INIT * emis_bc_anthro)
        / torch.clamp(emis_bc_grd, min=1.0e-30),
        torch.zeros_like(emis_bc_grd),
    )
    zp_l = torch.where(plume_top_m > 0.0, plume_top_m, torch.zeros_like(plume_top_m)).unsqueeze(0)
    dz_ov_l = torch.clamp(torch.minimum(z_top_l, zp_l) - z_bot_l, min=0.0)
    z_cov_l = torch.clamp(dz_ov_l.sum(dim=0, keepdim=True), min=1.0)
    dq_bc_plume = torch.where(
        (zp_l > 0.0) & (dz_ov_l > 0.0),
        (float(dt) * fire_loft.unsqueeze(0) * (dz_ov_l / z_cov_l)) / torch.clamp(mass_c_pre, min=1.0e-5),
        torch.zeros_like(q_bc_pre),
    )
    q_bc_tot_src = q_bc_pre + dq_bc_plume
    q_bc_tot_src[0] = q_bc_tot_src[0] + dq_bc_grd_0
    f_phil_num = q_bc_pre * torch.clamp(aero.f_bc_phil, 0.0, 1.0) + dq_bc_plume * BC_FIRE_PHIL_INIT
    f_phil_num[0] = f_phil_num[0] + dq_bc_grd_0 * f_grd_src
    f_bc_dil = torch.where(
        q_bc_tot_src > 1.0e-20,
        f_phil_num / torch.clamp(q_bc_tot_src, min=1.0e-20),
        torch.zeros_like(q_bc_pre),
    )
    aero.f_bc_phil = torch.clamp(f_bc_dil + alpha_age_bc * (1.0 - f_bc_dil), 0.0, 1.0)

    # Exact column-conserved BC wet+dry deposition flux [kg BC m^-2 s^-1] for snow/sea-ice darkening
    # Summed per layer: the difference of two column sums loses the flux to float32 round-off
    bc_loss = (mass_c_pre * (q_bc_pre - torch.clamp(aero.q_bc, min=0.0))).sum(dim=0)
    aero.dep_bc_kgm2s = torch.clamp((bc_loss + float(dt) * emis_bc) / max(float(dt), 1.0), min=0.0)

    # Convert 3D aerosol mass concentrations -> ARG00 activated CCN [m^-3] and BC INP enhancement [-].
    # Restrict multimodal ARG00 vapor-competition evaluation to z_bot < 22 km (above 22 km, T < 235 K /
    # p < 40 hPa prohibits liquid cloud droplets, cutting 5-mode 3D CCN DRAM & compute by >2.2x on 90 km grids).
    _ccn_key = (nz_a, int(dz_c.data_ptr()), tuple(dz_c.shape))
    _ccn_hit = getattr(aero, "_k_ccn_top_cache", None)
    if _ccn_hit is not None and _ccn_hit[0] == _ccn_key:
        k_ccn_top = int(_ccn_hit[1])
    else:
        z_bot_min_k = z_bot_l.amin(dim=1) if z_bot_l.ndim == 2 else z_bot_l
        k_ccn_top = int((z_bot_min_k < 22000.0).sum().item())
        k_ccn_top = min(max(k_ccn_top, 1), nz_a)
        setattr(aero, "_k_ccn_top_cache", (_ccn_key, k_ccn_top))

    if k_ccn_top < nz_a:
        sl_c = slice(0, k_ccn_top)
        w_eff_sl = w_eff[sl_c] if (isinstance(w_eff, torch.Tensor) and w_eff.ndim == 2) else w_eff
        ccn_lo = compute_arg00_ccn_m3(
            rho_d=rho_d[sl_c],
            q_ss=aero.q_ss[sl_c],
            q_so4=aero.q_so4[sl_c],
            q_bc=aero.q_bc[sl_c],
            q_oc=aero.q_oc[sl_c],
            f_bc_phil=aero.f_bc_phil[sl_c],
            q_dust=(q_dust_3d[sl_c] if q_dust_3d is not None else None),
            temp_3d=(temp_3d[sl_c] if temp_3d is not None else None),
            pres_3d=(pres_3d[sl_c] if pres_3d is not None else None),
            w_eff=w_eff_sl,
        )
        if use_ccn_loft:
            z_rel_lo = z_rel[sl_c]
            pbl_w = (z_rel_lo <= 1200.0).to(ccn_lo.dtype)
            ccn_pbl = (ccn_lo * pbl_w).sum(dim=0, keepdim=True) / torch.clamp(pbl_w.sum(dim=0, keepdim=True), min=1.0)
            ccn_loft = ccn_pbl * torch.exp(-torch.clamp(z_rel / 6500.0, min=0.0, max=20.0))
            ccn_3d_eff = torch.empty_like(rho_d)
            ccn_3d_eff[sl_c] = torch.clamp(torch.maximum(ccn_lo, ccn_loft[sl_c]) + 6.0e6, min=1.2e7, max=5.0e9)
            ccn_3d_eff[k_ccn_top:] = torch.clamp(ccn_loft[k_ccn_top:] + 6.0e6, min=1.2e7, max=5.0e9)
        else:
            ccn_3d_eff = torch.empty_like(rho_d)
            ccn_3d_eff[sl_c] = torch.clamp(ccn_lo + 6.0e6, min=1.2e7, max=5.0e9)
            ccn_3d_eff[k_ccn_top:] = 1.2e7
    else:
        ccn_3d = compute_arg00_ccn_m3(
            rho_d=rho_d,
            q_ss=aero.q_ss,
            q_so4=aero.q_so4,
            q_bc=aero.q_bc,
            q_oc=aero.q_oc,
            f_bc_phil=aero.f_bc_phil,
            q_dust=q_dust_3d,
            temp_3d=temp_3d,
            pres_3d=pres_3d,
            w_eff=w_eff,
        )
        if use_ccn_loft:
            pbl_w = (z_rel <= 1200.0).to(ccn_3d.dtype)
            ccn_pbl = (ccn_3d * pbl_w).sum(dim=0, keepdim=True) / torch.clamp(pbl_w.sum(dim=0, keepdim=True), min=1.0)
            ccn_loft = ccn_pbl * torch.exp(-torch.clamp(z_rel / 6500.0, min=0.0, max=20.0))
            ccn_3d_eff = torch.clamp(torch.maximum(ccn_3d, ccn_loft) + 6.0e6, min=1.2e7, max=5.0e9)
        else:
            ccn_3d_eff = torch.clamp(ccn_3d + 6.0e6, min=1.2e7, max=5.0e9)
    aero.ccn_aero_3d_m3 = ccn_3d_eff
    aero.ccn_aero_m3 = ccn_3d_eff[0]
    aero.inp_bc_3d = torch.clamp(aero.q_bc * float(BC_INP_SCALE), min=0.0, max=2.0)


# ---------------------------------------------------------------------------
# MAM4 Four-Mode Two-Moment Lognormal Modal Aerosols (Liu et al., 2012, 2016)
# ---------------------------------------------------------------------------
MAM4_SPECIES: tuple[str, ...] = ("so4", "bc", "poa", "soa", "ss", "dust")
N_MAM4_MODES: int = 4
N_MAM4_SPEC: int = 6

MAM4_IDX_SO4: int = 0
MAM4_IDX_BC: int = 1
MAM4_IDX_POA: int = 2
MAM4_IDX_SOA: int = 3
MAM4_IDX_SS: int = 4
MAM4_IDX_DUST: int = 5

MAM4_MODE_ACCUM: int = 0      # Accumulation (internally mixed hydrophilic)
MAM4_MODE_AITKEN: int = 1     # Aitken (nucleation / fresh condensation)
MAM4_MODE_COARSE: int = 2     # Coarse (dust / sea salt / aged sulfate)
MAM4_MODE_PRIMARY_C: int = 3  # Hydrophobic primary carbon (BC / POA + transient coating)

# Fixed geometric std dev [-] & dry number-median diameter bounds [m] (Liu et al., 2012, 2016, Table 1)
MAM4_SIGMA_G: tuple[float, ...] = (1.8, 1.6, 1.8, 1.8)
MAM4_DG_REF_M: tuple[float, ...] = (0.11e-6, 0.026e-6, 2.0e-6, 0.080e-6)
MAM4_DG_MIN_M: tuple[float, ...] = (0.0535e-6, 0.0087e-6, 1.0e-6, 0.010e-6)
MAM4_DG_MAX_M: tuple[float, ...] = (0.44e-6, 0.052e-6, 4.0e-6, 0.30e-6)

# Species dry particle densities [kg m^-3] (Liu et al., 2012, 2016)
MAM4_RHO_SPEC: tuple[float, ...] = (1770.0, 1700.0, 1000.0, 1000.0, 1900.0, 2600.0)
# Species hygroscopicities kappa [-] (Petters & Kreidenweis, 2007; Liu et al., 2012, 2016)
MAM4_KAPPA_SPEC: tuple[float, ...] = (0.507, 1.0e-10, 1.0e-10, 0.14, 1.16, 0.068)
MAM4_KAPPA_POA_AGED: float = 0.10

# Surface dry deposition velocities [m s^-1] and wet scavenging coeffs [m^2 kg^-1]
# Hydrophobic Mode 3 experiences markedly weaker wet scavenging than hydrophilic Modes 0/1/2.
MAM4_V_DRY_MS: tuple[float, ...] = (0.0008, 0.0005, 0.0060, 0.0006)
MAM4_ALPHA_WET: tuple[float, ...] = (0.38, 0.22, 0.50, 0.06)

# Sea-salt emission mass split across Modes (Accum, Aitken, Coarse) (Liu et al., 2012)
MAM4_SS_EMIS_FRAC: tuple[float, float, float] = (0.135, 0.005, 0.860)

# 8-monolayer sulfate/SOA coating aging parameters (Liu et al., 2016, GMD, Sec. 2.1)
MAM4_AGING_N_CRIT: float = 8.0
MAM4_MONO_THICK_M: float = 4.76e-10         # H2SO4/SO4 monolayer thickness [m]
MAM4_AGING_TAU_FAST_S: float = 6.0 * 3600.0 # Fast-coating transfer timescale [s]
MAM4_AGING_TAU_SLOW_S: float = 5.0 * C.SECONDS_PER_DAY  # Slow background aging timescale [s]

# Nucleation critical cluster effective diameter in Aitken mode [m]
MAM4_DNUC_M: float = 0.015e-6
MAM4_AVOGADRO: float = 6.02214076e23
MAM4_K_BOLTZ: float = 1.380649e-23
MAM4_R_GAS: float = 8.314462618
MAM4_MOLAR_H2SO4_KG: float = 0.09808
MAM4_MOLAR_AIR_KG_MOL: float = 0.02897


def _mam4_mode_consts(device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Construct mode & species constant tensors on the target device/dtype."""
    import math

    sig = MAM4_SIGMA_G
    ln_s = [math.log(s) for s in sig]
    f_v = [(math.pi / 6.0) * math.exp(4.5 * l * l) for l in ln_s]
    exp_05 = [math.exp(0.5 * l * l) for l in ln_s]
    exp_20 = [math.exp(2.0 * l * l) for l in ln_s]
    exp_175 = [math.exp(1.75 * l * l) for l in ln_s]
    exp_25 = [0.5 * math.exp(2.5 * l * l) for l in ln_s]
    f2_arg = [1.0 + 0.25 * l for l in ln_s]
    # Consistent with _get_arg00_mode_consts: u_i = ln(S_mi / S_max) / ((3 / sqrt(2)) * ln(sigma_g))
    inv_sig_den_arg = [1.0 / ((3.0 / math.sqrt(2.0)) * l) for l in ln_s]

    kappa_mode_spec = torch.tensor(
        [list(MAM4_KAPPA_SPEC) for _ in range(N_MAM4_MODES)], device=device, dtype=dtype
    )
    # Liu et al. (2016): aged accumulation-mode POA is moderately hydrophilic (kappa = 0.10)
    kappa_mode_spec[MAM4_MODE_ACCUM, MAM4_IDX_POA] = MAM4_KAPPA_POA_AGED
    rho_spec = torch.tensor(MAM4_RHO_SPEC, device=device, dtype=dtype)
    dg_ref = torch.tensor(MAM4_DG_REF_M, device=device, dtype=dtype)
    # Mode reference effective particle densities [kg m^-3] when empty
    rho_mode_ref = torch.tensor([1600.0, 1700.0, 2300.0, 1300.0], device=device, dtype=dtype)
    return {
        "ln_s": torch.tensor(ln_s, device=device, dtype=dtype),
        "f_v": torch.tensor(f_v, device=device, dtype=dtype),
        "exp_05": torch.tensor(exp_05, device=device, dtype=dtype),
        "exp_20": torch.tensor(exp_20, device=device, dtype=dtype),
        "exp_175": torch.tensor(exp_175, device=device, dtype=dtype),
        "f1_arg": torch.tensor(exp_25, device=device, dtype=dtype),
        "f2_arg": torch.tensor(f2_arg, device=device, dtype=dtype),
        "inv_sig_den": torch.tensor(inv_sig_den_arg, device=device, dtype=dtype),
        "dg_ref": dg_ref,
        "dg_min": torch.tensor(MAM4_DG_MIN_M, device=device, dtype=dtype),
        "dg_max": torch.tensor(MAM4_DG_MAX_M, device=device, dtype=dtype),
        "rho_spec": rho_spec,
        "inv_rho_spec": 1.0 / rho_spec,
        "kappa_ms": kappa_mode_spec,
        "rho_mode_ref": rho_mode_ref,
        "v_dry": torch.tensor(MAM4_V_DRY_MS, device=device, dtype=dtype),
        "alpha_wet": torch.tensor(MAM4_ALPHA_WET, device=device, dtype=dtype),
    }


def init_mam4_fields(
    state: NaturalAerosolState,
    nz: int,
    n_cells: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> NaturalAerosolState:
    """Allocate zero-initialized MAM4 modal aerosol tensors `[..., Nz, N_cells]` on `state`."""
    state.mam4_num = torch.zeros((N_MAM4_MODES, nz, n_cells), device=device, dtype=dtype)
    state.mam4_q_spec = torch.zeros((N_MAM4_MODES, N_MAM4_SPEC, nz, n_cells), device=device, dtype=dtype)
    state.mam4_h2so4_gas = torch.zeros((nz, n_cells), device=device, dtype=dtype)
    state.mam4_aged_frac = torch.zeros((nz, n_cells), device=device, dtype=dtype)
    state.mam4_inp_dust_3d = torch.ones((nz, n_cells), device=device, dtype=dtype)
    return state


def ensure_mam4_state(
    state: NaturalAerosolState,
    nz: int | None = None,
    n_cells: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> NaturalAerosolState:
    """Ensure `state.mam4_*` fields are allocated with shape `[..., Nz, N_cells]`."""
    nz_t = int(nz if nz is not None else state.q_so4.shape[0])
    nc_t = int(n_cells if n_cells is not None else state.q_so4.shape[1])
    dev_t = device if device is not None else state.q_so4.device
    dt_t = dtype if dtype is not None else state.q_so4.dtype
    if (
        state.mam4_num is None
        or state.mam4_q_spec is None
        or state.mam4_h2so4_gas is None
        or state.mam4_aged_frac is None
        or state.mam4_inp_dust_3d is None
    ):
        init_mam4_fields(state, nz=nz_t, n_cells=nc_t, device=dev_t, dtype=dt_t)
    return state


def compute_mam4_mode_diameters(
    mam4_num: torch.Tensor,
    mam4_q_spec: torch.Tensor,
) -> torch.Tensor:
    """Compute MAM4 dry number-median diameters `D_g` [m] with shape `[4, Nz, N_cells]`.

    Uses `D_g = (V_dry / (N * (pi/6) * exp(4.5 ln^2 sigma_g)))^(1/3)`, clamped to
    physical mode bounds from Liu et al. (2012, 2016, Table 1).
    """
    mc = _mam4_mode_consts(mam4_q_spec.device, mam4_q_spec.dtype)
    inv_rho = mc["inv_rho_spec"].view(1, N_MAM4_SPEC, 1, 1)
    q_pos = torch.clamp(mam4_q_spec, min=0.0)
    vol_m = (q_pos * inv_rho).sum(dim=1)  # [4, Nz, N_cells]
    n_pos = torch.clamp(mam4_num, min=0.0)
    f_v = mc["f_v"].view(N_MAM4_MODES, 1, 1)
    dg_ref = mc["dg_ref"].view(N_MAM4_MODES, 1, 1)
    dg_min = mc["dg_min"].view(N_MAM4_MODES, 1, 1)
    dg_max = mc["dg_max"].view(N_MAM4_MODES, 1, 1)
    valid = (n_pos > 1.0e-12) & (vol_m > 1.0e-36)
    safe_n = torch.where(valid, n_pos, torch.ones_like(n_pos))
    safe_v = torch.where(valid, vol_m, torch.ones_like(vol_m))
    dg_raw = torch.pow(safe_v / (safe_n * f_v), 1.0 / 3.0)
    dg = torch.where(valid, dg_raw, dg_ref)
    return torch.clamp(dg, min=dg_min, max=dg_max)


def _cunningham_slip(dp_m: torch.Tensor, lambda_air_m: torch.Tensor) -> torch.Tensor:
    """Cunningham slip correction factor `C_c(D_p, lambda_a)` (Seinfeld & Pandis, 2016, Eq. 9.34)."""
    kn = (2.0 * lambda_air_m) / torch.clamp(dp_m, min=1.0e-10)
    dp_over_lam = torch.clamp(dp_m / torch.clamp(lambda_air_m, min=1.0e-12), min=0.0, max=200.0)
    return 1.0 + kn * (1.257 + 0.40 * torch.exp(-0.55 * dp_over_lam))


def _broadcast_col_2d(val: torch.Tensor | None, nz: int, n_cells: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalize optional 1D `[N_cells]` or scalar tensor into `[N_cells]` on target device/dtype."""
    if val is None:
        return torch.zeros(n_cells, device=device, dtype=dtype)
    t = val.to(device=device, dtype=dtype)
    if t.ndim == 0:
        return t.expand(n_cells).clone()
    if t.ndim == 2 and t.shape[0] == 1:
        return t[0]
    if t.ndim == 2 and t.shape[0] == nz:
        return t[0]
    return t.reshape(n_cells)


def _compute_mam4_arg00_ccn_3d(
    rho_d: torch.Tensor,
    num_m: torch.Tensor,
    q_spec: torch.Tensor,
    dg_m: torch.Tensor,
    temp_k: torch.Tensor,
    pres_pa: torch.Tensor,
    w_eff: float | torch.Tensor,
    mc: dict[str, torch.Tensor],
    max_ccn_m3: float = 5.0e9,
) -> torch.Tensor:
    """Multi-mode Abdul-Razzak & Ghan (2000) Köhler CCN activation `[Nz, N_cells]` from MAM4 state."""
    import math

    dtype = q_spec.dtype
    inv_rho = mc["inv_rho_spec"].view(1, N_MAM4_SPEC, 1, 1)
    vol_ms = torch.clamp(q_spec, min=0.0) * inv_rho  # [4, 6, Nz, N_cells]
    vol_m = vol_ms.sum(dim=1)                        # [4, Nz, N_cells]
    kappa_ms = mc["kappa_ms"].view(N_MAM4_MODES, N_MAM4_SPEC, 1, 1)
    kappa_m = torch.where(
        vol_m > 1.0e-36,
        (vol_ms * kappa_ms).sum(dim=1) / torch.clamp(vol_m, min=1.0e-36),
        torch.full_like(vol_m, 1.0e-10),
    )
    kappa_m = torch.clamp(kappa_m, min=1.0e-10, max=2.0)

    rho_a = torch.clamp(rho_d, min=0.02)
    t_c = torch.clamp(temp_k, min=200.0, max=340.0)
    p_c = torch.clamp(pres_pa, min=5000.0, max=120000.0)
    w_t = (
        torch.clamp(w_eff.to(device=q_spec.device, dtype=dtype), min=0.05, max=20.0)
        if isinstance(w_eff, torch.Tensor)
        else torch.full_like(rho_a, max(float(w_eff), 0.05))
    )
    tc_c = t_c - float(C.T_FREEZE)
    es = 611.2 * torch.exp(torch.clamp(17.67 * tc_c / torch.clamp(t_c - 29.65, min=20.0), min=-30.0, max=10.0))
    r_v = float(C.R_D / C.EPS_WATER)
    rho_w = 1000.0
    a_kel = (2.0 * 0.075) / (rho_w * r_v * t_c)
    dv = 2.11e-5 * torch.pow(t_c / float(C.T_FREEZE), 1.94) * (101325.0 / p_c)
    ka = 2.4e-2 + 7.5e-5 * tc_c
    g_grow = 1.0 / (
        (rho_w * r_v * t_c) / torch.clamp(es * dv, min=1.0e-12)
        + (float(C.L_V0) * rho_w / (ka * t_c)) * ((float(C.L_V0) / (r_v * t_c)) - 1.0)
    )
    alpha_w = torch.clamp(
        (float(C.GRAVITY) * float(C.L_V0) / (float(C.CP_D) * r_v * t_c * t_c) - float(C.GRAVITY) / (float(C.R_D) * t_c))
        * w_t,
        min=1.0e-8,
    )
    gamma_arg = (
        (p_c / torch.clamp(float(C.EPS_WATER) * es, min=1.0e-6))
        + (float(C.L_V0) ** 2) / (float(C.CP_D) * r_v * t_c * t_c)
    ) / rho_a

    aw_over_g = alpha_w / torch.clamp(g_grow, min=1.0e-15)
    zeta = (2.0 / 3.0) * a_kel * torch.sqrt(aw_over_g)
    eta_num = torch.pow(aw_over_g, 1.5) / (2.0 * math.pi * rho_w * gamma_arg)

    n_i = torch.clamp(rho_d.unsqueeze(0) * num_m, min=0.0)  # [# m^-3]
    rg_m = torch.clamp(0.5 * dg_m, min=1.0e-9)              # dry number-median radius [m]
    sm_i = (2.0 / torch.sqrt(kappa_m)) * torch.pow(a_kel.unsqueeze(0) / (3.0 * rg_m), 1.5)
    sm_sq = torch.clamp(sm_i * sm_i, min=1.0e-12)
    eta_i = eta_num.unsqueeze(0) / torch.clamp(n_i, min=1.0e-3)
    zeta_u = zeta.unsqueeze(0)
    f1_v = mc["f1_arg"].view(N_MAM4_MODES, 1, 1)
    f2_v = mc["f2_arg"].view(N_MAM4_MODES, 1, 1)
    inv_sig_den = mc["inv_sig_den"].view(N_MAM4_MODES, 1, 1)

    active_m = (n_i > 1.0) & (kappa_m > 1.0e-4)
    term_i = (f1_v * torch.pow(zeta_u / eta_i, 1.5) + f2_v * torch.pow(sm_sq / (eta_i + 3.0 * zeta_u), 0.75)) / sm_sq
    inv_smax2 = torch.where(active_m, term_i, torch.zeros_like(term_i)).sum(dim=0)
    has_any = inv_smax2 > 1.0e-6
    s_max = torch.where(has_any, torch.rsqrt(torch.clamp(inv_smax2, min=1.0e-6)), torch.full_like(inv_smax2, 1.0e-6))
    u_i = torch.log(torch.clamp(sm_i / torch.clamp(s_max.unsqueeze(0), min=1.0e-8), min=1.0e-4, max=1.0e4)) * inv_sig_den
    frac_i = 0.5 * torch.erfc(u_i)
    n_act = torch.where(has_any.unsqueeze(0) & active_m, n_i * frac_i, torch.zeros_like(n_i)).sum(dim=0)
    return torch.clamp(n_act, min=0.0, max=max_ccn_m3)


def step_mam4_microphysics_column(
    state: NaturalAerosolState,
    *,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    temp_k: torch.Tensor,
    pres_pa: torch.Tensor,
    q_v: torch.Tensor,
    rh: torch.Tensor,
    precip_rate_kgm2s: torch.Tensor,
    u10_sfc: torch.Tensor,
    f_ocean: torch.Tensor,
    f_ice: torch.Tensor,
    dt: float,
    emis_bc_kgm2s: torch.Tensor | None = None,
    emis_oc_kgm2s: torch.Tensor | None = None,
    emis_so2_kgm2s: torch.Tensor | None = None,
    emis_soa_kgm2s: torch.Tensor | None = None,
    emis_ss_kgm2s: torch.Tensor | None = None,
    emis_dust_fine_kgm2s: torch.Tensor | None = None,
    emis_dust_coarse_kgm2s: torch.Tensor | None = None,
    dms_conc_scale: float | torch.Tensor | None = None,
    q_dust_fine: torch.Tensor | None = None,
    q_dust_coarse: torch.Tensor | None = None,
    w_eff: float | torch.Tensor = 0.4,
    enable_settling: bool = True,
    enable_wet_scavenging: bool = True,
    close_mass_strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Advance MAM4 four-mode two-moment lognormal aerosols (Liu et al., 2012, 2016).

    Processes executed in exact exponential / Patankar / analytic form (zero explicit Forward Euler
    on stiff operators, zero Python loops over grid cells):
    1. Surface emissions into exact modes (BC/POA -> Mode 3 hydrophobic; SO2/DMS -> H2SO4(g);
       SOA -> surface-area-weighted Modes 0/1/3; sea salt -> Modes 0/1/2; dust -> Modes 0/2).
    2. Binary H2SO4-H2O nucleation into Aitken Mode 1 (mass + number).
    3. Fuchs-Sutugin surface-area-weighted H2SO4 condensation across Modes 0..3 (exact closure).
    4. Brownian coagulation (analytic Riccati intramodal number loss + Aitken -> Accumulation transfer).
    5. 8-monolayer sulfate/SOA coating aging of hydrophobic Mode 3 -> hydrophilic Mode 0 (Liu et al., 2016).
    6. Size-dependent Stokes-Cunningham implicit settling & hygroscopicity-aware wet scavenging.
    7. Synchronization of bulk `q_*`, `f_bc_phil`, 550 nm `aod_*`, multi-mode ARG00 `ccn_aero_*`,
       sulfate-aged dust INP factor `mam4_inp_dust_3d`, and deposition fluxes.

    AOBA Formulation Sec. 10.4 (MAM4 Modal Aerosol Upgrade).
    """
    import math

    from aoba.microphysics import compute_sulfate_aged_dust_inp_factor

    nz, n_cells = int(rho_d.shape[0]), int(rho_d.shape[1])
    ensure_mam4_state(state, nz=nz, n_cells=n_cells, device=rho_d.device, dtype=rho_d.dtype)
    assert state.mam4_num is not None
    assert state.mam4_q_spec is not None
    assert state.mam4_h2so4_gas is not None

    # Operate in the modal state's dtype so float64 box tests achieve < 1e-12 closure
    work_dtype = state.mam4_q_spec.dtype
    dev = state.mam4_q_spec.device
    dt_f = max(float(dt), 0.0)
    mc = _mam4_mode_consts(dev, work_dtype)

    num_m = torch.clamp(state.mam4_num.to(device=dev, dtype=work_dtype), min=0.0).clone()
    q_spec = torch.clamp(state.mam4_q_spec.to(device=dev, dtype=work_dtype), min=0.0).clone()
    h2so4 = torch.clamp(state.mam4_h2so4_gas.to(device=dev, dtype=work_dtype), min=0.0).clone()

    rho_w = torch.clamp(rho_d.to(device=dev, dtype=work_dtype), min=1.0e-6)
    dz_w = torch.clamp(dz_c.to(device=dev, dtype=work_dtype), min=1.0e-3)
    if dz_w.ndim == 1:
        dz_w = dz_w.unsqueeze(1).expand(nz, n_cells)
    m_k = torch.clamp(rho_w * dz_w, min=1.0e-6)  # [Nz, N_cells]
    t_w = torch.clamp(temp_k.to(device=dev, dtype=work_dtype), min=150.0, max=360.0)
    p_w = torch.clamp(pres_pa.to(device=dev, dtype=work_dtype), min=100.0, max=1.5e5)
    rh_w = torch.clamp(rh.to(device=dev, dtype=work_dtype), min=0.0, max=1.0)
    _ = q_v

    precip_2d = torch.clamp(_broadcast_col_2d(precip_rate_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    u10_2d = torch.clamp(_broadcast_col_2d(u10_sfc, nz, n_cells, dev, work_dtype), min=0.0, max=40.0)
    f_ocn_2d = torch.clamp(_broadcast_col_2d(f_ocean, nz, n_cells, dev, work_dtype), min=0.0, max=1.0)
    f_ice_2d = torch.clamp(_broadcast_col_2d(f_ice, nz, n_cells, dev, work_dtype), min=0.0, max=1.0)
    open_ocn = f_ocn_2d * (1.0 - f_ice_2d)

    # ------------------------------------------------------------------
    # 1. Surface emissions into exact modes
    # ------------------------------------------------------------------
    e_bc = torch.clamp(_broadcast_col_2d(emis_bc_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    e_poa = torch.clamp(_broadcast_col_2d(emis_oc_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    e_so2 = torch.clamp(_broadcast_col_2d(emis_so2_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    e_soa = torch.clamp(_broadcast_col_2d(emis_soa_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    e_df = torch.clamp(_broadcast_col_2d(emis_dust_fine_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    e_dc = torch.clamp(_broadcast_col_2d(emis_dust_coarse_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)

    if emis_ss_kgm2s is not None:
        e_ss = torch.clamp(_broadcast_col_2d(emis_ss_kgm2s, nz, n_cells, dev, work_dtype), min=0.0)
    else:
        tc_sfc = torch.clamp(t_w[0] - 273.15, min=-2.0, max=35.0)
        f_sst = torch.clamp(0.3 + tc_sfc * (0.1 + tc_sfc * (-0.0076 + 0.00021 * tc_sfc)), min=0.1, max=4.0)
        # Zero wind gives strictly zero emission in standalone/box mode (no hidden gustiness floor)
        e_ss = open_ocn * SEASALT_C0 * f_sst * torch.pow(u10_2d, 3.41)

    if dms_conc_scale is not None:
        tc_sfc = torch.clamp(t_w[0] - 273.15, min=-2.0, max=35.0)
        sc_dms = DMS_SC_A + tc_sfc * (DMS_SC_B + tc_sfc * (DMS_SC_C + tc_sfc * (DMS_SC_D + tc_sfc * DMS_SC_E)))
        kw_dms = DMS_KW_COEFF * (u10_2d * u10_2d) * torch.sqrt(660.0 / torch.clamp(sc_dms, min=50.0))
        dms_base_nm = 2.4 + 1.8 * torch.exp(-((tc_sfc - 10.0) / 12.0) ** 2) + 3.8 * torch.exp(-((tc_sfc - 2.0) / 8.0) ** 2)
        dms_scale = (
            torch.clamp(dms_conc_scale.to(device=dev, dtype=work_dtype), min=0.0)
            if isinstance(dms_conc_scale, torch.Tensor)
            else max(float(dms_conc_scale), 0.0)
        )
        e_dms_so4 = open_ocn * (dms_base_nm * dms_scale * 1.0e-6) * kw_dms * DMS_TO_SO4_YIELD * M_SO4_KG_MOL
        e_so2 = e_so2 + e_dms_so4

    # Single-particle reference masses [kg] for emission number calculations
    f_v_host = mc["f_v"]
    dg_ref_host = mc["dg_ref"]
    rho_s_host = mc["rho_spec"]

    def _m_part_ref(mode: int, spec: int) -> torch.Tensor:
        return rho_s_host[spec] * f_v_host[mode] * (dg_ref_host[mode] ** 3)

    inv_mk0 = dt_f / m_k[0]
    if dt_f > 0.0:
        # Primary BC & POA -> Mode 3 (hydrophobic)
        dq_bc_e = e_bc * inv_mk0
        dq_poa_e = e_poa * inv_mk0
        q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_BC, 0] = q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_BC, 0] + dq_bc_e
        q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_POA, 0] = q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_POA, 0] + dq_poa_e
        num_m[MAM4_MODE_PRIMARY_C, 0] = (
            num_m[MAM4_MODE_PRIMARY_C, 0]
            + dq_bc_e / _m_part_ref(MAM4_MODE_PRIMARY_C, MAM4_IDX_BC)
            + dq_poa_e / _m_part_ref(MAM4_MODE_PRIMARY_C, MAM4_IDX_POA)
        )
        # SO2 / DMS -> gas-phase H2SO4 (SO4-equivalent mass)
        h2so4[0] = h2so4[0] + e_so2 * inv_mk0
        # Sea salt -> Modes (0, 1, 2)
        dq_ss_tot = e_ss * inv_mk0
        for mode_idx, frac in zip((MAM4_MODE_ACCUM, MAM4_MODE_AITKEN, MAM4_MODE_COARSE), MAM4_SS_EMIS_FRAC):
            dq_m = dq_ss_tot * frac
            q_spec[mode_idx, MAM4_IDX_SS, 0] = q_spec[mode_idx, MAM4_IDX_SS, 0] + dq_m
            num_m[mode_idx, 0] = num_m[mode_idx, 0] + dq_m / _m_part_ref(mode_idx, MAM4_IDX_SS)
        # Dust fine -> Mode 0, Dust coarse -> Mode 2
        dq_df = e_df * inv_mk0
        dq_dc = e_dc * inv_mk0
        q_spec[MAM4_MODE_ACCUM, MAM4_IDX_DUST, 0] = q_spec[MAM4_MODE_ACCUM, MAM4_IDX_DUST, 0] + dq_df
        num_m[MAM4_MODE_ACCUM, 0] = num_m[MAM4_MODE_ACCUM, 0] + dq_df / _m_part_ref(MAM4_MODE_ACCUM, MAM4_IDX_DUST)
        q_spec[MAM4_MODE_COARSE, MAM4_IDX_DUST, 0] = q_spec[MAM4_MODE_COARSE, MAM4_IDX_DUST, 0] + dq_dc
        num_m[MAM4_MODE_COARSE, 0] = num_m[MAM4_MODE_COARSE, 0] + dq_dc / _m_part_ref(MAM4_MODE_COARSE, MAM4_IDX_DUST)

    # ------------------------------------------------------------------
    # 2 & 3. Mode diameters, Fuchs-Sutugin condensation & H2SO4-H2O nucleation
    # ------------------------------------------------------------------
    dg_m = compute_mam4_mode_diameters(num_m, q_spec)  # [4, Nz, N_cells]

    # H2SO4 vapor diffusivity [m^2 s^-1], thermal speed [m s^-1], mean free path [m]
    dv_h2so4 = 0.08e-4 * torch.pow(t_w / 273.15, 1.75) * (101325.0 / p_w)
    c_th = torch.sqrt((8.0 * MAM4_R_GAS * t_w) / (math.pi * MAM4_MOLAR_H2SO4_KG))
    lam_g = (3.0 * dv_h2so4) / torch.clamp(c_th, min=1.0)
    ds_m = dg_m * mc["exp_20"].view(N_MAM4_MODES, 1, 1)  # surface-area-weighted diameter [m]
    kn_g = (2.0 * lam_g.unsqueeze(0)) / torch.clamp(ds_m, min=1.0e-10)
    alpha_acc = 0.65
    beta_fs = (0.75 * alpha_acc * (1.0 + kn_g)) / (kn_g * kn_g + kn_g + 0.283 * kn_g * alpha_acc + 0.75 * alpha_acc)
    # First-order condensation sink [s^-1] per mode
    k_cond_m = (
        2.0
        * math.pi
        * dv_h2so4.unsqueeze(0)
        * rho_w.unsqueeze(0)
        * torch.clamp(num_m, min=0.0)
        * dg_m
        * mc["exp_05"].view(N_MAM4_MODES, 1, 1)
        * beta_fs
    )  # [4, Nz, N_cells]
    k_cond_tot = k_cond_m.sum(dim=0)

    # Condense surface-emitted SOA across Modes (0, 1, 3) weighted by condensation sink
    if dt_f > 0.0:
        dq_soa_e = e_soa * inv_mk0  # [N_cells]
        k0, k1, k3 = k_cond_m[MAM4_MODE_ACCUM, 0], k_cond_m[MAM4_MODE_AITKEN, 0], k_cond_m[MAM4_MODE_PRIMARY_C, 0]
        k_soa_sum = k0 + k1 + k3
        has_k = k_soa_sum > 1.0e-18
        safe_k = torch.clamp(k_soa_sum, min=1.0e-18)
        w0 = torch.where(has_k, k0 / safe_k, torch.full_like(k0, 0.70))
        w1 = torch.where(has_k, k1 / safe_k, torch.full_like(k1, 0.15))
        w3 = torch.where(has_k, torch.clamp(1.0 - w0 - w1, min=0.0), torch.full_like(k3, 0.15))
        dq_s0 = dq_soa_e * w0
        dq_s1 = dq_soa_e * w1
        dq_s3 = dq_soa_e - dq_s0 - dq_s1
        q_spec[MAM4_MODE_ACCUM, MAM4_IDX_SOA, 0] = q_spec[MAM4_MODE_ACCUM, MAM4_IDX_SOA, 0] + dq_s0
        q_spec[MAM4_MODE_AITKEN, MAM4_IDX_SOA, 0] = q_spec[MAM4_MODE_AITKEN, MAM4_IDX_SOA, 0] + dq_s1
        q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_SOA, 0] = q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_SOA, 0] + dq_s3
        _ = w3

    # Binary H2SO4-H2O nucleation rate (Vehkamäki et al., 2002 simplified parameterization):
    # peaks in the cold upper troposphere (T < 265 K) while allowing condensation coating in the warm BL.
    c_h2so4_cm3 = (rho_w * h2so4 * MAM4_AVOGADRO) / (M_SO4_KG_MOL * 1.0e6)
    f_t_nuc = torch.exp(torch.clamp((265.0 - t_w) / 15.0, min=-4.0, max=4.0))
    f_rh_nuc = torch.pow(torch.clamp(rh_w, min=0.05, max=1.0), 1.5)
    c_ratio = torch.clamp(c_h2so4_cm3 / 1.0e7, min=0.0, max=1.0e3)
    j_nuc_m3s = torch.where(
        c_h2so4_cm3 > 1.0e5,
        1.0e6 * f_t_nuc * f_rh_nuc * (c_ratio * c_ratio),  # [# m^-3 s^-1]
        torch.zeros_like(c_h2so4_cm3),
    )
    m_crit_nuc = float(MAM4_RHO_SPEC[MAM4_IDX_SO4] * (math.pi / 6.0) * (MAM4_DNUC_M ** 3))
    dm_h2so4_m3 = torch.clamp(rho_w * h2so4, min=0.0)
    k_nuc = torch.where(
        dm_h2so4_m3 > 1.0e-30,
        torch.clamp((j_nuc_m3s * m_crit_nuc) / torch.clamp(dm_h2so4_m3, min=1.0e-30), min=0.0, max=5.0e-4),
        torch.zeros_like(dm_h2so4_m3),
    )

    k_tot = k_cond_tot + k_nuc
    dq_nuc_3d = torch.zeros_like(h2so4)
    dq_cond_tot_3d = torch.zeros_like(h2so4)
    if dt_f > 0.0:
        has_sink = (k_tot > 1.0e-30) & (h2so4 > 0.0)
        safe_ktot = torch.where(has_sink, k_tot, torch.ones_like(k_tot))
        alpha_h2so4 = -torch.expm1(-torch.clamp(k_tot * dt_f, min=0.0, max=40.0))
        dq_loss = torch.where(has_sink, h2so4 * alpha_h2so4, torch.zeros_like(h2so4))
        h2so4 = torch.clamp(h2so4 - dq_loss, min=0.0)
        dq_cond_m = dq_loss.unsqueeze(0) * (k_cond_m / safe_ktot.unsqueeze(0))
        dq_nuc_3d = torch.clamp(dq_loss - dq_cond_m.sum(dim=0), min=0.0)
        # Ensure exact sum == dq_loss even when k_nuc == 0
        if close_mass_strict:
            # Attribute any floating-point residual in dq_nuc_3d when k_nuc==0 to Accumulation mode
            no_nuc = k_nuc <= 0.0
            res_no_nuc = torch.where(no_nuc, dq_nuc_3d, torch.zeros_like(dq_nuc_3d))
            dq_nuc_3d = torch.where(no_nuc, torch.zeros_like(dq_nuc_3d), dq_nuc_3d)
            dq_cond_m[MAM4_MODE_ACCUM] = dq_cond_m[MAM4_MODE_ACCUM] + res_no_nuc
        q_spec[:, MAM4_IDX_SO4] = q_spec[:, MAM4_IDX_SO4] + dq_cond_m
        q_spec[MAM4_MODE_AITKEN, MAM4_IDX_SO4] = q_spec[MAM4_MODE_AITKEN, MAM4_IDX_SO4] + dq_nuc_3d
        num_m[MAM4_MODE_AITKEN] = num_m[MAM4_MODE_AITKEN] + dq_nuc_3d / m_crit_nuc
        dq_cond_tot_3d = dq_cond_m.sum(dim=0)

    # ------------------------------------------------------------------
    # 4. Brownian coagulation (analytic Riccati intramodal + Aitken -> Accum)
    # ------------------------------------------------------------------
    dg_m = compute_mam4_mode_diameters(num_m, q_spec)
    # Sutherland dynamic air viscosity [kg m^-1 s^-1] & mean free path [m]
    mu_air = 1.716e-5 * torch.pow(t_w / 273.15, 1.5) * (273.15 + 110.4) / (t_w + 110.4)
    lam_air = (2.0 * mu_air) / torch.clamp(p_w * torch.sqrt((8.0 * MAM4_MOLAR_AIR_KG_MOL) / (math.pi * MAM4_R_GAS * t_w)), min=1.0e-12)
    cc_m = _cunningham_slip(dg_m, lam_air.unsqueeze(0))
    d_part = (MAM4_K_BOLTZ * t_w.unsqueeze(0) * cc_m) / (3.0 * math.pi * mu_air.unsqueeze(0) * torch.clamp(dg_m, min=1.0e-10))

    if dt_f > 0.0:
        # Intramodal coagulation: K_mm = 4 * pi * D_p * d_g * exp(ln^2(sigma_g)) -> exact Riccati
        k_intra = 4.0 * math.pi * d_part * dg_m * torch.exp((mc["ln_s"] ** 2).view(N_MAM4_MODES, 1, 1))
        num_m = num_m / (1.0 + k_intra * rho_w.unsqueeze(0) * num_m * dt_f)

        # Intermodal Aitken (1) -> Accumulation (0): K_10 = 2 * pi * (D1 + D0) * (dg1 + dg0)
        k_10 = (
            2.0
            * math.pi
            * (d_part[MAM4_MODE_AITKEN] + d_part[MAM4_MODE_ACCUM])
            * (dg_m[MAM4_MODE_AITKEN] + dg_m[MAM4_MODE_ACCUM])
        )
        rate_10 = k_10 * rho_w * num_m[MAM4_MODE_ACCUM]
        alpha_10 = -torch.expm1(-torch.clamp(rate_10 * dt_f, min=0.0, max=40.0))
        dn_10 = num_m[MAM4_MODE_AITKEN] * alpha_10
        num_m[MAM4_MODE_AITKEN] = torch.clamp(num_m[MAM4_MODE_AITKEN] - dn_10, min=0.0)
        for s_idx in (MAM4_IDX_SO4, MAM4_IDX_SOA, MAM4_IDX_SS):
            dq_10 = q_spec[MAM4_MODE_AITKEN, s_idx] * alpha_10
            q_spec[MAM4_MODE_AITKEN, s_idx] = torch.clamp(q_spec[MAM4_MODE_AITKEN, s_idx] - dq_10, min=0.0)
            q_spec[MAM4_MODE_ACCUM, s_idx] = q_spec[MAM4_MODE_ACCUM, s_idx] + dq_10

    # ------------------------------------------------------------------
    # 5. 8-Monolayer sulfate/SOA coating aging: Mode 3 -> Mode 0 (Liu et al., 2016)
    # ------------------------------------------------------------------
    inv_rho = mc["inv_rho_spec"]
    h_crit = MAM4_AGING_N_CRIT * MAM4_MONO_THICK_M
    dp_3 = torch.clamp(dg_m[MAM4_MODE_PRIMARY_C], min=MAM4_DG_MIN_M[MAM4_MODE_PRIMARY_C])
    u_shell = (2.0 * h_crit) / dp_3
    # Exact overflow- and cancellation-free (1 + u)^3 - 1 = u*(3 + u*(3 + u))
    r_v_crit = u_shell * (3.0 + u_shell * (3.0 + u_shell))
    v_core = (
        q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_BC] * inv_rho[MAM4_IDX_BC]
        + q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_POA] * inv_rho[MAM4_IDX_POA]
    )
    v_coat = (
        q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_SO4] * inv_rho[MAM4_IDX_SO4]
        + q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_SOA] * inv_rho[MAM4_IDX_SOA]
    )
    # Include ambient gas-phase H2SO4 uptake potential on Mode-3 fraction via coating volume
    v_req = v_core * r_v_crit
    f_coat = torch.where(
        v_core > 1.0e-36,
        v_coat / torch.clamp(v_req, min=1.0e-36),
        torch.zeros_like(v_core),
    )
    f_coat_cl = torch.clamp(f_coat, min=0.0, max=4.0)
    k_age = (1.0 / MAM4_AGING_TAU_SLOW_S) + (1.0 / MAM4_AGING_TAU_FAST_S) * torch.clamp(f_coat, min=0.0, max=1.0)
    alpha_age = (
        -torch.expm1(-torch.clamp(k_age * dt_f, min=0.0, max=40.0))
        if dt_f > 0.0
        else torch.zeros_like(k_age)
    )
    dq_aged_bc_3d = q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_BC] * alpha_age
    if dt_f > 0.0:
        for s_idx in (MAM4_IDX_SO4, MAM4_IDX_BC, MAM4_IDX_POA, MAM4_IDX_SOA):
            dq_a = q_spec[MAM4_MODE_PRIMARY_C, s_idx] * alpha_age
            q_spec[MAM4_MODE_PRIMARY_C, s_idx] = torch.clamp(q_spec[MAM4_MODE_PRIMARY_C, s_idx] - dq_a, min=0.0)
            q_spec[MAM4_MODE_ACCUM, s_idx] = q_spec[MAM4_MODE_ACCUM, s_idx] + dq_a
        dn_a = num_m[MAM4_MODE_PRIMARY_C] * alpha_age
        num_m[MAM4_MODE_PRIMARY_C] = torch.clamp(num_m[MAM4_MODE_PRIMARY_C] - dn_a, min=0.0)
        num_m[MAM4_MODE_ACCUM] = num_m[MAM4_MODE_ACCUM] + dn_a

    # ------------------------------------------------------------------
    # 6. Size-dependent Stokes-Cunningham settling & wet scavenging
    # ------------------------------------------------------------------
    dg_m = compute_mam4_mode_diameters(num_m, q_spec)
    dep_dry_ms = torch.zeros((N_MAM4_MODES, N_MAM4_SPEC, n_cells), device=dev, dtype=work_dtype)
    dep_wet_ms = torch.zeros((N_MAM4_MODES, N_MAM4_SPEC, n_cells), device=dev, dtype=work_dtype)

    if enable_settling and dt_f > 0.0:
        m_mode = q_spec.sum(dim=1)  # [4, Nz, N_cells]
        v_mode = (q_spec * inv_rho.view(1, N_MAM4_SPEC, 1, 1)).sum(dim=1)
        rho_eff_m = torch.where(
            v_mode > 1.0e-36,
            m_mode / torch.clamp(v_mode, min=1.0e-36),
            mc["rho_mode_ref"].view(N_MAM4_MODES, 1, 1),
        )
        d_settle = torch.clamp(dg_m * mc["exp_175"].view(N_MAM4_MODES, 1, 1), max=12.0e-6)
        cc_set = _cunningham_slip(d_settle, lam_air.unsqueeze(0))
        v_settle = (rho_eff_m * d_settle * d_settle * float(C.GRAVITY) * cc_set) / (18.0 * mu_air.unsqueeze(0))
        v_dry_v = mc["v_dry"].view(N_MAM4_MODES, 1)

        # Batched top-down unconditionally stable implicit settling across all 4 modes x 6 species
        flux_q = torch.zeros((N_MAM4_MODES, N_MAM4_SPEC, n_cells), device=dev, dtype=work_dtype)
        flux_n = torch.zeros((N_MAM4_MODES, n_cells), device=dev, dtype=work_dtype)
        q_out = torch.empty_like(q_spec)
        n_out = torch.empty_like(num_m)
        for k in range(nz - 1, -1, -1):
            v_bot = (v_settle[:, k, :] + v_dry_v) if k == 0 else v_settle[:, k, :]  # [4, N_cells]
            sink = dt_f * rho_w[k].unsqueeze(0) * v_bot
            denom = m_k[k].unsqueeze(0) + sink
            n_k = (m_k[k].unsqueeze(0) * num_m[:, k, :] + dt_f * flux_n) / denom
            flux_n = rho_w[k].unsqueeze(0) * v_bot * n_k
            n_out[:, k, :] = n_k
            q_k = (m_k[k].unsqueeze(0).unsqueeze(0) * q_spec[:, :, k, :] + dt_f * flux_q) / denom.unsqueeze(1)
            flux_q = rho_w[k].unsqueeze(0).unsqueeze(0) * v_bot.unsqueeze(1) * q_k
            q_out[:, :, k, :] = q_k
        dep_dry_ms = flux_q
        q_spec = torch.clamp(q_out, min=0.0)
        num_m = torch.clamp(n_out, min=0.0)

    if enable_wet_scavenging and dt_f > 0.0:
        z_rel_k = torch.cumsum(dz_w, dim=0) - 0.5 * dz_w
        u_z = torch.clamp(z_rel_k / 14000.0, min=0.0, max=1.0)
        w_wash = torch.where(
            z_rel_k < 14000.0,
            torch.exp(-4.0 * u_z * u_z) * (1.0 - u_z),
            torch.zeros_like(u_z),
        )  # [Nz, N_cells]
        alpha_m = mc["alpha_wet"].view(N_MAM4_MODES, 1, 1).expand(N_MAM4_MODES, nz, n_cells).clone()
        # Slight scavenging enhancement for partially coated Mode 3, still << Mode 0 (0.38)
        alpha_m[MAM4_MODE_PRIMARY_C] = MAM4_ALPHA_WET[MAM4_MODE_PRIMARY_C] * (1.0 + 0.25 * f_coat_cl)
        wash_arg = torch.clamp(alpha_m * precip_2d.unsqueeze(0).unsqueeze(0) * w_wash.unsqueeze(0) * dt_f, min=0.0, max=20.0)
        wash_frac = -torch.expm1(-wash_arg)  # [4, Nz, N_cells]
        dq_wet = q_spec * wash_frac.unsqueeze(1)
        q_spec = torch.clamp(q_spec - dq_wet, min=0.0)
        num_m = torch.clamp(num_m * (1.0 - wash_frac), min=0.0)
        dep_wet_ms = (m_k.unsqueeze(0).unsqueeze(0) * dq_wet).sum(dim=2) / max(dt_f, 1.0e-12)

    # ------------------------------------------------------------------
    # 7. Synchronize state fields, 550 nm AOD, multi-mode ARG00 CCN & INP
    # ------------------------------------------------------------------
    out_dtype = state.q_ss.dtype
    state.mam4_num = num_m
    state.mam4_q_spec = q_spec
    state.mam4_h2so4_gas = h2so4
    state.mam4_aged_frac = alpha_age.to(dtype=out_dtype)

    q_ss_b = q_spec[:, MAM4_IDX_SS].sum(dim=0)
    q_so4_b = q_spec[:, MAM4_IDX_SO4].sum(dim=0)
    q_bc_b = q_spec[:, MAM4_IDX_BC].sum(dim=0)
    q_oc_b = (q_spec[:, MAM4_IDX_POA] + q_spec[:, MAM4_IDX_SOA]).sum(dim=0)
    q_dust_b = q_spec[:, MAM4_IDX_DUST].sum(dim=0)

    state.q_ss = q_ss_b.to(dtype=out_dtype)
    state.q_so4 = q_so4_b.to(dtype=out_dtype)
    state.q_bc = q_bc_b.to(dtype=out_dtype)
    state.q_oc = q_oc_b.to(dtype=out_dtype)

    bc_accum = q_spec[MAM4_MODE_ACCUM, MAM4_IDX_BC]
    state.f_bc_phil = torch.where(
        q_bc_b > 1.0e-30,
        torch.clamp(bc_accum / torch.clamp(q_bc_b, min=1.0e-30), min=0.0, max=1.0),
        torch.zeros_like(q_bc_b),
    ).to(dtype=out_dtype)

    # 550 nm AOD (with hygroscopic growth)
    f_ss_h, f_so4_h, _, f_oc_h = compute_hygroscopic_growth(rh_w.to(dtype=out_dtype))
    m_k_o = m_k.to(dtype=out_dtype)
    state.aod_ss = MEE_SS_550 * (m_k_o * state.q_ss * f_ss_h).sum(dim=0)
    state.aod_so4 = MEE_SO4_550 * (m_k_o * state.q_so4 * f_so4_h).sum(dim=0)
    state.aod_bc = MEE_BC_550 * (m_k_o * state.q_bc).sum(dim=0)
    state.aod_oc = MEE_OC_550 * (m_k_o * state.q_oc * f_oc_h).sum(dim=0)
    aod_dust_mam4 = (600.0 * (m_k_o * q_dust_b.to(dtype=out_dtype))).sum(dim=0)

    # Multi-mode ARG00 Köhler CCN activation
    dg_final = compute_mam4_mode_diameters(num_m, q_spec)
    ccn_3d = _compute_mam4_arg00_ccn_3d(
        rho_d=rho_w,
        num_m=num_m,
        q_spec=q_spec,
        dg_m=dg_final,
        temp_k=t_w,
        pres_pa=p_w,
        w_eff=w_eff,
        mc=mc,
    )
    ccn_3d_out = torch.clamp(ccn_3d.to(dtype=out_dtype), min=0.0, max=5.0e9)
    state.ccn_aero_3d_m3 = ccn_3d_out
    state.ccn_aero_m3 = ccn_3d_out[0]

    # Sulfate-aged dust INP modulation factor (combines prognostic MAM4 dust & optional external dust)
    q_dust_eff = q_dust_b
    if q_dust_fine is not None:
        q_dust_eff = torch.maximum(q_dust_eff, torch.clamp(q_dust_fine.to(device=dev, dtype=work_dtype), min=0.0))
    if q_dust_coarse is not None:
        q_dust_eff = q_dust_eff + torch.clamp(q_dust_coarse.to(device=dev, dtype=work_dtype), min=0.0)
    q_so4_on_dust = q_spec[MAM4_MODE_ACCUM, MAM4_IDX_SO4] + q_spec[MAM4_MODE_COARSE, MAM4_IDX_SO4]
    state.mam4_inp_dust_3d = compute_sulfate_aged_dust_inp_factor(q_dust_eff, q_so4_on_dust, t_w).to(dtype=out_dtype)
    state.inp_bc_3d = torch.clamp(state.q_bc * 5.0e8, min=0.0, max=2.0)

    # Deposition diagnostics
    dep_tot_s = (dep_dry_ms + dep_wet_ms).sum(dim=0)  # [6, N_cells]
    dep_dry_s = dep_dry_ms.sum(dim=0)
    dep_wet_s = dep_wet_ms.sum(dim=0)
    state.dep_bc_kgm2s = dep_tot_s[MAM4_IDX_BC].to(dtype=out_dtype)

    safe_dt = max(dt_f, 1.0e-12)
    return {
        "dep_so4_kgm2s": dep_tot_s[MAM4_IDX_SO4],
        "dep_bc_kgm2s": dep_tot_s[MAM4_IDX_BC],
        "dep_poa_kgm2s": dep_tot_s[MAM4_IDX_POA],
        "dep_soa_kgm2s": dep_tot_s[MAM4_IDX_SOA],
        "dep_ss_kgm2s": dep_tot_s[MAM4_IDX_SS],
        "dep_dust_kgm2s": dep_tot_s[MAM4_IDX_DUST],
        "dep_dry_bc_kgm2s": dep_dry_s[MAM4_IDX_BC],
        "dep_wet_bc_kgm2s": dep_wet_s[MAM4_IDX_BC],
        "dep_dry_dust_kgm2s": dep_dry_s[MAM4_IDX_DUST],
        "dep_wet_dust_kgm2s": dep_wet_s[MAM4_IDX_DUST],
        "nuc_so4_kgm2s": (m_k * dq_nuc_3d).sum(dim=0) / safe_dt,
        "h2so4_cond_kgm2s": (m_k * dq_cond_tot_3d).sum(dim=0) / safe_dt,
        "aged_bc_kgm2s": (m_k * dq_aged_bc_3d).sum(dim=0) / safe_dt,
        "aod_dust_mam4": aod_dust_mam4,
        "dg_m": dg_final,
    }
