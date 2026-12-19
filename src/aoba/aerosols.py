"""Map-Free Natural Aerosols: Sea Salt, Marine DMS Sulfate, and Wildfire Carbonaceous Smoke (BC/OC).

Extends AOBA's prognostic mineral dust (`dust.py`) with 4 fully interactive, map-free natural
aerosol mass mixing ratios `[Nz, N_cells]` [kg kg^-1] (`enable_natural_aerosols = false` by default):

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

AOBA Formulation Reference: Sec. 10.4, Eq. (10.4) (Natural Sea-Salt, DMS Sulfate, Wildfire BC/OC & BVOC SOA).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_elem_metal,
    dispatch_aerosol_bc_aging_arg00_ccn_metal,
    dispatch_natural_aerosol_4sp_metal,
    get_active_gpu_backend,
)
from aoba.surface import SURF_OCEAN

# Sea-salt emission & removal (Jaeglé et al., 2011, Eq. 4)
SEASALT_C0: float = 2.35e-13        # Base mass flux prefactor [kg m^-2 s^-1 (m/s)^-3.41] at synoptic-resolving <=120 km grid
SEASALT_V_SETTLE: float = 0.004    # Effective gravitational settling speed [m s^-1]
SEASALT_V_DRY: float = 0.005       # Surface dry deposition velocity [m s^-1]
SEASALT_WET_SCAV: float = 0.35     # Below-cloud wet scavenging [m^2 kg^-1] (Croft et al., 2010)

# Marine DMS -> SO4 emission & oxidation (Kloster et al., 2006; Orr et al., 2017 Table 1)
DMS_SC_A: float = 2855.7
DMS_SC_B: float = -177.63
DMS_SC_C: float = 6.0438
DMS_SC_D: float = -0.11645
DMS_SC_E: float = 0.00094743
DMS_KW_COEFF: float = 6.97e-7      # Wanninkhof (2014) transfer prefactor [m s^-1 / (m/s)^2]
DMS_TO_SO4_YIELD: float = 0.75     # Fraction of oxidized marine DMS yielding nss-SO4 particles (Kloster et al., 2006; Quinn et al., 2017) [-]
M_SO4_KG_MOL: float = 0.09606      # Molar mass of SO4^2- [kg mol^-1]
SO4_V_SETTLE: float = 0.0004       # Fine-mode sulfate settling speed [m s^-1]
SO4_V_DRY: float = 0.0004          # Sulfate dry deposition velocity [m s^-1]
SO4_WET_SCAV: float = 0.18         # Hygroscopic sulfate wet scavenging [m^2 kg^-1]

# Wildfire BC & OC removal (fine carbonaceous smoke)
BC_V_SETTLE: float = 0.0002        # Fine BC settling speed [m s^-1]
BC_V_DRY: float = 0.0010           # BC dry deposition velocity [m s^-1]
BC_WET_SCAV: float = 0.30          # Hydrophobic->aged BC wet scavenging [m^2 kg^-1]
BC_AGE_TAU_S: float = 1.5 * C.SECONDS_PER_DAY  # Hydrophobic -> hydrophilic BC coating timescale (~1.5 d)
BC_FIRE_PHIL_INIT: float = 0.20    # Fresh wildfire BC hydrophilic coated fraction [-]
BC_ANTHRO_PHIL_INIT: float = 0.15  # Fresh anthropogenic/fossil BC hydrophilic fraction [-]
OC_WET_SCAV: float = 0.25          # Partially hydrophilic OC wet scavenging [m^2 kg^-1]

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
BVOC_SOA_BASE_KGM2S: float = 3.6e-10  # Pre-industrial biogenic SOA source (~65-80 Tg SOA/yr; AeroCom Phase II)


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


def init_natural_aerosol_state(
    nz: int,
    n_cells: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> NaturalAerosolState:
    """Initialize zero/clean 3D natural aerosol state."""
    z3 = torch.zeros((nz, n_cells), device=device, dtype=dtype)
    z2 = torch.zeros(n_cells, device=device, dtype=dtype)
    return NaturalAerosolState(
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
        (0.65, 7.0e-8, 1.8, 1770.0),
        (0.16, 4.5e-8, 1.8, 1400.0),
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
    # Bimodal sea-spray partitioning (Quinn et al., 2017; Grythe et al., 2014): 0.25% film-drop accumulation + 99.75% coarse jet-drop
    q_list = [0.0025 * q_ss_pos, 0.9975 * q_ss_pos, q_so4, q_oc, q_bc_eff]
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
) -> torch.Tensor:
    """Map-free biogenic terpene/isoprene -> SOA mass source (Guenther et al., 2012 MEGAN; Tunved et al., 2006)."""
    from aoba.surface import SURF_LAND

    is_land = (surf_type == SURF_LAND).to(lai_cell.dtype)
    f_canopy = 1.0 - torch.exp(-0.5 * torch.clamp(lai_cell, min=0.0))
    # Monoterpene/isoprene Arrhenius response centered at 303.15 K (clamped to avoid extremes)
    t_c = torch.clamp(t_canopy_k - 273.15, min=-20.0, max=48.0)
    f_temp = torch.maximum(
        torch.exp(torch.clamp(0.09 * (t_c - 30.0), min=-5.0, max=2.0)),
        0.18 * torch.sigmoid((t_c - 2.0) / 4.0),
    )
    # Light-dependent (isoprene) + dark-pool (monoterpene) blend
    par_pos = torch.clamp(sw_par_wm2, min=0.0)
    f_light = 0.35 + 0.65 * (par_pos / (par_pos + 120.0))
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

    # 1. Jaeglé et al. (2011, Eq. 4) SST-dependent sea-salt source [kg m^-2 s^-1]
    f_sst = torch.clamp(0.3 + tc * (0.1 + tc * (-0.0076 + 0.00021 * tc)), min=0.1, max=4.0)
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
    nz = q.shape[0]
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

    # 2. Mass-conserving dynamic-height PBL turbulent mixing (900-2200 m)
    n_mix = min(8, nz - 1)
    if n_mix > 0:
        u_st = torch.clamp(u_star_cell, min=0.05)
        h_pbl = torch.clamp(900.0 + 900.0 * u_st, min=900.0, max=2200.0)
        z_rel = [0.5 * dz_c[0]]
        for k in range(1, n_mix + 1):
            z_rel.append(z_rel[-1] + 0.5 * (dz_c[k - 1] + dz_c[k]))
        for k in range(n_mix):
            z_int = 0.5 * (z_rel[k] + z_rel[k + 1])
            k_z = torch.where(
                z_int < h_pbl,
                0.4 * u_st * z_int * ((1.0 - z_int / h_pbl) ** 2),
                torch.zeros_like(z_int),
            )
            dz_int = torch.clamp(0.5 * (dz_c[k] + dz_c[k + 1]), min=10.0)
            rho_int = 0.5 * (rho_d[k] + rho_d[k + 1])
            exch = (dt * rho_int * k_z) / dz_int
            frac = exch / (1.0 + exch * (1.0 / m_k[k] + 1.0 / m_k[k + 1]))
            dq_flux = frac * (q_cur[k] - q_cur[k + 1])
            q_cur[k] = q_cur[k] - dq_flux / m_k[k]
            q_cur[k + 1] = q_cur[k + 1] + dq_flux / m_k[k + 1]

    # 3. Top-down implicit gravitational settling + surface dry deposition (unconditionally stable)
    flux_above = torch.zeros_like(q_cur[0])
    out_layers: list[torch.Tensor] = [torch.empty(0)] * nz
    for k in range(nz - 1, -1, -1):
        v_bot = (v_settle + v_dry) if k == 0 else v_settle
        sink = dt * rho_d[k] * v_bot
        q_k = (m_k[k] * q_cur[k] + dt * flux_above) / (m_k[k] + sink)
        flux_above = rho_d[k] * v_bot * q_k
        out_layers[k] = q_k
    q_post = torch.stack(out_layers, dim=0)

    # 4. Precipitation-flux-weighted wet scavenging restricted to tropospheric column (< 14 km)
    z_rel_k = torch.cumsum(dz_c, dim=0) - 0.5 * dz_c
    u_z = torch.clamp(z_rel_k / 14000.0, min=0.0, max=1.0)
    w_wash = torch.where(z_rel_k < 14000.0, torch.exp(-4.0 * u_z * u_z) * (1.0 - u_z), torch.zeros_like(u_z))
    wash = torch.exp(-torch.clamp(alpha_wet * torch.clamp(precip_rate, min=0.0).unsqueeze(0) * w_wash * dt, max=20.0))
    q_post = q_post * wash
    return torch.clamp(q_post, min=0.0, max=1.0e-3)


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
) -> None:
    """Advance natural + optional anthropogenic aerosol columns (emission, plume, PBL mixing, settling, washout) & AOD/CCN."""
    if enable_natural_sources:
        emis_ss, emis_so4 = compute_seasalt_and_dms_emissions(
            surf_type, sst_k, u10_ms, f_seaice, chl_sfc_mg_m3=chl_sfc_mg_m3
        )
    else:
        emis_ss = torch.zeros_like(u10_ms)
        emis_so4 = torch.zeros_like(u10_ms)
    if anthro_so4_kg_m2s is not None:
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
    bc_col_before = None if use_fused_bc_arg00 else (mass_c_pre * q_bc_pre).sum(dim=0)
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

    if get_active_gpu_backend(aero.q_ss.device) in ("mps", "cuda"):
        q_in = torch.stack([aero.q_ss, aero.q_so4, aero.q_bc, aero.q_oc], dim=0)
        emis_4 = torch.stack([emis_ss, emis_so4, emis_bc, emis_oc], dim=0)
        q_out, aod_out = dispatch_natural_aerosol_4sp_metal(
            q_in=q_in,
            rho_d=rho_d,
            dz_c=dz_c,
            emis_4=emis_4,
            precip_rate=precip_rate,
            u_star_cell=u_st,
            v_settle_4=(SEASALT_V_SETTLE, SO4_V_SETTLE, BC_V_SETTLE, BC_V_SETTLE),
            v_dry_4=(SEASALT_V_DRY, SO4_V_DRY, BC_V_DRY, BC_V_DRY),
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
            aero.q_ss, rho_d, dz_c, emis_ss, precip_rate, u_st, SEASALT_V_SETTLE, SEASALT_V_DRY, SEASALT_WET_SCAV, dt
        )
        aero.q_so4 = _step_single_aerosol_column(
            aero.q_so4, rho_d, dz_c, emis_so4, precip_rate, u_st, SO4_V_SETTLE, SO4_V_DRY, SO4_WET_SCAV, dt
        )
        aero.q_bc = _step_single_aerosol_column(
            aero.q_bc, rho_d, dz_c, emis_bc, precip_rate * (bc_wet_eff / max(BC_WET_SCAV, 1.0e-6)),
            u_st, BC_V_SETTLE, BC_V_DRY, BC_WET_SCAV, dt,
            plume_top_m=plume_top_m,
            fire_frac=fire_bc_frac,
        )
        aero.q_oc = _step_single_aerosol_column(
            aero.q_oc, rho_d, dz_c, emis_oc, precip_rate, u_st, BC_V_SETTLE, BC_V_DRY, OC_WET_SCAV, dt,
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
        )
        aero.f_bc_phil = f_phil_out
        aero.dep_bc_kgm2s = dep_bc_out
        aero.ccn_aero_3d_m3 = ccn_3d_eff
        aero.ccn_aero_m3 = ccn_0_eff
        aero.inp_bc_3d = inp_bc_out
        return

    assert bc_col_before is not None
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
    bc_col_after = (mass_c_pre * torch.clamp(aero.q_bc, min=0.0)).sum(dim=0)
    aero.dep_bc_kgm2s = torch.clamp((bc_col_before + float(dt) * emis_bc - bc_col_after) / max(float(dt), 1.0), min=0.0)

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
        z_rel_lo = z_rel[sl_c]
        pbl_w = (z_rel_lo <= 1200.0).to(ccn_lo.dtype)
        ccn_pbl = (ccn_lo * pbl_w).sum(dim=0, keepdim=True) / torch.clamp(pbl_w.sum(dim=0, keepdim=True), min=1.0)
        ccn_loft = ccn_pbl * torch.exp(-torch.clamp(z_rel / 6500.0, min=0.0, max=20.0))
        ccn_3d_eff = torch.empty_like(rho_d)
        ccn_3d_eff[sl_c] = torch.clamp(torch.maximum(ccn_lo, ccn_loft[sl_c]) + 6.0e6, min=1.2e7, max=5.0e9)
        ccn_3d_eff[k_ccn_top:] = torch.clamp(ccn_loft[k_ccn_top:] + 6.0e6, min=1.2e7, max=5.0e9)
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
        pbl_w = (z_rel <= 1200.0).to(ccn_3d.dtype)
        ccn_pbl = (ccn_3d * pbl_w).sum(dim=0, keepdim=True) / torch.clamp(pbl_w.sum(dim=0, keepdim=True), min=1.0)
        ccn_loft = ccn_pbl * torch.exp(-torch.clamp(z_rel / 6500.0, min=0.0, max=20.0))
        ccn_3d_eff = torch.clamp(torch.maximum(ccn_3d, ccn_loft) + 6.0e6, min=1.2e7, max=5.0e9)
    aero.ccn_aero_3d_m3 = ccn_3d_eff
    aero.ccn_aero_m3 = ccn_3d_eff[0]
    aero.inp_bc_3d = torch.clamp(aero.q_bc * 5.0e8, min=0.0, max=2.0)
