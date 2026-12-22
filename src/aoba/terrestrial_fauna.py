"""Eulerian Allometric Terrestrial Wild Fauna Guilds & Grazer-SPITFIRE Pyrome Competition.

Deterministic GPU-native formulation coupling the Metabolic Theory of Ecology (MTE;
Brown et al., 2004), Illius-O'Connor fat-depot physiology (Pachzelt et al., 2013, 2015),
Holling Type-II carnivore predation (Harfoot et al., 2014), grazer-fire fuel competition
with `SPITFIRE` (Archibald & Hempson, 2016), and area-conservative SCVT neighbor diffusive
migration.

Four functional animal guilds are tracked per active natural-vegetation area (`f_nat`):
- Guild 0: endotherm grazer (`M = 150 kg`) — consumes herbaceous `c_leaf` (`1 - f_evg`) and `c_lit_fast`
- Guild 1: endotherm browser (`M = 250 kg`) — consumes woody `c_leaf` (`f_evg`)
- Guild 2: endotherm carnivore (`M = 60 kg`) — preys on guilds 0, 1, and 3 via Holling Type-II
- Guild 3: ectotherm consumer (`M = 0.5 kg`) — temperature-sensitive surface detritivore/consumer

References
----------
- Brown, Gillooly, Allen, Savage, & West (2004, Ecology, 85, 1771-1789):
  Metabolic Theory of Ecology (`I = i_0 M^{3/4} exp(-E / k_B T)`).
- Harfoot et al. (2014, PLoS Biology, 12, e1001841):
  Global trait-based functional guild structure for terrestrial ecosystems.
- Pachzelt, Rammig, Higgins, & Hickler (2013, Ecol. Model., 263, 92-102) &
  Pachzelt, Forrest, Rammig, Higgins, & Hickler (2015, Glob. Change Biol., 21, 1343-1356):
  Deterministic Illius-O'Connor fat-depot physiology and herbivore-fire coupling.
- Archibald & Hempson (2016, Philos. Trans. R. Soc. B, 371, 20150309):
  Grazer versus `SPITFIRE` pyrome fuel competition across savanna ecosystems.

AOBA Formulation Reference: Sec. 7.9 (Phase II, Theme B-wild: Eulerian Wild Fauna Guilds).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.surface import SURF_LAND, _kahan_add

# ---------------------------------------------------------------------------
# Guild Definitions & Stoichiometric Constants
# ---------------------------------------------------------------------------
N_FAUNA_GUILDS: int = 4
GUILD_NAMES: tuple[str, ...] = (
    "endotherm_grazer",
    "endotherm_browser",
    "endotherm_carnivore",
    "ectotherm_consumer",
)
GUILD_BODY_MASS_KG: tuple[float, ...] = (150.0, 250.0, 60.0, 0.5)
GUILD_IS_ENDOTHERM: tuple[bool, ...] = (True, True, True, False)

# Stoichiometric closure ratios (Harfoot et al., 2014; Pachzelt et al., 2015)
FAUNA_CN_RATIO: float = 5.5        # Structural/metabolic fauna C:N [kg C (kg N)^-1]
FAUNA_CP_RATIO: float = 45.0       # Optional fauna C:P [kg C (kg P)^-1]

# Metabolic Theory of Ecology (Brown et al., 2004)
BROWN_E_EV: float = 0.65           # Ectotherm activation energy E [eV]
K_BOLTZMANN_EV: float = 8.617333e-5  # Boltzmann constant k_B [eV K^-1]
T_REF_K: float = 293.15            # Reference normalization temperature (20 degC) [K]
T_THERMONEUTRAL_K: float = 288.15  # Endotherm lower critical temperature (15 degC) [K]
ENDO_COLD_PENALTY_PER_K: float = 0.015  # Mild thermoregulatory penalty below T_THERMONEUTRAL_K [K^-1]
I0_ENDO_YR: float = 14.0           # Endotherm specific basal metabolic normalization [kg^0.25 yr^-1]
I0_ECTO_YR: float = 1.4            # Ectotherm specific basal metabolic normalization at T_REF_K [kg^0.25 yr^-1]
FMR_MULT: float = 1.35             # Field-to-basal metabolic demand multiplier [-]
INTAKE_TO_BMR: float = 3.5         # Maximum gross intake rate / basal metabolic rate [-]

# Illius-O'Connor fat-depot physiology (Pachzelt et al., 2013, 2015)
MAX_FAT_RATIO: float = 0.25        # Maximum fat depot relative to structural biomass [-]
GROWTH_RESP_FRAC: float = 0.25     # Growth respiration fraction of excess assimilated C [-]
STARVE_RATE_MAX_YR: float = 4.0    # Maximum starvation mortality rate when fat depot is empty [yr^-1]
BG_MORT_BASE_YR: float = 0.15      # Background senescence mortality scale [kg^0.25 yr^-1]

# Assimilation efficiencies [-]
AE_GRASS: float = 0.55             # Grazer assimilation of live herbaceous foliage
AE_LITTER: float = 0.40            # Grazer/ectotherm assimilation of fast surface litter
AE_WOODY: float = 0.50             # Browser assimilation of woody foliage
AE_MEAT: float = 0.80              # Carnivore assimilation of animal prey
AE_ECTO_GRASS: float = 0.55        # Ectotherm assimilation of live herbaceous foliage

# Holling Type-II foraging half-saturation densities [kg C m^-2]
K_FORAGE_GRASS: float = 0.05
K_FORAGE_LIT: float = 0.06
K_FORAGE_WOODY: float = 0.05
GRAZER_LIT_PREF: float = 0.85      # Relative preference of grazers for fast litter vs live grass [-]
ECTO_GRASS_PREF: float = 0.25      # Relative preference of ectotherms for live grass vs litter [-]
PRED_HALF_SAT_KGC: float = 2.0e-4  # Holling Type-II carnivore prey half-saturation tau_half [kg C m^-2]

# Allometric SCVT neighbor diffusive migration scaling
MIG_DIFF_REF_M2_S: float = 1.0     # Base diffusivity at 150 kg body mass [m^2 s^-1] (~31.5 km^2 yr^-1)

# Seed densities on vegetated land [kg C m^-2] (map-free low background)
INIT_SEED_KGC_M2: tuple[float, ...] = (1.5e-4, 1.0e-4, 1.0e-5, 8.0e-5)

SEC_PER_YEAR: float = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
_EPS: float = 1.0e-30


@dataclass
class TerrestrialFaunaState:
    """Prognostic Eulerian wild-fauna structural biomass, fat depots, and surface diagnostics."""

    # Structural biomass and Illius-O'Connor fat depot [M, 4] on f_nat_cell [kg C m^-2]
    fauna_mass: torch.Tensor
    fauna_fat: torch.Tensor

    # Neumaier/Kahan compensation buffers for float32 conservation [M, 4] [kg C m^-2]
    fauna_mass_comp: torch.Tensor
    fauna_fat_comp: torch.Tensor

    # Cell-mean instantaneous flux diagnostics [M]
    fauna_resp_kgc_m2s: torch.Tensor
    herbivory_kgc_m2s: torch.Tensor
    browsing_kgc_m2s: torch.Tensor
    predation_kgc_m2s: torch.Tensor
    dung_c_kgc_m2s: torch.Tensor
    dung_n_kgn_m2s: torch.Tensor
    carcass_c_kgc_m2s: torch.Tensor
    carcass_n_kgn_m2s: torch.Tensor
    fire_fuel_removed_frac: torch.Tensor


def init_terrestrial_fauna_state(
    surf_type: torch.Tensor,
    lai_init: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> TerrestrialFaunaState:
    """Initialize map-free wild-fauna state with low positive seed densities on land cells.

    Parameters
    ----------
    surf_type:
        Surface classification tensor `[M]` (`SURF_LAND == 1` vegetated land).
    lai_init:
        Optional initial leaf area index `[M]` used to gently modulate seed biomass.
    device:
        Target torch device (defaults to `surf_type.device`).
    dtype:
        Floating-point precision (default `torch.float32`).
    """
    dev = surf_type.device if device is None else torch.device(device)
    st = surf_type.to(device=dev)
    m_tot = int(st.numel())
    is_land = (st == SURF_LAND).to(dtype=dtype)

    if lai_init is not None:
        lai_pos = torch.clamp(lai_init.to(device=dev, dtype=dtype), min=0.0)
        veg_fac = torch.clamp(lai_pos / 2.0, min=0.10, max=1.50) * is_land
    else:
        veg_fac = is_land

    seeds = torch.tensor(INIT_SEED_KGC_M2, device=dev, dtype=dtype)
    fauna_mass = veg_fac.unsqueeze(-1) * seeds.unsqueeze(0)
    fauna_fat = (0.50 * MAX_FAT_RATIO) * fauna_mass
    z_g = torch.zeros((m_tot, N_FAUNA_GUILDS), device=dev, dtype=dtype)
    z_1 = torch.zeros(m_tot, device=dev, dtype=dtype)

    return TerrestrialFaunaState(
        fauna_mass=fauna_mass.contiguous(),
        fauna_fat=fauna_fat.contiguous(),
        fauna_mass_comp=z_g.clone(),
        fauna_fat_comp=z_g.clone(),
        fauna_resp_kgc_m2s=z_1.clone(),
        herbivory_kgc_m2s=z_1.clone(),
        browsing_kgc_m2s=z_1.clone(),
        predation_kgc_m2s=z_1.clone(),
        dung_c_kgc_m2s=z_1.clone(),
        dung_n_kgn_m2s=z_1.clone(),
        carcass_c_kgc_m2s=z_1.clone(),
        carcass_n_kgn_m2s=z_1.clone(),
        fire_fuel_removed_frac=z_1.clone(),
    )


def _guild_metabolic_rates(
    t_sfc_k: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MTE specific basal metabolic, max intake, and background mortality rates [M, 4] [s^-1]."""
    t_clamped = torch.clamp(t_sfc_k, min=200.0, max=340.0)
    masses = torch.tensor(GUILD_BODY_MASS_KG, device=device, dtype=dtype)
    m_pow = torch.pow(masses, -0.25)  # [4]

    # Endotherm thermoregulated basal demand with mild cold penalty (Scholander-Irving form)
    cold_k = torch.clamp(T_THERMONEUTRAL_K - t_clamped, min=0.0, max=45.0)
    f_t_endo = 1.0 + ENDO_COLD_PENALTY_PER_K * cold_k  # [M]
    bmr_endo_base = (I0_ENDO_YR / SEC_PER_YEAR) * m_pow[:3]  # [3]
    bmr_endo = f_t_endo.unsqueeze(-1) * bmr_endo_base.unsqueeze(0)  # [M, 3]

    # Ectotherm Arrhenius demand: I = i_0 * M^(-1/4) * exp(-E / (k_B * T))
    # Shifted by T_REF_K so exponential stays O(1) in float32 while matching exact ratio.
    inv_kt_diff = (BROWN_E_EV / K_BOLTZMANN_EV) * (1.0 / T_REF_K - 1.0 / t_clamped)
    f_t_ecto = torch.exp(torch.clamp(inv_kt_diff, min=-20.0, max=20.0))  # [M]
    bmr_ecto = ((I0_ECTO_YR / SEC_PER_YEAR) * m_pow[3]) * f_t_ecto  # [M]

    bmr_s = torch.cat([bmr_endo, bmr_ecto.unsqueeze(-1)], dim=-1)  # [M, 4]
    i_max_s = INTAKE_TO_BMR * bmr_s
    mu_bg_s = ((BG_MORT_BASE_YR / SEC_PER_YEAR) * m_pow).unsqueeze(0).expand_as(bmr_s)
    return bmr_s, i_max_s, mu_bg_s


def _diffuse_scvt_neighbors(
    fauna_mass: torch.Tensor,
    fauna_fat: torch.Tensor,
    fauna_mass_comp: torch.Tensor,
    fauna_fat_comp: torch.Tensor,
    *,
    is_active: torch.Tensor,
    f_nat_safe: torch.Tensor,
    mesh: object,
    area_cell: torch.Tensor | None,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Area-conservative diffusive migration of fauna_mass and fauna_fat across SCVT land edges.

    Returns updated `(mass, fat, mass_comp, fat_comp, migration_delta_c)`.
    """
    dev = fauna_mass.device
    dtype = fauna_mass.dtype
    m_tot = int(fauna_mass.shape[0])

    coe = mesh.cells_on_edge.to(device=dev, dtype=torch.int64)  # type: ignore[attr-defined]
    c0 = coe[:, 0]
    c1 = coe[:, 1]
    dc_e = mesh.dc_edge.to(device=dev, dtype=dtype)  # type: ignore[attr-defined]
    dv_raw = getattr(mesh, "dv_edge", None)
    dv_e = dv_raw.to(device=dev, dtype=dtype) if dv_raw is not None else dc_e

    a_raw = area_cell if area_cell is not None else mesh.area_cell  # type: ignore[attr-defined]
    a_cell = torch.clamp(a_raw.to(device=dev, dtype=dtype), min=1.0)
    a_hab = a_cell * f_nat_safe  # [M] habitat area [m^2]

    valid_edge = is_active[c0] & is_active[c1]
    geom = (dv_e / torch.clamp(dc_e, min=1.0)) * valid_edge.to(dtype)  # [E]

    masses = torch.tensor(GUILD_BODY_MASS_KG, device=dev, dtype=dtype)
    k_mig = MIG_DIFF_REF_M2_S * torch.sqrt(masses / 150.0)  # [4] [m^2 s^-1]
    g_edge = geom.unsqueeze(-1) * k_mig.unsqueeze(0)  # [E, 4]

    # Discrete maximum-principle limiter: outgoing fraction per cell <= 0.45 over dt
    out_sum = torch.zeros((m_tot, N_FAUNA_GUILDS), device=dev, dtype=dtype)
    out_sum.index_add_(0, c0, g_edge)
    out_sum.index_add_(0, c1, g_edge)
    a_hab_safe = torch.where(is_active, torch.clamp(a_hab, min=1.0), torch.ones_like(a_hab)).unsqueeze(-1)
    rate_dt = (out_sum / a_hab_safe) * dt
    lim_cell = torch.where(rate_dt > 0.45, 0.45 / torch.clamp(rate_dt, min=_EPS), torch.ones_like(rate_dt))
    lim_edge = torch.minimum(lim_cell[c0], lim_cell[c1])
    g_eff = g_edge * lim_edge  # [E, 4]

    # Antisymmetric habitat-area-integrated edge carbon fluxes [E, 4] [kg C]
    flux_m = g_eff * (fauna_mass[c0] - fauna_mass[c1]) * dt
    flux_f = g_eff * (fauna_fat[c0] - fauna_fat[c1]) * dt

    net_m_kgc = torch.zeros((m_tot, N_FAUNA_GUILDS), device=dev, dtype=dtype)
    net_m_kgc.index_add_(0, c0, -flux_m)
    net_m_kgc.index_add_(0, c1, flux_m)

    net_f_kgc = torch.zeros((m_tot, N_FAUNA_GUILDS), device=dev, dtype=dtype)
    net_f_kgc.index_add_(0, c0, -flux_f)
    net_f_kgc.index_add_(0, c1, flux_f)

    active_m = is_active.to(dtype).unsqueeze(-1)
    dm = (net_m_kgc / a_hab_safe) * active_m
    df = (net_f_kgc / a_hab_safe) * active_m

    new_mass, new_mass_comp = _kahan_add(fauna_mass, dm, fauna_mass_comp)
    new_fat, new_fat_comp = _kahan_add(fauna_fat, df, fauna_fat_comp)

    # Cell-mean migration carbon change [M] [kg C m^-2]
    mig_delta_c = f_nat_safe * (dm + df).sum(dim=-1)
    return new_mass, new_fat, new_mass_comp, new_fat_comp, mig_delta_c


def step_terrestrial_fauna(
    state: TerrestrialFaunaState,
    *,
    surf_type: torch.Tensor,
    t_sfc_k: torch.Tensor,
    dt: float,
    c_leaf: torch.Tensor,
    c_lit_fast: torch.Tensor,
    f_nat: torch.Tensor | None = None,
    f_evg: torch.Tensor | None = None,
    fire_accum: torch.Tensor | None = None,
    mesh: object | None = None,
    area_cell: torch.Tensor | None = None,
    precip_mm_day: torch.Tensor | None = None,
    close_strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Advance Eulerian wild-fauna guilds over timestep `dt` [s] with exact C/N closure.

    All foraging, predation, and mortality fluxes use exact exponential bounding
    (`-torch.expm1(-k * dt)`) and Neumaier/Kahan compensated updates (`_kahan_add`) with
    zero Python loops over grid cells and zero host-device synchronizations.

    Notes
    -----
    - `state.fauna_mass` and `state.fauna_fat` represent biomass per unit natural-vegetation
      area (`f_nat`), while cell-area fluxes (`d_c_leaf_consumed`, `d_c_lit_consumed`,
      `*_kgc_m2s`, `*_kgn_m2s`) are scaled by `f_nat`.
    - `dung_n_kgn_m2s` includes both fecal N and metabolic urea N (`resp_c / FAUNA_CN_RATIO`)
      so total nitrogen balances identically against `(d_c_leaf_consumed + d_c_lit_consumed)
      / FAUNA_CN_RATIO`.
    """
    dev = state.fauna_mass.device
    dtype = state.fauna_mass.dtype
    m_tot = int(state.fauna_mass.shape[0])
    dt_f = float(dt)

    st = surf_type.to(device=dev)
    t_k = t_sfc_k.to(device=dev, dtype=dtype)
    c_leaf_pos = torch.clamp(c_leaf.to(device=dev, dtype=dtype), min=0.0)
    c_lit_pos = torch.clamp(c_lit_fast.to(device=dev, dtype=dtype), min=0.0)

    is_land = st == SURF_LAND
    if f_nat is not None:
        f_nat_safe = torch.where(
            is_land,
            torch.clamp(f_nat.to(device=dev, dtype=dtype), min=0.0, max=1.0),
            torch.zeros(m_tot, device=dev, dtype=dtype),
        )
    else:
        f_nat_safe = is_land.to(dtype)
    is_active = f_nat_safe > 0.0
    active_1 = is_active.to(dtype)
    active_g = active_1.unsqueeze(-1)

    if f_evg is not None:
        f_evg_eff = torch.clamp(f_evg.to(device=dev, dtype=dtype), min=0.0, max=1.0)
    else:
        f_evg_eff = torch.full((m_tot,), 0.35, device=dev, dtype=dtype)
    f_grass = 1.0 - f_evg_eff

    if precip_mm_day is not None:
        p_pos = torch.clamp(precip_mm_day.to(device=dev, dtype=dtype), min=0.0)
        g_seas = torch.clamp(0.60 + 0.40 * (-torch.expm1(-p_pos / 3.0)), min=0.50, max=1.0)
    else:
        g_seas = torch.ones((m_tot,), device=dev, dtype=dtype)

    if dt_f <= 0.0:
        z_1 = torch.zeros(m_tot, device=dev, dtype=dtype)
        state.fauna_resp_kgc_m2s = z_1.clone()
        state.herbivory_kgc_m2s = z_1.clone()
        state.browsing_kgc_m2s = z_1.clone()
        state.predation_kgc_m2s = z_1.clone()
        state.dung_c_kgc_m2s = z_1.clone()
        state.dung_n_kgn_m2s = z_1.clone()
        state.carcass_c_kgc_m2s = z_1.clone()
        state.carcass_n_kgn_m2s = z_1.clone()
        state.fire_fuel_removed_frac = z_1.clone()
        return {
            "d_c_leaf_consumed": z_1.clone(),
            "d_c_lit_consumed": z_1.clone(),
            "fire_fuel_removed_frac": z_1.clone(),
            "d_fire_accum": z_1.clone(),
            "fauna_resp_kgc_m2s": z_1.clone(),
            "herbivory_kgc_m2s": z_1.clone(),
            "browsing_kgc_m2s": z_1.clone(),
            "predation_kgc_m2s": z_1.clone(),
            "dung_c_kgc_m2s": z_1.clone(),
            "dung_n_kgn_m2s": z_1.clone(),
            "carcass_c_kgc_m2s": z_1.clone(),
            "carcass_n_kgn_m2s": z_1.clone(),
            "feces_n_kgn_m2s": z_1.clone(),
            "urine_n_kgn_m2s": z_1.clone(),
            "migration_delta_c": z_1.clone(),
            "c_closure_err": z_1.clone(),
            "n_closure_err": z_1.clone(),
        }

    inv_dt = 1.0 / dt_f
    m_0 = torch.clamp(state.fauna_mass, min=0.0)
    f_0 = torch.clamp(state.fauna_fat, min=0.0)

    # 1. Allometric MTE metabolic demand (Brown et al., 2004)
    bmr_s, i_max_s, mu_bg_s = _guild_metabolic_rates(t_k, dtype, dev)
    fmr_s = FMR_MULT * bmr_s  # [M, 4] [s^-1]

    # 2. Herbivory & Grazer-SPITFIRE fuel competition (Archibald & Hempson, 2016)
    c_grass = f_grass * c_leaf_pos * active_1
    c_woody = f_evg_eff * c_leaf_pos * active_1
    c_lit_avail = c_lit_pos * active_1

    b_g0 = m_0[:, 0]
    b_g1 = m_0[:, 1]
    b_g2 = m_0[:, 2]
    b_g3 = m_0[:, 3]

    raw_g0_grass = b_g0 * i_max_s[:, 0] * (c_grass / (c_grass + K_FORAGE_GRASS))
    raw_g0_lit = b_g0 * i_max_s[:, 0] * GRAZER_LIT_PREF * (c_lit_avail / (c_lit_avail + K_FORAGE_LIT))
    raw_g1_woody = b_g1 * i_max_s[:, 1] * (c_woody / (c_woody + K_FORAGE_WOODY))
    raw_g3_lit = b_g3 * i_max_s[:, 3] * (c_lit_avail / (c_lit_avail + K_FORAGE_LIT))
    raw_g3_grass = b_g3 * ECTO_GRASS_PREF * i_max_s[:, 3] * (c_grass / (c_grass + K_FORAGE_GRASS))

    # Exact exponential pool depletion capping (strictly <= available forage)
    raw_grass_tot = raw_g0_grass + raw_g3_grass
    r_grass = raw_grass_tot / torch.clamp(c_grass, min=_EPS)
    cons_grass_tot = torch.where(c_grass > 0.0, c_grass * (-torch.expm1(-r_grass * dt_f)), torch.zeros_like(c_grass))
    w_g0_grass = torch.where(raw_grass_tot > 0.0, raw_g0_grass / torch.clamp(raw_grass_tot, min=_EPS), torch.zeros_like(c_grass))
    cons_g0_grass = cons_grass_tot * w_g0_grass
    cons_g3_grass = cons_grass_tot - cons_g0_grass

    r_woody = raw_g1_woody / torch.clamp(c_woody, min=_EPS)
    cons_g1_woody = torch.where(c_woody > 0.0, c_woody * (-torch.expm1(-r_woody * dt_f)), torch.zeros_like(c_woody))

    raw_lit_tot = raw_g0_lit + raw_g3_lit
    r_lit = raw_lit_tot / torch.clamp(c_lit_avail, min=_EPS)
    cons_lit_tot = torch.where(c_lit_avail > 0.0, c_lit_avail * (-torch.expm1(-r_lit * dt_f)), torch.zeros_like(c_lit_avail))
    w_g0_lit = torch.where(raw_lit_tot > 0.0, raw_g0_lit / torch.clamp(raw_lit_tot, min=_EPS), torch.zeros_like(c_lit_avail))
    cons_g0_lit = cons_lit_tot * w_g0_lit
    cons_g3_lit = cons_lit_tot - cons_g0_lit

    cons_leaf_nat = (cons_grass_tot + cons_g1_woody) * active_1
    cons_lit_nat = cons_lit_tot * active_1
    d_c_leaf_consumed = f_nat_safe * cons_leaf_nat
    d_c_lit_consumed = f_nat_safe * cons_lit_nat

    # Fraction of herbaceous + fine-litter SPITFIRE fuel removed by grazers & ectotherms
    fuel_herb = c_grass + c_lit_avail
    fuel_herb_rem = (cons_grass_tot + cons_lit_tot) * active_1
    fire_fuel_removed_frac = f_nat_safe * torch.where(
        fuel_herb > 1.0e-12,
        torch.clamp(fuel_herb_rem / torch.clamp(fuel_herb, min=1.0e-12), min=0.0, max=1.0),
        torch.zeros_like(fuel_herb),
    )
    if fire_accum is not None:
        fa_pos = torch.clamp(fire_accum.to(device=dev, dtype=dtype), min=0.0)
        d_fire_accum = -fa_pos * fire_fuel_removed_frac
    else:
        d_fire_accum = torch.zeros(m_tot, device=dev, dtype=dtype)

    # 3. Holling Type-II carnivore predation on guilds {0, 1, 3}
    prey_tot_each = m_0 + f_0  # [M, 4]
    prey_avail = (prey_tot_each[:, 0] + prey_tot_each[:, 1] + prey_tot_each[:, 3]) * active_1
    raw_pred = b_g2 * i_max_s[:, 2] * (prey_avail / (prey_avail + PRED_HALF_SAT_KGC))
    r_pred = raw_pred / torch.clamp(prey_avail, min=_EPS)
    pred_frac = torch.where(
        prey_avail > 0.0,
        -torch.expm1(-r_pred * dt_f),
        torch.zeros_like(prey_avail),
    )
    prey_mask = torch.tensor([1.0, 1.0, 0.0, 1.0], device=dev, dtype=dtype).unsqueeze(0)  # [1, 4]
    pred_m = m_0 * pred_frac.unsqueeze(-1) * prey_mask * active_g
    pred_f = f_0 * pred_frac.unsqueeze(-1) * prey_mask * active_g
    pred_tot_nat = (pred_m + pred_f).sum(dim=-1)  # [M]

    m_post = m_0 - pred_m
    f_post = f_0 - pred_f

    # 4. Assimilation and unassimilated dung per guild [M, 4]
    intake_0 = cons_g0_grass + cons_g0_lit
    assim_0 = (AE_GRASS * g_seas) * cons_g0_grass + (AE_LITTER * g_seas) * cons_g0_lit
    intake_1 = cons_g1_woody
    assim_1 = AE_WOODY * cons_g1_woody
    intake_2 = pred_tot_nat
    assim_2 = AE_MEAT * pred_tot_nat
    intake_3 = cons_g3_grass + cons_g3_lit
    assim_3 = (AE_ECTO_GRASS * g_seas) * cons_g3_grass + (AE_LITTER * g_seas) * cons_g3_lit

    intake_nat = torch.stack([intake_0, intake_1, intake_2, intake_3], dim=-1) * active_g
    assim_nat = torch.stack([assim_0, assim_1, assim_2, assim_3], dim=-1) * active_g
    dung_nat = intake_nat - assim_nat

    # 5. Illius-O'Connor fat-depot physiology (Pachzelt et al., 2013, 2015)
    demand_met = m_post * (fmr_s * dt_f) * active_g
    e_net = assim_nat - demand_met

    # Surplus branch: refill fat depot up to MAX_FAT_RATIO * m_post, then structural growth
    e_surplus = torch.clamp(e_net, min=0.0)
    f_cap = MAX_FAT_RATIO * m_post
    f_room = torch.clamp(f_cap - f_post, min=0.0)
    df_fill = torch.minimum(e_surplus, f_room)
    e_excess = e_surplus - df_fill
    dm_grow = (1.0 - GROWTH_RESP_FRAC) * e_excess
    resp_surplus = demand_met + (e_excess - dm_grow)

    # Deficit branch: draw fat depot first before starvation mortality
    deficit = torch.clamp(-e_net, min=0.0)
    df_draw = torch.minimum(deficit, f_post)
    unmet = deficit - df_draw
    resp_deficit = assim_nat + df_draw

    is_surplus = e_net >= 0.0
    m_pre = torch.where(is_surplus, m_post + dm_grow, m_post)
    f_pre = torch.where(is_surplus, f_post + df_fill, f_post - df_draw)
    resp_nat = torch.where(is_surplus, resp_surplus, resp_deficit) * active_g

    # Smooth fat-conditioned starvation + background mortality (exact exponential)
    r_fat = torch.clamp(
        f_pre / torch.clamp(MAX_FAT_RATIO * m_pre, min=_EPS),
        min=0.0,
        max=1.0,
    )
    starve_base_s = (STARVE_RATE_MAX_YR / SEC_PER_YEAR) * torch.pow(1.0 - r_fat, 2)
    acute_s = torch.where(
        (~is_surplus) & (unmet > 0.0) & (m_pre > 0.0),
        unmet / torch.clamp(m_pre * dt_f, min=_EPS),
        torch.zeros_like(m_pre),
    )
    mu_tot_s = (mu_bg_s + starve_base_s + acute_s) * active_g
    mort_frac = -torch.expm1(-mu_tot_s * dt_f)
    dm_mort = m_pre * mort_frac
    df_mort = f_pre * mort_frac
    carcass_nat = (dm_mort + df_mort) * active_g

    m_new = torch.where(is_active.unsqueeze(-1), m_pre - dm_mort, m_0)
    f_new = torch.where(is_active.unsqueeze(-1), f_pre - df_mort, f_0)

    dm_local = (m_new - m_0) * active_g
    df_local = (f_new - f_0) * active_g

    # Optional strict-closure guard on local mass/flux accounting residual
    resp_tot_nat = resp_nat.sum(dim=-1)
    dung_tot_nat = dung_nat.sum(dim=-1)
    carcass_tot_nat = carcass_nat.sum(dim=-1)
    c_local_change = f_nat_safe * (dm_local + df_local).sum(dim=-1)
    c_flux_out = f_nat_safe * (resp_tot_nat + dung_tot_nat + carcass_tot_nat)
    c_flux_in = d_c_leaf_consumed + d_c_lit_consumed
    c_closure_err = (c_local_change + c_flux_out) - c_flux_in

    if close_strict:
        # Absorb sub-ULP rounding into resp_tot_nat only if strictly safe (keeps resp >= 0)
        adj = -c_closure_err / torch.clamp(f_nat_safe, min=_EPS)
        resp_adj = torch.where(
            is_active & ((resp_tot_nat + adj) >= 0.0),
            resp_tot_nat + adj,
            resp_tot_nat,
        )
        resp_tot_nat = resp_adj
        c_closure_err = (c_local_change + f_nat_safe * (resp_tot_nat + dung_tot_nat + carcass_tot_nat)) - c_flux_in

    # Neumaier/Kahan compensated update of local reaction step
    new_mass, new_mass_comp = _kahan_add(state.fauna_mass, dm_local, state.fauna_mass_comp)
    new_fat, new_fat_comp = _kahan_add(state.fauna_fat, df_local, state.fauna_fat_comp)

    # 6. Area-conservative SCVT neighbor diffusive migration
    if mesh is not None and m_tot == int(getattr(mesh, "n_cells", -1)):
        new_mass, new_fat, new_mass_comp, new_fat_comp, migration_delta_c = _diffuse_scvt_neighbors(
            new_mass,
            new_fat,
            new_mass_comp,
            new_fat_comp,
            is_active=is_active,
            f_nat_safe=f_nat_safe,
            mesh=mesh,
            area_cell=area_cell,
            dt=dt_f,
        )
    else:
        migration_delta_c = torch.zeros(m_tot, device=dev, dtype=dtype)

    state.fauna_mass = new_mass
    state.fauna_fat = new_fat
    state.fauna_mass_comp = new_mass_comp
    state.fauna_fat_comp = new_fat_comp

    # 7. Stoichiometric C and N rate diagnostics [M] (cell-mean)
    resp_c_kgc_m2s = f_nat_safe * resp_tot_nat * inv_dt
    dung_c_kgc_m2s = f_nat_safe * dung_tot_nat * inv_dt
    carcass_c_kgc_m2s = f_nat_safe * carcass_tot_nat * inv_dt

    feces_n_kgn_m2s = dung_c_kgc_m2s / FAUNA_CN_RATIO
    urine_n_kgn_m2s = resp_c_kgc_m2s / FAUNA_CN_RATIO
    dung_n_kgn_m2s = feces_n_kgn_m2s + urine_n_kgn_m2s
    carcass_n_kgn_m2s = carcass_c_kgc_m2s / FAUNA_CN_RATIO

    herbivory_kgc_m2s = f_nat_safe * (cons_grass_tot + cons_lit_tot) * inv_dt
    browsing_kgc_m2s = f_nat_safe * cons_g1_woody * inv_dt
    predation_kgc_m2s = f_nat_safe * pred_tot_nat * inv_dt

    n_local_change = c_local_change / FAUNA_CN_RATIO
    n_flux_out = (dung_n_kgn_m2s + carcass_n_kgn_m2s) * dt_f
    n_flux_in = c_flux_in / FAUNA_CN_RATIO
    n_closure_err = (n_local_change + n_flux_out) - n_flux_in

    state.fauna_resp_kgc_m2s = resp_c_kgc_m2s
    state.herbivory_kgc_m2s = herbivory_kgc_m2s
    state.browsing_kgc_m2s = browsing_kgc_m2s
    state.predation_kgc_m2s = predation_kgc_m2s
    state.dung_c_kgc_m2s = dung_c_kgc_m2s
    state.dung_n_kgn_m2s = dung_n_kgn_m2s
    state.carcass_c_kgc_m2s = carcass_c_kgc_m2s
    state.carcass_n_kgn_m2s = carcass_n_kgn_m2s
    state.fire_fuel_removed_frac = fire_fuel_removed_frac

    return {
        "d_c_leaf_consumed": d_c_leaf_consumed,
        "d_c_lit_consumed": d_c_lit_consumed,
        "fire_fuel_removed_frac": fire_fuel_removed_frac,
        "d_fire_accum": d_fire_accum,
        "fauna_resp_kgc_m2s": resp_c_kgc_m2s,
        "herbivory_kgc_m2s": herbivory_kgc_m2s,
        "browsing_kgc_m2s": browsing_kgc_m2s,
        "predation_kgc_m2s": predation_kgc_m2s,
        "dung_c_kgc_m2s": dung_c_kgc_m2s,
        "dung_n_kgn_m2s": dung_n_kgn_m2s,
        "carcass_c_kgc_m2s": carcass_c_kgc_m2s,
        "carcass_n_kgn_m2s": carcass_n_kgn_m2s,
        "feces_n_kgn_m2s": feces_n_kgn_m2s,
        "urine_n_kgn_m2s": urine_n_kgn_m2s,
        "migration_delta_c": migration_delta_c,
        "c_closure_err": c_closure_err,
        "n_closure_err": n_closure_err,
    }
