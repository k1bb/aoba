"""Hybrid BOATSv2 x FEISTY Marine Fish Size Spectra, Metabolic O2 Index, & Bioeconomic Fisheries.

Implements Phase II Theme A-eco (upper-trophic marine fish ecology, aerobic habitat
compression, and fast-sinking fecal-pellet export) together with Phase III Theme A-econ
(map-free geodesic 200 nm Exclusive Economic Zones and profit-driven fleet bioeconomics)
on AOBA's SCVT ocean column mesh.

Key Physical, Ecological, & Bioeconomic Processes:
1. **Three-Guild McKendrick-von Foerster Size Spectra** (Carozza et al., 2016, 2017,
   *Geosci. Model Dev.*, 9, 1545-1565; *Glob. Ecol. Biogeogr.*, 26, 613-623; Petrik et al.,
   2019, 2020, *Prog. Oceanogr.*, 176, 102124; Guiet et al., 2024, *Geosci. Model Dev.*,
   17, 7381-7403):
   - Resolves 3 functional guilds (`0: forage pelagic`, `1: large pelagic`, `2: demersal`)
     across 25 log-spaced body mass bins spanning 10 g (0.01 kg) to 100 kg.
   - Asymmetric van 't Hoff-Arrhenius temperature scaling: natural mortality warms faster
     than growth (`E_m = 0.47 eV > E_g = 0.41 eV`; Carozza et al., 2017), driving poleward
     and tropical biomass shifts under ocean warming.
   - Pelagic guilds consume iron-scope-limited euphotic plankton production; demersal fish
     feed on a prognostic 2D benthic invertebrate/detritus reservoir (`benthic_det_c/n`)
     supplied by seafloor-reaching detritus rain; large pelagic fish prey on forage pelagic
     fish via conservative Holling Type-II predation centered on predator-prey mass ratio
     `beta = 5000`.
   - Somatic growth advection uses a loop-free, unconditionally positive, strictly
     mass-conserving exponential upwind flux with closed bin-24 to bin-0 spawning renewal.
2. **Aerobic Habitat Compression** (Deutsch et al., 2015, *Science*, 348, 1132-1135;
   Garcia & Gordon, 1992, *Limnol. Oceanogr.*, 37, 1307-1312):
   - Computes the species-agnostic Metabolic Index `Phi = A_o * m^(-eps) * (pO2/pO2_ref) *
     exp((E_o/k_B) * (1/T - 1/T_ref))` using Garcia & Gordon (1992) O2 saturation to convert
     dissolved O2 to partial pressure, capturing synergistic warming + OMZ habitat loss.
3. **Fast-Sinking Fish Fecal Pellets & Exact C/N/O2/Alk Closure** (Bianchi et al., 2021,
   *Sci. Adv.*, 7, eabd7554; Wolf-Gladrow et al., 2007, *Mar. Chem.*, 106, 287-300):
   - Unassimilated intake and carcass mortality enter a fast-sinking pellet channel
     (`w_pellet = 200 m d^-1`), while metabolic respiration, stoichiometric overflow, and
     remineralization close dissolved `DIC`, `NH4`, `O2`, and `Alk` exactly.
   - Provides `sink_fish_fecal_pellets_column()` for loop-free, exact exponential water-column
     remineralization with telescoping seafloor closure.
4. **Map-Free Geodesic EEZ & Bioeconomic Fisheries** (Galbraith et al., 2017, *Nat. Commun.*,
   8, 14884; Scherrer & Galbraith, 2020, *Nat. Commun.*, 11, 2079; Guiet et al., 2024):
   - Assigns ocean cells within 200 nm (370.4 km) geodesic distance of coastal land cells
     to the nearest nation's EEZ and leaves open ocean as High Seas commons (`-1`).
   - Evolves fleet effort (`W m^-2`) via unconditionally positive exponential profit
     dynamics with distance-from-coast and depth-dependent costs, subsidies, MSY caps,
     Baranov harvest mortality, and optional High Seas moratoria.

AOBA Roadmap Reference: Sec. 3.1 (Theme A-eco) & Sec. 4.1 (Theme A-econ).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.ocean_bgc import R_O2_TO_C, compute_o2_saturation_mmol_m3
from aoba.surface import _kahan_add

# ---------------------------------------------------------------------------
# 1. Core Marine Fish, Metabolic, & Fisheries Constants
# ---------------------------------------------------------------------------
N_FISH_GUILDS: int = 3                 # 0: forage pelagic, 1: large pelagic, 2: demersal
N_FISH_BINS: int = 25                  # Log-spaced body mass bins spanning 0.01 kg to 100 kg
FISH_MIN_MASS_KG: float = 0.01         # 10 g lower mass edge [kg]
FISH_MAX_MASS_KG: float = 100.0        # 100 kg upper mass edge [kg]
FISH_CN_RATIO: float = 5.5             # Homeostatic fish molar C:N ratio [mol C (mol N)^-1]
PELLET_W_SINK_M_D: float = 200.0       # Fast fish fecal-pellet sinking speed [m d^-1] (Bianchi et al., 2021)
EEZ_RADIUS_KM: float = 370.4           # 200 nautical miles Exclusive Economic Zone radius [km]

# Allometric & Arrhenius parameters (Carozza et al., 2016, 2017; Petrik et al., 2019, 2020; Guiet et al., 2024)
FISH_B_ALLOM: float = 0.65             # Metabolic/growth allometric scaling exponent b [-]
FISH_TROPHIC_EFF: float = 0.15         # Net trophic transfer efficiency alpha [-]
FISH_ASSIM_EFF: float = 0.70           # Gut assimilation efficiency [-] (30% to fast fecal pellets)
FISH_BETA_PPMR: float = 5000.0         # Optimal predator-prey body mass ratio beta [-]
FISH_EA_GROWTH_EV: float = 0.41        # Arrhenius activation energy for growth [eV] (Carozza et al., 2017)
FISH_EA_MORT_EV: float = 0.47          # Arrhenius activation energy for natural mortality [eV] (Carozza et al., 2017)
FISH_FE_HALF_SAT_NM: float = 0.12      # HNLC dissolved Fe half-saturation for pelagic food scope [nM]

# Physical conversion & reference constants
K_BOLTZMANN_EV_K: float = 8.617333262e-5  # Boltzmann constant k_B [eV K^-1]
FISH_T_REF_K: float = 283.15           # Reference seawater temperature (10 degC) [K]
M_CARBON_KG_MOL: float = 0.012011      # Molar mass of carbon [kg C mol^-1]
M_NITROGEN_KG_MOL: float = 0.014007    # Molar mass of nitrogen [kg N mol^-1]
MMOL_TO_MOL: float = 1.0e-3
MOL_TO_MMOL: float = 1.0e3
V_O2_M3_MOL: float = 3.2e-5            # Partial molar volume of dissolved O2 [m^3 mol^-1] (Enns et al., 1965)
R_EARTH_KM: float = C.EARTH_RADIUS * 1.0e-3

# Baseline ecological rates (calibrated at 1 kg, 10 degC; scaled allometrically with mass)
FISH_M0_REF_D: float = 0.0022          # Natural mortality at 1 kg, 10 degC [d^-1] (~0.8 yr^-1)
FISH_G0_REF_D: float = 0.0045          # Potential somatic growth rate at 1 kg, 10 degC [d^-1]
FISH_SPAWN_REF_D: float = 0.0015       # Mature bin-24 -> bin-0 renewal transfer rate [d^-1]
FISH_PRED_CMAX_D: float = 0.015        # Large pelagic max predation rate on forage at 1 kg, 10 degC [d^-1]
FISH_PRED_K_MMOLC: float = 40.0        # Holling Type-II half-saturation forage biomass [mmol C m^-2]
FISH_BENTH_CMAX_D: float = 0.012       # Demersal max foraging rate on benthic detritus at 1 kg, 10 degC [d^-1]
FISH_BENTH_K_MMOLC: float = 80.0       # Holling Type-II half-saturation benthic detritus [mmol C m^-2]
FISH_PEL_UPTAKE_FP_D: float = 0.040    # Forage pelagic max encounter rate on plankton production [d^-1]
FISH_PEL_UPTAKE_LP_D: float = 0.008    # Direct plankton uptake rate for juvenile large pelagic [d^-1]
FISH_F_MORT_PELLET: float = 0.50       # Fraction of natural mortality routed to sinking carcasses [-]
FISH_PPMR_SIGMA_LN: float = 1.50       # Log-space width of predator-prey mass ratio kernel [-]

# Pellet water-column remineralization (Bianchi et al., 2021: fast pellets reach deep ocean)
PELLET_REMIN_REF_D: float = 0.20       # Remineralization rate at 10 degC [d^-1] (L* = 200/0.20 = 1000 m)
PELLET_EA_REMIN_EV: float = 0.45       # Arrhenius activation energy for pellet remineralization [eV]

# Bioeconomic fleet parameters (Carozza et al., 2017; Galbraith et al., 2017; Guiet et al., 2024)
# Guild order: (forage pelagic, large pelagic, demersal)
FISH_CATCHABILITY_M2_WS: tuple[float, float, float] = (5.0e-5, 6.5e-5, 5.5e-5)
FISH_EFFORT_COST_USD_WM2S: tuple[float, float, float] = (1.6e-9, 2.4e-9, 2.2e-9)
FISH_EFFORT_RELAX_YR: float = 2.0      # Profit-response fleet turnover rate [yr^-1]
FISH_EFFORT_SEED_WM2: float = 1.0e-6   # Minimum active fleet seed when fisheries are enabled [W m^-2]
FISH_EFFORT_MAX_WM2: float = 0.5       # Numerical upper bound on local effort density [W m^-2]
FISH_SELECTIVITY_M50_KG: float = 0.20  # 50% gear selectivity body mass [kg]
FISH_SELECTIVITY_SLOPE: float = 2.0    # Logistic selectivity steepness in ln(m) [-]

# Module-level cache for static size-spectrum kernels keyed by (device, dtype)
_KERNEL_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}


def _get_static_kernels(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """Return cached mass grid, allometric scalings, gear selectivity, and PPMR kernel."""
    key = (device, dtype)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    log_edges = torch.linspace(
        math.log(FISH_MIN_MASS_KG),
        math.log(FISH_MAX_MASS_KG),
        N_FISH_BINS + 1,
        device="cpu",
        dtype=torch.float64,
    )
    mass_edges = torch.exp(log_edges).to(device=device, dtype=dtype)
    log_centers = 0.5 * (log_edges[:-1] + log_edges[1:])
    mass_centers = torch.exp(log_centers).to(device=device, dtype=dtype)

    # Allometric specific rate scaling (m / 1 kg)^(b - 1)
    allom_rate = torch.exp((FISH_B_ALLOM - 1.0) * log_centers).to(device=device, dtype=dtype)

    # Gear selectivity turning on around FISH_SELECTIVITY_M50_KG
    sel_logit = FISH_SELECTIVITY_SLOPE * (log_centers - math.log(FISH_SELECTIVITY_M50_KG))
    selectivity = torch.sigmoid(sel_logit).to(device=device, dtype=dtype)

    # Predator-prey mass ratio kernel K[j_pred, j_prey] for large pelagic -> forage pelagic
    log_m_pred = log_centers.unsqueeze(1)
    log_m_prey = log_centers.unsqueeze(0)
    log_diff = log_m_pred - log_m_prey - math.log(FISH_BETA_PPMR)
    k_ppmr = torch.exp(-0.5 * (log_diff / FISH_PPMR_SIGMA_LN) ** 2).to(device=device, dtype=dtype)

    # Smooth normalized feeding/recruitment distribution across bins per guild [3, 25]
    # Forage pelagic peaks at small-medium sizes; large pelagic & demersal span broader sizes.
    w_fp = torch.exp(-0.35 * (log_centers - math.log(0.08)) ** 2)
    w_lp = torch.exp(-0.20 * (log_centers - math.log(1.5)) ** 2)
    w_dm = torch.exp(-0.22 * (log_centers - math.log(0.8)) ** 2)
    w_intake = torch.stack([w_fp / w_fp.sum(), w_lp / w_lp.sum(), w_dm / w_dm.sum()], dim=0).to(
        device=device, dtype=dtype
    )

    # Small-size recruitment weight for pelagic plankton ingestion entering juvenile bins
    w_juv_lp = torch.exp(-0.45 * (log_centers - math.log(0.05)) ** 2)
    w_juv_lp = (w_juv_lp / w_juv_lp.sum()).to(device=device, dtype=dtype)

    # Reference 1 kg normalization helper
    q_guild = torch.tensor(FISH_CATCHABILITY_M2_WS, device=device, dtype=dtype)
    c_guild = torch.tensor(FISH_EFFORT_COST_USD_WM2S, device=device, dtype=dtype)

    result = (mass_edges, mass_centers, allom_rate, selectivity, k_ppmr, w_intake, w_juv_lp, q_guild, c_guild)
    _KERNEL_CACHE[key] = result
    return result


def _arrhenius_factor(temp_k: torch.Tensor, ea_ev: float, t_ref_k: float = FISH_T_REF_K) -> torch.Tensor:
    """Normalized van 't Hoff-Arrhenius factor exp(-(E_a/k_B) * (1/T - 1/T_ref))."""
    t_safe = torch.clamp(temp_k, min=268.15, max=315.15)
    exponent = -(ea_ev / K_BOLTZMANN_EV_K) * (1.0 / t_safe - 1.0 / t_ref_k)
    return torch.exp(torch.clamp(exponent, min=-10.0, max=10.0))


@dataclass
class MarineFishState:
    """Prognostic 3-guild x 25-bin fish size spectrum, benthic reservoir, EEZ, & fleet state."""

    # Body mass discretization [kg]
    mass_edges_kg: torch.Tensor              # [26] float32
    mass_centers_kg: torch.Tensor            # [25] float32

    # Prognostic biomass spectrum [N_o, 3, 25] in mmol C m^-2 per bin
    # (fish_spec.sum(dim=(1, 2)) gives total fish carbon [mmol C m^-2])
    fish_spec: torch.Tensor
    fish_spec_comp: torch.Tensor             # Neumaier/Kahan compensator

    # Prognostic 2D benthic invertebrate/detritus reservoir [N_o]
    benthic_det_c: torch.Tensor              # [mmol C m^-2]
    benthic_det_n: torch.Tensor              # [mmol N m^-2]
    benthic_det_c_comp: torch.Tensor
    benthic_det_n_comp: torch.Tensor

    # Fleet effort density [N_o, 3] in W m^-2 & map-free geodesic EEZ assignment [N_o]
    fish_effort: torch.Tensor
    eez_nation_id: torch.Tensor              # int64: >= 0 nation ID, -1 High Seas or dry

    # 2D diagnostics [N_o]
    fish_biomass_gm2: torch.Tensor           # Total fish carbon biomass [g C m^-2]
    fish_catch_kgc_m2s: torch.Tensor         # Total harvested fish carbon [kg C m^-2 s^-1]
    fish_catch_kgn_m2s: torch.Tensor         # Total harvested fish nitrogen [kg N m^-2 s^-1]
    pellet_export_molc_m2s: torch.Tensor     # Fast fecal-pellet + carcass C flux [mol C m^-2 s^-1]
    pellet_export_moln_m2s: torch.Tensor     # Fast fecal-pellet + carcass N flux [mol N m^-2 s^-1]
    metabolic_o2_phi: torch.Tensor           # Biomass-weighted/ref Metabolic Index Phi [-]
    fish_resp_molc_m2s: torch.Tensor         # Aerobic fish respiration + remin [mol C m^-2 s^-1]
    fish_excr_moln_m2s: torch.Tensor         # Fish NH4+ excretion + remin [mol N m^-2 s^-1]

    # Per-guild harvest diagnostic [N_o, 3]
    fish_catch_guild_kgc_m2s: torch.Tensor | None = None


def init_marine_fish_state(
    n_o: int,
    wet_sfc: torch.Tensor,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    eez_nation_id: torch.Tensor | None = None,
) -> MarineFishState:
    """Initialize a map-free, conservative marine fish & benthic detritus state on `n_o` ocean cells."""
    dev = torch.device(device) if device is not None else wet_sfc.device
    wet_mask = (wet_sfc.to(device=dev, dtype=dtype) > 0.5).to(dtype)

    mass_edges, mass_centers, *_ = _get_static_kernels(dev, dtype)

    # Map-free Sheldon-like initial spectrum (~1.8 g C m^-2 = 150 mmol C m^-2 total on wet cells)
    sheldon_shape = mass_centers.pow(-0.05)
    sheldon_shape = sheldon_shape / sheldon_shape.sum()
    guild_shares = torch.tensor([0.50, 0.25, 0.25], device=dev, dtype=dtype)
    base_mmolc = 150.0
    fish_spec = (
        base_mmolc
        * wet_mask.view(n_o, 1, 1)
        * guild_shares.view(1, N_FISH_GUILDS, 1)
        * sheldon_shape.view(1, 1, N_FISH_BINS)
    ).contiguous()

    benthic_det_c = (50.0 * wet_mask).contiguous()
    benthic_det_n = ((50.0 / (106.0 / 16.0)) * wet_mask).contiguous()

    if eez_nation_id is None:
        eez_id = torch.full((n_o,), -1, device=dev, dtype=torch.int64)
    else:
        eez_id = eez_nation_id.to(device=dev, dtype=torch.int64).clone()
        eez_id = torch.where(wet_mask > 0.5, eez_id, torch.full_like(eez_id, -1))

    zeros_no = torch.zeros((n_o,), device=dev, dtype=dtype)
    zeros_no_g = torch.zeros((n_o, N_FISH_GUILDS), device=dev, dtype=dtype)
    fish_biomass_gm2 = fish_spec.sum(dim=(1, 2)) * (M_CARBON_KG_MOL)  # mmol C * g/mmol = 0.012011 g C

    return MarineFishState(
        mass_edges_kg=mass_edges.clone(),
        mass_centers_kg=mass_centers.clone(),
        fish_spec=fish_spec,
        fish_spec_comp=torch.zeros_like(fish_spec),
        benthic_det_c=benthic_det_c,
        benthic_det_n=benthic_det_n,
        benthic_det_c_comp=torch.zeros_like(benthic_det_c),
        benthic_det_n_comp=torch.zeros_like(benthic_det_n),
        fish_effort=zeros_no_g.clone(),
        eez_nation_id=eez_id,
        fish_biomass_gm2=fish_biomass_gm2,
        fish_catch_kgc_m2s=zeros_no.clone(),
        fish_catch_kgn_m2s=zeros_no.clone(),
        pellet_export_molc_m2s=zeros_no.clone(),
        pellet_export_moln_m2s=zeros_no.clone(),
        metabolic_o2_phi=zeros_no.clone(),
        fish_resp_molc_m2s=zeros_no.clone(),
        fish_excr_moln_m2s=zeros_no.clone(),
        fish_catch_guild_kgc_m2s=zeros_no_g.clone(),
    )


def build_map_free_eez_map(
    ocn_lat_rad: torch.Tensor,
    ocn_lon_rad: torch.Tensor,
    ocn_wet_sfc: torch.Tensor,
    land_lat_rad: torch.Tensor,
    land_lon_rad: torch.Tensor,
    land_nation_id: torch.Tensor,
    eez_radius_km: float = EEZ_RADIUS_KM,
    chunk_o: int = 4096,
    chunk_l: int = 4096,
) -> torch.Tensor:
    """Assign each wet ocean cell within `eez_radius_km` of coastal land to the nearest nation.

    Uses chunked vectorized haversine chord distance `a = sin^2(dlat/2) + cos(lat1)cos(lat2)sin^2(dlon/2)`
    with monotonic threshold comparison `a <= sin^2(r / (2 R_E))` to avoid `sqrt`/`asin` overhead
    and keep peak GPU memory bounded even on high-resolution SCVT ocean meshes (e.g., OG7).
    High Seas cells and dry ocean cells receive `-1`.
    """
    dev = ocn_lat_rad.device
    n_o = int(ocn_lat_rad.shape[0])
    eez_out = torch.full((n_o,), -1, device=dev, dtype=torch.int64)

    valid_land = (
        (land_nation_id >= 0)
        & torch.isfinite(land_lat_rad)
        & torch.isfinite(land_lon_rad)
    )
    if not bool(valid_land.any()) or n_o == 0 or eez_radius_km <= 0.0:
        return eez_out

    l_lat = land_lat_rad[valid_land].to(dtype=torch.float32)
    l_lon = land_lon_rad[valid_land].to(dtype=torch.float32)
    l_nat = land_nation_id[valid_land].to(dtype=torch.int64)
    l_cos = torch.cos(l_lat)
    n_l = int(l_lat.shape[0])

    o_lat_all = ocn_lat_rad.to(dtype=torch.float32)
    o_lon_all = ocn_lon_rad.to(dtype=torch.float32)
    o_wet = ocn_wet_sfc.to(device=dev, dtype=torch.float32) > 0.5

    # Monotonic haversine chord threshold for d <= eez_radius_km
    half_ang = min(0.5 * float(eez_radius_km) / R_EARTH_KM, 0.5 * math.pi)
    a_thresh = math.sin(half_ang) ** 2

    # Iterate only over fixed-size memory tiles (no per-cell Python loop)
    for o0 in range(0, n_o, chunk_o):
        o1 = min(o0 + chunk_o, n_o)
        wet_tile = o_wet[o0:o1]
        if not bool(wet_tile.any()):
            continue
        lat_o = o_lat_all[o0:o1].unsqueeze(1)          # [B_o, 1]
        lon_o = o_lon_all[o0:o1].unsqueeze(1)          # [B_o, 1]
        cos_o = torch.cos(lat_o)                       # [B_o, 1]

        best_a = torch.full((o1 - o0,), float("inf"), device=dev, dtype=torch.float32)
        best_nat = torch.full((o1 - o0,), -1, device=dev, dtype=torch.int64)

        for l0 in range(0, n_l, chunk_l):
            l1 = min(l0 + chunk_l, n_l)
            dlat = 0.5 * (lat_o - l_lat[l0:l1].unsqueeze(0))
            dlon = 0.5 * (lon_o - l_lon[l0:l1].unsqueeze(0))
            sin_dlat = torch.sin(dlat)
            sin_dlon = torch.sin(dlon)
            a_mat = sin_dlat * sin_dlat + (cos_o * l_cos[l0:l1].unsqueeze(0)) * (sin_dlon * sin_dlon)

            tile_min_a, tile_idx = torch.min(a_mat, dim=1)
            improve = tile_min_a < best_a
            best_a = torch.where(improve, tile_min_a, best_a)
            best_nat = torch.where(improve, l_nat[l0:l1][tile_idx], best_nat)

        in_eez = wet_tile & (best_a <= a_thresh)
        eez_out[o0:o1] = torch.where(in_eez, best_nat, torch.full_like(best_nat, -1))

    return eez_out


def compute_metabolic_o2_index(
    o2_mmol_m3: torch.Tensor,
    temp_k: torch.Tensor,
    sal_psu: torch.Tensor,
    mass_kg: torch.Tensor | float,
    z_m: torch.Tensor | float = 0.0,
    a_o: float = 3.5,
    eps: float = 0.22,
    e_o_ev: float = 0.45,
) -> torch.Tensor:
    """Compute the Deutsch et al. (2015) Metabolic Index Phi [-].

    Normalized using Garcia & Gordon (1992) O2 saturation and reference temperature
    `T_ref = 283.15 K` (10 degC) so normoxic 10 degC surface water yields `Phi ~ 3-5`
    (specifically `Phi = a_o = 3.5` at `m = 1 kg`, 100% O2 saturation) while hypoxic
    OMZ waters (`O2 < 20 mmol m^-3`) drop below `Phi < 1.0`.

    Reference: Deutsch et al. (2015), *Science*, 348, 1132-1135, Eq. (1).
    """
    t_safe = torch.clamp(temp_k, min=268.15, max=315.15)
    o2_sat = compute_o2_saturation_mmol_m3(t_safe, sal_psu)
    o2_pos = torch.clamp(o2_mmol_m3, min=0.0)

    if isinstance(z_m, torch.Tensor):
        z_pos = torch.clamp(z_m, min=0.0)
    else:
        z_pos = max(float(z_m), 0.0)

    # Hydrostatic pressure fugacity factor (~1.3e-4 m^-1; Enns et al., 1965)
    p_bar_pa = (C.RHO_SEAWATER * C.GRAVITY) * z_pos
    fug_fac = torch.exp(torch.clamp((V_O2_M3_MOL * p_bar_pa) / (C.R_GAS_UNIVERSAL * t_safe), min=0.0, max=2.0))

    # Partial pressure pO2 [atm] normalized by standard dry-air atmospheric pO2 [atm]
    p_o2_atm = C.O2_MIXING_RATIO * (o2_pos / torch.clamp(o2_sat, min=1.0)) * fug_fac
    p_o2_norm = p_o2_atm / C.O2_MIXING_RATIO

    if isinstance(mass_kg, torch.Tensor):
        m_safe = torch.clamp(mass_kg, min=1.0e-4)
        m_term = m_safe.pow(-eps)
    else:
        m_term = max(float(mass_kg), 1.0e-4) ** (-eps)

    # Equivalent to 1 / exp(-(E_o/k_B) * (1/T - 1/T_ref)): decreases with warming
    arrh_inv = torch.exp(
        torch.clamp((e_o_ev / K_BOLTZMANN_EV_K) * (1.0 / t_safe - 1.0 / FISH_T_REF_K), min=-10.0, max=10.0)
    )
    return a_o * m_term * p_o2_norm * arrh_inv


def _o2_scope_factor(phi: torch.Tensor) -> torch.Tensor:
    """Smooth aerobic-scope modifier from Metabolic Index Phi [-]."""
    phi_pos = torch.clamp(phi, min=0.0)
    phi2 = phi_pos * phi_pos
    return torch.clamp(phi2 / (phi2 + 1.0), min=1.0e-3, max=1.0)


def step_marine_fish_and_fisheries(
    state: MarineFishState,
    *,
    wet_sfc: torch.Tensor,
    t_pel_k: torch.Tensor,
    t_bot_k: torch.Tensor,
    o2_pel_mmol_m3: torch.Tensor,
    o2_bot_mmol_m3: torch.Tensor,
    sal_pel_psu: torch.Tensor,
    sal_bot_psu: torch.Tensor,
    npp_int_molc_m2s: torch.Tensor,
    det_rain_c_mol_m2s: torch.Tensor,
    det_rain_n_mol_m2s: torch.Tensor,
    fe_sfc_nm: torch.Tensor,
    depth_m: torch.Tensor,
    dt: float,
    dist_coast_km: torch.Tensor | None = None,
    enable_fisheries: bool = False,
    nation_msy_reg: torch.Tensor | None = None,
    nation_subsidy: torch.Tensor | None = None,
    high_seas_moratorium_active: bool = False,
    fish_price_usd_kgc: float = 2.5,
    close_cn_strict: bool = True,
    cell_area_m2: torch.Tensor | None = None,
    n_nations: int | None = None,
) -> dict[str, torch.Tensor]:
    """Advance the 3-guild x 25-bin fish size spectrum, benthic reservoir, and fleet effort by `dt` [s].

    All time updates use unconditionally positive exact exponential integration or
    closed telescoping upwind fluxes with Neumaier/Kahan float32 compensation
    (zero explicit Forward Euler, zero per-cell/per-bin Python loops, zero mid-step
    CPU-GPU synchronizations).

    Returns exact ocean biogeochemical coupling fluxes (`mol m^-2 s^-1`) and optional
    national fishery summaries:
      - `d_dic_molc_m2s`, `d_nh4_moln_m2s`, `d_o2_molo2_m2s`, `d_alk_moleq_m2s`
      - `d_npp_used_molc_m2s`, `d_npp_used_moln_m2s`
      - `pellet_c_mol_m2s`, `pellet_n_mol_m2s`
      - `harvest_c_kgc_m2s`, `harvest_n_kgn_m2s`
      - `catch_by_nation_kgc_yr`, `effort_cost_by_nation_tusd_yr`
    """
    dev = state.fish_spec.device
    dtype = state.fish_spec.dtype
    n_o = int(state.fish_spec.shape[0])
    dt_s = max(float(dt), 0.0)
    inv_dt = (1.0 / dt_s) if dt_s > 0.0 else 0.0
    dt_d = dt_s / C.SECONDS_PER_DAY

    wet = (wet_sfc.to(device=dev, dtype=dtype) > 0.5).to(dtype)
    wet_3d = wet.view(n_o, 1, 1)
    wet_2d = wet.view(n_o, 1)
    dlnm = (math.log(FISH_MAX_MASS_KG) - math.log(FISH_MIN_MASS_KG)) / float(N_FISH_BINS)

    (
        _mass_edges,
        mass_centers,
        allom_rate,
        selectivity,
        k_ppmr,
        w_intake,
        w_juv_lp,
        q_guild,
        c_guild,
    ) = _get_static_kernels(dev, dtype)

    # Zero-step fast path keeps diagnostics synchronized without altering state
    if dt_s == 0.0:
        zeros_no = torch.zeros((n_o,), device=dev, dtype=dtype)
        k_n = (
            int(nation_msy_reg.shape[0]) if nation_msy_reg is not None
            else int(nation_subsidy.shape[0]) if nation_subsidy is not None
            else int(n_nations) if n_nations is not None
            else 0
        )
        zeros_k = torch.zeros((k_n,), device=dev, dtype=dtype)
        return {
            "d_dic_molc_m2s": zeros_no,
            "d_nh4_moln_m2s": zeros_no,
            "d_o2_molo2_m2s": zeros_no,
            "d_alk_moleq_m2s": zeros_no,
            "d_npp_used_molc_m2s": zeros_no,
            "d_npp_used_moln_m2s": zeros_no,
            "pellet_c_mol_m2s": zeros_no,
            "pellet_n_mol_m2s": zeros_no,
            "harvest_c_kgc_m2s": zeros_no,
            "harvest_n_kgn_m2s": zeros_no,
            "catch_by_nation_kgc_yr": zeros_k,
            "effort_cost_by_nation_tusd_yr": zeros_k.clone(),
        }

    # 1. Environmental modifiers: asymmetric Arrhenius (0.47 > 0.41 eV), Metabolic Index Phi, Fe scope
    f_tg_pel = _arrhenius_factor(t_pel_k, FISH_EA_GROWTH_EV)          # [N_o]
    f_tm_pel = _arrhenius_factor(t_pel_k, FISH_EA_MORT_EV)            # [N_o]
    f_tg_bot = _arrhenius_factor(t_bot_k, FISH_EA_GROWTH_EV)          # [N_o]
    f_tm_bot = _arrhenius_factor(t_bot_k, FISH_EA_MORT_EV)            # [N_o]

    m_row = mass_centers.view(1, N_FISH_BINS)
    phi_pel = compute_metabolic_o2_index(
        o2_pel_mmol_m3.unsqueeze(1), t_pel_k.unsqueeze(1), sal_pel_psu.unsqueeze(1), m_row, z_m=0.0
    )                                                                  # [N_o, 25]
    phi_bot = compute_metabolic_o2_index(
        o2_bot_mmol_m3.unsqueeze(1),
        t_bot_k.unsqueeze(1),
        sal_bot_psu.unsqueeze(1),
        m_row,
        z_m=torch.clamp(depth_m, min=0.0).unsqueeze(1),
    )                                                                  # [N_o, 25]
    phi_guild = torch.stack([phi_pel, phi_pel, phi_bot], dim=1)       # [N_o, 3, 25]
    f_o2_guild = _o2_scope_factor(phi_guild)                          # [N_o, 3, 25]

    f_tg_guild = torch.stack([f_tg_pel, f_tg_pel, f_tg_bot], dim=1).unsqueeze(2)  # [N_o, 3, 1]
    f_tm_guild = torch.stack([f_tm_pel, f_tm_pel, f_tm_bot], dim=1).unsqueeze(2)  # [N_o, 3, 1]

    fe_pos = torch.clamp(fe_sfc_nm, min=0.0)
    f_fe = fe_pos / (fe_pos + FISH_FE_HALF_SAT_NM)                    # [N_o]

    # Current state snapshot (non-negative)
    b0 = torch.clamp(state.fish_spec, min=0.0) * wet_3d               # [N_o, 3, 25] mmol C m^-2

    # Biomass-weighted mean Metabolic Index Phi (falls back to 1 kg pelagic Phi when empty)
    b_tot = b0.sum(dim=(1, 2))
    phi_1kg_pel = compute_metabolic_o2_index(o2_pel_mmol_m3, t_pel_k, sal_pel_psu, 1.0, z_m=0.0)
    phi_diag = torch.where(
        b_tot > 1.0e-12,
        (b0 * phi_guild).sum(dim=(1, 2)) / torch.clamp(b_tot, min=1.0e-12),
        phi_1kg_pel,
    ) * wet

    # 2. Natural mortality + Baranov fishing harvest (exact exponential, unconditionally positive)
    m_rate = (FISH_M0_REF_D / C.SECONDS_PER_DAY) * allom_rate.view(1, 1, N_FISH_BINS) * f_tm_guild
    m_rate = m_rate * wet_3d                                           # [N_o, 3, 25] s^-1

    eez = state.eez_nation_id
    is_eez = eez >= 0
    is_high_seas = (~is_eez) & (wet > 0.5)
    eez_safe = torch.clamp(eez, min=0)

    # Resolve optional per-nation vectors without any CPU-GPU sync
    k_n = (
        int(nation_msy_reg.shape[0]) if nation_msy_reg is not None
        else int(nation_subsidy.shape[0]) if nation_subsidy is not None
        else int(n_nations) if n_nations is not None
        else 0
    )

    if nation_msy_reg is not None and int(nation_msy_reg.shape[0]) > 0:
        reg_max = int(nation_msy_reg.shape[0]) - 1
        reg_cell = torch.where(
            is_eez,
            torch.clamp(nation_msy_reg.to(device=dev, dtype=dtype)[torch.clamp(eez_safe, max=reg_max)], 0.0, 1.0),
            torch.zeros((n_o,), device=dev, dtype=dtype),
        )
    else:
        reg_cell = torch.zeros((n_o,), device=dev, dtype=dtype)

    if nation_subsidy is not None and int(nation_subsidy.shape[0]) > 0:
        sub_max = int(nation_subsidy.shape[0]) - 1
        sub_cell = torch.where(
            is_eez,
            torch.clamp(nation_subsidy.to(device=dev, dtype=dtype)[torch.clamp(eez_safe, max=sub_max)], 0.0, 0.9),
            torch.zeros((n_o,), device=dev, dtype=dtype),
        )
    else:
        sub_cell = torch.zeros((n_o,), device=dev, dtype=dtype)

    effort = torch.clamp(state.fish_effort, min=0.0) * wet_2d
    if enable_fisheries:
        # Seed minimal latent fleet presence where legal so fleets can enter profitable cells
        legal_mask = wet_2d.clone()
        if high_seas_moratorium_active:
            legal_mask = torch.where(is_high_seas.unsqueeze(1), torch.zeros_like(legal_mask), legal_mask)
        effort = torch.where(
            legal_mask > 0.5,
            torch.clamp(effort, min=FISH_EFFORT_SEED_WM2, max=FISH_EFFORT_MAX_WM2),
            torch.zeros_like(effort),
        )
        f_raw = effort.unsqueeze(2) * q_guild.view(1, N_FISH_GUILDS, 1) * selectivity.view(1, 1, N_FISH_BINS)
        # MSY cap scales smoothly with local reference natural mortality (F_MSY ~ 0.6 * M_ref)
        f_msy = 0.60 * m_rate
        f_capped = torch.minimum(f_raw, f_msy)
        reg_3d = reg_cell.view(n_o, 1, 1)
        f_rate = (f_raw * (1.0 - reg_3d) + f_capped * reg_3d) * legal_mask.unsqueeze(2)
    else:
        effort = torch.zeros_like(effort)
        f_rate = torch.zeros_like(m_rate)

    z_rate = m_rate + f_rate
    z_dt = torch.clamp(z_rate * dt_s, min=0.0, max=20.0)
    loss_frac = -torch.expm1(-z_dt)
    total_loss_c = b0 * loss_frac                                      # [N_o, 3, 25] mmol C m^-2
    z_safe = torch.where(z_rate > 0.0, z_rate, torch.ones_like(z_rate))
    mort_c = torch.where(z_rate > 0.0, total_loss_c * (m_rate / z_safe), torch.zeros_like(total_loss_c))
    catch_c = total_loss_c - mort_c                                    # Exact: mort_c + catch_c == total_loss_c
    b_surv = torch.clamp(b0 - total_loss_c, min=0.0)

    # 3. Benthic detritus reservoir: rain input + conservative demersal foraging
    det_rain_c_mmol = torch.clamp(det_rain_c_mol_m2s, min=0.0) * MOL_TO_MMOL * dt_s * wet
    det_rain_n_mmol = torch.clamp(det_rain_n_mol_m2s, min=0.0) * MOL_TO_MMOL * dt_s * wet
    benth_c_avail = torch.clamp(state.benthic_det_c, min=0.0) * wet + det_rain_c_mmol
    benth_n_avail = torch.clamp(state.benthic_det_n, min=0.0) * wet + det_rain_n_mmol

    b_dem = b_surv[:, 2, :]                                            # [N_o, 25]
    holling_benth = benth_c_avail / (benth_c_avail + FISH_BENTH_K_MMOLC)
    dem_demand_per_bin = (
        b_dem
        * (FISH_BENTH_CMAX_D / C.SECONDS_PER_DAY)
        * allom_rate.view(1, N_FISH_BINS)
        * f_tg_bot.unsqueeze(1)
        * f_o2_guild[:, 2, :]
        * holling_benth.unsqueeze(1)
        * dt_s
    )                                                                  # [N_o, 25]
    dem_demand_tot = dem_demand_per_bin.sum(dim=1)                     # [N_o]
    benth_rate_dt = torch.where(
        benth_c_avail > 1.0e-12,
        dem_demand_tot / torch.clamp(benth_c_avail, min=1.0e-12),
        torch.zeros_like(dem_demand_tot),
    )
    benth_frac = -torch.expm1(-torch.clamp(benth_rate_dt, min=0.0, max=20.0))
    benth_c_in = benth_c_avail * benth_frac                            # [N_o] mmol C m^-2
    benth_n_in = benth_n_avail * benth_frac                            # [N_o] mmol N m^-2
    benth_c_next = torch.clamp(benth_c_avail - benth_c_in, min=0.0)
    benth_n_next = torch.clamp(benth_n_avail - benth_n_in, min=0.0)

    # Distribute benthic uptake across demersal size bins using exact demand weights
    dem_w = torch.where(
        dem_demand_tot.unsqueeze(1) > 1.0e-18,
        dem_demand_per_bin / torch.clamp(dem_demand_tot.unsqueeze(1), min=1.0e-18),
        w_intake[2].view(1, N_FISH_BINS).expand(n_o, N_FISH_BINS),
    )
    ing_c_dem = benth_c_in.unsqueeze(1) * dem_w                        # [N_o, 25]
    ing_n_dem = benth_n_in.unsqueeze(1) * dem_w                        # [N_o, 25]

    # 4. Pelagic plankton intake (iron-scope limited; exact exponential cap <= npp_avail)
    npp_avail_c = torch.clamp(npp_int_molc_m2s, min=0.0) * MOL_TO_MMOL * dt_s * f_fe * wet  # [N_o]
    b_fp = b_surv[:, 0, :]
    b_lp = b_surv[:, 1, :]
    scope_pel_fp = f_tg_pel.unsqueeze(1) * f_o2_guild[:, 0, :] * allom_rate.view(1, N_FISH_BINS)
    scope_pel_lp = f_tg_pel.unsqueeze(1) * f_o2_guild[:, 1, :] * allom_rate.view(1, N_FISH_BINS)

    # Include slight baseline recruitment capacity so depleted pelagic guilds recover when NPP > 0
    cap_fp = (b_fp + 0.05 * w_intake[0].view(1, N_FISH_BINS)) * (FISH_PEL_UPTAKE_FP_D / C.SECONDS_PER_DAY) * scope_pel_fp * dt_s
    cap_lp = (b_lp + 0.01 * w_juv_lp.view(1, N_FISH_BINS)) * (FISH_PEL_UPTAKE_LP_D / C.SECONDS_PER_DAY) * scope_pel_lp * dt_s
    cap_pel_tot = cap_fp.sum(dim=1) + cap_lp.sum(dim=1)                # [N_o]
    # Fraction of available NPP routed into fish trophic base (bounded strictly < 1)
    pel_rate_dt = torch.where(
        npp_avail_c > 1.0e-18,
        cap_pel_tot / torch.clamp(npp_avail_c, min=1.0e-18),
        torch.zeros_like(cap_pel_tot),
    )
    npp_frac = -torch.expm1(-torch.clamp(pel_rate_dt, min=0.0, max=20.0))
    npp_used_c = npp_avail_c * npp_frac                                # [N_o] mmol C m^-2
    npp_used_n = npp_used_c / FISH_CN_RATIO if close_cn_strict else npp_used_c / (106.0 / 16.0)

    cap_safe = torch.clamp(cap_pel_tot, min=1.0e-18).unsqueeze(1)
    ing_c_fp_pel = torch.where(
        cap_pel_tot.unsqueeze(1) > 1.0e-18,
        npp_used_c.unsqueeze(1) * (cap_fp / cap_safe),
        torch.zeros_like(cap_fp),
    )
    ing_c_lp_pel = torch.where(
        cap_pel_tot.unsqueeze(1) > 1.0e-18,
        npp_used_c.unsqueeze(1) * (cap_lp / cap_safe),
        torch.zeros_like(cap_lp),
    )
    cn_pel = FISH_CN_RATIO if close_cn_strict else (106.0 / 16.0)
    ing_n_fp_pel = ing_c_fp_pel / cn_pel
    ing_n_lp_pel = ing_c_lp_pel / cn_pel

    # 5. Large pelagic Holling Type-II predation on forage pelagic (PPMR kernel matmul)
    f_avail_lp = torch.matmul(b_fp, k_ppmr.T)                          # [N_o, 25] mmol C m^-2
    holling_pred = f_avail_lp / (f_avail_lp + FISH_PRED_K_MMOLC)
    pred_demand_lp = (
        b_lp
        * (FISH_PRED_CMAX_D / C.SECONDS_PER_DAY)
        * scope_pel_lp
        * holling_pred
        * dt_s
    )                                                                  # [N_o, 25]
    # Weight prey vulnerability matrix [N_o, 25_prey] proportionally to predator kernel demand
    # For each prey bin i, total demand = sum_j pred_demand_lp[j] * (b_fp[i] * K[j,i] / f_avail_lp[j])
    f_avail_safe = torch.clamp(f_avail_lp, min=1.0e-18)
    pred_weight_j = pred_demand_lp / f_avail_safe                      # [N_o, 25]
    prey_rate_dt = torch.matmul(pred_weight_j, k_ppmr)                 # [N_o, 25] dimensionless
    prey_loss_frac = -torch.expm1(-torch.clamp(prey_rate_dt, min=0.0, max=20.0))
    pred_loss_fp = b_fp * prey_loss_frac                               # [N_o, 25] exact loss from forage

    # Exact back-projection to predator gain so sum_i pred_loss_fp == sum_j pred_gain_lp identically
    denom_i = torch.clamp(prey_rate_dt, min=1.0e-18)
    scale_i = torch.where(prey_rate_dt > 1.0e-18, prey_loss_frac / denom_i, torch.zeros_like(prey_rate_dt))
    pred_gain_lp = pred_weight_j * torch.matmul(b_fp * scale_i, k_ppmr.T)  # [N_o, 25]
    # Guard any tiny float32 rounding residual in total transfer
    b_fp_post_pred = torch.clamp(b_fp - pred_loss_fp, min=0.0)

    # Assemble total per-guild, per-bin ingestion [N_o, 3, 25]
    ing_c = torch.stack([ing_c_fp_pel, ing_c_lp_pel + pred_gain_lp, ing_c_dem], dim=1)
    ing_n = torch.stack(
        [ing_n_fp_pel, ing_n_lp_pel + pred_gain_lp / FISH_CN_RATIO, ing_n_dem],
        dim=1,
    )

    # 6. Assimilation, fast fecal pellets, stoichiometric homeostasis, respiration, & net growth
    pellet_ing_c = (1.0 - FISH_ASSIM_EFF) * ing_c
    pellet_ing_n = (1.0 - FISH_ASSIM_EFF) * ing_n
    assim_c = ing_c - pellet_ing_c
    assim_n = ing_n - pellet_ing_n

    # Strict stoichiometric homeostasis at FISH_CN_RATIO = 5.5
    homeo_c = torch.minimum(assim_c, assim_n * FISH_CN_RATIO)
    homeo_n = homeo_c / FISH_CN_RATIO
    overflow_resp_c = torch.clamp(assim_c - homeo_c, min=0.0)
    overflow_excr_n = torch.clamp(assim_n - homeo_n, min=0.0)

    f_net = FISH_TROPHIC_EFF / FISH_ASSIM_EFF                          # 0.15 / 0.70 ≈ 0.2143
    net_growth_c = f_net * homeo_c
    metab_resp_c = homeo_c - net_growth_c
    metab_excr_n = metab_resp_c / FISH_CN_RATIO

    # Combine natural mortality carcass pellets & water-column remineralization
    mort_pellet_c = FISH_F_MORT_PELLET * mort_c
    mort_remin_c = mort_c - mort_pellet_c
    pellet_c_mmol = (pellet_ing_c + mort_pellet_c).sum(dim=(1, 2))    # [N_o] mmol C m^-2
    pellet_n_mmol = (pellet_ing_n + mort_pellet_c / FISH_CN_RATIO).sum(dim=(1, 2))
    resp_c_mmol = (overflow_resp_c + metab_resp_c + mort_remin_c).sum(dim=(1, 2))
    excr_n_mmol = (overflow_excr_n + metab_excr_n + mort_remin_c / FISH_CN_RATIO).sum(dim=(1, 2))

    # Pre-advection biomass after predation losses and net growth additions
    b_surv_post = torch.stack([b_fp_post_pred, b_lp, b_dem], dim=1)
    b_pre_adv = torch.clamp(b_surv_post + net_growth_c, min=0.0)

    # 7. Conservative McKendrick-von Foerster somatic growth advection across the 25 bins
    # Loop-free, unconditionally positive, exact telescoping sum with bin-24 -> bin-0 spawning renewal.
    g_pot_rate = (
        (FISH_G0_REF_D / C.SECONDS_PER_DAY)
        * (allom_rate.view(1, 1, N_FISH_BINS) / dlnm)
        * f_tg_guild
        * f_o2_guild
    )
    # Food-modulated growth rate bounded smoothly by physiological allometric potential
    food_mod = torch.where(
        b_pre_adv > 1.0e-12,
        torch.clamp((homeo_c / torch.clamp(b_pre_adv, min=1.0e-12)) / (g_pot_rate * dlnm * dt_s + 1.0e-12), 0.1, 1.0),
        torch.zeros_like(b_pre_adv),
    )
    g_adv_rate = g_pot_rate * food_mod
    adv_frac = -torch.expm1(-torch.clamp(g_adv_rate[..., :-1] * dt_s, min=0.0, max=10.0))
    flux_adv = b_pre_adv[..., :-1] * adv_frac                          # [N_o, 3, 24]

    spawn_rate = (
        (FISH_SPAWN_REF_D / C.SECONDS_PER_DAY)
        * f_tg_guild
        * f_o2_guild[..., -1:]
    )
    spawn_flux = b_pre_adv[..., -1:] * (-torch.expm1(-torch.clamp(spawn_rate * dt_s, min=0.0, max=10.0)))

    out_flux = torch.cat([flux_adv, spawn_flux], dim=-1)               # [N_o, 3, 25]
    in_flux = torch.cat([spawn_flux, flux_adv], dim=-1)                # [N_o, 3, 25]
    delta_adv = in_flux - out_flux                                     # Zero-sum across dim=-1

    # Total state tendency applied via Neumaier/Kahan compensation
    delta_spec = (b_pre_adv - state.fish_spec) + delta_adv
    new_spec, new_spec_comp = _kahan_add(state.fish_spec, delta_spec, state.fish_spec_comp)
    new_spec = torch.clamp(new_spec, min=0.0) * wet_3d

    delta_bc = benth_c_next - state.benthic_det_c
    delta_bn = benth_n_next - state.benthic_det_n
    new_bc, new_bc_comp = _kahan_add(state.benthic_det_c, delta_bc, state.benthic_det_c_comp)
    new_bn, new_bn_comp = _kahan_add(state.benthic_det_n, delta_bn, state.benthic_det_n_comp)
    new_bc = torch.clamp(new_bc, min=0.0) * wet
    new_bn = torch.clamp(new_bn, min=0.0) * wet

    # Convert step budgets [mmol m^-2] -> fluxes [mol m^-2 s^-1] and [kg m^-2 s^-1]
    d_dic = resp_c_mmol * MMOL_TO_MOL * inv_dt
    d_nh4 = excr_n_mmol * MMOL_TO_MOL * inv_dt
    d_o2 = -R_O2_TO_C * d_dic
    d_alk = d_nh4                                                      # +1 eq Alk per mol NH4+ excreted
    d_npp_used_c = npp_used_c * MMOL_TO_MOL * inv_dt
    d_npp_used_n = npp_used_n * MMOL_TO_MOL * inv_dt
    pellet_c_flux = pellet_c_mmol * MMOL_TO_MOL * inv_dt
    pellet_n_flux = pellet_n_mmol * MMOL_TO_MOL * inv_dt

    catch_guild_mmol = catch_c.sum(dim=2)                              # [N_o, 3] mmol C m^-2
    catch_guild_kgc_m2s = catch_guild_mmol * (MMOL_TO_MOL * M_CARBON_KG_MOL * inv_dt)
    harvest_c_kgc_m2s = catch_guild_kgc_m2s.sum(dim=1)
    harvest_n_kgn_m2s = (catch_c.sum(dim=(1, 2)) / FISH_CN_RATIO) * (MMOL_TO_MOL * M_NITROGEN_KG_MOL * inv_dt)

    # 8. Bioeconomic fleet effort update (multiplicative exponential, unconditionally positive)
    if dist_coast_km is not None:
        dist_fac = 1.0 + torch.clamp(dist_coast_km.to(device=dev, dtype=dtype), min=0.0) / 500.0
    else:
        dist_fac = torch.where(is_eez, torch.ones((n_o,), device=dev, dtype=dtype), torch.full((n_o,), 2.0, device=dev, dtype=dtype))
    depth_pos = torch.clamp(depth_m.to(device=dev, dtype=dtype), min=0.0)
    depth_fac = torch.stack(
        [
            1.0 + 0.05 * (depth_pos / 1000.0),
            1.0 + 0.10 * (depth_pos / 1000.0),
            1.0 + 0.60 * (depth_pos / 1000.0),
        ],
        dim=1,
    )                                                                  # [N_o, 3]
    cost_rate = (
        c_guild.view(1, N_FISH_GUILDS)
        * dist_fac.unsqueeze(1)
        * depth_fac
        * (1.0 - sub_cell.unsqueeze(1))
    )                                                                  # [N_o, 3] USD W^-1 s^-1
    cost_usd_m2s = effort * cost_rate
    rev_usd_m2s = catch_guild_kgc_m2s * float(fish_price_usd_kgc)

    if enable_fisheries:
        legal_mask = wet_2d.clone()
        if high_seas_moratorium_active:
            legal_mask = torch.where(is_high_seas.unsqueeze(1), torch.zeros_like(legal_mask), legal_mask)
        profit_ratio = rev_usd_m2s / torch.clamp(cost_usd_m2s, min=1.0e-20) - 1.0
        dt_yr = dt_s / (C.SECONDS_PER_DAY * C.DAYS_PER_YEAR)
        growth_arg = torch.clamp(FISH_EFFORT_RELAX_YR * torch.clamp(profit_ratio, min=-1.0, max=4.0) * dt_yr, min=-2.0, max=2.0)
        new_effort = torch.clamp(effort * torch.exp(growth_arg), min=FISH_EFFORT_SEED_WM2, max=FISH_EFFORT_MAX_WM2) * legal_mask
        # MSY regulation smoothly dampens excessive effort toward sustainable baseline
        new_effort = new_effort * (1.0 - 0.5 * reg_cell.unsqueeze(1))
    else:
        new_effort = torch.zeros_like(effort)

    # 9. National aggregates (zero CPU-GPU syncs)
    sec_per_yr = C.SECONDS_PER_DAY * C.DAYS_PER_YEAR
    area = cell_area_m2.to(device=dev, dtype=dtype) if cell_area_m2 is not None else torch.ones((n_o,), device=dev, dtype=dtype)
    if k_n > 0:
        catch_nat = torch.zeros((k_n,), device=dev, dtype=dtype)
        cost_nat = torch.zeros((k_n,), device=dev, dtype=dtype)
        valid_eez = is_eez & (eez < k_n)
        idx_valid = torch.clamp(eez, min=0, max=k_n - 1)
        catch_cell_yr = torch.where(valid_eez, harvest_c_kgc_m2s * area * sec_per_yr, torch.zeros_like(harvest_c_kgc_m2s))
        # Thousand USD (tUSD) per year
        cost_cell_tusd_yr = torch.where(
            valid_eez,
            cost_usd_m2s.sum(dim=1) * area * sec_per_yr * 1.0e-3,
            torch.zeros_like(harvest_c_kgc_m2s),
        )
        catch_nat.scatter_add_(0, idx_valid, catch_cell_yr)
        cost_nat.scatter_add_(0, idx_valid, cost_cell_tusd_yr)
    else:
        catch_nat = torch.zeros((0,), device=dev, dtype=dtype)
        cost_nat = torch.zeros((0,), device=dev, dtype=dtype)

    # Commit updated state & diagnostics in-place
    state.fish_spec = new_spec
    state.fish_spec_comp = new_spec_comp
    state.benthic_det_c = new_bc
    state.benthic_det_n = new_bn
    state.benthic_det_c_comp = new_bc_comp
    state.benthic_det_n_comp = new_bn_comp
    state.fish_effort = new_effort

    state.fish_biomass_gm2 = new_spec.sum(dim=(1, 2)) * M_CARBON_KG_MOL
    state.fish_catch_kgc_m2s = harvest_c_kgc_m2s
    state.fish_catch_kgn_m2s = harvest_n_kgn_m2s
    state.fish_catch_guild_kgc_m2s = catch_guild_kgc_m2s
    state.pellet_export_molc_m2s = pellet_c_flux
    state.pellet_export_moln_m2s = pellet_n_flux
    state.metabolic_o2_phi = phi_diag
    state.fish_resp_molc_m2s = d_dic
    state.fish_excr_moln_m2s = d_nh4

    return {
        "d_dic_molc_m2s": d_dic,
        "d_nh4_moln_m2s": d_nh4,
        "d_o2_molo2_m2s": d_o2,
        "d_alk_moleq_m2s": d_alk,
        "d_npp_used_molc_m2s": d_npp_used_c,
        "d_npp_used_moln_m2s": d_npp_used_n,
        "pellet_c_mol_m2s": pellet_c_flux,
        "pellet_n_mol_m2s": pellet_n_flux,
        "harvest_c_kgc_m2s": harvest_c_kgc_m2s,
        "harvest_n_kgn_m2s": harvest_n_kgn_m2s,
        "catch_by_nation_kgc_yr": catch_nat,
        "effort_cost_by_nation_tusd_yr": cost_nat,
    }


def sink_fish_fecal_pellets_column(
    pellet_c_mol_m2s: torch.Tensor,
    pellet_n_mol_m2s: torch.Tensor,
    h_c: torch.Tensor,
    wet_cf: torch.Tensor,
    temp_k: torch.Tensor,
    dt: float,
    w_pellet_m_d: float = PELLET_W_SINK_M_D,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact, loop-free vertical remineralization of fast-sinking fish fecal pellets.

    Uses telescoping optical-depth attenuation with `-expm1(-dtau)` so:
        `sum_z (remin_c * h_c) + benthic_c == pellet_c_mol_m2s * dt`
    holds identically across arbitrary ocean bathymetries (`wet_cf`).

    Args:
        pellet_c_mol_m2s: `[N_o]` surface/epipelagic pellet C export rate [mol C m^-2 s^-1].
        pellet_n_mol_m2s: `[N_o]` surface/epipelagic pellet N export rate [mol N m^-2 s^-1].
        h_c: `[N_zo, N_o]` ocean layer thicknesses [m].
        wet_cf: `[N_zo, N_o]` wet cell mask (`1` wet, `0` dry/below seafloor).
        temp_k: `[N_zo, N_o]` ocean temperature [K].
        dt: timestep [s].
        w_pellet_m_d: pellet sinking speed [m d^-1] (default 200 m d^-1; Bianchi et al., 2021).

    Returns:
        `(remin_c, remin_n, benthic_c)` where `remin_c`, `remin_n` are `[N_zo, N_o]`
        in `mol m^-3` remineralized over `dt`, and `benthic_c` is `[N_o]` in `mol C m^-2`
        reaching the seafloor over `dt`.
    """
    dt_s = max(float(dt), 0.0)
    w_ms = max(float(w_pellet_m_d) / C.SECONDS_PER_DAY, 1.0e-8)
    wet = (wet_cf > 0.5).to(dtype=h_c.dtype)
    h_pos = torch.clamp(h_c, min=0.0)
    h_safe = torch.clamp(h_pos, min=1.0e-6)

    # Temperature-dependent remineralization rate [s^-1]
    r_k = (PELLET_REMIN_REF_D / C.SECONDS_PER_DAY) * _arrhenius_factor(temp_k, PELLET_EA_REMIN_EV)
    dtau = torch.clamp((r_k / w_ms) * h_pos * wet, min=0.0, max=40.0)

    tau_bot = torch.cumsum(dtau, dim=0)
    tau_top = tau_bot - dtau
    trans_top = torch.exp(-tau_top)
    f_remin = trans_top * (-torch.expm1(-dtau)) * wet                   # [N_zo, N_o]
    f_bot = torch.exp(-tau_bot[-1])                                    # [N_o]

    pellet_c_dt = torch.clamp(pellet_c_mol_m2s, min=0.0) * dt_s
    pellet_n_dt = torch.clamp(pellet_n_mol_m2s, min=0.0) * dt_s

    remin_c = (pellet_c_dt.unsqueeze(0) * f_remin) / h_safe
    remin_n = (pellet_n_dt.unsqueeze(0) * f_remin) / h_safe
    has_wet = wet.sum(dim=0) > 0.5
    benthic_c = torch.where(has_wet, pellet_c_dt * f_bot, torch.zeros_like(pellet_c_dt))
    return remin_c, remin_n, benthic_c
