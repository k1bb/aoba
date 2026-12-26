"""Map-Free Global-Parameter Mineral Dust Aerosol Module (Emission, Settling, Scavenging).

Dust mobilization follows the CLM5 dust scheme (Lawrence et al., 2020, CLM5 Tech. Note, Ch. 31;
Mahowald et al., 2006), itself based on the DEAD model of Zender et al. (2003). It is driven only by
the autonomous land-surface state (exposed LAI, fractional snow cover, top-layer liquid/ice soil water,
and friction velocity) with one global tuning factor `dust_emis_factor` (TOML default `4.5e-6`, scaled from
CLM5's `T = 5e-4` for map-free global `S = 1`), and no regional source-erodibility maps (CLM5 also
sets the erodibility `S = 1`).

References
----------
- Lawrence et al. (2020, CLM5 Tech. Note, Ch. 31, Eqs. 31.1-31.14) & Zender, Bian, & Newman (2003,
  J. Geophys. Res., 108, 4416): vertical dust flux F = T S f_m alpha Q_s sum(M), bare/vegetated
  mobilization fraction, Iversen & White (1982) threshold friction speed with Fecan et al. (1999)
  moisture factor, White (1979) saltation flux, Owen (1964) effect, and Marticorena & Bergametti
  (1995) clay-dependent sandblasting efficiency.
- Balkanski, Schulz, Claquin, & Guibert (2007, Atmos. Chem. Phys., 7, 81-95):
  Broadband shortwave & longwave mineral dust optical properties.

AOBA Formulation Reference: Sec. 10.3, Eq. (10.3) (Map-Free DEAD/CLM5 Mineral Dust Mobilization & Scavenging).
"""

from __future__ import annotations

import math
import torch

from aoba import constants as C
from aoba import surface as _sfc
from aoba.kernels import can_use_crm_metal, dispatch_dust_column_metal
from aoba.runtime import maybe_cuda_compile


# CLM5 / DEAD mobilization constants (Lawrence et al., 2020, Ch. 31; Zender et al., 2003)
DUST_VAI_MBL_THR: float = 0.3       # Leaf+stem area index above which no dust is mobilized (L+S)_t [m^2 m^-2] (Eq. 31.3)
DUST_CLAY_FRAC: float = 0.20        # Clay mass fraction of the single universal loam soil [-] (alpha uses min(clay, 0.2), Eq. 31.4)
DUST_SALT_CONST: float = 2.61       # Saltation constant c_s [-] (Eq. 31.5)
DUST_RHO_OSP: float = 2650.0        # Density of optimal saltation particles [kg m^-3] (Eq. 31.6)
DUST_D_OSP: float = 75.0e-6         # Diameter of optimal saltation particles [m] (Eq. 31.6)
DUST_RHO_SOIL_SOLID: float = 2700.0 # Soil mineral particle density for bulk density (1 - porosity) * 2700 [kg m^-3]
DUST_OWEN_COEF: float = 0.003       # Owen (1964) effect coefficient [s m^-1] (Eq. 31.12)
# Source-mode mass fractions, mass-median diameters, and geometric std devs (Table 31.1), integrated over the
# transported 0.1-10 um size range (Table 31.2) because AOBA carries a single dust tracer.
_DUST_SOURCE_MODES: tuple[tuple[float, float, float], ...] = (
    (0.036, 0.832e-6, 2.1),
    (0.957, 4.820e-6, 1.9),
    (0.007, 19.38e-6, 1.6),
)


def _transported_mass_fraction(d_min: float = 0.1e-6, d_max: float = 10.0e-6) -> float:
    """Sum of M_{i,j} over source modes i and all transport bins j spanning [d_min, d_max] (Eq. 31.14)."""
    tot = 0.0
    for m_i, d_v, s_g in _DUST_SOURCE_MODES:
        den = math.sqrt(2.0) * math.log(s_g)
        tot += 0.5 * m_i * (math.erf(math.log(d_max / d_v) / den) - math.erf(math.log(d_min / d_v) / den))
    return tot


DUST_TRANSPORTED_FRAC: float = _transported_mass_fraction(0.1e-6, 10.0e-6)  # = 0.871
DUST_FINE_EMIS_FRAC: float = _transported_mass_fraction(0.1e-6, 2.5e-6) / DUST_TRANSPORTED_FRAC      # ~0.208 (0.1-2.5 um)
DUST_COARSE_EMIS_FRAC: float = _transported_mass_fraction(2.5e-6, 10.0e-6) / DUST_TRANSPORTED_FRAC   # ~0.792 (2.5-10 um)
DUST_LEGACY_RESTART_FINE_FRAC: float = 0.35   # Atmospheric burden fine-mode share for legacy 1-mode restarts


def _dry_threshold_coefficient() -> float:
    """Density-independent part of the dry saltation threshold friction speed (Eqs. 31.6, 31.10-31.11)."""
    re_t = 0.38 + 1331.0 * (100.0 * DUST_D_OSP) ** 1.56
    if re_t <= 10.0:
        re_f = 0.1291 ** 2 / (-1.0 + 1.928 * re_t ** 0.0922)
    else:
        re_f = (0.120 * (1.0 - 0.0858 * math.exp(-0.0617 * (re_t - 10.0)))) ** 2
    icf = 1.0 + 6.0e-7 / (DUST_RHO_OSP * C.GRAVITY * DUST_D_OSP ** 2.5)
    return math.sqrt(re_f * DUST_RHO_OSP * C.GRAVITY * DUST_D_OSP * icf)  # u*_t,dry = 0.22662 / sqrt(rho_atm) (~0.21 m/s)


V_SETTLE_DUST: float = 4.0e-3        # Legacy single-mode settling velocity (~1.5 um radius) [m s^-1]
V_DEP_DUST: float = 6.0e-3           # Legacy single-mode dry deposition velocity [m s^-1]
ALPHA_WET_SCAV: float = 0.50         # Legacy single-mode wet scavenging coefficient [m^2 kg^-1]
# 2-mode size-segregated removal speeds (Zender et al., 2003; Mahowald et al., 2006; Kok et al., 2021)
V_SETTLE_DUST_FINE: float = 1.4e-3   # Fine mode (0.1-2.5 um): ~5.5 d global / ~8-9 d desert CBL residence [m s^-1]
V_DEP_DUST_FINE: float = 3.5e-3      # Fine mode surface dry deposition velocity [m s^-1]
ALPHA_WET_SCAV_FINE: float = 0.40    # Fine mode precipitation washout [m^2 kg^-1]
V_SETTLE_DUST_COARSE: float = 8.0e-3 # Coarse mode (2.5-10 um): rapid near-source settling [m s^-1]
V_DEP_DUST_COARSE: float = 1.2e-2    # Coarse mode surface dry deposition velocity [m s^-1]
ALPHA_WET_SCAV_COARSE: float = 0.65  # Coarse mode impaction washout [m^2 kg^-1]
_DRY_THRESHOLD_COEF: float = _dry_threshold_coefficient()
_DUST_ALPHA_SALT: float = 100.0 * math.exp((13.4 * min(DUST_CLAY_FRAC, 0.20) - 6.0) * math.log(10.0))

# Broadband optical properties (Balkanski et al., 2007)
DUST_K_EXT_SW1: float = 600.0        # Bulk VIS mass extinction efficiency [m^2 kg^-1]
DUST_K_EXT_SW1_FINE: float = 1100.0  # Fine-mode (0.1-2.5 um) VIS mass extinction efficiency [m^2 kg^-1]
DUST_K_EXT_SW1_COARSE: float = 450.0 # Coarse-mode (2.5-10 um) VIS mass extinction efficiency [m^2 kg^-1]
DUST_SSA_SW1: float = 0.92           # VIS single-scattering albedo [-]
DUST_ASYM_SW1: float = 0.70          # VIS asymmetry factor [-]
DUST_K_EXT_SW2: float = 400.0        # NIR mass extinction efficiency [m^2 kg^-1]
DUST_SSA_SW2: float = 0.95           # NIR single-scattering albedo [-]
DUST_ASYM_SW2: float = 0.65          # NIR asymmetry factor [-]
DUST_K_ABS_LW1: float = 100.0        # LW1 mass absorption efficiency [m^2 kg^-1]
DUST_K_ABS_LW2: float = 150.0        # LW2 window mass absorption efficiency [m^2 kg^-1]


def _compute_dust_emission_sub_core(
    surf_type: torch.Tensor,
    lai: torch.Tensor,
    f_snow: torch.Tensor,
    w_liq_soil_top: torch.Tensor,
    w_ice_soil_top: torch.Tensor,
    u_star: torch.Tensor,
    rho_atm: torch.Tensor,
    z0m: torch.Tensor,
    d_disp: torch.Tensor | None,
    dust_emis_factor: float,
    f_water_sub: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
    buoy_flux_sub: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype = u_star.dtype
    is_land = (surf_type == _sfc.SURF_LAND).to(dtype)

    # Mobilizable bare fraction f_m = (1 - f_sno)(1 - f_v)(1 - f_water) * liquid fraction (Eqs. 31.2-31.3)
    # Include standing dead stem & litter cover VAI = LAI + 0.35*(1 - exp(-LAI/0.35)) so emerging Sahel vegetation stabilizes soil
    lai_pos = torch.clamp(lai, min=0.0)
    vai = lai_pos + 0.35 * (-torch.expm1(-lai_pos / 0.35))
    f_v = torch.clamp(vai / DUST_VAI_MBL_THR, 0.0, 1.0)
    f_w_mask = (1.0 - torch.clamp(f_water_sub, 0.0, 1.0)) if f_water_sub is not None else 1.0
    w_liq = torch.clamp(w_liq_soil_top, min=0.0)
    w_ice = torch.clamp(w_ice_soil_top, min=0.0)
    liq_frac = torch.where(w_liq + w_ice > 1.0e-6, w_liq / torch.clamp(w_liq + w_ice, min=1.0e-6), torch.ones_like(w_liq))
    f_m = is_land * torch.clamp(1.0 - f_snow, 0.0, 1.0) * (1.0 - f_v) * f_w_mask * liq_frac

    # Moisture- and texture-dependent threshold friction speed (Fecan et al., 1999; Kok et al., 2014).
    f_u_tex: float | torch.Tensor = 1.0
    if soil_sand_top is not None and soil_clay_top is not None:
        from aoba.soil_texture import pedotransfer_mineral_properties

        por_top, _, _, _, _, _ = pedotransfer_mineral_properties(soil_sand_top, soil_clay_top)
        sand_f = torch.clamp(soil_sand_top, 0.02, 0.98)
        clay_f = torch.clamp(soil_clay_top, 0.01, 0.97)
        rho_bulk = (1.0 - por_top) * DUST_RHO_SOIL_SOLID
        w_thr = 0.17 * clay_f + 0.14 * clay_f * clay_f
        f_u_tex = (1.0 - 0.06 * torch.clamp((sand_f - 0.45) / 0.35, 0.0, 1.0)) * (
            1.0 + 0.75 * torch.clamp(clay_f - 0.20, min=0.0)
        )
        clay_eff = torch.clamp(clay_f, 0.03, 0.20)
        alpha_salt: float | torch.Tensor = (
            _DUST_ALPHA_SALT
            * (0.06 + 0.95 * torch.pow((clay_eff - 0.03) / 0.17, 1.30))
            * torch.exp(-3.5 * torch.clamp(clay_f - 0.22, min=0.0))
        )
    else:
        rho_bulk = (1.0 - _sfc.SOIL_POROSITY) * DUST_RHO_SOIL_SOLID
        w_thr = 0.17 * DUST_CLAY_FRAC + 0.14 * DUST_CLAY_FRAC * DUST_CLAY_FRAC
        alpha_salt = _DUST_ALPHA_SALT
    w_grav = (w_liq + 0.917 * w_ice) * 1000.0 / rho_bulk
    f_w = torch.where(
        w_grav > w_thr,
        torch.sqrt(1.0 + 1.21 * torch.pow(torch.clamp(100.0 * (w_grav - w_thr), min=0.0), 0.68)),
        torch.ones_like(w_grav),
    )
    rho = torch.clamp(rho_atm, min=0.1)
    u_thr = (_dry_threshold_coefficient() / torch.sqrt(rho)) * f_w * f_u_tex

    # Dry-CBL convective gustiness (Deardorff w*) + Owen (1964) saltation friction speed
    if buoy_flux_sub is not None:
        w_star_cbl = torch.pow(1200.0 * torch.clamp(buoy_flux_sub, min=0.0), 1.0 / 3.0)
        u_st = torch.sqrt(torch.clamp(u_star, min=1.0e-3) ** 2 + (0.14 * w_star_cbl) ** 2)
    else:
        u_st = torch.clamp(u_star, min=1.0e-3)
    z0 = torch.clamp(z0m, min=1.0e-5)
    d0 = torch.zeros_like(z0) if d_disp is None else torch.clamp(d_disp, min=0.0)
    z_eff = torch.clamp(10.0 - d0, min=1.5) / z0
    u10 = (u_st / C.VON_KARMAN) * torch.log(torch.clamp(z_eff, min=1.01))
    u10_thr = u_thr * u10 / u_st
    u_salt = torch.where(u10 >= u10_thr, u_st + DUST_OWEN_COEF * (u10 - u10_thr) ** 2, u_st)

    # White (1979) total horizontal saltation mass flux Q_s [kg m^-1 s^-1] (Eq. 31.5)
    ratio = u_thr / torch.clamp(u_salt, min=1.0e-3)
    q_salt = torch.where(
        ratio < 1.0,
        DUST_SALT_CONST * rho * u_salt ** 3 / C.GRAVITY * (1.0 - ratio) * (1.0 + ratio) ** 2,
        torch.zeros_like(u_salt),
    )

    return float(dust_emis_factor) * f_m * alpha_salt * q_salt * DUST_TRANSPORTED_FRAC


def compute_dust_emission_sub(
    surf_type: torch.Tensor,
    lai: torch.Tensor,
    f_snow: torch.Tensor,
    w_liq_soil_top: torch.Tensor,
    w_ice_soil_top: torch.Tensor,
    u_star: torch.Tensor,
    rho_atm: torch.Tensor,
    z0m: torch.Tensor,
    d_disp: torch.Tensor | None = None,
    dust_emis_factor: float = 2.5e-6,
    f_water_sub: torch.Tensor | None = None,
    soil_sand_top: torch.Tensor | None = None,
    soil_clay_top: torch.Tensor | None = None,
    buoy_flux_sub: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute subcolumn mineral dust vertical emission flux `[kg m^-2 s^-1]` (CLM5 Eq. 31.1)."""
    fn = maybe_cuda_compile(_compute_dust_emission_sub_core, device=u_star.device)
    return fn(
        surf_type, lai, f_snow, w_liq_soil_top, w_ice_soil_top,
        u_star, rho_atm, z0m, d_disp, float(dust_emis_factor), f_water_sub,
        soil_sand_top, soil_clay_top, buoy_flux_sub,
    )


def mix_column_implicit_(q: torch.Tensor, m_k: torch.Tensor, exch: list[torch.Tensor]) -> None:
    """Mix `q` `[Nz, N_cells]` in place by one backward-Euler diffusion step (tridiagonal solve; Eq. 10.3b).

    `exch[k] = dt rho K_z / dz` [kg m^-2] is the exchange between layers `k` and `k + 1`; `m_k` is the layer mass
    [kg m^-2]. The step conserves column mass, keeps `q >= 0`, and does not under-mix thin layers as pairwise sweeps do.
    """
    n = len(exch)
    if n == 0:
        return
    c_p: list[torch.Tensor] = []
    ex_r = torch.zeros_like(q[0])
    ex_d = torch.zeros_like(q[0])
    for k in range(n + 1):
        ex = exch[k] if k < n else torch.zeros_like(q[0])
        s_k = m_k[k] + ex_r
        den = s_k + ex
        q[k] = (m_k[k] * q[k] + ex_d) / den
        c_p.append(ex / den)
        ex_r = ex * s_k / den
        ex_d = ex * q[k]
    for k in range(n - 1, -1, -1):
        q[k] = q[k] + c_p[k] * q[k + 1]


def step_dust_column(
    q_dust: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    z_c: torch.Tensor,
    f_dust_emit: torch.Tensor,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    dt: float,
    *,
    v_settle: float = V_SETTLE_DUST,
    v_dep: float = V_DEP_DUST,
    alpha_scav: float = ALPHA_WET_SCAV,
) -> torch.Tensor:
    """Advance one 3D mineral dust mode `[Nz, N_cells]` via emission, PBL mixing, settling & washout."""
    if can_use_crm_metal(q_dust) and q_dust.ndim == 2:
        return dispatch_dust_column_metal(
            q_dust=q_dust,
            rho_d=rho_d,
            dz_c=dz_c,
            z_c=z_c,
            f_dust_emit=f_dust_emit,
            precip_rate=precip_rate,
            u_star_cell=u_star_cell,
            dt=dt,
            v_dep=v_dep,
            v_settle=v_settle,
            alpha_scav=alpha_scav,
        )
    nz = q_dust.shape[0]
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-3)
    q_cur = torch.clamp(q_dust, min=0.0).clone()

    # 1. Surface emission injection into lowest layer
    q_cur[0] = q_cur[0] + dt * torch.clamp(f_dust_emit, min=0.0) / m_k[0]

    # 2. Convective-gusty dry-PBL dust turbulent mixing across 1.2-2.4 km
    z_rel = torch.clamp(z_c - z_c[0:1] + 0.5 * dz_c[0:1], min=10.0)
    u_star_pos = torch.clamp(u_star_cell, min=0.05)
    dry_gust = torch.clamp((u_star_pos - 0.20) / 0.35, 0.0, 1.0) * (1.0 - torch.clamp(precip_rate * 1.0e5, 0.0, 1.0))
    h_pbl = 1200.0 + 1200.0 * dry_gust
    turb_enh = 1.0 + 1.5 * dry_gust
    exch: list[torch.Tensor] = []
    for k in range(nz - 1):  # depth set by h_pbl, not by a layer count
        z_int = 0.5 * (z_rel[k] + z_rel[k + 1])
        if z_int.device.type == "cpu" and bool((z_int >= h_pbl).all()):
            break
        k_z = 0.4 * u_star_pos * z_int * torch.clamp(1.0 - z_int / h_pbl, min=0.0) ** 2 * turb_enh
        rho_int = 0.5 * (rho_d[k] + rho_d[k + 1])
        exch.append((dt * rho_int * k_z) / torch.clamp(z_c[k + 1] - z_c[k], min=10.0))
    mix_column_implicit_(q_cur, m_k, exch)

    # 3. Unconditionally stable top-down implicit gravitational settling + surface dry deposition
    z_rel_col = torch.clamp(z_c - z_c[0:1] + 0.5 * dz_c[0:1], min=10.0)
    is_trop = z_rel_col < 14000.0
    q_out = torch.empty_like(q_cur)
    flux_above = torch.zeros_like(q_cur[0])
    for k in range(nz - 1, -1, -1):
        v_fall = (v_settle + v_dep) if k == 0 else v_settle
        sink = dt * rho_d[k] * v_fall
        q_k = (m_k[k] * q_cur[k] + dt * flux_above) / (m_k[k] + sink)
        q_out[k] = q_k
        flux_above = rho_d[k] * v_fall * q_k

    # 4. Precipitation wet scavenging restricted to tropospheric column (< 14 km)
    wash = torch.exp(-alpha_scav * torch.clamp(precip_rate, min=0.0) * dt).unsqueeze(0)
    q_out = torch.where(is_trop, q_out * wash, q_out)
    return torch.clamp(q_out, min=0.0, max=1.0e-3)


# AOBA Formulation Eq. (10.3a)
def step_dust_two_mode_column(
    q_dust_fine: torch.Tensor,
    q_dust_coarse: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    z_c: torch.Tensor,
    f_dust_emit: torch.Tensor,
    precip_rate: torch.Tensor,
    u_star_cell: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance fine (`0.1-2.5 um`) and coarse (`2.5-10 um`) mineral dust modes and return `(q_fine, q_coarse, q_tot)`."""
    q_fine_new = step_dust_column(
        q_dust=q_dust_fine,
        rho_d=rho_d,
        dz_c=dz_c,
        z_c=z_c,
        f_dust_emit=f_dust_emit * DUST_FINE_EMIS_FRAC,
        precip_rate=precip_rate,
        u_star_cell=u_star_cell,
        dt=dt,
        v_settle=V_SETTLE_DUST_FINE,
        v_dep=V_DEP_DUST_FINE,
        alpha_scav=ALPHA_WET_SCAV_FINE,
    )
    q_coarse_new = step_dust_column(
        q_dust=q_dust_coarse,
        rho_d=rho_d,
        dz_c=dz_c,
        z_c=z_c,
        f_dust_emit=f_dust_emit * DUST_COARSE_EMIS_FRAC,
        precip_rate=precip_rate,
        u_star_cell=u_star_cell,
        dt=dt,
        v_settle=V_SETTLE_DUST_COARSE,
        v_dep=V_DEP_DUST_COARSE,
        alpha_scav=ALPHA_WET_SCAV_COARSE,
    )
    return q_fine_new, q_coarse_new, torch.clamp(q_fine_new + q_coarse_new, min=0.0, max=1.0e-3)


def dust_two_mode_budget(
    q_fine_pre: torch.Tensor,
    q_coarse_pre: torch.Tensor,
    q_fine_post: torch.Tensor,
    q_coarse_post: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    f_dust_emit: torch.Tensor,
    precip_rate: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Emission, dry and wet deposition `[3, N]` [kg m^-2 s^-1] of one `step_dust_two_mode_column` call.

    The dry flux is the implicit surface flux, from the lowest layer before its washout; wet removal is the rest of the
    column loss, summed layer by layer.
    """
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-3)
    e_pos = torch.clamp(f_dust_emit, min=0.0)
    p_pos = torch.clamp(precip_rate, min=0.0)
    dry = torch.zeros_like(e_pos)
    wet = torch.zeros_like(e_pos)
    for q0, q1, frac, v_s, v_d, alpha in (
        (q_fine_pre, q_fine_post, DUST_FINE_EMIS_FRAC, V_SETTLE_DUST_FINE, V_DEP_DUST_FINE, ALPHA_WET_SCAV_FINE),
        (q_coarse_pre, q_coarse_post, DUST_COARSE_EMIS_FRAC, V_SETTLE_DUST_COARSE, V_DEP_DUST_COARSE, ALPHA_WET_SCAV_COARSE),
    ):
        loss = ((m_k * (torch.clamp(q0, min=0.0) - q1)).sum(dim=0) + dt * frac * e_pos) / dt
        wash_0 = torch.exp(-alpha * p_pos * dt)
        d_m = rho_d[0] * (v_s + v_d) * q1[0] / torch.clamp(wash_0, min=1.0e-20)
        d_m = torch.clamp(torch.minimum(d_m, loss), min=0.0)
        dry = dry + d_m
        wet = wet + torch.clamp(loss - d_m, min=0.0)
    return torch.stack([e_pos, dry, wet], dim=0)
