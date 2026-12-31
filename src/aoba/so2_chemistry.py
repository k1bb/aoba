#!/usr/bin/env python3
"""Optional prognostic SO2 (`enable_so2_tracer`): dry deposition, gas-phase and in-cloud oxidation to sulfate.

Without it the model emits sulfate directly. With it anthropogenic and DMS sulfur enter as SO2 and become sulfate through

1. SO2 + OH + M in the gas phase (Sun et al., 2022, ACP 22, 4969), OH proportional to the cosine of the solar zenith angle
   with the global tropospheric mean of Lelieveld et al. (2016, ACP 16, 12477);
2. S(IV) + H2O2 and S(IV) + O3 in the liquid part of layer clouds (constants of Kreidenweis et al., 2003, as tabulated in
   Jaruga and Pawlowska, 2018, GMD 11, 3623, Tables C2, C3 and C5) at a fixed cloud-water pH.

H2O2 is a second tracer. It is consumed mole by mole and returns to an observed profile at its photochemical loss rate.
Dry deposition follows Zhang et al. (2003, ACP 3, 2067). Every kilogram of sulfur that leaves SO2 is deposited or becomes sulfate.
"""

from __future__ import annotations

import torch

from aoba import constants as C
from aoba.surface import SURF_LAND, SURF_OCEAN

M_AIR: float = 28.9647e-3    # [kg mol^-1]
M_SO2: float = 64.06e-3
M_SO4: float = 96.06e-3
M_H2O2: float = 34.01e-3
SO2_TO_SO4: float = M_SO4 / M_SO2
F_PRIMARY_SO4: float = 0.025     # Share of anthropogenic sulfur emitted as sulfate (Stier et al., 2005, ACP 5, 1125)

# Gas phase
OH_PER_MU0_CM3: float = 4.35e6   # [OH] = OH_PER_MU0 * mu0: mean of 11.3e5 cm^-3 over the troposphere (Lelieveld et al., 2016)
OH_P_TOP_PA: float = 2.0e4       # No tropospheric OH above this level
K_SO2_OH_0: float = 3.03e-31     # Low-pressure limit at 300 K, exponent -4.10 [cm^6 s^-1] (Sun et al., 2022)
K_SO2_OH_N: float = 4.10
K_SO2_OH_INF: float = 2.00e-12   # [cm^3 s^-1]
K_SO2_OH_FC: float = 0.58

# Aqueous phase: (value at 298 K, temperature coefficient [K]) for X(T) = X298 exp(B (1/T - 1/298))
H_SO2: tuple[float, float] = (1.23, 3150.0)       # [mol L^-1 atm^-1]
H_H2O2: tuple[float, float] = (7.45e4, 7300.0)
H_O3: tuple[float, float] = (1.13e-2, 2540.0)
K1_SO2: tuple[float, float] = (1.3e-2, 1960.0)    # [mol L^-1]
K2_SO2: tuple[float, float] = (6.6e-8, 1500.0)
KR_O3_0: tuple[float, float] = (2.4e4, 0.0)       # [L mol^-1 s^-1]
KR_O3_1: tuple[float, float] = (3.5e5, -5530.0)
KR_O3_2: tuple[float, float] = (1.5e9, -5280.0)
KR_H2O2: tuple[float, float] = (7.45e7, -4430.0)  # [L^2 mol^-2 s^-1], divided by 1 + 13 [H+] (Seinfeld and Pandis, 2016)
CLOUD_PH: float = 4.5            # Within the usual 3-5 (Ge et al., 2021, ACP 21, 16093) [-]
T_ICE_ONLY_K: float = 238.15     # No liquid water below this temperature, all liquid above 0 C (as in `aerosol_rainout`)
O3_FALLBACK_VMR: float = 4.0e-8  # Used only without prognostic ozone

# H2O2: means over the tropical Atlantic (Hamryszczak et al., 2023, ACP 23, 5929): 1.7 ppbv below 2 km, 2.44 at 2-5 km, 0.18 above 8 km
H2O2_PROFILE: tuple[tuple[float, float], ...] = ((3.3e4, 0.18e-9), (5.5e4, 2.44e-9), (8.0e4, 2.44e-9), (9.5e4, 1.7e-9))
H2O2_MU0_REF: float = 0.785      # mean(mu0^2) / mean(mu0) under an equinox sun at the equator (pi / 4)
K_H2O2_OH: tuple[float, float] = (2.9e-12, 160.0)  # 2.9e-12 exp(-160/T) [cm^3 s^-1] (Atkinson et al., 2004)
J_H2O2_OVERHEAD: float = 7.0e-6  # Approximate photolysis rate under an overhead sun [s^-1]

# Dry deposition resistances of SO2 [s m^-1] (Zhang et al., 2003, Eq. 1-10, Table 1); the model has no land-use classes
RG_WATER: float = 20.0
RG_WET: float = 50.0
RG_SOIL_VEG: float = 200.0
RG_SOIL_BARE: float = 700.0
RCUT_DRY0: float = 2000.0
RCUT_WET0: float = 50.0
RST_MIN: float = 150.0
RAC0: tuple[float, float] = (20.0, 200.0)  # Grass (LAI near 0) to dense forest (LAI of 5 and more)
D_H2O_OVER_SO2: float = 1.89     # Ratio of the diffusivities of water vapour and SO2
RB_FACTOR: float = 7.0           # Rb = 2 (Sc/Pr)^(2/3) / (0.4 u*)
WET_PRECIP_KG_M2S: float = 0.5 / 86400.0   # A surface counts as wet above 0.5 mm d^-1 (Hardacre et al., 2021, ACP 21, 18465)


def _vant_hoff(c: tuple[float, float], t: torch.Tensor) -> torch.Tensor:
    return c[0] * torch.exp(c[1] * (1.0 / t - 1.0 / 298.0))


def h2o2_background_vmr(pres: torch.Tensor) -> torch.Tensor:
    """Observed H2O2 profile [mol mol^-1], linear in pressure between the levels of `H2O2_PROFILE`."""
    p0, x0 = H2O2_PROFILE[0]
    out = torch.full_like(pres, x0)
    for p1, x1 in H2O2_PROFILE[1:]:
        out = torch.where(pres > p0, x0 + (x1 - x0) * torch.clamp((pres - p0) / (p1 - p0), 0.0, 1.0), out)
        p0, x0 = p1, x1
    return out


def init_so2_tracers(aero, pres: torch.Tensor) -> None:
    """Add a zero SO2 field and H2O2 at its observed profile [kg kg^-1]."""
    aero.q_so2 = torch.zeros_like(aero.q_so4)
    aero.q_h2o2 = (h2o2_background_vmr(pres) * (M_H2O2 / M_AIR)).to(aero.q_so4.dtype)


def so2_oh_rate(temp: torch.Tensor, n_air_cm3: torch.Tensor) -> torch.Tensor:
    """Second-order rate of SO2 + OH + M [cm^3 s^-1]."""
    x = K_SO2_OH_0 * 1.0e30 * (temp / 300.0) ** (-K_SO2_OH_N) * (n_air_cm3 * 1.0e-18) * (1.0e-12 / K_SO2_OH_INF)
    log_fc = float(torch.log10(torch.tensor(K_SO2_OH_FC, dtype=torch.float64)))
    width = 0.75 - 1.27 * log_fc
    f = 10.0 ** (log_fc / (1.0 + (torch.log10(torch.clamp(x, min=1.0e-12)) / width) ** 2))
    return K_SO2_OH_INF * x / (1.0 + x) * f


def aqueous_so2_rates(
    temp: torch.Tensor, pres: torch.Tensor, liq_kg_m3: torch.Tensor, o3_vmr: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-cloud rates: S(IV) + O3 [s^-1] and S(IV) + H2O2 [s^-1 per mol mol^-1], both per unit of total SO2 (gas + dissolved).

    `liq_kg_m3` is the liquid water inside the cloud, numerically litres of water per m^3 of air.
    """
    hp = 10.0 ** (-CLOUD_PH)
    rt = 0.082057 * temp                          # [L atm mol^-1]
    w = liq_kg_m3 * 1.0e-3                        # Volume of water per volume of air [-]
    k1, k2 = _vant_hoff(K1_SO2, temp), _vant_hoff(K2_SO2, temp)
    h_s, h_h, h_o = _vant_hoff(H_SO2, temp), _vant_hoff(H_H2O2, temp), _vant_hoff(H_O3, temp)
    f1, f2 = k1 / hp, (k1 / hp) * (k2 / hp)       # HSO3- and SO3(2-) relative to dissolved SO2
    gas_s = 1.0 / (1.0 + h_s * (1.0 + f1 + f2) * rt * w)
    gas_h = 1.0 / (1.0 + h_h * rt * w)
    p_atm = pres / 101325.0
    # mol L_water^-1 s^-1 into mol mol_air^-1 s^-1: litres of water per mole of air
    lw_per_mol = liq_kg_m3 * float(8.314462618) * temp / pres
    so2_aq = h_s * p_atm * gas_s                  # [mol L^-1 per mol mol^-1]
    k_o3 = (_vant_hoff(KR_O3_0, temp) + _vant_hoff(KR_O3_1, temp) * f1 + _vant_hoff(KR_O3_2, temp) * f2) * so2_aq * h_o * p_atm * o3_vmr
    k_h2o2 = _vant_hoff(KR_H2O2, temp) / (1.0 + 13.0 * hp) * k1 * so2_aq * h_h * p_atm * gas_h
    return k_o3 * lw_per_mol, k_h2o2 * lw_per_mol


def so2_dissolved_share(temp: float = 283.0, liq_kg_m3: float = 1.0e-3) -> float:
    """Share of SO2 dissolved in cloud water: the scavenged share of the plume and of the rainout."""
    t = torch.tensor(temp, dtype=torch.float64)
    hp = 10.0 ** (-CLOUD_PH)
    k1, k2 = _vant_hoff(K1_SO2, t) / hp, _vant_hoff(K2_SO2, t) / hp
    x = float(_vant_hoff(H_SO2, t) * (1.0 + k1 + k1 * k2) * 0.082057 * t * liq_kg_m3 * 1.0e-3)
    return x / (1.0 + x)


def so2_dry_deposition_velocity(
    surf_type: torch.Tensor, f_seaice: torch.Tensor, f_snow: torch.Tensor, lai: torch.Tensor, t_air: torch.Tensor,
    rh_sfc: torch.Tensor, mu0: torch.Tensor, precip_rate: torch.Tensor, u10: torch.Tensor, u_star: torch.Tensor, z_ref: torch.Tensor,
) -> torch.Tensor:
    """SO2 deposition velocity from the middle of the lowest layer [m s^-1]."""
    ust = torch.clamp(u_star, min=0.05)
    ra = torch.clamp(u10, min=0.1) / (ust * ust) + torch.log(torch.clamp(z_ref, min=10.0) / 10.0) / (0.4 * ust)
    rab = ra + RB_FACTOR / ust
    t_c = t_air - C.T_FREEZE
    r_snow = torch.clamp(70.0 * (2.0 - t_c), 100.0, 500.0)
    vd_water, vd_ice = 1.0 / (rab + RG_WATER), 1.0 / (rab + r_snow)
    # Land: stomata in parallel with cuticles and with the ground below the canopy
    lai_p = torch.clamp(lai, min=0.0)
    wet = precip_rate > WET_PRECIP_KG_M2S
    cold = torch.clamp(torch.exp(0.2 * (-1.0 - t_c)), 1.0, 2.0)
    lai_c = torch.clamp(lai_p, min=0.05)
    r_cut_dry = torch.clamp(RCUT_DRY0 / (torch.exp(3.0 * torch.clamp(rh_sfc, 0.0, 1.0)) * lai_c**0.25 * ust), min=100.0) * cold
    r_cut_wet = torch.clamp(RCUT_WET0 / (torch.sqrt(lai_c) * ust), min=20.0)
    g_cut = torch.where(wet & (t_c > -1.0), 1.0 / r_cut_wet, 1.0 / r_cut_dry)
    f_veg = 1.0 - torch.exp(-0.5 * lai_p)
    r_soil = torch.where(wet & (t_c > -1.0), torch.full_like(ust, RG_WET), (RG_SOIL_BARE + (RG_SOIL_VEG - RG_SOIL_BARE) * f_veg) * cold)
    fs = torch.clamp(f_snow, 0.0, 1.0)
    g_gnd = (1.0 - fs) / r_soil + fs / r_snow
    r_ac = (RAC0[0] + (RAC0[1] - RAC0[0]) * torch.clamp(lai_p / 5.0, max=1.0)) * lai_p**0.25 / (ust * ust)
    g_st = lai_p * torch.clamp(mu0, 0.0, 1.0) * (t_c > 0.0).to(ust.dtype) / (RST_MIN * D_H2O_OVER_SO2)
    g_c = g_st + f_veg * ((1.0 - fs) * g_cut + fs / r_snow) + 1.0 / (r_ac + 1.0 / g_gnd)
    vd_land = 1.0 / (rab + 1.0 / g_c)
    fi = torch.clamp(f_seaice, 0.0, 1.0)
    vd_ocean = (1.0 - fi) * vd_water + fi * vd_ice
    return torch.where(surf_type == SURF_LAND, vd_land, torch.where(surf_type == SURF_OCEAN, vd_ocean, vd_ice))


def step_so2_column(
    aero, rho_d: torch.Tensor, dz_c: torch.Tensor, temp: torch.Tensor, pres: torch.Tensor, emis_so2: torch.Tensor,
    surf_type: torch.Tensor, f_seaice: torch.Tensor, f_snow: torch.Tensor, lai: torch.Tensor, rh_sfc: torch.Tensor,
    mu0: torch.Tensor, precip_rate: torch.Tensor, u10: torch.Tensor, u_star: torch.Tensor, dt: float,
    o3_vmr: torch.Tensor | None = None, water_flux: torch.Tensor | None = None, rainout_flux: torch.Tensor | None = None,
) -> torch.Tensor:
    """Advance SO2 and H2O2 one step and add the new sulfate to `q_so4`.

    Returns `[5, N]` [kg SO2 m^-2 s^-1]: emission, dry deposition, wet deposition, oxidation by OH, oxidation in cloud.
    """
    from aoba.aerosols import _aerosol_pbl_exchange, _settle_dry_column, aerosol_plume_transport, aerosol_rainout
    from aoba.dust import mix_column_implicit_

    dt = float(dt)
    m_k = torch.clamp(rho_d * dz_c, min=1.0e-5)
    emis = torch.clamp(emis_so2, min=0.0)
    mu = torch.clamp(mu0, 0.0, 1.0)
    exch = _aerosol_pbl_exchange(rho_d, dz_c, u_star, dt)

    # 1. Emission, boundary-layer mixing, dry deposition
    q_s = torch.clamp(aero.q_so2, min=0.0).clone()
    q_h = torch.clamp(aero.q_h2o2, min=0.0).clone()
    q_s[0] = q_s[0] + dt * emis / m_k[0]
    mix_column_implicit_(q_s, m_k, exch)
    mix_column_implicit_(q_h, m_k, exch)
    v_dep = so2_dry_deposition_velocity(
        surf_type, f_seaice, f_snow, lai, temp[0], rh_sfc, mu, precip_rate, u10, u_star, 0.5 * dz_c[0])
    q_s, dry = _settle_dry_column(q_s, m_k, rho_d, 0.0, v_dep, dt)

    # 2. OH: oxidation of SO2, and H2O2 back to its observed profile
    n_air = pres / (1.380649e-23 * temp) * 1.0e-6
    oh = OH_PER_MU0_CM3 * mu * (pres > OH_P_TOP_PA).to(rho_d.dtype)
    lost_gas = q_s * (-torch.expm1(-so2_oh_rate(temp, n_air) * oh * dt))
    q_s = q_s - lost_gas
    l_h = K_H2O2_OH[0] * torch.exp(-K_H2O2_OH[1] / temp) * oh + J_H2O2_OVERHEAD * mu
    h_eq = h2o2_background_vmr(pres) * (M_H2O2 / M_AIR) * (mu / H2O2_MU0_REF)
    q_h = q_h + (h_eq - q_h) * (-torch.expm1(-l_h * dt))

    # 3. Convective transport; the updraft rains out the dissolved share
    r_dis = so2_dissolved_share()
    wet = torch.zeros_like(emis)
    if water_flux is not None:
        r_pl = torch.stack([torch.full_like(emis, r_dis), torch.zeros_like(emis)], dim=0)
        q2, wet2 = aerosol_plume_transport(torch.stack([q_s, q_h], dim=0), rho_d, dz_c, water_flux, r_pl)
        q_s, q_h = q2[0], q2[1]
        wet = wet + wet2[0] / dt

    # 4. Liquid layer clouds: the cloudy share of the layer reacts, H2O2 is used up mole by mole; then rainout
    lost_aq = torch.zeros_like(q_s)
    if rainout_flux is not None:
        q_cond, t_cond, f_cld = rainout_flux[6], rainout_flux[10], torch.clamp(rainout_flux[11], 0.0, 1.0)
        t_cl = torch.where(t_cond > 100.0, t_cond, temp)
        f_liq = torch.clamp((t_cl - T_ICE_ONLY_K) / (C.T_FREEZE - T_ICE_ONLY_K), 0.0, 1.0)
        liq = torch.clamp(rho_d * q_cond / torch.clamp(f_cld, min=0.05), 0.0, 3.0e-3) * f_liq
        o3 = o3_vmr if o3_vmr is not None else torch.full_like(q_s, O3_FALLBACK_VMR)
        k_o3, k_h = aqueous_so2_rates(torch.clamp(t_cl, min=230.0), pres, liq, torch.clamp(o3, min=0.0))
        x_s, x_h = q_s * (M_AIR / M_SO2), q_h * (M_AIR / M_H2O2)
        # Never more than the scarcer reactant, and k x_s x_h dt for slow reactions
        r_h = k_h * dt * x_s * x_h / (1.0 + k_h * dt * torch.maximum(x_s, x_h))
        r_o = (x_s - r_h) * (-torch.expm1(-k_o3 * dt))
        on = f_cld * ((liq > 0.0) & (pres > OH_P_TOP_PA)).to(q_s.dtype)
        lost_aq = torch.minimum(on * (r_h + r_o) * (M_SO2 / M_AIR), q_s)
        q_s = q_s - lost_aq
        q_h = torch.clamp(q_h - on * r_h * (M_H2O2 / M_AIR), min=0.0)
        r_ph = torch.zeros((3, 1, int(emis.shape[0])), device=emis.device, dtype=q_s.dtype)
        r_ph[0] = r_dis
        q1, wet1 = aerosol_rainout(q_s.unsqueeze(0), rho_d, dz_c, rainout_flux, r_ph, torch.zeros_like(r_ph[:2, :, 0]), dt)
        q_s = q1[0]
        wet = wet + wet1[0] / dt
    aero.q_so2, aero.q_h2o2 = q_s, q_h
    aero.q_so4 = torch.clamp(aero.q_so4, min=0.0) + (lost_gas + lost_aq) * SO2_TO_SO4
    return torch.stack([emis, dry, wet, (m_k * lost_gas).sum(dim=0) / dt, (m_k * lost_aq).sum(dim=0) / dt], dim=0)
