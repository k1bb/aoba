"""Theme H MAML Urban Canopy Physics: WUDAPT LCZ, Two-Tier Canyon/SLUCM-BEM, Roughness & Puddle Hydrology.

Vectorized, float32-safe, zero-Python-loop urban land-surface physics coupling to AOBA's
5-component MAML land simplex (`f_urban + f_crop + f_pasture + f_nat + f_lake == 1`).

Components:
1. **WUDAPT LCZ 1–10 Morphology Table** (`Stewart & Oke, 2012`; `Demuzere et al., 2022`):
   Maps integer Local Climate Zone classes `1..10` to building height `H_bld`, canyon aspect
   ratio `H/W`, plan-area index `lambda_p`, frontal-area index `lambda_f`, impervious built
   fraction `gamma_imp`, facet albedos `(roof, wall, road)`, and concrete/asphalt thermal
   properties `(kappa_urb, C_urb)`.
2. **Tier 1 (`"canyon_blend"`; `Masson, 2000`; `Kusaka et al., 2001`)**:
   Partitions each urban sub-tile into built impervious fraction `f_built = gamma_imp * f_urb`
   and urban green space `(1 - gamma_imp) * f_urb` (hosting native EEO park/street-tree
   transpiration). Computes sky-view factor `psi_sky = sqrt(1 + (H/W)^2) - H/W`, analytical
   infinite-reflection street-canyon SW albedo and effective LW emissivity (including cool-roof
   and rooftop PV albedo shifts), and concrete/asphalt thermal blending for the 5-layer Thomas
   soil heat solver.
3. **Tier 2 (`"slucm_bem"`; `Kusaka et al., 2001`; `Oleson & Feddema, 2020`; `Salamanca et al., 2010`)**:
   Sparse active-tile (`torch.index_select` outside CUDA Graph capture; masked vectorized ops
   inside CUDA Graph capture) implicit increment 3-facet (`roof`, `wall`, `road`) energy balance
   coupled to an indoor Building Energy Model (`BEM`) with temperature-degraded `COP(T_can)`
   First-Law condenser heat rejection `Q_{F,HVAC} = Q_cool * (1 + 1/COP)`.
4. **Morphometric & Bluff-Body Thermal Roughness** (`Macdonald et al., 1998`; `Kanda et al., 2007`):
   Computes zero-plane displacement `d`, momentum roughness `z_0m`, and Reynolds-dependent
   thermal roughness ratio `ln(z_0m / z_0h) = clamp(1.29 * Re_*^0.25 - 2.0, -2.0, 12.0)`.
5. **Impervious Runoff & Pavement Puddle Hydrology** (`Kusaka et al., 2001`):
   Diverts rainfall/snowmelt on `f_imp` away from soil infiltration into a thin evaporating
   pavement puddle reservoir (`w_urb_puddle <= w_max_mm`) with exact Kahan mass conservation
   and overflow routed directly to `q_overland`.

AOBA Formulation Reference: Sec. 7.8, Eqs. (7.41)–(7.49) (MAML Urban Canopy & SLUCM-BEM).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.runtime import can_use_cuda_graph
from aoba.surface import _kahan_add

SIGMA_SB: float = 5.670374419e-8
RHO_WATER: float = 1000.0
ALPHA_BLD_DEFAULT: float = 0.42
KAPPA_URB_DEFAULT: float = 1.65      # Concrete/asphalt bulk conductivity [W m^-1 K^-1]
CS_URB_DEFAULT: float = 2.10e6         # Concrete/asphalt volumetric heat capacity [J m^-3 K^-1]
C_FACET_ROOF: float = 4.5e5            # Effective thermal mass of roof slab [J m^-2 K^-1]
C_FACET_WALL: float = 5.5e5            # Effective thermal mass of building wall [J m^-2 K^-1]
C_FACET_ROAD: float = 7.0e5            # Effective thermal mass of asphalt road [J m^-2 K^-1]
C_INDOOR_BLD: float = 3.2e5            # Effective indoor air + furnishings thermal mass [J m^-2 K^-1]
T_SET_COOL_K: float = 297.15           # 24 deg C cooling setpoint [K]
T_SET_HEAT_K: float = 291.15           # 18 deg C heating setpoint [K]
NU_AIR_M2S: float = 1.5e-5             # Kinematic viscosity of air [m^2 s^-1]
EMIS_ROOF: float = 0.90
EMIS_WALL: float = 0.90
EMIS_ROAD: float = 0.94

# WUDAPT LCZ 1..10 table: (h_bld_m, h_over_w, lambda_p, lambda_f, gamma_imp, a_roof, a_wall, a_road, kappa_urb, cs_urb)
# Stewart & Oke (2012, BAMS, Table 3); Demuzere et al. (2022, ESSD).
_LCZ_TABLE: tuple[tuple[float, ...], ...] = (
    # idx 0 dummy (repeat LCZ 5 midrise default)
    (14.0, 1.10, 0.42, 0.36, 0.72, 0.16, 0.25, 0.11, 1.65, 2.10e6),
    # LCZ 1: Compact high-rise
    (36.0, 2.40, 0.55, 0.75, 0.92, 0.13, 0.20, 0.08, 1.85, 2.25e6),
    # LCZ 2: Compact midrise
    (18.0, 1.50, 0.55, 0.52, 0.88, 0.15, 0.24, 0.10, 1.75, 2.15e6),
    # LCZ 3: Compact low-rise
    (7.5,  1.25, 0.55, 0.42, 0.85, 0.16, 0.25, 0.11, 1.65, 2.05e6),
    # LCZ 4: Open high-rise
    (32.0, 1.15, 0.30, 0.48, 0.65, 0.14, 0.22, 0.10, 1.70, 2.10e6),
    # LCZ 5: Open midrise
    (14.0, 0.65, 0.30, 0.26, 0.60, 0.16, 0.25, 0.12, 1.60, 2.05e6),
    # LCZ 6: Open low-rise (suburban)
    (6.5,  0.40, 0.30, 0.16, 0.50, 0.18, 0.26, 0.14, 1.45, 1.95e6),
    # LCZ 7: Lightweight low-rise
    (3.5,  1.00, 0.65, 0.38, 0.80, 0.22, 0.22, 0.12, 1.25, 1.75e6),
    # LCZ 8: Large low-rise (warehouse/mall)
    (7.0,  0.25, 0.40, 0.14, 0.82, 0.20, 0.24, 0.11, 1.65, 2.10e6),
    # LCZ 9: Sparsely built
    (6.0,  0.18, 0.15, 0.08, 0.25, 0.19, 0.26, 0.14, 1.35, 1.85e6),
    # LCZ 10: Heavy industry
    (12.0, 0.45, 0.30, 0.22, 0.78, 0.14, 0.20, 0.09, 1.90, 2.30e6),
)

_LCZ_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def get_lcz_table_tensor(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return device-cached `[11, 10]` WUDAPT LCZ 1–10 morphology tensor."""
    key = (device, dtype)
    if key not in _LCZ_CACHE:
        _LCZ_CACHE[key] = torch.tensor(_LCZ_TABLE, device=device, dtype=dtype)
    return _LCZ_CACHE[key]


def resolve_urban_morphology(
    n_tiles: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    lcz_class: torch.Tensor | None = None,
    h_bld_m: float | torch.Tensor = 14.0,
    h_over_w: float | torch.Tensor = 1.1,
    lambda_p: float | torch.Tensor = 0.42,
    gamma_imp: float | torch.Tensor = 0.72,
) -> dict[str, torch.Tensor]:
    """Resolve per-tile urban morphology dict from LCZ classes or explicit/scalar defaults."""
    def _to_t(v: float | torch.Tensor) -> torch.Tensor:
        if isinstance(v, torch.Tensor):
            return v.to(device=device, dtype=dtype)
        return torch.full((n_tiles,), float(v), device=device, dtype=dtype)

    if lcz_class is not None:
        tab = get_lcz_table_tensor(device, dtype)
        idx = torch.clamp(lcz_class.to(device=device, dtype=torch.int64), 0, 10)
        rows = tab.index_select(0, idx)
        return {
            "h_bld_m": rows[:, 0],
            "h_over_w": rows[:, 1],
            "lambda_p": rows[:, 2],
            "lambda_f": rows[:, 3],
            "gamma_imp": rows[:, 4],
            "alpha_roof": rows[:, 5],
            "alpha_wall": rows[:, 6],
            "alpha_road": rows[:, 7],
            "kappa_urb": rows[:, 8],
            "cs_urb": rows[:, 9],
        }

    lp = torch.clamp(_to_t(lambda_p), 0.05, 0.85)
    hw = torch.clamp(_to_t(h_over_w), 0.05, 4.0)
    return {
        "h_bld_m": torch.clamp(_to_t(h_bld_m), 2.0, 120.0),
        "h_over_w": hw,
        "lambda_p": lp,
        "lambda_f": torch.clamp(0.55 * hw * (1.0 - lp), 0.05, 1.5),
        "gamma_imp": torch.clamp(_to_t(gamma_imp), 0.0, 1.0),
        "alpha_roof": torch.full((n_tiles,), 0.16, device=device, dtype=dtype),
        "alpha_wall": torch.full((n_tiles,), 0.25, device=device, dtype=dtype),
        "alpha_road": torch.full((n_tiles,), 0.11, device=device, dtype=dtype),
        "kappa_urb": torch.full((n_tiles,), KAPPA_URB_DEFAULT, device=device, dtype=dtype),
        "cs_urb": torch.full((n_tiles,), CS_URB_DEFAULT, device=device, dtype=dtype),
    }


def compute_sky_view_factor(h_over_w: torch.Tensor) -> torch.Tensor:
    """Street-canyon sky-view factor `psi_sky = sqrt(1 + (H/W)^2) - H/W` (Masson, 2000; Eq. 7.41)."""
    hw = torch.clamp(h_over_w, min=0.0, max=6.0)
    return torch.clamp(torch.sqrt(1.0 + hw * hw) - hw, min=0.05, max=1.0)


def compute_canyon_effective_radiative(
    h_over_w: torch.Tensor,
    lambda_p: torch.Tensor,
    alpha_roof: torch.Tensor,
    alpha_wall: torch.Tensor,
    alpha_road: torch.Tensor,
    *,
    cool_roof_frac: torch.Tensor | float = 0.0,
    rooftop_pv_frac: torch.Tensor | float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical infinite-reflection urban canyon SW albedo, LW emissivity, and `psi_sky`.

    AOBA Formulation Eq. (7.42); Masson (2000), Sec. 2.2; Kusaka et al. (2001), Sec. 2.
    """
    psi_road = compute_sky_view_factor(h_over_w)
    hw = torch.clamp(h_over_w, min=0.05, max=6.0)
    psi_wall = torch.clamp(0.5 * (1.0 - psi_road) / hw, min=0.02, max=0.5)
    lp = torch.clamp(lambda_p, 0.05, 0.90)

    # Cool-roof albedo lift (+0.45 toward ~0.65) and rooftop solar PV effective albedo (~0.11)
    cr = torch.clamp(torch.as_tensor(cool_roof_frac, device=h_over_w.device, dtype=h_over_w.dtype), 0.0, 1.0)
    pv = torch.clamp(torch.as_tensor(rooftop_pv_frac, device=h_over_w.device, dtype=h_over_w.dtype), 0.0, 1.0)
    a_roof_eff = torch.clamp((1.0 - pv) * (alpha_roof + 0.45 * cr * (0.72 - alpha_roof)) + pv * 0.11, 0.05, 0.85)

    # Analytical multi-reflection effective canyon albedo (closed geometric series)
    f_wr = torch.clamp(1.0 - psi_road, 0.0, 0.95)
    f_ww = torch.clamp(1.0 - 2.0 * psi_wall, 0.0, 0.90)
    r_eff = torch.clamp(alpha_wall * f_ww + alpha_road * (1.0 - psi_road) * 0.5, 0.0, 0.75)
    a_canyon_raw = (
        psi_road * alpha_road
        + f_wr * alpha_wall * (1.0 - alpha_road) * psi_wall / torch.clamp(1.0 - r_eff, min=0.25)
    )
    a_canyon = torch.clamp(a_canyon_raw, 0.04, 0.65)
    alpha_urb = torch.clamp(lp * a_roof_eff + (1.0 - lp) * a_canyon, 0.04, 0.75)

    # Effective canyon LW emissivity enhanced by cavity trapping
    e_canyon = torch.clamp(1.0 - (1.0 - EMIS_ROAD) * psi_road / torch.clamp(1.0 - (1.0 - EMIS_WALL) * f_ww, min=0.5), 0.88, 0.995)
    emis_urb = torch.clamp(lp * EMIS_ROOF + (1.0 - lp) * e_canyon, 0.88, 0.995)
    return alpha_urb, emis_urb, psi_road


def blend_urban_soil_thermal_props(
    cs_dry_nat: torch.Tensor | float,
    kappa_dry_nat: torch.Tensor | float,
    f_built: torch.Tensor,
    cs_urb: torch.Tensor | float = CS_URB_DEFAULT,
    kappa_urb: torch.Tensor | float = KAPPA_URB_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend concrete/asphalt thermal properties into 5-layer Thomas ground solver.

    AOBA Formulation Eq. (7.43);Kusaka et al. (2001).
    """
    fb = torch.clamp(f_built, 0.0, 1.0)
    cs_n = cs_dry_nat if isinstance(cs_dry_nat, torch.Tensor) else torch.full_like(fb, float(cs_dry_nat))
    kp_n = kappa_dry_nat if isinstance(kappa_dry_nat, torch.Tensor) else torch.full_like(fb, float(kappa_dry_nat))
    cs_u = cs_urb if isinstance(cs_urb, torch.Tensor) else torch.full_like(fb, float(cs_urb))
    kp_u = kappa_urb if isinstance(kappa_urb, torch.Tensor) else torch.full_like(fb, float(kappa_urb))
    cs_b = (1.0 - fb) * cs_n + fb * cs_u
    kp_b = (1.0 - fb) * kp_n + fb * kp_u
    return cs_b, kp_b


def compute_macdonald_kanda_roughness(
    h_bld_m: torch.Tensor,
    lambda_p: torch.Tensor,
    lambda_f: torch.Tensor,
    u_star: torch.Tensor,
    *,
    c_d: float = 1.2,
    alpha_mac: float = 4.43,
    beta_mac: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute morphometric `(z0m, z0h, d_disp)` via Macdonald (1998) & Kanda (2007).

    - Displacement height: `d = H * (1 + alpha^(-lambda_p) * (lambda_p - 1))`
    - Momentum roughness:  `z0m = H * (1 - d/H) * exp(-(0.5 * beta * Cd / kappa^2 * (1 - d/H) * lambda_f)^(-0.5))`
    - Thermal roughness:   `ln(z0m / z0h) = clamp(1.29 * Re_*^0.25 - 2.0, -2.0, 12.0)`

    AOBA Formulation Eq. (7.44); Macdonald et al. (1998), Eqs. (23)-(26); Kanda et al. (2007), Eq. (7).
    """
    h = torch.clamp(h_bld_m, 2.0, 120.0)
    lp = torch.clamp(lambda_p, 0.05, 0.85)
    lf = torch.clamp(lambda_f, 0.02, 1.50)
    kappa_vk = 0.40

    d_ratio = torch.clamp(1.0 + torch.pow(torch.full_like(lp, alpha_mac), -lp) * (lp - 1.0), 0.0, 0.85)
    d_disp = h * d_ratio
    one_m_d = torch.clamp(1.0 - d_ratio, min=0.05)
    drag_term = (0.5 * beta_mac * c_d / (kappa_vk * kappa_vk)) * one_m_d * lf
    z0m = torch.clamp(h * one_m_d * torch.exp(-torch.rsqrt(torch.clamp(drag_term, min=1.0e-4))), min=0.05, max=12.0)

    ust = torch.clamp(u_star, min=0.02, max=5.0)
    re_star = torch.clamp(ust * z0m / NU_AIR_M2S, min=1.0, max=1.0e7)
    ln_ratio = torch.clamp(1.29 * torch.pow(re_star, 0.25) - 2.0, min=-2.0, max=12.0)
    z0h = torch.clamp(z0m * torch.exp(-ln_ratio), min=1.0e-6, max=2.0)
    return z0m, z0h, d_disp


@dataclass
class UrbanCanopyState:
    """Prognostic state for Tier-2 sparse 3-facet `SLUCM-BEM` urban canopy model."""

    t_roof: torch.Tensor            # Roof surface temperature [K] `[M_sub]`
    t_wall: torch.Tensor            # Wall surface temperature [K] `[M_sub]`
    t_road: torch.Tensor            # Road surface temperature [K] `[M_sub]`
    t_indoor: torch.Tensor          # Indoor BEM air/thermal temperature [K] `[M_sub]`
    t_roof_comp: torch.Tensor       # Kahan compensator [K]
    t_wall_comp: torch.Tensor       # Kahan compensator [K]
    t_road_comp: torch.Tensor       # Kahan compensator [K]
    t_indoor_comp: torch.Tensor     # Kahan compensator [K]
    q_hvac_waste_wm2: torch.Tensor  # First-Law condenser waste heat to canyon air [W m^-2]
    p_hvac_elec_wm2: torch.Tensor   # Electrical load of space cooling/heating [W m^-2]
    q_storage_wm2: torch.Tensor     # Instantaneous canopy + building heat storage rate [W m^-2]
    twb_canyon_c: torch.Tensor      # Urban canyon wet-bulb temperature [deg C]


def init_urban_canopy_state(
    n_tiles: int,
    t_init: float | torch.Tensor = 293.15,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> UrbanCanopyState:
    """Allocate `UrbanCanopyState` initialized uniformly to `t_init`."""
    if isinstance(t_init, torch.Tensor):
        t0 = t_init.to(device=device if device is not None else t_init.device, dtype=dtype).clone()
    else:
        dev = device if device is not None else torch.device("cpu")
        t0 = torch.full((n_tiles,), float(t_init), device=dev, dtype=dtype)
    z = torch.zeros_like(t0)
    return UrbanCanopyState(
        t_roof=t0.clone(),
        t_wall=t0.clone(),
        t_road=t0.clone(),
        t_indoor=torch.clamp(t0, min=292.15, max=298.15).clone(),
        t_roof_comp=z.clone(),
        t_wall_comp=z.clone(),
        t_road_comp=z.clone(),
        t_indoor_comp=z.clone(),
        q_hvac_waste_wm2=z.clone(),
        p_hvac_elec_wm2=z.clone(),
        q_storage_wm2=z.clone(),
        twb_canyon_c=(t0 - 273.15 - 3.0).clone(),
    )


def _slucm_bem_kernel_math(
    t_roof: torch.Tensor,
    t_wall: torch.Tensor,
    t_road: torch.Tensor,
    t_indoor: torch.Tensor,
    tr_c: torch.Tensor,
    tw_c: torch.Tensor,
    trd_c: torch.Tensor,
    ti_c: torch.Tensor,
    t_air_k: torch.Tensor,
    q_air_kgkg: torch.Tensor,
    pres_pa: torch.Tensor,
    sw_down_wm2: torch.Tensor,
    lw_down_wm2: torch.Tensor,
    wind_ms: torch.Tensor,
    q_anthro_base_wm2: torch.Tensor,
    h_over_w: torch.Tensor,
    lambda_p: torch.Tensor,
    cool_roof_frac: torch.Tensor,
    rooftop_pv_frac: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, ...]:
    """Implicit increment-form 3-facet `SLUCM` + First-Law `BEM` HVAC update (zero Forward Euler)."""
    psi_road = compute_sky_view_factor(h_over_w)
    hw = torch.clamp(h_over_w, min=0.05, max=6.0)
    lp = torch.clamp(lambda_p, 0.05, 0.90)
    cr = torch.clamp(cool_roof_frac, 0.0, 1.0)
    pv = torch.clamp(rooftop_pv_frac, 0.0, 1.0)

    a_roof = torch.clamp((1.0 - pv) * (0.16 + 0.45 * cr * 0.56) + pv * 0.11, 0.05, 0.85)
    a_wall = 0.25
    a_road = 0.11

    # Shortwave absorbed per facet (sky-view weighted canyon trapping)
    sw_r = (1.0 - a_roof) * torch.clamp(sw_down_wm2, min=0.0)
    sw_rd = (1.0 - a_road) * psi_road * torch.clamp(sw_down_wm2, min=0.0)
    sw_w = (1.0 - a_wall) * (0.5 * (1.0 - psi_road) / hw) * torch.clamp(sw_down_wm2, min=0.0)

    # Turbulent conductance [W m^-2 K^-1] (smooth floor keeps matrix diagonally dominant)
    h_conv_roof = torch.clamp(7.5 + 3.8 * wind_ms, min=6.0, max=40.0)
    h_conv_can = torch.clamp(6.0 + 2.8 * wind_ms / (1.0 + 0.35 * hw), min=5.0, max=32.0)

    # Linearized LW radiative coupling around current facet temperatures
    lw_lin_r = 4.0 * EMIS_ROOF * SIGMA_SB * torch.pow(torch.clamp(t_roof, 200.0, 380.0), 3.0)
    lw_lin_w = 4.0 * EMIS_WALL * SIGMA_SB * torch.pow(torch.clamp(t_wall, 200.0, 380.0), 3.0)
    lw_lin_rd = 4.0 * EMIS_ROAD * SIGMA_SB * torch.pow(torch.clamp(t_road, 200.0, 380.0), 3.0)

    # Envelope conduction to indoor air [W m^-2 K^-1]
    u_roof_in = 1.15
    u_wall_in = 1.45

    # Exact implicit increment dT = dt * F_net / (C + dt * G) (unconditionally stable)
    f_r0 = sw_r + EMIS_ROOF * (lw_down_wm2 - SIGMA_SB * torch.pow(torch.clamp(t_roof, 200.0, 380.0), 4.0)) \
        - h_conv_roof * (t_roof - t_air_k) - u_roof_in * (t_roof - t_indoor)
    g_r = h_conv_roof + lw_lin_r + u_roof_in
    dt_r = (dt * f_r0) / (C_FACET_ROOF + dt * g_r)

    f_w0 = sw_w + EMIS_WALL * ((0.5 * (1.0 - psi_road) / hw) * lw_down_wm2 - SIGMA_SB * torch.pow(torch.clamp(t_wall, 200.0, 380.0), 4.0)
                               + 0.45 * SIGMA_SB * torch.pow(torch.clamp(t_road, 200.0, 380.0), 4.0)) \
        - h_conv_can * (t_wall - t_air_k) - u_wall_in * (t_wall - t_indoor)
    g_w = h_conv_can + lw_lin_w + u_wall_in
    dt_w = (dt * f_w0) / (C_FACET_WALL + dt * g_w)

    f_rd0 = sw_rd + EMIS_ROAD * (psi_road * lw_down_wm2 + (1.0 - psi_road) * SIGMA_SB * torch.pow(torch.clamp(t_wall, 200.0, 380.0), 4.0)
                                 - SIGMA_SB * torch.pow(torch.clamp(t_road, 200.0, 380.0), 4.0)) \
        - h_conv_can * (t_road - t_air_k)
    g_rd = h_conv_can + lw_lin_rd
    dt_rd = (dt * f_rd0) / (C_FACET_ROAD + dt * g_rd)

    t_roof_n, tr_cn = _kahan_add(t_roof, dt_r, tr_c)
    t_wall_n, tw_cn = _kahan_add(t_wall, dt_w, tw_c)
    t_road_n, trd_cn = _kahan_add(t_road, dt_rd, trd_c)

    # Indoor Building Energy Model (BEM; Salamanca et al., 2010)
    f_in_env = u_roof_in * (t_roof_n - t_indoor) + (2.0 * hw * u_wall_in) * (t_wall_n - t_indoor)
    g_in_env = u_roof_in + 2.0 * hw * u_wall_in
    dt_in_free = (dt * f_in_env) / (C_INDOOR_BLD + dt * g_in_env)
    t_in_free = t_indoor + dt_in_free

    # Temperature-dependent Carnot-degraded cooling COP(T_can) (typical ~2.5-4.5)
    t_can_eff = 0.5 * t_air_k + 0.5 * (lp * t_roof_n + (1.0 - lp) * t_road_n)
    cop_cool = torch.clamp(4.2 - 0.08 * (t_can_eff - 298.15), min=1.8, max=5.0)
    # Implicit relaxation toward cooling/heating deadband [291.15, 297.15] K
    tau_hvac = 3600.0
    k_hvac = -math.expm1(-dt / tau_hvac)
    q_cool_load = torch.clamp(t_in_free - T_SET_COOL_K, min=0.0) * (C_INDOOR_BLD * k_hvac / dt)
    q_heat_load = torch.clamp(T_SET_HEAT_K - t_in_free, min=0.0) * (C_INDOOR_BLD * k_hvac / dt)

    p_cool_elec = q_cool_load / cop_cool
    p_heat_elec = q_heat_load / 0.92
    # Exact First-Law condenser rejection: Q_F,HVAC = Q_cool * (1 + 1/COP) + heating losses
    q_hvac_waste = q_cool_load + p_cool_elec + (p_heat_elec - q_heat_load)
    p_hvac_elec = p_cool_elec + p_heat_elec

    dt_in_hvac = (dt / C_INDOOR_BLD) * (q_heat_load - q_cool_load)
    t_indoor_n, ti_cn = _kahan_add(t_indoor, dt_in_free + dt_in_hvac, ti_c)

    # Exact storage heat flux [W m^-2] (tile-averaged) for First-Law enthalpy audit:
    # Q_storage + Q_sens_to_atm + LW_up_net == SW_abs + LW_down + Q_anthro_base + P_hvac_elec
    q_sens_atm = (
        lp * h_conv_roof * (t_roof_n - t_air_k)
        + (1.0 - lp) * h_conv_can * (t_road_n - t_air_k)
        + (1.0 - lp) * h_conv_can * (t_wall_n - t_air_k) * 0.5
        + q_hvac_waste
        + torch.clamp(q_anthro_base_wm2, min=0.0)
    )
    q_stor = (
        lp * C_FACET_ROOF * dt_r
        + (1.0 - lp) * C_FACET_ROAD * dt_rd
        + (1.0 - lp) * C_FACET_WALL * dt_w
        + lp * C_INDOOR_BLD * (dt_in_free + dt_in_hvac)
    ) / dt

    # Urban canyon Stull (2011) wet-bulb temperature [deg C] from canyon air temperature + RH
    t_c = t_can_eff - 273.15
    e_sat = 610.94 * torch.exp(17.625 * t_c / torch.clamp(t_c + 243.04, min=50.0))
    e_v = torch.clamp(q_air_kgkg, min=1.0e-6) * pres_pa / (0.622 + 0.378 * torch.clamp(q_air_kgkg, min=1.0e-6))
    rh = torch.clamp(100.0 * e_v / torch.clamp(e_sat, min=1.0), 5.0, 100.0)
    twb_c = (
        t_c * torch.atan(0.151977 * torch.sqrt(rh + 8.313659))
        + torch.atan(t_c + rh)
        - torch.atan(rh - 1.676331)
        + 0.00391838 * torch.pow(rh, 1.5) * torch.atan(0.023101 * rh)
        - 4.686035
    )

    return (
        t_roof_n, t_wall_n, t_road_n, t_indoor_n,
        tr_cn, tw_cn, trd_cn, ti_cn,
        q_hvac_waste, p_hvac_elec, q_stor, q_sens_atm, twb_c,
    )


def step_slucm_bem_sparse(
    ust: UrbanCanopyState,
    f_urb: torch.Tensor,
    t_air_k: torch.Tensor,
    q_air_kgkg: torch.Tensor,
    pres_pa: torch.Tensor,
    sw_down_wm2: torch.Tensor,
    lw_down_wm2: torch.Tensor,
    wind_ms: torch.Tensor,
    q_anthro_base_wm2: torch.Tensor,
    *,
    h_over_w: torch.Tensor,
    lambda_p: torch.Tensor,
    cool_roof_frac: torch.Tensor | float = 0.0,
    rooftop_pv_frac: torch.Tensor | float = 0.0,
    dt: float = 720.0,
) -> torch.Tensor:
    """Advance Tier-2 `SLUCM-BEM` on active urban sub-tiles (`f_urb > 1e-6`).

    Uses sparse `torch.index_select` outside CUDA Graph capture (zero cost on rural/ocean
    tiles) and branch-free masked vector ops during CUDA Graph capture (zero CPU sync).
    Returns urban-tile sensible heat flux to the atmosphere `[W m^-2]`.
    """
    dev = f_urb.device
    dtype = f_urb.dtype
    cr_t = cool_roof_frac if isinstance(cool_roof_frac, torch.Tensor) else torch.full_like(f_urb, float(cool_roof_frac))
    pv_t = rooftop_pv_frac if isinstance(rooftop_pv_frac, torch.Tensor) else torch.full_like(f_urb, float(rooftop_pv_frac))

    if not can_use_cuda_graph(dev):
        idx = torch.nonzero(f_urb > 1.0e-6, as_tuple=False).squeeze(-1)
        q_sens_out = torch.zeros_like(f_urb)
        if idx.numel() == 0:
            return q_sens_out
        outs = _slucm_bem_kernel_math(
            ust.t_roof.index_select(0, idx),
            ust.t_wall.index_select(0, idx),
            ust.t_road.index_select(0, idx),
            ust.t_indoor.index_select(0, idx),
            ust.t_roof_comp.index_select(0, idx),
            ust.t_wall_comp.index_select(0, idx),
            ust.t_road_comp.index_select(0, idx),
            ust.t_indoor_comp.index_select(0, idx),
            t_air_k.index_select(0, idx),
            q_air_kgkg.index_select(0, idx),
            pres_pa.index_select(0, idx),
            sw_down_wm2.index_select(0, idx),
            lw_down_wm2.index_select(0, idx),
            wind_ms.index_select(0, idx),
            q_anthro_base_wm2.index_select(0, idx),
            h_over_w.index_select(0, idx),
            lambda_p.index_select(0, idx),
            cr_t.index_select(0, idx),
            pv_t.index_select(0, idx),
            dt,
        )
        ust.t_roof.index_copy_(0, idx, outs[0])
        ust.t_wall.index_copy_(0, idx, outs[1])
        ust.t_road.index_copy_(0, idx, outs[2])
        ust.t_indoor.index_copy_(0, idx, outs[3])
        ust.t_roof_comp.index_copy_(0, idx, outs[4])
        ust.t_wall_comp.index_copy_(0, idx, outs[5])
        ust.t_road_comp.index_copy_(0, idx, outs[6])
        ust.t_indoor_comp.index_copy_(0, idx, outs[7])
        ust.q_hvac_waste_wm2.index_copy_(0, idx, outs[8])
        ust.p_hvac_elec_wm2.index_copy_(0, idx, outs[9])
        ust.q_storage_wm2.index_copy_(0, idx, outs[10])
        q_sens_out.index_copy_(0, idx, outs[11])
        ust.twb_canyon_c.index_copy_(0, idx, outs[12])
        return q_sens_out

    # Branch-free masked execution safe for CUDA Graph capture (zero CPU sync)
    act = (f_urb > 1.0e-6).to(dtype)
    outs = _slucm_bem_kernel_math(
        ust.t_roof, ust.t_wall, ust.t_road, ust.t_indoor,
        ust.t_roof_comp, ust.t_wall_comp, ust.t_road_comp, ust.t_indoor_comp,
        t_air_k, q_air_kgkg, pres_pa, sw_down_wm2, lw_down_wm2, wind_ms,
        q_anthro_base_wm2, h_over_w, lambda_p, cr_t, pv_t, dt,
    )
    m = act > 0.5
    ust.t_roof = torch.where(m, outs[0], ust.t_roof)
    ust.t_wall = torch.where(m, outs[1], ust.t_wall)
    ust.t_road = torch.where(m, outs[2], ust.t_road)
    ust.t_indoor = torch.where(m, outs[3], ust.t_indoor)
    ust.t_roof_comp = torch.where(m, outs[4], ust.t_roof_comp)
    ust.t_wall_comp = torch.where(m, outs[5], ust.t_wall_comp)
    ust.t_road_comp = torch.where(m, outs[6], ust.t_road_comp)
    ust.t_indoor_comp = torch.where(m, outs[7], ust.t_indoor_comp)
    ust.q_hvac_waste_wm2 = outs[8] * act
    ust.p_hvac_elec_wm2 = outs[9] * act
    ust.q_storage_wm2 = outs[10] * act
    ust.twb_canyon_c = torch.where(m, outs[12], ust.twb_canyon_c)
    return outs[11] * act


def step_urban_puddle_hydrology(
    w_puddle_mm: torch.Tensor,
    w_puddle_comp: torch.Tensor,
    f_imp: torch.Tensor,
    rain_snowmelt_kgm2s: torch.Tensor,
    evap_pot_kgm2s: torch.Tensor,
    dt: float,
    *,
    puddle_max_mm: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mass-conserving impervious pavement puddle reservoir & runoff bypass (Kusaka et al., 2001).

    `1 mm = 1 kg m^-2`. On impervious fraction `f_imp`, rain/snowmelt fills `w_puddle_mm` up to
    `puddle_max_mm`; excess bypasses soil infiltration into `q_overland_imp_kgm2s`. Evaporation
    is limited non-negatively by available puddle storage via Kahan summation.

    Returns `(w_puddle_new, w_comp_new, evap_puddle_kgm2s, runoff_imp_kgm2s)`.
    """
    fi = torch.clamp(f_imp, 0.0, 1.0)
    w_in = torch.clamp(rain_snowmelt_kgm2s, min=0.0) * dt  # [kg m^-2] == [mm] per imp area
    w_try = torch.clamp(w_puddle_mm, min=0.0) + w_in
    w_cap = torch.minimum(w_try, torch.full_like(w_try, float(puddle_max_mm)))
    runoff_local = torch.clamp(w_try - w_cap, min=0.0)

    evap_pot_m = torch.clamp(evap_pot_kgm2s, min=0.0) * dt
    evap_local = torch.minimum(evap_pot_m, w_cap)
    dw_net = w_in - runoff_local - evap_local

    w_new, c_new = _kahan_add(w_puddle_mm, dw_net, w_puddle_comp)
    w_new = torch.where(fi > 1.0e-6, torch.clamp(w_new, min=0.0, max=float(puddle_max_mm)), torch.zeros_like(w_new))
    c_new = torch.where(fi > 1.0e-6, c_new, torch.zeros_like(c_new))

    inv_dt = 1.0 / max(float(dt), 1.0)
    evap_cell = (evap_local * fi) * inv_dt
    runoff_cell = (runoff_local * fi) * inv_dt
    return w_new, c_new, evap_cell, runoff_cell
