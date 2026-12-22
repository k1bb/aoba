"""Interactive 10-Size-Class Drifting Iceberg Module (Martin & Adcroft, 2010).

Tracks tabular icebergs across 10 standard size classes on the global SCVT Voronoi mesh
with:
1. Semi-implicit analytical 2x2 Coriolis + linearized ocean/atmosphere/sea-ice/wave drag
   velocity solver (unconditionally stable without explicit Forward Euler).
2. Conservative, positivity-preserving upwind Voronoi edge advection with exact
   edge-antisymmetric flux scaling and Kahan/Neumaier compensated accumulation.
3. Three Martin & Adcroft (2010) melt mechanisms (basal turbulent melt, buoyant sidewall
   convection, and wave erosion) integrated via exact exponential decay so iceberg mass
   remains non-negative and total mass/enthalpy are strictly conserved.

References
----------
- Martin, T., & Adcroft, A. (2010, Ocean Modelling, 34, 111-124): Parameterizing the
  fresh-water flux from land ice to ocean with interactive icebergs in a coupled climate
  model.
- Bigg, G. R., Wadley, M. R., Stevens, D. P., & Johnson, J. A. (1997, Cold Reg. Sci.
  Technol., 26, 113-135): Modelling the dynamics and thermodynamics of icebergs.

AOBA Formulation Reference: Sec. 11.3 (Interactive 10-Class Drifting Icebergs).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.scvt_mesh import SCVTMesh
from aoba.surface import _kahan_add

N_BERG_CLASSES: int = 10

# Martin & Adcroft (2010, Table 1) standard 10 tabular iceberg size classes
BERG_LENGTH_M: tuple[float, ...] = (60.0, 100.0, 200.0, 350.0, 500.0, 700.0, 900.0, 1200.0, 1600.0, 2200.0)
BERG_WIDTH_M: tuple[float, ...] = (40.0, 67.0, 133.0, 233.0, 333.0, 467.0, 600.0, 800.0, 1067.0, 1467.0)
BERG_THICKNESS_M: tuple[float, ...] = (40.0, 67.0, 133.0, 175.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0)
BERG_DENSITY_KGM3: float = 917.0  # Glacial ice density [kg m^-3] (~8.8e7 to 7.4e11 kg across classes 1-10)
BERG_CALVING_WEIGHTS: tuple[float, ...] = (0.24, 0.12, 0.15, 0.18, 0.12, 0.07, 0.03, 0.03, 0.03, 0.03)

# Drag & thermodynamic coefficients (Martin & Adcroft, 2010, Table 2 & Eqs. 12-14)
RHO_AIR_SFC: float = 1.225              # Reference surface air density [kg m^-3]
CD_OCEAN_BERG: float = 0.9              # Submerged keel form drag coefficient [-]
CD_AIR_BERG: float = 1.3                # Exposed sail form drag coefficient [-]
CD_SEAICE_BERG: float = 0.9             # Sea-ice collisional drag coefficient [-]
A_FREEZE_SFC: float = -0.0572           # Seawater freezing-point salinity slope [degC PSU^-1]
B_FREEZE_SFC: float = 0.0788            # Seawater freezing-point intercept [degC]
MAX_BERG_SPEED_MS: float = 5.0          # Numerical velocity guard [m s^-1]
MAX_EDGE_CFL: float = 0.45              # Maximum per-edge upwind Courant number [-]


def _class_geometry(device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Return vectorized `[10]` iceberg geometry and single-berg mass arrays."""
    length = torch.tensor(BERG_LENGTH_M, device=device, dtype=dtype)
    width = torch.tensor(BERG_WIDTH_M, device=device, dtype=dtype)
    thick = torch.tensor(BERG_THICKNESS_M, device=device, dtype=dtype)
    draft = (BERG_DENSITY_KGM3 / C.RHO_SEAWATER) * thick
    freeboard = thick - draft
    mass_one = BERG_DENSITY_KGM3 * length * width * thick
    horiz_proj = 0.5 * (length + width)
    return {
        "length": length,
        "width": width,
        "thick": thick,
        "draft": draft,
        "freeboard": freeboard,
        "mass_one": mass_one,
        "area_ocn": horiz_proj * draft,
        "area_air": horiz_proj * freeboard,
        "area_ice": horiz_proj * torch.clamp(draft, max=4.0),
        "perim_over_area": (2.0 * (length + width)) / (length * width),
    }


@dataclass
class IcebergState:
    """Prognostic 10-class drifting iceberg mass, velocity, and ocean-exchange diagnostics."""

    berg_mass_10: torch.Tensor        # [N_o, 10] Iceberg mass per ocean cell area [kg m^-2]
    berg_mass_comp: torch.Tensor      # [N_o, 10] Kahan/Neumaier compensator [kg m^-2]
    u_berg_x: torch.Tensor            # [N_o, 10] Zonal drift velocity [m s^-1]
    u_berg_y: torch.Tensor            # [N_o, 10] Meridional drift velocity [m s^-1]
    fw_melt_kgm2s: torch.Tensor       # [N_o] Total freshwater melt flux into ocean [kg m^-2 s^-1]
    heat_melt_wm2: torch.Tensor       # [N_o] Latent heat flux into ocean (-L_f * fw_melt) [W m^-2]
    melt_basal_kgm2s: torch.Tensor    # [N_o] Basal turbulent melt flux [kg m^-2 s^-1]
    melt_side_kgm2s: torch.Tensor     # [N_o] Buoyant sidewall convection melt flux [kg m^-2 s^-1]
    melt_wave_kgm2s: torch.Tensor     # [N_o] Wave erosion melt flux [kg m^-2 s^-1]
    berg_mass_tot_kgm2: torch.Tensor  # [N_o] Total iceberg mass per ocean cell area [kg m^-2]


def init_iceberg_state(
    n_o: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> IcebergState:
    """Allocate a zero-initialized `IcebergState` for `n_o` ocean cells."""
    z10 = torch.zeros((n_o, N_BERG_CLASSES), device=device, dtype=dtype)
    z1 = torch.zeros(n_o, device=device, dtype=dtype)
    return IcebergState(
        berg_mass_10=z10.clone(),
        berg_mass_comp=z10.clone(),
        u_berg_x=z10.clone(),
        u_berg_y=z10.clone(),
        fw_melt_kgm2s=z1.clone(),
        heat_melt_wm2=z1.clone(),
        melt_basal_kgm2s=z1.clone(),
        melt_side_kgm2s=z1.clone(),
        melt_wave_kgm2s=z1.clone(),
        berg_mass_tot_kgm2=z1.clone(),
    )


def _normalize_weights(
    class_weights: torch.Tensor | tuple[float, ...] | list[float] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize 10-class calving mass fractions on CPU float64 before moving to target device/dtype."""
    if class_weights is None:
        w64 = torch.tensor(BERG_CALVING_WEIGHTS, device="cpu", dtype=torch.float64)
    elif isinstance(class_weights, torch.Tensor):
        w64 = torch.clamp(class_weights.detach().to(device="cpu", dtype=torch.float64), min=0.0)
    else:
        w64 = torch.clamp(torch.tensor(class_weights, device="cpu", dtype=torch.float64), min=0.0)
    w_sum = torch.clamp(w64.sum(), min=1.0e-30)
    return (w64 / w_sum).to(device=device, dtype=dtype)


# AOBA Formulation Sec. 11.3; Martin & Adcroft (2010, Table 1)
def add_calving_flux_to_icebergs(
    state: IcebergState,
    calved_mass_kgm2: torch.Tensor,
    is_ocean: torch.Tensor,
    class_weights: torch.Tensor | tuple[float, ...] | list[float] | None = None,
) -> torch.Tensor:
    """Distribute calved mass `[N_o]` [kg m^-2] across 10 classes via Kahan-compensated addition."""
    device = state.berg_mass_10.device
    dtype = state.berg_mass_10.dtype
    calved = torch.where(
        is_ocean.to(torch.bool),
        torch.clamp(calved_mass_kgm2.to(device=device, dtype=dtype), min=0.0),
        torch.zeros(state.berg_mass_10.shape[0], device=device, dtype=dtype),
    )
    w = _normalize_weights(class_weights, device, dtype)

    delta = calved.unsqueeze(1) * w.unsqueeze(0)
    # Assign the rounding residual to the last class so per-cell sums match calved mass exactly
    delta[:, -1] = torch.clamp(calved - delta[:, :-1].sum(dim=1), min=0.0)

    new_m, new_c = _kahan_add(state.berg_mass_10, delta, state.berg_mass_comp)
    state.berg_mass_10.copy_(new_m)
    state.berg_mass_comp.copy_(new_c)
    state.berg_mass_tot_kgm2.copy_(state.berg_mass_10.sum(dim=1))
    return calved


def _solve_drift_semi_implicit(
    state: IcebergState,
    f_cor: torch.Tensor,
    ocean_mask: torch.Tensor,
    u_ocn_x: torch.Tensor,
    u_ocn_y: torch.Tensor,
    u_air_x: torch.Tensor,
    u_air_y: torch.Tensor,
    u_ice_x: torch.Tensor,
    u_ice_y: torch.Tensor,
    f_ice: torch.Tensor,
    wave_hs: torch.Tensor,
    geom: dict[str, torch.Tensor],
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve exact 2x2 implicit Coriolis + linearized drag system per `(cell, class)`."""
    ux_prev = state.u_berg_x
    uy_prev = state.u_berg_y

    uo_x = u_ocn_x.unsqueeze(1)
    uo_y = u_ocn_y.unsqueeze(1)
    ua_x = u_air_x.unsqueeze(1)
    ua_y = u_air_y.unsqueeze(1)
    ui_x = u_ice_x.unsqueeze(1)
    ui_y = u_ice_y.unsqueeze(1)
    fi = f_ice.unsqueeze(1)
    f_c = f_cor.unsqueeze(1)

    m_one = geom["mass_one"].unsqueeze(0)
    rel_o = torch.sqrt((uo_x - ux_prev) ** 2 + (uo_y - uy_prev) ** 2 + 1.0e-12)
    rel_a = torch.sqrt((ua_x - ux_prev) ** 2 + (ua_y - uy_prev) ** 2 + 1.0e-12)
    rel_i = torch.sqrt((ui_x - ux_prev) ** 2 + (ui_y - uy_prev) ** 2 + 1.0e-12)

    lam_o = (0.5 * C.RHO_SEAWATER * CD_OCEAN_BERG * geom["area_ocn"].unsqueeze(0) / m_one) * rel_o
    lam_a = (0.5 * RHO_AIR_SFC * CD_AIR_BERG * geom["area_air"].unsqueeze(0) / m_one) * rel_a
    lam_i = fi * (0.5 * C.RHO_SEAICE * CD_SEAICE_BERG * geom["area_ice"].unsqueeze(0) / m_one) * rel_i

    # Wave radiation stress acceleration along surface wind direction (Martin & Adcroft, 2010, Eq. 8)
    a_w = torch.minimum(0.5 * wave_hs.unsqueeze(1), geom["freeboard"].unsqueeze(0))
    f_wave = 0.25 * C.RHO_SEAWATER * C.GRAVITY * (a_w * a_w) * geom["length"].unsqueeze(0) * (1.0 - fi)
    u_a_mag = torch.sqrt(ua_x * ua_x + ua_y * ua_y + 1.0e-12)
    a_wx = (f_wave / m_one) * (ua_x / u_a_mag)
    a_wy = (f_wave / m_one) * (ua_y / u_a_mag)

    # Implicit 2x2 matrix: [alpha, -beta; beta, alpha] * [vx; vy] = [rx; ry]
    alpha = 1.0 + dt * (lam_o + lam_a + lam_i)
    beta = dt * f_c
    # Geostrophic ocean surface tilt balances Coriolis on the ocean current (-f * u_oy, +f * u_ox)
    rx = ux_prev + dt * (lam_o * uo_x + lam_a * ua_x + lam_i * ui_x + a_wx - f_c * uo_y)
    ry = uy_prev + dt * (lam_o * uo_y + lam_a * ua_y + lam_i * ui_y + a_wy + f_c * uo_x)
    det = alpha * alpha + beta * beta
    vx = (alpha * rx + beta * ry) / det
    vy = (-beta * rx + alpha * ry) / det

    spd = torch.sqrt(vx * vx + vy * vy + 1.0e-20)
    cap_scale = torch.where(spd > MAX_BERG_SPEED_MS, MAX_BERG_SPEED_MS / spd, torch.ones_like(spd))
    vx = vx * cap_scale
    vy = vy * cap_scale

    has_berg = ocean_mask.unsqueeze(1) & (state.berg_mass_10 > 0.0)
    z = torch.zeros_like(vx)
    return torch.where(has_berg, vx, z), torch.where(has_berg, vy, z)


def _advect_icebergs_scvt(
    state: IcebergState,
    mesh: SCVTMesh,
    ocean_mask: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative, positivity-preserving upwind Voronoi edge advection across wet ocean edges."""
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    n_east = mesh.east_normal_edge.unsqueeze(1)
    n_north = mesh.north_normal_edge.unsqueeze(1)
    dc_e = mesh.dc_edge.unsqueeze(1)
    dv_e = mesh.dv_edge.unsqueeze(1)
    area = mesh.area_cell.unsqueeze(1)
    area_safe = torch.clamp(area, min=1.0)

    wet_e = (ocean_mask[c0] & ocean_mask[c1]).unsqueeze(1)
    u_n = 0.5 * (vx[c0] + vx[c1]) * n_east + 0.5 * (vy[c0] + vy[c1]) * n_north
    cfl_raw = torch.abs(u_n) * dt / torch.clamp(dc_e, min=1.0)
    u_n_eff = torch.where(
        cfl_raw > MAX_EDGE_CFL,
        torch.sign(u_n) * (MAX_EDGE_CFL * dc_e / max(dt, 1.0)),
        u_n,
    )
    u_n_eff = torch.where(wet_e, u_n_eff, torch.zeros_like(u_n_eff))

    # Upwind donor mass flux in kg (strictly edge-antisymmetric between c0 and c1)
    m_cell = torch.clamp(state.berg_mass_10, min=0.0)
    pos_flow = u_n_eff >= 0.0
    m_donor = torch.where(pos_flow, m_cell[c0], m_cell[c1])
    flux_kg_raw = u_n_eff * dt * dv_e * m_donor  # >0: c0 -> c1, <0: c1 -> c0

    # Per-cell total-outflow limiter guarantees non-negativity across all 5-6 Voronoi edges
    out_kg = torch.zeros_like(m_cell)
    out_kg.index_add_(0, c0, torch.clamp(flux_kg_raw, min=0.0))
    out_kg.index_add_(0, c1, torch.clamp(-flux_kg_raw, min=0.0))
    cell_kg = m_cell * area
    lim_cell = torch.where(out_kg > cell_kg, cell_kg / torch.clamp(out_kg, min=1.0e-30), torch.ones_like(out_kg))
    lim_donor = torch.where(pos_flow, lim_cell[c0], lim_cell[c1])
    flux_kg = flux_kg_raw * lim_donor

    delta_kg = torch.zeros_like(m_cell)
    delta_kg.index_add_(0, c0, -flux_kg)
    delta_kg.index_add_(0, c1, flux_kg)
    delta_m = delta_kg / area_safe

    # Mass-weighted upwind velocity transport so newly populated cells retain donor velocity
    in_kg = torch.zeros_like(m_cell)
    in_vx_kg = torch.zeros_like(m_cell)
    in_vy_kg = torch.zeros_like(m_cell)
    f_pos = torch.clamp(flux_kg, min=0.0)
    f_neg = torch.clamp(-flux_kg, min=0.0)
    in_kg.index_add_(0, c1, f_pos)
    in_kg.index_add_(0, c0, f_neg)
    in_vx_kg.index_add_(0, c1, f_pos * vx[c0])
    in_vx_kg.index_add_(0, c0, f_neg * vx[c1])
    in_vy_kg.index_add_(0, c1, f_pos * vy[c0])
    in_vy_kg.index_add_(0, c0, f_neg * vy[c1])

    out_scaled = torch.zeros_like(m_cell)
    out_scaled.index_add_(0, c0, f_pos)
    out_scaled.index_add_(0, c1, f_neg)
    rem_kg = torch.clamp(cell_kg - out_scaled, min=0.0)
    new_kg = rem_kg + in_kg
    has_new = ocean_mask.unsqueeze(1) & (new_kg > 0.0)
    new_kg_safe = torch.clamp(new_kg, min=1.0e-30)
    vx_adv = torch.where(has_new, (rem_kg * vx + in_vx_kg) / new_kg_safe, torch.zeros_like(vx))
    vy_adv = torch.where(has_new, (rem_kg * vy + in_vy_kg) / new_kg_safe, torch.zeros_like(vy))

    m_adv, comp_adv = _kahan_add(state.berg_mass_10, delta_m, state.berg_mass_comp)
    state.berg_mass_10.copy_(m_adv)
    state.berg_mass_comp.copy_(comp_adv)
    return vx_adv, vy_adv


# AOBA Formulation Sec. 11.3; Martin & Adcroft (2010, Eqs. 12-14)
def step_icebergs(
    state: IcebergState,
    mesh: SCVTMesh,
    is_ocean: torch.Tensor,
    *,
    t_ocn_sfc_k: torch.Tensor,
    s_ocn_sfc_psu: torch.Tensor,
    u_ocn_x: torch.Tensor,
    u_ocn_y: torch.Tensor,
    u_air_x: torch.Tensor,
    u_air_y: torch.Tensor,
    f_seaice: torch.Tensor,
    wave_hs_m: torch.Tensor | None = None,
    dt: float = 3600.0,
    u_ice_x: torch.Tensor | None = None,
    u_ice_y: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Advance drifting iceberg velocities, conservative advection, and 3-mechanism melt by `dt` [s]."""
    device = state.berg_mass_10.device
    dtype = state.berg_mass_10.dtype
    n_o = state.berg_mass_10.shape[0]
    ocean_mask = is_ocean.to(device=device, dtype=torch.bool)
    dt_f = max(float(dt), 1.0e-6)

    geom = _class_geometry(device, dtype)
    f_ice = torch.clamp(f_seaice.to(device=device, dtype=dtype), 0.0, 1.0)
    ui_x = torch.zeros(n_o, device=device, dtype=dtype) if u_ice_x is None else u_ice_x.to(device=device, dtype=dtype)
    ui_y = torch.zeros(n_o, device=device, dtype=dtype) if u_ice_y is None else u_ice_y.to(device=device, dtype=dtype)
    uo_x = u_ocn_x.to(device=device, dtype=dtype)
    uo_y = u_ocn_y.to(device=device, dtype=dtype)
    ua_x = u_air_x.to(device=device, dtype=dtype)
    ua_y = u_air_y.to(device=device, dtype=dtype)

    u_air_rel = torch.sqrt((ua_x - uo_x) ** 2 + (ua_y - uo_y) ** 2 + 1.0e-12)
    if wave_hs_m is None:
        # Fully developed wind-sea height estimate when coupled wave state is absent [m]
        wave_hs = torch.clamp(0.02025 * u_air_rel * u_air_rel, min=0.0, max=15.0)
        sea_state = torch.clamp(1.5 * torch.sqrt(u_air_rel) + 0.1 * u_air_rel, min=0.0, max=12.0)
    else:
        wave_hs = torch.clamp(wave_hs_m.to(device=device, dtype=dtype), min=0.0, max=20.0)
        sea_state_wind = 1.5 * torch.sqrt(u_air_rel) + 0.1 * u_air_rel
        sea_state_hs = torch.sqrt(wave_hs / 0.08)
        sea_state = torch.clamp(torch.maximum(sea_state_wind, sea_state_hs), min=0.0, max=12.0)

    # 1. Semi-implicit drift velocity solve
    vx, vy = _solve_drift_semi_implicit(
        state, mesh.f_cell.to(device=device, dtype=dtype), ocean_mask,
        uo_x, uo_y, ua_x, ua_y, ui_x, ui_y, f_ice, wave_hs, geom, dt_f,
    )

    # 2. Conservative Voronoi edge advection
    vx_adv, vy_adv = _advect_icebergs_scvt(state, mesh, ocean_mask, vx, vy, dt_f)

    # 3. Three Martin & Adcroft (2010) melt mechanisms with exact exponential positivity cap
    t_ocn_c = t_ocn_sfc_k.to(device=device, dtype=dtype) - C.T_FREEZE
    s_ocn = torch.clamp(s_ocn_sfc_psu.to(device=device, dtype=dtype), min=0.0)
    t_freeze_c = A_FREEZE_SFC * s_ocn + B_FREEZE_SFC
    dt_ocn = torch.clamp(t_ocn_c - t_freeze_c, min=0.0).unsqueeze(1)  # Thermal driving [K]

    rel_o_adv = torch.sqrt((uo_x.unsqueeze(1) - vx_adv) ** 2 + (uo_y.unsqueeze(1) - vy_adv) ** 2 + 1.0e-12)
    inv_day = 1.0 / C.SECONDS_PER_DAY

    # Basal turbulent melt M_b [m s^-1] -> fractional decay rate k_b [s^-1]
    m_b_ms = (0.58 * torch.pow(rel_o_adv, 0.8) * dt_ocn / torch.pow(geom["length"].unsqueeze(0), 0.2)) * inv_day
    k_basal = m_b_ms / geom["thick"].unsqueeze(0)

    # Buoyant sidewall convection M_v [m s^-1] -> fractional decay rate k_v [s^-1]
    m_v_ms = (7.62e-3 * dt_ocn + 1.29e-3 * dt_ocn * dt_ocn) * inv_day
    k_side = geom["perim_over_area"].unsqueeze(0) * (geom["draft"] / geom["thick"]).unsqueeze(0) * m_v_ms

    # Wave erosion M_e [m s^-1] shielded by sea-ice concentration -> fractional decay rate k_e [s^-1]
    ice_damp = torch.where(f_ice >= 1.0, torch.zeros_like(f_ice), 0.5 * (1.0 + torch.cos(math.pi * f_ice * f_ice * f_ice)))
    m_e_ms = ((1.0 / 12.0) * sea_state.unsqueeze(1) * ice_damp.unsqueeze(1) * dt_ocn) * inv_day
    k_wave = geom["perim_over_area"].unsqueeze(0) * m_e_ms

    k_tot = k_basal + k_side + k_wave
    k_tot = torch.where(ocean_mask.unsqueeze(1), k_tot, torch.zeros_like(k_tot))
    frac_melt = -torch.expm1(-k_tot * dt_f)

    m_post = torch.clamp(state.berg_mass_10, min=0.0)
    dm_melt = m_post * frac_melt
    k_safe = torch.clamp(k_tot, min=1.0e-30)
    has_melt = k_tot > 0.0
    dm_basal = torch.where(has_melt, dm_melt * (k_basal / k_safe), torch.zeros_like(dm_melt))
    dm_side = torch.where(has_melt, dm_melt * (k_side / k_safe), torch.zeros_like(dm_melt))
    dm_wave = torch.where(has_melt, dm_melt * (k_wave / k_safe), torch.zeros_like(dm_melt))

    m_final, comp_final = _kahan_add(state.berg_mass_10, -dm_melt, state.berg_mass_comp)
    state.berg_mass_10.copy_(m_final)
    state.berg_mass_comp.copy_(comp_final)

    alive = ocean_mask.unsqueeze(1) & (state.berg_mass_10 > 0.0)
    state.u_berg_x.copy_(torch.where(alive, vx_adv, torch.zeros_like(vx_adv)))
    state.u_berg_y.copy_(torch.where(alive, vy_adv, torch.zeros_like(vy_adv)))

    inv_dt = 1.0 / dt_f
    melt_basal = dm_basal.sum(dim=1) * inv_dt
    melt_side = dm_side.sum(dim=1) * inv_dt
    melt_wave = dm_wave.sum(dim=1) * inv_dt
    fw_melt = dm_melt.sum(dim=1) * inv_dt
    heat_melt = -C.L_F0 * fw_melt
    berg_tot = state.berg_mass_10.sum(dim=1)

    state.melt_basal_kgm2s.copy_(melt_basal)
    state.melt_side_kgm2s.copy_(melt_side)
    state.melt_wave_kgm2s.copy_(melt_wave)
    state.fw_melt_kgm2s.copy_(fw_melt)
    state.heat_melt_wm2.copy_(heat_melt)
    state.berg_mass_tot_kgm2.copy_(berg_tot)

    return {
        "fw_melt_kgm2s": fw_melt,
        "heat_melt_wm2": heat_melt,
        "melt_basal_kgm2s": melt_basal,
        "melt_side_kgm2s": melt_side,
        "melt_wave_kgm2s": melt_wave,
        "berg_mass_tot_kgm2": berg_tot,
    }
