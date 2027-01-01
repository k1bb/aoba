"""3D Multi-Layer Hydrostatic Boussinesq SCVT Voronoi OGCM & Dynamic Sea-Ice Drift.

Upgrades AOBA's ocean component from the 1.5-layer Ekman + reduced-gravity shallow-water
model (`ocean_ekman.py`, retained as `ocean_mode = "ekman_sw"`) to a full-depth 3D
z-level primitive-equation ocean (`ocean_mode = "ogcm_3d"`) on the orthogonal SCVT
Voronoi C-grid using `Earth2014 BED2014` global bathymetry (`mesh.z_bed`).

Physics & Numerics (Zero Q-Flux, Strictly Conservative):
1. **Vertical Grid & Bathymetry**: `N_zo` stretched z-levels (default 18 levels spanning
   0-6000 m; Layer 0 thickness = `h_ml_ocean`) with exact wet-cell partial-step
   thicknesses `h_c[N_zo, N_cells]` masked by `Earth2014 BED2014` bathymetry and zero
   normal flux across coastlines and submarine ridges.
2. **Nonlinear Equation of State** (Roquet et al., 2015, *Ocean Modelling*, 90, 29-43):
   Simplified TEOS-10 Boussinesq polynomial capturing thermal expansion, cabbeling,
   thermobaricity, and haline contraction (driving polar deep convection & AMOC).
3. **TRiSK SCVT C-Grid Split-Explicit Dynamics** (Ringler et al., 2010, 2013, *Ocean
   Modelling*, 69, 211-232):
   - 3D baroclinic momentum with hydrostatic pressure gradient, energy-conserving TRiSK
     Coriolis/vorticity, scale-aware Munk horizontal viscosity, quadratic bottom drag,
     and implicit KPP + shear-dependent vertical momentum viscosity.
   - Fast 2D barotropic free-surface mode `(u_baro, eta)` substepped with Wicker &
     Skamarock (2002) RK3, ensuring exact 3D continuity `w_{k-1/2} = w_{k+1/2} - div(h u)`.
4. **Gent-McWilliams (1990) Eddy Bolus & Full Rotated Redi (1982) Isopycnal Tensor**
   (Gent & McWilliams, 1990, *JPO*, 20, 150-155; Redi, 1982, *JPO*, 12, 1154-1158;
   Danabasoglu & McWilliams, 1995; Griffies et al., 1998, *JPO*, 28, 805-820;
   Ferrari et al., 2008):
   - Boundary-layer-tapered neutral slope `S_x = -drho_dx / drho_dz` yields a strictly
     non-divergent GM bolus velocity `u_GM = -dPsi_GM/dz` and the full small-slope Redi
     rotated diffusion tensor `F_Redi = -kappa_Redi [[1, S_x], [S_x, S_x^2]] grad(q)`,
     eliminating spurious z-level diapycnal (Veronis) mixing while folding the diagonal
     `kappa_Redi * |S|^2` term into the unconditionally stable implicit vertical solver.
5. **KPP Boundary Layer, Shear Instability, Topographic Internal-Tide Mixing & Penetrative
   Shortwave Absorption** (Large, McWilliams, & Doney, 1994, *Rev. Geophys.*, 32, 363-403;
   Pacanowski & Philander, 1981; Paulson & Simpson, 1977, *JPO*, 7, 952-956;
   St. Laurent et al., 2002; Simmons et al., 2004, *Ocean Modelling*, 6, 245-263; Huang, 1993):
   - Diagnoses KPP boundary-layer depth `h_BL` via bulk Richardson number `Ri_b <= 0.30`,
     cubic KPP diffusivity profile `h_BL * w_s * G(sigma)`, and conservative non-local
     convective counter-gradient transport `gamma_T, gamma_S` under surface buoyancy loss.
   - Interior gradient Richardson-number shear mixing (`Ri_g < 0.70`, Large et al., 1994, Eq. 28).
   - Bottom-intensified topographic internal-tide deep mixing driven by `Earth2014 BED2014`
     bathymetric slope `|grad H|` (Simmons et al., 2004) over Bryan-Lewis background.
   - Conservative Jerlov Type I two-exponential shortwave solar penetration redistributing
     transmitted solar radiation below Layer 0 without perturbing total column enthalpy.
   - Instantaneous implicit convective adjustment (`K_v -> K_conv`) wherever `drho/dz < 0`.
6. **Dynamic Sea-Ice Drift** (Hibler, 1979; Leppäranta, 2011):
   Free-drift wind + Layer-0 ocean current + Coriolis turning with plastic ridging
   resistance above critical thickness `h_ridge`, conservatively advecting `m_seaice`
   and `swe_seaice` across wet ocean Voronoi edges.

AOBA Formulation Reference: Sec. 9.4, Eqs. (9.3)-(9.7) (3D Multi-Layer SCVT OGCM, FCT-z*, GM90/Redi, KPP & Tidal Mixing).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING
import torch

if TYPE_CHECKING:
    import numpy as np

from aoba import constants as C
from aoba.kernels import (
    dispatch_ogcm_baroclinic_f_fixed_metal,
    dispatch_ogcm_baroclinic_rk3_update_metal,
    dispatch_ogcm_baro_vsum_edge_metal,
    dispatch_ogcm_barotropic_rk3_metal,
    dispatch_ogcm_bc_rk3_edge_from_lamb_metal,
    dispatch_ogcm_chl_sw_atten_metal,
    dispatch_ogcm_fct_zstar_metal,
    dispatch_ogcm_gm_bolus_edge_metal,
    dispatch_ogcm_ke_pbern_cell_metal,
    dispatch_ogcm_kpp_vdiff_metal,
    dispatch_ogcm_mom_vdiff_metal,
    dispatch_ogcm_pack_ts3_metal,
    dispatch_ogcm_pre_kpp_metal,
    dispatch_ogcm_s2_edge_cell_metal,
    dispatch_ogcm_tracer_vdiff_freeze_metal,
    dispatch_ogcm_trisk_coriolis_wet_metal,
    dispatch_ogcm_vadv_ws3_edge_metal,
    dispatch_ogcm_vec_lap_dyn_nu4_wet_metal,
    dispatch_ogcm_vec_lap_wet_metal,
    dispatch_ogcm_w_continuity_metal,
    dispatch_ogcm_zstar_h_w_metal,
    dispatch_scvt_trisk_rot_metal,
    dispatch_scvt_weighted_edge_sum_metal,
    get_active_gpu_backend,
    solve_tridiagonal_batched,
)
from aoba.runtime import (
    _foreach_copy_grouped,
    can_use_cuda_graph,
    maybe_cuda_compile,
    maybe_reclaim_device_cache,
    resolve_device_index,
    run_cuda_graph_cached,
    should_pin_gpu_workspace,
)
from aoba.scvt_dynamics import (
    compute_scvt_divergence,
    compute_scvt_vorticity,
    compute_vector_laplacian_edge,
)
from aoba.ocean_bc_grid import (
    VALID_OCEAN_GRID_MODES,
    _prepare_bgrid_static_cache,
    get_ogcm_cell_winds,
    normalize_ocean_grid_mode,
    reconstruct_vert_xyz_from_edges,
    step_ogcm_bc_baroclinic_momentum,
    step_ogcm_bgrid_baroclinic_momentum,
    sync_ogcm_post_barotropic_vert_velocity,
)
from aoba.scvt_mesh import SCVTMesh, reconstruct_cell_winds
from aoba.surface import SURF_OCEAN, SurfaceState, _kahan_add

_OGCM_MOM_WS_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_ogcm_mom_ws(
    dev: torch.device,
    dtype: torch.dtype,
    nzo: int,
    nc: int,
    ne: int,
    nv: int,
    *,
    need_c_trisk: bool,
    defer_trisk_bufs: bool = False,
) -> dict[str, torch.Tensor]:
    """Return pooled transient baroclinic momentum workspace (zero persistent VRAM bloat between steps)."""
    pin_ws = should_pin_gpu_workspace(dev, int(nzo) * int(nc))
    key = (dev.type, resolve_device_index(dev), bool(need_c_trisk), int(nzo), int(nc), int(ne), int(nv), dtype)
    ws = _OGCM_MOM_WS_CACHE.get(key)
    if ws is not None:
        return ws
    lap2 = torch.zeros((nzo, ne), device=dev, dtype=dtype)
    lap4 = torch.zeros((nzo, ne), device=dev, dtype=dtype)
    # `lap2`/`lap4` are consumed by `f_fixed` before RK3 stages write `u_a`/`u_b`; safe alias saves 2x[nzo, ne].
    ws = {
        "div_u": torch.zeros((nzo, nc), device=dev, dtype=dtype),
        "div": torch.zeros((nzo, nc), device=dev, dtype=dtype),
        "zeta": torch.zeros((nzo, nv), device=dev, dtype=dtype),
        "lap2": lap2,
        "lap4": lap4,
        "f_fixed": torch.zeros((nzo, ne), device=dev, dtype=dtype),
        "u_a": lap2,
        "u_b": lap4,
    }
    if need_c_trisk and (pin_ws or not defer_trisk_bufs):
        ws["eta"] = torch.zeros((nzo, ne, 2), device=dev, dtype=dtype)
        ws["cor"] = torch.zeros((nzo, ne), device=dev, dtype=dtype)
    if pin_ws:
        _OGCM_MOM_WS_CACHE[key] = ws
    return ws


def _get_tau_w_over_h_e(cache: dict, h_e_safe: torch.Tensor, wet_ef: torch.Tensor) -> torch.Tensor:
    """Lazily compute wind-stress vertical distribution `tau_w / h_e` across the upper 20 m wind-driven layer."""
    tau_w_over_h_e = cache.get("tau_w_over_h_e")
    if tau_w_over_h_e is None:
        z_bot_e = torch.cumsum(h_e_safe, dim=0)
        z_top_e = z_bot_e - h_e_safe
        ov_tau = torch.clamp(torch.clamp(z_bot_e, max=20.0) - z_top_e, min=0.0) * wet_ef
        ov_sum = ov_tau.sum(dim=0, keepdim=True)
        tau_w_e = torch.where(ov_sum > 1.0e-6, ov_tau / torch.clamp(ov_sum, min=1.0e-6), torch.zeros_like(ov_tau))
        tau_w_e[0] = torch.where(ov_sum[0] <= 1.0e-6, wet_ef[0], tau_w_e[0])
        tau_w_over_h_e = (tau_w_e / h_e_safe) * wet_ef
        cache["tau_w_over_h_e"] = tau_w_over_h_e
    return tau_w_over_h_e


def _get_wet_vf(
    cache: dict,
    wet_ef: torch.Tensor,
    edges_on_vert: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Lazily compute wet-vertex mask `(nzo, nv)` in small z-chunks to avoid `(nzo, nv, 3)` spikes."""
    wet_vf = cache.get("wet_vf")
    if wet_vf is None:
        nzo = int(wet_ef.shape[0])
        nv = int(edges_on_vert.shape[0])
        wet_vf = torch.empty((nzo, nv), device=wet_ef.device, dtype=dtype)
        for k0 in range(0, nzo, 4):
            k1 = min(k0 + 4, nzo)
            wet_vf[k0:k1] = (wet_ef[k0:k1, edges_on_vert].sum(dim=-1) > 0.0).to(dtype)
        cache["wet_vf"] = wet_vf
    return wet_vf


def _get_wet_vf_int(
    cache: dict,
    wet_ef: torch.Tensor,
    edges_on_vert: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Lazily compute strict interior wet-vertex mask `(nzo, nv)` (`n_wet == 3`, free-slip coastal)."""
    wet_vf_int = cache.get("wet_vf_int")
    if wet_vf_int is None:
        nzo = int(wet_ef.shape[0])
        nv = int(edges_on_vert.shape[0])
        wet_vf_int = torch.empty((nzo, nv), device=wet_ef.device, dtype=dtype)
        for k0 in range(0, nzo, 4):
            k1 = min(k0 + 4, nzo)
            wet_vf_int[k0:k1] = (wet_ef[k0:k1, edges_on_vert].sum(dim=-1) > 2.5).to(dtype)
        cache["wet_vf_int"] = wet_vf_int
    return wet_vf_int


def _get_is_bot_ef(cache: dict, h_e_safe: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Lazily compute `(nzo, ne)` quadratic bottom-drag inverse-thickness mask on wet edges."""
    is_bot_f = cache.get("is_bot_ef")
    if is_bot_f is None:
        is_bot_f = (cache["is_bot_e"].to(dtype) * (C_DRAG_BOT / h_e_safe)).contiguous()
        cache["is_bot_ef"] = is_bot_f
    return is_bot_f

# ---------------------------------------------------------------------------
# Physical Constants & Default Parameters (TOML-exposed in [ocean_ogcm])
# ---------------------------------------------------------------------------
OGCM_DEFAULT_DZ: tuple[float, ...] = (
    50.0, 50.0, 60.0, 75.0, 95.0, 120.0,
    150.0, 190.0, 240.0, 300.0, 360.0, 420.0,
    480.0, 540.0, 600.0, 660.0, 730.0, 880.0,
)  # 18 levels, sum = 6000 m (Layer 0 matches h_ml_ocean = 50 m)

S_REF_PSU: float = 34.7             # Global reference seawater salinity [psu]
S_SEAICE_PSU: float = 4.0           # Bulk salinity retained in sea ice [psu]
T_REF_EOS_K: float = 283.15         # Reference potential temperature for EOS (10 degC) [K]
# Roquet et al. (2015, Table 1) simplified TEOS-10 Boussinesq EOS coefficients
EOS_ALPHA0: float = 1.67e-4         # Linear thermal expansion at 10 C [K^-1]
EOS_ALPHA_T: float = 5.45e-6        # Quadratic cabbeling density coefficient (0.5 * c_b) [K^-2]
EOS_ALPHA_T2: float = 4.50e-8       # Cubic polar thermal-expansion reduction coefficient (Roquet et al., 2015) [K^-3]
EOS_ALPHA_Z: float = 1.60e-8        # Thermobaric depth-temperature coefficient [m^-1 K^-1]
EOS_BETA0: float = 7.80e-4          # Linear haline contraction coefficient [psu^-1]
EOS_ALPHA_S: float = 2.00e-6        # Haline-thermal cross term [K^-1 psu^-1]

# Mesoscale eddy parameterization (GM90 + Full Rotated Redi 1982)
KAPPA_GM: float = 360.0             # Gent-McWilliams isopycnal thickness diffusivity [m^2 s^-1]
KAPPA_REDI_HORIZ: float = 1180.0    # Redi isopycnal tracer diffusivity [m^2 s^-1]
GM_SLOPE_MAX: float = 1.0e-2        # Danabasoglu & McWilliams (1995) neutral slope cap [-]
GM_SLOPE_TAPER_C: float = 4.0e-3    # Danabasoglu & McWilliams (1995, Eq. A.7) neutral-slope taper cutoff S_c [-]
GM_SLOPE_TAPER_D: float = 1.0e-3    # Danabasoglu & McWilliams (1995, Eq. A.7) neutral-slope taper width S_d [-]
ENABLE_FULL_REDI: bool = True       # Full rotated Redi tensor (False reverts to z-level diffusion)

# Vertical mixing: KPP (Large et al., 1994) + Shear + Simmons (2004) Internal Tide + Background
KPP_RI_CRIT: float = 0.45           # KPP critical bulk Richardson number (Large et al., 1994; Large & Gent, 1999) [-]
KPP_CS_NONLOCAL: float = 6.33       # KPP non-local convective transport coefficient C_s [-]
KPP_KV_MAX: float = 0.10            # Upper cap on KPP boundary-layer diffusivity [m^2 s^-1]
SHEAR_RI_0: float = 0.70            # Critical gradient Ri for interior shear mixing (Large et al., 1994) [-]
SHEAR_NU_0: float = 5.0e-3          # Peak interior shear diffusivity/viscosity at Ri -> 0 [m^2 s^-1]
KPP_PP_TAIL_NU0: float = 0.0       # Pacanowski & Philander (1981) interior shear tail diffusivity [m^2 s^-1] (0.0 = pure Large et al., 1994 KPP)
TIDAL_E0_WM2: float = 3.5e-3        # Reference internal-tide energy flux over ridge slope (Simmons 2004) [W m^-2]
TIDAL_SLOPE_REF: float = 4.0e-3     # Reference topographic slope |grad H| for tidal drag [-]
TIDAL_ZETA_M: float = 500.0         # Vertical e-folding decay scale above seafloor [m]
TIDAL_KV_MAX: float = 5.0e-3        # Upper cap on abyssal topographic tidal diffusivity [m^2 s^-1]

KAPPA_V_BG: float = 1.5e-5          # Upper-ocean background diapycnal diffusivity [m^2 s^-1]
KAPPA_V_ABYSS: float = 3.0e-5       # Background abyssal floor (supplemented by tidal mixing) [m^2 s^-1]
KAPPA_V_CONV: float = 1.0           # Convective adjustment diffusivity when drho/dz < -tol [m^2 s^-1]
_DRHO_DZ_CONV_TOL: float = 2.0e-5   # Float32 roundoff tolerance (~1e-3 K / 10 m) preventing asymptotic -eps/61 locking of KAPPA_V_CONV [kg m^-4]
A_V_MOM: float = 1.0e-4             # Background interior vertical momentum viscosity [m^2 s^-1]
C_DRAG_BOT: float = 2.5e-3          # Quadratic bottom friction drag coefficient [-]
R_RAYLEIGH_OCN: float = 1.0 / (1800.0 * C.SECONDS_PER_DAY)  # Weak background drag [s^-1]
BETA_MUNK_OGCM: float = 2.28e-11    # Equatorial beta for scale-aware Munk viscosity [m^-1 s^-1]
C_SMAG_BIHARM_OGCM: float = 0.015   # Griffies & Hallberg (2000, Eq. 14) dynamic Smagorinsky biharmonic [-]
C_LEITH_BIHARM_OGCM: float = 0.035  # Fox-Kemper & Menemenlis (2008, Eq. 9) Modified Leith biharmonic [-]
NU4_MAX_CFL_OGCM: float = 0.00135   # Monotone 1-step contraction cap (569 * 0.00135 = 0.768 < 1.0) [-]

# Penetrative shortwave solar absorption (Paulson & Simpson, 1977, Jerlov Type I clear open ocean)
SW_PEN_R: float = 0.58              # Red/IR rapidly attenuated fraction [-]
SW_PEN_ZETA1_M: float = 0.35        # Attenuation depth of red/IR band [m]
SW_PEN_ZETA2_M: float = 23.0        # Attenuation depth of blue-green penetrating band [m]

# Dynamic sea-ice drift parameters (Hibler, 1979; Leppäranta, 2011)
SEAICE_WIND_FACTOR: float = 0.018   # Nansen wind-drift coupling factor (~1.8% of u_a / tau) [-]
SEAICE_TURN_DEG: float = 20.0       # Wind-to-ice Coriolis turning angle [deg]
SEAICE_H_RIDGE_M: float = 3.0       # Ridging resistance thickness scale [m]
SEAICE_U_MAX: float = 0.50          # Maximum sea-ice drift speed [m s^-1]
SEAICE_DIFF_H: float = 500.0        # Subgrid sea-ice lateral diffusivity [m^2 s^-1]


def build_ogcm_dz_levels(nz_ocn: int = 18, h_ml0: float = 50.0, max_depth: float = 5500.0) -> torch.Tensor:
    """Construct stretched z-level nominal thicknesses `[nz_ocn]` [m] starting at `h_ml0`."""
    if nz_ocn == len(OGCM_DEFAULT_DZ) and abs(h_ml0 - 50.0) < 1.0e-3 and max_depth >= 5500.0:
        return torch.tensor(OGCM_DEFAULT_DZ, dtype=torch.float32)
    nz = max(int(nz_ocn), 4)
    # Geometric stretch from h_ml0 to span max_depth
    r_lo, r_hi = 1.001, 2.0
    for _ in range(40):
        r_mid = 0.5 * (r_lo + r_hi)
        tot = h_ml0 * (r_mid ** nz - 1.0) / (r_mid - 1.0)
        if tot < max_depth:
            r_lo = r_mid
        else:
            r_hi = r_mid
    r = 0.5 * (r_lo + r_hi)
    dz = [h_ml0 * (r ** k) for k in range(nz)]
    dz[0] = float(h_ml0)
    return torch.tensor(dz, dtype=torch.float32)


def compute_seawater_density_anomaly(
    temp_k: torch.Tensor,
    sal_psu: torch.Tensor,
    depth_m: torch.Tensor,
) -> torch.Tensor:
    """Roquet et al. (2015, Table 1) simplified nonlinear TEOS-10 Boussinesq density anomaly [kg m^-3].

    Computes `rho' = rho(T, S, z) - rho_0` capturing:
    - Thermal expansion (`alpha_0`),
    - Nonlinear cabbeling (`alpha_T * dT^2`, crucial for polar dense-water formation),
    - Thermobaricity (`alpha_z * z * dT`, deep-water compressibility),
    - Haline contraction (`beta_0 * dS`) and thermohaline cross-term (`alpha_S * dT * dS`).
    """
    dt = temp_k - T_REF_EOS_K
    ds = sal_psu - S_REF_PSU
    alpha_eff = EOS_ALPHA0 + (EOS_ALPHA_T - EOS_ALPHA_T2 * dt) * dt + EOS_ALPHA_Z * depth_m + EOS_ALPHA_S * ds
    return C.RHO_SEAWATER * (-alpha_eff * dt + EOS_BETA0 * ds)


def compute_shortwave_transmission(z_m: torch.Tensor) -> torch.Tensor:
    """Paulson & Simpson (1977) Jerlov Type I downward shortwave transmission fraction `I(z) in [0, 1]`."""
    z_pos = torch.clamp(z_m, min=0.0)
    return SW_PEN_R * torch.exp(-z_pos / SW_PEN_ZETA1_M) + (1.0 - SW_PEN_R) * torch.exp(-z_pos / SW_PEN_ZETA2_M)


@dataclass
class OceanOGCMState:
    """3D SCVT Voronoi Boussinesq OGCM state (strictly conservative, zero Q-flux)."""

    nz_ocn: int                  # Number of z-levels (default 18)
    dz_nom: torch.Tensor         # Nominal layer thicknesses [N_zo] [m]
    z_c: torch.Tensor            # Nominal layer-center depths [N_zo] [m]
    z_w: torch.Tensor            # Nominal interface depths [N_zo+1] [m]
    h_c: torch.Tensor            # Wet partial-step cell thicknesses [N_zo, N_cells] [m] (0 on dry/land)
    h_e: torch.Tensor            # Wet edge thicknesses [N_zo, N_edges] [m]
    wet_c: torch.Tensor          # Boolean wet cell mask [N_zo, N_cells]
    wet_e: torch.Tensor          # Boolean wet edge mask [N_zo, N_edges]
    h_col: torch.Tensor          # Total wet water-column depth [N_cells] [m]
    h_col_e: torch.Tensor        # Total wet water-column depth on edges [N_edges] [m]
    k_bot: torch.Tensor          # Deepest wet layer index per cell [N_cells] (int64)

    # 3D Prognostic fields
    temp: torch.Tensor           # 3D potential temperature [N_zo, N_cells] [K]
    sal: torch.Tensor            # 3D practical salinity [N_zo, N_cells] [psu]
    u_edge: torch.Tensor         # 3D edge-normal velocity [N_zo, N_edges] [m s^-1]
    eta: torch.Tensor            # Free-surface height anomaly [N_cells] [m]
    u_baro: torch.Tensor         # Barotropic depth-mean normal velocity [N_edges] [m s^-1]

    # Diagnostics, topographic mixing geometry & Kahan float32 rounding compensation
    w_vel: torch.Tensor          # Vertical velocity at interfaces (positive upward) [N_zo+1, N_cells] [m s^-1]
    t_comp: torch.Tensor         # Kahan compensation for 3D temp [N_zo, N_cells] [K]
    s_comp: torch.Tensor         # Kahan compensation for 3D sal [N_zo, N_cells] [psu]
    m_seaice_prev: torch.Tensor  # Previous-step cell-mean sea-ice mass for brine/melt salt closure [N_cells] [kg m^-2]
    swe_seaice_prev: torch.Tensor | None = None  # Previous-step sea-ice snow SWE for melt/snowfall salt closure [N_cells] [kg m^-2]
    bathym_slope: torch.Tensor | None = None  # Bathymetric slope `|grad H|` for internal-tide mixing [N_cells] [-]
    h_bl: torch.Tensor | None = None          # Diagnosed KPP surface boundary-layer depth [N_cells] [m]
    kv_last: torch.Tensor | None = None       # Last diagnosed vertical tracer diffusivity [N_zo-1, N_cells] [m^2 s^-1]
    bgc: object | None = None                 # Optional FlexPFT OceanBGCState (when enable_ocean_bgc=True)
    seaice_evp: object | None = None          # SeaIceEVPState (when enable_seaice_evp_itd=True)
    eta_eustatic_m_t: torch.Tensor | None = None     # Global mean eustatic sea-level accumulator [1] [m]
    eta_eustatic_comp_t: torch.Tensor | None = None  # Kahan compensation for eustatic sea level [1] [m]
    rho_mean_init: float = 0.0                       # Initial global volume-weighted mean density [kg m^-3]
    sal_init: torch.Tensor | None = None             # Initial 3D salinity field [N_zo, N_cells] [psu] for thermosteric zostoga
    rho_anom_thermo_init_mean: float = 0.0           # Initial float64 volume-mean density anomaly [kg m^-3]
    grid_mode: str = "c"                             # Horizontal velocity grid mode: 'c' (default), 'b', or 'bc'
    u_vert_xyz: torch.Tensor | None = None           # Dual-vertex 3D tangent velocity [3, N_zo, N_verts] [m s^-1] ('b'/'bc')
    e_eddy: torch.Tensor | None = None               # Prognostic subgrid mesoscale eddy kinetic energy [N_cells] [m^2 s^-2]


def _compute_bathymetric_slope(h_col: torch.Tensor, wet_c0: torch.Tensor, mesh: SCVTMesh) -> torch.Tensor:
    """Compute isotropic Voronoi bathymetric slope `|grad H|` [N_cells] for Simmons (2004) tidal mixing."""
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    ocn_e = (wet_c0[c0] & wet_c0[c1]).to(h_col.dtype)
    dh_dx = ((h_col[c1] - h_col[c0]) / mesh.dc_edge) * ocn_e  # [n_edges]
    # Voronoi cell isotropic gradient norm^2: sum_{e in i} (0.5 * dc_e * dv_e / A_i) * (dh/dx_e)^2
    w_e = 0.5 * mesh.dc_edge * mesh.dv_edge
    active_c = (mesh.edge_sign_on_cell != 0.0).to(h_col.dtype)
    eoc = mesh.edges_on_cell
    grad2 = ((w_e * dh_dx * dh_dx)[eoc] * active_c).sum(dim=-1) / mesh.area_cell
    return torch.sqrt(torch.clamp(grad2, min=0.0)) * wet_c0.to(h_col.dtype)


def init_ogcm_state(
    sfc: SurfaceState,
    mesh: SCVTMesh,
    nz_ocn: int = 18,
    t_abyss_k: float = 274.5,
    grid_mode: str = "c",
    steric_balance_eta: bool = True,
) -> OceanOGCMState:
    """Initialize 3D SCVT OGCM from `Earth2014 BED2014` bathymetry and analytic thermocline/halocline."""
    dev = sfc.t_ocean_ml.device
    dtype = sfc.t_ocean_ml.dtype
    nc = mesh.n_cells
    ne = mesh.n_edges

    h_ml0 = float(sfc.h_ocean_ml[sfc.surf_type == SURF_OCEAN].mean().item()) if bool((sfc.surf_type == SURF_OCEAN).any()) else 50.0
    dz_nom = build_ogcm_dz_levels(nz_ocn=nz_ocn, h_ml0=h_ml0, max_depth=5500.0).to(device=dev, dtype=dtype)
    nzo = dz_nom.shape[0]
    z_w = torch.zeros(nzo + 1, device=dev, dtype=dtype)
    z_w[1:] = torch.cumsum(dz_nom, dim=0)
    z_c = 0.5 * (z_w[:-1] + z_w[1:])

    is_ocean = sfc.surf_type == SURF_OCEAN
    max_depth = float(z_w[-1].item())
    if mesh.z_bed is not None:
        # Earth2014 BED2014 bathymetry: negative values over ocean -> positive depth
        depth_raw = torch.clamp(-mesh.z_bed.to(device=dev, dtype=dtype), min=h_ml0, max=max_depth)
    else:
        depth_raw = torch.full((nc,), min(4000.0, max_depth), device=dev, dtype=dtype)
    h_target = torch.where(is_ocean, depth_raw, torch.zeros_like(depth_raw))

    # Build partial-step wet cell thicknesses h_c[nzo, nc]
    h_c = torch.zeros((nzo, nc), device=dev, dtype=dtype)
    for k in range(nzo):
        top_k = z_w[k]
        dz_k = dz_nom[k]
        if k == 0:
            hk = torch.where(is_ocean, torch.full_like(h_target, float(dz_k.item())), torch.zeros_like(h_target))
        else:
            dz_f = float(dz_k.item())
            rem = torch.clamp(h_target - top_k, min=0.0, max=dz_f)
            # Enforce minimum partial step (35% of nominal dz, capped at 20 m) to prevent
            # vanishing bottom slivers while keeping thin upper-ocean levels (< 20 m) wet.
            min_partial = min(20.0, 0.35 * dz_f)
            hk = torch.where(rem >= min_partial, rem, torch.zeros_like(rem))
        h_c[k] = hk

    # Enforce strict monotonic vertical wetting (a wet layer can never sit beneath a dry layer)
    for k in range(1, nzo):
        h_c[k] = torch.where(h_c[k - 1] > 0.0, h_c[k], torch.zeros_like(h_c[k]))

    wet_c = h_c > 0.0
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    wet_e = wet_c[:, c0] & wet_c[:, c1]
    h_e = torch.where(wet_e, torch.minimum(h_c[:, c0], h_c[:, c1]), torch.zeros((nzo, ne), device=dev, dtype=dtype))
    h_col = h_c.sum(dim=0)
    h_col_e = h_e.sum(dim=0)

    # Deepest wet layer index per cell
    k_idx = torch.arange(nzo, device=dev).unsqueeze(1).expand(nzo, nc)
    k_bot = torch.where(wet_c, k_idx, torch.zeros_like(k_idx)).max(dim=0).values

    # AOBA Formulation Eq. (9.3c): two-scale ventilated-pycnocline + intermediate-water profile
    # without an f=0 equatorial bulge, paired with polar halocline and Boussinesq steric free surface.
    lat_c = mesh.lat_cell.to(device=dev, dtype=dtype)
    cos2_lat = torch.cos(lat_c) ** 2
    sin2_lat = torch.sin(lat_c) ** 2
    sin6_lat = sin2_lat * sin2_lat * sin2_lat
    sin8_lat = (sin2_lat * sin2_lat) * (sin2_lat * sin2_lat)
    d1_therm = 185.0 + 420.0 * sin2_lat * cos2_lat
    d2_therm = 300.0 + 850.0 * cos2_lat
    sst = sfc.t_ocean_ml.clone()
    z_rel = torch.clamp(z_c.unsqueeze(1) - z_c[0], min=0.0)
    decay = 0.75 * torch.exp(-torch.pow(z_rel / d1_therm.unsqueeze(0), 1.35)) + 0.25 * torch.exp(
        -z_rel / d2_therm.unsqueeze(0)
    )
    t_prof = torch.clamp(t_abyss_k + (sst.unsqueeze(0) - t_abyss_k) * decay, min=C.T_FREEZE_OCEAN)
    t_prof[0] = sst
    t_init = torch.where(wet_c, t_prof, torch.full_like(t_prof, t_abyss_k))

    sst_span = (
        float((sst[is_ocean].max() - sst[is_ocean].min()).item())
        if bool(is_ocean.any())
        else 0.0
    )
    subtrop_amp = 0.25 * min(max(sst_span / 20.0, 0.0), 1.0)
    sin2_lat_2x = torch.sin(2.0 * lat_c) ** 2
    ds_lat = torch.where(lat_c >= 0.0, 2.0 * sin8_lat, 1.60 * sin6_lat)
    sal_raw = (
        S_REF_PSU
        + subtrop_amp * sin2_lat_2x.unsqueeze(0) * torch.exp(-z_rel / 350.0)
        - ds_lat.unsqueeze(0) * torch.exp(-z_rel / 200.0)
    )
    vol_init = h_c * mesh.area_cell.to(device=dev, dtype=dtype).unsqueeze(0)
    v_sum = torch.clamp(vol_init.sum(), min=1.0)
    sal_shift = S_REF_PSU - (vol_init * sal_raw).sum() / v_sum
    s_prof = sal_raw + sal_shift
    sal_init = torch.where(wet_c, s_prof, torch.full_like(s_prof, S_REF_PSU))

    if steric_balance_eta and sst_span > 1.0e-3:
        z_ref_m = 2000.0
        w_ref64 = torch.clamp(
            (z_ref_m - z_w[:-1].detach().cpu().to(torch.float64))
            / torch.clamp(dz_nom.detach().cpu().to(torch.float64), min=1.0e-6),
            0.0,
            1.0,
        )
        rho_prof_64 = compute_seawater_density_anomaly(
            t_prof.detach().cpu().to(torch.float64),
            s_prof.detach().cpu().to(torch.float64),
            z_c.detach().cpu().to(torch.float64).unsqueeze(1),
        )
        dz_ref_64 = (w_ref64 * dz_nom.detach().cpu().to(torch.float64)).unsqueeze(1)
        eta_raw_64 = -(rho_prof_64 * dz_ref_64).sum(dim=0) / float(C.RHO_SEAWATER)
        ocn_cpu = is_ocean.detach().cpu()
        area_ocn_64 = mesh.area_cell.detach().cpu().to(torch.float64) * ocn_cpu.to(torch.float64)
        eta_mean_64 = (eta_raw_64 * area_ocn_64).sum() / torch.clamp(area_ocn_64.sum(), min=1.0)
        eta_bal_64 = torch.where(
            ocn_cpu,
            torch.clamp(eta_raw_64 - eta_mean_64, -3.0, 3.0),
            torch.zeros_like(eta_raw_64),
        )
        eta_init = eta_bal_64.to(device=dev, dtype=dtype)
    else:
        eta_init = torch.zeros(nc, device=dev, dtype=dtype)
    bathym_slope = _compute_bathymetric_slope(h_col, wet_c[0], mesh)
    # Evaluate initial volume-mean density anomaly in float64 on CPU to avoid float32 ULP bias
    vol_c64 = vol_init.detach().cpu().to(torch.float64) * wet_c.detach().cpu().to(torch.float64)
    v_sum64 = max(float(vol_c64.sum().item()), 1.0)
    rho_anom_64 = compute_seawater_density_anomaly(
        t_init.detach().cpu().to(torch.float64),
        sal_init.detach().cpu().to(torch.float64),
        z_c.detach().cpu().to(torch.float64).unsqueeze(1),
    )
    rho_anom_thermo_init_mean = float((vol_c64 * rho_anom_64).sum().item()) / v_sum64
    rho_mean_init = float(C.RHO_SEAWATER) + rho_anom_thermo_init_mean

    # Initialize prognostic subgrid mesoscale eddy energy to thermal-wind equilibrium (E_eddy / E_eq == 1.0)
    rho_anom_init = compute_seawater_density_anomaly(t_init, sal_init, z_c.unsqueeze(1))
    e_eddy_init = diagnose_equilibrium_eddy_energy(
        rho_anom_init, z_c, h_c, wet_c.to(dtype), wet_e.to(dtype), mesh,
    )

    return OceanOGCMState(
        nz_ocn=nzo,
        dz_nom=dz_nom,
        z_c=z_c,
        z_w=z_w,
        h_c=h_c,
        h_e=h_e,
        wet_c=wet_c,
        wet_e=wet_e,
        h_col=h_col,
        h_col_e=h_col_e,
        k_bot=k_bot,
        temp=t_init,
        sal=sal_init,
        u_edge=torch.zeros((nzo, ne), device=dev, dtype=dtype),
        eta=eta_init,
        u_baro=torch.zeros(ne, device=dev, dtype=dtype),
        w_vel=torch.zeros((nzo + 1, nc), device=dev, dtype=dtype),
        t_comp=torch.zeros((nzo, nc), device=dev, dtype=dtype),
        s_comp=torch.zeros((nzo, nc), device=dev, dtype=dtype),
        m_seaice_prev=sfc.m_seaice.clone(),
        swe_seaice_prev=sfc.swe_seaice.clone(),
        bathym_slope=bathym_slope,
        h_bl=torch.where(is_ocean, h_c[0], torch.zeros(nc, device=dev, dtype=dtype)),
        kv_last=torch.zeros((nzo - 1, nc), device=dev, dtype=dtype),
        eta_eustatic_m_t=torch.zeros((1,), device=dev, dtype=dtype),
        eta_eustatic_comp_t=torch.zeros((1,), device=dev, dtype=dtype),
        rho_mean_init=rho_mean_init,
        sal_init=sal_init.clone(),
        rho_anom_thermo_init_mean=rho_anom_thermo_init_mean,
        grid_mode=normalize_ocean_grid_mode(grid_mode),
        u_vert_xyz=(
            torch.zeros((3, nzo, int(mesh.n_verts)), device=dev, dtype=dtype)
            if normalize_ocean_grid_mode(grid_mode) in ("b", "bc")
            else None
        ),
        e_eddy=e_eddy_init,
    )


def _ogcm_seaice_drift_core(
    m_seaice: torch.Tensor,
    swe_seaice: torch.Tensor,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    u_ocn_e: torch.Tensor,
    is_ocean: torch.Tensor,
    is_ocn_f: torch.Tensor,
    mask_e: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    f_cell: torch.Tensor,
    east_normal_edge: torch.Tensor,
    north_normal_edge: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    u_cap: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor conservative Voronoi sea-ice free-drift + plastic ridging step (CUDA-compilable)."""
    tx_i = -tau_x_sfc
    ty_i = -tau_y_sfc
    tau_mag = torch.sqrt(tx_i * tx_i + ty_i * ty_i + 1.0e-12)
    u_scale = torch.sqrt(tau_mag / max(float(C.RHO_SEAWATER) * 5.5e-3, 0.1))
    ux_w = (tx_i / tau_mag) * u_scale
    uy_w = (ty_i / tau_mag) * u_scale

    theta_rad = math.radians(SEAICE_TURN_DEG)
    sin_t = math.sin(theta_rad) * torch.sign(f_cell)
    cos_t = math.cos(theta_rad)
    ux_drift = ux_w * cos_t + uy_w * sin_t
    uy_drift = -ux_w * sin_t + uy_w * cos_t

    ux_e = 0.5 * (ux_drift[c0] + ux_drift[c1])
    uy_e = 0.5 * (uy_drift[c0] + uy_drift[c1])
    u_wind_n = ux_e * east_normal_edge + uy_e * north_normal_edge
    u_ice_raw = (u_ocn_e + u_wind_n) * mask_e

    h_ice_c = m_seaice / C.RHO_SEAICE
    h_dst = torch.where(u_ice_raw >= 0.0, h_ice_c[c1], h_ice_c[c0])
    ridge_fac = 1.0 / (1.0 + (h_dst / SEAICE_H_RIDGE_M) ** 2)
    u_ice = torch.clamp(u_ice_raw * ridge_fac, -u_cap, u_cap) * mask_e

    m_i = torch.clamp(m_seaice, min=0.0)
    s_i = torch.clamp(swe_seaice, min=0.0)
    u_pos = torch.clamp(u_ice, min=0.0)
    u_neg = torch.clamp(u_ice, max=0.0)
    f_m_tot = u_pos * m_i[c0] + u_neg * m_i[c1] - SEAICE_DIFF_H * ((m_i[c1] - m_i[c0]) * inv_dc_edge) * mask_e
    f_s_tot = u_pos * s_i[c0] + u_neg * s_i[c1] - SEAICE_DIFF_H * ((s_i[c1] - s_i[c0]) * inv_dc_edge) * mask_e

    dm = -dt * (f_m_tot[eoc] * div_w).sum(dim=-1) * is_ocn_f
    ds = -dt * (f_s_tot[eoc] * div_w).sum(dim=-1) * is_ocn_f

    m_new = torch.where(is_ocean, torch.clamp(m_i + dm, min=0.0), m_seaice)
    s_new = torch.where(is_ocean, torch.clamp(s_i + ds, min=0.0), swe_seaice)
    return m_new, s_new


def step_seaice_drift_voronoi(
    sfc: SurfaceState,
    mesh: SCVTMesh,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    u_ocn_e: torch.Tensor,
    dt: float,
    cache: dict | None = None,
) -> None:
    """Conservatively advect `sfc.m_seaice` & `sfc.swe_seaice` across wet ocean Voronoi edges.

    Uses wind + Layer-0 ocean free-drift with Coriolis turning (Hibler, 1979; Leppäranta, 2011)
    and plastic ridging resistance above `SEAICE_H_RIDGE_M` to prevent coastal pile-up.
    """
    is_ocean = sfc.surf_type == SURF_OCEAN
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    dtype = sfc.m_seaice.dtype
    if cache is not None:
        is_ocn_f = cache["is_ocn_f"]
        mask_e = cache["ocn_e0f"]
        div_w = cache["div_w"]
        inv_dc_edge = cache["inv_dc_edge"]
    else:
        is_ocn_f = is_ocean.to(dtype)
        mask_e = (is_ocean[c0] & is_ocean[c1]).to(dtype)
        div_w = (mesh.edge_sign_on_cell.to(dtype) * mesh.dv_edge[mesh.edges_on_cell].to(dtype)) / mesh.area_cell.unsqueeze(-1)
        inv_dc_edge = 1.0 / mesh.dc_edge

    dc_min = getattr(mesh, "_dc_edge_min_m", None)
    if dc_min is None:
        dc_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dc_min)
    u_cap = min(SEAICE_U_MAX, 0.25 * dc_min / max(dt, 1.0))

    drift_fn = maybe_cuda_compile(_ogcm_seaice_drift_core, device=sfc.m_seaice.device)
    sfc.m_seaice, sfc.swe_seaice = drift_fn(
        sfc.m_seaice, sfc.swe_seaice, tau_x_sfc, tau_y_sfc, u_ocn_e,
        is_ocean, is_ocn_f, mask_e, c0, c1, mesh.edges_on_cell, div_w,
        mesh.f_cell, mesh.east_normal_edge, mesh.north_normal_edge, inv_dc_edge,
        u_cap, dt,
    )


def _get_ogcm_static_cache(ogcm: OceanOGCMState, mesh: SCVTMesh, is_ocean: torch.Tensor) -> dict:
    """Lazily precompute static bathymetry, mask, tidal-base, and Jerlov-SW arrays on device."""
    cache = getattr(ogcm, "_static_cache", None)
    dev = ogcm.temp.device
    dtype = ogcm.temp.dtype
    if (
        cache is not None
        and cache.get("device") == dev
        and cache.get("dtype") == dtype
        and cache.get("bathym_slope_id") == id(ogcm.bathym_slope)
    ):
        return cache

    nzo = ogcm.nz_ocn
    nc = mesh.n_cells
    wet_c = ogcm.wet_c
    wet_e = ogcm.wet_e
    wet_cf = wet_c.to(dtype)
    wet_ef = wet_e.to(dtype)
    h_c_safe = torch.clamp(ogcm.h_c, min=1.0)
    h_e_safe = torch.clamp(ogcm.h_e, min=1.0)
    wet_int_c = wet_c[:-1] & wet_c[1:]
    wet_int_e = wet_e[:-1] & wet_e[1:]
    wet_int_cf = wet_int_c.to(dtype)
    wet_int_ef = wet_int_e.to(dtype)
    dz_c_int = 0.5 * (h_c_safe[:-1] + h_c_safe[1:])
    dz_int_e = 0.5 * (h_e_safe[:-1] + h_e_safe[1:])
    h_col_safe = torch.clamp(ogcm.h_col, min=1.0)
    h_col_e_safe = torch.clamp(ogcm.h_col_e, min=1.0)
    ocn_e0f = wet_e[0].to(dtype)
    is_ocn_f = is_ocean.to(dtype)

    # Deepest wet edge layer mask (vectorized, no per-step loop)
    is_bot_e = torch.zeros_like(wet_e)
    if nzo > 1:
        is_bot_e[:-1] = wet_e[:-1] & (~wet_e[1:])
    is_bot_e[-1] = wet_e[-1]

    # Static Jerlov Type I subsurface absorption fractions & bottom cell mask
    is_deepest_c = torch.zeros_like(wet_c)
    if nzo > 1:
        is_deepest_c[:-1] = wet_c[:-1] & (~wet_c[1:])
    is_deepest_c[-1] = wet_c[-1]
    frac_sub = torch.zeros((nzo, nc), device=dev, dtype=dtype)
    if nzo >= 2:
        trans_w = compute_shortwave_transmission(ogcm.z_w)
        d_trans = trans_w[:-1] - trans_w[1:]
        f_raw = torch.where(is_deepest_c, trans_w[:-1].unsqueeze(1), d_trans.unsqueeze(1))
        frac_sub[1:] = torch.where(wet_c[1:], f_raw[1:], torch.zeros_like(f_raw[1:]))
    frac_out_0 = frac_sub[1:].sum(dim=0)

    # Static upper-40m coastal river/calving plume distribution weights
    z_bot_c = torch.cumsum(h_c_safe, dim=0)
    z_top_c = z_bot_c - h_c_safe
    ov_riv = torch.clamp(torch.clamp(z_bot_c, max=40.0) - z_top_c, min=0.0) * wet_cf
    ov_r_sum = ov_riv.sum(dim=0, keepdim=True)
    w_riv_c = torch.where(ov_r_sum > 1.0e-6, ov_riv / torch.clamp(ov_r_sum, min=1.0e-6), torch.zeros_like(ov_riv))
    w_riv_c[0] = torch.where(ov_r_sum[0] <= 1.0e-6, wet_cf[0], w_riv_c[0])

    # Static Bryan-Lewis background diffusivity & Simmons (2004) tidal energy numerator
    z_int_m = ogcm.z_w[1:-1].unsqueeze(1)
    kv_bg = KAPPA_V_BG + 0.5 * (KAPPA_V_ABYSS - KAPPA_V_BG) * (1.0 + torch.tanh((z_int_m - 2000.0) / 800.0))

    slope_b = ogcm.bathym_slope
    if slope_b is None:
        slope_b = _compute_bathymetric_slope(ogcm.h_col, wet_c[0], mesh)
        ogcm.bathym_slope = slope_b
    # Combine resolved bathymetric slope with subgrid roughness sigma_topo (St. Laurent et al., 2002)
    # and taper on shallow shelves (H < 300 m) to prevent excessive coastal/mid-depth diapycnal cooling.
    rough_fac = 1.0 + 0.5 * torch.clamp(mesh.sigma_topo.to(dtype) / 250.0, 0.0, 4.0)
    shelf_taper = torch.clamp((ogcm.h_col - 80.0) / 220.0, 0.05, 1.0)
    e_tide = TIDAL_E0_WM2 * (torch.clamp(slope_b / TIDAL_SLOPE_REF, 0.0, 4.0) ** 2) * rough_fac * shelf_taper
    hab = torch.clamp(ogcm.h_col.unsqueeze(0) - z_int_m, min=0.0)
    norm_f = TIDAL_ZETA_M * torch.clamp(1.0 - torch.exp(-ogcm.h_col.unsqueeze(0) / TIDAL_ZETA_M), min=1.0e-2)
    f_z_tide = torch.exp(-hab / TIDAL_ZETA_M) / norm_f
    kv_tide_num = (0.0667 * e_tide.unsqueeze(0) * f_z_tide) / C.RHO_SEAWATER

    # Hallberg (2013, Ocean Modelling, 72, 92-103) resolution-aware GM scale factor on edges:
    # R_GM = 1 / (1 + (L_d / dx)^2) using depth- and Coriolis-modulated 1st-baroclinic wave speed c1
    # plus shallow continental-shelf taper so coastal Ekman upwelling is preserved on shelves < 250 m.
    f_edge = 0.5 * (mesh.f_cell[mesh.cells_on_edge[:, 0]] + mesh.f_cell[mesh.cells_on_edge[:, 1]]).to(dtype)
    beta_e = (2.0 * C.OMEGA_EARTH / C.EARTH_RADIUS)
    c1_bc_e = (
        2.2
        * torch.sqrt(torch.clamp(h_col_e_safe / 1500.0, min=0.01, max=1.0))
        * (0.60 + 0.40 / (1.0 + (torch.abs(f_edge) / 8.0e-5) ** 2))
    )
    f_eff_ld = torch.maximum(torch.abs(f_edge), torch.sqrt(2.0 * beta_e * c1_bc_e))
    ld_edge = c1_bc_e / torch.clamp(f_eff_ld, min=1.0e-6)
    shelf_gm_taper = torch.clamp((h_col_e_safe - 50.0) / 200.0, min=0.10, max=1.0)
    gm_scale_static_e = ((1.0 / (1.0 + (ld_edge / torch.clamp(mesh.dc_edge.to(dtype), min=1.0e3)) ** 2)) * shelf_gm_taper).contiguous()
    gm_scale_e = gm_scale_static_e.clone()
    lat_edge = 0.5 * (mesh.lat_cell[mesh.cells_on_edge[:, 0]] + mesh.lat_cell[mesh.cells_on_edge[:, 1]]).to(dtype)
    gm_cw_e = (beta_e * torch.clamp(torch.cos(lat_edge), min=0.0) * (ld_edge * ld_edge)).contiguous()
    # Fox-Kemper et al. (2008, 2011) submesoscale scaling smoothly vanishing at f -> 0 on the equator:
    # L_f = clamp(0.25 / max(|f|, 1e-6), 1000, 15000), Coriolis factor |f| / (f^2 + tau^-2).
    tau_sub_inv = 1.0 / (5.0 * C.SECONDS_PER_DAY)
    f_abs_e = torch.abs(f_edge)
    lf_e = torch.clamp(0.25 / torch.clamp(f_abs_e, min=1.0e-6), min=1000.0, max=15000.0)
    fk_coriolis_e = f_abs_e / (f_edge * f_edge + tau_sub_inv * tau_sub_inv)
    fk_coef_e = 0.06 * torch.clamp(mesh.dc_edge.to(dtype) / lf_e, min=1.0, max=8.0) * fk_coriolis_e

    # Static Voronoi Redi & C-grid metric weights built in CPU float64 to avoid double-rounding in float32
    dc64 = mesh.dc_edge.detach().cpu().to(torch.float64)
    dv64 = mesh.dv_edge.detach().cpu().to(torch.float64)
    ac64 = mesh.area_cell.detach().cpu().to(torch.float64)
    av64 = mesh.area_vert.detach().cpu().to(torch.float64)
    eoc64 = mesh.edges_on_cell.detach().cpu()
    eov64 = mesh.edges_on_vert.detach().cpu()
    esgn_c64 = mesh.edge_sign_on_cell.detach().cpu().to(torch.float64)
    esgn_v64 = mesh.edge_sign_on_vert.detach().cpu().to(torch.float64)
    w_vor_edge = (0.5 * dc64 * dv64).to(device=dev, dtype=dtype)
    active_eoc = (esgn_c64 != 0.0).to(device=dev, dtype=dtype)
    inv_ac64 = 1.0 / ac64
    inv_area_c = inv_ac64.to(device=dev, dtype=dtype)
    active_w_c = ((esgn_c64 != 0.0).to(torch.float64) * inv_ac64.unsqueeze(-1)).to(device=dev, dtype=dtype).contiguous()
    div_w = (esgn_c64 * dv64[eoc64] * inv_ac64.unsqueeze(-1)).to(device=dev, dtype=dtype)
    vort_w = (esgn_v64 * dc64[eov64] / av64.unsqueeze(-1)).to(device=dev, dtype=dtype)
    inv_dc_edge = (1.0 / dc64).to(device=dev, dtype=dtype)
    h_max = float(ogcm.h_col.max().item()) if bool(is_ocean.any()) else 100.0
    f_abs = torch.clamp(torch.abs(mesh.f_cell.to(dtype)), min=1.0e-5)
    h_col_kpp = torch.clamp(ogcm.h_col, min=50.0, max=500.0)
    if getattr(ogcm, "z_w", None) is not None and len(ogcm.z_w) > 1:
        z_bot_epc = ogcm.z_w[1:].detach().cpu().abs()
    else:
        z_bot_epc = torch.cumsum(h_c_safe.max(dim=1).values.detach().cpu(), dim=0)
    k_epc100 = int(torch.argmin((z_bot_epc - 100.0).abs()).item())

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    eoc = mesh.edges_on_cell
    c0_i32 = c0.to(torch.int32).contiguous()
    c1_i32 = c1.to(torch.int32).contiguous()
    eoc_i32 = eoc.to(torch.int32).contiguous()
    area_c_f = mesh.area_cell.to(device=dev, dtype=dtype).contiguous()
    a_edge_pl = (0.10 * torch.minimum(area_c_f[c0], area_c_f[c1]) * wet_ef[0]).contiguous()
    a_mean_sc = torch.clamp(area_c_f.mean(), min=1.0)
    a_wet_norm = ((area_c_f / a_mean_sc) * is_ocn_f).contiguous()
    a_wet_norm_sum = torch.clamp(a_wet_norm.sum(), min=1.0e-12)
    if dev.type != "mps":
        a_w64 = a_wet_norm.to(torch.float64)
        a_w64_sum = torch.clamp(a_w64.sum(), min=1.0e-12)
    else:
        a_w64 = None
        a_w64_sum = None

    cache = {
        "device": dev,
        "dtype": dtype,
        "bathym_slope_id": id(ogcm.bathym_slope),
        "is_ocean": is_ocean.contiguous(),
        "wet_cf": wet_cf,
        "wet_ef": wet_ef,
        "h_c_safe": h_c_safe,
        "h_e_safe": h_e_safe,
        "wet_int_c": wet_int_c,
        "wet_int_e": wet_int_e,
        "wet_int_cf": wet_int_cf,
        "wet_int_ef": wet_int_ef,
        "dz_c_int": dz_c_int,
        "dz_int_e": dz_int_e,
        "h_col_safe": h_col_safe,
        "h_col_e_safe": h_col_e_safe,
        "ocn_e0f": ocn_e0f,
        "is_ocn_f": is_ocn_f,
        "is_bot_e": is_bot_e,
        "is_deepest_c": is_deepest_c,
        "w_riv_c": w_riv_c,
        "frac_sub": frac_sub,
        "frac_out_0": frac_out_0,
        "kv_bg": kv_bg,
        "kv_tide_num": kv_tide_num,
        "gm_scale_static_e": gm_scale_static_e,
        "gm_scale_e": gm_scale_e,
        "gm_cw_e": gm_cw_e,
        "fk_coef_e": fk_coef_e,
        "w_vor_edge": w_vor_edge,
        "active_eoc": active_eoc,
        "inv_area_c": inv_area_c,
        "active_w_c": active_w_c,
        "div_w": div_w,
        "vort_w": vort_w,
        "h_max": h_max,
        "f_abs": f_abs,
        "h_col_kpp": h_col_kpp,
        "inv_dc_edge": inv_dc_edge,
        "k_epc100": k_epc100,
        "c0_i32": c0_i32,
        "c1_i32": c1_i32,
        "eoc_i32": eoc_i32,
        "area_c_f": area_c_f,
        "a_edge_pl": a_edge_pl,
        "a_wet_norm": a_wet_norm,
        "a_wet_norm_sum": a_wet_norm_sum,
        "a_w64": a_w64,
        "a_w64_sum": a_w64_sum,
    }
    setattr(ogcm, "_static_cache", cache)
    return cache


def _ogcm_kpp_mixing_core(
    T: torch.Tensor,
    S: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    u_star_o: torch.Tensor,
    b0_sfc: torch.Tensor,
    wt_sfc: torch.Tensor,
    ws_sfc: torch.Tensor,
    wet_c: torch.Tensor,
    wet_int_c: torch.Tensor,
    wet_int_cf: torch.Tensor,
    h_c: torch.Tensor,
    dz_c_int: torch.Tensor,
    z_c_2d: torch.Tensor,
    z_int_m: torch.Tensor,
    is_ocn_f: torch.Tensor,
    h_col_kpp: torch.Tensor,
    h_col_safe: torch.Tensor,
    f_abs: torch.Tensor,
    kv_bg: torch.Tensor,
    kv_tide_num: torch.Tensor,
    s2_edge_c: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor KPP boundary layer, shear, tidal, and convective diffusivity diagnosis (CUDA-compilable)."""
    dtype = T.dtype
    # Evaluate vertical static stability using local potential density at each interface midpoint
    # z_mid = 0.5 * (z_k + z_{k+1}) (McDougall, 1987; Roquet et al., 2015, Eq. 5) so thermobaric
    # compressibility (-rho_0 * alpha_z * z * dT) never biases drho/dz in warm tropical or cold polar water.
    z_mid_2d = 0.5 * (z_c_2d[:-1] + z_c_2d[1:])
    rho_top_mid = compute_seawater_density_anomaly(T[:-1], S[:-1], z_mid_2d)
    rho_bot_mid = compute_seawater_density_anomaly(T[1:], S[1:], z_mid_2d)
    drho_dz = ((rho_bot_mid - rho_top_mid) / dz_c_int) * wet_int_cf
    n2_int = (C.GRAVITY / C.RHO_SEAWATER) * torch.clamp(drho_dz, min=0.0)
    du_dz = (u_cell[1:] - u_cell[:-1]) / dz_c_int
    dv_dz = (v_cell[1:] - v_cell[:-1]) / dz_c_int
    s2_cell = (du_dz * du_dz + dv_dz * dv_dz) * wet_int_cf
    s2_int = torch.maximum(s2_edge_c * wet_int_cf, s2_cell) if s2_edge_c is not None else s2_cell

    # KPP bulk buoyancy difference uses surface-referenced potential density at z_c[0] (Large et al., 1994, Eq. 21)
    rho_sfc_ref = compute_seawater_density_anomaly(T, S, z_c_2d[0:1])
    db_k = (C.GRAVITY / C.RHO_SEAWATER) * (rho_sfc_ref - rho_sfc_ref[0:1])
    dv_edge_step = torch.sqrt(torch.clamp(s2_int, min=0.0)) * dz_c_int
    dv_edge_acc = torch.cat([torch.zeros_like(u_cell[0:1]), torch.cumsum(dv_edge_step, dim=0)], dim=0)
    dv2_k = torch.maximum(
        (u_cell - u_cell[0:1]) ** 2 + (v_cell - v_cell[0:1]) ** 2,
        0.5 * dv_edge_acc * dv_edge_acc,
    )
    n2_cell = torch.cat([n2_int[0:1], 0.5 * (n2_int[:-1] + n2_int[1:]), n2_int[-1:]], dim=0)
    w_star_k = torch.pow(torch.clamp(-b0_sfc, min=0.0).unsqueeze(0) * z_c_2d, 1.0 / 3.0)
    w_s0_k = C.VON_KARMAN * torch.pow(u_star_o.unsqueeze(0) ** 3 + 2.0 * (w_star_k ** 3) + 1.0e-12, 1.0 / 3.0)
    # Large et al. (1994, Eq. 23) unresolved turbulent shear (u_star_o already includes langmuir_fac)
    vt2_k = (
        2.1 * torch.sqrt(torch.clamp(n2_cell, min=0.0)) * z_c_2d * w_s0_k
        + 14.0 * (u_star_o * u_star_o).unsqueeze(0)
    )
    ri_b = (db_k * z_c_2d) / (dv2_k + vt2_k + 1.0e-6)

    in_bl = wet_c & ((ri_b < KPP_RI_CRIT) | (db_k <= 0.0))
    in_bl_contig = torch.cumprod(in_bl.to(torch.int32), dim=0)
    in_bl_contig = torch.cat([wet_c[0:1].to(torch.int32), in_bl_contig[1:]], dim=0)
    h_bl_sum = (h_c * in_bl_contig.to(dtype)).sum(dim=0)
    is_cross = wet_c[1:] & (in_bl_contig[:-1] > 0) & (in_bl_contig[1:] == 0)
    frac_cross = torch.clamp((KPP_RI_CRIT - ri_b[:-1]) / torch.clamp(ri_b[1:] - ri_b[:-1], min=1.0e-6), 0.0, 1.0)
    z_cross_m = z_c_2d[:-1] + frac_cross * dz_c_int
    has_cross = is_cross.any(dim=0)
    h_bl_interp = torch.maximum((z_cross_m * is_cross.to(dtype)).sum(dim=0), h_c[0])
    h_bl_ri = torch.where(has_cross, h_bl_interp, h_bl_sum)

    # Large et al. (1994) & Danabasoglu et al. (2006) KPP boundary layer:
    # cap stabilizing h_bl by Ekman depth h_ek guarded by density-threshold MLD (delta_sigma = 0.03 kg m^-3)
    # and maintain a wind-driven Ekman/wave mixing floor above h_c[0] to prevent a 10 m surface thermal trap.
    in_mld03 = wet_c & (db_k <= (C.GRAVITY / C.RHO_SEAWATER) * 0.03)
    in_mld03_contig = torch.cumprod(in_mld03.to(torch.int32), dim=0)
    in_mld03_contig = torch.cat([wet_c[0:1].to(torch.int32), in_mld03_contig[1:]], dim=0)
    h_mld_003 = (h_c * in_mld03_contig.to(dtype)).sum(dim=0)
    h_ek = torch.maximum(0.7 * u_star_o / f_abs, h_mld_003)
    h_bl = torch.where(b0_sfc > 1.0e-11, torch.minimum(h_bl_ri, torch.maximum(h_ek, h_c[0])), h_bl_ri)
    zeta_10 = torch.clamp(
        (5.0 * h_c[0] * C.VON_KARMAN * torch.clamp(b0_sfc, min=0.0)) / (u_star_o ** 3 + 1.0e-12),
        0.0,
        6.0,
    )
    has_wind = (u_star_o > 1.5e-3).to(dtype)
    n2_top = n2_int[1] if int(n2_int.shape[0]) >= 2 else (n2_int[0] if int(n2_int.shape[0]) == 1 else torch.zeros_like(u_star_o))
    strat_damp = torch.rsqrt(1.0 + 400.0 * torch.clamp(n2_top, min=0.0))
    h_wind_floor = h_c[0] + has_wind * torch.clamp(
        (0.50 * u_star_o / torch.clamp(f_abs, min=2.5e-5)) * torch.rsqrt(1.0 + 1.5 * zeta_10) * strat_damp,
        min=0.0,
        max=15.0,
    )
    h_bl = torch.clamp(torch.maximum(h_bl, h_wind_floor), min=h_c[0], max=h_col_safe) * is_ocn_f

    sigma = z_int_m / torch.clamp(h_bl.unsqueeze(0), min=1.0)
    inside_bl_int = wet_int_c & (sigma > 0.0) & (sigma < 1.0)
    sig_c = torch.clamp(sigma, 0.0, 1.0)
    g_shape = sig_c * ((1.0 - sig_c) ** 2)

    conv_scale = 16.0 * C.VON_KARMAN * sig_c * torch.clamp(-b0_sfc, min=0.0).unsqueeze(0) * h_bl.unsqueeze(0)
    w_s_unst = C.VON_KARMAN * torch.pow(u_star_o.unsqueeze(0) ** 3 + conv_scale + 1.0e-12, 1.0 / 3.0)
    zeta_mo = torch.clamp(
        (5.0 * z_int_m * C.VON_KARMAN * torch.clamp(b0_sfc, min=0.0).unsqueeze(0))
        / (u_star_o.unsqueeze(0) ** 3 + 1.0e-12),
        0.0,
        4.0,
    )
    w_s_stab = (C.VON_KARMAN * u_star_o.unsqueeze(0)) / (1.0 + zeta_mo)
    w_s_int = torch.where((b0_sfc > 1.0e-11).unsqueeze(0), w_s_stab, w_s_unst)
    kv_kpp = torch.clamp(h_bl.unsqueeze(0) * w_s_int * g_shape, min=0.0, max=KPP_KV_MAX) * inside_bl_int.to(dtype)

    is_conv_sfc = ((b0_sfc < -1.0e-11).unsqueeze(0) & inside_bl_int).to(dtype)
    nl_weight = (KPP_CS_NONLOCAL * g_shape) * is_conv_sfc
    f_nl_t = -nl_weight * wt_sfc.unsqueeze(0)
    f_nl_s = -nl_weight * ws_sfc.unsqueeze(0)

    ri_g = n2_int / (s2_int + 1.0e-10)
    ri_ratio = torch.clamp(ri_g / SHEAR_RI_0, 0.0, 1.0)
    one_m_r2 = 1.0 - ri_ratio * ri_ratio
    kv_pp_tail = KPP_PP_TAIL_NU0 / ((1.0 + 5.0 * torch.clamp(ri_g, min=0.0, max=10.0)) ** 2)
    kv_shear = (SHEAR_NU_0 * (one_m_r2 * one_m_r2 * one_m_r2) + kv_pp_tail) * wet_int_cf

    kv_tide = torch.clamp(kv_tide_num / torch.clamp(n2_int, min=1.0e-7), min=0.0, max=TIDAL_KV_MAX) * wet_int_cf

    kv_total = kv_bg + kv_tide + kv_kpp + kv_shear
    kv_total = torch.where(drho_dz < -_DRHO_DZ_CONV_TOL, torch.clamp(kv_total, min=KAPPA_V_CONV), kv_total) * wet_int_cf
    av_total = (A_V_MOM + kv_kpp + kv_shear) * wet_int_cf
    return kv_total, av_total, h_bl, f_nl_t, f_nl_s


def _ogcm_chl_sw_atten_pure(
    chl_0_1d: torch.Tensor,
    z_w_col: torch.Tensor,
    is_deepest_c: torch.Tensor,
    wet_cf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor chlorophyll-modulated solar attenuation fraction per layer (CUDA-compilable)."""
    chl_0 = torch.clamp(chl_0_1d, 0.01, 10.0).unsqueeze(0)
    k_vis = (1.0 / SW_PEN_ZETA2_M) + 0.052 * torch.pow(chl_0, 0.658)
    trans_w_dyn = SW_PEN_R * torch.exp(-z_w_col / SW_PEN_ZETA1_M) + (1.0 - SW_PEN_R) * torch.exp(-z_w_col * k_vis)
    d_trans_dyn = trans_w_dyn[:-1] - trans_w_dyn[1:]
    f_raw_dyn = torch.where(is_deepest_c, trans_w_dyn[:-1], d_trans_dyn)
    frac_sub_use = torch.cat([torch.zeros_like(wet_cf[0:1]), f_raw_dyn[1:] * wet_cf[1:]], dim=0).contiguous()
    frac_out_0_use = frac_sub_use[1:].sum(dim=0).contiguous()
    return frac_sub_use, frac_out_0_use


def _ogcm_continuity_eta_gauge_pure(
    div_hu: torch.Tensor,
    wet_cf: torch.Tensor,
    eta_old: torch.Tensor,
    h_c0_safe: torch.Tensor,
    is_ocn_f: torch.Tensor,
    a_w64: torch.Tensor,
    a_w64_sum: torch.Tensor,
    r_coast: torch.Tensor,
    precip_cell: torch.Tensor,
    evap_cell: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor OGCM continuity vertical velocity, float64 Boussinesq eta gauge, and eustatic increment."""
    div_hu_w = div_hu * wet_cf
    w_up = -torch.flip(torch.cumsum(torch.flip(div_hu_w, dims=[0]), dim=0), dims=[0]) * wet_cf
    z_c = torch.zeros_like(div_hu_w[0:1])
    w_vel = torch.cat([z_c, w_up[1:], z_c], dim=0)
    eta_raw = torch.clamp((eta_old + dt * w_up[0]) * is_ocn_f, -5.0, 5.0)
    eta_mean = ((eta_raw.to(torch.float64) * a_w64).sum() / a_w64_sum).to(eta_old.dtype)
    eta_new = torch.clamp((eta_raw - eta_mean) * is_ocn_f, -5.0, 5.0)
    h0_min = 0.5 * h_c0_safe
    h0_old = torch.maximum(h_c0_safe + eta_old, h0_min)
    h0_new = torch.maximum(h_c0_safe + eta_new, h0_min)
    dh0_eff = h0_new - h0_old
    fw_net_m_s = (r_coast + precip_cell - evap_cell) / C.RHO_SEAWATER
    d_eust = (((fw_net_m_s.to(torch.float64) * a_w64).sum() / a_w64_sum) * float(dt)).to(eta_old.dtype)
    return w_vel, eta_new, h0_new, dh0_eff, d_eust


def _ogcm_pre_kpp_core(
    ogcm_temp: torch.Tensor,
    ogcm_sal: torch.Tensor,
    ogcm_t_comp: torch.Tensor,
    ogcm_s_comp: torch.Tensor,
    sfc_t_ocean_ml: torch.Tensor,
    sfc_m_seaice: torch.Tensor,
    ogcm_m_seaice_prev: torch.Tensor,
    r_coast: torch.Tensor,
    q_calve: torch.Tensor,
    evap_cell: torch.Tensor,
    precip_cell: torch.Tensor,
    sw_net_ocn: torch.Tensor,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    f_seaice: torch.Tensor,
    is_ocean: torch.Tensor,
    is_ocn_f: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    h_c: torch.Tensor,
    h_c_safe: torch.Tensor,
    dz_nom_2d: torch.Tensor,
    z_c_2d: torch.Tensor,
    frac_out_0: torch.Tensor,
    frac_sub: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    east_normal_edge: torch.Tensor,
    north_normal_edge: torch.Tensor,
    dt: float,
    apply_sw: bool,
    dm_swe_thermo: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Pure-tensor OGCM surface buoyancy, calving, salinity, Jerlov SW, EOS & stress prep (CUDA-compilable)."""
    t0_prev = ogcm_temp[0]
    s0_prev = ogcm_sal[0]
    t0_in = torch.where(is_ocean, sfc_t_ocean_ml, t0_prev)

    # Distribute coastal river runoff and glacier calving latent cooling over the upper 0-40 m plume
    z_bot_r = torch.cumsum(h_c_safe, dim=0)
    z_top_r = z_bot_r - h_c_safe
    ov_riv = torch.clamp(torch.clamp(z_bot_r, max=40.0) - z_top_r, min=0.0) * wet_cf
    ov_r_sum = ov_riv.sum(dim=0, keepdim=True)
    w_riv = torch.where(ov_r_sum > 1.0e-6, ov_riv / torch.clamp(ov_r_sum, min=1.0e-6), torch.zeros_like(ov_riv))
    w_riv[0] = torch.where(ov_r_sum[0] <= 1.0e-6, is_ocn_f, w_riv[0])

    dt_calve_all = (-(dt * q_calve.unsqueeze(0) * w_riv) / (C.CP_SEAWATER * C.RHO_SEAWATER * h_c_safe)) * wet_cf
    t_in_all = torch.cat([t0_in.unsqueeze(0), ogcm_temp[1:]], dim=0)
    T_calv, tc_calv = _kahan_add(t_in_all, dt_calve_all, ogcm_t_comp)
    T = torch.where(wet_cf > 0.5, T_calv, t_in_all)
    t_comp = torch.where(wet_cf > 0.5, tc_calv, ogcm_t_comp)

    # Distribute dense winter sea-ice brine rejection over the upper 0-50 m plume while keeping
    # buoyant summer meltwater in Layer 0 (Nguyen et al., 2009; Duffy et al., 1999)
    ov_brine = torch.clamp(torch.clamp(z_bot_r, max=50.0) - z_top_r, min=0.0) * wet_cf
    ov_b_sum = ov_brine.sum(dim=0, keepdim=True)
    w_brine = torch.where(ov_b_sum > 1.0e-6, ov_brine / torch.clamp(ov_b_sum, min=1.0e-6), torch.zeros_like(ov_brine))
    w_brine[0] = torch.where(ov_b_sum[0] <= 1.0e-6, is_ocn_f, w_brine[0])

    dm_ice_thermo = sfc_m_seaice - ogcm_m_seaice_prev
    dm_ice_frz = torch.clamp(dm_ice_thermo, min=0.0)
    dm_ice_mlt = torch.clamp(dm_ice_thermo, max=0.0)
    dm_swe = dm_swe_thermo if dm_swe_thermo is not None else 0.0
    fw_evap_minus_p = evap_cell - precip_cell - w_riv[0] * r_coast
    ds_0 = (
        (S_REF_PSU * (fw_evap_minus_p * dt + dm_swe) + (S_REF_PSU - S_SEAICE_PSU) * (w_brine[0] * dm_ice_frz + dm_ice_mlt))
        / (C.RHO_SEAWATER * h_c_safe[0])
    ) * is_ocn_f
    if int(ogcm_sal.shape[0]) > 1:
        ds_sub = (
            (-(S_REF_PSU * r_coast.unsqueeze(0) * w_riv[1:] * dt) + (S_REF_PSU - S_SEAICE_PSU) * (w_brine[1:] * dm_ice_frz.unsqueeze(0)))
            / (C.RHO_SEAWATER * h_c_safe[1:])
        ) * wet_cf[1:]
        ds_all = torch.cat([ds_0.unsqueeze(0), ds_sub], dim=0)
    else:
        ds_all = ds_0.unsqueeze(0)
    s_next, sc_next = _kahan_add(ogcm_sal, ds_all, ogcm_s_comp)
    s_in_b = (s_next >= 0.0) & (s_next <= 60.0)
    S = torch.where(wet_cf > 0.5, torch.clamp(s_next, 0.0, 60.0), ogcm_sal)
    s_comp = torch.where(
        wet_cf > 0.5,
        torch.where(s_in_b, sc_next, torch.zeros_like(sc_next)),
        ogcm_s_comp,
    )

    if apply_sw:
        sw_pos = torch.clamp(sw_net_ocn, min=0.0) * is_ocn_f
        q_to_dt = (dt / (C.CP_SEAWATER * C.RHO_SEAWATER)) * sw_pos
        dt_sw_0 = -(q_to_dt * frac_out_0) / h_c_safe[0]
        dt_sw_sub = (q_to_dt.unsqueeze(0) * frac_sub[1:]) / h_c_safe[1:]
        dt_sw = torch.cat([dt_sw_0.unsqueeze(0), dt_sw_sub], dim=0) * wet_cf
        T, t_comp = _kahan_add(T, dt_sw, t_comp)

    inv_dt = 1.0 / max(dt, 1.0)
    wt_sfc = (T[0] - t0_prev) * h_c_safe[0] * inv_dt * is_ocn_f
    ws_sfc = (S[0] - s0_prev) * h_c_safe[0] * inv_dt * is_ocn_f
    rho0_prev = compute_seawater_density_anomaly(t0_prev, s0_prev, z_c_2d[0, 0])
    rho0_post = compute_seawater_density_anomaly(T[0], S[0], z_c_2d[0, 0])
    b0_sfc = -(C.GRAVITY / C.RHO_SEAWATER) * ((rho0_post - rho0_prev) * h_c_safe[0] * inv_dt) * is_ocn_f

    # Evaluate baroclinic hydrostatic pressure at fixed nominal z-level centers `z_c[k]`
    # (Pacanowski & Gnanadesikan, 1998): guarantees exact zero PGF in a resting stratified ocean
    # over partial-step topography (avoids spurious topographic pressure gradients where h_c differs).
    rho_anom = compute_seawater_density_anomaly(T, S, z_c_2d) * wet_cf
    g_rho_dz = C.GRAVITY * rho_anom * dz_nom_2d
    p_cum = torch.cumsum(g_rho_dz, dim=0)
    p_baroc = p_cum - 0.5 * g_rho_dz

    ice_atten = 1.0 - 0.85 * torch.clamp(f_seaice, 0.0, 1.0)
    tx_ocn = -ice_atten * tau_x_sfc
    ty_ocn = -ice_atten * tau_y_sfc
    u_star_o = torch.sqrt(torch.sqrt(tx_ocn * tx_ocn + ty_ocn * ty_ocn + 1.0e-12) / C.RHO_SEAWATER)
    tx_e = 0.5 * (tx_ocn[c0] + tx_ocn[c1])
    ty_e = 0.5 * (ty_ocn[c0] + ty_ocn[c1])
    tau_n_e = (tx_e * east_normal_edge + ty_e * north_normal_edge) * wet_ef[0]
    return T, S, t_comp, s_comp, wt_sfc, ws_sfc, b0_sfc, rho_anom, p_baroc, u_star_o, tau_n_e


def _ogcm_vadv_ws3_edge_pytorch(
    f_base: torch.Tensor,
    u_s: torch.Tensor,
    w_vel: torch.Tensor,
    h_e_safe: torch.Tensor,
    dz_int_e: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Add 3rd-order non-uniform upwind-biased vertical advection of C-grid edge velocity.

    AOBA Formulation Eq. (9.8b); Leonard (1979); Wicker & Skamarock (2002).
    """
    nzo = int(u_s.shape[0])
    if nzo <= 1:
        return f_base * wet_ef
    dt_s = max(float(dt), 1.0)
    h_e = torch.clamp(h_e_safe, min=0.5)
    dz_i = torch.clamp(dz_int_e, min=0.5)
    w_cap = (0.80 / dt_s) * dz_i
    w_int = torch.clamp(0.5 * (w_vel[1:-1, c0] + w_vel[1:-1, c1]), -w_cap, w_cap) * wet_int_ef

    h_m = h_e[:-1]
    h_mp1 = h_e[1:]
    u_lin = (h_mp1 * u_s[:-1] + h_m * u_s[1:]) / (h_m + h_mp1)
    u_upw = u_lin
    u_dnw = u_lin
    if nzo >= 3:
        d1 = 0.5 * h_e[:-2]
        d2 = 0.5 * h_e[1:-1]
        d3 = h_e[1:-1] + 0.5 * h_e[2:]
        ld = (d2 * d3) / ((d1 + d2) * (d1 + d3))
        lu = (d1 * d3) / ((d1 + d2) * (d3 - d2))
        lu2 = 1.0 - ld - lu
        u3_up = ld * u_s[:-2] + lu * u_s[1:-1] + lu2 * u_s[2:]
        u_upw = torch.cat([torch.where(wet_int_ef[1:] > 0.5, u3_up, u_lin[:-1]), u_lin[-1:]], dim=0)

        d1 = 0.5 * h_e[2:]
        d2 = 0.5 * h_e[1:-1]
        d3 = h_e[1:-1] + 0.5 * h_e[:-2]
        ld = (d2 * d3) / ((d1 + d2) * (d1 + d3))
        lu = (d1 * d3) / ((d1 + d2) * (d3 - d2))
        lu2 = 1.0 - ld - lu
        u3_dn = ld * u_s[2:] + lu * u_s[1:-1] + lu2 * u_s[:-2]
        u_dnw = torch.cat([u_lin[:1], torch.where(wet_int_ef[:-1] > 0.5, u3_dn, u_lin[1:])], dim=0)

    # Cell-centered w_dir upwinds BOTH interfaces identically at interior wet cells
    # so 2*dz growth is non-positive under all dw/dz; one-sided wet boundary cells are inflow-only.
    w_dn = torch.zeros_like(u_s)
    w_up = torch.zeros_like(u_s)
    has_dn = torch.zeros_like(wet_ef)
    has_up = torch.zeros_like(wet_ef)
    w_dn[:-1] = w_int
    w_up[1:] = w_int
    has_dn[:-1] = wet_int_ef
    has_up[1:] = wet_int_ef
    both = (has_dn > 0.5) & (has_up > 0.5)
    only_dn = (has_dn > 0.5) & (~both)
    only_up = (has_up > 0.5) & (~both)
    w_dir = torch.where(both, 0.5 * (w_dn + w_up), torch.where(only_dn, w_dn, w_up))

    u_dn = u_s.clone()
    u_dn[:-1] = torch.where(w_dir[:-1] >= 0.0, u_upw, u_dnw)
    u_up = u_s.clone()
    u_up[1:] = torch.where(w_dir[1:] >= 0.0, u_upw, u_dnw)
    vadv = torch.where(
        both,
        w_dir * ((u_dn - u_up) / h_e),
        torch.where(
            only_dn,
            torch.clamp(w_dn, min=0.0) * ((u_dn - u_s) / h_e),
            torch.where(only_up, -torch.clamp(w_up, max=0.0) * ((u_up - u_s) / h_e), torch.zeros_like(u_s)),
        ),
    )
    return (f_base + vadv) * wet_ef


def _ogcm_baroclinic_rk3_core(
    u: torch.Tensor,
    lap_u: torch.Tensor,
    p_baroc: torch.Tensor,
    av_diag: torch.Tensor,
    tau_n_e: torch.Tensor,
    f_vert: torch.Tensor,
    eov: torch.Tensor,
    vort_w: torch.Tensor,
    v0_e: torch.Tensor,
    v1_e: torch.Tensor,
    ep_idx: torch.Tensor,
    w_trisk: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    is_bot_e: torch.Tensor,
    h_e_safe: torch.Tensor,
    dz_int_e: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    a_h: float,
    dt: float,
    w_vel: torch.Tensor | None = None,
    tau_w_over_h_e: torch.Tensor | None = None,
    enable_ws3_vertical_momentum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """3-stage Wicker-Skamarock (2002) RK3 TRiSK Coriolis + baroclinic PGF + vertical advection + tridiag."""
    pgf_bc = -(1.0 / C.RHO_SEAWATER) * ((p_baroc[:, c1] - p_baroc[:, c0]) * inv_dc_edge.unsqueeze(0))
    f_fixed = (pgf_bc + a_h * lap_u) * wet_ef
    use_ws3 = bool(enable_ws3_vertical_momentum and w_vel is not None and int(u.shape[0]) > 1)
    if (not use_ws3) and w_vel is not None and int(u.shape[0]) > 1:
        w_int_e = 0.5 * (w_vel[1:-1, c0] + w_vel[1:-1, c1]) * wet_int_ef
        w_cap = (0.40 / max(float(dt), 1.0)) * dz_int_e
        w_eff = torch.clamp(w_int_e, -w_cap, w_cap)
        du_dz = (u[1:] - u[:-1]) / dz_int_e
        z_edge = torch.zeros_like(u[0:1])
        vadv = torch.cat([torch.clamp(w_eff, min=0.0) * du_dz, z_edge], dim=0) + torch.cat(
            [z_edge, torch.clamp(w_eff, max=0.0) * du_dz], dim=0
        )
        f_fixed = (f_fixed + vadv) * wet_ef
    if tau_w_over_h_e is not None:
        f_fixed = f_fixed + (tau_n_e.unsqueeze(0) / C.RHO_SEAWATER) * tau_w_over_h_e * wet_ef
    else:
        f_fixed_0 = f_fixed[0] + (tau_n_e / (C.RHO_SEAWATER * h_e_safe[0])) * wet_ef[0]
        f_fixed = torch.cat([f_fixed_0.unsqueeze(0), f_fixed[1:]], dim=0)

    u_s = u
    vort_w_u = vort_w.unsqueeze(0)
    f_vert_u = f_vert.unsqueeze(0)
    w_trisk_u = w_trisk.unsqueeze(0)
    h_ratio = h_e_safe[:, ep_idx] / torch.clamp(h_e_safe.unsqueeze(-1), min=0.5)
    for rk_dt in (dt / 3.0, 0.5 * dt, dt):
        zeta_v = (u_s[:, eov] * vort_w_u).sum(dim=-1)
        eta_v = zeta_v + f_vert_u
        eta_e = 0.5 * (eta_v[:, v0_e] + eta_v[:, v1_e])
        eta_pair = 0.5 * (eta_e.unsqueeze(-1) + eta_e[:, ep_idx])
        cor_3d = (w_trisk_u * eta_pair * h_ratio * u_s[:, ep_idx]).sum(dim=-1)
        f_stage = (
            _ogcm_vadv_ws3_edge_pytorch(f_fixed, u_s, w_vel, h_e_safe, dz_int_e, wet_ef, wet_int_ef, c0, c1, dt)
            if (use_ws3 and w_vel is not None)
            else f_fixed
        )
        r_drag = R_RAYLEIGH_OCN + torch.where(is_bot_e, C_DRAG_BOT * torch.abs(u_s) / h_e_safe, torch.zeros_like(u_s))
        u_s = torch.clamp(((u + rk_dt * (cor_3d + f_stage)) / (1.0 + rk_dt * r_drag)) * wet_ef, -3.0, 3.0)
    u_star = u_s

    av_e = 0.5 * (av_diag[:, c0] + av_diag[:, c1])
    c_mom = (dt * av_e / dz_int_e) * wet_int_ef
    z_row = torch.zeros_like(u[0:1])
    a_m = torch.cat([z_row, -c_mom / h_e_safe[1:]], dim=0)
    d_m = torch.cat([-c_mom / h_e_safe[:-1], z_row], dim=0)
    b_m = 1.0 - a_m - d_m
    return u_star, a_m, b_m, d_m


GAMMA_BT_FB: float = 0.10


def _ogcm_barotropic_rk3_core(
    u_star_raw: torch.Tensor,
    u_prev_baro: torch.Tensor,
    u_baro_prev: torch.Tensor,
    eta_old: torch.Tensor,
    g_inv_dc: torch.Tensor,
    h_e: torch.Tensor,
    h_col_e: torch.Tensor,
    h_col_e_safe: torch.Tensor,
    wet_ef: torch.Tensor,
    ocn_e0f: torch.Tensor,
    is_ocn_f: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    n_bt: int,
    dt_bt: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor barotropic mode projection + 2D Generalized Forward-Backward solver (ROMS/MPAS-O).

    Replaces 3-stage RK3 (6 sweeps/substep at CFL=0.35) with Generalized Forward-Backward
    (`eta_fb = (1 + gamma_fb) * eta^{m+1} - gamma_fb * eta^m`, `gamma_fb = 0.10`, 2 sweeps/substep
    at CFL=0.62 -> ~5.3x fewer sweeps) with `|mu|^2 = 1 - gamma_fb * lambda^2 <= 1` selective
    2-dx gravity-wave noise damping and exact steady geostrophic invariance.
    """
    u_star = u_star_raw * wet_ef
    u_star_baro = (u_star * h_e).sum(dim=0) / h_col_e_safe * ocn_e0f
    r_bt_pert = 1.0 / max(dt, 1.0)
    pgf_bt0 = g_inv_dc * (eta_old[c1] - eta_old[c0]) * ocn_e0f
    f_baro = (u_star_baro - u_prev_baro) / max(dt, 1.0) - pgf_bt0 + r_bt_pert * u_prev_baro
    u_bt = u_baro_prev * ocn_e0f
    eta_bt = eta_old * is_ocn_f
    u_bt_acc = torch.zeros_like(u_bt)
    inv_damp = 1.0 / (1.0 + dt_bt * r_bt_pert)
    c_fb1 = 1.0 + GAMMA_BT_FB
    c_fb0 = GAMMA_BT_FB
    flux_bt = h_col_e * u_bt
    for _ in range(n_bt):
        div_f = (flux_bt[eoc] * div_w).sum(dim=-1)
        eta_next = torch.clamp((eta_bt - dt_bt * div_f) * is_ocn_f, -5.0, 5.0)
        eta_fb = c_fb1 * eta_next - c_fb0 * eta_bt
        eta_bt = eta_next
        pgf_bt = g_inv_dc * (eta_fb[c1] - eta_fb[c0])
        u_bt = torch.clamp(((u_bt + dt_bt * (pgf_bt + f_baro)) * inv_damp) * ocn_e0f, -2.5, 2.5)
        flux_bt = h_col_e * u_bt
        u_bt_acc = u_bt_acc + u_bt
    return u_star, u_star_baro, u_bt, u_bt_acc / float(n_bt)


def _ogcm_gm_and_w_core(
    u_star: torch.Tensor,
    u_bt_mean: torch.Tensor,
    u_star_baro: torch.Tensor,
    rho_anom: torch.Tensor,
    T: torch.Tensor,
    z_c_2d: torch.Tensor,
    h_bl: torch.Tensor,
    eta_old: torch.Tensor,
    h_e: torch.Tensor,
    h_e_safe: torch.Tensor,
    h_c_safe: torch.Tensor,
    dz_c_int: torch.Tensor,
    z_int_m: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
    wet_int_ef: torch.Tensor,
    is_ocn_f: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    w_vor_edge: torch.Tensor,
    active_eoc: torch.Tensor,
    inv_area_c: torch.Tensor,
    dt: float,
    enable_full_redi: bool,
    gm_scale_e: torch.Tensor | None = None,
    fk_coef_e: torch.Tensor | None = None,
    enable_submeso: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Pure-tensor GM90 + Hallberg scale-aware + Fox-Kemper submeso bolus + continuity w + eta."""
    u_new = torch.clamp((u_star + (u_bt_mean - u_star_baro).unsqueeze(0)) * wet_ef, -4.0, 4.0)

    drho_dx = ((rho_anom[:, c1] - rho_anom[:, c0]) * inv_dc_edge.unsqueeze(0)) * wet_ef
    # Local potential density vertical gradient at z_mid = 0.5 * (z_c[k] + z_c[k+1]) removes the
    # spurious thermobaric compressibility derivative (-rho_0 * alpha_z * dz_z * (T_mid - T_ref)).
    dz_z = z_c_2d[1:] - z_c_2d[:-1]
    drho_local_c = (rho_anom[1:] - rho_anom[:-1]) + (C.RHO_SEAWATER * EOS_ALPHA_Z) * dz_z * (0.5 * (T[:-1] + T[1:]) - T_REF_EOS_K)
    drho_dz_c = (drho_local_c / dz_c_int) * wet_int_cf
    drho_dz_e = 0.5 * (drho_dz_c[:, c0] + drho_dz_c[:, c1])
    drho_dx_int = 0.5 * (drho_dx[:-1] + drho_dx[1:])
    s_unc = torch.clamp(-drho_dx_int / torch.clamp(drho_dz_e, min=1.0e-5), -1.0, 1.0) * wet_int_ef
    t_dm95 = 0.5 * (
        1.0 + torch.tanh(torch.clamp((GM_SLOPE_TAPER_C - torch.abs(s_unc)) / max(GM_SLOPE_TAPER_D, 1.0e-6), -15.0, 15.0))
    )
    h_bl_e = torch.clamp(0.5 * (h_bl[c0] + h_bl[c1]), min=1.0).unsqueeze(0)
    # Ferrari et al. (2008, Eq. 29) quadratic Redi taper combined with DM95 (Eq. A.7) & linear GM bolus surface transition
    taper_bl = torch.clamp(z_int_m / torch.clamp(h_bl_e, min=35.0), 0.0, 1.0)
    t_redi = (taper_bl * taper_bl) * t_dm95
    sx_int = (t_redi * s_unc) * wet_int_ef
    slope_gm = torch.clamp(t_dm95 * s_unc, -GM_SLOPE_MAX, GM_SLOPE_MAX) * wet_int_ef
    t_psi = torch.clamp(z_int_m / torch.clamp(0.5 * h_bl_e, min=30.0, max=75.0), 0.0, 1.0)

    # Visbeck et al. (1997) baroclinic isopycnal-slope scaling preserves ACC eddy compensation
    # in weakly stratified Southern Ocean fronts while moderating gyre-interior diffusivity.
    f_slope_gm = 0.65 + 0.80 * torch.clamp(torch.abs(slope_gm) / 0.0020, 0.0, 1.0)
    kappa_gm_eff = ((KAPPA_GM * gm_scale_e.unsqueeze(0)) if gm_scale_e is not None else KAPPA_GM) * f_slope_gm
    psi_int = kappa_gm_eff * (slope_gm * t_psi)
    if enable_submeso and fk_coef_e is not None:
        # Fox-Kemper et al. (2008, JPO, Eq. 5) mixed-layer baroclinic eddy overturning streamfunction
        db_dx_ml = -(C.GRAVITY / C.RHO_SEAWATER) * drho_dx[0:1]
        h_eff_fk = torch.maximum(h_bl_e, h_e_safe[0:1])
        z_norm = z_int_m / torch.clamp(h_eff_fk, min=10.0)
        in_ml = (z_norm > 0.0) & (z_norm < 1.0)
        xi = 2.0 * torch.clamp(z_norm, 0.0, 1.0) - 1.0
        mu_fk = torch.where(in_ml, (1.0 - xi * xi) * (1.0 + (5.0 / 21.0) * xi * xi), torch.zeros_like(z_norm))
        psi_mle = torch.clamp(
            fk_coef_e.unsqueeze(0) * (h_bl_e * h_bl_e) * db_dx_ml * mu_fk,
            min=-2.5,
            max=2.5,
        ) * wet_int_ef
        psi_int = psi_int + psi_mle
    # Bound bolus streamfunction before vertical differencing so |u_gm| <= 0.30 m s^-1 AND
    # depth-integrated bolus transport sum_k(h_e * u_gm) == 0 identically (zero spurious eta pumping).
    psi_cap = 0.15 * torch.minimum(h_e_safe[:-1], h_e_safe[1:])
    psi_int = torch.clamp(psi_int, min=-psi_cap, max=psi_cap) * wet_int_ef
    z_e = torch.zeros_like(u_new[0:1])
    dpsi = torch.cat([psi_int, z_e], dim=0) - torch.cat([z_e, psi_int], dim=0)
    u_gm = (-dpsi / h_e_safe) * wet_ef

    h_u_edge = h_e * ((u_new + u_gm) * wet_ef)
    div_hu = (h_u_edge[:, eoc] * div_w.unsqueeze(0)).sum(dim=-1) * wet_cf
    w_up = -torch.flip(torch.cumsum(torch.flip(div_hu, dims=[0]), dim=0), dims=[0]) * wet_cf
    z_c = torch.zeros_like(div_hu[0:1])
    w_vel = torch.cat([z_c, w_up[1:], z_c], dim=0)
    eta_new = torch.clamp((eta_old + dt * w_up[0]) * is_ocn_f, -5.0, 5.0)

    h0_min = 0.5 * h_c_safe[0]
    h0_old = torch.maximum(h_c_safe[0] + eta_old, h0_min)
    h0_new = torch.maximum(h_c_safe[0] + eta_new, h0_min)
    dh0_eff = h0_new - h0_old

    if enable_full_redi:
        s2_edge_w = (t_redi * s_unc * s_unc) * w_vor_edge.unsqueeze(0) * wet_int_ef
        s2_cell = (s2_edge_w[:, eoc] * active_eoc.unsqueeze(0)).sum(dim=-1) * inv_area_c.unsqueeze(0)
        kv_redi = (KAPPA_REDI_HORIZ * s2_cell) * wet_int_cf
    else:
        kv_redi = torch.zeros_like(wet_int_cf)

    return u_new, sx_int, h_u_edge, w_vel, eta_new, h0_new, dh0_eff, kv_redi


def diagnose_equilibrium_eddy_energy(
    rho_anom: torch.Tensor,
    z_c: torch.Tensor,
    h_c: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    mesh: SCVTMesh,
    cache: dict | None = None,
) -> torch.Tensor:
    """Diagnose upper-pycnocline (`z <= 1000 m`) baroclinic equilibrium eddy energy `E_eq [N_cells]` [m^2 s^-2].

    AOBA Formulation Eq. (9.7a):
        u_bc = (g / (rho_0 * max(|f|, 2.5e-5))) * sum_{z <= 1000 m} h_c * |grad_h rho|_c,
        E_eq = clamp(0.35 * u_bc^2 + 1.5e-3, 1.0e-3, 0.25) * wet_c0.
    """
    dtype = rho_anom.dtype
    dev = rho_anom.device
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    inv_dc = (
        cache["inv_dc_edge"]
        if (cache is not None and "inv_dc_edge" in cache)
        else (1.0 / torch.clamp(mesh.dc_edge.to(device=dev, dtype=dtype), min=1.0))
    )
    eoc = mesh.edges_on_cell
    w_pyc = torch.clamp((1100.0 - z_c.to(device=dev, dtype=dtype)) / 200.0, 0.0, 1.0).unsqueeze(1) * wet_cf
    drho_e = torch.abs(rho_anom[:, c1] - rho_anom[:, c0]) * inv_dc.unsqueeze(0) * wet_ef
    int_drho_e = (drho_e * (0.5 * (h_c[:, c0] + h_c[:, c1]) * (0.5 * (w_pyc[:, c0] + w_pyc[:, c1])))).sum(dim=0)
    act_eoc = (
        cache["active_eoc"]
        if (cache is not None and "active_eoc" in cache)
        else (mesh.edge_sign_on_cell.to(device=dev, dtype=dtype) != 0.0).to(dtype)
    )
    n_act = torch.clamp(act_eoc.sum(dim=-1), min=1.0)
    int_drho_c = (int_drho_e[eoc] * act_eoc).sum(dim=-1) / n_act
    f_eff = torch.clamp(torch.abs(mesh.f_cell.to(device=dev, dtype=dtype)), min=2.5e-5)
    u_bc = (C.GRAVITY / (C.RHO_SEAWATER * f_eff)) * int_drho_c
    return torch.clamp(0.35 * (u_bc * u_bc) + 1.5e-3, min=1.0e-3, max=0.25) * wet_cf[0]


def update_dynamic_gm_eddy_suppression(
    ogcm: OceanOGCMState,
    rho_anom: torch.Tensor,
    u_vel: torch.Tensor,
    mesh: SCVTMesh,
    cache: dict,
    dt: float,
    gm_fn10_gamma: float = 1.6,
    gm_eddy_tau_days: float = 540.0,
) -> torch.Tensor:
    """Advance prognostic `e_eddy` via exact `expm1` lag & compute FN10 cross-jet `R_GM,dyn` [N_edges].

    References: Ferrari & Nikurashin (2010, JPO, 40, 1501-1519, Eq. 14);
    Hallberg (2013, Ocean Modelling, 72, 92-103). AOBA Formulation Eq. (9.7a).
    """
    r_static = cache.get("gm_scale_static_e", cache["gm_scale_e"])
    if gm_fn10_gamma <= 0.0:
        cache["gm_scale_e"].copy_(r_static)
        cache["gm_dynamic_on"] = False
        return cache["gm_scale_e"]
    dtype = rho_anom.dtype
    dev = rho_anom.device
    wet_cf = cache["wet_cf"]
    wet_ef = cache["wet_ef"]
    e_eq = diagnose_equilibrium_eddy_energy(rho_anom, ogcm.z_c, ogcm.h_c, wet_cf, wet_ef, mesh, cache=cache)
    if ogcm.e_eddy is None or ogcm.e_eddy.shape != e_eq.shape or ogcm.e_eddy.device != dev:
        ogcm.e_eddy = e_eq.clone()
    else:
        alpha_eddy = -math.expm1(-max(float(dt), 0.0) / max(float(gm_eddy_tau_days) * C.SECONDS_PER_DAY, 1.0))
        ogcm.e_eddy = ogcm.e_eddy + alpha_eddy * (e_eq - ogcm.e_eddy)
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    e_eddy_e = 0.5 * (ogcm.e_eddy[c0] + ogcm.e_eddy[c1])
    e_eq_e = 0.5 * (e_eq[c0] + e_eq[c1])
    u_rms_e = torch.sqrt(torch.clamp(e_eddy_e, min=1.0e-3))

    # Upper-1000 m depth-weighted mean flow speed on edges (normal + neighbor KE proxy)
    w_pyc = torch.clamp((1100.0 - ogcm.z_c.to(device=dev, dtype=dtype)) / 200.0, 0.0, 1.0).unsqueeze(1)
    he_pyc = ogcm.h_e * w_pyc * wet_ef
    he_sum = torch.clamp(he_pyc.sum(dim=0), min=1.0)
    u_bar_e = (torch.abs(u_vel) * he_pyc).sum(dim=0) / he_sum
    cw_e = cache.get("gm_cw_e")
    if cw_e is None:
        cw_e = torch.zeros_like(u_bar_e)
    u_rel_e = torch.clamp(u_bar_e - cw_e, min=0.0) / u_rms_e
    f_fn10 = 1.0 / (1.0 + float(gm_fn10_gamma) * (u_rel_e * u_rel_e) * r_static)
    e_rat_sqrt = torch.sqrt(torch.clamp(e_eddy_e, min=1.0e-4) / torch.clamp(e_eq_e, min=1.0e-4))
    mod_e = torch.clamp(f_fn10 * e_rat_sqrt, min=0.18, max=1.40)
    cache["gm_scale_e"].copy_(r_static * mod_e)
    cache["gm_dynamic_on"] = True
    return cache["gm_scale_e"]


def redi_edge_fields(cache: dict, h_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Edge fields carrying the (optionally resolution-aware) Redi isopycnal diffusivity.

    The Redi tensor enters every tracer step through ``K_redi * h_e`` (horizontal flux),
    ``K_redi * w_vor_edge`` (vertical cross flux) and ``K_redi * S^2 * w_vor_edge`` (``kv_redi``).
    Multiplying ``h_e`` and ``w_vor_edge`` by the Hallberg (2013) factor
    ``R(L_d/dx) = 1 / (1 + (L_d/dx)^2)`` (and dynamic FN10/eddy-lag factor when active) therefore
    rescales ``K_redi`` edge by edge without touching the fused kernels. AOBA Formulation Eqs. (9.7)-(9.7a).

    Returns ``(h_e_redi [nzo, ne], w_vor_edge_redi [ne])``; both are the unscaled fields when
    ``cache["redi_scale_on"]`` is false.
    """
    if not cache.get("redi_scale_on", False) or "gm_scale_e" not in cache:
        return h_e, cache["w_vor_edge"]
    r_e = cache["gm_scale_e"]
    if cache.get("gm_dynamic_on", False):
        w_redi = (cache["w_vor_edge"] * r_e).contiguous()
    else:
        w_redi = cache.get("w_vor_edge_redi")
        if w_redi is None:
            w_redi = (cache["w_vor_edge"] * r_e).contiguous()
            cache["w_vor_edge_redi"] = w_redi
    return (h_e * r_e.unsqueeze(0)).contiguous(), w_redi


def _ogcm_vdiff_prep_core(
    T: torch.Tensor,
    S: torch.Tensor,
    kv_diag: torch.Tensor,
    kv_redi: torch.Tensor,
    z_c_2d: torch.Tensor,
    dz_c_int: torch.Tensor,
    h_c_safe: torch.Tensor,
    h0_new: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_int_c: torch.Tensor,
    wet_int_cf: torch.Tensor,
    dt: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Pure-tensor post-advection stability check + conservative flux-increment tridiagonal assembly."""
    z_mid_2d = 0.5 * (z_c_2d[:-1] + z_c_2d[1:])
    rho_top_mid = compute_seawater_density_anomaly(T[:-1], S[:-1], z_mid_2d)
    rho_bot_mid = compute_seawater_density_anomaly(T[1:], S[1:], z_mid_2d)
    drho_dz_post = torch.where(
        wet_int_c,
        (rho_bot_mid - rho_top_mid) / dz_c_int,
        torch.ones_like(dz_c_int),
    )
    kv = kv_diag + kv_redi
    kv = torch.where(drho_dz_post < -_DRHO_DZ_CONV_TOL, torch.clamp(kv, min=KAPPA_V_CONV), kv) * wet_int_cf

    c_dif = (dt * kv / dz_c_int) * wet_int_cf
    h_eff = torch.cat([h0_new.unsqueeze(0), h_c_safe[1:]], dim=0)
    z_row = torch.zeros_like(T[0:1])
    a_t = torch.cat([z_row, -c_dif / h_eff[1:]], dim=0)
    d_t = torch.cat([-c_dif / h_eff[:-1], z_row], dim=0)
    b_t = 1.0 - a_t - d_t

    t_diff = T[1:] - T[:-1]
    f_exp_t = c_dif * t_diff
    rhs_t = (torch.cat([f_exp_t, z_row], dim=0) - torch.cat([z_row, f_exp_t], dim=0)) / h_eff

    s_diff = S[1:] - S[:-1]
    f_exp_s = c_dif * s_diff
    rhs_s = (torch.cat([f_exp_s, z_row], dim=0) - torch.cat([z_row, f_exp_s], dim=0)) / h_eff

    return kv, c_dif, h_eff, a_t, b_t, d_t, t_diff, s_diff, rhs_t, rhs_s


def _ogcm_vdiff_post_freeze_core(
    T: torch.Tensor,
    t_comp: torch.Tensor,
    S: torch.Tensor,
    s_comp: torch.Tensor,
    t_diff: torch.Tensor,
    s_diff: torch.Tensor,
    dt_imp: torch.Tensor,
    ds_imp: torch.Tensor,
    c_dif: torch.Tensor,
    h_eff: torch.Tensor,
    h_c_safe: torch.Tensor,
    wet_c: torch.Tensor,
    wet_cf: torch.Tensor,
    is_ocean: torch.Tensor,
    is_ocn_f: torch.Tensor,
    sfc_m_seaice: torch.Tensor,
    sfc_t_ocean_ml: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor telescoping implicit flux update + Kahan summation + conservative Layer-0 freezing."""
    z_row = torch.zeros_like(T[0:1])
    f_imp_t = c_dif * (t_diff + (dt_imp[1:] - dt_imp[:-1]))
    dt_cons = ((torch.cat([f_imp_t, z_row], dim=0) - torch.cat([z_row, f_imp_t], dim=0)) / h_eff) * wet_cf
    T, t_comp = _kahan_add(T, dt_cons, t_comp)

    f_imp_s = c_dif * (s_diff + (ds_imp[1:] - ds_imp[:-1]))
    ds_cons = ((torch.cat([f_imp_s, z_row], dim=0) - torch.cat([z_row, f_imp_s], dim=0)) / h_eff) * wet_cf
    S, s_comp = _kahan_add(S, ds_cons, s_comp)
    s_in_b = (S >= 0.0) & (S <= 60.0)
    S = torch.where(wet_c, torch.clamp(S, 0.0, 60.0), S)
    s_comp = torch.where(wet_c & (~s_in_b), torch.zeros_like(s_comp), s_comp)

    t_frz_sfc = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(S[0], 0.0, 60.0), min=268.0, max=C.T_FREEZE)
    t_frz_sub = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(S[1:], 0.0, 60.0), min=268.0, max=C.T_FREEZE)
    # Route subsurface supercooling heat deficit to surface frazil formation (HIGH-S6)
    # conserving integrated ocean+sea-ice enthalpy and salt.
    sub_exc = torch.where(wet_c[1:], torch.clamp(t_frz_sub - T[1:], min=0.0), torch.zeros_like(T[1:]))
    e_sub_frz = (C.CP_SEAWATER * C.RHO_SEAWATER * h_eff[1:] * sub_exc).sum(dim=0)
    t_sub_out = torch.where(wet_c[1:], torch.maximum(T[1:], t_frz_sub), T[1:])
    tc_sub = torch.where(wet_c[1:] & (sub_exc > 0.0), torch.zeros_like(t_comp[1:]), t_comp[1:])

    freeze_exc = torch.where(is_ocean, torch.clamp(t_frz_sfc - T[0], min=0.0), torch.zeros_like(T[0]))
    h0_s = h_eff[0]
    c0_cap = C.CP_SEAWATER * C.RHO_SEAWATER * h0_s
    dm_freeze = torch.where(is_ocean, (c0_cap * freeze_exc + e_sub_frz) / C.L_F0, torch.zeros_like(T[0]))
    t0_frz = torch.where(is_ocean, T[0] + freeze_exc, T[0])
    tc0_frz = torch.where(is_ocean & (freeze_exc > 0.0), torch.zeros_like(t_comp[0]), t_comp[0])
    ds_brine = ((S_REF_PSU - S_SEAICE_PSU) * dm_freeze) / (C.RHO_SEAWATER * h0_s)
    s0_br, sc0_br = _kahan_add(S[0], ds_brine * is_ocn_f, s_comp[0])
    s0_in_b = (s0_br >= 0.0) & (s0_br <= 60.0)
    s0_frz = torch.where(is_ocean, torch.clamp(s0_br, 0.0, 60.0), S[0])
    sc0_frz = torch.where(is_ocean & s0_in_b, sc0_br, torch.where(is_ocean, torch.zeros_like(sc0_br), s_comp[0]))

    T_out = torch.cat([t0_frz.unsqueeze(0), t_sub_out], dim=0)
    tc_out = torch.cat([tc0_frz.unsqueeze(0), tc_sub], dim=0)
    S_out = torch.cat([s0_frz.unsqueeze(0), S[1:]], dim=0)
    sc_out = torch.cat([sc0_frz.unsqueeze(0), s_comp[1:]], dim=0)

    t_ml_out = torch.where(is_ocean, T_out[0], sfc_t_ocean_ml)
    m_ice_out = torch.where(is_ocean, torch.clamp(sfc_m_seaice + dm_freeze, min=0.0), sfc_m_seaice)
    return T_out, tc_out, S_out, sc_out, t_ml_out, m_ice_out


def _ogcm_advect_fct_zstar_core(
    q: torch.Tensor,
    q_comp: torch.Tensor,
    f_nl_q: torch.Tensor,
    h_u_edge: torch.Tensor,
    sx_int: torch.Tensor,
    w_star: torch.Tensor,
    h_e: torch.Tensor,
    h_old_z: torch.Tensor,
    h_new_z: torch.Tensor,
    dz_c_int: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
    wet_int_ef: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    w_vor_edge: torch.Tensor,
    active_eoc: torch.Tensor,
    inv_area_c: torch.Tensor,
    q_ref: float,
    dt: float,
    enable_full_redi: bool,
    dt_sub_max: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FESOM2-style 3D Zalesak FCT tracer advection + exact z* stretching + Redi + Kahan.

    References
    ----------
    - Danilov et al. (2017, Geosci. Model Dev., 10, 765-789, FESOM2, Sec. 3.2 & 3.4)
    - Zalesak (1979, J. Comput. Phys., 31, 335-362)
    - Adcroft & Campin (2004, Ocean Modelling, 7, 269-284, z* vertical coordinate)
    """
    from aoba.kernels_physics import _get_ogcm_dc_min_m, resolve_ogcm_fct_dt_max

    dt_max_eff = (
        float(dt_sub_max)
        if dt_sub_max is not None
        else resolve_ogcm_fct_dt_max(_get_ogcm_dc_min_m(inv_dc_edge), float(KAPPA_REDI_HORIZ))
    )
    n_sub = max(1, int(math.ceil(abs(float(dt)) / max(dt_max_eff, 1.0))))
    if n_sub > 1:
        dt_sub = float(dt) / float(n_sub)
        dh_tot = h_new_z - h_old_z
        inv_n = 1.0 / float(n_sub)
        q_cur = q
        qc_cur = q_comp
        for s_i in range(n_sub):
            h0_s = h_old_z if s_i == 0 else (h_old_z + (float(s_i) * inv_n) * dh_tot)
            h1_s = h_new_z if (s_i == n_sub - 1) else (h_old_z + (float(s_i + 1) * inv_n) * dh_tot)
            q_cur, qc_cur = _ogcm_advect_fct_zstar_core(
                q_cur, qc_cur, f_nl_q, h_u_edge, sx_int, w_star, h_e,
                h0_s, h1_s, dz_c_int, inv_dc_edge, wet_cf, wet_ef,
                wet_int_cf, wet_int_ef, c0, c1, eoc, div_w, w_vor_edge,
                active_eoc, inv_area_c, q_ref, dt_sub, enable_full_redi,
                dt_sub_max=dt_max_eff,
            )
        return q_cur, qc_cur
    qp = (q - q_ref) * wet_cf
    h_old_safe = torch.clamp(h_old_z, min=1.0)
    h_new_safe = torch.clamp(h_new_z, min=1.0)
    dh_z = h_new_z - h_old_z

    # 1. Low-order monotone upwind fluxes (horizontal & vertical)
    fl_h = (torch.clamp(h_u_edge, min=0.0) * qp[:, c0] + torch.clamp(h_u_edge, max=0.0) * qp[:, c1]) * wet_ef
    w_int = w_star[1:-1]
    fl_v = torch.where(w_int >= 0.0, w_int * qp[1:], w_int * qp[:-1]) * wet_int_cf

    div_fl_h = (fl_h[:, eoc] * div_w.unsqueeze(0)).sum(dim=-1) * wet_cf
    z_cell = torch.zeros_like(qp[0:1])
    vin_fl = torch.cat([fl_v, z_cell], dim=0) - torch.cat([z_cell, fl_v], dim=0)
    # Exact z* continuity-consistent low-order transported-and-diffused field q_td, bounded by local
    # wet-neighbor stencil so thin ridge cells cannot seed Courant > 1 excursions into FCT bounds.
    qp_td_raw = ((h_old_safe * qp + dt * (-div_fl_h + vin_fl)) / h_new_safe) * wet_cf
    big_st = 1.0e6
    e_st_hi = torch.where(wet_ef > 0.5, torch.maximum(qp[:, c0], qp[:, c1]), torch.full_like(fl_h, -big_st))
    e_st_lo = torch.where(wet_ef > 0.5, torch.minimum(qp[:, c0], qp[:, c1]), torch.full_like(fl_h, +big_st))
    act_st = (active_eoc > 0.5).unsqueeze(0)
    q_st_hi = torch.maximum(qp, torch.where(act_st, e_st_hi[:, eoc], -big_st).max(dim=-1).values)
    q_st_lo = torch.minimum(qp, torch.where(act_st, e_st_lo[:, eoc], +big_st).min(dim=-1).values)
    q_st_up_hi = torch.cat([torch.where(wet_int_cf > 0.5, qp[1:], qp[:-1]), qp[-1:]], dim=0)
    q_st_dn_hi = torch.cat([qp[:1], torch.where(wet_int_cf > 0.5, qp[:-1], qp[1:])], dim=0)
    q_st_hi = torch.maximum(q_st_hi, torch.maximum(q_st_up_hi, q_st_dn_hi))
    q_st_up_lo = torch.cat([torch.where(wet_int_cf > 0.5, qp[1:], qp[:-1]), qp[-1:]], dim=0)
    q_st_dn_lo = torch.cat([qp[:1], torch.where(wet_int_cf > 0.5, qp[:-1], qp[1:])], dim=0)
    q_st_lo = torch.minimum(q_st_lo, torch.minimum(q_st_up_lo, q_st_dn_lo))
    qp_td = torch.clamp(qp_td_raw, q_st_lo, q_st_hi) * wet_cf

    # 2. High-order 2nd-order centered fluxes & anti-diffusive fluxes A = F^H - F^L
    fh_h = (0.5 * h_u_edge * (qp[:, c0] + qp[:, c1])) * wet_ef
    fh_v = (0.5 * w_int * (qp[:-1] + qp[1:])) * wet_int_cf
    ah_e = (fh_h - fl_h) * wet_ef
    av_int = (fh_v - fl_v) * wet_int_cf

    # 3. Local Voronoi + vertical neighborhood extrema (q_min, q_max) from (qp, qp_td)
    q_hi0 = torch.maximum(qp, qp_td)
    q_lo0 = torch.minimum(qp, qp_td)
    # Gather neighbor extrema across edges using wet-masked sentinel
    big_val = 1.0e6
    e_hi = torch.where(wet_ef > 0.5, torch.maximum(q_hi0[:, c0], q_hi0[:, c1]), torch.full_like(ah_e, -big_val))
    e_lo = torch.where(wet_ef > 0.5, torch.minimum(q_lo0[:, c0], q_lo0[:, c1]), torch.full_like(ah_e, +big_val))
    act_e = (active_eoc > 0.5).unsqueeze(0)
    q_max = torch.maximum(q_hi0, torch.where(act_e, e_hi[:, eoc], -big_val).max(dim=-1).values)
    q_min = torch.minimum(q_lo0, torch.where(act_e, e_lo[:, eoc], +big_val).min(dim=-1).values)
    # Include wet vertical neighbors (k-1, k+1)
    q_up_hi = torch.cat([torch.where(wet_int_cf > 0.5, q_hi0[1:], q_hi0[:-1]), q_hi0[-1:]], dim=0)
    q_dn_hi = torch.cat([q_hi0[:1], torch.where(wet_int_cf > 0.5, q_hi0[:-1], q_hi0[1:])], dim=0)
    q_max = torch.maximum(q_max, torch.maximum(q_up_hi, q_dn_hi))
    q_up_lo = torch.cat([torch.where(wet_int_cf > 0.5, q_lo0[1:], q_lo0[:-1]), q_lo0[-1:]], dim=0)
    q_dn_lo = torch.cat([q_lo0[:1], torch.where(wet_int_cf > 0.5, q_lo0[:-1], q_lo0[1:])], dim=0)
    q_min = torch.minimum(q_min, torch.minimum(q_up_lo, q_dn_lo))

    # 4. Zalesak (1979) P^+, P^-, Q^+, Q^-, R^+, R^- and face limiters C_h, C_v in [0, 1]
    # Note: div_w > 0 means edge points OUT of cell i, so incoming anti-diffusive flux is -ah_e * div_w > 0
    a_in_h = -(ah_e[:, eoc] * div_w.unsqueeze(0))
    p_plus_h = torch.clamp(a_in_h, min=0.0).sum(dim=-1)
    p_minus_h = torch.clamp(-a_in_h, min=0.0).sum(dim=-1)
    # Vertical: av_int > 0 flows UPWARD from k+1 into k (into k, out of k+1)
    p_plus_v = torch.cat([torch.clamp(av_int, min=0.0), z_cell], dim=0) + torch.cat([z_cell, torch.clamp(-av_int, min=0.0)], dim=0)
    p_minus_v = torch.cat([torch.clamp(-av_int, min=0.0), z_cell], dim=0) + torch.cat([z_cell, torch.clamp(av_int, min=0.0)], dim=0)

    eps = 1.0e-12
    p_plus = dt * (p_plus_h + p_plus_v) * wet_cf
    p_minus = dt * (p_minus_h + p_minus_v) * wet_cf
    q_plus = h_new_safe * torch.clamp(q_max - qp_td, min=0.0)
    q_minus = h_new_safe * torch.clamp(qp_td - q_min, min=0.0)
    r_plus = torch.where(p_plus > eps, torch.clamp(q_plus / (p_plus + eps), 0.0, 1.0), torch.ones_like(qp))
    r_minus = torch.where(p_minus > eps, torch.clamp(q_minus / (p_minus + eps), 0.0, 1.0), torch.ones_like(qp))
    r_plus = torch.floor(r_plus * 65535.0 + 0.5) * (1.0 / 65535.0)
    r_minus = torch.floor(r_minus * 65535.0 + 0.5) * (1.0 / 65535.0)

    # Edge limiter: ah_e >= 0 flows c0 -> c1 (out of c0, into c1)
    c_lim_h = torch.where(
        ah_e >= 0.0,
        torch.minimum(r_minus[:, c0], r_plus[:, c1]),
        torch.minimum(r_plus[:, c0], r_minus[:, c1]),
    ) * wet_ef
    # Vertical limiter: av_int >= 0 flows k+1 -> k (out of k+1, into k)
    c_lim_v = torch.where(
        av_int >= 0.0,
        torch.minimum(r_minus[1:], r_plus[:-1]),
        torch.minimum(r_plus[1:], r_minus[:-1]),
    ) * wet_int_cf

    f_adv_h = fl_h + c_lim_h * ah_e
    f_adv_v = fl_v + c_lim_v * av_int

    # 5. Full Rotated Redi Diffusion & KPP Non-Local Flux (identical to standard path)
    dq_dx = ((qp[:, c1] - qp[:, c0]) * inv_dc_edge.unsqueeze(0)) * wet_ef
    if enable_full_redi:
        dq_dz_c = ((qp[1:] - qp[:-1]) / dz_c_int) * wet_int_cf
        dq_dz_e = 0.5 * (dq_dz_c[:, c0] + dq_dz_c[:, c1]) * wet_int_ef
        sx_dqdz_int = sx_int * dq_dz_e
        z_row = torch.zeros_like(dq_dx[0:1])
        both_wet_int = torch.cat([z_row, wet_int_ef[:-1] * wet_int_ef[1:], z_row], dim=0)
        sx_dqdz_lay = 0.5 * (torch.cat([sx_dqdz_int, z_row], dim=0) + torch.cat([z_row, sx_dqdz_int], dim=0)) * both_wet_int
        lim_sx = 0.85 * torch.abs(dq_dx)
        sx_dqdz_eff = torch.clamp(sx_dqdz_lay, -lim_sx, lim_sx)
        f_dif = -KAPPA_REDI_HORIZ * h_e * (dq_dx + sx_dqdz_eff) * wet_ef

        dq_dx_int = 0.5 * (dq_dx[:-1] + dq_dx[1:]) * wet_int_ef
        s_dqdx_ew = (sx_int * dq_dx_int) * w_vor_edge.unsqueeze(0)
        s_dot_gradq = (s_dqdx_ew[:, eoc] * active_eoc.unsqueeze(0)).sum(dim=-1) * inv_area_c.unsqueeze(0)
        f_v_redi_cross = (KAPPA_REDI_HORIZ * s_dot_gradq) * wet_int_cf
    else:
        f_dif = -KAPPA_REDI_HORIZ * h_e * dq_dx * wet_ef
        f_v_redi_cross = torch.zeros_like(f_nl_q)

    f_tot_h = f_adv_h + f_dif
    div_h = (f_tot_h[:, eoc] * div_w.unsqueeze(0)).sum(dim=-1) * wet_cf

    h_min_int = torch.minimum(h_new_safe[:-1], h_new_safe[1:])
    q_span = torch.abs(qp[1:] - qp[:-1])
    f_nl_cap = 0.25 * h_min_int * q_span / max(dt, 1.0)
    f_v_redi_lim = torch.clamp(f_v_redi_cross, -f_nl_cap, f_nl_cap) * wet_int_cf
    f_nl_lim = torch.clamp(f_nl_q, -f_nl_cap, f_nl_cap) * wet_int_cf

    f_v_tot = f_adv_v + f_v_redi_lim + f_nl_lim
    v_inflow = torch.cat([f_v_tot, z_cell], dim=0) - torch.cat([z_cell, f_v_tot], dim=0)

    # Exact z* flux-form update: h_new * q_new = h_old * q_old + dt * (-div_h + v_inflow)
    # -> dq = (dt * (-div_h + v_inflow) - dh_z * qp) / h_new_safe (exact constancy & conservation!)
    dq_fct = ((dt * (-div_h + v_inflow) - dh_z * qp) / h_new_safe) * wet_cf
    return _kahan_add(q, dq_fct, q_comp)


def _ogcm_advect_redi_core(
    q: torch.Tensor,
    q_comp: torch.Tensor,
    f_nl_q: torch.Tensor,
    h_u_edge: torch.Tensor,
    sx_int: torch.Tensor,
    w_vel: torch.Tensor,
    h_e: torch.Tensor,
    h_c_safe: torch.Tensor,
    h0_new: torch.Tensor,
    dh0_eff: torch.Tensor,
    dz_c_int: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
    wet_int_ef: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    w_vor_edge: torch.Tensor,
    active_eoc: torch.Tensor,
    inv_area_c: torch.Tensor,
    q_ref: float,
    dt: float,
    enable_full_redi: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor 3D anomaly-form tracer advection + full rotated Redi + KPP non-local flux + Kahan."""
    qp = q - q_ref
    dq_dx = ((qp[:, c1] - qp[:, c0]) * inv_dc_edge.unsqueeze(0)) * wet_ef
    f_adv = torch.clamp(h_u_edge, min=0.0) * qp[:, c0] + torch.clamp(h_u_edge, max=0.0) * qp[:, c1]

    if enable_full_redi:
        dq_dz_c = ((qp[1:] - qp[:-1]) / dz_c_int) * wet_int_cf
        dq_dz_e = 0.5 * (dq_dz_c[:, c0] + dq_dz_c[:, c1]) * wet_int_ef
        sx_dqdz_int = sx_int * dq_dz_e
        z_row = torch.zeros_like(dq_dx[0:1])
        both_wet_int = torch.cat([z_row, wet_int_ef[:-1] * wet_int_ef[1:], z_row], dim=0)
        sx_dqdz_lay = 0.5 * (torch.cat([sx_dqdz_int, z_row], dim=0) + torch.cat([z_row, sx_dqdz_int], dim=0)) * both_wet_int
        lim_sx = 0.85 * torch.abs(dq_dx)
        sx_dqdz_eff = torch.clamp(sx_dqdz_lay, -lim_sx, lim_sx)
        f_dif = -KAPPA_REDI_HORIZ * h_e * (dq_dx + sx_dqdz_eff) * wet_ef

        dq_dx_int = 0.5 * (dq_dx[:-1] + dq_dx[1:]) * wet_int_ef
        s_dqdx_ew = (sx_int * dq_dx_int) * w_vor_edge.unsqueeze(0)
        s_dot_gradq = (s_dqdx_ew[:, eoc] * active_eoc.unsqueeze(0)).sum(dim=-1) * inv_area_c.unsqueeze(0)
        f_v_redi_cross = (KAPPA_REDI_HORIZ * s_dot_gradq) * wet_int_cf
    else:
        f_dif = -KAPPA_REDI_HORIZ * h_e * dq_dx * wet_ef
        f_v_redi_cross = torch.zeros_like(f_nl_q)

    f_tot = f_adv + f_dif
    div_h = (f_tot[:, eoc] * div_w.unsqueeze(0)).sum(dim=-1) * wet_cf

    w_int = w_vel[1:-1]
    f_v_adv = torch.where(w_int >= 0.0, w_int * qp[1:], w_int * qp[:-1]) * wet_int_cf
    h_min_int = torch.minimum(h_c_safe[:-1], h_c_safe[1:])
    q_span = torch.abs(qp[1:] - qp[:-1])
    f_nl_cap = 0.25 * h_min_int * q_span / max(dt, 1.0)
    f_v_redi_lim = torch.clamp(f_v_redi_cross, -f_nl_cap, f_nl_cap) * wet_int_cf
    f_nl_lim = torch.clamp(f_nl_q, -f_nl_cap, f_nl_cap) * wet_int_cf

    f_v_int = f_v_adv + f_v_redi_lim + f_nl_lim
    z_cell = torch.zeros_like(q[0:1])
    v_inflow = torch.cat([f_v_int, z_cell], dim=0) - torch.cat([z_cell, f_v_int], dim=0)

    dq_sub = (dt / h_c_safe[1:]) * (-div_h[1:] + v_inflow[1:])
    dq_0 = (dt * (-div_h[0] + v_inflow[0]) - dh0_eff * qp[0]) / h0_new
    dq_adv = torch.cat([dq_0.unsqueeze(0), dq_sub], dim=0) * wet_cf
    return _kahan_add(q, dq_adv, q_comp)


def _ogcm_advect_fct_zstar_batch(
    q: torch.Tensor,
    q_comp: torch.Tensor,
    f_nl_q: torch.Tensor,
    h_u_edge: torch.Tensor,
    sx_int: torch.Tensor,
    w_star: torch.Tensor,
    h_e: torch.Tensor,
    h_old_z: torch.Tensor,
    h_new_z: torch.Tensor,
    dz_c_int: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
    wet_int_ef: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    w_vor_edge: torch.Tensor,
    active_eoc: torch.Tensor,
    inv_area_c: torch.Tensor,
    q_ref: torch.Tensor,
    dt: float,
    enable_full_redi: bool,
    dt_sub_max: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched `[B, nzo, nc]` FESOM2-style 3D Zalesak FCT + exact z* + Redi + Kahan."""
    from aoba.kernels_physics import _get_ogcm_dc_min_m, resolve_ogcm_fct_dt_max

    dt_max_eff = (
        float(dt_sub_max)
        if dt_sub_max is not None
        else resolve_ogcm_fct_dt_max(_get_ogcm_dc_min_m(inv_dc_edge), float(KAPPA_REDI_HORIZ))
    )
    n_sub = max(1, int(math.ceil(abs(float(dt)) / max(dt_max_eff, 1.0))))
    if n_sub > 1:
        dt_sub = float(dt) / float(n_sub)
        dh_tot = h_new_z - h_old_z
        inv_n = 1.0 / float(n_sub)
        q_cur = q
        qc_cur = q_comp
        for s_i in range(n_sub):
            h0_s = h_old_z if s_i == 0 else (h_old_z + (float(s_i) * inv_n) * dh_tot)
            h1_s = h_new_z if (s_i == n_sub - 1) else (h_old_z + (float(s_i + 1) * inv_n) * dh_tot)
            q_cur, qc_cur = _ogcm_advect_fct_zstar_batch(
                q_cur, qc_cur, f_nl_q, h_u_edge, sx_int, w_star, h_e,
                h0_s, h1_s, dz_c_int, inv_dc_edge, wet_cf, wet_ef,
                wet_int_cf, wet_int_ef, c0, c1, eoc, div_w, w_vor_edge,
                active_eoc, inv_area_c, q_ref, dt_sub, enable_full_redi,
                dt_sub_max=dt_max_eff,
            )
        return q_cur, qc_cur
    wet_cf_b = wet_cf.unsqueeze(0)
    wet_ef_b = wet_ef.unsqueeze(0)
    wet_ic_b = wet_int_cf.unsqueeze(0)
    wet_ie_b = wet_int_ef.unsqueeze(0)

    qp = (q - q_ref) * wet_cf_b
    h_old_safe = torch.clamp(h_old_z, min=1.0).unsqueeze(0)
    h_new_safe = torch.clamp(h_new_z, min=1.0).unsqueeze(0)
    dh_z = (h_new_z - h_old_z).unsqueeze(0)
    hu_b = h_u_edge.unsqueeze(0)
    w_int = w_star[1:-1].unsqueeze(0)

    fl_h = (torch.clamp(hu_b, min=0.0) * qp[:, :, c0] + torch.clamp(hu_b, max=0.0) * qp[:, :, c1]) * wet_ef_b
    fl_v = torch.where(w_int >= 0.0, w_int * qp[:, 1:], w_int * qp[:, :-1]) * wet_ic_b

    div_w_b = div_w.unsqueeze(0).unsqueeze(0)
    div_fl_h = (fl_h[:, :, eoc] * div_w_b).sum(dim=-1) * wet_cf_b
    z_cell = torch.zeros_like(qp[:, 0:1])
    vin_fl = torch.cat([fl_v, z_cell], dim=1) - torch.cat([z_cell, fl_v], dim=1)
    qp_td_raw = ((h_old_safe * qp + dt * (-div_fl_h + vin_fl)) / h_new_safe) * wet_cf_b
    big_st = 1.0e6
    e_st_hi = torch.where(wet_ef_b > 0.5, torch.maximum(qp[:, :, c0], qp[:, :, c1]), torch.full_like(fl_h, -big_st))
    e_st_lo = torch.where(wet_ef_b > 0.5, torch.minimum(qp[:, :, c0], qp[:, :, c1]), torch.full_like(fl_h, +big_st))
    act_st_b = (active_eoc > 0.5).unsqueeze(0).unsqueeze(0)
    q_st_hi = torch.maximum(qp, torch.where(act_st_b, e_st_hi[:, :, eoc], -big_st).max(dim=-1).values)
    q_st_lo = torch.minimum(qp, torch.where(act_st_b, e_st_lo[:, :, eoc], +big_st).min(dim=-1).values)
    q_st_up_hi = torch.cat([torch.where(wet_ic_b > 0.5, qp[:, 1:], qp[:, :-1]), qp[:, -1:]], dim=1)
    q_st_dn_hi = torch.cat([qp[:, :1], torch.where(wet_ic_b > 0.5, qp[:, :-1], qp[:, 1:])], dim=1)
    q_st_hi = torch.maximum(q_st_hi, torch.maximum(q_st_up_hi, q_st_dn_hi))
    q_st_up_lo = torch.cat([torch.where(wet_ic_b > 0.5, qp[:, 1:], qp[:, :-1]), qp[:, -1:]], dim=1)
    q_st_dn_lo = torch.cat([qp[:, :1], torch.where(wet_ic_b > 0.5, qp[:, :-1], qp[:, 1:])], dim=1)
    q_st_lo = torch.minimum(q_st_lo, torch.minimum(q_st_up_lo, q_st_dn_lo))
    qp_td = torch.clamp(qp_td_raw, q_st_lo, q_st_hi) * wet_cf_b

    fh_h = (0.5 * hu_b * (qp[:, :, c0] + qp[:, :, c1])) * wet_ef_b
    fh_v = (0.5 * w_int * (qp[:, :-1] + qp[:, 1:])) * wet_ic_b
    ah_e = (fh_h - fl_h) * wet_ef_b
    av_int = (fh_v - fl_v) * wet_ic_b

    q_hi0 = torch.maximum(qp, qp_td)
    q_lo0 = torch.minimum(qp, qp_td)
    big_val = 1.0e6
    e_hi = torch.where(wet_ef_b > 0.5, torch.maximum(q_hi0[:, :, c0], q_hi0[:, :, c1]), torch.full_like(ah_e, -big_val))
    e_lo = torch.where(wet_ef_b > 0.5, torch.minimum(q_lo0[:, :, c0], q_lo0[:, :, c1]), torch.full_like(ah_e, +big_val))
    act_e_b = (active_eoc > 0.5).unsqueeze(0).unsqueeze(0)
    q_max = torch.maximum(q_hi0, torch.where(act_e_b, e_hi[:, :, eoc], -big_val).max(dim=-1).values)
    q_min = torch.minimum(q_lo0, torch.where(act_e_b, e_lo[:, :, eoc], +big_val).min(dim=-1).values)

    q_up_hi = torch.cat([torch.where(wet_ic_b > 0.5, q_hi0[:, 1:], q_hi0[:, :-1]), q_hi0[:, -1:]], dim=1)
    q_dn_hi = torch.cat([q_hi0[:, :1], torch.where(wet_ic_b > 0.5, q_hi0[:, :-1], q_hi0[:, 1:])], dim=1)
    q_max = torch.maximum(q_max, torch.maximum(q_up_hi, q_dn_hi))
    q_up_lo = torch.cat([torch.where(wet_ic_b > 0.5, q_lo0[:, 1:], q_lo0[:, :-1]), q_lo0[:, -1:]], dim=1)
    q_dn_lo = torch.cat([q_lo0[:, :1], torch.where(wet_ic_b > 0.5, q_lo0[:, :-1], q_lo0[:, 1:])], dim=1)
    q_min = torch.minimum(q_min, torch.minimum(q_up_lo, q_dn_lo))

    a_in_h = -(ah_e[:, :, eoc] * div_w_b)
    p_plus_h = torch.clamp(a_in_h, min=0.0).sum(dim=-1)
    p_minus_h = torch.clamp(-a_in_h, min=0.0).sum(dim=-1)
    p_plus_v = torch.cat([torch.clamp(av_int, min=0.0), z_cell], dim=1) + torch.cat([z_cell, torch.clamp(-av_int, min=0.0)], dim=1)
    p_minus_v = torch.cat([torch.clamp(-av_int, min=0.0), z_cell], dim=1) + torch.cat([z_cell, torch.clamp(av_int, min=0.0)], dim=1)

    eps = 1.0e-12
    p_plus = dt * (p_plus_h + p_plus_v) * wet_cf_b
    p_minus = dt * (p_minus_h + p_minus_v) * wet_cf_b
    q_plus = h_new_safe * torch.clamp(q_max - qp_td, min=0.0)
    q_minus = h_new_safe * torch.clamp(qp_td - q_min, min=0.0)
    r_plus = torch.where(p_plus > eps, torch.clamp(q_plus / (p_plus + eps), 0.0, 1.0), torch.ones_like(qp))
    r_minus = torch.where(p_minus > eps, torch.clamp(q_minus / (p_minus + eps), 0.0, 1.0), torch.ones_like(qp))
    r_plus = torch.floor(r_plus * 65535.0 + 0.5) * (1.0 / 65535.0)
    r_minus = torch.floor(r_minus * 65535.0 + 0.5) * (1.0 / 65535.0)

    c_lim_h = torch.where(
        ah_e >= 0.0,
        torch.minimum(r_minus[:, :, c0], r_plus[:, :, c1]),
        torch.minimum(r_plus[:, :, c0], r_minus[:, :, c1]),
    ) * wet_ef_b
    c_lim_v = torch.where(
        av_int >= 0.0,
        torch.minimum(r_minus[:, 1:], r_plus[:, :-1]),
        torch.minimum(r_plus[:, 1:], r_minus[:, :-1]),
    ) * wet_ic_b

    f_adv_h = fl_h + c_lim_h * ah_e
    f_adv_v = fl_v + c_lim_v * av_int

    dq_dx = ((qp[:, :, c1] - qp[:, :, c0]) * inv_dc_edge.unsqueeze(0).unsqueeze(0)) * wet_ef_b
    if enable_full_redi:
        dq_dz_c = ((qp[:, 1:] - qp[:, :-1]) / dz_c_int.unsqueeze(0)) * wet_ic_b
        dq_dz_e = 0.5 * (dq_dz_c[:, :, c0] + dq_dz_c[:, :, c1]) * wet_ie_b
        sx_dqdz_int = sx_int.unsqueeze(0) * dq_dz_e
        z_row = torch.zeros_like(dq_dx[:, 0:1])
        z_row_wet = torch.zeros_like(wet_int_ef[0:1])
        both_wet_int = torch.cat([z_row_wet, wet_int_ef[:-1] * wet_int_ef[1:], z_row_wet], dim=0).unsqueeze(0)
        sx_dqdz_lay = 0.5 * (torch.cat([sx_dqdz_int, z_row], dim=1) + torch.cat([z_row, sx_dqdz_int], dim=1)) * both_wet_int
        lim_sx = 0.85 * torch.abs(dq_dx)
        sx_dqdz_eff = torch.clamp(sx_dqdz_lay, -lim_sx, lim_sx)
        f_dif = -KAPPA_REDI_HORIZ * h_e.unsqueeze(0) * (dq_dx + sx_dqdz_eff) * wet_ef_b

        dq_dx_int = 0.5 * (dq_dx[:, :-1] + dq_dx[:, 1:]) * wet_ie_b
        s_dqdx_ew = (sx_int.unsqueeze(0) * dq_dx_int) * w_vor_edge.unsqueeze(0).unsqueeze(0)
        s_dot_gradq = (s_dqdx_ew[:, :, eoc] * active_eoc.unsqueeze(0).unsqueeze(0)).sum(dim=-1) * inv_area_c.unsqueeze(0).unsqueeze(0)
        f_v_redi_cross = (KAPPA_REDI_HORIZ * s_dot_gradq) * wet_ic_b
    else:
        f_dif = -KAPPA_REDI_HORIZ * h_e.unsqueeze(0) * dq_dx * wet_ef_b
        f_v_redi_cross = torch.zeros_like(f_nl_q)

    f_tot_h = f_adv_h + f_dif
    div_h = (f_tot_h[:, :, eoc] * div_w_b).sum(dim=-1) * wet_cf_b

    h_min_int = torch.minimum(h_new_safe[:, :-1], h_new_safe[:, 1:])
    q_span = torch.abs(qp[:, 1:] - qp[:, :-1])
    f_nl_cap = 0.25 * h_min_int * q_span / max(dt, 1.0)
    f_v_redi_lim = torch.clamp(f_v_redi_cross, -f_nl_cap, f_nl_cap) * wet_ic_b
    f_nl_lim = torch.clamp(f_nl_q, -f_nl_cap, f_nl_cap) * wet_ic_b

    f_v_tot = f_adv_v + f_v_redi_lim + f_nl_lim
    v_inflow = torch.cat([f_v_tot, z_cell], dim=1) - torch.cat([z_cell, f_v_tot], dim=1)

    dq_fct = ((dt * (-div_h + v_inflow) - dh_z * qp) / h_new_safe) * wet_cf_b
    return _kahan_add(q, dq_fct, q_comp)


def _ogcm_advect_redi_batch(
    q: torch.Tensor,
    q_comp: torch.Tensor | None,
    f_nl_q: torch.Tensor | None,
    h_u_edge: torch.Tensor,
    sx_int: torch.Tensor,
    w_vel: torch.Tensor,
    h_e: torch.Tensor,
    h_c_safe: torch.Tensor,
    h0_new: torch.Tensor,
    dh0_eff: torch.Tensor,
    dz_c_int: torch.Tensor,
    inv_dc_edge: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_cf: torch.Tensor,
    wet_int_ef: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    eoc: torch.Tensor,
    div_w: torch.Tensor,
    w_vor_edge: torch.Tensor,
    active_eoc: torch.Tensor,
    inv_area_c: torch.Tensor,
    q_ref: torch.Tensor,
    dt: float,
    enable_full_redi: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched `[B, nzo, nc]` 3D anomaly-form tracer advection + full rotated Redi + KPP non-local + Kahan."""
    wet_cf_b = wet_cf.unsqueeze(0)
    wet_ef_b = wet_ef.unsqueeze(0)
    wet_ic_b = wet_int_cf.unsqueeze(0)
    wet_ie_b = wet_int_ef.unsqueeze(0)
    hu_b = h_u_edge.unsqueeze(0)

    qp = q - q_ref
    dq_dx = ((qp[:, :, c1] - qp[:, :, c0]) * inv_dc_edge.unsqueeze(0).unsqueeze(0)) * wet_ef_b
    f_adv = torch.clamp(hu_b, min=0.0) * qp[:, :, c0] + torch.clamp(hu_b, max=0.0) * qp[:, :, c1]

    w_int = w_vel[1:-1].unsqueeze(0)
    f_v_int = torch.where(w_int >= 0.0, w_int * qp[:, 1:], w_int * qp[:, :-1]) * wet_ic_b

    h_min_int = torch.minimum(h_c_safe[:-1], h_c_safe[1:]).unsqueeze(0)
    q_span = torch.abs(qp[:, 1:] - qp[:, :-1])
    f_nl_cap = 0.25 * h_min_int * q_span / max(dt, 1.0)
    if enable_full_redi:
        dq_dz_c = ((qp[:, 1:] - qp[:, :-1]) / dz_c_int.unsqueeze(0)) * wet_ic_b
        dq_dz_e = 0.5 * (dq_dz_c[:, :, c0] + dq_dz_c[:, :, c1]) * wet_ie_b
        sx_dqdz_int = sx_int.unsqueeze(0) * dq_dz_e
        z_row = torch.zeros_like(dq_dx[:, 0:1])
        z_row_wet = torch.zeros_like(wet_int_ef[0:1])
        both_wet_int = torch.cat([z_row_wet, wet_int_ef[:-1] * wet_int_ef[1:], z_row_wet], dim=0).unsqueeze(0)
        sx_dqdz_lay = 0.5 * (torch.cat([sx_dqdz_int, z_row], dim=1) + torch.cat([z_row, sx_dqdz_int], dim=1)) * both_wet_int
        lim_sx = 0.85 * torch.abs(dq_dx)
        sx_dqdz_eff = torch.clamp(sx_dqdz_lay, -lim_sx, lim_sx)
        f_dif = -KAPPA_REDI_HORIZ * h_e.unsqueeze(0) * (dq_dx + sx_dqdz_eff) * wet_ef_b

        dq_dx_int = 0.5 * (dq_dx[:, :-1] + dq_dx[:, 1:]) * wet_ie_b
        s_dqdx_ew = (sx_int.unsqueeze(0) * dq_dx_int) * w_vor_edge.unsqueeze(0).unsqueeze(0)
        s_dot_gradq = (s_dqdx_ew[:, :, eoc] * active_eoc.unsqueeze(0).unsqueeze(0)).sum(dim=-1) * inv_area_c.unsqueeze(0).unsqueeze(0)
        f_v_redi_lim = torch.clamp((KAPPA_REDI_HORIZ * s_dot_gradq) * wet_ic_b, -f_nl_cap, f_nl_cap) * wet_ic_b
        f_v_int = f_v_int + f_v_redi_lim
    else:
        f_dif = -KAPPA_REDI_HORIZ * h_e.unsqueeze(0) * dq_dx * wet_ef_b

    f_tot = f_adv + f_dif
    div_h = (f_tot[:, :, eoc] * div_w.unsqueeze(0).unsqueeze(0)).sum(dim=-1) * wet_cf_b

    if f_nl_q is not None:
        f_v_int = f_v_int + torch.clamp(f_nl_q, -f_nl_cap, f_nl_cap) * wet_ic_b

    z_cell = torch.zeros_like(q[:, 0:1])
    v_inflow = torch.cat([f_v_int, z_cell], dim=1) - torch.cat([z_cell, f_v_int], dim=1)

    dq_sub = (dt / h_c_safe[1:].unsqueeze(0)) * (-div_h[:, 1:] + v_inflow[:, 1:])
    dq_0 = (dt * (-div_h[:, 0] + v_inflow[:, 0]) - dh0_eff.unsqueeze(0) * qp[:, 0]) / h0_new.unsqueeze(0)
    dq_adv = torch.cat([dq_0.unsqueeze(1), dq_sub], dim=1) * wet_cf_b
    if q_comp is None:
        return q + dq_adv, dq_adv
    return _kahan_add(q, dq_adv, q_comp)


def _diagnose_kpp_and_vertical_mixing(
    T: torch.Tensor,
    S: torch.Tensor,
    rho_anom: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    u_star_o: torch.Tensor,
    b0_sfc: torch.Tensor,
    wt_sfc: torch.Tensor,
    ws_sfc: torch.Tensor,
    ogcm: OceanOGCMState,
    mesh: SCVTMesh,
    is_ocean: torch.Tensor,
    cache: dict | None = None,
    enable_tidal_mixing: bool = True,
    s2_edge_c: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Diagnose KPP boundary layer, non-local convective fluxes, Ri shear mixing, and tidal mixing.

    References
    ----------
    - Large, McWilliams, & Doney (1994, Rev. Geophys., 32, Eqs. 19-28): KPP bulk Richardson
      boundary-layer depth `h_BL`, cubic shape `G(sigma)`, non-local convective transport
      `gamma_T, gamma_S`, and interior gradient-Ri shear instability mixing.
    - St. Laurent, Simmons, & Jayne (2002) & Simmons et al. (2004, Ocean Modelling, 6, Eqs. 3-6):
      Bottom-intensified topographic internal-tide diapycnal diffusivity from `|grad H|`.

    Returns
    -------
    kv_total : [N_zo-1, N_cells]  Vertical tracer diffusivity (excl. Redi S^2) [m^2 s^-1]
    av_total : [N_zo-1, N_cells]  Vertical momentum viscosity [m^2 s^-1]
    h_bl     : [N_cells]          Diagnosed KPP boundary-layer depth [m]
    f_nl_t   : [N_zo-1, N_cells]  Upward KPP non-local heat flux at interior interfaces [K m s^-1]
    f_nl_s   : [N_zo-1, N_cells]  Upward KPP non-local salt flux at interior interfaces [psu m s^-1]
    """
    if cache is None:
        cache = _get_ogcm_static_cache(ogcm, mesh, is_ocean)
    kv_tide_in = cache["kv_tide_num"] if enable_tidal_mixing else torch.zeros_like(cache["kv_tide_num"])
    if (
        get_active_gpu_backend(T.device) in ("mps", "cuda")
        and T.dtype == torch.float32
        and 2 <= int(ogcm.nz_ocn) <= 64
        and not T.requires_grad
    ):
        return dispatch_ogcm_kpp_vdiff_metal(
            T=T, S=S, u_cell=u_cell, v_cell=v_cell,
            u_star_o=u_star_o, b0_sfc=b0_sfc, wt_sfc=wt_sfc, ws_sfc=ws_sfc,
            wet_cf=cache["wet_cf"], wet_int_cf=cache["wet_int_cf"],
            h_c=ogcm.h_c, dz_c_int=cache["dz_c_int"],
            z_c=ogcm.z_c, z_int_m=ogcm.z_w[1:-1],
            h_col_kpp=cache["h_col_kpp"], h_col_safe=cache["h_col_safe"],
            f_abs=cache["f_abs"], kv_bg=cache["kv_bg"], kv_tide_num=kv_tide_in,
            kpp_ri_crit=KPP_RI_CRIT, kpp_kv_max=KPP_KV_MAX, kpp_cs_nl=KPP_CS_NONLOCAL,
            shear_ri_0=SHEAR_RI_0, shear_nu_0=SHEAR_NU_0, kpp_pp_tail_nu0=KPP_PP_TAIL_NU0,
            tidal_kv_max=TIDAL_KV_MAX, kappa_v_conv=KAPPA_V_CONV, a_v_mom=A_V_MOM,
            t_ref_eos=T_REF_EOS_K, s_ref_psu=S_REF_PSU,
            eos_a0=EOS_ALPHA0, eos_at=EOS_ALPHA_T, eos_az=EOS_ALPHA_Z, eos_as=EOS_ALPHA_S,
            eos_b0=EOS_BETA0,
            s2_edge_c=s2_edge_c,
        )
    kpp_fn = maybe_cuda_compile(_ogcm_kpp_mixing_core, device=T.device)
    return kpp_fn(
        T, S, u_cell, v_cell, u_star_o, b0_sfc, wt_sfc, ws_sfc,
        ogcm.wet_c, cache["wet_int_c"], cache["wet_int_cf"], ogcm.h_c,
        cache["dz_c_int"], ogcm.z_c.unsqueeze(1), ogcm.z_w[1:-1].unsqueeze(1),
        cache["is_ocn_f"], cache["h_col_kpp"], cache["h_col_safe"],
        cache["f_abs"], cache["kv_bg"], kv_tide_in, s2_edge_c,
    )


def step_ogcm_voronoi(
    ogcm: OceanOGCMState,
    sfc: SurfaceState,
    mesh: SCVTMesh,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    f_seaice: torch.Tensor,
    evap_cell: torch.Tensor,
    precip_cell: torch.Tensor,
    runoff_total: torch.Tensor,
    runoff_glacier: torch.Tensor,
    dt: float,
    enable_seaice_drift: bool = True,
    enable_seaice_fct: bool = False,
    sw_net_ocn: torch.Tensor | None = None,
    sw_par_ocn: torch.Tensor | None = None,
    u10_ocn: torch.Tensor | None = None,
    co2_ppmv: float = 284.3,
    river_mouth_flux: torch.Tensor | None = None,
    enable_fct_zstar: bool = False,
    enable_ws3_vertical_momentum: bool = False,
    enable_scale_aware_gm: bool = True,
    enable_scale_aware_redi: bool = False,
    enable_submeso: bool = True,
    enable_tidal_mixing: bool = True,
    enable_o2_omz: bool = False,
    enable_marine_microbial_loop: bool = False,
    marine_microbe_quasi_steady: bool = False,
    langmuir_fac: torch.Tensor | None = None,
    deep_tracer_accel: float = 1.0,
    step_bgc: bool = True,
    dt_bgc_scale: float = 1.0,
    bgc_stride: int = 1,
    allow_cuda_graph: bool = True,
    gm_fn10_gamma: float = 1.6,
    gm_eddy_tau_days: float = 540.0,
) -> None:
    """Advance 3D SCVT Voronoi OGCM (`temp`, `sal`, `u_edge`, `eta`) & dynamic sea ice by `dt` [s].

    Synchronizes Layer 0 `ogcm.temp[0]` with `sfc.t_ocean_ml` (incorporating surface radiative
    and turbulent heating already applied by `step_surface`) and returns updated `sfc.t_ocean_ml`
    and `sfc.m_seaice` conserving global enthalpy, salt, and sea-ice mass.

    When ``deep_tracer_accel > 1.0`` (offline deep-ocean spin-up only; Bryan, 1984, JPO 14, 666-673),
    applies a smooth cosine depth-dependent tracer acceleration ``alpha(z)`` rising from ``1.0``
    above 300 m to ``deep_tracer_accel`` below 1500 m while keeping upper-ocean dynamics, sea ice,
    and air-sea fluxes strictly synchronous (``1.0x``).

    When ``bgc_stride > 1`` and BGC is enabled, accumulates exact time-averaged layer transport
    fluxes (``h_u_edge``, ``w_star``/``w_vel``, ``sx_int``, ``kv``, surface PAR/wind/sea-ice)
    and stores the initial ``h*_old`` across ``bgc_stride`` consecutive OGCM steps so the
    telescoping ``z*`` continuity identity closes to machine precision over ``K * dt``.
    """
    dev = ogcm.temp.device
    dtype = ogcm.temp.dtype
    nzo = ogcm.nz_ocn
    nc = mesh.n_cells
    ne = mesh.n_edges

    _st_ver = int(getattr(sfc, "_surf_type_version", 0))
    _sc = getattr(ogcm, "_static_cache", None)
    if (
        _sc is not None
        and _sc.get("device") == dev
        and _sc.get("dtype") == dtype
        and _sc.get("bathym_slope_id") == id(ogcm.bathym_slope)
        and _sc.get("surf_type_version") == _st_ver
        and isinstance(_sc.get("is_ocean"), torch.Tensor)
    ):
        cache = _sc
        is_ocean = cache["is_ocean"]
    else:
        cache = _get_ogcm_static_cache(ogcm, mesh, (sfc.surf_type == SURF_OCEAN).contiguous())
        cache["surf_type_version"] = _st_ver
        is_ocean = cache["is_ocean"]

    # Determine exact z*-conservative BGC sub-stepping phase (`bgc_acc_mode`: 0=stride-1,
    # 1=phase-0 capture, 2=intermediate accumulate, 3=final phase average + BGC step).
    bgc_active_any = (ogcm.bgc is not None) and bool(step_bgc)
    bgc_stride_k = max(int(bgc_stride), 1)
    if bgc_active_any and bgc_stride_k > 1:
        phase = int(getattr(ogcm, "_bgc_stride_phase", 0)) % bgc_stride_k
        do_bgc_now = (phase == bgc_stride_k - 1)
        bgc_acc_mode = 1 if phase == 0 else (3 if do_bgc_now else 2)
        acc_spec = (nzo, nc, ne, str(dev), str(dtype))
        acc_store = getattr(ogcm, "_bgc_flux_acc", None)
        if (
            acc_store is None
            or getattr(ogcm, "_bgc_flux_acc_spec", None) != acc_spec
            or not isinstance(acc_store, tuple)
            or len(acc_store) != 10
        ):
            acc_store = (
                torch.zeros((nzo, nc), device=dev, dtype=dtype),      # 0: h_old_z_start
                torch.zeros((nzo, ne), device=dev, dtype=dtype),      # 1: hu_sum
                torch.zeros((nzo + 1, nc), device=dev, dtype=dtype),  # 2: w_sum (w_star or w_vel)
                torch.zeros((nzo - 1, ne), device=dev, dtype=dtype),  # 3: sx_sum
                torch.zeros((nzo - 1, nc), device=dev, dtype=dtype),  # 4: kv_sum
                torch.zeros((nc,), device=dev, dtype=dtype),          # 5: par_sum
                torch.zeros((nc,), device=dev, dtype=dtype),          # 6: u10_sum
                torch.zeros((nc,), device=dev, dtype=dtype),          # 7: fice_sum
                torch.zeros((nc,), device=dev, dtype=dtype),          # 8: dh0_sum
                torch.zeros((nc,), device=dev, dtype=dtype),          # 9: dm_fw_sum
            )
            setattr(ogcm, "_bgc_flux_acc", acc_store)
            setattr(ogcm, "_bgc_flux_acc_spec", acc_spec)
        elif acc_store[0].device != dev or acc_store[0].dtype != dtype:
            acc_store = tuple(t.to(device=dev, dtype=dtype) for t in acc_store)
            setattr(ogcm, "_bgc_flux_acc", acc_store)
            setattr(ogcm, "_bgc_flux_acc_spec", acc_spec)
        bgc_acc_in = acc_store if bgc_acc_mode in (2, 3) else None
    else:
        phase = 0
        do_bgc_now = bgc_active_any
        bgc_acc_mode = 0
        bgc_stride_k = 1
        acc_store = None
        bgc_acc_in = None

    # Keep transient/prognostic CO2 inside the CUDA Graph via a 1-element on-device buffer
    # so varying CO2 never invalidates the captured graph or forces per-step recapture.
    bgc_active = do_bgc_now
    co2_cg_buf = getattr(ogcm, "_cg_co2_buf", None)
    if co2_cg_buf is None or co2_cg_buf.device != dev or co2_cg_buf.dtype != dtype:
        co2_cg_buf = torch.empty((1,), device=dev, dtype=dtype)
        setattr(ogcm, "_cg_co2_buf", co2_cg_buf)
    if isinstance(co2_ppmv, torch.Tensor):
        co2_cg_buf.copy_(co2_ppmv.reshape(1).to(device=dev, dtype=dtype))
    else:
        co2_cg_buf.fill_(float(co2_ppmv))

    _ocn_mem_tight = False
    if dev.type == "cuda" and (int(nzo) * int(nc)) >= 8_000_000 and torch.cuda.is_available():
        try:
            _ocn_mem_gb = float(torch.cuda.get_device_properties(resolve_device_index(dev)).total_memory) / (1024.0 ** 3)
            _ocn_mem_tight = _ocn_mem_gb <= 48.0
        except Exception:
            _ocn_mem_tight = False
    has_bgc_mloop = bool(bgc_active and enable_marine_microbial_loop and ogcm.bgc is not None)
    if allow_cuda_graph and can_use_cuda_graph(dev) and not _ocn_mem_tight and not has_bgc_mloop:
        has_evp = ogcm.seaice_evp is not None
        has_bgc = bgc_active
        has_sw = sw_net_ocn is not None
        has_par = bgc_active_any and (sw_par_ocn is not None)
        has_u10 = bgc_active_any and (u10_ocn is not None)
        has_riv = river_mouth_flux is not None
        has_lang = langmuir_fac is not None
        has_bgc_acc_in = bgc_acc_in is not None
        ret_bgc_acc = bgc_acc_mode in (1, 2)

        if has_bgc and ogcm.bgc is not None and enable_o2_omz and ogcm.bgc.o2 is None:
            # Pre-initialize O2 tensors with map-free AOU-consistent vertical OMZ profile before CUDA Graph capture
            z_2d_o2 = ogcm.z_c.to(device=dev, dtype=dtype).unsqueeze(1)
            o2_raw = (
                250.0
                - 135.0 * torch.exp(-(((z_2d_o2 - 650.0) / 380.0) ** 2))
                - 45.0 * (1.0 - torch.exp(-z_2d_o2 / 1200.0))
            )
            ogcm.bgc.o2 = torch.clamp(o2_raw, min=25.0, max=340.0).expand(nzo, nc).contiguous() * cache["wet_cf"]
            ogcm.bgc.o2_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
            ogcm.bgc.fgo2 = torch.zeros((nc,), device=dev, dtype=dtype)
            ogcm.bgc.denit_moln_m2s = torch.zeros((nc,), device=dev, dtype=dtype)
            ogcm.bgc.omz_col_frac = torch.zeros((nc,), device=dev, dtype=dtype)
            ogcm.bgc.n2fix_moln_m2s = torch.zeros((nc,), device=dev, dtype=dtype)

        if has_bgc and ogcm.bgc is not None:
            if ogcm.bgc.fe is None:
                z_prof_fe = 0.25 + 0.45 * (1.0 - torch.exp(-ogcm.z_c.to(device=dev, dtype=dtype).unsqueeze(1) / 500.0))
                ogcm.bgc.fe = z_prof_fe.expand(nzo, nc).contiguous() * cache["wet_cf"]
                if ogcm.bgc.fe_sfc is not None:
                    ogcm.bgc.fe[0] = torch.clamp(ogcm.bgc.fe_sfc, min=1.0e-4, max=10.0) * cache["wet_cf"][0]
                ogcm.bgc.fe_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
                ogcm.bgc.fe_sfc = ogcm.bgc.fe[0]
            elif ogcm.bgc.fe_comp is None:
                ogcm.bgc.fe_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
            if ogcm.bgc.omega_calc_bot is None:
                ogcm.bgc.omega_calc_bot = torch.full((nc,), 1.5, device=dev, dtype=dtype) * cache["wet_cf"][0]

        if has_bgc and ogcm.bgc is not None:
            from aoba.ocean_bgc import _ensure_bgc_static_cache

            _ensure_bgc_static_cache(ogcm, mesh, cache, enable_o2_omz=bool(enable_o2_omz))
        _get_tau_w_over_h_e(cache, cache["h_e_safe"], cache["wet_ef"])
        _get_is_bot_ef(cache, cache["h_e_safe"], dtype)
        _get_wet_vf(cache, cache["wet_ef"], mesh.edges_on_vert, dtype)
        _get_wet_vf_int(cache, cache["wet_ef"], mesh.edges_on_vert, dtype)
        if enable_fct_zstar and cache.get("frac_below") is None:
            h_below_p = torch.flip(torch.cumsum(torch.flip(ogcm.h_c, dims=[0]), dim=0), dims=[0])
            cache["frac_below"] = ((h_below_p[1:] / cache["h_col_safe"].unsqueeze(0)) * cache["wet_int_cf"]).contiguous()

        has_bgc_fe = has_bgc and (ogcm.bgc is not None) and (ogcm.bgc.fe is not None) and (ogcm.bgc.fe_comp is not None)
        has_bgc_o2 = has_bgc and (ogcm.bgc is not None) and bool(enable_o2_omz) and (ogcm.bgc.o2 is not None)
        use_bgc_packed = bool(has_bgc and has_bgc_fe and dtype == torch.float32 and 2 <= nzo <= 64)
        ocn_gmode = normalize_ocean_grid_mode(getattr(ogcm, "grid_mode", "c"))
        ogcm.grid_mode = ocn_gmode
        has_u_vert = ocn_gmode in ("b", "bc")
        if has_u_vert:
            _prepare_bgrid_static_cache(
                mesh,
                ogcm,
                cache,
                cache["wet_ef"],
                cache["wet_int_ef"],
                cache["h_e_safe"],
                cache["tau_w_over_h_e"],
                C_DRAG_BOT,
                compact_gpu_bc=(ocn_gmode == "bc"),
            )
            if ogcm.u_vert_xyz is None:
                ogcm.u_vert_xyz = reconstruct_vert_xyz_from_edges(mesh, ogcm.u_edge, cache["wet_ef"])
        if ogcm.swe_seaice_prev is None:
            ogcm.swe_seaice_prev = sfc.swe_seaice.clone()
        has_eddy_cg = float(gm_fn10_gamma) > 0.0
        if has_eddy_cg and ogcm.e_eddy is None:
            rho_a0 = compute_seawater_density_anomaly(ogcm.temp, ogcm.sal, ogcm.z_c.unsqueeze(1))
            ogcm.e_eddy = diagnose_equilibrium_eddy_energy(
                rho_a0, ogcm.z_c, ogcm.h_c, cache["wet_cf"], cache["wet_ef"], mesh, cache=cache,
            )

        live_in: list[torch.Tensor] = [
            ogcm.temp, ogcm.sal, ogcm.t_comp, ogcm.s_comp,
            ogcm.u_edge, ogcm.u_baro, ogcm.eta, ogcm.m_seaice_prev,
            sfc.t_ocean_ml, sfc.m_seaice, sfc.swe_seaice,
            tau_x_sfc, tau_y_sfc, f_seaice, evap_cell, precip_cell,
            runoff_total, runoff_glacier,
        ]
        if has_sw:
            assert sw_net_ocn is not None
            live_in.append(sw_net_ocn)
        if has_par:
            assert sw_par_ocn is not None
            live_in.append(sw_par_ocn)
        if has_u10:
            assert u10_ocn is not None
            live_in.append(u10_ocn)
        if has_riv:
            assert river_mouth_flux is not None
            live_in.append(river_mouth_flux)
        if has_lang:
            assert langmuir_fac is not None
            live_in.append(langmuir_fac)
        if has_evp:
            evp0 = ogcm.seaice_evp
            if evp0.sigma_2 is None:
                evp0.sigma_2 = torch.zeros_like(evp0.sigma_1)
            if evp0.sigma_12 is None:
                evp0.sigma_12 = torch.zeros_like(evp0.sigma_1)
            if evp0.v_cat_comp is None:
                evp0.v_cat_comp = torch.zeros_like(evp0.v_cat)
            live_in.extend([
                evp0.a_cat, evp0.v_cat, evp0.u_ice_e,
                evp0.sigma_1, evp0.sigma_s, evp0.m_seaice_sync,
                evp0.sigma_2, evp0.sigma_12, evp0.v_cat_comp,
            ])
        if has_bgc and ogcm.bgc is not None:
            b0 = ogcm.bgc
            if b0.phy_c is None:
                b0.phy_c = b0.phy * b0.c_to_n_phy
            if use_bgc_packed:
                from aoba.ocean_bgc import _ensure_bgc_packed_views

                qt_p0, ct_p0, _ = _ensure_bgc_packed_views(b0, use_o2=has_bgc_o2, persistent_gpu=True)
                live_in.extend([
                    qt_p0, ct_p0,
                    b0.chl, b0.npp_c, b0.c_to_n_phy, b0.fgco2, b0.spco2_uatm, b0.ph_sfc, b0.intpp, b0.epc100,
                    co2_cg_buf, b0.omega_calc_bot,
                ])
                if has_bgc_o2:
                    assert b0.fgo2 is not None and b0.denit_moln_m2s is not None
                    assert b0.omz_col_frac is not None and b0.n2fix_moln_m2s is not None
                    live_in.extend([b0.fgo2, b0.denit_moln_m2s, b0.omz_col_frac, b0.n2fix_moln_m2s])
            else:
                live_in.extend([
                    b0.no3, b0.phy, b0.zoo, b0.det_n, b0.det_c, b0.dic, b0.alk,
                    b0.no3_comp, b0.dic_comp, b0.alk_comp,
                    b0.chl, b0.npp_c, b0.c_to_n_phy, b0.fgco2, b0.spco2_uatm, b0.ph_sfc, b0.intpp, b0.epc100,
                    b0.phy_c, co2_cg_buf,
                ])
                if has_bgc_fe:
                    assert b0.fe is not None and b0.fe_comp is not None and b0.omega_calc_bot is not None
                    live_in.extend([b0.fe, b0.fe_comp, b0.omega_calc_bot])
                if has_bgc_o2:
                    assert b0.o2 is not None and b0.o2_comp is not None
                    assert b0.fgo2 is not None and b0.denit_moln_m2s is not None
                    assert b0.omz_col_frac is not None and b0.n2fix_moln_m2s is not None
                    live_in.extend([b0.o2, b0.o2_comp, b0.fgo2, b0.denit_moln_m2s, b0.omz_col_frac, b0.n2fix_moln_m2s])
        if ogcm.eta_eustatic_m_t is None:
            ogcm.eta_eustatic_m_t = torch.zeros((1,), device=dev, dtype=dtype)
        if ogcm.eta_eustatic_comp_t is None:
            ogcm.eta_eustatic_comp_t = torch.zeros((1,), device=dev, dtype=dtype)
        if has_bgc_acc_in:
            assert bgc_acc_in is not None
            live_in.extend(bgc_acc_in)
        if has_u_vert:
            assert ogcm.u_vert_xyz is not None
            live_in.append(ogcm.u_vert_xyz)
        if has_eddy_cg:
            assert ogcm.e_eddy is not None
            live_in.append(ogcm.e_eddy)
        live_in.extend([ogcm.w_vel, ogcm.eta_eustatic_m_t, ogcm.eta_eustatic_comp_t, ogcm.swe_seaice_prev])

        g_key = (
            "ogcm_voronoi",
            ocn_gmode,
            nzo, nc, ne,
            int(mesh.cells_on_edge.data_ptr()),
            int(is_ocean.data_ptr()),
            str(dev), str(dtype),
            bool(enable_seaice_drift), bool(has_evp),
            bool(has_bgc), bool(has_bgc_fe), bool(has_bgc_o2), bool(has_bgc_mloop), bool(use_bgc_packed),
            bool(has_sw), bool(has_par), bool(has_u10), bool(has_riv), bool(has_lang),
            bool(enable_fct_zstar), bool(enable_scale_aware_gm), bool(enable_scale_aware_redi),
            bool(enable_seaice_fct), bool(enable_ws3_vertical_momentum),
            bool(enable_submeso), bool(enable_tidal_mixing), bool(enable_o2_omz),
            round(float(dt), 6), round(float(deep_tracer_accel), 4),
            round(float(dt_bgc_scale), 4) if has_bgc else 0.0,
            int(bgc_acc_mode), int(bgc_stride_k),
            round(float(gm_fn10_gamma), 4), round(float(gm_eddy_tau_days), 2),
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            idx = 18
            sw_i = inp[idx] if has_sw else None
            idx += int(has_sw)
            par_i = inp[idx] if has_par else None
            idx += int(has_par)
            u10_i = inp[idx] if has_u10 else None
            idx += int(has_u10)
            riv_i = inp[idx] if has_riv else None
            idx += int(has_riv)
            lang_i = inp[idx] if has_lang else None
            idx += int(has_lang)

            evp_v = None
            if has_evp:
                from aoba.seaice_evp import SeaIceEVPState

                evp_v = SeaIceEVPState(
                    a_cat=inp[idx],
                    v_cat=inp[idx + 1],
                    u_ice_e=inp[idx + 2],
                    sigma_1=inp[idx + 3],
                    sigma_s=inp[idx + 4],
                    m_seaice_sync=inp[idx + 5],
                    sigma_2=inp[idx + 6],
                    sigma_12=inp[idx + 7],
                    v_cat_comp=inp[idx + 8],
                )
                idx += 9

            bgc_v = None
            qt_cg: torch.Tensor | None = None
            ct_cg: torch.Tensor | None = None
            co2_in_cg: float | torch.Tensor = 280.0
            if has_bgc:
                from aoba.ocean_bgc import OceanBGCState, _BGC_C_CORE_ATTRS, _BGC_Q_CORE_ATTRS

                if use_bgc_packed:
                    qt_cg = inp[idx]
                    ct_cg = inp[idx + 1]
                    b_sl = inp[idx + 2 : idx + 12]
                    co2_in_cg = b_sl[8]
                    idx += 12
                    if has_bgc_o2:
                        fgo2_v, den_v, omz_v, n2f_v = inp[idx : idx + 4]
                        idx += 4
                        o2_v, o2c_v = qt_cg[9], ct_cg[4]
                    else:
                        fgo2_v = den_v = omz_v = n2f_v = o2_v = o2c_v = None
                    bgc_v = OceanBGCState(
                        no3=qt_cg[0], phy=qt_cg[1], phy_c=qt_cg[2], zoo=qt_cg[3],
                        det_n=qt_cg[4], det_c=qt_cg[5], dic=qt_cg[6], alk=qt_cg[7],
                        no3_comp=ct_cg[0], dic_comp=ct_cg[1], alk_comp=ct_cg[2],
                        chl=b_sl[0], npp_c=b_sl[1], c_to_n_phy=b_sl[2], fgco2=b_sl[3],
                        spco2_uatm=b_sl[4], ph_sfc=b_sl[5], intpp=b_sl[6], epc100=b_sl[7],
                        fe_sfc=qt_cg[8, 0], fe=qt_cg[8], fe_comp=ct_cg[3], omega_calc_bot=b_sl[9],
                        o2=o2_v, o2_comp=o2c_v, fgo2=fgo2_v,
                        denit_moln_m2s=den_v, omz_col_frac=omz_v, n2fix_moln_m2s=n2f_v,
                    )
                    setattr(bgc_v, "_qt_buf", qt_cg)
                    setattr(bgc_v, "_ct_buf", ct_cg)
                else:
                    b_sl = inp[idx : idx + 20]
                    co2_in_cg = b_sl[19]
                    idx += 20
                    if has_bgc_fe:
                        fe_v, fec_v, omg_v = inp[idx : idx + 3]
                        fe_sfc_v = fe_v[0]
                        idx += 3
                    else:
                        fe_v = fec_v = omg_v = fe_sfc_v = None
                    if has_bgc_o2:
                        o2_v, o2c_v, fgo2_v, den_v, omz_v, n2f_v = inp[idx : idx + 6]
                        idx += 6
                    else:
                        o2_v = o2c_v = fgo2_v = den_v = omz_v = n2f_v = None
                    bgc_v = OceanBGCState(
                        no3=b_sl[0], phy=b_sl[1], zoo=b_sl[2], det_n=b_sl[3], det_c=b_sl[4],
                        dic=b_sl[5], alk=b_sl[6], no3_comp=b_sl[7], dic_comp=b_sl[8], alk_comp=b_sl[9],
                        chl=b_sl[10], npp_c=b_sl[11], c_to_n_phy=b_sl[12], fgco2=b_sl[13],
                        spco2_uatm=b_sl[14], ph_sfc=b_sl[15], intpp=b_sl[16], epc100=b_sl[17],
                        phy_c=b_sl[18], fe_sfc=fe_sfc_v, fe=fe_v, fe_comp=fec_v, omega_calc_bot=omg_v,
                        o2=o2_v, o2_comp=o2c_v, fgo2=fgo2_v,
                        denit_moln_m2s=den_v, omz_col_frac=omz_v, n2fix_moln_m2s=n2f_v,
                    )

            acc_i = tuple(inp[idx : idx + 10]) if has_bgc_acc_in else None
            if has_bgc_acc_in:
                idx += 10
            u_vert_i = inp[idx] if has_u_vert else None
            if has_u_vert:
                idx += 1
            e_eddy_i = inp[idx] if has_eddy_cg else None
            if has_eddy_cg:
                idx += 1

            ogcm_d = dict(ogcm.__dict__)
            ogcm_d["temp"] = inp[0]
            ogcm_d["sal"] = inp[1]
            ogcm_d["t_comp"] = inp[2]
            ogcm_d["s_comp"] = inp[3]
            ogcm_d["u_edge"] = inp[4]
            ogcm_d["u_baro"] = inp[5]
            ogcm_d["eta"] = inp[6]
            ogcm_d["m_seaice_prev"] = inp[7]
            ogcm_d["grid_mode"] = ocn_gmode
            ogcm_d["u_vert_xyz"] = u_vert_i
            ogcm_d["e_eddy"] = e_eddy_i
            ogcm_d["w_vel"] = inp[-4]
            ogcm_d["seaice_evp"] = evp_v
            ogcm_d["bgc"] = bgc_v
            ogcm_d["eta_eustatic_m_t"] = inp[-3].clone()
            ogcm_d["eta_eustatic_comp_t"] = inp[-2].clone()
            ogcm_d["swe_seaice_prev"] = inp[-1]
            ogcm_v = OceanOGCMState(**{k: v for k, v in ogcm_d.items() if k in OceanOGCMState.__dataclass_fields__})
            ogcm_v._static_cache = getattr(ogcm, "_static_cache", None)  # type: ignore[attr-defined]

            sfc_d = dict(sfc.__dict__)
            sfc_d["t_ocean_ml"] = inp[8]
            sfc_d["m_seaice"] = inp[9]
            sfc_d["swe_seaice"] = inp[10]
            sfc_v = SurfaceState(**{k: v for k, v in sfc_d.items() if k in SurfaceState.__dataclass_fields__})

            acc_out_cg = _step_ogcm_voronoi_impl(
                ogcm_v, sfc_v, mesh, cache, is_ocean,
                inp[11], inp[12], inp[13], inp[14], inp[15], inp[16], inp[17], dt,
                enable_seaice_drift=enable_seaice_drift,
                enable_seaice_fct=enable_seaice_fct,
                sw_net_ocn=sw_i, sw_par_ocn=par_i, u10_ocn=u10_i, co2_ppmv=co2_in_cg,
                river_mouth_flux=riv_i,
                enable_fct_zstar=enable_fct_zstar,
                enable_ws3_vertical_momentum=enable_ws3_vertical_momentum,
                enable_scale_aware_gm=enable_scale_aware_gm,
                enable_scale_aware_redi=enable_scale_aware_redi,
                enable_submeso=enable_submeso,
                enable_tidal_mixing=enable_tidal_mixing,
                enable_o2_omz=enable_o2_omz,
                enable_marine_microbial_loop=enable_marine_microbial_loop,
                marine_microbe_quasi_steady=marine_microbe_quasi_steady,
                langmuir_fac=lang_i,
                deep_tracer_accel=deep_tracer_accel,
                step_bgc=has_bgc,
                dt_bgc_scale=dt_bgc_scale,
                bgc_acc_in=acc_i,
                bgc_acc_mode=bgc_acc_mode,
                bgc_stride_k=bgc_stride_k,
                gm_fn10_gamma=gm_fn10_gamma,
                gm_eddy_tau_days=gm_eddy_tau_days,
            )
            res = [
                ogcm_v.temp, ogcm_v.sal, ogcm_v.t_comp, ogcm_v.s_comp,
                ogcm_v.u_edge, ogcm_v.u_baro, ogcm_v.eta, ogcm_v.m_seaice_prev,
                ogcm_v.h_bl, ogcm_v.w_vel, ogcm_v.kv_last,
                sfc_v.t_ocean_ml, sfc_v.m_seaice, sfc_v.swe_seaice,
            ]
            if has_evp and evp_v is not None:
                res.extend([
                    evp_v.a_cat, evp_v.v_cat, evp_v.u_ice_e,
                    evp_v.sigma_1, evp_v.sigma_s, evp_v.m_seaice_sync,
                    evp_v.sigma_2, evp_v.sigma_12, evp_v.v_cat_comp,
                ])
            if has_bgc and bgc_v is not None:
                if use_bgc_packed and qt_cg is not None and ct_cg is not None:
                    _qa_all = _BGC_Q_CORE_ATTRS + (("o2",) if has_bgc_o2 else ())
                    _ca_all = _BGC_C_CORE_ATTRS + (("o2_comp",) if has_bgc_o2 else ())
                    for _qi, _qa in enumerate(_qa_all):
                        _qv = getattr(bgc_v, _qa)
                        if _qv.data_ptr() != qt_cg[_qi].data_ptr():
                            qt_cg[_qi].copy_(_qv)
                    for _ci, _ca in enumerate(_ca_all):
                        _cv = getattr(bgc_v, _ca)
                        if _cv.data_ptr() != ct_cg[_ci].data_ptr():
                            ct_cg[_ci].copy_(_cv)
                    assert bgc_v.omega_calc_bot is not None
                    res.extend([
                        qt_cg, ct_cg,
                        bgc_v.chl, bgc_v.npp_c, bgc_v.c_to_n_phy, bgc_v.fgco2,
                        bgc_v.spco2_uatm, bgc_v.ph_sfc, bgc_v.intpp, bgc_v.epc100,
                        bgc_v.omega_calc_bot,
                    ])
                    if has_bgc_o2:
                        assert bgc_v.fgo2 is not None and bgc_v.denit_moln_m2s is not None
                        assert bgc_v.omz_col_frac is not None and bgc_v.n2fix_moln_m2s is not None
                        res.extend([bgc_v.fgo2, bgc_v.denit_moln_m2s, bgc_v.omz_col_frac, bgc_v.n2fix_moln_m2s])
                else:
                    res.extend([
                        bgc_v.no3, bgc_v.phy, bgc_v.zoo, bgc_v.det_n, bgc_v.det_c,
                        bgc_v.dic, bgc_v.alk, bgc_v.no3_comp, bgc_v.dic_comp, bgc_v.alk_comp,
                        bgc_v.chl, bgc_v.npp_c, bgc_v.c_to_n_phy, bgc_v.fgco2,
                        bgc_v.spco2_uatm, bgc_v.ph_sfc, bgc_v.intpp, bgc_v.epc100,
                        bgc_v.phy_c,
                    ])
                    if has_bgc_fe and bgc_v.fe is not None and bgc_v.fe_comp is not None and bgc_v.omega_calc_bot is not None:
                        res.extend([bgc_v.fe, bgc_v.fe_comp, bgc_v.omega_calc_bot])
                    if has_bgc_o2 and bgc_v.o2 is not None and bgc_v.o2_comp is not None:
                        assert bgc_v.fgo2 is not None and bgc_v.denit_moln_m2s is not None
                        assert bgc_v.omz_col_frac is not None and bgc_v.n2fix_moln_m2s is not None
                        res.extend([
                            bgc_v.o2, bgc_v.o2_comp, bgc_v.fgo2,
                            bgc_v.denit_moln_m2s, bgc_v.omz_col_frac, bgc_v.n2fix_moln_m2s,
                        ])
            if ret_bgc_acc and acc_out_cg is not None:
                res.extend(acc_out_cg)
            if has_u_vert and ogcm_v.u_vert_xyz is not None:
                res.append(ogcm_v.u_vert_xyz)
            if has_eddy_cg and ogcm_v.e_eddy is not None:
                res.append(ogcm_v.e_eddy)
            assert ogcm_v.eta_eustatic_m_t is not None and ogcm_v.eta_eustatic_comp_t is not None
            assert ogcm_v.swe_seaice_prev is not None
            res.extend([ogcm_v.eta_eustatic_m_t, ogcm_v.eta_eustatic_comp_t, ogcm_v.swe_seaice_prev])
            return res

        out = run_cuda_graph_cached(
            g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=False,
            pool_tag="ocean_bgc" if has_bgc else (f"ocean_acc{bgc_acc_mode}" if int(bgc_acc_mode) > 1 else "ocean"),
            reuse_warmup_outputs=True,
        )
        # Rebind owned 3D/2D ocean, sea-ice EVP, and BGC state tensors directly to the
        # CUDA-graph static outputs (avoiding ~1.35 GB/step of redundant D2D copies),
        # keeping in-place _foreach_copy_grouped only for shared sfc/scalar/acc buffers.
        (
            ogcm.temp,
            ogcm.sal,
            ogcm.t_comp,
            ogcm.s_comp,
            ogcm.u_edge,
            ogcm.u_baro,
            ogcm.eta,
            ogcm.m_seaice_prev,
            ogcm.h_bl,
            ogcm.w_vel,
            ogcm.kv_last,
        ) = out[0:11]
        ogcm.swe_seaice_prev = out[-1]
        cp_dst: list[torch.Tensor] = [
            sfc.t_ocean_ml,
            sfc.m_seaice,
            sfc.swe_seaice,
            ogcm.eta_eustatic_m_t,
            ogcm.eta_eustatic_comp_t,
        ]
        cp_src: list[torch.Tensor] = [
            out[11],
            out[12],
            out[13],
            out[-3],
            out[-2],
        ]
        o_idx = 14
        if has_evp and ogcm.seaice_evp is not None:
            evp_dst = ogcm.seaice_evp
            (
                evp_dst.a_cat,
                evp_dst.v_cat,
                evp_dst.u_ice_e,
                evp_dst.sigma_1,
                evp_dst.sigma_s,
                evp_dst.m_seaice_sync,
            ) = out[o_idx : o_idx + 6]
            if evp_dst.sigma_2 is not None:
                evp_dst.sigma_2 = out[o_idx + 6]
            if evp_dst.sigma_12 is not None:
                evp_dst.sigma_12 = out[o_idx + 7]
            if evp_dst.v_cat_comp is not None:
                evp_dst.v_cat_comp = out[o_idx + 8]
            o_idx += 9
        if has_bgc and ogcm.bgc is not None:
            b_dst = ogcm.bgc
            if use_bgc_packed:
                qt_out, ct_out = out[o_idx], out[o_idx + 1]
                setattr(b_dst, "_qt_buf", qt_out)
                setattr(b_dst, "_ct_buf", ct_out)
                b_dst.no3, b_dst.phy, b_dst.phy_c = qt_out[0], qt_out[1], qt_out[2]
                b_dst.zoo, b_dst.det_n, b_dst.det_c = qt_out[3], qt_out[4], qt_out[5]
                b_dst.dic, b_dst.alk, b_dst.fe = qt_out[6], qt_out[7], qt_out[8]
                b_dst.no3_comp, b_dst.dic_comp, b_dst.alk_comp, b_dst.fe_comp = ct_out[0], ct_out[1], ct_out[2], ct_out[3]
                b_dst.fe_sfc = b_dst.fe[0]
                (
                    b_dst.chl, b_dst.npp_c, b_dst.c_to_n_phy, b_dst.fgco2,
                    b_dst.spco2_uatm, b_dst.ph_sfc, b_dst.intpp, b_dst.epc100,
                    b_dst.omega_calc_bot,
                ) = out[o_idx + 2 : o_idx + 11]
                o_idx += 11
                if has_bgc_o2:
                    b_dst.o2, b_dst.o2_comp = qt_out[9], ct_out[4]
                    b_dst.fgo2, b_dst.denit_moln_m2s, b_dst.omz_col_frac, b_dst.n2fix_moln_m2s = out[o_idx : o_idx + 4]
                    o_idx += 4
            else:
                bgc_attrs: list[str] = [
                    "no3", "phy", "zoo", "det_n", "det_c", "dic", "alk",
                    "no3_comp", "dic_comp", "alk_comp", "chl", "npp_c", "c_to_n_phy",
                    "fgco2", "spco2_uatm", "ph_sfc", "intpp", "epc100",
                ]
                bgc_src: list[torch.Tensor] = list(out[o_idx : o_idx + 18])
                if b_dst.phy_c is not None:
                    bgc_attrs.append("phy_c")
                    bgc_src.append(out[o_idx + 18])
                o_idx += 19
                if has_bgc_fe and b_dst.fe is not None and b_dst.fe_comp is not None and b_dst.omega_calc_bot is not None:
                    bgc_attrs.extend(("fe", "fe_comp", "omega_calc_bot"))
                    bgc_src.extend(out[o_idx : o_idx + 3])
                    o_idx += 3
                if has_bgc_o2 and b_dst.o2 is not None and b_dst.o2_comp is not None:
                    assert b_dst.fgo2 is not None and b_dst.denit_moln_m2s is not None
                    assert b_dst.omz_col_frac is not None and b_dst.n2fix_moln_m2s is not None
                    bgc_attrs.extend(("o2", "o2_comp", "fgo2", "denit_moln_m2s", "omz_col_frac", "n2fix_moln_m2s"))
                    bgc_src.extend(out[o_idx : o_idx + 6])
                    o_idx += 6
                for _ba, _bt in zip(bgc_attrs, bgc_src):
                    setattr(b_dst, _ba, _bt)
        if ret_bgc_acc and acc_store is not None:
            cp_dst.extend(acc_store)
            cp_src.extend(out[o_idx : o_idx + 10])
            o_idx += 10
        if has_u_vert and ogcm.u_vert_xyz is not None:
            ogcm.u_vert_xyz = out[o_idx]
            o_idx += 1
        if has_eddy_cg and ogcm.e_eddy is not None:
            ogcm.e_eddy = out[o_idx]
            o_idx += 1
        _foreach_copy_grouped(cp_dst, cp_src)
        if has_bgc and ogcm.bgc is not None and has_bgc_fe and ogcm.bgc.fe is not None:
            ogcm.bgc.fe_sfc = ogcm.bgc.fe[0]
        if getattr(sfc, "s_ocean_ml", None) is not None and sfc.s_ocean_ml is not None:
            sfc.s_ocean_ml.copy_(torch.where(ogcm.wet_c[0], out[1][0], sfc.s_ocean_ml))
        if bgc_active_any and bgc_stride_k > 1:
            setattr(ogcm, "_bgc_stride_phase", 0 if do_bgc_now else (phase + 1))
        return

    acc_out = _step_ogcm_voronoi_impl(
        ogcm, sfc, mesh, cache, is_ocean,
        tau_x_sfc, tau_y_sfc, f_seaice, evap_cell, precip_cell,
        runoff_total, runoff_glacier, dt,
        enable_seaice_drift=enable_seaice_drift,
        enable_seaice_fct=enable_seaice_fct,
        sw_net_ocn=sw_net_ocn, sw_par_ocn=sw_par_ocn, u10_ocn=u10_ocn, co2_ppmv=co2_ppmv,
        river_mouth_flux=river_mouth_flux,
        enable_fct_zstar=enable_fct_zstar,
        enable_ws3_vertical_momentum=enable_ws3_vertical_momentum,
        enable_scale_aware_gm=enable_scale_aware_gm,
        enable_scale_aware_redi=enable_scale_aware_redi,
        enable_submeso=enable_submeso,
        enable_tidal_mixing=enable_tidal_mixing,
        enable_o2_omz=enable_o2_omz,
        enable_marine_microbial_loop=enable_marine_microbial_loop,
        marine_microbe_quasi_steady=marine_microbe_quasi_steady,
        langmuir_fac=langmuir_fac,
        deep_tracer_accel=deep_tracer_accel,
        step_bgc=do_bgc_now,
        dt_bgc_scale=dt_bgc_scale,
        bgc_acc_in=bgc_acc_in,
        bgc_acc_mode=bgc_acc_mode,
        bgc_stride_k=bgc_stride_k,
        gm_fn10_gamma=gm_fn10_gamma,
        gm_eddy_tau_days=gm_eddy_tau_days,
    )
    if acc_out is not None and acc_store is not None:
        torch._foreach_copy_(list(acc_store), list(acc_out[:10]))
    if bgc_active_any and bgc_stride_k > 1:
        setattr(ogcm, "_bgc_stride_phase", 0 if do_bgc_now else (phase + 1))


def _step_ogcm_voronoi_impl(
    ogcm: OceanOGCMState,
    sfc: SurfaceState,
    mesh: SCVTMesh,
    cache: dict,
    is_ocean: torch.Tensor,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    f_seaice: torch.Tensor,
    evap_cell: torch.Tensor,
    precip_cell: torch.Tensor,
    runoff_total: torch.Tensor,
    runoff_glacier: torch.Tensor,
    dt: float,
    enable_seaice_drift: bool = True,
    enable_seaice_fct: bool = False,
    sw_net_ocn: torch.Tensor | None = None,
    sw_par_ocn: torch.Tensor | None = None,
    u10_ocn: torch.Tensor | None = None,
    co2_ppmv: float = 284.3,
    river_mouth_flux: torch.Tensor | None = None,
    enable_fct_zstar: bool = False,
    enable_ws3_vertical_momentum: bool = False,
    enable_scale_aware_gm: bool = True,
    enable_scale_aware_redi: bool = False,
    enable_submeso: bool = True,
    enable_tidal_mixing: bool = True,
    enable_o2_omz: bool = False,
    enable_marine_microbial_loop: bool = False,
    marine_microbe_quasi_steady: bool = False,
    langmuir_fac: torch.Tensor | None = None,
    deep_tracer_accel: float = 1.0,
    step_bgc: bool = True,
    dt_bgc_scale: float = 1.0,
    bgc_acc_in: tuple[torch.Tensor, ...] | None = None,
    bgc_acc_mode: int = 0,
    bgc_stride_k: int = 1,
    gm_fn10_gamma: float = 1.6,
    gm_eddy_tau_days: float = 540.0,
) -> tuple[torch.Tensor, ...] | None:
    """Core 3D Voronoi OGCM + sea-ice advancement body (shared across CUDA Graph & MPS/CPU)."""
    dev = ogcm.temp.device
    dtype = ogcm.temp.dtype
    nzo = ogcm.nz_ocn
    nc = mesh.n_cells
    ne = mesh.n_edges
    is_ocn_f = cache["is_ocn_f"]
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    v0_e = mesh.verts_on_edge[:, 0]
    v1_e = mesh.verts_on_edge[:, 1]
    ep_idx = mesh.trisk_edges
    w_trisk = mesh.trisk_weights
    wet_c = ogcm.wet_c
    wet_e = ogcm.wet_e
    wet_cf = cache["wet_cf"]
    wet_ef = cache["wet_ef"]
    h_c = ogcm.h_c
    h_e = ogcm.h_e
    h_c_safe = cache["h_c_safe"]
    h_e_safe = cache["h_e_safe"]
    wet_int_c = cache["wet_int_c"]
    wet_int_e = cache["wet_int_e"]
    wet_int_cf = cache["wet_int_cf"]
    wet_int_ef = cache["wet_int_ef"]
    dz_c_int = cache["dz_c_int"]
    inv_dc_edge = cache["inv_dc_edge"]

    # 0-3. Surface buoyancy, calving, salinity, Jerlov SW penetration, Roquet EOS & wind stress
    if river_mouth_flux is not None:
        # Priority-Flood Voronoi river routing delivers liquid runoff to ocean river mouths;
        # add coastal glacier calving meltwater via coastal_ocean_idx so total freshwater + latent heat closes.
        r_calve = torch.zeros(nc, device=dev, dtype=dtype)
        r_calve.scatter_add_(0, mesh.coastal_ocean_idx, mesh.area_cell * torch.clamp(runoff_glacier, min=0.0))
        r_coast = torch.clamp(river_mouth_flux, min=0.0) + r_calve * cache["inv_area_c"]
    else:
        r_coast = torch.zeros(nc, device=dev, dtype=dtype)
        r_coast.scatter_add_(0, mesh.coastal_ocean_idx, mesh.area_cell * torch.clamp(runoff_total, min=0.0))
        r_coast = r_coast * cache["inv_area_c"]  # [kg m^-2 s^-1]

    q_calve = torch.zeros(nc, device=dev, dtype=dtype)
    q_calve.scatter_add_(0, mesh.coastal_ocean_idx, C.L_F0 * mesh.area_cell * torch.clamp(runoff_glacier, min=0.0))
    q_calve = q_calve * cache["inv_area_c"]  # [W m^-2]

    # Conservatively spread coastal river/calving plumes across 3 wet-cell Voronoi rings (~150 km)
    # to eliminate single-pixel freshwater & calving spikes while conserving global sum(area * flux).
    a_edge_pl = cache.get("a_edge_pl")
    if a_edge_pl is None:
        area_c_f = mesh.area_cell.to(device=dev, dtype=dtype)
        a_edge_pl = 0.10 * torch.minimum(area_c_f[c0], area_c_f[c1]) * wet_ef[0]
        cache["a_edge_pl"] = a_edge_pl
    inv_ac = cache["inv_area_c"]
    rq_coast = torch.stack([r_coast, q_calve], dim=0)
    a_edge_pl_b = a_edge_pl.unsqueeze(0)
    inv_ac_b = inv_ac.unsqueeze(0)
    for _ in range(3):
        fl_rq = a_edge_pl_b * (rq_coast[:, c0] - rq_coast[:, c1])
        acc_rq = torch.zeros_like(rq_coast)
        acc_rq.scatter_add_(1, c1.unsqueeze(0).expand(2, -1), fl_rq)
        acc_rq.scatter_add_(1, c0.unsqueeze(0).expand(2, -1), -fl_rq)
        rq_coast = rq_coast + acc_rq * inv_ac_b
    r_coast, q_calve = rq_coast[0], rq_coast[1]

    apply_sw = (sw_net_ocn is not None) and (nzo >= 2)
    sw_in = sw_net_ocn if sw_net_ocn is not None else torch.zeros_like(sfc.t_ocean_ml)
    z_c_2d = ogcm.z_c.unsqueeze(1)
    z_int_m = ogcm.z_w[1:-1].unsqueeze(1)
    use_gpu_ogcm = get_active_gpu_backend(dev) in ("mps", "cuda") and ogcm.temp.dtype == torch.float32
    c0_i32 = cache["c0_i32"]
    c1_i32 = cache["c1_i32"]
    eoc_i32 = cache["eoc_i32"]
    chl_arr = getattr(ogcm.bgc, "chl", None) if getattr(ogcm, "bgc", None) is not None else None
    if apply_sw and chl_arr is not None:
        # Manizza et al. (2005, GRL) / Morel (1988) chlorophyll-modulated solar attenuation:
        # biogenic Chl traps shortwave heating near upwelling/bloom surfaces while allowing deeper
        # clear-water penetration into oligotrophic subtropical gyres (preserves column heat identically).
        z_w_col = torch.clamp(ogcm.z_w, min=0.0)
        if use_gpu_ogcm:
            frac_sub_use, frac_out_0_use = dispatch_ogcm_chl_sw_atten_metal(
                chl_0_1d=chl_arr[0],
                z_w_col=z_w_col,
                wet_cf=wet_cf,
                sw_pen_r=SW_PEN_R,
                sw_pen_zeta1=SW_PEN_ZETA1_M,
                sw_pen_zeta2=SW_PEN_ZETA2_M,
            )
        else:
            chl_sw_fn = maybe_cuda_compile(_ogcm_chl_sw_atten_pure, device=dev)
            frac_sub_use, frac_out_0_use = chl_sw_fn(
                chl_arr[0].to(device=dev, dtype=dtype),
                z_w_col.unsqueeze(1),
                cache["is_deepest_c"],
                wet_cf,
            )
    else:
        frac_out_0_use = cache["frac_out_0"]
        frac_sub_use = cache["frac_sub"]

    pin_ocn_ws = should_pin_gpu_workspace(dev, int(nzo) * int(nc))
    if enable_fct_zstar:
        scale_z_old = torch.clamp(1.0 + (ogcm.eta * is_ocn_f) / cache["h_col_safe"], min=0.5, max=1.5)
        h_c_safe_pre = torch.clamp(h_c_safe * scale_z_old.unsqueeze(0), min=1.0)
    else:
        h0_old_eff = torch.maximum(h_c_safe[0] + (ogcm.eta * is_ocn_f), 0.5 * h_c_safe[0])
        h_c_safe_pre = torch.cat([h0_old_eff.unsqueeze(0), h_c_safe[1:]], dim=0)
    swe_prev_eff = ogcm.swe_seaice_prev if ogcm.swe_seaice_prev is not None else sfc.swe_seaice
    dm_swe_thermo = sfc.swe_seaice - swe_prev_eff
    if use_gpu_ogcm:
        T, S, t_comp, s_comp, wt_sfc, ws_sfc, b0_sfc, rho_anom, p_baroc = dispatch_ogcm_pre_kpp_metal(
            T=ogcm.temp, S=ogcm.sal, t_comp=ogcm.t_comp, s_comp=ogcm.s_comp,
            sfc_t_ocean_ml=sfc.t_ocean_ml, sfc_m_seaice=sfc.m_seaice, m_seaice_prev=ogcm.m_seaice_prev,
            r_coast=r_coast, q_calve=q_calve, evap_cell=evap_cell, precip_cell=precip_cell,
            sw_net_ocn=sw_in, wet_cf=wet_cf, h_c_safe=h_c_safe_pre, dz_nom=ogcm.dz_nom, z_c=ogcm.z_c,
            frac_out_0=frac_out_0_use, frac_sub=frac_sub_use,
            dt=dt, apply_sw=apply_sw,
            t_ref_eos=T_REF_EOS_K, s_ref_psu=S_REF_PSU, s_seaice_psu=S_SEAICE_PSU,
            eos_a0=EOS_ALPHA0, eos_at=EOS_ALPHA_T, eos_az=EOS_ALPHA_Z, eos_as=EOS_ALPHA_S,
            eos_b0=EOS_BETA0,
            dm_swe_ice=dm_swe_thermo,
        )
        if not (ogcm.seaice_evp is not None and enable_seaice_drift):
            ice_atten = 1.0 - 0.85 * torch.clamp(f_seaice, 0.0, 1.0)
            tx_ocn = -ice_atten * tau_x_sfc
            ty_ocn = -ice_atten * tau_y_sfc
            u_star_o = torch.sqrt(torch.sqrt(tx_ocn * tx_ocn + ty_ocn * ty_ocn + 1.0e-12) / C.RHO_SEAWATER)
            tx_e = 0.5 * (tx_ocn[c0] + tx_ocn[c1])
            ty_e = 0.5 * (ty_ocn[c0] + ty_ocn[c1])
            tau_n_e = (tx_e * mesh.east_normal_edge + ty_e * mesh.north_normal_edge) * wet_ef[0]
    else:
        pre_kpp_fn = maybe_cuda_compile(_ogcm_pre_kpp_core, device=dev)
        (
            T, S, t_comp, s_comp, wt_sfc, ws_sfc, b0_sfc,
            rho_anom, p_baroc, u_star_o, tau_n_e,
        ) = pre_kpp_fn(
            ogcm.temp, ogcm.sal, ogcm.t_comp, ogcm.s_comp,
            sfc.t_ocean_ml, sfc.m_seaice, ogcm.m_seaice_prev,
            r_coast, q_calve, evap_cell, precip_cell, sw_in,
            tau_x_sfc, tau_y_sfc, f_seaice,
            is_ocean, is_ocn_f, wet_cf, wet_ef, h_c, h_c_safe_pre, ogcm.dz_nom.unsqueeze(1), z_c_2d,
            frac_out_0_use, frac_sub_use, c0, c1,
            mesh.east_normal_edge, mesh.north_normal_edge, dt, apply_sw,
            dm_swe_thermo=dm_swe_thermo,
        )
    h_c_safe_pre = None  # type: ignore[assignment]
    if not pin_ocn_ws:
        ogcm.temp = T
        ogcm.sal = S
        ogcm.t_comp = t_comp
        ogcm.s_comp = s_comp

    if ogcm.seaice_evp is not None and enable_seaice_drift:
        from aoba.seaice_evp import EVP_C_WATER

        evp_s = ogcm.seaice_evp
        a_tot = torch.clamp(evp_s.a_cat.sum(dim=0), 0.0, 1.0)
        a_ice_e = 0.5 * (a_tot[c0] + a_tot[c1]) * wet_ef[0]
        u_rel_e = evp_s.u_ice_e - ogcm.u_edge[0]
        tau_ice_ocn_e = a_ice_e * C.RHO_SEAWATER * EVP_C_WATER * torch.abs(u_rel_e) * u_rel_e
        tau_air_n_e = -(
            0.5 * (tau_x_sfc[c0] + tau_x_sfc[c1]) * mesh.east_normal_edge
            + 0.5 * (tau_y_sfc[c0] + tau_y_sfc[c1]) * mesh.north_normal_edge
        )
        tau_n_e = ((1.0 - a_ice_e) * tau_air_n_e + tau_ice_ocn_e) * wet_ef[0]
        tix, tiy = reconstruct_cell_winds(mesh, tau_ice_ocn_e)
        tau_air_mag = torch.sqrt(tau_x_sfc * tau_x_sfc + tau_y_sfc * tau_y_sfc + 1.0e-12)
        tau_ice_mag = torch.sqrt(tix * tix + tiy * tiy + 1.0e-12)
        u_star_o = torch.sqrt(((1.0 - a_tot) * tau_air_mag + tau_ice_mag) / C.RHO_SEAWATER)

    # 3b. Reconstruct 3D cell-centered ocean currents, evaluate C-grid edge shear & diagnose KPP-LT
    if pin_ocn_ws:
        ogcm.u_edge.mul_(wet_ef)
        u = ogcm.u_edge
    else:
        u = ogcm.u_edge * wet_ef
        ogcm.u_edge = u
    u_cell, v_cell = reconstruct_cell_winds(mesh, u)
    s2_edge_c: torch.Tensor | None = None
    if int(nzo) >= 2:
        if use_gpu_ogcm:
            s2_edge_c = dispatch_ogcm_s2_edge_cell_metal(
                u=u,
                eoc_i32=eoc_i32,
                active_w_c=cache["active_w_c"],
                w_vor_edge=cache["w_vor_edge"],
                dz_int_e=cache["dz_int_e"],
                wet_int_ef=wet_int_ef,
                wet_int_cf=wet_int_cf,
            )
        else:
            du_int_e = ((u[1:] - u[:-1]) / cache["dz_int_e"]) * wet_int_ef
            wv_du2 = cache["w_vor_edge"].unsqueeze(0) * (du_int_e * du_int_e)
            s2_edge_c = (
                (wv_du2[:, mesh.edges_on_cell] * cache["active_eoc"].unsqueeze(0)).sum(dim=-1) * cache["inv_area_c"].unsqueeze(0)
            ) * wet_int_cf
    u_star_kpp = (
        u_star_o * torch.clamp(langmuir_fac.to(device=dev, dtype=dtype), 1.0, 2.2)
        if langmuir_fac is not None
        else u_star_o
    )
    kv_diag, av_diag, h_bl, f_nl_t, f_nl_s = _diagnose_kpp_and_vertical_mixing(
        T=T, S=S, rho_anom=rho_anom, u_cell=u_cell, v_cell=v_cell,
        u_star_o=u_star_kpp, b0_sfc=b0_sfc, wt_sfc=wt_sfc, ws_sfc=ws_sfc,
        ogcm=ogcm, mesh=mesh, is_ocean=is_ocean, cache=cache,
        enable_tidal_mixing=enable_tidal_mixing, s2_edge_c=s2_edge_c,
    )
    u_cell = v_cell = u_star_kpp = s2_edge_c = None  # type: ignore[assignment]
    ogcm.h_bl = h_bl

    # 4. 3D Baroclinic Momentum Step (WS-RK3 TRiSK Coriolis + Baroclinic PGF + Bernoulli -grad K
    #    + Scale-Aware Biharmonic Hyperviscosity + Residual Munk Floor + Semi-Implicit Drag;
    #    AOBA Formulation Eq. (9.6); Ringler et al., 2010, 2013; Griffies & Hallberg, 2000).
    dc_min = getattr(mesh, "_dc_edge_min_m", None)
    if dc_min is None:
        dc_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dc_min)
    delta_m4 = 0.65 * dc_min
    nu_4 = min(BETA_MUNK_OGCM * (delta_m4 ** 5), 0.0010 * (dc_min ** 4) / max(dt, 1.0))
    delta_m2 = 0.16 * dc_min
    a_h = min(BETA_MUNK_OGCM * (delta_m2 ** 3), 0.04 * (dc_min ** 2) / max(dt, 1.0))
    # Scale-aware divergence damping `a_div * grad(div u)` (Skamarock & Klemp, 1992; Gassmann, 2013;
    # Ringler et al., 2013): strictly negative-semidefinite (-a_div ||div u||^2 <= 0) and invisible to
    # non-divergent geostrophic/rotational eddies, suppressing the C-grid Hollingsworth-Bernoulli
    # divergent monopole instability in unstratified abyssal layers at eddy-permitting resolutions.
    a_div = 0.030 * (dc_min ** 2) / max(dt, 1.0)

    # Symmetric wet-masked biharmonic operator D = wet * del^2 * wet guarantees strict energy
    # dissipation <u, -nu_4 * D^2 u> = -nu_4 ||D u||^2 <= 0 at all interior and coastal wet edges.
    use_gpu_ogcm = get_active_gpu_backend(dev) in ("mps", "cuda") and u.dtype == torch.float32
    w_vor_edge = cache["w_vor_edge"]
    active_w_c = cache["active_w_c"]

    # Scale-normalized O(1) biharmonic rates avoid O(10^+-22) intermediate float32 scaling
    dc2 = dc_min * dc_min
    a_h_nd = a_h / max(dc2, 1.0)
    nu_4_nd = nu_4 / max(dc2 * dc2, 1.0)
    nu4_max_nd = NU4_MAX_CFL_OGCM / max(dt, 1.0)
    eta_old = ogcm.eta * is_ocn_f
    # Include the known barotropic free-surface pressure `rho_0 * g * eta_old` inside Step 4's
    # 3-stage RK3 Coriolis loop so geostrophic fronts satisfy `cor(u) + pgf_tot == 0` at every stage
    # (preventing O(f*dt*g*grad(eta)) spurious cross-front splitting errors; subtracted cleanly from `f_baro` in Step 5).
    p_bt0 = (C.RHO_SEAWATER * C.GRAVITY) * eta_old.unsqueeze(0)
    tau_w_over_h_e = _get_tau_w_over_h_e(cache, h_e_safe, wet_ef)

    ocn_gmode = normalize_ocean_grid_mode(getattr(ogcm, "grid_mode", "c"))
    ogcm.grid_mode = ocn_gmode
    u_vert_star: torch.Tensor | None = None
    use_ws3_mom = bool(enable_ws3_vertical_momentum and ogcm.w_vel is not None and int(u.shape[0]) > 1)
    if ocn_gmode == "b":
        u_star_raw, u_vert_star = step_ogcm_bgrid_baroclinic_momentum(
            mesh, ogcm, cache, u, p_baroc, p_bt0, tau_n_e, av_diag,
            h_e_safe, wet_cf, wet_ef, wet_int_ef, tau_w_over_h_e,
            dc2, a_h_nd, nu_4_nd, a_div, C_DRAG_BOT, R_RAYLEIGH_OCN, dt,
            enable_ws3_vertical_momentum=use_ws3_mom,
        )
    elif ocn_gmode == "bc":
        is_bot_f = _get_is_bot_ef(cache, h_e_safe, u.dtype)
        if use_gpu_ogcm:
            wet_vf_int = _get_wet_vf_int(cache, wet_ef, mesh.edges_on_vert, dtype)
            pin_bc_ws = should_pin_gpu_workspace(dev, int(nzo) * int(nc))
            ws_bc = _get_ogcm_mom_ws(dev, dtype, nzo, nc, ne, int(mesh.n_verts), need_c_trisk=False)

            def _f_fixed_c_gpu() -> tuple[torch.Tensor, torch.Tensor]:
                lap2_w, lap2_nu4 = dispatch_ogcm_vec_lap_dyn_nu4_wet_metal(
                    mesh, u_edge=u, wet_cf=wet_cf, wet_vf_int=wet_vf_int, wet_ef=wet_ef,
                    dc2=dc2, nu4_munk_nd=nu_4_nd, nu4_max_nd=nu4_max_nd,
                    c_smag=C_SMAG_BIHARM_OGCM, c_leith=C_LEITH_BIHARM_OGCM,
                    div_buf=ws_bc["div_u"], zeta_buf=ws_bc["zeta"],
                    lap_out=ws_bc["lap2"], lap_nu4_out=ws_bc["f_fixed"],
                )
                lap4_w = dispatch_ogcm_vec_lap_wet_metal(
                    mesh, u_edge=lap2_nu4, wet_cf=wet_cf, wet_vf=wet_vf_int, wet_ef=wet_ef,
                    div_buf=ws_bc["div"], zeta_buf=ws_bc["zeta"], lap_out=ws_bc["lap4"],
                )
                lap4_w.mul_(dc2)
                p_b = dispatch_ogcm_ke_pbern_cell_metal(
                    u=u,
                    p_baroc=p_baroc,
                    eta_old=eta_old,
                    eoc_i32=eoc_i32,
                    active_w_c=active_w_c,
                    w_vor_edge=w_vor_edge,
                    wet_cf=wet_cf,
                    rho_sw=C.RHO_SEAWATER,
                    gravity=C.GRAVITY,
                    a_div=a_div,
                    div_u=ws_bc["div_u"],
                )
                ff = dispatch_ogcm_baroclinic_f_fixed_metal(
                    mesh,
                    p_baroc=p_b, lap2_u=lap2_w, lap4_u=lap4_w, tau_n_e=tau_n_e,
                    h_e0_safe=h_e_safe[0], wet_ef=wet_ef, a_h=a_h_nd, nu_4=1.0, out=ws_bc["f_fixed"],
                    u_cur=u, w_vel=(None if use_ws3_mom else ogcm.w_vel),
                    dz_int_e=cache["dz_int_e"], wet_int_ef=wet_int_ef, dt=dt,
                    tau_w_over_h_e=tau_w_over_h_e,
                )
                if not pin_bc_ws:
                    ws_bc.pop("div_u", None)
                    ws_bc.pop("div", None)
                    ws_bc.pop("zeta", None)
                return ff, p_b

            u_seq_bc = (ws_bc["u_a"], ws_bc["u_b"], ws_bc["u_a"])
            f_stage_bc_holder: list[torch.Tensor | None] = [None]

            def _rk3_upd_c_gpu(u_cs: torch.Tensor, cor_bc: torch.Tensor, rk_dt: float, stage_i: int) -> torch.Tensor:
                if use_ws3_mom:
                    if f_stage_bc_holder[0] is None:
                        f_stage_bc_holder[0] = torch.empty_like(ws_bc["f_fixed"])
                    f_use = dispatch_ogcm_vadv_ws3_edge_metal(
                        mesh, f_base=ws_bc["f_fixed"], u_s=u_cs, w_vel=ogcm.w_vel,
                        h_e_safe=h_e_safe, dz_int_e=cache["dz_int_e"],
                        wet_ef=wet_ef, wet_int_ef=wet_int_ef, dt=dt, out=f_stage_bc_holder[0],
                    )
                else:
                    f_use = ws_bc["f_fixed"]
                return dispatch_ogcm_baroclinic_rk3_update_metal(
                    u0=u, u_s=u_cs, cor_3d=cor_bc, f_fixed=f_use,
                    is_bot_f=is_bot_f, wet_ef=wet_ef,
                    rk_dt=rk_dt, r_rayleigh=R_RAYLEIGH_OCN, out=u_seq_bc[stage_i],
                )

            def _rk3_upd_c_lamb_gpu(u_cs: torch.Tensor, lamb_v: torch.Tensor, rk_dt: float, stage_i: int) -> torch.Tensor:
                if use_ws3_mom:
                    if f_stage_bc_holder[0] is None:
                        f_stage_bc_holder[0] = torch.empty_like(ws_bc["f_fixed"])
                    f_use = dispatch_ogcm_vadv_ws3_edge_metal(
                        mesh, f_base=ws_bc["f_fixed"], u_s=u_cs, w_vel=ogcm.w_vel,
                        h_e_safe=h_e_safe, dz_int_e=cache["dz_int_e"],
                        wet_ef=wet_ef, wet_int_ef=wet_int_ef, dt=dt, out=f_stage_bc_holder[0],
                    )
                else:
                    f_use = ws_bc["f_fixed"]
                return dispatch_ogcm_bc_rk3_edge_from_lamb_metal(
                    mesh,
                    u0=u, u_s=u_cs, lamb_v=lamb_v, f_fixed=f_use,
                    is_bot_f=is_bot_f, wet_ef=wet_ef,
                    rk_dt=rk_dt, r_rayleigh=R_RAYLEIGH_OCN, out=u_seq_bc[stage_i],
                )

            def _release_c_ws_gpu() -> None:
                f_stage_bc_holder[0] = None
                if not pin_bc_ws and isinstance(ws_bc, dict):
                    for k_ws in ("f_fixed", "lap2", "lap4", "u_a", "u_b"):
                        ws_bc.pop(k_ws, None)

            u_star_raw, u_vert_star = step_ogcm_bc_baroclinic_momentum(
                mesh, ogcm, cache, u, p_baroc, p_bt0, tau_n_e, av_diag,
                h_e_safe, wet_cf, wet_ef, wet_int_ef, tau_w_over_h_e,
                dc2, a_h_nd, nu_4_nd, a_div, C_DRAG_BOT, R_RAYLEIGH_OCN, dt,
                _f_fixed_c_gpu, _rk3_upd_c_gpu,
                rk3_update_c_lamb_fn=_rk3_upd_c_lamb_gpu,
                release_c_ws_fn=_release_c_ws_gpu,
                u_edge_masked=True,
                release_stale_u_vert=not pin_ocn_ws,
                enable_ws3_vertical_momentum=use_ws3_mom,
            )
            ws_bc = u_seq_bc = _f_fixed_c_gpu = _rk3_upd_c_gpu = _rk3_upd_c_lamb_gpu = _release_c_ws_gpu = None  # type: ignore[assignment]
        else:
            ff_holder: list[torch.Tensor] = []

            def _f_fixed_c_cpu() -> tuple[torch.Tensor, torch.Tensor]:
                wet_vf_c = (wet_ef[:, mesh.edges_on_vert].sum(dim=-1) > 2.5).to(dtype)
                inv_dv_s = 1.0 / torch.clamp(mesh.dv_edge, min=100.0)
                div_u_w = compute_scvt_divergence(mesh, u) * wet_cf
                zeta_v_w = compute_scvt_vorticity(mesh, u) * wet_vf_c
                d0_e, d1_e = div_u_w[:, c0], div_u_w[:, c1]
                z0_e, z1_e = zeta_v_w[:, v0_e], zeta_v_w[:, v1_e]
                gd_e = (d1_e - d0_e) / mesh.dc_edge
                cz_e = (z1_e - z0_e) * inv_dv_s
                l2 = (dc2 * (gd_e - cz_e)) * wet_ef
                dc_loc = torch.clamp(mesh.dc_edge, min=1.0)
                r_dc2 = torch.clamp((dc_loc * dc_loc) / max(dc2, 1.0), max=4.0)
                r_dc4 = (r_dc2 * r_dc2).unsqueeze(0)
                s_vd = torch.sqrt(torch.clamp(0.5 * (z0_e * z0_e + z1_e * z1_e + d0_e * d0_e + d1_e * d1_e), min=0.0))
                s_leith = dc_loc.unsqueeze(0) * torch.sqrt(torch.clamp(cz_e * cz_e + gd_e * gd_e, min=0.0))
                nu4_eff_nd = torch.clamp(
                    torch.maximum(
                        torch.full_like(s_vd, nu_4_nd),
                        (C_SMAG_BIHARM_OGCM * s_vd + C_LEITH_BIHARM_OGCM * s_leith) * r_dc4,
                    ),
                    min=0.0,
                    max=nu4_max_nd,
                )
                l2_nu4 = (nu4_eff_nd * l2) * wet_ef
                div4_w = compute_scvt_divergence(mesh, l2_nu4) * wet_cf
                zeta4_w = compute_scvt_vorticity(mesh, l2_nu4) * wet_vf_c
                l4 = (dc2 * ((div4_w[:, c1] - div4_w[:, c0]) / mesh.dc_edge - (zeta4_w[:, v1_e] - zeta4_w[:, v0_e]) * inv_dv_s)) * wet_ef
                visc_e = (a_h_nd * l2 - l4) * wet_ef
                wv_u2 = w_vor_edge.unsqueeze(0) * (u * u)
                ke_cell = 0.5 * (wv_u2[:, mesh.edges_on_cell] * cache["active_eoc"].unsqueeze(0)).sum(dim=-1) * cache["inv_area_c"].unsqueeze(0) * wet_cf
                p_b = (p_baroc + p_bt0 + C.RHO_SEAWATER * (ke_cell - a_div * div_u_w)) * wet_cf
                pgf_bc = -(1.0 / C.RHO_SEAWATER) * ((p_b[:, c1] - p_b[:, c0]) * inv_dc_edge.unsqueeze(0))
                ff = (pgf_bc + visc_e) * wet_ef
                if (not use_ws3_mom) and ogcm.w_vel is not None and int(u.shape[0]) > 1:
                    w_int_e = 0.5 * (ogcm.w_vel[1:-1, c0] + ogcm.w_vel[1:-1, c1]) * wet_int_ef
                    w_cap = (0.40 / max(float(dt), 1.0)) * cache["dz_int_e"]
                    w_eff = torch.clamp(w_int_e, -w_cap, w_cap)
                    du_dz = (u[1:] - u[:-1]) / cache["dz_int_e"]
                    z_edge = torch.zeros_like(u[0:1])
                    vadv = torch.cat([torch.clamp(w_eff, min=0.0) * du_dz, z_edge], dim=0) + torch.cat([z_edge, torch.clamp(w_eff, max=0.0) * du_dz], dim=0)
                    ff = (ff + vadv) * wet_ef
                ff = ff + (tau_n_e.unsqueeze(0) / C.RHO_SEAWATER) * tau_w_over_h_e * wet_ef
                ff_holder.append(ff)
                return ff, p_b

            def _rk3_upd_c_cpu(u_cs: torch.Tensor, cor_bc: torch.Tensor, rk_dt: float, _stage_i: int) -> torch.Tensor:
                f_stage = (
                    _ogcm_vadv_ws3_edge_pytorch(
                        ff_holder[0], u_cs, ogcm.w_vel, h_e_safe, cache["dz_int_e"], wet_ef, wet_int_ef, c0, c1, dt
                    )
                    if (use_ws3_mom and ogcm.w_vel is not None)
                    else ff_holder[0]
                )
                r_drag = R_RAYLEIGH_OCN + is_bot_f * torch.clamp(torch.abs(u_cs), min=0.05)
                return torch.clamp(((u + rk_dt * (cor_bc + f_stage)) / (1.0 + rk_dt * r_drag)) * wet_ef, -3.0, 3.0)

            u_star_raw, u_vert_star = step_ogcm_bc_baroclinic_momentum(
                mesh, ogcm, cache, u, p_baroc, p_bt0, tau_n_e, av_diag,
                h_e_safe, wet_cf, wet_ef, wet_int_ef, tau_w_over_h_e,
                dc2, a_h_nd, nu_4_nd, a_div, C_DRAG_BOT, R_RAYLEIGH_OCN, dt,
                _f_fixed_c_cpu, _rk3_upd_c_cpu,
                enable_ws3_vertical_momentum=use_ws3_mom,
            )
    elif use_gpu_ogcm:
        is_bot_f = _get_is_bot_ef(cache, h_e_safe, u.dtype)
        wet_vf = _get_wet_vf(cache, wet_ef, mesh.edges_on_vert, dtype)
        wet_vf_int = _get_wet_vf_int(cache, wet_ef, mesh.edges_on_vert, dtype)
        pin_mom_ws = should_pin_gpu_workspace(dev, int(nzo) * int(nc))
        ws_bc = _get_ogcm_mom_ws(
            dev, dtype, nzo, nc, ne, int(mesh.n_verts),
            need_c_trisk=True, defer_trisk_bufs=not pin_mom_ws,
        )
        lap2_u_wet, lap2_nu4_c = dispatch_ogcm_vec_lap_dyn_nu4_wet_metal(
            mesh, u_edge=u, wet_cf=wet_cf, wet_vf_int=wet_vf_int, wet_ef=wet_ef,
            dc2=dc2, nu4_munk_nd=nu_4_nd, nu4_max_nd=nu4_max_nd,
            c_smag=C_SMAG_BIHARM_OGCM, c_leith=C_LEITH_BIHARM_OGCM,
            div_buf=ws_bc["div_u"], zeta_buf=ws_bc["zeta"],
            lap_out=ws_bc["lap2"], lap_nu4_out=ws_bc["f_fixed"],
        )
        lap4_u = dispatch_ogcm_vec_lap_wet_metal(
            mesh, u_edge=lap2_nu4_c, wet_cf=wet_cf, wet_vf=wet_vf_int, wet_ef=wet_ef,
            div_buf=ws_bc["div"], zeta_buf=ws_bc["zeta"], lap_out=ws_bc["lap4"],
        )
        lap4_u.mul_(dc2)
        # Fold `p_bt0` and `+a_div * grad(div u)` directly into Bernoulli potential `-inv_rho * grad(p_bern)`
        p_bern = dispatch_ogcm_ke_pbern_cell_metal(
            u=u,
            p_baroc=p_baroc,
            eta_old=eta_old,
            eoc_i32=eoc_i32,
            active_w_c=active_w_c,
            w_vor_edge=w_vor_edge,
            wet_cf=wet_cf,
            rho_sw=C.RHO_SEAWATER,
            gravity=C.GRAVITY,
            a_div=a_div,
            div_u=ws_bc["div_u"],
        )

        # Fused GPU baroclinic RK3 + wet-skipping TRiSK Coriolis + vertical momentum advection
        f_fixed = dispatch_ogcm_baroclinic_f_fixed_metal(
            mesh,
            p_baroc=p_bern, lap2_u=lap2_u_wet, lap4_u=lap4_u, tau_n_e=tau_n_e,
            h_e0_safe=h_e_safe[0], wet_ef=wet_ef, a_h=a_h_nd, nu_4=1.0, out=ws_bc["f_fixed"],
            u_cur=u, w_vel=(None if use_ws3_mom else ogcm.w_vel),
            dz_int_e=cache["dz_int_e"], wet_int_ef=wet_int_ef, dt=dt,
            tau_w_over_h_e=tau_w_over_h_e,
        )
        w_vor_u2 = ke_c = p_bern = lap2_u_wet = lap4_u = None  # type: ignore[assignment]
        if not pin_mom_ws:
            ws_bc.pop("div_u", None)
            ws_bc.pop("div", None)
        eta_buf = ws_bc.get("eta")
        if eta_buf is None:
            eta_buf = torch.zeros((nzo, ne, 2), device=dev, dtype=dtype)
        cor_buf = ws_bc.get("cor")
        if cor_buf is None:
            cor_buf = torch.zeros((nzo, ne), device=dev, dtype=dtype)
        f_stage_c = torch.empty_like(f_fixed) if use_ws3_mom else None
        u_s = u
        u_out_seq = (ws_bc["u_a"], ws_bc["u_b"], ws_bc["u_a"])
        for rk_dt, u_dst in zip((dt / 3.0, 0.5 * dt, dt), u_out_seq):
            cor_3d = dispatch_ogcm_trisk_coriolis_wet_metal(
                mesh, u_edge=u_s, wet_vf=wet_vf, wet_ef=wet_ef,
                zeta_buf=ws_bc["zeta"], eta_buf=eta_buf, rot_out=cor_buf,
                pre_zeroed=True, h_e_safe=h_e_safe,
            )
            if use_ws3_mom:
                assert f_stage_c is not None
                f_use_c = dispatch_ogcm_vadv_ws3_edge_metal(
                    mesh, f_base=f_fixed, u_s=u_s, w_vel=ogcm.w_vel,
                    h_e_safe=h_e_safe, dz_int_e=cache["dz_int_e"],
                    wet_ef=wet_ef, wet_int_ef=wet_int_ef, dt=dt, out=f_stage_c,
                )
            else:
                f_use_c = f_fixed
            u_s = dispatch_ogcm_baroclinic_rk3_update_metal(
                u0=u, u_s=u_s, cor_3d=cor_3d, f_fixed=f_use_c,
                is_bot_f=is_bot_f, wet_ef=wet_ef,
                rk_dt=rk_dt, r_rayleigh=R_RAYLEIGH_OCN, out=u_dst,
            )
        u_star = u_s
        f_fixed = f_stage_c = cor_3d = eta_buf = cor_buf = u_s = u_out_seq = ws_bc = None  # type: ignore[assignment]
        if 1 <= nzo <= 64 and u_star.dtype == torch.float32:
            u_star_raw = dispatch_ogcm_mom_vdiff_metal(
                mesh,
                u_star=u_star, av_diag=av_diag, h_e_safe=h_e_safe,
                dz_int_e=cache["dz_int_e"], wet_ef=wet_ef, wet_int_ef=wet_int_ef,
                dt=dt,
            )
        else:
            av_e = 0.5 * (av_diag[:, c0] + av_diag[:, c1])
            c_mom = (dt * av_e / cache["dz_int_e"]) * wet_int_ef
            z_row = torch.zeros_like(u[0:1])
            a_m = torch.cat([z_row, -c_mom / h_e_safe[1:]], dim=0)
            d_m = torch.cat([-c_mom / h_e_safe[:-1], z_row], dim=0)
            b_m = 1.0 - a_m - d_m
            u_star_raw = solve_tridiagonal_batched(a_m, b_m, d_m, u_star)
        u_star = None  # type: ignore[assignment]
    else:
        wet_vf_c = (wet_ef[:, mesh.edges_on_vert].sum(dim=-1) > 2.5).to(dtype)
        inv_dv_safe = 1.0 / torch.clamp(mesh.dv_edge, min=100.0)
        div_u_wet = compute_scvt_divergence(mesh, u) * wet_cf
        zeta_v_wet = compute_scvt_vorticity(mesh, u) * wet_vf_c
        d0_e, d1_e = div_u_wet[:, c0], div_u_wet[:, c1]
        z0_e, z1_e = zeta_v_wet[:, v0_e], zeta_v_wet[:, v1_e]
        gd_e = (d1_e - d0_e) / mesh.dc_edge
        cz_e = (z1_e - z0_e) * inv_dv_safe
        lap2_u_nd = (dc2 * (gd_e - cz_e)) * wet_ef
        dc_loc = torch.clamp(mesh.dc_edge, min=1.0)
        r_dc2 = torch.clamp((dc_loc * dc_loc) / max(dc2, 1.0), max=4.0)
        r_dc4 = (r_dc2 * r_dc2).unsqueeze(0)
        s_vd = torch.sqrt(torch.clamp(0.5 * (z0_e * z0_e + z1_e * z1_e + d0_e * d0_e + d1_e * d1_e), min=0.0))
        s_leith = dc_loc.unsqueeze(0) * torch.sqrt(torch.clamp(cz_e * cz_e + gd_e * gd_e, min=0.0))
        nu4_eff_nd = torch.clamp(
            torch.maximum(
                torch.full_like(s_vd, nu_4_nd),
                (C_SMAG_BIHARM_OGCM * s_vd + C_LEITH_BIHARM_OGCM * s_leith) * r_dc4,
            ),
            min=0.0,
            max=nu4_max_nd,
        )
        lap2_nu4_nd = (nu4_eff_nd * lap2_u_nd) * wet_ef
        div4_wet = compute_scvt_divergence(mesh, lap2_nu4_nd) * wet_cf
        zeta4_wet = compute_scvt_vorticity(mesh, lap2_nu4_nd) * wet_vf_c
        lap4_u_nd = (
            dc2
            * (
                (div4_wet[:, c1] - div4_wet[:, c0]) / mesh.dc_edge
                - (zeta4_wet[:, v1_e] - zeta4_wet[:, v0_e]) * inv_dv_safe
            )
        ) * wet_ef
        visc_h_edge = (a_h_nd * lap2_u_nd - lap4_u_nd) * wet_ef
        w_vor_u2 = w_vor_edge.unsqueeze(0) * (u * u)
        ke_c = (
            0.5
            * (w_vor_u2[:, mesh.edges_on_cell] * cache["active_eoc"].unsqueeze(0)).sum(dim=-1)
            * cache["inv_area_c"].unsqueeze(0)
            * wet_cf
        )
        # Match GPU Bernoulli potential with wet-masked divergence damping (-a_div * div_u_wet)
        p_bern = (p_baroc + p_bt0 + C.RHO_SEAWATER * (ke_c - a_div * div_u_wet)) * wet_cf
        bc_rk3_fn = maybe_cuda_compile(_ogcm_baroclinic_rk3_core, device=dev)
        u_star, a_m, b_m, d_m = bc_rk3_fn(
            u, visc_h_edge, p_bern, av_diag, tau_n_e,
            mesh.f_vert, mesh.edges_on_vert, cache["vort_w"],
            v0_e, v1_e, ep_idx, w_trisk, c0, c1, inv_dc_edge,
            cache["is_bot_e"], h_e_safe, cache["dz_int_e"], wet_ef, wet_int_ef, 1.0, dt,
            ogcm.w_vel, tau_w_over_h_e=tau_w_over_h_e,
            enable_ws3_vertical_momentum=use_ws3_mom,
        )
        u_star_raw = solve_tridiagonal_batched(a_m, b_m, d_m, u_star)

    # 5. Split-Explicit 2D Barotropic Free-Surface Mode (Generalized Forward-Backward, Shchepetkin & McWilliams 2005)
    h_col_e_safe = cache["h_col_e_safe"]
    ocn_e0f = cache["ocn_e0f"]
    h_max = cache["h_max"]
    c_bt = math.sqrt(C.GRAVITY * max(h_max, 50.0))
    dt_bt_cfl = 0.62 * dc_min / max(c_bt, 10.0)
    n_bt = max(1, min(int(math.ceil(dt / max(dt_bt_cfl, 1.0))), 512))
    dt_bt = dt / float(n_bt)

    u_prev_baro = (
        dispatch_ogcm_baro_vsum_edge_metal(u=u, h_e=h_e, h_col_e_safe=h_col_e_safe, ocn_e0f=ocn_e0f)
        if use_gpu_ogcm
        else (u * h_e).sum(dim=0) / h_col_e_safe * ocn_e0f
    )
    u = None  # type: ignore[assignment]
    g_inv_dc = -C.GRAVITY * inv_dc_edge
    eoc = mesh.edges_on_cell  # [nc, 6]
    div_w = cache["div_w"]

    if use_gpu_ogcm:
        u_star = u_star_raw.mul_(wet_ef)
        u_star_raw = None  # type: ignore[assignment]
        u_star_baro = dispatch_ogcm_baro_vsum_edge_metal(u=u_star, h_e=h_e, h_col_e_safe=h_col_e_safe, ocn_e0f=ocn_e0f)
        r_bt_pert = 1.0 / max(dt, 1.0)
        pgf_bt0 = g_inv_dc * (eta_old[c1] - eta_old[c0]) * ocn_e0f
        f_baro = (u_star_baro - u_prev_baro) / max(dt, 1.0) - pgf_bt0 + r_bt_pert * u_prev_baro
        u_bt, u_bt_mean = dispatch_ogcm_barotropic_rk3_metal(
            u_bt_init=(ogcm.u_baro.mul_(ocn_e0f) if pin_ocn_ws else (ogcm.u_baro * ocn_e0f)),
            eta_init=eta_old,
            f_baro=f_baro,
            g_inv_dc=g_inv_dc,
            h_col_e=ogcm.h_col_e,
            ocn_e0f=ocn_e0f,
            is_ocn_f=is_ocn_f,
            c0_i32=c0_i32,
            c1_i32=c1_i32,
            eoc_i32=eoc_i32,
            div_w=div_w,
            n_bt=n_bt,
            dt_bt=dt_bt,
        )
    else:
        baro_fn = maybe_cuda_compile(_ogcm_barotropic_rk3_core, device=dev)
        u_star, u_star_baro, u_bt, u_bt_mean = baro_fn(
            u_star_raw, u_prev_baro, ogcm.u_baro, eta_old, g_inv_dc, h_e, ogcm.h_col_e, h_col_e_safe,
            wet_ef, ocn_e0f, is_ocn_f, c0, c1, eoc, div_w, n_bt, dt_bt, dt,
        )
    # Time-filtered barotropic mode matches u_new depth mean (Ringler et al., 2013; Shchepetkin & McWilliams, 2005)
    ogcm.u_baro = u_bt_mean

    # 6-7. GM90 Eddy Bolus, Mass-Conserving Vertical Velocity `w`, Free Surface `eta` & Redi Kv
    # Update prognostic subgrid mesoscale eddy energy E_eddy (exact expm1 lag) and Ferrari & Nikurashin (2010)
    # cross-jet kinematic suppression before evaluating both GM bolus and Redi isopycnal diffusion.
    if enable_scale_aware_gm:
        update_dynamic_gm_eddy_suppression(
            ogcm, rho_anom, u_star, mesh, cache, dt,
            gm_fn10_gamma=gm_fn10_gamma, gm_eddy_tau_days=gm_eddy_tau_days,
        )
    else:
        cache["gm_dynamic_on"] = False
    # Resolution-aware Redi (optional): the isopycnal tracer diffusivity follows the same Hallberg (2013)
    # eddy-resolution factor R(L_d/dx) as the GM bolus so both eddy closures vanish together where the
    # first baroclinic deformation radius is resolved (AOBA Formulation Eq. (9.7)).
    cache["redi_scale_on"] = bool(enable_scale_aware_redi)
    h_e_redi, w_vor_edge = redi_edge_fields(cache, h_e)
    active_eoc = cache["active_eoc"]
    inv_area_c = cache["inv_area_c"]
    active_w_c = cache.get("active_w_c")
    if active_w_c is None:
        active_w_c = (active_eoc * inv_area_c.unsqueeze(-1)).contiguous()
        cache["active_w_c"] = active_w_c
    # P-5: Enforce zero wet-ocean area-weighted mean on dynamical free-surface eta (Boussinesq gauge)
    # and integrate global net freshwater/calving into eustatic sea-level accumulator `eta_eustatic_m_t`
    # purely on-device (normalized float32 on MPS, float64 on CUDA/CPU; zero .item() host sync).
    a_wet = cache.get("a_wet_norm")
    a_wet_sum = cache.get("a_wet_norm_sum")
    if a_wet is None or a_wet_sum is None:
        a_raw = mesh.area_cell.to(device=dev, dtype=dtype)
        a_mean_sc = torch.clamp(a_raw.mean(), min=1.0)
        a_wet = ((a_raw / a_mean_sc) * is_ocn_f).contiguous()
        a_wet_sum = torch.clamp(a_wet.sum(), min=1.0e-12)
        cache["a_wet_norm"] = a_wet
        cache["a_wet_norm_sum"] = a_wet_sum
    if dev.type != "mps":
        a_w64 = cache.get("a_w64")
        a_w64_sum = cache.get("a_w64_sum")
        if a_w64 is None or a_w64_sum is None:
            a_w64 = a_wet.to(torch.float64)
            a_w64_sum = torch.clamp(a_w64.sum(), min=1.0e-12)
            cache["a_w64"] = a_w64
            cache["a_w64_sum"] = a_w64_sum

    if use_gpu_ogcm:
        u_new, sx_int, h_u_edge, s2_edge_w = dispatch_ogcm_gm_bolus_edge_metal(
            mesh,
            w_vor_edge=w_vor_edge, u_star=u_star, u_bt_mean=u_bt_mean, u_star_baro=u_star_baro,
            rho_anom=rho_anom, T=T, z_c=ogcm.z_c, dz_c_int=dz_c_int, wet_int_cf=wet_int_cf,
            h_bl=h_bl, h_e=h_e, h_e_safe=h_e_safe, z_int_m=ogcm.z_w[1:-1],
            wet_ef=wet_ef, wet_int_ef=wet_int_ef,
            gm_scale_e=cache["gm_scale_e"] if enable_scale_aware_gm else None,
            fk_coef_e=cache["fk_coef_e"] if enable_submeso else None,
            kappa_gm=KAPPA_GM, gm_slope_max=GM_SLOPE_MAX,
            gm_slope_taper_c=GM_SLOPE_TAPER_C, gm_slope_taper_d=GM_SLOPE_TAPER_D,
            eos_az=EOS_ALPHA_Z, t_ref_eos=T_REF_EOS_K,
            enable_scale_aware_gm=enable_scale_aware_gm,
            enable_submeso=enable_submeso,
            enable_full_redi=bool(ENABLE_FULL_REDI),
        )
        # Fused Metal/CUDA SCVT divergence (zero [nzo, nc, 6] allocation!)
        div_hu = compute_scvt_divergence(mesh, h_u_edge)
        if ENABLE_FULL_REDI:
            s2_cell = dispatch_scvt_weighted_edge_sum_metal(mesh, s2_edge_w, active_w_c)
            kv_redi = (KAPPA_REDI_HORIZ * s2_cell) * wet_int_cf
        else:
            kv_redi = torch.zeros_like(wet_int_cf)
        if use_gpu_ogcm:
            w_vel, w_up0 = dispatch_ogcm_w_continuity_metal(div_hu=div_hu, wet_cf=wet_cf)
            eta_raw = torch.clamp((eta_old + dt * w_up0) * is_ocn_f, -5.0, 5.0)
            fw_net_m_s = (r_coast + precip_cell - evap_cell) / C.RHO_SEAWATER
            if dev.type == "mps":
                eta_mean = (eta_raw * a_wet).sum() / a_wet_sum
                d_eust = ((fw_net_m_s * a_wet).sum() / a_wet_sum) * float(dt)
            else:
                eta_mean = ((eta_raw.to(torch.float64) * a_w64).sum() / a_w64_sum).to(dtype)
                d_eust = (((fw_net_m_s.to(torch.float64) * a_w64).sum() / a_w64_sum) * float(dt)).to(dtype)
            eta_new = torch.clamp((eta_raw - eta_mean) * is_ocn_f, -5.0, 5.0)
            h0_min = 0.5 * h_c_safe[0]
            h0_new = torch.maximum(h_c_safe[0] + eta_new, h0_min)
            dh0_eff = h0_new - torch.maximum(h_c_safe[0] + eta_old, h0_min)
        elif dev.type == "mps":
            div_hu_w = div_hu * wet_cf
            w_up = -torch.flip(torch.cumsum(torch.flip(div_hu_w, dims=[0]), dim=0), dims=[0]) * wet_cf
            z_c = torch.zeros_like(div_hu_w[0:1])
            w_vel = torch.cat([z_c, w_up[1:], z_c], dim=0)
            eta_raw = torch.clamp((eta_old + dt * w_up[0]) * is_ocn_f, -5.0, 5.0)
            eta_mean = (eta_raw * a_wet).sum() / a_wet_sum
            eta_new = torch.clamp((eta_raw - eta_mean) * is_ocn_f, -5.0, 5.0)
            h0_min = 0.5 * h_c_safe[0]
            h0_new = torch.maximum(h_c_safe[0] + eta_new, h0_min)
            dh0_eff = h0_new - torch.maximum(h_c_safe[0] + eta_old, h0_min)
            fw_net_m_s = (r_coast + precip_cell - evap_cell) / C.RHO_SEAWATER
            d_eust = ((fw_net_m_s * a_wet).sum() / a_wet_sum) * float(dt)
            div_hu_w = w_up = None  # type: ignore[assignment]
        else:
            cont_eta_fn = maybe_cuda_compile(_ogcm_continuity_eta_gauge_pure, device=dev)
            w_vel, eta_new, h0_new, dh0_eff, d_eust = cont_eta_fn(
                div_hu, wet_cf, eta_old, h_c_safe[0], is_ocn_f, a_w64, a_w64_sum,
                r_coast, precip_cell, evap_cell, float(dt),
            )
        div_hu = s2_edge_w = None  # type: ignore[assignment]
    else:
        gm_w_fn = maybe_cuda_compile(_ogcm_gm_and_w_core, device=dev)
        u_new, sx_int, h_u_edge, w_vel, eta_new, h0_new, dh0_eff, kv_redi = gm_w_fn(
            u_star, u_bt_mean, u_star_baro, rho_anom, T, z_c_2d, h_bl, eta_old,
            h_e, h_e_safe, h_c_safe, dz_c_int, z_int_m, inv_dc_edge,
            wet_cf, wet_ef, wet_int_cf, wet_int_ef, is_ocn_f,
            c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
            dt, bool(ENABLE_FULL_REDI),
            cache["gm_scale_e"] if enable_scale_aware_gm else None,
            cache["fk_coef_e"] if enable_submeso else None,
            bool(enable_submeso),
        )
        if dev.type == "mps":
            eta_mean = (eta_new * a_wet).sum() / a_wet_sum
        else:
            eta_mean = ((eta_new.to(torch.float64) * a_w64).sum() / a_w64_sum).to(dtype)
        eta_new = torch.clamp((eta_new - eta_mean) * is_ocn_f, -5.0, 5.0)
        h0_min = 0.5 * h_c_safe[0]
        h0_new = torch.maximum(h_c_safe[0] + eta_new, h0_min)
        dh0_eff = h0_new - torch.maximum(h_c_safe[0] + eta_old, h0_min)

        fw_net_m_s = (r_coast + precip_cell - evap_cell) / C.RHO_SEAWATER
        if dev.type == "mps":
            d_eust = ((fw_net_m_s * a_wet).sum() / a_wet_sum) * float(dt)
        else:
            d_eust = (((fw_net_m_s.to(torch.float64) * a_w64).sum() / a_w64_sum) * float(dt)).to(dtype)
    eust_prev = ogcm.eta_eustatic_m_t if ogcm.eta_eustatic_m_t is not None else torch.zeros((1,), device=dev, dtype=dtype)
    eust_comp_prev = ogcm.eta_eustatic_comp_t if ogcm.eta_eustatic_comp_t is not None else torch.zeros((1,), device=dev, dtype=dtype)
    ogcm.eta_eustatic_m_t, ogcm.eta_eustatic_comp_t = _kahan_add(eust_prev, d_eust.reshape(1), eust_comp_prev)

    if u_vert_star is not None:
        ogcm.u_vert_xyz = sync_ogcm_post_barotropic_vert_velocity(mesh, u_vert_star, u_new, u_star, wet_ef)
    ogcm.u_edge = u_new
    ogcm.eta = eta_new
    ogcm.w_vel = w_vel
    # Release dead momentum intermediates/workspaces before 3D FCT tracer advection allocates its buffers
    p_baroc = p_bt0 = u_star = u_star_raw = u_vert_star = u_star_baro = u_bt_mean = None  # type: ignore[assignment]
    maybe_reclaim_device_cache(dev, threshold_frac=0.78, release_transient_ws=(dev.type != "cuda"), ws_scope="momentum")

    # 8. 3D Conservative Flux-Form Tracer Advection (Anomaly Form q' = q - q_ref to minimize float32 cancellation)
    #    + Full Rotated Redi Diffusion + KPP Non-Local Flux + Neumaier/Kahan Compensated Summation
    #    + Optional Bryan (1984) smooth deep-ocean tracer acceleration alpha(z) for offline spin-up.
    use_deep_accel = float(deep_tracer_accel) > 1.0001
    alpha_z: torch.Tensor | None = None
    if use_deep_accel:
        akey = ("bryan_alpha", round(float(deep_tracer_accel), 4))
        alpha_z = cache.get(akey)
        if alpha_z is None:
            s_z = torch.clamp((ogcm.z_c.to(dtype) - 300.0) / 1200.0, 0.0, 1.0)
            alpha_1d = 1.0 + (float(deep_tracer_accel) - 1.0) * 0.5 * (1.0 - torch.cos(math.pi * s_z))
            alpha_z = alpha_1d.unsqueeze(1).contiguous()  # [nzo, 1]
            cache[akey] = alpha_z
        T_pre_adv, S_pre_adv = T, S
        t_comp_pre, s_comp_pre = t_comp, s_comp

    if enable_fct_zstar:
        # FESOM2-style exact z* proportional column stretching h*_k = h_c * (1 + eta / H) + Zalesak FCT
        # (Danilov et al., 2017; Adcroft & Campin, 2004). Exact continuity:
        # (h*_new - h*_old)/dt + div_h(h_u_edge) - (w*_below - w*_above) == 0 at EVERY layer k!
        h_col_s = cache["h_col_safe"]
        scale_old = torch.clamp(1.0 + eta_old / h_col_s, min=0.5, max=1.5)
        scale_new = torch.clamp(1.0 + eta_new / h_col_s, min=0.5, max=1.5)
        # Static vertical fraction below each interior interface (cached once!)
        frac_below = cache.get("frac_below")
        if frac_below is None:
            h_below = torch.flip(torch.cumsum(torch.flip(h_c, dims=[0]), dim=0), dims=[0])
            frac_below = ((h_below[1:] / h_col_s.unsqueeze(0)) * wet_int_cf).contiguous()
            cache["frac_below"] = frac_below
        deta_dt_eff = ((eta_new - eta_old) / max(dt, 1.0)) * is_ocn_f
        ts_ref = cache.get("ts_ref_b")
        if ts_ref is None:
            ts_ref = torch.tensor([T_REF_EOS_K, S_REF_PSU], device=dev, dtype=T.dtype).view(2, 1, 1)
            cache["ts_ref_b"] = ts_ref
        if use_gpu_ogcm:
            h_old_z, h_new_z, w_star = dispatch_ogcm_zstar_h_w_metal(
                h_c=h_c,
                scale_old=scale_old,
                scale_new=scale_new,
                deta_dt_eff=deta_dt_eff,
                frac_below=frac_below,
                wet_int_cf=wet_int_cf,
                w_vel=w_vel,
            )
            ts_q_in, ts_c_in, ts_f_in = dispatch_ogcm_pack_ts3_metal(
                t_in=T, s_in=S, tc_in=t_comp, sc_in=s_comp, ft_in=f_nl_t, fs_in=f_nl_s,
            )
            ts_q, ts_c = dispatch_ogcm_fct_zstar_metal(
                q=ts_q_in,
                q_comp=ts_c_in,
                f_nl_q=ts_f_in,
                h_u_edge=h_u_edge,
                sx_int=sx_int,
                w_star=w_star,
                h_e=h_e_redi,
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
                q_ref=ts_ref,
                dt=dt,
                kappa_redi=float(KAPPA_REDI_HORIZ),
                enable_full_redi=bool(ENABLE_FULL_REDI),
                in_place=True,
            )
        else:
            from aoba.kernels_physics import resolve_ogcm_fct_dt_max

            h_old_z = h_c * scale_old.unsqueeze(0)
            h_new_z = h_c * scale_new.unsqueeze(0)
            w_star_int = (w_vel[1:-1] - frac_below * deta_dt_eff.unsqueeze(0)) * wet_int_cf
            z_w0 = torch.zeros_like(w_vel[0:1])
            w_star = torch.cat([z_w0, w_star_int, z_w0], dim=0)
            dt_fct_max = resolve_ogcm_fct_dt_max(dc_min, float(KAPPA_REDI_HORIZ))
            fct_b_fn = maybe_cuda_compile(_ogcm_advect_fct_zstar_batch, device=dev)
            ts_q, ts_c = fct_b_fn(
                torch.stack([T, S], dim=0),
                torch.stack([t_comp, s_comp], dim=0),
                torch.stack([f_nl_t, f_nl_s], dim=0),
                h_u_edge, sx_int, w_star, h_e_redi, h_old_z, h_new_z,
                dz_c_int, inv_dc_edge, wet_cf, wet_ef, wet_int_cf, wet_int_ef,
                c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
                ts_ref, dt, bool(ENABLE_FULL_REDI), dt_fct_max,
            )
        T, S = ts_q[0], ts_q[1]
        t_comp, s_comp = ts_c[0], ts_c[1]
    else:
        ts_ref = cache.get("ts_ref_b")
        if ts_ref is None:
            ts_ref = torch.tensor([T_REF_EOS_K, S_REF_PSU], device=dev, dtype=T.dtype).view(2, 1, 1)
            cache["ts_ref_b"] = ts_ref
        adv_b_fn = maybe_cuda_compile(_ogcm_advect_redi_batch, device=dev)
        ts_q, ts_c = adv_b_fn(
            torch.stack([T, S], dim=0),
            torch.stack([t_comp, s_comp], dim=0),
            torch.stack([f_nl_t, f_nl_s], dim=0),
            h_u_edge, sx_int, w_vel, h_e_redi, h_c_safe, h0_new, dh0_eff,
            dz_c_int, inv_dc_edge, wet_cf, wet_ef, wet_int_cf, wet_int_ef,
            c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
            ts_ref, dt, bool(ENABLE_FULL_REDI),
        )
        T, S = ts_q[0], ts_q[1]
        t_comp, s_comp = ts_c[0], ts_c[1]

    if use_deep_accel and alpha_z is not None:
        deep_mask = (alpha_z > 1.0001) & wet_c
        T_acc, t_comp_acc = _kahan_add(T_pre_adv, alpha_z * (T - T_pre_adv), t_comp_pre)
        S_acc, s_comp_acc = _kahan_add(S_pre_adv, alpha_z * (S - S_pre_adv), s_comp_pre)
        t_acc_pin = (T_acc < 270.0) | (T_acc > 315.0)
        s_acc_pin = (S_acc < 0.5) | (S_acc > 45.0)
        T = torch.where(deep_mask, torch.clamp(T_acc, min=270.0, max=315.0), T)
        S = torch.where(deep_mask, torch.clamp(S_acc, min=0.5, max=45.0), S)
        t_comp = torch.where(deep_mask, torch.where(t_acc_pin, torch.zeros_like(t_comp_acc), t_comp_acc), t_comp)
        s_comp = torch.where(deep_mask, torch.where(s_acc_pin, torch.zeros_like(s_comp_acc), s_comp_acc), s_comp)

    # 9-10. Strictly Conservative Flux-Increment Implicit Vertical Mixing (Float32-Safe!) & Freezing Check
    #    Solving `(I + L) dq = -L q` and reconstructing telescoping fluxes `F_imp = c_dif * d(q + dq)`
    #    prevents float32 diagonal underflow (`1.0f + c_dif/h == 1.0f` in the abyssal ocean) from
    #    creating spurious heat/salt, while `_kahan_add` retains sub-ULP deep-ocean tendencies.
    #    Under Bryan (1984) deep acceleration, dividing h_c_vdiff by alpha(z) preserves unconditional
    #    implicit stability and exact Bryan-weighted conservation sum_k (h_k / alpha_k) q_k.
    h_c_vdiff_phys = torch.clamp(h_new_z, min=1.0) if enable_fct_zstar else h_c_safe
    h_c_vdiff = (h_c_vdiff_phys / alpha_z) if (use_deep_accel and alpha_z is not None) else h_c_vdiff_phys
    h0_vdiff = h_c_vdiff_phys[0] if enable_fct_zstar else h0_new
    a_t: torch.Tensor | None = None
    b_t: torch.Tensor | None = None
    d_t: torch.Tensor | None = None
    c_dif: torch.Tensor | None = None
    h_eff: torch.Tensor | None = None
    if use_gpu_ogcm and 2 <= nzo <= 64 and T.dtype == torch.float32:
        T, t_comp, S, s_comp, kv, sfc.t_ocean_ml, sfc.m_seaice = dispatch_ogcm_tracer_vdiff_freeze_metal(
            T=T, t_comp=t_comp, S=S, s_comp=s_comp,
            kv_diag=kv_diag, kv_redi=kv_redi, z_c=ogcm.z_c,
            dz_c_int=dz_c_int, h_c_safe=h_c_vdiff, h0_new=h0_vdiff, h0_frz=h0_vdiff,
            wet_cf=wet_cf, wet_int_cf=wet_int_cf,
            sfc_m_seaice=sfc.m_seaice, sfc_t_ocean_ml=sfc.t_ocean_ml,
            dt=dt, t_ref_eos=T_REF_EOS_K, s_ref_psu=S_REF_PSU, s_seaice_psu=S_SEAICE_PSU,
            eos_a0=EOS_ALPHA0, eos_at=EOS_ALPHA_T, eos_az=EOS_ALPHA_Z, eos_as=EOS_ALPHA_S,
            eos_b0=EOS_BETA0, kappa_v_conv=KAPPA_V_CONV,
        )
        ogcm.kv_last = kv
    else:
        vdiff_prep_fn = maybe_cuda_compile(_ogcm_vdiff_prep_core, device=dev)
        kv, c_dif, h_eff, a_t, b_t, d_t, t_diff, s_diff, rhs_t, rhs_s = vdiff_prep_fn(
            T, S, kv_diag, kv_redi, z_c_2d, dz_c_int, h_c_vdiff, h0_vdiff,
            wet_cf, wet_int_c, wet_int_cf, dt,
        )
        ogcm.kv_last = kv

        nc = T.shape[1]
        dts_imp = solve_tridiagonal_batched(
            torch.cat([a_t, a_t], dim=1),
            torch.cat([b_t, b_t], dim=1),
            torch.cat([d_t, d_t], dim=1),
            torch.cat([rhs_t, rhs_s], dim=1),
        )
        dt_imp, ds_imp = dts_imp[:, :nc], dts_imp[:, nc:]

        vdiff_post_fn = maybe_cuda_compile(_ogcm_vdiff_post_freeze_core, device=dev)
        T, t_comp, S, s_comp, sfc.t_ocean_ml, sfc.m_seaice = vdiff_post_fn(
            T, t_comp, S, s_comp, t_diff, s_diff, dt_imp, ds_imp,
            c_dif, h_eff, h_c_safe, wet_c, wet_cf, is_ocean, is_ocn_f,
            sfc.m_seaice, sfc.t_ocean_ml,
        )
    ogcm.temp = T
    ogcm.sal = S
    ogcm.t_comp = t_comp
    ogcm.s_comp = s_comp

    # 10b. FlexPFT Marine Biogeochemistry & OMIP/mocsy 2.0 Carbonate Chemistry
    bgc_acc_out: tuple[torch.Tensor, ...] | None = None
    need_bgc_sfc = (bgc_acc_mode > 0) or (ogcm.bgc is not None and step_bgc)
    if need_bgc_sfc:
        from aoba.ocean_bgc import PAR_FRAC_SW, step_ocean_bgc_flexpft

        par_in = (
            sw_par_ocn
            if sw_par_ocn is not None
            else (PAR_FRAC_SW * torch.clamp(sw_net_ocn, min=0.0) if sw_net_ocn is not None else torch.zeros_like(sfc.t_ocean_ml))
        )
        if u10_ocn is not None:
            u10_in = u10_ocn
        else:
            # Fallback 10 m wind speed estimate from surface wind stress magnitude |tau| = rho_a * C_d * u10^2
            tau_mag = torch.sqrt(tau_x_sfc * tau_x_sfc + tau_y_sfc * tau_y_sfc + 1.0e-12)
            u10_in = torch.sqrt(tau_mag / (1.225 * 1.3e-3))

        w_bgc_cur = w_star if enable_fct_zstar else w_vel
        h_old_bgc_cur = h_old_z if enable_fct_zstar else h_c_safe
        dm_fw_cur = (
            (evap_cell - precip_cell - r_coast) * dt
            + dm_swe_thermo
            + (1.0 - S_SEAICE_PSU / S_REF_PSU) * (sfc.m_seaice - ogcm.m_seaice_prev)
        ) * is_ocn_f

        if bgc_acc_mode == 1:
            bgc_acc_out = (
                h_old_bgc_cur, h_u_edge, w_bgc_cur, sx_int, kv, par_in, u10_in, f_seaice, dh0_eff, dm_fw_cur,
            )
        elif bgc_acc_mode == 2:
            assert bgc_acc_in is not None
            if pin_ocn_ws:
                bgc_acc_in[1].add_(h_u_edge)
                bgc_acc_in[2].add_(w_bgc_cur)
                bgc_acc_in[3].add_(sx_int)
                bgc_acc_in[4].add_(kv)
                bgc_acc_in[5].add_(par_in)
                bgc_acc_in[6].add_(u10_in)
                bgc_acc_in[7].add_(f_seaice)
                bgc_acc_in[8].add_(dh0_eff)
                bgc_acc_in[9].add_(dm_fw_cur)
                bgc_acc_out = bgc_acc_in
            else:
                bgc_acc_out = (
                    bgc_acc_in[0],
                    bgc_acc_in[1] + h_u_edge,
                    bgc_acc_in[2] + w_bgc_cur,
                    bgc_acc_in[3] + sx_int,
                    bgc_acc_in[4] + kv,
                    bgc_acc_in[5] + par_in,
                    bgc_acc_in[6] + u10_in,
                    bgc_acc_in[7] + f_seaice,
                    bgc_acc_in[8] + dh0_eff,
                    bgc_acc_in[9] + dm_fw_cur,
                )

    if ogcm.bgc is not None and step_bgc:
        if bgc_acc_mode == 3 and bgc_acc_in is not None and bgc_stride_k > 1:
            # Exact telescoping z* continuity over K = bgc_stride_k consecutive OGCM steps:
            # (h*_new^(K-1) - h*_old^(0)) / (K*dt) + div_h(mean(h_u_edge)) - d(mean(w*)) == 0.
            inv_k = 1.0 / float(bgc_stride_k)
            h_old_z_bgc = bgc_acc_in[0] if enable_fct_zstar else None
            hu_bgc = (bgc_acc_in[1] + h_u_edge) * inv_k
            w_avg_bgc = (bgc_acc_in[2] + (w_star if enable_fct_zstar else w_vel)) * inv_k
            w_star_bgc = w_avg_bgc if enable_fct_zstar else None
            w_vel_bgc = w_vel if enable_fct_zstar else w_avg_bgc
            sx_bgc = (bgc_acc_in[3] + sx_int) * inv_k
            kv_bgc = (bgc_acc_in[4] + kv) * inv_k
            par_bgc = (bgc_acc_in[5] + par_in) * inv_k
            u10_bgc = (bgc_acc_in[6] + u10_in) * inv_k
            fice_bgc = (bgc_acc_in[7] + f_seaice) * inv_k
            dh0_bgc = bgc_acc_in[8] + dh0_eff
            dm_fw_bgc = (bgc_acc_in[9] + dm_fw_cur) * float(dt_bgc_scale)
            dt_bgc = float(dt) * float(dt_bgc_scale) * float(bgc_stride_k)
            c_dif_bgc = (dt_bgc * kv_bgc / dz_c_int) * wet_int_cf
            h_eff_bgc = torch.cat([h0_vdiff.unsqueeze(0), h_c_vdiff_phys[1:]], dim=0)
            a_t_bgc = b_t_bgc = d_t_bgc = None
        else:
            h_old_z_bgc = h_old_z if enable_fct_zstar else None
            hu_bgc = h_u_edge
            w_star_bgc = w_star if enable_fct_zstar else None
            w_vel_bgc = w_vel
            sx_bgc = sx_int
            par_bgc = par_in
            u10_bgc = u10_in
            fice_bgc = f_seaice
            dh0_bgc = dh0_eff
            dm_fw_bgc = dm_fw_cur * float(dt_bgc_scale)
            dt_bgc = float(dt) * float(dt_bgc_scale)
            if c_dif is None or h_eff is None or abs(float(dt_bgc_scale) - 1.0) > 1.0e-6:
                c_dif_bgc = (dt_bgc * kv / dz_c_int) * wet_int_cf
                h_eff_bgc = torch.cat([h0_vdiff.unsqueeze(0), h_c_vdiff_phys[1:]], dim=0)
            else:
                c_dif_bgc = c_dif
                h_eff_bgc = torch.cat([h0_vdiff.unsqueeze(0), h_c_vdiff_phys[1:]], dim=0)
            a_t_bgc, b_t_bgc, d_t_bgc = a_t, b_t, d_t

        if (a_t_bgc is None or abs(float(dt_bgc_scale) - 1.0) > 1.0e-6 or bgc_stride_k > 1 or use_deep_accel) and not (
            use_gpu_ogcm and 2 <= nzo <= 64 and T.dtype == torch.float32
        ):
            z_row = torch.zeros_like(T[0:1])
            a_t_bgc = torch.cat([z_row, -c_dif_bgc / h_eff_bgc[1:]], dim=0)
            d_t_bgc = torch.cat([-c_dif_bgc / h_eff_bgc[:-1], z_row], dim=0)
            b_t_bgc = 1.0 - a_t_bgc - d_t_bgc

        bgc_pre = None
        if use_deep_accel and alpha_z is not None:
            bgc_fields = ("dic", "alk", "no3", "po4", "fe", "o2")
            bgc_pre = {
                fn: getattr(ogcm.bgc, fn).clone()
                for fn in bgc_fields
                if getattr(ogcm.bgc, fn, None) is not None
            }

        step_ocean_bgc_flexpft(
            bgc=ogcm.bgc,
            ogcm=ogcm,
            mesh=mesh,
            h_u_edge=hu_bgc,
            sx_int=sx_bgc,
            w_vel=w_vel_bgc,
            h0_new=h0_vdiff,
            dh0_eff=dh0_bgc,
            a_t=a_t_bgc,
            b_t=b_t_bgc,
            d_t=d_t_bgc,
            c_dif=c_dif_bgc,
            h_eff=h_eff_bgc,
            cache=cache,
            sw_par_sfc=par_bgc,
            u10_ocn=u10_bgc,
            f_seaice=fice_bgc,
            co2_ppmv=co2_ppmv,
            dt=dt_bgc,
            enable_full_redi=bool(ENABLE_FULL_REDI),
            enable_o2_omz=bool(enable_o2_omz),
            enable_marine_microbial_loop=bool(enable_marine_microbial_loop),
            marine_microbe_quasi_steady=bool(marine_microbe_quasi_steady),
            h_old_z=h_old_z_bgc,
            h_new_z=h_new_z if enable_fct_zstar else None,
            w_star=w_star_bgc,
            enable_fct_zstar=bool(enable_fct_zstar),
            c0_i32=c0_i32 if use_gpu_ogcm else None,
            c1_i32=c1_i32 if use_gpu_ogcm else None,
            eoc_i32=eoc_i32 if use_gpu_ogcm else None,
            active_w_c=active_w_c if use_gpu_ogcm else None,
            use_gpu_ogcm=bool(use_gpu_ogcm),
            dm_fw_sfc=dm_fw_bgc,
        )

        if bgc_pre is not None and alpha_z is not None:
            deep_mask = (alpha_z > 1.0001) & wet_c
            for fn, v_pre in bgc_pre.items():
                v_post = getattr(ogcm.bgc, fn)
                vmin = 100.0 if fn in ("dic", "alk") else 0.0
                v_acc = torch.clamp(v_pre + alpha_z * (v_post - v_pre), min=vmin)
                setattr(ogcm.bgc, fn, torch.where(deep_mask, v_acc, v_post))
            if ogcm.bgc.fe is not None:
                ogcm.bgc.fe_sfc = ogcm.bgc.fe[0]

    # 11. Dynamic Sea-Ice Drift (after recording thermodynamic mass change, so advection doesn't alias brine!)
    if enable_seaice_drift:
        if ogcm.seaice_evp is not None:
            from aoba.seaice_evp import step_seaice_evp_itd_voronoi

            step_seaice_evp_itd_voronoi(
                ogcm.seaice_evp, sfc, mesh, tau_x_sfc, tau_y_sfc, u_new[0], ogcm.eta, dt,
                cache=cache, enable_fct=enable_seaice_fct,
            )
        else:
            step_seaice_drift_voronoi(sfc, mesh, tau_x_sfc, tau_y_sfc, u_new[0], dt, cache=cache)

    if getattr(sfc, "s_ocean_ml", None) is not None and sfc.s_ocean_ml is not None:
        sfc.s_ocean_ml = torch.where(wet_c[0], ogcm.sal[0], sfc.s_ocean_ml)
    ogcm.m_seaice_prev = sfc.m_seaice.clone()
    ogcm.swe_seaice_prev = sfc.swe_seaice.clone()
    return bgc_acc_out


def diagnose_ocean_spinup_metrics(
    ogcm: OceanOGCMState,
    sfc: SurfaceState,
    mesh: SCVTMesh,
) -> dict[str, float]:
    """Compute float64-accumulated 3D OGCM spin-up diagnostics (T/S by depth, OHC, KE, AMOC, ACC, sea ice).

    Purely passive post-step monitoring diagnostics; does not modify model state or physics.
    """
    from aoba.surface import MC_SEAICE_CRIT

    # Reconstruct 3D cell winds on device, then transfer compact [nzo, nc] arrays to CPU float64
    # for exact global integral accumulation across all backends (CUDA, MPS, CPU).
    u_c_dev, v_c_dev = get_ogcm_cell_winds(mesh, ogcm)
    u64 = u_c_dev.detach().cpu().to(torch.float64)
    v64 = v_c_dev.detach().cpu().to(torch.float64)

    area = mesh.area_cell.detach().cpu().to(torch.float64)
    wet_c = ogcm.wet_c.detach().cpu()
    wet0 = wet_c[0]
    area_ocn = torch.where(wet0, area, torch.zeros_like(area))
    a_ocn_tot = float(area_ocn.sum().item())
    if a_ocn_tot <= 0.0:
        return {}

    h_c64 = ogcm.h_c.detach().cpu().to(torch.float64)
    eta64 = ogcm.eta.detach().cpu().to(torch.float64)
    h_col64 = torch.clamp(h_c64.sum(dim=0), min=1.0)
    zstar_fac = torch.where(wet0, torch.clamp(1.0 + eta64 / h_col64, min=0.5, max=1.5), torch.zeros_like(area))
    h_eff = h_c64 * zstar_fac.unsqueeze(0)
    vol = h_eff * area.unsqueeze(0)  # [nzo, nc] [m^3]
    v_tot = float(vol.sum().item())

    t64 = ogcm.temp.detach().cpu().to(torch.float64) + ogcm.t_comp.detach().cpu().to(torch.float64)
    s64 = ogcm.sal.detach().cpu().to(torch.float64) + ogcm.s_comp.detach().cpu().to(torch.float64)

    t_global = float((vol * t64).sum().item() / max(v_tot, 1.0))
    s_global = float((vol * s64).sum().item() / max(v_tot, 1.0))
    sst_global = float((area_ocn * t64[0]).sum().item() / a_ocn_tot)
    sss_global = float((area_ocn * s64[0]).sum().item() / a_ocn_tot)

    zc = ogcm.z_c.detach().cpu().to(torch.float64)
    def _band_mean(mask_z: torch.Tensor) -> float:
        if not bool(mask_z.any()):
            return float("nan")
        vb = vol[mask_z]
        vsum = float(vb.sum().item())
        if vsum <= 0.0:
            return float("nan")
        return float((vb * t64[mask_z]).sum().item() / vsum)

    t_upper = _band_mean(zc < 300.0)
    t_mid = _band_mean((zc >= 300.0) & (zc < 1500.0))
    t_deep = _band_mean(zc >= 1500.0)

    ohc_j = float(C.RHO_SEAWATER * C.CP_SEAWATER * (vol * (t64 - C.T_FREEZE)).sum().item())
    ohc_zj = ohc_j * 1.0e-21

    ke_jm2 = float(0.5 * C.RHO_SEAWATER * (vol * (u64 * u64 + v64 * v64)).sum().item() / a_ocn_tot)
    eta_rms = math.sqrt(float((area_ocn * eta64 * eta64).sum().item() / a_ocn_tot))

    if ogcm.h_bl is not None:
        hbl64 = ogcm.h_bl.detach().cpu().to(torch.float64)
        hbl_mean = float((area_ocn * hbl64).sum().item() / a_ocn_tot)
        hbl_max = float(torch.where(wet0, hbl64, torch.zeros_like(hbl64)).max().item())
    else:
        hbl_mean = float("nan")
        hbl_max = float("nan")

    # Hemispheric sea-ice area [10^6 km^2], NSIDC >=15% extent [10^6 km^2], and volume [10^3 km^3]
    m_si64 = sfc.m_seaice.detach().cpu().to(torch.float64)
    if getattr(ogcm, "seaice_evp", None) is not None and ogcm.seaice_evp is not None:
        f_ice = torch.clamp(ogcm.seaice_evp.a_cat.sum(dim=0).detach().cpu().to(torch.float64), 0.0, 1.0)
    else:
        f_ice = torch.clamp(torch.clamp(m_si64, min=0.0) / MC_SEAICE_CRIT, 0.0, 1.0)
    h_ice_eff = torch.clamp(m_si64, min=0.0) / C.RHO_SEAICE  # grid-cell-mean thickness [m]
    lat_rad = mesh.lat_cell.detach().cpu().to(torch.float64)
    lon_deg = torch.rad2deg(mesh.lon_cell.detach().cpu().to(torch.float64))
    lat_deg = torch.rad2deg(lat_rad)
    nh_mask = (lat_rad >= 0.0).to(torch.float64)
    sh_mask = (lat_rad < 0.0).to(torch.float64)
    ice_nh = float((area_ocn * f_ice * nh_mask).sum().item() * 1.0e-12)
    ice_sh = float((area_ocn * f_ice * sh_mask).sum().item() * 1.0e-12)
    ext_mask = (f_ice >= 0.15).to(torch.float64)
    ice_ext_nh = float((area_ocn * ext_mask * nh_mask).sum().item() * 1.0e-12)
    ice_ext_sh = float((area_ocn * ext_mask * sh_mask).sum().item() * 1.0e-12)
    ice_vol_nh = float((area_ocn * h_ice_eff * nh_mask).sum().item() * 1.0e-12)  # 10^3 km^3 (= 10^12 m^3)
    ice_vol_sh = float((area_ocn * h_ice_eff * sh_mask).sum().item() * 1.0e-12)

    # Connected Atlantic+Arctic overturning streamfunction & poleward OHT via exact Voronoi edge-cut
    atl_mask = _build_atlantic_arctic_mask(mesh, wet0)
    moc_lats = [24.0, 26.5, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0]
    atl_cut = _voronoi_meridional_cut_moc_oht(ogcm, mesh, moc_lats, basin_mask=atl_mask)
    psi_26n, oht_atl_26n = atl_cut[1]
    deep_moc = zc >= 250.0
    has_deep_moc = bool(deep_moc.any())
    if psi_26n is not None:
        psi_26n_d = psi_26n[deep_moc] if has_deep_moc else psi_26n
        zc_d = zc[deep_moc] if has_deep_moc else zc
        amoc_26n = float(psi_26n_d.max().item())
        amoc_26n_depth_m = float(zc_d[int(torch.argmax(psi_26n_d).item())].item())
    else:
        amoc_26n = 0.0
        amoc_26n_depth_m = float("nan")
    amoc_max = max(
        float((p_sv[deep_moc] if has_deep_moc else p_sv).max().item()) if p_sv is not None else 0.0
        for p_sv, _ in atl_cut
    )
    glob_30s = _voronoi_meridional_cut_moc_oht(ogcm, mesh, [-30.0], basin_mask=None)
    psi_30s, _ = glob_30s[0]
    aabw_30s = float(psi_30s.min().item()) if psi_30s is not None else 0.0

    # Antarctic Circumpolar Current (ACC) eastward volume transport through Drake Passage [Sv]
    drake = wet0 & (lon_deg >= -72.0) & (lon_deg <= -58.0) & (lat_deg >= -66.0) & (lat_deg <= -54.0)
    if bool(drake.any()):
        dlon_m = C.EARTH_RADIUS * torch.clamp(torch.cos(lat_rad[drake]), min=0.1) * math.radians(14.0)
        acc_drake = float((u64[:, drake] * h_eff[:, drake] * (area[drake] / dlon_m).unsqueeze(0)).sum().item() * 1.0e-6)
    else:
        acc_drake = 0.0

    return {
        "t_ocn_global_k": t_global,
        "t_ocn_0_300m_k": t_upper,
        "t_ocn_300_1500m_k": t_mid,
        "t_ocn_deep_k": t_deep,
        "sst_global_k": sst_global,
        "s_ocn_global_psu": s_global,
        "sss_global_psu": sss_global,
        "ohc_j": ohc_j,
        "ohc_zj": ohc_zj,
        "ocn_ke_jm2": ke_jm2,
        "ocn_eta_rms_m": eta_rms,
        "ocn_hbl_mean_m": hbl_mean,
        "ocn_hbl_max_m": hbl_max,
        "amoc_26n_sv": amoc_26n,
        "amoc_26n_depth_m": amoc_26n_depth_m,
        "amoc_max_sv": amoc_max,
        "aabw_30s_sv": aabw_30s,
        "oht_atl_26n_pw": oht_atl_26n,
        "acc_drake_sv": acc_drake,
        "seaice_nh_mkm2": ice_nh,
        "seaice_sh_mkm2": ice_sh,
        "seaice_ext_nh_mkm2": ice_ext_nh,
        "seaice_ext_sh_mkm2": ice_ext_sh,
        "seaice_vol_nh_km3": ice_vol_nh,
        "seaice_vol_sh_km3": ice_vol_sh,
    }


def _build_atlantic_arctic_mask(mesh: SCVTMesh, wet0: torch.Tensor) -> torch.Tensor:
    """Build connected Atlantic+Arctic ocean cell mask north of 34S with Bering Strait closed."""
    from collections import deque
    import numpy as np

    wet0_cpu = wet0.detach().cpu().to(torch.bool)
    wet_sig = int(wet0_cpu.sum().item())
    cached = getattr(mesh, "_atl_arc_mask_cache", None)
    if cached is not None and cached[0] == wet_sig:
        return cached[1]

    lat_deg = torch.rad2deg(mesh.lat_cell.detach().cpu().to(torch.float64)).numpy()
    lon_deg = ((torch.rad2deg(mesh.lon_cell.detach().cpu().to(torch.float64)).numpy() + 180.0) % 360.0) - 180.0
    allowed = wet0_cpu.numpy() & (lat_deg >= -36.5)
    # Cut Bering Strait (Chukchi/Alaska chokepoint)
    allowed &= ~((lat_deg > 64.0) & ((lon_deg < -164.0) | (lon_deg > 168.0)))
    # Basin envelope south of Arctic Circle to block coarse-grid Isthmus/Suez/Agulhas leakage
    lon_min = np.where(lat_deg >= 18.0, -100.0, np.where(lat_deg >= 9.0, -84.0, -70.0))
    lon_max = np.where(lat_deg < -30.0, 20.0, np.where(lat_deg < 30.0, 22.0, 42.0))
    allowed &= (lat_deg >= 66.0) | ((lon_deg >= lon_min) & (lon_deg <= lon_max))

    if not np.any(allowed):
        out = torch.zeros_like(wet0_cpu)
        setattr(mesh, "_atl_arc_mask_cache", (wet_sig, out))
        return out

    idx_allow = np.nonzero(allowed)[0]
    d2 = (lat_deg[idx_allow] - 25.0) ** 2 + (lon_deg[idx_allow] + 40.0) ** 2
    seed = int(idx_allow[int(np.argmin(d2))])

    c0 = mesh.cells_on_edge[:, 0].detach().cpu().numpy()
    c1 = mesh.cells_on_edge[:, 1].detach().cpu().numpy()
    both_ok = allowed[c0] & allowed[c1]
    adj: list[list[int]] = [[] for _ in range(int(wet0_cpu.shape[0]))]
    for a, b in zip(c0[both_ok], c1[both_ok]):
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)

    visited = np.zeros(int(wet0_cpu.shape[0]), dtype=bool)
    visited[seed] = True
    q = deque([seed])
    while q:
        cur = q.popleft()
        for nb in adj[cur]:
            if not visited[nb]:
                visited[nb] = True
                q.append(nb)

    out = torch.from_numpy(visited)
    setattr(mesh, "_atl_arc_mask_cache", (wet_sig, out))
    return out


def _eval_ogcm_moc_oht_edge_fields(
    ogcm: OceanOGCMState,
    mesh: SCVTMesh,
    edge_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3D `(u_tot, a_face, t_face, q_diff_e, c0, c1)` strictly on `edge_idx` (or all edges if `None`)."""
    dev = ogcm.u_edge.device
    dt_w = torch.float32 if dev.type == "mps" else torch.float64
    nzo = int(ogcm.nz_ocn)

    e_sel = edge_idx.to(device=dev) if edge_idx is not None else None
    u_w = (ogcm.u_edge.index_select(1, e_sel) if e_sel is not None else ogcm.u_edge).detach().to(device=dev, dtype=dt_w)
    h_e_src = ogcm.h_e.index_select(1, e_sel) if e_sel is not None else ogcm.h_e
    h_e_w = torch.clamp(h_e_src.detach().to(device=dev, dtype=dt_w), min=0.0)
    wet_e = (ogcm.wet_e.index_select(1, e_sel) if e_sel is not None else ogcm.wet_e).detach().to(device=dev)
    wet_ef = wet_e.to(dtype=dt_w)

    coe_src = mesh.cells_on_edge.index_select(0, e_sel) if e_sel is not None else mesh.cells_on_edge
    c0 = coe_src[:, 0].detach().to(device=dev)
    c1 = coe_src[:, 1].detach().to(device=dev)

    h_c0 = torch.clamp(ogcm.h_c.index_select(1, c0).detach().to(device=dev, dtype=dt_w), min=0.0)
    h_c1 = torch.clamp(ogcm.h_c.index_select(1, c1).detach().to(device=dev, dtype=dt_w), min=0.0)
    wet_c0 = ogcm.wet_c.index_select(1, c0).detach().to(device=dev)
    wet_c1 = ogcm.wet_c.index_select(1, c1).detach().to(device=dev)
    eta0 = ogcm.eta.index_select(0, c0).detach().to(device=dev, dtype=dt_w)
    eta1 = ogcm.eta.index_select(0, c1).detach().to(device=dev, dtype=dt_w)
    zstar0 = torch.where(wet_c0[0], torch.clamp(1.0 + eta0 / torch.clamp(h_c0.sum(dim=0), min=1.0), min=0.5, max=1.5), torch.zeros_like(eta0))
    zstar1 = torch.where(wet_c1[0], torch.clamp(1.0 + eta1 / torch.clamp(h_c1.sum(dim=0), min=1.0), min=0.5, max=1.5), torch.zeros_like(eta1))
    h_e_eff = h_e_w * (0.5 * (zstar0 + zstar1)).unsqueeze(0) * wet_ef

    t0 = ogcm.temp.index_select(1, c0).detach().to(device=dev, dtype=dt_w) + ogcm.t_comp.index_select(1, c0).detach().to(device=dev, dtype=dt_w)
    t1 = ogcm.temp.index_select(1, c1).detach().to(device=dev, dtype=dt_w) + ogcm.t_comp.index_select(1, c1).detach().to(device=dev, dtype=dt_w)
    s0 = ogcm.sal.index_select(1, c0).detach().to(device=dev, dtype=dt_w) + ogcm.s_comp.index_select(1, c0).detach().to(device=dev, dtype=dt_w)
    s1 = ogcm.sal.index_select(1, c1).detach().to(device=dev, dtype=dt_w) + ogcm.s_comp.index_select(1, c1).detach().to(device=dev, dtype=dt_w)

    dc_src = mesh.dc_edge.index_select(0, e_sel) if e_sel is not None else mesh.dc_edge
    dv_src = mesh.dv_edge.index_select(0, e_sel) if e_sel is not None else mesh.dv_edge
    dc_e = torch.clamp(dc_src.detach().to(device=dev, dtype=dt_w), min=100.0)
    dv_e = dv_src.detach().to(device=dev, dtype=dt_w)

    f_edge = 0.5 * (mesh.f_cell.index_select(0, c0) + mesh.f_cell.index_select(0, c1)).detach().to(device=dev, dtype=dt_w)
    hcol_src = ogcm.h_col_e.index_select(0, e_sel) if e_sel is not None else ogcm.h_col_e
    h_col_e_s = torch.clamp(hcol_src.detach().to(device=dev, dtype=dt_w), min=1.0)
    c1_bc_e = (
        2.2
        * torch.sqrt(torch.clamp(h_col_e_s / 1500.0, min=0.01, max=1.0))
        * (0.60 + 0.40 / (1.0 + (torch.abs(f_edge) / 8.0e-5) ** 2))
    )
    beta_e = 2.0 * C.OMEGA_EARTH / C.EARTH_RADIUS
    f_eff_ld = torch.maximum(torch.abs(f_edge), torch.sqrt(torch.tensor(2.0 * beta_e, device=dev, dtype=dt_w) * c1_bc_e))
    ld_edge = c1_bc_e / torch.clamp(f_eff_ld, min=1.0e-6)
    shelf_gm_taper = torch.clamp((h_col_e_s - 50.0) / 200.0, min=0.10, max=1.0)
    gm_scale_e = (1.0 / (1.0 + (ld_edge / dc_e) ** 2)) * shelf_gm_taper
    tau_sub_inv = 1.0 / (5.0 * C.SECONDS_PER_DAY)
    f_abs_e = torch.abs(f_edge)
    lf_e = torch.clamp(0.25 / torch.clamp(f_abs_e, min=1.0e-6), min=1000.0, max=15000.0)
    fk_coef_e = 0.06 * torch.clamp(dc_e / lf_e, min=1.0, max=8.0) * (f_abs_e / (f_edge * f_edge + tau_sub_inv * tau_sub_inv))

    u_gm_w = torch.zeros_like(u_w)
    sx_int = torch.zeros_like(u_w[:-1]) if nzo >= 2 else torch.zeros((0, u_w.shape[1]), device=dev, dtype=dt_w)
    if nzo >= 2:
        z_c_w = ogcm.z_c.detach().to(device=dev, dtype=dt_w).unsqueeze(1)
        z_int_m = ogcm.z_w[1:-1].detach().to(device=dev, dtype=dt_w).unsqueeze(1)
        h_c0_s = torch.clamp(h_c0, min=1.0)
        h_c1_s = torch.clamp(h_c1, min=1.0)
        h_e_s = torch.clamp(h_e_w, min=1.0)
        dz_c0_int = 0.5 * (h_c0_s[:-1] + h_c0_s[1:])
        dz_c1_int = 0.5 * (h_c1_s[:-1] + h_c1_s[1:])
        wet_int_c0f = (wet_c0[:-1] & wet_c0[1:]).to(dtype=dt_w)
        wet_int_c1f = (wet_c1[:-1] & wet_c1[1:]).to(dtype=dt_w)
        wet_int_ef = (wet_e[:-1] & wet_e[1:]).to(dtype=dt_w)
        rho0 = compute_seawater_density_anomaly(t0, s0, z_c_w) * wet_c0.to(dtype=dt_w)
        rho1 = compute_seawater_density_anomaly(t1, s1, z_c_w) * wet_c1.to(dtype=dt_w)
        drho_dx = ((rho1 - rho0) / dc_e.unsqueeze(0)) * wet_ef
        dz_z = z_c_w[1:] - z_c_w[:-1]
        drho_loc0 = (rho0[1:] - rho0[:-1]) + (C.RHO_SEAWATER * EOS_ALPHA_Z) * dz_z * (0.5 * (t0[:-1] + t0[1:]) - T_REF_EOS_K)
        drho_loc1 = (rho1[1:] - rho1[:-1]) + (C.RHO_SEAWATER * EOS_ALPHA_Z) * dz_z * (0.5 * (t1[:-1] + t1[1:]) - T_REF_EOS_K)
        drho_dz_e = 0.5 * ((drho_loc0 / dz_c0_int) * wet_int_c0f + (drho_loc1 / dz_c1_int) * wet_int_c1f)
        s_unc = torch.clamp(-(0.5 * (drho_dx[:-1] + drho_dx[1:])) / torch.clamp(drho_dz_e, min=1.0e-5), -1.0, 1.0) * wet_int_ef
        t_dm95 = 0.5 * (
            1.0 + torch.tanh(torch.clamp((GM_SLOPE_TAPER_C - torch.abs(s_unc)) / max(GM_SLOPE_TAPER_D, 1.0e-6), -15.0, 15.0))
        )
        if ogcm.h_bl is not None:
            h_bl0 = ogcm.h_bl.index_select(0, c0).detach().to(device=dev, dtype=dt_w)
            h_bl1 = ogcm.h_bl.index_select(0, c1).detach().to(device=dev, dtype=dt_w)
        else:
            h_bl0, h_bl1 = h_c0_s[0], h_c1_s[0]
        h_bl_e = torch.clamp(0.5 * (h_bl0 + h_bl1), min=1.0).unsqueeze(0)
        taper_bl = torch.clamp(z_int_m / torch.clamp(h_bl_e, min=35.0), 0.0, 1.0)
        t_redi = (taper_bl * taper_bl) * t_dm95
        sx_int = (t_redi * s_unc) * wet_int_ef
        slope_gm = torch.clamp(t_dm95 * s_unc, -GM_SLOPE_MAX, GM_SLOPE_MAX) * wet_int_ef
        t_psi = torch.clamp(z_int_m / torch.clamp(0.5 * h_bl_e, min=30.0, max=75.0), 0.0, 1.0)
        f_slope_gm = 0.65 + 0.80 * torch.clamp(torch.abs(slope_gm) / 0.0020, 0.0, 1.0)
        psi_int = (KAPPA_GM * gm_scale_e.unsqueeze(0)) * f_slope_gm * (slope_gm * t_psi)
        db_dx_ml = -(C.GRAVITY / C.RHO_SEAWATER) * drho_dx[0:1]
        z_norm = z_int_m / torch.clamp(torch.maximum(h_bl_e, h_e_s[0:1]), min=10.0)
        xi = 2.0 * torch.clamp(z_norm, 0.0, 1.0) - 1.0
        mu_fk = torch.where((z_norm > 0.0) & (z_norm < 1.0), (1.0 - xi * xi) * (1.0 + (5.0 / 21.0) * xi * xi), torch.zeros_like(z_norm))
        psi_int = psi_int + torch.clamp(fk_coef_e.unsqueeze(0) * (h_bl_e * h_bl_e) * db_dx_ml * mu_fk, -2.5, 2.5) * wet_int_ef
        psi_cap = 0.15 * torch.minimum(h_e_s[:-1], h_e_s[1:])
        psi_int = torch.clamp(psi_int, min=-psi_cap, max=psi_cap) * wet_int_ef
        z_e = torch.zeros_like(u_w[0:1])
        dpsi = torch.cat([psi_int, z_e], dim=0) - torch.cat([z_e, psi_int], dim=0)
        u_gm_w = (-dpsi / h_e_s) * wet_ef

    u_tot = (u_w + u_gm_w) * wet_ef
    dt_dx = ((t1 - t0) / dc_e.unsqueeze(0)) * wet_ef
    if nzo >= 2:
        dt_dz_e = 0.5 * (
            ((t0[1:] - t0[:-1]) / dz_c0_int) * wet_int_c0f
            + ((t1[1:] - t1[:-1]) / dz_c1_int) * wet_int_c1f
        )
        sx_dt_int = (sx_int * dt_dz_e) * wet_int_ef
        z_pad = torch.zeros_like(dt_dx[0:1])
        w_pad = torch.zeros_like(wet_int_ef[0:1])
        has_both = (torch.cat([w_pad, wet_int_ef], dim=0) > 0.5) & (torch.cat([wet_int_ef, w_pad], dim=0) > 0.5)
        sx_dt_lay = torch.where(
            has_both,
            0.5 * (torch.cat([z_pad, sx_dt_int], dim=0) + torch.cat([sx_dt_int, z_pad], dim=0)),
            torch.zeros_like(dt_dx),
        )
        grad_t_redi = (dt_dx + sx_dt_lay) * wet_ef
    else:
        grad_t_redi = dt_dx
    q_diff_e = -(KAPPA_REDI_HORIZ * gm_scale_e.unsqueeze(0) * h_e_eff * dv_e.unsqueeze(0)) * grad_t_redi
    a_face_all = h_e_eff * dv_e.unsqueeze(0)
    t_face_all = 0.5 * (t0 + t1)
    return u_tot, a_face_all, t_face_all, q_diff_e, c0, c1


def _integrate_cut_sections_cpu(
    u_cut_all: torch.Tensor,
    a_cut_all: torch.Tensor,
    t_cut_all: torch.Tensor,
    q_cut_all: torch.Tensor,
    specs: list[tuple[torch.Tensor, torch.Tensor] | None],
) -> list[tuple[torch.Tensor | None, float]]:
    results: list[tuple[torch.Tensor | None, float]] = []
    for sp in specs:
        if sp is None:
            results.append((None, 0.0))
            continue
        loc_idx, s_e = sp
        a_face = a_cut_all.index_select(1, loc_idx)
        a_tot = float(a_face.sum().item())
        if a_tot <= 0.0:
            results.append((None, 0.0))
            continue
        u_cut = u_cut_all.index_select(1, loc_idx) * s_e
        vol_layer = (u_cut * a_face).sum(dim=1)
        v_baro = vol_layer.sum() / a_tot
        vol_oc = vol_layer - v_baro * a_face.sum(dim=1)
        psi_sv = torch.cumsum(vol_oc, dim=0) * 1.0e-6

        t_face = t_cut_all.index_select(1, loc_idx)
        t_sec_mean = (t_face * a_face).sum() / a_tot
        oht_adv = ((u_cut - v_baro) * (t_face - t_sec_mean) * a_face).sum()
        oht_diff = (q_cut_all.index_select(1, loc_idx) * s_e).sum()
        oht_pw = float((C.RHO_SEAWATER * C.CP_SEAWATER * (oht_adv + oht_diff)).item() * 1.0e-15)
        results.append((psi_sv, oht_pw))
    return results


def _voronoi_meridional_cut_moc_oht(
    ogcm: OceanOGCMState,
    mesh: SCVTMesh,
    lat_targets_deg: list[float],
    basin_mask: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor | None, float]]:
    """Evaluate exact Voronoi edge-cut MOC [Sv] & total OHT [PW] (Eulerian + GM bolus + Redi diffusion)."""
    c0 = mesh.cells_on_edge[:, 0].detach().cpu()
    c1 = mesh.cells_on_edge[:, 1].detach().cpu()
    lat_deg = torch.rad2deg(mesh.lat_cell.detach().cpu().to(torch.float64))
    edge_valid = ogcm.wet_e[0].detach().cpu()
    if basin_mask is not None:
        bm = basin_mask.detach().cpu().to(torch.bool)
        edge_valid = edge_valid & bm[c0] & bm[c1]
    lat_c0 = lat_deg[c0]
    lat_c1 = lat_deg[c1]

    raw_cuts: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    idx_chunks: list[torch.Tensor] = []
    for lat_f in lat_targets_deg:
        c_pos = edge_valid & (lat_c0 < lat_f) & (lat_c1 >= lat_f)
        c_neg = edge_valid & (lat_c1 < lat_f) & (lat_c0 >= lat_f)
        idx_e = torch.nonzero(c_pos | c_neg, as_tuple=False).squeeze(-1)
        if int(idx_e.numel()) == 0:
            raw_cuts.append(None)
            continue
        s_e = torch.where(c_pos[idx_e], 1.0, -1.0).to(torch.float64).unsqueeze(0)
        raw_cuts.append((idx_e, s_e))
        idx_chunks.append(idx_e)
    if not idx_chunks:
        return [(None, 0.0) for _ in lat_targets_deg]
    uniq_idx, inv_all = torch.unique(torch.cat(idx_chunks, dim=0), sorted=True, return_inverse=True)
    specs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    off = 0
    for rc in raw_cuts:
        if rc is None:
            specs.append(None)
        else:
            n_e = int(rc[0].numel())
            specs.append((inv_all[off : off + n_e], rc[1]))
            off += n_e
    u_tot, a_face_all, t_face_all, q_diff_e, _, _ = _eval_ogcm_moc_oht_edge_fields(ogcm, mesh, edge_idx=uniq_idx)
    packed = torch.stack([u_tot, a_face_all, t_face_all, q_diff_e], dim=0).cpu().to(torch.float64)
    return _integrate_cut_sections_cpu(packed[0], packed[1], packed[2], packed[3], specs)


def compute_moc_and_oht_profiles(
    ogcm: OceanOGCMState,
    mesh: SCVTMesh,
    lat_step_deg: float = 4.0,
) -> dict[str, np.ndarray]:
    """Compute Atlantic & Global Voronoi edge-cut overturning streamfunction [Sv] and OHT [PW].

    Evaluates 3D GM/Fox-Kemper/Redi edge transports strictly on the ~4% unique latitude-crossing edges
    on `ogcm.u_edge.device` and transfers only those crossing edges once to CPU.
    """
    import numpy as np

    dev = ogcm.u_edge.device
    nzo = int(ogcm.nz_ocn)
    lat_bins = np.arange(-76.0, 76.1, lat_step_deg, dtype=np.float32)
    n_lat = len(lat_bins)
    lat_list = [float(lc) for lc in lat_bins]
    atl_lats_idx = [j for j, lf in enumerate(lat_list) if -36.0 <= lf <= 70.0]

    cache_key = (round(float(lat_step_deg), 5), int(ogcm.wet_e.shape[1]))
    cut_cache = getattr(mesh, "_moc_cut_pack_cache", None)
    if cut_cache is not None and cut_cache[0] == cache_key:
        _, uniq_idx_cpu, glob_specs, atl_specs = cut_cache
    else:
        wet0 = ogcm.wet_c[0].detach().cpu()
        atl_mask = _build_atlantic_arctic_mask(mesh, wet0).to(torch.bool)
        c0 = mesh.cells_on_edge[:, 0].detach().cpu()
        c1 = mesh.cells_on_edge[:, 1].detach().cpu()
        lat_deg = torch.rad2deg(mesh.lat_cell.detach().cpu().to(torch.float64))
        lat_c0 = lat_deg[c0]
        lat_c1 = lat_deg[c1]
        ev_glob = ogcm.wet_e[0].detach().cpu()
        ev_atl = ev_glob & atl_mask[c0] & atl_mask[c1]

        raw_glob: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        raw_atl: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        idx_chunks: list[torch.Tensor] = []
        for lat_f in lat_list:
            c_pos = ev_glob & (lat_c0 < lat_f) & (lat_c1 >= lat_f)
            c_neg = ev_glob & (lat_c1 < lat_f) & (lat_c0 >= lat_f)
            idx_e = torch.nonzero(c_pos | c_neg, as_tuple=False).squeeze(-1)
            if int(idx_e.numel()) == 0:
                raw_glob.append(None)
            else:
                s_e = torch.where(c_pos[idx_e], 1.0, -1.0).to(torch.float64).unsqueeze(0)
                raw_glob.append((idx_e, s_e))
                idx_chunks.append(idx_e)
        for j in atl_lats_idx:
            lat_f = lat_list[j]
            c_pos = ev_atl & (lat_c0 < lat_f) & (lat_c1 >= lat_f)
            c_neg = ev_atl & (lat_c1 < lat_f) & (lat_c0 >= lat_f)
            idx_e = torch.nonzero(c_pos | c_neg, as_tuple=False).squeeze(-1)
            if int(idx_e.numel()) == 0:
                raw_atl.append(None)
            else:
                s_e = torch.where(c_pos[idx_e], 1.0, -1.0).to(torch.float64).unsqueeze(0)
                raw_atl.append((idx_e, s_e))
                idx_chunks.append(idx_e)
        if idx_chunks:
            uniq_idx_cpu, inv_all = torch.unique(torch.cat(idx_chunks, dim=0), sorted=True, return_inverse=True)
            glob_specs = []
            atl_specs = []
            off = 0
            for rc in raw_glob:
                if rc is None:
                    glob_specs.append(None)
                else:
                    n_e = int(rc[0].numel())
                    glob_specs.append((inv_all[off : off + n_e], rc[1]))
                    off += n_e
            for rc in raw_atl:
                if rc is None:
                    atl_specs.append(None)
                else:
                    n_e = int(rc[0].numel())
                    atl_specs.append((inv_all[off : off + n_e], rc[1]))
                    off += n_e
        else:
            uniq_idx_cpu = torch.empty(0, dtype=torch.long)
            glob_specs = [None for _ in lat_list]
            atl_specs = [None for _ in atl_lats_idx]
        setattr(mesh, "_moc_cut_pack_cache", (cache_key, uniq_idx_cpu, glob_specs, atl_specs))

    msftmz_atl = np.full((n_lat, nzo), np.nan, dtype=np.float32)
    msftmz_glob = np.full((n_lat, nzo), np.nan, dtype=np.float32)
    oht_atl = np.full((n_lat,), np.nan, dtype=np.float32)
    oht_glob = np.full((n_lat,), np.nan, dtype=np.float32)

    if int(uniq_idx_cpu.numel()) == 0:
        return {
            "lat_moc": lat_bins,
            "msftmz_atl": msftmz_atl,
            "msftmz_glob": msftmz_glob,
            "oht_atl": oht_atl,
            "oht_glob": oht_glob,
        }

    uniq_idx_dev_cache = getattr(mesh, "_moc_cut_idx_dev_cache", None)
    if uniq_idx_dev_cache is not None and uniq_idx_dev_cache[0] == (cache_key, dev.type, dev.index):
        uniq_idx = uniq_idx_dev_cache[1]
    else:
        uniq_idx = uniq_idx_cpu.to(device=dev)
        setattr(mesh, "_moc_cut_idx_dev_cache", ((cache_key, dev.type, dev.index), uniq_idx))

    u_tot, a_face_all, t_face_all, q_diff_e, _, _ = _eval_ogcm_moc_oht_edge_fields(ogcm, mesh, edge_idx=uniq_idx)
    packed = torch.stack([u_tot, a_face_all, t_face_all, q_diff_e], dim=0).cpu().to(torch.float64)

    glob_cuts = _integrate_cut_sections_cpu(packed[0], packed[1], packed[2], packed[3], glob_specs)
    atl_cuts = _integrate_cut_sections_cpu(packed[0], packed[1], packed[2], packed[3], atl_specs)

    for j, (psi_sv, oht_pw) in enumerate(glob_cuts):
        if psi_sv is not None:
            msftmz_glob[j, :] = psi_sv.numpy().astype(np.float32)
            oht_glob[j] = np.float32(oht_pw)
    for k_idx, j in enumerate(atl_lats_idx):
        psi_sv, oht_pw = atl_cuts[k_idx]
        if psi_sv is not None:
            msftmz_atl[j, :] = psi_sv.numpy().astype(np.float32)
            oht_atl[j] = np.float32(oht_pw)

    return {
        "lat_moc": lat_bins,
        "msftmz_atl": msftmz_atl,
        "msftmz_glob": msftmz_glob,
        "oht_atl": oht_atl,
        "oht_glob": oht_glob,
    }


def diagnose_ocean_mld_003(ogcm: OceanOGCMState) -> torch.Tensor:
    """Compute de Boyer Montegut (2004) / CMIP7 density-threshold mixed-layer depth (`mlotst`, delta_sigma0 = 0.03 kg m^-3)."""
    nzo, nc = ogcm.temp.shape
    wet = ogcm.wet_c
    wet0 = wet[0]
    if nzo < 2:
        return torch.where(wet0, ogcm.h_c[0], torch.zeros(nc, device=ogcm.temp.device, dtype=ogcm.temp.dtype))
    z_2d = ogcm.z_c.to(device=ogcm.temp.device, dtype=ogcm.temp.dtype).unsqueeze(1)
    # Surface-referenced potential density anomaly sigma_0 [kg m^-3] relative to z_ref = 10 m (de Boyer Montegut et al., 2004)
    dz01 = torch.clamp(z_2d[1:2] - z_2d[0:1], min=1.0)
    w_10 = torch.clamp((10.0 - z_2d[0:1]) / dz01, min=0.0, max=1.0)
    w_10_eff = torch.where((z_2d[0:1] < 10.0) & wet[1:2], w_10, torch.zeros_like(w_10))
    t_ref10 = (1.0 - w_10_eff) * ogcm.temp[0:1] + w_10_eff * ogcm.temp[1:2]
    s_ref10 = (1.0 - w_10_eff) * ogcm.sal[0:1] + w_10_eff * ogcm.sal[1:2]
    z_ref10 = (1.0 - w_10_eff) * z_2d[0:1] + w_10_eff * z_2d[1:2]
    rho_ref = compute_seawater_density_anomaly(t_ref10, s_ref10, z_ref10)
    rho_0 = compute_seawater_density_anomaly(ogcm.temp, ogcm.sal, z_ref10)
    drho = rho_0 - rho_ref
    thresh = 0.03
    in_mld = wet & (drho < thresh)
    in_contig = torch.cumprod(in_mld.to(torch.int32), dim=0)
    in_contig = torch.cat([wet[0:1].to(torch.int32), in_contig[1:]], dim=0)
    mld_sum = (ogcm.h_c * in_contig.to(ogcm.temp.dtype)).sum(dim=0)
    is_cross = wet[1:] & (in_contig[:-1] > 0) & (in_contig[1:] == 0)
    dz = torch.clamp(z_2d[1:] - z_2d[:-1], min=1.0)
    frac = torch.clamp((thresh - drho[:-1]) / torch.clamp(drho[1:] - drho[:-1], min=1.0e-6), 0.0, 1.0)
    z_cross = z_2d[:-1] + frac * dz
    has_cross = is_cross.any(dim=0)
    mld_interp = torch.maximum((z_cross * is_cross.to(ogcm.temp.dtype)).sum(dim=0), ogcm.h_c[0])
    mld = torch.where(has_cross, mld_interp, mld_sum)
    return torch.where(wet0, torch.clamp(mld, min=ogcm.h_c[0]), torch.zeros_like(mld))
