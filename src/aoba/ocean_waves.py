"""Coupled Surface Gravity Waves, Stokes-Drift Langmuir Turbulence, & Sea-Spray Enthalpy Fluxes.

Map-free prognostic sea-state parameterization coupled bidirectionally with AOBA's ocean,
atmospheric boundary layer, and embedded 3D CRM (`enable_wave_coupling = true`):

1. **Prognostic Significant Wave Height `H_s` & Peak Period `T_p`** (Pierson & Moskowitz, 1964;
   Hasselmann et al., 1973 JONSWAP; Janssen, 2004):
   - Relaxes `H_s` [m] and `T_p` [s] toward wind-forced equilibrium (`H_s,eq = 0.0246 * U_10^2`,
     `T_p,eq = 0.81 * U_10`, attenuated by sea-ice cover `(1 - f_ice)`) via unconditionally stable
     exact exponential integration (`tau_wave ~ 6 h` growth / `18 h` swell decay).
2. **Wave-Age-Dependent Charnock Sea-Surface Roughness Modulation** (Janssen, 1991, *JPO*, 21):
   - Young wind-driven seas (`c_p / u_* < 20`) are steeper and rougher than mature swell,
     modulating open-ocean momentum drag smoothly within `[0.85, 1.35]`.
3. **Stokes-Drift Langmuir Mixing Enhancement in OGCM KPP** (McWilliams & Sullivan, 2000,
   *Spill Sci. Tech.*; Takaya et al., 2010, *JGR*, 115, C06009):
   - Computes surface Stokes drift `u_s = (pi^3 * H_s^2) / (g * T_p^3)` and turbulent Langmuir
     number `La_t = sqrt(u_* / u_s)` -> enhancement factor `E_L = sqrt(1 + (0.08 / La_t^4) + (0.04 / La_t^2))`
     clamped to `[1.0, 2.2]`, boosting OGCM mixed-layer KPP diffusivity `K_v`!
4. **High-Wind Sea-Spray Sensible & Latent Enthalpy Fluxes** (Fairall et al., 2009, *JAS*, 66;
   Andreas et al., 2015, *QJRMS*, 141):
   - Activates smoothly above `U_10 > 12 m s^-1` (storm/tropical-cyclone regime), injecting
     wave-breaking spume-droplet latent evaporation (`LH_spray`) and compensating sensible cooling
     (`SH_spray`) directly into the CRM marine boundary layer!

AOBA Formulation Reference: Sec. 9.6, Eqs. (9.9)-(9.10) (Prognostic Waves Hs/Tp, Stokes/Langmuir KPP, Wave-Age Drag & Sea Spray).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch

from aoba import constants as C
from aoba.runtime import maybe_cuda_compile

PI: float = math.pi
RHO_AIR_REF: float = 1.225               # Reference surface air density [kg m^-3]
SQRT_CD_WAVE: float = math.sqrt(1.3e-3)  # Reference sqrt(C_d) for ocean-wave friction velocity [-]
TAU_WAVE_GROW_S: float = 6.0 * 3600.0    # Wind-sea growth relaxation time [s]
TAU_WAVE_DECAY_S: float = 18.0 * 3600.0  # Short-wave decay relaxation time [s]
SWELL_MFP_M: float = 6.0e5               # Effective isotropic swell propagation length scale [m]
U10_SPRAY_THRESH: float = 12.0           # Wind threshold for spume droplet generation [m s^-1]


@dataclass
class OceanWaveState:
    """Prognostic surface wave height, period, Stokes drift, Langmuir factor, & sea-spray fluxes."""

    hs_m: torch.Tensor                 # [N_ocn] Significant wave height H_s [m]
    tp_s: torch.Tensor                 # [N_ocn] Peak wave period T_p [s]
    u_stokes_ms: torch.Tensor          # [N_ocn] Surface Stokes drift speed u_s [m s^-1]
    langmuir_fac: torch.Tensor         # [N_ocn] OGCM KPP Langmuir diffusivity multiplier [1.0..2.2]
    drag_mod: torch.Tensor             # [N_ocn] Wave-age sea-surface drag multiplier [0.85..1.35]
    # Global diagnostics
    hs_mean_m: float = 0.0
    hs_max_m: float = 0.0
    langmuir_mean: float = 1.0


def init_ocean_wave_state(
    n_ocn: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> OceanWaveState:
    """Initialize calm background ocean swell (`H_s = 1.2 m`, `T_p = 6.0 s`)."""
    return OceanWaveState(
        hs_m=torch.full((n_ocn,), 1.2, device=device, dtype=dtype),
        tp_s=torch.full((n_ocn,), 6.0, device=device, dtype=dtype),
        u_stokes_ms=torch.full((n_ocn,), 0.03, device=device, dtype=dtype),
        langmuir_fac=torch.ones((n_ocn,), device=device, dtype=dtype),
        drag_mod=torch.ones((n_ocn,), device=device, dtype=dtype),
    )


# AOBA Formulation Eqs. (9.9)-(9.10)
def step_ocean_waves(
    waves: OceanWaveState,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    is_ocean: torch.Tensor,
    dt: float,
    mesh: Any | None = None,
) -> None:
    """Advance prognostic ocean wave state `(H_s, T_p)` with Voronoi swell propagation, Stokes drift & Langmuir."""
    dtype = waves.hs_m.dtype
    ocn_f = is_ocean.to(dtype)
    open_f = torch.clamp(1.0 - torch.clamp(f_seaice, 0.0, 1.0), 0.0, 1.0) * ocn_f
    u10 = torch.clamp(u10_ocn, min=0.0, max=65.0) * open_f

    # 1. Conservative Voronoi horizontal swell energy (E_w = H_s^2) & period (P_w = E_w * T_p) propagation
    # Deep-water group velocity c_g = g * T_p / (4*pi) radiates storm-track swell into calm equatorial basins
    # while open-ocean edge masking enforces zero flux across coastlines and sea-ice boundaries.
    if mesh is not None and int(mesh.n_edges) > 0:
        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        e_w = torch.clamp(waves.hs_m, min=0.0, max=20.0) ** 2 * open_f
        tp_cur = torch.clamp(waves.tp_s, min=2.5, max=22.0)
        p_w = e_w * tp_cur

        # Deep-water group velocity at Voronoi edges [m s^-1]
        cg_cell = (C.GRAVITY * tp_cur) / (4.0 * PI)
        cg_e = 0.5 * (cg_cell[c0] + cg_cell[c1])
        w_open_e = open_f[c0] * open_f[c1]
        dc_e = torch.clamp(mesh.dc_edge.to(dtype), min=1.0)
        dv_e = mesh.dv_edge.to(dtype)
        area_c = torch.clamp(mesh.area_cell.to(dtype), min=1.0)

        # Resolution-aware effective swell diffusivity K_swell = 0.5 * c_g * max(dc_e, L_sw)
        k_sw_e = 0.5 * cg_e * torch.clamp(dc_e, min=SWELL_MFP_M)
        g_raw = w_open_e * k_sw_e * (dv_e / dc_e)  # [m^2 s^-1]

        # Subcycle swell diffusion against the mesh geometric CFL limit so wave energy propagates at
        # physical group velocity c_g while preserving strict positivity and global conservation.
        s_rate_max = getattr(mesh, "_swell_cfl_rate_max", None)
        if s_rate_max is None:
            cg_max = (C.GRAVITY * 22.0) / (4.0 * PI)
            g_bound = (0.5 * cg_max * torch.clamp(dc_e, min=SWELL_MFP_M)) * (dv_e / dc_e)
            s_bound = torch.zeros_like(e_w)
            s_bound.scatter_add_(0, c0, g_bound / area_c[c0])
            s_bound.scatter_add_(0, c1, g_bound / area_c[c1])
            s_rate_max = float(s_bound.max().item())
            setattr(mesh, "_swell_cfl_rate_max", s_rate_max)

        dt_f = float(dt)
        n_sub = min(max(int(math.ceil((dt_f * s_rate_max) / 0.40)), 1), 32)
        dt_sub = dt_f / float(n_sub)

        s_cell = torch.zeros_like(e_w)
        s_cell.scatter_add_(0, c0, dt_sub * g_raw / area_c[c0])
        s_cell.scatter_add_(0, c1, dt_sub * g_raw / area_c[c1])
        s_edge_max = torch.maximum(s_cell[c0], s_cell[c1])
        g_eff = torch.where(s_edge_max > 0.42, g_raw * (0.42 / torch.clamp(s_edge_max, min=0.42)), g_raw)
        coeff_e = dt_sub * g_eff

        e_cur = e_w
        p_cur = p_w
        for _ in range(n_sub):
            flux_e = coeff_e * (e_cur[c0] - e_cur[c1])
            flux_p = coeff_e * (p_cur[c0] - p_cur[c1])
            de_c = torch.zeros_like(e_cur)
            dp_c = torch.zeros_like(p_cur)
            de_c.scatter_add_(0, c0, -flux_e / area_c[c0])
            de_c.scatter_add_(0, c1, flux_e / area_c[c1])
            dp_c.scatter_add_(0, c0, -flux_p / area_c[c0])
            dp_c.scatter_add_(0, c1, flux_p / area_c[c1])
            e_cur = (e_cur + de_c) * open_f
            p_cur = (p_cur + dp_c) * open_f

        e_new = torch.clamp(e_cur, min=0.0, max=400.0) * open_f
        p_new = torch.clamp(p_cur, min=0.0) * open_f
        waves.hs_m = torch.sqrt(e_new)
        waves.tp_s = torch.where(
            e_new > 1.0e-4,
            torch.clamp(p_new / torch.clamp(e_new, min=1.0e-4), min=2.5, max=22.0),
            tp_cur,
        )

    # 2. Pierson-Moskowitz / JONSWAP fetch-limited equilibrium wave height & period
    # Cap equilibrium H_s at 18 m and T_p at 20 s for extreme hurricane winds
    hs_eq = torch.clamp(0.0246 * u10 * u10, min=0.0, max=18.0) * open_f
    tp_eq = torch.clamp(0.81 * u10, min=2.5, max=20.0) * open_f + 2.5 * (1.0 - open_f)

    # Asymmetric exact exponential relaxation: faster wind-sea growth (6 h) than period-dependent swell decay
    # Long-period ocean swell (T_p > 10 s) dissipates much more slowly (up to 72 h; Ardhuin et al., 2009).
    r_grow = -math.expm1(-float(dt) / TAU_WAVE_GROW_S)
    tau_dec_cell = TAU_WAVE_DECAY_S * torch.clamp((waves.tp_s / 8.0) ** 1.5, min=1.0, max=4.0)
    r_dec = -torch.expm1(-float(dt) / tau_dec_cell)
    r_hs = torch.where(hs_eq >= waves.hs_m, torch.full_like(hs_eq, r_grow), r_dec)
    r_tp = torch.where(tp_eq >= waves.tp_s, torch.full_like(tp_eq, r_grow), r_dec)

    waves.hs_m = torch.clamp(waves.hs_m + (hs_eq - waves.hs_m) * r_hs, min=0.0, max=20.0) * open_f
    waves.tp_s = torch.clamp(waves.tp_s + (tp_eq - waves.tp_s) * r_tp, min=2.5, max=22.0)

    # 3. Deep-water surface Stokes drift: u_s = (pi^3 * H_s^2) / (g * T_p^3) [m s^-1]
    u_s = torch.clamp((PI ** 3) * (waves.hs_m ** 2) / (C.GRAVITY * (waves.tp_s ** 3)), min=0.0, max=1.2) * open_f
    waves.u_stokes_ms = u_s

    # 4. Ocean-side friction velocity u_*w & turbulent Langmuir number La_t = sqrt(u_*w / u_s)
    # Approximate C_d ~ 1.3e-3 -> u_*a = sqrt(C_d)*U10, u_*w = sqrt(rho_a/rho_w) * u_*a
    u_star_a = SQRT_CD_WAVE * torch.clamp(u10, min=0.5)
    u_star_w = u_star_a * math.sqrt(RHO_AIR_REF / C.RHO_SEAWATER)
    la_t = torch.sqrt(torch.clamp(u_star_w / torch.clamp(u_s, min=1.0e-4), min=0.04, max=25.0))
    # Takaya et al. (2010) / McWilliams & Sullivan (2000) KPP Langmuir enhancement factor
    e_lang = torch.sqrt(1.0 + 0.08 / (la_t ** 4) + 0.04 / (la_t ** 2))
    waves.langmuir_fac = torch.where(open_f > 0.1, torch.clamp(e_lang, min=1.0, max=2.2), torch.ones_like(e_lang))

    # 5. Wave-age-dependent drag multiplier (Janssen, 1991: young wind seas c_p / u_*a < 25 -> higher drag)
    c_p = (C.GRAVITY * waves.tp_s) / (2.0 * PI)
    wave_age = torch.clamp(c_p / torch.clamp(u_star_a, min=0.05), min=5.0, max=60.0)
    drag_m = torch.clamp((25.0 / wave_age) ** 0.25, min=0.85, max=1.35)
    waves.drag_mod = torch.where(open_f > 0.1, drag_m, torch.ones_like(drag_m))


def diagnose_ocean_wave_metrics(waves: OceanWaveState, is_ocean: torch.Tensor, f_seaice: torch.Tensor) -> dict[str, float]:
    """Compute open-ocean wave diagnostics (`hs_mean_m`, `hs_max_m`, `langmuir_mean`) without hot-path sync."""
    open_f = torch.clamp(1.0 - torch.clamp(f_seaice.detach().cpu().to(torch.float64), 0.0, 1.0), 0.0, 1.0) * is_ocean.detach().cpu().to(torch.float64)
    w_sum = max(float(open_f.sum().item()), 1.0)
    hs64 = waves.hs_m.detach().cpu().to(torch.float64)
    lm64 = waves.langmuir_fac.detach().cpu().to(torch.float64)
    waves.hs_mean_m = float((hs64 * open_f).sum().item() / w_sum)
    waves.hs_max_m = float(hs64.max().item())
    waves.langmuir_mean = float((lm64 * open_f).sum().item() / w_sum)
    return {
        "wave_hs_mean_m": waves.hs_mean_m,
        "wave_hs_max_m": waves.hs_max_m,
        "wave_langmuir_mean": waves.langmuir_mean,
    }


def _compute_sea_spray_core(
    u10_sub: torch.Tensor,
    t_sst_sub: torch.Tensor,
    t_air_sub: torch.Tensor,
    qv_air_sub: torch.Tensor,
    pres_sfc_sub: torch.Tensor,
    is_open_ocean_sub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    u_ex = torch.clamp(u10_sub - U10_SPRAY_THRESH, min=0.0, max=50.0)
    tc_s = torch.clamp(t_sst_sub - C.T_FREEZE, min=-2.0, max=40.0)
    e_sat = 611.2 * torch.exp(17.67 * tc_s / (tc_s + 243.5))
    qs_sst = torch.clamp(C.EPS_WATER * e_sat / torch.clamp(pres_sfc_sub - e_sat, min=1000.0), min=1.0e-5, max=0.08)
    dq = torch.clamp(qs_sst - torch.clamp(qv_air_sub, min=0.0), min=0.0, max=0.03)
    dt_sa = torch.clamp(t_sst_sub - t_air_sub, min=-10.0, max=15.0)
    spray_fac = torch.clamp((u_ex / 20.0) ** 2.6, min=0.0, max=4.0) * is_open_ocean_sub
    d_lh = torch.clamp(120.0 * spray_fac * (dq / 0.006), min=0.0, max=450.0)
    d_sh = torch.clamp(25.0 * spray_fac * (dt_sa / 2.0) - 0.25 * d_lh, min=-150.0, max=150.0)
    return d_lh, d_sh


def compute_sea_spray_enthalpy_fluxes(
    u10_sub: torch.Tensor,
    t_sst_sub: torch.Tensor,
    t_air_sub: torch.Tensor,
    qv_air_sub: torch.Tensor,
    pres_sfc_sub: torch.Tensor,
    is_open_ocean_sub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute high-wind sea-spray latent & sensible heat flux increments `(d_lh_wm2, d_sh_wm2)`."""
    fn = maybe_cuda_compile(_compute_sea_spray_core, device=u10_sub.device)
    return fn(u10_sub, t_sst_sub, t_air_sub, qv_air_sub, pres_sfc_sub, is_open_ocean_sub)
